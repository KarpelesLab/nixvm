//! The console devices — the KMS display ([`super::kms`]) and the input
//! devices ([`super::evdev`]) — as the kernel sees them: one kind of
//! descriptor ([`DevFile`]) whose `read`, `write`, `ioctl`, `poll`, `mmap`
//! and `fstat` go to the device, and what attaching them puts in the
//! guest's filesystem for libdrm, libudev and libinput to find:
//!
//! * `/dev/dri/card0` (226:0) and `/dev/input/event0`, `event1` (13:64,
//!   13:65), with `by-path` links;
//! * sysfs: `card0` under a platform device (`/sys/devices/platform/
//!   nixvm-kms/drm/card0`, with `card0-Virtual-1/{status,modes,enabled,
//!   dpms}`), the input devices under `/sys/devices/virtual/input/inputN`
//!   (`name`, `phys`, `id/*`, `capabilities/*`, `eventN/dev`, `uevent`s),
//!   their `/sys/class/{drm,input}` and `/sys/dev/char` links;
//! * udev's database as `udevd` would have left it — `/run/udev/data/
//!   c226:0`, `c13:64`, `c13:65` with `ID_INPUT*` and `ID_SEAT=seat0`, and
//!   `/run/udev/control` — so libudev counts them initialized and libinput,
//!   wlroots, weston and Xorg's udev config take them;
//! * a service that keeps the scheduler looking every millisecond while
//!   the guest waits on a vblank or input, and announces a connector whose
//!   modes changed (see [`Kernel::console_uevent`]).

#![allow(clippy::match_same_arms)] // ioctl tables: one arm per request

use std::sync::Arc;

use super::evdev::{self, Evdev, EvdevFile};
use super::kms::{self, Kms, KmsDmaBuf, KmsFile};
use super::{Errno, Kernel, Service, ServiceCtx, err};
use crate::console::Console;
use crate::fs::devnodes::DevNode;
use crate::fs::{Attrs, NodeKind};
use crate::vcpu::GuestMemory;
use crate::vcpu::filemap::FileObj;

/// A descriptor on one of the console devices.
#[derive(Debug, Clone)]
pub enum DevFile {
    /// `/dev/dri/card0`.
    Kms(KmsFile),
    /// A dma-buf exported from `card0`.
    DmaBuf(KmsDmaBuf),
    /// `/dev/input/eventN`.
    Evdev(EvdevFile),
    /// A virtual console, `/dev/tty0` (the current one) or `/dev/ttyN`:
    /// what an X server opens to take a VT. It has no text of its own (the
    /// picture is the KMS display's, the keys the input devices'): the VT
    /// and keyboard-mode ioctls are answered as a console in graphics mode
    /// would, reads find nothing and writes go nowhere.
    Vt(u32),
    /// `/dev/snd/*` (see [`super::sound`]).
    Sound(super::sound::SndFile),
}

/// The display and input devices a frontend drives: a KMS display with a
/// keyboard and an absolute pointer. Cheap to clone; [`Self::console`] is
/// what a frontend (VNC) serves.
#[derive(Debug, Clone)]
pub struct ConsoleDevices {
    /// The picture: `/dev/dri/card0`.
    pub screen: Kms,
    /// Keyboard and pointer: `/dev/input/event0` and `event1`.
    pub input: Evdev,
}

impl ConsoleDevices {
    /// A display preferring `width` × `height`, and input devices for it.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let screen = Kms::new(width, height);
        let input = Evdev::new(Arc::new(screen.clone()));
        Self { screen, input }
    }

    /// The [`Console`] a frontend serves: the screen and the controls.
    #[must_use]
    pub fn console(&self) -> Console {
        Console {
            screen: Some(Arc::new(self.screen.clone())),
            controls: Some(Arc::new(self.input.clone())),
            ..Console::default()
        }
    }
}

const PLATFORM: &str = "/sys/devices/platform";
const INPUT_DEVICES: &str = "/sys/devices/virtual/input";

/// `makedev`, as glibc encodes it.
const fn makedev(major: u64, minor: u64) -> u64 {
    ((major & 0xfff) << 8) | (minor & 0xff) | ((minor & !0xff) << 12)
}

fn evdev_rdev(n: usize) -> u64 {
    makedev(evdev::INPUT_MAJOR, evdev::EVENT_MINOR_BASE + n as u64)
}

/// The virtual consoles there are: `/dev/tty0` to `/dev/tty7`.
const VTS: u32 = 8;

fn text(s: &str) -> DevNode {
    DevNode::text(s)
}

impl Kernel {
    /// Give the guest `devs`: `/dev/dri/card0` and `/dev/input/event*` open
    /// to them from now on, and what finds them is in place (see the module
    /// docs).
    ///
    /// # Errors
    /// `EBUSY` if console devices are already attached.
    pub fn attach_console_devices(&self, devs: &ConsoleDevices) -> Result<(), i64> {
        self.attach_console_at(devs, None)
    }

    pub(super) fn attach_console_at(
        &self,
        devs: &ConsoleDevices,
        saved: Option<(u64, u64)>,
    ) -> Result<(), i64> {
        self.console_devs
            .set(devs.clone())
            .map_err(|_| err(Errno::EBUSY))?;
        let off = self.mono.offset_ns();
        devs.screen.attach(off, Arc::clone(&self.io_events));
        devs.input.attach(off, Arc::clone(&self.io_events));
        self.console_nodes(devs);
        let (epoch, seqnum) = saved.unwrap_or_else(|| (devs.screen.epoch(), 0));
        self.add_service(Box::new(ConsoleService {
            screen: devs.screen.clone(),
            epoch,
            seqnum,
        }));
        Ok(())
    }

    /// The attached console devices, if any.
    #[must_use]
    pub fn console_devices(&self) -> Option<&ConsoleDevices> {
        self.console_devs.get()
    }

    fn console_nodes(&self, devs: &ConsoleDevices) {
        let kms_dev = format!("{PLATFORM}/nixvm-kms/drm/card0");
        let card_uevent = "MAJOR=226\nMINOR=0\nDEVNAME=dri/card0\nDEVTYPE=drm_minor\n";
        let mut dev_dri = vec![
            ("card0".into(), DevNode::Char(kms::card_rdev())),
            (
                "by-path/platform-nixvm-kms-card".into(),
                DevNode::link("../card0"),
            ),
        ];
        let mut dev_char = vec![(
            "226:0".to_string(),
            DevNode::link(format!("../..{}", &kms_dev[4..])),
        )];
        let attr = |name: &'static str| {
            let s = devs.screen.clone();
            DevNode::Dynamic(Arc::new(move || s.sysfs_attr(name)))
        };
        let platform: Vec<(String, DevNode)> = vec![
            (
                "driver".into(),
                DevNode::link("../../../bus/platform/drivers/nixvm"),
            ),
            ("subsystem".into(), DevNode::link("../../../bus/platform")),
            (
                "uevent".into(),
                text("DRIVER=nixvm\nMODALIAS=platform:nixvm-kms\n"),
            ),
            ("modalias".into(), text("platform:nixvm-kms\n")),
            ("drm/card0/dev".into(), text("226:0\n")),
            ("drm/card0/uevent".into(), text(card_uevent)),
            (
                "drm/card0/device".into(),
                DevNode::link("../../../nixvm-kms"),
            ),
            (
                "drm/card0/subsystem".into(),
                DevNode::link("../../../../../class/drm"),
            ),
            ("drm/card0/card0-Virtual-1/status".into(), attr("status")),
            ("drm/card0/card0-Virtual-1/enabled".into(), attr("enabled")),
            ("drm/card0/card0-Virtual-1/dpms".into(), attr("dpms")),
            ("drm/card0/card0-Virtual-1/modes".into(), attr("modes")),
            ("drm/card0/card0-Virtual-1/edid".into(), attr("edid")),
            (
                "drm/card0/card0-Virtual-1/uevent".into(),
                text("DEVTYPE=drm_connector\n"),
            ),
            (
                "drm/card0/card0-Virtual-1/subsystem".into(),
                DevNode::link("../../../../../../class/drm"),
            ),
            (
                "drm/card0/card0-Virtual-1/device".into(),
                DevNode::link("../../card0"),
            ),
        ]
        .into_iter()
        .map(|(p, n): (String, DevNode)| (format!("nixvm-kms/{p}"), n))
        .collect();
        let class_drm = vec![
            (
                "card0".to_string(),
                DevNode::link("../../devices/platform/nixvm-kms/drm/card0"),
            ),
            (
                "card0-Virtual-1".to_string(),
                DevNode::link("../../devices/platform/nixvm-kms/drm/card0/card0-Virtual-1"),
            ),
            ("version".into(), text("drm 1.1.0 20060810\n")),
        ];
        let bus = vec![
            (
                "devices/nixvm-kms".to_string(),
                DevNode::link("../../../devices/platform/nixvm-kms"),
            ),
            ("drivers/nixvm/bind".to_string(), DevNode::File(Vec::new())),
        ];
        let mut input = Vec::new();
        let mut class_input = Vec::new();
        let mut dev_input = Vec::new();
        for (n, (name, product)) in evdev::DEVICES.iter().enumerate() {
            let caps = |ty: u16| text(&Evdev::sysfs_caps(n, ty));
            let id = format!("input{n}");
            let ev = format!("event{n}");
            let minor = evdev::EVENT_MINOR_BASE + n as u64;
            let product_s = format!("{:x}/{:x}/{:x}/1", evdev::BUS, evdev::VENDOR, product);
            let uevent = format!(
                "PRODUCT={product_s}\nNAME=\"{name}\"\nPHYS=\"nixvm/input{n}\"\nPROP=0\n\
                 EV={}KEY={}",
                Evdev::sysfs_caps(n, 0),
                Evdev::sysfs_caps(n, 1),
            );
            input.extend([
                (format!("{id}/name"), text(&format!("{name}\n"))),
                (format!("{id}/phys"), text(&format!("nixvm/input{n}\n"))),
                (format!("{id}/uniq"), text("\n")),
                (format!("{id}/properties"), text("0\n")),
                (format!("{id}/uevent"), text(&uevent)),
                (
                    format!("{id}/id/bustype"),
                    text(&format!("{:04x}\n", evdev::BUS)),
                ),
                (
                    format!("{id}/id/vendor"),
                    text(&format!("{:04x}\n", evdev::VENDOR)),
                ),
                (
                    format!("{id}/id/product"),
                    text(&format!("{product:04x}\n")),
                ),
                (format!("{id}/id/version"), text("0001\n")),
                (format!("{id}/capabilities/ev"), caps(0)),
                (format!("{id}/capabilities/key"), caps(1)),
                (format!("{id}/capabilities/rel"), caps(2)),
                (format!("{id}/capabilities/abs"), caps(3)),
                (format!("{id}/capabilities/msc"), caps(4)),
                (format!("{id}/capabilities/sw"), caps(5)),
                (format!("{id}/capabilities/led"), caps(0x11)),
                (format!("{id}/capabilities/snd"), caps(0x12)),
                (format!("{id}/capabilities/ff"), caps(0x15)),
                (
                    format!("{id}/subsystem"),
                    DevNode::link("../../../../class/input"),
                ),
                (format!("{id}/{ev}/dev"), text(&format!("13:{minor}\n"))),
                (
                    format!("{id}/{ev}/uevent"),
                    text(&format!("MAJOR=13\nMINOR={minor}\nDEVNAME=input/{ev}\n")),
                ),
                (
                    format!("{id}/{ev}/device"),
                    DevNode::link(format!("../../{id}")),
                ),
                (
                    format!("{id}/{ev}/subsystem"),
                    DevNode::link("../../../../../class/input"),
                ),
            ]);
            class_input.extend([
                (
                    id.clone(),
                    DevNode::link(format!("../../devices/virtual/input/{id}")),
                ),
                (
                    ev.clone(),
                    DevNode::link(format!("../../devices/virtual/input/{id}/{ev}")),
                ),
            ]);
            dev_char.push((
                format!("13:{minor}"),
                DevNode::link(format!("../../devices/virtual/input/{id}/{ev}")),
            ));
            dev_input.push((ev.clone(), DevNode::Char(evdev_rdev(n))));
            let kind = if n == 0 { "kbd" } else { "mouse" };
            dev_input.push((
                format!("by-path/platform-nixvm-{kind}-event-{kind}"),
                DevNode::link(format!("../{ev}")),
            ));
        }
        dev_dri.sort_by(|a: &(String, DevNode), b| a.0.cmp(&b.0));
        for (point, n) in [
            ("/dev/dri", dev_dri),
            ("/dev/input", dev_input),
            ("/sys/dev/char", dev_char),
            (PLATFORM, platform),
            ("/sys/class/drm", class_drm),
            ("/sys/bus/platform", bus),
            (INPUT_DEVICES, input),
            ("/sys/class/input", class_input),
        ] {
            self.add_dev_nodes(point, n);
        }
        // udev's database, as udevd leaves it for these devices.
        let db = |props: &[&str]| {
            let mut s = String::from("I:1000000\n");
            for p in props {
                s.push_str("E:");
                s.push_str(p);
                s.push('\n');
            }
            s.push_str("G:seat\nQ:seat\nV:1\n");
            s
        };
        let files = [
            (
                "/run/udev/data/c226:0",
                db(&[
                    "ID_PATH=platform-nixvm-kms",
                    "ID_PATH_TAG=platform-nixvm-kms",
                    "ID_FOR_SEAT=drm-platform-nixvm-kms",
                    "ID_SEAT=seat0",
                    "TAGS=:seat:master-of-seat:",
                    "CURRENT_TAGS=:seat:master-of-seat:",
                ]),
            ),
            (
                "/run/udev/data/c13:64",
                db(&[
                    "ID_INPUT=1",
                    "ID_INPUT_KEY=1",
                    "ID_INPUT_KEYBOARD=1",
                    "ID_PATH=platform-nixvm-kbd",
                    "ID_SEAT=seat0",
                    "XKBMODEL=pc105",
                    "XKBLAYOUT=us",
                    "TAGS=:seat:",
                    "CURRENT_TAGS=:seat:",
                ]),
            ),
            (
                "/run/udev/data/c13:65",
                db(&[
                    "ID_INPUT=1",
                    "ID_INPUT_MOUSE=1",
                    "ID_PATH=platform-nixvm-mouse",
                    "ID_SEAT=seat0",
                    "TAGS=:seat:",
                    "CURRENT_TAGS=:seat:",
                ]),
            ),
            ("/run/udev/control", String::new()),
        ];
        let mut vfs = self.vfs.lock().unwrap();
        vfs.enter(0, "/");
        // The virtual consoles, which are in `/dev` itself.
        for vt in (0..VTS).map(DevFile::Vt) {
            let a = vt.attrs();
            vfs.add_char_device(&vt.path(), a.rdev, a.inode);
        }
        for dir in ["/run", "/run/udev", "/run/udev/data"] {
            if vfs.stat(dir).is_none() {
                let _ = vfs.mkdir(dir, 0o755);
            }
        }
        for (path, data) in files {
            if vfs.stat(path).is_none() && vfs.create(path, 0o644).is_ok() {
                let _ = vfs.write_at(path, 0, data.as_bytes());
            }
        }
    }

    /// Add device nodes under mount point `point`, mounting its tree the
    /// first time (see [`crate::fs::devnodes`]).
    pub(super) fn add_dev_nodes(&self, point: &str, n: Vec<(String, DevNode)>) {
        let tree = self.devnodes.lock().unwrap().add(point, n);
        if let Some(tree) = tree {
            let mut vfs = self.vfs.lock().unwrap();
            vfs.enter(0, "/");
            vfs.mount(point, Box::new(tree));
        }
    }

    /// Open `abs` if it is a console device node.
    pub(super) fn open_console_device(
        &self,
        cx: &mut ServiceCtx,
        abs: &str,
        flags: u64,
    ) -> Option<i64> {
        let devs = self.console_devs.get()?;
        if abs == kms::CARD_NODE {
            return Some(self.open_kms(cx, &devs.screen, flags));
        }
        if let Some(n) = abs.strip_prefix("/dev/tty")
            && let Ok(n) = n.parse::<u32>()
            && n < VTS
        {
            const O_CLOEXEC: u64 = 0o2_000_000;
            let fd = cx.cur.fds.alloc(super::Fd::Device(DevFile::Vt(n)));
            cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
            return Some(i64::from(fd));
        }
        let n: usize = abs.strip_prefix("/dev/input/event")?.parse().ok()?;
        (n < evdev::DEVICES.len()).then(|| self.open_evdev(cx, &devs.input, n, flags))
    }
}

impl DevFile {
    /// `read`.
    pub(super) fn read(
        &self,
        cx: &mut ServiceCtx,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        match self {
            Self::Kms(f) => f.read(cx, buf, count, mem),
            Self::Evdev(f) => f.read(cx, buf, count, mem),
            Self::DmaBuf(_) => err(Errno::EINVAL),
            Self::Vt(_) => err(Errno::EAGAIN),
            Self::Sound(f) => f.read(cx, buf, count, mem),
        }
    }

    /// `write`.
    pub(super) fn write(
        &self,
        cx: &mut ServiceCtx,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        match self {
            Self::Evdev(f) => f.write(cx, buf, count, mem),
            Self::Kms(_) | Self::DmaBuf(_) => err(Errno::EINVAL),
            Self::Vt(_) => count as i64,
            Self::Sound(f) => f.write(cx, buf, count, mem),
        }
    }

    /// `ioctl`.
    pub(super) fn ioctl(
        &self,
        cx: &mut ServiceCtx,
        req: u32,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        match self {
            Self::Kms(f) => f.ioctl(cx, req, arg, mem),
            Self::Evdev(f) => f.ioctl(cx, req, arg, mem),
            // DMA_BUF_IOCTL_SYNC (the CPU sees the pages as they are) and
            // DMA_BUF_SET_NAME.
            Self::DmaBuf(_) if (req >> 8) & 0xff == u32::from(b'b') && req & 0xff <= 1 => 0,
            Self::DmaBuf(_) => err(Errno::ENOTTY),
            Self::Vt(n) => vt_ioctl(*n, req, arg, mem),
            Self::Sound(f) => f.ioctl(cx, req, arg, mem),
        }
    }

    /// Whether `req` is one of this device's own ioctls (the rest are the
    /// generic ones every descriptor has, `FIONBIO` and the like).
    pub(super) fn owns_ioctl(&self, req: u32) -> bool {
        let ty = (req >> 8) & 0xff;
        match self {
            Self::Kms(_) => ty == u32::from(b'd'),
            Self::Evdev(_) => ty == u32::from(b'E'),
            Self::DmaBuf(_) => ty == u32::from(b'b'),
            Self::Vt(_) => {
                ty == u32::from(b'V') || ty == u32::from(b'K') || (0x5401..=0x540f).contains(&req)
            }
            Self::Sound(f) => f.owns_ioctl(req),
        }
    }

    /// `poll` readiness.
    pub(super) fn poll(&self) -> u32 {
        match self {
            Self::Kms(f) => f.poll(),
            Self::Evdev(f) => f.poll(),
            Self::DmaBuf(_) => 0x1 | 0x4,
            Self::Vt(_) => 0x4,
            Self::Sound(f) => f.poll(),
        }
    }

    pub(super) fn set_nonblock(&self, nb: bool) {
        match self {
            Self::Kms(f) => f.set_nonblock(nb),
            Self::Evdev(f) => f.set_nonblock(nb),
            Self::Sound(f) => f.set_nonblock(nb),
            Self::DmaBuf(_) | Self::Vt(_) => {}
        }
    }

    pub(super) fn nonblock(&self) -> bool {
        match self {
            Self::Kms(f) => f.nonblock(),
            Self::Evdev(f) => f.nonblock(),
            Self::Sound(f) => f.nonblock(),
            Self::DmaBuf(_) | Self::Vt(_) => false,
        }
    }

    /// The pages a `mmap` at `offset` of `len` bytes maps, and the page of
    /// them it starts at.
    pub(super) fn mapping(&self, offset: u64, len: u64) -> Option<(Arc<FileObj>, u64)> {
        match self {
            Self::Kms(f) => f.mapping(offset, len),
            Self::DmaBuf(b) => b.mapping(offset, len),
            Self::Sound(f) => f.mapping(offset, len),
            Self::Evdev(_) | Self::Vt(_) => None,
        }
    }

    /// `lseek`: a dma-buf seeks only to say its size.
    pub(super) fn lseek(&self, offset: i64, whence: u64) -> i64 {
        match (self, whence, offset) {
            (Self::DmaBuf(_), 0, 0) => 0,
            (Self::DmaBuf(b), 2, 0) => b.size() as i64,
            (Self::DmaBuf(_), ..) => err(Errno::EINVAL),
            _ => err(Errno::ESPIPE),
        }
    }

    /// What `/proc/<pid>/fd/N` shows.
    pub(super) fn path(&self) -> String {
        match self {
            Self::Kms(_) => kms::CARD_NODE.into(),
            Self::Evdev(f) => format!("/dev/input/event{}", f.index()),
            Self::DmaBuf(_) => "/dmabuf:".into(),
            Self::Vt(n) => format!("/dev/tty{n}"),
            Self::Sound(f) => f.path(),
        }
    }

    /// `fstat`.
    pub(super) fn attrs(&self) -> Attrs {
        if let Self::Sound(f) = self {
            return f.attrs();
        }
        let (kind, mode, rdev, size, inode) = match self {
            Self::Kms(_) => (
                NodeKind::CharDevice,
                0o020_666,
                kms::card_rdev(),
                0,
                0x4456_f000,
            ),
            Self::Evdev(f) => (
                NodeKind::CharDevice,
                0o020_660,
                evdev_rdev(f.index()),
                0,
                0x4456_f100 + f.index() as u64,
            ),
            Self::DmaBuf(b) => (NodeKind::File, 0o100_600, 0, b.size(), b.inode()),
            Self::Vt(n) => (
                NodeKind::CharDevice,
                0o020_620,
                makedev(4, u64::from(*n)),
                0,
                0x4456_f200 + u64::from(*n),
            ),
            Self::Sound(_) => unreachable!("answered above"),
        };
        Attrs {
            kind,
            size,
            mode,
            uid: 0,
            gid: 0,
            inode,
            nlink: 1,
            rdev,
            dev: if matches!(self, Self::DmaBuf(_)) {
                0xd
            } else {
                6
            },
            blocks: None,
            ..Attrs::synthetic()
        }
    }
}

/// A virtual console's ioctl: VT 1 is the active one, in graphics mode
/// with the keyboard off (`K_OFF`) once the X server asks; termios reads
/// as a raw 38400-baud line and setting it does nothing.
fn vt_ioctl(n: u32, req: u32, arg: u64, mem: &mut GuestMemory) -> i64 {
    let put = |mem: &mut GuestMemory, b: &[u8]| {
        if mem.write(arg, b).is_err() {
            err(Errno::EFAULT)
        } else {
            0
        }
    };
    match req {
        // VT_OPENQRY: the first free VT.
        0x5600 => put(mem, &2u32.to_le_bytes()),
        // VT_GETMODE: VT_AUTO, no signals.
        0x5601 => put(mem, &[0u8; 8]),
        // VT_GETSTATE: v_active, v_signal, v_state (VTs 0..2 in use).
        0x5603 => {
            let mut b = [0u8; 6];
            b[0..2].copy_from_slice(&1u16.to_le_bytes());
            b[4..6].copy_from_slice(&0b111u16.to_le_bytes());
            put(mem, &b)
        }
        // VT_SETMODE, VT_RELDISP, VT_ACTIVATE, VT_WAITACTIVE, VT_DISALLOCATE,
        // VT_SETACTIVATE: done at once.
        0x5602 | 0x5605..=0x5608 | 0x560f => 0,
        // KDGETMODE: KD_TEXT; KDGKBMODE: K_UNICODE; KDGKBTYPE: KB_101.
        0x4b3b => put(mem, &0u32.to_le_bytes()),
        0x4b44 => put(mem, &3u32.to_le_bytes()),
        0x4b33 => put(mem, &[2]),
        // KDSETMODE, KDSKBMODE, KDSKBMUTE, KDSETLED, KDGETLED's set twin.
        0x4b3a | 0x4b45 | 0x4b51 | 0x4b32 => 0,
        0x4b31 => put(mem, &[0]),
        // TCGETS: a raw line (CS8 | CREAD | B38400).
        0x5401 => {
            let mut t = [0u8; 36];
            t[8..12].copy_from_slice(&(0o60 | 0o200 | 0o17u32).to_le_bytes());
            put(mem, &t)
        }
        // TCSETS*, TCFLSH, TIOCSCTTY and the rest of the line's.
        0x5402..=0x540f => 0,
        _ if (req >> 8) & 0xff == u32::from(b'V') || (req >> 8) & 0xff == u32::from(b'K') => {
            let _ = n;
            err(Errno::EINVAL)
        }
        _ => err(Errno::ENOTTY),
    }
}

/// The devices' turn between slices: being installed keeps the scheduler
/// polling while the guest waits on a vblank or input (nothing else wakes
/// it), and a connector whose modes changed is announced.
pub(super) struct ConsoleService {
    screen: Kms,
    pub(super) epoch: u64,
    pub(super) seqnum: u64,
}

impl Service for ConsoleService {
    fn snapshot_service(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn service(&mut self, kernel: &Kernel) {
        use crate::console::Screen;
        let _ = self.screen.generation(); // completes what is due
        let epoch = self.screen.epoch();
        if epoch != self.epoch {
            self.epoch = epoch;
            self.seqnum += 1;
            kernel.console_uevent(self.seqnum);
        }
    }
}

impl Kernel {
    /// Tell the guest `card0`'s connector changed: a `change` uevent with
    /// `HOTPLUG=1`, as udev would rebroadcast it, to every `NETLINK_KOBJECT_
    /// UEVENT` listener.
    pub(super) fn console_uevent(&self, seqnum: u64) {
        let props = [
            "ACTION=change".to_string(),
            "DEVPATH=/devices/platform/nixvm-kms/drm/card0".into(),
            "SUBSYSTEM=drm".into(),
            "HOTPLUG=1".into(),
            "CONNECTOR=33".into(),
            "DEVNAME=/dev/dri/card0".into(),
            "DEVTYPE=drm_minor".into(),
            "MAJOR=226".into(),
            "MINOR=0".into(),
            format!("SEQNUM={seqnum}"),
            "ID_SEAT=seat0".into(),
            "TAGS=:seat:master-of-seat:".into(),
        ];
        self.net.lock().unwrap().uevent_broadcast(
            "change@/devices/platform/nixvm-kms/drm/card0",
            &props,
            "drm",
            "drm_minor",
        );
    }
}
