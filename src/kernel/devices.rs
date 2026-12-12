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
        self.console_devs
            .set(devs.clone())
            .map_err(|_| err(Errno::EBUSY))?;
        let off = self.mono.offset_ns();
        devs.screen.attach(off, Arc::clone(&self.io_events));
        devs.input.attach(off, Arc::clone(&self.io_events));
        self.console_nodes(devs);
        self.add_service(Box::new(ConsoleService {
            screen: devs.screen.clone(),
            epoch: devs.screen.epoch(),
            seqnum: 0,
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
            (
                "drm/card0/card0-Virtual-1/edid".into(),
                DevNode::File(Vec::new()),
            ),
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
        }
    }

    /// `write`.
    pub(super) fn write(&self, cx: &ServiceCtx, buf: u64, count: u64, mem: &GuestMemory) -> i64 {
        match self {
            Self::Evdev(f) => f.write(cx, buf, count, mem),
            Self::Kms(_) | Self::DmaBuf(_) => err(Errno::EINVAL),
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
        }
    }

    /// `poll` readiness.
    pub(super) fn poll(&self) -> u32 {
        match self {
            Self::Kms(f) => f.poll(),
            Self::Evdev(f) => f.poll(),
            Self::DmaBuf(_) => 0x1 | 0x4,
        }
    }

    pub(super) fn set_nonblock(&self, nb: bool) {
        match self {
            Self::Kms(f) => f.set_nonblock(nb),
            Self::Evdev(f) => f.set_nonblock(nb),
            Self::DmaBuf(_) => {}
        }
    }

    pub(super) fn nonblock(&self) -> bool {
        match self {
            Self::Kms(f) => f.nonblock(),
            Self::Evdev(f) => f.nonblock(),
            Self::DmaBuf(_) => false,
        }
    }

    /// The pages a `mmap` at `offset` of `len` bytes maps, and the page of
    /// them it starts at.
    pub(super) fn mapping(&self, offset: u64, len: u64) -> Option<(Arc<FileObj>, u64)> {
        match self {
            Self::Kms(f) => f.mapping(offset, len),
            Self::DmaBuf(b) => b.mapping(offset, len),
            Self::Evdev(_) => None,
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
        }
    }

    /// `fstat`.
    pub(super) fn attrs(&self) -> Attrs {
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
        };
        Attrs {
            kind,
            size,
            mode,
            uid: 0,
            gid: 0,
            atime: 0,
            mtime: 0,
            inode,
            nlink: 1,
            rdev,
            dev: if matches!(self, Self::DmaBuf(_)) {
                0xd
            } else {
                6
            },
            blocks: None,
        }
    }
}

/// The devices' turn between slices: being installed keeps the scheduler
/// polling while the guest waits on a vblank or input (nothing else wakes
/// it), and a connector whose modes changed is announced.
struct ConsoleService {
    screen: Kms,
    epoch: u64,
    seqnum: u64,
}

impl Service for ConsoleService {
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
