//! `/dev/dri/card0`: a KMS display for a guest's own X server or Wayland
//! compositor (Xorg's modesetting driver, weston's and wlroots' DRM
//! backends), shown to the outside world through [`crate::console`].
//!
//! The device is the smallest real one: one CRTC, one encoder, one virtual
//! connector (`Virtual-1`), a primary and a cursor plane. The connector
//! offers the frontend's size as its preferred mode and the usual standard
//! modes besides; when the frontend's viewport changes
//! ([`Screen::request_size`]) the preferred mode follows and a hotplug
//! event tells compositors to look again — as a monitor swap: the
//! connector reads disconnected (no modes) until a client has looked (or a
//! second has passed), then connected with the new modes, a second
//! hotplug. (weston ignores a connected head's new modes; a reconnected one
//! it enables at its preferred mode. Xorg's RandR and wlroots see either.)
//! Its EDID (the `EDID` property,
//! and sysfs `edid`) is a monitor "nixvm" of EDID 1.4 whose preferred
//! timing is that mode, with the standard modes as established and
//! standard timings; a new size makes a new one.
//!
//! What a client can do is what those servers use: the mode-object queries
//! (`GETRESOURCES`, `GETCONNECTOR`, `GETENCODER`, `GETCRTC`, the plane and
//! property ioctls, property blobs), legacy modesetting (`SETCRTC`,
//! `PAGE_FLIP`, `CURSOR`/`CURSOR2`, `SETPLANE`, gamma), atomic commits
//! (`TEST_ONLY`, `NONBLOCK`, `ALLOW_MODESET`, `PAGE_FLIP_EVENT`),
//! framebuffers (`ADDFB`, `ADDFB2` in XRGB/ARGB/XBGR/ABGR 8888 with the
//! linear modifier, `RMFB`, `CLOSEFB`, `GETFB`, `GETFB2`, `DIRTYFB`), dumb
//! buffers, PRIME (a dumb buffer exported as a dma-buf and imported back,
//! and — with the `gpu` feature — a buffer rendered on the virgl render
//! node imported for scanout), master (the first opener is master;
//! `SET_MASTER`/`DROP_MASTER`), and vblank: a virtual 60 Hz vblank whose
//! events (`FLIP_COMPLETE`, `VBLANK` from `WAIT_VBLANK`) are `read` from
//! the descriptor with `CLOCK_MONOTONIC` timestamps.
//!
//! A commit takes effect at once — the next [`Screen::frame`] shows it — and
//! completes (its event is readable, another may follow) at the next
//! vblank. The frame the frontend sees is the CRTC's primary plane with the
//! cursor plane blended over it, read from the framebuffers' pages (or, for
//! a GPU buffer, from the host's copy) when the frontend asks for it.

#![allow(clippy::match_same_arms)] // ioctl tables: one arm per request

pub(super) mod snapshot;

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::{Errno, Fd, Kernel, ServiceCtx, err};
use crate::console::{Frame, PixelFormat, Screen};
use crate::vcpu::GuestMemory;
use crate::vcpu::filemap::FileObj;
use crate::vcpu::mem::PAGE_SIZE;

/// The primary node's guest path.
pub const CARD_NODE: &str = "/dev/dri/card0";
/// `DRM_MAJOR` and the primary node's minor.
pub const DRM_MAJOR: u64 = 226;
pub const CARD_MINOR: u64 = 0;

/// `st_rdev` of `card0` (glibc's `makedev` encoding).
#[must_use]
pub const fn card_rdev() -> u64 {
    ((DRM_MAJOR & 0xfff) << 8) | (CARD_MINOR & 0xff)
}

// Mode object ids.
const CRTC: u32 = 31;
const ENCODER: u32 = 32;
const CONNECTOR: u32 = 33;
const PRIMARY: u32 = 34;
const CURSOR: u32 = 35;
/// Where framebuffer and blob ids start.
const FIRST_ID: u32 = 100;

// Property ids.
const P_EDID: u32 = 1;
const P_DPMS: u32 = 2;
const P_LINK_STATUS: u32 = 3;
const P_NON_DESKTOP: u32 = 4;
const P_CONN_CRTC_ID: u32 = 5;
const P_ACTIVE: u32 = 10;
const P_MODE_ID: u32 = 11;
const P_TYPE: u32 = 20;
const P_FB_ID: u32 = 21;
const P_CRTC_ID: u32 = 22;
const P_SRC_X: u32 = 23;
const P_SRC_Y: u32 = 24;
const P_SRC_W: u32 = 25;
const P_SRC_H: u32 = 26;
const P_CRTC_X: u32 = 27;
const P_CRTC_Y: u32 = 28;
const P_CRTC_W: u32 = 29;
const P_CRTC_H: u32 = 30;
const P_IN_FORMATS: u32 = 31;
const P_DAMAGE_CLIPS: u32 = 32;

// `DRM_MODE_OBJECT_*`.
const OBJ_CRTC: u32 = 0xcccc_cccc;
const OBJ_CONNECTOR: u32 = 0xc0c0_c0c0;
const OBJ_ENCODER: u32 = 0xe0e0_e0e0;
const OBJ_FB: u32 = 0xfbfb_fbfb;
const OBJ_PLANE: u32 = 0xeeee_eeee;
const OBJ_ANY: u32 = 0;

// `DRM_MODE_PROP_*`.
const PROP_RANGE: u32 = 2;
const PROP_IMMUTABLE: u32 = 4;
const PROP_ENUM: u32 = 8;
const PROP_BLOB: u32 = 16;
const PROP_OBJECT: u32 = 1 << 6;
const PROP_SIGNED_RANGE: u32 = 2 << 6;
const PROP_ATOMIC: u32 = 0x8000_0000;

// Pixel formats (fourcc).
const fn fourcc(c: [u8; 4]) -> u32 {
    u32::from_le_bytes(c)
}
const XRGB8888: u32 = fourcc(*b"XR24");
const ARGB8888: u32 = fourcc(*b"AR24");
const XBGR8888: u32 = fourcc(*b"XB24");
const ABGR8888: u32 = fourcc(*b"AB24");
const FORMATS: [u32; 4] = [XRGB8888, ARGB8888, XBGR8888, ABGR8888];
const CURSOR_FORMATS: [u32; 1] = [ARGB8888];
const MOD_LINEAR: u64 = 0;

/// The largest buffer a guest may make, and mode dimensions.
const MAX_BO: u64 = 1 << 30;
const MAX_DIM: u32 = 8192;
/// The cursor's size (`DRM_CAP_CURSOR_WIDTH`/`HEIGHT`).
const CURSOR_SIZE: u32 = 64;
const GAMMA_SIZE: u32 = 256;
/// The virtual vblank's period: 60 Hz.
const VBLANK_NS: u64 = 16_666_667;
/// Events a file may have waiting before more are dropped.
const MAX_EVENTS: usize = 128;
/// The most framebuffers there may be at once, and the most buffer
/// handles one file may have: host memory a guest fills by the call. (A
/// desktop has a few dozen of each. Property blobs are bounded by what
/// they hold: see `Blob::MOST`.)
const MAX_FBS: usize = 4096;
pub(super) const MAX_HANDLES: usize = 1 << 16;

/// The next handle of a file after `next` that `used` says is free, and
/// the one to start from next time: handles count up, and come round to 1
/// (0 is no handle) once a guest has had four billion of them.
pub(super) fn next_handle(next: &mut u32, used: impl Fn(u32) -> bool) -> u32 {
    loop {
        let h = (*next).max(1);
        *next = h.checked_add(1).unwrap_or(1);
        if !used(h) {
            return h;
        }
    }
}
/// The standard modes the connector offers besides its preferred one.
const STANDARD_MODES: [(u32, u32); 15] = [
    (3840, 2160),
    (2560, 1600),
    (2560, 1440),
    (1920, 1200),
    (1920, 1080),
    (1680, 1050),
    (1600, 900),
    (1440, 900),
    (1366, 768),
    (1280, 1024),
    (1280, 800),
    (1280, 720),
    (1024, 768),
    (800, 600),
    (640, 480),
];

// Error numbers.
const ENOENT: i32 = 2;
const EBADF: i32 = 9;
const ENOMEM: i32 = 12;
const EACCES: i32 = 13;
const EFAULT: i32 = 14;
const EBUSY: i32 = 16;
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;
const ERANGE: i32 = 34;

fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
fn le64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}
fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}
fn put32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn put16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

/// A rectangle of the screen: `(x, y, w, h)`.
type Rect = (u32, u32, u32, u32);

/// A `struct drm_mode_modeinfo`, kept as the guest's bytes (clients
/// compare modes byte for byte).
#[derive(Clone, Copy, PartialEq, Eq)]
struct Mode([u8; 68]);

impl std::fmt::Debug for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Mode({}x{})", self.w(), self.h())
    }
}

impl Mode {
    /// A 60 Hz mode `w` × `h` with reduced-blanking-like timings.
    fn new(w: u32, h: u32, preferred: bool) -> Self {
        let (htotal, vtotal) = (w + 160, h + 35);
        // In kHz, a whole number of the 10 kHz an EDID counts in.
        let clock = (u64::from(htotal) * u64::from(vtotal) * 60).div_ceil(10_000) * 10;
        let mut b = [0u8; 68];
        put32(&mut b, 0, clock as u32);
        for (off, v) in [
            (4, w),
            (6, w + 48),
            (8, w + 80),
            (10, htotal),
            (12, 0),
            (14, h),
            (16, h + 3),
            (18, h + 9),
            (20, vtotal),
            (22, 0),
        ] {
            put16(&mut b, off, v as u16);
        }
        put32(&mut b, 24, 60);
        // DRM_MODE_FLAG_PHSYNC | DRM_MODE_FLAG_NVSYNC.
        put32(&mut b, 28, 1 | 8);
        // DRM_MODE_TYPE_DRIVER, and PREFERRED.
        put32(&mut b, 32, 1 << 6 | if preferred { 1 << 3 } else { 0 });
        let name = format!("{w}x{h}");
        b[36..36 + name.len()].copy_from_slice(name.as_bytes());
        Self(b)
    }

    fn from_bytes(b: &[u8]) -> Option<Self> {
        let m = Self(b.try_into().ok()?);
        (m.w() > 0 && m.h() > 0 && m.w() <= MAX_DIM && m.h() <= MAX_DIM).then_some(m)
    }

    fn w(&self) -> u32 {
        u32::from(le16(&self.0, 4))
    }
    fn h(&self) -> u32 {
        u32::from(le16(&self.0, 14))
    }
    /// The pixel clock, kHz.
    fn clock(&self) -> u32 {
        le32(&self.0, 0)
    }
    /// `(hsync_start, hsync_end, htotal, vsync_start, vsync_end, vtotal)`.
    fn timings(&self) -> [u32; 6] {
        [6, 8, 10, 16, 18, 20].map(|o| u32::from(le16(&self.0, o)))
    }
}

/// The modes [`edid`] lists as standard timings (8 at most): those of
/// [`STANDARD_MODES`] with an aspect ratio an EDID can say and a width it
/// can hold, other than the three established ones.
const EDID_STANDARD: [(u32, u32); 8] = [
    (1920, 1200),
    (1920, 1080),
    (1680, 1050),
    (1600, 900),
    (1440, 900),
    (1280, 1024),
    (1280, 800),
    (1280, 720),
];

/// The connector's EDID 1.4 (`EDID` property, sysfs `edid`): a monitor
/// named "nixvm" whose preferred (first detailed) timing is `pref`'s, with
/// 640×480, 800×600 and 1024×768 established and [`EDID_STANDARD`] as
/// standard timings, its size at 96 dpi, sRGB, and range limits covering
/// every mode the connector offers.
fn edid(pref: &Mode, modes: &[Mode]) -> Vec<u8> {
    let mut e = vec![0u8; 128];
    e[0..8].copy_from_slice(&[0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0]);
    // Manufacturer "NXV", an unassigned PnP id (three 5-bit letters, big-endian), product 1,
    // week 1 of 2026, EDID 1.4.
    let pnp = b"NIX"
        .iter()
        .fold(0u16, |a, c| a << 5 | u16::from(c - b'A' + 1));
    e[8..10].copy_from_slice(&pnp.to_be_bytes());
    e[10..12].copy_from_slice(&1u16.to_le_bytes());
    (e[16], e[17], e[18], e[19]) = (1, (2026 - 1990) as u8, 1, 4);
    // Digital, 8 bits per colour.
    e[20] = 0x80 | 0x20;
    // Its size: the preferred mode at 96 dpi.
    let mm = |px: u32| (px * 254).div_ceil(960);
    let (wmm, hmm) = (mm(pref.w()), mm(pref.h()));
    e[21] = wmm.div_ceil(10).clamp(1, 255) as u8;
    e[22] = hmm.div_ceil(10).clamp(1, 255) as u8;
    // Gamma 2.2; RGB 4:4:4, sRGB, the first detailed timing preferred.
    e[23] = 120;
    e[24] = 0x06;
    // sRGB's chromaticity.
    e[25..35].copy_from_slice(&[0xee, 0x91, 0xa3, 0x54, 0x4c, 0x99, 0x26, 0x0f, 0x50, 0x54]);
    // Established: 640×480@60, 800×600@60, 1024×768@60.
    (e[35], e[36], e[37]) = (0x21, 0x08, 0);
    for (i, slot) in e[38..54].as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let Some(&(w, h)) = EDID_STANDARD.get(i) else {
            slot.copy_from_slice(&[1, 1]);
            continue;
        };
        let aspect: u8 = if w * 10 == h * 16 {
            0 // 16:10
        } else if w * 3 == h * 4 {
            1 // 4:3
        } else if w * 4 == h * 5 {
            2 // 5:4
        } else {
            3 // 16:9
        };
        slot.copy_from_slice(&[(w / 8 - 31) as u8, aspect << 6]);
    }
    // The preferred mode, or (too big to say) the largest standard one.
    let dtd_mode = std::iter::once(*pref)
        .chain(STANDARD_MODES.iter().map(|&(w, h)| Mode::new(w, h, false)))
        .find(|m| m.w() < 4096 && m.h() < 4096 && m.clock() / 10 <= 0xffff)
        .unwrap_or(*pref);
    e[54..72].copy_from_slice(&detailed_timing(&dtd_mode, wmm, hmm));
    // The monitor's name.
    let mut name = [b' '; 13];
    name[..6].copy_from_slice(b"nixvm\n");
    e[72..77].copy_from_slice(&[0, 0, 0, 0xfc, 0]);
    e[77..90].copy_from_slice(&name);
    // Range limits: 50-70 Hz, and the line rates and clock of every mode.
    let khz = |m: &Mode| m.clock() / m.timings()[2].max(1);
    let hmin = modes.iter().map(khz).min().unwrap_or(30).clamp(1, 255);
    let hmax = modes.iter().map(khz).max().unwrap_or(80).clamp(hmin, 255);
    let max_clock = modes.iter().map(Mode::clock).max().unwrap_or(0);
    let clock10 = max_clock.div_ceil(10_000).clamp(1, 255);
    e[90..108].copy_from_slice(&[
        0,
        0,
        0,
        0xfd,
        0,
        50,
        70,
        hmin as u8,
        hmax as u8,
        clock10 as u8,
        // Range limits only; no timing formula.
        0x01,
        0x0a,
        0x20,
        0x20,
        0x20,
        0x20,
        0x20,
        0x20,
    ]);
    // A dummy descriptor.
    e[108..126].copy_from_slice(&[0, 0, 0, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    // No extensions; the checksum.
    e[126] = 0;
    let sum = e[..127].iter().fold(0u8, |a, b| a.wrapping_add(*b));
    e[127] = 0u8.wrapping_sub(sum);
    e
}

/// An EDID detailed timing descriptor for `m`, `wmm` × `hmm` mm.
fn detailed_timing(m: &Mode, wmm: u32, hmm: u32) -> [u8; 18] {
    let [hss, hse, ht, vss, vse, vt] = m.timings();
    let (w, h) = (m.w(), m.h());
    let (hblank, vblank) = (ht - w, vt - h);
    let (hfp, hsw, vfp, vsw) = (hss - w, hse - hss, vss - h, vse - vss);
    let lo = |v: u32| (v & 0xff) as u8;
    let mut d = [0u8; 18];
    d[0..2].copy_from_slice(&((m.clock() / 10) as u16).to_le_bytes());
    d[2] = lo(w);
    d[3] = lo(hblank);
    d[4] = ((w >> 8 & 0xf) << 4 | (hblank >> 8 & 0xf)) as u8;
    d[5] = lo(h);
    d[6] = lo(vblank);
    d[7] = ((h >> 8 & 0xf) << 4 | (vblank >> 8 & 0xf)) as u8;
    d[8] = lo(hfp);
    d[9] = lo(hsw);
    d[10] = ((vfp & 0xf) << 4 | (vsw & 0xf)) as u8;
    d[11] =
        ((hfp >> 8 & 3) << 6 | (hsw >> 8 & 3) << 4 | (vfp >> 4 & 3) << 2 | (vsw >> 4 & 3)) as u8;
    let (wmm, hmm) = (wmm.min(0xfff), hmm.min(0xfff));
    d[12] = lo(wmm);
    d[13] = lo(hmm);
    d[14] = ((wmm >> 8) << 4 | (hmm >> 8)) as u8;
    // Digital separate sync, +hsync, -vsync (the mode's flags).
    d[17] = 0x18 | 0x02;
    d
}

/// A buffer object: a dumb buffer's pages, or a GPU buffer imported from
/// the render node.
#[derive(Debug)]
pub struct Bo {
    obj: Arc<FileObj>,
    size: u64,
    /// The render node's dma-buf it was imported from: the pixels are the
    /// host's copy of that resource.
    #[cfg(feature = "gpu")]
    gpu: Option<super::drm::DmaBuf>,
}

impl Bo {
    /// The pages behind map offset `offset` (page-aligned, `len` bytes
    /// within the buffer), and the page of them it starts at.
    fn mapping(&self, offset: u64, len: u64) -> Option<(Arc<FileObj>, u64)> {
        (offset.is_multiple_of(PAGE_SIZE) && offset.checked_add(len)? <= self.size)
            .then(|| (Arc::clone(&self.obj), offset / PAGE_SIZE))
    }

    #[cfg(feature = "gpu")]
    fn same(&self, other: &Self) -> bool {
        match (&self.gpu, &other.gpu) {
            (Some(a), Some(b)) => a.resource() == b.resource(),
            _ => std::ptr::eq(self, other),
        }
    }
    #[cfg(not(feature = "gpu"))]
    fn same(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

/// A dma-buf exported from `card0` (a dumb buffer): mappable, and imported
/// back by `card0` as the same buffer.
#[derive(Debug, Clone)]
pub struct KmsDmaBuf(pub(super) Arc<Bo>);

impl KmsDmaBuf {
    /// Its size in bytes.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.0.size
    }
    /// One inode per buffer.
    #[must_use]
    pub fn inode(&self) -> u64 {
        0x444d_4b42_0000_0000 | (Arc::as_ptr(&self.0) as u64 >> 4 & 0xffff_ffff)
    }
    pub(super) fn mapping(&self, offset: u64, len: u64) -> Option<(Arc<FileObj>, u64)> {
        self.0.mapping(offset, len)
    }
}

/// A framebuffer.
#[derive(Debug)]
struct Fb {
    id: u32,
    /// The file that made it (0: the kernel, for a legacy cursor).
    owner: usize,
    width: u32,
    height: u32,
    format: u32,
    pitch: u32,
    offset: u32,
    modifier: Option<u64>,
    bo: Arc<Bo>,
}

/// A plane's state.
#[derive(Debug, Clone, Default)]
struct PlaneState {
    fb: Option<Arc<Fb>>,
    on_crtc: bool,
    /// Source rectangle in the framebuffer, 16.16 fixed point.
    src: [u32; 4],
    /// Where it goes on the CRTC.
    dst: (i32, i32, u32, u32),
}

/// What a commit sets.
#[derive(Debug, Clone)]
struct ModeState {
    active: bool,
    mode: Option<Mode>,
    /// The blob holding `mode` (the CRTC's `MODE_ID`).
    mode_blob: u32,
    /// The connector is on the CRTC.
    connected: bool,
    dpms: u64,
    primary: PlaneState,
    cursor: PlaneState,
}

/// A commit waiting for its vblank.
#[derive(Debug)]
struct Pending {
    due_ns: u64,
    seq: u64,
    event: Option<(Weak<FileInner>, u64)>,
}

/// A vblank event asked for with `WAIT_VBLANK`.
#[derive(Debug)]
struct VblankWait {
    seq: u64,
    file: Weak<FileInner>,
    user_data: u64,
}

#[derive(Debug)]
struct Blob {
    data: Vec<u8>,
    /// The file that made it; 0 for the kernel's own.
    owner: usize,
}

impl Blob {
    /// What the blobs files make may cost in all. Linux charges a blob to
    /// its maker's memory cgroup (`drm_property_create_blob`:
    /// GFP_KERNEL_ACCOUNT); here the device holds so much of them, and
    /// past it `CREATEPROPBLOB` is ENOMEM, as an allocation that fails is.
    const MOST: usize = 64 << 20;

    /// What a blob a file made counts for: its data and what keeping it
    /// takes. The kernel's own count for nothing.
    fn cost(&self) -> usize {
        if self.owner == 0 {
            0
        } else {
            self.data.len() + 128
        }
    }
}

/// The device's state.
#[derive(Debug)]
struct State {
    /// The connector's preferred size: the frontend's.
    pref: (u32, u32),
    modes: Vec<Mode>,
    /// Bumped when the connector's modes change (a hotplug to announce).
    epoch: u64,
    /// The `EDID` property's blob (the kernel's own, replaced as the
    /// preferred mode changes).
    edid: u32,
    /// The connector reads disconnected after a new size, since this
    /// (device clock, ns), and since when a client has seen it so.
    unplugged: Option<(u64, Option<u64>)>,
    ms: ModeState,
    fbs: HashMap<u32, Arc<Fb>>,
    blobs: HashMap<u32, Blob>,
    /// What the blobs files made cost in all (see [`Blob::cost`]).
    blobs_held: usize,
    in_formats: (u32, u32),
    next_id: u32,
    master: Option<usize>,
    pending: Option<Pending>,
    waits: Vec<VblankWait>,
    /// Events due, to hand to their files once the device is unlocked.
    outbox: Vec<(Weak<FileInner>, Vec<u8>)>,
    /// When vblank 0 was (device clock, ns).
    base_ns: u64,
    generation: u64,
    /// The damage of recent generations: `None` means all of it.
    damage: VecDeque<(u64, Option<Vec<Rect>>)>,
    /// The frame as last composed, and the generation it shows.
    frame: Vec<u8>,
    frame_size: (u32, u32),
    composed: u64,
    /// Whether anything has been shown yet.
    shown_any: bool,
}

struct KmsInner {
    st: Mutex<State>,
    /// A frontend may advance vblank while the guest is stopped. Serialize
    /// the transfer from the outbox to file queues with snapshot capture.
    delivery: Mutex<()>,
    /// Added to the host's monotonic clock: the guest's `CLOCK_MONOTONIC`.
    clock_off: AtomicI64,
    /// Ticked when the guest has something new to look at (an event): the
    /// kernel's I/O counter, so the schedulers look again.
    wake: Mutex<Option<Arc<AtomicU64>>>,
    next_file: AtomicU64,
}

/// The KMS display: what the guest drives through `/dev/dri/card0`, and the
/// [`Screen`] a frontend shows. Cheap to clone.
#[derive(Clone)]
pub struct Kms(Arc<KmsInner>);

impl std::fmt::Debug for Kms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (w, h) = self.size();
        f.debug_struct("Kms")
            .field("width", &w)
            .field("height", &h)
            .finish_non_exhaustive()
    }
}

/// `drm_format_modifier_blob` for `formats`, all with the linear modifier.
fn in_formats_blob(formats: &[u32]) -> Vec<u8> {
    let n = formats.len() as u32;
    let fmt_off = 24u32;
    let mod_off = (fmt_off + 4 * n).next_multiple_of(8);
    let mut b = vec![0u8; mod_off as usize + 24];
    put32(&mut b, 0, 1); // version
    put32(&mut b, 8, n);
    put32(&mut b, 12, fmt_off);
    put32(&mut b, 16, 1);
    put32(&mut b, 20, mod_off);
    for (i, f) in formats.iter().enumerate() {
        put32(&mut b, fmt_off as usize + 4 * i, *f);
    }
    let m = mod_off as usize;
    put64(&mut b, m, (1u64 << n) - 1);
    put32(&mut b, m + 8, 0);
    put64(&mut b, m + 16, MOD_LINEAR);
    b
}

fn modes_for(w: u32, h: u32) -> Vec<Mode> {
    let mut v = vec![Mode::new(w, h, true)];
    v.extend(
        STANDARD_MODES
            .iter()
            .filter(|&&(mw, mh)| (mw, mh) != (w, h))
            .map(|&(mw, mh)| Mode::new(mw, mh, false)),
    );
    v
}

impl Kms {
    /// A display whose connector prefers `width` × `height`.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let (width, height) = (width.clamp(1, MAX_DIM), height.clamp(1, MAX_DIM));
        let mut blobs = HashMap::new();
        blobs.insert(
            FIRST_ID,
            Blob {
                data: in_formats_blob(&FORMATS),
                owner: 0,
            },
        );
        blobs.insert(
            FIRST_ID + 1,
            Blob {
                data: in_formats_blob(&CURSOR_FORMATS),
                owner: 0,
            },
        );
        let modes = modes_for(width, height);
        blobs.insert(
            FIRST_ID + 2,
            Blob {
                data: edid(&modes[0], &modes),
                owner: 0,
            },
        );
        let st = State {
            pref: (width, height),
            modes,
            epoch: 0,
            edid: FIRST_ID + 2,
            unplugged: None,
            ms: ModeState {
                active: false,
                mode: None,
                mode_blob: 0,
                connected: false,
                dpms: 0,
                primary: PlaneState::default(),
                cursor: PlaneState::default(),
            },
            fbs: HashMap::new(),
            blobs,
            blobs_held: 0,
            in_formats: (FIRST_ID, FIRST_ID + 1),
            next_id: FIRST_ID + 3,
            master: None,
            pending: None,
            waits: Vec::new(),
            outbox: Vec::new(),
            base_ns: 0,
            generation: 1,
            damage: VecDeque::new(),
            frame: Vec::new(),
            frame_size: (0, 0),
            composed: 0,
            shown_any: false,
        };
        let k = Self(Arc::new(KmsInner {
            st: Mutex::new(st),
            delivery: Mutex::new(()),
            clock_off: AtomicI64::new(0),
            wake: Mutex::new(None),
            next_file: AtomicU64::new(1),
        }));
        k.0.st.lock().unwrap().base_ns = k.now_ns();
        k
    }

    /// The device's clock: the guest's `CLOCK_MONOTONIC`, in ns.
    fn now_ns(&self) -> u64 {
        let host = i128::try_from(crate::clock::now_monotonic().as_nanos()).unwrap_or(i128::MAX);
        u64::try_from(host + i128::from(self.0.clock_off.load(Ordering::Relaxed))).unwrap_or(0)
    }

    /// Run on the guest's clock (`off` ns from the host's monotonic one),
    /// and tick `wake` when there is something new for the guest.
    pub(super) fn attach(&self, off: i64, wake: Arc<AtomicU64>) {
        self.0.clock_off.store(off, Ordering::Relaxed);
        self.0.st.lock().unwrap().base_ns = self.now_ns();
        *self.0.wake.lock().unwrap() = Some(wake);
    }

    fn wake(&self) {
        if let Some(w) = &*self.0.wake.lock().unwrap() {
            w.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The connector's modes changed this many times: the services send a
    /// hotplug event when it moves.
    pub(super) fn epoch(&self) -> u64 {
        self.replug();
        self.0.st.lock().unwrap().epoch
    }

    /// Plug the connector back in once a client has seen it out (and had a
    /// moment to act on it), or a second after it went: another hotplug.
    fn replug(&self) {
        const SETTLE_NS: u64 = 100_000_000;
        const MAX_NS: u64 = 1_000_000_000;
        let now = self.now_ns();
        let mut st = self.0.st.lock().unwrap();
        if let Some((since, seen)) = st.unplugged
            && (seen.is_some_and(|s| now >= s + SETTLE_NS) || now >= since + MAX_NS)
        {
            st.unplugged = None;
            st.epoch += 1;
            drop(st);
            self.wake();
        }
    }

    /// Plug the connector back in now (tests).
    #[cfg(test)]
    pub(super) fn replug_now(&self) {
        let mut st = self.0.st.lock().unwrap();
        if st.unplugged.take().is_some() {
            st.epoch += 1;
        }
    }

    /// The connector's `status`, `modes`, `enabled` and `dpms` as sysfs
    /// shows them.
    pub(super) fn sysfs_attr(&self, name: &str) -> Vec<u8> {
        let st = self.0.st.lock().unwrap();
        match name {
            "status" => if st.unplugged.is_some() {
                "disconnected\n"
            } else {
                "connected\n"
            }
            .as_bytes()
            .to_vec(),
            "modes" | "edid" if st.unplugged.is_some() => Vec::new(),
            "enabled" => if st.ms.connected {
                "enabled\n"
            } else {
                "disabled\n"
            }
            .as_bytes()
            .to_vec(),
            "dpms" => if st.ms.dpms == 0 { "On\n" } else { "Off\n" }
                .as_bytes()
                .to_vec(),
            "edid" => st
                .blobs
                .get(&st.edid)
                .map(|b| b.data.clone())
                .unwrap_or_default(),
            "modes" => st
                .modes
                .iter()
                .fold(String::new(), |mut s, m| {
                    use std::fmt::Write;
                    let _ = writeln!(s, "{}x{}", m.w(), m.h());
                    s
                })
                .into_bytes(),
            _ => Vec::new(),
        }
    }

    /// Complete what is due: commits whose vblank has come (their events
    /// go to their files) and vblank waits. Returns whether any event was
    /// queued.
    fn tick(&self) -> bool {
        let _delivery = self.0.delivery.lock().unwrap();
        let now = self.now_ns();
        let out = {
            let mut st = self.0.st.lock().unwrap();
            st.tick(now);
            std::mem::take(&mut st.outbox)
        };
        // Delivered with the device unlocked: the last reference to a file
        // may go here, and its release locks the device.
        let mut fired = false;
        for (file, e) in out {
            if let Some(file) = file.upgrade() {
                file.push_event(e);
                fired = true;
            }
        }
        if fired {
            self.wake();
        }
        fired
    }

    /// The current frame as a PNG, if there is a picture.
    #[must_use]
    pub fn png(&self) -> Option<Vec<u8>> {
        let mut out = None;
        self.frame(0, &mut |f| {
            let mut rgba = Vec::with_capacity(f.width as usize * f.height as usize * 4);
            for y in 0..f.height as usize {
                let row = &f.data[y * f.stride as usize..][..f.width as usize * 4];
                for p in row.as_chunks::<4>().0 {
                    rgba.extend_from_slice(&[p[2], p[1], p[0], 0xff]);
                }
            }
            out = Some(crate::display::png::encode_rgba(&rgba, f.width, f.height));
        })?;
        out
    }
}

impl State {
    fn vblank_seq(&self, now: u64) -> u64 {
        now.saturating_sub(self.base_ns) / VBLANK_NS
    }

    fn vblank_time(&self, seq: u64) -> u64 {
        self.base_ns + seq * VBLANK_NS
    }

    /// The next vblank after `now`: its number and time.
    fn next_vblank(&self, now: u64) -> (u64, u64) {
        let seq = self.vblank_seq(now) + 1;
        (seq, self.vblank_time(seq))
    }

    /// Move what is due to [`Self::outbox`]: the events of commits whose
    /// vblank has come, and of vblank waits. Whether there were any.
    fn tick(&mut self, now: u64) -> bool {
        let before = self.outbox.len();
        if self.pending.as_ref().is_some_and(|p| p.due_ns <= now) {
            let p = self.pending.take().unwrap();
            if let Some((file, user_data)) = p.event {
                self.outbox
                    .push((file, vblank_event(2, user_data, p.due_ns, p.seq)));
            }
        }
        let seq = self.vblank_seq(now);
        let mut i = 0;
        while i < self.waits.len() {
            if self.waits[i].seq <= seq {
                let w = self.waits.swap_remove(i);
                let t = self.vblank_time(w.seq);
                self.outbox
                    .push((w.file, vblank_event(1, w.user_data, t, w.seq)));
            } else {
                i += 1;
            }
        }
        self.outbox.len() > before
    }

    /// An id for a new framebuffer or blob: `ENOMEM` when there are as
    /// many as there may be. Ids count up, and come round to the first
    /// (past the fixed objects' and what is still in use) once a guest has
    /// had four billion of them; `u32::MAX` is never one, which a legacy
    /// call says for "the framebuffer there is".
    fn alloc_id(&mut self) -> Result<u32, i32> {
        if self.fbs.len() >= MAX_FBS {
            return Err(ENOMEM);
        }
        loop {
            let id = self.next_id;
            self.next_id = if id >= u32::MAX - 1 { FIRST_ID } else { id + 1 };
            if !self.fbs.contains_key(&id) && !self.blobs.contains_key(&id) {
                return Ok(id);
            }
        }
    }

    /// An id for a blob the device makes for itself (the EDID, the mode a
    /// legacy call set), which replaces one: there is always room.
    fn own_id(&mut self) -> u32 {
        loop {
            let id = self.next_id;
            self.next_id = if id >= u32::MAX - 1 { FIRST_ID } else { id + 1 };
            if !self.fbs.contains_key(&id) && !self.blobs.contains_key(&id) {
                return id;
            }
        }
    }

    /// Note a change to the picture: `rects` on the screen, or all of it.
    fn damage(&mut self, rects: Option<Vec<(u32, u32, u32, u32)>>) {
        self.generation += 1;
        self.damage.push_back((self.generation, rects));
        while self.damage.len() > 32 {
            self.damage.pop_front();
        }
    }

    /// The screen's size: the mode's, or the preferred one with none.
    fn size(&self) -> (u32, u32) {
        match (self.ms.active, self.ms.mode) {
            (true, Some(m)) => (m.w(), m.h()),
            _ => self.pref,
        }
    }

    /// Damage since generation `since`, or `None` for all of it.
    fn damage_since(&self, since: u64) -> Option<Vec<(u32, u32, u32, u32)>> {
        let first = self.damage.front().map_or(u64::MAX, |d| d.0);
        if since.saturating_add(1) < first {
            return None;
        }
        let mut out = Vec::new();
        for (g, r) in &self.damage {
            if *g > since {
                out.extend_from_slice(r.as_ref()?);
            }
        }
        Some(out)
    }

    /// Compose the picture into `self.frame` (BGRX), if not already.
    fn compose(&mut self) {
        if self.composed == self.generation && !self.frame.is_empty() {
            return;
        }
        let (w, h) = self.size();
        let n = w as usize * h as usize * 4;
        self.frame.clear();
        self.frame.resize(n, 0);
        self.frame_size = (w, h);
        self.composed = self.generation;
        if !self.ms.active {
            return;
        }
        let stride = w as usize * 4;
        if let Some(fb) = self.ms.primary.fb.clone()
            && self.ms.primary.on_crtc
        {
            let p = self.ms.primary.clone();
            blit(&mut self.frame, stride, (w, h), &fb, &p, false);
        }
        if let Some(fb) = self.ms.cursor.fb.clone()
            && self.ms.cursor.on_crtc
        {
            let p = self.ms.cursor.clone();
            blit(&mut self.frame, stride, (w, h), &fb, &p, true);
        }
    }
}

/// Read row `y` (`x`, `w` pixels) of `fb` into `out`, as BGRA.
fn read_rows(fb: &Fb, x: u32, y: u32, w: u32, h: u32, out: &mut [u8]) {
    #[cfg(feature = "gpu")]
    if let Some(buf) = &fb.bo.gpu {
        if buf
            .device()
            .read_texture(buf.resource(), (x, y, w, h), out)
            .is_err()
        {
            out.fill(0);
        }
        return;
    }
    let row = w as usize * 4;
    for r in 0..h as usize {
        let off = u64::from(fb.offset)
            + (u64::from(y) + r as u64) * u64::from(fb.pitch)
            + u64::from(x) * 4;
        let dst = &mut out[r * row..(r + 1) * row];
        let n = fb.bo.obj.read(off, dst);
        dst[n..].fill(0);
    }
}

/// Draw plane `p` showing `fb` into `frame` (`size`, rows `stride` bytes),
/// over what is there with `blend` (premultiplied alpha, as KMS cursors are).
fn blit(frame: &mut [u8], stride: usize, size: (u32, u32), fb: &Fb, p: &PlaneState, blend: bool) {
    let (sx, sy) = (p.src[0] >> 16, p.src[1] >> 16);
    let (dx, dy, dw, dh) = p.dst;
    // Clip to the screen.
    let x0 = dx.max(0);
    let y0 = dy.max(0);
    let x1 = (i64::from(dx) + i64::from(dw)).min(i64::from(size.0)) as i32;
    let y1 = (i64::from(dy) + i64::from(dh)).min(i64::from(size.1)) as i32;
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let (w, h) = ((x1 - x0) as u32, (y1 - y0) as u32);
    let (fx, fy) = (sx + (x0 - dx) as u32, sy + (y0 - dy) as u32);
    if fx + w > fb.width || fy + h > fb.height {
        return;
    }
    let mut px = vec![0u8; w as usize * h as usize * 4];
    read_rows(fb, fx, fy, w, h, &mut px);
    let swap = matches!(fb.format, XBGR8888 | ABGR8888);
    let alpha = blend && matches!(fb.format, ARGB8888 | ABGR8888);
    for r in 0..h as usize {
        let src = &px[r * w as usize * 4..(r + 1) * w as usize * 4];
        let dst = &mut frame[(y0 as usize + r) * stride + x0 as usize * 4..][..w as usize * 4];
        for (d, s) in dst
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<4>().0)
        {
            let (b, g, r_, a) = if swap {
                (s[2], s[1], s[0], s[3])
            } else {
                (s[0], s[1], s[2], s[3])
            };
            if alpha {
                let inv = 255 - u32::from(a);
                let mix =
                    |c: u8, under: u8| (u32::from(c) + u32::from(under) * inv / 255).min(255) as u8;
                d[0] = mix(b, d[0]);
                d[1] = mix(g, d[1]);
                d[2] = mix(r_, d[2]);
            } else {
                d[0] = b;
                d[1] = g;
                d[2] = r_;
            }
            d[3] = 0xff;
        }
    }
}

/// A `drm_event_vblank` of `kind` (1 vblank, 2 flip complete).
fn vblank_event(kind: u32, user_data: u64, t_ns: u64, seq: u64) -> Vec<u8> {
    let mut e = vec![0u8; 32];
    put32(&mut e, 0, kind);
    put32(&mut e, 4, 32);
    put64(&mut e, 8, user_data);
    put32(&mut e, 16, (t_ns / 1_000_000_000) as u32);
    put32(&mut e, 20, (t_ns % 1_000_000_000 / 1000) as u32);
    put32(&mut e, 24, seq as u32);
    put32(&mut e, 28, CRTC);
    e
}

impl Screen for Kms {
    fn size(&self) -> (u32, u32) {
        self.0.st.lock().unwrap().size()
    }

    fn generation(&self) -> u64 {
        self.tick();
        self.0.st.lock().unwrap().generation
    }

    fn frame(&self, since: u64, show: &mut dyn FnMut(Frame<'_>)) -> Option<u64> {
        self.tick();
        let mut st = self.0.st.lock().unwrap();
        if !st.shown_any || st.generation == since {
            return None;
        }
        // A generation the screen never had (0, or a frontend's `u64::MAX`)
        // asks for all of it.
        let whole = since == 0 || since > st.generation;
        let damage = if whole {
            Vec::new()
        } else {
            st.damage_since(since).unwrap_or_default()
        };
        st.compose();
        let (w, h) = st.frame_size;
        // Within the frame, whatever the guest said changed and whatever
        // size the screen had when it said so (none left is all of it).
        let damage: Vec<(u32, u32, u32, u32)> = damage
            .into_iter()
            .filter_map(|(x, y, dw, dh)| {
                let (x1, y1) = (x.saturating_add(dw).min(w), y.saturating_add(dh).min(h));
                (x < x1 && y < y1).then(|| (x, y, x1 - x, y1 - y))
            })
            .collect();
        let damage: &[(u32, u32, u32, u32)] = &damage;
        show(Frame {
            data: &st.frame,
            width: w,
            height: h,
            stride: w * 4,
            format: PixelFormat::Bgrx8888,
            damage,
        });
        Some(st.generation)
    }

    fn capture_png(&self) -> Option<Vec<u8>> {
        self.png()
    }

    fn request_size(&self, width: u32, height: u32) {
        let (w, h) = (width.clamp(1, MAX_DIM), height.clamp(1, MAX_DIM));
        let mut st = self.0.st.lock().unwrap();
        if st.pref == (w, h) {
            return;
        }
        st.pref = (w, h);
        st.modes = modes_for(w, h);
        st.epoch += 1;
        // A new EDID, as a monitor that changed would have.
        let old = st.edid;
        st.blobs.remove(&old);
        let id = st.own_id();
        let data = edid(&st.modes[0], &st.modes);
        st.blobs.insert(id, Blob { data, owner: 0 });
        st.edid = id;
        st.unplugged = Some((self.now_ns(), None));
        drop(st);
        self.wake();
    }
}

/// An open `card0`: shared by `dup`s and `fork` copies.
#[derive(Debug, Clone)]
pub struct KmsFile(Arc<FileInner>);

struct FileInner {
    dev: Kms,
    id: usize,
    st: Mutex<FileState>,
    nonblock: AtomicBool,
}

impl std::fmt::Debug for FileInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KmsFile")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Default)]
struct FileState {
    handles: HashMap<u32, Arc<Bo>>,
    next_handle: u32,
    events: VecDeque<Vec<u8>>,
    atomic: bool,
    universal: bool,
}

impl FileInner {
    fn push_event(&self, e: Vec<u8>) {
        let mut st = self.st.lock().unwrap();
        if st.events.len() < MAX_EVENTS {
            st.events.push_back(e);
        }
    }
}

impl Drop for FileInner {
    fn drop(&mut self) {
        let mut st = self.dev.0.st.lock().unwrap();
        if st.master == Some(self.id) {
            st.master = None;
        }
        st.blobs.retain(|_, b| b.owner != self.id);
        st.blobs_held = st.blobs.values().map(Blob::cost).sum();
        let mine: Vec<u32> = st
            .fbs
            .values()
            .filter(|f| f.owner == self.id)
            .map(|f| f.id)
            .collect();
        for id in mine {
            st.remove_fb(id, true);
        }
    }
}

impl State {
    /// Take framebuffer `id` away; with `disable`, the planes showing it
    /// are turned off (and the CRTC with its primary plane), as `RMFB` does.
    fn remove_fb(&mut self, id: u32, disable: bool) {
        self.fbs.remove(&id);
        if !disable {
            return;
        }
        let uses = |p: &PlaneState| p.fb.as_ref().is_some_and(|f| f.id == id);
        if uses(&self.ms.cursor) {
            self.ms.cursor = PlaneState::default();
            self.damage(None);
        }
        if uses(&self.ms.primary) {
            self.ms.primary = PlaneState::default();
            self.ms.active = false;
            self.ms.mode = None;
            self.ms.connected = false;
            self.damage(None);
        }
    }
}

/// The ioctl numbers (`DRM_IOWR(nr, …)`).
mod nr {
    pub const VERSION: u32 = 0x00;
    pub const GET_UNIQUE: u32 = 0x01;
    pub const GET_MAGIC: u32 = 0x02;
    pub const IRQ_BUSID: u32 = 0x03;
    pub const SET_VERSION: u32 = 0x07;
    pub const MODESET_CTL: u32 = 0x08;
    pub const GEM_CLOSE: u32 = 0x09;
    pub const GEM_FLINK: u32 = 0x0a;
    pub const GEM_OPEN: u32 = 0x0b;
    pub const GET_CAP: u32 = 0x0c;
    pub const SET_CLIENT_CAP: u32 = 0x0d;
    pub const AUTH_MAGIC: u32 = 0x11;
    pub const SET_MASTER: u32 = 0x1e;
    pub const DROP_MASTER: u32 = 0x1f;
    pub const PRIME_HANDLE_TO_FD: u32 = 0x2d;
    pub const PRIME_FD_TO_HANDLE: u32 = 0x2e;
    pub const WAIT_VBLANK: u32 = 0x3a;
    pub const CRTC_GET_SEQUENCE: u32 = 0x3b;
    pub const GETRESOURCES: u32 = 0xa0;
    pub const GETCRTC: u32 = 0xa1;
    pub const SETCRTC: u32 = 0xa2;
    pub const CURSOR: u32 = 0xa3;
    pub const GETGAMMA: u32 = 0xa4;
    pub const SETGAMMA: u32 = 0xa5;
    pub const GETENCODER: u32 = 0xa6;
    pub const GETCONNECTOR: u32 = 0xa7;
    pub const GETPROPERTY: u32 = 0xaa;
    pub const SETPROPERTY: u32 = 0xab;
    pub const GETPROPBLOB: u32 = 0xac;
    pub const GETFB: u32 = 0xad;
    pub const ADDFB: u32 = 0xae;
    pub const RMFB: u32 = 0xaf;
    pub const PAGE_FLIP: u32 = 0xb0;
    pub const DIRTYFB: u32 = 0xb1;
    pub const CREATE_DUMB: u32 = 0xb2;
    pub const MAP_DUMB: u32 = 0xb3;
    pub const DESTROY_DUMB: u32 = 0xb4;
    pub const GETPLANERESOURCES: u32 = 0xb5;
    pub const GETPLANE: u32 = 0xb6;
    pub const SETPLANE: u32 = 0xb7;
    pub const ADDFB2: u32 = 0xb8;
    pub const OBJ_GETPROPERTIES: u32 = 0xb9;
    pub const OBJ_SETPROPERTY: u32 = 0xba;
    pub const CURSOR2: u32 = 0xbb;
    pub const ATOMIC: u32 = 0xbc;
    pub const CREATEPROPBLOB: u32 = 0xbd;
    pub const DESTROYPROPBLOB: u32 = 0xbe;
    pub const GETFB2: u32 = 0xce;
    pub const CLOSEFB: u32 = 0xd0;
}

/// A property's description.
struct Prop {
    name: &'static str,
    flags: u32,
    values: Vec<u64>,
    enums: &'static [(u64, &'static str)],
}

fn prop(id: u32) -> Option<Prop> {
    let range = |lo: u64, hi: u64| vec![lo, hi];
    let p = |name, flags, values, enums| {
        Some(Prop {
            name,
            flags,
            values,
            enums,
        })
    };
    match id {
        P_EDID => p("EDID", PROP_BLOB | PROP_IMMUTABLE, vec![], &[]),
        P_DPMS => p(
            "DPMS",
            PROP_ENUM,
            vec![0, 1, 2, 3],
            &[(0, "On"), (1, "Standby"), (2, "Suspend"), (3, "Off")],
        ),
        P_LINK_STATUS => p(
            "link-status",
            PROP_ENUM,
            vec![0, 1],
            &[(0, "Good"), (1, "Bad")],
        ),
        P_NON_DESKTOP => p("non-desktop", PROP_RANGE | PROP_IMMUTABLE, range(0, 1), &[]),
        P_CONN_CRTC_ID | P_CRTC_ID => p(
            "CRTC_ID",
            PROP_OBJECT | PROP_ATOMIC,
            vec![u64::from(OBJ_CRTC)],
            &[],
        ),
        P_ACTIVE => p("ACTIVE", PROP_RANGE | PROP_ATOMIC, range(0, 1), &[]),
        P_MODE_ID => p("MODE_ID", PROP_BLOB | PROP_ATOMIC, vec![], &[]),
        P_TYPE => p(
            "type",
            PROP_ENUM | PROP_IMMUTABLE,
            vec![0, 1, 2],
            &[(0, "Overlay"), (1, "Primary"), (2, "Cursor")],
        ),
        P_FB_ID => p(
            "FB_ID",
            PROP_OBJECT | PROP_ATOMIC,
            vec![u64::from(OBJ_FB)],
            &[],
        ),
        P_SRC_X => p(
            "SRC_X",
            PROP_RANGE | PROP_ATOMIC,
            range(0, u64::from(u32::MAX)),
            &[],
        ),
        P_SRC_Y => p(
            "SRC_Y",
            PROP_RANGE | PROP_ATOMIC,
            range(0, u64::from(u32::MAX)),
            &[],
        ),
        P_SRC_W => p(
            "SRC_W",
            PROP_RANGE | PROP_ATOMIC,
            range(0, u64::from(u32::MAX)),
            &[],
        ),
        P_SRC_H => p(
            "SRC_H",
            PROP_RANGE | PROP_ATOMIC,
            range(0, u64::from(u32::MAX)),
            &[],
        ),
        P_CRTC_X | P_CRTC_Y => p(
            if id == P_CRTC_X { "CRTC_X" } else { "CRTC_Y" },
            PROP_SIGNED_RANGE | PROP_ATOMIC,
            vec![i64::from(i32::MIN).cast_unsigned(), i32::MAX as u64],
            &[],
        ),
        P_CRTC_W => p(
            "CRTC_W",
            PROP_RANGE | PROP_ATOMIC,
            range(0, i32::MAX as u64),
            &[],
        ),
        P_CRTC_H => p(
            "CRTC_H",
            PROP_RANGE | PROP_ATOMIC,
            range(0, i32::MAX as u64),
            &[],
        ),
        P_IN_FORMATS => p("IN_FORMATS", PROP_BLOB | PROP_IMMUTABLE, vec![], &[]),
        P_DAMAGE_CLIPS => p("FB_DAMAGE_CLIPS", PROP_BLOB | PROP_ATOMIC, vec![], &[]),
        _ => None,
    }
}

/// The properties object `(id, type)` has, in order.
fn props_of(obj: u32) -> Option<&'static [u32]> {
    match obj {
        CONNECTOR => Some(&[P_EDID, P_DPMS, P_LINK_STATUS, P_NON_DESKTOP, P_CONN_CRTC_ID]),
        CRTC => Some(&[P_ACTIVE, P_MODE_ID]),
        PRIMARY | CURSOR => Some(&[
            P_TYPE,
            P_FB_ID,
            P_CRTC_ID,
            P_SRC_X,
            P_SRC_Y,
            P_SRC_W,
            P_SRC_H,
            P_CRTC_X,
            P_CRTC_Y,
            P_CRTC_W,
            P_CRTC_H,
            P_IN_FORMATS,
            P_DAMAGE_CLIPS,
        ]),
        ENCODER => Some(&[]),
        _ => None,
    }
}

fn obj_type(obj: u32) -> u32 {
    match obj {
        CONNECTOR => OBJ_CONNECTOR,
        CRTC => OBJ_CRTC,
        PRIMARY | CURSOR => OBJ_PLANE,
        ENCODER => OBJ_ENCODER,
        _ => 0,
    }
}

impl State {
    fn plane(&self, id: u32) -> &PlaneState {
        if id == CURSOR {
            &self.ms.cursor
        } else {
            &self.ms.primary
        }
    }

    /// The value of property `prop` on object `obj`, in state `ms`.
    fn prop_value(&self, ms: &ModeState, obj: u32, prop: u32) -> u64 {
        let plane = if obj == CURSOR {
            &ms.cursor
        } else {
            &ms.primary
        };
        match prop {
            P_EDID if self.unplugged.is_some() => 0,
            P_EDID => u64::from(self.edid),
            P_DPMS => ms.dpms,
            P_CONN_CRTC_ID => {
                if ms.connected {
                    u64::from(CRTC)
                } else {
                    0
                }
            }
            P_ACTIVE => u64::from(ms.active),
            P_MODE_ID => u64::from(ms.mode_blob),
            P_TYPE => {
                if obj == CURSOR {
                    2
                } else {
                    1
                }
            }
            P_FB_ID => plane.fb.as_ref().map_or(0, |f| u64::from(f.id)),
            P_CRTC_ID => {
                if plane.on_crtc {
                    u64::from(CRTC)
                } else {
                    0
                }
            }
            P_SRC_X => u64::from(plane.src[0]),
            P_SRC_Y => u64::from(plane.src[1]),
            P_SRC_W => u64::from(plane.src[2]),
            P_SRC_H => u64::from(plane.src[3]),
            P_CRTC_X => i64::from(plane.dst.0).cast_unsigned(),
            P_CRTC_Y => i64::from(plane.dst.1).cast_unsigned(),
            P_CRTC_W => u64::from(plane.dst.2),
            P_CRTC_H => u64::from(plane.dst.3),
            P_IN_FORMATS => u64::from(if obj == CURSOR {
                self.in_formats.1
            } else {
                self.in_formats.0
            }),
            _ => 0,
        }
    }

    /// Set property `prop` of `obj` to `v` in the proposed state `ms`;
    /// `damage` collects `FB_DAMAGE_CLIPS`.
    fn set_prop(
        &self,
        ms: &mut ModeState,
        damage: &mut Option<Vec<(i32, i32, i32, i32)>>,
        obj: u32,
        prop: u32,
        v: u64,
    ) -> Result<(), i32> {
        let Some(list) = props_of(obj) else {
            return Err(ENOENT);
        };
        if !list.contains(&prop) {
            return Err(EINVAL);
        }
        let plane = if obj == CURSOR {
            &mut ms.cursor
        } else {
            &mut ms.primary
        };
        let u32v = || u32::try_from(v).map_err(|_| EINVAL);
        match prop {
            P_DPMS => {
                if v > 3 {
                    return Err(EINVAL);
                }
                ms.dpms = v;
            }
            P_LINK_STATUS => {
                if v > 1 {
                    return Err(EINVAL);
                }
            }
            P_CONN_CRTC_ID => {
                ms.connected = match u32v()? {
                    0 => false,
                    CRTC => true,
                    _ => return Err(EINVAL),
                };
            }
            P_ACTIVE => {
                if v > 1 {
                    return Err(EINVAL);
                }
                ms.active = v == 1;
            }
            P_MODE_ID => {
                let id = u32v()?;
                if id == 0 {
                    ms.mode = None;
                    ms.mode_blob = 0;
                } else {
                    let b = self.blobs.get(&id).ok_or(EINVAL)?;
                    ms.mode = Some(Mode::from_bytes(&b.data).ok_or(EINVAL)?);
                    ms.mode_blob = id;
                }
            }
            P_FB_ID => {
                let id = u32v()?;
                plane.fb = if id == 0 {
                    None
                } else {
                    Some(Arc::clone(self.fbs.get(&id).ok_or(EINVAL)?))
                };
            }
            P_CRTC_ID => {
                plane.on_crtc = match u32v()? {
                    0 => false,
                    CRTC => true,
                    _ => return Err(EINVAL),
                };
            }
            P_SRC_X => plane.src[0] = u32v()?,
            P_SRC_Y => plane.src[1] = u32v()?,
            P_SRC_W => plane.src[2] = u32v()?,
            P_SRC_H => plane.src[3] = u32v()?,
            P_CRTC_X => plane.dst.0 = i32::try_from(v.cast_signed()).map_err(|_| EINVAL)?,
            P_CRTC_Y => plane.dst.1 = i32::try_from(v.cast_signed()).map_err(|_| EINVAL)?,
            P_CRTC_W => plane.dst.2 = u32v()?.min(i32::MAX as u32),
            P_CRTC_H => plane.dst.3 = u32v()?.min(i32::MAX as u32),
            P_DAMAGE_CLIPS => {
                let id = u32v()?;
                if id == 0 {
                    *damage = None;
                } else {
                    let b = self.blobs.get(&id).ok_or(EINVAL)?;
                    if !b.data.len().is_multiple_of(16) {
                        return Err(EINVAL);
                    }
                    *damage = Some(
                        b.data
                            .as_chunks::<16>()
                            .0
                            .iter()
                            .map(|c| {
                                (
                                    le32(c, 0).cast_signed(),
                                    le32(c, 4).cast_signed(),
                                    le32(c, 8).cast_signed(),
                                    le32(c, 12).cast_signed(),
                                )
                            })
                            .collect(),
                    );
                }
            }
            // EDID, non-desktop, type, IN_FORMATS.
            _ => return Err(EINVAL),
        }
        Ok(())
    }

    /// Whether `ms` is a state the device can show.
    fn check(ms: &ModeState) -> Result<(), i32> {
        if ms.active && (ms.mode.is_none() || !ms.connected) {
            return Err(EINVAL);
        }
        if ms.connected && ms.mode.is_none() {
            return Err(EINVAL);
        }
        for (p, cursor) in [(&ms.primary, false), (&ms.cursor, true)] {
            if p.fb.is_some() != p.on_crtc {
                return Err(EINVAL);
            }
            let Some(fb) = &p.fb else { continue };
            if ms.mode.is_none() {
                return Err(EINVAL);
            }
            if cursor && fb.format != ARGB8888 || !cursor && !FORMATS.contains(&fb.format) {
                return Err(EINVAL);
            }
            let [sx, sy, sw, sh] = p.src.map(u64::from);
            if sx + sw > u64::from(fb.width) << 16 || sy + sh > u64::from(fb.height) << 16 {
                return Err(ENOSPC);
            }
            // No scaling, and whole pixels.
            if (sx | sy | sw | sh) & 0xffff != 0
                || sw >> 16 != u64::from(p.dst.2)
                || sh >> 16 != u64::from(p.dst.3)
            {
                return Err(ERANGE);
            }
            if cursor && (p.dst.2 > CURSOR_SIZE || p.dst.3 > CURSOR_SIZE) {
                return Err(EINVAL);
            }
        }
        Ok(())
    }

    /// Make `ms` the state, with the picture's damage.
    fn apply(&mut self, ms: ModeState, clips: Option<&[(i32, i32, i32, i32)]>) {
        let old = &self.ms;
        let same_fb = |a: &PlaneState, b: &PlaneState| match (&a.fb, &b.fb) {
            (Some(x), Some(y)) => Arc::ptr_eq(x, y),
            (None, None) => true,
            _ => false,
        };
        let same_place = |a: &PlaneState, b: &PlaneState| {
            a.src == b.src && a.dst == b.dst && a.on_crtc == b.on_crtc
        };
        let mode_same = old.active == ms.active && old.mode == ms.mode;
        let cursor_same = same_fb(&old.cursor, &ms.cursor) && same_place(&old.cursor, &ms.cursor);
        let primary_place = same_place(&old.primary, &ms.primary);
        // What of a rectangle is on the screen, which is all a reader of
        // the frame may be told changed: where a plane is and what a
        // client says it drew are the guest's numbers, any of them.
        let (sw, sh) = match (ms.active, ms.mode) {
            (true, Some(m)) => (i64::from(m.w()), i64::from(m.h())),
            _ => (i64::from(self.pref.0), i64::from(self.pref.1)),
        };
        let on_screen = |x: i64, y: i64, w: i64, h: i64| {
            let (x0, y0) = (x.max(0), y.max(0));
            let (x1, y1) = ((x + w).min(sw), (y + h).min(sh));
            (x1 > x0 && y1 > y0).then(|| (x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32))
        };
        let rect = |p: &PlaneState| {
            let (x, y) = (i64::from(p.dst.0), i64::from(p.dst.1));
            on_screen(x, y, i64::from(p.dst.2), i64::from(p.dst.3))
        };
        let mut rects = Vec::new();
        let mut full = !mode_same || !primary_place;
        if !full {
            if !same_fb(&old.primary, &ms.primary) {
                // A flip: what the client says changed, else all of it.
                match clips {
                    Some(c) if ms.primary.src[0] == 0 && ms.primary.src[1] == 0 => {
                        let (ox, oy) = (ms.primary.dst.0, ms.primary.dst.1);
                        for &(x1, y1, x2, y2) in c {
                            let (x, y) =
                                (i64::from(x1) + i64::from(ox), i64::from(y1) + i64::from(oy));
                            let (w, h) =
                                (i64::from(x2) - i64::from(x1), i64::from(y2) - i64::from(y1));
                            rects.extend(on_screen(x, y, w, h));
                        }
                    }
                    _ => full = true,
                }
            }
            if !cursor_same {
                if old.cursor.on_crtc {
                    rects.extend(rect(&old.cursor));
                }
                if ms.cursor.on_crtc {
                    rects.extend(rect(&ms.cursor));
                }
            }
        }
        let changed = full || !rects.is_empty() || !same_fb(&old.primary, &ms.primary);
        self.ms = ms;
        if self.ms.active {
            self.shown_any = true;
        }
        if changed {
            self.damage(if full { None } else { Some(rects) });
        }
    }
}

/// Copy `items` into the guest array at `ptr` if it holds `room` of them;
/// the count to report.
fn put_array(
    mem: &mut GuestMemory,
    ptr: u64,
    room: u32,
    items: &[u8],
    each: usize,
) -> Result<u32, i32> {
    let n = (items.len() / each) as u32;
    if room >= n && n > 0 && ptr != 0 {
        mem.write(ptr, items).map_err(|_| EFAULT)?;
    }
    Ok(n)
}

fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u64s(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Kernel {
    /// Open `card0`: a new file on the attached display. The first opener
    /// is master.
    #[allow(clippy::unused_self)]
    pub(super) fn open_kms(&self, cx: &mut ServiceCtx, kms: &Kms, flags: u64) -> i64 {
        const O_CLOEXEC: u64 = 0o2_000_000;
        const O_NONBLOCK: u64 = 0o4000;
        let id = kms.0.next_file.fetch_add(1, Ordering::Relaxed) as usize;
        {
            let mut st = kms.0.st.lock().unwrap();
            if st.master.is_none() {
                st.master = Some(id);
            }
        }
        let file = KmsFile(Arc::new(FileInner {
            dev: kms.clone(),
            id,
            st: Mutex::new(FileState {
                next_handle: 1,
                ..FileState::default()
            }),
            nonblock: AtomicBool::new(flags & O_NONBLOCK != 0),
        }));
        let fd = cx
            .cur
            .fds
            .alloc(Fd::Device(super::devices::DevFile::Kms(file)));
        cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
        i64::from(fd)
    }
}

impl KmsFile {
    pub(super) fn set_nonblock(&self, nb: bool) {
        self.0.nonblock.store(nb, Ordering::Relaxed);
    }

    pub(super) fn nonblock(&self) -> bool {
        self.0.nonblock.load(Ordering::Relaxed)
    }

    /// `poll`: readable with an event waiting.
    pub(super) fn poll(&self) -> u32 {
        self.0.dev.tick();
        // POLLIN with an event waiting.
        u32::from(!self.0.st.lock().unwrap().events.is_empty())
    }

    /// `read`: whole events, as many as fit.
    pub(super) fn read(
        &self,
        cx: &mut ServiceCtx,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        self.0.dev.tick();
        let mut out = Vec::new();
        {
            let mut st = self.0.st.lock().unwrap();
            if st.events.is_empty() {
                drop(st);
                if self.nonblock() {
                    return err(Errno::EAGAIN);
                }
                cx.block = true;
                return 0;
            }
            while let Some(e) = st.events.front() {
                if out.len() + e.len() > count as usize {
                    break;
                }
                out.extend_from_slice(&st.events.pop_front().unwrap());
            }
        }
        if mem.write(buf, &out).is_err() {
            return err(Errno::EFAULT);
        }
        out.len() as i64
    }

    /// The pages behind map offset `offset` (what `MAP_DUMB` gave), and
    /// the page of them it starts at.
    pub(super) fn mapping(&self, offset: u64, len: u64) -> Option<(Arc<FileObj>, u64)> {
        let handle = (offset >> 32) as u32;
        let st = self.0.st.lock().unwrap();
        let bo = st.handles.get(&handle)?;
        bo.mapping(offset & 0xffff_ffff, len)
    }

    fn is_master(&self, st: &State) -> bool {
        st.master == Some(self.0.id)
    }

    fn bo(&self, handle: u32) -> Result<Arc<Bo>, i32> {
        self.0
            .st
            .lock()
            .unwrap()
            .handles
            .get(&handle)
            .cloned()
            .ok_or(ENOENT)
    }

    /// A handle for `bo` in this file: the one it has, or a new one.
    fn handle_for(&self, bo: &Arc<Bo>) -> u32 {
        let mut st = self.0.st.lock().unwrap();
        if let Some((&h, _)) = st.handles.iter().find(|(_, b)| b.same(bo)) {
            return h;
        }
        let st = &mut *st;
        let h = next_handle(&mut st.next_handle, |h| st.handles.contains_key(&h));
        st.handles.insert(h, Arc::clone(bo));
        h
    }

    /// Whether this file may have one more buffer handle.
    fn has_room(&self) -> bool {
        self.0.st.lock().unwrap().handles.len() < MAX_HANDLES
    }

    /// A DRM ioctl on `card0`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn ioctl(
        &self,
        cx: &mut ServiceCtx,
        req: u32,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if (req >> 8) & 0xff != u32::from(b'd') {
            return err(Errno::ENOTTY);
        }
        let nr = req & 0xff;
        let size = ((req >> 16) & 0x3fff) as usize;
        let mut a = vec![0u8; size.max(128)];
        if size > 0 && mem.read(arg, &mut a[..size]).is_err() {
            return -i64::from(EFAULT);
        }
        let compat = cx.ia32 || cx.arm32;
        let r = self.dispatch(cx, nr, size, compat, &mut a, arg, mem);
        match r {
            Ok(copy_back) => {
                // `_IOC_READ`: the kernel writes the struct back.
                if copy_back && req >> 31 == 1 && size > 0 && mem.write(arg, &a[..size]).is_err() {
                    return -i64::from(EFAULT);
                }
                0
            }
            Err(e) => -i64::from(e),
        }
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn dispatch(
        &self,
        cx: &mut ServiceCtx,
        nr: u32,
        size: usize,
        compat: bool,
        a: &mut [u8],
        arg: u64,
        mem: &mut GuestMemory,
    ) -> Result<bool, i32> {
        let dev = &self.0.dev;
        let master_only = matches!(
            nr,
            nr::SETCRTC
                | nr::PAGE_FLIP
                | nr::CURSOR
                | nr::CURSOR2
                | nr::SETPLANE
                | nr::ATOMIC
                | nr::SETPROPERTY
                | nr::OBJ_SETPROPERTY
                | nr::SETGAMMA
                | nr::DIRTYFB
        );
        if master_only && !self.is_master(&dev.0.st.lock().unwrap()) {
            return Err(EACCES);
        }
        dev.tick();
        match nr {
            nr::VERSION => {
                // struct drm_version: three ints, then (size_t len, char *)
                // for name, date and description.
                put32(a, 0, 1);
                put32(a, 4, 0);
                put32(a, 8, 0);
                let (base, step, word) = if compat { (12, 8, 4) } else { (16, 16, 8) };
                for (i, s) in ["nixvm", "20261213", "nixvm virtual display"]
                    .iter()
                    .enumerate()
                {
                    let (len_off, ptr_off) = (base + i * step, base + i * step + word);
                    let (len, ptr) = if compat {
                        (le32(a, len_off) as usize, u64::from(le32(a, ptr_off)))
                    } else {
                        (le64(a, len_off) as usize, le64(a, ptr_off))
                    };
                    if ptr != 0 && len > 0 {
                        let n = len.min(s.len());
                        mem.write(ptr, &s.as_bytes()[..n]).map_err(|_| EFAULT)?;
                    }
                    if compat {
                        put32(a, len_off, s.len() as u32);
                    } else {
                        put64(a, len_off, s.len() as u64);
                    }
                }
                Ok(true)
            }
            nr::GET_UNIQUE => {
                let unique = "nixvm-kms";
                let (len, ptr) = if compat {
                    (le32(a, 0) as usize, u64::from(le32(a, 4)))
                } else {
                    (le64(a, 0) as usize, le64(a, 8))
                };
                if ptr != 0 && len > 0 {
                    let n = len.min(unique.len());
                    mem.write(ptr, &unique.as_bytes()[..n])
                        .map_err(|_| EFAULT)?;
                }
                if compat {
                    put32(a, 0, unique.len() as u32);
                } else {
                    put64(a, 0, unique.len() as u64);
                }
                Ok(true)
            }
            nr::GET_MAGIC => {
                put32(a, 0, (self.0.id as u32) | 0x100);
                Ok(true)
            }
            // Master only (`EACCES`), and 0 is no magic (`EINVAL`): libdrm's
            // `drmIsMaster` tells master by which (wlroots asks it of a
            // second open before it drops master there).
            nr::AUTH_MAGIC => {
                if dev.0.st.lock().unwrap().master != Some(self.0.id) {
                    Err(EACCES)
                } else if le32(a, 0) == 0 {
                    Err(EINVAL)
                } else {
                    Ok(false)
                }
            }
            nr::MODESET_CTL => Ok(false),
            nr::IRQ_BUSID | nr::GEM_FLINK | nr::GEM_OPEN => Err(EINVAL),
            nr::SET_VERSION => {
                // struct drm_set_version: di_major, di_minor, dd_major, dd_minor.
                let (di_major, di_minor) = (le32(a, 0).cast_signed(), le32(a, 4).cast_signed());
                if di_major != -1 && (di_major != 1 || di_minor > 4) {
                    return Err(EINVAL);
                }
                put32(a, 0, 1);
                put32(a, 4, 4);
                put32(a, 8, 1);
                put32(a, 12, 0);
                Ok(true)
            }
            nr::SET_MASTER => {
                let mut st = dev.0.st.lock().unwrap();
                match st.master {
                    None => st.master = Some(self.0.id),
                    Some(m) if m == self.0.id => {}
                    Some(_) => return Err(EBUSY),
                }
                Ok(false)
            }
            nr::DROP_MASTER => {
                let mut st = dev.0.st.lock().unwrap();
                if st.master != Some(self.0.id) {
                    return Err(EINVAL);
                }
                st.master = None;
                Ok(false)
            }
            nr::GET_CAP => {
                let v = match le64(a, 0) {
                    1 => 1,  // DUMB_BUFFER
                    2 => 1,  // VBLANK_HIGH_CRTC
                    3 => 24, // DUMB_PREFERRED_DEPTH
                    4 => 1,  // DUMB_PREFER_SHADOW
                    5 => 3,  // PRIME: import | export
                    6 => 1,  // TIMESTAMP_MONOTONIC
                    7 => 0,  // ASYNC_PAGE_FLIP
                    8 | 9 => u64::from(CURSOR_SIZE),
                    0x10 => 1,        // ADDFB2_MODIFIERS
                    0x11 => 0,        // PAGE_FLIP_TARGET
                    0x12 => 1,        // CRTC_IN_VBLANK_EVENT
                    0x13..=0x15 => 0, // SYNCOBJ, _TIMELINE, ATOMIC_ASYNC_PAGE_FLIP
                    _ => return Err(EINVAL),
                };
                put64(a, 8, v);
                Ok(true)
            }
            nr::SET_CLIENT_CAP => {
                let (cap, v) = (le64(a, 0), le64(a, 8));
                let mut st = self.0.st.lock().unwrap();
                match cap {
                    // STEREO_3D, ASPECT_RATIO.
                    1 | 4 if v <= 1 => {}
                    2 if v <= 1 => st.universal = v == 1,
                    3 if v <= 2 => {
                        st.atomic = v >= 1;
                        if v >= 1 {
                            st.universal = true;
                        }
                    }
                    // WRITEBACK_CONNECTORS (none here), CURSOR_PLANE_HOTSPOT.
                    5 | 6 if v <= 1 && st.atomic => {}
                    5 | 6 if !st.atomic => return Err(EINVAL),
                    _ => return Err(EINVAL),
                }
                Ok(false)
            }
            nr::GEM_CLOSE | nr::DESTROY_DUMB => {
                let h = le32(a, 0);
                self.0.st.lock().unwrap().handles.remove(&h).ok_or(EINVAL)?;
                Ok(false)
            }
            nr::CREATE_DUMB => {
                // height, width, bpp, flags; handle, pitch, size out.
                let (h, w, bpp, flags) = (le32(a, 0), le32(a, 4), le32(a, 8), le32(a, 12));
                if w == 0 || h == 0 || flags != 0 || !matches!(bpp, 8 | 16 | 24 | 32) {
                    return Err(EINVAL);
                }
                if w > MAX_DIM || h > MAX_DIM {
                    return Err(EINVAL);
                }
                let pitch = (w * bpp).div_ceil(8);
                let size = (u64::from(pitch) * u64::from(h)).next_multiple_of(PAGE_SIZE);
                if size > MAX_BO || !self.has_room() {
                    return Err(ENOMEM);
                }
                let obj = FileObj::new(mem.phys_arc(), mem.allocator(), size, true);
                obj.set_origin(CARD_NODE);
                let bo = Arc::new(Bo {
                    obj,
                    size,
                    #[cfg(feature = "gpu")]
                    gpu: None,
                });
                let handle = self.handle_for(&bo);
                put32(a, 16, handle);
                put32(a, 20, pitch);
                put64(a, 24, size);
                Ok(true)
            }
            nr::MAP_DUMB => {
                let h = le32(a, 0);
                self.bo(h).map_err(|_| EINVAL)?;
                put64(a, 8, u64::from(h) << 32);
                Ok(true)
            }
            nr::PRIME_HANDLE_TO_FD => {
                const DRM_CLOEXEC: u32 = 0o2_000_000;
                const DRM_RDWR: u32 = 2;
                let (h, flags) = (le32(a, 0), le32(a, 4));
                if flags & !(DRM_CLOEXEC | DRM_RDWR) != 0 {
                    return Err(EINVAL);
                }
                let bo = self.bo(h)?;
                #[cfg(feature = "gpu")]
                let file = match &bo.gpu {
                    Some(b) => Fd::DmaBuf(b.clone()),
                    None => Fd::Device(super::devices::DevFile::DmaBuf(KmsDmaBuf(bo))),
                };
                #[cfg(not(feature = "gpu"))]
                let file = Fd::Device(super::devices::DevFile::DmaBuf(KmsDmaBuf(bo)));
                let fd = cx.cur.fds.alloc(file);
                cx.cur.fds.set_cloexec(fd, flags & DRM_CLOEXEC != 0);
                put32(a, 8, fd.cast_unsigned());
                Ok(true)
            }
            nr::PRIME_FD_TO_HANDLE => {
                let fd = le32(a, 8).cast_signed();
                let bo = match cx.cur.fds.get(fd) {
                    Some(Fd::Device(super::devices::DevFile::DmaBuf(b))) => Arc::clone(&b.0),
                    #[cfg(feature = "gpu")]
                    Some(Fd::DmaBuf(b)) => {
                        let (obj, _) = b.mapping(0, 0).ok_or(EINVAL)?;
                        Arc::new(Bo {
                            obj,
                            size: b.size(),
                            gpu: Some(b.clone()),
                        })
                    }
                    Some(_) => return Err(EINVAL),
                    None => return Err(EBADF),
                };
                put32(a, 0, self.handle_for(&bo));
                Ok(true)
            }
            nr::GETRESOURCES => {
                let fbs: Vec<u32> = {
                    let st = dev.0.st.lock().unwrap();
                    let mut v: Vec<u32> = st
                        .fbs
                        .values()
                        .filter(|f| f.owner == self.0.id)
                        .map(|f| f.id)
                        .collect();
                    v.sort_unstable();
                    v
                };
                let lists: [&[u32]; 4] = [&fbs, &[CRTC], &[CONNECTOR], &[ENCODER]];
                for (i, list) in lists.iter().enumerate() {
                    let ptr = le64(a, i * 8);
                    let room = le32(a, 32 + i * 4);
                    let n = put_array(mem, ptr, room, &u32s(list), 4)?;
                    put32(a, 32 + i * 4, n);
                }
                put32(a, 48, 1);
                put32(a, 52, MAX_DIM);
                put32(a, 56, 1);
                put32(a, 60, MAX_DIM);
                Ok(true)
            }
            nr::GETCRTC => {
                if le32(a, 12) != CRTC {
                    return Err(ENOENT);
                }
                let st = dev.0.st.lock().unwrap();
                put32(a, 16, st.ms.primary.fb.as_ref().map_or(0, |f| f.id));
                put32(a, 20, st.ms.primary.src[0] >> 16);
                put32(a, 24, st.ms.primary.src[1] >> 16);
                put32(a, 28, GAMMA_SIZE);
                if let (true, Some(m)) = (st.ms.active, st.ms.mode) {
                    put32(a, 32, 1);
                    a[36..104].copy_from_slice(&m.0);
                } else {
                    put32(a, 32, 0);
                    a[36..104].fill(0);
                }
                Ok(true)
            }
            nr::SETCRTC => self.setcrtc(a, mem).map(|()| true),
            nr::GETENCODER => {
                if le32(a, 0) != ENCODER {
                    return Err(ENOENT);
                }
                let st = dev.0.st.lock().unwrap();
                put32(a, 4, 5); // DRM_MODE_ENCODER_VIRTUAL
                put32(a, 8, if st.ms.connected { CRTC } else { 0 });
                put32(a, 12, 1);
                put32(a, 16, 0);
                Ok(true)
            }
            nr::GETCONNECTOR => {
                if le32(a, 48) != CONNECTOR {
                    return Err(ENOENT);
                }
                let atomic = self.0.st.lock().unwrap().atomic;
                let now = dev.now_ns();
                let mut st = dev.0.st.lock().unwrap();
                // Unplugged: no modes, and a client has now seen it so.
                let plugged = match &mut st.unplugged {
                    Some((_, seen)) => {
                        seen.get_or_insert(now);
                        false
                    }
                    None => true,
                };
                let modes: Vec<u8> = if plugged {
                    st.modes.iter().flat_map(|m| m.0).collect()
                } else {
                    Vec::new()
                };
                let props: Vec<u32> = props_of(CONNECTOR)
                    .unwrap()
                    .iter()
                    .copied()
                    .filter(|&p| atomic || prop(p).is_some_and(|d| d.flags & PROP_ATOMIC == 0))
                    .collect();
                let values: Vec<u64> = props
                    .iter()
                    .map(|&p| st.prop_value(&st.ms, CONNECTOR, p))
                    .collect();
                let n = put_array(mem, le64(a, 8), le32(a, 32), &modes, 68)?;
                put32(a, 32, n);
                let room = le32(a, 36);
                put_array(mem, le64(a, 16), room, &u32s(&props), 4)?;
                let n = put_array(mem, le64(a, 24), room, &u64s(&values), 8)?;
                put32(a, 36, n);
                let n = put_array(mem, le64(a, 0), le32(a, 40), &u32s(&[ENCODER]), 4)?;
                put32(a, 40, n);
                put32(a, 44, if st.ms.connected { ENCODER } else { 0 });
                put32(a, 52, 15); // DRM_MODE_CONNECTOR_VIRTUAL
                put32(a, 56, 1);
                // DRM_MODE_CONNECTED / DISCONNECTED.
                put32(a, 60, if plugged { 1 } else { 2 });
                let (w, h) = if plugged { st.pref } else { (0, 0) };
                put32(a, 64, w * 254 / 960);
                put32(a, 68, h * 254 / 960);
                put32(a, 72, 1); // DRM_MODE_SUBPIXEL_UNKNOWN
                Ok(true)
            }
            nr::GETPROPERTY => {
                let id = le32(a, 16);
                let p = prop(id).ok_or(ENOENT)?;
                put32(a, 20, p.flags);
                a[24..56].fill(0);
                a[24..24 + p.name.len()].copy_from_slice(p.name.as_bytes());
                let n = put_array(mem, le64(a, 0), le32(a, 56), &u64s(&p.values), 8)?;
                put32(a, 56, n);
                if p.flags & PROP_ENUM != 0 {
                    let mut e = Vec::new();
                    for (v, name) in p.enums {
                        let mut ent = [0u8; 40];
                        put64(&mut ent, 0, *v);
                        ent[8..8 + name.len()].copy_from_slice(name.as_bytes());
                        e.extend_from_slice(&ent);
                    }
                    let n = put_array(mem, le64(a, 8), le32(a, 60), &e, 40)?;
                    put32(a, 60, n);
                } else {
                    put32(a, 60, 0);
                }
                Ok(true)
            }
            nr::GETPROPBLOB => {
                let st = dev.0.st.lock().unwrap();
                let b = st.blobs.get(&le32(a, 0)).ok_or(ENOENT)?;
                let room = le32(a, 4) as usize;
                if room >= b.data.len() && le64(a, 8) != 0 {
                    mem.write(le64(a, 8), &b.data).map_err(|_| EFAULT)?;
                }
                put32(a, 4, b.data.len() as u32);
                Ok(true)
            }
            nr::CREATEPROPBLOB => {
                let (ptr, len) = (le64(a, 0), le32(a, 8) as usize);
                if len == 0 || len > 1 << 20 {
                    return Err(EINVAL);
                }
                let data = mem.read_vec(ptr, len).map_err(|_| EFAULT)?;
                let mut st = dev.0.st.lock().unwrap();
                // (There was no bound on how many: see `Blob::MOST`.)
                let blob = Blob {
                    data,
                    owner: self.0.id,
                };
                if st.blobs_held + blob.cost() > Blob::MOST {
                    return Err(ENOMEM);
                }
                st.blobs_held += blob.cost();
                let id = st.own_id();
                st.blobs.insert(id, blob);
                put32(a, 12, id);
                Ok(true)
            }
            nr::DESTROYPROPBLOB => {
                let mut st = dev.0.st.lock().unwrap();
                let id = le32(a, 0);
                match st.blobs.get(&id) {
                    Some(b) if b.owner == self.0.id => {
                        st.blobs_held -= b.cost();
                        st.blobs.remove(&id);
                        Ok(false)
                    }
                    Some(_) => Err(1), // EPERM
                    None => Err(ENOENT),
                }
            }
            nr::OBJ_GETPROPERTIES => {
                let (obj, ty) = (le32(a, 20), le32(a, 24));
                let list = props_of(obj).ok_or(ENOENT)?;
                if ty != OBJ_ANY && ty != obj_type(obj) {
                    return Err(ENOENT);
                }
                let (atomic, universal) = {
                    let f = self.0.st.lock().unwrap();
                    (f.atomic, f.universal)
                };
                if !universal && matches!(obj, PRIMARY | CURSOR) {
                    // A plane a legacy client can't see.
                    return Err(ENOENT);
                }
                let st = dev.0.st.lock().unwrap();
                let props: Vec<u32> = list
                    .iter()
                    .copied()
                    .filter(|&p| atomic || prop(p).is_some_and(|d| d.flags & PROP_ATOMIC == 0))
                    .collect();
                let values: Vec<u64> = props
                    .iter()
                    .map(|&p| st.prop_value(&st.ms, obj, p))
                    .collect();
                let room = le32(a, 16);
                put_array(mem, le64(a, 0), room, &u32s(&props), 4)?;
                let n = put_array(mem, le64(a, 8), room, &u64s(&values), 8)?;
                put32(a, 16, n);
                Ok(true)
            }
            nr::OBJ_SETPROPERTY => {
                let (v, p, obj, ty) = (le64(a, 0), le32(a, 8), le32(a, 12), le32(a, 16));
                if ty != OBJ_ANY && ty != obj_type(obj) {
                    return Err(ENOENT);
                }
                self.set_one(obj, p, v).map(|()| false)
            }
            nr::SETPROPERTY => {
                let (v, p, obj) = (le64(a, 0), le32(a, 8), le32(a, 12));
                if obj != CONNECTOR {
                    return Err(ENOENT);
                }
                self.set_one(obj, p, v).map(|()| false)
            }
            nr::GETPLANERESOURCES => {
                let universal = self.0.st.lock().unwrap().universal;
                let planes: &[u32] = if universal { &[PRIMARY, CURSOR] } else { &[] };
                let n = put_array(mem, le64(a, 0), le32(a, 8), &u32s(planes), 4)?;
                put32(a, 8, n);
                Ok(true)
            }
            nr::GETPLANE => {
                let id = le32(a, 0);
                if !matches!(id, PRIMARY | CURSOR) {
                    return Err(ENOENT);
                }
                let st = dev.0.st.lock().unwrap();
                let p = st.plane(id);
                put32(a, 4, if p.on_crtc { CRTC } else { 0 });
                put32(a, 8, p.fb.as_ref().map_or(0, |f| f.id));
                put32(a, 12, 1);
                put32(a, 16, 0);
                let formats: &[u32] = if id == CURSOR {
                    &CURSOR_FORMATS
                } else {
                    &FORMATS
                };
                let n = put_array(mem, le64(a, 24), le32(a, 20), &u32s(formats), 4)?;
                put32(a, 20, n);
                Ok(true)
            }
            nr::SETPLANE => self.setplane(a).map(|()| false),
            nr::ADDFB => {
                // fb_id, width, height, pitch, bpp, depth, handle.
                let (w, h, pitch, bpp, depth, handle) = (
                    le32(a, 4),
                    le32(a, 8),
                    le32(a, 12),
                    le32(a, 16),
                    le32(a, 20),
                    le32(a, 24),
                );
                let format = match (bpp, depth) {
                    (32, 24) => XRGB8888,
                    (32, 32) => ARGB8888,
                    _ => return Err(EINVAL),
                };
                let id = self.add_fb(w, h, format, handle, pitch, 0, None)?;
                put32(a, 0, id);
                Ok(true)
            }
            nr::ADDFB2 => {
                let (w, h, format, flags) = (le32(a, 4), le32(a, 8), le32(a, 12), le32(a, 16));
                const MODIFIERS: u32 = 2;
                if flags & !MODIFIERS != 0 {
                    return Err(EINVAL);
                }
                for i in 1..4 {
                    if le32(a, 20 + i * 4) != 0 {
                        return Err(EINVAL);
                    }
                }
                let modifier = if flags & MODIFIERS != 0 {
                    let m = le64(a, 72);
                    if m != MOD_LINEAR {
                        return Err(EINVAL);
                    }
                    Some(m)
                } else {
                    None
                };
                let id = self.add_fb(
                    w,
                    h,
                    format,
                    le32(a, 20),
                    le32(a, 36),
                    le32(a, 52),
                    modifier,
                )?;
                put32(a, 0, id);
                Ok(true)
            }
            nr::RMFB | nr::CLOSEFB => {
                let id = le32(a, 0);
                let mut st = dev.0.st.lock().unwrap();
                match st.fbs.get(&id) {
                    Some(f) if f.owner == self.0.id => {}
                    Some(_) | None => return Err(ENOENT),
                }
                st.remove_fb(id, nr == nr::RMFB);
                Ok(false)
            }
            nr::GETFB | nr::GETFB2 => {
                let fb = dev
                    .0
                    .st
                    .lock()
                    .unwrap()
                    .fbs
                    .get(&le32(a, 0))
                    .cloned()
                    .ok_or(ENOENT)?;
                let handle = self.handle_for(&fb.bo);
                put32(a, 4, fb.width);
                put32(a, 8, fb.height);
                if nr == nr::GETFB {
                    put32(a, 12, fb.pitch);
                    put32(a, 16, 32);
                    put32(a, 20, if fb.format == ARGB8888 { 32 } else { 24 });
                    put32(a, 24, handle);
                } else {
                    put32(a, 12, fb.format);
                    put32(a, 16, if fb.modifier.is_some() { 2 } else { 0 });
                    a[20..104].fill(0);
                    put32(a, 20, handle);
                    put32(a, 36, fb.pitch);
                    put32(a, 52, fb.offset);
                    put64(a, 72, fb.modifier.unwrap_or(0));
                }
                Ok(true)
            }
            nr::DIRTYFB => {
                // fb_id, flags, color, num_clips, clips_ptr.
                let (id, flags, n, ptr) = (le32(a, 0), le32(a, 4), le32(a, 12), le64(a, 16));
                if n > 256 || flags & !3 != 0 {
                    return Err(EINVAL);
                }
                let clips = mem.read_vec(ptr, n as usize * 8).map_err(|_| EFAULT)?;
                let mut st = dev.0.st.lock().unwrap();
                if !st.fbs.contains_key(&id) {
                    return Err(ENOENT);
                }
                let p = &st.ms.primary;
                if st.ms.active && p.fb.as_ref().is_some_and(|f| f.id == id) {
                    let (ox, oy) = (
                        i64::from(p.dst.0) - i64::from(p.src[0] >> 16),
                        i64::from(p.dst.1) - i64::from(p.src[1] >> 16),
                    );
                    let rects = if n == 0 {
                        None
                    } else {
                        Some(
                            clips
                                .as_chunks::<8>()
                                .0
                                .iter()
                                .filter_map(|c| {
                                    let (x1, y1, x2, y2) = (
                                        i64::from(le16(c, 0)) + ox,
                                        i64::from(le16(c, 2)) + oy,
                                        i64::from(le16(c, 4)) + ox,
                                        i64::from(le16(c, 6)) + oy,
                                    );
                                    let (x1, y1) = (x1.max(0), y1.max(0));
                                    (x2 > x1 && y2 > y1).then(|| {
                                        (x1 as u32, y1 as u32, (x2 - x1) as u32, (y2 - y1) as u32)
                                    })
                                })
                                .collect(),
                        )
                    };
                    st.damage(rects);
                }
                Ok(false)
            }
            nr::PAGE_FLIP => self.page_flip(a).map(|()| false),
            nr::CURSOR | nr::CURSOR2 => self.cursor(a, nr == nr::CURSOR2).map(|()| false),
            nr::GETGAMMA | nr::SETGAMMA => {
                if le32(a, 0) != CRTC {
                    return Err(ENOENT);
                }
                if le32(a, 4) != GAMMA_SIZE {
                    return Err(EINVAL);
                }
                if nr == nr::GETGAMMA {
                    let ramp: Vec<u8> = (0..GAMMA_SIZE)
                        .flat_map(|i| ((i * 0x101) as u16).to_le_bytes())
                        .collect();
                    for off in [8, 16, 24] {
                        mem.write(le64(a, off), &ramp).map_err(|_| EFAULT)?;
                    }
                }
                Ok(false)
            }
            nr::WAIT_VBLANK => self.wait_vblank(cx, a, size, arg, mem),
            nr::CRTC_GET_SEQUENCE => {
                if le32(a, 0) != CRTC {
                    return Err(ENOENT);
                }
                let now = dev.now_ns();
                let st = dev.0.st.lock().unwrap();
                let seq = st.vblank_seq(now);
                put32(a, 4, u32::from(st.ms.active));
                put64(a, 8, seq);
                put64(a, 16, st.vblank_time(seq));
                Ok(true)
            }
            nr::ATOMIC => self.atomic(cx, a, mem),
            _ => Err(EINVAL),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_fb(
        &self,
        w: u32,
        h: u32,
        format: u32,
        handle: u32,
        pitch: u32,
        offset: u32,
        modifier: Option<u64>,
    ) -> Result<u32, i32> {
        if !FORMATS.contains(&format) {
            return Err(EINVAL);
        }
        if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM || pitch < w * 4 {
            return Err(EINVAL);
        }
        let bo = self.bo(handle)?;
        let end = u64::from(offset) + u64::from(pitch) * u64::from(h - 1) + u64::from(w) * 4;
        if end > bo.size {
            return Err(EINVAL);
        }
        let mut st = self.0.dev.0.st.lock().unwrap();
        let id = st.alloc_id()?;
        st.fbs.insert(
            id,
            Arc::new(Fb {
                id,
                owner: self.0.id,
                width: w,
                height: h,
                format,
                pitch,
                offset,
                modifier,
                bo,
            }),
        );
        Ok(id)
    }

    /// A commit of one property (`OBJ_SETPROPERTY`, `SETPROPERTY`).
    fn set_one(&self, obj: u32, prop: u32, v: u64) -> Result<(), i32> {
        let mut st = self.0.dev.0.st.lock().unwrap();
        let mut ms = st.ms.clone();
        let mut clips = None;
        st.set_prop(&mut ms, &mut clips, obj, prop, v)?;
        // DPMS off is the CRTC off, as far as the picture goes.
        State::check(&ms)?;
        st.apply(ms, clips.as_deref());
        Ok(())
    }

    /// Legacy modesetting: `SETCRTC`.
    fn setcrtc(&self, a: &[u8], mem: &mut GuestMemory) -> Result<(), i32> {
        let (conns_ptr, n_conns, crtc, fb_id, x, y, mode_valid) = (
            le64(a, 0),
            le32(a, 8),
            le32(a, 12),
            le32(a, 16),
            le32(a, 20),
            le32(a, 24),
            le32(a, 32),
        );
        if crtc != CRTC {
            return Err(ENOENT);
        }
        if n_conns > 1 {
            return Err(EINVAL);
        }
        let conns = mem
            .read_vec(conns_ptr, n_conns as usize * 4)
            .map_err(|_| EFAULT)?;
        if n_conns == 1 && le32(&conns, 0) != CONNECTOR {
            return Err(ENOENT);
        }
        let mut st = self.0.dev.0.st.lock().unwrap();
        let mut ms = st.ms.clone();
        if mode_valid == 0 {
            ms.active = false;
            ms.mode = None;
            ms.mode_blob = 0;
            ms.connected = false;
            ms.primary = PlaneState::default();
            ms.cursor = PlaneState::default();
        } else {
            let mode = Mode::from_bytes(&a[36..104]).ok_or(EINVAL)?;
            if n_conns == 0 {
                return Err(EINVAL);
            }
            let fb = if fb_id == u32::MAX {
                ms.primary.fb.clone().ok_or(EINVAL)?
            } else {
                Arc::clone(st.fbs.get(&fb_id).ok_or(ENOENT)?)
            };
            if u64::from(x) + u64::from(mode.w()) > u64::from(fb.width)
                || u64::from(y) + u64::from(mode.h()) > u64::from(fb.height)
            {
                return Err(ENOSPC);
            }
            if ms.mode != Some(mode) || ms.mode_blob == 0 {
                let id = st.own_id();
                if st.blobs.get(&ms.mode_blob).is_some_and(|b| b.owner == 0) {
                    st.blobs.remove(&ms.mode_blob);
                }
                st.blobs.insert(
                    id,
                    Blob {
                        data: mode.0.to_vec(),
                        owner: 0,
                    },
                );
                ms.mode_blob = id;
            }
            ms.active = true;
            ms.mode = Some(mode);
            ms.connected = true;
            ms.primary = PlaneState {
                fb: Some(fb),
                on_crtc: true,
                src: [x << 16, y << 16, mode.w() << 16, mode.h() << 16],
                dst: (0, 0, mode.w(), mode.h()),
            };
        }
        State::check(&ms)?;
        st.apply(ms, None);
        Ok(())
    }

    /// `SETPLANE`.
    fn setplane(&self, a: &[u8]) -> Result<(), i32> {
        let (plane, crtc, fb_id) = (le32(a, 0), le32(a, 4), le32(a, 8));
        if !matches!(plane, PRIMARY | CURSOR) {
            return Err(ENOENT);
        }
        let mut st = self.0.dev.0.st.lock().unwrap();
        let mut ms = st.ms.clone();
        let p = if fb_id == 0 {
            PlaneState::default()
        } else {
            if crtc != CRTC {
                return Err(ENOENT);
            }
            PlaneState {
                fb: Some(Arc::clone(st.fbs.get(&fb_id).ok_or(ENOENT)?)),
                on_crtc: true,
                src: [le32(a, 32), le32(a, 36), le32(a, 44), le32(a, 40)],
                dst: (
                    le32(a, 16).cast_signed(),
                    le32(a, 20).cast_signed(),
                    le32(a, 24),
                    le32(a, 28),
                ),
            }
        };
        if plane == CURSOR {
            ms.cursor = p;
        } else {
            ms.primary = p;
        }
        State::check(&ms)?;
        st.apply(ms, None);
        Ok(())
    }

    /// Legacy `PAGE_FLIP`.
    fn page_flip(&self, a: &[u8]) -> Result<(), i32> {
        const EVENT: u32 = 1;
        let (crtc, fb_id, flags, user_data) = (le32(a, 0), le32(a, 4), le32(a, 8), le64(a, 16));
        if crtc != CRTC {
            return Err(ENOENT);
        }
        if flags & !EVENT != 0 || le32(a, 12) != 0 {
            return Err(EINVAL);
        }
        let now = self.0.dev.now_ns();
        let mut st = self.0.dev.0.st.lock().unwrap();
        st.tick(now);
        if !st.ms.active {
            return Err(EINVAL);
        }
        if st.pending.is_some() {
            return Err(EBUSY);
        }
        let fb = Arc::clone(st.fbs.get(&fb_id).ok_or(ENOENT)?);
        let mut ms = st.ms.clone();
        let old = ms.primary.fb.as_ref().ok_or(EBUSY)?;
        if old.format != fb.format {
            return Err(EINVAL);
        }
        let [sx, sy, sw, sh] = ms.primary.src;
        if u64::from(sx + sw) > u64::from(fb.width) << 16
            || u64::from(sy + sh) > u64::from(fb.height) << 16
        {
            return Err(ENOSPC);
        }
        ms.primary.fb = Some(fb);
        st.apply(ms, None);
        let (seq, due) = st.next_vblank(now);
        st.pending = Some(Pending {
            due_ns: due,
            seq,
            event: (flags & EVENT != 0).then(|| (Arc::downgrade(&self.0), user_data)),
        });
        Ok(())
    }

    /// `CURSOR` / `CURSOR2`.
    fn cursor(&self, a: &[u8], v2: bool) -> Result<(), i32> {
        const BO: u32 = 1;
        const MOVE: u32 = 2;
        let (flags, crtc, x, y, w, h, handle) = (
            le32(a, 0),
            le32(a, 4),
            le32(a, 8).cast_signed(),
            le32(a, 12).cast_signed(),
            le32(a, 16),
            le32(a, 20),
            le32(a, 24),
        );
        let _ = v2;
        if crtc != CRTC {
            return Err(ENOENT);
        }
        if flags & !(BO | MOVE) != 0 || flags == 0 {
            return Err(EINVAL);
        }
        let bo = if flags & BO != 0 && handle != 0 {
            if w == 0 || h == 0 || w > CURSOR_SIZE || h > CURSOR_SIZE {
                return Err(EINVAL);
            }
            let bo = self.bo(handle)?;
            if bo.size < u64::from(w) * u64::from(h) * 4 {
                return Err(EINVAL);
            }
            Some(bo)
        } else {
            None
        };
        let mut st = self.0.dev.0.st.lock().unwrap();
        if !st.ms.active {
            return Err(EINVAL);
        }
        let mut ms = st.ms.clone();
        if flags & BO != 0 {
            if let Some(bo) = bo {
                // (The cursor's picture is in no table: its id is only a
                // name for it.)
                let id = st.own_id();
                let fb = Arc::new(Fb {
                    id,
                    owner: 0,
                    width: w,
                    height: h,
                    format: ARGB8888,
                    pitch: w * 4,
                    offset: 0,
                    modifier: None,
                    bo,
                });
                let (cx, cy) = (ms.cursor.dst.0, ms.cursor.dst.1);
                ms.cursor = PlaneState {
                    fb: Some(fb),
                    on_crtc: true,
                    src: [0, 0, w << 16, h << 16],
                    dst: (cx, cy, w, h),
                };
            } else {
                let (cx, cy) = (ms.cursor.dst.0, ms.cursor.dst.1);
                ms.cursor = PlaneState::default();
                ms.cursor.dst.0 = cx;
                ms.cursor.dst.1 = cy;
            }
        }
        if flags & MOVE != 0 {
            ms.cursor.dst.0 = x;
            ms.cursor.dst.1 = y;
        }
        st.apply(ms, None);
        Ok(())
    }

    /// `WAIT_VBLANK`.
    fn wait_vblank(
        &self,
        cx: &mut ServiceCtx,
        a: &mut [u8],
        size: usize,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> Result<bool, i32> {
        const RELATIVE: u32 = 1;
        const HIGH_CRTC_MASK: u32 = 0x3e;
        const EVENT: u32 = 0x0400_0000;
        const NEXTONMISS: u32 = 0x1000_0000;
        const SECONDARY: u32 = 0x2000_0000;
        const SIGNAL: u32 = 0x4000_0000;
        const FLAGS: u32 = 0x0800_0000 | EVENT | NEXTONMISS | SECONDARY | SIGNAL;
        let (ty, req) = (le32(a, 0), le32(a, 4));
        if ty & (HIGH_CRTC_MASK | SECONDARY | SIGNAL) != 0 || ty & !(FLAGS | RELATIVE) != 0 {
            return Err(EINVAL);
        }
        let now = self.0.dev.now_ns();
        let mut st = self.0.dev.0.st.lock().unwrap();
        if !st.ms.active {
            return Err(EINVAL);
        }
        let cur = st.vblank_seq(now);
        let cur32 = cur as u32;
        let mut target = if ty & RELATIVE != 0 {
            cur32.wrapping_add(req)
        } else {
            req
        };
        let missed = cur32.wrapping_sub(target) <= 1 << 23;
        if ty & NEXTONMISS != 0 && missed {
            target = cur32.wrapping_add(1);
        }
        // The 64-bit sequence the target names.
        let ahead = target.wrapping_sub(cur32);
        let target64 = if ahead <= 1 << 23 {
            cur + u64::from(ahead)
        } else {
            cur
        };
        if ty & EVENT != 0 {
            // A file has 4096 bytes of events it may be owed
            // (`event_space`, drivers/gpu/drm/drm_file.c), a vblank's being
            // 32: ENOMEM past it (`drm_event_reserve_init_locked`). One
            // file queued as many as it asked for.
            const OWED_MOST: usize = 4096 / 32;
            let me = Arc::as_ptr(&self.0);
            if st.waits.iter().filter(|w| w.file.as_ptr() == me).count() >= OWED_MOST {
                return Err(ENOMEM);
            }
            st.waits.push(VblankWait {
                seq: target64,
                file: Arc::downgrade(&self.0),
                user_data: if size >= 24 {
                    le64(a, 8)
                } else {
                    u64::from(le32(a, 8))
                },
            });
            st.tick(now);
            put32(a, 4, target);
            return Ok(true);
        }
        if target64 > cur {
            // Wait for it: the request, made absolute, is re-run (as Linux
            // restarts it).
            let mut abs = [0u8; 8];
            put32(&mut abs, 0, ty & !RELATIVE);
            put32(&mut abs, 4, target);
            mem.write(arg, &abs).map_err(|_| EFAULT)?;
            cx.block = true;
            return Ok(false);
        }
        let t = st.vblank_time(cur);
        put32(a, 4, cur32);
        let (sec, usec) = (t / 1_000_000_000, t % 1_000_000_000 / 1000);
        if size >= 24 {
            put64(a, 8, sec);
            put64(a, 16, usec);
        } else {
            put32(a, 8, sec as u32);
            put32(a, 12, usec as u32);
        }
        Ok(true)
    }

    /// `ATOMIC`.
    #[allow(clippy::too_many_lines)]
    fn atomic(&self, cx: &mut ServiceCtx, a: &[u8], mem: &mut GuestMemory) -> Result<bool, i32> {
        const EVENT: u32 = 1;
        const ASYNC: u32 = 2;
        const TEST_ONLY: u32 = 0x100;
        const NONBLOCK: u32 = 0x200;
        const ALLOW_MODESET: u32 = 0x400;
        let (flags, n_objs, objs_ptr, counts_ptr, props_ptr, values_ptr, user_data) = (
            le32(a, 0),
            le32(a, 4) as usize,
            le64(a, 8),
            le64(a, 16),
            le64(a, 24),
            le64(a, 32),
            le64(a, 48),
        );
        if !self.0.st.lock().unwrap().atomic {
            return Err(EINVAL);
        }
        if flags & !(EVENT | TEST_ONLY | NONBLOCK | ALLOW_MODESET | ASYNC) != 0
            || flags & ASYNC != 0
        {
            return Err(EINVAL);
        }
        if flags & TEST_ONLY != 0 && flags & EVENT != 0 {
            return Err(EINVAL);
        }
        if n_objs > 16 || le64(a, 40) != 0 {
            return Err(EINVAL);
        }
        let objs = mem.read_vec(objs_ptr, n_objs * 4).map_err(|_| EFAULT)?;
        let counts = mem.read_vec(counts_ptr, n_objs * 4).map_err(|_| EFAULT)?;
        let total: usize = (0..n_objs).map(|i| le32(&counts, i * 4) as usize).sum();
        if total > 1024 {
            return Err(EINVAL);
        }
        let props = mem.read_vec(props_ptr, total * 4).map_err(|_| EFAULT)?;
        let values = mem.read_vec(values_ptr, total * 8).map_err(|_| EFAULT)?;
        let now = self.0.dev.now_ns();
        let mut st = self.0.dev.0.st.lock().unwrap();
        st.tick(now);
        let mut ms = st.ms.clone();
        let mut clips = None;
        let mut touches_crtc = false;
        let mut k = 0;
        for i in 0..n_objs {
            let obj = le32(&objs, i * 4);
            if props_of(obj).is_none() {
                return Err(ENOENT);
            }
            for _ in 0..le32(&counts, i * 4) {
                let (p, v) = (le32(&props, k * 4), le64(&values, k * 8));
                k += 1;
                st.set_prop(&mut ms, &mut clips, obj, p, v)?;
            }
            touches_crtc |= matches!(obj, CRTC | PRIMARY | CURSOR | CONNECTOR);
        }
        let old = &st.ms;
        let modeset =
            old.active != ms.active || old.mode != ms.mode || old.connected != ms.connected;
        if modeset && flags & ALLOW_MODESET == 0 {
            return Err(EINVAL);
        }
        State::check(&ms)?;
        if flags & EVENT != 0 && (!touches_crtc || (!old.active && !ms.active)) {
            return Err(EINVAL);
        }
        if flags & TEST_ONLY != 0 {
            return Ok(false);
        }
        if touches_crtc && st.pending.is_some() {
            if flags & NONBLOCK != 0 {
                return Err(EBUSY);
            }
            // A blocking commit waits for the one before it.
            drop(st);
            cx.block = true;
            return Ok(false);
        }
        st.apply(ms, clips.as_deref());
        if touches_crtc {
            let (seq, due) = st.next_vblank(now);
            st.pending = Some(Pending {
                due_ns: due,
                seq,
                event: (flags & EVENT != 0).then(|| (Arc::downgrade(&self.0), user_data)),
            });
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests;
