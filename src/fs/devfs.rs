//! Synthesized `/dev` filesystem.
//!
//! Provides the handful of pseudo-device nodes a POSIX userland expects
//! (`null`, `zero`, `full`, `random`, `urandom`, `tty`, `console`, `ptmx`,
//! `kmsg`) plus a handful of extra character devices (`loop-control`, `rtc0`,
//! `hpet`, `fuse`, `vga_arbiter`) and block devices (`loop0`..`loop7`,
//! `ram0`), without any real hardware behind them. The backend is otherwise
//! stateless apart from a small PRNG used to feed `/dev/random` and
//! `/dev/urandom`.
//!
//! Also provides the standard `/dev/fd`, `/dev/std{in,out,err}`, `/dev/rtc`
//! symlinks and the `/dev/pts`, `/dev/shm`, `/dev/net`, `/dev/mapper`,
//! `/dev/disk`, `/dev/char`, `/dev/block`, `/dev/hugepages` directories
//! (present and listable), and — only when a run is given the host's NVIDIA
//! driver — its device nodes ([`DevFs::with_nvidia`]). Most of those
//! directories are empty — nothing allocates entries under them yet —
//! except `/dev/net`, which holds `/dev/net/tun`.
//!
//! `/dev/shm` is the exception to "empty": it is a real writable tmpfs (as on
//! every Linux system), delegated to an embedded [`TmpFs`] — POSIX shared
//! memory (`shm_open`) and named semaphores (`sem_open`, which musl and glibc
//! both implement as files in `/dev/shm`) need it, and with it Python's
//! `multiprocessing` locks, queues and `shared_memory`.
//!
//! The set of nodes is fixed, so there is no path map: `stat`/`read_at`/
//! `write_at` dispatch on the mount-relative name directly (the one nested
//! path, `net/tun`, is matched as a literal string like everything else). The
//! root (`""`) is the `/dev` directory itself and `readdir("")` enumerates the
//! device names, directories, and symlinks.

use std::io;

use super::{Attrs, DirEntry, MountFs, NodeKind, SetTime, TmpFs};

/// Unix mode type bit for a character device.
const S_IFCHR: u32 = 0o020_000;
/// Unix mode type bit for a directory.
const S_IFDIR: u32 = 0o040_000;
/// Unix mode type bit for a block device.
const S_IFBLK: u32 = 0o060_000;
/// Unix mode type bit for a symbolic link.
const S_IFLNK: u32 = 0o120_000;
/// Mode reported for every char device node: char device, `rw` for everyone.
const CHR_MODE: u32 = S_IFCHR | 0o666;
/// Mode reported for every block device node: block device, `rw` for
/// everyone.
const BLK_MODE: u32 = S_IFBLK | 0o666;

/// Inode of the `/dev` root directory.
const ROOT_INODE: u64 = 1;
/// Base inode for `/dev/pts/<N>` slaves; `+ N` keeps them distinct and clear of
/// the small fixed `/dev` inodes.
const PTS_INODE_BASE: u64 = 0x1000;

/// Encode a device number from `major`/`minor` using the Linux glibc `makedev`
/// layout (matching `crate::kernel::stat::makedev`). For the small in-range
/// values in [`DEVICES`] this is simply `major * 256 + minor`.
const fn makedev(major: u64, minor: u64) -> u64 {
    ((major & 0xfff) << 8) | (minor & 0xff) | ((minor & !0xff) << 12) | ((major & !0xfff) << 32)
}

/// The fixed char-device table at the `/dev` root: `(name, inode, major,
/// minor)`. Inodes are small distinct constants; the root reserves inode 1.
/// Majors/minors are the canonical Linux numbers so `/dev/null` reports
/// `1:3`, etc.
const DEVICES: &[(&str, u64, u64, u64)] = &[
    ("null", 2, 1, 3),
    ("zero", 3, 1, 5),
    ("full", 4, 1, 7),
    ("random", 5, 1, 8),
    ("urandom", 6, 1, 9),
    ("tty", 7, 5, 0),
    ("console", 8, 5, 1),
    ("ptmx", 9, 5, 2),
    ("kmsg", 10, 1, 11),
    // Misc char devices (major 10), plus the RTC (major 254).
    ("loop-control", 17, 10, 237),
    ("rtc0", 18, 254, 0),
    ("hpet", 19, 10, 228),
    ("fuse", 20, 10, 229),
    ("vga_arbiter", 21, 10, 63),
];

/// The one char device that lives under `/dev/net/` rather than the `/dev`
/// root: `(name, inode, major, minor)`, matched as the literal relative path
/// `"net/<name>"`.
const NET_DEVICES: &[(&str, u64, u64, u64)] = &[("tun", 22, 10, 200)];

/// The fixed block-device table at the `/dev` root: `(name, inode, major,
/// minor)`. `loop0`..`loop7` and `ram0` have no backing store; reads report
/// EOF and writes are discarded (see [`DevFs::read_at`]/[`DevFs::write_at`]).
const BLOCK_DEVICES: &[(&str, u64, u64, u64)] = &[
    ("loop0", 23, 7, 0),
    ("loop1", 24, 7, 1),
    ("loop2", 25, 7, 2),
    ("loop3", 26, 7, 3),
    ("loop4", 27, 7, 4),
    ("loop5", 28, 7, 5),
    ("loop6", 29, 7, 6),
    ("loop7", 30, 7, 7),
    ("ram0", 31, 1, 0),
];

/// Plain subdirectories under `/dev`: `(name, inode)`. Present and listable;
/// all but `net` (which holds `tun`, see [`NET_DEVICES`]) are always empty —
/// nothing allocates pty, shm-segment, or `by-id`-style entries yet.
const DIRS: &[(&str, u64)] = &[
    ("pts", 11),
    ("shm", 12),
    ("net", 32),
    ("mapper", 33),
    ("disk", 34),
    ("char", 35),
    ("block", 36),
    ("hugepages", 37),
];

/// Fixed symlinks under `/dev`: `(name, inode, target)`.
const SYMLINKS: &[(&str, u64, &str)] = &[
    ("fd", 13, "/proc/self/fd"),
    ("stdin", 14, "/proc/self/fd/0"),
    ("stdout", 15, "/proc/self/fd/1"),
    ("stderr", 16, "/proc/self/fd/2"),
    // Mirrors udev's usual `rtc -> rtc0` alias.
    ("rtc", 38, "rtc0"),
];

/// A node added to `/dev` for one run ([`DevFs::with_char_device`],
/// [`DevFs::with_dir`]): the host's NVIDIA nodes when the run opts in.
#[derive(Debug, Clone)]
struct Extra {
    /// Its path under `/dev` (`nvidiactl`, `nvidia-caps/nvidia-cap1`).
    rel: String,
    inode: u64,
    /// The device number of a character device, `None` for a directory.
    rdev: Option<u64>,
}

/// The synthesized `/dev` backend.
#[derive(Debug)]
pub struct DevFs {
    /// The writable tmpfs behind `/dev/shm`.
    shm: TmpFs,
    /// Nodes beyond the fixed set, given when the run was set up.
    extra: Vec<Extra>,
}

impl Default for DevFs {
    fn default() -> Self {
        Self::new()
    }
}

impl DevFs {
    #[must_use]
    pub fn new() -> Self {
        Self {
            shm: TmpFs::shmem(),
            extra: Vec::new(),
        }
    }

    /// Add the character device `rel` (a name, or `dir/name` under a
    /// directory added with [`DevFs::with_dir`]) with device number `rdev`
    /// (glibc's `makedev` encoding) and `inode`. Opening it is the kernel's
    /// business (as for the NVIDIA nodes, which it proxies); here it is
    /// listed and `stat`s as `crw-rw-rw-`. A name of the fixed set is
    /// ignored.
    #[must_use]
    pub fn with_char_device(mut self, rel: impl Into<String>, rdev: u64, inode: u64) -> Self {
        self.add_char_device(&rel.into(), rdev, inode);
        self
    }

    /// Add the directory `rel` (`nvidia-caps`), listing what
    /// [`DevFs::with_char_device`] puts under it.
    #[must_use]
    pub fn with_dir(mut self, rel: impl Into<String>, inode: u64) -> Self {
        let rel = rel.into();
        if self.stat(&rel).is_none() {
            self.extra.push(Extra {
                rel,
                inode,
                rdev: None,
            });
        }
        self
    }

    /// With the host's NVIDIA device nodes (`nvidiactl`, `nvidia<N>`,
    /// `nvidia-uvm`, `nvidia-caps/nvidia-cap<N>`), the host's device
    /// numbers, and the inodes an open node's `fstat` reports — for a run
    /// given the host's driver ([`crate::sandbox::SandboxBuilder::nvidia`];
    /// never otherwise).
    #[must_use]
    pub fn with_nvidia(self, host: &crate::nvidia::NvidiaHost) -> Self {
        // As `kernel::nvidia::NvFile::inode`.
        const INODE: u64 = 0x4e56_f000;
        let mut fs = self.with_char_device("nvidiactl", host.ctl_rdev(), INODE);
        if let Some(rdev) = host.uvm_rdev() {
            fs = fs.with_char_device("nvidia-uvm", rdev, INODE + 1);
        }
        for g in host.gpus() {
            fs = fs.with_char_device(
                format!("nvidia{}", g.minor),
                g.rdev,
                INODE + 2 + u64::from(g.minor),
            );
        }
        if !host.caps().is_empty() {
            fs = fs.with_dir("nvidia-caps", INODE + 0x7ff);
            for c in host.caps() {
                fs = fs.with_char_device(
                    format!("nvidia-caps/nvidia-cap{}", c.minor),
                    c.rdev,
                    INODE + 0x800 + u64::from(c.minor),
                );
            }
        }
        fs
    }

    /// An added node by path.
    fn extra_lookup(&self, rel: &str) -> Option<&Extra> {
        self.extra.iter().find(|e| e.rel == rel)
    }

    /// The added nodes directly in the directory `dir` (`""` for `/dev`).
    fn extra_in<'a>(&'a self, dir: &'a str) -> impl Iterator<Item = DirEntry> + 'a {
        self.extra.iter().filter_map(move |e| {
            let name = match e.rel.rsplit_once('/') {
                Some((d, n)) if d == dir => n,
                None if dir.is_empty() => &e.rel,
                _ => return None,
            };
            Some(DirEntry {
                name: name.to_string(),
                kind: if e.rdev.is_some() {
                    NodeKind::CharDevice
                } else {
                    NodeKind::Dir
                },
                inode: e.inode,
            })
        })
    }

    /// The path inside the `/dev/shm` tmpfs for a mount-relative `rel`
    /// (`""` for the `shm` directory itself), or `None` outside it.
    fn shm_rel(rel: &str) -> Option<&str> {
        if rel == "shm" {
            Some("")
        } else {
            rel.strip_prefix("shm/")
        }
    }

    /// Look up a root-level char-device name, returning its `(inode, rdev)`.
    fn lookup(name: &str) -> Option<(u64, u64)> {
        DEVICES
            .iter()
            .find(|(n, ..)| *n == name)
            .map(|(_, inode, major, minor)| (*inode, makedev(*major, *minor)))
    }

    /// Look up a root-level block-device name, returning its `(inode, rdev)`.
    fn block_lookup(name: &str) -> Option<(u64, u64)> {
        BLOCK_DEVICES
            .iter()
            .find(|(n, ..)| *n == name)
            .map(|(_, inode, major, minor)| (*inode, makedev(*major, *minor)))
    }

    /// Look up a char device nested under `/dev/net/`. `rel` must be the
    /// literal relative path `"net/<name>"`.
    fn net_lookup(rel: &str) -> Option<(u64, u64)> {
        let name = rel.strip_prefix("net/")?;
        NET_DEVICES
            .iter()
            .find(|(n, ..)| *n == name)
            .map(|(_, inode, major, minor)| (*inode, makedev(*major, *minor)))
    }

    /// Look up a plain subdirectory name, returning its inode.
    fn dir_lookup(name: &str) -> Option<u64> {
        DIRS.iter()
            .find(|(n, _)| *n == name)
            .map(|(_, inode)| *inode)
    }

    /// Parse a `pts/<N>` relative path into the slave number `N`.
    fn pts_lookup(rel: &str) -> Option<u64> {
        rel.strip_prefix("pts/").and_then(|n| n.parse::<u64>().ok())
    }

    /// Char-device attributes for pty slave `n` (`/dev/pts/<n>`, major 136). The
    /// inode is derived from `n` so a slave fd's `fstat` (which routes here) and a
    /// path `stat` agree — the equality `ttyname()` requires.
    fn pts_attrs(n: u64) -> Attrs {
        Attrs {
            kind: NodeKind::CharDevice,
            size: 0,
            mode: S_IFCHR | 0o620,
            uid: 0,
            gid: 0,
            inode: PTS_INODE_BASE + n,
            nlink: 1,
            rdev: makedev(136, n),
            dev: 0,
            blocks: None,
            ..Attrs::synthetic()
        }
    }

    /// Look up a symlink name, returning its `(inode, target)`.
    fn symlink_lookup(name: &str) -> Option<(u64, &'static str)> {
        SYMLINKS
            .iter()
            .find(|(n, ..)| *n == name)
            .map(|(_, inode, target)| (*inode, *target))
    }

    /// Char-device attributes for a device with the given inode and device
    /// number.
    fn dev_attrs((inode, rdev): (u64, u64)) -> Attrs {
        Attrs {
            kind: NodeKind::CharDevice,
            size: 0,
            mode: CHR_MODE,
            uid: 0,
            gid: 0,
            inode,
            nlink: 1,
            rdev,
            dev: 0,
            blocks: None,
            ..Attrs::synthetic()
        }
    }

    /// Block-device attributes for a device with the given inode and device
    /// number.
    fn blk_attrs((inode, rdev): (u64, u64)) -> Attrs {
        Attrs {
            kind: NodeKind::BlockDevice,
            size: 0,
            mode: BLK_MODE,
            uid: 0,
            gid: 0,
            inode,
            nlink: 1,
            rdev,
            dev: 0,
            blocks: None,
            ..Attrs::synthetic()
        }
    }
}

/// Tag on `/dev/shm` entries' inodes so they never collide with the fixed
/// device inodes (both start numbering low).
const SHM_INODE_TAG: u64 = 1 << 40;

impl DevFs {
    /// Run a namespace-changing operation inside `/dev/shm` (the only
    /// writable directory). Anywhere else under `/dev` it is `EROFS` — or
    /// `EEXIST` for a creation (`creates`) over a fixed node — and the `shm`
    /// mount point itself can't be created or removed.
    fn shm_op(
        &mut self,
        rel: &str,
        creates: bool,
        f: impl FnOnce(&mut TmpFs, &str) -> io::Result<()>,
    ) -> io::Result<()> {
        match Self::shm_rel(rel) {
            Some("") if creates => Err(io::Error::from_raw_os_error(17)), // EEXIST
            Some("") => Err(io::Error::from_raw_os_error(16)),            // EBUSY: the mount point
            Some(r) => f(&mut self.shm, r),
            None if creates && self.stat(rel).is_some() => Err(io::Error::from_raw_os_error(17)),
            None => Err(io::Error::from_raw_os_error(30)), // EROFS
        }
    }
}

fn enoent() -> io::Error {
    io::Error::from_raw_os_error(2) // ENOENT
}
fn enospc() -> io::Error {
    io::Error::from_raw_os_error(28) // ENOSPC
}
fn eisdir() -> io::Error {
    io::Error::from_raw_os_error(21) // EISDIR
}
fn enotdir() -> io::Error {
    io::Error::from_raw_os_error(20) // ENOTDIR
}
fn einval() -> io::Error {
    io::Error::from_raw_os_error(22) // EINVAL
}
fn eagain() -> io::Error {
    io::Error::from_raw_os_error(11) // EAGAIN
}

impl MountFs for DevFs {
    fn fs_type(&self) -> &'static str {
        "devtmpfs"
    }

    /// Made afresh, with the nodes that were added; `/dev/shm`'s contents
    /// are saved with guest memory ([`MountFs::shm_tmpfs`]).
    fn snapshot_ref(&self) -> Option<super::SnapRef<'_>> {
        Some(if self.extra.is_empty() {
            super::SnapRef::Synthetic("devtmpfs")
        } else {
            super::SnapRef::DevTmpfs {
                extra: self
                    .extra
                    .iter()
                    .map(|e| (e.rel.clone(), e.inode, e.rdev))
                    .collect(),
            }
        })
    }

    fn add_char_device(&mut self, rel: &str, rdev: u64, inode: u64) {
        if self.stat(rel).is_none() {
            self.extra.push(Extra {
                rel: rel.to_string(),
                inode,
                rdev: Some(rdev),
            });
        }
    }

    fn shm_tmpfs(&self) -> Option<&TmpFs> {
        Some(&self.shm)
    }

    fn shm_tmpfs_mut(&mut self) -> Option<&mut TmpFs> {
        Some(&mut self.shm)
    }

    fn attach_pages(&mut self, store: &std::sync::Arc<dyn super::PageStore>) {
        self.shm.attach_pages(store);
    }

    fn page_id(&mut self, rel: &str) -> Option<u64> {
        self.shm.page_id(Self::shm_rel(rel)?)
    }

    fn read_only(&self) -> bool {
        false
    }

    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        if let Some(r) = Self::shm_rel(rel) {
            let mut a = self.shm.stat(r)?;
            if r.is_empty() {
                // tmpfs mounted at /dev/shm: world-writable with the sticky bit.
                a.mode = S_IFDIR | 0o1777;
                a.inode = 12;
            } else {
                a.inode |= SHM_INODE_TAG;
            }
            return Some(a);
        }
        if rel.is_empty() {
            // The `/dev` directory itself.
            return Some(Attrs {
                kind: NodeKind::Dir,
                size: 0,
                mode: S_IFDIR | 0o755,
                uid: 0,
                gid: 0,
                inode: ROOT_INODE,
                nlink: 1,
                rdev: 0,
                dev: 0,
                blocks: None,
                ..Attrs::synthetic()
            });
        }
        if let Some(attrs) = Self::lookup(rel).map(Self::dev_attrs) {
            return Some(attrs);
        }
        if let Some(attrs) = Self::block_lookup(rel).map(Self::blk_attrs) {
            return Some(attrs);
        }
        if let Some(attrs) = Self::net_lookup(rel).map(Self::dev_attrs) {
            return Some(attrs);
        }
        if let Some(inode) = Self::dir_lookup(rel) {
            return Some(Attrs {
                kind: NodeKind::Dir,
                size: 0,
                mode: S_IFDIR | 0o755,
                uid: 0,
                gid: 0,
                inode,
                nlink: 1,
                rdev: 0,
                dev: 0,
                blocks: None,
                ..Attrs::synthetic()
            });
        }
        if let Some(e) = self.extra_lookup(rel) {
            return Some(match e.rdev {
                Some(rdev) => Self::dev_attrs((e.inode, rdev)),
                None => Attrs {
                    kind: NodeKind::Dir,
                    size: 0,
                    mode: S_IFDIR | 0o755,
                    uid: 0,
                    gid: 0,
                    inode: e.inode,
                    nlink: 1,
                    rdev: 0,
                    dev: 0,
                    blocks: None,
                    ..Attrs::synthetic()
                },
            });
        }
        // `/dev/pts/<N>` — a pty slave. The pty table owns which slaves are open,
        // but a bare `stat` here is what `ttyname()` verifies the `/proc/self/fd`
        // readlink against (it compares this against the slave fd's `fstat`), so
        // any numeric name resolves to the matching char device (major 136).
        if let Some(n) = Self::pts_lookup(rel) {
            return Some(Self::pts_attrs(n));
        }
        Self::symlink_lookup(rel).map(|(inode, target)| Attrs {
            kind: NodeKind::Symlink,
            size: target.len() as u64,
            mode: S_IFLNK | 0o777,
            uid: 0,
            gid: 0,
            inode,
            nlink: 1,
            rdev: 0,
            dev: 0,
            blocks: None,
            ..Attrs::synthetic()
        })
    }

    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(r) = Self::shm_rel(rel) {
            return self.shm.read_at(r, off, buf);
        }
        match rel {
            // Always EOF: no data ever arrives on these control-only nodes.
            "null" | "tty" | "console" | "kmsg" | "ptmx" | "loop-control" | "rtc0" | "hpet"
            | "fuse" | "vga_arbiter" => Ok(0),
            "zero" | "full" => {
                buf.fill(0);
                Ok(buf.len())
            }
            "random" | "urandom" => {
                // The host's randomness: guests make keys with these bytes.
                crate::entropy::fill(buf);
                Ok(buf.len())
            }
            // /dev/net/tun: open succeeds, but there is no queued traffic and
            // never will be — a nonblocking reader spins on EAGAIN forever.
            "net/tun" => Err(eagain()),
            // loop0..loop7, ram0: no backing store, so every read is
            // immediately EOF.
            _ if Self::block_lookup(rel).is_some() => Ok(0),
            _ if Self::dir_lookup(rel).is_some() => Err(eisdir()),
            _ if Self::symlink_lookup(rel).is_some() => Err(einval()),
            // An added device: opened by the kernel, never read here.
            _ => match self.extra_lookup(rel) {
                Some(e) if e.rdev.is_none() => Err(eisdir()),
                Some(_) => Err(einval()),
                None => Err(enoent()),
            },
        }
    }

    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        if let Some(r) = Self::shm_rel(rel) {
            let mut v = self.shm.readdir(r)?;
            for e in &mut v {
                e.inode |= SHM_INODE_TAG;
            }
            return Ok(v);
        }
        match rel {
            "" => {
                let mut out: Vec<DirEntry> = DEVICES
                    .iter()
                    .map(|(name, inode, ..)| DirEntry {
                        name: (*name).to_string(),
                        kind: NodeKind::CharDevice,
                        inode: *inode,
                    })
                    .collect();
                out.extend(BLOCK_DEVICES.iter().map(|(name, inode, ..)| DirEntry {
                    name: (*name).to_string(),
                    kind: NodeKind::BlockDevice,
                    inode: *inode,
                }));
                out.extend(DIRS.iter().map(|(name, inode)| DirEntry {
                    name: (*name).to_string(),
                    kind: NodeKind::Dir,
                    inode: *inode,
                }));
                out.extend(SYMLINKS.iter().map(|(name, inode, _)| DirEntry {
                    name: (*name).to_string(),
                    kind: NodeKind::Symlink,
                    inode: *inode,
                }));
                out.extend(self.extra_in(""));
                Ok(out)
            }
            "net" => Ok(NET_DEVICES
                .iter()
                .map(|(name, inode, ..)| DirEntry {
                    name: (*name).to_string(),
                    kind: NodeKind::CharDevice,
                    inode: *inode,
                })
                .collect()),
            // `pts`, `mapper`, `disk`, `char`, `block`, `hugepages` exist and
            // are listable, but nothing populates entries under them yet.
            "pts" | "mapper" | "disk" | "char" | "block" | "hugepages" => Ok(Vec::new()),
            _ if Self::lookup(rel).is_some()
                || Self::block_lookup(rel).is_some()
                || Self::net_lookup(rel).is_some()
                || Self::symlink_lookup(rel).is_some() =>
            {
                Err(enotdir())
            }
            _ => match self.extra_lookup(rel) {
                Some(e) if e.rdev.is_none() => Ok(self.extra_in(rel).collect()),
                Some(_) => Err(enotdir()),
                None => Err(enoent()),
            },
        }
    }

    fn write_at(&mut self, rel: &str, off: u64, buf: &[u8]) -> io::Result<usize> {
        if let Some(r) = Self::shm_rel(rel) {
            return self.shm.write_at(r, off, buf);
        }
        match rel {
            // Discard writes, reporting the whole buffer consumed.
            "null" | "zero" | "random" | "urandom" | "tty" | "console" | "kmsg" | "ptmx"
            | "loop-control" | "rtc0" | "hpet" | "fuse" | "vga_arbiter" => Ok(buf.len()),
            // `/dev/full` is always out of space.
            "full" => Err(enospc()),
            // /dev/net/tun: nothing is ever transmitted (stub interface).
            "net/tun" => Ok(0),
            // loop0..loop7, ram0: no backing store, writes are discarded.
            _ if Self::block_lookup(rel).is_some() => Ok(buf.len()),
            _ if Self::dir_lookup(rel).is_some() => Err(eisdir()),
            _ => match self.extra_lookup(rel) {
                Some(e) if e.rdev.is_none() => Err(eisdir()),
                Some(_) => Err(einval()),
                None => Err(enoent()),
            },
        }
    }

    fn create(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.shm_op(rel, true, |fs, r| fs.create(r, mode))
    }
    fn mkdir(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.shm_op(rel, true, |fs, r| fs.mkdir(r, mode))
    }
    fn mknod(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.shm_op(rel, true, |fs, r| fs.mknod(r, mode))
    }
    fn unlink(&mut self, rel: &str) -> io::Result<()> {
        self.shm_op(rel, false, MountFs::unlink)
    }
    fn rmdir(&mut self, rel: &str) -> io::Result<()> {
        self.shm_op(rel, false, MountFs::rmdir)
    }
    fn truncate(&mut self, rel: &str, len: u64) -> io::Result<()> {
        self.shm_op(rel, false, |fs, r| fs.truncate(r, len))
    }
    fn set_times(&mut self, rel: &str, atime: SetTime, mtime: SetTime) -> io::Result<()> {
        match Self::shm_rel(rel) {
            Some(r) => self.shm.set_times(r, atime, mtime),
            None => Ok(()),
        }
    }
    fn read_accessed(
        &mut self,
        rel: &str,
        off: u64,
        buf: &mut [u8],
        atime: super::Atime,
    ) -> io::Result<usize> {
        match Self::shm_rel(rel) {
            Some(r) => self.shm.read_accessed(r, off, buf, atime),
            None => self.read_at(rel, off, buf),
        }
    }
    fn accessed(&mut self, rel: &str, atime: super::Atime) {
        if let Some(r) = Self::shm_rel(rel) {
            self.shm.accessed(r, atime);
        }
    }
    // `/dev/shm` is a tmpfs, with a tmpfs's inode flags; a device node has
    // none (`ENOTTY`, as devtmpfs's own answer for its nodes' drivers).
    fn get_flags(&mut self, rel: &str) -> io::Result<u32> {
        match Self::shm_rel(rel) {
            Some(r) => self.shm.get_flags(r),
            None => Err(super::meta::enotty()),
        }
    }
    fn set_flags(&mut self, rel: &str, flags: u32, bsd: Option<u32>) -> io::Result<()> {
        match Self::shm_rel(rel) {
            Some(r) => self.shm.set_flags(r, flags, bsd),
            None => Err(super::meta::enotty()),
        }
    }
    fn set_owner(&mut self, rel: &str, uid: Option<u32>, gid: Option<u32>) -> io::Result<()> {
        match Self::shm_rel(rel) {
            Some(r) => self.shm.set_owner(r, uid, gid),
            None => Ok(()),
        }
    }
    fn set_mode(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        match Self::shm_rel(rel) {
            Some(r) => self.shm.set_mode(r, mode),
            None => Ok(()),
        }
    }
    fn symlink(&mut self, target: &str, linkpath: &str) -> io::Result<()> {
        self.shm_op(linkpath, true, |fs, r| fs.symlink(target, r))
    }
    fn rename(&mut self, from: &str, to: &str) -> io::Result<()> {
        match (Self::shm_rel(from), Self::shm_rel(to)) {
            (Some(f), Some(t)) if !f.is_empty() && !t.is_empty() => self.shm.rename(f, t),
            (Some(_), _) | (_, Some(_)) => Err(io::Error::from_raw_os_error(18)), // EXDEV
            _ => Err(io::Error::from_raw_os_error(30)),                           // EROFS
        }
    }
    /// A real hard link within `/dev/shm`: musl's `sem_open` makes a
    /// semaphore under a temporary name, maps it, and links it to its real
    /// name — a copy there would be a different semaphore.
    fn link(&mut self, old: &str, new: &str) -> io::Result<()> {
        match (Self::shm_rel(old), Self::shm_rel(new)) {
            (Some(o), Some(n)) if !o.is_empty() && !n.is_empty() => self.shm.link(o, n),
            (Some(_), _) | (_, Some(_)) => Err(io::Error::from_raw_os_error(18)), // EXDEV
            _ => Err(io::Error::from_raw_os_error(30)),                           // EROFS
        }
    }
    fn getxattr(&mut self, rel: &str, name: &str) -> io::Result<Vec<u8>> {
        match Self::shm_rel(rel) {
            Some(r) => self.shm.getxattr(r, name),
            None => Err(io::Error::from_raw_os_error(95)),
        }
    }
    fn setxattr(&mut self, rel: &str, name: &str, value: &[u8]) -> io::Result<()> {
        match Self::shm_rel(rel) {
            Some(r) => self.shm.setxattr(r, name, value),
            None => Err(io::Error::from_raw_os_error(95)),
        }
    }
    fn listxattr(&mut self, rel: &str) -> io::Result<Vec<String>> {
        match Self::shm_rel(rel) {
            Some(r) => self.shm.listxattr(r),
            None => Ok(Vec::new()),
        }
    }
    fn removexattr(&mut self, rel: &str, name: &str) -> io::Result<()> {
        match Self::shm_rel(rel) {
            Some(r) => self.shm.removexattr(r, name),
            None => Err(io::Error::from_raw_os_error(95)),
        }
    }

    fn readlink(&mut self, rel: &str) -> io::Result<String> {
        if let Some(r) = Self::shm_rel(rel) {
            return self.shm.readlink(r);
        }
        if let Some((_, target)) = Self::symlink_lookup(rel) {
            return Ok(target.to_string());
        }
        if rel.is_empty()
            || Self::lookup(rel).is_some()
            || Self::block_lookup(rel).is_some()
            || Self::net_lookup(rel).is_some()
            || Self::dir_lookup(rel).is_some()
            || self.extra_lookup(rel).is_some()
        {
            return Err(einval()); // exists, but is not a symlink
        }
        Err(enoent())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_reads_zeros() {
        let mut fs = DevFs::new();
        let mut buf = [0xffu8; 16];
        assert_eq!(fs.read_at("zero", 0, &mut buf).unwrap(), 16);
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn null_reads_eof_and_accepts_writes() {
        let mut fs = DevFs::new();
        let mut buf = [0u8; 8];
        assert_eq!(fs.read_at("null", 0, &mut buf).unwrap(), 0);
        assert_eq!(fs.write_at("null", 0, b"discarded").unwrap(), 9);
    }

    #[test]
    fn full_write_errors_with_enospc() {
        let mut fs = DevFs::new();
        let err = fs.write_at("full", 0, b"x").unwrap_err();
        assert_eq!(err.raw_os_error(), Some(28));
        // Reads from /dev/full still give zeros.
        let mut buf = [0xffu8; 4];
        assert_eq!(fs.read_at("full", 0, &mut buf).unwrap(), 4);
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn urandom_fills_non_zero_bytes() {
        let mut fs = DevFs::new();
        let mut buf = [0u8; 64];
        assert_eq!(fs.read_at("urandom", 0, &mut buf).unwrap(), 64);
        // Overwhelmingly likely at least one byte is non-zero.
        assert!(buf.iter().any(|&b| b != 0));
    }

    #[test]
    fn random_accepts_writes() {
        let mut fs = DevFs::new();
        assert_eq!(fs.write_at("random", 0, b"seed").unwrap(), 4);
        assert_eq!(fs.write_at("urandom", 0, b"seed").unwrap(), 4);
    }

    #[test]
    fn added_devices_are_listed_and_stat() {
        let plain = DevFs::new().readdir("").unwrap().len();
        let mut fs = DevFs::new()
            .with_char_device("nvidiactl", makedev(195, 255), 0x4e56_f000)
            .with_dir("nvidia-caps", 0x4e56_f7ff)
            .with_char_device("nvidia-caps/nvidia-cap1", makedev(511, 1), 0x4e56_f801)
            // Not over a fixed node.
            .with_char_device("null", makedev(9, 9), 99);
        let root = fs.readdir("").unwrap();
        assert_eq!(root.len(), plain + 2);
        let ctl = root.iter().find(|e| e.name == "nvidiactl").unwrap();
        assert_eq!((ctl.kind, ctl.inode), (NodeKind::CharDevice, 0x4e56_f000));
        let a = fs.stat("nvidiactl").unwrap();
        assert_eq!(a.kind, NodeKind::CharDevice);
        assert_eq!(a.mode, S_IFCHR | 0o666);
        assert_eq!((a.rdev, a.inode), (makedev(195, 255), 0x4e56_f000));
        assert_eq!(fs.stat("nvidia-caps").unwrap().kind, NodeKind::Dir);
        let caps = fs.readdir("nvidia-caps").unwrap();
        assert_eq!(caps.len(), 1);
        assert_eq!(caps[0].name, "nvidia-cap1");
        assert_eq!(
            fs.stat("nvidia-caps/nvidia-cap1").unwrap().rdev,
            makedev(511, 1)
        );
        assert_eq!(fs.stat("null").unwrap().rdev, makedev(1, 3));
        assert_eq!(
            fs.readdir("nvidiactl").unwrap_err().raw_os_error(),
            Some(20)
        );
        assert_eq!(
            fs.create("nvidiactl", 0o644).unwrap_err().raw_os_error(),
            Some(17)
        );
        assert!(fs.stat("nvidia0").is_none());
        // None of it without being asked.
        assert!(DevFs::new().stat("nvidiactl").is_none());
    }

    #[test]
    fn readdir_lists_all_nodes() {
        let mut fs = DevFs::new();
        let mut names: Vec<_> = fs
            .readdir("")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "block",
                "char",
                "console",
                "disk",
                "fd",
                "full",
                "fuse",
                "hpet",
                "hugepages",
                "kmsg",
                "loop-control",
                "loop0",
                "loop1",
                "loop2",
                "loop3",
                "loop4",
                "loop5",
                "loop6",
                "loop7",
                "mapper",
                "net",
                "null",
                "ptmx",
                "pts",
                "ram0",
                "random",
                "rtc",
                "rtc0",
                "shm",
                "stderr",
                "stdin",
                "stdout",
                "tty",
                "urandom",
                "vga_arbiter",
                "zero",
            ]
        );
        // Every char-device entry is reported as such.
        assert!(
            fs.readdir("")
                .unwrap()
                .iter()
                .filter(|e| DEVICES.iter().any(|(n, ..)| *n == e.name))
                .all(|e| e.kind == NodeKind::CharDevice)
        );
        // Every block-device entry is reported as such.
        assert!(
            fs.readdir("")
                .unwrap()
                .iter()
                .filter(|e| BLOCK_DEVICES.iter().any(|(n, ..)| *n == e.name))
                .all(|e| e.kind == NodeKind::BlockDevice)
        );
    }

    #[test]
    fn stat_reports_char_devices() {
        let mut fs = DevFs::new();
        let a = fs.stat("null").unwrap();
        assert_eq!(a.kind, NodeKind::CharDevice);
        assert_eq!(a.mode, S_IFCHR | 0o666);
        assert_eq!(a.size, 0);
        assert_eq!(a.nlink, 1);
        // Distinct inodes per device.
        assert_ne!(
            fs.stat("null").unwrap().inode,
            fs.stat("zero").unwrap().inode
        );
        // The root is a directory.
        assert_eq!(fs.stat("").unwrap().kind, NodeKind::Dir);
    }

    #[test]
    fn stat_reports_canonical_device_numbers() {
        let mut fs = DevFs::new();
        // /dev/null is the canonical char device 1:3.
        assert_eq!(fs.stat("null").unwrap().rdev, makedev(1, 3));
        assert_eq!(fs.stat("zero").unwrap().rdev, makedev(1, 5));
        assert_eq!(fs.stat("full").unwrap().rdev, makedev(1, 7));
        assert_eq!(fs.stat("random").unwrap().rdev, makedev(1, 8));
        assert_eq!(fs.stat("urandom").unwrap().rdev, makedev(1, 9));
        assert_eq!(fs.stat("tty").unwrap().rdev, makedev(5, 0));
        // Small values collapse to major*256 + minor.
        assert_eq!(fs.stat("null").unwrap().rdev, 256 + 3);
        // The /dev root directory carries no device number.
        assert_eq!(fs.stat("").unwrap().rdev, 0);
    }

    #[test]
    fn unknown_name_is_enoent() {
        let mut fs = DevFs::new();
        assert!(fs.stat("nope").is_none());
        let mut buf = [0u8; 4];
        assert_eq!(
            fs.read_at("nope", 0, &mut buf).unwrap_err().raw_os_error(),
            Some(2)
        );
        assert_eq!(
            fs.write_at("nope", 0, b"x").unwrap_err().raw_os_error(),
            Some(2)
        );
    }

    #[test]
    fn not_read_only() {
        assert!(!DevFs::new().read_only());
    }

    #[test]
    fn console_ptmx_kmsg_have_canonical_numbers_and_behave_like_devices() {
        let mut fs = DevFs::new();
        assert_eq!(fs.stat("console").unwrap().rdev, makedev(5, 1));
        assert_eq!(fs.stat("ptmx").unwrap().rdev, makedev(5, 2));
        assert_eq!(fs.stat("kmsg").unwrap().rdev, makedev(1, 11));
        for name in ["console", "ptmx", "kmsg"] {
            let a = fs.stat(name).unwrap();
            assert_eq!(a.kind, NodeKind::CharDevice);
            assert_eq!(a.mode, S_IFCHR | 0o666);
            // Always EOF on read, writes are swallowed.
            let mut buf = [0u8; 4];
            assert_eq!(fs.read_at(name, 0, &mut buf).unwrap(), 0);
            assert_eq!(fs.write_at(name, 0, b"x").unwrap(), 1);
        }
    }

    #[test]
    fn symlinks_resolve_to_proc_self_fd() {
        let mut fs = DevFs::new();
        assert_eq!(fs.readlink("fd").unwrap(), "/proc/self/fd");
        assert_eq!(fs.readlink("stdin").unwrap(), "/proc/self/fd/0");
        assert_eq!(fs.readlink("stdout").unwrap(), "/proc/self/fd/1");
        assert_eq!(fs.readlink("stderr").unwrap(), "/proc/self/fd/2");
        for name in ["fd", "stdin", "stdout", "stderr"] {
            let a = fs.stat(name).unwrap();
            assert_eq!(a.kind, NodeKind::Symlink);
            assert_eq!(a.mode, S_IFLNK | 0o777);
        }
    }

    #[test]
    fn pts_and_shm_dirs_present_and_listable() {
        let mut fs = DevFs::new();
        for name in ["pts", "shm"] {
            assert_eq!(fs.stat(name).unwrap().kind, NodeKind::Dir);
            assert_eq!(fs.readdir(name).unwrap().len(), 0);
        }
    }

    #[test]
    fn readlink_on_non_symlink_is_einval() {
        let mut fs = DevFs::new();
        assert_eq!(fs.readlink("null").unwrap_err().raw_os_error(), Some(22));
        assert_eq!(fs.readlink("pts").unwrap_err().raw_os_error(), Some(22));
        assert_eq!(fs.readlink("").unwrap_err().raw_os_error(), Some(22));
    }

    #[test]
    fn loop0_is_block_device_with_correct_rdev() {
        let mut fs = DevFs::new();
        let a = fs.stat("loop0").unwrap();
        assert_eq!(a.kind, NodeKind::BlockDevice);
        assert_eq!(a.mode, S_IFBLK | 0o666);
        assert_eq!(a.rdev, makedev(7, 0));
        // Reads report EOF, writes are discarded (no backing store).
        let mut buf = [0xffu8; 8];
        assert_eq!(fs.read_at("loop0", 0, &mut buf).unwrap(), 0);
        assert_eq!(fs.write_at("loop0", 0, b"data").unwrap(), 4);
    }

    #[test]
    fn loop_devices_and_ram0_have_canonical_numbers() {
        let mut fs = DevFs::new();
        for i in 0..8u64 {
            let name = format!("loop{i}");
            assert_eq!(fs.stat(&name).unwrap().rdev, makedev(7, i));
            assert_eq!(fs.stat(&name).unwrap().kind, NodeKind::BlockDevice);
        }
        assert_eq!(fs.stat("ram0").unwrap().rdev, makedev(1, 0));
        assert_eq!(fs.stat("ram0").unwrap().kind, NodeKind::BlockDevice);
    }

    #[test]
    fn net_tun_is_char_device_with_correct_rdev_and_stub_io() {
        let mut fs = DevFs::new();
        let a = fs.stat("net/tun").unwrap();
        assert_eq!(a.kind, NodeKind::CharDevice);
        assert_eq!(a.mode, S_IFCHR | 0o666);
        assert_eq!(a.rdev, makedev(10, 200));
        // Open succeeds (stat above), but read/write are stubs.
        let mut buf = [0u8; 8];
        assert_eq!(
            fs.read_at("net/tun", 0, &mut buf)
                .unwrap_err()
                .raw_os_error(),
            Some(11) // EAGAIN
        );
        assert_eq!(fs.write_at("net/tun", 0, b"packet").unwrap(), 0);
    }

    #[test]
    fn ls_dev_net_lists_tun() {
        let mut fs = DevFs::new();
        assert_eq!(fs.stat("net").unwrap().kind, NodeKind::Dir);
        let names: Vec<_> = fs
            .readdir("net")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, vec!["tun"]);
    }

    #[test]
    fn new_char_devices_have_canonical_numbers() {
        let mut fs = DevFs::new();
        assert_eq!(fs.stat("loop-control").unwrap().rdev, makedev(10, 237));
        assert_eq!(fs.stat("rtc0").unwrap().rdev, makedev(254, 0));
        assert_eq!(fs.stat("hpet").unwrap().rdev, makedev(10, 228));
        assert_eq!(fs.stat("fuse").unwrap().rdev, makedev(10, 229));
        assert_eq!(fs.stat("vga_arbiter").unwrap().rdev, makedev(10, 63));
        for name in ["loop-control", "rtc0", "hpet", "fuse", "vga_arbiter"] {
            let a = fs.stat(name).unwrap();
            assert_eq!(a.kind, NodeKind::CharDevice);
            assert_eq!(a.mode, S_IFCHR | 0o666);
        }
    }

    #[test]
    fn rtc_symlink_resolves_to_rtc0() {
        let mut fs = DevFs::new();
        assert_eq!(fs.readlink("rtc").unwrap(), "rtc0");
        assert_eq!(fs.stat("rtc").unwrap().kind, NodeKind::Symlink);
        // The target itself is the real rtc0 character device.
        assert_eq!(fs.stat("rtc0").unwrap().kind, NodeKind::CharDevice);
    }

    #[test]
    fn new_dirs_present_and_listable() {
        let mut fs = DevFs::new();
        for name in ["net", "mapper", "disk", "char", "block", "hugepages"] {
            assert_eq!(fs.stat(name).unwrap().kind, NodeKind::Dir, "{name}");
        }
        // Only "net" has entries (tun); the rest are empty.
        for name in ["mapper", "disk", "char", "block", "hugepages"] {
            assert_eq!(fs.readdir(name).unwrap().len(), 0, "{name}");
        }
    }

    #[test]
    fn existing_symlinks_still_resolve() {
        // Re-verifies fd/stdin/stdout/stderr weren't disturbed by the new
        // nested "net/tun" node or the new "rtc" symlink.
        let mut fs = DevFs::new();
        assert_eq!(fs.readlink("fd").unwrap(), "/proc/self/fd");
        assert_eq!(fs.readlink("stdin").unwrap(), "/proc/self/fd/0");
        assert_eq!(fs.readlink("stdout").unwrap(), "/proc/self/fd/1");
        assert_eq!(fs.readlink("stderr").unwrap(), "/proc/self/fd/2");
    }

    #[test]
    fn dev_shm_is_a_writable_tmpfs() {
        let mut d = DevFs::new();
        let st = d.stat("shm").unwrap();
        assert_eq!(st.mode, S_IFDIR | 0o1777);
        d.create("shm/sem.x", 0o600).unwrap();
        assert_eq!(d.write_at("shm/sem.x", 0, b"abc").unwrap(), 3);
        let mut b = [0u8; 3];
        assert_eq!(d.read_at("shm/sem.x", 0, &mut b).unwrap(), 3);
        assert_eq!(&b, b"abc");
        let names: Vec<_> = d
            .readdir("shm")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, vec!["sem.x".to_string()]);
        d.rename("shm/sem.x", "shm/y").unwrap();
        assert!(d.stat("shm/y").unwrap().inode > 1 << 40, "tagged inode");
        assert_eq!(
            d.rename("shm/y", "null").unwrap_err().raw_os_error(),
            Some(18)
        );
        d.unlink("shm/y").unwrap();
        assert!(d.stat("shm/y").is_none());
        // Elsewhere /dev stays read-only.
        assert_eq!(
            d.create("newnode", 0o600).unwrap_err().raw_os_error(),
            Some(30)
        );
        assert_eq!(
            d.create("null", 0o600).unwrap_err().raw_os_error(),
            Some(17)
        );
        assert_eq!(d.unlink("null").unwrap_err().raw_os_error(), Some(30));
    }
}
