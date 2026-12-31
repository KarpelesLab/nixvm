//! The nixvm virtual filesystem.
//!
//! A [`MountTable`] resolves an absolute guest path to `(backend, relative
//! path)` by longest-prefix match, then delegates to a [`MountFs`] backend. The
//! kernel's file syscalls (`openat`, `read`, `getdents64`, `stat`, …) are
//! written entirely against these traits.
//!
//! Backends (added over Phases 4, 7):
//!
//! * **squashfs** — the read-only Alpine root image.
//! * **overlay** — copy-on-write: a writable upper (tmpfs) over a read-only
//!   lower (squashfs), giving `/` its mutable-but-ephemeral behavior.
//! * **passthrough** — maps a host directory (the cwd) to `/work`, read-write.
//! * **tmpfs** — in-memory, for `/tmp` and overlay uppers.
//! * **procfs / devfs** — synthesized `/proc`, `/sys`, `/dev`.
//! * **apkg** — the AzusaOS package tree, `/pkg/main` (`apkg` feature).
//! * **url** — files read from `http(s)://` URLs (`urlfs`, `fetch` feature).
//!
//! The trait is *path + offset* rather than open-handle based, so read-only
//! backends implement just three methods and everything else defaults to
//! `EROFS`. (Pattern proven in univdreams' `fsmount`.)

use std::io;

#[cfg(all(feature = "apkg", not(target_arch = "wasm32")))]
pub mod apkgfs;
pub mod blockdev;
pub mod cgroupfs;
pub mod devfs;
pub mod devnodes;
#[cfg(feature = "fstool")]
pub mod fstoolfs;
pub mod meta;
pub mod mount;
pub mod overlay;
#[cfg(any(unix, nixvm_linux))]
pub mod passthrough;
pub mod procfs;
#[cfg(any(unix, nixvm_linux))]
pub mod protect;
pub mod sysfs;
pub mod tar;
pub mod tmpfs;
#[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
pub mod urlfs;
pub mod wrap;

#[cfg(all(feature = "apkg", not(target_arch = "wasm32")))]
pub use apkgfs::ApkgFs;
pub use cgroupfs::{CgroupFs, CgroupTree};
pub use devfs::DevFs;
#[cfg(feature = "fstool")]
pub use fstoolfs::FsToolMount;
pub use meta::{Atime, Time, flags};
pub use mount::{MountEntry, MountTable, OpenPath, PathMove, PivotMap, Propagation};
pub use overlay::Overlay;
#[cfg(any(unix, nixvm_linux))]
pub use passthrough::Passthrough;
pub use procfs::{ProcExtra, ProcFs, ProcSelf, ProcTask, Sandbox, TaskPart};
pub use sysfs::SysFs;
pub use tmpfs::TmpFs;
#[cfg(any(unix, nixvm_linux))]
pub(crate) use tmpfs::TmpPool;
#[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
pub use urlfs::{UrlClient, UrlFile, UrlFs};
pub use wrap::{ReadOnly, Shared};

/// The kind of a filesystem node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    File,
    Dir,
    Symlink,
    CharDevice,
    BlockDevice,
    Fifo,
    Socket,
}

/// Metadata for one node (the subset the kernel maps into guest `stat`).
#[derive(Debug, Clone)]
pub struct Attrs {
    pub kind: NodeKind,
    pub size: u64,
    /// Unix mode bits (permission + type).
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    /// When its contents were last read (`st_atim`).
    pub atime: Time,
    /// When its contents last changed (`st_mtim`).
    pub mtime: Time,
    /// When the node itself last changed: its contents, mode, owner, link
    /// count, extended attributes or flags (`st_ctim`).
    pub ctime: Time,
    /// When it was made (`statx`'s `stx_btime`), on a filesystem that
    /// records it: tmpfs, ext4, a host directory whose filesystem does.
    pub btime: Option<Time>,
    /// Its inode flags ([`flags`], the `FS_*_FL` bits `FS_IOC_GETFLAGS`
    /// reads); `0` on a filesystem that keeps none.
    pub flags: u32,
    /// Whether [`Self::flags`] is all there is to say: the filesystem keeps
    /// inode flags and reports them here, as tmpfs does. Not where it keeps
    /// none, nor where only [`MountFs::get_flags`] reads them (a host
    /// directory, whose host enforces its own).
    pub keeps_flags: bool,
    /// The Darwin `st_flags` a Darwin task set on it (`chflags`), whole:
    /// the ones Linux has too (immutable, append-only, no-dump) are also in
    /// [`Self::flags`], which is what enforces them.
    pub bsd_flags: u32,
    pub inode: u64,
    pub nlink: u32,
    /// Device number (major/minor, `st_rdev`) for a character or block special
    /// file; `0` for every other node kind.
    pub rdev: u64,
    /// The device the node is on (`st_dev`, see [`blockdev`]): filled in by
    /// the [`MountTable`] from the mount it was found through; `0` from a
    /// backend.
    pub dev: u64,
    /// The 512-byte blocks the node's contents use (`st_blocks`), for a
    /// backend that knows (a sparse file uses fewer than its size); `None`
    /// counts its size in whole pages.
    pub blocks: Option<u64>,
}

impl Attrs {
    /// A node of `kind` and `mode` (type and permission bits) with nothing
    /// else to say for itself: root's, one link, empty, its times the epoch.
    /// A synthetic node starts from this and fills in what it knows.
    #[must_use]
    pub const fn new(kind: NodeKind, mode: u32) -> Self {
        Self {
            kind,
            size: 0,
            mode,
            uid: 0,
            gid: 0,
            atime: Time::ZERO,
            mtime: Time::ZERO,
            ctime: Time::ZERO,
            btime: None,
            flags: 0,
            keeps_flags: false,
            bsd_flags: 0,
            inode: 0,
            nlink: 1,
            rdev: 0,
            dev: 0,
            blocks: None,
        }
    }

    /// [`Self::new`] with all three times `t` (a synthetic node's: when the
    /// VM started, say).
    #[must_use]
    pub const fn at(kind: NodeKind, mode: u32, t: Time) -> Self {
        let mut a = Self::new(kind, mode);
        a.atime = t;
        a.mtime = t;
        a.ctime = t;
        a
    }

    /// What a synthetic node (one of `/proc`, `/sys`, `/dev`, a pipe, a
    /// socket) has for everything it doesn't say itself: the three times
    /// when the VM started ([`Time::boot`]), no birth time, no flags. For a
    /// struct update: `Attrs { kind, mode, ..Attrs::synthetic() }`.
    #[must_use]
    pub fn synthetic() -> Self {
        Self::at(NodeKind::File, 0, Time::boot())
    }

    /// `st_blocks`: what the backend says, or the size rounded up to a 4 KiB
    /// page (8 blocks), as a page-granular filesystem holds it.
    #[must_use]
    pub fn st_blocks(&self) -> u64 {
        self.blocks.unwrap_or(self.size.div_ceil(4096) * 8)
    }
}

/// One field of a `utimensat`/`futimens` request (`atime` or `mtime`).
///
/// The kernel decodes each `struct timespec`'s `tv_nsec` sentinel into this
/// before handing it to a backend, so backends never re-interpret the raw
/// `UTIME_NOW`/`UTIME_OMIT` values themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetTime {
    /// `UTIME_OMIT` — leave this timestamp unchanged.
    Omit,
    /// `UTIME_NOW` (or a NULL `times` array) — set to the current time.
    Now,
    /// An explicit `(tv_sec, tv_nsec)` value.
    Set { sec: i64, nsec: i64 },
}

impl SetTime {
    /// Set to exactly `t` (a copy carrying a node's times over).
    #[must_use]
    pub const fn at(t: Time) -> Self {
        Self::Set {
            sec: t.sec,
            nsec: t.nsec as i64,
        }
    }
}

/// One entry returned by [`MountFs::readdir`].
#[derive(Debug, Clone)]
pub struct DirEntry {
    pub name: String,
    pub kind: NodeKind,
    pub inode: u64,
}

/// Where a shared-memory filesystem keeps its files' contents: pages of
/// guest memory, which the kernel maps straight into the address spaces that
/// map the files. Ids are the store's; a file's is made with it and released
/// when the file goes.
pub trait PageStore: Send + Sync + std::fmt::Debug {
    /// A new, empty file's id; `None` if the store can't hold one yet.
    fn create(&self) -> Option<u64>;
    /// The file is gone (its pages live on in mappings that still map them).
    fn release(&self, id: u64);
    /// The file's size.
    fn len(&self, id: u64) -> u64;
    /// Read from `off` into `buf`: how many bytes, up to the end of the file.
    fn read(&self, id: u64, off: u64, buf: &mut [u8]) -> usize;
    /// Write `data` at `off`, growing the file if it ends past it.
    ///
    /// # Errors
    /// `ENOSPC` with no memory for it.
    fn write(&self, id: u64, off: u64, data: &[u8]) -> io::Result<()>;
    /// Make the file `len` bytes long.
    ///
    /// # Errors
    /// None so far: growing is sparse.
    fn set_len(&self, id: u64, len: u64) -> io::Result<()>;
    /// How many pages the file holds (a hole holds none).
    fn resident(&self, id: u64) -> u64;
    /// When something was last stored into the file through a mapping, as
    /// far as that was noticed: at the first store there. `take`: only this
    /// once. `None` if nothing was since it was last taken.
    fn stored(&self, _id: u64, _take: bool) -> Option<Time> {
        None
    }
    /// The file was given times of its own: notice the next store through
    /// any mapping again.
    fn rearm(&self, _id: u64) {}
}

/// A regular file's contents that never change, readable without going
/// through the filesystem (and the mount table's locks): what the kernel
/// fills a mapping's pages from as they're first touched, rather than reading
/// the whole mapping when it's made ([`MountFs::page_source`]).
///
/// It must stay valid, and its bytes the same, for as long as it lives —
/// files of an immutable package, say — and must take no lock of the kernel's
/// (it's read with the guest's memory locked).
pub trait PageSource: Send + Sync + std::fmt::Debug {
    /// Read from `off` into `buf`: how many bytes, short only at the end.
    ///
    /// # Errors
    /// The backend's I/O error.
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<usize>;

    /// The inode of the file these are the contents of, if the source knows
    /// it: a source whose inode isn't the one the file's `stat` gave (the
    /// name was pointed at another file in between) is not used for it.
    fn inode(&self) -> Option<u64> {
        None
    }
}

/// Who is told that a node has another inode number from now on: the
/// kernel's change notifications (inotify, kqueue), FIFOs and file locks, which
/// know a node by its device and inode number. An overlay's copy-up moves a node from its
/// lower layer's inode to its upper layer's, and they have to follow.
pub trait NodeMoves: Send + Sync + std::fmt::Debug {
    /// Whether anything watches or is locked at all: a move is only worth telling then.
    fn active(&self) -> bool;
    /// The node of device `dev` that was inode `from` is inode `to`.
    fn moved(&self, dev: u64, from: u64, to: u64);
}

/// A filesystem's own `ioctl`s on its files and directories
/// ([`MountFs::ioctl_handler`]): apkg's queries on `/pkg/main`
/// (`docs/ioctl.md` of the `apkg` crate).
///
/// It is called with no lock of the kernel's held (an answer may take a
/// download), so it must take none.
pub trait IoctlHandler: Send + Sync + std::fmt::Debug {
    /// Answer request `cmd` given the caller's buffer `input`
    /// (`_IOC_SIZE(cmd)` bytes): what to copy back into it (at most
    /// `input.len()` bytes), or an errno; `ENOTTY` for a request that isn't
    /// this filesystem's, which the kernel then answers as for any file.
    ///
    /// # Errors
    /// The errno the `ioctl` fails with.
    fn ioctl(&self, cmd: u32, input: &[u8]) -> Result<Vec<u8>, i32>;
}

/// Whether `cmd` is one of apkg's query requests as encoded: type `'a'`,
/// read and write, a buffer of some size (`_IOWR('a', nr, char[size])`) —
/// the only requests the kernel hands a filesystem's [`IoctlHandler`].
#[must_use]
pub fn is_apkg_ioctl(cmd: u32) -> bool {
    cmd >> 30 == 3 && (cmd >> 8) & 0xff == u32::from(b'a') && (cmd >> 16) & 0x3fff != 0
}

/// A filesystem backend mounted at some point in the [`MountTable`].
///
/// Only `stat`, `read_at`, and `readdir` are required; every mutating method
/// defaults to `EROFS`, so a read-only backend (like squashfs) implements the
/// three required methods and nothing else.
pub trait MountFs: std::fmt::Debug + Send {
    // ---- required (read side) ----
    fn stat(&mut self, rel: &str) -> Option<Attrs>;
    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize>;
    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>>;

    // ---- optional (write side); default read-only ----
    /// Keep regular files' contents in `store` from now on, if this is a
    /// shared-memory filesystem ([`TmpFs::shmem`]); others ignore it.
    fn attach_pages(&mut self, _store: &std::sync::Arc<dyn PageStore>) {}

    /// The id in the page store of `rel`'s contents, if they live there.
    fn page_id(&mut self, _rel: &str) -> Option<u64> {
        None
    }

    /// Add the character device `rel` to a devtmpfs, for a device attached
    /// after it was mounted; other filesystems have none of the kernel's.
    fn add_char_device(&mut self, _rel: &str, _rdev: u64, _inode: u64) {}

    /// The shared-memory tmpfs this filesystem is or holds (`/dev/shm` in a
    /// devtmpfs), for a snapshot to save and restore with guest memory.
    fn shm_tmpfs(&self) -> Option<&TmpFs> {
        None
    }

    /// [`Self::shm_tmpfs`], to restore it.
    fn shm_tmpfs_mut(&mut self) -> Option<&mut TmpFs> {
        None
    }

    /// The contents of regular file `rel`, if they never change: its
    /// mappings' pages are then read from it as they're touched (see
    /// [`PageSource`]). `None`, the default, has a mapping read the file
    /// through the filesystem when it's made.
    fn page_source(&mut self, _rel: &str) -> Option<std::sync::Arc<dyn PageSource>> {
        None
    }

    /// What answers this filesystem's own `ioctl`s on `rel` (any of its
    /// files or directories, the root too), if it has any (see
    /// [`IoctlHandler`]). `None`, the default: every request on its files is
    /// the kernel's to answer.
    fn ioctl_handler(&mut self, _rel: &str) -> Option<std::sync::Arc<dyn IoctlHandler>> {
        None
    }

    /// Charge this filesystem's in-memory contents to `quota` from now on. A
    /// backend holding no host memory for the guest doesn't need this.
    fn attach_quota(&mut self, _quota: &std::sync::Arc<crate::limits::Quota>) {}

    /// Give writable tmpfs files the VM's transferable page backing.
    #[cfg(any(unix, nixvm_linux))]
    #[doc(hidden)]
    fn attach_tmp_pool(&mut self, _pool: &std::sync::Arc<tmpfs::TmpPool>) {}

    /// Charge growth on the host's disk to `quota` from now on. A backend that
    /// doesn't write to the host doesn't need this.
    fn attach_disk_quota(&mut self, _quota: &std::sync::Arc<crate::limits::Quota>) {}

    /// Register the disks this filesystem's files are on with `disks` (a host
    /// directory is one; an overlay has its layers'), or keep the list to show
    /// it (procfs, sysfs). Called once, when the filesystem is first mounted.
    fn attach_disks(&mut self, _disks: &blockdev::SharedDisks) {}

    /// The disk this filesystem is, if it's one: its files' `st_dev`.
    fn own_dev(&self) -> Option<u64> {
        None
    }

    /// Tell `moves` when a node of this filesystem, which is device `dev`,
    /// gets another inode number (see [`NodeMoves`]). Only a filesystem
    /// whose nodes can (an overlay's, at copy-up) needs this.
    fn attach_node_moves(&mut self, _dev: u64, _moves: &std::sync::Arc<dyn NodeMoves>) {}

    /// The host's file behind `rel` (a symbolic link itself, if it is
    /// one), open as a path only (`O_PATH`), if this filesystem is a host
    /// directory: what the host's own change notifications are asked about.
    #[cfg(any(target_os = "linux", nixvm_linux))]
    fn host_handle(&mut self, _rel: &str) -> Option<std::os::fd::OwnedFd> {
        None
    }

    /// The disk holding `rel`'s contents, if they're on one: what reading and
    /// writing it does I/O to (for an overlay, the disk of the layer it's in).
    fn data_dev(&mut self, _rel: &str) -> Option<u64> {
        self.own_dev()
    }

    /// The filesystem's type name, as `/proc/self/mountinfo` shows it.
    fn fs_type(&self) -> &'static str {
        "tmpfs"
    }

    /// The guest namespace pinned by this nsfs mount, if any.
    fn namespace(&self) -> Option<(&'static str, u32)> {
        None
    }

    fn read_only(&self) -> bool {
        true
    }
    fn write_at(&mut self, _rel: &str, _off: u64, _buf: &[u8]) -> io::Result<usize> {
        Err(erofs())
    }
    fn create(&mut self, _rel: &str, _mode: u32) -> io::Result<()> {
        Err(erofs())
    }
    fn mkdir(&mut self, _rel: &str, _mode: u32) -> io::Result<()> {
        Err(erofs())
    }
    /// Create a special node (`mknod`/`mkfifo`). `mode` carries the full type
    /// bits (`S_IFREG`/`S_IFIFO`/…) plus permission bits. A writable in-memory
    /// backend models regular files and FIFOs; anything it can't represent
    /// (device nodes, sockets) is left to report `EPERM`. The default is
    /// `EROFS` (read-only backends) — the kernel maps an unsupported node type
    /// to `EPERM` before reaching a writable backend.
    fn mknod(&mut self, _rel: &str, _mode: u32) -> io::Result<()> {
        Err(erofs())
    }
    /// Make the device node `rdev` (`mode` as for [`Self::mknod`]): the copy
    /// an overlay makes of one its lower layer has. (A guest makes none.)
    /// `EPERM` where the filesystem can't hold one.
    fn mkdev(&mut self, _rel: &str, _mode: u32, _rdev: u64) -> io::Result<()> {
        Err(io::Error::from_raw_os_error(1))
    }
    fn unlink(&mut self, _rel: &str) -> io::Result<()> {
        Err(erofs())
    }
    fn rmdir(&mut self, _rel: &str) -> io::Result<()> {
        Err(erofs())
    }
    fn truncate(&mut self, _rel: &str, _len: u64) -> io::Result<()> {
        Err(erofs())
    }
    /// Set the node's access and modification times (`utimensat`/`futimens`).
    /// Each field is a [`SetTime`]: `Omit` leaves it unchanged, `Now` uses the
    /// current time, `Set` an explicit value (its nanoseconds checked by the
    /// caller); the status-change time becomes now either way. The default
    /// accepts the call without storing anything, so a backend that doesn't
    /// model per-node timestamps (procfs/sysfs) doesn't fail a `touch`; a
    /// writable backend overrides to actually store them.
    fn set_times(&mut self, _rel: &str, _atime: SetTime, _mtime: SetTime) -> io::Result<()> {
        Ok(())
    }

    /// [`Self::read_at`] for a guest's own `read` of the file, which counts
    /// as an access: its access time is updated as `atime` says (in the one
    /// lookup, where the filesystem keeps the time itself). The default
    /// only reads: right for a filesystem whose access times are somebody
    /// else's to keep (a host directory's are the host's, which updates
    /// them as its own mount options say) or nobody's (a read-only image).
    fn read_accessed(
        &mut self,
        rel: &str,
        off: u64,
        buf: &mut [u8],
        _atime: Atime,
    ) -> io::Result<usize> {
        self.read_at(rel, off, buf)
    }

    /// The node `rel` was read without [`Self::read_accessed`] — a directory
    /// listed, a symbolic link's target read, a file's cached pages read or
    /// mapped: update its access time as `atime` says. The default does
    /// nothing (see [`Self::read_accessed`]).
    fn accessed(&mut self, _rel: &str, _atime: Atime) {}

    /// The node's inode flags ([`flags`]), as `FS_IOC_GETFLAGS` reads them.
    /// The default is `ENOTTY`, what Linux answers on a filesystem that has
    /// none (procfs, sysfs, squashfs).
    fn get_flags(&mut self, _rel: &str) -> io::Result<u32> {
        Err(meta::enotty())
    }

    /// Set the node's inode flags to `flags` (`FS_IOC_SETFLAGS`; the caller
    /// has checked who may), and, with `bsd`, record that Darwin `st_flags`
    /// word beside them (`chflags`). A flag the filesystem can't hold is
    /// `EOPNOTSUPP`; the default is `ENOTTY` (see [`Self::get_flags`]).
    fn set_flags(&mut self, _rel: &str, _flags: u32, _bsd: Option<u32>) -> io::Result<()> {
        Err(meta::enotty())
    }
    /// Set the node's owner (`chown`). Either field `None` leaves that id
    /// unchanged. The default accepts without storing (single-user backends);
    /// a writable backend overrides so `stat` reflects the new owner.
    fn set_owner(&mut self, _rel: &str, _uid: Option<u32>, _gid: Option<u32>) -> io::Result<()> {
        Ok(())
    }
    /// Set the node's permission bits (`chmod`; only the low `0o7777` are used).
    /// The default accepts without storing, so `chmod` succeeds on backends that
    /// don't model per-node permission bits; a writable backend stores them (so
    /// `chmod +x` then `access(X_OK)`/exec works).
    fn set_mode(&mut self, _rel: &str, _mode: u32) -> io::Result<()> {
        Ok(())
    }
    fn symlink(&mut self, _target: &str, _linkpath: &str) -> io::Result<()> {
        Err(erofs())
    }
    fn readlink(&mut self, _rel: &str) -> io::Result<String> {
        Err(io::Error::from_raw_os_error(22)) // EINVAL: not a symlink
    }
    fn rename(&mut self, _from: &str, _to: &str) -> io::Result<()> {
        Err(erofs())
    }

    /// Create a hard link at `new_rel` to the existing file at `old_rel` (both
    /// within this backend). The default reports `EOPNOTSUPP`, which tells the
    /// kernel to fall back to copying the file's contents — correct for the
    /// path-keyed in-memory backends (tmpfs/overlay) that have no inodes to
    /// share. A host-backed backend overrides this to make a real hard link,
    /// so `st_nlink`, the shared inode, and write-through all behave.
    fn link(&mut self, _old_rel: &str, _new_rel: &str) -> io::Result<()> {
        Err(io::Error::from_raw_os_error(95)) // EOPNOTSUPP
    }

    /// Give the regular file `rel` its memory or disk for `[off, off + len)`
    /// now (`fallocate`), leaving its size alone; `ENOSPC` if there's no room
    /// for all of it. The default (`EOPNOTSUPP`) has the kernel only grow the
    /// file over the range.
    fn allocate(&mut self, _rel: &str, _off: u64, _len: u64) -> io::Result<()> {
        Err(io::Error::from_raw_os_error(95)) // EOPNOTSUPP
    }

    /// Make `[off, off + len)` of the regular file `rel` (the part within its
    /// size) a hole that holds nothing (`FALLOC_FL_PUNCH_HOLE`). The default
    /// (`EOPNOTSUPP`) has the kernel write zeros there instead.
    fn punch_hole(&mut self, _rel: &str, _off: u64, _len: u64) -> io::Result<()> {
        Err(io::Error::from_raw_os_error(95)) // EOPNOTSUPP
    }

    /// `lseek`'s `SEEK_DATA` (`hole == false`) or `SEEK_HOLE` on the regular
    /// file `rel` from `off`, which is below its size `size`: where the next
    /// data or hole starts (the end of the file is a hole), or `ENXIO` with no
    /// data after `off`. The default knows of no holes: everything up to the
    /// end is data, as Linux answers for a filesystem that doesn't track them.
    fn seek_data(&mut self, _rel: &str, off: u64, size: u64, hole: bool) -> io::Result<u64> {
        Ok(if hole { size } else { off })
    }

    /// Whether `rel`'s contents may be written: asked when it's opened for
    /// writing (or with `O_TRUNC`) and when it's mapped shared and writable,
    /// so a file whose every write would fail is refused up front, as Linux
    /// refuses it. `rel` may not exist yet (an `O_CREAT` open). The default
    /// allows it, leaving each write to answer for itself; a backend with
    /// read-only paths inside a writable tree
    /// ([`Passthrough::protect`]) refuses those.
    fn check_write(&mut self, _rel: &str) -> io::Result<()> {
        Ok(())
    }

    // ---- extended attributes ----
    //
    // The kernel validates names (namespace prefix, length) and value sizes and
    // checks that the node exists before calling these, so a backend only
    // stores and retrieves. The defaults describe a filesystem with no xattr
    // support at all — what Linux's procfs/sysfs/devpts answer: a lookup or
    // update is `EOPNOTSUPP`, while a listing is simply empty (`listxattr` on
    // such a filesystem returns 0, so `getfattr -d`/`cp -a`/`tar --xattrs`
    // walk it without complaint).

    /// The value of attribute `name` on `rel`; `ENODATA` if it is not set.
    fn getxattr(&mut self, _rel: &str, _name: &str) -> io::Result<Vec<u8>> {
        Err(io::Error::from_raw_os_error(95)) // EOPNOTSUPP
    }
    /// Set attribute `name` on `rel` (create-or-replace; the kernel enforces
    /// `XATTR_CREATE`/`XATTR_REPLACE` against [`MountFs::getxattr`] first).
    fn setxattr(&mut self, _rel: &str, _name: &str, _value: &[u8]) -> io::Result<()> {
        Err(io::Error::from_raw_os_error(95)) // EOPNOTSUPP
    }
    /// Every attribute name set on `rel`.
    fn listxattr(&mut self, _rel: &str) -> io::Result<Vec<String>> {
        Ok(Vec::new())
    }
    /// Remove attribute `name` from `rel`; `ENODATA` if it is not set.
    fn removexattr(&mut self, _rel: &str, _name: &str) -> io::Result<()> {
        Err(io::Error::from_raw_os_error(95)) // EOPNOTSUPP
    }

    /// Downcast hook for the one backend ([`ProcFs`]) whose `self/` files the
    /// kernel refreshes from live task state before each read. Every other
    /// backend keeps the default (`None`).
    fn as_procfs_mut(&mut self) -> Option<&mut ProcFs> {
        None
    }

    /// Downcast hook for [`CgroupFs`], whose task-moving writes the kernel
    /// handles itself.
    fn as_cgroupfs_mut(&mut self) -> Option<&mut CgroupFs> {
        None
    }

    /// The writable qcow2 volume serving this mount or its overlay upper.
    #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
    fn as_qcow2_mut(&mut self) -> Option<&mut FsToolMount> {
        None
    }

    /// How a snapshot records this filesystem (docs/snapshot.md); `None`, the
    /// default, when it can't yet — the snapshot is then refused, naming it.
    fn snapshot_ref(&self) -> Option<SnapRef<'_>> {
        None
    }
}

/// How a snapshot records a mounted filesystem ([`MountFs::snapshot_ref`]).
#[derive(Debug)]
#[non_exhaustive]
pub enum SnapRef<'a> {
    /// A persistent ext4 disk, possibly an overlay upper. Its writable
    /// session is split only after the snapshot's preflight succeeds.
    #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
    Qcow2 { lower: Option<FsSource> },
    /// An in-memory filesystem: its whole contents go in the snapshot.
    Tmpfs(&'a TmpFs),
    /// One made afresh on restore, holding nothing of the guest's own: its
    /// type name (`proc`, `sysfs`, `devtmpfs`, `cgroup2`).
    Synthetic(&'static str),
    /// An nsfs mount pins a particular guest namespace independently of
    /// the task whose proc entry originally named it.
    Namespace { kind: &'static str, id: u32 },
    /// A host directory, restored by path.
    Host {
        root: std::path::PathBuf,
        read_only: bool,
    },
    /// A copy-on-write overlay of an in-memory upper (in the snapshot) over
    /// a read-only host directory (by path).
    Overlay {
        lower: std::path::PathBuf,
        upper: &'a TmpFs,
    },
    /// A read-only filesystem made again on restore from what it refers to
    /// (an OCI image by digest, an image file, the AzusaOS packages, URLs),
    /// checked to be the same.
    Source(FsSource),
    /// A copy-on-write overlay of an in-memory upper (in the snapshot) over
    /// a filesystem by reference.
    OverlayOf { lower: FsSource, upper: &'a TmpFs },
    /// Guest-mounted overlay. Each layer pins a directory on a mounted
    /// filesystem. The local keys become filesystem indices on the wire.
    GuestOverlay {
        layers: &'a [(usize, String)],
        read_only: bool,
    },
    /// A `cgroup2` mount of a cgroup namespace: made afresh on restore, at
    /// cgroup `root` (the hierarchy is in the snapshot).
    Cgroup { root: u32 },
    /// A persistent overlay ([`Overlay::persistent`]): its upper a host
    /// directory (by path and identity, as a bind), over a filesystem by
    /// reference ([`FsSource::Empty`]: an empty in-memory one).
    Persistent {
        lower: FsSource,
        upper: std::path::PathBuf,
    },
    /// A `devtmpfs` given nodes beyond the fixed set when the run was set
    /// up ([`DevFs::with_char_device`], [`DevFs::with_dir`]): made afresh
    /// on restore with them. Each is its path under the mount, its inode
    /// and its device number (`None`: a directory).
    DevTmpfs {
        extra: Vec<(String, u64, Option<u64>)>,
    },
    /// A host directory with paths kept read-only inside it
    /// (`Passthrough::protect`): restored by path, as
    /// [`SnapRef::Host`], with `protected` (relative to it) protected
    /// again.
    HostProtected {
        root: std::path::PathBuf,
        read_only: bool,
        protected: Vec<String>,
    },
}

/// What a read-only filesystem a snapshot records by reference is, and how
/// to tell on restore that it is still the same ([`SnapRef::Source`]).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FsSource {
    /// Nothing: an empty filesystem (a persistent overlay's lower).
    Empty,
    /// A host directory.
    Host {
        root: std::path::PathBuf,
        read_only: bool,
    },
    /// An OCI image's root, flattened: its manifest's digest (the
    /// platform's own manifest), the reference it was pulled by (or a local
    /// image layout or archive) and the platform.
    Oci {
        reference: String,
        digest: String,
        platform: String,
    },
    /// An image file (squashfs, …) by path: its size, its modification
    /// time, a digest of its first and last 64 KiB, and the digest of its
    /// whole contents when known (an image cache's file is named by it).
    ImageFile {
        format: &'static str,
        path: std::path::PathBuf,
        size: u64,
        mtime_ns: i64,
        head: String,
        digest: Option<String>,
    },
    /// The AzusaOS packages at `/pkg/main` (see [`ApkgRef`]).
    Apkg(ApkgRef),
    /// Files of URLs (`urlfs`), each with what tells its version.
    Urls(Vec<UrlRef>),
    /// An image held in memory, which nothing outside the machine names (a
    /// squashfs made from a tar, [`FsToolMount::by_content`]): its format,
    /// its length and the SHA-256 of its bytes. A restore takes the same
    /// image from whoever holds it
    /// ([`RestoreOptions::image`](crate::kernel::RestoreOptions::image)).
    // Links to an `fstool` item; a doc build with it checks it.
    #[cfg_attr(not(feature = "fstool"), allow(rustdoc::broken_intra_doc_links))]
    Memory {
        format: &'static str,
        size: u64,
        digest: String,
    },
}

/// The AzusaOS packages a guest saw ([`FsSource::Apkg`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ApkgRef {
    /// Served by the host's own `/pkg/main` (an apkg daemon's mount): its
    /// directory. Empty: by nixvm from the package index.
    pub host_dir: std::path::PathBuf,
    /// The index's cache directory, platform, release channel, repository.
    pub cache_dir: std::path::PathBuf,
    pub platform: String,
    pub channel: String,
    pub prefix: String,
    /// The index's version stamp (empty in host mode).
    pub version: String,
    /// The top-level names the guest looked up, each with the package's
    /// full name it resolved to (empty: nothing there, or `ld.so.cache`),
    /// in the order they were first resolved.
    pub names: Vec<(String, String)>,
}

/// One file of [`FsSource::Urls`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct UrlRef {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
    /// A digest of its contents, for a file read whole (from a server that
    /// ignores ranges), whose validators may be missing.
    pub digest: Option<String>,
}

impl FsSource {
    /// Its kind's name, as a snapshot records it: `empty`, `bind`, `oci`,
    /// `image`, `apkg`, `urlfs`, `memory-image`.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Host { .. } => "bind",
            Self::Oci { .. } => "oci",
            Self::ImageFile { .. } => "image",
            Self::Apkg(_) => "apkg",
            Self::Urls(_) => "urlfs",
            Self::Memory { .. } => "memory-image",
        }
    }
}

/// The SHA-256, in hex, of `path`'s length, first 64 KiB and last 64 KiB:
/// what tells an image file from another of the same size and time without
/// reading it all ([`FsSource::ImageFile`]).
///
/// # Errors
/// Reading the file.
#[cfg(not(target_arch = "wasm32"))]
pub fn head_digest(path: &std::path::Path) -> io::Result<String> {
    use std::io::{Read as _, Seek as _};
    const PART: u64 = 64 << 10;
    let mut f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    let mut h = crate::image::Sha256::new();
    h.update(&len.to_le_bytes());
    let mut part = Vec::new();
    (&mut f).take(PART).read_to_end(&mut part)?;
    h.update(&part);
    if len > PART {
        f.seek(std::io::SeekFrom::Start(len.saturating_sub(PART).max(PART)))?;
        part.clear();
        f.take(PART).read_to_end(&mut part)?;
        h.update(&part);
    }
    Ok(crate::image::hex(&h.finalize()))
}

/// The SHA-256 of all of `path`, in hex.
///
/// # Errors
/// Reading the file.
#[cfg(not(target_arch = "wasm32"))]
pub fn file_digest(path: &std::path::Path) -> io::Result<String> {
    use std::io::Read as _;
    let mut f = std::fs::File::open(path)?;
    let mut h = crate::image::Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(crate::image::hex(&h.finalize()))
}

fn erofs() -> io::Error {
    io::Error::from_raw_os_error(30) // EROFS
}
