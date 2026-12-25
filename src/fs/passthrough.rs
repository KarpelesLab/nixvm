//! Host-directory passthrough — the mechanism for "punching holes" in the
//! sealed root.
//!
//! Mounting a `Passthrough` at a guest path (e.g. `/work`, the user's home)
//! makes that subtree map directly to a host directory, read-write, bypassing
//! the read-only squashfs root and its overlay. The mount table's
//! longest-prefix resolution means a passthrough at `/work` naturally overrides
//! the overlay `/` for everything under it.
//!
//! Host-only; not built for wasm.
//!
//! This module is the one deliberate exception to the project's "`unsafe`
//! lives only in `vcpu::hvf`" rule: safe, TOCTOU-free confinement genuinely
//! requires the dirfd-relative `*at(2)` syscalls, which `std` does not expose,
//! so the `host` submodule provides them (see the security note): raw system
//! calls on a Linux-ABI host — libc-free ones included — and hand-declared
//! libc functions elsewhere (macOS). The `unsafe` is confined to those shims.
//!
//! # Security: confined, symlink/TOCTOU-safe path resolution
//!
//! A passthrough must never become an escape hatch out of the shared host
//! directory — not even when a host symlink inside the mapped directory
//! points outside it, and not even when a concurrent actor swaps a path
//! component for such a symlink *between* a check and the actual I/O (the
//! classic TOCTOU race).
//!
//! Resolution here never joins a guest-relative path onto the host root as a
//! string and hands it to a path-based syscall. Instead every lookup walks
//! the path **one component at a time**, starting from a directory fd opened
//! on the mount root, using the `openat(2)` family with `O_NOFOLLOW` on each
//! component (`std` has no dirfd-relative open, so the handful of `openat`/
//! `unlinkat`/`mkdirat`/`symlinkat`/`renameat`/`readlinkat` calls needed are
//! declared by hand below — this crate has no direct `libc` dependency and
//! none is added here). A symlink encountered mid-walk is never handed to
//! the kernel to auto-follow; instead *we* read its target and continue the
//! walk ourselves, re-anchored: an absolute target is re-rooted at the mount
//! root (so `/work/link -> /etc/passwd` resolves under the sealed mount, not
//! the host's real `/etc`), and a `..` in a relative target can pop our own
//! directory-fd stack but never past the root frame — so no chain of
//! symlinks, however constructed, can walk the resolution above the mount
//! root. Legitimate in-tree symlinks (pointing at another in-root path) are
//! still followed and work exactly as before.
//!
//! The *final* path component is resolved the same way, and the actual
//! mutating/reading syscall (`openat`/`unlinkat`/`mkdirat`/`symlinkat`/
//! `renameat`) is always issued directly against `(parent_dirfd, name)` with
//! `O_NOFOLLOW` (or an inherently non-following `*at` call) as the *only*
//! operation that touches the node — so even if a concurrent swap manages to
//! replace that exact name with a symlink in between our resolution and that
//! call, the kernel rejects following it (`ELOOP`) rather than silently
//! redirecting the I/O. There is no check-then-open window: the check *is*
//! the open (or the open fails safely).
//!
//! `readdir` lists an already-opened (and thus already-confined) directory
//! fd directly via `fdopendir`/`readdir`/`closedir` (POSIX functions `std`
//! doesn't bind) rather than by re-opening any path — `/proc/self/fd/<n>`
//! works for this on Linux, but macOS's `/dev/fd/<n>` does not support
//! directories (verified empirically: `opendir("/dev/fd/N")` on a real
//! directory fd fails `ENOTDIR`), so the fd-native functions are used
//! uniformly on both platforms instead.

use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_int};
use std::fs;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::protect::{Op, Protected};
use super::{Attrs, DirEntry, IoctlHandler, MountFs, NodeKind, PageSource, SetTime, Time};
use crate::limits::Quota;

mod host;

/// `openat(2)`-family flag and errno values `std` doesn't expose. Declared
/// by hand (rather than depending on the `libc` crate, which is not a
/// dependency of this crate) directly from each platform's headers
/// (`<fcntl.h>` / `<sys/errno.h>`); these are stable, documented ABI
/// constants, not implementation details.
#[cfg(any(target_os = "linux", nixvm_linux))]
mod sys {
    pub const O_RDONLY: c_int = 0o0;
    pub const O_WRONLY: c_int = 0o1;
    pub const O_RDWR: c_int = 0o2;
    pub const O_CREAT: c_int = 0o100;
    pub const O_TRUNC: c_int = 0o1000;
    pub const O_NONBLOCK: c_int = 0o4000;
    /// Reads through the descriptor leave the access time alone: the file's
    /// owner's to ask for.
    pub const O_NOATIME: c_int = 0o1_000_000;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
    pub const O_DIRECTORY: c_int = 0o200_000;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
    pub const O_NOFOLLOW: c_int = 0o400_000;
    /// arm and arm64 number these two their own way
    /// (`arch/arm64/include/uapi/asm/fcntl.h`).
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    pub const O_DIRECTORY: c_int = 0o40_000;
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    pub const O_NOFOLLOW: c_int = 0o100_000;
    pub const O_CLOEXEC: c_int = 0o2_000_000;
    /// Linux-only: an fd that identifies a location in the filesystem tree
    /// without opening the underlying file for I/O — usable with `fstat`
    /// even when the target is a symlink and `O_NOFOLLOW` is set, which is
    /// exactly what's needed to `lstat` a symlink via an fd instead of a
    /// racy path.
    pub const O_PATH: c_int = 0o10_000_000;
    pub const AT_REMOVEDIR: c_int = 0x200;
    pub const AT_SYMLINK_NOFOLLOW: c_int = 0x100;
    pub const ELOOP: i32 = 40;
    /// How a walk opens the directories it passes through: `O_PATH`, a
    /// lookup only — nothing is opened for reading (on a FUSE mount, no
    /// round trip to open the directory and none to release it), and only
    /// search permission is needed, as when the kernel walks a path itself.
    pub const DIR_WALK: c_int = O_PATH | O_DIRECTORY | O_NOFOLLOW;

    use std::ffi::c_int;
}

#[cfg(target_os = "macos")]
mod sys {
    pub const O_RDONLY: c_int = 0x0000;
    pub const O_WRONLY: c_int = 0x0001;
    pub const O_RDWR: c_int = 0x0002;
    pub const O_CREAT: c_int = 0x0200;
    pub const O_TRUNC: c_int = 0x0400;
    pub const O_NONBLOCK: c_int = 0x0004;
    pub const O_DIRECTORY: c_int = 0x0010_0000;
    pub const O_NOFOLLOW: c_int = 0x0000_0100;
    pub const O_CLOEXEC: c_int = 0x0100_0000;
    /// macOS-only: open the symlink itself rather than its target (there is
    /// no `O_PATH` on macOS, so this is the equivalent for getting an fd we
    /// can `fstat` to `lstat` a symlink).
    pub const O_SYMLINK: c_int = 0x0020_0000;
    pub const AT_REMOVEDIR: c_int = 0x0080;
    pub const AT_SYMLINK_NOFOLLOW: c_int = 0x0020;
    pub const ELOOP: i32 = 62;
    /// How a walk opens the directories it passes through (no `O_PATH` here).
    pub const DIR_WALK: c_int = O_RDONLY | O_DIRECTORY | O_NOFOLLOW;

    use std::ffi::c_int;
}

#[cfg(not(any(target_os = "linux", nixvm_linux, target_os = "macos")))]
compile_error!("passthrough: openat(2) flag/errno constants are only defined for linux and macos");

/// Bound on symlink hops resolved per lookup (matches Linux's own
/// `MAXSYMLINKS`), so a symlink cycle fails with `ELOOP` instead of looping
/// forever.
const MAX_SYMLINKS: u32 = 40;

/// Bound on total path components processed per lookup (original path plus
/// every symlink target spliced in), so a maliciously long chain of short
/// symlink targets can't force unbounded work.
const MAX_COMPONENTS: u32 = 4096;

fn cstr(component: &str) -> io::Result<CString> {
    CString::new(component).map_err(|_| io::Error::from_raw_os_error(22)) // EINVAL
}

/// Canonical (Linux) `ELOOP`, used only when *constructing* a fresh
/// guest-facing "too many symlinks" error. Never used for *comparing*
/// against a host-native errno just returned by `openat`/`readlinkat` —
/// those comparisons must use the platform's own `sys::ELOOP`, since that's
/// the value the host syscall actually reports.
const LINUX_ELOOP: i32 = 40;

/// `ENOTDIR`, numbered the same on every supported host.
const ENOTDIR: i32 = 20;

fn eloop() -> io::Error {
    io::Error::from_raw_os_error(LINUX_ELOOP)
}

/// Map a *host*-native `errno` (as produced by the raw `openat`/`unlinkat`/
/// `mkdirat`/`symlinkat`/`renameat`/`readlinkat` calls below, or by the
/// plain `open` of the mount root) to the canonical Linux errno the rest of
/// the kernel expects: guest syscalls hand `io::Error::raw_os_error()`
/// straight through to the guest as a Linux errno (see
/// `crate::kernel::io_errno`), so on a Linux host this is the identity map —
/// but on macOS/BSD a handful of codes that mean the same thing are numbered
/// differently (`ENOTEMPTY`, `ELOOP`, `ENAMETOOLONG`, the `EAGAIN`/`EDEADLK`
/// pair, ...), and must be translated so a passthrough mount behaves
/// identically for the guest regardless of which host OS backs it.
///
/// Only ever applied at a point where the raw errno is about to become a
/// *terminal*, guest-visible result — never at a point where a caller still
/// needs to compare the untranslated value against the host's own
/// `sys::ELOOP` to detect "this path component is a symlink" mid-walk.
#[cfg(target_os = "macos")]
fn normalize_errno(err: io::Error) -> io::Error {
    let Some(raw) = err.raw_os_error() else {
        return err;
    };
    let linux = match raw {
        35 => 11,          // EAGAIN/EWOULDBLOCK
        11 => 35,          // EDEADLK
        63 => 36,          // ENAMETOOLONG
        77 => 37,          // ENOLCK
        78 => 38,          // ENOSYS
        66 => 39,          // ENOTEMPTY
        62 => LINUX_ELOOP, // ELOOP
        91 => 42,          // ENOMSG
        90 => 43,          // EIDRM
        92 => 84,          // EILSEQ
        94 => 74,          // EBADMSG
        84 => 75,          // EOVERFLOW
        70 => 116,         // ESTALE
        69 => 122,         // EDQUOT
        89 => 125,         // ECANCELED
        105 => 130,        // EOWNERDEAD
        104 => 131,        // ENOTRECOVERABLE
        45 | 102 => 95,    // ENOTSUP / EOPNOTSUPP (Linux aliases both to 95)
        other => other,
    };
    io::Error::from_raw_os_error(linux)
}

#[cfg(not(target_os = "macos"))]
fn normalize_errno(err: io::Error) -> io::Error {
    err
}

/// `utimensat(parent, name, [atime, mtime], AT_SYMLINK_NOFOLLOW)` — set both
/// timestamps on the node named by `(dirfd, name)` without following a final
/// symlink (the confined walk has already done any following the guest asked
/// for).
fn raw_utimensat(dirfd: RawFd, name: &CStr, atime: SetTime, mtime: SetTime) -> io::Result<()> {
    host::set_times_nofollow(dirfd, name, atime, mtime).map_err(normalize_errno)
}

/// Give a file or directory just created exactly the permission bits `mode`,
/// of which the host's umask may have taken some.
///
/// Nothing is changed when it has them already, which is the usual case (the
/// guest's own umask was applied before the mode came here): a change of
/// mode moves the host's status-change time, by a clock tick now and then,
/// past the modification time the creation gave, and the three times of a
/// new file are one on Linux (`tests/guest/filetimes.c`). Where the umask
/// did take bits the change is made, and the times may differ by that tick.
fn settle_mode(file: &fs::File, mode: u32) -> io::Result<()> {
    if file.metadata()?.permissions().mode() & 0o7777 == mode {
        return Ok(());
    }
    file.set_permissions(fs::Permissions::from_mode(mode))
}

/// Set the permission bits of `name` in `dirfd` itself. The confined
/// resolution already followed any symlink the guest wanted followed, so the
/// final component should be a concrete node; but the guest may have swapped
/// a symlink in since (an `fchmod` on a directory it removed and replaced
/// with a link to a host path, say), and one is never followed: `EOPNOTSUPP`,
/// as Linux answers a `chmod` of a symlink itself.
fn raw_fchmodat(dirfd: RawFd, name: &CStr, mode: u32) -> io::Result<()> {
    host::chmod_nofollow(dirfd, name, mode & 0o7777).map_err(normalize_errno)
}

fn raw_fchownat(dirfd: RawFd, name: &CStr, uid: Option<u32>, gid: Option<u32>) -> io::Result<()> {
    // A `-1` (u32::MAX) owner/group means "leave unchanged", matching chown(2).
    let owner = uid.unwrap_or(u32::MAX);
    let group = gid.unwrap_or(u32::MAX);
    host::fchownat(dirfd, name, owner, group, sys::AT_SYMLINK_NOFOLLOW).map_err(normalize_errno)
}

fn raw_mknodat(dirfd: RawFd, name: &CStr, mode: u32) -> io::Result<()> {
    host::mknodat(dirfd, name, mode).map_err(normalize_errno)
}

fn raw_openat(dirfd: RawFd, name: &CStr, flags: c_int, mode: u32) -> io::Result<OwnedFd> {
    host::openat(dirfd, name, flags | sys::O_CLOEXEC, mode)
}

/// `Ok(Some(target))` if `name` is a symlink, `Ok(None)` if it exists but
/// isn't one (`EINVAL`), `Err` for any other failure (including not found).
fn raw_readlinkat(dirfd: RawFd, name: &CStr) -> io::Result<Option<String>> {
    let mut buf = [0u8; 4096];
    match host::readlinkat(dirfd, name, &mut buf) {
        Ok(n) => Ok(Some(String::from_utf8_lossy(&buf[..n]).into_owned())),
        // EINVAL: exists, but isn't a symlink
        Err(err) if err.raw_os_error() == Some(22) => Ok(None),
        Err(err) => Err(normalize_errno(err)),
    }
}

fn raw_unlinkat(dirfd: RawFd, name: &CStr, flags: c_int) -> io::Result<()> {
    host::unlinkat(dirfd, name, flags).map_err(normalize_errno)
}

fn raw_mkdirat(dirfd: RawFd, name: &CStr, mode: u32) -> io::Result<()> {
    host::mkdirat(dirfd, name, mode).map_err(normalize_errno)
}

fn raw_symlinkat(target: &CStr, dirfd: RawFd, name: &CStr) -> io::Result<()> {
    host::symlinkat(target, dirfd, name).map_err(normalize_errno)
}

fn raw_renameat(from_dirfd: RawFd, from: &CStr, to_dirfd: RawFd, to: &CStr) -> io::Result<()> {
    host::renameat(from_dirfd, from, to_dirfd, to).map_err(normalize_errno)
}

/// Hard-link `to` (under `to_dirfd`) to the existing `from` (under `from_dirfd`).
/// `flags = 0`: the final component of `from` is not followed, so linking a
/// symlink links the link itself — matching `link(2)`.
fn raw_linkat(from_dirfd: RawFd, from: &CStr, to_dirfd: RawFd, to: &CStr) -> io::Result<()> {
    host::linkat(from_dirfd, from, to_dirfd, to).map_err(normalize_errno)
}

/// Open an fd on a symlink *itself* (not its target) — the fd-based
/// equivalent of `lstat`, needed because `stat()` must describe the symlink
/// even though the confined walk otherwise only ever opens non-symlinks.
#[cfg(not(target_os = "macos"))]
fn open_symlink_itself(parent: RawFd, name: &CStr) -> io::Result<OwnedFd> {
    raw_openat(parent, name, sys::O_PATH | sys::O_NOFOLLOW, 0)
}

#[cfg(target_os = "macos")]
fn open_symlink_itself(parent: RawFd, name: &CStr) -> io::Result<OwnedFd> {
    raw_openat(parent, name, sys::O_SYMLINK, 0)
}

/// List a directory we already hold open (and have therefore already
/// confined/verified via [`Passthrough::resolve`]) by its fd — never by
/// re-opening any path, which would reintroduce a symlink-swap TOCTOU
/// window. Consumes `fd`.
fn list_dir_fd(fd: OwnedFd) -> io::Result<Vec<DirEntry>> {
    // `dir` keeps the descriptor open for the whole function, so it's still
    // valid for the per-entry `openat`/`fstat` lookups below. Confinement/
    // TOCTOU-safety doesn't depend on the listing: each name is only ever
    // looked up again relative to this same fd.
    let (dir, raw_names) = host::read_dir(fd)?;
    let raw = dir.as_raw_fd();
    let names: Vec<String> = raw_names
        .iter()
        .map(|n| String::from_utf8_lossy(n).into_owned())
        .filter(|n| n != "." && n != "..")
        .collect();

    // Per-entry metadata via our own confined `lstat` ([`lstat_at`]: an
    // fd on the entry itself, opened against this one) — never a further
    // path-based syscall.
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let cname = cstr(&name)?;
        let (kind, inode) = match lstat_at(raw, &cname) {
            Ok(m) => (kind_of(&m), m.ino()),
            // Not readable, on macOS (whose `lstat_at` opens for reading).
            Err(_) => match host::node_at(raw, &cname) {
                Ok(n) => (kind_of_mode(n.mode), n.ino),
                Err(_) => (NodeKind::File, 0),
            },
        };
        out.push(DirEntry { name, kind, inode });
    }

    drop(dir); // closes `raw`.
    Ok(out)
}

#[derive(Debug)]
pub struct Passthrough {
    root: PathBuf,
    read_only: bool,
    /// What growth on the host's disk is charged to.
    disk: Arc<Quota>,
    /// Bytes charged since the host's free space was last checked; `None` before
    /// the first check.
    since_host_check: Option<u64>,
    /// The VM's disk this is (see [`super::blockdev`]), once mounted.
    dev: Option<u64>,
    /// Paths kept read-only inside the tree (see [`Self::protect`]).
    protected: Protected,
    /// What each file's data is charged, by (device, inode): a release never
    /// gives back more than its file was charged, however the host reports
    /// its holes (APFS can report a file's late-allocated data as more than
    /// was written), and a file that was there before the VM gives nothing.
    charged: std::collections::HashMap<(u64, u64), u64>,
    /// Which regular files never change, by their path as walked (see
    /// [`Self::unchanging`]); `None`: none is said to.
    unchanging: Option<UnchangingFiles>,
    /// What was found of the unchanging files, by the path asked for.
    memo: Memo,
    /// What walks found at unchanging paths, by the path walked.
    walks: std::sync::Mutex<Walks>,
    /// The mount root could only be opened `O_PATH` (see [`Self::root_fd`]).
    #[cfg(any(target_os = "linux", nixvm_linux))]
    root_path_only: std::sync::atomic::AtomicBool,
    /// Files the host lets no one open for reading or writing (see
    /// [`Writers`]), open.
    writers: Writers,
    /// What answers the filesystem's own ioctls (see [`Self::ioctls`]).
    ioctls: Option<HostIoctls>,
    /// It is the host's own `/pkg/main`, which a snapshot records as the
    /// AzusaOS packages it saw (see [`Self::snapshot_as_apkg`]).
    apkg: Option<Box<super::ApkgRef>>,
}

/// Regular files whose mode doesn't let their owner both read and write
/// them, held open for both.
///
/// Linux checks permissions at `open`: a descriptor opened for writing (or
/// reading) stays so whatever the file's mode, so a file created `0444` (as
/// Go creates its module cache) or `0000` (as `sed -i` creates its temporary
/// file under `umask 0700`) is written, and read back, through the
/// descriptor that created it, and still after a `chmod 0000`. A passthrough
/// opens the host file again for each read and write, and the host, as the
/// unprivileged user nixvm runs as, refuses to open it so. So the descriptor
/// `create` got (`O_RDWR`) is kept here, and one obtained later by lending
/// the owner the read and write bits for the `open` (see
/// [`Passthrough::open_lent`]) too, for the reads and writes that follow.
///
/// By the path asked for, with the file's device and inode: an entry is used
/// only while that path still names that file. At most [`WRITERS`] are kept.
#[derive(Debug, Default)]
struct Writers(VecDeque<(String, u64, u64, fs::File)>);

/// The most files [`Writers`] keeps open, per mapping.
const WRITERS: usize = 16;

impl Writers {
    /// Keep `file`, open for reading and writing, for `rel`.
    fn keep(&mut self, rel: &str, file: &fs::File) {
        let Ok(n) = host::node_of(file.as_raw_fd()) else {
            return;
        };
        let Ok(file) = file.try_clone() else { return };
        self.forget(rel);
        if self.0.len() >= WRITERS {
            self.0.pop_front();
        }
        self.0.push_back((rel.to_string(), n.dev, n.ino, file));
    }

    fn forget(&mut self, rel: &str) {
        self.0.retain(|(r, ..)| r != rel);
    }

    /// The file kept for `rel`, if `rel` (`name` in `parent`) still names it.
    fn get(&mut self, rel: &str, parent: RawFd, name: &CStr) -> Option<fs::File> {
        let i = self.0.iter().position(|(r, ..)| r == rel)?;
        let (_, dev, ino, file) = &self.0[i];
        match host::node_at(parent, name) {
            Ok(n) if n.dev == *dev && n.ino == *ino => file.try_clone().ok(),
            _ => {
                self.0.remove(i);
                None
            }
        }
    }
}

/// What answers the guest's ioctls on a mapping's files ([`Passthrough::ioctls`]),
/// given the host node the guest's descriptor names, open read-only (`None`
/// if it couldn't be opened), and the mapped directory.
pub type HostIoctls = fn(Option<fs::File>, &Path) -> Arc<dyn IoctlHandler>;

/// Which nodes of a read-only mapping never change ([`Passthrough::unchanging`]):
/// given a node's path, one name per component, and its kind (`None`: there
/// is nothing there).
pub type Unchanging = fn(&[String], Option<NodeKind>) -> bool;

#[derive(Debug, Clone, Copy)]
enum UnchangingFiles {
    Custom(Unchanging),
    /// An optimization built into the sandbox's read-only root. A Linux
    /// guest can restore on a build without this cache.
    #[cfg(feature = "darwin")]
    DarwinCache,
}

/// The `stat`s and open files of an unchanging mapping's files
/// ([`Passthrough::unchanging`]), kept: every operation of a passthrough
/// walks its path from the mount root, a system call per component (more
/// on a FUSE mount: a directory's open is a round trip to its daemon), and
/// a program's loader and mappings ask after the same few files many times.
/// A name that led to an unchanging node keeps leading to it for as long as
/// the mapping is mounted (as the package index a run opens does), and one
/// that led nowhere, at a path the [`Unchanging`] function accepts as asked
/// for nothing there, keeps leading nowhere (a loader probes many
/// directories for each library).
#[derive(Debug, Default)]
struct Memo {
    /// `None`: not there.
    stat: std::collections::HashMap<String, Option<Attrs>>,
    links: std::collections::HashMap<String, String>,
    files: std::collections::HashMap<String, Arc<HostFile>>,
}

/// The most `stat`s and open files [`Memo`] keeps (then it starts over).
const MEMO_STATS: usize = 1 << 16;
const MEMO_FILES: usize = 256;

/// What walks of an unchanging mapping ([`Passthrough::unchanging`]) found,
/// by the path walked (symlinks followed, names joined by `/`): the
/// directories, open, so a walk goes on from the deepest one it already
/// knows instead of from the mount root, a system call (on a FUSE mount, a
/// round trip to its daemon) per component; and where a symlink led and
/// what wasn't there, so a walk through them needs no system call either.
///
/// Only what the [`Unchanging`] function accepts, at a path all of whose
/// directories it accepts too, is kept: their contents never change, so
/// an open directory is as good as a fresh walk to it, and the walk below
/// it still opens each component `O_NOFOLLOW`. Nothing of a writable
/// mapping, or of a read-only one not declared unchanging, is: a directory
/// there can be renamed away, and one kept open would go on serving it.
#[derive(Debug, Default)]
struct Walks {
    /// The mount root, if the function accepts it ([`Passthrough::root_fd`]).
    root: Option<Arc<OwnedFd>>,
    /// Open directories and when each was last used, the least recently
    /// used closed first past [`WALK_DIRS`].
    dirs: std::collections::HashMap<String, (Arc<OwnedFd>, u64)>,
    clock: u64,
    /// Symlinks' targets (`Some`) and names that aren't there (`None`).
    names: std::collections::HashMap<String, Option<String>>,
}

/// The most directories [`Walks`] keeps open, per mapping: the host process
/// may run several VMs, each with a few mappings, under one fd limit (1024 by
/// default), and also keeps up to [`MEMO_FILES`] files open.
const WALK_DIRS: usize = 128;

impl Walks {
    fn dir(&mut self, key: &str) -> Option<Arc<OwnedFd>> {
        self.clock += 1;
        let (fd, used) = self.dirs.get_mut(key)?;
        *used = self.clock;
        Some(Arc::clone(fd))
    }

    fn keep_dir(&mut self, key: String, fd: &Arc<OwnedFd>) {
        if self.dirs.len() >= WALK_DIRS
            && let Some(oldest) = self
                .dirs
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(k, _)| k.clone())
        {
            self.dirs.remove(&oldest);
        }
        self.clock += 1;
        self.dirs.insert(key, (Arc::clone(fd), self.clock));
    }

    fn keep_name(&mut self, key: String, target: Option<String>) {
        if self.names.len() >= MEMO_STATS {
            self.names.clear();
        }
        self.names.insert(key, target);
    }
}

/// `names` and `name` as a [`Walks`] key.
fn walk_key(names: &[String], name: &str) -> String {
    let mut key = names.join("/");
    if !names.is_empty() {
        key.push('/');
    }
    key.push_str(name);
    key
}

/// `names` with `name` after.
fn with_name(names: &[String], name: &str) -> Vec<String> {
    let mut path = names.to_vec();
    path.push(name.to_string());
    path
}

/// Where a walk ([`Passthrough::walk`]) ended.
struct Walked {
    /// The directory the final name is in.
    parent: Arc<OwnedFd>,
    name: String,
    /// The path to `parent` as walked.
    path: Vec<String>,
    /// The final node, if the walk opened it to see it isn't a symlink
    /// (`O_RDONLY | O_NOFOLLOW | O_NONBLOCK`).
    opened: Option<OwnedFd>,
}

/// What a new directory entry is charged, since it takes host disk too.
const ENTRY_COST: u64 = 4096;
/// How much may be written between checks of the host's free space.
const HOST_CHECK_INTERVAL: u64 = 64 << 20;

impl Passthrough {
    /// Map host directory `root` at the mount point, read-write.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            read_only: false,
            disk: Quota::unlimited(),
            since_host_check: None,
            charged: std::collections::HashMap::new(),
            dev: None,
            protected: Protected::default(),
            unchanging: None,
            memo: Memo::default(),
            walks: std::sync::Mutex::default(),
            #[cfg(any(target_os = "linux", nixvm_linux))]
            root_path_only: std::sync::atomic::AtomicBool::new(false),
            writers: Writers::default(),
            ioctls: None,
            apkg: None,
        }
    }

    /// Have a snapshot record this mapping (the host's own `/pkg/main`, an
    /// apkg daemon's mount) as the AzusaOS packages it holds: `pkgs` says
    /// which (the index a restore without the host's mount uses), and the
    /// snapshot adds the names the guest looked up and the package each led
    /// to.
    #[must_use]
    pub fn snapshot_as_apkg(mut self, pkgs: super::ApkgRef) -> Self {
        self.apkg = Some(Box::new(pkgs));
        self
    }

    /// The top-level names the guest looked up in a mapping recorded as the
    /// AzusaOS packages ([`Self::snapshot_as_apkg`]), each with the full
    /// name it led to: a link's target (as it was found), a package's own
    /// name, or nothing (`ld.so.cache`, a name not there).
    fn apkg_names(&self) -> Vec<(String, String)> {
        let top = |k: &str| k.split('/').next().unwrap_or_default().to_string();
        let mut names: std::collections::BTreeMap<String, Option<String>> =
            std::collections::BTreeMap::new();
        for k in self.memo.stat.keys().chain(self.memo.files.keys()) {
            names.entry(top(k)).or_default();
        }
        for (k, t) in &self.memo.links {
            if k.contains('/') {
                names.entry(top(k)).or_default();
            } else {
                names.insert(k.clone(), Some(t.clone()));
            }
        }
        {
            let walks = self.walks();
            for k in walks.dirs.keys() {
                names.entry(top(k)).or_default();
            }
            for (k, t) in &walks.names {
                match t {
                    Some(t) if !k.contains('/') => {
                        names.insert(k.clone(), Some(t.clone()));
                    }
                    _ => {
                        names.entry(top(k)).or_default();
                    }
                }
            }
        }
        names
            .into_iter()
            .filter(|(n, _)| !n.is_empty())
            .map(|(n, t)| {
                let full = t.unwrap_or_else(|| {
                    let p = self.root.join(&n);
                    match std::fs::symlink_metadata(&p) {
                        Ok(m) if m.file_type().is_symlink() => std::fs::read_link(&p)
                            .map(|t| t.to_string_lossy().into_owned())
                            .unwrap_or_default(),
                        Ok(m) if m.is_dir() => n.clone(),
                        _ => String::new(),
                    }
                });
                (n, full)
            })
            .collect()
    }

    /// Map host directory `root` read-only.
    #[must_use]
    pub fn read_only(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            read_only: true,
            disk: Quota::unlimited(),
            since_host_check: None,
            charged: std::collections::HashMap::new(),
            dev: None,
            protected: Protected::default(),
            unchanging: None,
            memo: Memo::default(),
            walks: std::sync::Mutex::default(),
            #[cfg(any(target_os = "linux", nixvm_linux))]
            root_path_only: std::sync::atomic::AtomicBool::new(false),
            writers: Writers::default(),
            ioctls: None,
            apkg: None,
        }
    }

    /// Declare which nodes of this read-only mapping never change while
    /// it's mounted: those `unchanging` accepts, given their path as it was
    /// walked — symlinks followed, one name per component from the mapped
    /// directory — and kind. An unchanging regular file's contents are then a
    /// [`PageSource`] ([`MountFs::page_source`]), so the page cache keeps its
    /// pages across unmaps, as it does a package's, for the next process to
    /// map or exec it; and what a name led to — an unchanging node, or
    /// nothing at a path `unchanging` accepts (as asked) for nothing — is
    /// remembered rather than walked again from the mapped directory, which
    /// costs a system call per component.
    ///
    /// The caller vouches for it (a host directory whose files are
    /// immutable, like the apkg daemon's `/pkg/main`): a node that did change
    /// would show the guest its old self. Ignored for a writable mapping.
    ///
    /// ```no_run
    /// # use nixvm::fs::{NodeKind, Passthrough};
    /// // Everything inside a top-level directory, and those directories.
    /// let pkgs = Passthrough::read_only("/pkg/main")
    ///     .unchanging(|path, kind| path.len() >= 2 || kind == Some(NodeKind::Dir));
    /// ```
    #[must_use]
    pub fn unchanging(mut self, unchanging: Unchanging) -> Self {
        self.unchanging = Some(UnchangingFiles::Custom(unchanging));
        self
    }

    #[cfg(feature = "darwin")]
    pub(crate) fn with_darwin_cache(mut self) -> Self {
        self.unchanging = Some(UnchangingFiles::DarwinCache);
        self
    }

    /// Answer the guest's ioctls on this mapping's files and directories
    /// with `ioctls` ([`MountFs::ioctl_handler`]): it is given the host node,
    /// open read-only (walked as any other access is, confined to the
    /// mapping), and decides what of the request, if anything, reaches the
    /// host — the apkg daemon's queries on its `/pkg/main`, say. Without
    /// this, no ioctl on a mapped file reaches the host.
    #[must_use]
    pub fn ioctls(mut self, ioctls: HostIoctls) -> Self {
        self.ioctls = Some(ioctls);
        self
    }

    /// Keep `paths` (relative to the mapped directory: directories, which
    /// protects everything under them, or single files) read-only for the
    /// guest, as the host nodes they are rather than by the names they're
    /// reached through: renaming a parent doesn't move them out of reach, a
    /// symlink into one doesn't get past it, and one that doesn't exist yet
    /// can't be made. Writes, creation, removal, renames, links and metadata
    /// changes under a protected path fail `EROFS`; renaming or removing a
    /// directory leading to one, or putting anything but a directory at its
    /// name, fails `EPERM`, as does hard-linking a protected file. Names
    /// compare case-insensitively. See [`super::protect`] for the details.
    ///
    /// ```no_run
    /// # use nixvm::fs::Passthrough;
    /// let project = Passthrough::new("/home/me/project").protect([".git/hooks", "atelier.toml"]);
    /// ```
    #[must_use]
    pub fn protect<I, S>(mut self, paths: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for p in paths {
            self.protected.add(p.as_ref());
        }
        self
    }

    /// Refuse `op` on `rel` if it touches a protected path (see
    /// [`Self::protect`]). `rel` is resolved exactly as the operation itself
    /// resolves it (`follow_final`, `allow_missing_final` as for
    /// [`Self::resolve`]), symlinks and all, and the check is made on where
    /// that lands. The backend is behind the mount table's lock for the whole
    /// call, so nothing in the guest can change the tree between this walk
    /// and the operation's own.
    fn guard(
        &self,
        op: Op,
        rel: &str,
        follow_final: bool,
        allow_missing_final: bool,
    ) -> io::Result<()> {
        if self.protected.is_empty() {
            return Ok(());
        }
        if Self::split_rel(rel)?.is_empty() {
            // The mount root: an ancestor of everything, never itself made,
            // removed or renamed (resolution refuses it).
            let none: [&str; 0] = [];
            return self.protected.check(op, &none);
        }
        let (_, name, mut path) = self.resolve_traced(rel, follow_final, allow_missing_final)?;
        path.push(name);
        self.protected.check(op, &path)
    }

    /// Charge `bytes` of new disk use, or fail with `ENOSPC` if that's over the
    /// VM's quota or the host is running out. The host always keeps some room,
    /// whatever the quota says: a guest must not be able to fill its disk.
    fn charge_disk(&mut self, bytes: u64) -> io::Result<()> {
        if !self.disk.try_charge(bytes) {
            return Err(enospc());
        }
        let since = self
            .since_host_check
            .map_or(HOST_CHECK_INTERVAL, |s| s + bytes);
        if since < HOST_CHECK_INTERVAL {
            self.since_host_check = Some(since);
            return Ok(());
        }
        self.since_host_check = Some(0);
        if host_is_low_on_space(&self.root) {
            self.disk.release(bytes);
            // Check again next time rather than after another interval.
            self.since_host_check = None;
            return Err(enospc());
        }
        Ok(())
    }

    /// Record `bytes` more charged to the file `m` describes.
    fn note_charge(&mut self, m: &fs::Metadata, bytes: u64) {
        if bytes > 0 {
            *self.charged.entry((m.dev(), m.ino())).or_default() += bytes;
        }
    }

    /// Give back up to `bytes` of what the file `m` describes was charged.
    fn refund(&mut self, m: &fs::Metadata, bytes: u64) {
        let key = (m.dev(), m.ino());
        if let Some(held) = self.charged.get_mut(&key) {
            let back = bytes.min(*held);
            *held -= back;
            self.disk.release(back);
            if *held == 0 {
                self.charged.remove(&key);
            }
        }
    }

    /// Hold the charge for a new directory entry while `make` creates it.
    fn with_entry_charge(
        &mut self,
        make: impl FnOnce(&mut Self) -> io::Result<()>,
    ) -> io::Result<()> {
        self.charge_disk(ENTRY_COST)?;
        let made = make(self);
        if made.is_err() {
            self.disk.release(ENTRY_COST);
        }
        made
    }

    fn create_entry(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        let (parent, name) = self.resolve(rel, true, true)?;
        let cname = cstr(&name)?;
        let create = |access| {
            raw_openat(
                parent.as_raw_fd(),
                &cname,
                access | sys::O_CREAT | sys::O_TRUNC | sys::O_NOFOLLOW | sys::O_NONBLOCK,
                mode & 0o777,
            )
            .map_err(normalize_errno)
        };
        // Read and write, so the descriptor kept below serves both; a file
        // that already exists and isn't readable is opened for writing only.
        let (fd, both) = match create(sys::O_RDWR) {
            Err(e) if e.raw_os_error() == Some(13) => (create(sys::O_WRONLY)?, false), // EACCES
            fd => (fd?, true),
        };
        // openat's mode is subject to the host's umask: give the file the
        // exact bits asked for where the umask took some.
        let file = fs::File::from(fd);
        settle_mode(&file, mode & 0o777)?;
        // The guest's descriptor reads and writes whatever the mode; the host
        // won't open the file so again if its owner can't.
        if both && mode & 0o600 != 0o600 {
            self.writers.keep(rel, &file);
        }
        Ok(())
    }

    /// Open `name` in `parent` (the guest's `rel`) for writing, for a write
    /// through a descriptor the guest already opened for writing, or a
    /// `truncate` the VFS already allowed.
    ///
    /// The guest's permissions were checked at its `open`, as Linux checks
    /// them; the host checks its own again here, and refuses a file that
    /// isn't owner-writable to the unprivileged user nixvm runs as: that one
    /// is opened by [`Self::open_lent`].
    fn open_for_write(&mut self, rel: &str, parent: RawFd, name: &CStr) -> io::Result<fs::File> {
        if let Some(file) = self.writers.get(rel, parent, name) {
            return Ok(file);
        }
        match raw_openat(
            parent,
            name,
            sys::O_WRONLY | sys::O_NOFOLLOW | sys::O_NONBLOCK,
            0,
        ) {
            Ok(fd) => Ok(fs::File::from(fd)),
            Err(e) if e.raw_os_error() == Some(13) => self.open_lent(rel, parent, name, e), // EACCES
            Err(e) => Err(normalize_errno(e)),
        }
    }

    /// Open `name` in `parent` (the guest's `rel`) for reading and writing,
    /// after the host refused (`denied`, `EACCES`) a plain `open` of it, for
    /// a read or write through a descriptor the guest already opened so.
    ///
    /// A regular file whose mode doesn't let its owner read or write it, if
    /// the user nixvm runs as owns it (so the guest could `chmod` it anyway),
    /// is opened with the owner's read and write bits lent for the `open` and
    /// its mode put back right after: the descriptor stays readable and
    /// writable, and is kept ([`Writers`]) for what follows. The guest never
    /// sees the mode change; anything else gets `denied`. A read-only
    /// mapping changes nothing on the host, a lent mode neither: `denied`.
    fn open_lent(
        &mut self,
        rel: &str,
        parent: RawFd,
        name: &CStr,
        denied: io::Error,
    ) -> io::Result<fs::File> {
        let denied = normalize_errno(denied);
        if self.read_only {
            return Err(denied);
        }
        if let Some(file) = self.writers.get(rel, parent, name) {
            return Ok(file);
        }
        let Ok(n) = host::node_at(parent, name) else {
            return Err(denied);
        };
        let mode = n.mode & 0o7777;
        if !n.is_file() || mode & 0o600 == 0o600 {
            return Err(denied);
        }
        // EPERM: someone else's file; the host's answer stands.
        if raw_fchmodat(parent, name, mode | 0o600).is_err() {
            return Err(denied);
        }
        let opened = raw_openat(
            parent,
            name,
            sys::O_RDWR | sys::O_NOFOLLOW | sys::O_NONBLOCK,
            0,
        );
        let restored = raw_fchmodat(parent, name, mode);
        let file = fs::File::from(opened.map_err(normalize_errno)?);
        restored?;
        self.writers.keep(rel, &file);
        Ok(file)
    }

    /// `rel` open for reading, for a read through a descriptor the guest
    /// already opened for reading: as [`Self::open_read`], or, a file the
    /// host won't let its owner read, as [`Self::open_lent`] opens it.
    fn open_for_read(&mut self, rel: &str) -> io::Result<fs::File> {
        match self.open_read(rel) {
            Ok((fd, _)) => Ok(fs::File::from(fd)),
            Err(e) if e.raw_os_error() == Some(13) => {
                let (parent, name) = self.resolve(rel, true, false)?;
                self.open_lent(rel, parent.as_raw_fd(), &cstr(&name)?, e)
            }
            Err(e) => Err(e),
        }
    }

    /// `rel` open for its flags to be read or set: a regular file or a
    /// directory, the only nodes that have any (on anything else the same
    /// request number is its driver's, and `ENOTTY` here).
    #[cfg(any(target_os = "linux", nixvm_linux))]
    fn open_flagged(&self, rel: &str) -> io::Result<fs::File> {
        let file = if Self::split_rel(rel)?.is_empty() {
            fs::File::from(self.root_fd()?)
        } else {
            fs::File::from(self.open_read(rel)?.0)
        };
        let kind = file.metadata()?.file_type();
        if kind.is_file() || kind.is_dir() {
            Ok(file)
        } else {
            Err(super::meta::enotty())
        }
    }

    fn mkdir_entry(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.deny_if_ro()?;
        let (parent, name) = self.resolve(rel, false, false)?;
        let cname = cstr(&name)?;
        raw_mkdirat(parent.as_raw_fd(), &cname, mode & 0o777)?;
        let fd = raw_openat(
            parent.as_raw_fd(),
            &cname,
            sys::O_DIRECTORY | sys::O_RDONLY | sys::O_NOFOLLOW,
            0,
        )
        .map_err(normalize_errno)?;
        settle_mode(&fs::File::from(fd), mode & 0o777)
    }

    fn mknod_entry(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.deny_if_ro()?;
        let (parent, name) = self.resolve(rel, false, false)?;
        let cname = cstr(&name)?;
        raw_mknodat(parent.as_raw_fd(), &cname, mode)?;
        // Match the exact requested permission bits (mknod's mode is subject to
        // the umask), mirroring `create`/`mkdir`.
        let _ = raw_fchmodat(parent.as_raw_fd(), &cname, mode & 0o7777);
        Ok(())
    }

    fn symlink_entry(&mut self, target: &str, linkpath: &str) -> io::Result<()> {
        self.deny_if_ro()?;
        let (parent, name) = self.resolve(linkpath, false, false)?;
        let cname = cstr(&name)?;
        let ctarget = cstr(target)?;
        raw_symlinkat(&ctarget, parent.as_raw_fd(), &cname)
    }

    fn link_entry(&mut self, old_rel: &str, new_rel: &str) -> io::Result<()> {
        self.deny_if_ro()?;
        // Resolve both without following the final component (link(2) links the
        // symlink itself), then make a real host hard link so st_nlink, the
        // shared inode, and write-through all behave.
        let (old_parent, old_name) = self.resolve(old_rel, false, false)?;
        let (new_parent, new_name) = self.resolve(new_rel, false, false)?;
        let cold = cstr(&old_name)?;
        let cnew = cstr(&new_name)?;
        raw_linkat(old_parent.as_raw_fd(), &cold, new_parent.as_raw_fd(), &cnew)
    }

    /// The unchanging function, if this mapping has one and is read-only.
    fn unchanging_fn(&self) -> Option<Unchanging> {
        match self.unchanging.filter(|_| self.read_only)? {
            UnchangingFiles::Custom(f) => Some(f),
            #[cfg(feature = "darwin")]
            UnchangingFiles::DarwinCache => Some(crate::darwin::cache::is_cache_file),
        }
    }

    /// Regular file `rel`, open, if it's an unchanging one
    /// ([`Self::unchanging`]): kept open for the next ask ([`Memo`]).
    fn unchanging_file(&mut self, rel: &str) -> Option<Arc<HostFile>> {
        let unchanging = self.unchanging_fn()?;
        if let Some(f) = self.memo.files.get(rel) {
            return Some(Arc::clone(f));
        }
        let (fd, path) = self.open_read(rel).ok()?;
        if !unchanging(&path, Some(NodeKind::File)) {
            return None;
        }
        let file = fs::File::from(fd);
        let m = file.metadata().ok()?;
        if !m.is_file() {
            return None;
        }
        let f = HostFile::shared(file, m.dev(), m.ino());
        if self.memo.files.len() >= MEMO_FILES {
            self.memo.files.clear();
        }
        self.memo.files.insert(rel.to_string(), Arc::clone(&f));
        Some(f)
    }

    fn deny_if_ro(&self) -> io::Result<()> {
        if self.read_only {
            Err(io::Error::from_raw_os_error(30)) // EROFS
        } else {
            Ok(())
        }
    }

    /// Open a dirfd on the configured mount root. The root path itself is
    /// trusted, operator-configured state (not attacker-influenced on a
    /// per-call basis), so it alone is opened directly by path; every path
    /// *beneath* it is then walked component-by-component via `openat` and
    /// never rejoined into a string for the kernel to re-resolve.
    ///
    /// A directory that can't be opened for reading (the apkg daemon's
    /// `/pkg/main` refuses it, `EPERM`: it can't be listed) is opened
    /// `O_PATH` on Linux instead — enough to walk from, `stat` and look
    /// names up in, though not to list.
    fn root_fd(&self) -> io::Result<OwnedFd> {
        #[cfg(any(target_os = "linux", nixvm_linux))]
        use std::sync::atomic::Ordering::Relaxed;
        let open = |flags| {
            fs::OpenOptions::new()
                .read(true)
                .custom_flags(flags)
                .open(&self.root)
        };
        #[cfg(any(target_os = "linux", nixvm_linux))]
        let f = if self.root_path_only.load(Relaxed) {
            open(sys::O_DIRECTORY | sys::O_PATH)
        } else {
            match open(sys::O_DIRECTORY) {
                Err(e) if e.raw_os_error() == Some(1) => {
                    self.root_path_only.store(true, Relaxed);
                    open(sys::O_DIRECTORY | sys::O_PATH)
                }
                f => f,
            }
        };
        #[cfg(not(any(target_os = "linux", nixvm_linux)))]
        let f = open(sys::O_DIRECTORY);
        Ok(OwnedFd::from(f.map_err(normalize_errno)?))
    }

    /// Split a mount-relative guest path into components, rejecting any
    /// literal `..` outright. This is the original lexical guard, kept
    /// as-is: it applies only to the *literal* guest-supplied path, not to
    /// symlink targets encountered while walking it (see `split_target`).
    fn split_rel(rel: &str) -> io::Result<VecDeque<String>> {
        let mut out = VecDeque::new();
        for c in rel.split('/') {
            match c {
                "" | "." => {}
                ".." => return Err(io::Error::from_raw_os_error(13)), // EACCES
                c => out.push_back(c.to_string()),
            }
        }
        Ok(out)
    }

    /// Split a symlink *target* into components. Unlike `split_rel`, `..`
    /// is kept (relative symlinks legitimately use it) — but every `..`
    /// encountered while walking is resolved against our own dirfd stack,
    /// which refuses to pop past the root frame, so it can only ever walk
    /// back up as far as the mount root, never above it.
    fn split_target(target: &str) -> (bool, VecDeque<String>) {
        let absolute = target.starts_with('/');
        let mut out = VecDeque::new();
        for c in target.split('/') {
            if !c.is_empty() && c != "." {
                out.push_back(c.to_string());
            }
        }
        (absolute, out)
    }

    /// Confined resolution of a mount-relative path to `(parent_dirfd,
    /// final_name)`. Every intermediate directory component — and, when
    /// `follow_final` is set, the final component too — is resolved
    /// component-by-component from a dirfd stack rooted at the mount root:
    /// each is opened with `O_NOFOLLOW`, so a symlink (whether legitimately
    /// present or swapped in by a concurrent race) is never silently
    /// followed by the kernel. When one is found, *we* read its target and
    /// splice the resulting components back into the walk, re-anchored
    /// (absolute targets reset to the root; `..` is bounded by the stack).
    ///
    /// The caller performs the real, operation-specific syscall itself
    /// against the returned `(parent_dirfd, name)` with `O_NOFOLLOW` (or an
    /// inherently non-following `*at` call) — that call, not this
    /// resolution, is what actually touches the node, so a last-instant
    /// symlink swap can only make that final syscall fail safely, never
    /// redirect it.
    ///
    /// When `follow_final` is false, the final component is returned as-is,
    /// without even a probe — appropriate for operations that must act on
    /// the name itself, not whatever it might point to (`lstat`, `unlink`,
    /// `rmdir`, `mkdir`, `readlink`, `symlink` creation, `rename`).
    ///
    /// `allow_missing_final`, only meaningful with `follow_final`, tolerates
    /// the final component not existing yet (for `create`, which must be
    /// able to make a brand new name).
    fn resolve(
        &self,
        rel: &str,
        follow_final: bool,
        allow_missing_final: bool,
    ) -> io::Result<(Arc<OwnedFd>, String)> {
        self.walk(rel, follow_final, allow_missing_final)
            .map(|w| (w.parent, w.name))
    }

    /// [`Self::resolve`], also giving the path from the mount root to the
    /// returned parent directory as it was actually walked — one name per
    /// directory fd opened, symlinks already followed and `..` applied — which
    /// is what [`Self::guard`] checks.
    fn resolve_traced(
        &self,
        rel: &str,
        follow_final: bool,
        allow_missing_final: bool,
    ) -> io::Result<(Arc<OwnedFd>, String, Vec<String>)> {
        self.walk(rel, follow_final, allow_missing_final)
            .map(|w| (w.parent, w.name, w.path))
    }

    /// `rel`, followed and open for reading (`O_RDONLY | O_NOFOLLOW |
    /// O_NONBLOCK`), with its path as walked (its own name last): the open
    /// the walk made to see the final name isn't a symlink, or else one made
    /// against the parent the walk ended in.
    fn open_read(&self, rel: &str) -> io::Result<(OwnedFd, Vec<String>)> {
        let w = self.walk(rel, true, false)?;
        let fd = match w.opened {
            Some(fd) => fd,
            None => raw_openat(
                w.parent.as_raw_fd(),
                &cstr(&w.name)?,
                sys::O_RDONLY | sys::O_NOFOLLOW | sys::O_NONBLOCK,
                0,
            )
            .map_err(normalize_errno)?,
        };
        let mut path = w.path;
        path.push(w.name);
        Ok((fd, path))
    }

    fn walks(&self) -> std::sync::MutexGuard<'_, Walks> {
        self.walks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The mount root, open: kept open ([`Walks`]) if the mapping is
    /// unchanging and its function accepts the root.
    fn root(&self) -> io::Result<Arc<OwnedFd>> {
        let keep = self
            .unchanging_fn()
            .is_some_and(|f| f(&[], Some(NodeKind::Dir)));
        if keep && let Some(fd) = &self.walks().root {
            return Ok(Arc::clone(fd));
        }
        let fd = Arc::new(self.root_fd()?);
        if keep {
            self.walks().root = Some(Arc::clone(&fd));
        }
        Ok(fd)
    }

    /// The deepest directory among `asked`'s (all but its last name) that a
    /// walk kept open ([`Walks`]), and how many names lead to it. `asked`
    /// is literal (no `..`); a directory is kept by the path it was walked
    /// as, every name of which was a real directory — no symlink — that the
    /// [`Unchanging`] function accepts, and so still is: the same names lead
    /// there now.
    fn kept_ancestor(&self, asked: &VecDeque<String>) -> Option<(usize, Arc<OwnedFd>)> {
        if asked.len() < 2 {
            return None;
        }
        let mut walks = self.walks();
        if walks.dirs.is_empty() {
            return None;
        }
        let mut key = String::new();
        let mut ends = Vec::with_capacity(asked.len() - 1);
        for (i, name) in asked.iter().take(asked.len() - 1).enumerate() {
            if i > 0 {
                key.push('/');
            }
            key.push_str(name);
            ends.push(key.len());
        }
        for (k, &end) in ends.iter().enumerate().rev() {
            if let Some(fd) = walks.dir(&key[..end]) {
                return Some((k + 1, fd));
            }
        }
        None
    }

    /// The directory of the deepest frame, opened if it isn't yet: a walk
    /// that started from a kept directory ([`Self::kept_ancestor`]) has
    /// only that one open, and a `..` can uncover the ones above it — real
    /// directories, kept ones' ancestors, opened again by the same names.
    fn top_dir(
        &self,
        frames: &mut [Option<Arc<OwnedFd>>],
        names: &[String],
        kept: &[bool],
    ) -> io::Result<Arc<OwnedFd>> {
        let top = frames.len() - 1;
        let mut i = top;
        while i > 0 && frames[i].is_none() {
            i -= 1;
        }
        if frames[i].is_none() {
            frames[0] = Some(self.root()?);
        }
        for j in i + 1..=top {
            let key = names[..j].join("/");
            let found = self.walks().dir(&key);
            let fd = if let Some(fd) = found {
                fd
            } else {
                let parent = frames[j - 1].as_ref().expect("opened above");
                let fd = Arc::new(
                    raw_openat(parent.as_raw_fd(), &cstr(&names[j - 1])?, sys::DIR_WALK, 0)
                        .map_err(normalize_errno)?,
                );
                if kept[j] {
                    self.walks().keep_dir(key, &fd);
                }
                fd
            };
            frames[j] = Some(fd);
        }
        Ok(Arc::clone(frames[top].as_ref().expect("opened above")))
    }

    /// The walk behind [`Self::resolve`]. Each frame (the root, then one
    /// per directory walked into) says whether what's in it may be kept
    /// ([`Walks`]): the mapping is unchanging, and the function accepts that
    /// directory and every one above it.
    fn walk(&self, rel: &str, follow_final: bool, allow_missing_final: bool) -> io::Result<Walked> {
        let mut queue = Self::split_rel(rel)?;
        if queue.is_empty() {
            // The mount root itself: none of the (parent, name) operations
            // apply meaningfully to it (there is no in-confinement parent
            // above the root).
            return Err(io::Error::from_raw_os_error(21)); // EISDIR
        }
        let unchanging = self.unchanging_fn();

        // `frames[i]` is the directory `names[..i]` leads to (`None`: not
        // opened yet, see `top_dir`), `kept[i]` whether what's in it may be
        // kept.
        let mut frames: Vec<Option<Arc<OwnedFd>>> = vec![None];
        let mut names: Vec<String> = Vec::new();
        let mut kept = vec![unchanging.is_some()];
        if unchanging.is_some()
            && let Some((k, fd)) = self.kept_ancestor(&queue)
        {
            names = queue.drain(..k).collect();
            frames.resize(k, None);
            frames.push(Some(fd));
            kept = vec![true; k + 1];
        }
        let mut budget = MAX_SYMLINKS;
        let mut seen = 0u32;

        loop {
            let Some(name) = queue.pop_front() else {
                // The walk fully consumed itself — e.g. a symlink target of
                // `..`, `.`, or `/` that collapses back to a bare directory
                // — leaving no filename component for the caller's
                // operation to act on.
                return Err(io::Error::from_raw_os_error(21)); // EISDIR
            };
            seen += 1;
            if seen > MAX_COMPONENTS {
                return Err(eloop());
            }

            if name == ".." {
                if frames.len() > 1 {
                    frames.pop();
                    names.pop();
                    kept.pop();
                }
                continue;
            }

            let is_last = queue.is_empty();
            let cname = cstr(&name)?;
            let parent = self.top_dir(&mut frames, &names, &kept)?;

            if is_last && !follow_final {
                return Ok(Walked {
                    parent,
                    name,
                    path: names,
                    opened: None,
                });
            }

            // What this name led to before, if it may be kept.
            let key = unchanging
                .filter(|_| *kept.last().expect("root frame always present"))
                .map(|f| (f, walk_key(&names, &name)));
            let mut target = None;
            if let Some((_, key)) = &key {
                let mut walks = self.walks();
                if let Some(fd) = walks.dir(key) {
                    drop(walks);
                    if is_last {
                        // A directory, not a symlink.
                        return Ok(Walked {
                            parent,
                            name,
                            path: names,
                            opened: None,
                        });
                    }
                    frames.push(Some(fd));
                    names.push(name);
                    kept.push(true);
                    continue;
                }
                match walks.names.get(key) {
                    Some(Some(t)) => target = Some(t.clone()),
                    Some(None) if is_last && allow_missing_final => {
                        drop(walks);
                        return Ok(Walked {
                            parent,
                            name,
                            path: names,
                            opened: None,
                        });
                    }
                    Some(None) => return Err(io::Error::from_raw_os_error(2)), // ENOENT
                    None => {}
                }
            }

            let target = if let Some(t) = target {
                t
            } else {
                let open_flags = if is_last {
                    sys::O_RDONLY | sys::O_NOFOLLOW | sys::O_NONBLOCK
                } else {
                    sys::DIR_WALK
                };
                match raw_openat(parent.as_raw_fd(), &cname, open_flags, 0) {
                    Ok(fd) => {
                        if is_last {
                            // Confirmed not a symlink: the caller acts
                            // on (parent, name) with its own O_NOFOLLOW
                            // call, or on this open if it reads.
                            return Ok(Walked {
                                parent,
                                name,
                                path: names,
                                opened: Some(fd),
                            });
                        }
                        let fd = Arc::new(fd);
                        let keep = key.as_ref().is_some_and(|(f, _)| {
                            f(&with_name(&names, &name), Some(NodeKind::Dir))
                        });
                        if keep && let Some((_, key)) = key {
                            self.walks().keep_dir(key, &fd);
                        }
                        frames.push(Some(fd));
                        names.push(name);
                        kept.push(keep);
                        continue;
                    }
                    Err(e) if e.raw_os_error() == Some(2) => {
                        if let Some((f, key)) = key
                            && f(&with_name(&names, &name), None)
                        {
                            self.walks().keep_name(key, None);
                        }
                        if is_last && allow_missing_final {
                            // ENOENT on the final component with a
                            // caller that's fine creating it (e.g.
                            // `create`): hand back the name for the
                            // caller's own O_CREAT open.
                            return Ok(Walked {
                                parent,
                                name,
                                path: names,
                                opened: None,
                            });
                        }
                        return Err(normalize_errno(e));
                    }
                    // A symlink: ELOOP from `O_NOFOLLOW` — or, for a
                    // directory component, ENOTDIR, which Linux reports
                    // for `O_DIRECTORY` on a symlink before it looks at
                    // `O_NOFOLLOW`. (A real non-directory there is still
                    // ENOTDIR: readlink says so.)
                    Err(e)
                        if e.raw_os_error() == Some(sys::ELOOP)
                            || (!is_last && e.raw_os_error() == Some(ENOTDIR)) =>
                    {
                        let t = match raw_readlinkat(parent.as_raw_fd(), &cname)? {
                            Some(t) => t,
                            None if e.raw_os_error() == Some(ENOTDIR) => return Err(e),
                            None => return Err(eloop()),
                        };
                        if let Some((f, key)) = key
                            && f(&with_name(&names, &name), Some(NodeKind::Symlink))
                        {
                            self.walks().keep_name(key, Some(t.clone()));
                        }
                        t
                    }
                    // EACCES: a final node its owner may not read (`0000`,
                    // `0200`), which a symlink, refused `ELOOP` first, isn't.
                    // The caller opens it its own way, as for a write.
                    Err(e)
                        if is_last
                            && e.raw_os_error() == Some(13)
                            && host::node_at(parent.as_raw_fd(), &cname)
                                .is_ok_and(|n| !n.is_symlink()) =>
                    {
                        return Ok(Walked {
                            parent,
                            name,
                            path: names,
                            opened: None,
                        });
                    }
                    Err(e) => return Err(normalize_errno(e)),
                }
            };

            // A symlink: splice its target into the walk, re-anchored
            // (absolute targets reset to the root; `..` is bounded by the
            // frames, which never pop the root).
            budget = budget.checked_sub(1).ok_or_else(eloop)?;
            let (absolute, mut target_comps) = Self::split_target(&target);
            if absolute {
                frames.truncate(1);
                names.clear();
                kept.truncate(1);
            }
            while let Some(c) = target_comps.pop_back() {
                queue.push_front(c);
            }
        }
    }
}

/// A host file that never changes, open, as a [`PageSource`]
/// ([`Passthrough::unchanging`]). Reads go to the file opened, whatever its
/// name points at later.
#[derive(Debug)]
struct HostFile {
    file: fs::File,
    inode: u64,
}

/// The unchanging host files this process has open, by device and inode.
///
/// Every mapping keeps the unchanging files it was asked for open ([`Memo`]),
/// and so do the pages mapped from them, for as long as the VM runs. Several
/// VMs of one host process on the same tree (a macOS root's dyld shared cache
/// is 82 such files, and the host's descriptor limit 256 there) would each
/// hold a descriptor per file: the third VM's `open` of a cache file then
/// failed for want of one. A file that never changes is only ever read at an
/// offset, so one descriptor serves them all.
static OPEN_UNCHANGING: std::sync::Mutex<
    std::collections::BTreeMap<(u64, u64), std::sync::Weak<HostFile>>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

impl HostFile {
    /// `file` (inode `inode` of host device `dev`), or the same file as this
    /// process already has it open (`file` is then closed): an open file's
    /// inode names nothing else for as long as it is open.
    fn shared(file: fs::File, dev: u64, inode: u64) -> Arc<Self> {
        let mut open = OPEN_UNCHANGING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(f) = open.get(&(dev, inode)).and_then(std::sync::Weak::upgrade) {
            return f;
        }
        // The files closed since: their entries go, so the table is no
        // larger than what is open.
        open.retain(|_, f| f.strong_count() > 0);
        let f = Arc::new(Self { file, inode });
        open.insert((dev, inode), Arc::downgrade(&f));
        f
    }
}

impl PageSource for HostFile {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        use std::os::unix::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            match self.file.read_at(&mut buf[done..], off + done as u64) {
                Ok(0) => break,
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(done)
    }

    fn inode(&self) -> Option<u64> {
        Some(self.inode)
    }
}

/// `lstat` of `cname` in directory `parent`.
fn stat_at(parent: RawFd, cname: &CStr) -> Option<Attrs> {
    match lstat_at(parent, cname) {
        Ok(m) => Some(attrs_of(&m)),
        // macOS's `lstat_at` opens the node for reading: one its owner may
        // not read is described without opening it.
        #[cfg(target_os = "macos")]
        Err(e) if e.raw_os_error() == Some(13) => host::attrs_at(parent, cname).ok(),
        Err(_) => None,
    }
}

/// `lstat` of `cname` in directory `parent`, by an fd on the node itself
/// (never a path): on Linux an `O_PATH | O_NOFOLLOW` one, which is the node
/// whatever it is (a symlink too) and opens nothing for reading — no open
/// and release round trips on a FUSE mount, and, as `lstat`, it needs no
/// read permission on the node.
#[cfg(not(target_os = "macos"))]
fn lstat_at(parent: RawFd, cname: &CStr) -> io::Result<fs::Metadata> {
    fs::File::from(open_symlink_itself(parent, cname).map_err(normalize_errno)?).metadata()
}

/// `lstat` of `cname` in directory `parent`: macOS has no `O_PATH`, so the
/// node is opened for reading — `O_NONBLOCK`, so a FIFO (or other special
/// file) opens immediately for the `fstat` instead of blocking forever
/// waiting for a peer — or, a symlink, as itself (`O_SYMLINK`).
#[cfg(target_os = "macos")]
fn lstat_at(parent: RawFd, cname: &CStr) -> io::Result<fs::Metadata> {
    match raw_openat(
        parent,
        cname,
        sys::O_RDONLY | sys::O_NOFOLLOW | sys::O_NONBLOCK,
        0,
    ) {
        Ok(fd) => fs::File::from(fd).metadata(),
        // The final component is itself a symlink: describe the link
        // (matches `symlink_metadata`/`lstat`), not its target.
        Err(e) if e.raw_os_error() == Some(sys::ELOOP) => {
            fs::File::from(open_symlink_itself(parent, cname)?).metadata()
        }
        Err(e) => Err(normalize_errno(e)),
    }
}

fn kind_of(m: &fs::Metadata) -> NodeKind {
    kind_of_mode(m.mode())
}

/// The kind of node an `st_mode` (its `S_IFMT` bits) says.
fn kind_of_mode(mode: u32) -> NodeKind {
    match mode & 0o170_000 {
        0o040_000 => NodeKind::Dir,
        0o120_000 => NodeKind::Symlink,
        0o100_000 => NodeKind::File,
        0o010_000 => NodeKind::Fifo,
        0o140_000 => NodeKind::Socket,
        0o060_000 => NodeKind::BlockDevice,
        _ => NodeKind::CharDevice,
    }
}

/// A host `st_*tim` as a [`Time`].
fn host_time(sec: i64, nsec: i64) -> Time {
    Time::new(sec, nsec.clamp(0, 999_999_999) as u32)
}

fn attrs_of(m: &fs::Metadata) -> Attrs {
    Attrs {
        kind: kind_of(m),
        size: m.len(),
        mode: m.mode(),
        uid: m.uid(),
        gid: m.gid(),
        // The host's own, to the nanosecond; the birth time where its
        // filesystem records one and the host says so (`statx` on Linux).
        atime: host_time(m.atime(), m.atime_nsec()),
        mtime: host_time(m.mtime(), m.mtime_nsec()),
        ctime: host_time(m.ctime(), m.ctime_nsec()),
        btime: m.created().ok().map(Time::from),
        // Read on request ([`MountFs::get_flags`]): the host enforces them.
        flags: 0,
        keeps_flags: false,
        bsd_flags: 0,
        inode: m.ino(),
        nlink: m.nlink() as u32,
        rdev: m.rdev(),
        dev: 0,
        blocks: Some(m.blocks()),
    }
}

impl MountFs for Passthrough {
    fn fs_type(&self) -> &'static str {
        "bind"
    }

    /// By path, with its protected paths ([`Self::protect`]); the host's
    /// `/pkg/main` as the packages it holds ([`Self::snapshot_as_apkg`]).
    /// A declaration that its files never change ([`Self::unchanging`]) is
    /// a function, which a snapshot can't hold: the mapping is restored
    /// without it, showing the same files (they never changed) without
    /// remembering them.
    fn snapshot_ref(&self) -> Option<super::SnapRef<'_>> {
        if let Some(pkgs) = self.apkg.as_ref().filter(|_| self.read_only) {
            let mut r = (**pkgs).clone();
            r.host_dir.clone_from(&self.root);
            r.names = self.apkg_names();
            return Some(super::SnapRef::Source(super::FsSource::Apkg(r)));
        }
        Some(if self.protected.is_empty() {
            super::SnapRef::Host {
                root: self.root.clone(),
                read_only: self.read_only,
            }
        } else {
            super::SnapRef::HostProtected {
                root: self.root.clone(),
                read_only: self.read_only,
                protected: self.protected.paths(),
            }
        })
    }

    fn attach_disk_quota(&mut self, quota: &Arc<Quota>) {
        self.disk = quota.clone();
    }

    fn attach_disks(&mut self, disks: &super::blockdev::SharedDisks) {
        if self.dev.is_none() {
            let bytes = host_space(&self.root).map_or(0, |s| s.total);
            self.dev = Some(disks.lock().unwrap().add(bytes, self.read_only));
        }
    }

    fn own_dev(&self) -> Option<u64> {
        self.dev
    }

    #[cfg(any(target_os = "linux", nixvm_linux))]
    fn host_handle(&mut self, rel: &str) -> Option<OwnedFd> {
        if rel.is_empty() || rel == "." {
            return self.root_fd().ok();
        }
        let (parent, name) = self.resolve(rel, false, false).ok()?;
        raw_openat(
            parent.as_raw_fd(),
            &cstr(&name).ok()?,
            sys::O_PATH | sys::O_NOFOLLOW,
            0,
        )
        .ok()
    }

    fn read_only(&self) -> bool {
        self.read_only
    }

    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        let unchanging = self.unchanging_fn();
        if rel.is_empty() || rel == "." {
            // Kept, under "", if the function accepts the root.
            let keep = unchanging.is_some_and(|f| f(&[], Some(NodeKind::Dir)));
            if keep && let Some(a) = self.memo.stat.get("") {
                return a.clone();
            }
            let m = fs::File::from(self.root_fd().ok()?).metadata().ok()?;
            let a = Some(attrs_of(&m));
            if keep {
                self.memo.stat.insert(String::new(), a.clone());
            }
            return a;
        }
        let Some(unchanging) = unchanging else {
            let (parent, name) = self.resolve(rel, false, false).ok()?;
            return stat_at(parent.as_raw_fd(), &cstr(&name).ok()?);
        };
        if let Some(a) = self.memo.stat.get(rel) {
            return a.clone();
        }
        // Kept if it's an unchanging node (by the path walked), or nothing
        // at a path the function accepts for nothing as asked.
        let missing =
            || Self::split_rel(rel).is_ok_and(|asked| unchanging(&Vec::from(asked), None));
        let (attrs, keep) = match self.resolve_traced(rel, false, false) {
            Ok((parent, name, mut path)) => {
                let cname = cstr(&name).ok()?;
                path.push(name);
                let a = stat_at(parent.as_raw_fd(), &cname);
                let keep = match &a {
                    Some(a) => unchanging(&path, Some(a.kind)),
                    None => missing(),
                };
                (a, keep)
            }
            Err(_) => (None, missing()),
        };
        if keep {
            if self.memo.stat.len() >= MEMO_STATS {
                self.memo.stat.clear();
            }
            self.memo.stat.insert(rel.to_string(), attrs.clone());
        }
        attrs
    }

    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(f) = self.unchanging_file(rel) {
            use std::os::unix::fs::FileExt;
            return f.file.read_at(buf, off);
        }
        let mut f = self.open_for_read(rel)?;
        f.seek(SeekFrom::Start(off))?;
        f.read(buf)
    }

    /// The host keeps the access time, by its own mount's policy; a read
    /// that must leave it alone (`O_NOATIME`) is made through a host
    /// descriptor that says so, where the host lets the user nixvm runs as
    /// ask for one (it owns the file), and as any other read where not.
    #[cfg(any(target_os = "linux", nixvm_linux))]
    fn read_accessed(
        &mut self,
        rel: &str,
        off: u64,
        buf: &mut [u8],
        atime: super::Atime,
    ) -> io::Result<usize> {
        if atime == super::Atime::Never
            && !self.read_only
            && self.unchanging_file(rel).is_none()
            && let Ok(w) = self.walk(rel, true, false)
            && let Ok(name) = cstr(&w.name)
            && let Ok(fd) = raw_openat(
                w.parent.as_raw_fd(),
                &name,
                sys::O_RDONLY | sys::O_NOFOLLOW | sys::O_NONBLOCK | sys::O_NOATIME,
                0,
            )
        {
            use std::os::unix::fs::FileExt;
            return fs::File::from(fd).read_at(buf, off);
        }
        self.read_at(rel, off, buf)
    }

    fn page_source(&mut self, rel: &str) -> Option<Arc<dyn PageSource>> {
        self.unchanging_file(rel).map(|f| f as Arc<dyn PageSource>)
    }

    fn ioctl_handler(&mut self, rel: &str) -> Option<Arc<dyn IoctlHandler>> {
        let ioctls = self.ioctls?;
        let node = if Self::split_rel(rel).ok()?.is_empty() {
            // The root itself, open for reading (a walk's is `O_PATH`).
            fs::File::open(&self.root).ok()
        } else {
            self.open_read(rel).ok().map(|(fd, _)| fs::File::from(fd))
        };
        Some(ioctls(node, &self.root))
    }

    fn seek_data(&mut self, rel: &str, off: u64, size: u64, hole: bool) -> io::Result<u64> {
        let f = self.open_for_read(rel)?;
        match host::seek_data(f.as_raw_fd(), off, hole) {
            Ok(Some(pos)) => Ok(pos),
            Ok(None) => Err(io::Error::from_raw_os_error(6)), // ENXIO
            // A host filesystem that doesn't say: everything is data.
            Err(_) => Ok(if hole { size } else { off }),
        }
    }

    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        let fd = if rel.is_empty() || rel == "." {
            self.root_fd()?
        } else {
            let (parent, name) = self.resolve(rel, true, false)?;
            let cname = cstr(&name)?;
            raw_openat(
                parent.as_raw_fd(),
                &cname,
                sys::O_DIRECTORY | sys::O_RDONLY | sys::O_NOFOLLOW,
                0,
            )
            .map_err(normalize_errno)?
        };

        list_dir_fd(fd)
    }

    fn write_at(&mut self, rel: &str, off: u64, buf: &[u8]) -> io::Result<usize> {
        self.deny_if_ro()?;
        self.guard(Op::Write, rel, true, false)?;
        let (parent, name) = self.resolve(rel, true, false)?;
        let cname = cstr(&name)?;
        let mut f = self.open_for_write(rel, parent.as_raw_fd(), &cname)?;
        if buf.is_empty() {
            return f.seek(SeekFrom::Start(off)).and_then(|_| f.write(buf));
        }
        // Disk use is the data a file holds, by whole blocks, not its size: a
        // hole costs nothing, so a sparse file costs only what's written.
        // Where the data is comes from the host (`SEEK_DATA`/`SEEK_HOLE`), not
        // from `st_blocks`, which a filesystem allocating late (APFS) leaves
        // short for a while after a write.
        let meta = f.metadata()?;
        let size = meta.len();
        let end = off.saturating_add(buf.len() as u64);
        // The holes in the blocks the write touches are what it costs; it's
        // the span around them (a block, or a record of a filesystem that
        // allocates bigger units) that's watched for what the host allocated.
        let (first, last) = (down(off, BLOCK), up(end, BLOCK));
        let g = granule(&meta);
        let (from, to) = (down(off, g), up(end, g));
        let before = data_in(&f, size, from, to);
        let most = (last - first) - data_in(&f, size, first, last);
        self.charge_disk(most)?;
        let written = f
            .seek(SeekFrom::Start(off))
            .and_then(|_| f.write(buf))
            .inspect_err(|_| self.disk.release(most))?;
        let size = f.metadata().map_or(size, |m| m.len());
        let grew = data_in(&f, size, from, to).saturating_sub(before);
        // The holes it wrote into are data now, whether or not the host says
        // so yet (with delayed allocation it may not): charging them keeps
        // every later release, which counts data the same way, within what
        // was charged.
        let used = if written == buf.len() {
            grew.max(most)
        } else {
            grew
        };
        if used > most {
            // A host allocating more than the blocks written (a whole record).
            self.disk.force_charge(used - most);
        } else {
            self.disk.release(most - used);
        }
        self.note_charge(&meta, used);
        Ok(written)
    }

    fn create(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::Make, rel, true, true)?;
        self.with_entry_charge(|fs| fs.create_entry(rel, mode))
    }

    fn mkdir(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::MakeDir, rel, false, false)?;
        self.with_entry_charge(|fs| fs.mkdir_entry(rel, mode))
    }

    fn mknod(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::Make, rel, false, false)?;
        self.with_entry_charge(|fs| fs.mknod_entry(rel, mode))
    }

    fn symlink(&mut self, target: &str, linkpath: &str) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::Make, linkpath, false, false)?;
        self.with_entry_charge(|fs| fs.symlink_entry(target, linkpath))
    }

    fn link(&mut self, old_rel: &str, new_rel: &str) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::LinkSource, old_rel, false, false)?;
        self.guard(Op::Make, new_rel, false, false)?;
        self.with_entry_charge(|fs| fs.link_entry(old_rel, new_rel))
    }

    fn set_times(&mut self, rel: &str, atime: SetTime, mtime: SetTime) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::Attr, rel, false, false)?;
        let (parent, name) = self.resolve(rel, false, false)?;
        let cname = cstr(&name)?;
        raw_utimensat(parent.as_raw_fd(), &cname, atime, mtime)
    }

    fn set_mode(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::Attr, rel, false, false)?;
        let (parent, name) = self.resolve(rel, false, false)?;
        let cname = cstr(&name)?;
        raw_fchmodat(parent.as_raw_fd(), &cname, mode)
    }

    /// The host file's own flags (`FS_IOC_GETFLAGS` on a Linux host), where
    /// its filesystem keeps any.
    #[cfg(any(target_os = "linux", nixvm_linux))]
    fn get_flags(&mut self, rel: &str) -> io::Result<u32> {
        host::get_flags(&self.open_flagged(rel)?).map_err(normalize_errno)
    }

    /// Set on the host file, by the host's rules: its filesystem refuses a
    /// flag it doesn't keep, and its kernel one the user nixvm runs as may
    /// not set (immutable and append-only need `CAP_LINUX_IMMUTABLE` there
    /// — so a guest sets only what that user could clear again). Never on a
    /// read-only mapping or a protected path.
    #[cfg(any(target_os = "linux", nixvm_linux))]
    fn set_flags(&mut self, rel: &str, flags: u32, bsd: Option<u32>) -> io::Result<()> {
        self.deny_if_ro()?;
        // A Darwin flag with no inode flag to stand for it has nowhere to
        // be kept on the host.
        if bsd.is_some_and(|b| b & !super::flags::BSD_INODE != 0) {
            return Err(io::Error::from_raw_os_error(95)); // EOPNOTSUPP
        }
        // Followed, as the open below follows: the check is on the node
        // the flags would land on.
        self.guard(Op::Attr, rel, true, false)?;
        host::set_flags(&self.open_flagged(rel)?, flags).map_err(normalize_errno)
    }

    fn set_owner(&mut self, rel: &str, uid: Option<u32>, gid: Option<u32>) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::Attr, rel, false, false)?;
        let (parent, name) = self.resolve(rel, false, false)?;
        let cname = cstr(&name)?;
        raw_fchownat(parent.as_raw_fd(), &cname, uid, gid)
    }

    fn unlink(&mut self, rel: &str) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::Remove, rel, false, false)?;
        let (parent, name) = self.resolve(rel, false, false)?;
        let cname = cstr(&name)?;
        // unlink(2)/unlinkat(2) on a directory is nonstandard across
        // platforms — Linux reports EISDIR, but macOS/BSD reports EPERM
        // (verified empirically). Guests here model Linux, so probe first
        // (an O_NOFOLLOW-confined lookup, exactly like every other lookup in
        // this file) and report EISDIR consistently regardless of host OS.
        // Non-blocking, like every open here: opening a FIFO blocks until
        // the other end opens, and that would stall the whole VM.
        // The probe never follows a symlink, so a symlink *to* a directory
        // is correctly left unlink-able (it unlinks the link, not the
        // target) — only a real directory entry short-circuits here. A
        // benign race (the entry changing between this probe and the actual
        // `unlinkat` below) can only make the outcome match whatever is
        // really there at unlink time, never escape confinement.
        if let Ok(fd) = raw_openat(
            parent.as_raw_fd(),
            &cname,
            sys::O_RDONLY | sys::O_NOFOLLOW | sys::O_NONBLOCK,
            0,
        ) && fs::File::from(fd).metadata().is_ok_and(|m| m.is_dir())
        {
            return Err(io::Error::from_raw_os_error(21)); // EISDIR
        }
        // Only the last name frees the file's data.
        let last = if let Ok(fd) = raw_openat(
            parent.as_raw_fd(),
            &cname,
            sys::O_RDONLY | sys::O_NOFOLLOW | sys::O_NONBLOCK,
            0,
        ) {
            match fs::File::from(fd).metadata() {
                Ok(m) if m.nlink() == 1 && m.is_file() => Some(m),
                _ => None,
            }
        } else {
            None
        };
        raw_unlinkat(parent.as_raw_fd(), &cname, 0)?;
        // A kept descriptor would hold the file's data on the host.
        self.writers.forget(rel);
        if let Some(m) = last {
            self.refund(&m, u64::MAX);
        }
        self.disk.release(ENTRY_COST);
        Ok(())
    }

    fn rmdir(&mut self, rel: &str) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::Remove, rel, false, false)?;
        let (parent, name) = self.resolve(rel, false, false)?;
        let cname = cstr(&name)?;
        raw_unlinkat(parent.as_raw_fd(), &cname, sys::AT_REMOVEDIR)?;
        self.disk.release(ENTRY_COST);
        Ok(())
    }

    fn truncate(&mut self, rel: &str, len: u64) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::Write, rel, true, false)?;
        let (parent, name) = self.resolve(rel, true, false)?;
        let cname = cstr(&name)?;
        // O_NONBLOCK guards against a FIFO's write-open blocking forever
        // waiting for a reader — with it, a FIFO either opens immediately or
        // fails ENXIO, and the type check below then turns any such
        // non-regular target into a deterministic EINVAL instead of a hang.
        let file = self.open_for_write(rel, parent.as_raw_fd(), &cname)?;
        let meta = file.metadata()?;
        if meta.is_dir() {
            // Defensive: opening a directory O_WRONLY already fails EISDIR
            // on both supported platforms (verified empirically), so this
            // is never actually reached, but it keeps the invariant
            // explicit rather than implicit in open()'s behavior.
            return Err(io::Error::from_raw_os_error(21)); // EISDIR
        }
        if !meta.file_type().is_file() {
            return Err(io::Error::from_raw_os_error(22)); // EINVAL: ftruncate is only meaningful on a regular file
        }
        // Shrinking frees the data past the new end (in the blocks wholly past
        // it); growing leaves a hole, which uses no disk — on a host that
        // can't say where its holes are, the growth counts as data, as it
        // will when it's shrunk or removed.
        let size = meta.len();
        match len.cmp(&size) {
            std::cmp::Ordering::Less => {
                let freed = data_in(&file, size, up(len, BLOCK), up(size, BLOCK));
                file.set_len(len)?;
                self.refund(&meta, if len == 0 { u64::MAX } else { freed });
            }
            std::cmp::Ordering::Greater => {
                let (from, to) = (down(size, BLOCK), up(len, BLOCK));
                let before = data_in(&file, size, from, to);
                file.set_len(len)?;
                let grew = data_in(&file, len, from, to).saturating_sub(before);
                if grew > 0 && self.charge_disk(grew).is_err() {
                    let _ = file.set_len(size);
                    return Err(enospc());
                }
                self.note_charge(&meta, grew);
            }
            // Nothing to free or to charge, but the host stamps the file as
            // it does for any `ftruncate` (a `truncate` by path of a file
            // already that long doesn't get here).
            std::cmp::Ordering::Equal => file.set_len(len)?,
        }
        Ok(())
    }

    fn check_write(&mut self, rel: &str) -> io::Result<()> {
        self.guard(Op::Write, rel, true, true)
    }

    fn readlink(&mut self, rel: &str) -> io::Result<String> {
        // The mount root is a directory, and `readlink` on any non-symlink is
        // EINVAL ("not a symbolic link") — never EISDIR. `resolve` reports the
        // rootless case as EISDIR (right for unlink/rename, wrong here), which
        // glibc's `realpath` treats as fatal: it readlinks every path prefix
        // to detect symlinks, so an EISDIR on `/work` breaks realpath for
        // everything under the passthrough. Return EINVAL directly for the root.
        if Self::split_rel(rel)?.is_empty() {
            return Err(io::Error::from_raw_os_error(22)); // EINVAL
        }
        let unchanging = self.unchanging_fn();
        if unchanging.is_some()
            && let Some(t) = self.memo.links.get(rel)
        {
            return Ok(t.clone());
        }
        let (parent, name, mut path) = self.resolve_traced(rel, false, false)?;
        let cname = cstr(&name)?;
        let target = raw_readlinkat(parent.as_raw_fd(), &cname)?.ok_or_else(|| {
            io::Error::from_raw_os_error(22) // EINVAL: not a symlink
        })?;
        path.push(name);
        if unchanging.is_some_and(|f| f(&path, Some(NodeKind::Symlink))) {
            if self.memo.links.len() >= MEMO_STATS {
                self.memo.links.clear();
            }
            self.memo.links.insert(rel.to_string(), target.clone());
        }
        Ok(target)
    }

    fn rename(&mut self, from: &str, to: &str) -> io::Result<()> {
        self.deny_if_ro()?;
        self.guard(Op::Remove, from, false, false)?;
        self.guard(Op::Make, to, false, false)?;
        let (from_parent, from_name) = self.resolve(from, false, false)?;
        let (to_parent, to_name) = self.resolve(to, false, false)?;
        let cfrom = cstr(&from_name)?;
        let cto = cstr(&to_name)?;
        raw_renameat(from_parent.as_raw_fd(), &cfrom, to_parent.as_raw_fd(), &cto)?;
        // A file renamed over would be held on the host by a kept descriptor.
        self.writers.forget(from);
        self.writers.forget(to);
        Ok(())
    }
}

/// The unit disk use is counted in: a filesystem block.
const BLOCK: u64 = 4096;

/// `x` rounded down to a multiple of `unit`.
fn down(x: u64, unit: u64) -> u64 {
    x / unit * unit
}

/// `x` rounded up to a multiple of `unit`.
fn up(x: u64, unit: u64) -> u64 {
    x.div_ceil(unit).saturating_mul(unit)
}

/// The span a write into a hole of the file `m` describes may make the host
/// allocate: a block, or the file's preferred I/O size where that's bigger (a
/// ZFS record), up to 1 MiB.
fn granule(m: &fs::Metadata) -> u64 {
    m.blksize().clamp(BLOCK, 1 << 20).next_power_of_two()
}

/// How much of `[start, end)` (whole blocks) of the open file `f`, `size`
/// bytes long, holds data, as the host's `SEEK_DATA`/`SEEK_HOLE` say: each
/// stretch of data counts in whole blocks, and a hole costs nothing. A host
/// filesystem that can't say where its holes are has everything before the
/// end as data, which makes this the file's size in blocks.
///
/// Every charge and release of a file's disk is counted with this, so they
/// agree: what a write is charged for, a truncate or unlink gives back.
fn data_in(f: &fs::File, size: u64, start: u64, end: u64) -> u64 {
    let fd = f.as_raw_fd();
    let limit = end.min(up(size, BLOCK));
    let mut total = 0;
    // Counted up to here (blocks are counted once however many stretches
    // share them); where to look for the next stretch.
    let mut counted = start;
    let mut at = start;
    while at < limit {
        let data = match host::seek_data(fd, at, false) {
            Ok(Some(data)) => data,
            Ok(None) => break,
            Err(_) => return total + limit.saturating_sub(counted),
        };
        if data >= limit {
            break;
        }
        let hole = host::seek_data(fd, data, true)
            .ok()
            .flatten()
            .unwrap_or(size)
            .max(data + 1);
        let (from, to) = (down(data, BLOCK).max(counted), up(hole, BLOCK).min(limit));
        if to > from {
            total += to - from;
            counted = to;
        }
        at = hole;
    }
    total
}

/// `ENOSPC`.
fn enospc() -> io::Error {
    io::Error::from_raw_os_error(28)
}

/// Whether the host filesystem holding `path` is down to its last 5% of space
/// (at most 1 GiB of that) or inodes. If it can't be told, it's assumed fine: the
/// host will still report a truly full disk itself.
pub(super) fn host_is_low_on_space(path: &Path) -> bool {
    let Some(HostSpace {
        total,
        avail,
        files,
        favail,
    }) = host_space(path)
    else {
        return false;
    };
    let reserve = (total / 20).min(1 << 30);
    avail < reserve || (files > 0 && favail < files / 20)
}

/// What `statvfs` says of the host filesystem holding a path.
#[derive(Debug, Clone, Copy)]
pub struct HostSpace {
    /// Its size and what an unprivileged user may still use of it, in bytes.
    pub total: u64,
    pub avail: u64,
    /// Its inodes, and those still free to such a user.
    pub files: u64,
    pub favail: u64,
}

/// [`HostSpace`] for the host filesystem holding `path`, if it can be told.
#[must_use]
pub fn host_space(path: &Path) -> Option<HostSpace> {
    let cpath = CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    let host::VfsStat {
        total,
        avail,
        files,
        favail,
    } = host::statvfs(&cpath).ok()?;
    Some(HostSpace {
        total,
        avail,
        files,
        favail,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A throwaway host directory for a single test.
    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("nixvm-pt-{}-{tag}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn with_quota(tag: &str, limit: u64) -> (TempDir, Passthrough, Arc<Quota>) {
        let tmp = TempDir::new(tag);
        let mut pt = Passthrough::new(tmp.0.clone());
        let quota = Quota::new(limit);
        pt.attach_disk_quota(&quota);
        (tmp, pt, quota)
    }

    #[test]
    fn writes_past_the_disk_quota_fail_and_nothing_reaches_the_host() {
        let (_tmp, mut pt, quota) = with_quota("quota-write", 64 * 1024);
        pt.create("f", 0o644).unwrap();
        pt.write_at("f", 0, &vec![0; 1024]).unwrap();
        let err = pt.write_at("f", 1024, &vec![0; 1 << 20]).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(28));
        assert_eq!(pt.stat("f").unwrap().size, 1024);
        let held = quota.used();
        assert!(
            (ENTRY_COST + BLOCK..=ENTRY_COST + 2 * BLOCK).contains(&held),
            "{held}"
        );
        // Overwriting in place uses no more disk, where the host reports the
        // data it hasn't allocated yet (Linux does; another may not until it
        // allocates, and then the rewrite is charged again: never less).
        pt.write_at("f", 0, &vec![1; 1024]).unwrap();
        assert_settled(quota.used(), held, held + BLOCK);
    }

    /// `used` is `exact` on Linux, whose filesystems report delayed-allocated
    /// data as data, and between `exact` and `most` on a host that may report
    /// such data as a hole for a while (APFS): never below what's held.
    fn assert_settled(used: u64, exact: u64, most: u64) {
        if cfg!(any(target_os = "linux", nixvm_linux)) {
            assert_eq!(used, exact);
        } else {
            assert!(
                (exact..=most).contains(&used),
                "{used} not in {exact}..={most}"
            );
        }
    }

    #[test]
    fn a_sparse_file_costs_only_what_is_written() {
        let (_tmp, mut pt, quota) = with_quota("quota-truncate", 64 * 1024);
        pt.create("f", 0o644).unwrap();
        // Far past the quota, as a hole: no disk used, as on Linux.
        pt.truncate("f", 1 << 33).unwrap();
        assert_eq!(pt.stat("f").unwrap().size, 1 << 33);
        assert_eq!(quota.used(), ENTRY_COST);
        // Two blocks' worth, starting mid-block: three blocks (a filesystem
        // allocating bigger records may take more).
        pt.write_at("f", (1 << 32) + 100, &[7; 8192]).unwrap();
        let held = quota.used();
        assert!(
            (ENTRY_COST + 3 * BLOCK..=ENTRY_COST + 64 * 1024).contains(&held),
            "{held}"
        );
        let mut buf = [1u8; 8];
        pt.read_at("f", 1 << 31, &mut buf).unwrap();
        assert_eq!(buf, [0; 8]);
        // Shrinking frees the written blocks, but never more than was charged.
        pt.truncate("f", 0).unwrap();
        assert_settled(quota.used(), ENTRY_COST, held);
        // Growing a file with data is charged nothing for the hole either.
        pt.write_at("f", 0, &[7; 100]).unwrap();
        let held = quota.used();
        pt.truncate("f", 1 << 33).unwrap();
        assert_eq!(quota.used(), held);
        pt.unlink("f").unwrap();
        assert!(quota.used() <= held - ENTRY_COST, "{}", quota.used());
    }

    #[test]
    fn seek_data_and_hole_come_from_the_host() {
        let (_tmp, mut pt, _quota) = with_quota("seek-data", 1 << 30);
        pt.create("f", 0o644).unwrap();
        let size = 1 << 30;
        pt.truncate("f", size).unwrap();
        pt.write_at("f", 1 << 29, &[1; 4096]).unwrap();
        let data = match pt.seek_data("f", 0, size, false) {
            Ok(data) => data,
            // A host reporting data it hasn't allocated yet as a hole.
            Err(e) if !cfg!(any(target_os = "linux", nixvm_linux)) => {
                assert_eq!(e.raw_os_error(), Some(6));
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let hole = pt.seek_data("f", data, size, true).unwrap();
        // Where the data is, unless the host can't say (all data, then).
        assert!(data == 0 || data == 1 << 29, "{data}");
        assert!(hole > 1 << 29 && hole <= size, "{hole}");
        let mut buf = [0u8; 1];
        pt.read_at("f", data.max(1 << 29), &mut buf).unwrap();
        assert_eq!(buf, [1]);
    }

    #[test]
    fn deleting_refunds_only_when_the_last_name_goes() {
        let (_tmp, mut pt, quota) = with_quota("quota-unlink", 1 << 20);
        pt.create("f", 0o644).unwrap();
        pt.write_at("f", 0, &vec![0; 4096]).unwrap();
        pt.link("f", "g").unwrap();
        let held = quota.used();
        pt.unlink("f").unwrap();
        assert_eq!(quota.used(), held - ENTRY_COST, "the data is still there");
        pt.unlink("g").unwrap();
        assert_settled(quota.used(), 0, held - 2 * ENTRY_COST);
    }

    #[test]
    fn entries_cannot_be_created_without_bound() {
        let (_tmp, mut pt, quota) = with_quota("quota-entries", 3 * ENTRY_COST);
        pt.mkdir("d", 0o755).unwrap();
        pt.create("f", 0o644).unwrap();
        pt.symlink("t", "l").unwrap();
        let full = |r: io::Result<()>| r.unwrap_err().raw_os_error() == Some(28);
        assert!(full(pt.create("g", 0o644)));
        assert!(full(pt.mkdir("e", 0o755)));
        assert!(full(pt.link("f", "h")));
        pt.rmdir("d").unwrap();
        pt.mkdir("e", 0o755).unwrap();
        // A failed create gives its charge back.
        pt.rmdir("e").unwrap();
        assert_eq!(pt.mkdir("f", 0o755).unwrap_err().raw_os_error(), Some(17));
        assert_eq!(quota.used(), 2 * ENTRY_COST);
    }

    #[test]
    fn the_host_free_space_check_runs_here() {
        // This filesystem has room: the guard must not refuse.
        let tmp = TempDir::new("low-space");
        assert!(!host_is_low_on_space(&tmp.0));
        assert!(!host_is_low_on_space(Path::new("/no/such/path")));
    }

    #[test]
    fn write_read_and_list_host_dir() {
        let tmp = TempDir::new("rw");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.create("f.txt", 0o644).unwrap();
        assert_eq!(pt.write_at("f.txt", 0, b"host data").unwrap(), 9);
        let mut buf = [0u8; 9];
        assert_eq!(pt.read_at("f.txt", 0, &mut buf).unwrap(), 9);
        assert_eq!(&buf, b"host data");

        // The file is really on the host.
        assert_eq!(fs::read(tmp.0.join("f.txt")).unwrap(), b"host data");

        pt.mkdir("sub", 0o755).unwrap();
        let names: Vec<_> = pt
            .readdir("")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert!(names.contains(&"f.txt".to_string()) && names.contains(&"sub".to_string()));
        assert_eq!(pt.stat("f.txt").unwrap().size, 9);
    }

    fn host_mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o7777
    }

    /// Issue #30: Linux checks permissions at `open`, so the descriptor that
    /// created a `0444` file writes to it (Go's module cache does this), even
    /// though the host refuses the unprivileged user nixvm runs as a second
    /// open of it for writing.
    #[test]
    fn a_file_created_read_only_is_written_through_its_descriptor() {
        let tmp = TempDir::new("ro-create");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.create("ro", 0o444).unwrap();
        assert_eq!(pt.write_at("ro", 0, b"hello").unwrap(), 5);
        assert_eq!(pt.write_at("ro", 5, b" world").unwrap(), 6);
        pt.truncate("ro", 5).unwrap();
        assert_eq!(fs::read(tmp.0.join("ro")).unwrap(), b"hello");
        assert_eq!(host_mode(&tmp.0.join("ro")), 0o444);
        assert_eq!(pt.stat("ro").unwrap().mode & 0o7777, 0o444);
    }

    /// A read-only file the descriptor didn't create (or whose kept
    /// descriptor is gone) is written as guest root writes it: the owner's
    /// write bit is lent for the host's `open`, and the mode is left as it was.
    #[test]
    fn an_existing_read_only_file_is_written_and_keeps_its_mode() {
        let tmp = TempDir::new("ro-existing");
        let mut pt = Passthrough::new(tmp.0.clone());
        // More files than are kept open, so the first ones are reopened.
        for i in 0..WRITERS + 4 {
            pt.create(&format!("f{i}"), 0o400).unwrap();
        }
        let host = tmp.0.join("pre");
        fs::write(&host, b"old contents").unwrap();
        fs::set_permissions(&host, fs::Permissions::from_mode(0o444)).unwrap();
        if fs::OpenOptions::new().write(true).open(&host).is_ok() {
            eprintln!("note: the host lets this user write a 0444 file (root?)");
        }
        pt.truncate("pre", 0).unwrap();
        assert_eq!(pt.write_at("pre", 0, b"new").unwrap(), 3);
        assert_eq!(fs::read(&host).unwrap(), b"new");
        assert_eq!(host_mode(&host), 0o444);
        for i in 0..WRITERS + 4 {
            let name = format!("f{i}");
            assert_eq!(pt.write_at(&name, 0, name.as_bytes()).unwrap(), name.len());
            let path = tmp.0.join(&name);
            assert_eq!(fs::read(&path).unwrap(), name.as_bytes());
            assert_eq!(host_mode(&path), 0o400);
        }
        assert!(pt.writers.0.len() <= WRITERS);
        // A kept descriptor follows the file, not the name: a new file at
        // the same path is the one written.
        pt.unlink("pre").unwrap();
        pt.create("pre", 0o644).unwrap();
        pt.write_at("pre", 0, b"fresh").unwrap();
        assert_eq!(fs::read(&host).unwrap(), b"fresh");
        pt.rename("f0", "f1").unwrap();
        pt.write_at("f1", 0, b"F0").unwrap();
        assert_eq!(fs::read(tmp.0.join("f1")).unwrap(), b"F0");
        // A directory isn't opened for writing, and keeps its mode.
        pt.mkdir("d", 0o555).unwrap();
        assert!(pt.write_at("d", 0, b"x").is_err());
        assert_eq!(host_mode(&tmp.0.join("d")), 0o555);
    }

    fn contents(pt: &mut Passthrough, rel: &str) -> Vec<u8> {
        let mut buf = vec![0; 64 << 10];
        let mut done = 0;
        loop {
            match pt.read_at(rel, done as u64, &mut buf[done..]).unwrap() {
                0 => break,
                n => done += n,
            }
        }
        buf.truncate(done);
        buf
    }

    /// A file or directory made in a host directory has one stamp for its
    /// three times, as on Linux: its mode isn't set a second time when the
    /// creation gave it, which moved the host's change time past the others
    /// by a clock tick now and then.
    #[test]
    fn a_new_entry_whose_mode_the_umask_left_alone_is_not_given_it_again() {
        fn changed(m: &fs::Metadata) -> (i64, i64) {
            (m.ctime(), m.ctime_nsec())
        }
        let tmp = TempDir::new("settle-mode");
        let file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(tmp.0.join("probe"))
            .unwrap();
        let had = file.metadata().unwrap();
        let mode = had.permissions().mode() & 0o7777;
        // Until the host stamps a file made now later than it did the probe,
        // so that a change to the probe would show.
        for i in 0.. {
            let other = tmp.0.join(format!("tick{i}"));
            fs::write(&other, b"").unwrap();
            let later = changed(&fs::metadata(&other).unwrap()) > changed(&had);
            fs::remove_file(&other).unwrap();
            if later {
                break;
            }
        }
        // The mode it has: nothing is changed. Another: the mode is.
        settle_mode(&file, mode).unwrap();
        assert_eq!(changed(&file.metadata().unwrap()), changed(&had));
        settle_mode(&file, mode ^ 0o040).unwrap();
        let now = file.metadata().unwrap();
        assert_eq!(now.permissions().mode() & 0o7777, mode ^ 0o040);
        assert!(changed(&now) > changed(&had));
        // And through the filesystem, where the umask takes no owner bits
        // (the probe's mode says so): hundreds of new entries, each with one
        // stamp for its modification and its change.
        if mode != 0o600 {
            return;
        }
        let mut pt = Passthrough::new(tmp.0.clone());
        for i in 0..256 {
            let (f, d) = (format!("f{i}"), format!("d{i}"));
            pt.create(&f, 0o600).unwrap();
            pt.mkdir(&d, 0o700).unwrap();
            for name in [f, d] {
                let m = fs::metadata(tmp.0.join(&name)).unwrap();
                assert_eq!(changed(&m), (m.mtime(), m.mtime_nsec()), "{name}");
                assert_eq!(
                    m.permissions().mode() & 0o777,
                    if m.is_dir() { 0o700 } else { 0o600 }
                );
            }
        }
    }

    /// Issue #34: a file created with no owner read bit (`0000`, `0200`: as
    /// `sed -i` creates its temporary file under `umask 0700`), or none at
    /// all, is written and read back through the descriptor that created
    /// it, truncated, and still after a `chmod 0000`; its mode stays exactly
    /// what was asked, on the host and for the guest.
    #[test]
    fn a_file_created_with_any_mode_is_read_and_written_through_its_descriptor() {
        let tmp = TempDir::new("any-mode");
        let mut pt = Passthrough::new(tmp.0.clone());
        let big: Vec<u8> = (0..9000u32).map(|i| i as u8).collect();
        for mode in [0o000, 0o200, 0o400, 0o444, 0o600, 0o100, 0o040] {
            let name = format!("f{mode:o}");
            pt.create(&name, mode).unwrap();
            assert_eq!(pt.write_at(&name, 0, b"hello").unwrap(), 5, "{mode:o}");
            assert_eq!(pt.write_at(&name, 0, &big).unwrap(), big.len(), "{mode:o}");
            assert_eq!(contents(&mut pt, &name), big, "{mode:o}");
            pt.truncate(&name, 100).unwrap();
            assert_eq!(contents(&mut pt, &name), &big[..100], "{mode:o}");
            assert_eq!(pt.stat(&name).unwrap().size, 100);
            assert_eq!(pt.stat(&name).unwrap().mode & 0o7777, mode, "{mode:o}");
            assert_eq!(host_mode(&tmp.0.join(&name)), mode, "{mode:o}");
            // `fchmod(fd, 0)` after the open changes nothing for it.
            pt.set_mode(&name, 0).unwrap();
            assert_eq!(pt.write_at(&name, 100, b"more").unwrap(), 4);
            assert_eq!(
                &contents(&mut pt, &name)[98..],
                &[98, 99, b'm', b'o', b'r', b'e']
            );
            assert_eq!(host_mode(&tmp.0.join(&name)), 0);
            assert!(pt.readdir("").unwrap().iter().any(|e| e.name == name));
        }
        assert!(pt.writers.0.len() <= WRITERS);
        // A file made readable and writable by no one after its open by
        // another descriptor, the kept ones all gone: lent the owner's bits
        // for the host's open, and its mode left as it was.
        pt.create("late", 0o644).unwrap();
        pt.write_at("late", 0, b"late").unwrap();
        pt.set_mode("late", 0).unwrap();
        pt.writers.0.clear();
        assert_eq!(contents(&mut pt, "late"), b"late");
        pt.writers.0.clear();
        assert_eq!(pt.write_at("late", 4, b"r").unwrap(), 1);
        pt.writers.0.clear();
        pt.truncate("late", 2).unwrap();
        assert_eq!(contents(&mut pt, "late"), b"la");
        assert_eq!(host_mode(&tmp.0.join("late")), 0);
        assert_eq!(pt.seek_data("late", 0, 2, true).unwrap(), 2);
    }

    /// A `chmod` never goes through a symlink at the final component, which
    /// the guest can put where a node it still holds open was (an `fchmod`
    /// on a directory it removed and replaced with a link to a host path):
    /// `EOPNOTSUPP`, as Linux refuses `lchmod`, and the host file outside the
    /// mount keeps its mode. A `0000` file and a directory still change.
    /// A read-only mapping doesn't lend a file the owner's read bit to read
    /// it: the host's `EACCES` stands, and its mode is never touched.
    #[test]
    fn a_read_only_mapping_lends_no_mode() {
        let tmp = TempDir::new("ro-lend");
        let host = tmp.0.join("f");
        fs::write(&host, b"data").unwrap();
        fs::set_permissions(&host, fs::Permissions::from_mode(0o200)).unwrap();
        if fs::File::open(&host).is_ok() {
            eprintln!("skipping: the host lets this user read a 0200 file (root?)");
            return;
        }
        let mut pt = Passthrough::read_only(tmp.0.clone());
        let err = pt.read_at("f", 0, &mut [0u8; 4]).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(13));
        assert_eq!(host_mode(&host), 0o200);
    }

    #[test]
    fn set_mode_never_follows_a_final_symlink() {
        let tmp = TempDir::new("chmod-link");
        let outside = TempDir::new("chmod-link-outside");
        let secret = outside.0.join("secret");
        fs::write(&secret, b"s").unwrap();
        fs::set_permissions(&secret, fs::Permissions::from_mode(0o600)).unwrap();
        std::os::unix::fs::symlink(&secret, tmp.0.join("l")).unwrap();
        let mut pt = Passthrough::new(tmp.0.clone());
        let err = pt.set_mode("l", 0o4777).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(95));
        assert_eq!(host_mode(&secret), 0o600);
        // A node made unreadable by its owner too.
        pt.create("f", 0o644).unwrap();
        pt.set_mode("f", 0).unwrap();
        assert_eq!(host_mode(&tmp.0.join("f")), 0);
        pt.set_mode("f", 0o640).unwrap();
        assert_eq!(host_mode(&tmp.0.join("f")), 0o640);
        pt.mkdir("d", 0o755).unwrap();
        pt.set_mode("d", 0o700).unwrap();
        assert_eq!(host_mode(&tmp.0.join("d")), 0o700);
        // mknod settles the mode the same way, and only on what it made.
        pt.mknod("p", 0o010_000 | 0o604).unwrap();
        assert_eq!(host_mode(&tmp.0.join("p")), 0o604);
    }

    /// Issue #34's library repro: `create` and `write_at` for each mode.
    #[test]
    fn issue_34_create_then_write_for_each_mode() {
        for mode in [0o000, 0o200, 0o400, 0o444] {
            let tmp = TempDir::new(&format!("i34-{mode:o}"));
            let mut p = Passthrough::new(tmp.0.clone());
            p.create("f", mode).unwrap();
            assert_eq!(p.write_at("f", 0, b"hello").unwrap(), 5, "{mode:o}");
        }
    }

    #[test]
    fn rejects_parent_escape() {
        let tmp = TempDir::new("esc");
        let mut pt = Passthrough::new(tmp.0.clone());
        assert!(pt.stat("../etc/passwd").is_none());
        assert!(pt.read_at("../../secret", 0, &mut [0u8; 1]).is_err());
    }

    #[test]
    fn read_only_denies_writes() {
        let tmp = TempDir::new("ro");
        fs::write(tmp.0.join("x"), b"hi").unwrap();
        let mut pt = Passthrough::read_only(tmp.0.clone());
        assert!(pt.write_at("x", 0, b"no").is_err());
        assert!(pt.create("new", 0o644).is_err());
        // reads still work
        let mut buf = [0u8; 2];
        assert_eq!(pt.read_at("x", 0, &mut buf).unwrap(), 2);
    }

    #[test]
    fn legit_file_resolves_and_reads() {
        let tmp = TempDir::new("legit");
        fs::write(tmp.0.join("real.txt"), b"hello world").unwrap();
        let mut pt = Passthrough::new(tmp.0.clone());
        let mut buf = [0u8; 11];
        assert_eq!(pt.read_at("real.txt", 0, &mut buf).unwrap(), 11);
        assert_eq!(&buf, b"hello world");
        assert_eq!(pt.stat("real.txt").unwrap().size, 11);
    }

    #[test]
    fn in_tree_relative_symlink_resolves() {
        let tmp = TempDir::new("intree");
        fs::write(tmp.0.join("target.txt"), b"symlinked data").unwrap();
        std::os::unix::fs::symlink("target.txt", tmp.0.join("link.txt")).unwrap();

        let mut pt = Passthrough::new(tmp.0.clone());
        let mut buf = [0u8; 14];
        assert_eq!(pt.read_at("link.txt", 0, &mut buf).unwrap(), 14);
        assert_eq!(&buf, b"symlinked data");

        // `stat` on the link itself reports a symlink (lstat semantics);
        // `readlink` returns the stored target text.
        assert_eq!(pt.stat("link.txt").unwrap().kind, NodeKind::Symlink);
        assert_eq!(pt.readlink("link.txt").unwrap(), "target.txt");
    }

    #[test]
    fn a_symlink_mid_path_is_followed_and_kept_confined() {
        let tmp = TempDir::new("mid-path");
        fs::create_dir(tmp.0.join("real")).unwrap();
        fs::write(tmp.0.join("real/f"), b"in tree").unwrap();
        fs::write(tmp.0.join("plain"), b"").unwrap();
        std::os::unix::fs::symlink("real", tmp.0.join("rel")).unwrap();
        std::os::unix::fs::symlink("/real", tmp.0.join("abs")).unwrap();
        std::os::unix::fs::symlink("/usr", tmp.0.join("sys")).unwrap();

        let mut pt = Passthrough::new(tmp.0.clone());
        let mut buf = [0u8; 7];
        assert_eq!(pt.read_at("rel/f", 0, &mut buf).unwrap(), 7);
        assert_eq!(&buf, b"in tree");
        pt.write_at("abs/f", 0, b"IN").unwrap();
        assert_eq!(fs::read(tmp.0.join("real/f")).unwrap(), b"IN tree");
        assert_eq!(pt.readdir("rel").unwrap().len(), 1);
        // Re-rooted under the mount: no `usr/bin/env` there (only `sys`).
        assert_eq!(
            pt.read_at("sys/bin/env", 0, &mut buf)
                .unwrap_err()
                .raw_os_error(),
            Some(2)
        );
        // A real non-directory mid-path is still ENOTDIR.
        assert_eq!(
            pt.read_at("plain/x", 0, &mut buf)
                .unwrap_err()
                .raw_os_error(),
            Some(20)
        );
    }

    #[test]
    fn absolute_symlink_target_is_not_followed_out_of_root() {
        let tmp = TempDir::new("abs-escape");
        std::os::unix::fs::symlink("/etc/passwd", tmp.0.join("evil")).unwrap();

        let mut pt = Passthrough::new(tmp.0.clone());
        // Confined resolution re-anchors an absolute symlink target under
        // the mount root, so "etc/passwd" is looked up *inside* the empty
        // temp root (where it doesn't exist), never the host's real
        // `/etc/passwd`.
        let mut buf = [0u8; 16];
        let err = pt.read_at("evil", 0, &mut buf).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(2)); // ENOENT under the root, not host /etc

        // Belt and suspenders: if it ever did somehow open something, it
        // must not be the real host file's contents.
        assert!(pt.read_at("evil", 0, &mut buf).is_err());
    }

    #[test]
    fn symlink_ascending_above_root_does_not_escape() {
        let tmp = TempDir::new("ascend-escape");
        // Many levels of ".." followed by a real host path — if resolution
        // let a symlink target's ".." walk above the dirfd stack's root
        // frame, this would read the host's real /etc/passwd.
        std::os::unix::fs::symlink("../../../../../../../../../../etc/passwd", tmp.0.join("up"))
            .unwrap();

        let mut pt = Passthrough::new(tmp.0.clone());
        let mut buf = [0u8; 16];
        let err = pt.read_at("up", 0, &mut buf).unwrap_err();
        // ".." is clamped at the root frame, so this resolves to
        // "etc/passwd" *inside* the temp root, which doesn't exist.
        assert_eq!(err.raw_os_error(), Some(2)); // ENOENT under the root

        // A bare "../.." with nothing past it also must not escape (it
        // clamps to the root itself, which has no filename component).
        std::os::unix::fs::symlink("../..", tmp.0.join("up2")).unwrap();
        assert!(pt.read_at("up2", 0, &mut buf).is_err());
    }

    #[test]
    fn dotdot_ascending_above_root_is_rejected() {
        let tmp = TempDir::new("dotdot");
        let mut pt = Passthrough::new(tmp.0.clone());
        assert!(pt.stat("../etc/passwd").is_none());
        assert!(pt.read_at("../../secret", 0, &mut [0u8; 1]).is_err());
        assert!(pt.stat("sub/../../escape").is_none());
    }

    /// A FIFO in the shared directory never blocks the VM: stat, read,
    /// write, truncate-create and unlink all return at once (opening a FIFO
    /// without O_NONBLOCK waits for the other end, forever here).
    #[test]
    fn a_host_fifo_never_blocks() {
        let tmp = TempDir::new("fifo");
        let root = tmp.0.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut pt = Passthrough::new(root);
            pt.mknod("f", 0o010_644).unwrap(); // S_IFIFO
            assert_eq!(pt.stat("f").unwrap().kind, NodeKind::Fifo);
            let mut buf = [0u8; 4];
            let _ = pt.read_at("f", 0, &mut buf);
            let _ = pt.write_at("f", 0, b"x");
            let _ = pt.create("f", 0o644);
            pt.unlink("f").unwrap();
            assert!(pt.stat("f").is_none());
            tx.send(()).unwrap();
        });
        rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("a FIFO operation blocked");
    }

    #[test]
    fn unlink_rmdir_rename_and_symlink_roundtrip() {
        let tmp = TempDir::new("ops");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.create("a.txt", 0o644).unwrap();
        pt.write_at("a.txt", 0, b"x").unwrap();
        pt.rename("a.txt", "b.txt").unwrap();
        assert!(pt.stat("a.txt").is_none());
        assert_eq!(pt.stat("b.txt").unwrap().size, 1);

        pt.mkdir("d", 0o755).unwrap();
        pt.rmdir("d").unwrap();
        assert!(pt.stat("d").is_none());

        pt.symlink("b.txt", "c.txt").unwrap();
        assert_eq!(pt.readlink("c.txt").unwrap(), "b.txt");
        pt.unlink("c.txt").unwrap();
        assert!(pt.stat("c.txt").is_none());
        assert!(pt.stat("b.txt").is_some());
    }

    #[test]
    fn link_makes_a_real_hard_link() {
        let tmp = TempDir::new("link");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.create("orig", 0o644).unwrap();
        pt.write_at("orig", 0, b"data").unwrap();
        pt.link("orig", "hard").unwrap();
        // Same inode, nlink == 2 (a real hard link, not a copy).
        let a = pt.stat("orig").unwrap();
        let b = pt.stat("hard").unwrap();
        assert_eq!(a.inode, b.inode, "shared inode");
        assert_eq!(a.nlink, 2, "st_nlink reflects the extra link");
        // Write-through: a write via one link is visible via the other.
        pt.write_at("hard", 0, b"XXXX").unwrap();
        let mut buf = [0u8; 4];
        pt.read_at("orig", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"XXXX");
        // Linking onto an existing name fails EEXIST; a missing source ENOENT.
        assert_eq!(
            pt.link("orig", "hard").unwrap_err().raw_os_error(),
            Some(17)
        );
        assert_eq!(pt.link("nope", "x").unwrap_err().raw_os_error(), Some(2));
    }

    #[test]
    fn readlink_on_non_symlink_and_root_is_einval() {
        let tmp = TempDir::new("readlink");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.create("file", 0o644).unwrap();
        pt.mkdir("dir", 0o755).unwrap();
        // A regular file, a directory, and the mount root are all "not a
        // symbolic link" → EINVAL (22), never EISDIR — glibc's realpath
        // readlinks every path prefix and treats a non-EINVAL error as fatal.
        for p in ["file", "dir", "", "/"] {
            let e = pt.readlink(p).unwrap_err();
            assert_eq!(
                e.raw_os_error(),
                Some(22),
                "readlink({p:?}) should be EINVAL"
            );
        }
    }

    #[test]
    fn full_rw_roundtrip_create_write_read_stat_truncate_unlink() {
        let tmp = TempDir::new("full-rw");
        let mut pt = Passthrough::new(tmp.0.clone());

        pt.create("f.txt", 0o640).unwrap();
        assert_eq!(pt.stat("f.txt").unwrap().size, 0);
        assert_eq!(pt.stat("f.txt").unwrap().mode & 0o777, 0o640);

        assert_eq!(pt.write_at("f.txt", 0, b"hello world").unwrap(), 11);
        let mut buf = [0u8; 11];
        assert_eq!(pt.read_at("f.txt", 0, &mut buf).unwrap(), 11);
        assert_eq!(&buf, b"hello world");
        let attrs = pt.stat("f.txt").unwrap();
        assert_eq!(attrs.size, 11);
        assert_eq!(attrs.kind, NodeKind::File);

        pt.truncate("f.txt", 5).unwrap();
        assert_eq!(pt.stat("f.txt").unwrap().size, 5);
        let mut buf5 = [0u8; 5];
        assert_eq!(pt.read_at("f.txt", 0, &mut buf5).unwrap(), 5);
        assert_eq!(&buf5, b"hello");

        pt.unlink("f.txt").unwrap();
        assert!(pt.stat("f.txt").is_none());

        // The host reflects every step directly.
        assert!(!tmp.0.join("f.txt").exists());
    }

    #[test]
    fn truncate_shrinks_and_grows() {
        let tmp = TempDir::new("trunc");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.create("g.txt", 0o644).unwrap();
        pt.write_at("g.txt", 0, b"abcdefghij").unwrap();
        assert_eq!(pt.stat("g.txt").unwrap().size, 10);

        // Shrink.
        pt.truncate("g.txt", 4).unwrap();
        assert_eq!(pt.stat("g.txt").unwrap().size, 4);
        let mut buf = [0u8; 4];
        assert_eq!(pt.read_at("g.txt", 0, &mut buf).unwrap(), 4);
        assert_eq!(&buf, b"abcd");

        // Grow: the extension must read back as zero bytes (a hole), and
        // the host file must really be that long.
        pt.truncate("g.txt", 10).unwrap();
        assert_eq!(pt.stat("g.txt").unwrap().size, 10);
        let mut tail = [0xffu8; 6];
        assert_eq!(pt.read_at("g.txt", 4, &mut tail).unwrap(), 6);
        assert_eq!(&tail, &[0u8; 6]);
        assert_eq!(fs::metadata(tmp.0.join("g.txt")).unwrap().len(), 10);
    }

    #[test]
    fn write_at_offset_beyond_eof_extends_file() {
        let tmp = TempDir::new("write-extend");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.create("h.txt", 0o644).unwrap();
        pt.write_at("h.txt", 0, b"abc").unwrap();
        assert_eq!(pt.write_at("h.txt", 8, b"xyz").unwrap(), 3);
        assert_eq!(pt.stat("h.txt").unwrap().size, 11);
        let mut buf = [0u8; 11];
        assert_eq!(pt.read_at("h.txt", 0, &mut buf).unwrap(), 11);
        assert_eq!(&buf[..3], b"abc");
        assert_eq!(&buf[3..8], &[0u8; 5]);
        assert_eq!(&buf[8..], b"xyz");
    }

    #[test]
    fn truncate_on_directory_fails_eisdir() {
        let tmp = TempDir::new("trunc-dir");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.mkdir("d", 0o755).unwrap();
        let err = pt.truncate("d", 0).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(21)); // EISDIR
    }

    #[test]
    fn read_only_rejects_all_mutators_with_erofs() {
        let tmp = TempDir::new("ro-full");
        fs::write(tmp.0.join("x"), b"hi").unwrap();
        fs::create_dir(tmp.0.join("d")).unwrap();
        let mut pt = Passthrough::read_only(tmp.0.clone());

        assert_eq!(
            pt.create("new.txt", 0o644).unwrap_err().raw_os_error(),
            Some(30) // EROFS
        );
        assert_eq!(
            pt.write_at("x", 0, b"no").unwrap_err().raw_os_error(),
            Some(30)
        );
        assert_eq!(pt.truncate("x", 0).unwrap_err().raw_os_error(), Some(30));
        assert_eq!(pt.unlink("x").unwrap_err().raw_os_error(), Some(30));
        assert_eq!(pt.rmdir("d").unwrap_err().raw_os_error(), Some(30));
        assert_eq!(pt.mkdir("d2", 0o755).unwrap_err().raw_os_error(), Some(30));
        assert_eq!(
            pt.symlink("x", "link").unwrap_err().raw_os_error(),
            Some(30)
        );
        assert_eq!(pt.rename("x", "y").unwrap_err().raw_os_error(), Some(30));

        // Nothing was actually touched on the host.
        assert_eq!(fs::read(tmp.0.join("x")).unwrap(), b"hi");
        assert!(tmp.0.join("d").is_dir());

        // Reads still work.
        let mut buf = [0u8; 2];
        assert_eq!(pt.read_at("x", 0, &mut buf).unwrap(), 2);
        assert_eq!(pt.stat("x").unwrap().size, 2);
    }

    #[test]
    fn rmdir_nonempty_fails_enotempty() {
        let tmp = TempDir::new("rmdir-nonempty");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.mkdir("d", 0o755).unwrap();
        pt.create("d/child.txt", 0o644).unwrap();

        let err = pt.rmdir("d").unwrap_err();
        assert_eq!(err.raw_os_error(), Some(39)); // ENOTEMPTY (host-normalized to the Linux value)

        // Still there, still a dir with its child.
        assert_eq!(pt.stat("d").unwrap().kind, NodeKind::Dir);
        assert!(pt.stat("d/child.txt").is_some());

        // Emptying it makes rmdir succeed.
        pt.unlink("d/child.txt").unwrap();
        pt.rmdir("d").unwrap();
        assert!(pt.stat("d").is_none());
    }

    #[test]
    fn times_are_the_hosts_to_the_nanosecond_both_ways() {
        use std::os::unix::fs::MetadataExt;
        let tmp = TempDir::new("times");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.create("f", 0o644).unwrap();
        let made = pt.stat("f").unwrap();
        // (Its mode is set after it is made, which the host may stamp
        // later than its contents.)
        assert!(made.ctime >= made.mtime);
        let at = |sec, nsec| SetTime::Set { sec, nsec };
        pt.set_times("f", at(1_000, 123_456_789), at(2_000, 987_654_321))
            .unwrap();
        // The guest sees what it set, and so does the host.
        let a = pt.stat("f").unwrap();
        assert_eq!(a.atime, Time::new(1_000, 123_456_789));
        assert_eq!(a.mtime, Time::new(2_000, 987_654_321));
        assert!(a.ctime >= made.ctime, "setting times is a status change");
        let m = fs::metadata(tmp.0.join("f")).unwrap();
        assert_eq!((m.atime(), m.atime_nsec()), (1_000, 123_456_789));
        assert_eq!((m.mtime(), m.mtime_nsec()), (2_000, 987_654_321));
        assert_eq!(a.ctime, Time::new(m.ctime(), m.ctime_nsec() as u32));
        // The birth time is the host's, where its filesystem has one. On
        // Linux it doesn't move with the others; macOS moves it back to a
        // modification time set before it (HFS+ and APFS both), which is
        // what the guest is shown too.
        if let Some(born) = a.btime {
            if cfg!(target_os = "macos") {
                assert_eq!(born, Time::new(2_000, 987_654_321));
            } else {
                assert_eq!(Some(born), made.btime);
            }
            assert!(born <= made.ctime);
        }
        // One field left alone, the other set to now.
        pt.set_times("f", SetTime::Omit, SetTime::Now).unwrap();
        let b = pt.stat("f").unwrap();
        assert_eq!(b.atime, a.atime);
        assert!(b.mtime > a.mtime);
        // A nanosecond count that isn't one is refused, as the host's
        // `utimensat` would.
        let bad = pt.set_times("f", at(1, 1_000_000_000), SetTime::Omit);
        assert_eq!(bad.unwrap_err().raw_os_error(), Some(22));
    }

    /// Inode flags go to the host, which decides; where its filesystem keeps
    /// none (or this isn't a Linux host) there are none to read.
    #[test]
    #[cfg(any(target_os = "linux", nixvm_linux))]
    fn inode_flags_are_the_hosts() {
        use crate::fs::flags;
        let tmp = TempDir::new("flags");
        let mut pt = Passthrough::new(tmp.0.clone()).protect(["kept"]);
        pt.create("f", 0o644).unwrap();
        pt.create("kept", 0o644).unwrap_err();
        fs::write(tmp.0.join("kept"), b"x").unwrap();
        pt.symlink("f", "link").unwrap();
        pt.mknod("fifo", 0o010_644).unwrap();
        let before = match pt.get_flags("f") {
            Ok(flags) => flags,
            // ENOTTY, EOPNOTSUPP: this host's temporary directory keeps none.
            Err(e) if matches!(e.raw_os_error(), Some(25 | 95)) => {
                eprintln!("skipping: no inode flags on {}", tmp.0.display());
                return;
            }
            Err(e) => panic!("{e}"),
        };
        assert_eq!(before & (flags::IMMUTABLE | flags::APPEND), 0);
        // What its owner may set is set on the host, and read back from it.
        pt.set_flags("f", before | flags::NODUMP, None).unwrap();
        assert_eq!(pt.get_flags("f").unwrap(), before | flags::NODUMP);
        assert_eq!(pt.get_flags("link").unwrap(), before | flags::NODUMP);
        pt.set_flags("f", before, None).unwrap();
        // A directory has them; a FIFO doesn't (the request would be its
        // driver's on a device), and nothing is asked of it.
        pt.get_flags("").unwrap();
        assert_eq!(pt.get_flags("fifo").unwrap_err().raw_os_error(), Some(25));
        assert_eq!(
            pt.set_flags("fifo", flags::NODUMP, None)
                .unwrap_err()
                .raw_os_error(),
            Some(25)
        );
        // Immutable is the host's to refuse: the user the tests run as may
        // not set it (unless it holds CAP_LINUX_IMMUTABLE, when it may also
        // clear it).
        match pt.set_flags("f", before | flags::IMMUTABLE, None) {
            Err(e) => assert_eq!(e.raw_os_error(), Some(1)),
            Ok(()) => pt.set_flags("f", before, None).unwrap(),
        }
        // A protected path's flags don't change, through a link either.
        pt.unlink("link").unwrap();
        pt.symlink("kept", "link").unwrap();
        for name in ["kept", "link"] {
            assert!(
                pt.set_flags(name, before | flags::NODUMP, None).is_err(),
                "{name}"
            );
        }
        assert_eq!(pt.get_flags("kept").unwrap(), before);
        // Nor anything's on a read-only mapping.
        let mut ro = Passthrough::read_only(tmp.0.clone());
        assert_eq!(ro.get_flags("f").unwrap(), before);
        let refused = ro.set_flags("f", before | flags::NODUMP, None);
        assert_eq!(refused.unwrap_err().raw_os_error(), Some(30));
    }

    #[test]
    fn unlink_on_directory_fails_eisdir() {
        let tmp = TempDir::new("unlink-dir");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.mkdir("d", 0o755).unwrap();

        let err = pt.unlink("d").unwrap_err();
        assert_eq!(err.raw_os_error(), Some(21)); // EISDIR (normalized; host may report EPERM)

        // Still there.
        assert_eq!(pt.stat("d").unwrap().kind, NodeKind::Dir);

        // A symlink *to* a directory is a different node — unlinking it
        // removes the link, not the target, and must still succeed.
        pt.symlink("d", "link_to_d").unwrap();
        pt.unlink("link_to_d").unwrap();
        assert!(pt.stat("link_to_d").is_none());
        assert!(pt.stat("d").is_some());
    }

    #[test]
    fn mkdir_existing_path_fails_eexist() {
        let tmp = TempDir::new("mkdir-eexist");
        let mut pt = Passthrough::new(tmp.0.clone());
        pt.mkdir("d", 0o755).unwrap();
        let err = pt.mkdir("d", 0o755).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(17)); // EEXIST
    }

    #[test]
    fn absolute_symlink_escape_is_not_followed_on_write_or_truncate() {
        let tmp = TempDir::new("write-escape");
        std::os::unix::fs::symlink("/etc/passwd", tmp.0.join("evil")).unwrap();
        let mut pt = Passthrough::new(tmp.0.clone());

        // Confined resolution re-anchors "/etc/passwd" under the mount
        // root, so it's looked up inside the (otherwise empty) temp root,
        // where it doesn't exist — never the host's real /etc/passwd.
        let err = pt.write_at("evil", 0, b"pwned").unwrap_err();
        assert_eq!(err.raw_os_error(), Some(2)); // ENOENT under the root
        let err = pt.truncate("evil", 0).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(2));

        // The real host file must be untouched.
        assert_ne!(fs::read_to_string("/etc/passwd").unwrap().len(), 0);
    }

    #[test]
    fn ascending_symlink_escape_is_not_followed_on_write_or_truncate() {
        let tmp = TempDir::new("write-ascend-escape");
        std::os::unix::fs::symlink("../../../../../../../../../../etc/passwd", tmp.0.join("up"))
            .unwrap();
        let mut pt = Passthrough::new(tmp.0.clone());

        let err = pt.write_at("up", 0, b"pwned").unwrap_err();
        assert_eq!(err.raw_os_error(), Some(2)); // resolves under the root, not host /etc
        let err = pt.truncate("up", 0).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(2));
    }

    /// A tree for the [`Walks`] tests: `a/b/f`, `a/b/up -> ../../top`,
    /// `a/b/abs -> /top`, `a/b/out -> ../../../../..<outside>`, `top`.
    fn walk_tree(tag: &str) -> (TempDir, TempDir) {
        let tmp = TempDir::new(tag);
        let outside = TempDir::new(&format!("{tag}-outside"));
        fs::write(outside.0.join("secret"), b"SECRET").unwrap();
        fs::create_dir_all(tmp.0.join("a/b")).unwrap();
        fs::write(tmp.0.join("a/b/f"), b"in a/b").unwrap();
        fs::write(tmp.0.join("top"), b"at top").unwrap();
        std::os::unix::fs::symlink("../../top", tmp.0.join("a/b/up")).unwrap();
        std::os::unix::fs::symlink("/top", tmp.0.join("a/b/abs")).unwrap();
        let out = format!("../../../../../../../../..{}", outside.0.display());
        std::os::unix::fs::symlink(out, tmp.0.join("a/b/out")).unwrap();
        (tmp, outside)
    }

    fn read_all(pt: &mut Passthrough, rel: &str) -> io::Result<Vec<u8>> {
        let mut buf = [0u8; 64];
        let n = pt.read_at(rel, 0, &mut buf)?;
        Ok(buf[..n].to_vec())
    }

    #[test]
    fn an_unchanging_mapping_walks_on_from_the_directories_it_kept() {
        let (tmp, outside) = walk_tree("walks-kept");
        let mut pt = Passthrough::read_only(tmp.0.clone()).unchanging(|_, _| true);
        assert_eq!(read_all(&mut pt, "a/b/f").unwrap(), b"in a/b");
        {
            let walks = pt.walks();
            assert!(walks.root.is_some());
            let mut kept: Vec<_> = walks.dirs.keys().cloned().collect();
            kept.sort();
            assert_eq!(kept, ["a", "a/b"]);
        }
        // From the kept `a/b`: a `..` uncovers the frames above it, opened
        // again by name; nothing gets out of the mount.
        assert_eq!(read_all(&mut pt, "a/b/up").unwrap(), b"at top");
        assert_eq!(read_all(&mut pt, "a/b/abs").unwrap(), b"at top");
        assert_eq!(
            read_all(&mut pt, "a/b/out/secret")
                .unwrap_err()
                .raw_os_error(),
            Some(2)
        );
        // Below a kept directory each name is still opened `O_NOFOLLOW`: a
        // symlink put there (which an unchanging tree never gets) is
        // followed by the walk, confined, not by the host.
        let outside = outside.0.display().to_string();
        std::os::unix::fs::symlink(&outside, tmp.0.join("a/b/late")).unwrap();
        assert_eq!(
            read_all(&mut pt, "a/b/late/secret")
                .unwrap_err()
                .raw_os_error(),
            Some(2)
        );
        // It's one snapshot: a kept directory renamed away still serves.
        fs::rename(tmp.0.join("a"), tmp.0.join("gone")).unwrap();
        assert_eq!(read_all(&mut pt, "a/b/f").unwrap(), b"in a/b");
        assert!(pt.readdir("a/b").is_ok());
    }

    /// Two mappings of one tree (two VMs of one process on the same root)
    /// read an unchanging file through one descriptor, which closes with
    /// the last of them; a file replaced meanwhile is another file.
    #[test]
    fn mappings_of_one_tree_share_an_unchanging_files_descriptor() {
        use std::os::unix::io::AsRawFd as _;
        let (tmp, _outside) = walk_tree("walks-shared");
        let mut one = Passthrough::read_only(tmp.0.clone()).unchanging(|_, _| true);
        let mut two = Passthrough::read_only(tmp.0.clone()).unchanging(|_, _| true);
        let a = one.unchanging_file("a/b/f").unwrap();
        let b = two.unchanging_file("a/b/f").unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(read_all(&mut two, "a/b/f").unwrap(), b"in a/b");
        // The one descriptor outlives the mapping that opened it.
        let fd = a.file.as_raw_fd();
        drop(one);
        assert_eq!(b.file.as_raw_fd(), fd);
        let mut page = [0u8; 6];
        assert_eq!(b.read_at(0, &mut page).unwrap(), 6);
        assert_eq!(&page, b"in a/b");
        // Replaced (a new inode at the name): a mapping made now reads the
        // new file, the old mapping the one it opened.
        fs::write(tmp.0.join("a/b/f.new"), b"newer!").unwrap();
        fs::rename(tmp.0.join("a/b/f.new"), tmp.0.join("a/b/f")).unwrap();
        let mut three = Passthrough::read_only(tmp.0.clone()).unchanging(|_, _| true);
        let c = three.unchanging_file("a/b/f").unwrap();
        assert!(!Arc::ptr_eq(&b, &c));
        assert_eq!(read_all(&mut three, "a/b/f").unwrap(), b"newer!");
        assert_eq!(read_all(&mut two, "a/b/f").unwrap(), b"in a/b");
        // Closed with its last user, and forgotten.
        let key = (fs::metadata(tmp.0.join("a/b/f")).unwrap().dev(), a.inode);
        drop((a, b, two));
        let open = OPEN_UNCHANGING.lock().unwrap();
        assert!(open.get(&key).is_none_or(|f| f.strong_count() == 0));
    }

    #[test]
    fn only_an_unchanging_mapping_keeps_directories() {
        let (tmp, _outside) = walk_tree("walks-none");
        for (rw, mut pt) in [
            (
                true,
                Passthrough::new(tmp.0.clone()).unchanging(|_, _| true),
            ),
            (false, Passthrough::read_only(tmp.0.clone())),
        ] {
            assert_eq!(read_all(&mut pt, "a/b/f").unwrap(), b"in a/b");
            assert!(pt.stat("a/b/f").is_some());
            {
                let walks = pt.walks();
                assert!(walks.root.is_none() && walks.dirs.is_empty() && walks.names.is_empty());
            }
            // A directory renamed away is gone for the next walk.
            fs::rename(tmp.0.join("a"), tmp.0.join("gone")).unwrap();
            assert_eq!(
                read_all(&mut pt, "a/b/f").unwrap_err().raw_os_error(),
                Some(2),
                "rw {rw}"
            );
            fs::rename(tmp.0.join("gone"), tmp.0.join("a")).unwrap();
        }
        // Nor what the function refuses (nor what's under it).
        let mut pt = Passthrough::read_only(tmp.0.clone())
            .unchanging(|path, _| path.first().is_none_or(|n| n != "a"));
        assert_eq!(read_all(&mut pt, "a/b/f").unwrap(), b"in a/b");
        assert!(pt.walks().dirs.is_empty());
        fs::rename(tmp.0.join("a"), tmp.0.join("gone")).unwrap();
        assert_eq!(
            read_all(&mut pt, "a/b/f").unwrap_err().raw_os_error(),
            Some(2)
        );
    }

    #[test]
    fn kept_names_and_misses_are_walked_through_without_the_host() {
        let tmp = TempDir::new("walks-names");
        fs::create_dir_all(tmp.0.join("v1/lib")).unwrap();
        fs::write(tmp.0.join("v1/lib/x"), b"v1").unwrap();
        std::os::unix::fs::symlink("v1", tmp.0.join("cur")).unwrap();
        let mut pt = Passthrough::read_only(tmp.0.clone()).unchanging(|_, _| true);
        assert_eq!(read_all(&mut pt, "cur/lib/x").unwrap(), b"v1");
        assert!(pt.stat("cur/nope/x").is_none());
        {
            let walks = pt.walks();
            assert_eq!(walks.names.get("cur"), Some(&Some("v1".to_string())));
            assert_eq!(walks.names.get("v1/nope"), Some(&None));
        }
        // Repointed and filled in on the host: the walk goes where it did.
        fs::create_dir_all(tmp.0.join("v2/lib")).unwrap();
        fs::write(tmp.0.join("v2/lib/y"), b"v2").unwrap();
        fs::write(tmp.0.join("v1/lib/y"), b"v1").unwrap();
        fs::remove_file(tmp.0.join("cur")).unwrap();
        std::os::unix::fs::symlink("v2", tmp.0.join("cur")).unwrap();
        fs::create_dir_all(tmp.0.join("v1/nope")).unwrap();
        fs::write(tmp.0.join("v1/nope/z"), b"").unwrap();
        assert_eq!(read_all(&mut pt, "cur/lib/y").unwrap(), b"v1");
        assert_eq!(
            read_all(&mut pt, "cur/nope/z").unwrap_err().raw_os_error(),
            Some(2)
        );
    }

    #[test]
    fn kept_directories_are_bounded_and_closed_with_the_mapping() {
        let tmp = TempDir::new("walks-bound");
        for i in 0..WALK_DIRS + 10 {
            fs::create_dir_all(tmp.0.join(format!("d{i}"))).unwrap();
            fs::write(tmp.0.join(format!("d{i}/f")), b"x").unwrap();
        }
        let mut pt = Passthrough::read_only(tmp.0.clone()).unchanging(|_, _| true);
        for i in 0..WALK_DIRS + 10 {
            assert!(pt.stat(&format!("d{i}/f")).is_some());
            // The first stays the most recently used.
            assert!(pt.stat(&format!("d0/f{i}")).is_none());
        }
        let walks = pt.walks();
        assert_eq!(walks.dirs.len(), WALK_DIRS);
        assert!(walks.dirs.contains_key("d0"), "recently used, kept");
        assert!(
            !walks.dirs.contains_key("d1"),
            "least recently used, closed"
        );
        let kept: Vec<_> = walks
            .dirs
            .values()
            .map(|(fd, _)| Arc::downgrade(fd))
            .chain(walks.root.iter().map(Arc::downgrade))
            .collect();
        drop(walks);
        drop(pt);
        assert!(kept.iter().all(|fd| fd.upgrade().is_none()), "closed");
    }
}
