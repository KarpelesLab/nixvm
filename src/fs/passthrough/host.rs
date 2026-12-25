//! The host calls behind [`super`]'s confined resolution: the dirfd-relative
//! `*at(2)` family, directory listing by fd, `lseek` (for finding holes), and
//! `statvfs`.
//!
//! `std` exposes none of these. They all go through [`oscall`], the same code
//! on every host: raw system calls on a Linux-ABI host (glibc, musl, or the
//! libc-free fullrust target), libSystem on macOS.
//!
//! Each returns the host's own errno on failure (not yet normalized to Linux's —
//! callers compare some against the host's `sys::ELOOP` first).

use std::ffi::{CStr, c_int};
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};

use oscall::fs::{self as ofs, unix as ounix};
use oscall::{AsHandle, BorrowedHandle};

use super::super::SetTime;
use super::sys;

/// What `statvfs` reports, in the units [`super::host_space`] needs: bytes
/// and inodes.
#[derive(Debug, Clone, Copy)]
pub struct VfsStat {
    pub total: u64,
    pub avail: u64,
    pub files: u64,
    pub favail: u64,
}

/// `fd` as the directory handle `oscall`'s `*_at` calls take.
///
/// Every caller passes a descriptor it holds open (an `OwnedFd` of its own)
/// for the whole call, which is all the borrow is used for.
fn at<'a>(fd: RawFd) -> BorrowedHandle<'a> {
    // SAFETY: as above: open for the one call the borrow is made for, and
    // never closed through it.
    unsafe { BorrowedHandle::borrow_raw(fd) }
}

/// `unlinkat(2)`: a directory with `AT_REMOVEDIR`, anything else without.
pub fn unlinkat(dirfd: RawFd, path: &CStr, flags: c_int) -> io::Result<()> {
    if flags & sys::AT_REMOVEDIR != 0 {
        ofs::remove_dir_at(at(dirfd), path)?;
    } else {
        ofs::remove_file_at(at(dirfd), path)?;
    }
    Ok(())
}

pub fn mkdirat(dirfd: RawFd, path: &CStr, mode: u32) -> io::Result<()> {
    Ok(ofs::create_dir_at_with_mode(at(dirfd), path, mode)?)
}

pub fn symlinkat(target: &CStr, dirfd: RawFd, path: &CStr) -> io::Result<()> {
    Ok(ofs::symlink_at(target, at(dirfd), path)?)
}

pub fn renameat(olddir: RawFd, old: &CStr, newdir: RawFd, new: &CStr) -> io::Result<()> {
    Ok(ofs::rename_at(at(olddir), old, at(newdir), new)?)
}

/// `linkat(2)` without `AT_SYMLINK_FOLLOW`: a symlink is linked itself.
pub fn linkat(olddir: RawFd, old: &CStr, newdir: RawFd, new: &CStr) -> io::Result<()> {
    Ok(ofs::hard_link_at(at(olddir), old, at(newdir), new)?)
}

/// `readlinkat(2)`: `EINVAL` if `path` isn't a symlink. A target that fills
/// `buf` whole may have been cut, and fails rather than come back truncated.
pub fn readlinkat(dirfd: RawFd, path: &CStr, buf: &mut [u8]) -> io::Result<usize> {
    Ok(ofs::read_link_at(at(dirfd), path, buf)?)
}

/// `EOPNOTSUPP` as the host numbers it: what Linux's `fchmodat2` with
/// `AT_SYMLINK_NOFOLLOW` answers for a symlink, which has no mode to change.
#[cfg(not(target_os = "macos"))]
const EOPNOTSUPP: i32 = 95;
#[cfg(target_os = "macos")]
const EOPNOTSUPP: i32 = 102;

/// The permission bits of `path` itself set to `mode`, never through a final
/// symlink: a symlink there (one the guest swapped in since the confined walk
/// looked, say) is refused with `EOPNOTSUPP`, as Linux refuses `lchmod`,
/// rather than followed out of the mount.
///
/// On a Linux-ABI host the node is opened `O_PATH | O_NOFOLLOW` (only search
/// permission on `dirfd` is needed, so a `0000` file too) and changed through
/// that descriptor, which names the node checked and no other.
#[cfg(not(target_os = "macos"))]
pub fn chmod_nofollow(dirfd: RawFd, path: &CStr, mode: u32) -> io::Result<()> {
    let fd = openat(dirfd, path, sys::O_PATH | sys::O_NOFOLLOW, 0)?;
    if node_of(fd.as_raw_fd())?.is_symlink() {
        return Err(io::Error::from_raw_os_error(EOPNOTSUPP));
    }
    Ok(ofs::set_handle_permissions(
        at(fd.as_raw_fd()),
        ofs::Permissions::from_mode(mode),
    )?)
}

/// As on Linux (above), by macOS's own `fchmodat` with `AT_SYMLINK_NOFOLLOW`,
/// which never follows a final symlink (it would change the link's own mode;
/// one found there beforehand is refused). `oscall` has no such call, and
/// macOS no `O_PATH` to open a `0000` file by.
#[cfg(target_os = "macos")]
pub fn chmod_nofollow(dirfd: RawFd, path: &CStr, mode: u32) -> io::Result<()> {
    unsafe extern "C" {
        fn fchmodat(dirfd: c_int, path: *const std::ffi::c_char, mode: u16, flags: c_int) -> c_int;
    }
    if node_at(dirfd, path)?.is_symlink() {
        return Err(io::Error::from_raw_os_error(EOPNOTSUPP));
    }
    // SAFETY: `path` is NUL-terminated and outlives the call; `dirfd` is
    // open for it (see `at`).
    let r = unsafe { fchmodat(dirfd, path.as_ptr(), mode as u16, sys::AT_SYMLINK_NOFOLLOW) };
    if r < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// `fchownat(2)`: `u32::MAX` leaves that id unchanged, and
/// `AT_SYMLINK_NOFOLLOW` in `flags` changes a final symlink itself.
pub fn fchownat(dirfd: RawFd, path: &CStr, uid: u32, gid: u32, flags: c_int) -> io::Result<()> {
    let id = |v: u32| (v != u32::MAX).then_some(v);
    if flags & sys::AT_SYMLINK_NOFOLLOW != 0 {
        ounix::lchown_at(at(dirfd), path, id(uid), id(gid))?;
    } else {
        ounix::chown_at(at(dirfd), path, id(uid), id(gid))?;
    }
    Ok(())
}

/// A directory being listed, which keeps its descriptor open for per-entry
/// lookups after: `openat`/`fstat` on it don't touch the listing's cursor.
#[derive(Debug)]
pub struct DirHandle(ofs::Dir);

impl AsRawFd for DirHandle {
    fn as_raw_fd(&self) -> RawFd {
        self.0.as_handle().as_raw()
    }
}

/// The names in the directory open on `fd` (`.` and `..` left out), with a
/// handle that keeps the descriptor open for per-entry lookups after.
///
/// Only a failure to read the first entries fails the call; a later one ends
/// the listing there.
pub fn read_dir(fd: OwnedFd) -> io::Result<(DirHandle, Vec<Vec<u8>>)> {
    let mut dir = ofs::Dir::from_handle(fd.into());
    let mut names = Vec::new();
    loop {
        match dir.next() {
            Ok(Some(entry)) => names.push(entry.name().to_vec()),
            Err(err) if names.is_empty() => return Err(err.into()),
            // The end, or a failure past the first entries.
            Ok(None) | Err(_) => break,
        }
    }
    Ok((DirHandle(dir), names))
}

/// `openat(2)` with `flags` as the host's `open` takes them, the access mode
/// included: `O_NONBLOCK` (so a FIFO doesn't block a lookup), Linux's `O_PATH`,
/// macOS's `O_SYMLINK`. A symlink opened `O_DIRECTORY | O_NOFOLLOW` fails with
/// what the host says (`ENOTDIR` on Linux, which guests expect; `ELOOP` on
/// macOS), not `oscall`'s portable `ELOOP`. Always close-on-exec.
pub fn openat(dirfd: RawFd, path: &CStr, flags: c_int, mode: u32) -> io::Result<OwnedFd> {
    // `O_ACCMODE`, `O_WRONLY` and `O_RDWR` are the same on Linux and macOS.
    let access = flags & 0o3;
    let opts = ofs::OpenOptions::new()
        .read(access != 0o1)
        .write(access != 0o0)
        .mode(mode);
    let opts = ounix::OpenOptionsExt::custom_flags(opts, flags);
    Ok(ofs::open_at(at(dirfd), path, &opts)?.into())
}

/// `lseek(2)` with `SEEK_HOLE` (`hole`) or `SEEK_DATA`: the offset of the next
/// hole or data at or after `offset`, `None` where the host says `ENXIO` (none
/// before the end, or `offset` at or past it). An `offset` beyond `i64::MAX`
/// is past any end, as Linux's own filesystems take it.
pub fn seek_data(fd: RawFd, offset: u64, hole: bool) -> io::Result<Option<u64>> {
    if offset > i64::MAX as u64 {
        return Ok(None);
    }
    let found = if hole {
        oscall::io::unix::seek_hole(at(fd), offset)
    } else {
        oscall::io::unix::seek_data(at(fd), offset)
    };
    Ok(found?)
}

/// What [`node_at`] and [`node_of`] say of a node: enough to tell it again
/// and to know what its mode lets its owner do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Node {
    /// The whole `st_mode`: type and permission bits.
    pub mode: u32,
    pub dev: u64,
    pub ino: u64,
}

impl Node {
    fn of(m: &ofs::Metadata) -> Self {
        Node {
            mode: ounix::MetadataExt::raw_mode(m),
            dev: m.device(),
            ino: m.inode(),
        }
    }

    pub fn is_file(&self) -> bool {
        self.mode & 0o170_000 == 0o100_000
    }

    pub fn is_symlink(&self) -> bool {
        self.mode & 0o170_000 == 0o120_000
    }
}

/// `fstatat(2)` with `AT_SYMLINK_NOFOLLOW`: `path` itself, described without
/// opening it, so whatever its mode (a `0000` file too, which macOS's
/// [`super::lstat_at`] has to open for reading).
pub fn node_at(dirfd: RawFd, path: &CStr) -> io::Result<Node> {
    Ok(Node::of(&ofs::symlink_metadata_at(at(dirfd), path)?))
}

/// `path` itself, described as `lstat` does, without opening it (see
/// [`node_at`]).
#[cfg(target_os = "macos")]
pub fn attrs_at(dirfd: RawFd, path: &CStr) -> io::Result<super::super::Attrs> {
    use ounix::MetadataExt;
    let time = |t: oscall::time::Timestamp| super::super::Time::new(t.secs, t.nanos);
    let m = ofs::symlink_metadata_at(at(dirfd), path)?;
    Ok(super::super::Attrs {
        kind: super::kind_of_mode(m.raw_mode()),
        size: m.len(),
        mode: m.raw_mode(),
        uid: m.uid(),
        gid: m.gid(),
        // No status-change time comes without opening the node: its
        // modification time stands in.
        atime: time(m.accessed()),
        mtime: time(m.modified()),
        ctime: time(m.modified()),
        btime: m.created().map(time),
        flags: 0,
        keeps_flags: false,
        bsd_flags: 0,
        inode: m.inode(),
        nlink: u32::try_from(m.links()).unwrap_or(u32::MAX),
        rdev: m.rdev(),
        dev: 0,
        blocks: Some(m.blocks()),
    })
}

/// The node open on `fd`, described as [`node_at`] does.
pub fn node_of(fd: RawFd) -> io::Result<Node> {
    Ok(Node::of(&ofs::handle_metadata(at(fd))?))
}

/// `mknodat(2)`: a node of the type in `mode`'s `S_IFMT` bits (no device).
pub fn mknodat(dirfd: RawFd, path: &CStr, mode: u32) -> io::Result<()> {
    Ok(ounix::mknod_at(at(dirfd), path, mode, 0)?)
}

/// `utimensat(2)` with `AT_SYMLINK_NOFOLLOW`: set (or leave, or make "now")
/// the access and modification times of `path` itself.
pub fn set_times_nofollow(
    dirfd: RawFd,
    path: &CStr,
    atime: SetTime,
    mtime: SetTime,
) -> io::Result<()> {
    use ounix::FileTimesExt;
    let mut times = ofs::FileTimes::new();
    for (t, modified) in [(atime, false), (mtime, true)] {
        times = match (t, modified) {
            (SetTime::Omit, _) => times,
            (SetTime::Now, false) => times.accessed_now(),
            (SetTime::Now, true) => times.modified_now(),
            (SetTime::Set { sec, nsec }, _) => {
                // A `tv_nsec` out of range is `EINVAL`, as the kernel says.
                let nanos = u32::try_from(nsec)
                    .ok()
                    .filter(|&n| n < 1_000_000_000)
                    .ok_or_else(|| io::Error::from_raw_os_error(22))?;
                let ts = oscall::time::Timestamp { secs: sec, nanos };
                if modified {
                    times.modified(ts)
                } else {
                    times.accessed(ts)
                }
            }
        };
    }
    Ok(ounix::set_symlink_times_at(at(dirfd), path, times)?)
}

/// `FS_IOC_GETFLAGS`: the inode flags (`FS_*_FL`) of the open file or
/// directory `file`. `ENOTTY` where its filesystem keeps none.
#[cfg(any(target_os = "linux", nixvm_linux))]
pub fn get_flags(file: &std::fs::File) -> io::Result<u32> {
    // `_IOR('f', 1, long)`: the kernel writes an `int`, into room for a long.
    let mut flags: std::ffi::c_long = 0;
    // SAFETY: the request takes a pointer to that much, written for the
    // call only; `file` is a regular file or a directory, never a device
    // whose driver would read the number its own way.
    unsafe {
        oscall::io::unix::ioctl(
            at(file.as_raw_fd()),
            flags_request(2, 1),
            (&raw mut flags).cast(),
        )
    }?;
    Ok(flags as u32)
}

/// `FS_IOC_SETFLAGS`: replace `file`'s inode flags. The host decides:
/// `EOPNOTSUPP` for a flag its filesystem doesn't keep, `EPERM` for one the
/// user may not change.
#[cfg(any(target_os = "linux", nixvm_linux))]
pub fn set_flags(file: &std::fs::File, flags: u32) -> io::Result<()> {
    // `_IOW('f', 2, long)`: the kernel reads an `int` from it.
    let mut flags = std::ffi::c_long::from(flags as i32);
    // SAFETY: as in `get_flags`; the kernel only reads through the pointer.
    unsafe {
        oscall::io::unix::ioctl(
            at(file.as_raw_fd()),
            flags_request(1, 2),
            (&raw mut flags).cast(),
        )
    }?;
    Ok(())
}

/// `_IOC(dir, 'f', nr, sizeof(long))`, as every Linux architecture nixvm
/// runs on encodes it.
#[cfg(any(target_os = "linux", nixvm_linux))]
const fn flags_request(dir: u32, nr: u32) -> std::ffi::c_ulong {
    ((dir << 30) | ((size_of::<std::ffi::c_long>() as u32) << 16) | (0x66 << 8) | nr)
        as std::ffi::c_ulong
}

/// `statvfs(3)`: the filesystem's room and inode counts.
pub fn statvfs(path: &CStr) -> io::Result<VfsStat> {
    use ounix::SpaceExt;
    let s = ofs::space(path)?;
    Ok(VfsStat {
        total: s.total(),
        avail: s.available(),
        files: s.files(),
        favail: s.files_free(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    fn scratch(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("nixvm-host-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn errors_are_the_hosts_errno() {
        let d = scratch("errno");
        let dir = std::fs::File::open(&d).unwrap();
        let e = openat(dir.as_raw_fd(), c"missing", sys::O_RDONLY, 0).unwrap_err();
        assert_eq!(e.raw_os_error(), Some(2)); // ENOENT
        let e = mknodat(dir.as_raw_fd(), c"missing/x", 0o010_644).unwrap_err();
        assert_eq!(e.raw_os_error(), Some(2));
        // A `tv_nsec` out of range is the kernel's EINVAL.
        std::fs::write(d.join("f"), b"").unwrap();
        let bad = SetTime::Set { sec: 0, nsec: -5 };
        let e = set_times_nofollow(dir.as_raw_fd(), c"f", bad, SetTime::Omit).unwrap_err();
        assert_eq!(e.raw_os_error(), Some(22));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn at_calls() {
        let d = scratch("at");
        let dir = std::fs::File::open(&d).unwrap();
        let fd = dir.as_raw_fd();
        drop(openat(fd, c"f", sys::O_WRONLY | sys::O_CREAT, 0o644).unwrap());
        std::fs::write(d.join("f"), b"hello").unwrap();
        let f = std::fs::File::open(d.join("f")).unwrap();
        assert_eq!(seek_data(f.as_raw_fd(), 0, false).unwrap(), Some(0));
        assert_eq!(seek_data(f.as_raw_fd(), 0, true).unwrap(), Some(5));
        assert_eq!(seek_data(f.as_raw_fd(), 5, false).unwrap(), None); // ENXIO
        assert_eq!(seek_data(f.as_raw_fd(), u64::MAX, false).unwrap(), None);

        mknodat(fd, c"fifo", 0o010_000 | 0o644).unwrap(); // S_IFIFO
        let meta = std::fs::symlink_metadata(d.join("fifo")).unwrap();
        assert!(meta.file_type().is_fifo());
        // O_NONBLOCK: a FIFO with no writer opens at once for reading.
        openat(fd, c"fifo", sys::O_RDONLY | sys::O_NONBLOCK, 0).unwrap();

        let t = SetTime::Set {
            sec: 1_000_000,
            nsec: 0,
        };
        set_times_nofollow(fd, c"f", t, t).unwrap();
        assert_eq!(std::fs::metadata(d.join("f")).unwrap().mtime(), 1_000_000);
        set_times_nofollow(fd, c"f", SetTime::Omit, SetTime::Now).unwrap();
        let m = std::fs::metadata(d.join("f")).unwrap();
        assert_eq!(m.atime(), 1_000_000);
        assert!(m.mtime() > 1_000_000);

        let s = statvfs(&std::ffi::CString::new(d.to_str().unwrap()).unwrap()).unwrap();
        assert!(s.total > 0 && s.avail <= s.total);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The host's own answer for a symlink opened `O_DIRECTORY | O_NOFOLLOW`
    /// (Linux's `ENOTDIR`, which guests expect), not a portable stand-in.
    #[test]
    fn a_symlink_opened_as_a_directory_without_following() {
        let d = scratch("link");
        std::fs::create_dir(d.join("sub")).unwrap();
        std::os::unix::fs::symlink("sub", d.join("l")).unwrap();
        let dir = std::fs::File::open(&d).unwrap();
        let flags = sys::O_DIRECTORY | sys::O_NOFOLLOW | sys::O_RDONLY;
        let e = openat(dir.as_raw_fd(), c"l", flags, 0).unwrap_err();
        // macOS answers ENOTDIR as Linux does on current releases, ELOOP on
        // some older ones; either way the link isn't followed.
        let code = e.raw_os_error();
        if cfg!(target_os = "macos") {
            assert!(matches!(code, Some(20 | 62)), "{code:?}");
        } else {
            assert_eq!(code, Some(20));
        }
        // The link itself, without following.
        #[cfg(not(target_os = "macos"))]
        let itself = sys::O_PATH | sys::O_NOFOLLOW;
        #[cfg(target_os = "macos")]
        let itself = sys::O_SYMLINK;
        openat(dir.as_raw_fd(), c"l", itself, 0).unwrap();
        // The times of the link, not its target.
        let t = SetTime::Set { sec: 77, nsec: 0 };
        set_times_nofollow(dir.as_raw_fd(), c"l", t, t).unwrap();
        assert_eq!(std::fs::symlink_metadata(d.join("l")).unwrap().mtime(), 77);
        assert_ne!(std::fs::metadata(d.join("sub")).unwrap().mtime(), 77);
        let _ = std::fs::remove_dir_all(&d);
    }
}
