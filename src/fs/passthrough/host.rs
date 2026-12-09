//! The host calls behind [`super`]'s confined resolution: the dirfd-relative
//! `*at(2)` family, directory listing by fd, `lseek` (for finding holes), and
//! `statvfs`.
//!
//! `std` exposes none of these. Most go through [`oscall`], the same code on
//! every host: raw system calls on a Linux-ABI host (glibc, musl, or the
//! libc-free fullrust target), libSystem on macOS. A few have no `oscall`
//! equivalent and stay per-host (module `imp`): raw system calls
//! ([`crate::linux_raw`]) under `cfg(nixvm_linux)`, the libc functions
//! (declared by hand, as the crate has no `libc` dependency) on macOS:
//!
//! - `openat`, which takes the open flags as they are: `oscall`'s
//!   `OpenOptions` has no `O_NONBLOCK` (a FIFO must not block a lookup) nor
//!   macOS's `O_SYMLINK`, and reports a link opened `O_DIRECTORY |
//!   O_NOFOLLOW` as `ELOOP` where Linux, which guests expect, says `ENOTDIR`;
//! - `lseek`, for `SEEK_DATA`/`SEEK_HOLE`;
//! - `mknodat`, for any file type (`oscall` makes FIFOs only);
//! - `utimensat`, which needs `AT_SYMLINK_NOFOLLOW` and `UTIME_NOW`;
//! - `statvfs`, for the inode counts `oscall`'s `Space` leaves out.
//!
//! Each returns the host's own errno on failure (not yet normalized to Linux's —
//! callers compare some against the host's `sys::ELOOP` first).

use std::ffi::{CStr, c_int};
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};

use oscall::fs::{self as ofs, unix as ounix};
use oscall::{AsHandle, BorrowedHandle};

use super::sys;

pub use imp::*;

/// What `statvfs` reports, in the units [`super::host_space`] needs.
#[derive(Debug, Clone, Copy)]
pub struct VfsStat {
    pub frsize: u64,
    pub blocks: u64,
    pub bavail: u64,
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

/// `fchmodat(2)` with no flags: the permission bits of `mode` only.
pub fn fchmodat(dirfd: RawFd, path: &CStr, mode: u32) -> io::Result<()> {
    Ok(ofs::set_permissions_at(
        at(dirfd),
        path,
        ofs::Permissions::from_mode(mode),
    )?)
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

#[cfg(nixvm_linux)]
mod imp {
    use super::{CStr, OwnedFd, RawFd, VfsStat, c_int, io};
    use crate::linux_raw as raw;

    pub use raw::Timespec;

    pub fn openat(dirfd: RawFd, path: &CStr, flags: c_int, mode: u32) -> io::Result<OwnedFd> {
        raw::openat(dirfd, path, flags, mode)
    }
    pub fn lseek(fd: RawFd, offset: u64, whence: c_int) -> io::Result<u64> {
        raw::lseek(fd, offset, whence)
    }
    pub fn mknodat(dirfd: RawFd, path: &CStr, mode: u32) -> io::Result<()> {
        raw::mknodat(dirfd, path, mode, 0)
    }
    pub fn utimensat(
        dirfd: RawFd,
        path: &CStr,
        times: &[Timespec; 2],
        flags: c_int,
    ) -> io::Result<()> {
        raw::utimensat(dirfd, path, times, flags)
    }

    /// `statvfs(3)` as glibc and musl compute it from `statfs(2)`.
    pub fn statvfs(path: &CStr) -> io::Result<VfsStat> {
        let s = raw::statfs(path)?;
        Ok(VfsStat {
            frsize: if s.frsize == 0 { s.bsize } else { s.frsize },
            blocks: s.blocks,
            bavail: s.bavail,
            files: s.files,
            favail: s.ffree,
        })
    }
}

#[cfg(not(nixvm_linux))]
mod imp {
    use super::{CStr, OwnedFd, RawFd, VfsStat, c_int, io};
    use std::os::fd::FromRawFd;

    /// The kernel `struct timespec` (64-bit `tv_sec`/`tv_nsec`) passed to
    /// `utimensat`. Same layout on Linux and macOS for 64-bit targets.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Timespec {
        pub tv_sec: i64,
        pub tv_nsec: i64,
    }

    /// The libc functions, by their C names. Argument types mirror each
    /// function's POSIX prototype; `mode` is always passed (even where the
    /// callee ignores it, e.g. `openat` without `O_CREAT`) since C's variadic
    /// argument-promotion rules mean a real caller would pass a promoted
    /// (register-width) value there too.
    mod c {
        use super::Timespec;
        use std::ffi::{c_char, c_int, c_void};
        unsafe extern "C" {
            pub fn openat(dirfd: c_int, path: *const c_char, flags: c_int, mode: u32) -> c_int;
            pub fn lseek(fd: c_int, offset: i64, whence: c_int) -> i64;
            pub fn statvfs(path: *const c_char, buf: *mut c_void) -> c_int;
            pub fn utimensat(
                dirfd: c_int,
                path: *const c_char,
                times: *const Timespec,
                flags: c_int,
            ) -> c_int;
            pub fn mknodat(dirfd: c_int, path: *const c_char, mode: u32, dev: u64) -> c_int;
        }
    }

    fn check(r: c_int) -> io::Result<()> {
        if r < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    // SAFETY (every call below): each `&CStr` is NUL-terminated and borrowed
    // for the call; each buffer is valid for the length passed with it.

    pub fn openat(dirfd: RawFd, path: &CStr, flags: c_int, mode: u32) -> io::Result<OwnedFd> {
        let fd = unsafe { c::openat(dirfd, path.as_ptr(), flags, mode) };
        if fd < 0 {
            Err(io::Error::last_os_error())
        } else {
            // SAFETY: a fresh descriptor owned by no one else.
            Ok(unsafe { OwnedFd::from_raw_fd(fd) })
        }
    }
    pub fn lseek(fd: RawFd, offset: u64, whence: c_int) -> io::Result<u64> {
        let off = i64::try_from(offset).map_err(|_| io::Error::from_raw_os_error(22))?;
        let r = unsafe { c::lseek(fd, off, whence) };
        if r < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(r as u64)
        }
    }
    pub fn mknodat(dirfd: RawFd, path: &CStr, mode: u32) -> io::Result<()> {
        check(unsafe { c::mknodat(dirfd, path.as_ptr(), mode, 0) })
    }
    pub fn utimensat(
        dirfd: RawFd,
        path: &CStr,
        times: &[Timespec; 2],
        flags: c_int,
    ) -> io::Result<()> {
        check(unsafe { c::utimensat(dirfd, path.as_ptr(), times.as_ptr(), flags) })
    }

    pub fn statvfs(path: &CStr) -> io::Result<VfsStat> {
        // `struct statvfs`, whose start is all we read: f_bsize, f_frsize, then
        // f_blocks, f_bfree, f_bavail, f_files, f_ffree, f_favail. Those last six
        // are 64-bit on Linux and 32-bit on macOS. Oversized for either's whole
        // struct.
        let mut buf = [0u64; 64];
        // SAFETY: `path` is NUL-terminated, and `buf` is larger than `struct
        // statvfs` on every target here; the callee only writes within it.
        check(unsafe { c::statvfs(path.as_ptr(), buf.as_mut_ptr().cast()) })?;
        let frsize = buf[1];
        #[cfg(not(target_os = "macos"))]
        let (blocks, bavail, files, favail) = (buf[2], buf[4], buf[5], buf[7]);
        #[cfg(target_os = "macos")]
        let (blocks, bavail, files, favail) = {
            let field = |i: usize| {
                let word = buf[2 + i / 2];
                if i.is_multiple_of(2) {
                    word & 0xffff_ffff
                } else {
                    word >> 32
                }
            };
            (field(0), field(2), field(3), field(5))
        };
        Ok(VfsStat {
            frsize,
            blocks,
            bavail,
            files,
            favail,
        })
    }
}
