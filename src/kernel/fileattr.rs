//! Inode flags as the guest sets and meets them: the `chattr`/`lsattr`
//! ioctls, what an immutable or append-only file refuses at `open`,
//! `truncate` and `fallocate`, `O_NOATIME`, and the ioctls that would share
//! one file's data with another.
//!
//! The flags themselves are the filesystem's ([`crate::fs::flags`]): tmpfs
//! keeps the ones Linux's does, the overlay its upper layer's, a host
//! directory its host files'. A filesystem refuses, on its own, what a flag
//! forbids whoever asks and however — a name made in or taken out of a
//! directory, a link, a change of mode, owner, times or extended attributes.
//! What depends on how a file is *opened* is refused here, as Linux refuses
//! it in `may_open`, `vfs_truncate`, `do_ftruncate` and `vfs_fallocate`: a
//! descriptor that was open for writing before its file became immutable
//! still writes, as on Linux.
//!
//! Who may change flags is `vfs_fileattr_set`'s rule: the file's owner (or
//! `CAP_FOWNER`), and for the immutable and append-only flags
//! `CAP_LINUX_IMMUTABLE` over the whole VM — which root in a user namespace
//! of the guest's doesn't hold, as on Linux.
//!
//! No filesystem here shares data between files (tmpfs has no reflinks, and
//! nothing is forwarded to a host that might): `FICLONE`, `FICLONERANGE` and
//! `FIDEDUPERANGE` fail as they do on tmpfs, after the checks Linux makes
//! first, and `cp --reflink=auto` copies instead.

use super::caps::CAP_LINUX_IMMUTABLE;
use super::{Fd, Kernel, ServiceCtx, err, io_errno};
use crate::abi::errno::Errno;
use crate::fs::{Attrs, MountTable, NodeKind, flags};
use crate::vcpu::GuestMemory;

/// `FS_IOC_GETFLAGS`, as a 64-bit and as a 32-bit task spells it (the
/// argument is a `long` in name, an `int` in fact).
const FS_IOC_GETFLAGS: [u32; 2] = [0x8008_6601, 0x8004_6601];
/// `FS_IOC_SETFLAGS`, likewise.
const FS_IOC_SETFLAGS: [u32; 2] = [0x4008_6602, 0x4004_6602];
const FS_IOC_FSGETXATTR: u32 = 0x801c_581f;
const FS_IOC_FSSETXATTR: u32 = 0x401c_5820;
const FICLONE: u32 = 0x4004_9409;
const FICLONERANGE: u32 = 0x4020_940d;
const FIDEDUPERANGE: u32 = 0xc018_9436;

/// `struct fsxattr`: `fsx_xflags`, `fsx_extsize`, `fsx_nextents`,
/// `fsx_projid`, `fsx_cowextsize` and padding.
const FSXATTR_LEN: usize = 28;

/// `O_NOATIME`, the same on every architecture nixvm runs.
pub(super) const O_NOATIME: u64 = 0o1_000_000;

const O_ACCMODE: u64 = 3;
const O_TRUNC: u64 = 0o1000;
const O_APPEND: u64 = 0o2000;

impl Kernel {
    /// Whether `req` is one of the inode-flag ioctls
    /// ([`Self::ioctl_fileattr`]).
    pub(super) fn is_fileattr_ioctl(req: u32) -> bool {
        FS_IOC_GETFLAGS.contains(&req)
            || FS_IOC_SETFLAGS.contains(&req)
            || matches!(req, FS_IOC_FSGETXATTR | FS_IOC_FSSETXATTR)
    }

    /// Whether `req` is one of the ioctls that share data between files
    /// ([`Self::ioctl_remap`]).
    pub(super) fn is_remap_ioctl(req: u32) -> bool {
        matches!(req, FICLONE | FICLONERANGE | FIDEDUPERANGE)
    }

    /// `FS_IOC_GETFLAGS`, `FS_IOC_SETFLAGS`, `FS_IOC_FSGETXATTR` and
    /// `FS_IOC_FSSETXATTR` on the open file or directory at `path`: what
    /// `lsattr` and `chattr` do. `ENOTTY` on a filesystem without flags
    /// (`-ENOIOCTLCMD` from `vfs_fileattr_get`).
    pub(super) fn ioctl_fileattr(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        path: &str,
        req: u32,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if FS_IOC_GETFLAGS.contains(&req) {
            return match vfs.get_flags(path) {
                Ok(flags) if mem.write(arg, &flags.to_le_bytes()).is_ok() => 0,
                Ok(_) => err(Errno::EFAULT),
                Err(e) => io_errno(&e),
            };
        }
        if FS_IOC_SETFLAGS.contains(&req) {
            let Ok(new) = mem.read_u32(arg) else {
                return err(Errno::EFAULT);
            };
            return self.set_fileattr(vfs, cx, path, |_| (new, Ok(())));
        }
        if req == FS_IOC_FSGETXATTR {
            let flags = match vfs.get_flags(path) {
                Ok(flags) => flags,
                Err(e) => return io_errno(&e),
            };
            let mut out = [0u8; FSXATTR_LEN];
            out[..4].copy_from_slice(&flags::to_xflags(flags).to_le_bytes());
            return if mem.write(arg, &out).is_ok() {
                0
            } else {
                err(Errno::EFAULT)
            };
        }
        // FS_IOC_FSSETXATTR: the flags both forms have, and nothing only
        // this one has (an extent size, a project) — no filesystem here
        // keeps those, and tmpfs refuses them the same way
        // (`fileattr_has_fsx` in `shmem_fileattr_set`).
        let mut fsx = [0u8; FSXATTR_LEN];
        if mem.read(arg, &mut fsx).is_err() {
            return err(Errno::EFAULT);
        }
        let word = |i: usize| u32::from_le_bytes(fsx[i * 4..i * 4 + 4].try_into().unwrap());
        let (xflags, extsize, projid, cowextsize) = (word(0), word(1), word(3), word(4));
        let init_userns = cx.cur.ns.user == 0;
        self.set_fileattr(vfs, cx, path, |old| {
            // A project is the first user namespace's to change, whatever
            // the filesystem (`fileattr_set_prepare`).
            const PROJINHERIT: u32 = 0x200;
            let refused = if !init_userns
                && (projid != 0 || (flags::to_xflags(old) ^ xflags) & PROJINHERIT != 0)
            {
                Err(err(Errno::EINVAL))
            } else if flags::to_xflags(u32::MAX) & xflags != xflags
                || extsize != 0
                || projid != 0
                || cowextsize != 0
            {
                Err(err(Errno::EOPNOTSUPP))
            } else {
                Ok(())
            };
            // Flags this form can't say stay as they are.
            let new = flags::from_xflags(xflags) | (old & !flags::from_xflags(u32::MAX));
            (new, refused)
        })
    }

    /// Set the flags of the node at `path` to what `new` makes of its
    /// current ones, if the caller may (`vfs_fileattr_set`): it owns the
    /// file, and holds `CAP_LINUX_IMMUTABLE` to change the immutable or
    /// append-only flag; only then does whatever else `new` found wrong
    /// with the request count. The filesystem refuses the flags it doesn't
    /// keep.
    fn set_fileattr(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        path: &str,
        new: impl FnOnce(u32) -> (u32, Result<(), i64>),
    ) -> i64 {
        let old = match vfs.get_flags(path) {
            Ok(flags) => flags,
            Err(e) => return io_errno(&e),
        };
        let Some(attrs) = vfs.stat(path) else {
            return err(Errno::ENOENT);
        };
        if !self.fs_who(cx).owner_or_capable(&attrs) {
            return err(Errno::EPERM);
        }
        let (new, refused) = new(old);
        if (new ^ old) & (flags::IMMUTABLE | flags::APPEND) != 0
            && !Self::capable(cx, CAP_LINUX_IMMUTABLE)
        {
            return err(Errno::EPERM);
        }
        if let Err(e) = refused {
            return e;
        }
        match vfs.set_flags(path, new, None) {
            Ok(()) => 0,
            Err(e) => io_errno(&e),
        }
    }

    /// `FICLONE`, `FICLONERANGE` and `FIDEDUPERANGE` on descriptor `dst`:
    /// the checks `vfs_clone_file_range` and `vfs_dedupe_file_range` make
    /// before asking the filesystem, then `EOPNOTSUPP`, which is what a
    /// filesystem without `remap_file_range` (tmpfs, ext4) answers.
    pub(super) fn ioctl_remap(
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dst: &Fd,
        req: u32,
        arg: u64,
        mem: &GuestMemory,
    ) -> i64 {
        if req == FIDEDUPERANGE {
            // `struct file_dedupe_range`: src_offset, src_length, dest_count
            // (u16), reserved1 (u16), reserved2 (u32), then the destinations.
            let mut head = [0u8; 24];
            if mem.read(arg, &mut head).is_err() {
                return err(Errno::EFAULT);
            }
            let count = u64::from(u16::from_le_bytes([head[16], head[17]]));
            if 24 + count * 32 > 4096 {
                return err(Errno::ENOMEM);
            }
            let reserved = head[18..24].iter().any(|&b| b != 0);
            return match dst {
                Fd::File { readable, .. } if !readable || reserved => err(Errno::EINVAL),
                Fd::File { .. } => err(Errno::EOPNOTSUPP),
                Fd::Dir { .. } if reserved => err(Errno::EINVAL),
                Fd::Dir { .. } => err(Errno::EISDIR),
                _ => err(Errno::EINVAL),
            };
        }
        // FICLONE's argument is the source descriptor; FICLONERANGE's a
        // `struct file_clone_range` that starts with it.
        let src = if req == FICLONE {
            arg as i32
        } else {
            match mem.read_u64(arg) {
                Ok(fd) => fd as i32,
                Err(_) => return err(Errno::EFAULT),
            }
        };
        let Some(src) = cx.cur.fds.get(src) else {
            return err(Errno::EBADF);
        };
        // Both on one filesystem, or EXDEV; then `generic_file_rw_checks`.
        let dev = |vfs: &mut MountTable, f: &Fd| match f {
            Fd::File { path, .. } | Fd::Dir { path, .. } => vfs.stat(&path.get()).map(|a| a.dev),
            _ => None,
        };
        let (from, to) = (dev(vfs, src), dev(vfs, dst));
        if from.is_none() || from != to {
            return err(Errno::EXDEV);
        }
        match (src, dst) {
            (Fd::Dir { .. }, _) | (_, Fd::Dir { .. }) => err(Errno::EISDIR),
            (
                Fd::File { readable, .. },
                Fd::File {
                    writable, offset, ..
                },
            ) => {
                if !readable || !writable || offset.append() {
                    err(Errno::EBADF)
                } else {
                    err(Errno::EOPNOTSUPP)
                }
            }
            _ => err(Errno::EINVAL),
        }
    }

    /// What `open` with `flags` asks of the existing node `a` beyond its
    /// mode bits (`may_open`): nobody writes to or truncates an immutable
    /// file; an append-only one opens for writing only to append, and never
    /// to be truncated; `O_NOATIME` is for the file's owner. All `EPERM`.
    pub(super) fn may_open_flagged(
        &self,
        cx: &ServiceCtx,
        a: &Attrs,
        open_flags: u64,
    ) -> Result<(), i64> {
        let eperm = || err(Errno::EPERM);
        if a.flags & (flags::IMMUTABLE | flags::APPEND) != 0 && a.kind != NodeKind::Dir {
            let writes = open_flags & O_ACCMODE != 0;
            let truncates = open_flags & O_TRUNC != 0;
            if a.flags & flags::IMMUTABLE != 0 && (writes || truncates) {
                return Err(eperm());
            }
            if a.flags & flags::APPEND != 0 && ((writes && open_flags & O_APPEND == 0) || truncates)
            {
                return Err(eperm());
            }
        }
        if open_flags & O_NOATIME != 0 && !self.owns(cx, a) {
            return Err(eperm());
        }
        Ok(())
    }

    /// Whether the caller owns `a` or may act as its owner
    /// (`inode_owner_or_capable`).
    pub(super) fn owns(&self, cx: &ServiceCtx, a: &Attrs) -> bool {
        let who = self.fs_who(cx);
        who.exempt() || who.owner_or_capable(a)
    }

    /// Whether the file `a` may be cut or grown by path (`vfs_truncate`:
    /// not an immutable or an append-only one) or through a descriptor open
    /// for writing (`do_ftruncate`: not an append-only one — the descriptor
    /// could only have been opened before the file was made immutable).
    pub(super) fn may_truncate_flagged(a: &Attrs, by_path: bool) -> Result<(), i64> {
        let forbidden = if by_path {
            flags::IMMUTABLE | flags::APPEND
        } else {
            flags::APPEND
        };
        if a.flags & forbidden != 0 {
            Err(err(Errno::EPERM))
        } else {
            Ok(())
        }
    }

    /// `vfs_fallocate`'s rule: an append-only file takes only a plain
    /// preallocation (`prealloc`: no mode but `FALLOC_FL_KEEP_SIZE`), an
    /// immutable one nothing.
    pub(super) fn may_fallocate_flagged(a: &Attrs, prealloc: bool) -> Result<(), i64> {
        if (a.flags & flags::APPEND != 0 && !prealloc) || a.flags & flags::IMMUTABLE != 0 {
            Err(err(Errno::EPERM))
        } else {
            Ok(())
        }
    }
}

/// The flag ioctls and what the flags refuse, through the real dispatcher
/// on a tmpfs root.
#[cfg(test)]
mod tests {
    use super::super::testutil::{BASE, DummyVcpu, call, e, put_str, setup};
    use super::super::{AT_FDCWD, Kernel, ServiceCtx};
    use super::*;
    use crate::abi::arch::Sysno;
    use crate::fs::{SetTime, Time};

    const FD: u64 = AT_FDCWD as u64;
    const P: u64 = BASE;
    const BUF: u64 = BASE + 0x200;
    const O_WRONLY: u64 = 1;
    const O_RDWR: u64 = 2;
    const OLD: i64 = 946_684_800;

    struct T {
        k: Kernel,
        mem: GuestMemory,
        v: DummyVcpu,
        cx: ServiceCtx,
    }

    impl T {
        /// `/f` holding `data`, an empty `/empty` and a directory `/d`.
        fn new() -> Self {
            let (k, mem, v, cx) = setup();
            {
                let mut vfs = k.vfs.lock().unwrap();
                vfs.create("/f", 0o644).unwrap();
                vfs.write_at("/f", 0, b"data").unwrap();
                vfs.create("/empty", 0o644).unwrap();
                vfs.mkdir("/d", 0o755).unwrap();
            }
            Self { k, mem, v, cx }
        }
        fn sys(&mut self, s: Sysno, a: [u64; 6]) -> i64 {
            call(&self.k, &mut self.cx, &mut self.mem, &mut self.v, s, a)
        }
        fn open(&mut self, p: &str, flags: u64) -> i64 {
            put_str(&mut self.mem, P, p);
            self.sys(Sysno::Openat, [FD, P, flags, 0, 0, 0])
        }
        fn ioctl(&mut self, p: &str, req: u32) -> i64 {
            let fd = self.open(p, 0);
            assert!(fd >= 0, "open {p}: {fd}");
            let r = self.sys(Sysno::Ioctl, [fd as u64, u64::from(req), BUF, 0, 0, 0]);
            self.sys(Sysno::Close, [fd as u64, 0, 0, 0, 0, 0]);
            r
        }
        fn flags(&mut self, p: &str) -> Result<u32, i64> {
            match self.ioctl(p, FS_IOC_GETFLAGS[0]) {
                0 => Ok(self.mem.read_u32(BUF).unwrap()),
                r => Err(r),
            }
        }
        fn set(&mut self, p: &str, flags: u32) -> i64 {
            self.mem
                .write(BUF, &u64::from(flags).to_le_bytes())
                .unwrap();
            self.ioctl(p, FS_IOC_SETFLAGS[0])
        }
        /// `FS_IOC_FSSETXATTR` with `xflags` and project `projid`.
        fn set_fsx(&mut self, p: &str, xflags: u32, projid: u32) -> i64 {
            let mut fsx = [0u8; FSXATTR_LEN];
            fsx[..4].copy_from_slice(&xflags.to_le_bytes());
            fsx[12..16].copy_from_slice(&projid.to_le_bytes());
            self.mem.write(BUF, &fsx).unwrap();
            self.ioctl(p, FS_IOC_FSSETXATTR)
        }
        /// Give `p` old times, and say when it was last modified after `f`.
        fn mtime_after(&mut self, p: &str, f: impl FnOnce(&mut Self) -> i64) -> (i64, Time) {
            let old = SetTime::at(Time::secs(OLD));
            self.k.vfs.lock().unwrap().set_times(p, old, old).unwrap();
            let r = f(self);
            (r, self.k.vfs.lock().unwrap().stat(p).unwrap().mtime)
        }
    }

    #[test]
    fn flags_are_the_owners_to_set_and_two_of_them_the_capabilitys() {
        let mut t = T::new();
        assert_eq!(t.flags("/f"), Ok(0));
        assert_eq!(t.set("/f", flags::NODUMP | flags::NOATIME), 0);
        assert_eq!(t.flags("/f"), Ok(flags::NODUMP | flags::NOATIME));
        // The same, as `struct fsxattr` says them.
        assert_eq!(t.ioctl("/f", FS_IOC_FSGETXATTR), 0);
        assert_eq!(t.mem.read_u32(BUF).unwrap(), 0x80 | 0x40);
        assert_eq!(t.set_fsx("/f", 0x80, 0), 0);
        assert_eq!(t.flags("/f"), Ok(flags::NODUMP));
        // What tmpfs doesn't keep.
        assert_eq!(t.set("/f", flags::NODUMP | 0x4), e(Errno::EOPNOTSUPP));
        assert_eq!(t.set_fsx("/f", 0x80, 7), e(Errno::EOPNOTSUPP));
        assert_eq!(t.flags("/f"), Ok(flags::NODUMP));
        assert_eq!(t.flags("/d"), Ok(0));

        // Immutable and append-only take CAP_LINUX_IMMUTABLE, to set and to
        // clear; the others don't.
        let full = t.cx.cur.caps.effective;
        t.cx.cur.caps.effective &= !(1 << CAP_LINUX_IMMUTABLE);
        assert_eq!(t.set("/f", flags::IMMUTABLE), e(Errno::EPERM));
        assert_eq!(t.set("/f", flags::APPEND), e(Errno::EPERM));
        // The capability is asked for before the filesystem is.
        assert_eq!(t.set("/f", flags::APPEND | 0x4), e(Errno::EPERM));
        assert_eq!(t.set("/f", flags::NOATIME), 0);
        t.cx.cur.caps.effective = full;
        assert_eq!(t.set("/f", flags::IMMUTABLE | flags::NOATIME), 0);
        t.cx.cur.caps.effective &= !(1 << CAP_LINUX_IMMUTABLE);
        assert_eq!(t.set("/f", flags::IMMUTABLE), 0);
        assert_eq!(t.set("/f", 0), e(Errno::EPERM));
        assert_eq!(t.set_fsx("/f", 0, 0), e(Errno::EPERM));
        t.cx.cur.caps.effective = full;
        assert_eq!(t.set("/f", 0), 0);

        // Somebody else's file.
        t.cx.cur.creds.fsuid = 1000;
        t.cx.cur.caps.effective = 0;
        assert_eq!(t.set("/f", flags::NODUMP), e(Errno::EPERM));
        assert_eq!(t.flags("/f"), Ok(0));
    }

    #[test]
    fn an_immutable_file_and_an_append_only_one_refuse_what_linux_refuses() {
        let mut t = T::new();
        let early = t.open("/f", O_RDWR) as u64;
        assert_eq!(t.set("/f", flags::IMMUTABLE), 0);
        for how in [O_WRONLY, O_RDWR, O_RDWR | O_APPEND, O_TRUNC] {
            assert_eq!(t.open("/f", how), e(Errno::EPERM), "open {how:#o}");
        }
        put_str(&mut t.mem, P, "/f");
        assert_eq!(t.sys(Sysno::Truncate, [P, 0, 0, 0, 0, 0]), e(Errno::EPERM));
        assert_eq!(
            t.sys(Sysno::Faccessat, [FD, P, 2, 0, 0, 0]),
            e(Errno::EPERM)
        );
        assert_eq!(t.sys(Sysno::Faccessat, [FD, P, 4, 0, 0, 0]), 0);
        // The descriptor from before still writes and cuts: nothing looks
        // at the flag again.
        t.mem.write(BUF, b"D").unwrap();
        assert_eq!(t.sys(Sysno::Write, [early, BUF, 1, 0, 0, 0]), 1);
        assert_eq!(t.sys(Sysno::Ftruncate, [early, 2, 0, 0, 0, 0]), 0);
        assert_eq!(
            t.sys(Sysno::Fallocate, [early, 0, 0, 8, 0, 0]),
            e(Errno::EPERM)
        );

        assert_eq!(t.set("/f", flags::APPEND), 0);
        for how in [O_WRONLY, O_RDWR, O_WRONLY | O_APPEND | O_TRUNC] {
            assert_eq!(t.open("/f", how), e(Errno::EPERM), "open {how:#o}");
        }
        let fd = t.open("/f", O_WRONLY | O_APPEND) as u64;
        assert!((fd as i64) >= 0);
        assert_eq!(t.sys(Sysno::Write, [fd, BUF, 1, 0, 0, 0]), 1);
        assert_eq!(t.k.vfs.lock().unwrap().stat("/f").unwrap().size, 3);
        assert_eq!(
            t.sys(Sysno::Ftruncate, [fd, 0, 0, 0, 0, 0]),
            e(Errno::EPERM)
        );
        assert_eq!(t.sys(Sysno::Truncate, [P, 0, 0, 0, 0, 0]), e(Errno::EPERM));
        // F_SETFL (4) can't take O_APPEND away, but still sets the rest.
        assert_eq!(t.sys(Sysno::Fcntl, [fd, 4, 0, 0, 0, 0]), e(Errno::EPERM));
        assert_eq!(t.sys(Sysno::Fcntl, [fd, 4, O_APPEND | 0o4000, 0, 0, 0]), 0);
        // Room may be set aside past its end, not a hole made in it.
        assert_eq!(t.sys(Sysno::Fallocate, [fd, 0, 0, 8, 0, 0]), 0);
        assert_eq!(
            t.sys(Sysno::Fallocate, [fd, 3, 0, 1, 0, 0]),
            e(Errno::EPERM)
        );
    }

    #[test]
    fn o_noatime_is_the_owners_and_is_kept_with_the_description() {
        let mut t = T::new();
        let fd = t.open("/f", O_NOATIME) as u64;
        assert!((fd as i64) >= 0);
        // F_GETFL (3) says it; F_SETFL (4) takes it away and gives it back.
        assert_ne!(
            t.sys(Sysno::Fcntl, [fd, 3, 0, 0, 0, 0]) as u64 & O_NOATIME,
            0
        );
        let (n, atime) = {
            let old = SetTime::at(Time::secs(OLD));
            t.k.vfs.lock().unwrap().set_times("/f", old, old).unwrap();
            let n = t.sys(Sysno::Read, [fd, BUF, 4, 0, 0, 0]);
            (n, t.k.vfs.lock().unwrap().stat("/f").unwrap().atime)
        };
        assert_eq!((n, atime), (4, Time::secs(OLD)));
        assert_eq!(t.sys(Sysno::Fcntl, [fd, 4, 0, 0, 0, 0]), 0);
        assert_eq!(
            t.sys(Sysno::Fcntl, [fd, 3, 0, 0, 0, 0]) as u64 & O_NOATIME,
            0
        );
        assert_eq!(t.sys(Sysno::Pread64, [fd, BUF, 4, 0, 0, 0]), 4);
        assert_ne!(
            t.k.vfs.lock().unwrap().stat("/f").unwrap().atime,
            Time::secs(OLD)
        );

        t.cx.cur.creds.fsuid = 1000;
        t.cx.cur.caps.effective = 0;
        assert_eq!(t.open("/f", O_NOATIME), e(Errno::EPERM));
        assert_eq!(
            t.sys(Sysno::Fcntl, [fd, 4, O_NOATIME, 0, 0, 0]),
            e(Errno::EPERM)
        );
        assert!(t.open("/f", 0) >= 0);
    }

    #[test]
    fn truncate_by_path_stamps_a_change_of_size_and_tmpfs_a_file_with_pages() {
        let mut t = T::new();
        put_str(&mut t.mem, P, "/empty");
        let (r, mtime) = t.mtime_after("/empty", |t| t.sys(Sysno::Truncate, [P, 0, 0, 0, 0, 0]));
        assert_eq!((r, mtime), (0, Time::secs(OLD)));
        let (r, mtime) = t.mtime_after("/empty", |t| t.sys(Sysno::Truncate, [P, 9, 0, 0, 0, 0]));
        assert_eq!(r, 0);
        assert_ne!(mtime, Time::secs(OLD));
        // The same length again: tmpfs goes over a file's pages and stamps
        // it (`shmem_truncate_range`).
        put_str(&mut t.mem, P, "/f");
        let (r, mtime) = t.mtime_after("/f", |t| t.sys(Sysno::Truncate, [P, 4, 0, 0, 0, 0]));
        assert_eq!(r, 0);
        assert_ne!(mtime, Time::secs(OLD));
        // And ftruncate always, an empty file's too.
        let fd = t.open("/empty", O_WRONLY) as u64;
        let (r, mtime) = t.mtime_after("/empty", |t| t.sys(Sysno::Ftruncate, [fd, 9, 0, 0, 0, 0]));
        assert_eq!(r, 0);
        assert_ne!(mtime, Time::secs(OLD));
    }
}
