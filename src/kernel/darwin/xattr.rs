//! Extended attributes, Darwin's way: `getxattr`/`fgetxattr`,
//! `setxattr`/`fsetxattr`, `removexattr`/`fremovexattr`, `listxattr`/
//! `flistxattr`, with their `position` and `options` arguments.
//!
//! A Darwin attribute name is free-form (`com.apple.quarantine`); the
//! kernel's attributes live in Linux's namespaces. A Darwin name is kept
//! under `user.` — so `com.apple.quarantine` is `user.com.apple.quarantine`
//! to a Linux task, and a Linux task's `user.note` is `note` here — and a
//! listing shows only those. The other namespaces (`security.`, `trusted.`)
//! are not a Darwin task's to see.
//!
//! `position` is the offset in a resource fork, the one attribute read and
//! written in pieces: any other attribute takes 0 (`EINVAL`), and a
//! resource fork at an offset is not supported (attributes here are whole
//! values of at most 64 KiB).

use super::files::{NAME_ROOM, SCRATCH_NAME};
use super::{Call, Kernel, Post, SCRATCH_BIG, SCRATCH_LEN, ServiceCtx, is_err};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::vcpu::{GuestMemory, Vcpu};

/// `XATTR_NOFOLLOW`, `XATTR_CREATE`, `XATTR_REPLACE`: the options a program
/// may pass; `XATTR_NOSECURITY`, `XATTR_NODEFAULT`: the kernel's own
/// (`EINVAL` from a program). `XATTR_SHOWCOMPRESSION` changes nothing here:
/// no file is compressed.
const NOFOLLOW: u64 = 0x1;
const CREATE: u64 = 0x2;
const REPLACE: u64 = 0x4;
const KERNEL_ONLY: u64 = 0x8 | 0x10;
/// `XATTR_MAXNAMELEN`.
const MAXNAMELEN: usize = 127;
/// The Linux namespace Darwin's attributes are kept in.
const PREFIX: &[u8] = b"user.";
/// `XATTR_RESOURCEFORK_NAME`.
const RESOURCE_FORK: &[u8] = b"com.apple.ResourceFork";
/// Names only the kernel sets (XNU's `xattr_protected`).
const PROTECTED: &[u8] = b"com.apple.system.";

/// The Linux name of Darwin attribute `name`.
fn linux_name(name: &[u8]) -> Vec<u8> {
    let mut n = PREFIX.to_vec();
    n.extend_from_slice(name);
    n
}

/// The Darwin names in a Linux `listxattr` result: those under `user.`,
/// each with its NUL.
fn darwin_names(list: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for name in list.split(|&b| b == 0) {
        if let Some(rest) = name.strip_prefix(PREFIX)
            && !rest.is_empty()
        {
            out.extend_from_slice(rest);
            out.push(0);
        }
    }
    out
}

impl Kernel {
    /// The attribute name at `ptr` as Linux's, in the scratch area: its
    /// address there. `position` must be 0 but for a resource fork.
    fn darwin_xattr_name(
        &self,
        cx: &mut ServiceCtx,
        ptr: u64,
        position: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<u64, Errno> {
        let raw = mem
            .read_cstr(ptr, MAXNAMELEN + 1)
            .map_err(|_| Errno::EFAULT)?;
        if raw.len() > MAXNAMELEN {
            return Err(Errno::ENAMETOOLONG);
        }
        if raw.is_empty() {
            return Err(Errno::EINVAL);
        }
        if position & 0xffff_ffff != 0 {
            if raw != RESOURCE_FORK {
                return Err(Errno::EINVAL);
            }
            self.note_unsupported("Darwin xattr resource fork offset", position);
            return Err(Errno::EOPNOTSUPP);
        }
        let name = linux_name(&raw);
        debug_assert!(name.len() < NAME_ROOM);
        let s = self.darwin_scratch(cx, vcpu, mem).ok_or(Errno::ENOMEM)?;
        Self::darwin_put_cstr(mem, s + SCRATCH_NAME, &name)
    }

    /// `getxattr(path, name, value, size, position, options)` and
    /// `fgetxattr(fd, …)` (`by_fd`): the attribute's value, or its size for
    /// no buffer.
    pub(super) fn darwin_getxattr(
        &self,
        cx: &mut ServiceCtx,
        by_fd: bool,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let options = a[5] & 0xffff_ffff;
        if options & KERNEL_ONLY != 0 || (by_fd && options & NOFOLLOW != 0) {
            return Call::fail(Errno::EINVAL);
        }
        let name = match self.darwin_xattr_name(cx, a[1], a[4], vcpu, mem) {
            Ok(n) => n,
            Err(e) => return Call::fail(e),
        };
        // No buffer asks for the size, whatever `size` says.
        let size = if a[2] == 0 { 0 } else { a[3] };
        let (sys, target) = if by_fd {
            (Sysno::Fgetxattr, a[0] as i32 as i64 as u64)
        } else if options & NOFOLLOW != 0 {
            (Sysno::Lgetxattr, a[0])
        } else {
            (Sysno::Getxattr, a[0])
        };
        Call::linux(sys, [target, name, a[2], size, 0, 0], Post::Bsd)
    }

    /// `setxattr(path, name, value, size, position, options)` and
    /// `fsetxattr(fd, …)` (`by_fd`).
    pub(super) fn darwin_setxattr(
        &self,
        cx: &mut ServiceCtx,
        by_fd: bool,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let options = a[5] & 0xffff_ffff;
        if options & KERNEL_ONLY != 0 || (by_fd && options & NOFOLLOW != 0) {
            return Call::fail(Errno::EINVAL);
        }
        if mem
            .read_cstr(a[1], PROTECTED.len())
            .is_ok_and(|n| n == PROTECTED)
        {
            return Call::fail(Errno::EPERM);
        }
        let name = match self.darwin_xattr_name(cx, a[1], a[4], vcpu, mem) {
            Ok(n) => n,
            Err(e) => return Call::fail(e),
        };
        let (sys, target) = if by_fd {
            (Sysno::Fsetxattr, a[0] as i32 as i64 as u64)
        } else if options & NOFOLLOW != 0 {
            (Sysno::Lsetxattr, a[0])
        } else {
            (Sysno::Setxattr, a[0])
        };
        // Linux's XATTR_CREATE is 1, XATTR_REPLACE 2. Both at once can't
        // succeed on Darwin either: there or not, one of them fails.
        let flags = match options & (CREATE | REPLACE) {
            CREATE => 1,
            REPLACE => 2,
            0 => 0,
            _ => {
                let get = match sys {
                    Sysno::Fsetxattr => Sysno::Fgetxattr,
                    Sysno::Lsetxattr => Sysno::Lgetxattr,
                    _ => Sysno::Getxattr,
                };
                let r = self.darwin_sys(cx, get, [target, name, 0, 0, 0, 0], vcpu, mem);
                return match r {
                    r if !is_err(r) => Call::fail(Errno::EEXIST),
                    r if r == -i64::from(Errno::ENODATA.0) => Call::fail(Errno::ENODATA),
                    r => Call::done(r, Post::Bsd),
                };
            }
        };
        Call::linux(sys, [target, name, a[2], a[3], flags, 0], Post::Zero)
    }

    /// `removexattr(path, name, options)` and `fremovexattr(fd, …)`
    /// (`by_fd`).
    pub(super) fn darwin_removexattr(
        &self,
        cx: &mut ServiceCtx,
        by_fd: bool,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let options = a[2] & 0xffff_ffff;
        if options & KERNEL_ONLY != 0 || (by_fd && options & NOFOLLOW != 0) {
            return Call::fail(Errno::EINVAL);
        }
        if mem
            .read_cstr(a[1], PROTECTED.len())
            .is_ok_and(|n| n == PROTECTED)
        {
            return Call::fail(Errno::EPERM);
        }
        let name = match self.darwin_xattr_name(cx, a[1], 0, vcpu, mem) {
            Ok(n) => n,
            Err(e) => return Call::fail(e),
        };
        let (sys, target) = if by_fd {
            (Sysno::Fremovexattr, a[0] as i32 as i64 as u64)
        } else if options & NOFOLLOW != 0 {
            (Sysno::Lremovexattr, a[0])
        } else {
            (Sysno::Removexattr, a[0])
        };
        Call::linux(sys, [target, name, 0, 0, 0, 0], Post::Zero)
    }

    /// `listxattr(path, namebuf, size, options)` and `flistxattr(fd, …)`
    /// (`by_fd`): the names, each NUL-terminated; their total size for no
    /// buffer.
    pub(super) fn darwin_listxattr(
        &self,
        cx: &mut ServiceCtx,
        by_fd: bool,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let options = a[3] & 0xffff_ffff;
        if options & KERNEL_ONLY != 0 || (by_fd && options & NOFOLLOW != 0) {
            return Call::fail(Errno::EINVAL);
        }
        let (sys, target) = if by_fd {
            (Sysno::Flistxattr, a[0] as i32 as i64 as u64)
        } else if options & NOFOLLOW != 0 {
            (Sysno::Llistxattr, a[0])
        } else {
            (Sysno::Listxattr, a[0])
        };
        if let Some(denied) = self.darwin_denied(cx, sys, mem) {
            return denied;
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let (big, room) = (s + SCRATCH_BIG, SCRATCH_LEN - SCRATCH_BIG);
        let n = self.darwin_sys(cx, sys, [target, big, room, 0, 0, 0], vcpu, mem);
        if is_err(n) {
            // More names than the scratch area holds.
            let n = if n == -i64::from(Errno::ERANGE.0) {
                -i64::from(Errno::E2BIG.0)
            } else {
                n
            };
            return Call::done(n, Post::Bsd);
        }
        let Ok(list) = mem.read_vec(big, n as usize) else {
            return Call::fail(Errno::EFAULT);
        };
        let names = darwin_names(&list);
        if a[1] == 0 || a[2] == 0 {
            return Call::done(names.len() as i64, Post::Bsd);
        }
        if (a[2] as usize) < names.len() {
            return Call::fail(Errno::ERANGE);
        }
        if mem.write(a[1], &names).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(names.len() as i64, Post::Bsd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn darwin_names_live_under_user() {
        assert_eq!(
            linux_name(b"com.apple.quarantine"),
            b"user.com.apple.quarantine"
        );
        // A Linux task's own namespaces aren't listed; `user.` alone names
        // nothing.
        let list = b"user.com.apple.FinderInfo\0security.capability\0user.note\0trusted.x\0user.\0";
        assert_eq!(darwin_names(list), b"com.apple.FinderInfo\0note\0");
        assert_eq!(darwin_names(b""), b"");
    }
}
