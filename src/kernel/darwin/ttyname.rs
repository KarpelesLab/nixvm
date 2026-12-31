//! A pseudo-terminal's name, Darwin's way: `/dev/ttysNNN`.
//!
//! nixvm's pty slaves are Linux's, `/dev/pts/N`. Darwin's `ttyname(3)`
//! names a terminal by looking through `/dev` itself for the character
//! device with its number — it never looks below — and `ps`, `tty`, `who`
//! and a shell's `$TTY` all go through it. So a Darwin task is shown each
//! live slave in `/dev` as `ttysNNN`, is told that name for it (`ptsname`,
//! `F_GETPATH`), and may use it where a path goes: the calls a terminal's
//! name is given to (`open`, `stat`, `access`, `chmod`, `chown`,
//! `getattrlist`) take it for `/dev/pts/N`.

use super::{Call, Kernel, Post, SCRATCH_BIG, SCRATCH_LEN, ServiceCtx, is_err};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::darwin::abi::{self, sys};
use crate::kernel::Fd;
use crate::vcpu::{GuestMemory, Vcpu};

/// Where in the scratch area a translated name goes: clear of what the
/// handlers of the calls below keep there.
const SCRATCH_TTY: u64 = 0xe0;
/// A directory position past any entry: `/dev`'s, once its terminals have
/// been listed.
const LISTED: u64 = 0x7fff_0000;
/// `DT_CHR`.
const DT_CHR: u8 = 2;

/// The calls that take a terminal's name, and which argument it is.
const PATH_ARG: [(u64, usize); 14] = [
    (sys::OPEN, 0),
    (sys::OPEN_NOCANCEL, 0),
    (sys::OPENAT, 1),
    (sys::OPENAT_NOCANCEL, 1),
    (sys::STAT64, 0),
    (sys::LSTAT64, 0),
    (sys::FSTATAT64, 1),
    (sys::ACCESS, 0),
    (sys::FACCESSAT, 1),
    (sys::CHMOD, 0),
    (sys::CHOWN, 0),
    (sys::LCHOWN, 0),
    (sys::GETATTRLIST, 0),
    (sys::GETATTRLISTAT, 1),
];

/// Slave `n`'s name in `/dev`.
pub(super) fn leaf(n: usize) -> String {
    format!("ttys{n:03}")
}

/// Slave `n`'s path, as a Darwin task knows it.
pub(super) fn path(n: usize) -> String {
    format!("/dev/{}", leaf(n))
}

/// The slave a Darwin path names: `/dev/ttys` and its number, nothing else.
pub(super) fn slave_of(path: &[u8]) -> Option<usize> {
    let digits = path.strip_prefix(b"/dev/ttys")?;
    if digits.len() < 3 || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(digits).ok()?.parse().ok()
}

impl Kernel {
    /// Call `nr`'s arguments, a terminal's Darwin name among them made the
    /// kernel's (written to the scratch area).
    pub(super) fn darwin_tty_path(
        &self,
        cx: &mut ServiceCtx,
        nr: u64,
        mut a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> [u64; 8] {
        let Some(&(_, i)) = PATH_ARG.iter().find(|(n, _)| *n == nr) else {
            return a;
        };
        // A name read short of its NUL is some longer path.
        const LONGEST: usize = 24;
        let Some(n) = mem
            .read_cstr(a[i], LONGEST)
            .ok()
            .filter(|p| p.len() < LONGEST)
            .and_then(|p| slave_of(&p))
        else {
            return a;
        };
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return a;
        };
        if mem
            .write(s + SCRATCH_TTY, format!("/dev/pts/{n}\0").as_bytes())
            .is_ok()
        {
            a[i] = s + SCRATCH_TTY;
        }
        a
    }

    /// Whether descriptor `fd` is `/dev`, open as a directory.
    pub(super) fn darwin_is_dev_dir(cx: &ServiceCtx, fd: u64) -> bool {
        matches!(cx.cur.fds.get(fd as i32), Some(Fd::Dir { path, .. })
            if Self::as_seen_from_root(cx, &path.get()) == "/dev")
    }

    /// `getdirentries64` on `/dev` (`a` its arguments, `start` where the
    /// directory is at): its entries, and after the last of them one for
    /// each live pseudo-terminal.
    pub(super) fn darwin_dev_dirents(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        start: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = super::bsd::int(a[0]);
        if start >= LISTED {
            return Call::done(0, Post::Bsd);
        }
        if let Some(denied) = self.darwin_denied(cx, Sysno::Getdents64, mem) {
            return denied;
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let scratch = s + SCRATCH_BIG;
        let room = a[2].min(SCRATCH_LEN - SCRATCH_BIG);
        let n = self.darwin_sys(
            cx,
            Sysno::Getdents64,
            [fd, scratch, room, 0, 0, 0],
            vcpu,
            mem,
        );
        if is_err(n) {
            return Call::done(n, Post::Bsd);
        }
        if n > 0 {
            let (x0, _, failed) =
                self.darwin_dirents(cx, fd, a[1], a[2], scratch, a[3], start, n, vcpu, mem);
            let ret = x0 as i64;
            return Call::done(if failed { -ret } else { ret }, Post::Bsd);
        }
        // Past the directory's own entries: the terminals, all at once.
        let live = self.ptys.lock().unwrap().live();
        let mut out = Vec::new();
        for n in live {
            let ino = self
                .vfs_for(cx)
                .stat(&format!("/dev/pts/{n}"))
                .map_or(0, |attrs| attrs.inode);
            let rec = abi::dirent64(ino, LISTED, DT_CHR, leaf(n).as_bytes());
            if out.len() + rec.len() > a[2] as usize {
                break;
            }
            out.extend_from_slice(&rec);
        }
        let r = self.darwin_sys(cx, Sysno::Lseek, [fd, LISTED, 0, 0, 0, 0], vcpu, mem);
        if is_err(r) {
            return Call::done(r, Post::Bsd);
        }
        if mem.write(a[1], &out).is_err() || (a[3] != 0 && mem.write_u64(a[3], start).is_err()) {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(out.len() as i64, Post::Bsd)
    }

    /// `F_GETPATH` on a pseudo-terminal's slave: its Darwin name.
    pub(super) fn darwin_tty_getpath(
        cx: &ServiceCtx,
        fd: u64,
        user: u64,
        mem: &mut GuestMemory,
    ) -> Option<Call> {
        let Some(Fd::PtySlave(n)) = cx.cur.fds.get(fd as i32) else {
            return None;
        };
        let name = format!("{}\0", path(*n));
        Some(match mem.write(user, name.as_bytes()) {
            Ok(()) => Call::done(0, Post::Bsd),
            Err(_) => Call::fail(Errno::EFAULT),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slave_has_a_darwin_name() {
        assert_eq!(path(0), "/dev/ttys000");
        assert_eq!(path(42), "/dev/ttys042");
        assert_eq!(path(1234), "/dev/ttys1234");
        assert_eq!(slave_of(b"/dev/ttys000"), Some(0));
        assert_eq!(slave_of(b"/dev/ttys042"), Some(42));
        assert_eq!(slave_of(b"/dev/ttys1234"), Some(1234));
        // Not one: another device, too few digits, something below.
        assert_eq!(slave_of(b"/dev/tty"), None);
        assert_eq!(slave_of(b"/dev/ttys1"), None);
        assert_eq!(slave_of(b"/dev/ttys00x"), None);
        assert_eq!(slave_of(b"/dev/ttys000/x"), None);
        assert_eq!(slave_of(b"/dev/pts/0"), None);
    }
}
