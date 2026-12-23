//! `fcntl`'s commands that take a structure: record locks (`F_GETLK`,
//! `F_SETLK`, `F_SETLKW` and the open-file-description ones, `F_OFD_*`),
//! `F_PREALLOCATE` and `F_PUNCHHOLE`.
//!
//! Darwin's `struct flock` has the fields in another order than Linux's
//! (`l_start`, `l_len`, `l_pid`, `l_type`, `l_whence`), and its lock types
//! are `F_RDLCK` 1, `F_UNLCK` 2, `F_WRLCK` 3 (Linux: 0, 2, 1). The locks
//! themselves are the kernel's own (`kernel::fcntl`), shared with Linux
//! tasks.
//!
//! The timed waits (`F_SETLKWTIMEOUT`, `F_OFD_SETLKWTIMEOUT`) aren't
//! there: counted as unsupported.

use super::files::{After, LinuxStat, SCRATCH_AUX};
use super::{Call, Kernel, Post, ServiceCtx, is_err};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::vcpu::{GuestMemory, Vcpu};

/// `sizeof(struct flock)`: Darwin's, and Linux's.
const DARWIN_LEN: usize = 24;
const LINUX_LEN: usize = 32;
/// Darwin's commands.
const F_GETLK: u64 = 7;
const F_SETLK: u64 = 8;
const F_SETLKW: u64 = 9;
const F_PREALLOCATE: u64 = 42;
const F_OFD_SETLK: u64 = 90;
const F_OFD_SETLKW: u64 = 91;
const F_OFD_GETLK: u64 = 92;
const F_PUNCHHOLE: u64 = 99;
/// `F_PEOFPOSMODE`, `F_VOLPOSMODE`: where `F_PREALLOCATE` allocates from.
const F_PEOFPOSMODE: u32 = 3;
const F_VOLPOSMODE: u32 = 4;
/// Linux's `FALLOC_FL_KEEP_SIZE`, `FALLOC_FL_PUNCH_HOLE`.
const KEEP_SIZE: u64 = 1;
const PUNCH_HOLE: u64 = 2;

/// A Darwin `struct flock` as Linux's (`l_type`, `l_whence`, `l_start`,
/// `l_len`, `l_pid`): `None` for a lock type there isn't. `ofd` locks
/// belong to no process: their `l_pid` must read 0.
pub(super) fn to_linux(d: &[u8], ofd: bool) -> Option<[u8; LINUX_LEN]> {
    let kind: i16 = match i16::from_le_bytes([d[20], d[21]]) {
        1 => 0,
        2 => 2,
        3 => 1,
        _ => return None,
    };
    let mut l = [0u8; LINUX_LEN];
    l[0..2].copy_from_slice(&kind.to_le_bytes());
    l[2..4].copy_from_slice(&d[22..24]);
    l[8..16].copy_from_slice(&d[0..8]);
    l[16..24].copy_from_slice(&d[8..16]);
    if !ofd {
        l[24..28].copy_from_slice(&d[16..20]);
    }
    Some(l)
}

/// A Linux `struct flock` (as `F_GETLK` filled it in) as Darwin's, its
/// `l_pid` the Darwin process ID.
pub(super) fn from_linux(l: &[u8]) -> [u8; DARWIN_LEN] {
    let kind: i16 = match i16::from_le_bytes([l[0], l[1]]) {
        0 => 1,
        1 => 3,
        _ => 2,
    };
    let pid = i32::from_le_bytes(l[24..28].try_into().unwrap());
    let pid = crate::darwin::abi::pid_from_linux(i64::from(pid)) as i32;
    let mut d = [0u8; DARWIN_LEN];
    d[0..8].copy_from_slice(&l[8..16]);
    d[8..16].copy_from_slice(&l[16..24]);
    d[16..20].copy_from_slice(&pid.to_le_bytes());
    d[20..22].copy_from_slice(&kind.to_le_bytes());
    d[22..24].copy_from_slice(&l[2..4]);
    d
}

impl Kernel {
    /// `fcntl(fd, cmd, arg)` for the commands of this module: `None` for
    /// any other.
    pub(super) fn darwin_fcntl_struct(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        cmd: u64,
        arg: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<Call> {
        // (Linux's command, an open-file-description lock, a query.)
        let (linux, ofd, get) = match cmd {
            F_GETLK => (5, false, true),
            F_SETLK => (6, false, false),
            F_SETLKW => (7, false, false),
            F_OFD_GETLK => (36, true, true),
            F_OFD_SETLK => (37, true, false),
            F_OFD_SETLKW => (38, true, false),
            F_PREALLOCATE => return Some(self.darwin_preallocate(cx, fd, arg, vcpu, mem)),
            F_PUNCHHOLE => {
                // fpunchhole_t: flags, reserved, offset, length.
                let (Ok(off), Ok(len)) = (mem.read_u64(arg + 8), mem.read_u64(arg + 16)) else {
                    return Some(Call::fail(Errno::EFAULT));
                };
                return Some(Call::linux(
                    Sysno::Fallocate,
                    [fd, PUNCH_HOLE | KEEP_SIZE, off, len, 0, 0],
                    Post::Zero,
                ));
            }
            _ => return None,
        };
        let Ok(d) = mem.read_vec(arg, DARWIN_LEN) else {
            return Some(Call::fail(Errno::EFAULT));
        };
        let Some(l) = to_linux(&d, ofd) else {
            return Some(Call::fail(Errno::EINVAL));
        };
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Some(Call::fail(Errno::ENOMEM));
        };
        let at = s + SCRATCH_AUX;
        if mem.write(at, &l).is_err() {
            return Some(Call::fail(Errno::EFAULT));
        }
        let post = if get {
            Post::After(After::Flock {
                user: arg,
                scratch: at,
            })
        } else {
            Post::Zero
        };
        Some(Call::linux(Sysno::Fcntl, [fd, linux, at, 0, 0, 0], post))
    }

    /// `F_PREALLOCATE`: room for `fst_length` more bytes past the end of
    /// the file, whose size stays; how much was found goes in
    /// `fst_bytesalloc`. (`fstore_t`: flags, posmode, offset, length,
    /// bytesalloc.)
    fn darwin_preallocate(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        arg: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Ok(raw) = mem.read_vec(arg, 32) else {
            return Call::fail(Errno::EFAULT);
        };
        let mode = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let offset = i64::from_le_bytes(raw[8..16].try_into().unwrap());
        let length = i64::from_le_bytes(raw[16..24].try_into().unwrap());
        // From the end of the file (no offset), or a place on the volume a
        // filesystem here has no say over: the end of the file too.
        if length < 0
            || !matches!(mode, F_PEOFPOSMODE | F_VOLPOSMODE)
            || (mode == F_PEOFPOSMODE && offset != 0)
        {
            return Call::fail(Errno::EINVAL);
        }
        if let Some(denied) = self.darwin_denied(cx, Sysno::Fallocate, mem) {
            return denied;
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let st: LinuxStat = match self.darwin_lstat(cx, fd, 0, 0, s + SCRATCH_AUX, vcpu, mem) {
            Ok(st) => st,
            Err(e) => return Call::done(e, Post::Bsd),
        };
        if length > 0 {
            let a = [fd, KEEP_SIZE, st.size(), length as u64, 0, 0];
            let r = self.darwin_sys(cx, Sysno::Fallocate, a, vcpu, mem);
            if is_err(r) {
                return Call::done(r, Post::Bsd);
            }
        }
        if mem.write_u64(arg + 24, length as u64).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(0, Post::Bsd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn darwin(start: i64, len: i64, pid: i32, kind: i16, whence: i16) -> [u8; DARWIN_LEN] {
        let mut d = [0u8; DARWIN_LEN];
        d[0..8].copy_from_slice(&start.to_le_bytes());
        d[8..16].copy_from_slice(&len.to_le_bytes());
        d[16..20].copy_from_slice(&pid.to_le_bytes());
        d[20..22].copy_from_slice(&kind.to_le_bytes());
        d[22..24].copy_from_slice(&whence.to_le_bytes());
        d
    }

    #[test]
    fn a_flock_changes_field_order_and_lock_numbers() {
        // F_WRLCK (3) on bytes 100..150 from SEEK_SET.
        let l = to_linux(&darwin(100, 50, 0, 3, 0), false).unwrap();
        assert_eq!(i16::from_le_bytes([l[0], l[1]]), 1, "Linux's F_WRLCK");
        assert_eq!(i64::from_le_bytes(l[8..16].try_into().unwrap()), 100);
        assert_eq!(i64::from_le_bytes(l[16..24].try_into().unwrap()), 50);
        // F_RDLCK (1) is Linux's 0, F_UNLCK (2) its 2; 0 is no lock type.
        assert_eq!(
            to_linux(&darwin(0, 0, 0, 1, 2), false).unwrap()[..4],
            [0, 0, 2, 0]
        );
        assert_eq!(to_linux(&darwin(0, 0, 0, 2, 0), false).unwrap()[0], 2);
        assert!(to_linux(&darwin(0, 0, 0, 0, 0), false).is_none());
        // An OFD lock's l_pid reads 0 whatever the caller left there.
        assert_eq!(
            to_linux(&darwin(0, 0, 77, 1, 0), true).unwrap()[24..28],
            [0; 4]
        );
    }

    #[test]
    fn a_conflicting_lock_comes_back_with_darwins_pid() {
        // Linux's answer: a read lock (0) held by process 5 on 10..14.
        let mut l = [0u8; LINUX_LEN];
        l[8..16].copy_from_slice(&10i64.to_le_bytes());
        l[16..24].copy_from_slice(&4i64.to_le_bytes());
        l[24..28].copy_from_slice(&5i32.to_le_bytes());
        assert_eq!(from_linux(&l), darwin(10, 4, 6, 1, 0));
        // No conflict: F_UNLCK, the rest as it was. An OFD lock's holder
        // is -1.
        l[0] = 2;
        l[24..28].copy_from_slice(&(-1i32).to_le_bytes());
        assert_eq!(from_linux(&l), darwin(10, 4, -1, 2, 0));
    }
}
