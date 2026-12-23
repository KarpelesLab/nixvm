//! `sysctl`'s process table: `kern.proc.*` (`struct kinfo_proc`, what
//! `ps`, `top` and `pgrep` list processes from) and `kern.procargs` /
//! `kern.procargs2` (a process's arguments, what they print as its
//! command).
//!
//! `struct kinfo_proc` is the same on arm64 and x86-64: both are LP64 with
//! the same alignments, so one layout serves ([`KINFO_LEN`] bytes).
//!
//! A process's environment is not kept once it runs, so `procargs` ends
//! after the arguments; and its `kinfo_proc` carries no addresses or
//! signal masks, which are the kernel's own.

use super::procs::{Proc, State};
use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::errno::Errno;
use crate::vcpu::GuestMemory;

/// `sizeof(struct kinfo_proc)`.
pub(super) const KINFO_LEN: usize = 648;
/// Where `kp_eproc` starts in it.
const EPROC: usize = 296;

/// `KERN_PROC`, `KERN_PROCARGS`, `KERN_PROCARGS2`: second-level names
/// under `CTL_KERN`.
pub(super) const KERN_PROC: i32 = 14;
pub(super) const KERN_PROCARGS: i32 = 38;
pub(super) const KERN_PROCARGS2: i32 = 49;

/// What `kern.proc` selects by.
const BY_ALL: i32 = 0;
const BY_PID: i32 = 1;
const BY_PGRP: i32 = 2;
const BY_SESSION: i32 = 3;
const BY_TTY: i32 = 4;
const BY_UID: i32 = 5;
const BY_RUID: i32 = 6;

/// `p_flag`: `P_CONTROLT`, `P_LP64`, `P_SYSTEM`, `P_EXEC`.
const P_CONTROLT: u32 = 0x2;
const P_LP64: u32 = 0x4;
const P_SYSTEM: u32 = 0x200;
const P_EXEC: u32 = 0x4000;
/// `e_flag`: `EPROC_CTTY`, `EPROC_SLEADER`.
const EPROC_CTTY: u32 = 0x1;
const EPROC_SLEADER: u32 = 0x2;
/// `NODEV`: no terminal.
const NODEV: u32 = u32::MAX;
/// `PUSER`: a user process's base priority.
const PUSER: u8 = 31;
/// The entries a size asked for ahead leaves room for: processes started
/// before the table is read.
const SLOP: usize = 5;
/// `kern.argmax`: the most a process's arguments take.
const ARGMAX: usize = 1_048_576;

/// The processes of `all` that `kern.proc`'s `what` (with `arg`) selects;
/// `None` for a selector there is none of.
pub(super) fn select(all: Vec<Proc>, what: i32, arg: Option<i32>) -> Option<Vec<Proc>> {
    let by = |keep: &dyn Fn(&Proc, i32) -> bool| {
        let arg = arg?;
        Some(all.iter().filter(|p| keep(p, arg)).cloned().collect())
    };
    match what {
        BY_ALL => Some(all),
        BY_PID => by(&|p, v| p.pid == v),
        BY_PGRP => by(&|p, v| p.pgid == v),
        BY_SESSION => by(&|p, v| p.sid == v),
        BY_TTY => by(&|p, v| p.tty == Some(v as u32)),
        BY_UID => by(&|p, v| p.uid == v as u32),
        BY_RUID => by(&|p, v| p.ruid == v as u32),
        _ => None,
    }
}

/// `struct kinfo_proc` for `p`.
pub(super) fn kinfo_proc(p: &Proc) -> [u8; KINFO_LEN] {
    let mut k = [0u8; KINFO_LEN];
    let mut put = |at: usize, v: &[u8]| k[at..at + v.len()].copy_from_slice(v);
    // kp_proc (`struct extern_proc`). p_un.p_starttime: a timeval.
    put(0, &(p.start as i64).to_le_bytes());
    put(8, &p.start_usec.to_le_bytes());
    let mut flag = P_LP64 | P_EXEC;
    if p.tty.is_some() {
        flag |= P_CONTROLT;
    }
    if p.is_launchd() {
        flag |= P_SYSTEM;
    }
    put(32, &flag.to_le_bytes()); // p_flag
    put(36, &[p.state as u8]); // p_stat
    put(40, &p.pid.to_le_bytes()); // p_pid
    put(240, &[PUSER, PUSER, p.nice as i8 as u8]); // p_priority, p_usrpri, p_nice
    put(243, &p.comm()); // p_comm: 16 bytes and a NUL
    put(280, &(p.xstatus as u16).to_le_bytes()); // p_xstat
    // kp_eproc. e_pcred (`struct _pcred`): the real and saved ids.
    let e = EPROC;
    put(e + 16 + 80, &p.ruid.to_le_bytes());
    put(e + 16 + 84, &p.svuid.to_le_bytes());
    put(e + 16 + 88, &p.rgid.to_le_bytes());
    put(e + 16 + 92, &p.svgid.to_le_bytes());
    put(e + 16 + 96, &1u32.to_le_bytes()); // p_refcnt
    // e_ucred (`struct _ucred`): the effective ones; the first of its 16
    // groups is the effective group.
    let u = e + 120;
    put(u, &1u32.to_le_bytes()); // cr_ref
    put(u + 4, &p.uid.to_le_bytes());
    let groups: Vec<u32> = std::iter::once(p.gid)
        .chain(p.groups.iter().copied().filter(|&g| g != p.gid))
        .take(16)
        .collect();
    put(u + 8, &(groups.len() as i16).to_le_bytes());
    for (i, g) in groups.iter().enumerate() {
        put(u + 12 + i * 4, &g.to_le_bytes());
    }
    put(e + 264, &p.ppid.to_le_bytes()); // e_ppid
    put(e + 268, &p.pgid.to_le_bytes()); // e_pgid
    put(e + 276, &p.tty.unwrap_or(NODEV).to_le_bytes()); // e_tdev
    put(e + 280, &p.tpgid.to_le_bytes()); // e_tpgid
    let mut eflag = 0;
    if p.tty.is_some() {
        eflag |= EPROC_CTTY;
    }
    if p.leader {
        eflag |= EPROC_SLEADER;
    }
    put(e + 316, &eflag.to_le_bytes()); // e_flag
    k
}

/// What `kern.procargs` (`KERN_PROCARGS`) holds for `p`: its program's
/// path, NULs up to a word boundary, then its arguments, a NUL after each.
/// `kern.procargs2` puts the argument count before it.
pub(super) fn procargs(p: &Proc, with_count: bool) -> Vec<u8> {
    let argv = p.argv();
    let mut out = Vec::new();
    if with_count {
        out.extend_from_slice(&(argv.len() as i32).to_le_bytes());
    }
    let start = out.len();
    out.extend_from_slice(p.exe.as_bytes());
    out.push(0);
    while (out.len() - start) % 8 != 0 {
        out.push(0);
    }
    for arg in argv {
        out.extend_from_slice(arg);
        out.push(0);
    }
    out.truncate(ARGMAX);
    out
}

impl Kernel {
    /// `sysctl({CTL_KERN, KERN_PROC, what[, arg]})`: `rest` is the name
    /// after `KERN_PROC`; `oldp`/`oldlenp` as `sysctl` has them.
    pub(super) fn darwin_kern_proc(
        &self,
        cx: &ServiceCtx,
        rest: &[i32],
        oldp: u64,
        oldlenp: u64,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(&what) = rest.first() else {
            return Call::fail(Errno::EINVAL);
        };
        // A selector without what it selects by is not a name.
        if what != BY_ALL && (BY_PID..=BY_RUID).contains(&what) && rest.len() < 2 {
            return Call::fail(Errno::EINVAL);
        }
        let Some(procs) = select(self.darwin_procs(cx, mem), what, rest.get(1).copied()) else {
            self.note_unsupported("Darwin kern.proc selector", what as u64);
            return Call::fail(Errno::EINVAL);
        };
        if oldlenp == 0 {
            return Call::done(0, Post::Bsd);
        }
        if oldp == 0 {
            let need = (procs.len() + SLOP) * KINFO_LEN;
            return match mem.write_u64(oldlenp, need as u64) {
                Ok(()) => Call::done(0, Post::Bsd),
                Err(_) => Call::fail(Errno::EFAULT),
            };
        }
        let Ok(room) = mem.read_u64(oldlenp) else {
            return Call::fail(Errno::EFAULT);
        };
        // Whole entries only: as many as fit.
        let fit = (room as usize / KINFO_LEN).min(procs.len());
        let bytes: Vec<u8> = procs[..fit].iter().flat_map(kinfo_proc).collect();
        if mem.write(oldp, &bytes).is_err() || mem.write_u64(oldlenp, bytes.len() as u64).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        if fit < procs.len() {
            return Call::fail(Errno::ENOMEM);
        }
        Call::done(0, Post::Bsd)
    }

    /// `sysctl({CTL_KERN, KERN_PROCARGS | KERN_PROCARGS2, pid})`: the
    /// arguments of a process of the caller's own user (any, for root).
    /// The buffer gets what fits, as XNU hands it out.
    pub(super) fn darwin_procargs(
        &self,
        cx: &ServiceCtx,
        with_count: bool,
        rest: &[i32],
        oldp: u64,
        oldlenp: u64,
        mem: &mut GuestMemory,
    ) -> Call {
        let [pid] = rest else {
            return Call::fail(Errno::EINVAL);
        };
        // No such process, a zombie, launchd and another user's: all the
        // same answer.
        let Some(p) = self.darwin_proc(cx, *pid, mem) else {
            return Call::fail(Errno::EINVAL);
        };
        let me = cx.cur.creds.euid;
        if p.is_launchd() || p.state == State::Zombie || (me != 0 && me != p.ruid) {
            return Call::fail(Errno::EINVAL);
        }
        let bytes = procargs(&p, with_count);
        if oldlenp == 0 {
            return Call::done(0, Post::Bsd);
        }
        if oldp == 0 {
            return match mem.write_u64(oldlenp, bytes.len() as u64) {
                Ok(()) => Call::done(0, Post::Bsd),
                Err(_) => Call::fail(Errno::EFAULT),
            };
        }
        let Ok(room) = mem.read_u64(oldlenp) else {
            return Call::fail(Errno::EFAULT);
        };
        let n = (room as usize).min(bytes.len());
        if mem.write(oldp, &bytes[..n]).is_err() || mem.write_u64(oldlenp, n as u64).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(0, Post::Bsd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proc(pid: i32) -> Proc {
        Proc {
            pid,
            ppid: 1,
            pgid: pid,
            sid: 2,
            uid: 501,
            ruid: 502,
            svuid: 503,
            gid: 20,
            rgid: 21,
            svgid: 22,
            groups: vec![20, 12, 61],
            nice: -5,
            exe: "/bin/sleep".into(),
            args: b"sleep\x00100\0".to_vec(),
            state: State::Sleep,
            xstatus: 0,
            tty: Some((136 << 24) | 3),
            tpgid: 7,
            leader: pid == 2,
            start: 1_700_000_000,
            start_usec: 0,
            cpu_ns: 0,
            nfiles: 3,
            threads: 1,
            vsize: 0,
            serial: 9,
            tgid: pid - 1,
        }
    }

    fn u32_at(k: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(k[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn kinfo_proc_fields_sit_where_the_sdk_puts_them() {
        let k = kinfo_proc(&proc(2));
        assert_eq!(k.len(), 648);
        // kp_proc.
        assert_eq!(&k[0..8], &1_700_000_000i64.to_le_bytes());
        assert_eq!(u32_at(&k, 32), P_LP64 | P_EXEC | P_CONTROLT);
        assert_eq!(k[36], 3); // SSLEEP
        assert_eq!(u32_at(&k, 40), 2);
        assert_eq!(k[242] as i8, -5);
        assert_eq!(&k[243..249], b"sleep\0");
        // kp_eproc: real and saved ids, then the effective credentials.
        assert_eq!(u32_at(&k, 296 + 96), 502);
        assert_eq!(u32_at(&k, 296 + 100), 503);
        assert_eq!(u32_at(&k, 296 + 104), 21);
        assert_eq!(u32_at(&k, 296 + 108), 22);
        assert_eq!(u32_at(&k, 296 + 124), 501);
        assert_eq!(&k[296 + 128..296 + 130], &3i16.to_le_bytes());
        assert_eq!(u32_at(&k, 296 + 132), 20);
        assert_eq!(u32_at(&k, 296 + 136), 12);
        assert_eq!(u32_at(&k, 296 + 140), 61);
        assert_eq!(u32_at(&k, 296 + 264), 1);
        assert_eq!(u32_at(&k, 296 + 268), 2);
        assert_eq!(u32_at(&k, 296 + 276), (136 << 24) | 3);
        assert_eq!(u32_at(&k, 296 + 280), 7);
        assert_eq!(u32_at(&k, 296 + 316), EPROC_CTTY | EPROC_SLEADER);
        // No terminal is NODEV.
        let mut p = proc(3);
        p.tty = None;
        let k = kinfo_proc(&p);
        assert_eq!(u32_at(&k, 296 + 276), u32::MAX);
        assert_eq!(u32_at(&k, 296 + 316), 0);
    }

    #[test]
    fn kern_proc_selects_processes() {
        let all = || vec![proc(2), proc(3), proc(4)];
        let pids = |v: Option<Vec<Proc>>| v.map(|v| v.iter().map(|p| p.pid).collect::<Vec<_>>());
        assert_eq!(pids(select(all(), BY_ALL, None)), Some(vec![2, 3, 4]));
        assert_eq!(pids(select(all(), BY_PID, Some(3))), Some(vec![3]));
        assert_eq!(pids(select(all(), BY_PID, Some(9))), Some(vec![]));
        assert_eq!(pids(select(all(), BY_PGRP, Some(4))), Some(vec![4]));
        assert_eq!(
            pids(select(all(), BY_SESSION, Some(2))),
            Some(vec![2, 3, 4])
        );
        assert_eq!(
            pids(select(all(), BY_TTY, Some((136 << 24) | 3))),
            Some(vec![2, 3, 4])
        );
        assert_eq!(pids(select(all(), BY_UID, Some(501))), Some(vec![2, 3, 4]));
        assert_eq!(pids(select(all(), BY_RUID, Some(501))), Some(vec![]));
        // A selector with nothing to select by, and one there is none of.
        assert_eq!(pids(select(all(), BY_PID, None)), None);
        assert_eq!(pids(select(all(), 7, Some(1))), None);
    }

    #[test]
    fn procargs_is_the_program_then_its_arguments() {
        let p = proc(2);
        let two = procargs(&p, true);
        assert_eq!(&two[..4], &2i32.to_le_bytes());
        // "/bin/sleep" and NULs to 16 bytes, then the arguments.
        assert_eq!(&two[4..20], b"/bin/sleep\0\0\0\0\0\0");
        assert_eq!(&two[20..], b"sleep\x00100\0");
        assert_eq!(procargs(&p, false), &two[4..]);
    }
}
