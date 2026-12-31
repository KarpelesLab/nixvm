//! The processes a Darwin task can see, as `sysctl`'s `kern.proc` and
//! `proc_info` tell of them: one [`Proc`] each, numbered as the task
//! numbers them (its PID namespace's numbers, one up: see
//! [`abi::PID_SHIFT`]), with the launchd at 1 every process here descends
//! from.
//!
//! What the kernel doesn't keep is said as it is: a process's start is the
//! sandbox's (no task records its own), its resident size is all it has
//! mapped.

use super::{Kernel, ServiceCtx};
use crate::darwin::abi;
use crate::kernel::ctty::{Ctty, sid_of};
use crate::kernel::{FdTable, ProcInfo, RunState, Shared, pgid_of};
use crate::vcpu::GuestMemory;

/// `p_stat`: a process's state (`SRUN`, `SSLEEP`, `SSTOP`, `SZOMB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum State {
    Run = 2,
    Sleep = 3,
    Stop = 4,
    Zombie = 5,
}

/// Darwin's major number for the console and for pty slaves: Linux's, kept
/// (`/dev/console` is 5:1, `/dev/pts/N` 136:N), as `stat` reports them.
const fn tty_dev(major: u32, minor: u32) -> u32 {
    (major << 24) | (minor & 0xff_ffff)
}

/// One process, as a Darwin task sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Proc {
    pub pid: i32,
    pub ppid: i32,
    pub pgid: i32,
    pub sid: i32,
    pub uid: u32,
    pub ruid: u32,
    pub svuid: u32,
    pub gid: u32,
    pub rgid: u32,
    pub svgid: u32,
    /// Supplementary groups.
    pub groups: Vec<u32>,
    pub nice: i32,
    /// Its program's path, from the task's root.
    pub exe: String,
    /// Its arguments, each ended by a NUL.
    pub args: Vec<u8>,
    pub state: State,
    /// A zombie's `wait` status.
    pub xstatus: u32,
    /// Its controlling terminal's device number, and that terminal's
    /// foreground process group.
    pub tty: Option<u32>,
    pub tpgid: i32,
    /// Whether it leads its session.
    pub leader: bool,
    /// When it started, in seconds since 1970, and the microseconds past.
    pub start: u64,
    pub start_usec: u32,
    /// CPU time it has used, in nanoseconds.
    pub cpu_ns: u64,
    pub nfiles: u32,
    pub threads: u32,
    /// Bytes it has mapped (0 when another CPU has its memory just now).
    /// (Those of them that are resident take counting: only for the one
    /// process asked about, [`Kernel::darwin_resident`].)
    pub vsize: u64,
    /// A number no other process has had.
    pub serial: u64,
    /// The kernel's own number for it (0: launchd, no process here).
    pub tgid: i32,
}

impl Proc {
    /// The launchd at PID 1: no process here, but every one's ancestor.
    fn launchd(start: u64) -> Self {
        Self {
            pid: 1,
            ppid: 0,
            pgid: 1,
            sid: 1,
            uid: 0,
            ruid: 0,
            svuid: 0,
            gid: 0,
            rgid: 0,
            svgid: 0,
            groups: Vec::new(),
            nice: 0,
            exe: "/sbin/launchd".into(),
            args: b"/sbin/launchd\0".to_vec(),
            state: State::Sleep,
            xstatus: 0,
            tty: None,
            tpgid: 0,
            leader: true,
            start,
            start_usec: 0,
            cpu_ns: 0,
            nfiles: 0,
            threads: 1,
            vsize: 0,
            serial: 0,
            tgid: 0,
        }
    }

    /// The program's name: the last component of its path.
    pub(super) fn name(&self) -> &str {
        self.exe.rsplit('/').next().unwrap_or_default()
    }

    /// `p_comm`: the name's first 16 bytes, NUL-padded.
    pub(super) fn comm(&self) -> [u8; 16] {
        let mut c = [0u8; 16];
        let name = self.name().as_bytes();
        let n = name.len().min(15);
        c[..n].copy_from_slice(&name[..n]);
        c
    }

    /// Whether this is the launchd stand-in.
    pub(super) const fn is_launchd(&self) -> bool {
        self.tgid == 0
    }

    /// Its arguments, one by one.
    pub(super) fn argv(&self) -> Vec<&[u8]> {
        let args = self.args.strip_suffix(&[0]).unwrap_or(&self.args);
        if args.is_empty() {
            return Vec::new();
        }
        args.split(|&b| b == 0).collect()
    }
}

/// Task `info`'s descriptor table: checked out into the caller while it
/// runs, in `sh` between another task's slices. `None` while another CPU
/// runs that task.
pub(super) fn fds_of<'a>(
    sh: &'a Shared,
    cx: &'a ServiceCtx,
    info: &'a ProcInfo,
) -> Option<&'a FdTable> {
    if info.files == cx.cur.files {
        return Some(&cx.cur.fds);
    }
    sh.file_tables.get(info.files)?.as_ref()
}

/// Task `info`'s working and root directories (see [`fds_of`]).
pub(super) fn dirs_of(sh: &Shared, cx: &ServiceCtx, info: &ProcInfo) -> (String, String) {
    if info.fs == cx.cur.fs {
        return (cx.cur.cwd.to_string(), cx.cur.root.to_string());
    }
    match sh.cwd_tables.get(info.fs).and_then(Option::as_ref) {
        Some(fs) => (fs.cwd.to_string(), fs.root.to_string()),
        None => (info.cwd.to_string(), info.root.to_string()),
    }
}

impl Kernel {
    /// The number a Darwin task knows the kernel's process `global` by: 0
    /// for one outside its PID namespace.
    pub(super) fn darwin_pid(&self, cx: &ServiceCtx, global: i32) -> i32 {
        abi::pid_from_linux(i64::from(self.visible_pid(cx, global))) as i32
    }

    /// When the sandbox started, in seconds since 1970: what every
    /// process's start is told as.
    pub(super) fn darwin_boot_secs() -> u64 {
        Self::darwin_boot_time().as_secs()
    }

    /// When the sandbox started, since 1970: what the VM's clock counts
    /// from.
    fn darwin_boot_time() -> std::time::Duration {
        static BOOT: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
        *BOOT.get_or_init(|| crate::clock::now_unix().saturating_sub(crate::clock::now_monotonic()))
    }

    /// Every process the task can see, launchd first, then by PID. `mem`
    /// is the caller's own memory.
    pub(super) fn darwin_procs(&self, cx: &ServiceCtx, mem: &GuestMemory) -> Vec<Proc> {
        let start = Self::darwin_boot_secs();
        let sh = self.shared.lock().unwrap();
        // SMP leaves an in-flight stand-in for the current task.
        let all: Vec<&ProcInfo> = sh
            .procs
            .iter()
            .flatten()
            .map(|p| &p.info)
            .filter(|i| i.pid != cx.cur.pid)
            .chain([&cx.cur])
            .collect();
        // Each one's terminal and that terminal's foreground group, read
        // with the pty table held and nothing else taken under it.
        let terminals: Vec<(Ctty, i32)> = {
            let ptys = self.ptys.lock().unwrap();
            let of = |info: &&ProcInfo| match self.ctty_in(&ptys, info) {
                Ctty::Pty(n) => (Ctty::Pty(n), ptys.fg_pgrp(n)),
                other => (other, 0),
            };
            all.iter().map(of).collect()
        };
        let mut out = vec![Proc::launchd(start)];
        for (info, &(ctty, fg)) in all.iter().zip(&terminals).filter(|(i, _)| !i.is_thread) {
            let pid = self.darwin_pid(cx, info.tgid);
            if pid == 0 {
                continue;
            }
            let (tty, tpgid) = match ctty {
                Ctty::None => (None, 0),
                Ctty::Console => (Some(tty_dev(5, 1)), 0),
                Ctty::Pty(n) => (Some(tty_dev(136, n as u32)), self.darwin_pid(cx, fg)),
            };
            let threads = all
                .iter()
                .filter(|t| t.tgid == info.tgid && !matches!(t.run, RunState::Zombie(_)))
                .count();
            let cpu_ns: u128 = all
                .iter()
                .filter(|t| t.tgid == info.tgid)
                .map(|t| t.cpu_ns)
                .sum();
            let vsize = if info.mm == cx.cur.mm {
                mem.mapped_bytes()
            } else {
                // Another task's memory is only ever tried: its lock sorts
                // before the one held here.
                sh.spaces
                    .get(info.mm)
                    .and_then(|s| s.try_lock().ok().map(|m| m.mapped_bytes()))
                    .unwrap_or(0)
            };
            // A Darwin process says when it started; any other is as old
            // as the VM.
            let born = info
                .darwin
                .as_ref()
                .map_or_else(Default::default, |d| d.born);
            let started = Self::darwin_boot_time() + born;
            let (state, xstatus) = match info.run {
                _ if info.pid == cx.cur.pid => (State::Run, 0),
                RunState::Running if info.asleep() => (State::Sleep, 0),
                RunState::Running => (State::Run, 0),
                RunState::Stopped(_) | RunState::Traced => (State::Stop, 0),
                RunState::Zombie(cause) => (State::Zombie, cause.wait_status()),
            };
            let c = &info.creds;
            let sid = sid_of(info);
            out.push(Proc {
                pid,
                // A parent outside the namespace, or none: launchd.
                ppid: self.darwin_pid(cx, info.ppid).max(1),
                pgid: self.darwin_pid(cx, pgid_of(info)),
                sid: self.darwin_pid(cx, sid),
                uid: c.euid,
                ruid: c.ruid,
                svuid: c.suid,
                gid: c.egid,
                rgid: c.rgid,
                svgid: c.sgid,
                groups: info.groups.clone(),
                nice: info.nice,
                exe: Self::as_seen_from_root(cx, &info.exe),
                args: info.cmdline.clone(),
                state,
                xstatus,
                tty,
                tpgid,
                leader: sid == info.tgid,
                start: started.as_secs(),
                start_usec: started.subsec_micros(),
                cpu_ns: cpu_ns.min(u128::from(u64::MAX)) as u64,
                nfiles: fds_of(&sh, cx, info).map_or(0, |t| t.len() as u32),
                threads: threads as u32,
                vsize,
                serial: info.serial,
                tgid: info.tgid,
            });
        }
        out[1..].sort_by_key(|p| p.pid);
        out
    }

    /// The process the task calls `pid`, if it can see one.
    pub(super) fn darwin_proc(&self, cx: &ServiceCtx, pid: i32, mem: &GuestMemory) -> Option<Proc> {
        self.darwin_procs(cx, mem)
            .into_iter()
            .find(|p| p.pid == pid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_process_is_named_by_its_program() {
        let mut p = Proc::launchd(7);
        assert!(p.is_launchd());
        assert_eq!(p.name(), "launchd");
        assert_eq!(&p.comm()[..8], b"launchd\0");
        assert_eq!(p.argv(), [b"/sbin/launchd".as_slice()]);
        // `p_comm` holds 15 bytes and a NUL.
        p.exe = "/usr/bin/a-very-long-program-name".into();
        assert_eq!(&p.comm(), b"a-very-long-pro\0");
        // Arguments keep their empty ones; none at all is none.
        p.args = b"sh\0-c\0\0x\0".to_vec();
        assert_eq!(p.argv(), [&b"sh"[..], b"-c", b"", b"x"]);
        p.args.clear();
        assert_eq!(p.argv(), Vec::<&[u8]>::new());
    }

    #[test]
    fn terminals_keep_their_numbers() {
        // What `stat` tells a Darwin task of `/dev/pts/3`'s `st_rdev`.
        let linux = (136 << 8) | 3;
        assert_eq!(tty_dev(136, 3), super::super::files::darwin_dev(linux));
    }
}
