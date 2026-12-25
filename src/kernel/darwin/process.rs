//! New processes: `fork`, `vfork`, `posix_spawn` of a new process, and
//! `waitid`.
//!
//! A Darwin process forks as any other (`do_clone`, the address space
//! copied on write — the shared region's mappings with it — the descriptor
//! table copied), then gets a Darwin state of its own: a fresh port name
//! space holding its own task and thread ports (under the names the parent
//! knew them by, so libSystem's cached `mach_task_self_` and the thread's
//! TSD slot stay right until its `atfork` handlers look again), the
//! parent's special and registered ports, libpthread's registration (the same
//! image), and nothing of the parent's workqueue, kqueues or workloops
//! (XNU's child has none: kqueues aren't inherited). libSystem's `fork`
//! wrapper tells the child by `x1` = 1 (the parent gets 0 there and the
//! child's PID in `x0`), as XNU's `fork` returns. `vfork` is `fork`: the
//! kernel gives a vfork child a copy too (see `do_clone`).
//!
//! `posix_spawn` makes the child as `fork` does, but the child starts back
//! at the caller's `svc` with `x16` a call only a spawn child has
//! ([`SPAWN_CONTINUE`]), which does in the child what XNU does before the
//! new image runs: the process group and session, the file actions in
//! order, `POSIX_SPAWN_CLOEXEC_DEFAULT`, the signal mask and defaults — then
//! the `execve`, which goes through the embedder's policy as any other. The
//! caller waits until the child has exec'd (its PID then goes to `*pid`) or
//! failed (the error is the caller's, and the child is gone: it ends with
//! no `SIGCHLD` and is reaped here), as XNU's `posix_spawn` reports exec
//! errors to its caller.

use std::sync::{Arc, Mutex};

use super::{Call, Kernel, Post, ProcState, ServiceCtx, Task, ipc};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::darwin::abi;
use crate::kernel::futex::FutexKey;
use crate::kernel::{CloneArgs, err};
use crate::vcpu::{GuestMemory, Vcpu};

/// The call a `posix_spawn` child starts with (in `x16`): not a BSD
/// number, and only honoured in a task with a spawn plan.
pub(super) const SPAWN_CONTINUE: u64 = 0x6e69_7876;

/// `POSIX_SPAWN_*` attribute flags.
const RESETIDS: u32 = 0x1;
const SETPGROUP: u32 = 0x2;
const SETSIGDEF: u32 = 0x4;
const SETSIGMASK: u32 = 0x8;
const SETEXEC: u32 = 0x40;
const START_SUSPENDED: u32 = 0x80;
const SETSID: u32 = 0x400;
const CLOEXEC_DEFAULT: u32 = 0x4000;

/// `PSFA_*` file actions, and the size of one (`_psfa_action_t`: type,
/// descriptor, then the open arguments with a `PATH_MAX` path).
const PSFA_OPEN: u32 = 0;
const PSFA_CLOSE: u32 = 1;
const PSFA_DUP2: u32 = 2;
const PSFA_INHERIT: u32 = 3;
const PSFA_CHDIR: u32 = 5;
const PSFA_FCHDIR: u32 = 6;
const PSFA_SIZE: u64 = 1040;
/// The most file actions taken.
const MAX_ACTIONS: u64 = 4096;

/// What a `posix_spawn` child does before its exec, read from the caller's
/// arguments (the pointers are good in the child: its memory is a copy).
#[derive(Debug, Clone)]
pub(super) struct SpawnPlan {
    /// `psa_flags`, `psa_sigdefault`, `psa_sigmask`, `psa_pgroup`.
    flags: u32,
    sigdefault: u32,
    sigmask: u32,
    pgroup: u32,
    /// Where the file actions are, and how many.
    actions: u64,
    count: u64,
    /// `execve`'s arguments.
    path: u64,
    argv: u64,
    envp: u64,
    /// Where the outcome goes.
    cell: Arc<SpawnCell>,
}

/// A spawn's outcome, for the caller: `None` until the child exec'd
/// (`Some(Ok)`) or failed (`Some(Err(-errno))`).
#[derive(Debug)]
pub(super) struct SpawnCell {
    outcome: Mutex<Option<Result<(), i64>>>,
    chan: FutexKey,
}

/// A `posix_spawn` caller's wait for its child.
#[derive(Debug, Clone)]
pub(super) struct Spawning {
    /// The child (the kernel's PID).
    pid: i64,
    /// The call's `pid *`.
    pid_p: u64,
    /// Its path, to tell a fresh call from the one waiting.
    path: u64,
    cell: Arc<SpawnCell>,
}

impl Task {
    /// The state of a new process `pid` (thread `tid`) forked from this
    /// thread's.
    fn forked(&self, pid: i32, tid: i32) -> Self {
        let kport = ipc::Port::new(Some(ipc::Kobj::Task(pid)));
        let thread_kport = ipc::Port::new(Some(ipc::Kobj::Thread(tid)));
        let space = ipc::Space::forked(&kport, &thread_kport, self.thread_port);
        let parent = self.state.lock().unwrap();
        let state = ProcState {
            pthread: parent.pthread,
            sigreturn: parent.sigreturn,
            // (The nice value is inherited, its 20 with it.)
            nice_20: parent.nice_20,
            ..ProcState::default()
        };
        Self {
            scratch: self.scratch,
            space: Arc::new(Mutex::new(space)),
            kport,
            thread_kport,
            thread_port: self.thread_port,
            special_reply: 0,
            bell: Arc::clone(&state.workq.bell),
            suspend: Arc::default(),
            hold: Arc::default(),
            aborted: Arc::default(),
            fault: super::thread_state::Fault::default(),
            charged: false,
            sending: false,
            background: false,
            // (The task's exception handlers are inherited, as XNU's
            // `ipc_task_init` does; the thread's are its own.)
            exc_thread: Arc::default(),
            exc_proc: Arc::new(Mutex::new(self.exc_proc.lock().unwrap().forked())),
            exc: Arc::default(),
            dyld: Arc::new(
                self.dyld_info()
                    .map_or_else(Default::default, |(at, size)| [at.into(), size.into()]),
            ),
            born: crate::clock::now_monotonic(),
            state: Arc::new(Mutex::new(state)),
            wq: None,
            wait_until: None,
            wl_wait: None,
            cv_wait: None,
            sig_token: 0,
            spawn: None,
            spawning: None,
            watch: Arc::default(),
            sigs: Arc::default(),
            ports: Arc::new(Mutex::new(self.ports.lock().unwrap().inherited())),
        }
    }
}

impl Kernel {
    /// Fork the caller: the child's PID (the kernel's), its Darwin state set
    /// up and, for `posix_spawn`, its plan; the child's registers as
    /// `fork` returns them (`x0` 0, `x1` 1, no error), or back at the call
    /// with `x16` [`SPAWN_CONTINUE`] for a spawn.
    fn darwin_new_process(
        &self,
        cx: &mut ServiceCtx,
        plan: Option<SpawnPlan>,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<i64, i64> {
        let Some(parent) = cx.cur.darwin.as_ref().map(|d| (**d).clone()) else {
            return Err(err(Errno::EINVAL));
        };
        // The embedder's policy on the `clone` this is (before the process
        // table is locked: a denial may end the caller).
        self.darwin_policy(cx, &[Sysno::Clone], mem)?;
        let call_pc = super::x86::call_pc(self.arch, vcpu);
        let ca = CloneArgs {
            flags: 0,
            stack_ptr: 0,
            parent_tid: 0,
            child_tid: 0,
            tls: 0,
            exit_signal: 17, // SIGCHLD
            pidfd_ptr: 0,
            cgroup: None,
        };
        let mut sh = self.shared.lock().unwrap();
        let pid = self.do_clone(&mut sh, cx, &ca, vcpu, mem);
        if super::is_err(pid) {
            return Err(pid);
        }
        let spawn = plan.is_some();
        // Memory the parent shares with another mapping (`mach_vm_remap`)
        // is the child's own copy, not shared with it too, unless the
        // mapping was made to be: before the child runs. (A spawned child
        // only ever runs a new program.)
        let copied = parent.state.lock().unwrap().copied.snapshot();
        if !spawn && !copied.is_empty() {
            let space = sh
                .procs
                .iter()
                .flatten()
                .find(|p| i64::from(p.info.pid) == pid && !p.info.is_thread)
                .and_then(|p| sh.spaces.get(p.info.mm))
                .cloned();
            // (A new address space nobody else knows of: its lock is free.)
            let done = match space.as_ref().map(|s| s.try_lock()) {
                Some(Ok(mut m)) => super::remap::privatize(&mut m, &copied),
                _ => false,
            };
            if !done {
                self.note_unsupported("Darwin fork: no copy of remapped memory", 0);
            }
        }
        let Some(child) = sh
            .procs
            .iter_mut()
            .flatten()
            .find(|p| i64::from(p.info.pid) == pid && !p.info.is_thread)
        else {
            return Err(err(Errno::EAGAIN));
        };
        let mut task = parent.forked(child.info.tgid, child.info.pid);
        task.spawn = plan.map(Box::new);
        child.info.darwin = Some(Box::new(task));
        if let Some(v) = child.vcpu.as_mut() {
            if self.arch == crate::abi::Arch::X86_64 {
                if spawn {
                    super::x86::reissue(v.as_mut(), call_pc, SPAWN_CONTINUE);
                } else {
                    super::x86::fork_child(v.as_mut());
                }
            } else if spawn {
                v.set_reg(16, SPAWN_CONTINUE);
                v.set_pc(call_pc);
            } else {
                // `do_clone` left x0 = 0 and the pc past the `svc`.
                v.set_reg(1, 1);
                let f = v.rflags();
                v.set_rflags(f & !super::PSTATE_C);
            }
        }
        Ok(pid)
    }

    /// `fork()`, `vfork()`.
    pub(super) fn darwin_fork(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        match self.darwin_new_process(cx, None, vcpu, mem) {
            Ok(pid) => {
                // EVFILT_PROC's NOTE_FORK (a fork, not a spawn: XNU's
                // posix_spawn makes its child without one).
                if let Some(d) = cx.cur.darwin.as_ref() {
                    d.watch.note(false);
                }
                Call::done(pid, Post::Pid)
            }
            Err(e) => Call::done(e, Post::Bsd),
        }
    }

    /// `posix_spawn(pid *, path, struct _posix_spawn_args_desc *, argv,
    /// envp)`: with `POSIX_SPAWN_SETEXEC` the caller becomes the program
    /// (an `execve`); otherwise a new process runs it.
    pub(super) fn darwin_posix_spawn(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        // Back from waiting for the child?
        let waiting = cx.cur.darwin.as_mut().and_then(|d| d.spawning.take());
        if let Some(w) = waiting
            && w.pid_p == a[0]
            && w.path == a[1]
        {
            return self.darwin_spawn_wait(cx, w, vcpu, mem);
        }
        // struct _posix_spawn_args_desc: attr_size, attrp, file_actions_size,
        // file_actions, …
        let desc = a[2];
        let (mut attrs, mut actions, mut count) = ([0u32; 4], 0, 0);
        if desc != 0 {
            let (Ok(attr_size), Ok(attrp), Ok(fa_size), Ok(fa)) = (
                mem.read_u64(desc),
                mem.read_u64(desc + 8),
                mem.read_u64(desc + 16),
                mem.read_u64(desc + 24),
            ) else {
                return Call::fail(Errno::EFAULT);
            };
            // psa_flags (a short), psa_sigdefault, psa_sigmask, psa_pgroup.
            if attrp != 0 && attr_size >= 16 {
                for (i, w) in attrs.iter_mut().enumerate() {
                    let Ok(v) = mem.read_u32(attrp + 4 * i as u64) else {
                        return Call::fail(Errno::EFAULT);
                    };
                    *w = v;
                }
                attrs[0] &= 0xffff;
            }
            // _posix_spawn_file_actions: psfa_act_alloc, psfa_act_count,
            // the actions.
            if fa != 0 && fa_size >= 8 {
                let Ok(n) = mem.read_u32(fa + 4) else {
                    return Call::fail(Errno::EFAULT);
                };
                count = u64::from(n).min(MAX_ACTIONS);
                actions = fa + 8;
            }
        }
        let [flags, sigdefault, sigmask, pgroup] = attrs;
        // A child that starts suspended (a debugger's) isn't made.
        if flags & START_SUSPENDED != 0 {
            self.note_unsupported("Darwin posix_spawn START_SUSPENDED", 0);
            return Call::fail(Errno::EOPNOTSUPP);
        }
        if flags & SETEXEC != 0 {
            if count != 0 {
                self.note_unsupported("Darwin posix_spawn SETEXEC with file actions", 0);
                return Call::fail(Errno::EOPNOTSUPP);
            }
            return Call::linux(Sysno::Execve, [a[1], a[3], a[4], 0, 0, 0], Post::Bsd);
        }
        let cell = Arc::new(SpawnCell {
            outcome: Mutex::new(None),
            chan: super::wait::channel(),
        });
        let plan = SpawnPlan {
            flags,
            sigdefault,
            sigmask,
            pgroup,
            actions,
            count,
            path: a[1],
            argv: a[3],
            envp: a[4],
            cell: Arc::clone(&cell),
        };
        let pid = match self.darwin_new_process(cx, Some(plan), vcpu, mem) {
            Ok(pid) => pid,
            Err(e) => return Call::done(e, Post::Bsd),
        };
        let w = Spawning {
            pid,
            pid_p: a[0],
            path: a[1],
            cell,
        };
        self.darwin_spawn_wait(cx, w, vcpu, mem)
    }

    /// The caller of `posix_spawn` looks at how its child is doing: done
    /// (its PID stored), failed (the child reaped, the error returned), or
    /// not yet (it waits on).
    fn darwin_spawn_wait(
        &self,
        cx: &mut ServiceCtx,
        w: Spawning,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let outcome = *w.cell.outcome.lock().unwrap();
        match outcome {
            Some(Ok(())) => {
                Self::darwin_unpark(cx);
                cx.cur.wake_deadline = None;
                if w.pid_p != 0 {
                    let pid = abi::pid_from_linux(w.pid) as u32;
                    let _ = mem.write(w.pid_p, &pid.to_le_bytes());
                }
                Call::done(0, Post::Bsd)
            }
            Some(Err(e)) => {
                // The child ends at once (no SIGCHLD): reap it, waiting for
                // it if need be.
                if self.darwin_reap(cx, w.pid, vcpu, mem) {
                    Self::darwin_unpark(cx);
                    cx.cur.wake_deadline = None;
                    return Call::done(e, Post::Bsd);
                }
                self.darwin_spawn_park(cx, w);
                Call::done(0, Post::Bsd)
            }
            None => {
                // A child that died before telling (its image failed to
                // load past the point of no return).
                if self.darwin_reap(cx, w.pid, vcpu, mem) {
                    Self::darwin_unpark(cx);
                    cx.cur.wake_deadline = None;
                    return Call::fail(Errno::ENOEXEC);
                }
                self.darwin_spawn_park(cx, w);
                Call::done(0, Post::Bsd)
            }
        }
    }

    /// Reap child `pid` if it has ended (`wait4(pid, NULL, WNOHANG|__WALL)`).
    fn darwin_reap(
        &self,
        cx: &mut ServiceCtx,
        pid: i64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> bool {
        let r = self.dispatch(
            cx,
            Sysno::Wait4,
            super::linux_nr(Sysno::Wait4),
            &[pid as u64, 0, 0x4000_0001, 0, 0, 0],
            vcpu,
            mem,
        );
        r == pid
    }

    /// Wait for the spawn child (on its channel, looking again now and
    /// then in case it died without a word).
    #[allow(clippy::unused_self)]
    fn darwin_spawn_park(&self, cx: &mut ServiceCtx, w: Spawning) {
        let chan = w.cell.chan;
        if let Some(d) = cx.cur.darwin.as_mut() {
            d.spawning = Some(w);
        }
        cx.block = false;
        Self::darwin_park(cx, chan);
        cx.cur.wake_deadline = Some(crate::kernel::poll::now_ns() + 20_000_000);
    }

    /// In a `posix_spawn` child: the plan, then the `execve`.
    pub(super) fn darwin_spawn_continue(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(plan) = cx.cur.darwin.as_ref().and_then(|d| d.spawn.clone()) else {
            return Call::fail(Errno::ENOSYS);
        };
        if let Err(e) = self.darwin_spawn_prepare(cx, &plan, vcpu, mem) {
            return Call::done(e, Post::SpawnExec);
        }
        Call::linux(
            Sysno::Execve,
            [plan.path, plan.argv, plan.envp, 0, 0, 0],
            Post::SpawnExec,
        )
    }

    /// The spawn child's work before its exec: an error stops it.
    fn darwin_spawn_prepare(
        &self,
        cx: &mut ServiceCtx,
        plan: &SpawnPlan,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<(), i64> {
        // Each a Linux call the embedder's policy has its say on, as if the
        // child made it.
        let mut call = |cx: &mut ServiceCtx, sys: Sysno, args: [u64; 6], mem: &mut GuestMemory| {
            self.darwin_policy(cx, &[sys], mem)?;
            let r = self.dispatch(cx, sys, super::linux_nr(sys), &args, vcpu, mem);
            if super::is_err(r) { Err(r) } else { Ok(r) }
        };
        if plan.flags & SETSID != 0 {
            call(cx, Sysno::Setsid, [0; 6], mem)?;
        }
        if plan.flags & SETPGROUP != 0 {
            let g = abi::pid_to_linux(u64::from(plan.pgroup)).ok_or(err(Errno::EPERM))?;
            call(cx, Sysno::Setpgid, [0, g, 0, 0, 0, 0], mem)?;
        }
        if plan.flags & RESETIDS != 0 {
            // The effective IDs become the real ones (as the child sees
            // them): the group first, while it still may.
            let keep = u64::MAX;
            let gid = call(cx, Sysno::Getgid, [0; 6], mem)? as u64;
            call(cx, Sysno::Setresgid, [keep, gid, keep, 0, 0, 0], mem)?;
            let uid = call(cx, Sysno::Getuid, [0; 6], mem)? as u64;
            call(cx, Sysno::Setresuid, [keep, uid, keep, 0, 0, 0], mem)?;
        }
        // Descriptors the actions name stay open under CLOEXEC_DEFAULT.
        let mut keep = Vec::new();
        for i in 0..plan.count {
            let at = plan.actions + i * PSFA_SIZE;
            let (Ok(kind), Ok(fd)) = (mem.read_u32(at), mem.read_u32(at + 4)) else {
                return Err(err(Errno::EFAULT));
            };
            let fd = u64::from(fd);
            match kind {
                PSFA_OPEN => {
                    let (Ok(oflag), Ok(mode)) = (mem.read_u32(at + 8), mem.read_vec(at + 12, 2))
                    else {
                        return Err(err(Errno::EFAULT));
                    };
                    let flags = abi::open_flags(self.arch, u64::from(oflag));
                    let mode = u64::from(u16::from_le_bytes([mode[0], mode[1]])) & 0o7777;
                    let cwd = abi::LINUX_AT_FDCWD as u64;
                    let got = call(cx, Sysno::Openat, [cwd, at + 14, flags, mode, 0, 0], mem)?;
                    if got as u64 != fd {
                        let r = call(cx, Sysno::Dup3, [got as u64, fd, 0, 0, 0, 0], mem);
                        let _ = call(cx, Sysno::Close, [got as u64, 0, 0, 0, 0, 0], mem);
                        r?;
                    }
                    keep.push(fd as i32);
                }
                PSFA_CLOSE => {
                    call(cx, Sysno::Close, [fd, 0, 0, 0, 0, 0], mem)?;
                }
                PSFA_DUP2 => {
                    let Ok(to) = mem.read_u32(at + 8) else {
                        return Err(err(Errno::EFAULT));
                    };
                    let to = u64::from(to);
                    if to == fd {
                        // dup2(fd, fd) in a spawn clears close-on-exec.
                        call(cx, Sysno::Fcntl, [fd, 2, 0, 0, 0, 0], mem)?;
                    } else {
                        call(cx, Sysno::Dup3, [fd, to, 0, 0, 0, 0], mem)?;
                    }
                    keep.push(to as i32);
                }
                PSFA_INHERIT => {
                    call(cx, Sysno::Fcntl, [fd, 2, 0, 0, 0, 0], mem)?;
                    keep.push(fd as i32);
                }
                PSFA_CHDIR => {
                    call(cx, Sysno::Chdir, [at + 8, 0, 0, 0, 0, 0], mem)?;
                }
                PSFA_FCHDIR => {
                    call(cx, Sysno::Fchdir, [fd, 0, 0, 0, 0, 0], mem)?;
                }
                other => {
                    // PSFA_FILEPORT_DUP2: no fileports here.
                    self.note_unsupported("Darwin posix_spawn file action", u64::from(other));
                    return Err(err(Errno::EOPNOTSUPP));
                }
            }
        }
        if plan.flags & CLOEXEC_DEFAULT != 0 {
            let open: Vec<i32> = cx.cur.fds.iter().map(|(n, _)| n).collect();
            for n in open {
                if !keep.contains(&n) {
                    cx.cur.fds.set_cloexec(n, true);
                }
            }
        }
        if plan.flags & SETSIGMASK != 0 {
            let darwin_bits = abi::sigset_to_linux(u32::MAX);
            cx.cur.blocked = abi::sigset_to_linux(plan.sigmask) | (cx.cur.blocked & !darwin_bits);
        }
        if plan.flags & SETSIGDEF != 0 {
            for d in 1..32u64 {
                let l = abi::signal_to_linux(d);
                if plan.sigdefault & (1 << (d - 1)) != 0 && l != 0 {
                    cx.cur
                        .handlers
                        .set(l as usize, crate::kernel::SigAction::default());
                }
            }
        }
        Ok(())
    }

    /// `getpriority(which, who)` and `setpriority(which, who, prio)`: the
    /// nice value of a process, a process group or a user's processes (the
    /// kernel's own, which weighs CPU time), told as it is (−20 to 20, not
    /// Linux's 20 less it); and Darwin's background state of the calling
    /// thread (`PRIO_DARWIN_THREAD`) or of a process
    /// (`PRIO_DARWIN_PROCESS`), which is kept and told back — nothing here
    /// is throttled by it. (The kernel's nice values end at 19: Darwin's
    /// 20 runs as 19, and is told as the 20 that was set.)
    pub(super) fn darwin_priority(
        &self,
        cx: &mut ServiceCtx,
        set: Option<u64>,
        which: u64,
        who: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        /// `PRIO_PROCESS`, `PRIO_PGRP`, `PRIO_USER`; `PRIO_DARWIN_THREAD`,
        /// `PRIO_DARWIN_PROCESS`; `PRIO_DARWIN_BG`, `PRIO_DARWIN_NONUI`.
        const USER: u32 = 2;
        const DARWIN_THREAD: u32 = 3;
        const DARWIN_PROCESS: u32 = 4;
        const BG: u32 = 0x1000;
        const NONUI: u32 = 0x1001;
        let (which, who) = (which as u32, who as u32);
        if which == DARWIN_THREAD {
            // The calling thread and no other: anything but
            // PRIO_DARWIN_BG takes it out of the background.
            let Some(d) = cx.cur.darwin.as_mut().filter(|_| who == 0) else {
                return Call::fail(Errno::EINVAL);
            };
            return match set {
                None => Call::done(i64::from(d.background), Post::Bsd),
                Some(p) => {
                    d.background = p as u32 == BG;
                    Call::done(0, Post::Bsd)
                }
            };
        }
        if which == DARWIN_PROCESS {
            // The caller's process, or one of its user's (any, for who
            // may renice any): its state is its threads' to tell.
            let state = match abi::pid_to_linux(who.into()) {
                _ if who == 0 => cx.cur.darwin.as_ref().map(|d| Arc::clone(&d.state)),
                Some(p) if p == cx.cur.tgid as u64 => {
                    cx.cur.darwin.as_ref().map(|d| Arc::clone(&d.state))
                }
                // launchd's is nobody's to tell or set.
                None => return Call::fail(Errno::EPERM),
                Some(p) => {
                    const CAP_SYS_NICE: u32 = 23;
                    let capable = self.ns_capable(cx, cx.cur.ns.user, CAP_SYS_NICE);
                    let sh = self.shared.lock().unwrap();
                    let found = sh.procs.iter().flatten().map(|s| &s.info).find(|i| {
                        i.tgid as u64 == p
                            && !i.is_thread
                            && self.visible_pid(cx, i.tgid) != 0
                            && !matches!(i.run, crate::kernel::RunState::Zombie(_))
                    });
                    let Some(i) = found else {
                        return Call::fail(Errno::ESRCH);
                    };
                    let mine = cx.cur.ns.user == i.ns.user
                        && [cx.cur.creds.euid, cx.cur.creds.ruid].contains(&i.creds.ruid);
                    if !(mine || capable && cx.cur.ns.user == i.ns.user) {
                        return Call::fail(Errno::EPERM);
                    }
                    i.darwin.as_ref().map(|d| Arc::clone(&d.state))
                }
            };
            // (One that is no Darwin program has no such state.)
            let Some(state) = state else {
                return Call::fail(Errno::ESRCH);
            };
            let mut st = state.lock().unwrap();
            return match set.map(|p| p as u32) {
                None => Call::done(i64::from(st.background), Post::Bsd),
                // (NONUI forbids the window server, of which there is
                // none, and leaves the rest as it is.)
                Some(NONUI) => Call::done(0, Post::Bsd),
                Some(p) => {
                    st.background = p == BG;
                    Call::done(0, Post::Bsd)
                }
            };
        }
        // A process or a group by its Darwin number (0: the caller's).
        let who = match which {
            USER => u64::from(who),
            _ if (who as i32) < 0 => return Call::fail(Errno::EINVAL),
            _ if who == 0 => 0,
            _ => match abi::pid_to_linux(who.into()) {
                Some(p) => p,
                None => return Call::fail(Errno::ESRCH),
            },
        };
        let which = u64::from(which);
        if let Some(prio) = set {
            // (prio is an int: sign-extended for the kernel's clamp.)
            let prio = prio as i32;
            let nr = super::linux_nr(Sysno::Setpriority);
            let args = [which, who, i64::from(prio) as u64, 0, 0, 0];
            let r = self.dispatch(cx, Sysno::Setpriority, nr, &args, vcpu, mem);
            if !super::is_err(r) {
                self.darwin_nice_20(cx, which, who, Some(prio >= 20));
            }
            return Call::done(r, Post::Bsd);
        }
        let nr = super::linux_nr(Sysno::Getpriority);
        let args = [which, who, 0, 0, 0, 0];
        let r = self.dispatch(cx, Sysno::Getpriority, nr, &args, vcpu, mem);
        if super::is_err(r) {
            Call::done(r, Post::Bsd)
        } else if r == 1 && self.darwin_nice_20(cx, which, who, None) {
            Call::done(20, Post::Signed)
        } else {
            Call::done(20 - r, Post::Signed)
        }
    }

    /// Darwin's nice value 20, which the kernel has no number for: the
    /// processes `(which, who)` names (the kernel's own numbers) that run
    /// at its last, 19, are marked as set to 20 or not (`set`, for the
    /// ones the caller may renice) — and whether they all are.
    fn darwin_nice_20(&self, cx: &ServiceCtx, which: u64, who: u64, set: Option<bool>) -> bool {
        const LAST: i32 = 19;
        let who = who as u32;
        let named = |p: &crate::kernel::ProcInfo| match which {
            0 => p.pid == if who == 0 { cx.cur.pid } else { who as i32 },
            1 => {
                let group = if who == 0 {
                    crate::kernel::pgid_of(&cx.cur)
                } else {
                    who as i32
                };
                crate::kernel::pgid_of(p) == group
            }
            _ => p.creds.ruid == if who == 0 { cx.cur.creds.ruid } else { who },
        };
        let capable = cx.cur.host_capable(crate::kernel::caps::CAP_SYS_NICE);
        let euid = cx.cur.creds.euid;
        let sh = self.shared.lock().unwrap();
        let others = sh.procs.iter().flatten().map(|s| &s.info).filter(|i| {
            i.pid != cx.cur.pid && !matches!(i.run, crate::kernel::RunState::Zombie(_))
        });
        let mut all = None;
        for p in others
            .chain([&cx.cur])
            .filter(|p| named(p) && p.nice == LAST)
        {
            let Some(d) = p.darwin.as_ref() else {
                continue;
            };
            let mut st = d.state.lock().unwrap();
            if let Some(v) = set
                && (capable || euid == p.creds.euid || euid == p.creds.ruid)
            {
                st.nice_20 = v;
            }
            all = Some(all.unwrap_or(true) && st.nice_20);
        }
        all.unwrap_or(false)
    }

    /// A spawn child's exec (or the work before it) failed with `e`: tell
    /// the caller, and end — through `exit(127)` at the same `svc`, with no
    /// `SIGCHLD` for a child the caller never sees.
    pub(super) fn darwin_spawn_failed(&self, cx: &mut ServiceCtx, e: i64, vcpu: &mut dyn Vcpu) {
        if let Some(plan) = cx.cur.darwin.as_mut().and_then(|d| d.spawn.take()) {
            *plan.cell.outcome.lock().unwrap() = Some(Err(e));
            self.darwin_wake(plan.cell.chan, i64::from(i32::MAX));
        }
        cx.cur.exit_signal = 0;
        if self.arch == crate::abi::Arch::X86_64 {
            return super::x86::replace_call(vcpu, abi::sys::EXIT, 127);
        }
        vcpu.set_reg(16, abi::sys::EXIT);
        vcpu.set_reg(0, 127);
        let pc = vcpu.pc();
        vcpu.set_pc(pc);
    }

    /// `waitid(idtype, id, siginfo *, options)`.
    pub(super) fn darwin_waitid(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        // P_ALL, P_PID, P_PGID: the same numbers.
        let id = match a[0] {
            0 => 0,
            1 | 2 => match abi::pid_to_linux(a[1]) {
                Some(p) => p,
                None => return Call::fail(Errno::ECHILD),
            },
            _ => return Call::fail(Errno::EINVAL),
        };
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        // Linux leaves the siginfo alone when WNOHANG finds nothing: zeros.
        if mem.write(s, &[0u8; 128]).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::linux(
            Sysno::Waitid,
            [a[0], id, s, abi::wait_options_to_linux(a[3]), 0, 0],
            Post::Waitid {
                user: a[2],
                scratch: s,
            },
        )
    }
}

/// On a successful exec of a `posix_spawn` child (its old Darwin state,
/// about to be dropped): tell the caller. `sh` is held.
pub(in crate::kernel) fn spawn_exec_done(sh: &mut crate::kernel::Shared, task: &mut Task) {
    if let Some(plan) = task.spawn.take() {
        *plan.cell.outcome.lock().unwrap() = Some(Ok(()));
        Kernel::futex_wake_key(sh, plan.cell.chan, i64::from(i32::MAX), u32::MAX);
    }
}
