//! The nixvm "kernel": an arch-agnostic engine that services guest syscalls
//! and schedules multiple guest processes.
//!
//! State is split between **global** kernel state (mount table, pipes, stdio,
//! process table) and the **running task's** state (`ServiceCtx`: its
//! `ProcInfo` — fds, cwd, brk, mmap arena, pid — plus the per-syscall `block`/
//! `yield_now`/`exec_ok` flags). The servicer owns a `ServiceCtx` for the
//! duration of a slice (built from the task's `ProcInfo`, restored after), and
//! threads `&mut cx` through the syscall handlers, which read/write `cx.cur.*`
//! for per-task state and `self.*` for globals. Making that state a passed-in
//! value rather than a single `Kernel` field is what lets several tasks be
//! serviced concurrently once the global lock is split (a later phase); today
//! it is still one servicer at a time. The scheduler ([`Kernel::run`]) is a
//! cooperative round-robin over `Process`es; a syscall that would block re-traps
//! later (we simply don't advance the guest PC), which the interpreter turns
//! back into the same syscall on the next slice.

use std::collections::{BTreeMap, VecDeque};
use std::io::{self, Read, Write};
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, mpsc};

use crate::abi::Arch;
use crate::abi::arch::{self, Sysno};
use crate::abi::errno::Errno;
use crate::fs::{Attrs, MountTable, NodeKind, OpenPath};
use crate::loader::{ProcessSpec, interp_path, load_dynamic_for_cpu, load_static_for_cpu};
use crate::vcpu::mem::{PAGE_SIZE, Prot};
use crate::vcpu::{Exit, GuestMemory, Vcpu, VcpuError};

mod attached;
pub use attached::ExecSession;
mod attrs;
mod caps;
mod cgroup;
mod compat;
mod cputimer;
mod ctty;
#[cfg(feature = "darwin")]
mod darwin;
mod devices;
#[cfg(feature = "gpu")]
mod drm;
pub mod egress;
pub mod evdev;
mod fcntl;
mod fd;
mod fileattr;
mod fs_ext;
mod fsnotify;
mod futex;
mod hostio;
mod hwbp;
mod inotify;
mod ipc;
pub mod kms;
mod mem_syscalls;
mod mqueue;
mod namei;
mod net;
pub mod notice;
mod ns;
#[cfg(all(nixvm_linux, target_arch = "x86_64"))]
mod nvidia;
#[cfg(test)]
mod open_files_tests;
mod orphan;
mod pagecache;
pub(crate) mod path;
mod pauth;
mod perm;
mod pidns;
mod poll;
mod prctl;
mod procx;
mod ptimer;
mod ptrace;
mod pty;
mod seccomp;
mod signal;
mod sockopt;
pub mod sound;
mod splice;
mod stat;
pub(crate) mod stats;
mod sys_misc;
#[cfg(test)]
mod testutil;
mod text;
mod time;
mod uio;
mod unavailable;
mod userns;
mod xattr;

use namei::{OpenHow, Opening};

pub mod snapshot;
pub use snapshot::{
    ProcessFailures, ProcessSnapshotResults, ProcessSnapshotSink, RestoreOptions, Restored,
    SnapshotHandle, SnapshotOptions,
};

pub use devices::ConsoleDevices;
pub use fd::{Fd, FdTable, FifoOpen, FileOffset};
use fd::{FifoNode, FifoNodes};
pub use net::{GuestStream, Ingress, Refused, ServedFd, ServedRecv};

/// Something nixvm serves the guest from outside it, given a turn between
/// guest slices by the schedulers: the built-in Wayland display answering
/// its clients, say. It must not block, and it is called with no kernel
/// lock held.
pub trait Service: Send {
    /// Allow built-in services with a snapshot codec to identify themselves.
    /// Unknown services always block snapshots.
    #[doc(hidden)]
    fn snapshot_service(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// Do whatever is due: answer connections, deliver events.
    fn service(&mut self, kernel: &Kernel);
}
use net::Net;
use poll::{PidfdInst, PollFds};
use uio::{IoVec, Src};

/// The most `sendfile` and `copy_file_range` move in one call. They stage
/// it in host memory, and what the source says it holds is no bound on
/// that: a sparse file costs its maker nothing. Both calls may transfer
/// less than was asked, and their callers go on from where they got to.
const COPY_CHUNK: u64 = 16 << 20;

/// The most one `read`/`write` transfers (`MAX_RW_COUNT`, `INT_MAX` rounded
/// down to a page); larger requests are short transfers, as on Linux.
const MAX_RW_COUNT: u64 = 0x7fff_f000;

/// `dirfd` value meaning "resolve relative to the current working directory".
const AT_FDCWD: i64 = -100;

/// A task's table of signal dispositions, indexed by signal number (1..=64;
/// index 0 is unused). Cloning this handle *shares* the table, so a change made
/// by one `CLONE_SIGHAND` task (every thread) is seen by the others at once;
/// use [`SigHand::private_copy`] for a task that must not share it.
///
/// The mutex is a leaf lock: it is only held to copy one entry in or out, and
/// nothing else is locked under it.
#[derive(Clone, Debug)]
struct SigHand(Arc<Mutex<[SigAction; 65]>>);

impl Default for SigHand {
    fn default() -> Self {
        Self(Arc::new(Mutex::new([SigAction::default(); 65])))
    }
}

impl SigHand {
    /// The disposition of signal `sig`.
    fn get(&self, sig: impl TryInto<usize>) -> SigAction {
        let sig = sig.try_into().unwrap_or(0);
        self.0.lock().unwrap()[sig]
    }

    /// Set the disposition of signal `sig`, for every task sharing the table.
    fn set(&self, sig: impl TryInto<usize>, act: SigAction) {
        let sig = sig.try_into().unwrap_or(0);
        self.0.lock().unwrap()[sig] = act;
    }

    /// A new table with the same contents, shared with nobody.
    fn private_copy(&self) -> Self {
        let table = *self.0.lock().unwrap();
        Self(Arc::new(Mutex::new(table)))
    }

    /// Whether two handles name the same table.
    fn same_table(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Reset every caught signal to `SIG_DFL` and clear all flags, masks and
    /// restorers, leaving `SIG_IGN` in place (Linux's
    /// `flush_signal_handlers(tsk, 0)`: what `execve` and `CLONE_CLEAR_SIGHAND`
    /// do, since handler addresses don't mean anything in the new context).
    fn reset_caught(&self) {
        const SIG_IGN: u64 = 1;
        for act in self.0.lock().unwrap().iter_mut() {
            let handler = if act.handler == SIG_IGN { SIG_IGN } else { 0 };
            *act = SigAction {
                handler,
                ..SigAction::default()
            };
        }
    }
}

/// A process's resource limits and the CPU time they're measured against, and
/// the timers on that CPU time (Linux keeps all three in its `signal_struct`).
/// Like [`SigHand`], cloning the handle shares it: limits belong to the whole
/// thread group, so a thread's `setrlimit` applies to its siblings, and a
/// thread's CPU time counts for all of them. A new process gets
/// [`RLimits::private_copy`].
#[derive(Clone, Debug)]
struct RLimits(Arc<RLimitState>);

#[derive(Debug)]
struct RLimitState {
    /// `(soft, hard)` for each resource.
    limits: Mutex<[(u64, u64); sys_misc::RLIM_NLIMITS]>,
    /// CPU time used by the thread group, in nanoseconds: its threads', the
    /// exited ones' included.
    cpu_ns: AtomicU64,
    /// The CPU time (ns) at which `RLIMIT_CPU` next calls for a signal: its
    /// soft limit's, or the hard one's; `u64::MAX` for none. Kept with the
    /// limits, under their lock.
    xcpu_due_ns: AtomicU64,
    /// The timers on the group's CPU clocks, and `ITIMER_VIRTUAL`/`ITIMER_PROF`.
    timers: cputimer::CpuTimers,
}

impl Default for RLimits {
    fn default() -> Self {
        Self::with_limits(sys_misc::default_rlimits())
    }
}

/// When `RLIMIT_CPU`'s `(soft, hard)` limit (in seconds) next calls for a
/// signal, in nanoseconds of CPU time.
fn xcpu_due((soft, hard): (u64, u64)) -> u64 {
    const NS_PER_SEC: u64 = 1_000_000_000;
    let ns = |s: u64| {
        if s == sys_misc::RLIM_INFINITY {
            u64::MAX
        } else {
            s.saturating_mul(NS_PER_SEC)
        }
    };
    // Linux checks neither limit while the soft one is infinite.
    if soft == sys_misc::RLIM_INFINITY {
        return u64::MAX;
    }
    ns(soft).min(ns(hard))
}

impl RLimits {
    fn with_limits(limits: [(u64, u64); sys_misc::RLIM_NLIMITS]) -> Self {
        let due = xcpu_due(limits[sys_misc::RLIMIT_CPU as usize]);
        Self(Arc::new(RLimitState {
            limits: Mutex::new(limits),
            cpu_ns: AtomicU64::new(0),
            xcpu_due_ns: AtomicU64::new(due),
            timers: cputimer::CpuTimers::default(),
        }))
    }

    /// `(soft, hard)` for `resource`, which must be below `RLIM_NLIMITS`.
    fn get(&self, resource: u64) -> (u64, u64) {
        self.0.limits.lock().unwrap()[resource as usize]
    }

    /// The soft limit for `resource`.
    fn soft(&self, resource: u64) -> u64 {
        self.get(resource).0
    }

    fn set(&self, resource: u64, limit: (u64, u64)) {
        let mut limits = self.0.limits.lock().unwrap();
        limits[resource as usize] = limit;
        if resource == sys_misc::RLIMIT_CPU {
            self.0
                .xcpu_due_ns
                .store(xcpu_due(limit), std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The same limits, for a new process: its CPU time starts from zero,
    /// with no timers on it.
    fn private_copy(&self) -> Self {
        Self::with_limits(*self.0.limits.lock().unwrap())
    }

    /// The CPU time (ns) the thread group has used.
    fn cpu_ns(&self) -> u128 {
        u128::from(self.0.cpu_ns.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The group's CPU-time timers.
    fn cpu_timers(&self) -> &cputimer::CpuTimers {
        &self.0.timers
    }

    /// Add `ns` of CPU time and say which signal `RLIMIT_CPU` now calls for,
    /// as Linux's `check_process_timers`: `SIGKILL` at the hard limit, and at
    /// the soft limit `SIGXCPU`, with the soft limit then raised by a second
    /// so the next one comes a second of CPU time later. Also returns the
    /// group's CPU time now.
    fn charge_cpu(&self, ns: u64) -> (u64, Option<u64>) {
        const NS_PER_SEC: u64 = 1_000_000_000;
        use std::sync::atomic::Ordering::Relaxed;
        let used = self.0.cpu_ns.fetch_add(ns, Relaxed).saturating_add(ns);
        if used < self.0.xcpu_due_ns.load(Relaxed) {
            return (used, None);
        }
        let mut limits = self.0.limits.lock().unwrap();
        let cpu = &mut limits[sys_misc::RLIMIT_CPU as usize];
        let (soft, hard) = *cpu;
        let sig = if soft == sys_misc::RLIM_INFINITY {
            None
        } else if hard != sys_misc::RLIM_INFINITY && used >= hard.saturating_mul(NS_PER_SEC) {
            Some(9) // SIGKILL
        } else if used >= soft.saturating_mul(NS_PER_SEC) {
            cpu.0 = soft + 1;
            Some(SIGXCPU)
        } else {
            None
        };
        self.0.xcpu_due_ns.store(xcpu_due(*cpu), Relaxed);
        (used, sig)
    }
}

/// Whether a thread group is still alive (not yet a zombie). Its threads
/// share the flag, and so do the records of it the kernel keeps for later
/// (the sender of a queued `AF_UNIX` message, a socket's peer), so that a
/// pidfd made for it afterwards (`SCM_PIDFD`, `SO_PEERPIDFD`) knows whether
/// it has exited. It turns false as the group exits, just before its pidfds
/// are marked under the `pollfds` lock; a pidfd made under that lock reads
/// it there, so it is either marked or made already readable.
#[derive(Clone, Debug)]
pub(super) struct GroupLife(Arc<std::sync::atomic::AtomicBool>);

impl Default for GroupLife {
    fn default() -> Self {
        Self(Arc::new(std::sync::atomic::AtomicBool::new(true)))
    }
}

impl GroupLife {
    /// Whether the group hasn't exited.
    pub(super) fn alive(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// The group has exited.
    fn end(&self) {
        self.0.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Count `ns` of CPU time against `RLIMIT_RTTIME` (microseconds a real-time
/// task may run without blocking) and say which signal it calls for, as
/// Linux's RT watchdog does: `SIGKILL` at the hard limit; at the soft limit
/// `SIGXCPU`, with the soft limit then raised by a second so the next one comes
/// a second later. Only `SCHED_FIFO`/`SCHED_RR` time counts, and only while a
/// soft limit is set; a step that ended blocked starts the count over.
fn charge_rt_time(p: &mut ProcInfo, ns: u64, blocked: bool) -> Option<u64> {
    let realtime = matches!(p.sched_policy, 1 | 2);
    let (soft, hard) = p.rlimits.get(sys_misc::RLIMIT_RTTIME);
    if !realtime || soft == sys_misc::RLIM_INFINITY {
        p.rt_run_ns = 0;
        return None;
    }
    p.rt_run_ns = p.rt_run_ns.saturating_add(ns);
    let used_us = p.rt_run_ns / 1000;
    let sig = if hard != sys_misc::RLIM_INFINITY && used_us >= hard {
        Some(9) // SIGKILL
    } else if used_us >= soft {
        p.rlimits.set(
            sys_misc::RLIMIT_RTTIME,
            (soft.saturating_add(1_000_000), hard),
        );
        Some(SIGXCPU)
    } else {
        None
    };
    if blocked {
        p.rt_run_ns = 0;
    }
    sig
}

/// A clock reading moved by a time namespace's offset.
fn offset_clock(now: std::time::Duration, offset_ns: i64) -> std::time::Duration {
    let moved = i128::try_from(now.as_nanos()).unwrap_or(0) + i128::from(offset_ns);
    std::time::Duration::from_nanos(u64::try_from(moved).unwrap_or(0))
}

/// Whether `clone` flags ask for a thread while the PID namespace rules forbid it.
fn is_thread_flags_conflict(flags: u64, ns: &ns::NsProxy) -> bool {
    flags & CLONE_THREAD != 0
        && (flags & (ns::CLONE_NEWPID | ns::CLONE_NEWUSER) != 0 || ns.pid_for_children != ns.pid)
}

/// [`ProcInfo::kick`]: the dispatched vcpu's [`crate::vcpu::Kick`], if any.
#[derive(Clone, Default)]
struct Kicker(Option<crate::vcpu::Kick>);

impl Kicker {
    /// Interrupt the vcpu, if the task is out running and its backend can.
    fn kick(&self) {
        if let Some(k) = &self.0 {
            k();
        }
    }
}

/// Per-process kernel-side state (swapped into `Kernel::cur` while running).
#[derive(Clone)]
#[allow(clippy::struct_excessive_bools)]
struct ProcInfo {
    fds: FdTable,
    /// Current working directory. Shared across a `CLONE_FS` group via
    /// [`Shared::cwd_tables`] (indexed by [`ProcInfo::fs`]): checked out into this
    /// field while the task runs, checked back in between slices so siblings see a
    /// `chdir`. A plain `fork` gets a private copy. Held as an open directory
    /// is, so a rename of it (or above it) takes it along.
    cwd: OpenPath,
    /// The file-creation mask (`umask`): the other half of the filesystem
    /// context, shared and checked out with [`Self::cwd`].
    umask: u32,
    mmap_cursor: u64,
    mmap_floor: u64,
    /// Lowest address the initial thread's stack may grow to. A fault in
    /// `[stack_limit, stack_top)` on an unmapped page grows the stack there
    /// (Linux's `VM_GROWSDOWN`); only a small window is mapped at startup so a
    /// runtime that probes its own stack size doesn't measure the whole
    /// reservation. `stack_top` is the address space's top (`base + size`).
    stack_limit: u64,
    /// Task id (a.k.a. tid): unique per task, returned by `gettid`.
    pid: i32,
    ppid: i32,
    /// Thread-group id, returned by `getpid`. For a single-threaded process
    /// `tgid == pid`; threads created with `CLONE_THREAD` share the leader's
    /// `tgid` but keep distinct `pid`s.
    tgid: i32,
    /// True for a `CLONE_THREAD` task (a thread, not a child process). Threads
    /// are not reaped by their parent's `wait4`.
    is_thread: bool,
    /// Signal delivered to the parent when this task terminates (the low byte of
    /// `clone`'s flags, or `clone3`'s `exit_signal`; `SIGCHLD`=17 for a plain
    /// `fork`). `0` for a `CLONE_THREAD` task — an individual thread's death does
    /// not signal the parent; only the thread group's exit does, and it carries
    /// the group *leader's* `exit_signal`.
    exit_signal: u8,
    /// Address-space id: an index into [`Kernel::spaces`]. Threads that share
    /// memory (`CLONE_VM`) share one `mm`; a forked child gets a fresh copy.
    mm: usize,
    /// File-descriptor-table id: an index into [`Kernel::file_tables`]. Threads
    /// created with `CLONE_FILES` (every pthread) share one table, so an fd
    /// opened by one thread is visible to all — load-bearing for libuv, whose
    /// async wakeups write an eventfd from one thread that another polls. A
    /// forked child gets a private copy. While a task runs its slice its table
    /// is *checked out* into [`ProcInfo::fds`]; between slices it lives in
    /// `file_tables[files]` (and `fds` holds an empty placeholder).
    files: usize,
    /// Filesystem-context id: an index into [`Shared::cwd_tables`]. Tasks created
    /// with `CLONE_FS` (every pthread, via `CLONE_THREAD`'s implied fs-sharing)
    /// share one entry, so a `chdir` in one is seen by all; a plain `fork` gets a
    /// private copy. Like [`ProcInfo::files`] the entry is *checked out* into
    /// [`ProcInfo::cwd`] while the task runs, and lives in `cwd_tables[fs]`
    /// between slices, with the `umask`, the other half of a filesystem context.
    fs: usize,
    /// `set_tid_address` / `CLONE_CHILD_CLEARTID`: on exit, zero this guest
    /// word and futex-wake it (lets `pthread_join` return). 0 = unset.
    clear_child_tid: u64,
    /// When `Some((mm, uaddr))`, this task is parked in `FUTEX_WAIT` on that
    /// address; cleared when woken.
    futex_wait: Option<futex::FutexKey>,
    /// The `FUTEX_WAIT_BITSET` mask of the current wait (all ones for a plain
    /// wait); a wake only releases waiters whose mask intersects its own.
    futex_bitset: u32,
    /// `futex_waitv`: every word the task is parked on (empty otherwise); a
    /// wake on any of them releases it, recording which in `futex_waitv_idx`.
    futex_waitv: Vec<futex::FutexKey>,
    futex_waitv_idx: usize,
    /// The current futex wait is a PI lock wait (`FUTEX_LOCK_PI`): only
    /// `FUTEX_UNLOCK_PI` (which hands over ownership) releases it.
    futex_pi: bool,
    /// Set by `FUTEX_WAKE` to release a parked waiter on its next slice.
    futex_woken: bool,
    /// The call it is blocked in is a futex wait (`futex`, `futex_wait`,
    /// `futex_waitv`), which a wake on its word ends by name: what
    /// [`Self::asleep_on_futex`] goes by. Not `futex_wait` being set, which
    /// it stays while a handler that interrupted the wait runs (and may
    /// block in some other call), and which other waits use too.
    futex_asleep: bool,
    run: RunState,
    /// Job control: set `true` when a posted SIGCONT resumed this task from
    /// `RunState::Stopped`, latching a "continued" event for a
    /// `wait4(WCONTINUED)`/`waitid(WCONTINUED)` parent to report. Cleared when
    /// reported. Irrelevant across fork (a fresh child starts `false`).
    continued: bool,
    /// Job control: set `true` once a `wait4(WUNTRACED)`/`waitid(WSTOPPED)`
    /// parent has reported this task's current stop, so the same stop isn't
    /// reported again on a later wait. Reset each time the task stops afresh (or
    /// is continued). Irrelevant across fork.
    stop_reported: bool,
    /// It stopped in signal delivery on its way back to user mode: once
    /// continued, delivery carries on before it runs any more user code, as
    /// Linux's `get_signal` loops on after `do_signal_stop` (a tracer sees
    /// the `SIGCONT` there, not at some later syscall).
    ///
    /// Also set on a task a memory cgroup's out-of-memory kill has picked
    /// while it was the one running, held for the snapshot of that failure:
    /// the `SIGKILL` left pending for it is acted on before it runs again.
    signal_resume: bool,
    /// A memory cgroup's out-of-memory kill picked it: the `SIGKILL`
    /// pending for it is that kill (which is what the snapshot of its
    /// process's failure says, not "a signal somebody sent").
    oom_victim: bool,
    /// Per-signal disposition (handler address / `SIG_DFL` / `SIG_IGN`, plus the
    /// flags, restorer, and mask from `rt_sigaction`). Indexed by signal number
    /// (1..=64); index 0 is unused.
    handlers: SigHand,
    /// Resource limits (see [`RLimits`]).
    rlimits: RLimits,
    /// Whether the thread group is alive (see [`GroupLife`]).
    life: GroupLife,
    /// The namespaces this task is in.
    ns: ns::NsProxy,
    /// This task's root directory (`chroot`), in its mount namespace's terms:
    /// held as [`Self::cwd`] is.
    root: OpenPath,
    /// Alternate signal stack (`sigaltstack`): `(base, size, flags)`. A handler
    /// registered `SA_ONSTACK` runs here instead of the interrupted stack —
    /// which is exactly how a runtime catches its own stack-overflow fault.
    altstack: (u64, u64, u64),
    /// Blocked-signal mask (bit `sig-1` set = blocked).
    blocked: u64,
    /// Pending-signal mask (bit `sig-1` set = pending).
    pending: u64,
    /// While a `sigsuspend` is in progress, the signal mask to restore when it
    /// returns (POSIX: `sigsuspend` installs a temporary mask, then restores the
    /// pre-call mask once a signal is delivered). `None` when no `sigsuspend` is
    /// active. Taken by the delivered handler (used as its `uc_sigmask`) or, if
    /// the wake was on an ignored signal, restored by `deliver_pending_signals`.
    sigsuspend_prev: Option<u64>,
    /// What `restart_syscall` resumes (Linux's `restart_block`): a sleep a
    /// signal cut short with `-ERESTART_RESTARTBLOCK`. `None`: it fails with
    /// `EINTR` (`do_no_restart_syscall`).
    restart_block: Option<signal::RestartBlock>,
    /// Process-group id (`setpgid`/`getpgid`/`getpgrp`). `0` means "not set
    /// yet — defaults to `pid`". Inherited across `fork`.
    pgid: i32,
    /// Session id (`setsid`/`getsid`). `0` means "defaults to `pid`".
    sid: i32,
    /// Real/effective/saved/fs user and group ids. The VM starts as root
    /// (all 0); a process may drop privileges (`setuid`/`setgid`/`setres*`),
    /// after which regaining them is `EPERM` — so a dropped-privilege program
    /// behaves correctly instead of silently staying root.
    creds: Creds,
    /// Scheduling attributes: policy (`SCHED_OTHER`=0/`FIFO`=1/`RR`=2/…) and
    /// real-time priority (a `SCHED_FIFO`/`SCHED_RR` task runs ahead of every
    /// fair one and of lower real-time priorities, see [`Shared::sched_key`]),
    /// `nice` (−20..19, which weights fair scheduling), and the CPU-affinity
    /// mask (0 for all CPUs; the SMP scheduler runs the task only on those,
    /// see [`ProcInfo::home_cpu`]).
    sched_policy: i32,
    sched_priority: i32,
    nice: i32,
    /// Guest OOM priority, shared by a thread group and inherited on fork.
    oom_score_adj: Arc<std::sync::atomic::AtomicI32>,
    affinity: u64,
    /// A real-time task's place among those of its priority: the least runs
    /// first (Linux's per-priority FIFO list). Reassigned when it is queued
    /// anew, as [`Self::rt_requeue`] asks.
    rt_seq: i64,
    /// Where the task is to go in its real-time queue when next looked at:
    /// [`RT_TAIL`] (it blocked, yielded, used up its `SCHED_RR` slice, is new
    /// or was given a priority) or [`RT_HEAD`] (its priority was lowered).
    rt_requeue: u8,
    /// CPU time (ns) of the current `SCHED_RR` time slice used so far.
    rt_slice_ns: u64,
    /// The CPU the task runs on or last ran on (what `getcpu` reports), or,
    /// once its home is another one, the CPU whose run queue it waits on
    /// (see [`Shared::move_to_home_queues`]): the one its
    /// [`Self::vruntime`] is counted on.
    cpu: u16,
    /// Parked: the task blocked on its last slice (futex/poll/wait4/stdin) and
    /// should not be re-run until something might wake it. Distinct from
    /// `RunState::Running` so the scheduler doesn't busy-spin re-running a
    /// blocked task, and so "is another task runnable?" excludes parked
    /// siblings (else a thread group all parks itself into a false deadlock).
    parked: bool,
    /// In a frozen cgroup (`cgroup.freeze`): not scheduled, though nothing
    /// about it changes, until thawed. A pending `SIGKILL` still runs it, to
    /// die. See [`ProcInfo::held`].
    frozen: bool,
    /// Absolute wall-clock deadline (ns since the UNIX epoch) at which a timed
    /// wait (`poll`/`ppoll`/`epoll_pwait` with a finite timeout) gives up and
    /// returns 0. `None` when the task holds no timed wait. Set on the first
    /// re-trap of the blocking syscall and checked on each later re-trap; once
    /// the wall clock passes it, the syscall completes with "timed out" instead
    /// of re-parking. This is what makes `setTimeout` fire — libuv sleeps in
    /// `epoll_pwait(timeout)` until the next timer is due.
    wake_deadline: Option<u128>,
    /// A `clock_nanosleep` on a CPU clock in progress: the CPU time (ns) it
    /// waits for, kept across re-traps as [`Self::wake_deadline`] keeps a
    /// timed wait's (which then holds when to look again).
    cpu_sleep: Option<u128>,
    /// Its last step ended blocked in a syscall (see [`Kernel::charge_step`]).
    blocked_step: bool,
    /// User instruction a blocked syscall must trap on again. A snapshot
    /// can put the vcpu back there before a kick interrupts it. Unlike
    /// `parked`, this survives a wake and intervening preemptions.
    retry_pc: Option<u64>,
    /// Bytes a blocked pipe or socket write has already queued, so the re-run of
    /// the syscall continues rather than starting over. 0 outside such a write.
    io_progress: u64,
    /// The syscall last entered — number, arguments, and the user stack and
    /// return addresses — for `/proc/<pid>/syscall` while the task waits in it.
    last_syscall: (u64, [u64; 6], u64, u64),
    /// A blocking `open` of a named FIFO waiting for the other end. The waiter
    /// already counts as a reader (or writer), so the other side's open can
    /// go; abandoning the wait takes that back.
    fifo_wait: Option<FifoWait>,
    /// CPU time consumed by this task, in nanoseconds: the wall time it has spent
    /// actually executing (each dispatched step's run + service), accumulated by
    /// the schedulers. A parked/blocked task doesn't advance it — which is what
    /// makes `CLOCK_THREAD_CPUTIME_ID` (this field) and `CLOCK_PROCESS_CPUTIME_ID`
    /// (the thread-group sum) measure CPU rather than wall time, per task rather
    /// than per host process.
    cpu_ns: u128,
    /// CPU time (ns) run under `SCHED_FIFO`/`SCHED_RR` since the task last
    /// blocked: what `RLIMIT_RTTIME` limits (Linux's `rt.timeout`). Zero for a
    /// task in a fair class, and for a new task.
    rt_run_ns: u64,
    /// A `cpu.max` of the task's cgroup holds it off the CPU until then.
    throttled_until: Option<u128>,
    /// Allocating past its memory cgroup's `memory.high` has it sleep until
    /// then (see [`memcg_high_delay`]); only `SIGKILL` cuts that short.
    high_delay_until: Option<u128>,
    /// I/O past an `io.max` of its cgroup has it wait until then, as Linux's
    /// `blk-throttle` holds the I/O itself back.
    io_delay_until: Option<u128>,
    /// What its CPU time counts for in fair scheduling because of its
    /// cgroup's `cpu.weight` (see [`crate::fs::cgroupfs::SchedState::scale`]).
    cg_scale: u64,
    /// The memory cgroup (frame allocator slot) what it allocates is charged
    /// to: its cgroup's.
    memcg: u16,
    /// Weighted *virtual* runtime for fair scheduling (CFS-style), in nice-0
    /// nanosecond units: each executed step adds its CPU delta scaled by
    /// `NICE0_WEIGHT / nice_weight(nice)`, so a low-priority (higher-`nice`) task's
    /// vruntime climbs faster and it is picked less. Both schedulers always run
    /// the runnable task with the *least* vruntime (clamped up to
    /// [`Shared::min_vruntime`] so a long-blocked task can't hoard the CPU on
    /// wake). Unlike [`Self::cpu_ns`] this is not real time — it exists only to
    /// order the run queue, and it is counted from the floor of the queue of
    /// [`Self::cpu`] (see [`Shared::move_to_home_queues`]). A forked child
    /// inherits the parent's value and CPU (via the `ProcInfo` clone) so it
    /// gets no free head start.
    vruntime: u128,
    /// CPU time (ns) of this task's *reaped* children, accumulated on `wait4`/
    /// `waitid` — Linux's `ru_utime` for `RUSAGE_CHILDREN` and `tms_cutime`.
    child_cpu_ns: u128,
    /// `ITIMER_REAL` (`alarm`/`setitimer`): absolute wall-clock deadline (ns since
    /// the epoch) at which `SIGALRM` is posted, or `None` when disarmed. The
    /// scheduler wakes a parked task at this deadline (like [`Self::wake_deadline`])
    /// so a real-time timer can interrupt a blocking syscall.
    alarm_deadline: Option<u128>,
    /// `ITIMER_REAL` reload interval (ns); `0` for a one-shot `alarm`. When the
    /// timer fires, `alarm_deadline` advances by this if non-zero, else disarms.
    alarm_interval_ns: u128,
    /// Absolute path of the running program (last `execve`, or the initial image),
    /// for the `/proc/self/exe` symlink. Empty until set.
    exe: String,
    /// That program's file; `None` if there is none by that name, and once
    /// the task has exited.
    program: Option<Arc<text::Program>>,
    /// The command name (`/proc/self/comm`, the `stat`/`status` name field, and
    /// what `PR_GET_NAME` returns). Initialized to the executable's basename at
    /// `execve`/boot, truncated to 15 bytes; `PR_SET_NAME`/`pthread_setname_np`
    /// overwrite it. Per-task so threads can name themselves independently.
    comm: String,
    /// The full launch command line (`/proc/self/cmdline`): the task's `argv`
    /// joined by NULs, exactly as the kernel presents it. Set at `execve`/boot.
    cmdline: Vec<u8>,
    /// The auxiliary vector the image was started with (`/proc/self/auxv`,
    /// Linux's `mm->saved_auxv`): raw `(type, value)` words through
    /// `AT_NULL`, captured at `execve`/boot and inherited across `fork`.
    auxv: Vec<u8>,
    /// arm64: the address of a `rt_sigreturn` trampoline page of this
    /// image's own, for handlers installed without `SA_RESTORER` where the
    /// vDSO has no `__kernel_rt_sigreturn` to give them (see
    /// `Kernel::aa64_sigtramp`). Mapped on first need, 0 until then;
    /// inherited across `fork` (the page is copied), reset by `execve`.
    sigtramp: u64,
    /// `PR_SET_NO_NEW_PRIVS` latch (sandboxing setups set and re-check it).
    no_new_privs: bool,
    /// `PR_SET_PDEATHSIG`: signal to send when the parent dies (stored/reported;
    /// delivery-on-parent-death is not yet wired). `0` = none.
    pdeathsig: u64,
    /// `PR_SET_DUMPABLE` state: `1` = `SUID_DUMP_USER` (the default), `0` =
    /// not dumpable, `2` = dumpable-by-root. Sandboxes set this and re-read it,
    /// so it must round-trip even though we never produce core dumps.
    dumpable: u64,
    /// The siginfo accompanying each pending *standard* signal (index = signal
    /// number), so an `SA_SIGINFO` handler sees the right `si_code`/`si_pid`/
    /// `si_value`. Standard signals coalesce (one `pending` bit), so this keeps
    /// the most recent info; `None` for a signal posted without siginfo (a bare
    /// `kill`, a fault). Real-time signals use [`Self::rt_queue`] instead.
    queued_siginfo: [Option<QueuedSig>; NSIG_SLOTS],
    /// Real-time signals (`>= SIGRTMIN`, 32) *queue* rather than coalesce: each
    /// send is delivered separately, FIFO, carrying its own `si_value`. Keyed by
    /// signal number; the `pending` bit for an RT signal mirrors "its queue is
    /// non-empty".
    rt_queue: BTreeMap<u32, VecDeque<QueuedSig>>,
    /// This is the copy left in the table while the task runs on an SMP worker:
    /// its handlers and mask may be stale, so a signal posted to it is never
    /// discarded here, only when the running task acts on it.
    in_flight: bool,
    /// A number no other task has had, kept for life: what the SMP scheduler
    /// knows a dispatched task by, since an `execve` from a thread can change
    /// its pid (and the old leader's) while it runs.
    serial: u64,
    /// While the task is dispatched to an SMP worker, a way to interrupt its
    /// vcpu there ([`crate::vcpu::Vcpu::kicker`]): a signal posted to it uses it,
    /// so a task computing without syscalls takes it now, not at the quantum.
    kick: Kicker,
    /// POSIX timers (`timer_create`) whose expirations are delivered to this
    /// task — see [`ptimer`]. Like `ITIMER_REAL` they wake the task at their
    /// deadline ([`ProcInfo::timer_deadline`]); unlike it, neither `fork`
    /// children nor new threads inherit them, and `execve` deletes them.
    ptimers: Vec<ptimer::PosixTimer>,
    /// `ioprio_set` value (`class << 13 | level`); 0 = never set (reads back
    /// as the nice-derived best-effort default).
    ioprio: u16,
    /// `set_mempolicy` mode and nodemask (node 0 is the only node).
    mempolicy: (u16, u64),
    /// Registered `rseq` area: `(address, length, signature)`. Per thread: a
    /// new thread starts unregistered, a fork child keeps the registration
    /// (same address in its copied memory), `execve` drops it.
    rseq: Option<(u64, u32, u32)>,
    /// `personality(2)` persona (0 = `PER_LINUX`).
    personality: u32,
    /// `set_robust_list` head (reported by `get_robust_list`).
    robust_list: u64,
    /// Capability sets and securebits (see [`caps`]), relative to its user
    /// namespace.
    caps: caps::CapSets,
    /// The System V semaphore this task is parked on in `semop`:
    /// `(semid, semnum, waiting-for-zero)` — what `GETNCNT`/`GETZCNT` count.
    sem_wait: Option<(i32, u16, bool)>,
    /// Supplementary group ids (`setgroups`/`getgroups`).
    groups: Vec<u32>,
    /// The thread pointer the kernel last installed: x86-64's FS base
    /// (`arch_prctl(ARCH_SET_FS)` or `CLONE_SETTLS`), a 32-bit ARM task's
    /// `TPIDRURO`. An x86-64 program told of FSGSBASE writes its base
    /// itself, so what the CPU has ([`Vcpu::fs_base`]) is what
    /// `ARCH_GET_FS`, a tracer, a snapshot and a core file are given, and
    /// this only where a vcpu keeps none.
    fs_base: u64,
    /// Assorted `prctl` state (see [`prctl`]).
    pr: prctl::PrctlState,
    /// seccomp mode and filters (see [`seccomp`]); inherited by children,
    /// kept across `execve`.
    seccomp: seccomp::SeccompState,
    /// Who traces this task and the stop it's in (see [`ptrace`]); `None` for
    /// a task that isn't traced.
    ptrace: Option<Box<ptrace::PtraceState>>,
    /// x86: the debug registers a debugger set (see [`hwbp`]); `None` until
    /// it does (or a debug trap sets the virtual `DR6`).
    debugregs: Option<Box<hwbp::DebugRegs>>,
    /// A Darwin task's state (see [`darwin`]): its system calls are
    /// Darwin's. `None` for a Linux task.
    #[cfg(feature = "darwin")]
    darwin: Option<Box<darwin::Task>>,
}

/// The subset of `siginfo_t` a queued/sent signal carries beyond its number,
/// filled by `rt_sigqueueinfo`/`kill` and written into the delivered frame.
#[derive(Clone, Copy, Debug)]
struct QueuedSig {
    /// `si_code`: `SI_USER` (0, from `kill`), `SI_QUEUE` (-1, from `sigqueue`), …
    code: i32,
    /// `si_errno`: 0 but for seccomp's `SECCOMP_RET_TRAP`, whose `SIGSYS`
    /// carries the filter's `SECCOMP_RET_DATA` there, and what a
    /// `rt_sigqueueinfo` caller put there.
    errno: i32,
    /// `si_pid`: the sending process.
    pid: i32,
    /// `si_uid`: the sending user (always 0 — the VM is single-user root).
    uid: u32,
    /// `si_value` (the `sigqueue` payload): an 8-byte union of int and pointer.
    value: u64,
}

/// Signal-table size: signals `1..=64` plus the unused index 0.
const NSIG_SLOTS: usize = 65;

/// A memfd's path in the filesystem every namespace shares: its number and
/// its name (a `/` in it kept as `\u{1}`, a path component having none).
fn memfd_path(seq: u64, name: &str) -> String {
    format!(
        "{}/{seq}:{}",
        crate::fs::mount::GLOBAL_DIR,
        name.replace('/', "\u{1}")
    )
}

/// What Linux calls a memfd at `path` in `/proc/<pid>/fd` and
/// `/proc/<pid>/maps`: `/memfd:NAME (deleted)`. `None` if it's no memfd.
pub(super) fn memfd_display(path: &str) -> Option<String> {
    let rest = path
        .strip_prefix(crate::fs::mount::GLOBAL_DIR)?
        .strip_prefix('/')?;
    let (_, name) = rest.split_once(':')?;
    Some(format!("/memfd:{} (deleted)", name.replace('\u{1}', "/")))
}

/// A filesystem context between its tasks' slices: the working directory and
/// the `umask`, which `CLONE_FS` shares.
#[derive(Clone, Debug)]
struct FsCtx {
    cwd: OpenPath,
    umask: u32,
    /// The root directory (`chroot`), which a `CLONE_FS` group shares too.
    root: OpenPath,
}

impl Default for ProcInfo {
    fn default() -> Self {
        Self {
            fds: FdTable::with_standard_streams(),
            cwd: OpenPath::root(),
            umask: 0o022,
            mmap_cursor: 0,
            mmap_floor: 0,
            stack_limit: 0,
            pid: 0,
            ppid: 0,
            tgid: 0,
            is_thread: false,
            exit_signal: SIGCHLD as u8, // a plain fork signals SIGCHLD on exit
            mm: 0,
            files: 0,
            fs: 0,
            clear_child_tid: 0,
            futex_wait: None,
            futex_bitset: u32::MAX,
            futex_waitv: Vec::new(),
            futex_waitv_idx: 0,
            futex_pi: false,
            futex_woken: false,
            futex_asleep: false,
            run: RunState::Running,
            continued: false,
            stop_reported: false,
            signal_resume: false,
            oom_victim: false,
            handlers: SigHand::default(),
            rlimits: RLimits::default(),
            life: GroupLife::default(),
            ns: ns::NsProxy::default(),
            root: OpenPath::root(),
            altstack: (0, 0, SS_DISABLE),
            blocked: 0,
            pending: 0,
            sigsuspend_prev: None,
            restart_block: None,
            pgid: 0,
            sid: 0,
            parked: false,
            frozen: false,
            wake_deadline: None,
            cpu_sleep: None,
            blocked_step: false,
            retry_pc: None,
            io_progress: 0,
            last_syscall: (0, [0; 6], 0, 0),
            fifo_wait: None,
            cpu_ns: 0,
            rt_run_ns: 0,
            throttled_until: None,
            high_delay_until: None,
            io_delay_until: None,
            cg_scale: crate::fs::cgroupfs::UNSCALED,
            memcg: 0,
            vruntime: 0,
            child_cpu_ns: 0,
            alarm_deadline: None,
            alarm_interval_ns: 0,
            exe: String::new(),
            program: None,
            comm: String::new(),
            cmdline: Vec::new(),
            auxv: Vec::new(),
            sigtramp: 0,
            no_new_privs: false,
            pdeathsig: 0,
            dumpable: 1,
            queued_siginfo: [None; NSIG_SLOTS],
            rt_queue: BTreeMap::new(),
            in_flight: false,
            serial: 0,
            kick: Kicker::default(),
            ptimers: Vec::new(),
            ioprio: 0,
            mempolicy: (0, 0),
            rseq: None,
            personality: 0,
            robust_list: 0,
            caps: caps::CapSets::full(),
            sem_wait: None,
            groups: Vec::new(),
            fs_base: 0,
            pr: prctl::PrctlState::default(),
            seccomp: seccomp::SeccompState::default(),
            ptrace: None,
            debugregs: None,
            creds: Creds::default(),
            sched_policy: 0, // SCHED_OTHER
            sched_priority: 0,
            nice: 0,
            oom_score_adj: Arc::default(),
            affinity: 0, // 0 = "all CPUs" (default; never a real mask)
            rt_seq: 0,
            rt_requeue: RT_TAIL,
            rt_slice_ns: 0,
            cpu: 0,
            #[cfg(feature = "darwin")]
            darwin: None,
        }
    }
}

/// A process's real/effective/saved-set/filesystem user and group ids. Default
/// is all-zero (root), and privileged (`euid == 0`) transitions can set any id;
/// once dropped, only the current real/effective/saved set may be restored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Creds {
    ruid: u32,
    euid: u32,
    suid: u32,
    fsuid: u32,
    rgid: u32,
    egid: u32,
    sgid: u32,
    fsgid: u32,
}

impl ProcInfo {
    /// What reaping this (dead) process adds to its parent's children's CPU
    /// time, and what `wait4` reports in its rusage (Linux's `RUSAGE_BOTH`):
    /// all its threads' time, those that exited before the leader too, and
    /// its own reaped children's.
    fn reaped_cpu_ns(&self) -> u128 {
        self.rlimits.cpu_ns().max(self.cpu_ns) + self.child_cpu_ns
    }

    /// Held back by a frozen cgroup, or one whose `cpu.max` quota is used up
    /// for now: not to be scheduled. A task with `SIGKILL` pending runs anyway,
    /// to die, as Linux's freezer lets it.
    fn held(&self) -> bool {
        let now = poll::now_ns();
        (self.frozen
            || self.throttled_until.is_some_and(|t| t > now)
            || self.high_delay_until.is_some_and(|t| t > now)
            || self.io_delay_until.is_some_and(|t| t > now)
            || self.darwin_suspended())
            && self.pending & (1 << (9 - 1)) == 0
    }

    /// A Darwin thread that `thread_suspend` or `task_suspend` holds.
    #[cfg(feature = "darwin")]
    fn darwin_suspended(&self) -> bool {
        self.darwin.as_ref().is_some_and(|d| d.held(self))
    }
    #[cfg(not(feature = "darwin"))]
    #[allow(clippy::unused_self)]
    const fn darwin_suspended(&self) -> bool {
        false
    }

    /// The SMP worker (CPU) task slot `slot` runs on, of `ncpus`: its home,
    /// `slot % ncpus` (a KVM vcpu is best kept on one thread), if its
    /// `sched_setaffinity` mask allows that, or else the first CPU it does.
    fn home_cpu(&self, slot: usize, ncpus: usize) -> usize {
        let home = slot % ncpus.max(1);
        let allowed = |c: usize| self.affinity == 0 || (c < 64 && self.affinity & (1 << c) != 0);
        if allowed(home) {
            home
        } else {
            (0..ncpus).find(|&c| allowed(c)).unwrap_or(home)
        }
    }

    /// Asleep in a call, to whoever asks for its state (`/proc`, a Darwin
    /// `thread_info` or `sysctl`): parked, or not back from the call it was
    /// parked in. The serial scheduler has every sleeper look again at what
    /// it waits for once a quantum ([`RECHECK_NS`]) by unparking it, and a
    /// sleeper with more virtual runtime than the task that is running only
    /// has its look, and is parked again, once that one stops: until then
    /// it read as running, though it never left its call, and `top` in a
    /// guest counted every sleeping process as running now and then.
    fn asleep(&self) -> bool {
        self.parked || self.blocked_step
    }

    /// Asleep in a futex wait that only a wake ends: parked on the word (or
    /// on `futex_waitv`'s), not woken, and no timeout or timer of its own
    /// due at `now`. Whatever else has to get it going — a signal, its
    /// process dying, a tracer — unparks it, as for the serial scheduler.
    fn asleep_on_futex(&self, now: u128) -> bool {
        self.parked
            && self.futex_asleep
            && !self.futex_woken
            && (self.futex_wait.is_some() || !self.futex_waitv.is_empty())
            && self.wake_deadline.is_none_or(|d| d > now)
            && self.timer_deadline().is_none_or(|d| d > now)
    }

    /// When this task next has to be looked at, if it's waiting on time: its
    /// timed wait and timers, or, held by a `cpu.max` or `memory.high`, the
    /// end of that.
    fn deadlines(&self) -> [Option<u128>; 2] {
        if self.held() {
            let thawed = |t: Option<u128>| t.filter(|_| !self.frozen);
            let other = self.high_delay_until.max(self.io_delay_until);
            [thawed(self.throttled_until), thawed(other)]
        } else {
            [self.wake_deadline, self.timer_deadline()]
        }
    }

    /// Whether this task holds capabilities over the whole VM, not just inside a
    /// user namespace of its own: what Linux's `capable()` asks for the
    /// resource-limit overrides (`CAP_IPC_LOCK`, `CAP_SYS_NICE`, ...).
    fn host_capable(&self, cap: u32) -> bool {
        self.caps.has(cap) && self.ns.user == 0
    }

    /// The earliest real-time timer deadline this task holds — its
    /// `ITIMER_REAL` (`alarm`/`setitimer`) or any armed POSIX timer — which the
    /// schedulers sleep until / wake the task at, like [`Self::wake_deadline`].
    fn timer_deadline(&self) -> Option<u128> {
        self.ptimers
            .iter()
            .filter_map(|t| t.deadline)
            .chain(self.alarm_deadline)
            .min()
    }

    /// How many signals are queued for this task, what `RLIMIT_SIGPENDING`
    /// counts (per user, across that user's tasks).
    fn queued_signals(&self) -> usize {
        self.rt_queue.values().map(VecDeque::len).sum::<usize>()
            + self.queued_siginfo.iter().filter(|q| q.is_some()).count()
    }

    /// Record the siginfo for a just-posted signal. Real-time signals (`>=
    /// SIGRTMIN`) append to their FIFO queue (each delivery is distinct);
    /// standard signals coalesce, keeping the newest info.
    fn post_siginfo(&mut self, sig: u64, qs: QueuedSig) {
        if sig >= SIGRTMIN {
            // Not without bound. (Linux refuses in `sigqueue` at RLIMIT_SIGPENDING;
            // past that, like there, the signal itself stays pending but its extra
            // deliveries don't queue.)
            const MAX_QUEUED: usize = 4096;
            if self.rt_queue.values().map(VecDeque::len).sum::<usize>() < MAX_QUEUED {
                self.rt_queue.entry(sig as u32).or_default().push_back(qs);
            }
        } else if (sig as usize) < NSIG_SLOTS {
            self.queued_siginfo[sig as usize] = Some(qs);
        }
    }

    /// Consume the siginfo for a signal about to be delivered/dequeued, and
    /// report whether *more* of that signal remains queued (only possible for
    /// real-time signals, whose `pending` bit must then stay set to redeliver).
    fn take_siginfo(&mut self, sig: u64) -> (Option<QueuedSig>, bool) {
        if sig >= SIGRTMIN {
            if let Some(q) = self.rt_queue.get_mut(&(sig as u32)) {
                let mut info = q.pop_front();
                let more = !q.is_empty();
                if !more {
                    self.rt_queue.remove(&(sig as u32));
                }
                if let Some(q) = &mut info {
                    ptimer::delivered(self, q);
                }
                return (info, more);
            }
            return (None, false);
        }
        let mut info = if (sig as usize) < NSIG_SLOTS {
            self.queued_siginfo[sig as usize].take()
        } else {
            None
        };
        if let Some(q) = &mut info {
            ptimer::delivered(self, q);
        }
        (info, false)
    }

    /// Drop a real-time signal's whole queue (it was ignored / the process is
    /// dying). A no-op for standard signals.
    fn drain_rt(&mut self, sig: u64) {
        if sig >= SIGRTMIN {
            self.rt_queue.remove(&(sig as u32));
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RunState {
    Running,
    /// Job-control stopped by SIGSTOP/SIGTSTP/SIGTTIN/SIGTTOU; carries the stop
    /// signal (for `WSTOPSIG`/`si_status`). A stopped task is not `Running`, so
    /// the scheduler's runnable predicates never dispatch it; a posted SIGCONT
    /// flips it back to `Running`. Reported to a `wait4(WUNTRACED)`/
    /// `waitid(WSTOPPED)` parent, then latched via `stop_reported`.
    Stopped(i32),
    /// In a ptrace stop (see [`ptrace`]): off the CPU until its tracer lets
    /// it go, whatever job control does meanwhile.
    Traced,
    Zombie(ExitCause),
}

/// How a task died, so `wait4`/`waitid` can encode the distinction Linux makes
/// between a normal exit and a signal death. The old model squashed both into a
/// single "shell exit code" (`128 + signal`), which `wait4` then always encoded
/// as `WIFEXITED` — so a child killed by a signal reported `WIFSIGNALED == 0`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ExitCause {
    /// Terminated normally via `exit`/`exit_group`; carries the exit code (only
    /// the low 8 bits are meaningful to `waitpid`).
    Exited(i32),
    /// Terminated by a signal's default (fatal) action or an uncaught fatal
    /// fault; carries the signal number.
    Signaled(i32),
}

impl ExitCause {
    /// The `waitpid` status word: `code << 8` for a normal exit (`WIFEXITED`),
    /// or the bare signal number for a signal death (`WIFSIGNALED`). The
    /// core-dump bit (`0x80`) is never set — nixvm produces no core files.
    fn wait_status(self) -> u32 {
        match self {
            ExitCause::Exited(c) => ((c & 0xff) as u32) << 8,
            ExitCause::Signaled(s) => (s & 0x7f) as u32,
        }
    }

    /// The scalar exit code a shell reports in `$?` (and nixvm returns as pid 1's
    /// process exit): the exit code, or `128 + signal` for a signal death.
    fn shell_code(self) -> i32 {
        match self {
            ExitCause::Exited(c) => c & 0xff,
            ExitCause::Signaled(s) => 128 + s,
        }
    }

    /// `waitid` `si_code`: `CLD_EXITED` (1) or `CLD_KILLED` (2).
    fn si_code(self) -> i32 {
        match self {
            ExitCause::Exited(_) => 1,
            ExitCause::Signaled(_) => 2,
        }
    }

    /// `waitid` `si_status`: the exit code for a normal exit, else the signal.
    fn si_status(self) -> i32 {
        match self {
            ExitCause::Exited(c) => c & 0xff,
            ExitCause::Signaled(s) => s,
        }
    }
}

/// Outcome of a [`Kernel::pump`] step in interactive mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pumped {
    /// pid 1 exited with this code; the machine is done.
    Exited(i32),
    /// Every runnable task is parked waiting for input; feed stdin and pump
    /// again to resume (e.g. the shell is blocked on a `read` of its terminal).
    Blocked,
    /// [`Kernel::pump_for`]'s time budget ran out with work still to do: the
    /// guest is computing. Pump again soon (after letting the embedder's
    /// event loop run).
    Busy,
}

/// The result of servicing one guest exit, telling the scheduler what to do
/// with the task's vcpu next.
/// Unmapped guard reserved between the initial stack's low bound and the top of
/// the anonymous-`mmap` arena, mirroring Linux's `stack_guard_gap` (256 pages).
///
/// A runtime that measures its own stack by probing downward until it hits
/// unmapped memory (JSC/Bun does this with `mremap`, to size its JS-recursion
/// limit) must find that boundary at the real stack bottom. Without the gap the
/// arena's first mapping sits flush against the stack, so the probe walks past
/// the true bottom and the runtime concludes it has a far larger stack than is
/// mapped — then recurses off the end of it into the heap.
const STACK_GUARD_GAP: u64 = 256 * PAGE_SIZE;

/// `sigaltstack` disabled (`SS_DISABLE`).
const SS_DISABLE: u64 = 2;
/// `PER_LINUX32`: the personality of a 32-bit platform (`linux32`).
const PER_LINUX32: u32 = 0x0008;
/// `sigaction` flag: run the handler on the alternate signal stack.
const SA_ONSTACK: u64 = 0x0800_0000;
/// `sigaction` flag: restart an interruptible syscall after the handler returns
/// (rather than failing it with `EINTR`).
const SA_RESTART: u64 = 0x1000_0000;
/// `sigaction` flag: don't block the signal itself while its handler runs, so
/// the handler can be re-entered by another instance of the same signal.
const SA_NODEFER: u64 = 0x4000_0000;
/// `sigaction` flag: reset the disposition to `SIG_DFL` on entry to the handler
/// (a one-shot handler; the classic `signal()` semantics).
const SA_RESETHAND: u64 = 0x8000_0000;
/// Lowest real-time signal (`SIGRTMIN` at the kernel ABI). Signals `>=` this
/// queue rather than coalesce.
const SIGRTMIN: u64 = 32;
/// The synchronous fault signals this kernel can deliver to a handler.
const SIGILL: u64 = 4;
const SIGTRAP: u64 = 5;
const SIGBUS: u64 = 7;
const SIGFPE: u64 = 8;
const SIGSEGV: u64 = 11;
/// Posted when an `ITIMER_REAL` (`alarm`/`setitimer`) deadline passes.
const SIGALRM: u64 = 14;
/// Posted to a process that writes to a pipe/socket with no reader.
const SIGPIPE: u64 = 13;
/// Sent to a process's parent when a child terminates (so a blocked `wait`
/// wakes to reap it).
const SIGCHLD: u64 = 17;
/// `vm.mmap_min_addr` at boot (`CONFIG_DEFAULT_MMAP_MIN_ADDR`): the low
/// 64 KiB, which then only a task with `CAP_SYS_RAWIO` may map.
const DEFAULT_MMAP_MIN_ADDR: u64 = 0x1_0000;

/// `RLIMIT_CPU`'s soft limit was passed.
const SIGXCPU: u64 = 24;
/// A write went past `RLIMIT_FSIZE`.
const SIGXFSZ: u64 = 25;

// ---- clone(2)/clone3(2) flags (asm-generic; identical on x86-64 & aarch64) ---
// The child's termination signal is the low byte of `clone`'s `flags` (or
// `clone3`'s `exit_signal` field); these named bits occupy the high 3 bytes.
/// Share the address space with the caller (a thread) rather than copying it.
const CLONE_VM: u64 = 0x0000_0100;
/// Share the filesystem context (cwd/umask/root) — a `chdir` is seen groupwide.
const CLONE_FS: u64 = 0x0000_0200;
/// Share the open-file-descriptor table.
const CLONE_FILES: u64 = 0x0000_0400;
/// Share the table of signal handlers (implied by `CLONE_THREAD`).
const CLONE_SIGHAND: u64 = 0x0000_0800;
/// Allocate a pidfd for the child and store it at the `parent_tid`/`pidfd` slot.
const CLONE_PIDFD: u64 = 0x0000_1000;
/// Continue tracing the child if the caller is being traced (ptrace).
const CLONE_PTRACE: u64 = 0x0000_2000;
/// Suspend the caller until the child `execve`s or exits (`vfork`).
const CLONE_VFORK: u64 = 0x0000_4000;
/// Make the child a sibling: its parent is the caller's parent, not the caller.
const CLONE_PARENT: u64 = 0x0000_8000;
/// Put the child in the caller's thread group (shared tgid; a thread).
const CLONE_THREAD: u64 = 0x0001_0000;
/// New mount namespace.
const CLONE_NEWNS: u64 = 0x0002_0000;
/// Share System V semaphore undo state.
const CLONE_SYSVSEM: u64 = 0x0004_0000;
/// Seed the child's thread-pointer (TLS) register.
const CLONE_SETTLS: u64 = 0x0008_0000;
/// Write the child's tid into the caller's memory at `parent_tid`.
const CLONE_PARENT_SETTID: u64 = 0x0010_0000;
/// Zero+futex-wake the child's `child_tid` word when the child exits (join).
const CLONE_CHILD_CLEARTID: u64 = 0x0020_0000;
/// Obsolete no-op (historically "detach"; the kernel ignores it).
const CLONE_DETACHED: u64 = 0x0040_0000;
/// Forbid the tracing process from forcing `CLONE_PTRACE` on this child.
const CLONE_UNTRACED: u64 = 0x0080_0000;
/// Write the child's tid into the child's memory at `child_tid`.
const CLONE_CHILD_SETTID: u64 = 0x0100_0000;
/// New cgroup namespace.
const CLONE_NEWCGROUP: u64 = 0x0200_0000;
/// New UTS (hostname) namespace.
const CLONE_NEWUTS: u64 = 0x0400_0000;
/// New System V IPC namespace.
const CLONE_NEWIPC: u64 = 0x0800_0000;
/// New user namespace.
const CLONE_NEWUSER: u64 = 0x1000_0000;
/// New PID namespace.
const CLONE_NEWPID: u64 = 0x2000_0000;
/// New network namespace.
const CLONE_NEWNET: u64 = 0x4000_0000;
/// Share the I/O context (block-layer scheduling).
const CLONE_IO: u64 = 0x8000_0000;
/// (`clone3` only) Reset all signal handlers to `SIG_DFL` in the child.
const CLONE_CLEAR_SIGHAND: u64 = 0x1_0000_0000;
/// (`clone3` only) Place the child into the cgroup named by `cl_args.cgroup`.
const CLONE_INTO_CGROUP: u64 = 0x2_0000_0000;
/// Every `clone`/`clone3` flag nixvm recognizes (the union of the bits above),
/// so an unknown high bit can be reported as `EINVAL` the way Linux does.
const CLONE_ALL_FLAGS: u64 = CLONE_VM
    | CLONE_FS
    | CLONE_FILES
    | CLONE_SIGHAND
    | CLONE_PIDFD
    | CLONE_PTRACE
    | CLONE_VFORK
    | CLONE_PARENT
    | CLONE_THREAD
    | CLONE_NEWNS
    | CLONE_SYSVSEM
    | CLONE_SETTLS
    | CLONE_PARENT_SETTID
    | CLONE_CHILD_CLEARTID
    | CLONE_DETACHED
    | CLONE_UNTRACED
    | CLONE_CHILD_SETTID
    | CLONE_NEWCGROUP
    | CLONE_NEWUTS
    | CLONE_NEWIPC
    | CLONE_NEWUSER
    | CLONE_NEWPID
    | CLONE_NEWNET
    | CLONE_IO
    | CLONE_CLEAR_SIGHAND
    | CLONE_INTO_CGROUP;

/// The fully-decoded arguments of a `clone`/`clone3`, normalized so the shared
/// [`Kernel::do_clone`] core is arch- and syscall-independent. Legacy `clone`
/// packs the termination signal into the low byte of `flags` and (for
/// `CLONE_PIDFD`) reuses the `parent_tid` pointer as the pidfd output; `clone3`
/// carries both as their own fields. Both are lowered to this.
#[derive(Default)]
struct CloneArgs {
    /// The clone flags with the exit-signal byte masked off.
    flags: u64,
    /// Child stack pointer (top of the stack region; grows down). 0 = inherit.
    stack_ptr: u64,
    /// Guest address to write the child tid to (`CLONE_PARENT_SETTID`).
    parent_tid: u64,
    /// Guest address for the child-tid word (`CLONE_CHILD_SETTID`/`CLEARTID`).
    child_tid: u64,
    /// New thread pointer (`CLONE_SETTLS`).
    tls: u64,
    /// Signal delivered to the parent on the child's exit (0 for a thread).
    exit_signal: u64,
    /// Guest address to write the allocated pidfd to (`CLONE_PIDFD`), else 0.
    pidfd_ptr: u64,
    /// The cgroup `CLONE_INTO_CGROUP` puts the child in.
    cgroup: Option<u32>,
}

/// One signal's disposition, as `rt_sigaction` records it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SigAction {
    /// Handler address, `SIG_DFL` (0), or `SIG_IGN` (1).
    handler: u64,
    flags: u64,
    /// Trampoline the handler returns *to*; it invokes `rt_sigreturn`.
    restorer: u64,
    /// Signals blocked for the duration of the handler.
    mask: u64,
}

/// Top of the anonymous-`mmap` arena given the initial stack's low bound and the
/// arena floor: a guard gap below the stack (full [`STACK_GUARD_GAP`] when the
/// arena is roomy, one page when it is tiny — as in unit tests — so the arena
/// stays usable), clamped to the floor.
fn arena_top(stack_bottom: u64, floor: u64) -> u64 {
    let room = stack_bottom.saturating_sub(floor);
    let guard = if room > STACK_GUARD_GAP * 4 {
        STACK_GUARD_GAP
    } else {
        PAGE_SIZE
    };
    stack_bottom.saturating_sub(guard).max(floor)
}

/// The anonymous-`mmap` arena for one address space: a region `[floor, top)`
/// carved downward from `top`, plus a free list of ranges returned by `munmap`.
///
/// The free list is what makes this an allocator rather than a bump pointer. A
/// long-running guest that maps and unmaps repeatedly — a JS engine cycling JIT
/// code buffers and heap blocks is the extreme case — would otherwise walk the
/// cursor to the floor and start failing with `ENOMEM` while most of the arena
/// sat unused, since nothing ever reclaimed it.
#[derive(Debug, Clone, Default)]
struct Arena {
    /// Next bump allocation ends here (allocations grow *down* from `top`).
    cursor: u64,
    /// Allocations may not go below this.
    floor: u64,
    /// The arena's high bound — the initial `cursor`. Used to tell an address
    /// inside the arena (reclaimable) from one outside it (an image segment).
    top: u64,
    /// Freed ranges `(addr, len)`, sorted by address and coalesced.
    free: Vec<(u64, u64)>,
}

impl Arena {
    /// Drop the list of freed ranges, once nothing will allocate from this again.
    fn forget(&mut self) {
        self.free = Vec::new();
    }

    fn new(top: u64, floor: u64) -> Self {
        Self {
            cursor: top,
            floor,
            top,
            free: Vec::new(),
        }
    }

    /// Carve `len` bytes: reuse a freed range if one fits, else bump the cursor.
    /// `None` when the arena is exhausted.
    fn alloc(&mut self, len: u64) -> Option<u64> {
        // First fit over the free list, splitting the remainder back in.
        if let Some(i) = self.free.iter().position(|&(_, flen)| flen >= len) {
            let (addr, flen) = self.free[i];
            if flen == len {
                self.free.remove(i);
            } else {
                // Keep the low part free, hand back the high part, so adjacent
                // frees still coalesce downward.
                self.free[i] = (addr, flen - len);
            }
            return Some(addr + (flen - len));
        }
        let new_top = self.cursor.checked_sub(len)?;
        if new_top < self.floor {
            return None;
        }
        self.cursor = new_top;
        Some(new_top)
    }

    /// Whether `[addr, addr+len)` lies entirely inside one freed range — i.e.
    /// arena space nothing owns, which a caller may [`Arena::claim`].
    fn is_free(&self, addr: u64, len: u64) -> bool {
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        self.free.iter().any(|&(a, l)| a <= addr && end <= a + l)
    }

    /// Take `[addr, addr+len)` out of the arena's free space because something
    /// now occupies it without going through [`Arena::alloc`] (an in-place
    /// `mremap` grow, a `MAP_FIXED` mapping). Otherwise a later `alloc` would
    /// hand the same pages out again and the new mapping would zero-fill them
    /// under their owner. Covers both the free list and the never-used bump
    /// region below the cursor; ranges outside the arena are left alone.
    fn claim(&mut self, addr: u64, len: u64) {
        let Some(end) = addr.checked_add(len) else {
            return;
        };
        if len == 0 {
            return;
        }
        // Drop the overlap from every freed range, keeping any remainders.
        let mut kept = Vec::with_capacity(self.free.len() + 1);
        for &(a, l) in &self.free {
            let e = a + l;
            if e <= addr || a >= end {
                kept.push((a, l));
                continue;
            }
            if a < addr {
                kept.push((a, addr - a));
            }
            if e > end {
                kept.push((end, e - end));
            }
        }
        self.free = kept;
        // Inside the bump region: lower the cursor past the claimed range and
        // keep whatever lies between it and the old cursor as free space.
        if addr < self.cursor && end > self.floor {
            let old = self.cursor;
            self.cursor = addr.max(self.floor);
            if end < old {
                let pos = self.free.partition_point(|&(a, _)| a < end);
                self.free.insert(pos, (end, old - end));
            }
        }
    }

    /// Return `[addr, addr+len)` to the arena, coalescing with its neighbours.
    ///
    /// The guest is not trusted here: it may `munmap` an image segment, a
    /// `MAP_FIXED` range we never handed out, or the same range twice. Anything
    /// outside the *allocated* window `[cursor, top)` is ignored, and a range
    /// already on the free list is ignored — otherwise a double free would walk
    /// the cursor past `top` and later allocations would hand out addresses
    /// above the arena, i.e. inside the initial stack.
    fn free_range(&mut self, addr: u64, len: u64) {
        let Some(end) = addr.checked_add(len) else {
            return;
        };
        if len == 0 || addr < self.cursor || end > self.top {
            return;
        }
        // Already free? (double munmap, or a sub-range of a freed block)
        if self.free.iter().any(|&(a, l)| addr < a + l && a < end) {
            return;
        }
        // Sitting right on the cursor: give it straight back to the bump region
        // and absorb anything that just became adjacent.
        if addr == self.cursor {
            self.cursor = end;
            while let Some(i) = self.free.iter().position(|&(a, _)| a == self.cursor) {
                self.cursor += self.free[i].1;
                self.free.remove(i);
            }
            debug_assert!(self.cursor <= self.top);
            return;
        }
        let pos = self.free.partition_point(|&(a, _)| a < addr);
        self.free.insert(pos, (addr, len));
        // Coalesce with the next, then the previous, entry.
        if pos + 1 < self.free.len() {
            let (na, nl) = self.free[pos + 1];
            if end == na {
                self.free[pos].1 += nl;
                self.free.remove(pos + 1);
            }
        }
        if pos > 0 {
            let (pa, pl) = self.free[pos - 1];
            if pa + pl == addr {
                self.free[pos - 1].1 += self.free[pos].1;
                self.free.remove(pos);
            }
        }
    }
}

enum Serviced {
    /// Syscall done. `service` has already written the result into the vcpu (it
    /// does so before delivering any pending signal, so an interrupted syscall's
    /// signal frame captures the real return value); the caller just resumes,
    /// honoring `yield_now`. It must NOT re-write the result — the interpreter's
    /// `set_syscall_ret` advances the pc past `syscall`, so a second call drifts.
    SetRet,
    /// Resume compute without touching the result register (interrupt / execve
    /// replaced the image).
    Resume,
    /// The syscall would block; leave the guest PC on the `svc` and retry later.
    Blocked,
    /// The task became a zombie (exit, fault, or halt).
    Ended,
}

/// What one in-place SMP service step decided about the task's *next* step,
/// after [`Kernel::smp_service_step`] applied the syscall result to the vcpu.
/// The worker uses this to keep running the same vcpu (the hot path — no thread
/// hand-off) or to end its slice and report back to the scheduler.
enum SliceStep {
    /// Progress made; keep running the same vcpu.
    Continue,
    /// `sched_yield`: the task is still runnable but wants to give siblings a
    /// turn, so end the slice.
    Yielded,
    /// The task blocked (futex/poll/wait4/…); end the slice and park it.
    Blocked,
    /// The task became a zombie; end the slice.
    Ended,
}

/// Why an SMP worker's slice ended, shipped back to the scheduler main loop so
/// it can park/re-dispatch/reap the task. Carries the vcpu back so its home
/// worker keeps it (KVM vcpu→thread affinity).
enum SliceOutcome {
    /// The task blocked; `bool` is whether it serviced any syscall before
    /// blocking (i.e. made progress worth waking other blocked waiters for).
    Blocked(bool),
    /// The task became a zombie.
    Ended,
    /// The task yielded (still runnable).
    Yielded,
    /// The slice hit the syscall-count quantum (`slice_cap`) without blocking;
    /// the task is still runnable.
    Preempted,
    /// A backend error surfaced from `run`/`reconcile`.
    Err(VcpuError),
}

/// How often the serial scheduler has parked tasks re-check their waits while
/// others keep running: the scheduling quantum's default.
const RECHECK_NS: u128 = 10_000_000;

/// [`ProcInfo::rt_requeue`]: to the back of its real-time priority's queue.
const RT_TAIL: u8 = 1;
/// [`ProcInfo::rt_requeue`]: to the front of it.
const RT_HEAD: u8 = 2;
/// `SCHED_RR`'s time slice, Linux's `RR_TIMESLICE`.
const RR_SLICE_NS: u64 = 100_000_000;
/// Linux's fair server: of each second a CPU spends running real-time tasks,
/// the last 50 ms go to the fair tasks that are waiting, so a real-time task
/// that never sleeps can't starve them for good (`dl_server_init`'s defaults).
const FAIR_SERVER_PERIOD_NS: u128 = 1_000_000_000;
const FAIR_SERVER_RUNTIME_NS: u128 = 50_000_000;

/// The scheduling attributes another task can change while this one runs.
fn sched_attrs(p: &ProcInfo) -> (i32, i32, i32, u64, u8) {
    (
        p.sched_policy,
        p.sched_priority,
        p.nice,
        p.affinity,
        p.rt_requeue,
    )
}

/// A task's real-time priority, 1..=99, if it's in a real-time class
/// (`SCHED_FIFO`, `SCHED_RR`); `SCHED_DEADLINE` counts as above them all.
fn rt_priority(p: &ProcInfo) -> Option<u32> {
    match p.sched_policy {
        1 | 2 => Some(p.sched_priority.clamp(1, 99) as u32),
        6 => Some(100),
        _ => None,
    }
}

/// Poll interval while every task is parked but a host connection is live: the
/// scheduler sleeps this long, then retries a round that re-checks host-socket
/// readiness. Short enough that an arriving HTTP response is picked up promptly,
/// long enough that the idle poll isn't a busy spin.
const HOST_IO_POLL_NS: u128 = 1_000_000; // 1 ms

/// A slice the SMP scheduler has handed to a worker, until it comes back.
struct Dispatched {
    /// The task it runs, by [`ProcInfo::serial`].
    serial: u64,
    /// The worker running it.
    worker: usize,
    /// The progress epoch when it was dispatched.
    epoch: u64,
    /// [`Shared::wakes`] when it was dispatched.
    wakes: u64,
    /// Its vcpu's [`Kicker`], to cut the run short when the run as a whole
    /// is over.
    kick: Kicker,
}

/// How a CPU's thread tells the SMP scheduler, which is waiting for some
/// slice to end, that a task was woken: it may have a CPU idle to run on now,
/// rather than once the task that woke it stops running.
#[derive(Default)]
struct SchedPoke {
    /// One is on its way to the scheduler, which hasn't looked since.
    pending: std::sync::atomic::AtomicBool,
    /// Wakes the scheduler up, while it runs.
    send: Mutex<Option<Box<dyn Fn() + Send>>>,
}

impl SchedPoke {
    fn poke(&self) {
        use std::sync::atomic::Ordering::SeqCst;
        if !self.pending.swap(true, SeqCst)
            && let Some(send) = self
                .send
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref()
        {
            send();
        }
    }

    /// The scheduler is about to look.
    fn seen(&self) {
        self.pending
            .store(false, std::sync::atomic::Ordering::SeqCst);
    }

    fn set(&self, send: Option<Box<dyn Fn() + Send>>) {
        *self.send.lock().unwrap_or_else(PoisonError::into_inner) = send;
        self.seen();
    }
}

/// What the SMP scheduler does when every task is blocked and nothing is in
/// flight — mirrors the serial scheduler's stall handling.
enum StallAction {
    /// A timed wait is pending; sleep the main thread to this absolute deadline
    /// (ns since the epoch), then force a retry so the waiter re-checks it.
    SleepUntil(u128),
    /// No timer, first stall since the last progress: force one retry round to
    /// catch a lost wake / host I/O / a freshly-reaped child.
    Retry,
    /// No timer and the forced retry made no progress: a genuine deadlock.
    Deadlock,
}

/// Whose turn it is among the tasks of one address space whose vcpus hold
/// its lock for a whole run ([`Vcpu::needs_locked_run`]: a software CPU).
/// Only one of them runs at a time, whatever CPUs they are on, and each has
/// its turn for a slice, in the order they came for it ([`Turn::take`]).
///
/// They used to take the space's lock for each step instead (a run, then
/// the service of what ended it) and stand in line for it again for the
/// next, so who went on was the host's mutex's choice, made thousands of
/// times a second, and no mutex chooses by how long each has had. Where it
/// passes the lock on (macOS), a thread with short steps (filling memory,
/// a fault a page) had one of them for each of the others' long ones
/// (computing, milliseconds a run) and was hundreds of times slower for
/// it, and one coming for the lock anew waited seconds for a single
/// system call; where whoever asks first has it (Linux's futex), the
/// thread with short steps kept it and the others stood still.
#[derive(Default)]
struct Turn {
    /// The number the next to come gets, and the number whose turn it is.
    line: Mutex<(u64, u64)>,
    /// Told when a turn is over.
    over: Condvar,
}

impl Turn {
    /// Wait for the turn, behind those who came for it before; it lasts
    /// until what this returns is dropped. (The CPU's thread waits here
    /// with nothing held: the one whose turn it is never waits for it.)
    fn take(&self) -> TurnTaken<'_> {
        let mut line = self.line.lock().unwrap_or_else(PoisonError::into_inner);
        let mine = line.0;
        line.0 += 1;
        while line.1 != mine {
            line = self.over.wait(line).unwrap_or_else(PoisonError::into_inner);
        }
        TurnTaken(self)
    }

    /// How many wait for the turn behind the one who has it.
    #[cfg(test)]
    fn waiting(&self) -> u64 {
        let line = self.line.lock().unwrap();
        (line.0 - line.1).saturating_sub(1)
    }
}

/// A turn, until it is dropped (see [`Turn::take`]).
struct TurnTaken<'a>(&'a Turn);

impl Drop for TurnTaken<'_> {
    fn drop(&mut self) {
        let mut line = self.0.line.lock().unwrap_or_else(PoisonError::into_inner);
        line.1 += 1;
        drop(line);
        self.0.over.notify_all();
    }
}

/// One SMP worker's slice: run the guest lockless (KVM) or under the memory
/// lock (interpreter) to its next exit, then service that exit **in place** —
/// acquire the big kernel lock and call [`Kernel::smp_service_step`] — and, as
/// long as the task stays runnable, loop and run it again on this same thread.
/// This is the core of the syscall hot path: a guest doing millions of
/// `clock_gettime`s never leaves its worker thread, paying only an uncontended
/// lock per syscall instead of a full worker→main→worker hand-off.
///
/// Lock order is **memory lock → kernel lock**: the service step takes the
/// task's `Arc<Mutex<GuestMemory>>` first and the kernel lock second, and the
/// only other lock sites (a locked interpreter `run`, or a KVM `reconcile`) take
/// the memory lock alone. So the kernel lock is always the last lock acquired —
/// a worker never blocks on the memory lock while holding the kernel lock — and
/// with the service step only ever touching its *own* task's space there is no
/// lock cycle. (Holding the memory lock across the kernel lock, rather than the
/// reverse, keeps a long interpreter run in one address space from stalling
/// syscall servicing for every *other* address space.)
///
/// A task whose vcpu holds the memory lock for its whole run has the slice
/// as its `turn` among the tasks of its address space (see [`Turn`]), and
/// takes no lock before the turn is its own.
#[allow(clippy::too_many_arguments)]
fn run_slice_smp(
    kernel: &Kernel,
    slice_cap: u32,
    i: usize,
    serial: u64,
    mut vcpu: Box<dyn Vcpu>,
    space: &Arc<Mutex<GuestMemory>>,
    homeward: u64,
    turn: Option<&Turn>,
) -> (usize, Box<dyn Vcpu>, SliceOutcome) {
    // Its first step is charged from here, the wait for its turn included
    // (as the wait for the space's lock was): the task has its CPU all that
    // while, and whatever shares the CPU with it waits as long.
    let mut first_step = Some(crate::clock::now_monotonic().as_nanos());
    let _turn = turn.map(Turn::take);
    let mut count: u32 = 0;
    let mut progressed = false;
    // Exits this slice resumed the task from that weren't system calls, and
    // whether that is as many as a quantum allows (see `Kernel::run_slice`).
    let (mut resumes, mut quantum_due) = (0u32, false);
    // The program its address space held when this task last ran; another
    // thread's `execve` changes it, and then this thread is gone. Read *before*
    // the zombie check below: an `execve` marks its siblings dead (`de_thread`)
    // and only then replaces the image, both under this memory lock, so either
    // the generation read here is the old one (and the run below sees it
    // change) or the kill is already visible. Read after the check, an exec
    // landing in between let this thread run its old registers in the new
    // image — faulting there and corrupting the program just loaded.
    //
    // The same goes for a sibling's `exit_group` (`kill_gen`): it marks this
    // thread dead and tears the address space down under the space's lock,
    // between two of this worker's steps — neither of which holds the lock
    // across the gap — and the thread must not then go back to user code
    // (it faulted on the first instruction after its syscall, in nothing).
    let (mut image, mut kills) = {
        let mem = space.lock().unwrap();
        (mem.exec_gen, mem.kill_gen)
    };
    // This vcpu's runs with the lock released, and what calls it out of them.
    let unlocked = Arc::new(crate::vcpu::mem::UnlockedRun::default());
    let kick = vcpu.kicker();
    // How long a slice lasts (see [`crate::vcpu::preempt_quantum`]), and
    // when this one began.
    let quantum = crate::vcpu::preempt_quantum();
    let slice_start = crate::clock::now_monotonic();
    // A task killed while it waited for this worker (another thread's `execve`
    // or `exit_group` took its process): it never runs again.
    // Continued out of a stop in signal delivery, delivery goes on before
    // any user code runs (see `ProcInfo::signal_resume`).
    let (mut resumed, rseq) = {
        let mut sh = kernel.shared.lock().unwrap();
        if is_dead(&sh, i, serial) {
            return (i, vcpu, SliceOutcome::Ended);
        }
        // A tracer changed its registers while it was stopped in user mode.
        if let Some(p) = sh.procs[i].as_mut() {
            p.info.resume_user(kernel.arch, vcpu.as_mut());
        }
        let p = sh.procs[i].as_ref().map(|p| &p.info);
        (
            p.is_some_and(|p| p.signal_resume),
            p.and_then(|p| Some((p.rseq?, p.cpu))),
        )
    };
    // Others may have had its CPU since it last ran, or it has another
    // now: its restartable-sequence area is brought up to date before its
    // first run below (see `Kernel::rseq_resume`), and again when another
    // thread's `membarrier` asks (`GuestMemory::rseq_gen`).
    let mut rseq = rseq;
    let mut rseq_due = rseq.is_some();
    let mut rseq_gen = None;
    loop {
        // Another CPU's thread panicked: the run is over.
        if kernel.cpu_failed.load(std::sync::atomic::Ordering::Relaxed) {
            return (i, vcpu, SliceOutcome::Ended);
        }
        // Step start, for CPU-time accounting (charged in `smp_service_step`).
        let step_start = first_step
            .take()
            .unwrap_or_else(|| crate::clock::now_monotonic().as_nanos());
        // ---- run phase: no kernel lock held ----
        // Interpreter reads/writes guest memory *through* GuestMemory, so it must
        // hold the memory lock for the whole run. KVM executes against the mapped
        // memslot: take the lock only to load the address space into the vcpu,
        // then drop it so KVM_RUN runs in parallel with every other vcpu — the
        // other threads of this address space (CLONE_VM) included, each on
        // its own host thread's kernel stack. They share one page-table tree:
        // the run is entered in the space's list of them, and whoever takes a
        // mapping away (under the lock) calls it out of the guest first, so
        // its TLB never holds a mapping that is gone (see
        // `GuestMemory::enter_unlocked`).
        // The lock is dropped at the end of this block — before the service phase
        // re-acquires it — so a locked run never self-deadlocks.
        let synthetic = std::mem::take(&mut resumed);
        // The slice has had its quantum of time, though none of its runs
        // lasted that long (the vcpu's own interrupt comes a quantum into
        // one run): a task that makes a system call or takes a fault every
        // few milliseconds was only ever stopped by the count of them,
        // seconds later on a software CPU, while the task it shares its CPU
        // with waited — or minutes, filling memory a page a fault, and then
        // waited as long itself for the other to have had as much.
        let time_up = quantum
            .is_some_and(|q| step_start.saturating_sub(slice_start.as_nanos()) >= q.as_nanos());
        // The kernel's own interrupt, after many resumes with no system
        // call or once the slice's time is up: the end of the slice,
        // whatever else is going on.
        let made = !synthetic && (std::mem::take(&mut quantum_due) || time_up);
        let exit = if synthetic || made {
            Ok(Exit::Interrupted)
        } else {
            let mut mem = space.lock().unwrap();
            if mem.exec_gen != image {
                return (i, vcpu, SliceOutcome::Ended);
            }
            // Some thread of this space killed its siblings since this one's
            // last look (memory → kernel lock is the lock order).
            if mem.kill_gen != kills {
                kills = mem.kill_gen;
                if is_dead(&kernel.shared.lock().unwrap(), i, serial) {
                    return (i, vcpu, SliceOutcome::Ended);
                }
            }
            if rseq_gen
                .replace(mem.rseq_gen)
                .is_some_and(|g| g != mem.rseq_gen)
            {
                rseq_due = true;
            }
            if rseq_due {
                // (What it has registered by now, when this isn't the
                // first look; memory → kernel lock is the lock order.)
                let registered = rseq.take().or_else(|| {
                    let sh = kernel.shared.lock().unwrap();
                    let p = &sh.procs[i]
                        .as_ref()
                        .filter(|p| p.info.serial == serial)?
                        .info;
                    Some((p.rseq?, p.cpu))
                });
                rseq_due = registered.is_some_and(|(rseq, cpu)| {
                    !Kernel::rseq_resume(rseq, cpu, vcpu.as_mut(), &mut mem)
                });
            }
            let t0 = stats::start();
            // (A process's threads at once on KVM only, where that has been
            // tried: on Hypervisor.framework they still take turns, each
            // holding the lock for its run, as they did.)
            let at_once = cfg!(target_os = "linux") || !mem.is_shared();
            let exit = match &kick {
                Some(kick) if at_once && !vcpu.needs_locked_run() => match vcpu.reconcile(&mut mem)
                {
                    Ok(()) => {
                        mem.enter_unlocked(&unlocked, Arc::clone(kick));
                        drop(mem);
                        let exit = vcpu.run_bare();
                        unlocked.left();
                        exit
                    }
                    Err(e) => Err(e),
                },
                // (Or it can't be called out: then it runs with the lock.)
                _ => vcpu.run(&mut mem),
            };
            stats::event(stats::Event::GuestRun, t0);
            exit
        };
        let exit = match exit {
            Ok(e) => e,
            Err(e) => return (i, vcpu, SliceOutcome::Err(e)),
        };
        let is_syscall = matches!(exit, Exit::Syscall);
        // A time-quantum interrupt (mid-compute preemption) ends the slice so
        // the scheduler regains control: a syscall-free hot loop turns into a
        // stream of `Exit::Interrupted`s, and without ending the slice here the
        // worker would run that one task forever — never yielding its home
        // siblings a turn, and never letting the scheduler observe pid-1 exit or
        // drain the pool at shutdown.
        // (One that another thread of its process asked for, to change a
        // mapping, isn't the end of its time: it goes on once that is done,
        // unless its time is up as well, or the scheduler wants it back.)
        let is_interrupt = matches!(exit, Exit::Interrupted)
            && !synthetic
            && (made
                || !(unlocked.was_called_out()
                    && kernel.homeward.load(Ordering::SeqCst) == homeward
                    && crate::vcpu::preempt_quantum().is_none_or(|q| {
                        crate::clock::now_monotonic().saturating_sub(slice_start) < q
                    })));
        // ---- service phase: hold the memory lock across the step (it is
        // outermost, and it serializes same-address-space siblings' service
        // phases). `smp_service_step` takes the kernel lock only briefly, for
        // the checkout/check-in bookkeeping; the syscall itself takes its own
        // per-handler locks (sh before vfs) while `sh` is *not* held, so other
        // workers service their syscalls concurrently (step B2). ----
        let step = {
            let mut mem = space.lock().unwrap();
            // A sibling's `execve` replaced the image between the run and
            // here: this thread is dead, and its exit (a page fault, a
            // syscall) belongs to the old program. Serviced against the new
            // one, a fault found nothing mapped and its SIGSEGV killed the
            // freshly exec'd process.
            if mem.exec_gen != image {
                return (i, vcpu, SliceOutcome::Ended);
            }
            // Likewise a sibling's `exit_group` while this ran without the
            // lock (a KVM run): the exit is a dead thread's, not to be
            // serviced in the space that exit tore down.
            if mem.kill_gen != kills && is_dead(&kernel.shared.lock().unwrap(), i, serial) {
                return (i, vcpu, SliceOutcome::Ended);
            }
            let step =
                kernel.smp_service_step(i, serial, exit, vcpu.as_mut(), &mut mem, step_start);
            // This task's own `execve` is its new image, and its own
            // `exit_group` ends it below.
            image = mem.exec_gen;
            kills = mem.kill_gen;
            step
        };
        match step {
            SliceStep::Continue => {
                progressed = true;
                if is_interrupt {
                    return (i, vcpu, SliceOutcome::Preempted);
                }
                // Only real syscalls count toward the preemption quantum (a COW/
                // stack-grow fault resume does not), mirroring how `service`
                // increments `slice_syscalls`.
                if is_syscall {
                    count += 1;
                    if slice_cap != 0 && count >= slice_cap {
                        return (i, vcpu, SliceOutcome::Preempted);
                    }
                } else {
                    // A fault the pager or the task's own handler took:
                    // nothing pending is delivered at one, and none counts
                    // above. With no timer to interrupt it
                    // (`NIXVM_QUANTUM_MS=0`) a vcpu that only ever faulted
                    // kept this CPU for good, and never saw the SIGKILL of
                    // the VM's time limits. After many of them the kernel
                    // makes the interrupt itself, as the serial scheduler
                    // does: the next step is one, and ends the slice.
                    resumes += 1;
                    quantum_due = slice_cap != 0 && resumes >= slice_cap.saturating_mul(16);
                }
            }
            SliceStep::Yielded => return (i, vcpu, SliceOutcome::Yielded),
            SliceStep::Blocked => return (i, vcpu, SliceOutcome::Blocked(progressed)),
            SliceStep::Ended => return (i, vcpu, SliceOutcome::Ended),
        }
    }
}

/// A lock whose poison can be looked at and cleared, whatever it guards
/// (see [`Kernel::clear_poison`]).
trait Poisonable {
    #[cfg(test)]
    fn is_poisoned(&self) -> bool;
    fn clear_poison(&self);
}

impl<T: ?Sized> Poisonable for Mutex<T> {
    #[cfg(test)]
    fn is_poisoned(&self) -> bool {
        Mutex::is_poisoned(self)
    }
    fn clear_poison(&self) {
        Mutex::clear_poison(self);
    }
}

/// Test hook: the lock the injected panic holds (see
/// `Kernel::panic_holding`).
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
#[repr(u8)]
enum PanicHolding {
    Shared,
    Vfs,
    Net,
    Pipes,
    Pollfds,
}

/// What a caught panic said (its `&str` or `String` payload).
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "(no message)".into())
}

/// Whether the task `serial` dispatched to slot `i` is dead: killed, or
/// exited — or gone from its slot altogether (reaped, and the slot maybe
/// taken by another task), which [`Process::settled`] keeps from happening
/// while it is out on a worker, but which a worker meets by dropping the task
/// rather than running whatever is in the slot now.
fn is_dead(sh: &Shared, i: usize, serial: u64) -> bool {
    sh.procs[i]
        .as_ref()
        .is_none_or(|p| p.info.serial != serial || matches!(p.info.run, RunState::Zombie(_)))
}

/// A guest task (process or thread): its vcpu and per-task state. Its address
/// space lives in [`Kernel::spaces`] at `info.mm`, shared with any sibling
/// threads created via `CLONE_VM`. `vcpu` is `None` while the task is in
/// flight on an SMP worker thread (its compute running off the main thread).
struct Process {
    vcpu: Option<Box<dyn Vcpu>>,
    info: ProcInfo,
}

impl Process {
    /// Whether no CPU holds this task any more, so its slot may be freed:
    /// it isn't being serviced on an SMP worker (`in_flight`), nor
    /// dispatched to one that hasn't given its vcpu back yet. A task killed
    /// from elsewhere (another thread's `exit_group`, a `SIGKILL` from
    /// another process) is a zombie at once, while its worker may still be
    /// running it: reaped then, its worker came back to an empty slot — or
    /// to a newly forked task in it (issue #31).
    fn settled(&self) -> bool {
        !self.info.in_flight && self.vcpu.is_some()
    }
}

/// How long a task that charged `pages` past `memory.high` sleeps, with the
/// worst cgroup up its chain `overage` over (`calculate_overage`'s fraction,
/// `<< 20`): Linux's `calculate_high_delay`, quadratic in the overage and
/// prorated to the batch, at most 2 s, and nothing at 10 ms or less.
fn memcg_high_delay(pages: u64, overage: u64) -> Option<u128> {
    const SEC: u128 = 1_000_000_000;
    let o = u128::from(overage);
    let penalty = (o.saturating_mul(o).saturating_mul(SEC) >> 34).saturating_mul(u128::from(pages))
        / u128::from(crate::vcpu::phys::MEMCG_CHARGE_BATCH);
    let penalty = penalty.min(2 * SEC);
    (penalty > SEC / 100).then_some(penalty)
}

/// An in-kernel pipe: a byte buffer with reference counts for the open ends.
#[derive(Debug, Default)]
struct Pipe {
    buf: VecDeque<u8>,
    readers: usize,
    writers: usize,
    /// `O_NONBLOCK` on the read/write open file descriptions (set by
    /// `pipe2(O_NONBLOCK)` or `fcntl(F_SETFL)`/`ioctl(FIONBIO)`). A read of an
    /// empty non-blocking pipe returns `EAGAIN` instead of parking the task —
    /// without this a program that sets its pipe non-blocking (libuv's wakeup
    /// pipe, a self-pipe) deadlocks the whole VM on the first empty read.
    read_nonblock: bool,
    write_nonblock: bool,
    /// How many bytes this pipe holds before a writer blocks (`F_SETPIPE_SZ`).
    capacity: usize,
    /// The named FIFO this pipe is, by device and inode; `None` for `pipe2`'s.
    fifo: Option<FifoNode>,
    /// How many times its read and write ends have been opened: a FIFO opener
    /// waiting for the other end goes once that count has moved, even if the
    /// other end has closed again since (Linux's `r_counter`/`w_counter`).
    read_opens: u64,
    write_opens: u64,
    /// Writes delivered into the buffer: part of the read end's
    /// edge-triggered epoll level, since Linux raises a fresh `EPOLLET` edge
    /// on every write, even to a pipe that is still readable.
    writes: u64,
    /// Bytes of [`Kernel::memory_quota`] this pipe holds: its capacity, as
    /// Linux accounts a pipe's buffer pages to its user whether or not they
    /// are filled. Given back when its last end closes. Pipes nixvm makes
    /// for itself (attached sessions, served pipes) hold none.
    charged: u64,
}

impl Pipe {
    /// Append `data` to the buffer, as a write into the pipe.
    fn push<I>(&mut self, data: I)
    where
        I: IntoIterator,
        VecDeque<u8>: Extend<I::Item>,
    {
        self.buf.extend(data);
        self.writes += 1;
    }

    fn new(capacity: usize, nonblock: bool, fifo: Option<FifoNode>) -> Self {
        Self {
            buf: VecDeque::new(),
            readers: 0,
            writers: 0,
            read_nonblock: nonblock,
            write_nonblock: nonblock,
            capacity,
            fifo,
            read_opens: 0,
            write_opens: 0,
            writes: 0,
            charged: 0,
        }
    }

    /// Once no end is open, drop what the buffer holds and give its charge
    /// back: nothing can read it any more (a FIFO's contents go with its last
    /// close, as on Linux).
    fn release_if_unused(&mut self, quota: &crate::limits::Quota) {
        if self.readers == 0 && self.writers == 0 {
            quota.release(std::mem::take(&mut self.charged));
            self.buf = VecDeque::new();
        }
    }
}

/// A named-FIFO `open` waiting for the other end ([`ProcInfo::fifo_wait`]).
/// The call is re-run when it may go on, and resumes from here: the path was
/// resolved once, as on Linux, so a FIFO renamed meanwhile is still the one.
#[derive(Debug, Clone, Copy)]
struct FifoWait {
    /// The pipe, in the kernel's table.
    pipe: usize,
    /// Whether this opens the write end.
    write: bool,
    /// The other end's open count when the wait began.
    seen: u64,
}

/// A new pipe's capacity, as on Linux.
pub(crate) const PIPE_DEFAULT_CAPACITY: usize = 65536;
/// The capacity of a new pipe when [`Kernel::memory_quota`] has no room for
/// a default one: a page, as Linux gives a user past `pipe-user-pages-soft`.
const PIPE_MIN_CAPACITY: usize = 4096;
/// The largest capacity `F_SETPIPE_SZ` grants (Linux's `pipe-max-size` default).
const PIPE_MAX_CAPACITY: usize = 1 << 20;
/// Writes up to this size are atomic: all of it goes in, or none (`PIPE_BUF`).
const PIPE_ATOMIC_WRITE: u64 = 4096;

/// The running task's mutable servicing state, owned by the servicer for the
/// duration of a slice instead of living in [`Kernel`]. Making it a passed-in
/// value (threaded as `&mut cx` through the syscall-servicing call graph) rather
/// than a `Kernel` field is what lets several tasks be serviced at once once the
/// kernel lock is split (a later phase); today the kernel stays single-servicer
/// under its big lock, so exactly one `ServiceCtx` is live at a time.
#[derive(Default)]
#[allow(clippy::struct_excessive_bools)] // independent one-shot flags, not a state enum
pub(super) struct ServiceCtx {
    /// The current task's per-process state (was `Kernel::cur`). Swapped/`take`n
    /// out of [`Kernel::procs`] for the slice and written back when it ends.
    cur: ProcInfo,
    /// Live procfs data prepared before locking the VFS. Another CPU can
    /// service a different reader between any two acquisitions of that lock.
    proc_view: Option<crate::fs::mount::SharedFs>,
    /// What [`Self::proc_view`] is to hold of what it doesn't by itself.
    proc_extras: Vec<crate::fs::ProcExtra>,
    /// The dispatcher prepares [`Self::proc_view`] when a lookup asks for it
    /// ([`namei::Detour`]); without this, `/proc` is what it was mounted as.
    on_demand: bool,
    /// The cgroup files' counts are as of this call.
    cgroup_fresh: bool,
    /// What the lookup under way can't go on without.
    detour: std::cell::Cell<Option<namei::Detour>>,
    /// Set by a handler when the syscall would block (re-trap it later). (Was
    /// `Kernel::block`.)
    block: bool,
    /// The `sendmsg` being serviced passes descriptors (`SCM_RIGHTS`), which
    /// the receiving end may refuse (`SO_PASSRIGHTS`).
    scm_rights: bool,
    /// Set by `sched_yield`: end this task's slice but leave it *runnable*.
    /// Distinct from `block` (which parks the task until a wake) — a yielding
    /// task wants to go around again, just not before its siblings do. Without
    /// this the cooperative scheduler never leaves a thread that spins on
    /// `sched_yield` waiting for a sibling to make progress, and the whole
    /// process livelocks (Bun's event loop does exactly that). (Was
    /// `Kernel::yield_now`.)
    yield_now: bool,
    /// Set by `execve`/`rt_sigreturn` when it replaced the process image (resume
    /// at the new PC without setting a syscall return). (Was `Kernel::exec_ok`.)
    exec_ok: bool,
    /// Whether a syscall that sets `block` may be *restarted* (re-executed after a
    /// signal handler runs, per `SA_RESTART`). Defaults to `true` — the common
    /// case (`read`/`write`/`wait`/`accept`/`recv`/`futex`/…). The syscalls Linux
    /// never restarts (`poll`/`select`/`epoll_wait`/`pause`) clear it, so an
    /// interrupting handler makes them fail with `EINTR` regardless of `SA_RESTART`.
    restartable: bool,
    /// Set by the syscall-interruption path when a blocking syscall is being
    /// restarted (an `SA_RESTART` handler interrupted it): [`Kernel::deliver_async_signal`]
    /// rewinds the guest PC to re-execute the `syscall` after the handler returns.
    restart_syscall: bool,
    /// `MSG_DONTWAIT` on the send being serviced: don't park if it doesn't fit.
    dontwait: bool,
    /// The call being serviced ends its process (`exit`, a seccomp kill) and
    /// waits for the snapshot of that first ([`Self::block`] with it): no
    /// signal's handler cuts this wait short — the process is as good as
    /// gone, and a handler run now would have the call return to it. Also
    /// set when the delivery of a signal the process dies of waits for one.
    snapshot_hold: bool,
    /// What the `AF_UNIX` path in the socket call being serviced refers to (see
    /// [`MountTable::socket_identity`]). Worked out first, since `vfs` sorts before `net`.
    unix_identity: Option<String>,
    /// That path names nothing (`ENOENT` rather than `ECONNREFUSED` when no
    /// socket is bound there).
    unix_path_missing: bool,
    /// The place ([`MountTable::identity`]) `bind` made the socket's name at.
    unix_file: Option<String>,
    /// For `sendmmsg`, [`Self::unix_identity`] and [`Self::unix_path_missing`]
    /// of each message's destination, in order.
    unix_mmsg: Vec<(Option<String>, bool)>,
    /// Syscalls serviced in the current slice (preemption quantum counter). (Was
    /// `Kernel::slice_syscalls`.)
    slice_syscalls: u32,
    /// The syscall being serviced came through the i386 entry (`int $0x80`):
    /// the calls only that table has (`set_thread_area`) are there.
    ia32: bool,
    /// The syscall being serviced is a 32-bit ARM task's (an AArch32 `svc`):
    /// the ARM EABI table ([`crate::abi::arch::arm`]).
    arm32: bool,
}

impl ServiceCtx {
    /// The call needs another task's address space, and another CPU holds
    /// it now (its memory lock, the outermost, can only be tried): re-run
    /// the call as soon as this CPU is free again, rather than wait for
    /// progress elsewhere. Nothing will report that lock coming free — the
    /// task holding it may itself be blocked, re-checking its own wait — so
    /// a plain block could wait forever on a lock held a moment.
    pub(super) fn retry_busy(&mut self) {
        self.block = true;
        self.yield_now = true;
    }
}

#[cfg(test)]
impl ServiceCtx {
    /// A minimal context for unit tests that exercise a single handler directly
    /// (a default task, restartable, no pending flags).
    pub(super) fn for_test() -> Self {
        Self {
            cur: ProcInfo::default(),
            proc_view: None,
            proc_extras: Vec::new(),
            on_demand: false,
            cgroup_fresh: false,
            detour: std::cell::Cell::new(None),
            block: false,
            scm_rights: false,
            yield_now: false,
            exec_ok: false,
            restartable: true,
            restart_syscall: false,
            dontwait: false,
            snapshot_hold: false,
            unix_identity: None,
            unix_path_missing: false,
            unix_file: None,
            unix_mmsg: Vec::new(),
            slice_syscalls: 0,
            ia32: false,
            arm32: false,
        }
    }
}

/// The kernel: immutable-during-servicing config plus the coarse lock over all
/// mutable state (`Shared`).
///
/// Only the config fields live directly on `Kernel` (written just by `new`/the
/// pre-boot `set_*` setters, never during servicing); everything mutated while
/// servicing a syscall lives in `Shared` behind `shared`. Servicing therefore
/// takes `&self` + `&mut Shared` (B1): still exactly one coarse lock held for
/// one syscall at a time (the "big kernel lock"), but with the `&mut Kernel`
/// requirement gone so later steps can peel individual subsystems onto their own
/// locks.
#[allow(clippy::struct_excessive_bools)] // independent one-shot flags, not a state enum
pub struct Kernel {
    /// Host memory held for the guest (see [`crate::limits::Limits`]).
    memory_quota: Arc<crate::limits::Quota>,
    /// What each task is numbered in nested PID namespaces (see [`pidns`]).
    pids: Arc<Mutex<pidns::PidNamespaces>>,
    /// The maps and owners of user namespaces (see [`userns`]).
    users: Arc<Mutex<userns::UserNamespaces>>,
    /// The cgroup hierarchy (see [`cgroup`] and [`crate::fs::cgroupfs`]).
    cgroups: crate::fs::cgroupfs::SharedTree,
    /// How many cgroups have a `cpu.max` quota, so CPU time is only charged
    /// to cgroups while one does.
    cpu_quotas: Arc<std::sync::atomic::AtomicUsize>,
    /// Whether a task may have been put in a real-time class (see
    /// [`Kernel::note_sched_change`]).
    rt_seen: std::sync::atomic::AtomicBool,
    /// The offsets of each time namespace that has any.
    time_offsets: Mutex<BTreeMap<u32, userns::TimeNs>>,
    /// The machine's monotonic clock (see [`time::GuestClock`]).
    mono: time::GuestClock,
    /// Growth on the host's disk (see [`crate::limits::Limits::disk_bytes`]).
    disk_quota: Arc<crate::limits::Quota>,
    /// The VM's `(cpu, wall)` time ceilings.
    time_limits: Mutex<(Option<std::time::Duration>, Option<std::time::Duration>)>,
    /// When the scheduler first ran, what the wall-clock ceiling counts from.
    started_at: Mutex<Option<std::time::Duration>>,
    /// Time already charged to the wall limit by previous host processes.
    prior_wall: std::time::Duration,
    /// CPU time used by every task so far, what the CPU ceiling measures.
    total_cpu_ns: AtomicU64,
    /// Whether a time ceiling has been reached and the guest killed.
    limit_hit: std::sync::atomic::AtomicBool,
    /// The embedder's syscall policy for this guest's architecture.
    policy: crate::policy::CompiledPolicy,
    /// The most recent syscalls it refused, and how many in all.
    denials: Mutex<VecDeque<crate::policy::Denial>>,
    denied: AtomicU64,
    /// Tasks that may exist at once (see [`crate::limits::Limits::tasks`]).
    max_tasks: AtomicUsize,
    /// Something has been mounted as `cgroup2`, so opens and writes are
    /// checked for cgroup files (never cleared: it only saves a lookup).
    cgroup_mounted: std::sync::atomic::AtomicBool,
    /// `/proc` for calls not yet known to look at it.
    unseen_proc: namei::UnseenProc,
    /// The files that are written, and the programs that run.
    text: text::TextFiles,
    /// Descriptors that may be open at once across the VM
    /// (see [`crate::limits::Limits::open_files`]).
    max_open_files: AtomicUsize,
    /// `/proc/sys/kernel/seccomp/actions_logged`, as `SECCOMP_LOG_*` bits.
    seccomp_logged: std::sync::atomic::AtomicU32,
    /// `/proc/sys/vm/mmap_min_addr` (Linux's `dac_mmap_min_addr`): what a
    /// task without `CAP_SYS_RAWIO` may not map below, and what a hint is
    /// raised to (see [`Kernel::may_map_at`]).
    mmap_min_addr: AtomicU64,
    arch: Arch,
    /// The aarch64 CPU the guest is told it runs on: its backend's
    /// ([`crate::vcpu::Backend::cpu_features`]), behind the hwcaps `execve`
    /// gives a program and `/proc/cpuinfo`'s features.
    cpu_features: crate::vcpu::CpuFeatures,
    /// Interactive mode (the browser terminal): guest reads of fd 0 draw from
    /// `Shared::stdin_buf` and *block* (re-trap) when it is empty rather than
    /// hitting the host `stdin`, so the embedder can pump input in between runs.
    interactive: bool,
    /// When set, the guest's stdio (fds 0/1/2) is the host process's own stdio,
    /// so terminal ioctls (`TCGETS`, `TIOCGWINSZ`, …) are forwarded to the real
    /// host tty — giving the guest an accurate virtual terminal (size, raw mode,
    /// echo). Cleared for paths that redirect stdio into a capture sink, where
    /// the host tty is unrelated to where the guest's output actually goes.
    host_tty: bool,
    trace: bool,
    /// Where notices go ([`Kernel::set_notice_sink`]); `None` drops them.
    notice_sink: Option<notice::NoticeSink>,
    /// Notices made before a sink was set (a bad syscall policy, read by
    /// [`Kernel::new`]): handed to the sink when one is.
    early_notices: Mutex<Vec<notice::Notice>>,
    /// Debug (`NIXVM_SCHEDTRACE`): log every scheduler slice (pid, syscalls run,
    /// how it ended) to see how threads interleave.
    schedtrace: bool,
    /// Preemption quantum: end a running task's slice after this many serviced
    /// syscalls even if it never blocks, so no task monopolizes the single CPU
    /// (a busy-waiting thread otherwise starves the workers it is waiting on).
    /// Tunable via `NIXVM_SLICE`; 0 disables preemption (old run-until-block).
    slice_cap: u32,
    /// Seed template for the initial process (pid 1): the pre-boot setters
    /// ([`Kernel::set_heap`]/[`Kernel::set_mmap_area`]/[`Kernel::set_cwd`])
    /// stash the first task's `ProcInfo` here, and [`Kernel::run`]/[`Kernel::boot`]
    /// `take` it to build pid 1. It is never touched during servicing — the
    /// running task's mutable state lives in a passed-in [`ServiceCtx`], not on
    /// the kernel, so several tasks can be serviced re-entrantly once the kernel
    /// lock is split (a later phase).
    seed: ProcInfo,
    /// The first process's heap window ([`Kernel::set_heap`]), put in its
    /// memory when it boots.
    seed_heap: crate::vcpu::mem::Heap,
    /// The VM's CPUs and memory, which its embedder may change while it runs
    /// ([`crate::resources`]): how many host worker threads run guest compute
    /// in parallel. One CPU, with no more possible, uses the single-threaded
    /// cooperative scheduler.
    resources: crate::resources::Resources,
    /// Every field mutated during syscall servicing, behind the coarse kernel
    /// lock. Servicing acquires this once per service step and holds it for the
    /// whole step — the behavior-preserving big kernel lock.
    shared: Mutex<Shared>,
    /// The filesystem (`mounts`), peeled out of [`Shared`] onto its own lock
    /// (step B2) so a slow fstool/disk read holds only this lock and other
    /// tasks' non-FS syscalls run concurrently on `shared` instead of stalling
    /// on the big lock. **Lock order is strict and inviolable: `shared` (sh) is
    /// ALWAYS acquired BEFORE `vfs`; a `vfs` guard is NEVER held while acquiring
    /// `shared`.** Two locks in a consistent order ⇒ no deadlock cycle. The
    /// per-space memory lock stays outermost (memory → sh → vfs → net → pipes).
    vfs: Mutex<MountTable>,
    /// The network subsystem (`net`), peeled out of the coarse [`Shared`] lock
    /// onto its own sibling lock (step B3) so socket I/O holds only this lock
    /// and other tasks' non-socket syscalls run concurrently on `shared`
    /// instead of stalling on the big lock. **The order is strict and
    /// inviolable — memory → sh → vfs → net → pipes. A `net` guard is NEVER held
    /// while acquiring `shared` or `vfs`.** Handlers that need net plus others
    /// acquire in order sh → vfs → net.
    net: Arc<Mutex<Net>>,
    /// What handles on the way in from outside share ([`Kernel::ingress`]).
    ingress: net::ingress::Owner,
    /// Ticks on every socket event ([`Net::note_event`]); shared with `net`
    /// and read without its lock. The serial scheduler unparks its waiters
    /// when it moves (see [`Shared::io_seen`]).
    io_events: Arc<std::sync::atomic::AtomicU64>,
    /// What nixvm itself serves the guest between slices (the built-in
    /// display), run by the schedulers (see [`Kernel::add_service`]).
    services: Mutex<Vec<Box<dyn Service>>>,
    /// The virtio-gpu behind `/dev/dri/renderD128`, once one is attached
    /// ([`Kernel::attach_gpu`]).
    #[cfg(feature = "gpu")]
    gpu: std::sync::OnceLock<crate::gpu::GpuDevice>,
    /// The nodes attached devices add to `/dev` and `/sys`
    /// ([`Kernel::add_dev_nodes`]).
    devnodes: Mutex<crate::fs::devnodes::DevNodes>,
    /// The KMS display and input devices, once attached
    /// ([`Kernel::attach_console_devices`]).
    console_devs: std::sync::OnceLock<devices::ConsoleDevices>,
    /// The sound card, once attached ([`Kernel::attach_sound`]).
    sound: std::sync::OnceLock<sound::Sound>,
    /// The host's NVIDIA driver, once given ([`Kernel::attach_nvidia`]).
    #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
    nvidia: std::sync::OnceLock<nvidia::NvState>,
    /// Whether any service is installed, readable without its lock.
    has_services: std::sync::atomic::AtomicBool,
    /// An SMP scheduler thread panicked: the run is over, and every other
    /// CPU's thread drops what it runs at its next step instead of waiting
    /// on state the panicking one left half-done ([`Kernel::schedule_smp`]).
    cpu_failed: std::sync::atomic::AtomicBool,
    /// Tells the SMP scheduler of a wake (see [`SchedPoke`]).
    sched_poke: SchedPoke,
    /// How many times the SMP scheduler has called the runs that are out
    /// back to it (for a snapshot, a CPU going offline, the end of the
    /// run). A CPU's thread that takes an interruption for another
    /// thread's change of a mapping, and would go on with its slice, ends
    /// it instead when this moved: the one kick may have been both.
    /// (Moved since the scheduler handed the slice out, which is when it
    /// reads this for the slice. Read by the CPU's thread as it began the
    /// slice, a call that came between the two went unseen: the thread of
    /// a CPU just taken offline, called out by another's `munmap` at that
    /// moment, ran on there.)
    homeward: AtomicU64,
    /// Test hook: an SMP service step panics (with the kernel lock held, as
    /// in issue #31, or another: [`Self::panic_holding`]) once this many more
    /// steps have begun; 0 never.
    #[cfg(test)]
    panic_after_steps: AtomicU64,
    /// Test hook: which lock [`Self::panic_after_steps`]'s panic holds.
    #[cfg(test)]
    panic_holding: std::sync::atomic::AtomicU8,
    /// The pipe subsystem (`pipes`), peeled out of the coarse [`Shared`] lock
    /// onto its own sibling lock (step B4) so a pipe read/write holds only this
    /// lock and other tasks' non-pipe syscalls run concurrently on `shared`
    /// instead of stalling on the big lock. **`pipes` is the innermost/LAST
    /// lock: the order is strict and inviolable — memory → sh → vfs → net →
    /// pipes. A `pipes` guard is NEVER held while acquiring `shared`, `vfs`, or
    /// `net`.** Handlers that need pipes plus others acquire in order
    /// sh → (vfs) → net → pipes.
    pipes: Mutex<Vec<Pipe>>,
    /// The poll/event subsystem (`eventfds`/`timerfds`/`epolls`), peeled out of
    /// the coarse [`Shared`] lock onto its own sibling lock (step B5) so the
    /// event-fd / epoll syscalls hold only this lock and other tasks' unrelated
    /// syscalls run concurrently on `shared` instead of stalling on the big
    /// lock. **`pollfds` is now the innermost/LAST lock: the order is strict and
    /// inviolable — memory → sh → vfs → net → pipes → pollfds. A `pollfds` guard
    /// is NEVER held while acquiring `shared`, `vfs`, `net`, or `pipes`.**
    /// Handlers that need pollfds plus others acquire in order
    /// sh → (vfs) → net → pipes → pollfds. The three tables are grouped behind
    /// one lock because the poll/select/epoll readiness scan touches them as a
    /// unit (see [`PollFds`]).
    pollfds: Mutex<PollFds>,
    /// Pseudo-terminals (/dev/ptmx + /dev/pts/N). Innermost data lock like
    /// `pipes`; opened/read/written/polled independently of `sh`.
    ptys: Mutex<pty::Ptys>,
    /// Subcommands of *known* syscalls that no handler recognized — an
    /// `ioctl` request, `fcntl`/`prctl` command, socket option, … — keyed by
    /// `(syscall name, subcommand)` with a hit count. The sibling of
    /// [`Shared::unsupported`] one level down: a syscall can be decoded and
    /// handled yet still be asked for something nobody implemented, and this is
    /// what makes such gaps visible after a run ([`Kernel::unsupported_subcommands`]).
    /// A leaf lock: nothing else is ever acquired while it is held, so any
    /// handler may record into it whatever locks it already holds.
    unsupported_sub: Mutex<BTreeMap<(&'static str, u64), u64>>,
    /// The page cache behind `MAP_SHARED` file mappings (see [`pagecache`]).
    /// A leaf lock taken after `vfs`; nothing is acquired while it is held.
    page_cache: Mutex<pagecache::PageCache>,
    /// The contents of shared-memory files: memfds and `/dev/shm` (see
    /// [`pagecache::ShmStore`]). Its locks are leaves too.
    shm: Arc<pagecache::ShmStore>,
    /// Open-but-unlinked files (see [`orphan`]). A leaf lock taken after
    /// `vfs`; the counter mints the hidden names.
    orphans: Mutex<Vec<orphan::Orphan>>,
    orphan_seq: AtomicU64,
    /// Darwin's shared regions: the dyld shared cache as the first Darwin
    /// process mapped it, for the others to map too (see `darwin`) — one
    /// with its authenticated pointers unsigned (arm64 tasks), one signed
    /// (arm64e). A leaf lock.
    #[cfg(feature = "darwin")]
    darwin_region: Mutex<[Option<Arc<darwin::SharedRegion>>; 2]>,
    /// The release Darwin tasks are told: the guest root's macOS version,
    /// read once (see `darwin`).
    #[cfg(feature = "darwin")]
    darwin_version: std::sync::OnceLock<darwin::Versions>,
    /// The time-stamp counter's rate, as x86-64 Darwin tasks' commpages
    /// publish it (`None`: the CPU's counter isn't a clock), once known.
    #[cfg(feature = "darwin")]
    darwin_nanotime: std::sync::OnceLock<Option<crate::darwin::commpage_x86::Nanotime>>,
    /// The VM's bootstrap port and named services.
    #[cfg(feature = "darwin")]
    darwin_bootstrap: std::sync::OnceLock<darwin::bootstrap::Bootstrap>,
    /// Who watches which filesystem nodes for changes (inotify,
    /// `EVFILT_VNODE`), and what they were told. Its lock is a leaf.
    fsnotify: Arc<fsnotify::FsNotify>,
    /// The named FIFOs in use.
    fifos: Arc<FifoNodes>,
    /// Record/OFD/`flock` locks and memfd seals (see [`fcntl`]). A leaf lock.
    locks: Arc<Mutex<fcntl::FileLocks>>,
    /// Snapshot requests, and whether a scheduler runs the machine (see
    /// [`snapshot`]).
    snap: Arc<snapshot::SnapCtl>,
    attached: attached::Sessions,
    /// PID 1's launch environment for subsequent management execs.
    exec_env: Vec<String>,
    /// The guest's stdin when it's the host's (not the interactive
    /// terminal), read off this thread (see [`hostio`]).
    stdin: hostio::HostStdin,
    /// The guest's stdout and stderr, written to the host off the
    /// scheduler's thread.
    host_out: hostio::HostOut,
    /// The backend the guest runs on and the CPU it can see there, as a
    /// snapshot records them ([`Kernel::set_guest_cpu`]).
    backend_name: &'static str,
    guest_cpu: crate::vcpu::CpuFeatures,
}

/// All kernel state mutated while a syscall is serviced, behind [`Kernel`]'s
/// coarse lock. Servicing takes `&self` (the config) plus `&mut Shared` (this),
/// so a field here is reached as `sh.<field>` instead of `self.<field>`.
#[allow(clippy::struct_excessive_bools)] // independent one-shot flags, not a state enum
pub(super) struct Shared {
    /// Buffered terminal input for interactive mode (see [`Kernel::feed_stdin`]).
    stdin_buf: VecDeque<u8>,
    /// Whether interactive stdin has been closed (EOF / Ctrl-D).
    stdin_closed: bool,
    /// The last interactive-stdin read found the buffer empty and parked: the
    /// guest is waiting for the user (see [`Kernel::awaiting_input`]).
    stdin_waiting: bool,
    /// The tracked `RLIMIT_NOFILE` `(soft, hard)`. Programs (node/V8) binary-
    /// search `setrlimit` to raise it to the maximum, then loop over `[0,
    /// soft)` marking fds cloexec — so the hard cap must be *bounded* or that
    /// loop runs to `1<<20`. A `setrlimit` that always "succeeds" made node
    /// conclude it could raise the limit to a million fds and spin there.
    /// Monotonic counter for `memfd_create` backing-file names.
    memfd_seq: u64,
    unsupported: BTreeMap<u64, u64>,
    /// All tasks; the running one is `take`n out during its slice, so its
    /// slot is temporarily `None` (making `fork`/`wait4` on the table clean).
    procs: Vec<Option<Process>>,
    /// Slots of [`Self::procs`] whose task is gone for good. (A `None` slot alone
    /// doesn't say that: a task's slot is also empty while it runs.)
    free_proc_slots: Vec<usize>,
    /// The same table as [`Kernel::pids`], for tasks leaving it.
    pids: Arc<Mutex<pidns::PidNamespaces>>,
    /// The same table as [`Kernel::users`], for namespaces being created.
    users: Arc<Mutex<userns::UserNamespaces>>,
    /// The cgroup hierarchy (see [`cgroup`] and [`crate::fs::cgroupfs`]).
    cgroups: crate::fs::cgroupfs::SharedTree,
    /// Slots of [`Self::spaces`] and [`Self::mmap_areas`] no task refers to.
    free_mm_slots: Vec<usize>,
    /// Slots of [`Self::file_tables`] no task refers to.
    free_file_slots: Vec<usize>,
    /// Slots of [`Self::cwd_tables`] no task refers to.
    free_cwd_slots: Vec<usize>,
    /// Address-space table indexed by `ProcInfo::mm`, each behind its own lock
    /// so a task's guest memory can be handed to an SMP worker thread while the
    /// main thread keeps servicing other tasks' syscalls. Threads that share
    /// memory (`CLONE_VM`) share one `Arc`; the per-space `Mutex` serializes
    /// access between a worker running compute and the main thread servicing a
    /// syscall against the same address space.
    spaces: Vec<Arc<Mutex<GuestMemory>>>,
    /// File-descriptor tables indexed by [`ProcInfo::files`]. A `CLONE_FILES`
    /// thread group shares one entry; a forked child gets its own. The slot is
    /// `None` while its owning task is mid-slice (the table is checked out into
    /// [`ProcInfo::fds`]); see [`Shared::check_out_files`].
    file_tables: Vec<Option<FdTable>>,
    /// Working directories indexed by [`ProcInfo::fs`]. A `CLONE_FS` group (every
    /// pthread) shares one entry so a `chdir` is seen groupwide; a forked child
    /// gets its own. Checked out into [`ProcInfo::cwd`] while the owning task runs
    /// (slot `None` meanwhile), alongside the fd table — see
    /// [`Shared::check_out_files`].
    cwd_tables: Vec<Option<FsCtx>>,
    /// Anonymous-`mmap` arenas indexed by [`ProcInfo::mm`] — one per address
    /// space, so every `CLONE_VM` thread allocates from the same arena and two
    /// threads can never be handed overlapping ranges.
    mmap_areas: Vec<Arena>,
    next_pid: i32,
    /// Whether task ids have wrapped around, so a new one may be in use.
    pids_wrapped: bool,
    /// Fair-scheduling floors: the monotonic minimum weighted virtual runtime of
    /// each CPU's run queue (CFS's `min_vruntime`; the serial scheduler has
    /// CPU 0's). Advanced to the vruntime of each task
    /// as it is picked; a task about to run is clamped *up* to this floor first,
    /// so a task that was blocked for a long time (its vruntime frozen while
    /// parked) rejoins at the current front of the queue instead of monopolizing
    /// the CPU until its stale vruntime catches up. See [`ProcInfo::vruntime`].
    ///
    /// One per CPU, as the tasks of a CPU are a queue of their own (see
    /// [`ProcInfo::home_cpu`]): with one floor for all of them, a task alone
    /// on its CPU moved it a second every second, which the tasks sharing
    /// another CPU never caught up with. Each of those was then at the
    /// floor, the same as the others, whatever it had run, and of equals
    /// the lowest-numbered runs: the highest-numbered of three never did.
    min_vruntime: Vec<u128>,
    /// When the serial scheduler last had every parked task re-check its
    /// wait (see [`Shared::pick_serial_runnable`]).
    rechecked_at: u128,
    /// How many times [`Shared::unpark_all`] has been called, or a futex
    /// wake has woken a waiter: a wake the SMP scheduler, which goes by
    /// progress epochs rather than `parked`, counts as progress. A syscall that wakes others may itself go on blocking (a
    /// seccomp target installing its supervisor's `ADDFD`s, then waiting for
    /// the answer), and that wake is the only sign its waiter may go on.
    wakes: u64,
    /// [`Kernel::io_events`] when the serial scheduler last unparked its
    /// waiters for it. A socket event wakes the tasks parked on one right
    /// away, as Linux's wakeups do, instead of at the next periodic re-check:
    /// Xvfb, parked in `epoll_wait` while the shell started its next client,
    /// saw one client's hangup and the next one's connection in one batch,
    /// began the reset for its last client leaving, and dropped the new one.
    io_seen: u64,
    /// The last places handed out at the back and the front of the real-time
    /// queues (see [`ProcInfo::rt_seq`]).
    rt_tail: i64,
    rt_head: i64,
    /// Per CPU, the fair server's window: when it began and how much of it
    /// real-time tasks have run (see [`Shared::fair_server_active`]).
    rt_windows: Vec<(u128, u128)>,
    /// `NIXVM_WATCHCODE` debug watch: address whose 8 bytes are checked after
    /// every syscall, and the last value seen there.
    watch_addr: Option<u64>,
    watch_last: u64,
    /// What `sethostname`/`setdomainname` set and `uname` reports, by namespace.
    uts_namespaces: BTreeMap<u32, ns::UtsNs>,
    /// The id the last new namespace got.
    next_ns_id: u32,
    /// `mseal`ed ranges: `(mm, start, end)`.
    sealed: Vec<(usize, u64, u64)>,
    /// `membarrier` registrations per address space (`MEMBARRIER_CMD_REGISTER_*`
    /// bits).
    membarrier: BTreeMap<usize, u64>,
    /// The System V IPC namespace (message queues, semaphores, shared memory).
    ipc: ipc::Ipc,
}

// The SMP scheduler ([`Kernel::schedule_smp`]) shares `&Kernel` across its worker
// threads and services each guest's syscall in place under the coarse kernel lock
// (`Kernel::shared`, the "big kernel lock") instead of shipping every exit to a
// central servicer thread. That requires `Kernel: Send + Sync` — `Sync` because
// the workers borrow `&Kernel` concurrently. `Mutex<Shared>` is `Sync` when
// `Shared: Send`, and the config fields are `Sync`, so both hold; assert them
// here so a future non-`Send`/`Sync` field breaks the build at its source rather
// than deep inside `schedule_smp`'s `thread::scope`.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    assert_send::<Kernel>();
    assert_sync::<Kernel>();
};

impl std::fmt::Debug for Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("Kernel");
        d.field("arch", &self.arch);
        // Non-deadlocking: a `try_lock` failure just omits the shared counts.
        if let Ok(sh) = self.shared.try_lock() {
            d.field("procs", &sh.procs.len());
            d.field("unsupported", &sh.unsupported);
        }
        // Non-deadlocking (and order-safe): `try_lock` never blocks, so probing
        // `vfs` here can't violate the sh→vfs order even though sh may be held.
        if let Ok(vfs) = self.vfs.try_lock() {
            d.field("mounts", &*vfs);
        }
        d.finish_non_exhaustive()
    }
}

impl Shared {
    /// Forget task `pid`, freeing its slot.
    fn remove_task(&mut self, pid: i32, cx: &ServiceCtx) {
        let found = self
            .procs
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|p| p.info.pid == pid));
        if let Some(i) = found {
            self.free_task_slot(i, cx);
        }
    }

    /// Empty the task slot `i`, and free whichever per-task tables it was the
    /// last to use. These slots would otherwise add up forever over a long-lived
    /// process tree, however few tasks exist at a time.
    fn free_task_slot(&mut self, i: usize, cx: &ServiceCtx) {
        let Some(gone) = self.procs[i].take() else {
            return;
        };
        self.free_proc_slots.push(i);
        self.pids
            .lock()
            .unwrap()
            .remove_task(gone.info.pid, gone.info.ns.pid);
        self.cgroups
            .lock()
            .unwrap()
            .release(gone.info.pid, gone.info.cpu_ns as u64);
        // The caller is running, so it isn't in `procs` on the serial path.
        let in_use = |sh: &Self, id: fn(&ProcInfo) -> usize, slot: usize| {
            id(&cx.cur) == slot || sh.procs.iter().flatten().any(|p| id(&p.info) == slot)
        };
        let mm = gone.info.mm;
        if !in_use(self, |p| p.mm, mm) && mm < self.spaces.len() {
            self.sealed.retain(|s| s.0 != mm);
            self.free_mm_slots.push(mm);
        }
        let files = gone.info.files;
        if !in_use(self, |p| p.files, files) && files < self.file_tables.len() {
            self.file_tables[files] = None;
            self.free_file_slots.push(files);
        }
        let fs = gone.info.fs;
        if !in_use(self, |p| p.fs, fs) && fs < self.cwd_tables.len() {
            self.cwd_tables[fs] = None;
            self.free_cwd_slots.push(fs);
        }
    }

    /// The address-space slot the next new space will take.
    fn next_mm_slot(&self) -> usize {
        self.free_mm_slots
            .last()
            .copied()
            .unwrap_or(self.spaces.len())
    }

    /// Remove the zombies nobody will ever `wait` for, as Linux does when they
    /// exit: threads, and children of a parent that ignores `SIGCHLD` or set
    /// `SA_NOCLDWAIT`. Without this they would pile up and count as live tasks.
    fn reap_unwaited_zombies(&mut self, cx: &ServiceCtx) {
        const SIGCHLD: usize = 17;
        const SIG_IGN: u64 = 1;
        const SA_NOCLDWAIT: u64 = 2;
        let discards_children =
            |act: SigAction| act.handler == SIG_IGN || act.flags & SA_NOCLDWAIT != 0;
        let handlers_of = |pid: i32, procs: &[Option<Process>]| {
            if pid == cx.cur.pid {
                return Some(cx.cur.handlers.get(SIGCHLD));
            }
            let parent = procs.iter().flatten().find(|p| p.info.pid == pid)?;
            Some(parent.info.handlers.get(SIGCHLD))
        };
        let gone: Vec<usize> = self
            .procs
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| {
                let p = slot.as_ref()?;
                // (Not one still finishing on another CPU: freeing its slot
                // would let its check-in clobber whatever took it.)
                // (Not one dispatched to an SMP worker either, whose slot
                // has no vcpu until it comes back.)
                if !matches!(p.info.run, RunState::Zombie(_))
                    || !p.settled()
                    || p.info.exit_awaits_tracer()
                {
                    return None;
                }
                let unwaited = p.info.is_thread
                    || (usize::from(p.info.exit_signal) == SIGCHLD
                        && handlers_of(p.info.ppid, &self.procs).is_some_and(discards_children));
                unwaited.then_some(i)
            })
            .collect();
        for i in gone {
            self.free_task_slot(i, cx);
        }
    }

    /// Linux's largest `pid_max`: task ids stay under it.
    const PID_MAX: i32 = 1 << 22;

    /// The next free task id. Ids count up to Linux's largest `pid_max`, then
    /// start over, skipping any still in use.
    fn alloc_pid(&mut self) -> i32 {
        loop {
            let pid = self.next_pid;
            self.next_pid = if pid + 1 >= Self::PID_MAX {
                self.pids_wrapped = true;
                2
            } else {
                pid + 1
            };
            if !self.pids_wrapped
                || !self.procs.iter().flatten().any(|p| {
                    p.info.pid == pid
                        || p.info.tgid == pid
                        || p.info.pgid == pid
                        || p.info.sid == pid
                })
            {
                return pid;
            }
        }
    }

    /// pid 1's exit code, if it has become a zombie.
    fn pid1_code(&self) -> Option<i32> {
        self.procs.iter().flatten().find_map(|p| match p.info.run {
            RunState::Zombie(c) if p.info.pid == 1 => Some(c.shell_code()),
            _ => None,
        })
    }

    /// Whether any task could be scheduled right now.
    fn has_runnable(&self) -> bool {
        self.procs
            .iter()
            .flatten()
            .any(|p| p.info.run == RunState::Running && !p.info.parked && !p.info.held())
    }

    fn any_running(&self) -> bool {
        self.procs
            .iter()
            .flatten()
            .any(|p| p.info.run == RunState::Running)
    }

    /// How long [`Kernel::wait_for_timer`] sleeps: toward the earliest
    /// timed-wait deadline of a live task, at most `cap_ns` (0 if it has
    /// passed); `None` when no task holds one.
    fn timer_sleep_ns(&self, cap_ns: u128) -> Option<u64> {
        let now = poll::now_ns();
        let dl = self
            .procs
            .iter()
            .flatten()
            .filter(|p| p.info.run == RunState::Running)
            .flat_map(|p| p.info.deadlines())
            .flatten()
            .min()?;
        // Wake at least this often: a VM-wide time limit must also catch a
        // guest that does nothing but sleep.
        Some(dl.saturating_sub(now).min(cap_ns) as u64)
    }

    /// True if every live, non-zombie task is parked (blocked). Used to break
    /// out of the unpark/re-sweep loop when a re-check produced no progress.
    fn everything_parked(&self) -> bool {
        let mut any_live = false;
        for p in self.procs.iter().flatten() {
            if p.info.run == RunState::Running {
                any_live = true;
                if !p.info.parked && !p.info.held() {
                    return false;
                }
            }
        }
        any_live
    }

    /// Wake parked tasks so they re-check their block condition on the next
    /// sweep. Called when the scheduler would otherwise stall — it catches
    /// wakeups that don't flow through an explicit unpark (a futex value that
    /// changed under a "lost" wake, host-socket data arriving, a child that
    /// became a zombie). Returns whether anything was parked (i.e. worth a
    /// re-sweep).
    fn unpark_all(&mut self) -> bool {
        self.wakes = self.wakes.wrapping_add(1);
        let mut any = false;
        for p in self.procs.iter_mut().flatten() {
            if p.info.parked {
                p.info.parked = false;
                any = true;
            }
        }
        any
    }

    /// The earliest absolute wake deadline (ns since the epoch) held by any live
    /// task, or `None` if no task holds a timed wait — the SMP twin of
    /// [`Shared::timer_sleep_ns`]'s deadline scan.
    fn earliest_deadline(&self) -> Option<u128> {
        self.procs
            .iter()
            .flatten()
            .filter(|p| p.info.run == RunState::Running)
            .flat_map(|p| p.info.deadlines())
            .flatten()
            .min()
    }

    /// The floor of `cpu`'s run queue (see [`Shared::min_vruntime`]).
    fn floor(&self, cpu: usize) -> u128 {
        self.min_vruntime.get(cpu).copied().unwrap_or(0)
    }

    /// Put every task that isn't running on the run queue of its home CPU
    /// of `ncpus` ([`ProcInfo::home_cpu`]): one whose home is no longer the
    /// CPU it was on — CPUs were taken away or given back, its
    /// `sched_setaffinity` mask changed, or it is new and has its parent's —
    /// leaves that queue and joins the other, there and then, with as much
    /// virtual runtime over the new queue's floor as it had over the old
    /// one's (the queues don't run at one pace: a number from a faster one
    /// would keep it waiting until this one got there). From then on its
    /// number is this queue's and stands still while it waits, so the floor
    /// comes up to it and it runs. Called before every pick. (Worked out
    /// again at each pick against the floor of the moment, the place of a
    /// task that had moved went up with the floor: it stayed as far behind
    /// the tasks already there as it had come, a slice, which they never ran
    /// ahead by, and it never ran again. The threads of a CPU taken offline
    /// stopped for good.)
    ///
    /// A task that is running ends its slice where it is first (the
    /// scheduler calls it back from a CPU that went offline) and is moved
    /// once it is back.
    fn move_to_home_queues(&mut self, ncpus: usize) {
        for i in 0..self.procs.len() {
            // (Not a running task, nor the stand-in of one in a system
            // call, which has `vcpu: None`.)
            let Some(p) = self.procs[i].as_ref().filter(|p| p.vcpu.is_some()) else {
                continue;
            };
            let (from, to) = (usize::from(p.info.cpu), p.info.home_cpu(i, ncpus));
            if from == to {
                continue;
            }
            let lead = p.info.vruntime.saturating_sub(self.floor(from));
            let vruntime = self.floor(to).saturating_add(lead);
            let p = &mut self.procs[i].as_mut().unwrap().info;
            p.vruntime = vruntime;
            p.cpu = to as u16;
        }
    }

    /// Admit task `i` to `cpu`, whose queue it is on: clamp its virtual
    /// runtime up to the floor of that CPU's run queue
    /// ([`Shared::min_vruntime`]) and advance the floor to it. The clamp is
    /// what stops a task that sat blocked for a long time — its vruntime frozen
    /// while parked — from monopolizing the CPU on wake until its stale vruntime
    /// catches up; instead it rejoins at the front of the queue. Returns `i` for
    /// chaining. See [`ProcInfo::vruntime`].
    fn admit_fair(&mut self, i: usize, cpu: usize) -> usize {
        let floor = self.floor(cpu);
        let p = &mut self.procs[i].as_mut().unwrap().info;
        let eff = p.vruntime.max(floor);
        p.vruntime = eff;
        if self.min_vruntime.len() <= cpu {
            self.min_vruntime.resize(cpu + 1, 0);
        }
        self.min_vruntime[cpu] = eff;
        i
    }

    /// Pick the fairest runnable task for the serial scheduler / interactive
    /// pump: the `Running`, un-parked task holding its vcpu with the *least*
    /// virtual runtime (nice-weighted CPU consumed). Running one such task per
    /// call — the callers loop — gives least-vruntime-first, proportional-share
    /// scheduling instead of the old fixed pid-table order.
    fn pick_serial_runnable(&mut self) -> Option<usize> {
        // A parked task whose timed wait (or timer) has expired is runnable
        // again: it re-traps its syscall and sees the timeout. Without this a
        // compute-bound sibling keeps every sleeper parked (only a full stall
        // re-checks them) — Go's sysmon never woke from its `usleep`, so
        // goroutines were never preempted.
        let now = poll::now_ns();
        for p in self.procs.iter_mut().flatten() {
            if p.info.parked
                && (p.info.wake_deadline.is_some_and(|d| d <= now)
                    || p.info.timer_deadline().is_some_and(|d| d <= now))
            {
                p.info.parked = false;
            }
        }
        // And once a quantum, every parked task re-checks its wait, as the
        // SMP scheduler has blocked tasks do after others' slices: a pipe
        // write or the like doesn't unpark its waiters, so without this a
        // sibling that never blocks (a spinner, preempted again and again)
        // would keep them asleep until it stopped.
        if now.saturating_sub(self.rechecked_at) >= RECHECK_NS {
            self.rechecked_at = now;
            self.unpark_all();
        }
        self.requeue_rt();
        self.move_to_home_queues(1);
        let best = (0..self.procs.len())
            .filter(|&i| {
                matches!(self.procs.get(i),
                    Some(Some(p)) if p.info.run == RunState::Running && !p.info.parked && !p.info.held() && p.vcpu.is_some())
            })
            .min_by_key(|&i| self.sched_key(&self.procs[i].as_ref().unwrap().info, 0));
        best.map(|i| self.admit(i, 0))
    }

    /// Give each task that asked for one its new place in the real-time
    /// queues (see [`ProcInfo::rt_requeue`]).
    fn requeue_rt(&mut self) {
        let (tail, head) = (&mut self.rt_tail, &mut self.rt_head);
        for p in self.procs.iter_mut().flatten() {
            match std::mem::take(&mut p.info.rt_requeue) {
                RT_TAIL => {
                    *tail += 1;
                    p.info.rt_seq = *tail;
                }
                RT_HEAD => {
                    *head -= 1;
                    p.info.rt_seq = *head;
                }
                _ => {}
            }
        }
    }

    /// Where task `p` (to run on `cpu`) stands in the run queue; the least
    /// runs next. Real-time tasks come first, by priority and then their
    /// place in its queue, as Linux's real-time class runs ahead of the fair
    /// one; then fair tasks, by virtual runtime, at least the floor of that
    /// CPU's queue, which they are on
    /// ([`Shared::move_to_home_queues`]). While
    /// the fair server has `cpu`, its real-time tasks go after the fair ones.
    fn sched_key(&self, p: &ProcInfo, cpu: usize) -> (u8, u32, i128) {
        match rt_priority(p) {
            Some(prio) => {
                let class = if self.fair_server_active(cpu) { 2 } else { 0 };
                (class, 100 - prio, i128::from(p.rt_seq))
            }
            None => (1, 0, p.vruntime.max(self.floor(cpu)) as i128),
        }
    }

    /// Admit task `i`, picked to run on `cpu`: a fair one as
    /// [`Shared::admit_fair`] does; a real-time one has no virtual runtime
    /// to speak of.
    fn admit(&mut self, i: usize, cpu: usize) -> usize {
        if rt_priority(&self.procs[i].as_ref().unwrap().info).is_some() {
            i
        } else {
            self.admit_fair(i, cpu)
        }
    }

    /// Count `ns` a real-time task just ran on `cpu` toward the fair server's
    /// window there, starting a new window once the last one is over.
    fn charge_rt_window(&mut self, cpu: usize, ns: u128) {
        let now = poll::now_ns();
        if self.rt_windows.len() <= cpu {
            self.rt_windows.resize(cpu + 1, (0, 0));
        }
        let w = &mut self.rt_windows[cpu];
        if now.saturating_sub(w.0) >= FAIR_SERVER_PERIOD_NS {
            *w = (now, 0);
        }
        w.1 = w.1.saturating_add(ns);
    }

    /// Whether the fair server has `cpu` now: in the last part of the
    /// window, its runtime, after real-time tasks had the CPU for most of the
    /// rest — Linux's deferred server, which steps in once the fair tasks
    /// have waited all but its runtime of its period. "Most" is half: only
    /// the guest's own time is charged, not the host's between slices, so a
    /// hog that never yields shows well under all of the window (and under
    /// three quarters of it once exits are cheap and slices many).
    fn fair_server_active(&self, cpu: usize) -> bool {
        self.rt_windows.get(cpu).is_some_and(|&(start, used)| {
            let into = poll::now_ns().saturating_sub(start);
            (FAIR_SERVER_PERIOD_NS - FAIR_SERVER_RUNTIME_NS..FAIR_SERVER_PERIOD_NS).contains(&into)
                && used >= into / 2
        })
    }

    /// Whether `cur`, running on its CPU, should give it up now: a task
    /// there that's ready to run would be picked ahead of it (a higher
    /// real-time priority than its own, or any real-time one when it's
    /// fair), as Linux preempts on wake-up. `ncpus` places each task.
    fn preempts(&self, cur: &ProcInfo, ncpus: usize) -> bool {
        let cpu = usize::from(cur.cpu);
        let mine = self.sched_key(cur, cpu);
        self.procs.iter().enumerate().any(|(i, p)| {
            p.as_ref().is_some_and(|p| {
                p.info.run == RunState::Running
                    && !p.info.parked
                    && !p.info.held()
                    && p.vcpu.is_some()
                    && p.info.home_cpu(i, ncpus) == cpu
                    && {
                        let theirs = self.sched_key(&p.info, cpu);
                        (theirs.0, theirs.1) < (mine.0, mine.1)
                    }
            })
        })
    }

    /// Pick a runnable task for an SMP worker: `Running`, holding its vcpu (not
    /// already in flight), and not parked at the current progress epoch — and,
    /// among those, the one with the least virtual runtime. Choosing by vruntime
    /// (rather than the first free pid index) is what makes N CPU-bound processes
    /// on M<N workers share the cores fairly instead of the low-index ones
    /// starving the rest, and makes `nice` proportional here too.
    fn pick_smp_runnable(
        &mut self,
        blocked_at: &BTreeMap<usize, u64>,
        epoch: u64,
        ncpus: usize,
        idle: &dyn Fn(usize, &ProcInfo) -> bool,
    ) -> Option<usize> {
        self.requeue_rt();
        self.move_to_home_queues(ncpus);
        let home = |sh: &Self, i: usize| sh.procs[i].as_ref().unwrap().info.home_cpu(i, ncpus);
        let best = (0..self.procs.len())
            .filter(|&i| {
                let Some(Some(p)) = self.procs.get(i) else {
                    return false;
                };
                p.info.run == RunState::Running
                    && !p.info.held()
                    && p.vcpu.is_some()
                    && blocked_at.get(&i).copied() != Some(epoch)
                    && idle(i, &p.info)
            })
            .min_by_key(|&i| {
                let p = &self.procs[i].as_ref().unwrap().info;
                self.sched_key(p, home(self, i))
            });
        best.map(|i| self.admit(i, home(self, i)))
    }

    /// Check the running task's shared fd table out of [`Shared::file_tables`]
    /// into `cur.fds` — and its working directory out of [`Shared::cwd_tables`]
    /// into `cur.cwd` — for the duration of its slice. Called right after `cur`
    /// is swapped in. Its sibling threads (same `files`/`fs` id) are parked, so
    /// the slots are free; servicing is single-threaded, so no two tasks are ever
    /// checked out at once.
    fn check_out_files(&mut self, cx: &mut ServiceCtx) {
        let f = cx.cur.files;
        cx.cur.fds = self.file_tables[f]
            .take()
            .expect("fd table already checked out");
        let s = cx.cur.fs;
        let fs = self.cwd_tables[s].take().expect("cwd already checked out");
        cx.cur.cwd = fs.cwd;
        cx.cur.umask = fs.umask;
        cx.cur.root = fs.root;
    }

    /// Check the running task's fd table back into [`Shared::file_tables`] and its
    /// cwd back into [`Shared::cwd_tables`] so its siblings see any changes it
    /// made (a `chdir` in a `CLONE_FS` group, an fd opened by a `CLONE_FILES`
    /// thread). Called right before `cur` is swapped out. If the task exited as
    /// the last user of its fd table, `cur.fds` was drained and we store the
    /// emptied table back (its slot is now idle).
    fn check_in_files(&mut self, cx: &mut ServiceCtx) {
        let f = cx.cur.files;
        self.file_tables[f] = Some(std::mem::take(&mut cx.cur.fds));
        let s = cx.cur.fs;
        self.cwd_tables[s] = Some(FsCtx {
            cwd: std::mem::take(&mut cx.cur.cwd),
            umask: cx.cur.umask,
            root: cx.cur.root.clone(),
        });
    }

    /// The running task's `mmap` arena — the one shared by every task in its
    /// address space, so `CLONE_VM` siblings allocate from a single pool.
    fn arena(&mut self, cx: &mut ServiceCtx) -> &mut Arena {
        let mm = cx.cur.mm;
        &mut self.mmap_areas[mm]
    }
}

impl Drop for Kernel {
    /// A machine that didn't run to its end leaves no hidden file either
    /// (see `orphan.rs`), unless a snapshot carries it on.
    fn drop(&mut self) {
        if !self.snap.carried_on() {
            self.end_orphans();
        }
    }
}

impl Kernel {
    #[must_use]
    pub fn new(arch: Arch, mut mounts: MountTable) -> Self {
        let limits = crate::limits::Limits::for_this_host();
        let policy = crate::policy::SyscallPolicy::from_env();
        let memory_quota = crate::limits::Quota::new(limits.kernel_memory);
        mounts.attach_quota(&memory_quota);
        let disk_quota = crate::limits::Quota::new(limits.disk_bytes);
        mounts.attach_disk_quota(&disk_quota);
        // Shared memory (`/dev/shm`, memfds) lives in guest memory.
        let shm = Arc::new(pagecache::ShmStore::default());
        let store: Arc<dyn crate::fs::PageStore> = shm.clone();
        mounts.attach_pages(&store);
        mounts.mount_global(Box::new(crate::fs::TmpFs::shmem()));
        // A watch is on an inode, as a lock and a FIFO's pipe are: a filesystem that gives a
        // node another one (an overlay's copy-up) says so.
        let fsnotify = Arc::new(fsnotify::FsNotify::new(&memory_quota));
        let locks = Arc::new(Mutex::new(fcntl::FileLocks::default()));
        let fifos = Arc::new(FifoNodes::default());
        mounts.attach_node_moves(Arc::new(fcntl::Moves {
            fsnotify: fsnotify.clone(),
            fifos: fifos.clone(),
            locks: locks.clone(),
        }));
        let pids = Arc::new(Mutex::new(pidns::PidNamespaces::default()));
        let users = Arc::new(Mutex::new(userns::UserNamespaces::default()));
        // The hierarchy a `cgroup2` mount made before the kernel shows, if any.
        let cgroup_mounted = mounts.cgroup_tree().is_some();
        let cgroups = mounts
            .cgroup_tree()
            .unwrap_or_else(crate::fs::CgroupTree::shared);
        let cpu_quotas = cgroups.lock().unwrap().quota_gate();
        let mut net = Net::default();
        net.attach_quota(&memory_quota);
        let io_events = net.io_events();
        let net = Arc::new(Mutex::new(net));
        let snap: Arc<snapshot::SnapCtl> = Arc::default();
        let ingress = net::ingress::Owner::new(&net, &snap);
        let stdin = hostio::HostStdin::standard();
        stdin.set_waker(Arc::clone(&snap));
        let host_out =
            hostio::HostOut::new(Box::new(std::io::stdout()), Box::new(std::io::stderr()));
        host_out.set_waker(Arc::clone(&snap));
        Self {
            pids: pids.clone(),
            users: users.clone(),
            cgroups: cgroups.clone(),
            cpu_quotas: cpu_quotas.clone(),
            rt_seen: std::sync::atomic::AtomicBool::new(false),
            time_offsets: Mutex::new(BTreeMap::new()),
            mono: time::GuestClock::default(),
            memory_quota,
            disk_quota,
            time_limits: Mutex::new((limits.cpu_time, limits.wall_time)),
            started_at: Mutex::new(None),
            prior_wall: std::time::Duration::ZERO,
            total_cpu_ns: AtomicU64::new(0),
            limit_hit: std::sync::atomic::AtomicBool::new(false),
            policy: match &policy {
                Ok(p) => p.compile(arch),
                Err(_) => crate::policy::SyscallPolicy::deny_everything(),
            },
            denials: Mutex::new(VecDeque::new()),
            denied: AtomicU64::new(0),
            max_tasks: AtomicUsize::new(limits.tasks as usize),
            cgroup_mounted: std::sync::atomic::AtomicBool::new(cgroup_mounted),
            unseen_proc: namei::UnseenProc::new(),
            text: text::TextFiles::default(),
            max_open_files: AtomicUsize::new(limits.open_files as usize),
            seccomp_logged: std::sync::atomic::AtomicU32::new(seccomp::DEFAULT_LOGGED),
            mmap_min_addr: AtomicU64::new(DEFAULT_MMAP_MIN_ADDR),
            arch,
            cpu_features: crate::vcpu::CpuFeatures::INTERP,
            trace: {
                stats::init();
                crate::env::is_set("NIXVM_TRACE")
            },
            notice_sink: None,
            early_notices: Mutex::new(match policy {
                Ok(_) => Vec::new(),
                Err(e) => vec![notice::Notice::BadPolicy(e)],
            }),
            schedtrace: crate::env::is_set("NIXVM_SCHEDTRACE"),
            slice_cap: crate::env::var("NIXVM_SLICE")
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(1024),
            seed: ProcInfo::default(),
            seed_heap: crate::vcpu::mem::Heap::default(),
            resources: crate::resources::Resources::default(),
            interactive: false,
            host_tty: false,
            vfs: Mutex::new(mounts),
            net,
            ingress,
            io_events,
            services: Mutex::new(Vec::new()),
            #[cfg(feature = "gpu")]
            gpu: std::sync::OnceLock::new(),
            devnodes: Mutex::new(crate::fs::devnodes::DevNodes::default()),
            console_devs: std::sync::OnceLock::new(),
            sound: std::sync::OnceLock::new(),
            #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
            nvidia: std::sync::OnceLock::new(),
            has_services: std::sync::atomic::AtomicBool::new(false),
            cpu_failed: std::sync::atomic::AtomicBool::new(false),
            sched_poke: SchedPoke::default(),
            homeward: AtomicU64::new(0),
            #[cfg(test)]
            panic_after_steps: AtomicU64::new(0),
            #[cfg(test)]
            panic_holding: std::sync::atomic::AtomicU8::new(PanicHolding::Shared as u8),
            pipes: Mutex::new(Vec::new()),
            pollfds: Mutex::new(PollFds::default()),
            ptys: Mutex::new(pty::Ptys::default()),
            unsupported_sub: Mutex::new(BTreeMap::new()),
            page_cache: Mutex::new(pagecache::PageCache::default()),
            shm,
            orphans: Mutex::new(Vec::new()),
            orphan_seq: AtomicU64::new(0),
            #[cfg(feature = "darwin")]
            darwin_region: Mutex::new([None, None]),
            #[cfg(feature = "darwin")]
            darwin_version: std::sync::OnceLock::new(),
            #[cfg(feature = "darwin")]
            darwin_nanotime: std::sync::OnceLock::new(),
            #[cfg(feature = "darwin")]
            darwin_bootstrap: std::sync::OnceLock::new(),
            fsnotify,
            fifos,
            locks,
            snap,
            attached: attached::Sessions::default(),
            exec_env: Vec::new(),
            stdin,
            host_out,
            backend_name: "unknown",
            guest_cpu: crate::vcpu::CpuFeatures::INTERP,
            shared: Mutex::new(Shared {
                memfd_seq: 0,
                unsupported: BTreeMap::new(),
                procs: Vec::new(),
                free_proc_slots: Vec::new(),
                pids,
                users,
                cgroups,
                free_mm_slots: Vec::new(),
                free_file_slots: Vec::new(),
                free_cwd_slots: Vec::new(),
                min_vruntime: Vec::new(),
                rechecked_at: 0,
                wakes: 0,
                io_seen: 0,
                rt_tail: 0,
                rt_head: 0,
                rt_windows: Vec::new(),
                spaces: Vec::new(),
                file_tables: Vec::new(),
                cwd_tables: Vec::new(),
                mmap_areas: Vec::new(),
                stdin_buf: VecDeque::new(),
                stdin_closed: false,
                stdin_waiting: false,
                next_pid: 2,
                pids_wrapped: false,
                watch_addr: crate::env::var("NIXVM_WATCHCODE")
                    .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok()),
                watch_last: 0,
                uts_namespaces: BTreeMap::new(),
                next_ns_id: 0,
                sealed: Vec::new(),
                membarrier: BTreeMap::new(),
                ipc: ipc::Ipc::default(),
            }),
        }
    }

    /// Redirect the sink backing guest fd 1 (`stdout`).
    pub fn set_stdout(&mut self, w: Box<dyn Write + Send>) {
        self.host_out.set_sink(0, w, false);
    }
    /// Redirect the sink backing guest fd 2 (`stderr`).
    pub fn set_stderr(&mut self, w: Box<dyn Write + Send>) {
        self.host_out.set_sink(1, w, false);
    }

    /// Vm's in-memory sinks must receive each write before pump returns.
    /// Only use for captures that never wait for a reader.
    pub(crate) fn set_output_capture(
        &mut self,
        out: Box<dyn Write + Send>,
        err: Box<dyn Write + Send>,
    ) {
        self.host_out.set_sink(0, out, true);
        self.host_out.set_sink(1, err, true);
    }
    /// Redirect the source backing guest fd 0 (`stdin`).
    pub fn set_stdin(&mut self, r: Box<dyn Read + Send>) {
        // What was read from the old one and not taken yet (a restored
        // machine's, from its snapshot) comes first.
        let unread = self.stdin.unread();
        self.stdin = hostio::HostStdin::new(r);
        self.stdin.preload(&unread);
        self.stdin.set_waker(Arc::clone(&self.snap));
    }

    /// Send the kernel's [notices](notice::Notice) — limits reached, guest
    /// faults, the out-of-memory killer, logged policy denials, traces — to
    /// `sink`. Without one they're dropped (traces, which are only made when
    /// asked for through [`crate::env`], go to stderr): the library prints
    /// nothing on its own. [`notice::stderr_sink`] prints them as the `nixvm`
    /// binaries do.
    pub fn set_notice_sink(&mut self, sink: notice::NoticeSink) {
        for n in std::mem::take(&mut *self.early_notices.lock().unwrap()) {
            sink(&n);
        }
        self.notice_sink = Some(sink);
    }

    /// Hand `n` to the notice sink (see [`Kernel::set_notice_sink`]).
    fn notify(&self, n: &notice::Notice) {
        match &self.notice_sink {
            Some(sink) => sink(n),
            // Unit tests show everything, as the binaries do.
            None if cfg!(test) || matches!(n, notice::Notice::Trace(_)) => eprintln!("{n}"),
            None => {}
        }
    }

    /// A debugging trace line (only called when a trace was asked for).
    fn trace_line(&self, line: String) {
        self.notify(&notice::Notice::Trace(line));
    }

    /// Replace the VM-wide resource ceilings.
    pub fn set_limits(&mut self, limits: crate::limits::Limits) {
        self.memory_quota.set_limit(limits.kernel_memory);
        self.disk_quota.set_limit(limits.disk_bytes);
        *self.time_limits.lock().unwrap() = (limits.cpu_time, limits.wall_time);
        self.max_tasks
            .store(limits.tasks as usize, std::sync::atomic::Ordering::Relaxed);
        self.max_open_files.store(
            limits.open_files as usize,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// Replace the syscall policy (see [`crate::policy`]); by default it's what
    /// `NIXVM_DENY_SYSCALLS` says, or nothing.
    pub fn set_syscall_policy(&mut self, policy: &crate::policy::SyscallPolicy) {
        self.policy = policy.compile(self.arch);
    }

    /// The most recent syscalls the policy refused (up to 1024), oldest first.
    #[must_use]
    pub fn denials(&self) -> Vec<crate::policy::Denial> {
        self.denials.lock().unwrap().iter().cloned().collect()
    }

    /// How many syscalls the policy has refused in all.
    #[must_use]
    pub fn denied_count(&self) -> u64 {
        self.denied.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Apply the syscall policy to raw syscall `raw`: what it returns instead of
    /// running, or `None` to let it run.
    fn policy_check(&self, cx: &mut ServiceCtx, raw: u64, mem: &mut GuestMemory) -> Option<i64> {
        const SIGKILL: i32 = 9;
        let (action, name) = self.policy.verdict(raw)?;
        self.denied
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if self.policy.logs() {
            self.notify(&notice::Notice::Denied {
                pid: cx.cur.tgid,
                syscall: name.to_string(),
                nr: raw,
                action,
            });
        }
        {
            let mut log = self.denials.lock().unwrap();
            if log.len() >= 1024 {
                log.pop_front();
            }
            log.push_back(crate::policy::Denial {
                pid: cx.cur.tgid,
                syscall: name.to_string(),
                action,
            });
        }
        Some(match action {
            crate::policy::Action::Errno(e) => err(e),
            crate::policy::Action::Kill => {
                let mut sh = self.shared.lock().unwrap();
                self.exit_group_with(&mut sh, cx, ExitCause::Signaled(SIGKILL), mem);
                0
            }
        })
    }

    /// Install a host-network egress backend: guest `connect`s to routable
    /// addresses (and UDP/DNS) are bridged onto real host sockets, so
    /// `apk`/`curl`/`npm` reach the internet. Without this the network is
    /// loopback-only. See [`crate::kernel::egress`].
    pub fn set_egress(&mut self, egress: Box<dyn egress::Egress>) {
        self.net.lock().unwrap().set_egress(egress);
    }

    /// Set the initial heap window for the first process: `start` is the program
    /// break, `limit` the highest address the heap may reach.
    pub fn set_heap(&mut self, start: u64, limit: u64) {
        self.seed_heap = crate::vcpu::mem::Heap::new(start, limit);
    }

    /// Set the initial anonymous-`mmap` arena for the first process. `top` is
    /// the initial stack's low bound; the arena is placed a guard gap below it
    /// so an unmapped region separates the stack from any `mmap` — see
    /// `STACK_GUARD_GAP`.
    pub fn set_mmap_area(&mut self, top: u64, floor: u64) {
        self.seed.stack_limit = top; // `top` is the stack's growth floor
        self.seed.mmap_cursor = arena_top(top, floor);
        self.seed.mmap_floor = floor;
    }

    /// Set the first process's current working directory.
    pub fn set_cwd(&mut self, dir: impl Into<String>) {
        let dir = path::normalize(&dir.into());
        self.seed.cwd = self.vfs.get_mut().unwrap().open_dir(&dir);
    }

    /// Start the first process as `uid`/`gid` (every one of its real,
    /// effective, saved and filesystem ids) with supplementary `groups` — a
    /// container image's `USER`.
    pub fn set_creds(&mut self, uid: u32, gid: u32, groups: &[u32]) {
        self.seed.creds = Creds {
            ruid: uid,
            euid: uid,
            suid: uid,
            fsuid: uid,
            rgid: gid,
            egid: gid,
            sgid: gid,
            fsgid: gid,
        };
        self.seed.groups = groups.to_vec();
        self.seed.caps = caps::CapSets::for_uid(uid);
    }

    /// Set the first process's program path (for `/proc/self/exe`); later
    /// `execve`s update it themselves.
    /// Make PID 1 a Darwin task: its system calls are Darwin's (see
    /// [`crate::darwin`]). For a Mach-O program loaded with
    /// [`crate::darwin::load::load`].
    #[cfg(feature = "darwin")]
    pub fn set_darwin(&mut self) {
        self.seed.darwin = Some(Box::new(darwin::Task::new(1, 1)));
    }

    pub fn set_exe(&mut self, path: impl Into<String>) {
        self.seed.exe = path.into();
    }

    /// Hold the file the first process runs, by its own name.
    fn hold_first_program(&self, info: &mut ProcInfo) {
        let mut vfs = self.vfs.lock().unwrap();
        if let Some(exe) = vfs.follow(&info.exe)
            && let Some(program) = self.run_program(&mut vfs, &exe)
        {
            info.exe = exe;
            info.program = Some(program);
        }
    }

    /// Set pid 1's launch `argv`, backing `/proc/self/cmdline` and the initial
    /// `comm` (`argv[0]`'s basename). Later `execve`s refresh both themselves.
    pub fn set_cmdline<I, S>(&mut self, argv: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let argv: Vec<String> = argv.into_iter().map(Into::into).collect();
        if let Some(argv0) = argv.first() {
            self.seed.comm = comm_from_path(argv0);
        }
        self.seed.cmdline = cmdline_bytes(&argv);
    }

    /// The aarch64 CPU the guest runs on, from its backend
    /// ([`crate::vcpu::Backend::cpu_features`]): what `execve` advertises in
    /// `AT_HWCAP`/`AT_HWCAP2` and `/proc/cpuinfo` lists. PID 1 must have been
    /// loaded for the same CPU ([`crate::loader::load_static_for_cpu`]).
    pub fn set_cpu_features(&mut self, cpu: crate::vcpu::CpuFeatures) {
        self.cpu_features = cpu;
        self.guest_cpu = cpu;
    }

    /// Record the backend the guest runs on and the CPU it can find out it
    /// has there ([`crate::vcpu::Backend::guest_cpu`]): what a snapshot
    /// says it needs of the machine it's restored on.
    pub fn set_guest_cpu(&mut self, backend: &'static str, cpu: crate::vcpu::CpuFeatures) {
        self.backend_name = backend;
        self.guest_cpu = cpu;
    }

    /// Set the number of virtual CPUs (host worker threads that run guest
    /// compute in parallel). `0` is treated as `1`. With more than one CPU the
    /// SMP scheduler runs; guest compute for independent tasks proceeds on
    /// separate host threads while syscalls are serviced serially on the main
    /// thread (a big-kernel-lock model that maps cleanly onto KVM/HVF later).
    pub fn set_ncpus(&mut self, n: usize) {
        // Each is a host thread; far more than any machine has helps nobody.
        self.resources = crate::resources::Resources::new(n, self.resources.memory());
    }

    /// Run with `resources` (shared with the embedder, which may change them
    /// while the VM runs: see [`crate::resources`]): replaces
    /// [`Kernel::set_ncpus`]. The guest's memory is the one [`Kernel::run`]
    /// is given; a size set in `resources` before is applied to it.
    pub fn set_resources(&mut self, resources: crate::resources::Resources) {
        self.resources = resources;
    }

    /// The VM's CPUs and memory (see [`Kernel::set_resources`]).
    #[must_use]
    pub fn resources(&self) -> &crate::resources::Resources {
        &self.resources
    }

    /// Run the machine: `vcpu`/`mem` become the initial process (pid 1), then
    /// the scheduler drives all processes until pid 1 exits. Returns pid 1's
    /// exit code.
    pub fn run(&mut self, vcpu: Box<dyn Vcpu>, mut mem: GuestMemory) -> Result<i32, VcpuError> {
        mem.heap = self.seed_heap;
        let smp = self.resources.max_cpus() > 1;
        self.resources.attach(&mem.allocator(), &mem.phys_arc());
        let mut info = std::mem::take(&mut self.seed);
        self.hold_first_program(&mut info);
        let mut vcpu = vcpu;
        info.auxv = Self::start_first(vcpu.as_mut(), &mut mem, &mut info);
        {
            let sh = self.shared.get_mut().unwrap();
            info.pid = 1;
            info.serial = next_task_serial();
            info.ppid = 0;
            info.tgid = 1;
            info.mm = sh.spaces.len();
            info.run = RunState::Running;
            info.files = sh.file_tables.len();
            sh.file_tables.push(Some(std::mem::take(&mut info.fds)));
            info.fs = sh.cwd_tables.len();
            sh.cwd_tables.push(Some(FsCtx {
                cwd: std::mem::take(&mut info.cwd),
                umask: info.umask,
                root: info.root.clone(),
            }));
            sh.mmap_areas
                .push(Arena::new(info.mmap_cursor, info.mmap_floor));
            sh.spaces.push(Arc::new(Mutex::new(mem)));
            sh.procs.push(Some(Process {
                vcpu: Some(vcpu),
                info,
            }));
        }
        let code = if smp {
            self.schedule_smp()
        } else {
            self.schedule_serial()
        };
        self.resources.detach();
        self.run_over(&code);
        stats::report(self.arch);
        code
    }

    /// The run ended as `result` says. Everything the guest wrote reaches the
    /// host first, and no hidden file of it is left on the host, unless it
    /// was stopped to carry on elsewhere, with them. (One stopped without a
    /// snapshot may still be asked for one: its files go with the kernel.)
    fn run_over<T>(&self, result: &Result<T, VcpuError>) {
        if !self.stopped_for_snapshot() {
            self.host_out.drain();
        }
        if !matches!(result, Err(VcpuError::Stopped)) {
            self.end_orphans();
        }
    }

    /// Install `service`, which the schedulers run between guest slices from
    /// here on.
    pub fn add_service(&self, service: Box<dyn Service>) {
        self.services.lock().unwrap().push(service);
        self.has_services
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Give every installed service its turn. Never nests: a service that
    /// is already running (on another CPU's thread) is skipped.
    fn run_services(&self) {
        if self.attached.active() {
            self.service_sessions();
        }
        if !self.has_services.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let Ok(mut services) = self.services.try_lock() else {
            return;
        };
        for s in services.iter_mut() {
            s.service(self);
        }
    }

    /// Whether something outside the guest may still wake it with no event
    /// the scheduler sees: a live host connection, a service (the display
    /// takes input from the user whenever they give it), or a GPU a task
    /// waits on.
    fn host_io_pending(&self) -> bool {
        self.host_io_unprompted() || self.ingress_pending()
    }

    /// [`Kernel::host_io_pending`] less what only the embedder's own call
    /// brings (a connection through [`Kernel::ingress`]): what a pumped
    /// kernel is to be pumped again for, unasked.
    fn host_io_unprompted(&self) -> bool {
        self.attached.active()
            || self.host_polled_io()
            || self.host_waited_io()
            || self.stdin.busy()
            || self.host_out.busy()
    }

    /// The part of [`Kernel::host_io_pending`] nothing wakes the scheduler
    /// for: it has to look again, every [`HOST_IO_POLL_NS`].
    fn host_polled_io(&self) -> bool {
        self.has_services.load(std::sync::atomic::Ordering::Relaxed)
            || self.net.lock().unwrap().has_pending_host_io()
            || self.host_watches()
    }

    /// The part of [`Kernel::host_io_pending`] the scheduler can wait on
    /// ([`Kernel::idle_sleep`]): NVIDIA descriptors a task waits on.
    #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
    fn host_waited_io(&self) -> bool {
        self.nvidia_waiting()
    }
    #[cfg(not(all(nixvm_linux, target_arch = "x86_64")))]
    #[allow(clippy::unused_self)]
    fn host_waited_io(&self) -> bool {
        false
    }

    /// Sleep `ns` with nothing to run — waiting on the host descriptors a
    /// task waits on, if any, so that their events end it early.
    #[cfg_attr(
        not(all(nixvm_linux, target_arch = "x86_64")),
        allow(clippy::unused_self)
    )]
    fn idle_sleep(&self, ns: u64) {
        #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
        if self.nvidia_idle(ns) {
            return;
        }
        // A snapshot request cuts the sleep short: the machine is idle, the
        // moment to take it.
        self.snap.idle_wait(std::time::Duration::from_nanos(ns));
    }

    /// If any live task holds a timed-wait deadline, sleep the host thread until
    /// the earliest one (so the wall clock actually advances) and return `true`;
    /// the caller re-sweeps and the waiter, re-checking its now-passed deadline,
    /// returns "timed out". Returns `false` when nothing is timed — a genuine
    /// deadlock. This is what lets a fully-parked machine make `setTimeout`
    /// progress instead of being declared deadlocked.
    ///
    /// `cap_ns` bounds the sleep: while a host connection is live its I/O
    /// lands asynchronously with no wakeup into the scheduler, so the caller
    /// passes [`HOST_IO_POLL_NS`] to re-check it promptly instead of sleeping
    /// out a long guest timeout. The sleep is [`Kernel::idle_sleep`]'s.
    fn wait_for_timer(&self, cap_ns: u128) -> bool {
        let Some(ns) = self.shared.lock().unwrap().timer_sleep_ns(cap_ns) else {
            return false;
        };
        if ns > 0 {
            self.idle_sleep(ns);
        }
        true
    }

    /// Cooperative single-CPU round-robin scheduler.
    fn schedule_serial(&self) -> Result<i32, VcpuError> {
        self.snap.set_running(true);
        let r = self.schedule_serial_loop();
        self.snap.set_running(false);
        r
    }

    fn schedule_serial_loop(&self) -> Result<i32, VcpuError> {
        loop {
            if let Some(code) = self.shared.lock().unwrap().pid1_code() {
                return Ok(code);
            }
            // Every task is home between sweeps: a snapshot can be taken.
            if self.snap.pending() && self.serve_snapshot_request() {
                return Err(VcpuError::Stopped);
            }
            if self.serial_sweep()? {
                continue;
            }
            // No runnable task made progress. Wake the parked tasks so they
            // re-check their conditions (a futex value that changed under a
            // lost wake, a child that exited, host I/O). If nothing was parked
            // to re-check, it's a genuine deadlock.
            if !self.shared.lock().unwrap().unpark_all() {
                let sh = self.shared.lock().unwrap();
                // A task can already be awake here: one that just stopped or exited
                // in this sweep woke its parent directly.
                if sh.has_runnable() {
                    continue;
                }
                // Held, not parked (a `cpu.max` or `memory.high` penalty):
                // sleep until it's over.
                drop(sh);
                let cap = self.stall_sleep_cap();
                if self.wait_for_timer(cap) {
                    continue;
                }
                let sh = self.shared.lock().unwrap();
                if sh.any_running() {
                    drop(sh);
                    if self.wait_for_wall_limit() {
                        continue;
                    }
                    return Err(VcpuError::Backend(
                        "deadlock: every process is blocked".into(),
                    ));
                }
                return Ok(sh.pid1_code().unwrap_or(0));
            }
            // Re-sweep the just-unparked tasks. If they all immediately re-park
            // without progress, either a timer is pending (sleep until it, then
            // the re-run of that task's wait sees its deadline passed and
            // returns) or it's a genuine deadlock.
            if !self.serial_sweep()? && self.shared.lock().unwrap().everything_parked() {
                let cap = self.stall_sleep_cap();
                if self.wait_for_timer(cap) {
                    continue;
                }
                // A live host connection may still deliver data asynchronously;
                // poll for it (short sleep + re-sweep) rather than declaring a
                // deadlock. Only a machine with no timer and no host I/O pending
                // is genuinely stuck.
                if self.host_io_pending() {
                    self.idle_sleep(self.stall_sleep_cap() as u64);
                    continue;
                }
                // The stdout helper can drain a full stream between the
                // last sweep and the pending-I/O check.
                if self.host_out.take_writable_event() {
                    continue;
                }
                if self.wait_for_wall_limit() {
                    continue;
                }
                return Err(VcpuError::Backend(
                    "deadlock: every process is blocked".into(),
                ));
            }
        }
    }

    /// Run the fairest runnable task that makes progress — one slice — on the
    /// current thread. "Fairest" is least virtual runtime (nice-weighted CPU),
    /// so calling this in a loop (as [`Kernel::schedule_serial`] and the
    /// interactive [`Kernel::pump`] both do) gives least-vruntime-first,
    /// proportional-share scheduling rather than the old fixed pid-table order.
    /// Returns whether a task made progress; `false` means nothing was runnable
    /// (or every runnable task blocked immediately without progress), so the
    /// caller runs its unpark / timer / deadlock logic.
    ///
    /// A task that blocks immediately with no progress is parked and skipped
    /// past *within* this call, so one poll of an unready fd doesn't cost a whole
    /// unpark round; as soon as one task makes progress we return, so the caller
    /// re-picks by vruntime for the next slice.
    ///
    /// The coarse kernel lock ([`Kernel::shared`]) is taken only for the
    /// check-out/check-in bookkeeping; the slice itself runs holding just the
    /// per-address-space memory lock (outermost), so a syscall's own per-handler
    /// locks nest correctly under it.
    /// With every task asleep and nothing to wake one, a machine that has a
    /// wall-clock limit ([`crate::limits::Limits::wall_time`]) still to
    /// reach isn't called deadlocked: it sleeps toward the limit, which then
    /// ends it as it ends any run (`timeout 5 sh -c 'kill -STOP $$'` ends
    /// after five seconds too). Sleeps a step of that — short enough that
    /// what does come in meanwhile (a snapshot request, host I/O) is seen —
    /// and says so; `false` without such a limit, or once it has been
    /// reached, when a machine that is stuck is stuck.
    fn wait_for_wall_limit(&self) -> bool {
        let (_, Some(wall)) = *self.time_limits.lock().unwrap() else {
            return false;
        };
        if self.limit_hit.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        let now = crate::clock::now_monotonic();
        let start = *self.started_at.lock().unwrap().get_or_insert(now);
        let spent = self.prior_wall.saturating_add(now.saturating_sub(start));
        // (Not none at all once it is due: what ends the run is the next
        // sweep's, or waits for a snapshot of the failure to be taken.)
        let left = wall.saturating_sub(spent).as_nanos().max(1_000_000);
        self.idle_sleep(left.min(self.stall_sleep_cap()) as u64);
        true
    }

    /// How long a stalled scheduler may sleep toward a guest timer before
    /// re-checking: [`HOST_IO_POLL_NS`] while any host connection is live (its
    /// I/O, and an off-thread connect, complete with no wakeup to us), else a
    /// quarter second so a VM-wide time limit still fires (a GPU event a task
    /// waits on ends the sleep: see [`Kernel::idle_sleep`]).
    fn stall_sleep_cap(&self) -> u128 {
        if self.host_polled_io() {
            HOST_IO_POLL_NS
        } else {
            250_000_000
        }
    }

    fn serial_sweep(&self) -> Result<bool, VcpuError> {
        let mut progressed = false;
        loop {
            // The embedder's time budget (`pump_for`) is spent: hand back.
            if crate::vcpu::yield_due() {
                return Ok(progressed);
            }
            self.enforce_time_limits(&mut self.shared.lock().unwrap());
            // Pick the least-vruntime runnable task and check it out (slot → `None`,
            // fd table into `cx`), releasing `sh` before running the slice so the
            // slice's syscalls can take their own per-handler locks.
            self.run_services();
            let Some((i, mut proc, mut vcpu, space_arc, mut cx)) = ({
                let io = self.io_events.load(std::sync::atomic::Ordering::Relaxed);
                let mut sh = self.shared.lock().unwrap();
                if io != sh.io_seen {
                    sh.io_seen = io;
                    sh.unpark_all();
                }
                self.rebalance_cpu_weights(&mut sh);
                sh.pick_serial_runnable().map(|i| {
                    let mut proc = sh.procs[i].take().unwrap();
                    let mm = proc.info.mm;
                    let vcpu = proc.vcpu.take().expect("runnable task has a vcpu");
                    let space_arc = Arc::clone(&sh.spaces[mm]);
                    let mut cx = ServiceCtx {
                        cur: std::mem::take(&mut proc.info),
                        ..ServiceCtx::default()
                    };
                    sh.check_out_files(&mut cx);
                    (i, proc, vcpu, space_arc, cx)
                })
            }) else {
                return Ok(progressed);
            };
            // A tracer changed its registers while it was stopped in user mode.
            cx.cur.resume_user(self.arch, vcpu.as_mut());
            let mut guard = space_arc.lock().unwrap();
            cx.cur.cpu = 0;
            let cpu_before = cx.cur.cpu_ns;
            let made = self.run_slice(&mut cx, &mut vcpu, &mut guard);
            // The task may run on another thread next (an embedder pumping from
            // elsewhere): its registers come home first.
            vcpu.detach();
            let made = made?;
            if self.schedtrace {
                let end = if matches!(cx.cur.run, RunState::Zombie(_)) {
                    "ended"
                } else if cx.block {
                    "blocked"
                } else {
                    "yield"
                };
                self.trace_line(format!(
                    "[sched] pid={} slot={} vr={} syscalls={} end={end}",
                    cx.cur.pid, i, cx.cur.vruntime, cx.slice_syscalls
                ));
            }
            // The slice ended by exiting, yielding, preemption, or blocking;
            // `cx.block` reflects the last syscall. A blocked task parks.
            let blocked = cx.block;
            drop(guard); // memory is outermost — drop before re-taking `sh`
            {
                let mut sh = self.shared.lock().unwrap();
                sh.check_in_files(&mut cx);
                if rt_priority(&cx.cur).is_some() {
                    sh.charge_rt_window(0, cx.cur.cpu_ns.saturating_sub(cpu_before));
                }
                proc.info = cx.cur;
                proc.info.parked = blocked && proc.info.run == RunState::Running;
                proc.vcpu = Some(vcpu);
                sh.procs[i] = Some(proc);
            }
            progressed |= made;
            // Made progress → hand control back so the caller re-picks fairly.
            // No progress but the task blocked → try the next fairest task in
            // this same call (it is now parked, so it won't be re-picked). No
            // progress and didn't block → nothing more to do (avoids a busy spin
            // re-picking the same task).
            if made || !blocked {
                return Ok(progressed);
            }
        }
    }

    // ---- interactive driver (the browser terminal) -----------------------

    /// Mark the guest's stdio as the host process's own, so terminal ioctls are
    /// forwarded to the real host tty (see `Kernel::host_tty`). The `nixvm run`
    /// CLI sets this; capture/redirect paths leave it clear.
    pub fn set_host_tty(&mut self, yes: bool) {
        self.host_tty = yes;
    }

    /// Enable interactive mode: guest reads of fd 0 draw from the buffer fed via
    /// [`Kernel::feed_stdin`] and block when empty, instead of the host stdin.
    ///
    /// Which of the two a machine reads is its embedder's choice, made anew
    /// for a restored one (as its stdio is given anew): input the guest
    /// hadn't taken yet — a snapshot's, whichever way it had come — moves to
    /// the side now read, and is read first.
    pub fn set_interactive(&mut self, yes: bool) {
        if yes == self.interactive {
            return;
        }
        self.interactive = yes;
        let sh = self.shared.get_mut().unwrap();
        if yes {
            for b in self.stdin.take_unread().into_iter().rev() {
                sh.stdin_buf.push_front(b);
            }
        } else {
            let typed: Vec<u8> = sh.stdin_buf.drain(..).collect();
            self.stdin.preload(&typed);
        }
    }

    /// Append bytes to the interactive terminal-input buffer (keystrokes).
    pub fn feed_stdin(&mut self, bytes: &[u8]) {
        self.shared
            .get_mut()
            .unwrap()
            .stdin_buf
            .extend(bytes.iter().copied());
    }

    /// Signal end-of-input on the interactive stdin (Ctrl-D).
    pub fn close_stdin(&mut self) {
        self.shared.get_mut().unwrap().stdin_closed = true;
    }

    /// Ctrl-C on the interactive terminal: post `SIGINT` to the running
    /// command — every live process except the session's shell (pid 1). The
    /// terminal here is not a tty with a line discipline, so a `^C` byte in
    /// stdin would just be data; and the demo's `sh` runs without job control
    /// (one process group), where a real interactive shell ignores `SIGINT`
    /// while its foreground command receives it. Background jobs started with
    /// `&` have `SIGINT` ignored by the shell, so they carry on. Returns
    /// whether any process was signalled (i.e. a command was running).
    pub fn interrupt(&mut self) -> bool {
        const SIGINT: u64 = 2;
        let mut any = false;
        for p in self.shared.get_mut().unwrap().procs.iter_mut().flatten() {
            if p.info.pid != 1 && p.info.run == RunState::Running {
                if p.info.raise(SIGINT) {
                    p.info.parked = false;
                }
                any = true;
            }
        }
        any
    }

    /// Whether the guest is parked reading the interactive terminal with
    /// nothing buffered — i.e. the command the user typed has finished and the
    /// shell wants the next line. A [`Pumped::Blocked`] that is *not* this is
    /// the guest waiting on something else (a timer, the network), and the
    /// embedder should pump again later without prompting.
    #[must_use]
    pub fn awaiting_input(&self) -> bool {
        let sh = self.shared.lock().unwrap();
        sh.stdin_waiting && sh.stdin_buf.is_empty() && !sh.stdin_closed
    }

    /// Whether a parked guest will make progress without new input: some task
    /// holds a timed wait, or a host-bridged socket may deliver data. The
    /// single-threaded embedder (the browser) re-pumps on a timer while this
    /// holds, since nothing wakes the cooperative loop from outside.
    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        self.shared.lock().unwrap().earliest_deadline().is_some() || self.host_io_unprompted()
    }

    /// Seed the initial process (pid 1) without running it, for the incremental
    /// [`Kernel::pump`] driver. Use instead of [`Kernel::run`] when the embedder
    /// wants to interleave guest execution with feeding input (e.g. a terminal).
    pub fn boot(&mut self, vcpu: Box<dyn Vcpu>, mut mem: GuestMemory) {
        mem.heap = self.seed_heap;
        // Its memory can be resized as it's pumped (its CPUs can't: one).
        self.resources.attach(&mem.allocator(), &mem.phys_arc());
        let mut info = std::mem::take(&mut self.seed);
        self.hold_first_program(&mut info);
        let sh = self.shared.get_mut().unwrap();
        info.pid = 1;
        info.serial = next_task_serial();
        info.ppid = 0;
        info.tgid = 1;
        info.mm = sh.spaces.len();
        info.run = RunState::Running;
        let mut vcpu = vcpu;
        info.auxv = Self::start_first(vcpu.as_mut(), &mut mem, &mut info);
        // Check the initial fd table (the standard streams) into slot 0; the
        // scheduler checks it out into `cur.fds` for each slice.
        info.files = sh.file_tables.len();
        sh.file_tables.push(Some(std::mem::take(&mut info.fds)));
        info.fs = sh.cwd_tables.len();
        sh.cwd_tables.push(Some(FsCtx {
            cwd: std::mem::take(&mut info.cwd),
            umask: info.umask,
            root: info.root.clone(),
        }));
        sh.mmap_areas
            .push(Arena::new(info.mmap_cursor, info.mmap_floor));
        sh.spaces.push(Arc::new(Mutex::new(mem)));
        sh.procs.push(Some(Process {
            vcpu: Some(vcpu),
            info,
        }));
    }

    /// Drive the (single-CPU) machine until pid 1 exits or every task is parked
    /// waiting for input. Call after [`Kernel::boot`], re-calling after each
    /// [`Kernel::feed_stdin`] to resume. Unlike [`Kernel::run`], a full sweep
    /// with no progress is reported as [`Pumped::Blocked`] (needs input), not a
    /// deadlock error.
    pub fn pump(&self) -> Result<Pumped, VcpuError> {
        let result = self.pump_inner();
        // A sink may have asked for control back; that's now done.
        crate::vcpu::set_yield_deadline(None);
        result
    }

    /// [`Kernel::pump`] with a time budget: return [`Pumped::Busy`] once
    /// `budget` has elapsed even though the guest could keep running, so a
    /// single-threaded embedder (the browser tab, whose UI, timers and
    /// WebSocket all share the thread) is never frozen by a compute-heavy
    /// guest. The running vcpu notices the deadline within a few thousand
    /// instructions; its task stays runnable and resumes on the next call.
    pub fn pump_for(&self, budget: std::time::Duration) -> Result<Pumped, VcpuError> {
        crate::vcpu::set_yield_deadline(Some(crate::clock::now_monotonic() + budget));
        let r = self.pump_inner();
        crate::vcpu::set_yield_deadline(None);
        r
    }

    fn pump_inner(&self) -> Result<Pumped, VcpuError> {
        self.snap.set_running(true);
        self.host_out.release();
        let r = self.pump_loop();
        self.snap.set_running(false);
        // Everything the guest wrote reaches the host before the run ends.
        if matches!(r, Ok(Pumped::Exited(_)) | Err(_)) {
            self.host_out.drain();
        }
        if matches!(r, Ok(Pumped::Exited(_))) {
            self.end_orphans();
        }
        r
    }

    fn pump_loop(&self) -> Result<Pumped, VcpuError> {
        loop {
            if let Some(code) = self.shared.lock().unwrap().pid1_code() {
                return Ok(Pumped::Exited(code));
            }
            if self.snap.pending() && self.serve_snapshot_request() {
                return Err(VcpuError::Stopped);
            }
            if crate::vcpu::yield_due() {
                let sh = self.shared.lock().unwrap();
                return Ok(if sh.any_running() {
                    Pumped::Busy
                } else {
                    Pumped::Exited(sh.pid1_code().unwrap_or(0))
                });
            }
            if self.serial_sweep()? {
                continue;
            }
            // Stalled. Re-check parked tasks once (catches lost futex wakes,
            // host-socket data, child exits). If the re-check makes progress,
            // keep going; otherwise the machine is genuinely parked — for the
            // interactive driver that means "waiting for input" (the embedder
            // feeds stdin / host I/O completes and re-pumps), not a deadlock.
            if self.shared.lock().unwrap().unpark_all() && self.serial_sweep()? {
                continue;
            }
            // Woken directly during that sweep (a child stopped or exited).
            if self.shared.lock().unwrap().has_runnable() {
                continue;
            }
            // Genuinely parked. A task holding a timed-wait deadline (setTimeout
            // → epoll_pwait) isn't waiting for input — it just needs the wall
            // clock to advance. We don't sleep here (this drives the single-
            // threaded wasm terminal too), so the embedder must re-pump; each
            // re-pump re-checks the deadline and fires the timer once it passes.
            let sh = self.shared.lock().unwrap();
            return Ok(if sh.any_running() {
                Pumped::Blocked
            } else {
                Pumped::Exited(sh.pid1_code().unwrap_or(0))
            });
        }
    }

    /// Run one process until it blocks or exits. Returns whether it made
    /// progress (completed at least one syscall, or exited).
    fn run_slice(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut Box<dyn Vcpu>,
        mem: &mut GuestMemory,
    ) -> Result<bool, VcpuError> {
        let mut progressed = false;
        // Other tasks had the CPU since this one last ran: a restartable
        // sequence it was taken out of starts over (`Self::rseq_resume`).
        let mut rseq_due = cx.cur.rseq.is_some();
        // Exits this slice resumed the task from that weren't system calls,
        // and whether that is as many as a quantum allows.
        let (mut resumes, mut quantum_due) = (0u32, false);
        loop {
            // Charge this step's wall time (guest execution + syscall servicing)
            // to the task's CPU total — a blocked task ends its slice here and
            // stops accruing, so this tracks CPU rather than wall time.
            let step_start = crate::clock::now_monotonic().as_nanos();
            let io_before = cx.cur.io_progress;
            // Continued out of a stop in signal delivery: delivery goes on
            // before any user code runs (see `ProcInfo::signal_resume`).
            let resumed = cx.cur.signal_resume;
            let exit = if resumed || std::mem::take(&mut quantum_due) {
                Exit::Interrupted
            } else {
                if rseq_due {
                    rseq_due = cx.cur.rseq.is_some_and(|rseq| {
                        !Self::rseq_resume(rseq, cx.cur.cpu, vcpu.as_mut(), mem)
                    });
                }
                let t0 = stats::start();
                let exit = vcpu.run(mem)?;
                stats::event(stats::Event::GuestRun, t0);
                exit
            };
            // A time-quantum interrupt (mid-compute preemption) ends the slice,
            // as on the SMP path: otherwise a syscall-free hot loop keeps the
            // single CPU forever and its siblings — Go's sysmon, the thread a
            // `kill` woke, a timer's sleeper — never run.
            let is_interrupt = matches!(exit, Exit::Interrupted) && !resumed;
            // Fire a due ITIMER_REAL / POSIX timer before servicing, so a
            // blocking syscall this step sees its signal pending and is
            // interrupted.
            if cx.cur.alarm_deadline.is_some() || !cx.cur.ptimers.is_empty() {
                fire_timers_if_due(&mut cx.cur, poll::now_ns());
            }
            let flow = self.service(cx, exit, vcpu.as_mut(), mem);
            let delta = crate::clock::now_monotonic()
                .as_nanos()
                .saturating_sub(step_start);
            self.charge_step(cx, matches!(flow, Serviced::Blocked), delta, io_before);
            match flow {
                Serviced::SetRet => {
                    // The result was already written to the vcpu inside `service`
                    // (before signal delivery, so an interrupted syscall's frame
                    // captures it). Re-writing it here would call the backend's
                    // `set_syscall_ret` twice — harmless for KVM but a double pc
                    // advance for the interpreter (it steps past the 2-byte
                    // `syscall`), drifting into the middle of the next instruction.
                    progressed = true;
                    // A stop signal took effect at this syscall's return (the task
                    // stopped itself, or was stopped while it ran): its slice ends
                    // here, and only `SIGCONT` makes it runnable again.
                    if matches!(cx.cur.run, RunState::Stopped(_) | RunState::Traced)
                        || cx.cur.held()
                    {
                        return Ok(true);
                    }
                    // `sched_yield`: the call succeeded but ends the slice so
                    // siblings run. The task is *not* parked — `cx.block` stays clear.
                    if cx.yield_now {
                        cx.yield_now = false;
                        return Ok(true);
                    }
                    // A task ahead of it in the run queue is ready (a
                    // real-time one it woke, say): it gets the CPU now.
                    if self.rt_seen.load(std::sync::atomic::Ordering::Relaxed)
                        && self.shared.lock().unwrap().preempts(&cx.cur, 1)
                    {
                        return Ok(true);
                    }
                }
                // An interrupt ends the slice; so does a fault that left the
                // task held (allocating past `memory.high`).
                Serviced::Resume
                    if is_interrupt || cx.cur.held() || cx.cur.run == RunState::Traced =>
                {
                    return Ok(true);
                }
                Serviced::Resume => {
                    progressed = true;
                    // Exits a task is resumed from without a system call (a
                    // fault the pager or its own handler took) don't count
                    // toward the quantum below, and nothing pending is
                    // delivered at them. Without a timer to interrupt it
                    // (wasm32, `NIXVM_QUANTUM_MS=0`) a vcpu that only ever
                    // faulted kept the slice for good, and with it the other
                    // tasks, `pump`'s caller and the VM's time limits, whose
                    // SIGKILL it never saw. After many of them the kernel
                    // makes the interrupt itself: the next step is one.
                    resumes += 1;
                    quantum_due =
                        self.slice_cap != 0 && resumes >= self.slice_cap.saturating_mul(16);
                }
                // A write that moved data before blocking made progress, even
                // though the call hasn't returned: counting it as none let a
                // sweep that ran the reader first, then this, call it a deadlock.
                // So does stopping for a tracer, which has something to see,
                // and a call that waits for the snapshot of the process it
                // ends: the request it made is the scheduler's to serve, not
                // a wait nothing will end (the first call of its slice, with
                // every other task asleep, it read as a deadlock).
                Serviced::Blocked => {
                    return Ok(progressed
                        || cx.cur.io_progress != io_before
                        || cx.cur.run == RunState::Traced
                        || cx.snapshot_hold);
                }
                Serviced::Ended => return Ok(true),
            }
            // Preemption: after a full quantum of syscalls, end the slice so a
            // sibling can run even though this task never blocked. This keeps a
            // busy-waiting thread from monopolizing the single CPU while the
            // worker it is spinning on starves. The task stays runnable (not
            // parked) — `cx.block` is clear — so the next sweep resumes it.
            if self.slice_cap != 0 && cx.slice_syscalls >= self.slice_cap {
                return Ok(progressed);
            }
            // The embedder's time budget (`pump_for`) is spent: end the slice
            // with the task still runnable.
            if crate::vcpu::yield_due() {
                return Ok(progressed);
            }
        }
    }

    /// Service one guest exit against the current task (`self.cur`): dispatch a
    /// syscall, or turn a fault/halt into a zombie. Shared by the serial and
    /// SMP schedulers. Does NOT touch the vcpu's result register — the caller
    /// applies [`Serviced::SetRet`] — so the same logic works whether the vcpu
    /// lives on the main thread or is round-tripping through a worker.
    fn service(
        &self,
        cx: &mut ServiceCtx,
        exit: Exit,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Serviced {
        // What this step allocates is charged to the task's memory cgroup.
        mem.set_memcg(cx.cur.memcg);
        // Past `memory.high` with what it allocated in user mode (the pages its
        // own stores faulted in): Linux has the task sleep that off on the way
        // back from the fault, before it runs anything else — so before this
        // syscall. Pay it now and leave the syscall unanswered; it is issued
        // again once the task runs (the interpreter re-executes the `svc`, the
        // hardware backends re-deliver it). Otherwise a syscall that reads the
        // clock would read it before the penalty it owes.
        if matches!(exit, Exit::Syscall)
            && cx.cur.pending & (1 << (9 - 1)) == 0
            && mem.kernel_due()
            && let Some((pages, overage)) = mem.take_memcg_over_high(cx.cur.memcg)
            && let Some(delay) = memcg_high_delay(pages, overage)
        {
            cx.cur.high_delay_until = Some(poll::now_ns() + delay);
            cx.block = false;
            return Serviced::Resume;
        }
        pagecache::IoTask::enter(cx.cur.pid, cx.cur.memcg, mem);
        self.shm.attach_pool(mem);
        // Pages a mapped file lost (to a truncation, say) go before the space
        // runs on: from other processes' doing, and from this step's.
        mem.revalidate_files();
        let flow = self.service_exit(cx, exit, vcpu, mem);
        mem.revalidate_files();
        // Its I/O went past an `io.max`: it waits that out before going on.
        if let Some(until) = pagecache::IoTask::leave()
            && !matches!(flow, Serviced::Ended)
        {
            cx.cur.io_delay_until = Some(until);
        }
        // A memory cgroup refused memory the kernel needed for the task (a
        // buffer it wrote to, a page it copied): Linux's out-of-memory kill.
        // (Taken in any case: left by a task that ended, it was taken for the
        // next one's on this CPU.)
        if let Some(slot) = mem.take_memcg_oom()
            && !matches!(flow, Serviced::Ended)
            && self.memcg_oom(cx, slot)
        {
            // (Where it is — its call done, or waiting — with the kill
            // pending, when a snapshot of the failure is taken first.)
            if self.memcg_kill_waits(cx, None) {
                return Serviced::Blocked;
            }
            self.die_of_signal(cx, 9, mem); // SIGKILL
            return Serviced::Ended;
        }
        // Past `memory.high`, with nothing to reclaim: the task sleeps off
        // its overage on the way back to user space, as on Linux.
        if !matches!(flow, Serviced::Ended)
            && cx.cur.pending & (1 << (9 - 1)) == 0
            && let Some((pages, overage)) = mem.take_memcg_over_high(cx.cur.memcg)
            && let Some(delay) = memcg_high_delay(pages, overage)
        {
            cx.cur.high_delay_until = Some(poll::now_ns() + delay);
        }
        flow
    }

    fn service_exit(
        &self,
        cx: &mut ServiceCtx,
        exit: Exit,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Serviced {
        // Back in the kernel from user mode (not just continued out of a stop
        // in signal delivery): no call is on its way back any more.
        if !(matches!(exit, Exit::Interrupted) && cx.cur.signal_resume)
            && let Some(t) = cx.cur.ptrace.as_mut()
            && (t.ret_nr.take().is_some() | t.restart.take().is_some())
        {
            Self::ptrace_forget_if_idle(cx);
        }
        // An x86-64 Darwin task reads the time from its commpage.
        #[cfg(feature = "darwin")]
        if self.arch == Arch::X86_64 && cx.cur.darwin.is_some() {
            self.darwin_clock_x86(vcpu, mem);
        }
        match exit {
            Exit::Syscall => {
                // (Set while the call waited: this is it, issued again.)
                let waited = cx.cur.retry_pc.take().is_some();
                cx.cur.futex_asleep = false;
                cx.block = false;
                cx.exec_ok = false;
                cx.restartable = true; // syscalls are restartable unless they opt out
                cx.restart_syscall = false;
                cx.snapshot_hold = false;
                // A traced task: its tracer may stop it here, or already did
                // and left a different syscall number, or a result to return
                // instead of running the call (again).
                let (mut raw, mut done) = (vcpu.syscall_nr(), None);
                // A Darwin task's call, read its way: the Linux call it
                // amounts to (number and arguments), or its result already.
                #[cfg(feature = "darwin")]
                let darwin = if cx.cur.darwin.is_some() {
                    let call = self.darwin_enter(cx, vcpu, mem);
                    match call.linux {
                        Some((nr, _)) => raw = nr,
                        None => done = call.done,
                    }
                    Some(call)
                } else {
                    None
                };
                // `int $0x80` (or a fast 32-bit entry): the i386 table, in a
                // 64-bit task too. A tracer and seccomp see the i386 call
                // (its number, `%ebx`..`%ebp`, `AUDIT_ARCH_I386`); the
                // embedder's policy sees the x86-64 call it amounts to.
                cx.ia32 = vcpu.syscall_ia32();
                // An AArch32 `svc`: the ARM EABI table, `r7` the number,
                // `r0`-`r5` the arguments, `AUDIT_ARCH_ARM`.
                cx.arm32 = vcpu.syscall_aarch32();
                // The vDSO left a fast entry's sixth argument on the stack
                // (`__do_fast_syscall_32`), and `%ebp` holds it from here on,
                // as Linux's `regs->bp`: a tracer sees it there, and a restart
                // through the vDSO's `int $0x80` finds it there. A fault
                // reading it fails the call before anything sees it.
                if cx.ia32 && vcpu.syscall_fast32() {
                    match mem.read_u32(vcpu.sp()) {
                        Ok(v) => vcpu.set_reg(5, u64::from(v)),
                        Err(_) => done = Some(err(Errno::EFAULT)),
                    }
                }
                if cx.cur.ptrace.is_some() && done.is_none() {
                    match self.ptrace_syscall_enter(cx, vcpu, mem) {
                        Ok((nr, result)) => {
                            raw = nr.unwrap_or(raw);
                            done = result;
                        }
                        Err(flow) => return flow,
                    }
                }
                // The i386 call, as the tracer left it (`(int)orig_ax`).
                let mut ia32 = None;
                let mut regs32 = [0u64; 6];
                if cx.ia32 {
                    let nr32 = raw & 0xffff_ffff;
                    regs32 = vcpu.syscall_args();
                    let entry = crate::abi::arch::i386::entry(nr32);
                    if let Some(nr) = entry.nr64() {
                        ia32 = Some((nr32, entry));
                        raw = nr;
                    } else if done.is_none() {
                        self.note_unsupported("i386 syscall", nr32);
                        done = Some(err(Errno::ENOSYS));
                    }
                }
                let mut arm = None;
                if cx.arm32 {
                    let nr32 = raw & 0xffff_ffff;
                    regs32 = vcpu.syscall_args().map(|r| r & 0xffff_ffff);
                    let entry = crate::abi::arch::arm::entry(nr32);
                    if let Some(nr) = entry.nr64() {
                        arm = Some((nr32, entry));
                        raw = nr;
                    } else if done.is_none() {
                        self.note_unsupported("ARM syscall", nr32);
                        done = Some(err(Errno::ENOSYS));
                    }
                }
                let sys = arch::decode(self.arch, raw);
                let mut args = vcpu.syscall_args();
                if let Some((
                    _,
                    crate::abi::arch::i386::Entry::Call {
                        signed, args: how, ..
                    },
                )) = ia32
                {
                    args = crate::abi::arch::i386::widen(signed, how, regs32);
                }
                if let Some((
                    _,
                    crate::abi::arch::arm::Entry::Call {
                        signed, args: how, ..
                    },
                )) = arm
                {
                    args = crate::abi::arch::arm::widen(signed, how, regs32);
                }
                #[cfg(feature = "darwin")]
                if let Some((_, a)) = darwin.as_ref().and_then(|c| c.linux) {
                    args = a;
                }
                cx.cur.last_syscall = (raw, args, vcpu.sp(), vcpu.syscall_ip());
                cx.slice_syscalls = cx.slice_syscalls.saturating_add(1);
                // No lock is held here: `dispatch` acquires exactly the lock(s)
                // each handler needs (sh before vfs). This is what lets other
                // workers service their own syscalls concurrently (step B2).
                // seccomp filters see every syscall before it runs.
                // The embedder's policy comes first: nothing in the guest can
                // change it.
                let verdict = if done.is_some() {
                    done
                } else if self.policy.is_active()
                    && let Some(r) = self.policy_check(cx, raw, mem)
                {
                    Some(r)
                } else if cx.cur.seccomp.active() && Self::ptrace_seccomp_pending(cx) {
                    let ip = vcpu.syscall_ip();
                    let v = match (ia32, arm) {
                        // `syscall_get_arguments` of a compat task: the
                        // registers whole.
                        (Some((nr32, _)), _) => {
                            let a = [3, 1, 2, 6, 7, 5].map(|r| vcpu.reg(r));
                            self.seccomp_check_as(cx, sys, nr32, &a, ip, true, mem)
                        }
                        (_, Some((nr32, _))) => {
                            self.seccomp_check_as(cx, sys, nr32, &regs32, ip, true, mem)
                        }
                        _ => self.seccomp_check(cx, sys, raw, &args, ip, mem),
                    };
                    // `SECCOMP_RET_TRACE`: the tracer gets the call first.
                    if self.ptrace_seccomp_stop(cx, vcpu) {
                        return Serviced::Blocked;
                    }
                    v
                } else {
                    None
                };
                let t0 = stats::start();
                let mut ret = match (verdict, ia32, arm) {
                    (Some(r), _, _) => r,
                    (None, Some((_, entry)), _) => {
                        self.ia32_call(cx, entry, regs32, false, vcpu, mem)
                    }
                    (None, _, Some((_, entry))) => self.arm_call(cx, entry, regs32, vcpu, mem),
                    (None, _, _) => self.dispatch(cx, sys, raw, &args, vcpu, mem),
                };
                stats::syscall(raw, t0);
                // What the call changed in files something waits on.
                self.fsnotify_flush();
                // A sleep that `restart_syscall` resumes: the call to run again.
                if let Some(b) = cx.cur.restart_block.as_mut()
                    && b.call.is_none()
                {
                    b.call = Some(match arm {
                        Some((nr32, _)) => (nr32, true, regs32),
                        None => (raw, false, args),
                    });
                }
                // A syscall that wants to block but has a signal with a real
                // handler pending must not park — POSIX requires it to either
                // restart after the handler (`SA_RESTART`) or fail with `-EINTR`,
                // and the handler must run now. (A default-*terminate* signal is
                // handled by the `Zombie` check below, which wins over `block`;
                // `SIG_IGN`/default-ignored signals correctly leave it blocked.)
                // (A seccomp notification its supervisor has received, under a
                // `WAIT_KILLABLE_RECV` filter, waits on through all but a fatal
                // signal.)
                if cx.block && !cx.snapshot_hold && self.ptrace_interrupted(cx, sys) {
                    // A traced call: it ends with `-ERESTART*` (or `-EINTR`)
                    // for its tracer to see, and the delivery that follows
                    // decides (see `Kernel::syscall_restart`).
                    let done = std::mem::take(&mut cx.cur.io_progress);
                    ret = if done > 0 {
                        done as i64
                    } else if cx.yield_now {
                        // (A call only retried: see below.)
                        -signal::ERESTARTNOINTR
                    } else {
                        signal::interrupted_code(sys, cx.restartable)
                    };
                    cx.cur.futex_wait = None;
                    cx.cur.futex_waitv.clear();
                    cx.cur.futex_pi = false;
                    cx.cur.futex_woken = false;
                    self.abandon_fifo_wait(cx);
                } else if cx.block
                    && !cx.snapshot_hold
                    && !cx.cur.seccomp.killable_wait()
                    && let Some(sig) = self.first_handled_signal(cx)
                {
                    cx.block = false;
                    // A seccomp notification (or ADDFD) being waited on is
                    // dropped either way: a restart makes a fresh one.
                    seccomp::abandon(&mut cx.cur.seccomp);
                    // A write interrupted partway reports what it wrote,
                    // whatever the handler's flags: Linux restarts a write
                    // only when it moved nothing (`anon_pipe_write`,
                    // `unix_stream_sendmsg`: `-ERESTARTSYS` for no bytes).
                    // (Restarted, the handler's own writes took the count
                    // for theirs and skipped as much of their data.)
                    let done = std::mem::take(&mut cx.cur.io_progress);
                    // (A call that only waits for another CPU to let go of
                    // what it needs, to run again at once (`retry_busy`),
                    // isn't waiting for anything a signal could interrupt:
                    // it runs again after the handler whatever `SA_RESTART`
                    // says, as Linux's `-ERESTARTNOINTR` does. Such a call
                    // may be one that never fails with `EINTR`, like
                    // `waitpid(WNOHANG)`.)
                    if done == 0
                        && (cx.yield_now
                            || (cx.cur.handlers.get(sig).flags & SA_RESTART != 0 && cx.restartable))
                    {
                        // Re-run the `syscall` once the handler returns; the
                        // re-run re-establishes any wait bookkeeping (e.g. a
                        // futex's), so leave it in place.
                        cx.restart_syscall = true;
                    } else {
                        ret = if done > 0 {
                            done as i64
                        } else {
                            err(Errno::EINTR)
                        };
                        // Abandoning the syscall (not restarting): drop the
                        // futex-wait bookkeeping so a later FUTEX_WAKE on the
                        // old address can't spuriously flag this now-running
                        // task. (`wake_deadline` is cleared below since the
                        // syscall no longer blocks.)
                        cx.cur.futex_wait = None;
                        cx.cur.futex_waitv.clear();
                        cx.cur.futex_pi = false;
                        cx.cur.futex_woken = false;
                        self.abandon_fifo_wait(cx);
                    }
                }
                // `rt_sigsuspend` ends with `-ERESTARTNOHAND`, which is what a
                // tracer sees (an untraced task's handler never does).
                if sys == Sysno::RtSigsuspend
                    && ret == err(Errno::EINTR)
                    && cx.cur.ptrace.as_ref().is_some_and(|t| t.tracer != 0)
                {
                    ret = -signal::ERESTARTNOHAND;
                }
                // A traced task's tracer may stop it once more before the result
                // goes back (an event, the syscall-exit stop, a signal), and may
                // change the result.
                if cx.cur.ptrace.is_some()
                    && !cx.block
                    && !matches!(cx.cur.run, RunState::Zombie(_))
                    && let Some(flow) = self.ptrace_syscall_exit(cx, &mut ret, vcpu)
                {
                    return flow;
                }
                // Land the syscall's result in the vcpu *before* delivering any
                // pending signal: if this syscall is interrupted by a handler
                // (e.g. `sigsuspend` → `-EINTR`), the `rt_sigframe` must capture
                // the real result so `rt_sigreturn` restores it — otherwise the
                // interrupted syscall would resume with a stale return register.
                // Skipped when the task re-blocks (re-traps the same syscall), is
                // being restarted (RAX must keep the syscall number), or exec'd a
                // new image (resumes at its entry, no return value).
                if !cx.block && !cx.exec_ok && !cx.restart_syscall {
                    #[cfg(feature = "darwin")]
                    let linux = match &darwin {
                        Some(call) => {
                            self.darwin_leave(cx, call, ret, vcpu, mem);
                            false
                        }
                        None => true,
                    };
                    #[cfg(not(feature = "darwin"))]
                    let linux = true;
                    if linux {
                        vcpu.set_syscall_ret(ret as u64);
                    }
                    // A tracer moved where it returns to.
                    if let Some(t) = cx.cur.ptrace.as_mut() {
                        t.return_to(self.arch, vcpu);
                    }
                }
                // What a Darwin call queued (a reply, a notification), or
                // any call did that a Darwin process watches (a signal sent
                // to it), wakes its waiters.
                #[cfg(feature = "darwin")]
                self.darwin_flush_wakes();
                let delivered = if cx.block && (cx.snapshot_hold || cx.cur.seccomp.killable_wait())
                {
                    self.deliver_fatal_signals(cx, vcpu, mem)
                } else {
                    self.deliver_pending_signals(cx, vcpu, mem)
                };
                // Flush the running vcpu's TLB if the page tables were edited in
                // place — so it can't keep serving a stale entry for a now-
                // unmapped, re-protected, or CoW-replaced page. This MUST run
                // AFTER `deliver_pending_signals`, not before: delivering a signal
                // writes the handler's `rt_sigframe` onto the guest stack, which
                // privatizes a copy-on-write-shared stack page (a fresh frame,
                // remapped). Flushing before delivery would miss that, and the
                // handler would then run with a stale TLB entry pointing at the
                // old (still-shared) frame — corrupting memory shared with a
                // concurrent sibling thread or a not-yet-exec'd forked child (only
                // visible under SMP, where such a sibling runs at the same time).
                // No-op for the interpreter (no TLB).
                if mem.take_tlb_dirty() {
                    vcpu.flush_tlb();
                }
                // A syscall that returns (didn't re-block) has consumed any
                // timed-wait deadline it set; the next blocking syscall starts
                // a fresh one.
                if !cx.block {
                    cx.cur.wake_deadline = None;
                    cx.cur.cpu_sleep = None;
                    cx.cur.futex_asleep = false;
                    cx.cur.seccomp.syscall_done();
                    // Back from a wait, or asking the kernel the time: the
                    // clocks its vDSO reads are brought up to the kernel's
                    // (they run at the counter's nominal rate, the host's
                    // clock doesn't), so a wait timed here isn't shorter by
                    // the task's own clock, and the time doesn't go back
                    // from this call to the vDSO's next.
                    if waited
                        || matches!(sys, Sysno::ClockGettime | Sysno::Gettimeofday | Sysno::Time)
                    {
                        mem.resync_vdso(vcpu, self.mono.offset_ns());
                    }
                }
                self.watch_code(vcpu, mem, sys);
                // A tracer single-stepping out of a stop inside this syscall:
                // the step starts now that it has returned.
                if !cx.block
                    && cx.cur.run == RunState::Running
                    && cx
                        .cur
                        .ptrace
                        .as_mut()
                        .is_some_and(|t| t.take_step_at_return())
                {
                    vcpu.set_single_step(true);
                }
                if let RunState::Zombie(_) = cx.cur.run {
                    Serviced::Ended
                } else if cx.block {
                    cx.cur.retry_pc = Some(match self.arch {
                        Arch::X86_64 => vcpu.syscall_ip().wrapping_sub(2),
                        Arch::Aarch64 => vcpu.pc(),
                    });
                    Serviced::Blocked
                } else if cx.exec_ok {
                    Serviced::Resume // resume the new image at its entry
                } else if delivered {
                    // A handler was set up (pc/sp/regs redirected, and the return
                    // value already written above so its sigframe captured it):
                    // resume into the handler rather than re-applying the ret.
                    Serviced::Resume
                } else {
                    Serviced::SetRet
                }
            }
            Exit::Interrupted => {
                // Between two guest instructions: deliver what is pending, as
                // Linux does on every return to user mode, so a signal reaches
                // a loop that makes no syscalls (an `alarm()`-bounded
                // benchmark, Go's SIGURG preemption). Nothing is restarted
                // here — clear the flag a previous syscall may have left.
                // (Or the task was just continued out of a stop in signal
                // delivery: its vcpu is still where that delivery was.)
                let resumed = std::mem::take(&mut cx.cur.signal_resume);
                if (cx.cur.pending & !cx.cur.blocked != 0 || Self::ptrace_wants_boundary(&cx.cur))
                    && (resumed || vcpu.async_signal_boundary())
                {
                    // At a rewound call the signal must interrupt the wait.
                    // Running its handler here would consume it and issue the
                    // call anew, losing EINTR, time remaining or partial I/O.
                    if !resumed
                        && cx.cur.retry_pc == Some(vcpu.pc())
                        && self.first_handled_signal(cx).is_some()
                    {
                        return Serviced::Resume;
                    }
                    cx.restart_syscall = false;
                    cx.block = false;
                    // `PTRACE_INTERRUPT` of a task computing in user mode.
                    if self.ptrace_interrupt_user(cx, vcpu) {
                        return Serviced::Blocked;
                    }
                    cx.snapshot_hold = false;
                    self.deliver_pending_signals(cx, vcpu, mem);
                    if mem.take_tlb_dirty() {
                        vcpu.flush_tlb();
                    }
                    if let RunState::Zombie(_) = cx.cur.run {
                        return Serviced::Ended;
                    }
                    // (Or its death by one of them waits for a snapshot: off
                    // the CPU, to come back here before it runs anything.)
                    if matches!(cx.cur.run, RunState::Stopped(_) | RunState::Traced)
                        || cx.snapshot_hold
                    {
                        return Serviced::Blocked;
                    }
                }
                Serviced::Resume
            }
            Exit::MemFault { addr, write } => {
                // A fault on a mapped-but-unbacked page is demand paging: mint the
                // frame and re-run the access (the software mirror of a hardware
                // MMU faulting in a lazily-committed page). Anonymous reservations
                // and freshly-`mmap`ped ranges are backed here on first touch.
                // Each of these resolutions edits this address space's page tables
                // in place (from the host, behind the running vcpu), so the vcpu's
                // TLB is flushed before it retries — otherwise a stale
                // write-protected (copy-on-write) entry would keep faulting or a
                // stale mapping would be used. `flush_tlb` is a no-op for the
                // interpreter (no TLB) and a not-present demand fault leaves no
                // stale entry, but flushing uniformly keeps the seam simple.
                //
                // A write fault on a copy-on-write page is resolved by
                // privatizing the page and re-running the instruction (the vcpu
                // left PC on the faulting store). Anything else — a read fault, a
                // write to read-only/unmapped memory, or an already-private page
                // — is a genuine segfault. This is the software mirror of a
                // hardware MMU's page-fault-driven COW.
                // Whether the pool runs dry resolving this fault (and not
                // before: an `mmap` refused for want of frames got ENOMEM).
                let _ = mem.take_exhausted();
                let t0 = stats::start();
                let file = mem.file_fault(addr);
                if file == crate::vcpu::FileFault::Bus {
                    // Past the end of a mapped file.
                    let fault = signal::Fault::bus(self.arch, addr, write, addr == vcpu.pc());
                    if self.deliver_fault_signal(cx, fault, vcpu, mem) {
                        return Serviced::Resume;
                    }
                    if self.fault_snapshot_wanted(cx, &fault, vcpu.pc()) {
                        return Serviced::Blocked;
                    }
                    self.die_of_signal(cx, 7, mem); // SIGBUS
                    return Serviced::Ended;
                }
                // (Or the page is fine by now: a sibling thread backed it, or
                // made it accessible, between this fault and its handling —
                // under SMP the address space's lock isn't held across both.
                // As on Linux, the access is just run again.)
                let resolved = if file == crate::vcpu::FileFault::Resolved {
                    // A store into a private file mapping (a dynamic linker
                    // relocating a library's data) would fault again at once
                    // on the page just mapped read-only: give it its copy now.
                    if write {
                        mem.cow_fault(addr, true);
                    }
                    Some(stats::Event::FaultFile)
                } else if mem.demand_fault_for(addr, write) {
                    Some(stats::Event::FaultDemand)
                } else if mem.cow_fault(addr, write) {
                    Some(stats::Event::FaultCow)
                } else if mem.access_allowed(addr, write, addr == vcpu.pc()) {
                    Some(stats::Event::FaultOther)
                } else {
                    None
                };
                if let Some(how) = resolved {
                    stats::event(how, t0);
                    vcpu.flush_tlb();
                    Serviced::Resume
                } else if self.grow_stack(cx, addr, mem) {
                    // A fault in the reserved stack region grows it (VM_GROWSDOWN)
                    // and re-runs the faulting instruction.
                    stats::event(stats::Event::FaultOther, t0);
                    vcpu.flush_tlb();
                    Serviced::Resume
                } else if let Some(slot) = mem.take_memcg_oom() {
                    // The page couldn't be had because the task's memory cgroup
                    // is at its `memory.max`: an out-of-memory kill, not a
                    // segfault. If the victim is another task, this one tries
                    // again once that has gone.
                    if !self.memcg_oom(cx, slot) {
                        Serviced::Resume
                    } else if self.memcg_kill_waits(cx, Some((addr, vcpu.pc()))) {
                        // (On the instruction that needed the page.)
                        Serviced::Blocked
                    } else {
                        self.die_of_signal(cx, 9, mem); // SIGKILL
                        Serviced::Ended
                    }
                } else if mem.take_exhausted() {
                    // The guest's RAM is used up: Linux's out-of-memory kill
                    // (of the task asking, as with `oom_kill_allocating_task`),
                    // not a segfault the program would be blamed for.
                    if self.fault_snapshot_wanted(cx, &signal::Fault::oom(addr), vcpu.pc()) {
                        return Serviced::Blocked;
                    }
                    self.oom_kill_for_fault(cx, addr, mem);
                    Serviced::Ended
                } else if vcpu.shadow_stale(mem, addr) {
                    // SMP/KVM only: a sibling mapped or re-protected this page
                    // (serviced here on the main thread) while this vcpu was mid
                    // run with shadow page tables synced at its last dispatch, so
                    // its hardware walk faulted on a page that is in fact
                    // accessible. Re-dispatch reconciles the tables and re-runs
                    // the faulting instruction. Never true for the interpreter or
                    // the serial path, which are always coherent with `mem`.
                    Serviced::Resume
                } else if let Some(s) = {
                    // A tracee stops for its tracer first.
                    let fault = signal::Fault::segv(
                        self.arch,
                        addr,
                        write,
                        mem.page_prot(addr).is_some(),
                        addr == vcpu.pc(),
                    );
                    self.ptrace_fault(cx, &fault, vcpu, mem)
                } {
                    s
                } else if self.deliver_fault_signal(
                    cx,
                    signal::Fault::segv(
                        self.arch,
                        addr,
                        write,
                        mem.page_prot(addr).is_some(),
                        addr == vcpu.pc(),
                    ),
                    vcpu,
                    mem,
                ) {
                    // The guest caught it (JIT trap handler): run the handler.
                    Serviced::Resume
                } else if self.fault_snapshot_wanted(
                    cx,
                    &signal::Fault::segv(
                        self.arch,
                        addr,
                        write,
                        mem.page_prot(addr).is_some(),
                        addr == vcpu.pc(),
                    ),
                    vcpu.pc(),
                ) {
                    Serviced::Blocked
                } else {
                    let what = format!(
                        "memory fault at {addr:#x} (write={write}, pc={:#x})",
                        vcpu.pc()
                    );
                    self.report_fault(cx, SIGSEGV as u32, what, vcpu, mem);
                    self.die_of_signal(cx, SIGSEGV as u32, mem);
                    Serviced::Ended
                }
            }
            Exit::IllegalInstruction { pc } => {
                // Dump the raw bytes at the fault so an interpreter decode gap
                // is identifiable from the report alone (the pc is under a
                // load bias for PIEs/`ld-musl`, so it can't be looked up in
                // the on-disk ELF directly).
                let fault = signal::Fault::ill(self.arch, pc);
                if let Some(s) = self.ptrace_fault(cx, &fault, vcpu, mem) {
                    return s;
                }
                if self.deliver_fault_signal(cx, fault, vcpu, mem) {
                    return Serviced::Resume; // guest's SIGILL handler (JIT trap)
                }
                if self.fault_snapshot_wanted(cx, &fault, pc) {
                    return Serviced::Blocked;
                }
                let bytes = mem.read_vec(pc, 16).unwrap_or_default();
                let hex: Vec<String> = bytes.iter().map(|b| format!("{b:02x}")).collect();
                let what = format!("illegal instruction at {pc:#x} [{}]", hex.join(" "));
                self.report_fault(cx, SIGILL as u32, what, vcpu, mem);
                self.die_of_signal(cx, SIGILL as u32, mem);
                Serviced::Ended
            }
            Exit::PacFail { pc, key } => {
                // A pointer's authentication failed: Linux's SIGILL, Darwin's
                // SIGBUS (`signal::Fault::pac_fail`).
                #[cfg(feature = "darwin")]
                let darwin = cx.cur.darwin.is_some();
                #[cfg(not(feature = "darwin"))]
                let darwin = false;
                let fault = signal::Fault::pac_fail(darwin, pc, key as u64);
                if let Some(s) = self.ptrace_fault(cx, &fault, vcpu, mem) {
                    return s;
                }
                if self.deliver_fault_signal(cx, fault, vcpu, mem) {
                    return Serviced::Resume;
                }
                if self.fault_snapshot_wanted(cx, &fault, pc) {
                    return Serviced::Blocked;
                }
                let what = format!("pointer authentication failure ({key:?} key) at {pc:#x}");
                self.report_fault(cx, fault.sig as u32, what, vcpu, mem);
                self.die_of_signal(cx, fault.sig as u32, mem);
                Serviced::Ended
            }
            Exit::ArithmeticFault { pc, code, vector } => {
                let fault = signal::Fault::fpe(pc, code, vector);
                if let Some(s) = self.ptrace_fault(cx, &fault, vcpu, mem) {
                    return s;
                }
                if self.deliver_fault_signal(cx, fault, vcpu, mem) {
                    return Serviced::Resume;
                }
                if self.fault_snapshot_wanted(cx, &fault, pc) {
                    return Serviced::Blocked;
                }
                let what =
                    format!("arithmetic exception (vector {vector}, si_code {code}) at {pc:#x}");
                self.report_fault(cx, SIGFPE as u32, what, vcpu, mem);
                self.die_of_signal(cx, SIGFPE as u32, mem);
                Serviced::Ended
            }
            Exit::ProtectionFault { pc } => {
                let fault = signal::Fault::gp();
                if let Some(s) = self.ptrace_fault(cx, &fault, vcpu, mem) {
                    return s;
                }
                if self.deliver_fault_signal(cx, fault, vcpu, mem) {
                    return Serviced::Resume;
                }
                // (`si_addr` is 0 for a general protection fault.)
                if self.fault_snapshot_wanted(cx, &fault, pc) {
                    return Serviced::Blocked;
                }
                let what = format!("general protection fault at {pc:#x}");
                self.report_fault(cx, SIGSEGV as u32, what, vcpu, mem);
                self.die_of_signal(cx, SIGSEGV as u32, mem);
                Serviced::Ended
            }
            Exit::Breakpoint { pc, code } => {
                // `BRK`/`int3`: SIGTRAP (a debugger-less process dies of it with
                // a core, like Linux; a guest handler — Go, sanitizers — runs).
                let fault = signal::Fault::brk(self.arch, pc, code);
                if let Some(s) = self.ptrace_fault(cx, &fault, vcpu, mem) {
                    return s;
                }
                if self.deliver_fault_signal(cx, fault, vcpu, mem) {
                    return Serviced::Resume;
                }
                // A snapshot of the process as it fails has the thread on
                // the instruction that trapped, to run it (and die of it)
                // again, there and restored. x86 leaves the pc past its
                // `int3`: it's put back on it for that.
                if let Some(at) = self.trapped_at(pc, code, mem)
                    && self.fault_snapshot_wanted(cx, &fault, at)
                {
                    vcpu.set_pc(at);
                    return Serviced::Blocked;
                }
                let what = format!("breakpoint trap at {pc:#x}");
                self.report_fault(cx, SIGTRAP as u32, what, vcpu, mem);
                self.die_of_signal(cx, SIGTRAP as u32, mem);
                Serviced::Ended
            }
            Exit::DebugTrap { pc, dr6 } => {
                // A single step or a debug-register hit: SIGTRAP, as above,
                // and a debugger sees why in the virtual `DR6`.
                let dr6 = cx
                    .cur
                    .debugregs
                    .get_or_insert_with(Default::default)
                    .trap(dr6);
                let fault = signal::Fault::debug_trap(pc, dr6);
                if let Some(s) = self.ptrace_fault(cx, &fault, vcpu, mem) {
                    return s;
                }
                if self.deliver_fault_signal(cx, fault, vcpu, mem) {
                    return Serviced::Resume;
                }
                let what = format!("debug trap at {pc:#x}");
                self.report_fault(cx, SIGTRAP as u32, what, vcpu, mem);
                self.die_of_signal(cx, SIGTRAP as u32, mem);
                Serviced::Ended
            }
            Exit::Misaligned { addr, write } => {
                let fault = signal::Fault::misaligned(self.arch, addr, write, vcpu.pc(), vcpu.sp());
                if let Some(s) = self.ptrace_fault(cx, &fault, vcpu, mem) {
                    return s;
                }
                if self.deliver_fault_signal(cx, fault, vcpu, mem) {
                    return Serviced::Resume;
                }
                if self.fault_snapshot_wanted(cx, &fault, vcpu.pc()) {
                    return Serviced::Blocked;
                }
                let what = format!(
                    "alignment fault at {addr:#x} (write={write}, pc={:#x})",
                    vcpu.pc()
                );
                self.report_fault(cx, SIGBUS as u32, what, vcpu, mem);
                self.die_of_signal(cx, SIGBUS as u32, mem);
                Serviced::Ended
            }
            Exit::Halt => {
                cx.cur.run = RunState::Zombie(ExitCause::Exited(0));
                Serviced::Ended
            }
        }
    }

    /// SMP scheduler: a pool of `ncpus` host worker threads run guest compute
    /// **and service their own syscalls in place**. Each worker runs its vcpu to
    /// an exit, then — under a single global "big kernel lock" — services that
    /// exit ([`run_slice_smp`] → [`Kernel::smp_service_step`]) and, while the
    /// task stays runnable, keeps running the *same* vcpu on the same thread.
    /// The scheduler main loop only dispatches slices to their home worker and,
    /// when a slice ends, parks/reaps/re-dispatches the task.
    ///
    /// # The lock model
    /// The whole `Kernel` (mounts, pipes, process table, scheduler bookkeeping)
    /// sits behind one `Mutex` — the *kernel lock*, held only while servicing a
    /// syscall or making a scheduling decision. Because exactly one thread holds
    /// it at a time, at most one syscall is serviced at once: big-kernel-lock
    /// semantics are preserved, so global kernel state is never touched
    /// concurrently and stays race-free. Guest compute runs with the kernel lock
    /// **not** held (KVM runs with *no* lock; the interpreter holds only the
    /// per-space memory lock), so vCPUs still execute in parallel.
    ///
    /// Two lock classes, always taken **memory lock → kernel lock** (never the
    /// reverse — see [`run_slice_smp`]): the per-space `Arc<Mutex<GuestMemory>>`
    /// and the kernel lock. The scheduler main loop only ever takes the kernel
    /// lock; servicing takes the memory lock first, then the kernel lock; a
    /// locked interpreter run and a KVM reconcile take the memory lock alone.
    /// The kernel lock is therefore always the last lock acquired, so no worker
    /// blocks on the memory lock while holding the kernel lock, and there is no
    /// lock cycle.
    ///
    /// vcpu→thread affinity (task `i` always runs on worker `i % nworkers`) is
    /// kept from the previous design: KVM penalizes running a vcpu from a
    /// rotating set of threads (a vcpu-migration cost measured at ~27 ms vs
    /// ~2 µs same-thread), so a task's vcpu returns to its home worker across
    /// slices. In-place servicing makes that automatic within a slice.
    #[allow(clippy::too_many_lines)] // the worker pool + scheduler loop reads best as one unit
    fn schedule_smp(&self) -> Result<i32, VcpuError> {
        self.snap.set_running(true);
        let r = self.schedule_smp_pool();
        self.snap.set_running(false);
        r
    }

    fn schedule_smp_pool(&self) -> Result<i32, VcpuError> {
        // Work handed to a worker: run a slice for the task in this slot (by
        // its serial) with this vcpu on this address space, handed out at
        // this count of the scheduler's calls home (`Kernel::homeward`), as
        // its turn among the tasks of the space if they take turns (see
        // [`Turn`]). `Stop` drains the pool at shutdown.
        enum Work {
            Run(
                usize,
                u64,
                Box<dyn Vcpu>,
                Arc<Mutex<GuestMemory>>,
                u64,
                Option<Arc<Turn>>,
            ),
            Stop,
        }
        // What a worker hands back: its slice's end, or that it panicked
        // running the slot's slice (and lost the vcpu).
        // `Resize`: the embedder changed the CPUs online (see
        // [`crate::resources`]). `Woke`: a task running on some CPU woke
        // others (see [`SchedPoke`]).
        enum Done {
            Slice(usize, Box<dyn Vcpu>, SliceOutcome),
            Panicked(usize),
            Resize,
            Woke,
        }

        // The CPUs online now, of the most there can be. A worker thread is
        // started for a CPU the first time it's online, and stays (idle while
        // its CPU is offline) until the run ends.
        let max_workers = self.resources.max_cpus();
        let mut nworkers = self.resources.cpus();
        let mut resized = self.resources.generation();
        // `slice_cap` is fixed for the run; snapshot it so workers need no lock
        // to read it.
        let slice_cap = self.slice_cap;
        // One queue per worker (home affinity, see the doc comment).
        let queues: Vec<Arc<(Mutex<VecDeque<Work>>, Condvar)>> = (0..max_workers)
            .map(|_| Arc::new((Mutex::new(VecDeque::new()), Condvar::new())))
            .collect();
        let (done_tx, done_rx) = mpsc::channel::<Done>();
        // What the first thread to panic said, for the run's error: the
        // panics that follow are mostly others finding the locks it held
        // poisoned.
        let first_panic = std::sync::OnceLock::<String>::new();

        // Share `&Kernel` across the workers; each services its own guest's
        // syscall in place under the coarse kernel lock (`self.shared`, the "big
        // kernel lock"). `Kernel: Sync` (asserted above) makes the shared borrow
        // sound; `thread::scope` joins every worker before the borrow of `self`
        // ends. This is the behavior-preserving replacement for the former
        // `Mutex<&mut Kernel>` — still exactly one lock, still one syscall at a
        // time — dropped so the `&mut Kernel` requirement is gone.
        let kernel: &Kernel = self;

        std::thread::scope(|scope| {
            let spawn_worker = |w: usize| {
                let q = Arc::clone(&queues[w]);
                let out = done_tx.clone();
                let first_panic = &first_panic;
                scope.spawn(move || {
                    loop {
                        let work = {
                            let (lock, cv) = &*q;
                            let mut g = lock.lock().unwrap_or_else(PoisonError::into_inner);
                            loop {
                                if let Some(w) = g.pop_front() {
                                    break w;
                                }
                                g = cv.wait(g).unwrap_or_else(PoisonError::into_inner);
                            }
                        };
                        match work {
                            Work::Stop => break,
                            Work::Run(id, serial, vcpu, space, homeward, turn) => {
                                // A panic here ends the run with an error
                                // rather than this thread: the scheduler still
                                // hears of the slice, so it never waits for
                                // it forever (issue #31).
                                let ran = std::panic::catch_unwind(AssertUnwindSafe(|| {
                                    let mut done = run_slice_smp(
                                        kernel,
                                        slice_cap,
                                        id,
                                        serial,
                                        vcpu,
                                        &space,
                                        homeward,
                                        turn.as_deref(),
                                    );
                                    // Back to the scheduler, maybe to another
                                    // worker next: its registers come home first.
                                    done.1.detach();
                                    done
                                }));
                                let done = match ran {
                                    Ok((i, vcpu, outcome)) => Done::Slice(i, vcpu, outcome),
                                    Err(payload) => {
                                        let _ = first_panic.set(panic_text(payload.as_ref()));
                                        kernel.cpu_failed.store(true, Ordering::Relaxed);
                                        Done::Panicked(id)
                                    }
                                };
                                if out.send(done).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                });
            };
            let mut spawned = 0;
            while spawned < nworkers {
                spawn_worker(spawned);
                spawned += 1;
            }
            // A change of the CPUs online wakes the scheduler up below.
            let wake = std::sync::Mutex::new(done_tx.clone());
            self.resources.set_wake(Some(Box::new(move || {
                let _ = wake
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .send(Done::Resize);
            })));

            // So does a task that woke others while it goes on running.
            let woke = std::sync::Mutex::new(done_tx.clone());
            self.sched_poke.set(Some(Box::new(move || {
                let _ = woke
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .send(Done::Woke);
            })));

            // Route a run to its worker (see `ProcInfo::home_cpu`).
            let push_run = |w: usize, i: usize, serial: u64, vcpu, space, turn| {
                let homeward = self.homeward.load(Ordering::SeqCst);
                let (lock, cv) = &*queues[w];
                lock.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push_back(Work::Run(i, serial, vcpu, space, homeward, turn));
                cv.notify_one();
            };
            // The turn of each address space whose tasks take turns, by the
            // space's place in [`Shared::spaces`] (a place taken again by a
            // later space is that one's then: nobody is left of the first).
            let mut turns: BTreeMap<usize, Arc<Turn>> = BTreeMap::new();
            // The workers running a slice now. One at a time each, so the
            // tasks that share a CPU are picked by virtual runtime, not
            // queued in turn.
            let mut busy = vec![false; max_workers];

            // A task that blocked records the progress epoch at which it did; it
            // is not re-dispatched until the epoch advances (some other slice
            // made real progress that might satisfy its wait) — avoiding a busy
            // spin. `stalled` guards the deadlock/timer path: it is cleared by
            // any real progress and set once we force a no-timer retry round, so
            // a genuinely deadlocked machine is detected after exactly one
            // fruitless retry instead of spinning or erroring prematurely.
            let mut blocked_at: BTreeMap<usize, u64> = BTreeMap::new();
            // When each blocked task last looked at what it waits for. One
            // asleep on a futex is woken by name (`FUTEX_WAKE` unparks its
            // waiters), so it doesn't look again at every bit of progress
            // the others make, only at the serial scheduler's interval
            // (see `RECHECK_NS`), for the wake that got past it. Looking
            // each time, a runtime's idle threads (a garbage collector's, a
            // thread pool's) re-ran their waits millions of times over
            // while a few others worked, taking a CPU and their process's
            // memory lock each time: more CPUs made such a program slower.
            let mut looked_at: BTreeMap<usize, u128> = BTreeMap::new();
            // The task (by serial) each in-flight run of a slot is for, its
            // worker, and the epoch and wake count it was dispatched at. A
            // slot has one run in flight at most (a reaped task's slot waits
            // for its last run to come back before a new task's goes).
            let mut dispatched: BTreeMap<usize, Dispatched> = BTreeMap::new();
            let mut epoch: u64 = 0;
            // [`Shared::wakes`] as last counted toward `epoch`.
            let mut wakes_seen: u64 = 0;
            let mut inflight = 0usize;
            let mut stalled = false;
            // The scheduler itself panicking (say on a kernel lock a worker's
            // panic poisoned) ends the run with an error too, after the
            // workers are stopped below: unwinding out of the scope instead
            // would wait forever on the idle ones to finish.
            let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
                loop {
                    self.run_services();
                    // The embedder changed the CPUs online: start the workers
                    // of new ones, and send the tasks running on those gone
                    // offline back here, to go on where they're online.
                    if self.resources.generation() != resized {
                        resized = self.resources.generation();
                        nworkers = self.resources.cpus().clamp(1, max_workers);
                        while spawned < nworkers {
                            spawn_worker(spawned);
                            spawned += 1;
                        }
                        self.homeward.fetch_add(1, Ordering::SeqCst);
                        for d in dispatched.values().filter(|d| d.worker >= nworkers) {
                            d.kick.kick();
                        }
                        self.offline_affinity(nworkers);
                        epoch += 1;
                        stalled = false;
                    }
                    // A snapshot is wanted: dispatch nothing more, call the
                    // runs that are out home, and take it once all are.
                    let mut quiescing = self.snap.pending();
                    if quiescing {
                        self.homeward.fetch_add(1, Ordering::SeqCst);
                        for d in dispatched.values() {
                            d.kick.kick();
                        }
                        if inflight == 0 {
                            if self.serve_snapshot_request() {
                                break Err(VcpuError::Stopped);
                            }
                            // Every task is home, maybe rewound: run them again.
                            blocked_at.clear();
                            epoch += 1;
                            stalled = false;
                            if !self.snap.pending() {
                                continue;
                            }
                            // A snapshot may have been requeued because a vCPU
                            // was inside a backend trampoline. Give it a slice
                            // to get out before retrying, as in the serial loop.
                            quiescing = false;
                        }
                    }
                    // Fill idle workers with runnable tasks (kernel lock held only
                    // for the dispatch decision, not while awaiting results).
                    let dispatch = {
                        let mut sh = self.shared.lock().unwrap();
                        self.enforce_time_limits(&mut sh);
                        if let Some(code) = sh.pid1_code() {
                            break Ok(code);
                        }
                        self.rebalance_cpu_weights(&mut sh);
                        let mut batch = Vec::new();
                        let now = poll::now_ns();
                        // With nothing else running nothing is saved by
                        // letting a futex waiter sleep on, and the stall
                        // handling below wants every task's word on whether
                        // it can go on: then they look too.
                        let mut everyone = false;
                        while !quiescing && inflight + batch.len() < nworkers {
                            let idle = |i: usize, p: &ProcInfo| {
                                !busy[p.home_cpu(i, nworkers)]
                                    && !dispatched.contains_key(&i)
                                    && (everyone
                                        || !p.asleep_on_futex(now)
                                        || looked_at
                                            .get(&i)
                                            .is_none_or(|&t| now.saturating_sub(t) >= RECHECK_NS))
                            };
                            let Some(i) = sh.pick_smp_runnable(&blocked_at, epoch, nworkers, &idle)
                            else {
                                if !everyone && inflight + batch.len() == 0 {
                                    everyone = true;
                                    continue;
                                }
                                break;
                            };
                            let mm = sh.procs[i].as_ref().unwrap().info.mm;
                            let space = Arc::clone(&sh.spaces[mm]);
                            let wakes = sh.wakes;
                            let p = sh.procs[i].as_mut().unwrap();
                            let w = p.info.home_cpu(i, nworkers);
                            p.info.cpu = w as u16;
                            busy[w] = true;
                            dispatched.insert(
                                i,
                                Dispatched {
                                    serial: p.info.serial,
                                    worker: w,
                                    epoch,
                                    wakes,
                                    kick: Kicker::default(),
                                },
                            );
                            let vcpu = p.vcpu.take().unwrap();
                            p.info.kick = Kicker(vcpu.kicker());
                            if let Some(d) = dispatched.get_mut(&i) {
                                d.kick = p.info.kick.clone();
                            }
                            // On a vcpu that holds its space's lock for a
                            // whole run, the slice is its turn among the
                            // space's tasks.
                            let turn = vcpu
                                .needs_locked_run()
                                .then(|| Arc::clone(turns.entry(mm).or_default()));
                            batch.push((w, i, p.info.serial, vcpu, space, turn));
                        }
                        batch
                    };
                    for (w, i, serial, vcpu, space, turn) in dispatch {
                        push_run(w, i, serial, vcpu, space, turn);
                        inflight += 1;
                    }

                    if inflight == 0 {
                        // Nothing runnable and nothing in flight. Decide under the
                        // kernel lock, mirroring the serial scheduler's stall logic.
                        let action = {
                            let sh = self.shared.lock().unwrap();
                            if !sh.any_running() {
                                break Ok(sh.pid1_code().unwrap_or(0));
                            }
                            // A pending timed wait (poll/epoll timeout, setTimeout)
                            // isn't a deadlock — it just needs the wall clock to
                            // advance. Sleep to the earliest deadline, then force a
                            // retry so the waiter re-checks its now-passed deadline.
                            if let Some(dl) = sh.earliest_deadline() {
                                StallAction::SleepUntil(dl)
                            } else if self.host_io_pending() {
                                // A live host connection may still deliver data
                                // asynchronously (an in-flight HTTP response, a GPU
                                // event a task waits on). There
                                // is no host-side wakeup into this cooperative loop,
                                // so poll for it — a short sleep, then a retry round
                                // that re-checks socket readiness — rather than
                                // mistaking the wait for a deadlock.
                                StallAction::SleepUntil(poll::now_ns() + self.stall_sleep_cap())
                            } else if !stalled || self.host_out.take_writable_event() {
                                // No timer: catch a lost futex wake / a child that
                                // became a zombie with one forced retry round before
                                // declaring deadlock.
                                StallAction::Retry
                            } else {
                                StallAction::Deadlock
                            }
                        };
                        match action {
                            StallAction::SleepUntil(dl) => {
                                let now = poll::now_ns();
                                if dl > now {
                                    // Short enough that a VM-wide time limit still
                                    // fires, and that live host I/O is re-checked.
                                    let ns = (dl - now).min(self.stall_sleep_cap()) as u64;
                                    self.idle_sleep(ns);
                                }
                                stalled = false;
                                epoch += 1;
                            }
                            StallAction::Retry => {
                                stalled = true;
                                epoch += 1;
                            }
                            StallAction::Deadlock => {
                                if self.wait_for_wall_limit() {
                                    epoch += 1;
                                    continue;
                                }
                                break Err(VcpuError::Backend(
                                    "deadlock: every task is blocked".into(),
                                ));
                            }
                        }
                        continue;
                    }

                    // Await one slice result (kernel lock released while we wait, so
                    // other workers keep servicing). Not for longer than the
                    // VM's time limits allow: with every CPU out on a task
                    // that never comes back by itself (computing, on a vcpu
                    // with no quantum) nothing looked at them again, and the
                    // guest outran its wall-time limit for good. The runs
                    // still out are then called home, for the SIGKILL of a
                    // limit that passed and to be charged the CPU time they
                    // used.
                    let done = match self.limit_wait() {
                        None => done_rx.recv().ok(),
                        Some((wait, cpu_limited)) => match done_rx.recv_timeout(wait) {
                            Ok(done) => Some(done),
                            Err(mpsc::RecvTimeoutError::Disconnected) => None,
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                self.enforce_time_limits(&mut self.shared.lock().unwrap());
                                if cpu_limited || self.time_limit_reached() {
                                    // (Home, not on with its slice: a
                                    // thread called out of the guest for
                                    // another's change of a mapping at
                                    // the same moment takes the one kick
                                    // for that otherwise.)
                                    self.homeward.fetch_add(1, Ordering::SeqCst);
                                    for d in dispatched.values() {
                                        d.kick.kick();
                                    }
                                }
                                continue;
                            }
                        },
                    };
                    let Some(done) = done else {
                        break Err(VcpuError::Backend("the CPU threads are gone".into()));
                    };
                    let (i, vcpu, out) = match done {
                        Done::Slice(i, vcpu, out) => (i, vcpu, out),
                        Done::Panicked(i) => {
                            inflight -= 1;
                            if let Some(d) = dispatched.remove(&i) {
                                busy[d.worker] = false;
                            }
                            break Err(VcpuError::Backend("a CPU thread panicked".into()));
                        }
                        Done::Resize => continue,
                        Done::Woke => {
                            self.sched_poke.seen();
                            let wakes = self.shared.lock().unwrap().wakes;
                            if wakes != wakes_seen {
                                wakes_seen = wakes;
                                epoch += 1;
                                stalled = false;
                            }
                            continue;
                        }
                    };
                    inflight -= 1;
                    let mut sh = self.shared.lock().unwrap();
                    let run = dispatched.remove(&i);
                    if let Some(d) = &run {
                        busy[d.worker] = false;
                    }
                    let ran = run.as_ref().map(|d| d.serial);
                    // A wake (`unpark_all`) from any task since the last result
                    // is progress, even if the task that woke blocked again.
                    if sh.wakes != wakes_seen {
                        wakes_seen = sh.wakes;
                        epoch += 1;
                        stalled = false;
                    }
                    // The task this ran for exited and was reaped while the result was
                    // on its way, and the slot may already hold a new task (a fork
                    // takes the lowest free slot). That one has a vcpu of its own: this
                    // one goes, and nothing here is about the new task.
                    if sh.procs[i]
                        .as_ref()
                        .is_none_or(|p| Some(p.info.serial) != ran || p.vcpu.is_some())
                    {
                        drop(vcpu);
                        if let SliceOutcome::Err(e) = out {
                            break Err(e);
                        }
                        epoch += 1;
                        stalled = false;
                        continue;
                    }
                    // Re-attach the vcpu to its task slot — unless the task was
                    // *reaped while in flight*. A task's own worker services its
                    // `exit` in place, marking it a `Zombie` under the kernel lock
                    // before shipping the vcpu back here; in that window a sibling's
                    // `wait4`/`waitid` (also under the kernel lock) can reap the
                    // zombie and clear its slot to `None`. The orphaned vcpu is then
                    // simply dropped: the task is gone. Only a just-exited task can
                    // hit this (a runnable/blocked task is never a reap target), but
                    // guarding every arm keeps the invariant local.
                    let reattach = |sh: &mut Shared, vcpu| {
                        if let Some(p) = sh.procs[i].as_mut() {
                            p.vcpu = Some(vcpu);
                            p.info.kick = Kicker::default();
                        }
                    };
                    match out {
                        SliceOutcome::Err(e) => {
                            reattach(&mut sh, vcpu);
                            break Err(e);
                        }
                        SliceOutcome::Blocked(made_progress) => {
                            reattach(&mut sh, vcpu);
                            // Its last look at what it waits for was taken while
                            // it ran, so only progress made before it was
                            // dispatched is known to have been seen. If any other
                            // came while it was in flight — another slice's
                            // result, or a wake by a task on another CPU — it
                            // parks at its dispatch epoch, which is already past,
                            // and looks again; parked at the current one, a wake
                            // landing after its look was lost, and with the
                            // waker blocked too the machine was taken for
                            // deadlocked.
                            let d = run.expect("a dispatched run");
                            let quiet = epoch == d.epoch && sh.wakes == d.wakes;
                            if made_progress {
                                epoch += 1;
                                stalled = false;
                            }
                            // Parked at the (post-progress) epoch: it won't re-run
                            // until some *later* progress advances the epoch.
                            blocked_at.insert(i, if quiet { epoch } else { d.epoch });
                            looked_at.insert(i, poll::now_ns());
                        }
                        SliceOutcome::Ended => {
                            reattach(&mut sh, vcpu);
                            looked_at.remove(&i);
                            epoch += 1;
                            stalled = false;
                        }
                        SliceOutcome::Yielded | SliceOutcome::Preempted => {
                            // Still runnable; make it immediately re-dispatchable.
                            reattach(&mut sh, vcpu);
                            blocked_at.remove(&i);
                            looked_at.remove(&i);
                            epoch += 1;
                            stalled = false;
                        }
                    }
                }
            }))
            .unwrap_or_else(|payload| {
                let _ = first_panic.set(panic_text(payload.as_ref()));
                self.cpu_failed.store(true, Ordering::Relaxed);
                Err(VcpuError::Backend("the SMP scheduler panicked".into()))
            });
            self.resources.set_wake(None);
            self.sched_poke.set(None);
            let failed = self.cpu_failed.load(Ordering::Relaxed);
            // Cut the runs still out short, so the drain below doesn't wait
            // on them: a compute-bound task would otherwise only come back at
            // its preemption quantum — or never, with none
            // (`NIXVM_QUANTUM_MS=0`). After a panic each drops its task at its
            // next step (see `cpu_failed`); otherwise the kick ends its slice
            // as preempted. (A backend that can't be kicked runs a bounded
            // number of instructions per run: see `Vcpu::kicker`.)
            self.homeward.fetch_add(1, Ordering::SeqCst);
            for d in dispatched.values() {
                d.kick.kick();
            }

            // Drain any still-in-flight slices so their vcpus are returned and
            // the workers go idle before we stop them (a slice that errored/
            // exited may have left siblings running). A drained task may already
            // have been reaped (see the re-attach note above), so tolerate a
            // `None` slot. After a panic the kernel lock may be poisoned; what it
            // guards is past saving, but the vcpus still go home.
            while inflight > 0 {
                match done_rx.recv() {
                    Ok(Done::Slice(i, vcpu, _)) => {
                        let ran = dispatched.remove(&i).map(|d| d.serial);
                        let mut sh = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
                        if let Some(p) = sh.procs[i].as_mut()
                            && Some(p.info.serial) == ran
                            && p.vcpu.is_none()
                        {
                            p.vcpu = Some(vcpu);
                            p.info.kick = Kicker::default();
                        }
                    }
                    Ok(Done::Resize | Done::Woke) => continue,
                    Ok(Done::Panicked(_)) | Err(_) => {}
                }
                inflight -= 1;
            }
            // One Stop per worker, into its own queue; the scope joins them.
            for q in &queues {
                q.0.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push_back(Work::Stop);
                q.1.notify_one();
            }
            if failed {
                // The run is over; what's left of the kernel is only torn
                // down (and looked at by its embedder), which mustn't panic
                // again on the locks the panic poisoned.
                self.clear_poison();
                let why = first_panic.get().map_or("unknown", String::as_str);
                return Err(VcpuError::Backend(format!(
                    "a CPU thread panicked, ending the run: {why}"
                )));
            }
            outcome
        })
    }

    /// The kernel's own locks, each with its name: what a panicking CPU
    /// thread may have left poisoned ([`Self::clear_poison`]).
    fn own_locks(&self) -> [(&'static str, &dyn Poisonable); 19] {
        [
            ("pids", &*self.pids),
            ("users", &*self.users),
            ("cgroups", &*self.cgroups),
            ("time_offsets", &self.time_offsets),
            ("time_limits", &self.time_limits),
            ("started_at", &self.started_at),
            ("denials", &self.denials),
            ("early_notices", &self.early_notices),
            ("shared", &self.shared),
            ("vfs", &self.vfs),
            ("net", &*self.net),
            ("services", &self.services),
            ("pipes", &self.pipes),
            ("pollfds", &self.pollfds),
            ("ptys", &self.ptys),
            ("unsupported_sub", &self.unsupported_sub),
            ("page_cache", &self.page_cache),
            ("orphans", &self.orphans),
            ("locks", &*self.locks),
        ]
    }

    /// After a CPU thread's panic ended the run: take the poison off every
    /// lock it may have held — the kernel's own ([`Self::own_locks`]) and
    /// the guest's address spaces — so tearing the kernel down, and its
    /// embedder looking at what's left (`denials`, `unsupported`), don't
    /// panic again. What they guard may be half-updated, but nothing runs
    /// the guest any more.
    fn clear_poison(&self) {
        for (_, lock) in self.own_locks() {
            lock.clear_poison();
        }
        let sh = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        for space in &sh.spaces {
            space.clear_poison();
        }
    }

    /// Service one guest exit for task `i` **in place** on an SMP worker: swap
    /// the task's per-process state into a local `cx` (its slot in `sh.procs` is
    /// `take`n out for the duration, exactly as the serial scheduler does, so
    /// `fork`/`wait4`/`futex` scans don't see the running task), run the shared
    /// [`Kernel::service`] logic, then swap it back.
    ///
    /// The kernel lock is taken only for the checkout and the check-in — NOT
    /// across `service`, which acquires its own per-handler locks (sh before
    /// vfs) so sibling workers service their syscalls concurrently (step B2).
    /// The caller holds this address space's memory lock across the whole call,
    /// which serializes the service phases of tasks that share it (so the fd
    /// table can never be checked out twice at once). Returns what the worker
    /// should do next with the same vcpu.
    fn smp_service_step(
        &self,
        i: usize,
        serial: u64,
        exit: Exit,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
        step_start: u128,
    ) -> SliceStep {
        // [`Shared::wakes`] before the step: what it adds to, the scheduler
        // hears of at once.
        let wakes_before;
        // Checkout under `sh`, then release it before servicing.
        let (
            mut proc,
            mut cx,
            (out_pending, out_synced),
            out_ppid,
            out_frozen,
            out_cpu,
            out_rt_lens,
        ) = {
            // A task that shares its fd table or cwd with another process
            // (`CLONE_FILES`/`CLONE_FS` without `CLONE_VM`) isn't serialized
            // with it by the address-space lock: wait out the other's step
            // if it has them checked out (a step never blocks in place).
            let mut sh = loop {
                // Another CPU's thread panicked, maybe with these tables
                // checked out: they won't come back.
                if self.cpu_failed.load(std::sync::atomic::Ordering::Relaxed) {
                    return SliceStep::Ended;
                }
                let sh = self.shared.lock().unwrap();
                #[cfg(test)]
                {
                    let left = &self.panic_after_steps;
                    let n = left.load(Ordering::Relaxed);
                    if n != 0
                        && left
                            .compare_exchange(n, n - 1, Ordering::Relaxed, Ordering::Relaxed)
                            .is_ok()
                        && n == 1
                    {
                        let held = self.panic_holding.load(Ordering::Relaxed);
                        // Only that one (the lock order allows it either way).
                        let _sh = (held == PanicHolding::Shared as u8).then_some(sh);
                        let _vfs = (held == PanicHolding::Vfs as u8).then(|| self.vfs.lock());
                        let _net = (held == PanicHolding::Net as u8).then(|| self.net.lock());
                        let _pipes = (held == PanicHolding::Pipes as u8).then(|| self.pipes.lock());
                        let _pollfds =
                            (held == PanicHolding::Pollfds as u8).then(|| self.pollfds.lock());
                        panic!("injected SMP worker panic");
                    }
                }
                // Gone from the table (see [`is_dead`]): nothing to service.
                let Some(p) = sh.procs[i].as_ref().filter(|p| p.info.serial == serial) else {
                    return SliceStep::Ended;
                };
                let info = &p.info;
                if sh.file_tables[info.files].is_some() && sh.cwd_tables[info.fs].is_some() {
                    break sh;
                }
                drop(sh);
                std::thread::yield_now();
            };
            let mut proc = sh.procs[i]
                .take()
                .expect("checked above, under the same lock");
            // Own the task's per-step servicing state. `yield_now`/`block`/
            // `exec_ok` start clear so we observe only this step's value (the
            // serial path resets them likewise).
            let mut cx = ServiceCtx {
                cur: std::mem::take(&mut proc.info),
                ..ServiceCtx::default()
            };
            // Its vcpu is back in the kernel, here: a signal raised for it
            // meanwhile (by its own syscall, or another task at the stand-in)
            // is seen on the way back to user mode, and mustn't kick it — a
            // kick is kept for the next run, which it would end at once, and
            // a task kicked at every step (a `raise` at each one, say past
            // `RLIMIT_CPU`) never got back to user code to take the signal.
            // It's kept aside (in the emptied slot) until the step is over.
            proc.info.kick = std::mem::take(&mut cx.cur.kick);
            // Leave a stand-in in the slot while the syscall is serviced
            // outside the lock: other workers service theirs concurrently and
            // must still see this task — a parent's `wait4` otherwise found a
            // child mid-`exit` missing, got ECHILD, and exited early (the flaky
            // smp_e2e sum); `kill` by pid and reparenting look it up too.
            wakes_before = sh.wakes;
            let mut stand_in = cx.cur.clone();
            stand_in.in_flight = true;
            sh.procs[i] = Some(Process {
                vcpu: None,
                info: stand_in,
            });
            sh.check_out_files(&mut cx);
            let (pending, ppid, frozen) = (cx.cur.pending, cx.cur.ppid, cx.cur.frozen);
            let synced = cx.cur.seccomp.synced();
            let cpu = (
                cx.cur.cg_scale,
                cx.cur.throttled_until,
                cx.cur.memcg,
                sched_attrs(&cx.cur),
            );
            let rt_lens: BTreeMap<u32, usize> =
                cx.cur.rt_queue.iter().map(|(&s, q)| (s, q.len())).collect();
            let link = cx.cur.ptrace.as_ref().map(|t| t.link());
            let timers = cx.cur.ptimers.clone();
            let creds = cx.cur.creds;
            let marks = (cx.cur.pgid, cx.cur.ioprio, cx.cur.continued);
            (
                proc,
                cx,
                (pending, synced),
                ppid,
                frozen,
                (cpu, link, timers, creds, marks),
                rt_lens,
            )
        };
        let (out_cpu, out_link, out_timers, out_creds, out_marks) = out_cpu;
        if cx.cur.alarm_deadline.is_some() || !cx.cur.ptimers.is_empty() {
            fire_timers_if_due(&mut cx.cur, poll::now_ns());
        }
        let io_before = cx.cur.io_progress;
        let flow = self.service(&mut cx, exit, vcpu, mem);
        // Charge this step's wall time (run + service) to the task's CPU total,
        // and its nice-weighted share to the fair-scheduling virtual runtime.
        let delta = crate::clock::now_monotonic()
            .as_nanos()
            .saturating_sub(step_start);
        self.charge_step(&mut cx, matches!(flow, Serviced::Blocked), delta, io_before);
        let stopped;
        let traced = cx.cur.run == RunState::Traced;
        let mut killed = false;
        // Something that wakes a sleeper reached the stand-in while this
        // step ran: a signal, a futex wake, a tracer.
        let mut woken = false;
        {
            let mut sh = self.shared.lock().unwrap();
            // Fold in what other workers did to the stand-in meanwhile: signals
            // posted to this task, a new parent (ours exited and reparented us
            // to init), and its cgroup frozen or thawed. Anything else on it
            // was a copy of our own state.
            if let Some(stand_in) = sh.procs[i].take() {
                let new = stand_in.info.pending & !out_pending;
                cx.cur.pending |= new;
                // (Or it was asleep already, having another look, and
                // whatever unparks a sleeper did so.)
                woken |= new != 0 || (cx.cur.parked && !stand_in.info.parked);
                // The info posted with them: a standard signal's, and each
                // real-time signal queued past what the copy started with.
                for sig in 1..NSIG_SLOTS.min(SIGRTMIN as usize) {
                    if new & (1 << (sig - 1)) != 0
                        && let Some(q) = stand_in.info.queued_siginfo[sig]
                    {
                        cx.cur.queued_siginfo[sig] = Some(q);
                    }
                }
                for (sig, q) in &stand_in.info.rt_queue {
                    let had = out_rt_lens.get(sig).copied().unwrap_or(0);
                    let mine = cx.cur.rt_queue.entry(*sig).or_default();
                    mine.extend(q.iter().skip(had).copied());
                }
                cx.cur.rt_queue.retain(|_, q| !q.is_empty());
                // The step stopped the task, and what ends a stop had come
                // (it found nothing to resume in the stand-in): left stopped,
                // it stayed so for good, `SIGKILL` pending or not.
                for sig in [signal::SIGCONT, signal::SIGKILL] {
                    if new & (1 << (sig - 1)) != 0
                        && matches!(cx.cur.run, RunState::Stopped(_))
                        && let Some(parent) = signal::apply_stop_cont(&mut cx.cur, sig)
                    {
                        signal::notify_parent(&mut sh, &mut cx, parent);
                    }
                }
                // Nor does a stop for its tracer hold one killed.
                if new & (1 << (signal::SIGKILL - 1)) != 0 {
                    cx.cur.wake_traced_for_kill();
                }
                // That `SIGKILL` is its memory cgroup's (`cgroup::oom_kill`).
                cx.cur.oom_victim |= stand_in.info.oom_victim;
                // Its process group and I/O priority, by another task's
                // `setpgid` or `ioprio_set`; its parent's `wait4` has heard
                // that it continued.
                let (pgid, ioprio, continued) = out_marks;
                if stand_in.info.pgid != pgid {
                    cx.cur.pgid = stand_in.info.pgid;
                }
                if stand_in.info.ioprio != ioprio {
                    cx.cur.ioprio = stand_in.info.ioprio;
                }
                if continued && !stand_in.info.continued {
                    cx.cur.continued = false;
                }
                // Where its program is now, another task having changed the
                // root of their mount namespace. (Not once it runs another.)
                if let (Some(mine), Some(was)) = (&cx.cur.program, &stand_in.info.program)
                    && Arc::ptr_eq(mine, was)
                    && cx.cur.exe != stand_in.info.exe
                {
                    cx.cur.exe.clone_from(&stand_in.info.exe);
                }
                if stand_in.info.ppid != out_ppid {
                    cx.cur.ppid = stand_in.info.ppid;
                }
                if stand_in.info.frozen != out_frozen {
                    cx.cur.frozen = stand_in.info.frozen;
                }
                // Its POSIX timers, which its process's other threads
                // create, set and delete too.
                ptimer::fold_stand_in(&mut cx.cur.ptimers, &out_timers, &stand_in.info.ptimers);
                // A tracer attached, detached, set options or asked for a stop.
                let link = stand_in.info.ptrace.as_ref().map(|t| t.link());
                woken |= link != out_link;
                if link != out_link
                    && let Some(link) = link
                {
                    cx.cur
                        .ptrace
                        .get_or_insert_with(|| stand_in.info.ptrace.clone().unwrap())
                        .set_link(link);
                }
                // A futex wake (or a PI lock's hand-over) picked it meanwhile:
                // it holds if this step left the task parked on the same
                // words, where Linux had it queued all along (otherwise the
                // call returned on its own). Dropped, a wake that changed no
                // word, or of a requeued waiter, was lost for good.
                if stand_in.info.futex_woken
                    && !cx.cur.futex_woken
                    && matches!(flow, Serviced::Blocked)
                    && (cx.cur.futex_wait.is_some() || !cx.cur.futex_waitv.is_empty())
                    && cx.cur.futex_wait == stand_in.info.futex_wait
                    && cx.cur.futex_waitv == stand_in.info.futex_waitv
                    && cx.cur.futex_pi == stand_in.info.futex_pi
                {
                    cx.cur.futex_woken = true;
                    cx.cur.futex_waitv_idx = stand_in.info.futex_waitv_idx;
                    // (Woken, then: it isn't left asleep below.)
                    woken = true;
                }
                // Another thread's seccomp `TSYNC` put it under its filters.
                if stand_in.info.seccomp.synced() != out_synced {
                    cx.cur.seccomp.adopt_synced(&stand_in.info.seccomp);
                    cx.cur.no_new_privs |= stand_in.info.no_new_privs;
                }
                // Its cgroup's `cpu` settings changed meanwhile.
                if (
                    stand_in.info.cg_scale,
                    stand_in.info.throttled_until,
                    stand_in.info.memcg,
                ) != (out_cpu.0, out_cpu.1, out_cpu.2)
                {
                    cx.cur.cg_scale = stand_in.info.cg_scale;
                    cx.cur.throttled_until = stand_in.info.throttled_until;
                    cx.cur.memcg = stand_in.info.memcg;
                }
                // Another task wrote its user namespace's `uid_map` or
                // `gid_map` meanwhile, which gives every task there the ids
                // it now has (`Kernel::write_id_map`): they are this task's
                // too. Left on the stand-in, it went on as the overflow id
                // in a namespace whose map names it root. (Not one that left
                // that namespace in this very step.)
                if cx.cur.ns.user == stand_in.info.ns.user {
                    let (was, now, mine) = (out_creds, stand_in.info.creds, &mut cx.cur.creds);
                    if (now.ruid, now.euid, now.suid, now.fsuid)
                        != (was.ruid, was.euid, was.suid, was.fsuid)
                    {
                        (mine.ruid, mine.euid, mine.suid, mine.fsuid) =
                            (now.ruid, now.euid, now.suid, now.fsuid);
                    }
                    if (now.rgid, now.egid, now.sgid, now.fsgid)
                        != (was.rgid, was.egid, was.sgid, was.fsgid)
                    {
                        (mine.rgid, mine.egid, mine.sgid, mine.fsgid) =
                            (now.rgid, now.egid, now.sgid, now.fsgid);
                    }
                }
                // So did its scheduling attributes (another task's
                // `sched_setscheduler`, `setpriority` or `sched_setaffinity`).
                if sched_attrs(&stand_in.info) != out_cpu.3 {
                    let s = &stand_in.info;
                    (cx.cur.sched_policy, cx.cur.sched_priority) =
                        (s.sched_policy, s.sched_priority);
                    (cx.cur.nice, cx.cur.affinity) = (s.nice, s.affinity);
                    (cx.cur.rt_requeue, cx.cur.rt_slice_ns) = (s.rt_requeue, s.rt_slice_ns);
                }
                // Another thread's `exit_group` killed it meanwhile: it dies
                // with the group rather than coming back to life. Its fd table
                // was checked out here, out of that `exit_group`'s reach, so
                // it's closed now.
                if let RunState::Zombie(cause) = stand_in.info.run
                    && !matches!(cx.cur.run, RunState::Zombie(_))
                {
                    cx.cur.run = RunState::Zombie(cause);
                    // An exec elsewhere in its group may have renamed it (a
                    // dead leader takes the exec'ing thread's ID) and made it
                    // a thread nobody waits for.
                    cx.cur.pid = stand_in.info.pid;
                    cx.cur.is_thread = stand_in.info.is_thread;
                    cx.cur.exit_signal = stand_in.info.exit_signal;
                    killed = true;
                }
            }
            if killed {
                seccomp::release(&mut cx.cur);
                for fd in cx.cur.fds.drain() {
                    self.bump_pipe(&fd, false);
                    self.fsn_fd_closed_unlocked(&cx, &fd);
                }
            }
            if rt_priority(&cx.cur).is_some() {
                sh.charge_rt_window(usize::from(cx.cur.cpu), delta);
            }
            sh.check_in_files(&mut cx);
            // A task that just exited: wake its parent again now that the
            // zombie is visible. The exit's own wake-up went out while the
            // stand-in still read "running", so a parent whose `wait4` ran in
            // between parked on it and would otherwise wait for a stall retry.
            let ppid = matches!(cx.cur.run, RunState::Zombie(_)).then_some(cx.cur.ppid);
            // Likewise its tracer, for a stop or an exit it has to hear of.
            let tracer = match cx.cur.run {
                RunState::Traced | RunState::Zombie(_) => Some(cx.cur.tracer()).filter(|&t| t != 0),
                _ => None,
            };
            stopped = matches!(cx.cur.run, RunState::Stopped(_) | RunState::Traced)
                || cx.cur.held()
                || (self.rt_seen.load(std::sync::atomic::Ordering::Relaxed)
                    && sh.preempts(&cx.cur, self.resources.cpus()));
            cx.cur.kick = std::mem::take(&mut proc.info.kick);
            proc.info = cx.cur;
            // Blocked in a syscall: asleep, as the serial scheduler marks it
            // (what `/proc/<pid>/stat` shows; the SMP scheduler goes by its
            // progress epochs, and by this for a futex wait). Not one woken
            // while it was deciding to block: it looks again first.
            proc.info.parked =
                matches!(flow, Serviced::Blocked) && proc.info.run == RunState::Running && !woken;
            sh.procs[i] = Some(proc);
            for waiter in [ppid, tracer].into_iter().flatten() {
                for p in sh.procs.iter_mut().flatten() {
                    if p.info.pid == waiter {
                        p.info.parked = false;
                    }
                }
            }
            // This step woke tasks that may run on other CPUs while this
            // one goes on, which the scheduler otherwise only learns when
            // some slice ends.
            if sh.wakes != wakes_before {
                self.sched_poke.poke();
            }
        }
        if killed {
            return SliceStep::Ended;
        }
        match flow {
            Serviced::SetRet => {
                // Result already written in `service` (see the serial path); do
                // NOT re-write it — that double-advances the interpreter's pc.
                // A task that just stopped ends its slice, as on the serial path.
                if cx.yield_now || stopped {
                    SliceStep::Yielded
                } else {
                    SliceStep::Continue
                }
            }
            // A fault that left the task held (past `memory.high`) ends it too.
            Serviced::Resume if stopped => SliceStep::Yielded,
            Serviced::Resume => SliceStep::Continue,
            // Stopped for its tracer: off the CPU, but as progress (the tracer
            // has something to see), so it's looked at again once let go.
            Serviced::Blocked if traced => SliceStep::Yielded,
            // Blocked on another CPU's lock ([`ServiceCtx::retry_busy`]):
            // still runnable.
            Serviced::Blocked if cx.yield_now => SliceStep::Yielded,
            Serviced::Blocked => SliceStep::Blocked,
            Serviced::Ended => SliceStep::Ended,
        }
    }

    /// The syscall table. Returns the value the guest sees in its result
    /// register: a non-negative result, or a negative errno.
    /// Print registers and the top of the stack at a fatal guest fault. A guest
    /// that dies deep inside a JIT is otherwise a bare address; the register
    /// file plus the words at `rsp` usually say immediately whether control flow
    /// was corrupted (a `ret` to a data address) or a pointer was simply null.
    /// Debug: watch a guest address (`NIXVM_WATCHCODE=0xADDR`) for its 8 bytes
    /// changing, printing the syscall/pc window it changed in — for tracking
    /// down a wild write that corrupts a code page real hardware would fault on.
    fn watch_code(&self, vcpu: &dyn Vcpu, mem: &GuestMemory, after: Sysno) {
        // Debug-only: acquires `sh` on its own (no other lock is held here).
        let mut sh = self.shared.lock().unwrap();
        let Some(addr) = sh.watch_addr else {
            return;
        };
        let now = mem.read_u64(addr).unwrap_or(0);
        if now != sh.watch_last {
            self.trace_line(format!(
                "[watch] {addr:#x}: {:#018x} -> {now:#018x} in the window before {after:?} (pc={:#x})",
                sh.watch_last,
                vcpu.pc()
            ));
            sh.watch_last = now;
        }
    }

    /// Grow the initial thread's stack to cover a fault at `addr` (Linux's
    /// `VM_GROWSDOWN`): if `addr` lies in the reserved-but-unmapped stack region
    /// `[stack_limit, stack_top)`, map from its page up to the existing stack
    /// and return `true` so the faulting instruction re-runs. Like Linux ≥ 6.5,
    /// any access down to the reservation floor grows the stack (the old
    /// "must be near `sp`" heuristic was removed upstream). This is why only a
    /// small stack window is mapped at startup — the rest materializes on
    /// demand, and a runtime that measures its stack sees a fresh-looking size.
    #[allow(clippy::unused_self)]
    fn grow_stack(&self, cx: &mut ServiceCtx, addr: u64, mem: &mut GuestMemory) -> bool {
        let stack_top = mem.stack_top();
        if addr < cx.cur.stack_limit || addr >= stack_top {
            return false;
        }
        if stack_top - addr > cx.cur.rlimits.soft(sys_misc::RLIMIT_STACK) {
            return false;
        }
        // Only grow genuinely-unmapped pages (a fault on a mapped stack page is
        // a real protection error, not a growth request).
        if mem.page_prot(addr).is_some() {
            return false;
        }
        let page = addr - addr % PAGE_SIZE;
        // Map from the faulting page up to the first already-mapped page, so a
        // large downward sweep (JSC zeroing a frame) grows in one step rather
        // than faulting per page.
        let end = mem.first_mapped(page, stack_top).unwrap_or(stack_top);
        mem.map(page, end - page, crate::vcpu::mem::Prot::rw())
            .is_ok()
    }

    /// Report a fault the guest had no handler for, with its context.
    fn report_fault(
        &self,
        cx: &ServiceCtx,
        signal: u32,
        what: String,
        vcpu: &dyn Vcpu,
        mem: &GuestMemory,
    ) {
        self.notify(&notice::Notice::Fault {
            pid: cx.cur.pid,
            signal,
            what,
            context: Self::fault_context(self.arch, vcpu, mem),
        });
    }

    /// Registers, code at the pc and the top of the stack, as dump lines.
    fn fault_context(arch: Arch, vcpu: &dyn Vcpu, mem: &GuestMemory) -> Vec<String> {
        let mut lines = Vec::with_capacity(3);
        const NAMES: [&str; 16] = [
            "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11",
            "r12", "r13", "r14", "r15",
        ];
        let line: Vec<String> = if arch == Arch::Aarch64 && !vcpu.aarch32() {
            (0..31)
                .map(|i| format!("x{i}={:#x}", vcpu.reg(i)))
                .collect()
        } else {
            NAMES
                .iter()
                .enumerate()
                .map(|(i, n)| format!("{n}={:#x}", vcpu.reg(i)))
                .collect()
        };
        lines.push(format!("regs: {}", line.join(" ")));
        let pc = vcpu.pc();
        if let Ok(b) = mem.read_vec(pc, 16) {
            let hex: Vec<String> = b.iter().map(|x| format!("{x:02x}")).collect();
            lines.push(format!("code@pc: {}", hex.join(" ")));
        }
        let sp = vcpu.sp();
        let stack: Vec<String> = (0..8u64)
            .map(|i| match mem.read_u64(sp.wrapping_add(i * 8)) {
                Ok(v) => format!("{v:#x}"),
                Err(_) => "<unmapped>".to_string(),
            })
            .collect();
        lines.push(format!("[rsp+0..64]: {}", stack.join(" ")));
        lines
    }

    /// The task's page fault at `addr` found no free frame in the whole
    /// pool: kill it with `SIGKILL`, saying so on stderr as Linux's
    /// out-of-memory killer says so in the kernel log.
    fn oom_kill_for_fault(&self, cx: &mut ServiceCtx, addr: u64, mem: &mut GuestMemory) {
        let (used, free) = mem.with_allocator(|fa| (fa.alloc_count(), fa.free_count()));
        let mib = |frames: usize| (frames as u64 * crate::vcpu::mem::PAGE_SIZE) >> 20;
        self.notify(&notice::Notice::OutOfMemory {
            pid: cx.cur.pid,
            comm: cx.cur.comm.clone(),
            addr,
            used_mib: mib(used),
            free_mib: mib(free),
        });
        self.die_of_signal(cx, 9, mem); // SIGKILL
    }

    /// `NIXVM_TRACE` wrapper around [`Kernel::dispatch_inner`]: logs each call
    /// *and its return value*, since a syscall's result (an `-errno`, or the
    /// address an `mmap` actually handed back) is usually what explains a guest
    /// that aborts right after the call.
    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        cx: &mut ServiceCtx,
        sys: Sysno,
        raw: u64,
        args: &[u64; 6],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        // It runs the call it resumes, through here: before any lock.
        if sys == Sysno::RestartSyscall && cx.cur.restart_block.is_some() {
            return self.sys_restart_syscall(cx, vcpu, mem);
        }
        if !self.trace {
            return self.dispatch_layers(cx, sys, raw, args, vcpu, mem);
        }
        let (pid, pc) = (cx.cur.pid, vcpu.pc());
        // The path a path-taking call names, so a trace reads on its own.
        let path_arg = match sys {
            Sysno::Open
            | Sysno::Stat
            | Sysno::Lstat
            | Sysno::Access
            | Sysno::Readlink
            | Sysno::Execve
            | Sysno::Chdir => Some(args[0]),
            Sysno::Openat
            | Sysno::Openat2
            | Sysno::Newfstatat
            | Sysno::Statx
            | Sysno::Faccessat
            | Sysno::Faccessat2
            | Sysno::Readlinkat
            | Sysno::Execveat => Some(args[1]),
            _ => None,
        };
        let path = path_arg
            .and_then(|p| read_path(mem, p))
            .map(|p| format!(" {p:?}"))
            .unwrap_or_default();
        self.trace_line(format!(
            "[trace] pid={pid} pc={pc:#x} {sys:?}{path} raw={raw} args={args:x?}"
        ));
        let t0 = crate::clock::now_monotonic();
        let ret = self.dispatch_layers(cx, sys, raw, args, vcpu, mem);
        let us = crate::clock::now_monotonic().saturating_sub(t0).as_micros();
        if (-4095..0).contains(&ret) {
            self.trace_line(format!("[trace]   = {ret} (errno {}) {us}us", -ret));
        } else {
            self.trace_line(format!("[trace]   = {ret:#x} {us}us"));
        }
        ret
    }

    /// The checks every syscall passes, then the namespace layers it runs through.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_layers(
        &self,
        cx: &mut ServiceCtx,
        sys: Sysno,
        raw: u64,
        args: &[u64; 6],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        cx.proc_view = None;
        cx.proc_extras.clear();
        // Names are read before anything else is looked at (`getname`).
        if let Some(failure) = Self::empty_path_error(sys, args, mem) {
            return failure;
        }
        if let Some(failure) = self.fd_limit_error(cx, sys, args) {
            return failure;
        }
        if let Some(result) = self.refresh_procfs_for_fd(cx, sys, args, mem) {
            return result;
        }
        if let Some(result) = self.proc_mem_syscall(cx, sys, args, mem) {
            return result;
        }
        // A seccomp listener's ioctls run with no lock held (they wake tasks).
        if sys == Sysno::Ioctl
            && let Some(Fd::SeccompNotify(file)) = cx.cur.fds.get(args[0] as i32).cloned()
        {
            return self.seccomp_notify_ioctl(cx, &file, args[1] as u32, args[2], mem);
        }
        // A lookup that comes to `/proc` fails there, before the call has done
        // anything, for the view of it this caller needs to be prepared with
        // no lock held; most calls never look at it. One whose path says that
        // it will has it prepared at once.
        cx.detour.set(None);
        cx.cgroup_fresh = false;
        if let Some(part) = Self::names_proc(sys, args, mem) {
            cx.proc_extras.extend(part);
            if let Some(failure) = self.refresh_procfs(cx, mem) {
                return failure;
            }
        }
        cx.on_demand = true;
        let ret = loop {
            let ret = self.dispatch_ready(cx, sys, raw, args, vcpu, mem);
            match cx.detour.take() {
                None => break ret,
                Some(namei::Detour::Proc(extra)) => {
                    // (A part the view has already isn't asked for again.)
                    if cx.proc_view.is_some() && extra.is_none_or(|x| cx.proc_extras.contains(&x)) {
                        break ret;
                    }
                    cx.proc_extras.extend(extra);
                    if let Some(failure) = self.refresh_procfs(cx, mem) {
                        break failure;
                    }
                }
                Some(namei::Detour::Cgroup) => {
                    self.cgroup_refresh(cx, mem);
                    cx.cgroup_fresh = true;
                }
                Some(namei::Detour::Ns(link)) => {
                    break self.ns_link_syscall(cx, sys, args, mem, &link);
                }
                Some(namei::Detour::Mem(who)) => {
                    break self.open_proc_mem(cx, &who, Self::open_flags(sys, args, mem));
                }
            }
        };
        cx.on_demand = false;
        if ret == err(Errno::EFAULT) && Self::path_too_long(sys, args, mem) {
            return err(Errno::ENAMETOOLONG);
        }
        ret
    }

    /// [`Self::dispatch_layers`] with `/proc` as it is known to be needed.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_ready(
        &self,
        cx: &mut ServiceCtx,
        sys: Sysno,
        raw: u64,
        args: &[u64; 6],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        if cx.cur.ns.user != 0 {
            return self.dispatch_in_user_ns(cx, sys, raw, args, vcpu, mem);
        }
        if cx.cur.ns.pid != 0 {
            return self.dispatch_in_pid_ns(cx, sys, raw, args, vcpu, mem);
        }
        self.dispatch_impl(cx, sys, raw, args, vcpu, mem)
    }

    /// Whether a path argument of `sys` starts with `/proc/`, and what else of
    /// it than usual it is after.
    fn names_proc(
        sys: Sysno,
        args: &[u64; 6],
        mem: &GuestMemory,
    ) -> Option<&'static [crate::fs::ProcExtra]> {
        let a = path::path_args(sys, args).into_iter().flatten().find(|a| {
            let mut start = [0u8; 6];
            mem.read(args[a.arg], &mut start).is_ok() && start == *b"/proc/"
        })?;
        let path = read_path(mem, args[a.arg])?;
        Some(if path == "/proc/self/maps" {
            &[crate::fs::ProcExtra::Maps]
        } else {
            &[]
        })
    }

    /// Whether a path argument of `sys` that couldn't be read is one that is
    /// there and too long (`getname`: `PATH_MAX`, its NUL included).
    fn path_too_long(sys: Sysno, args: &[u64; 6], mem: &GuestMemory) -> bool {
        path::path_args(sys, args).into_iter().flatten().any(|a| {
            mem.read_vec(args[a.arg], PATH_MAX)
                .is_ok_and(|b| !b.contains(&0))
        })
    }

    /// `ENOENT` if a path argument of `sys` is the empty string and the
    /// call's flags don't make it name a descriptor (Linux's `getname_flags`
    /// without `LOOKUP_EMPTY`), for every call and guest ABI at once. A NULL
    /// or unreadable pointer is left to the call: `EFAULT`, or what NULL means
    /// to it (`utimensat`, `statx`).
    fn empty_path_error(sys: Sysno, args: &[u64; 6], mem: &GuestMemory) -> Option<i64> {
        for a in path::path_args(sys, args).into_iter().flatten() {
            let ptr = args[a.arg];
            if ptr == 0 {
                return None;
            }
            if a.empty_ok {
                continue;
            }
            let mut first = [0u8; 1];
            mem.read(ptr, &mut first).ok()?; // EFAULT, from the call
            if first[0] == 0 {
                return Some(err(Errno::ENOENT));
            }
        }
        None
    }

    /// Whether syscall `sys` would open more descriptors than allowed: the
    /// failure to return if so. All of them pass through here, so the many places
    /// that allocate a descriptor don't each need to check.
    fn fd_limit_error(&self, cx: &ServiceCtx, sys: Sysno, args: &[u64; 6]) -> Option<i64> {
        const F_DUPFD: u64 = 0;
        const F_DUPFD_CLOEXEC: u64 = 1030;
        let wanted = match sys {
            Sysno::Pipe | Sysno::Pipe2 | Sysno::Socketpair => 2,
            Sysno::Bpf if args[0] == 5 => 1,
            Sysno::Open
            | Sysno::Openat
            | Sysno::Openat2
            | Sysno::Creat
            | Sysno::Socket
            | Sysno::Accept
            | Sysno::Accept4
            | Sysno::Dup
            | Sysno::EpollCreate
            | Sysno::EpollCreate1
            | Sysno::Eventfd
            | Sysno::Eventfd2
            | Sysno::Signalfd
            | Sysno::Signalfd4
            | Sysno::TimerfdCreate
            | Sysno::InotifyInit
            | Sysno::InotifyInit1
            | Sysno::MemfdCreate
            | Sysno::PidfdOpen
            | Sysno::PidfdGetfd
            | Sysno::MqOpen => 1,
            Sysno::Fcntl if matches!(args[1], F_DUPFD | F_DUPFD_CLOEXEC) => 1,
            Sysno::Dup2 | Sysno::Dup3 => 0,
            _ => return None,
        };
        let soft = cx.cur.rlimits.soft(sys_misc::RLIMIT_NOFILE);
        if matches!(sys, Sysno::Dup2 | Sysno::Dup3) {
            return (args[1] >= soft).then(|| err(Errno::EBADF));
        }
        if sys == Sysno::Fcntl && args[2] >= soft {
            return Some(err(Errno::EINVAL));
        }
        if !cx.cur.fds.has_room_for(wanted, soft) {
            return Some(err(Errno::EMFILE));
        }
        // Across the VM. The running tasks' own tables are checked out of this
        // list, which only ever makes the count a little low.
        let sh = self.shared.lock().unwrap();
        let open: usize = sh.file_tables.iter().flatten().map(FdTable::len).sum();
        let limit = self
            .max_open_files
            .load(std::sync::atomic::Ordering::Relaxed);
        (open + cx.cur.fds.len() + wanted as usize > limit).then(|| err(Errno::ENFILE))
    }

    /// A syscall whose user ids are settled, on its way through the PID layer.
    fn dispatch_ids_translated(
        &self,
        cx: &mut ServiceCtx,
        sys: Sysno,
        raw: u64,
        args: &[u64; 6],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        if cx.cur.ns.pid != 0 {
            return self.dispatch_in_pid_ns(cx, sys, raw, args, vcpu, mem);
        }
        self.dispatch_impl(cx, sys, raw, args, vcpu, mem)
    }

    /// Route a syscall to the lock discipline it needs (steps B2/B3/B4/B5). No
    /// lock is pre-held here — each category acquires exactly the lock(s) it
    /// touches, always in the strict order `shared` (sh) → `vfs` → `net` →
    /// `pipes` → `pollfds` (`pollfds` is last):
    /// - **net-only** (the pure socket syscalls): take only `net` via
    ///   [`Self::dispatch_net`] — no sh, no vfs.
    /// - **pipes-only** (`pipe2`): take only `pipes` — no sh, no vfs, no net.
    /// - **pollfds-only** (`eventfd`/`timerfd_*`/`epoll_create`/`epoll_ctl`/
    ///   `inotify_init1`/`signalfd4`): take only `pollfds` via
    ///   [`Self::dispatch_pollfds`] — no sh, vfs, net, or pipes.
    /// - **fd-polymorphic** (`read`/`write`/`readv`/`writev`): peek the fd type
    ///   from `cx` (no lock), then take *one* of sh/vfs/net/pipes/pollfds (a file
    ///   op → vfs, a socket → net, a pipe → pipes, an eventfd/timerfd → pollfds,
    ///   every other target → sh) — never more than one.
    /// - **both** (`mmap`/`memfd_create`): take sh then vfs and hold both (they
    ///   mutate `shared` state *and* the mount table atomically). `sendfile`
    ///   takes sh → vfs, and net (socket dst) or pipes (pipe dst) too, last.
    /// - **vfs-only** (the FS hot path): take only `vfs` via [`Self::dispatch_vfs`].
    /// - **everything else**: take only `sh` via [`Self::dispatch_shared`] (the
    ///   B1 table; poll/select/epoll_wait additionally take `net` then `pipes`
    ///   then `pollfds` — after sh — for the readiness scan).
    #[allow(clippy::too_many_lines)]
    fn dispatch_impl(
        &self,
        cx: &mut ServiceCtx,
        sys: Sysno,
        raw: u64,
        args: &[u64; 6],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        match sys {
            // fd-polymorphic: exactly one of sh/vfs, chosen from the fd type.
            Sysno::Write => self.sys_write(cx, args[0], args[1], args[2], mem),
            Sysno::Read => self.sys_read(cx, args[0], args[1], args[2], mem),
            Sysno::Readv => self.sys_readv(cx, args[0], args[1], args[2], mem),
            Sysno::Writev => self.sys_writev(cx, args[0], args[1], args[2], mem),
            // Self-locking: these move bytes between two fds of arbitrary kinds
            // and take the non-pipe side's lock, then `pipes`, themselves.
            Sysno::Splice => self.sys_splice(cx, args, mem),
            Sysno::Tee => self.sys_tee(cx, args[0], args[1], args[2], args[3]),
            Sysno::Vmsplice => self.sys_vmsplice(cx, args[0], args[1], args[2], args[3], mem),
            Sysno::Preadv2 => self.sys_rwv2(cx, args, false, mem),
            Sysno::Pwritev2 => self.sys_rwv2(cx, args, true, mem),
            // both: sh THEN vfs, held together for atomicity.
            Sysno::Mmap => {
                let mut sh = self.shared.lock().unwrap();
                let mut vfs = self.vfs_for(cx);
                self.sys_mmap(&mut sh, &mut vfs, cx, args, mem)
            }
            Sysno::MemfdCreate => {
                let mut sh = self.shared.lock().unwrap();
                let mut vfs = self.vfs_for(cx);
                self.sys_memfd_create(&mut sh, &mut vfs, cx, args[0], args[1], mem)
            }
            Sysno::Sendfile => {
                let mut vfs = self.vfs_for(cx);
                self.sys_sendfile(&mut vfs, cx, args[0], args[1], args[2], args[3], mem)
            }
            // vfs-only (the FS hot path): a single `vfs` lock for the whole group.
            Sysno::Openat
            | Sysno::Open
            | Sysno::Creat
            | Sysno::Lseek
            | Sysno::Pread64
            | Sysno::Pwrite64
            | Sysno::Preadv
            | Sysno::Pwritev
            | Sysno::Ftruncate
            | Sysno::Truncate
            | Sysno::Fallocate
            | Sysno::CopyFileRange
            | Sysno::Link
            | Sysno::Linkat
            | Sysno::Statx
            | Sysno::Fstat
            | Sysno::Newfstatat
            | Sysno::Stat
            | Sysno::Lstat
            | Sysno::Getdents64
            | Sysno::Getdents
            | Sysno::Chdir
            | Sysno::Fchdir
            | Sysno::Statfs
            | Sysno::Readlinkat
            | Sysno::Readlink
            | Sysno::Symlinkat
            | Sysno::Symlink
            | Sysno::Mkdirat
            | Sysno::Mkdir
            | Sysno::Utimensat
            | Sysno::Utime
            | Sysno::Utimes
            | Sysno::Futimesat
            | Sysno::Fchmodat
            | Sysno::Fchmodat2
            | Sysno::Chmod
            | Sysno::Fchmod
            | Sysno::Fchownat
            | Sysno::Fchown
            | Sysno::Chown
            | Sysno::Lchown
            | Sysno::Mknod
            | Sysno::Mknodat
            | Sysno::Faccessat
            | Sysno::Faccessat2
            | Sysno::Access
            | Sysno::Msync
            | Sysno::Mount
            | Sysno::MountSetattr
            | Sysno::Getxattr
            | Sysno::Lgetxattr
            | Sysno::Fgetxattr
            | Sysno::Getxattrat
            | Sysno::Setxattr
            | Sysno::Lsetxattr
            | Sysno::Fsetxattr
            | Sysno::Setxattrat
            | Sysno::Listxattr
            | Sysno::Llistxattr
            | Sysno::Flistxattr
            | Sysno::Listxattrat
            | Sysno::Removexattr
            | Sysno::Lremovexattr
            | Sysno::Fremovexattr
            | Sysno::Removexattrat
            | Sysno::Openat2
            | Sysno::Cachestat => {
                let mut vfs = self.vfs_for(cx);
                self.dispatch_vfs(&mut vfs, cx, sys, args, mem)
            }
            // Namespace changes: sh THEN vfs, so that no last `close` (which
            // holds sh) comes between an unlink or rename finding the file
            // open and keeping it: nobody would reap it (see `orphan.rs`).
            Sysno::Unlinkat
            | Sysno::Unlink
            | Sysno::Rmdir
            | Sysno::Renameat
            | Sysno::Renameat2
            | Sysno::Rename => {
                let _sh = self.shared.lock().unwrap();
                let mut vfs = self.vfs_for(cx);
                self.dispatch_namespace(&mut vfs, cx, sys, args, mem)
            }
            // net-only: the pure socket syscalls, holding ONLY `net` (the last
            // lock) via `dispatch_net` — no sh, no vfs may be taken below it.
            Sysno::Socket
            | Sysno::Socketpair
            | Sysno::Bind
            | Sysno::Listen
            | Sysno::Accept
            | Sysno::Accept4
            | Sysno::Connect
            | Sysno::Getsockname
            | Sysno::Getpeername
            | Sysno::Setsockopt
            | Sysno::Getsockopt
            | Sysno::Shutdown
            | Sysno::Sendto
            | Sysno::Recvfrom
            | Sysno::Sendmsg
            | Sysno::Recvmsg
            | Sysno::Sendmmsg
            | Sysno::Recvmmsg => {
                let target = match self.unix_path_identity(cx, sys, args, mem) {
                    Ok(target) => target,
                    Err(e) => return e,
                };
                cx.unix_path_missing = target.as_ref().is_some_and(|t| t.1);
                cx.unix_identity = target.map(|t| t.0);
                if sys == Sysno::Sendmmsg {
                    cx.unix_mmsg = self.unix_mmsg_identities(cx, args, mem);
                    if let Err(e) = self.proc_seen(cx) {
                        return e;
                    }
                }
                // Binding an `AF_UNIX` socket to a path makes the socket's
                // name there first (`vfs` before `net`), and takes it back if
                // the bind fails.
                let name = if sys == Sysno::Bind {
                    match self.make_socket_name(cx, args, mem) {
                        Ok(name) => name,
                        Err(e) => {
                            cx.unix_identity = None;
                            return e;
                        }
                    }
                } else {
                    None
                };
                let mut net = self.net.lock().unwrap();
                cx.dontwait = false;
                let had = cx.cur.fds.len();
                let ret = self.dispatch_net(&mut net, cx, sys, args, mem);
                cx.dontwait = false;
                cx.unix_identity = None;
                cx.unix_path_missing = false;
                cx.unix_file = None;
                cx.unix_mmsg = Vec::new();
                if ret < 0
                    && let Some(name) = name
                {
                    drop(net);
                    let _ = self.vfs_for(cx).unlink(&name);
                    return ret;
                }
                let direction = match sys {
                    Sysno::Accept
                    | Sysno::Accept4
                    | Sysno::Recvfrom
                    | Sysno::Recvmsg
                    | Sysno::Recvmmsg => Some(net::SockDirection::Receive),
                    Sysno::Sendto | Sysno::Sendmsg | Sysno::Sendmmsg => {
                        Some(net::SockDirection::Send)
                    }
                    _ => None,
                };
                let ret = match direction {
                    Some(d) => self.apply_sock_timeout(&net, cx, args[0], d, ret),
                    None => ret,
                };
                drop(net);
                if matches!(sys, Sysno::Recvmsg | Sysno::Recvmmsg) && cx.cur.fds.len() > had {
                    self.adopt_open_files(cx);
                }
                ret
            }
            // pipes-only: `pipe2` just allocates a fresh pipe, holding ONLY
            // `pipes` (the innermost/last lock) — no sh, no vfs, no net.
            Sysno::Pipe2 => {
                let mut pipes = self.pipes.lock().unwrap();
                self.sys_pipe2(&mut pipes, cx, args[0], args[1], mem)
            }
            // Legacy x86-64 `pipe(fds)`: no flags argument at all — the second
            // register holds whatever the caller left there.
            Sysno::Pipe => {
                let mut pipes = self.pipes.lock().unwrap();
                self.sys_pipe2(&mut pipes, cx, args[0], 0, mem)
            }
            // inotify: an instance and its watches live behind the
            // notification core's own (leaf) lock; adding a watch looks its
            // path up, under `vfs`.
            Sysno::InotifyInit1 => self.sys_inotify_init1(cx, args[0]),
            Sysno::InotifyInit => self.sys_inotify_init1(cx, 0),
            Sysno::InotifyRmWatch => self.sys_inotify_rm_watch(cx, args[0], args[1]),
            Sysno::InotifyAddWatch => {
                let mut vfs = self.vfs_for(cx);
                self.sys_inotify_add_watch(&mut vfs, cx, args[0], args[1], args[2], mem)
            }
            // pollfds-only: the pure eventfd/timerfd/epoll-setup syscalls, holding
            // ONLY `pollfds` (the innermost/last lock) via `dispatch_pollfds` —
            // no sh, no vfs, no net, no pipes may be taken below it.
            Sysno::Eventfd
            | Sysno::Eventfd2
            | Sysno::TimerfdCreate
            | Sysno::TimerfdSettime
            | Sysno::TimerfdGettime
            | Sysno::EpollCreate
            | Sysno::EpollCreate1
            | Sysno::EpollCtl
            | Sysno::Signalfd4
            | Sysno::Signalfd
            | Sysno::MqOpen
            | Sysno::MqUnlink
            | Sysno::MqNotify
            | Sysno::MqGetsetattr => {
                let mut pf = self.pollfds.lock().unwrap();
                self.dispatch_pollfds(&mut pf, cx, sys, args, mem)
            }
            // Pure clock/time reads: they touch no shared kernel state (only the
            // host wall clock and the caller's buffer), so they take NO lock.
            // These dominate the syscall stream of clock-polling runtimes
            // (Bun/JSC issues ~89% `clock_gettime`), where routing each through
            // the big `sh` lock cost an acquire/release on the hot path and
            // needless cross-thread contention under SMP.
            Sysno::ClockGettime => self.sys_clock_gettime(cx, args[0], args[1], mem),
            Sysno::Gettimeofday => time::sys_gettimeofday(args[0], args[1], mem),
            Sysno::ClockGetres => self.sys_clock_getres(cx, args[0], args[1], mem),
            Sysno::Time => time::sys_time(args[0], mem),
            // everything else: a single `sh` lock, running the B1 syscall table.
            _ => {
                let mut sh = self.shared.lock().unwrap();
                self.dispatch_shared(&mut sh, cx, sys, raw, args, vcpu, mem)
            }
        }
    }

    /// The net-only syscalls (the pure socket path): called with `net` — and
    /// *only* `net` — held. `net` is the innermost/last lock, so **no
    /// `self.shared.lock()` and no `self.vfs.lock()` may appear anywhere below
    /// this** (that would take sh or vfs after net and invert the order). Every
    /// arm here touches just the socket table (plus per-task `cx`).
    #[allow(clippy::too_many_lines)]
    fn dispatch_net(
        &self,
        net: &mut Net,
        cx: &mut ServiceCtx,
        sys: Sysno,
        args: &[u64; 6],
        mem: &mut GuestMemory,
    ) -> i64 {
        match sys {
            Sysno::Socket => self.sys_socket(net, cx, args[0], args[1], args[2]),
            Sysno::Socketpair => {
                self.sys_socketpair(net, cx, args[0], args[1], args[2], args[3], mem)
            }
            Sysno::Bind => self.sys_bind(net, cx, args[0], args[1], args[2], mem),
            Sysno::Listen => self.sys_listen(net, cx, args[0], args[1]),
            // `accept` is `accept4` with no flags.
            Sysno::Accept => self.sys_accept4(net, cx, args[0], args[1], args[2], 0, mem),
            Sysno::Accept4 => self.sys_accept4(net, cx, args[0], args[1], args[2], args[3], mem),
            Sysno::Connect => self.sys_connect(net, cx, args[0], args[1], args[2], mem),
            Sysno::Getsockname => self.sys_getsockname(net, cx, args[0], args[1], args[2], mem),
            Sysno::Getpeername => self.sys_getpeername(net, cx, args[0], args[1], args[2], mem),
            Sysno::Setsockopt => {
                self.sys_setsockopt(net, cx, args[0], args[1], args[2], args[3], args[4], mem)
            }
            Sysno::Getsockopt => {
                self.sys_getsockopt(net, cx, args[0], args[1], args[2], args[3], args[4], mem)
            }
            Sysno::Shutdown => self.sys_shutdown(net, cx, args[0], args[1]),
            // sendto/recvfrom carry an optional peer address (UDP) beyond
            // write/read; the `mmsg` forms loop the single-message path.
            Sysno::Sendto => self.sys_sendto(
                net, cx, args[0], args[1], args[2], args[3], args[4], args[5], mem,
            ),
            Sysno::Recvfrom => self.sys_recvfrom(
                net, cx, args[0], args[1], args[2], args[3], args[4], args[5], mem,
            ),
            Sysno::Sendmsg => self.sys_sendmsg(net, cx, args[0], args[1], args[2], mem),
            Sysno::Recvmsg => self.sys_recvmsg(net, cx, args[0], args[1], args[2], mem),
            Sysno::Sendmmsg => self.sys_sendmmsg(net, cx, args[0], args[1], args[2], args[3], mem),
            Sysno::Recvmmsg => self.sys_recvmmsg(net, cx, args[0], args[1], args[2], args[3], mem),
            // Unreachable: `dispatch_impl` only routes the syscalls above here.
            _ => unreachable!("dispatch_net: {sys:?} is not a net-only syscall"),
        }
    }

    /// The pollfds-only syscalls (the pure eventfd/timerfd/epoll-setup path):
    /// called with `pollfds` — and *only* `pollfds` — held. `pollfds` is the
    /// innermost/last lock, so **no `self.shared.lock()`, `self.vfs.lock()`,
    /// `self.net.lock()`, or `self.pipes.lock()` may appear anywhere below
    /// this** (that would take an outer lock after pollfds and invert the
    /// order). Every arm here touches just the event/timer/epoll tables (plus
    /// per-task `cx`).
    fn dispatch_pollfds(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        sys: Sysno,
        args: &[u64; 6],
        mem: &mut GuestMemory,
    ) -> i64 {
        match sys {
            Sysno::Eventfd => self.sys_eventfd2(pf, cx, args[0], 0),
            Sysno::Eventfd2 => self.sys_eventfd2(pf, cx, args[0], args[1]),
            Sysno::TimerfdCreate => self.sys_timerfd_create(pf, cx, args[0], args[1]),
            Sysno::TimerfdSettime => {
                self.sys_timerfd_settime(pf, cx, args[0], args[1], args[2], args[3], mem)
            }
            Sysno::TimerfdGettime => self.sys_timerfd_gettime(pf, cx, args[0], args[1], mem),
            Sysno::EpollCreate | Sysno::EpollCreate1 => self.sys_epoll_create1(pf, cx, args[0]),
            Sysno::EpollCtl => self.sys_epoll_ctl(pf, cx, args[0], args[1], args[2], args[3], mem),
            // signalfd4(fd, mask, sizemask, flags): a real signal-reading fd. The
            // `fd` is a 32-bit int (`-1` = create), read via `as i32`.
            Sysno::Signalfd4 => {
                self.sys_signalfd4(pf, cx, i64::from(args[0] as i32), args[1], args[3], mem)
            }
            // POSIX message queues (see `mqueue.rs`); send/receive also signal
            // and wake, so they run under `sh` instead.
            Sysno::MqOpen => self.sys_mq_open(pf, cx, args, mem),
            Sysno::MqUnlink => self.sys_mq_unlink(pf, cx, args[0], mem),
            Sysno::MqNotify => self.sys_mq_notify(pf, cx, args[0], args[1], mem),
            Sysno::MqGetsetattr => self.sys_mq_getsetattr(pf, cx, args[0], args[1], args[2], mem),
            // Legacy x86-64 `signalfd(fd, mask, sizemask)`: signalfd4 with no flags.
            Sysno::Signalfd => {
                self.sys_signalfd4(pf, cx, i64::from(args[0] as i32), args[1], 0, mem)
            }
            // Unreachable: `dispatch_impl` only routes the syscalls above here.
            _ => unreachable!("dispatch_pollfds: {sys:?} is not a pollfds-only syscall"),
        }
    }

    /// The vfs-only syscalls (the filesystem hot path): called with `vfs` — and
    /// *only* `vfs` — held, so no `self.shared.lock()` may appear anywhere below
    /// (that would take sh after vfs and break the lock order). Every arm here
    /// touches just the mount table (plus per-task `cx`).
    #[allow(clippy::too_many_lines)]
    fn dispatch_vfs(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        sys: Sysno,
        args: &[u64; 6],
        mem: &mut GuestMemory,
    ) -> i64 {
        match sys {
            Sysno::Openat => self.sys_openat(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                args[3],
                mem,
            ),
            Sysno::Open => self.sys_openat(vfs, cx, AT_FDCWD, args[0], args[1], args[2], mem),
            Sysno::Openat2 => self.sys_openat2(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                args[3],
                mem,
            ),
            Sysno::Cachestat => {
                self.sys_cachestat(vfs, cx, args[0], args[1], args[2], args[3], mem)
            }
            Sysno::Creat => {
                const O_WRONLY_CREAT_TRUNC: u64 = 0o1101;
                self.sys_openat(
                    vfs,
                    cx,
                    AT_FDCWD,
                    args[0],
                    O_WRONLY_CREAT_TRUNC,
                    args[1],
                    mem,
                )
            }
            Sysno::Lseek => self.sys_lseek(vfs, cx, args[0], args[1] as i64, args[2]),
            Sysno::Pread64 => {
                let r = self.sys_pread(vfs, cx, args[0], args[1], args[2], args[3], mem);
                if r > 0 {
                    self.fsn_access_fd(vfs, cx, args[0]);
                }
                r
            }
            Sysno::Pwrite64 => {
                let r = self.sys_pwrite(vfs, cx, args[0], args[1], args[2], args[3], mem);
                if r > 0 {
                    self.fsn_modify_fd(vfs, cx, args[0]);
                }
                r
            }
            Sysno::Preadv => self.sys_preadv(vfs, cx, args[0], args[1], args[2], args[3], mem),
            Sysno::Pwritev => self.sys_pwritev(vfs, cx, args[0], args[1], args[2], args[3], mem),
            Sysno::Ftruncate => self.sys_ftruncate(vfs, cx, args[0], args[1]),
            Sysno::Truncate => self.sys_truncate(vfs, cx, args[0], args[1], mem),
            Sysno::Fallocate => {
                let r = self.sys_fallocate(vfs, cx, args[0], args[1], args[2], args[3]);
                if r == 0 {
                    self.fsn_modify_fd(vfs, cx, args[0]);
                }
                r
            }
            Sysno::CopyFileRange => self.sys_copy_file_range(vfs, cx, args, mem),
            Sysno::Link => self.sys_linkat(vfs, cx, AT_FDCWD, args[0], AT_FDCWD, args[1], 0, mem),
            Sysno::Linkat => self.sys_linkat(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                i64::from(args[2] as i32),
                args[3],
                args[4],
                mem,
            ),
            Sysno::Statx => self.sys_statx(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                args[3],
                args[4],
                mem,
            ),
            Sysno::Fstat => self.sys_fstat(vfs, cx, args[0], args[1], mem),
            Sysno::Newfstatat => self.sys_newfstatat(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                args[3],
                mem,
            ),
            Sysno::Stat => self.sys_newfstatat(vfs, cx, AT_FDCWD, args[0], args[1], 0, mem),
            Sysno::Lstat => {
                const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
                self.sys_newfstatat(
                    vfs,
                    cx,
                    AT_FDCWD,
                    args[0],
                    args[1],
                    AT_SYMLINK_NOFOLLOW,
                    mem,
                )
            }
            Sysno::Getdents64 | Sysno::Getdents => {
                let legacy = sys == Sysno::Getdents;
                let r = self.sys_getdents64(vfs, cx, args[0], args[1], args[2], legacy, mem);
                // Listing a directory is an access to it, at its end too.
                if r >= 0 {
                    self.fsn_access_fd(vfs, cx, args[0]);
                }
                r
            }
            Sysno::Chdir => self.sys_chdir(vfs, cx, args[0], mem),
            Sysno::Fchdir => self.sys_fchdir(vfs, cx, args[0]),
            Sysno::Statfs => self.sys_statfs(vfs, cx, args[0], args[1], mem),
            Sysno::Readlinkat => self.sys_readlinkat(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                args[3],
                mem,
            ),
            Sysno::Readlink => {
                self.sys_readlinkat(vfs, cx, AT_FDCWD, args[0], args[1], args[2], mem)
            }
            Sysno::Symlinkat => {
                self.sys_symlinkat(vfs, cx, args[0], i64::from(args[1] as i32), args[2], mem)
            }
            Sysno::Symlink => self.sys_symlinkat(vfs, cx, args[0], AT_FDCWD, args[1], mem),
            Sysno::Mkdirat => {
                self.sys_mkdirat(vfs, cx, i64::from(args[0] as i32), args[1], args[2], mem)
            }
            Sysno::Mkdir => self.sys_mkdirat(vfs, cx, AT_FDCWD, args[0], args[1], mem),
            Sysno::Utimensat => self.sys_utimensat(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                args[3],
                mem,
            ),
            // The pre-`utimensat` x86-64 spellings: `utime` takes a `struct
            // utimbuf` (whole seconds), `utimes`/`futimesat` a `timeval[2]`.
            Sysno::Utime => self.sys_utimes_legacy(vfs, cx, AT_FDCWD, args[0], args[1], true, mem),
            Sysno::Utimes => {
                self.sys_utimes_legacy(vfs, cx, AT_FDCWD, args[0], args[1], false, mem)
            }
            Sysno::Futimesat => self.sys_utimes_legacy(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                false,
                mem,
            ),
            // legacy chmod(path, mode) vs fchmodat(dirfd, path, mode, flags).
            Sysno::Chmod => self.sys_fchmodat(vfs, cx, AT_FDCWD, args[0], args[1], mem),
            Sysno::Fchmodat => {
                self.sys_fchmodat(vfs, cx, i64::from(args[0] as i32), args[1], args[2], mem)
            }
            Sysno::Fchmod => self.sys_fchmod(vfs, cx, args[0], args[1]),
            Sysno::Fchmodat2 => self.sys_fchmodat2(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                args[3],
                mem,
            ),
            // chown follows symlinks; lchown acts on the link (AT_SYMLINK_NOFOLLOW=0x100).
            Sysno::Chown => self.sys_fchownat(vfs, cx, AT_FDCWD, args[0], args[1], args[2], 0, mem),
            Sysno::Lchown => {
                self.sys_fchownat(vfs, cx, AT_FDCWD, args[0], args[1], args[2], 0x100, mem)
            }
            Sysno::Fchownat => self.sys_fchownat(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                args[3],
                args[4],
                mem,
            ),
            Sysno::Fchown => self.sys_fchown(vfs, cx, args[0], args[1], args[2]),
            // mknod(path, mode, dev); mknodat(dirfd, path, mode, dev). mkfifo is
            // glibc's mknod with S_IFIFO. `dev` is ignored (no device nodes).
            Sysno::Mknod => self.sys_mknodat(vfs, cx, AT_FDCWD, args[0], args[1], mem),
            Sysno::Mknodat => {
                self.sys_mknodat(vfs, cx, i64::from(args[0] as i32), args[1], args[2], mem)
            }
            Sysno::Faccessat => {
                self.sys_faccessat(vfs, cx, i64::from(args[0] as i32), args[1], args[2], 0, mem)
            }
            Sysno::Faccessat2 => self.sys_faccessat(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                args[3],
                mem,
            ),
            Sysno::Access => self.sys_faccessat(vfs, cx, AT_FDCWD, args[0], args[1], 0, mem),
            Sysno::Msync => self.sys_msync(vfs, args[0], args[1], args[2], mem),
            Sysno::Mount => self.sys_mount(vfs, cx, args, mem, None),
            Sysno::MountSetattr => self.sys_mount_setattr(vfs, cx, args, mem),
            // Extended attributes: the path / no-follow / fd / *at spellings all
            // lower onto one handler per operation (see `xattr.rs`).
            Sysno::Getxattr | Sysno::Lgetxattr | Sysno::Fgetxattr => {
                let t = xattr_target(sys, args[0]);
                self.sys_getxattr(vfs, cx, &t, args[1], args[2], args[3], mem)
            }
            Sysno::Setxattr | Sysno::Lsetxattr | Sysno::Fsetxattr => {
                let t = xattr_target(sys, args[0]);
                self.sys_setxattr(vfs, cx, &t, args[1], args[2], args[3], args[4], mem)
            }
            Sysno::Listxattr | Sysno::Llistxattr | Sysno::Flistxattr => {
                let t = xattr_target(sys, args[0]);
                self.sys_listxattr(vfs, cx, &t, args[1], args[2], mem)
            }
            Sysno::Removexattr | Sysno::Lremovexattr | Sysno::Fremovexattr => {
                let t = xattr_target(sys, args[0]);
                self.sys_removexattr(vfs, cx, &t, args[1], mem)
            }
            // (dirfd, path, at_flags, name, struct xattr_args *, usize)
            Sysno::Getxattrat | Sysno::Setxattrat => {
                let t = match xattr::XattrTarget::at(args[0], args[1], args[2]) {
                    Ok(t) => t,
                    Err(e) => return e,
                };
                let (value, size, flags) = match Self::read_xattr_args(mem, args[4], args[5]) {
                    Ok(a) => a,
                    Err(e) => return e,
                };
                if sys == Sysno::Setxattrat {
                    self.sys_setxattr(vfs, cx, &t, args[3], value, size, flags, mem)
                } else if flags != 0 {
                    err(Errno::EINVAL) // getxattrat takes no flags
                } else {
                    self.sys_getxattr(vfs, cx, &t, args[3], value, size, mem)
                }
            }
            // (dirfd, path, at_flags, list, size)
            Sysno::Listxattrat => match xattr::XattrTarget::at(args[0], args[1], args[2]) {
                Ok(t) => self.sys_listxattr(vfs, cx, &t, args[3], args[4], mem),
                Err(e) => e,
            },
            // (dirfd, path, at_flags, name)
            Sysno::Removexattrat => match xattr::XattrTarget::at(args[0], args[1], args[2]) {
                Ok(t) => self.sys_removexattr(vfs, cx, &t, args[3], mem),
                Err(e) => e,
            },
            // Unreachable: `dispatch_impl` only routes the syscalls above here.
            _ => unreachable!("dispatch_vfs: {sys:?} is not a vfs-only syscall"),
        }
    }

    /// The namespace-changing file syscalls (`unlink`/`rmdir`/`rename` and
    /// their `*at` forms), called with `sh` and `vfs` held, which keep open
    /// files reachable (see `orphan.rs`).
    fn dispatch_namespace(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        sys: Sysno,
        args: &[u64; 6],
        mem: &mut GuestMemory,
    ) -> i64 {
        const AT_REMOVEDIR: u64 = 0x200;
        match sys {
            Sysno::Unlinkat => {
                self.sys_unlink_keep_open(vfs, cx, i64::from(args[0] as i32), args[1], args[2], mem)
            }
            Sysno::Unlink => self.sys_unlink_keep_open(vfs, cx, AT_FDCWD, args[0], 0, mem),
            Sysno::Rmdir => self.sys_unlinkat(vfs, cx, AT_FDCWD, args[0], AT_REMOVEDIR, mem),
            // renameat has no flags; renameat2's flags are arg 4.
            Sysno::Renameat | Sysno::Renameat2 => self.sys_rename_keep_open(
                vfs,
                cx,
                i64::from(args[0] as i32),
                args[1],
                i64::from(args[2] as i32),
                args[3],
                if sys == Sysno::Renameat2 { args[4] } else { 0 },
                mem,
            ),
            Sysno::Rename => {
                self.sys_rename_keep_open(vfs, cx, AT_FDCWD, args[0], AT_FDCWD, args[1], 0, mem)
            }
            _ => unreachable!("dispatch_namespace: {sys:?} is not a namespace syscall"),
        }
    }

    /// The B1 syscall table: every syscall that touches `shared` (and nothing in
    /// the mount table), run with `sh` held. Unchanged from B1 except that the
    /// FS / fd-polymorphic / mmap-family arms moved to [`Self::dispatch_impl`]/
    /// [`Self::dispatch_vfs`]. A handler here that *also* needs the mount table
    /// (`execve`, `exit`, `munmap`, …) acquires `vfs` internally — always after
    /// `sh`, never before. Handlers that also touch `net`/`pipes` (the
    /// poll/select/epoll readiness scans, `bump_pipe`/`clone`'s pipe- and
    /// socket-refcount bumps) acquire them internally — always after `sh`
    /// (sh → net → pipes), never before.
    #[allow(clippy::too_many_lines)] // one arm per syscall; a flat table is clearest.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_shared(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        sys: Sysno,
        raw: u64,
        args: &[u64; 6],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        match sys {
            // `sched_yield` succeeds *and* ends the slice, so a sibling gets the
            // CPU — see [`Kernel::yield_now`].
            Sysno::SchedYield => {
                cx.yield_now = true;
                0
            }
            Sysno::Brk => self.sys_brk(cx, args[0], mem),
            // An `mseal`ed range can't be unmapped or remapped.
            Sysno::Munmap | Sysno::Mremap if Self::is_sealed(sh, cx, args[0], args[1]) => {
                err(Errno::EPERM)
            }
            Sysno::Munmap => self.sys_munmap(sh, cx, args[0], args[1], mem),
            Sysno::Mprotect => self.sys_mprotect_sealed(sh, cx, args[0], args[1], args[2], mem),
            Sysno::Mremap => {
                self.sys_mremap(sh, cx, args[0], args[1], args[2], args[3], args[4], mem)
            }
            Sysno::Madvise => self.sys_madvise(args[0], args[1], args[2], mem),
            Sysno::Mincore => self.sys_mincore(args[0], args[1], args[2], mem),
            Sysno::Uname => self.sys_uname(sh, cx, args[0], mem),
            // ClockGettime/Gettimeofday/ClockGetres/Time are handled in the fast
            // `dispatch_impl` table (they never reach here). nanosleep's interval
            // is relative (no clock/flags); clock_nanosleep carries a clock id and
            // flags (TIMER_ABSTIME).
            // Real-time timers (ITIMER_REAL) → SIGALRM.
            Sysno::Alarm => self.sys_alarm(cx, args[0]),
            // POSIX timers (see `ptimer.rs`).
            Sysno::TimerCreate => self.sys_timer_create(sh, cx, args[0], args[1], args[2], mem),
            Sysno::TimerSettime => {
                self.sys_timer_settime(sh, cx, args[0], args[1], args[2], args[3], mem)
            }
            Sysno::TimerGettime => self.sys_timer_gettime(sh, cx, args[0], args[1], mem),
            Sysno::TimerGetoverrun => self.sys_timer_getoverrun(sh, cx, args[0]),
            Sysno::TimerDelete => self.sys_timer_delete(sh, cx, args[0]),
            Sysno::MqTimedsend => self.sys_mq_timedsend(sh, cx, args, mem),
            Sysno::MqTimedreceive => self.sys_mq_timedreceive(sh, cx, args, mem),
            // System V IPC (see `ipc.rs`).
            Sysno::Msgget => self.sys_msgget(sh, cx, args[0], args[1]),
            Sysno::Msgsnd
            | Sysno::Msgrcv
            | Sysno::Msgctl
            | Sysno::Semop
            | Sysno::Semtimedop
            | Sysno::Semctl
            | Sysno::Shmat
            | Sysno::Shmctl
                if sh.ipc_is_foreign(cx, args[0] as i32) =>
            {
                err(Errno::EINVAL)
            }
            Sysno::Msgsnd => self.sys_msgsnd(sh, cx, args, mem),
            Sysno::Msgrcv => self.sys_msgrcv(sh, cx, args, mem),
            Sysno::Msgctl => self.sys_msgctl(sh, cx, args[0], args[1], args[2], mem),
            Sysno::Semget => self.sys_semget(sh, cx, args[0], args[1], args[2]),
            Sysno::Semop => self.sys_semtimedop(sh, cx, args, 0, mem),
            Sysno::Semtimedop => self.sys_semtimedop(sh, cx, args, args[3], mem),
            Sysno::Semctl => self.sys_semctl(sh, cx, args, mem),
            Sysno::Shmget => self.sys_shmget(sh, cx, args[0], args[1], args[2], mem),
            Sysno::Shmat => self.sys_shmat(sh, cx, args[0], args[1], args[2], mem),
            Sysno::Shmdt => self.sys_shmdt(sh, cx, args[0], mem),
            Sysno::Shmctl => self.sys_shmctl(sh, cx, args[0], args[1], args[2], mem),
            // Cross-process: pidfds, kcmp, process_vm_* (see `procx.rs`).
            Sysno::PidfdOpen => self.sys_pidfd_open(sh, cx, args[0], args[1]),
            Sysno::PidfdSendSignal => {
                self.sys_pidfd_send_signal(sh, cx, args[0], args[1], args[2], args[3], mem)
            }
            Sysno::PidfdGetfd => self.sys_pidfd_getfd(sh, cx, args[0], args[1], args[2]),
            Sysno::Kcmp => self.sys_kcmp(sh, cx, args[0], args[1], args[2], args[3], args[4]),
            Sysno::ProcessVmReadv => self.sys_process_vm(sh, cx, args, false, mem),
            Sysno::ProcessVmWritev => self.sys_process_vm(sh, cx, args, true, mem),
            Sysno::ProcessMadvise => {
                self.sys_process_madvise(sh, cx, args[0], args[1], args[2], args[3], args[4], mem)
            }
            Sysno::ProcessMrelease => self.sys_process_mrelease(sh, cx, args[0], args[1]),
            Sysno::Setitimer => self.sys_setitimer(cx, args[0], args[1], args[2], mem),
            Sysno::Getitimer => self.sys_getitimer(cx, args[0], args[1], mem),
            Sysno::Nanosleep => self.sys_nanosleep(sh, cx, 1, 0, args[0], args[1], mem),
            Sysno::ClockNanosleep => {
                self.sys_nanosleep(sh, cx, args[0], args[1], args[2], args[3], mem)
            }
            // The guest does not own the host clock: refuse to set it.
            Sysno::Settimeofday => err(Errno::EPERM),
            Sysno::ClockSettime => self.sys_clock_settime(sh, cx, args[0], args[1], mem),
            Sysno::Ptrace => self.sys_ptrace(sh, cx, args, mem),
            // Closing the last descriptor of an unlinked file deletes it.
            // Closing a descriptor drops the locks it carried, and closing the
            // last descriptor of an unlinked file deletes it.
            Sysno::Close => {
                let closed = cx.cur.fds.get(args[0] as i32).cloned();
                // A nonzero `SO_LINGER` on the last fd of a connection to the
                // host: wait (until the peer acknowledged everything, or the
                // timeout) before closing. A signal ends the wait, and the
                // close goes ahead, as on Linux.
                if let Some(f @ Fd::Socket { .. }) = &closed
                    && self.first_handled_signal(cx).is_none()
                    && let Some(wake) = self.net.lock().unwrap().linger_step(f, poll::now_ns())
                {
                    cx.cur.wake_deadline = Some(wake);
                    cx.block = true;
                    return 0;
                }
                let r = self.sys_close(cx, args[0] as i32);
                if let Some(f) = closed {
                    self.release_fd_locks(sh, cx, &f);
                    self.fsn_fd_closed_unlocked(cx, &f);
                }
                self.reap_orphans_locked(cx);
                r
            }
            Sysno::CloseRange => self.sys_close_range(sh, cx, args[0], args[1], args[2]),
            // Credentials: the VM starts as root but a process may drop
            // privileges; the ids are tracked per task (see `Creds`).
            Sysno::Getuid => i64::from(cx.cur.creds.ruid),
            Sysno::Geteuid => i64::from(cx.cur.creds.euid),
            Sysno::Getgid => i64::from(cx.cur.creds.rgid),
            Sysno::Getegid => i64::from(cx.cur.creds.egid),
            Sysno::Getresuid => {
                let c = cx.cur.creds;
                self.sys_getres_id([c.ruid, c.euid, c.suid], args[0], args[1], args[2], mem)
            }
            Sysno::Getresgid => {
                let c = cx.cur.creds;
                self.sys_getres_id([c.rgid, c.egid, c.sgid], args[0], args[1], args[2], mem)
            }
            Sysno::Setuid => self.sys_setuid(cx, args[0] as u32),
            Sysno::Setgid => self.sys_setgid(cx, args[0] as u32),
            Sysno::Setreuid => self.sys_setreuid(cx, args[0], args[1]),
            Sysno::Setregid => self.sys_setregid(cx, args[0], args[1]),
            Sysno::Setresuid => self.sys_setresuid(cx, args[0], args[1], args[2]),
            Sysno::Setresgid => self.sys_setresgid(cx, args[0], args[1], args[2]),
            Sysno::Setfsuid => self.sys_setfsuid(cx, args[0]),
            Sysno::Setfsgid => self.sys_setfsgid(cx, args[0]),
            // Process groups / sessions.
            Sysno::Setpgid => self.sys_setpgid(sh, cx, args[0] as i32, args[1] as i32),
            Sysno::Getpgid => self.sys_getpgid(sh, cx, args[0] as i32),
            Sysno::Getpgrp => i64::from(pgid_of(&cx.cur)),
            Sysno::Setsid => self.sys_setsid(cx),
            Sysno::Getsid => self.sys_getsid(sh, cx, args[0] as i32),
            // Process lifecycle.
            Sysno::Waitid => self.sys_waitid(
                sh,
                cx,
                args[0],
                i64::from(args[1] as i32),
                args[2],
                args[3],
                args[4],
                mem,
            ),
            Sysno::Clone3 => self.sys_clone3(sh, cx, args[0], args[1], vcpu, mem),
            Sysno::Execveat => self.sys_execveat(
                sh,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                args[3],
                args[4],
                vcpu,
                mem,
            ),
            // restart_syscall resumes a sleep (see `sys_restart_syscall`,
            // before the locks); with nothing to resume, it fails.
            Sysno::RestartSyscall => err(Errno::EINTR),
            // pause() blocks until a signal; with our minimal signal delivery
            // it simply parks (the guest re-traps).
            Sysno::Pause => {
                cx.block = true;
                cx.restartable = false; // pause() always returns -EINTR when caught
                0
            }
            Sysno::Getcwd => self.sys_getcwd(cx, args[0], args[1], mem),
            Sysno::Fstatfs => self.sys_fstatfs(cx, args[0], args[1], mem),
            Sysno::Umask => Self::sys_umask(cx, args[0]),
            Sysno::Fsync | Sysno::Fdatasync => self.sys_fsync(cx, args[0], false),
            Sysno::Syncfs => self.sys_fsync(cx, args[0], true),
            Sysno::SyncFileRange => {
                self.sys_sync_file_range(cx, args[0], args[1] as i64, args[2] as i64, args[3])
            }
            Sysno::Getrandom => self.sys_getrandom(args[0], args[1], args[2], mem),
            // mlock/munlock/mlock2(addr, len[, flags]) and mlockall: nothing is
            // ever paged out, so a lock only matters to RLIMIT_MEMLOCK, which is
            // charged and enforced as on Linux.
            Sysno::Mlock | Sysno::Munlock | Sysno::Mlock2 => self.sys_mlock(cx, sys, args, mem),
            Sysno::Mlockall => self.sys_mlockall(cx, args[0], mem),
            Sysno::Munlockall => {
                mem.unlock_all();
                0
            }
            Sysno::Ioctl => self.sys_ioctl(sh, cx, args[0], args[1], args[2], mem),
            Sysno::Fcntl => self.sys_fcntl(sh, cx, args[0], args[1], args[2], mem),
            Sysno::Flock => self.sys_flock(sh, cx, args[0], args[1]),
            // (A wait that blocks is one a wake ends by name: see
            // `ProcInfo::futex_asleep`.)
            Sysno::Futex => {
                let ret = self.sys_futex(sh, cx, args, mem);
                cx.cur.futex_asleep = cx.block;
                ret
            }
            Sysno::FutexWaitv => {
                let ret = self.sys_futex_waitv(sh, cx, args, mem);
                cx.cur.futex_asleep = cx.block;
                ret
            }
            Sysno::FutexWake => self.sys_futex2_wake(sh, cx, args, mem),
            Sysno::FutexWait => {
                let ret = self.sys_futex2_wait(sh, cx, args, mem);
                cx.cur.futex_asleep = cx.block;
                ret
            }
            Sysno::FutexRequeue => self.sys_futex2_requeue(sh, cx, args, mem),
            // Event-notification / readiness scans. `sh` stays held (outermost)
            // by this dispatcher; each scan additionally acquires
            // net → pipes → pollfds internally (order sh → net → pipes →
            // pollfds), so it takes no `sh` param. The pure eventfd/timerfd/
            // epoll-setup syscalls are pollfds-only and routed via
            // `dispatch_pollfds` in `dispatch_impl` (they never touch `sh`).
            Sysno::Poll => self.sys_poll(cx, args[0], args[1], args[2] as i64, mem),
            Sysno::Ppoll => self.sys_ppoll(cx, args[0], args[1], args[2], args[3], args[4], mem),
            Sysno::Select => self.sys_select(cx, args[0], args[1], args[2], args[3], args[4], mem),
            Sysno::Pselect6 => self.sys_pselect6(
                cx, args[0], args[1], args[2], args[3], args[4], args[5], mem,
            ),
            Sysno::EpollWait => {
                self.sys_epoll_wait(cx, args[0], args[1], args[2], args[3] as i64, mem)
            }
            // epoll_pwait/pwait2 carry a sigmask (arg 4, a direct sigset pointer)
            // installed for the wait, exactly like ppoll.
            Sysno::EpollPwait => {
                poll::install_poll_sigmask(cx, args[4], mem);
                self.sys_epoll_wait(cx, args[0], args[1], args[2], args[3] as i64, mem)
            }
            Sysno::EpollPwait2 => {
                poll::install_poll_sigmask(cx, args[4], mem);
                self.sys_epoll_pwait2(cx, args[0], args[1], args[2], args[3], mem)
            }
            Sysno::Dup => self.sys_dup(cx, args[0]),
            // dup2 has no flags (pass 0); dup3's 3rd arg is O_CLOEXEC.
            Sysno::Dup2 | Sysno::Dup3 => {
                let replaced = cx.cur.fds.get(args[1] as i32).cloned();
                let r = if sys == Sysno::Dup3 {
                    self.sys_dup2(cx, args[0], args[1], args[2], true)
                } else {
                    self.sys_dup2(cx, args[0], args[1], 0, false)
                };
                if r >= 0
                    && args[0] != args[1]
                    && let Some(f) = replaced
                {
                    self.release_fd_locks(sh, cx, &f);
                    // (`f` is the reference that tells whether the
                    // description went with the descriptor.)
                    self.fsn_fd_closed_unlocked(cx, &f);
                }
                self.reap_orphans_locked(cx);
                r
            }
            Sysno::Clone => self.sys_clone(sh, cx, args, vcpu, mem),
            // x86-64's legacy spellings of clone: `fork` is
            // `clone(SIGCHLD, ...)`, `vfork` is `clone(CLONE_VM|CLONE_VFORK|
            // SIGCHLD, ...)` — aarch64 never had either as its own syscall.
            Sysno::Fork => self.sys_clone(sh, cx, &[0x11, 0, 0, 0, 0, 0], vcpu, mem),
            Sysno::Vfork => self.sys_clone(sh, cx, &[0x4111, 0, 0, 0, 0, 0], vcpu, mem),
            Sysno::Execve => self.sys_execve(sh, cx, args[0], args[1], args[2], vcpu, mem),
            // `pid` is a 32-bit int: `as i32 as i64` sign-extends a `-1` the guest
            // passed as a zero-extended `0xFFFF_FFFF` (else `waitpid(-1)` breaks).
            // WNOHANG | WUNTRACED | WCONTINUED | __WNOTHREAD | __WALL | __WCLONE.
            Sysno::Wait4 if args[2] & !(1 | 2 | 8 | 0xe000_0000) != 0 => err(Errno::EINVAL),
            Sysno::Wait4 => self.sys_wait4(
                sh,
                cx,
                i64::from(args[0] as i32),
                args[1],
                args[2],
                args[3],
                mem,
            ),
            Sysno::Exit => self.sys_exit(sh, cx, args[0] as i32, mem),
            Sysno::ExitGroup => self.sys_exit_group(sh, cx, args[0] as i32, mem),
            // The rt_sig* calls take the kernel sigset size, which must be 8.
            Sysno::RtSigaction | Sysno::RtSigprocmask | Sysno::RtSigtimedwait if args[3] != 8 => {
                err(Errno::EINVAL)
            }
            Sysno::RtSigsuspend if args[1] != 8 => err(Errno::EINVAL),
            Sysno::RtSigaction => self.sys_rt_sigaction(cx, args[0], args[1], args[2], mem),
            Sysno::Sigaltstack => self.sys_sigaltstack(cx, args[0], args[1], vcpu.sp(), mem),
            Sysno::RtSigreturn => {
                // Nothing to resume by `restart_syscall` from here on.
                cx.cur.restart_block = None;
                self.sys_rt_sigreturn(cx, vcpu, mem);
                // The return value is whatever the restored context's rax holds;
                // it was just written into the vcpu, so don't overwrite it.
                cx.exec_ok = true;
                0
            }
            Sysno::RtSigprocmask => self.sys_rt_sigprocmask(cx, args[0], args[1], args[2], mem),
            Sysno::RtSigsuspend => self.sys_rt_sigsuspend(cx, args[0], mem),
            Sysno::RtSigpending => self.sys_rt_sigpending(cx, args[0], mem),
            Sysno::RtSigtimedwait => self.sys_rt_sigtimedwait(cx, args[0], args[1], args[2], mem),
            // `pid`/`tid` is a 32-bit int: `as i32 as i64` recovers a negative
            // `kill(-pgrp)` the guest passed zero-extended as `0xFFFF_FFFF`.
            Sysno::Kill => self.sys_kill(sh, cx, i64::from(args[0] as i32), args[1]),
            Sysno::Tkill => self.sys_tkill(sh, cx, i64::from(args[0] as i32), args[1]),
            Sysno::Tgkill | Sysno::RtTgsigqueueinfo => {
                let (group, tid) = (args[0] as i32, args[1] as i32);
                if group <= 0 || tid <= 0 {
                    return err(Errno::EINVAL);
                }
                if procx::find_proc(sh, cx, tid).is_none_or(|p| p.tgid != group) {
                    return err(Errno::ESRCH);
                }
                if sys == Sysno::Tgkill {
                    self.sys_tkill(sh, cx, i64::from(tid), args[2])
                } else {
                    self.sys_rt_sigqueueinfo(sh, cx, i64::from(tid), args[2], args[3], mem)
                }
            }
            // sigqueue/pthread_sigqueue: deliver the signal and carry its
            // siginfo (si_code/si_value) so an SA_SIGINFO handler sees the real
            // payload. tgsigqueueinfo targets a tid (args: tgid, tid, sig, uinfo).
            Sysno::RtSigqueueinfo => {
                self.sys_rt_sigqueueinfo(sh, cx, i64::from(args[0] as i32), args[1], args[2], mem)
            }
            // getpid = thread-group id; gettid = this task's id.
            Sysno::Getpid => i64::from(cx.cur.tgid),
            Sysno::Gettid => i64::from(cx.cur.pid),
            // set_tid_address records the CHILD_CLEARTID word and returns the tid.
            Sysno::SetTidAddress => {
                cx.cur.clear_child_tid = args[0];
                i64::from(cx.cur.pid)
            }
            Sysno::Getppid => i64::from(cx.cur.ppid),
            // Resource / scheduling / process-attribute syscalls (see
            // `ProcInfo::sched_policy` for what the scheduler makes of them).
            Sysno::SchedGetaffinity => {
                self.sys_sched_getaffinity(sh, cx, args[0], args[1], args[2], mem)
            }
            Sysno::SchedSetaffinity => {
                self.sys_sched_setaffinity(sh, cx, args[0], args[1], args[2], mem)
            }
            Sysno::SchedGetparam => {
                sys_misc::sys_sched_getparam(cx.cur.sched_priority, args[1], mem)
            }
            Sysno::SchedGetscheduler => i64::from(cx.cur.sched_policy),
            Sysno::SchedSetscheduler => {
                let r = self.sys_sched_setscheduler(sh, cx, args[0], args[1], args[2], mem);
                self.note_sched_change(r);
                r
            }
            Sysno::SchedGetPriorityMax => self.sys_sched_priority_bound(args[0], true),
            Sysno::SchedGetPriorityMin => self.sys_sched_priority_bound(args[0], false),
            Sysno::Getrusage => self.sys_getrusage(cx, args[0], args[1], mem),
            Sysno::Sysinfo => {
                sys_misc::sys_sysinfo(args[0], self.resources.memory_usage(), self.uptime(cx), mem)
            }
            Sysno::Times => self.sys_times(cx, args[0], mem),
            Sysno::Getcpu => sys_misc::sys_getcpu(cx.cur.cpu, args[0], args[1], mem),
            Sysno::Capget => self.sys_capget(sh, cx, args[0], args[1], mem),
            Sysno::Capset => self.sys_capset(cx, args[0], args[1], mem),
            // Scheduling / I/O priority / NUMA / pkeys / sealing / rseq /
            // membarrier / clock discipline / names / robust list / namespaces
            // (see `attrs.rs`).
            Sysno::SchedSetparam => {
                let r = self.sys_sched_setparam(sh, cx, args[0], args[1], mem);
                self.note_sched_change(r);
                r
            }
            Sysno::SchedRrGetInterval => {
                self.sys_sched_rr_get_interval(sh, cx, args[0], args[1], mem)
            }
            Sysno::SchedSetattr => {
                let r = self.sys_sched_setattr(sh, cx, args[0], args[1], args[2], mem);
                self.note_sched_change(r);
                r
            }
            Sysno::SchedGetattr => {
                self.sys_sched_getattr(sh, cx, args[0], args[1], args[2], args[3], mem)
            }
            Sysno::IoprioSet => self.sys_ioprio(sh, cx, args[0], args[1], Some(args[2])),
            Sysno::IoprioGet => self.sys_ioprio(sh, cx, args[0], args[1], None),
            Sysno::SetMempolicy => self.sys_set_mempolicy(cx, args[0], args[1], args[2], mem),
            Sysno::GetMempolicy => {
                self.sys_get_mempolicy(cx, args[0], args[1], args[2], args[3], args[4], mem)
            }
            Sysno::Mbind => self.sys_mbind(args, mem),
            Sysno::MovePages => self.sys_move_pages(sh, cx, args, mem),
            // migrate_pages(pid, maxnode, old, new): every page is already on
            // the one node; the count of pages that could not move is 0.
            Sysno::MigratePages => match (
                attrs_check_pid(sh, cx, args[0]),
                attrs_nodes_ok(mem, args[2], args[1]),
                attrs_nodes_ok(mem, args[3], args[1]),
            ) {
                (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => e,
                _ => 0,
            },
            // set_mempolicy_home_node(start, len, home_node, flags): only node 0
            // exists; ranges without an explicit bind policy are skipped (0).
            Sysno::SetMempolicyHomeNode => {
                if args[3] != 0 || args[2] != 0 || !args[0].is_multiple_of(PAGE_SIZE) {
                    err(Errno::EINVAL)
                } else {
                    0
                }
            }
            Sysno::PkeyAlloc => self.sys_pkey_alloc(args[0], args[1]),
            Sysno::PkeyMprotect => self.sys_pkey_mprotect(sh, cx, args, mem),
            Sysno::Mseal => self.sys_mseal(sh, cx, args[0], args[1], args[2], mem),
            Sysno::Membarrier => self.sys_membarrier(sh, cx, args[0], args[1], mem),
            Sysno::Rseq => self.sys_rseq(cx, args[0], args[1], args[2], args[3], mem),
            Sysno::Adjtimex => self.sys_adjtimex(0, args[0], mem),
            Sysno::ClockAdjtime => self.sys_adjtimex(args[0], args[1], mem),
            Sysno::Personality => self.sys_personality(cx, args[0], vcpu),
            Sysno::Sethostname => self.sys_setname(sh, cx, args[0], args[1], false, mem),
            Sysno::Setdomainname => self.sys_setname(sh, cx, args[0], args[1], true, mem),
            Sysno::SetRobustList => self.sys_robust_list(sh, cx, args, false, mem),
            Sysno::GetRobustList => self.sys_robust_list(sh, cx, args, true, mem),
            Sysno::Unshare => self.sys_unshare(sh, cx, args[0]),
            Sysno::Umount2 => self.sys_umount2(sh, cx, args[0], args[1], mem),
            Sysno::Chroot => {
                let mut vfs = self.vfs_for(cx);
                self.sys_chroot(&mut vfs, cx, args[0], mem)
            }
            Sysno::PivotRoot => self.sys_pivot_root(sh, cx, args[0], args[1], mem),
            Sysno::Seccomp => self.sys_seccomp(sh, cx, args[0], args[1], args[2], mem),
            Sysno::Setns => self.sys_setns(sh, cx, args[0], args[1]),
            Sysno::Ustat => self.sys_ustat(args[1], mem),
            Sysno::Sysfs => self.sys_sysfs(args[0], args[1], args[2], mem),
            // vhangup: hang up the controlling terminal — needs
            // CAP_SYS_TTY_CONFIG; for root a no-op (the session's tty is the
            // host's or an in-VM pty that the caller is about to reopen).
            Sysno::Vhangup => {
                if Self::capable(cx, caps::CAP_SYS_TTY_CONFIG) {
                    0
                } else {
                    err(Errno::EPERM)
                }
            }
            Sysno::Iopl => self.sys_ioport(args, false),
            Sysno::Ioperm => self.sys_ioport(args, true),
            // pkey_free: no key was ever allocated. remap_file_pages: Linux
            // emulates it only on MAP_SHARED file mappings (it is deprecated);
            // nixvm's file mappings are private copies, so the call can only be
            // refused as for any other mapping.
            Sysno::PkeyFree | Sysno::RemapFilePages => err(Errno::EINVAL),
            Sysno::Prlimit64 => {
                self.sys_prlimit64(sh, cx, args[0] as i32, args[1], args[2], args[3], mem)
            }
            Sysno::Getrlimit => self.sys_prlimit64(sh, cx, 0, args[0], 0, args[1], mem),
            Sysno::Setrlimit => self.sys_prlimit64(sh, cx, 0, args[0], args[1], 0, mem),
            Sysno::Prctl => match Self::prctl_pauth(args, vcpu) {
                Some(r) => r,
                None => self.sys_prctl(cx, args, mem),
            },
            // getpriority returns the kernel ABI value 20 - nice (glibc converts
            // it back to the nice value); setpriority records the nice.
            Sysno::Getpriority => self.sys_getpriority(sh, cx, args[0], args[1]),
            Sysno::Setpriority => {
                self.sys_setpriority(sh, cx, args[0], args[1], i64::from(args[2] as i32))
            }
            // arch_prctl(ARCH_SET_FS) — how an x86-64 guest installs its TLS
            // register (FS.base; aarch64 uses the MSR-like TPIDR_EL0 via
            // CLONE_SETTLS instead, so this arm only ever fires for x86-64).
            // The GS and GET_* subcommands aren't modeled.
            Sysno::ArchPrctl => self.sys_arch_prctl(cx, args[0], args[1], vcpu, mem),
            // The GDT TLS entries, through the i386 entry only: the x86-64
            // table's numbers for these are `sys_ni_syscall` (ENOSYS, below).
            Sysno::SetThreadArea if cx.ia32 => Self::sys_set_thread_area(args[0], vcpu, mem),
            // The process's LDT, from either entry (CONFIG_MODIFY_LDT_SYSCALL).
            Sysno::ModifyLdt => Self::sys_modify_ldt(args[0], args[1], args[2], mem),
            Sysno::GetThreadArea if cx.ia32 => Self::sys_get_thread_area(args[0], vcpu, mem),
            Sysno::Sync => {
                // sync(2) covers all mounts and has no error return.
                self.write_back_all_stores(&mut self.vfs_for(cx), None);
                #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
                {
                    let tables = self.vfs_for(cx).snapshot_tables();
                    for (_, fs) in tables.filesystems {
                        if let Some(disk) = fs.lock().unwrap().as_qcow2_mut() {
                            let _ = disk.sync();
                        }
                    }
                }
                0
            }
            Sysno::Bpf => self.device_bpf(cx, args, mem),
            Sysno::Setgroups => self.sys_setgroups(cx, args[0], args[1], mem),
            Sysno::Getgroups => self.sys_getgroups(cx, args[0], args[1], mem),
            Sysno::Syslog => self.sys_syslog(cx, args[0], args[1], args[2], mem),
            // readahead(fd, off, count) / fadvise64(fd, off, len, advice):
            // hints with nothing to act on in memory, after Linux's checks.
            Sysno::Readahead | Sysno::Fadvise64 => match cx.cur.fds.get(args[0] as i32) {
                None => err(Errno::EBADF),
                Some(Fd::PipeRead(..) | Fd::PipeWrite(..)) if sys == Sysno::Fadvise64 => {
                    err(Errno::ESPIPE)
                }
                // A length below zero is refused whatever the advice.
                Some(_) if sys == Sysno::Fadvise64 && (args[2] as i64) < 0 => err(Errno::EINVAL),
                // POSIX_FADV_DONTNEED drops the range from the page cache.
                Some(Fd::File { path, .. }) if sys == Sysno::Fadvise64 && args[3] == 4 => {
                    let path = path.clone();
                    let (off, len) = (args[1], args[2]);
                    let end = if len == 0 {
                        u64::MAX
                    } else {
                        off.saturating_add(len) / 4096
                    };
                    Self::cache_drop(&mut self.vfs_for(cx), &path.get(), off.div_ceil(4096), end);
                    0
                }
                Some(Fd::File { .. }) if sys == Sysno::Readahead || args[3] <= 5 => 0,
                Some(Fd::Dir { .. }) if sys == Sysno::Fadvise64 && args[3] <= 5 => 0,
                _ => err(Errno::EINVAL),
            },
            _ => {
                // Known-but-refused syscalls answer their documented errno and
                // stay out of the unknown ledger.
                if let Some(ret) = self.sys_unavailable(sys, args) {
                    return ret;
                }
                *sh.unsupported.entry(raw).or_default() += 1;
                err(Errno::ENOSYS)
            }
        }
    }

    // ---- process lifecycle ------------------------------------------------

    /// `clone(flags, stack, ...)` — the one primitive behind both `fork` (a new
    /// process with a copied address space) and `pthread_create` (a thread that
    /// shares the caller's address space).
    ///
    /// `CLONE_VM` shares the address space (the new task's `mm` points at the
    /// same [`Kernel::spaces`] slot); otherwise the space is copied. The one
    /// exception is `vfork` (`CLONE_VM | CLONE_VFORK`, no `CLONE_THREAD`), which
    /// is copied anyway — see the `is_vfork` comment below. `CLONE_THREAD`
    /// puts the new task in the caller's thread group (shared `tgid`, distinct
    /// `pid`/tid, not reaped by `wait4`). `CLONE_SETTLS` seeds the thread pointer;
    /// the `*_SETTID`/`CHILD_CLEARTID` flags write/clear the tid words musl's
    /// pthread layer relies on. `CLONE_FILES` shares the fd table (every pthread
    /// sets it); without it — fork — the child gets a private copy.
    fn sys_clone(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        args: &[u64; 6],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        let flags = args[0];
        let stack = args[1];
        // clone's tls/child_tid argument order differs by arch:
        //   aarch64: clone(flags, stack, parent_tid, tls, child_tid)
        //   x86-64:  clone(flags, stack, parent_tid, child_tid, tls)
        let parent_tid = args[2];
        let (tls, child_tid) = match self.arch {
            Arch::X86_64 => (args[4], args[3]),
            Arch::Aarch64 => (args[3], args[4]),
        };
        // Legacy `clone` packs the child's termination signal into the low byte
        // of `flags`, and `CLONE_PIDFD` reuses the `parent_tid` pointer as the
        // pidfd output (so it is mutually exclusive with `CLONE_PARENT_SETTID`,
        // which also writes through `parent_tid` — EINVAL together, as on
        // Linux). `clone3` splits both out; we lower legacy to the same
        // normalized [`CloneArgs`].
        if flags & CLONE_PIDFD != 0 && flags & CLONE_PARENT_SETTID != 0 {
            return err(Errno::EINVAL);
        }
        let ca = CloneArgs {
            flags: flags & !0xff,
            stack_ptr: stack,
            parent_tid,
            child_tid,
            tls,
            exit_signal: flags & 0xff,
            pidfd_ptr: if flags & CLONE_PIDFD != 0 {
                parent_tid
            } else {
                0
            },
            cgroup: None,
        };
        self.do_clone(sh, cx, &ca, vcpu, mem)
    }

    /// The shared `clone`/`clone3` core: create a task per the fully-decoded
    /// [`CloneArgs`], implementing every flag nixvm honors and gracefully
    /// accepting the rest. Returns the child pid, or a negative errno.
    #[allow(clippy::too_many_lines)]
    fn do_clone(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        ca: &CloneArgs,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        let flags = ca.flags;
        let stack = ca.stack_ptr;
        let parent_tid = ca.parent_tid;
        let child_tid = ca.child_tid;
        let tls = ca.tls;
        // An unknown high bit is a malformed request — Linux rejects it EINVAL.
        // (`CLONE_ALL_FLAGS` already spans the two clone3-only flags, so a valid
        // `CLONE_INTO_CGROUP`/`CLONE_CLEAR_SIGHAND` is not caught here.)
        if flags & !CLONE_ALL_FLAGS != 0 {
            return err(Errno::EINVAL);
        }
        // Linux's copy_process() consistency rules: a new mount or user
        // namespace can't share the fs context; a thread shares the handler
        // table, and a shared handler table needs a shared address space.
        if (flags & CLONE_FS != 0 && flags & (CLONE_NEWNS | CLONE_NEWUSER) != 0)
            || (flags & CLONE_THREAD != 0 && flags & CLONE_SIGHAND == 0)
            || (flags & CLONE_SIGHAND != 0 && flags & CLONE_VM == 0)
            || (flags & CLONE_SIGHAND != 0 && flags & CLONE_CLEAR_SIGHAND != 0)
        {
            return err(Errno::EINVAL);
        }
        // An x86-64 thread pointer is a user address, as `ARCH_SET_FS`'s
        // (`set_new_tls` is `do_arch_prctl_64`).
        if flags & CLONE_SETTLS != 0
            && self.arch == Arch::X86_64
            && !cx.ia32
            && tls >= sys_misc::X86_TASK_SIZE_MAX
        {
            return err(Errno::EPERM);
        }
        // Resources first, before anything changes: a task that can't be created
        // fails with EAGAIN and leaves the caller exactly as it was.
        sh.reap_unwaited_zombies(cx);
        // RLIMIT_NPROC counts every task of the user. Root is exempt, as on Linux.
        if cx.cur.creds.ruid != 0 {
            let uid = cx.cur.creds.ruid;
            let tasks = sh.procs.iter().flatten();
            let mine = tasks.filter(|p| p.info.creds.ruid == uid).count() as u64;
            if mine + 1 >= cx.cur.rlimits.soft(sys_misc::RLIMIT_NPROC) {
                return err(Errno::EAGAIN);
            }
        }
        let max_tasks = self.max_tasks.load(std::sync::atomic::Ordering::Relaxed);
        if sh.procs.iter().flatten().count() >= max_tasks {
            return err(Errno::EAGAIN);
        }
        // A thread stays in its process's PID namespace, so it can't start one, and
        // can't be created once `unshare` set a different one aside for children.
        if is_thread_flags_conflict(flags, &cx.cur.ns) {
            return err(Errno::EINVAL);
        }
        const NEEDS_PRIVILEGE: u64 = ns::CLONE_NEWNS
            | ns::CLONE_NEWCGROUP
            | ns::CLONE_NEWUTS
            | ns::CLONE_NEWIPC
            | ns::CLONE_NEWPID
            | ns::CLONE_NEWNET;
        // A new user namespace needs no privilege, and gives what the rest need.
        if flags & NEEDS_PRIVILEGE != 0
            && !cx.cur.caps.has(caps::CAP_SYS_ADMIN)
            && flags & ns::CLONE_NEWUSER == 0
        {
            return err(Errno::EPERM);
        }
        if flags & ns::CLONE_NEWUSER != 0 && &*cx.cur.root.get() != "/" {
            return err(Errno::EPERM);
        }
        let child_ns = match sh.namespaces_for_clone(cx, flags & !ns::CLONE_NEWTIME) {
            Ok(ns) => ns,
            Err(e) => return e,
        };
        if child_ns.pid != cx.cur.ns.pid_for_children
            && let Err(e) = self.new_pid_namespace(sh, cx, child_ns.pid, cx.cur.ns.pid_for_children)
        {
            return e;
        }
        if !self.pids.lock().unwrap().accepts_tasks(child_ns.pid) {
            return err(Errno::ENOMEM);
        }
        if let Err(e) = self.cgroup_can_fork(cx, ca.cgroup, ca.flags & CLONE_THREAD != 0) {
            return e;
        }
        let Ok(mut child_vcpu) = vcpu.fork() else {
            return err(Errno::EAGAIN);
        };
        // `vfork` (CLONE_VM | CLONE_VFORK, no CLONE_THREAD) asks to *borrow* the
        // parent's address space, relying on real page tables: the child runs in
        // it only until it `execve`s (which installs a fresh mm) or `_exit`s,
        // with the parent frozen meanwhile. This kernel's `execve` replaces the
        // space in place (`*mem = new_mem`), so a truly shared slot would be
        // clobbered out from under the parent shell — the classic symptom being
        // `vi` and the shell fighting for the console. We instead give `vfork` a
        // copied address space (plain-fork semantics), which is the standard
        // user-mode emulation (QEMU does the same) and correct for how libc uses
        // it: the child only ever `execve`s or `_exit`s before touching memory.
        // Genuine threads always set CLONE_THREAD and keep sharing.
        let is_thread = flags & CLONE_THREAD != 0;
        let is_vfork = flags & CLONE_VFORK != 0;
        let share_vm = flags & CLONE_VM != 0 && (is_thread || !is_vfork);
        let share_files = flags & CLONE_FILES != 0;
        // CLONE_FS shares the filesystem context (cwd); CLONE_THREAD implies it,
        // and every pthread sets it, so a `chdir` in one thread is seen by all.
        let share_fs = flags & CLONE_FS != 0;
        // CLONE_SYSVSEM, CLONE_IO and CLONE_DETACHED need no code here: there's
        // a single SysV semaphore-undo context and IO context. CLONE_PTRACE and
        // CLONE_UNTRACED are `ptrace_clone`'s, below.

        let pid = sh.alloc_pid();
        // The ids the guest sees: the parent's view and the child's differ when the
        // child is in a PID namespace the parent isn't.
        let (view_from_parent, view_from_child) = {
            let mut pids = self.pids.lock().unwrap();
            pids.add_task(pid, child_ns.pid);
            (
                pids.to_local(pid, cx.cur.ns.pid),
                pids.to_local(pid, child_ns.pid),
            )
        };
        let sched = self.cgroup_fork(cx, pid, ca.cgroup);
        if child_ns.cgroup != cx.cur.ns.cgroup {
            // A new cgroup namespace is rooted where the child starts.
            let mut tree = self.cgroups.lock().unwrap();
            let node = tree.node_of(pid);
            tree.set_ns_root(child_ns.cgroup, node);
        }
        let mut info = cx.cur.clone();
        info.pid = pid;
        info.serial = next_task_serial();
        info.kick = Kicker::default(); // not dispatched yet
        info.frozen = sched.frozen;
        info.cg_scale = sched.scale;
        info.throttled_until = sched.throttled_until;
        info.memcg = sched.memcg;
        info.run = RunState::Running;
        info.futex_wait = None;
        info.futex_waitv = Vec::new();
        info.futex_pi = false;
        info.futex_woken = false;
        // Per-task state a new task starts without (Linux: "the child's set of
        // pending signals is initially empty"; interval timers, alarms and
        // POSIX timers are not inherited by a fork child, and a new thread
        // doesn't get a second copy of the process's timers — a clone of them
        // would fire every expiration twice).
        info.pending = 0;
        info.queued_siginfo = [None; NSIG_SLOTS];
        info.rt_queue = BTreeMap::new();
        info.signal_resume = false;
        info.oom_victim = false;
        // Nor a debugger's breakpoints (`copy_thread`); DR6 and DR7 read
        // as they did (the rest of the thread struct is copied).
        info.debugregs = info.debugregs.take().map(|d| Box::new(d.for_child()));
        info.sigsuspend_prev = None;
        info.wake_deadline = None;
        info.alarm_deadline = None;
        info.alarm_interval_ns = 0;
        info.ptimers = Vec::new();
        // CPU time is counted per task from zero; a new process also starts
        // with no reaped children's time (a thread shares its group's).
        info.cpu_ns = 0;
        info.rt_run_ns = 0;
        // A new real-time task joins the back of its priority's queue now,
        // at fork, as on Linux: ahead of its parent should the parent yield
        // before the scheduler next looks (queued in the same pass, the two
        // would be ordered by slot instead).
        // The parent takes the place it was due first (it may have just been
        // given its priority), so the child still queues behind it.
        match std::mem::take(&mut cx.cur.rt_requeue) {
            RT_TAIL => {
                sh.rt_tail += 1;
                cx.cur.rt_seq = sh.rt_tail;
            }
            RT_HEAD => {
                sh.rt_head -= 1;
                cx.cur.rt_seq = sh.rt_head;
            }
            _ => {}
        }
        sh.rt_tail += 1;
        info.rt_seq = sh.rt_tail;
        info.rt_requeue = 0;
        info.rt_slice_ns = 0;
        if flags & CLONE_THREAD == 0 {
            info.child_cpu_ns = 0;
            info.oom_score_adj = Arc::new(std::sync::atomic::AtomicI32::new(
                cx.cur
                    .oom_score_adj
                    .load(std::sync::atomic::Ordering::Relaxed),
            ));
        }
        // The robust-futex head is per thread and reset for every new task
        // (the new thread's libc registers its own); an rseq registration
        // survives into a fork child (same address in its copied memory) but
        // not into a new thread, which registers its own area.
        info.robust_list = 0;
        if flags & CLONE_VM != 0 {
            info.rseq = None;
            // copy_process clears the alternate signal stack when the
            // address space is shared, except for vfork. Otherwise thread
            // runtimes see an installed stack and concurrent SA_ONSTACK
            // handlers overwrite each other's saved registers.
            if !is_vfork {
                info.altstack = (0, 0, SS_DISABLE);
            }
        }
        // The parent-death signal is cleared for a fork child, and being a
        // child subreaper is a property of the process, not inherited.
        info.pdeathsig = 0;
        if !is_thread {
            info.pr.child_subreaper = Arc::default();
        }
        // A child inherits the parent's *process group*, so resolve the `pgid == 0`
        // ("group leader = self") sentinel to the parent's effective pgid here.
        // Left as 0 it would default to the child's *own* pid (`pgid_of`), putting
        // every forked child in its own group — then a parent's `wait4(0)`
        // (same-process-group) or `kill(0, …)` would miss all its children.
        info.pgid = pgid_of(&cx.cur);
        // Likewise the session, which a child stays in until it calls `setsid`.
        info.sid = if cx.cur.sid == 0 {
            cx.cur.pid
        } else {
            cx.cur.sid
        };
        if is_thread {
            // A thread joins the caller's group: shared tgid, the leader's parent,
            // and no exit signal (only the group's termination notifies the parent).
            info.tgid = cx.cur.tgid;
            info.ppid = cx.cur.ppid;
            info.is_thread = true;
            info.exit_signal = 0;
        } else {
            info.tgid = pid;
            // CLONE_PARENT makes the child a *sibling* of the caller: its parent is
            // the caller's parent, so it is reaped by (and signals) the grandparent.
            // (The parent is the caller's process, whichever thread forked.)
            info.ppid = if flags & CLONE_PARENT != 0 {
                cx.cur.ppid
            } else {
                cx.cur.tgid
            };
            info.is_thread = false;
            // The termination signal is the low byte of `flags` (SIGCHLD for fork).
            info.exit_signal = (ca.exit_signal & 0xff) as u8;
        }
        info.ns = child_ns;
        if child_ns.time != cx.cur.ns.time {
            let mut times = self.time_offsets.lock().unwrap();
            times.entry(child_ns.time).or_default().entered = true;
        }
        if child_ns.user != cx.cur.ns.user
            && let Err(e) = self.enter_user_namespace(&mut info, child_ns.user, cx.cur.ns.user)
        {
            return e;
        }
        if child_ns.mnt != cx.cur.ns.mnt {
            let mut vfs = self.vfs.lock().unwrap();
            if vfs.namespace_count() >= ns::MAX_MOUNT_NAMESPACES {
                let tasks = sh.procs.iter().flatten().map(|p| p.info.ns.mnt);
                let in_use: Vec<u32> = tasks.chain([cx.cur.ns.mnt]).collect();
                vfs.collect_namespaces(&in_use);
            }
            if vfs.namespace_count() >= ns::MAX_MOUNT_NAMESPACES {
                return err(Errno::ENOSPC);
            }
            // Handed to a less privileged user namespace, what was inherited is
            // locked as it stands.
            let from_above = child_ns.user != self.users.lock().unwrap().owner(cx.cur.ns.mnt);
            vfs.copy_namespace(cx.cur.ns.mnt, child_ns.mnt, from_above);
        }
        // Limits belong to the thread group, so only a new process gets its own.
        if !is_thread {
            info.rlimits = info.rlimits.private_copy();
            info.life = GroupLife::default();
        }
        // `cx.cur.clone()` above shares the handler table, which is what
        // CLONE_SIGHAND asks for. Anything else gets its own copy.
        if flags & CLONE_SIGHAND == 0 {
            info.handlers = info.handlers.private_copy();
        }
        // CLONE_CLEAR_SIGHAND (clone3): caught signals start at their default
        // disposition in the child; ignored ones stay ignored.
        if flags & CLONE_CLEAR_SIGHAND != 0 {
            info.handlers.reset_caught();
        }

        // Address space: share the caller's slot (CLONE_VM), or fork a
        // copy-on-write child (both parent and child pages become shared and
        // read-on-write until the first store privatizes a page).
        let mut child_mem = if share_vm {
            None
        } else {
            // (The copy's seals are its own: no room for them, no copy.)
            let seals = sh.sealed.iter().filter(|s| s.0 == cx.cur.mm).count();
            if sh.sealed.len() + seals > Self::MAX_SEALS_ANYWHERE {
                return err(Errno::ENOMEM);
            }
            let t0 = stats::start();
            let child = mem.try_fork();
            stats::event(stats::Event::ForkCopy, t0);
            let Some(child) = child else {
                return err(Errno::ENOMEM);
            };
            Some(child)
        };
        info.mm = if share_vm {
            // A thread shares this address space, and says so in it (see
            // `GuestMemory::is_shared`). `mem` IS the shared space (checked
            // out from `sh.spaces[cx.cur.mm]`), so the child, which shares
            // the same `Arc<Mutex<GuestMemory>>`, sees the flag too.
            mem.mark_shared();
            cx.cur.mm
        } else {
            sh.next_mm_slot()
        };

        info.clear_child_tid = if flags & CLONE_CHILD_CLEARTID != 0 {
            child_tid
        } else {
            0
        };

        // tid notifications. The parent word lives in the caller's space (`mem`);
        // the child word lives in the child's space (shared `mem`, or the fresh
        // copy we are about to install). In *legacy* clone, CLONE_PIDFD repurposes
        // the `parent_tid` pointer for its pidfd output — but that flag is mutually
        // exclusive with CLONE_PARENT_SETTID, so at most one of the two writes ever
        // fires for a given pointer and no guard is needed here. (`clone3` gives
        // pidfd its own field, so the two never collide there either.)
        if flags & CLONE_PARENT_SETTID != 0 && parent_tid != 0 {
            let _ = mem.write(parent_tid, &(view_from_parent as u32).to_le_bytes());
        }
        if flags & CLONE_CHILD_SETTID != 0 && child_tid != 0 {
            match child_mem.as_mut() {
                Some(cm) => {
                    let _ = cm.write(child_tid, &(view_from_child as u32).to_le_bytes());
                }
                None => {
                    let _ = mem.write(child_tid, &(view_from_child as u32).to_le_bytes());
                }
            }
        }

        // File-descriptor table. `info.fds` is only a placeholder — the real
        // table lives in `sh.file_tables`, checked out into `cur.fds` while a
        // task runs. `CLONE_FILES` (every pthread) shares the caller's table id,
        // so both threads see the same open fds — libuv relies on this: one
        // thread's `uv_async_send` writes an eventfd another thread polls.
        // Without it (fork) the child gets a private copy, and its fds hold
        // independent references, so bump pipe/socket refcounts for the copy.
        info.fds = FdTable::default();
        if share_files {
            info.files = cx.cur.files;
        } else {
            let mut copy = cx.cur.fds.clone();
            if info.ns.mnt != cx.cur.ns.mnt {
                let mut vfs = self.vfs.lock().unwrap();
                copy.rewrite_paths(&mut |p| vfs.open_in(p, info.ns.mnt));
            }
            let (mut r, mut w, mut socks) = (Vec::new(), Vec::new(), Vec::new());
            let mut ptys = Vec::new();
            for fd in copy.values() {
                r.extend(fd.pipe_in());
                w.extend(fd.pipe_out());
                match fd {
                    Fd::Socket { .. } => socks.push(fd.clone()),
                    Fd::PtyMaster(n) => ptys.push((*n, true)),
                    Fd::PtySlave(n) => ptys.push((*n, false)),
                    _ => {}
                }
            }
            if !ptys.is_empty() {
                let mut t = self.ptys.lock().unwrap();
                for (n, master) in ptys {
                    t.retain(n, master);
                }
            }
            // Socket refcounts live in `net`, pipe refcounts in `pipes`: bump
            // each set under one guard, acquired *after* `sh` and in the strict
            // order sh → net → pipes (net first, then pipes — the innermost),
            // each acquired once around its loop and released here.
            if !socks.is_empty() {
                let mut net = self.net.lock().unwrap();
                for fd in &socks {
                    net.bump(fd, true);
                }
            }
            if !r.is_empty() || !w.is_empty() {
                let mut pipes = self.pipes.lock().unwrap();
                for i in r {
                    pipes[i].readers += 1;
                }
                for i in w {
                    pipes[i].writers += 1;
                }
            }
            info.files = if let Some(slot) = sh.free_file_slots.pop() {
                sh.file_tables[slot] = Some(copy);
                slot
            } else {
                sh.file_tables.push(Some(copy));
                sh.file_tables.len() - 1
            };
        }

        // Filesystem context (cwd). CLONE_FS shares the caller's `cwd_tables`
        // entry (a `chdir` in either is seen by both); a fork gets a private copy
        // of the current cwd. `cx.cur.cwd` holds the caller's live value (checked
        // out for the slice), so the fork snapshots it here.
        if share_fs {
            info.fs = cx.cur.fs;
        } else {
            let mut cwd = FsCtx {
                cwd: cx.cur.cwd.clone(),
                umask: cx.cur.umask,
                root: cx.cur.root.clone(),
            };
            if info.ns.mnt != cx.cur.ns.mnt {
                // Found in its own mounts from now on.
                let mut vfs = self.vfs.lock().unwrap();
                for dir in [&mut cwd.cwd, &mut cwd.root] {
                    *dir = vfs.open_in(dir, info.ns.mnt);
                }
            }
            info.fs = if let Some(slot) = sh.free_cwd_slots.pop() {
                sh.cwd_tables[slot] = Some(cwd);
                slot
            } else {
                sh.cwd_tables.push(Some(cwd));
                sh.cwd_tables.len() - 1
            };
        }

        if let Some(cm) = child_mem.take() {
            // Seals are a property of the mappings, which the copy inherits.
            let child_mm = sh.next_mm_slot();
            let seals: Vec<_> = sh
                .sealed
                .iter()
                .filter(|s| s.0 == cx.cur.mm)
                .map(|&(_, a, b)| (child_mm, a, b))
                .collect();
            sh.sealed.extend(seals);
            // ...as are SysV shared-memory attachments (the pages alias).
            sh.ipc.fork_mm(cx.cur.mm, child_mm);
            // A forked address space inherits the parent's arena position (its
            // pages were copied); `CLONE_VM` threads instead share the parent's
            // `mmap_areas[mm]` entry and never reach here.
            let inherited = sh.mmap_areas[cx.cur.mm].clone();
            let space = Arc::new(Mutex::new(cm));
            if sh.free_mm_slots.pop().is_some() {
                sh.mmap_areas[child_mm] = inherited;
                sh.spaces[child_mm] = space;
            } else {
                sh.mmap_areas.push(inherited);
                sh.spaces.push(space);
            }
        }

        if stack != 0 {
            child_vcpu.set_sp(stack);
        }
        if flags & CLONE_SETTLS != 0 {
            if cx.ia32 {
                // An i386 clone's TLS is a `struct user_desc` for a GDT entry
                // of the child's (`set_new_tls` → `do_set_thread_area`).
                let _ = Self::clone_thread_area(tls, child_vcpu.as_mut(), mem);
            } else if cx.arm32 {
                // An ARM clone's TLS is the child's `TPIDRURO`.
                child_vcpu.set_tls(tls & 0xffff_ffff);
                info.fs_base = tls & 0xffff_ffff;
            } else {
                child_vcpu.set_tls(tls);
                info.fs_base = tls;
            }
        }
        child_vcpu.set_syscall_ret(0); // child returns 0 and advances past the svc
        // A traced caller's child may start traced, in a stop of its own; the
        // caller then reports the event once the call is done.
        info.ptrace = None;
        if cx.cur.ptrace.is_some() {
            self.ptrace_clone(
                sh,
                &mut cx.cur,
                &mut info,
                flags,
                ca.exit_signal,
                child_vcpu.as_mut(),
            );
        }
        // A copy-on-write fork (`mem.fork()`) downgraded *this* (parent) address
        // space's pages to read-only behind the running parent vcpu's back. Flush
        // its TLB so the parent's next store faults into `cow_fault` instead of
        // writing through a stale writable entry into the now-shared frame. (Free
        // for a `CLONE_VM` thread, which shares the mm and downgraded nothing.)
        vcpu.flush_tlb();
        // CLONE_PIDFD: allocate a process descriptor for the child in the caller's
        // fd table and write its number to the requested slot (`parent_tid` for
        // legacy `clone`, the `pidfd` field for `clone3`). The pidfd becomes
        // `POLLIN`-readable when the child exits (see `sys_exit`), so a parent can
        // `poll` it instead of catching SIGCHLD. `pollfds` is the innermost lock;
        // acquired after `sh` (which we already hold) it respects the lock order.
        if flags & CLONE_PIDFD != 0 {
            let pidfd_idx = {
                let mut pf = self.pollfds.lock().unwrap();
                let idx = pf.pidfds.len();
                pf.pidfds.push(PidfdInst {
                    target_pid: pid,
                    exited: false,
                    nonblock: false,
                });
                idx
            };
            let pidfd = cx.cur.fds.alloc(Fd::Pidfd(pidfd_idx));
            if ca.pidfd_ptr != 0 {
                let _ = mem.write(ca.pidfd_ptr, &(pidfd as u32).to_le_bytes());
            }
        }
        let child = Process {
            vcpu: Some(child_vcpu),
            info,
        };
        match sh.free_proc_slots.pop() {
            Some(slot) => sh.procs[slot] = Some(child),
            None => sh.procs.push(Some(child)),
        }
        i64::from(view_from_parent)
    }

    /// `execve(path, argv, envp)` — replace the process image with a new ELF
    /// read from the mount table (following symlinks). Static and static-PIE
    /// images load directly; a dynamic executable's `PT_INTERP` linker is read
    /// from the same root and loaded alongside it.
    #[allow(clippy::too_many_arguments)]
    fn sys_execve(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        path_ptr: u64,
        argv_ptr: u64,
        envp_ptr: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        let Some(rel) = read_path(mem, path_ptr) else {
            return err(Errno::EFAULT);
        };
        // `sh` is already held (this handler runs under `dispatch_shared`);
        // acquiring `vfs` here keeps the mandated sh→vfs order.
        let mut vfs = self.vfs_for(cx);
        let abs = match self.exec_lookup(&mut vfs, cx, AT_FDCWD, &rel, true) {
            Ok(abs) => abs,
            Err(e) => return e,
        };
        // An i386 or ARM caller's arrays hold 32-bit pointers
        // (`compat_sys_execve`).
        let w = if cx.ia32 || cx.arm32 { 4 } else { 8 };
        let stack = cx.cur.rlimits.soft(sys_misc::RLIMIT_STACK);
        let (argv, envp) = match read_exec_args(mem, rel.as_bytes(), argv_ptr, envp_ptr, w, stack) {
            Ok(args) => args,
            Err(e) => return err(e),
        };
        if self.trace {
            let shown: Vec<_> = argv.iter().map(|a| String::from_utf8_lossy(a)).collect();
            self.trace_line(format!("[exec] pid={} {abs:?} {shown:?}", cx.cur.pid));
        }
        let name = ExecName {
            filename: rel,
            comm_from_file: false,
            inaccessible: false,
        };
        let r = self.exec_image(sh, &mut vfs, cx, &abs, &name, argv, envp, vcpu, mem);
        drop(vfs);
        self.exec_result(sh, cx, r, mem)
    }

    /// `execveat(dirfd, path, argv, envp, flags)` — like `execve` but resolves
    /// `path` relative to `dirfd`, and (with `AT_EMPTY_PATH`) can exec the file
    /// `dirfd` itself refers to.
    #[allow(clippy::too_many_arguments)]
    fn sys_execveat(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        dirfd: i64,
        path_ptr: u64,
        argv_ptr: u64,
        envp_ptr: u64,
        flags: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
        const AT_EMPTY_PATH: u64 = 0x1000;
        let Some(rel) = read_path(mem, path_ptr) else {
            return err(Errno::EFAULT);
        };
        let from_fd = dirfd as i32 != AT_FDCWD as i32 && !rel.starts_with('/');
        let abs = if rel.is_empty() && flags & AT_EMPTY_PATH != 0 {
            match cx.cur.fds.get(dirfd as i32) {
                Some(Fd::File { path, .. }) => path.to_string(),
                Some(Fd::Dir { .. }) => return err(Errno::EACCES),
                _ => return err(Errno::EBADF),
            }
        } else if rel.is_empty() {
            return err(Errno::ENOENT); // `getname`
        } else {
            let follow = flags & AT_SYMLINK_NOFOLLOW == 0;
            match self.exec_lookup(&mut self.vfs_for(cx), cx, dirfd, &rel, follow) {
                Ok(abs) => abs,
                Err(e) => return e,
            }
        };
        // An i386 or ARM caller's arrays hold 32-bit pointers
        // (`compat_sys_execve`).
        let w = if cx.ia32 || cx.arm32 { 4 } else { 8 };
        let stack = cx.cur.rlimits.soft(sys_misc::RLIMIT_STACK);
        // The name the program gets (`bprm->filename`), which counts against
        // the limit: a path from a descriptor is `/dev/fd/N/path`, or
        // `/dev/fd/N` for the descriptor's own file.
        let filename = if dirfd as i32 == AT_FDCWD as i32 || rel.starts_with('/') {
            rel.clone()
        } else if rel.is_empty() {
            format!("/dev/fd/{}", dirfd as i32)
        } else {
            format!("/dev/fd/{}/{rel}", dirfd as i32)
        };
        let (argv, envp) =
            match read_exec_args(mem, filename.as_bytes(), argv_ptr, envp_ptr, w, stack) {
                Ok(args) => args,
                Err(e) => return err(e),
            };
        let name = ExecName {
            filename,
            comm_from_file: from_fd && rel.is_empty(),
            inaccessible: from_fd && cx.cur.fds.is_cloexec(dirfd as i32),
        };
        // sh held (dispatch_shared) → acquire vfs in the mandated order.
        let mut vfs = self.vfs_for(cx);
        let r = self.exec_image(sh, &mut vfs, cx, &abs, &name, argv, envp, vcpu, mem);
        drop(vfs);
        self.exec_result(sh, cx, r, mem)
    }

    /// The credentials a program runs with (Linux's `bprm_fill_uid` and
    /// `cap_bprm_creds_from_file`): a set-user-ID or set-group-ID file's owner,
    /// if that's mapped in the caller's user namespace and `no_new_privs` isn't
    /// set; then capabilities, from the file's and by the root rule. A task
    /// traced by one without `CAP_SYS_PTRACE` over it gains nothing
    /// (`LSM_UNSAFE_PTRACE`). Sets whether the task is dumpable, as
    /// `begin_new_exec` and `commit_creds` do, and returns what its auxiliary
    /// vector says of it, `AT_SECURE` included.
    fn exec_credentials(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        abs: &str,
    ) -> crate::loader::AuxCreds {
        const S_ISUID: u32 = 0o4000;
        const S_ISGID: u32 = 0o2000;
        const S_IXGRP: u32 = 0o010;
        let old = cx.cur.creds;
        let old_permitted = cx.cur.caps.permitted;
        let nnp = cx.cur.no_new_privs;
        // Traced by credentials that couldn't trace the program it becomes.
        let ptrace_unsafe = cx
            .cur
            .ptrace
            .as_ref()
            .is_some_and(|t| t.tracer != 0 && !t.ptracer_cap);
        let stat = vfs.stat(abs);
        // A program the caller can't read isn't dumpable (`would_dump`).
        let unreadable = stat
            .as_ref()
            .is_some_and(|a| !Self::may_access(vfs, &self.fs_who(cx), a, abs, perm::MAY_READ));
        if let Some(file) = stat.filter(|_| !nnp) {
            let ns = cx.cur.ns.user;
            let users = self.users.lock().unwrap();
            let seen = |kind, id| {
                let inside = users.seen_from_global(ns, kind, id);
                (inside != userns::OVERFLOW_ID || id == userns::OVERFLOW_ID).then_some(inside)
            };
            if file.mode & S_ISUID != 0
                && let Some(uid) = seen(userns::IdKind::Uid, file.uid)
            {
                cx.cur.creds.euid = uid;
            }
            if file.mode & (S_ISGID | S_IXGRP) == S_ISGID | S_IXGRP
                && let Some(gid) = seen(userns::IdKind::Gid, file.gid)
            {
                cx.cur.creds.egid = gid;
            }
        }
        let set_id = {
            let c = &cx.cur.creds;
            c.euid != old.euid || (c.egid != old.egid && !cx.cur.groups.contains(&c.egid))
        };
        // Under an unprivileged tracer the ids go back to the real ones,
        // unless the caller could have set them itself.
        if set_id && ptrace_unsafe && !cx.cur.caps.has(caps::CAP_SETUID) {
            let c = &mut cx.cur.creds;
            c.euid = c.ruid;
            c.egid = c.rgid;
        }
        let c = &mut cx.cur.creds;
        c.suid = c.euid;
        c.fsuid = c.euid;
        c.sgid = c.egid;
        c.fsgid = c.egid;
        let (ruid, euid) = (c.ruid, c.euid);
        let file = vfs
            .getxattr(abs, "security.capability")
            .ok()
            .and_then(|raw| {
                let users = self.users.lock().unwrap();
                let ns = cx.cur.ns.user;
                caps::FileCaps::parse(&raw, |root| users.is_root_here_or_above(ns, root))
            });
        // With `no_new_privs` or under an unprivileged tracer, it is
        // permitted no more than it was.
        cx.cur
            .caps
            .on_exec(ruid, euid, set_id, file, nnp || ptrace_unsafe);
        let new = cx.cur.creds;
        let caps = &cx.cur.caps;
        // Linux's `bprm->secureexec`.
        let secure = set_id
            || new.euid != old.ruid
            || new.egid != old.rgid
            || (new.ruid != 0 && caps.permitted & !caps.ambient != 0);
        // Not dumpable (`suid_dumpable`'s default, 0) if it runs with ids
        // other than its real ones, or (`commit_creds`) with other effective
        // or filesystem ids or more capabilities than before.
        let privileged = new.euid != new.ruid
            || new.egid != new.rgid
            || new.euid != old.euid
            || new.egid != old.egid
            || new.fsuid != old.fsuid
            || new.fsgid != old.fsgid
            || caps.permitted & !old_permitted != 0;
        cx.cur.dumpable = u64::from(!(unreadable || privileged));
        crate::loader::AuxCreds {
            uid: new.ruid,
            euid: new.euid,
            gid: new.rgid,
            egid: new.egid,
            secure,
        }
    }

    /// What `execve` returns for `exec_image`'s result: its own, or — for a
    /// load that failed past the point of no return, with no image left to
    /// return to — a SIGSEGV death, as Linux's `force_fatal_sig` gives.
    fn exec_result(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        r: Option<i64>,
        mem: &mut GuestMemory,
    ) -> i64 {
        match r {
            Some(r) => r,
            None => self.exit_group_with(sh, cx, ExitCause::Signaled(SIGSEGV as i32), mem),
        }
    }

    /// Load `abs` (following `PT_INTERP` for dynamic executables) into a fresh
    /// address space and reset the vcpu onto it — the shared core of
    /// `execve`/`execveat`. Reads the image from `vfs` and resets the arena in
    /// `sh`, so its caller holds both (sh→vfs).
    #[allow(clippy::too_many_arguments)]
    fn exec_image(
        &self,
        sh: &mut Shared,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        abs: &str,
        name: &ExecName,
        argv: Vec<Vec<u8>>,
        envp: Vec<Vec<u8>>,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<i64> {
        // A `#!` script runs its interpreter instead (Linux's binfmt_script):
        // argv becomes [interpreter, (its optional argument), script path,
        // argv[1..]], the script path being the name it was run by
        // (`bprm->interp`): the path given to `execve`, symlinks and all, not
        // where they lead. The interpreter may itself be a script, up to 4
        // levels deep (BINPRM_MAX_RECURSION), as on Linux; it is then run by
        // the name its `#!` line gave. `comm` stays the name `execve` was
        // given; `/proc/self/exe` is the interpreter that actually runs.
        let mut script_name = name.filename.clone();
        let (mut abs, mut argv) = (abs.to_string(), argv);
        let mut depth = 0;
        let elf = loop {
            if let Err(e) = self.open_exec(vfs, cx, &abs) {
                return Some(e);
            }
            let data = match self.read_image(vfs, &abs) {
                Ok(data) => data,
                Err(e) => return Some(err(e)),
            };
            if !data.starts_with(b"#!") {
                break data;
            }
            depth += 1;
            if depth > 4 {
                return Some(err(Errno::ELOOP));
            }
            // Only the first line counts, and only its first 256 bytes.
            let head = &data[2..data.len().min(256)];
            let line = head
                .iter()
                .position(|&b| b == b'\n')
                .map_or(head, |n| &head[..n]);
            let line = String::from_utf8_lossy(line);
            let line = line.trim();
            let (interp, arg) = match line.split_once([' ', '\t']) {
                Some((i, a)) => (i, Some(a.trim()).filter(|a| !a.is_empty())),
                None => (line, None),
            };
            if interp.is_empty() {
                return Some(err(Errno::ENOEXEC));
            }
            // A script named by a close-on-exec descriptor would be gone
            // when its interpreter went to read it.
            if name.inaccessible {
                return Some(err(Errno::ENOENT));
            }
            let interp_abs = match self.exec_lookup(vfs, cx, AT_FDCWD, interp, true) {
                Ok(abs) => abs,
                Err(e) => return Some(e),
            };
            let mut next = vec![interp.as_bytes().to_vec()];
            next.extend(arg.map(|a| a.as_bytes().to_vec()));
            next.push(std::mem::replace(&mut script_name, interp.to_string()).into_bytes());
            next.extend(argv.into_iter().skip(1));
            argv = next;
            abs = interp_abs;
        };
        let abs = abs.as_str();
        // A Mach-O program is a Darwin one (docs/darwin.md): checked its way.
        #[cfg(feature = "darwin")]
        let darwin_exec = if crate::darwin::macho::is_macho(&elf) {
            match self.darwin_exec_prepare(vfs, cx, &elf, vcpu) {
                Ok(prep) => Some(prep),
                Err(e) => return Some(e),
            }
        } else {
            None
        };
        #[cfg(not(feature = "darwin"))]
        let darwin_exec: Option<()> = None;
        // Everything that can fail is checked *before* the current image is torn
        // down, as Linux does before `begin_new_exec`: a bad file or a missing
        // dynamic linker fails the call and the caller carries on — a shell
        // prints "not found" rather than dying with its address space.
        if darwin_exec.is_none() && crate::loader::check(&elf, self.arch).is_err() {
            return Some(err(Errno::ENOEXEC));
        }
        // A 32-bit ARM program runs only on a CPU that runs AArch32 code
        // (Linux's `compat_elf_check_arch`: `system_supports_32bit_el0`).
        if crate::loader::is_arm32(&elf) && !compat::can_run_aarch32(vcpu) {
            return Some(err(Errno::ENOEXEC));
        }
        let interp_elf = match interp_path(&elf).filter(|_| darwin_exec.is_none()) {
            Some(interp) => {
                // The dynamic linker is named by the program, so it's found
                // like any other path the program names, and opened for
                // execution like the program (`open_exec`).
                let interp = match self.exec_lookup(vfs, cx, AT_FDCWD, &interp, true) {
                    Ok(p) => p,
                    Err(e) => return Some(e),
                };
                if let Err(e) = self.open_exec(vfs, cx, &interp) {
                    return Some(e);
                }
                let interp_elf = match self.read_image(vfs, &interp) {
                    Ok(elf) => elf,
                    // (`ENOENT` is what Linux says for a missing one.)
                    Err(e) => return Some(err(e)),
                };
                if crate::loader::check(&interp_elf, self.arch).is_err() {
                    return Some(err(Errno::ELIBBAD));
                }
                Some(interp_elf)
            }
            None => None,
        };
        // Capture the launch identity for /proc/self/{cmdline,comm} before argv
        // is moved into the spec: cmdline is argv NUL-joined; comm is the
        // basename (truncated to 15) of the name the program was run by, a
        // symlink's own included, which execve resets (a prior PR_SET_NAME
        // does not survive exec).
        cx.cur.cmdline = cmdline_bytes(&argv);
        cx.cur.comm = if name.comm_from_file {
            comm_from_path(abs) // what runs: a script's interpreter
        } else {
            comm_from_path(&name.filename)
        };
        let spec = ProcessSpec { argv, envp };
        // Point of no return. Record the new program image for `/proc/self/exe`.
        cx.cur.exe = abs.to_string();
        cx.cur.program = self.run_program(vfs, abs);
        // The process's other threads end here, and this one becomes the
        // process (Linux's `de_thread`).
        let old_tid = cx.cur.pid;
        // (Out of user code first, those running on other CPUs: none goes
        // back in, this thread holding their address space's lock until the
        // new image is in place.)
        mem.stop_runners();
        Self::de_thread(sh, cx);
        // A thread of it held as it failed, for the snapshot of that, went
        // with the others: the program it failed in is no more.
        self.process_snapshot_over(cx.cur.tgid);
        let aux_creds = self.exec_credentials(vfs, cx, abs);
        // execve resets every *caught* signal handler to SIG_DFL — the handler
        // addresses point into the image being replaced, so keeping them would
        // jump the new program to garbage on the next signal. Ignored (SIG_IGN)
        // dispositions are preserved, as Linux does; the blocked mask and pending
        // signals survive too. The alternate signal stack does not survive exec.
        // A table shared with another task (CLONE_SIGHAND) is split off first:
        // the new image's dispositions are this task's alone.
        cx.cur.handlers = cx.cur.handlers.private_copy();
        cx.cur.handlers.reset_caught();
        cx.cur.altstack = (0, 0, SS_DISABLE);
        // Close every `FD_CLOEXEC` descriptor (dropping its pipe/socket backing)
        // — this is what execve is *for*, so a process doesn't leak private fds
        // into the program it launches.
        for fd in cx.cur.fds.close_cloexec() {
            self.bump_pipe(&fd, false);
            self.release_fd_locks_with(sh, cx, vfs, &fd);
            self.fsn_fd_closed(vfs, &fd);
        }
        // POSIX timers are destroyed by execve (an ITIMER_REAL survives it), as
        // are the per-image registrations: rseq, the robust list, mseal seals
        // and membarrier registrations (they describe the old address space).
        for t in std::mem::take(&mut cx.cur.ptimers) {
            t.forget();
        }
        cx.cur.rseq = None;
        cx.cur.robust_list = 0;
        let mm = cx.cur.mm;
        sh.sealed.retain(|s| s.0 != mm);
        sh.membarrier.remove(&mm);
        // execve detaches every SysV shared-memory segment.
        sh.ipc.detach_mm(mm, mem);
        // Writable shared file mappings die with the old image: write them
        // back to their files now.
        self.write_back_maps(vfs, &mem.file_maps_in(0, u64::MAX));
        // Replace the image *in place*: tear down the old page tables (returning
        // their frames to the shared pool) and rebuild within the SAME pool, so
        // the one KVM memslot stays valid and the process just gets a new cr3.
        mem.exec_reset();
        self.pc_gc(mem);
        // (After the descriptors `FD_CLOEXEC` closed and the mappings.)
        self.reap_orphans(vfs);
        // An i386 program's vDSO enters the kernel as this CPU does best.
        mem.set_fast32(vcpu.fast_syscall32());
        // Whether the new program is a Darwin one, and the pointer
        // authentication it wants.
        #[cfg(feature = "darwin")]
        let mut darwin_keys = None;
        let loaded = match &interp_elf {
            #[cfg(feature = "darwin")]
            _ if darwin_exec.is_some() => {
                let prep = darwin_exec.as_ref().expect("checked");
                match self.darwin_exec_load(mem, &elf, prep, abs, &spec) {
                    Ok((img, keys)) => {
                        darwin_keys = Some(keys);
                        Ok(img)
                    }
                    Err(_) => return None,
                }
            }
            Some(interp_elf) => {
                load_dynamic_for_cpu(mem, &elf, interp_elf, &spec, &self.cpu_features)
            }
            None => load_static_for_cpu(mem, &elf, &spec, &self.cpu_features),
        };
        let Ok(img) = loaded else {
            // Past the point of no return there's no image left to return to:
            // Linux kills the task with SIGSEGV here, and so do we.
            return None;
        };
        // A 64-bit program leaves AArch32 state (a 32-bit one enters it
        // below, once its pages are mapped).
        let _ = vcpu.set_aarch32(false);
        vcpu.reset(img.entry, img.stack_pointer);
        #[cfg(feature = "darwin")]
        if !Self::darwin_exec_finish(sh, cx, darwin_keys, vcpu) {
            return None;
        }
        // The thread pointer starts over too (`tls_thread_flush`).
        cx.cur.fs_base = 0;
        // The debug registers go with the old image (`flush_thread`).
        if cx.cur.debugregs.take().is_some_and(|d| d.armed()) {
            vcpu.set_debug_regs(&[0; 8]);
        }
        if img.compat32 {
            compat::start_thread_ia32(vcpu);
        }
        let arm32 = img.abi32 == Some(crate::abi::Abi32::Arm);
        // The loader started it as root: its auxiliary vector says who it
        // really runs as, and whether it is a set-id program (`AT_SECURE`)
        // whose dynamic linker must ignore `LD_PRELOAD` and the like.
        if darwin_exec.is_none() {
            let w = if mem.ia32() || mem.arm32() { 4 } else { 8 };
            if !crate::loader::set_auxv_creds(mem, img.stack_pointer, w, aux_creds) {
                return None;
            }
        }
        cx.cur.auxv = Self::saved_auxv(mem, img.stack_pointer);
        // A 64-bit program's pointer-authentication keys are new ones.
        Self::pauth_start(vcpu, &cx.cur, &cx.cur.auxv, !arm32 && !img.compat32);
        cx.cur.sigtramp = 0;
        // (An image that runs past where its stack goes has no room to grow.)
        let room = img.stack_bottom.saturating_sub(img.program_break);
        let mid = page_down(img.program_break + room / 2);
        mem.heap = crate::vcpu::mem::Heap::new(img.program_break, mid);
        cx.cur.stack_limit = img.stack_bottom; // stack grows down to here on demand
        // Arena top sits a guard gap below the stack (see STACK_GUARD_GAP).
        let top = arena_top(img.stack_bottom, mid);
        cx.cur.mmap_cursor = top;
        cx.cur.mmap_floor = mid;
        // The image was replaced in place: the arena starts over, free list and all.
        let mm = cx.cur.mm;
        sh.mmap_areas[mm] = Arena::new(top, mid);
        // An ARM program's `[vectors]` and `[sigpage]`, the sigpage where an
        // `mmap` would go first (after the program and its interpreter).
        if arm32 {
            let page = self.alloc_mmap(sh, cx, PAGE_SIZE)?;
            compat::map_arm_pages(mem, page).ok()?;
            if !compat::start_thread_arm(vcpu, img.entry, img.stack_pointer) {
                return None;
            }
        }
        cx.exec_ok = true;
        if let Some(t) = cx.cur.ptrace.as_mut() {
            t.execed = Some(old_tid);
        }
        Some(0)
    }

    /// Ready the first program's vcpu (an i386 one runs in compatibility
    /// mode, with the vDSO entry this CPU has; an ARM one in AArch32 state,
    /// with its special pages, the sigpage at the top of its mmap arena),
    /// and its auxiliary vector.
    fn start_first(vcpu: &mut dyn Vcpu, mem: &mut GuestMemory, info: &mut ProcInfo) -> Vec<u8> {
        if mem.ia32() {
            mem.set_fast32(vcpu.fast_syscall32());
            compat::remap_vdso32(mem);
            compat::start_thread_ia32(vcpu);
        }
        if mem.arm32() && mem.sigpage().is_none() {
            if let Some(page) = info
                .mmap_cursor
                .checked_sub(PAGE_SIZE)
                .filter(|&p| p >= info.mmap_floor.max(mem.base()))
                && compat::map_arm_pages(mem, page).is_ok()
            {
                info.mmap_cursor = page;
            }
            // (The embedder may have put the vcpu in AArch32 state already,
            // to see that it can.)
            let (entry, sp) = (vcpu.pc(), vcpu.sp());
            if !vcpu.aarch32() {
                let _ = compat::start_thread_arm(vcpu, entry, sp);
            }
            // A 32-bit platform's container: `PER_LINUX32`, as Docker and
            // runc set for `linux/arm` (`uname -m` then says `armv8l`).
            info.personality = PER_LINUX32;
        }
        let auxv = Self::saved_auxv(mem, vcpu.sp());
        // A 64-bit program's pointer-authentication keys.
        Self::pauth_start(vcpu, info, &auxv, !mem.ia32() && !mem.arm32());
        auxv
    }

    /// The auxiliary vector a program was started with (`/proc/self/auxv`):
    /// 32-bit pairs for an i386 or ARM one.
    fn saved_auxv(mem: &GuestMemory, sp: u64) -> Vec<u8> {
        let w = if mem.ia32() || mem.arm32() { 4 } else { 8 };
        crate::loader::read_auxv_words(mem, sp, w)
    }

    /// `execve` from a multithreaded process: every other thread of the group
    /// dies (reaped by nobody, as threads are), and if the caller isn't the
    /// group leader it takes the leader's place — the process ID its parent
    /// knows and waits on — while the dead leader takes the caller's thread ID.
    /// Left running, the other threads went on executing the replaced image's
    /// code in the new one's address space (node's `process.execve` crashed
    /// that way). A thread still finishing a syscall on another CPU dies when
    /// it checks back in (its stand-in is marked here).
    fn de_thread(sh: &mut Shared, cx: &mut ServiceCtx) {
        let (tgid, me) = (cx.cur.tgid, cx.cur.pid);
        let mut leader = None;
        for slot in sh.procs.iter_mut().flatten() {
            let p = &mut slot.info;
            if p.tgid != tgid || p.pid == me || matches!(p.run, RunState::Zombie(_)) {
                continue;
            }
            p.run = RunState::Zombie(ExitCause::Signaled(9)); // SIGKILL
            #[cfg(feature = "darwin")]
            if let Some(d) = p.darwin.as_ref() {
                d.thread_exited();
            }
            seccomp::release(p);
            p.parked = false;
            if p.pid == tgid {
                leader = Some((p.ppid, p.exit_signal));
                // The dead leader becomes the caller's old thread, reaped
                // with the rest.
                p.pid = me;
            }
            p.is_thread = true;
            p.exit_signal = 0;
        }
        if let Some((ppid, exit_signal)) = leader {
            cx.cur.pid = tgid;
            cx.cur.ppid = ppid;
            cx.cur.exit_signal = exit_signal;
            cx.cur.is_thread = false;
            // Children made by the caller as a thread name it by its old ID.
            for slot in sh.procs.iter_mut().flatten() {
                if slot.info.ppid == me && slot.info.tgid != tgid {
                    slot.info.ppid = tgid;
                }
            }
        }
        sh.reap_unwaited_zombies(cx);
    }

    /// Whose children a `wait4`/`waitid` by the caller may reap: those of
    /// every thread of its process (a child is its creating thread's, and any
    /// thread waits for it, as on Linux), or with `__WNOTHREAD` its own only.
    fn waiting_group(sh: &Shared, cx: &ServiceCtx, options: u64) -> Vec<i32> {
        const WNOTHREAD: u64 = 0x2000_0000;
        let mut group = vec![cx.cur.pid];
        if options & WNOTHREAD == 0 {
            let tgid = cx.cur.tgid;
            group.extend(
                sh.procs
                    .iter()
                    .flatten()
                    .filter(|p| p.info.tgid == tgid && p.info.pid != cx.cur.pid)
                    .map(|p| p.info.pid),
            );
        }
        group
    }

    /// `wait4(pid, wstatus, options, rusage)` — reap a zombie child, honoring the
    /// `pid` filter (`>0` a specific child, `-1` any, `0` the caller's group,
    /// `<-1` group `-pid`) and filling `rusage` with the child's CPU time.
    #[allow(clippy::unused_self, clippy::too_many_arguments)]
    fn sys_wait4(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        pid: i64,
        wstatus: u64,
        options: u64,
        rusage: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const WNOHANG: u64 = 1;
        const WUNTRACED: u64 = 2; // also report a child that job-control-stopped
        const WCONTINUED: u64 = 8; // also report a child that was continued
        let cur = cx.cur.pid;
        let cur_pgid = pgid_of(&cx.cur);
        let matches_pid = |p: &ProcInfo| -> bool {
            match pid {
                p_ if p_ > 0 => i64::from(p.pid) == pid,
                -1 => true,
                0 => pgid_of(p) == cur_pgid,
                _ => i64::from(pgid_of(p)) == -pid, // pid < -1: group -pid
            }
        };
        // Threads (CLONE_THREAD) are not reaped by wait4; only child processes
        // matching the `pid` filter — those of any thread of the caller's
        // process, unless `__WNOTHREAD` asks for its own only.
        let group = Self::waiting_group(sh, cx, options);
        let wanted =
            |p: &ProcInfo| -> bool { group.contains(&p.ppid) && !p.is_thread && matches_pid(p) };
        let mut zombie = None;
        let mut leaving = false; // a dead child a CPU hasn't let go of yet
        let mut stopped = None; // (pid, stop signal) — an unreported stop
        let mut continued = None; // pid of a continued child
        let mut has_child = false;
        for p in sh.procs.iter().flatten() {
            if wanted(&p.info) {
                has_child = true;
                match p.info.run {
                    // A task still finishing its exit on another CPU (its
                    // stand-in marked by `exit_group`, or dispatched to a
                    // worker that hasn't given its vcpu back: see
                    // [`Process::settled`]) isn't reapable yet: reaping it
                    // frees its slot, which its check-in would then take back
                    // from whatever was forked into it. It is in a moment
                    // (`leaving`). Nor is one whose tracer hasn't yet heard
                    // of its exit.
                    RunState::Zombie(code)
                        if zombie.is_none() && (p.info.tracer() == 0 || p.info.tracer() == cur) =>
                    {
                        if p.settled() {
                            zombie = Some((p.info.pid, code, p.info.reaped_cpu_ns()));
                        } else {
                            leaving = true;
                        }
                    }
                    RunState::Stopped(sig) if !p.info.stop_reported && stopped.is_none() => {
                        stopped = Some((p.info.pid, sig));
                    }
                    _ => {}
                }
                if p.info.continued && continued.is_none() {
                    continued = Some(p.info.pid);
                }
            }
        }
        // A zombie reap takes priority over a stop/continue report.
        if let Some((child, code, child_cpu)) = zombie {
            if wstatus != 0 {
                // WIFEXITED for a normal exit, WIFSIGNALED for a signal death.
                let _ = mem.write(wstatus, &code.wait_status().to_le_bytes());
            }
            if rusage != 0 {
                let _ = mem.write(rusage, &rusage_bytes(child_cpu));
            }
            cx.cur.child_cpu_ns = cx.cur.child_cpu_ns.saturating_add(child_cpu);
            // Before it's gone: a removed task no longer has a number.
            let visible = self.visible_pid(cx, child);
            sh.remove_task(child, cx);
            return i64::from(visible);
        }
        // A tracer hears of its tracees' stops (whatever the options) and of
        // the exits of those that aren't its own children.
        let (traced, report) = Self::ptrace_wait_scan(sh, cur, matches_pid);
        has_child |= traced;
        if let Some(r) = report {
            let (child, status) = match r {
                ptrace::TraceReport::Stop(p, st) => (p, st),
                ptrace::TraceReport::Exit(p, cause) => (p, cause.wait_status()),
            };
            if wstatus != 0 {
                let _ = mem.write(wstatus, &status.to_le_bytes());
            }
            let visible = self.visible_pid(cx, child);
            self.ptrace_consume(sh, cx, &r);
            return i64::from(visible);
        }
        // WUNTRACED: report a stopped child (WIFSTOPPED | WSTOPSIG<<8), latching
        // it so the same stop isn't re-reported; the child is NOT reaped.
        if options & WUNTRACED != 0
            && let Some((child, sig)) = stopped
        {
            if wstatus != 0 {
                let status = ((sig as u32) << 8) | 0x7f;
                let _ = mem.write(wstatus, &status.to_le_bytes());
            }
            for slot in sh.procs.iter_mut().flatten() {
                if slot.info.pid == child {
                    slot.info.stop_reported = true;
                    break;
                }
            }
            return i64::from(self.visible_pid(cx, child));
        }
        // WCONTINUED: report a continued child (WIFCONTINUED = 0xffff), clearing
        // the latch; the child is NOT reaped.
        if options & WCONTINUED != 0
            && let Some(child) = continued
        {
            if wstatus != 0 {
                let _ = mem.write(wstatus, &0xffffu32.to_le_bytes());
            }
            for slot in sh.procs.iter_mut().flatten() {
                if slot.info.pid == child {
                    slot.info.continued = false;
                    break;
                }
            }
            return i64::from(self.visible_pid(cx, child));
        }
        if !has_child {
            return err(Errno::ECHILD);
        }
        if leaving {
            return Self::wait_for_leaving_child(cx);
        }
        if options & WNOHANG != 0 {
            return 0;
        }
        cx.block = true; // wait for a child to exit / stop / continue
        0
    }

    /// A child the caller waits for is dead, and its parent has been told
    /// (`SIGCHLD`, a blocked wait ended), but the CPU it died on hasn't let
    /// go of it yet (see [`Process::settled`]): the wait runs again as soon
    /// as it can, and finds it then — `WNOHANG` or not. Linux tells the
    /// parent as the child becomes waitable, so what the parent asks then
    /// finds it; told "no child has changed state" instead, a parent that
    /// asks once per `SIGCHLD` (coreutils' `timeout` in `sigsuspend`, the
    /// child watchers of .NET and libuv) never asked again, and waited for
    /// ever for a child that was long dead.
    fn wait_for_leaving_child(cx: &mut ServiceCtx) -> i64 {
        cx.retry_busy();
        0
    }

    /// `waitid(idtype, id, infop, options, rusage)` — the siginfo-based wait.
    /// Reaps a zombie child (or, with `WNOWAIT`, reports without reaping) and
    /// fills a `siginfo_t` instead of `wait4`'s status word.
    #[allow(clippy::too_many_arguments, clippy::unused_self)]
    fn sys_waitid(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        idtype: u64,
        id: i64,
        infop: u64,
        options: u64,
        rusage: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const P_ALL: u64 = 0;
        const P_PID: u64 = 1;
        const P_PGID: u64 = 2;
        const P_PIDFD: u64 = 3;
        const WNOHANG: u64 = 1;
        const WSTOPPED: u64 = 2; // report a job-control-stopped child
        const WEXITED: u64 = 4; // report an exited child
        const WCONTINUED: u64 = 8; // report a continued child
        const WNOWAIT: u64 = 0x0100_0000;
        // __WNOTHREAD | __WALL | __WCLONE: accepted (threads are never waitable
        // children here, so they change nothing).
        const WLINUX: u64 = 0xe000_0000;
        const SIGCHLD: i32 = 17;
        const SIGCONT: i32 = 18;
        const CLD_TRAPPED: i32 = 4;
        const CLD_STOPPED: i32 = 5;
        const CLD_CONTINUED: i32 = 6;
        if options & !(WNOHANG | WSTOPPED | WEXITED | WCONTINUED | WNOWAIT | WLINUX) != 0
            || options & (WEXITED | WSTOPPED | WCONTINUED) == 0
        {
            return err(Errno::EINVAL);
        }
        // P_PIDFD names the child by a pidfd (`pidfd_open`/`CLONE_PIDFD`): the
        // same wait as P_PID on its target, except that an O_NONBLOCK pidfd
        // makes a would-block wait EAGAIN instead of parking.
        let (idtype, id, pidfd_nonblock) = match idtype {
            P_PIDFD => match self.pidfd_target(cx, id as i32) {
                Ok((pid, nonblock)) => (P_PID, i64::from(pid), nonblock),
                Err(e) => return e,
            },
            P_ALL | P_PID | P_PGID => (idtype, id, false),
            _ => return err(Errno::EINVAL),
        };
        let cur = cx.cur.pid;
        let matches_id = |p: &ProcInfo| match idtype {
            P_ALL => true,
            P_PID => i64::from(p.pid) == id,
            P_PGID => i64::from(pgid_of(p)) == id,
            _ => false,
        };
        let mut zombie = None;
        let mut leaving = false; // a dead child a CPU hasn't let go of yet
        let mut stopped = None; // (pid, stop signal)
        let mut continued = None; // pid
        let mut has_child = false;
        let group = Self::waiting_group(sh, cx, options);
        for p in sh.procs.iter().flatten() {
            if group.contains(&p.info.ppid) && !p.info.is_thread && matches_id(&p.info) {
                has_child = true;
                match p.info.run {
                    // (Not one still finishing its exit on another CPU, which
                    // is waited for, nor one whose tracer hasn't heard of it
                    // yet: see wait4.)
                    RunState::Zombie(code)
                        if zombie.is_none()
                            && options & WEXITED != 0
                            && (p.info.tracer() == 0 || p.info.tracer() == cur) =>
                    {
                        if p.settled() {
                            zombie = Some((p.info.pid, code, p.info.reaped_cpu_ns()));
                        } else {
                            leaving = true;
                        }
                    }
                    RunState::Stopped(sig) if !p.info.stop_reported && stopped.is_none() => {
                        stopped = Some((p.info.pid, sig));
                    }
                    _ => {}
                }
                if p.info.continued && continued.is_none() {
                    continued = Some(p.info.pid);
                }
            }
        }
        // A `siginfo_t` for a child job-control event (CLD_STOPPED/CLD_CONTINUED):
        // si_signo=SIGCHLD, si_code=the event, si_pid=child, si_status=the signal.
        let write_child_si = |mem: &mut GuestMemory, code: i32, child: i32, status: i32| {
            if infop != 0 {
                let mut si = [0u8; 128];
                si[0..4].copy_from_slice(&SIGCHLD.to_le_bytes());
                si[8..12].copy_from_slice(&code.to_le_bytes());
                let visible = self.visible_pid(cx, child);
                si[16..20].copy_from_slice(&visible.to_le_bytes());
                si[24..28].copy_from_slice(&status.to_le_bytes());
                let _ = mem.write(infop, &si);
            }
        };
        if let Some((child, code, child_cpu)) = zombie {
            if infop != 0 {
                // siginfo_t: si_signo(0)=SIGCHLD(17), si_errno(4)=0,
                // si_code(8)=CLD_EXITED/CLD_KILLED, si_pid(16), si_uid(20),
                // si_status(24)=exit code or the killing signal.
                let mut si = [0u8; 128];
                si[0..4].copy_from_slice(&17i32.to_le_bytes());
                si[8..12].copy_from_slice(&code.si_code().to_le_bytes());
                let visible = self.visible_pid(cx, child);
                si[16..20].copy_from_slice(&visible.to_le_bytes());
                si[24..28].copy_from_slice(&code.si_status().to_le_bytes());
                let _ = mem.write(infop, &si);
            }
            if rusage != 0 {
                let _ = mem.write(rusage, &rusage_bytes(child_cpu));
            }
            // WNOWAIT reports without reaping — so it also doesn't collect the
            // child's CPU into the parent (that happens when it's actually reaped).
            if options & WNOWAIT == 0 {
                cx.cur.child_cpu_ns = cx.cur.child_cpu_ns.saturating_add(child_cpu);
                sh.remove_task(child, cx);
            }
            return 0;
        }
        // A tracer's tracees: their ptrace stops (CLD_TRAPPED, whatever the
        // options) and the exits of those that aren't its children.
        let (traced, report) = Self::ptrace_wait_scan(sh, cur, matches_id);
        has_child |= traced;
        let report =
            report.filter(|r| options & WEXITED != 0 || matches!(r, ptrace::TraceReport::Stop(..)));
        if let Some(r) = report {
            match r {
                ptrace::TraceReport::Stop(child, status) => {
                    write_child_si(mem, CLD_TRAPPED, child, (status >> 8) as i32);
                }
                ptrace::TraceReport::Exit(child, code) => {
                    write_child_si(mem, code.si_code(), child, code.si_status());
                }
            }
            if options & WNOWAIT == 0 {
                self.ptrace_consume(sh, cx, &r);
            }
            return 0;
        }
        // WSTOPPED: report a job-control-stopped child. WNOWAIT leaves the stop
        // un-latched so a later wait sees it again; otherwise latch it. Not reaped.
        if options & WSTOPPED != 0
            && let Some((child, sig)) = stopped
        {
            write_child_si(mem, CLD_STOPPED, child, sig);
            if options & WNOWAIT == 0 {
                for slot in sh.procs.iter_mut().flatten() {
                    if slot.info.pid == child {
                        slot.info.stop_reported = true;
                        break;
                    }
                }
            }
            return 0;
        }
        // WCONTINUED: report a continued child (si_status = SIGCONT). WNOWAIT
        // leaves the "continued" latch set; otherwise clear it. Not reaped.
        if options & WCONTINUED != 0
            && let Some(child) = continued
        {
            write_child_si(mem, CLD_CONTINUED, child, SIGCONT);
            if options & WNOWAIT == 0 {
                for slot in sh.procs.iter_mut().flatten() {
                    if slot.info.pid == child {
                        slot.info.continued = false;
                        break;
                    }
                }
            }
            return 0;
        }
        if !has_child {
            return err(Errno::ECHILD);
        }
        if leaving {
            return Self::wait_for_leaving_child(cx);
        }
        if options & WNOHANG != 0 {
            // Nothing waitable: Linux zeroes the siginfo (callers tell "no
            // child changed state" from a report by `si_pid == 0`).
            if infop != 0 {
                let _ = mem.write(infop, &[0u8; 128]);
            }
            return 0;
        }
        if pidfd_nonblock {
            return err(Errno::EAGAIN);
        }
        cx.block = true;
        0
    }

    /// `clone3(cl_args, size)` — the modern `clone`. Reads the full `clone_args`
    /// struct and forwards it to the shared [`Kernel::do_clone`] core. Unlike
    /// legacy `clone`, the termination signal and pidfd pointer are their own
    /// fields (not packed into `flags`/`parent_tid`), and `stack`+`stack_size`
    /// give the region rather than a pre-computed stack pointer.
    fn sys_clone3(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        args_ptr: u64,
        size: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        // The struct is versioned by size: 64 bytes (v0) through 88 (with the
        // set_tid/cgroup fields). A short size is malformed (EINVAL), one
        // over a page too big (E2BIG), as `copy_clone_args_from_user` has it.
        if size > PAGE_SIZE {
            return err(Errno::E2BIG);
        }
        if size < 64 {
            return err(Errno::EINVAL);
        }
        // One that can't be read is EFAULT: read as zeros, it was a `fork`.
        let Ok(raw) = mem.read_vec(args_ptr, size.min(88) as usize) else {
            return err(Errno::EFAULT);
        };
        // struct clone_args: flags@0, pidfd@8, child_tid@16, parent_tid@24,
        // exit_signal@32, stack@40, stack_size@48, tls@56, set_tid@64,
        // set_tid_size@72, cgroup@80.
        let rd = |off: usize| {
            raw.get(off..off + 8)
                .map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
        };
        let flags = rd(0);
        let pidfd_ptr = rd(8);
        let child_tid = rd(16);
        let parent_tid = rd(24);
        let exit_signal = rd(32);
        let stack = rd(40);
        let stack_size = rd(48);
        let tls = rd(56);
        // set_tid[] (request specific pids per namespace) is read for
        // completeness but not honored: nixvm assigns pids from its own counter,
        // so a set_tid request cannot be satisfied — Linux would return EINVAL if
        // the requested pid is taken, but since we never reuse pids the field is
        // simply ignored.
        let set_tid = if size >= 80 { rd(64) } else { 0 };
        let set_tid_size = if size >= 80 { rd(72) } else { 0 };
        let cgroup_fd = if size >= 88 { rd(80) } else { 0 };
        let _ = (set_tid, set_tid_size);
        // `CLONE_INTO_CGROUP`: the child starts in the cgroup `cgroup_fd`, a
        // directory in a cgroup2 mount, names.
        let cgroup = if flags & CLONE_INTO_CGROUP != 0 {
            if size < 88 {
                return err(Errno::EINVAL);
            }
            match self.cgroup_of_fd(cx, cgroup_fd) {
                Ok(node) => Some(node),
                Err(e) => return e,
            }
        } else {
            None
        };
        // The child SP is the top of the provided stack region (grows down); a
        // zero stack means "inherit the caller's" (do_clone leaves SP untouched).
        let sp = if stack == 0 {
            0
        } else {
            stack.wrapping_add(stack_size)
        };
        let ca = CloneArgs {
            // clone3's flags never carry the exit signal in their low byte.
            flags,
            stack_ptr: sp,
            parent_tid,
            child_tid,
            tls,
            exit_signal,
            pidfd_ptr,
            cgroup,
        };
        self.do_clone(sh, cx, &ca, vcpu, mem)
    }

    /// `close_range(first, last, flags)` — close every open fd in `[first,
    /// last]`. `flags` (e.g. `CLOSE_RANGE_CLOEXEC`) is ignored beyond the
    /// close itself.
    /// `close_range(first, last, flags)`: close every open descriptor in
    /// `[first, last]` — or, with `CLOSE_RANGE_CLOEXEC`, just mark them
    /// close-on-exec; `CLOSE_RANGE_UNSHARE` first gives the caller a private
    /// copy of a shared descriptor table (so siblings keep theirs).
    fn sys_close_range(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        first: u64,
        last: u64,
        flags: u64,
    ) -> i64 {
        const CLOSE_RANGE_UNSHARE: u64 = 1 << 1;
        const CLOSE_RANGE_CLOEXEC: u64 = 1 << 2;
        let (first, last) = (first as u32, last as u32);
        if flags & !(CLOSE_RANGE_UNSHARE | CLOSE_RANGE_CLOEXEC) != 0 || first > last {
            return err(Errno::EINVAL);
        }
        if flags & CLOSE_RANGE_UNSHARE != 0 {
            const CLONE_FILES: u64 = 0x400;
            let r = self.sys_unshare(sh, cx, CLONE_FILES);
            if r < 0 {
                return r;
            }
        }
        let targets: Vec<i32> = cx
            .cur
            .fds
            .iter()
            .map(|(n, _)| n)
            .filter(|&n| (first..=last).contains(&(n as u32)))
            .collect();
        for n in targets {
            if flags & CLOSE_RANGE_CLOEXEC != 0 {
                cx.cur.fds.set_cloexec(n, true);
            } else {
                let closed = cx.cur.fds.get(n).cloned();
                let _ = self.sys_close(cx, n);
                if let Some(f) = closed {
                    self.release_fd_locks(sh, cx, &f);
                    self.fsn_fd_closed_unlocked(cx, &f);
                }
            }
        }
        self.reap_orphans_locked(cx);
        0
    }

    /// `getresuid`/`getresgid` — write `(real, effective, saved)` = `(0,0,0)`
    /// (this VM is single-user root).
    #[allow(clippy::unused_self)] // method form keeps the dispatch table uniform
    fn sys_getres_id(&self, ids: [u32; 3], a: u64, b: u64, c: u64, mem: &mut GuestMemory) -> i64 {
        for (p, v) in [(a, ids[0]), (b, ids[1]), (c, ids[2])] {
            if p != 0 && mem.write(p, &v.to_le_bytes()).is_err() {
                return err(Errno::EFAULT);
            }
        }
        0
    }

    /// `setpgid(pid, pgid)` — set the process group of `pid` (0 = self) to
    /// `pgid` (0 = the target's own pid). Only the current task is tracked.
    #[allow(clippy::unused_self)]
    fn sys_setpgid(&self, sh: &mut Shared, cx: &mut ServiceCtx, pid: i32, pgid: i32) -> i64 {
        if pgid < 0 {
            return err(Errno::EINVAL);
        }
        if pid == 0 || pid == cx.cur.pid {
            cx.cur.pgid = if pgid == 0 { cx.cur.pid } else { pgid };
            return 0;
        }
        // Setting a child's process group (what a shell does to build a job): the
        // target must be an existing process. `pgid == 0` means the target's pid.
        for slot in sh.procs.iter_mut().flatten() {
            if slot.info.pid == pid {
                slot.info.pgid = if pgid == 0 { pid } else { pgid };
                return 0;
            }
        }
        err(Errno::ESRCH)
    }

    /// `getpgid(pid)` — the process group of `pid` (0 = self).
    #[allow(clippy::unused_self)]
    fn sys_getpgid(&self, sh: &mut Shared, cx: &mut ServiceCtx, pid: i32) -> i64 {
        if pid == 0 || pid == cx.cur.pid {
            return i64::from(pgid_of(&cx.cur));
        }
        for p in sh.procs.iter().flatten() {
            if p.info.pid == pid {
                return i64::from(pgid_of(&p.info));
            }
        }
        err(Errno::ESRCH)
    }

    /// `setsid()` — start a new session: sid = pgid = the caller's pid.
    #[allow(clippy::unused_self)]
    fn sys_setsid(&self, cx: &mut ServiceCtx) -> i64 {
        cx.cur.sid = cx.cur.pid;
        cx.cur.pgid = cx.cur.pid;
        i64::from(cx.cur.pid)
    }

    /// `getsid(pid)` — the session id of `pid` (0 = self).
    #[allow(clippy::unused_self)]
    fn sys_getsid(&self, sh: &mut Shared, cx: &mut ServiceCtx, pid: i32) -> i64 {
        if pid == 0 || pid == cx.cur.pid {
            return i64::from(if cx.cur.sid == 0 {
                cx.cur.pid
            } else {
                cx.cur.sid
            });
        }
        for p in sh.procs.iter().flatten() {
            if p.info.pid == pid {
                return i64::from(if p.info.sid == 0 {
                    p.info.pid
                } else {
                    p.info.sid
                });
            }
        }
        err(Errno::ESRCH)
    }

    /// `statx(dirfd, path, flags, mask, buf)` — the modern `stat`. Fills
    /// `struct statx` from the resolved node's [`Attrs`]: the basic stats,
    /// the birth time and attributes where the filesystem has them
    /// ([`stat::encode_statx`]). A reserved bit in `mask` is `EINVAL`
    /// (`STATX__RESERVED`).
    #[allow(clippy::too_many_arguments)]
    fn sys_statx(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        path_ptr: u64,
        flags: u64,
        mask: u64,
        buf: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        // AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT | AT_EMPTY_PATH and the
        // AT_STATX_SYNC_TYPE field (FORCE_SYNC / DONT_SYNC — nothing to sync).
        const VALID_FLAGS: u64 = 0x100 | 0x800 | 0x1000 | 0x6000;
        const AT_STATX_SYNC_TYPE: u64 = 0x6000;
        const STATX_RESERVED: u64 = 0x8000_0000;
        if flags & !VALID_FLAGS != 0
            || flags & AT_STATX_SYNC_TYPE == AT_STATX_SYNC_TYPE
            || mask & STATX_RESERVED != 0
        {
            return err(Errno::EINVAL);
        }
        let (a, path) = match self.stat_at_path(vfs, cx, dirfd, path_ptr, flags, mem) {
            Ok(found) => found,
            Err(e) => return e,
        };
        let mount_root = path.is_some_and(|p| vfs.is_mount_point(&p));
        let buf_bytes = stat::encode_statx(&a, mask as u32, mount_root);
        if mem.write(buf, &buf_bytes).is_err() {
            return err(Errno::EFAULT);
        }
        0
    }

    /// `memfd_create(name, flags)` — an anonymous, initially-empty read/write
    /// file: an *orphan* (see [`orphan`]) at the root, so it is in no
    /// directory and vanishes with its last descriptor, while its pages stay
    /// alive in the page cache for whoever still maps it. `MFD_CLOEXEC` and
    /// `MFD_ALLOW_SEALING` (else the memfd starts sealed against sealing) are
    /// honored; `MFD_EXEC`/`MFD_NOEXEC_SEAL` (`F_SEAL_EXEC`) are accepted;
    /// hugetlb memfds are refused (`EINVAL`, no huge pages).
    #[allow(clippy::unused_self)]
    fn sys_memfd_create(
        &self,
        sh: &mut Shared,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        name_ptr: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const MFD_CLOEXEC: u64 = 1;
        const MFD_ALLOW_SEALING: u64 = 2;
        const MFD_HUGETLB: u64 = 4;
        const MFD_NOEXEC_SEAL: u64 = 8;
        const MFD_EXEC: u64 = 0x10;
        if flags & !(MFD_CLOEXEC | MFD_ALLOW_SEALING | MFD_NOEXEC_SEAL | MFD_EXEC) != 0
            || flags & MFD_HUGETLB != 0
            || (flags & MFD_EXEC != 0 && flags & MFD_NOEXEC_SEAL != 0)
        {
            return err(Errno::EINVAL);
        }
        let Some(name) = read_path(mem, name_ptr) else {
            return err(Errno::EFAULT);
        };
        if name.len() > 249 {
            return err(Errno::EINVAL);
        }
        sh.memfd_seq += 1;
        let path = memfd_path(sh.memfd_seq, &name);
        // Executable unless asked not to be (and then sealed so it can't become so).
        let mode = if flags & MFD_NOEXEC_SEAL != 0 {
            0o666
        } else {
            0o777
        };
        if vfs.create(&path, mode).is_err() {
            return err(Errno::ENOSPC);
        }
        self.own_new_node(vfs, cx, &path);
        self.add_orphan(vfs, &path, false);
        // MFD_NOEXEC_SEAL implies a sealable memfd with F_SEAL_EXEC set.
        self.memfd_register(
            &path,
            flags & MFD_ALLOW_SEALING != 0,
            flags & MFD_NOEXEC_SEAL != 0,
        );
        let fd = cx.cur.fds.alloc(Fd::File {
            path: vfs.open_path(&path),
            offset: FileOffset::new(0),
            readable: true,
            writable: true,
        });
        cx.cur.fds.set_cloexec(fd, flags & MFD_CLOEXEC != 0);
        i64::from(fd)
    }

    /// `exit` — terminate just this task: run its `CLONE_CHILD_CLEARTID`
    /// notification (so a joiner wakes), close its fds (so pipe peers see EOF),
    /// and become a zombie until reaped.
    fn sys_exit(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        code: i32,
        mem: &mut GuestMemory,
    ) -> i64 {
        // A snapshot wanted at PID 1's exit (or at a failing process's) is
        // taken first (the call waits).
        if self.exit_snapshot_wanted(sh, cx, code & 0xff, false) {
            cx.block = true;
            cx.snapshot_hold = true;
            return 0;
        }
        self.exit_task(sh, cx, ExitCause::Exited(code & 0xff), mem)
    }

    /// Tear down the current task and make it a zombie with `cause`: the
    /// common tail of `exit`, `exit_group` and death by a fatal signal. Closes
    /// its fds (so pipe/socket peers see EOF), releases its memory, wakes a
    /// `CLONE_CHILD_CLEARTID` waiter, and notifies/reparents as below.
    fn exit_task(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        cause: ExitCause,
        mem: &mut GuestMemory,
    ) -> i64 {
        // Killed while a FIFO open waited for the other end: it's no end now.
        self.abandon_fifo_wait(cx);
        // It stops using its seccomp filters (and waiting on a supervisor).
        seccomp::release(&mut cx.cur);
        // The timers on its CPU clock expire no more, and those it holds go
        // to another thread (or, the process's last, with it).
        cx.cur.rlimits.cpu_timers().thread_gone(cx.cur.pid);
        #[cfg(feature = "darwin")]
        if let Some(d) = cx.cur.darwin.as_ref() {
            d.thread_exited();
        }
        ptimer::exit_timers(sh, cx);
        cx.cur.program = None;
        let ctid = cx.cur.clear_child_tid;
        let mm = cx.cur.mm;
        if ctid != 0 {
            // A copy-on-write page takes a frame, which an exiting task gets
            // past its memory cgroup's `memory.max` (Linux's
            // `should_force_charge`): no out-of-memory kill for it, whose
            // event another task would otherwise collect.
            mem.set_memcg(0);
            let _ = mem.write(ctid, &0u32.to_le_bytes());
            mem.set_memcg(cx.cur.memcg);
            // The kernel's CLONE_CHILD_CLEARTID wake is a shared-key wake.
            let key = Self::futex_key(cx, mem, ctid, false);
            Self::futex_wake_key(sh, key, i64::from(i32::MAX), u32::MAX);
        }
        // Only close the fds when this is the last user of the shared table: a
        // thread exiting while siblings live must leave the (`CLONE_FILES`)
        // table — and its pipe/socket references — intact. `check_in_files`
        // stores whatever remains back for the survivors.
        let files = cx.cur.files;
        let others_share = sh
            .procs
            .iter()
            .flatten()
            .any(|p| p.info.files == files && !matches!(p.info.run, RunState::Zombie(_)));
        if !others_share {
            for fd in cx.cur.fds.drain() {
                self.bump_pipe(&fd, false);
                self.release_fd_locks(sh, cx, &fd);
                self.fsn_fd_closed_unlocked(cx, &fd);
            }
        }
        // Last task of this address space: return its frames to the shared pool
        // (page tables + private data pages), so a long-lived process tree does
        // not accumulate dead processes' frames. Threads sharing the mm keep it.
        // Its writable shared file mappings are written back first.
        if !self.has_cowaiter(sh, mm) {
            self.write_back(cx, (0, u64::MAX), mem);
            sh.ipc.detach_mm(mm, mem);
            mem.retire();
            self.pc_gc(mem);
            sh.mmap_areas[mm].forget();
        }
        // (Held open by the descriptors, the mappings, or both.)
        self.reap_orphans_locked(cx);
        // The thread group's last task applies its SEM_UNDO adjustments (and
        // wakes anyone those unblock).
        let tgid = cx.cur.tgid;
        if !sh
            .procs
            .iter()
            .flatten()
            .any(|p| p.info.tgid == tgid && !matches!(p.info.run, RunState::Zombie(_)))
            && sh.ipc.exit_group(tgid)
        {
            sh.unpark_all();
        }
        if !sh
            .procs
            .iter()
            .flatten()
            .any(|p| p.info.tgid == tgid && !matches!(p.info.run, RunState::Zombie(_)))
        {
            self.release_process_locks(sh, tgid);
            // A snapshot taken (or asked) as it failed is done with, however
            // it ended in the end.
            self.process_snapshot_over(tgid);
            // A Darwin process's watchers (`EVFILT_PROC`) see it end.
            #[cfg(feature = "darwin")]
            if let Some(d) = cx.cur.darwin.as_ref() {
                d.process_exited(sh, cause.wait_status());
            }
        }
        cx.cur.run = RunState::Zombie(cause);
        // The signal a terminating child sends its parent. A plain fork uses
        // SIGCHLD, but `clone` can request any signal (or none). For a process
        // (non-thread) it is the child's own `exit_signal`. A thread's individual
        // death sends nothing — UNLESS the whole group is going down (exit_group
        // already zombified the leader), in which case the parent must receive the
        // *leader's* exit signal, not the (signal-less) thread's; find the leader
        // and use its signal only if it, too, is now a zombie.
        let exit_sig: u64 = if cx.cur.is_thread {
            sh.procs
                .iter()
                .flatten()
                .find(|p| p.info.pid == cx.cur.tgid)
                .filter(|p| matches!(p.info.run, RunState::Zombie(_)))
                .map_or(0, |p| u64::from(p.info.exit_signal))
        } else {
            u64::from(cx.cur.exit_signal)
        };
        // Notify the parent: post `exit_sig` (if any) and unpark it so a
        // `wait`/`sigsuspend` blocked for it re-checks and reaps this zombie. The
        // unpark is unconditional even when no signal is sent (a thread's death,
        // or `clone` with exit signal 0), so a parked `wait4` still re-runs and
        // reaps. A parent that left SIGCHLD at its default disposition just ignores
        // the signal (it is in the default-ignored set); one with a handler (the
        // shell) gets it delivered. `exit_group` funnels through here for the
        // current task, so this covers both exit paths.
        let ppid = cx.cur.ppid;
        let me = cx.cur.pid;
        // Orphans go to the nearest living ancestor that declared itself a
        // child subreaper (PR_SET_CHILD_SUBREAPER), else to their namespace's init.
        // If this task *is* that init, its namespace's tasks are dying with it, and
        // what's left goes to the one outside.
        self.close_pid_namespace_if_init(sh, cx);
        let new_parent = {
            let mut up = cx.cur.ppid;
            let mut found = self
                .pids
                .lock()
                .unwrap()
                .init_of(cx.cur.ns.pid)
                .filter(|&init| init != cx.cur.tgid)
                .unwrap_or(1);
            for _ in 0..64 {
                let Some(p) = sh.procs.iter().flatten().find(|p| p.info.pid == up) else {
                    break;
                };
                if p.info
                    .pr
                    .child_subreaper
                    .load(std::sync::atomic::Ordering::Relaxed)
                    && !matches!(p.info.run, RunState::Zombie(_))
                {
                    found = up;
                    break;
                }
                up = p.info.ppid;
            }
            found
        };
        // A thread's children stay in its process while another thread of it
        // lives, as on Linux.
        let new_parent = if sh.procs.iter().flatten().any(|p| {
            p.info.tgid == cx.cur.tgid
                && p.info.pid != me
                && !matches!(p.info.run, RunState::Zombie(_))
        }) {
            cx.cur.tgid
        } else {
            new_parent
        };
        // What the parent's handler, sigwaitinfo or signalfd reads with it:
        // si_code CLD_EXITED or CLD_KILLED, the child's pid, and si_status (the
        // `value` slot sits where si_status is).
        let (cld_code, cld_status) = match cause {
            ExitCause::Exited(code) => (1, code & 0xff),
            ExitCause::Signaled(sig) => (2, sig),
        };
        let chld_info = QueuedSig {
            code: cld_code,
            errno: 0,
            pid: cx.cur.tgid,
            uid: cx.cur.creds.ruid,
            value: u64::from(cld_status as u32),
        };
        // A tracer that isn't the parent hears of the exit first; the parent
        // gets its signal, and can reap, once the tracer has.
        let tracer = cx.cur.tracer();
        let tracer_first = tracer != 0 && tracer != ppid;
        if tracer_first {
            Self::notify_tracer(sh, &cx.cur, tracer, cld_code, cld_status);
        }
        // What this task traced is let go, or killed (`PTRACE_O_EXITKILL`).
        self.ptrace_tracer_exit(sh, me);
        // Any thread of the parent's process may be the one waiting, and the
        // signal goes to the process: to a thread of it still running if the
        // one named has exited.
        let parent_tgid = sh
            .procs
            .iter()
            .flatten()
            .find(|p| p.info.pid == ppid)
            .map_or(ppid, |p| p.info.tgid);
        let live = |p: &ProcInfo| !matches!(p.run, RunState::Zombie(_));
        let signalled = sh
            .procs
            .iter()
            .flatten()
            .find(|p| p.info.pid == ppid && live(&p.info))
            .or_else(|| {
                sh.procs
                    .iter()
                    .flatten()
                    .find(|p| p.info.tgid == parent_tgid && live(&p.info))
            })
            .map_or(ppid, |p| p.info.pid);
        for slot in sh.procs.iter_mut().flatten() {
            if slot.info.pid == signalled {
                if (1..=64).contains(&exit_sig) && !tracer_first {
                    let info = self.seen_by(slot.info.ns.pid, chld_info);
                    slot.info.raise_with(exit_sig, info);
                }
                slot.info.parked = false;
            }
            if slot.info.tgid == parent_tgid {
                slot.info.parked = false;
            }
            // Reparent our children (to a subreaper or init): an orphan must
            // not keep its dead parent's pid as `getppid()`, and its eventual
            // zombie must be reaped rather than stranding forever. A child that
            // armed PR_SET_PDEATHSIG gets that signal now that its parent died.
            // Children name the leader even if another thread forked
            // them or ran exit_group on behalf of the whole process.
            if slot.info.ppid == tgid && slot.info.tgid != tgid && new_parent != tgid {
                slot.info.ppid = new_parent;
                let ds = slot.info.pdeathsig;
                if (1..=64).contains(&ds) && slot.info.raise(ds) {
                    slot.info.parked = false;
                }
            }
        }
        // Make any `CLONE_PIDFD` descriptor pointing at this task readable, so a
        // parent polling the pidfd (rather than catching the exit signal) wakes.
        // Only a whole process becoming reapable satisfies a pidfd — an individual
        // thread's death does not (its group leader is still alive), so skip the
        // mark for a thread whose leader has not also exited.
        let group_gone = !cx.cur.is_thread
            || sh
                .procs
                .iter()
                .flatten()
                .find(|p| p.info.pid == cx.cur.tgid)
                .is_none_or(|p| matches!(p.info.run, RunState::Zombie(_)));
        if group_gone {
            cx.cur.life.end();
            let mut pf = self.pollfds.lock().unwrap();
            for pfd in &mut pf.pidfds {
                if pfd.target_pid == me || pfd.target_pid == cx.cur.tgid {
                    pfd.exited = true;
                }
            }
        }
        // A Darwin parent's `EVFILT_SIGNAL` saw the `SIGCHLD`.
        #[cfg(feature = "darwin")]
        Self::darwin_flush_wakes_locked(sh);
        0
    }

    /// `exit_group` — terminate the whole thread group: this task plus every
    /// sibling sharing our `tgid`. Each dying task closes its fds; the running
    /// task also runs its `CLONE_CHILD_CLEARTID` notification.
    fn sys_exit_group(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        code: i32,
        mem: &mut GuestMemory,
    ) -> i64 {
        if self.exit_snapshot_wanted(sh, cx, code & 0xff, true) {
            cx.block = true;
            cx.snapshot_hold = true;
            return 0;
        }
        self.exit_group_with(sh, cx, ExitCause::Exited(code & 0xff), mem)
    }

    /// Where the breakpoint instruction is that just trapped, the pc being
    /// `pc` after it (`code`: [`Exit::Breakpoint`]'s): on it on arm64 and
    /// 32-bit ARM, as Linux leaves it; before it on x86, where `int3`
    /// (`CC`), `int $3` (`CD 03`) and `int1` (`F1`) are traps. `None` if the
    /// bytes there are none of these (the code changed under it).
    fn trapped_at(&self, pc: u64, code: u64, mem: &GuestMemory) -> Option<u64> {
        if self.arch != Arch::X86_64 {
            return Some(pc);
        }
        let mut b = [0u8; 2];
        mem.read(pc.checked_sub(2)?, &mut b).ok()?;
        match (code, b) {
            (1, [_, 0xF1]) | (_, [_, 0xCC]) => Some(pc - 1),
            (_, [0xCD, 0x03]) => Some(pc - 2),
            _ => None,
        }
    }

    /// Whether a memory cgroup's out-of-memory kill of the current task —
    /// decided, and counted in the cgroup's `memory.events` — waits for the
    /// snapshot of that failure (`fault`: the address and pc of the page
    /// fault that asked for the memory, if one did). The task then keeps
    /// its `SIGKILL` pending, and dies of it before it runs anything again,
    /// whatever memory has come free by then: the kill is not decided a
    /// second time, and a restore of the snapshot ends the process too.
    fn memcg_kill_waits(&self, cx: &mut ServiceCtx, fault: Option<(u64, u64)>) -> bool {
        cx.cur.oom_victim = true;
        let held = match fault {
            Some((addr, pc)) => self.fault_snapshot_wanted(cx, &signal::Fault::oom(addr), pc),
            None => self.signal_snapshot_wanted(cx, 9),
        };
        if held {
            cx.cur.pending |= 1 << (9 - 1);
            cx.cur.signal_resume = true;
            cx.cur.parked = false;
            cx.yield_now = true;
        }
        held
    }

    /// Terminate the current task's whole thread group with a fatal `sig`
    /// (a default-action signal, or an unhandled fault): the same teardown as
    /// `exit_group` — without it a killed process kept its fds open, so e.g. a
    /// pipe's reader never saw EOF and the shell hung — recorded as
    /// signal-terminated for `wait`. Must be called without `shared` held.
    pub(super) fn die_of_signal(&self, cx: &mut ServiceCtx, sig: u32, mem: &mut GuestMemory) {
        let mut sh = self.shared.lock().unwrap();
        self.exit_group_with(&mut sh, cx, ExitCause::Signaled(sig as i32), mem);
    }

    /// `exit_group` with an explicit exit cause (see [`Self::die_of_signal`]).
    fn exit_group_with(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        cause: ExitCause,
        mem: &mut GuestMemory,
    ) -> i64 {
        let tgid = cx.cur.tgid;
        // Zombify every sibling and note the distinct fd-table ids they used.
        // Their `info.fds` are placeholders — the real tables live in
        // `file_tables` (each shared table drained once, below).
        let mut files_ids: Vec<usize> = Vec::new();
        let mut tracers = Vec::new();
        let mut killed = false;
        for slot in &mut sh.procs {
            let Some(p) = slot.as_mut() else { continue };
            if p.info.tgid != tgid || matches!(p.info.run, RunState::Zombie(_)) {
                continue;
            }
            if !files_ids.contains(&p.info.files) {
                files_ids.push(p.info.files);
            }
            killed |= p.info.mm == cx.cur.mm;
            p.info.run = RunState::Zombie(cause);
            #[cfg(feature = "darwin")]
            if let Some(d) = p.info.darwin.as_ref() {
                d.thread_exited();
            }
            seccomp::release(&mut p.info);
            if p.info.tracer() != 0 {
                tracers.push(p.info.tracer());
            }
        }
        // A sibling between two steps on another CPU's worker (not checked
        // out, so marked dead right here) must not run again: its worker sees
        // this move under the memory lock this step holds.
        // (And one in user code on its CPU comes out of it now.)
        if killed {
            mem.kill_gen = mem.kill_gen.wrapping_add(1);
            mem.stop_runners();
        }
        // Their tracers have exits to hear of.
        for t in tracers {
            for p in sh.procs.iter_mut().flatten() {
                if p.info.pid == t {
                    p.info.parked = false;
                }
            }
        }
        // Close each distinct table's fds (`bump_pipe` briefly takes `pipes`
        // for a pipe fd or `net` for a socket fd — after `sh`, which this holds
        // — so the fds are collected first, then bumped after the `sh.procs`
        // borrow ends). The current task's table
        // is checked out into `cur.fds` (its slot is `None`), so it's skipped
        // here and closed by the `sys_exit` tail call.
        let mut to_close: Vec<Fd> = Vec::new();
        for f in files_ids {
            if let Some(Some(t)) = sh.file_tables.get_mut(f) {
                to_close.extend(t.drain());
            }
        }
        for fd in to_close {
            self.bump_pipe(&fd, false);
            self.fsn_fd_closed_unlocked(cx, &fd);
        }
        // A session leader's terminal is hung up (`ctty`).
        self.session_leader_exit(sh, cx);
        // `cx.cur` is this task, taken out of the table for its slice.
        self.exit_task(sh, cx, cause, mem)
    }

    // ---- files & fds ------------------------------------------------------

    /// `write(fd, buf, count)` — stdio sinks (fd 1/2), files, and pipes.
    /// `write(fd, buf, count)`. **fd-polymorphic**: a file write touches only
    /// the mount table (holds just `vfs`); a socket write holds just `net`; a
    /// pipe write holds just `pipes`; every other target (stdout/stderr/eventfd)
    /// lives in `shared` (holds just `sh`). The fd type is read from `cx`
    /// *without a lock*, then exactly one of the four locks is taken — never
    /// more than one — so a file write and another task's non-FS syscall run
    /// concurrently.
    fn sys_write(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        if let Some(result) = self.proc_control_write(cx, fd, buf, count, mem) {
            return result;
        }
        // A file in a cgroup2 mount: one acting on tasks is done here, and
        // one changing how they're scheduled has them take that on after.
        let cgroup_file = if self
            .cgroup_mounted
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            self.cgroup_file_of(cx, fd)
        } else {
            None
        };
        if let Some((node, file)) = &cgroup_file
            && let Some(result) = self.cgroup_control_write(cx, (*node, file), buf, count, mem)
        {
            return result;
        }
        match cx.cur.fds.get(fd as i32) {
            Some(Fd::File { .. }) => {
                let resync = cgroup_file.filter(|(_, f)| Self::is_cgroup_sched_file(f));
                let mut vfs = self.vfs_for(cx);
                let r = self.write_file_fd(&mut vfs, cx, fd, buf, count, mem);
                if r > 0 {
                    self.fsn_modify_fd(&mut vfs, cx, fd);
                }
                drop(vfs);
                // A cgroup's settings or controllers changed: its tasks take
                // them on now.
                if let Some((node, file)) = resync
                    && r >= 0
                {
                    self.cgroup_resync(cx, mem);
                    // A `memory.max` below what the cgroup holds: tasks are
                    // killed until it fits, the write waiting for each to go
                    // (and re-run after; writing the same limit again is
                    // harmless). A signal ends the wait, the write done.
                    if file == "memory.max" {
                        match self.memcg_shrink(cx, node, mem) {
                            cgroup::Shrink::Done => {}
                            cgroup::Shrink::Wait if self.first_handled_signal(cx).is_some() => {}
                            cgroup::Shrink::Wait => {
                                cx.cur.wake_deadline = Some(poll::now_ns() + 2_000_000);
                                cx.block = true;
                                return 0;
                            }
                            cgroup::Shrink::KillSelf => {
                                cx.cur.pending |= 1 << (9 - 1);
                                cx.cur.oom_victim = true;
                            }
                        }
                    }
                }
                r
            }
            Some(Fd::Socket { .. }) => {
                let mut net = self.net.lock().unwrap();
                let ret = self.write_socket_fd(&mut net, cx, fd, buf, count, mem);
                self.apply_sock_timeout(&net, cx, fd, net::SockDirection::Send, ret)
            }
            Some(f) if f.pipe_out().is_some() => {
                let mut pipes = self.pipes.lock().unwrap();
                self.write_pipe_fd(&mut pipes, cx, fd, buf, count, mem)
            }
            Some(Fd::Eventfd(..)) => {
                let mut pf = self.pollfds.lock().unwrap();
                self.write_pollfd_fd(&mut pf, cx, fd, buf, count, mem)
            }
            Some(Fd::PtyMaster(..) | Fd::PtySlave(..)) => {
                self.write_pty_fd(cx, fd, buf, count, mem)
            }
            Some(Fd::Device(d)) => d.clone().write(cx, buf, count, mem),
            _ => self.write_shared_fd(cx, fd, buf, count, mem),
        }
    }

    /// `write` to a pty end: master writes are terminal *input* (line
    /// discipline), slave writes are terminal *output* (post-processing). All
    /// bytes are accepted (nixvm's pty buffers are unbounded).
    fn write_pty_fd(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let f = cx.cur.fds.get(fd as i32).cloned();
        // The slave's output waits for the master to read it. A full terminal
        // takes what fits (a short write is normal here) or makes the writer wait.
        let count = if let Some(Fd::PtySlave(n)) = f {
            // A background group's write with `TOSTOP` (`ctty`).
            if let Some(r) = self.tty_write_check(cx, n) {
                return r;
            }
            let ptys = self.ptys.lock().unwrap();
            let room = ptys.slave_room(n) as u64;
            if room == 0 {
                if ptys.is_nonblock(n, false) {
                    return err(Errno::EAGAIN);
                }
                cx.block = true;
                return 0;
            }
            count.min(room)
        } else {
            count.min(pty::MAX_QUEUED as u64)
        };
        let Ok(data) = mem.read_vec(buf, count as usize) else {
            return err(Errno::EFAULT);
        };
        // Run the line discipline under the `ptys` lock, then release it before
        // taking `sh` to deliver any `ISIG`-generated signals (sh sorts *before*
        // ptys, so it must never be acquired while ptys is held).
        let signals = {
            let mut ptys = self.ptys.lock().unwrap();
            match f {
                Some(Fd::PtyMaster(n)) => ptys.master_write(n, &data),
                Some(Fd::PtySlave(n)) => {
                    ptys.slave_write(n, &data);
                    (Vec::new(), 0)
                }
                _ => return err(Errno::EBADF),
            }
        };
        let (sigs, pgrp) = signals;
        if !sigs.is_empty() && pgrp > 0 {
            let mut sh = self.shared.lock().unwrap();
            for sig in sigs {
                self.kernel_signal_pgrp(&mut sh, cx, pgrp, u64::from(sig));
            }
        }
        data.len() as i64
    }

    /// The `Fd::Eventfd` arm of [`Self::sys_write`]/[`Self::sys_writev`]: add to
    /// the eventfd counter. `pollfds`-only (the innermost lock). A full counter
    /// on a blocking eventfd sets the block flag and returns 0 (the caller drops
    /// the lock and re-traps) — it never blocks in place holding the lock.
    fn write_pollfd_fd(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        self.write_pollfd_src(pf, cx, fd, &Src::user(mem, buf, count))
    }

    /// [`Self::write_pollfd_fd`] for bytes wherever they are (a `writev`'s
    /// vector is one write, as Linux's `eventfd_write` takes its iterator).
    fn write_pollfd_src(&self, pf: &mut PollFds, cx: &mut ServiceCtx, fd: u64, src: &Src) -> i64 {
        let Some(Fd::Eventfd(i)) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        // The counter's eight bytes are all an eventfd takes of a write,
        // whatever its length: no more is read.
        let mut data = [0u8; 8];
        let n = src.len().min(8) as usize;
        if !src.read(0, &mut data[..n]) {
            return err(Errno::EFAULT);
        }
        self.write_eventfd(pf, cx, i, &data[..n])
    }

    /// The `Fd::Socket` arm of [`Self::sys_write`]/[`Self::sys_writev`]: send
    /// `count` bytes on the socket. `net`-only.
    fn write_socket_fd(
        &self,
        net: &mut Net,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let Some(Fd::Socket { sock, end }) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        self.write_socket(net, cx, sock, end, &Src::user(mem, buf, count), false)
    }

    /// The `Fd::PipeWrite` arm of [`Self::sys_write`]/[`Self::sys_writev`]:
    /// append `count` bytes to the pipe. `pipes`-only.
    fn write_pipe_fd(
        &self,
        pipes: &mut [Pipe],
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        self.write_pipe_src(pipes, cx, fd, &Src::user(mem, buf, count))
    }

    /// [`Self::write_pipe_fd`] for bytes wherever they are: a `writev`'s
    /// vector is one write, atomic and resumable as a `write`'s buffer is.
    fn write_pipe_src(&self, pipes: &mut [Pipe], cx: &mut ServiceCtx, fd: u64, src: &Src) -> i64 {
        let Some(f) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        let Some(i) = f.pipe_out() else {
            return err(Errno::EBADF);
        };
        let nonblock = f.fifo_open().map(FifoOpen::nonblock);
        self.write_pipe(pipes, cx, i, nonblock, src, false)
    }

    /// The `Fd::File` arm of [`Self::sys_write`]: write `count` bytes at the
    /// fd's offset and advance it. `vfs`-only.
    #[allow(clippy::unused_self)]
    fn write_file_fd(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let count = count.min(MAX_RW_COUNT);
        let Some(Fd::File {
            path,
            offset: ofs,
            writable,
            ..
        }) = cx.cur.fds.get(fd as i32).cloned()
        else {
            return err(Errno::EBADF);
        };
        let offset = ofs.get();
        if !writable {
            return err(Errno::EBADF); // fd opened O_RDONLY
        }
        // O_APPEND: every write goes to (the current) end of file, ignoring the
        // fd offset, then the offset lands past what was written.
        let write_off = if cx.cur.fds.is_append(fd as i32) {
            vfs.stat(&path.get()).map_or(offset, |a| a.size)
        } else {
            offset
        };
        let allowed = match self.fsize_allows(cx, write_off, count) {
            Ok(n) => n,
            Err(e) => return e,
        };
        let n = self.write_file_chunked(vfs, &path.get(), write_off, buf, allowed, mem);
        if n >= 0 {
            ofs.set(write_off.saturating_add(n as u64));
        }
        n
    }

    /// The non-`File`, non-`Socket`, non-`PipeWrite`, non-`Eventfd` arms of
    /// [`Self::sys_write`] (stdout/stderr). Sockets go through
    /// [`Self::write_socket_fd`] under `net`; pipes through
    /// [`Self::write_pipe_fd`] under `pipes`; eventfds through
    /// [`Self::write_pollfd_fd`] under `pollfds`.
    fn write_shared_fd(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let Some(s) = cx.cur.fds.get(fd as i32).and_then(Self::host_stream) else {
            return err(Errno::EBADF);
        };
        self.write_host_out(cx, s, &Src::user(mem, buf, count))
    }

    /// Which host stream (0 stdout, 1 stderr) a descriptor writes to.
    fn host_stream(f: &Fd) -> Option<usize> {
        match f {
            Fd::Stdout | Fd::Tty => Some(0),
            Fd::Stderr => Some(1),
            _ => None,
        }
    }

    /// A write of `src` to host stream `s`: as a pipe write, it takes
    /// everything before it returns (blocking, and carrying on where it got
    /// to, while the host is behind), or with `O_NONBLOCK` what fits
    /// (`EAGAIN` for nothing). The bytes leave guest memory as the stream
    /// has room for them, never more than its buffer holds at once: a write
    /// of gigabytes from a mapping the guest never touched costs the host
    /// what a small one does. Those that can't be read end it short
    /// (`EFAULT` for none).
    fn write_host_out(&self, cx: &mut ServiceCtx, s: usize, src: &Src) -> i64 {
        let total = src.len();
        let mut done = match Self::resume_from(cx, total) {
            Ok(done) => done,
            Err(wrote) => return wrote,
        };
        // What ends the write before all of it went: the partial count, or
        // this error for nothing.
        let ended = |cx: &mut ServiceCtx, done: u64, e: Errno| {
            cx.cur.io_progress = 0;
            if done > 0 { done as i64 } else { err(e) }
        };
        while done < total {
            let room = self.host_out.room(s);
            if room == 0 {
                break;
            }
            let want = (total - done).min(room as u64) as usize;
            let want = want.min(hostio::OUT_CAPACITY);
            let (read, took) = src.with(done, want, |bytes| {
                (bytes.len(), self.host_out.write(s, bytes))
            });
            match took {
                hostio::OutWrite::Taken(n) => done += n as u64,
                hostio::OutWrite::Full => break,
                hostio::OutWrite::Error => return ended(cx, done, Errno::EIO),
            }
            if read < want {
                return ended(cx, done, Errno::EFAULT);
            }
        }
        if done >= total {
            cx.cur.io_progress = 0;
            return total as i64;
        }
        if self.host_out.nonblock(s) {
            return ended(cx, done, Errno::EAGAIN);
        }
        cx.cur.io_progress = done;
        cx.block = true;
        0
    }

    /// Up to `data`'s length to host stream `s`, as `sendfile`/`splice`
    /// move it: what fits now (a short count), blocking (or `EAGAIN`) only
    /// when nothing does.
    fn write_host_out_some(&self, cx: &mut ServiceCtx, s: usize, data: &[u8]) -> i64 {
        match self.host_out.write(s, data) {
            hostio::OutWrite::Taken(n) => n as i64,
            hostio::OutWrite::Error => err(Errno::EIO),
            hostio::OutWrite::Full if self.host_out.nonblock(s) => err(Errno::EAGAIN),
            hostio::OutWrite::Full => {
                cx.block = true;
                0
            }
        }
    }

    /// `read(fd, buf, count)` — stdin, files, and pipes. **fd-polymorphic**,
    /// exactly like [`Self::sys_write`]: a file read holds only `vfs`, a socket
    /// read only `net`, a pipe read only `pipes`, every other source only `sh`.
    fn sys_read(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        match cx.cur.fds.get(fd as i32) {
            Some(Fd::File { .. }) => {
                let mut vfs = self.vfs_for(cx);
                let r = self.read_file_fd(&mut vfs, cx, fd, buf, count, mem);
                if r > 0 {
                    self.fsn_access_fd(&mut vfs, cx, fd);
                }
                r
            }
            Some(Fd::Socket { .. }) => {
                let mut net = self.net.lock().unwrap();
                let ret = self.read_socket_fd(&mut net, cx, fd, buf, count, mem);
                self.apply_sock_timeout(&net, cx, fd, net::SockDirection::Receive, ret)
            }
            Some(Fd::PipeRead(..)) => {
                let mut pipes = self.pipes.lock().unwrap();
                self.read_pipe_fd(&mut pipes, cx, fd, buf, count, mem)
            }
            Some(Fd::Eventfd(..) | Fd::Timerfd(..) | Fd::Signalfd(..)) => {
                let mut pf = self.pollfds.lock().unwrap();
                self.read_pollfd_fd(&mut pf, cx, fd, buf, count, mem)
            }
            Some(Fd::Inotify(file)) => {
                let file = Arc::clone(file);
                Self::read_inotify(cx, &file, &[(buf, count)], mem)
            }
            Some(Fd::PtyMaster(..) | Fd::PtySlave(..)) => self.read_pty_fd(cx, fd, buf, count, mem),
            Some(Fd::Device(d)) => {
                let d = d.clone();
                d.read(cx, buf, count, mem)
            }
            // A pidfd carries no data — `read` is EINVAL (it is only pollable).
            Some(Fd::Pidfd(..) | Fd::Namespace { .. } | Fd::DeviceFilter(_)) => err(Errno::EINVAL),
            // Nor does an NVIDIA device (the driver has no `read`): its events
            // are polled for, then fetched with `NV_ESC_RM_GET_EVENT_DATA`.
            #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
            Some(Fd::Nvidia(..)) => err(Errno::EINVAL),
            _ => {
                let mut sh = self.shared.lock().unwrap();
                self.read_shared_fd(&mut sh, cx, fd, buf, count, mem)
            }
        }
    }

    /// `read` from a pty end: master reads terminal output, slave reads terminal
    /// input (whole canonical lines when `ICANON`). Empty with the other end
    /// still open blocks (or `EAGAIN` if `O_NONBLOCK`); empty with it closed is
    /// EOF (0).
    fn read_pty_fd(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let f = cx.cur.fds.get(fd as i32).cloned();
        // A slave read in *non-canonical* mode is governed by VMIN/VTIME; the
        // master and canonical-slave paths keep the simple block-until-ready
        // behavior. Without VMIN/VTIME, a VMIN=0 read blocked forever instead of
        // returning after the VTIME timeout (a whole-VM hang for a lone reader).
        if let Some(Fd::PtySlave(n)) = f {
            // A background group's read (`ctty`).
            if let Some(r) = self.tty_check_io(cx, n, ctty::SIGTTIN) {
                return r;
            }
            let (canon, vmin, vtime_ds) = self.ptys.lock().unwrap().slave_read_params(n);
            if !canon {
                return self.read_pty_slave_noncanon(cx, n, vmin, vtime_ds, buf, count, mem);
            }
        }
        let (res, nonblock) = {
            let mut ptys = self.ptys.lock().unwrap();
            match f {
                Some(Fd::PtyMaster(n)) => (
                    ptys.master_read(n, count as usize),
                    ptys.is_nonblock(n, true),
                ),
                Some(Fd::PtySlave(n)) => (
                    ptys.slave_read(n, count as usize),
                    ptys.is_nonblock(n, false),
                ),
                _ => return err(Errno::EBADF),
            }
        };
        match res {
            None => {
                if nonblock {
                    return err(Errno::EAGAIN);
                }
                // Block; the dispatcher interrupts this with EINTR / SA_RESTART if
                // a caught signal (e.g. `^C` → SIGINT) is pending for this task.
                cx.block = true;
                0
            }
            Some(data) if data.is_empty() => 0, // EOF
            Some(data) => {
                if mem.write(buf, &data).is_err() {
                    return err(Errno::EFAULT);
                }
                data.len() as i64
            }
        }
    }

    /// A non-canonical (`ICANON` off) slave read, honoring `VMIN`/`VTIME`:
    /// - `VMIN==0`: return immediately with whatever is buffered; if nothing and
    ///   `VTIME>0`, wait up to `VTIME` deciseconds then return 0 (never blocks
    ///   forever); with `VTIME==0` it's a pure non-blocking poll.
    /// - `VMIN>0`: block until at least `VMIN` bytes are available (as Linux does
    ///   for `VTIME==0`), then return them. `VTIME` acts as an inter-byte timer
    ///   once some data has arrived.
    #[allow(clippy::too_many_arguments)]
    fn read_pty_slave_noncanon(
        &self,
        cx: &mut ServiceCtx,
        n: usize,
        vmin: usize,
        vtime_ds: u64,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let (avail, master_open) = self.ptys.lock().unwrap().slave_input(n);
        if avail == 0 && !master_open {
            cx.cur.wake_deadline = None;
            return 0; // EOF
        }
        let nonblock = self.ptys.lock().unwrap().is_nonblock(n, false);
        let ready = if vmin == 0 { avail > 0 } else { avail >= vmin };
        if ready {
            cx.cur.wake_deadline = None;
            let data = self
                .ptys
                .lock()
                .unwrap()
                .slave_read(n, count as usize)
                .unwrap_or_default();
            if mem.write(buf, &data).is_err() {
                return err(Errno::EFAULT);
            }
            return data.len() as i64;
        }
        // Not enough data yet.
        if nonblock {
            // VMIN==0 returns 0 (no data now); VMIN>0 with too few bytes → EAGAIN.
            return if vmin == 0 { 0 } else { err(Errno::EAGAIN) };
        }
        // A VTIME timer applies for VMIN==0, or for VMIN>0 once some bytes exist
        // (the inter-byte timer). VMIN==0/VTIME==0 is a pure poll → return 0.
        let timed = vtime_ds > 0 && (vmin == 0 || avail > 0);
        if !timed {
            if vmin == 0 {
                cx.cur.wake_deadline = None;
                return 0; // poll: nothing available
            }
            cx.block = true; // VMIN>0/VTIME==0: wait for VMIN bytes
            return 0;
        }
        let deadline = if let Some(dl) = cx.cur.wake_deadline {
            dl
        } else {
            let dl = poll::now_ns() + u128::from(vtime_ds) * 100_000_000; // deciseconds → ns
            cx.cur.wake_deadline = Some(dl);
            dl
        };
        if poll::now_ns() >= deadline {
            // Timed out: return whatever is buffered (0 for VMIN==0).
            cx.cur.wake_deadline = None;
            let data = self
                .ptys
                .lock()
                .unwrap()
                .slave_read(n, count as usize)
                .unwrap_or_default();
            if mem.write(buf, &data).is_err() {
                return err(Errno::EFAULT);
            }
            return data.len() as i64;
        }
        cx.block = true; // park until the deadline or until more data arrives
        0
    }

    /// The `Fd::Eventfd`/`Fd::Timerfd` arm of [`Self::sys_read`]/
    /// [`Self::sys_readv`]: drain the eventfd counter or the timerfd expiration
    /// count. `pollfds`-only (the innermost lock). An empty counter on a
    /// blocking fd sets the block flag and returns 0 (the caller drops the lock
    /// and re-traps) — it never blocks in place holding the lock.
    fn read_pollfd_fd(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        match cx.cur.fds.get(fd as i32).cloned() {
            Some(Fd::Eventfd(i)) => self.read_eventfd(pf, cx, i, buf, count, mem),
            Some(Fd::Timerfd(i)) => self.read_timerfd(pf, cx, i, buf, count, mem),
            Some(Fd::Signalfd(i)) => self.read_signalfd(pf, cx, i, buf, count, mem),
            _ => err(Errno::EBADF),
        }
    }

    /// The `Fd::Socket` arm of [`Self::sys_read`]/[`Self::sys_readv`]: receive
    /// up to `count` bytes from the socket. `net`-only.
    fn read_socket_fd(
        &self,
        net: &mut Net,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let Some(Fd::Socket { sock, end }) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        self.read_socket(net, cx, sock, end, buf, count, mem)
    }

    /// The `Fd::PipeRead` arm of [`Self::sys_read`]/[`Self::sys_readv`]: drain
    /// up to `count` bytes from the pipe. `pipes`-only. An empty pipe with
    /// writers still open sets the block flag and returns 0 (the caller drops
    /// the lock and re-traps) — it never blocks in place holding the lock.
    fn read_pipe_fd(
        &self,
        pipes: &mut [Pipe],
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let Some(f @ Fd::PipeRead(i, _)) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        let nonblock = f.fifo_open().map(FifoOpen::nonblock);
        self.read_pipe(pipes, cx, i, nonblock, buf, count, mem)
    }

    /// The `Fd::File` arm of [`Self::sys_read`]: read at the fd's offset and
    /// advance it. `vfs`-only.
    #[allow(clippy::unused_self)]
    fn read_file_fd(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let Some(Fd::File {
            path,
            offset: ofs,
            readable,
            ..
        }) = cx.cur.fds.get(fd as i32)
        else {
            return err(Errno::EBADF);
        };
        if !readable {
            return err(Errno::EBADF); // fd opened O_WRONLY
        }
        let r = self.read_file_chunked(vfs, &path.get(), ofs.get(), buf, count, ofs.noatime(), mem);
        if r > 0 {
            ofs.add(r as u64);
        }
        r
    }

    /// Read up to `count` bytes of `path` at `off` into guest `buf`, in
    /// bounded host chunks (a guest asking for `SSIZE_MAX` bytes must not
    /// make the host allocate that), stopping at EOF. Returns the bytes read,
    /// `EFAULT` if the buffer faults before anything was read. `noatime` is
    /// the descriptor's `O_NOATIME`.
    #[allow(clippy::too_many_arguments)]
    fn read_file_chunked(
        &self,
        vfs: &mut MountTable,
        path: &str,
        off: u64,
        buf: u64,
        count: u64,
        noatime: bool,
        mem: &mut GuestMemory,
    ) -> i64 {
        const CHUNK: u64 = 1 << 20;
        let count = count.min(MAX_RW_COUNT);
        let mut total = 0u64;
        while total < count {
            let want = (count - total).min(CHUNK);
            let mut tmp = vec![0u8; want as usize];
            let n = match self.vfs_read(vfs, path, off + total, &mut tmp, noatime) {
                Ok(n) => n,
                Err(e) if total == 0 => return io_errno(&e),
                Err(_) => break,
            };
            if mem.write(buf + total, &tmp[..n]).is_err() {
                return if total > 0 {
                    total as i64
                } else {
                    err(Errno::EFAULT)
                };
            }
            total += n as u64;
            // A backend may answer a large read in parts (an image layer a
            // block at a time); only nothing at all is the end of the file.
            // A regular file's read is all of it, up to EOF — the JVM reads
            // its CDS heap region in one call and refuses a short one.
            if n == 0 {
                break;
            }
        }
        total as i64
    }

    /// The non-`File`, non-`Socket`, non-`PipeRead`, non-`Eventfd`/`Timerfd`
    /// arms of [`Self::sys_read`] (stdin), backed by `shared`. Sockets go
    /// through [`Self::read_socket_fd`] under `net`; pipes through
    /// [`Self::read_pipe_fd`] under `pipes`; eventfds/timerfds through
    /// [`Self::read_pollfd_fd`] under `pollfds`.
    fn read_shared_fd(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        match cx.cur.fds.get(fd as i32).cloned() {
            Some(Fd::Stdin | Fd::Tty) if self.interactive => {
                // Draw from the buffered terminal input; block (re-trap) when it
                // is empty and not yet closed, so the embedder can pump more.
                if sh.stdin_buf.is_empty() {
                    if sh.stdin_closed {
                        sh.stdin_waiting = false;
                        return 0; // EOF
                    }
                    sh.stdin_waiting = true;
                    cx.block = true;
                    return 0;
                }
                sh.stdin_waiting = false;
                let n = (count as usize).min(sh.stdin_buf.len());
                let chunk: Vec<u8> = sh.stdin_buf.drain(..n).collect();
                if mem.write(buf, &chunk).is_err() {
                    return err(Errno::EFAULT);
                }
                n as i64
            }
            Some(Fd::Stdin | Fd::Tty) => {
                // Off this thread: a read with nothing there blocks (re-traps)
                // instead of holding the machine in the host kernel.
                if count == 0 {
                    return 0;
                }
                match self
                    .stdin
                    .read(count.min(1 << 20) as usize, &|| self.snap.pending())
                {
                    hostio::HostRead::Data(bytes) => {
                        if mem.write(buf, &bytes).is_err() {
                            return err(Errno::EFAULT);
                        }
                        bytes.len() as i64
                    }
                    hostio::HostRead::Eof => 0,
                    hostio::HostRead::Error => err(Errno::EIO),
                    hostio::HostRead::Pending => {
                        cx.block = true;
                        0
                    }
                }
            }
            _ => err(Errno::EBADF),
        }
    }

    /// Read from pipe `i`. Empty with writers still open -> block; empty with no
    /// writers -> EOF (0).
    #[allow(clippy::unused_self)]
    #[allow(clippy::too_many_arguments)]
    fn read_pipe(
        &self,
        pipes: &mut [Pipe],
        cx: &mut ServiceCtx,
        i: usize,
        nonblock: Option<bool>,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if pipes[i].buf.is_empty() {
            if pipes[i].writers > 0 {
                // Empty but still open: a non-blocking reader gets EAGAIN; a
                // blocking one parks (re-trap) until a writer feeds the pipe.
                if nonblock.unwrap_or(pipes[i].read_nonblock) {
                    return err(Errno::EAGAIN);
                }
                cx.block = true;
            }
            return 0;
        }
        let n = count.min(pipes[i].buf.len() as u64) as usize;
        let data: Vec<u8> = pipes[i].buf.drain(..n).collect();
        if mem.write(buf, &data).is_err() {
            return err(Errno::EFAULT);
        }
        n as i64
    }

    /// Write `src` to pipe `i`, as much as fits, as Linux's `pipe_write`
    /// (`fs/pipe.c`). The bytes are copied from where they are into the room
    /// the pipe has, so a huge write never stages more than the pipe holds.
    /// With no reader left it raises `SIGPIPE` on the writer unless
    /// `nosignal` (so `producer | consumer` dies when the consumer exits),
    /// after a part of the write went in as before any did, and answers that
    /// part, or `EPIPE` for none. A write of up to `PIPE_BUF` bytes goes in
    /// whole or not at all. Bytes that can't be read end it short (`EFAULT`
    /// for none).
    ///
    /// A blocking write that doesn't fit parks the task, remembering how far it
    /// got in [`ProcInfo::io_progress`]; the re-run after a reader makes room
    /// carries on from there, so the guest sees one complete write, as on Linux.
    /// (What it reads then is what the buffer holds then: a sibling thread
    /// may have changed it, or made it shorter than what already went.)
    fn write_pipe(
        &self,
        pipes: &mut [Pipe],
        cx: &mut ServiceCtx,
        i: usize,
        nonblock: Option<bool>,
        src: &Src,
        nosignal: bool,
    ) -> i64 {
        let total = src.len();
        let done = match Self::resume_from(cx, total) {
            Ok(done) => done,
            Err(wrote) => return wrote,
        };
        if pipes[i].readers == 0 {
            cx.cur.io_progress = 0;
            if !nosignal {
                self.raise_sigpipe(cx);
            }
            return if done > 0 {
                done as i64
            } else {
                err(Errno::EPIPE)
            };
        }
        let remaining = total - done;
        let room = pipes[i].capacity.saturating_sub(pipes[i].buf.len()) as u64;
        let n = if remaining <= PIPE_ATOMIC_WRITE && room < remaining {
            0
        } else {
            remaining.min(room)
        };
        let mut got = src.append(done, n as usize, &mut pipes[i].buf) as u64;
        let short = got < n;
        if short {
            // The rest of the buffer can't be read. Linux fills a pipe a
            // page at a time and writes no page it couldn't fill
            // (`anon_pipe_write`): what stays written is the whole pages
            // before the fault, counted from the start of the call's data.
            let whole = ((done + got) & !(PIPE_ATOMIC_WRITE - 1)).max(done) - done;
            let buf = &mut pipes[i].buf;
            buf.truncate(buf.len() - (got - whole) as usize);
            got = whole;
        }
        if got > 0 {
            pipes[i].writes += 1;
        }
        let done = done + got;
        if short {
            cx.cur.io_progress = 0;
            return if done > 0 {
                done as i64
            } else {
                err(Errno::EFAULT)
            };
        }
        if done >= total {
            cx.cur.io_progress = 0;
            return total as i64;
        }
        if nonblock.unwrap_or(pipes[i].write_nonblock) {
            cx.cur.io_progress = 0;
            return if done > 0 {
                done as i64
            } else {
                err(Errno::EAGAIN)
            };
        }
        cx.cur.io_progress = done;
        cx.block = true;
        0
    }

    /// Where a write of `total` bytes carries on from: what an earlier pass
    /// of the call moved before it parked ([`ProcInfo::io_progress`]). `Err`
    /// with that count when the call no longer has as much to write, a
    /// sibling thread having shortened its vector while it was parked: what
    /// was written is what it answers.
    pub(super) fn resume_from(cx: &mut ServiceCtx, total: u64) -> Result<u64, i64> {
        let done = cx.cur.io_progress;
        if done > total {
            cx.cur.io_progress = 0;
            return Err(done as i64);
        }
        Ok(done)
    }

    /// The answer of a write whose vector can't be taken, `e`: unless an
    /// earlier pass of the call moved bytes before it parked and a sibling
    /// thread spoiled the vector since, when what was written is the answer.
    pub(super) fn wrote_or(cx: &mut ServiceCtx, e: i64) -> i64 {
        match std::mem::take(&mut cx.cur.io_progress) {
            0 => e,
            done => done as i64,
        }
    }

    /// Post `SIGPIPE` to the current task — a write to a reader-less pipe/socket.
    /// Its default action terminates the process; a caught/ignored SIGPIPE lets
    /// the write's `EPIPE` return surface instead.
    #[allow(clippy::unused_self)]
    pub(super) fn raise_sigpipe(&self, cx: &mut ServiceCtx) {
        cx.cur.pending |= 1u64 << (SIGPIPE - 1);
    }

    /// `pread64(fd, buf, count, offset)` — read at `offset` without moving the
    /// fd's position. Files only (a pipe/socket has no position → `ESPIPE`).
    #[allow(clippy::too_many_arguments, clippy::unused_self)]
    fn sys_pread(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        offset: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        // A position below zero is refused before the descriptor is looked
        // at (`ksys_pread64`).
        if (offset as i64) < 0 {
            return err(Errno::EINVAL);
        }
        let Some(Fd::File {
            path,
            readable,
            offset: ofs,
            ..
        }) = cx.cur.fds.get(fd as i32).cloned()
        else {
            return err(Errno::ESPIPE);
        };
        if !readable {
            return err(Errno::EBADF); // fd opened O_WRONLY
        }
        self.read_file_chunked(vfs, &path.get(), offset, buf, count, ofs.noatime(), mem)
    }

    /// `pwrite64(fd, buf, count, offset)` — write at `offset` without moving
    /// the fd's position.
    #[allow(clippy::too_many_arguments, clippy::unused_self)]
    fn sys_pwrite(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        offset: u64,
        mem: &GuestMemory,
    ) -> i64 {
        if (offset as i64) < 0 {
            return err(Errno::EINVAL); // as `sys_pread`
        }
        let count = match self.fsize_allows(cx, offset, count) {
            Ok(n) => n,
            Err(e) => return e,
        };
        let count = count.min(MAX_RW_COUNT);
        let Some(Fd::File { path, writable, .. }) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::ESPIPE);
        };
        if !writable {
            return err(Errno::EBADF); // fd opened O_RDONLY
        }
        self.write_file_chunked(vfs, &path.get(), offset, buf, count, mem)
    }

    /// Write `count` bytes of guest memory at `buf` to `path` at `off`, in
    /// bounded host chunks: a guest writing `MAX_RW_COUNT` bytes from a huge
    /// mapping it never touched must not make the host allocate that. Returns
    /// the bytes written, or the error if nothing was (`EFAULT` when the
    /// buffer faults first).
    fn write_file_chunked(
        &self,
        vfs: &mut MountTable,
        path: &str,
        off: u64,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const CHUNK: u64 = 1 << 20;
        let mut total = 0u64;
        // One buffer for the call (a new one a chunk, zeroed and filled, was
        // most of what 2 GiB from a mapping nobody touched took).
        let mut chunk = vec![0u8; count.min(CHUNK) as usize];
        loop {
            let want = (count - total).min(CHUNK);
            let data = &mut chunk[..want as usize];
            if mem.read(buf.wrapping_add(total), data).is_err() {
                return if total > 0 {
                    total as i64
                } else {
                    err(Errno::EFAULT)
                };
            }
            let n = match self.vfs_write(vfs, path, off.saturating_add(total), data) {
                Ok(n) => n as u64,
                Err(e) if total == 0 => return io_errno(&e),
                Err(_) => break,
            };
            total += n;
            // A short write (a full disk, a file that takes records) ends it,
            // as does the last chunk; an empty write is still made once.
            if n < want || total >= count {
                break;
            }
        }
        total as i64
    }

    /// `preadv(fd, iov, iovcnt, offset)` — scatter a positioned read across
    /// iovecs. `offset` is `pos_l` (`pos_h`, the 32-bit-compat high word, is 0
    /// for 64-bit callers).
    #[allow(clippy::too_many_arguments)]
    fn sys_preadv(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        iov: u64,
        iovcnt: u64,
        offset: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        // (`do_preadv` and `do_pwritev`: before anything else.)
        if (offset as i64) < 0 {
            return err(Errno::EINVAL);
        }
        // (Then the descriptor, and whether it has a position at all, before
        // the vector is looked at.)
        match cx.cur.fds.get(fd as i32) {
            None => return err(Errno::EBADF),
            Some(Fd::File { .. }) => {}
            Some(_) => return err(Errno::ESPIPE),
        }
        let v = match IoVec::import(mem, iov, iovcnt) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let mut cur = offset;
        let total = Self::scatter(cx, v.segs(), |cx, base, len| {
            let r = self.sys_pread(vfs, cx, fd, base, len, cur, mem);
            if r > 0 {
                cur += r as u64;
            }
            r
        });
        if total > 0 {
            self.fsn_access_fd(vfs, cx, fd);
        }
        total
    }

    /// `pwritev(fd, iov, iovcnt, offset)` — gather a positioned write.
    #[allow(clippy::too_many_arguments)]
    fn sys_pwritev(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        iov: u64,
        iovcnt: u64,
        offset: u64,
        mem: &GuestMemory,
    ) -> i64 {
        // (`do_preadv` and `do_pwritev`: before anything else.)
        if (offset as i64) < 0 {
            return err(Errno::EINVAL);
        }
        // (Then the descriptor, and whether it has a position at all, before
        // the vector is looked at.)
        match cx.cur.fds.get(fd as i32) {
            None => return err(Errno::EBADF),
            Some(Fd::File { .. }) => {}
            Some(_) => return err(Errno::ESPIPE),
        }
        let v = match IoVec::import(mem, iov, iovcnt) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let mut cur = offset;
        let total = Self::scatter(cx, v.segs(), |cx, base, len| {
            let r = self.sys_pwrite(vfs, cx, fd, base, len, cur, mem);
            if r > 0 {
                cur += r as u64;
            }
            r
        });
        if total > 0 {
            self.fsn_modify_fd(vfs, cx, fd);
        }
        total
    }

    /// `ftruncate(fd, len)` — resize the file the fd refers to.
    #[allow(clippy::unused_self)]
    fn sys_ftruncate(&self, vfs: &mut MountTable, cx: &mut ServiceCtx, fd: u64, len: u64) -> i64 {
        if self.fsize_allows(cx, len, 1).is_err() {
            return err(Errno::EFBIG);
        }
        let Some(Fd::File { path, writable, .. }) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        if !writable {
            return err(Errno::EBADF); // ftruncate needs an fd open for writing
        }
        // An append-only file isn't cut, even through a descriptor that
        // appends to it (`do_ftruncate`).
        if let Some(a) = vfs.stat(&path.get()).filter(|a| a.flags != 0)
            && let Err(e) = Self::may_truncate_flagged(&a, false)
        {
            return e;
        }
        match self.vfs_truncate(vfs, &path.get(), len) {
            Ok(()) => {
                self.fsn_truncate(vfs, &path.get());
                0
            }
            Err(e) => io_errno(&e),
        }
    }

    /// `truncate(path, len)` — resize by path.
    fn sys_truncate(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        pathptr: u64,
        len: u64,
        mem: &GuestMemory,
    ) -> i64 {
        if self.fsize_allows(cx, len, 1).is_err() {
            return err(Errno::EFBIG);
        }
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        let (abs, a) = match self.node_at(vfs, cx, AT_FDCWD, &rel, true) {
            Ok(Opening { node: None, .. }) => return err(Errno::EINVAL), // a pipe
            Ok(Opening { path, node, .. }) => (path, node),
            Err(e) => return e,
        };
        match a.as_ref().map(|a| a.kind) {
            Some(NodeKind::Dir) => return err(Errno::EISDIR),
            Some(NodeKind::File) | None => {}
            Some(_) => return err(Errno::EINVAL),
        }
        if let Some(a) = a {
            if let Err(e) = self.may_access_file(vfs, cx, &abs, &a, perm::MAY_WRITE) {
                return e;
            }
            if let Err(e) = Self::may_truncate_flagged(&a, true) {
                return e;
            }
            if let Err(e) = self.deny_write(vfs, cx, &abs, &a) {
                return e;
            }
            // A file already that long is left as it is, its times too:
            // only a change of size is a modification here (`ftruncate`
            // and `O_TRUNC` always are one, `do_truncate`'s `ATTR_MTIME`).
            // But for a tmpfs file that holds anything, whose pages
            // `shmem_setattr` goes over anyway, stamping as it does
            // (`shmem_truncate_range`).
            if a.size == len
                && (len == 0 || vfs.fs_type_at(&abs) != Some("tmpfs"))
                && vfs.check_write(&abs).is_ok()
            {
                self.fsn_truncate(vfs, &abs);
                return 0;
            }
        }
        match self.vfs_truncate(vfs, &abs, len) {
            Ok(()) => {
                self.fsn_truncate(vfs, &abs);
                0
            }
            Err(e) => io_errno(&e),
        }
    }

    /// `fallocate(fd, mode, offset, len)`. Default mode (0) grows the file to at
    /// least `offset + len`. `FALLOC_FL_PUNCH_HOLE` (which must be combined with
    /// `FALLOC_FL_KEEP_SIZE`) zeroes the byte range without changing the file
    /// size. Other modes are accepted as no-ops.
    #[allow(clippy::unused_self)]
    fn sys_fallocate(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        mode: u64,
        offset: u64,
        len: u64,
    ) -> i64 {
        const FALLOC_FL_KEEP_SIZE: u64 = 0x01;
        const FALLOC_FL_PUNCH_HOLE: u64 = 0x02;
        const FALLOC_FL_ZERO_RANGE: u64 = 0x10;
        let Some(Fd::File { path, writable, .. }) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        if !writable {
            return err(Errno::EBADF); // fallocate needs a writable fd
        }
        if (offset as i64) < 0 || (len as i64) <= 0 || offset.checked_add(len).is_none() {
            return err(Errno::EINVAL);
        }
        // Collapsing and inserting ranges (and unsharing) are for block
        // filesystems; tmpfs answers EOPNOTSUPP, as here.
        if mode & !(FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE | FALLOC_FL_ZERO_RANGE) != 0 {
            return err(Errno::EOPNOTSUPP);
        }
        let attrs = vfs.stat(&path.get());
        // An append-only file is only preallocated, an immutable one not
        // even that (`vfs_fallocate`).
        if let Some(a) = attrs.as_ref().filter(|a| a.flags != 0)
            && let Err(e) = Self::may_fallocate_flagged(a, mode & !FALLOC_FL_KEEP_SIZE == 0)
        {
            return e;
        }
        let cur = attrs.map_or(0, |a| a.size);
        let end = offset + len;
        if mode & (FALLOC_FL_PUNCH_HOLE | FALLOC_FL_ZERO_RANGE) != 0 {
            // PUNCH_HOLE requires KEEP_SIZE and never extends the file; it
            // zeroes the part of the range inside the file (freeing a
            // shared-memory file's pages there). It's a write, as far as seals go.
            if mode & FALLOC_FL_PUNCH_HOLE != 0 && mode & FALLOC_FL_KEEP_SIZE == 0 {
                return err(Errno::EINVAL);
            }
            if self.seal_blocks_write(vfs, &path.get(), offset, 0) {
                return err(Errno::EPERM);
            }
            let zero_end = end.min(cur);
            if zero_end > offset {
                if let Some(obj) = vfs.page_id(&path.get()).and_then(|id| self.shm.obj(id)) {
                    obj.punch(offset, zero_end - offset);
                } else {
                    // A hole where the backend can make one (a mapped file's
                    // cached pages are kept in step by writing the zeros).
                    let punched = if self.pc_is_cached(vfs, &path.get()) {
                        Err(io::Error::from_raw_os_error(95)) // EOPNOTSUPP
                    } else {
                        vfs.punch_hole(&path.get(), offset, zero_end - offset)
                    };
                    match punched {
                        Ok(()) => {}
                        Err(e) if e.raw_os_error() == Some(95) => {
                            // A megabyte of zeros at a time: the range is
                            // as long as the file, which a sparse one makes
                            // any length for nothing, and it was all made
                            // in host memory first.
                            const PIECE: u64 = 1 << 20;
                            let zeros = vec![0u8; (zero_end - offset).min(PIECE) as usize];
                            let mut at = offset;
                            while at < zero_end {
                                let n = (zero_end - at).min(PIECE) as usize;
                                if let Err(e) = self.vfs_write(vfs, &path.get(), at, &zeros[..n]) {
                                    return io_errno(&e);
                                }
                                at += n as u64;
                            }
                        }
                        Err(e) => return io_errno(&e),
                    }
                }
            }
            if mode & FALLOC_FL_PUNCH_HOLE != 0 || mode & FALLOC_FL_KEEP_SIZE != 0 || end <= cur {
                return 0;
            }
        } else {
            // The backend's memory or disk for the range, where it gives it
            // now (Linux's tmpfs does); elsewhere the size is all there is.
            match vfs.allocate(&path.get(), offset, len) {
                Ok(()) => {}
                Err(e) if e.raw_os_error() == Some(95) => {} // EOPNOTSUPP
                Err(e) => return io_errno(&e),
            }
            if mode & FALLOC_FL_KEEP_SIZE != 0 || end <= cur {
                return 0;
            }
        }
        // Grow the file to cover the range.
        match self.vfs_truncate(vfs, &path.get(), end) {
            Ok(()) => 0,
            Err(e) => io_errno(&e),
        }
    }

    /// `sendfile(out_fd, in_fd, offset_ptr, count)` — copy up to `count` bytes
    /// from `in_fd` to `out_fd`. If `offset_ptr` is non-null it names the start
    /// offset in `in_fd` (and is advanced), and `in_fd`'s own position is left
    /// alone; otherwise `in_fd`'s position is used and advanced.
    #[allow(clippy::too_many_arguments)]
    fn sys_sendfile(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        out_fd: u64,
        in_fd: u64,
        offset_ptr: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        // Resolve the source position.
        let use_ptr = offset_ptr != 0;
        let start = if use_ptr {
            match mem.read_u64(offset_ptr) {
                Ok(v) => v,
                Err(_) => return err(Errno::EFAULT),
            }
        } else {
            match cx.cur.fds.get(in_fd as i32) {
                Some(Fd::File { offset, .. }) => offset.get(),
                _ => return err(Errno::EINVAL),
            }
        };
        let Some(Fd::File {
            path,
            readable,
            offset: in_ofs,
            ..
        }) = cx.cur.fds.get(in_fd as i32).cloned()
        else {
            return err(Errno::EINVAL);
        };
        if !readable {
            return err(Errno::EBADF); // source opened O_WRONLY
        }
        // Cgroup controls report st_size 0 even while providing data.
        // Read one bounded chunk and let the backend report EOF. BusyBox
        // cat uses sendfile for these, including inside a cgroup namespace.
        let avail = if vfs.fs_type_at(&path.get()) == Some("cgroup2") {
            8192
        } else {
            vfs.stat(&path.get())
                .map_or(0, |a| a.size.saturating_sub(start))
        };
        let mut buf = vec![0u8; count.min(avail).min(COPY_CHUNK) as usize];
        let n = match self.vfs_read(vfs, &path.get(), start, &mut buf, in_ofs.noatime()) {
            Ok(n) => n,
            Err(e) => return io_errno(&e),
        };
        buf.truncate(n);
        // Write it out through the normal write path (files, pipes, sockets).
        let written = match cx.cur.fds.get(out_fd as i32).cloned() {
            Some(Fd::File {
                writable: false, ..
            }) => err(Errno::EBADF), // out fd is O_RDONLY
            // A file opened O_APPEND isn't spliced to (`EINVAL` from
            // `do_splice_direct`): `cat a >> b` falls back to `write`.
            Some(Fd::File { offset, .. }) if offset.append() => err(Errno::EINVAL),
            Some(Fd::File { path, offset, .. }) => {
                let at = offset.get();
                match self.vfs_write(vfs, &path.get(), at, &buf) {
                    Ok(w) => {
                        offset.set(at + w as u64);
                        w as i64
                    }
                    Err(e) => io_errno(&e),
                }
            }
            Some(f @ (Fd::Stdout | Fd::Tty | Fd::Stderr)) => {
                let s = Self::host_stream(&f).unwrap_or(0);
                self.write_host_out_some(cx, s, &buf)
            }
            // Destination is a pipe: its buffer lives in `pipes`, taken *after*
            // sh, vfs (and it never coexists with `net` here) — pipes is last.
            Some(f) if f.pipe_out().is_some() => {
                let i = f.pipe_out().unwrap_or_default();
                let nonblock = f.fifo_open().map(FifoOpen::nonblock);
                self.write_pipe(
                    &mut self.pipes.lock().unwrap(),
                    cx,
                    i,
                    nonblock,
                    &Src::Bytes(&buf),
                    false,
                )
            }
            // Destination is a socket: its state lives in `net`, taken *after*
            // sh and vfs (sh → vfs → net order) and released with the arm.
            Some(Fd::Socket { sock, end }) => self.write_socket(
                &mut self.net.lock().unwrap(),
                cx,
                sock,
                end,
                &Src::Bytes(&buf),
                false,
            ),
            _ => err(Errno::EBADF),
        };
        if written < 0 {
            return written;
        }
        if written > 0 {
            self.fsn_copied(vfs, cx, in_fd, out_fd);
        }
        let advanced = written as u64;
        if use_ptr {
            let _ = mem.write_u64(offset_ptr, start + advanced);
        } else if let Some(Fd::File { offset, .. }) = cx.cur.fds.get_mut(in_fd as i32) {
            offset.add(advanced);
        }
        written
    }

    /// `copy_file_range(fd_in, off_in, fd_out, off_out, len, flags)` — copy
    /// between two files, honoring the optional in/out offset pointers.
    ///
    /// As `vfs_copy_file_range` for filesystems that neither clone nor copy
    /// in their own way (tmpfs, and every one here): a copy in the kernel
    /// between two files of one filesystem, `EXDEV` between two filesystems
    /// (callers then read and write, as `cp` does), `EINVAL` for flags or
    /// for ranges of one file that overlap, `EPERM` into an immutable file.
    #[allow(clippy::unused_self)]
    fn sys_copy_file_range(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        a: &[u64; 6],
        mem: &mut GuestMemory,
    ) -> i64 {
        let (fd_in, off_in_p, fd_out, off_out_p, len) = (a[0], a[1], a[2], a[3], a[4]);
        // Go's io.Copy falls back to streaming on EINVAL for non-regular
        // files. EBADF instead tells it to close the stream immediately.
        let (Some(input), Some(output)) =
            (cx.cur.fds.get(fd_in as i32), cx.cur.fds.get(fd_out as i32))
        else {
            return err(Errno::EBADF);
        };
        let offset_at = |ptr: u64| match ptr {
            0 => Ok(None),
            _ => mem.read_u64(ptr).map(Some).map_err(|_| err(Errno::EFAULT)),
        };
        let (off_in, off_out) = match (offset_at(off_in_p), offset_at(off_out_p)) {
            (Ok(i), Ok(o)) => (i, o),
            (Err(e), _) | (_, Err(e)) => return e,
        };
        if a[5] != 0 {
            return err(Errno::EINVAL);
        }
        if matches!(input, Fd::Dir { .. }) || matches!(output, Fd::Dir { .. }) {
            return err(Errno::EISDIR);
        }
        let (
            Fd::File {
                path: in_path,
                offset: in_pos,
                readable: in_r,
                ..
            },
            Fd::File {
                path: out_path,
                offset: out_pos,
                writable: out_w,
                ..
            },
        ) = (input.clone(), output.clone())
        else {
            return err(Errno::EINVAL);
        };
        // A source opened O_WRONLY, a destination opened O_RDONLY or
        // O_APPEND: EBADF (`generic_file_rw_checks`).
        if !in_r || !out_w || out_pos.append() {
            return err(Errno::EBADF);
        }
        if vfs.fs_type_at(&in_path.get()) == Some("cgroup2") {
            return err(Errno::EOPNOTSUPP);
        }
        let (Some(from), Some(to)) = (vfs.stat(&in_path.get()), vfs.stat(&out_path.get())) else {
            return err(Errno::EBADF);
        };
        // Two filesystems: the caller's to copy between.
        if from.dev != to.dev {
            return err(Errno::EXDEV);
        }
        if to.flags & crate::fs::flags::IMMUTABLE != 0 {
            return err(Errno::EPERM);
        }
        let in_off = off_in.unwrap_or_else(|| in_pos.get());
        let out_off = off_out.unwrap_or_else(|| out_pos.get());
        // As Linux (`generic_copy_file_checks`, then `rw_verify_area`): an
        // offset that wraps with the length is EOVERFLOW and one below zero
        // EINVAL, as is a destination that would end past the largest
        // offset. The sums below rely on it.
        if in_off.checked_add(len).is_none() || out_off.checked_add(len).is_none() {
            return err(Errno::EOVERFLOW);
        }
        // coreutils `cp` passes SIZE_MAX: bound by what the source holds.
        let count = len.min(from.size.saturating_sub(in_off));
        // One file's ranges mustn't overlap.
        if from.inode == to.inode && out_off + count > in_off && out_off < in_off + count {
            return err(Errno::EINVAL);
        }
        if (in_off as i64) < 0 || (out_off as i64) < 0 {
            return err(Errno::EINVAL);
        }
        if ((out_off + count) as i64) < 0 {
            return err(Errno::EINVAL);
        }
        let mut buf = vec![0u8; count.min(COPY_CHUNK) as usize];
        let n = match self.vfs_read(vfs, &in_path.get(), in_off, &mut buf, in_pos.noatime()) {
            Ok(n) => n,
            Err(e) => return io_errno(&e),
        };
        buf.truncate(n);
        let w = match self.vfs_write(vfs, &out_path.get(), out_off, &buf) {
            Ok(w) => w,
            Err(e) => return io_errno(&e),
        };
        // Advance the offsets (pointer or fd position).
        if off_in_p != 0 {
            let _ = mem.write_u64(off_in_p, in_off + w as u64);
        } else {
            in_pos.add(w as u64);
        }
        if off_out_p != 0 {
            let _ = mem.write_u64(off_out_p, out_off + w as u64);
        } else {
            out_pos.add(w as u64);
        }
        if w > 0 {
            self.fsn_copied(vfs, cx, fd_in, fd_out);
        }
        w as i64
    }

    /// `linkat(olddirfd, old, newdirfd, new, flags)` (and plain `link`) — the
    /// mount table has no true hard-link primitive, so this copies the source
    /// file's contents to the new path (correct for the overwhelmingly common
    /// use — same-content at a second name; the shared-inode nuance is lost).
    #[allow(clippy::too_many_arguments)]
    fn sys_linkat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        olddirfd: i64,
        oldp: u64,
        newdirfd: i64,
        newp: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const AT_SYMLINK_FOLLOW: u64 = 0x400;
        const AT_EMPTY_PATH: u64 = 0x1000;
        if flags & !(AT_SYMLINK_FOLLOW | AT_EMPTY_PATH) != 0 {
            return err(Errno::EINVAL);
        }
        let Some(orel) = read_path(mem, oldp) else {
            return err(Errno::EFAULT);
        };
        let old = if orel.is_empty() {
            if flags & AT_EMPTY_PATH == 0 {
                return err(Errno::ENOENT);
            }
            Self::empty_path_target(cx, olddirfd).map(Some)
        } else {
            // AT_SYMLINK_FOLLOW links the symlink's target instead of the link
            // (as does a trailing slash, to a directory — EPERM below).
            self.file_at(vfs, cx, olddirfd, &orel, flags & AT_SYMLINK_FOLLOW != 0)
        };
        let old_abs = match old {
            Ok(p) => p,
            Err(e) => return e,
        };
        let Some(nrel) = read_path(mem, newp) else {
            return err(Errno::EFAULT);
        };
        let new_abs = match self.name_to_make(vfs, cx, newdirfd, &nrel, false) {
            Ok(p) => p,
            Err(e) => return e,
        };
        let Some(old_abs) = old_abs else {
            return err(Errno::EXDEV); // a pipe
        };
        // Naming an unnamed (O_TMPFILE) or unlinked file moves it into place.
        if let Some(r) = self.link_orphan(vfs, &old_abs, &new_abs) {
            return r;
        }
        let Some(attrs) = vfs.stat(&old_abs) else {
            return err(Errno::ENOENT);
        };
        if vfs.mount_point_of(&old_abs) != vfs.mount_point_of(&new_abs) {
            return err(Errno::EXDEV);
        }
        if let Err(e) = self.may_link_file(cx, &attrs) {
            return e;
        }
        if attrs.kind == NodeKind::Dir {
            return err(Errno::EPERM); // can't hard-link a directory
        }
        // Make a real hard link (tmpfs, the overlay's upper layer, host-backed
        // mounts): one inode, st_nlink, shared writes. EOPNOTSUPP means the
        // backend can't (a read-only image);
        // crossing mounts is EXDEV, as on Linux. Any other error is real.
        match vfs.link(&old_abs, &new_abs) {
            Ok(()) => {
                self.fsn_linked(vfs, &old_abs, &new_abs);
                return 0;
            }
            Err(e) if e.raw_os_error() == Some(95) => {} // EOPNOTSUPP: recreate below
            Err(e) => return io_errno(&e),
        }
        // No inode to share: recreate the node under the new name — a
        // symlink as a symlink, a FIFO as a FIFO, a file as a copy.
        if attrs.kind == NodeKind::Symlink {
            return match vfs
                .readlink(&old_abs)
                .and_then(|t| vfs.symlink(&t, &new_abs))
            {
                Ok(()) => {
                    self.fsn_linked(vfs, &old_abs, &new_abs);
                    0
                }
                Err(e) => io_errno(&e),
            };
        }
        if attrs.kind == NodeKind::Fifo {
            return match vfs.mknod(&new_abs, attrs.mode) {
                Ok(()) => {
                    self.fsn_linked(vfs, &old_abs, &new_abs);
                    0
                }
                Err(e) => io_errno(&e),
            };
        }
        // (A megabyte at a time: the file is as long as it says, which a
        // sparse one is for nothing, and all of it was read into host
        // memory first.)
        if let Err(e) = vfs.create(&new_abs, attrs.mode & 0o7777) {
            return io_errno(&e);
        }
        const PIECE: u64 = 1 << 20;
        let mut data = vec![0u8; attrs.size.min(PIECE) as usize];
        let mut at = 0;
        while at < attrs.size {
            let want = (attrs.size - at).min(PIECE) as usize;
            let n = match self.vfs_read(vfs, &old_abs, at, &mut data[..want], true) {
                Ok(0) => break,
                Ok(n) => n,
                Err(_) => {
                    let _ = vfs.unlink(&new_abs);
                    return err(Errno::EIO);
                }
            };
            if let Err(e) = vfs.write_at(&new_abs, at, &data[..n]) {
                let _ = vfs.unlink(&new_abs);
                return io_errno(&e);
            }
            at += n as u64;
        }
        self.fsn_linked(vfs, &old_abs, &new_abs);
        0
    }

    /// Fill the segments of a vector in turn with `read(base, len)` until
    /// one comes short: what the calls took in all, or the first one's error.
    /// A later segment that finds nothing (and would wait) ends the call with
    /// what the earlier ones took, not waiting.
    fn scatter(
        cx: &mut ServiceCtx,
        segs: &[(u64, u64)],
        mut read: impl FnMut(&mut ServiceCtx, u64, u64) -> i64,
    ) -> i64 {
        let mut total = 0i64;
        for &(base, len) in segs {
            if len == 0 {
                continue;
            }
            let r = read(cx, base, len);
            if total > 0 && (r < 0 || cx.block) {
                cx.block = false;
                return total;
            }
            if r < 0 {
                return r;
            }
            total += r;
            if (r as u64) < len {
                break; // short: the segments after it aren't touched
            }
        }
        total
    }

    /// `readv(fd, iov, iovcnt)` — scatter a read across `struct iovec` entries.
    /// A short read (or a blocking fd) stops after the first partially-filled
    /// iovec, like the real syscall. The vector is taken as Linux's
    /// `import_iovec` takes it ([`IoVec::import`]), once the descriptor is
    /// known to be open.
    fn sys_readv(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        iov: u64,
        iovcnt: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let Some(f) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        let v = match IoVec::import(mem, iov, iovcnt) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let segs = v.segs();
        // fd-polymorphic, and atomic across iovecs: one lock is held for the
        // whole scatter — a file readv holds only `vfs`, a socket readv only
        // `net`, a pipe readv only `pipes`, every other source `sh`.
        match f {
            Fd::File { .. } => {
                let mut vfs = self.vfs_for(cx);
                let total = Self::scatter(cx, segs, |cx, base, len| {
                    self.read_file_fd(&mut vfs, cx, fd, base, len, mem)
                });
                // One read, however many buffers it filled.
                if total > 0 {
                    self.fsn_access_fd(&mut vfs, cx, fd);
                }
                total
            }
            // One receive for the whole vector: a datagram is scattered
            // over the segments, not one taken for each.
            Fd::Socket { .. } => {
                let mut net = self.net.lock().unwrap();
                let ret = match self.recv_fd_bytes(&mut net, cx, fd, v.total(), 0) {
                    Ok(data) => {
                        let mut off = 0usize;
                        let mut failed = false;
                        for &(base, len) in segs {
                            let n = (len as usize).min(data.len() - off);
                            if mem.write(base, &data[off..off + n]).is_err() {
                                failed = true;
                                break;
                            }
                            off += n;
                        }
                        if failed && off == 0 {
                            err(Errno::EFAULT)
                        } else {
                            off as i64
                        }
                    }
                    Err(e) => e,
                };
                self.apply_sock_timeout(&net, cx, fd, net::SockDirection::Receive, ret)
            }
            Fd::PipeRead(..) => {
                let mut pipes = self.pipes.lock().unwrap();
                Self::scatter(cx, segs, |cx, base, len| {
                    self.read_pipe_fd(&mut pipes, cx, fd, base, len, mem)
                })
            }
            Fd::Inotify(file) => Self::read_inotify(cx, &file, segs, mem),
            Fd::Eventfd(..) | Fd::Timerfd(..) | Fd::Signalfd(..) => {
                let mut pf = self.pollfds.lock().unwrap();
                Self::scatter(cx, segs, |cx, base, len| {
                    self.read_pollfd_fd(&mut pf, cx, fd, base, len, mem)
                })
            }
            Fd::PtyMaster(..) | Fd::PtySlave(..) => Self::scatter(cx, segs, |cx, base, len| {
                self.read_pty_fd(cx, fd, base, len, mem)
            }),
            Fd::Device(d) => Self::scatter(cx, segs, |cx, base, len| d.read(cx, base, len, mem)),
            _ => {
                let mut sh = self.shared.lock().unwrap();
                Self::scatter(cx, segs, |cx, base, len| {
                    self.read_shared_fd(&mut sh, cx, fd, base, len, mem)
                })
            }
        }
    }

    /// `writev(fd, iov, iovcnt)` — gather `struct iovec { base; len }` entries.
    /// fd-polymorphic and atomic across iovecs, exactly like [`Self::sys_readv`].
    /// The vector is one write: to a pipe, a socket or a host stream its
    /// bytes leave guest memory as the destination takes them ([`Src`]),
    /// a datagram socket sends one datagram of all the segments.
    fn sys_writev(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        iov: u64,
        iovcnt: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let Some(f) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        let v = match IoVec::import(mem, iov, iovcnt) {
            Ok(v) => v,
            Err(e) => return Self::wrote_or(cx, e),
        };
        let segs = v.segs();
        let src = v.src(mem);
        // Each segment its own write, until one comes short.
        let gather =
            |cx: &mut ServiceCtx, write: &mut dyn FnMut(&mut ServiceCtx, u64, u64) -> i64| {
                let mut total = 0i64;
                for &(base, len) in segs {
                    if len == 0 {
                        continue;
                    }
                    let r = write(cx, base, len);
                    if total > 0 && (r < 0 || cx.block) {
                        cx.block = false;
                        return total;
                    }
                    if r < 0 {
                        return r;
                    }
                    total += r;
                    if (r as u64) < len {
                        break;
                    }
                }
                total
            };
        match f {
            Fd::File { .. } => {
                let mut vfs = self.vfs_for(cx);
                let total = gather(cx, &mut |cx, base, len| {
                    self.write_file_fd(&mut vfs, cx, fd, base, len, mem)
                });
                // One write, however many buffers it gathered.
                if total > 0 {
                    self.fsn_modify_fd(&mut vfs, cx, fd);
                }
                total
            }
            Fd::Socket { sock, end } => {
                let mut net = self.net.lock().unwrap();
                let ret = self.write_socket(&mut net, cx, sock, end, &src, false);
                self.apply_sock_timeout(&net, cx, fd, net::SockDirection::Send, ret)
            }
            f if f.pipe_out().is_some() => {
                let mut pipes = self.pipes.lock().unwrap();
                self.write_pipe_src(&mut pipes, cx, fd, &src)
            }
            Fd::Eventfd(..) => {
                let mut pf = self.pollfds.lock().unwrap();
                self.write_pollfd_src(&mut pf, cx, fd, &src)
            }
            Fd::PtyMaster(..) | Fd::PtySlave(..) => gather(cx, &mut |cx, base, len| {
                self.write_pty_fd(cx, fd, base, len, mem)
            }),
            Fd::Device(d) => gather(cx, &mut |cx, base, len| d.write(cx, base, len, mem)),
            f => match Self::host_stream(&f) {
                // One resumable write of the whole vector, as to a pipe.
                Some(s) => self.write_host_out(cx, s, &src),
                None => err(Errno::EBADF),
            },
        }
    }

    /// `prlimit64(pid, resource, new_limit, old_limit)`, and `getrlimit` and
    /// `setrlimit` by way of it: report the limit into `old_limit`, then apply
    /// `new_limit`. `pid` 0 is the caller.
    #[allow(clippy::too_many_arguments, clippy::unused_self)]
    fn sys_prlimit64(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        pid: i32,
        resource: u64,
        new_limit: u64,
        old_limit: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if resource >= sys_misc::RLIM_NLIMITS as u64 {
            return err(Errno::EINVAL);
        }
        let new = if new_limit == 0 {
            None
        } else {
            let Some(new) = sys_misc::read_rlimit(mem, new_limit) else {
                return err(Errno::EFAULT);
            };
            if new.0 > new.1 {
                return err(Errno::EINVAL);
            }
            Some(new)
        };
        let root = Self::capable(cx, caps::CAP_SYS_RESOURCE);
        let target = if pid == 0 || pid == cx.cur.tgid || pid == cx.cur.pid {
            cx.cur.rlimits.clone()
        } else {
            let Some(p) = sh
                .procs
                .iter()
                .flatten()
                .find(|p| p.info.pid == pid || p.info.tgid == pid)
            else {
                return err(Errno::ESRCH);
            };
            // Linux's `check_prlimit_permission`: the caller's real ids are
            // all of the target's, or it holds `CAP_SYS_RESOURCE` over it.
            let (me, t) = (&cx.cur.creds, &p.info.creds);
            let id_match = {
                let users = self.users.lock().unwrap();
                let mine = |kind, id| users.kernel_id(cx.cur.ns.user, kind, id);
                let theirs = |kind, id| users.kernel_id(p.info.ns.user, kind, id);
                let (uid, gid) = (
                    mine(userns::IdKind::Uid, me.ruid),
                    mine(userns::IdKind::Gid, me.rgid),
                );
                [t.ruid, t.euid, t.suid]
                    .iter()
                    .all(|&u| theirs(userns::IdKind::Uid, u) == uid)
                    && [t.rgid, t.egid, t.sgid]
                        .iter()
                        .all(|&g| theirs(userns::IdKind::Gid, g) == gid)
            };
            if !id_match && !self.ns_capable(cx, p.info.ns.user, caps::CAP_SYS_RESOURCE) {
                return err(Errno::EPERM);
            }
            p.info.rlimits.clone()
        };
        let (cur, max) = target.get(resource);
        if let Some((new_cur, new_max)) = new {
            // Only privilege raises a hard limit.
            if new_max > max && !root {
                return err(Errno::EPERM);
            }
            // The fd space stays bounded even for root: node/V8 raise this as far
            // as it goes and then loop over every possible descriptor.
            let (new_cur, new_max) = if resource == sys_misc::RLIMIT_NOFILE {
                let new_max = new_max.min(sys_misc::NOFILE_HARD_CAP);
                (new_cur.min(new_max), new_max)
            } else {
                (new_cur, new_max)
            };
            target.set(resource, (new_cur, new_max));
        }
        if old_limit != 0 {
            return sys_misc::write_rlimit(mem, old_limit, cur, max);
        }
        0
    }

    /// `RLIMIT_FSIZE`: how much of a `count`-byte write at `pos` may proceed. A
    /// write starting at or past the limit fails with `EFBIG` and raises `SIGXFSZ`.
    #[allow(clippy::unused_self)]
    fn fsize_allows(&self, cx: &mut ServiceCtx, pos: u64, count: u64) -> Result<u64, i64> {
        let limit = cx.cur.rlimits.soft(sys_misc::RLIMIT_FSIZE);
        if limit == sys_misc::RLIM_INFINITY || count == 0 {
            return Ok(count);
        }
        if pos >= limit {
            cx.cur.pending |= 1u64 << (SIGXFSZ - 1);
            return Err(err(Errno::EFBIG));
        }
        Ok(count.min(limit - pos))
    }

    /// `RLIMIT_AS`: whether `len` more bytes of mappings would go over the limit.
    fn address_space_exceeded(cx: &ServiceCtx, mem: &GuestMemory, len: u64) -> bool {
        let limit = cx.cur.rlimits.soft(sys_misc::RLIMIT_AS);
        limit != sys_misc::RLIM_INFINITY && mem.mapped_bytes().saturating_add(len) > limit
    }

    /// `RLIMIT_MEMLOCK`: whether this task may have `total` bytes locked.
    /// `CAP_IPC_LOCK` (root of the first user namespace) has no limit.
    fn memlock_allows(cx: &ServiceCtx, total: u64) -> bool {
        let limit = cx.cur.rlimits.soft(sys_misc::RLIMIT_MEMLOCK);
        cx.cur.host_capable(caps::CAP_IPC_LOCK)
            || limit == sys_misc::RLIM_INFINITY
            || total <= limit
    }

    /// `mlock`, `mlock2` and `munlock`.
    #[allow(clippy::unused_self)]
    fn sys_mlock(
        &self,
        cx: &mut ServiceCtx,
        sys: Sysno,
        args: &[u64; 6],
        mem: &mut GuestMemory,
    ) -> i64 {
        const MLOCK_ONFAULT: u64 = 1;
        if sys == Sysno::Mlock2 && args[2] & !MLOCK_ONFAULT != 0 {
            return err(Errno::EINVAL);
        }
        let (addr, len) = (args[0], args[1]);
        let Some(end) = addr.checked_add(len) else {
            return err(Errno::EINVAL);
        };
        let lock = sys != Sysno::Munlock;
        // Locking at all takes a nonzero limit or CAP_IPC_LOCK.
        if lock
            && cx.cur.rlimits.soft(sys_misc::RLIMIT_MEMLOCK) == 0
            && !cx.cur.host_capable(caps::CAP_IPC_LOCK)
        {
            return err(Errno::EPERM);
        }
        if mem.first_unmapped(page_down(addr), end).is_some() {
            return err(Errno::ENOMEM);
        }
        if lock {
            let total = mem.locked_bytes() + mem.unlocked_bytes_in(addr, len);
            if !Self::memlock_allows(cx, total) {
                return err(Errno::ENOMEM);
            }
        }
        mem.set_locked(addr, len, lock);
        0
    }

    /// `mlockall(flags)`: lock what's mapped (`MCL_CURRENT`) and what will be
    /// (`MCL_FUTURE`); `MCL_ONFAULT` changes nothing here.
    #[allow(clippy::unused_self)]
    fn sys_mlockall(&self, cx: &mut ServiceCtx, flags: u64, mem: &mut GuestMemory) -> i64 {
        const MCL_CURRENT: u64 = 1;
        const MCL_FUTURE: u64 = 2;
        if flags & !7 != 0 || flags & (MCL_CURRENT | MCL_FUTURE) == 0 {
            return err(Errno::EINVAL);
        }
        if cx.cur.rlimits.soft(sys_misc::RLIMIT_MEMLOCK) == 0
            && !cx.cur.host_capable(caps::CAP_IPC_LOCK)
        {
            return err(Errno::EPERM);
        }
        let current = flags & MCL_CURRENT != 0;
        if current && !Self::memlock_allows(cx, mem.mapped_bytes()) {
            return err(Errno::ENOMEM);
        }
        mem.lock_all(current, flags & MCL_FUTURE != 0);
        0
    }

    /// The signal pid 1 died of, once [`Kernel::run`] has returned, if a
    /// signal (rather than `exit`) ended it.
    #[must_use]
    pub fn pid1_signal(&self) -> Option<i32> {
        let sh = self.shared.lock().unwrap();
        sh.procs.iter().flatten().find_map(|p| match p.info.run {
            RunState::Zombie(ExitCause::Signaled(s)) if p.info.pid == 1 => Some(s),
            _ => None,
        })
    }

    /// Whether a VM-wide time ceiling stopped the guest
    /// (see [`crate::limits::Limits::cpu_time`]).
    #[must_use]
    pub fn time_limit_reached(&self) -> bool {
        self.limit_hit.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// How long the SMP scheduler may wait for a slice to come back before
    /// it looks at the VM-wide time ceilings again, and whether one of them
    /// is on CPU time; `None` with neither set. A quarter second at most,
    /// less when the wall-clock one is due sooner, and still after either
    /// has passed: what is out then is called home each time, until it has
    /// seen its SIGKILL.
    fn limit_wait(&self) -> Option<(std::time::Duration, bool)> {
        use std::time::Duration;
        let (cpu, wall) = *self.time_limits.lock().unwrap();
        if cpu.is_none() && wall.is_none() {
            return None;
        }
        let mut wait = Duration::from_millis(250);
        if let Some(wall) = wall {
            let now = crate::clock::now_monotonic();
            let start = self.started_at.lock().unwrap().unwrap_or(now);
            let spent = self.prior_wall.saturating_add(now.saturating_sub(start));
            // (Nothing left of it: the quarter second, until what is out
            // has come home.)
            if let Some(left) = wall.checked_sub(spent).filter(|l| !l.is_zero()) {
                wait = wait.min(left);
            }
        }
        Some((wait.max(Duration::from_millis(1)), cpu.is_some()))
    }

    /// If a VM-wide time ceiling has passed, kill every guest task. Called from
    /// the scheduler, where no task is mid-slice on this thread. A compute-bound
    /// guest comes back here each quantum, so it can't outrun this.
    fn enforce_time_limits(&self, sh: &mut Shared) {
        use std::sync::atomic::Ordering::Relaxed;
        let (cpu, wall) = *self.time_limits.lock().unwrap();
        if (cpu.is_none() && wall.is_none()) || self.limit_hit.load(Relaxed) {
            return;
        }
        let now = crate::clock::now_monotonic();
        let start = *self.started_at.lock().unwrap().get_or_insert(now);
        let out_of_wall =
            wall.is_some_and(|w| self.prior_wall.saturating_add(now.saturating_sub(start)) >= w);
        let used = self.total_cpu_ns.load(Relaxed);
        let out_of_cpu = cpu.is_some_and(|c| u128::from(used) >= c.as_nanos());
        if !out_of_wall && !out_of_cpu {
            return;
        }
        // A snapshot wanted as the run fails is taken first (the kill waits).
        if self.limit_snapshot_wanted(if out_of_wall { "wall" } else { "cpu" }) {
            return;
        }
        self.limit_hit.store(true, Relaxed);
        self.notify(&notice::Notice::LimitReached(if out_of_wall {
            notice::TimeLimit::Wall
        } else {
            notice::TimeLimit::Cpu
        }));
        const SIGKILL_BIT: u64 = 1 << (9 - 1);
        for p in sh.procs.iter_mut().flatten() {
            if !matches!(p.info.run, RunState::Zombie(_)) {
                p.info.pending |= SIGKILL_BIT;
                p.info.run = RunState::Running;
            }
        }
        sh.unpark_all();
    }

    /// Charge `ns` of CPU time to the VM and to the current thread group, raising
    /// whatever `RLIMIT_CPU` and `RLIMIT_RTTIME` call for.
    /// After a call that may have put a task in a real-time class: from now
    /// on the schedulers look for tasks to preempt others (see
    /// [`Shared::preempts`]), which there's no need to do until then.
    fn note_sched_change(&self, r: i64) {
        if r == 0 {
            self.rt_seen
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Charge a step of `delta` ns (guest run and syscall service), which
    /// ended `blocked` or not, to the task: its nice-weighted share to its
    /// fair-scheduling virtual runtime, and the time to its CPU time — unless
    /// it only looked again at the wait it was blocked in and blocked again
    /// (the schedulers re-run a blocked call to see whether it can go on):
    /// that task is asleep, which Linux charges no CPU time, and an idle
    /// thread's clock shouldn't run on its waker's every move.
    fn charge_step(&self, cx: &mut ServiceCtx, blocked: bool, delta: u128, io_before: u64) {
        // (Not one re-run for a lock another CPU held: that one is busy.)
        let blocked = blocked && !cx.yield_now;
        let asleep = blocked && cx.cur.blocked_step && cx.cur.io_progress == io_before;
        cx.cur.blocked_step = blocked;
        charge_vruntime(&mut cx.cur, delta);
        let cpu = if asleep { 0 } else { delta };
        cx.cur.cpu_ns = cx.cur.cpu_ns.saturating_add(cpu);
        self.charge_cpu_time(cx, cpu);
    }

    fn charge_cpu_time(&self, cx: &mut ServiceCtx, ns: u128) {
        let ns = u64::try_from(ns).unwrap_or(u64::MAX);
        self.total_cpu_ns
            .fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        let (used, sig) = cx.cur.rlimits.charge_cpu(ns);
        let mut raised = sig.is_some_and(|sig| cx.cur.raise(sig));
        let thread_ns = u64::try_from(cx.cur.cpu_ns).unwrap_or(u64::MAX);
        if let Some(due) = cx
            .cur
            .rlimits
            .cpu_timers()
            .charge(used, cx.cur.pid, thread_ns)
        {
            raised |= self.cpu_timers_due(cx, due);
        }
        if let Some(sig) = charge_rt_time(&mut cx.cur, ns, cx.block) {
            raised |= cx.cur.raise(sig);
        }
        // A signal this step's CPU time called for interrupts the call it
        // ended blocked in: the task runs again to take it, rather than
        // sleeping on with it pending.
        if raised && cx.block {
            cx.block = false;
            cx.yield_now = true;
        }
        // A real-time task that blocked or yielded goes to the back of its
        // queue, and so does a `SCHED_RR` one whose time slice is used up,
        // giving the CPU to the next of its priority.
        if rt_priority(&cx.cur).is_some() {
            if cx.block || cx.yield_now {
                cx.cur.rt_requeue = RT_TAIL;
                cx.cur.rt_slice_ns = 0;
            } else if cx.cur.sched_policy == 2 {
                cx.cur.rt_slice_ns = cx.cur.rt_slice_ns.saturating_add(ns);
                if cx.cur.rt_slice_ns >= RR_SLICE_NS {
                    cx.cur.rt_slice_ns = 0;
                    cx.cur.rt_requeue = RT_TAIL;
                    cx.yield_now = true;
                }
            }
        }
        if self.cpu_quotas.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            self.cgroup_charge_cpu(cx, ns);
        }
    }

    /// Act on what the CPU time just charged made due: the itimers' signals
    /// for this process, and the POSIX timers that expired, each taken by
    /// the task holding it — this one now, another woken to (see
    /// [`cputimer`]). Returns whether a signal is now pending here.
    fn cpu_timers_due(&self, cx: &mut ServiceCtx, due: cputimer::Due) -> bool {
        let mut raised = false;
        for sig in due.signals {
            raised |= cx.cur.raise(sig);
        }
        let mut others = due.owners;
        if let Some(i) = others.iter().position(|&o| o == cx.cur.pid) {
            others.swap_remove(i);
            let before = cx.cur.pending;
            ptimer::fire_ptimers(&mut cx.cur, poll::now_ns());
            raised |= cx.cur.pending != before;
        }
        if !others.is_empty() {
            let mut sh = self.shared.lock().unwrap();
            for p in sh.procs.iter_mut().flatten() {
                if others.contains(&p.info.pid) && !matches!(p.info.run, RunState::Zombie(_)) {
                    p.info.parked = false;
                    p.info.kick.kick();
                }
            }
            sh.wakes = sh.wakes.wrapping_add(1);
        }
        raised
    }

    /// `ioctl(fd, request, arg)` — only the fd-flag requests that work on any fd
    /// are honored; genuine terminal requests (`TCGETS`, `TIOCGWINSZ`, …) return
    /// `ENOTTY`, which is the correct answer for the pipe/file/socket fds nixvm
    /// hands out (there is no pty). The important one is `FIONBIO`: it is the
    /// ioctl spelling of `fcntl(F_SETFL, O_NONBLOCK)`, so a client that sets its
    /// socket non-blocking this way must not be silently left blocking (that
    /// strands an event loop, exactly like the `F_SETFL` gap did).
    fn sys_ioctl(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        fd: u64,
        request: u64,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const FIONBIO: u32 = 0x5421;
        const FIOCLEX: u32 = 0x5451;
        const FIONCLEX: u32 = 0x5450;
        const FIOASYNC: u32 = 0x5452;
        const FIGETBSZ: u32 = 2;
        const FIOQSIZE: u32 = 0x5460;
        const FS_IOC_GETVERSION: u32 = 0x8008_7601;
        const FIONREAD: u32 = 0x541B; // == SIOCINQ
        const SIOCOUTQ: u32 = 0x5411;
        let Some(f) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        // ioctl requests are 32-bit; some (`_IOR`-encoded) reach us sign-extended.
        let req = (request & 0xffff_ffff) as u32;
        if let Fd::Inotify(file) = &f
            && let Some(r) = Self::inotify_ioctl(file, req, arg, mem)
        {
            return r;
        }
        // Pty ends answer their own termios/winsize/TIOCGPTN/TIOCSPTLCK/FIONREAD/
        // FIONBIO against the in-VM pty, never the host tty.
        if let Fd::PtyMaster(n) | Fd::PtySlave(n) = f {
            const TCSETS: u32 = 0x5402;
            const TCSETSW: u32 = 0x5403;
            const TCSETSF: u32 = 0x5404;
            const TCXONC: u32 = 0x540A;
            const TCFLSH: u32 = 0x540B;
            const TIOCSCTTY: u32 = 0x540E;
            const TIOCGPGRP: u32 = 0x540F;
            const TIOCSPGRP: u32 = 0x5410;
            const TIOCNOTTY: u32 = 0x5422;
            const TIOCGSID: u32 = 0x5429;
            let master = matches!(f, Fd::PtyMaster(_));
            // The controlling terminal and its foreground group (`ctty`).
            let owner = |r: i64, mem: &mut GuestMemory| {
                if r < 0 {
                    r
                } else if mem.write(arg, &(r as i32).to_le_bytes()).is_ok() {
                    0
                } else {
                    err(Errno::EFAULT)
                }
            };
            match req {
                TIOCSCTTY => return self.tiocsctty(cx, n, arg),
                TIOCNOTTY => return self.tiocnotty(sh, cx, n),
                TIOCGPGRP => return owner(self.tty_get_owner(cx, n, master, false), mem),
                TIOCGSID => return owner(self.tty_get_owner(cx, n, master, true), mem),
                TIOCSPGRP => {
                    return match mem.read_u32(arg) {
                        Ok(v) => self.tiocspgrp(sh, cx, n, v as i32),
                        Err(_) => err(Errno::EFAULT),
                    };
                }
                _ => {}
            }
            // Changing a terminal's settings is job-controlled (`SIGTTOU`).
            let plain = termios2_request(req).map_or(req, |(p, _)| p);
            if matches!(plain, TCSETS | TCSETSW | TCSETSF | TCFLSH | TCXONC)
                && let Some(r) = self.tty_check_change(sh, cx, n, ctty::SIGTTOU)
            {
                return r;
            }
            if let Some((plain, get)) = termios2_request(req) {
                let r = self.pty_ioctl(n, master, plain, arg, mem);
                return if r == 0 && get {
                    put_termios2_speeds(arg, mem)
                } else {
                    r
                };
            }
            return self.pty_ioctl(n, master, req, arg, mem);
        }
        // The KMS display's (`'d'`), the input devices' (`'E'`), a dma-buf's
        // (`'b'`); the generic ones (`FIONBIO`, …) below.
        if let Fd::Device(d) = &f
            && d.owns_ioctl(req)
        {
            return d.ioctl(cx, req, arg, mem);
        }
        // The GPU's render node answers its DRM ioctls.
        #[cfg(feature = "gpu")]
        if let Fd::Drm(file) = &f
            && (req >> 8) & 0xff == u32::from(b'd')
        {
            return self.drm_ioctl(cx, file, req, arg, mem);
        }
        // The NVIDIA proxy's.
        #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
        if let Fd::Nvidia(file) = &f {
            return self.nvidia_ioctl(cx, file, req, arg, mem);
        }
        // A dma-buf's own ioctls (`DMA_BUF_IOCTL_SYNC`, …).
        #[cfg(feature = "gpu")]
        if let Fd::DmaBuf(_) = &f
            && (req >> 8) & 0xff == u32::from(b'b')
        {
            return drm::dmabuf_ioctl(req, arg, mem);
        }
        // A fence's (`SYNC_IOC_MERGE`, `SYNC_IOC_FILE_INFO`).
        #[cfg(feature = "gpu")]
        if let Fd::SyncFile(sf) = &f
            && (req >> 8) & 0xff == u32::from(b'>')
        {
            return drm::sync_file_ioctl(cx, sf, req, arg, mem);
        }
        // `/dev/tty` on the console: the host terminal's own answers on the CLI
        // path, else the emulated console terminal.
        if matches!(f, Fd::Tty) && !self.host_tty {
            let (plain, get) = termios2_request(req).unwrap_or((req, false));
            if let Some(r) = self.console_tty_ioctl(cx, plain, arg, mem) {
                return if r == 0 && get {
                    put_termios2_speeds(arg, mem)
                } else {
                    r
                };
            }
        }
        // Terminal-attribute ioctls on the guest's stdio: forward to the real
        // host tty when the guest's stdio is the host's own (the CLI path), so
        // the guest gets a working virtual terminal (size, raw mode, echo). The
        // host ioctl itself returns ENOTTY when the fd isn't actually a tty
        // (output piped), so isatty() stays honest.
        let (plain, get2) = termios2_request(req).unwrap_or((req, false));
        if self.host_tty && is_tty_ioctl(plain) {
            let host_fd = match f {
                Fd::Stdin | Fd::Tty => Some(0),
                Fd::Stdout => Some(1),
                Fd::Stderr => Some(2),
                _ => None,
            };
            if let Some(hfd) = host_fd {
                let r = host_tty_ioctl(hfd, plain, arg, mem);
                return if r == 0 && get2 {
                    put_termios2_speeds(arg, mem)
                } else {
                    r
                };
            }
        }
        // A filesystem's own requests on its files: apkg's queries on any
        // fd of `/pkg/main` (`_IOWR('a', nr, char[size])`). Anything it
        // doesn't know (`ENOTTY`) is answered below as for any file.
        if crate::fs::is_apkg_ioctl(req)
            && let Fd::File { path, .. } | Fd::Dir { path, .. } = &f
        {
            // Not held while the filesystem answers (it may download).
            let handler = self.vfs_for(cx).ioctl_handler(&path.get());
            if let Some(h) = handler
                && let Some(r) = fs_ioctl(&*h, req, arg, mem)
            {
                return r;
            }
        }
        // Interface queries (`SIOCGIF*`) operate on any socket fd.
        if net::is_iface_ioctl(req) {
            return if matches!(f, Fd::Socket { .. }) {
                let mut net = self.net.lock().unwrap();
                let ns = net.netns_of(&f).unwrap_or(cx.cur.ns.net);
                let privileged = self.capable_over(cx, ns, caps::CAP_NET_ADMIN);
                net::iface_ioctl(req, arg, mem, &mut net, ns, privileged)
            } else {
                err(Errno::ENOTTY)
            };
        }
        match req {
            // `arg` points at an `int`: nonzero sets `O_NONBLOCK`, zero clears it.
            FIONBIO => {
                let on = mem.read_u32(arg).is_ok_and(|v| v != 0);
                self.fd_set_nonblock(&f, on);
                0
            }
            // Set/clear close-on-exec, as fcntl(F_SETFD) does.
            FIOCLEX | FIONCLEX => {
                cx.cur.fds.set_cloexec(fd as i32, req == FIOCLEX);
                0
            }
            // `FIOASYNC` (signal-driven I/O): accepted, but no `SIGIO` is ever
            // sent — callers (nginx's master/worker channel) also poll the fd.
            FIOASYNC => 0,
            // Reflinks and dedupe (FICLONE, FICLONERANGE, FIDEDUPERANGE): no
            // filesystem here shares extents — EOPNOTSUPP after Linux's own
            // checks, which `cp --reflink=auto` falls back from to a copy.
            _ if Self::is_remap_ioctl(req) => {
                Self::ioctl_remap(&mut self.vfs_for(cx), cx, &f, req, arg, mem)
            }
            // The inode flags `lsattr` and `chattr` read and set.
            _ if Self::is_fileattr_ioctl(req) => {
                let path = match &f {
                    Fd::File { path, .. } | Fd::Dir { path, .. } => path.clone(),
                    _ => return err(Errno::ENOTTY),
                };
                self.ioctl_fileattr(&mut self.vfs_for(cx), cx, &path.get(), req, arg, mem)
            }
            // File-only queries: FIGETBSZ (block size), FIOQSIZE (size) and
            // the inode's generation, which is always 0.
            FIGETBSZ | FIOQSIZE | FS_IOC_GETVERSION => {
                let path = match &f {
                    Fd::File { path, .. } | Fd::Dir { path, .. } => path.clone(),
                    _ => return err(Errno::ENOTTY),
                };
                let out: Vec<u8> = match req {
                    FIGETBSZ => 4096u32.to_le_bytes().to_vec(),
                    FIOQSIZE => {
                        let size = self.vfs_for(cx).stat(&path.get()).map_or(0, |a| a.size);
                        size.to_le_bytes().to_vec()
                    }
                    _ => 0u32.to_le_bytes().to_vec(), // GETVERSION
                };
                if mem.write(arg, &out).is_ok() {
                    0
                } else {
                    err(Errno::EFAULT)
                }
            }
            // Bytes available to read, written as an `int` at `arg`.
            FIONREAD => {
                let bytes = match &f {
                    Fd::PipeRead(i, ..) => self
                        .pipes
                        .lock()
                        .unwrap()
                        .get(*i)
                        .map_or(0, |p| p.buf.len() as u64),
                    Fd::Eventfd(_) | Fd::Timerfd(_) | Fd::Signalfd(_) => {
                        self.pollfds.lock().unwrap().readable_bytes(&f)
                    }
                    Fd::Socket { sock, end } => {
                        let mut net = self.net.lock().unwrap();
                        self.socket_readable_bytes(&mut net, *sock, *end)
                    }
                    // Host stdin's count is not tracked, nor any other kind's.
                    _ => 0,
                };
                let v = u32::try_from(bytes).unwrap_or(u32::MAX);
                if mem.write(arg, &v.to_le_bytes()).is_ok() {
                    0
                } else {
                    err(Errno::EFAULT)
                }
            }
            // Bytes queued to send: nixvm flushes sockets straight to the host /
            // peer, so nothing is ever queued.
            SIOCOUTQ if matches!(f, Fd::Socket { .. }) => {
                if mem.write(arg, &0u32.to_le_bytes()).is_ok() {
                    0
                } else {
                    err(Errno::EFAULT)
                }
            }
            // Terminal requests on a non-terminal are a legitimate ENOTTY
            // (that is how `isatty` answers); anything else is a request no
            // handler knows — record it so the gap is visible, then answer
            // ENOTTY as Linux does for an fd type without that ioctl.
            _ => {
                // Type 'T' (0x54) is the terminal ioctl space.
                if (req >> 8) & 0xff != 0x54 {
                    self.note_unsupported("ioctl", u64::from(req));
                }
                err(Errno::ENOTTY)
            }
        }
    }

    /// Terminal ioctls on the emulated console terminal (`/dev/tty` when the
    /// console isn't the host's terminal): termios and window size are kept
    /// (so `tcgetattr`/`tcsetattr` round-trip — a password prompt turning
    /// echo off works), the foreground group is the caller's, and the
    /// queue/flow requests succeed. `None` for anything else (the generic fd
    /// requests apply).
    fn console_tty_ioctl(
        &self,
        cx: &ServiceCtx,
        req: u32,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> Option<i64> {
        const TCGETS: u32 = 0x5401;
        const TCSETS: u32 = 0x5402;
        const TCSETSW: u32 = 0x5403;
        const TCSETSF: u32 = 0x5404;
        const TIOCGWINSZ: u32 = 0x5413;
        const TIOCSWINSZ: u32 = 0x5414;
        const TIOCGPGRP: u32 = 0x540F;
        const TIOCSPGRP: u32 = 0x5410;
        const TIOCSCTTY: u32 = 0x540E;
        const TCSBRK: u32 = 0x5409;
        const TCXONC: u32 = 0x540A;
        const TCFLSH: u32 = 0x540B;
        let mut ptys = self.ptys.lock().unwrap();
        let (termios, winsize) = ptys.console();
        let put = |mem: &mut GuestMemory, b: &[u8]| {
            if mem.write(arg, b).is_ok() {
                0
            } else {
                err(Errno::EFAULT)
            }
        };
        Some(match req {
            TCGETS => put(mem, &termios[..]),
            TIOCGWINSZ => put(mem, &winsize[..]),
            TCSETS | TCSETSW | TCSETSF => match mem.read_vec(arg, pty::TERMIOS_LEN) {
                Ok(v) => {
                    termios.copy_from_slice(&v);
                    0
                }
                Err(_) => err(Errno::EFAULT),
            },
            TIOCSWINSZ => match mem.read_vec(arg, pty::WINSIZE_LEN) {
                Ok(v) => {
                    winsize.copy_from_slice(&v);
                    0
                }
                Err(_) => err(Errno::EFAULT),
            },
            TIOCGPGRP => put(mem, &pgid_of(&cx.cur).to_le_bytes()),
            TIOCSPGRP | TIOCSCTTY | TCSBRK | TCXONC | TCFLSH => 0,
            _ => return None,
        })
    }

    /// ioctls on a pty end: `TCGETS`/`TCSETS`(`W`/`F`) and `TIOCGWINSZ`/
    /// `TIOCSWINSZ` against the pty's own termios/winsize, plus the master-only
    /// `TIOCGPTN` (slave number) and `TIOCSPTLCK` (unlock), and `FIONREAD`/
    /// `FIONBIO`. A successful `TCGETS` is also what makes `isatty()` true.
    fn pty_ioctl(
        &self,
        n: usize,
        is_master: bool,
        req: u32,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const TCGETS: u32 = 0x5401;
        const TCSETS: u32 = 0x5402;
        const TCSETSW: u32 = 0x5403;
        const TCSETSF: u32 = 0x5404;
        const TIOCGWINSZ: u32 = 0x5413;
        const TIOCSWINSZ: u32 = 0x5414;
        const TIOCGPTN: u32 = 0x8004_5430;
        const TIOCSPTLCK: u32 = 0x4004_5431;
        const FIONREAD: u32 = 0x541B;
        const FIONBIO: u32 = 0x5421;
        const TCSBRK: u32 = 0x5409; // tcdrain (arg!=0) / tcsendbreak
        const TCXONC: u32 = 0x540A; // tcflow
        const TCFLSH: u32 = 0x540B; // tcflush
        const TCSBRKP: u32 = 0x5425; // tcsendbreak (POSIX)
        const TIOCOUTQ: u32 = 0x5411; // bytes still queued for output
        let mut ptys = self.ptys.lock().unwrap();
        match req {
            TCGETS => match ptys.get_termios(n) {
                Some(t) if mem.write(arg, &t).is_ok() => 0,
                Some(_) => err(Errno::EFAULT),
                None => err(Errno::EBADF),
            },
            TCSETS | TCSETSW | TCSETSF => match mem.read_vec(arg, pty::TERMIOS_LEN) {
                Ok(v) => {
                    let mut t = [0u8; pty::TERMIOS_LEN];
                    t.copy_from_slice(&v);
                    ptys.set_termios(n, t);
                    0
                }
                Err(_) => err(Errno::EFAULT),
            },
            TIOCGWINSZ => match ptys.get_winsize(n) {
                Some(w) if mem.write(arg, &w).is_ok() => 0,
                Some(_) => err(Errno::EFAULT),
                None => err(Errno::EBADF),
            },
            TIOCSWINSZ => match mem.read_vec(arg, pty::WINSIZE_LEN) {
                Ok(v) => {
                    let mut w = [0u8; pty::WINSIZE_LEN];
                    w.copy_from_slice(&v);
                    ptys.set_winsize(n, w);
                    0
                }
                Err(_) => err(Errno::EFAULT),
            },
            TIOCGPTN if is_master => {
                if mem.write(arg, &(n as u32).to_le_bytes()).is_ok() {
                    0
                } else {
                    err(Errno::EFAULT)
                }
            }
            TIOCSPTLCK if is_master => {
                ptys.set_lock(n, mem.read_u32(arg).is_ok_and(|v| v != 0));
                0
            }
            FIONREAD => {
                let bytes = if is_master {
                    ptys.master_avail(n)
                } else {
                    ptys.slave_avail(n)
                };
                let v = u32::try_from(bytes).unwrap_or(u32::MAX);
                if mem.write(arg, &v.to_le_bytes()).is_ok() {
                    0
                } else {
                    err(Errno::EFAULT)
                }
            }
            FIONBIO => {
                ptys.set_nonblock(n, is_master, mem.read_u32(arg).is_ok_and(|v| v != 0));
                0
            }
            // `tcflush`: `arg` is the queue selector, passed by value (not a
            // pointer). TCIFLUSH=0 (input), TCOFLUSH=1 (output), TCIOFLUSH=2.
            TCFLSH => {
                const TCIFLUSH: u64 = 0;
                const TCOFLUSH: u64 = 1;
                const TCIOFLUSH: u64 = 2;
                let (input, output) = match arg {
                    TCIFLUSH => (true, false),
                    TCOFLUSH => (false, true),
                    TCIOFLUSH => (true, true),
                    _ => return err(Errno::EINVAL),
                };
                ptys.flush(n, input, output);
                0
            }
            // `tcdrain`/`tcsendbreak` (output reaches the master queue instantly,
            // nothing to wait for) and `tcflow` (no software flow control is
            // modelled): accept every selector as a success no-op.
            TCSBRK | TCSBRKP | TCXONC => 0,
            // `TIOCOUTQ`: bytes still queued to transmit. Output is flushed to the
            // master immediately, so nothing is ever pending.
            TIOCOUTQ => {
                if mem.write(arg, &0u32.to_le_bytes()).is_ok() {
                    0
                } else {
                    err(Errno::EFAULT)
                }
            }
            _ => {
                self.note_unsupported("ioctl(pty)", u64::from(req));
                err(Errno::ENOTTY)
            }
        }
    }

    /// Apply an `fcntl(F_SETFL)` `O_NONBLOCK` change to whichever subsystem owns
    /// the fd (socket / eventfd / timerfd). Other fd kinds have no blocking mode
    /// to set. Acquires only the one relevant lock (order-safe: `sh` is held by
    /// the caller and both `net` and `pollfds` sort after it).
    fn fd_set_nonblock(&self, f: &Fd, nb: bool) {
        match f {
            Fd::Socket { sock, end } => self.net.lock().unwrap().set_nonblock(*sock, *end, nb),
            Fd::Eventfd(_) | Fd::Timerfd(_) | Fd::Signalfd(_) => {
                self.pollfds.lock().unwrap().set_nonblock(f, nb);
            }
            Fd::PtyMaster(n) => self.ptys.lock().unwrap().set_nonblock(*n, true, nb),
            Fd::PtySlave(n) => self.ptys.lock().unwrap().set_nonblock(*n, false, nb),
            Fd::PipeRead(_, Some(o)) | Fd::PipeWrite(_, Some(o)) => o.set_nonblock(nb),
            Fd::PipeRead(i, None) => self.pipes.lock().unwrap()[*i].read_nonblock = nb,
            Fd::PipeWrite(i, None) => self.pipes.lock().unwrap()[*i].write_nonblock = nb,
            Fd::Stdout | Fd::Stderr | Fd::Tty => {
                self.host_out
                    .set_nonblock(Self::host_stream(f).unwrap_or(0), nb);
            }
            Fd::Device(d) => d.set_nonblock(nb),
            Fd::Inotify(file) => file.set_nonblock(nb),
            _ => {}
        }
    }

    /// The `O_NONBLOCK` state an `fcntl(F_GETFL)` should report.
    fn fd_is_nonblock(&self, f: &Fd) -> bool {
        match f {
            Fd::Socket { sock, end } => self.net.lock().unwrap().is_nonblock(*sock, *end),
            Fd::Eventfd(_) | Fd::Timerfd(_) | Fd::Signalfd(_) => {
                self.pollfds.lock().unwrap().is_nonblock(f)
            }
            Fd::PtyMaster(n) => self.ptys.lock().unwrap().is_nonblock(*n, true),
            Fd::PtySlave(n) => self.ptys.lock().unwrap().is_nonblock(*n, false),
            Fd::PipeRead(_, Some(o)) | Fd::PipeWrite(_, Some(o)) => o.nonblock(),
            Fd::PipeRead(i, None) => self.pipes.lock().unwrap()[*i].read_nonblock,
            Fd::PipeWrite(i, None) => self.pipes.lock().unwrap()[*i].write_nonblock,
            Fd::Stdout | Fd::Stderr | Fd::Tty => {
                self.host_out.nonblock(Self::host_stream(f).unwrap_or(0))
            }
            Fd::Device(d) => d.nonblock(),
            Fd::Inotify(file) => file.nonblock(),
            _ => false,
        }
    }

    /// `openat(dirfd, path, flags, mode)` against the mount table.
    #[allow(clippy::too_many_arguments)]
    fn sys_openat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        flags: u64,
        mode: u64,
        mem: &GuestMemory,
    ) -> i64 {
        // (O_DIRECTORY/O_NOFOLLOW are arch-specific: arm64 (asm-generic) uses
        // 0o40000/0o100000, and its 0o200000/0o400000 are O_DIRECT/O_LARGEFILE
        // — the x86-64 values. musl ORs O_LARGEFILE into every open, so using
        // the x86 values for an arm64 guest made every open through a symlink
        // fail with ELOOP (e.g. the dynamic linker loading libz.so.1). See
        // `open_path`.)

        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        // An empty name is no file, as for every path lookup without
        // AT_EMPTY_PATH (which open(2) hasn't).
        if rel.is_empty() {
            return err(Errno::ENOENT);
        }
        match OpenHow::of_open(self.arch, flags, mode) {
            Ok(how) => self.open_path(vfs, cx, dirfd, &rel, &how),
            Err(e) => e,
        }
    }

    /// The body of `openat` and `openat2` once the path is in hand: find what
    /// `rel` comes to from `dirfd` (see [`namei`]) and open it.
    fn open_path(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        rel: &str,
        how: &OpenHow,
    ) -> i64 {
        // The re-run of a FIFO open that waited for the other end: the path
        // was resolved the first time, and the FIFO may be elsewhere by now.
        if cx.cur.fifo_wait.is_some() {
            return self.open_fifo(cx, (0, 0), how.flags);
        }
        let at = match self.open_lookup(vfs, cx, dirfd, rel, how) {
            Ok(at) => at,
            Err(e) => return e,
        };
        // A process's memory is no file of a filesystem.
        if !how.has(namei::O_PATH)
            && at.node.as_ref().is_some_and(|a| a.kind == NodeKind::File)
            && let Some(who) = vfs.proc_path(&at.path).and_then(|p| p.strip_suffix("/mem"))
            && who.starts_with(|c: char| c.is_ascii_digit())
        {
            return Self::detour(cx, namei::Detour::Mem(who.to_string()));
        }
        if cx.on_demand
            && !cx.cgroup_fresh
            && self
                .cgroup_mounted
                .load(std::sync::atomic::Ordering::Relaxed)
            && vfs.cgroup_at(&at.path).is_some()
        {
            return Self::detour(cx, namei::Detour::Cgroup);
        }
        self.open_found(vfs, cx, at, how)
    }

    /// Open what [`Self::open_lookup`] found.
    fn open_found(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        at: Opening,
        how: &OpenHow,
    ) -> i64 {
        use namei::{O_ACCMODE, O_PATH, O_TMPFILE, O_TRUNC};
        if let Err(e) = how
            .check_found(&at)
            .and_then(|()| self.may_open(vfs, cx, &at, how))
        {
            return e;
        }
        let Opening {
            path: abs,
            node: found,
            fd: magic,
            directory,
            gone,
        } = at;
        let OpenHow { flags, mode, .. } = *how;
        if let Some(n) = magic {
            return self.reopen_fd(cx, n, flags);
        }
        // A directory that was removed is empty, but is one.
        if let Some(path) = gone {
            if flags & O_TMPFILE != 0 || !found.is_some_and(|a| a.kind == NodeKind::Dir) {
                return err(Errno::ENOENT);
            }
            let open = (flags & O_PATH == 0).then(|| Arc::new(()));
            let fd = cx.cur.fds.alloc(Fd::Dir { path, pos: 0, open });
            cx.cur.fds.set_cloexec(fd, flags & 0o2000000 != 0);
            return i64::from(fd);
        }
        // An unnamed file in the directory found (see `orphan.rs`).
        if flags & O_TMPFILE != 0 {
            return self.open_tmpfile(vfs, cx, &abs, flags, mode);
        }
        if self.trace {
            self.trace_line(format!("[open] pid={} {abs:?}", cx.cur.pid));
        }
        if let Some((name, id)) = vfs.namespace_at(&abs)
            && let Some(kind) = ns::NsKind::from_file_name(name)
        {
            if directory {
                return err(Errno::ENOTDIR);
            }
            let fd = cx.cur.fds.alloc(Fd::Namespace { kind, id });
            cx.cur.fds.set_cloexec(fd, flags & 0o2000000 != 0);
            return i64::from(fd);
        }
        // O_PATH is a reference to the node. It must neither open a
        // device nor wait for a peer on a FIFO (containerd pins the node
        // before opening the data channel through /proc/self/fd).
        if flags & O_PATH != 0 {
            let kind = found.map(|a| a.kind);
            let node = if kind == Some(NodeKind::Dir) {
                Fd::Dir {
                    path: vfs.open_path(&abs),
                    pos: 0,
                    open: None,
                }
            } else {
                // A symlink that wasn't followed opens as itself: a handle
                // that `readlinkat(fd, "")` reads and `fstat` sees as the link.
                Fd::File {
                    path: vfs.open_path(&abs),
                    offset: FileOffset::new(0),
                    readable: false,
                    writable: false,
                }
            };
            let fd = cx.cur.fds.alloc(node);
            cx.cur.fds.set_cloexec(fd, flags & 0o2000000 != 0);
            return i64::from(fd);
        }
        // Device policy follows the node through symlinks and bind mounts.
        // O_PATH above acquires no access to the device.
        if let Some(node) = &found
            && matches!(node.kind, NodeKind::CharDevice | NodeKind::BlockDevice)
        {
            let kind = if node.kind == NodeKind::CharDevice {
                2
            } else {
                1
            };
            let access = match flags & O_ACCMODE {
                0 => 2,
                1 => 4,
                _ => 6,
            };
            if !self
                .cgroups
                .lock()
                .unwrap()
                .device_allowed(cx.cur.pid, kind, node.rdev, access)
            {
                return err(Errno::EPERM);
            }
        }
        // A `/proc` open (of a file to read or a directory to list) must see this
        // task's live identity — its program name, cmdline, and open fds — not the
        // boot-time placeholder. Refresh procfs's `self/` view before the fd is
        // created so the following read/readdir renders the running process.

        // `/dev/tty` is the caller's controlling terminal (`ctty`): its
        // session's pty, or the console (the CLI's host terminal, the
        // interactive embedder's) for the boot session, else none — ENXIO,
        // as for a Linux process without a controlling terminal.
        if abs == "/dev/tty" {
            const O_CLOEXEC: u64 = 0o2000000;
            let mut ptys = self.ptys.lock().unwrap();
            let fd = match self.ctty_in(&ptys, &cx.cur) {
                ctty::Ctty::Pty(p) => {
                    ptys.open_slave(p);
                    drop(ptys);
                    cx.cur.fds.alloc(Fd::PtySlave(p))
                }
                ctty::Ctty::Console => {
                    drop(ptys);
                    cx.cur.fds.alloc(Fd::Tty)
                }
                ctty::Ctty::None => return err(Errno::ENXIO),
            };
            cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
            return i64::from(fd);
        }

        // Pseudo-terminals: `/dev/ptmx` allocates a fresh pty and returns its
        // master; `/dev/pts/N` opens the matching slave once unlocked.
        const O_NONBLOCK: u64 = 0o4000;
        const O_CLOEXEC_PTY: u64 = 0o2_000_000;
        #[cfg(feature = "gpu")]
        if abs == crate::gpu::nodes::RENDER_NODE
            && let Some(fd) = self.open_render_node(cx, flags)
        {
            return fd;
        }
        if let Some(fd) = self.open_console_device(cx, &abs, flags) {
            return fd;
        }
        if let Some(fd) = self.open_sound_device(cx, &abs, flags) {
            return fd;
        }
        #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
        if let Some(fd) = self.open_nvidia(cx, &abs, flags) {
            return fd;
        }
        if abs == "/dev/ptmx" {
            let mut ptys = self.ptys.lock().unwrap();
            let n = ptys.alloc();
            ptys.set_nonblock(n, true, flags & O_NONBLOCK != 0);
            drop(ptys);
            let fd = cx.cur.fds.alloc(Fd::PtyMaster(n));
            cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC_PTY != 0);
            return i64::from(fd);
        }
        if let Some(rest) = abs.strip_prefix("/dev/pts/")
            && let Ok(n) = rest.parse::<usize>()
        {
            let mut ptys = self.ptys.lock().unwrap();
            if !ptys.slave_openable(n) {
                return err(Errno::ENXIO);
            }
            ptys.open_slave(n);
            self.tty_open_acquire(&mut ptys, &cx.cur, n, flags);
            if flags & O_NONBLOCK != 0 {
                ptys.set_nonblock(n, false, true);
            }
            drop(ptys);
            let fd = cx.cur.fds.alloc(Fd::PtySlave(n));
            cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC_PTY != 0);
            return i64::from(fd);
        }

        // Opening for writing (or truncating) a file the backend keeps
        // read-only — a protected path in a host directory — fails here, as
        // Linux fails it at open rather than at each write. Only a regular
        // file (or a new one) has contents to protect: a directory is left to
        // the EISDIR below, and a FIFO or device opens for writing on a
        // read-only filesystem too.
        if (flags & O_ACCMODE != 0 || flags & O_TRUNC != 0)
            && found.as_ref().is_none_or(|a| a.kind == NodeKind::File)
            && let Err(e) = vfs.check_write(&abs)
        {
            return io_errno(&e);
        }
        // What an immutable or append-only file refuses, and `O_NOATIME`
        // from anyone but its owner.
        if let Some(node) = &found
            && (node.flags != 0 || flags & fileattr::O_NOATIME != 0)
            && let Err(e) = self.may_open_flagged(cx, node, flags)
        {
            return e;
        }
        let writes = flags & (O_ACCMODE | O_TRUNC) != 0;
        if writes
            && let Some(node) = &found
            && let Err(e) = self.deny_write(vfs, cx, &abs, node)
        {
            return e;
        }
        let mut truncated = false;
        match found {
            None => {
                if let Err(e) = vfs.create(&abs, (mode & 0o7777) as u32 & !cx.cur.umask) {
                    return io_errno(&e);
                }
                self.own_new_node(vfs, cx, &abs);
                self.fsn_created(vfs, &abs);
            }
            // (O_TRUNC means nothing to a FIFO.)
            Some(a) if flags & O_TRUNC != 0 && a.kind == NodeKind::File => {
                truncated = self.vfs_truncate(vfs, &abs, 0).is_ok();
            }
            Some(_) => {}
        }

        let Some(attrs) = vfs.stat(&abs) else {
            return err(Errno::ENOENT);
        };
        if attrs.kind == NodeKind::Fifo {
            let fd = self.open_fifo(cx, (attrs.dev, attrs.inode), flags);
            if fd >= 0 && !cx.block {
                self.fsn_open(vfs, &abs);
            }
            return fd;
        }
        // A socket's name is for `connect`, not `open` (an `O_PATH` handle aside).
        if attrs.kind == NodeKind::Socket {
            return err(Errno::ENXIO);
        }
        // Who watches it hears of the open, then of the truncation.
        self.fsn_open(vfs, &abs);
        if truncated {
            self.fsn_truncate(vfs, &abs);
        }
        let fd = if attrs.kind == NodeKind::Dir {
            cx.cur.fds.alloc(Fd::Dir {
                path: vfs.open_path(&abs),
                pos: 0,
                open: Some(Arc::new(())),
            })
        } else {
            let offset = FileOffset::new(0);
            offset.set_noatime(flags & fileattr::O_NOATIME != 0);
            let path = vfs.open_path(&abs);
            if flags & O_ACCMODE != 0 {
                self.count_writer(&path, &attrs);
            }
            cx.cur.fds.alloc(Fd::File {
                path,
                offset,
                readable: flags & O_ACCMODE != 1, // not O_WRONLY
                writable: flags & O_ACCMODE != 0, // O_WRONLY or O_RDWR
            })
        };
        const O_CLOEXEC: u64 = 0o2000000;
        const O_APPEND: u64 = 0o2000;
        cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
        cx.cur.fds.set_append(fd, flags & O_APPEND != 0);
        i64::from(fd)
    }

    /// Open descriptor `n`, which has no path, again through its
    /// `/proc/self/fd/N` link, as Linux does: a pipe gives the end the access
    /// mode asks for, a FIFO opens as FIFOs do; a terminal or the console is
    /// shared. A socket can't be opened this way (`ENXIO`).
    fn reopen_fd(&self, cx: &mut ServiceCtx, n: i32, flags: u64) -> i64 {
        const O_ACCMODE: u64 = 0o3;
        const O_NONBLOCK: u64 = 0o4000;
        const O_CLOEXEC: u64 = 0o2000000;
        let Some(fd) = cx.cur.fds.get(n).cloned() else {
            return err(Errno::ENOENT);
        };
        let new = match &fd {
            Fd::PipeRead(i, open) | Fd::PipeWrite(i, open) => {
                if let Some(node) = open.as_ref().map(FifoOpen::node).filter(|n| *n != (0, 0)) {
                    return self.open_fifo(cx, node, flags);
                }
                let nonblock = flags & O_NONBLOCK != 0;
                match flags & O_ACCMODE {
                    0 => Fd::PipeRead(*i, Some(FifoOpen::new((0, 0), nonblock, false))),
                    1 => Fd::PipeWrite(*i, Some(FifoOpen::new((0, 0), nonblock, false))),
                    _ => Fd::PipeRead(*i, Some(FifoOpen::new((0, 0), nonblock, true))),
                }
            }
            Fd::Stdin | Fd::Stdout | Fd::Stderr | Fd::Tty => fd.clone(),
            Fd::PtySlave(p) => {
                let mut ptys = self.ptys.lock().unwrap();
                ptys.open_slave(*p);
                self.tty_open_acquire(&mut ptys, &cx.cur, *p, flags);
                fd.clone()
            }
            _ => return err(Errno::ENXIO),
        };
        self.bump_pipe(&new, true);
        let fd = cx.cur.fds.alloc(new);
        cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
        i64::from(fd)
    }

    /// Open a named FIFO, as Linux's `fifo_open`: every open of the same node
    /// shares one pipe, live while any end is open. A read-only open waits for
    /// a writer and a write-only one for a reader, unless `O_NONBLOCK` — then a
    /// reader goes at once and a writer with no reader is `ENXIO`. `O_RDWR`
    /// never waits. A wait re-runs this call; [`ProcInfo::fifo_wait`] carries
    /// it over (`key`, the FIFO's device and inode, means nothing then).
    fn open_fifo(&self, cx: &mut ServiceCtx, key: (u64, u64), flags: u64) -> i64 {
        const O_ACCMODE: u64 = 0o3;
        const O_NONBLOCK: u64 = 0o4000;
        const O_CLOEXEC: u64 = 0o2000000;
        let nonblock = flags & O_NONBLOCK != 0;
        let mut pipes = self.pipes.lock().unwrap();
        let (i, write) = if let Some(FifoWait {
            pipe: i,
            write,
            seen,
            ..
        }) = cx.cur.fifo_wait
        {
            // The re-run of a waiting open: it's counted already.
            let moved = if write {
                pipes[i].read_opens != seen
            } else {
                pipes[i].write_opens != seen
            };
            if !moved {
                cx.block = true;
                return 0;
            }
            cx.cur.fifo_wait = None;
            (i, write)
        } else {
            let acc = flags & O_ACCMODE;
            if acc == 3 {
                return err(Errno::EINVAL);
            }
            // The live pipe of this FIFO; else a new one, in the slot of a
            // finished one where there is one (its contents went with its last
            // close, as on Linux).
            let is_it = |p: &Pipe| p.fifo.as_ref().is_some_and(|f| f.get() == key);
            let live = pipes
                .iter()
                .position(|p| is_it(p) && p.readers + p.writers > 0);
            let i = if let Some(i) = live {
                i
            } else {
                let Some(fresh) = self.charged_pipe(false, Some(self.fifos.node(key))) else {
                    return err(Errno::ENOMEM);
                };
                if let Some(i) = pipes.iter().position(is_it) {
                    self.memory_quota.release(pipes[i].charged);
                    pipes[i] = fresh;
                    i
                } else {
                    pipes.push(fresh);
                    pipes.len() - 1
                }
            };
            let p = &mut pipes[i];
            match acc {
                0 => {
                    p.readers += 1;
                    p.read_opens += 1;
                    if p.writers == 0 && !nonblock {
                        cx.cur.fifo_wait = Some(FifoWait {
                            pipe: i,
                            write: false,
                            seen: p.write_opens,
                        });
                        cx.block = true;
                        return 0;
                    }
                    (i, false)
                }
                1 => {
                    if p.readers == 0 && nonblock {
                        return err(Errno::ENXIO);
                    }
                    p.writers += 1;
                    p.write_opens += 1;
                    if p.readers == 0 {
                        cx.cur.fifo_wait = Some(FifoWait {
                            pipe: i,
                            write: true,
                            seen: p.read_opens,
                        });
                        cx.block = true;
                        return 0;
                    }
                    (i, true)
                }
                _ => {
                    p.readers += 1;
                    p.writers += 1;
                    p.read_opens += 1;
                    p.write_opens += 1;
                    let node = p.fifo.clone().unwrap_or_default();
                    let open = FifoOpen::of(node, nonblock, true);
                    drop(pipes);
                    let fd = cx.cur.fds.alloc(Fd::PipeRead(i, Some(open)));
                    cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
                    return i64::from(fd);
                }
            }
        };
        let node = pipes[i].fifo.clone().unwrap_or_default();
        drop(pipes);
        let open = Some(FifoOpen::of(node, nonblock, false));
        let fd = cx.cur.fds.alloc(if write {
            Fd::PipeWrite(i, open)
        } else {
            Fd::PipeRead(i, open)
        });
        cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
        i64::from(fd)
    }

    /// Give up a FIFO open that was waiting for the other end (interrupted by
    /// a signal, or the task is going away): it no longer counts as an end.
    pub(super) fn abandon_fifo_wait(&self, cx: &mut ServiceCtx) {
        if let Some(w) = cx.cur.fifo_wait.take() {
            let mut pipes = self.pipes.lock().unwrap();
            let p = &mut pipes[w.pipe];
            if w.write {
                p.writers = p.writers.saturating_sub(1);
            } else {
                p.readers = p.readers.saturating_sub(1);
            }
            p.release_if_unused(&self.memory_quota);
        }
    }

    /// `close(fd)`.
    fn sys_close(&self, cx: &mut ServiceCtx, fd: i32) -> i64 {
        match cx.cur.fds.close(fd) {
            Some(f) => {
                self.bump_pipe(&f, false);
                self.epoll_forget(cx, fd);
                #[cfg(feature = "darwin")]
                if let Some(d) = cx.cur.darwin.as_ref() {
                    d.fd_closed(fd);
                }
                0
            }
            None => err(Errno::EBADF),
        }
    }

    /// A new pipe, its capacity charged to [`Self::memory_quota`]: the
    /// default capacity, a page where there is no room for that (Linux's
    /// `too_many_pipe_buffers_soft`), `None` where there is none for a page.
    fn charged_pipe(&self, nonblock: bool, fifo: Option<FifoNode>) -> Option<Pipe> {
        [PIPE_DEFAULT_CAPACITY, PIPE_MIN_CAPACITY]
            .into_iter()
            .find(|&c| self.memory_quota.try_charge(c as u64))
            .map(|c| {
                let mut p = Pipe::new(c, nonblock, fifo);
                p.charged = c as u64;
                p
            })
    }

    /// `pipe2(fds, flags)` — create an anonymous pipe. **pipes-only**. Past
    /// the VM's kernel memory limit it fails with `ENFILE`, as Linux's does
    /// past `pipe-user-pages-hard`.
    fn sys_pipe2(
        &self,
        pipes: &mut Vec<Pipe>,
        cx: &mut ServiceCtx,
        fds_ptr: u64,
        flags: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const O_CLOEXEC: u64 = 0o2000000;
        const O_NONBLOCK: u64 = 0o4000;
        let nonblock = flags & O_NONBLOCK != 0;
        let idx = pipes.len();
        let Some(mut pipe) = self.charged_pipe(nonblock, None) else {
            return err(Errno::ENFILE);
        };
        pipe.readers = 1;
        pipe.writers = 1;
        pipes.push(pipe);
        let rfd = cx.cur.fds.alloc(Fd::PipeRead(idx, None));
        let wfd = cx.cur.fds.alloc(Fd::PipeWrite(idx, None));
        let cloexec = flags & O_CLOEXEC != 0;
        cx.cur.fds.set_cloexec(rfd, cloexec);
        cx.cur.fds.set_cloexec(wfd, cloexec);
        let mut b = [0u8; 8];
        b[0..4].copy_from_slice(&rfd.to_le_bytes());
        b[4..8].copy_from_slice(&wfd.to_le_bytes());
        if mem.write(fds_ptr, &b).is_err() {
            return err(Errno::EFAULT);
        }
        0
    }

    /// `dup(oldfd)`.
    fn sys_dup(&self, cx: &mut ServiceCtx, oldfd: u64) -> i64 {
        let Some(fd) = cx.cur.fds.get(oldfd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        self.bump_pipe(&fd, true);
        i64::from(cx.cur.fds.alloc(fd))
    }

    /// `dup2`/`dup3(oldfd, newfd, flags)`. `dup3` sets `FD_CLOEXEC` from
    /// `O_CLOEXEC`; `dup2` always clears it (via `insert`). `dup3` also differs
    /// on the `oldfd == newfd` case: `dup2` returns `newfd` unchanged, but
    /// `dup3` rejects it with `EINVAL`.
    fn sys_dup2(
        &self,
        cx: &mut ServiceCtx,
        oldfd: u64,
        newfd: u64,
        flags: u64,
        is_dup3: bool,
    ) -> i64 {
        const O_CLOEXEC: u64 = 0o2000000;
        // dup3 rejects equal fds with EINVAL *before* validating oldfd.
        if is_dup3 && oldfd == newfd {
            return err(Errno::EINVAL);
        }
        let Some(fd) = cx.cur.fds.get(oldfd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        if oldfd == newfd {
            return newfd as i64;
        }
        if let Some(old) = cx.cur.fds.close(newfd as i32) {
            self.bump_pipe(&old, false);
            self.epoll_forget(cx, newfd as i32);
            #[cfg(feature = "darwin")]
            if let Some(d) = cx.cur.darwin.as_ref() {
                d.fd_closed(newfd as i32);
            }
        }
        self.bump_pipe(&fd, true);
        cx.cur.fds.insert(newfd as i32, fd);
        cx.cur.fds.set_cloexec(newfd as i32, flags & O_CLOEXEC != 0);
        newfd as i64
    }

    /// Adjust the reader/writer refcount of the pipe (or socket) a fd refers to.
    /// A pipe fd's refcount lives in `pipes`, a socket fd's in `net`. Called
    /// with `sh` held by every caller (close/dup/fcntl/clone/exit), so the one
    /// lock this briefly takes — `pipes` or `net`, never both at once (a
    /// socket's close may release in-flight pipes, after `net` is dropped)
    /// — is always acquired *after* `sh` (sh → net/pipes order) and released
    /// here; no other lock is taken under it, so the discipline holds.
    fn bump_pipe(&self, fd: &Fd, inc: bool) {
        let apply = |n: &mut usize| {
            if inc {
                *n += 1;
            } else {
                *n = n.saturating_sub(1);
            }
        };
        match fd {
            Fd::PipeRead(..) | Fd::PipeWrite(..) => {
                let mut pipes = self.pipes.lock().unwrap();
                if let Some(i) = fd.pipe_in() {
                    apply(&mut pipes[i].readers);
                }
                if let Some(i) = fd.pipe_out() {
                    apply(&mut pipes[i].writers);
                }
                if !inc {
                    for i in fd.pipe_in().into_iter().chain(fd.pipe_out()) {
                        pipes[i].release_if_unused(&self.memory_quota);
                    }
                }
            }
            Fd::Socket { .. } => {
                // A socket's last close lets go of the descriptors queued on
                // it; the pipes and ptys among them are released here.
                let orphans = {
                    let mut net = self.net.lock().unwrap();
                    net.bump(fd, inc);
                    net.take_orphans()
                };
                for o in &orphans {
                    self.bump_pipe(o, false);
                }
            }
            Fd::PtyMaster(n) | Fd::PtySlave(n) => {
                let master = matches!(fd, Fd::PtyMaster(_));
                let mut ptys = self.ptys.lock().unwrap();
                match (inc, master) {
                    (true, _) => ptys.retain(*n, master),
                    (false, true) => ptys.close_master(*n),
                    (false, false) => ptys.close_slave(*n),
                }
            }
            // Non-refcounted fds (files, stdio, eventfds, …): nothing to adjust.
            _ => {}
        }
    }

    /// `lseek(fd, offset, whence)`.
    #[allow(clippy::unused_self)]
    fn sys_lseek(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        offset: i64,
        whence: u64,
    ) -> i64 {
        // Directory fds are seekable too — this is what backs rewinddir (lseek
        // 0/SEEK_SET), telldir (lseek 0/SEEK_CUR), and seekdir. The position is
        // the getdents entry cursor, and the d_off cookies getdents emits are
        // exactly those cursor values, so seekdir(cookie) resumes at the right
        // entry. Without this, a second directory scan reads zero entries.
        if let Some(Fd::Dir { pos, .. }) = cx.cur.fds.get(fd as i32) {
            let cur = *pos as i64;
            let base = match whence {
                0 => 0,       // SEEK_SET
                1 | 2 => cur, // SEEK_CUR; SEEK_END has no meaningful dir size
                _ => return err(Errno::EINVAL),
            };
            // (A sum past `i64::MAX` is out of range like a negative one.)
            let Some(newpos) = base.checked_add(offset).filter(|pos| *pos >= 0) else {
                return err(Errno::EINVAL);
            };
            if let Some(Fd::Dir { pos, .. }) = cx.cur.fds.get_mut(fd as i32) {
                *pos = newpos as usize;
            }
            return newpos;
        }
        if let Some(Fd::Device(d)) = cx.cur.fds.get(fd as i32) {
            return d.lseek(offset, whence);
        }
        // A dma-buf seeks only to say how big it is (`SEEK_END`), or back to
        // the start.
        #[cfg(feature = "gpu")]
        if let Some(Fd::DmaBuf(b)) = cx.cur.fds.get(fd as i32) {
            return match (whence, offset) {
                (0, 0) => 0,
                (2, 0) => b.size() as i64,
                _ => err(Errno::EINVAL),
            };
        }
        let (cur, path) = match cx.cur.fds.get(fd as i32) {
            Some(Fd::File { path, offset, .. }) => (offset.get(), path.clone()),
            _ => return err(Errno::ESPIPE),
        };
        let size = vfs.stat(&path.get()).map_or(0, |a| a.size);
        // SEEK_DATA(3)/SEEK_HOLE(4): where the backend says the next data or
        // hole is (a sparse file's holes; the end of the file is one).
        // `offset >= size` is ENXIO.
        const SEEK_DATA: u64 = 3;
        const SEEK_HOLE: u64 = 4;
        if whence == SEEK_DATA || whence == SEEK_HOLE {
            if offset < 0 || offset as u64 >= size {
                return err(Errno::ENXIO);
            }
            let (off, hole) = (offset as u64, whence == SEEK_HOLE);
            // A mapped file's pages may hold stores the backend hasn't seen
            // yet, in what it thinks is a hole: everything is data then.
            let pos = if self.pc_is_cached(vfs, &path.get()) {
                Ok(if hole { size } else { off })
            } else {
                vfs.seek_data(&path.get(), off, size, hole)
            };
            let pos = match pos {
                Ok(pos) => pos,
                Err(e) => return io_errno(&e),
            };
            if let Some(Fd::File { offset, .. }) = cx.cur.fds.get_mut(fd as i32) {
                offset.set(pos);
            }
            return pos as i64;
        }
        let base = match whence {
            0 => 0i64,
            1 => cur as i64,
            2 => size as i64,
            _ => return err(Errno::EINVAL),
        };
        // A position before the start or past `i64::MAX` is EINVAL
        // (`vfs_setpos`).
        let Some(newpos) = base.checked_add(offset).filter(|pos| *pos >= 0) else {
            return err(Errno::EINVAL);
        };
        if let Some(Fd::File { offset, .. }) = cx.cur.fds.get_mut(fd as i32) {
            offset.set(newpos as u64);
        }
        newpos
    }

    /// `fstat(fd, statbuf)`.
    fn sys_fstat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        statbuf: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        match self.fd_attrs(vfs, cx, fd as i32) {
            Ok(attrs) => write_stat_or_fault(mem, statbuf, &attrs, self.arch),
            Err(e) => e,
        }
    }

    /// The metadata `fstat` reports for descriptor `fd` (`EBADF` if closed):
    /// the node for a file/dir, a synthesized char device/FIFO/socket/mqueue
    /// inode for the anonymous kinds. Shared by `fstat` and the
    /// `AT_EMPTY_PATH` forms of `newfstatat`/`statx`.
    fn fd_attrs(&self, vfs: &mut MountTable, cx: &ServiceCtx, fd: i32) -> Result<Attrs, i64> {
        Ok(match cx.cur.fds.get(fd) {
            Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => {
                match vfs.stat(&path.get()).or_else(|| path.removed()) {
                    Some(a) => self.seen_links(a),
                    None => return Err(err(Errno::ENOENT)),
                }
            }
            // A pty slave is the `/dev/pts/N` char device: resolve it through the
            // same path a bare `stat("/dev/pts/N")` takes, so the fd's `st_dev`/
            // `st_ino` match the path's — the equality `ttyname()` checks.
            Some(Fd::PtySlave(n)) => {
                let n = *n;
                vfs.stat(&format!("/dev/pts/{n}"))
                    .unwrap_or_else(stat::char_device_attrs)
            }
            // eventfd/timerfd/epoll are anonymous-inode char-device-like fds;
            // the pty master is a genuine tty char device.
            Some(
                Fd::Stdin
                | Fd::Stdout
                | Fd::Stderr
                | Fd::Tty
                | Fd::Eventfd(_)
                | Fd::Signalfd(_)
                | Fd::Timerfd(_)
                | Fd::Pidfd(_)
                | Fd::DeviceFilter(_)
                | Fd::Epoll(_)
                | Fd::Inotify(_)
                | Fd::SeccompNotify(_)
                | Fd::PtyMaster(_),
            ) => stat::char_device_attrs(),
            Some(Fd::Namespace { kind, id }) => kind.attrs(*id),
            // A named FIFO's descriptor is its node, wherever that's been
            // renamed to since: its device and inode (pipe2's have neither).
            Some(f @ (Fd::PipeRead(..) | Fd::PipeWrite(..))) => {
                let (dev, inode) = f.fifo_open().map(FifoOpen::node).unwrap_or_default();
                Attrs {
                    inode,
                    dev,
                    ..stat::fifo_attrs()
                }
            }
            Some(Fd::Socket { .. }) => stat::socket_attrs(),
            // `/proc/<pid>/mem`: a regular file only its owner may open.
            Some(Fd::ProcMem { pid, .. }) => Attrs {
                kind: NodeKind::File,
                size: 0,
                mode: 0o100_600,
                uid: 0,
                gid: 0,
                inode: (1 << 40) + (u64::from(pid.unsigned_abs()) << 8) + 7,
                nlink: 1,
                rdev: 0,
                dev: 0,
                blocks: None,
                ..Attrs::synthetic()
            },
            // An NVIDIA node: a character device, the host's numbers.
            #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
            Some(Fd::Nvidia(f)) => Attrs {
                rdev: f.rdev(),
                mode: 0o020_666,
                inode: f.inode(),
                ..stat::char_device_attrs()
            },
            Some(Fd::Device(d)) => d.attrs(),
            // The render node: a character device, 226:128.
            #[cfg(feature = "gpu")]
            Some(Fd::Drm(_)) => Attrs {
                rdev: crate::gpu::nodes::render_rdev(),
                mode: 0o020_666,
                inode: 0x4752_0001,
                ..stat::char_device_attrs()
            },
            // A dma-buf: an anonymous file the size of the buffer.
            #[cfg(feature = "gpu")]
            Some(Fd::DmaBuf(b)) => Attrs {
                kind: NodeKind::File,
                size: b.size(),
                mode: 0o100_600,
                uid: 0,
                gid: 0,
                inode: b.inode(),
                nlink: 1,
                rdev: 0,
                dev: 0xd,
                blocks: None,
                ..Attrs::synthetic()
            },
            // A fence: an anonymous inode, as Linux's sync files are.
            #[cfg(feature = "gpu")]
            Some(Fd::SyncFile(f)) => Attrs {
                kind: NodeKind::File,
                size: 0,
                mode: 0o600,
                uid: 0,
                gid: 0,
                inode: f.inode(),
                nlink: 1,
                rdev: 0,
                dev: 0xe,
                blocks: None,
                ..Attrs::synthetic()
            },
            // A message queue is a regular file on the mqueue filesystem.
            Some(Fd::Mqueue { q, .. }) => Attrs {
                kind: NodeKind::File,
                size: 0,
                mode: 0o100_600,
                uid: 0,
                gid: 0,
                inode: 0x4d51_0000 + *q as u64,
                nlink: 1,
                rdev: 0,
                dev: 0,
                blocks: None,
                ..Attrs::synthetic()
            },
            None => return Err(err(Errno::EBADF)),
        })
    }

    /// Resolve the `(dirfd, path, flags)` of `newfstatat`/`statx` to the
    /// metadata it names: `AT_EMPTY_PATH` with an empty (or, since 6.11,
    /// NULL) path is `dirfd` itself (`AT_FDCWD` = the cwd); otherwise the path,
    /// following a final symlink unless `AT_SYMLINK_NOFOLLOW`. A trailing slash
    /// on a non-directory, or a non-directory along the way, is `ENOTDIR`.
    fn stat_at(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> Result<Attrs, i64> {
        self.stat_at_path(vfs, cx, dirfd, pathptr, flags, mem)
            .map(|(a, _)| a)
    }

    /// [`Self::stat_at`], with the path the node was found at when it is
    /// one of a mounted filesystem's (a pipe or a socket has none).
    fn stat_at_path(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> Result<(Attrs, Option<String>), i64> {
        const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
        const AT_EMPTY_PATH: u64 = 0x1000;
        let rel = if pathptr == 0 && flags & AT_EMPTY_PATH != 0 {
            String::new()
        } else {
            read_path(mem, pathptr).ok_or_else(|| err(Errno::EFAULT))?
        };
        if rel.is_empty() {
            if flags & AT_EMPTY_PATH == 0 {
                return Err(err(Errno::ENOENT));
            }
            if dirfd == AT_FDCWD {
                let cwd = &cx.cur.cwd;
                let a = cwd.removed().or_else(|| vfs.stat(&cwd.get()));
                self.proc_seen(cx)?;
                return Ok((a.ok_or_else(|| err(Errno::ENOENT))?, Some(cwd.to_string())));
            }
            let path = match cx.cur.fds.get(dirfd as i32) {
                Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => Some(path.to_string()),
                _ => None,
            };
            let a = self.fd_attrs(vfs, cx, dirfd as i32);
            self.proc_seen(cx)?;
            return a.map(|a| (a, path));
        }
        // (`lstat("link-to-dir/")` is the directory: Wine stats its
        // `dosdevices/c:/` that way.)
        let at = self.node_at(vfs, cx, dirfd, &rel, flags & AT_SYMLINK_NOFOLLOW == 0)?;
        match (at.node, at.fd) {
            (Some(a), _) => Ok((self.seen_links(a), Some(at.path))),
            (None, Some(n)) => self.fd_attrs(vfs, cx, n).map(|a| (a, None)),
            (None, None) => Err(err(Errno::ENOENT)),
        }
    }

    /// `newfstatat(dirfd, path, statbuf, flags)`.
    #[allow(clippy::too_many_arguments)]
    fn sys_newfstatat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        statbuf: u64,
        flags: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        // AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT | AT_EMPTY_PATH.
        if flags & !(0x100 | 0x800 | 0x1000) != 0 {
            return err(Errno::EINVAL);
        }
        match self.stat_at(vfs, cx, dirfd, pathptr, flags, mem) {
            Ok(attrs) => write_stat_or_fault(mem, statbuf, &attrs, self.arch),
            Err(e) => e,
        }
    }

    /// `getdents64(fd, buf, count)`.
    #[allow(clippy::unused_self)]
    ///
    /// `legacy` selects x86-64's original `getdents` record layout
    /// (`linux_dirent`: no `d_type` after `d_reclen`, the type in the record's
    /// last byte instead) — the directory walk is otherwise identical.
    #[allow(clippy::too_many_arguments)]
    fn sys_getdents64(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        count: u64,
        legacy: bool,
        mem: &mut GuestMemory,
    ) -> i64 {
        let (path, pos) = match cx.cur.fds.get(fd as i32) {
            Some(Fd::Dir { path, pos, .. }) => (path.clone(), *pos),
            _ => return err(Errno::ENOTDIR),
        };
        let entries = match vfs.readdir(&path.get()) {
            Ok(e) => e,
            Err(e) => return io_errno(&e),
        };
        // Listing a directory reads it (`iterate_dir`'s `file_accessed`).
        if pos == 0 {
            vfs.accessed(&path.get(), false);
        }
        // From where the reader is: a position names an entry by its name
        // (`stat::dir_position`), not by how many came before it, so it
        // holds while the reader, or anyone, removes and adds entries. A
        // 32-bit task's positions fit its `off_t`, and so do a Darwin
        // task's, whose `/dev` has a place of its own past them.
        #[cfg(feature = "darwin")]
        let darwin = cx.cur.darwin.is_some();
        #[cfg(not(feature = "darwin"))]
        let darwin = false;
        let wide = cfg!(target_pointer_width = "64") && !cx.ia32 && !cx.arm32 && !darwin;
        let end = if wide {
            stat::DIR_END
        } else {
            stat::DIR_END_32
        };
        let listing = stat::dirents_from(
            entries
                .into_iter()
                .filter(|e| !e.name.starts_with(orphan::ORPHAN_PREFIX))
                .map(|e| (e.name, e.kind, e.inode)),
            pos as u64,
            count as usize,
            end,
        );
        let (bytes, n) = stat::encode_dirents(&listing, count as usize, legacy, end);
        if bytes.is_empty() && !listing.is_empty() {
            return err(Errno::EINVAL);
        }
        if mem.write(buf, &bytes).is_err() {
            return err(Errno::EFAULT);
        }
        if let Some(Fd::Dir { pos, .. }) = cx.cur.fds.get_mut(fd as i32) {
            *pos = listing.get(n).map_or(end, |e| e.at) as usize;
        }
        bytes.len() as i64
    }

    /// `getcwd(buf, size)`.
    #[allow(clippy::unused_self)]
    fn sys_getcwd(&self, cx: &mut ServiceCtx, buf: u64, size: u64, mem: &mut GuestMemory) -> i64 {
        if cx.cur.cwd.removed().is_some() {
            return err(Errno::ENOENT);
        }
        let cwd = Self::cwd_shown(cx, &cx.cur.cwd);
        let mut bytes = cwd.into_bytes();
        bytes.push(0);
        if bytes.len() as u64 > size {
            return err(Errno::ERANGE);
        }
        if mem.write(buf, &bytes).is_err() {
            return err(Errno::EFAULT);
        }
        bytes.len() as i64
    }

    /// `chdir(path)`.
    fn sys_chdir(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        pathptr: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        // An empty name names nothing (`getname`).
        if rel.is_empty() {
            return err(Errno::ENOENT);
        }
        match self.directory_at(vfs, cx, &rel) {
            Ok(dir) => {
                cx.cur.cwd = dir;
                0
            }
            Err(e) => e,
        }
    }

    /// `fchdir(fd)` — change cwd to the directory `fd` refers to. apk's
    /// busybox post-install triggers `fchdir` back to a saved dir fd.
    #[allow(clippy::unused_self)]
    fn sys_fchdir(&self, vfs: &mut MountTable, cx: &mut ServiceCtx, fd: u64) -> i64 {
        let path = match cx.cur.fds.get(fd as i32) {
            Some(Fd::Dir { path, .. }) => path.clone(),
            Some(_) => return err(Errno::ENOTDIR),
            None => return err(Errno::EBADF),
        };
        if let Some(a) = path.removed() {
            if let Err(e) = self.may_access_file(vfs, cx, &path.get(), &a, perm::MAY_EXEC) {
                return e;
            }
            cx.cur.cwd = path;
            return 0;
        }
        let node = vfs.stat(&path.get());
        if let Err(e) = self.proc_seen(cx) {
            return e;
        }
        match node {
            Some(a) if a.kind == NodeKind::Dir => {
                if let Err(e) = self.may_access_file(vfs, cx, &path.get(), &a, perm::MAY_EXEC) {
                    return e;
                }
                cx.cur.cwd = vfs.open_dir(&path.get());
                0
            }
            _ => err(Errno::ENOTDIR),
        }
    }

    /// `cwd`, a task's working directory, as `getcwd` tells this task of it.
    /// One outside the root is reported as Linux does, so it's plainly not a
    /// usable path.
    pub(super) fn cwd_shown(cx: &ServiceCtx, cwd: &OpenPath) -> String {
        if let Some(inside) = Self::strip_root(&cx.cur.root.get(), &cwd.get())
            && !inside.starts_with("/\0")
        {
            return inside;
        }
        let shown = cwd.shown();
        if shown.starts_with("(unreachable)") {
            return shown;
        }
        Self::strip_root(&cx.cur.root.shown(), &shown)
            .unwrap_or_else(|| format!("(unreachable){shown}"))
    }

    /// The directory `rel` names, for a task to work in (`chdir`, `chroot`).
    pub(super) fn directory_at(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        rel: &str,
    ) -> Result<OpenPath, i64> {
        match self.node_at(vfs, cx, AT_FDCWD, rel, true)? {
            Opening {
                path,
                node: Some(a),
                gone,
                ..
            } if a.kind == NodeKind::Dir => {
                self.may_access_file(vfs, cx, &path, &a, perm::MAY_EXEC)?;
                Ok(gone.unwrap_or_else(|| vfs.open_dir(&path)))
            }
            _ => Err(err(Errno::ENOTDIR)),
        }
    }

    /// What an empty path with `AT_EMPTY_PATH` names: `dirfd`'s file, or the
    /// cwd for `AT_FDCWD`. `EBADF` for a closed descriptor, `ENOENT` for one
    /// with no path (a pipe, a socket).
    fn empty_path_target(cx: &ServiceCtx, dirfd: i64) -> Result<String, i64> {
        if dirfd as i32 == AT_FDCWD as i32 {
            return Ok(cx.cur.cwd.to_string());
        }
        match cx.cur.fds.get(dirfd as i32) {
            Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => Ok(path.to_string()),
            Some(_) => Err(err(Errno::ENOENT)),
            None => Err(err(Errno::EBADF)),
        }
    }

    /// `path`, which is relative to `root`, in its mount namespace's terms.
    #[cfg(feature = "darwin")]
    fn under_root(root: &str, path: &str) -> String {
        if root == "/" {
            path.to_string()
        } else {
            path::normalize(&format!("{root}/{path}"))
        }
    }

    /// `path` as seen from inside `root`, or `None` if it's outside.
    fn strip_root(root: &str, path: &str) -> Option<String> {
        if root == "/" {
            return Some(path.to_string());
        }
        if path == root {
            return Some("/".to_string());
        }
        let rest = path.strip_prefix(root)?;
        rest.starts_with('/').then(|| rest.to_string())
    }

    /// `path` as the current task should see it.
    pub(super) fn as_seen_from_root(cx: &ServiceCtx, path: &str) -> String {
        Self::strip_root(&cx.cur.root.get(), path).unwrap_or_else(|| path.to_string())
    }

    /// For a socket call naming an `AF_UNIX` path: which file that path is, in this
    /// task's view. A path is found through the filesystem (`unix_find_bsd`),
    /// so the same file reached by another link, through a bind mount or from
    /// another mount namespace is the same socket, and the same path in
    /// different mounts is not.
    /// With it, whether nothing is there.
    fn unix_path_identity(
        &self,
        cx: &ServiceCtx,
        sys: Sysno,
        args: &[u64; 6],
        mem: &GuestMemory,
    ) -> Result<Option<(String, bool)>, i64> {
        const MSG_NAME: u64 = 0;
        let ptr = match sys {
            // (What `bind` names isn't there: [`Self::make_socket_name`].)
            Sysno::Bind | Sysno::Connect => args[1],
            Sysno::Sendto => args[4],
            Sysno::Sendmsg => match mem.read_u64(args[1] + MSG_NAME) {
                Ok(ptr) => ptr,
                Err(_) => return Ok(None),
            },
            _ => return Ok(None),
        };
        let Some(path) = Self::unix_path(ptr, mem) else {
            return Ok(None);
        };
        let mut vfs = self.vfs_for(cx);
        if sys == Sysno::Bind {
            return match self.lookup_at(&mut vfs, cx, AT_FDCWD, &path, false) {
                Ok(abs) => Ok(Some(vfs.socket_identity(&abs))),
                Err(_) => Ok(None), // as making it will find
            };
        }
        if !matches!(cx.cur.fds.get(args[0] as i32), Some(Fd::Socket { .. })) {
            return Ok(None);
        }
        match self.unix_socket_at(&mut vfs, cx, &path) {
            Err(e) if e == err(Errno::ENOENT) => Ok(Some((String::new(), true))),
            found => found.map(Some),
        }
    }

    /// [`Self::unix_path_identity`] of each message of a `sendmmsg`.
    fn unix_mmsg_identities(
        &self,
        cx: &ServiceCtx,
        args: &[u64; 6],
        mem: &GuestMemory,
    ) -> Vec<(Option<String>, bool)> {
        /// A 64-bit `struct mmsghdr`, its `msghdr` (name first) at the start.
        const MMSGHDR: u64 = 64;
        (0..args[2].min(1024))
            .map(|i| {
                let ptr = mem.read_u64(args[1].wrapping_add(i * MMSGHDR)).unwrap_or(0);
                match Self::unix_path(ptr, mem) {
                    Some(path) => match self.unix_socket_at(&mut self.vfs_for(cx), cx, &path) {
                        Ok((id, missing)) => (Some(id), missing),
                        Err(_) => (Some(String::new()), true),
                    },
                    None => (None, false),
                }
            })
            .collect()
    }

    /// The path an `AF_UNIX` `sockaddr` at `ptr` names; `None` for an abstract
    /// name or another family.
    fn unix_path(ptr: u64, mem: &GuestMemory) -> Option<String> {
        const AF_UNIX: u16 = 1;
        const SUN_PATH_OFFSET: u64 = 2;
        if ptr == 0 {
            return None;
        }
        let family = mem.read_vec(ptr, 2).ok()?;
        if u16::from_le_bytes([family[0], family[1]]) != AF_UNIX {
            return None;
        }
        let first = mem.read_vec(ptr + SUN_PATH_OFFSET, 1).ok()?;
        if first[0] == 0 {
            return None; // abstract, which isn't a file
        }
        read_path(mem, ptr + SUN_PATH_OFFSET)
    }

    /// The socket's file at `path` that a call sends or connects to
    /// (`unix_find_bsd`), and whether there is none: what names nothing is for
    /// the call to report, once it knows its socket to be one of these.
    fn unix_socket_at(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        path: &str,
    ) -> Result<(String, bool), i64> {
        let at = self.node_at(vfs, cx, AT_FDCWD, path, true)?;
        let Some(a) = &at.node else {
            return Err(err(Errno::ECONNREFUSED)); // a pipe
        };
        self.may_access_file(vfs, cx, &at.path, a, perm::MAY_WRITE)?;
        Ok((vfs.socket_identity(&at.path).0, false))
    }

    /// For `bind` of an `AF_UNIX` socket to a path: create the socket's name
    /// in the filesystem, as Linux does — `EADDRINUSE` if the name exists,
    /// `ENOENT`/`ENOTDIR`/`EROFS`… as creating a file there would fail. Its
    /// path, to take back if the bind itself fails; `None` for every other
    /// `bind` (abstract names, other families, a descriptor not a socket).
    fn make_socket_name(
        &self,
        cx: &mut ServiceCtx,
        args: &[u64; 6],
        mem: &GuestMemory,
    ) -> Result<Option<String>, i64> {
        const AF_UNIX: u16 = 1;
        let (ptr, len) = (args[1], args[2]);
        if ptr == 0
            || len <= 2
            || !matches!(cx.cur.fds.get(args[0] as i32), Some(Fd::Socket { .. }))
        {
            return Ok(None);
        }
        let Ok(head) = mem.read_vec(ptr, 3) else {
            return Ok(None);
        };
        if u16::from_le_bytes([head[0], head[1]]) != AF_UNIX || head[2] == 0 {
            return Ok(None);
        }
        let Ok(raw) = mem.read_vec(ptr + 2, (len - 2).min(108) as usize) else {
            return Ok(None);
        };
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        let Ok(path) = std::str::from_utf8(&raw[..end]) else {
            return Ok(None);
        };
        let mut vfs = self.vfs_for(cx);
        let abs = match self.name_to_make(&mut vfs, cx, AT_FDCWD, path, false) {
            Err(e) if e == err(Errno::EEXIST) => return Err(err(Errno::EADDRINUSE)),
            made => made?,
        };
        let mode = 0o140_000 | (0o777 & !cx.cur.umask);
        match vfs.mknod(&abs, mode) {
            Ok(()) => {
                self.own_new_node(&mut vfs, cx, &abs);
                self.fsn_created(&mut vfs, &abs);
                // The socket is this node from now on.
                cx.unix_identity = Some(vfs.socket_identity(&abs).0);
                cx.unix_file = Some(vfs.identity(&abs));
                Ok(Some(abs))
            }
            // A filesystem with no socket nodes of its own (a host directory):
            // the socket still binds, nameless there, as before.
            Err(e) if e.raw_os_error() == Some(1) => Ok(None),
            Err(e) => Err(io_errno(&e)),
        }
    }

    /// The mount table, answering for this task's namespace and root.
    fn vfs_for(&self, cx: &ServiceCtx) -> std::sync::MutexGuard<'_, MountTable> {
        let mut vfs = self.vfs.lock().unwrap();
        vfs.enter(cx.cur.ns.mnt, &cx.cur.root.get());
        vfs.proc_view.clone_from(&cx.proc_view);
        if cx.on_demand && cx.proc_view.is_none() {
            vfs.proc_view = Some(Arc::clone(&self.unseen_proc.fs));
        }
        vfs
    }

    /// Read a program (or its dynamic linker) to load from the mount table,
    /// following symlinks — the last component's too, as a dynamic linker's
    /// path often ends in one. Of an ELF file, only what loading it looks
    /// at: the header, the program headers and what they cover in the file
    /// (the segments, the interpreter's name); the rest — symbol tables,
    /// debugging sections, most of a glibc `ld.so`'s 1.3 MB — reads as zero,
    /// so a compressed file isn't unpacked for it. Anything else (a `#!`
    /// script) is read whole.
    ///
    /// A file that never changes (a package's) is read through the page
    /// cache, whose pages outlive the exec: the next exec of the same
    /// program (a shell script runs busybox per command) finds them there.
    ///
    /// `ENOENT` for a file that isn't there or can't be read, `ENOMEM` for
    /// one larger than the VM's memory. Linux maps an image; this buffer is
    /// host memory, as large as the file says it is, and a sparse file
    /// costs its maker nothing. One that couldn't be loaded into the VM
    /// isn't read.
    fn read_image(&self, vfs: &mut MountTable, path: &str) -> Result<Vec<u8>, Errno> {
        let size = vfs.stat(path).ok_or(Errno::ENOENT)?.size;
        let most = self.resources.max_memory();
        if most != 0 && size > most {
            return Err(Errno::ENOMEM);
        }
        let size = usize::try_from(size).map_err(|_| Errno::ENOMEM)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(size).map_err(|_| Errno::ENOMEM)?;
        buf.resize(size, 0);
        let cached = self.pc_source_obj(vfs, path);
        let memcg = pagecache::IoTask::memcg();
        // `[off, off + len)` of the file into `buf`, up to its end.
        let fill = |vfs: &mut MountTable, buf: &mut [u8], off: u64, len: u64| -> bool {
            const RUN: usize = (crate::vcpu::filemap::SOURCE_RUN * PAGE_SIZE) as usize;
            let off = usize::try_from(off).unwrap_or(usize::MAX).min(buf.len());
            let end = off
                .saturating_add(usize::try_from(len).unwrap_or(usize::MAX))
                .min(buf.len());
            let mut at = off;
            while at < end {
                // A source run at a time through the page cache, if it can.
                let run_end = end.min((at / RUN + 1) * RUN);
                if let Some(n) = cached
                    .as_ref()
                    .and_then(|obj| obj.read_held(at as u64, &mut buf[at..run_end], true, memcg))
                {
                    if n == 0 {
                        break;
                    }
                    at += n;
                    continue;
                }
                match vfs.read_at(path, at as u64, &mut buf[at..end]) {
                    Ok(0) => break,
                    Ok(n) => at += n,
                    Err(_) => return false,
                }
            }
            true
        };
        // A compressed filesystem unpacks a block at a time (SquashFS: 128
        // KiB), so the file is read in whole aligned blocks, each once.
        const BLOCK: u64 = crate::vcpu::filemap::SOURCE_RUN * PAGE_SIZE;
        if !fill(vfs, &mut buf, 0, BLOCK) {
            return Err(Errno::ENOENT);
        }
        let Some(mut ranges) = elf_file_ranges(&buf) else {
            return fill(vfs, &mut buf, BLOCK, u64::MAX)
                .then_some(buf)
                .ok_or(Errno::ENOENT);
        };
        ranges.retain(|r| r.1 > 0);
        for r in &mut ranges {
            let end =
                r.0.saturating_add(r.1)
                    .div_ceil(BLOCK)
                    .saturating_mul(BLOCK);
            r.0 = (r.0 - r.0 % BLOCK).max(BLOCK);
            r.1 = end.saturating_sub(r.0);
        }
        ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (off, len) in ranges {
            match merged.last_mut() {
                Some(last) if off <= last.0 + last.1 => {
                    last.1 = last.1.max(off + len - last.0);
                }
                _ => merged.push((off, len)),
            }
        }
        for (off, len) in merged {
            if len > 0 && !fill(vfs, &mut buf, off, len) {
                return Err(Errno::ENOENT);
            }
        }
        Ok(buf)
    }

    /// [`Self::read_image`], or `None`.
    #[cfg(feature = "darwin")]
    fn read_file(&self, vfs: &mut MountTable, path: &str) -> Option<Vec<u8>> {
        self.read_image(vfs, path).ok()
    }

    // ---- memory -----------------------------------------------------------

    /// `brk(addr)`.
    #[allow(clippy::unused_self)]
    ///
    /// The break is the address space's ([`GuestMemory::heap`]), shared by the
    /// process's threads: a per-task copy let a thread grow the heap from a
    /// stale break, over memory another thread's allocator had handed out
    /// (musl's malloc then found its own metadata wrecked).
    fn sys_brk(&self, cx: &mut ServiceCtx, addr: u64, mem: &mut GuestMemory) -> i64 {
        let heap = mem.heap;
        if addr == 0 || addr < heap.start {
            return heap.brk as i64;
        }
        if addr > heap.brk {
            // Map from the first page NOT already backing the heap: the page a
            // mid-page `brk` sits on is live (`map` zero-fills, and glibc puts
            // its TCB — the TLS block and the stack-protector canary — in
            // early brk memory; rounding down here wiped it and every later
            // canary check "detected" smashing). A page-aligned `brk` is
            // exclusive, so its page is not yet part of the heap.
            let from = heap.brk.div_ceil(PAGE_SIZE) * PAGE_SIZE;
            // A break within a page of 2^64 is past any address space: the
            // break stays where it is.
            let Some(to) = addr.checked_next_multiple_of(PAGE_SIZE) else {
                return heap.brk as i64;
            };
            let data_limit = cx.cur.rlimits.soft(sys_misc::RLIMIT_DATA);
            // Linux's `brk` won't grow into a mapping (`find_vma_intersection`)
            // — one a 32-bit `mmap` hint or a `MAP_FIXED` put there — nor
            // past TASK_SIZE (an i386 program's 4 GiB).
            if to > heap.limit.min(Self::task_size(mem))
                || to - heap.start > data_limit
                || Self::address_space_exceeded(cx, mem, to.saturating_sub(from))
                || mem.first_mapped(from, to).is_some()
                || (to > from && mem.map(from, to - from, Prot::rw()).is_err())
            {
                return heap.brk as i64;
            }
        } else if addr < heap.brk {
            let from = addr.div_ceil(PAGE_SIZE) * PAGE_SIZE;
            let to = heap.brk.div_ceil(PAGE_SIZE) * PAGE_SIZE;
            if to > from {
                let _ = mem.unmap(from, to - from);
            }
        }
        mem.heap.brk = addr;
        addr as i64
    }

    /// `mmap(addr, len, prot, flags, fd, off)`.
    ///
    /// Anonymous mappings carve from the downward-growing arena (or land at a
    /// `MAP_FIXED` address). A private (`MAP_PRIVATE`) file mapping copies the
    /// file's bytes from `off` into the fresh, zero-filled region — the
    /// mechanism the dynamic linker uses to map `ld-musl` and the shared
    /// libraries. A `MAP_SHARED` file mapping instead maps the file's pages
    /// from the shared page cache ([`pagecache`]), so every mapper — and a
    /// fork child — shares one copy that `read`/`write` stay coherent with; a
    /// writable one is also written back to the file on `munmap`/`msync`/exit.
    /// `MAP_SHARED` of `/dev/zero` is a fresh shared anonymous region, as on
    /// Linux.
    fn sys_mmap(
        &self,
        sh: &mut Shared,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        a: &[u64; 6],
        mem: &mut GuestMemory,
    ) -> i64 {
        // MAP_LOCKED, or anything mapped under mlockall(MCL_FUTURE), is locked
        // and charged to RLIMIT_MEMLOCK; past it the mapping fails with EAGAIN.
        const MAP_LOCKED: u64 = 0x2000;
        // A length that wraps when rounded up to a page is ENOMEM, as it is
        // on Linux (`PAGE_ALIGN(len) == 0`).
        let Some(len) = a[1].checked_next_multiple_of(PAGE_SIZE) else {
            return err(Errno::ENOMEM);
        };
        let locking = a[3] & MAP_LOCKED != 0 || mem.locks_future();
        if locking && !Self::memlock_allows(cx, mem.locked_bytes().saturating_add(len)) {
            return err(Errno::EAGAIN);
        }
        let r = self.sys_mmap_unlocked(sh, vfs, cx, a, mem);
        if locking && r >= 0 {
            mem.set_locked(r as u64, len, true);
        }
        r
    }

    #[allow(clippy::unused_self)]
    fn sys_mmap_unlocked(
        &self,
        sh: &mut Shared,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        a: &[u64; 6],
        mem: &mut GuestMemory,
    ) -> i64 {
        if Self::address_space_exceeded(cx, mem, a[1]) {
            return err(Errno::ENOMEM);
        }
        const MAP_SHARED: u64 = 0x01;
        const MAP_FIXED: u64 = 0x10;
        const MAP_ANONYMOUS: u64 = 0x20;
        // MAP_FIXED_NOREPLACE places at `addr` exactly (like MAP_FIXED) but fails
        // with EEXIST instead of clobbering an existing mapping in the range.
        const MAP_FIXED_NOREPLACE: u64 = 0x10_0000;

        const MAP_TYPE: u64 = 0x0f;
        const MAP_SHARED_VALIDATE: u64 = 0x03;
        const MAP_SYNC: u64 = 0x8_0000;
        // Every flag Linux defines outside the map type (incl. the hugetlb
        // size field and x86's MAP_32BIT).
        const MAP_KNOWN: u64 = 0x10
            | 0x20
            | 0x40
            | 0x100
            | 0x800
            | 0x1000
            | 0x2000
            | 0x4000
            | 0x8000
            | 0x1_0000
            | 0x2_0000
            | 0x4_0000
            | 0x8_0000
            | 0x10_0000
            | 0x400_0000
            | (0x3f << 26);
        let (addr, len, prot, flags) = (a[0], a[1], a[2], a[3]);
        let (fd, offset) = (a[4], a[5]);
        if len == 0 {
            return err(Errno::EINVAL);
        }
        // Exactly one of MAP_SHARED / MAP_PRIVATE / MAP_SHARED_VALIDATE; the
        // validating type refuses flags it doesn't know (and MAP_SYNC, which
        // needs DAX storage) with EOPNOTSUPP.
        match flags & MAP_TYPE {
            1 | 2 => {}
            MAP_SHARED_VALIDATE => {
                if flags & !(MAP_TYPE | MAP_KNOWN) != 0 || flags & MAP_SYNC != 0 {
                    return err(Errno::EOPNOTSUPP);
                }
            }
            _ => return err(Errno::EINVAL),
        }
        // PROT_READ|WRITE|EXEC, PROT_SEM, PROT_GROWSDOWN/UP, and arm64's
        // PROT_BTI/PROT_MTE.
        if prot & !(0x3f | 0x0100_0000 | 0x0200_0000) != 0 {
            return err(Errno::EINVAL);
        }
        // PR_SET_MDWE: never writable and executable at once.
        if cx.cur.pr.mdwe & prctl::MDWE_REFUSE_EXEC_GAIN != 0 && prot & 6 == 6 {
            return err(Errno::EACCES);
        }
        let Some(len) = len.checked_next_multiple_of(PAGE_SIZE) else {
            return err(Errno::ENOMEM);
        };
        let prot = Prot((prot as u8) & 0x7);

        // For a file-backed mapping, resolve the backing path up front so a bad
        // fd fails before we disturb the address space.
        // A GPU buffer object: the render node at the offset `MAP` gave.
        #[cfg(feature = "gpu")]
        let mut drm_obj = None;
        // The KMS display's dumb buffers, a dma-buf of one.
        let mut dev_obj = None;
        // An NVIDIA device: its memory, through the proxy.
        #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
        let mut nv_file = None;
        let file_src = if flags & MAP_ANONYMOUS == 0 {
            match cx.cur.fds.get(fd as i32) {
                #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
                Some(Fd::Nvidia(file)) => {
                    if flags & MAP_SHARED == 0 || !offset.is_multiple_of(PAGE_SIZE) {
                        return err(Errno::EINVAL);
                    }
                    nv_file = Some(file.clone());
                    None
                }
                Some(Fd::Device(d)) => {
                    let Some(m) = d.mapping(offset, len) else {
                        return err(Errno::EINVAL);
                    };
                    dev_obj = Some((m, d.path()));
                    None
                }
                #[cfg(feature = "gpu")]
                Some(Fd::Drm(file)) => {
                    let Some(m) = file.mapping(offset) else {
                        return err(Errno::EINVAL);
                    };
                    drm_obj = Some(m);
                    None
                }
                #[cfg(feature = "gpu")]
                Some(Fd::DmaBuf(b)) => {
                    let Some(m) = b.mapping(offset, len) else {
                        return err(Errno::EINVAL);
                    };
                    drm_obj = Some(m);
                    None
                }
                // A shared mapping of /dev/zero is anonymous shared memory.
                Some(Fd::File { path, .. })
                    if *path.get() == *"/dev/zero" && flags & MAP_SHARED != 0 =>
                {
                    None
                }
                Some(Fd::File {
                    path,
                    readable,
                    writable,
                    ..
                }) => Some((path.clone(), *readable, *writable)),
                Some(_) => return err(Errno::EACCES), // mmap of pipe/socket/dir
                None => return err(Errno::EBADF),
            }
        } else {
            None
        };
        if file_src.is_some() && !offset.is_multiple_of(PAGE_SIZE) {
            return err(Errno::EINVAL);
        }
        // What a shared mapping of the file may do: a descriptor not open for
        // writing (or a file sealed against writes) gives one that can never
        // be made writable — mapping it writable is EACCES (EPERM for the
        // seal), and so is a later mprotect to add PROT_WRITE.
        let shared = flags & MAP_SHARED != 0;
        let mut maywrite = true;
        if let Some((path, readable, writable)) = &file_src {
            if !readable {
                return err(Errno::EACCES);
            }
            if shared {
                if !writable && prot.contains(Prot::WRITE) {
                    return err(Errno::EACCES);
                }
                let sealed = self.seals_against_mapping(&path.get());
                if sealed && prot.contains(Prot::WRITE) {
                    return err(Errno::EPERM);
                }
                // A file its backend won't let be written (a protected path:
                // see `Passthrough::protect`) maps as if opened read-only —
                // its descriptor may predate the path becoming unwritable,
                // as when it was opened through a name since redirected.
                let refused = *writable && vfs.check_write(&path.get()).is_err();
                if refused && prot.contains(Prot::WRITE) {
                    return err(Errno::EACCES);
                }
                maywrite = *writable && !sealed && !refused;
            }
        }

        const MAP_32BIT: u64 = 0x40;
        let noreplace = flags & MAP_FIXED_NOREPLACE != 0;
        let base = if flags & MAP_FIXED != 0 || noreplace {
            // `__get_unmapped_area`'s checks, in its order: nothing past
            // TASK_SIZE (ENOMEM), a page-aligned address (EINVAL), and none
            // below `vm.mmap_min_addr` without CAP_SYS_RAWIO (EPERM).
            if addr
                .checked_add(len)
                .is_none_or(|end| end > Self::task_size(mem))
            {
                return err(Errno::ENOMEM);
            }
            if !addr.is_multiple_of(PAGE_SIZE) {
                return err(Errno::EINVAL);
            }
            if addr < mem.base() || !self.may_map_at(cx, addr) {
                return err(Errno::EPERM);
            }
            // MAP_FIXED_NOREPLACE is atomic: if *any* page in the target range is
            // already mapped, fail with EEXIST and disturb nothing (don't relocate
            // and don't clobber). A free range is placed exactly at `addr`.
            if noreplace && !mem_syscalls::range_is_free(mem, addr, addr + len) {
                return err(Errno::EEXIST);
            }
            // A fixed placement inside the arena is no longer free space.
            sh.arena(cx).claim(addr, len);
            addr
        } else if flags & MAP_32BIT != 0 && !cx.ia32 {
            let Some(base) = self.place_32bit(sh, cx, addr, len, mem) else {
                return err(Errno::ENOMEM);
            };
            base
        } else {
            let Some(base) = self.place(sh, cx, addr, len, mem) else {
                return err(Errno::ENOMEM);
            };
            base
        };
        #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
        if let Some(file) = nv_file {
            return self.nvidia_mmap(cx, &file, base, len, prot, offset, mem);
        }
        if let Some(((obj, pgoff), name)) = dev_obj {
            let map = crate::vcpu::filemap::FileMap {
                obj: Some(obj),
                pgoff,
                shared,
                maywrite: true,
                name: name.into(),
                dev: 6,
                ino: 0x4456_f000,
                file: None,
            };
            if mem.map_file(base, len, prot, map).is_err() {
                return err(Errno::ENOMEM);
            }
            return base as i64;
        }
        #[cfg(feature = "gpu")]
        if let Some((obj, pgoff)) = drm_obj {
            let map = crate::vcpu::filemap::FileMap {
                obj: Some(obj),
                pgoff,
                shared,
                maywrite: true,
                name: crate::gpu::nodes::RENDER_NODE.into(),
                dev: 6,
                ino: 0x4752_0001,
                file: None,
            };
            if mem.map_file(base, len, prot, map).is_err() {
                return err(Errno::ENOMEM);
            }
            return base as i64;
        }
        // MAP_SHARED|MAP_ANONYMOUS (or of /dev/zero) is shared memory, as on
        // Linux a file of its own of the mapping's size: a fork child shares
        // it, its pages come in as they're first touched, and past its end
        // (a mapping mremap grew) is SIGBUS.
        if file_src.is_none() && shared {
            let obj =
                crate::vcpu::filemap::FileObj::new(mem.phys_arc(), mem.allocator(), len, true);
            let ino = self
                .orphan_seq
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let map = crate::vcpu::filemap::FileMap {
                obj: Some(obj),
                pgoff: 0,
                shared: true,
                maywrite: true,
                name: "/dev/zero (deleted)".into(),
                dev: 1,
                ino,
                file: None,
            };
            if mem.map_file(base, len, prot, map).is_err() {
                return err(Errno::ENOMEM);
            }
            return base as i64;
        }
        // What it takes the place of is written back first, as `munmap` does.
        if flags & MAP_FIXED != 0 && !noreplace {
            self.write_back_maps(vfs, &mem.file_maps_in(base, base + len));
        }
        // A regular file's mapping maps the file's pages: its page cache's,
        // or a shared-memory file's own.
        if let Some((path, ..)) = &file_src
            && let at = &*path.get()
            && let Some(attrs) = vfs.stat(at).filter(|a| a.kind == NodeKind::File)
        {
            let obj = match self.file_obj(vfs, mem, at) {
                Ok(obj) => obj,
                Err(e) => return e,
            };
            let pgoff = offset / PAGE_SIZE;
            let mut read = |off, buf: &mut [u8]| vfs.read_open(path, off, buf);
            if let Err(e) = Self::pc_populate(&mut read, &obj, pgoff, len / PAGE_SIZE, cx.cur.memcg)
            {
                return e;
            }
            let map = crate::vcpu::filemap::FileMap {
                obj: Some(obj),
                pgoff,
                shared,
                maywrite,
                name: Self::map_name(cx, at).into(),
                dev: attrs.dev,
                ino: attrs.inode,
                file: Some(path.clone()),
            };
            if mem.map_file(base, len, prot, map).is_err() {
                return err(Errno::ENOMEM);
            }
            return base as i64;
        }
        if mem.map(base, len, prot).is_err() {
            return err(Errno::ENOMEM);
        }

        if let Some((path, ..)) = file_src {
            // Fill the mapping from the file: a zero-initialized page-sized
            // buffer, with the file's bytes (from `offset`, up to EOF) copied
            // over the front; the tail past EOF stays zero, as mmap requires.
            // Only the file's bytes need a host buffer; the mapping's pages
            // past EOF are already zero.
            // (A megabyte of it at a time: all of what the node says its
            // size is was a host buffer first.)
            const PIECE: u64 = 1 << 20;
            let file_len = vfs
                .stat(&path.get())
                .map_or(0, |a| a.size.saturating_sub(offset));
            let want = len.min(file_len);
            let mut data = vec![0u8; want.min(PIECE) as usize];
            let mut got = 0u64;
            while got < want {
                let piece = &mut data[..(want - got).min(PIECE) as usize];
                let n = match vfs.read_at(&path.get(), offset + got, piece) {
                    Ok(n) if n > 0 => n,
                    _ => break, // EOF or read error: leave the rest zero-filled
                };
                // A private mapping snapshots the file as a reader would see it.
                self.pc_after_read(vfs, &path.get(), offset + got, &mut piece[..n]);
                // write_init bypasses page protection, so a read/exec-only mapping
                // (the common code-segment case) is still populated correctly.
                if mem.write_init(base + got, &piece[..n]).is_err() {
                    return err(Errno::ENOMEM);
                }
                got += n as u64;
            }
        }
        base as i64
    }

    /// What `/proc/<pid>/maps` calls a mapping of the file at `path`: its path
    /// as the task sees it, `/memfd:NAME (deleted)` for a memfd, with
    /// ` (deleted)` after a file that has no name any more.
    fn map_name(cx: &ServiceCtx, path: &str) -> String {
        if let Some(memfd) = memfd_display(path) {
            return memfd;
        }
        let shown = Self::as_seen_from_root(cx, path);
        if path.contains(orphan::ORPHAN_PREFIX) {
            format!("{shown} (deleted)")
        } else {
            shown
        }
    }

    /// Write what `mem`'s writable shared file mappings in `[start, end)`
    /// (page-aligned) hold back to their files, which are the mappings' own
    /// ([`FileMap::file`]): whatever their names have become, and whether or
    /// not a descriptor is still open. Returns whether the range maps any
    /// open file, which the unmapping about to happen may be the last to hold.
    ///
    /// [`FileMap::file`]: crate::vcpu::filemap::FileMap::file
    fn write_back(&self, cx: &ServiceCtx, (start, end): (u64, u64), mem: &GuestMemory) -> bool {
        let maps = mem.file_maps_in(start, end);
        let stored = |map: &crate::vcpu::filemap::FileMap| {
            let back = map.written_back();
            back.is_some_and(|(_, obj)| obj.may_hold_stores())
        };
        if maps.iter().any(|(.., map, _)| stored(map)) {
            self.write_back_maps(&mut self.vfs_for(cx), &maps);
        }
        maps.iter().any(|(.., map, _)| map.file.is_some())
    }

    /// [`Self::write_back`] of the mappings `maps` lists
    /// ([`GuestMemory::file_maps_in`]).
    fn write_back_maps(
        &self,
        vfs: &mut MountTable,
        maps: &[(u64, u64, crate::vcpu::filemap::FileMap, u64)],
    ) {
        for (start, end, map, first) in maps {
            if let Some((file, obj)) = map.written_back() {
                self.write_back_obj(vfs, file, obj, *first, first + (end - start) / PAGE_SIZE);
            }
        }
    }

    /// Reserve `len` bytes (rounded up to a page) from the anonymous `mmap`
    /// arena, returning the base of the fresh region, or `None` if the arena is
    /// exhausted. Shares [`Self::sys_mmap`]'s allocator (free-list reuse, then
    /// bump) so relocating callers (`mremap` MAYMOVE) allocate the same way.
    #[allow(clippy::unused_self)]
    pub(super) fn alloc_mmap(&self, sh: &mut Shared, cx: &mut ServiceCtx, len: u64) -> Option<u64> {
        let len = len.checked_next_multiple_of(PAGE_SIZE)?;
        sh.arena(cx).alloc(len)
    }

    /// `TASK_SIZE`: where the task's address space ends, what no mapping
    /// may reach past — just under 4 GiB for an i386 program
    /// (`IA32_PAGE_OFFSET`, as `TIF_ADDR32` makes it), wherever its system
    /// call came from; the whole space otherwise, even for an `int $0x80`.
    pub(super) fn task_size(mem: &GuestMemory) -> u64 {
        mem.task_size()
    }

    /// Where a mapping of `len` bytes goes that wasn't given a fixed place
    /// (`arch_get_unmapped_area_topdown`): at `hint` when the range there is
    /// free, clear of the stack's guard gap and valid
    /// (`mmap_address_hint_valid`: below [`Self::task_size`], and not across
    /// the 47-bit boundary); otherwise what the arena hands out, from the top
    /// down — below 4 GiB, as Linux's `mmap_is_ia32`/`in_32bit_syscall` have
    /// it, for an i386 program (its arena is down there) and for an i386
    /// system call from a 64-bit one (the highest gap under
    /// [`crate::loader::IA32_STACK_TOP`]). Nothing here is above 47 bits,
    /// where Linux goes only for a hint up there (5-level paging), as the
    /// address space ends below them.
    pub(super) fn place(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        hint: u64,
        len: u64,
        mem: &GuestMemory,
    ) -> Option<u64> {
        let len = len.checked_next_multiple_of(PAGE_SIZE)?;
        if let Some(at) = self.hint_floor(hint, mem)
            && let Some(at) = Self::hint_fits(cx, mem, at, len)
        {
            sh.arena(cx).claim(at, len);
            return Some(at);
        }
        if cx.ia32 && !mem.ia32() {
            let at = Self::low_gap(mem, len, crate::loader::IA32_STACK_TOP)?;
            sh.arena(cx).claim(at, len);
            return Some(at);
        }
        self.alloc_mmap(sh, cx, len)
    }

    /// Whether the caller may map at `addr`, as Linux's `cap_mmap_addr` has
    /// it: below `vm.mmap_min_addr` only with `CAP_SYS_RAWIO` over the whole
    /// machine.
    pub(super) fn may_map_at(&self, cx: &ServiceCtx, addr: u64) -> bool {
        addr >= self
            .mmap_min_addr
            .load(std::sync::atomic::Ordering::Relaxed)
            || cx.cur.host_capable(caps::CAP_SYS_RAWIO)
    }

    /// Where a mapping hinted at `hint` is tried (`round_hint_to_min`):
    /// page-aligned, and raised to `vm.mmap_min_addr` (and the start of the
    /// address space) when below it; `None` for no hint, or one that is
    /// null once aligned.
    pub(super) fn hint_floor(&self, hint: u64, mem: &GuestMemory) -> Option<u64> {
        let hint = page_down(hint);
        let min = self
            .mmap_min_addr
            .load(std::sync::atomic::Ordering::Relaxed)
            .next_multiple_of(PAGE_SIZE);
        (hint != 0).then(|| hint.max(min).max(mem.base()))
    }

    /// `at` (a hint, as [`Self::hint_floor`] makes it), if `len` bytes there
    /// are free, end by [`Self::task_size`], don't cross the 47-bit boundary
    /// (`DEFAULT_MAP_WINDOW`, the top of 4-level paging's user half), and
    /// keep clear of the stack and its guard gap.
    fn hint_fits(cx: &ServiceCtx, mem: &GuestMemory, at: u64, len: u64) -> Option<u64> {
        /// `DEFAULT_MAP_WINDOW`: 47 bits, less a page.
        const MAP_WINDOW: u64 = (1 << 47) - PAGE_SIZE;
        let end = at.checked_add(len)?;
        if end > Self::task_size(mem) || (at > MAP_WINDOW) != (end > MAP_WINDOW) {
            return None;
        }
        Self::clear_for_mapping(cx, mem, at, end).then_some(at)
    }

    /// Whether `[at, end)` is free and clear of the stack and its guard gap
    /// (`vm_start_gap`), so a new mapping may go there.
    fn clear_for_mapping(cx: &ServiceCtx, mem: &GuestMemory, at: u64, end: u64) -> bool {
        let stack_gap = cx.cur.stack_limit.saturating_sub(STACK_GUARD_GAP);
        !(end > stack_gap && at < mem.stack_top()) && mem_syscalls::range_is_free(mem, at, end)
    }

    /// Where a 64-bit call's `MAP_32BIT` mapping of `len` bytes goes (x86's
    /// `arch_get_unmapped_area`, which the top-down search defers to for
    /// it): at `hint` if it's free and the mapping ends by 2 GiB, else the
    /// lowest gap in the 1-2 GiB window `find_start_end` gives it (with no
    /// address randomization here), else nowhere (`ENOMEM`).
    #[allow(clippy::unused_self)]
    pub(super) fn place_32bit(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        hint: u64,
        len: u64,
        mem: &GuestMemory,
    ) -> Option<u64> {
        const BEGIN: u64 = 0x4000_0000;
        const END: u64 = 0x8000_0000;
        let len = len.checked_next_multiple_of(PAGE_SIZE)?;
        if len > END {
            return None;
        }
        let fits = |at: u64| {
            at.checked_add(len)
                .is_some_and(|end| end <= END && Self::clear_for_mapping(cx, mem, at, end))
        };
        let at = if let Some(hinted) = self.hint_floor(hint, mem)
            && fits(hinted)
        {
            hinted
        } else {
            let mut at = BEGIN;
            for r in mem.regions() {
                if r.end <= at {
                    continue;
                }
                if r.start >= at + len || at + len > END {
                    break;
                }
                at = r.end.next_multiple_of(PAGE_SIZE);
            }
            if !fits(at) {
                return None;
            }
            at
        };
        sh.arena(cx).claim(at, len);
        Some(at)
    }

    /// The highest free `len` bytes below `top` and above the first 64 KiB.
    fn low_gap(mem: &GuestMemory, len: u64, top: u64) -> Option<u64> {
        let mut end = top & !(PAGE_SIZE - 1);
        for r in mem.regions().iter().rev() {
            if r.start >= end {
                continue;
            }
            if r.end < end && end - r.end >= len {
                return Some(end - len);
            }
            end = end.min(r.start);
        }
        (end >= 0x1_0000 + len).then(|| end - len)
    }

    /// `munmap(addr, len)`.
    fn sys_munmap(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        addr: u64,
        len: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if len == 0 {
            return err(Errno::EINVAL);
        }
        // As Linux's `do_vmi_munmap`: an address off a page boundary or past
        // the address space, and a length that reaches past its end (or
        // wraps when rounded up to a page), are EINVAL.
        let top = Self::task_size(mem);
        if !addr.is_multiple_of(PAGE_SIZE) || addr > top || len > top - addr {
            return err(Errno::EINVAL);
        }
        let Some(len) = len.checked_next_multiple_of(PAGE_SIZE) else {
            return err(Errno::EINVAL);
        };
        let base = addr;
        // Write any writable shared file mapping back before the pages go away.
        // `sh` is held (dispatch_shared) → it takes `vfs` in the mandated order.
        let files = self.write_back(cx, (base, base + len), mem);
        // A munmap that would split mappings past `vm.max_map_count` is
        // refused with ENOMEM, as Linux: the range is still mapped, so it must
        // not go back to the arena below.
        if let Err(crate::vcpu::MemError::NoMemory(_)) = mem.unmap(base, len) {
            return err(Errno::ENOMEM);
        }
        // Unmapping a SysV shared-memory attachment detaches it, and a shared
        // file page nobody maps any more leaves the page cache.
        sh.ipc.unmapped(cx.cur.mm, base, len, mem);
        self.pc_gc(mem);
        if files {
            self.reap_orphans_locked(cx);
        }
        // Give the range back to the arena so it can be handed out again — a
        // guest that cycles mappings (a JS engine's JIT/heap blocks) would
        // otherwise exhaust the arena while most of it sat free.
        sh.arena(cx).free_range(base, len);
        0
    }

    /// `fsync`, `fdatasync`, and (`whole`) `syncfs`: what mappings stored in
    /// the file, or in any on its filesystem, is written to it, and then its
    /// disk committed, if it's on one of the VM's.
    fn sys_fsync(&self, cx: &ServiceCtx, fd: u64, whole: bool) -> i64 {
        let path = match cx.cur.fds.get(fd as i32) {
            // (`O_PATH`: no file to `fdget`.)
            None
            | Some(
                Fd::File {
                    readable: false,
                    writable: false,
                    ..
                }
                | Fd::Dir { open: None, .. },
            ) => return err(Errno::EBADF),
            Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => path.clone(),
            // What has no `fsync` operation; its filesystem has a sync.
            Some(
                Fd::PipeRead(..)
                | Fd::PipeWrite(..)
                | Fd::Socket { .. }
                | Fd::Eventfd(..)
                | Fd::Epoll(..)
                | Fd::Timerfd(..)
                | Fd::Signalfd(..)
                | Fd::Pidfd(..)
                | Fd::Inotify(..),
            ) if !whole => return err(Errno::EINVAL),
            Some(_) => return 0,
        };
        let mut vfs = self.vfs_for(cx);
        if whole {
            if let Some(a) = vfs.stat_open(&path) {
                self.write_back_all_stores(&mut vfs, Some(a.dev));
            }
        } else {
            self.write_back_stores(&mut vfs, &path, 0, u64::MAX);
        }
        // An ext4 session stages filesystem metadata as well as file
        // contents. Flush the whole volume for any file on that disk.
        #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
        if let Some(Err(e)) = vfs.with_qcow2(&path.get(), crate::fs::FsToolMount::sync) {
            return io_errno(&e);
        }
        0
    }

    /// `sync_file_range(fd, offset, nbytes, flags)` starts, or waits for, the
    /// writeback of a file's pages and promises nothing of what a crash
    /// leaves (no metadata, no journal commit, no flush of the disk's cache:
    /// `fs/sync.c`). So what mappings stored in the range is written to the
    /// file, and nothing is committed: that reaches the disk with the next
    /// fsync, sync or unmount. dpkg calls it on every file it unpacks, as a
    /// hint, and a commit of the whole volume for each is what an ext4 disk
    /// spent most of an `apt-get install` on.
    fn sys_sync_file_range(&self, cx: &ServiceCtx, fd: u64, off: i64, len: i64, flags: u64) -> i64 {
        const WRITE: u64 = 2;
        let Some(f) = cx.cur.fds.get(fd as i32) else {
            return err(Errno::EBADF);
        };
        let end = off.checked_add(len);
        if flags & !7 != 0 || off < 0 || len < 0 || end.is_none() {
            return err(Errno::EINVAL);
        }
        let end = end.filter(|_| len > 0).map_or(u64::MAX, |e| e as u64);
        match f {
            Fd::File {
                readable: false,
                writable: false,
                ..
            }
            | Fd::Dir { open: None, .. } => err(Errno::EBADF),
            Fd::File { path, .. } => {
                if flags & WRITE != 0 {
                    self.write_back_stores(&mut self.vfs_for(cx), path, off as u64, end);
                }
                0
            }
            Fd::Dir { .. } | Fd::Stdin | Fd::Stdout | Fd::Stderr => 0,
            _ => err(Errno::ESPIPE),
        }
    }

    /// `msync(addr, len, flags)` — flush a writable shared file mapping to its
    /// file without unmapping it.
    fn sys_msync(
        &self,
        vfs: &mut MountTable,
        addr: u64,
        len: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const MS_ASYNC: u64 = 1;
        const MS_INVALIDATE: u64 = 2;
        const MS_SYNC: u64 = 4;
        // Reject unknown flag bits, and MS_SYNC|MS_ASYNC together — the two are
        // mutually exclusive (one requests a blocking flush, the other a lazy
        // one), exactly as the kernel validates before touching the mapping.
        if flags & !(MS_ASYNC | MS_INVALIDATE | MS_SYNC) != 0
            || (flags & MS_SYNC != 0 && flags & MS_ASYNC != 0)
        {
            return err(Errno::EINVAL);
        }
        // A range that wraps is ENOMEM, as on Linux (`end < start`).
        let Some(len) = len
            .checked_next_multiple_of(PAGE_SIZE)
            .filter(|len| addr.checked_add(*len).is_some())
        else {
            return err(Errno::ENOMEM);
        };
        // msync flushes but keeps the mapping.
        let start = addr - addr % PAGE_SIZE;
        let end = start.saturating_add(len.max(PAGE_SIZE));
        self.write_back_maps(vfs, &mem.file_maps_in(start, end));
        0
    }

    /// `mprotect(addr, len, prot)`.
    #[allow(clippy::unused_self)]
    fn sys_mprotect(&self, addr: u64, len: u64, prot: u64, mem: &mut GuestMemory) -> i64 {
        // As Linux's `do_mprotect_pkey`: an address off a page boundary is
        // EINVAL, no length is nothing to do, and a range that ends before
        // it starts (it wraps, the length rounded up to a page) is ENOMEM.
        if !addr.is_multiple_of(PAGE_SIZE) {
            return err(Errno::EINVAL);
        }
        if len == 0 {
            return 0;
        }
        let Some(len) = len
            .checked_next_multiple_of(PAGE_SIZE)
            .filter(|len| addr.checked_add(*len).is_some())
        else {
            return err(Errno::ENOMEM);
        };
        if prot & 2 != 0 && mem.write_forbidden(addr, len) {
            return err(Errno::EACCES);
        }
        match mem.protect(addr, len, Prot((prot as u8) & 0x7)) {
            Ok(()) => 0,
            Err(_) => err(Errno::ENOMEM),
        }
    }

    // ---- misc -------------------------------------------------------------

    /// `getrandom(buf, len, flags)`.
    #[allow(clippy::unused_self)]
    ///
    /// The flags are validated (`GRND_NONBLOCK`, `GRND_RANDOM`,
    /// `GRND_INSECURE`; `RANDOM` with `INSECURE` is `EINVAL`); the pool is
    /// always "initialized", so none of them changes the output. The bytes
    /// are the host's ([`crate::entropy`]): guests make keys with them.
    fn sys_getrandom(&self, buf: u64, len: u64, flags: u64, mem: &mut GuestMemory) -> i64 {
        const GRND_NONBLOCK: u64 = 1;
        const GRND_RANDOM: u64 = 2;
        const GRND_INSECURE: u64 = 4;
        if flags & !(GRND_NONBLOCK | GRND_RANDOM | GRND_INSECURE) != 0
            || flags & (GRND_RANDOM | GRND_INSECURE) == GRND_RANDOM | GRND_INSECURE
        {
            return err(Errno::EINVAL);
        }
        // At most 32 MiB - 1 a call, as Linux returned for years (now
        // MAX_RW_COUNT, less at a signal: a caller of more than 256 bytes
        // loops either way), made and copied a piece at a time as
        // `get_random_bytes_user` (drivers/char/random.c) does a block at a
        // time: what was written before a page that can't be is the count,
        // EFAULT with nothing written or a buffer outside the address space
        // (`import_ubuf`). The whole of it was made in host memory first,
        // and a fault part-way was EFAULT.
        let len = len.min((1 << 25) - 1) as usize;
        if !uio::access_ok(mem, buf, len as u64) {
            return err(Errno::EFAULT);
        }
        let (mut small, mut large) = ([0u8; 256], Vec::new());
        let piece: &mut [u8] = if len <= small.len() {
            &mut small
        } else {
            large.resize(len.min(uio::PIECE), 0);
            &mut large
        };
        let mut done = 0;
        while done < len {
            let n = (len - done).min(piece.len());
            crate::entropy::fill(&mut piece[..n]);
            let at = buf + done as u64;
            if mem.write(at, &piece[..n]).is_ok() {
                done += n;
                continue;
            }
            // Up to the page that can't be written.
            let mut m = 0;
            while m < n {
                let to = at + m as u64;
                let step = ((PAGE_SIZE - to % PAGE_SIZE) as usize).min(n - m);
                if mem.write(to, &piece[m..m + step]).is_err() {
                    break;
                }
                m += step;
            }
            done += m;
            break;
        }
        if done == 0 && len != 0 {
            return err(Errno::EFAULT);
        }
        done as i64
    }

    /// `uname(buf)`.
    fn sys_uname(&self, sh: &mut Shared, cx: &ServiceCtx, buf: u64, mem: &mut GuestMemory) -> i64 {
        const FIELD: usize = 65;
        let mut data = [0u8; FIELD * 6];
        let names = sh.uts(cx.cur.ns.uts).clone();
        // `PER_LINUX32` (`linux32`, `setarch i686`) reports the 32-bit
        // machine (`override_architecture`, `COMPAT_UTS_MACHINE`): i686, or
        // armv8l on arm64. Linux goes by the personality alone, not by
        // whether the program is a 32-bit one.
        let machine: &[u8] = match self.arch {
            _ if cx.cur.personality & 0xff != PER_LINUX32 => self.arch.as_str().as_bytes(),
            Arch::X86_64 => b"i686",
            Arch::Aarch64 => b"armv8l",
        };
        let fields: [&[u8]; 6] = [
            b"Linux",
            names.hostname.as_bytes(),
            b"6.1.0-nixvm",
            b"#1 nixvm",
            machine,
            names.domainname.as_bytes(),
        ];
        for (i, f) in fields.iter().enumerate() {
            let n = f.len().min(FIELD - 1);
            data[i * FIELD..i * FIELD + n].copy_from_slice(&f[..n]);
        }
        match mem.write(buf, &data) {
            Ok(()) => 0,
            Err(_) => err(Errno::EFAULT),
        }
    }

    /// Syscalls the guest attempted that nixvm does not implement yet. Returns a
    /// snapshot (the counts live behind the kernel lock); called after the run.
    #[must_use]
    pub fn unsupported(&self) -> BTreeMap<u64, u64> {
        self.shared.lock().unwrap().unsupported.clone()
    }

    /// Subcommands of known syscalls that fell through every handler (see
    /// `Kernel::unsupported_sub`): `(syscall name, subcommand) -> count`.
    #[must_use]
    pub fn unsupported_subcommands(&self) -> BTreeMap<(&'static str, u64), u64> {
        self.unsupported_sub.lock().unwrap().clone()
    }

    /// Record that `syscall` was asked for subcommand `sub` (an ioctl request,
    /// fcntl/prctl command, sockopt `level << 32 | name`, …) that no handler
    /// recognizes. Safe to call with any other lock held (leaf lock).
    pub(super) fn note_unsupported(&self, syscall: &'static str, sub: u64) {
        *self
            .unsupported_sub
            .lock()
            .unwrap()
            .entry((syscall, sub))
            .or_default() += 1;
    }
}

/// Terminal-attribute ioctls forwarded to the host tty: `TCGETS`/`TCSETS`(`W`/
/// `F`) and `TIOCGWINSZ`/`TIOCSWINSZ`. Job-control ioctls (`TIOC[GS]PGRP`,
/// `TIOCSCTTY`) are deliberately excluded — forwarding them would drive the
/// *host's* terminal session with guest pids.
fn is_tty_ioctl(req: u32) -> bool {
    matches!(req, 0x5401 | 0x5402 | 0x5403 | 0x5404 | 0x5413 | 0x5414)
}

/// Forward a terminal ioctl to the host tty backing guest fd `host_fd` (0/1/2).
/// Guest and host are both x86-64 Linux, so `struct termios` (36 bytes) and
/// `struct winsize` (8 bytes) are byte-identical — copy the fixed-size struct
/// across. A host failure (notably `ENOTTY` when stdio is a pipe) maps straight
/// back to the guest as that negative errno, keeping `isatty()` honest.
#[cfg(all(any(unix, nixvm_linux), not(target_arch = "wasm32")))]
fn host_tty_ioctl(host_fd: i32, req: u32, arg: u64, mem: &mut GuestMemory) -> i64 {
    let (size, write) = match req {
        0x5401 => (36usize, false),    // TCGETS
        0x5402..=0x5404 => (36, true), // TCSETS/TCSETSW/TCSETSF
        0x5413 => (8, false),          // TIOCGWINSZ
        _ => (8, true),                // TIOCSWINSZ
    };
    let mut buf = if write {
        match mem.read_vec(arg, size) {
            Ok(b) => b,
            Err(_) => return err(Errno::EFAULT),
        }
    } else {
        vec![0u8; size]
    };
    if let Err(e) = host_ioctl(host_fd, req, &mut buf) {
        return -i64::from(e.raw_os_error().unwrap_or(25));
    }
    if !write && mem.write(arg, &buf).is_err() {
        return err(Errno::EFAULT);
    }
    0
}

/// Request `req` on a file whose filesystem answers its own ioctls
/// ([`crate::fs::IoctlHandler`]): its buffer (`_IOC_SIZE(req)` bytes at
/// `arg`) handed over, the reply copied back. `None` when the filesystem
/// doesn't know the request (`ENOTTY`): the kernel's generic answers apply.
fn fs_ioctl(
    handler: &dyn crate::fs::IoctlHandler,
    req: u32,
    arg: u64,
    mem: &mut GuestMemory,
) -> Option<i64> {
    const ENOTTY: i32 = 25;
    let size = ((req >> 16) & 0x3fff) as usize;
    let Ok(input) = mem.read_vec(arg, size) else {
        return Some(err(Errno::EFAULT));
    };
    Some(match handler.ioctl(req, &input) {
        Ok(reply) => {
            let n = reply.len().min(size);
            if mem.write(arg, &reply[..n]).is_ok() {
                0
            } else {
                err(Errno::EFAULT)
            }
        }
        Err(ENOTTY) => return None,
        Err(e) => -i64::from(e),
    })
}

/// `ioctl(fd, req, buf)` on the host, where `buf` is exactly the bytes the
/// request reads or writes: through `oscall` on Linux (a raw system call, libc
/// or not) and macOS, libc's `ioctl` on the other unixes.
#[cfg(all(any(unix, nixvm_linux), not(target_arch = "wasm32")))]
fn host_ioctl(fd: i32, req: u32, buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(any(target_os = "linux", nixvm_linux, target_os = "macos"))]
    {
        // SAFETY: `fd` is one of this process's own std streams, open for the
        // call; `buf` is exactly the bytes the request reads or writes.
        let fd = unsafe { oscall::BorrowedHandle::borrow_raw(fd) };
        // SAFETY: as above.
        unsafe { oscall::io::unix::ioctl(fd, req.into(), buf.as_mut_ptr().cast()) }?;
        Ok(())
    }
    #[cfg(not(any(target_os = "linux", nixvm_linux, target_os = "macos")))]
    {
        use core::ffi::{c_ulong, c_void};
        // Variadic to match the C prototype.
        unsafe extern "C" {
            fn ioctl(fd: i32, request: c_ulong, ...) -> i32;
        }
        // SAFETY: as above.
        let r = unsafe { ioctl(fd, c_ulong::from(req), buf.as_mut_ptr().cast::<c_void>()) };
        if r < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
}

/// No host tty to forward to (wasm / non-unix): every terminal ioctl is ENOTTY.
#[cfg(not(all(any(unix, nixvm_linux), not(target_arch = "wasm32"))))]
fn host_tty_ioctl(_host_fd: i32, _req: u32, _arg: u64, _mem: &mut GuestMemory) -> i64 {
    err(Errno::ENOTTY)
}

impl Kernel {
    /// `alarm(seconds)` — arm a one-shot `ITIMER_REAL` that posts `SIGALRM` after
    /// `seconds`, returning the whole seconds left on any previous alarm (0 if
    /// none). `alarm(0)` cancels.
    #[allow(clippy::unused_self)]
    fn sys_alarm(&self, cx: &mut ServiceCtx, seconds: u64) -> i64 {
        let now = poll::now_ns();
        let remaining = cx
            .cur
            .alarm_deadline
            .map_or(0, |dl| dl.saturating_sub(now).div_ceil(1_000_000_000));
        cx.cur.alarm_interval_ns = 0;
        cx.cur.alarm_deadline = if seconds == 0 {
            None
        } else {
            Some(now + u128::from(seconds) * 1_000_000_000)
        };
        i64::try_from(remaining).unwrap_or(i64::MAX)
    }

    /// `setitimer(which, new, old)`, as Linux's: `ITIMER_REAL` posts
    /// `SIGALRM` after wall time, `ITIMER_VIRTUAL` (`SIGVTALRM`) and
    /// `ITIMER_PROF` (`SIGPROF`) after the process's CPU time (see
    /// [`cputimer`]). `struct itimerval` is two `timeval`s, `it_interval`
    /// then `it_value`, each `{ i64 tv_sec; i64 tv_usec }`; a null `new`
    /// disarms the timer, as Linux still allows.
    #[allow(clippy::unused_self)]
    fn sys_setitimer(
        &self,
        cx: &mut ServiceCtx,
        which: u64,
        new: u64,
        old: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let set = if new == 0 {
            cputimer::Setting::default()
        } else {
            let Ok(raw) = mem.read_vec(new, 32) else {
                return err(Errno::EFAULT);
            };
            let word = |o: usize| i64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
            let tv = |o: usize| {
                let (sec, usec) = (word(o), word(o + 8));
                (sec >= 0 && (0..1_000_000).contains(&usec)).then(|| {
                    (sec as u64)
                        .saturating_mul(1_000_000_000)
                        .saturating_add(usec as u64 * 1_000)
                })
            };
            let (Some(interval), Some(value)) = (tv(0), tv(16)) else {
                return err(Errno::EINVAL);
            };
            cputimer::Setting { value, interval }
        };
        let was = match which {
            ITIMER_REAL => {
                let now = poll::now_ns();
                let was = Self::real_itimer(cx, now);
                cx.cur.alarm_deadline = (set.value != 0).then(|| now + u128::from(set.value));
                cx.cur.alarm_interval_ns = if set.value == 0 {
                    0
                } else {
                    u128::from(set.interval)
                };
                was
            }
            ITIMER_VIRTUAL | ITIMER_PROF => {
                let now = u64::try_from(process_cpu_ns(cx)).unwrap_or(u64::MAX);
                cx.cur
                    .rlimits
                    .cpu_timers()
                    .set_itimer(which as usize - 1, now, set)
            }
            _ => return err(Errno::EINVAL),
        };
        if old != 0 && mem.write(old, &itimerval_bytes(was)).is_err() {
            return err(Errno::EFAULT);
        }
        0
    }

    /// `ITIMER_REAL`'s setting at `now`: the time left (at least a
    /// microsecond while armed, as Linux's `itimer_get_remtime`) and the
    /// interval.
    fn real_itimer(cx: &ServiceCtx, now: u128) -> cputimer::Setting {
        let ns = |v: u128| u64::try_from(v).unwrap_or(u64::MAX);
        match cx.cur.alarm_deadline {
            Some(dl) => cputimer::Setting {
                value: ns(dl.saturating_sub(now).max(1_000)),
                interval: ns(cx.cur.alarm_interval_ns),
            },
            None => cputimer::Setting::default(),
        }
    }

    /// `getitimer(which, curr)` — write the current timer to `curr`.
    #[allow(clippy::unused_self)]
    fn sys_getitimer(&self, cx: &ServiceCtx, which: u64, curr: u64, mem: &mut GuestMemory) -> i64 {
        let now = match which {
            ITIMER_REAL => Self::real_itimer(cx, poll::now_ns()),
            ITIMER_VIRTUAL | ITIMER_PROF => {
                let now = u64::try_from(process_cpu_ns(cx)).unwrap_or(u64::MAX);
                cx.cur
                    .rlimits
                    .cpu_timers()
                    .get_itimer(which as usize - 1, now)
            }
            _ => return err(Errno::EINVAL),
        };
        if mem.write(curr, &itimerval_bytes(now)).is_err() {
            return err(Errno::EFAULT);
        }
        0
    }

    /// `nanosleep`/`clock_nanosleep` — genuinely suspend the caller until the
    /// deadline, using the scheduler's timed wait ([`ProcInfo::wake_deadline`]),
    /// instead of returning instantly. The absolute wall-clock deadline is seeded
    /// on the first entry and reused on every re-trap (the guest PC never advanced
    /// past the syscall), so a relative sleep converges instead of resetting.
    ///
    /// `clock_id`/`flags` come from `clock_nanosleep`; plain `nanosleep` passes
    /// `CLOCK_MONOTONIC` and a relative interval (`flags == 0`). `TIMER_ABSTIME`
    /// targets an absolute time in `clock_id`'s domain. The clock is checked as
    /// Linux checks it (see [`time::Clock`]), and a CPU clock's sleep waits for
    /// its CPU time ([`Self::cpu_nanosleep`]). A caught signal interrupts the
    /// sleep with `-EINTR`, writing the time remaining to `rem` (relative sleeps
    /// only), exactly as Linux does.
    #[allow(clippy::too_many_arguments)]
    fn sys_nanosleep(
        &self,
        sh: &Shared,
        cx: &mut ServiceCtx,
        clock_id: u64,
        flags: u64,
        req: u64,
        rem: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const TIMER_ABSTIME: u64 = 1;
        let abstime = flags & TIMER_ABSTIME != 0;
        let clock = match Self::clock_for(clock_id, false) {
            Ok(c) => c,
            Err(e) => return err(e),
        };
        if cx.cur.wake_deadline.is_none() && cx.cur.cpu_sleep.is_none() {
            let Ok((sec, nsec)) = mem.read_u64_pair(req) else {
                return err(Errno::EFAULT);
            };
            if nsec >= 1_000_000_000 || (sec as i64) < 0 {
                return err(Errno::EINVAL);
            }
            if clock.is_alarm() {
                if flags & !TIMER_ABSTIME != 0 {
                    return err(Errno::EINVAL);
                }
                if !Self::may_wake_alarm(cx) {
                    return err(Errno::EPERM);
                }
            }
        }
        if let Some(c) = clock.cpu() {
            return self.cpu_nanosleep(sh, cx, c, abstime, req, rem, mem);
        }

        // Seed the absolute wall-clock deadline once; re-traps reuse it.
        let deadline = if let Some(dl) = cx.cur.wake_deadline {
            dl
        } else {
            let Ok((sec, nsec)) = mem.read_u64_pair(req) else {
                return err(Errno::EFAULT);
            };
            if nsec >= 1_000_000_000 || (sec as i64) < 0 {
                return err(Errno::EINVAL);
            }
            let want = u128::from(sec) * 1_000_000_000 + u128::from(nsec);
            let now_wall = poll::now_ns();
            let dl = if abstime {
                // `want` is an absolute time on `clock_id`; convert to how long
                // remains, then to a wall-clock deadline the scheduler tracks.
                let clock_now = self.guest_clock(clock, cx).unwrap_or_default().as_nanos();
                if want <= clock_now {
                    return 0; // the absolute deadline already passed
                }
                now_wall + (want - clock_now)
            } else {
                now_wall + want
            };
            cx.cur.wake_deadline = Some(dl);
            dl
        };

        let now = poll::now_ns();
        if now >= deadline {
            cx.cur.wake_deadline = None;
            if !abstime && rem != 0 {
                let _ = mem.write(rem, &[0u8; 16]); // slept the full interval
            }
            return 0;
        }
        // A traced task's sleep ends for any signal, as Linux's does
        // (`do_nanosleep`): with `-ERESTART_RESTARTBLOCK` and the time left
        // in `rem`, for `restart_syscall` to sleep on to the same deadline
        // unless a handler runs (an absolute sleep: `-ERESTARTNOHAND`, and
        // the call itself restarts).
        if self.ptrace_sleep_interrupted(cx) {
            cx.cur.wake_deadline = None;
            if abstime {
                return -signal::ERESTARTNOHAND;
            }
            if rem != 0 {
                let left = deadline - now;
                let mut b = [0u8; 16];
                b[0..8].copy_from_slice(&((left / 1_000_000_000) as u64).to_le_bytes());
                b[8..16].copy_from_slice(&((left % 1_000_000_000) as u64).to_le_bytes());
                if mem.write(rem, &b).is_err() {
                    return err(Errno::EFAULT);
                }
            }
            cx.cur.restart_block = Some(signal::RestartBlock {
                deadline,
                call: None,
            });
            return -signal::ERESTART_RESTARTBLOCK;
        }
        // A caught signal cuts the sleep short: report the remaining time (a
        // relative sleep only) and fail with EINTR. Handled here (not by the
        // generic block-interrupt path) so `rem` is written correctly.
        if self.first_handled_signal(cx).is_some() {
            cx.cur.wake_deadline = None;
            if !abstime && rem != 0 {
                let left = deadline - now;
                let mut b = [0u8; 16];
                b[0..8].copy_from_slice(&((left / 1_000_000_000) as u64).to_le_bytes());
                b[8..16].copy_from_slice(&((left % 1_000_000_000) as u64).to_le_bytes());
                let _ = mem.write(rem, &b);
            }
            return err(Errno::EINTR);
        }
        // Not there yet, no signal: park until the deadline (or an earlier wake).
        // Not auto-restarted on SA_RESTART — Linux uses a restart-block that
        // re-computes the remaining time; we report EINTR instead.
        cx.block = true;
        cx.restartable = false;
        0
    }

    /// `clock_nanosleep` on CPU clock `c`, as Linux's `posix_cpu_nsleep`:
    /// never on the caller's own thread clock (`EINVAL`), and only on a clock
    /// of someone there is (`EINVAL`). It waits until that clock reaches the
    /// time asked for, looking again at most every few milliseconds (CPU time
    /// has no wake-up of its own here) — for ever, if nothing runs on it, as
    /// on Linux. If the task goes, so does the timer, and the sleep ends.
    #[allow(clippy::too_many_arguments)]
    fn cpu_nanosleep(
        &self,
        sh: &Shared,
        cx: &mut ServiceCtx,
        c: time::CpuClock,
        abstime: bool,
        req: u64,
        rem: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        /// How often a CPU-clock sleep looks at the clock again.
        const POLL_NS: u128 = 5_000_000;
        if c.thread && (c.pid == 0 || c.pid == self.visible_pid(cx, cx.cur.pid)) {
            return err(Errno::EINVAL);
        }
        let asleep = cx.cur.cpu_sleep.is_some();
        let now = self
            .cpu_clock_of(sh, cx, c, false)
            .ok()
            .and_then(|of| Self::cpu_time_of(sh, cx, of));
        let Some(now) = now else {
            // Gone while we slept: its timer went with it.
            cx.cur.cpu_sleep = None;
            cx.cur.wake_deadline = None;
            return if asleep { 0 } else { err(Errno::EINVAL) };
        };
        let target = if let Some(t) = cx.cur.cpu_sleep {
            t
        } else {
            let Ok((sec, nsec)) = mem.read_u64_pair(req) else {
                return err(Errno::EFAULT);
            };
            let want = u128::from(sec) * 1_000_000_000 + u128::from(nsec);
            let t = if abstime { want } else { now + want };
            cx.cur.cpu_sleep = Some(t);
            t
        };
        if now >= target {
            cx.cur.cpu_sleep = None;
            cx.cur.wake_deadline = None;
            return 0;
        }
        if self.first_handled_signal(cx).is_some() {
            cx.cur.cpu_sleep = None;
            cx.cur.wake_deadline = None;
            if !abstime && rem != 0 {
                let left = target - now;
                let mut b = [0u8; 16];
                b[0..8].copy_from_slice(&((left / 1_000_000_000) as u64).to_le_bytes());
                b[8..16].copy_from_slice(&((left % 1_000_000_000) as u64).to_le_bytes());
                let _ = mem.write(rem, &b);
            }
            return err(Errno::EINTR);
        }
        cx.cur.wake_deadline = Some(poll::now_ns() + (target - now).min(POLL_NS));
        cx.block = true;
        cx.restartable = false;
        0
    }
}

/// CPU time (ns) of `cx`'s whole thread group: its threads', the exited ones'
/// included, as Linux's `thread_group_cputime` sums it. Shared by
/// `clock_gettime(CLOCK_PROCESS_CPUTIME_ID)`, `getrusage`, `times` and the
/// process CPU timers, so all agree.
fn process_cpu_ns(cx: &ServiceCtx) -> u128 {
    cx.cur.rlimits.cpu_ns()
}

const ITIMER_REAL: u64 = 0;
const ITIMER_VIRTUAL: u64 = 1;
const ITIMER_PROF: u64 = 2;

/// A `struct itimerval` (`it_interval`, then `it_value`, each a 64-bit
/// `timeval`) holding `s`, its nanoseconds cut to microseconds.
fn itimerval_bytes(s: cputimer::Setting) -> [u8; 32] {
    let mut b = [0u8; 32];
    for (off, ns) in [(0, s.interval), (16, s.value)] {
        b[off..off + 8].copy_from_slice(&((ns / 1_000_000_000) as i64).to_le_bytes());
        b[off + 8..off + 16].copy_from_slice(&((ns % 1_000_000_000 / 1_000) as i64).to_le_bytes());
    }
    b
}

/// Fire every real-time timer of `info` due at `now`: `ITIMER_REAL` and the
/// POSIX timers (see [`ptimer::fire_ptimers`]).
fn fire_timers_if_due(info: &mut ProcInfo, now: u128) {
    fire_alarm_if_due(info, now);
    if !info.ptimers.is_empty() {
        ptimer::fire_ptimers(info, now);
    }
}

/// Post `SIGALRM` to `info` if its `ITIMER_REAL` deadline has passed at `now`
/// (wall ns), re-arming a periodic timer or disarming a one-shot. Un-parks the
/// task so a blocking syscall wakes to take the signal. Returns whether it fired.
fn fire_alarm_if_due(info: &mut ProcInfo, now: u128) -> bool {
    let Some(dl) = info.alarm_deadline else {
        return false;
    };
    if now < dl {
        return false;
    }
    if info.raise(SIGALRM) {
        info.parked = false;
    }
    info.alarm_deadline = if info.alarm_interval_ns > 0 {
        // Advance past any deadlines missed while descheduled (no signal coalescing
        // beyond one pending bit, as on Linux).
        let mut next = dl + info.alarm_interval_ns;
        while next <= now {
            next += info.alarm_interval_ns;
        }
        Some(next)
    } else {
        None
    };
    true
}

/// Build a `struct rusage` (144 bytes) whose `ru_utime` carries `cpu_ns` of CPU
/// time (seconds + microseconds); every other counter is zero. Shared by
/// `getrusage` and `wait4`/`waitid` (the child-usage argument).
fn rusage_bytes(cpu_ns: u128) -> [u8; 144] {
    let mut ru = [0u8; 144];
    // ru_utime: struct timeval { i64 tv_sec; i64 tv_usec } at offset 0.
    ru[0..8].copy_from_slice(&((cpu_ns / 1_000_000_000) as i64).to_le_bytes());
    ru[8..16].copy_from_slice(&((cpu_ns % 1_000_000_000 / 1_000) as i64).to_le_bytes());
    ru
}

/// A task serial number never used before ([`ProcInfo::serial`]).
fn next_task_serial() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Encode an errno as a negative syscall return.
const fn err(e: Errno) -> i64 {
    -(e.0 as i64)
}

/// The [`xattr::XattrTarget`] of a non-`at` xattr syscall: the `f*` forms name
/// a descriptor, the `l*` forms a path whose final symlink is not followed.
fn xattr_target(sys: Sysno, arg0: u64) -> xattr::XattrTarget {
    match sys {
        Sysno::Fgetxattr | Sysno::Fsetxattr | Sysno::Flistxattr | Sysno::Fremovexattr => {
            xattr::XattrTarget::Fd(arg0 as i32)
        }
        Sysno::Lgetxattr | Sysno::Lsetxattr | Sysno::Llistxattr | Sysno::Lremovexattr => {
            xattr::XattrTarget::path(arg0, true)
        }
        _ => xattr::XattrTarget::path(arg0, false),
    }
}

/// `migrate_pages`'s target check: `pid` (0 = self) must exist.
fn attrs_check_pid(sh: &Shared, cx: &ServiceCtx, pid: u64) -> Result<(), i64> {
    let pid = pid as i32;
    if pid == 0 || pid == cx.cur.pid || sh.procs.iter().flatten().any(|p| p.info.pid == pid) {
        Ok(())
    } else {
        Err(err(Errno::ESRCH))
    }
}

/// A nodemask naming only node 0 (or nothing) — the one-node machine's
/// valid masks (`EINVAL` otherwise, `EFAULT` if unreadable).
fn attrs_nodes_ok(mem: &GuestMemory, ptr: u64, maxnode: u64) -> Result<(), i64> {
    if ptr == 0 || maxnode <= 1 {
        return Ok(());
    }
    let words = (maxnode - 1).div_ceil(64);
    for w in 0..words.min(1 << 14) {
        match mem.read_u64(ptr + w * 8) {
            Ok(v) if (w == 0 && v & !1 == 0) || v == 0 => {}
            Ok(_) => return Err(err(Errno::EINVAL)),
            Err(_) => return Err(err(Errno::EFAULT)),
        }
    }
    Ok(())
}

/// The parts of the ELF file whose head is `head` that loading it reads:
/// its program header table and the file range of every program header, as
/// `(offset, length)`. `None` if it isn't an ELF file (or its program
/// headers aren't in `head`).
fn elf_file_ranges(head: &[u8]) -> Option<Vec<(u64, u64)>> {
    let u16_at = |o: usize| Some(u16::from_le_bytes(head.get(o..o + 2)?.try_into().ok()?));
    let u32_at = |o: usize| Some(u32::from_le_bytes(head.get(o..o + 4)?.try_into().ok()?));
    let u64_at = |o: usize| Some(u64::from_le_bytes(head.get(o..o + 8)?.try_into().ok()?));
    if head.get(..4)? != b"\x7fELF" || head.get(5) != Some(&1) {
        return None;
    }
    // (program header table offset, entry size, count) and where a
    // program header keeps its file offset and size.
    let (phoff, phentsize, phnum, off_at, filesz_at, at) = match head.get(4)? {
        1 => (
            u64::from(u32_at(0x1c)?),
            u16_at(0x2a)?,
            u16_at(0x2c)?,
            4,
            16,
            4,
        ),
        2 => (u64_at(0x20)?, u16_at(0x36)?, u16_at(0x38)?, 8, 32, 8),
        _ => return None,
    };
    let (phentsize, phnum) = (usize::from(phentsize), usize::from(phnum));
    let table = usize::try_from(phoff).ok()?;
    let table_end = table.checked_add(phentsize.checked_mul(phnum)?)?;
    if phentsize < filesz_at + at || table_end > head.len() {
        return None;
    }
    let field = |o: usize| -> Option<u64> {
        if at == 4 {
            u32_at(o).map(u64::from)
        } else {
            u64_at(o)
        }
    };
    let mut ranges = vec![(phoff, (table_end - table) as u64)];
    for i in 0..phnum {
        let ph = table + i * phentsize;
        ranges.push((field(ph + off_at)?, field(ph + filesz_at)?));
    }
    Some(ranges)
}

/// The longest path a call takes, its NUL included.
const PATH_MAX: usize = 4096;

/// Read a NUL-terminated path string from guest memory. `None` if it can't be
/// read, or is too long: what the caller then returns, `EFAULT`, is made
/// `ENAMETOOLONG` by [`Kernel::dispatch_layers`].
fn read_path(mem: &GuestMemory, ptr: u64) -> Option<String> {
    let bytes = mem.read_cstr(ptr, PATH_MAX).ok()?;
    if bytes.len() == PATH_MAX {
        return None;
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// The longest one `execve` argument or environment string may be, its NUL
/// included (Linux's `MAX_ARG_STRLEN`, 32 pages).
const MAX_ARG_STRLEN: u64 = 32 * PAGE_SIZE;

/// The bytes `execve`'s strings and their pointers may take (Linux's
/// `bprm_stack_limits`): a quarter of the stack rlimit, at most 3/4 of the
/// default 8 MiB stack, at least `ARG_MAX` (32 pages).
fn exec_arg_limit(stack_rlimit: u64) -> u64 {
    const STK_LIM: u64 = 8 * 1024 * 1024;
    const ARG_MAX: u64 = 32 * PAGE_SIZE;
    (STK_LIM / 4 * 3).min(stack_rlimit / 4).max(ARG_MAX)
}

/// `execve`'s `argv` and `envp`, as raw bytes.
type ExecArgs = (Vec<Vec<u8>>, Vec<Vec<u8>>);

/// Read `execve`'s `argv` and `envp` as Linux's `do_execveat_common` does:
/// every string as raw bytes, each at most [`MAX_ARG_STRLEN`] long and all
/// of them (with `filename` and a pointer apiece) within [`exec_arg_limit`],
/// else `E2BIG`; an unreadable pointer or string is `EFAULT`. Arrays hold
/// `w`-byte pointers (4 for an i386 or ARM caller, `compat_sys_execve`); a
/// null array is empty. An empty `argv` gets an empty `argv[0]`, as on Linux.
fn read_exec_args(
    mem: &GuestMemory,
    filename: &[u8],
    argv_ptr: u64,
    envp_ptr: u64,
    w: u64,
    stack_rlimit: u64,
) -> Result<ExecArgs, Errno> {
    let limit = exec_arg_limit(stack_rlimit);
    // Linux counts both arrays, then fails with E2BIG if their pointers alone
    // fill the limit; stopping the count there gives the same answer without
    // walking (and holding) an arbitrarily long array.
    let max_ptrs = limit / 8;
    let argv = read_ptr_array(mem, argv_ptr, w, max_ptrs)?;
    let envp = read_ptr_array(mem, envp_ptr, w, max_ptrs - argv.len() as u64)?;
    let ptr_size = (argv.len().max(1) + envp.len()) as u64 * 8;
    if limit <= ptr_size {
        return Err(Errno::E2BIG);
    }
    let mut room = limit - ptr_size;
    room = room
        .checked_sub(filename.len() as u64 + 1)
        .ok_or(Errno::E2BIG)?;
    let envp = read_string_array(mem, &envp, &mut room)?;
    let mut argv = read_string_array(mem, &argv, &mut room)?;
    if argv.is_empty() {
        room.checked_sub(1).ok_or(Errno::E2BIG)?;
        argv.push(Vec::new());
    }
    Ok((argv, envp))
}

/// The pointers of a NULL-terminated array of `w`-byte pointers at `ptr`
/// (none for a null `ptr`): `EFAULT` if it can't be read, `E2BIG` past `max`.
fn read_ptr_array(mem: &GuestMemory, mut ptr: u64, w: u64, max: u64) -> Result<Vec<u64>, Errno> {
    let mut out = Vec::new();
    if ptr == 0 {
        return Ok(out);
    }
    loop {
        let p = if w == 4 {
            mem.read_u32(ptr).map(u64::from)
        } else {
            mem.read_u64(ptr)
        };
        match p {
            Err(_) => return Err(Errno::EFAULT),
            Ok(0) => return Ok(out),
            Ok(_) if out.len() as u64 >= max => return Err(Errno::E2BIG),
            Ok(p) => out.push(p),
        }
        ptr = ptr.checked_add(w).ok_or(Errno::EFAULT)?;
    }
}

/// Read the NUL-terminated strings at `ptrs` (argv/envp) as raw bytes,
/// charging each one's length and NUL to `room`: `E2BIG` for a string longer
/// than [`MAX_ARG_STRLEN`] or one that doesn't fit, `EFAULT` for one that
/// can't be read.
fn read_string_array(
    mem: &GuestMemory,
    ptrs: &[u64],
    room: &mut u64,
) -> Result<Vec<Vec<u8>>, Errno> {
    let mut out = Vec::with_capacity(ptrs.len());
    for &p in ptrs {
        let s = read_arg_string(mem, p)?;
        *room = room.checked_sub(s.len() as u64 + 1).ok_or(Errno::E2BIG)?;
        out.push(s);
    }
    Ok(out)
}

/// One `execve` string at `p`, without its NUL (Linux's `strnlen_user` with
/// `MAX_ARG_STRLEN`): read a page at a time, never past the page holding
/// the NUL.
fn read_arg_string(mem: &GuestMemory, p: u64) -> Result<Vec<u8>, Errno> {
    let mut out = Vec::new();
    let mut at = p;
    let mut buf = [0u8; PAGE_SIZE as usize];
    loop {
        // The rest of this page, or of the longest string allowed.
        let left = MAX_ARG_STRLEN - out.len() as u64;
        let n = (PAGE_SIZE - at % PAGE_SIZE).min(left) as usize;
        let chunk = &mut buf[..n];
        mem.read(at, chunk).map_err(|_| Errno::EFAULT)?;
        if let Some(nul) = chunk.iter().position(|&b| b == 0) {
            out.extend_from_slice(&chunk[..nul]);
            return Ok(out);
        }
        out.extend_from_slice(chunk);
        if out.len() as u64 >= MAX_ARG_STRLEN {
            // No NUL within MAX_ARG_STRLEN bytes: too long.
            return Err(Errno::E2BIG);
        }
        at = at.checked_add(n as u64).ok_or(Errno::EFAULT)?;
    }
}

/// The parent directory of an absolute path (`/` for a top-level entry).
fn parent_of(p: &str) -> &str {
    match p.rfind('/') {
        Some(0) | None => "/",
        Some(i) => &p[..i],
    }
}

fn page_down(v: u64) -> u64 {
    v - v % PAGE_SIZE
}

/// The process group of `p` — its explicit `pgid`, or its pid when unset.
/// The `termios2` requests newer glibc's `tcgetattr`/`tcsetattr` (so
/// `isatty`) use: `TCGETS2`, `TCSETS2`/`TCSETSW2`/`TCSETSF2`. Their struct
/// is `struct termios` plus `c_ispeed`/`c_ospeed`, so each is answered as
/// its plain request; `Some((plain request, whether it's the get))`.
fn termios2_request(req: u32) -> Option<(u32, bool)> {
    match req {
        0x802C_542A => Some((0x5401, true)),  // TCGETS2 → TCGETS
        0x402C_542B => Some((0x5402, false)), // TCSETS2 → TCSETS
        0x402C_542C => Some((0x5403, false)), // TCSETSW2 → TCSETSW
        0x402C_542D => Some((0x5404, false)), // TCSETSF2 → TCSETSF
        _ => None,
    }
}

/// Finish a `TCGETS2` answered as `TCGETS` at `arg`: the input and output
/// speeds after the `struct termios`, from its `CBAUD` bits.
fn put_termios2_speeds(arg: u64, mem: &mut GuestMemory) -> i64 {
    const CBAUD: u32 = 0o10017;
    let Ok(cflag) = mem.read_u32(arg + 8) else {
        return err(Errno::EFAULT);
    };
    let speed: u32 = match cflag & CBAUD {
        0o15 => 9600,
        0o16 => 19200,
        0o10001 => 57600,
        0o10002 => 115_200,
        0o10004 => 460_800,
        _ => 38400,
    };
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&speed.to_le_bytes());
    b[4..].copy_from_slice(&speed.to_le_bytes());
    if mem
        .write(arg.wrapping_add(pty::TERMIOS_LEN as u64), &b)
        .is_ok()
    {
        0
    } else {
        err(Errno::EFAULT)
    }
}

fn pgid_of(p: &ProcInfo) -> i32 {
    if p.pgid == 0 { p.pid } else { p.pgid }
}

/// The scheduling weight of a nice-0 task; `vruntime` accrues at `1×` here.
const NICE0_WEIGHT: u128 = 1024;

/// Scheduling weight for a `nice` value, on the standard CFS curve: each nice
/// level is worth ~1.25× the CPU, i.e. `weight = 1024 / 1.25^nice` (nice 0 →
/// 1024, so ~10% CPU per step). A step's `vruntime` grows by `cpu_delta *
/// NICE0_WEIGHT / nice_weight(nice)`, so a higher-`nice` (lower-weight) task's
/// vruntime climbs faster and the least-vruntime scheduler picks it less often —
/// the proportional-share behavior real Linux gives `nice`. Computed from the
/// documented 1.25-per-level rule (not copied from any table), cached once.
fn nice_weight(nice: i32) -> u128 {
    use std::sync::OnceLock;
    static W: OnceLock<[u128; 40]> = OnceLock::new();
    let table = W.get_or_init(|| {
        let mut t = [0u128; 40];
        for (i, w) in t.iter_mut().enumerate() {
            let n = i as i32 - 20; // index 0 → nice -20 … index 39 → nice 19
            *w = (1024.0 / 1.25f64.powi(n)).round().max(1.0) as u128;
        }
        t
    });
    table[(nice.clamp(-20, 19) + 20) as usize]
}

/// A fair task's scheduling weight: its nice value's, or for `SCHED_IDLE`
/// the 3 Linux gives it (`WEIGHT_IDLEPRIO`), so it runs only when little else
/// wants the CPU.
fn task_weight(p: &ProcInfo) -> u128 {
    if p.sched_policy == 5 {
        3
    } else {
        nice_weight(p.nice)
    }
}

/// Add one executed step's weighted virtual runtime to a task, given the raw CPU
/// nanoseconds it consumed. Shared by the serial and SMP accounting sites so the
/// two paths order their run queues identically.
fn charge_vruntime(p: &mut ProcInfo, cpu_delta_ns: u128) {
    if rt_priority(p).is_some() {
        return;
    }
    let weighted = cpu_delta_ns.saturating_mul(NICE0_WEIGHT) / task_weight(p);
    let scaled = weighted.saturating_mul(u128::from(p.cg_scale)) >> 16;
    p.vruntime = p.vruntime.saturating_add(scaled);
}

/// Join `argv` into the NUL-separated, NUL-terminated blob the kernel exposes
/// as `/proc/self/cmdline` (each argument followed by a `\0`).
fn cmdline_bytes(argv: &[impl AsRef<[u8]>]) -> Vec<u8> {
    let mut out = Vec::new();
    for a in argv {
        out.extend_from_slice(a.as_ref());
        out.push(0);
    }
    out
}

/// The name a program is run by (`bprm->filename`), as `execve` had it.
struct ExecName {
    /// The path as given, or `/dev/fd/N[/path]` for `execveat` from a
    /// descriptor: what a `#!` interpreter is handed, and `comm`'s source.
    filename: String,
    /// `comm` is the name of the file that runs (`execveat` of a
    /// descriptor's file; for a script, its interpreter's).
    comm_from_file: bool,
    /// `filename` names a close-on-exec descriptor, so it's gone in the new
    /// program and a script can't run (`BINPRM_FLAGS_PATH_INACCESSIBLE`).
    inaccessible: bool,
}

/// Derive the initial command name (`comm`) from an executable path: its final
/// path component, truncated to Linux's 15-byte `TASK_COMM_LEN - 1` limit.
fn comm_from_path(path: &str) -> String {
    let base = path.rsplit('/').next().unwrap_or(path);
    let n = base.len().min(15);
    String::from_utf8_lossy(&base.as_bytes()[..n]).into_owned()
}

/// Map a host `io::Error` to a negative guest errno.
fn io_errno(e: &io::Error) -> i64 {
    match e.raw_os_error() {
        Some(n) => -i64::from(n),
        None => err(Errno::EIO),
    }
}

/// Write `arch`'s `struct stat` for `attrs` at `addr`, or return `-EFAULT`.
fn write_stat_or_fault(mem: &mut GuestMemory, addr: u64, attrs: &Attrs, arch: Arch) -> i64 {
    let buf = stat::encode_stat(attrs, arch);
    if mem.write(addr, &buf).is_err() {
        err(Errno::EFAULT)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::TmpFs;

    /// A user (1000) execs `path`, `mode` and owned by root.
    fn exec_as_user(
        mode: u32,
        prep: impl FnOnce(&mut ServiceCtx),
    ) -> (ServiceCtx, crate::loader::AuxCreds) {
        use super::testutil::setup;
        let (k, _mem, _v, mut cx) = setup();
        let mut vfs = k.vfs_for(&cx);
        vfs.create("/prog", 0o755).unwrap();
        vfs.set_mode("/prog", mode).unwrap();
        vfs.set_owner("/prog", Some(0), Some(0)).unwrap();
        let user = Creds {
            ruid: 1000,
            euid: 1000,
            suid: 1000,
            fsuid: 1000,
            rgid: 1000,
            egid: 1000,
            sgid: 1000,
            fsgid: 1000,
        };
        cx.cur.creds = user;
        cx.cur.caps = caps::CapSets::none();
        cx.cur.dumpable = 0;
        prep(&mut cx);
        let aux = k.exec_credentials(&mut vfs, &mut cx, "/prog");
        drop(vfs);
        (cx, aux)
    }

    #[test]
    fn a_set_user_id_exec_is_secure_and_not_dumpable() {
        let (cx, aux) = exec_as_user(0o4755, |_| {});
        assert_eq!(cx.cur.creds.euid, 0);
        assert_eq!(
            aux,
            crate::loader::AuxCreds {
                uid: 1000,
                euid: 0,
                gid: 1000,
                egid: 1000,
                secure: true,
            }
        );
        assert_eq!(cx.cur.dumpable, 0);
    }

    #[test]
    fn an_ordinary_exec_is_not_secure_and_dumpable_again() {
        let (cx, aux) = exec_as_user(0o755, |_| {});
        assert_eq!(cx.cur.creds.euid, 1000);
        assert!(!aux.secure);
        assert_eq!((aux.uid, aux.euid), (1000, 1000));
        assert_eq!(cx.cur.dumpable, 1);
    }

    #[test]
    fn an_unreadable_program_is_not_dumpable() {
        let (cx, aux) = exec_as_user(0o711, |_| {});
        assert!(!aux.secure);
        assert_eq!(cx.cur.dumpable, 0);
    }

    #[test]
    fn an_unprivileged_tracer_keeps_a_set_user_id_exec_unprivileged() {
        let (cx, aux) = exec_as_user(0o4755, |cx| {
            cx.cur.ptrace = Some(Box::new(ptrace::PtraceState::new(7)));
        });
        assert_eq!(cx.cur.creds.euid, 1000);
        assert_eq!(cx.cur.creds.suid, 1000);
        assert_eq!(cx.cur.caps.permitted, 0);
        assert_eq!(aux.euid, 1000);
        // A tracer that could trace it anyway lets it gain.
        let (cx, _) = exec_as_user(0o4755, |cx| {
            let mut t = ptrace::PtraceState::new(7);
            t.ptracer_cap = true;
            cx.cur.ptrace = Some(Box::new(t));
        });
        assert_eq!(cx.cur.creds.euid, 0);
    }

    #[test]
    fn prlimit_on_another_process_needs_all_its_ids_or_cap_sys_resource() {
        use super::testutil::{BASE, call, e, setup};
        let (k, mut mem, mut v, mut cx) = setup();
        let ids = |u, g| Creds {
            ruid: 1000,
            euid: u,
            suid: u,
            fsuid: u,
            rgid: 1000,
            egid: g,
            sgid: g,
            fsgid: g,
        };
        for (pid, creds) in [(2, ids(0, 1000)), (3, ids(1000, 0)), (4, ids(1000, 1000))] {
            let info = ProcInfo {
                pid,
                tgid: pid,
                creds,
                ..ProcInfo::default()
            };
            k.shared
                .lock()
                .unwrap()
                .procs
                .push(Some(Process { vcpu: None, info }));
        }
        cx.cur.creds = ids(1000, 1000);
        cx.cur.caps = caps::CapSets::none();
        let get = |pid: u64| [pid, 7, 0, BASE, 0, 0];
        let mut call = |cx: &mut ServiceCtx, a| call(&k, cx, &mut mem, &mut v, Sysno::Prlimit64, a);
        // A set-user-ID root process the user started, and a set-group-ID one.
        assert_eq!(call(&mut cx, get(2)), e(Errno::EPERM));
        assert_eq!(call(&mut cx, get(3)), e(Errno::EPERM));
        assert_eq!(call(&mut cx, get(4)), 0);
        cx.cur.caps = caps::CapSets::full();
        assert_eq!(call(&mut cx, get(2)), 0);
    }

    #[test]
    fn dropping_root_makes_a_process_undumpable() {
        use super::testutil::{call, setup};
        let (k, mut mem, mut v, mut cx) = setup();
        cx.cur.dumpable = 1;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Setresuid,
                [1000, 1000, 1000, 0, 0, 0]
            ),
            0
        );
        assert_eq!(cx.cur.dumpable, 0);
        cx.cur.dumpable = 1;
        // Setting what it already has changes nothing.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Setuid,
                [1000, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(cx.cur.dumpable, 1);
    }

    #[test]
    fn no_new_privs_keeps_a_set_user_id_exec_unprivileged() {
        let (cx, aux) = exec_as_user(0o4755, |cx| cx.cur.no_new_privs = true);
        assert_eq!(cx.cur.creds.euid, 1000);
        assert_eq!(cx.cur.caps.permitted, 0);
        assert!(!aux.secure);
        assert_eq!(cx.cur.dumpable, 1);
    }

    #[test]
    fn elf_file_ranges_are_the_program_headers_and_what_they_cover() {
        // An ELF64 header and two program headers right after it.
        let mut elf = vec![0u8; 64 + 2 * 56];
        elf[..6].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1]);
        elf[0x20..0x28].copy_from_slice(&64u64.to_le_bytes());
        elf[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        elf[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes());
        for (i, (off, size)) in [(0u64, 0x1000u64), (0x30_0000, 0x2345)]
            .into_iter()
            .enumerate()
        {
            let ph = 64 + i * 56;
            elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
            elf[ph + 8..ph + 16].copy_from_slice(&off.to_le_bytes());
            elf[ph + 32..ph + 40].copy_from_slice(&size.to_le_bytes());
        }
        assert_eq!(
            elf_file_ranges(&elf),
            Some(vec![(64, 112), (0, 0x1000), (0x30_0000, 0x2345)])
        );
        // The same for ELF32: 32-bit fields, other places.
        let mut elf32 = vec![0u8; 52 + 32];
        elf32[..6].copy_from_slice(&[0x7f, b'E', b'L', b'F', 1, 1]);
        elf32[0x1c..0x20].copy_from_slice(&52u32.to_le_bytes());
        elf32[0x2a..0x2c].copy_from_slice(&32u16.to_le_bytes());
        elf32[0x2c..0x2e].copy_from_slice(&1u16.to_le_bytes());
        elf32[52 + 4..52 + 8].copy_from_slice(&0x2000u32.to_le_bytes());
        elf32[52 + 16..52 + 20].copy_from_slice(&0x300u32.to_le_bytes());
        assert_eq!(
            elf_file_ranges(&elf32),
            Some(vec![(52, 32), (0x2000, 0x300)])
        );
        // Not ELF, or program headers past what was read: read it all.
        assert_eq!(elf_file_ranges(b"#!/bin/sh\n"), None);
        assert_eq!(elf_file_ranges(&elf[..100]), None);
    }

    /// A no-op vcpu for the file/syscall unit tests.
    #[derive(Clone)]
    struct DummyVcpu;
    impl Vcpu for DummyVcpu {
        fn run(&mut self, _m: &mut GuestMemory) -> Result<Exit, VcpuError> {
            Ok(Exit::Halt)
        }
        fn syscall_nr(&self) -> u64 {
            0
        }
        fn syscall_args(&self) -> [u64; 6] {
            [0; 6]
        }
        fn set_syscall_ret(&mut self, _v: u64) {}
        fn reg(&self, _i: usize) -> u64 {
            0
        }
        fn set_reg(&mut self, _i: usize, _v: u64) {}
        fn pc(&self) -> u64 {
            0
        }
        fn set_pc(&mut self, _v: u64) {}
        fn sp(&self) -> u64 {
            0
        }
        fn set_sp(&mut self, _v: u64) {}
        fn set_tls(&mut self, _v: u64) {}
        fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
            Ok(Box::new(self.clone()))
        }
        fn reset(&mut self, _e: u64, _s: u64) {}
    }

    /// A vcpu that replays a fixed script of syscall numbers (one per `run`),
    /// then halts. Used to drive the scheduler (incl. the SMP path) without a
    /// real interpreter. A `fork` clone carries the remaining script, so a
    /// scripted `clone` syscall produces a child that finishes the rest.
    ///
    /// [`SPIN_IN_CHILD`] in the script is a compute-bound run with no
    /// quantum (a hardware vcpu's with `NIXVM_QUANTUM_MS=0`) in a fork child:
    /// it only ever ends when kicked. The parent skips it.
    #[derive(Clone)]
    struct ScriptVcpu {
        ops: VecDeque<u64>,
        cur_nr: u64,
        child: bool,
        kicked: Arc<std::sync::atomic::AtomicBool>,
    }
    /// See [`ScriptVcpu`].
    const SPIN_IN_CHILD: u64 = u64::MAX;
    /// In a [`ScriptVcpu`]'s script: from here on every run ends in a fault
    /// on [`FAULT_AT`], which the task may read: one the pager finds nothing
    /// wrong with, and resumes.
    const FAULT_FOR_GOOD: u64 = u64::MAX - 1;
    const FAULT_AT: u64 = 0x1_0000;
    impl ScriptVcpu {
        fn boxed(ops: impl IntoIterator<Item = u64>) -> Box<dyn Vcpu> {
            Box::new(Self {
                ops: ops.into_iter().collect(),
                cur_nr: 0,
                child: false,
                kicked: Arc::default(),
            })
        }
    }
    impl Vcpu for ScriptVcpu {
        fn run(&mut self, _m: &mut GuestMemory) -> Result<Exit, VcpuError> {
            if self.ops.front() == Some(&SPIN_IN_CHILD) {
                if self.child {
                    while !self.kicked.swap(false, Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                    return Ok(Exit::Interrupted);
                }
                self.ops.pop_front();
            }
            if self.ops.front() == Some(&FAULT_FOR_GOOD) {
                return Ok(Exit::MemFault {
                    addr: FAULT_AT,
                    write: false,
                });
            }
            match self.ops.pop_front() {
                Some(nr) => {
                    self.cur_nr = nr;
                    Ok(Exit::Syscall)
                }
                None => Ok(Exit::Halt),
            }
        }
        fn syscall_nr(&self) -> u64 {
            self.cur_nr
        }
        fn syscall_args(&self) -> [u64; 6] {
            [0; 6]
        }
        fn set_syscall_ret(&mut self, _v: u64) {}
        fn reg(&self, _i: usize) -> u64 {
            0
        }
        fn set_reg(&mut self, _i: usize, _v: u64) {}
        fn pc(&self) -> u64 {
            0
        }
        fn set_pc(&mut self, _v: u64) {}
        fn sp(&self) -> u64 {
            0
        }
        fn set_sp(&mut self, _v: u64) {}
        fn set_tls(&mut self, _v: u64) {}
        fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
            Ok(Box::new(Self {
                child: true,
                kicked: Arc::default(),
                ..self.clone()
            }))
        }
        fn reset(&mut self, _e: u64, _s: u64) {}
        fn kicker(&self) -> Option<crate::vcpu::Kick> {
            let kicked = Arc::clone(&self.kicked);
            Some(Arc::new(move || kicked.store(true, Ordering::SeqCst)))
        }
    }

    fn kernel_only() -> Kernel {
        let mut mounts = MountTable::new();
        mounts.mount("/", Box::new(TmpFs::new()));
        Kernel::new(Arch::Aarch64, mounts)
    }

    // aarch64 syscall numbers used by the scripted SMP tests.
    const NR_READ: u64 = 63;
    const NR_GETPID: u64 = 172;
    const NR_CLONE: u64 = 220;

    /// A vcpu that keeps issuing `read(0, buf, 16)` until it gets a result
    /// (data or EOF), then halts. Models the re-trap of a blocking read: while
    /// the kernel parks the read (no `set_syscall_ret`), `run` re-issues the
    /// same syscall; once a result arrives it halts. Used to drive the
    /// interactive `pump` loop.
    #[derive(Clone)]
    struct ReadVcpu {
        buf: u64,
        done: bool,
    }
    impl Vcpu for ReadVcpu {
        fn run(&mut self, _m: &mut GuestMemory) -> Result<Exit, VcpuError> {
            if self.done {
                Ok(Exit::Halt)
            } else {
                Ok(Exit::Syscall)
            }
        }
        fn syscall_nr(&self) -> u64 {
            NR_READ
        }
        fn syscall_args(&self) -> [u64; 6] {
            [0, self.buf, 16, 0, 0, 0]
        }
        fn set_syscall_ret(&mut self, _v: u64) {
            self.done = true; // got a result (data or EOF): stop.
        }
        fn reg(&self, _i: usize) -> u64 {
            0
        }
        fn set_reg(&mut self, _i: usize, _v: u64) {}
        fn pc(&self) -> u64 {
            0
        }
        fn set_pc(&mut self, _v: u64) {}
        fn sp(&self) -> u64 {
            0
        }
        fn set_sp(&mut self, _v: u64) {}
        fn set_tls(&mut self, _v: u64) {}
        fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
            Ok(Box::new(self.clone()))
        }
        fn reset(&mut self, _e: u64, _s: u64) {}
    }

    #[test]
    fn interactive_stdin_blocks_then_delivers_then_eof() {
        let (mut k, mut mem, mut v, mut cx) = setup();
        k.set_interactive(true);
        let buf = 0x1_0000u64; // mapped by setup()

        // Empty buffer, not closed: the read parks (blocks).
        cx.block = false;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [0, buf, 16, 0, 0, 0]
            ),
            0
        );
        assert!(cx.block, "read of empty interactive stdin blocks");

        // Feed input: the read now delivers it.
        k.feed_stdin(b"hi\n");
        cx.block = false;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [0, buf, 16, 0, 0, 0]
            ),
            3
        );
        assert_eq!(&mem.read_vec(buf, 3).unwrap(), b"hi\n");
        assert!(!cx.block);

        // Closed + empty: EOF (0), no block.
        k.close_stdin();
        cx.block = false;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [0, buf, 16, 0, 0, 0]
            ),
            0
        );
        assert!(!cx.block, "EOF does not block");
    }

    #[test]
    fn pump_blocks_on_empty_stdin_then_runs_to_exit_on_input() {
        let mut mounts = MountTable::new();
        mounts.mount("/", Box::new(TmpFs::new()));
        let mut k = Kernel::new(Arch::Aarch64, mounts);
        k.set_interactive(true);
        let mut mem = GuestMemory::new(0x1_0000, 16 * PAGE);
        mem.map(0x1_0000, PAGE, Prot::rw()).unwrap();

        k.boot(
            Box::new(ReadVcpu {
                buf: 0x1_0000,
                done: false,
            }),
            mem,
        );

        // Nothing to read yet: pump parks waiting for input.
        assert_eq!(k.pump().unwrap(), Pumped::Blocked);

        // Feed a line: the read completes and the task halts (exit 0).
        k.feed_stdin(b"go\n");
        assert_eq!(k.pump().unwrap(), Pumped::Exited(0));
    }

    #[test]
    fn smp_single_task_completes() {
        let mut k = kernel_only();
        k.set_ncpus(4);
        let mem = GuestMemory::new(0x1_0000, 16 * PAGE);
        // Three getpids then an implicit halt.
        let code = k
            .run(ScriptVcpu::boxed([NR_GETPID, NR_GETPID, NR_GETPID]), mem)
            .unwrap();
        assert_eq!(code, 0);
    }

    #[test]
    fn smp_fork_runs_child_on_the_pool() {
        let mut k = kernel_only();
        k.set_ncpus(4);
        let mem = GuestMemory::new(0x1_0000, 16 * PAGE);
        // pid 1: clone (fork) once, then two getpids, then halt. The child is
        // forked with the remaining script ([getpid, getpid]) and finishes it
        // on another worker thread.
        let code = k
            .run(ScriptVcpu::boxed([NR_CLONE, NR_GETPID, NR_GETPID]), mem)
            .unwrap();
        assert_eq!(code, 0, "pid 1 exits cleanly");
        assert!(
            k.shared
                .lock()
                .unwrap()
                .procs
                .iter()
                .flatten()
                .any(|p| p.info.pid == 2),
            "the forked child exists in the process table"
        );
    }

    /// A CPU thread that panics (here, with the kernel lock held, which
    /// poisons it for every other one) ends the run with an error naming the
    /// panic, promptly: issue #31's run hung for good instead, its other
    /// threads panicking on the poisoned lock and the scheduler waiting on
    /// them forever.
    #[test]
    fn smp_worker_panic_ends_the_run_with_an_error() {
        for after in [1, 7, 40, 200] {
            let (tx, rx) = mpsc::channel();
            let run = std::thread::spawn(move || {
                let mut k = kernel_only();
                k.set_ncpus(4);
                k.panic_after_steps.store(after, Ordering::Relaxed);
                let mem = GuestMemory::new(0x1_0000, 16 * PAGE);
                // Four tasks, each with plenty of syscalls left to make.
                let mut program = vec![NR_CLONE, NR_CLONE];
                program.extend(std::iter::repeat_n(NR_GETPID, 5000));
                let res = k.run(ScriptVcpu::boxed(program), mem);
                // What's left can be looked at and torn down.
                assert!(!k.shared.is_poisoned());
                drop(k);
                let _ = tx.send(res.map_err(|e| e.to_string()));
            });
            let res = rx
                .recv_timeout(std::time::Duration::from_secs(30))
                .expect("the run ends rather than hangs");
            run.join().expect("nothing panics after the run");
            let err = res.expect_err("a panicked run is an error");
            assert!(err.contains("injected SMP worker panic"), "{err}");
        }
    }

    /// Whichever lock the panicking CPU thread held — the kernel lock, or
    /// one of those peeled off it (vfs, net, pipes, pollfds) — none is left
    /// poisoned once the run has ended, nor any address space: the embedder
    /// can still look at the kernel and tear it down.
    #[test]
    fn smp_worker_panic_leaves_no_lock_poisoned() {
        for held in [
            PanicHolding::Shared,
            PanicHolding::Vfs,
            PanicHolding::Net,
            PanicHolding::Pipes,
            PanicHolding::Pollfds,
        ] {
            let (tx, rx) = mpsc::channel();
            let run = std::thread::spawn(move || {
                let mut k = kernel_only();
                k.set_ncpus(4);
                k.panic_after_steps.store(40, Ordering::Relaxed);
                k.panic_holding.store(held as u8, Ordering::Relaxed);
                let mem = GuestMemory::new(0x1_0000, 16 * PAGE);
                let mut program = vec![NR_CLONE, NR_CLONE];
                program.extend(std::iter::repeat_n(NR_GETPID, 5000));
                let res = k.run(ScriptVcpu::boxed(program), mem);
                let poisoned: Vec<_> = k
                    .own_locks()
                    .into_iter()
                    .filter(|(_, l)| l.is_poisoned())
                    .map(|(name, _)| name)
                    .collect();
                assert!(poisoned.is_empty(), "{held:?}: {poisoned:?} poisoned");
                assert!(
                    k.shared
                        .lock()
                        .unwrap()
                        .spaces
                        .iter()
                        .all(|s| !s.is_poisoned()),
                    "{held:?}: an address space is poisoned"
                );
                // What an embedder looks at after a run.
                let _ = (k.denials(), k.unsupported(), k.unsupported_subcommands());
                drop(k);
                let _ = tx.send(res.map_err(|e| e.to_string()));
            });
            let res = rx
                .recv_timeout(std::time::Duration::from_secs(30))
                .expect("the run ends rather than hangs");
            run.join().expect("nothing panics after the run");
            let err = res.expect_err("a panicked run is an error");
            assert!(err.contains("injected SMP worker panic"), "{held:?}: {err}");
        }
    }

    /// Run `program` on a fresh 4-CPU kernel whose `after`th service step
    /// panics (0: none) on a thread of its own: what the run returned, or
    /// `None` if it hung.
    fn run_smp_bounded(program: Vec<u64>, after: u64) -> Option<Result<i32, String>> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut k = kernel_only();
            k.set_ncpus(4);
            k.panic_after_steps.store(after, Ordering::Relaxed);
            let mem = GuestMemory::new(0x1_0000, 16 * PAGE);
            let res = k.run(ScriptVcpu::boxed(program), mem);
            drop(k);
            let _ = tx.send(res.map_err(|e| e.to_string()));
        });
        rx.recv_timeout(std::time::Duration::from_secs(30)).ok()
    }

    /// A task computing on another CPU, which only a kick brings back (a
    /// hardware vcpu with no quantum, `NIXVM_QUANTUM_MS=0`), doesn't keep a
    /// panicked run from ending: the scheduler kicks every run still out.
    ///
    /// The parent's first slice (the default cap is 1024 syscalls) must end
    /// for the child to be dispatched at all, so the panic comes in its
    /// second.
    #[test]
    fn smp_worker_panic_kicks_a_spinning_cpu_home() {
        for after in [1100, 1500] {
            let mut program = vec![NR_CLONE, SPIN_IN_CHILD];
            program.extend(std::iter::repeat_n(NR_GETPID, 5000));
            let res = run_smp_bounded(program, after).expect("the run ends rather than hangs");
            let err = res.expect_err("a panicked run is an error");
            assert!(err.contains("injected SMP worker panic"), "{err}");
        }
    }

    /// Likewise a run that ends well: pid 1 exits while another task spins,
    /// and the drain of the CPUs' slices gets that one back by kicking it.
    /// (Past its first slice, as above.)
    #[test]
    fn smp_run_end_kicks_a_spinning_task_home() {
        let mut program = vec![NR_CLONE, SPIN_IN_CHILD];
        program.extend(std::iter::repeat_n(NR_GETPID, 2000));
        let res = run_smp_bounded(program, 0).expect("the run ends rather than hangs");
        assert_eq!(res, Ok(0));
    }

    /// Run `program` on a fresh 2-CPU kernel with a wall-time limit of 200
    /// ms, on a thread of its own: what the run returned and how long it
    /// took, or `None` if it hung.
    fn run_smp_limited(program: Vec<u64>) -> Option<(Result<i32, String>, std::time::Duration)> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut k = kernel_only();
            k.set_ncpus(2);
            let mut limits = crate::limits::Limits::for_this_host();
            limits.wall_time = Some(std::time::Duration::from_millis(200));
            k.set_limits(limits);
            let mut mem = GuestMemory::new(0x1_0000, 16 * PAGE);
            mem.map(FAULT_AT, PAGE, crate::vcpu::Prot::rw()).unwrap();
            let t0 = std::time::Instant::now();
            let res = k.run(ScriptVcpu::boxed(program), mem);
            let took = t0.elapsed();
            drop(k);
            let _ = tx.send((res.map_err(|e| e.to_string()), took));
        });
        // (Long enough for a host with more to run than CPUs: a run the
        // limit doesn't end never ends.)
        rx.recv_timeout(std::time::Duration::from_secs(300)).ok()
    }

    /// The wall-time limit ends a run whose CPUs are all out on tasks that
    /// never come back by themselves: a child computing on a vcpu with no
    /// quantum (`NIXVM_QUANTUM_MS=0`), its parent asleep in `wait4`. The
    /// scheduler waited for a slice to come back, and looked at the limits
    /// only then: never.
    #[test]
    fn smp_wall_time_limit_ends_a_run_whose_cpus_never_come_back() {
        const NR_WAIT4: u64 = 260;
        const KILLED: i32 = 128 + 9;
        let program = vec![NR_CLONE, SPIN_IN_CHILD, NR_WAIT4, NR_WAIT4];
        let (res, took) = run_smp_limited(program).expect("the limit ends the run");
        assert_eq!(res, Ok(KILLED));
        assert!(took >= std::time::Duration::from_millis(200), "{took:?}");
    }

    /// A slice the scheduler handed out and then called home (its CPU was
    /// taken offline, a snapshot is wanted, a limit was reached) ends at
    /// its first interruption, also when the CPU's thread only began the
    /// slice after the call and the interruption is another thread's
    /// call-out for a change of a mapping as well. The thread read the
    /// count of the scheduler's calls as it began: one made in between was
    /// not a change to it, the interruption was taken for the call-out
    /// alone, and the task ran on, on a CPU that is offline.
    #[test]
    fn a_slice_called_home_before_it_began_ends_at_its_first_interruption() {
        use std::sync::atomic::{AtomicBool, AtomicU32};
        /// Runs with the space's lock released. Its first run lasts until
        /// it is kicked; a second would be the task's last.
        struct Out {
            kicked: Arc<AtomicBool>,
            runs: Arc<AtomicU32>,
            entered: mpsc::Sender<()>,
        }
        impl Vcpu for Out {
            fn run(&mut self, _m: &mut GuestMemory) -> Result<Exit, VcpuError> {
                unreachable!("it runs without the lock")
            }
            fn needs_locked_run(&self) -> bool {
                false
            }
            fn run_bare(&mut self) -> Result<Exit, VcpuError> {
                if self.runs.fetch_add(1, Ordering::SeqCst) > 0 {
                    return Ok(Exit::Halt);
                }
                self.entered.send(()).unwrap();
                while !self.kicked.swap(false, Ordering::SeqCst) {
                    std::thread::yield_now();
                }
                Ok(Exit::Interrupted)
            }
            fn kicker(&self) -> Option<crate::vcpu::Kick> {
                let kicked = Arc::clone(&self.kicked);
                Some(Arc::new(move || kicked.store(true, Ordering::SeqCst)))
            }
            fn syscall_nr(&self) -> u64 {
                0
            }
            fn syscall_args(&self) -> [u64; 6] {
                [0; 6]
            }
            fn set_syscall_ret(&mut self, _v: u64) {}
            fn reg(&self, _i: usize) -> u64 {
                0
            }
            fn set_reg(&mut self, _i: usize, _v: u64) {}
            fn pc(&self) -> u64 {
                0
            }
            fn set_pc(&mut self, _v: u64) {}
            fn sp(&self) -> u64 {
                0
            }
            fn set_sp(&mut self, _v: u64) {}
            fn set_tls(&mut self, _v: u64) {}
            fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
                unreachable!()
            }
            fn reset(&mut self, _e: u64, _s: u64) {}
        }
        let mut k = kernel_only();
        let (entered, in_guest) = mpsc::channel();
        let runs = Arc::new(AtomicU32::new(0));
        let vcpu = Out {
            kicked: Arc::default(),
            runs: Arc::clone(&runs),
            entered,
        };
        k.boot(Box::new(vcpu), GuestMemory::new(0x1_0000, 64 * PAGE));
        let (vcpu, serial, space) = {
            let mut sh = k.shared.lock().unwrap();
            let space = Arc::clone(&sh.spaces[0]);
            let p = sh.procs[0].as_mut().unwrap();
            (p.vcpu.take().unwrap(), p.info.serial, space)
        };
        // The scheduler hands the slice out, then calls every run home.
        let handed_out = k.homeward.load(Ordering::SeqCst);
        k.homeward.fetch_add(1, Ordering::SeqCst);
        // Another thread of the process calls this one out of the guest, as
        // a change of a mapping does: the one interruption is both.
        let other = {
            let space = Arc::clone(&space);
            std::thread::spawn(move || {
                in_guest.recv().unwrap();
                space.lock().unwrap().stop_runners();
            })
        };
        // The CPU's thread begins the slice only now.
        let (_, _vcpu, outcome) =
            run_slice_smp(&k, 1024, 0, serial, vcpu, &space, handed_out, None);
        other.join().unwrap();
        assert_eq!(
            runs.load(Ordering::SeqCst),
            1,
            "it went back into the guest"
        );
        assert!(matches!(outcome, SliceOutcome::Preempted));
    }

    /// A vcpu whose every run lasts `nap` and ends in `getpid`, or in a
    /// fault the pager resumes it from (see [`FAULT_AT`]): a task that is
    /// never a quantum in one run. `runs` counts them.
    struct ShortRuns {
        nap: std::time::Duration,
        fault: bool,
        runs: Arc<std::sync::atomic::AtomicU32>,
    }
    impl Vcpu for ShortRuns {
        fn run(&mut self, _m: &mut GuestMemory) -> Result<Exit, VcpuError> {
            self.runs.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(self.nap);
            Ok(if self.fault {
                Exit::MemFault {
                    addr: FAULT_AT,
                    write: false,
                }
            } else {
                Exit::Syscall
            })
        }
        fn syscall_nr(&self) -> u64 {
            NR_GETPID
        }
        fn syscall_args(&self) -> [u64; 6] {
            [0; 6]
        }
        fn set_syscall_ret(&mut self, _v: u64) {}
        fn reg(&self, _i: usize) -> u64 {
            0
        }
        fn set_reg(&mut self, _i: usize, _v: u64) {}
        fn pc(&self) -> u64 {
            0
        }
        fn set_pc(&mut self, _v: u64) {}
        fn sp(&self) -> u64 {
            0
        }
        fn set_sp(&mut self, _v: u64) {}
        fn set_tls(&mut self, _v: u64) {}
        fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
            unreachable!()
        }
        fn reset(&mut self, _e: u64, _s: u64) {}
    }

    /// A slice lasts a quantum of time, also when none of its runs does. A
    /// task making a system call (or taking a fault) every eighth of a
    /// quantum went on until it had made 1024 calls (or taken 16384
    /// faults), a hundred quanta and more, while the tasks sharing its CPU
    /// waited: the vcpu's own interrupt comes a quantum into one run, which
    /// it never was.
    #[test]
    fn a_slice_of_short_runs_ends_when_its_time_is_up() {
        let Some(quantum) = crate::vcpu::preempt_quantum() else {
            eprintln!("skipping: no quantum (NIXVM_QUANTUM_MS=0)");
            return;
        };
        for fault in [false, true] {
            let mut k = kernel_only();
            let runs = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let vcpu = ShortRuns {
                nap: quantum / 8,
                fault,
                runs: Arc::clone(&runs),
            };
            let mut mem = GuestMemory::new(0x1_0000, 64 * PAGE);
            mem.map(FAULT_AT, PAGE, crate::vcpu::Prot::rw()).unwrap();
            k.boot(Box::new(vcpu), mem);
            let (vcpu, serial, space) = {
                let mut sh = k.shared.lock().unwrap();
                let space = Arc::clone(&sh.spaces[0]);
                let p = sh.procs[0].as_mut().unwrap();
                (p.vcpu.take().unwrap(), p.info.serial, space)
            };
            let handed_out = k.homeward.load(Ordering::SeqCst);
            let (_, _vcpu, outcome) =
                run_slice_smp(&k, 1024, 0, serial, vcpu, &space, handed_out, None);
            assert!(matches!(outcome, SliceOutcome::Preempted));
            // (Eight naps are a quantum; a slow host only makes them longer.)
            let runs = runs.load(Ordering::SeqCst);
            assert!(
                runs <= 16,
                "fault={fault}: the slice went on for {runs} runs"
            );
        }
    }

    /// The threads of a process on a software CPU, which holds their
    /// address space's lock for a whole run, have their turns in the order
    /// they came for them, each for a slice: one that comes back for its
    /// next slice at once stands behind those who waited through its last.
    /// (They took the lock for each step instead, and stood in line for it
    /// again at once: the thread that had it mostly had it next as well,
    /// or mostly didn't, as the host's mutex chose.)
    #[test]
    fn threads_on_a_software_cpu_take_turns_in_the_order_they_came() {
        /// Every run ends in `getpid`, and says in `ran` whose it was. The
        /// first run of the one with `held` tells `began` and lasts until
        /// `held` says to go on.
        struct Told {
            id: usize,
            ran: Arc<Mutex<Vec<usize>>>,
            began: Option<mpsc::Sender<()>>,
            held: Option<mpsc::Receiver<()>>,
        }
        impl Vcpu for Told {
            fn run(&mut self, _m: &mut GuestMemory) -> Result<Exit, VcpuError> {
                if let (Some(began), Some(held)) = (self.began.take(), self.held.take()) {
                    began.send(()).unwrap();
                    held.recv().unwrap();
                }
                self.ran.lock().unwrap().push(self.id);
                Ok(Exit::Syscall)
            }
            fn syscall_nr(&self) -> u64 {
                NR_GETPID
            }
            fn syscall_args(&self) -> [u64; 6] {
                [0; 6]
            }
            fn set_syscall_ret(&mut self, _v: u64) {}
            fn reg(&self, _i: usize) -> u64 {
                0
            }
            fn set_reg(&mut self, _i: usize, _v: u64) {}
            fn pc(&self) -> u64 {
                0
            }
            fn set_pc(&mut self, _v: u64) {}
            fn sp(&self) -> u64 {
                0
            }
            fn set_sp(&mut self, _v: u64) {}
            fn set_tls(&mut self, _v: u64) {}
            fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
                unreachable!()
            }
            fn reset(&mut self, _e: u64, _s: u64) {}
        }
        let ran = Arc::new(Mutex::new(Vec::new()));
        let (began, in_first_run) = mpsc::channel();
        let (go_on, held) = mpsc::channel();
        let told = |id, began, held| -> Box<dyn Vcpu> {
            Box::new(Told {
                id,
                ran: Arc::clone(&ran),
                began,
                held,
            })
        };
        let mut k = kernel_only();
        k.boot(
            told(0, Some(began), Some(held)),
            GuestMemory::new(0x1_0000, 64 * PAGE),
        );
        // Two more threads of the process: its address space, fd table and
        // working directory are theirs too.
        {
            let sh = k.shared.get_mut().unwrap();
            let first = sh.procs[0].as_ref().unwrap().info.clone();
            for (id, pid) in [(1, first.pid + 1), (2, first.pid + 2)] {
                let mut info = first.clone();
                info.pid = pid;
                info.serial = next_task_serial();
                sh.procs.push(Some(Process {
                    vcpu: Some(told(id, None, None)),
                    info,
                }));
            }
        }
        let k = &k;
        let turn = &Turn::default();
        // A slice of task `i`, of four system calls (or as many as there
        // was time for).
        let slice = move |i: usize| {
            let (vcpu, serial, space) = {
                let mut sh = k.shared.lock().unwrap();
                let space = Arc::clone(&sh.spaces[0]);
                let p = sh.procs[i].as_mut().unwrap();
                (p.vcpu.take().unwrap(), p.info.serial, space)
            };
            let handed_out = k.homeward.load(Ordering::SeqCst);
            let (_, vcpu, outcome) =
                run_slice_smp(k, 4, i, serial, vcpu, &space, handed_out, Some(turn));
            assert!(matches!(outcome, SliceOutcome::Preempted));
            k.shared.lock().unwrap().procs[i].as_mut().unwrap().vcpu = Some(vcpu);
        };
        let waiting = |n: u64| {
            while turn.waiting() != n {
                std::thread::yield_now();
            }
        };
        std::thread::scope(|s| {
            // The first has its turn, and comes for another when it is over.
            s.spawn(move || {
                slice(0);
                slice(0);
            });
            in_first_run.recv().unwrap();
            // The others come meanwhile, one after the other.
            s.spawn(move || slice(1));
            waiting(1);
            s.spawn(move || slice(2));
            waiting(2);
            go_on.send(()).unwrap();
        });
        // Whose runs they were, turn by turn.
        let mut turns = ran.lock().unwrap().clone();
        turns.dedup();
        assert_eq!(turns, [0, 1, 2, 0]);
    }

    /// Likewise a task that only ever faults, on faults the pager resumes
    /// it from: no system call, no interrupt (its vcpu has no quantum and
    /// takes no kick), so nothing pending was ever delivered to it and its
    /// slice never ended. The SMP slice loop now makes the interrupt
    /// itself after many such resumes, as the serial one does.
    #[test]
    fn smp_wall_time_limit_ends_a_task_that_only_faults() {
        const KILLED: i32 = 128 + 9;
        let program = vec![NR_GETPID, FAULT_FOR_GOOD];
        let (res, took) = run_smp_limited(program).expect("the limit ends the run");
        assert_eq!(res, Ok(KILLED));
        assert!(took >= std::time::Duration::from_millis(200), "{took:?}");
    }

    /// The KVM half of the two above: a forked child spinning in `jmp $` on
    /// a KVM vcpu with no preemption quantum (as with `NIXVM_QUANTUM_MS=0`)
    /// never leaves `KVM_RUN` by itself. When its parent's CPU thread
    /// panics, the scheduler's kick (a signal at the thread in `KVM_RUN`)
    /// gets it out, and the run ends with the panic's error.
    #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
    #[test]
    fn smp_worker_panic_kicks_a_kvm_vcpu_home_without_a_quantum() {
        use crate::vcpu::{Backend, Prot};
        let backend = match crate::vcpu::kvm::KvmBackend::new() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("skipping KVM test: {e}");
                return;
            }
        };
        let base = 0x1_0000u64;
        let mut program: Vec<u8> = Vec::new();
        program.extend_from_slice(&[0xBF, 0x11, 0x00, 0x00, 0x00]); // mov edi, SIGCHLD (fork)
        program.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi (same stack)
        program.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
        program.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
        program.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
        program.extend_from_slice(&[0xB8, 0x38, 0x00, 0x00, 0x00]); // mov eax, 56 (clone)
        program.extend_from_slice(&[0x0F, 0x05]); // syscall
        program.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
        program.extend_from_slice(&[0x74, 0x09]); // jz spin (the child)
        program.extend_from_slice(&[0xB8, 0x27, 0x00, 0x00, 0x00]); // loop: mov eax, 39 (getpid)
        program.extend_from_slice(&[0x0F, 0x05]); // syscall
        program.extend_from_slice(&[0xEB, 0xF7]); // jmp loop
        program.extend_from_slice(&[0xEB, 0xFE]); // spin: jmp spin
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            // This thread's vcpus, and their forks, run with no quantum.
            crate::vcpu::kvm::no_quantum_here();
            let mut mem = GuestMemory::new(base, 256 * PAGE);
            mem.map(base, PAGE, Prot::rx()).unwrap();
            mem.write_init(base, &program).unwrap();
            let vcpu = backend.new_vcpu(base, base + 0x1_0000).expect("new_vcpu");
            let mut k = Kernel::new(Arch::X86_64, MountTable::new());
            k.set_ncpus(2);
            // Past the parent's first slice (1024 syscalls), so the child
            // is out spinning.
            k.panic_after_steps.store(3000, Ordering::Relaxed);
            let res = k.run(vcpu, mem);
            drop(k);
            let _ = tx.send(res.map_err(|e| e.to_string()));
        });
        let res = rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the run ends rather than hangs");
        let err = res.expect_err("a panicked run is an error");
        assert!(err.contains("injected SMP worker panic"), "{err}");
    }

    /// The wall-time limit on real hardware vcpus with no quantum: a forked
    /// child spins in `jmp $` and its parent sleeps in `wait4`, so no slice
    /// ever comes back to the scheduler by itself. The limit passes, the
    /// scheduler calls the child home, and both die of its SIGKILL.
    #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
    #[test]
    fn smp_wall_time_limit_kicks_a_kvm_vcpu_home_without_a_quantum() {
        use crate::vcpu::{Backend, Prot};
        let backend = match crate::vcpu::kvm::KvmBackend::new() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("skipping KVM test: {e}");
                return;
            }
        };
        let base = 0x1_0000u64;
        let mut program: Vec<u8> = Vec::new();
        program.extend_from_slice(&[0xBF, 0x11, 0x00, 0x00, 0x00]); // mov edi, SIGCHLD (fork)
        program.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi (same stack)
        program.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
        program.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
        program.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
        program.extend_from_slice(&[0xB8, 0x38, 0x00, 0x00, 0x00]); // mov eax, 56 (clone)
        program.extend_from_slice(&[0x0F, 0x05]); // syscall
        program.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
        program.extend_from_slice(&[0x74, 0x15]); // jz spin (the child)
        program.extend_from_slice(&[0xBF, 0xFF, 0xFF, 0xFF, 0xFF]); // mov edi, -1
        program.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi
        program.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
        program.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
        program.extend_from_slice(&[0xB8, 0x3D, 0x00, 0x00, 0x00]); // mov eax, 61 (wait4)
        program.extend_from_slice(&[0x0F, 0x05]); // syscall
        program.extend_from_slice(&[0xEB, 0xFE]); // jmp $
        program.extend_from_slice(&[0xEB, 0xFE]); // spin: jmp spin
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            // This thread's vcpus, and their forks, run with no quantum.
            crate::vcpu::kvm::no_quantum_here();
            let mut mem = GuestMemory::new(base, 256 * PAGE);
            mem.map(base, PAGE, Prot::rx()).unwrap();
            mem.write_init(base, &program).unwrap();
            let vcpu = backend.new_vcpu(base, base + 0x1_0000).expect("new_vcpu");
            let mut k = Kernel::new(Arch::X86_64, MountTable::new());
            k.set_ncpus(2);
            let mut limits = crate::limits::Limits::for_this_host();
            limits.wall_time = Some(std::time::Duration::from_millis(200));
            k.set_limits(limits);
            let res = k.run(vcpu, mem);
            let hit = k.time_limit_reached();
            drop(k);
            let _ = tx.send((res.map_err(|e| e.to_string()), hit));
        });
        let (res, hit) = rx
            .recv_timeout(std::time::Duration::from_secs(300))
            .expect("the limit ends the run");
        assert_eq!(res, Ok(128 + 9));
        assert!(hit);
    }

    #[test]
    fn smp_and_serial_agree() {
        let program = [NR_CLONE, NR_GETPID, NR_CLONE, NR_GETPID, NR_GETPID];
        let run_with = |ncpus: usize| {
            let mut k = kernel_only();
            k.set_ncpus(ncpus);
            let mem = GuestMemory::new(0x1_0000, 16 * PAGE);
            k.run(ScriptVcpu::boxed(program), mem).unwrap()
        };
        // The same program yields the same pid-1 exit code on 1 and 8 CPUs.
        assert_eq!(run_with(1), run_with(8));
    }

    #[test]
    fn smp_in_place_servicing_is_correct() {
        // A program that forks several children interleaved with runs of
        // syscalls, so under the SMP scheduler each worker services many
        // syscalls *in place* (no per-syscall main-thread hand-off) while the
        // workers run their tasks concurrently. Exercises the big-kernel-lock
        // service path, the fork/process-table mutation under the lock, and the
        // block-free re-dispatch loop. Repeated many times to shake out any
        // scheduler race, deadlock, or nondeterminism (a race would surface as a
        // panic, a `deadlock` error from `run().unwrap()`, a hang, or a
        // mismatched result).
        let program = [
            NR_GETPID, NR_CLONE, NR_GETPID, NR_GETPID, NR_CLONE, NR_GETPID, NR_GETPID, NR_GETPID,
            NR_CLONE, NR_GETPID, NR_GETPID, NR_GETPID,
        ];
        // Run until pid 1 ends and report its exit code and how many tasks the
        // process table held by then: the three it forked at least, and, as
        // each child goes on with the script and its forks, up to 2^3 in all,
        // by how far the children got meanwhile on the other CPUs.
        let run_with = |ncpus: usize| {
            let mut k = kernel_only();
            k.set_ncpus(ncpus);
            let mem = GuestMemory::new(0x1_0000, 16 * PAGE);
            let code = k.run(ScriptVcpu::boxed(program), mem).unwrap();
            let tasks = k.shared.lock().unwrap().procs.iter().flatten().count();
            (code, tasks)
        };
        let (expected, tasks) = run_with(1);
        assert_eq!(tasks, 4, "on one CPU pid 1 is through before its children");
        for _ in 0..50 {
            let (code, tasks) = run_with(4);
            assert_eq!(code, expected, "SMP agrees with serial on every run");
            assert!((4..=8).contains(&tasks), "{tasks} tasks");
        }
    }

    const PAGE: u64 = 4096;
    const AT_CWD: u64 = (-100i64) as u64;

    fn setup() -> (Kernel, GuestMemory, DummyVcpu, ServiceCtx) {
        let mut mounts = MountTable::new();
        mounts.mount("/", Box::new(TmpFs::new()));
        let mut kernel = Kernel::new(Arch::Aarch64, mounts);
        let mut cx = ServiceCtx::default();
        cx.cur.pid = 1;
        cx.cur.tgid = 1;
        // Tests call syscall handlers directly (no boot/run), so give mm 0 its
        // mmap arena here — a small one inside the 16-page test region.
        cx.cur.mm = 0;
        kernel
            .shared
            .get_mut()
            .unwrap()
            .mmap_areas
            .push(Arena::new(0x1_8000, 0x1_5000));
        let mut mem = GuestMemory::new(0x1_0000, 16 * PAGE);
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();
        (kernel, mem, DummyVcpu, cx)
    }

    fn call(
        k: &Kernel,
        cx: &mut ServiceCtx,
        mem: &mut GuestMemory,
        v: &mut DummyVcpu,
        s: Sysno,
        a: [u64; 6],
    ) -> i64 {
        // `dispatch` now takes its own per-handler locks; the caller must NOT
        // pre-hold `sh` (that would self-deadlock on the non-reentrant Mutex).
        k.dispatch(cx, s, 0, &a, v, mem)
    }

    /// A System V message is charged its header too (Linux's `struct
    /// msg_msg`), so a queue of empty ones is kernel memory like any other,
    /// refused past the VM's limit and given back when they are received or
    /// the queue goes.
    #[test]
    fn an_empty_sysv_message_is_charged_to_kernel_memory() {
        const IPC_NOWAIT: u64 = 0o4000;
        let (k, mut mem, mut v, mut cx) = setup();
        let buf = 0x1_0000u64;
        mem.write(buf, &1u64.to_le_bytes()).unwrap(); // mtype 1, no text
        let q = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Msgget,
            [0, 0o1600, 0, 0, 0, 0],
        );
        assert!(q >= 0, "{q}");
        let q = q as u64;
        let send = [q, buf, 0, IPC_NOWAIT, 0, 0];
        let before = k.memory_quota.used();
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Msgsnd, send), 0);
        assert_eq!(k.memory_quota.used(), before + 48);
        let recv = [q, buf, 0, 0, IPC_NOWAIT, 0];
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Msgrcv, recv), 0);
        assert_eq!(k.memory_quota.used(), before);
        // With room for ten of them, the eleventh is refused.
        k.memory_quota.set_limit(before + 10 * 48);
        for i in 0..10 {
            let r = call(&k, &mut cx, &mut mem, &mut v, Sysno::Msgsnd, send);
            assert_eq!(r, 0, "{i}");
        }
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Msgsnd, send),
            err(Errno::ENOMEM)
        );
        // IPC_RMID gives them all back.
        let rmid = [q, 0, 0, 0, 0, 0];
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Msgctl, rmid), 0);
        assert_eq!(k.memory_quota.used(), before);
    }

    /// A pipe's capacity is charged to kernel memory while an end is open: a
    /// new one gets a page where a default one doesn't fit, none fits past
    /// that (`ENFILE`), `F_SETPIPE_SZ` can't grow one past the limit
    /// (`EPERM`), and the last close gives it all back.
    #[test]
    fn a_pipes_capacity_is_charged_to_kernel_memory() {
        const F_SETPIPE_SZ: u64 = 1031;
        let (k, mut mem, mut v, mut cx) = setup();
        let fds = 0x1_0000u64;
        let pipe = |k: &Kernel, cx: &mut ServiceCtx, mem: &mut GuestMemory, v: &mut _| {
            let r = call(k, cx, mem, v, Sysno::Pipe2, [fds, 0, 0, 0, 0, 0]);
            let mut b = [0u8; 8];
            mem.read(fds, &mut b).unwrap();
            let fd = |o: usize| u64::from(u32::from_le_bytes(b[o..o + 4].try_into().unwrap()));
            (r, fd(0), fd(4))
        };
        let before = k.memory_quota.used();
        let cap = PIPE_DEFAULT_CAPACITY as u64;
        let (r, rfd, wfd) = pipe(&k, &mut cx, &mut mem, &mut v);
        assert_eq!(r, 0);
        assert_eq!(k.memory_quota.used(), before + cap);
        // Room for 1.5 default pipes more: the second of them gets a page.
        k.memory_quota.set_limit(before + cap * 5 / 2);
        let (r, r2, w2) = pipe(&k, &mut cx, &mut mem, &mut v);
        assert_eq!(r, 0);
        let (r, r3, w3) = pipe(&k, &mut cx, &mut mem, &mut v);
        assert_eq!(r, 0);
        assert_eq!(k.memory_quota.used(), before + 2 * cap + 4096);
        let grow = [rfd, F_SETPIPE_SZ, 1 << 20, 0, 0, 0];
        let r = call(&k, &mut cx, &mut mem, &mut v, Sysno::Fcntl, grow);
        assert_eq!(r, err(Errno::EPERM));
        k.memory_quota.set_limit(before + 2 * cap + 4096);
        let (r, ..) = pipe(&k, &mut cx, &mut mem, &mut v);
        assert_eq!(r, err(Errno::ENFILE));
        // Shrinking gives back what it no longer holds.
        let shrink = [r2, F_SETPIPE_SZ, 4096, 0, 0, 0];
        let r = call(&k, &mut cx, &mut mem, &mut v, Sysno::Fcntl, shrink);
        assert_eq!(r, 4096);
        assert_eq!(k.memory_quota.used(), before + cap + 2 * 4096);
        k.memory_quota.set_limit(u64::MAX);
        let r = call(&k, &mut cx, &mut mem, &mut v, Sysno::Fcntl, grow);
        assert_eq!(r, 1 << 20);
        for fd in [rfd, wfd, r2, w2, r3, w3] {
            let r = call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Close,
                [fd, 0, 0, 0, 0, 0],
            );
            assert_eq!(r, 0);
        }
        assert_eq!(k.memory_quota.used(), before);
    }

    /// However high a privileged guest sets `RLIMIT_SIGPENDING`, the VM
    /// queues no more signals than it may hold: `sigqueue` past that is
    /// `EAGAIN`, and a group's `kill` leaves the signal pending, unqueued.
    #[test]
    fn queued_signals_stop_at_the_vms_ceiling_whatever_the_rlimit() {
        let (k, mut mem, mut v, mut cx) = setup();
        let inf = u64::MAX;
        cx.cur.rlimits.set(sys_misc::RLIMIT_SIGPENDING, (inf, inf));
        let qs = QueuedSig {
            code: -1,
            errno: 0,
            pid: cx.cur.tgid,
            uid: 0,
            value: 0,
        };
        let most = signal::MOST_QUEUED_SIGNALS;
        let sig = SIGRTMIN as u32 + 1;
        // (More than one task may queue: no task queues more than 4096 itself.)
        cx.cur
            .rt_queue
            .insert(sig, std::iter::repeat_n(qs, most).collect());
        let info = 0x1_0000u64;
        mem.write(info + 8, &(-1i32).to_le_bytes()).unwrap(); // SI_QUEUE
        let tgid = cx.cur.tgid as u64;
        let send = [tgid, SIGRTMIN, info, 0, 0, 0];
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::RtSigqueueinfo, send),
            err(Errno::EAGAIN)
        );
        let group = [0, SIGRTMIN + 2, 0, 0, 0, 0];
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Kill, group), 0);
        assert_eq!(cx.cur.queued_signals(), most);
        assert_ne!(cx.cur.pending & (1 << (SIGRTMIN + 1)), 0);
    }

    /// `timer_create` past the user's `RLIMIT_SIGPENDING` is `EAGAIN`, as on
    /// Linux, where a timer holds a queued signal from its making; ids are
    /// the lowest free ones still. There was no bound on a process's timers.
    #[test]
    fn timer_create_stops_at_rlimit_sigpending() {
        let (k, mut mem, mut v, mut cx) = setup();
        let out = 0x1_0000u64;
        let create = [1, 0, out, 0, 0, 0]; // CLOCK_MONOTONIC, SIGALRM
        let limit = cx.cur.rlimits.soft(sys_misc::RLIMIT_SIGPENDING);
        assert_eq!(limit, 4096);
        for i in 0..limit {
            let r = call(&k, &mut cx, &mut mem, &mut v, Sysno::TimerCreate, create);
            assert_eq!(r, 0, "{i}");
            assert_eq!(mem.read_u32(out).unwrap(), i as u32);
        }
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::TimerCreate, create),
            err(Errno::EAGAIN)
        );
        // One deleted makes room for one, which takes its id.
        let delete = [7, 0, 0, 0, 0, 0];
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::TimerDelete, delete),
            0
        );
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::TimerCreate, create),
            0
        );
        assert_eq!(mem.read_u32(out).unwrap(), 7);
    }

    #[test]
    fn nonblock_inotify_read_is_eagain_not_deadlock() {
        let (k, mut mem, mut v, mut cx) = setup();
        const IN_NONBLOCK: u64 = 0o4000;
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::InotifyInit1,
            [IN_NONBLOCK, 0, 0, 0, 0, 0],
        );
        assert!(fd >= 3);
        // Nothing is watched, so nothing is queued: a non-blocking read must
        // return EAGAIN rather than park (which for a lone watcher would
        // deadlock the VM).
        let buf = 0x1_0000;
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Read,
            [fd as u64, buf, 16, 0, 0, 0],
        );
        assert_eq!(r, err(Errno::EAGAIN));
        assert!(!cx.block, "a non-blocking inotify read must not block");
    }

    #[test]
    fn nonblock_pipe_read_is_eagain_not_deadlock() {
        let (k, mut mem, mut v, mut cx) = setup();
        let fds = 0x1_0000;
        let buf = 0x1_1000;
        const O_NONBLOCK: u64 = 0o4000;
        // pipe2(fds, O_NONBLOCK).
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Pipe2,
                [fds, O_NONBLOCK, 0, 0, 0, 0]
            ),
            0
        );
        let rfd = u64::from(u32::from_le_bytes(
            mem.read_vec(fds, 4).unwrap().try_into().unwrap(),
        ));
        // Reading the empty non-blocking pipe returns EAGAIN and must NOT park.
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Read,
            [rfd, buf, 1, 0, 0, 0],
        );
        assert_eq!(r, err(Errno::EAGAIN));
        assert!(!cx.block, "a non-blocking read must not set the block flag");
    }

    #[test]
    fn fcntl_getlk_reports_unlocked() {
        let (k, mut mem, mut v, mut cx) = setup();
        let path = 0x1_0000;
        let flock = 0x1_1000;
        mem.write_init(path, b"/lk\0").unwrap();
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, path, 0o102, 0o644, 0, 0],
        );
        assert_eq!(fd, 3);
        // Caller seeds l_type = F_WRLCK (1); F_GETLK must overwrite it with
        // F_UNLCK (2) since nothing conflicts.
        mem.write_init(flock, &1u16.to_le_bytes()).unwrap();
        const F_SETLK: u64 = 6;
        const F_GETLK: u64 = 5;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd as u64, F_SETLK, flock, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd as u64, F_GETLK, flock, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            mem.read_vec(flock, 2).unwrap(),
            2u16.to_le_bytes(),
            "l_type should be F_UNLCK"
        );
    }

    #[test]
    fn write_to_readonly_fd_is_ebadf() {
        let (k, mut mem, mut v, mut cx) = setup();
        const O_WRONLY: u64 = 1;
        const O_RDWR: u64 = 2;
        const O_CREAT: u64 = 0o100;
        let path = 0x1_0000;
        let data = 0x1_1000;
        mem.write_init(path, b"/f\0").unwrap();
        mem.write_init(data, b"hi").unwrap();
        // Create + write via an O_RDWR fd works.
        let rw = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, path, O_CREAT | O_RDWR, 0o644, 0, 0],
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [rw as u64, data, 2, 0, 0, 0]
            ),
            2
        );
        // A write through an O_RDONLY fd (accmode 0) is EBADF and changes nothing.
        let ro = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, path, 0, 0, 0, 0],
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [ro as u64, data, 2, 0, 0, 0]
            ),
            err(Errno::EBADF)
        );
        // ftruncate on the read-only fd is likewise EBADF; on the writable one it works.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Ftruncate,
                [ro as u64, 0, 0, 0, 0, 0]
            ),
            err(Errno::EBADF)
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Ftruncate,
                [rw as u64, 0, 0, 0, 0, 0]
            ),
            0
        );
        // Symmetric: a read through an O_WRONLY fd is EBADF.
        let wo = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, path, O_WRONLY, 0, 0, 0],
        );
        let rbuf = 0x1_2000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [wo as u64, rbuf, 2, 0, 0, 0]
            ),
            err(Errno::EBADF)
        );
    }

    #[test]
    fn arena_claim_removes_space_from_reuse() {
        const P: u64 = PAGE_SIZE;
        let mut a = Arena::new(0x100 * P, 0x10 * P);
        let x = a.alloc(4 * P).unwrap(); // [0xfc, 0x100)
        let y = a.alloc(4 * P).unwrap(); // [0xf8, 0xfc)
        a.free_range(x, 4 * P);
        assert!(a.is_free(x + P, 2 * P));
        // Claim the middle of the freed block: only its edges stay reusable.
        a.claim(x + P, 2 * P);
        assert!(!a.is_free(x + P, P));
        assert!(a.is_free(x, P) && a.is_free(x + 3 * P, P));
        for _ in 0..2 {
            let z = a.alloc(P).unwrap();
            assert!(z + P <= x + P || z >= x + 3 * P, "claimed pages not reused");
        }
        // A fixed placement below the cursor (never-used bump space): later
        // allocations must not land on it either, and the gap stays usable.
        let fixed = y - 8 * P;
        a.claim(fixed, 2 * P);
        let gap = a.alloc(6 * P).unwrap();
        assert_eq!(
            gap,
            fixed + 2 * P,
            "the gap above the fixed range is reused"
        );
        let below = a.alloc(P).unwrap();
        assert!(below + P <= fixed, "the bump region continues below it");
    }

    #[test]
    fn openat_rejects_bad_flag_combinations() {
        let (k, mut mem, mut v, mut cx) = setup();
        const O_WRONLY: u64 = 1;
        const O_CREAT: u64 = 0o100;
        const O_EXCL: u64 = 0o200;
        // arm64 values: `setup()` builds an aarch64 kernel.
        const O_DIRECTORY: u64 = 0o40000;
        const O_NOFOLLOW: u64 = 0o100000;
        let p = |s: &[u8], at: u64, m: &mut GuestMemory| {
            m.write_init(at, s).unwrap();
            at
        };
        // Create /f, mkdir /d, symlink /l -> f.
        let fpath = p(b"/f\0", 0x1_0000, &mut mem);
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Openat,
                [AT_CWD, fpath, O_CREAT | O_WRONLY, 0o644, 0, 0]
            ),
            3
        );
        let dpath = p(b"/d\0", 0x1_0100, &mut mem);
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Mkdirat,
            [AT_CWD, dpath, 0o755, 0, 0, 0],
        );
        let tgt = p(b"f\0", 0x1_0200, &mut mem);
        let lpath = p(b"/l\0", 0x1_0300, &mut mem);
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Symlinkat,
            [tgt, AT_CWD, lpath, 0, 0, 0],
        );

        // O_DIRECTORY on a file → ENOTDIR; O_WRONLY on a dir → EISDIR;
        // O_CREAT|O_EXCL on an existing file → EEXIST; O_NOFOLLOW on a symlink → ELOOP.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Openat,
                [AT_CWD, fpath, O_DIRECTORY, 0, 0, 0]
            ),
            err(Errno::ENOTDIR)
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Openat,
                [AT_CWD, dpath, O_WRONLY, 0, 0, 0]
            ),
            err(Errno::EISDIR)
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Openat,
                [AT_CWD, fpath, O_CREAT | O_EXCL | O_WRONLY, 0o644, 0, 0]
            ),
            err(Errno::EEXIST)
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Openat,
                [AT_CWD, lpath, O_NOFOLLOW, 0, 0, 0]
            ),
            err(Errno::ELOOP)
        );
        // arm64's O_LARGEFILE (0o400000, x86-64's O_NOFOLLOW value) — which
        // musl sets on every open — must follow the symlink, not ELOOP.
        const O_LARGEFILE_ARM64: u64 = 0o400000;
        assert!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Openat,
                [AT_CWD, lpath, O_LARGEFILE_ARM64, 0, 0, 0]
            ) >= 0,
            "O_LARGEFILE open through a symlink follows it"
        );
    }

    #[test]
    fn openat_write_lseek_read_roundtrip() {
        let (k, mut mem, mut v, mut cx) = setup();
        let path = 0x1_0000;
        let msg = 0x1_1000;
        let buf = 0x1_2000;
        mem.write_init(path, b"/f\0").unwrap();
        mem.write_init(msg, b"Hi").unwrap();

        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, path, 0o102, 0o644, 0, 0],
        );
        assert_eq!(fd, 3);
        let fd = fd as u64;

        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [fd, msg, 2, 0, 0, 0]
            ),
            2
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Lseek,
                [fd, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [fd, buf, 2, 0, 0, 0]
            ),
            2
        );
        assert_eq!(mem.read_vec(buf, 2).unwrap(), b"Hi");

        let stbuf = 0x1_3000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fstat,
                [fd, stbuf, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(mem.read_u64(stbuf + 48).unwrap(), 2);

        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Close,
                [fd, 0, 0, 0, 0, 0]
            ),
            0
        );
    }

    #[test]
    fn writev_gathers_iovecs() {
        use std::sync::{Arc, Mutex};
        struct Buf(Arc<Mutex<Vec<u8>>>);
        impl Write for Buf {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let (mut k, mut mem, mut v, mut cx) = setup();
        let cap = Arc::new(Mutex::new(Vec::new()));
        k.set_stdout(Box::new(Buf(cap.clone())));

        let d0 = 0x1_0000;
        let d1 = 0x1_0010;
        let iov = 0x1_0100;
        mem.write_init(d0, b"foo").unwrap();
        mem.write_init(d1, b"bar!").unwrap();
        mem.write_init(iov, &d0.to_le_bytes()).unwrap();
        mem.write_init(iov + 8, &3u64.to_le_bytes()).unwrap();
        mem.write_init(iov + 16, &d1.to_le_bytes()).unwrap();
        mem.write_init(iov + 24, &4u64.to_le_bytes()).unwrap();

        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Writev,
                [1, iov, 2, 0, 0, 0]
            ),
            7
        );
        // (Written off-thread: wait for the host to have it.)
        k.host_out.drain();
        assert_eq!(&*cap.lock().unwrap(), b"foobar!");
    }

    #[test]
    fn pipe_write_read_and_dup() {
        let (k, mut mem, mut v, mut cx) = setup();
        let fds = 0x1_0000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Pipe2,
                [fds, 0, 0, 0, 0, 0]
            ),
            0
        );
        let rfd = u64::from(mem.read_u32(fds).unwrap());
        let wfd = u64::from(mem.read_u32(fds + 4).unwrap());
        assert!(rfd >= 3 && wfd >= 3 && rfd != wfd);

        let msg = 0x1_1000;
        mem.write_init(msg, b"pipe!").unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [wfd, msg, 5, 0, 0, 0]
            ),
            5
        );

        let dfd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Dup,
            [rfd, 0, 0, 0, 0, 0],
        );
        assert!(dfd >= 3);
        let buf = 0x1_2000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [dfd as u64, buf, 5, 0, 0, 0]
            ),
            5
        );
        assert_eq!(mem.read_vec(buf, 5).unwrap(), b"pipe!");

        // drained + writer still open -> blocks (returns 0 with the block flag)
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [rfd, buf, 5, 0, 0, 0]
            ),
            0
        );
        assert!(cx.block);
    }

    #[test]
    fn read_from_stdin() {
        let (mut k, mut mem, mut v, mut cx) = setup();
        k.set_stdin(Box::new(std::io::Cursor::new(b"piped".to_vec())));
        let buf = 0x1_0000;
        let mut read = || {
            cx.block = false;
            let r = call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [0, buf, 5, 0, 0, 0],
            );
            (!cx.block).then_some(r)
        };
        // Issued again if the host's answer wasn't there yet.
        let r = (0..5000).find_map(|_| {
            read().or_else(|| {
                std::thread::sleep(std::time::Duration::from_millis(1));
                None
            })
        });
        assert_eq!(r, Some(5));
        assert_eq!(mem.read_vec(buf, 5).unwrap(), b"piped");
    }

    #[test]
    fn getrandom_fills_buffer() {
        let (k, mut mem, mut v, mut cx) = setup();
        let buf = 0x1_0000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Getrandom,
                [buf, 16, 0, 0, 0, 0]
            ),
            16
        );
        assert!(mem.read_vec(buf, 16).unwrap().iter().any(|&b| b != 0));
    }

    #[test]
    fn clone_makes_a_child_and_wait4_reaps_it() {
        let (k, mut mem, mut v, mut cx) = setup();
        // clone(flags=0, stack=0, ...) -> child pid
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x11, 0, 0, 0, 0, 0],
        );
        assert_eq!(child, 2, "first child is pid 2");
        assert_eq!(
            k.shared.lock().unwrap().procs.len(),
            1,
            "child pushed to the process table"
        );

        // no zombie yet -> wait4 blocks
        let ws = 0x1_0000;
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Wait4,
            [child as u64, ws, 0, 0, 0, 0],
        );
        assert!(cx.block, "wait4 blocks while the child is alive");

        // make the child a zombie (exit code 7), then wait4 reaps it.
        if let Some(Some(p)) = k
            .shared
            .lock()
            .unwrap()
            .procs
            .iter_mut()
            .find(|s| s.as_ref().is_some_and(|p| p.info.pid == 2))
        {
            p.info.run = RunState::Zombie(ExitCause::Exited(7));
        }
        let reaped = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Wait4,
            [child as u64, ws, 0, 0, 0, 0],
        );
        assert_eq!(reaped, 2);
        // WIFEXITED status: (code & 0xff) << 8
        assert_eq!(mem.read_u32(ws).unwrap(), 7 << 8);
    }

    /// A dead child still out on the CPU it died on (no vcpu back in its
    /// slot yet) isn't reaped from under that CPU, nor is its parent told
    /// there is none to reap: the wait runs again, `WNOHANG` or not, and
    /// finds it once the CPU has let go.
    #[test]
    fn a_wait_for_a_dead_child_still_on_its_cpu_runs_again_and_finds_it() {
        let (k, mut mem, mut v, mut cx) = setup();
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x11, 0, 0, 0, 0, 0],
        );
        assert_eq!(child, 2);
        let slot = |k: &Kernel, f: &mut dyn FnMut(&mut Process)| {
            let mut sh = k.shared.lock().unwrap();
            f(sh.procs
                .iter_mut()
                .flatten()
                .find(|p| p.info.pid == 2)
                .unwrap());
        };
        // Dead, and dispatched to a CPU that hasn't given its vcpu back.
        let mut out = None;
        slot(&k, &mut |p| {
            p.info.run = RunState::Zombie(ExitCause::Exited(7));
            out = p.vcpu.take();
        });
        const WNOHANG: u64 = 1;
        const WEXITED: u64 = 4;
        let (ws, si) = (0x1_0000, 0x1_0100);
        for wait in [
            (Sysno::Wait4, [child as u64, ws, WNOHANG, 0, 0, 0]),
            (Sysno::Wait4, [child as u64, ws, 0, 0, 0, 0]),
            (
                Sysno::Waitid,
                [1, child as u64, si, WEXITED | WNOHANG, 0, 0],
            ),
        ] {
            cx.block = false;
            cx.yield_now = false;
            call(&k, &mut cx, &mut mem, &mut v, wait.0, wait.1);
            assert!(cx.block && cx.yield_now, "{:?} runs again", wait.0);
            assert_eq!(k.shared.lock().unwrap().procs.iter().flatten().count(), 1);
        }
        // Its CPU has let go: found, by the call that said not to wait.
        slot(&k, &mut |p| p.vcpu = out.take());
        cx.block = false;
        cx.yield_now = false;
        let reaped = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Wait4,
            [child as u64, ws, WNOHANG, 0, 0, 0],
        );
        assert_eq!(reaped, 2);
        assert!(!cx.block);
        assert_eq!(mem.read_u32(ws).unwrap(), 7 << 8);
    }

    #[test]
    fn wait4_encodes_a_signal_death_as_wifsignaled() {
        let (k, mut mem, mut v, mut cx) = setup();
        // A child (pid 2) of the caller, killed by SIGKILL (9).
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0, 0, 0, 0, 0, 0],
        );
        assert_eq!(child, 2);
        if let Some(Some(p)) = k
            .shared
            .lock()
            .unwrap()
            .procs
            .iter_mut()
            .find(|s| s.as_ref().is_some_and(|p| p.info.pid == 2))
        {
            p.info.run = RunState::Zombie(ExitCause::Signaled(9));
        }
        let ws = 0x1_0000;
        let reaped = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Wait4,
            [child as u64, ws, 0, 0, 0, 0],
        );
        assert_eq!(reaped, 2);
        // WIFSIGNALED: the low 7 bits are the signal, no (code << 8) exit part.
        let status = mem.read_u32(ws).unwrap();
        assert_eq!(status & 0x7f, 9, "termsig should be SIGKILL");
        assert_eq!(
            status & 0xff00,
            0,
            "no WIFEXITED exit code for a signal death"
        );
    }

    /// A child still finishing its exit on another CPU — its slot holds the
    /// SMP stand-in, which `exit_group` marked a zombie — isn't reapable until
    /// it checks back in. Reaping it freed the slot for the next `fork`, and
    /// the check-in then overwrote that new child with the old one's zombie:
    /// the parent's next `waitpid` got ECHILD (rlimits on CI, 3 CPUs).
    #[test]
    fn a_child_still_exiting_on_another_cpu_is_not_reaped_yet() {
        const WNOHANG: u64 = 1;
        let (k, mut mem, mut v, mut cx) = setup();
        let child = call(&k, &mut cx, &mut mem, &mut v, Sysno::Clone, [0; 6]);
        assert_eq!(child, 2);
        let mark = |in_flight: bool| {
            for p in k.shared.lock().unwrap().procs.iter_mut().flatten() {
                if p.info.pid == 2 {
                    p.info.run = RunState::Zombie(ExitCause::Exited(3));
                    p.info.in_flight = in_flight;
                }
            }
        };
        mark(true);
        let ws = 0x1_0000;
        let wait = |cx: &mut ServiceCtx, mem: &mut GuestMemory, v: &mut _, opts: u64| {
            call(
                &k,
                cx,
                mem,
                v,
                Sysno::Wait4,
                [child as u64, ws, opts, 0, 0, 0],
            )
        };
        assert_eq!(
            wait(&mut cx, &mut mem, &mut v, WNOHANG),
            0,
            "still there, not reaped"
        );
        let mut info = [0u8; 128];
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Waitid,
            [1, child as u64, 0x1_0100, 4 | WNOHANG, 0, 0],
        );
        assert_eq!(r, 0);
        mem.read(0x1_0100, &mut info).unwrap();
        assert_eq!(
            &info[16..20],
            &[0; 4],
            "waitid reports no child yet (si_pid 0)"
        );
        // Checked back in: now it's reaped, with its status.
        mark(false);
        assert_eq!(wait(&mut cx, &mut mem, &mut v, 0), 2);
        assert_eq!(mem.read_u32(ws).unwrap(), 3 << 8);
    }

    /// Helper: set a table process's `run` state, by pid.
    fn set_run(k: &Kernel, pid: i32, run: RunState) {
        for slot in k.shared.lock().unwrap().procs.iter_mut().flatten() {
            if slot.info.pid == pid {
                slot.info.run = run;
            }
        }
    }

    /// Helper: read a table process's fields, by pid.
    fn proc_field<T>(k: &Kernel, pid: i32, f: impl Fn(&ProcInfo) -> T) -> T {
        for slot in k.shared.lock().unwrap().procs.iter().flatten() {
            if slot.info.pid == pid {
                return f(&slot.info);
            }
        }
        panic!("no proc pid {pid}");
    }

    #[test]
    fn sigstop_delivery_stops_the_task_and_notifies_the_parent() {
        // The current task is a child (pid 2, ppid 1) with a parent in the table.
        let (k, mut mem, mut v, mut cx) = setup();
        k.shared
            .lock()
            .unwrap()
            .procs
            .push(Some(make_proc(1, 1, 0, false)));
        // The parent blocks SIGCHLD, so it stays pending to be seen (at its
        // default and unblocked, it would be discarded as it's sent).
        k.shared.lock().unwrap().procs[0]
            .as_mut()
            .unwrap()
            .info
            .blocked = 1 << (17 - 1);
        cx.cur.pid = 2;
        cx.cur.ppid = 1;
        // SIGSTOP (19) pending → deliver_pending_signals stops it (uncatchable).
        cx.cur.pending = 1 << (19 - 1);
        k.deliver_pending_signals(&mut cx, &mut v, &mut mem);
        assert!(
            matches!(cx.cur.run, RunState::Stopped(19)),
            "SIGSTOP stops the task"
        );
        assert!(!cx.cur.stop_reported, "a fresh stop is unreported");
        // The parent got SIGCHLD (17) posted and was unparked.
        assert_eq!(
            proc_field(&k, 1, |p| p.pending) & (1 << (17 - 1)),
            1 << (17 - 1)
        );
        assert!(!proc_field(&k, 1, |p| p.parked));
    }

    #[test]
    fn sigtstp_disposition_governs_whether_it_stops() {
        // SIGTSTP (20) is a *catchable* stop: at SIG_IGN it is dropped, not a
        // stop (the stop guard only fires at SIG_DFL / for SIGSTOP). SIGSTOP,
        // by contrast, always stops regardless of disposition.
        let (k, mut mem, mut v, mut cx) = setup();
        const SIG_IGN: u64 = 1;
        // SIGTSTP ignored → dropped, task stays Running.
        cx.cur.handlers.set(
            20,
            SigAction {
                handler: SIG_IGN,
                flags: 0,
                restorer: 0,
                mask: 0,
            },
        );
        cx.cur.pending = 1 << (20 - 1);
        k.deliver_pending_signals(&mut cx, &mut v, &mut mem);
        assert!(
            matches!(cx.cur.run, RunState::Running),
            "an ignored SIGTSTP does not stop"
        );
        assert_eq!(cx.cur.pending & (1 << (20 - 1)), 0, "and is dropped");
        // SIGTSTP at SIG_DFL → stop.
        cx.cur.handlers.set(20, SigAction::default());
        cx.cur.pending = 1 << (20 - 1);
        k.deliver_pending_signals(&mut cx, &mut v, &mut mem);
        assert!(
            matches!(cx.cur.run, RunState::Stopped(20)),
            "a default SIGTSTP stops"
        );
    }

    #[test]
    fn wait4_wuntraced_reports_a_stopped_child_then_latches() {
        let (k, mut mem, mut v, mut cx) = setup();
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0, 0, 0, 0, 0, 0],
        );
        assert_eq!(child, 2);
        set_run(&k, 2, RunState::Stopped(19));
        let ws = 0x1_0000;
        // WUNTRACED (0x2): WIFSTOPPED, WSTOPSIG == 19, child NOT reaped.
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Wait4,
            [child as u64, ws, 2, 0, 0, 0],
        );
        assert_eq!(r, 2);
        let st = mem.read_u32(ws).unwrap();
        assert_eq!(st & 0xff, 0x7f, "WIFSTOPPED");
        assert_eq!((st >> 8) & 0xff, 19, "WSTOPSIG == SIGSTOP");
        assert!(
            proc_field(&k, 2, |p| p.stop_reported),
            "the stop is latched"
        );
        // A second WUNTRACED wait doesn't re-report the same stop — it blocks.
        cx.block = false;
        let r2 = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Wait4,
            [child as u64, ws, 2, 0, 0, 0],
        );
        assert_eq!(r2, 0);
        assert!(cx.block, "an already-reported stop doesn't re-report");
    }

    #[test]
    fn sigcont_resumes_a_stopped_child_and_wcontinued_reports_it() {
        let (k, mut mem, mut v, mut cx) = setup();
        cx.cur.blocked = 1 << (17 - 1); // keep SIGCHLD pending to be seen
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0, 0, 0, 0, 0, 0],
        );
        assert_eq!(child, 2);
        set_run(&k, 2, RunState::Stopped(19));
        // kill(child, SIGCONT=18) resumes it and latches "continued".
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Kill,
                [2, 18, 0, 0, 0, 0]
            ),
            0
        );
        assert!(
            matches!(proc_field(&k, 2, |p| p.run), RunState::Running),
            "SIGCONT resumes"
        );
        assert!(proc_field(&k, 2, |p| p.continued), "continued latched");
        assert!(!proc_field(&k, 2, |p| p.parked), "and it's runnable again");
        // The parent (pid 1, the current task) got SIGCHLD from the resume.
        assert_eq!(cx.cur.pending & (1 << (17 - 1)), 1 << (17 - 1));
        // WCONTINUED (0x8): WIFCONTINUED == 0xffff, latch cleared, not reaped.
        let ws = 0x1_0000;
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Wait4,
            [child as u64, ws, 8, 0, 0, 0],
        );
        assert_eq!(r, 2);
        assert_eq!(mem.read_u32(ws).unwrap(), 0xffff, "WIFCONTINUED");
        assert!(
            !proc_field(&k, 2, |p| p.continued),
            "continued cleared after report"
        );
    }

    #[test]
    fn waitid_reports_stop_and_continue_via_siginfo() {
        let (k, mut mem, mut v, mut cx) = setup();
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0, 0, 0, 0, 0, 0],
        );
        assert_eq!(child, 2);
        set_run(&k, 2, RunState::Stopped(19));
        let si = 0x1_0000;
        const P_PID: u64 = 1;
        const WSTOPPED: u64 = 2;
        const WCONTINUED: u64 = 8;
        const WNOWAIT: u64 = 0x0100_0000;
        // WNOWAIT stop report: CLD_STOPPED(5), si_status=19, and NOT latched.
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Waitid,
            [P_PID, 2, si, WSTOPPED | WNOWAIT, 0, 0],
        );
        assert_eq!(r, 0);
        assert_eq!(mem.read_u32(si).unwrap(), 17, "si_signo == SIGCHLD");
        assert_eq!(mem.read_u32(si + 8).unwrap(), 5, "si_code == CLD_STOPPED");
        assert_eq!(mem.read_u32(si + 16).unwrap(), 2, "si_pid == child");
        assert_eq!(mem.read_u32(si + 24).unwrap(), 19, "si_status == SIGSTOP");
        assert!(
            !proc_field(&k, 2, |p| p.stop_reported),
            "WNOWAIT does not latch"
        );
        // Now a real (non-WNOWAIT) WSTOPPED wait latches it.
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Waitid,
            [P_PID, 2, si, WSTOPPED, 0, 0],
        );
        assert!(proc_field(&k, 2, |p| p.stop_reported));
        // Continue it and report CLD_CONTINUED(6), si_status = SIGCONT(18).
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Kill,
            [2, 18, 0, 0, 0, 0],
        );
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Waitid,
            [P_PID, 2, si, WCONTINUED, 0, 0],
        );
        assert_eq!(r, 0);
        assert_eq!(mem.read_u32(si + 8).unwrap(), 6, "si_code == CLD_CONTINUED");
        assert_eq!(mem.read_u32(si + 24).unwrap(), 18, "si_status == SIGCONT");
    }

    #[test]
    fn stop_and_cont_pending_bits_annihilate() {
        // Posting SIGCONT clears a pending stop; posting a stop clears pending CONT.
        let (k, mut mem, mut v, mut cx) = setup();
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0, 0, 0, 0, 0, 0],
        );
        assert_eq!(child, 2);
        // Pending SIGTSTP(20), then SIGCONT(18) cancels it.
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Kill,
            [2, 20, 0, 0, 0, 0],
        );
        assert_eq!(
            proc_field(&k, 2, |p| p.pending) & (1 << (20 - 1)),
            1 << (20 - 1)
        );
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Kill,
            [2, 18, 0, 0, 0, 0],
        );
        assert_eq!(
            proc_field(&k, 2, |p| p.pending) & (1 << (20 - 1)),
            0,
            "SIGCONT cancels the pending stop"
        );
        // Pending SIGCONT(18), then SIGSTOP(19) cancels it.
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Kill,
            [2, 18, 0, 0, 0, 0],
        );
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Kill,
            [2, 19, 0, 0, 0, 0],
        );
        assert_eq!(
            proc_field(&k, 2, |p| p.pending) & (1 << (18 - 1)),
            0,
            "a stop cancels the pending SIGCONT"
        );
    }

    #[test]
    fn vfork_copies_the_address_space_but_a_thread_shares_it() {
        // vfork = CLONE_VM | CLONE_VFORK (no CLONE_THREAD). Real Linux lets the
        // child borrow the parent's mm until it execs, but this kernel's execve
        // replaces the space in place, so a shared slot would be clobbered out
        // from under the parent (vi/sh fighting for the console). vfork must get
        // its own copied space; only genuine threads keep sharing.
        const CLONE_VM: u64 = 0x0000_0100;
        const CLONE_VFORK: u64 = 0x0000_4000;
        const CLONE_THREAD: u64 = 0x0001_0000;

        // Give the parent a real address-space slot at index 0.
        let (k, mut mem, mut v, mut cx) = setup();
        k.shared
            .lock()
            .unwrap()
            .spaces
            .push(Arc::new(Mutex::new(mem.fork())));

        cx.cur.mm = 0;

        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [CLONE_VM | CLONE_VFORK, 0, 0, 0, 0, 0],
        );
        let cmm = k
            .shared
            .lock()
            .unwrap()
            .procs
            .iter()
            .flatten()
            .find(|p| p.info.pid == child as i32)
            .unwrap()
            .info
            .mm;
        assert_ne!(
            cmm, cx.cur.mm,
            "vfork child gets its own copied address space"
        );

        let thread = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [CLONE_VM | CLONE_THREAD | 0x800, 0, 0, 0, 0, 0],
        );
        let tmm = k
            .shared
            .lock()
            .unwrap()
            .procs
            .iter()
            .flatten()
            .find(|p| p.info.pid == thread as i32)
            .unwrap()
            .info
            .mm;
        assert_eq!(
            tmm, cx.cur.mm,
            "a real thread shares the caller's address space"
        );
    }

    /// Build a bare task record for scheduler/thread-table tests.
    fn make_proc(pid: i32, tgid: i32, mm: usize, is_thread: bool) -> Process {
        let mut info = ProcInfo {
            pid,
            tgid,
            is_thread,
            mm,
            ..ProcInfo::default()
        };
        info.run = RunState::Running;
        Process {
            vcpu: Some(Box::new(DummyVcpu)),
            info,
        }
    }

    #[test]
    fn getpid_is_tgid_gettid_is_pid() {
        let (k, mut mem, mut v, mut cx) = setup();
        cx.cur.pid = 7; // a thread's tid
        cx.cur.tgid = 1; // its process
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Getpid, [0; 6]),
            1
        );
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Gettid, [0; 6]),
            7
        );
    }

    #[test]
    fn clone_thread_shares_tgid_and_address_space() {
        let (k, mut mem, mut v, mut cx) = setup();
        // CLONE_VM | CLONE_THREAD | CLONE_SETTLS
        let flags = 0x0000_0100 | 0x0000_0800 | 0x0001_0000 | 0x0008_0000;
        let tid = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [flags, 0x2_0000, 0, 0xdead_beef, 0, 0],
        );
        assert_eq!(tid, 2, "new thread gets a fresh tid");
        let sh = k.shared.lock().unwrap();
        let spaces_before = sh.spaces.len();
        let child = sh
            .procs
            .iter()
            .flatten()
            .find(|p| p.info.pid == 2)
            .expect("thread in table");
        assert!(child.info.is_thread);
        assert_eq!(child.info.tgid, cx.cur.tgid, "thread shares the tgid");
        assert_eq!(child.info.mm, cx.cur.mm, "thread shares the address space");
        assert_eq!(
            spaces_before,
            sh.spaces.len(),
            "CLONE_VM does not allocate a new address space"
        );
    }

    #[test]
    fn fork_gets_its_own_address_space() {
        let (k, mut mem, mut v, mut cx) = setup();
        // Put the parent's space in the table (as run() would).
        k.shared
            .lock()
            .unwrap()
            .spaces
            .push(Arc::new(Mutex::new(GuestMemory::new(0x1_0000, PAGE))));
        cx.cur.mm = 0;
        let before = k.shared.lock().unwrap().spaces.len();
        // flags = SIGCHLD only (a plain fork), no CLONE_VM.
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x11, 0, 0, 0, 0, 0],
        );
        assert_eq!(child, 2);
        let sh = k.shared.lock().unwrap();
        let c = sh.procs.iter().flatten().find(|p| p.info.pid == 2).unwrap();
        assert!(!c.info.is_thread);
        assert_eq!(c.info.tgid, 2, "a forked process is its own group");
        assert_ne!(c.info.mm, cx.cur.mm, "fork copies the address space");
        assert_eq!(sh.spaces.len(), before + 1);
    }

    #[test]
    fn clone_records_the_exit_signal_and_thread_has_none() {
        let (k, mut mem, mut v, mut cx) = setup();
        // A plain fork (flags = SIGCHLD in the low byte) must record SIGCHLD (17).
        let c1 = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x11, 0, 0, 0, 0, 0],
        );
        // A clone requesting SIGUSR1 (10) as the exit signal records exactly that.
        let c2 = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [10, 0, 0, 0, 0, 0],
        );
        // A thread (CLONE_VM|CLONE_THREAD) has no exit signal at all.
        let t = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x0000_0100 | 0x0000_0800 | 0x0001_0000, 0, 0, 0, 0, 0],
        );
        let sh = k.shared.lock().unwrap();
        let sig = |pid: i64| {
            sh.procs
                .iter()
                .flatten()
                .find(|p| i64::from(p.info.pid) == pid)
                .unwrap()
                .info
                .exit_signal
        };
        assert_eq!(sig(c1), 17, "fork signals SIGCHLD");
        assert_eq!(sig(c2), 10, "clone honors a custom exit signal");
        assert_eq!(sig(t), 0, "a thread has no exit signal");
    }

    #[test]
    fn exiting_child_posts_its_exit_signal_to_the_parent() {
        let (k, mut mem, mut v, mut cx) = setup();
        // A parent process (pid 100) sits parked in the table waiting on a child.
        {
            let mut sh = k.shared.lock().unwrap();
            let mut parent = make_proc(100, 100, 0, false);
            parent.info.parked = true;
            sh.procs.push(Some(parent));
        }
        // The running task is that child: pid 200, parent 100, exit signal SIGUSR1.
        cx.cur.pid = 200;
        cx.cur.tgid = 200;
        cx.cur.ppid = 100;
        cx.cur.exit_signal = 10; // SIGUSR1
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Exit,
            [0, 0, 0, 0, 0, 0],
        );
        let sh = k.shared.lock().unwrap();
        let parent = sh
            .procs
            .iter()
            .flatten()
            .find(|p| p.info.pid == 100)
            .unwrap();
        assert!(
            parent.info.pending & (1 << (10 - 1)) != 0,
            "parent gets SIGUSR1, not SIGCHLD"
        );
        assert!(
            parent.info.pending & (1 << (17 - 1)) == 0,
            "no spurious SIGCHLD"
        );
        assert!(
            !parent.info.parked,
            "the parent is unparked so its wait re-checks"
        );
    }

    #[test]
    fn clone_parent_makes_the_child_a_sibling() {
        let (k, mut mem, mut v, mut cx) = setup();
        // The caller (pid 1) itself has a parent (pid 50).
        cx.cur.ppid = 50;
        const CLONE_PARENT: u64 = 0x0000_8000;
        // A plain fork's child is parented to the caller...
        let plain = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x11, 0, 0, 0, 0, 0],
        );
        // ...but CLONE_PARENT parents the child to the caller's parent (a sibling).
        let sib = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [CLONE_PARENT | 0x11, 0, 0, 0, 0, 0],
        );
        let sh = k.shared.lock().unwrap();
        let ppid = |pid: i64| {
            sh.procs
                .iter()
                .flatten()
                .find(|p| i64::from(p.info.pid) == pid)
                .unwrap()
                .info
                .ppid
        };
        assert_eq!(ppid(plain), 1, "a plain fork's parent is the caller");
        assert_eq!(
            ppid(sib),
            50,
            "CLONE_PARENT reparents to the caller's parent"
        );
    }

    #[test]
    fn clone_fs_shares_the_cwd_slot_a_fork_copies_it() {
        let (k, mut mem, mut v, mut cx) = setup();
        // Seed the caller's cwd slot (index 0) so a fork's fresh slot is distinct.
        k.shared.lock().unwrap().cwd_tables.push(Some(FsCtx {
            cwd: OpenPath::root(),
            umask: 0o022,
            root: OpenPath::root(),
        }));
        cx.cur.fs = 0;
        const CLONE_FS: u64 = 0x0000_0200;
        let shared = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [CLONE_FS | 0x11, 0, 0, 0, 0, 0],
        );
        let forked = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x11, 0, 0, 0, 0, 0],
        );
        let sh = k.shared.lock().unwrap();
        let fs = |pid: i64| {
            sh.procs
                .iter()
                .flatten()
                .find(|p| i64::from(p.info.pid) == pid)
                .unwrap()
                .info
                .fs
        };
        assert_eq!(fs(shared), 0, "CLONE_FS shares the caller's cwd slot");
        assert_ne!(fs(forked), 0, "a fork gets its own cwd slot");
    }

    /// The disposition of `sig` as task `pid` sees it.
    fn handler_of(k: &Kernel, pid: i64, sig: usize) -> u64 {
        let sh = k.shared.lock().unwrap();
        let p = sh.procs.iter().flatten();
        let mut p = p.filter(|p| i64::from(p.info.pid) == pid);
        p.next().unwrap().info.handlers.get(sig).handler
    }

    fn caught(handler: u64) -> SigAction {
        SigAction {
            handler,
            flags: SA_RESTART,
            ..SigAction::default()
        }
    }

    /// Mark `pid` a zombie, as its exit would.
    fn zombify(k: &Kernel, pid: i64) {
        let mut sh = k.shared.lock().unwrap();
        let p = sh.procs.iter_mut().flatten();
        let mut p = p.filter(|p| i64::from(p.info.pid) == pid);
        p.next().unwrap().info.run = RunState::Zombie(ExitCause::Exited(0));
    }

    fn task_exists(k: &Kernel, pid: i64) -> bool {
        let sh = k.shared.lock().unwrap();
        let mut tasks = sh.procs.iter().flatten();
        tasks.any(|p| i64::from(p.info.pid) == pid)
    }

    #[test]
    fn a_task_limit_counts_only_tasks_that_can_still_be_waited_for() {
        let (k, mut mem, mut v, mut cx) = setup();
        let mut limits = crate::limits::Limits::for_this_host();
        limits.tasks = 3;
        let mut k = k;
        k.set_limits(limits);
        const THREAD: u64 = 0x100 | 0x800 | 0x1_0000;
        let mut clone = |k: &Kernel, flags: u64| {
            call(
                k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Clone,
                [flags, 0, 0, 0, 0, 0],
            )
        };
        let (a, b) = (clone(&k, 0x11), clone(&k, 0x11));
        let thread = clone(&k, THREAD);
        assert!(a > 0 && b > 0 && thread > 0);
        assert_eq!(clone(&k, 0x11), err(Errno::EAGAIN), "at the limit");
        assert_eq!(clone(&k, THREAD), err(Errno::EAGAIN));
        // A zombie child still counts: its parent may yet wait for it.
        zombify(&k, a);
        assert_eq!(clone(&k, 0x11), err(Errno::EAGAIN));
        assert!(task_exists(&k, a));
        // A finished thread doesn't: nothing can wait for it.
        zombify(&k, thread);
        assert!(clone(&k, 0x11) > 0);
        assert!(!task_exists(&k, thread));
    }

    #[test]
    fn ignoring_sigchld_means_children_do_not_linger_as_zombies() {
        let (k, mut mem, mut v, mut cx) = setup();
        let mut limits = crate::limits::Limits::for_this_host();
        limits.tasks = 2;
        let mut k = k;
        k.set_limits(limits);
        let mut clone = |k: &Kernel, cx: &mut ServiceCtx| {
            let args = [0x11, 0, 0, 0, 0, 0];
            call(k, cx, &mut mem, &mut v, Sysno::Clone, args)
        };
        let child = clone(&k, &mut cx);
        cx.cur.handlers.set(
            17,
            SigAction {
                handler: 1, // SIG_IGN
                ..SigAction::default()
            },
        );
        assert!(clone(&k, &mut cx) > 0);
        zombify(&k, child);
        assert!(clone(&k, &mut cx) > 0, "the zombie made way");
        assert!(!task_exists(&k, child));
    }

    #[test]
    fn a_finished_tasks_table_slots_are_reused() {
        let (k, mut mem, mut v, mut cx) = setup();
        let args = [0x11, 0, 0, 0, 0, 0];
        // This test's caller isn't in the tables, so the first child lands on the
        // slots it claims to use. Settle past that before measuring.
        for _ in 0..2 {
            let settle = call(&k, &mut cx, &mut mem, &mut v, Sysno::Clone, args);
            k.shared.lock().unwrap().remove_task(settle as i32, &cx);
        }
        let sizes = |k: &Kernel| {
            let sh = k.shared.lock().unwrap();
            (
                sh.procs.len(),
                sh.spaces.len(),
                sh.mmap_areas.len(),
                sh.file_tables.len(),
                sh.cwd_tables.len(),
            )
        };
        let slots = sizes(&k);
        for _ in 0..20 {
            let child = call(&k, &mut cx, &mut mem, &mut v, Sysno::Clone, args);
            k.shared.lock().unwrap().remove_task(child as i32, &cx);
        }
        assert_eq!(sizes(&k), slots);
    }

    #[test]
    fn task_ids_wrap_around_and_skip_ones_in_use() {
        let (k, mut mem, mut v, mut cx) = setup();
        let args = [0x11, 0, 0, 0, 0, 0];
        let child = call(&k, &mut cx, &mut mem, &mut v, Sysno::Clone, args);
        k.shared.lock().unwrap().next_pid = (1 << 22) - 1;
        let last = call(&k, &mut cx, &mut mem, &mut v, Sysno::Clone, args);
        assert_eq!(last, (1 << 22) - 1);
        // Wraps to the bottom, and steps over the child still alive there.
        k.shared.lock().unwrap().next_pid = child as i32;
        let next = call(&k, &mut cx, &mut mem, &mut v, Sysno::Clone, args);
        assert_eq!(next, child + 1);
    }

    #[test]
    fn rlimits_are_shared_by_threads_and_copied_by_fork() {
        let (k, mut mem, mut v, mut cx) = setup();
        const THREAD: u64 = 0x100 | 0x800 | 0x1_0000;
        let thread = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [THREAD, 0, 0, 0, 0, 0],
        );
        let forked = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x11, 0, 0, 0, 0, 0],
        );
        cx.cur.rlimits.set(sys_misc::RLIMIT_CPU, (5, 6));
        let limit_of = |pid: i64| {
            let sh = k.shared.lock().unwrap();
            let mut p = sh
                .procs
                .iter()
                .flatten()
                .filter(|p| i64::from(p.info.pid) == pid);
            p.next().unwrap().info.rlimits.get(sys_misc::RLIMIT_CPU)
        };
        assert_eq!(limit_of(thread), (5, 6));
        assert_ne!(limit_of(forked), (5, 6));
    }

    #[test]
    fn cpu_time_raises_sigxcpu_once_a_second_then_sigkill() {
        const SEC: u64 = 1_000_000_000;
        let limits = RLimits::default();
        limits.set(sys_misc::RLIMIT_CPU, (2, 4));
        assert_eq!(limits.charge_cpu(SEC), (SEC, None));
        assert_eq!(limits.charge_cpu(SEC).1, Some(SIGXCPU));
        // The soft limit moves on a second, as getrlimit then shows.
        assert_eq!(limits.get(sys_misc::RLIMIT_CPU), (3, 4));
        assert_eq!(limits.charge_cpu(SEC / 2).1, None, "not again this second");
        assert_eq!(limits.charge_cpu(SEC / 2).1, Some(SIGXCPU));
        assert_eq!(limits.charge_cpu(SEC).1, Some(9));
    }

    #[test]
    fn a_vm_time_limit_kills_every_task_once() {
        let (mut k, mut mem, mut v, mut cx) = setup();
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x11, 0, 0, 0, 0, 0],
        );
        let mut limits = crate::limits::Limits::for_this_host();
        limits.wall_time = Some(std::time::Duration::from_secs(3600));
        limits.cpu_time = Some(std::time::Duration::from_secs(1));
        k.set_limits(limits);
        let pending = |k: &Kernel| {
            let sh = k.shared.lock().unwrap();
            let mut p = sh
                .procs
                .iter()
                .flatten()
                .filter(|p| i64::from(p.info.pid) == child);
            p.next().unwrap().info.pending
        };
        k.enforce_time_limits(&mut k.shared.lock().unwrap());
        assert!(!k.time_limit_reached(), "still within both");
        assert_eq!(pending(&k) & (1 << 8), 0);
        k.charge_cpu_time(&mut cx, 2_000_000_000);
        k.enforce_time_limits(&mut k.shared.lock().unwrap());
        assert!(k.time_limit_reached());
        assert_ne!(pending(&k) & (1 << 8), 0, "SIGKILL is pending");
    }

    #[test]
    fn a_cgroup_weight_scales_fair_scheduling_time_and_a_quota_holds_the_task() {
        let (_k, _mem, _v, mut cx) = setup();
        let p = &mut cx.cur;
        charge_vruntime(p, 1_000_000);
        assert_eq!(p.vruntime, 1_000_000, "the root's weight");
        p.cg_scale = crate::fs::cgroupfs::UNSCALED / 4; // cpu.weight 400
        charge_vruntime(p, 1_000_000);
        assert_eq!(p.vruntime, 1_250_000);
        assert!(!p.held());
        p.throttled_until = Some(poll::now_ns() + 1_000_000_000);
        assert!(p.held());
        assert_eq!(p.deadlines(), [p.throttled_until, None]);
        p.pending |= 1 << 8; // SIGKILL: runs, to die
        assert!(!p.held());
    }

    #[test]
    fn memory_high_penalties_follow_linux() {
        const MS: u128 = 1_000_000;
        // 3.125% over: 62.5 ms a batch; 6.25%: four times that.
        assert_eq!(memcg_high_delay(64, 1 << 15), Some(1000 * MS / 16));
        assert_eq!(memcg_high_delay(64, 1 << 16), Some(250 * MS));
        // Prorated to the batch; at most 2 s; nothing at 10 ms or less.
        assert_eq!(memcg_high_delay(32, 1 << 16), Some(125 * MS));
        assert_eq!(memcg_high_delay(64, 1 << 20), Some(2000 * MS));
        assert_eq!(memcg_high_delay(64, u64::MAX), Some(2000 * MS));
        assert_eq!(memcg_high_delay(64, 13_000), None);
        let mut p = ProcInfo {
            high_delay_until: Some(poll::now_ns() + 1_000_000_000),
            ..ProcInfo::default()
        };
        assert!(p.held());
        assert_eq!(p.deadlines(), [None, p.high_delay_until]);
        p.pending |= 1 << (9 - 1);
        assert!(!p.held(), "SIGKILL cuts it short");
    }

    #[test]
    fn rlimit_rttime_counts_real_time_cpu_until_the_task_blocks() {
        let (_k, _mem, _v, mut cx) = setup();
        let p = &mut cx.cur;
        p.rlimits.set(sys_misc::RLIMIT_RTTIME, (100_000, 300_000)); // 100 ms, 300 ms
        assert_eq!(charge_rt_time(p, 500_000_000, false), None, "fair class");
        p.sched_policy = 1; // SCHED_FIFO
        assert_eq!(charge_rt_time(p, 90_000_000, true), None);
        assert_eq!(
            charge_rt_time(p, 90_000_000, false),
            None,
            "blocking reset it"
        );
        assert_eq!(charge_rt_time(p, 20_000_000, false), Some(SIGXCPU));
        assert_eq!(p.rlimits.get(sys_misc::RLIMIT_RTTIME).0, 1_100_000);
        assert_eq!(
            charge_rt_time(p, 200_000_000, false),
            Some(9),
            "hard: SIGKILL"
        );
    }

    #[test]
    fn a_new_uts_namespace_copies_the_name_and_then_keeps_its_own() {
        let (k, mut mem, mut v, mut cx) = setup();
        let name = 0x1_0000;
        mem.write(name, b"first").unwrap();
        let set = [name, 5, 0, 0, 0, 0];
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Sethostname, set),
            0
        );
        let outer = cx.cur.ns.uts;
        let unshare = [ns::CLONE_NEWUTS, 0, 0, 0, 0, 0];
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Unshare, unshare),
            0
        );
        assert_ne!(cx.cur.ns.uts, outer);
        let hostname = |k: &Kernel, id: u32| k.shared.lock().unwrap().uts(id).hostname.clone();
        assert_eq!(hostname(&k, cx.cur.ns.uts), "first");
        mem.write(name, b"inner").unwrap();
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Sethostname, set),
            0
        );
        assert_eq!(hostname(&k, cx.cur.ns.uts), "inner");
        assert_eq!(hostname(&k, outer), "first");
    }

    #[test]
    fn new_namespaces_need_privilege_and_pid_ones_are_for_children() {
        let (k, mut mem, mut v, mut cx) = setup();
        let (pid_before, unshare) = (cx.cur.ns.pid, [ns::CLONE_NEWPID, 0, 0, 0, 0, 0]);
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Unshare, unshare),
            0
        );
        assert_eq!(cx.cur.ns.pid, pid_before, "the caller doesn't move");
        assert_ne!(cx.cur.ns.pid_for_children, pid_before);
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x11, 0, 0, 0, 0, 0],
        );
        {
            let sh = k.shared.lock().unwrap();
            let mut task = sh
                .procs
                .iter()
                .flatten()
                .filter(|p| i64::from(p.info.pid) == child);
            assert_eq!(task.next().unwrap().info.ns.pid, cx.cur.ns.pid_for_children);
        }
        // Threads can't straddle PID namespaces.
        let thread = [0x100 | 0x800 | 0x1_0000, 0, 0, 0, 0, 0];
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Clone, thread),
            err(Errno::EINVAL)
        );
        cx.cur.creds.euid = 1000;
        cx.cur.caps = crate::kernel::caps::CapSets::none();
        let uts = [ns::CLONE_NEWUTS, 0, 0, 0, 0, 0];
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Unshare, uts),
            err(Errno::EPERM)
        );
        let clone = [ns::CLONE_NEWUTS | 0x11, 0, 0, 0, 0, 0];
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Clone, clone),
            err(Errno::EPERM)
        );
    }

    #[test]
    fn threads_share_signal_handlers_live_a_fork_gets_a_copy() {
        let (k, mut mem, mut v, mut cx) = setup();
        const THREAD: u64 = 0x100 | 0x800 | 0x1_0000; // CLONE_VM|SIGHAND|THREAD
        cx.cur.handlers.set(10, caught(0x1000));
        let thread = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [THREAD, 0, 0, 0, 0, 0],
        );
        let forked = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x11, 0, 0, 0, 0, 0],
        );
        assert!(thread > 0 && forked > 0);
        assert_eq!(handler_of(&k, thread, 10), 0x1000, "inherited at clone");
        assert_eq!(handler_of(&k, forked, 10), 0x1000, "inherited at fork");

        // Installed by the parent after both exist: reaches the thread only.
        cx.cur.handlers.set(10, caught(0x2000));
        assert_eq!(handler_of(&k, thread, 10), 0x2000);
        assert_eq!(handler_of(&k, forked, 10), 0x1000);

        // And in the other direction: a thread's change reaches its siblings.
        {
            let sh = k.shared.lock().unwrap();
            let t = sh.procs.iter().flatten();
            let mut t = t.filter(|p| i64::from(p.info.pid) == thread);
            t.next().unwrap().info.handlers.set(12, caught(0x3000));
        }
        assert_eq!(cx.cur.handlers.get(12).handler, 0x3000);
    }

    #[test]
    fn rt_sigaction_in_one_thread_is_what_a_sibling_reads_back() {
        let (k, mut mem, mut v, mut cx) = setup();
        const THREAD: u64 = 0x100 | 0x800 | 0x1_0000;
        let thread = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [THREAD, 0, 0, 0, 0, 0],
        );
        let (act, old) = (0x1_0000, 0x1_0100);
        mem.write(act, &0x4000u64.to_le_bytes()).unwrap();
        let args = [10, act, 0, 8, 0, 0];
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::RtSigaction, args),
            0
        );
        assert_eq!(handler_of(&k, thread, 10), 0x4000);

        // Read it back through the syscall, as the sibling would.
        let sibling = {
            let sh = k.shared.lock().unwrap();
            let t = sh.procs.iter().flatten();
            let mut t = t.filter(|p| i64::from(p.info.pid) == thread);
            t.next().unwrap().info.clone()
        };
        let parent = std::mem::replace(&mut cx.cur, sibling);
        let args = [10, 0, old, 8, 0, 0];
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::RtSigaction, args),
            0
        );
        assert_eq!(mem.read_u64(old).unwrap(), 0x4000);
        cx.cur = parent;
    }

    #[test]
    fn reset_caught_keeps_ignored_signals_ignored() {
        let table = SigHand::default();
        table.set(2, caught(0x1000));
        table.set(
            3,
            SigAction {
                handler: 1, // SIG_IGN
                flags: SA_RESTART,
                ..SigAction::default()
            },
        );
        table.reset_caught();
        assert_eq!(table.get(2), SigAction::default());
        assert_eq!(table.get(3).handler, 1, "SIG_IGN survives");
        assert_eq!(table.get(3).flags, 0, "its flags don't");
    }

    #[test]
    fn a_private_copy_of_the_handler_table_is_independent() {
        let table = SigHand::default();
        table.set(2, caught(0x1000));
        let (shared, copy) = (table.clone(), table.private_copy());
        table.set(2, caught(0x2000));
        assert!(shared.same_table(&table));
        assert!(!copy.same_table(&table));
        assert_eq!(shared.get(2).handler, 0x2000);
        assert_eq!(copy.get(2).handler, 0x1000);
    }

    #[test]
    fn unshare_sighand_needs_a_table_nobody_else_is_using() {
        let (k, mut mem, mut v, mut cx) = setup();
        const CLONE_SIGHAND: u64 = 0x800;
        let unshare = [CLONE_SIGHAND, 0, 0, 0, 0, 0];
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Unshare, unshare),
            0,
            "nothing shares it yet"
        );
        // A non-thread sharing the table: CLONE_VM | CLONE_SIGHAND.
        let flags = 0x100 | CLONE_SIGHAND;
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [flags, 0, 0, 0, 0, 0],
        );
        assert!(child > 0);
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Unshare, unshare),
            err(Errno::EINVAL)
        );
    }

    #[test]
    fn clone_pidfd_yields_an_fd_that_polls_ready_after_the_child_exits() {
        let (k, mut mem, mut v, mut cx) = setup();
        const CLONE_PIDFD: u64 = 0x0000_1000;
        let pidfd_out = 0x1_0000; // where the kernel writes the pidfd number
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [CLONE_PIDFD | 0x11, 0, pidfd_out, 0, 0, 0],
        );
        let pidfd = u64::from(mem.read_u32(pidfd_out).unwrap());
        assert!(pidfd >= 3, "a real fd was allocated for the pidfd");
        // Poll it before the child exits: not ready.
        let pollfds = 0x1_2000;
        mem.write_init(pollfds, &(pidfd as u32).to_le_bytes())
            .unwrap();
        mem.write_init(pollfds + 4, &1u16.to_le_bytes()).unwrap(); // POLLIN
        mem.write_init(pollfds + 6, &0u16.to_le_bytes()).unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Poll,
                [pollfds, 1, 0, 0, 0, 0]
            ),
            0,
            "pidfd not ready while the child lives"
        );
        // The child exits (its proc stays in the table sharing mm, so nothing is
        // freed): drive its exit through a child ServiceCtx.
        let child_mm = k
            .shared
            .lock()
            .unwrap()
            .procs
            .iter()
            .flatten()
            .find(|p| i64::from(p.info.pid) == child)
            .unwrap()
            .info
            .mm;
        let mut cx_child = ServiceCtx::default();
        cx_child.cur.pid = child as i32;
        cx_child.cur.tgid = child as i32;
        cx_child.cur.ppid = 1;
        cx_child.cur.mm = child_mm;
        call(
            &k,
            &mut cx_child,
            &mut mem,
            &mut v,
            Sysno::Exit,
            [0, 0, 0, 0, 0, 0],
        );
        // Now the pidfd is POLLIN-readable.
        mem.write_init(pollfds + 6, &0u16.to_le_bytes()).unwrap();
        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Poll,
            [pollfds, 1, 0, 0, 0, 0],
        );
        assert_eq!(n, 1, "pidfd is ready once the child exits");
        assert_eq!(
            mem.read_vec(pollfds + 6, 2).unwrap(),
            1u16.to_le_bytes(),
            "revents = POLLIN"
        );
    }

    #[test]
    fn clone_rejects_an_unknown_flag_bit() {
        let (k, mut mem, mut v, mut cx) = setup();
        // Bit 34 (0x4_0000_0000) is above every defined clone flag.
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x4_0000_0000, 0, 0, 0, 0, 0],
        );
        assert_eq!(
            r,
            err(Errno::EINVAL),
            "an undefined high flag bit is EINVAL"
        );
    }

    #[test]
    fn clone_into_a_new_namespace_as_root_succeeds() {
        let (k, mut mem, mut v, mut cx) = setup();
        // As root, real Linux creates the namespace and succeeds; nixvm accepts
        // the flags (single global namespace) rather than returning EPERM.
        const CLONE_NEWUSER: u64 = 0x1000_0000;
        const CLONE_NEWNET: u64 = 0x4000_0000;
        const CLONE_NEWPID: u64 = 0x2000_0000;
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [
                CLONE_NEWUSER | CLONE_NEWNET | CLONE_NEWPID | 0x11,
                0,
                0,
                0,
                0,
                0,
            ],
        );
        assert!(
            child > 0,
            "a namespace clone as root produces a child, not EPERM"
        );
    }

    #[test]
    fn clone3_honors_the_exit_signal_and_pidfd_fields() {
        let (k, mut mem, mut v, mut cx) = setup();
        const CLONE_PIDFD: u64 = 0x0000_1000;
        let args = 0x1_0000;
        let pidfd_out: u64 = 0x1_1000;
        // struct clone_args, 64 bytes: flags@0, pidfd@8, child_tid@16,
        // parent_tid@24, exit_signal@32, stack@40, stack_size@48, tls@56.
        for off in (0..64).step_by(8) {
            mem.write_init(args + off, &0u64.to_le_bytes()).unwrap();
        }
        mem.write_init(args, &CLONE_PIDFD.to_le_bytes()).unwrap();
        mem.write_init(args + 8, &pidfd_out.to_le_bytes()).unwrap();
        mem.write_init(args + 32, &10u64.to_le_bytes()).unwrap(); // exit_signal SIGUSR1
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone3,
            [args, 64, 0, 0, 0, 0],
        );
        assert!(child > 0);
        let pidfd = mem.read_u32(pidfd_out).unwrap();
        assert!(
            pidfd >= 3,
            "clone3 wrote a pidfd into the struct's pidfd field"
        );
        let sh = k.shared.lock().unwrap();
        let c = sh
            .procs
            .iter()
            .flatten()
            .find(|p| i64::from(p.info.pid) == child)
            .unwrap();
        assert_eq!(
            c.info.exit_signal, 10,
            "clone3 exit_signal is its own field, not flags"
        );
    }

    #[test]
    fn exit_group_zombies_the_whole_thread_group() {
        let (k, mut mem, mut v, mut cx) = setup();
        // Two sibling threads in the leader's group, plus an unrelated process.
        k.shared
            .lock()
            .unwrap()
            .procs
            .push(Some(make_proc(2, 1, 0, true)));
        k.shared
            .lock()
            .unwrap()
            .procs
            .push(Some(make_proc(3, 1, 0, true)));
        k.shared
            .lock()
            .unwrap()
            .procs
            .push(Some(make_proc(4, 4, 1, false)));

        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::ExitGroup,
            [42, 0, 0, 0, 0, 0],
        );

        assert!(
            matches!(cx.cur.run, RunState::Zombie(ExitCause::Exited(42))),
            "leader exits"
        );
        let state = |pid| {
            k.shared
                .lock()
                .unwrap()
                .procs
                .iter()
                .flatten()
                .find(|p| p.info.pid == pid)
                .map(|p| p.info.run)
        };
        assert_eq!(
            state(2),
            Some(RunState::Zombie(ExitCause::Exited(42))),
            "sibling thread killed"
        );
        assert_eq!(
            state(3),
            Some(RunState::Zombie(ExitCause::Exited(42))),
            "sibling thread killed"
        );
        assert_eq!(
            state(4),
            Some(RunState::Running),
            "unrelated process untouched"
        );
    }

    #[test]
    fn futex_wake_releases_a_parked_waiter() {
        let (k, mut mem, mut v, mut cx) = setup();
        let uaddr = 0x1_0000;
        // A sibling parked in FUTEX_WAIT on (mm 0, uaddr).
        let mut waiter = make_proc(2, 1, 0, true);
        waiter.info.futex_wait = Some(futex::FutexKey::Private(0, uaddr));
        k.shared.lock().unwrap().procs.push(Some(waiter));

        // FUTEX_WAKE(uaddr, op=1, val=1) wakes exactly one waiter.
        let woken = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Futex,
            [uaddr, 1, 1, 0, 0, 0],
        );
        assert_eq!(woken, 1);
        let sh = k.shared.lock().unwrap();
        let w = sh.procs.iter().flatten().find(|p| p.info.pid == 2).unwrap();
        assert!(w.info.futex_woken, "waiter flagged for release");
    }

    #[test]
    fn clock_gettime_reads_each_clock_from_its_own_domain() {
        let (k, mut mem, _v, cx) = setup();
        let buf = 0x1_0000; // mapped rw by `setup`
        mem.map(buf, PAGE, Prot::rw()).unwrap();
        let mut secs = |clk: u64| -> i64 {
            assert_eq!(k.sys_clock_gettime(&cx, clk, buf, &mut mem), 0);
            let b = mem.read_vec(buf, 16).unwrap();
            i64::from_le_bytes(b[0..8].try_into().unwrap())
        };
        let realtime = secs(0); // CLOCK_REALTIME  -> wall seconds (post-2020)
        let monotonic = secs(1); // CLOCK_MONOTONIC -> since boot/start
        let proc_cpu = secs(2); // CLOCK_PROCESS_CPUTIME_ID -> CPU seconds
        let thr_cpu = secs(3); // CLOCK_THREAD_CPUTIME_ID
        assert!(realtime > 1_600_000_000, "realtime is a real wall time");
        // The monotonic and CPU clocks must NOT read as the wall epoch — the old
        // bug returned wall time for every id.
        assert!(monotonic < realtime, "monotonic is not the wall epoch");
        assert!(
            (0..realtime).contains(&proc_cpu),
            "process-cpu is not the wall epoch"
        );
        assert!(
            (0..realtime).contains(&thr_cpu),
            "thread-cpu is not the wall epoch"
        );
    }

    #[test]
    fn getrusage_and_times_report_cpu_time_not_zero_or_wall() {
        let (k, mut mem, _v, mut cx) = setup();
        let buf = 0x1_0000;
        mem.map(buf, PAGE, Prot::rw()).unwrap();
        // Give the task some accounted CPU so getrusage/times report it.
        cx.cur.cpu_ns = 250_000_000; // 250 ms
        cx.cur.rlimits.charge_cpu(250_000_000);
        // getrusage(RUSAGE_SELF): ru_utime carries the CPU time (not the old
        // all-zeros, not wall time).
        assert_eq!(k.sys_getrusage(&cx, 0, buf, &mut mem), 0);
        let ru = mem.read_vec(buf, 144).unwrap();
        let sec = i64::from_le_bytes(ru[0..8].try_into().unwrap());
        let usec = i64::from_le_bytes(ru[8..16].try_into().unwrap());
        assert_eq!(sec, 0, "250 ms is 0 whole seconds");
        assert_eq!(usec, 250_000, "ru_utime microseconds reflect cpu_ns");
        // times(): tms_utime carries the CPU time in ticks (250 ms = 25 ticks),
        // the return (real elapsed ticks) is non-negative.
        let ret = k.sys_times(&cx, buf, &mut mem);
        assert!(ret >= 0, "times returns elapsed ticks");
        let tms = mem.read_vec(buf, 32).unwrap();
        assert_eq!(
            i64::from_le_bytes(tms[0..8].try_into().unwrap()),
            25,
            "tms_utime ticks"
        );
    }

    #[test]
    fn first_handled_signal_classifies_pending_signals() {
        let (k, _mem, _v, mut cx) = setup();
        let handler = SigAction {
            handler: 0x4000,
            flags: 0,
            restorer: 0,
            mask: 0,
        };
        let bit = |sig: u32| 1u64 << (sig - 1);

        // Nothing pending → nothing to interrupt.
        assert_eq!(k.first_handled_signal(&cx), None);

        // A real handler for a pending signal interrupts.
        cx.cur.pending = bit(2); // SIGINT
        cx.cur.handlers.set(2, handler);
        assert_eq!(k.first_handled_signal(&cx), Some(2));

        // …but not while that signal is blocked.
        cx.cur.blocked = bit(2);
        assert_eq!(k.first_handled_signal(&cx), None);
        cx.cur.blocked = 0;

        // SIG_IGN does not interrupt.
        cx.cur.handlers.set(
            2,
            SigAction {
                handler: 1,
                ..handler
            },
        );
        assert_eq!(k.first_handled_signal(&cx), None);

        // A default-terminate signal (SIG_DFL) returns None: the caller lets the
        // Zombie path end the task rather than interrupting the syscall.
        cx.cur.handlers.set(2, SigAction::default());
        cx.cur.pending = bit(15); // SIGTERM, no handler
        assert_eq!(k.first_handled_signal(&cx), None);

        // A default-ignored signal (SIGCHLD) does not interrupt.
        cx.cur.pending = bit(17);
        assert_eq!(k.first_handled_signal(&cx), None);

        // Alongside a default-ignored signal, the lowest *handled* one wins.
        cx.cur.pending = bit(17) | bit(10);
        cx.cur.handlers.set(10, handler);
        assert_eq!(k.first_handled_signal(&cx), Some(10));
    }

    #[test]
    fn futex_wait_single_thread_does_not_deadlock() {
        let (k, mut mem, mut v, mut cx) = setup();
        let uaddr = 0x1_0000;
        mem.write_init(uaddr, &42u32.to_le_bytes()).unwrap();
        // Value matches and no other task could wake us: report a spurious wake
        // rather than parking (which would be a false deadlock).
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Futex,
            [uaddr, 0, 42, 0, 0, 0],
        );
        assert_eq!(r, 0);
        assert!(!cx.block, "lone waiter is not parked");
        // A mismatched value is EAGAIN.
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Futex,
            [uaddr, 0, 99, 0, 0, 0],
        );
        assert_eq!(r, -i64::from(Errno::EAGAIN.0));
    }

    #[test]
    fn futex_wait_parks_when_a_sibling_can_wake() {
        let (k, mut mem, mut v, mut cx) = setup();
        let uaddr = 0x1_0000;
        mem.write_init(uaddr, &42u32.to_le_bytes()).unwrap();
        // A runnable sibling exists, so a matching wait parks the caller.
        k.shared
            .lock()
            .unwrap()
            .procs
            .push(Some(make_proc(2, 1, 0, true)));
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Futex,
            [uaddr, 0, 42, 0, 0, 0],
        );
        assert_eq!(r, 0);
        assert!(cx.block, "caller parks awaiting a wake");
        assert_eq!(cx.cur.futex_wait, Some(futex::FutexKey::Private(0, uaddr)));
    }

    #[test]
    fn mmap_file_backed_copies_file_contents() {
        const MAP_FIXED: u64 = 0x10 | 0x02; // with MAP_PRIVATE: a map type is required
        const PROT_READ: u64 = 0x1;
        let (k, mut mem, mut v, mut cx) = setup();
        let path = 0x1_0000;
        let content = 0x1_1000;
        mem.write_init(path, b"/lib\0").unwrap();
        mem.write_init(content, &[0x11, 0x22, 0x33, 0x44]).unwrap();

        // Create /lib and write four bytes to it.
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, path, 0o102, 0o644, 0, 0],
        );
        assert_eq!(fd, 3);
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [fd as u64, content, 4, 0, 0, 0]
            ),
            4
        );

        // Map it read-only at a fixed address; the file bytes appear there.
        let addr = 0x1_5000u64;
        let ret = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Mmap,
            [addr, 4, PROT_READ, MAP_FIXED, fd as u64, 0],
        );
        assert_eq!(ret, addr as i64);
        assert_eq!(mem.read_u32(addr).unwrap(), 0x4433_2211);
    }

    #[test]
    fn mmap_file_backed_zero_fills_past_eof() {
        const MAP_FIXED: u64 = 0x10 | 0x02; // with MAP_PRIVATE: a map type is required
        let (k, mut mem, mut v, mut cx) = setup();
        let path = 0x1_0000;
        let content = 0x1_1000;
        mem.write_init(path, b"/x\0").unwrap();
        mem.write_init(content, &[0xAB, 0xCD]).unwrap();
        // Pre-dirty the target page so we can prove the tail is zeroed.
        mem.write(0x1_3000, &[0xFF; 8]).unwrap();
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, path, 0o102, 0o644, 0, 0],
        );
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Write,
            [fd as u64, content, 2, 0, 0, 0],
        );
        let addr = 0x1_3000u64;
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Mmap,
            [addr, 8, 0x1, MAP_FIXED, fd as u64, 0],
        );
        // First two bytes from the file, the rest zero-filled (not the old 0xFF).
        assert_eq!(mem.read_u32(addr).unwrap(), 0x0000_CDAB);
        assert_eq!(mem.read_u32(addr + 4).unwrap(), 0);
    }

    #[test]
    fn mmap_bad_and_nonfile_fd_rejected() {
        const MAP_FIXED: u64 = 0x10 | 0x02; // with MAP_PRIVATE: a map type is required
        let (k, mut mem, mut v, mut cx) = setup();
        // No such fd -> EBADF.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Mmap,
                [0x1_5000, 4, 1, MAP_FIXED, 99, 0]
            ),
            -i64::from(Errno::EBADF.0)
        );
        // fd 1 is stdout, not a file -> EACCES.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Mmap,
                [0x1_5000, 4, 1, MAP_FIXED, 1, 0]
            ),
            -i64::from(Errno::EACCES.0)
        );
    }

    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn reads_host_file_through_passthrough_hole() {
        use crate::fs::Passthrough;
        let dir = std::env::temp_dir().join(format!("nixvm-hole-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("probe"), b"Z").unwrap();

        let mut mounts = MountTable::new();
        mounts.mount("/", Box::new(TmpFs::new()));
        mounts.mount("/work", Box::new(Passthrough::new(dir.clone())));
        let k = Kernel::new(Arch::Aarch64, mounts);
        let mut cx = ServiceCtx::default();
        cx.cur.pid = 1;
        let mut mem = GuestMemory::new(0x1_0000, 16 * PAGE);
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();
        let mut v = DummyVcpu;

        let path = 0x1_0000;
        mem.write_init(path, b"/work/probe\0").unwrap();
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, path, 0, 0, 0, 0],
        );
        assert!(fd >= 3, "open through hole failed: {fd}");
        let buf = 0x1_1000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [fd as u64, buf, 1, 0, 0, 0]
            ),
            1
        );
        assert_eq!(mem.read_vec(buf, 1).unwrap(), b"Z");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A protected path in a host directory (`Passthrough::protect`) as the
    /// guest's syscalls meet it: refused at open for writing, at a shared
    /// writable mapping, and around the rename-a-parent attack.
    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn protected_host_paths_refuse_the_guest_writing_them() {
        use crate::fs::Passthrough;
        const O_WRONLY: u64 = 1;
        const O_RDWR: u64 = 2;
        const O_CREAT: u64 = 0o100;
        const O_TRUNC: u64 = 0o1000;
        const MAP_SHARED: u64 = 0x01;
        let dir = std::env::temp_dir().join(format!("nixvm-protect-k-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".git/hooks")).unwrap();
        std::fs::write(dir.join(".git/hooks/pre-commit"), b"good").unwrap();

        let mut mounts = MountTable::new();
        mounts.mount("/", Box::new(TmpFs::new()));
        mounts.mount(
            "/work",
            Box::new(Passthrough::new(dir.clone()).protect([".git/hooks"])),
        );
        let mut k = Kernel::new(Arch::Aarch64, mounts);
        let mut cx = ServiceCtx::default();
        cx.cur.pid = 1;
        cx.cur.tgid = 1;
        cx.cur.mm = 0;
        k.shared
            .get_mut()
            .unwrap()
            .mmap_areas
            .push(Arena::new(0x1_8000, 0x1_5000));
        let mut mem = GuestMemory::new(0x1_0000, 64 * PAGE);
        mem.map(0x1_0000, 8 * PAGE, Prot::rw()).unwrap();
        let mut v = DummyVcpu;
        let mut sys =
            |mem: &mut GuestMemory, nr, a: [u64; 6]| call(&k, &mut cx, mem, &mut v, nr, a);
        let (p1, p2, p3, buf) = (0x1_0000, 0x1_0100, 0x1_0200, 0x1_1000);
        let erofs = -i64::from(Errno::EROFS.0);
        let eperm = -i64::from(Errno::EPERM.0);

        mem.write_init(p1, b"/work/.git/hooks/pre-commit\0")
            .unwrap();
        for flags in [O_WRONLY, O_RDWR, O_TRUNC, O_CREAT | O_WRONLY] {
            assert_eq!(
                sys(&mut mem, Sysno::Openat, [AT_CWD, p1, flags, 0o755, 0, 0]),
                erofs
            );
        }
        mem.write_init(p2, b"/work/.git/hooks/post-merge\0")
            .unwrap();
        assert_eq!(
            sys(
                &mut mem,
                Sysno::Openat,
                [AT_CWD, p2, O_CREAT | O_WRONLY, 0o755, 0, 0]
            ),
            erofs
        );
        // Reading is fine, and so is a private mapping; a shared writable one
        // is not (the descriptor can't be opened for writing to begin with).
        let ro = sys(&mut mem, Sysno::Openat, [AT_CWD, p1, 0, 0, 0, 0]);
        assert!(ro >= 3, "{ro}");
        assert_eq!(
            sys(
                &mut mem,
                Sysno::Mmap,
                [0, PAGE, 0x3, MAP_SHARED, ro as u64, 0]
            ),
            -i64::from(Errno::EACCES.0)
        );
        assert!(sys(&mut mem, Sysno::Mmap, [0, PAGE, 0x3, 0x02, ro as u64, 0]) > 0);

        // mv .git g && echo evil > g/hooks/pre-commit && mv g .git
        mem.write_init(p2, b"/work/.git\0").unwrap();
        mem.write_init(p3, b"/work/g\0").unwrap();
        assert_eq!(
            sys(&mut mem, Sysno::Renameat, [AT_CWD, p2, AT_CWD, p3, 0, 0]),
            eperm
        );

        // A file opened for writing in a directory that's then moved away and
        // replaced by a link into .git/hooks keeps writing where it went (the
        // descriptor follows the rename), never into the hooks.
        mem.write_init(p1, b"/work/d\0").unwrap();
        assert_eq!(
            sys(&mut mem, Sysno::Mkdirat, [AT_CWD, p1, 0o755, 0, 0, 0]),
            0
        );
        mem.write_init(p2, b"/work/d/pre-commit\0").unwrap();
        let fd = sys(
            &mut mem,
            Sysno::Openat,
            [AT_CWD, p2, O_CREAT | O_RDWR, 0o755, 0, 0],
        );
        assert!(fd >= 3, "{fd}");
        mem.write_init(p3, b"/work/d2\0").unwrap();
        assert_eq!(
            sys(&mut mem, Sysno::Renameat, [AT_CWD, p1, AT_CWD, p3, 0, 0]),
            0
        );
        mem.write_init(p3, b".git/hooks\0").unwrap();
        assert_eq!(
            sys(&mut mem, Sysno::Symlinkat, [p3, AT_CWD, p1, 0, 0, 0]),
            0
        );
        mem.write_init(buf, b"evil").unwrap();
        assert_eq!(sys(&mut mem, Sysno::Write, [fd as u64, buf, 4, 0, 0, 0]), 4);
        assert_eq!(std::fs::read(dir.join("d2/pre-commit")).unwrap(), b"evil");
        // Through the link, it's the protected directory.
        mem.write_init(p2, b"/work/d/pre-commit\0").unwrap();
        assert_eq!(
            sys(&mut mem, Sysno::Openat, [AT_CWD, p2, O_WRONLY, 0, 0, 0]),
            erofs
        );

        assert_eq!(
            std::fs::read(dir.join(".git/hooks/pre-commit")).unwrap(),
            b"good"
        );
        assert_eq!(
            std::fs::read_dir(dir.join(".git/hooks")).unwrap().count(),
            1
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn time_syscalls() {
        let (k, mut mem, mut v, mut cx) = setup();
        let tv = 0x1_0000;

        // gettimeofday writes a nonzero tv_sec.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Gettimeofday,
                [tv, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert!(mem.read_u64(tv).unwrap() > 0);

        // clock_getres writes {tv_sec: 0, tv_nsec: 1} (arg[1] is res).
        let res = 0x1_1000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::ClockGetres,
                [0, res, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(mem.read_u64(res).unwrap(), 0);
        assert_eq!(mem.read_u64(res + 8).unwrap(), 1);

        // nanosleep now genuinely suspends the caller: the first entry seeds the
        // deadline and parks (`cx.block`); a re-trap after it elapses completes,
        // writing rem = {0, 0}.
        let req = 0x1_2000;
        let rem = 0x1_2100;
        mem.write_init(req, &0u64.to_le_bytes()).unwrap();
        mem.write_init(req + 8, &20_000_000u64.to_le_bytes())
            .unwrap(); // 20 ms
        mem.write_init(rem, &7u64.to_le_bytes()).unwrap();
        mem.write_init(rem + 8, &7u64.to_le_bytes()).unwrap();
        cx.block = false;
        cx.cur.wake_deadline = None;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Nanosleep,
                [req, rem, 0, 0, 0, 0]
            ),
            0
        );
        assert!(cx.block, "nanosleep parks the caller until its deadline");
        assert!(cx.cur.wake_deadline.is_some());
        // Let the (20 ms) deadline pass, then re-trap: it completes. (A
        // sub-microsecond sleep could expire before the first check under a
        // loaded parallel test run, so the "parks" assertion raced.)
        std::thread::sleep(std::time::Duration::from_millis(30));
        cx.block = false;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Nanosleep,
                [req, rem, 0, 0, 0, 0]
            ),
            0
        );
        assert!(!cx.block, "nanosleep completes once the deadline passes");
        assert_eq!(cx.cur.wake_deadline, None);
        assert_eq!(mem.read_u64(rem).unwrap(), 0);
        assert_eq!(mem.read_u64(rem + 8).unwrap(), 0);

        // nanosleep with tv_nsec >= 1e9 returns -EINVAL.
        cx.block = false;
        cx.cur.wake_deadline = None;
        mem.write_init(req + 8, &1_000_000_000u64.to_le_bytes())
            .unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Nanosleep,
                [req, 0, 0, 0, 0, 0]
            ),
            err(Errno::EINVAL)
        );
    }

    #[test]
    fn lseek_on_directory_rewinds_getdents() {
        let (k, mut mem, mut v, mut cx) = setup();
        // Create a file so the root dir has content beyond "."/"..".
        let path = 0x1_0000;
        mem.write_init(path, b"/f\0").unwrap();
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, path, 0o102, 0o644, 0, 0],
        );
        let root = 0x1_1000;
        mem.write_init(root, b"/\0").unwrap();
        let dirfd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, root, 0, 0, 0, 0],
        ) as u64;
        let buf = 0x1_2000;
        // First scan consumes the directory.
        let n1 = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Getdents64,
            [dirfd, buf, PAGE, 0, 0, 0],
        );
        assert!(n1 > 0);
        // At EOF a second getdents returns 0.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Getdents64,
                [dirfd, buf, PAGE, 0, 0, 0]
            ),
            0
        );
        // lseek(0, SEEK_SET) rewinds (rewinddir); the next getdents re-reads all.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Lseek,
                [dirfd, 0, 0, 0, 0, 0]
            ),
            0
        );
        let n3 = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Getdents64,
            [dirfd, buf, PAGE, 0, 0, 0],
        );
        assert_eq!(n3, n1, "rewound scan re-reads the whole directory");
    }

    #[test]
    fn getdents_and_getcwd() {
        let (k, mut mem, mut v, mut cx) = setup();
        let path = 0x1_0000;
        mem.write_init(path, b"/a\0").unwrap();
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, path, 0o102, 0o644, 0, 0],
        );

        let root = 0x1_1000;
        mem.write_init(root, b"/\0").unwrap();
        let dirfd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, root, 0, 0, 0, 0],
        );
        let buf = 0x1_2000;
        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Getdents64,
            [dirfd as u64, buf, PAGE, 0, 0, 0],
        );
        assert!(n > 0);

        let cbuf = 0x1_3000;
        let len = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Getcwd,
            [cbuf, 64, 0, 0, 0, 0],
        );
        assert_eq!(len, 2);
        assert_eq!(mem.read_vec(cbuf, 1).unwrap(), b"/");
    }

    #[test]
    fn fault_signal_delivery_and_rt_sigreturn_round_trip() {
        use crate::vcpu::Backend;
        // A real interpreter vcpu with distinctive register state.
        let backend = crate::vcpu::interp_x86::X86Backend::new(Arch::X86_64).unwrap();
        let mut vcpu = backend.new_vcpu(0x1_1111, 0x1_3000).unwrap();
        vcpu.set_reg(3, 0xdead); // rbx (callee-saved) — must survive the handler
        vcpu.set_reg(0, 0x1234); // rax
        // Full extended state: MXCSR rounding, the x87 control word, XMM and
        // the YMM upper halves — all must survive the handler.
        let xmm: Vec<u8> = (0..=255u8).collect(); // XMM0..15, distinctive
        let mut xs = vcpu.simd_state();
        assert_eq!(xs.len(), crate::vcpu::X86_XSAVE_SIZE);
        xs[0..2].copy_from_slice(&0x0c7fu16.to_le_bytes()); // fcw: round toward zero
        xs[24..28].copy_from_slice(&0x7f80u32.to_le_bytes()); // mxcsr: RZ
        xs[160..416].copy_from_slice(&xmm);
        xs[576..832].copy_from_slice(&[0xa5; 256]); // ymm_hi
        vcpu.set_simd_state(&xs);
        let xs = vcpu.simd_state();
        let (orig_pc, orig_sp) = (vcpu.pc(), vcpu.sp());

        let (mut k, mut mem, _v, mut cx) = setup();
        k.arch = Arch::X86_64; // this test drives an x86-64 vcpu + frame layout
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();
        cx.cur.mm = 0;
        cx.cur.handlers.set(
            11,
            SigAction {
                handler: 0x2_0000,
                flags: 0,
                restorer: 0x2_1000,
                mask: 0,
            },
        );

        // Deliver SIGSEGV (fault addr 0xcafe) → the vcpu enters the handler.
        assert!(k.deliver_fault_signal(
            &mut cx,
            signal::Fault::segv(k.arch, 0xcafe, false, false, false),
            vcpu.as_mut(),
            &mut mem
        ));
        assert_eq!(vcpu.pc(), 0x2_0000, "pc → handler");
        assert_eq!(vcpu.reg(7), 11, "rdi = signum");
        let frame = vcpu.sp();
        assert_eq!(vcpu.reg(2), frame + 8, "rdx = &ucontext");
        assert_eq!(
            vcpu.reg(6),
            frame + 8 + super::signal::signal_ucontext_size(),
            "rsi = &siginfo"
        );
        assert_eq!(
            mem.read_u64(frame).unwrap(),
            0x2_1000,
            "pretcode = restorer"
        );
        assert_eq!(
            cx.cur.blocked & (1 << 10),
            1 << 10,
            "SIGSEGV blocked in handler"
        );

        // uc_mcontext.fpstate → a 64-byte-aligned fxsave image above the
        // frame with the XMM file at +160.
        let fpstate = mem.read_u64(frame + 8 + 40 + 23 * 8).unwrap();
        assert!(fpstate > frame && fpstate % 64 == 0, "fpstate {fpstate:#x}");
        assert_eq!(mem.read_vec(fpstate + 160, 256).unwrap(), xmm);
        assert_eq!(mem.read_u32(fpstate + 24).unwrap(), 0x7f80, "mxcsr");
        assert_eq!(mem.read_vec(fpstate + 576, 256).unwrap(), vec![0xa5; 256]);
        // _fpx_sw_bytes, FP_XSTATE_MAGIC2 and UC_FP_XSTATE, as Linux.
        assert_eq!(mem.read_u32(fpstate + 464).unwrap(), 0x4650_5853, "magic1");
        assert_eq!(mem.read_u32(fpstate + 468).unwrap(), 0x344, "extended_size");
        assert_eq!(mem.read_u64(fpstate + 472).unwrap(), 7, "xfeatures");
        assert_eq!(mem.read_u32(fpstate + 480).unwrap(), 0x340, "xstate_size");
        assert_eq!(
            mem.read_u32(fpstate + 0x340).unwrap(),
            0x4650_5845,
            "magic2"
        );
        assert_eq!(mem.read_u64(frame + 8).unwrap() & 1, 1, "UC_FP_XSTATE");

        // The handler clobbers rbx and the whole FP state; rt_sigreturn
        // restores them.
        vcpu.set_reg(3, 0);
        vcpu.set_simd_state(&[0u8; 512]);
        vcpu.set_sp(frame + 8); // as if the restorer's `ret` popped pretcode
        k.sys_rt_sigreturn(&mut cx, vcpu.as_mut(), &mem);
        assert_eq!(vcpu.pc(), orig_pc, "pc restored");
        assert_eq!(vcpu.sp(), orig_sp, "rsp restored");
        assert_eq!(vcpu.reg(3), 0xdead, "rbx restored");
        assert_eq!(vcpu.reg(0), 0x1234, "rax restored");
        assert_eq!(vcpu.simd_state(), xs, "XSAVE state restored");

        // A frame whose MAGIC2 was trampled restores only the legacy region
        // (fxrstor): XMM comes back, the YMM upper halves are reset.
        vcpu.set_simd_state(&xs);
        assert!(k.deliver_fault_signal(
            &mut cx,
            signal::Fault::segv(k.arch, 0xcafe, false, false, false),
            vcpu.as_mut(),
            &mut mem
        ));
        let frame = vcpu.sp();
        let fpstate = mem.read_u64(frame + 8 + 40 + 23 * 8).unwrap();
        mem.write(fpstate + 0x340, &0u32.to_le_bytes()).unwrap();
        vcpu.set_simd_state(&[0u8; 512]);
        vcpu.set_sp(frame + 8);
        k.sys_rt_sigreturn(&mut cx, vcpu.as_mut(), &mem);
        let back = vcpu.simd_state();
        assert_eq!(back[160..416], xmm[..], "XMM from the legacy region");
        assert_eq!(back[576..832], [0u8; 256][..], "YMM upper halves reset");
        assert_eq!(cx.cur.blocked, 0, "signal mask restored");
    }

    /// x86 exceptions reach the handler as Linux reports them: `#XM` as
    /// SIGFPE with the backend's si_code, si_addr = rip and trapno 19; `#GP`
    /// as SIGSEGV/SI_KERNEL with no address and trapno 13.
    #[test]
    fn x86_cpu_exceptions_carry_linux_siginfo() {
        use crate::vcpu::Backend;
        let backend = crate::vcpu::interp_x86::X86Backend::new(Arch::X86_64).unwrap();
        let (mut k, mut mem, _v, mut cx) = setup();
        k.arch = Arch::X86_64;
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();
        for sig in [8, 11] {
            cx.cur.handlers.set(
                sig,
                SigAction {
                    handler: 0x2_0000,
                    flags: SA_NODEFER,
                    restorer: 0x2_1000,
                    mask: 0,
                },
            );
        }
        let si_at = |vcpu: &dyn crate::vcpu::Vcpu| vcpu.reg(6);
        let mctx = |vcpu: &dyn crate::vcpu::Vcpu| vcpu.reg(2) + 40;
        let mut vcpu = backend.new_vcpu(0x1_1111, 0x1_3000).unwrap();
        let exit = Exit::ArithmeticFault {
            pc: 0x1_1111,
            code: 3,
            vector: 19,
        };
        assert!(matches!(
            k.service(&mut cx, exit, vcpu.as_mut(), &mut mem),
            Serviced::Resume
        ));
        let si = si_at(vcpu.as_ref());
        assert_eq!(mem.read_u32(si).unwrap(), 8, "SIGFPE");
        assert_eq!(mem.read_u32(si + 8).unwrap(), 3, "FPE_FLTDIV");
        assert_eq!(mem.read_u64(si + 16).unwrap(), 0x1_1111, "si_addr = rip");
        assert_eq!(
            mem.read_u64(mctx(vcpu.as_ref()) + 20 * 8).unwrap(),
            19,
            "trapno"
        );

        let mut vcpu = backend.new_vcpu(0x1_1111, 0x1_3000).unwrap();
        let exit = Exit::ProtectionFault { pc: 0x1_1111 };
        assert!(matches!(
            k.service(&mut cx, exit, vcpu.as_mut(), &mut mem),
            Serviced::Resume
        ));
        let si = si_at(vcpu.as_ref());
        assert_eq!(mem.read_u32(si).unwrap(), 11, "SIGSEGV");
        assert_eq!(mem.read_u32(si + 8).unwrap(), 0x80, "SI_KERNEL");
        assert_eq!(mem.read_u64(si + 16).unwrap(), 0, "no address");
        assert_eq!(
            mem.read_u64(mctx(vcpu.as_ref()) + 20 * 8).unwrap(),
            13,
            "trapno"
        );
    }

    #[test]
    fn queued_signal_delivers_si_code_and_si_value() {
        use crate::vcpu::Backend;
        let backend = crate::vcpu::interp_x86::X86Backend::new(Arch::X86_64).unwrap();
        let mut vcpu = backend.new_vcpu(0x1_1111, 0x1_3000).unwrap();
        let (mut k, mut mem, _v, mut cx) = setup();
        k.arch = Arch::X86_64; // this test drives an x86-64 vcpu + frame layout
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();
        cx.cur.mm = 0;
        cx.cur.handlers.set(
            10,
            SigAction {
                handler: 0x2_0000,
                flags: 0,
                restorer: 0x2_1000,
                mask: 0,
            },
        );

        // A guest siginfo with si_code = SI_QUEUE (-1) and si_value = 0xABCD.
        let uinfo = 0x1_2000;
        mem.write_init(uinfo + 8, &(-1i32).to_le_bytes()).unwrap();
        mem.write_init(uinfo + 24, &0xABCDu64.to_le_bytes())
            .unwrap();

        // sigqueue(self, SIGUSR1, {0xABCD}) records both pending + siginfo.
        let target = i64::from(cx.cur.pid);
        assert_eq!(
            k.sys_rt_sigqueueinfo(
                &mut k.shared.lock().unwrap(),
                &mut cx,
                target,
                10,
                uinfo,
                &mem
            ),
            0
        );
        assert_ne!(cx.cur.pending & (1 << 9), 0, "SIGUSR1 pending");
        assert!(cx.cur.queued_siginfo[10].is_some(), "siginfo recorded");

        // Deliver: the frame's siginfo must carry si_code and si_value through.
        assert!(k.deliver_async_signal(&mut cx, 10, vcpu.as_mut(), &mut mem));
        let si = vcpu.sp() + 8 + super::signal::signal_ucontext_size();
        assert_eq!(mem.read_u32(si).unwrap(), 10, "si_signo");
        assert_eq!(
            mem.read_u32(si + 8).unwrap() as i32,
            -1,
            "si_code = SI_QUEUE"
        );
        assert_eq!(mem.read_u64(si + 24).unwrap(), 0xABCD, "si_value carried");
        // The info is consumed on delivery (not re-delivered on the next signal).
        assert!(cx.cur.queued_siginfo[10].is_none(), "siginfo consumed");
    }

    #[test]
    #[allow(clippy::cast_precision_loss)] // small integers; a ratio check
    fn nice_weight_follows_the_cfs_curve() {
        // nice 0 is the reference weight; the curve is monotone (lower nice =
        // more weight = more CPU), and each step is ~1.25×.
        assert_eq!(nice_weight(0), 1024);
        assert!(
            nice_weight(-20) > nice_weight(0),
            "negative nice weighs more"
        );
        assert!(
            nice_weight(19) < nice_weight(0),
            "positive nice weighs less"
        );
        for n in -19..=19 {
            assert!(nice_weight(n - 1) > nice_weight(n), "monotone at nice {n}");
        }
        // ~1.25 per level (allow rounding slack on the integer table).
        let ratio = nice_weight(0) as f64 / nice_weight(1) as f64;
        assert!(
            (ratio - 1.25).abs() < 0.05,
            "≈1.25× per nice level, got {ratio}"
        );
        // Out-of-range nice clamps to the table ends rather than panicking.
        assert_eq!(nice_weight(-100), nice_weight(-20));
        assert_eq!(nice_weight(100), nice_weight(19));
    }

    #[test]
    #[allow(clippy::cast_precision_loss)] // small integers; a ratio check
    fn charge_vruntime_makes_nice_proportional() {
        // Equal CPU consumed, but a higher-nice task accrues more virtual runtime
        // (so the least-vruntime scheduler picks it less) — proportional to the
        // inverse weight ratio, which is the whole point of the nice curve.
        let cpu = 10_000_000u128; // 10 ms
        let mut fast = ProcInfo {
            nice: 0,
            ..ProcInfo::default()
        };
        let mut slow = ProcInfo {
            nice: 5,
            ..ProcInfo::default()
        };
        charge_vruntime(&mut fast, cpu);
        charge_vruntime(&mut slow, cpu);
        assert!(
            slow.vruntime > fast.vruntime,
            "niced task's vruntime climbs faster"
        );
        let got = slow.vruntime as f64 / fast.vruntime as f64;
        let want = nice_weight(0) as f64 / nice_weight(5) as f64; // ≈ 1.25^5 ≈ 3.05
        assert!(
            (got - want).abs() / want < 0.02,
            "vruntime ratio ≈ weight ratio: {got} vs {want}"
        );
    }

    #[test]
    fn serial_pick_is_least_vruntime_and_clamps_woken_tasks() {
        fn task(pid: i32, vruntime: u128) -> Process {
            Process {
                vcpu: Some(Box::new(DummyVcpu)),
                info: ProcInfo {
                    pid,
                    vruntime,
                    run: RunState::Running,
                    ..ProcInfo::default()
                },
            }
        }
        let (k, _mem, _v, _cx) = setup();
        let mut sh = k.shared.lock().unwrap();
        sh.procs = vec![
            Some(task(10, 300)),
            Some(task(11, 100)),
            Some(task(12, 200)),
        ];

        // The least-vruntime task is picked (index 1, pid 11) — not pid order.
        assert_eq!(sh.pick_serial_runnable(), Some(1));
        // Picking advances the floor to that task's vruntime.
        assert_eq!(sh.floor(0), 100);

        // A task that blocked long ago carries a stale, tiny vruntime; on wake it
        // must not monopolize the CPU. Give index 0 a vruntime far below the
        // floor and confirm admission clamps it up to the floor rather than
        // letting it run unbounded ahead of the others.
        sh.procs[0].as_mut().unwrap().info.vruntime = 5;
        sh.min_vruntime = vec![250];
        assert_eq!(
            sh.pick_serial_runnable(),
            Some(0),
            "the woken task is picked (now lowest)"
        );
        assert_eq!(
            sh.procs[0].as_ref().unwrap().info.vruntime,
            250,
            "clamped up to the floor"
        );
        assert_eq!(sh.floor(0), 250, "floor stays monotonic");
    }

    /// The tasks of a CPU are a run queue of their own: one alone on its
    /// CPU, running all the time, takes nothing from those that share
    /// another. With one floor for every queue it moved the floor as fast
    /// as it ran, the three sharing the other CPU were all clamped to it
    /// whatever they had run, and of equals the lowest-numbered was picked:
    /// the highest-numbered never ran (a process whose main thread waited
    /// for one of its threads to start waited for ever, on 2 CPUs). A task
    /// that changes CPUs, or a new one with its parent's number, keeps the
    /// lead it had and no more.
    #[test]
    fn a_task_alone_on_its_cpu_does_not_starve_those_sharing_another() {
        fn task(pid: i32) -> Process {
            Process {
                vcpu: Some(Box::new(DummyVcpu)),
                info: ProcInfo {
                    pid,
                    run: RunState::Running,
                    ..ProcInfo::default()
                },
            }
        }
        let (k, _mem, _v, _cx) = setup();
        let mut sh = k.shared.lock().unwrap();
        // On 2 CPUs: slots 0, 2 and 4 share CPU 0, slot 1 has CPU 1.
        sh.procs = vec![
            Some(task(1)),
            Some(task(2)),
            Some(task(3)),
            None,
            Some(task(4)),
        ];
        let none = BTreeMap::new();
        let mut runs = [0u32; 5];
        const SLICE: u128 = 10_000_000;
        for round in 0..300 {
            // Each CPU runs one slice a round, of the same length.
            for cpu in 0..2usize {
                let idle = move |i: usize, p: &ProcInfo| p.home_cpu(i, 2) == cpu;
                let i = sh.pick_smp_runnable(&none, round, 2, &idle).unwrap();
                assert_eq!(i % 2, cpu, "a task runs on its home CPU");
                runs[i] += 1;
                charge_vruntime(&mut sh.procs[i].as_mut().unwrap().info, SLICE);
            }
        }
        assert_eq!(runs[1], 300, "the task alone on CPU 1 ran every time");
        for i in [0, 2, 4] {
            assert_eq!(runs[i], 100, "a third of CPU 0 each: {runs:?}");
        }
        // CPU 1's queue is 3 s on, CPU 0's 1 s. A task that moves from the
        // one to the other is where it was in its queue: a slice ahead of
        // the floor, not 2 s behind everyone here.
        let (fast, slow) = (sh.floor(1), sh.floor(0));
        assert!(fast > slow + 100 * SLICE, "{fast} {slow}");
        // And one that comes the other way is not ahead of everyone there
        // for as long: the last of CPU 0's three, held to CPU 1.
        let was = sh.procs[4].as_ref().unwrap().info.vruntime;
        sh.procs[4].as_mut().unwrap().info.affinity = 1 << 1;
        sh.move_to_home_queues(2);
        let moved = &sh.procs[4].as_ref().unwrap().info;
        assert_eq!((moved.cpu, moved.vruntime), (1, fast + (was - slow)));
        // With one CPU left, the task that had CPU 1 to itself.
        let was = sh.procs[1].as_ref().unwrap().info.vruntime;
        assert_eq!(sh.procs[1].as_ref().unwrap().info.cpu, 1);
        sh.move_to_home_queues(1);
        let moved = &sh.procs[1].as_ref().unwrap().info;
        assert_eq!((moved.cpu, moved.vruntime), (0, slow + (was - fast)));
        assert!(moved.vruntime <= slow + SLICE);
    }

    /// CPUs taken away from a running machine and given back
    /// ([`crate::resources::Resources::set_cpus`]): every task goes on, on a
    /// CPU that is online, with its share of it. A task whose CPU went (or
    /// whose home is another one for the new count, or that
    /// `sched_setaffinity` holds elsewhere) joins the queue of its new home
    /// once, a slice behind that queue's floor at most. Its place was
    /// worked out again at every pick instead, a slice behind the floor of
    /// the moment: the tasks already there, the same slice behind after
    /// each run, were picked ahead of it every time (of equals the
    /// lowest-numbered runs), and the threads of a CPU that went offline
    /// never ran again.
    #[test]
    fn cpus_taken_away_and_given_back_leave_every_task_running_with_its_share() {
        const SLICE: u128 = 10_000_000;
        const ROUNDS: u32 = 300;
        fn task(pid: i32) -> Process {
            Process {
                vcpu: Some(Box::new(DummyVcpu)),
                info: ProcInfo {
                    pid,
                    run: RunState::Running,
                    ..ProcInfo::default()
                },
            }
        }
        // `ROUNDS` slices on each of `ncpus` CPUs, as the scheduler hands
        // them out: how many each task ran, having checked that each ran
        // where `homes` says, and had the share of that CPU it is due.
        fn run(sh: &mut Shared, ncpus: usize, homes: [usize; 5]) {
            let none = BTreeMap::new();
            let mut runs = [0u32; 5];
            for round in 0..ROUNDS {
                for cpu in 0..ncpus {
                    let idle = move |i: usize, p: &ProcInfo| p.home_cpu(i, ncpus) == cpu;
                    let i = sh
                        .pick_smp_runnable(&none, u64::from(round), ncpus, &idle)
                        .unwrap_or_else(|| panic!("CPU {cpu} of {ncpus} has nothing to run"));
                    assert_eq!(homes[i], cpu, "task {i} on {ncpus} CPUs");
                    let p = &mut sh.procs[i].as_mut().unwrap().info;
                    assert_eq!(usize::from(p.cpu), cpu, "what task {i} is told");
                    runs[i] += 1;
                    charge_vruntime(p, SLICE);
                }
            }
            for (i, &home) in homes.iter().enumerate() {
                let sharing = homes.iter().filter(|&&h| h == home).count() as u32;
                assert!(
                    runs[i].abs_diff(ROUNDS / sharing) <= 2,
                    "task {i}, one of {sharing} on CPU {home} of {ncpus}: {runs:?}"
                );
                // None is left on the queue of a CPU that is gone.
                assert!(usize::from(sh.procs[i].as_ref().unwrap().info.cpu) < ncpus);
            }
        }
        let (k, _mem, _v, _cx) = setup();
        let mut sh = k.shared.lock().unwrap();
        // A main thread and four workers, as `tests/guest/resize.c` has.
        sh.procs = (1..=5).map(|pid| Some(task(pid))).collect();
        run(&mut sh, 1, [0, 0, 0, 0, 0]);
        // Three more CPUs: each has work, the tasks whose slot names it.
        run(&mut sh, 4, [0, 1, 2, 3, 0]);
        // The last task held to CPU 3, which another had to itself.
        sh.procs[4].as_mut().unwrap().info.affinity = 1 << 3;
        run(&mut sh, 4, [0, 1, 2, 3, 3]);
        // CPUs 2 and 3 taken away: their three tasks go on on the two left
        // (the one held to CPU 3 anywhere again).
        drop(sh);
        k.offline_affinity(2);
        let mut sh = k.shared.lock().unwrap();
        assert_eq!(sh.procs[4].as_ref().unwrap().info.affinity, 0);
        run(&mut sh, 2, [0, 1, 0, 1, 0]);
        // One given back.
        run(&mut sh, 3, [0, 1, 2, 0, 1]);
        // All but one taken away.
        run(&mut sh, 1, [0, 0, 0, 0, 0]);
        // And all four again.
        run(&mut sh, 4, [0, 1, 2, 3, 0]);
    }

    /// A real-time child forked in a slice that then ends in a `sched_yield`
    /// runs next, ahead of its parent, though the scheduler never looked in
    /// between (on SMP the coordinator needn't loop while one CPU's slice
    /// runs). It used to be queued only when next looked at, in the same pass
    /// as the yielding parent, which took the place before it from a lower
    /// slot: the `sched` conformance program's FIFO check on CI, 3 CPUs.
    #[test]
    fn a_real_time_child_runs_before_the_parent_that_yields_to_it() {
        let (k, mut mem, mut v, mut cx) = setup();
        cx.cur.sched_policy = 1; // SCHED_FIFO 10, just set: due a place at the back
        cx.cur.sched_priority = 10;
        cx.cur.rt_requeue = RT_TAIL;
        let child = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Clone,
            [0x11, 0, 0, 0, 0, 0],
        );
        assert_eq!(child, 2);
        let mut sh = k.shared.lock().unwrap();
        let mut parent = Process {
            vcpu: Some(Box::new(DummyVcpu)),
            info: std::mem::take(&mut cx.cur),
        };
        parent.info.run = RunState::Running;
        // It yields with the scheduler not having looked since the fork: to
        // the back, behind its child.
        parent.info.rt_requeue = RT_TAIL;
        sh.procs.insert(0, Some(parent));
        let next = sh.pick_serial_runnable().unwrap();
        assert_eq!(
            sh.procs[next].as_ref().unwrap().info.pid,
            2,
            "the child runs next"
        );
    }

    #[test]
    fn real_time_tasks_run_first_by_priority_then_in_turn() {
        fn task(pid: i32, policy: i32, prio: i32) -> Process {
            Process {
                vcpu: Some(Box::new(DummyVcpu)),
                info: ProcInfo {
                    pid,
                    sched_policy: policy,
                    sched_priority: prio,
                    run: RunState::Running,
                    ..ProcInfo::default()
                },
            }
        }
        let (k, _mem, _v, _cx) = setup();
        let mut sh = k.shared.lock().unwrap();
        sh.procs = vec![
            Some(task(10, 0, 0)),  // fair
            Some(task(11, 1, 10)), // FIFO 10, queued first
            Some(task(12, 2, 10)), // RR 10, queued after it
            Some(task(13, 1, 5)),  // FIFO 5
        ];
        assert_eq!(sh.pick_serial_runnable(), Some(1), "FIFO 10 first in line");
        // It blocks (or yields): to the back, behind the RR task of its
        // priority, which runs next.
        sh.procs[1].as_mut().unwrap().info.rt_requeue = RT_TAIL;
        assert_eq!(sh.pick_serial_runnable(), Some(2));
        // A lowered priority puts it at the front of its new queue.
        sh.procs[2].as_mut().unwrap().info.sched_priority = 5;
        sh.procs[2].as_mut().unwrap().info.rt_requeue = RT_HEAD;
        sh.procs[1].as_mut().unwrap().info.sched_policy = 0;
        assert_eq!(sh.pick_serial_runnable(), Some(2), "ahead of the FIFO 5");
        // A fair task waiting on a CPU real-time tasks have had for most of a
        // second gets the rest of it, and a fair task there that's ready
        // preempts them meanwhile.
        let start = poll::now_ns() - 960_000_000;
        sh.rt_windows = vec![(start, 950_000_000)];
        let picked = sh.pick_serial_runnable().unwrap();
        assert_eq!(rt_priority(&sh.procs[picked].as_ref().unwrap().info), None);
        let rt = sh.procs[3].take().unwrap();
        assert!(sh.preempts(&rt.info, 1));
        sh.rt_windows = vec![(start, 100_000_000)];
        assert!(!sh.preempts(&rt.info, 1), "they didn't have it");
        let fair = sh.procs[0].take().unwrap();
        sh.procs[3] = Some(rt);
        assert!(sh.preempts(&fair.info, 1), "a real-time task is ready");
    }

    #[test]
    fn aarch64_signal_delivery_and_rt_sigreturn_round_trip() {
        use crate::vcpu::Backend;
        // A real aarch64 interpreter vcpu with distinctive register/flag state.
        let backend = crate::vcpu::interp::InterpBackend::new(Arch::Aarch64).unwrap();
        let mut vcpu = backend.new_vcpu(0x1_1111, 0x1_3000).unwrap();
        vcpu.set_reg(19, 0xdead); // x19 (callee-saved) — must survive the handler
        vcpu.set_reg(0, 0x1234); // x0
        vcpu.set_rflags(1 << 30); // PSTATE.Z set — must round-trip
        // FP/SIMD state: FPCR rounding mode, a cumulative FPSR flag, and
        // distinctive V registers — all must survive the handler.
        let mut simd = vec![0u8; 520];
        simd[0..4].copy_from_slice(&0x10u32.to_le_bytes()); // FPSR.IXC
        simd[4..8].copy_from_slice(&0x0040_0000u32.to_le_bytes()); // FPCR.RMode = +inf
        for (i, b) in simd[8..].iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        vcpu.set_simd_state(&simd);
        let (orig_pc, orig_sp, orig_pstate) = (vcpu.pc(), vcpu.sp(), vcpu.rflags());

        let (k, mut mem, _v, mut cx) = setup(); // setup() is already Arch::Aarch64
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();
        cx.cur.mm = 0;
        cx.cur.handlers.set(
            11,
            SigAction {
                handler: 0x2_0000,
                flags: 0x0400_0000, // SA_RESTORER
                restorer: 0x2_1000,
                mask: 0,
            },
        );

        // Deliver SIGSEGV (fault addr 0xcafe) → the vcpu enters the aarch64 handler.
        assert!(k.deliver_fault_signal(
            &mut cx,
            signal::Fault::segv(k.arch, 0xcafe, false, false, false),
            vcpu.as_mut(),
            &mut mem
        ));
        assert_eq!(vcpu.pc(), 0x2_0000, "pc → handler");
        assert_eq!(vcpu.reg(0), 11, "x0 = signum");
        assert_eq!(vcpu.reg(30), 0x2_1000, "x30 = sa_restorer");
        let frame = vcpu.sp();
        assert_eq!(vcpu.reg(1), frame, "x1 = &siginfo (frame base)");
        assert_eq!(vcpu.reg(2), frame + 128, "x2 = &ucontext");
        // siginfo at the frame base carries si_signo and the fault address.
        assert_eq!(mem.read_u32(frame).unwrap(), 11, "si_signo");
        assert_eq!(mem.read_u32(frame + 8).unwrap(), 1, "si_code SEGV_MAPERR");
        assert_eq!(mem.read_u64(frame + 16).unwrap(), 0xcafe, "si_addr");
        assert_eq!(
            cx.cur.blocked & (1 << 10),
            1 << 10,
            "SIGSEGV blocked in handler"
        );
        // uc_mcontext at +176 (the UAPI offset musl/glibc/Go compile in).
        let mctx = frame + 128 + 176;
        assert_eq!(mem.read_u64(mctx).unwrap(), 0xcafe, "fault_address");
        assert_eq!(mem.read_u64(mctx + 8 + 19 * 8).unwrap(), 0xdead, "regs[19]");
        assert_eq!(mem.read_u64(mctx + 264).unwrap(), orig_pc, "pc");
        // __reserved: fpsimd_context, esr_context (data abort, level-3
        // translation fault), then the null terminator.
        let rec = mctx + 288;
        assert_eq!(mem.read_u32(rec).unwrap(), 0x4650_8001, "FPSIMD_MAGIC");
        assert_eq!(mem.read_u32(rec + 4).unwrap(), 528);
        assert_eq!(mem.read_vec(rec + 8, 520).unwrap(), simd, "fpsr/fpcr/vregs");
        assert_eq!(mem.read_u32(rec + 528).unwrap(), 0x4553_5201, "ESR_MAGIC");
        assert_eq!(
            mem.read_u64(rec + 536).unwrap() >> 26,
            0x24,
            "EC = DABT_LOW"
        );
        assert_eq!(mem.read_u64(rec + 544).unwrap(), 0, "terminator");

        // The handler clobbers x19, sp, the flags and the FP state;
        // rt_sigreturn restores them.
        vcpu.set_reg(19, 0);
        vcpu.set_rflags(0);
        vcpu.set_simd_state(&[0u8; 520]);
        // sp still points at the frame base (the restorer trampoline doesn't move it).
        k.sys_rt_sigreturn(&mut cx, vcpu.as_mut(), &mem);
        assert_eq!(vcpu.pc(), orig_pc, "pc restored");
        assert_eq!(vcpu.sp(), orig_sp, "sp restored");
        assert_eq!(vcpu.reg(19), 0xdead, "x19 restored");
        assert_eq!(vcpu.reg(0), 0x1234, "x0 restored");
        assert_eq!(vcpu.rflags(), orig_pstate, "pstate (NZCV) restored");
        assert_eq!(vcpu.simd_state(), simd, "FP/SIMD state restored");
        assert_eq!(cx.cur.blocked, 0, "signal mask restored");
    }

    /// An arm64 handler installed without `SA_RESTORER` returns through the
    /// vDSO's `__kernel_rt_sigreturn`, as on Linux: delivering a signal maps
    /// nothing (a page mapped for the trampoline then took the next free
    /// place, a hole the program had just made with `munmap` if there was
    /// one, and each thread got its own).
    #[test]
    fn an_arm64_handler_returns_through_the_vdso_and_maps_nothing() {
        use crate::vcpu::Backend;
        let backend = crate::vcpu::interp::InterpBackend::new(Arch::Aarch64).unwrap();
        let (k, mut mem, _v, mut cx) = setup();
        mem.set_guest_arch(Arch::Aarch64).unwrap();
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();
        cx.cur.handlers.set(
            5,
            SigAction {
                handler: 0x2_0000,
                flags: SA_NODEFER,
                restorer: 0,
                mask: 0,
            },
        );
        let mapped = mem.mapped_bytes();
        let mut vcpu = backend.new_vcpu(0x1_1110, 0x1_3000).unwrap();
        let f = signal::Fault::brk(k.arch, 0x1_1110, 0);
        assert!(k.deliver_fault_signal(&mut cx, f, vcpu.as_mut(), &mut mem));
        let tramp = vcpu.reg(30);
        assert_eq!(
            tramp,
            crate::vcpu::ctrl::VDSO_VA + crate::vcpu::vdso::RT_SIGRETURN_AARCH64
        );
        assert_eq!(mem.read_u32(tramp).unwrap(), 0xd280_1168);
        assert_eq!(mem.read_u32(tramp + 4).unwrap(), 0xd400_0001);
        assert!(mem.can_exec(tramp));
        assert_eq!(mem.mapped_bytes(), mapped, "nothing was mapped");
        assert_eq!(cx.cur.sigtramp, 0);
    }

    #[test]
    fn aarch64_trap_kinds_carry_linux_si_codes() {
        use crate::vcpu::Backend;
        let backend = crate::vcpu::interp::InterpBackend::new(Arch::Aarch64).unwrap();
        let (k, mut mem, _v, mut cx) = setup();
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();
        for sig in [5, 7] {
            cx.cur.handlers.set(
                sig,
                SigAction {
                    handler: 0x2_0000,
                    flags: SA_NODEFER,
                    restorer: 0x2_1000,
                    mask: 0,
                },
            );
        }
        // BRK: SIGTRAP / TRAP_BRKPT at the BRK, no esr_context.
        let mut vcpu = backend.new_vcpu(0x1_1110, 0x1_3000).unwrap();
        let f = signal::Fault::brk(k.arch, 0x1_1110, 0);
        assert!(k.deliver_fault_signal(&mut cx, f, vcpu.as_mut(), &mut mem));
        // No SA_RESTORER: lr is a `rt_sigreturn` trampoline (`mov x8, #139;
        // svc #0`). This address space has no arm64 vDSO to hold it (it
        // was never made an arm64 one), so a page is mapped for it.
        let tramp = vcpu.reg(30);
        assert_eq!(mem.read_u32(tramp).unwrap(), 0xd280_1168);
        assert_eq!(mem.read_u32(tramp + 4).unwrap(), 0xd400_0001);
        assert!(mem.can_exec(tramp));
        assert_eq!(cx.cur.sigtramp, tramp);
        let frame = vcpu.sp();
        assert_eq!(mem.read_u32(frame).unwrap(), 5);
        assert_eq!(mem.read_u32(frame + 8).unwrap(), 1, "TRAP_BRKPT");
        assert_eq!(mem.read_u64(frame + 16).unwrap(), 0x1_1110);
        let rec = frame + 128 + 176 + 288 + 528;
        assert_eq!(mem.read_u64(rec).unwrap(), 0, "no esr_context");
        // SP alignment: SIGBUS / BUS_ADRALN with an SP-alignment syndrome.
        let mut vcpu = backend.new_vcpu(0x1_1110, 0x1_3008).unwrap();
        let f = signal::Fault::misaligned(k.arch, 0x1_3008, false, 0x1_1110, 0x1_3008);
        assert!(k.deliver_fault_signal(&mut cx, f, vcpu.as_mut(), &mut mem));
        let frame = vcpu.sp();
        assert_eq!(mem.read_u32(frame).unwrap(), 7);
        assert_eq!(mem.read_u32(frame + 8).unwrap(), 1, "BUS_ADRALN");
        assert_eq!(mem.read_u64(frame + 16).unwrap(), 0x1_3008);
        let rec = frame + 128 + 176 + 288 + 528;
        assert_eq!(mem.read_u32(rec).unwrap(), 0x4553_5201);
        assert_eq!(
            mem.read_u64(rec + 8).unwrap() >> 26,
            0x26,
            "EC = SP alignment"
        );
    }

    /// A pending signal is delivered when a compute slice is preempted
    /// (`Exit::Interrupted`), not only at a syscall: the handler runs with the
    /// interrupted pc saved, and the slice reports a plain resume.
    #[test]
    fn interrupted_slice_delivers_pending_signal() {
        use crate::vcpu::Backend;
        let backend = crate::vcpu::interp::InterpBackend::new(Arch::Aarch64).unwrap();
        let mut vcpu = backend.new_vcpu(0x1_1230, 0x1_3000).unwrap();
        let (k, mut mem, _v, mut cx) = setup();
        cx.cur.handlers.set(
            14,
            SigAction {
                handler: 0x2_0000,
                flags: 0x0400_0000, // SA_RESTORER
                restorer: 0x2_1000,
                mask: 0,
            },
        );
        // Blocked: stays pending, the guest just resumes.
        cx.cur.pending = 1 << 13;
        cx.cur.blocked = 1 << 13;
        let r = k.service(&mut cx, Exit::Interrupted, vcpu.as_mut(), &mut mem);
        assert!(matches!(r, Serviced::Resume));
        assert_eq!(vcpu.pc(), 0x1_1230);
        // Unblocked: delivered right at the preemption point.
        cx.cur.blocked = 0;
        let r = k.service(&mut cx, Exit::Interrupted, vcpu.as_mut(), &mut mem);
        assert!(matches!(r, Serviced::Resume));
        assert_eq!(vcpu.pc(), 0x2_0000, "pc → SIGALRM handler");
        assert_eq!(vcpu.reg(0), 14);
        assert_eq!(cx.cur.pending, 0);
        let mctx = vcpu.sp() + 128 + 176;
        assert_eq!(mem.read_u64(mctx + 264).unwrap(), 0x1_1230, "saved pc");
    }

    /// Quiescing rewinds a blocked syscall to a user instruction. A kick
    /// before it traps again must let the syscall handle its own signal.
    #[test]
    fn preempted_sleep_retries_before_delivering_a_signal() {
        use crate::vcpu::Backend;
        let backend = crate::vcpu::interp::InterpBackend::new(Arch::Aarch64).unwrap();
        let mut vcpu = backend.new_vcpu(0x1_1230, 0x1_3000).unwrap();
        let (k, mut mem, _v, mut cx) = setup();
        cx.cur.handlers.set(
            14,
            SigAction {
                handler: 0x2_0000,
                flags: 0x0400_0000,
                restorer: 0x2_1000,
                mask: 0,
            },
        );
        mem.write_init(0x1_0000, &60u64.to_le_bytes()).unwrap();
        vcpu.set_reg(8, 101); // nanosleep
        vcpu.set_reg(0, 0x1_0000);
        vcpu.set_reg(1, 0x1_0010);
        let r = k.service(&mut cx, Exit::Syscall, vcpu.as_mut(), &mut mem);
        assert!(matches!(r, Serviced::Blocked));
        cx.cur.pending = 1 << 13;
        for _ in 0..2 {
            assert!(matches!(vcpu.quiesce(), crate::vcpu::Quiesced::Ready));
            let r = k.service(&mut cx, Exit::Interrupted, vcpu.as_mut(), &mut mem);
            assert!(matches!(r, Serviced::Resume));
            assert_eq!(vcpu.pc(), 0x1_1230);
            assert_eq!(cx.cur.pending, 1 << 13);
        }
        let r = k.service(&mut cx, Exit::Syscall, vcpu.as_mut(), &mut mem);
        assert!(matches!(r, Serviced::Resume));
        assert_eq!(vcpu.pc(), 0x2_0000);
        assert_eq!(cx.cur.pending, 0);
        assert!(mem.read_u64(0x1_0010).unwrap() > 0, "time remaining");
        let mctx = vcpu.sp() + 128 + 176;
        assert_eq!(mem.read_u64(mctx + 8).unwrap() as i64, err(Errno::EINTR));
        assert_eq!(mem.read_u64(mctx + 264).unwrap(), 0x1_1234, "past svc");
    }

    /// A parked task whose timed wait expired is runnable again even while
    /// another task is runnable (the serial scheduler used to re-check
    /// sleepers only when everything stalled).
    #[test]
    fn serial_pick_wakes_expired_sleepers() {
        let (mut k, _mem, _v, _cx) = setup();
        let sh = k.shared.get_mut().unwrap();
        sh.procs.clear();
        for (pid, parked, deadline) in [(1, false, None), (2, true, Some(1)), (3, true, None)] {
            let info = ProcInfo {
                pid,
                run: RunState::Running,
                parked,
                wake_deadline: deadline,
                vruntime: if pid == 1 { 1_000_000 } else { 0 },
                ..ProcInfo::default()
            };
            sh.procs.push(Some(Process {
                vcpu: Some(Box::new(DummyVcpu)),
                info,
            }));
        }
        sh.rechecked_at = poll::now_ns();
        assert_eq!(
            sh.pick_serial_runnable(),
            Some(1),
            "the expired sleeper (lowest vruntime)"
        );
        assert!(!sh.procs[1].as_ref().unwrap().info.parked);
        assert!(
            sh.procs[2].as_ref().unwrap().info.parked,
            "an untimed wait stays parked"
        );
        // Until the quantum's recheck, when every parked task looks again.
        sh.rechecked_at = poll::now_ns() - RECHECK_NS;
        sh.pick_serial_runnable();
        assert!(!sh.procs[2].as_ref().unwrap().info.parked);
    }

    /// A sleeper that the quantum's recheck has look again at what it waits
    /// for reads as asleep all the while, to `/proc` here. It is unparked
    /// for the look, which it has after the tasks with less virtual runtime
    /// than its own: one of those reading its state first (a `top`, a
    /// `ps`) found it running, though it never left its call.
    #[test]
    fn a_sleeper_having_another_look_reads_as_asleep() {
        let (mut k, _mem, _v, mut cx) = setup();
        let sh = k.shared.get_mut().unwrap();
        sh.procs.clear();
        // The task that reads, and one asleep in a call that has run for
        // longer.
        for (pid, asleep, vruntime) in [(1, false, 0), (2, true, 1_000_000)] {
            let info = ProcInfo {
                pid,
                tgid: pid,
                run: RunState::Running,
                parked: asleep,
                blocked_step: asleep,
                vruntime,
                ..ProcInfo::default()
            };
            sh.procs.push(Some(Process {
                vcpu: Some(Box::new(DummyVcpu)),
                info,
            }));
        }
        sh.rechecked_at = poll::now_ns() - RECHECK_NS;
        assert_eq!(sh.pick_serial_runnable(), Some(0), "the reader runs first");
        assert!(
            !sh.procs[1].as_ref().unwrap().info.parked,
            "the sleeper is to look again"
        );
        // (The running task is out of the table for its slice.)
        cx.cur = sh.procs[0].take().unwrap().info;
        let tasks = k
            .visible_tasks(&cx, &[], &GuestMemory::new(0, 4096))
            .unwrap()
            .0;
        let sleeper = tasks.iter().find(|t| t.pid == 2).expect("it is listed");
        assert_eq!(sleeper.state, 'S');
    }

    /// A CPU whose system call waits in the kernel's hands until told to go on.
    struct Held {
        began: mpsc::Sender<()>,
        go_on: mpsc::Receiver<()>,
    }
    impl Vcpu for Held {
        fn run(&mut self, _m: &mut GuestMemory) -> Result<Exit, VcpuError> {
            unreachable!()
        }
        fn syscall_nr(&self) -> u64 {
            // (Told so by the sender going away: no later look waits.)
            if self.began.send(()).is_ok() {
                let _ = self.go_on.recv();
            }
            NR_GETPID
        }
        fn syscall_args(&self) -> [u64; 6] {
            [0; 6]
        }
        fn set_syscall_ret(&mut self, _v: u64) {}
        fn reg(&self, _i: usize) -> u64 {
            0
        }
        fn set_reg(&mut self, _i: usize, _v: u64) {}
        fn pc(&self) -> u64 {
            0
        }
        fn set_pc(&mut self, _v: u64) {}
        fn sp(&self) -> u64 {
            0
        }
        fn set_sp(&mut self, _v: u64) {}
        fn set_tls(&mut self, _v: u64) {}
        fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
            unreachable!()
        }
        fn reset(&mut self, _e: u64, _s: u64) {}
    }

    /// What other tasks do to one in the middle of a step on another CPU is
    /// done to it, not to the stand-in others see meanwhile: the mark of a
    /// memory cgroup's kill (whose snapshot was missing without it), a
    /// process group, an I/O priority, a `continued` its parent was told of.
    #[test]
    fn what_others_change_in_a_task_in_the_middle_of_a_step_is_kept() {
        let (began, in_step) = mpsc::channel();
        let (go_on, held) = mpsc::channel();
        let mut k = kernel_only();
        k.boot(
            Box::new(Held { began, go_on: held }),
            GuestMemory::new(0x1_0000, 64 * PAGE),
        );
        let (mut vcpu, serial, space) = {
            let sh = k.shared.get_mut().unwrap();
            let space = Arc::clone(&sh.spaces[0]);
            let p = sh.procs[0].as_mut().unwrap();
            p.info.continued = true;
            (p.vcpu.take().unwrap(), p.info.serial, space)
        };
        let k = &k;
        std::thread::scope(|s| {
            let step = s.spawn(|| {
                let mut mem = space.lock().unwrap();
                let start = crate::clock::now_monotonic().as_nanos();
                k.smp_service_step(0, serial, Exit::Syscall, vcpu.as_mut(), &mut mem, start)
            });
            in_step
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("the step reads its system call");
            {
                let mut sh = k.shared.lock().unwrap();
                let info = &mut sh.procs[0].as_mut().unwrap().info;
                info.oom_victim = true;
                info.pgid = 77;
                info.ioprio = 0x4007;
                info.continued = false;
            }
            drop(go_on);
            step.join().unwrap();
        });
        let sh = k.shared.lock().unwrap();
        let info = &sh.procs[0].as_ref().unwrap().info;
        assert!(info.oom_victim);
        assert_eq!((info.pgid, info.ioprio), (77, 0x4007));
        assert!(!info.continued);
    }

    /// A `SIGCONT` or `SIGKILL` that comes while the task's own step stops it
    /// ends that stop.
    #[test]
    fn a_task_stopped_by_a_step_during_which_it_was_continued_runs_on() {
        for (sig, continued) in [(signal::SIGCONT, true), (signal::SIGKILL, false)] {
            let (began, in_step) = mpsc::channel();
            let (go_on, held) = mpsc::channel();
            let mut k = kernel_only();
            k.boot(
                Box::new(Held { began, go_on: held }),
                GuestMemory::new(0x1_0000, 64 * PAGE),
            );
            let (mut vcpu, serial, space) = {
                let sh = k.shared.get_mut().unwrap();
                let space = Arc::clone(&sh.spaces[0]);
                let p = sh.procs[0].as_mut().unwrap();
                p.info.pid = 5;
                p.info.tgid = 5;
                p.info.pending = 1 << (19 - 1);
                (p.vcpu.take().unwrap(), p.info.serial, space)
            };
            let k = &k;
            std::thread::scope(|s| {
                let step = s.spawn(|| {
                    let mut mem = space.lock().unwrap();
                    let start = crate::clock::now_monotonic().as_nanos();
                    k.smp_service_step(0, serial, Exit::Syscall, vcpu.as_mut(), &mut mem, start)
                });
                in_step
                    .recv_timeout(std::time::Duration::from_secs(60))
                    .expect("the step reads its system call");
                {
                    let mut sh = k.shared.lock().unwrap();
                    let info = &mut sh.procs[0].as_mut().unwrap().info;
                    info.raise(sig);
                    assert_eq!(signal::apply_stop_cont(info, sig), None);
                }
                drop(go_on);
                step.join().unwrap();
            });
            let sh = k.shared.lock().unwrap();
            let info = &sh.procs[0].as_ref().unwrap().info;
            assert_eq!(info.run, RunState::Running, "signal {sig}");
            assert_eq!(info.continued, continued, "signal {sig}");
        }
    }

    /// A user namespace's map written while a task of the namespace is in a
    /// step of its own gives that task its ids all the same. The writer
    /// finds the task's stand-in in the table then, and what it set there
    /// went with the stand-in as the step ended: the task stayed the
    /// overflow id, and a child whose parent had just mapped it as root
    /// read its uid as 65534 (`userns_caps` on several CPUs, now and then).
    #[test]
    fn ids_a_map_gives_a_task_in_the_middle_of_a_step_are_its_own() {
        const NS: u32 = 1;
        let ids = |k: &Kernel| {
            let sh = k.shared.lock().unwrap();
            let c = sh.procs[0].as_ref().unwrap().info.creds;
            [
                c.ruid, c.euid, c.suid, c.fsuid, c.rgid, c.egid, c.sgid, c.fsgid,
            ]
        };
        let (began, in_step) = mpsc::channel();
        let (go_on, held) = mpsc::channel();
        let mut k = kernel_only();
        k.boot(
            Box::new(Held { began, go_on: held }),
            GuestMemory::new(0x1_0000, 64 * PAGE),
        );
        // The task, root so far, is alone in a user namespace of its own
        // that nobody has written a map for.
        let mut info = {
            let sh = k.shared.get_mut().unwrap();
            std::mem::take(&mut sh.procs[0].as_mut().unwrap().info)
        };
        k.enter_user_namespace(&mut info, NS, 0).unwrap();
        info.ns.user = NS;
        let (mut vcpu, serial, space) = {
            let sh = k.shared.get_mut().unwrap();
            let space = Arc::clone(&sh.spaces[0]);
            let p = sh.procs[0].as_mut().unwrap();
            p.info = info;
            (p.vcpu.take().unwrap(), p.info.serial, space)
        };
        assert_eq!(ids(&k), [userns::OVERFLOW_ID; 8]);
        let k = &k;
        std::thread::scope(|s| {
            let step = s.spawn(|| {
                let mut mem = space.lock().unwrap();
                let start = crate::clock::now_monotonic().as_nanos();
                k.smp_service_step(0, serial, Exit::Syscall, vcpu.as_mut(), &mut mem, start)
            });
            in_step
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("the step reads its system call");
            // Root of the namespace above maps the task's ids as root's.
            let mut writer = ServiceCtx::default();
            (writer.cur.pid, writer.cur.tgid) = (2, 2);
            writer.cur.caps = caps::CapSets::full();
            {
                let mut sh = k.shared.lock().unwrap();
                for kind in [userns::IdKind::Uid, userns::IdKind::Gid] {
                    k.write_id_map(&mut sh, &mut writer, NS, kind, "0 0 1")
                        .unwrap();
                }
            }
            drop(go_on);
            assert!(matches!(step.join().unwrap(), SliceStep::Continue));
        });
        assert_eq!(ids(k), [0; 8]);
    }

    /// `/dev/tty` is the controlling terminal: the console (with working
    /// termios ioctls) for an interactive session, the stdio pty when there is
    /// one, and ENXIO when the process has no terminal at all.
    #[test]
    fn dev_tty_opens_the_controlling_terminal() {
        let (mut k, mut mem, mut v, mut cx) = setup();
        let dev = Box::new(crate::fs::DevFs::new());
        k.vfs.get_mut().unwrap().mount("/dev", dev);
        let path = 0x1_0000;
        mem.write_init(path, b"/dev/tty\0").unwrap();
        let open = [AT_FDCWD as u64, path, 2, 0, 0, 0]; // O_RDWR
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Openat, open),
            err(Errno::ENXIO),
            "no controlling terminal"
        );
        k.set_interactive(true);
        let fd = call(&k, &mut cx, &mut mem, &mut v, Sysno::Openat, open);
        assert!(fd >= 3);
        assert!(matches!(cx.cur.fds.get(fd as i32), Some(Fd::Tty)));
        // tcgetattr / tcsetattr (echo off) / tcgetattr round-trip.
        let t = 0x1_1000;
        let tcgets = [fd as u64, 0x5401, t, 0, 0, 0];
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Ioctl, tcgets), 0);
        let lflag = mem.read_u32(t + 12).unwrap();
        assert_ne!(lflag & 0o10, 0, "ECHO on by default");
        mem.write(t + 12, &(lflag & !0o10).to_le_bytes()).unwrap();
        let tcsets = [fd as u64, 0x5402, t, 0, 0, 0];
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Ioctl, tcsets), 0);
        mem.write(t + 12, &0u32.to_le_bytes()).unwrap();
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Ioctl, tcgets), 0);
        assert_eq!(mem.read_u32(t + 12).unwrap(), lflag & !0o10);
        // A session whose terminal is a pty: /dev/tty is that pty's slave
        // (a pty on stdio alone doesn't make it one).
        let n = k.ptys.lock().unwrap().alloc();
        cx.cur.fds.insert(0, Fd::PtySlave(n));
        cx.cur.sid = 7;
        cx.cur.pid = 7;
        cx.cur.tgid = 7;
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Openat, open),
            err(Errno::ENXIO),
            "a new session has no terminal"
        );
        k.ptys.lock().unwrap().set_ctty(n, 7, 7);
        let fd = call(&k, &mut cx, &mut mem, &mut v, Sysno::Openat, open);
        assert!(matches!(cx.cur.fds.get(fd as i32), Some(Fd::PtySlave(p)) if *p == n));
    }

    #[test]
    fn fault_with_no_handler_is_not_delivered() {
        use crate::vcpu::Backend;
        let backend = crate::vcpu::interp_x86::X86Backend::new(Arch::X86_64).unwrap();
        let mut vcpu = backend.new_vcpu(0x1_1111, 0x1_3000).unwrap();
        let (k, mut mem, _v, mut cx) = setup();
        // SIG_DFL for SIGSEGV: not deliverable (stays a fatal fault).
        assert!(!k.deliver_fault_signal(
            &mut cx,
            signal::Fault::segv(k.arch, 0, false, false, false),
            vcpu.as_mut(),
            &mut mem
        ));
    }

    #[test]
    fn rt_sigaction_stores_and_returns_old_handler() {
        let (k, mut mem, mut v, mut cx) = setup();
        let act = 0x1_0000;
        let oldact = 0x1_0100;

        // Install handler 0xdead for SIGINT (2).
        mem.write_init(act, &0xdeadu64.to_le_bytes()).unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::RtSigaction,
                [2, act, 0, 8, 0, 0]
            ),
            0
        );
        assert_eq!(cx.cur.handlers.get(2).handler, 0xdead);

        // Install 0xbeef and read back the previous (0xdead) via oldact.
        mem.write_init(act, &0xbeefu64.to_le_bytes()).unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::RtSigaction,
                [2, act, oldact, 8, 0, 0]
            ),
            0
        );
        assert_eq!(mem.read_u64(oldact).unwrap(), 0xdead);
        assert_eq!(cx.cur.handlers.get(2).handler, 0xbeef);
    }

    #[test]
    fn rt_sigaction_rejects_sigkill() {
        let (k, mut mem, mut v, mut cx) = setup();
        let act = 0x1_0000;
        mem.write_init(act, &1u64.to_le_bytes()).unwrap();
        // SIGKILL (9) and SIGSTOP (19) dispositions cannot change.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::RtSigaction,
                [9, act, 0, 8, 0, 0]
            ),
            -22
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::RtSigaction,
                [19, act, 0, 8, 0, 0]
            ),
            -22
        );
    }

    #[test]
    fn rt_sigprocmask_setmask_and_readback() {
        let (k, mut mem, mut v, mut cx) = setup();
        let set = 0x1_0000;
        let oldset = 0x1_0100;
        mem.write_init(set, &0b1010u64.to_le_bytes()).unwrap();

        // SIG_SETMASK (2) replaces the mask.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::RtSigprocmask,
                [2, set, 0, 8, 0, 0]
            ),
            0
        );
        assert_eq!(cx.cur.blocked, 0b1010);

        // Read it back through oldset (set == 0 leaves the mask unchanged).
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::RtSigprocmask,
                [0, 0, oldset, 8, 0, 0]
            ),
            0
        );
        assert_eq!(mem.read_u64(oldset).unwrap(), 0b1010);
    }

    #[test]
    fn kill_self_then_deliver_terminates() {
        let (k, mut mem, mut v, mut cx) = setup();
        // kill(pid 1 == self, SIGTERM=15) sets the pending bit.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Kill,
                [1, 15, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(cx.cur.pending, 1 << 14);

        // Default disposition of SIGTERM is TERMINATE -> a signal death (which
        // wait4 encodes as WIFSIGNALED with termsig 15, not a WIFEXITED code).
        k.deliver_pending_signals(&mut cx, &mut v, &mut mem);
        assert!(matches!(
            cx.cur.run,
            RunState::Zombie(ExitCause::Signaled(15))
        ));
    }

    #[test]
    fn kill_nonexistent_pid_is_esrch() {
        let (k, mut mem, mut v, mut cx) = setup();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Kill,
                [999, 15, 0, 0, 0, 0]
            ),
            -3
        );
    }

    #[test]
    fn alarm_arms_a_timer_that_posts_sigalrm() {
        let (k, mut mem, mut v, mut cx) = setup();
        // alarm(0) with nothing armed returns 0 and stays disarmed.
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Alarm, [0; 6]), 0);
        assert_eq!(cx.cur.alarm_deadline, None);
        // alarm(5) arms a one-shot ~5s out; a re-arm returns the ~5s remaining.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Alarm,
                [5, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert!(cx.cur.alarm_deadline.is_some());
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Alarm,
            [10, 0, 0, 0, 0, 0],
        );
        assert!((4..=5).contains(&r), "prior alarm had ~5s left, got {r}");

        // Firing at/after the deadline posts SIGALRM and disarms the one-shot.
        let dl = cx.cur.alarm_deadline.unwrap();
        assert!(!fire_alarm_if_due(&mut cx.cur, dl - 1), "not yet due");
        assert!(fire_alarm_if_due(&mut cx.cur, dl), "due → fires");
        assert_eq!(cx.cur.pending & (1 << (SIGALRM - 1)), 1 << (SIGALRM - 1));
        assert_eq!(cx.cur.alarm_deadline, None, "one-shot disarms");

        // A periodic timer re-arms to the next interval when it fires.
        cx.cur.pending = 0;
        cx.cur.alarm_interval_ns = 1_000_000_000; // 1s
        cx.cur.alarm_deadline = Some(1000);
        assert!(fire_alarm_if_due(&mut cx.cur, 1000));
        assert_eq!(
            cx.cur.alarm_deadline,
            Some(1000 + 1_000_000_000),
            "periodic re-arms"
        );
    }

    #[test]
    fn signalfd_reads_pending_masked_signals() {
        let (k, mut mem, mut v, mut cx) = setup();
        let maskptr = 0x1_0000;
        mem.write_init(maskptr, &(1u64 << 9).to_le_bytes()).unwrap(); // SIGUSR1(10)
        // signalfd4(-1, {SIGUSR1}, 8, 0) creates a new signalfd.
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Signalfd4,
            [(-1i64) as u64, maskptr, 8, 0, 0, 0],
        );
        assert!(fd >= 3, "a fresh fd, got {fd}");
        // With SIGUSR1 pending, a read returns one 128-byte siginfo and dequeues it.
        cx.cur.pending = 1u64 << 9;
        let buf = 0x1_1000;
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Read,
            [fd as u64, buf, 128, 0, 0, 0],
        );
        assert_eq!(r, 128);
        assert_eq!(mem.read_u32(buf).unwrap(), 10, "ssi_signo = SIGUSR1");
        assert_eq!(cx.cur.pending, 0, "the signal is consumed by the read");
    }

    #[test]
    fn rt_sigtimedwait_dequeues_pending_or_times_out() {
        let (k, mut mem, mut v, mut cx) = setup();
        let (set, timeout) = (0x1_0000, 0x1_0100);
        mem.write_init(set, &(1u64 << 9).to_le_bytes()).unwrap(); // wait for SIGUSR1(10)
        mem.write_init(timeout, &[0u8; 16]).unwrap(); // {0,0}: non-blocking poll
        // Nothing pending → EAGAIN.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::RtSigtimedwait,
                [set, 0, timeout, 8, 0, 0]
            ),
            err(Errno::EAGAIN)
        );
        // SIGUSR1 pending → returns 10 and dequeues it.
        cx.cur.pending = 1u64 << 9;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::RtSigtimedwait,
                [set, 0, timeout, 8, 0, 0]
            ),
            10
        );
        assert_eq!(cx.cur.pending, 0, "the accepted signal is dequeued");
    }

    #[test]
    fn kill_targets_process_groups() {
        let (k, mut mem, mut v, mut cx) = setup(); // caller pid 1, pgid 0 → group 1
        {
            let mut sh = k.shared.lock().unwrap();
            for (pid, pgid) in [(2, 7), (3, 7), (4, 9)] {
                let mut p = make_proc(pid, pid, 0, false);
                p.info.pgid = pgid;
                sh.procs.push(Some(p));
            }
        }
        let bit = 1u64 << 9; // SIGUSR1 = 10
        let pending = |pid: i32| {
            k.shared
                .lock()
                .unwrap()
                .procs
                .iter()
                .flatten()
                .find(|p| p.info.pid == pid)
                .unwrap()
                .info
                .pending
        };
        // kill(-7, SIGUSR1): both group-7 members, not group 9.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Kill,
                [(-7i64) as u64, 10, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(pending(2) & bit, bit);
        assert_eq!(pending(3) & bit, bit);
        assert_eq!(pending(4) & bit, 0, "a different group is untouched");
        // kill(-99): no such group → ESRCH.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Kill,
                [(-99i64) as u64, 10, 0, 0, 0, 0]
            ),
            err(Errno::ESRCH)
        );
        // kill(0): the caller's own group (pgid 1) — the caller gets it.
        cx.cur.pending = 0;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Kill,
                [0, 10, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(cx.cur.pending & bit, bit);
    }

    /// Open a file, seed it, and return its fd — for the I/O syscall tests.
    fn open_seeded(
        k: &mut Kernel,
        cx: &mut ServiceCtx,
        mem: &mut GuestMemory,
        v: &mut DummyVcpu,
        content: &[u8],
    ) -> u64 {
        let path = 0x1_0000;
        mem.write_init(path, b"/f\0").unwrap();
        let fd = call(
            k,
            cx,
            mem,
            v,
            Sysno::Openat,
            [AT_CWD, path, 0o102, 0o644, 0, 0],
        ) as u64;
        let src = 0x1_3000;
        mem.write_init(src, content).unwrap();
        call(
            k,
            cx,
            mem,
            v,
            Sysno::Write,
            [fd, src, content.len() as u64, 0, 0, 0],
        );
        fd
    }

    #[test]
    fn pread_pwrite_do_not_move_the_offset() {
        let (mut k, mut mem, mut v, mut cx) = setup();
        let fd = open_seeded(&mut k, &mut cx, &mut mem, &mut v, b"0123456789");
        // Read the fd position back to 0 via lseek, then pread at offset 4.
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Lseek,
            [fd, 0, 0, 0, 0, 0],
        );
        let buf = 0x1_2000;
        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Pread64,
            [fd, buf, 3, 4, 0, 0],
        );
        assert_eq!(n, 3);
        assert_eq!(mem.read_vec(buf, 3).unwrap(), b"456");
        // The fd position is still 0, so a plain read starts at the beginning.
        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Read,
            [fd, buf, 2, 0, 0, 0],
        );
        assert_eq!(n, 2);
        assert_eq!(mem.read_vec(buf, 2).unwrap(), b"01");
        // pwrite at offset 4 overwrites in place, again without moving the pos.
        let src = 0x1_1000;
        mem.write_init(src, b"XY").unwrap();
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Pwrite64,
            [fd, src, 2, 4, 0, 0],
        );
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Lseek,
            [fd, 0, 0, 0, 0, 0],
        );
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Read,
            [fd, buf, 10, 0, 0, 0],
        );
        assert_eq!(mem.read_vec(buf, 10).unwrap(), b"0123XY6789");
    }

    #[test]
    fn ftruncate_and_truncate_resize() {
        let (mut k, mut mem, mut v, mut cx) = setup();
        let fd = open_seeded(&mut k, &mut cx, &mut mem, &mut v, b"abcdef");
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Ftruncate,
                [fd, 3, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(k.vfs.lock().unwrap().stat("/f").unwrap().size, 3);
        // truncate by path can also grow (zero-extend).
        let path = 0x1_0000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Truncate,
                [path, 8, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(k.vfs.lock().unwrap().stat("/f").unwrap().size, 8);
    }

    #[test]
    fn statx_reports_size_and_mode() {
        let (mut k, mut mem, mut v, mut cx) = setup();
        open_seeded(&mut k, &mut cx, &mut mem, &mut v, b"hello world");
        let path = 0x1_0000;
        let buf = 0x1_2000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Statx,
                [AT_CWD, path, 0, 0x7ff, buf, 0]
            ),
            0
        );
        // stx_size @40, stx_mode @28.
        assert_eq!(
            u64::from_le_bytes(mem.read_vec(buf + 40, 8).unwrap().try_into().unwrap()),
            11
        );
        let mode = u16::from_le_bytes(mem.read_vec(buf + 28, 2).unwrap().try_into().unwrap());
        assert_eq!(mode & 0o170000, 0o100000, "S_IFREG");
    }

    #[test]
    fn sendfile_copies_between_files() {
        let (mut k, mut mem, mut v, mut cx) = setup();
        let infd = open_seeded(&mut k, &mut cx, &mut mem, &mut v, b"payload!");
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Lseek,
            [infd, 0, 0, 0, 0, 0],
        );
        // A second file as the destination.
        let path2 = 0x1_1000;
        mem.write_init(path2, b"/g\0").unwrap();
        let outfd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_CWD, path2, 0o102, 0o644, 0, 0],
        ) as u64;
        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Sendfile,
            [outfd, infd, 0, 8, 0, 0],
        );
        assert_eq!(n, 8);
        assert_eq!(k.vfs.lock().unwrap().stat("/g").unwrap().size, 8);
        let buf = 0x1_2000;
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Lseek,
            [outfd, 0, 0, 0, 0, 0],
        );
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Read,
            [outfd, buf, 8, 0, 0, 0],
        );
        assert_eq!(mem.read_vec(buf, 8).unwrap(), b"payload!");
    }

    #[test]
    fn session_and_pgid_tracking() {
        let (k, mut mem, mut v, mut cx) = setup();
        cx.cur.pid = 5;
        // getpgid(0) defaults to the pid.
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Getpgid, [0; 6]),
            5
        );
        // setpgid(0, 42) sets it.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Setpgid,
                [0, 42, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Getpgid, [0; 6]),
            42
        );
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Getpgrp, [0; 6]),
            42
        );
        // setsid starts a new session: sid = pgid = pid.
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Setsid, [0; 6]),
            5
        );
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Getsid, [0; 6]),
            5
        );
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::Getpgid, [0; 6]),
            5
        );
    }

    #[test]
    fn memfd_create_is_a_readwrite_fd() {
        let (k, mut mem, mut v, mut cx) = setup();
        let name = 0x1_0000;
        mem.write_init(name, b"scratch\0").unwrap();
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::MemfdCreate,
            [name, 0, 0, 0, 0, 0],
        );
        assert!(fd >= 3, "a real fd");
        let fd = fd as u64;
        let src = 0x1_2000;
        mem.write_init(src, b"data").unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [fd, src, 4, 0, 0, 0]
            ),
            4
        );
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Lseek,
            [fd, 0, 0, 0, 0, 0],
        );
        let buf = 0x1_3000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [fd, buf, 4, 0, 0, 0]
            ),
            4
        );
        assert_eq!(mem.read_vec(buf, 4).unwrap(), b"data");
    }

    #[test]
    fn close_range_closes_fds() {
        let (mut k, mut mem, mut v, mut cx) = setup();
        let fd = open_seeded(&mut k, &mut cx, &mut mem, &mut v, b"x");
        assert!(fd >= 3);
        // Close everything from `fd` up; a subsequent op on it is EBADF.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::CloseRange,
                [fd, u64::from(u32::MAX), 0, 0, 0, 0]
            ),
            0
        );
        let buf = 0x1_2000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [fd, buf, 1, 0, 0, 0]
            ),
            -9
        ); // EBADF
    }

    #[test]
    fn shared_file_mmap_flushes_writes_back() {
        // The apk large-file extraction pattern: create, ftruncate to size,
        // mmap(MAP_SHARED, PROT_WRITE), store into the mapping, munmap — and
        // the bytes must land in the file (this was the "node reads as zeros"
        // bug: MAP_SHARED writes were never flushed).
        let (mut k, mut mem, mut v, mut cx) = setup();
        // A small mmap arena inside the 16-page test region.
        let fd = open_seeded(&mut k, &mut cx, &mut mem, &mut v, b"");
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Ftruncate,
                [fd, 6, 0, 0, 0, 0]
            ),
            0
        );
        // mmap(NULL, 4096, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0).
        let base = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Mmap,
            [0, 4096, 0x3, 0x1, fd, 0],
        );
        assert!(base > 0, "mmap returned {base}");
        let base = base as u64;
        // Store "hello!" into the mapping (as a guest memcpy would).
        mem.write(base, b"hello!").unwrap();
        // munmap flushes it back to the file.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Munmap,
                [base, 4096, 0, 0, 0, 0]
            ),
            0
        );
        // Read the file: it now holds the mapped bytes, not zeros.
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Lseek,
            [fd, 0, 0, 0, 0, 0],
        );
        let buf = 0x1_2000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [fd, buf, 6, 0, 0, 0]
            ),
            6
        );
        assert_eq!(mem.read_vec(buf, 6).unwrap(), b"hello!");
    }

    #[test]
    fn threads_sharing_an_address_space_get_disjoint_mmaps() {
        // Every task in one address space (CLONE_VM — every pthread) allocates
        // from the same per-mm `Arena`, so two threads can never be handed
        // overlapping ranges. Before the arena was shared, each thread bumped
        // its own copy of the cursor from the same start and they collided —
        // fatal once a JIT dropped code onto memory a sibling thought was free.
        let (k, mut mem, mut v, mut cx) = setup();
        cx.cur.mm = 0;

        let a = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Mmap,
            [0, 4096, 0x3, 0x22, u64::MAX, 0],
        );
        let b = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Mmap,
            [0, 4096, 0x3, 0x22, u64::MAX, 0],
        );
        assert!(a > 0 && b > 0, "mmaps returned {a}, {b}");
        let (a, b) = (a as u64, b as u64);
        assert!(
            a.abs_diff(b) >= 4096,
            "sibling mmaps overlap: A={a:#x} B={b:#x}"
        );
    }

    #[test]
    fn munmap_returns_the_range_to_the_arena_for_reuse() {
        // The arena must be an allocator, not a bump pointer: a guest that
        // cycles mappings (a JS engine recycling JIT/heap blocks) would
        // otherwise walk the cursor to the floor and start failing with ENOMEM
        // while nearly the whole arena sat free.
        let (k, mut mem, mut v, mut cx) = setup();
        cx.cur.mm = 0;
        // A 3-page arena: exactly three single-page mmaps fit.

        let anon = [0u64, 4096, 0x3, 0x22, u64::MAX, 0];

        let a = call(&k, &mut cx, &mut mem, &mut v, Sysno::Mmap, anon);
        let b = call(&k, &mut cx, &mut mem, &mut v, Sysno::Mmap, anon);
        let c = call(&k, &mut cx, &mut mem, &mut v, Sysno::Mmap, anon);
        assert!(a > 0 && b > 0 && c > 0);
        // Arena is now full: a fourth fails.
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Mmap, anon), -12); // ENOMEM

        // Free the middle one and the next mmap must reuse exactly that page,
        // rather than reporting the arena exhausted.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Munmap,
                [b as u64, 4096, 0, 0, 0, 0]
            ),
            0
        );
        let reused = call(&k, &mut cx, &mut mem, &mut v, Sysno::Mmap, anon);
        assert_eq!(reused, b, "munmap'd page must be handed out again");

        // Freeing all three coalesces back into one contiguous run, so a
        // 3-page mmap fits again.
        for p in [a, b, c] {
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Munmap,
                [p as u64, 4096, 0, 0, 0, 0],
            );
        }
        let big = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Mmap,
            [0, 3 * 4096, 0x3, 0x22, u64::MAX, 0],
        );
        assert!(
            big > 0,
            "coalesced free space must satisfy a 3-page mmap, got {big}"
        );
    }

    #[test]
    fn mmap_fixed_noreplace_fails_eexist_over_mapped_but_places_when_free() {
        // MAP_FIXED_NOREPLACE (0x100000) must be atomic: EEXIST over an occupied
        // range (never relocate, never clobber), exact placement over a free one.
        let (k, mut mem, mut v, mut cx) = setup();
        cx.cur.mm = 0;
        const NOREPLACE: u64 = 0x02 | 0x20 | 0x10_0000; // PRIVATE|ANON|FIXED_NOREPLACE
        // 0x1_0000..0x1_4000 is mapped by setup(): a NOREPLACE there is EEXIST.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Mmap,
                [0x1_0000, 4096, 0x3, NOREPLACE, u64::MAX, 0]
            ),
            err(Errno::EEXIST),
        );
        // A partial overlap (page 0x1_3000 is mapped) is still EEXIST, atomically.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Mmap,
                [0x1_3000, 2 * 4096, 0x3, NOREPLACE, u64::MAX, 0]
            ),
            err(Errno::EEXIST),
        );
        // A free, in-bounds page is placed exactly at the requested address.
        let want = 0x1_9000;
        let got = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Mmap,
            [want, 4096, 0x3, NOREPLACE, u64::MAX, 0],
        );
        assert_eq!(got, want as i64, "free NOREPLACE lands exactly at addr");
        mem.write_u64(want, 0xfeed).unwrap();
        assert_eq!(mem.read_u64(want).unwrap(), 0xfeed);
    }

    #[test]
    fn prlimit_nofile_is_tracked_and_hard_capped() {
        const NOFILE: u64 = 7;
        let (k, mut mem, mut v, mut cx) = setup();
        let buf = 0x1_2000;
        // getrlimit reports the default (1024, 4096).
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Getrlimit,
                [NOFILE, buf, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(mem.read_u64(buf).unwrap(), 1024);
        assert_eq!(mem.read_u64(buf + 8).unwrap(), 4096);
        // Try to raise both soft and hard to a million (node/V8's binary
        // search). The hard limit is capped, and the soft is clamped to it.
        let newl = 0x1_2100;
        mem.write(newl, &1_048_576u64.to_le_bytes()).unwrap();
        mem.write(newl + 8, &1_048_576u64.to_le_bytes()).unwrap();
        // prlimit64(pid=0, NOFILE, new_limit, old_limit=0)
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Prlimit64,
                [0, NOFILE, newl, 0, 0, 0]
            ),
            0
        );
        // getrlimit now reports the capped values, not a million.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Getrlimit,
                [NOFILE, buf, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            mem.read_u64(buf).unwrap(),
            4096,
            "soft clamped to the hard cap"
        );
        assert_eq!(mem.read_u64(buf + 8).unwrap(), 4096, "hard capped");
    }

    #[test]
    fn fcntl_on_a_closed_fd_is_ebadf() {
        let (k, mut mem, mut v, mut cx) = setup();
        // F_SETFD (2) on an unopened fd must fail — else a "cloexec every fd
        // until EBADF" loop never terminates.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [99, 2, 1, 0, 0, 0]
            ),
            -9
        );
    }

    #[test]
    fn ioctl_fd_flag_requests_and_tty_fallback() {
        let (k, mut mem, mut v, mut cx) = setup();
        // A closed fd is EBADF (-9), so a "FIOCLEX every fd until EBADF" loop
        // terminates — the blanket ENOTTY stub used to spin such loops.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Ioctl,
                [99, 0x5451, 0, 0, 0, 0]
            ),
            -9
        );
        // FIOCLEX (0x5451) on an open fd (stdin) succeeds as an accepted no-op.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Ioctl,
                [0, 0x5451, 0, 0, 0, 0]
            ),
            0
        );
        // A terminal request (TIOCGWINSZ 0x5413) on a non-tty fd is ENOTTY (-25).
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Ioctl,
                [0, 0x5413, 0x1_2000, 0, 0, 0]
            ),
            -25
        );
    }

    #[test]
    fn a_filesystems_own_ioctls_reach_it() {
        let (mut k, mut mem, mut v, mut cx) = setup();
        k.vfs
            .get_mut()
            .unwrap()
            .mount("/q", Box::new(testutil::Queried));
        let mut open = |mem: &mut GuestMemory, path: &[u8], flags: u64| {
            mem.write_init(0x1_0000, path).unwrap();
            call(
                &k,
                &mut cx,
                mem,
                &mut v,
                Sysno::Openat,
                [AT_CWD, 0x1_0000, flags, 0, 0, 0],
            )
        };
        // The root opens O_RDONLY | O_DIRECTORY (arm64's), but can't be listed.
        let root = open(&mut mem, b"/q\0", 0o40_000);
        assert!(root >= 0, "{root}");
        let file = open(&mut mem, b"/q/f\0", 0);
        assert!(file >= 0, "{file}");
        let (root, file) = (root as u64, file as u64);
        let mut call = |mem: &mut GuestMemory, s, a| call(&k, &mut cx, mem, &mut v, s, a);
        assert_eq!(
            call(&mut mem, Sysno::Getdents64, [root, 0x1_2000, PAGE, 0, 0, 0]),
            err(Errno::EPERM)
        );
        let buf = 0x1_1000;
        for fd in [root, file] {
            let mut req = vec![0u8; 64];
            req[8..16].copy_from_slice(b"bin/sh\0\0");
            mem.write_init(buf, &req).unwrap();
            assert_eq!(
                call(
                    &mut mem,
                    Sysno::Ioctl,
                    [fd, testutil::apkg_req(1, 64), buf, 0, 0, 0]
                ),
                0
            );
            // The reply, copied over the start of the buffer.
            assert_eq!(mem.read_vec(buf, 13).unwrap(), b"answer:bin/sh");
            // The filesystem's errors are the ioctl's.
            assert_eq!(
                call(
                    &mut mem,
                    Sysno::Ioctl,
                    [fd, testutil::apkg_req(2, 64), buf, 0, 0, 0]
                ),
                err(Errno::ERANGE)
            );
            // What it doesn't know is ENOTTY, as is any other type.
            assert_eq!(
                call(
                    &mut mem,
                    Sysno::Ioctl,
                    [fd, testutil::apkg_req(9, 64), buf, 0, 0, 0]
                ),
                err(Errno::ENOTTY)
            );
            let other = testutil::apkg_req(1, 64) & !0xff00 | u64::from(b'b') << 8;
            assert_eq!(
                call(&mut mem, Sysno::Ioctl, [fd, other, buf, 0, 0, 0]),
                err(Errno::ENOTTY)
            );
            // A buffer running into unmapped memory is EFAULT (the region
            // mapped ends at 0x1_4000).
            assert_eq!(
                call(
                    &mut mem,
                    Sysno::Ioctl,
                    [fd, testutil::apkg_req(1, 4096), 0x1_3800, 0, 0, 0]
                ),
                err(Errno::EFAULT)
            );
            // The generic requests still work.
            assert_eq!(call(&mut mem, Sysno::Ioctl, [fd, 0x5451, 0, 0, 0, 0]), 0);
        }
        // A file of another filesystem knows no apkg request.
        let tmp = open_tmp(&mut mem, &mut call);
        assert_eq!(
            call(
                &mut mem,
                Sysno::Ioctl,
                [tmp, testutil::apkg_req(1, 64), buf, 0, 0, 0]
            ),
            err(Errno::ENOTTY)
        );
    }

    fn open_tmp(
        mem: &mut GuestMemory,
        call: &mut impl FnMut(&mut GuestMemory, Sysno, [u64; 6]) -> i64,
    ) -> u64 {
        mem.write_init(0x1_0000, b"/t\0").unwrap();
        let fd = call(mem, Sysno::Openat, [AT_CWD, 0x1_0000, 0o102, 0o644, 0, 0]);
        assert!(fd >= 0, "{fd}");
        fd as u64
    }

    #[test]
    fn credential_setters_succeed_as_root() {
        let (k, mut mem, mut v, mut cx) = setup();
        for s in [
            Sysno::Setuid,
            Sysno::Setgid,
            Sysno::Setresuid,
            Sysno::Setgroups,
        ] {
            assert_eq!(call(&k, &mut cx, &mut mem, &mut v, s, [0; 6]), 0, "{s:?}");
        }
        // getresuid writes (0,0,0).
        let (a, b, c) = (0x1_2000, 0x1_2010, 0x1_2020);
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Getresuid,
                [a, b, c, 0, 0, 0]
            ),
            0
        );
        assert_eq!(mem.read_u32(a).unwrap(), 0);
    }

    /// Guest memory for the `execve` argument tests: 8 MiB mapped at 1 MiB,
    /// the page above it left unmapped.
    fn arg_mem() -> GuestMemory {
        let mut mem = GuestMemory::new(0x10_0000, 16 * 1024 * 1024);
        mem.map(0x10_0000, 8 * 1024 * 1024, Prot::rw()).unwrap();
        mem
    }

    /// The end of `arg_mem`'s mapping: the first unmapped byte.
    const ARG_MEM_END: u64 = 0x10_0000 + 8 * 1024 * 1024;

    /// Lay `strings` out (each NUL-terminated) from `at`, then a NULL-ended
    /// array of `w`-byte pointers to them: the array's address.
    fn put_strings(mem: &mut GuestMemory, mut at: u64, strings: &[&[u8]], w: u64) -> u64 {
        let mut ptrs = Vec::new();
        for s in strings {
            ptrs.push(at);
            mem.write(at, s).unwrap();
            mem.write(at + s.len() as u64, &[0]).unwrap();
            at += s.len() as u64 + 1;
        }
        let array = at.next_multiple_of(8);
        for (i, p) in ptrs.iter().chain([&0]).enumerate() {
            mem.write(array + i as u64 * w, &p.to_le_bytes()[..w as usize])
                .unwrap();
        }
        array
    }

    const STACK_8M: u64 = 8 * 1024 * 1024;

    #[test]
    fn exec_strings_are_whole_up_to_max_arg_strlen() {
        let mut mem = arg_mem();
        // A 131000-byte argument and one of exactly MAX_ARG_STRLEN with its NUL.
        let long = vec![b'a'; 131_000];
        let longest = vec![b'b'; MAX_ARG_STRLEN as usize - 1];
        let argv = put_strings(&mut mem, 0x10_0000, &[b"sh", &long, &longest], 8);
        let (a, e) = read_exec_args(&mem, b"/bin/sh", argv, 0, 8, STACK_8M).unwrap();
        assert_eq!(a, vec![b"sh".to_vec(), long, longest]);
        assert_eq!(e, Vec::<Vec<u8>>::new());
        // One byte more, or 129 KiB, is E2BIG.
        for n in [MAX_ARG_STRLEN as usize, 129 * 1024] {
            let mut mem = arg_mem();
            let argv = put_strings(&mut mem, 0x10_0000, &[b"sh", &vec![b'c'; n]], 8);
            let r = read_exec_args(&mem, b"/bin/sh", argv, 0, 8, STACK_8M);
            assert_eq!(r, Err(Errno::E2BIG), "{n} bytes");
            // The same in the environment.
            let r = read_exec_args(&mem, b"/bin/sh", 0, argv, 8, STACK_8M);
            assert_eq!(r, Err(Errno::E2BIG), "{n} bytes in envp");
        }
    }

    #[test]
    fn exec_strings_keep_their_bytes() {
        let mut mem = arg_mem();
        let raw: &[u8] = b"caf\xe9 \xff\xfe\x80";
        let argv = put_strings(&mut mem, 0x10_0000, &[b"prog", raw], 8);
        let envp = put_strings(&mut mem, 0x20_0000, &[b"X=\xc3\x28"], 8);
        let (a, e) = read_exec_args(&mem, b"prog", argv, envp, 8, STACK_8M).unwrap();
        assert_eq!(a, vec![b"prog".to_vec(), raw.to_vec()]);
        assert_eq!(e, vec![b"X=\xc3\x28".to_vec()]);
        // A 32-bit caller's arrays hold 4-byte pointers.
        let argv = put_strings(&mut mem, 0x30_0000, &[b"a", b"b\xff"], 4);
        let (a, _) = read_exec_args(&mem, b"a", argv, 0, 4, STACK_8M).unwrap();
        assert_eq!(a, vec![b"a".to_vec(), b"b\xff".to_vec()]);
    }

    #[test]
    fn exec_unreadable_pointers_are_efault() {
        let mut mem = arg_mem();
        // A string pointer into unmapped memory.
        let argv = 0x10_0000;
        mem.write_u64(argv, 0x7000_0000).unwrap();
        mem.write_u64(argv + 8, 0).unwrap();
        let r = read_exec_args(&mem, b"p", argv, 0, 8, STACK_8M);
        assert_eq!(r, Err(Errno::EFAULT));
        let r = read_exec_args(&mem, b"p", 0, argv, 8, STACK_8M);
        assert_eq!(r, Err(Errno::EFAULT));
        // The array itself unmapped.
        let r = read_exec_args(&mem, b"p", 0x7000_0000, 0, 8, STACK_8M);
        assert_eq!(r, Err(Errno::EFAULT));
        // An array running off the end of the mapping without its NULL.
        mem.write_u64(ARG_MEM_END - 8, 0x10_1000).unwrap();
        let r = read_exec_args(&mem, b"p", ARG_MEM_END - 8, 0, 8, STACK_8M);
        assert_eq!(r, Err(Errno::EFAULT));
        // A string whose NUL is the mapping's last byte is whole; one that
        // runs off the end without one is EFAULT.
        let s = ARG_MEM_END - 5000;
        mem.write(s, &[b'z'; 4999]).unwrap();
        mem.write(ARG_MEM_END - 1, &[0]).unwrap();
        mem.write_u64(argv, s).unwrap();
        let (a, _) = read_exec_args(&mem, b"p", argv, 0, 8, STACK_8M).unwrap();
        assert_eq!(a, vec![vec![b'z'; 4999]]);
        mem.write(ARG_MEM_END - 1, b"z").unwrap();
        let r = read_exec_args(&mem, b"p", argv, 0, 8, STACK_8M);
        assert_eq!(r, Err(Errno::EFAULT));
    }

    #[test]
    fn exec_args_are_bounded_by_total_size_not_count() {
        let mut mem = arg_mem();
        // Far more than 4096 strings is fine while they fit.
        let many: Vec<Vec<u8>> = (0..10_000).map(|i| format!("{i}").into_bytes()).collect();
        let refs: Vec<&[u8]> = many.iter().map(Vec::as_slice).collect();
        let argv = put_strings(&mut mem, 0x10_0000, &refs, 8);
        let (a, _) = read_exec_args(&mem, b"p", argv, 0, 8, STACK_8M).unwrap();
        assert_eq!(a, many);
        // 20 strings of 120 KiB are 2.4 MiB: past ARG_MAX's 2 MiB (8 MiB / 4)...
        let mut mem = arg_mem();
        let big = vec![b'x'; 120 * 1024];
        let argv = put_strings(&mut mem, 0x10_0000, &[big.as_slice(); 20], 8);
        let r = read_exec_args(&mem, b"p", argv, 0, 8, STACK_8M);
        assert_eq!(r, Err(Errno::E2BIG));
        // ...but within a 16 MiB stack's 4 MiB.
        let (a, _) = read_exec_args(&mem, b"p", argv, 0, 8, 2 * STACK_8M).unwrap();
        assert_eq!(a.len(), 20);
        // The limit is at most 3/4 of 8 MiB, and at least 32 pages.
        assert_eq!(exec_arg_limit(u64::MAX), 6 * 1024 * 1024);
        assert_eq!(exec_arg_limit(4096), 32 * PAGE_SIZE);
        // An empty argv gets an empty argv[0], as on Linux.
        let (a, _) = read_exec_args(&mem, b"p", 0, 0, 8, STACK_8M).unwrap();
        assert_eq!(a, vec![Vec::<u8>::new()]);
    }

    /// `""` is `ENOENT` for every path-taking call (#35), checked before the
    /// call looks at anything else, unless `AT_EMPTY_PATH` makes it the
    /// descriptor (or the cwd); `utimensat`'s NULL path is still `futimens`.
    #[test]
    fn an_empty_path_names_nothing() {
        const AT_EMPTY_PATH: u64 = 0x1000;
        const AT_EACCESS: u64 = 0x200;
        const O_CREAT_WRONLY: u64 = 0o101;
        const NO_ID: u64 = 0xffff_ffff;
        let (k, mut mem, mut v, mut cx) = setup();
        let enoent = -i64::from(Errno::ENOENT.0);
        let (empty, f, g, name, buf) = (0x1_0000, 0x1_0010, 0x1_0020, 0x1_0030, 0x1_1000);
        mem.write_init(empty, b"\0").unwrap();
        mem.write_init(f, b"/f\0").unwrap();
        mem.write_init(g, b"/g\0").unwrap();
        mem.write_init(name, b"user.x\0").unwrap();
        let mut sys = |mem: &mut GuestMemory, s, a| call(&k, &mut cx, mem, &mut v, s, a);
        let fd = sys(
            &mut mem,
            Sysno::Openat,
            [AT_CWD, f, O_CREAT_WRONLY, 0o755, 0, 0],
        );
        assert!(fd >= 3, "{fd}");
        let fd = fd as u64;
        // A 32-bit `int` dirfd, as `syscall(2)` passes AT_FDCWD.
        let cwd32 = AT_CWD & 0xffff_ffff;
        for (s, a) in [
            (Sysno::Open, [empty, 0, 0, 0, 0, 0]),
            (Sysno::Openat, [AT_CWD, empty, 0, 0, 0, 0]),
            (Sysno::Openat, [fd, empty, O_CREAT_WRONLY, 0o644, 0, 0]),
            (Sysno::Creat, [empty, 0o644, 0, 0, 0, 0]),
            (Sysno::Access, [empty, 1, 0, 0, 0, 0]),
            (Sysno::Faccessat, [AT_CWD, empty, 1, 0, 0, 0]),
            (Sysno::Faccessat2, [cwd32, empty, 1, AT_EACCESS, 0, 0]),
            (Sysno::Stat, [empty, buf, 0, 0, 0, 0]),
            (Sysno::Newfstatat, [AT_CWD, empty, buf, 0, 0, 0]),
            (Sysno::Statx, [AT_CWD, empty, 0, 0x7ff, buf, 0]),
            (Sysno::Statfs, [empty, buf, 0, 0, 0, 0]),
            (Sysno::Readlink, [empty, buf, 64, 0, 0, 0]),
            (Sysno::Readlinkat, [AT_CWD, empty, buf, 64, 0, 0]),
            (Sysno::Readlinkat, [fd, empty, buf, 64, 0, 0]),
            (Sysno::Chdir, [empty, 0, 0, 0, 0, 0]),
            (Sysno::Mkdirat, [AT_CWD, empty, 0o755, 0, 0, 0]),
            (Sysno::Mknodat, [AT_CWD, empty, 0o10644, 0, 0, 0]),
            (Sysno::Unlinkat, [AT_CWD, empty, 0, 0, 0, 0]),
            (Sysno::Rmdir, [empty, 0, 0, 0, 0, 0]),
            (Sysno::Renameat2, [AT_CWD, empty, AT_CWD, g, 0, 0]),
            (Sysno::Renameat2, [AT_CWD, f, AT_CWD, empty, 0, 0]),
            (Sysno::Linkat, [AT_CWD, empty, AT_CWD, g, 0, 0]),
            (Sysno::Linkat, [AT_CWD, f, AT_CWD, empty, AT_EMPTY_PATH, 0]),
            (Sysno::Symlinkat, [empty, AT_CWD, g, 0, 0, 0]),
            (Sysno::Symlinkat, [f, AT_CWD, empty, 0, 0, 0]),
            (Sysno::Fchmodat, [AT_CWD, empty, 0o644, 0, 0, 0]),
            (Sysno::Fchmodat2, [AT_CWD, empty, 0o644, 0, 0, 0]),
            (Sysno::Fchownat, [AT_CWD, empty, NO_ID, NO_ID, 0, 0]),
            (Sysno::Utimensat, [AT_CWD, empty, 0, 0, 0, 0]),
            (Sysno::Truncate, [empty, 0, 0, 0, 0, 0]),
            (Sysno::Getxattr, [empty, name, buf, 64, 0, 0]),
            (Sysno::Execve, [empty, 0, 0, 0, 0, 0]),
            (Sysno::Execveat, [fd, empty, 0, 0, 0, 0]),
        ] {
            assert_eq!(sys(&mut mem, s, a), enoent, "{s:?} {a:x?}");
        }
        // Nothing was made, moved or removed.
        let st = |mem: &mut GuestMemory,
                  sys: &mut dyn FnMut(&mut GuestMemory, Sysno, [u64; 6]) -> i64,
                  p| { sys(mem, Sysno::Newfstatat, [AT_CWD, p, buf, 0, 0, 0]) };
        assert_eq!(st(&mut mem, &mut sys, f), 0);
        assert_eq!(st(&mut mem, &mut sys, g), enoent);
        // With AT_EMPTY_PATH: the descriptor, or the cwd for AT_FDCWD.
        for (s, a) in [
            (Sysno::Newfstatat, [fd, empty, buf, AT_EMPTY_PATH, 0, 0]),
            (Sysno::Newfstatat, [cwd32, empty, buf, AT_EMPTY_PATH, 0, 0]),
            (Sysno::Statx, [fd, empty, AT_EMPTY_PATH, 0x7ff, buf, 0]),
            (Sysno::Faccessat2, [fd, empty, 1, AT_EMPTY_PATH, 0, 0]),
            (Sysno::Faccessat2, [cwd32, empty, 0, AT_EMPTY_PATH, 0, 0]),
            (Sysno::Fchownat, [fd, empty, NO_ID, NO_ID, AT_EMPTY_PATH, 0]),
            (
                Sysno::Fchownat,
                [AT_CWD, empty, NO_ID, NO_ID, AT_EMPTY_PATH, 0],
            ),
            (Sysno::Fchmodat2, [fd, empty, 0o755, AT_EMPTY_PATH, 0, 0]),
            (Sysno::Utimensat, [fd, empty, 0, AT_EMPTY_PATH, 0, 0]),
            (Sysno::Utimensat, [fd, 0, 0, 0, 0, 0]),
        ] {
            assert_eq!(sys(&mut mem, s, a), 0, "{s:?} {a:x?}");
        }
        // A closed descriptor is EBADF, as is any for readlinkat("").
        let ebadf = -i64::from(Errno::EBADF.0);
        let r = sys(
            &mut mem,
            Sysno::Faccessat2,
            [99, empty, 0, AT_EMPTY_PATH, 0, 0],
        );
        assert_eq!(r, ebadf);
        assert_eq!(
            sys(&mut mem, Sysno::Readlinkat, [99, empty, buf, 64, 0, 0]),
            ebadf
        );
        // A NULL path is EFAULT where it isn't the descriptor.
        let efault = -i64::from(Errno::EFAULT.0);
        assert_eq!(
            sys(&mut mem, Sysno::Openat, [AT_CWD, 0, 0, 0, 0, 0]),
            efault
        );
    }

    /// A `#!` script run from a directory descriptor gets `/dev/fd/N/name`
    /// (#36), which isn't there once a close-on-exec `N` closes: Linux
    /// refuses to run the script then (`BINPRM_FLAGS_PATH_INACCESSIBLE`).
    #[test]
    fn a_script_by_a_close_on_exec_descriptor_is_enoent() {
        const O_CREAT_WRONLY: u64 = 0o101;
        const F_SETFD: u64 = 2;
        let (k, mut mem, mut v, mut cx) = setup();
        let (d, s, script, interp, rel, junk) =
            (0x1_0000, 0x1_0010, 0x1_0020, 0x1_0030, 0x1_0040, 0x1_0100);
        mem.write_init(d, b"/d\0").unwrap();
        mem.write_init(s, b"#!/interp\n").unwrap();
        mem.write_init(script, b"/d/s\0").unwrap();
        mem.write_init(interp, b"/interp\0").unwrap();
        mem.write_init(rel, b"s\0").unwrap();
        mem.write_init(junk, b"not a program").unwrap();
        let mut sys = |mem: &mut GuestMemory, s, a| call(&k, &mut cx, mem, &mut v, s, a);
        assert_eq!(
            sys(&mut mem, Sysno::Mkdirat, [AT_CWD, d, 0o755, 0, 0, 0]),
            0
        );
        for (path, text, len) in [(script, s, 10), (interp, junk, 13)] {
            let fd = sys(
                &mut mem,
                Sysno::Openat,
                [AT_CWD, path, O_CREAT_WRONLY, 0o755, 0, 0],
            );
            assert!(fd >= 3, "{fd}");
            assert_eq!(
                sys(&mut mem, Sysno::Write, [fd as u64, text, len, 0, 0, 0]),
                len as i64
            );
            assert_eq!(sys(&mut mem, Sysno::Close, [fd as u64, 0, 0, 0, 0, 0]), 0);
        }
        let dfd = sys(&mut mem, Sysno::Openat, [AT_CWD, d, 0, 0, 0, 0]);
        assert!(dfd >= 3, "{dfd}");
        let dfd = dfd as u64;
        // The script runs its interpreter, which is no program.
        let enoexec = -i64::from(Errno::ENOEXEC.0);
        assert_eq!(
            sys(&mut mem, Sysno::Execve, [script, 0, 0, 0, 0, 0]),
            enoexec
        );
        assert_eq!(
            sys(&mut mem, Sysno::Execveat, [dfd, rel, 0, 0, 0, 0]),
            enoexec
        );
        // From a close-on-exec descriptor it can't: its path would be gone.
        assert_eq!(sys(&mut mem, Sysno::Fcntl, [dfd, F_SETFD, 1, 0, 0, 0]), 0);
        let enoent = -i64::from(Errno::ENOENT.0);
        assert_eq!(
            sys(&mut mem, Sysno::Execveat, [dfd, rel, 0, 0, 0, 0]),
            enoent
        );
        // An absolute path doesn't go through the descriptor.
        assert_eq!(
            sys(&mut mem, Sysno::Execveat, [dfd, script, 0, 0, 0, 0]),
            enoexec
        );
    }
}
