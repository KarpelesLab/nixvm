//! The Darwin personality's system calls (see `docs/darwin.md`).
//!
//! A Darwin task ([`ProcInfo::darwin`](super::ProcInfo)) enters the kernel
//! like any other — the backend reports an `svc` — and [`Kernel::darwin_enter`]
//! reads the call Darwin's way (`x16`, `x0`–`x7`) and decides what it is:
//!
//! - a call with a Linux equivalent becomes that call (its number for the
//!   VM's architecture, its arguments translated: flags, `AT_FDCWD`, signal
//!   numbers, a scratch buffer where the layouts differ), which then runs
//!   the ordinary way — the embedder's policy, the handler, blocking and
//!   restarting all as for a Linux task;
//! - a Darwin-only call (a Mach trap, `sysctl`, the platform calls) is
//!   answered here;
//! - anything else fails with `ENOSYS` (`KERN_FAILURE` for a trap), is
//!   counted in the unsupported-call summary, and is logged under
//!   `NIXVM_DARWIN_TRACE`.
//!
//! [`Kernel::darwin_leave`] then puts the result where Darwin expects it:
//! `x0` (and `x1`) with `PSTATE.C` clear, or the Darwin error number with
//! `C` set; a Mach trap's `kern_return_t` in `x0`. Results whose layout
//! differs (a `stat`, directory entries, a pipe's two descriptors) are
//! converted on the way.

mod attrlist;
pub(super) mod bootstrap;
mod bsd;
mod dns;
mod exception;
mod exec;
mod files;
mod flock;
mod host;
mod ipc;
mod kinfo;
mod kqueue;
mod ledger;
mod mach;
mod mig;
mod msg;
mod netif;
mod notify;
mod policy;
mod process;
mod procinfo;
mod procs;
mod psynch;
mod region;
mod remap;
mod select;
mod setattr;
mod signal;
mod signal_x86;
mod sockaddr;
mod socket;
mod sockopt;
mod statfs;
mod sysctl;
mod task;
mod termios;
mod thread;
mod thread_state;
mod ttyname;
mod vmregion;
mod wait;
mod workloop;
mod workq;
mod x86;
mod xattr;

pub(super) use region::SharedRegion;
pub(super) use signal::SigFacts;
pub(super) use sysctl::Versions;

use std::collections::HashMap;
use std::sync::OnceLock;

use super::{Kernel, ServiceCtx};
use crate::abi::Arch;
use crate::abi::arch::{self, Sysno};
use crate::darwin::abi;
use crate::vcpu::{GuestMemory, Vcpu};

/// A Darwin thread's own kernel state (one per thread: `ProcInfo` is a
/// thread's), and its task's port name space, shared by the task's threads.
#[derive(Clone, Debug)]
pub(super) struct Task {
    /// A per-thread scratch area in the task's memory, where a call whose
    /// Darwin and Linux layouts differ has the Linux handler write (0 until
    /// first needed).
    scratch: u64,
    /// The task's port names ([`ipc`]).
    space: std::sync::Arc<std::sync::Mutex<ipc::Space>>,
    /// The task's port and this thread's (kernel objects).
    kport: std::sync::Arc<ipc::Port>,
    thread_kport: std::sync::Arc<ipc::Port>,
    /// This thread's thread port name (`thread_self_trap`).
    thread_port: u32,
    /// Its special reply port, once asked for.
    special_reply: u32,
    /// What the task's threads share beyond the port names.
    state: std::sync::Arc<std::sync::Mutex<ProcState>>,
    /// A workqueue thread's own (`None` for any other thread).
    wq: Option<workq::WqThread>,
    /// When the wait the thread is in times out (`kevent`'s timeout, from
    /// its first run).
    wait_until: Option<u128>,
    /// The workloop sync knote (workloop, ident) the thread waits on.
    wl_wait: Option<(u64, u64)>,
    /// The condition wait the thread is in (`psynch_cvwait`: the variable
    /// and the thread's place), from the call's first run to its return.
    cv_wait: Option<(u64, u32)>,
    /// The value this thread's `sigreturn` tokens are made with (0 until
    /// the first signal).
    sig_token: u64,
    /// A `posix_spawn` child's work before its exec (`None` once done, and
    /// in any other task).
    spawn: Option<Box<process::SpawnPlan>>,
    /// A `posix_spawn` caller waiting for its child to exec.
    spawning: Option<process::Spawning>,
    /// What other processes' `EVFILT_PROC` knotes watch of this one (the
    /// process's, kept across exec).
    watch: std::sync::Arc<ProcWatch>,
    /// How many times each (Darwin) signal was sent to the process, for
    /// `EVFILT_SIGNAL`.
    sigs: std::sync::Arc<SigCounts>,
    /// Its special and registered ports (the process's, kept across exec).
    ports: std::sync::Arc<std::sync::Mutex<TaskPorts>>,
    /// The process's workqueue bell (its [`ProcState`]'s, here where the
    /// kernel can ring it with only its process table locked).
    bell: std::sync::Arc<workq::Bell>,
    /// How many times the thread was suspended and not resumed
    /// (`thread_suspend`), and its task (`task_suspend`: the process's):
    /// above zero, the schedulers pass it over ([`Task::held`]).
    suspend: std::sync::Arc<std::sync::atomic::AtomicU32>,
    hold: std::sync::Arc<std::sync::atomic::AtomicU32>,
    /// `thread_abort` reached it waiting in a call: the call returns
    /// interrupted when it is made again.
    aborted: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// The fault it last took (its exception state).
    fault: thread_state::Fault,
    /// Its name space was told what its ports are charged to
    /// ([`ipc::Space::set_quota`]).
    charged: bool,
    /// It waits in `mach_msg` to send (for room in a queue), not to
    /// receive: what an interruption of the call is told as.
    sending: bool,
    /// The thread was put in the background (`setpriority` with
    /// `PRIO_DARWIN_THREAD`): told back, nothing more.
    background: bool,
    /// The exception handlers of the thread and of its task (the
    /// process's: a forked child has copies, a new program keeps them),
    /// and the thread's wait for a handler it was told to
    /// ([`exception`]).
    exc_thread: std::sync::Arc<std::sync::Mutex<exception::Ports>>,
    exc_proc: std::sync::Arc<std::sync::Mutex<exception::Ports>>,
    exc: std::sync::Arc<exception::Wait>,
    /// Where the process's dynamic linker said its `dyld_all_image_infos`
    /// is, and how large (`proc_info`'s `SET_DYLD_IMAGES`): 0 until it
    /// does. A new program starts over; a forked child has its parent's.
    dyld: std::sync::Arc<[std::sync::atomic::AtomicU64; 2]>,
    /// When the process started (it was forked, or is the VM's first), on
    /// the VM's clock: a new program in it doesn't change that.
    born: std::time::Duration,
}

/// The send rights the kernel keeps for a task: its special ports
/// (`task_set_special_port`: the bootstrap port and the others a program
/// may set) and its registered ports (`mach_ports_register`). A forked
/// child gets copies, and they stay across exec, as XNU's `ipc_task_init`
/// inherits them — how a parent hands a child its first port.
#[derive(Debug, Default)]
pub(super) struct TaskPorts {
    /// By `TASK_*_PORT` number; the bootstrap port (4) is the VM's until a
    /// task sets one.
    special: HashMap<u32, ipc::Right>,
    /// `TASK_PORT_REGISTER_MAX` of them.
    registered: [Option<ipc::Right>; 3],
}

impl TaskPorts {
    /// A forked child's: copies of each.
    fn inherited(&self) -> Self {
        Self {
            special: self
                .special
                .iter()
                .map(|(&w, r)| (w, r.copy_send()))
                .collect(),
            registered: std::array::from_fn(|i| {
                self.registered[i].as_ref().map(ipc::Right::copy_send)
            }),
        }
    }
}

/// A process as `EVFILT_PROC` sees it: how many times it forked and
/// exec'd, its wait status once it has ended, and the kqueues watching.
#[derive(Debug, Default)]
pub(super) struct ProcWatch {
    exit: std::sync::Mutex<Option<u32>>,
    forks: std::sync::atomic::AtomicU32,
    execs: std::sync::atomic::AtomicU32,
    watchers: notify::Watchers,
}

impl ProcWatch {
    /// Its (Linux) wait status, if it has ended.
    pub(super) fn exited(&self) -> Option<u32> {
        *self.exit.lock().unwrap()
    }

    /// How many times it forked, and exec'd.
    pub(super) fn counts(&self) -> (u32, u32) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.forks.load(Relaxed), self.execs.load(Relaxed))
    }

    /// It forked (`fork` from a Darwin program), or exec'd.
    pub(super) fn note(&self, exec: bool) {
        let c = if exec { &self.execs } else { &self.forks };
        c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.watchers.wake_later();
    }
}

/// Signals sent to a process, counted by Darwin number (`EVFILT_SIGNAL`
/// counts them whether caught, ignored or blocked), and the kqueues
/// watching.
#[derive(Debug, Default)]
pub(super) struct SigCounts {
    counts: [std::sync::atomic::AtomicU32; 32],
    watchers: notify::Watchers,
}

impl SigCounts {
    /// How many times Darwin signal `sig` was sent.
    pub(super) fn get(&self, sig: u64) -> u32 {
        self.counts
            .get(sig as usize)
            .map_or(0, |c| c.load(std::sync::atomic::Ordering::Relaxed))
    }
}

impl Task {
    /// How many suspensions hold the thread: its own and its task's.
    pub(in crate::kernel) fn suspend_count(&self) -> u32 {
        use std::sync::atomic::Ordering::Relaxed;
        self.suspend
            .load(Relaxed)
            .saturating_add(self.hold.load(Relaxed))
    }

    /// Whether the thread (`info` is its) is suspended, or waits for the
    /// handler of its exception: not to be run until resumed, or answered
    /// — or, waiting for a handler, until a signal comes that is to kill
    /// its process ([`exception::kills`]).
    pub(in crate::kernel) fn held(&self, info: &super::ProcInfo) -> bool {
        self.suspend_count() > 0 || (self.exc.waiting() && exception::kills(info).is_none())
    }

    /// Where the dynamic linker said its `dyld_all_image_infos` is, and its
    /// size, if it said.
    fn dyld_info(&self) -> Option<(u64, u64)> {
        use std::sync::atomic::Ordering::Relaxed;
        let at = self.dyld[0].load(Relaxed);
        (at != 0).then(|| (at, self.dyld[1].load(Relaxed)))
    }

    /// A new thread's own: nothing holds it, it has taken no fault, and
    /// it has no exception handlers but its task's.
    fn fresh_thread(&mut self) {
        self.suspend = std::sync::Arc::default();
        self.aborted = std::sync::Arc::default();
        self.fault = thread_state::Fault::default();
        self.exc_thread = std::sync::Arc::default();
        self.exc = std::sync::Arc::default();
        self.sending = false;
        self.background = false;
        self.cv_wait = None;
    }

    /// (Linux) signal `sig` was sent to this thread's process.
    pub(in crate::kernel) fn count_signal(&self, sig: u64) {
        let d = abi::signal_from_linux(sig) as usize;
        if let Some(c) = self.sigs.counts.get(d) {
            c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.sigs.watchers.wake_later();
        }
    }

    /// A thread port may have been sent to another task.
    pub(in crate::kernel) fn thread_exited(&self) {
        self.thread_kport.destroy_receive();
    }

    /// The process ended, with (Linux) wait status `status`: its watchers
    /// see it, and every right it held goes (its ports die, its send rights
    /// are released, the notifications asked for go). `sh` is held.
    pub(in crate::kernel) fn process_exited(&self, sh: &mut super::Shared, status: u32) {
        *self.watch.exit.lock().unwrap() = Some(status);
        self.watch.watchers.wake_later();
        self.release_rights();
        Kernel::darwin_flush_wakes_locked(sh);
    }

    /// Release the rights the task holds: its name space's, its special
    /// and registered ports.
    fn release_rights(&self) {
        let ports = std::mem::take(&mut *self.ports.lock().unwrap());
        drop(ports);
        self.kport.destroy_receive();
        self.space.lock().unwrap().destroy();
    }
}

/// A Darwin process's state its threads share.
#[derive(Debug, Default)]
pub(super) struct ProcState {
    /// The process's nice value was set to Darwin's last, 20, which runs
    /// as the kernel's last (19) and is told as 20 while it is that.
    nice_20: bool,
    /// The process was put in the background (`setpriority` with
    /// `PRIO_DARWIN_PROCESS`): told back, nothing more.
    background: bool,
    /// What libpthread registered.
    pthread: Option<thread::Pthread>,
    /// The workqueue (libdispatch's thread pool).
    workq: workq::Workq,
    /// What is kept of the mutexes, condition variables and read/write
    /// locks in the process's own memory (`psynch`).
    psynch: psynch::Queues,
    /// kqueues, by descriptor.
    kqs: std::collections::HashMap<i32, kqueue::Kq>,
    /// The workqueue kqueue (libdispatch's).
    wkq: kqueue::Kq,
    /// Workloops (`kevent_id`), by id.
    wls: std::collections::HashMap<u64, workloop::Workloop>,
    /// What the knotes of all of them hold of the VM's memory limit
    /// ([`kqueue::Budget`]).
    knote_charge: ipc::Charge,
    /// Whether `sigreturn` checks its token.
    sigreturn: signal::Validation,
    /// The memory it shares with another mapping (`mach_vm_remap`) that a
    /// child it forks gets a copy of.
    copied: remap::CopiedSet,
}

impl Task {
    /// The state of a task starting a Darwin program as process `pid`,
    /// thread `tid`.
    pub(super) fn new(pid: i32, tid: i32) -> Self {
        let kport = ipc::Port::new(Some(ipc::Kobj::Task(pid)));
        let thread_kport = ipc::Port::new(Some(ipc::Kobj::Thread(tid)));
        let state = ProcState::default();
        Self {
            scratch: 0,
            space: std::sync::Arc::new(std::sync::Mutex::new(ipc::Space::new(
                &kport,
                &thread_kport,
            ))),
            kport,
            thread_kport,
            thread_port: crate::darwin::load::THREAD_SELF_NAME,
            special_reply: 0,
            bell: std::sync::Arc::clone(&state.workq.bell),
            suspend: std::sync::Arc::default(),
            hold: std::sync::Arc::default(),
            aborted: std::sync::Arc::default(),
            fault: thread_state::Fault::default(),
            charged: false,
            sending: false,
            background: false,
            exc_thread: std::sync::Arc::default(),
            exc_proc: std::sync::Arc::default(),
            exc: std::sync::Arc::default(),
            dyld: std::sync::Arc::default(),
            born: crate::clock::now_monotonic(),
            state: std::sync::Arc::new(std::sync::Mutex::new(state)),
            wq: None,
            wait_until: None,
            wl_wait: None,
            cv_wait: None,
            sig_token: 0,
            spawn: None,
            spawning: None,
            watch: std::sync::Arc::default(),
            sigs: std::sync::Arc::default(),
            ports: std::sync::Arc::default(),
        }
    }
}

/// How big a thread's scratch area is: a page of small structures, then a
/// buffer for directory entries and the like.
const SCRATCH_LEN: u64 = 0x1_0000;
/// Where the large buffer starts in it.
const SCRATCH_BIG: u64 = 0x1000;

/// What happens to a call's result on its way back to the task.
#[derive(Debug, Clone, Copy)]
pub(super) enum Post {
    /// A BSD call: the value in `x0` (`x1` = 0), or the error and `C`.
    Bsd,
    /// A BSD call whose success always reads 0 (the Linux call returned a
    /// count Darwin doesn't).
    Zero,
    /// A BSD call whose value is what it is, below zero too
    /// (`getpriority`'s).
    Signed,
    /// A BSD call returning a process ID: Darwin's ([`abi::pid_from_linux`]).
    Pid,
    /// `getppid`: as [`Post::Pid`], and 0 (no parent here) is launchd, 1.
    Ppid,
    /// A Mach trap: a `kern_return_t` in `x0`. A Linux error is
    /// `KERN_FAILURE` (`KERN_ABORTED` for an interruption).
    Mach,
    /// The value as it is in `x0`, nothing else touched (a fast trap, a
    /// platform call).
    Raw,
    /// A `stat` written to `scratch` in Linux's layout, for `user`; `target`
    /// is what was described (`dirfd`, the path or 0 for the descriptor
    /// itself, Linux's `AT_*` flags), to add what that layout lacks.
    Stat {
        user: u64,
        scratch: u64,
        target: (u64, u64, u64),
    },
    /// `getdirentries64`: Linux `dirent64`s at `scratch` for `user`'s
    /// `size` bytes, `fd` positioned at `start` before the call, and the
    /// position stored at `basep`.
    Dirents {
        fd: u64,
        user: u64,
        size: u64,
        scratch: u64,
        basep: u64,
        start: u64,
    },
    /// `pipe`: two `int`s at `scratch`, returned in `x0` and `x1`.
    Pipe { scratch: u64 },
    /// `fcntl(F_GETFL)`: Linux status flags to Darwin's.
    OpenFlags,
    /// `fcntl(F_GETPATH)`: a `readlink` of `/proc/self/fd/N` into `user`
    /// (`MAXPATHLEN` bytes), NUL-terminated.
    GetPath { user: u64 },
    /// A file call's own conversion ([`files::After`]).
    After(files::After),
    /// A socket call's own conversion ([`socket::After`]).
    Sock(socket::After),
    /// `sigprocmask`: the old Linux mask at `scratch`, a Darwin `sigset_t`
    /// for `user` (0: none wanted).
    SigMask { user: u64, scratch: u64 },
    /// `sigaction`: the old Linux `k_sigaction` at `scratch`, a Darwin
    /// `struct sigaction` for `user` (0: none wanted).
    SigAction { user: u64, scratch: u64 },
    /// `getrlimit`: Linux's infinity (`~0`) is Darwin's `RLIM_INFINITY`
    /// (`i64::MAX`), in the `struct rlimit` at `user`.
    Rlimit { user: u64 },
    /// `wait4`: the status at `user` carries a Linux signal number.
    Wait { user: u64 },
    /// `waitid`: a Linux `siginfo` at `scratch`, Darwin's for `user`.
    Waitid { user: u64, scratch: u64 },
    /// `sigwait`: the (Linux) signal taken, Darwin's at `user`; 0 returned.
    SigWait { user: u64 },
    /// `setitimer`/`getitimer`: a Linux `itimerval` at `scratch`, Darwin's
    /// for `user` (0: none wanted).
    Itimer { user: u64, scratch: u64 },
    /// `__semwait_signal` as a sleep: done sleeping is `ETIMEDOUT`.
    SemwaitSignal,
    /// A `posix_spawn` child's exec: failing, it tells its parent and ends.
    SpawnExec,
    /// `ulock_wait` on the word at `addr` (`private`: not shared between
    /// processes): a value that changed before the wait is no error; it
    /// returns how many other threads still wait there (`os_unfair_lock`
    /// keeps its waiters bit by it); `no_errno` (`ULF_NO_ERRNO`) returns an
    /// error as `-errno`.
    UlockWait {
        addr: u64,
        private: bool,
        no_errno: bool,
    },
    /// `ulock_wake`: no one woken is `ENOENT` (`-ENOENT` with `no_errno`).
    UlockWake { no_errno: bool },
    /// `gettimeofday`'s third argument: `mach_absolute_time` at `user`.
    TimeOfDay { user: u64 },
    /// `mach_vm_allocate`/`mach_vm_map` done here: the address to store
    /// at `user` on success.
    VmAddress { user: u64 },
    /// The thread was sent somewhere else (a workqueue thread's next
    /// upcall): its registers are as they were set, nothing to write.
    Redirect,
}

/// What [`Kernel::darwin_enter`] made of a call.
#[derive(Debug, Clone)]
pub(super) struct Call {
    /// The Linux call to run: its number (for the VM's architecture) and
    /// arguments.
    pub(super) linux: Option<(u64, [u64; 6])>,
    /// Or its result, already decided (a Linux-style value: `-errno` for an
    /// error).
    pub(super) done: Option<i64>,
    /// What to do with the result.
    pub(super) post: Post,
    /// `x16`, as the task gave it (an x86-64 task's call, numbered the same
    /// way: [`Kernel::darwin_enter_x86`]).
    nr: u64,
    /// The arguments, `x0`–`x7`.
    args: [u64; 8],
}

impl Call {
    fn linux(sys: Sysno, args: [u64; 6], post: Post) -> Self {
        Self {
            linux: Some((linux_nr(sys), args)),
            done: None,
            post,
            nr: 0,
            args: [0; 8],
        }
    }

    fn done(ret: i64, post: Post) -> Self {
        Self {
            linux: None,
            done: Some(ret),
            post,
            nr: 0,
            args: [0; 8],
        }
    }

    /// A BSD error (a Linux errno, as handlers return them).
    fn fail(e: crate::abi::errno::Errno) -> Self {
        Self::done(-i64::from(e.0), Post::Bsd)
    }
}

thread_local! {
    /// The architecture of the VM whose Darwin call this thread is
    /// servicing ([`Kernel::darwin_enter`] and the other ways in set it).
    static GUEST: std::cell::Cell<Arch> = const { std::cell::Cell::new(Arch::Aarch64) };
}

/// The Linux syscall number of `sys` on the VM's architecture (the guest's:
/// a Darwin arm64 task runs on an aarch64 VM, an x86-64 one on an x86-64
/// VM), for the call being serviced on this thread.
fn linux_nr(sys: Sysno) -> u64 {
    linux_nr_for(GUEST.get(), sys)
}

/// [`linux_nr`] for `arch`: the reverse of [`arch::decode`], built once.
fn linux_nr_for(arch: Arch, sys: Sysno) -> u64 {
    static TABLES: OnceLock<[HashMap<Sysno, u64>; 2]> = OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        let build = |a: Arch| {
            let mut m = HashMap::new();
            for nr in (0..1024).rev() {
                let s = arch::decode(a, nr);
                if !matches!(s, Sysno::Unknown(_) | Sysno::NiSyscall) {
                    m.insert(s, nr);
                }
            }
            m
        };
        [build(Arch::Aarch64), build(Arch::X86_64)]
    });
    let t = &tables[usize::from(arch == Arch::X86_64)];
    t.get(&sys).copied().unwrap_or(u64::MAX)
}

/// Whether `ret` (a handler's result) is an error.
const fn is_err(ret: i64) -> bool {
    ret < 0 && ret >= -4095
}

/// `PSTATE.C`, in [`Vcpu::rflags`]' `NZCV` word.
const PSTATE_C: u64 = 1 << 29;

impl Kernel {
    /// Read the Darwin call the task is making and decide what it is.
    pub(super) fn darwin_enter(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        GUEST.set(self.arch);
        // The task's first call: its ports are charged to this VM's
        // kernel-memory limit from here on (it has made none yet).
        if let Some(d) = cx.cur.darwin.as_mut().filter(|d| !d.charged) {
            d.space.lock().unwrap().set_quota(&self.memory_quota);
            d.charged = true;
        }
        // Something the process's kqueues watch happened with none of its
        // workqueue threads there to take it (a message from another
        // process, say, while this one slept): this thread, the first of
        // the process back in the kernel, asks for the thread it needs.
        if cx.cur.darwin.as_ref().is_some_and(|d| d.bell.owes()) {
            self.darwin_workq_kick(cx, vcpu, mem);
        }
        // `thread_abort` found it waiting in this call: the call is over,
        // interrupted (a receive says so its own way).
        if cx
            .cur
            .darwin
            .as_ref()
            .is_some_and(|d| d.aborted.swap(false, std::sync::atomic::Ordering::AcqRel))
        {
            Self::darwin_leave_call(&mut cx.cur);
            let sending = cx
                .cur
                .darwin
                .as_mut()
                .is_some_and(|d| std::mem::take(&mut d.sending));
            return match x86::mach_trap(self.arch, vcpu) {
                Some(
                    abi::trap::MACH_MSG | abi::trap::MACH_MSG_OVERWRITE | abi::trap::MACH_MSG2,
                ) if sending => Call::done(msg::mr::SEND_INTERRUPTED as i64, Post::Mach),
                Some(
                    abi::trap::MACH_MSG | abi::trap::MACH_MSG_OVERWRITE | abi::trap::MACH_MSG2,
                ) => Call::done(msg::mr::RCV_INTERRUPTED as i64, Post::Mach),
                Some(_) => Call::done(i64::from(task::KERN_ABORTED), Post::Mach),
                None => Call::fail(crate::abi::errno::Errno::EINTR),
            };
        }
        if self.arch == Arch::X86_64 {
            return self.darwin_enter_x86(cx, vcpu, mem);
        }
        // XNU reads the call as an `int`: `w16`.
        let nr = u64::from(vcpu.reg(16) as u32);
        let args: [u64; 8] = std::array::from_fn(|i| vcpu.reg(i));
        let mut call = if nr == abi::ARM64_PLATFORM_CALL {
            self.darwin_platform(args, vcpu)
        } else if (nr as u32 as i32) < 0 {
            let trap = u64::from((nr as u32 as i32).unsigned_abs());
            self.darwin_trap(cx, trap, args, vcpu, mem)
        } else if nr == abi::sys::SYSCALL {
            // syscall(2): the number in x0, the arguments after it.
            let shifted = std::array::from_fn(|i| if i < 7 { args[i + 1] } else { 0 });
            self.darwin_bsd(cx, u64::from(args[0] as u32), shifted, vcpu, mem)
        } else {
            self.darwin_bsd(cx, nr, args, vcpu, mem)
        };
        call.nr = nr;
        call.args = args;
        call
    }

    /// Put `ret` (the call's result, Linux-style) where the task expects it,
    /// converting what [`Call::post`] says, and step past the `svc` (or
    /// x86-64's `syscall`: `rax`, `rdx` and the carry flag, [`x86`]).
    pub(super) fn darwin_leave(
        &self,
        cx: &mut ServiceCtx,
        call: &Call,
        ret: i64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) {
        GUEST.set(self.arch);
        if matches!(call.post, Post::SpawnExec) && is_err(ret) {
            self.darwin_spawn_failed(cx, ret, vcpu);
            return;
        }
        if matches!(call.post, Post::Redirect) {
            if crate::darwin::trace_enabled() {
                self.darwin_trace(cx, call, ret, vcpu.reg(0), false, mem);
            }
            return;
        }
        let (x0, x1, failed) = self.darwin_result(cx, call, ret, vcpu, mem);
        if crate::darwin::trace_enabled() {
            self.darwin_trace(cx, call, ret, x0, failed, mem);
        }
        vcpu.set_syscall_ret(x0);
        match call.post {
            Post::Mach | Post::Raw | Post::VmAddress { .. } => {}
            _ if self.arch == Arch::X86_64 => x86::bsd_return(vcpu, x1, failed),
            _ => {
                vcpu.set_reg(1, x1);
                let f = vcpu.rflags();
                vcpu.set_rflags(if failed { f | PSTATE_C } else { f & !PSTATE_C });
            }
        }
    }

    /// `(x0, x1, error?)` for a call's result.
    fn darwin_result(
        &self,
        cx: &mut ServiceCtx,
        call: &Call,
        ret: i64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> (u64, u64, bool) {
        let bsd_err = |ret: i64| (abi::errno_from_linux(ret.unsigned_abs()), 0, true);
        match call.post {
            Post::Raw | Post::Signed => (ret as u64, 0, false),
            Post::Mach => {
                if is_err(ret) {
                    let k = if ret == -4 { 14 } else { abi::kern::FAILURE }; // KERN_ABORTED
                    (k, 0, false)
                } else {
                    (ret as u64, 0, false)
                }
            }
            Post::VmAddress { user } => {
                if is_err(ret) {
                    (abi::kern::NO_SPACE, 0, false)
                } else if mem.write_u64(user, ret as u64).is_err() {
                    (abi::kern::INVALID_ADDRESS, 0, false)
                } else {
                    (abi::kern::SUCCESS, 0, false)
                }
            }
            // The value had already changed: not an error to Darwin.
            Post::UlockWait { .. } if ret == -11 => (0, 0, false),
            Post::UlockWait { no_errno: true, .. } | Post::UlockWake { no_errno: true }
                if is_err(ret) =>
            {
                let e = abi::errno_from_linux(ret.unsigned_abs());
                ((e as i64).wrapping_neg() as u64, 0, false)
            }
            // A socket call's EOPNOTSUPP: Darwin's own number (`socket`).
            Post::Sock(_) if ret == -95 => (102, 0, true),
            _ if is_err(ret) => bsd_err(ret),
            Post::UlockWait { addr, private, .. } => {
                // The other threads parked on the word, as XNU's count.
                let key = if private {
                    crate::kernel::futex::FutexKey::Private(cx.cur.mm, addr)
                } else {
                    Self::futex_key(cx, mem, addr, false)
                };
                (self.darwin_waiters(key) as u64, 0, false)
            }
            Post::Bsd => (ret as u64, 0, false),
            Post::Pid => (abi::pid_from_linux(ret) as u64, 0, false),
            Post::Ppid => (abi::pid_from_linux(ret).max(1) as u64, 0, false),
            Post::UlockWake { no_errno: true } if ret == 0 => {
                ((abi::errno::ENOENT as i64).wrapping_neg() as u64, 0, false)
            }
            Post::UlockWake { .. } if ret == 0 => (abi::errno::ENOENT, 0, true),
            Post::Zero | Post::UlockWake { .. } => (0, 0, false),
            // A sleep that ran its course.
            Post::SemwaitSignal => (abi::errno::ETIMEDOUT, 0, true),
            _ => self.darwin_convert(cx, call.post, ret, vcpu, mem),
        }
    }

    /// The conversions a successful call's result needs.
    fn darwin_convert(
        &self,
        cx: &mut ServiceCtx,
        post: Post,
        ret: i64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> (u64, u64, bool) {
        let efault = (abi::errno::EFAULT, 0, true);
        match post {
            Post::Stat {
                user,
                scratch,
                target: (dirfd, path, flags),
            } => {
                let Ok(l) = mem.read_vec(scratch, 144) else {
                    return efault;
                };
                let mut d = abi::stat64_from_linux(self.arch, &l);
                // The birth time and the flags, which Linux's layout lacks.
                if let Ok((attrs, _)) = self.darwin_node(cx, dirfd, path, flags, mem) {
                    files::Extra::of(&attrs).put(&mut d);
                }
                if mem.write(user, &d).is_err() {
                    return efault;
                }
                (0, 0, false)
            }
            Post::Pipe { scratch } => match (mem.read_u32(scratch), mem.read_u32(scratch + 4)) {
                (Ok(a), Ok(b)) => (u64::from(a), u64::from(b), false),
                _ => efault,
            },
            Post::OpenFlags => (abi::open_flags_from_linux(self.arch, ret as u64), 0, false),
            Post::GetPath { user } => {
                // readlink wrote `ret` bytes; NUL-terminate them.
                if mem.write(user + ret as u64, &[0]).is_err() {
                    return efault;
                }
                (0, 0, false)
            }
            Post::After(after) => Self::darwin_after(after, ret, mem),
            Post::Sock(after) => self.darwin_sock_after(cx, after, ret, mem),
            Post::SigMask { user, scratch } => {
                if user != 0 {
                    let Ok(old) = mem.read_u64(scratch) else {
                        return efault;
                    };
                    let set = abi::sigset_from_linux(old);
                    if mem.write(user, &set.to_le_bytes()).is_err() {
                        return efault;
                    }
                }
                (0, 0, false)
            }
            Post::SigAction { user, scratch } => {
                if user != 0 {
                    let (Ok(handler), Ok(mask)) =
                        (mem.read_u64(scratch), mem.read_u64(scratch + 24))
                    else {
                        return efault;
                    };
                    let Ok(flags) = mem.read_u64(scratch + 8) else {
                        return efault;
                    };
                    // struct sigaction: handler, mask, flags.
                    let mut d = [0u8; 16];
                    d[..8].copy_from_slice(&handler.to_le_bytes());
                    d[8..12].copy_from_slice(&abi::sigset_from_linux(mask).to_le_bytes());
                    let flags = abi::sa_flags_from_linux(flags) as u32;
                    d[12..16].copy_from_slice(&flags.to_le_bytes());
                    if mem.write(user, &d).is_err() {
                        return efault;
                    }
                }
                (0, 0, false)
            }
            Post::Rlimit { user } => {
                for off in [0, 8] {
                    if mem.read_u64(user + off) == Ok(u64::MAX) {
                        let _ = mem.write_u64(user + off, i64::MAX as u64);
                    }
                }
                (0, 0, false)
            }
            Post::Wait { user } => {
                if user != 0
                    && let Ok(status) = mem.read_u32(user)
                {
                    let sig = u64::from(status & 0x7f);
                    let fixed = if sig != 0 && sig != 0x7f {
                        // Killed by a signal.
                        (status & !0x7f) | abi::signal_from_linux(sig) as u32
                    } else if status & 0xff == 0x7f {
                        // Stopped: the signal is in bits 8-15.
                        let s = u64::from((status >> 8) & 0xff);
                        (status & !0xff00) | (abi::signal_from_linux(s) as u32) << 8
                    } else {
                        status
                    };
                    let _ = mem.write(user, &fixed.to_le_bytes());
                }
                (abi::pid_from_linux(ret) as u64, 0, false)
            }
            Post::Waitid { user, scratch } => {
                if user != 0 {
                    let Ok(l) = mem.read_vec(scratch, 128) else {
                        return efault;
                    };
                    let w = |o: usize| u32::from_le_bytes(l[o..o + 4].try_into().unwrap());
                    let mut d = [0u8; 104];
                    if w(0) != 0 {
                        let code = w(8);
                        // CLD_KILLED, CLD_DUMPED, CLD_STOPPED, CLD_TRAPPED:
                        // the status is a signal.
                        let status = if (2..=5).contains(&code) {
                            abi::signal_from_linux(u64::from(w(24))) as u32
                        } else {
                            w(24)
                        };
                        let fields = [
                            abi::signal_from_linux(u64::from(w(0))) as u32,
                            w(4),
                            code,
                            abi::pid_from_linux(i64::from(w(16) as i32)) as u32,
                            w(20),
                            status,
                        ];
                        for (i, v) in fields.iter().enumerate() {
                            d[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    if mem.write(user, &d).is_err() {
                        return efault;
                    }
                }
                (0, 0, false)
            }
            Post::SigWait { user } => {
                let sig = abi::signal_from_linux(ret as u64) as u32;
                if user != 0 && mem.write(user, &sig.to_le_bytes()).is_err() {
                    return efault;
                }
                (0, 0, false)
            }
            Post::Itimer { user, scratch } => {
                if user != 0 {
                    let Ok(l) = mem.read_vec(scratch, 32) else {
                        return efault;
                    };
                    let mut d = [0u8; 32];
                    for o in [0usize, 16] {
                        d[o..o + 8].copy_from_slice(&l[o..o + 8]);
                        d[o + 8..o + 12].copy_from_slice(&l[o + 8..o + 12]);
                    }
                    if mem.write(user, &d).is_err() {
                        return efault;
                    }
                }
                (0, 0, false)
            }
            Post::TimeOfDay { user } => {
                if user != 0 {
                    let now = crate::clock::now_monotonic().as_nanos() as u64;
                    let _ = mem.write_u64(user, now);
                }
                (0, 0, false)
            }
            Post::Dirents {
                fd,
                user,
                size,
                scratch,
                basep,
                start,
            } => self.darwin_dirents(cx, fd, user, size, scratch, basep, start, ret, vcpu, mem),
            // Handled in `darwin_result`.
            Post::Bsd
            | Post::Zero
            | Post::Signed
            | Post::Pid
            | Post::Ppid
            | Post::Mach
            | Post::Raw
            | Post::UlockWait { .. }
            | Post::UlockWake { .. }
            | Post::Redirect
            | Post::SemwaitSignal
            | Post::SpawnExec
            | Post::VmAddress { .. } => (ret as u64, 0, false),
        }
    }

    /// Convert `getdents64`'s `n` bytes of Linux entries at `scratch` into
    /// Darwin's for `user`; where they don't all fit, put the directory's
    /// position back after the last one that did.
    #[allow(clippy::too_many_arguments)]
    fn darwin_dirents(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        user: u64,
        size: u64,
        scratch: u64,
        basep: u64,
        start: u64,
        n: i64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> (u64, u64, bool) {
        let efault = (abi::errno::EFAULT, 0, true);
        let Ok(raw) = mem.read_vec(scratch, n as usize) else {
            return efault;
        };
        let mut out = Vec::new();
        let mut at = 0usize;
        let mut resume = None;
        while at + 19 <= raw.len() {
            let ino = u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
            let off = u64::from_le_bytes(raw[at + 8..at + 16].try_into().unwrap());
            let reclen = usize::from(u16::from_le_bytes([raw[at + 16], raw[at + 17]]));
            let kind = raw[at + 18];
            if reclen == 0 || at + reclen > raw.len() {
                break;
            }
            let name = &raw[at + 19..at + reclen];
            let name = &name[..name.iter().position(|&b| b == 0).unwrap_or(name.len())];
            let rec = abi::dirent64(ino, off, kind, name);
            if out.len() + rec.len() > size as usize {
                resume = Some(at);
                break;
            }
            out.extend_from_slice(&rec);
            at += reclen;
        }
        if let Some(stop) = resume {
            // Seek to the entry that didn't fit: the previous one's d_off,
            // or where the read started.
            let pos = if stop == 0 {
                start
            } else {
                last_off(&raw[..stop]).unwrap_or(start)
            };
            let _ = self.dispatch(
                cx,
                Sysno::Lseek,
                linux_nr(Sysno::Lseek),
                &[fd, pos, 0, 0, 0, 0],
                vcpu,
                mem,
            );
            if out.is_empty() {
                return (abi::errno::EINVAL, 0, true);
            }
        }
        if mem.write(user, &out).is_err() {
            return efault;
        }
        if basep != 0 {
            let _ = mem.write_u64(basep, start);
        }
        (out.len() as u64, 0, false)
    }

    /// This thread's scratch area, mapped the first time.
    fn darwin_scratch(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<u64> {
        let have = cx.cur.darwin.as_ref()?.scratch;
        if have != 0 {
            return Some(have);
        }
        // PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS.
        let a = [0, SCRATCH_LEN, 3, 0x22, u64::MAX, 0];
        let r = self.dispatch(cx, Sysno::Mmap, linux_nr(Sysno::Mmap), &a, vcpu, mem);
        if is_err(r) {
            return None;
        }
        cx.cur.darwin.as_mut()?.scratch = r as u64;
        Some(r as u64)
    }

    /// One `NIXVM_DARWIN_TRACE` line for a finished call.
    fn darwin_trace(
        &self,
        cx: &ServiceCtx,
        call: &Call,
        ret: i64,
        x0: u64,
        failed: bool,
        mem: &GuestMemory,
    ) {
        let (kind, name) = describe(call.nr, call.args[0]);
        // The path a path-taking call names, so the line reads on its own.
        let path = path_arg(call.nr, &call.args)
            .and_then(|at| mem.read_cstr(at, 1024).ok())
            .map(|p| format!(" {:?}", String::from_utf8_lossy(&p)))
            .unwrap_or_default();
        let how = if call.linux.is_some() {
            format!(" [linux {ret}]")
        } else if call.done.is_some() && is_err(ret) && ret == -38 {
            " [unimplemented]".to_string()
        } else {
            String::new()
        };
        let result = if failed {
            format!("error {x0}")
        } else {
            format!("{x0:#x}")
        };
        let a = &call.args;
        self.trace_line(format!(
            "[darwin] pid={} {kind} {name}({:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}){path} = {result}{how}",
            cx.cur.pid, a[0], a[1], a[2], a[3], a[4], a[5]
        ));
    }
}

/// Where the path is in the arguments of BSD call `nr`, for the trace.
fn path_arg(nr: u64, a: &[u64; 8]) -> Option<u64> {
    use abi::sys;
    match nr {
        sys::OPEN
        | sys::OPEN_NOCANCEL
        | sys::STAT
        | sys::STAT64
        | sys::LSTAT
        | sys::LSTAT64
        | sys::ACCESS
        | sys::READLINK
        | sys::CHDIR
        | sys::MKDIR
        | sys::UNLINK
        | sys::GETATTRLIST
        | sys::MAC_SYSCALL => Some(a[0]),
        sys::OPENAT
        | sys::OPENAT_NOCANCEL
        | sys::FSTATAT
        | sys::FSTATAT64
        | sys::FACCESSAT
        | sys::READLINKAT => Some(a[1]),
        _ => None,
    }
}

/// The offset of the last record in a run of Linux `dirent64`s.
fn last_off(raw: &[u8]) -> Option<u64> {
    let mut at = 0usize;
    let mut last = None;
    while at + 19 <= raw.len() {
        let reclen = usize::from(u16::from_le_bytes([raw[at + 16], raw[at + 17]]));
        if reclen == 0 {
            break;
        }
        last = Some(u64::from_le_bytes(raw[at + 8..at + 16].try_into().unwrap()));
        at += reclen;
    }
    last
}

/// A call's class and name, for the trace.
fn describe(nr: u64, x0: u64) -> (&'static str, String) {
    if nr >> 24 == x86::MACHDEP >> 24 {
        return ("machdep", format!("machdep_{}", nr & !x86::MACHDEP));
    }
    if nr == abi::ARM64_PLATFORM_CALL {
        return ("platform", "platform_syscall".to_string());
    }
    if (nr as u32 as i32) < 0 {
        let t = u64::from((nr as u32 as i32).unsigned_abs());
        let name = abi::trap::name(t).map_or_else(|| format!("trap_{t}"), str::to_lowercase);
        return ("mach", name);
    }
    let n = if nr == 0 { x0 } else { nr };
    let name = abi::sys::name(n).map_or_else(|| format!("syscall_{n}"), str::to_lowercase);
    ("bsd", name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_numbers_reverse_the_decode_table() {
        assert_eq!(linux_nr_for(Arch::Aarch64, Sysno::Write), 64);
        assert_eq!(linux_nr_for(Arch::Aarch64, Sysno::Openat), 56);
        assert_eq!(linux_nr_for(Arch::X86_64, Sysno::Write), 1);
        assert_eq!(
            arch::decode(Arch::Aarch64, linux_nr(Sysno::Newfstatat)),
            Sysno::Newfstatat
        );
    }

    #[test]
    fn calls_are_named_for_the_trace() {
        assert_eq!(describe(4, 0), ("bsd", "write".to_string()));
        assert_eq!(
            describe(x86::MACHDEP | 3, 0),
            ("machdep", "machdep_3".to_string())
        );
        assert_eq!(describe(0, 4), ("bsd", "write".to_string()));
        assert_eq!(
            describe(28u64.wrapping_neg(), 0),
            ("mach", "task_self".to_string())
        );
        assert_eq!(describe(9999, 0), ("bsd", "syscall_9999".to_string()));
    }

    #[test]
    fn a_new_task_names_its_own_ports() {
        let t = Task::new(1, 1);
        let mut sp = t.space.lock().unwrap();
        assert!(sp.get(crate::darwin::load::TASK_SELF_NAME).is_some());
        assert!(sp.get(t.thread_port).is_some());
    }

    #[test]
    fn exported_thread_and_task_ports_die_with_their_owners() {
        let owner = Task::new(1, 1);
        let client = Task::new(2, 2);
        let mut sp = client.space.lock().unwrap();
        let task = sp.insert(owner.kport.send_right());
        let thread = sp.insert(owner.thread_kport.send_right());
        owner.thread_exited();
        assert_eq!(sp.get(thread).unwrap().type_bits(), ipc::ptype::DEAD_NAME);
        assert_eq!(sp.get(task).unwrap().type_bits(), ipc::ptype::SEND);
        owner.release_rights();
        assert_eq!(sp.get(task).unwrap().type_bits(), ipc::ptype::DEAD_NAME);
        assert!(sp.send_port(task).is_none());
    }
}
