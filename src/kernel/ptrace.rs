//! `ptrace(2)` between guest tasks, as `strace` and the like use it: `TRACEME`,
//! `ATTACH`/`SEIZE`, syscall-entry/exit stops, signal-delivery stops, fork/
//! clone/exec/exit events, `INTERRUPT`, register and memory access, and
//! seccomp's `RET_TRACE`.
//!
//! # How a stop works here
//! A tracee stops *itself*, on its own worker, while it services an exit: it
//! snapshots its registers into [`PtraceState`] (in the ptrace user layout),
//! becomes [`RunState::Traced`] (which keeps it off every run queue), and tells
//! its tracer. The tracer only ever reads and writes that snapshot, under the
//! `sh` lock, and never touches another task's vcpu. When the tracer resumes
//! it, the tracee takes the changes back into its own vcpu.
//!
//! Most stops happen in the middle of a syscall — before it runs (entry,
//! seccomp, an `INTERRUPT`) or after its result is known but before it is
//! written back (exit, an event, a signal). The vcpu is then still "in" the
//! syscall, and resuming the task simply re-traps the same syscall (exactly as
//! a blocked one does); [`PtraceState`] remembers how far the call got, so the
//! re-trap picks up there: it runs the call with the number the tracer left,
//! or skips it, or writes back the result the tracer left. A stop with the
//! vcpu back in user mode (after `execve`, at a preemption, a new child's
//! first stop) just resumes the user code.

use super::{Kernel, ProcInfo, QueuedSig, RunState, ServiceCtx, Serviced, Shared, err};
use crate::abi::Arch;
use crate::abi::errno::Errno;
use crate::vcpu::{GuestMemory, Vcpu};

/// `CAP_SYS_PTRACE`: trace any task in the namespace.
pub(super) const CAP_SYS_PTRACE: u32 = 19;

// Requests (`linux/ptrace.h`, plus the x86-64 register ones).
const PTRACE_TRACEME: u64 = 0;
const PTRACE_PEEKTEXT: u64 = 1;
const PTRACE_PEEKDATA: u64 = 2;
const PTRACE_PEEKUSER: u64 = 3;
const PTRACE_POKETEXT: u64 = 4;
const PTRACE_POKEDATA: u64 = 5;
const PTRACE_POKEUSER: u64 = 6;
const PTRACE_CONT: u64 = 7;
const PTRACE_KILL: u64 = 8;
const PTRACE_SINGLESTEP: u64 = 9;
const PTRACE_GETREGS: u64 = 12;
const PTRACE_SETREGS: u64 = 13;
const PTRACE_GETFPREGS: u64 = 14;
const PTRACE_SETFPREGS: u64 = 15;
const PTRACE_GETFPXREGS: u64 = 18;
const PTRACE_SETFPXREGS: u64 = 19;
const PTRACE_GET_THREAD_AREA: u64 = 25;
const PTRACE_SET_THREAD_AREA: u64 = 26;
const PTRACE_ATTACH: u64 = 16;
const PTRACE_DETACH: u64 = 17;
const PTRACE_SYSCALL: u64 = 24;
const PTRACE_SETOPTIONS: u64 = 0x4200;
const PTRACE_GETEVENTMSG: u64 = 0x4201;
const PTRACE_GETSIGINFO: u64 = 0x4202;
const PTRACE_SETSIGINFO: u64 = 0x4203;
const PTRACE_GETREGSET: u64 = 0x4204;
const PTRACE_SETREGSET: u64 = 0x4205;
const PTRACE_SEIZE: u64 = 0x4206;
const PTRACE_INTERRUPT: u64 = 0x4207;
const PTRACE_LISTEN: u64 = 0x4208;
const PTRACE_GETSIGMASK: u64 = 0x420a;
const PTRACE_SETSIGMASK: u64 = 0x420b;
const PTRACE_GET_SYSCALL_INFO: u64 = 0x420e;

// Options.
const O_TRACESYSGOOD: u32 = 0x1;
const O_TRACEEXEC: u32 = 0x10;
const O_TRACEEXIT: u32 = 0x40;
const O_TRACESECCOMP: u32 = 0x80;
const O_EXITKILL: u32 = 0x10_0000;
const O_SUSPEND_SECCOMP: u32 = 0x20_0000;
const O_MASK: u32 = 0xff | O_EXITKILL | O_SUSPEND_SECCOMP;

// Events (the status word's bits 16 and up).
pub(super) const EVENT_FORK: u32 = 1;
pub(super) const EVENT_VFORK: u32 = 2;
pub(super) const EVENT_CLONE: u32 = 3;
const EVENT_EXEC: u32 = 4;
const EVENT_EXIT: u32 = 6;
const EVENT_SECCOMP: u32 = 7;
const EVENT_STOP: u32 = 128;

// Regsets.
const NT_PRSTATUS: u64 = 1;
const NT_PRFPREG: u64 = 2;
/// The i386 `fxsave` image (`user32_fxsr_struct`).
const NT_PRXFPREG: u64 = 0x46e6_2b7f;
/// The i386 GDT TLS entries, as three `struct user_desc`s.
const NT_386_TLS: u64 = 0x200;
const NT_X86_XSTATE: u64 = 0x202;
const NT_ARM_SYSTEM_CALL: u64 = 0x404;
/// An ARM task's VFP registers (`struct user_vfp`), and its `TPIDRURO`.
const NT_ARM_VFP: u64 = 0x400;
const NT_ARM_TLS: u64 = 0x401;
use super::pauth::{NT_ARM_PAC_ENABLED_KEYS, NT_ARM_PAC_MASK, regset, set_regset};

const SIGKILL: u64 = 9;
const SIGTRAP: u32 = 5;
const SIGSTOP: u32 = 19;
const SIGCHLD: u64 = 17;
/// `si_code` of the `SIGCHLD` a tracer gets for a stop.
const CLD_TRAPPED: i32 = 4;
/// What a syscall-entry stop shows in x86-64's `rax`.
const ENOSYS: u64 = (-38i64) as u64;

/// Registers kept per stop: x86-64's `user_regs_struct` (27 words) or arm64's
/// `user_pt_regs` (31 + sp + pc + pstate).
const NREGS: usize = 34;
/// `user_regs_struct` slot ↔ vcpu register index (`rax`=0, `rcx`=1, …),
/// for the 15 general registers besides `rsp`.
const X86_SLOTS: [(usize, usize); 15] = [
    (0, 15),
    (1, 14),
    (2, 13),
    (3, 12),
    (4, 5),
    (5, 3),
    (6, 11),
    (7, 10),
    (8, 9),
    (9, 8),
    (10, 0),
    (11, 1),
    (12, 2),
    (13, 6),
    (14, 7),
];
const X86_RAX: usize = 10;
const X86_RCX: usize = 11;
const X86_R11: usize = 6;
const X86_ORIG_RAX: usize = 15;
const X86_RIP: usize = 16;
const X86_EFLAGS: usize = 18;
const X86_RSP: usize = 19;
/// `sizeof(struct user_regs_struct)`.
const X86_REGS_SIZE: usize = 27 * 8;
const X86_CS: usize = 17;
const X86_SS: usize = 20;
/// `ds`, `es`, `fs`, `gs`, and the vcpu's segment numbers for them.
const X86_DATA_SEGS: [(usize, usize); 4] = [(23, 3), (24, 0), (25, 4), (26, 5)];
/// `fs_base` and `gs_base` in `struct user_regs_struct`.
const X86_FS_BASE: usize = 21;
const X86_GS_BASE: usize = 22;
/// `user_regs_struct32` word ↔ `user_regs_struct` slot: `ebx`, `ecx`,
/// `edx`, `esi`, `edi`, `ebp`, `eax`, `ds`, `es`, `fs`, `gs`, `orig_eax`,
/// `eip`, `cs`, `eflags`, `esp`, `ss`.
const X86_32_SLOTS: [usize; 17] = [
    5, 11, 12, 13, 14, 4, 10, 23, 24, 25, 26, 15, 16, 17, 18, 19, 20,
];
/// `sizeof(struct user_regs_struct32)`.
const X86_32_REGS_SIZE: usize = 17 * 4;
/// `sizeof(struct user32)`, the `PEEKUSR` area of a 32-bit tracer.
const USER32_SIZE: u64 = 284;
/// `offsetof(struct user32, u_debugreg)`.
const USER32_DEBUGREG: u64 = 252;
/// `sizeof(struct user)` and `offsetof(struct user, u_debugreg)` (x86-64).
const USER_SIZE: u64 = 928;
const USER_DEBUGREG: u64 = 848;
/// `sizeof(struct user_i387_ia32_struct)`, the `fsave` image.
const I387_IA32_SIZE: usize = 108;
const AUDIT_ARCH_I386: u32 = 0x4000_0003;
const AUDIT_ARCH_ARM: u32 = 0x4000_0028;
/// x86-64 `execveat`, and arm64's.
const EXECVEAT: u64 = 322;
const A64_EXECVEAT: u64 = 281;

/// What kind of stop a tracee is in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum StopKind {
    /// Signal-delivery stop: the signal waits on the tracer's verdict.
    Signal,
    /// Syscall-entry stop: the call hasn't run; the tracer may change it.
    Entry,
    /// Syscall-exit stop: the result may still be changed.
    Exit,
    /// `PTRACE_EVENT_SECCOMP`: a `RET_TRACE` filter handed the call over.
    Seccomp,
    /// Any other `PTRACE_EVENT_*` stop.
    Event,
    /// A group stop of a task traced the old way (not seized): reported as
    /// the stop signal, no siginfo, a signal resuming it dropped.
    Group,
}

/// Where the vcpu is while stopped, which decides what resuming means.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Phase {
    /// Inside a syscall that hasn't run (or has to run again).
    Before,
    /// Inside a syscall whose result is known but not yet written back.
    Done,
    /// In user mode.
    User,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Stop {
    kind: StopKind,
    sig: u32,
    event: u32,
    phase: Phase,
    /// Its tracer's `wait` has reported it.
    reported: bool,
}

impl Stop {
    /// The `wait` status word: `WIFSTOPPED`, the signal, the event above it.
    fn status(self) -> u32 {
        (self.event << 16) | (self.sig << 8) | 0x7f
    }
}

/// A task's ptrace state: who traces it, and the stop it's in. Boxed into
/// [`ProcInfo::ptrace`] only for a task that is (or was just) traced, so the
/// common untraced task pays one null pointer.
#[derive(Clone)]
#[allow(clippy::struct_excessive_bools)] // independent latches, not a state enum
pub(super) struct PtraceState {
    /// The tracing task, 0 once detached.
    pub(super) tracer: i32,
    options: u32,
    /// Attached by `PTRACE_SEIZE` (new-style stops, `INTERRUPT`).
    seized: bool,
    /// Resumed by `PTRACE_SYSCALL`: stop at syscall entry and exit.
    syscall_trace: bool,
    stop: Option<Stop>,
    /// A stop to enter as soon as the current one is resumed (an exec event
    /// is followed by its syscall-exit stop).
    queued: Option<Stop>,
    /// The registers at the stop, as the tracer sees and edits them.
    regs: [u64; NREGS],
    /// arm64's syscall number (`NT_ARM_SYSTEM_CALL`); x86-64 keeps it in
    /// `orig_rax`.
    a64_nr: u64,
    regs_dirty: bool,
    /// Take the tracer's register changes at the next re-trap (in a syscall).
    apply_gprs: bool,
    /// Take them before running user code again.
    apply_user: bool,
    /// x86: the `rip`, `eflags`, `rcx` and `r11` the tracer left at a stop
    /// inside a syscall, which the call returns with (Linux returns through
    /// `iret` to whatever `pt_regs` hold then, not where `syscall` came
    /// from).
    ret_regs: Option<[u64; 4]>,
    event_msg: u64,
    /// The signal of a signal-delivery stop, as `PTRACE_GETSIGINFO` shows it.
    siginfo: [u8; 128],
    /// The FP/SIMD registers at the stop, in the vcpu's own layout (see
    /// [`Vcpu::fp_state`]).
    fp: Vec<u8>,
    /// The tracer changed them: put them back before user code runs again.
    apply_fp: bool,
    /// x86's three GDT TLS descriptors at the stop
    /// (`PTRACE_GET_THREAD_AREA`).
    tls: [u64; 3],
    /// The tracer changed them: put them back before the task runs again.
    apply_tls: bool,
    /// The stop is in a call through the i386 entry (Linux's `TS_COMPAT`):
    /// `orig_rax` is its i386 number, its arguments `%ebx`..`%ebp`.
    compat: bool,
    /// aarch64: the task runs AArch32 code (a 32-bit ARM program): its
    /// registers are ARM's, which a debugger sees as `struct pt_regs` (the
    /// compat regsets).
    aarch32: bool,
    /// aarch64: `x0` (`r0`) as the current call was made (`orig_x0`), which
    /// a restart puts back and an ARM debugger sees as `orig_r0`.
    pub(super) orig_x0: u64,
    /// aarch64: a TLS value (`TPIDRURO`) the tracer set, for the vcpu.
    set_tls: Option<u64>,
    /// aarch64: the task's pointer-authentication keys at the stop, if it
    /// has Linux's ([`super::pauth`]), as the tracer sees and edits them.
    pauth: Option<crate::vcpu::PauthKeys>,
    /// The tracer changed them: put them back before the task runs again.
    apply_pauth: bool,
    /// aarch64: the restart of the call on its way back to user mode, as
    /// `arch_do_signal_or_restart` prepares it before it looks for a signal
    /// (see [`Kernel::a64_restart_prepare`]): where the call restarts, where
    /// it returns to, and the `-ERESTART*` it returned.
    pub(super) restart: Option<(u64, u64, i64)>,
    /// Resumed by `PTRACE_SINGLESTEP` from a user-mode stop: arm a step
    /// before user code runs again.
    step: bool,
    /// Resumed by `PTRACE_SINGLESTEP` from a signal or event stop inside a
    /// syscall: arm the step once the syscall has returned.
    step_at_return: bool,
    /// Resumed by `PTRACE_SINGLESTEP` from the entry (or seccomp) stop of
    /// a syscall: the step ends as the call returns, with a `SIGTRAP`
    /// (Linux's `report_single_step` at syscall exit) — after the call has
    /// run, however long it blocks.
    step_at_exit: bool,
    /// `PTRACE_INTERRUPT` asked for a stop.
    interrupt: bool,
    /// Seized in a job-control stop: the stop signal, which the first
    /// `PTRACE_EVENT_STOP` reports instead of `SIGTRAP` (`do_jobctl_trap`
    /// in a group stop); 0 otherwise.
    group_stop: u32,
    /// A `SIGCONT` reached the seized tracee (`JOBCTL_TRAP_NOTIFY`): it
    /// traps once more, with `PTRACE_EVENT_STOP`.
    notify: bool,
    /// Its tracer `PTRACE_LISTEN`s: stopped, until a notify wakes it.
    listening: bool,
    /// A signal the tracer passed on, delivered without stopping again.
    pub(super) inject: Option<(u64, QueuedSig)>,
    /// A stop signal was dequeued for the tracer and no `SIGCONT` came since
    /// (Linux's `JOBCTL_STOP_DEQUEUED`): passed on, it stops the task.
    pub(super) stop_dequeued: bool,
    // ---- how far the current syscall got ----
    /// Past its entry stop (or the point where there would be one).
    sc_entered: bool,
    /// The syscall number the tracer left at entry (`-1`: skip the call).
    sc_nr: Option<u64>,
    /// What a skipped call returns.
    skip_ret: u64,
    /// The call ran; this is its result, not yet written back.
    sc_result: Option<i64>,
    /// Its seccomp filters already ran (and stopped for the tracer).
    sc_seccomp_done: bool,
    /// Its syscall-exit stop (if any) is behind it.
    sc_exit_done: bool,
    /// `PTRACE_EVENT_EXIT` was reported for this exit call.
    exit_event_done: bool,
    /// A fork/clone event to report once the call is done: `(event, child)`.
    pub(super) pending_event: Option<(u32, u64)>,
    /// A seccomp `RET_TRACE` with this data wants a stop.
    seccomp_trace: Option<u32>,
    /// `execve` succeeded; the thread id it had before.
    pub(super) execed: Option<i32>,
    /// The call the task is on its way back to user mode from (Linux's
    /// `orig_ax`, still the call's number until the task enters the kernel
    /// again; arm64's `syscallno`, until signal delivery forgets it): its
    /// number, and whether through the i386 entry (an AArch32 `svc` on
    /// arm64). The stops after the call's own show it (a second signal's,
    /// an `execve`'s `SIGTRAP` in the new image), a tracer can change it
    /// there, and a result of `-ERESTART*` restarts it
    /// ([`Kernel::syscall_restart`], [`Kernel::a64_restart_prepare`]).
    /// `None` once user code runs (or after `rt_sigreturn`, which makes it
    /// -1).
    pub(super) ret_nr: Option<(u64, bool)>,
    /// As a zombie: the tracer has been told of the exit.
    exit_reported: bool,
    /// The credentials that set up the tracing (Linux's `ptracer_cred`)
    /// held `CAP_SYS_PTRACE` over the task's user namespace: only then may
    /// an `execve` raise its privilege (`ptracer_capable`, else
    /// `LSM_UNSAFE_PTRACE` downgrades it).
    pub(super) ptracer_cap: bool,
}

impl PtraceState {
    pub(super) fn new(tracer: i32) -> Self {
        Self {
            tracer,
            options: 0,
            seized: false,
            syscall_trace: false,
            stop: None,
            queued: None,
            regs: [0; NREGS],
            a64_nr: 0,
            regs_dirty: false,
            apply_gprs: false,
            apply_user: false,
            ret_regs: None,
            event_msg: 0,
            siginfo: [0; 128],
            fp: Vec::new(),
            apply_fp: false,
            tls: [0; 3],
            apply_tls: false,
            compat: false,
            aarch32: false,
            orig_x0: 0,
            set_tls: None,
            pauth: None,
            apply_pauth: false,
            restart: None,
            step: false,
            step_at_return: false,
            step_at_exit: false,
            interrupt: false,
            group_stop: 0,
            notify: false,
            listening: false,
            inject: None,
            stop_dequeued: false,
            sc_entered: false,
            sc_nr: None,
            skip_ret: ENOSYS,
            sc_result: None,
            sc_seccomp_done: false,
            sc_exit_done: false,
            exit_event_done: false,
            pending_event: None,
            seccomp_trace: None,
            execed: None,
            ret_nr: None,
            exit_reported: false,
            ptracer_cap: false,
        }
    }

    /// As a snapshot records it.
    pub(super) fn image(&self) -> crate::snapshot::image::PtraceImage {
        use crate::snapshot::image::{PtraceImage, PtraceStopImage, QueuedSigImage};
        use crate::snapshot::rec::Bytes;
        let stop = |s: &Stop| PtraceStopImage {
            kind: match s.kind {
                StopKind::Signal => "signal",
                StopKind::Entry => "entry",
                StopKind::Exit => "exit",
                StopKind::Seccomp => "seccomp",
                StopKind::Event => "event",
                StopKind::Group => "group",
            }
            .into(),
            sig: s.sig,
            event: s.event,
            phase: match s.phase {
                Phase::Before => "before",
                Phase::Done => "done",
                Phase::User => "user",
            }
            .into(),
            reported: s.reported,
        };
        PtraceImage {
            tracer: self.tracer,
            options: self.options,
            seized: self.seized,
            syscall_trace: self.syscall_trace,
            stop: self.stop.as_ref().map(stop),
            queued: self.queued.as_ref().map(stop),
            regs: self.regs.to_vec(),
            a64_nr: self.a64_nr,
            flags: vec![
                self.regs_dirty,
                self.apply_gprs,
                self.apply_user,
                self.apply_fp,
                self.apply_tls,
                self.compat,
                self.aarch32,
                self.step,
                self.step_at_return,
                self.interrupt,
                self.notify,
                self.listening,
                self.stop_dequeued,
                self.sc_entered,
                self.sc_seccomp_done,
                self.sc_exit_done,
                self.exit_event_done,
                self.exit_reported,
                self.step_at_exit,
                self.apply_pauth,
                self.ptracer_cap,
            ],
            ret_regs: self.ret_regs.map(|r| r.to_vec()),
            event_msg: self.event_msg,
            siginfo: Bytes(self.siginfo.to_vec()),
            fp: Bytes(self.fp.clone()),
            tls: self.tls.to_vec(),
            orig_x0: self.orig_x0,
            set_tls: self.set_tls,
            pauth: self.pauth.as_ref().map(super::pauth::to_words),
            restart: self.restart.map(|(a, b, c)| vec![a, b, c as u64]),
            group_stop: self.group_stop,
            inject: self.inject.as_ref().map(|(sig, q)| {
                (
                    *sig,
                    QueuedSigImage {
                        sig: *sig as u32,
                        code: q.code,
                        errno: q.errno,
                        pid: q.pid,
                        uid: q.uid,
                        value: q.value,
                    },
                )
            }),
            sc_nr: self.sc_nr,
            skip_ret: self.skip_ret,
            sc_result: self.sc_result,
            pending_event: self.pending_event,
            seccomp_trace: self.seccomp_trace,
            execed: self.execed,
            ret_nr: self.ret_nr,
        }
    }

    /// From a snapshot's record.
    pub(super) fn from_image(i: &crate::snapshot::image::PtraceImage) -> Result<Self, String> {
        let stop = |s: &crate::snapshot::image::PtraceStopImage| -> Result<Stop, String> {
            Ok(Stop {
                kind: match s.kind.as_str() {
                    "signal" => StopKind::Signal,
                    "entry" => StopKind::Entry,
                    "exit" => StopKind::Exit,
                    "seccomp" => StopKind::Seccomp,
                    "event" => StopKind::Event,
                    "group" => StopKind::Group,
                    other => return Err(format!("a ptrace stop of kind `{other}`")),
                },
                sig: s.sig,
                event: s.event,
                phase: match s.phase.as_str() {
                    "before" => Phase::Before,
                    "done" => Phase::Done,
                    "user" => Phase::User,
                    other => return Err(format!("a ptrace stop in phase `{other}`")),
                },
                reported: s.reported,
            })
        };
        let mut t = Self::new(i.tracer);
        t.options = i.options & O_MASK;
        t.seized = i.seized;
        t.syscall_trace = i.syscall_trace;
        t.stop = i.stop.as_ref().map(stop).transpose()?;
        t.queued = i.queued.as_ref().map(stop).transpose()?;
        for (r, &v) in t.regs.iter_mut().zip(&i.regs) {
            *r = v;
        }
        t.a64_nr = i.a64_nr;
        let flag = |n: usize| i.flags.get(n).copied().unwrap_or(false);
        t.regs_dirty = flag(0);
        t.apply_gprs = flag(1);
        t.apply_user = flag(2);
        t.apply_fp = flag(3);
        t.apply_tls = flag(4);
        t.compat = flag(5);
        t.aarch32 = flag(6);
        t.step = flag(7);
        t.step_at_return = flag(8);
        t.interrupt = flag(9);
        t.notify = flag(10);
        t.listening = flag(11);
        t.stop_dequeued = flag(12);
        t.sc_entered = flag(13);
        t.sc_seccomp_done = flag(14);
        t.sc_exit_done = flag(15);
        t.exit_event_done = flag(16);
        t.exit_reported = flag(17);
        t.step_at_exit = flag(18);
        t.apply_pauth = flag(19);
        t.ptracer_cap = flag(20);
        t.ret_regs = match i.ret_regs.as_deref() {
            None => None,
            Some(&[a, b, c, d]) => Some([a, b, c, d]),
            Some(_) => return Err("ptrace return registers of the wrong shape".into()),
        };
        t.event_msg = i.event_msg;
        let n = i.siginfo.0.len().min(t.siginfo.len());
        t.siginfo[..n].copy_from_slice(&i.siginfo.0[..n]);
        t.fp.clone_from(&i.fp.0);
        for (d, &v) in t.tls.iter_mut().zip(&i.tls) {
            *d = v;
        }
        t.orig_x0 = i.orig_x0;
        t.set_tls = i.set_tls;
        t.pauth = match i.pauth.as_deref() {
            None => None,
            Some(words) => Some(
                super::pauth::from_words(words)
                    .ok_or("ptrace pointer-authentication keys of the wrong shape")?,
            ),
        };
        t.restart = match i.restart.as_deref() {
            None => None,
            Some(&[a, b, c]) => Some((a, b, c as i64)),
            Some(_) => return Err("a ptrace restart of the wrong shape".into()),
        };
        t.group_stop = i.group_stop;
        t.inject = i.inject.as_ref().map(|(sig, q)| {
            (
                *sig,
                QueuedSig {
                    code: q.code,
                    errno: q.errno,
                    pid: q.pid,
                    uid: q.uid,
                    value: q.value,
                },
            )
        });
        t.sc_nr = i.sc_nr;
        t.skip_ret = i.skip_ret;
        t.sc_result = i.sc_result;
        t.pending_event = i.pending_event;
        t.seccomp_trace = i.seccomp_trace;
        t.execed = i.execed;
        t.ret_nr = i.ret_nr;
        Ok(t)
    }

    /// What the tracer side owns: changed by the tracer while the task may be
    /// out running on another CPU (see `smp_service_step`'s fold).
    pub(super) fn link(&self) -> (i32, u32, bool, bool, u32, bool) {
        (
            self.tracer,
            self.options,
            self.seized,
            self.interrupt,
            self.group_stop,
            self.notify,
        )
    }

    pub(super) fn set_link(&mut self, link: (i32, u32, bool, bool, u32, bool)) {
        (
            self.tracer,
            self.options,
            self.seized,
            self.interrupt,
            self.group_stop,
            self.notify,
        ) = link;
    }

    /// A `PTRACE_EVENT_STOP` trap is due (`JOBCTL_TRAP_MASK`).
    fn trap_due(&self) -> bool {
        self.tracer != 0 && (self.interrupt || self.notify)
    }

    /// Take the trap that is due: the signal it reports, the job-control
    /// stop it was seized in or `SIGTRAP`. The trap for a seize in a group
    /// stop was due before anything since, so a notify stays for the next.
    fn take_trap(&mut self) -> u32 {
        self.interrupt = false;
        match std::mem::take(&mut self.group_stop) {
            0 => {
                self.notify = false;
                SIGTRAP
            }
            sig => sig,
        }
    }

    /// Before the task runs user code again: what its tracer changed while
    /// it was stopped there (registers, FP state, TLS entries) goes back
    /// into its vcpu, and a single step is armed if one was asked for.
    pub(super) fn resume_user(&mut self, arch: Arch, vcpu: &mut dyn Vcpu) {
        if std::mem::take(&mut self.apply_user) {
            apply_user(arch, vcpu, &self.regs);
        }
        if std::mem::take(&mut self.apply_fp) {
            vcpu.set_fp_state(&self.fp);
        }
        self.put_tls(vcpu);
        if std::mem::take(&mut self.step) {
            vcpu.set_single_step(true);
        }
    }

    /// The TLS entries the tracer set (`PTRACE_SET_THREAD_AREA`), into the
    /// vcpu (reloading a segment register that holds one); and arm64's
    /// pointer-authentication keys, if it set those.
    fn put_tls(&mut self, vcpu: &mut dyn Vcpu) {
        if let Some(v) = self.set_tls.take() {
            vcpu.set_tls(v);
        }
        if std::mem::take(&mut self.apply_pauth) && self.pauth.is_some() {
            vcpu.set_pauth(self.pauth);
        }
        if std::mem::take(&mut self.apply_tls) {
            for (i, &d) in self.tls.iter().enumerate() {
                if vcpu.tls_desc(i) != d {
                    vcpu.set_tls_desc(i, d);
                }
            }
        }
    }

    /// The syscall's result is in the vcpu: return where the tracer said,
    /// with the flags, `rcx` and `r11` it left, if it changed them at a stop
    /// in the call.
    /// On aarch64, the `pc` and `pstate` it left.
    pub(super) fn return_to(&mut self, arch: Arch, vcpu: &mut dyn Vcpu) {
        if arch == Arch::Aarch64 {
            if let Some([pc, pstate, ..]) = self.ret_regs.take() {
                vcpu.set_rflags(pstate);
                vcpu.set_pc(pc);
            }
            return;
        }
        if let Some([rip, flags, rcx, r11]) = self.ret_regs.take() {
            vcpu.settle_syscall_return();
            vcpu.set_reg(1, rcx);
            vcpu.set_reg(11, r11);
            vcpu.set_rflags(flags);
            vcpu.set_pc(rip);
        }
    }

    /// Whether to arm a single step now that the syscall has returned.
    pub(super) fn take_step_at_return(&mut self) -> bool {
        std::mem::take(&mut self.step_at_return)
    }

    /// The current syscall is over: forget how far it got.
    fn end_syscall(&mut self) {
        self.sc_entered = false;
        self.sc_nr = None;
        self.skip_ret = ENOSYS;
        self.sc_result = None;
        self.sc_seccomp_done = false;
        self.sc_exit_done = false;
        self.exit_event_done = false;
        self.pending_event = None;
        self.seccomp_trace = None;
    }

    /// Nothing left to do: not traced, nothing in progress.
    fn idle(&self) -> bool {
        self.tracer == 0
            && self.stop.is_none()
            && self.inject.is_none()
            && !self.apply_user
            && self.ret_regs.is_none()
            && !self.apply_fp
            && !self.apply_tls
            && self.set_tls.is_none()
            && !self.apply_pauth
            && self.restart.is_none()
            && !self.step
            && !self.step_at_return
            && !self.apply_gprs
            && !self.sc_entered
            && self.sc_result.is_none()
            && self.ret_nr.is_none()
    }

    fn sys_nr(&self, arch: Arch) -> u64 {
        match arch {
            Arch::X86_64 => self.regs[X86_ORIG_RAX],
            Arch::Aarch64 => self.a64_nr,
        }
    }

    fn ret_reg(&self, arch: Arch) -> u64 {
        match arch {
            Arch::X86_64 => self.regs[X86_RAX],
            Arch::Aarch64 => self.regs[0],
        }
    }

    fn sig_status(&self, sig: u32) -> u32 {
        if self.options & O_TRACESYSGOOD != 0 {
            sig | 0x80
        } else {
            sig
        }
    }
}

impl ProcInfo {
    /// Before the task runs again: what its tracer changed while it was
    /// stopped goes into its vcpu (see [`PtraceState::resume_user`]), and so
    /// do the debug registers it set.
    pub(super) fn resume_user(&mut self, arch: Arch, vcpu: &mut dyn Vcpu) {
        if let Some(t) = self.ptrace.as_mut() {
            t.resume_user(arch, vcpu);
        }
        if let Some(d) = self.debugregs.as_mut()
            && std::mem::take(&mut d.dirty)
        {
            vcpu.set_debug_regs(&d.hw());
        }
    }

    /// The task tracing this one, or 0.
    pub(super) fn tracer(&self) -> i32 {
        self.ptrace.as_ref().map_or(0, |t| t.tracer)
    }

    /// A zombie whose tracer hasn't yet been told it exited: nobody else may
    /// reap it until then. (A tracer that is also the parent of a process
    /// just reaps it, as a parent.)
    pub(super) fn exit_awaits_tracer(&self) -> bool {
        self.ptrace.as_ref().is_some_and(|t| {
            t.tracer != 0 && !t.exit_reported && (t.tracer != self.ppid || self.is_thread)
        })
    }

    /// Take a tracee out of a stop to die: `SIGKILL` reaches it even there.
    pub(super) fn wake_traced_for_kill(&mut self) {
        if self.run == RunState::Traced {
            self.run = RunState::Running;
            self.parked = false;
            if let Some(t) = self.ptrace.as_mut() {
                t.stop = None;
                t.queued = None;
            }
        }
    }
}

/// The registers of a stopped task, in the arch's ptrace layout.
fn snapshot(arch: Arch, vcpu: &mut dyn Vcpu, phase: Phase, fs_base: u64) -> [u64; NREGS] {
    let mut r = [0; NREGS];
    if phase == Phase::User {
        // Collapse a pending syscall return (KVM's trampoline) into the
        // user-mode state it would return to.
        vcpu.settle_syscall_return();
    }
    match arch {
        Arch::X86_64 => {
            for (slot, gpr) in X86_SLOTS {
                r[slot] = vcpu.reg(gpr);
            }
            r[X86_RSP] = vcpu.sp();
            if phase == Phase::User {
                r[X86_RIP] = vcpu.pc();
                r[X86_EFLAGS] = vcpu.rflags();
                r[X86_ORIG_RAX] = u64::MAX;
            } else if vcpu.syscall_ia32() {
                // `int $0x80` keeps the user's flags, and returns where
                // `syscall_ip` says; `orig_rax` is the i386 number.
                r[X86_RIP] = vcpu.syscall_ip();
                r[X86_EFLAGS] = vcpu.rflags();
                r[X86_ORIG_RAX] = vcpu.syscall_nr();
            } else {
                // In a syscall the user rip and flags are where `syscall` put
                // them (and where `sysret` takes them from).
                r[X86_RIP] = vcpu.reg(1);
                r[X86_EFLAGS] = vcpu.reg(11);
                r[X86_ORIG_RAX] = vcpu.syscall_nr();
            }
            let (cs, ss) = vcpu.user_segments();
            r[X86_CS] = u64::from(cs);
            r[X86_SS] = u64::from(ss);
            // The bases as the CPU has them: the task writes them itself
            // where it is told of FSGSBASE (`x86_fsbase_read_task`).
            r[X86_FS_BASE] = vcpu.fs_base().unwrap_or(fs_base);
            r[X86_GS_BASE] = vcpu.gs_base();
            for (slot, seg) in X86_DATA_SEGS {
                r[slot] = u64::from(vcpu.segment_selector(seg));
            }
        }
        Arch::Aarch64 => {
            // An AArch32 task has `r0`-`r14` (`r13` its `sp` again).
            for (i, slot) in r.iter_mut().enumerate().take(gprs(vcpu)) {
                *slot = vcpu.reg(i);
            }
            r[31] = vcpu.sp();
            // In a syscall the pc is still on the `svc`; Linux shows the
            // address after it.
            r[32] = match phase {
                Phase::User => vcpu.pc(),
                _ if vcpu.aarch32() => vcpu.syscall_ip(),
                _ => vcpu.pc() + 4,
            };
            r[33] = vcpu.rflags();
        }
    }
    r
}

/// How many general registers an aarch64 vcpu has: `x0`-`x30`, or in
/// AArch32 state `r0`-`r14`.
fn gprs(vcpu: &dyn Vcpu) -> usize {
    if vcpu.aarch32() { 15 } else { 31 }
}

/// Put the tracer's register changes back into a vcpu that is in a syscall:
/// the general registers (the syscall number and result are carried
/// separately, and after x86-64's `syscall` `rcx`/`r11` hold the return rip
/// and flags; `int $0x80` leaves them the user's).
fn apply_in_syscall(arch: Arch, vcpu: &mut dyn Vcpu, r: &[u64; NREGS]) {
    match arch {
        Arch::X86_64 => {
            let ia32 = vcpu.syscall_ia32();
            for (slot, gpr) in X86_SLOTS {
                if slot != X86_RAX && (ia32 || !matches!(slot, X86_RCX | X86_R11)) {
                    vcpu.set_reg(gpr, r[slot]);
                }
            }
            vcpu.set_sp(r[X86_RSP]);
            put_data_segments(vcpu, r);
        }
        Arch::Aarch64 => {
            let n = gprs(vcpu);
            for (i, &v) in r.iter().enumerate().take(n) {
                vcpu.set_reg(i, v);
            }
            vcpu.set_sp(r[31]);
        }
    }
}

/// The data segment registers the tracer changed (`set_segment_reg`); one
/// the task can't load is left as it was. Then the `FS` and `GS` bases it
/// changed (`fs_base`, `gs_base`), after the selectors as a context switch
/// restores them (`x86_fsgsbase_load`): a base it wrote stands with the
/// selector the register has, where a selector it changed to another
/// segment's brings that segment's base. A base that isn't a user address
/// is left as it was (Linux's `putreg` refuses it, `EIO`).
fn put_data_segments(vcpu: &mut dyn Vcpu, r: &[u64; NREGS]) {
    let mut loaded = [false; 6];
    for (slot, seg) in X86_DATA_SEGS {
        let sel = r[slot] as u16;
        if sel != vcpu.segment_selector(seg) {
            loaded[seg] = vcpu.load_data_segment(seg, sel) && sel > 3;
        }
    }
    let Some(fs) = vcpu.fs_base() else {
        return;
    };
    let want = |slot: usize, seg: usize, live: u64| {
        let base = r[slot];
        (base != live && base < super::sys_misc::X86_TASK_SIZE_MAX && !loaded[seg]).then_some(base)
    };
    let (fs, gs) = (
        want(X86_FS_BASE, 4, fs),
        want(X86_GS_BASE, 5, vcpu.gs_base()),
    );
    if fs.is_some() || gs.is_some() {
        vcpu.set_segment_bases(fs, gs);
    }
}

/// Put them back into a vcpu in user mode: everything.
fn apply_user(arch: Arch, vcpu: &mut dyn Vcpu, r: &[u64; NREGS]) {
    match arch {
        Arch::X86_64 => {
            for (slot, gpr) in X86_SLOTS {
                vcpu.set_reg(gpr, r[slot]);
            }
            vcpu.set_sp(r[X86_RSP]);
            vcpu.set_rflags(r[X86_EFLAGS]);
            // A code or stack segment the tracer changed (to 32-bit code,
            // say); a pair the task can't use is left as it was.
            let (cs, ss) = (r[X86_CS] as u16, r[X86_SS] as u16);
            if (cs, ss) != vcpu.user_segments() && cs != 0 && ss != 0 {
                vcpu.set_user_segments(cs, ss);
            }
            put_data_segments(vcpu, r);
            vcpu.set_pc(r[X86_RIP]);
        }
        Arch::Aarch64 => {
            let n = gprs(vcpu);
            for (i, &v) in r.iter().enumerate().take(n) {
                vcpu.set_reg(i, v);
            }
            vcpu.set_sp(r[31]);
            vcpu.set_rflags(r[33]);
            vcpu.set_pc(r[32]);
        }
    }
}

/// FP state (the vcpu's layout) as the ptrace user layout: x86-64's
/// `user_fpregs_struct` (the 512-byte `FXSAVE` image that opens the `XSAVE`
/// area); arm64's `user_fpsimd_state` (`V0..V31`, then `FPSR`, `FPCR`, and
/// padding: 528 bytes) from the vcpu's `FPSR`, `FPCR`, `V0..V31`.
fn fp_user(arch: Arch, fp: &[u8]) -> Vec<u8> {
    match arch {
        Arch::X86_64 => {
            let mut out = vec![0u8; 512];
            let n = fp.len().min(512);
            out[..n].copy_from_slice(&fp[..n]);
            if n < 512 {
                // Nothing captured: the state a fresh process has.
                out[0..2].copy_from_slice(&0x37fu16.to_le_bytes()); // fcw
                out[24..28].copy_from_slice(&0x1f80u32.to_le_bytes()); // mxcsr
            }
            out
        }
        Arch::Aarch64 => {
            let mut out = vec![0u8; 528];
            if fp.len() >= 8 + 512 {
                out[..512].copy_from_slice(&fp[8..520]);
                out[512..520].copy_from_slice(&fp[..8]);
            }
            out
        }
    }
}

impl PtraceState {
    /// Take the tracer's FP registers (ptrace user layout, possibly short)
    /// into the captured state, to be put back before user code runs.
    fn set_fp_user(&mut self, arch: Arch, user: &[u8]) {
        let mut cur = fp_user(arch, &self.fp);
        let n = user.len().min(cur.len());
        cur[..n].copy_from_slice(&user[..n]);
        match arch {
            Arch::X86_64 => {
                // Keep the extended state the stop captured; replace the
                // legacy region, which is in use now (`XFEATURE_MASK_FPSSE`
                // in the header).
                if self.fp.len() >= 520 {
                    self.fp[..512].copy_from_slice(&cur);
                    self.fp[512] |= 3;
                } else {
                    self.fp = cur;
                }
            }
            Arch::Aarch64 => {
                let mut fp = Vec::with_capacity(520);
                fp.extend_from_slice(&cur[512..520]);
                fp.extend_from_slice(&cur[..512]);
                self.fp = fp;
            }
        }
        self.apply_fp = true;
    }

    /// `putreg`: a tracer's write of the 64-bit register in `slot` of the
    /// arch's layout. An x86-64 `FS` or `GS` base must be a user address
    /// (`EIO`, and the register is left).
    fn putreg(&mut self, arch: Arch, slot: usize, v: u64) -> Result<(), i64> {
        if arch == Arch::X86_64
            && matches!(slot, X86_FS_BASE | X86_GS_BASE)
            && v >= super::sys_misc::X86_TASK_SIZE_MAX
        {
            return Err(err(Errno::EIO));
        }
        self.regs[slot] = v;
        self.regs_dirty = true;
        Ok(())
    }

    /// [`Self::putreg`] of each 8-byte word of `bytes`, in order from slot
    /// 0, up to the first that is refused (`genregs_set`).
    fn putregs(&mut self, arch: Arch, bytes: &[u8]) -> Result<(), i64> {
        for (i, c) in bytes.as_chunks::<8>().0.iter().enumerate() {
            self.putreg(arch, i, u64::from_le_bytes(*c))?;
        }
        Ok(())
    }

    /// `getreg32`: the word at `off` in a 32-bit tracer's `struct user32`
    /// (its registers, from the 64-bit ones; 0 past them).
    fn getreg32(&self, off: u64) -> u32 {
        let Some(&slot) = X86_32_SLOTS.get(off as usize / 4) else {
            return 0;
        };
        let v = self.regs[slot];
        if is_segment(slot) {
            u32::from(v as u16)
        } else {
            v as u32
        }
    }

    /// `putreg32`: a 32-bit tracer's write of the word at `off` (zero-
    /// extended into the 64-bit register; a selector must be a user one,
    /// and `%cs` and `%ss` not null). Past the registers it is ignored.
    fn putreg32(&mut self, off: u64, v: u32) -> Result<(), i64> {
        let Some(&slot) = X86_32_SLOTS.get(off as usize / 4) else {
            return Ok(());
        };
        if is_segment(slot) {
            let sel = v as u16;
            if (sel != 0 && sel & 3 != 3) || (sel == 0 && matches!(slot, X86_CS | X86_SS)) {
                return Err(err(Errno::EIO));
            }
            self.regs[slot] = u64::from(sel);
        } else {
            self.regs[slot] = u64::from(v);
        }
        self.regs_dirty = true;
        Ok(())
    }

    /// `struct user_regs_struct32`.
    fn regs32(&self) -> Vec<u8> {
        (0..X86_32_REGS_SIZE as u64)
            .step_by(4)
            .flat_map(|off| self.getreg32(off).to_le_bytes())
            .collect()
    }

    /// Write (a prefix of) `struct user_regs_struct32`, word by word.
    fn set_regs32(&mut self, b: &[u8]) -> Result<(), i64> {
        for (i, w) in b.as_chunks::<4>().0.iter().enumerate() {
            self.putreg32(i as u64 * 4, u32::from_le_bytes(*w))?;
        }
        Ok(())
    }

    /// `struct user_i387_ia32_struct`, the `fsave` image a 32-bit tracer
    /// sees (`convert_from_fxsr`).
    fn fsave(&self) -> Vec<u8> {
        let fx = fp_user(Arch::X86_64, &self.fp);
        let (cs, ds) = (self.regs[X86_CS] as u16, self.regs[23] as u16);
        super::signal::fsave_header(&fx, cs, ds)[..I387_IA32_SIZE].to_vec()
    }

    /// Write (a prefix of) the `fsave` image (`convert_to_fxsr`): the x87
    /// state changes, the SSE state stays.
    fn set_fsave(&mut self, user: &[u8]) {
        let mut env = self.fsave();
        let n = user.len().min(env.len());
        env[..n].copy_from_slice(&user[..n]);
        let word = |o: usize| u32::from_le_bytes(env[o..o + 4].try_into().unwrap());
        let mut fx = fp_user(Arch::X86_64, &self.fp);
        fx[0..2].copy_from_slice(&env[0..2]); // cwd
        fx[2..4].copy_from_slice(&env[4..6]); // swd
        fx[4..6].copy_from_slice(&twd_i387_to_fxsr(word(8) as u16).to_le_bytes());
        fx[6..8].copy_from_slice(&((word(16) >> 16) as u16).to_le_bytes()); // fop
        fx[8..16].copy_from_slice(&u64::from(word(12)).to_le_bytes()); // rip
        fx[16..24].copy_from_slice(&u64::from(word(20)).to_le_bytes()); // rdp
        for i in 0..8 {
            fx[32 + i * 16..42 + i * 16].copy_from_slice(&env[28 + i * 10..38 + i * 10]);
        }
        self.set_fp_user(Arch::X86_64, &fx);
    }

    /// `NT_X86_XSTATE`: the `XSAVE` area in its standard form, with the
    /// `XCR0` it was saved under in the software-reserved bytes
    /// (`xstate_fx_sw_bytes`).
    fn xstate(&self) -> Vec<u8> {
        let size = crate::vcpu::X86_XSAVE_SIZE;
        let mut x = vec![0u8; size];
        if self.fp.len() >= size {
            x.copy_from_slice(&self.fp[..size]);
        } else {
            x[..512].copy_from_slice(&fp_user(Arch::X86_64, &self.fp));
        }
        x[464..512].fill(0);
        x[464..472].copy_from_slice(&XCR0.to_le_bytes());
        x
    }

    /// Replace the `XSAVE` area (`copy_uabi_from_kernel_to_xstate`): all of
    /// it at once (`EFAULT` otherwise), with no feature beyond `XCR0`, a
    /// standard-form header and a valid `MXCSR` (`EINVAL` otherwise).
    fn set_xstate(&mut self, x: &[u8]) -> Result<(), i64> {
        if x.len() != crate::vcpu::X86_XSAVE_SIZE {
            return Err(err(Errno::EFAULT));
        }
        let q = |o: usize| u64::from_le_bytes(x[o..o + 8].try_into().unwrap());
        let mxcsr = u32::from_le_bytes(x[24..28].try_into().unwrap());
        if q(512) & !XCR0 != 0 || q(520) != 0 || (528..576).step_by(8).any(|o| q(o) != 0) {
            return Err(err(Errno::EINVAL));
        }
        if mxcsr & !0xffff != 0 {
            return Err(err(Errno::EINVAL));
        }
        self.fp = x.to_vec();
        self.apply_fp = true;
        Ok(())
    }
}

/// `sizeof(struct pt_regs)` of 32-bit ARM: 18 words.
const COMPAT_REGS_SIZE: usize = 18 * 4;
/// `COMPAT_USER_SZ`: the `struct user` an ARM debugger peeks and pokes.
const COMPAT_USER_SZ: u64 = 296;
/// `sizeof(struct user_vfp)`: `d0`-`d31`, `fpscr`.
const VFP_SIZE: usize = 32 * 8 + 4;

/// A `cpsr` a debugger left, as arm64's `valid_compat_regs` takes it: the
/// reserved bits and `E` (no big-endian code here) cleared, and then only
/// a user-mode (`usr`) one with `A`, `I` and `F` clear; `None` for any
/// other, which the write fails with (`EINVAL`).
fn valid_compat_cpsr(cpsr: u32) -> Option<u32> {
    use crate::abi::arch::arm::signal as s;
    let cpsr = cpsr & !((1 << 22) | (1 << 20) | s::CPSR_E);
    (cpsr & s::CPSR_MODE_MASK == s::CPSR_MODE_USR
        && cpsr & (s::CPSR_A | s::CPSR_I | s::CPSR_F) == 0)
        .then_some(cpsr)
}

impl PtraceState {
    /// arm64's `compat_get_user_reg`: word `i` of the ARM `struct pt_regs`
    /// view (`r0`-`r14`, `pc`, `cpsr`, `orig_r0`).
    fn compat_reg(&self, i: usize) -> u32 {
        match i {
            15 => self.regs[32] as u32,
            16 => self.regs[33] as u32,
            17 => self.orig_x0 as u32,
            _ => self.regs[i] as u32,
        }
    }

    /// The whole ARM `struct pt_regs` view.
    fn compat_regs(&self) -> Vec<u8> {
        (0..COMPAT_REGS_SIZE / 4)
            .flat_map(|i| self.compat_reg(i).to_le_bytes())
            .collect()
    }

    /// `compat_gpr_set`: the words in `b` from word `start` on, all of
    /// them or (`EINVAL`, for a `cpsr` that isn't a user one) none.
    fn set_compat_regs(&mut self, start: usize, b: &[u8]) -> Result<(), i64> {
        let words = b.as_chunks::<4>().0;
        if start + words.len() > COMPAT_REGS_SIZE / 4 {
            return Err(err(Errno::EIO));
        }
        let (mut regs, mut orig) = (self.regs, self.orig_x0);
        for (k, w) in words.iter().enumerate() {
            let v = u64::from(u32::from_le_bytes(*w));
            match start + k {
                // An ARM task's `sp` is `r13`.
                13 if self.aarch32 => (regs[13], regs[31]) = (v, v),
                15 => regs[32] = v,
                16 => regs[33] = v,
                17 => orig = v,
                i => regs[i] = v,
            }
        }
        if self.aarch32 {
            let cpsr = valid_compat_cpsr(regs[33] as u32).ok_or(err(Errno::EINVAL))?;
            regs[33] = u64::from(cpsr);
        }
        (self.regs, self.orig_x0) = (regs, orig);
        self.regs_dirty = true;
        Ok(())
    }

    /// `struct user_vfp` (`compat_vfp_get`): an ARM task's VFP registers; a
    /// 64-bit one's `V0`-`V15` as `d0`-`d31`, with `FPSR` and `FPCR` as one
    /// `fpscr`.
    fn vfp(&self) -> Vec<u8> {
        use crate::abi::arch::arm::signal as s;
        if self.aarch32 {
            let mut v = self.fp.clone();
            v.resize(VFP_SIZE, 0);
            return v;
        }
        let user = fp_user(Arch::Aarch64, &self.fp);
        let word = |o: usize| u32::from_le_bytes(user[o..o + 4].try_into().unwrap());
        let fpscr = word(512) & s::VFP_FPSCR_STAT_MASK | word(516) & s::VFP_FPSCR_CTRL_MASK;
        let mut v = user[..VFP_SIZE - 4].to_vec();
        v.extend_from_slice(&fpscr.to_le_bytes());
        v
    }

    /// `compat_vfp_set`: (a prefix of) `struct user_vfp`, `fpscr` kept to
    /// the bits `FPSR` and `FPCR` have.
    fn set_vfp(&mut self, b: &[u8]) {
        use crate::abi::arch::arm::signal as s;
        let mut v = self.vfp();
        let n = b.len().min(VFP_SIZE);
        v[..n].copy_from_slice(&b[..n]);
        let fpscr = u32::from_le_bytes(v[VFP_SIZE - 4..].try_into().unwrap());
        let (fpsr, fpcr) = (
            fpscr & s::VFP_FPSCR_STAT_MASK,
            fpscr & s::VFP_FPSCR_CTRL_MASK,
        );
        if self.aarch32 {
            v[VFP_SIZE - 4..].copy_from_slice(&(fpsr | fpcr).to_le_bytes());
            self.fp = v;
            self.apply_fp = true;
        } else {
            let mut user = fp_user(Arch::Aarch64, &self.fp);
            user[..VFP_SIZE - 4].copy_from_slice(&v[..VFP_SIZE - 4]);
            user[512..516].copy_from_slice(&fpsr.to_le_bytes());
            user[516..520].copy_from_slice(&fpcr.to_le_bytes());
            self.set_fp_user(Arch::Aarch64, &user);
        }
    }
}

/// The `XSAVE` features the vcpus have (x87, SSE, AVX), as `XCR0`.
const XCR0: u64 = 7;

/// A `user_regs_struct` slot holding a segment selector.
const fn is_segment(slot: usize) -> bool {
    matches!(slot, X86_CS | X86_SS | 23..=26)
}

/// The abridged `fxsave` tag word (a bit a register: valid) from the
/// `i387` one (`twd_i387_to_fxsr`).
fn twd_i387_to_fxsr(twd: u16) -> u16 {
    let mut tmp = u32::from(!twd);
    tmp = (tmp | (tmp >> 1)) & 0x5555;
    tmp = (tmp | (tmp >> 1)) & 0x3333;
    tmp = (tmp | (tmp >> 2)) & 0x0f0f;
    tmp = (tmp | (tmp >> 4)) & 0x00ff;
    tmp as u16
}

/// A signal's `siginfo_t` as `PTRACE_GETSIGINFO` returns it.
fn siginfo_bytes(sig: u64, q: Option<QueuedSig>) -> [u8; 128] {
    let mut si = [0u8; 128];
    si[0..4].copy_from_slice(&(sig as i32).to_le_bytes());
    if let Some(q) = q {
        si[4..8].copy_from_slice(&q.errno.to_le_bytes());
        si[8..12].copy_from_slice(&q.code.to_le_bytes());
        si[16..20].copy_from_slice(&q.pid.to_le_bytes());
        si[20..24].copy_from_slice(&q.uid.to_le_bytes());
        si[24..32].copy_from_slice(&q.value.to_le_bytes());
    }
    si
}

fn siginfo_queued(si: &[u8; 128]) -> QueuedSig {
    let word = |o: usize| u32::from_le_bytes(si[o..o + 4].try_into().unwrap());
    QueuedSig {
        code: word(8) as i32,
        errno: word(4) as i32,
        pid: word(16) as i32,
        uid: word(20),
        value: u64::from_le_bytes(si[24..32].try_into().unwrap()),
    }
}

/// How the tracer lets a stopped tracee go.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Resume {
    Cont,
    Syscall,
    Step,
    Detach,
}

/// A tracee event for its tracer's `wait`.
pub(super) enum TraceReport {
    /// A ptrace stop: the task and its status word.
    Stop(i32, u32),
    /// A traced task (not the tracer's child) exited.
    Exit(i32, super::ExitCause),
}

impl Kernel {
    /// `ptrace(request, pid, addr, data)`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn sys_ptrace(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        args: &[u64; 6],
        mem: &mut GuestMemory,
    ) -> i64 {
        let (req, pid, addr, data) = (args[0], args[1] as i32, args[2], args[3]);
        match req {
            PTRACE_TRACEME => {
                if cx.cur.tracer() != 0 {
                    return err(Errno::EPERM);
                }
                let parent = cx.cur.ppid;
                if !sh.procs.iter().flatten().any(|p| p.info.pid == parent) {
                    return err(Errno::EPERM);
                }
                let mut t = cx
                    .cur
                    .ptrace
                    .take()
                    .unwrap_or_else(|| Box::new(PtraceState::new(0)));
                t.tracer = parent;
                // `PTRACE_TRACEME` links with the tracee's own credentials.
                t.ptracer_cap = cx.cur.caps.has(CAP_SYS_PTRACE);
                cx.cur.ptrace = Some(t);
                return 0;
            }
            PTRACE_ATTACH | PTRACE_SEIZE => {
                return self.ptrace_attach(sh, cx, req, pid, addr, data);
            }
            _ => {}
        }
        let me = cx.cur.pid;
        let Some(idx) = sh.procs.iter().position(|s| {
            s.as_ref()
                .is_some_and(|p| p.info.pid == pid && p.info.tracer() == me && pid != me)
        }) else {
            return err(Errno::ESRCH);
        };
        if req == PTRACE_KILL {
            let p = &mut sh.procs[idx].as_mut().unwrap().info;
            if !matches!(p.run, RunState::Zombie(_)) {
                p.raise(SIGKILL);
                p.parked = false;
            }
            return 0;
        }
        if req == PTRACE_INTERRUPT {
            let p = &mut sh.procs[idx].as_mut().unwrap().info;
            let t = p.ptrace.as_mut().unwrap();
            if !t.seized {
                return err(Errno::EIO);
            }
            if p.run != RunState::Traced {
                t.interrupt = true;
                p.parked = false;
                p.kick.kick();
            } else if t.listening {
                // Out of `PTRACE_LISTEN` into a new trap.
                t.interrupt = true;
                Self::ptrace_wake_listener(p);
            }
            return 0;
        }
        // Everything else needs the tracee stopped (and not listening).
        let stopped = sh.procs[idx].as_ref().is_some_and(|p| {
            p.info.run == RunState::Traced
                && !p.info.in_flight
                && !p.info.ptrace.as_ref().is_some_and(|t| t.listening)
        });
        if !stopped {
            return err(Errno::ESRCH);
        }
        if req == PTRACE_LISTEN {
            // Only from a `PTRACE_EVENT_STOP` of a seized tracee: it stays
            // stopped until a notify, which may have come already.
            let p = &mut sh.procs[idx].as_mut().unwrap().info;
            let t = p.ptrace.as_mut().unwrap();
            if !t.seized || t.stop.is_none_or(|s| s.event != EVENT_STOP) {
                return err(Errno::EIO);
            }
            t.listening = true;
            if t.notify {
                Self::ptrace_wake_listener(p);
            }
            return 0;
        }
        let arch = self.arch;
        // Through the i386 entry (`compat_sys_ptrace`): words and the
        // `user` area are 32-bit, and so are `siginfo`, the event message
        // and the regset `iovec`.
        let compat = cx.ia32 && arch == Arch::X86_64;
        if arch == Arch::X86_64
            && let Some(r) = Self::ptrace_x86(sh, idx, req, addr, data, compat, mem)
        {
            return r;
        }
        // A 32-bit ARM tracer (`compat_arch_ptrace`): 32-bit words, its own
        // register requests.
        if cx.arm32
            && arch == Arch::Aarch64
            && let Some(r) = Self::ptrace_arm(sh, idx, req, addr, data, mem)
        {
            return r;
        }
        let compat = compat || (cx.arm32 && arch == Arch::Aarch64);
        let word = if compat { 4 } else { 8 };
        match req {
            PTRACE_PEEKTEXT | PTRACE_PEEKDATA => {
                let mut buf = [0u8; 8];
                let w = &mut buf[..word];
                match Self::tracee_mem(sh, cx, idx, mem, |m| m.read(addr, w).is_ok()) {
                    Some(true) => {}
                    Some(false) => return err(Errno::EIO),
                    None => {
                        cx.retry_busy();
                        return 0;
                    }
                }
                if mem.write(data, &buf[..word]).is_err() {
                    return err(Errno::EFAULT);
                }
                0
            }
            PTRACE_POKETEXT | PTRACE_POKEDATA => {
                let bytes = data.to_le_bytes();
                let w = &bytes[..word];
                match Self::tracee_mem(sh, cx, idx, mem, |m| m.write_init(addr, w).is_ok()) {
                    Some(true) => 0,
                    Some(false) => err(Errno::EIO),
                    None => {
                        cx.retry_busy();
                        0
                    }
                }
            }
            PTRACE_CONT | PTRACE_SYSCALL | PTRACE_SINGLESTEP | PTRACE_DETACH => {
                if data > 64 {
                    return err(Errno::EIO);
                }
                let mode = match req {
                    PTRACE_CONT => Resume::Cont,
                    PTRACE_SYSCALL => Resume::Syscall,
                    PTRACE_SINGLESTEP => Resume::Step,
                    _ => Resume::Detach,
                };
                let p = &mut sh.procs[idx].as_mut().unwrap().info;
                Self::ptrace_resume(arch, p, data, mode);
                if mode == Resume::Detach {
                    // Its parent may be waiting for it to be free again.
                    let ppid = p.ppid;
                    for q in sh.procs.iter_mut().flatten() {
                        if q.info.pid == ppid {
                            q.info.parked = false;
                        }
                    }
                }
                0
            }
            PTRACE_SETOPTIONS => {
                let opts = data as u32;
                if data > u64::from(u32::MAX) || opts & !O_MASK != 0 {
                    return err(Errno::EINVAL);
                }
                Self::tracee_state(sh, idx).options = opts;
                0
            }
            PTRACE_GETEVENTMSG => {
                let t = sh.procs[idx]
                    .as_ref()
                    .unwrap()
                    .info
                    .ptrace
                    .as_ref()
                    .unwrap();
                let mut msg = t.event_msg;
                let is_pid = t.stop.is_some_and(|s| {
                    matches!(s.event, EVENT_FORK | EVENT_VFORK | EVENT_CLONE | EVENT_EXEC)
                });
                if is_pid {
                    msg = self.visible_pid(cx, msg as i32) as u64;
                }
                if mem.write(data, &msg.to_le_bytes()[..word]).is_err() {
                    return err(Errno::EFAULT);
                }
                0
            }
            PTRACE_GETSIGINFO => {
                let p = &sh.procs[idx].as_ref().unwrap().info;
                let t = p.ptrace.as_ref().unwrap();
                let stop = t.stop.unwrap();
                // A group stop has none (`last_siginfo` is NULL).
                if stop.kind == StopKind::Group {
                    return err(Errno::EINVAL);
                }
                let mut si = if stop.kind == StopKind::Signal {
                    t.siginfo
                } else {
                    // A trap: what the kernel's own SIGTRAP carries.
                    let code = (stop.status() >> 8) as i32;
                    let q = QueuedSig {
                        code,
                        errno: 0,
                        pid: p.tgid,
                        uid: p.creds.ruid,
                        value: 0,
                    };
                    siginfo_bytes(u64::from(SIGTRAP), Some(q))
                };
                if compat {
                    si = super::compat::siginfo_narrow(&si);
                }
                if mem.write(data, &si).is_err() {
                    return err(Errno::EFAULT);
                }
                0
            }
            PTRACE_SETSIGINFO => {
                let mut si = [0u8; 128];
                if mem.read(data, &mut si).is_err() {
                    return err(Errno::EFAULT);
                }
                if compat {
                    si = super::compat::siginfo_widen(&si);
                }
                let t = Self::tracee_state(sh, idx);
                if t.stop.is_some_and(|s| s.kind == StopKind::Group) {
                    return err(Errno::EINVAL);
                }
                if t.stop.is_some_and(|s| s.kind == StopKind::Signal) {
                    t.siginfo = si;
                }
                0
            }
            PTRACE_GETSIGMASK | PTRACE_SETSIGMASK => {
                if addr != 8 {
                    return err(Errno::EINVAL);
                }
                let p = &mut sh.procs[idx].as_mut().unwrap().info;
                if req == PTRACE_GETSIGMASK {
                    if mem.write(data, &p.blocked.to_le_bytes()).is_err() {
                        return err(Errno::EFAULT);
                    }
                } else {
                    let Ok(mask) = mem.read_u64(data) else {
                        return err(Errno::EFAULT);
                    };
                    p.blocked = mask & !((1 << (SIGKILL - 1)) | (1 << (u64::from(SIGSTOP) - 1)));
                }
                0
            }
            PTRACE_GETREGSET | PTRACE_SETREGSET => {
                self.ptrace_regset(sh, idx, req, addr, data, compat, mem)
            }
            PTRACE_GET_SYSCALL_INFO => {
                let info = Self::syscall_info(arch, Self::tracee_state(sh, idx));
                let n = (addr as usize).min(info.len());
                if mem.write(data, &info[..n]).is_err() {
                    return err(Errno::EFAULT);
                }
                info.len() as i64
            }
            _ => err(Errno::EIO),
        }
    }

    /// The x86 register and thread-area requests, for a 64-bit tracer or
    /// (`compat`) a 32-bit one (`ia32_arch_ptrace`); `None` for the others.
    fn ptrace_x86(
        sh: &mut Shared,
        idx: usize,
        req: u64,
        addr: u64,
        data: u64,
        compat: bool,
        mem: &mut GuestMemory,
    ) -> Option<i64> {
        let arch = Arch::X86_64;
        let put = |mem: &mut GuestMemory, bytes: &[u8]| {
            if mem.write(data, bytes).is_ok() {
                0
            } else {
                err(Errno::EFAULT)
            }
        };
        // `u_debugreg[0..8]` (`ptrace_get_debugreg`/`ptrace_set_debugreg`).
        let (base, word) = if compat {
            (USER32_DEBUGREG, 4)
        } else {
            (USER_DEBUGREG, 8)
        };
        if matches!(req, PTRACE_PEEKUSER | PTRACE_POKEUSER)
            && (base..base + 8 * word).contains(&addr)
            && addr.is_multiple_of(word)
        {
            let n = (addr - base) / word;
            let p = &mut sh.procs[idx].as_mut().unwrap().info;
            if req == PTRACE_PEEKUSER {
                let v = p
                    .debugregs
                    .as_ref()
                    .map_or_else(|| super::hwbp::DebugRegs::default().get(n), |d| d.get(n));
                return Some(put(mem, &v.to_le_bytes()[..word as usize]));
            }
            let v = if compat { u64::from(data as u32) } else { data };
            let d = p.debugregs.get_or_insert_with(Default::default);
            return Some(match d.set(n, v) {
                Ok(()) => 0,
                Err(e) => e,
            });
        }
        let t = Self::tracee_state(sh, idx);
        Some(match req {
            PTRACE_PEEKUSER if compat => {
                if addr & 3 != 0 || addr > USER32_SIZE {
                    return Some(err(Errno::EIO));
                }
                put(mem, &t.getreg32(addr).to_le_bytes())
            }
            PTRACE_POKEUSER if compat => {
                if addr & 3 != 0 || addr > USER32_SIZE {
                    return Some(err(Errno::EIO));
                }
                match t.putreg32(addr, data as u32) {
                    Ok(()) => 0,
                    Err(e) => e,
                }
            }
            PTRACE_PEEKUSER => {
                if !addr.is_multiple_of(8) || addr >= USER_SIZE {
                    return Some(err(Errno::EIO));
                }
                let v = if (addr as usize) < X86_REGS_SIZE {
                    t.regs[addr as usize / 8]
                } else {
                    0
                };
                put(mem, &v.to_le_bytes())
            }
            PTRACE_POKEUSER => {
                // Only the registers (and `u_debugreg`, above) can be
                // written; the rest of `struct user` is `EIO`.
                if !addr.is_multiple_of(8) || addr as usize >= X86_REGS_SIZE {
                    return Some(err(Errno::EIO));
                }
                match t.putreg(Arch::X86_64, addr as usize / 8, data) {
                    Ok(()) => 0,
                    Err(e) => e,
                }
            }
            PTRACE_GETREGS if compat => put(mem, &t.regs32()),
            PTRACE_SETREGS if compat => {
                let Ok(bytes) = mem.read_vec(data, X86_32_REGS_SIZE) else {
                    return Some(err(Errno::EFAULT));
                };
                match t.set_regs32(&bytes) {
                    Ok(()) => 0,
                    Err(e) => e,
                }
            }
            PTRACE_GETREGS => {
                let bytes: Vec<u8> = t.regs[..27].iter().flat_map(|v| v.to_le_bytes()).collect();
                put(mem, &bytes)
            }
            PTRACE_SETREGS => {
                let Ok(bytes) = mem.read_vec(data, X86_REGS_SIZE) else {
                    return Some(err(Errno::EFAULT));
                };
                match t.putregs(Arch::X86_64, &bytes) {
                    Ok(()) => 0,
                    Err(e) => e,
                }
            }
            // The `fsave` image for a 32-bit tracer, the `fxsave` one for a
            // 64-bit one (and `GETFPXREGS`, which only a 32-bit one has).
            PTRACE_GETFPREGS if compat => put(mem, &t.fsave()),
            PTRACE_SETFPREGS if compat => {
                let Ok(env) = mem.read_vec(data, I387_IA32_SIZE) else {
                    return Some(err(Errno::EFAULT));
                };
                t.set_fsave(&env);
                0
            }
            PTRACE_GETFPREGS => put(mem, &fp_user(arch, &t.fp)),
            PTRACE_GETFPXREGS if compat => put(mem, &fp_user(arch, &t.fp)),
            PTRACE_SETFPREGS => {
                let mut buf = [0u8; 512];
                if mem.read(data, &mut buf).is_err() {
                    return Some(err(Errno::EFAULT));
                }
                t.set_fp_user(arch, &buf);
                0
            }
            PTRACE_SETFPXREGS if compat => {
                let mut buf = [0u8; 512];
                if mem.read(data, &mut buf).is_err() {
                    return Some(err(Errno::EFAULT));
                }
                t.set_fp_user(arch, &buf);
                0
            }
            // `addr` is the GDT entry (12-14), `data` a `struct user_desc`.
            PTRACE_GET_THREAD_AREA | PTRACE_SET_THREAD_AREA => {
                if addr as u32 > i32::MAX as u32 {
                    return Some(err(Errno::EIO));
                }
                let entry = u64::from(addr as u32);
                if req == PTRACE_GET_THREAD_AREA {
                    match super::sys_misc::thread_area_get(&t.tls, entry) {
                        Ok(desc) => put(mem, &desc),
                        Err(e) => e,
                    }
                } else {
                    let mut raw = [0u8; 16];
                    if mem.read(data, &mut raw).is_err() {
                        return Some(err(Errno::EFAULT));
                    }
                    match super::sys_misc::thread_area_set(&mut t.tls, entry, &raw) {
                        Ok(()) => {
                            t.apply_tls = true;
                            0
                        }
                        Err(e) => e,
                    }
                }
            }
            _ => return None,
        })
    }

    /// A 32-bit ARM tracer's own requests (`compat_arch_ptrace`), which see
    /// the tracee as an ARM task: `PTRACE_GETREGS`/`SETREGS` (ARM's `struct
    /// pt_regs`: `r0`-`r15`, `cpsr`, `orig_r0`), `PEEKUSR`/`POKEUSR` (the
    /// same words, in a `struct user` of [`COMPAT_USER_SZ`] bytes),
    /// `PTRACE_GETVFPREGS`/`SETVFPREGS` (`struct user_vfp`: `d0`-`d31`,
    /// `fpscr`), `PTRACE_GET_THREAD_AREA` (`TPIDRURO`) and
    /// `PTRACE_SET_SYSCALL`; `None` for the others (the regsets are the
    /// generic requests', with this view). Its `PTRACE_GETFPREGS` is
    /// `EIO`, as arm64's.
    fn ptrace_arm(
        sh: &mut Shared,
        idx: usize,
        req: u64,
        addr: u64,
        data: u64,
        mem: &mut GuestMemory,
    ) -> Option<i64> {
        const PTRACE_GET_THREAD_AREA_ARM: u64 = 22;
        const PTRACE_SET_SYSCALL: u64 = 23;
        const PTRACE_GETVFPREGS: u64 = 27;
        const PTRACE_SETVFPREGS: u64 = 28;
        /// `PT_TEXT_ADDR`, `PT_DATA_ADDR`, `PT_TEXT_END_ADDR`.
        const PT_TEXT: [u64; 3] = [0x10000, 0x10004, 0x10008];
        let info = &mut sh.procs[idx].as_mut().unwrap().info;
        let tls = info.fs_base as u32;
        let t = info.ptrace.as_mut().unwrap();
        let put = |mem: &mut GuestMemory, bytes: &[u8]| {
            if mem.write(data, bytes).is_ok() {
                0
            } else {
                err(Errno::EFAULT)
            }
        };
        let done = |r: Result<(), i64>| r.err().unwrap_or(0);
        Some(match req {
            PTRACE_GETREGS => put(mem, &t.compat_regs()),
            PTRACE_SETREGS => {
                let Ok(b) = mem.read_vec(data, COMPAT_REGS_SIZE) else {
                    return Some(err(Errno::EFAULT));
                };
                done(t.set_compat_regs(0, &b))
            }
            PTRACE_PEEKUSER => {
                if addr & 3 != 0 {
                    return Some(err(Errno::EIO));
                }
                let v = if PT_TEXT.contains(&addr) {
                    // Where the program's code and data are: not kept.
                    0
                } else if addr < COMPAT_REGS_SIZE as u64 {
                    t.compat_reg(addr as usize / 4)
                } else if addr >= COMPAT_USER_SZ {
                    return Some(err(Errno::EIO));
                } else {
                    0
                };
                put(mem, &v.to_le_bytes())
            }
            PTRACE_POKEUSER => {
                if addr & 3 != 0 || addr >= COMPAT_USER_SZ {
                    return Some(err(Errno::EIO));
                }
                if addr >= COMPAT_REGS_SIZE as u64 {
                    return Some(0);
                }
                done(t.set_compat_regs(addr as usize / 4, &(data as u32).to_le_bytes()))
            }
            PTRACE_GETVFPREGS => put(mem, &t.vfp()),
            PTRACE_SETVFPREGS => {
                let Ok(b) = mem.read_vec(data, VFP_SIZE) else {
                    return Some(err(Errno::EFAULT));
                };
                t.set_vfp(&b);
                0
            }
            PTRACE_GET_THREAD_AREA_ARM => put(mem, &tls.to_le_bytes()),
            PTRACE_SET_SYSCALL => {
                // `syscallno`, an `int`.
                t.a64_nr = i64::from(data as i32) as u64;
                t.regs_dirty = true;
                0
            }
            PTRACE_GETFPREGS | PTRACE_SETFPREGS => err(Errno::EIO),
            _ => return None,
        })
    }

    fn tracee_state(sh: &mut Shared, idx: usize) -> &mut PtraceState {
        sh.procs[idx]
            .as_mut()
            .unwrap()
            .info
            .ptrace
            .as_mut()
            .unwrap()
    }

    /// Run `f` on tracee `idx`'s memory: `None` when another CPU has it now
    /// (the caller retries). The target's lock is only tried, as
    /// `process_vm_readv` does: memory is the outermost lock and the caller
    /// already holds its own.
    fn tracee_mem<R>(
        sh: &Shared,
        cx: &ServiceCtx,
        idx: usize,
        mem: &mut GuestMemory,
        f: impl FnOnce(&mut GuestMemory) -> R,
    ) -> Option<R> {
        let mm = sh.procs[idx].as_ref()?.info.mm;
        if mm == cx.cur.mm {
            return Some(f(mem));
        }
        let space = sh.spaces.get(mm)?;
        let Ok(mut other) = space.try_lock() else {
            return None;
        };
        Some(f(&mut other))
    }

    /// `PTRACE_ATTACH`/`PTRACE_SEIZE`.
    fn ptrace_attach(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        req: u64,
        pid: i32,
        addr: u64,
        data: u64,
    ) -> i64 {
        if req == PTRACE_SEIZE && (addr != 0 || data & !u64::from(O_MASK) != 0) {
            return if addr != 0 {
                err(Errno::EIO)
            } else {
                err(Errno::EINVAL)
            };
        }
        if pid == cx.cur.pid {
            return err(Errno::EPERM);
        }
        let Some(idx) = sh
            .procs
            .iter()
            .position(|s| s.as_ref().is_some_and(|p| p.info.pid == pid))
        else {
            return err(Errno::ESRCH);
        };
        let target = &sh.procs[idx].as_ref().unwrap().info;
        if target.tgid == cx.cur.tgid
            || matches!(target.run, RunState::Zombie(_))
            || target.tracer() != 0
            || !self.may_ptrace(cx, target)
        {
            return err(Errno::EPERM);
        }
        let me = cx.cur.pid;
        let ptracer_cap = self.ns_capable(cx, target.ns.user, CAP_SYS_PTRACE);
        let p = &mut sh.procs[idx].as_mut().unwrap().info;
        let mut t = p
            .ptrace
            .take()
            .unwrap_or_else(|| Box::new(PtraceState::new(0)));
        t.tracer = me;
        t.ptracer_cap = ptracer_cap;
        t.exit_reported = false;
        if req == PTRACE_SEIZE {
            t.seized = true;
            t.options = data as u32;
            // Seized in a job-control stop: it traps at once, reporting the
            // stop (`ptrace_attach` sets `JOBCTL_TRAP_STOP` and kicks it).
            if let RunState::Stopped(sig) = p.run {
                t.interrupt = true;
                t.group_stop = sig as u32;
                p.run = RunState::Running;
                p.parked = false;
            }
        }
        p.ptrace = Some(t);
        if req == PTRACE_ATTACH {
            let qs = QueuedSig {
                code: 0,
                errno: 0,
                pid: cx.cur.tgid,
                uid: cx.cur.creds.ruid,
                value: 0,
            };
            p.raise_with(u64::from(SIGSTOP), qs);
            p.parked = false;
        }
        0
    }

    /// Process syscalls check real credentials (PTRACE_MODE_REALCREDS).
    pub(super) fn may_ptrace(&self, cx: &ServiceCtx, target: &ProcInfo) -> bool {
        self.trace_access(cx, target, false)
    }

    /// procfs checks filesystem credentials (PTRACE_MODE_FSCREDS).
    pub(super) fn may_trace_proc(&self, cx: &ServiceCtx, target: &ProcInfo) -> bool {
        self.trace_access(cx, target, true)
    }

    fn trace_access(&self, cx: &ServiceCtx, target: &ProcInfo, fs: bool) -> bool {
        if cx.cur.tgid == target.tgid || self.ns_capable(cx, target.ns.user, CAP_SYS_PTRACE) {
            return true;
        }
        // Linux's commoncap check requires the target's permitted set
        // to be a subset in the *same* user namespace. In particular,
        // matching namespace-local uid 0 in two namespaces proves nothing.
        let (c, t) = (&cx.cur.creds, &target.creds);
        let (uid, gid, caps) = if fs {
            (c.fsuid, c.fsgid, cx.cur.caps.effective)
        } else {
            (c.ruid, c.rgid, cx.cur.caps.permitted)
        };
        cx.cur.ns.user == target.ns.user
            && target.caps.permitted & !caps == 0
            && target.dumpable == 1
            && [t.euid, t.suid, t.ruid].iter().all(|&u| u == uid)
            && [t.egid, t.sgid, t.rgid].iter().all(|&g| g == gid)
    }

    /// `SIGCONT` reached `p`: a seized tracee traps again
    /// (`ptrace_trap_notify`), at once if its tracer listens.
    pub(super) fn ptrace_trap_notify(p: &mut ProcInfo) {
        let Some(t) = p.ptrace.as_mut() else {
            return;
        };
        if t.tracer == 0 || !t.seized {
            return;
        }
        t.notify = true;
        if t.listening && p.run == RunState::Traced {
            Self::ptrace_wake_listener(p);
        } else {
            p.parked = false;
            p.kick.kick();
        }
    }

    /// A listening tracee goes on into the trap that is due, its stop
    /// otherwise left as `PTRACE_LISTEN` found it (still tracing syscalls,
    /// say).
    fn ptrace_wake_listener(p: &mut ProcInfo) {
        let t = p.ptrace.as_mut().unwrap();
        t.listening = false;
        let syscall_trace = t.syscall_trace;
        // (A `PTRACE_EVENT_STOP` is never inside a call whose number or
        // result the arch would say where to find.)
        Self::ptrace_resume(Arch::X86_64, p, 0, Resume::Cont);
        if let Some(t) = p.ptrace.as_mut() {
            t.syscall_trace = syscall_trace;
        }
    }

    /// Let tracee `p` go from its stop, passing `sig` on (0: none).
    fn ptrace_resume(arch: Arch, p: &mut ProcInfo, sig: u64, mode: Resume) {
        let Some(t) = p.ptrace.as_mut() else {
            return;
        };
        let Some(stop) = t.stop.take() else {
            return;
        };
        t.syscall_trace = mode == Resume::Syscall;
        // A step from user mode is one instruction; from a stop inside a
        // syscall it ends as the syscall returns (Linux reports a step over
        // a syscall at its exit).
        let step_in_syscall = mode == Resume::Step
            && stop.phase != Phase::User
            && matches!(
                stop.kind,
                StopKind::Entry | StopKind::Exit | StopKind::Seccomp
            );
        t.step = mode == Resume::Step && stop.phase == Phase::User;
        t.step_at_return = mode == Resume::Step && stop.phase != Phase::User && !step_in_syscall;
        match stop.phase {
            Phase::Before => {
                if matches!(stop.kind, StopKind::Entry | StopKind::Seccomp) {
                    t.sc_nr = Some(t.sys_nr(arch));
                    t.skip_ret = t.ret_reg(arch);
                }
                t.apply_gprs = t.regs_dirty;
            }
            Phase::Done => {
                t.sc_result = Some(t.ret_reg(arch) as i64);
                t.apply_gprs = t.regs_dirty;
                // A changed `orig_rax` (arm64's syscall number) is the call
                // it returns from: what the next stops show, and what a
                // restart runs (or -1: none).
                if t.regs_dirty {
                    t.sc_nr = Some(t.sys_nr(arch));
                }
            }
            Phase::User => {
                t.apply_user = t.regs_dirty;
                if t.regs_dirty
                    && let Some((_, compat)) = t.ret_nr
                {
                    t.ret_nr = Some((t.sys_nr(arch), compat));
                }
            }
        }
        if stop.phase != Phase::User && t.regs_dirty {
            let r = &t.regs;
            t.ret_regs = Some(match arch {
                Arch::X86_64 => [r[X86_RIP], r[X86_EFLAGS], r[X86_RCX], r[X86_R11]],
                // arm64 returns to the `pc` and `pstate` in `pt_regs` too.
                Arch::Aarch64 => [r[32], r[33], 0, 0],
            });
        }
        t.regs_dirty = false;
        let mut raise = None;
        if sig != 0 {
            match stop.kind {
                // The signal it stopped for, or the one the tracer swapped in.
                StopKind::Signal => {
                    let mut qs = siginfo_queued(&t.siginfo);
                    let signo = u64::from(u32::from_le_bytes(t.siginfo[0..4].try_into().unwrap()));
                    if signo != sig {
                        // A different signal: from the tracer, as `kill` would.
                        qs = QueuedSig {
                            code: 0,
                            errno: 0,
                            pid: t.tracer,
                            uid: 0,
                            value: 0,
                        };
                    }
                    t.inject = Some((sig, qs));
                }
                StopKind::Entry | StopKind::Exit => raise = Some(sig),
                // An event stop drops it, as Linux's does.
                _ => {}
            }
        }
        if mode == Resume::Detach {
            t.tracer = 0;
            t.options = 0;
            t.seized = false;
            t.syscall_trace = false;
            t.queued = None;
            t.interrupt = false;
            t.group_stop = 0;
            t.notify = false;
            t.listening = false;
        } else if let Some(q) = t.queued.take()
            && (q.kind != StopKind::Exit || mode == Resume::Syscall)
        {
            // Straight into the next stop (its tracer will wait for it next).
            t.stop = Some(q);
            return;
        }
        p.run = RunState::Running;
        p.parked = false;
        if let Some(sig) = raise {
            p.raise(sig);
        }
        if step_in_syscall {
            if matches!(stop.kind, StopKind::Entry | StopKind::Seccomp) {
                // The call runs first; the trap comes as it returns.
                if let Some(t) = p.ptrace.as_mut() {
                    t.step_at_exit = true;
                }
            } else {
                p.raise(u64::from(SIGTRAP));
            }
        }
    }

    /// `PTRACE_GETREGSET`/`PTRACE_SETREGSET` (`addr` = the note type, `data` = an
    /// iovec whose length is updated to what was transferred): a 32-bit one
    /// for a `compat` tracer. The regsets are those of the tracee's view
    /// (`task_user_regset_view`): the i386 ones while it runs 32-bit code
    /// (a `%cs` other than `__USER_CS`), whoever asks. On arm64 a 32-bit
    /// tracer has ARM's (`user_aarch32_view`: `NT_PRSTATUS` as ARM's
    /// `struct pt_regs`, `NT_ARM_VFP`), whoever it asks about, and so does a
    /// 64-bit one of an ARM tracee, with its TLS and syscall number too
    /// (`user_aarch32_ptrace_view`).
    #[allow(clippy::too_many_arguments)]
    fn ptrace_regset(
        &self,
        sh: &mut Shared,
        idx: usize,
        req: u64,
        note: u64,
        iov: u64,
        compat: bool,
        mem: &mut GuestMemory,
    ) -> i64 {
        let arch = self.arch;
        let iovec = if compat {
            mem.read_u32(iov)
                .and_then(|b| Ok((u64::from(b), u64::from(mem.read_u32(iov + 4)?))))
        } else {
            mem.read_u64(iov)
                .and_then(|b| Ok((b, mem.read_u64(iov + 8)?)))
        };
        let Ok((base, len)) = iovec else {
            return err(Errno::EFAULT);
        };
        let info = &mut sh.procs[idx].as_mut().unwrap().info;
        let fs_base = &mut info.fs_base;
        let t = info.ptrace.as_mut().unwrap();
        let view32 = arch == Arch::X86_64 && t.regs[X86_CS] != 0x33;
        let arm = arch == Arch::Aarch64 && (compat || t.aarch32);
        // The regset and the size of its unit, which the length must be a
        // multiple of.
        let (mut buf, unit): (Vec<u8>, usize) = match (note, arch) {
            // A 64-bit task's pointer-authentication regsets, where it has
            // keys (`EINVAL` where the CPU has none, as Linux says).
            (NT_ARM_PAC_MASK..=NT_ARM_PAC_ENABLED_KEYS, Arch::Aarch64) if !arm => {
                match t.pauth.as_ref().and_then(|k| regset(k, note)) {
                    Some(set) => set,
                    None => return err(Errno::EINVAL),
                }
            }
            (NT_PRSTATUS, _) if arm => (t.compat_regs(), 4),
            (NT_ARM_VFP, _) if arm => (t.vfp(), 4),
            (NT_ARM_TLS, _) if arm && !compat => ((*fs_base as u32).to_le_bytes().to_vec(), 4),
            (NT_ARM_SYSTEM_CALL, _) if compat => return err(Errno::EINVAL),
            (NT_PRFPREG, _) if arm => return err(Errno::EINVAL),
            (NT_PRSTATUS, Arch::X86_64) if view32 => (t.regs32(), 4),
            (NT_PRSTATUS, Arch::X86_64) => {
                let regs = t.regs[..27].iter().flat_map(|v| v.to_le_bytes()).collect();
                (regs, 8)
            }
            (NT_PRFPREG, Arch::X86_64) if view32 => (t.fsave(), 4),
            (NT_PRXFPREG, Arch::X86_64) if view32 => (fp_user(arch, &t.fp), 4),
            (NT_X86_XSTATE, Arch::X86_64) => (t.xstate(), 8),
            (NT_386_TLS, Arch::X86_64) if view32 => {
                let descs = (0..3u64).flat_map(|i| {
                    super::sys_misc::thread_area_get(&t.tls, 12 + i).unwrap_or([0; 16])
                });
                (descs.collect(), 16)
            }
            (NT_PRSTATUS, Arch::Aarch64) => {
                (t.regs.iter().flat_map(|v| v.to_le_bytes()).collect(), 1)
            }
            (NT_PRFPREG, Arch::X86_64) => (fp_user(arch, &t.fp), 8),
            (NT_PRFPREG, _) => (fp_user(arch, &t.fp), 1),
            (NT_ARM_SYSTEM_CALL, Arch::Aarch64) => ((t.a64_nr as i32).to_le_bytes().to_vec(), 1),
            _ => return err(Errno::EINVAL),
        };
        if !(len as usize).is_multiple_of(unit) {
            return err(Errno::EINVAL);
        }
        let n = (len as usize).min(buf.len());
        if req == PTRACE_GETREGSET {
            if mem.write(base, &buf[..n]).is_err() {
                return err(Errno::EFAULT);
            }
        } else {
            if mem.read(base, &mut buf[..n]).is_err() {
                return err(Errno::EFAULT);
            }
            let r = match (note, arch) {
                (NT_ARM_PAC_MASK..=NT_ARM_PAC_ENABLED_KEYS, _) => {
                    match t.pauth.map(|k| set_regset(k, note, &buf)) {
                        Some(Ok(keys)) => {
                            t.pauth = Some(keys);
                            t.apply_pauth = true;
                            Ok(())
                        }
                        Some(Err(e)) => Err(err(e)),
                        None => Err(err(Errno::EINVAL)),
                    }
                }
                (NT_PRSTATUS, _) if arm => t.set_compat_regs(0, &buf[..n]),
                (NT_ARM_VFP, _) => {
                    t.set_vfp(&buf[..n]);
                    Ok(())
                }
                (NT_ARM_TLS, _) => {
                    let v = u64::from(u32::from_le_bytes(buf[..4].try_into().unwrap()));
                    *fs_base = v;
                    t.set_tls = Some(v);
                    Ok(())
                }
                (NT_PRSTATUS, Arch::X86_64) if view32 => t.set_regs32(&buf[..n]),
                (NT_PRSTATUS, _) => t.putregs(arch, &buf[..n]),
                (NT_PRFPREG, _) if view32 => {
                    t.set_fsave(&buf[..n]);
                    Ok(())
                }
                (NT_PRFPREG | NT_PRXFPREG, _) => {
                    t.set_fp_user(arch, &buf[..n]);
                    Ok(())
                }
                (NT_X86_XSTATE, _) => t.set_xstate(&buf[..n]),
                (NT_386_TLS, _) => {
                    let mut tls = t.tls;
                    let set = buf[..n]
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .enumerate()
                        .try_for_each(|(i, d)| {
                            super::sys_misc::thread_area_set(&mut tls, 12 + i as u64, d)
                        });
                    set.map(|()| {
                        t.tls = tls;
                        t.apply_tls = true;
                    })
                }
                (NT_ARM_SYSTEM_CALL, _) if n == 4 => {
                    t.a64_nr = i64::from(i32::from_le_bytes(buf[..4].try_into().unwrap())) as u64;
                    t.regs_dirty = true;
                    Ok(())
                }
                _ => Ok(()),
            };
            if let Err(e) = r {
                return e;
            }
        }
        let wrote = if compat {
            mem.write(iov + 4, &(n as u32).to_le_bytes())
        } else {
            mem.write(iov + 8, &(n as u64).to_le_bytes())
        };
        if wrote.is_err() {
            return err(Errno::EFAULT);
        }
        0
    }

    /// `struct ptrace_syscall_info` for the stop `t` is in: an i386 call's
    /// is `AUDIT_ARCH_I386`, its arguments `%ebx`..`%ebp`.
    fn syscall_info(arch: Arch, t: &PtraceState) -> Vec<u8> {
        const AUDIT_ARCH_X86_64: u32 = 0xc000_003e;
        const AUDIT_ARCH_AARCH64: u32 = 0xc000_00b7;
        let r = &t.regs;
        let (audit, ip, sp, args) = match arch {
            Arch::X86_64 if t.compat => (
                AUDIT_ARCH_I386,
                r[X86_RIP],
                r[X86_RSP],
                [r[5], r[11], r[12], r[13], r[14], r[4]],
            ),
            Arch::X86_64 => (
                AUDIT_ARCH_X86_64,
                r[X86_RIP],
                r[X86_RSP],
                [r[14], r[13], r[12], r[7], r[9], r[8]],
            ),
            // `syscall_get_arguments`: the first is `orig_x0`; an ARM
            // task's are its 32-bit registers.
            Arch::Aarch64 if t.aarch32 => (
                AUDIT_ARCH_ARM,
                r[32],
                r[13],
                [t.orig_x0, r[1], r[2], r[3], r[4], r[5]].map(|v| v & 0xffff_ffff),
            ),
            Arch::Aarch64 => (
                AUDIT_ARCH_AARCH64,
                r[32],
                r[31],
                [t.orig_x0, r[1], r[2], r[3], r[4], r[5]],
            ),
        };
        let mut info = vec![0u8; 88];
        info[4..8].copy_from_slice(&audit.to_le_bytes());
        info[8..16].copy_from_slice(&ip.to_le_bytes());
        info[16..24].copy_from_slice(&sp.to_le_bytes());
        let kind = t.stop.map(|s| s.kind);
        let put_call = |info: &mut Vec<u8>| {
            info[24..32].copy_from_slice(&t.sys_nr(arch).to_le_bytes());
            for (i, a) in args.iter().enumerate() {
                info[32 + i * 8..40 + i * 8].copy_from_slice(&a.to_le_bytes());
            }
        };
        let size = match kind {
            Some(StopKind::Entry) => {
                info[0] = 1;
                put_call(&mut info);
                80
            }
            Some(StopKind::Exit) => {
                info[0] = 2;
                // `syscall_get_error`: an i386 call's error is its `%eax`,
                // sign-extended.
                let ret = t.ret_reg(arch);
                let error = if t.compat || t.aarch32 {
                    i64::from(ret as i32)
                } else {
                    ret as i64
                };
                let is_error = (-4095..0).contains(&error);
                let rval = if is_error { error } else { ret as i64 };
                info[24..32].copy_from_slice(&rval.to_le_bytes());
                info[32] = u8::from(is_error);
                33
            }
            Some(StopKind::Seccomp) => {
                info[0] = 3;
                put_call(&mut info);
                info[80..84].copy_from_slice(&(t.event_msg as u32).to_le_bytes());
                84
            }
            _ => 24,
        };
        info.truncate(size);
        info
    }

    // ---- the tracee's side ----------------------------------------------

    /// Stop the current task for its tracer: snapshot its registers, take it
    /// off the CPU ([`RunState::Traced`]) and tell the tracer. Must be called
    /// without `sh` held.
    #[allow(clippy::too_many_arguments)]
    fn ptrace_stop(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        kind: StopKind,
        sig: u32,
        event: u32,
        phase: Phase,
        ret: Option<u64>,
    ) {
        let arch = self.arch;
        let fs_base = cx.cur.fs_base;
        let Some(t) = cx.cur.ptrace.as_mut() else {
            return;
        };
        let mut regs = snapshot(arch, vcpu, phase, fs_base);
        // In user mode no call is in progress, but for a stop at the end of
        // an `execve` (in the new image), which is still in it.
        let ret_nr = t.ret_nr;
        let nr = if phase == Phase::User {
            ret_nr.map_or(u64::MAX, |(nr, _)| nr)
        } else {
            t.sc_nr.unwrap_or_else(|| vcpu.syscall_nr())
        };
        if arch == Arch::X86_64 {
            regs[X86_ORIG_RAX] = nr;
        }
        if let Some(v) = ret {
            match arch {
                Arch::X86_64 => regs[X86_RAX] = v,
                Arch::Aarch64 => regs[0] = v,
            }
        }
        t.regs = regs;
        t.a64_nr = nr;
        t.regs_dirty = false;
        t.apply_fp = false;
        t.compat = arch == Arch::X86_64
            && match ret_nr {
                Some((_, ia32)) => ia32,
                None => phase != Phase::User && vcpu.syscall_ia32(),
            };
        if arch == Arch::X86_64 {
            t.tls = std::array::from_fn(|i| vcpu.tls_desc(i));
            t.apply_tls = false;
        }
        t.aarch32 = arch == Arch::Aarch64 && vcpu.aarch32();
        // (Keys the tracer set at an earlier stop and the task hasn't run
        // with yet are still the ones to show.)
        if !t.apply_pauth {
            t.pauth = super::pauth::linux_keys(vcpu);
        }
        t.fp = vcpu.fp_state();
        // A return the tracer redirected at an earlier stop of this call
        // shows as it will happen.
        if phase != Phase::User
            && let Some([rip, flags, rcx, r11]) = t.ret_regs
        {
            if arch == Arch::X86_64 {
                t.regs[X86_RIP] = rip;
                t.regs[X86_EFLAGS] = flags;
                t.regs[X86_RCX] = rcx;
                t.regs[X86_R11] = r11;
            } else {
                t.regs[32] = rip;
                t.regs[33] = flags;
            }
        }
        t.stop = Some(Stop {
            kind,
            sig,
            event,
            phase,
            reported: false,
        });
        cx.cur.run = RunState::Traced;
        cx.cur.parked = false;
        let tracer = t.tracer;
        let mut sh = self.shared.lock().unwrap();
        Self::notify_tracer(&mut sh, &cx.cur, tracer, CLD_TRAPPED, sig as i32);
    }

    /// A synchronous fault in a tracee (`SIGSEGV`, `SIGILL`, a breakpoint, a
    /// finished single step…): it stops for its tracer before anything is
    /// delivered, as Linux's signal-delivery stop. `Some` is how the exit
    /// ends (stopped); `None` lets the fault be delivered as usual — untraced,
    /// or the tracer passed this very signal back (the instruction ran again
    /// and faulted again: now it is delivered, to a handler or fatally).
    pub(super) fn ptrace_fault(
        &self,
        cx: &mut ServiceCtx,
        fault: &super::signal::Fault,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<Serviced> {
        // A Darwin task's fault is an exception first: told to the
        // handler its thread or task has for it, if any.
        #[cfg(feature = "darwin")]
        if cx.cur.darwin.is_some()
            && let Some(s) = self.darwin_exception(cx, fault, vcpu, mem)
        {
            return Some(s);
        }
        let t = cx.cur.ptrace.as_ref()?;
        if t.tracer == 0 {
            return None;
        }
        // Killed while stopped (`PTRACE_KILL`, `kill -9`): the instruction
        // faults again on the way out, but the kill comes first.
        if cx.cur.pending & (1 << (SIGKILL - 1)) != 0 {
            self.die_of_signal(cx, SIGKILL as u32, mem);
            return Some(Serviced::Ended);
        }
        let t = cx.cur.ptrace.as_mut()?;
        if let Some((sig, _)) = t.inject
            && sig == fault.sig
        {
            t.inject = None;
            return None;
        }
        let mut si = [0u8; 128];
        si[0..4].copy_from_slice(&(fault.sig as i32).to_le_bytes());
        si[8..12].copy_from_slice(&(fault.code as i32).to_le_bytes());
        si[16..24].copy_from_slice(&fault.addr.to_le_bytes());
        t.siginfo = si;
        self.ptrace_stop(
            cx,
            vcpu,
            StopKind::Signal,
            fault.sig as u32,
            0,
            Phase::User,
            None,
        );
        Some(Serviced::Blocked)
    }

    /// Tell `tracer` that `tracee` changed state: `SIGCHLD` with the given
    /// `si_code`/status, and a wake-up for its `wait`.
    pub(super) fn notify_tracer(
        sh: &mut Shared,
        tracee: &ProcInfo,
        tracer: i32,
        code: i32,
        status: i32,
    ) {
        let qs = QueuedSig {
            code,
            errno: 0,
            pid: tracee.tgid,
            uid: tracee.creds.ruid,
            value: u64::from(status as u32),
        };
        for slot in sh.procs.iter_mut().flatten() {
            if slot.info.pid == tracer {
                slot.info.raise_with(SIGCHLD, qs);
                slot.info.parked = false;
            }
        }
    }

    /// A traced task's next pending signal (all but `SIGKILL` stop for the
    /// tracer first), dequeued, with its info recorded for `GETSIGINFO`.
    fn ptrace_take_signal(cx: &mut ServiceCtx) -> Option<u64> {
        let t = cx.cur.ptrace.as_ref()?;
        if t.tracer == 0 || t.inject.is_some() || cx.cur.pending & (1 << (SIGKILL - 1)) != 0 {
            return None;
        }
        let deliverable = cx.cur.pending & !cx.cur.blocked;
        if deliverable == 0 {
            return None;
        }
        let sig = u64::from(deliverable.trailing_zeros()) + 1;
        cx.cur.pending &= !(1 << (sig - 1));
        let (info, more) = cx.cur.take_siginfo(sig);
        if more {
            cx.cur.pending |= 1 << (sig - 1);
        }
        let t = cx.cur.ptrace.as_mut()?;
        t.siginfo = siginfo_bytes(sig, info);
        if super::signal::is_stop_signal(sig) {
            t.stop_dequeued = true;
        }
        Some(sig)
    }

    /// Signal delivery for a tracee, from [`Kernel::deliver_pending_signals`]:
    /// a signal the tracer passed on is delivered here (returned, with its
    /// info posted, for the caller to act on); otherwise the next pending one
    /// stops the task for the tracer. `Err(())` means it stopped.
    pub(super) fn ptrace_signal_delivery(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
    ) -> Result<Option<u64>, ()> {
        let Some(t) = cx.cur.ptrace.as_mut() else {
            return Ok(None);
        };
        if let Some((sig, qs)) = t.inject.take() {
            if cx.cur.blocked & (1 << (sig - 1)) != 0 {
                // Blocked now: it waits like any other.
                cx.cur.raise_with(sig, qs);
                return Ok(None);
            }
            cx.cur.post_siginfo(sig, qs);
            return Ok(Some(sig));
        }
        let Some(sig) = Self::ptrace_take_signal(cx) else {
            return Ok(None);
        };
        // Still in the syscall (it blocked, or restarts): resuming re-traps it.
        let phase = if cx.block || cx.restart_syscall {
            Phase::Before
        } else {
            Phase::User
        };
        self.ptrace_stop(cx, vcpu, StopKind::Signal, sig as u32, 0, phase, None);
        // On the way to user mode, delivery goes on from here once resumed:
        // the signal the tracer passes on, then the others pending.
        cx.cur.signal_resume = phase == Phase::User;
        Err(())
    }

    /// The traced part of a syscall's start. `Err(flow)` ends the step there
    /// (a stop, a death, an injected signal's handler); otherwise the syscall
    /// number to use instead of the vcpu's, and the result if the call needn't
    /// (or mustn't again) run.
    pub(super) fn ptrace_syscall_enter(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<(Option<u64>, Option<i64>), Serviced> {
        let arch = self.arch;
        // Killed while stopped: die now.
        if cx.cur.pending & (1 << (SIGKILL - 1)) != 0 {
            self.die_of_signal(cx, SIGKILL as u32, mem);
            return Err(Serviced::Ended);
        }
        let Some(t) = cx.cur.ptrace.as_mut() else {
            return Ok((None, None));
        };
        // arm64's `orig_x0`: `x0` as the call was made, before a tracer
        // changes it at a stop in the call (not yet in the vcpu).
        if arch == Arch::Aarch64 && !t.sc_entered && t.sc_result.is_none() {
            t.orig_x0 = vcpu.reg(0);
        }
        if std::mem::take(&mut t.apply_gprs) {
            let regs = t.regs;
            apply_in_syscall(arch, vcpu, &regs);
        }
        t.put_tls(vcpu);
        // A signal the tracer passed on, before the call starts: delivered now,
        // and the call made again after its handler.
        if t.sc_result.is_none() && t.inject.is_some() {
            cx.restart_syscall = true;
            let delivered = self.deliver_pending_signals(cx, vcpu, mem);
            if matches!(cx.cur.run, RunState::Zombie(_)) {
                return Err(Serviced::Ended);
            }
            if delivered {
                if let Some(t) = cx.cur.ptrace.as_mut() {
                    t.end_syscall();
                }
                if mem.take_tlb_dirty() {
                    vcpu.flush_tlb();
                }
                return Err(Serviced::Resume);
            }
            if cx.cur.run != RunState::Running {
                cx.block = true;
                return Err(Serviced::Blocked);
            }
            cx.restart_syscall = false;
        }
        let t = cx.cur.ptrace.as_mut().unwrap();
        if t.trap_due() {
            let sig = t.take_trap();
            self.ptrace_stop(
                cx,
                vcpu,
                StopKind::Event,
                sig,
                EVENT_STOP,
                Phase::Before,
                None,
            );
            cx.block = true;
            return Err(Serviced::Blocked);
        }
        let t = cx.cur.ptrace.as_mut().unwrap();
        if let Some(r) = t.sc_result {
            return Ok((t.sc_nr, Some(r)));
        }
        if !t.sc_entered {
            t.sc_entered = true;
            if t.tracer != 0 && t.syscall_trace {
                let sig = t.sig_status(SIGTRAP);
                let ret = (arch == Arch::X86_64).then_some(ENOSYS);
                self.ptrace_stop(cx, vcpu, StopKind::Entry, sig, 0, Phase::Before, ret);
                cx.block = true;
                return Err(Serviced::Blocked);
            }
        }
        let t = cx.cur.ptrace.as_mut().unwrap();
        let nr = t.sc_nr.unwrap_or_else(|| vcpu.syscall_nr());
        // PTRACE_O_TRACEEXIT: the exit is reported before it happens.
        let nr = if vcpu.syscall_ia32() {
            crate::abi::arch::i386::entry(nr & 0xffff_ffff)
                .nr64()
                .unwrap_or(u64::MAX)
        } else {
            nr
        };
        let sys = crate::abi::arch::decode(arch, nr);
        if t.tracer != 0
            && t.options & O_TRACEEXIT != 0
            && !t.exit_event_done
            && matches!(
                sys,
                crate::abi::arch::Sysno::Exit | crate::abi::arch::Sysno::ExitGroup
            )
        {
            t.exit_event_done = true;
            t.event_msg = (vcpu.syscall_args()[0] & 0xff) << 8;
            self.ptrace_stop(
                cx,
                vcpu,
                StopKind::Event,
                SIGTRAP,
                EVENT_EXIT,
                Phase::Before,
                None,
            );
            cx.block = true;
            return Err(Serviced::Blocked);
        }
        let t = cx.cur.ptrace.as_ref().unwrap();
        if t.sc_nr.is_some_and(|n| n as u32 == u32::MAX) {
            // The tracer skipped it (the number is an `int`, so a 32-bit
            // tracer's `orig_eax` of -1 does too).
            return Ok((t.sc_nr, Some(t.skip_ret as i64)));
        }
        Ok((t.sc_nr, None))
    }

    /// Whether the seccomp filters still have to run for this call.
    pub(super) fn ptrace_seccomp_pending(cx: &ServiceCtx) -> bool {
        !cx.cur.ptrace.as_ref().is_some_and(|t| t.sc_seccomp_done)
    }

    /// seccomp's `SECCOMP_RET_TRACE` with `data`: with a tracer that asked
    /// for it (`PTRACE_O_TRACESECCOMP`), the call stops for it (the caller
    /// sees [`Kernel::ptrace_seccomp_stop`] and lets the call proceed once
    /// resumed); without one it fails with `ENOSYS`, as on Linux.
    pub(super) fn seccomp_ret_trace(cx: &mut ServiceCtx, data: u32) -> Option<i64> {
        match cx.cur.ptrace.as_mut() {
            Some(t) if t.tracer != 0 && t.options & O_TRACESECCOMP != 0 => {
                t.seccomp_trace = Some(data);
                None
            }
            _ => Some(err(Errno::ENOSYS)),
        }
    }

    /// Stop for a seccomp `RET_TRACE` the filters just asked for, if any.
    pub(super) fn ptrace_seccomp_stop(&self, cx: &mut ServiceCtx, vcpu: &mut dyn Vcpu) -> bool {
        let Some(t) = cx.cur.ptrace.as_mut() else {
            return false;
        };
        let Some(data) = t.seccomp_trace.take() else {
            return false;
        };
        t.sc_seccomp_done = true;
        t.event_msg = u64::from(data);
        let ret = (self.arch == Arch::X86_64).then_some(ENOSYS);
        self.ptrace_stop(
            cx,
            vcpu,
            StopKind::Seccomp,
            SIGTRAP,
            EVENT_SECCOMP,
            Phase::Before,
            ret,
        );
        cx.block = true;
        true
    }

    /// The traced part of a syscall's end, once its result `ret` is known and
    /// before it's written back: events, the exit stop and signal stops, each
    /// a stop the call is re-trapped from. `Some(flow)` ends the step there;
    /// otherwise `ret` is what to write back (the tracer may have changed it).
    pub(super) fn ptrace_syscall_exit(
        &self,
        cx: &mut ServiceCtx,
        ret: &mut i64,
        vcpu: &mut dyn Vcpu,
    ) -> Option<Serviced> {
        let t = cx.cur.ptrace.as_mut()?;
        if cx.exec_ok {
            // A new image (or `rt_sigreturn`'s restored context): the vcpu is
            // in user mode now, so these stops just resume it.
            let execed = t.execed.take();
            t.end_syscall();
            t.ret_regs = None;
            // `orig_rax` at the stops in the new image: the call made; after
            // `rt_sigreturn`, -1 (`restore_sigcontext`).
            t.ret_nr = execed.map(|_| {
                // (An i386 or ARM call's number is its own table's.)
                let nr = match (self.arch, cx.cur.last_syscall.0) {
                    (Arch::X86_64, EXECVEAT) if cx.ia32 => 358,
                    (Arch::Aarch64, A64_EXECVEAT) if cx.arm32 => 387,
                    _ if cx.ia32 || cx.arm32 => 11,
                    (_, nr) => nr,
                };
                (nr, cx.ia32 || cx.arm32)
            });
            let traced = t.tracer != 0;
            let exit_stop = traced && t.syscall_trace;
            let (options, seized) = (t.options, t.seized);
            let exit = Stop {
                kind: StopKind::Exit,
                sig: t.sig_status(SIGTRAP),
                event: 0,
                phase: Phase::User,
                reported: false,
            };
            match execed {
                Some(old) if traced && options & O_TRACEEXEC != 0 => {
                    t.event_msg = old as u64;
                    if exit_stop {
                        t.queued = Some(exit);
                    }
                    self.ptrace_stop(
                        cx,
                        vcpu,
                        StopKind::Event,
                        SIGTRAP,
                        EVENT_EXEC,
                        Phase::User,
                        Some(0),
                    );
                }
                Some(_) if traced => {
                    if !seized {
                        // The old-style exec trap: a plain SIGTRAP.
                        let qs = QueuedSig {
                            code: 0,
                            errno: 0,
                            pid: cx.cur.tgid,
                            uid: cx.cur.creds.ruid,
                            value: 0,
                        };
                        cx.cur.raise_with(u64::from(SIGTRAP), qs);
                    }
                    if exit_stop {
                        self.ptrace_stop(
                            cx,
                            vcpu,
                            StopKind::Exit,
                            exit.sig,
                            0,
                            Phase::User,
                            Some(0),
                        );
                    }
                }
                _ if exit_stop => {
                    self.ptrace_stop(cx, vcpu, StopKind::Exit, exit.sig, 0, Phase::User, None);
                }
                _ => {}
            }
            if cx.cur.run == RunState::Traced {
                // Back in user mode, it takes its signals (the old-style
                // exec SIGTRAP) as soon as it's resumed.
                cx.cur.signal_resume = true;
                return Some(Serviced::Resume);
            }
            Self::ptrace_forget_if_idle(cx);
            return None;
        }
        if cx.restart_syscall {
            // It will run again from the start.
            t.end_syscall();
            t.ret_regs = None;
            return None;
        }
        t.sc_result = Some(*ret);
        let traced = t.tracer != 0;
        if let Some((event, child)) = t.pending_event.take()
            && traced
        {
            t.event_msg = child;
            self.ptrace_stop(
                cx,
                vcpu,
                StopKind::Event,
                SIGTRAP,
                event,
                Phase::Done,
                Some(*ret as u64),
            );
            cx.block = true;
            return Some(Serviced::Blocked);
        }
        let t = cx.cur.ptrace.as_mut().unwrap();
        // Single-stepped from its entry stop: the step ends here, the call
        // done (its trap is the signal stop just below).
        if std::mem::take(&mut t.step_at_exit) && traced {
            cx.cur.raise(u64::from(SIGTRAP));
        }
        let t = cx.cur.ptrace.as_mut().unwrap();
        if !std::mem::replace(&mut t.sc_exit_done, true) && traced && t.syscall_trace {
            let sig = t.sig_status(SIGTRAP);
            self.ptrace_stop(
                cx,
                vcpu,
                StopKind::Exit,
                sig,
                0,
                Phase::Done,
                Some(*ret as u64),
            );
            cx.block = true;
            return Some(Serviced::Blocked);
        }
        // (arm64 prepares the call's restart before it looks for a signal,
        // in user-mode registers: its signal stops come once the result is
        // in, from `deliver_pending_signals`.)
        if self.arch == Arch::X86_64
            && let Some(sig) = Self::ptrace_take_signal(cx)
        {
            self.ptrace_stop(
                cx,
                vcpu,
                StopKind::Signal,
                sig as u32,
                0,
                Phase::Done,
                Some(*ret as u64),
            );
            cx.block = true;
            return Some(Serviced::Blocked);
        }
        let t = cx.cur.ptrace.as_mut().unwrap();
        *ret = t.sc_result.take().unwrap_or(*ret);
        let nr = t.sc_nr.unwrap_or_else(|| vcpu.syscall_nr());
        let compat = match self.arch {
            Arch::X86_64 => vcpu.syscall_ia32(),
            Arch::Aarch64 => vcpu.syscall_aarch32(),
        };
        t.ret_nr = Some((nr, compat));
        t.end_syscall();
        Self::ptrace_forget_if_idle(cx);
        None
    }

    /// A traced call `sys` that would block, with a signal pending that
    /// it may take: Linux's sleep ends for any signal a tracer is to see
    /// (`sig_ignored` is never true of a traced task's), and the call
    /// returns its `-ERESTART*` to the exit and signal-delivery stops, the
    /// restart decided only as the signal is delivered (see
    /// [`Kernel::syscall_restart`]). Whether it ends so (`cx.block` then
    /// cleared). Not a wait that only a fatal signal ends, and not a timed
    /// one Linux would resume through `restart_syscall` (`nanosleep`, a
    /// `poll` with a timeout): those stop for the signal still in the call,
    /// and go on with the time that's left — but for an arm64 `nanosleep`,
    /// which ends itself so ([`Kernel::ptrace_sleep_interrupted`]).
    #[allow(clippy::unused_self)]
    pub(super) fn ptrace_interrupted(
        &self,
        cx: &mut ServiceCtx,
        sys: crate::abi::arch::Sysno,
    ) -> bool {
        if cx.cur.ptrace.as_ref().is_none_or(|t| t.tracer == 0)
            || cx.cur.seccomp.killable_wait()
            || cx.cur.pending & !cx.cur.blocked == 0
        {
            return false;
        }
        let timed = cx.cur.wake_deadline.is_some() || cx.cur.cpu_sleep.is_some();
        if timed
            && super::signal::interrupted_code(sys, cx.restartable)
                == -super::signal::ERESTARTNOHAND
        {
            return false;
        }
        cx.block = false;
        // A seccomp notification being waited on is dropped: a restart makes
        // a fresh one.
        super::seccomp::abandon(&mut cx.cur.seccomp);
        true
    }

    /// A traced task's `nanosleep` with a signal pending that ends it, on
    /// arm64: with `-ERESTART_RESTARTBLOCK`, for `restart_syscall` to go on
    /// with (on x86 the sleep is still stopped inside the call; see
    /// [`Kernel::ptrace_interrupted`]).
    pub(super) fn ptrace_sleep_interrupted(&self, cx: &ServiceCtx) -> bool {
        self.arch == Arch::Aarch64
            && cx.cur.ptrace.as_ref().is_some_and(|t| t.tracer != 0)
            && !cx.cur.seccomp.killable_wait()
            && cx.cur.pending & !cx.cur.blocked != 0
    }

    /// Drop the ptrace state of a task no longer traced and with nothing left
    /// in progress.
    pub(super) fn ptrace_forget_if_idle(cx: &mut ServiceCtx) {
        if cx.cur.ptrace.as_ref().is_some_and(|t| t.idle()) {
            cx.cur.ptrace = None;
        }
    }

    /// A traced task takes stop signal `sig` (`do_signal_stop`): it stops for
    /// its tracer instead (`do_jobctl_trap`) — `PTRACE_EVENT_STOP` if
    /// seized, a stop reported as `sig` otherwise — where it is: in a call
    /// still to run (`Before`) or in user mode. A stop signal its tracer
    /// passed on after a `SIGCONT` came does nothing (`JOBCTL_STOP_DEQUEUED`
    /// cleared): `Some(false)`. `None` if it isn't traced.
    pub(super) fn ptrace_group_stop(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        sig: u64,
    ) -> Option<bool> {
        let t = cx.cur.ptrace.as_mut()?;
        if t.tracer == 0 {
            return None;
        }
        if !std::mem::take(&mut t.stop_dequeued) {
            return Some(false);
        }
        let (kind, event) = if t.seized {
            (StopKind::Event, EVENT_STOP)
        } else {
            (StopKind::Group, 0)
        };
        let phase = if cx.block || cx.restart_syscall {
            Phase::Before
        } else {
            Phase::User
        };
        self.ptrace_stop(cx, vcpu, kind, sig as u32, event, phase, None);
        cx.cur.signal_resume = phase == Phase::User;
        Some(true)
    }

    /// A stop at a preemption point (`PTRACE_INTERRUPT` of a task computing in
    /// user mode). Whether it stopped.
    pub(super) fn ptrace_interrupt_user(&self, cx: &mut ServiceCtx, vcpu: &mut dyn Vcpu) -> bool {
        let Some(t) = cx.cur.ptrace.as_mut() else {
            return false;
        };
        if !t.trap_due() {
            return false;
        }
        let sig = t.take_trap();
        self.ptrace_stop(
            cx,
            vcpu,
            StopKind::Event,
            sig,
            EVENT_STOP,
            Phase::User,
            None,
        );
        // Signals pending are delivered once resumed, before user code (the
        // trap is taken in `get_signal`, which goes on dequeuing).
        cx.cur.signal_resume = true;
        true
    }

    /// Whether the task has something for the tracer at a preemption point
    /// (or, continued out of a stop in signal delivery, a restart still to
    /// decide).
    pub(super) fn ptrace_wants_boundary(p: &ProcInfo) -> bool {
        p.ptrace
            .as_ref()
            .is_some_and(|t| t.trap_due() || t.inject.is_some() || t.restart.is_some())
    }

    /// Ptrace state for a new task made by `parent` (traced) with `flags`:
    /// whether the tracer gets an event for it (and which), and the child's
    /// own state if it starts traced. `child_vcpu` is the child's vcpu, for
    /// its first stop's registers.
    pub(super) fn ptrace_clone(
        &self,
        sh: &mut Shared,
        parent: &mut ProcInfo,
        child: &mut ProcInfo,
        flags: u64,
        exit_signal: u64,
        child_vcpu: &mut dyn Vcpu,
    ) {
        child.ptrace = None;
        let Some(t) = parent.ptrace.as_mut() else {
            return;
        };
        if t.tracer == 0 || flags & super::CLONE_UNTRACED != 0 {
            return;
        }
        let event = if flags & super::CLONE_VFORK != 0 {
            EVENT_VFORK
        } else if exit_signal != SIGCHLD {
            EVENT_CLONE
        } else {
            EVENT_FORK
        };
        let enabled = t.options & (1 << event) != 0;
        if !enabled && flags & super::CLONE_PTRACE == 0 {
            return;
        }
        if enabled {
            t.pending_event = Some((event, child.pid as u64));
        }
        // The child starts traced, in a stop: `SIGSTOP` for an old-style
        // tracer, `PTRACE_EVENT_STOP` for a seizing one.
        let mut c = PtraceState::new(t.tracer);
        c.ptracer_cap = t.ptracer_cap;
        c.options = t.options;
        c.seized = t.seized;
        let (sig, event, kind) = if c.seized {
            (SIGTRAP, EVENT_STOP, StopKind::Event)
        } else {
            (SIGSTOP, 0, StopKind::Signal)
        };
        c.regs = snapshot(self.arch, child_vcpu, Phase::User, child.fs_base);
        c.a64_nr = u64::MAX;
        c.aarch32 = self.arch == Arch::Aarch64 && child_vcpu.aarch32();
        c.orig_x0 = t.orig_x0;
        if kind == StopKind::Signal {
            let qs = QueuedSig {
                code: 0,
                errno: 0,
                pid: parent.tgid,
                uid: parent.creds.ruid,
                value: 0,
            };
            c.siginfo = siginfo_bytes(u64::from(SIGSTOP), Some(qs));
        }
        c.stop = Some(Stop {
            kind,
            sig,
            event,
            phase: Phase::User,
            reported: false,
        });
        let tracer = c.tracer;
        child.ptrace = Some(Box::new(c));
        child.run = RunState::Traced;
        Self::notify_tracer(sh, child, tracer, CLD_TRAPPED, sig as i32);
    }

    /// For tracer `cur`'s `wait`: whether it traces any task `matches`
    /// accepts, and the first event of one waiting to be reported (a stop,
    /// or the exit of a task that isn't its own child).
    pub(super) fn ptrace_wait_scan(
        sh: &Shared,
        cur: i32,
        matches: impl Fn(&ProcInfo) -> bool,
    ) -> (bool, Option<TraceReport>) {
        let mut any = false;
        for p in sh.procs.iter().flatten().map(|p| &p.info) {
            let Some(t) = p.ptrace.as_ref() else {
                continue;
            };
            if t.tracer != cur || !matches(p) {
                continue;
            }
            any = true;
            match p.run {
                RunState::Traced => {
                    if let Some(s) = t.stop.filter(|s| !s.reported) {
                        return (true, Some(TraceReport::Stop(p.pid, s.status())));
                    }
                }
                RunState::Zombie(cause)
                    if !p.in_flight && !t.exit_reported && (p.ppid != cur || p.is_thread) =>
                {
                    return (true, Some(TraceReport::Exit(p.pid, cause)));
                }
                _ => {}
            }
        }
        (any, None)
    }

    /// The tracer's `wait` reported `r`: a stop isn't reported twice; an exit
    /// detaches the task, which its parent may now reap.
    pub(super) fn ptrace_consume(&self, sh: &mut Shared, cx: &ServiceCtx, r: &TraceReport) {
        let mut ppid = None;
        match *r {
            TraceReport::Stop(pid, _) => {
                for p in sh.procs.iter_mut().flatten() {
                    if p.info.pid == pid
                        && let Some(s) = p.info.ptrace.as_mut().and_then(|t| t.stop.as_mut())
                    {
                        s.reported = true;
                    }
                }
            }
            TraceReport::Exit(pid, _) => {
                for p in sh.procs.iter_mut().flatten() {
                    if p.info.pid == pid
                        && let Some(t) = p.info.ptrace.as_mut()
                    {
                        t.exit_reported = true;
                        t.tracer = 0;
                        ppid = Some(pid);
                    }
                }
            }
        }
        if let Some(pid) = ppid {
            self.notify_parent_of_exit(sh, pid);
            sh.reap_unwaited_zombies(cx);
        }
    }

    /// Zombie `pid`'s tracer is done with it: now its parent gets the exit
    /// signal it was held back from (see `exit_task`), and may reap it.
    fn notify_parent_of_exit(&self, sh: &mut Shared, pid: i32) {
        let Some(z) = sh.procs.iter().flatten().find(|p| p.info.pid == pid) else {
            return;
        };
        let (ppid, sig) = (
            z.info.ppid,
            if z.info.is_thread {
                0
            } else {
                u64::from(z.info.exit_signal)
            },
        );
        let (code, status) = match z.info.run {
            RunState::Zombie(super::ExitCause::Exited(c)) => (1, c & 0xff),
            RunState::Zombie(super::ExitCause::Signaled(s)) => (2, s),
            _ => return,
        };
        let qs = QueuedSig {
            code,
            errno: 0,
            pid: z.info.tgid,
            uid: z.info.creds.ruid,
            value: u64::from(status as u32),
        };
        for p in sh.procs.iter_mut().flatten() {
            if p.info.pid == ppid {
                if (1..=64).contains(&sig) {
                    let qs = self.seen_by(p.info.ns.pid, qs);
                    p.info.raise_with(sig, qs);
                }
                p.info.parked = false;
            }
        }
    }

    /// Tracer `me` is exiting: its tracees are detached (and resumed), or with
    /// `PTRACE_O_EXITKILL` killed; the parents of those already dead hear of
    /// it now.
    pub(super) fn ptrace_tracer_exit(&self, sh: &mut Shared, me: i32) {
        let arch = self.arch;
        let mut parents = Vec::new();
        for p in sh.procs.iter_mut().flatten() {
            let info = &mut p.info;
            let Some(t) = info.ptrace.as_mut() else {
                continue;
            };
            if t.tracer != me {
                continue;
            }
            let kill = t.options & O_EXITKILL != 0;
            t.tracer = 0;
            t.options = 0;
            t.seized = false;
            t.syscall_trace = false;
            t.interrupt = false;
            t.group_stop = 0;
            t.notify = false;
            t.listening = false;
            t.queued = None;
            if let Some(stop) = t.stop.take() {
                // Let it go as a plain resume would.
                match stop.phase {
                    Phase::Before => {
                        if matches!(stop.kind, StopKind::Entry | StopKind::Seccomp) {
                            t.sc_nr = None;
                        }
                    }
                    Phase::Done => t.sc_result = Some(t.ret_reg(arch) as i64),
                    Phase::User => {}
                }
            }
            if info.run == RunState::Traced {
                info.run = RunState::Running;
                info.parked = false;
            }
            if matches!(info.run, RunState::Zombie(_)) {
                // (Its parent was told already if that's the tracer itself.)
                if info.ppid != me {
                    parents.push(info.pid);
                }
            } else if kill {
                info.raise(SIGKILL);
                info.parked = false;
            }
        }
        for pid in parents {
            self.notify_parent_of_exit(sh, pid);
        }
    }
}
