//! Signal handling: per-process handler tables, masks, `kill`/`tgkill`
//! delivery, the DEFAULT dispositions, and — for *synchronous* (fault) signals —
//! full custom-handler invocation.
//!
//! A `SIGSEGV`/`SIGILL`/`SIGBUS` raised by the running instruction is delivered
//! to the guest's handler if one is installed: [`Kernel::deliver_fault_signal`]
//! builds the x86-64 `rt_sigframe` on the (alternate or interrupted) stack,
//! points the vcpu at the handler, and [`Kernel::sys_rt_sigreturn`] restores the
//! saved context when it returns. This is what lets a JIT that faults on purpose
//! (JSC/V8 use `SIGSEGV` for stack-limit and null checks) run.
//!
//! *Asynchronous* signals (from `kill`/`tgkill`/on-exit SIGCHLD) are now also
//! delivered to a real handler: [`Kernel::deliver_pending_signals`] runs at each
//! syscall boundary and, for the first deliverable pending signal with a
//! handler, calls [`Kernel::deliver_async_signal`] (which shares the frame
//! builder with the fault path). This is what lets a shell's `wait` — blocked in
//! [`Kernel::sys_rt_sigsuspend`] for SIGCHLD — wake, run its handler, and reap.
//! A signal left at its default disposition still takes the default action.

use super::{
    Kernel, QueuedSig, RunState, SA_NODEFER, SA_ONSTACK, SA_RESETHAND, SIGBUS, SIGFPE, SIGILL,
    SIGSEGV, SIGTRAP, SS_DISABLE, ServiceCtx, Shared, err, pgid_of,
};
use crate::abi::Arch;
use crate::abi::errno::Errno;
use crate::vcpu::GuestMemory;
use crate::vcpu::mem::{PAGE_SIZE, Prot};

mod arm;

const SS_ONSTACK: u64 = 1;

/// A signal interrupting another handler continues below the active
/// frame. Restarting at the stack top would destroy the return context.
fn on_altstack(stack: (u64, u64, u64), sp: u64) -> bool {
    let (base, size, flags) = stack;
    flags & SS_DISABLE == 0 && size != 0 && sp > base && sp - base <= size
}

#[cfg(test)]
pub(super) use arm::Vfp32;

/// `sigaction` flag: `sa_restorer` holds the handler's return trampoline.
pub(super) const SA_RESTORER: u64 = 0x0400_0000;

/// The mode-specific `siginfo_t` fields [`Kernel::push_sigframe`] writes past
/// the common `si_signo`/`si_errno`/`si_code` header. A fault sets `addr`
/// (`si_addr`); an async/queued signal sets `pid`/`uid`/`value` (the `_rt`
/// union arm) — the two overlap in the C union, so only one is written.
#[derive(Clone, Copy, Default)]
struct SiFields {
    /// `si_code` (SI_USER=0, SI_QUEUE=-1, SEGV_MAPERR=1, …); low 32 bits used.
    code: u64,
    /// `si_errno` (a seccomp `SIGSYS`'s `SECCOMP_RET_DATA`).
    errno: i32,
    /// `si_addr` for a fault (SIGSEGV/SIGILL).
    addr: u64,
    /// `si_pid` — the sending process (async signals).
    pid: u64,
    /// `si_uid` — the sending user (async signals).
    uid: u64,
    /// `si_value` — the `sigqueue` payload (async signals).
    value: u64,
    /// A synchronous fault: the `_sigfault` arm (`si_addr`) is written, and
    /// the arch fault detail below goes into the machine context.
    fault: bool,
    /// x86-64 `uc_mcontext.trapno` (#PF 14, #UD 6, #BP 3, …).
    trapno: u64,
    /// x86-64 `uc_mcontext.err` — the page-fault error code.
    err: u64,
    /// arm64 `ESR_EL1` syndrome, reported in an `esr_context` record when
    /// nonzero (Linux emits one only for faults that set `fault_code`: data
    /// and instruction aborts, SP/PC alignment).
    esr: u64,
}

/// A synchronous fault the running instruction raised, as Linux would report
/// it: the signal, `si_code`, `si_addr`, and the per-arch syndrome fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Fault {
    pub(super) sig: u64,
    pub(super) code: u64,
    pub(super) addr: u64,
    pub(super) trapno: u64,
    pub(super) err: u64,
    pub(super) esr: u64,
}

// `si_code`s (`asm-generic/siginfo.h`).
const ILL_ILLOPC: u64 = 1;
const ILL_ILLOPN: u64 = 2;
const TRAP_BRKPT: u64 = 1;
/// `si_code` for a finished single step.
const TRAP_TRACE: u64 = 2;
/// `si_code` for a hardware breakpoint or watchpoint hit.
const TRAP_HWBKPT: u64 = 4;
const BUS_ADRALN: u64 = 1;
const BUS_ADRERR: u64 = 2;
const SEGV_MAPERR: u64 = 1;
const SEGV_ACCERR: u64 = 2;
const SI_KERNEL: u64 = 0x80;

impl Fault {
    /// A memory fault at `addr`: `SIGSEGV` with `SEGV_MAPERR` when nothing is
    /// mapped there, `SEGV_ACCERR` when the page exists but forbids the
    /// access. `ifetch` marks an instruction fetch (arm64 instruction abort,
    /// x86 #PF with the I/D bit).
    pub(super) fn segv(arch: Arch, addr: u64, write: bool, mapped: bool, ifetch: bool) -> Self {
        let code = if mapped { SEGV_ACCERR } else { SEGV_MAPERR };
        match arch {
            Arch::Aarch64 => {
                // Data abort (EC 0x24) or instruction abort (EC 0x20) from
                // EL0, IL set; WnR for a write; FSC translation (0x07) or
                // permission (0x0F) fault at level 3.
                let ec: u64 = if ifetch { 0x20 } else { 0x24 };
                let fsc: u64 = if mapped { 0x0F } else { 0x07 };
                let wnr = u64::from(write && !ifetch) << 6;
                Self {
                    sig: SIGSEGV,
                    code,
                    addr,
                    esr: (ec << 26) | (1 << 25) | wnr | fsc,
                    ..Self::default()
                }
            }
            Arch::X86_64 => Self {
                sig: SIGSEGV,
                code,
                addr,
                trapno: 14,
                // #PF error code: P (protection), W/R, U/S (user), I/D.
                err: u64::from(mapped) | (u64::from(write) << 1) | 4 | (u64::from(ifetch) << 4),
                ..Self::default()
            },
        }
    }

    /// A touch of a file mapping past the end of its file: `SIGBUS` with
    /// `BUS_ADRERR` at `addr`, from the same page fault a `SIGSEGV` would be.
    pub(super) fn bus(arch: Arch, addr: u64, write: bool, ifetch: bool) -> Self {
        Self {
            sig: SIGBUS,
            code: BUS_ADRERR,
            ..Self::segv(arch, addr, write, false, ifetch)
        }
    }

    /// An undefined instruction at `pc`: `SIGILL`, `ILL_ILLOPC` on arm64
    /// (`do_el0_undef`), `ILL_ILLOPN` with trapno #UD on x86-64.
    pub(super) fn ill(arch: Arch, pc: u64) -> Self {
        match arch {
            Arch::Aarch64 => Self {
                sig: SIGILL,
                code: ILL_ILLOPC,
                addr: pc,
                ..Self::default()
            },
            Arch::X86_64 => Self {
                sig: SIGILL,
                code: ILL_ILLOPN,
                addr: pc,
                trapno: 6,
                ..Self::default()
            },
        }
    }

    /// A software breakpoint: `SIGTRAP` — arm64 `BRK` is `TRAP_BRKPT` with
    /// `si_addr` = the `BRK` (no `esr_context`: `send_user_sigtrap` sets no
    /// fault code). On x86-64 `code` is the vector: `int3` (#BP, 3) is a
    /// plain `force_sig` — `SI_KERNEL`, no address — while `INT1`/`ICEBP`
    /// (#DB, 1) goes through `send_sigtrap`: `TRAP_BRKPT` with `si_addr` =
    /// the `rip` after it.
    pub(super) fn brk(arch: Arch, pc: u64, code: u64) -> Self {
        match arch {
            Arch::Aarch64 => Self {
                sig: SIGTRAP,
                code: TRAP_BRKPT,
                addr: pc,
                ..Self::default()
            },
            Arch::X86_64 if code == 1 => Self {
                sig: SIGTRAP,
                code: TRAP_BRKPT,
                addr: pc,
                trapno: 1,
                ..Self::default()
            },
            Arch::X86_64 => Self {
                sig: SIGTRAP,
                code: SI_KERNEL,
                trapno: 3,
                ..Self::default()
            },
        }
    }

    /// A debug trap ([`Exit::DebugTrap`](crate::vcpu::Exit::DebugTrap)): a
    /// finished single step (`DR6.BS`, `TRAP_TRACE`) or a debug-register
    /// match (`DR6` bits 0-3, `TRAP_HWBKPT`), `si_addr` the pc, as Linux's
    /// `exc_debug_user` reports them.
    pub(super) fn debug_trap(pc: u64, dr6: u64) -> Self {
        Self {
            sig: SIGTRAP,
            // `get_si_code`: a step first.
            code: if dr6 & super::hwbp::DR_STEP != 0 {
                TRAP_TRACE
            } else if dr6 & 0xf != 0 {
                TRAP_HWBKPT
            } else {
                TRAP_BRKPT
            },
            addr: pc,
            trapno: 1,
            ..Self::default()
        }
    }

    /// An arithmetic exception: `SIGFPE` with the backend's `si_code`,
    /// `si_addr` = the faulting instruction, trapno = the vector (#DE 0,
    /// #MF 16, #XM 19) — `do_error_trap`/`math_error`.
    pub(super) fn fpe(pc: u64, code: u64, vector: u64) -> Self {
        Self {
            sig: SIGFPE,
            code,
            addr: pc,
            trapno: vector,
            ..Self::default()
        }
    }

    /// The out-of-memory kill of a task whose page at `addr` found no free
    /// frame: `SIGKILL`, `SI_KERNEL`.
    pub(super) fn oom(addr: u64) -> Self {
        Self {
            sig: SIGKILL,
            code: SI_KERNEL,
            addr,
            ..Self::default()
        }
    }

    /// x86-64 `#GP`: `SIGSEGV` with `SI_KERNEL`, no address, trapno 13
    /// (`exc_general_protection` → `force_sig(SIGSEGV)`).
    pub(super) fn gp() -> Self {
        Self {
            sig: SIGSEGV,
            code: SI_KERNEL,
            trapno: 13,
            ..Self::default()
        }
    }

    /// A pointer that failed its authentication at `pc` (arm64's PAC Fail
    /// exception, EC 0x1C, whose syndrome `iss` names the key). Linux:
    /// `SIGILL`/`ILL_ILLOPN` at the instruction (`do_el0_fpac`). A Darwin
    /// task (`darwin`): XNU raises `EXC_BAD_ACCESS` with `EXC_ARM_PAC_FAIL`,
    /// which its BSD side turns into `SIGBUS` (`BUS_ADRALN`, as every
    /// `SIGBUS` there); the address is the instruction's (XNU reports
    /// whatever `FAR_EL1` last held).
    pub(super) fn pac_fail(darwin: bool, pc: u64, iss: u64) -> Self {
        Self {
            sig: if darwin { SIGBUS } else { SIGILL },
            code: if darwin { BUS_ADRALN } else { ILL_ILLOPN },
            addr: pc,
            esr: (0x1C << 26) | (1 << 25) | (iss & 3),
            ..Self::default()
        }
    }

    /// An alignment fault at `addr`: `SIGBUS`/`BUS_ADRALN`. On arm64 the
    /// syndrome is the SP (EC 0x26) or PC (EC 0x22) alignment exception, or a
    /// data abort with the alignment FSC (0x21); x86-64 reports #AC (17).
    pub(super) fn misaligned(arch: Arch, addr: u64, write: bool, pc: u64, sp: u64) -> Self {
        let esr = match arch {
            Arch::Aarch64 if addr == pc => (0x22 << 26) | (1 << 25),
            Arch::Aarch64 if addr == sp => (0x26 << 26) | (1 << 25),
            Arch::Aarch64 => (0x24 << 26) | (1 << 25) | (u64::from(write) << 6) | 0x21,
            Arch::X86_64 => 0,
        };
        Self {
            sig: SIGBUS,
            code: BUS_ADRALN,
            addr,
            trapno: if arch == Arch::X86_64 { 17 } else { 0 },
            esr,
            ..Self::default()
        }
    }
}

/// `SIG_DFL`: take the default action for the signal.
const SIG_DFL: u64 = 0;
/// `SIG_IGN`: ignore the signal.
const SIG_IGN: u64 = 1;

/// Highest supported signal number (`_NSIG - 1` on Linux).
pub(super) const NSIG: u64 = 64;
pub(super) const SIGKILL: u64 = 9;
/// SIGCHLD — posted to a parent when a child stops or continues (to wake its
/// `wait4`/`waitid`), on top of the usual on-exit delivery.
const SIGCHLD: u64 = 17;
/// SIGCONT — resumes a stopped process (job control's "fg"/"bg").
pub(super) const SIGCONT: u64 = 18;
const SIGSTOP: u64 = 19;
/// SIGTSTP/SIGTTIN/SIGTTOU — the *catchable* stop signals: they stop the target
/// only at their default disposition (a caught handler runs instead; SIG_IGN
/// drops them). SIGSTOP (19) always stops and can't be caught or ignored.
const SIGTSTP: u64 = 20;
const SIGTTIN: u64 = 21;
const SIGTTOU: u64 = 22;

/// The stop signals (`SIGSTOP`/`SIGTSTP`/`SIGTTIN`/`SIGTTOU`), whose default
/// action is to job-control-stop the target.
pub(super) fn is_stop_signal(sig: u64) -> bool {
    matches!(sig, SIGSTOP | SIGTSTP | SIGTTIN | SIGTTOU)
}

impl super::ProcInfo {
    /// Whether Linux throws `sig` away as it is sent to this task: it is
    /// ignored (`SIG_IGN`, or `SIG_DFL` where the default is to ignore it) and
    /// not blocked. A blocked one is kept, as the mask or handler may change
    /// before it's unblocked; `SIGKILL` and `SIGSTOP` are never ignored.
    pub(super) fn discards(&self, sig: u64) -> bool {
        // Nor is any signal to a traced task: its tracer sees them all.
        if !(1..=NSIG).contains(&sig)
            || sig == SIGKILL
            || sig == SIGSTOP
            || self.in_flight
            || self.tracer() != 0
        {
            return false;
        }
        if self.blocked & (1u64 << (sig - 1)) != 0 {
            return false;
        }
        match self.handlers.get(sig as usize).handler {
            SIG_IGN => true,
            SIG_DFL => is_default_ignored(sig),
            _ => false,
        }
    }

    /// Make `sig` pending unless [`Self::discards`] says it's thrown away.
    /// Returns whether it is now pending.
    pub(super) fn raise(&mut self, sig: u64) -> bool {
        // A Darwin process's `EVFILT_SIGNAL` sees every signal sent.
        #[cfg(feature = "darwin")]
        if let Some(d) = self.darwin.as_ref() {
            d.count_signal(sig);
        }
        if !(1..=NSIG).contains(&sig) || self.discards(sig) {
            return false;
        }
        self.pending |= 1u64 << (sig - 1);
        // `SIGKILL` gets a task out of a ptrace stop, to die.
        if sig == SIGKILL {
            self.wake_traced_for_kill();
        }
        // Out running on another worker: stop it, so it takes the signal now.
        self.kick.kick();
        true
    }

    /// Post `sig` with its info, unless it's discarded.
    pub(super) fn raise_with(&mut self, sig: u64, qs: super::QueuedSig) -> bool {
        let raised = self.raise(sig);
        if raised {
            self.post_siginfo(sig, qs);
        }
        raised
    }

    /// A handler just became `SIG_IGN` (or a default-ignored `SIG_DFL`): like
    /// Linux, a pending `sig` is dropped, blocked or not.
    fn flush_ignored(&mut self, sig: u64) {
        let ignored = match self.handlers.get(sig as usize).handler {
            SIG_IGN => true,
            SIG_DFL => is_default_ignored(sig),
            _ => false,
        };
        if ignored {
            self.pending &= !(1u64 << (sig - 1));
            self.drain_rt(sig);
            let _ = self.take_siginfo(sig);
        }
    }
}

/// Bit-mask of the four stop signals' pending bits.
pub(super) const STOP_SIG_BITS: u64 =
    (1 << (SIGSTOP - 1)) | (1 << (SIGTSTP - 1)) | (1 << (SIGTTIN - 1)) | (1 << (SIGTTOU - 1));
/// `SA_IA32_ABI`: the kernel's mark on a handler installed by an ia32
/// `rt_sigaction`/`sigaction`, which then gets an ia32 signal frame.
pub(super) const SA_IA32_ABI: u64 = 0x0200_0000;
/// The SIGCONT pending bit.
pub(super) const CONT_SIG_BIT: u64 = 1 << (SIGCONT - 1);

impl Kernel {
    /// `rt_sigaction(sig, act, oldact, sigsetsize)` — store the disposition for
    /// `sig`. `sigsetsize` is accepted but ignored. Changing `SIGKILL`/`SIGSTOP`
    /// is rejected with `EINVAL`.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_rt_sigaction(
        &self,
        cx: &mut ServiceCtx,
        sig: u64,
        act: u64,
        oldact: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if !(1..=NSIG).contains(&sig) {
            return err(Errno::EINVAL);
        }
        if act != 0 && (sig == SIGKILL || sig == SIGSTOP) {
            return err(Errno::EINVAL);
        }
        let idx = sig as usize;
        if oldact != 0 {
            // struct sigaction: handler u64, flags u64, restorer u64, mask u64.
            // The kernel's own `SA_IA32_ABI` doesn't show (`sigaction_compat_abi`).
            let old = cx.cur.handlers.get(idx);
            let mut buf = [0u8; 32];
            buf[0..8].copy_from_slice(&old.handler.to_le_bytes());
            buf[8..16].copy_from_slice(&(old.flags & !SA_IA32_ABI).to_le_bytes());
            buf[16..24].copy_from_slice(&old.restorer.to_le_bytes());
            buf[24..32].copy_from_slice(&old.mask.to_le_bytes());
            if mem.write(oldact, &buf).is_err() {
                return err(Errno::EFAULT);
            }
        }
        if act != 0 {
            let mut buf = [0u8; 32];
            if mem.read(act, &mut buf).is_err() {
                return err(Errno::EFAULT);
            }
            let word = |o: usize| u64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
            // A handler installed through the i386 entry gets ia32 frames.
            let abi = if cx.ia32 { SA_IA32_ABI } else { 0 };
            cx.cur.handlers.set(
                idx,
                super::SigAction {
                    handler: word(0),
                    flags: (word(8) & !SA_IA32_ABI) | abi,
                    restorer: word(16),
                    mask: word(24),
                },
            );
            cx.cur.flush_ignored(sig);
        }
        0
    }

    /// `sigaltstack(ss, old_ss)` — get/set the alternate signal stack a handler
    /// registered `SA_ONSTACK` runs on. `stack_t` is `{ void *ss_sp; int
    /// ss_flags; size_t ss_size }`.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_sigaltstack(
        &self,
        cx: &mut ServiceCtx,
        ss: u64,
        old_ss: u64,
        cur_sp: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let (sp, size, mut flags) = cx.cur.altstack;
        if on_altstack(cx.cur.altstack, cur_sp) {
            if ss != 0 {
                return err(Errno::EPERM);
            }
            flags |= SS_ONSTACK;
        }
        if old_ss != 0 {
            let mut buf = [0u8; 24];
            buf[0..8].copy_from_slice(&sp.to_le_bytes());
            buf[8..12].copy_from_slice(&(flags as u32).to_le_bytes());
            buf[16..24].copy_from_slice(&size.to_le_bytes());
            if mem.write(old_ss, &buf).is_err() {
                return err(Errno::EFAULT);
            }
        }
        if ss != 0 {
            let mut buf = [0u8; 24];
            if mem.read(ss, &mut buf).is_err() {
                return err(Errno::EFAULT);
            }
            let new_sp = u64::from_le_bytes(buf[0..8].try_into().unwrap());
            let new_flags = u64::from(u32::from_le_bytes(buf[8..12].try_into().unwrap()));
            let new_size = u64::from_le_bytes(buf[16..24].try_into().unwrap());
            cx.cur.altstack = (new_sp, new_size, new_flags);
        }
        0
    }

    /// `rt_sigprocmask(how, set, oldset, sigsetsize)` — read/modify the blocked
    /// mask. `sigsetsize` is accepted but ignored.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_rt_sigprocmask(
        &self,
        cx: &mut ServiceCtx,
        how: u64,
        set: u64,
        oldset: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const SIG_BLOCK: u64 = 0;
        const SIG_UNBLOCK: u64 = 1;
        const SIG_SETMASK: u64 = 2;

        if oldset != 0 && mem.write(oldset, &cx.cur.blocked.to_le_bytes()).is_err() {
            return err(Errno::EFAULT);
        }
        if set != 0 {
            let Ok(mask) = mem.read_u64(set) else {
                return err(Errno::EFAULT);
            };
            match how {
                SIG_BLOCK => cx.cur.blocked |= mask,
                SIG_UNBLOCK => cx.cur.blocked &= !mask,
                SIG_SETMASK => cx.cur.blocked = mask,
                _ => return err(Errno::EINVAL),
            }
        }
        0
    }

    /// `rt_sigpending(set, sigsetsize)` — report the pending-signal mask.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_rt_sigpending(
        &self,
        cx: &mut ServiceCtx,
        set: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if set != 0 && mem.write(set, &cx.cur.pending.to_le_bytes()).is_err() {
            return err(Errno::EFAULT);
        }
        0
    }

    /// `rt_sigsuspend(mask)` — atomically install `mask` as the blocked set and
    /// suspend until a signal not in it is delivered, then restore the pre-call
    /// mask and return `-EINTR`. This is how a shell's `wait` sleeps for SIGCHLD.
    ///
    /// We record the pre-call mask in `sigsuspend_prev` (first entry only — a
    /// parked suspend re-traps the same syscall), install the temporary mask, and
    /// either park (`cx.block`) when nothing is deliverable, or return `-EINTR`
    /// when a deliverable signal is already pending. On the `-EINTR` return the
    /// post-dispatch `deliver_pending_signals` delivers that signal: a real
    /// handler consumes `sigsuspend_prev` (restoring the pre-call mask as its
    /// `uc_sigmask`); an ignored one is cleaned up by that fn's post-loop restore.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_rt_sigsuspend(
        &self,
        cx: &mut ServiceCtx,
        mask_ptr: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let Ok(new_mask) = mem.read_u64(mask_ptr) else {
            return err(Errno::EFAULT);
        };
        // First entry only: a parked suspend re-traps this same syscall, and its
        // pre-call mask was already saved — don't overwrite it with the temp mask.
        if cx.cur.sigsuspend_prev.is_none() {
            cx.cur.sigsuspend_prev = Some(cx.cur.blocked);
        }
        cx.cur.blocked = new_mask; // temporary mask for the suspend
        let deliverable = cx.cur.pending & !cx.cur.blocked;
        if deliverable == 0 {
            // Nothing to deliver: park. The re-trap after an unpark (e.g. the
            // child posting SIGCHLD) finds `deliverable != 0` and falls through.
            cx.block = true;
            return 0;
        }
        // A signal is deliverable — return -EINTR; the post-dispatch
        // `deliver_pending_signals` delivers it.
        err(Errno::EINTR)
    }

    /// `rt_sigtimedwait(set, info, timeout, sigsetsize)` — synchronously accept a
    /// pending signal in `set` *without* running its handler, the primitive behind
    /// `sigwait`/`sigwaitinfo`/`sigtimedwait`. The caller is expected to have
    /// blocked the signals in `set` (else they'd reach a handler first, staying out
    /// of `pending`); a blocked pending signal in `set` is dequeued and its number
    /// returned. With none pending it waits — until one arrives (re-trap after an
    /// unpark), until `timeout` elapses (`EAGAIN`), or until an unblocked caught
    /// signal interrupts it (`EINTR`, via the dispatcher). A zero `timeout` polls.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_rt_sigtimedwait(
        &self,
        cx: &mut ServiceCtx,
        set_ptr: u64,
        info: u64,
        timeout: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let Ok(set) = mem.read_u64(set_ptr) else {
            return err(Errno::EFAULT);
        };
        // SIGKILL/SIGSTOP can't be waited for.
        let waitable = set & !((1 << (SIGKILL - 1)) | (1 << (SIGSTOP - 1)));
        // Dequeue the lowest pending signal in the set.
        let ready = cx.cur.pending & waitable;
        if ready != 0 {
            let sig = u64::from(ready.trailing_zeros()) + 1;
            cx.cur.pending &= !(1u64 << (sig - 1));
            cx.cur.wake_deadline = None;
            // Consume one queued instance so sigwaitinfo reports the same
            // si_code/si_value a handler would have seen. A real-time signal
            // dequeues FIFO; if more remain, keep its pending bit set.
            let (q, more) = cx.cur.take_siginfo(sig);
            if more {
                cx.cur.pending |= 1u64 << (sig - 1);
            }
            if info != 0 {
                let mut si = [0u8; 128];
                si[0..4].copy_from_slice(&(sig as i32).to_le_bytes()); // si_signo
                if let Some(q) = q {
                    si[4..8].copy_from_slice(&q.errno.to_le_bytes()); // si_errno
                    si[8..12].copy_from_slice(&q.code.to_le_bytes()); // si_code
                    si[16..20].copy_from_slice(&q.pid.to_le_bytes()); // si_pid
                    si[20..24].copy_from_slice(&q.uid.to_le_bytes()); // si_uid
                    si[24..32].copy_from_slice(&q.value.to_le_bytes()); // si_value
                }
                let _ = mem.write(info, &si);
            }
            return sig as i64;
        }
        // Nothing pending: honor a finite/zero timeout via the scheduler's timed
        // wait (seeded once, reused across re-traps — like nanosleep).
        if timeout != 0 {
            let deadline = if let Some(dl) = cx.cur.wake_deadline {
                dl
            } else {
                let Ok((sec, nsec)) = mem.read_u64_pair(timeout) else {
                    return err(Errno::EFAULT);
                };
                if nsec >= 1_000_000_000 {
                    return err(Errno::EINVAL);
                }
                if sec == 0 && nsec == 0 {
                    return err(Errno::EAGAIN); // {0,0}: a non-blocking poll
                }
                let dl = super::poll::now_ns() + u128::from(sec) * 1_000_000_000 + u128::from(nsec);
                cx.cur.wake_deadline = Some(dl);
                dl
            };
            if super::poll::now_ns() >= deadline {
                cx.cur.wake_deadline = None;
                return err(Errno::EAGAIN); // timed out
            }
        }
        cx.block = true;
        cx.restartable = false; // sigtimedwait is not restarted on SA_RESTART
        0
    }

    /// `kill(pid, sig)` — post `sig` to the target(s), with POSIX targeting:
    /// `pid > 0` a single process, `pid == 0` the caller's process group,
    /// `pid == -1` every process (sparing init), `pid < -1` process group `-pid`.
    /// `sig == 0` sends nothing but still reports `ESRCH` when no target exists.
    pub(super) fn sys_kill(&self, sh: &mut Shared, cx: &mut ServiceCtx, pid: i64, sig: u64) -> i64 {
        self.kill_with_code(sh, cx, pid, sig, 0)
    }

    /// `tkill`/`tgkill`: as `kill` of one thread (a positive tid, or
    /// `EINVAL`), but the info says `SI_TKILL`.
    pub(super) fn sys_tkill(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        tid: i64,
        sig: u64,
    ) -> i64 {
        const SI_TKILL: i32 = -6;
        if tid <= 0 {
            return err(Errno::EINVAL);
        }
        self.kill_with_code(sh, cx, tid, sig, SI_TKILL)
    }

    /// `kill` with `code` as the info's `si_code`.
    fn kill_with_code(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        pid: i64,
        sig: u64,
        code: i32,
    ) -> i64 {
        // A bare kill carries SI_USER (code 0) with the sender's pid.
        let sender = super::QueuedSig {
            code,
            errno: 0,
            pid: cx.cur.tgid,
            uid: cx.cur.creds.ruid,
            value: 0,
        };
        self.post_signal_from(sh, cx, pid, sig, sender, true)
    }

    /// A queued signal generated by the kernel (terminal, message queue).
    pub(super) fn post_signal(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        pid: i64,
        sig: u64,
        sender: super::QueuedSig,
    ) -> i64 {
        self.post_signal_from(sh, cx, pid, sig, sender, false)
    }

    /// Check a guest sender against the target task's credentials. Compare
    /// mapped identities across user namespaces, never two overflow ids.
    fn may_signal(&self, cx: &ServiceCtx, target: &super::ProcInfo, sig: u64) -> bool {
        const CAP_KILL: u32 = 5;
        if cx.cur.tgid == target.tgid
            || (sig == SIGCONT && super::ctty::sid_of(&cx.cur) == super::ctty::sid_of(target))
            || self.ns_capable(cx, target.ns.user, CAP_KILL)
        {
            return true;
        }
        let senders = [cx.cur.creds.ruid, cx.cur.creds.euid];
        let owners = [target.creds.ruid, target.creds.suid];
        if cx.cur.ns.user == target.ns.user {
            return senders.iter().any(|u| owners.contains(u));
        }
        let users = self.users.lock().unwrap();
        let global = |ns, id| users.to_global(ns, super::userns::IdKind::Uid, id);
        senders
            .iter()
            .filter_map(|&id| global(cx.cur.ns.user, id))
            .any(|uid| {
                owners
                    .iter()
                    .any(|&id| global(target.ns.user, id) == Some(uid))
            })
    }

    /// The shared core of `kill`/`tkill`/`tgkill`/`rt_sigqueueinfo`: post `sig`
    /// (with its accompanying `info`) to the POSIX target(s). `sender`-vs-queued
    /// siginfo differs only in the `info` the caller supplies.
    fn post_signal_from(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        pid: i64,
        sig: u64,
        sender: super::QueuedSig,
        guest: bool,
    ) -> i64 {
        if sig > NSIG {
            return err(Errno::EINVAL);
        }
        let deliver = sig != 0; // sig == 0 is an existence/permission probe
        let cur_pid = i64::from(cx.cur.pid);

        // Single process (or a tkill/tgkill tid): the common path.
        if pid > 0 {
            // RLIMIT_SIGPENDING, as Linux applies it: a real-time signal, or one
            // a process queued itself, isn't queued past the limit. `sigqueue`
            // of a real-time signal then fails; anything else still becomes
            // pending, without its info.
            let rt = sig >= super::SIGRTMIN;
            let mut queue_info = true;
            if deliver && (rt || sender.code < 0) && sigqueue_full(sh, cx, pid as i32) {
                if rt && sender.code < 0 {
                    return err(Errno::EAGAIN);
                }
                queue_info = false;
            }
            if pid == cur_pid {
                if !self.signal_reaches_init(cx, &cx.cur, sig) {
                    return 0;
                }
                if deliver {
                    if queue_info {
                        cx.cur.raise_with(sig, self.seen_by(cx.cur.ns.pid, sender));
                    } else {
                        cx.cur.raise(sig);
                    }
                    // The current task is Running (it's executing this syscall),
                    // so this never resumes it, but it still applies the
                    // stop/cont bit cancellation.
                    if let Some(ppid) = apply_stop_cont(&mut cx.cur, sig) {
                        notify_parent(sh, cx, ppid);
                    }
                }
                return 0;
            }
            let mut resumed_ppid = None;
            let mut found = false;
            for slot in sh.procs.iter_mut().flatten() {
                // A thread that exited is gone (Linux reaps it on the spot),
                // even while its slot waits to be cleared.
                let gone = slot.info.is_thread && matches!(slot.info.run, RunState::Zombie(_));
                if i64::from(slot.info.pid) == pid && !gone {
                    if guest && !self.may_signal(cx, &slot.info, sig) {
                        return err(Errno::EPERM);
                    }
                    if !self.signal_reaches_init(cx, &slot.info, sig) {
                        return 0;
                    }
                    if deliver {
                        let qs = self.seen_by(slot.info.ns.pid, sender);
                        let raised = if queue_info {
                            slot.info.raise_with(sig, qs)
                        } else {
                            slot.info.raise(sig)
                        };
                        if raised {
                            slot.info.parked = false;
                        }
                        resumed_ppid = apply_stop_cont(&mut slot.info, sig);
                    }
                    found = true;
                    break;
                }
            }
            if !found {
                return err(Errno::ESRCH);
            }
            if let Some(ppid) = resumed_ppid {
                notify_parent(sh, cx, ppid);
            }
            return 0;
        }

        // Group / broadcast. `None` = broadcast (pid == -1); otherwise the target
        // process group. The caller is out of `sh.procs` for its slice, so test it
        // separately.
        let target_pgrp = match pid {
            0 => Some(pgid_of(&cx.cur)), // the caller's own group
            -1 => None,                  // every process
            _ => Some((-pid) as i32),    // group -pid
        };
        let mut hit = false;
        let mut denied = false;
        let mut resumed_ppids: Vec<i32> = Vec::new();
        // Each target queues one: past what the VM holds, it still becomes
        // pending, without its info.
        let queue_info =
            !(deliver && (sig >= super::SIGRTMIN || sender.code < 0) && vm_sigqueue_full(sh, cx));
        let raise = |p: &mut super::ProcInfo, qs| {
            if queue_info {
                p.raise_with(sig, qs)
            } else {
                p.raise(sig)
            }
        };
        if target_pgrp.is_none_or(|pg| pgid_of(&cx.cur) == pg)
            && self.signal_reaches_init(cx, &cx.cur, sig)
        {
            if deliver {
                let qs = self.seen_by(cx.cur.ns.pid, sender);
                raise(&mut cx.cur, qs);
                if let Some(ppid) = apply_stop_cont(&mut cx.cur, sig) {
                    resumed_ppids.push(ppid);
                }
            }
            hit = true;
        }
        for slot in sh.procs.iter_mut().flatten() {
            // A child PID namespace can inherit the parent's process
            // group. Don't use that group to reach invisible members.
            if slot.info.pid == cx.cur.pid || (guest && self.visible_pid(cx, slot.info.pid) == 0) {
                continue;
            }
            let is_target = match target_pgrp {
                None => slot.info.pid != 1, // broadcast spares init (pid 1)
                Some(pg) => pgid_of(&slot.info) == pg,
            };
            if is_target && guest && !self.may_signal(cx, &slot.info, sig) {
                denied = true;
                continue;
            }
            if is_target && self.signal_reaches_init(cx, &slot.info, sig) {
                if deliver {
                    let qs = self.seen_by(slot.info.ns.pid, sender);
                    if raise(&mut slot.info, qs) {
                        slot.info.parked = false;
                    }
                    if let Some(ppid) = apply_stop_cont(&mut slot.info, sig) {
                        resumed_ppids.push(ppid);
                    }
                }
                hit = true;
            }
        }
        for ppid in resumed_ppids {
            notify_parent(sh, cx, ppid);
        }
        if hit {
            0
        } else if denied {
            err(Errno::EPERM)
        } else {
            err(Errno::ESRCH)
        }
    }

    /// A pid as the current task sees it, where 0 (no process) stays 0.
    pub(super) fn sender_pid_seen(&self, cx: &ServiceCtx, pid: i32) -> i32 {
        if pid <= 0 {
            pid
        } else {
            self.visible_pid(cx, pid)
        }
    }

    /// Signal info as a receiver in PID namespace `ns` gets it: like Linux, the
    /// sender's pid is turned into its number there (0 if it isn't in it) when
    /// the signal is queued, while the sender still has one.
    pub(super) fn seen_by(&self, ns: u32, mut qs: super::QueuedSig) -> super::QueuedSig {
        if qs.pid > 0 && ns != 0 {
            qs.pid = self.pids.lock().unwrap().to_local(qs.pid, ns);
        }
        qs
    }

    /// `rt_sigqueueinfo(pid, sig, uinfo)` / `rt_tgsigqueueinfo(tgid, tid, sig,
    /// uinfo)` — like `kill`, but carries the sender's `siginfo_t` so an
    /// `SA_SIGINFO` handler (or `sigwaitinfo`) sees the real `si_code`/`si_value`
    /// (`sigqueue`'s payload). Delivery/targeting reuse [`Self::sys_kill`]; this
    /// just records the accompanying info for the target's pending signal.
    pub(super) fn sys_rt_sigqueueinfo(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        pid: i64,
        sig: u64,
        uinfo: u64,
        mem: &GuestMemory,
    ) -> i64 {
        // Read the guest's siginfo: si_errno (offset 4), si_code (offset 8)
        // and the sigqueue value (offset 24, the 8-byte `_rt` union).
        // si_pid/si_uid are the sender's.
        // A `siginfo_t` (128 bytes) that can't be read is `EFAULT`.
        let Ok(si) = mem.read_vec(uinfo, 128) else {
            return err(Errno::EFAULT);
        };
        let errno = i32::from_le_bytes(si[4..8].try_into().unwrap());
        let code = i32::from_le_bytes(si[8..12].try_into().unwrap());
        let value = u64::from_le_bytes(si[24..32].try_into().unwrap());
        let info = QueuedSig {
            code,
            errno,
            pid: cx.cur.tgid,
            uid: cx.cur.creds.ruid,
            value,
        };
        // Post with the caller's siginfo directly (a real-time signal thereby
        // queues this exact value; a standard one records it).
        self.post_signal_from(sh, cx, pid, sig, info, true)
    }

    /// The signal (`1..=NSIG`) whose *real handler* [`Self::deliver_pending_signals`]
    /// will run at this syscall boundary, or `None` when the first actionable
    /// pending signal isn't a caught one. Used by the syscall dispatcher to decide
    /// whether a blocking syscall must be interrupted (a handler exists to run) and
    /// how (`SA_RESTART` restart vs `EINTR`). The scan mirrors `deliver_pending_signals`
    /// exactly: `SIG_IGN` and default-ignored signals are skipped (they don't
    /// interrupt), and a default-*terminate* signal returns `None` (the process is
    /// about to die — the dispatcher's `Zombie` check handles it, not the block path).
    #[allow(clippy::unused_self)]
    pub(super) fn first_handled_signal(&self, cx: &ServiceCtx) -> Option<usize> {
        let deliverable = cx.cur.pending & !cx.cur.blocked;
        for sig in 1..=NSIG {
            if deliverable & (1u64 << (sig - 1)) == 0 {
                continue;
            }
            match cx.cur.handlers.get(sig as usize).handler {
                SIG_IGN => {}                                   // dropped — no interrupt
                h if h != SIG_DFL => return Some(sig as usize), // real handler runs
                _ if is_default_ignored(sig) => {}              // dropped — no interrupt
                _ => return None,                               // default terminate/stop
            }
        }
        None
    }

    /// Act on the first deliverable pending signal for the current process. Runs
    /// once after each serviced syscall. Unlike before, a signal with a real
    /// handler is now *delivered* (an `rt_sigframe` is pushed and the vcpu points
    /// at the handler) — so `kill`/`tgkill`/on-exit-SIGCHLD reach their handler,
    /// which is what lets a shell's `wait` (blocked in `sigsuspend` for SIGCHLD)
    /// wake and reap. At most one handler is entered per call: the guest must run
    /// it (and `rt_sigreturn`) before the next pending signal is considered, so
    /// any others deliver at the following syscall boundary.
    pub(super) fn deliver_pending_signals(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &mut GuestMemory,
    ) -> bool {
        if !matches!(cx.cur.run, RunState::Running) {
            return false;
        }
        // arm64 readies a traced call's restart before it looks for a signal.
        if self.arch == Arch::Aarch64 && !cx.block && !cx.restart_syscall {
            Self::a64_restart_prepare(cx, vcpu);
        }
        // A traced task: a signal its tracer passed on is acted on here; any
        // other stops it for the tracer first.
        if cx.cur.ptrace.is_some() {
            // A handler entered on the way to user mode doesn't end it there:
            // the next signal stops the task right away, as Linux's loop
            // back into `get_signal` does (its registers then the handler's,
            // its `orig_rax` still the call's).
            let mut entered = false;
            loop {
                match self.ptrace_signal_delivery(cx, vcpu) {
                    Err(()) => return entered,
                    Ok(None) if entered => return true,
                    Ok(None) => break,
                    Ok(Some(sig)) => match self.act_on_signal(cx, sig, vcpu, mem) {
                        Some(true)
                            if !cx.block
                                && !cx.restart_syscall
                                && cx.cur.run == RunState::Running =>
                        {
                            entered = true;
                        }
                        Some(r) => return r,
                        None => {}
                    },
                }
            }
        }
        let deliverable = cx.cur.pending & !cx.cur.blocked;
        for sig in 1..=NSIG {
            let bit = 1u64 << (sig - 1);
            if deliverable & bit == 0 {
                continue;
            }
            // Clear the pending bit: every branch below acts on this signal.
            cx.cur.pending &= !bit;
            if let Some(r) = self.act_on_signal(cx, sig, vcpu, mem) {
                return r;
            }
        }
        // No handler was entered and we didn't zombie. If a `sigsuspend` woke on
        // an ignored signal, its temporary mask is still installed and its
        // pre-call mask un-restored — restore it now (when a handler WAS entered,
        // `deliver_async_signal` already took `sigsuspend_prev` as the restore
        // mask, so this is skipped).
        if let Some(prev) = cx.cur.sigsuspend_prev.take() {
            cx.cur.blocked = prev;
        }
        // A traced call's `-ERESTART*` with no handler to run: it restarts.
        if !cx.block && cx.cur.run == RunState::Running {
            match self.arch {
                Arch::X86_64 => Self::syscall_restart(cx, vcpu, None),
                Arch::Aarch64 => Self::a64_restart(cx, vcpu, None),
            }
        }
        false
    }

    /// Act on signal `sig`, just dequeued: stop, run its handler, drop it or
    /// die of it. `Some(handler entered)` when that ends delivery for now,
    /// `None` when it was dropped and the next one may go.
    fn act_on_signal(
        &self,
        cx: &mut ServiceCtx,
        sig: u64,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<bool> {
        // A PID namespace's init takes no default action but SIGKILL's and
        // SIGSTOP's, whenever the signal was sent: one queued while it was
        // blocked (as around `fork`, which blocks everything) is dropped now,
        // as Linux's `get_signal` does for `SIGNAL_UNKILLABLE`.
        if sig != SIGKILL
            && sig != SIGSTOP
            && cx.cur.handlers.get(sig as usize).handler == SIG_DFL
            && self.is_namespace_init(cx)
        {
            cx.cur.drain_rt(sig);
            return None;
        }
        // Job-control stop: SIGSTOP always stops (uncatchable), and the
        // other stop signals stop only at their default disposition. A
        // caught stop signal falls through to run its handler; SIG_IGN
        // falls through and is dropped. Stopping parks the task and notifies
        // the parent so its `wait4(WUNTRACED)`/`waitid(WSTOPPED)` wakes.
        if sig == SIGSTOP
            || (is_stop_signal(sig) && cx.cur.handlers.get(sig as usize).handler == SIG_DFL)
        {
            // A traced task stops for its tracer instead.
            if let Some(stopped) = self.ptrace_group_stop(cx, vcpu, sig) {
                if !stopped {
                    return None;
                }
                cx.cur.pending &= !CONT_SIG_BIT;
                return Some(false);
            }
            cx.cur.run = RunState::Stopped(sig as i32);
            cx.cur.stop_reported = false;
            // Out of a blocked or restarting call, the call itself comes
            // back and delivers what is pending as it ends.
            cx.cur.signal_resume = !cx.block && !cx.restart_syscall;
            // A pending SIGCONT is cancelled by an actual stop.
            cx.cur.pending &= !CONT_SIG_BIT;
            self.notify_parent_of_child_event(cx.cur.ppid);
            return Some(false);
        }
        match cx.cur.handlers.get(sig as usize).handler {
            // Ignored explicitly: drop it (and any queued RT instances).
            SIG_IGN => cx.cur.drain_rt(sig),
            // A real handler: push the frame + redirect the vcpu, then STOP —
            // the guest runs the handler now; any remaining pendings deliver
            // at the next syscall boundary. Returns whether the frame built.
            h if h != SIG_DFL => {
                return Some(self.deliver_async_signal(cx, sig, vcpu, mem));
            }
            // SIG_DFL: ignore the "ignored-by-default" set, else terminate.
            _ if is_default_ignored(sig) => cx.cur.drain_rt(sig),
            // A snapshot wanted as PID 1 (or a failing process) dies is
            // taken first: the signal stays pending, the task off the CPU
            // until then. It is dying: as out of a stop, delivery carries on
            // before it runs any more of its program (a call that waits is
            // issued again, and comes back here as it ends).
            _ if self.signal_snapshot_wanted(cx, sig) => {
                cx.cur.pending |= 1 << (sig - 1);
                cx.yield_now = true;
                cx.snapshot_hold = true;
                cx.cur.signal_resume = !cx.block && !cx.restart_syscall;
                return Some(false);
            }
            _ => {
                self.die_of_signal(cx, sig as u32, mem);
                return Some(false);
            }
        }
        None
    }

    /// [`Self::deliver_pending_signals`] for a task in a killable wait
    /// (`TASK_KILLABLE`): only the signals that would kill it act now; the
    /// rest stay pending until the wait ends.
    pub(super) fn deliver_fatal_signals(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &mut GuestMemory,
    ) -> bool {
        let mut held = 0u64;
        for sig in 1..=NSIG {
            let fatal = sig == SIGKILL
                || (cx.cur.handlers.get(sig as usize).handler == SIG_DFL
                    && !is_default_ignored(sig)
                    && !is_stop_signal(sig)
                    && sig != SIGCONT);
            if !fatal {
                held |= 1u64 << (sig - 1);
            }
        }
        let blocked = cx.cur.blocked;
        cx.cur.blocked |= held;
        let delivered = self.deliver_pending_signals(cx, vcpu, mem);
        cx.cur.blocked = blocked;
        delivered
    }

    /// Notify a parent that a child changed job-control state (stopped or
    /// continued): post SIGCHLD and unpark it, so a `wait4`/`waitid` blocked for
    /// the event wakes and reports it. Called from
    /// [`Self::deliver_pending_signals`], which runs with **no kernel lock held**
    /// (see `service` in `mod.rs`), so it takes `self.shared` itself. The child
    /// itself is checked out into `cx.cur` and never in `sh.procs`, so this only
    /// scans the table for the parent — no aliasing with the current task.
    fn notify_parent_of_child_event(&self, ppid: i32) {
        let mut sh = self.shared.lock().unwrap();
        for slot in sh.procs.iter_mut().flatten() {
            if slot.info.pid == ppid {
                slot.info.raise(SIGCHLD);
                slot.info.parked = false;
                break;
            }
        }
    }
}

// ---- restarting a traced task's interrupted call (x86) -------------------
//
// Linux ends a call a signal interrupts with one of the kernel-internal
// `-ERESTART*` codes, which is what a tracer sees in `rax` at the call's exit
// stop and at the signal-delivery stop after it. Only as the signal is
// delivered (`handle_signal`) or found to need no handler
// (`arch_do_signal_or_restart`) does that become `-EINTR` or a restart: `rax`
// back to `orig_rax` and `rip` two bytes back, onto the `syscall` (or
// `int $0x80`) — two bytes back from wherever `rip` is *then*, after anything a
// tracer changed. nixvm does the same for a traced x86 task (see
// `Kernel::ptrace_interrupted`); an untraced one restarts its own way
// (`ServiceCtx::restart_syscall`), which nothing can tell apart.

/// `-ERESTARTSYS`: restart unless a handler without `SA_RESTART` runs.
const ERESTARTSYS: i64 = 512;
/// `-ERESTARTNOINTR`: always restart.
pub(super) const ERESTARTNOINTR: i64 = 513;
/// `-ERESTARTNOHAND`: restart unless a handler runs.
pub(super) const ERESTARTNOHAND: i64 = 514;
/// `-ERESTART_RESTARTBLOCK`: through `restart_syscall` unless a handler runs.
pub(super) const ERESTART_RESTARTBLOCK: i64 = 516;
/// `__NR_restart_syscall`, and the i386 one.
const NR_RESTART_SYSCALL: u64 = 219;
const NR_IA32_RESTART_SYSCALL: u64 = 0;

/// What a traced call a signal interrupted returns, as Linux's would: the
/// calls nixvm restarts after an `SA_RESTART` handler (`restartable`) end with
/// `-ERESTARTSYS`; of the rest, those Linux fails outright with `-EINTR`
/// (`sigtimedwait`, `epoll_wait`, `semop`), the others (`pause`, `select`,
/// `poll`, `msgrcv`…) with `-ERESTARTNOHAND`.
pub(super) fn interrupted_code(sys: crate::abi::arch::Sysno, restartable: bool) -> i64 {
    use crate::abi::arch::Sysno;
    if restartable {
        return -ERESTARTSYS;
    }
    match sys {
        Sysno::RtSigtimedwait
        | Sysno::EpollWait
        | Sysno::EpollPwait
        | Sysno::EpollPwait2
        | Sysno::Semop
        | Sysno::Semtimedop => err(Errno::EINTR),
        _ => -ERESTARTNOHAND,
    }
}

impl Kernel {
    /// x86, a traced task on its way back from a call (`PtraceState::ret_nr`,
    /// its `orig_rax` then): what Linux does with a `-ERESTART*` result as it
    /// runs a handler (`handler` is `Some(SA_RESTART set)`, `handle_signal`)
    /// or finds no signal to run one for (`None`,
    /// `arch_do_signal_or_restart`) — read from the registers as they are now,
    /// a tracer's changes included: `-EINTR`, or a restart of the call
    /// (`orig_rax` back in `rax`, `rip` back over the 2-byte instruction).
    /// Nothing for a call that isn't one (`orig_rax` -1) or a result that
    /// isn't one of those.
    pub(super) fn syscall_restart(
        cx: &mut ServiceCtx,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        handler: Option<bool>,
    ) {
        let Some((nr, compat)) = cx.cur.ptrace.as_ref().and_then(|t| t.ret_nr) else {
            return;
        };
        // `syscall_get_nr` and `syscall_get_error`: a compat task's are its
        // 32-bit registers, sign-extended.
        let signed = |v: u64| {
            if compat {
                i64::from(v as i32)
            } else {
                v as i64
            }
        };
        if signed(nr) == -1 {
            return;
        }
        let rax = match (-signed(vcpu.reg(0)), handler) {
            (ERESTARTNOHAND | ERESTART_RESTARTBLOCK, Some(_)) | (ERESTARTSYS, Some(false)) => {
                vcpu.set_reg(0, err(Errno::EINTR) as u64);
                return;
            }
            (ERESTARTSYS, Some(true))
            | (ERESTARTNOINTR, _)
            | (ERESTARTSYS | ERESTARTNOHAND, None) => nr,
            (ERESTART_RESTARTBLOCK, None) if compat => NR_IA32_RESTART_SYSCALL,
            (ERESTART_RESTARTBLOCK, None) => NR_RESTART_SYSCALL,
            _ => return,
        };
        // Back in user mode first (KVM: the trampoline's `sysretq` done), so
        // `rip` is where the call returns to.
        vcpu.settle_syscall_return();
        vcpu.set_reg(0, rax);
        let pc = vcpu.pc();
        vcpu.set_pc(pc.wrapping_sub(2));
    }
}

// ---- restarting a traced task's interrupted call (arm64) -----------------
//
// arm64 (`arch_do_signal_or_restart`) readies the restart of a call that
// returned `-ERESTART*` *before* it looks for a signal, so that a debugger at
// the signal-delivery stop sees it: `x0` back to `orig_x0`, `pc` back onto
// the `svc` (2 bytes in Thumb state, 4 otherwise), and the call forgotten
// (`syscallno` -1). Only then, if a handler runs and `pc` is still there,
// does the call end with `-EINTR` (`-ERESTARTNOHAND`, `-ERESTART_RESTARTBLOCK`,
// `-ERESTARTSYS` without `SA_RESTART`); with none to run, an
// `-ERESTART_RESTARTBLOCK` restarts through `restart_syscall` (`x8`, or a
// 32-bit ARM task's `r7`). A debugger that moved `pc` takes the decision
// away from both.

/// arm64's `__NR_restart_syscall`.
const NR_A64_RESTART_SYSCALL: u64 = 128;

/// What `restart_syscall` resumes ([`ProcInfo::restart_block`](super::ProcInfo::restart_block)): a relative
/// `nanosleep`/`clock_nanosleep` a signal cut short (`hrtimer_nanosleep`'s
/// block), which sleeps on to the same deadline.
#[derive(Clone, Copy, Debug)]
pub(super) struct RestartBlock {
    /// When the sleep ends, on the clock of [`ProcInfo::wake_deadline`](super::ProcInfo::wake_deadline).
    pub(super) deadline: u128,
    /// The call it was, run again with its deadline (and so its `rem`
    /// written as it was): its number in the caller's table, whether
    /// that's the 32-bit ARM one, and its arguments as the caller passed
    /// them. Filled in once the call has returned.
    pub(super) call: Option<(u64, bool, [u64; 6])>,
}

impl Kernel {
    /// `restart_syscall` with a sleep to resume: the sleep, on to its
    /// deadline (`hrtimer_nanosleep_restart`), cut short again as it was.
    pub(super) fn sys_restart_syscall(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        let Some(b) = cx.cur.restart_block.take() else {
            return err(Errno::EINTR);
        };
        let Some((nr, arm, args)) = b.call else {
            return err(Errno::EINTR);
        };
        cx.cur.wake_deadline = Some(b.deadline);
        let r = if arm {
            let entry = crate::abi::arch::arm::entry(nr);
            self.arm_call(cx, entry, args, vcpu, mem)
        } else {
            let sys = crate::abi::arch::decode(self.arch, nr);
            self.dispatch(cx, sys, nr, &args, vcpu, mem)
        };
        match cx.cur.restart_block.as_mut() {
            // Cut short again: the same call, from the same deadline.
            Some(again) => again.call = b.call,
            None => cx.cur.restart_block = Some(b),
        }
        r
    }

    /// arm64, a traced task on its way back from a call
    /// (`PtraceState::ret_nr`), with a signal to look for: ready its restart
    /// (see above). Nothing for a task not in a call.
    pub(super) fn a64_restart_prepare(cx: &mut ServiceCtx, vcpu: &mut dyn crate::vcpu::Vcpu) {
        let sigpending = cx.cur.pending & !cx.cur.blocked != 0;
        let Some(t) = cx.cur.ptrace.as_mut() else {
            return;
        };
        let Some((nr, compat)) = t.ret_nr else {
            return;
        };
        // (Read as the task is now: an `execve` may have changed its state.)
        let aarch32 = vcpu.aarch32();
        // Only with a signal to look for (`TIF_SIGPENDING`), and only once:
        // the call is forgotten.
        if nr as u32 == u32::MAX || !(sigpending || t.inject.is_some()) {
            return;
        }
        t.ret_nr = Some((u64::MAX, compat));
        vcpu.settle_syscall_return();
        let retval = if aarch32 {
            i64::from(vcpu.reg(0) as u32 as i32)
        } else {
            vcpu.reg(0) as i64
        };
        let thumb = aarch32 && vcpu.rflags() as u32 & crate::abi::arch::arm::signal::CPSR_T != 0;
        let cont = vcpu.pc();
        let restart = cont.wrapping_sub(if thumb { 2 } else { 4 });
        if matches!(
            -retval,
            ERESTARTNOHAND | ERESTARTSYS | ERESTARTNOINTR | ERESTART_RESTARTBLOCK
        ) {
            vcpu.set_reg(0, t.orig_x0);
            vcpu.set_pc(restart);
        }
        t.restart = Some((restart, cont, retval));
    }

    /// arm64: what becomes of a call's readied restart as a handler runs
    /// (`handler` is `Some(SA_RESTART set)`) or none does (`None`): read from
    /// `pc` as it is now, a tracer's change included.
    pub(super) fn a64_restart(
        cx: &mut ServiceCtx,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        handler: Option<bool>,
    ) {
        let Some(t) = cx.cur.ptrace.as_mut() else {
            return;
        };
        let Some((restart, cont, retval)) = t.restart.take() else {
            return;
        };
        if vcpu.pc() != restart {
            return;
        }
        match (-retval, handler) {
            (ERESTARTNOHAND | ERESTART_RESTARTBLOCK, Some(_)) | (ERESTARTSYS, Some(false)) => {
                let eintr = err(Errno::EINTR) as u64;
                let mask = if vcpu.aarch32() {
                    0xffff_ffff
                } else {
                    u64::MAX
                };
                vcpu.set_reg(0, eintr & mask);
                vcpu.set_pc(cont);
            }
            (ERESTART_RESTARTBLOCK, None) if vcpu.aarch32() => {
                vcpu.set_reg(7, crate::abi::arch::arm::NR_RESTART_SYSCALL);
            }
            (ERESTART_RESTARTBLOCK, None) => vcpu.set_reg(8, NR_A64_RESTART_SYSCALL),
            _ => {}
        }
    }
}

// ---- synchronous (fault) signal delivery ----------------------------------
//
// x86-64 `rt_sigframe` the kernel pushes on delivery, and `rt_sigreturn`
// restores. Offsets are into the frame (which starts at the new `rsp`):
//
//   +0    pretcode (return address = sa_restorer)
//   +8    ucontext: uc_flags(+8) uc_link(+16) uc_stack(+24: sp,flags,size)
//         uc_mcontext(+48): the 23 gregs r8..cr2, then fpstate ptr, reserved
//         uc_sigmask(+296)
//   +8 + sizeof(ucontext)   siginfo (128 bytes)
//
// The gregs order matches glibc's `REG_*` indices, so a handler reading
// `uc_mcontext.gregs[REG_RIP]` (JSC does, to inspect/skip its own traps) sees
// the right value.
const UC_OFF: u64 = 8; // ucontext within the frame
/// `__USER_CS` and `__USER_DS`, the 64-bit user code and data selectors.
const USER_CS: u16 = 0x33;
const USER_DS: u16 = 0x2b;
/// `uc_flags`: restore `%ss` exactly as the frame has it.
const UC_STRICT_RESTORE_SS: u64 = 0x4;
const MCTX_OFF: u64 = UC_OFF + 40; // uc_mcontext within the frame
const GREG_COUNT: usize = 23;
/// Byte offset of each greg within `uc_mcontext`, in `REG_*` order.
const REG_RIP: usize = 16;
const REG_EFL: usize = 17;
const REG_CSGSFS: usize = 18;
const REG_RSP: usize = 15;
/// Total ucontext size the kernel writes (gregs + fpstate ptr + reserved[8] +
/// the 8-byte kernel sigmask), rounded so the frame stays laid out like Linux's.
const UCONTEXT_SIZE: u64 = 40 + (GREG_COUNT as u64 * 8) + 8 + 64 + 8;
const SIGINFO_SIZE: u64 = 128;

/// The `ucontext` size the signal frame reserves — exposed for the round-trip
/// test to locate the siginfo that follows it.
#[cfg(test)]
pub(super) fn signal_ucontext_size() -> u64 {
    UCONTEXT_SIZE
}

impl Kernel {
    /// The order the gregs are stored in `uc_mcontext`, expressed as guest
    /// register indices (`RAX=0`,`RCX=1`,…) — `REG_*` on x86-64. `RSP`/`RIP`/
    /// flags are handled separately by the caller.
    const GREG_TO_GPR: [usize; GREG_COUNT] = [
        8, 9, 10, 11, 12, 13, 14, 15, // r8..r15
        7, 6, 5, 3, 2, 0, 1, // rdi rsi rbp rbx rdx rax rcx
        4, // rsp (index 15)
        0, // rip (index 16) — placeholder, written from vcpu.pc()
        0, // eflags (17)
        0, 0, 0, 0, 0, // csgsfs, err, trapno, oldmask, cr2
    ];

    /// Deliver a *synchronous* fault signal to the guest's handler, if one is
    /// installed: build the `rt_sigframe`, block the handler's mask, and point
    /// the vcpu at the handler. Returns `true` when the handler was set up (the
    /// caller resumes the guest into it); `false` when there is no catchable
    /// handler and the fault should stay fatal.
    ///
    /// This is what lets a JIT that deliberately faults — JSC/V8 use `SIGSEGV`
    /// for stack-limit and null checks and to poll for VM interrupts — run at
    /// all: without it every such trap is a hard crash.
    pub(super) fn deliver_fault_signal(
        &self,
        cx: &mut ServiceCtx,
        fault: Fault,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &mut GuestMemory,
    ) -> bool {
        let sig = fault.sig;
        // Debug escape hatch: skip delivery so a fault is fatal and the kernel
        // dumps its context (used to inspect a stack overflow that a guest
        // handler would otherwise catch and hide).
        if crate::env::is_set("NIXVM_NOSIG") {
            return false;
        }
        let act = cx.cur.handlers.get(sig as usize);
        // Only a real, non-default, non-ignore handler is deliverable.
        if act.handler == SIG_DFL || act.handler == SIG_IGN {
            return false;
        }
        // A synchronous fault whose signal is already blocked — e.g. a second
        // fault *inside* the handler — is unrecoverable; Linux forces the
        // default action (terminate). This also stops an infinite deliver→
        // fault→deliver cascade when the handler itself faults.
        if cx.cur.blocked & (1u64 << (sig - 1)) != 0 {
            return false;
        }
        // The handler's uc_sigmask is the *current* blocked mask (restored by
        // rt_sigreturn).
        let si = SiFields {
            code: fault.code,
            addr: fault.addr,
            fault: true,
            trapno: fault.trapno,
            err: fault.err,
            esr: fault.esr,
            ..SiFields::default()
        };
        self.push_sigframe(cx, sig, si, cx.cur.blocked, vcpu, mem)
    }

    /// Deliver an *asynchronous* signal (posted by `kill`/`tgkill`/on-exit
    /// SIGCHLD) to the guest's handler. Returns `false` when there is no real
    /// handler (SIG_DFL/SIG_IGN) so the caller falls back to the default action.
    ///
    /// Unlike a fault, an async signal carries no faulting address; `trapno`,
    /// `si_code` (SI_USER = 0), and `si_addr` are all 0. When a `sigsuspend` is
    /// in progress its saved pre-call mask is the mask to restore on
    /// `rt_sigreturn`; otherwise the current blocked mask is restored.
    pub(super) fn deliver_async_signal(
        &self,
        cx: &mut ServiceCtx,
        sig: u64,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &mut GuestMemory,
    ) -> bool {
        let act = cx.cur.handlers.get(sig as usize);
        if act.handler == SIG_DFL || act.handler == SIG_IGN {
            return false;
        }
        // A sigsuspend restores its pre-call mask when the handler returns; take
        // it so it isn't double-restored by `deliver_pending_signals`.
        let restore = cx.cur.sigsuspend_prev.take().unwrap_or(cx.cur.blocked);
        // Where the syscall instruction is, read before the vcpu leaves it.
        let syscall_pc = vcpu.syscall_ip().wrapping_sub(2);
        // Async delivery happens at a syscall boundary: the (KVM) vcpu is parked
        // at CPL0 on the return trampoline. Collapse that to the logical user
        // state first, so the frame saves the real user rip/rflags (not the
        // trampoline's `sysretq`) and the handler runs at CPL3, not supervisor.
        vcpu.settle_syscall_return();
        // Restarting an `SA_RESTART`-interrupted blocking syscall: rewind the saved
        // rip to the 2-byte `syscall` (or `int $0x80`) instruction so the
        // handler's `rt_sigreturn` re-executes it: it is just before the
        // address the syscall returns to. RAX still holds the syscall number — a
        // restarted syscall skips `set_syscall_ret`.
        //
        // On aarch64 the interpreter never advanced past the `svc #0` for a
        // blocked-then-interrupted syscall (`set_syscall_ret` — which does `pc +=
        // 4` — runs only on completion), so `pc` already sits on the `svc`; no
        // rewind is needed. x8 still holds the syscall number for the re-issue.
        // So does an AArch32 `svc` (2 bytes in Thumb state, 4 in ARM state),
        // with `r7` and `r0` untouched.
        let sa_restart = Some(act.flags & super::SA_RESTART != 0);
        if cx.restart_syscall && self.arch == Arch::X86_64 {
            vcpu.set_pc(syscall_pc);
        } else if self.arch == Arch::X86_64 {
            // A traced call's `-ERESTART*`, as `handle_signal` reads it.
            Self::syscall_restart(cx, vcpu, sa_restart);
        } else if !cx.restart_syscall {
            // arm64: as `arch_do_signal_or_restart` reads it.
            Self::a64_restart(cx, vcpu, sa_restart);
        }
        // Carry the siginfo the sender queued (sigqueue's si_value/si_code, or a
        // sender pid); a bare `kill`/on-exit SIGCHLD leaves it SI_USER (all 0).
        // A real-time signal dequeues one instance FIFO; if more remain queued,
        // re-arm its pending bit so the next boundary delivers the next one.
        let (info, more) = cx.cur.take_siginfo(sig);
        if more {
            cx.cur.pending |= 1u64 << (sig - 1);
        }
        let si = info.map_or(SiFields::default(), |q| SiFields {
            code: u64::from(q.code as u32),
            errno: q.errno,
            addr: 0,
            pid: u64::from(q.pid as u32),
            uid: u64::from(q.uid),
            value: q.value,
            ..SiFields::default()
        });
        self.push_sigframe(cx, sig, si, restore, vcpu, mem)
    }

    /// Build the x86-64 `rt_sigframe` for `sig` on the (alternate or interrupted)
    /// stack, block the handler's mask, and point the vcpu at the handler. Shared
    /// by fault and async delivery; the two differ only in the fault detail
    /// (`trapno`/`err`/`cr2` in `uc_mcontext`, `si_code`/`si_addr` in the
    /// siginfo) and in `restore_mask` (the `uc_sigmask` a later `rt_sigreturn`
    /// restores). Returns `true` when the frame was built and the vcpu
    /// redirected.
    ///
    /// As on Linux (`get_sigframe`), the FPU state goes first, directly below
    /// the red zone and 64-byte aligned, as a legacy `fxsave` image that
    /// `uc_mcontext.fpstate` points at; the frame itself goes below it.
    #[allow(clippy::too_many_lines)]
    fn push_sigframe(
        &self,
        cx: &mut ServiceCtx,
        sig: u64,
        si: SiFields,
        restore_mask: u64,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &mut GuestMemory,
    ) -> bool {
        // A restartable sequence the handler interrupts goes on from its
        // abort handler: that is where the frame returns to (Linux's
        // `rseq_signal_deliver`).
        if let Some(rseq) = cx.cur.rseq {
            Self::rseq_fixup(rseq, vcpu, mem);
        }
        // A 32-bit ARM task gets an ARM frame.
        if self.arch == Arch::Aarch64 && vcpu.aarch32() {
            return self.push_sigframe_arm(cx, sig, &si, restore_mask, vcpu, mem);
        }
        // A Darwin task gets XNU's frame and its trampoline.
        #[cfg(feature = "darwin")]
        if cx.cur.darwin.is_some() {
            // (x86-64: the trap number above the error code.)
            let syndrome = if self.arch == Arch::X86_64 {
                si.trapno << 32 | (si.err & 0xffff_ffff)
            } else {
                si.esr
            };
            let facts = super::darwin::SigFacts {
                code: si.code as i32,
                errno: si.errno,
                pid: si.pid as i32,
                uid: si.uid as u32,
                value: si.value,
                fault: si.fault.then_some((si.addr, syndrome)),
            };
            return self.darwin_push_sigframe(cx, sig, &facts, restore_mask, vcpu, mem);
        }
        if self.arch == Arch::Aarch64 {
            return self.push_sigframe_aarch64(cx, sig, si, restore_mask, vcpu, mem);
        }
        let si_code = si.code;
        let si_addr = si.addr;
        let act = cx.cur.handlers.get(sig as usize);
        // A handler installed through the i386 entry gets an ia32 frame.
        if act.flags & SA_IA32_ABI != 0 {
            return Self::push_sigframe_ia32(cx, sig, &si, restore_mask, vcpu, mem);
        }
        // Choose the stack: the alternate stack if the handler asked for it and
        // one is configured, else just below the current rsp (with the ABI red
        // zone skipped).
        let cur_sp = vcpu.sp();
        // The mode it was in: 32-bit code (`__USER32_CS`) can take a signal too.
        let (user_cs, user_ss) = vcpu.user_segments();
        let (alt_sp, alt_size, alt_flags) = cx.cur.altstack;
        let on_alt = on_altstack(cx.cur.altstack, cur_sp);
        let base = if act.flags & SA_ONSTACK != 0
            && alt_flags & SS_DISABLE == 0
            && alt_size != 0
            && !on_alt
        {
            let Some(top) = alt_sp.checked_add(alt_size) else {
                return false;
            };
            top
        } else {
            cur_sp.saturating_sub(128) // red zone
        };

        // FPU state, as `copy_fpstate_to_sigframe` writes it: the XSAVE area
        // (legacy fxsave region, header, AVX upper halves), its `sw_reserved`
        // bytes (`struct _fpx_sw_bytes`: FP_XSTATE_MAGIC1, extended_size,
        // xfeatures, xstate_size) and FP_XSTATE_MAGIC2 right after the area,
        // 64-byte aligned below the red zone. A backend without XSAVE state
        // passes none: fpstate stays NULL.
        let simd = vcpu.simd_state();
        let (fpstate, below, xstate) = if simd.len() >= crate::vcpu::X86_XSAVE_SIZE {
            let size = crate::vcpu::X86_XSAVE_SIZE as u64;
            let Some(top) = base.checked_sub(size + 4) else {
                return false;
            };
            let fp = top & !63;
            let mut img = simd[..size as usize].to_vec();
            let xfeatures = u64::from_le_bytes(img[512..520].try_into().unwrap());
            img[464..468].copy_from_slice(&FP_XSTATE_MAGIC1.to_le_bytes());
            img[468..472].copy_from_slice(&((size + 4) as u32).to_le_bytes()); // extended_size
            img[472..480].copy_from_slice(&xfeatures.to_le_bytes());
            img[480..484].copy_from_slice(&(size as u32).to_le_bytes()); // xstate_size
            img.extend_from_slice(&FP_XSTATE_MAGIC2.to_le_bytes());
            if mem.write(fp, &img).is_err() {
                return false;
            }
            (fp, fp, true)
        } else {
            (0, base, false)
        };

        // Frame layout: reserve the whole frame, then 16-align so that at the
        // handler's first instruction rsp+8 is 16-aligned (as after a `call`).
        let frame_size = UC_OFF + UCONTEXT_SIZE + SIGINFO_SIZE;
        let Some(frame) = below
            .checked_sub(frame_size)
            .and_then(|p| (p & !15).checked_sub(8))
        else {
            return false;
        };

        // Saved register file → uc_mcontext.gregs.
        let mut wrote_ok = true;
        let mut put = |off: u64, v: u64| {
            wrote_ok &= mem.write(frame + off, &v.to_le_bytes()).is_ok();
        };
        put(0, act.restorer); // pretcode
        // uc_flags: UC_SIGCONTEXT_SS | UC_STRICT_RESTORE_SS, as Linux's 64-bit
        // frames, plus UC_FP_XSTATE when the FPU image is an XSAVE area.
        put(UC_OFF, 0x6 | u64::from(xstate));
        put(UC_OFF + 8, 0); // uc_link
        put(UC_OFF + 16, alt_sp); // uc_stack.ss_sp
        put(UC_OFF + 24, alt_flags | u64::from(on_alt)); // ss_flags (+ padded size)
        put(UC_OFF + 32, alt_size); // ss_size
        for (i, &gpr) in Self::GREG_TO_GPR.iter().enumerate() {
            #[allow(clippy::match_same_arms)]
            // each greg is a distinct field that happens to share a value
            let v = match i {
                REG_RSP => cur_sp,
                REG_RIP => vcpu.pc(),
                REG_EFL => vcpu.rflags(),
                // cs, gs=fs=0, ss (UC_SIGCONTEXT_SS).
                REG_CSGSFS => u64::from(user_cs) | u64::from(user_ss) << 48,
                19 => si.err,       // err (#PF error code)
                20 => si.trapno,    // trapno (#PF / #UD / #BP; 0 for async)
                21 => restore_mask, // oldmask
                22 => {
                    if si.fault {
                        si_addr
                    } else {
                        0
                    }
                } // cr2
                _ => vcpu.reg(gpr),
            };
            put(MCTX_OFF + (i as u64) * 8, v);
        }
        put(MCTX_OFF + (GREG_COUNT as u64) * 8, fpstate); // uc_mcontext.fpstate
        put(UC_OFF + 296, restore_mask); // uc_sigmask (kernel 8-byte)

        // siginfo: si_signo, si_errno, si_code, then the mode-specific union at
        // offset 16. A fault carries si_addr there (SIGSEGV/SIGILL/SIGBUS); an
        // async signal carries the sending pid/uid and the sigqueue value
        // instead (the `_sigfault` and `_rt` arms of the `_sifields` union
        // overlap).
        let si_base = frame + UC_OFF + UCONTEXT_SIZE;
        put(
            si_base - frame,
            (sig & 0xffff_ffff) | u64::from(si.errno as u32) << 32,
        ); // si_signo, si_errno
        put(si_base - frame + 8, si_code & 0xffff_ffff); // si_code
        if si.fault {
            put(si_base - frame + 16, si_addr); // _sigfault: si_addr
        } else {
            // _rt: si_pid @16, si_uid @20, si_value @24 (8-byte union).
            put(
                si_base - frame + 16,
                (si.pid & 0xffff_ffff) | (si.uid << 32),
            );
            put(si_base - frame + 24, si.value);
        }

        if !wrote_ok {
            return false; // couldn't build the frame (guest stack unusable)
        }

        if crate::env::is_set("NIXVM_SIGTRACE") {
            let hb = mem.read_vec(act.handler, 8).unwrap_or_default();
            self.trace_line(format!(
                "[sig] deliver sig={sig} fault={si_addr:#x} pc={:#x} -> handler={:#x} restorer={:#x} frame={frame:#x} onstack={} handler_bytes={:02x?}",
                vcpu.pc(),
                act.handler,
                act.restorer,
                act.flags & SA_ONSTACK != 0,
                hb,
            ));
        }
        // Enter the handler: SysV entry regs, masked signals, redirected pc/sp.
        vcpu.set_reg(7, sig); // rdi = signum
        vcpu.set_reg(6, si_base); // rsi = &siginfo
        vcpu.set_reg(2, frame + UC_OFF); // rdx = &ucontext
        vcpu.set_reg(0, 0); // rax cleared, per the SysV entry convention
        // The handler starts with the direction, resume and trap flags clear
        // (Linux's `handle_signal`); the frame keeps them. A program
        // single-stepping itself with TF would otherwise trap again on the
        // handler's first instruction, with SIGTRAP blocked: killed.
        const DF_RF_TF: u64 = (1 << 10) | (1 << 16) | (1 << 8);
        vcpu.set_rflags(vcpu.rflags() & !DF_RF_TF);
        // The handler is 64-bit code: `__USER_CS` and `__USER_DS`, whatever
        // the interrupted code ran in.
        vcpu.set_user_segments(USER_CS, USER_DS);
        vcpu.set_sp(frame);
        vcpu.set_pc(act.handler);
        Self::enter_handler_mask(cx, sig);
        true
    }

    /// Block the handler's mask on entry, and the signal itself *unless*
    /// `SA_NODEFER` — without honoring SA_NODEFER a handler that re-raises its
    /// own signal could never re-enter, and (with our redelivery loop)
    /// deadlocks. `SA_RESETHAND` (one-shot) resets the disposition to SIG_DFL
    /// on entry, so a second delivery takes the default action (`signal()`).
    pub(super) fn enter_handler_mask(cx: &mut ServiceCtx, sig: u64) {
        let act = cx.cur.handlers.get(sig as usize);
        cx.cur.blocked |= act.mask;
        if act.flags & SA_NODEFER == 0 {
            cx.cur.blocked |= 1u64 << (sig - 1);
        }
        if act.flags & SA_RESETHAND != 0 {
            cx.cur
                .handlers
                .set(sig as usize, super::SigAction::default());
        }
    }

    /// A `sigreturn` whose frame can't be read (or, on arm64, isn't one):
    /// `SIGSEGV`, forced as Linux's `signal_fault` and
    /// `arm64_notify_segfault` force it (`force_sig`): a task that blocks or
    /// ignores the signal dies of it all the same, its action back at the
    /// default. Left ignored, it went on after a `sigreturn` that restored
    /// nothing.
    pub(super) fn bad_sigframe(cx: &mut ServiceCtx) {
        let bit = 1 << (SIGSEGV - 1);
        if cx.cur.blocked & bit != 0 || cx.cur.handlers.get(SIGSEGV).handler == SIG_IGN {
            cx.cur.handlers.set(SIGSEGV, super::SigAction::default());
        }
        cx.cur.pending |= bit;
        cx.cur.blocked &= !bit;
    }

    /// `rt_sigreturn` — restore the context the handler was entered with. The
    /// frame is at `rsp - 8` (the handler's trampoline `ret`'d off `pretcode`),
    /// so `uc_mcontext` is at a fixed offset below the current `rsp`. The FPU
    /// image `uc_mcontext.fpstate` points at (if any) restores the XMM file.
    ///
    /// A frame that can't be read is a forced `SIGSEGV` with the registers
    /// as they are, as `arch/x86/kernel/signal_64.c` has it: the signal mask
    /// and `uc_flags` are read first, the mask is set, then the saved
    /// registers are read whole (`restore_sigcontext` copies the
    /// `sigcontext` up to `reserved1`) and an FPU image that is named but
    /// unreadable fails the return after they are restored. (What couldn't
    /// be read was taken for zeros: the task went on from address 0 with
    /// every register cleared.)
    #[allow(clippy::unused_self)]
    pub(super) fn sys_rt_sigreturn(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &GuestMemory,
    ) {
        if self.arch == Arch::Aarch64 {
            return self.sys_rt_sigreturn_aarch64(cx, vcpu, mem);
        }
        // `rt_sigreturn` arrives as a syscall: the (KVM) vcpu is parked at CPL0 on
        // the return trampoline. Collapse it to CPL3 user mode now; the explicit
        // rip/sp/rflags restores below then overwrite the rip/rflags this set from
        // `rcx`/`r11` with the handler's saved context, leaving the guest resuming
        // the interrupted user code at user privilege rather than supervisor.
        vcpu.settle_syscall_return();
        // On entry to the restorer, rsp pointed at pretcode; its `ret` popped 8,
        // so uc_mcontext is at rsp + (MCTX_OFF - 8).
        let mctx = vcpu.sp().wrapping_add(MCTX_OFF - 8);
        let uc = mctx.wrapping_sub(MCTX_OFF - UC_OFF);
        let (Ok(mask), Ok(uc_flags)) = (mem.read_u64(uc.wrapping_add(296)), mem.read_u64(uc))
        else {
            return Self::bad_sigframe(cx);
        };
        // Restore the signal mask the handler ran under (uc_sigmask):
        // SIGKILL and SIGSTOP can't be blocked.
        cx.cur.blocked = mask & !((1 << 8) | (1 << 18));
        // The registers and the FPU image's address: 24 words.
        let mut saved = [0u8; (GREG_COUNT + 1) * 8];
        if mem.read(mctx, &mut saved).is_err() {
            return Self::bad_sigframe(cx);
        }
        let read = |i: usize| u64::from_le_bytes(saved[i * 8..i * 8 + 8].try_into().unwrap());
        for (i, &gpr) in Self::GREG_TO_GPR.iter().enumerate() {
            match i {
                REG_RSP | REG_RIP | REG_EFL | REG_CSGSFS | 19 | 20 | 21 | 22 => {}
                _ => vcpu.set_reg(gpr, read(i)),
            }
        }
        vcpu.set_sp(read(REG_RSP));
        vcpu.set_rflags(read(REG_EFL));
        vcpu.set_pc(read(REG_RIP));
        // `%cs` and `%ss`, at CPL 3: back to 32-bit code if that is where the
        // signal came. Without `UC_STRICT_RESTORE_SS` a 64-bit return gets a
        // usable `%ss` whatever the frame says (`force_valid_ss`). A selector
        // that can't be loaded leaves the task in 64-bit mode.
        let segs = read(REG_CSGSFS);
        let cs = (segs as u16) | 3;
        let mut ss = ((segs >> 48) as u16) | 3;
        let strict_ss = uc_flags & UC_STRICT_RESTORE_SS != 0;
        if !strict_ss && cs == USER_CS && !vcpu.set_user_segments(cs, ss) {
            ss = USER_DS;
        }
        if !vcpu.set_user_segments(cs, ss) {
            vcpu.set_user_segments(USER_CS, USER_DS);
        }
        // The FPU image (a NULL fpstate means "no FPU state", as on Linux):
        // the whole XSAVE area when both magics check out (`check_xstate_in_
        // sigframe`), else only the legacy fxsave region — `fxrstor`, the
        // extended components reset.
        let fpstate = read(GREG_COUNT);
        if fpstate != 0 {
            let Ok(legacy) = mem.read_vec(fpstate, FXSAVE_SIZE as usize) else {
                return Self::bad_sigframe(cx);
            };
            let word = |o: usize| u32::from_le_bytes(legacy[o..o + 4].try_into().unwrap());
            let xsize = u64::from(word(480));
            let full = word(464) == FP_XSTATE_MAGIC1
                && xsize >= crate::vcpu::X86_XSAVE_SIZE as u64
                && u64::from(word(468)) == xsize + 4
                && mem.read_u32(fpstate + xsize).ok() == Some(FP_XSTATE_MAGIC2);
            match mem.read_vec(fpstate, crate::vcpu::X86_XSAVE_SIZE) {
                Ok(area) if full => vcpu.set_simd_state(&area),
                _ => vcpu.set_simd_state(&legacy),
            }
        }
        // The alternate stack is the frame's too (`restore_altstack`).
        if mem.read_u64_pair(uc.wrapping_add(16)).is_err()
            || mem.read_u64(uc.wrapping_add(32)).is_err()
        {
            Self::bad_sigframe(cx);
        }
    }

    /// Build the aarch64 `rt_sigframe` on the (alternate or interrupted) stack,
    /// block the handler's mask, and point the vcpu at the handler. The aarch64
    /// ABI is the mirror of the x86-64 [`Self::push_sigframe`]: the frame is
    /// `{ siginfo_t info; struct ucontext uc; }` (siginfo *first*) with the
    /// unwinder's `frame_record` above it, the handler is entered with
    /// `x0=signo`, `x1=&info`, `x2=&uc`, `x29=&frame_record`,
    /// `x30(lr)=sa_restorer`, `sp=frame`, and `pc=handler` (AAPCS64), and the
    /// saved GPRs/sp/pc/pstate live in `uc.uc_mcontext` (a `struct
    /// sigcontext`). Offsets are the arm64 UAPI (`asm/sigcontext.h`,
    /// `asm/ucontext.h`): `uc_mcontext` is at +176 within the ucontext (the
    /// sigcontext is 16-byte aligned), and within the sigcontext `regs[0]` is
    /// at +8, `sp` at +256, `pc` at +264, `pstate` at +272 and `__reserved` at
    /// +288.
    ///
    /// `__reserved` carries the records Linux's `setup_sigframe` writes: an
    /// `fpsimd_context` (FPSR, FPCR, V0–V31 — Go's SIGURG preemption and any
    /// handler doing FP math depend on it being restored), an `esr_context`
    /// when the fault has a syndrome, and the null terminator.
    #[allow(clippy::unused_self)]
    fn push_sigframe_aarch64(
        &self,
        cx: &mut ServiceCtx,
        sig: u64,
        si: SiFields,
        restore_mask: u64,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &mut GuestMemory,
    ) -> bool {
        let act = cx.cur.handlers.get(sig as usize);
        let cur_sp = vcpu.sp();
        let (alt_sp, alt_size, alt_flags) = cx.cur.altstack;
        // aarch64 has no ABI red zone: build directly below the current sp (or on
        // the alternate stack if the handler asked for one and it's enabled).
        let on_alt = on_altstack(cx.cur.altstack, cur_sp);
        let base = if act.flags & SA_ONSTACK != 0
            && alt_flags & SS_DISABLE == 0
            && alt_size != 0
            && !on_alt
        {
            let Some(top) = alt_sp.checked_add(alt_size) else {
                return false;
            };
            top
        } else {
            cur_sp
        };

        // As `get_sigframe`: the 16-byte frame record (fp, lr) first, then the
        // `rt_sigframe` 16-aligned below it.
        let Some(top) = base.checked_sub(16) else {
            return false;
        };
        let frame_record = top & !15;
        let Some(bottom) = frame_record.checked_sub(AA64_SIGFRAME_SIZE) else {
            return false;
        };
        let frame = bottom & !15;
        let uc = frame + AA64_SIGINFO_SIZE;
        let mctx = uc + AA64_UC_MCONTEXT_OFF; // struct sigcontext

        let mut ok = true;
        let mut put = |addr: u64, v: u64| {
            ok &= mem.write(addr, &v.to_le_bytes()).is_ok();
        };
        // siginfo_t: si_signo@0, si_errno@4, si_code@8, then the union at @16.
        // A fault carries si_addr; an async signal carries si_pid/si_uid/si_value.
        put(
            frame,
            (sig & 0xffff_ffff) | u64::from(si.errno as u32) << 32,
        ); // si_signo, si_errno
        put(frame + 8, si.code & 0xffff_ffff); // si_code
        if si.fault {
            put(frame + 16, si.addr); // _sigfault: si_addr
        } else {
            put(frame + 16, (si.pid & 0xffff_ffff) | (si.uid << 32)); // _rt: si_pid/si_uid
            put(frame + 24, si.value); // si_value
        }
        // ucontext: uc_flags@0, uc_link@8, uc_stack{ss_sp@16,ss_flags@24,ss_size@32},
        // uc_sigmask@40 (kernel 8-byte set), then uc_mcontext at +176.
        put(uc, 0); // uc_flags
        put(uc + 8, 0); // uc_link
        put(uc + 16, alt_sp); // uc_stack.ss_sp
        put(uc + 24, alt_flags | u64::from(on_alt)); // ss_flags (+ pad)
        put(uc + 32, alt_size); // ss_size
        put(uc + 40, restore_mask); // uc_sigmask
        // uc_mcontext (struct sigcontext): fault_address@0, regs[0..31]@8, sp@256,
        // pc@264, pstate@272, then the 4K __reserved record area at @288.
        put(mctx, if si.fault { si.addr } else { 0 }); // fault_address
        for i in 0..31u64 {
            put(mctx + 8 + i * 8, vcpu.reg(i as usize)); // x0..x30
        }
        put(mctx + 256, cur_sp); // sp
        put(mctx + 264, vcpu.pc()); // pc
        put(mctx + 272, vcpu.rflags()); // pstate (NZCV)
        let mut rec = mctx + AA64_RESERVED_OFF;
        let simd = vcpu.simd_state();
        if simd.len() >= FPSIMD_PAYLOAD as usize {
            // struct fpsimd_context: head{magic,size} then fpsr, fpcr, vregs.
            put(rec, FPSIMD_MAGIC | (FPSIMD_CONTEXT_SIZE << 32));
            let payload = simd[..FPSIMD_PAYLOAD as usize].as_chunks::<8>().0;
            for (i, word) in payload.iter().enumerate() {
                put(rec + 8 + 8 * i as u64, u64::from_le_bytes(*word));
            }
            rec += FPSIMD_CONTEXT_SIZE;
        }
        if si.fault && si.esr != 0 {
            put(rec, ESR_MAGIC | (ESR_CONTEXT_SIZE << 32)); // struct esr_context
            put(rec + 8, si.esr);
            rec += ESR_CONTEXT_SIZE;
        }
        put(rec, 0); // terminator: magic = 0, size = 0
        put(rec + 8, 0);
        // Unwinder frame record (`next_frame`): the interrupted x29/x30.
        put(frame_record, vcpu.reg(29));
        put(frame_record + 8, vcpu.reg(30));

        if !ok {
            return false; // couldn't build the frame (guest stack unusable)
        }

        if crate::env::is_set("NIXVM_SIGTRACE") {
            let hb = mem.read_vec(act.handler, 8).unwrap_or_default();
            self.trace_line(format!(
                "[sig] deliver(aa64) sig={sig} pc={:#x} -> handler={:#x} restorer={:#x} frame={frame:#x} handler_bytes={:02x?}",
                vcpu.pc(),
                act.handler,
                act.restorer,
                hb,
            ));
        }
        // The return path: `sa_restorer` with SA_RESTORER, else the
        // `rt_sigreturn` trampoline (Linux's vDSO sigtramp).
        let restorer = if act.flags & SA_RESTORER != 0 && act.restorer != 0 {
            act.restorer
        } else {
            match self.aa64_sigtramp(cx, mem) {
                Some(t) => t,
                None => return false,
            }
        };
        // Enter the handler: AAPCS64 argument regs, lr = restorer, sp/pc redirected.
        vcpu.set_reg(0, sig); // x0 = signo
        vcpu.set_reg(1, frame); // x1 = &siginfo
        vcpu.set_reg(2, uc); // x2 = &ucontext
        vcpu.set_reg(29, frame_record); // x29 = fp
        vcpu.set_reg(30, restorer); // x30 = lr
        vcpu.set_sp(frame);
        vcpu.set_pc(act.handler);
        Self::enter_handler_mask(cx, sig);
        true
    }

    /// The arm64 `rt_sigreturn` trampoline (`mov x8, #139; svc #0`) for
    /// handlers installed without `SA_RESTORER` (every one glibc installs):
    /// the vDSO's `__kernel_rt_sigreturn`, as on Linux, which is in the
    /// address space from the start. A page of its own was mapped for it at
    /// a task's first signal instead, wherever the next `mmap` would have
    /// gone: a hole the program had just made with `munmap` was a mapping
    /// again, with the trampoline in it, and each thread whose creator had
    /// taken no signal yet got another such page. That page is still what a
    /// task gets whose vDSO has no trampoline there (one carried over from
    /// a snapshot of another nixvm's).
    fn aa64_sigtramp(&self, cx: &mut ServiceCtx, mem: &mut GuestMemory) -> Option<u64> {
        const TRAMP: [u8; 8] = [0x68, 0x11, 0x80, 0xd2, 0x01, 0x00, 0x00, 0xd4];
        let is_tramp = |mem: &GuestMemory, t: u64| {
            mem.can_exec(t) && mem.read_vec(t, 8).is_ok_and(|b| b == TRAMP)
        };
        let vdso = crate::vcpu::ctrl::VDSO_VA + crate::vcpu::vdso::RT_SIGRETURN_AARCH64;
        if is_tramp(mem, vdso) {
            return Some(vdso);
        }
        let t = cx.cur.sigtramp;
        if t != 0 && is_tramp(mem, t) {
            return Some(t);
        }
        let page = {
            let mut sh = self.shared.lock().unwrap();
            sh.arena(cx).alloc(PAGE_SIZE)?
        };
        mem.map(page, PAGE_SIZE, Prot::rx()).ok()?;
        mem.write_init(page, &TRAMP).ok()?;
        cx.cur.sigtramp = page;
        Some(page)
    }

    /// aarch64 `rt_sigreturn` — the mirror of [`Self::sys_rt_sigreturn`]. The
    /// restorer trampoline (`mov x8,#139; svc #0`) never touched `sp`, so it still
    /// points at the `rt_sigframe` base; restore the GPRs/sp/pc/pstate and the
    /// signal mask from `uc.uc_mcontext` / `uc.uc_sigmask`, and the FP/SIMD
    /// registers from the `fpsimd_context` record in `__reserved` (walked like
    /// Linux's `parse_user_sigframe`: records until the null terminator).
    ///
    /// A forced `SIGSEGV`, as `arch/arm64/kernel/signal.c` answers, for a
    /// stack pointer off a 16-byte boundary, a frame that can't be read
    /// (`restore_sigframe`: the mask, then the registers), records that
    /// aren't well formed or of a kind there is no state for
    /// (`parse_user_sigframe`), and one with no `fpsimd_context` or one
    /// that can't be read. (What couldn't be read was taken for zeros: the
    /// task went on from address 0 with every register cleared.)
    #[allow(clippy::unused_self)]
    fn sys_rt_sigreturn_aarch64(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &GuestMemory,
    ) {
        let frame = vcpu.sp();
        if frame & 15 != 0 {
            return Self::bad_sigframe(cx);
        }
        let uc = frame.wrapping_add(AA64_SIGINFO_SIZE);
        let mctx = |off: u64| uc.wrapping_add(AA64_UC_MCONTEXT_OFF).wrapping_add(off);
        // The mask is set when it can be read, whatever comes after.
        let mask = mem.read_u64(uc.wrapping_add(40)); // uc_sigmask
        if let Ok(mask) = mask {
            cx.cur.blocked = mask & !((1 << 8) | (1 << 18));
        }
        // regs[31], sp, pc, pstate: 34 words from `regs`.
        let mut saved = [0u8; 34 * 8];
        if mask.is_err() || mem.read(mctx(8), &mut saved).is_err() {
            return Self::bad_sigframe(cx);
        }
        let word = |i: usize| u64::from_le_bytes(saved[i * 8..i * 8 + 8].try_into().unwrap());
        for i in 0..31 {
            vcpu.set_reg(i, word(i)); // x0..x30
        }
        vcpu.set_sp(word(31));
        vcpu.set_rflags(word(33)); // pstate before pc, order is immaterial
        vcpu.set_pc(word(32));
        // The records of `__reserved`: an `fpsimd_context` (once), an
        // `esr_context` (ignored), the terminator.
        let (mut off, end) = (AA64_RESERVED_OFF, AA64_RESERVED_OFF + 4096);
        let mut fpsimd = None;
        loop {
            if end - off < 8 {
                return Self::bad_sigframe(cx);
            }
            let Ok(head) = mem.read_u64(mctx(off)) else {
                return Self::bad_sigframe(cx);
            };
            let (magic, size) = (head & 0xffff_ffff, head >> 32);
            if magic == 0 && size == 0 {
                break;
            }
            let known = match magic {
                FPSIMD_MAGIC => fpsimd.replace((off, size)).is_none(),
                ESR_MAGIC => true,
                _ => false,
            };
            if !known || size < 8 || size % 16 != 0 || end - off < size {
                return Self::bad_sigframe(cx);
            }
            off += size;
        }
        let state = match fpsimd {
            Some((at, FPSIMD_CONTEXT_SIZE)) => mem.read_vec(mctx(at + 8), FPSIMD_PAYLOAD as usize),
            _ => return Self::bad_sigframe(cx),
        };
        match state {
            Ok(state) => vcpu.set_simd_state(&state),
            Err(_) => return Self::bad_sigframe(cx),
        }
        // The alternate stack is the frame's too (`restore_altstack`).
        if mem.read_u64_pair(uc.wrapping_add(16)).is_err()
            || mem.read_u64(uc.wrapping_add(32)).is_err()
        {
            Self::bad_sigframe(cx);
        }
    }
}

/// `sizeof(struct _fpstate)` without XSAVE extensions — the legacy `fxsave`
/// image an x86-64 frame's `uc_mcontext.fpstate` points at.
const FXSAVE_SIZE: u64 = 512;
/// `struct _fpx_sw_bytes.magic1`: the fpstate is an XSAVE area.
const FP_XSTATE_MAGIC1: u32 = 0x4650_5853;
/// The word Linux appends right after the XSAVE area.
const FP_XSTATE_MAGIC2: u32 = 0x4650_5845;

// aarch64 signal-frame geometry (arm64 UAPI `asm/sigcontext.h` + `asm/ucontext.h`).
/// `sizeof(siginfo_t)` — the frame's leading member.
const AA64_SIGINFO_SIZE: u64 = 128;
/// Byte offset of `uc_mcontext` (a `struct sigcontext`) within `struct ucontext`:
/// uc_flags(8)+uc_link(8)+uc_stack(24)=40, uc_sigmask + `__unused` padding fills
/// to a 1024-bit set (128 bytes) → 168, rounded up to the sigcontext's 16-byte
/// alignment (its `__reserved` is `__aligned(16)`) → 176.
const AA64_UC_MCONTEXT_OFF: u64 = 176;
/// Offset of `__reserved` within the sigcontext: fault_address(8)+regs[31](248)
/// +sp(8)+pc(8)+pstate(8)=280, rounded to 16.
const AA64_RESERVED_OFF: u64 = 288;
/// `sizeof(struct sigcontext)`: the fixed part plus the 4096-byte `__reserved`.
const AA64_SIGCONTEXT_SIZE: u64 = AA64_RESERVED_OFF + 4096;
/// `sizeof(struct rt_sigframe)` = siginfo + ucontext.
const AA64_SIGFRAME_SIZE: u64 = AA64_SIGINFO_SIZE + AA64_UC_MCONTEXT_OFF + AA64_SIGCONTEXT_SIZE;
/// `FPSIMD_MAGIC` and `sizeof(struct fpsimd_context)` (8 head + fpsr + fpcr +
/// 32 × 16 vregs, 16-aligned).
const FPSIMD_MAGIC: u64 = 0x4650_8001;
const FPSIMD_CONTEXT_SIZE: u64 = 528;
/// The record past its 8-byte head: fpsr(4) + fpcr(4) + vregs(512) — exactly
/// the layout [`crate::vcpu::Vcpu::simd_state`] returns on arm64.
const FPSIMD_PAYLOAD: u64 = 520;
/// `ESR_MAGIC` and `sizeof(struct esr_context)`.
const ESR_MAGIC: u64 = 0x4553_5201;
const ESR_CONTEXT_SIZE: u64 = 16;

/// Signals whose default disposition is to be ignored.
fn is_default_ignored(sig: u64) -> bool {
    const SIGCHLD: u64 = 17;
    const SIGCONT: u64 = 18;
    const SIGURG: u64 = 23;
    const SIGWINCH: u64 = 28;
    matches!(sig, SIGCHLD | SIGCONT | SIGURG | SIGWINCH)
}

/// Apply the *job-control* side effects of posting `sig` to `info`, on top of
/// the pending bit the caller already set. Posting SIGCONT cancels any pending
/// (not-yet-delivered) stop and, if the task is `Stopped`, resumes it — flipping
/// it back to `Running`, latching a "continued" event for its parent's
/// `wait4(WCONTINUED)`, and unparking it. Posting a stop signal conversely
/// cancels a pending SIGCONT (they annihilate). Returns `Some(ppid)` when the
/// task was resumed from `Stopped`, so the caller can notify that parent.
pub(super) fn apply_stop_cont(info: &mut super::ProcInfo, sig: u64) -> Option<i32> {
    if sig == SIGCONT {
        info.pending &= !STOP_SIG_BITS; // a pending stop is cancelled by SIGCONT
        // So is one a tracer has yet to pass on.
        if let Some(t) = info.ptrace.as_mut() {
            t.stop_dequeued = false;
        }
        Kernel::ptrace_trap_notify(info);
        if matches!(info.run, RunState::Stopped(_)) {
            info.run = RunState::Running;
            info.continued = true;
            info.stop_reported = false;
            info.parked = false;
            return Some(info.ppid);
        }
    } else if is_stop_signal(sig) {
        info.pending &= !CONT_SIG_BIT; // a pending SIGCONT is cancelled by a stop
    } else if sig == SIGKILL && matches!(info.run, RunState::Stopped(_)) {
        // `SIGKILL` wakes a stopped task to die (no "continued" event): it
        // was left stopped, so one stopped inside a call never went.
        info.run = RunState::Running;
        info.parked = false;
    }
    None
}

/// Post SIGCHLD to the parent `ppid` and unpark it (so its `wait4`/`waitid`
/// wakes to report a child's stop/continue). Used by [`Kernel::post_signal`],
/// which already holds the kernel lock (`sh`) and has the caller checked out
/// into `cx.cur` — the parent may be either, so both are searched.
pub(super) fn notify_parent(sh: &mut Shared, cx: &mut ServiceCtx, ppid: i32) {
    if cx.cur.pid == ppid {
        cx.cur.raise(SIGCHLD);
        return;
    }
    for slot in sh.procs.iter_mut().flatten() {
        if slot.info.pid == ppid {
            slot.info.raise(SIGCHLD);
            slot.info.parked = false;
            return;
        }
    }
}

/// The most signals queued with their info across the whole VM, whatever a
/// privileged guest makes of `RLIMIT_SIGPENDING` (Linux charges each to its
/// memory cgroup): each one is host memory.
pub(super) const MOST_QUEUED_SIGNALS: usize = 1 << 16;

/// The tasks of the VM: the caller, which may still have a slot of its own
/// (the SMP scheduler keeps it), counted once, as itself.
fn all_tasks<'a>(
    sh: &'a Shared,
    cx: &'a ServiceCtx,
) -> impl Iterator<Item = &'a super::ProcInfo> + Clone {
    let others = sh
        .procs
        .iter()
        .flatten()
        .map(|s| &s.info)
        .filter(|p| p.pid != cx.cur.pid);
    std::iter::once(&cx.cur).chain(others)
}

/// Whether the VM has [`MOST_QUEUED_SIGNALS`] queued already.
fn vm_sigqueue_full(sh: &Shared, cx: &ServiceCtx) -> bool {
    all_tasks(sh, cx)
        .map(super::ProcInfo::queued_signals)
        .sum::<usize>()
        >= MOST_QUEUED_SIGNALS
}

/// `RLIMIT_SIGPENDING`: whether the user owning task `pid` already has as many
/// signals queued as the task's limit allows, or the VM as many as it may
/// hold. Like Linux, only signals a process queued itself (`sigqueue`,
/// negative `si_code`) are refused for it; `kill` and the kernel's own
/// signals always get through.
fn sigqueue_full(sh: &Shared, cx: &ServiceCtx, pid: i32) -> bool {
    let tasks = || all_tasks(sh, cx);
    let Some(target) = tasks().find(|p| p.pid == pid) else {
        return false;
    };
    let limit = target.rlimits.soft(super::sys_misc::RLIMIT_SIGPENDING);
    let uid = target.creds.ruid;
    let queued: usize = tasks()
        .filter(|p| p.creds.ruid == uid)
        .map(super::ProcInfo::queued_signals)
        .sum();
    queued as u64 >= limit || vm_sigqueue_full(sh, cx)
}

// ---- ia32 signal frames ----------------------------------------------------
//
// A handler installed through the i386 entry (`SA_IA32_ABI`) gets Linux's ia32
// frame (`arch/x86/kernel/signal_32.c`), in 32-bit mode: a `sigframe_ia32`
// `{ pretcode, sig, sigcontext_32 sc, _fpstate_32 (unused), extramask,
// retcode[8] }`, or with `SA_SIGINFO` an `rt_sigframe_ia32` `{ pretcode, sig,
// pinfo, puc, compat_siginfo info, ucontext_ia32 uc, retcode[8] }`. The FPU
// state goes above the frame: the `fsave`-format header (`struct
// fregs_state`, 112 bytes) the `sigcontext`'s `fpstate` points at, then the
// `fxsave`/XSAVE area, 64-byte aligned, as `copy_fpstate_to_sigframe` writes
// it for an ia32 frame.

/// `sizeof(struct sigcontext_32)`.
const SC32_SIZE: u64 = 88;
/// `sizeof(struct fregs_state)`, the `fsave` header ahead of the `fxsave`
/// area.
const FREGS_SIZE: u64 = 112;
/// `sizeof(struct sigframe_ia32)` and `sizeof(struct rt_sigframe_ia32)`.
const SIGFRAME32_SIZE: u64 = 8 + SC32_SIZE + 624 + 4 + 8;
const RT_SIGFRAME32_SIZE: u64 = 16 + 128 + UCONTEXT32_SIZE + 8;
/// `sizeof(struct ucontext_ia32)`: flags, link, stack (12), mcontext,
/// sigmask (8).
const UCONTEXT32_SIZE: u64 = 20 + SC32_SIZE + 8;
/// `SA_SIGINFO`.
const SA_SIGINFO: u64 = 4;
/// The flags a `sigreturn` takes back from the frame (`FIX_EFLAGS`): AC,
/// OF, DF, TF, SF, ZF, AF, PF, CF, RF.
const FIX_EFLAGS: u64 =
    0x4_0000 | 0x800 | 0x400 | 0x100 | 0x80 | 0x40 | 0x10 | 0x4 | 0x1 | 0x1_0000;
/// `__USER32_CS`.
const USER32_CS: u16 = 0x23;

/// The `i387` tag word (two bits a register) from an `fxsave` image's
/// abridged one (`twd_fxsr_to_i387`).
fn twd_fxsr_to_i387(fx: &[u8]) -> u32 {
    let swd = u16::from_le_bytes([fx[2], fx[3]]);
    let tos = usize::from((swd >> 11) & 7);
    let abridged = fx[4];
    let mut ret = 0xffff_0000u32;
    for i in 0..8 {
        let tag = if abridged & (1 << i) != 0 {
            let st = (i + 8 - tos) & 7;
            let r = &fx[32 + st * 16..32 + st * 16 + 10];
            let exp = u16::from_le_bytes([r[8], r[9]]) & 0x7fff;
            let mant = u64::from_le_bytes(r[..8].try_into().unwrap());
            match exp {
                0 if mant == 0 => 1,
                0 | 0x7fff => 2,
                _ if mant >> 63 == 0 => 2,
                _ => 0,
            }
        } else {
            3
        };
        ret |= tag << (2 * i);
    }
    ret
}

/// The `fsave` header (`struct fregs_state`, 112 bytes) for an `fxsave`
/// image, as `convert_from_fxsr` and `save_fsave_header` write it: control,
/// status and tag words, the last instruction and operand, the eight
/// registers in their 10-byte form, the status again and the `fxsr` magic
/// (0: an `fxsave` image follows).
pub(super) fn fsave_header(fx: &[u8], cs: u16, ds: u16) -> [u8; 112] {
    let mut h = [0u8; 112];
    let w32 = |h: &mut [u8; 112], o: usize, v: u32| h[o..o + 4].copy_from_slice(&v.to_le_bytes());
    let cwd = u32::from(u16::from_le_bytes([fx[0], fx[1]]));
    let swd = u32::from(u16::from_le_bytes([fx[2], fx[3]]));
    w32(&mut h, 0, cwd | 0xffff_0000);
    w32(&mut h, 4, swd | 0xffff_0000);
    w32(&mut h, 8, twd_fxsr_to_i387(fx));
    w32(
        &mut h,
        12,
        u32::from_le_bytes(fx[8..12].try_into().unwrap()),
    ); // fip
    // A 64-bit kernel's `fcs` is the task's `%cs` alone: the `fxsave`
    // image (64-bit format) has no selector, and the opcode isn't put in.
    w32(&mut h, 16, u32::from(cs)); // fcs
    w32(
        &mut h,
        20,
        u32::from_le_bytes(fx[16..20].try_into().unwrap()),
    ); // foo
    w32(&mut h, 24, 0xffff_0000 | u32::from(ds)); // fos
    for i in 0..8 {
        h[28 + i * 10..38 + i * 10].copy_from_slice(&fx[32 + i * 16..42 + i * 16]);
    }
    h[108..110].copy_from_slice(&fx[2..4]); // status
    h
}

impl Kernel {
    /// Build an ia32 signal frame for `sig` (see above) and enter the
    /// handler in 32-bit mode with `%eax` = the signal (and, for an
    /// `rt_sigframe`, `%edx` = `&info`, `%ecx` = `&uc`), `%esp` at the frame,
    /// `%cs`/`%ss`/`%ds`/`%es` the 32-bit user ones.
    #[allow(clippy::too_many_lines)]
    fn push_sigframe_ia32(
        cx: &mut ServiceCtx,
        sig: u64,
        si: &SiFields,
        restore_mask: u64,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &mut GuestMemory,
    ) -> bool {
        let act = cx.cur.handlers.get(sig as usize);
        let rt = act.flags & SA_SIGINFO != 0;
        let cur_sp = vcpu.sp() & 0xffff_ffff;
        let (user_cs, user_ss) = vcpu.user_segments();
        let (alt_sp, alt_size, alt_flags) = cx.cur.altstack;
        let on_alt = cur_sp.wrapping_sub(alt_sp) < alt_size;
        let mut sp = if act.flags & SA_ONSTACK != 0
            && alt_flags & SS_DISABLE == 0
            && alt_size != 0
            && !on_alt
        {
            alt_sp.wrapping_add(alt_size)
        } else {
            cur_sp
        };
        // The FPU state: the XSAVE (or fxsave) area, 64-byte aligned, with
        // the `fsave` header below it.
        let simd = vcpu.simd_state();
        let mut fpstate = 0;
        let mut xstate = false;
        if simd.len() >= FXSAVE_SIZE as usize {
            let full = simd.len() >= crate::vcpu::X86_XSAVE_SIZE;
            let size = if full {
                crate::vcpu::X86_XSAVE_SIZE as u64
            } else {
                FXSAVE_SIZE
            };
            let mut img = simd[..size as usize].to_vec();
            if full {
                let xfeatures = u64::from_le_bytes(img[512..520].try_into().unwrap());
                img[464..468].copy_from_slice(&FP_XSTATE_MAGIC1.to_le_bytes());
                img[468..472].copy_from_slice(&((size + 4) as u32).to_le_bytes());
                img[472..480].copy_from_slice(&xfeatures.to_le_bytes());
                img[480..484].copy_from_slice(&(size as u32).to_le_bytes());
                img.extend_from_slice(&FP_XSTATE_MAGIC2.to_le_bytes());
            }
            // (32-bit arithmetic, as the stack pointer is: one near zero
            // wraps to the top of the address space, where the writes fail.)
            let buf_fx = sp.wrapping_sub(img.len() as u64) & 0xffff_ffc0;
            fpstate = buf_fx.wrapping_sub(FREGS_SIZE) & 0xffff_ffff;
            let header = fsave_header(&img, user_cs, vcpu.segment_selector(3));
            if mem.write(buf_fx, &img).is_err() || mem.write(fpstate, &header).is_err() {
                return false;
            }
            xstate = full;
            sp = fpstate;
        }
        let size = if rt {
            RT_SIGFRAME32_SIZE
        } else {
            SIGFRAME32_SIZE
        };
        // `align_sigframe`: `(sp + 4)` 16-byte aligned, as after a `call`.
        let frame = ((sp.wrapping_sub(size).wrapping_add(4) & !15).wrapping_sub(4)) & 0xffff_ffff;
        // The sigcontext.
        let mut sc = [0u8; SC32_SIZE as usize];
        {
            let mut w = |o: usize, v: u64, n: usize| {
                sc[o..o + n].copy_from_slice(&v.to_le_bytes()[..n]);
            };
            w(0, u64::from(vcpu.segment_selector(5)), 2); // gs
            w(4, u64::from(vcpu.segment_selector(4)), 2); // fs
            w(8, u64::from(vcpu.segment_selector(0)), 2); // es
            w(12, u64::from(vcpu.segment_selector(3)), 2); // ds
            // di, si, bp, sp, bx, dx, cx, ax.
            for (i, r) in [7, 6, 5, 4, 3, 2, 1, 0].into_iter().enumerate() {
                let v = if r == 4 { cur_sp } else { vcpu.reg(r) };
                w(16 + i * 4, v, 4);
            }
            w(48, si.trapno, 4);
            w(52, si.err, 4);
            w(56, vcpu.pc(), 4);
            w(60, u64::from(user_cs), 2);
            w(64, vcpu.rflags(), 4);
            w(68, cur_sp, 4); // sp_at_signal
            w(72, u64::from(user_ss), 2);
            w(76, fpstate, 4);
            w(80, restore_mask, 4); // oldmask
            w(84, if si.fault { si.addr } else { 0 }, 4); // cr2
        }
        // Where the handler returns: its restorer, or the vDSO's
        // `__kernel_(rt_)sigreturn`, or the frame's own `retcode`.
        let restorer = if act.flags & SA_RESTORER != 0 {
            act.restorer
        } else if let Some(v) = mem.vdso32() {
            v + if rt {
                crate::vcpu::vdso32::RT_SIGRETURN
            } else {
                crate::vcpu::vdso32::SIGRETURN
            }
        } else {
            frame + size - 8
        };
        let mut f = vec![0u8; size as usize];
        let put = |f: &mut Vec<u8>, o: u64, b: &[u8]| {
            f[o as usize..o as usize + b.len()].copy_from_slice(b);
        };
        put(&mut f, 0, &(restorer as u32).to_le_bytes());
        put(&mut f, 4, &(sig as u32).to_le_bytes());
        let (info, uc) = if rt {
            (frame + 16, frame + 144)
        } else {
            (0, 0)
        };
        if rt {
            put(&mut f, 8, &(info as u32).to_le_bytes());
            put(&mut f, 12, &(uc as u32).to_le_bytes());
            let si32 = super::compat::siginfo_narrow(&Self::siginfo64(sig, si));
            put(&mut f, 16, &si32);
            put(&mut f, 144, &u32::from(xstate).to_le_bytes()); // uc_flags: UC_FP_XSTATE
            put(&mut f, 152, &(alt_sp as u32).to_le_bytes());
            put(&mut f, 156, &(alt_flags as u32).to_le_bytes());
            put(&mut f, 160, &(alt_size as u32).to_le_bytes());
            put(&mut f, 164, &sc);
            put(&mut f, 252, &restore_mask.to_le_bytes());
            // movl $__NR_ia32_rt_sigreturn, %eax; int $0x80
            put(&mut f, size - 8, &[0xb8, 0xad, 0, 0, 0, 0xcd, 0x80, 0]);
        } else {
            put(&mut f, 8, &sc);
            let hi = ((restore_mask >> 32) as u32).to_le_bytes();
            put(&mut f, 8 + SC32_SIZE + 624, &hi); // extramask
            // popl %eax; movl $__NR_ia32_sigreturn, %eax; int $0x80
            put(&mut f, size - 8, &[0x58, 0xb8, 0x77, 0, 0, 0, 0xcd, 0x80]);
        }
        if mem.write(frame, &f).is_err() {
            return false;
        }
        vcpu.set_reg(0, sig);
        vcpu.set_reg(2, info);
        vcpu.set_reg(1, uc);
        const DF_RF_TF: u64 = (1 << 10) | (1 << 16) | (1 << 8);
        vcpu.set_rflags(vcpu.rflags() & !DF_RF_TF);
        vcpu.set_user_segments(USER32_CS, USER_DS);
        vcpu.load_data_segment(3, USER_DS);
        vcpu.load_data_segment(0, USER_DS);
        vcpu.set_sp(frame);
        vcpu.set_pc(act.handler & 0xffff_ffff);
        Self::enter_handler_mask(cx, sig);
        true
    }

    /// The x86-64 `siginfo_t` a frame for `sig` carries.
    fn siginfo64(sig: u64, si: &SiFields) -> [u8; 128] {
        let mut b = [0u8; 128];
        b[0..4].copy_from_slice(&(sig as u32).to_le_bytes());
        b[4..8].copy_from_slice(&si.errno.to_le_bytes());
        b[8..12].copy_from_slice(&(si.code as u32).to_le_bytes());
        if si.fault {
            b[16..24].copy_from_slice(&si.addr.to_le_bytes());
        } else {
            b[16..20].copy_from_slice(&(si.pid as u32).to_le_bytes());
            b[20..24].copy_from_slice(&(si.uid as u32).to_le_bytes());
            b[24..32].copy_from_slice(&si.value.to_le_bytes());
        }
        b
    }

    /// i386 `sigreturn` (`rt` false: the handler returned through
    /// `__kernel_sigreturn`, which popped `pretcode` and the signal number)
    /// and `rt_sigreturn`: restore the context in the frame, its signal mask
    /// and (for `rt`) alternate stack, and resume where the signal came, in
    /// the mode it was in. A frame that can't be read is a `SIGSEGV`.
    pub(super) fn sys_sigreturn_ia32(
        cx: &mut ServiceCtx,
        rt: bool,
        vcpu: &mut dyn crate::vcpu::Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        vcpu.settle_syscall_return();
        // The return value is the restored `%eax`, already in the vcpu.
        cx.exec_ok = true;
        let sp = vcpu.sp() & 0xffff_ffff;
        // A 32-bit address like the stack pointer it is taken from: a frame
        // "below" a stack pointer of zero is at the top of the 4 GiB.
        let frame = sp.wrapping_sub(if rt { 4 } else { 8 }) & 0xffff_ffff;
        let sc_at = if rt { frame + 164 } else { frame + 8 };
        let mask = if rt {
            mem.read_u64(frame + 252).ok()
        } else {
            let lo = mem.read_u32(frame + 8 + 80).ok();
            let hi = mem.read_u32(frame + 8 + SC32_SIZE + 624).ok();
            lo.zip(hi)
                .map(|(lo, hi)| u64::from(lo) | u64::from(hi) << 32)
        };
        let (Ok(sc), Some(mask)) = (mem.read_vec(sc_at, SC32_SIZE as usize), mask) else {
            Self::bad_sigframe(cx);
            return 0;
        };
        // SIGKILL and SIGSTOP can't be blocked.
        cx.cur.blocked = mask & !((1 << 8) | (1 << 18));
        let w = |o: usize| u64::from(u32::from_le_bytes(sc[o..o + 4].try_into().unwrap()));
        let h = |o: usize| u16::from_le_bytes([sc[o], sc[o + 1]]);
        // The data segments, if the handler changed them (`reload_segments`).
        for (seg, o) in [(5, 0), (4, 4), (3, 12), (0, 8)] {
            let sel = h(o) | 3;
            if sel != vcpu.segment_selector(seg) | 3 {
                vcpu.load_data_segment(seg, sel);
            }
        }
        for (i, r) in [7, 6, 5, 4, 3, 2, 1, 0].into_iter().enumerate() {
            if r != 4 {
                vcpu.set_reg(r, w(16 + i * 4));
            }
        }
        vcpu.set_sp(w(28));
        vcpu.set_pc(w(56));
        vcpu.set_rflags((vcpu.rflags() & !FIX_EFLAGS) | (w(64) & FIX_EFLAGS));
        let (cs, ss) = (h(60) | 3, h(72) | 3);
        if !vcpu.set_user_segments(cs, ss) {
            vcpu.set_user_segments(USER32_CS, USER_DS);
        }
        // The FPU image past the `fsave` header.
        let fpstate = w(76);
        if fpstate != 0 {
            let buf_fx = fpstate + FREGS_SIZE;
            if let Ok(legacy) = mem.read_vec(buf_fx, FXSAVE_SIZE as usize) {
                let word = |o: usize| u32::from_le_bytes(legacy[o..o + 4].try_into().unwrap());
                let xsize = u64::from(word(480));
                let full = word(464) == FP_XSTATE_MAGIC1
                    && xsize >= crate::vcpu::X86_XSAVE_SIZE as u64
                    && u64::from(word(468)) == xsize + 4
                    && mem.read_u32(buf_fx + xsize).ok() == Some(FP_XSTATE_MAGIC2);
                match mem.read_vec(buf_fx, crate::vcpu::X86_XSAVE_SIZE) {
                    Ok(area) if full => vcpu.set_simd_state(&area),
                    _ => vcpu.set_simd_state(&legacy),
                }
            }
        }
        if rt && let Ok(st) = mem.read_vec(frame + 152, 12) {
            // `compat_restore_altstack`, unless running on it.
            let v = |o: usize| u64::from(u32::from_le_bytes(st[o..o + 4].try_into().unwrap()));
            let (cur_sp, cur_size, _) = cx.cur.altstack;
            if (vcpu.sp() & 0xffff_ffff).wrapping_sub(cur_sp) >= cur_size {
                cx.cur.altstack = (v(0), v(8), v(4));
            }
        }
        0
    }
}
