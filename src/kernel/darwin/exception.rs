//! Exceptions as Mach messages: a thread's fault told to a port before it
//! becomes a signal.
//!
//! A thread and a task each have a handler per exception type
//! (`thread_set_exception_ports`, `task_set_exception_ports`, their `get`
//! and `swap`): a send right, a behaviour and a thread-state flavour. When
//! a thread faults, the handlers are asked in XNU's order
//! (`exception_triage`): the thread's, then its task's — there are no host
//! handlers here. The first that is registered gets a message — `exc`'s
//! `exception_raise`, `_state` or `_state_identity` by its behaviour, or
//! `mach_exc`'s with 64-bit codes under `MACH_EXCEPTION_CODES`, which has
//! the two identity-protected ones besides (the thread's ID and a token
//! for its task in place of their ports) — and the thread is held, as a
//! suspended one is, until the message is answered.
//! `KERN_SUCCESS` lets it go on (from the state the reply carries, for the
//! behaviours with state); anything else — or the reply right going away
//! with no answer: a handler that died — passes the exception to the next
//! handler, and past the last the fault is the signal it always was.
//!
//! What is raised: `EXC_BAD_ACCESS` (a page nothing maps:
//! `KERN_INVALID_ADDRESS`, one that forbids the access:
//! `KERN_PROTECTION_FAILURE`, with the address; x86-64's general
//! protection fault), `EXC_BAD_INSTRUCTION`, `EXC_ARITHMETIC` (x86-64's
//! divide error) and `EXC_BREAKPOINT` (`brk`, `int3`). The other faults —
//! a failed pointer authentication, a misaligned access, a touch past the
//! end of a mapped file, floating-point traps, single steps — are signals
//! only, and so are `EXC_CRASH`, `EXC_GUARD`, `EXC_RESOURCE` and
//! `EXC_SOFTWARE`, which nothing here raises.
//!
//! **Hardened handlers.** A task registers one port, made for it
//! (`mach_port_construct` with `MPO_EXCEPTION_PORT`), with the exceptions,
//! behaviour and flavour it may be used with
//! (`task_register_hardened_exception_handler`: once); its threads then
//! take it as their handler (`thread_adopt_exception_handler`) for no more
//! than that. Such a handler's answer changes where the thread goes on and
//! nothing else of its state, as on XNU.
//!
//! **Signed state.** A thread that authenticates its pointers (an arm64e
//! task's) has the state in its message signed, a random diversifier in
//! the flags ([`thread_state::Signing`]); of the answer, a `pc` or `lr`
//! still marked as the kernel's is not taken, and one the handler made is
//! authenticated against that diversifier — or, for a hardened handler
//! told the task's identity, against the key it registered.
//!
//! **Who is told.** A task inherits its parent's handlers at `fork`, and
//! keeps them across `exec`, as on XNU; so a handler may outlast its right
//! to look into the task. Each handler records who registered it, and is
//! passed over unless that process is the task itself or could `ptrace` it
//! now (the kernel's `trace_access` rule on what was recorded); and a
//! reply's new state is taken only from a process that may reach the
//! thread ([`Kernel::darwin_may_reach`]). The thread and task ports a
//! message carries are checked at each use like any other.
//!
//! The answer is waited for without the thread running: a held thread is
//! passed over by the schedulers ([`super::Task::held`]) and its registers
//! can be read and set through its port meanwhile. When it is let go it
//! runs the faulting instruction again — which, the fault not mended,
//! faults again and finds here where its exception had got to.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::ipc::{Desc, Kmsg, Kobj, Port, Right, disp};
use super::mig::{Reply, arg};
use super::notify::NDR;
use super::task::{KERN_FAILURE, KERN_INVALID_ARGUMENT};
use super::thread_state::{self, Where};
use crate::abi::Arch;
use crate::kernel::signal::Fault;
use crate::kernel::{Kernel, ProcInfo, RunState, ServiceCtx, Serviced};
use crate::vcpu::{GuestMemory, Vcpu};

/// `EXC_TYPES_COUNT`: the exception types, 0 (illegal) included.
const TYPES: usize = 14;
/// The types a handler can be registered for.
const MASK_VALID: u32 = ((1 << TYPES) - 1) & !1;
/// The most handlers `task_get_exception_ports` tells of
/// (`exception_handler_array_t`).
const HANDLERS: usize = 32;

const EXC_BAD_ACCESS: u32 = 1;
const EXC_BAD_INSTRUCTION: u32 = 2;
const EXC_ARITHMETIC: u32 = 3;
const EXC_BREAKPOINT: u32 = 6;

/// `EXCEPTION_DEFAULT` (the thread's and task's ports), `EXCEPTION_STATE`
/// (the thread's state), `EXCEPTION_STATE_IDENTITY` (both), and
/// `EXCEPTION_IDENTITY_PROTECTED` and `EXCEPTION_STATE_IDENTITY_PROTECTED`
/// (the thread's ID and a token for its task; and the state).
const DEFAULT: u32 = 1;
const STATE: u32 = 2;
const STATE_IDENTITY: u32 = 3;
const IDENTITY_PROTECTED: u32 = 4;
const STATE_IDENTITY_PROTECTED: u32 = 5;
/// `MACH_EXCEPTION_CODES`: 64-bit codes (`mach_exc`), and the other flags
/// a behaviour may carry (`MACH_EXCEPTION_MASK`):
/// `MACH_EXCEPTION_BACKTRACE_PREFERRED` (for `EXC_GUARD` and corpses,
/// which nothing raises here) and `MACH_EXCEPTION_ERRORS` ("not used
/// yet").
const MACH_EXCEPTION_CODES: u32 = 0x8000_0000;
const MACH_EXCEPTION_BACKTRACE_PREFERRED: u32 = 0x2000_0000;
const MACH_EXCEPTION_MASK: u32 = 0xE000_0000;

/// `exception_raise` and `mach_exception_raise`: the first routines of the
/// `exc` and `mach_exc` subsystems, the `_state` and `_state_identity`
/// ones after them; and `mach_exc`'s
/// `mach_exception_raise_identity_protected` and
/// `mach_exception_raise_state_identity_protected`.
const EXC: i32 = 2401;
const MACH_EXC: i32 = 2405;
const MACH_EXC_IDENTITY_PROTECTED: i32 = 2408;
const MACH_EXC_STATE_IDENTITY_PROTECTED: i32 = 2410;
/// `KERN_DENIED`.
const KERN_DENIED: i32 = 53;
/// What a reply that isn't the routine's stands for (`MIG_REPLY_MISMATCH`,
/// `MIG_TYPE_ERROR`), and a reply that never came (`MIG_SERVER_DIED`).
const MIG_TYPE_ERROR: i32 = -300;
const MIG_REPLY_MISMATCH: i32 = -301;
const MIG_SERVER_DIED: i32 = -308;

/// Linux's numbers of the signals a fault is (`asm-generic/signal.h`).
const SIGILL: u64 = 4;
const SIGTRAP: u64 = 5;
const SIGFPE: u64 = 8;
const SIGSEGV: u64 = 11;
/// `SEGV_ACCERR`, `TRAP_BRKPT`.
const SEGV_ACCERR: u64 = 2;
const TRAP_BRKPT: u64 = 1;

/// What tells one process's handlers from another's.
static NEXT: AtomicU64 = AtomicU64::new(1);

/// Who registered a handler, as far as [`Owner::reaches`] asks.
#[derive(Debug, Clone, Copy)]
struct Owner {
    /// Its process ([`Ports::id`] of its task's handlers).
    process: u64,
    user_ns: u32,
    ruid: u32,
    rgid: u32,
    /// Its permitted capabilities, and whether `CAP_SYS_PTRACE` was among
    /// its effective ones.
    caps: u64,
    capable: bool,
}

impl Owner {
    /// Whether the registrant is the task `t` is a thread of (`process`:
    /// that task's), or could `ptrace` it: the rule of the kernel's
    /// `trace_access` on what was recorded (a capability over another user
    /// namespace is not looked for: that registrant is passed over).
    fn reaches(&self, process: u64, t: &ProcInfo) -> bool {
        if self.process == process {
            return true;
        }
        if self.user_ns != t.ns.user {
            return false;
        }
        let c = &t.creds;
        self.capable
            || (t.caps.permitted & !self.caps == 0
                && t.dumpable == 1
                && [c.euid, c.suid, c.ruid].iter().all(|&u| u == self.ruid)
                && [c.egid, c.sgid, c.rgid].iter().all(|&g| g == self.rgid))
    }
}

/// A handler: where the exception is sent, what the message says, and who
/// asked for it.
#[derive(Debug)]
struct Action {
    right: Right,
    behavior: u32,
    flavor: u32,
    owner: Owner,
    /// The task's hardened handler, adopted: its answer moves the thread
    /// and changes nothing else.
    hardened: bool,
    /// The key a hardened handler was registered with: what the address
    /// it answers with is signed against (see [`thread_state::Signing`]).
    key: u32,
}

/// A task's hardened handler (`task_register_hardened_exception_handler`):
/// the one port its threads may adopt, and what for at most.
#[derive(Debug)]
struct Hardened {
    port: Option<Arc<Port>>,
    key: u32,
    mask: u32,
    behavior: u32,
    flavor: u32,
}

/// A thread's or a task's handlers, by exception type.
#[derive(Debug)]
pub(in crate::kernel) struct Ports {
    /// Of a task's: what tells the process from every other.
    id: u64,
    actions: [Option<Arc<Action>>; TYPES],
    /// Of a task's: its hardened handler, once registered.
    hardened: Option<Hardened>,
}

impl Default for Ports {
    fn default() -> Self {
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            actions: Default::default(),
            hardened: None,
        }
    }
}

/// One line of `task_get_exception_ports`: the types that share a handler.
type Told = (u32, Option<Arc<Action>>);

impl Ports {
    /// A forked child's, or a new program's: the handlers there were, and
    /// an identity of its own (no hardened handler: that is registered by
    /// the program that serves it).
    pub(super) fn forked(&self) -> Self {
        Self {
            actions: self.actions.clone(),
            ..Self::default()
        }
    }

    /// The handlers of the types in `mask`, those that are the same told
    /// once (as XNU tells them; a type with none is told as a null port).
    fn get(&self, mask: u32) -> Vec<Told> {
        let mut out: Vec<Told> = Vec::new();
        for (i, a) in self.actions.iter().enumerate().skip(1) {
            if mask & (1 << i) == 0 {
                continue;
            }
            let same = |b: &Option<Arc<Action>>| match (a, b) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    Arc::ptr_eq(&a.right.port, &b.right.port)
                        && a.behavior == b.behavior
                        && a.flavor == b.flavor
                }
                _ => false,
            };
            match out.iter().position(|(_, b)| same(b)) {
                Some(j) => out[j].0 |= 1 << i,
                None if out.len() < HANDLERS => out.push((1 << i, a.clone())),
                None => break,
            }
        }
        out
    }

    fn set(&mut self, mask: u32, action: Option<&Arc<Action>>) {
        for (i, a) in self.actions.iter_mut().enumerate().skip(1) {
            if mask & (1 << i) != 0 {
                *a = action.cloned();
            }
        }
    }
}

/// The exception of a thread that a handler was sent.
#[derive(Debug, Clone, Copy)]
struct Raised {
    seq: u64,
    /// Whose handler has it: the thread's (0) or the task's (1).
    level: usize,
    exception: u32,
    codes: [u64; 2],
    pc: u64,
    /// What the handler answered, if it did and not `KERN_SUCCESS` (which
    /// ends the matter).
    answer: Option<i32>,
}

/// A thread's wait for its handler.
#[derive(Debug, Default)]
pub(in crate::kernel) struct Wait {
    /// A handler has the thread's exception and hasn't answered: the
    /// thread is held.
    waiting: AtomicBool,
    raised: Mutex<Option<Raised>>,
    seq: AtomicU64,
}

impl Wait {
    pub(in crate::kernel) fn waiting(&self) -> bool {
        self.waiting.load(Ordering::Acquire)
    }

    /// The handler's answer to exception `seq`: the thread is let go.
    fn answer(&self, seq: u64, ret: i32) {
        let mut r = self.raised.lock().unwrap();
        if !r.is_some_and(|x| x.seq == seq && x.answer.is_none()) {
            return;
        }
        if ret == 0 {
            *r = None;
        } else if let Some(x) = r.as_mut() {
            x.answer = Some(ret);
        }
        self.waiting.store(false, Ordering::Release);
    }
}

/// The reply port of an exception message ([`Kobj::ExcReply`]): what the
/// answer sent to it is an answer to. Gone unanswered — the message
/// destroyed, its receiver dead — it answers that nobody will.
#[derive(Debug)]
pub(super) struct Token {
    wait: Arc<Wait>,
    seq: u64,
    /// The thread that faulted, and its process (kernel IDs).
    tid: i32,
    /// The message sent, and what of its reply's state is the thread's.
    msg: i32,
    apply: Apply,
    /// What the reply's `pc` and `lr` are signed against when the handler
    /// made them (a thread that authenticates its pointers): the
    /// diversifier the state was told with, or a hardened handler's key.
    diversifier: u32,
    done: AtomicBool,
}

/// What a handler's answer changes of the thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Apply {
    /// Nothing: the message carried no state.
    Nothing,
    State,
    /// Where it goes on, alone (a hardened handler's).
    Pc,
}

impl Token {
    /// The thread whose exception this is.
    pub(super) const fn thread(&self) -> i32 {
        self.tid
    }
}

impl Drop for Token {
    fn drop(&mut self) {
        if !self.done.load(Ordering::Acquire) {
            self.wait.answer(self.seq, MIG_SERVER_DIED);
        }
    }
}

/// The Mach exception a fault is, and its two codes: `None` for the
/// faults that are told as signals only.
fn classify(arch: Arch, f: &Fault, pc: u64, mem: &GuestMemory) -> Option<(u32, [u64; 2])> {
    /// `KERN_INVALID_ADDRESS`, `KERN_PROTECTION_FAILURE`.
    const INVALID_ADDRESS: u64 = 1;
    const PROTECTION_FAILURE: u64 = 2;
    /// `EXC_I386_GPFLT`; `EXC_ARM_UNDEFINED`, `EXC_I386_INVOP`,
    /// `EXC_I386_DIV`, `EXC_ARM_BREAKPOINT` (all 1); `EXC_I386_BPT`.
    const GPFLT: u64 = 13;
    const BPT: u64 = 2;
    Some(match (f.sig, arch) {
        // x86-64's general protection fault has no address.
        (SIGSEGV, Arch::X86_64) if f.trapno == 13 => (EXC_BAD_ACCESS, [GPFLT, 0]),
        (SIGSEGV, _) => {
            let why = if f.code == SEGV_ACCERR {
                PROTECTION_FAILURE
            } else {
                INVALID_ADDRESS
            };
            (EXC_BAD_ACCESS, [why, f.addr])
        }
        // (arm64: the second code is the instruction.)
        (SIGILL, Arch::Aarch64) => {
            let word = mem
                .read_vec(pc, 4)
                .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            (EXC_BAD_INSTRUCTION, [1, word.into()])
        }
        (SIGILL, Arch::X86_64) => (EXC_BAD_INSTRUCTION, [1, 0]),
        (SIGFPE, Arch::X86_64) if f.trapno == 0 => (EXC_ARITHMETIC, [1, 0]),
        (SIGTRAP, Arch::Aarch64) if f.code == TRAP_BRKPT => (EXC_BREAKPOINT, [1, f.addr]),
        (SIGTRAP, Arch::X86_64) if f.trapno == 3 => (EXC_BREAKPOINT, [BPT, 0]),
        _ => return None,
    })
}

/// The (Linux) signal pending for thread `t` that ends its wait for an
/// exception handler, if one does: `SIGKILL`, or one the thread doesn't
/// block whose action is the default and whose default is to end the
/// process. XNU's `psignal` aborts the thread it gives such a signal to
/// ("needs to act like SIGKILL"), which ends the exception's wait for its
/// reply; a signal with a handler, an ignored or a blocked one waits for
/// the answer like the thread.
pub(in crate::kernel) fn kills(t: &ProcInfo) -> Option<u32> {
    /// `SIGCHLD`, `SIGCONT`, `SIGURG` and `SIGWINCH` are dropped by
    /// default; `SIGSTOP`, `SIGTSTP`, `SIGTTIN` and `SIGTTOU` stop.
    const SPARED: u64 = 1 << 16 | 1 << 17 | 1 << 22 | 1 << 27 | 0xf << 18;
    const SIGKILL: u32 = 9;
    if t.pending & (1 << (SIGKILL - 1)) != 0 {
        return Some(SIGKILL);
    }
    let mut ready = t.pending & !t.blocked & !SPARED;
    while ready != 0 {
        let sig = ready.trailing_zeros() + 1;
        // (SIG_DFL is 0.)
        if t.handlers.get(sig as usize).handler == 0 {
            return Some(sig);
        }
        ready &= ready - 1;
    }
    None
}

impl Kernel {
    /// A thread of a Darwin task faulted: its exception goes to the first
    /// handler registered for it that hasn't had it — `Some`: the thread
    /// is held until the handler answers. `None`: nobody is left to ask,
    /// and the fault is a signal.
    pub(in crate::kernel) fn darwin_exception(
        &self,
        cx: &mut ServiceCtx,
        fault: &Fault,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<Serviced> {
        let pc = vcpu.pc();
        let class = classify(self.arch, fault, pc, mem);
        let d = cx.cur.darwin.as_mut()?;
        // What its exception state tells from now on.
        d.fault = thread_state::Fault {
            addr: fault.addr,
            syndrome: match self.arch {
                Arch::Aarch64 => fault.esr,
                Arch::X86_64 => fault.trapno << 32 | (fault.err & 0xffff_ffff),
            },
            exception: class.map_or(0, |c| c.0),
        };
        let (exception, codes) = class?;
        let wait = Arc::clone(&d.exc);
        let process = d.exc_proc.lock().unwrap().id;
        // Where this very fault's exception had got to, if it is one that
        // was let go unmended.
        let from = {
            let mut r = wait.raised.lock().unwrap();
            match r.take() {
                // Still with its handler: only a thread that is to die
                // runs then, and dies of the signal that is to kill it.
                Some(x) if x.answer.is_none() => {
                    *r = Some(x);
                    drop(r);
                    if let Some(sig) = kills(&cx.cur) {
                        self.die_of_signal(cx, sig, mem);
                        return Some(Serviced::Ended);
                    }
                    return Some(Serviced::Resume);
                }
                Some(x) if (x.exception, x.codes, x.pc) == (exception, codes, pc) => x.level + 1,
                _ => 0,
            }
        };
        for level in from..2 {
            let d = cx.cur.darwin.as_ref()?;
            let table = if level == 0 {
                &d.exc_thread
            } else {
                &d.exc_proc
            };
            let action = table.lock().unwrap().actions[exception as usize].clone();
            let Some(a) = action.filter(|a| a.owner.reaches(process, &cx.cur)) else {
                continue;
            };
            if self.darwin_raise(cx, &a, level, exception, codes, pc, &wait, vcpu) {
                return Some(Serviced::Resume);
            }
        }
        None
    }

    /// Send handler `a` the exception: whether it went (a handler whose
    /// port is dead, or whose state can't be told, isn't one).
    #[allow(clippy::too_many_arguments)]
    fn darwin_raise(
        &self,
        cx: &ServiceCtx,
        a: &Action,
        level: usize,
        exception: u32,
        codes: [u64; 2],
        pc: u64,
        wait: &Arc<Wait>,
        vcpu: &dyn Vcpu,
    ) -> bool {
        let Some(d) = cx.cur.darwin.as_ref() else {
            return false;
        };
        let wide = a.behavior & MACH_EXCEPTION_CODES != 0;
        let kind = a.behavior & !MACH_EXCEPTION_MASK;
        let base = if wide { MACH_EXC } else { EXC };
        let id = match kind {
            DEFAULT..=STATE_IDENTITY => base + kind as i32 - 1,
            IDENTITY_PROTECTED if wide => MACH_EXC_IDENTITY_PROTECTED,
            STATE_IDENTITY_PROTECTED if wide => MACH_EXC_STATE_IDENTITY_PROTECTED,
            // (No behaviour, which a hardened handler can be adopted with,
            // or a protected one with 32-bit codes: there is no message
            // for either.)
            _ => return false,
        };
        let protected = kind >= IDENTITY_PROTECTED;
        let with_state = !matches!(kind, DEFAULT | IDENTITY_PROTECTED);
        // The NDR record, the thread's ID for the protected behaviours
        // (what `thread_selfid` tells it), the exception, its codes, and
        // for the behaviours with state the flavour and the state.
        let mut data = NDR.to_vec();
        if protected {
            let tid = self.visible_pid(cx, cx.cur.pid) as u64;
            data.extend_from_slice(&tid.to_le_bytes());
        }
        data.extend_from_slice(&exception.to_le_bytes());
        data.extend_from_slice(&2u32.to_le_bytes());
        for c in codes {
            if wide {
                data.extend_from_slice(&c.to_le_bytes());
            } else {
                data.extend_from_slice(&(c as u32).to_le_bytes());
            }
        }
        // A thread that authenticates its pointers has its state told
        // signed, with a diversifier of the moment in its flags (XNU's
        // `pac_replace_ptrs_user`): what its handler signs a new `pc`
        // against — but a hardened handler told the task's identity, which
        // signs against the key it registered.
        let told = thread_state::diversifier();
        let diversifier = if a.hardened && kind == STATE_IDENTITY_PROTECTED {
            a.key
        } else {
            told
        };
        if with_state {
            let signing = thread_state::Pac::of(vcpu).map(|pac| thread_state::Signing {
                pac,
                diversifier: told,
                user_only: true,
            });
            let Ok(state) =
                thread_state::get(self.arch, vcpu, a.flavor, Where::User, d.fault, signing)
            else {
                return false;
            };
            data.extend_from_slice(&a.flavor.to_le_bytes());
            data.extend_from_slice(&(state.len() as u32).to_le_bytes());
            for w in state {
                data.extend_from_slice(&w.to_le_bytes());
            }
        }
        let seq = wait.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let token = Arc::new(Token {
            wait: Arc::clone(wait),
            seq,
            tid: cx.cur.pid,
            msg: id,
            apply: match (with_state, a.hardened) {
                (false, _) => Apply::Nothing,
                (true, false) => Apply::State,
                (true, true) => Apply::Pc,
            },
            diversifier,
            done: AtomicBool::new(false),
        });
        let mut k = Kmsg::new(id, data, 0);
        // (Only this right keeps the reply port: gone, so is the token.)
        k.reply = Some(Port::new(Some(Kobj::ExcReply(token))).make_send_once());
        if protected {
            // A token that names the task and gives nothing of it.
            k.complex = true;
            let token = Port::new(Some(Kobj::TaskToken(cx.cur.tgid)));
            k.descs.push(Desc::Port(Some(token.send_right())));
        } else if kind != STATE {
            // (The control ports, as XNU sends on a Mac in developer mode;
            // each use of them is checked like any other.)
            k.complex = true;
            k.descs.push(Desc::Port(Some(d.thread_kport.send_right())));
            k.descs.push(Desc::Port(Some(d.kport.send_right())));
        }
        // Held before the message can be answered.
        *wait.raised.lock().unwrap() = Some(Raised {
            seq,
            level,
            exception,
            codes,
            pc,
            answer: None,
        });
        wait.waiting.store(true, Ordering::Release);
        if super::notify::enqueue(a.right.port.send_right(), k) {
            if crate::darwin::trace_enabled() {
                self.trace_line(format!(
                    "[darwin] pid={} exception {exception} codes {codes:#x?} at {pc:#x}: \
                     message {id} to its {} handler",
                    cx.cur.pid,
                    if level == 0 { "thread's" } else { "task's" },
                ));
            }
            return true;
        }
        // Its port is dead (the message, destroyed, answered as much).
        *wait.raised.lock().unwrap() = None;
        wait.waiting.store(false, Ordering::Release);
        false
    }

    /// A message to an exception's reply port: the handler's answer.
    pub(super) fn darwin_exception_reply(&self, cx: &ServiceCtx, token: &Token, req: &Kmsg) {
        let mut ret = if req.id == token.msg + 100 && req.data.len() >= 12 {
            arg(req, 0) as i32
        } else {
            MIG_REPLY_MISMATCH
        };
        if ret == 0 && token.apply != Apply::Nothing {
            // (flavor, new_stateCnt, new_state)
            ret = if req.data.len() < 8 + 12 {
                MIG_TYPE_ERROR
            } else {
                let (flavor, n) = (arg(req, 1), arg(req, 2) as usize);
                if n > thread_state::STATE_MAX || req.data.len() < 8 + 12 + 4 * n {
                    MIG_TYPE_ERROR
                } else {
                    let words: Vec<u32> = (0..n).map(|i| arg(req, 3 + i)).collect();
                    let pc = token.apply == Apply::Pc;
                    let div = token.diversifier;
                    self.darwin_exception_state(cx, token.tid, flavor, &words, pc, div)
                }
            };
        }
        if crate::darwin::trace_enabled() {
            self.trace_line(format!(
                "[darwin] pid={} answers thread {}'s exception: {ret}",
                cx.cur.pid, token.tid
            ));
        }
        token.done.store(true, Ordering::Release);
        token.wait.answer(token.seq, ret);
        self.darwin_held_changed();
    }

    /// The state a handler's reply gives thread `tid` (`pc`: of it, only
    /// where the thread goes on; `diversifier`: what the handler signs
    /// against): its `kern_return_t`. Only a process that may reach the
    /// thread sets its registers.
    fn darwin_exception_state(
        &self,
        cx: &ServiceCtx,
        tid: i32,
        flavor: u32,
        w: &[u32],
        pc: bool,
        diversifier: u32,
    ) -> i32 {
        let mut sh = self.shared.lock().unwrap();
        let Some(i) = sh.procs.iter().position(|p| {
            p.as_ref()
                .is_some_and(|p| p.info.pid == tid && !matches!(p.info.run, RunState::Zombie(_)))
        }) else {
            return KERN_FAILURE;
        };
        if !self.darwin_may_reach(cx, &sh.procs[i].as_ref().unwrap().info) {
            return KERN_FAILURE;
        }
        let p = sh.procs[i].as_mut().unwrap();
        let Some(v) = p.vcpu.as_mut().filter(|_| !p.info.in_flight) else {
            return KERN_FAILURE;
        };
        // Of a `pc` and `lr` still marked as the kernel's, the thread's
        // own stay: a handler changes them by signing its own.
        let signing = thread_state::Pac::of(v.as_ref()).map(|pac| thread_state::Signing {
            pac,
            diversifier,
            user_only: true,
        });
        let set = if pc {
            thread_state::set_pc(self.arch, v.as_mut(), flavor, w, signing)
        } else {
            thread_state::set(self.arch, v.as_mut(), flavor, w, signing)
        };
        set.err().unwrap_or(0)
    }

    /// `task_set_exception_ports`, `task_get_exception_ports` and
    /// `task_swap_exception_ports` (3413 to 3415) on task `target`'s
    /// control port, and the same of a thread (3613 to 3615): the reply.
    pub(super) fn darwin_exception_ports(
        &self,
        cx: &ServiceCtx,
        thread: bool,
        target: i32,
        req: &Kmsg,
        vcpu: &dyn Vcpu,
    ) -> Reply {
        let id = req.id;
        let (set, get) = match id % 100 {
            13 => (true, false),
            14 => (false, true),
            _ => (true, true),
        };
        let mask = arg(req, 0);
        if mask & !MASK_VALID != 0 {
            return Reply::err(id, KERN_INVALID_ARGUMENT);
        }
        let new = if set {
            // (exception_mask, behavior, new_flavor), and the port.
            let (behavior, flavor) = (arg(req, 1), arg(req, 2));
            let right = match req.descs.first() {
                Some(Desc::Port(Some(r))) if r.kind == disp::PORT_SEND => Some(r.port.send_right()),
                Some(Desc::Port(None)) => None,
                _ => return Reply::err(id, KERN_INVALID_ARGUMENT),
            };
            if let Err(e) =
                self.darwin_exception_valid(mask, right.is_some(), behavior, flavor, vcpu)
            {
                return Reply::err(id, e);
            }
            right.map(|right| {
                Arc::new(Action {
                    right,
                    behavior,
                    flavor,
                    owner: self.darwin_exception_owner(cx),
                    hardened: false,
                    key: 0,
                })
            })
        } else {
            None
        };
        let Some(table) = self.darwin_exception_table(cx, thread, target) else {
            return Reply::err(id, KERN_FAILURE);
        };
        let old = {
            let mut t = table.lock().unwrap();
            let old = get.then(|| t.get(mask));
            if set {
                t.set(mask, new.as_ref());
            }
            old
        };
        let Some(old) = old else {
            return Reply::ok(id);
        };
        // The handlers' ports (all 32 descriptors, null past the count),
        // then the count and the masks, behaviours and flavours.
        let mut rights: Vec<Option<Right>> = old
            .iter()
            .map(|(_, a)| a.as_ref().map(|a| a.right.port.send_right()))
            .collect();
        rights.resize_with(HANDLERS, || None);
        let mut r = Reply::ports(id, rights).u32(old.len() as u32);
        for (m, _) in &old {
            r = r.u32(*m);
        }
        for (_, a) in &old {
            r = r.u32(a.as_ref().map_or(0, |a| a.behavior));
        }
        for (_, a) in &old {
            r = r.u32(a.as_ref().map_or(0, |a| a.flavor));
        }
        r
    }

    /// The handlers of thread `target`, or of task `target` (kernel IDs),
    /// if the caller may reach it.
    fn darwin_exception_table(
        &self,
        cx: &ServiceCtx,
        thread: bool,
        target: i32,
    ) -> Option<Arc<Mutex<Ports>>> {
        let pick = |d: &super::Task| Arc::clone(if thread { &d.exc_thread } else { &d.exc_proc });
        let own = if thread {
            target == cx.cur.pid
        } else {
            target == cx.cur.tgid
        };
        if own {
            return cx.cur.darwin.as_deref().map(pick);
        }
        let sh = self.shared.lock().unwrap();
        sh.procs
            .iter()
            .flatten()
            .map(|p| &p.info)
            .find(|i| {
                (if thread {
                    i.pid == target
                } else {
                    i.tgid == target
                }) && !matches!(i.run, RunState::Zombie(_))
            })
            .filter(|i| self.darwin_may_reach(cx, i))
            .and_then(|i| i.darwin.as_deref().map(pick))
    }

    /// Whether a handler may be registered for the types in `mask` with
    /// `behavior` and `flavor` (`port`: it has a port; one that takes a
    /// handler away needs no behaviour), as XNU's
    /// `set_exception_ports_validation` rules: the `kern_return_t` if not.
    fn darwin_exception_valid(
        &self,
        mask: u32,
        port: bool,
        behavior: u32,
        flavor: u32,
        vcpu: &dyn Vcpu,
    ) -> Result<(), i32> {
        if mask & !MASK_VALID != 0 {
            return Err(KERN_INVALID_ARGUMENT);
        }
        let kind = behavior & !MACH_EXCEPTION_MASK;
        if port && !(DEFAULT..=STATE_IDENTITY_PROTECTED).contains(&kind) {
            return Err(KERN_INVALID_ARGUMENT);
        }
        // A flavour is none (0, `THREAD_STATE_NONE`: a handler with state
        // is then never asked, as on XNU, where getting that state fails)
        // or one that can be told.
        let fault = thread_state::Fault::default();
        if flavor != 0
            && flavor != thread_state::none(self.arch)
            && thread_state::get(self.arch, vcpu, flavor, Where::InCall, fault, None).is_err()
        {
            // (XNU's flavours are below 32: one of them not told here is
            // refused too, and noted.)
            if flavor < 32 {
                self.note_unsupported("Darwin exception state flavor", flavor.into());
            }
            return Err(KERN_INVALID_ARGUMENT);
        }
        // There are no 32-bit messages for the protected behaviours, nor
        // for a backtrace: XNU refuses the one without state and the
        // backtrace so, and takes the one with state (a handler that is
        // then never asked here: there is no message to send it).
        let narrow = behavior & MACH_EXCEPTION_CODES == 0;
        if port
            && narrow
            && (kind == IDENTITY_PROTECTED || behavior & MACH_EXCEPTION_BACKTRACE_PREFERRED != 0)
        {
            return Err(KERN_INVALID_ARGUMENT);
        }
        Ok(())
    }

    /// `task_register_hardened_exception_handler(signed_pc_key,
    /// exceptions_allowed, behaviors_allowed, flavors_allowed, port)` on
    /// task `tgid`'s control port: the one port its threads may adopt as
    /// their handler, and what for. Once: there is no taking it back.
    pub(super) fn darwin_exception_harden(
        &self,
        cx: &ServiceCtx,
        tgid: i32,
        req: &Kmsg,
        vcpu: &dyn Vcpu,
    ) -> Reply {
        let id = req.id;
        let (key, mask, behavior, flavor) = (arg(req, 0), arg(req, 1), arg(req, 2), arg(req, 3));
        let port = match req.descs.first() {
            Some(Desc::Port(Some(r))) if r.kind == disp::PORT_SEND => Some(Arc::clone(&r.port)),
            Some(Desc::Port(None)) => None,
            _ => return Reply::err(id, KERN_INVALID_ARGUMENT),
        };
        // Only a port made to be one (`MPO_EXCEPTION_PORT`).
        if port
            .as_ref()
            .is_some_and(|p| !p.exception.load(Ordering::Acquire))
        {
            return Reply::err(id, KERN_INVALID_ARGUMENT);
        }
        // The key is a diversifier: the top byte of a thread state's
        // flags, and not none (as macOS 27 has it).
        if key & thread_state::TS_DIVERSIFIER == 0 {
            return Reply::err(id, KERN_INVALID_ARGUMENT);
        }
        if let Err(e) = self.darwin_exception_valid(mask, port.is_some(), behavior, flavor, vcpu) {
            return Reply::err(id, e);
        }
        let Some(table) = self.darwin_exception_table(cx, false, tgid) else {
            return Reply::err(id, KERN_FAILURE);
        };
        let mut t = table.lock().unwrap();
        if t.hardened.is_some() {
            return Reply::err(id, KERN_INVALID_ARGUMENT);
        }
        t.hardened = Some(Hardened {
            port,
            key,
            mask,
            behavior,
            flavor,
        });
        Reply::ok(id)
    }

    /// `thread_adopt_exception_handler(exc_port, exc_mask, behavior_mask,
    /// flavor_mask)` on the control port of thread `tid`, one of the
    /// caller's task: its handler for the types in the mask is the task's
    /// hardened one — that port and no other, for no more than was
    /// registered (`KERN_DENIED` otherwise) — or, with no port, none.
    pub(super) fn darwin_exception_adopt(&self, cx: &ServiceCtx, tid: i32, req: &Kmsg) -> Reply {
        let id = req.id;
        let denied = Reply::err(id, KERN_DENIED);
        let (mask, behavior, flavor) = (arg(req, 0), arg(req, 1), arg(req, 2));
        let right = match req.descs.first() {
            Some(Desc::Port(Some(r))) if r.kind == disp::PORT_SEND => Some(r.port.send_right()),
            Some(Desc::Port(None)) => None,
            _ => return Reply::err(id, KERN_INVALID_ARGUMENT),
        };
        let Some(task) = cx.cur.darwin.as_ref().map(|d| Arc::clone(&d.exc_proc)) else {
            return denied;
        };
        // The thread's handlers, if it is one of the caller's task.
        let thread = if tid == cx.cur.pid {
            cx.cur.darwin.as_ref().map(|d| Arc::clone(&d.exc_thread))
        } else {
            let sh = self.shared.lock().unwrap();
            sh.procs
                .iter()
                .flatten()
                .map(|p| &p.info)
                .find(|i| i.pid == tid && !matches!(i.run, RunState::Zombie(_)))
                .and_then(|i| i.darwin.as_ref())
                .filter(|d| Arc::ptr_eq(&d.exc_proc, &task))
                .map(|d| Arc::clone(&d.exc_thread))
        };
        let Some(thread) = thread else {
            return denied;
        };
        let key = {
            let t = task.lock().unwrap();
            let Some(h) = t.hardened.as_ref() else {
                return denied;
            };
            let other = right
                .as_ref()
                .is_some_and(|r| !h.port.as_ref().is_some_and(|p| Arc::ptr_eq(p, &r.port)));
            if other
                || mask & !h.mask != 0
                || behavior & !h.behavior != 0
                || flavor & !h.flavor != 0
            {
                return denied;
            }
            h.key
        };
        let action = right.map(|right| {
            Arc::new(Action {
                right,
                behavior,
                flavor,
                owner: self.darwin_exception_owner(cx),
                hardened: true,
                key,
            })
        });
        thread.lock().unwrap().set(mask, action.as_ref());
        Reply::ok(id)
    }

    /// The caller, as the registrant of a handler.
    fn darwin_exception_owner(&self, cx: &ServiceCtx) -> Owner {
        const CAP_SYS_PTRACE: u32 = 19;
        let process = cx
            .cur
            .darwin
            .as_ref()
            .map_or(0, |d| d.exc_proc.lock().unwrap().id);
        Owner {
            process,
            user_ns: cx.cur.ns.user,
            ruid: cx.cur.creds.ruid,
            rgid: cx.cur.creds.rgid,
            caps: cx.cur.caps.permitted,
            capable: self.ns_capable(cx, cx.cur.ns.user, CAP_SYS_PTRACE),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn action(port: &Arc<Port>, behavior: u32) -> Arc<Action> {
        Arc::new(Action {
            right: port.send_right(),
            behavior,
            flavor: 6,
            owner: Owner {
                process: 1,
                user_ns: 0,
                ruid: 501,
                rgid: 20,
                caps: 0,
                capable: false,
            },
            hardened: false,
            key: 0,
        })
    }

    #[test]
    fn handlers_are_told_once_for_the_types_that_share_them() {
        let (p, q) = (Port::new(None), Port::new(None));
        let mut t = Ports::default();
        let a = action(&p, DEFAULT);
        t.set(1 << 1 | 1 << 6, Some(&a));
        t.set(1 << 2, Some(&action(&q, STATE)));
        // The same port with another behaviour is another handler.
        t.set(
            1 << 3,
            Some(&action(&p, STATE_IDENTITY | MACH_EXCEPTION_CODES)),
        );
        let told = t.get(MASK_VALID);
        let masks: Vec<u32> = told.iter().map(|(m, _)| *m).collect();
        // Bad access and breakpoint together; the types with no handler
        // as one null entry.
        assert_eq!(masks, [1 << 1 | 1 << 6, 1 << 2, 1 << 3, 0x3fb0]);
        assert!(told[3].1.is_none());
        assert_eq!(t.get(1 << 2).len(), 1);
        // A forked child has them, under an identity of its own.
        let child = t.forked();
        assert_ne!(child.id, t.id);
        assert_eq!(child.get(1 << 1)[0].0, 1 << 1);
        // Taken away again.
        t.set(1 << 1, None);
        assert!(t.get(1 << 1)[0].1.is_none());
        assert!(t.get(1 << 6)[0].1.is_some());
    }

    #[test]
    fn an_answer_lets_the_thread_go_and_a_refusal_is_remembered() {
        let w = Wait::default();
        let raise = |seq| {
            *w.raised.lock().unwrap() = Some(Raised {
                seq,
                level: 0,
                exception: EXC_BAD_ACCESS,
                codes: [1, 0x10],
                pc: 0x1000,
                answer: None,
            });
            w.waiting.store(true, Ordering::Release);
        };
        raise(1);
        // An answer to another exception is none.
        w.answer(7, 0);
        assert!(w.waiting());
        w.answer(1, 0);
        assert!(!w.waiting());
        assert!(w.raised.lock().unwrap().is_none());
        raise(2);
        w.answer(2, 5);
        assert!(!w.waiting());
        assert_eq!(w.raised.lock().unwrap().unwrap().answer, Some(5));
        // A reply port that goes away unanswered answers that nobody will.
        raise(3);
        let token = Token {
            wait: Arc::new(Wait::default()),
            seq: 3,
            tid: 1,
            msg: MACH_EXC,
            apply: Apply::Nothing,
            diversifier: 0,
            done: AtomicBool::new(false),
        };
        drop(token);
        assert!(w.waiting(), "another thread's token");
        let w = Arc::new(w);
        drop(Token {
            wait: Arc::clone(&w),
            seq: 3,
            tid: 1,
            msg: MACH_EXC,
            apply: Apply::Nothing,
            diversifier: 0,
            done: AtomicBool::new(false),
        });
        assert!(!w.waiting());
        assert_eq!(
            w.raised.lock().unwrap().unwrap().answer,
            Some(MIG_SERVER_DIED)
        );
    }

    #[test]
    fn a_registrant_is_asked_only_of_a_task_it_could_trace() {
        let owner = action(&Port::new(None), DEFAULT).owner;
        let mut t = ProcInfo::default();
        t.creds.ruid = 501;
        t.creds.euid = 501;
        t.creds.suid = 501;
        t.creds.rgid = 20;
        t.creds.egid = 20;
        t.creds.sgid = 20;
        t.caps.permitted = 0;
        assert!(owner.reaches(2, &t), "the same user's");
        t.creds.euid = 0;
        assert!(!owner.reaches(2, &t), "one that has another user's rights");
        assert!(owner.reaches(1, &t), "its own task, whatever it became");
        t.creds.euid = 501;
        t.dumpable = 0;
        assert!(!owner.reaches(2, &t));
        t.dumpable = 1;
        t.ns.user = 3;
        assert!(!owner.reaches(2, &t), "another user namespace's");
        let root = Owner {
            capable: true,
            ..owner
        };
        t.ns.user = 0;
        t.creds.euid = 0;
        assert!(root.reaches(2, &t));
    }

    #[test]
    fn faults_are_the_exceptions_xnu_raises() {
        let mem = GuestMemory::new(0x1_0000, 0x1_0000);
        let at = |arch, f: &Fault| classify(arch, f, 0x4000, &mem);
        let segv = Fault::segv(Arch::Aarch64, 0x10, true, false, false);
        assert_eq!(at(Arch::Aarch64, &segv), Some((EXC_BAD_ACCESS, [1, 0x10])));
        let prot = Fault::segv(Arch::X86_64, 0x2000, true, true, false);
        assert_eq!(at(Arch::X86_64, &prot), Some((EXC_BAD_ACCESS, [2, 0x2000])));
        assert_eq!(
            at(Arch::X86_64, &Fault::gp()),
            Some((EXC_BAD_ACCESS, [13, 0]))
        );
        let brk = Fault::brk(Arch::Aarch64, 0x4000, 0);
        assert_eq!(at(Arch::Aarch64, &brk), Some((EXC_BREAKPOINT, [1, 0x4000])));
        let int3 = Fault::brk(Arch::X86_64, 0x4001, 3);
        assert_eq!(at(Arch::X86_64, &int3), Some((EXC_BREAKPOINT, [2, 0])));
        let div = Fault::fpe(0x4000, 1, 0);
        assert_eq!(at(Arch::X86_64, &div), Some((EXC_ARITHMETIC, [1, 0])));
        // (Nothing is mapped at the instruction: no word to tell.)
        let ill = Fault::ill(Arch::Aarch64, 0x4000);
        assert_eq!(at(Arch::Aarch64, &ill), Some((EXC_BAD_INSTRUCTION, [1, 0])));
        // A floating-point trap and a single step are signals only.
        assert_eq!(at(Arch::X86_64, &Fault::fpe(0x4000, 3, 16)), None);
        assert_eq!(at(Arch::X86_64, &Fault::debug_trap(0x4000, 1 << 14)), None);
    }
}
