//! Signals, Darwin's way: `sigaction` with libSystem's trampoline, the
//! signal frame XNU's `sendsig` builds on arm64, `sigreturn` and its token,
//! `sigaltstack`, `sigsuspend`, `sigwait`, `sigpending`, and the interval
//! timers.
//!
//! Which signals are pending, blocked, caught or ignored, and when one is
//! delivered, is the kernel's own signal machinery's (Linux numbers inside);
//! this is the Darwin face of it. A handler is recorded as a Linux one whose
//! "restorer" is the trampoline libSystem passed in `sa_tramp`
//! (`_sigtramp`): XNU doesn't return from a handler through the stack, it
//! starts the trampoline with
//!
//! ```text
//! x0 handler, x1 infostyle (UC_TRAD 1, or UC_FLAVOR 30 for SA_SIGINFO),
//! x2 signal, x3 &siginfo, x4 &ucontext, x5 token
//! ```
//!
//! and the trampoline calls the handler, then `__sigreturn(uctx, infostyle,
//! token)` (`bsd/dev/arm/unix_signal.c`, libplatform's `_sigtramp`). The
//! frame is `struct user_sigframe64`: a 104-byte `siginfo`, the 56-byte
//! `ucontext`, then the 816-byte `mcontext64` (exception state, thread
//! state, NEON state), 16-aligned below a 128-byte red zone.
//!
//! The thread state in the frame is unsigned, its flags
//! `__DARWIN_ARM_THREAD_STATE64_FLAGS_NO_PTRAUTH` — what XNU writes for a
//! thread without JOP; libSystem's accessors (`__darwin_arm_thread_state64_
//! get_pc` and the rest) read and write such a state as plain values, so a
//! handler (or a crash reporter) sees the interrupted registers either way.
//! `sigreturn` takes a state with that flag as it is, and strips the
//! authentication codes from one a program signed itself.
//!
//! The token: each thread has a random value; the trampoline gets the
//! `ucontext` address XORed with it, and `sigreturn` checks it gave back
//! the same — once a `sigaction` asked for it
//! (`SA_VALIDATE_SIGRETURN_FROM_SIGTRAMP`, which libSystem sets), as XNU
//! decides per process.

use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::darwin::abi;
use crate::vcpu::{GuestMemory, Vcpu};

/// `UC_TRAD`, `UC_FLAVOR`: the trampoline's `infostyle` — a plain handler,
/// or one taking `siginfo` and `ucontext` (`SA_SIGINFO`).
pub(super) const UC_TRAD: u64 = 1;
pub(super) const UC_FLAVOR: u64 = 30;
/// `sigreturn`'s other uses (`_sigunaltstack`, after `siglongjmp` out of a
/// handler on the alternate stack): mark the thread on it, or off.
pub(super) const UC_SET_ALT_STACK: u32 = 0x4000_0000;
pub(super) const UC_RESET_ALT_STACK: u32 = 0x8000_0000;

/// `sizeof(user64_siginfo_t)`, `struct user_ucontext64`, `mcontext64_t`
/// (`UC_FLAVOR_SIZE64`), and the frame they make (16-aligned).
pub(super) const SIGINFO_SIZE: u64 = 104;
pub(super) const UCONTEXT_SIZE: u64 = 56;
const MCONTEXT_SIZE: u64 = 816;
const FRAME_SIZE: u64 = SIGINFO_SIZE + UCONTEXT_SIZE + MCONTEXT_SIZE;
/// Where the `ucontext` and `mcontext` are in the frame.
const UCONTEXT_AT: u64 = SIGINFO_SIZE;
const MCONTEXT_AT: u64 = SIGINFO_SIZE + UCONTEXT_SIZE;
/// `C_64_REDZONE_LEN`.
pub(super) const REDZONE: u64 = 128;

/// In `mcontext64`: the exception state (`far`, `esr`, `exception`), the
/// thread state (`x[29]`, `fp`, `lr`, `sp`, `pc`, `cpsr`, `flags`), the
/// NEON state (`v[32]`, `fpsr`, `fpcr`).
const MC_SS: u64 = 16;
const MC_NS: u64 = 288;
/// In the thread state.
const SS_FP: u64 = 29 * 8;
const SS_LR: u64 = SS_FP + 8;
const SS_SP: u64 = SS_LR + 8;
const SS_PC: u64 = SS_SP + 8;
const SS_CPSR: u64 = SS_PC + 8;
const SS_FLAGS: u64 = SS_CPSR + 4;

/// `__DARWIN_ARM_THREAD_STATE64_FLAGS_NO_PTRAUTH`, `…_IB_SIGNED_LR`.
const TS_NO_PTRAUTH: u32 = 0x1;
const TS_IB_SIGNED_LR: u32 = 0x2;

/// Darwin's `SS_ONSTACK`, `SS_DISABLE` (`stack_t.ss_flags`); Linux's
/// `SS_DISABLE`.
pub(super) const SS_ONSTACK: u32 = 1;
const SS_DISABLE: u32 = 4;
const LINUX_SS_DISABLE: u64 = 2;
/// Darwin's `MINSIGSTKSZ`.
const MINSIGSTKSZ: u64 = 32768;

/// The condition flags (`NZCV`) of a saved `cpsr`.
const NZCV: u64 = 0xF000_0000;

/// What `sigreturn` validation a process asked for
/// (`ps_sigreturn_validation`): not yet decided, checked, or not.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum Validation {
    #[default]
    Default,
    Enabled,
    Disabled,
}

/// The `siginfo` facts a Darwin frame carries, from the kernel's.
#[derive(Debug, Default, Clone, Copy)]
pub(in crate::kernel) struct SigFacts {
    /// `si_code`, Linux's.
    pub(in crate::kernel) code: i32,
    /// `si_errno`.
    pub(in crate::kernel) errno: i32,
    /// The sender, Linux's PID.
    pub(in crate::kernel) pid: i32,
    pub(in crate::kernel) uid: u32,
    /// `si_value`.
    pub(in crate::kernel) value: u64,
    /// A fault: its address and syndrome (on x86-64 the trap number above
    /// the error code's 32 bits).
    pub(in crate::kernel) fault: Option<(u64, u64)>,
}

/// Whether `sp` is on the alternate stack `(base, size, flags)`.
pub(super) fn on_alt_stack(alt: (u64, u64, u64), sp: u64) -> bool {
    let (base, size, flags) = alt;
    flags & LINUX_SS_DISABLE == 0 && size != 0 && sp > base && sp <= base + size
}

impl Kernel {
    /// Build the Darwin signal frame for (Linux) signal `sig` and start the
    /// trampoline with it, the handler's mask blocked; `restore` is the mask
    /// `sigreturn` puts back. `false`: it can't be delivered (no Darwin
    /// number, no trampoline, the stack unusable).
    #[allow(clippy::too_many_lines)]
    pub(in crate::kernel) fn darwin_push_sigframe(
        &self,
        cx: &mut ServiceCtx,
        sig: u64,
        si: &SigFacts,
        restore: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> bool {
        super::GUEST.set(self.arch);
        if self.arch == crate::abi::Arch::X86_64 {
            return self.darwin_push_sigframe_x86(cx, sig, si, restore, vcpu, mem);
        }
        let dsig = abi::signal_from_linux(sig);
        let act = cx.cur.handlers.get(sig as usize);
        let tramp = act.restorer;
        if dsig == 0 || tramp == 0 {
            return false;
        }
        let cur_sp = vcpu.sp();
        let oonstack = on_alt_stack(cx.cur.altstack, cur_sp);
        let (alt_sp, alt_size, _) = cx.cur.altstack;
        let use_alt = act.flags & crate::kernel::SA_ONSTACK != 0
            && !oonstack
            && on_alt_stack(cx.cur.altstack, alt_sp + alt_size);
        let (base, stack_size) = if use_alt {
            (alt_sp + alt_size, alt_size)
        } else {
            (cur_sp, 0)
        };
        let frame = (base - FRAME_SIZE - REDZONE) & !15;
        let (sinfo, uctx, mctx) = (frame, frame + UCONTEXT_AT, frame + MCONTEXT_AT);
        let mut f = vec![0u8; FRAME_SIZE as usize];
        let put32 = |f: &mut Vec<u8>, at: u64, v: u32| {
            f[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
        };
        let put64 = |f: &mut Vec<u8>, at: u64, v: u64| {
            f[at as usize..at as usize + 8].copy_from_slice(&v.to_le_bytes());
        };

        // siginfo: signo, errno, code, pid, uid, status, addr, value, band,
        // pad[7] (pad[0] the interrupted sp, as XNU leaves it).
        put32(&mut f, 0, dsig as u32);
        put32(&mut f, 4, si.errno as u32);
        put32(&mut f, 8, abi::si_code_from_linux(si.code) as u32);
        if si.fault.is_none() {
            put32(&mut f, 12, abi::pid_from_linux(i64::from(si.pid)) as u32);
            put32(&mut f, 16, si.uid);
        }
        put64(
            &mut f,
            24,
            si.fault.map_or_else(|| vcpu.pc(), |(addr, _)| addr),
        );
        put64(&mut f, 32, si.value);
        put64(&mut f, 48, cur_sp);

        // ucontext: onstack, sigmask, the stack (sp, size, flags), link,
        // mcsize, mcontext.
        put32(&mut f, UCONTEXT_AT, u32::from(oonstack));
        put32(&mut f, UCONTEXT_AT + 4, abi::sigset_from_linux(restore));
        put64(&mut f, UCONTEXT_AT + 8, frame);
        put64(&mut f, UCONTEXT_AT + 16, stack_size);
        put32(
            &mut f,
            UCONTEXT_AT + 24,
            if oonstack { SS_ONSTACK } else { 0 },
        );
        put64(&mut f, UCONTEXT_AT + 40, MCONTEXT_SIZE);
        put64(&mut f, UCONTEXT_AT + 48, mctx);

        // mcontext: the exception state (a fault's address and syndrome,
        // EXC_BAD_ACCESS), the thread state, the NEON state.
        if let Some((addr, esr)) = si.fault {
            put64(&mut f, MCONTEXT_AT, addr);
            put32(&mut f, MCONTEXT_AT + 8, esr as u32);
            put32(&mut f, MCONTEXT_AT + 12, 1);
        }
        let ss = MCONTEXT_AT + MC_SS;
        for i in 0..31u64 {
            put64(&mut f, ss + i * 8, vcpu.reg(i as usize));
        }
        put64(&mut f, ss + SS_SP, cur_sp);
        put64(&mut f, ss + SS_PC, vcpu.pc());
        put32(&mut f, ss + SS_CPSR, vcpu.rflags() as u32);
        put32(&mut f, ss + SS_FLAGS, TS_NO_PTRAUTH);
        let simd = vcpu.simd_state();
        if simd.len() >= 8 + 512 {
            let ns = (MCONTEXT_AT + MC_NS) as usize;
            f[ns..ns + 512].copy_from_slice(&simd[8..8 + 512]);
            f[ns + 512..ns + 520].copy_from_slice(&simd[..8]);
        }
        if mem.write(frame, &f).is_err() {
            return false;
        }

        let token = uctx ^ self.darwin_sig_token(cx);
        if crate::darwin::trace_enabled() {
            self.trace_line(format!(
                "[darwin] pid={} signal {dsig} at pc {:#x}: handler {:#x} via {tramp:#x}, frame {frame:#x}",
                cx.cur.pid,
                vcpu.pc(),
                act.handler
            ));
        }
        let style = if act.flags & 4 != 0 {
            UC_FLAVOR
        } else {
            UC_TRAD
        };
        for (i, v) in [act.handler, style, dsig, sinfo, uctx, token]
            .into_iter()
            .enumerate()
        {
            vcpu.set_reg(i, v);
        }
        vcpu.set_sp(frame);
        vcpu.set_rflags(vcpu.rflags() & !NZCV);
        vcpu.set_pc(tramp);
        Self::enter_handler_mask(cx, sig);
        true
    }

    /// This thread's `sigreturn` token, made the first time.
    #[allow(clippy::unused_self)]
    pub(super) fn darwin_sig_token(&self, cx: &mut ServiceCtx) -> u64 {
        let Some(d) = cx.cur.darwin.as_mut() else {
            return 0;
        };
        while d.sig_token == 0 {
            d.sig_token = crate::entropy::u64();
        }
        d.sig_token
    }

    /// `sigaction(sig, struct __sigaction *act, struct sigaction *oact)`:
    /// the disposition and its trampoline, Linux's way (the trampoline as the
    /// restorer).
    pub(super) fn darwin_sigaction(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let sig = abi::signal_to_linux(a[0]);
        if sig == 0 {
            // SIGEMT, SIGINFO: nothing on Linux to set; report the default.
            if a[2] != 0 && mem.write(a[2], &[0u8; 16]).is_err() {
                return Call::fail(Errno::EFAULT);
            }
            return Call::done(if a[0] < 32 && a[0] > 0 { 0 } else { -22 }, Post::Bsd);
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let act = if a[1] == 0 {
            0
        } else {
            // struct __sigaction: handler, trampoline, mask (u32), flags (i32).
            let (Ok(handler), Ok(tramp), Ok(mask), Ok(flags)) = (
                mem.read_u64(a[1]),
                mem.read_u64(a[1] + 8),
                mem.read_u32(a[1] + 16),
                mem.read_u32(a[1] + 20),
            ) else {
                return Call::fail(Errno::EFAULT);
            };
            let flags = u64::from(flags);
            if handler > 1
                && let Some(d) = cx.cur.darwin.as_ref()
            {
                let mut st = d.state.lock().unwrap();
                if st.sigreturn == Validation::Default {
                    st.sigreturn = if flags & abi::SA_VALIDATE_SIGRETURN != 0 {
                        Validation::Enabled
                    } else {
                        Validation::Disabled
                    };
                }
            }
            let mut k = [0u8; 32];
            k[..8].copy_from_slice(&handler.to_le_bytes());
            let lflags = abi::sa_flags_to_linux(flags) | crate::kernel::signal::SA_RESTORER;
            k[8..16].copy_from_slice(&lflags.to_le_bytes());
            k[16..24].copy_from_slice(&super::thread::strip(tramp).to_le_bytes());
            k[24..32].copy_from_slice(&abi::sigset_to_linux(mask).to_le_bytes());
            if mem.write(s, &k).is_err() {
                return Call::fail(Errno::EFAULT);
            }
            s
        };
        Call::linux(
            Sysno::RtSigaction,
            [sig, act, s + 32, 8, 0, 0],
            Post::SigAction {
                user: a[2],
                scratch: s + 32,
            },
        )
    }

    /// `__sigreturn(uctx, infostyle, token)`: back to where the signal came,
    /// the mask, registers and NEON state from the frame.
    pub(super) fn darwin_sigreturn(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let style = a[1] as u32;
        if style == UC_SET_ALT_STACK || style == UC_RESET_ALT_STACK {
            // Whether a thread is on its alternate stack is where its stack
            // pointer is, here: nothing to record.
            return Call::done(0, Post::Bsd);
        }
        if self.arch == crate::abi::Arch::X86_64 {
            return self.darwin_sigreturn_x86(cx, a, vcpu, mem);
        }
        let uctx = a[0];
        let Ok(uc) = mem.read_vec(uctx, UCONTEXT_SIZE as usize) else {
            return Call::fail(Errno::EFAULT);
        };
        let u64_at = |b: &[u8], o: u64| {
            u64::from_le_bytes(b[o as usize..o as usize + 8].try_into().unwrap())
        };
        let u32_at = |b: &[u8], o: u64| {
            u32::from_le_bytes(b[o as usize..o as usize + 4].try_into().unwrap())
        };
        if u64_at(&uc, 40) != MCONTEXT_SIZE {
            return Call::fail(Errno::EINVAL);
        }
        let Ok(mc) = mem.read_vec(u64_at(&uc, 48), MCONTEXT_SIZE as usize) else {
            return Call::fail(Errno::EFAULT);
        };
        let validation = cx
            .cur
            .darwin
            .as_ref()
            .map_or(Validation::Disabled, |d| d.state.lock().unwrap().sigreturn);
        let token = uctx ^ self.darwin_sig_token(cx);
        if a[2] != token && validation != Validation::Disabled {
            if crate::darwin::trace_enabled() {
                self.trace_line(format!(
                    "[darwin] pid={} sigreturn token mismatch",
                    cx.cur.pid
                ));
            }
            return Call::fail(Errno::EINVAL);
        }
        // The mask (what can't be blocked, and the Linux-only signals, as
        // they are).
        let darwin_bits = abi::sigset_to_linux(u32::MAX);
        let mask = abi::sigset_to_linux(u32_at(&uc, 4)) & !((1 << (9 - 1)) | (1 << (19 - 1))); // SIGKILL, SIGSTOP
        cx.cur.blocked = mask | (cx.cur.blocked & !darwin_bits);
        // The registers.
        let ss = MC_SS;
        let flags = u32_at(&mc, ss + SS_FLAGS);
        let signed = flags & TS_NO_PTRAUTH == 0;
        let plain = |v: u64| {
            if signed { super::thread::strip(v) } else { v }
        };
        for i in 0..29u64 {
            vcpu.set_reg(i as usize, u64_at(&mc, ss + i * 8));
        }
        vcpu.set_reg(29, plain(u64_at(&mc, ss + SS_FP)));
        let lr = u64_at(&mc, ss + SS_LR);
        vcpu.set_reg(
            30,
            if flags & TS_IB_SIGNED_LR != 0 {
                lr
            } else {
                plain(lr)
            },
        );
        vcpu.set_sp(plain(u64_at(&mc, ss + SS_SP)));
        vcpu.set_rflags(u64::from(u32_at(&mc, ss + SS_CPSR)) & NZCV);
        vcpu.set_pc(plain(u64_at(&mc, ss + SS_PC)));
        let ns = MC_NS as usize;
        let mut simd = Vec::with_capacity(520);
        simd.extend_from_slice(&mc[ns + 512..ns + 520]);
        simd.extend_from_slice(&mc[ns..ns + 512]);
        vcpu.set_simd_state(&simd);
        // Nothing to resume by `restart_syscall` from here on, and the
        // registers are the frame's.
        cx.cur.restart_block = None;
        cx.exec_ok = true;
        Call::done(0, Post::Redirect)
    }

    /// `sigaltstack(ss, oss)`: Darwin's `stack_t` (`ss_sp`, `ss_size`,
    /// `ss_flags`), on the kernel's alternate stack.
    #[allow(clippy::unused_self)]
    pub(super) fn darwin_sigaltstack(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let (base, size, flags) = cx.cur.altstack;
        let on = on_alt_stack(cx.cur.altstack, vcpu.sp());
        if a[1] != 0 {
            let mut old = [0u8; 24];
            old[..8].copy_from_slice(&base.to_le_bytes());
            old[8..16].copy_from_slice(&size.to_le_bytes());
            let f = if on {
                SS_ONSTACK
            } else if flags & LINUX_SS_DISABLE != 0 {
                SS_DISABLE
            } else {
                0
            };
            old[16..20].copy_from_slice(&f.to_le_bytes());
            if mem.write(a[1], &old).is_err() {
                return Call::fail(Errno::EFAULT);
            }
        }
        if a[0] != 0 {
            let (Ok(sp), Ok(sz), Ok(f)) = (
                mem.read_u64(a[0]),
                mem.read_u64(a[0] + 8),
                mem.read_u32(a[0] + 16),
            ) else {
                return Call::fail(Errno::EFAULT);
            };
            if on {
                return Call::fail(Errno::EPERM);
            }
            if f & !SS_DISABLE != 0 {
                return Call::fail(Errno::EINVAL);
            }
            if f & SS_DISABLE != 0 {
                cx.cur.altstack = (base, size, LINUX_SS_DISABLE);
            } else {
                if sz < MINSIGSTKSZ {
                    return Call::fail(Errno::ENOMEM);
                }
                cx.cur.altstack = (sp, sz, 0);
            }
        }
        Call::done(0, Post::Bsd)
    }

    /// `sigsuspend(mask)` (the mask by value): wait for a signal with `mask`
    /// blocked; always `EINTR`.
    pub(super) fn darwin_sigsuspend(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        if mem.write_u64(s, abi::sigset_to_linux(a[0] as u32)).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::linux(Sysno::RtSigsuspend, [s, 8, 0, 0, 0, 0], Post::Bsd)
    }

    /// `__sigwait(set, sig)`: wait for one of `set`, its number to `*sig`.
    pub(super) fn darwin_sigwait(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let Ok(set) = mem.read_u32(a[0]) else {
            return Call::fail(Errno::EFAULT);
        };
        if mem.write_u64(s, abi::sigset_to_linux(set)).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::linux(
            Sysno::RtSigtimedwait,
            [s, 0, 0, 8, 0, 0],
            Post::SigWait { user: a[1] },
        )
    }

    /// `sigpending(set)`: the pending set, Darwin's.
    pub(super) fn darwin_sigpending(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        Call::linux(
            Sysno::RtSigpending,
            [s, 8, 0, 0, 0, 0],
            Post::SigMask {
                user: a[0],
                scratch: s,
            },
        )
    }

    /// `setitimer(which, new, old)` and `getitimer(which, cur)`: Darwin's
    /// `struct itimerval` holds `timeval`s whose `tv_usec` is an `int`
    /// (the padding after it is anyone's), Linux's a `long`.
    pub(super) fn darwin_itimer(
        &self,
        cx: &mut ServiceCtx,
        set: bool,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let (new, old) = if set { (a[1], a[2]) } else { (0, a[1]) };
        if new != 0 {
            let Ok(v) = mem.read_vec(new, 32) else {
                return Call::fail(Errno::EFAULT);
            };
            let mut l = [0u8; 32];
            for o in [0usize, 16] {
                l[o..o + 8].copy_from_slice(&v[o..o + 8]);
                let us = i64::from(i32::from_le_bytes(v[o + 8..o + 12].try_into().unwrap()));
                l[o + 8..o + 16].copy_from_slice(&us.to_le_bytes());
            }
            if mem.write(s, &l).is_err() {
                return Call::fail(Errno::EFAULT);
            }
        }
        let lold = if old == 0 { 0 } else { s + 32 };
        if set {
            Call::linux(
                Sysno::Setitimer,
                [a[0], if new == 0 { 0 } else { s }, lold, 0, 0, 0],
                Post::Itimer {
                    user: old,
                    scratch: s + 32,
                },
            )
        } else {
            Call::linux(
                Sysno::Getitimer,
                [a[0], lold, 0, 0, 0, 0],
                Post::Itimer {
                    user: old,
                    scratch: s + 32,
                },
            )
        }
    }

    /// `__semwait_signal(cond, mutex, timeout?, relative, sec, nsec)` with no
    /// mutex: libSystem's `nanosleep`, which waits on a semaphore of its own
    /// no one signals — a sleep that ends with `ETIMEDOUT`, or `EINTR` when
    /// a signal comes. (With a mutex to signal: unsupported.)
    pub(super) fn darwin_semwait_signal(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        if a[1] != 0 {
            self.note_unsupported("Darwin __semwait_signal on semaphores", 0);
            return Call::fail(Errno::ENOSYS);
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        if a[2] == 0 {
            // No timeout: until a signal.
            if mem.write_u64(s, cx.cur.blocked).is_err() {
                return Call::fail(Errno::EFAULT);
            }
            return Call::linux(Sysno::RtSigsuspend, [s, 8, 0, 0, 0, 0], Post::Bsd);
        }
        if mem.write_u64(s, a[4]).is_err() || mem.write_u64(s + 8, a[5]).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        // Relative (CLOCK_MONOTONIC), or a time of day (CLOCK_REALTIME,
        // TIMER_ABSTIME). Interrupted, it fails: no restart.
        cx.restartable = false;
        let (clock, flags) = if a[3] == 0 { (0, 1) } else { (1, 0) };
        Call::linux(
            Sysno::ClockNanosleep,
            [clock, flags, s, 0, 0, 0],
            Post::SemwaitSignal,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_frame_is_xnus() {
        assert_eq!(FRAME_SIZE, 976);
        assert_eq!(MCONTEXT_AT % 16, 0);
        assert_eq!(MC_NS, MC_SS + 272);
        assert_eq!(SS_FLAGS, 268);
    }

    #[test]
    fn the_alternate_stack_is_where_sp_is() {
        let alt = (0x1000, 0x8000, 0);
        assert!(on_alt_stack(alt, 0x9000));
        assert!(on_alt_stack(alt, 0x2000));
        assert!(!on_alt_stack(alt, 0x1000));
        assert!(!on_alt_stack(alt, 0xa000));
        assert!(!on_alt_stack((0x1000, 0x8000, LINUX_SS_DISABLE), 0x2000));
    }
}
