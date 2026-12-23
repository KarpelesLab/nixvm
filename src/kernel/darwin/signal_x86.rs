//! The x86-64 signal frame and `sigreturn` (`bsd/dev/i386/unix_signal.c`).
//!
//! The same `siginfo` (104 bytes) and `ucontext` (56) as arm64's, and this
//! CPU's `mcontext`: the exception state (`trapno`, `cpu`, `err`,
//! `faultvaddr`; 16 bytes), the thread state (`rax`, `rbx`, `rcx`, `rdx`,
//! `rdi`, `rsi`, `rbp`, `rsp`, `r8`–`r15`, `rip`, `rflags`, `cs`, `fs`,
//! `gs`; 168) and the float state — `x86_float_state64_t` (two reserved
//! `int`s, the 512-byte `FXSAVE` image, one more reserved; 524) in
//! `struct mcontext64` (712), or, on a CPU with AVX, `x86_avx_state64_t`
//! (that, 64 reserved bytes and the sixteen `ymm` upper halves; 844) in
//! `struct mcontext_avx64` (1032). Which one is the CPU's, in `sendsig` and
//! in `sigreturn` alike; `uc_mcsize` says it.
//!
//! From the interrupted stack pointer (or the top of the alternate stack),
//! downwards: the 128-byte red zone, the `ucontext`, the `siginfo`, the
//! `mcontext`; then the trampoline's stack pointer, 16-aligned less the
//! return address a call would have pushed. The trampoline (`_sigtramp`)
//! starts as a function would:
//!
//! ```text
//! rdi handler, rsi infostyle, rdx signal, rcx &siginfo, r8 &ucontext, r9 token
//! ```

use super::signal::{
    REDZONE, SIGINFO_SIZE, SS_ONSTACK, SigFacts, UC_FLAVOR, UC_TRAD, UCONTEXT_SIZE, Validation,
    on_alt_stack,
};
use super::x86::THREAD_STATE;
use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::errno::Errno;
use crate::darwin::abi;
use crate::vcpu::{GuestMemory, Vcpu};

/// `sizeof(struct mcontext64)`, `sizeof(struct mcontext_avx64)`.
const MCONTEXT_SIZE: u64 = 712;
const MCONTEXT_AVX_SIZE: u64 = 1032;
/// In the `mcontext`: the thread state, the float state; in the float
/// state, the `FXSAVE` image and (AVX) the `ymm` upper halves.
const MC_SS: usize = 16;
const MC_FS: usize = MC_SS + 168;
const FS_FXSAVE: usize = 8;
const FS_YMMH: usize = 8 + 512 + 4 + 64;
/// In the thread state, after the sixteen general registers.
const SS_RIP: usize = 16 * 8;
const SS_RFLAGS: usize = SS_RIP + 8;
const SS_CS: usize = SS_RFLAGS + 8;
/// `USER64_CS`: the code segment a 64-bit thread's saved state names.
const USER64_CS: u64 = 0x2b;

/// The `XSAVE` area ([`Vcpu::simd_state`]): the legacy region, the header's
/// `XSTATE_BV`, the AVX component.
const XSAVE_LEGACY: usize = 512;
const XSAVE_BV: usize = 512;
const XSAVE_YMMH: std::ops::Range<usize> = 576..832;

fn put32(f: &mut [u8], at: usize, v: u32) {
    f[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn put64(f: &mut [u8], at: usize, v: u64) {
    f[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

impl Kernel {
    /// [`Kernel::darwin_push_sigframe`] for an x86-64 task, whose vcpu is at
    /// the instruction the signal interrupted (out of any system call).
    pub(super) fn darwin_push_sigframe_x86(
        &self,
        cx: &mut ServiceCtx,
        sig: u64,
        si: &SigFacts,
        restore: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> bool {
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
        let simd = vcpu.simd_state();
        let avx = simd.len() >= XSAVE_YMMH.end;
        let mcsize = if avx {
            MCONTEXT_AVX_SIZE
        } else {
            MCONTEXT_SIZE
        };
        let uctx = base.wrapping_sub(REDZONE).wrapping_sub(UCONTEXT_SIZE);
        let sinfo = uctx.wrapping_sub(SIGINFO_SIZE);
        let mctx = sinfo.wrapping_sub(mcsize);
        let fp = (mctx & !15).wrapping_sub(8);

        // siginfo: signo, errno, code, pid, uid, status, addr, value, band,
        // pad[7] (pad[0] the interrupted stack pointer). The address is a
        // memory fault's, and otherwise where the thread was.
        let mut info = vec![0u8; SIGINFO_SIZE as usize];
        put32(&mut info, 0, dsig as u32);
        put32(&mut info, 4, si.errno as u32);
        put32(&mut info, 8, abi::si_code_from_linux(si.code) as u32);
        if si.fault.is_none() {
            put32(&mut info, 12, abi::pid_from_linux(i64::from(si.pid)) as u32);
            put32(&mut info, 16, si.uid);
        }
        put64(
            &mut info,
            24,
            si.fault.map_or_else(|| vcpu.pc(), |(addr, _)| addr),
        );
        put64(&mut info, 32, si.value);
        put64(&mut info, 48, cur_sp);

        // ucontext: onstack, sigmask, the stack (sp, size, flags), link,
        // mcsize, mcontext.
        let mut uc = vec![0u8; UCONTEXT_SIZE as usize];
        put32(&mut uc, 0, u32::from(oonstack));
        put32(&mut uc, 4, abi::sigset_from_linux(restore));
        put64(&mut uc, 8, fp);
        put64(&mut uc, 16, stack_size);
        put32(&mut uc, 24, if oonstack { SS_ONSTACK } else { 0 });
        put64(&mut uc, 40, mcsize);
        put64(&mut uc, 48, mctx);

        // mcontext: the exception state (a fault's trap number, error code
        // and address), the thread state, the float state.
        let mut mc = vec![0u8; mcsize as usize];
        if let Some((addr, trap)) = si.fault {
            mc[..2].copy_from_slice(&((trap >> 32) as u16).to_le_bytes());
            put32(&mut mc, 4, trap as u32);
            put64(&mut mc, 8, addr);
        }
        for (i, &r) in THREAD_STATE.iter().enumerate() {
            put64(&mut mc, MC_SS + i * 8, vcpu.reg(r));
        }
        put64(&mut mc, MC_SS + SS_RIP, vcpu.pc());
        put64(&mut mc, MC_SS + SS_RFLAGS, vcpu.rflags());
        put64(&mut mc, MC_SS + SS_CS, USER64_CS);
        if simd.len() >= XSAVE_LEGACY {
            let at = MC_FS + FS_FXSAVE;
            mc[at..at + XSAVE_LEGACY].copy_from_slice(&simd[..XSAVE_LEGACY]);
        }
        if avx {
            let at = MC_FS + FS_YMMH;
            mc[at..at + XSAVE_YMMH.len()].copy_from_slice(&simd[XSAVE_YMMH]);
        }
        if mem.write(mctx, &mc).is_err()
            || mem.write(sinfo, &info).is_err()
            || mem.write(uctx, &uc).is_err()
        {
            return false;
        }

        let token = uctx ^ self.darwin_sig_token(cx);
        if crate::darwin::trace_enabled() {
            self.trace_line(format!(
                "[darwin] pid={} signal {dsig} at pc {:#x}: handler {:#x} via {tramp:#x}, frame {mctx:#x}",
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
        // rdi, rsi, rdx, rcx, r8, r9.
        for (r, v) in
            [7, 6, 2, 1, 8, 9]
                .into_iter()
                .zip([act.handler, style, dsig, sinfo, uctx, token])
        {
            vcpu.set_reg(r, v);
        }
        vcpu.set_sp(fp);
        vcpu.set_rflags(0);
        vcpu.set_pc(tramp);
        Self::enter_handler_mask(cx, sig);
        true
    }

    /// `__sigreturn(uctx, infostyle, token)` on x86-64: the mask, registers
    /// and float state from the frame.
    pub(super) fn darwin_sigreturn_x86(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let uctx = a[0];
        let Ok(uc) = mem.read_vec(uctx, UCONTEXT_SIZE as usize) else {
            return Call::fail(Errno::EFAULT);
        };
        // The state the CPU has says how big the `mcontext` is, as in XNU.
        let mut simd = vcpu.simd_state();
        let avx = simd.len() >= XSAVE_YMMH.end;
        let mcsize = if avx {
            MCONTEXT_AVX_SIZE
        } else {
            MCONTEXT_SIZE
        };
        let Ok(mc) = mem.read_vec(u64_at(&uc, 48), mcsize as usize) else {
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
        let set = u32::from_le_bytes(uc[4..8].try_into().unwrap());
        let mask = abi::sigset_to_linux(set) & !((1 << (9 - 1)) | (1 << (19 - 1))); // SIGKILL, SIGSTOP
        cx.cur.blocked = mask | (cx.cur.blocked & !darwin_bits);
        // The registers: out of the call first, then the frame's (the
        // segments stay the thread's own; the flags are kept to what a
        // program may set).
        vcpu.settle_syscall_return();
        for (i, &r) in THREAD_STATE.iter().enumerate() {
            vcpu.set_reg(r, u64_at(&mc, MC_SS + i * 8));
        }
        vcpu.set_rflags(u64_at(&mc, MC_SS + SS_RFLAGS));
        vcpu.set_pc(u64_at(&mc, MC_SS + SS_RIP));
        if simd.len() >= XSAVE_LEGACY + 64 {
            let at = MC_FS + FS_FXSAVE;
            simd[..XSAVE_LEGACY].copy_from_slice(&mc[at..at + XSAVE_LEGACY]);
            // x87 and SSE are in use, and AVX with them.
            simd[XSAVE_BV] |= 0b11;
            if avx {
                let at = MC_FS + FS_YMMH;
                simd[XSAVE_YMMH].copy_from_slice(&mc[at..at + XSAVE_YMMH.len()]);
                simd[XSAVE_BV] |= 0b100;
            }
            vcpu.set_simd_state(&simd);
        }
        // Nothing to resume by `restart_syscall` from here on, and the
        // registers are the frame's.
        cx.cur.restart_block = None;
        cx.exec_ok = true;
        Call::done(0, Post::Redirect)
    }
}
