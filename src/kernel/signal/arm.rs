//! ARM signal frames, for a 32-bit ARM (AArch32) task: what arm64 builds for
//! one (`arch/arm64/kernel/signal32.c`), laid out as
//! [`crate::abi::arch::arm::signal`] says.
//!
//! A handler without `SA_SIGINFO` gets a `struct sigframe` (a `ucontext`
//! with `uc_flags` 0x5ac3c35a), one with it a `struct rt_sigframe` (the
//! 32-bit `siginfo`, then the same); either at `(sp - size) & !7`, `sp` the
//! alternate stack's top when it applies. The handler runs in Thumb state if
//! its address has bit 0 set, with `r0` the signal (`r1` and `r2` the
//! `siginfo` and `ucontext` for an `rt` frame), and returns to `sa_restorer`
//! or, without `SA_RESTORER`, to the `[sigpage]` code that calls `sigreturn`
//! or `rt_sigreturn` ([`crate::vcpu::kuser32::sigreturn_trampoline`]), which
//! restore the context from the frame at `sp`.

use super::{SA_RESTORER, SA_SIGINFO, SiFields};
use crate::abi::arch::arm::signal as s;
use crate::kernel::compat::{force_fault_signal, siginfo_narrow};
use crate::kernel::{Kernel, SA_ONSTACK, SIGSEGV, SS_DISABLE, ServiceCtx};
use crate::vcpu::mem::{PAGE_SIZE, Prot};
use crate::vcpu::{GuestMemory, Vcpu, kuser32};

/// `ESR_ELx_WNR`: a data abort was a write.
const ESR_WNR: u64 = 1 << 6;
/// `FSR_WRITE_SHIFT`: where the compat `error_code` reports it.
const FSR_WRITE_SHIFT: u32 = 11;
/// `SS_ONSTACK`.
const SS_ONSTACK: u32 = 1;
/// `SEGV_MAPERR`, `SEGV_ACCERR`.
const SEGV_MAPERR: i32 = 1;
const SEGV_ACCERR: i32 = 2;
/// The `CPSR` bits that are `RES0` for AArch32 (`SPSR_EL1_AARCH32_RES0_BITS`:
/// bits 20-23, and `J`/`DIT` are not kept from user space either).
const CPSR_RES0: u32 = 0x00f0_0000 | (1 << 24);
/// The `PSR_f` field (`N Z C V Q`, `IT[1:0]`, `J`), which a handler starts
/// with clear (`compat_setup_return`).
const CPSR_F_FIELD: u32 = 0xff00_0000;

/// The VFP register file of an AArch32 task: `d0`-`d31` and `FPSCR`, the
/// `struct user_vfp` the frames and `PTRACE_GETVFPREGS` carry. An AArch32
/// vcpu's FP state ([`Vcpu::simd_state`]) is laid out as that payload is:
/// `d0`-`d31` (32 x 8 bytes, little-endian), then `FPSCR` (4 bytes). This
/// is the one place that converts between them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::kernel) struct Vfp32 {
    pub(in crate::kernel) d: [u64; 32],
    pub(in crate::kernel) fpscr: u32,
}

/// The AArch32 FP state's size: `d0`-`d31`, `FPSCR`.
const VFP_STATE_SIZE: usize = 32 * 8 + 4;

impl Vfp32 {
    /// From an AArch32 vcpu's FP state; `None` for one without it.
    #[must_use]
    pub(in crate::kernel) fn from_simd(b: &[u8]) -> Option<Self> {
        if b.len() < VFP_STATE_SIZE {
            return None;
        }
        let mut v = Self {
            fpscr: u32::from_le_bytes(b[256..260].try_into().unwrap()),
            ..Self::default()
        };
        for (i, d) in v.d.iter_mut().enumerate() {
            *d = u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap());
        }
        Some(v)
    }

    /// As an AArch32 vcpu's FP state.
    #[must_use]
    pub(in crate::kernel) fn to_simd(self) -> Vec<u8> {
        let mut b = Vec::with_capacity(VFP_STATE_SIZE);
        for d in &self.d {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&self.fpscr.to_le_bytes());
        b
    }

    /// The task's, from its vcpu.
    pub(in crate::kernel) fn read(vcpu: &dyn Vcpu) -> Option<Self> {
        Self::from_simd(&vcpu.simd_state())
    }

    /// Load into the task's vcpu.
    pub(in crate::kernel) fn write(&self, vcpu: &mut dyn Vcpu) {
        vcpu.set_simd_state(&self.to_simd());
    }
}

fn put32(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 4].copy_from_slice(&(v as u32).to_le_bytes());
}

fn get32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

/// Whether a saved `CPSR` is one a task may return to user mode with
/// (`valid_compat_regs`): user mode, `A`, `I` and `F` clear. `cpsr` comes
/// back with its `RES0` bits and `E` cleared, and when it isn't valid,
/// with only the bits arm keeps, in user mode.
fn sanitize_cpsr(cpsr: &mut u32) -> bool {
    *cpsr &= !(CPSR_RES0 | s::CPSR_E);
    let valid = *cpsr & s::CPSR_MODE_MASK == s::CPSR_MODE_USR
        && *cpsr & (s::CPSR_A | s::CPSR_I | s::CPSR_F) == 0;
    if !valid {
        *cpsr = (*cpsr & s::CPSR_SIGRETURN_KEEP) | s::CPSR_MODE_USR;
    }
    valid
}

impl Kernel {
    /// Build the ARM frame for `sig` (see above) and enter the handler.
    /// Whether the frame could be written.
    pub(super) fn push_sigframe_arm(
        &self,
        cx: &mut ServiceCtx,
        sig: u64,
        si: &SiFields,
        restore_mask: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> bool {
        let act = cx.cur.handlers.get(sig as usize);
        let rt = act.flags & SA_SIGINFO != 0;
        let cur_sp = vcpu.sp() & 0xffff_ffff;
        let (alt_sp, alt_size, alt_flags) = cx.cur.altstack;
        let alt_on = alt_size != 0 && alt_flags & SS_DISABLE == 0;
        let on_alt = alt_on && cur_sp.wrapping_sub(alt_sp) < alt_size;
        let base = if act.flags & SA_ONSTACK != 0 && alt_on && !on_alt {
            (alt_sp + alt_size) & 0xffff_ffff
        } else {
            cur_sp
        };
        let size = if rt {
            s::RT_SIGFRAME_SIZE
        } else {
            s::SIGFRAME_SIZE
        };
        // ATPCS: 8-byte aligned.
        let frame = base.wrapping_sub(size as u64) & 0xffff_fff8;
        let mut b = vec![0u8; size];
        let sf = if rt {
            let info = siginfo_narrow(&Self::siginfo64(sig, si));
            b[s::RT_SIGFRAME_INFO..s::RT_SIGFRAME_INFO + 128].copy_from_slice(&info);
            s::RT_SIGFRAME_SIG
        } else {
            0
        };
        let uc = sf + s::SIGFRAME_UC;
        if rt {
            // `__compat_save_altstack`.
            let ss_flags = if !alt_on {
                u64::from(SS_DISABLE as u32)
            } else if on_alt {
                u64::from(SS_ONSTACK)
            } else {
                0
            };
            put32(&mut b, uc + s::UC_STACK, alt_sp);
            put32(&mut b, uc + s::UC_STACK + 4, ss_flags);
            put32(&mut b, uc + s::UC_STACK + 8, alt_size);
        } else {
            put32(&mut b, uc + s::UC_FLAGS, u64::from(s::UC_FLAGS_SIGFRAME));
        }
        // `struct sigcontext`.
        let mc = uc + s::UC_MCONTEXT;
        let write_fault = si.fault && si.esr & ESR_WNR != 0;
        put32(&mut b, mc + s::SC_TRAP_NO, 0);
        put32(
            &mut b,
            mc + s::SC_ERROR_CODE,
            u64::from(u32::from(write_fault) << FSR_WRITE_SHIFT),
        );
        put32(&mut b, mc + s::SC_OLDMASK, restore_mask);
        for r in 0..=14 {
            let v = if r == 13 { cur_sp } else { vcpu.reg(r) };
            put32(&mut b, mc + s::SC_R0 + 4 * r, v);
        }
        put32(&mut b, mc + s::SC_PC, vcpu.pc());
        let cpsr = vcpu.rflags() as u32;
        put32(&mut b, mc + s::SC_CPSR, u64::from(cpsr));
        put32(
            &mut b,
            mc + s::SC_FAULT_ADDRESS,
            if si.fault { si.addr } else { 0 },
        );
        // `uc_sigmask`: the two words of a `compat_sigset_t`.
        b[uc + s::UC_SIGMASK..uc + s::UC_SIGMASK + 8].copy_from_slice(&restore_mask.to_le_bytes());
        // The VFP block, then `end_magic` (0).
        let regspace = uc + s::UC_REGSPACE;
        if let Some(vfp) = Vfp32::read(vcpu) {
            put32(&mut b, regspace + s::VFP_OFF_MAGIC, u64::from(s::VFP_MAGIC));
            put32(
                &mut b,
                regspace + s::VFP_OFF_SIZE,
                s::VFP_STORAGE_SIZE as u64,
            );
            for (i, d) in vfp.d.iter().enumerate() {
                let o = regspace + s::VFP_OFF_FPREGS + 8 * i;
                b[o..o + 8].copy_from_slice(&d.to_le_bytes());
            }
            put32(&mut b, regspace + s::VFP_OFF_FPSCR, u64::from(vfp.fpscr));
            put32(&mut b, regspace + s::VFP_OFF_FPEXC, u64::from(s::VFP_FPEXC));
        }
        if mem.write(frame, &b).is_err() {
            return false;
        }
        // `compat_setup_return`.
        let handler = act.handler & 0xffff_ffff;
        let thumb = handler & 1 != 0;
        let retcode = if act.flags & SA_RESTORER != 0 {
            act.restorer & 0xffff_ffff
        } else {
            match self.arm_sigpage(cx, mem) {
                Some(page) => kuser32::sigreturn_trampoline(page, thumb, rt),
                None => return false,
            }
        };
        let mut spsr = cpsr & !(CPSR_F_FIELD | s::CPSR_E | s::CPSR_IT_MASK | s::CPSR_T);
        if thumb {
            spsr |= s::CPSR_T;
        }
        vcpu.set_reg(0, sig);
        if rt {
            vcpu.set_reg(1, frame + s::RT_SIGFRAME_INFO as u64);
            vcpu.set_reg(2, frame + (s::RT_SIGFRAME_SIG + s::SIGFRAME_UC) as u64);
        }
        vcpu.set_reg(14, retcode);
        vcpu.set_sp(frame);
        vcpu.set_rflags(u64::from(spsr));
        vcpu.set_pc(handler & !1);
        Self::enter_handler_mask(cx, sig);
        true
    }

    /// The process's `[sigpage]`, mapped now if it has none (it was unmapped,
    /// say): what a handler without `SA_RESTORER` returns through.
    fn arm_sigpage(&self, cx: &mut ServiceCtx, mem: &mut GuestMemory) -> Option<u64> {
        if let Some(page) = mem.sigpage()
            && mem.page_prot(page).is_some_and(|p| p.contains(Prot::EXEC))
        {
            return Some(page);
        }
        let page = {
            let mut sh = self.shared.lock().unwrap();
            self.alloc_mmap(&mut sh, cx, PAGE_SIZE)?
        };
        mem.map(page, PAGE_SIZE, kuser32::SIGPAGE.prot).ok()?;
        mem.write_init(page, &kuser32::sigpage()).ok()?;
        mem.mark_file_backed(page, PAGE_SIZE);
        mem.set_sigpage(page);
        Some(page)
    }

    /// ARM `sigreturn` (`rt` false) and `rt_sigreturn`: restore the context
    /// in the frame at `sp`, its signal mask, VFP registers and (for `rt`)
    /// alternate stack, and resume where the signal came, returning the
    /// restored `r0`. A frame that isn't 8-byte aligned or can't be read
    /// leaves the registers as they are, returns 0 and forces a `SIGSEGV`;
    /// one with a `CPSR` that isn't a user one or a bad VFP block is
    /// restored (in user mode), returns 0 and does the same.
    pub(in crate::kernel) fn sys_sigreturn_arm(
        cx: &mut ServiceCtx,
        rt: bool,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        // Nothing to resume by `restart_syscall` from here on.
        cx.cur.restart_block = None;
        let sp = vcpu.sp() & 0xffff_ffff;
        let sf = if rt {
            sp + s::RT_SIGFRAME_SIG as u64
        } else {
            sp
        };
        let frame = if sp & 7 == 0 {
            mem.read_vec(sf, s::SIGFRAME_SIZE).ok()
        } else {
            None
        };
        let Some(b) = frame else {
            Self::arm_badframe(cx, sp, mem);
            return 0;
        };
        let uc = s::SIGFRAME_UC;
        let mask = u64::from(get32(&b, uc + s::UC_SIGMASK))
            | u64::from(get32(&b, uc + s::UC_SIGMASK + 4)) << 32;
        // SIGKILL and SIGSTOP can't be blocked.
        cx.cur.blocked = mask & !((1 << 8) | (1 << 18));
        let mc = uc + s::UC_MCONTEXT;
        let reg = |r: usize| u64::from(get32(&b, mc + s::SC_R0 + 4 * r));
        for r in 0..=14 {
            if r != 13 {
                vcpu.set_reg(r, reg(r));
            }
        }
        vcpu.set_sp(reg(13));
        let mut cpsr = get32(&b, mc + s::SC_CPSR);
        let mut ok = sanitize_cpsr(&mut cpsr);
        vcpu.set_rflags(u64::from(cpsr));
        let pc = reg(15);
        vcpu.set_pc(if cpsr & s::CPSR_T != 0 { pc & !1 } else { pc });
        // The restored context is what the task resumes with: no return
        // value goes over its `r0`.
        cx.exec_ok = true;
        let regspace = uc + s::UC_REGSPACE;
        // A CPU without FP/SIMD saves no VFP block, and checks none.
        if ok && !vcpu.simd_state().is_empty() {
            let magic = get32(&b, regspace + s::VFP_OFF_MAGIC);
            let size = get32(&b, regspace + s::VFP_OFF_SIZE) as usize;
            if magic == s::VFP_MAGIC && size == s::VFP_STORAGE_SIZE {
                let mut vfp = Vfp32 {
                    fpscr: get32(&b, regspace + s::VFP_OFF_FPSCR),
                    ..Vfp32::default()
                };
                for (i, d) in vfp.d.iter_mut().enumerate() {
                    let o = regspace + s::VFP_OFF_FPREGS + 8 * i;
                    *d = u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
                }
                vfp.write(vcpu);
            } else {
                ok = false;
            }
        }
        if ok && rt {
            // `compat_restore_altstack`, unless running on it.
            let ss = uc + s::UC_STACK;
            let (cur_sp, cur_size, _) = cx.cur.altstack;
            if sp.wrapping_sub(cur_sp) >= cur_size {
                cx.cur.altstack = (
                    u64::from(get32(&b, ss)),
                    u64::from(get32(&b, ss + 8)),
                    u64::from(get32(&b, ss + 4)),
                );
            }
        }
        if !ok {
            vcpu.set_reg(0, 0);
            Self::arm_badframe(cx, sp, mem);
        }
        0
    }

    /// A bad signal frame at `sp` (`arm64_notify_segfault`): `SIGSEGV`.
    fn arm_badframe(cx: &mut ServiceCtx, sp: u64, mem: &GuestMemory) {
        let code = if mem.page_prot(sp).is_some() {
            SEGV_ACCERR
        } else {
            SEGV_MAPERR
        };
        force_fault_signal(cx, SIGSEGV, code, sp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vfp_state_is_the_user_vfp_payload() {
        let mut v = Vfp32 {
            fpscr: 0xf940_0000,
            ..Vfp32::default()
        };
        v.d[0] = 0x1111;
        v.d[31] = 0x3333;
        let b = v.to_simd();
        assert_eq!(b.len(), 260);
        assert_eq!(&b[0..8], &0x1111u64.to_le_bytes());
        assert_eq!(&b[248..256], &0x3333u64.to_le_bytes());
        assert_eq!(&b[256..260], &0xf940_0000u32.to_le_bytes());
        assert_eq!(Vfp32::from_simd(&b), Some(v));
        assert_eq!(Vfp32::from_simd(&[]), None);
    }

    #[test]
    fn a_saved_cpsr_returns_to_user_mode() {
        let mut ok = s::CPSR_MODE_USR | s::CPSR_T | s::CPSR_NZCV;
        assert!(sanitize_cpsr(&mut ok));
        assert_eq!(ok, s::CPSR_MODE_USR | s::CPSR_T | s::CPSR_NZCV);
        // Supervisor mode with IRQs masked: forced to user, a bad frame.
        let mut svc = 0x13 | s::CPSR_I | s::CPSR_Q;
        assert!(!sanitize_cpsr(&mut svc));
        assert_eq!(svc, s::CPSR_MODE_USR | s::CPSR_Q);
        // Big-endian data isn't kept.
        let mut be = s::CPSR_MODE_USR | s::CPSR_E;
        assert!(sanitize_cpsr(&mut be));
        assert_eq!(be, s::CPSR_MODE_USR);
    }
}
