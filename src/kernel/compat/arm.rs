//! The ARM EABI system-call layer: every `svc` of a 32-bit ARM (AArch32)
//! task, run as Linux/arm64 runs one (`CONFIG_COMPAT`).
//!
//! [`crate::abi::arch::arm::entry`] says what each call is; this runs it,
//! as [`super`] runs an i386 one: an [`Entry::Call`] is its aarch64
//! counterpart with widened arguments and its structures converted through
//! the same scratch copy; a [`Compat`] translation that shares its name with
//! an i386 one is that one (the translations name their calls by x86-64
//! number, which [`super::Target`] maps to the same handler, the policy
//! seeing the aarch64 number); the rest are ARM's own: `sigreturn`s
//! ([`crate::kernel::signal`]), the legacy calls aarch64 has no number for,
//! and the private `cacheflush`, `set_tls` and undefined numbers.
//!
//! What a program starts with is here too: AArch32 user mode (Thumb when
//! its entry's bit 0 is set, `compat_start_thread`), the `[vectors]` page
//! and the `[sigpage]` ([`crate::vcpu::kuser32`]).

use std::collections::HashMap;
use std::sync::OnceLock;

use super::Target;
use crate::abi::arch::arm::{self as abi_arm, Compat, Entry, Ret, signal as s};
use crate::abi::arch::{Sysno, aarch64, i386};
use crate::abi::errno::Errno;
use crate::kernel::{Kernel, ServiceCtx, err};
use crate::vcpu::mem::{MemError, PAGE_SIZE, Prot};
use crate::vcpu::{GuestMemory, Vcpu, kuser32};

/// `ILL_ILLTRP`: an undefined private call.
const ILL_ILLTRP: i32 = 4;
/// `SIGILL`.
const SIGILL: u64 = 4;

/// The aarch64 number of the call the kernel runs as `sys`, for what an
/// ARM task's policy and trace see of a call a translation makes; `None`
/// for one aarch64 has no number for.
pub(super) fn aarch64_number(sys: Sysno) -> Option<u64> {
    static TABLE: OnceLock<HashMap<Sysno, u64>> = OnceLock::new();
    TABLE
        .get_or_init(|| {
            let mut t = HashMap::new();
            // Lowest number first, should two decode alike.
            for nr in (0..1024).rev() {
                match aarch64::decode(nr) {
                    Sysno::Unknown(_) | Sysno::NiSyscall => {}
                    sys => {
                        t.insert(sys, nr);
                    }
                }
            }
            t
        })
        .get(&sys)
        .copied()
}

/// Where the `svc` of the system call an AArch32 vcpu stopped at is: its
/// `pc` until the call returns ([`Vcpu::set_syscall_ret`] steps past it, 2
/// bytes in Thumb state, 4 in ARM state), as for an aarch64 `svc`.
pub(in crate::kernel) fn arm_svc_pc(vcpu: &dyn Vcpu) -> u64 {
    vcpu.pc() & 0xffff_ffff
}

/// Put a freshly loaded ARM program's vcpu in AArch32 user mode at `entry`
/// with its stack at `sp`, as arm64's `compat_start_thread`: Thumb state
/// when bit 0 of `entry` is set, the rest of `CPSR` clear (little-endian,
/// no IT block, interrupts unmasked). Whether the vcpu can run AArch32.
#[must_use]
pub(in crate::kernel) fn start_thread_arm(vcpu: &mut dyn Vcpu, entry: u64, sp: u64) -> bool {
    if !vcpu.set_aarch32(true) {
        return false;
    }
    let t = if entry & 1 != 0 { s::CPSR_T } else { 0 };
    vcpu.set_rflags(u64::from(s::CPSR_MODE_USR | t));
    vcpu.set_pc(entry & 0xffff_fffe);
    vcpu.set_sp(sp & 0xffff_ffff);
    true
}

/// Whether `vcpu` can run AArch32 code, asked of a copy so its own state
/// is untouched (an `execve` checks before it tears the old image down).
pub(in crate::kernel) fn can_run_aarch32(vcpu: &dyn Vcpu) -> bool {
    vcpu.aarch32() || vcpu.fork().is_ok_and(|mut v| v.set_aarch32(true))
}

/// Map an ARM program's special pages (`aarch32_setup_additional_pages`):
/// the `[vectors]` page at [`kuser32::VECTORS_BASE`], read and execute only,
/// if the address space reaches it, and the `[sigpage]` at `sigpage`.
pub(in crate::kernel) fn map_arm_pages(
    mem: &mut GuestMemory,
    sigpage: u64,
) -> Result<(), MemError> {
    let v = kuser32::VECTORS_BASE;
    if v >= mem.base() && v + PAGE_SIZE <= mem.base() + mem.size() {
        mem.map(v, PAGE_SIZE, kuser32::VECTORS.prot)?;
        mem.write_init(v, &kuser32::vectors_page())?;
        mem.mark_file_backed(v, PAGE_SIZE);
    }
    mem.map(sigpage, PAGE_SIZE, kuser32::SIGPAGE.prot)?;
    mem.write_init(sigpage, &kuser32::sigpage())?;
    mem.mark_file_backed(sigpage, PAGE_SIZE);
    mem.set_sigpage(sigpage);
    Ok(())
}

/// The i386 translation an ARM one is (the same name, the same work); `None`
/// for ARM's own.
const fn as_i386(how: Compat) -> Option<i386::Compat> {
    use i386::Compat as I;
    Some(match how {
        Compat::Nice => I::Nice,
        Compat::Sigsuspend => I::Sigsuspend,
        Compat::Sigprocmask => I::Sigprocmask,
        Compat::RtSigtimedwait { time64 } => I::RtSigtimedwait { time64 },
        Compat::RtSigqueueinfo => I::RtSigqueueinfo,
        Compat::RtTgsigqueueinfo => I::RtTgsigqueueinfo,
        Compat::Getgroups16 => I::Getgroups16,
        Compat::Setgroups16 => I::Setgroups16,
        Compat::Select => I::Select,
        Compat::Pselect6 { time64 } => I::Pselect6 { time64 },
        Compat::Getdents => I::Getdents,
        Compat::Mmap2 => I::Mmap2,
        Compat::Statfs64 { fd } => I::Statfs64 { fd },
        Compat::Sysinfo => I::Sysinfo,
        Compat::Llseek => I::Llseek,
        Compat::Fcntl { is64 } => I::Fcntl { is64 },
        Compat::Futex => I::Futex,
        Compat::SchedSetaffinity => I::SchedSetaffinity,
        Compat::SchedGetaffinity => I::SchedGetaffinity,
        Compat::IoSubmit => I::IoSubmit,
        Compat::Waitid => I::Waitid,
        Compat::SetRobustList => I::SetRobustList,
        Compat::GetRobustList => I::GetRobustList,
        Compat::Rwv { write } => I::Rwv { write },
        Compat::Prwv { write, flags } => I::Prwv { write, flags },
        Compat::Vmsplice => I::Vmsplice,
        Compat::ProcessVm { write } => I::ProcessVm { write },
        Compat::Sendmsg => I::Sendmsg,
        Compat::Recvmsg => I::Recvmsg,
        Compat::Sendmmsg => I::Sendmmsg,
        Compat::Recvmmsg { time64 } => I::Recvmmsg { time64 },
        Compat::Getsockopt => I::Getsockopt,
        Compat::Setsockopt => I::Setsockopt,
        Compat::Semctl => I::Semctl,
        Compat::Shmctl => I::Shmctl,
        Compat::Shmat => I::Shmat,
        Compat::Msgsnd => I::Msgsnd,
        Compat::Msgrcv => I::Msgrcv,
        Compat::Msgctl => I::Msgctl,
        Compat::Prctl => I::Prctl,
        Compat::Seccomp => I::Seccomp,
        Compat::Sigreturn
        | Compat::RtSigreturn
        | Compat::Legacy { .. }
        | Compat::Cacheflush
        | Compat::SetTls
        | Compat::Undef => return None,
    })
}

impl Kernel {
    /// Run ARM EABI call `entry` with argument registers `regs` (`r0`-`r5`,
    /// each zero-extended). The policy has seen it already.
    pub(in crate::kernel) fn arm_call(
        &self,
        cx: &mut ServiceCtx,
        entry: Entry,
        regs: [u64; 6],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        match entry {
            Entry::Absent => err(Errno::ENOSYS),
            Entry::Call {
                nr,
                signed,
                args,
                ptrs,
                ret,
            } => {
                let mut a = abi_arm::widen(signed, args, regs);
                let t = Target::A64(nr);
                let r = if ptrs.is_empty() {
                    self.run_target(cx, t, a, false, vcpu, mem)
                } else {
                    match self.call_with_ptrs(cx, t, &mut a, ptrs, false, vcpu, mem) {
                        Ok(r) | Err(r) => r,
                    }
                };
                match ret {
                    Ret::Id16 if r > 0xffff => 65534,
                    _ => r,
                }
            }
            Entry::Compat { nr, how } => self.arm_compat(cx, nr, how, regs, vcpu, mem),
        }
    }

    /// An ARM call with a translation of its own; `nr` the aarch64 call it
    /// amounts to (`u64::MAX`: none).
    fn arm_compat(
        &self,
        cx: &mut ServiceCtx,
        nr: u64,
        how: Compat,
        a: [u64; 6],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        match how {
            Compat::Sigreturn => Self::sys_sigreturn_arm(cx, false, vcpu, mem),
            Compat::RtSigreturn => Self::sys_sigreturn_arm(cx, true, vcpu, mem),
            Compat::Legacy { sys, signed, ptrs } => {
                let mut w = abi_arm::widen(signed, None, a);
                let t = Target::Sys(sys, nr);
                if ptrs.is_empty() {
                    self.run_target(cx, t, w, false, vcpu, mem)
                } else {
                    match self.call_with_ptrs(cx, t, &mut w, ptrs, false, vcpu, mem) {
                        Ok(r) | Err(r) => r,
                    }
                }
            }
            Compat::Cacheflush => Self::arm_cacheflush(a, vcpu, mem),
            Compat::SetTls => {
                // `TPIDRURO`, which the program reads (and `__kuser_get_tls`
                // returns); kept for a debugger and a `clone`'s copy.
                vcpu.set_tls(a[0] & 0xffff_ffff);
                cx.cur.fs_base = a[0] & 0xffff_ffff;
                0
            }
            Compat::Undef => {
                // `compat_arm_syscall`: `SIGILL` at the `svc`, the call
                // returning 0.
                force_fault_signal(cx, SIGILL, ILL_ILLTRP, arm_svc_pc(vcpu));
                0
            }
            other => match as_i386(other) {
                Some(i) => self.compat(cx, i, a, vcpu, mem),
                None => err(Errno::ENOSYS),
            },
        }
    }

    /// `cacheflush(start, end, flags)` (`do_compat_cache_op`): `EINVAL` for
    /// `end < start` or any `flags`, `EFAULT` if a page of the range isn't
    /// mapped readable (the cache maintenance faults), else the vcpu makes
    /// its instruction cache coherent with the range.
    fn arm_cacheflush(a: [u64; 6], vcpu: &mut dyn Vcpu, mem: &GuestMemory) -> i64 {
        let (start, end, flags) = (a[0] & 0xffff_ffff, a[1] & 0xffff_ffff, a[2]);
        if end < start || flags & 0xffff_ffff != 0 {
            return err(Errno::EINVAL);
        }
        let from = start - start % PAGE_SIZE;
        if mem.first_unmapped(from, end).is_some()
            || mem
                .first_prot(from, end, |q| !q.contains(Prot::READ))
                .is_some()
        {
            return err(Errno::EFAULT);
        }
        vcpu.flush_icache(start, end);
        0
    }
}

/// Force synchronous signal `sig` on the task with `si_code` `code` and
/// `si_addr` `addr`, as Linux's `force_sig_fault`: blocked or ignored, it is
/// unblocked and its action reset, so that it kills.
pub(in crate::kernel) fn force_fault_signal(cx: &mut ServiceCtx, sig: u64, code: i32, addr: u64) {
    let bit = 1u64 << (sig - 1);
    if cx.cur.blocked & bit != 0 || cx.cur.handlers.get(sig as usize).handler == 1 {
        cx.cur.blocked &= !bit;
        cx.cur
            .handlers
            .set(sig as usize, crate::kernel::SigAction::default());
    }
    cx.cur.pending |= bit;
    // `si_addr` is where a 64-bit `siginfo`'s `si_pid` and `si_uid` are.
    cx.cur.post_siginfo(
        sig,
        crate::kernel::QueuedSig {
            code,
            errno: 0,
            pid: addr as u32 as i32,
            uid: (addr >> 32) as u32,
            value: 0,
        },
    );
}

#[cfg(test)]
mod tests;
