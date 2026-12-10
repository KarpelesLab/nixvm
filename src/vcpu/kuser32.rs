//! The two special pages Linux/arm64 maps into a 32-bit ARM (AArch32) task
//! (`arch/arm64/kernel/vdso.c`, `aarch32_setup_additional_pages`), as data
//! the kernel maps at `execve`: no 32-bit vDSO (that needs
//! `CONFIG_COMPAT_VDSO`; programs fall back to the system calls).
//!
//! - `[vectors]` at [`VECTORS_BASE`] (0xffff0000), read and execute only
//!   (never writable, not even by `mprotect`: no `VM_MAYWRITE`), with the
//!   *kuser helpers* in its last 160 bytes, arm64's `kuser32.S` (ARM code;
//!   ARMv8 has `ldrexd`, `stlex`, `dmb ish`): [`vectors_page`], mapped as
//!   [`VECTORS`] says.
//! - `[sigpage]`, one page wherever `get_unmapped_area` puts it (the first
//!   free page top-down, mapped after the program and its interpreter),
//!   read and execute (writable by `mprotect`, `VM_MAYWRITE`, so a debugger
//!   can set breakpoints): arm64's `sigreturn32.S` at its start, the rest
//!   `COMPAT_SIGPAGE_POISON_WORD`: [`sigpage`]. A signal handler installed
//!   without `SA_RESTORER` returns to [`sigreturn_trampoline`] in it.
//!   Mapped as [`SIGPAGE`] says.

use crate::vcpu::mem::Prot;

/// `AARCH32_VECTORS_BASE`: where the vectors page is mapped (and the stack
/// top of an AArch32 task, `STACK_TOP`).
pub const VECTORS_BASE: u64 = 0xffff_0000;

/// One page.
pub const PAGE: usize = 4096;

/// How one of the special pages is mapped (`_install_special_mapping`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Special {
    /// Its name in `/proc/<pid>/maps`.
    pub name: &'static str,
    /// Its protection.
    pub prot: Prot,
    /// Whether `mprotect` may make it writable (`VM_MAYWRITE`).
    pub may_write: bool,
}

/// `[vectors]`, at [`VECTORS_BASE`]: [`vectors_page`].
pub const VECTORS: Special = Special {
    name: "[vectors]",
    prot: Prot::rx(),
    may_write: false,
};

/// `[sigpage]`, a page from `get_unmapped_area`: [`sigpage`].
pub const SIGPAGE: Special = Special {
    name: "[sigpage]",
    prot: Prot::rx(),
    may_write: true,
};

/// `__kuser_cmpxchg64(const int64_t *oldval, const int64_t *newval,
/// volatile int64_t *ptr)`: 0 (and `C` set) when `*ptr` was `*oldval` and
/// is now `*newval`.
pub const KUSER_CMPXCHG64: u64 = 0xffff_0f60;
/// `__kuser_memory_barrier()`.
pub const KUSER_MEMORY_BARRIER: u64 = 0xffff_0fa0;
/// `__kuser_cmpxchg(int32_t oldval, int32_t newval, volatile int32_t
/// *ptr)`: 0 (and `C` set) when `*ptr` was `oldval` and is now `newval`.
pub const KUSER_CMPXCHG: u64 = 0xffff_0fc0;
/// `__kuser_get_tls()`: `TPIDRURO` in `r0`.
pub const KUSER_GET_TLS: u64 = 0xffff_0fe0;
/// `__kuser_helper_version`: how many 32-byte helper slots there are.
pub const KUSER_HELPER_VERSION: u64 = 0xffff_0ffc;

/// The kuser helpers, `arch/arm64/kernel/kuser32.S`, as its `.inst` words
/// (little-endian ARM code; checked against `llvm-mc -triple=armv8a`), each
/// helper 32-byte aligned, copied to the end of the vectors page
/// (`aarch32_alloc_kuser_vdso_page`): 0xffff0f60-0xffff1000.
const KUSER: [u32; 40] = [
    // __kuser_cmpxchg64: 0xffff0f60
    0xe92d_00f0, // push      {r4, r5, r6, r7}
    0xe1c0_40d0, // ldrd      r4, r5, [r0]
    0xe1c1_60d0, // ldrd      r6, r7, [r1]
    0xe1b2_0f9f, // 1: ldrexd r0, r1, [r2]
    0xe030_3004, // eors      r3, r0, r4
    0x0031_3005, // eoreqs    r3, r1, r5
    0x01a2_3e96, // stlexdeq  r3, r6, [r2]
    0x0333_0001, // teqeq     r3, #1
    0x0aff_fff9, // beq       1b
    0xf57f_f05b, // dmb       ish
    0xe273_0000, // rsbs      r0, r3, #0
    0xe8bd_00f0, // pop       {r4, r5, r6, r7}
    0xe12f_ff1e, // bx        lr
    0,
    0,
    0, // .align 5
    // __kuser_memory_barrier: 0xffff0fa0
    0xf57f_f05b, // dmb       ish
    0xe12f_ff1e, // bx        lr
    0,
    0,
    0,
    0,
    0,
    0, // .align 5
    // __kuser_cmpxchg: 0xffff0fc0
    0xe192_3f9f, // 1: ldrex  r3, [r2]
    0xe053_3000, // subs      r3, r3, r0
    0x0182_3e91, // stlexeq   r3, r1, [r2]
    0x0333_0001, // teqeq     r3, #1
    0x0aff_fffa, // beq       1b
    0xf57f_f05b, // dmb       ish
    0xe273_0000, // rsbs      r0, r3, #0
    0xe12f_ff1e, // bx        lr
    // __kuser_get_tls: 0xffff0fe0
    0xee1d_0f70, // mrc       p15, 0, r0, c13, c0, 3
    0xe12f_ff1e, // bx        lr
    0,
    0,
    0,
    0,
    0, // .rep 5; .word 0
    // __kuser_helper_version: 0xffff0ffc
    (KUSER_BYTES >> 5) as u32,
];

/// The helpers' size: 160 bytes, so `__kuser_helper_version` is 5.
const KUSER_BYTES: usize = 40 * 4;

/// The vectors page: zero but for the kuser helpers at its end.
#[must_use]
pub fn vectors_page() -> Vec<u8> {
    let mut page = vec![0u8; PAGE];
    for (i, w) in KUSER.iter().enumerate() {
        let at = PAGE - KUSER_BYTES + 4 * i;
        page[at..at + 4].copy_from_slice(&w.to_le_bytes());
    }
    page
}

/// `COMPAT_SIGPAGE_POISON_WORD`: what fills the sigpage past the code (an
/// undefined instruction in ARM state, `udf` pairs in Thumb).
pub const SIGPAGE_POISON: u32 = 0xe7fd_def1;

/// Where in the sigpage each return path starts (`sigreturn32.S`, the
/// layout of arm's `sigreturn_codes`).
pub const SIGRETURN_ARM: u64 = 0;
pub const SIGRETURN_THUMB: u64 = 8;
pub const RT_SIGRETURN_ARM: u64 = 12;
pub const RT_SIGRETURN_THUMB: u64 = 20;

/// `__NR_compat32_sigreturn` and `__NR_compat32_rt_sigreturn`.
const NR_SIGRETURN: u8 = 119;
const NR_RT_SIGRETURN: u8 = 173;

/// arm64's `sigreturn32.S`, its `.byte`s: for `sigreturn` then
/// `rt_sigreturn`, `mov r7, #nr; svc #nr` in ARM state, then `movs r7, #nr;
/// svc #nr` in Thumb.
const SIGRET_CODE: [u8; 24] = [
    NR_SIGRETURN,
    0x70,
    0xa0,
    0xe3, // mov  r7, #__NR_compat32_sigreturn
    NR_SIGRETURN,
    0x00,
    0x00,
    0xef, // svc  #__NR_compat32_sigreturn
    NR_SIGRETURN,
    0x27, // movs r7, #__NR_compat32_sigreturn (Thumb)
    NR_SIGRETURN,
    0xdf, // svc  #__NR_compat32_sigreturn (Thumb)
    NR_RT_SIGRETURN,
    0x70,
    0xa0,
    0xe3, // mov  r7, #__NR_compat32_rt_sigreturn
    NR_RT_SIGRETURN,
    0x00,
    0x00,
    0xef, // svc  #__NR_compat32_rt_sigreturn
    NR_RT_SIGRETURN,
    0x27, // movs r7, #__NR_compat32_rt_sigreturn (Thumb)
    NR_RT_SIGRETURN,
    0xdf, // svc  #__NR_compat32_rt_sigreturn (Thumb)
];

/// The sigpage (`aarch32_alloc_sigpage`): the return code, then poison.
#[must_use]
pub fn sigpage() -> Vec<u8> {
    let mut page = SIGPAGE_POISON.to_le_bytes().repeat(PAGE / 4);
    page[..SIGRET_CODE.len()].copy_from_slice(&SIGRET_CODE);
    page
}

/// Where a handler returns without `SA_RESTORER` (`compat_setup_return`):
/// the sigpage at `base`, the code for a Thumb handler (bit 0 of its
/// address) and an `SA_SIGINFO` one (an `rt` frame), with bit 0 set for
/// Thumb code. What the kernel puts in `lr`.
#[must_use]
pub const fn sigreturn_trampoline(base: u64, thumb: bool, siginfo: bool) -> u64 {
    let idx = (thumb as u64) << 1;
    let idx = if siginfo { idx + 3 } else { idx };
    base + (idx << 2) + thumb as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(page: &[u8], va: u64) -> u32 {
        let at = (va - VECTORS_BASE) as usize;
        u32::from_le_bytes(page[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn kuser_helpers_sit_where_linux_puts_them() {
        let v = vectors_page();
        assert_eq!(v.len(), PAGE);
        assert!(v[..PAGE - KUSER_BYTES].iter().all(|&b| b == 0));
        assert_eq!(word(&v, KUSER_HELPER_VERSION), 5);
        assert_eq!(word(&v, KUSER_CMPXCHG64), 0xe92d_00f0); // push
        assert_eq!(word(&v, KUSER_MEMORY_BARRIER), 0xf57f_f05b); // dmb ish
        assert_eq!(word(&v, KUSER_CMPXCHG), 0xe192_3f9f); // ldrex
        assert_eq!(word(&v, KUSER_GET_TLS), 0xee1d_0f70); // mrc TPIDRURO
        assert_eq!(word(&v, KUSER_GET_TLS + 4), 0xe12f_ff1e); // bx lr
        assert_eq!(KUSER_CMPXCHG64, VECTORS_BASE + (PAGE - KUSER_BYTES) as u64);
        // Each `beq 1b` goes back to its `ldrex`: pc + 8 + 4 * imm24.
        let target = |at: u64| {
            let imm = i64::from((word(&v, at) << 8) as i32 >> 8);
            (at as i64 + 8 + 4 * imm) as u64
        };
        assert_eq!(target(KUSER_CMPXCHG64 + 32), KUSER_CMPXCHG64 + 12);
        assert_eq!(target(KUSER_CMPXCHG + 16), KUSER_CMPXCHG);
    }

    #[test]
    fn sigpage_has_the_return_code_then_poison() {
        let s = sigpage();
        assert_eq!(s.len(), PAGE);
        let w = |o: usize| u32::from_le_bytes(s[o..o + 4].try_into().unwrap());
        let h = |o: usize| u16::from_le_bytes(s[o..o + 2].try_into().unwrap());
        assert_eq!(w(SIGRETURN_ARM as usize), 0xe3a0_7077); // mov r7, #119
        assert_eq!(w(SIGRETURN_ARM as usize + 4), 0xef00_0077); // svc #119
        assert_eq!(h(SIGRETURN_THUMB as usize), 0x2777); // movs r7, #119
        assert_eq!(h(SIGRETURN_THUMB as usize + 2), 0xdf77); // svc #119
        assert_eq!(w(RT_SIGRETURN_ARM as usize), 0xe3a0_70ad); // mov r7, #173
        assert_eq!(w(RT_SIGRETURN_ARM as usize + 4), 0xef00_00ad);
        assert_eq!(h(RT_SIGRETURN_THUMB as usize), 0x27ad);
        assert_eq!(h(RT_SIGRETURN_THUMB as usize + 2), 0xdfad);
        assert!((24..PAGE).step_by(4).all(|o| w(o) == SIGPAGE_POISON));
        assert_eq!(u64::from(NR_SIGRETURN), crate::abi::arch::arm::NR_SIGRETURN);
        assert_eq!(
            u64::from(NR_RT_SIGRETURN),
            crate::abi::arch::arm::NR_RT_SIGRETURN
        );
    }

    #[test]
    fn handlers_return_through_the_matching_trampoline() {
        let b = 0x7000_0000;
        assert_eq!(sigreturn_trampoline(b, false, false), b + SIGRETURN_ARM);
        assert_eq!(
            sigreturn_trampoline(b, true, false),
            b + SIGRETURN_THUMB + 1
        );
        assert_eq!(sigreturn_trampoline(b, false, true), b + RT_SIGRETURN_ARM);
        assert_eq!(
            sigreturn_trampoline(b, true, true),
            b + RT_SIGRETURN_THUMB + 1
        );
    }
}
