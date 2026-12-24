//! A thread's registers as Mach tells them: `thread_get_state` and
//! `thread_set_state`'s flavours, and the state an exception message
//! carries.
//!
//! On arm64 (`mach/arm/thread_status.h`): `ARM_THREAD_STATE64` (`x0`–`x28`,
//! `fp`, `lr`, `sp`, `pc`, `cpsr`, `flags`: 68 words), the same behind a
//! header as `ARM_THREAD_STATE` (the unified state), `ARM_EXCEPTION_STATE64`
//! (`far`, `esr`, `exception`), `ARM_NEON_STATE64` (`v0`–`v31`, `fpsr`,
//! `fpcr`) and `ARM_DEBUG_STATE64` (no breakpoint or watchpoint register is
//! ever set here: read as zeros, and one may only be set to that). On
//! x86-64 (`mach/i386/thread_status.h`): `x86_THREAD_STATE64` (the general
//! registers in XNU's order, `rip`, `rflags`, `cs`, `fs`, `gs`), the same
//! behind a header as `x86_THREAD_STATE`, `x86_FLOAT_STATE64` (the `FXSAVE`
//! image between two reserved fields) and `x86_EXCEPTION_STATE64` (`trapno`,
//! `cpu`, `err`, `faultvaddr`).
//!
//! **Signed state.** The arm64 state of a thread that authenticates every
//! pointer (an arm64e task's) is told with `pc` and `lr` signed with its A
//! instruction key and `sp` and `fp` with its A data key, each against
//! the name's discriminator (`ptrauth_string_discriminator("pc")` and so
//! on), as XNU's `machine_thread_state_convert_to_user` signs them: the
//! form libSystem's accessors (`arm_thread_state64_get_pc`,
//! `…_set_pc_fptr`) authenticate and sign. The flags say the kernel signed
//! `pc` and `lr`, carry a diversifier where there is one (an exception
//! message's), and say when `lr` was left alone because it already holds
//! a return address signed with the thread's own B key. A state set on
//! such a thread is authenticated the same way
//! (`machine_thread_state_convert_from_user`): a pointer that fails is
//! poisoned as the CPU's `AUT*` would poison it, so the thread faults
//! when it uses it; `NO_PTRAUTH` is not believed. The codes are the CPU's
//! own, computed by [`crate::vcpu::pac_sign`].
//!
//! A thread that doesn't (an arm64 task's, signing return addresses or
//! nothing), or one asked about by such a caller, has its state told
//! unsigned, its flags `__DARWIN_ARM_THREAD_STATE64_FLAGS_NO_PTRAUTH`, as
//! a signal frame's is ([`super::signal`]): what libSystem's accessors
//! read as plain values. Set with that flag it is taken as it is; without,
//! the authentication codes of `fp`, `sp` and `pc` are taken off (and
//! `lr`'s, unless it says the return address is signed with the thread's
//! own B key, which then stays).
//!
//! Everything here goes through the [`Vcpu`] trait: no instruction is
//! looked at.

use crate::abi::Arch;
use crate::vcpu::{PacCpu, PacKey, PauthKeys, Vcpu};

/// `KERN_INVALID_ARGUMENT`, `KERN_FAILURE`, `KERN_NOT_SUPPORTED`.
const INVALID_ARGUMENT: i32 = 4;
const FAILURE: i32 = 5;
const NOT_SUPPORTED: i32 = 46;

/// arm64 flavours, and how many words each is.
pub(super) const ARM_THREAD_STATE: u32 = 1;
pub(super) const ARM_THREAD_STATE64: u32 = 6;
pub(super) const ARM_EXCEPTION_STATE64: u32 = 7;
const ARM_DEBUG_STATE64: u32 = 15;
const ARM_NEON_STATE64: u32 = 17;
pub(super) const ARM_THREAD_STATE64_COUNT: usize = 68;
const ARM_DEBUG_STATE64_COUNT: usize = 130;
const ARM_NEON_STATE64_COUNT: usize = 132;
/// x86-64 flavours.
pub(super) const X86_THREAD_STATE64: u32 = 4;
const X86_FLOAT_STATE64: u32 = 5;
pub(super) const X86_EXCEPTION_STATE64: u32 = 6;
const X86_THREAD_STATE: u32 = 7;
pub(super) const X86_THREAD_STATE64_COUNT: usize = 42;
const X86_FLOAT_STATE64_COUNT: usize = 131;
/// `THREAD_STATE_MAX`: the most words a state has (arm64's 1296, which is
/// more than x86-64's 614).
pub(super) const STATE_MAX: usize = 1296;

/// `__DARWIN_ARM_THREAD_STATE64_FLAGS_NO_PTRAUTH`, `…_IB_SIGNED_LR`,
/// `…_KERNEL_SIGNED_PC`, `…_KERNEL_SIGNED_LR`, and
/// `__DARWIN_ARM_THREAD_STATE64_USER_DIVERSIFIER_MASK`.
const TS_NO_PTRAUTH: u32 = 0x1;
const TS_IB_SIGNED_LR: u32 = 0x2;
const TS_KERNEL_SIGNED_PC: u32 = 0x4;
const TS_KERNEL_SIGNED_LR: u32 = 0x8;
pub(super) const TS_DIVERSIFIER: u32 = 0xff00_0000;
/// `ptrauth_string_discriminator` of `"pc"`, `"lr"`, `"sp"` and `"fp"`
/// (what the compiler makes of the strings).
const DISC_PC: u64 = 0x7481;
const DISC_LR: u64 = 0x77d3;
const DISC_SP: u64 = 0xcbed;
const DISC_FP: u64 = 0x4517;

/// The keys of a thread that authenticates every pointer (an arm64e
/// task's: XNU's "user JOP"), and the CPU whose algorithm computes their
/// codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Pac {
    cpu: PacCpu,
    keys: PauthKeys,
}

impl Pac {
    /// A thread's, if it has them: one that signs return addresses alone,
    /// or nothing, has none.
    pub(super) fn of(vcpu: &dyn Vcpu) -> Option<Self> {
        let keys = vcpu.pauth_keys().filter(|k| !k.rop_only)?;
        let cpu = vcpu.pac_cpu()?;
        Some(Self { cpu, keys })
    }

    /// `(pointer, discriminator)` pairs signed with `key`.
    fn sign(self, key: PacKey, pairs: &[(u64, u64)]) -> Result<Vec<u64>, i32> {
        crate::vcpu::pac_sign(self.cpu, self.keys, key, pairs)
            .ok()
            .filter(|s| s.len() == pairs.len())
            .ok_or(FAILURE)
    }

    /// `(pointer, discriminator)` pairs authenticated with `key`: each
    /// pointer without its code, or poisoned if the code isn't the one the
    /// key gives (what `AUT*` leaves, as XNU's `ml_poison_ptr` has it: an
    /// A key's error code in the two bits under the top byte of a data
    /// pointer, which is a tag, and under bit 63 of a code pointer). A
    /// null pointer is one unsigned.
    fn authenticate(self, key: PacKey, pairs: &[(u64, u64)]) -> Result<Vec<u64>, i32> {
        let plain: Vec<(u64, u64)> = pairs
            .iter()
            .map(|&(p, d)| (super::thread::strip(p), d))
            .collect();
        let shift = if key == PacKey::Da { 53 } else { 61 };
        Ok(self
            .sign(key, &plain)?
            .into_iter()
            .zip(pairs.iter().zip(&plain))
            .map(|(signed, (&(given, _), &(p, _)))| match given {
                0 => 0,
                _ if signed == given => p,
                _ => (p & !(3 << shift)) | 1 << shift,
            })
            .collect())
    }
}

/// How the pointers of a thread's state are signed for who reads it, and
/// authenticated from who sets it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Signing {
    pub(super) pac: Pac,
    /// The user diversifier: told in the flags of a state read; and what
    /// a `pc` or `lr` set that the kernel didn't sign is signed against,
    /// blended with its name's discriminator. None (0) through
    /// `thread_get_state` and `thread_set_state`.
    pub(super) diversifier: u32,
    /// Of a state set, a `pc` or `lr` still marked as the kernel's is not
    /// taken: the thread's own stays (an exception handler's answer:
    /// XNU's `TSSF_ALLOW_ONLY_USER_PTRS`).
    pub(super) user_only: bool,
}

impl Signing {
    /// Through `thread_get_state` and `thread_set_state`.
    pub(super) const fn plain(pac: Pac) -> Self {
        Self {
            pac,
            diversifier: 0,
            user_only: false,
        }
    }

    /// What a `pc` (`name` its discriminator) or `lr` set is signed
    /// against: the name alone if the kernel signed it or there is no
    /// diversifier, else the two blended (`ptrauth_blend_discriminator`).
    fn against(self, flags: u32, kernel_signed: u32, name: u64) -> u64 {
        let d = u64::from(self.diversifier & TS_DIVERSIFIER);
        if flags & kernel_signed == 0 && d != 0 {
            d | name << 48
        } else {
            name
        }
    }
}

/// A user diversifier that is one: a random top byte, not zero.
pub(super) fn diversifier() -> u32 {
    ((crate::entropy::u64() % 255) as u32 + 1) << 24
}
/// The condition flags (`NZCV`) of a `cpsr`; the flags of `rflags` a
/// program may set (the arithmetic ones, trap and direction).
const NZCV: u64 = 0xF000_0000;
const X86_USER_FLAGS: u64 = 0x0dd5;
/// The 64-bit user code segment (what XNU shows in `cs`).
const USER64_CS: u64 = 0x2b;

/// The fault a thread last took, for its exception state: the address, the
/// syndrome (arm64's `esr`; on x86-64 the trap number above the error
/// code's 32 bits), and the Mach exception.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(in crate::kernel) struct Fault {
    pub(in crate::kernel) addr: u64,
    pub(in crate::kernel) syndrome: u64,
    pub(in crate::kernel) exception: u32,
}

/// Where the thread is, for what its state says of `pc` and the flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Where {
    /// In user code, or at a call it will make again.
    User,
    /// In the call it is making now (the caller's own state).
    InCall,
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn push64(out: &mut Vec<u32>, v: u64) {
    out.push(v as u32);
    out.push((v >> 32) as u32);
}

fn u64_at(w: &[u32], i: usize) -> u64 {
    u64::from(w[2 * i]) | u64::from(w[2 * i + 1]) << 32
}

/// `thread_get_state(flavor)`: the state's words, its pointers signed as
/// `signing` says (`None`: unsigned).
pub(super) fn get(
    arch: Arch,
    vcpu: &dyn Vcpu,
    flavor: u32,
    at: Where,
    fault: Fault,
    signing: Option<Signing>,
) -> Result<Vec<u32>, i32> {
    match arch {
        Arch::Aarch64 => get_arm(vcpu, flavor, at, fault, signing),
        Arch::X86_64 => get_x86(vcpu, flavor, at, fault),
    }
}

fn get_arm(
    vcpu: &dyn Vcpu,
    flavor: u32,
    at: Where,
    fault: Fault,
    signing: Option<Signing>,
) -> Result<Vec<u32>, i32> {
    let mut out = Vec::new();
    match flavor {
        ARM_THREAD_STATE64 => {
            for i in 0..29 {
                push64(&mut out, vcpu.reg(i));
            }
            let (mut fp, mut lr, mut sp) = (vcpu.reg(29), vcpu.reg(30), vcpu.sp());
            // A thread in a call is still on its `svc`: it goes on after it.
            let mut pc = vcpu.pc() + if at == Where::InCall { 4 } else { 0 };
            let mut flags = TS_NO_PTRAUTH;
            if let Some(s) = signing {
                flags =
                    TS_KERNEL_SIGNED_PC | TS_KERNEL_SIGNED_LR | (s.diversifier & TS_DIVERSIFIER);
                // A return address the thread signed with its own B key
                // goes as it is.
                let own = lr != super::thread::strip(lr);
                if own {
                    flags |= TS_IB_SIGNED_LR;
                }
                let code = s.pac.sign(PacKey::Ia, &[(pc, DISC_PC), (lr, DISC_LR)])?;
                let data = s.pac.sign(PacKey::Da, &[(sp, DISC_SP), (fp, DISC_FP)])?;
                // (Null is null, signed or not.)
                let signed = |plain: u64, signed: u64| if plain == 0 { 0 } else { signed };
                pc = signed(pc, code[0]);
                if !own {
                    lr = signed(lr, code[1]);
                }
                sp = signed(sp, data[0]);
                fp = signed(fp, data[1]);
            }
            push64(&mut out, fp);
            push64(&mut out, lr);
            push64(&mut out, sp);
            push64(&mut out, pc);
            out.push(vcpu.rflags() as u32);
            out.push(flags);
        }
        ARM_THREAD_STATE => {
            out.push(ARM_THREAD_STATE64);
            out.push(ARM_THREAD_STATE64_COUNT as u32);
            out.extend(get_arm(vcpu, ARM_THREAD_STATE64, at, fault, signing)?);
        }
        ARM_EXCEPTION_STATE64 => {
            push64(&mut out, fault.addr);
            out.push(fault.syndrome as u32);
            out.push(fault.exception);
        }
        ARM_NEON_STATE64 => {
            // The vcpu's: `fpsr`, `fpcr`, then `v0`–`v31`.
            let simd = vcpu.fp_state();
            if simd.len() < 520 {
                return Err(NOT_SUPPORTED);
            }
            out.extend(words(&simd[8..520]));
            out.extend(words(&simd[..8]));
            // (The structure is aligned as its vectors are.)
            out.resize(ARM_NEON_STATE64_COUNT, 0);
        }
        ARM_DEBUG_STATE64 => out.resize(ARM_DEBUG_STATE64_COUNT, 0),
        _ => return Err(INVALID_ARGUMENT),
    }
    Ok(out)
}

fn get_x86(vcpu: &dyn Vcpu, flavor: u32, at: Where, fault: Fault) -> Result<Vec<u32>, i32> {
    let mut out = Vec::new();
    match flavor {
        X86_THREAD_STATE64 => {
            for r in super::x86::THREAD_STATE {
                push64(&mut out, vcpu.reg(r));
            }
            // In a call the user `rip` and flags are where `syscall` put
            // them: `rcx` and `r11`.
            let (rip, flags) = match at {
                Where::User => (vcpu.pc(), vcpu.rflags()),
                Where::InCall => (vcpu.reg(1), vcpu.reg(11)),
            };
            push64(&mut out, rip);
            push64(&mut out, flags);
            push64(&mut out, USER64_CS);
            push64(&mut out, 0);
            push64(&mut out, 0);
        }
        X86_THREAD_STATE => {
            out.push(X86_THREAD_STATE64);
            out.push(X86_THREAD_STATE64_COUNT as u32);
            out.extend(get_x86(vcpu, X86_THREAD_STATE64, at, fault)?);
        }
        X86_FLOAT_STATE64 => {
            let simd = vcpu.fp_state();
            if simd.len() < 512 {
                return Err(NOT_SUPPORTED);
            }
            out.extend([0, 0]);
            out.extend(words(&simd[..512]));
            out.push(0);
        }
        X86_EXCEPTION_STATE64 => {
            // `trapno` (16 bits), `cpu` (16 bits), `err`, `faultvaddr`.
            out.push((fault.syndrome >> 32) as u32 & 0xffff);
            out.push(fault.syndrome as u32);
            push64(&mut out, fault.addr);
        }
        _ => return Err(INVALID_ARGUMENT),
    }
    Ok(out)
}

/// `thread_set_state(flavor, state)`, the state's pointers authenticated
/// as `signing` says (`None`: the thread has no keys to authenticate
/// them with).
pub(super) fn set(
    arch: Arch,
    vcpu: &mut dyn Vcpu,
    flavor: u32,
    w: &[u32],
    signing: Option<Signing>,
) -> Result<(), i32> {
    match arch {
        Arch::Aarch64 => set_arm(vcpu, flavor, w, signing),
        Arch::X86_64 => set_x86(vcpu, flavor, w),
    }
}

/// The `pc` and `lr` a signed state sets (`None`: the thread's own stays),
/// and its `sp` and `fp`.
struct Pointers {
    pc: Option<u64>,
    lr: Option<u64>,
    sp: u64,
    fp: u64,
}

/// The pointers of the signed arm64 state `w`, authenticated.
fn authenticated(s: Signing, w: &[u32]) -> Result<Pointers, i32> {
    let flags = w[67];
    let (fp, lr, sp, pc) = (u64_at(w, 29), u64_at(w, 30), u64_at(w, 31), u64_at(w, 32));
    let code = s.pac.authenticate(
        PacKey::Ia,
        &[
            (pc, s.against(flags, TS_KERNEL_SIGNED_PC, DISC_PC)),
            (lr, s.against(flags, TS_KERNEL_SIGNED_LR, DISC_LR)),
        ],
    )?;
    let data = s
        .pac
        .authenticate(PacKey::Da, &[(sp, DISC_SP), (fp, DISC_FP)])?;
    // A return address signed with the thread's own B key stays as it is
    // (one that has no code isn't that: it is authenticated like any).
    let own = flags & TS_IB_SIGNED_LR != 0 && lr != super::thread::strip(lr);
    let kept = |kernel_signed: u32| s.user_only && flags & kernel_signed != 0;
    Ok(Pointers {
        pc: (!kept(TS_KERNEL_SIGNED_PC)).then_some(code[0]),
        lr: if own {
            Some(lr)
        } else {
            (!kept(TS_KERNEL_SIGNED_LR)).then_some(code[1])
        },
        sp: data[0],
        fp: data[1],
    })
}

fn set_arm(
    vcpu: &mut dyn Vcpu,
    flavor: u32,
    w: &[u32],
    signing: Option<Signing>,
) -> Result<(), i32> {
    match (flavor, signing) {
        (ARM_THREAD_STATE64, Some(s)) if w.len() >= ARM_THREAD_STATE64_COUNT => {
            let p = authenticated(s, w)?;
            for i in 0..29 {
                vcpu.set_reg(i, u64_at(w, i));
            }
            vcpu.set_reg(29, p.fp);
            if let Some(lr) = p.lr {
                vcpu.set_reg(30, lr);
            }
            vcpu.set_sp(p.sp);
            let cpsr = u64::from(w[66]);
            vcpu.set_rflags((vcpu.rflags() & !NZCV) | (cpsr & NZCV));
            if let Some(pc) = p.pc {
                vcpu.set_pc(pc);
            }
            Ok(())
        }
        (ARM_THREAD_STATE64, None) if w.len() >= ARM_THREAD_STATE64_COUNT => {
            let flags = w[67];
            let plain = |v: u64| {
                if flags & TS_NO_PTRAUTH == 0 {
                    super::thread::strip(v)
                } else {
                    v
                }
            };
            for i in 0..29 {
                vcpu.set_reg(i, u64_at(w, i));
            }
            vcpu.set_reg(29, plain(u64_at(w, 29)));
            let lr = u64_at(w, 30);
            vcpu.set_reg(
                30,
                if flags & TS_IB_SIGNED_LR != 0 {
                    lr
                } else {
                    plain(lr)
                },
            );
            vcpu.set_sp(plain(u64_at(w, 31)));
            // The mode and interrupt bits stay the thread's own.
            let cpsr = u64::from(w[66]);
            vcpu.set_rflags((vcpu.rflags() & !NZCV) | (cpsr & NZCV));
            vcpu.set_pc(plain(u64_at(w, 32)));
            Ok(())
        }
        (ARM_THREAD_STATE, _)
            if w.len() >= 2 + ARM_THREAD_STATE64_COUNT
                && w[0] == ARM_THREAD_STATE64
                && w[1] as usize == ARM_THREAD_STATE64_COUNT =>
        {
            set_arm(vcpu, ARM_THREAD_STATE64, &w[2..], signing)
        }
        (ARM_NEON_STATE64, _) if w.len() >= ARM_NEON_STATE64_COUNT => {
            let b = bytes(&w[..ARM_NEON_STATE64_COUNT]);
            let mut simd = Vec::with_capacity(520);
            simd.extend_from_slice(&b[512..520]);
            simd.extend_from_slice(&b[..512]);
            vcpu.set_fp_state(&simd);
            Ok(())
        }
        // No breakpoint or watchpoint register to load: only "none" is
        // a state this CPU can be given.
        (ARM_DEBUG_STATE64, _) if w.len() >= ARM_DEBUG_STATE64_COUNT => {
            if w[..ARM_DEBUG_STATE64_COUNT].iter().all(|&v| v == 0) {
                Ok(())
            } else {
                Err(NOT_SUPPORTED)
            }
        }
        // The exception state is the kernel's to write.
        _ => Err(INVALID_ARGUMENT),
    }
}

/// `THREAD_STATE_NONE`: the flavour of no state.
pub(super) const fn none(arch: Arch) -> u32 {
    match arch {
        Arch::Aarch64 => 5,
        Arch::X86_64 => 13,
    }
}

/// Of a state of the general-purpose flavour (or the unified one that
/// holds it), set where the thread goes on and nothing else: what a
/// hardened exception handler's answer may change. A thread with keys has
/// it authenticated as `signing` says; another's is taken signed or not,
/// whatever the state's flags say.
pub(super) fn set_pc(
    arch: Arch,
    vcpu: &mut dyn Vcpu,
    flavor: u32,
    w: &[u32],
    signing: Option<Signing>,
) -> Result<(), i32> {
    let (general, unified, count, at) = match arch {
        Arch::Aarch64 => (
            ARM_THREAD_STATE64,
            ARM_THREAD_STATE,
            ARM_THREAD_STATE64_COUNT,
            32,
        ),
        Arch::X86_64 => (
            X86_THREAD_STATE64,
            X86_THREAD_STATE,
            X86_THREAD_STATE64_COUNT,
            16,
        ),
    };
    let w = match w {
        [f, n, rest @ ..] if flavor == unified && *f == general && *n as usize == count => rest,
        _ if flavor == general => w,
        _ => return Err(INVALID_ARGUMENT),
    };
    if w.len() < count {
        return Err(INVALID_ARGUMENT);
    }
    let pc = u64_at(w, at);
    match (arch, signing) {
        (Arch::Aarch64, Some(s)) => {
            if let Some(pc) = authenticated(s, w)?.pc {
                vcpu.set_pc(pc);
            }
        }
        (Arch::Aarch64, None) => vcpu.set_pc(super::thread::strip(pc)),
        (Arch::X86_64, _) => vcpu.set_pc(pc),
    }
    Ok(())
}

fn set_x86(vcpu: &mut dyn Vcpu, flavor: u32, w: &[u32]) -> Result<(), i32> {
    match flavor {
        X86_THREAD_STATE64 if w.len() >= X86_THREAD_STATE64_COUNT => {
            // Out of a call first (the state is the user's from here on).
            vcpu.settle_syscall_return();
            for (i, r) in super::x86::THREAD_STATE.into_iter().enumerate() {
                vcpu.set_reg(r, u64_at(w, i));
            }
            let flags = u64_at(w, 17);
            vcpu.set_rflags((vcpu.rflags() & !X86_USER_FLAGS) | (flags & X86_USER_FLAGS));
            vcpu.set_pc(u64_at(w, 16));
            Ok(())
        }
        X86_THREAD_STATE
            if w.len() >= 2 + X86_THREAD_STATE64_COUNT
                && w[0] == X86_THREAD_STATE64
                && w[1] as usize == X86_THREAD_STATE64_COUNT =>
        {
            set_x86(vcpu, X86_THREAD_STATE64, &w[2..])
        }
        X86_FLOAT_STATE64 if w.len() >= X86_FLOAT_STATE64_COUNT => {
            let b = bytes(&w[2..130]);
            let mut simd = vcpu.fp_state();
            if simd.len() < 512 {
                return Err(NOT_SUPPORTED);
            }
            simd[..512].copy_from_slice(&b);
            vcpu.set_fp_state(&simd);
            Ok(())
        }
        _ => Err(INVALID_ARGUMENT),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::vcpu::{Exit, GuestMemory, VcpuError};

    /// A CPU that is only its registers.
    #[derive(Clone, Default)]
    pub(in crate::kernel::darwin) struct Regs {
        pub x: [u64; 32],
        pub pc: u64,
        pub sp: u64,
        pub flags: u64,
        pub simd: Vec<u8>,
        /// The keys it authenticates pointers with, rsemu's way.
        pub keys: Option<PauthKeys>,
    }

    impl Vcpu for Regs {
        fn run(&mut self, _mem: &mut GuestMemory) -> Result<Exit, VcpuError> {
            unreachable!()
        }
        fn syscall_nr(&self) -> u64 {
            0
        }
        fn syscall_args(&self) -> [u64; 6] {
            [0; 6]
        }
        fn set_syscall_ret(&mut self, value: u64) {
            self.x[0] = value;
        }
        fn reg(&self, idx: usize) -> u64 {
            self.x[idx]
        }
        fn set_reg(&mut self, idx: usize, value: u64) {
            self.x[idx] = value;
        }
        fn pc(&self) -> u64 {
            self.pc
        }
        fn set_pc(&mut self, pc: u64) {
            self.pc = pc;
        }
        fn sp(&self) -> u64 {
            self.sp
        }
        fn set_sp(&mut self, sp: u64) {
            self.sp = sp;
        }
        fn rflags(&self) -> u64 {
            self.flags
        }
        fn set_rflags(&mut self, value: u64) {
            self.flags = value;
        }
        fn simd_state(&self) -> Vec<u8> {
            self.simd.clone()
        }
        fn set_simd_state(&mut self, bytes: &[u8]) {
            self.simd = bytes.to_vec();
        }
        fn set_tls(&mut self, _value: u64) {}
        fn pauth_keys(&self) -> Option<PauthKeys> {
            self.keys
        }
        fn pac_cpu(&self) -> Option<PacCpu> {
            self.keys.map(|_| PacCpu::Rsemu)
        }
        fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
            Ok(Box::new(self.clone()))
        }
        fn reset(&mut self, entry: u64, sp: u64) {
            self.pc = entry;
            self.sp = sp;
        }
    }

    fn arm() -> Regs {
        let mut r = Regs {
            pc: 0x1_0000_4000,
            sp: 0x7_ffff_0000,
            flags: 0x6000_0000,
            simd: (0..520u32).map(|i| i as u8).collect(),
            ..Regs::default()
        };
        for (i, x) in r.x.iter_mut().enumerate().take(31) {
            *x = 0x100 + i as u64;
        }
        r
    }

    /// A thread with every key, and what signs as it does.
    fn signer() -> (Regs, Pac) {
        let keys = PauthKeys {
            ia: 0x1111_2222_3333_4444_5555_6666_7777_8888,
            ib: 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000,
            da: 0x0123_4567_89ab_cdef_0fed_cba9_8765_4321,
            db: 7,
            ga: 9,
            ..PauthKeys::default()
        };
        let v = Regs {
            keys: Some(keys),
            ..arm()
        };
        let pac = Pac::of(&v).expect("a thread with keys signs");
        (v, pac)
    }

    #[test]
    fn a_thread_with_keys_has_its_state_told_signed() {
        let (mut v, pac) = signer();
        let none = Fault::default();
        // A thread that signs return addresses alone has no state to sign.
        let rop = Regs {
            keys: v.keys.map(|k| PauthKeys {
                rop_only: true,
                ..k
            }),
            ..arm()
        };
        assert_eq!(Pac::of(&rop), None);
        assert_eq!(Pac::of(&arm()), None);

        let s = Signing::plain(pac);
        let w = get(
            Arch::Aarch64,
            &v,
            ARM_THREAD_STATE64,
            Where::User,
            none,
            Some(s),
        )
        .unwrap();
        // The kernel signed pc and lr; there is no diversifier.
        assert_eq!(w[67], TS_KERNEL_SIGNED_PC | TS_KERNEL_SIGNED_LR);
        let ia = |p: u64, d: u64| pac.sign(PacKey::Ia, &[(p, d)]).unwrap()[0];
        let da = |p: u64, d: u64| pac.sign(PacKey::Da, &[(p, d)]).unwrap()[0];
        assert_eq!(u64_at(&w, 32), ia(0x1_0000_4000, 0x7481), "pc");
        assert_eq!(u64_at(&w, 30), ia(0x100 + 30, 0x77d3), "lr");
        assert_eq!(u64_at(&w, 31), da(0x7_ffff_0000, 0xcbed), "sp");
        assert_eq!(u64_at(&w, 29), da(0x100 + 29, 0x4517), "fp");
        assert_ne!(u64_at(&w, 32), 0x1_0000_4000, "a code is in it");
        assert_eq!(u64_at(&w, 0), 0x100, "x0 is plain");
        // It comes back as it went.
        let before = (v.pc, v.sp, v.x[29], v.x[30]);
        v.pc = 0;
        v.sp = 0;
        set(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &w, Some(s)).unwrap();
        assert_eq!((v.pc, v.sp, v.x[29], v.x[30]), before);
        // A pointer whose code isn't the key's is poisoned, whatever the
        // flags say of it: an address nothing maps.
        let mut bad = w.clone();
        bad[64] = 0x5000; // pc, unsigned
        bad[65] = 1;
        bad[62] = 0x8000; // sp, unsigned
        bad[63] = 7;
        bad[67] = TS_NO_PTRAUTH;
        set(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &bad, Some(s)).unwrap();
        assert_eq!(v.pc, 0x2000_0001_0000_5000);
        assert_eq!(v.sp, 0x0020_0007_0000_8000);
        // Null is null.
        let mut null = w.clone();
        null[64..66].fill(0);
        set(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &null, Some(s)).unwrap();
        assert_eq!(v.pc, 0);
        v.pc = 0;
        v.x[30] = 0;
        let z = get(
            Arch::Aarch64,
            &v,
            ARM_THREAD_STATE64,
            Where::User,
            none,
            Some(s),
        )
        .unwrap();
        assert_eq!((u64_at(&z, 32), u64_at(&z, 30)), (0, 0));

        // A return address the thread signed with its own B key goes as
        // it is, and comes back so.
        let own = 0x00b6_0001_0000_7000;
        v.x[30] = own;
        v.pc = 0x1_0000_4000;
        let w = get(
            Arch::Aarch64,
            &v,
            ARM_THREAD_STATE64,
            Where::User,
            none,
            Some(s),
        )
        .unwrap();
        assert_eq!(
            w[67],
            TS_KERNEL_SIGNED_PC | TS_KERNEL_SIGNED_LR | TS_IB_SIGNED_LR
        );
        assert_eq!(u64_at(&w, 30), own);
        v.x[30] = 0;
        set(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &w, Some(s)).unwrap();
        assert_eq!(v.x[30], own);
    }

    #[test]
    fn an_exception_handlers_answer_moves_the_thread_only_signed_for_it() {
        let (mut v, pac) = signer();
        let none = Fault::default();
        let s = Signing {
            pac,
            diversifier: 0x5a00_0000,
            user_only: true,
        };
        let w = get(
            Arch::Aarch64,
            &v,
            ARM_THREAD_STATE64,
            Where::User,
            none,
            Some(s),
        )
        .unwrap();
        assert_eq!(
            w[67],
            0x5a00_0000 | TS_KERNEL_SIGNED_PC | TS_KERNEL_SIGNED_LR
        );
        // (The kernel's own are signed against the names alone.)
        let ia = |p: u64, d: u64| pac.sign(PacKey::Ia, &[(p, d)]).unwrap()[0];
        assert_eq!(u64_at(&w, 32), ia(0x1_0000_4000, 0x7481));
        // Another pc, still marked as the kernel's: the thread's stays,
        // the other registers are taken.
        let to = 0x1_0000_9000u64;
        let mut e = w.clone();
        e[0] = 57;
        push_at(&mut e, 32, ia(to, 0x7481));
        set(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &e, Some(s)).unwrap();
        assert_eq!((v.pc, v.x[0]), (0x1_0000_4000, 57));
        // Signed by the handler against the diversifier and the name, and
        // marked so: taken.
        let blended = 0x5a00_0000 | 0x7481 << 48;
        push_at(&mut e, 32, ia(to, blended));
        e[67] &= !TS_KERNEL_SIGNED_PC;
        set(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &e, Some(s)).unwrap();
        assert_eq!(v.pc, to);
        // Against the name alone, or another diversifier: poisoned.
        push_at(&mut e, 32, ia(to, 0x7481));
        set(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &e, Some(s)).unwrap();
        assert_eq!(v.pc, to | 1 << 61);
        // A hardened handler's answer: its pc and nothing else.
        v.pc = 0x1_0000_4000;
        push_at(&mut e, 32, ia(to, blended));
        e[0] = 99;
        set_pc(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &e, Some(s)).unwrap();
        assert_eq!((v.pc, v.x[0]), (to, 57));
        v.pc = 0x1_0000_4000;
        e[67] |= TS_KERNEL_SIGNED_PC;
        set_pc(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &e, Some(s)).unwrap();
        assert_eq!(v.pc, 0x1_0000_4000, "one not the handler's own isn't taken");
    }

    /// Register `i` of a state, set.
    fn push_at(w: &mut [u32], i: usize, v: u64) {
        w[2 * i] = v as u32;
        w[2 * i + 1] = (v >> 32) as u32;
    }

    #[test]
    fn the_arm_thread_state_is_xnus_and_comes_back_as_it_went() {
        let mut v = arm();
        let none = Fault::default();
        let w = get(
            Arch::Aarch64,
            &v,
            ARM_THREAD_STATE64,
            Where::User,
            none,
            None,
        )
        .unwrap();
        assert_eq!(w.len(), ARM_THREAD_STATE64_COUNT);
        assert_eq!(u64_at(&w, 0), 0x100);
        assert_eq!(u64_at(&w, 29), 0x100 + 29, "fp");
        assert_eq!(u64_at(&w, 30), 0x100 + 30, "lr");
        assert_eq!(u64_at(&w, 31), 0x7_ffff_0000, "sp");
        assert_eq!(u64_at(&w, 32), 0x1_0000_4000, "pc");
        assert_eq!((w[66], w[67]), (0x6000_0000, TS_NO_PTRAUTH));
        // A thread in a call goes on after its `svc`.
        let c = get(
            Arch::Aarch64,
            &v,
            ARM_THREAD_STATE64,
            Where::InCall,
            none,
            None,
        )
        .unwrap();
        assert_eq!(u64_at(&c, 32), 0x1_0000_4004);
        // The unified flavour is the same behind its header.
        let u = get(Arch::Aarch64, &v, ARM_THREAD_STATE, Where::User, none, None).unwrap();
        assert_eq!((u[0], u[1], u.len()), (6, 68, 70));
        assert_eq!(&u[2..], &w[..]);

        // Edited and set: the registers change, the mode bits don't.
        let mut e = w.clone();
        e[0] = 7;
        e[64] = 0x5000; // pc
        e[66] = 0x9000_03c5; // N and V... and bits a program may not set
        set(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &e, None).unwrap();
        assert_eq!((v.x[0], v.pc, v.flags), (7, 0x1_0000_5000, 0x9000_0000));
        // A signed state (no NO_PTRAUTH flag) has its codes taken off,
        // but for a return address signed with the thread's own key.
        e[67] = TS_IB_SIGNED_LR;
        e[65] = 0x00a5_0001; // pc's high word: a code above bit 47
        e[61] = 0x00b6_0000; // lr's
        set(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &e, None).unwrap();
        assert_eq!(v.pc, 0x1_0000_5000);
        assert_eq!(v.x[30] >> 32, 0x00b6_0000);
        e[67] = 0;
        set(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &e, None).unwrap();
        assert_eq!(v.x[30] >> 48, 0);
        // Too short, or a flavour that isn't one.
        assert_eq!(
            set(Arch::Aarch64, &mut v, ARM_THREAD_STATE64, &e[..60], None),
            Err(INVALID_ARGUMENT)
        );
        assert_eq!(
            get(Arch::Aarch64, &v, 99, Where::User, none, None),
            Err(INVALID_ARGUMENT)
        );
    }

    #[test]
    fn the_other_arm_flavours_are_laid_out_as_the_headers_say() {
        let mut v = arm();
        let fault = Fault {
            addr: 0x10,
            syndrome: 0x9200_0046,
            exception: 1,
        };
        let e = get(
            Arch::Aarch64,
            &v,
            ARM_EXCEPTION_STATE64,
            Where::User,
            fault,
            None,
        )
        .unwrap();
        assert_eq!(e, [0x10, 0, 0x9200_0046, 1]);
        assert_eq!(
            set(Arch::Aarch64, &mut v, ARM_EXCEPTION_STATE64, &e, None),
            Err(INVALID_ARGUMENT)
        );
        // NEON: the registers, then `fpsr` and `fpcr`.
        let n = get(
            Arch::Aarch64,
            &v,
            ARM_NEON_STATE64,
            Where::User,
            fault,
            None,
        )
        .unwrap();
        assert_eq!(n.len(), ARM_NEON_STATE64_COUNT);
        assert_eq!(n[0].to_le_bytes(), [8, 9, 10, 11]);
        assert_eq!(n[128].to_le_bytes(), [0, 1, 2, 3]);
        let mut m = n.clone();
        m[0] = 0xdead_beef;
        set(Arch::Aarch64, &mut v, ARM_NEON_STATE64, &m, None).unwrap();
        assert_eq!(&v.simd[8..12], &0xdead_beef_u32.to_le_bytes());
        assert_eq!(&v.simd[..4], &[0, 1, 2, 3]);
        // Debug: nothing set, and nothing but that may be.
        let d = get(
            Arch::Aarch64,
            &v,
            ARM_DEBUG_STATE64,
            Where::User,
            fault,
            None,
        )
        .unwrap();
        assert_eq!(d, vec![0; ARM_DEBUG_STATE64_COUNT]);
        assert_eq!(
            set(Arch::Aarch64, &mut v, ARM_DEBUG_STATE64, &d, None),
            Ok(())
        );
        let mut b = d;
        b[32] = 1;
        assert_eq!(
            set(Arch::Aarch64, &mut v, ARM_DEBUG_STATE64, &b, None),
            Err(NOT_SUPPORTED)
        );
    }

    #[test]
    fn the_x86_thread_state_is_in_xnus_order() {
        let mut v = Regs {
            pc: 0x1000,
            sp: 0,
            flags: 0x246,
            simd: vec![7; 832],
            ..Regs::default()
        };
        for (i, x) in v.x.iter_mut().enumerate().take(16) {
            *x = 0x10 + i as u64;
        }
        let none = Fault::default();
        let w = get(
            Arch::X86_64,
            &v,
            X86_THREAD_STATE64,
            Where::User,
            none,
            None,
        )
        .unwrap();
        assert_eq!(w.len(), X86_THREAD_STATE64_COUNT);
        // rax, rbx, rcx, rdx: the CPU's registers 0, 3, 1, 2.
        let first: Vec<u64> = (0..4).map(|i| u64_at(&w, i)).collect();
        assert_eq!(first, [0x10, 0x13, 0x11, 0x12]);
        assert_eq!(u64_at(&w, 7), 0x14, "rsp");
        assert_eq!((u64_at(&w, 16), u64_at(&w, 17)), (0x1000, 0x246));
        assert_eq!(u64_at(&w, 18), USER64_CS);
        // In a call, `rip` and the flags are in `rcx` and `r11`.
        let c = get(
            Arch::X86_64,
            &v,
            X86_THREAD_STATE64,
            Where::InCall,
            none,
            None,
        )
        .unwrap();
        assert_eq!((u64_at(&c, 16), u64_at(&c, 17)), (0x11, 0x1b));
        let u = get(Arch::X86_64, &v, X86_THREAD_STATE, Where::User, none, None).unwrap();
        assert_eq!((u[0], u[1], u.len()), (4, 42, 44));

        let mut e = w;
        e[0] = 99; // rax
        e[32] = 0x2000; // rip
        e[34] = 0x0001 | 0x0200 | 0x3000; // carry, and IF and IOPL: not a program's
        set(Arch::X86_64, &mut v, X86_THREAD_STATE64, &e, None).unwrap();
        assert_eq!((v.x[0], v.pc), (99, 0x2000));
        assert_eq!(v.flags, 0x203, "the arithmetic flags are the state's");

        let f = get(Arch::X86_64, &v, X86_FLOAT_STATE64, Where::User, none, None).unwrap();
        assert_eq!(f.len(), X86_FLOAT_STATE64_COUNT);
        assert_eq!((f[0], f[2], f[130]), (0, 0x0707_0707, 0));
        let fault = Fault {
            addr: 0x10,
            syndrome: 14 << 32 | 6,
            exception: 1,
        };
        let x = get(
            Arch::X86_64,
            &v,
            X86_EXCEPTION_STATE64,
            Where::User,
            fault,
            None,
        )
        .unwrap();
        assert_eq!(x, [14, 6, 0x10, 0]);
    }
}
