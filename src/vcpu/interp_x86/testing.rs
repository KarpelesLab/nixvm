//! Single-instruction access to the x86-64 interpreter for differential
//! testing (`tests/x86_diff.rs` runs the same instruction here and on real
//! x86-64 execution, then compares the full architectural state). Not a
//! stable API — `#[doc(hidden)]` and only meant for that harness.

use crate::abi::Arch;
use crate::vcpu::GuestMemory;
use crate::vcpu::{Exit, interpreter};

/// The architectural state a differential case loads and compares: the GPRs
/// (`RAX..R15` in encoding order), `RIP`, `RFLAGS`, and the x87/MMX/SSE state
/// as a 512-byte `FXSAVE64` image, plus the upper halves of the YMM registers.
#[derive(Clone, Debug)]
pub struct CpuState {
    pub gpr: [u64; 16],
    pub rip: u64,
    pub rflags: u64,
    pub fxsave: [u8; 512],
    pub ymm_hi: [u128; 16],
    pub fs_base: u64,
    pub gs_base: u64,
}

impl Default for CpuState {
    fn default() -> Self {
        Self {
            gpr: [0; 16],
            rip: 0,
            rflags: 0x202,
            fxsave: [0; 512],
            ymm_hi: [0; 16],
            fs_base: 0,
            gs_base: 0,
        }
    }
}

/// How one executed instruction ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Completed (fell through or branched); the state was written back.
    Done,
    /// `SYSCALL`.
    Syscall,
    /// `#UD` — the Linux `SIGILL`.
    Illegal,
    /// A page fault on `addr` — the Linux `SIGSEGV` (or `SIGBUS`).
    Fault { addr: u64, write: bool },
    /// A non-memory exception, as the Linux signal it is delivered as
    /// (`SIGFPE` = 8 for `#DE`/`#MF`/`#XM`, `SIGTRAP` = 5 for `INT3`,
    /// `SIGSEGV` = 11 for `#GP`/privileged instructions).
    Signal(i32),
}

/// Execute exactly one instruction at `st.rip` from state `st`, writing the
/// resulting state back into `st` (also on a fault, where it is the
/// unmodified pre-instruction state — x86 faults are precise).
pub fn step(mem: &mut GuestMemory, st: &mut CpuState) -> Outcome {
    let mut cpu = interpreter(Arch::X86_64)
        .unwrap()
        .new_vcpu(st.rip, st.gpr[4])
        .unwrap();
    for (i, r) in st.gpr.iter().enumerate() {
        cpu.set_reg(i, *r);
    }
    cpu.set_rflags(st.rflags);
    cpu.set_tls(st.fs_base);
    cpu.set_gs_base(st.gs_base);
    let mut area = cpu.simd_state();
    area[..512].copy_from_slice(&st.fxsave);
    for (dst, value) in area[576..]
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(st.ymm_hi)
    {
        dst.copy_from_slice(&value.to_le_bytes());
    }
    cpu.set_simd_state(&area);
    let out = match super::super::interp::step_once(&mut *cpu, mem) {
        Exit::DebugTrap { .. } => Outcome::Done,
        Exit::Syscall => Outcome::Syscall,
        Exit::IllegalInstruction { .. } => Outcome::Illegal,
        Exit::MemFault { addr, write } => Outcome::Fault { addr, write },
        Exit::ArithmeticFault { .. } => Outcome::Signal(8),
        Exit::Breakpoint { .. } => Outcome::Signal(5),
        Exit::ProtectionFault { .. } => Outcome::Signal(11),
        e => panic!("unexpected single-step exit {e:?}"),
    };
    for (i, r) in st.gpr.iter_mut().enumerate() {
        *r = cpu.reg(i);
    }
    st.rip = cpu.pc();
    st.rflags = cpu.rflags();
    let area = cpu.simd_state();
    st.fxsave.copy_from_slice(&area[..512]);
    for (dst, src) in st.ymm_hi.iter_mut().zip(area[576..].as_chunks::<16>().0) {
        *dst = u128::from_le_bytes(*src);
    }
    out
}
