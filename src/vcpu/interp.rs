//! Compatibility name for the software CPU and the ARM differential test hook.

pub use super::rsemu::RsemuBackend as InterpBackend;
use super::{Exit, GuestMemory, Vcpu, interpreter};
use crate::abi::Arch;

/// Execute through the same MMU and trap path as a real guest. A resolved
/// page fault leaves single stepping armed on both cores.
pub(super) fn step_once(cpu: &mut dyn Vcpu, mem: &mut GuestMemory) -> Exit {
    cpu.set_single_step(true);
    loop {
        match cpu.run(mem).unwrap() {
            Exit::MemFault { addr, write }
                if mem.demand_fault(addr) || mem.cow_fault(addr, write) =>
            {
                cpu.flush_tlb();
            }
            Exit::Interrupted => {}
            exit => return exit,
        }
    }
}

/// Architectural state of an aarch64 vcpu, for the differential test harness
/// (`tests/aarch64_diff.rs`) — not part of the embedding API.
#[doc(hidden)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct A64State {
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    /// `NZCV` in bits 31:28.
    pub nzcv: u64,
    pub fpcr: u64,
    pub fpsr: u64,
    pub tpidr: u64,
    pub v: [u128; 32],
}

/// How [`a64_step`] ended.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A64Step {
    Next,
    Branched,
    Syscall,
    Illegal,
    Fault { addr: u64, write: bool },
}

/// Execute one instruction word on `state` (test harness hook): `pc` advances
/// by 4 unless the instruction branched.
#[doc(hidden)]
pub fn a64_step(state: &mut A64State, instr: u32, mem: &mut GuestMemory) -> A64Step {
    mem.write_init(state.pc, &instr.to_le_bytes()).unwrap();
    let mut cpu = interpreter(Arch::Aarch64)
        .unwrap()
        .new_vcpu(state.pc, state.sp)
        .unwrap();
    for (i, r) in state.x.iter().enumerate() {
        cpu.set_reg(i, *r);
    }
    cpu.set_rflags(state.nzcv);
    cpu.set_tpidr(state.tpidr);
    let mut simd = cpu.simd_state();
    simd[..4].copy_from_slice(&(state.fpsr as u32).to_le_bytes());
    simd[4..8].copy_from_slice(&(state.fpcr as u32).to_le_bytes());
    for (dst, value) in simd[8..].as_chunks_mut::<16>().0.iter_mut().zip(state.v) {
        dst.copy_from_slice(&value.to_le_bytes());
    }
    cpu.set_simd_state(&simd);
    let out = match step_once(&mut *cpu, mem) {
        Exit::DebugTrap { pc, .. } if pc == state.pc.wrapping_add(4) => A64Step::Next,
        Exit::DebugTrap { .. } => A64Step::Branched,
        Exit::Syscall => A64Step::Syscall,
        Exit::MemFault { addr, write } | Exit::Misaligned { addr, write } => {
            A64Step::Fault { addr, write }
        }
        _ => A64Step::Illegal,
    };
    for (i, r) in state.x.iter_mut().enumerate() {
        *r = cpu.reg(i);
    }
    state.sp = cpu.sp();
    state.pc = cpu.pc();
    state.nzcv = cpu.rflags();
    state.tpidr = cpu.tpidr().unwrap();
    let simd = cpu.simd_state();
    state.fpsr = u64::from(u32::from_le_bytes(simd[..4].try_into().unwrap()));
    state.fpcr = u64::from(u32::from_le_bytes(simd[4..8].try_into().unwrap()));
    for (dst, src) in state.v.iter_mut().zip(simd[8..].as_chunks::<16>().0) {
        *dst = u128::from_le_bytes(*src);
    }
    out
}
