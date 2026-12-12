//! An rsemu-backed vcpu: rsemu's CPU cores as nixvm execution backends.
//!
//! [rsemu](https://crates.io/crates/rsemu) is a pure-Rust emulator whose
//! "level 3" seam ([`ExitingCore`]) was designed for a consumer like this one:
//! a core that, with [`ExitMask::USER`] armed, leaves at a syscall instruction
//! or a fault instead of vectoring into a guest kernel. This backend drives
//! rsemu's AArch64 core through that seam and runs aarch64 guests on it; its
//! purpose is to prove the integration on an architecture nixvm can already
//! check against its own interpreter.
//!
//! It also runs 32-bit ARM programs: [`Vcpu::set_aarch32`] moves the thread
//! onto rsemu's A-profile core, a Cortex-A9 walking the same page tables
//! (`aarch32`), with a global exclusive monitor shared by the backend's
//! vcpus (`exclusive`). Without the feature, `set_aarch32(true)` is refused
//! as on every other backend.
//!
//! And it runs x86-64 guests, their i386 programs included, on rsemu's x86
//! core (`x86`): long mode at CPL 3 over the process's own x86-64 page
//! tables, through the same bridge.
//!
//! Selected with `NIXVM_INTERP=rsemu` (in a build with the `rsemu` feature);
//! never picked automatically for an x86-64 or aarch64 program.
//!
//! # Memory
//!
//! See `bridge`: the shared physical pool is mapped into an rsemu address
//! space, and the core's own MMU walks the process's arm64 page tables in it
//! (`TTBR0_EL1` = the root table), so translation, protection, copy-on-write
//! write protection and demand paging are all the page tables' — exactly the
//! model Hypervisor.framework runs under (`super::hvf`). A translation or
//! permission fault leaves the core as an rsemu [`ExitReason::FAULT`] with the
//! faulting address, which becomes [`Exit::MemFault`]; the kernel maps the
//! page, calls [`Vcpu::flush_tlb`], and the instruction re-executes.
//!
//! The core's software TLB is flushed before a run whenever the address space
//! the vcpu runs changed (`GuestMemory::space_id`, the root table) or its
//! [`GuestMemory::tlb_generation`] moved (a sibling or the kernel unmapped,
//! re-protected or replaced a page), and on [`Vcpu::flush_tlb`]. The
//! interpreter engine has no decoded-instruction cache, so code the host
//! writes needs nothing more.
//!
//! # Exceptions that do not exit
//!
//! rsemu's exit mask covers syscalls, breakpoints and aborts. Anything else a
//! guest can raise at EL0 — a trapped `WFI`, a trapped system-register access,
//! an SP alignment fault (`SCTLR_EL1.SA0` is set, though rsemu 0.0.32 does not
//! check it yet) — is taken to EL1 as on hardware. `VBAR_EL1` points
//! at nixvm's arm64 vector page (`ctrl::VECTORS_VA`, mapped through
//! `TTBR1_EL1` by the same tables HVF uses), whose slots are each a lone
//! `hvc`; rsemu has no EL2, so that `hvc` is UNDEFINED and itself exits as a
//! fault — at EL1, with `ESR_EL1`/`ELR_EL1`/`FAR_EL1`/`SPSR_EL1` still holding
//! the original exception. The vcpu reads them, returns the core to EL0 and
//! reports what the guest did, as the HVF backend does.
//!
//! # Preemption
//!
//! The core runs in budgets of `CHUNK` ticks (one tick per bus access);
//! between budgets the vcpu looks at the wall-clock quantum
//! (`super::preempt_quantum`), the embedder's yield deadline, the kernel's
//! `kernel_due` flag and its own [`Vcpu::kicker`] flag, and ends the run with
//! [`Exit::Interrupted`] — always between two guest instructions.

mod aarch32;
mod bridge;
mod exclusive;
mod x86;

/// Return what the AArch32 core answers, when the vcpu is in AArch32 state
/// (`set_aarch32`).
macro_rules! on_a32 {
    ($self:ident, $a:ident => $e:expr) => {
        if let Some($a) = &$self.a32 {
            return $e;
        }
    };
}

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rsemu::core::exec::{Exit as CoreExit, ExitMask, ExitReason, ExitingCore};
use rsemu::core::sched::Budget;
use rsemu::cpu::arm::a64::isa::Nzcv;
use rsemu::cpu::arm::a64::sysreg::{El, SysRegs};
use rsemu::cpu::arm::a64::{Config, Cpu};

use super::{Backend, CpuFeatures, Exit, GuestMemory, Kick, PtFormat, Vcpu, VcpuError};
use crate::abi::Arch;
use crate::vcpu::ctrl;

/// Ticks per `run_to_exit` budget: how often the run loop looks at the
/// quantum, the kick flag and the kernel. A few tens of microseconds of guest
/// time, which bounds the latency of a kick without the loop's own cost
/// showing.
const CHUNK: u64 = 1 << 15;

/// Upper bound on ticks per [`Vcpu::run`], as the interpreter's `MAX_STEPS`:
/// a runaway guest still hands the host its thread back now and then when no
/// time quantum is configured.
const MAX_TICKS: u64 = 100_000_000;

/// `SCTLR_EL1`: the `RES1` bits, `M` (the MMU walks nixvm's tables), `C`/`I`,
/// `SA0` (EL0 SP alignment checks, as Linux), and what Linux lets EL0 do:
/// `DZE`, `UCT` (`CTR_EL0`), `UCI` (cache maintenance by VA, which JITs and
/// `__clear_cache` use). `nTWI`/`nTWE` stay clear so a `WFI` traps rather
/// than stalling a core no interrupt will ever wake.
const SCTLR_EL1: u64 = 0x30D0_0800 // RES1
    | 1 // M
    | 1 << 2 // C
    | 1 << 4 // SA0
    | 1 << 12 // I
    | 1 << 14 // DZE
    | 1 << 15 // UCT
    | 1 << 26; // UCI

/// `TCR_EL1`: 48-bit user VAs from `TTBR0` (`T0SZ` = 16, 4 KiB granule, a
/// level-0 start), the 39-bit upper half from `TTBR1` (the vector page), 48-bit
/// physical addresses. No ASIDs: the TLB is flushed when the tables change.
const TCR_EL1: u64 = 16 // T0SZ
    | ctrl::ARM_T1SZ << 16 // T1SZ
    | 0b10 << 30 // TG1: 4 KiB
    | 0b101 << 32; // IPS: 48 bits

/// `MAIR_EL1`: attribute 0 (every descriptor's `AttrIndx`) is normal memory.
const MAIR_EL1: u64 = 0xFF;

/// `CPACR_EL1.FPEN = 0b11`: FP/SIMD don't trap.
const CPACR_EL1: u64 = 0b11 << 20;

/// `CNTKCTL_EL1.EL0VCTEN | EL0PCTEN`: EL0 reads the counters, as on Linux.
const CNTKCTL_EL1: u64 = 0b11;

/// `CNTFRQ_EL0`, as nixvm's interpreter reports it: nominal, since the
/// counter is the core's own tick count rather than a clock.
const CNTFRQ: u64 = 1_000_000_000;

/// The exception classes (`ESR_ELx.EC`) this backend tells apart.
mod ec {
    pub const UNKNOWN: u64 = 0x00;
    pub const WFX: u64 = 0x01;
    pub const SYSREG: u64 = 0x18;
    pub const IABT_LOWER: u64 = 0x20;
    pub const IABT_SAME: u64 = 0x21;
    pub const PC_ALIGN: u64 = 0x22;
    pub const DABT_LOWER: u64 = 0x24;
    pub const DABT_SAME: u64 = 0x25;
    pub const SP_ALIGN: u64 = 0x26;
    pub const BRK64: u64 = 0x3C;
}

/// Constructs [`RsemuVcpu`]s.
#[derive(Debug)]
pub struct RsemuBackend {
    guest: Arch,
    /// The exclusive monitor every AArch32 vcpu of this backend shares.
    ex: Arc<exclusive::Exclusives>,
}

impl RsemuBackend {
    /// A backend for `guest`: aarch64 (rsemu's AArch64 core, and its
    /// A-profile core for 32-bit ARM programs) or x86-64 (its x86 core, in
    /// 64-bit and compatibility mode).
    ///
    /// # Errors
    /// Never, today: every [`Arch`] nixvm knows has a core.
    pub fn new(guest: Arch) -> Result<Self, VcpuError> {
        Ok(Self {
            guest,
            ex: exclusive::Exclusives::new(),
        })
    }
}

impl Backend for RsemuBackend {
    fn name(&self) -> &'static str {
        "rsemu"
    }

    fn guest_arch(&self) -> Arch {
        self.guest
    }

    fn new_vcpu(&self, entry: u64, stack: u64) -> Result<Box<dyn Vcpu>, VcpuError> {
        if self.guest == Arch::X86_64 {
            return Ok(Box::new(x86::X86Vcpu::new(entry, stack)));
        }
        let vcpu = RsemuVcpu::new(entry, stack);
        Ok(Box::new(RsemuVcpu {
            ex: Arc::clone(&self.ex),
            ..vcpu
        }))
    }

    fn cpu_features(&self) -> CpuFeatures {
        match self.guest {
            Arch::Aarch64 => features(),
            Arch::X86_64 => x86::features(),
        }
    }
}

/// The part a vcpu is: Armv8.2's Neoverse N1, for `FEAT_LSE` and `FEAT_CRC32`
/// (both in nixvm's `AT_HWCAP`), with the counter frequency nixvm reports.
fn part() -> Config {
    Config::neoverse_n1()
}

/// The CPU a guest on rsemu is told it runs on: [`part`]'s own ID registers
/// (FP, Advanced SIMD, CRC32 and LSE — no crypto, half precision, dot
/// product, …), so its hwcaps, `cpuinfo` and EL0 `MRS` reads offer only
/// what the core decodes.
pub(crate) fn features() -> CpuFeatures {
    let cfg = part();
    CpuFeatures::new(cfg.midr, cfg.id_aa64pfr0(), cfg.id_aa64isar0())
}

/// One guest thread on an rsemu AArch64 core.
pub struct RsemuVcpu {
    cpu: Cpu,
    /// The pool the core's address space maps, once it has run.
    pool: Option<bridge::Pool>,
    /// What the TLB was last flushed for: the root table (`TTBR0_EL1`), the
    /// address space's incarnation and its TLB generation.
    ttbr0: u64,
    space_id: u64,
    tlb_gen: u64,
    /// Flush the TLB before the next run whatever the generation says.
    flush: bool,
    /// Set by the [`Vcpu::kicker`]: end the current (or next) run.
    kicked: Arc<AtomicBool>,
    /// A software step is armed ([`Vcpu::set_single_step`]).
    single_step: bool,
    /// Stopped at a syscall whose result hasn't been written: the pc is on
    /// the `svc`, and the next run reports the same syscall without running
    /// anything (as the HVF backend does) — so neither a kick nor the quantum
    /// can turn a pending syscall into an [`Exit::Interrupted`], which the
    /// kernel would take for a boundary to deliver a signal at.
    in_syscall: bool,
    /// In AArch32 state: the A-profile core the thread runs on
    /// ([`Vcpu::set_aarch32`]).
    a32: Option<Box<aarch32::A32>>,
    /// The exclusive monitor an AArch32 core attaches to.
    ex: Arc<exclusive::Exclusives>,
}

impl std::fmt::Debug for RsemuVcpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RsemuVcpu")
            .field("pc", &format_args!("{:#x}", self.cpu.pc()))
            .finish_non_exhaustive()
    }
}

impl RsemuVcpu {
    fn new(entry: u64, stack: u64) -> Self {
        let cpu = Cpu::new(part());
        cpu.set_exit_mask(ExitMask::USER.with(ExitReason::BREAKPOINT));
        let mut regs = cpu.sysregs();
        user_state(&mut regs);
        cpu.set_sysregs(regs);
        cpu.set_pc(entry);
        cpu.set_sp(stack);
        Self {
            cpu,
            pool: None,
            ttbr0: 0,
            space_id: 0,
            tlb_gen: 0,
            flush: true,
            kicked: Arc::new(AtomicBool::new(false)),
            single_step: false,
            in_syscall: false,
            a32: None,
            ex: exclusive::Exclusives::new(),
        }
    }

    /// Point the core at `mem`: attach the pool's address space the first
    /// time (or when `mem` is another pool's), load `TTBR0_EL1`/`TTBR1_EL1`,
    /// and flush the TLB when the tables may have changed under it.
    fn sync(&mut self, mem: &mut GuestMemory) -> Result<(), VcpuError> {
        if mem.page_table_format() != PtFormat::Aarch64 {
            mem.set_guest_arch(Arch::Aarch64).map_err(VcpuError::Mem)?;
        }
        let phys = mem.phys_arc();
        if !self.pool.as_ref().is_some_and(|p| p.serves(&phys)) {
            let pool = bridge::Pool::new(phys)?;
            self.cpu.attach_space(pool.space());
            self.pool = Some(pool);
            self.flush = true;
        }
        let ttbr0 = mem.phys_base() + mem.cr3();
        let (id, generation) = (mem.space_id(), mem.tlb_generation());
        if self.flush || ttbr0 != self.ttbr0 || id != self.space_id || generation != self.tlb_gen {
            let mut regs = self.cpu.sysregs();
            regs.ttbr0 = ttbr0;
            regs.ttbr1 = mem.arm_ttbr1();
            // `set_sysregs` drops the whole TLB (and the core's caches of the
            // space's stores): the one invalidation rsemu exposes.
            self.cpu.set_sysregs(regs);
            self.ttbr0 = ttbr0;
            self.space_id = id;
            self.tlb_gen = generation;
            self.flush = false;
        }
        Ok(())
    }

    /// What an exit the core took means to the kernel, or `None` when this
    /// backend dealt with it (an emulated `MRS`) and the guest runs on.
    fn exit_of(&mut self, e: CoreExit, mem: &GuestMemory) -> Option<Exit> {
        if self.cpu.el() == El::El1 {
            return self.vectored(mem);
        }
        let ec = (e.detail >> 26) & 0x3f;
        let iss = e.detail & 0x1ff_ffff;
        match e.reason {
            ExitReason::SYSCALL => {
                // rsemu leaves the pc past the `svc`; nixvm's kernel expects it
                // on the `svc` until `set_syscall_ret` steps over it.
                self.cpu.set_pc(e.pc);
                self.in_syscall = true;
                Some(Exit::Syscall)
            }
            ExitReason::BREAKPOINT => Some(Exit::Breakpoint {
                pc: e.pc,
                code: iss & 0xffff,
            }),
            ExitReason::FAULT => self.exception(ec, iss, e.address, e.pc, mem),
            ExitReason::HALT => Some(Exit::Interrupted),
            _ => Some(Exit::IllegalInstruction { pc: e.pc }),
        }
    }

    /// The core stopped at EL1: the guest took an exception the exit mask
    /// doesn't cover, and the vector page's `hvc` (UNDEFINED here) brought
    /// the core out. Return it to the EL0 context the exception saved and
    /// report what that exception was.
    fn vectored(&mut self, mem: &GuestMemory) -> Option<Exit> {
        let mut regs = self.cpu.sysregs();
        let (esr, elr, far, spsr) = (regs.esr_el1, regs.elr_el1, regs.far_el1, regs.spsr_el1);
        if !regs.restore_pstate(spsr) || regs.el != El::El0 {
            // Not an exception from EL0: nothing a guest program can cause.
            return Some(Exit::Halt);
        }
        self.cpu.set_sysregs(regs);
        self.cpu.set_pc(elr);
        self.exception((esr >> 26) & 0x3f, esr & 0x1ff_ffff, far, elr, mem)
    }

    /// An EL0 synchronous exception of class `ec` with syndrome `iss`, at
    /// `pc`, with fault address `far`: the [`Exit`] the HVF backend reports
    /// for the same `ESR_EL1`, or `None` once emulated.
    fn exception(
        &mut self,
        ec: u64,
        iss: u64,
        far: u64,
        pc: u64,
        mem: &GuestMemory,
    ) -> Option<Exit> {
        Some(match ec {
            ec::IABT_LOWER | ec::IABT_SAME => Exit::MemFault {
                addr: far,
                write: false,
            },
            ec::DABT_LOWER | ec::DABT_SAME => {
                let write = iss & (1 << 6) != 0;
                // DFSC 0x21: an alignment fault (SIGBUS), not a page fault.
                if iss & 0x3f == 0x21 {
                    Exit::Misaligned { addr: far, write }
                } else {
                    Exit::MemFault { addr: far, write }
                }
            }
            ec::PC_ALIGN => Exit::Misaligned {
                addr: far,
                write: false,
            },
            ec::SP_ALIGN => Exit::Misaligned {
                addr: self.cpu.sp(),
                write: false,
            },
            ec::BRK64 => Exit::Breakpoint {
                pc,
                code: iss & 0xffff,
            },
            // A trapped `WFI`/`WFE`: the guest is waiting, give the CPU up.
            ec::WFX => {
                self.cpu.set_pc(pc.wrapping_add(4));
                Exit::Interrupted
            }
            ec::UNKNOWN | ec::SYSREG => {
                if self.emulate_mrs(pc, mem) {
                    return None;
                }
                Exit::IllegalInstruction { pc }
            }
            _ => Exit::IllegalInstruction { pc },
        })
    }

    /// An EL0 `MRS` of a CPU identification register, which Linux traps and
    /// emulates (`HWCAP_CPUID`): answer it from [`features`], the CPU the
    /// guest's hwcaps and `cpuinfo` describe, and step past it.
    fn emulate_mrs(&mut self, pc: u64, mem: &GuestMemory) -> bool {
        let Ok(word) = mem.read_u32(pc) else {
            return false;
        };
        // MRS Xt, <op0:op1:CRn:CRm:op2> — bits 31:20 = 0xD53.
        if word & 0xFFF0_0000 != 0xD530_0000 {
            return false;
        }
        let key = (word >> 5) & 0xFFFF;
        let Some(value) = features().el0_id_register(key) else {
            return false;
        };
        let rt = word & 0x1f;
        if rt != 31 {
            self.cpu.set_x(rt, value);
        }
        self.cpu.set_pc(pc.wrapping_add(4));
        true
    }

    /// One instruction, for an armed single step: its exit if it had one,
    /// else the software-step trap.
    fn step(&mut self, mem: &GuestMemory) -> Exit {
        self.single_step = false;
        let (_, exit) = self.cpu.step_to_exit();
        if let Some(e) = exit
            && let Some(exit) = self.exit_of(e, mem)
        {
            // A memory fault didn't complete the instruction: the step stays
            // armed for when it runs again (`Vcpu::set_single_step`).
            if matches!(exit, Exit::MemFault { .. }) {
                self.single_step = true;
            }
            return exit;
        }
        Exit::DebugTrap {
            pc: self.cpu.pc(),
            dr6: 1 << 14,
        }
    }

    /// [`Vcpu::run`] in AArch32 state: the A-profile core, over the same
    /// tables, the same budgets and the same reasons to stop.
    fn run_a32(&mut self, mem: &mut GuestMemory) -> Result<Exit, VcpuError> {
        if mem.page_table_format() != PtFormat::Aarch64 {
            mem.set_guest_arch(Arch::Aarch64).map_err(VcpuError::Mem)?;
        }
        let phys = mem.phys_arc();
        let Some(a) = self.a32.as_mut() else {
            return Ok(Exit::Halt);
        };
        if !a.bind(&phys) {
            // Moved to another pool: a core whose window is over that one.
            let moved = a.copy()?;
            moved.bind(&phys);
            **a = moved;
            self.flush = true;
        }
        let root = mem.cr3();
        let (id, generation) = (mem.space_id(), mem.tlb_generation());
        if self.flush || root != self.ttbr0 || id != self.space_id || generation != self.tlb_gen {
            a.flush(root);
            self.ttbr0 = root;
            self.space_id = id;
            self.tlb_gen = generation;
            self.flush = false;
        }
        let exit = if self.single_step {
            self.single_step = false;
            match a.step().map(|e| a.exit_of(e, &mut self.in_syscall)) {
                Some(exit) => exit,
                None => Exit::DebugTrap {
                    pc: a.pc(),
                    dr6: 1 << 14,
                },
            }
        } else {
            let deadline = super::preempt_quantum().map(|q| crate::clock::now_monotonic() + q);
            let mut spent = 0u64;
            loop {
                if self.kicked.swap(false, Ordering::Relaxed)
                    || mem.kernel_due()
                    || super::yield_due()
                    || deadline.is_some_and(|d| crate::clock::now_monotonic() >= d)
                    || spent >= MAX_TICKS
                {
                    break Exit::Interrupted;
                }
                let (exit, ticks) = a.run(CHUNK);
                spent += ticks;
                if let Some(e) = exit {
                    break a.exit_of(e, &mut self.in_syscall);
                } else if ticks == 0 {
                    break Exit::Interrupted;
                }
            }
        };
        a.left();
        Ok(exit)
    }

    /// Read-modify-write the system registers.
    fn with_sysregs(&self, f: impl FnOnce(&mut SysRegs)) {
        let mut regs = self.cpu.sysregs();
        f(&mut regs);
        self.cpu.set_sysregs(regs);
    }
}

/// The EL0 user state nixvm's kernel runs a thread in: what Linux establishes
/// for a process, plus the translation regime the bridge needs. Everything
/// the guest can change (flags, TLS, FP control) is left alone.
fn user_state(regs: &mut SysRegs) {
    regs.el = El::El0;
    regs.spsel = false;
    regs.daif = 0;
    regs.cpacr = CPACR_EL1;
    regs.sctlr = SCTLR_EL1;
    regs.tcr = TCR_EL1;
    regs.mair = MAIR_EL1;
    regs.vbar_el1 = ctrl::VECTORS_VA;
    regs.cntkctl = CNTKCTL_EL1;
    regs.cntfrq = CNTFRQ;
}

impl Vcpu for RsemuVcpu {
    fn run(&mut self, mem: &mut GuestMemory) -> Result<Exit, VcpuError> {
        if self.in_syscall {
            return Ok(Exit::Syscall);
        }
        if self.a32.is_some() {
            return self.run_a32(mem);
        }
        self.sync(mem)?;
        if self.single_step {
            return Ok(self.step(mem));
        }
        let deadline = super::preempt_quantum().map(|q| crate::clock::now_monotonic() + q);
        let mut spent = 0u64;
        loop {
            if self.kicked.swap(false, Ordering::Relaxed)
                || mem.kernel_due()
                || super::yield_due()
                || deadline.is_some_and(|d| crate::clock::now_monotonic() >= d)
            {
                return Ok(Exit::Interrupted);
            }
            let run = self.cpu.run_to_exit(Budget::of(CHUNK));
            spent += run.consumed.ticks;
            if let Some(e) = run.exit {
                if let Some(exit) = self.exit_of(e, mem) {
                    return Ok(exit);
                }
            } else if run.consumed.ticks == 0 {
                // Stalled (nothing to execute): hand the CPU back.
                return Ok(Exit::Interrupted);
            }
            if spent >= MAX_TICKS {
                return Ok(Exit::Interrupted);
            }
        }
    }

    fn syscall_nr(&self) -> u64 {
        on_a32!(self, a => a.syscall_nr());
        self.cpu.x(8)
    }

    fn syscall_args(&self) -> [u64; 6] {
        on_a32!(self, a => a.syscall_args());
        std::array::from_fn(|i| self.cpu.x(i as u32))
    }

    fn set_syscall_ret(&mut self, value: u64) {
        self.in_syscall = false;
        on_a32!(self, a => a.set_syscall_ret(value));
        self.cpu.set_x(0, value);
        self.cpu.set_pc(self.cpu.pc().wrapping_add(4));
        self.in_syscall = false;
    }

    fn reg(&self, idx: usize) -> u64 {
        on_a32!(self, a => a.reg(idx));
        if idx < 31 {
            self.cpu.x(idx as u32)
        } else {
            self.cpu.sp()
        }
    }

    fn set_reg(&mut self, idx: usize, value: u64) {
        on_a32!(self, a => a.set_reg(idx, value));
        if idx < 31 {
            self.cpu.set_x(idx as u32, value);
        } else {
            self.cpu.set_sp(value);
        }
    }

    fn pc(&self) -> u64 {
        on_a32!(self, a => a.pc());
        self.cpu.pc()
    }

    fn set_pc(&mut self, pc: u64) {
        // Redirected (a restart, a signal handler): the syscall is over.
        self.in_syscall = false;
        on_a32!(self, a => a.set_pc(pc));
        self.cpu.set_pc(pc);
    }

    fn syscall_ip(&self) -> u64 {
        // Past the `svc`.
        on_a32!(self, a => a.pc() + a.svc_len());
        self.cpu.pc().wrapping_add(4)
    }

    fn sp(&self) -> u64 {
        on_a32!(self, a => a.sp());
        self.cpu.sp()
    }

    fn set_sp(&mut self, sp: u64) {
        on_a32!(self, a => a.set_sp(sp));
        self.cpu.set_sp(sp);
    }

    /// `NZCV` in bits 31:28, as the interpreter reports `PSTATE`.
    fn rflags(&self) -> u64 {
        on_a32!(self, a => a.cpsr());
        u64::from(self.cpu.sysregs().nzcv.0 & 0xF000_0000)
    }

    fn set_rflags(&mut self, value: u64) {
        on_a32!(self, a => a.set_cpsr(value));
        self.with_sysregs(|r| r.nzcv = Nzcv((value as u32) & 0xF000_0000));
    }

    /// Linux's `fpsimd_context` payload, as the interpreter lays it out:
    /// `fpsr`, `fpcr` (u32 each), then `V0`–`V31`.
    fn simd_state(&self) -> Vec<u8> {
        on_a32!(self, a => a.vfp_state());
        let regs = self.cpu.sysregs();
        let mut out = Vec::with_capacity(8 + 32 * 16);
        out.extend_from_slice(&(regs.fpsr as u32).to_le_bytes());
        out.extend_from_slice(&(regs.fpcr as u32).to_le_bytes());
        for i in 0..32 {
            out.extend_from_slice(&self.cpu.v(i).to_le_bytes());
        }
        out
    }

    fn set_simd_state(&mut self, bytes: &[u8]) {
        on_a32!(self, a => a.set_vfp_state(bytes));
        if bytes.len() < 8 + 32 * 16 {
            return;
        }
        let word = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        // The same writable bits the interpreter keeps.
        let (fpsr, fpcr) = (
            u64::from(word(0)) & 0x0800_009F,
            u64::from(word(4)) & 0x07C8_0000,
        );
        self.with_sysregs(|r| {
            r.fpsr = fpsr;
            r.fpcr = fpcr;
        });
        for i in 0..32 {
            let off = 8 + i * 16;
            let v = u128::from_le_bytes(bytes[off..off + 16].try_into().unwrap());
            self.cpu.set_v(i as u32, v);
        }
    }

    fn set_tls(&mut self, value: u64) {
        on_a32!(self, a => a.set_tls(value));
        self.with_sysregs(|r| r.tpidr_el0 = value);
    }

    fn tpidr(&self) -> Option<u64> {
        on_a32!(self, a => Some(a.tpidrurw()));
        Some(self.cpu.sysregs().tpidr_el0)
    }

    fn set_tpidr(&mut self, value: u64) -> bool {
        on_a32!(self, a => {
            a.set_tpidrurw(value);
            true
        });
        self.with_sysregs(|r| r.tpidr_el0 = value);
        true
    }

    /// A trapped `svc`'s pc is already back on the instruction (see
    /// `exit_of`, and `A32::exit_of`): forgetting that it was trapped makes
    /// the next run issue it again, as a blocked one is. Both cores stop
    /// only between instructions, in user mode (EL0, AArch32 User). The
    /// AArch32 core's exclusive monitor is cleared, as every return from the
    /// kernel clears it (a restored task's next store-exclusive fails and
    /// its loop retries, which Linux allows at any exception return).
    fn quiesce(&mut self) -> super::Quiesced {
        self.in_syscall = false;
        if let Some(a) = &self.a32 {
            a.left();
        }
        super::Quiesced::Ready
    }

    fn set_tls_ro(&mut self, value: u64) -> bool {
        if self.a32.is_some() {
            return false;
        }
        self.with_sysregs(|r| r.tpidrro_el0 = value);
        true
    }

    fn tls_ro(&self) -> u64 {
        if self.a32.is_some() {
            return 0;
        }
        self.cpu.sysregs().tpidrro_el0
    }

    fn set_single_step(&mut self, on: bool) {
        self.single_step = on;
    }

    fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
        let cpu = Cpu::new(part());
        cpu.set_exit_mask(self.cpu.exit_mask());
        if let Some(pool) = &self.pool {
            cpu.attach_space(pool.space());
        }
        for i in 0..31 {
            cpu.set_x(i, self.cpu.x(i));
        }
        for i in 0..32 {
            cpu.set_v(i, self.cpu.v(i));
        }
        // After the space: attaching one resets the TLB, and the system
        // registers carry `SP_EL0`, `TPIDR_EL0`, `NZCV` and FP control.
        cpu.set_sysregs(self.cpu.sysregs());
        cpu.set_pc(self.cpu.pc());
        let a32 = match &self.a32 {
            Some(a) => {
                let child = a.copy()?;
                if let Some(phys) = a.phys() {
                    child.bind(phys);
                }
                Some(Box::new(child))
            }
            None => None,
        };
        Ok(Box::new(Self {
            cpu,
            pool: self.pool.clone(),
            ttbr0: self.ttbr0,
            space_id: self.space_id,
            tlb_gen: self.tlb_gen,
            // The child runs on its own (forked) tables.
            flush: true,
            kicked: Arc::new(AtomicBool::new(false)),
            single_step: false,
            in_syscall: self.in_syscall,
            a32,
            ex: Arc::clone(&self.ex),
        }))
    }

    fn reset(&mut self, entry: u64, sp: u64) {
        // An image starts in AArch64 state; `set_aarch32` follows for an
        // ARM one.
        self.a32 = None;
        for i in 0..31 {
            self.cpu.set_x(i, 0);
        }
        for i in 0..32 {
            self.cpu.set_v(i, 0);
        }
        self.with_sysregs(|r| {
            user_state(r);
            r.nzcv = Nzcv(0);
            r.tpidr_el0 = 0;
            r.tpidrro_el0 = 0;
            r.fpcr = 0;
            r.fpsr = 0;
        });
        self.cpu.set_pc(entry);
        self.cpu.set_sp(sp);
        self.single_step = false;
        self.in_syscall = false;
        // execve freed the old image's tables.
        self.flush = true;
    }

    fn flush_tlb(&mut self) {
        self.flush = true;
    }

    fn settle_syscall_return(&mut self) {
        // The kernel is redirecting the guest (a signal frame,
        // `rt_sigreturn`): the syscall is over, the pc stays where it is.
        self.in_syscall = false;
    }

    /// Every [`Exit::Interrupted`] is between two guest instructions — unless
    /// a syscall is pending.
    fn async_signal_boundary(&self) -> bool {
        !self.in_syscall
    }

    fn kicker(&self) -> Option<Kick> {
        let kicked = Arc::clone(&self.kicked);
        Some(Arc::new(move || kicked.store(true, Ordering::Relaxed)))
    }

    /// An A-profile core (see `aarch32`) takes over from the AArch64 one,
    /// starting at the AArch64 pc and sp [`Vcpu::reset`] set.
    fn set_aarch32(&mut self, on: bool) -> bool {
        self.in_syscall = false;
        self.single_step = false;
        self.flush = true;
        if !on {
            if let Some(a) = self.a32.take() {
                self.cpu.set_pc(a.pc());
                self.cpu.set_sp(a.sp());
            }
            return true;
        }
        let a = match self.a32.take() {
            Some(a) => a,
            None => match aarch32::A32::new(Arc::clone(&self.ex)) {
                Ok(a) => Box::new(a),
                Err(_) => return false,
            },
        };
        a.start(self.cpu.pc(), self.cpu.sp());
        self.a32 = Some(a);
        true
    }

    fn aarch32(&self) -> bool {
        on_a32!(self, _a => true);
        false
    }

    fn syscall_aarch32(&self) -> bool {
        self.aarch32()
    }
}

#[cfg(test)]
mod parity;
#[cfg(test)]
mod tests_a32;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcpu::mem::{PAGE_SIZE, Prot};

    const CODE: u64 = 0x1_0000;
    const DATA: u64 = 0x2_0000;
    const STACK: u64 = 0x3_0000;

    /// An aarch64 address space with `code` at [`CODE`] (read/execute), an
    /// untouched read/write page at [`DATA`] and a stack page below
    /// [`STACK`], and a vcpu at its first instruction.
    fn guest(code: &[u32]) -> (GuestMemory, Box<dyn Vcpu>) {
        let mut mem = GuestMemory::new(0, 0x40_0000);
        mem.set_guest_arch(Arch::Aarch64).unwrap();
        mem.map(CODE, PAGE_SIZE, Prot::rx()).unwrap();
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        mem.write_init(CODE, &bytes).unwrap();
        mem.map(DATA, PAGE_SIZE, Prot::rw()).unwrap();
        mem.map(STACK - PAGE_SIZE, PAGE_SIZE, Prot::rw()).unwrap();
        let vcpu = RsemuBackend::new(Arch::Aarch64)
            .unwrap()
            .new_vcpu(CODE, STACK)
            .unwrap();
        (mem, vcpu)
    }

    /// Run until something other than a resolvable fault (the kernel's
    /// demand paging and copy-on-write, in miniature).
    fn run(vcpu: &mut dyn Vcpu, mem: &mut GuestMemory) -> Exit {
        loop {
            match vcpu.run(mem).unwrap() {
                Exit::MemFault { addr, write }
                    if mem.demand_fault(addr) || mem.cow_fault(addr, write) =>
                {
                    vcpu.flush_tlb();
                }
                Exit::Interrupted => {}
                exit => return exit,
            }
        }
    }

    const SVC: u32 = 0xD400_0001;

    #[test]
    fn a_syscall_exits_on_the_svc_and_returns_past_it() {
        // movz x8, #93; movz x0, #7; svc #0; svc #0
        let (mut mem, mut vcpu) = guest(&[0xD280_0BA8, 0xD280_00E0, SVC, SVC]);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!(vcpu.syscall_nr(), 93);
        assert_eq!(vcpu.syscall_args()[0], 7);
        assert_eq!(vcpu.pc(), CODE + 8);
        assert_eq!(vcpu.syscall_ip(), CODE + 12);
        // Pending: reported again without running.
        assert_eq!(vcpu.run(&mut mem).unwrap(), Exit::Syscall);
        assert!(!vcpu.async_signal_boundary());
        vcpu.set_syscall_ret(42);
        assert_eq!(vcpu.reg(0), 42);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!(vcpu.pc(), CODE + 12);
    }

    #[test]
    fn a_store_demand_pages_through_the_tables() {
        // movz x1, #DATA>>16, lsl #16; movz x0, #0x55; str x0, [x1]; svc #0
        let (mut mem, mut vcpu) = guest(&[0xD2A0_0041, 0xD280_0AA0, 0xF900_0020, SVC]);
        assert!(!mem.is_resident(DATA));
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!(mem.read_u64(DATA).unwrap(), 0x55);
    }

    #[test]
    fn a_store_to_a_read_only_page_is_a_write_fault() {
        let (mut mem, mut vcpu) = guest(&[0xD2A0_0041, 0xD280_0AA0, 0xF900_0020, SVC]);
        mem.protect(DATA, PAGE_SIZE, Prot::READ).unwrap();
        assert_eq!(
            run(&mut *vcpu, &mut mem),
            Exit::MemFault {
                addr: DATA,
                write: true
            }
        );
        assert_eq!(vcpu.pc(), CODE + 8, "left on the store");
        // The kernel makes it writable; the store re-runs and lands.
        mem.protect(DATA, PAGE_SIZE, Prot::rw()).unwrap();
        vcpu.flush_tlb();
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!(mem.read_u64(DATA).unwrap(), 0x55);
    }

    #[test]
    fn a_fetch_from_unmapped_memory_faults_at_the_pc() {
        // movz x1, #0x5000, lsl #16 (unmapped); br x1
        let (mut mem, mut vcpu) = guest(&[0xD2AA_0001, 0xD61F_0020]);
        assert_eq!(
            run(&mut *vcpu, &mut mem),
            Exit::MemFault {
                addr: 0x5000_0000,
                write: false
            }
        );
        assert_eq!(vcpu.pc(), 0x5000_0000);
    }

    #[test]
    fn breakpoints_and_undefined_instructions() {
        // brk #5; udf #0
        let (mut mem, mut vcpu) = guest(&[0xD420_00A0, 0]);
        assert_eq!(
            run(&mut *vcpu, &mut mem),
            Exit::Breakpoint { pc: CODE, code: 5 }
        );
        vcpu.set_pc(CODE + 4);
        assert_eq!(
            run(&mut *vcpu, &mut mem),
            Exit::IllegalInstruction { pc: CODE + 4 }
        );
    }

    /// An exception the exit mask doesn't cover (a trapped `WFI`) is caught at
    /// the vector page and reported from EL0's state.
    #[test]
    fn a_trapped_wfi_is_caught_through_the_vectors() {
        // movz x8, #9; wfi; svc #0
        let (mut mem, mut vcpu) = guest(&[0xD280_0128, 0xD503_207F, SVC]);
        assert_eq!(vcpu.run(&mut mem).unwrap(), Exit::Interrupted);
        assert_eq!(vcpu.pc(), CODE + 8, "past the wfi, back at EL0");
        assert_eq!(vcpu.run(&mut mem).unwrap(), Exit::Syscall);
        assert_eq!(vcpu.syscall_nr(), 9);
    }

    #[test]
    fn id_register_reads_answer_as_the_interpreter_does() {
        // mrs x3, midr_el1; svc #0
        let (mut mem, mut vcpu) = guest(&[0xD538_0003, SVC]);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        let key = (0xD538_0003u32 >> 5) & 0xFFFF;
        assert_eq!(Some(vcpu.reg(3)), crate::vcpu::interp::el0_id_register(key));
    }

    /// rsemu's part is the baseline aarch64 CPU model (`NIXVM_CPU=baseline`):
    /// a snapshot of a guest told of it restores here.
    #[test]
    fn the_cores_cpu_is_the_baseline() {
        assert_eq!(features(), CpuFeatures::BASELINE);
        assert_eq!(
            crate::vcpu::features::aarch64_missing(&CpuFeatures::BASELINE, &features()),
            Vec::<String>::new()
        );
    }

    /// A blocked `svc` is rewound by `quiesce` (the pc stays on it, the
    /// trap is forgotten): running again issues it again, in both states.
    #[test]
    fn quiesce_rewinds_a_trapped_svc() {
        let (mut mem, mut vcpu) = guest(&[0xD280_0548, SVC, SVC]); // mov x8, #42
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        let at = vcpu.pc();
        assert_eq!(vcpu.quiesce(), crate::vcpu::Quiesced::Ready);
        assert_eq!((vcpu.pc(), vcpu.syscall_nr()), (at, 42));
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!(vcpu.pc(), at, "the same svc, issued again");
        vcpu.set_tpidr(0x1234);
        assert_eq!(vcpu.tpidr(), Some(0x1234));
    }

    /// The guest is offered only what the core decodes: `ID_AA64ISAR0_EL1`
    /// reads CRC32 + LSE, and the hwcaps have no crypto or half precision.
    #[test]
    fn the_advertised_cpu_is_the_cores() {
        // mrs x3, id_aa64isar0_el1; mrs x4, id_aa64pfr0_el1; svc #0
        let (mut mem, mut vcpu) = guest(&[0xD538_0603, 0xD538_0404, SVC]);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!(vcpu.reg(3), (1 << 16) | (2 << 20), "CRC32=1, Atomic=2");
        assert_eq!(vcpu.reg(4), 0x11, "EL0/EL1 AArch64, FP/AdvSIMD base");
        assert_eq!(
            RsemuBackend::new(Arch::Aarch64).unwrap().cpu_features(),
            features()
        );
        let (hwcap, hwcap2) = features().hwcaps();
        // FP, ASIMD, CRC32, ATOMICS, CPUID.
        assert_eq!(hwcap, 0b1001_1000_0011);
        assert_eq!(hwcap2, 0);
        for absent in [3, 4, 5, 6, 9, 10, 17, 20, 21] {
            // AES, PMULL, SHA1, SHA2, FPHP, ASIMDHP, SHA3, ASIMDDP, SHA512.
            assert_eq!(hwcap >> absent & 1, 0, "hwcap bit {absent}");
        }
    }

    #[test]
    fn a_fork_runs_on_from_the_same_point() {
        // movz x8, #1; svc #0; movz x8, #2; svc #0
        let (mut mem, mut vcpu) = guest(&[0xD280_0028, SVC, 0xD280_0048, SVC]);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        vcpu.set_tls(0x1234);
        let mut child = vcpu.fork().unwrap();
        child.set_syscall_ret(0);
        let mut child_mem = mem.fork();
        assert_eq!(run(&mut *child, &mut child_mem), Exit::Syscall);
        assert_eq!(child.syscall_nr(), 2);
        assert_eq!(child.pc(), CODE + 12);
    }
}
