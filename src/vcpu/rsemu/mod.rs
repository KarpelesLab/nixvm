//! Software execution for all guest architectures.
//!
//! The ARM and x86 cores implement [`ExitingCore`]. With [`ExitMask::USER`]
//! they hand system calls and faults back to nixvm. The AArch64 and A-profile
//! cores use the same page tables when a thread switches to AArch32. The
//! A-profile cores of a VM share one address space, and with it the
//! exclusive monitor. The x86 core runs both long mode and i386
//! compatibility mode at CPL 3.
//!
//! [`super::select`] uses this backend whenever native virtualization is
//! unavailable, software execution is requested, or PID 1 needs AArch32.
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
//! # Engines
//!
//! The cores run on rsemu's interpreter. With the `rsemu-jit` feature a
//! backend can be asked for its translating engine instead ([`Engine`]:
//! `NIXVM_JIT`, [`RsemuBackend::with_engine`]), which keeps blocks made from
//! guest code and drops one only when its own core stores into the code:
//! `code_of` is what nixvm adds so that code the kernel or another thread
//! changed is not run from a stale block. docs/rsemu-parity.md,
//! "Translating engines", has what the engines cover, what they cost and
//! what is not covered.
//!
//! # Exceptions that do not exit
//!
//! rsemu's exit mask covers syscalls, breakpoints and aborts. Anything else a
//! guest can raise at EL0 — a trapped `WFI`, a trapped system-register access,
//! an SP alignment fault — is taken to EL1 as on hardware. `VBAR_EL1` points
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
mod x86;

pub(crate) use aarch32::MIDR as AARCH32_MIDR;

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

use rsemu_core::exec::{Exit as CoreExit, ExitMask, ExitReason, ExitingCore};
use rsemu_core::sched::Budget;
use rsemu_cpu_arm::a64::isa::{self, Nzcv};
use rsemu_cpu_arm::a64::sysreg::{El, SysRegs};
use rsemu_cpu_arm::a64::{Config, Cpu, pac};

use super::{
    Backend, CpuFeatures, Exit, GuestMemory, Kick, PacCpu, PacKey, PauthKeys, PtFormat, Vcpu,
    VcpuError,
};
use crate::abi::Arch;
use crate::vcpu::ctrl;

/// Ticks per `run_to_exit` budget: how often the run loop looks at the
/// quantum, the kick flag and the kernel. A few tens of microseconds of guest
/// time, which bounds the latency of a kick without the loop's own cost
/// showing.
const CHUNK: u64 = 1 << 15;

/// Upper bound on ticks per [`Vcpu::run`] ensures
/// a runaway guest still hands the host its thread back now and then when no
/// time quantum is configured.
const MAX_TICKS: u64 = 100_000_000;

/// `SCTLR_EL1`: the `RES1` bits, `M` (the MMU walks nixvm's tables), `C`/`I`,
/// `SA0` (EL0 SP alignment checks, as Linux), and what Linux and XNU let EL0
/// do: `DZE` (`DC ZVA`, which glibc's and Apple's `memset` zero with;
/// `DCZID_EL0` then reads the core's block size, 64 bytes, with `DZP`
/// clear), `UCT` (`CTR_EL0`), `UCI` (cache maintenance by VA, which JITs and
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

/// `TCR_EL1` with pointer authentication on ([`Vcpu::set_pauth`]): `TBI0` and
/// `TBID0` besides, as XNU sets them for user code and the HVF backend does
/// (the top byte of a data address is ignored, that of an instruction address
/// is part of its authentication code).
const TCR_PAUTH: u64 = TCR_EL1 | 1 << 37 | 1 << 51;

/// `TCR_EL1` with pointer authentication on as Linux has it
/// ([`PauthKeys::code_tags`]): `TBI0` alone, the top byte of every user
/// address ignored, so that a pointer's code is bits 54 to 48.
const TCR_TAGS: u64 = TCR_EL1 | 1 << 37;

/// `TCR_EL1` for a task with `keys`.
const fn tcr_for(keys: &PauthKeys) -> u64 {
    if keys.code_tags { TCR_TAGS } else { TCR_PAUTH }
}

/// `MAIR_EL1`: attribute 0 (every descriptor's `AttrIndx`) is normal memory.
const MAIR_EL1: u64 = 0xFF;

/// `CPACR_EL1.FPEN = 0b11`: FP/SIMD don't trap.
const CPACR_EL1: u64 = 0b11 << 20;

/// `CNTKCTL_EL1.EL0VCTEN | EL0PCTEN`: EL0 reads the counters, as on Linux.
const CNTKCTL_EL1: u64 = 0b11;

/// `CNTFRQ_EL0`, nominal, since the
/// counter is the core's own tick count rather than a clock.
const CNTFRQ: u64 = 1_000_000_000;

/// The exception classes (`ESR_ELx.EC`) this backend tells apart.
mod ec {
    pub const UNKNOWN: u64 = 0x00;
    pub const WFX: u64 = 0x01;
    pub const SYSREG: u64 = 0x18;
    pub const PAC_FAIL: u64 = 0x1C;
    pub const IABT_LOWER: u64 = 0x20;
    pub const IABT_SAME: u64 = 0x21;
    pub const PC_ALIGN: u64 = 0x22;
    pub const DABT_LOWER: u64 = 0x24;
    pub const DABT_SAME: u64 = 0x25;
    pub const SP_ALIGN: u64 = 0x26;
    pub const BRK64: u64 = 0x3C;
}

/// Which of rsemu's execution engines a backend's cores run on
/// (docs/rsemu-parity.md, "Translating engines").
///
/// The interpreter is the default and what nixvm is validated on. The other
/// two exist in a build with the `rsemu-jit` feature only, and are asked
/// for: `NIXVM_JIT`, [`RsemuBackend::with_engine`],
/// `SandboxBuilder::engine`, `nixvm run --jit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Engine {
    /// One guest instruction at a time.
    #[default]
    Interp,
    /// rsemu's translation runtime on its portable backend: guest code is
    /// lifted to blocks of its intermediate form, which an evaluator runs.
    /// No host code is generated.
    Jit,
    /// The same with rsemu's host code generator, where it has one for the
    /// host (x86-64 Linux, arm64): **it writes executable host code made
    /// from guest code into this process**. A block the generator declines
    /// runs on the portable backend.
    JitHost,
}

impl Engine {
    /// Whether this build can run `self`: the interpreter always, the
    /// translating engines with the `rsemu-jit` feature.
    #[must_use]
    pub const fn built(self) -> bool {
        cfg!(feature = "rsemu-jit") || matches!(self, Engine::Interp)
    }

    /// What `NIXVM_JIT` asks for: unset, empty or `0` is the interpreter,
    /// `1` or `host` is [`Engine::JitHost`], `ir` is [`Engine::Jit`].
    ///
    /// # Errors
    /// Another value.
    pub fn from_env() -> Result<Self, VcpuError> {
        match crate::env::var("NIXVM_JIT").as_deref() {
            None | Some("" | "0") => Ok(Engine::Interp),
            Some("1" | "host") => Ok(Engine::JitHost),
            Some("ir") => Ok(Engine::Jit),
            Some(other) => Err(VcpuError::Backend(format!(
                "NIXVM_JIT={other}: expected 0, 1 (or host) or ir"
            ))),
        }
    }
}

/// Constructs [`RsemuVcpu`]s.
#[derive(Debug)]
pub struct RsemuBackend {
    guest: Arch,
    /// The address space every AArch32 vcpu of this backend shares, per pool.
    a32: Arc<aarch32::Pools>,
    /// What every core of this backend runs on.
    engine: Engine,
}

impl RsemuBackend {
    /// A backend for `guest`: aarch64 (rsemu's AArch64 core, and its
    /// A-profile core for 32-bit ARM programs) or x86-64 (its x86 core, in
    /// 64-bit and compatibility mode), on the engine `NIXVM_JIT` names
    /// ([`Engine::from_env`]).
    ///
    /// # Errors
    /// `NIXVM_JIT` names an engine this build doesn't have, or none.
    pub fn new(guest: Arch) -> Result<Self, VcpuError> {
        Self::with_engine(guest, Engine::from_env()?)
    }

    /// [`RsemuBackend::new`] on `engine`, whatever `NIXVM_JIT` says.
    ///
    /// # Errors
    /// A translating engine in a build without the `rsemu-jit` feature:
    /// refused rather than run on another engine than the one asked for.
    pub fn with_engine(guest: Arch, engine: Engine) -> Result<Self, VcpuError> {
        if !engine.built() {
            return Err(VcpuError::Backend(
                "rsemu's translating engines need a nixvm built with the `rsemu-jit` feature"
                    .into(),
            ));
        }
        Ok(Self {
            guest,
            a32: Arc::default(),
            engine,
        })
    }

    /// The engine this backend's cores run on.
    #[must_use]
    pub fn engine(&self) -> Engine {
        self.engine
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
            return Ok(Box::new(x86::X86Vcpu::new(entry, stack, self.engine)));
        }
        let vcpu = RsemuVcpu::new(entry, stack, self.engine);
        Ok(Box::new(RsemuVcpu {
            pools: Arc::clone(&self.a32),
            ..vcpu
        }))
    }

    fn cpu_features(&self) -> CpuFeatures {
        match self.guest {
            Arch::Aarch64 => features(),
            Arch::X86_64 => x86::features(),
        }
    }

    /// The AArch64 core authenticates pointers (QARMA5), for a task given
    /// keys.
    fn pauth(&self) -> bool {
        self.guest == Arch::Aarch64
    }
}

/// The core, and the CPU a guest is told of: every user extension rsemu
/// implements, pointer authentication (FEAT_PAuth with QARMA5, FEAT_PAuth2,
/// FEAT_FPAC, FEAT_FPACCOMBINE) among them. Its keys are off until a task
/// is given some ([`Vcpu::set_pauth`]: a Linux program told of `paca` at
/// its `execve`, a Darwin one by its personality), so until then `PACIASP`
/// and the other hint-space forms are the no-ops they are on a CPU without
/// it.
fn part() -> Config {
    Config::max()
}

/// A number of its own for each core, for [`code_of`].
fn core_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// What the blocks of core `core`'s translating engine are of: the address
/// space, and how many times its code may have changed behind the core's
/// back ([`GuestMemory::code_generation`]). A core whose blocks were
/// translated under another value drops them before it runs.
///
/// rsemu's AArch64 and x86 engines keep a block until *the core itself*
/// stores into its source; what anything else writes there they do not see
/// (docs/rsemu-parity.md, "Translating engines"). Here "anything else" is
/// the kernel (a tracer's breakpoint, `read` into a page of code, a page
/// mapped where another was) and the process's other threads, each on a
/// core of its own: the threads of one address space never run at the same
/// time, so a core that finds another ran since it did has to assume that
/// one wrote code. A single-threaded process pays nothing for the second
/// half; one whose threads take turns translates again at each turn.
fn code_of(mem: &mut GuestMemory, core: u64) -> (u64, u64) {
    (mem.space_id(), mem.code_generation(core))
}

/// Throw away every block `cpu`'s translating engine holds. Detaching the
/// access watch (there is none) is the call rsemu documents as doing so
/// without touching the core's state, its TLB or its exclusive monitor.
fn drop_translations(cpu: &impl ExitingCore) {
    let _ = cpu.set_access_watch(None);
}

/// A core of [`part`] on `engine`.
fn core(engine: Engine) -> Cpu {
    let cpu = Cpu::new(part());
    #[cfg(feature = "rsemu-jit")]
    let cpu = cpu.with_engine(match engine {
        Engine::Interp => rsemu_cpu_arm::a64::Engine::Interp,
        Engine::Jit => rsemu_cpu_arm::a64::Engine::Jit,
        Engine::JitHost => rsemu_cpu_arm::a64::Engine::JitHost,
    });
    #[cfg(not(feature = "rsemu-jit"))]
    let _ = engine;
    cpu
}

/// How far the core's address authentication goes
/// ([`PacCpu::level`]): its `ID_AA64ISAR1_EL1.APA`.
pub(super) fn pauth_level() -> u8 {
    ((part().id_aa64isar1() >> 4) & 0xf) as u8
}

/// The core's form of nixvm's keys.
fn pac_key(key: u128) -> pac::PacKey {
    pac::PacKey::new((key >> 64) as u64, key as u64)
}

/// Run `cpu` with pointer authentication as `want` has it: the keys, their
/// enables (`SCTLR_EL1.EnIA`/`EnIB`/`EnDA`/`EnDB`, those
/// [`PauthKeys::enabled`]) and Darwin's top-byte-ignore or Linux's; or off.
fn load_pauth(cpu: &Cpu, want: Option<PauthKeys>) {
    let keys = want.unwrap_or_default();
    cpu.set_pauth_keys(&pac::PauthKeys {
        ia: pac_key(keys.ia),
        ib: pac_key(keys.ib),
        da: pac_key(keys.da),
        db: pac_key(keys.db),
        ga: pac_key(keys.ga),
    });
    let mut regs = cpu.sysregs();
    regs.tcr = want.as_ref().map_or(TCR_EL1, tcr_for);
    cpu.set_sysregs(regs);
    let mut enables = pac::PauthEnables::NONE;
    if let Some(keys) = want {
        for (key, enable) in [
            (PacKey::Ia, pac::PauthEnables::IA),
            (PacKey::Ib, pac::PauthEnables::IB),
            (PacKey::Da, pac::PauthEnables::DA),
            (PacKey::Db, pac::PauthEnables::DB),
        ] {
            if keys.enabled(key) {
                enables = enables | enable;
            }
        }
    }
    cpu.set_pauth_enables(enables);
}

/// Sign each `(value, modifier)` of `pairs` with `key` of `keys`, as the
/// `PAC*` instruction of an rsemu vcpu given those keys
/// ([`Vcpu::set_pauth`]) would: the architected QARMA5 algorithm, which is
/// not the one Apple's cores (and so [`crate::vcpu::pac_sign`] on a Mac)
/// compute. What a kernel signs a task's pointers with when the task runs on
/// this backend.
#[must_use]
pub fn pac_sign(keys: PauthKeys, key: PacKey, pairs: &[(u64, u64)]) -> Vec<u64> {
    let (with, data) = match key {
        PacKey::Ia => (keys.ia, false),
        PacKey::Ib => (keys.ib, false),
        PacKey::Da => (keys.da, true),
        PacKey::Db => (keys.db, true),
        // `PACGA`: a code of the value, not the value signed; no enable
        // bit turns it off.
        PacKey::Ga => {
            return pairs
                .iter()
                .map(|&(value, modifier)| pac::pacga(value, modifier, pac_key(keys.ga)))
                .collect();
        }
    };
    let (on, tcr) = (keys.enabled(key), tcr_for(&keys));
    pairs
        .iter()
        .map(|&(value, modifier)| {
            if on {
                pac::add_pac(value, modifier, pac_key(with), data, tcr)
            } else {
                value
            }
        })
        .collect()
}

/// Feature words for the standalone ELF loader, which accepts either
/// architecture. The x86 model is cached after the first query.
pub(crate) fn loader_features() -> CpuFeatures {
    features().with_x86(x86::features().x86)
}

/// Keep the portable model for migration. Otherwise derive both the
/// hardware capabilities and EL0 ID register replies from the CPU.
pub(crate) fn features() -> CpuFeatures {
    if crate::env::var("NIXVM_CPU").as_deref() == Some("baseline") {
        return CpuFeatures::BASELINE;
    }
    told(&part())
}

/// `casp x0, x1, x2, x3, [x27]`: the 64-bit pair form of FEAT_LSE's
/// compare-and-swap (`0 sz 001000 0 L 1 Rs o0 11111 Rn Rt`), the one a
/// 16-byte compare-and-swap is made of.
const CASP: u32 = 0x4820_7F62;

/// Whether a core with `features` has all of FEAT_LSE, the `CASP` family
/// included: what its own decoder says of [`CASP`].
fn lse_is_whole(features: isa::Features) -> bool {
    isa::decode(CASP, features).is_some()
}

/// What a guest reads of `cfg`: its ID registers, and the hardware
/// capabilities they stand for.
///
/// `ID_AA64ISAR0_EL1.Atomic` says FEAT_LSE, and FEAT_LSE has `CASP`. A core
/// with the rest of it and no `CASP` is told of as one without: a program
/// that asks (`HWCAP_ATOMICS`: libgcc's outline atomics, libatomic's 16-byte
/// compare-and-swap) then uses the exclusives, where told otherwise it would
/// reach an instruction the core doesn't have. One built for Armv8.1 that
/// doesn't ask runs its other LSE instructions all the same.
fn told(cfg: &Config) -> CpuFeatures {
    let mut isar0 = cfg.id_aa64isar0();
    if !lse_is_whole(cfg.features) {
        isar0 &= !(0xf << 20);
    }
    CpuFeatures {
        id_aa64isar1: cfg.id_aa64isar1(),
        ..CpuFeatures::new(cfg.midr, cfg.id_aa64pfr0(), isar0)
    }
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
    /// Where an AArch32 core finds the address space of the pool it runs on.
    pools: Arc<aarch32::Pools>,
    /// Pointer authentication is on, with these keys ([`Vcpu::set_pauth`]).
    pauth: Option<PauthKeys>,
    /// What this core, its forks and its AArch32 core run on.
    engine: Engine,
    /// This core's number, and what its translating engine's blocks were
    /// last dropped for ([`code_of`]).
    id: u64,
    code: (u64, u64),
}

impl std::fmt::Debug for RsemuVcpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RsemuVcpu")
            .field("pc", &format_args!("{:#x}", self.cpu.pc()))
            .finish_non_exhaustive()
    }
}

impl RsemuVcpu {
    fn new(entry: u64, stack: u64, engine: Engine) -> Self {
        let cpu = core(engine);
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
            pools: Arc::default(),
            pauth: None,
            engine,
            id: core_id(),
            code: (0, 0),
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
        if self.engine != Engine::Interp {
            let code = code_of(mem, self.id);
            if code != self.code {
                self.code = code;
                drop_translations(&self.cpu);
            }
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
            // An authentication that failed (FEAT_FPAC): the syndrome says
            // which key, bit 1 a data key and bit 0 a B key.
            ec::PAC_FAIL => Exit::PacFail {
                pc,
                key: match iss & 3 {
                    0 => PacKey::Ia,
                    1 => PacKey::Ib,
                    2 => PacKey::Da,
                    _ => PacKey::Db,
                },
            },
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
        if !a.bind(&phys)? {
            // Moved to another pool: a core attached to that one's space.
            let moved = a.copy();
            moved.bind(&phys)?;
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

    /// The core signs and authenticates with `keys` from here on. An
    /// AArch32 task has no pointer authentication.
    ///
    /// The pointers the kernel makes for the task are signed with this
    /// core's algorithm ([`pac_sign`], which [`crate::vcpu::pac_sign`]
    /// calls for [`PacCpu::Rsemu`]), on any host.
    fn set_pauth(&mut self, keys: Option<PauthKeys>) -> bool {
        if keys.is_some() && self.a32.is_some() {
            return false;
        }
        load_pauth(&self.cpu, keys);
        self.pauth = keys;
        // `load_pauth` wrote the system registers, which drops the TLB.
        true
    }

    fn pac_cpu(&self) -> Option<PacCpu> {
        self.a32.is_none().then_some(PacCpu::Rsemu)
    }

    fn pauth_keys(&self) -> Option<PauthKeys> {
        self.pauth
    }

    fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
        let cpu = core(self.engine);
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
        // A forked task keeps its keys.
        load_pauth(&cpu, self.pauth);
        cpu.set_pc(self.cpu.pc());
        let a32 = match &self.a32 {
            Some(a) => {
                let child = a.copy();
                if let Some(phys) = a.phys() {
                    child.bind(phys)?;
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
            pools: Arc::clone(&self.pools),
            pauth: self.pauth,
            engine: self.engine,
            // A new core has translated nothing.
            id: core_id(),
            code: (0, 0),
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
        // A new image starts without pointer authentication.
        self.pauth = None;
        load_pauth(&self.cpu, None);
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
        let a = self
            .a32
            .take()
            .unwrap_or_else(|| Box::new(aarch32::A32::new(Arc::clone(&self.pools), self.engine)));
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
    fn id_register_reads_match_the_guest_model() {
        // mrs x3, midr_el1; svc #0
        let (mut mem, mut vcpu) = guest(&[0xD538_0003, SVC]);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        let key = (0xD538_0003u32 >> 5) & 0xFFFF;
        assert_eq!(Some(vcpu.reg(3)), features().el0_id_register(key));
    }

    /// rsemu's part is the baseline aarch64 CPU model (`NIXVM_CPU=baseline`):
    /// a snapshot of a guest told of it restores here.
    #[test]
    fn the_core_supports_the_baseline() {
        assert_eq!(
            crate::vcpu::features::aarch64_missing(&CpuFeatures::BASELINE, &features()),
            Vec::<String>::new()
        );
    }

    /// `DC ZVA` zeroes the 64-byte block an address is in, at EL0
    /// (`SCTLR_EL1.DZE`), and `DCZID_EL0` says so: block size 4 (16 words),
    /// not prohibited. What glibc's `memset` asks before it uses the
    /// instruction, and what Apple's `bzero` assumes (its commpage and
    /// `hw.cachelinesize` say 64).
    #[test]
    fn dc_zva_zeroes_the_block_dczid_names() {
        // mrs x3, dczid_el0; movz x1, #DATA>>16, lsl #16; add x1, x1, #72;
        // dc zva, x1; svc #0
        let code = [0xD53B_00E3, 0xD2A0_0041, 0x9101_2021, 0xD50B_7421, SVC];
        let (mut mem, mut vcpu) = guest(&code);
        mem.write_init(DATA, &[0xAA; 256]).unwrap();
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!(vcpu.reg(3), 4, "DCZID_EL0: 64-byte blocks, DZP clear");
        let mut block = [0u8; 256];
        mem.read(DATA, &mut block).unwrap();
        assert!(block[..64].iter().all(|&b| b == 0xAA), "below the block");
        assert!(block[64..128].iter().all(|&b| b == 0), "the block");
        assert!(block[128..].iter().all(|&b| b == 0xAA), "above the block");
        // It is a store: a read-only page faults as one, on the instruction.
        let (mut mem, mut vcpu) = guest(&code);
        mem.write_init(DATA, &[0xAA; 256]).unwrap();
        mem.protect(DATA, PAGE_SIZE, Prot::READ).unwrap();
        assert_eq!(
            run(&mut *vcpu, &mut mem),
            Exit::MemFault {
                addr: DATA + 64,
                write: true
            }
        );
        assert_eq!(vcpu.pc(), CODE + 12, "left on the dc zva");
        assert_eq!(mem.read_u64(DATA + 64).unwrap(), 0xAAAA_AAAA_AAAA_AAAA);
    }

    /// The core has FEAT_LSE but for the `CASP` family (rsemu-cpu-arm
    /// 0.4.17), so a guest isn't told of LSE: no `Atomic` in the
    /// `ID_AA64ISAR0_EL1` it reads, no `atomics` hwcap. The single-register
    /// forms run all the same.
    ///
    /// When this fails the core has `CASP`, and guests are told of LSE again
    /// without anything else changing here. Then: give
    /// `CpuFeatures::BASELINE` its `Atomic` back (features.rs), un-ignore the
    /// software-CPU tests of tests/darwin/arm64e.rs that name `CASP`, and
    /// drop the rows in docs/rsemu-parity.md and docs/darwin.md.
    #[test]
    fn a_core_without_casp_is_not_told_of_as_one_with_lse() {
        // movz x27, #DATA>>16, lsl #16; casp x0, x1, x2, x3, [x27]; svc #0
        let (mut mem, mut vcpu) = guest(&[0xD2A0_005B, CASP, SVC]);
        assert_eq!(
            run(&mut *vcpu, &mut mem),
            Exit::IllegalInstruction { pc: CODE + 4 },
            "rsemu's AArch64 core has CASP now: see this test's comment"
        );
        assert!(!lse_is_whole(part().features));
        let cpu = told(&part());
        assert_eq!(part().id_aa64isar0() >> 20 & 0xf, 2, "the core says LSE");
        assert_eq!(cpu.id_aa64isar0 >> 20 & 0xf, 0, "the guest isn't told");
        assert_eq!(cpu.hwcaps().0 >> 8 & 1, 0, "no HWCAP_ATOMICS");
        // CRC32 beside it is untouched.
        assert_eq!(cpu.id_aa64isar0 >> 16 & 0xf, 1);
        // mrs x3, id_aa64isar0_el1; svc #0
        let (mut mem, mut vcpu) = guest(&[0xD538_0603, SVC]);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!(vcpu.reg(3) >> 20 & 0xf, 0);
        // movz x1, #DATA>>16, lsl #16; movz x0, #5; ldadd x0, x2, [x1];
        // ldadd x0, x2, [x1]; svc #0
        let (mut mem, mut vcpu) = guest(&[0xD2A0_0041, 0xD280_00A0, 0xF820_0022, 0xF820_0022, SVC]);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!(vcpu.reg(2), 5, "the second ldadd read what the first added");
        assert_eq!(mem.read_u64(DATA).unwrap(), 10);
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

    #[test]
    fn the_advertised_cpu_is_the_cores() {
        // mrs x3, id_aa64isar0_el1; mrs x4, id_aa64pfr0_el1; mrs x5, id_aa64isar1_el1
        let (mut mem, mut vcpu) = guest(&[0xD538_0603, 0xD538_0404, 0xD538_0625, SVC]);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        let model = RsemuBackend::new(Arch::Aarch64).unwrap().cpu_features();
        assert_eq!(vcpu.reg(3), model.id_aa64isar0);
        assert_eq!(vcpu.reg(4), model.id_aa64pfr0);
        assert_eq!(vcpu.reg(5), model.id_aa64isar1);
        if model != CpuFeatures::BASELINE {
            // The core's, but for `Atomic` while it has no `CASP`.
            let atomic = if lse_is_whole(part().features) {
                0
            } else {
                0xf << 20
            };
            assert_eq!(model.id_aa64isar0, part().id_aa64isar0() & !atomic);
            assert_eq!(model.id_aa64isar1, part().id_aa64isar1());
            let (hwcap, _) = model.hwcaps();
            // paca and pacg among them: a program told of them gets keys.
            for bit in [3, 4, 5, 6, 9, 10, 17, 20, 21, 30, 31] {
                assert_ne!(hwcap & (1 << bit), 0, "hwcap bit {bit}");
            }
        }
    }

    /// Linux's way with the keys ([`PauthKeys::code_tags`],
    /// [`PauthKeys::disabled`]): a code is bits 54 to 48 of any pointer, the
    /// top byte a tag that stays; a key turned off leaves pointers as they
    /// are, in the core and in the kernel's signer alike; a fork keeps both
    /// settings.
    #[test]
    fn linux_keys_keep_the_tag_and_turn_off_one_by_one() {
        use crate::vcpu::pac_sign as kernel_sign;
        // pacia x4, x1; pacib x5, x1; pacda x6, x1; pacdb x7, x1; mov x9, x4;
        // autia x9, x1; svc #0
        let code = [
            0xDAC1_0024,
            0xDAC1_0425,
            0xDAC1_0826,
            0xDAC1_0C27,
            0xAA04_03E9,
            0xDAC1_1029,
            SVC,
        ];
        let linux = PauthKeys {
            ia: 0x0123_4567_89ab_cdef_0f1e_2d3c_4b5a_6978,
            ib: 0x1111_2222_3333_4444_5555_6666_7777_8888,
            da: 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000,
            db: 0xfedc_ba98_7654_3210_0011_2233_4455_6677,
            ga: 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100,
            code_tags: true,
            ..PauthKeys::default()
        };
        let darwin = PauthKeys {
            code_tags: false,
            ..linux
        };
        let keys = [PacKey::Ia, PacKey::Ib, PacKey::Da, PacKey::Db];
        // The code's bits, and the address's and the tag's.
        const CODE_BITS: u64 = 0x007f_0000_0000_0000;
        const REST: u64 = !CODE_BITS;
        let (mut mem, mut vcpu) = guest(&code);
        let cpu = vcpu.pac_cpu().unwrap();
        let ptrs = [0x0000_7fff_1234_5678_u64, 0xab00_0000_0002_0000];
        for disabled in [0u8, 1 << PacKey::Da as u8, 0b1011] {
            let want = PauthKeys { disabled, ..linux };
            assert!(vcpu.set_pauth(Some(want)));
            assert_eq!(vcpu.pauth_keys(), Some(want));
            let mut signed = false;
            for ptr in ptrs {
                vcpu.set_pc(CODE);
                for r in 4..8 {
                    vcpu.set_reg(r, ptr);
                }
                vcpu.set_reg(1, 0x1234);
                assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
                for (k, key) in keys.into_iter().enumerate() {
                    let got = vcpu.reg(4 + k);
                    let on = disabled & (1 << k) == 0;
                    assert_eq!(want.enabled(key), on);
                    assert_eq!(got & REST, ptr, "{key:?}: only bits 54 to 48 change");
                    if !on {
                        assert_eq!(got, ptr, "{key:?} is off");
                    }
                    signed |= got != ptr;
                    let kernel = kernel_sign(cpu, want, key, &[(ptr, 0x1234)]).unwrap()[0];
                    assert_eq!(kernel, got, "{key:?}: the kernel signs as the core");
                    // XNU's setting puts an instruction pointer's code in
                    // its top byte too: another pointer (of an untagged
                    // one; a data pointer's is the same either way).
                    let other = kernel_sign(cpu, darwin, key, &[(ptrs[0], 0x1234)]).unwrap()[0];
                    let here = kernel_sign(cpu, want, key, &[(ptrs[0], 0x1234)]).unwrap()[0];
                    if on {
                        assert_eq!(other & REST & !(0xff << 56), ptrs[0], "{key:?}");
                        assert_eq!(other & CODE_BITS, here & CODE_BITS, "{key:?}");
                        assert_eq!(other >> 56 != 0, k < 2, "{key:?}: {other:#x}");
                    }
                }
                // What IA signed (or left alone) authenticates.
                assert_eq!(vcpu.reg(9), ptr);
                vcpu.set_syscall_ret(0);
            }
            assert_eq!(signed, disabled != 0b1111, "some key signs");
            let child = vcpu.fork().unwrap();
            assert_eq!(child.pauth_keys(), Some(want));
        }
        // The generic key has no switch.
        let off = PauthKeys {
            disabled: 0b1111,
            ..linux
        };
        assert!(off.enabled(PacKey::Ga));
        assert_ne!(kernel_sign(cpu, off, PacKey::Ga, &[(1, 2)]).unwrap()[0], 0);
        assert!(!off.enabled(PacKey::Ib));
    }

    /// A guest told of the core's pointer authentication can't go on where
    /// there is none, or where the algorithm is another: a snapshot records
    /// the features its guest could see, and a restore compares them with
    /// the restoring CPU's (`features::aarch64_missing`).
    #[test]
    fn a_guest_told_of_pointer_authentication_is_refused_where_there_is_none() {
        use crate::vcpu::features::aarch64_missing;
        let told = super::told(&part());
        assert_eq!(told, features());
        let (hwcap, _) = told.hwcaps();
        assert_eq!(hwcap >> 30 & 0b11, 0b11, "paca and pacg");
        assert_eq!(told.id_aa64isar1 >> 4 & 0xf, u64::from(pauth_level()));
        // The same CPU without (a kernel booted with `arm64.nopauth`).
        let mut cfg = part();
        cfg.features.pauth = false;
        let hidden = super::told(&cfg);
        assert_eq!(hidden.hwcaps().0 >> 30 & 0b11, 0);
        // One that authenticates with an algorithm of its own (`API`,
        // `GPI`: Apple's cores), whose codes aren't this core's.
        let other = CpuFeatures {
            id_aa64isar1: hidden.id_aa64isar1 | 5 << 8 | 1 << 28,
            ..hidden
        };
        assert_eq!(
            aarch64_missing(&told, &other),
            aarch64_missing(&told, &hidden)
        );
        // The portable model has none either.
        let portable = aarch64_missing(&told, &CpuFeatures::BASELINE);
        assert!(portable.iter().any(|f| f.contains("ID_AA64ISAR1_EL1.APA")));
        assert_eq!(CpuFeatures::BASELINE.hwcaps().0 >> 30 & 0b11, 0);
        let missing = aarch64_missing(&told, &hidden);
        for field in ["ID_AA64ISAR1_EL1.APA", "ID_AA64ISAR1_EL1.GPA"] {
            assert!(
                missing.iter().any(|m| m.starts_with(field)),
                "{field} in {missing:?}"
            );
        }
        assert_eq!(missing.len(), 2, "{missing:?}");
        // The other way, nothing is missing.
        assert_eq!(aarch64_missing(&hidden, &told), Vec::<String>::new());
    }

    /// With keys, the core's `PAC*` and `AUT*` sign and authenticate, and
    /// [`pac_sign`] computes what they do; a fork keeps the keys, a new image
    /// starts without them, and without them the instructions leave pointers
    /// alone.
    #[test]
    fn pointer_authentication_signs_with_the_keys_given() {
        // mov x9, x0; pacia x0, x1; mov x4, x0; autia x4, x1; pacdb x2, x3;
        // svc #0; autia x0, x3 (the wrong modifier); svc #0
        let code = [
            0xAA00_03E9,
            0xDAC1_0020,
            0xAA00_03E4,
            0xDAC1_1024,
            0xDAC1_0C62,
            SVC,
            0xDAC1_1060,
            SVC,
        ];
        let keys = PauthKeys {
            ia: 0x0123_4567_89ab_cdef_0f1e_2d3c_4b5a_6978,
            ib: 0x1111_2222_3333_4444_5555_6666_7777_8888,
            da: 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000,
            db: 0xfedc_ba98_7654_3210_0011_2233_4455_6677,
            ga: 7,
            ..PauthKeys::default()
        };
        let (ptr, data) = (0x0000_7fff_1234_5678u64, 0x0000_0001_0002_0000u64);
        let (m1, m2) = (0xdead_beef_u64, 0x1234_u64);
        let start = |vcpu: &mut dyn Vcpu| {
            vcpu.set_pc(CODE);
            for (r, v) in [(0, ptr), (1, m1), (2, data), (3, m2)] {
                vcpu.set_reg(r, v);
            }
        };
        let (mut mem, mut vcpu) = guest(&code);
        assert!(vcpu.set_pauth(Some(keys)));
        assert_eq!(vcpu.pauth_keys(), Some(keys));
        start(&mut *vcpu);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        let signed = pac_sign(keys, PacKey::Ia, &[(ptr, m1)])[0];
        assert_ne!(signed, ptr);
        assert_eq!(
            signed & 0x0000_ffff_ffff_ffff,
            ptr,
            "the code is in the top bits"
        );
        assert_eq!(vcpu.reg(0), signed, "pacia");
        assert_eq!(vcpu.reg(4), ptr, "autia gives the pointer back");
        assert_eq!(vcpu.reg(2), pac_sign(keys, PacKey::Db, &[(data, m2)])[0]);
        assert_ne!(vcpu.reg(2), data, "pacdb");
        assert_eq!(vcpu.reg(2) >> 56, 0, "a data pointer's top byte is its tag");

        // A forked task signs with the same keys.
        let mut child = vcpu.fork().unwrap();
        let mut child_mem = mem.fork();
        assert_eq!(child.pauth_keys(), Some(keys));
        start(&mut *child);
        assert_eq!(run(&mut *child, &mut child_mem), Exit::Syscall);
        assert_eq!(child.reg(0), signed);

        // An authentication that fails is an exception (FEAT_FPAC).
        vcpu.set_syscall_ret(0);
        vcpu.set_reg(0, signed);
        assert_eq!(
            run(&mut *vcpu, &mut mem),
            Exit::PacFail {
                pc: CODE + 24,
                key: PacKey::Ia
            }
        );

        // Return addresses only: the B instruction key signs, the others
        // leave pointers as they are.
        let rop = PauthKeys {
            rop_only: true,
            ..keys
        };
        assert!(vcpu.set_pauth(Some(rop)));
        start(&mut *vcpu);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!((vcpu.reg(0), vcpu.reg(2)), (ptr, data));
        assert_eq!(pac_sign(rop, PacKey::Ia, &[(ptr, m1)]), [ptr]);
        assert_ne!(pac_sign(rop, PacKey::Ib, &[(ptr, m1)]), [ptr]);

        // A new image has no keys.
        vcpu.reset(CODE, STACK);
        assert_eq!(vcpu.pauth_keys(), None);
        start(&mut *vcpu);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!((vcpu.reg(0), vcpu.reg(2)), (ptr, data));
    }

    /// The kernel's signer ([`crate::vcpu::pac_sign`], for the CPU the vcpu
    /// says it is) and the core's own instructions agree, for each of the
    /// five keys, with a modifier and without: what the core signs is what
    /// the kernel signs, what the kernel signed the core authenticates — as
    /// a value (`AUT*`), a branch target (`BLRAAZ`), a return address
    /// (`RETAB`) and a load address (`LDRAA`) — and a pointer signed for
    /// another modifier fails, naming its key.
    #[test]
    fn the_kernels_signer_and_the_cores_instructions_agree() {
        use crate::vcpu::pac_sign as kernel_sign;
        // `PAC* Xd, Xn`, `AUT* Xd, Xn`, `PAC*Z* Xd`, `AUT*Z* Xd`: IA, IB,
        // DA, DB.
        const PAC: [u32; 4] = [0xDAC1_0000, 0xDAC1_0400, 0xDAC1_0800, 0xDAC1_0C00];
        const AUT: [u32; 4] = [0xDAC1_1000, 0xDAC1_1400, 0xDAC1_1800, 0xDAC1_1C00];
        const PACZ: [u32; 4] = [0xDAC1_23E0, 0xDAC1_27E0, 0xDAC1_2BE0, 0xDAC1_2FE0];
        const AUTZ: [u32; 4] = [0xDAC1_33E0, 0xDAC1_37E0, 0xDAC1_3BE0, 0xDAC1_3FE0];
        let mov = |d: u32, m: u32| 0xAA00_03E0 | m << 16 | d;
        let keys = PauthKeys {
            ia: 0x0123_4567_89ab_cdef_0f1e_2d3c_4b5a_6978,
            ib: 0x1111_2222_3333_4444_5555_6666_7777_8888,
            da: 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000,
            db: 0xfedc_ba98_7654_3210_0011_2233_4455_6677,
            ga: 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100,
            ..PauthKeys::default()
        };
        let sign = |cpu, keys, key, ptr, modifier| {
            kernel_sign(cpu, keys, key, &[(ptr, modifier)]).unwrap()[0]
        };
        let address_keys = [PacKey::Ia, PacKey::Ib, PacKey::Da, PacKey::Db];
        for (k, key) in address_keys.into_iter().enumerate() {
            let code = [
                mov(4, 0),
                PAC[k] | 1 << 5 | 4, // pac* x4, x1
                mov(5, 0),
                PACZ[k] | 5, // pac*z* x5
                mov(6, 2),
                AUT[k] | 1 << 5 | 6, // aut* x6, x1
                mov(7, 3),
                AUTZ[k] | 7, // aut*z* x7
                SVC,
                AUT[k] | 1 << 5 | 3, // aut* x3, x1: signed for no modifier
                SVC,
            ];
            let (mut mem, mut vcpu) = guest(&code);
            assert!(vcpu.set_pauth(Some(keys)));
            let cpu = vcpu.pac_cpu().expect("the AArch64 core authenticates");
            assert_eq!(cpu, PacCpu::Rsemu);
            let data = matches!(key, PacKey::Da | PacKey::Db);
            let mut cases = vec![
                (0x0000_7fff_1234_5678_u64, 0xdead_beef_0bad_f00d_u64),
                (0x0000_0001_8000_4000, 1),
                (0x0000_0000_0001_0000, u64::MAX),
            ];
            if data {
                // A data pointer's top byte is a tag: it stays (an
                // instruction pointer's is part of its code).
                cases.push((0xab00_0000_0002_0000, 0x77));
            }
            for (ptr, modifier) in cases {
                let with = sign(cpu, keys, key, ptr, modifier);
                let without = sign(cpu, keys, key, ptr, 0);
                assert_ne!(with, ptr, "{key:?}: signed");
                assert_ne!(with, without, "{key:?}: the modifier counts");
                if data {
                    assert_eq!(with >> 56, ptr >> 56, "{key:?}: the tag");
                }
                assert_eq!(with & 0x0000_ffff_ffff_ffff, ptr & 0x0000_ffff_ffff_ffff);
                vcpu.set_pc(CODE);
                for (r, v) in [(0, ptr), (1, modifier), (2, with), (3, without)] {
                    vcpu.set_reg(r, v);
                }
                assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
                assert_eq!(vcpu.reg(4), with, "{key:?}: the core signs as the kernel");
                assert_eq!(vcpu.reg(5), without, "{key:?}: with no modifier too");
                assert_eq!(vcpu.reg(6), ptr, "{key:?}: the kernel's is authentic");
                assert_eq!(vcpu.reg(7), ptr, "{key:?}: with no modifier too");
                // (The syscall's result goes in x0; x3 is as it was.)
                vcpu.set_syscall_ret(0);
                assert_eq!(
                    run(&mut *vcpu, &mut mem),
                    Exit::PacFail { pc: CODE + 36, key },
                    "{key:?}: another modifier's signature fails"
                );
            }
            // Return addresses only: the kernel leaves alone what the core
            // leaves alone.
            let rop = PauthKeys {
                rop_only: true,
                ..keys
            };
            assert!(vcpu.set_pauth(Some(rop)));
            let (ptr, modifier) = (0x0000_7fff_1234_5678_u64, 5);
            let with = sign(cpu, rop, key, ptr, modifier);
            let without = sign(cpu, rop, key, ptr, 0);
            assert_eq!(with != ptr, key == PacKey::Ib, "{key:?} under rop_only");
            vcpu.set_pc(CODE);
            for (r, v) in [(0, ptr), (1, modifier), (2, with), (3, without)] {
                vcpu.set_reg(r, v);
            }
            assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
            assert_eq!((vcpu.reg(4), vcpu.reg(5)), (with, without), "{key:?}");
            assert_eq!((vcpu.reg(6), vcpu.reg(7)), (ptr, ptr), "{key:?}");
        }

        // The generic key: `PACGA`'s code is the kernel's.
        // pacga x4, x0, x1; pacga x5, x0, x2; svc #0
        let (mut mem, mut vcpu) = guest(&[0x9AC1_3004, 0x9AC2_3005, SVC]);
        assert!(vcpu.set_pauth(Some(keys)));
        let cpu = vcpu.pac_cpu().unwrap();
        for (value, modifier) in [(0x0123_4567_89ab_cdef_u64, 0x42_u64), (u64::MAX, 1 << 63)] {
            let with = sign(cpu, keys, PacKey::Ga, value, modifier);
            let without = sign(cpu, keys, PacKey::Ga, value, 0);
            assert_eq!(with & 0xffff_ffff, 0, "the code is the upper half");
            assert_ne!(with, 0);
            assert_ne!(with, without);
            vcpu.set_pc(CODE);
            for (r, v) in [(0, value), (1, modifier), (2, 0)] {
                vcpu.set_reg(r, v);
            }
            assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
            assert_eq!((vcpu.reg(4), vcpu.reg(5)), (with, without), "pacga");
            // No enable bit turns the generic key off.
            let rop = PauthKeys {
                rop_only: true,
                ..keys
            };
            assert_eq!(sign(cpu, rop, PacKey::Ga, value, modifier), with);
        }

        // What the kernel signed, as the combined instructions take it: a
        // call through a signed pointer, a return to a signed address, a
        // load through a signed data pointer.
        let code = [
            0xD63F_085F, // blraaz x2
            0xF820_0484, // ldraa x4, [x4]
            SVC,
            mov(9, 30),
            mov(30, 3),
            0xD65F_0FFF, // retab
        ];
        let (mut mem, mut vcpu) = guest(&code);
        assert!(vcpu.set_pauth(Some(keys)));
        mem.write(DATA, &0x1122_3344_5566_7788_u64.to_le_bytes())
            .unwrap();
        let target = sign(cpu, keys, PacKey::Ia, CODE + 12, 0);
        let back = sign(cpu, keys, PacKey::Ib, CODE + 4, STACK);
        let data = sign(cpu, keys, PacKey::Da, DATA, 0);
        for (r, v) in [(2, target), (3, back), (4, data)] {
            vcpu.set_reg(r, v);
        }
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
        assert_eq!(vcpu.reg(9), CODE + 4, "blraaz went to the signed target");
        assert_eq!(vcpu.reg(4), 0x1122_3344_5566_7788, "ldraa");
        assert_eq!(vcpu.pc(), CODE + 8, "retab came back");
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
