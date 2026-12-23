//! Execution backends: run guest code until it needs the kernel.
//!
//! nixvm never emulates devices or interrupts. Each backend runs guest
//! instructions at the lowest privilege it can (EL0/ring 3) and hands control
//! back the moment the guest makes a syscall (or faults). The kernel services
//! the request, writes the return value into guest registers, and calls
//! [`Vcpu::run`] again.
//!
//! Three backends implement one [`Vcpu`] trait:
//!
//! * **hvf** — Hypervisor.framework, macOS/arm64. (Phase 1)
//! * **kvm** — KVM, Linux/x86-64.
//! * **rsemu** — software execution for ARM and x86 guests on every host.
//!
//! The kernel is written against the trait and never names a concrete backend;
//! [`select`] picks the best available one for the host + guest arch.

use crate::abi::Arch;

pub(crate) mod ctrl;
pub mod features;
pub mod filemap;
pub mod kuser32;
pub mod mem;
mod pagelocks;
pub(crate) mod pagetable;
mod pagevec;
pub(crate) mod phys;
pub(crate) mod region;
pub(crate) mod vdso;
pub(crate) mod vdso32;

pub use features::CpuFeatures;
pub use mem::{FileFault, GuestMemory, MemError, Prot};
pub use pagetable::PtFormat;

/// The wall-clock preemption quantum shared by every backend.
///
/// Syscall-count preemption (the scheduler's `slice_cap`) has a hole: a
/// compute-bound guest thread that issues *no* syscalls — a JIT'd hot loop, a
/// GC sweep, a crypto kernel — never hands control back, so it monopolizes its
/// CPU for the whole run. The time quantum closes that hole: after roughly this
/// long, a running vcpu's [`Vcpu::run`] returns [`Exit::Interrupted`] even mid
/// computation, and the scheduler resumes the (still-runnable) task on its next
/// turn. The interpreter polls the wall clock in its instruction loop; the KVM
/// backend arms a per-thread timer whose signal breaks `KVM_RUN` out.
///
/// Configured once by `NIXVM_QUANTUM_MS` (default 10 ms); `0` disables
/// time-based preemption, leaving only the syscall-count cap. Read and cached on
/// first use.
#[must_use]
pub(crate) fn preempt_quantum() -> Option<std::time::Duration> {
    // wasm32-unknown-unknown has no monotonic clock: `Instant::now()` panics
    // ("time not implemented on this platform"). Time-based preemption is a
    // scheduling nicety, not a correctness requirement — the per-run `MAX_STEPS`
    // budget still bounds a compute-bound slice — so disable it there rather
    // than crash the browser demo the first time the x86 interpreter runs.
    #[cfg(target_arch = "wasm32")]
    {
        return None;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::OnceLock;
        static Q: OnceLock<Option<std::time::Duration>> = OnceLock::new();
        *Q.get_or_init(|| {
            let ms = crate::env::var("NIXVM_QUANTUM_MS")
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(10);
            (ms > 0).then(|| std::time::Duration::from_millis(ms))
        })
    }
}

thread_local! {
    /// When this thread's embedder wants control back (monotonic ns; 0 = no
    /// deadline). Set by [`crate::kernel::Kernel::pump_for`] so a single-
    /// threaded embedder (the browser tab) gets its event loop back while the
    /// guest is still computing.
    static YIELD_AT_NS: std::cell::Cell<u128> = const { std::cell::Cell::new(0) };
}

/// Ask this thread's running vcpu to hand control back once the monotonic
/// clock passes `at` (`None` clears it).
pub(crate) fn set_yield_deadline(at: Option<std::time::Duration>) {
    YIELD_AT_NS.with(|c| c.set(at.map_or(0, |d| d.as_nanos().max(1))));
}

/// Whether this thread's yield deadline (if any) has passed. Interpreters
/// poll it every few thousand instructions and return [`Exit::Interrupted`].
pub(crate) fn yield_due() -> bool {
    let at = YIELD_AT_NS.with(std::cell::Cell::get);
    at != 0 && crate::clock::now_monotonic().as_nanos() >= at
}

/// Size of the x86-64 `XSAVE` area [`Vcpu::simd_state`] uses (x87, SSE and
/// AVX components, standard format: `CPUID.(EAX=0xD,ECX=0).EBX`).
pub const X86_XSAVE_SIZE: usize = 0x340;

/// Why [`Vcpu::run`] returned control to the kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    /// The guest executed a syscall instruction (`svc #0` / `syscall`). Read the
    /// number/args via the `syscall_*` accessors, service it, write the result
    /// with [`Vcpu::set_syscall_ret`], then run again.
    Syscall,
    /// The guest hit an unmapped/forbidden address.
    MemFault { addr: u64, write: bool },
    /// The guest executed an illegal/undefined instruction.
    IllegalInstruction { pc: u64 },
    /// The guest executed a software breakpoint: arm64 `BRK #imm` (`code` =
    /// the 16-bit immediate) or x86 `int3` (`code` = 0). Linux answers with
    /// `SIGTRAP` (`TRAP_BRKPT` on arm64, `SI_KERNEL` on x86-64) and leaves
    /// the pc on the arm64 `BRK` (after the x86 `int3`).
    Breakpoint { pc: u64, code: u64 },
    /// An alignment fault: a misaligned SP-based access or PC (arm64's SP/PC
    /// alignment checks), or an atomic/ordered access crossing its
    /// single-copy-atomicity granule. Linux answers with `SIGBUS`
    /// (`BUS_ADRALN`, `si_addr` = `addr`), not `SIGSEGV`.
    Misaligned { addr: u64, write: bool },
    /// An arithmetic exception at the instruction at `pc` — x86 `#DE`
    /// (`vector` 0), x87 `#MF` (16), SIMD `#XM` (19) — that Linux delivers as
    /// `SIGFPE` with `si_code` = `code` (`FPE_INTDIV`, `FPE_FLTDIV`, …, as the
    /// backend derived it from the unmasked status/`MXCSR` bits).
    ArithmeticFault { pc: u64, code: u64, vector: u64 },
    /// x86 `#GP` (a privileged instruction at CPL 3, a misaligned `MOVAPS`,
    /// reserved `MXCSR` bits, …) at `pc`: Linux's `SIGSEGV` with `SI_KERNEL`
    /// and no address.
    ProtectionFault { pc: u64 },
    /// A debug trap (`#DB` on x86, a software-step or watchpoint exception
    /// on arm64), with the task stopped at `pc`, where it resumes: a single
    /// step armed by [`Vcpu::set_single_step`] completed (`dr6` has bit 14,
    /// `BS`), or a hardware breakpoint/watchpoint armed by
    /// [`Vcpu::set_debug_regs`] matched (`dr6` bits 0-3, which slots). Linux
    /// answers with `SIGTRAP` — `TRAP_TRACE` for a step, `TRAP_HWBKPT` for a
    /// match.
    DebugTrap { pc: u64, dr6: u64 },
    /// A pointer failed its authentication at the instruction at `pc`, which
    /// used `key`: arm64's PAC Fail exception (FEAT_FPAC; a CPU without it
    /// leaves a pointer no access succeeds through instead, a
    /// [`Exit::MemFault`] later). Linux answers with `SIGILL`
    /// (`ILL_ILLOPN`, `si_addr` = `pc`), XNU with `EXC_BAD_ACCESS`
    /// (`EXC_ARM_PAC_FAIL`), a `SIGBUS`.
    PacFail { pc: u64, key: PacKey },
    /// The host asked the vcpu to stop (another thread wants to run, or a
    /// deadline/signal fired). The kernel decides what to do next.
    Interrupted,
    /// The guest halted the whole machine (shouldn't happen for a userspace
    /// guest; treated as a fault).
    Halt,
}

/// Backend-level failure (never a guest-visible errno — those don't surface here).
#[derive(Debug)]
pub enum VcpuError {
    /// No backend supports this host/guest combination.
    Unsupported {
        host: &'static str,
        guest: Arch,
    },
    /// The hypervisor rejected an operation.
    Backend(String),
    Mem(MemError),
    /// Not a failure: the run was stopped, before PID 1 exited, by a
    /// snapshot request that asked for it (the machine goes on in the
    /// snapshot; see [`crate::kernel::SnapshotHandle::request`]).
    Stopped,
}

impl core::fmt::Display for VcpuError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Unsupported { host, guest } => {
                write!(
                    f,
                    "no vcpu backend for host {host} + guest {}",
                    guest.as_str()
                )
            }
            Self::Backend(m) => write!(f, "vcpu backend error: {m}"),
            Self::Mem(e) => write!(f, "guest memory error: {e:?}"),
            Self::Stopped => write!(f, "the run was stopped for a snapshot"),
        }
    }
}

impl std::error::Error for VcpuError {}

impl From<MemError> for VcpuError {
    fn from(e: MemError) -> Self {
        Self::Mem(e)
    }
}

/// vDSO clock calibration produced by [`Vcpu::vdso_calibration`] and written to
/// the guest's vvar page by `ctrl::write_vvar`. The guest's
/// `__vdso_clock_gettime` computes `base_*_ns + ((rdtsc() - base_tsc) * mult) >>
/// shift`.
#[derive(Clone, Copy, Debug)]
pub struct VdsoCal {
    pub mult: u64,
    pub shift: u64,
    pub base_tsc: u64,
    pub base_mono_ns: u64,
    pub base_wall_ns: u64,
}

/// The five arm64 pointer-authentication keys (`APIAKey`, `APIBKey`,
/// `APDAKey`, `APDBKey`, `APGAKey`, each `Hi << 64 | Lo`) a task's EL0 code
/// signs and authenticates with (see [`Vcpu::set_pauth`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PauthKeys {
    pub ia: u128,
    pub ib: u128,
    pub da: u128,
    pub db: u128,
    pub ga: u128,
    /// Only the instruction B key is in use (return addresses: `PACIBSP`,
    /// `RETAB`): the others' instructions leave pointers as they are. XNU
    /// runs an arm64 (not arm64e) process so, its arm64e `dyld` and shared
    /// cache signing return addresses and nothing else.
    pub rop_only: bool,
    /// Address keys turned off, a bit per [`PacKey`] (`1 << PacKey::Da as
    /// u8`): their instructions leave pointers as they are too. Linux's
    /// `PR_PAC_SET_ENABLED_KEYS`.
    pub disabled: u8,
    /// An instruction address's top byte is a tag the CPU ignores, as a
    /// data address's is (`TBI0` without `TBID0`): Linux's setting, under
    /// which every pointer's code is the bits between its address and its
    /// tag. Clear, XNU's: that byte is part of an instruction pointer's
    /// code.
    pub code_tags: bool,
}

impl PauthKeys {
    /// Whether `key`'s instructions sign and authenticate with these (the
    /// generic key's always do: no enable bit turns `PACGA` off).
    #[must_use]
    pub fn enabled(&self, key: PacKey) -> bool {
        match key {
            PacKey::Ga => true,
            _ => !(self.rop_only && key != PacKey::Ib) && self.disabled & (1 << key as u8) == 0,
        }
    }
}

/// Which pointer-authentication key a pointer is signed with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PacKey {
    /// `IA`: code pointers.
    Ia = 0,
    /// `IB`: return addresses.
    Ib = 1,
    /// `DA`: data pointers.
    Da = 2,
    /// `DB`.
    Db = 3,
    /// `GA`: the generic key. Not a pointer's: `PACGA`'s 32-bit code of a
    /// value and a modifier, in the result's upper half.
    Ga = 4,
}

/// Whose algorithm computes a task's pointer-authentication codes: the CPU
/// the task runs on ([`Vcpu::pac_cpu`]), whatever the host is. A task on a
/// software CPU is signed for with that CPU's algorithm on a Mac too, and
/// one on the Mac's own cores with theirs ([`pac_sign`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PacCpu {
    /// The host's cores under Hypervisor.framework: Apple's own algorithm,
    /// which only those cores compute.
    Hvf,
    /// rsemu's AArch64 core: the architected QARMA5.
    Rsemu,
}

impl PacCpu {
    /// How far this CPU's address authentication goes, as
    /// `ID_AA64ISAR1_EL1.APA`/`API` count it: 1 FEAT_PAuth, 2 FEAT_EPAC,
    /// 3 FEAT_PAuth2, 4 FEAT_FPAC (an authentication that fails is an
    /// exception, [`Exit::PacFail`]), 5 FEAT_FPACCOMBINE (in the combined
    /// instructions too). What a guest is told its CPU does.
    #[must_use]
    pub fn level(self) -> u8 {
        match self {
            Self::Rsemu => rsemu::pauth_level(),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            Self::Hvf => hvf::pauth_level(),
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            Self::Hvf => 0,
        }
    }
}

/// Something that interrupts a vcpu running on another host thread, so it
/// returns [`Exit::Interrupted`] promptly (see [`Vcpu::kicker`]). Calling it
/// when the vcpu isn't running is harmless: at worst its next run returns at
/// once.
pub type Kick = std::sync::Arc<dyn Fn() + Send + Sync>;

/// A single virtual CPU executing one guest thread.
///
/// The kernel owns one `Vcpu` per running guest thread and drives it with a
/// run/serve loop. Register accessors are expressed in the guest's *syscall
/// ABI* so the kernel never needs to know which backend or arch is underneath.
pub trait Vcpu: Send {
    /// Run guest code until the next [`Exit`].
    ///
    /// `mem` is the guest address space. The software interpreter reads and
    /// writes it directly as it executes; hardware backends map it into the
    /// hypervisor (once) and the guest writes through to the same buffer.
    fn run(&mut self, mem: &mut GuestMemory) -> Result<Exit, VcpuError>;

    /// Whether [`Vcpu::run`] must hold the `GuestMemory` lock for its whole
    /// duration. The software interpreter reads and writes guest memory *through*
    /// the `GuestMemory` struct as it executes, so it genuinely needs the lock the
    /// entire time — `true`. Hardware backends (KVM) execute against a memory slot
    /// the hypervisor maps once; guest loads/stores go straight to the shared
    /// backing with no Rust borrow, so the SMP scheduler can [`Vcpu::reconcile`]
    /// under the lock, drop it, and then run the guest in parallel with siblings
    /// of the same address space — `false`.
    fn needs_locked_run(&self) -> bool {
        true
    }

    /// Prepare the backend's view of `mem` for a subsequent lockless
    /// [`Vcpu::run_bare`] (the SMP path). Hardware backends sync their memory
    /// slots and shadow page tables here — the one step that must see `mem` — so
    /// that `run_bare` needs no `GuestMemory` borrow. A no-op for backends whose
    /// `needs_locked_run` is `true` (the interpreter), which are never split this
    /// way.
    fn reconcile(&mut self, _mem: &mut GuestMemory) -> Result<(), VcpuError> {
        Ok(())
    }

    /// Run guest code after a prior [`Vcpu::reconcile`], without a `GuestMemory`
    /// borrow — the lockless half of the SMP split. Only called on backends whose
    /// [`Vcpu::needs_locked_run`] is `false`; the default panics so a mis-paired
    /// backend fails loudly instead of silently running unreconciled.
    fn run_bare(&mut self) -> Result<Exit, VcpuError> {
        unreachable!("run_bare on a backend that requires a locked run")
    }

    /// Whether a memory fault at `addr` is only a *stale shadow* fault: the page
    /// is mapped/accessible in `mem`, but this backend's page tables — synced at
    /// the vcpu's last dispatch — do not yet reflect a mapping change a sibling
    /// made mid-run. The SMP scheduler retries such a fault (re-dispatch
    /// reconciles the tables) rather than turning it into a signal. Always `false`
    /// for backends without lazily-synced shadow tables (the interpreter, which
    /// consults `mem` directly, and serial KVM, which reconciles before every run).
    fn shadow_stale(&self, _mem: &GuestMemory, _addr: u64) -> bool {
        false
    }

    /// The syscall number the guest requested (arm64 `x8` / x86-64 `rax`).
    fn syscall_nr(&self) -> u64;

    /// The six syscall argument registers, in ABI order.
    fn syscall_args(&self) -> [u64; 6];

    /// Write the syscall return value into the ABI return register and advance
    /// the program counter past the syscall instruction.
    fn set_syscall_ret(&mut self, value: u64);

    /// Read a general-purpose register by its architectural index.
    fn reg(&self, idx: usize) -> u64;
    /// Write a general-purpose register by its architectural index.
    fn set_reg(&mut self, idx: usize, value: u64);

    fn pc(&self) -> u64;
    fn set_pc(&mut self, pc: u64);

    /// At a syscall exit: the user address the syscall returns to — the
    /// instruction after `syscall`/`svc`, Linux's `instruction_pointer()`
    /// there (what seccomp's `seccomp_data.instruction_pointer` and a
    /// `SIGSYS`'s `si_call_addr` report).
    fn syscall_ip(&self) -> u64 {
        self.pc()
    }
    fn sp(&self) -> u64;
    fn set_sp(&mut self, sp: u64);

    /// The condition/status flags register (`RFLAGS`/`PSTATE`), read and written
    /// as one word so signal delivery can save it into the guest's `ucontext`
    /// and `rt_sigreturn` can restore it. Backends that don't model the full
    /// word return a sane default; the low condition bits are what matter.
    fn rflags(&self) -> u64 {
        0
    }
    fn set_rflags(&mut self, _value: u64) {}

    /// Read/replace the SIMD/FP register file as raw bytes, so a signal frame
    /// can save and restore it: on arm64 the `fpsimd_context` payload (FPSR,
    /// FPCR, V0–V31; 520 bytes); on x86-64 the standard-format `XSAVE` area
    /// of every enabled component (legacy x87/SSE region, header, AVX upper
    /// halves; [`X86_XSAVE_SIZE`] bytes). An x86 set also accepts a bare
    /// 512-byte `FXSAVE` image (the `fxrstor`-only restore: the extended
    /// components are reset). Backends without SIMD state return an empty
    /// vector and ignore a set.
    fn simd_state(&self) -> Vec<u8> {
        Vec::new()
    }
    fn set_simd_state(&mut self, _bytes: &[u8]) {}

    /// The FP/SIMD state for a debugger (`PTRACE_GETFPREGS`, the FP regsets),
    /// in the [`Vcpu::simd_state`] layout. The same thing unless a backend
    /// leaves that empty for signal frames but can still read it on demand.
    fn fp_state(&self) -> Vec<u8> {
        self.simd_state()
    }
    fn set_fp_state(&mut self, bytes: &[u8]) {
        self.set_simd_state(bytes);
    }

    /// Arm (or disarm) a single step: once the next user instruction
    /// completes, [`Vcpu::run`] returns [`Exit::DebugTrap`] with `BS` set
    /// instead of carrying on. One-shot: the trap disarms it, and so does a
    /// syscall instruction (the kernel reports a step over a syscall itself,
    /// at the syscall's return). A fault doesn't: the instruction hasn't
    /// completed, and re-running it still traps after it. Called with the
    /// vcpu in user mode, or (KVM) with a syscall's result already written
    /// back, which then returns to user mode first. Backends without it
    /// ignore it.
    fn set_single_step(&mut self, _on: bool) {}

    /// Load the x86 debug registers a debugger set for this task: `dr[0..4]`
    /// the addresses, `dr[7]` the control word (local/global enables, R/W and
    /// LEN fields); `dr[4..7]` are ignored. A matching access stops the task
    /// with [`Exit::DebugTrap`] (an execute breakpoint before the
    /// instruction, a data watchpoint after it). Whether the backend has
    /// them.
    fn set_debug_regs(&mut self, _dr: &[u64; 8]) -> bool {
        false
    }

    /// Thread pointer (arm64 `TPIDR_EL0` / x86-64 `FS.base`), set by TLS syscalls.
    fn set_tls(&mut self, value: u64);

    /// The thread register the guest itself writes at EL0, which the kernel
    /// has no record of — what a snapshot reads (docs/snapshot.md): arm64
    /// `TPIDR_EL0` (`msr tpidr_el0`; [`Vcpu::set_tls`] writes it too), or in
    /// AArch32 state `TPIDRURW` (`mcr p15, 0, rN, c13, c0, 2`). `None` for a
    /// backend without one (x86-64, whose `FS.base` is [`Vcpu::fs_base`]).
    fn tpidr(&self) -> Option<u64> {
        None
    }

    /// Write [`Vcpu::tpidr`]'s register. Whether the backend has it.
    fn set_tpidr(&mut self, _value: u64) -> bool {
        false
    }

    /// The arm64 read-only thread pointer, `TPIDRRO_EL0`: where a Darwin
    /// thread's TSD is (Darwin's kernel sets it; EL0 only reads it). Whether
    /// the backend has it: the others ignore it and answer `false`.
    fn set_tls_ro(&mut self, _value: u64) -> bool {
        false
    }

    /// `TPIDRRO_EL0`, as [`Vcpu::set_tls_ro`] left it; 0 elsewhere.
    fn tls_ro(&self) -> u64 {
        0
    }

    /// Turn arm64 pointer authentication on for the thread's EL0 code with
    /// `keys` (`SCTLR_EL1.EnIA/EnIB/EnDA/EnDB` for those
    /// [`PauthKeys::enabled`], top-byte-ignore as Darwin has it or, with
    /// [`PauthKeys::code_tags`], as Linux does), or off (`None`: the
    /// `PAC*`/`AUT*` instructions leave pointers as they are). What a Darwin
    /// arm64e task runs with, and a Linux task told of `paca`. Whether the
    /// backend can: only one whose CPU authenticates pointers
    /// ([`Backend::pauth`]), and the hypervisor's only Darwin's way. A
    /// [`Vcpu::fork`] keeps the keys; a [`Vcpu::reset`] turns it off.
    fn set_pauth(&mut self, _keys: Option<PauthKeys>) -> bool {
        false
    }

    /// Whether [`Vcpu::set_pauth`] can turn pointer authentication on here.
    fn pauth_capable(&self) -> bool {
        self.pac_cpu().is_some()
    }

    /// The CPU whose algorithm this thread's `PAC*` and `AUT*` instructions
    /// compute, where [`Vcpu::set_pauth`] can turn them on: what the kernel
    /// signs the pointers it makes for the task with ([`pac_sign`]).
    fn pac_cpu(&self) -> Option<PacCpu> {
        None
    }

    /// The keys [`Vcpu::set_pauth`] turned pointer authentication on with,
    /// if it is on.
    fn pauth_keys(&self) -> Option<PauthKeys> {
        None
    }

    /// x86-64 `GS.base` (`arch_prctl(ARCH_SET_GS)`; Wine keeps its TEB there).
    /// Whether the backend has it: the others ignore it and answer `false`.
    fn set_gs_base(&mut self, _value: u64) -> bool {
        false
    }

    /// The x86-64 `GS.base` (`ARCH_GET_GS`, the ptrace `gs_base`); 0 elsewhere.
    fn gs_base(&self) -> u64 {
        0
    }

    /// The x86-64 `FS.base` as the CPU has it now: what [`Vcpu::set_tls`]
    /// set, unless the program has written it since (`wrfsbase`, where
    /// `CR4.FSGSBASE` lets it; a load of `%fs`). What `ARCH_GET_FS`, a
    /// tracer, a snapshot and a core file read. `None` elsewhere: the
    /// kernel's record of the thread pointer is all there is.
    fn fs_base(&self) -> Option<u64> {
        None
    }

    /// Write the x86-64 `FS.base` and `GS.base` (each one given) and leave
    /// the selectors as they are, where [`Vcpu::set_tls`] and
    /// [`Vcpu::set_gs_base`] load the null selector first: what Linux
    /// restores after the selectors at a context switch (`x86_fsgsbase_load`),
    /// and a tracer's write of `fs_base` or `gs_base`. Whether the backend
    /// has them and its CPU can hold these (canonical addresses, as
    /// `wrfsbase` takes); nothing is written otherwise.
    fn set_segment_bases(&mut self, _fs: Option<u64>, _gs: Option<u64>) -> bool {
        false
    }

    /// Whether the syscall this exit reports came through the i386 entry
    /// (`int $0x80`): its number and arguments are `eax`, `ebx`, `ecx`, `edx`,
    /// `esi`, `edi`, `ebp`, and it uses the i386 table, even in a 64-bit task.
    fn syscall_ia32(&self) -> bool {
        false
    }

    /// The syscall this exit reports came in through a fast 32-bit entry
    /// (`syscall` from compatibility mode on AMD, `sysenter` on Intel), which
    /// the vcpu has turned into an `int $0x80` returning to the vDSO's landing
    /// pad — except for the sixth argument, which the vDSO left on the user
    /// stack at `%esp`, for the kernel to read (`EFAULT` if it can't).
    fn syscall_fast32(&self) -> bool {
        false
    }

    /// How 32-bit code on this CPU enters the kernel fastest, as Linux picks
    /// for the vDSO's `__kernel_vsyscall`: `syscall` on AMD, `sysenter` on
    /// Intel; `int $0x80` where neither is handled.
    fn fast_syscall32(&self) -> vdso32::FastEntry {
        vdso32::FastEntry::Int80
    }

    /// The x86 user code and stack selectors (`%cs`, `%ss`): `__USER_CS`
    /// (0x33) and `__USER_DS` (0x2b) in 64-bit mode, `__USER32_CS` (0x23) in
    /// compatibility mode.
    fn user_segments(&self) -> (u16, u16) {
        (0x33, 0x2b)
    }

    /// Return to user mode with these `%cs` and `%ss` (as `iretq` would, from
    /// `rt_sigreturn` or into a signal handler). Whether they are a code and a
    /// stack segment the task can use; nothing changes when they are not.
    fn set_user_segments(&mut self, cs: u16, ss: u16) -> bool {
        (cs, ss) == (0x33, 0x2b)
    }

    /// The selector in x86 segment register `seg`, numbered as a ModRM
    /// `Sreg` field: 0 `%es`, 1 `%cs`, 2 `%ss`, 3 `%ds`, 4 `%fs`, 5 `%gs`.
    fn segment_selector(&self, seg: usize) -> u16 {
        match seg {
            1 => 0x33,
            2 => 0x2b,
            _ => 0,
        }
    }

    /// Load data segment register `seg` (0 `%es`, 3 `%ds`, 4 `%fs`, 5
    /// `%gs`) with `sel` as a CPL-3 `mov` would, from the GDT or the
    /// process's LDT (`%fs` and `%gs` take the descriptor's base). Whether it
    /// loaded; nothing changes when the load would fault.
    fn load_data_segment(&mut self, _seg: usize, sel: u16) -> bool {
        sel & !3 == 0
    }

    /// x86 TLS descriptor `i` (GDT entry 12 + `i`, `set_thread_area`), in the
    /// CPU's 8-byte descriptor format; 0 for an empty one.
    fn tls_desc(&self, _i: usize) -> u64 {
        0
    }

    /// Install TLS descriptor `i`, reloading any of `%ds`, `%es`, `%fs` or
    /// `%gs` that holds its selector, as Linux does. Whether the backend has
    /// GDT TLS entries (and room for this thread's).
    fn set_tls_desc(&mut self, _i: usize, _desc: u64) -> bool {
        false
    }

    /// Duplicate this vcpu's full register state (for `fork`/`clone`). The copy
    /// resumes at the same point; the kernel then sets the child's syscall
    /// return value and advances its PC.
    ///
    /// # Errors
    /// The backend can't provide another vcpu right now, as with KVM's limit on
    /// live vcpus; the guest's `fork` fails rather than the host process.
    fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError>;

    /// Reset every register for `execve`: clear general/SIMD registers, flags,
    /// and TLS, then set the entry PC and initial SP for the new image.
    fn reset(&mut self, entry: u64, sp: u64);

    /// Collapse the syscall-return trampoline into the logical user state — a
    /// software `sysretq`. A KVM guest servicing a syscall is parked at CPL0 on
    /// the trampoline's `sysretq` (rip on the trampoline, the user return in
    /// `rcx` and user flags in `r11`); the host normally lets the guest execute
    /// that `sysretq` to drop back to CPL3. When the host instead redirects the
    /// guest elsewhere — into a signal handler, or back out of `rt_sigreturn` —
    /// `sysretq` never runs, so the vcpu would keep executing user code at CPL0
    /// (supervisor). This adopts the user context (rip←`rcx`, rflags←`r11`) and
    /// switches the segments to flat CPL3, exactly as `sysretq` would, so the
    /// subsequent redirect lands at user privilege. TLS (`fs.base`) is untouched.
    /// A no-op for the interpreter, which has no trampoline — its pc already sits
    /// on the post-syscall user instruction at no privilege level.
    fn settle_syscall_return(&mut self) {}

    /// Set or clear the carry flag an x86-64 guest finds on its way back
    /// from the system call just completed ([`Vcpu::set_syscall_ret`]):
    /// how Darwin/x86-64 says a BSD call failed. The default leaves the
    /// return trampoline first ([`Vcpu::settle_syscall_return`]) and writes
    /// the live flags; a backend whose guest is parked before a `sysretq`
    /// changes the flags that will load instead.
    fn set_syscall_carry(&mut self, carry: bool) {
        self.settle_syscall_return();
        let f = self.rflags();
        self.set_rflags(if carry { f | 1 } else { f & !1 });
    }

    /// Whether an [`Exit::Interrupted`] left the vcpu at a user-mode
    /// instruction boundary, where the kernel may deliver a pending
    /// asynchronous signal (build a frame from the live registers and redirect
    /// the pc) as Linux does on any return to user mode — not only at syscall
    /// returns. A compute loop that never makes a syscall (a `SIGALRM`-driven
    /// benchmark, Go's `SIGURG` goroutine preemption) depends on it. True for
    /// the interpreters, which only stop between guest instructions; the
    /// hardware backends may be interrupted inside their trampolines and
    /// answer `false`, deferring delivery to the next syscall.
    fn async_signal_boundary(&self) -> bool {
        true
    }

    /// The vDSO clock calibration: read the guest TSC frequency and its
    /// current value and correlate it with the host wall clock, so the guest's
    /// `vdso` can compute `clock_gettime` from `rdtsc` with no syscall. `None`
    /// when the backend can't (the interpreter — no real TSC) or calibration
    /// failed; the caller then leaves the vvar page zeroed and the vDSO falls
    /// back to the syscall. Read before the guest runs, and again to bring the
    /// vDSO's clocks up to the host's (`GuestMemory::resync_vdso`): the host's
    /// clocks are read first, then the counter.
    fn vdso_calibration(&self) -> Option<VdsoCal> {
        None
    }

    /// Flush this vcpu's TLB before its next run, because the host modified the
    /// page tables of the address space it is running *without* the guest issuing
    /// an `invlpg`/`mov cr3`. The canonical case is `fork`: making the parent's
    /// pages copy-on-write read-only would otherwise be masked by stale writable
    /// TLB entries, letting the parent write straight through a shared frame.
    /// A no-op for the interpreter, which re-walks the page tables on every access
    /// and so has no TLB to invalidate.
    fn flush_tlb(&mut self) {}

    /// The vcpu may next be used — run, or its registers read — on another
    /// host thread: bring all of its state into host memory. A hardware backend
    /// that reads registers back lazily after an exit (HVF) needs this before
    /// the task leaves the thread it ran on; the scheduler calls it as each
    /// slice ends. A no-op for the others.
    fn detach(&mut self) {}

    /// A handle another thread can use to cut this vcpu's current run short,
    /// with [`Exit::Interrupted`] — or, if it isn't running, its next run —
    /// so the kernel gets the task back now rather than at the end of the
    /// quantum: a signal was posted to the task, which runs on another SMP
    /// worker, or the run as a whole is over (it ended, or a CPU thread
    /// panicked) and every vcpu out must come home. With no quantum
    /// (`NIXVM_QUANTUM_MS=0`) a compute-bound guest comes back only this way.
    ///
    /// The hardware backends (KVM: a signal at the thread in `KVM_RUN`;
    /// HVF: `hv_vcpus_exit`) and rsemu's cores (a flag their loops check)
    /// have one. `None` when the backend needs none: the built-in
    /// interpreters run a bounded number of instructions per run (their
    /// `MAX_STEPS`), so their runs end on their own soon enough.
    fn kicker(&self) -> Option<Kick> {
        None
    }

    /// Switch the vcpu between AArch64 and AArch32 execution state, for an
    /// `execve` of a 32-bit ARM (`EM_ARM`) image into an aarch64 task or
    /// back — called with [`Vcpu::reset`]'s entry and stack already set, the
    /// entry's low bit (or the ELF's) selecting Thumb. Whether the backend
    /// can: the default runs AArch64 only, so it accepts `false` and refuses
    /// `true` (the kernel then fails the `execve` with `ENOEXEC`).
    ///
    /// In AArch32 state the other accessors take the 32-bit ARM Linux ABI,
    /// with every value zero-extended to `u64`:
    ///
    /// * [`Vcpu::reg`]`(0..=12)` are `r0`–`r12`, `13` is `sp`, `14` is `lr`;
    ///   [`Vcpu::pc`] is `r15` (without the Thumb bit) and [`Vcpu::sp`]
    ///   `r13`.
    /// * [`Vcpu::rflags`] is the `CPSR` (`NZCVQ`, `GE`, `IT`, `E`, the `T`
    ///   bit 5, mode `usr`) — what a signal frame's `arm_cpsr` holds;
    ///   setting it may change Thumb state.
    /// * [`Vcpu::syscall_nr`] is `r7` (EABI), [`Vcpu::syscall_args`] are
    ///   `r0`–`r5` (a call whose 64-bit arguments are aligned into register
    ///   pairs, and so takes a seventh word, reads `r6` with
    ///   [`Vcpu::reg`]), [`Vcpu::set_syscall_ret`] writes `r0` and steps past
    ///   the `svc` (2 bytes in Thumb state, 4 in ARM state).
    /// * [`Vcpu::set_tls`] writes `TPIDRURO` (`set_tls`, `__ARM_NR_set_tls`),
    ///   [`Vcpu::tpidr`] is `TPIDRURW`.
    /// * [`Vcpu::simd_state`] is the VFP state as Linux's `vfp_sigframe`
    ///   payload holds it: `d0`–`d31` (32 × 8 bytes) then `FPSCR` (u32).
    fn set_aarch32(&mut self, on: bool) -> bool {
        !on
    }

    /// Whether the vcpu is in AArch32 state ([`Vcpu::set_aarch32`]).
    fn aarch32(&self) -> bool {
        false
    }

    /// Whether the syscall this exit reports came from AArch32 state (an
    /// `svc` in a 32-bit ARM task): its number and arguments are the EABI
    /// ones ([`Vcpu::set_aarch32`]) and it uses the 32-bit ARM syscall table.
    fn syscall_aarch32(&self) -> bool {
        false
    }

    /// Make the instruction cache coherent with `[start, end)`, which the
    /// program wrote code to (ARM's `cacheflush`, `__ARM_NR_cacheflush`).
    /// A no-op for backends that keep it coherent on their own.
    fn flush_icache(&mut self, _start: u64, _end: u64) {}

    /// Bring the vcpu, between two of the kernel's slices, to the state a
    /// snapshot records (docs/snapshot.md): user mode, between two
    /// instructions, with nothing half-done inside the backend — so that its
    /// registers, read through the accessors above, say everything, and any
    /// backend given them carries on the same.
    ///
    /// A system call the kernel trapped but didn't answer (one that blocked)
    /// is rewound: the pc back on the `syscall` (`svc`) instruction, the
    /// number back in `rax` (`x8`, AArch32 `r7`), as Linux restarts a call
    /// (`-ERESTARTSYS`). Running the vcpu
    /// again then issues the call again, which is what it does anyway after
    /// a block. One that was answered but not yet returned from (a hardware
    /// backend's pending `sysretq`) is completed.
    ///
    /// The vcpu keeps working afterwards: a machine snapshotted while running
    /// carries on from here.
    ///
    /// An i386 system call (`int $0x80`, or a fast entry the backend turned
    /// into one) is rewound onto the `int $0x80` the same way — for a fast
    /// one, the vDSO's, before its landing pad, as Linux restarts it — with
    /// `ebp` the sixth argument: a backend whose fast entry leaves that on
    /// the user stack ([`Self::syscall_fast32`]) has had `ebp` set from there
    /// by the kernel first.
    fn quiesce(&mut self) -> Quiesced {
        Quiesced::Unsupported("this vcpu backend can't be snapshotted yet")
    }

    /// Take the process's local descriptor table from `mem` now, so LDT
    /// selectors load before the vcpu first runs (a restore loads its
    /// segment registers); otherwise each backend picks it up at its next
    /// run.
    fn load_ldt(&mut self, _mem: &GuestMemory) {}
}

/// What [`Vcpu::quiesce`] made of a vcpu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quiesced {
    /// At a clean user-mode boundary: its registers are its whole state.
    Ready,
    /// Not right now (a hardware backend stopped inside one of its
    /// trampolines): run it a little more and ask again.
    Busy,
    /// Never: what it is.
    Unsupported(&'static str),
}

/// Constructs [`Vcpu`]s that share one guest address space.
pub trait Backend {
    fn name(&self) -> &'static str;
    fn guest_arch(&self) -> Arch;

    /// Create a vcpu with its PC and SP set for a fresh thread. The guest
    /// address space is provided to [`Vcpu::run`], not here, so one backend can
    /// spawn several vcpus over the same memory.
    fn new_vcpu(&self, entry: u64, stack: u64) -> Result<Box<dyn Vcpu>, VcpuError>;

    /// Guest capabilities used by the ELF loader, ID-register emulation
    /// and `/proc/cpuinfo`. Software CPUs derive these from the actual cores.
    fn cpu_features(&self) -> CpuFeatures {
        CpuFeatures::model()
    }

    /// The CPU a guest on this backend can find out it runs on by asking the
    /// CPU itself (x86 `CPUID`, aarch64 ID registers) — what a snapshot
    /// records, since the guest may have picked code paths from any of it,
    /// and a restore onto a CPU lacking some of it is refused unless forced
    /// (docs/snapshot.md). [`Backend::cpu_features`] unless the backend
    /// answers `CPUID` with more than it advertises otherwise (KVM passes the
    /// host's through).
    fn guest_cpu(&self) -> CpuFeatures {
        self.cpu_features()
    }

    /// Whether this backend's aarch64 vcpus authenticate pointers
    /// (FEAT_PAuth, [`Vcpu::set_pauth`]): what arm64e code needs.
    fn pauth(&self) -> bool {
        false
    }
}

// Always built on macOS/arm64; running it needs a binary codesigned with the
// hypervisor entitlement, which `select` probes for at runtime.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod hvf;

/// Sign each `(value, modifier)` of `pairs` with `key` of `keys`, as the EL0
/// `PAC*` instruction of a task on `cpu` would with those keys
/// ([`Vcpu::set_pauth`], [`Vcpu::pac_cpu`]). For pointers the kernel makes
/// for a task, such as the shared cache's. The algorithm is the one of the
/// CPU the task runs on: rsemu's core computes the architected QARMA5
/// ([`rsemu::pac_sign`]); Apple's cores have their own, which nixvm has the
/// CPU itself compute (`hvf::pac`).
///
/// # Errors
/// `cpu` isn't one this host has, or it couldn't run.
pub fn pac_sign(
    cpu: PacCpu,
    keys: PauthKeys,
    key: PacKey,
    pairs: &[(u64, u64)],
) -> Result<Vec<u64>, String> {
    match cpu {
        PacCpu::Rsemu => Ok(rsemu::pac_sign(keys, key, pairs)),
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        PacCpu::Hvf => hvf::pac::sign(keys, key, pairs),
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        PacCpu::Hvf => Err("no Hypervisor.framework CPU here to sign pointers".into()),
    }
}

#[cfg(all(nixvm_linux, target_arch = "x86_64"))]
pub mod kvm;

pub mod interp;
pub mod interp_x86;
mod kvm_status;
pub use kvm_status::{KvmStatus, kvm_status, kvm_status_at};
pub mod rsemu;

/// Whether `NIXVM_INTERP` asks for a software CPU (`1`, `nixvm`, `rsemu`)
/// instead of the hardware probes.
pub(crate) fn interp_forced() -> bool {
    crate::env::var("NIXVM_INTERP").is_some_and(|v| matches!(v.as_str(), "1" | "nixvm" | "rsemu"))
}

/// Pick the best backend available for the host, targeting `guest`.
///
/// Prefers hardware virtualization when the guest arch matches the host and the
/// process can create a VM; otherwise falls back to the software interpreter.
/// The fallback is what keeps an unentitled/unsigned binary (CI, plain
/// `cargo test`) working — `hvf::HvfBackend::new` fails there, and we drop to
/// the interpreter instead of erroring. `NIXVM_INTERP=1` skips the hardware
/// probes entirely (a debugging/parity escape hatch, the env twin of
/// `SandboxBuilder::prefer_interp`).
///
/// For a guest that starts with a 32-bit ARM program use [`select_for`]:
/// only rsemu's backend runs AArch32 code.
pub fn select(guest: Arch) -> Result<Box<dyn Backend>, VcpuError> {
    select_for(guest, false)
}

/// Select a backend once for the VM. An initial 32-bit ARM program requires
/// rsemu even on an HVF host. For a 64-bit guest that later executes ARM32
/// programs, force software execution at startup with `NIXVM_INTERP=1`.
pub fn select_for(guest: Arch, aarch32: bool) -> Result<Box<dyn Backend>, VcpuError> {
    let force_interp = interp_forced() || (aarch32 && guest == Arch::Aarch64);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        // When the hypervisor is unavailable/unentitled, `new` fails and we fall
        // through to the interpreter.
        if !force_interp
            && guest == Arch::Aarch64
            && let Ok(backend) = hvf::HvfBackend::new()
        {
            return Ok(Box::new(backend) as Box<dyn Backend>);
        }
    }
    #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
    {
        // When `/dev/kvm` is unavailable/inaccessible (a container, CI without
        // the device), `new` fails and we fall through to the interpreter.
        if !force_interp
            && guest == Arch::X86_64
            && let Ok(backend) = kvm::KvmBackend::new()
        {
            return Ok(Box::new(backend) as Box<dyn Backend>);
        }
    }
    let _ = force_interp;
    // TODO(Phase 10): KVM on Linux/arm64.
    interpreter_for(guest, aarch32)
}

/// Use rsemu for software execution on every host, on the engine
/// `NIXVM_JIT` names ([`rsemu::Engine::from_env`]: its interpreter, unless
/// asked otherwise in a build with the `rsemu-jit` feature).
pub fn interpreter(guest: Arch) -> Result<Box<dyn Backend>, VcpuError> {
    Ok(Box::new(rsemu::RsemuBackend::new(guest)?))
}

/// [`interpreter`] on `engine`, whatever `NIXVM_JIT` says.
///
/// # Errors
/// A translating engine in a build without the `rsemu-jit` feature.
pub fn interpreter_on(guest: Arch, engine: rsemu::Engine) -> Result<Box<dyn Backend>, VcpuError> {
    Ok(Box::new(rsemu::RsemuBackend::with_engine(guest, engine)?))
}

/// Both ARM execution states use the same software backend.
pub fn interpreter_for(guest: Arch, _aarch32: bool) -> Result<Box<dyn Backend>, VcpuError> {
    interpreter(guest)
}

/// [`interpreter`] when `prefer_interp`, else [`select`].
pub fn select_or_interpreter(
    guest: Arch,
    prefer_interp: bool,
) -> Result<Box<dyn Backend>, VcpuError> {
    select_or_interpreter_for(guest, false, prefer_interp)
}

/// [`interpreter_for`] when `prefer_interp`, else [`select_for`].
pub fn select_or_interpreter_for(
    guest: Arch,
    aarch32: bool,
    prefer_interp: bool,
) -> Result<Box<dyn Backend>, VcpuError> {
    if prefer_interp {
        interpreter_for(guest, aarch32)
    } else {
        select_for(guest, aarch32)
    }
}

/// [`select_or_interpreter_for`] with the software CPU, when that is what
/// the guest gets, on `engine` ([`interpreter_on`]) rather than on what
/// `NIXVM_JIT` names. A guest that gets a hardware backend runs on it as it
/// would have.
///
/// # Errors
/// As [`select_or_interpreter_for`] and [`interpreter_on`].
pub fn select_on(
    guest: Arch,
    aarch32: bool,
    prefer_interp: bool,
    engine: rsemu::Engine,
) -> Result<Box<dyn Backend>, VcpuError> {
    let backend = select_or_interpreter_for(guest, aarch32, prefer_interp)?;
    if backend.name() == "rsemu" {
        return interpreter_on(guest, engine);
    }
    Ok(backend)
}

/// Diagnostic when an accelerated VM tries to switch to AArch32.
#[must_use]
pub const fn aarch32_unavailable() -> &'static str {
    "this CPU backend cannot run AArch32 code. Start the VM with NIXVM_INTERP=1"
}

/// Linux's `SIGFPE` `si_code` for the unmasked exception bits `err`
/// (x87 status or `MXCSR` flags, `IE` = bit 0 … `PE` = bit 5), in the
/// priority `fpu__exception_code` applies: invalid, divide-by-zero,
/// overflow, underflow/denormal, precision.
pub(crate) fn fpe_code(err: u32) -> u64 {
    if err & 0x01 != 0 {
        7 // FPE_FLTINV
    } else if err & 0x04 != 0 {
        3 // FPE_FLTDIV
    } else if err & 0x08 != 0 {
        4 // FPE_FLTOVF
    } else if err & 0x12 != 0 {
        5 // FPE_FLTUND
    } else if err & 0x20 != 0 {
        6 // FPE_FLTRES
    } else {
        0
    }
}
