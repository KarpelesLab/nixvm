//! The KVM virtual CPU: one guest thread on a KVM vcpu fd.
//!
//! Execution model (long mode, guest at CPL3):
//! * Guest RAM ([`GuestMemory`]) is one contiguous region mapped as slot 0 of
//!   the backend's VM at `guest_phys == base`; the fixed identity page tables
//!   in the control block (see [`super::vm`]) make guest virtual == guest
//!   physical, so the flat address space the interpreter models maps 1:1 onto
//!   hardware. The VM re-issues the slot whenever
//!   [`GuestMemory::backing_generation`] changes (fork/execve).
//! * A guest `syscall` vectors to the `hlt; sysretq` trampoline at CPL0; the
//!   `hlt` exits to the host as `KVM_EXIT_HLT` → [`Exit::Syscall`]. The kernel
//!   writes the return value into `rax` ([`KvmVcpu::set_syscall_ret`]) and the
//!   resumed `sysretq` returns to CPL3 at the user `rip`/`rflags` that
//!   `syscall` saved in `rcx`/`r11`.
//! * A guest access to a guest-physical hole (no memory slot) exits as
//!   `KVM_EXIT_MMIO` → [`Exit::MemFault`]. A CPU exception (the IDT is empty)
//!   escalates to a triple fault → `KVM_EXIT_SHUTDOWN`, decoded as a fault at
//!   `cr2` when one is recorded.
//!
//! Register state is cached host-side: refreshed from the vcpu after every
//! `KVM_RUN`, flushed back (when dirty) before the next. That makes the
//! accessors cheap, and — because the refresh includes the special registers —
//! `fork` clones the *true* mid-trap state (CPL0, in the trampoline), so the
//! child's first `sysretq` returns to user mode exactly like the parent's.

use super::sys;
use super::vm::{
    FAULT_TRAMP_VA, GDT_BASE, GDT_LIMIT, LSTAR_VA, SEL_UCODE, SEL_UDATA, STAR_VALUE, Vm, check,
};
use crate::vcpu::ctrl::{
    CSTAR_VA, EXC_VECTORS, GDT_ENTRIES, GDT_ENTRY_TLS_MIN, GDT_TLS_ENTRIES, INT80_VECTOR,
    KSTACK_TOP, SEL_KCODE, SEL_UCODE32, SYSENTER_VA, cpu_kstack_pa, cpu_tss_va, default_gdt,
    exc_tramp_va, gdt_slot_va, write_gdt_slot,
};
use crate::vcpu::phys::PhysMem;
use crate::vcpu::{Exit, GuestMemory, Vcpu, VcpuError};
use std::cell::RefCell;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

/// Tags for a vcpu's TLS entries (see `KvmVcpu::tls_tag`); 0 is "none".
static NEXT_TLS_TAG: AtomicU64 = AtomicU64::new(1);

/// The CPU slot (`ctrl::CPU_SLOTS`) a host thread runs vcpus of one VM in —
/// its TSS and kernel stack, and the private GDT it runs threads with TLS
/// entries on — and whose TLS entries that GDT holds now.
struct ThreadCpu {
    owner: Weak<Vm>,
    slot: usize,
    tag: u64,
}

/// A host thread's CPU slots (one a VM), given back when it ends.
struct ThreadCpus(Vec<ThreadCpu>);

impl std::ops::Deref for ThreadCpus {
    type Target = Vec<ThreadCpu>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ThreadCpus {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for ThreadCpus {
    fn drop(&mut self) {
        for s in &self.0 {
            if let Some(vm) = s.owner.upgrade() {
                vm.free_cpu_slot(s.slot);
            }
        }
    }
}

thread_local! {
    static THREAD_CPU: RefCell<ThreadCpus> = const { RefCell::new(ThreadCpus(Vec::new())) };
}

/// The preemption quantum a new vcpu runs with: [`crate::vcpu::preempt_quantum`]
/// (`NIXVM_QUANTUM_MS`), but none on a thread that [`no_quantum_here`] was
/// called on, in tests.
fn quantum() -> Option<Duration> {
    #[cfg(test)]
    if NO_QUANTUM.get() {
        return None;
    }
    crate::vcpu::preempt_quantum()
}

#[cfg(test)]
thread_local! {
    static NO_QUANTUM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test hook: vcpus created on this thread from now on — and their forks —
/// run as with `NIXVM_QUANTUM_MS=0`, which the rest of the test binary's
/// tests can't be given.
#[cfg(test)]
pub(crate) fn no_quantum_here() {
    NO_QUANTUM.set(true);
}

/// Tags for vcpus (see `KvmVcpu::id`): which one a thread's preemption timer
/// is counting a quantum for.
static NEXT_VCPU_ID: AtomicU64 = AtomicU64::new(1);

/// Per-thread wall-clock preemption for `KVM_RUN`, and the on-demand kick.
///
/// `KVM_RUN` only returns on a vmexit or a delivered signal, so a compute-bound
/// guest (a JIT hot loop, a GC sweep) that never faults or syscalls would run
/// its whole time slice on hardware. To bound that, each host thread that runs
/// vcpus has a one-shot POSIX timer raising a dedicated signal *at that very
/// thread* (`SIGEV_THREAD_ID`).
///
/// The signal is blocked in the thread's own mask, and let in only inside
/// `KVM_RUN`: each vcpu's `KVM_SET_SIGNAL_MASK` is the thread's mask without
/// it. An expiry while the guest runs breaks `KVM_RUN` out with `-EINTR`; one
/// while the host handles an exit stays pending — it can never interrupt a
/// host system call — and the next `KVM_RUN` returns `-EINTR` before entering
/// the guest. Either way the pending signal is then taken off
/// ([`preempt::interrupted`]).
///
/// So the timer isn't touched per exit: it is armed when a vcpu enters with no
/// quantum counting for it (the first run on this thread, after an expiry, or
/// when the thread switches to another vcpu), and otherwise keeps counting
/// across that vcpu's runs and the host's handling of its exits. Preemption
/// still means what it did when the timer was armed around each `KVM_RUN`: a
/// guest that stayed in for a whole quantum. [`KvmVcpu::run_once`] turns an
/// expiry into [`Exit::Interrupted`] only then; an earlier one (it counted
/// host time too) re-arms the timer for the rest of the quantum and goes back
/// into the guest. A `KvmVcpu` can migrate between the SMP worker threads, so
/// the timer and the quantum's owner are thread-locals of the thread that
/// actually runs the guest.
///
/// Another thread pulls a vcpu out of its run on demand the same way, with a
/// second signal ([`preempt::Kick`]): it raises the vcpu's flag, then signals
/// the thread running it, if any. That signal is blocked, and let into
/// `KVM_RUN`, like the timer's, so a kick is never lost: landing during the
/// run it ends it, and found before entry (`immediate_exit`) or pending at
/// it, the run ends at once. None of this depends on the quantum: with
/// preemption off (`NIXVM_QUANTUM_MS=0`) a compute-bound guest still comes
/// back when the scheduler asks.
mod preempt {
    use super::sys;
    use std::cell::RefCell;
    use std::sync::Once;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::time::Duration;

    /// The signal the preemption timer raises. A real-time signal above the two
    /// (`SIGRTMIN`, `SIGRTMIN+1`) that glibc's NPTL reserves for thread
    /// cancellation and `setxid`, so it collides with nothing the host runtime
    /// or the guest-signal emulation (which is entirely in-VM and touches no
    /// host signal) uses. The number is the kernel's raw signal, not glibc's
    /// remapped `SIGRTMIN`.
    const PREEMPT_SIG: i32 = 40;

    /// The signal a [`Kick`] raises: the next real-time one, likewise this
    /// module's alone.
    const KICK_SIG: i32 = 41;

    /// The signals' handler: it does nothing. They are blocked outside
    /// `KVM_RUN` and taken off with `sigtimedwait`, so this only runs if a
    /// thread failed to block them; a handler (unlike the default action, which
    /// would end the process) makes that harmless.
    extern "C" fn on_signal(_sig: i32) {}

    fn install_handlers() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            // SAFETY: `on_signal` does nothing, which is async-signal-safe,
            // and both signals are this module's alone.
            unsafe {
                let _ = sys::set_signal_handler(PREEMPT_SIG, on_signal);
                let _ = sys::set_signal_handler(KICK_SIG, on_signal);
            }
        });
    }

    /// One host thread's preemption state.
    struct Thread {
        /// The one-shot timer, aimed at this thread. `None` if setting up
        /// failed — then preemption silently degrades to the syscall-count cap.
        timer: Option<sys::ThreadTimer>,
        /// The signal mask a vcpu runs with on this thread: the thread's own,
        /// with [`PREEMPT_SIG`] and [`KICK_SIG`] let in. `None` if they could
        /// not be blocked: then no signal of this module's breaks a run here.
        run_mask: Option<u64>,
        /// The vcpu whose quantum the timer is counting (0: none).
        armed_for: u64,
    }

    thread_local! {
        static THREAD: RefCell<Option<Thread>> = const { RefCell::new(None) };
        /// This thread's id, once asked (`gettid` is a system call, and
        /// [`Kick::entering`] wants it before every `KVM_RUN`).
        static TID: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// The calling thread's id.
    fn tid() -> u32 {
        TID.with(|t| {
            if t.get() == 0 {
                t.set(sys::gettid());
            }
            t.get()
        })
    }

    /// Before vcpu `id` enters `KVM_RUN` on this thread: the signal mask it
    /// must run with (`None`: signals can't break this thread's runs). With
    /// a `quantum`, arms the timer for a fresh one unless it is already
    /// counting one for `id`.
    pub fn enter(id: u64, quantum: Option<Duration>) -> Option<u64> {
        THREAD.with(|t| {
            let mut t = t.borrow_mut();
            let t = t.get_or_insert_with(|| {
                install_handlers();
                // Blocked from here on: neither lands in host code.
                let old = sys::block_signal(PREEMPT_SIG)
                    .and_then(|old| sys::block_signal(KICK_SIG).map(|_| old))
                    .ok();
                let timer = old.and_then(|_| sys::ThreadTimer::new(PREEMPT_SIG, tid()).ok());
                Thread {
                    timer,
                    run_mask: old.map(|old| {
                        old & !(sys::signal_bit(PREEMPT_SIG) | sys::signal_bit(KICK_SIG))
                    }),
                    armed_for: 0,
                }
            });
            let run_mask = t.run_mask?;
            if let Some(quantum) = quantum
                && let Some(timer) = t.timer.as_ref()
                && t.armed_for != id
                // One-shot relative arming; a sub-nanosecond quantum still
                // asks for at least one nanosecond (a zero expiry would
                // disarm).
                && timer.set(Some(quantum)).is_ok()
            {
                t.armed_for = id;
            }
            Some(run_mask)
        })
    }

    /// `KVM_RUN` came back interrupted: whether it was the timer. If so its
    /// signal is taken off (it stays pending otherwise, the thread blocking
    /// it), and the next run starts a fresh quantum.
    pub fn interrupted() -> bool {
        THREAD.with(|t| {
            let mut t = t.borrow_mut();
            let Some(t) = t.as_mut().filter(|t| t.timer.is_some()) else {
                return false;
            };
            let fired = sys::take_pending(PREEMPT_SIG);
            if fired {
                t.armed_for = 0;
            }
            fired
        })
    }

    /// Arm the timer to expire after `rest`, counting for vcpu `id`.
    pub fn rearm(id: u64, rest: Duration) {
        THREAD.with(|t| {
            if let Some(t) = t.borrow_mut().as_mut()
                && let Some(timer) = t.timer.as_ref()
                && timer.set(Some(rest)).is_ok()
            {
                t.armed_for = id;
            }
        });
    }

    /// One vcpu's kick, shared with the handles that [`Kick::kick`] it.
    #[derive(Debug, Default)]
    pub struct Kick {
        /// Kicked, and no run has ended for it since: the next one ends at
        /// once.
        kicked: AtomicBool,
        /// The thread inside (or entering) `KVM_RUN` with this vcpu; 0 none.
        tid: AtomicU32,
    }

    impl Kick {
        /// From any thread: end the vcpu's current run, or else its next one.
        pub fn kick(&self) {
            // SeqCst on both sides (here and in `entering`): either this sees
            // the runner's thread, or the runner sees the flag.
            self.kicked.store(true, Ordering::SeqCst);
            let tid = self.tid.load(Ordering::SeqCst);
            if tid != 0 {
                sys::signal_thread(tid, KICK_SIG);
            }
        }

        /// The calling thread is about to enter `KVM_RUN` with this vcpu:
        /// whether a kick is in already (the run is then to end at once).
        pub fn entering(&self) -> bool {
            self.tid.store(tid(), Ordering::SeqCst);
            self.kicked.load(Ordering::SeqCst)
        }

        /// `KVM_RUN` is over on this thread.
        pub fn left(&self) {
            self.tid.store(0, Ordering::SeqCst);
        }

        /// The run came back interrupted: whether it was for a kick of this
        /// vcpu (taken), and whether a kick's signal was pending on this
        /// thread at all — taken off too: one aimed at a vcpu this thread ran
        /// before, sent as that run ended, must not end the next one.
        pub fn take(&self) -> (bool, bool) {
            let signalled = sys::take_pending(KICK_SIG);
            (self.kicked.swap(false, Ordering::SeqCst), signalled)
        }
    }
}

/// `RFLAGS.TF` (single-step) and `RFLAGS.RF` (resume: no instruction
/// breakpoint on the next instruction).
const RFLAGS_TF: u64 = 1 << 8;
const RFLAGS_IF: u64 = 1 << 9;
const RFLAGS_RF: u64 = 1 << 16;
/// `DR6` with no event recorded (its reserved bits read as one).
const DR6_CLEAR: u64 = 0xFFFF_0FF0;
/// `DR6.BS`: a single-step trap.
const DR6_BS: u64 = 1 << 14;

/// The exception whose trampoline starts at `at`.
fn exception_vector(at: u64) -> Option<u64> {
    EXC_VECTORS.into_iter().find(|&v| exc_tramp_va(v) == at)
}

/// `CR3.PWT`: the PML4 is accessed write-through. Flipped to make KVM flush
/// the guest TLB (see `KvmVcpu::run_once`).
const CR3_PWT: u64 = 1 << 3;

/// `RFLAGS` for fresh user code: just the always-one bit and IF (interrupts
/// are never injected, but a clear IF would make a guest `pushf` look odd).
const RFLAGS_USER: u64 = 0x202;
/// `IA32_FMASK`: `syscall` clears TF|IF|DF for the trampoline.
const FMASK_VALUE: u64 = 0x700;
/// `CR0`: PE|MP|ET|NE|WP|AM|PG — protected, paged, natural FPU error handling.
const CR0_LONG: u64 = 0x8005_0033;
/// `CR4`: PAE (long mode requires it) + OSFXSR|OSXMMEXCPT (SSE enabled) +
/// OSXSAVE (bit 18) so `xgetbv`/AVX state is usable — paired with `XCR0` set to
/// x87|SSE|AVX via `KVM_SET_XCRS`. Without OSXSAVE a runtime's AVX probe (which
/// checks OSXSAVE then `xgetbv`) reports AVX unavailable and may fall back to a
/// slower/rarer path.
const CR4_LONG: u64 = 0x620 | 0x4_0000;
/// `CR4.FSGSBASE`: user code may read and write its `FS` and `GS` bases
/// (`rdfsbase`, `wrgsbase`…), as Linux lets it on a CPU with them
/// ([`Vm::fsgsbase`]). The kernel reads them back from the special registers
/// KVM returns at every exit ([`Vcpu::fs_base`]).
const CR4_FSGSBASE: u64 = 1 << 16;

/// `XCR0` value: enable x87 (bit 0), SSE (bit 1) and AVX (bit 2) xsave state.
pub(super) const XCR0_AVX: u64 = 0x7;
/// `EFER`: SCE (`syscall`) | LME | LMA | **NXE** (bit 11) — NXE lets the page
/// tables' `NX` bit take effect, so non-executable pages actually fault.
const EFER_LONG: u64 = 0xD01;

#[allow(clippy::struct_excessive_bools)] // independent per-vcpu flags
pub struct KvmVcpu {
    vm: Arc<Vm>,
    /// Handed to the VM's idle list on drop, never closed here.
    fd: ManuallyDrop<super::vm::Fd>,
    /// Kernel-shared run page, mapped for the fd's lifetime.
    run: *mut sys::kvm_run,
    regs: sys::kvm_regs,
    /// The registers as the vcpu last entered the guest. An AMD host resets a
    /// vcpu that triple-faults, so after `KVM_EXIT_SHUTDOWN` its own registers
    /// say nothing of where the task was; these do.
    entry_regs: sys::kvm_regs,
    regs_dirty: bool,
    sregs: sys::kvm_sregs,
    sregs_dirty: bool,
    /// Trapped in a syscall whose return value has not been written yet. A
    /// *blocked* syscall (kernel parks the task, sets no return) is retried
    /// by simply running the vcpu again — the interpreter re-executes the
    /// `syscall` instruction because its pc still points at it, but this vcpu
    /// is already past the trampoline's `hlt`, so "running" it would `sysretq`
    /// back to user code with a stale rax. Instead, while this flag is set,
    /// [`KvmVcpu::run`] re-delivers [`Exit::Syscall`] from the cached
    /// registers without entering the guest; [`KvmVcpu::set_syscall_ret`]
    /// (and `reset`) clear it.
    in_syscall: bool,
    /// Debug: linear addresses of armed 4-byte write watchpoints
    /// (`NIXVM_WATCHPOINT`), used to log every write to them. Empty when unarmed.
    watchpoint: Vec<u64>,
    /// Debug: an execute breakpoint (`NIXVM_EBP`); logs `r8`/`rdi` state each
    /// time the address is reached. `None` when unarmed.
    ebp: Option<u64>,
    /// Wall-clock preemption quantum: a per-thread timer breaks the guest out
    /// with `Exit::Interrupted` once this vcpu has had the thread this long,
    /// so a compute-bound guest that never exits still yields the CPU. `None`
    /// disables it. Cached from `NIXVM_QUANTUM_MS` (see [`preempt`] and
    /// [`crate::vcpu::preempt_quantum`]).
    quantum: Option<Duration>,
    /// This vcpu, to the preemption timers (see `preempt::enter`).
    id: u64,
    /// What [`Vcpu::kicker`]'s handles pull this vcpu out of its run with.
    kick: Arc<preempt::Kick>,
    /// The signal mask last given to this vcpu fd (`KVM_SET_SIGNAL_MASK`):
    /// set again when the running thread wants another one.
    run_mask: Option<u64>,
    /// The `CR3` this vcpu's `sregs` currently name, so a context switch (execve
    /// installs fresh page tables; a forked child runs a different address space)
    /// is picked up as a single `KVM_SET_SREGS` before the next run. `None` until
    /// the first run sets it from the guest memory's `cr3()`.
    cur_cr3: Option<u64>,
    /// The `CR3` KVM holds for this vcpu (as of its last `KVM_RUN` or
    /// creation): a TLB flush loads a different one.
    kvm_cr3: u64,
    /// Set by [`Vcpu::flush_tlb`]: force a guest-TLB flush before the next run
    /// because the host edited this address space's page tables in place (a fork's
    /// copy-on-write downgrade of the parent) without the guest reloading cr3.
    tlb_flush_pending: bool,
    /// The address space's [`GuestMemory::tlb_generation`] at this vcpu's last
    /// flush. Another thread of the process editing the page tables moves it,
    /// and this vcpu then flushes before its next run: its TLB survives across
    /// runs, and a stale entry would read or write a page that was unmapped or
    /// replaced (V8's background compiler wrote finished code into the old copy
    /// of a page, and the main thread ran stale code).
    tlb_gen_seen: u64,
    /// The shared physical pool, cached from the running `GuestMemory` so the
    /// fault path can read the pushed `#PF` exception frame lock-free (no
    /// `GuestMemory` borrow — the SMP path holds none). Set on the first run.
    phys: Option<Arc<PhysMem>>,
    /// [`Vcpu::set_single_step`] set `TF` in the user flags; the next `#DB`
    /// (or a `syscall`) takes it out again.
    step_armed: bool,
    /// The syscall being serviced came in through `int $0x80` (the i386
    /// entry). The vcpu is back in user mode already: the gate's frame was
    /// taken off the kernel stack at the exit.
    syscall32: bool,
    /// This thread's TLS descriptors (GDT entries 12-14).
    tls: [u64; GDT_TLS_ENTRIES],
    /// What these TLS entries are, as a tag unique to them (0: all empty, and
    /// the thread runs on the shared GDT). With any in use it runs on the
    /// private GDT of the host thread running it, rewritten from these when
    /// that GDT last held another tag (see [`Self::bind_cpu`]).
    tls_tag: u64,
    /// The process's LDT as last loaded into `LDTR`, and how many of its
    /// descriptors the address space backs at `ctrl::LDT_VA`.
    ldt: Arc<[u64]>,
    ldt_backed: usize,
    /// The syscall came through a fast 32-bit entry: its sixth argument is
    /// on the user stack (see [`Vcpu::syscall_fast32`]).
    fast32: bool,
    /// Where a fast 32-bit syscall returns (the process's vDSO landing pad),
    /// cached from the memory before each run.
    landing32: Option<u64>,
}

// The register caches and run page are noise in a debug dump; the fd
// identifies the vcpu.
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for KvmVcpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvmVcpu").field("fd", &self.fd).finish()
    }
}

// SAFETY: a `KvmVcpu` is owned and run by one thread at a time — the SMP
// scheduler hands each vcpu to a single worker for the duration of a run and
// only moves it between workers between runs (never issuing its ioctls
// concurrently), and KVM permits that migration. Distinct vcpus of one VM *do*
// run concurrently on different workers, which their per-vcpu fds and the
// shared VM's internally-serialized state (the `guest_slot` Mutex, atomic
// page-table stores) support. The raw `run` pointer is a per-vcpu mapping owned
// by this value.
unsafe impl Send for KvmVcpu {}

impl KvmVcpu {
    /// Create a vcpu for a fresh thread, entering user code at `entry` with
    /// stack `stack`. Returns a boxed trait object (a factory, not `Self`).
    #[allow(clippy::new_ret_no_self)]
    pub fn new(vm: Arc<Vm>, entry: u64, stack: u64) -> Result<Box<dyn Vcpu>, VcpuError> {
        let mut v = Self::create(vm)?;
        v.regs = sys::kvm_regs {
            rip: entry,
            rsp: stack,
            rflags: RFLAGS_USER,
            ..Default::default()
        };
        v.regs_dirty = true;
        Ok(Box::new(v))
    }

    /// Create and fully configure a vcpu (CPUID, MSRs, long-mode sregs) with
    /// zeroed general registers; the caller sets rip/rsp.
    fn create(vm: Arc<Vm>) -> Result<Self, VcpuError> {
        let reused = vm.reuse_vcpu();
        let is_new = reused.is_none();
        let (fd, run) = match reused {
            Some(vcpu) => vcpu,
            None => vm.create_vcpu()?,
        };

        // Fixed once a vcpu has run, and already right on a reused one.
        if is_new {
            // SAFETY: `fd` is a live vcpu fd; the cpuid2 struct is valid for the
            // call and the kernel only reads it.
            let ret =
                unsafe { sys::ioctl(&fd, sys::KVM_SET_CPUID2, std::ptr::from_ref(vm.cpuid())) };
            check(ret, "KVM_SET_CPUID2")?;
        }

        // The syscall trampoline wiring (see `super::vm`).
        let entries = [
            (sys::MSR_IA32_STAR, STAR_VALUE),
            (sys::MSR_IA32_LSTAR, LSTAR_VA),
            (sys::MSR_IA32_CSTAR, CSTAR_VA),
            // `sysenter` (Intel): a `hlt` of its own, on the kernel stack.
            (sys::MSR_IA32_SYSENTER_CS, u64::from(SEL_KCODE)),
            (sys::MSR_IA32_SYSENTER_ESP, KSTACK_TOP),
            (sys::MSR_IA32_SYSENTER_EIP, SYSENTER_VA),
            (sys::MSR_IA32_FMASK, FMASK_VALUE),
            (sys::MSR_KERNEL_GS_BASE, 0),
        ];
        let mut msrs = sys::kvm_msrs {
            nmsrs: entries.len() as u32,
            ..Default::default()
        };
        for (i, (index, data)) in entries.into_iter().enumerate() {
            msrs.entries[i] = sys::kvm_msr_entry {
                index,
                reserved: 0,
                data,
            };
        }
        // SAFETY: `msrs` is a valid struct whose `nmsrs` bounds the entries.
        let ret = unsafe { sys::ioctl(&fd, sys::KVM_SET_MSRS, std::ptr::from_ref(&msrs)) };
        // KVM_SET_MSRS returns the number of MSRs set; a short count is a failure.
        if check(ret, "KVM_SET_MSRS")? != entries.len() as i32 {
            return Err(VcpuError::Backend(
                "KVM_SET_MSRS set fewer MSRs than requested".into(),
            ));
        }

        // A reused vcpu may still hold the debug registers a debugger gave
        // its last task.
        if !is_new {
            let d = sys::kvm_debugregs {
                dr6: DR6_CLEAR,
                dr7: 0x400,
                ..sys::kvm_debugregs::default()
            };
            // SAFETY: valid struct pointer; the fd is live.
            let _ = unsafe { sys::ioctl(&fd, sys::KVM_SET_DEBUGREGS, std::ptr::from_ref(&d)) };
        }

        // Start from the vcpu's current sregs (sane reset values for the
        // fields we keep, e.g. apic_base) and switch it into flat long mode.
        let mut sregs = sys::kvm_sregs::default();
        // SAFETY: valid out-pointer; the fd is live.
        let ret = unsafe { sys::ioctl(&fd, sys::KVM_GET_SREGS, std::ptr::from_mut(&mut sregs)) };
        check(ret, "KVM_GET_SREGS")?;
        let kvm_cr3 = sregs.cr3;
        init_user_sregs(&mut sregs, vm.fsgsbase());

        // Enable AVX xsave state (XCR0 = x87|SSE|AVX). CR4.OSXSAVE is set in
        // sregs above; a CPL3 guest can't run `xsetbv`, so the host sets XCR0.
        let mut xcrs = sys::kvm_xcrs {
            nr_xcrs: 1,
            ..sys::kvm_xcrs::default()
        };
        xcrs.xcrs[0] = sys::kvm_xcr {
            xcr: 0,
            reserved: 0,
            value: XCR0_AVX,
        };
        // SAFETY: valid struct pointer; the fd is live.
        let ret = unsafe { sys::ioctl(&fd, sys::KVM_SET_XCRS, std::ptr::from_ref(&xcrs)) };
        check(ret, "KVM_SET_XCRS")?;

        // Debug: NIXVM_EBP=0xADDR arms an execute breakpoint on DR0 (fires
        // *before* the instruction); otherwise NIXVM_WATCHPOINT arms up to four
        // 4-byte write watchpoints (DR0..3). Both exit with KVM_EXIT_DEBUG.
        let ebp = crate::env::var("NIXVM_EBP")
            .and_then(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok());
        let watchpoints: Vec<u64> = crate::env::var("NIXVM_WATCHPOINT")
            .map(|s| {
                s.split(',')
                    .filter_map(|p| u64::from_str_radix(p.trim().trim_start_matches("0x"), 16).ok())
                    .take(4)
                    .collect()
            })
            .unwrap_or_default();
        if let Some(addr) = ebp {
            // DR0 execute breakpoint: L0, R/W0=00 (execute), LEN0=00 (1 byte).
            let dbg = sys::kvm_guest_debug {
                control: sys::KVM_GUESTDBG_ENABLE | sys::KVM_GUESTDBG_USE_HW_BP,
                pad: 0,
                debugreg: [addr, 0, 0, 0, 0, 0, 0, (1 << 10) | 1],
            };
            // SAFETY: valid struct pointer; the fd is live.
            let ret =
                unsafe { sys::ioctl(&fd, sys::KVM_SET_GUEST_DEBUG, std::ptr::from_ref(&dbg)) };
            check(ret, "KVM_SET_GUEST_DEBUG")?;
        } else if !watchpoints.is_empty() {
            let mut debugreg = [0u64; 8];
            let mut dr7 = 1u64 << 10; // reserved bit 10
            for (i, &addr) in watchpoints.iter().enumerate() {
                debugreg[i] = addr;
                // DRi: Li (bit 2i), R/Wi=01 write (bits 16+4i..), LENi=11 4-byte.
                dr7 |= 1 << (2 * i); // local enable
                dr7 |= 0b01 << (16 + 4 * i); // write
                dr7 |= 0b11 << (18 + 4 * i); // 4-byte
            }
            debugreg[7] = dr7;
            let dbg = sys::kvm_guest_debug {
                control: sys::KVM_GUESTDBG_ENABLE | sys::KVM_GUESTDBG_USE_HW_BP,
                pad: 0,
                debugreg,
            };
            // SAFETY: valid struct pointer; the fd is live.
            let ret =
                unsafe { sys::ioctl(&fd, sys::KVM_SET_GUEST_DEBUG, std::ptr::from_ref(&dbg)) };
            check(ret, "KVM_SET_GUEST_DEBUG")?;
        }
        let watchpoint = watchpoints;

        Ok(Self {
            vm,
            fd: ManuallyDrop::new(fd),
            run,
            regs: sys::kvm_regs::default(),
            entry_regs: sys::kvm_regs::default(),
            regs_dirty: true,
            sregs,
            sregs_dirty: true,
            in_syscall: false,
            watchpoint,
            ebp,
            quantum: quantum(),
            id: NEXT_VCPU_ID.fetch_add(1, Ordering::Relaxed),
            kick: Arc::default(),
            run_mask: None,
            cur_cr3: None,
            kvm_cr3,
            // A reused vcpu's TLB still holds the previous task's translations,
            // and a page table freed by that task can come back at the same
            // physical address: KVM wouldn't flush on a cr3 it thinks unchanged.
            tlb_flush_pending: !is_new,
            tlb_gen_seen: u64::MAX,
            phys: None,
            step_armed: false,
            syscall32: false,
            tls: [0; GDT_TLS_ENTRIES],
            tls_tag: 0,
            ldt: Arc::from([]),
            ldt_backed: 0,
            fast32: false,
            landing32: None,
        })
    }

    /// Read (and reset) the guest's `DR6`, with `DR7` beside it.
    fn take_dr6(&self) -> (u64, u64) {
        let mut d = sys::kvm_debugregs::default();
        // SAFETY: valid out-pointer; the fd is live.
        let ret = unsafe {
            sys::ioctl(
                &*self.fd,
                sys::KVM_GET_DEBUGREGS,
                std::ptr::from_mut(&mut d),
            )
        };
        if ret.is_err() {
            return (0, 0);
        }
        let (dr6, dr7) = (d.dr6, d.dr7);
        if dr6 & 0x400f != 0 {
            d.dr6 = DR6_CLEAR;
            // SAFETY: valid struct pointer; the fd is live.
            let _ =
                unsafe { sys::ioctl(&*self.fd, sys::KVM_SET_DEBUGREGS, std::ptr::from_ref(&d)) };
        }
        (dr6, dr7)
    }

    /// The x87 control/status words and `MXCSR`, for a floating-point trap's
    /// `si_code`.
    fn fpu_status(&self) -> (u16, u16, u32) {
        let mut fpu = sys::kvm_fpu::default();
        // SAFETY: valid out-pointer; the fd is live.
        let ret = unsafe { sys::ioctl(&*self.fd, sys::KVM_GET_FPU, std::ptr::from_mut(&mut fpu)) };
        if ret.is_err() {
            return (0x37f, 0, 0x1f80);
        }
        // `struct kvm_fpu`: fpr[8][16], then fcw and fsw (u16s at 128),
        // …, mxcsr (u32 at 408).
        let w = fpu.0[16];
        let mxcsr = (fpu.0[51] & 0xffff_ffff) as u32;
        (w as u16, (w >> 16) as u16, mxcsr)
    }

    /// A user-mode exception other than `#PF` vectored to its own trampoline:
    /// take the faulting user state back from the frame the CPU pushed, and
    /// say what it was.
    fn exception_exit(&mut self, vector: u64) -> Exit {
        let has_code = matches!(vector, 11 | 12 | 13 | 17);
        let ksp = self.regs.rsp + if has_code { 8 } else { 0 };
        // [error code,] rip, cs, rflags, rsp, ss.
        let Some(rip) = self.take_user_frame(ksp) else {
            return Exit::IllegalInstruction { pc: self.regs.rip };
        };
        let rflags = self.regs.rflags;
        match vector {
            0 => Exit::ArithmeticFault {
                pc: rip,
                code: 1, // FPE_INTDIV
                vector: 0,
            },
            1 => {
                let (dr6, dr7) = self.take_dr6();
                let hits = dr6 & 0xf;
                let bs = if self.step_armed && rflags & RFLAGS_TF != 0 && hits == 0 {
                    DR6_BS
                } else {
                    dr6 & DR6_BS
                };
                if bs != 0 && std::mem::take(&mut self.step_armed) {
                    self.regs.rflags &= !RFLAGS_TF;
                }
                // An instruction breakpoint is a fault: the resumed
                // instruction must run once without hitting it again.
                if (0..4).any(|i| hits & (1 << i) != 0 && (dr7 >> (16 + 4 * i)) & 3 == 0) {
                    self.regs.rflags |= RFLAGS_RF;
                }
                if hits | bs == 0 {
                    // `INT1`/`ICEBP`.
                    Exit::Breakpoint { pc: rip, code: 1 }
                } else {
                    Exit::DebugTrap {
                        pc: rip,
                        dr6: hits | bs,
                    }
                }
            }
            3 => Exit::Breakpoint { pc: rip, code: 3 },
            6 => Exit::IllegalInstruction { pc: rip },
            16 | 19 => {
                let (cw, sw, mxcsr) = self.fpu_status();
                let err = if vector == 16 {
                    u32::from(sw & !cw & 0x3f)
                } else {
                    mxcsr & !(mxcsr >> 7) & 0x3f
                };
                Exit::ArithmeticFault {
                    pc: rip,
                    code: crate::vcpu::fpe_code(err),
                    vector,
                }
            }
            17 => Exit::Misaligned {
                addr: 0,
                write: false,
            },
            _ => Exit::ProtectionFault { pc: rip },
        }
    }

    /// Back to the user state a gate or exception saved in the frame at `ksp`
    /// on the kernel stack (`rip`, `cs`, `rflags`, `rsp`, `ss`), as its
    /// `iretq` would return: the user `rip`, or `None` when there's no frame.
    fn take_user_frame(&mut self, ksp: u64) -> Option<u64> {
        let ph = self.phys.as_ref()?;
        // (On this host thread's CPU slot's kernel stack: `ksp` is in it.)
        cpu_kstack_pa(ksp)?;
        let at = |va: u64| cpu_kstack_pa(va).map_or(0, |pa| ph.read_u64(pa));
        let (rip, cs, rflags, rsp, ss) = (
            at(ksp),
            at(ksp + 8),
            at(ksp + 16),
            at(ksp + 24),
            at(ksp + 32),
        );
        self.regs.rip = rip;
        self.regs.rsp = rsp;
        self.regs.rflags = rflags;
        self.regs_dirty = true;
        // Only a user code segment can be in a frame from CPL3; anything else
        // goes back to flat 64-bit user mode.
        self.sregs.cs = self
            .segment(cs as u16)
            .filter(|c| c.s == 1 && c.type_ & 8 != 0)
            .unwrap_or_else(user_cs);
        self.sregs.ss = self.segment(ss as u16).unwrap_or_else(user_ss);
        self.sregs_dirty = true;
        Some(rip)
    }

    /// The GDT this thread runs on: the shared one plus its TLS entries.
    fn gdt(&self) -> [u64; GDT_ENTRIES] {
        let mut g = default_gdt();
        g[GDT_ENTRY_TLS_MIN..GDT_ENTRY_TLS_MIN + GDT_TLS_ENTRIES].copy_from_slice(&self.tls);
        g
    }

    /// The segment register a user load of `sel` would give: `None` for a
    /// selector that would fault (outside the GDT, in the LDT, not present,
    /// or not DPL 3), the null selector included.
    fn segment(&self, sel: u16) -> Option<sys::kvm_segment> {
        let idx = usize::from(sel >> 3);
        if sel & 3 != 3 {
            return None;
        }
        let desc = if sel & 4 != 0 {
            // The process's LDT, as far as the CPU can see it.
            *self.ldt.get(idx).filter(|_| idx < self.ldt_backed)?
        } else {
            if idx == 0 || idx >= GDT_ENTRIES {
                return None;
            }
            self.gdt()[idx]
        };
        segment_from_desc(sel, desc).filter(|s| s.dpl == 3)
    }

    /// Note that the TLS entries changed: with none in use the thread runs on
    /// the shared GDT; otherwise it gets a new tag, and the next run loads
    /// its entries into the host thread's GDT (see [`Self::bind_cpu`]).
    fn load_gdt(&mut self) {
        self.tls_tag = if self.tls.iter().all(|&d| d == 0) {
            0
        } else {
            NEXT_TLS_TAG.fetch_add(1, Ordering::Relaxed)
        };
    }

    /// Before a run: run in the CPU slot of the host thread running this
    /// vcpu, as Linux runs a task on its CPU — that CPU's TSS, so its kernel
    /// stack, which no vcpu on another host thread pushes frames onto, and
    /// with TLS entries in use, that CPU's GDT, holding the task's (Linux's
    /// `load_TLS` on a switch). There are only as many slots as host threads
    /// that run vcpus (the SMP workers, and any CPU added since), however
    /// many guest threads there are; TLS entries are written again only when
    /// another thread's ran there since. A thread takes its slot on its first
    /// run, and gives it back when it ends.
    fn bind_cpu(&mut self) -> Result<(), VcpuError> {
        let phys = self.phys.clone().or_else(|| self.vm.pool());
        // (No pool yet: nothing has run, and nothing will before there's one.)
        let gdt = (self.tls_tag != 0 && phys.is_some()).then(|| self.gdt());
        let slot = THREAD_CPU.with(|t| {
            let mut t = t.borrow_mut();
            // (A VM gone since can't share an address with this one while
            // its `Weak` is kept: drop those now.)
            t.retain(|s| s.owner.strong_count() > 0);
            let me = Arc::downgrade(&self.vm);
            let i = if let Some(i) = t.iter().position(|s| Weak::ptr_eq(&s.owner, &me)) {
                i
            } else {
                let slot = self
                    .vm
                    .alloc_cpu_slot()
                    .ok_or_else(|| VcpuError::Backend("more host threads than CPU slots".into()))?;
                t.push(ThreadCpu {
                    owner: me,
                    slot,
                    tag: 0,
                });
                t.len() - 1
            };
            let s = &mut t[i];
            if let (Some(gdt), Some(phys)) = (&gdt, &phys)
                && s.tag != self.tls_tag
            {
                write_gdt_slot(phys, s.slot, gdt);
                s.tag = self.tls_tag;
            }
            Ok::<usize, VcpuError>(s.slot)
        })?;
        let gdt_base = if gdt.is_some() {
            gdt_slot_va(slot)
        } else {
            GDT_BASE
        };
        if self.sregs.gdt.base != gdt_base || self.sregs.tr.base != cpu_tss_va(slot) {
            self.sregs.gdt.base = gdt_base;
            self.sregs.tr.base = cpu_tss_va(slot);
            self.sregs_dirty = true;
        }
        Ok(())
    }

    /// Load the process's LDT into `LDTR` if it changed: its descriptors are
    /// at `ctrl::LDT_VA` in the address space; with none, `LDTR` is unusable.
    fn sync_ldt(&mut self, mem: &GuestMemory) {
        let backed = mem.ldt_backed();
        if Arc::ptr_eq(&self.ldt, mem.ldt()) && self.ldt_backed == backed {
            return;
        }
        self.ldt = Arc::clone(mem.ldt());
        self.ldt_backed = backed;
        self.sregs.ldt = if backed == 0 {
            sys::kvm_segment {
                unusable: 1,
                ..sys::kvm_segment::default()
            }
        } else {
            sys::kvm_segment {
                base: crate::vcpu::ctrl::LDT_VA,
                limit: (backed * 8 - 1) as u32,
                // Linux's GDT_ENTRY_LDT.
                selector: 10 << 3,
                type_: 2,
                present: 1,
                ..sys::kvm_segment::default()
            }
        };
        self.sregs_dirty = true;
    }

    /// Point the vcpu's `sregs.cr3` at `mem`'s address space if it isn't already —
    /// the per-process page-table switch. One `KVM_SET_SREGS` (deferred via the
    /// dirty flag) on a change, nothing on the common same-process run.
    fn sync_cr3(&mut self, mem: &GuestMemory) {
        let generation = mem.tlb_generation();
        if self.tlb_gen_seen != generation {
            self.tlb_gen_seen = generation;
            self.tlb_flush_pending = true;
        }
        let cr3 = mem.cr3();
        if self.cur_cr3 != Some(cr3) {
            self.sregs.cr3 = cr3;
            self.sregs_dirty = true;
            self.cur_cr3 = Some(cr3);
        }
        // Cache the pool handle (once), so the fault path reads the pushed
        // exception frame off this host thread's kernel stack without a
        // `GuestMemory` borrow.
        if self.phys.is_none() {
            self.phys = Some(mem.phys_arc());
        }
        self.landing32 = mem.vdso32_landing();
        self.sync_ldt(mem);
    }

    /// Flush dirty caches to the vcpu, run it once, and refresh the caches.
    ///
    /// With `KVM_CAP_SYNC_REGS` ([`Vm::sync_regs`]) the registers travel in the
    /// `kvm_run` page: the dirty ones are written there and flagged in
    /// `kvm_dirty_regs` (KVM loads them before entering the guest), and KVM
    /// stores both sets back there on the way out — the whole round trip is
    /// the one `KVM_RUN` ioctl. Otherwise each costs its own ioctl.
    fn run_once(&mut self) -> Result<u32, VcpuError> {
        self.bind_cpu()?;
        let sync = self.vm.sync_regs();
        if self.regs_dirty && !sync {
            // SAFETY: valid struct pointer; the fd is live.
            let ret =
                unsafe { sys::ioctl(&*self.fd, sys::KVM_SET_REGS, std::ptr::from_ref(&self.regs)) };
            check(ret, "KVM_SET_REGS")?;
            self.regs_dirty = false;
        }
        if self.tlb_flush_pending {
            // Force the guest TLB to be flushed before this run. KVM flushes
            // when the special registers it is given change cr3 (it takes that
            // for a page-table switch), and only then. Unless cr3 changes
            // anyway, flip its PWT bit (bit 3): the PML4 is then read
            // write-through rather than write-back, still cached and the same
            // table; the next flush flips it back.
            if self.sregs.cr3 == self.kvm_cr3 {
                self.sregs.cr3 ^= CR3_PWT;
            }
            self.sregs_dirty = true;
            self.tlb_flush_pending = false;
        }
        if sync {
            let mut dirty = 0;
            // SAFETY: the run page is a live mapping of this vcpu, which no
            // one else runs or touches now (see the `Send` note); the kernel
            // reads it only inside `KVM_RUN`.
            unsafe {
                if self.regs_dirty {
                    (*self.run).s.regs = self.regs;
                    dirty |= sys::KVM_SYNC_X86_REGS;
                }
                if self.sregs_dirty {
                    (*self.run).s.sregs = self.sregs;
                    dirty |= sys::KVM_SYNC_X86_SREGS;
                }
                (*self.run).kvm_dirty_regs = dirty;
                (*self.run).kvm_valid_regs = sys::KVM_SYNC_X86_REGS | sys::KVM_SYNC_X86_SREGS;
            }
            self.regs_dirty = false;
            self.sregs_dirty = false;
        } else if self.sregs_dirty {
            // SAFETY: valid struct pointer; the fd is live.
            let ret = unsafe {
                sys::ioctl(
                    &*self.fd,
                    sys::KVM_SET_SREGS,
                    std::ptr::from_ref(&self.sregs),
                )
            };
            check(ret, "KVM_SET_SREGS")?;
            self.sregs_dirty = false;
        }

        // Make sure this thread's preemption timer counts a quantum for this
        // vcpu, and that the vcpu runs with its signals (the timer's, a kick's)
        // let in, so a compute-bound guest that never exits is broken out
        // (EINTR, which becomes Exit::Interrupted below).
        if let Some(mask) = preempt::enter(self.id, self.quantum)
            && self.run_mask != Some(mask)
        {
            let m = sys::kvm_signal_mask::new(mask);
            // SAFETY: valid struct pointer; the fd is live.
            let ret =
                unsafe { sys::ioctl(&*self.fd, sys::KVM_SET_SIGNAL_MASK, std::ptr::from_ref(&m)) };
            check(ret, "KVM_SET_SIGNAL_MASK")?;
            self.run_mask = Some(mask);
        }
        self.entry_regs = self.regs;
        // A preemption is a guest that ran a whole quantum without exiting. The
        // timer also counts the host's handling of this vcpu's exits, so an
        // expiry before then (pending at entry, or a short way into the run)
        // only re-arms it for the rest and goes back into the guest.
        let entered = self.quantum.map(|_| std::time::Instant::now());
        let interrupted = loop {
            // A kick already in ends the run before the guest gets anywhere
            // (`immediate_exit`: `KVM_RUN` returns EINTR at once); one landing
            // from here on is a signal that does the same.
            let kicked = self.kick.entering();
            // SAFETY: the run page is a live mapping of this vcpu, which only
            // this thread runs; KVM reads the flag inside `KVM_RUN`.
            unsafe { (*self.run).immediate_exit = u8::from(kicked) };
            // SAFETY: `KVM_RUN` takes no argument; the fd is live and not run
            // concurrently (see the `Send` note).
            let ret = unsafe { sys::ioctl(&*self.fd, sys::KVM_RUN, 0) };
            self.kick.left();
            // SAFETY: as above.
            unsafe { (*self.run).immediate_exit = 0 };
            match ret {
                // EINTR/EAGAIN: a host signal broke us out of the guest.
                Err(err) if !matches!(err.raw_os_error(), Some(4 | 11)) => {
                    return Err(VcpuError::Backend(format!("KVM_RUN failed: {err}")));
                }
                Err(_) => {
                    let (kicked, kick_signal) = self.kick.take();
                    if kicked {
                        break true;
                    }
                    let fired = preempt::interrupted();
                    if let (Some(q), Some(entered)) = (self.quantum, entered)
                        && fired
                        && let Some(rest) = q.checked_sub(entered.elapsed())
                        // (Armed a moment before `entered`: an expiry within
                        // an eighth of the quantum of it is this run's own.)
                        && rest > q / 8
                    {
                        // (KVM loaded what `kvm_dirty_regs` named before it
                        // looked for signals: nothing is left to write.)
                        preempt::rearm(self.id, rest);
                        continue;
                    }
                    if kick_signal && !fired {
                        // A kick for another vcpu, which this thread ran
                        // before: not this run's business.
                        continue;
                    }
                    break true;
                }
                Ok(_) => break false,
            }
        };

        // Refresh both caches so accessors (and `fork`) see the true state.
        if sync {
            // SAFETY: as above; the kernel wrote the page in the `KVM_RUN` that
            // just returned.
            unsafe {
                let unloaded = (*self.run).kvm_dirty_regs;
                if unloaded == 0 {
                    self.regs = (*self.run).s.regs;
                    self.sregs = (*self.run).s.sregs;
                    self.kvm_cr3 = self.sregs.cr3;
                } else {
                    // KVM came back before loading what was written (the
                    // stores then hold its stale state): keep the cache, and
                    // write it again next time.
                    (*self.run).kvm_dirty_regs = 0;
                    self.regs_dirty = true;
                    self.sregs_dirty = true;
                }
            }
        } else {
            // SAFETY: valid out-pointers; the fd is live.
            let ret = unsafe {
                sys::ioctl(
                    &*self.fd,
                    sys::KVM_GET_REGS,
                    std::ptr::from_mut(&mut self.regs),
                )
            };
            check(ret, "KVM_GET_REGS")?;
            // SAFETY: as above.
            let ret = unsafe {
                sys::ioctl(
                    &*self.fd,
                    sys::KVM_GET_SREGS,
                    std::ptr::from_mut(&mut self.sregs),
                )
            };
            check(ret, "KVM_GET_SREGS")?;
            self.kvm_cr3 = self.sregs.cr3;
        }

        if interrupted {
            return Ok(sys::KVM_EXIT_INTR);
        }
        // SAFETY: the run page is a live mapping; the kernel just wrote the
        // exit reason for the KVM_RUN that returned.
        Ok(unsafe { (*self.run).exit_reason })
    }

    /// Drive `KVM_RUN` until a real [`Exit`], having already reconciled memory.
    ///
    /// `mem` is `Some` only on the serial path (a locked run), where it is used
    /// solely to read the value written at a debug watchpoint; the lockless SMP
    /// path passes `None` (no `GuestMemory` borrow is held) and logs the hit
    /// without the value. Everything else — fault-frame recovery, exit decode —
    /// reads the control block via `self.vm`, never guest memory, so it works
    /// identically with or without `mem`.
    fn run_loop(&mut self, mem: Option<&GuestMemory>) -> Result<Exit, VcpuError> {
        loop {
            let reason = self.run_once()?;
            // A kick can catch an IDT entry after the CPU pushed its frame
            // but before the gate's single HLT. The stack belongs to this
            // worker. Finish that instruction and take the frame now, before
            // another task on this worker can overwrite it.
            if reason == sys::KVM_EXIT_INTR && self.sregs.cs.selector & 3 == 0 {
                let at = self.regs.rip;
                if at == FAULT_TRAMP_VA
                    || at == exc_tramp_va(INT80_VECTOR)
                    || exception_vector(at).is_some()
                {
                    continue;
                }
            }
            // Debug watchpoint hit: log the write (value + faulting pc) and
            // resume — the write already completed (a data #DB is a trap).
            if reason == sys::KVM_EXIT_DEBUG {
                // SAFETY: the run page is live; `debug` is the arm the kernel
                // wrote for KVM_EXIT_DEBUG. dr6 bits 0..3 say which DRn matched.
                let (pc, dr6) = unsafe {
                    let d = (*self.run).exit.debug;
                    (d.pc, d.dr6)
                };
                if self.ebp.is_some() {
                    // Execute breakpoint: log the register state each time the
                    // address is reached (for tracing a specific instruction).
                    let r = &self.regs;
                    eprintln!(
                        "[ebp] pc={pc:#x} rax={:#x} rdi={:#x} rsi={:#x} rdx={:#x} rcx={:#x} r8={:#x} rsp={:#x}",
                        r.rax, r.rdi, r.rsi, r.rdx, r.rcx, r.r8, r.rsp
                    );
                    // An execute #DB is a fault (rip unchanged); set RF so the
                    // resumed instruction runs once without re-triggering.
                    self.regs.rflags |= 0x1_0000;
                    self.regs_dirty = true;
                    continue;
                }
                for (i, &addr) in self.watchpoint.iter().enumerate() {
                    if dr6 & (1 << i) != 0 {
                        let val = mem.and_then(|m| m.read_u64(addr).ok()).unwrap_or(0);
                        eprintln!(
                            "[wp] {addr:#x} <- {val:#018x} (pc={pc:#x}) rsp={:#x}",
                            self.regs.rsp
                        );
                    }
                }
                continue;
            }
            let exit = self.decode_exit(reason)?;
            if exit == Exit::Syscall {
                self.in_syscall = true;
                // A step over a `syscall` is the kernel's to report (at its
                // return); the user flags `sysretq` restores lose the `TF`.
                // (After `int $0x80` the flags are back in `rflags`.)
                if std::mem::take(&mut self.step_armed) {
                    if self.syscall32 {
                        self.regs.rflags &= !RFLAGS_TF;
                    } else {
                        self.regs.r11 &= !RFLAGS_TF;
                    }
                    self.regs_dirty = true;
                }
            }
            return Ok(exit);
        }
    }

    /// Decode one exit reason into an [`Exit`].
    fn decode_exit(&mut self, reason: u32) -> Result<Exit, VcpuError> {
        match reason {
            // A `hlt` exit is either the syscall trampoline or the #PF
            // trampoline; the vcpu `rip` (just past the executed `hlt`)
            // distinguishes them.
            sys::KVM_EXIT_HLT if self.regs.rip == FAULT_TRAMP_VA + 1 => {
                // A page fault vectored here at CPL0. The CPU pushed
                // [error_code, RIP, CS, RFLAGS, RSP, SS] onto the kernel stack
                // (now `rsp`). Recover the faulting user state so accessors and
                // signal delivery see it, and report the fault at cr2.
                let ksp = self.regs.rsp;
                // The frame sits on this host thread's CPU slot's kernel
                // stack, which no other host thread's vcpu pushes onto.
                let err = self
                    .phys
                    .as_ref()
                    .zip(cpu_kstack_pa(ksp))
                    .map(|(ph, pa)| ph.read_u64(pa));
                // The exception entered CPL0; restore the user state (in the
                // mode it was in), so the resumed guest re-runs the faulting
                // instruction at CPL3, not with kernel privilege (and its next
                // fault switches to RSP0 again).
                if let Some(err) = err
                    && self.take_user_frame(ksp + 8).is_some()
                {
                    Ok(Exit::MemFault {
                        addr: self.sregs.cr2,
                        write: err & 0x2 != 0, // #PF error-code bit 1 = write
                    })
                } else {
                    // The frame wasn't on the kernel stack (unexpected); fall
                    // back to a bare fault at cr2 rather than crashing.
                    Ok(Exit::MemFault {
                        addr: self.sregs.cr2,
                        write: false,
                    })
                }
            }
            // `int $0x80`: an i386 system call. Back to user mode straight
            // away (the frame is on a kernel stack the task's other threads
            // share), with the syscall to service.
            sys::KVM_EXIT_HLT if self.regs.rip == exc_tramp_va(INT80_VECTOR) + 1 => {
                let ksp = self.regs.rsp;
                if self.take_user_frame(ksp).is_none() {
                    return Ok(Exit::IllegalInstruction { pc: self.regs.rip });
                }
                self.syscall32 = true;
                Ok(Exit::Syscall)
            }
            // `syscall` in compatibility mode: an AMD CPU takes it to
            // `IA32_CSTAR` (an Intel one raises `#UD` itself), and Linux runs
            // it as `entry_SYSCALL_compat`: the second argument is in `%ebp`
            // (`syscall` took `%ecx`), the sixth on the user stack, and it
            // returns to the vDSO's landing pad, just past an `int $0x80`
            // (`do_fast_syscall_32`). `rcx` and `r11` hold the user `rip`
            // and flags.
            sys::KVM_EXIT_HLT if self.regs.rip == CSTAR_VA + 1 => {
                let after = self.regs.rcx;
                self.regs.rip = self.landing32.unwrap_or(after);
                self.regs.rflags = self.regs.r11;
                self.regs.rcx = self.regs.rbp;
                self.regs_dirty = true;
                self.sregs.cs = self.segment(SEL_UCODE32).unwrap_or_else(user_cs);
                self.sregs.ss = user_ss();
                self.sregs_dirty = true;
                self.syscall32 = true;
                self.fast32 = true;
                Ok(Exit::Syscall)
            }
            // `sysenter` (an Intel CPU; AMD's raise `#UD` in long mode), as
            // `entry_SYSENTER_compat`: the vDSO put the user stack pointer in
            // `%ebp` and the sixth argument at it, and nothing saved where it
            // came from — it returns to the vDSO's landing pad, in 32-bit
            // mode, with interrupts on.
            sys::KVM_EXIT_HLT if self.regs.rip == SYSENTER_VA + 1 => {
                // With no vDSO there is nowhere to return to: a SIGSEGV at 0.
                let landing = self.landing32.unwrap_or(0);
                self.regs.rip = landing;
                self.regs.rsp = self.regs.rbp & 0xFFFF_FFFF;
                self.regs.rflags = (self.regs.rflags | RFLAGS_IF) & !RFLAGS_TF;
                self.regs_dirty = true;
                self.sregs.cs = self.segment(SEL_UCODE32).unwrap_or_else(user_cs);
                self.sregs.ss = user_ss();
                self.sregs_dirty = true;
                if self.landing32.is_none() {
                    return Ok(Exit::ProtectionFault { pc: 0 });
                }
                self.syscall32 = true;
                self.fast32 = true;
                Ok(Exit::Syscall)
            }
            // Another exception's own trampoline, or a guest `syscall`.
            // For the latter the next KVM_RUN resumes at the `sysretq`.
            sys::KVM_EXIT_HLT => match exception_vector(self.regs.rip.wrapping_sub(1)) {
                Some(vector) => Ok(self.exception_exit(vector)),
                None => Ok(Exit::Syscall),
            },
            sys::KVM_EXIT_MMIO => {
                // SAFETY: the union's `mmio` arm is the one the kernel wrote
                // for this exit reason; all fields are plain old data.
                let mmio = unsafe { (*self.run).exit.mmio };
                Ok(Exit::MemFault {
                    addr: mmio.phys_addr,
                    write: mmio.is_write != 0,
                })
            }
            // Triple fault. The IDT has a #PF gate, so genuine page faults are
            // delivered through the trampoline above and never reach here (the
            // kstack is a pinned control-block frame, so #PF delivery cannot
            // itself fault). A SHUTDOWN is therefore an exception we don't handle
            // — #UD, #GP, #BP, … — reported as an illegal instruction at the
            // faulting `rip`. (cr2 is deliberately *not* consulted: it is sticky
            // from the last real #PF, so with demand paging it is almost always
            // non-zero and would misattribute a #UD as a bogus memory fault.)
            sys::KVM_EXIT_SHUTDOWN => {
                // An AMD host has reset the vcpu by now: report where it entered.
                if self.regs.rip == 0xfff0 {
                    self.regs = self.entry_regs;
                }
                Ok(Exit::IllegalInstruction { pc: self.regs.rip })
            }
            sys::KVM_EXIT_INTR => Ok(Exit::Interrupted),
            sys::KVM_EXIT_FAIL_ENTRY => {
                // SAFETY: as `mmio` — the arm matching the exit reason.
                let fail = unsafe { (*self.run).exit.fail_entry };
                Err(VcpuError::Backend(format!(
                    "KVM_EXIT_FAIL_ENTRY (hardware reason {:#x})",
                    fail.hardware_entry_failure_reason
                )))
            }
            sys::KVM_EXIT_INTERNAL_ERROR => {
                // SAFETY: as `mmio` — the arm matching the exit reason.
                let internal = unsafe { (*self.run).exit.internal };
                Err(VcpuError::Backend(format!(
                    "KVM_EXIT_INTERNAL_ERROR (suberror {})",
                    internal.suberror
                )))
            }
            other => Err(VcpuError::Backend(format!(
                "unexpected KVM exit reason {other}"
            ))),
        }
    }

    /// Architectural x86 register index → cached `kvm_regs` field. The trait
    /// uses encoding order (rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8–r15),
    /// matching `interp_x86`; `kvm_regs` declares them in a different order.
    fn gpr(&self, idx: usize) -> u64 {
        let r = &self.regs;
        match idx {
            0 => r.rax,
            1 => r.rcx,
            2 => r.rdx,
            3 => r.rbx,
            4 => r.rsp,
            5 => r.rbp,
            6 => r.rsi,
            7 => r.rdi,
            8 => r.r8,
            9 => r.r9,
            10 => r.r10,
            11 => r.r11,
            12 => r.r12,
            13 => r.r13,
            14 => r.r14,
            15 => r.r15,
            _ => 0,
        }
    }

    fn set_gpr(&mut self, idx: usize, value: u64) {
        let r = &mut self.regs;
        match idx {
            0 => r.rax = value,
            1 => r.rcx = value,
            2 => r.rdx = value,
            3 => r.rbx = value,
            4 => r.rsp = value,
            5 => r.rbp = value,
            6 => r.rsi = value,
            7 => r.rdi = value,
            8 => r.r8 = value,
            9 => r.r9 = value,
            10 => r.r10 = value,
            11 => r.r11 = value,
            12 => r.r12 = value,
            13 => r.r13 = value,
            14 => r.r14 = value,
            15 => r.r15 = value,
            _ => return,
        }
        self.regs_dirty = true;
    }
}

/// The flat 64-bit user code segment (CPL3).
fn user_cs() -> sys::kvm_segment {
    sys::kvm_segment {
        base: 0,
        limit: 0xFFFF_FFFF,
        selector: SEL_UCODE,
        type_: 0xB, // execute/read, accessed
        present: 1,
        dpl: 3,
        db: 0,
        s: 1,
        l: 1,
        g: 1,
        avl: 0,
        unusable: 0,
        padding: 0,
    }
}

/// The flat 64-bit user data segment (CPL3).
fn user_ss() -> sys::kvm_segment {
    sys::kvm_segment {
        limit: 0xFFFF_FFFF,
        selector: SEL_UDATA,
        type_: 0x3, // read/write, accessed
        dpl: 3,
        db: 1,
        l: 0,
        ..user_cs()
    }
}

/// The segment register `sel` loads from descriptor `desc`; `None` when it
/// isn't present.
fn segment_from_desc(sel: u16, desc: u64) -> Option<sys::kvm_segment> {
    if (desc >> 47) & 1 == 0 {
        return None;
    }
    let g = ((desc >> 55) & 1) as u8;
    let raw_limit = ((desc & 0xFFFF) | ((desc >> 32) & 0xF_0000)) as u32;
    Some(sys::kvm_segment {
        base: ((desc >> 16) & 0xFF_FFFF) | (((desc >> 56) & 0xFF) << 24),
        limit: if g == 1 {
            (raw_limit << 12) | 0xFFF
        } else {
            raw_limit
        },
        selector: sel,
        type_: ((desc >> 40) & 0xF) as u8,
        present: 1,
        dpl: ((desc >> 45) & 3) as u8,
        db: ((desc >> 54) & 1) as u8,
        s: ((desc >> 44) & 1) as u8,
        l: ((desc >> 53) & 1) as u8,
        g,
        avl: ((desc >> 52) & 1) as u8,
        unusable: 0,
        padding: 0,
    })
}

/// A data segment register holding the null selector, as a 64-bit Linux task
/// starts with in `%ds`, `%es`, `%fs` and `%gs` (only their bases count in
/// 64-bit mode). It keeps flat attributes so the bases still apply.
fn null_data() -> sys::kvm_segment {
    sys::kvm_segment {
        selector: 0,
        ..user_ss()
    }
}

/// Switch `sregs` into flat 64-bit user mode: the control block's GDT and
/// page tables, user code/data segments, long mode enabled, and
/// `CR4.FSGSBASE` where the guest's CPU has the instructions (`fsgsbase`).
/// Everything not set here (apic_base, interrupt_bitmap) keeps its current
/// value.
fn init_user_sregs(sregs: &mut sys::kvm_sregs, fsgsbase: bool) {
    let code = user_cs();
    let data = user_ss();
    sregs.cs = code;
    sregs.ss = data;
    sregs.ds = null_data();
    sregs.es = null_data();
    sregs.fs = null_data();
    sregs.gs = null_data();
    // The real TSS: the CPU switches to its RSP0 on a CPL3→CPL0 exception (a
    // #PF vectoring through the IDT), where it pushes the exception frame the
    // host reads back. The shared one here; each run takes its host thread's
    // CPU slot's (`KvmVcpu::bind_cpu`).
    sregs.tr = sys::kvm_segment {
        base: super::vm::TSS_BASE,
        limit: 0x67,
        selector: super::vm::SEL_TSS,
        type_: 0xB, // busy 64-bit TSS
        present: 1,
        dpl: 0,
        db: 0,
        s: 0,
        l: 0,
        g: 0,
        avl: 0,
        unusable: 0,
        padding: 0,
    };
    sregs.ldt = sys::kvm_segment {
        unusable: 1,
        ..sys::kvm_segment::default()
    };
    sregs.gdt = sys::kvm_dtable {
        base: GDT_BASE,
        limit: GDT_LIMIT,
        padding: [0; 3],
    };
    // IDT with a #PF gate (see the control block); a page fault vectors to the
    // fault trampoline and exits cleanly with the real register state, instead
    // of triple-faulting (which loses it). Other exceptions still triple-fault.
    sregs.idt = sys::kvm_dtable {
        base: super::vm::IDT_BASE,
        limit: 0xFFF,
        padding: [0; 3],
    };
    sregs.cr0 = CR0_LONG;
    sregs.cr2 = 0;
    // cr3 is this process's real PML4, loaded per-run from the guest memory's
    // `cr3()` (see `sync_cr3`); a placeholder here, overwritten before the first
    // `KVM_RUN`.
    sregs.cr3 = 0;
    sregs.cr4 = CR4_LONG | if fsgsbase { CR4_FSGSBASE } else { 0 };
    sregs.efer = EFER_LONG;
}

impl Vcpu for KvmVcpu {
    fn run(&mut self, mem: &mut GuestMemory) -> Result<Exit, VcpuError> {
        // A trapped syscall whose return was never written is being retried
        // (it blocked) — re-deliver it without touching the guest.
        if self.in_syscall {
            return Ok(Exit::Syscall);
        }
        // Register the pool memslot (once) and point cr3 at this process's page
        // tables, then run under the caller's held memory lock.
        self.vm.ensure_memslot(mem)?;
        self.sync_cr3(mem);
        self.run_loop(Some(mem))
    }

    fn needs_locked_run(&self) -> bool {
        // KVM executes against the mapped memslot: `KVM_RUN` needs no Rust borrow
        // of GuestMemory, so the SMP scheduler runs it with the lock dropped.
        false
    }

    fn reconcile(&mut self, mem: &mut GuestMemory) -> Result<(), VcpuError> {
        // Re-delivering a blocked syscall: `run_bare` returns Syscall without a
        // KVM_RUN, so nothing to prepare.
        if self.in_syscall {
            return Ok(());
        }
        // The one memory-touching step before a lockless run: register the pool
        // memslot (once) and load this process's cr3. With one always-mapped
        // memslot and real per-process page tables there is nothing else to sync —
        // sibling vcpus of any address space run concurrently against the same slot.
        self.vm.ensure_memslot(mem)?;
        self.sync_cr3(mem);
        Ok(())
    }

    fn run_bare(&mut self) -> Result<Exit, VcpuError> {
        if self.in_syscall {
            return Ok(Exit::Syscall);
        }
        self.run_loop(None)
    }

    fn syscall_nr(&self) -> u64 {
        if self.syscall32 {
            return self.regs.rax & 0xFFFF_FFFF;
        }
        self.regs.rax
    }

    fn syscall_ia32(&self) -> bool {
        self.syscall32
    }

    fn syscall_fast32(&self) -> bool {
        self.fast32
    }

    fn fast_syscall32(&self) -> crate::vcpu::vdso32::FastEntry {
        if self.vm.vendor_amd() {
            crate::vcpu::vdso32::FastEntry::Syscall
        } else {
            crate::vcpu::vdso32::FastEntry::Sysenter
        }
    }

    fn syscall_args(&self) -> [u64; 6] {
        if self.syscall32 {
            let r = &self.regs;
            return [r.rbx, r.rcx, r.rdx, r.rsi, r.rdi, r.rbp].map(|v| v & 0xFFFF_FFFF);
        }
        [
            self.regs.rdi,
            self.regs.rsi,
            self.regs.rdx,
            self.regs.r10,
            self.regs.r8,
            self.regs.r9,
        ]
    }

    fn set_syscall_ret(&mut self, value: u64) {
        // rip already points past the trampoline's `hlt`, at the `sysretq`
        // that returns to user code (or, for `int $0x80`, at the user code
        // itself) — only the return register needs writing.
        self.regs.rax = value;
        self.regs_dirty = true;
        self.in_syscall = false;
        self.syscall32 = false;
        self.fast32 = false;
    }

    fn reg(&self, idx: usize) -> u64 {
        self.gpr(idx)
    }
    fn set_reg(&mut self, idx: usize, value: u64) {
        self.set_gpr(idx, value);
    }

    fn pc(&self) -> u64 {
        self.regs.rip
    }
    fn syscall_ip(&self) -> u64 {
        // `int $0x80` returned to user mode at the exit already.
        if self.syscall32 {
            return self.regs.rip;
        }
        // Parked on the trampoline: `syscall` left the user return in rcx.
        self.regs.rcx
    }
    fn set_pc(&mut self, pc: u64) {
        self.regs.rip = pc;
        self.regs_dirty = true;
    }
    fn sp(&self) -> u64 {
        self.regs.rsp
    }
    fn set_sp(&mut self, sp: u64) {
        self.regs.rsp = sp;
        self.regs_dirty = true;
    }
    fn rflags(&self) -> u64 {
        self.regs.rflags
    }
    fn set_rflags(&mut self, value: u64) {
        // Force the always-set reserved bit and keep interrupts enabled at CPL3;
        // clearing IF or the reserved bit would make the vcpu unrunnable.
        self.regs.rflags = (value & 0x00dd_5dd5) | 0x0000_0202;
        self.regs_dirty = true;
    }

    fn set_tls(&mut self, value: u64) {
        // `ARCH_SET_FS` loads the null selector, then the base.
        self.sregs.fs = sys::kvm_segment {
            base: value,
            ..null_data()
        };
        self.sregs_dirty = true;
    }

    fn set_gs_base(&mut self, value: u64) -> bool {
        self.sregs.gs = sys::kvm_segment {
            base: value,
            ..null_data()
        };
        self.sregs_dirty = true;
        true
    }

    fn user_segments(&self) -> (u16, u16) {
        // Parked on the syscall trampoline (CPL0), the user mode is 64-bit:
        // only it has the `syscall` entry.
        if self.sregs.cs.selector & 3 != 3 {
            return (SEL_UCODE, SEL_UDATA);
        }
        (self.sregs.cs.selector, self.sregs.ss.selector)
    }

    fn set_user_segments(&mut self, cs: u16, ss: u16) -> bool {
        let (Some(code), Some(stack)) = (self.segment(cs), self.segment(ss)) else {
            return false;
        };
        // A code segment, and a writable data one for the stack.
        if code.s == 0 || code.type_ & 8 == 0 || stack.s == 0 || stack.type_ & 0xA != 2 {
            return false;
        }
        self.sregs.cs = code;
        self.sregs.ss = stack;
        self.sregs_dirty = true;
        true
    }

    fn segment_selector(&self, seg: usize) -> u16 {
        let s = &self.sregs;
        match seg {
            0 => s.es.selector,
            1 | 2 => {
                let (cs, ss) = self.user_segments();
                if seg == 1 { cs } else { ss }
            }
            3 => s.ds.selector,
            4 => s.fs.selector,
            5 => s.gs.selector,
            _ => 0,
        }
    }

    fn load_data_segment(&mut self, seg: usize, sel: u16) -> bool {
        let new = if sel & !3 == 0 {
            sys::kvm_segment {
                selector: sel,
                ..null_data()
            }
        } else {
            // A data segment, or a readable code one.
            match self.segment(sel) {
                Some(d) if d.s == 1 && (d.type_ & 8 == 0 || d.type_ & 2 != 0) => d,
                _ => return false,
            }
        };
        let reg = match seg {
            0 => &mut self.sregs.es,
            3 => &mut self.sregs.ds,
            4 => &mut self.sregs.fs,
            5 => &mut self.sregs.gs,
            _ => return false,
        };
        *reg = new;
        self.sregs_dirty = true;
        true
    }

    fn tls_desc(&self, i: usize) -> u64 {
        self.tls.get(i).copied().unwrap_or(0)
    }

    fn set_tls_desc(&mut self, i: usize, desc: u64) -> bool {
        if i >= GDT_TLS_ENTRIES {
            return false;
        }
        self.tls[i] = desc;
        self.load_gdt();
        // A data segment register holding the selector is reloaded from the
        // new descriptor (or nulled, if it is gone).
        let sel = ((GDT_ENTRY_TLS_MIN + i) << 3) as u16 | 3;
        let seg = self.segment(sel).unwrap_or_else(null_data);
        for reg in [
            &mut self.sregs.ds,
            &mut self.sregs.es,
            &mut self.sregs.fs,
            &mut self.sregs.gs,
        ] {
            if reg.selector == sel {
                *reg = seg;
            }
        }
        self.sregs_dirty = true;
        true
    }

    fn gs_base(&self) -> u64 {
        self.sregs.gs.base
    }

    fn fs_base(&self) -> Option<u64> {
        Some(self.sregs.fs.base)
    }

    fn set_segment_bases(&mut self, fs: Option<u64>, gs: Option<u64>) -> bool {
        // One the CPU wouldn't take from `wrfsbase` it wouldn't enter the
        // guest with either.
        if !fs.into_iter().chain(gs).all(|b| self.vm.canonical(b)) {
            return false;
        }
        if let Some(fs) = fs {
            self.sregs.fs.base = fs;
        }
        if let Some(gs) = gs {
            self.sregs.gs.base = gs;
        }
        self.sregs_dirty = true;
        true
    }

    /// A signal frame's FPU image is the same `XSAVE` area: Linux always
    /// gives a handler one (Wine reads and rewrites XMM registers in it, and
    /// without it lost them across an exception).
    fn simd_state(&self) -> Vec<u8> {
        self.fp_state()
    }

    fn set_simd_state(&mut self, bytes: &[u8]) {
        self.set_fp_state(bytes);
    }

    /// The `XSAVE` image KVM keeps for the vcpu, cut to the components the
    /// guest has (x87, SSE, AVX: `XCR0` = 7).
    fn fp_state(&self) -> Vec<u8> {
        let mut x = Box::new(sys::kvm_xsave([0; 4096]));
        // SAFETY: valid out-pointer to a 4 KiB buffer; the fd is live.
        let ret = unsafe {
            sys::ioctl(
                &*self.fd,
                sys::KVM_GET_XSAVE,
                std::ptr::from_mut(x.as_mut()),
            )
        };
        if ret.is_err() {
            return Vec::new();
        }
        x.0[..crate::vcpu::X86_XSAVE_SIZE].to_vec()
    }

    fn set_fp_state(&mut self, bytes: &[u8]) {
        let mut x = Box::new(sys::kvm_xsave([0; 4096]));
        // SAFETY: as in `fp_state`.
        let ret = unsafe {
            sys::ioctl(
                &*self.fd,
                sys::KVM_GET_XSAVE,
                std::ptr::from_mut(x.as_mut()),
            )
        };
        if ret.is_err() || bytes.len() < 512 {
            return;
        }
        let n = bytes.len().min(crate::vcpu::X86_XSAVE_SIZE);
        x.0[..n].copy_from_slice(&bytes[..n]);
        // A legacy image: x87 and SSE are in it, whatever the header said.
        if n < 520 {
            x.0[512] |= 3;
        }
        // SAFETY: valid struct pointer; the fd is live.
        let _ = unsafe {
            sys::ioctl(
                &*self.fd,
                sys::KVM_SET_XSAVE,
                std::ptr::from_ref(x.as_ref()),
            )
        };
    }

    fn set_single_step(&mut self, on: bool) {
        if on {
            if self.in_syscall {
                // (Not expected: the result is written back first.)
                self.regs.r11 |= RFLAGS_TF;
            } else {
                // Back to user mode first if the syscall's `sysretq` is
                // pending, so the step is the user's next instruction.
                self.settle_syscall_return();
                self.regs.rflags |= RFLAGS_TF;
            }
            self.step_armed = true;
            self.regs_dirty = true;
        } else if std::mem::take(&mut self.step_armed) {
            self.regs.rflags &= !RFLAGS_TF;
            self.regs.r11 &= !RFLAGS_TF;
            self.regs_dirty = true;
        }
    }

    fn set_debug_regs(&mut self, dr: &[u64; 8]) -> bool {
        // Bit 10 always reads as one; only the enables and the R/W and LEN
        // fields are the debugger's (no GD, LE or GE).
        let mut dr7 = dr[7] & 0xffff_00ff;
        // A breakpoint on the guest's own supervisor pages, which sit in the
        // user half here (where on Linux nothing is mapped, so it would
        // never fire), would fire at CPL0 in the trampolines and exception
        // entry: it stays off.
        for (i, &addr) in dr[..4].iter().enumerate() {
            let len = match (dr7 >> (18 + 4 * i)) & 3 {
                0 => 1,
                1 => 2,
                2 => 8,
                _ => 4,
            };
            if crate::vcpu::ctrl::supervisor_range(addr, len) {
                dr7 &= !(3 << (2 * i));
            }
        }
        let d = sys::kvm_debugregs {
            db: [dr[0], dr[1], dr[2], dr[3]],
            dr6: DR6_CLEAR,
            dr7: dr7 | 0x400,
            ..sys::kvm_debugregs::default()
        };
        // SAFETY: valid struct pointer; the fd is live.
        let ret = unsafe { sys::ioctl(&*self.fd, sys::KVM_SET_DEBUGREGS, std::ptr::from_ref(&d)) };
        ret.is_ok()
    }

    fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
        // A sibling vcpu in the same VM, cloned from the cached (just
        // refreshed) register state — including the mid-trap CPL0 segment
        // state, so the child's resume path is identical to the parent's. The
        // child re-issues the guest slot for its own (forked) memory on its
        // first `run` via the backing-generation seam.
        let mut child = Self::create(self.vm.clone())?;
        child.regs = self.regs;
        child.regs_dirty = true;
        child.sregs = self.sregs;
        child.sregs_dirty = true;
        child.in_syscall = self.in_syscall;
        child.quantum = self.quantum;
        child.syscall32 = self.syscall32;
        child.fast32 = self.fast32;
        child.landing32 = self.landing32;
        // The TLS entries are the child's own copy (Linux's `tls_array` is
        // part of the thread).
        child.tls = self.tls;
        child.phys.clone_from(&self.phys);
        child.load_gdt();
        child.ldt = Arc::clone(&self.ldt);
        child.ldt_backed = self.ldt_backed;
        // The child runs the *child's* address space (a different cr3); force a
        // re-sync on its first run rather than inheriting the parent's cached one.
        child.cur_cr3 = None;
        // FPU/SSE state is not cached host-side; copy it fd-to-fd.
        let mut fpu = sys::kvm_fpu::default();
        // SAFETY: valid out-pointer; both fds are live vcpus of this VM.
        let ret = unsafe { sys::ioctl(&*self.fd, sys::KVM_GET_FPU, std::ptr::from_mut(&mut fpu)) };
        check(ret, "KVM_GET_FPU")?;
        // SAFETY: as above; the kernel only reads the struct.
        let ret = unsafe { sys::ioctl(&*child.fd, sys::KVM_SET_FPU, std::ptr::from_ref(&fpu)) };
        check(ret, "KVM_SET_FPU")?;
        Ok(Box::new(child))
    }

    fn reset(&mut self, entry: u64, sp: u64) {
        self.regs = sys::kvm_regs {
            rip: entry,
            rsp: sp,
            rflags: RFLAGS_USER,
            ..Default::default()
        };
        self.regs_dirty = true;
        // Back to flat user mode (an execve can land mid-trap, with the vcpu
        // still in the trampoline's CPL0 state) and clear TLS.
        init_user_sregs(&mut self.sregs, self.vm.fsgsbase());
        self.sregs.fs.base = 0;
        self.sregs_dirty = true;
        self.in_syscall = false;
        self.syscall32 = false;
        self.fast32 = false;
        // execve empties the TLS entries (`flush_thread`).
        self.tls = [0; GDT_TLS_ENTRIES];
        self.load_gdt();
        // ... and the LDT (`init_user_sregs` left `LDTR` unusable).
        self.ldt = Arc::from([]);
        self.ldt_backed = 0;
        // execve installed fresh page tables in the same GuestMemory: its `cr3()`
        // changed, so drop the cached value and re-sync on the next run.
        self.cur_cr3 = None;
    }

    fn vdso_calibration(&self) -> Option<crate::vcpu::VdsoCal> {
        // Guest TSC frequency (kHz) — the ioctl returns it directly.
        // SAFETY: `KVM_GET_TSC_KHZ` takes no argument; the fd is a live vcpu.
        let khz = unsafe { sys::ioctl(&*self.fd, sys::KVM_GET_TSC_KHZ, 0) };
        let tsc_khz = u64::try_from(khz.ok()?).ok().filter(|&k| k > 0)?;
        // ns ≈ tsc_delta * 1e6 / tsc_khz. As a fixed-point multiply-shift with
        // shift = 32: mult = round(1e6 * 2^32 / tsc_khz). For 1–5 GHz this is
        // ~1.7e9 down to ~8.6e8, comfortably within u64, and the vDSO's 128-bit
        // `mul` + `shrd` keeps full precision.
        let shift: u64 = 32;
        let mult = ((1_000_000u128 << shift) / u128::from(tsc_khz)) as u64;

        // Read the guest TSC (IA32_TSC) and the host clocks as close together as
        // possible so the vDSO's TSC-derived time matches the syscall clock (which
        // reads the same host sources). `CLOCK_MONOTONIC` and `CLOCK_REALTIME`
        // have distinct bases: the vDSO adds the scaled TSC delta to whichever the
        // guest asked for, exactly as the clock-aware `sys_clock_gettime` does.
        // The clocks first: whatever the host does between the two readings
        // then leaves the vDSO's clocks behind the system call's, never
        // ahead (a wait the kernel timed never ends early by them, and
        // `GuestMemory::resync_vdso` brings them up).
        let base_mono_ns = crate::clock::now_monotonic().as_nanos() as u64;
        let base_wall_ns = crate::clock::now_unix().as_nanos() as u64;
        let mut msrs = sys::kvm_msrs {
            nmsrs: 1,
            pad: 0,
            entries: [sys::kvm_msr_entry::default(); sys::MSRS_CAP],
        };
        msrs.entries[0].index = 0x10; // IA32_TSC
        // SAFETY: valid struct; `nmsrs = 1` bounds the entries read/written.
        let got =
            unsafe { sys::ioctl(&*self.fd, sys::KVM_GET_MSRS, std::ptr::from_mut(&mut msrs)) };
        if !matches!(got, Ok(1)) {
            return None;
        }
        let base_tsc = msrs.entries[0].data;
        Some(crate::vcpu::VdsoCal {
            mult,
            shift,
            base_tsc,
            base_mono_ns,
            base_wall_ns,
        })
    }

    fn set_syscall_carry(&mut self, carry: bool) {
        // Parked on the trampoline, the `sysretq` about to run loads the
        // user's flags from r11: the carry goes there, and the guest returns
        // as it would from any call. (Anywhere else the flags are live.)
        if self.sregs.cs.selector & 3 == 3 {
            let f = self.regs.rflags;
            self.set_rflags(if carry { f | 1 } else { f & !1 });
            return;
        }
        self.regs.r11 = (self.regs.r11 & !1) | u64::from(carry);
        self.regs_dirty = true;
    }

    fn settle_syscall_return(&mut self) {
        // Software `sysretq`: what the trampoline's `sysretq` would have done to
        // return the guest from CPL0 to CPL3 — rip←rcx, rflags←r11, and the flat
        // user segments. Called when the host is about to redirect the guest away
        // from that pending `sysretq` (signal delivery / `rt_sigreturn`), so the
        // handler and the resumed user code run at CPL3 rather than supervisor.
        //
        // A signal can also arrive while the guest is in user mode, between two
        // of its own instructions. There's no `sysretq` pending then, and `rcx`
        // and `r11` are just whatever the program had in them.
        if self.sregs.cs.selector & 3 == 3 {
            // `int $0x80` returned to user mode at the exit: only the syscall
            // is left to finish.
            if std::mem::take(&mut self.syscall32) {
                self.in_syscall = false;
                self.fast32 = false;
            }
            return;
        }
        self.regs.rip = self.regs.rcx;
        self.regs.rflags = self.regs.r11;
        self.regs_dirty = true;
        // `sysretq` loads just these two; `%ds` and `%es` are the user's own.
        self.sregs.cs = user_cs();
        self.sregs.ss = user_ss();
        self.sregs_dirty = true;
        // The trampoline `sysretq` will not run; the syscall is logically done.
        self.in_syscall = false;
    }

    /// Interrupted in user mode, the guest is between two of its own instructions,
    /// and a signal can be delivered there. In the syscall or exception trampolines
    /// (CPL0) it can't, so it waits for the next preemption or syscall.
    fn async_signal_boundary(&self) -> bool {
        if self.in_syscall || self.sregs.cs.selector & 3 != 3 {
            return false;
        }
        // Nor while KVM holds an exception it's partway through delivering: it
        // would be injected on re-entry, against whatever the signal set up.
        // `struct kvm_vcpu_events` begins { injected, nr, has_error_code, pending }.
        let mut events = [0u8; 64];
        // SAFETY: the fd is live, and the buffer is the 64-byte struct this ioctl
        // fills.
        let ret = unsafe { sys::ioctl(&*self.fd, sys::KVM_GET_VCPU_EVENTS, events.as_mut_ptr()) };
        matches!(ret, Ok(0)) && events[0] == 0 && events[3] == 0
    }

    /// Back in user mode at an instruction boundary, wherever the trampolines
    /// left it: a blocked `syscall` (parked on the trampoline, its return
    /// never written) is rewound onto the `syscall` instruction, with the user
    /// flags `syscall` saved in `r11` and `rax` still the number; an answered
    /// one whose `sysretq` hasn't run yet is completed. Interrupted inside an
    /// exception trampoline, or with an event KVM is part-way through
    /// injecting, it's [`Busy`](crate::vcpu::Quiesced::Busy).
    fn quiesce(&mut self) -> crate::vcpu::Quiesced {
        use crate::vcpu::Quiesced;
        if self.syscall32 {
            // `int $0x80` (or a fast entry made one) is back in user mode
            // just past the `int $0x80` — a fast one at the vDSO's landing
            // pad, just past its — with no result: back onto it, to issue
            // it again (`eax` is still the number; the kernel put a fast
            // entry's sixth argument in `ebp`).
            if !self.in_syscall || self.sregs.cs.selector & 3 != 3 {
                return Quiesced::Busy;
            }
            self.regs.rip = self.regs.rip.wrapping_sub(2);
            self.regs_dirty = true;
            self.in_syscall = false;
            self.syscall32 = false;
            self.fast32 = false;
            return Quiesced::Ready;
        }
        let at_sysret = self.regs.rip == LSTAR_VA + 1;
        let cpl0 = self.sregs.cs.selector & 3 != 3;
        if self.in_syscall || (cpl0 && self.regs.rip == LSTAR_VA) {
            // Trapped (or about to trap: interrupted on the `hlt` itself)
            // with no result: back onto the 2-byte `syscall`, to issue it
            // again. `rcx`/`r11` are what `syscall` wrote; it writes them
            // again.
            if !cpl0 || !(at_sysret || self.regs.rip == LSTAR_VA) {
                return Quiesced::Busy;
            }
            self.regs.rip = self.regs.rcx.wrapping_sub(2);
            self.regs.rflags = (self.regs.r11 & 0x00dd_5dd5) | RFLAGS_USER;
            self.regs_dirty = true;
            self.sregs.cs = user_cs();
            self.sregs.ss = user_ss();
            self.sregs_dirty = true;
            self.in_syscall = false;
            return Quiesced::Ready;
        }
        if cpl0 {
            if !at_sysret {
                return Quiesced::Busy;
            }
            // Answered: do the pending `sysretq`.
            self.settle_syscall_return();
        }
        if !self.async_signal_boundary() {
            return Quiesced::Busy;
        }
        Quiesced::Ready
    }

    fn load_ldt(&mut self, mem: &GuestMemory) {
        self.sync_ldt(mem);
        self.sregs_dirty = true;
    }

    /// [`preempt::Kick`]: a signal at the thread in `KVM_RUN` with this
    /// vcpu, or `immediate_exit` on its next entry.
    fn kicker(&self) -> Option<crate::vcpu::Kick> {
        let kick = Arc::clone(&self.kick);
        Some(Arc::new(move || kick.kick()))
    }

    fn flush_tlb(&mut self) {
        // Have `run_once` change cr3 (a plain same-cr3 `KVM_SET_SREGS`
        // does not flush), so a host-side page-table change (fork's parent CoW
        // downgrade) is seen by the vcpu instead of shadowed by a stale TLB entry.
        self.tlb_flush_pending = true;
    }
}

impl Drop for KvmVcpu {
    fn drop(&mut self) {
        // The fd and the `kvm_run` mapping go together to the VM's idle list.
        // SAFETY: `self.fd` is taken once, here, and never touched after.
        let fd = unsafe { ManuallyDrop::take(&mut self.fd) };
        self.vm.recycle_vcpu(fd, self.run);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcpu::{Prot, mem::PAGE_SIZE};

    #[test]
    fn a_kick_at_an_idt_gate_consumes_the_frame_before_yielding() {
        let vm = match Vm::new() {
            Ok(vm) => Arc::new(vm),
            Err(e) => {
                eprintln!("skipping KVM test: {e}");
                return;
            }
        };
        let base = 0x1_0000;
        let sp = base + 0x8000;
        let mut mem = GuestMemory::new(base, 64 * 1024);
        mem.map(base, PAGE_SIZE, Prot::rwx()).unwrap();
        // mov eax, [rax] (null), int $0x80, ud2.
        mem.write_init(base, &[0x8b, 0x00, 0xcd, 0x80, 0x0f, 0x0b])
            .unwrap();
        let mut v = KvmVcpu::create(vm).unwrap();
        v.quantum = None;
        for (offset, gate, expected, pc) in [
            (
                0,
                FAULT_TRAMP_VA,
                Exit::MemFault {
                    addr: 0,
                    write: false,
                },
                base,
            ),
            (2, exc_tramp_va(INT80_VECTOR), Exit::Syscall, base + 4),
            (
                4,
                exc_tramp_va(6),
                Exit::IllegalInstruction { pc: base + 4 },
                base + 4,
            ),
        ] {
            v.reset(base + offset, sp);
            v.reconcile(&mut mem).unwrap();
            // Let the CPU build a real exception frame. Rewind the one-byte
            // HLT, then force EINTR exactly between the push and the HLT.
            loop {
                let reason = v.run_once().unwrap();
                if reason != sys::KVM_EXIT_INTR {
                    assert_eq!(reason, sys::KVM_EXIT_HLT);
                    break;
                }
            }
            assert_eq!(v.regs.rip, gate + 1);
            v.regs.rip = gate;
            v.regs_dirty = true;
            v.kick.kick();
            assert_eq!(v.run_bare().unwrap(), expected);
            assert_eq!((v.pc(), v.sp()), (pc, sp));
            assert_eq!(v.sregs.cs.selector & 3, 3);
        }
    }
}
