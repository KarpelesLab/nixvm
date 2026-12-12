//! Hand-rolled KVM FFI: the ioctls, structs, and constants `vcpu::kvm` needs.
//!
//! Mirrors `vcpu::hvf::sys` in spirit — no KVM crate, just the small slice of
//! `<linux/kvm.h>` this backend actually uses, declared by hand. Every
//! constant and struct size below was verified against the system headers
//! (`ioctl` request numbers encode the struct size, so a wrong layout fails
//! loudly with `EINVAL`/`EFAULT` rather than corrupting memory).
//!
//! The host calls go through [`oscall`] — raw system calls, no libc, so the
//! backend also builds for a libc-free Linux target (fullrust): opening
//! `/dev/kvm` ([`open_kvm`]), the ioctls ([`ioctl`]) and the vcpu's shared
//! `kvm_run` page ([`map_run`]/[`unmap`]), each returning the OS error as an
//! [`io::Result`], and the preemption timer: a POSIX timer aimed at one thread
//! ([`ThreadTimer`]) and the handler of its signal ([`set_signal_handler`]).
//! The callers own the `unsafe` (with SAFETY notes)
//! where correctness depends on call-site invariants (live fds, valid
//! pointers, struct layouts matching the running kernel's ABI).

#![allow(non_camel_case_types)]
#![allow(dead_code)]

use std::ffi::{c_int, c_ulong, c_void};
use std::io;
use std::time::Duration;

use oscall::mem::{self, Protection, Sharing};
use oscall::process::linux::HandlerFlags;
use oscall::time::{Clock, linux::SignalTimer};
use oscall::{AsHandle, OwnedHandle};

/// Open `/dev/kvm` for reading and writing (close-on-exec).
pub fn open_kvm() -> io::Result<OwnedHandle> {
    let opts = oscall::fs::OpenOptions::new().read(true).write(true);
    Ok(oscall::fs::open("/dev/kvm", &opts)?)
}

/// An `ioctl` argument: an integer, or a pointer to the request's struct.
pub trait IoctlArg {
    fn arg(self) -> *mut c_void;
}
macro_rules! ioctl_int {
    ($($t:ty),*) => {$(
        impl IoctlArg for $t {
            fn arg(self) -> *mut c_void {
                std::ptr::without_provenance_mut(self as usize)
            }
        }
    )*};
}
ioctl_int!(i32, u32, u64, usize);
impl<T> IoctlArg for *const T {
    fn arg(self) -> *mut c_void {
        self.cast_mut().cast()
    }
}
impl<T> IoctlArg for *mut T {
    fn arg(self) -> *mut c_void {
        self.cast()
    }
}

/// `ioctl(fd, request, arg)`: what the driver returns (zero for most
/// requests), or its error.
///
/// # Safety
/// `arg` must be what `request` expects: for a pointer, live memory of the
/// struct the request reads or writes.
pub unsafe fn ioctl(fd: impl AsHandle, request: c_ulong, arg: impl IoctlArg) -> io::Result<c_int> {
    // SAFETY: forwarded from the caller.
    Ok(unsafe { oscall::io::unix::ioctl(fd, request, arg.arg()) }?)
}

/// Map the `len`-byte shared `kvm_run` page of the vcpu `fd` (read-write,
/// `MAP_SHARED`, offset 0). Released with [`unmap`].
pub fn map_run(fd: &OwnedHandle, len: usize) -> io::Result<*mut kvm_run> {
    let p = mem::map_file(fd, 0, len, Protection::READ_WRITE, Sharing::Shared)?;
    Ok(p.cast())
}

/// # Safety
/// `[addr, addr+len)` must be a whole mapping made by [`map_run`] that nothing
/// still uses.
pub unsafe fn unmap(addr: *mut kvm_run, len: usize) -> io::Result<()> {
    // SAFETY: forwarded from the caller.
    Ok(unsafe { mem::unmap(addr.cast(), len) }?)
}

/// Give the last close of `fds` to a throwaway child process, so that the
/// host kernel's teardown of a VM (an RCU barrier: tens of milliseconds)
/// runs in it, not in us or in whoever waits for us to exit.
///
/// The child is a `fork` that keeps `fds` and closes every other descriptor
/// at once (so it holds none of our caller's pipes or terminals), then waits
/// for the end of a pipe whose write end this returns, and exits, which
/// closes its copies of `fds`. Drop the write end only after this process's
/// own copies of `fds` (and anything else holding the VM, such as `kvm_run`
/// mappings) are gone: the child's close is then the last one, and pays the
/// teardown. All signals but `SIGKILL` stay blocked in it, so a Ctrl-C
/// meant for us doesn't cut it short (it would only move the teardown into
/// its exit anyway). We don't wait for it: once we exit, it is re-parented
/// to init (or the nearest subreaper), which reaps it; while we live on, it
/// stays a zombie, so this is only for a process about to exit.
///
/// `dont_fork` are page-aligned ranges of memory the child is better without
/// (the guest RAM): marked `MADV_DONTFORK`, they aren't copied into it. They
/// stay so marked.
///
/// `None` (nothing changed) when no child could be made: close as usual.
pub fn hand_off_close(fds: &[c_int], dont_fork: &[(*const u8, usize)]) -> Option<OwnedHandle> {
    use oscall::process::unix::{Fork, fork};
    use oscall::raw::linux::syscall;

    let (read_end, write_end) = oscall::io::pipe().ok()?;
    // Everything below the child runs is prepared here: it may not allocate.
    let mut keep: Vec<c_int> = fds.iter().copied().chain([read_end.as_raw()]).collect();
    keep.sort_unstable();
    keep.dedup();
    for &(ptr, len) in dont_fork {
        let _ = mem::linux::advise(ptr, len, mem::linux::Advice::DontFork);
    }
    // Block every signal around the fork, so the child starts with all of
    // them blocked (no handler of ours ever runs in it).
    let all = !0u64;
    let mut old = 0u64;
    // SAFETY: `rt_sigprocmask(SIG_SETMASK, &all, &old, 8)`: live 8-byte
    // sigsets; the kernel never blocks `SIGKILL`/`SIGSTOP`.
    unsafe { syscall!(RT_SIGPROCMASK, 2usize, &raw const all, &raw mut old, 8usize) }.ok()?;
    // SAFETY: the child makes system calls only, through `reaper`, which
    // takes no lock, doesn't allocate and never returns.
    let forked = unsafe { fork() };
    if let Ok(Fork::Child) = forked {
        // SAFETY: we are the fresh child; `keep` was built before the fork.
        unsafe { reaper(&keep, read_end.as_raw()) }
    }
    // SAFETY: restores the mask saved above; `old` is a live sigset.
    let _ = unsafe { syscall!(RT_SIGPROCMASK, 2usize, &raw const old, 0usize, 8usize) };
    // The child's pidfd goes with `Fork::Parent`: we never wait for it.
    forked.ok().map(|_| write_end)
}

/// The body of [`hand_off_close`]'s child: close every fd but `keep`
/// (sorted), wait for the end of `wait_fd`, exit.
///
/// # Safety
/// Only in the child of a `fork` of a possibly multithreaded process: makes
/// raw system calls only, and exits.
unsafe fn reaper(keep: &[c_int], wait_fd: c_int) -> ! {
    use oscall::raw::linux::syscall;
    const PR_SET_NAME: usize = 15;
    const EINTR: i32 = 4;
    // SAFETY (whole body): raw system calls on descriptors and live,
    // correctly sized buffers; `exit_group` ends the process.
    unsafe {
        // `ps` shows what the leftover process is.
        let name = b"nixvm-vm-close\0";
        let _ = syscall!(PRCTL, PR_SET_NAME, name.as_ptr());
        let mut next = 0u32;
        let mut closed = true;
        for &fd in keep {
            let fd = fd as u32;
            if fd > next {
                closed &= syscall!(CLOSE_RANGE, next, fd - 1, 0usize).is_ok();
            }
            next = fd + 1;
        }
        closed &= syscall!(CLOSE_RANGE, next, u32::MAX, 0usize).is_ok();
        // Without `close_range` (Linux < 5.9) we might hold our caller's
        // pipes open: give up at once, which leaves the teardown to whoever
        // closes last, as without a child.
        if closed {
            let mut byte = 0u8;
            loop {
                match syscall!(READ, wait_fd, &raw mut byte, 1usize) {
                    Err(e) if e.raw_os_error() == EINTR => {}
                    _ => break,
                }
            }
        }
        let _ = syscall!(EXIT_GROUP, 0usize);
    }
    // `exit_group` doesn't return.
    #[allow(clippy::empty_loop)]
    loop {}
}

/// The calling thread's id.
pub fn gettid() -> u32 {
    oscall::thread::id() as u32
}

// Per-thread wall-clock preemption (see `vcpu::preempt`): a POSIX timer whose
// expiry signal breaks the running thread out of `KVM_RUN` with EINTR.

/// Install `handler` for `signum` without `HandlerFlags::RESTART` (no
/// `SA_RESTART`), so the signal's delivery interrupts `KVM_RUN` (EINTR) instead
/// of restarting it; nothing but the signal itself is blocked while it runs.
///
/// # Safety
/// `handler` runs at any point of any thread: it must be async-signal-safe
/// (the preemption handler does nothing at all), and `signum` must be one
/// nothing else in the process handles.
pub unsafe fn set_signal_handler(signum: c_int, handler: extern "C" fn(c_int)) -> io::Result<()> {
    // SAFETY: forwarded from the caller.
    Ok(unsafe {
        oscall::process::linux::set_signal_handler(signum, handler, HandlerFlags::empty())
    }?)
}

/// A `CLOCK_MONOTONIC` POSIX timer (steady, unaffected by wall-clock
/// adjustments) whose expiry raises a signal at one thread
/// (`SIGEV_THREAD_ID`), not the process — so it lands on whichever host thread
/// is blocked in `KVM_RUN`. Deleted when dropped.
#[derive(Debug)]
pub struct ThreadTimer(SignalTimer);

impl ThreadTimer {
    /// A disarmed timer that raises `signo` at thread `tid`.
    pub fn new(signo: c_int, tid: u32) -> io::Result<Self> {
        Ok(Self(SignalTimer::for_thread(Clock::Monotonic, signo, tid)?))
    }

    /// Arm it to expire once after `value` (a zero one still asks for one
    /// nanosecond), or disarm it with `None`.
    pub fn set(&self, value: Option<Duration>) -> io::Result<()> {
        match value {
            Some(d) => self.0.arm(d, None)?,
            None => self.0.disarm()?,
        }
        Ok(())
    }
}

/// The bit of signal `signo` in a kernel `sigset_t` (64 bits on x86-64).
pub const fn signal_bit(signo: c_int) -> u64 {
    1 << (signo - 1)
}

/// Block `signo` in the calling thread's signal mask: its deliveries stay
/// pending until a `KVM_RUN` whose vcpu signal mask lets them in. Returns the
/// mask the thread had before (the kernel's `sigset_t`, signal `n` at bit
/// `n - 1`).
pub fn block_signal(signo: c_int) -> io::Result<u64> {
    let set = signal_bit(signo);
    let mut old = 0u64;
    // SAFETY: `rt_sigprocmask(SIG_BLOCK, &set, &old, 8)`: both pointers are
    // live 8-byte sigsets for the call. Blocking a signal only the preemption
    // timer raises changes nothing the runtime relies on.
    unsafe {
        oscall::raw::linux::syscall!(
            RT_SIGPROCMASK,
            0usize, // SIG_BLOCK
            &raw const set,
            &raw mut old,
            8usize
        )
    }?;
    Ok(old)
}

/// Raise `signo` at thread `tid` of this process (`tgkill`): a vcpu's kick,
/// breaking that thread out of `KVM_RUN`. A thread that has since exited
/// just makes this fail, which is ignored.
pub fn signal_thread(tid: u32, signo: c_int) {
    let pid = oscall::process::id();
    // SAFETY: `tgkill(pid, tid, signo)` takes plain integers; the target is a
    // thread of this very process, whose handler for `signo` does nothing.
    let _ = unsafe { oscall::raw::linux::syscall!(TGKILL, pid, tid, signo) };
}

/// Take a pending `signo` off the calling thread without waiting: whether one
/// was pending. The signal must be blocked (see [`block_signal`]).
pub fn take_pending(signo: c_int) -> bool {
    let set = signal_bit(signo);
    let zero = [0i64; 2]; // a zero `struct timespec`: poll, don't wait
    // SAFETY: `rt_sigtimedwait(&set, NULL, &zero, 8)`: live sigset and
    // timespec, no siginfo wanted.
    let ret = unsafe {
        oscall::raw::linux::syscall!(
            RT_SIGTIMEDWAIT,
            &raw const set,
            0usize,
            &raw const zero,
            8usize
        )
    };
    matches!(ret, Ok(n) if n == signo as usize)
}

/// `struct kvm_signal_mask` with the x86-64 kernel's 8-byte `sigset_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_signal_mask {
    pub len: u32,
    pub sigset: [u8; 8],
}

impl kvm_signal_mask {
    /// The mask `set` (signal `n` at bit `n - 1`).
    pub fn new(set: u64) -> Self {
        Self {
            len: 8,
            sigset: set.to_le_bytes(),
        }
    }
}

/// The KVM API version this backend understands (`KVM_GET_API_VERSION` must
/// return it; it has been 12 since Linux 2.6.22 and is documented stable).
pub const KVM_API_VERSION: c_int = 12;

// ioctl request numbers (x86-64 Linux). The `_IO*` encodings below match the
// values printed from `<linux/kvm.h>` on this host — see the module doc.
pub const KVM_GET_API_VERSION: c_ulong = 0xAE00;
pub const KVM_CREATE_VM: c_ulong = 0xAE01;
pub const KVM_CHECK_EXTENSION: c_ulong = 0xAE03;
pub const KVM_GET_VCPU_MMAP_SIZE: c_ulong = 0xAE04;
pub const KVM_GET_SUPPORTED_CPUID: c_ulong = 0xC008_AE05;
pub const KVM_CREATE_VCPU: c_ulong = 0xAE41;
pub const KVM_SET_USER_MEMORY_REGION: c_ulong = 0x4020_AE46;
pub const KVM_SET_TSS_ADDR: c_ulong = 0xAE47;
pub const KVM_RUN: c_ulong = 0xAE80;
/// `_IOW(KVMIO, 0x8b, struct kvm_signal_mask)`: the signal mask the thread
/// runs with while it is inside `KVM_RUN` on this vcpu.
pub const KVM_SET_SIGNAL_MASK: c_ulong = 0x4004_AE8B;
/// `_IOR(KVMIO, 0x9f, struct kvm_vcpu_events)`.
pub const KVM_GET_VCPU_EVENTS: c_ulong = 0x8040_AE9F;
pub const KVM_GET_REGS: c_ulong = 0x8090_AE81;
pub const KVM_SET_REGS: c_ulong = 0x4090_AE82;
pub const KVM_GET_SREGS: c_ulong = 0x8138_AE83;
pub const KVM_SET_SREGS: c_ulong = 0x4138_AE84;
pub const KVM_SET_MSRS: c_ulong = 0x4008_AE89;
pub const KVM_GET_MSRS: c_ulong = 0xC008_AE88;
/// `_IO(KVMIO, 0xa3)` — returns the guest TSC frequency in kHz as the ioctl
/// return value (used to calibrate the vDSO's `rdtsc` → nanoseconds scaling).
pub const KVM_GET_TSC_KHZ: c_ulong = 0xAEA3;
pub const KVM_GET_FPU: c_ulong = 0x81A0_AE8C;
pub const KVM_SET_FPU: c_ulong = 0x41A0_AE8D;
pub const KVM_SET_CPUID2: c_ulong = 0x4008_AE90;
pub const KVM_SET_XCRS: c_ulong = 0x4188_AEA7;
pub const KVM_SET_GUEST_DEBUG: c_ulong = 0x4048_AE9B;
/// `_IOR/_IOW(KVMIO, 0xa1/0xa2, struct kvm_debugregs)` (128 bytes).
pub const KVM_GET_DEBUGREGS: c_ulong = 0x8080_AEA1;
pub const KVM_SET_DEBUGREGS: c_ulong = 0x4080_AEA2;
/// `_IOR(KVMIO, 0xa4, struct kvm_xsave)` (4096 bytes): the standard-format
/// `XSAVE` area.
pub const KVM_GET_XSAVE: c_ulong = 0x9000_AEA4;
pub const KVM_SET_XSAVE: c_ulong = 0x5000_AEA5;

/// `KVM_CHECK_EXTENSION` capability: the vcpu's registers can travel in the
/// `kvm_run` page (`kvm_run.s`) instead of separate `KVM_GET/SET_*REGS`
/// ioctls. The check returns the `KVM_SYNC_X86_*` fields it supports.
pub const KVM_CAP_SYNC_REGS: c_ulong = 74;
pub const KVM_SYNC_X86_REGS: u64 = 1 << 0;
pub const KVM_SYNC_X86_SREGS: u64 = 1 << 1;
pub const KVM_SYNC_X86_EVENTS: u64 = 1 << 2;

// `kvm_guest_debug.control` flags.
pub const KVM_GUESTDBG_ENABLE: u32 = 0x0000_0001;
pub const KVM_GUESTDBG_SINGLESTEP: u32 = 0x0000_0002;
pub const KVM_GUESTDBG_USE_HW_BP: u32 = 0x0002_0000;

// `kvm_run.exit_reason` values this backend decodes.
pub const KVM_EXIT_IO: u32 = 2;
pub const KVM_EXIT_HLT: u32 = 5;
pub const KVM_EXIT_MMIO: u32 = 6;
pub const KVM_EXIT_SHUTDOWN: u32 = 8;
pub const KVM_EXIT_FAIL_ENTRY: u32 = 9;
pub const KVM_EXIT_INTR: u32 = 10;
pub const KVM_EXIT_INTERNAL_ERROR: u32 = 17;
pub const KVM_EXIT_DEBUG: u32 = 4;

// MSR indices the trampoline setup writes.
pub const MSR_IA32_SYSENTER_CS: u32 = 0x174;
pub const MSR_IA32_SYSENTER_ESP: u32 = 0x175;
pub const MSR_IA32_SYSENTER_EIP: u32 = 0x176;
pub const MSR_IA32_STAR: u32 = 0xC000_0081;
pub const MSR_IA32_LSTAR: u32 = 0xC000_0082;
pub const MSR_IA32_CSTAR: u32 = 0xC000_0083;
pub const MSR_IA32_FMASK: u32 = 0xC000_0084;
pub const MSR_KERNEL_GS_BASE: u32 = 0xC000_0102;

/// General-purpose registers (`KVM_GET_REGS`/`KVM_SET_REGS`). 144 bytes.
/// Field order is the kernel's (rax, rbx, rcx, rdx, …), *not* the x86 register
/// encoding order — the trait-facing index mapping lives in `vcpu.rs`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_regs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub rflags: u64,
}

/// One segment register's hidden-state descriptor cache. 24 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_segment {
    pub base: u64,
    pub limit: u32,
    pub selector: u16,
    pub type_: u8,
    pub present: u8,
    pub dpl: u8,
    pub db: u8,
    pub s: u8,
    pub l: u8,
    pub g: u8,
    pub avl: u8,
    pub unusable: u8,
    pub padding: u8,
}

/// GDTR/IDTR. 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_dtable {
    pub base: u64,
    pub limit: u16,
    pub padding: [u16; 3],
}

/// Special registers (`KVM_GET_SREGS`/`KVM_SET_SREGS`). 312 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_sregs {
    pub cs: kvm_segment,
    pub ds: kvm_segment,
    pub es: kvm_segment,
    pub fs: kvm_segment,
    pub gs: kvm_segment,
    pub ss: kvm_segment,
    pub tr: kvm_segment,
    pub ldt: kvm_segment,
    pub gdt: kvm_dtable,
    pub idt: kvm_dtable,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub cr8: u64,
    pub efer: u64,
    pub apic_base: u64,
    pub interrupt_bitmap: [u64; 4],
}

/// FPU/SSE state (`KVM_GET_FPU`/`KVM_SET_FPU`), 416 bytes. Copied opaquely for
/// `fork` — nothing in nixvm inspects the fields, so the layout is a sized blob.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct kvm_fpu(pub [u64; 52]);

impl Default for kvm_fpu {
    fn default() -> Self {
        Self([0; 52])
    }
}

/// A guest-physical memory slot (`KVM_SET_USER_MEMORY_REGION`). 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_userspace_memory_region {
    pub slot: u32,
    pub flags: u32,
    pub guest_phys_addr: u64,
    pub memory_size: u64,
    pub userspace_addr: u64,
}

/// One MSR write. 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_msr_entry {
    pub index: u32,
    pub reserved: u32,
    pub data: u64,
}

/// Fixed-capacity `struct kvm_msrs` (`KVM_SET_MSRS`): a header followed by
/// `nmsrs` entries. The trampoline setup writes at most [`MSRS_CAP`].
pub const MSRS_CAP: usize = 8;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_msrs {
    pub nmsrs: u32,
    pub pad: u32,
    pub entries: [kvm_msr_entry; MSRS_CAP],
}

/// One CPUID leaf. 40 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_cpuid_entry2 {
    pub function: u32,
    pub index: u32,
    pub flags: u32,
    pub eax: u32,
    pub ebx: u32,
    pub ecx: u32,
    pub edx: u32,
    pub padding: [u32; 3],
}

/// Fixed-capacity `struct kvm_cpuid2` (`KVM_GET_SUPPORTED_CPUID` /
/// `KVM_SET_CPUID2`): a header followed by `nent` entries. 128 leaves is
/// comfortably above what current kernels report (~40).
pub const CPUID_CAP: usize = 128;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct kvm_cpuid2 {
    pub nent: u32,
    pub padding: u32,
    pub entries: [kvm_cpuid_entry2; CPUID_CAP],
}

impl Default for kvm_cpuid2 {
    fn default() -> Self {
        Self {
            nent: 0,
            padding: 0,
            entries: [kvm_cpuid_entry2::default(); CPUID_CAP],
        }
    }
}

// The entries array is deliberately elided — 128 leaves of raw CPUID data.

/// One extended control register (`XCR0`, …) for `KVM_SET_XCRS`. 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_xcr {
    pub xcr: u32,
    pub reserved: u32,
    pub value: u64,
}

/// `struct kvm_xcrs` (`KVM_SET_XCRS`): the guest's extended control registers.
/// We set only `XCR0` so the guest can use the SSE + AVX xsave state — the
/// CPL3 guest has no kernel to run `xsetbv` itself, and without it a runtime's
/// `xgetbv`-based AVX probe reports the feature unusable. 392 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_xcrs {
    pub nr_xcrs: u32,
    pub flags: u32,
    pub xcrs: [kvm_xcr; 16],
    pub padding: [u64; 16],
}
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for kvm_cpuid2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("kvm_cpuid2")
            .field("nent", &self.nent)
            .finish()
    }
}

/// `KVM_EXIT_MMIO` payload: the guest touched a guest-physical address no
/// memory slot covers.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct kvm_run_mmio {
    pub phys_addr: u64,
    pub data: [u8; 8],
    pub len: u32,
    pub is_write: u8,
}

/// `KVM_EXIT_FAIL_ENTRY` payload.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct kvm_run_fail_entry {
    pub hardware_entry_failure_reason: u64,
    pub cpu: u32,
}

/// `KVM_EXIT_INTERNAL_ERROR` payload.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct kvm_run_internal {
    pub suberror: u32,
    pub ndata: u32,
    pub data: [u64; 16],
}

/// `KVM_EXIT_DEBUG` payload (x86 `kvm_debug_exit_arch`): a guest-debug hardware
/// breakpoint/watchpoint fired. `dr6` says which `DRn` matched.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct kvm_run_debug {
    pub exception: u32,
    pub pad: u32,
    pub pc: u64,
    pub dr6: u64,
    pub dr7: u64,
}

/// `struct kvm_guest_debug` (`KVM_SET_GUEST_DEBUG`): arm hardware debug
/// registers on the vcpu. `debugreg` is the flattened x86 `kvm_guest_debug_arch`
/// (`__u64 debugreg[8]` = DR0..DR3, DR6, DR7 in slots 0..=3, 6, 7). 72 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_guest_debug {
    pub control: u32,
    pub pad: u32,
    pub debugreg: [u64; 8],
}

/// `struct kvm_debugregs`: the guest's own `DR0..DR3`, `DR6`, `DR7`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct kvm_debugregs {
    pub db: [u64; 4],
    pub dr6: u64,
    pub dr7: u64,
    pub flags: u64,
    pub reserved: [u64; 9],
}

/// `struct kvm_xsave`: a 4 KiB `XSAVE` image.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct kvm_xsave(pub [u8; 4096]);

/// The per-exit payload union at byte offset 32 of `struct kvm_run`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union kvm_run_exit {
    pub mmio: kvm_run_mmio,
    pub fail_entry: kvm_run_fail_entry,
    pub internal: kvm_run_internal,
    pub debug: kvm_run_debug,
    /// Sized to the kernel's 256-byte exit union so the header layout is exact.
    pub raw: [u64; 32],
}

/// x86 `struct kvm_sync_regs`: the registers `KVM_CAP_SYNC_REGS` moves through
/// the `kvm_run` page. The kernel stores the fields named in
/// `kvm_valid_regs` here when `KVM_RUN` returns, and loads those named in
/// `kvm_dirty_regs` before it enters the guest.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct kvm_sync_regs {
    pub regs: kvm_regs,
    pub sregs: kvm_sregs,
    /// `struct kvm_vcpu_events` (64 bytes), unused here.
    pub events: [u64; 8],
}

/// The leading, layout-stable slice of `struct kvm_run` (the shared
/// kernel↔userspace vcpu page mapped by `mmap` on the vcpu fd): the header,
/// the exit union and the synced registers. The kernel pads `s` to 2 KiB and
/// may put more after it; the mmap length comes from
/// `KVM_GET_VCPU_MMAP_SIZE`, not this type.
#[repr(C)]
pub struct kvm_run {
    pub request_interrupt_window: u8,
    pub immediate_exit: u8,
    pub padding1: [u8; 6],
    pub exit_reason: u32,
    pub ready_for_interrupt_injection: u8,
    pub if_flag: u8,
    pub flags: u16,
    pub cr8: u64,
    pub apic_base: u64,
    pub exit: kvm_run_exit,
    pub kvm_valid_regs: u64,
    pub kvm_dirty_regs: u64,
    pub s: kvm_sync_regs,
}

// The exit union can't be printed without knowing which arm is live.
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for kvm_run {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("kvm_run")
            .field("exit_reason", &self.exit_reason)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ioctl request numbers above encode each struct's size; a layout
    /// drift would make the kernel reject the call. Pin the sizes here so a
    /// bad edit fails at `cargo test` instead of at first KVM use.
    #[test]
    fn abi_struct_sizes_match_linux() {
        assert_eq!(size_of::<kvm_regs>(), 144);
        assert_eq!(size_of::<kvm_segment>(), 24);
        assert_eq!(size_of::<kvm_dtable>(), 16);
        assert_eq!(size_of::<kvm_sregs>(), 312);
        assert_eq!(size_of::<kvm_fpu>(), 416);
        assert_eq!(size_of::<kvm_debugregs>(), 128);
        assert_eq!(size_of::<kvm_userspace_memory_region>(), 32);
        assert_eq!(size_of::<kvm_msr_entry>(), 16);
        assert_eq!(size_of::<kvm_cpuid_entry2>(), 40);
        assert_eq!(std::mem::offset_of!(kvm_run, exit_reason), 8);
        assert_eq!(std::mem::offset_of!(kvm_run, exit), 32);
        assert_eq!(std::mem::offset_of!(kvm_run, kvm_valid_regs), 288);
        assert_eq!(std::mem::offset_of!(kvm_run, kvm_dirty_regs), 296);
        assert_eq!(std::mem::offset_of!(kvm_run, s), 304);
        assert_eq!(std::mem::offset_of!(kvm_run, s.sregs), 448);
        assert_eq!(std::mem::offset_of!(kvm_run, s.events), 760);
        assert_eq!(size_of::<kvm_signal_mask>(), 12);
    }
}
