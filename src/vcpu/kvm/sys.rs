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
//! [`io::Result`]. The preemption timer's POSIX timer and its signal handler
//! have no oscall equivalent (`timer_create` with `SIGEV_THREAD_ID`, and a
//! non-`SA_RESTART` handler that does nothing), so those stay raw system calls
//! ([`crate::linux_raw`]). The callers own the `unsafe` (with SAFETY notes)
//! where correctness depends on call-site invariants (live fds, valid
//! pointers, struct layouts matching the running kernel's ABI).

#![allow(non_camel_case_types)]
#![allow(dead_code)]

use std::ffi::{c_int, c_ulong, c_void};
use std::io;
use std::time::Duration;

use oscall::mem::{self, Protection, Sharing};
use oscall::{AsHandle, OwnedHandle};

use crate::linux_raw as raw;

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

/// The calling thread's id.
pub fn gettid() -> c_int {
    oscall::thread::id() as c_int
}

// Per-thread wall-clock preemption (see `vcpu::preempt`): a POSIX timer whose
// expiry signal breaks the running thread out of `KVM_RUN` with EINTR. oscall
// has neither the timer nor a plain handler (its signal handlers only record
// the signal and restart nothing on purpose), so these are raw system calls.

/// Install `handler` for `signum` with no flags — in particular no
/// `SA_RESTART`, so the signal's delivery interrupts `KVM_RUN` (EINTR) instead
/// of restarting it — and an empty mask, as libc's `sigaction` does (with the
/// signal-return trampoline set up).
pub fn set_signal_handler(signum: c_int, handler: extern "C" fn(c_int)) -> io::Result<()> {
    raw::set_signal_handler(signum, handler, 0)
}

/// A kernel POSIX timer id, from [`timer_create_thread`].
pub type TimerId = c_int;

/// A `CLOCK_MONOTONIC` POSIX timer (steady, unaffected by wall-clock
/// adjustments) whose expiry raises `signo` at thread `tid`
/// (`SIGEV_THREAD_ID`), not the process — so it lands on whichever host thread
/// is blocked in `KVM_RUN`.
pub fn timer_create_thread(signo: c_int, tid: c_int) -> io::Result<TimerId> {
    raw::timer_create_thread(CLOCK_MONOTONIC, signo, tid)
}

/// Arm `id` to expire once after `value`, or disarm it with `None` (a zero
/// expiry). A zero `value` would disarm too, so a sub-nanosecond one still
/// asks for one nanosecond.
pub fn timer_settime(id: TimerId, value: Option<Duration>) -> io::Result<()> {
    let value = value.map_or(raw::Timespec::default(), |d| raw::Timespec {
        tv_sec: d.as_secs() as i64,
        tv_nsec: i64::from(d.subsec_nanos().max(1)),
    });
    raw::timer_settime(id, raw::Timespec::default(), value)
}

/// # Safety
/// `id` must come from [`timer_create_thread`] and not be used after.
pub unsafe fn timer_delete(id: TimerId) -> io::Result<()> {
    raw::timer_delete(id)
}

/// `CLOCK_MONOTONIC`.
pub const CLOCK_MONOTONIC: c_int = 1;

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

/// The leading, layout-stable slice of `struct kvm_run` (the shared
/// kernel↔userspace vcpu page mapped by `mmap` on the vcpu fd). Only the
/// header fields and the exit union are declared; the page's trailing shared
/// register blocks (`kvm_sync_regs` etc.) are unused here and left opaque —
/// the mmap length comes from `KVM_GET_VCPU_MMAP_SIZE`, not this type.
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
    }
}
