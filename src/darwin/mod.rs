//! Darwin (XNU) guests: Mach-O programs — a macOS userland — run as a second
//! guest *personality* beside Linux. See `docs/darwin.md` for the design.
//!
//! A task is Linux or Darwin by the program it runs (ELF or Mach-O). A Darwin
//! task enters the kernel with Darwin's system-call convention, numbers,
//! flags and structure layouts; the kernel (`kernel::darwin`) translates
//! each call onto the same kernel objects a Linux task uses — files,
//! descriptors, processes, memory — and answers the Darwin-only ones (Mach
//! traps, `sysctl`, the platform calls) itself.
//!
//! This module holds what needs no kernel: the Mach-O reader ([`macho`]),
//! the ABI's facts ([`abi`]) and the program loader ([`load`]).

pub mod abi;
pub mod load;
pub mod macho;

/// `mach_timebase_info`: nixvm's `mach_absolute_time` counts nanoseconds.
pub const TIMEBASE: (u32, u32) = (1, 1);

/// Whether `NIXVM_DARWIN_TRACE` asks for every Darwin system call and trap
/// to be logged (with its result), as `NIXVM_TRACE` does Linux's.
#[must_use]
pub fn trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::is_set("NIXVM_DARWIN_TRACE"))
}
