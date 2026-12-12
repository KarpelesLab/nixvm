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

/// The CPU backend a Darwin program of `arch` runs on: rsemu's AArch64 core
/// for arm64 (its vcpus have the `TPIDRRO_EL0` Darwin's thread pointer is
/// in). Other backends come later (docs/darwin.md).
///
/// # Errors
/// What can't run it here, for the user.
pub fn backend(arch: crate::abi::Arch) -> Result<Box<dyn crate::vcpu::Backend>, String> {
    match arch {
        #[cfg(feature = "rsemu")]
        crate::abi::Arch::Aarch64 => crate::vcpu::rsemu::RsemuBackend::new(arch)
            .map(|b| Box::new(b) as Box<dyn crate::vcpu::Backend>)
            .map_err(|e| e.to_string()),
        #[cfg(not(feature = "rsemu"))]
        crate::abi::Arch::Aarch64 => Err(
            "arm64 Darwin programs run on rsemu's CPU core: this nixvm was built without the \
             `rsemu` feature"
                .into(),
        ),
        crate::abi::Arch::X86_64 => {
            Err("x86-64 Darwin programs aren't supported yet (docs/darwin.md)".into())
        }
    }
}

/// Load the Darwin program `file` (at `path` in `mounts`) as PID 1: its
/// dynamic linker read from the same root, for a CPU without pointer
/// authentication.
///
/// # Errors
/// A message for the user: no arm64 slice, no dynamic linker, a bad image.
pub fn load_pid1(
    mounts: &mut crate::fs::MountTable,
    mem: &mut crate::vcpu::GuestMemory,
    file: &[u8],
    path: &str,
    spec: &crate::loader::ProcessSpec,
    ncpus: usize,
) -> Result<crate::loader::LoadedImage, String> {
    let arch = load::arch_of(file).ok_or_else(|| format!("{path}: no Mach-O slice nixvm runs"))?;
    let accept = load::accepted(arch, false);
    let exe = macho::select(file, accept)
        .and_then(|s| macho::MachO::parse(s.data))
        .map_err(|e| {
            let pauth = matches!(e, macho::MachoError::NoSlice(ref have) if have.contains("arm64e"));
            if pauth {
                format!(
                    "{path}: {e} — arm64e code needs pointer authentication (FEAT_PAuth), \
                     which this CPU backend doesn't have yet"
                )
            } else {
                format!("{path}: {e}")
            }
        })?;
    let dyld = match &exe.dylinker {
        Some(name) => Some(
            mounts
                .read_file(name)
                .ok_or_else(|| format!("{path}: dynamic linker `{name}` not found in the guest root"))?,
        ),
        None => None,
    };
    let ncpus = u32::try_from(ncpus).unwrap_or(1);
    load::load(mem, file, dyld.as_deref(), accept, path, spec, ncpus)
        .map(|l| l.image)
        .map_err(|e| format!("{path}: {e}"))
}
