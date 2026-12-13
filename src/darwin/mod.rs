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
pub mod cache;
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

/// The CPU backend a Darwin program of `arch` runs on. On a macOS arm64 host
/// that may create a VM, Hypervisor.framework: the host's own cores, with the
/// pointer authentication arm64e code needs. Elsewhere (or with
/// `NIXVM_INTERP` asking for a software CPU) rsemu's AArch64 core, which runs
/// arm64 programs only. Other backends come later (docs/darwin.md).
///
/// # Errors
/// What can't run it here, for the user.
pub fn backend(arch: crate::abi::Arch) -> Result<Box<dyn crate::vcpu::Backend>, String> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if arch == crate::abi::Arch::Aarch64
        && !crate::vcpu::interp_forced()
        && let Ok(b) = crate::vcpu::hvf::HvfBackend::new()
    {
        return Ok(Box::new(b));
    }
    match arch {
        #[cfg(feature = "rsemu")]
        crate::abi::Arch::Aarch64 => crate::vcpu::rsemu::RsemuBackend::new(arch)
            .map(|b| Box::new(b) as Box<dyn crate::vcpu::Backend>)
            .map_err(|e| e.to_string()),
        #[cfg(not(feature = "rsemu"))]
        crate::abi::Arch::Aarch64 => Err(
            "arm64 Darwin programs run on rsemu's CPU core (or HVF on a Mac): this nixvm was \
             built without the `rsemu` feature"
                .into(),
        ),
        crate::abi::Arch::X86_64 => {
            Err("x86-64 Darwin programs aren't supported yet (docs/darwin.md)".into())
        }
    }
}

/// `/etc/master.passwd` from `/etc/passwd` (`name:pw:uid:gid:gecos:home:
/// shell`): `name:*:uid:gid::0:0:gecos:home:shell`, no password hashes.
#[must_use]
pub fn master_passwd_from(passwd: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for line in passwd.lines() {
        let f: Vec<&str> = line.split(':').collect();
        if line.starts_with('#') || f.len() != 7 {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        let _ = writeln!(
            out,
            "{}:*:{}:{}::0:0:{}:{}:{}",
            f[0], f[2], f[3], f[4], f[5], f[6]
        );
    }
    out
}

/// A Darwin root whose `/etc/master.passwd` nixvm can't read (a Mac's own
/// `/`, which keeps it from the user nixvm runs as) gets a stand-in made from
/// `/etc/passwd`, `0600` and root's, as the guest sees it: a guest running
/// as root reads the user database there (`getpwuid`), so `ls -l` shows
/// names. It goes in the root's writable layer; an unreadable root keeps
/// its own.
pub fn stand_in_master_passwd(mounts: &mut crate::fs::MountTable) {
    let Some(target) = mounts.follow("/etc/master.passwd") else {
        return;
    };
    if mounts.read_file(&target).is_some() {
        return;
    }
    let Some(passwd) = mounts.read_file("/etc/passwd") else {
        return;
    };
    let text = master_passwd_from(&String::from_utf8_lossy(&passwd));
    let _ = mounts.unlink(&target);
    if mounts.create(&target, 0o600).is_err()
        || mounts.write_at(&target, 0, text.as_bytes()).is_err()
    {
        return;
    }
    let _ = mounts.set_mode(&target, 0o600);
    let _ = mounts.set_owner(&target, Some(0), Some(0));
}

/// The pointer-authentication keys of a new arm64e process, as XNU keys
/// them: the A keys and the data B key (its "JOP" keys, `jop_pid`) are those
/// of the shared region, the same in every process that maps it — the
/// pointers the kernel signs in the shared cache's data are good in all of
/// them — while the instruction B key (return addresses, `rop_pid`) is the
/// process's own, fresh at each exec (and kept by a fork). nixvm has one
/// shared region per host process.
#[must_use]
pub fn process_keys() -> crate::vcpu::PauthKeys {
    let mut k = shared_region_keys();
    k.ib = random_key();
    k
}

/// The shared region's keys: [`process_keys`] without the process's own.
#[must_use]
pub fn shared_region_keys() -> crate::vcpu::PauthKeys {
    static KEYS: std::sync::OnceLock<crate::vcpu::PauthKeys> = std::sync::OnceLock::new();
    *KEYS.get_or_init(|| crate::vcpu::PauthKeys {
        ia: random_key(),
        ib: random_key(),
        da: random_key(),
        db: random_key(),
        ga: random_key(),
        rop_only: false,
    })
}

/// The pointer authentication a new process of `exe` (the program's slice)
/// run by `dyld` (its dynamic linker's, if one) needs: an arm64e program
/// its own keys ([`process_keys`]); an arm64 one whose linker is arm64e (on
/// a Mac, every one: the system's `dyld` and shared cache are arm64e only)
/// return-address signing alone, as XNU runs it; otherwise none.
#[must_use]
pub fn keys_for(exe: macho::Cpu, dyld: Option<macho::Cpu>) -> Option<crate::vcpu::PauthKeys> {
    match (exe, dyld) {
        (macho::Cpu::Arm64e, _) => Some(process_keys()),
        (macho::Cpu::Arm64, Some(macho::Cpu::Arm64e)) => Some(crate::vcpu::PauthKeys {
            rop_only: true,
            ..process_keys()
        }),
        _ => None,
    }
}

fn random_key() -> u128 {
    u128::from(crate::entropy::u64()) << 64 | u128::from(crate::entropy::u64())
}

/// Load the Darwin program `file` (at `path` in `mounts`) as PID 1: its
/// dynamic linker read from the same root. `pauth` says whether the CPU
/// authenticates pointers, so an arm64e slice may run. Returns the image and
/// the pointer authentication its vcpu wants ([`keys_for`]).
///
/// # Errors
/// A message for the user: no slice this CPU runs, no dynamic linker, a bad
/// image.
pub fn load_pid1(
    mounts: &mut crate::fs::MountTable,
    mem: &mut crate::vcpu::GuestMemory,
    file: &[u8],
    path: &str,
    spec: &crate::loader::ProcessSpec,
    ncpus: usize,
    pauth: bool,
) -> Result<(crate::loader::LoadedImage, Option<crate::vcpu::PauthKeys>), String> {
    let arch = load::arch_of(file).ok_or_else(|| format!("{path}: no Mach-O slice nixvm runs"))?;
    let accept = load::accepted(arch, pauth);
    let exe = macho::select(file, accept)
        .and_then(|s| macho::MachO::parse(s.data))
        .map_err(|e| {
            let wants_pauth =
                matches!(e, macho::MachoError::NoSlice(ref have) if have.contains("arm64e"));
            if wants_pauth && !pauth {
                format!(
                    "{path}: {e} — arm64e code needs pointer authentication (FEAT_PAuth), \
                     which this CPU backend doesn't have (HVF on a Mac has it)"
                )
            } else {
                format!("{path}: {e}")
            }
        })?;
    let dyld = match &exe.dylinker {
        Some(name) => Some(mounts.read_file(name).ok_or_else(|| {
            format!("{path}: dynamic linker `{name}` not found in the guest root")
        })?),
        None => None,
    };
    let ncpus = u32::try_from(ncpus).unwrap_or(1);
    load::load(mem, file, dyld.as_deref(), accept, path, spec, ncpus)
        .map(|l| (l.image, keys_for(l.cpu, l.dyld_cpu)))
        .map_err(|e| format!("{path}: {e}"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn master_passwd_is_made_from_passwd() {
        let p = "# note\nroot:*:0:0:System Administrator:/var/root:/bin/sh\nbad line\n";
        assert_eq!(
            super::master_passwd_from(p),
            "# note\nroot:*:0:0::0:0:System Administrator:/var/root:/bin/sh\nbad line\n"
        );
    }
}
