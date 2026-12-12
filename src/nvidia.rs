//! Opt-in passthrough of the host's NVIDIA GPU: CUDA, NVENC and NVDEC in the
//! guest, on the host's driver.
//!
//! **This weakens the sandbox.** With it on, the guest talks to the host's
//! NVIDIA kernel driver — a large body of privileged code — through
//! `/dev/nvidiactl`, `/dev/nvidia<N>` and `/dev/nvidia-uvm`. nixvm proxies
//! those device files (it opens the host's, translates every pointer and
//! descriptor in the requests, and passes on only the requests, control
//! commands and object classes it knows: see `kernel::nvidia`), but a bug
//! in the driver is still reachable from a hostile guest, and the GPU's
//! memory and engines are shared with the host. Keep it off for untrusted
//! input you wouldn't hand the host's GPU driver directly. It is never on
//! unless asked for: [`crate::sandbox::SandboxBuilder::nvidia`], or the
//! command line's `--nvidia` (`NIXVM_NVIDIA=1`).
//!
//! The guest's userspace driver (`libcuda`, `libnvidia-encode`,
//! `libnvcuvid`, `nvidia-smi`, …) must be exactly the version of the kernel
//! module the host has **loaded** — not what the host's packages hold on
//! disk, which an upgrade not yet followed by a reboot has moved on. So the
//! version comes from the running module only ([`loaded_version`]:
//! `/sys/module/nvidia/version`, `/proc/driver/nvidia/version`), and the
//! libraries from the AzusaOS packages of exactly that version
//! ([`libs_package`], [`core_package`]; see
//! `Azusa::nvidia`, `apkg` feature).
//!
//! Linux on x86-64 with KVM only.
#![cfg_attr(not(all(nixvm_linux, target_arch = "x86_64")), allow(dead_code))]

use std::fmt;

/// Why the NVIDIA passthrough can't be had.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvidiaError(pub String);

impl fmt::Display for NvidiaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NVIDIA passthrough: {}", self.0)
    }
}

impl std::error::Error for NvidiaError {}

fn fail<T>(msg: impl Into<String>) -> Result<T, NvidiaError> {
    Err(NvidiaError(msg.into()))
}

/// One of the host's NVIDIA GPUs: what `/dev/nvidia<minor>` opens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvidiaGpu {
    /// Its device minor (`/dev/nvidia<minor>`).
    pub minor: u32,
    /// Its PCI address (`0000:c1:00.0`).
    pub bus: String,
    /// `/proc/driver/nvidia/gpus/<bus>/information`, as the guest sees it.
    pub information: String,
    /// The host node's device number.
    pub rdev: u64,
}

/// The host's NVIDIA driver as nixvm found it ([`probe`]): what the guest
/// is given with [`crate::sandbox::SandboxBuilder::nvidia`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvidiaHost {
    version: String,
    open_module: bool,
    gpus: Vec<NvidiaGpu>,
    ctl_rdev: u64,
    uvm_rdev: Option<u64>,
    proc_version: String,
    proc_params: String,
    caps: Vec<NvidiaCap>,
}

/// A capability of the driver's (`/proc/driver/nvidia/capabilities/...`):
/// the right its device node (`/dev/nvidia-caps/nvidia-cap<minor>`) stands
/// for, such as reading MIG's state (`mig/monitor`), which NVML asks for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NvidiaCap {
    /// Its path under `/proc/driver/nvidia/capabilities`.
    pub(crate) path: String,
    /// That file, as the guest reads it.
    pub(crate) text: String,
    pub(crate) minor: u32,
    pub(crate) rdev: u64,
}

impl NvidiaHost {
    /// The loaded kernel module's version (`595.99.02`).
    #[must_use]
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Whether it is the open kernel module (`NVIDIA UNIX Open Kernel
    /// Module`) rather than the proprietary one.
    #[must_use]
    pub fn open_module(&self) -> bool {
        self.open_module
    }

    /// The GPUs, by minor.
    #[must_use]
    pub fn gpus(&self) -> &[NvidiaGpu] {
        &self.gpus
    }

    /// Whether the host has `/dev/nvidia-uvm` (CUDA needs it; NVENC alone
    /// doesn't).
    #[must_use]
    pub fn has_uvm(&self) -> bool {
        self.uvm_rdev.is_some()
    }

    pub(crate) fn ctl_rdev(&self) -> u64 {
        self.ctl_rdev
    }

    pub(crate) fn uvm_rdev(&self) -> Option<u64> {
        self.uvm_rdev
    }

    /// `/proc/driver/nvidia/version` as the guest reads it.
    pub(crate) fn proc_version(&self) -> &str {
        &self.proc_version
    }

    /// `/proc/driver/nvidia/params` as the guest reads it.
    pub(crate) fn proc_params(&self) -> &str {
        &self.proc_params
    }

    /// The capabilities the guest sees (MIG's).
    pub(crate) fn caps(&self) -> &[NvidiaCap] {
        &self.caps
    }
}

/// The version in `/sys/module/nvidia/version` (`595.99.02\n`).
#[must_use]
pub fn parse_sys_version(text: &str) -> Option<String> {
    let v = text.trim();
    is_version(v).then(|| v.to_string())
}

/// The version in `/proc/driver/nvidia/version`, and whether the module is
/// the open one. Its first line is one of
///
/// ```text
/// NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.99.02  Release Build  (…)  <date>
/// NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.54.14  Thu Feb 22 01:44:30 UTC 2024
/// ```
#[must_use]
pub fn parse_proc_version(text: &str) -> Option<(String, bool)> {
    let line = text.lines().find(|l| l.starts_with("NVRM version:"))?;
    let rest = &line[line.find("Kernel Module")? + "Kernel Module".len()..];
    let open = line.contains("Open Kernel Module");
    let v = rest.split_whitespace().find(|w| is_version(w))?;
    Some((v.to_string(), open))
}

/// `595.99.02`, `550.54.14`, `470.256.02`: two or three dot-separated
/// numbers, the way NVIDIA numbers its drivers (and the AzusaOS packages).
fn is_version(v: &str) -> bool {
    let parts: Vec<&str> = v.split('.').collect();
    (2..=3).contains(&parts.len())
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

/// The AzusaOS package with the userspace libraries of driver `version`
/// (`libcuda`, `libnvidia-encode`, `libnvcuvid`, …, in its `lib64`).
#[must_use]
pub fn libs_package(version: &str) -> String {
    format!("x11-drivers.nvidia-drivers.libs.{version}.linux.amd64")
}

/// The AzusaOS package with the driver's programs (`nvidia-smi`, in its
/// `sbin`).
#[must_use]
pub fn core_package(version: &str) -> String {
    format!("x11-drivers.nvidia-drivers.core.{version}.linux.amd64")
}

/// The version of the NVIDIA kernel module the host is running, from the
/// module itself (`/sys/module/nvidia/version`, else
/// `/proc/driver/nvidia/version`; the two must agree when both are there).
/// Never from the libraries or the module file on disk: after an upgrade
/// without a reboot those are the next version, which the running module
/// refuses to talk to.
///
/// # Errors
/// No NVIDIA module loaded, or files that don't say a version.
pub fn loaded_version() -> Result<(String, bool), NvidiaError> {
    let sys = std::fs::read_to_string("/sys/module/nvidia/version").ok();
    let proc = std::fs::read_to_string("/proc/driver/nvidia/version").ok();
    version_from(sys.as_deref(), proc.as_deref())
}

/// [`loaded_version`] from the two files' contents.
fn version_from(sys: Option<&str>, proc: Option<&str>) -> Result<(String, bool), NvidiaError> {
    let from_sys = sys.map(|t| {
        parse_sys_version(t)
            .ok_or_else(|| NvidiaError(format!("/sys/module/nvidia/version says {t:?}")))
    });
    let from_proc = proc.map(|t| {
        parse_proc_version(t).ok_or_else(|| {
            NvidiaError(format!(
                "/proc/driver/nvidia/version doesn't name a version: {:?}",
                t.lines().next().unwrap_or("")
            ))
        })
    });
    match (from_sys, from_proc) {
        (None, None) => fail(
            "no NVIDIA kernel module is loaded (no /sys/module/nvidia/version or \
             /proc/driver/nvidia/version)",
        ),
        (Some(s), None) => Ok((s?, false)),
        (None, Some(p)) => p,
        (Some(s), Some(p)) => {
            let (s, (p, open)) = (s?, p?);
            if s == p {
                Ok((s, open))
            } else {
                fail(format!(
                    "the loaded module's version is unclear: /sys/module/nvidia/version says \
                     {s}, /proc/driver/nvidia/version {p}"
                ))
            }
        }
    }
}

/// Find the host's NVIDIA driver: the loaded module's version, its GPUs and
/// device nodes. Opening `/dev/nvidiactl` is tried, so a missing group
/// membership shows here rather than in the guest.
///
/// # Errors
/// Not Linux on x86-64, no driver loaded, no GPU, or device nodes this user
/// can't open.
#[cfg(all(nixvm_linux, target_arch = "x86_64"))]
pub fn probe() -> Result<NvidiaHost, NvidiaError> {
    use std::os::unix::fs::MetadataExt;
    let (version, open_module) = loaded_version()?;
    let rdev = |path: &str| std::fs::metadata(path).map(|m| m.rdev());
    let Ok(ctl_rdev) = rdev("/dev/nvidiactl") else {
        return fail("/dev/nvidiactl is missing (is the driver's device node made?)");
    };
    if let Err(e) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/nvidiactl")
    {
        return fail(format!(
            "can't open /dev/nvidiactl: {e} (is this user in the group that owns \
             /dev/nvidia*, often `video`?)"
        ));
    }
    let mut gpus = Vec::new();
    if let Ok(dir) = std::fs::read_dir("/proc/driver/nvidia/gpus") {
        for entry in dir.flatten() {
            let bus = entry.file_name().to_string_lossy().into_owned();
            let Ok(information) = std::fs::read_to_string(entry.path().join("information")) else {
                continue;
            };
            let Some(minor) = information
                .lines()
                .find_map(|l| l.strip_prefix("Device Minor:"))
                .and_then(|m| m.trim().parse::<u32>().ok())
            else {
                continue;
            };
            let Ok(rdev) = rdev(&format!("/dev/nvidia{minor}")) else {
                continue;
            };
            gpus.push(NvidiaGpu {
                minor,
                bus,
                information,
                rdev,
            });
        }
    }
    gpus.sort_by_key(|g| g.minor);
    if gpus.is_empty() {
        return fail("the driver is loaded but reports no GPU this user can reach");
    }
    let proc_version = std::fs::read_to_string("/proc/driver/nvidia/version")
        .unwrap_or_else(|_| format!("NVRM version: NVIDIA UNIX x86_64 Kernel Module  {version}\n"));
    let params = std::fs::read_to_string("/proc/driver/nvidia/params").unwrap_or_default();
    Ok(NvidiaHost {
        version,
        open_module,
        gpus,
        ctl_rdev,
        uvm_rdev: rdev("/dev/nvidia-uvm").ok(),
        proc_version,
        proc_params: guest_params(&params),
        caps: probe_caps(),
    })
}

/// The MIG capabilities (`mig/config`, `mig/monitor`, and each GPU's) whose
/// device nodes are there: NVML won't start without being able to ask for
/// them. Their files say `DeviceFileModify: 0` to the guest, as
/// [`guest_params`] does for the main nodes.
#[cfg(all(nixvm_linux, target_arch = "x86_64"))]
fn probe_caps() -> Vec<NvidiaCap> {
    use std::os::unix::fs::MetadataExt;
    const ROOT: &str = "/proc/driver/nvidia/capabilities";
    let mut dirs = vec![String::new()];
    let mut out = Vec::new();
    while let Some(rel) = dirs.pop() {
        let Ok(rd) = std::fs::read_dir(format!("{ROOT}/{rel}")) else {
            continue;
        };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let path = if rel.is_empty() {
                name
            } else {
                format!("{rel}/{name}")
            };
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                dirs.push(path);
                continue;
            }
            // Only MIG's: the fabric ones are for multi-node setups.
            if !path.starts_with("mig/") && !path.contains("/mig/") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(e.path()) else {
                continue;
            };
            let Some(minor) = text
                .lines()
                .find_map(|l| l.strip_prefix("DeviceFileMinor:"))
                .and_then(|m| m.trim().parse::<u32>().ok())
            else {
                continue;
            };
            let Ok(meta) = std::fs::metadata(format!("/dev/nvidia-caps/nvidia-cap{minor}")) else {
                continue;
            };
            let text = text
                .lines()
                .map(|l| {
                    if l.starts_with("DeviceFileModify:") {
                        "DeviceFileModify: 0\n".to_string()
                    } else {
                        format!("{l}\n")
                    }
                })
                .collect();
            out.push(NvidiaCap {
                path,
                text,
                minor,
                rdev: meta.rdev(),
            });
        }
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// Off Linux/x86-64: never.
///
/// # Errors
/// Always.
#[cfg(not(all(nixvm_linux, target_arch = "x86_64")))]
pub fn probe() -> Result<NvidiaHost, NvidiaError> {
    fail("only on a Linux x86-64 host (with KVM)")
}

/// The host's `/proc/driver/nvidia/params` for the guest: as is, but
/// `ModifyDeviceFiles: 0`, so the userspace driver leaves the guest's device
/// nodes alone (they're nixvm's, and right) instead of trying to make them
/// again with the host's owner and mode.
fn guest_params(host: &str) -> String {
    let mut out = String::new();
    let mut seen = false;
    for line in host.lines() {
        if line.starts_with("ModifyDeviceFiles:") {
            out.push_str("ModifyDeviceFiles: 0\n");
            seen = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !seen {
        out.push_str("ModifyDeviceFiles: 0\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: &str = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.99.02  \
                        Release Build  (portage@localhost)  Thu Sep 10 17:09:20 JST 2026\n\
                        GCC version:  gcc version 15.3.0 (Gentoo 15.3.0 p8) \n";
    const PROPRIETARY: &str = "NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.54.14  \
                               Thu Feb 22 01:44:30 UTC 2024\n\
                               GCC version:  gcc version 12.2.0 (Debian 12.2.0-14)\n";

    #[test]
    fn versions_from_the_loaded_module() {
        assert_eq!(
            parse_proc_version(OPEN),
            Some(("595.99.02".to_string(), true))
        );
        assert_eq!(
            parse_proc_version(PROPRIETARY),
            Some(("550.54.14".to_string(), false))
        );
        assert_eq!(
            parse_sys_version("595.99.02\n").as_deref(),
            Some("595.99.02")
        );
        assert_eq!(parse_sys_version("470.256\n").as_deref(), Some("470.256"));
        assert_eq!(parse_sys_version("garbage"), None);
        assert_eq!(parse_proc_version("GCC version: 15\n"), None);
        assert_eq!(
            parse_proc_version("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64\n"),
            None
        );
    }

    #[test]
    fn the_two_files_must_agree() {
        assert_eq!(
            version_from(Some("595.99.02\n"), Some(OPEN)),
            Ok(("595.99.02".to_string(), true))
        );
        assert_eq!(
            version_from(Some("595.99.02\n"), None),
            Ok(("595.99.02".to_string(), false))
        );
        assert_eq!(
            version_from(None, Some(PROPRIETARY)),
            Ok(("550.54.14".to_string(), false))
        );
        let e = version_from(Some("596.10.01\n"), Some(OPEN)).unwrap_err();
        assert!(
            e.0.contains("596.10.01") && e.0.contains("595.99.02"),
            "{e}"
        );
        assert!(
            version_from(None, None)
                .unwrap_err()
                .0
                .contains("no NVIDIA")
        );
        assert!(version_from(Some("x\n"), None).is_err());
    }

    #[test]
    fn packages_are_named_by_version() {
        assert_eq!(
            libs_package("595.99.02"),
            "x11-drivers.nvidia-drivers.libs.595.99.02.linux.amd64"
        );
        assert_eq!(
            core_package("595.99.02"),
            "x11-drivers.nvidia-drivers.core.595.99.02.linux.amd64"
        );
    }

    #[test]
    fn the_guest_never_remakes_device_files() {
        let p =
            guest_params("ResmanDebugLevel: 4294967295\nModifyDeviceFiles: 1\nDeviceFileGID: 27\n");
        assert_eq!(
            p,
            "ResmanDebugLevel: 4294967295\nModifyDeviceFiles: 0\nDeviceFileGID: 27\n"
        );
        assert_eq!(guest_params(""), "ModifyDeviceFiles: 0\n");
    }
}
