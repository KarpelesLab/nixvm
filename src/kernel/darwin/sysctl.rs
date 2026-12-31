//! `sysctl` and `sysctlbyname`: the `kern.*` and `hw.*` values libSystem,
//! `uname` and friends read.
//!
//! Each value is known by name; the ones with a fixed MIB (`{CTL_KERN,
//! KERN_OSTYPE}` = `{1, 1}`, …) by that too. A name without one gets a
//! made-up MIB under [`AUTO`] that `sysctl.name2oid` ({0, 3}) hands out and
//! `sysctl` then accepts, as XNU's `OID_AUTO` entries work.

use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::darwin::load::COMMPAGE_ARM64;
use crate::vcpu::{GuestMemory, Vcpu};

/// The first MIB component of a name with no fixed MIB.
const AUTO: i32 = 0x7000;

/// The release a Darwin task is told: the guest root's own macOS version
/// (`/System/Library/CoreServices/SystemVersion.plist`), its Darwin release
/// worked out from it; macOS Ventura's for a root without one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::kernel) struct Versions {
    /// `kern.osrelease`: the Darwin release (`22.6.0`).
    release: String,
    /// `kern.osversion`: the build (`22G120`).
    build: String,
    /// `kern.osproductversion`: the macOS version (`13.6`).
    product: String,
}

impl Versions {
    /// Ventura's: what a root without a `SystemVersion.plist` is told.
    fn ventura() -> Self {
        Self {
            release: "22.6.0".into(),
            build: "22G120".into(),
            product: "13.6".into(),
        }
    }

    /// The versions a `SystemVersion.plist` (XML) names.
    fn from_plist(xml: &str) -> Option<Self> {
        let value = |key: &str| -> Option<String> {
            let at = xml.find(&format!("<key>{key}</key>"))?;
            let rest = &xml[at..];
            let open = rest.find("<string>")? + "<string>".len();
            let close = rest[open..].find("</string>")?;
            Some(rest[open..open + close].trim().to_string())
        };
        let product = value("ProductVersion")?;
        let build = value("ProductBuildVersion").unwrap_or_default();
        Some(Self {
            release: darwin_release(&product)?,
            build,
            product,
        })
    }

    /// `kern.version`, and what `host_kernel_version` answers.
    pub(super) fn kernel_version(&self) -> String {
        format!(
            "Darwin Kernel Version {}: nixvm; root:xnu/RELEASE_ARM64",
            self.release
        )
    }
}

/// The Darwin release of macOS `product` (`major.minor[.patch]`): macOS
/// 11–15 are Darwin 20–24, macOS 26 is Darwin 25, and from macOS 27 the two
/// agree (a Mac running macOS 27.2.1 reports Darwin 27.2.0).
fn darwin_release(product: &str) -> Option<String> {
    let mut parts = product.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next().and_then(|m| m.parse().ok()).unwrap_or(0);
    let darwin = match major {
        10 => 4 + minor, // 10.x: Darwin x + 4
        11..=15 => major + 9,
        26 => 25,
        _ => major,
    };
    let minor = if major == 10 { 0 } else { minor };
    Some(format!("{darwin}.{minor}.0"))
}

impl Kernel {
    /// The release Darwin tasks are told (read from the guest root once).
    pub(super) fn darwin_versions(&self, cx: &ServiceCtx) -> &Versions {
        self.darwin_version.get_or_init(|| {
            let path = Self::under_root(
                &cx.cur.root.get(),
                "/System/Library/CoreServices/SystemVersion.plist",
            );
            let mut vfs = self.vfs_for(cx);
            self.read_file(&mut vfs, &path)
                .and_then(|b| Versions::from_plist(&String::from_utf8_lossy(&b)))
                .unwrap_or_else(Versions::ventura)
        })
    }
}

/// The CPU count and memory size a Darwin task is told (what the commpage
/// says).
pub(super) fn host_facts(mem: &GuestMemory) -> (u32, u64) {
    // (An x86-64 task's commpage is elsewhere, and laid out its own way.)
    if let Some(facts) = super::x86::host_facts(mem) {
        return facts;
    }
    let ncpus = mem
        .read_vec(COMMPAGE_ARM64 + 0x22, 1)
        .map_or(1, |b| b[0])
        .max(1);
    let memsize = mem.read_u64(COMMPAGE_ARM64 + 0x38).unwrap_or(0);
    (u32::from(ncpus), memsize)
}

/// A value's type, for `sysctl.oidfmt` ({0, 4}).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Int,
    Quad,
    Str,
    Opaque,
}

/// The names nixvm answers, with their fixed MIBs (empty: none).
const TABLE: &[(&str, &[i32], Kind)] = &[
    ("kern.ostype", &[1, 1], Kind::Str),
    ("kern.osrelease", &[1, 2], Kind::Str),
    ("kern.osrevision", &[1, 3], Kind::Int),
    ("kern.version", &[1, 4], Kind::Str),
    ("kern.maxvnodes", &[1, 5], Kind::Int),
    ("kern.maxproc", &[1, 6], Kind::Int),
    ("kern.maxfiles", &[1, 7], Kind::Int),
    ("kern.argmax", &[1, 8], Kind::Int),
    ("kern.securelevel", &[1, 9], Kind::Int),
    ("kern.hostname", &[1, 10], Kind::Str),
    ("kern.hostid", &[1, 11], Kind::Int),
    ("kern.clockrate", &[1, 12], Kind::Opaque),
    ("kern.posix1version", &[1, 17], Kind::Int),
    ("kern.ngroups", &[1, 18], Kind::Int),
    ("kern.job_control", &[1, 19], Kind::Int),
    ("kern.saved_ids", &[1, 20], Kind::Int),
    ("kern.boottime", &[1, 21], Kind::Opaque),
    ("kern.nisdomainname", &[1, 22], Kind::Str),
    ("kern.maxfilesperproc", &[1, 29], Kind::Int),
    ("kern.maxprocperuid", &[1, 30], Kind::Int),
    ("kern.usrstack64", &[1, 59], Kind::Quad),
    ("kern.osversion", &[1, 65], Kind::Str),
    ("kern.safeboot", &[1, 66], Kind::Int),
    ("kern.osproductversion", &[], Kind::Str),
    ("kern.osvariant_status", &[], Kind::Quad),
    ("kern.secure_kernel", &[], Kind::Int),
    ("kern.hv_vmm_present", &[], Kind::Int),
    ("kern.bootargs", &[], Kind::Str),
    ("hw.machine", &[6, 1], Kind::Str),
    ("hw.model", &[6, 2], Kind::Str),
    ("hw.ncpu", &[6, 3], Kind::Int),
    ("hw.byteorder", &[6, 4], Kind::Int),
    ("hw.physmem", &[6, 5], Kind::Int),
    ("hw.usermem", &[6, 6], Kind::Int),
    ("hw.pagesize", &[6, 7], Kind::Quad),
    ("hw.memsize", &[6, 24], Kind::Quad),
    ("hw.availcpu", &[6, 25], Kind::Int),
    ("hw.activecpu", &[], Kind::Int),
    ("hw.logicalcpu", &[], Kind::Int),
    ("hw.logicalcpu_max", &[], Kind::Int),
    ("hw.physicalcpu", &[], Kind::Int),
    ("hw.physicalcpu_max", &[], Kind::Int),
    ("hw.cputype", &[], Kind::Int),
    ("hw.cpusubtype", &[], Kind::Int),
    ("hw.cpufamily", &[], Kind::Int),
    ("hw.cpu64bit_capable", &[], Kind::Int),
    ("hw.cachelinesize", &[], Kind::Quad),
    ("hw.l1icachesize", &[], Kind::Quad),
    ("hw.l1dcachesize", &[], Kind::Quad),
    ("hw.l2cachesize", &[], Kind::Quad),
    ("hw.optional.floatingpoint", &[], Kind::Int),
    ("hw.optional.neon", &[], Kind::Int),
    ("hw.optional.AdvSIMD", &[], Kind::Int),
    ("hw.optional.arm64", &[], Kind::Int),
    ("hw.optional.armv8_crc32", &[], Kind::Int),
    ("hw.optional.armv8_1_atomics", &[], Kind::Int),
    ("hw.optional.arm.FEAT_CRC32", &[], Kind::Int),
    ("hw.optional.arm.FEAT_LSE", &[], Kind::Int),
    ("hw.optional.arm.FEAT_PAuth", &[], Kind::Int),
    ("hw.optional.arm.FEAT_PAuth2", &[], Kind::Int),
    ("hw.optional.arm.FEAT_FPAC", &[], Kind::Int),
    ("hw.optional.arm.FEAT_FPACCOMBINE", &[], Kind::Int),
    ("hw.optional.ptrauth", &[], Kind::Int),
    ("vm.pagesize", &[], Kind::Int),
    ("hw.ephemeral_storage", &[], Kind::Int),
    ("hw.tbfrequency", &[], Kind::Quad),
    ("hw.packages", &[], Kind::Int),
    ("hw.nperflevels", &[], Kind::Int),
    ("hw.perflevel0.physicalcpu", &[], Kind::Int),
    ("hw.perflevel0.logicalcpu", &[], Kind::Int),
    ("machdep.cpu.brand_string", &[], Kind::Str),
    ("machdep.cpu.core_count", &[], Kind::Int),
    ("machdep.cpu.thread_count", &[], Kind::Int),
    ("kern.procname", &[1, 62], Kind::Str),
    ("vm.loadavg", &[2, 2], Kind::Opaque),
    ("vm.swapusage", &[2, 5], Kind::Opaque),
    ("security.mac.lockdown_mode_state", &[], Kind::Int),
    ("sysctl.proc_cputype", &[], Kind::Int),
    ("sysctl.proc_native", &[], Kind::Int),
];

/// The values that are a process's, the caller's own or the one whose PID
/// follows the name's MIB.
const OF_A_PROCESS: [&str; 2] = ["sysctl.proc_cputype", "sysctl.proc_native"];

impl Kernel {
    /// `sysctl(name, namelen, oldp, oldlenp, newp, newlen)`.
    pub(super) fn darwin_sysctl(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let n = a[1];
        if n == 0 || n > 12 {
            return Call::fail(Errno::EINVAL);
        }
        let mut mib = Vec::with_capacity(n as usize);
        for i in 0..n {
            match mem.read_u32(a[0] + i * 4) {
                Ok(v) => mib.push(v as i32),
                Err(_) => return Call::fail(Errno::EFAULT),
            }
        }
        // The sysctl tree's own nodes.
        if mib[0] == 0 && mib.len() >= 2 {
            return match mib[1] {
                // name2oid: the name is the new value.
                3 => {
                    let Ok(raw) = mem.read_vec(a[4], a[5].min(256) as usize) else {
                        return Call::fail(Errno::EFAULT);
                    };
                    let name = raw.split(|&b| b == 0).next().unwrap_or_default();
                    let name = String::from_utf8_lossy(name);
                    let Some(oid) = oid_of(&name) else {
                        if crate::darwin::trace_enabled() {
                            self.trace_line(format!("[darwin] sysctl {name:?}: unknown"));
                        }
                        return Call::fail(Errno::ENOENT);
                    };
                    let bytes: Vec<u8> = oid.iter().flat_map(|v| v.to_le_bytes()).collect();
                    answer(mem, a[2], a[3], &bytes)
                }
                // name: what a MIB is called (`sysctl(8)` prints it).
                1 => {
                    let Some((name, _, _)) = entry_of(&mib[2..]) else {
                        return Call::fail(Errno::ENOENT);
                    };
                    let mut bytes = name.as_bytes().to_vec();
                    bytes.push(0);
                    answer(mem, a[2], a[3], &bytes)
                }
                // next: the MIB after this one (`sysctl -a` walks them).
                2 => {
                    let Some(oid) = next_oid(&mib[2..]) else {
                        return Call::fail(Errno::ENOENT);
                    };
                    let bytes: Vec<u8> = oid.iter().flat_map(|v| v.to_le_bytes()).collect();
                    answer(mem, a[2], a[3], &bytes)
                }
                // oidfmt: CTLFLAG_RD | the type, then a format string.
                4 => {
                    let Some((name, _, kind)) = entry_of(&mib[2..]) else {
                        return Call::fail(Errno::ENOENT);
                    };
                    let (t, fmt): (u32, &[u8]) = match kind {
                        Kind::Int => (2, b"I"),
                        Kind::Quad => (4, b"Q"),
                        Kind::Str => (3, b"A"),
                        Kind::Opaque => (5, struct_format(name)),
                    };
                    let mut bytes = (0x8000_0000u32 | t).to_le_bytes().to_vec();
                    bytes.extend_from_slice(fmt);
                    bytes.push(0);
                    answer(mem, a[2], a[3], &bytes)
                }
                _ => Call::fail(Errno::ENOENT),
            };
        }
        // The process table, and a process's arguments.
        if mib[0] == 1 && mib.len() >= 2 {
            use super::kinfo::{KERN_PROC, KERN_PROCARGS, KERN_PROCARGS2};
            match mib[1] {
                KERN_PROC | KERN_PROCARGS | KERN_PROCARGS2 if a[4] != 0 => {
                    return Call::fail(Errno::EPERM);
                }
                KERN_PROC => return self.darwin_kern_proc(cx, &mib[2..], a[2], a[3], mem),
                KERN_PROCARGS | KERN_PROCARGS2 => {
                    let counted = mib[1] == KERN_PROCARGS2;
                    return self.darwin_procargs(cx, counted, &mib[2..], a[2], a[3], mem);
                }
                _ => {}
            }
        }
        // The network interfaces and their addresses (`getifaddrs`).
        if let Some(list) = self.darwin_iflist(cx, &mib) {
            if a[4] != 0 {
                return Call::fail(Errno::EPERM);
            }
            return answer(mem, a[2], a[3], &list);
        }
        // A value of the process whose PID comes after its name (every
        // process of a VM has the one CPU type, so what is looked at is
        // whether there is such a process).
        if let [first @ .., pid] = &mib[..]
            && let Some((name, _, _)) = entry_of(first)
            && OF_A_PROCESS.contains(name)
        {
            if a[4] != 0 {
                return Call::fail(Errno::EPERM);
            }
            if self.darwin_proc(cx, *pid, mem).is_none() {
                return Call::fail(Errno::EINVAL);
            }
            let value = self.darwin_sysctl_value(cx, name, vcpu, mem);
            return answer(mem, a[2], a[3], &value);
        }
        let Some((name, _, _)) = entry_of(&mib) else {
            if crate::darwin::trace_enabled() {
                self.trace_line(format!("[darwin] sysctl {mib:?}: unknown"));
            }
            return Call::fail(Errno::ENOENT);
        };
        if a[4] != 0 {
            return Call::fail(Errno::EPERM);
        }
        let value = self.darwin_sysctl_value(cx, name, vcpu, mem);
        answer(mem, a[2], a[3], &value)
    }

    /// `sysctlbyname(name, namelen, oldp, oldlenp, newp, newlen)`.
    pub(super) fn darwin_sysctlbyname(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Ok(raw) = mem.read_vec(a[0], a[1].min(256) as usize) else {
            return Call::fail(Errno::EFAULT);
        };
        let name = raw.split(|&b| b == 0).next().unwrap_or_default();
        let name = String::from_utf8_lossy(name).into_owned();
        let Some((name, _, _)) = TABLE.iter().find(|(n, _, _)| *n == name) else {
            if crate::darwin::trace_enabled() {
                self.trace_line(format!("[darwin] sysctl {name:?}: unknown"));
            }
            return Call::fail(Errno::ENOENT);
        };
        if a[4] != 0 {
            return Call::fail(Errno::EPERM);
        }
        let value = self.darwin_sysctl_value(cx, name, vcpu, mem);
        answer(mem, a[2], a[3], &value)
    }

    /// The bytes of value `name` (one of [`TABLE`]'s).
    #[allow(clippy::match_same_arms)] // one arm per kind of value, named
    fn darwin_sysctl_value(
        &self,
        cx: &mut ServiceCtx,
        name: &str,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Vec<u8> {
        let int = |v: i32| v.to_le_bytes().to_vec();
        let quad = |v: i64| v.to_le_bytes().to_vec();
        let string = |s: &str| {
            let mut v = s.as_bytes().to_vec();
            v.push(0);
            v
        };
        let (ncpus, memsize) = host_facts(mem);
        let (ncpus, memsize) = (ncpus as i32, memsize as i64);
        let pauth = vcpu.pac_cpu().map_or(0, crate::vcpu::PacCpu::level);
        // What an x86-64 task is told instead.
        if self.arch == crate::abi::Arch::X86_64
            && let Some(value) = super::x86::sysctl(name)
        {
            return value;
        }
        match name {
            "kern.ostype" => string("Darwin"),
            "kern.osrelease" => string(&self.darwin_versions(cx).release),
            "kern.osrevision" => int(199_506),
            "kern.version" => string(&self.darwin_kernel_version(cx)),
            "kern.maxvnodes" => int(263_168),
            "kern.maxproc" => int(4000),
            "kern.maxfiles" | "kern.maxfilesperproc" => int(cx
                .cur
                .rlimits
                .get(super::super::sys_misc::RLIMIT_NOFILE)
                .1
                .min(i32::MAX as u64)
                as i32),
            "kern.argmax" => int(1_048_576),
            "kern.maxprocperuid" => int(2666),
            "kern.ngroups" => int(16),
            "kern.posix1version" => int(200_112),
            "kern.job_control" | "kern.saved_ids" | "hw.cpu64bit_capable" => int(1),
            "kern.hostname" => string(&self.darwin_hostname(cx, vcpu, mem)),
            "kern.clockrate" => {
                // struct clockinfo: hz, tick, tickadj, stathz, profhz.
                [100, 10_000, 0, 100, 100]
                    .iter()
                    .flat_map(|v: &i32| v.to_le_bytes())
                    .collect()
            }
            "kern.boottime" => {
                // Worked out once: libSystem reads it around a clock read
                // until two reads agree.
                static BOOT: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
                let boot = *BOOT.get_or_init(|| {
                    let up = crate::clock::now_monotonic();
                    let at = crate::clock::now_unix().saturating_sub(up);
                    std::time::Duration::new(at.as_secs(), at.subsec_micros() * 1000)
                });
                let mut tv = (boot.as_secs() as i64).to_le_bytes().to_vec();
                tv.extend_from_slice(&(i64::from(boot.subsec_micros())).to_le_bytes());
                tv
            }
            "kern.usrstack64" => quad((mem.base() + mem.size()) as i64),
            "kern.procname" => string(cx.cur.exe.rsplit('/').next().unwrap_or_default()),
            // struct loadavg: three averages in units of `fscale`ths, and
            // it. No load is measured (Linux tasks read 0.00 too).
            "vm.loadavg" => {
                let mut v = vec![0u8; 16];
                v.extend_from_slice(&2048i64.to_le_bytes());
                v
            }
            // struct xsw_usage: total, available, used, the page size,
            // whether it is encrypted. There is no swap.
            "vm.swapusage" => {
                let mut v = vec![0u8; 32];
                v[24..28].copy_from_slice(&(crate::darwin::load::DARWIN_PAGE as u32).to_le_bytes());
                v
            }
            // `mach_absolute_time` counts nanoseconds here.
            "hw.tbfrequency" => quad(1_000_000_000),
            "hw.packages" | "hw.nperflevels" => int(1),
            "machdep.cpu.brand_string" => string("nixvm virtual processor"),
            "kern.osversion" => string(&self.darwin_versions(cx).build),
            "kern.osproductversion" => string(&self.darwin_versions(cx).product),
            "kern.nisdomainname" | "kern.bootargs" => string(""),
            "kern.osvariant_status" => quad(0),
            "hw.machine" => string("arm64"),
            "hw.model" => string("VirtualMac2,1"),
            "hw.ncpu"
            | "hw.availcpu"
            | "hw.activecpu"
            | "hw.logicalcpu"
            | "hw.logicalcpu_max"
            | "hw.physicalcpu"
            | "hw.physicalcpu_max"
            | "hw.perflevel0.physicalcpu"
            | "hw.perflevel0.logicalcpu"
            | "machdep.cpu.core_count"
            | "machdep.cpu.thread_count" => int(ncpus),
            "hw.byteorder" => int(1234),
            "hw.physmem" | "hw.usermem" => int(memsize.min(i64::from(i32::MAX)) as i32),
            "hw.pagesize" => quad(crate::darwin::load::DARWIN_PAGE as i64),
            "vm.pagesize" => int(crate::darwin::load::DARWIN_PAGE as i32),
            "hw.memsize" => quad(memsize),
            // (A process's: the machine's with `CPU_ARCH_ABI64`, which
            // it has here already.)
            "hw.cputype" | "sysctl.proc_cputype" => {
                int(crate::darwin::macho::CPU_TYPE_ARM64 as i32)
            }
            // Every process runs the machine's own instructions.
            "sysctl.proc_native" => int(1),
            "hw.cpusubtype" => int(0),
            // CPUFAMILY_ARM_FIRESTORM_ICESTORM: Apple's M1, the family the
            // arm64 userland was tuned for.
            "hw.cpufamily" => int(0x1b58_8bb3),
            "hw.cachelinesize" => quad(64),
            "hw.l1icachesize" | "hw.l1dcachesize" => quad(65_536),
            "hw.l2cachesize" => quad(4 * 1024 * 1024),
            "hw.optional.floatingpoint"
            | "hw.optional.neon"
            | "hw.optional.AdvSIMD"
            | "hw.optional.arm64"
            | "hw.optional.armv8_crc32"
            | "hw.optional.armv8_1_atomics"
            | "hw.optional.arm.FEAT_CRC32"
            | "hw.optional.arm.FEAT_LSE" => int(1),
            // Pointer authentication, as far as the CPU the task runs on
            // takes it (`ID_AA64ISAR1_EL1`, as XNU reads it); `ptrauth`:
            // whether user code may be arm64e.
            "hw.optional.arm.FEAT_PAuth" | "hw.optional.ptrauth" => int(i32::from(pauth >= 1)),
            "hw.optional.arm.FEAT_PAuth2" => int(i32::from(pauth >= 3)),
            "hw.optional.arm.FEAT_FPAC" => int(i32::from(pauth >= 4)),
            "hw.optional.arm.FEAT_FPACCOMBINE" => int(i32::from(pauth >= 5)),
            // kern.securelevel, kern.hostid, kern.safeboot,
            // kern.secure_kernel, kern.hv_vmm_present,
            // hw.ephemeral_storage, security.mac.lockdown_mode_state.
            _ => int(0),
        }
    }

    /// The UTS host name, as `uname` reports it to a Linux task.
    fn darwin_hostname(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> String {
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return "localhost".into();
        };
        let r = self.dispatch(
            cx,
            Sysno::Uname,
            super::linux_nr(Sysno::Uname),
            &[s, 0, 0, 0, 0, 0],
            vcpu,
            mem,
        );
        if super::is_err(r) {
            return "localhost".into();
        }
        // struct utsname: six 65-byte fields; the node name is the second.
        mem.read_cstr(s + 65, 65)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default()
    }
}

/// The entry a MIB names: a fixed one, or a made-up one under [`AUTO`].
fn entry_of(mib: &[i32]) -> Option<&'static (&'static str, &'static [i32], Kind)> {
    if mib.len() == 2 && mib[0] == AUTO {
        return TABLE.get(usize::try_from(mib[1]).ok()?);
    }
    TABLE.iter().find(|(_, m, _)| !m.is_empty() && *m == mib)
}

/// The MIB after `mib` in the tree, which is walked in [`TABLE`]'s order:
/// the first one for a MIB that names no value (a prefix, as `sysctl -a`
/// starts from), none after the last.
fn next_oid(mib: &[i32]) -> Option<Vec<i32>> {
    let at = match entry_of(mib) {
        Some(e) => TABLE.iter().position(|t| std::ptr::eq(t, e))? + 1,
        None => 0,
    };
    oid_of(TABLE.get(at)?.0)
}

/// What `sysctl.oidfmt` calls the structure value `name` is.
fn struct_format(name: &str) -> &'static [u8] {
    match name {
        "kern.boottime" => b"S,timeval",
        "kern.clockrate" => b"S,clockinfo",
        "vm.loadavg" => b"S,loadavg",
        "vm.swapusage" => b"S,xsw_usage",
        _ => b"S",
    }
}

/// The MIB of `name`: its fixed one, or a made-up one.
fn oid_of(name: &str) -> Option<Vec<i32>> {
    let i = TABLE.iter().position(|(n, _, _)| *n == name)?;
    let (_, mib, _) = TABLE[i];
    Some(if mib.is_empty() {
        vec![AUTO, i as i32]
    } else {
        mib.to_vec()
    })
}

/// Hand `value` back the `sysctl` way: with no buffer, its size in
/// `*oldlenp`; else as much as fits in `*oldlenp` bytes (`ENOMEM` when it
/// doesn't all), and the size it is.
fn answer(mem: &mut GuestMemory, oldp: u64, oldlenp: u64, value: &[u8]) -> Call {
    let len = value.len() as u64;
    if oldlenp == 0 {
        return Call::done(0, Post::Bsd);
    }
    if oldp == 0 {
        return match mem.write_u64(oldlenp, len) {
            Ok(()) => Call::done(0, Post::Bsd),
            Err(_) => Call::fail(Errno::EFAULT),
        };
    }
    let Ok(room) = mem.read_u64(oldlenp) else {
        return Call::fail(Errno::EFAULT);
    };
    // A 64-bit number asked for in an `int`: its low half, as XNU's
    // `sysctl_io_number` answers it (`sysconf` asks so).
    if len == 8 && room == 4 {
        if mem.write(oldp, &value[..4]).is_err() || mem.write_u64(oldlenp, 4).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        return Call::done(0, Post::Bsd);
    }
    let n = room.min(len);
    if mem.write(oldp, &value[..n as usize]).is_err() || mem.write_u64(oldlenp, n).is_err() {
        return Call::fail(Errno::EFAULT);
    }
    if n < len {
        Call::fail(Errno::ENOMEM)
    } else {
        Call::done(0, Post::Bsd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_come_from_system_version_plist() {
        let xml = "<dict>\n\t<key>ProductBuildVersion</key>\n\t<string>26B131</string>\n\t\
                   <key>ProductName</key>\n\t<string>macOS</string>\n\t\
                   <key>ProductVersion</key>\n\t<string>27.2.1</string>\n</dict>";
        let v = Versions::from_plist(xml).unwrap();
        assert_eq!(v.release, "27.2.0");
        assert_eq!(v.build, "26B131");
        assert_eq!(v.product, "27.2.1");
        assert_eq!(darwin_release("13.6").as_deref(), Some("22.6.0"));
        assert_eq!(darwin_release("15.1").as_deref(), Some("24.1.0"));
        assert_eq!(darwin_release("26.0").as_deref(), Some("25.0.0"));
        assert_eq!(darwin_release("10.15.7").as_deref(), Some("19.0.0"));
        assert!(Versions::from_plist("<dict></dict>").is_none());
        assert!(Versions::ventura().kernel_version().contains("22.6.0"));
    }

    #[test]
    fn names_and_mibs_agree() {
        assert_eq!(oid_of("kern.ostype"), Some(vec![1, 1]));
        assert_eq!(entry_of(&[6, 1]).unwrap().0, "hw.machine");
        let auto = oid_of("hw.logicalcpu").unwrap();
        assert_eq!(auto[0], AUTO);
        assert_eq!(entry_of(&auto).unwrap().0, "hw.logicalcpu");
        assert_eq!(oid_of("no.such"), None);
        for (name, mib, _) in TABLE {
            if !mib.is_empty() {
                assert_eq!(entry_of(mib).unwrap().0, *name, "two names for {mib:?}");
            }
        }
    }

    #[test]
    fn the_tree_is_walked_from_end_to_end() {
        // `sysctl -a` starts from a prefix and asks for the next MIB until
        // there is none: every name comes by once.
        let mut at = vec![1];
        let mut seen = Vec::new();
        while let Some(next) = next_oid(&at) {
            seen.push(entry_of(&next).unwrap().0);
            at = next;
        }
        let all: Vec<&str> = TABLE.iter().map(|t| t.0).collect();
        assert_eq!(seen, all);
        assert_eq!(struct_format("vm.loadavg"), b"S,loadavg");
        assert_eq!(struct_format("kern.clockrate"), b"S,clockinfo");
    }
}
