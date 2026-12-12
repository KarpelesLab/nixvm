//! An embedder changes a running VM's CPUs and memory ([`nixvm::Resources`])
//! while a multithreaded guest program (`tests/guest/resize.c`) checks what it
//! sees of them at each step — `cpu/online`, `/proc/cpuinfo`, `/proc/stat`,
//! `sched_getaffinity`, `getcpu`, `sysinfo`, `/proc/meminfo` — and that its
//! threads keep computing right. On KVM, on nixvm's interpreter, and on
//! rsemu's x86 core in a build with the `rsemu` feature.
//!
//! Needs `gcc` with static libraries on an x86-64 Linux host; it skips itself
//! otherwise, printing why. On a Mac (arm64) the guest is an aarch64 one,
//! built by the compiler `NIXVM_AARCH64_CC` names, run on Hypervisor.framework
//! (with `NIXVM_HVF=1`, in a binary signed with the hypervisor entitlement:
//! `scripts/hvf-itest.sh` does both), nixvm's interpreter and rsemu's
//! AArch64 core.
#![cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "macos", target_arch = "aarch64")
))]

use nixvm::resources::{ResizeError, Resources};
use nixvm::sandbox::Capture;
use nixvm::{Arch, Sandbox};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const MIB: u64 = 1 << 20;

/// The guest's architecture: the host's.
const ARCH: Arch = if cfg!(target_arch = "x86_64") {
    Arch::X86_64
} else {
    Arch::Aarch64
};

/// The guest's C compiler: `gcc`, or on a Mac the aarch64 Linux cross
/// compiler `NIXVM_AARCH64_CC` names (`None`, after saying so, without one).
fn compiler() -> Option<String> {
    if cfg!(target_os = "linux") {
        return Some("gcc".into());
    }
    let cc = std::env::var("NIXVM_AARCH64_CC").ok();
    if cc.is_none() {
        eprintln!("no NIXVM_AARCH64_CC, skipping (scripts/hvf-itest.sh sets one)");
    }
    cc
}

/// What the guest expects at each phase: (CPUs online, memory). Keep in
/// step with `PLAN` in `tests/guest/resize.c`.
const PLAN: &[(usize, u64)] = &[
    (1, 256 * MIB),
    (4, 512 * MIB),
    (2, 384 * MIB),
    (3, 256 * MIB),
    (1, 256 * MIB),
];

/// `tests/guest/resize.c`, built into a root of its own.
fn built() -> Option<PathBuf> {
    let cc = compiler()?;
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("resize-root");
    std::fs::create_dir_all(&root).ok()?;
    let out = Command::new(&cc)
        .args(["-static", "-O1", "-w", "-pthread", "-o"])
        .arg(root.join("resize"))
        .arg("tests/guest/resize.c")
        .output();
    match out {
        Ok(o) if o.status.success() => Some(root),
        Ok(o) => {
            eprintln!(
                "can't build resize.c, skipping: {}",
                String::from_utf8_lossy(&o.stderr)
            );
            None
        }
        Err(e) => {
            eprintln!("no {cc}, skipping: {e}");
            None
        }
    }
}

fn wait_for(path: &Path, guest: &std::thread::JoinHandle<String>) -> bool {
    let start = Instant::now();
    while !path.exists() {
        if guest.is_finished() || start.elapsed() > Duration::from_mins(15) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    true
}

/// Run the guest with `prefer_interp`, changing its resources as `PLAN`
/// says; the guest's output, and the backend it ran on.
fn run(tag: &str, prefer_interp: bool) -> (String, &'static str) {
    let Some(root) = built() else {
        return (String::from("PASS\n(skipped)"), "none");
    };
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("resize-work-{tag}"));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    let out = Capture::new();
    let sandbox = Sandbox::builder()
        .arch(ARCH)
        .prefer_interp(prefer_interp)
        .root_dir(&root)
        .work_dir(&work)
        .command(["/resize"])
        .ncpus(1)
        .max_cpus(4)
        .mem_bytes(256 * MIB)
        .max_mem_bytes(1024 * MIB)
        .stdout(out.writer())
        .stderr(out.writer())
        .build();
    let res: Resources = sandbox.resources();
    assert_eq!((res.cpus(), res.max_cpus()), (1, 4));
    let backend = std::sync::Arc::new(std::sync::Mutex::new(""));
    let guest = {
        let backend = backend.clone();
        let out = out.clone();
        std::thread::spawn(move || match sandbox.execute() {
            Ok(o) => {
                *backend.lock().unwrap() = o.backend;
                format!("{}exit {}\n", out.text(), o.exit_code)
            }
            Err(e) => format!("{}error: {e}\n", out.text()),
        })
    };
    for (phase, &(cpus, mem)) in PLAN.iter().enumerate() {
        if !wait_for(&work.join(format!("ready-{phase}")), &guest) {
            break;
        }
        assert!(res.is_running());
        if phase == 2 {
            // The guest holds 300 MiB: it can't go to 128.
            assert!(
                matches!(
                    res.set_memory(128 * MIB),
                    Err(ResizeError::MemoryInUse { .. })
                ),
                "{tag}: shrinking below what the guest uses"
            );
            assert_eq!(res.memory(), 512 * MIB);
            assert!(res.memory_usage().total - res.memory_usage().free >= 300 * MIB);
        }
        assert_eq!(
            res.set_cpus(5),
            Err(ResizeError::TooManyCpus { max: 4 }),
            "{tag}"
        );
        assert!(
            matches!(
                res.set_memory(2048 * MIB),
                Err(ResizeError::TooMuchMemory { .. })
            ),
            "{tag}"
        );
        res.set_cpus(cpus).unwrap();
        res.set_memory(mem)
            .unwrap_or_else(|e| panic!("{tag}: phase {phase}: {e}"));
        std::fs::write(work.join(format!("go-{phase}")), b"").unwrap();
    }
    let text = guest.join().unwrap();
    assert!(!res.is_running());
    let backend = *backend.lock().unwrap();
    (text, backend)
}

fn passes(tag: &str, prefer_interp: bool) -> &'static str {
    let (text, backend) = run(tag, prefer_interp);
    assert!(
        text.lines().any(|l| l == "PASS") && !text.contains("FAIL"),
        "{tag} ({backend}):\n{text}"
    );
    backend
}

/// One test, the backends in turn: which one runs is a process-wide setting
/// ([`nixvm::env::Env`]).
#[test]
fn cpus_and_memory_change_under_a_running_guest() {
    nixvm::env::Env::new().install();
    let backend = passes("default", false);
    eprintln!("default backend: {backend}");
    if matches!(nixvm::vcpu::kvm_status(), nixvm::vcpu::KvmStatus::Usable) {
        assert_eq!(backend, "kvm");
    }
    if cfg!(target_os = "macos") && std::env::var_os("NIXVM_HVF").is_some() {
        assert!(backend == "hvf" || backend == "none", "{backend}");
    }
    let backend = passes("interp", true);
    assert!(
        backend.starts_with("interp") || backend == "none",
        "{backend}"
    );
    if cfg!(feature = "rsemu") {
        nixvm::env::Env::new()
            .with("NIXVM_INTERP", "rsemu")
            .install();
        let backend = passes("rsemu", true);
        nixvm::env::Env::new().install();
        assert!(backend == "rsemu" || backend == "none", "{backend}");
    } else {
        eprintln!("built without the rsemu feature, skipping rsemu's core");
    }
}
