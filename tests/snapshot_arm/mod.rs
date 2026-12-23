//! ARM snapshot tests for AArch64 and ARMv7 (Thumb-2), serial and SMP.
//!
//! The aarch64 guests are built by a cross gcc (`NIXVM_AARCH64_CC`,
//! `aarch64-linux-gnu-gcc` or `aarch64-unknown-linux-gnu-gcc`), the armv7
//! ones by clang over Alpine's armv7 musl (`scripts/alpine-arm-sysroot.py`),
//! as `tests/guest_conformance.rs` builds them; without them the tests say
//! so and skip. Every guest is told the baseline CPU (`NIXVM_CPU=baseline`,
//! [`super::setup_env`]), so a snapshot can migrate between rsemu and HVF.
//!
//! On a Mac (arm64) with `NIXVM_HVF=1`, Hypervisor.framework is one of the
//! backends too: snapshots taken there restore on rsemu and the
//! other way round, serial and SMP. That needs the test binary signed with
//! the hypervisor entitlement, and a cross compiler for the guests (Apple's
//! clang over an Alpine aarch64 musl sysroot): `scripts/hvf-itest.sh` does
//! both. Without `NIXVM_HVF` the HVF cases say so and skip.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use nixvm::Arch;
use nixvm::fs::{DevFs, MountFs, MountTable, ProcFs, TmpFs};
use nixvm::kernel::{Kernel, RestoreOptions, SnapshotOptions};
use nixvm::loader::{ProcessSpec, is_arm32, load_static_for_cpu};
use nixvm::snapshot::SnapshotError;
use nixvm::vcpu::mem::PAGE_SIZE;
use nixvm::vcpu::{Backend, GuestMemory, VcpuError};

use super::{Boot, Out, restore_and_run_with, setup_env, wait_ready};

/// The guests built for both ARM flavours.
const PROGRAMS: &[&str] = &["snap_basic", "snap_threads", "snap_block", "snap_cpu"];

/// The guests built for aarch64 only (they make 64-bit calls by number).
const AARCH64_PROGRAMS: &[&str] = &[
    "snap_futex",
    "snap_notify",
    "snap_sound",
    "snap_term",
    "snap_pauth",
    "snap_vmsh",
];

/// Whether `cc --version` runs.
fn runs(cc: &str) -> bool {
    Command::new(cc)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Build [`PROGRAMS`] and `more` into `dir` with `cc <pre> -static -O1 -w
/// -pthread -o <out> <src> -lm <post>`.
fn build(
    cc: &str,
    pre: &[String],
    post: &[String],
    dir_name: &str,
    more: &[&str],
) -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(dir_name);
    std::fs::create_dir_all(&dir).unwrap();
    for name in PROGRAMS.iter().chain(more) {
        let out = Command::new(cc)
            .args(pre)
            .args(["-static", "-O1", "-w", "-pthread", "-o"])
            .arg(dir.join(name))
            .arg(Path::new("tests/guest").join(format!("{name}.c")))
            .arg("-lm")
            .args(post)
            .output();
        match out {
            Ok(o) if o.status.success() => {}
            Ok(o) => {
                eprintln!(
                    "skipping: can't build {name} with {cc}: {}",
                    String::from_utf8_lossy(&o.stderr)
                );
                return None;
            }
            Err(e) => {
                eprintln!("skipping: no {cc}: {e}");
                return None;
            }
        }
    }
    Some(dir)
}

/// The aarch64 guests; `None` (after saying why) without a cross compiler.
pub(super) fn built_aarch64() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let named = std::env::var("NIXVM_AARCH64_CC").ok();
        let Some(cc) = named
            .into_iter()
            .chain([
                "aarch64-linux-gnu-gcc".into(),
                "aarch64-unknown-linux-gnu-gcc".into(),
            ])
            .find(|cc| runs(cc))
        else {
            eprintln!("skipping: no aarch64 cross compiler");
            return None;
        };
        build(&cc, &[], &[], "snapshot_guests_aarch64", AARCH64_PROGRAMS)
    })
    .as_deref()
}

/// A clang that links for ARM with lld: `NIXVM_ARM_CLANG`, `clang`, or the
/// newest `/usr/lib/llvm/*/bin/clang`.
fn arm_clang() -> Option<String> {
    let mut candidates: Vec<String> = std::env::var("NIXVM_ARM_CLANG").ok().into_iter().collect();
    if runs("ld.lld") {
        candidates.push("clang".into());
        let mut llvm: Vec<(u32, PathBuf)> = std::fs::read_dir("/usr/lib/llvm")
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let v = e.file_name().to_str()?.parse().ok()?;
                Some((v, e.path().join("bin/clang")))
            })
            .collect();
        llvm.sort();
        candidates.extend(llvm.into_iter().rev().map(|(_, p)| p.display().to_string()));
    }
    candidates.into_iter().find(|cc| runs(cc))
}

/// The armv7 guests (hard-float, Thumb-2, VFPv3-D16, as Alpine builds
/// them): by `NIXVM_ARM_CC` or `arm-linux-gnueabihf-gcc`, else clang over
/// an Alpine musl sysroot. `None` (after saying why) without either.
fn built_armv7() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let flags: Vec<String> = [
            "-march=armv7-a",
            "-mthumb",
            "-mfpu=vfpv3-d16",
            "-mfloat-abi=hard",
        ]
        .map(String::from)
        .to_vec();
        let gcc = std::env::var("NIXVM_ARM_CC")
            .ok()
            .into_iter()
            .chain(["arm-linux-gnueabihf-gcc".into()])
            .find(|cc| runs(cc));
        if let Some(cc) = gcc {
            return build(&cc, &flags, &[], "snapshot_guests_armv7", &[]);
        }
        let Some(clang) = arm_clang() else {
            eprintln!("skipping: no ARM cross compiler or clang with lld");
            return None;
        };
        let sysroot = Path::new(env!("CARGO_TARGET_TMPDIR")).join("alpine-armv7-sysroot");
        let made = Command::new("python3")
            .arg("-I")
            .arg("scripts/alpine-arm-sysroot.py")
            .arg(&sysroot)
            .output();
        if !made.as_ref().is_ok_and(|o| o.status.success()) {
            let why = match &made {
                Ok(o) => String::from_utf8_lossy(&o.stderr).into_owned(),
                Err(e) => e.to_string(),
            };
            eprintln!("skipping: no armv7 musl sysroot: {why}");
            return None;
        }
        let lib = sysroot.join("usr/lib");
        let mut pre: Vec<String> = [
            "--target=armv7-alpine-linux-musleabihf",
            "-fuse-ld=lld",
            "-nostdlib",
        ]
        .map(String::from)
        .to_vec();
        pre.extend(flags);
        pre.push(format!("--sysroot={}", sysroot.display()));
        for crt in ["crt1.o", "crti.o"] {
            pre.push(lib.join(crt).display().to_string());
        }
        let post = vec![
            "-lc".into(),
            lib.join("libclang_rt.builtins-armhf.a")
                .display()
                .to_string(),
            lib.join("crtn.o").display().to_string(),
        ];
        build(&clang, &pre, &post, "snapshot_guests_armv7", &[])
    })
    .as_deref()
}

/// An aarch64 backend by name: `rsemu` or `hvf` (see
/// [`hvf_wanted`]; `None`, after saying so, without it).
fn backend(name: &str) -> Option<Box<dyn Backend>> {
    setup_env();
    match name {
        "rsemu" => Some(nixvm::vcpu::interpreter(Arch::Aarch64).unwrap()),
        "hvf" if !hvf_wanted() => {
            eprintln!("skipping the HVF case: not a Mac with NIXVM_HVF=1 (scripts/hvf-itest.sh)");
            None
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        "hvf" => Some(Box::new(nixvm::vcpu::hvf::HvfBackend::new().expect(
            "NIXVM_HVF=1 but no HVF: is the test binary signed with tests/hvf.entitlements?",
        ))),
        _ => None,
    }
}

/// Whether the HVF cases run: on macOS/arm64 with `NIXVM_HVF` set, which
/// says the binary is signed with the hypervisor entitlement (`cargo test`
/// can't sign it, so an unsigned run leaves them out).
fn hvf_wanted() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && std::env::var_os("NIXVM_HVF").is_some()
}

/// The aarch64 backends this build and host have.
fn backends() -> Vec<&'static str> {
    let mut v = vec!["rsemu"];
    if hvf_wanted() {
        v.push("hvf");
    } else {
        eprintln!("skipping the HVF cases: not a Mac with NIXVM_HVF=1 (scripts/hvf-itest.sh)");
    }
    v
}

/// A machine ready to run `elf` (aarch64 or 32-bit ARM) as PID 1, as
/// [`super::boot`] makes an x86-64 one.
fn boot(elf: &[u8], backend: Box<dyn Backend>, ncpus: usize) -> Boot {
    let mut root = TmpFs::new();
    root.create("prog", 0o755).unwrap();
    root.write_at("prog", 0, elf).unwrap();
    root.mkdir("tmp", 0o1777).unwrap();
    root.mkdir("dev", 0o755).unwrap();
    root.mkdir("proc", 0o555).unwrap();
    let mut mounts = MountTable::new();
    mounts.mount("/", Box::new(root));
    mounts.mount("/tmp", Box::new(TmpFs::new()));
    mounts.mount("/dev", Box::new(DevFs::new()));
    mounts.mount("/proc", Box::new(ProcFs::new(ncpus)));
    let mut mem = GuestMemory::with_default_layout(256 << 20);
    mem.set_guest_arch(Arch::Aarch64).unwrap();
    let spec = ProcessSpec::new(vec!["/prog".to_string()], vec!["PATH=/".to_string()]);
    let img = load_static_for_cpu(&mut mem, elf, &spec, &backend.cpu_features()).unwrap();
    let mut vcpu = backend.new_vcpu(img.entry, img.stack_pointer).unwrap();
    if is_arm32(elf) {
        assert!(vcpu.set_aarch32(true), "{} runs no AArch32", backend.name());
    }
    let mid = (img.program_break + (img.stack_bottom - img.program_break) / 2) & !(PAGE_SIZE - 1);
    let mut kernel = Kernel::new(Arch::Aarch64, mounts);
    kernel.set_cpu_features(backend.cpu_features());
    kernel.set_guest_cpu(backend.name(), backend.guest_cpu());
    let out = Out::default();
    kernel.set_stdout(Box::new(out.clone()));
    kernel.set_stderr(Box::new(out.clone()));
    kernel.set_stdin(Box::new(std::io::empty()));
    kernel.set_cwd("/");
    kernel.set_exe("/prog");
    kernel.set_cmdline(["/prog"]);
    kernel.set_heap(img.program_break, mid);
    kernel.set_mmap_area(img.stack_bottom, mid);
    kernel.set_ncpus(ncpus);
    mem.calibrate_vdso(vcpu.as_ref());
    Boot {
        kernel,
        vcpu,
        mem,
        out,
        _backend: backend,
    }
}

fn run_plain(elf: &[u8], backend: Box<dyn Backend>, ncpus: usize) -> (i32, String) {
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot(elf, backend, ncpus);
    let code = kernel.run(vcpu, mem).unwrap();
    (code, out.text())
}

/// Run `elf` until it prints `ready`, snapshot it and stop it.
fn snapshot_at_ready(elf: &[u8], backend: Box<dyn Backend>, ncpus: usize) -> (Vec<u8>, String) {
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot(elf, backend, ncpus);
    let handle = kernel.snapshot_handle();
    let snap = Out::default();
    std::thread::scope(|s| {
        let run = s.spawn(|| kernel.run(vcpu, mem));
        wait_ready(&out);
        handle
            .request(Box::new(snap.clone()), SnapshotOptions::default(), true)
            .expect("snapshot");
        let r = run.join().unwrap();
        assert!(matches!(r, Err(VcpuError::Stopped)), "{r:?}");
    });
    let bytes = snap.0.lock().unwrap().clone();
    (bytes, out.text())
}

/// What `elf` prints after `ready` uninterrupted on `from`, and a snapshot
/// of it taken at its `ready` there.
fn snapshot_of(elf: &[u8], name: &str, from: &str, ncpus: usize) -> Option<(i32, String, Vec<u8>)> {
    let (code, full) = run_plain(elf, backend(from)?, ncpus);
    let tail = full
        .split_once("ready\n")
        .unwrap_or_else(|| panic!("{name} printed no ready: {full}"))
        .1
        .to_string();
    let (snap, before) = snapshot_at_ready(elf, backend(from)?, ncpus);
    assert!(before.ends_with("ready\n"), "{before}");
    let info = nixvm::snapshot::info(&snap[..]).unwrap();
    assert_eq!(info.manifest.arch, "aarch64");
    assert!(info.manifest.tasks.iter().any(|t| t.pid == 1));
    Some((code, tail, snap))
}

/// Snapshot `name` from `dir` at its `ready` on `from`, restore it on each
/// of `to` (`(backend, CPUs)`), and check every restored run finishes as an
/// uninterrupted one does.
fn round_trip(dir: &Path, name: &str, from: &str, ncpus: usize, to: &[(&str, usize)]) {
    let elf = std::fs::read(dir.join(name)).unwrap();
    let Some((code, tail, snap)) = snapshot_of(&elf, name, from, ncpus) else {
        return;
    };
    for &(target, n) in to {
        let Some(b) = backend(target) else { continue };
        // Both were told the baseline CPU: no refusal, no forcing.
        let (rcode, rout) =
            restore_and_run_with(&snap, RestoreOptions::default().backend(b).ncpus(n));
        assert_eq!(
            (rcode, rout.as_str()),
            (code, tail.as_str()),
            "{name}: snapshot on {from} ({ncpus} CPU), restored on {target} ({n} CPU)"
        );
        eprintln!("{name}: {from} x{ncpus} -> {target} x{n}: ok");
    }
}

#[test]
fn aarch64_guests_restore_across_backends() {
    let Some(dir) = built_aarch64() else { return };
    let to: Vec<(&str, usize)> = backends().into_iter().map(|b| (b, 1)).collect();
    for name in ["snap_basic", "snap_threads", "snap_cpu"] {
        for from in backends() {
            round_trip(dir, name, from, 1, &to);
        }
    }
    // Taken from the SMP scheduler, restored on the serial one and back.
    round_trip(
        dir,
        "snap_threads",
        "rsemu",
        2,
        &[("rsemu", 1), ("rsemu", 2)],
    );
    round_trip(dir, "snap_cpu", "rsemu", 2, &[("rsemu", 2), ("rsemu", 1)]);
    if hvf_wanted() {
        // HVF's SMP scheduler: each worker thread runs its own `hv_vcpu`.
        round_trip(
            dir,
            "snap_threads",
            "hvf",
            2,
            &[("rsemu", 1), ("rsemu", 2), ("hvf", 1), ("hvf", 2)],
        );
        round_trip(
            dir,
            "snap_cpu",
            "hvf",
            2,
            &[("rsemu", 2), ("rsemu", 1), ("hvf", 2)],
        );
        round_trip(dir, "snap_threads", "rsemu", 2, &[("hvf", 2)]);
        round_trip(dir, "snap_basic", "rsemu", 2, &[("hvf", 2)]);
    }
}

/// Futex waits of every kind (`futex_waitv`, PI locks, shared words,
/// requeued waiters: `snap_futex`) restore on aarch64 as on x86-64, serial
/// and SMP.
#[test]
fn aarch64_futex_waits_of_every_kind_restore() {
    let Some(dir) = built_aarch64() else { return };
    let elf = std::fs::read(dir.join("snap_futex")).unwrap();
    for from in backends() {
        let Some(b) = backend(from) else { continue };
        let (code, out) = run_plain(&elf, b, 1);
        assert_eq!(
            (code, out.split_once("ready\n").map(|t| t.1)),
            (0, Some(super::FUTEX_LINES)),
            "{from}"
        );
        let to: Vec<(&str, usize)> = backends().into_iter().map(|b| (b, 1)).collect();
        round_trip(dir, "snap_futex", from, 1, &to);
    }
    round_trip(dir, "snap_futex", "rsemu", 1, &[("rsemu", 2)]);
    round_trip(dir, "snap_futex", "rsemu", 2, &[("rsemu", 2), ("rsemu", 1)]);
    if hvf_wanted() {
        round_trip(dir, "snap_futex", "hvf", 2, &[("rsemu", 2), ("hvf", 2)]);
    }
}

/// Seccomp user-notification listeners with notifications in flight
/// (`snap_notify`) restore on aarch64 as on x86-64, serial and SMP.
#[test]
fn aarch64_seccomp_user_notification_listeners_restore() {
    let Some(dir) = built_aarch64() else { return };
    let elf = std::fs::read(dir.join("snap_notify")).unwrap();
    for from in backends() {
        let Some(b) = backend(from) else { continue };
        let (code, out) = run_plain(&elf, b, 1);
        assert_eq!(
            (code, out.split_once("ready\n").map(|t| t.1)),
            (0, Some(super::NOTIFY_LINES)),
            "{from}"
        );
        let to: Vec<(&str, usize)> = backends().into_iter().map(|b| (b, 1)).collect();
        round_trip(dir, "snap_notify", from, 1, &to);
    }
    round_trip(dir, "snap_notify", "rsemu", 1, &[("rsemu", 2)]);
    round_trip(
        dir,
        "snap_notify",
        "rsemu",
        2,
        &[("rsemu", 2), ("rsemu", 1)],
    );
    if hvf_wanted() {
        round_trip(dir, "snap_notify", "hvf", 2, &[("rsemu", 2), ("hvf", 2)]);
    }
}

/// A sound card in use (`snap_sound`: a running mapped stream, its timer,
/// the mixer, control events) restores on aarch64 as on x86-64, serial and
/// SMP, and plays its tone through, every frame once.
#[test]
fn an_aarch64_sound_card_in_use_restores() {
    let Some(dir) = built_aarch64() else { return };
    let elf = std::fs::read(dir.join("snap_sound")).unwrap();
    let trip = |from: &str, ncpus: usize, to: &[(&str, usize)]| {
        let Some(b) = backend(from) else { return };
        let (snap, before) = super::sound_snapshot(boot(&elf, b, ncpus), from);
        for &(target, n) in to {
            let Some(b) = backend(target) else { continue };
            let what = format!("snap_sound: {from} x{ncpus} -> {target} x{n}");
            let opts = RestoreOptions::default().backend(b).ncpus(n);
            super::sound_restored(&snap, &before, opts, &what);
            eprintln!("{what}: ok");
        }
    };
    for from in backends() {
        let Some(b) = backend(from) else { continue };
        super::sound_plain(boot(&elf, b, 1), from);
        let to: Vec<(&str, usize)> = backends().into_iter().map(|b| (b, 1)).collect();
        trip(from, 1, &to);
    }
    trip("rsemu", 1, &[("rsemu", 2)]);
    trip("rsemu", 2, &[("rsemu", 2), ("rsemu", 1)]);
    if hvf_wanted() {
        trip("hvf", 2, &[("rsemu", 2), ("hvf", 2)]);
    }
}

/// An aarch64 machine at an interactive terminal (`snap_term`, driven a
/// pump at a time) restores as an x86-64 one does: with the input typed
/// and not read, a read waiting on the terminal, and the terminal's size
/// and modes.
#[test]
fn an_aarch64_interactive_terminal_restores_with_its_typed_input() {
    let Some(dir) = built_aarch64() else { return };
    let elf = std::fs::read(dir.join("snap_term")).unwrap();
    for from in backends() {
        let Some(b) = backend(from) else { continue };
        let snaps = super::term_snapshots(boot(&elf, b, 1), from);
        for target in backends() {
            if backend(target).is_none() {
                continue;
            }
            let what = format!("snap_term: {from} -> {target}");
            let opts = |_: &[u8]| RestoreOptions::default().backend(backend(target).unwrap());
            super::term_round_trips(&snaps, opts, &what);
            eprintln!("{what}: ok");
        }
    }
}

/// A snapshot taken on a wider model must name the features that would
/// be lost when restoring it on the baseline CPU.
#[test]
fn an_aarch64_restore_names_the_features_it_would_lack() {
    use nixvm::vcpu::CpuFeatures;
    struct Wide(Box<dyn Backend>);
    impl Backend for Wide {
        fn name(&self) -> &'static str {
            "wide"
        }
        fn guest_arch(&self) -> Arch {
            Arch::Aarch64
        }
        fn new_vcpu(&self, e: u64, s: u64) -> Result<Box<dyn nixvm::vcpu::Vcpu>, VcpuError> {
            self.0.new_vcpu(e, s)
        }
        fn cpu_features(&self) -> CpuFeatures {
            CpuFeatures::INTERP
        }
    }
    let Some(dir) = built_aarch64() else { return };
    let elf = std::fs::read(dir.join("snap_basic")).unwrap();
    let (snap, _) = snapshot_at_ready(&elf, Box::new(Wide(backend("rsemu").unwrap())), 1);
    let err = Kernel::restore(
        &snap[..],
        RestoreOptions::default().backend(backend("rsemu").unwrap()),
    )
    .unwrap_err();
    assert!(
        matches!(&err, SnapshotError::Incompatible(m)
            if m.contains("ID_AA64ISAR0_EL1.AES") && m.contains("rsemu")),
        "{err}"
    );
    // The guest (glibc's static string functions, at most) didn't use them.
    let opts = RestoreOptions::default()
        .backend(backend("rsemu").unwrap())
        .force(true);
    let (code, _) = restore_and_run_with(&snap, opts);
    assert_eq!(code, 7);
}

/// What `snap_pauth` prints after `ready` with keys: it returned through
/// the frames it signed, every key signs as before (one is off: three of
/// the four address keys sign), and its child's do.
const PAUTH_LINES: &str = "returned=1 same=1 signing=3 enabled=0xb\n\
     child: same=1 signing=3 enabled=0xb\n\
     child exited 5\n";

/// A Linux task's pointer-authentication keys are in its snapshot, with the
/// address keys it turned off: restored on rsemu's core it returns through
/// the frames it had signed and signs as before. A CPU that can't give a
/// task its keys doesn't get it: the restore is refused for the features
/// the guest was told of, and forced, for the keys. A task without keys
/// (every one an older nixvm wrote, and those of a guest told of none) has
/// none in its image and restores as before.
#[test]
fn an_aarch64_task_keeps_its_pointer_authentication_keys() {
    use nixvm::vcpu::CpuFeatures;
    /// rsemu's core, its guests told of the pointer authentication it has
    /// (QARMA5 with `FEAT_FPACCOMBINE`, and the generic key) on top of the
    /// CPU these tests tell every guest of.
    struct Signing(Box<dyn Backend>);
    impl Backend for Signing {
        fn name(&self) -> &'static str {
            "rsemu"
        }
        fn guest_arch(&self) -> Arch {
            Arch::Aarch64
        }
        fn new_vcpu(&self, e: u64, s: u64) -> Result<Box<dyn nixvm::vcpu::Vcpu>, VcpuError> {
            self.0.new_vcpu(e, s)
        }
        fn cpu_features(&self) -> CpuFeatures {
            let mut told = self.0.cpu_features();
            told.id_aa64isar1 |= 5 << 4 | 1 << 24;
            told
        }
        fn pauth(&self) -> bool {
            true
        }
    }
    let signing = || -> Box<dyn Backend> { Box::new(Signing(backend("rsemu").unwrap())) };
    let Some(dir) = built_aarch64() else { return };
    let elf = std::fs::read(dir.join("snap_pauth")).unwrap();
    let (hwcap, _) = signing().cpu_features().hwcaps();
    assert_eq!(hwcap >> 30 & 0b11, 0b11, "paca and pacg");

    // Uninterrupted, then from a snapshot.
    let (code, full) = run_plain(&elf, signing(), 1);
    assert_eq!(
        (code, full.as_str()),
        (7, format!("ready\n{PAUTH_LINES}").as_str())
    );
    let (snap, _) = snapshot_at_ready(&elf, signing(), 1);
    let tasks = super::machine(&snap).tasks;
    assert_eq!(tasks.len(), 2, "the program and its child");
    for t in &tasks {
        let keys = t.cpu.pauth.as_ref().expect("a task with keys");
        assert_eq!(keys.len(), 11, "five keys and the disabled ones");
        assert_eq!(keys[10], 0b0100, "the A data key is off");
        assert_eq!(
            keys,
            tasks[0].cpu.pauth.as_ref().unwrap(),
            "a fork's are its parent's"
        );
        assert!(keys[..10].iter().all(|&half| half != 0));
    }
    for n in [1, 2] {
        let opts = RestoreOptions::default().backend(signing()).ncpus(n);
        let (code, out) = restore_and_run_with(&snap, opts);
        assert_eq!(
            (code, out.as_str()),
            (7, PAUTH_LINES),
            "restored on {n} CPU"
        );
    }

    // The same core, its guests told of no pointer authentication: not the
    // CPU this guest saw. Forced, the core takes the keys all the same.
    let err = Kernel::restore(
        &snap[..],
        RestoreOptions::default().backend(backend("rsemu").unwrap()),
    )
    .unwrap_err();
    assert!(
        matches!(&err, SnapshotError::Incompatible(m)
            if m.contains("ID_AA64ISAR1_EL1.APA") && m.contains("ID_AA64ISAR1_EL1.GPA")),
        "{err}"
    );
    let opts = RestoreOptions::default()
        .backend(backend("rsemu").unwrap())
        .force(true);
    let (code, out) = restore_and_run_with(&snap, opts);
    assert_eq!((code, out.as_str()), (7, PAUTH_LINES));

    // The hypervisor's CPU signs with another algorithm (and nixvm gives
    // its Linux guests no keys): refused, and forced, refused for the keys.
    if let Some(hvf) = backend("hvf") {
        let err = Kernel::restore(&snap[..], RestoreOptions::default().backend(hvf)).unwrap_err();
        assert!(
            matches!(&err, SnapshotError::Incompatible(m) if m.contains("ID_AA64ISAR1_EL1.APA")),
            "{err}"
        );
        let opts = RestoreOptions::default()
            .backend(backend("hvf").unwrap())
            .force(true);
        let err = Kernel::restore(&snap[..], opts).unwrap_err();
        assert!(
            matches!(&err, SnapshotError::Incompatible(m)
                if m.contains("pointer-authentication keys") && m.contains("hvf")),
            "{err}"
        );
    }

    // A guest told of none has no keys: none in its image (as in every
    // snapshot from before they were kept), and it restores anywhere.
    for from in backends() {
        let (snap, _) = snapshot_at_ready(&elf, backend(from).unwrap(), 1);
        let tasks = super::machine(&snap).tasks;
        assert!(tasks.iter().all(|t| t.cpu.pauth.is_none()), "{from}");
        for to in backends() {
            let opts = RestoreOptions::default().backend(backend(to).unwrap());
            let (code, out) = restore_and_run_with(&snap, opts);
            assert_eq!((code, out.as_str()), (7, "no keys\n"), "{from} -> {to}");
        }
    }
}

/// Stopping an aarch64 or armv7 machine for a snapshot over and over, and
/// letting it carry on, changes nothing it can see: an `svc` blocked in a
/// read, a futex, a sleep, a poll, an `SA_RESTART` read and a sleep a
/// handler interrupts are rewound and issued again, and end as without.
#[test]
fn quiescing_arm_guests_over_and_over_changes_nothing() {
    let mut cases: Vec<(&Path, &str, usize)> = Vec::new();
    if let Some(d) = built_aarch64() {
        for b in backends() {
            cases.push((d, b, 1));
        }
        cases.push((d, "rsemu", 2));
        if hvf_wanted() {
            cases.push((d, "hvf", 2));
        }
    }
    if let Some(d) = built_armv7() {
        cases.push((d, "rsemu", 1));
        cases.push((d, "rsemu", 2));
    }
    for (dir, name, ncpus) in cases {
        let elf = std::fs::read(dir.join("snap_block")).unwrap();
        let what = format!("{} on {name} x{ncpus}", dir.display());
        let Some(b) = backend(name) else { continue };
        let (code, want) = run_plain(&elf, b, ncpus);
        assert_eq!(code, 0, "{what}: {want}");
        for line in [
            "read: n=4 data",
            "cond: woken",
            "sleep: r=0 enough=1",
            "poll: r=1 revents=1 early=1",
            "restart: n=5 later handled=1",
            "eintr: r=-1 EINTR rem_ok=1 handled=1",
        ] {
            assert!(want.contains(line), "{what}: no `{line}` in:\n{want}");
        }
        super::check_quiesces(&what, &want, || boot(&elf, backend(name).unwrap(), ncpus));
    }
}

/// 32-bit ARM programs — a forked child blocked on a pipe, threads in futex
/// waits, a thread computing in Thumb-2 with its VFP registers, `FPSCR`
/// rounding and `TPIDRURO` TLS live — snapshotted on rsemu and restored
/// there, serial and SMP. An explicit HVF restore must refuse them.
#[test]
fn armv7_guests_restore_on_rsemu() {
    let Some(dir) = built_armv7() else { return };
    for name in ["snap_basic", "snap_threads", "snap_cpu"] {
        round_trip(dir, name, "rsemu", 1, &[("rsemu", 1), ("rsemu", 2)]);
    }
    round_trip(dir, "snap_threads", "rsemu", 2, &[("rsemu", 1)]);

    let elf = std::fs::read(dir.join("snap_basic")).unwrap();
    let Some((code, tail, snap)) = snapshot_of(&elf, "snap_basic", "rsemu", 1) else {
        return;
    };
    if let Some(hvf) = backend("hvf") {
        let err = Kernel::restore(&snap[..], RestoreOptions::default().backend(hvf)).unwrap_err();
        assert!(
            matches!(&err, SnapshotError::Incompatible(m) if m.contains("32-bit ARM")),
            "{err}"
        );
    }
    // With no backend named, the restore picks one that runs AArch32 code.
    let (rcode, rout) = restore_and_run_with(&snap, RestoreOptions::default());
    assert_eq!((rcode, rout), (code, tail));
}
