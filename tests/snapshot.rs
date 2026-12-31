//! Snapshots (docs/snapshot.md): stop a running guest, write it out, and
//! carry it on — in this process, in another one (`nixvm restore`), and on
//! another backend; plus stopping and resuming a guest over and over with
//! blocking system calls in flight, and the fixture that keeps old snapshots
//! readable.
//!
//! The guests are C programs in `tests/guest/snap_*.c`, built with `gcc
//! -static`; the tests that need them skip themselves (saying so) without
//! it. KVM tests skip without `/dev/kvm`.
//!
//! On a Mac (arm64) only the aarch64 guests are built (`snapshot_arm`), and
//! run on Hypervisor.framework as well with `NIXVM_HVF=1` in a binary signed
//! with the hypervisor entitlement (`scripts/hvf-itest.sh`).
#![cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "macos", target_arch = "aarch64")
))]

#[cfg(feature = "tunnel")]
#[path = "snapshot/tunnel.rs"]
mod tunnel;

/// A `Vm`'s snapshots (the browser terminal's).
#[path = "snapshot/vm.rs"]
mod vm;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use nixvm::Arch;
use nixvm::Resources;
use nixvm::fs::{DevFs, MountFs, MountTable, ProcFs, TmpFs};
use nixvm::kernel::{Kernel, Pumped, RestoreOptions, SnapshotOptions};
use nixvm::loader::{ProcessSpec, load_static_for_cpu};
use nixvm::snapshot::SnapshotError;
use nixvm::vcpu::mem::PAGE_SIZE;
use nixvm::vcpu::{Backend, GuestMemory, VcpuError};

/// The guest programs, built once; `None` (after saying why) without gcc.
fn built() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        if !cfg!(target_os = "linux") {
            eprintln!("skipping: the x86-64 guests are built on an x86-64 Linux host");
            return None;
        }
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("snapshot_guests");
        std::fs::create_dir_all(&dir).unwrap();
        for name in [
            "snap_basic",
            "snap_threads",
            "snap_block",
            "snap_refuse",
            "snap_net",
            "snap_egress",
            #[cfg(feature = "tunnel")]
            "snap_tunnel",
            "snap_mem",
            "snap_files",
            "snap_clock",
            "snap_core",
            "snap_seccomp",
            "snap_devices",
            "snap_ptrace",
            "snap_ptrace_step",
            "snap_ptrace_armed",
            "snap_hwbp",
            "smp_traps",
            "snap_events",
            "inotify_snap",
            "snap_fault",
            "snap_oom",
            "snap_out",
            "snap_sotimeo",
            "snap_walltimer",
            "snap_unix",
            "snap_pty",
            "snap_ipc",
            "snap_fsref",
            "snap_ns",
            "snap_futex",
            "snap_notify",
            "snap_sound",
            "snap_binds",
            "snap_term",
            "snap_vmsh",
            "snap_fsgs",
        ] {
            let out = Command::new("gcc")
                .args(["-static", "-O1", "-w", "-pthread", "-o"])
                .arg(dir.join(name))
                .arg(Path::new("tests/guest").join(format!("{name}.c")))
                .output();
            match out {
                Ok(o) if o.status.success() => {}
                Ok(o) => {
                    eprintln!(
                        "skipping: can't build {name}: {}",
                        String::from_utf8_lossy(&o.stderr)
                    );
                    return None;
                }
                Err(e) => {
                    eprintln!("skipping: no gcc: {e}");
                    return None;
                }
            }
        }
        // The i386 one, where gcc can build 32-bit programs. It names SSE
        // registers, which a gcc whose `-m32` means i686 (Ubuntu's) refuses
        // without `-msse2`.
        let out = Command::new("gcc")
            .args(["-m32", "-msse2", "-static", "-O1", "-w", "-pthread", "-o"])
            .arg(dir.join("snap_ia32"))
            .arg("tests/guest/snap_ia32.c")
            .output();
        if !out.as_ref().is_ok_and(|o| o.status.success()) {
            let _ = std::fs::remove_file(dir.join("snap_ia32"));
        }
        Some(dir)
    })
    .as_deref()
}

fn setup_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // A KVM guest is told only of CPU features every backend has, so its
    // snapshots restore on the interpreters.
    ONCE.call_once(|| {
        nixvm::env::Env::from_process()
            .with("NIXVM_CPU", "baseline")
            .install();
    });
}

/// A captured output stream.
#[derive(Clone, Default)]
struct Out(Arc<Mutex<Vec<u8>>>);

impl Write for Out {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Out {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }
}

/// A backend by name: `kvm` (`None` without it), `rsemu`.
fn backend(name: &str) -> Option<Box<dyn Backend>> {
    setup_env();
    match name {
        "kvm" => match nixvm::vcpu::select(Arch::X86_64) {
            Ok(b) if b.name() == "kvm" => Some(b),
            _ => {
                eprintln!("skipping the KVM case: no KVM here");
                None
            }
        },
        "rsemu" => Some(nixvm::vcpu::interpreter(Arch::X86_64).unwrap()),
        _ => None,
    }
}

/// The backends to try: every one this build and host have.
fn backends() -> Vec<&'static str> {
    vec!["kvm", "rsemu"]
}

/// A machine ready to run `elf` as PID 1 (`/prog` in a tmpfs root, with a
/// tmpfs `/tmp`, `/dev` and `/proc`), its stdout and stderr captured.
struct Boot {
    kernel: Kernel,
    vcpu: Box<dyn nixvm::vcpu::Vcpu>,
    mem: GuestMemory,
    out: Out,
    _backend: Box<dyn Backend>,
}

fn boot(elf: &[u8], backend: Box<dyn Backend>, ncpus: usize) -> Boot {
    boot_with(elf, backend, Resources::new(ncpus, 256 << 20))
}

/// [`boot`], with the CPUs and memory `res` says (and room to change them).
fn boot_with(elf: &[u8], backend: Box<dyn Backend>, res: Resources) -> Boot {
    boot_full(elf, backend, res, &[], Vec::new())
}

/// [`boot_with`], `args` after `/prog`, and `extra` mounted too (their
/// mount points made in the root).
fn boot_full(
    elf: &[u8],
    backend: Box<dyn Backend>,
    res: Resources,
    args: &[&str],
    extra: Vec<(&str, Box<dyn MountFs>)>,
) -> Boot {
    let mut root = TmpFs::new();
    root.create("prog", 0o755).unwrap();
    root.write_at("prog", 0, elf).unwrap();
    root.mkdir("tmp", 0o1777).unwrap();
    root.mkdir("dev", 0o755).unwrap();
    root.mkdir("proc", 0o555).unwrap();
    for (point, _) in &extra {
        root.mkdir(point.trim_start_matches('/'), 0o755).unwrap();
    }
    let mut mounts = MountTable::new();
    mounts.mount("/", Box::new(root));
    mounts.mount("/tmp", Box::new(TmpFs::new()));
    mounts.mount("/dev", Box::new(DevFs::new()));
    mounts.mount("/proc", Box::new(ProcFs::with_resources(res.clone())));
    for (point, fs) in extra {
        mounts.mount(point, fs);
    }
    let mut mem = GuestMemory::new_growable(
        nixvm::vcpu::mem::DEFAULT_GUEST_BASE,
        nixvm::vcpu::mem::DEFAULT_GUEST_VSIZE,
        res.memory(),
        res.max_memory(),
    );
    mem.set_guest_arch(Arch::X86_64).unwrap();
    let argv: Vec<String> = std::iter::once("/prog")
        .chain(args.iter().copied())
        .map(String::from)
        .collect();
    let spec = ProcessSpec::new(argv.clone(), vec!["PATH=/".to_string()]);
    let img = load_static_for_cpu(&mut mem, elf, &spec, &backend.cpu_features()).unwrap();
    let vcpu = backend.new_vcpu(img.entry, img.stack_pointer).unwrap();
    let mid = (img.program_break + (img.stack_bottom - img.program_break) / 2) & !(PAGE_SIZE - 1);
    let mut kernel = Kernel::new(Arch::X86_64, mounts);
    kernel.set_cpu_features(backend.cpu_features());
    kernel.set_guest_cpu(backend.name(), backend.guest_cpu());
    let out = Out::default();
    kernel.set_stdout(Box::new(out.clone()));
    kernel.set_stderr(Box::new(out.clone()));
    kernel.set_stdin(Box::new(std::io::empty()));
    kernel.set_cwd("/");
    kernel.set_exe("/prog");
    kernel.set_cmdline(argv);
    kernel.set_heap(img.program_break, mid);
    kernel.set_mmap_area(img.stack_bottom, mid);
    kernel.set_resources(res);
    mem.calibrate_vdso(vcpu.as_ref());
    Boot {
        kernel,
        vcpu,
        mem,
        out,
        _backend: backend,
    }
}

fn program(name: &str) -> Option<Vec<u8>> {
    let path = built()?.join(name);
    if !path.exists() {
        eprintln!("skipping: {name} wasn't built (no gcc -m32 with a 32-bit libc?)");
        return None;
    }
    Some(std::fs::read(path).unwrap())
}

/// Run a machine to the end: PID 1's exit code and the output.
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

/// Wait (up to 30 s) until `out` has printed `ready`.
fn wait_ready(out: &Out) {
    let t0 = Instant::now();
    while !out.text().contains("ready\n") {
        assert!(
            t0.elapsed() < Duration::from_secs(30),
            "the guest never got ready: {}",
            out.text()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Run `elf` until it prints `ready`, then snapshot it and stop it: the
/// snapshot and what it printed before.
fn snapshot_at_ready(elf: &[u8], backend: Box<dyn Backend>, ncpus: usize) -> (Vec<u8>, String) {
    snapshot_at_ready_with(elf, backend, Resources::new(ncpus, 256 << 20))
}

fn snapshot_at_ready_with(
    elf: &[u8],
    backend: Box<dyn Backend>,
    res: Resources,
) -> (Vec<u8>, String) {
    snapshot_boot_at_ready(boot_with(elf, backend, res))
}

/// [`snapshot_at_ready`] for a machine already booted.
fn snapshot_boot_at_ready(m: Boot) -> (Vec<u8>, String) {
    snapshot_boot_at_ready_with(m, SnapshotOptions::default())
}

/// [`snapshot_boot_at_ready`], the snapshot taken with `opts`.
fn snapshot_boot_at_ready_with(m: Boot, opts: SnapshotOptions) -> (Vec<u8>, String) {
    snapshot_boot_at_ready_after(m, opts, || ())
}

/// [`snapshot_boot_at_ready_with`], `at_ready` called between the guest's
/// `ready` and the snapshot.
fn snapshot_boot_at_ready_after(
    m: Boot,
    opts: SnapshotOptions,
    at_ready: impl FnOnce(),
) -> (Vec<u8>, String) {
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = m;
    let handle = kernel.snapshot_handle();
    let snap = Out::default();
    std::thread::scope(|s| {
        let run = s.spawn(|| kernel.run(vcpu, mem));
        wait_ready(&out);
        at_ready();
        handle
            .request(Box::new(snap.clone()), opts, true)
            .expect("snapshot");
        let r = run.join().unwrap();
        assert!(matches!(r, Err(VcpuError::Stopped)), "{r:?}");
    });
    assert!(kernel.stopped_for_snapshot());
    let bytes = snap.0.lock().unwrap().clone();
    (bytes, out.text())
}

/// Restore `snap` onto `backend` and run it to the end.
fn restore_and_run(snap: &[u8], backend: Box<dyn Backend>) -> (i32, String) {
    restore_and_run_with(snap, RestoreOptions::default().backend(backend))
}

fn restore_and_run_with(snap: &[u8], opts: RestoreOptions) -> (i32, String) {
    let mut r = Kernel::restore(snap, opts).expect("restore");
    r.kernel
        .set_notice_sink(nixvm::kernel::notice::stderr_sink());
    let out = Out::default();
    r.kernel.set_stdout(Box::new(out.clone()));
    r.kernel.set_stderr(Box::new(out.clone()));
    r.kernel.set_stdin(Box::new(std::io::empty()));
    let code = r.kernel.resume().expect("resume");
    (code, out.text())
}

/// Features a guest may have seen beyond the target's advertised CPU.
/// KVM uses the baseline model in these tests.
fn cpu_gap(from: &str, target: &str) -> &'static [&'static str] {
    match (from, target) {
        ("rsemu", "kvm") => &[
            "fsgsbase", "xsaveopt", "xsavec", "xgetbv1", "rdrand", "rdtscp",
        ],
        _ => &[],
    }
}

/// Whether a restore of a snapshot from `from` onto `target` has to be
/// forced past the CPU check (see [`cpu_gap`]).
fn needs_force(from: &str, target: &str) -> bool {
    !cpu_gap(from, target).is_empty()
}

/// How to restore `snap`, taken on `from`, onto `target` (`None` without
/// that backend here), and whether that's forced. A refusal names only
/// the features of [`cpu_gap`] — none of which these static programs run
/// (glibc's XSAVEC trampoline is for lazy binding, which they don't do) —
/// and is forced; every other pair restores as is.
fn restore_opts(snap: &[u8], from: &str, target: &str) -> Option<(RestoreOptions, &'static str)> {
    let b = backend(target)?;
    Some(
        match Kernel::restore(snap, RestoreOptions::default().backend(b)) {
            Err(SnapshotError::Incompatible(m)) if m.contains("CPU features") => {
                let gap = cpu_gap(from, target);
                let named = m
                    .split_once("lacks: ")
                    .and_then(|(_, r)| r.split_once(" ("))
                    .map_or("", |(l, _)| l);
                assert!(
                    !gap.is_empty() && named.split(", ").all(|f| gap.contains(&f)),
                    "{from} -> {target} refused: {m}"
                );
                (
                    RestoreOptions::default()
                        .backend(backend(target).unwrap())
                        .force(true),
                    " (forced past the CPU check)",
                )
            }
            Ok(_) => (
                RestoreOptions::default().backend(backend(target).unwrap()),
                "",
            ),
            Err(e) => panic!("{from} -> {target}: {e}"),
        },
    )
}

/// Snapshot `name` at its `ready` on `from` (with `ncpus`), restore it on
/// each of `to`, and check every restored run finishes as an uninterrupted
/// one does.
fn round_trip(name: &str, from: &str, ncpus: usize, to: &[&str]) {
    let Some(elf) = program(name) else { return };
    let Some(b) = backend(from) else { return };
    let (code, full) = run_plain(&elf, b, ncpus);
    let tail = full
        .split_once("ready\n")
        .unwrap_or_else(|| panic!("{name} printed no ready: {full}"))
        .1
        .to_string();
    let Some(b) = backend(from) else { return };
    let (snap, before) = snapshot_at_ready(&elf, b, ncpus);
    assert!(before.ends_with("ready\n"), "{before}");
    let info = nixvm::snapshot::info(&snap[..]).unwrap();
    assert_eq!(info.manifest.arch, "x86_64");
    assert!(
        info.manifest
            .tasks
            .iter()
            .any(|t| t.pid == 1 && t.comm == "prog")
    );
    for target in to {
        let Some((opts, forced)) = restore_opts(&snap, from, target) else {
            continue;
        };
        let (rcode, rout) = restore_and_run_with(&snap, opts);
        assert_eq!(
            (rcode, rout.as_str()),
            (code, tail.as_str()),
            "{name}: snapshot on {from} ({ncpus} CPU), restored on {target}"
        );
        eprintln!("{name}: {from} x{ncpus} -> {target}: ok{forced}");
    }
}

#[test]
fn a_process_restores_in_process_and_across_backends() {
    for from in backends() {
        round_trip("snap_basic", from, 1, &backends());
    }
}

#[test]
fn threads_restore_in_process_and_across_backends() {
    for from in backends() {
        round_trip("snap_threads", from, 1, &backends());
    }
    // Taken from the SMP scheduler, restored on the serial one and back.
    round_trip("snap_threads", "kvm", 3, &["kvm", "rsemu"]);
    round_trip("snap_threads", "rsemu", 2, &["rsemu"]);
}

/// A restored process with several threads has its address space marked
/// shared, as `clone(CLONE_VM)` marks it, so the SMP scheduler runs its
/// threads one at a time (standing in for a cross-CPU TLB flush on
/// `munmap`); a single-threaded one isn't.
#[test]
fn restored_threads_share_their_address_space_as_cloned_ones_do() {
    for (name, shared) in [("snap_threads", true), ("snap_basic", false)] {
        let Some(elf) = program(name) else { return };
        for from in backends() {
            let Some(b) = backend(from) else { continue };
            let (snap, _) = snapshot_at_ready(&elf, b, 2);
            for target in backends() {
                let Some((opts, _)) = restore_opts(&snap, from, target) else {
                    continue;
                };
                let r = Kernel::restore(&snap[..], opts).expect("restore");
                assert_eq!(
                    r.kernel.space_shared_for_test(1),
                    Some(shared),
                    "{name}: {from} -> {target}"
                );
            }
        }
    }
}

/// What `snap_clock` prints when its clocks behave.
const CLOCK_LINES: &[&str] = &[
    "mono: backwards=0 agree=1",
    "mono: gap_ok=1",
    "abs: r=0 met=1 prompt=1",
    "rel: r=0 enough=1 prompt=1",
    "itimer: alarms=1",
    "uptime: proc=1 sysinfo=1",
    "cpu: carried=1 thread=1",
];

/// `snap_clock`'s uninterrupted run on `name`: its exit code and what it
/// prints after `ready`, checked.
fn clock_baseline(elf: &[u8], name: &str, ncpus: usize) -> Option<(i32, String)> {
    let (code, full) = run_plain(elf, backend(name)?, ncpus);
    assert_eq!(code, 0, "{name}: {full}");
    for line in CLOCK_LINES {
        assert!(full.contains(line), "{name}: no `{line}` in:\n{full}");
    }
    Some((code, full.split_once("ready\n").unwrap().1.to_string()))
}

/// What is left for a restored `snap_clock` to print of `tail` ([`clock_baseline`])
/// when the snapshot was taken with `before` printed: on a loaded host the
/// machine may stop a while after `ready`.
fn clock_rest<'a>(before: &str, tail: &'a str) -> &'a str {
    let (_, done) = before.split_once("ready\n").unwrap();
    tail.strip_prefix(done)
        .unwrap_or_else(|| panic!("before the snapshot:\n{before}"))
}

/// The guest's monotonic clock carries on from the snapshot's reading when
/// it's restored after the host waited a while: absolute `CLOCK_MONOTONIC`
/// deadlines and interval timers are met on time by the guest's clock, the
/// stopped time doesn't show, the vDSO agrees with the system call, and
/// `/proc/uptime`, `sysinfo` and the CPU-time clocks follow. Every backend
/// to every backend, serial and SMP.
#[test]
fn clocks_carry_on_across_a_snapshot() {
    let Some(elf) = program("snap_clock") else {
        return;
    };
    for (from, ncpus) in [("kvm", 1), ("rsemu", 1), ("kvm", 2), ("rsemu", 2)] {
        let Some((code, tail)) = clock_baseline(&elf, from, ncpus) else {
            continue;
        };
        let Some(b) = backend(from) else { continue };
        let (snap, before) = snapshot_at_ready(&elf, b, ncpus);
        let rest = clock_rest(&before, &tail);
        // Stopped for longer than the guest's own deadlines are away: they
        // must still be met by its clock, not the host's.
        std::thread::sleep(Duration::from_secs(3));
        for to in backends() {
            let Some((opts, forced)) = restore_opts(&snap, from, to) else {
                continue;
            };
            let (rcode, rout) = restore_and_run_with(&snap, opts);
            assert_eq!(
                (rcode, rout.as_str()),
                (code, rest),
                "snap_clock: {from} x{ncpus} -> {to}"
            );
            eprintln!("snap_clock: {from} x{ncpus} -> {to}: ok{forced}");
        }
    }
}

/// A snapshot whose monotonic clock is ahead of this host's (one taken on a
/// host up for longer) restores without force, and the guest's clock
/// carries on from it: nothing in the guest notices.
#[test]
fn a_snapshot_from_a_host_up_for_longer_restores() {
    let Some(elf) = program("snap_clock") else {
        return;
    };
    let ahead = Duration::from_hours(30 * 24);
    for from in backends() {
        let Some((code, tail)) = clock_baseline(&elf, from, 1) else {
            continue;
        };
        let Some(b) = backend(from) else { continue };
        let m = boot(&elf, b, 1);
        // As if the machine had booted on a host up for a month more.
        m.kernel.advance_monotonic_for_test(ahead);
        m.mem
            .shift_vdso_monotonic(i64::try_from(ahead.as_nanos()).unwrap());
        let (snap, before) = snapshot_boot_at_ready(m);
        let rest = clock_rest(&before, &tail);
        let info = nixvm::snapshot::info(&snap[..]).unwrap();
        let host = nixvm::clock::now_monotonic().as_nanos() as u64;
        assert!(
            info.manifest.clock.monotonic_ns > host + ahead.as_nanos() as u64 / 2,
            "the snapshot's clock is ahead of this host's"
        );
        for to in backends() {
            let Some((opts, _)) = restore_opts(&snap, from, to) else {
                continue;
            };
            assert!(!opts.force || needs_force(from, to));
            let (rcode, rout) = restore_and_run_with(&snap, opts);
            assert_eq!(
                (rcode, rout.as_str()),
                (code, rest),
                "snap_clock ahead: {from} -> {to}"
            );
            eprintln!("snap_clock ahead: {from} -> {to}: ok");
        }
    }
}

/// An i386 program (compatibility mode) restores on each x86 backend: its
/// threads' GDT TLS entries, its LDT in `%fs`, x87/SSE state across an `int
/// $0x80`, a handler asleep on its 32-bit signal frame through the vDSO's
/// fast entry (rewound onto the vDSO's `int $0x80`, and repatched for the
/// restoring CPU's vendor), a futex wait.
#[test]
fn an_i386_program_restores_on_each_x86_backend() {
    let Some(elf) = program("snap_ia32") else {
        return;
    };
    // It's snapshot with its threads where they should be: asleep, waiting.
    let (snap, _) = snapshot_at_ready(&elf, backend("rsemu").unwrap(), 1);
    let tasks = nixvm::snapshot::info(&snap[..]).unwrap().manifest.tasks;
    let states: Vec<&str> = tasks.iter().map(|t| t.state.as_str()).collect();
    assert_eq!(tasks.len(), 3, "{states:?}");
    assert!(
        states.iter().filter(|s| s.contains("anosleep")).count() == 2
            && states.iter().any(|s| s.contains("Futex")),
        "{states:?}"
    );
    for from in backends() {
        round_trip("snap_ia32", from, 1, &backends());
    }
    round_trip("snap_ia32", "kvm", 2, &["kvm", "rsemu"]);
    round_trip("snap_ia32", "rsemu", 2, &["rsemu", "kvm"]);
}

/// The `FS` and `GS` bases restore as the CPU had them. A program told of
/// FSGSBASE (on rsemu's core) wrote both itself and sleeps in a system call
/// with `FS` away from the thread pointer the kernel installed, which is
/// what a restore from the kernel's record would give it back; one on the
/// portable CPU model (KVM here) set `GS` with `arch_prctl`, and restores on
/// either backend.
#[test]
fn segment_bases_restore_as_the_cpu_had_them() {
    let Some(elf) = program("snap_fsgs") else {
        return;
    };
    let (snap, _) = snapshot_at_ready(&elf, backend("rsemu").unwrap(), 1);
    let m = machine(&snap);
    let t = &m.tasks[0];
    assert!(
        t.cpu.fs_base.is_some_and(|fs| fs != 0) && t.cpu.gs_base != 0,
        "{:?} {:#x}",
        t.cpu.fs_base,
        t.cpu.gs_base
    );
    // An older reader installs the task's `fs_base`: the same one.
    assert_eq!(t.cpu.fs_base, Some(t.fs_base));
    round_trip("snap_fsgs", "rsemu", 1, &["rsemu"]);
    round_trip("snap_fsgs", "kvm", 1, &["kvm", "rsemu"]);
}

/// Threads of one process restored onto several KVM CPUs, all trapping
/// into the kernel at once — page faults on fresh pages, `syscall`s, `int
/// $0x80`s, signals — each get their own trap frames back. (A restored
/// process's threads run on their CPUs at once; they shared a kernel stack,
/// and overwrote one another's frames: the program crashed, deadlocked or
/// saw its siblings' results.) Restored again and again, each with a time
/// limit, so a deadlock fails rather than hangs.
#[test]
fn threads_restored_on_several_kvm_cpus_trap_at_once() {
    let Some(elf) = program("smp_traps") else {
        return;
    };
    for ncpus in [4, 8] {
        let Some(b) = backend("kvm") else { return };
        let (snap, before) = snapshot_at_ready(&elf, b, ncpus);
        assert!(before.ends_with("ready\n"), "{before}");
        let snap = Arc::new(snap);
        for run in 0..8 {
            let (tx, rx) = std::sync::mpsc::channel();
            let snap = Arc::clone(&snap);
            std::thread::spawn(move || {
                let _ = tx.send(restore_and_run(&snap, backend("kvm").unwrap()));
            });
            let (code, out) = rx
                .recv_timeout(Duration::from_secs(120))
                .unwrap_or_else(|_| panic!("x{ncpus} run {run}: still running after 120 s"));
            assert_eq!((code, out.as_str()), (0, "PASS\n"), "x{ncpus} run {run}");
        }
        eprintln!("smp_traps: restored on {ncpus} KVM CPUs 8 times: ok");
    }
}

/// Take live snapshots throughout one run without stopping the guest.
fn run_with_quiesces(guest: Boot) -> (i32, Out, usize) {
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = guest;
    let handle = kernel.snapshot_handle();
    let mut taken = 0;
    let code = std::thread::scope(|s| {
        let run = s.spawn(|| kernel.run(vcpu, mem));
        wait_ready(&out);
        while !run.is_finished() {
            match handle.request(Box::new(std::io::sink()), SnapshotOptions::default(), false) {
                Ok(()) => taken += 1,
                Err(SnapshotError::Busy(_)) => {}
                Err(e) => panic!("{e}"),
            }
            std::thread::sleep(Duration::from_millis(3));
        }
        run.join().unwrap().unwrap()
    });
    (code, out, taken)
}

/// The guest sleeps for a fixed time. A busy host may fit fewer than
/// eight snapshots in that window. Every run must be interrupted repeatedly
/// and give exactly the same result as the uninterrupted guest.
fn check_quiesces(what: &str, want: &str, start: impl Fn() -> Boot) {
    let mut taken = 0;
    while taken < 8 {
        let (code, out, count) = run_with_quiesces(start());
        assert!(count >= 2, "{what}: only {count} snapshots taken");
        assert_eq!((code, out.text().as_str()), (0, want), "{what}");
        taken += count;
    }
    eprintln!("{what}: {taken} quiesces, same output");
}

/// Stopping an i386 program for snapshots over and over, and letting it
/// carry on, changes nothing it sees: its `int $0x80` and fast-entry calls
/// rewound and issued again end as without.
#[test]
fn an_i386_program_quiesced_over_and_over_changes_nothing() {
    let Some(elf) = program("snap_ia32") else {
        return;
    };
    for (name, ncpus) in [("kvm", 1), ("rsemu", 1), ("kvm", 2), ("rsemu", 2)] {
        let Some(b) = backend(name) else { continue };
        let (code, want) = run_plain(&elf, b, ncpus);
        assert_eq!(code, 0, "{want}");
        let Some(b) = backend(name) else { continue };
        let (code, out, taken) = run_with_quiesces(boot(&elf, b, ncpus));
        // How many fit before the guest ends depends on the host's load (10-12
        // when idle); what matters is that several did and changed nothing.
        assert!(taken >= 2, "only {taken} snapshots taken");
        assert_eq!((code, out.text()), (0, want.clone()), "{name} x{ncpus}");
        eprintln!("snap_ia32 {name} x{ncpus}: {taken} quiesces, same output");
    }
}

/// A machine resized as it ran is snapshot with its CPUs and memory, and the
/// room it had to change them; restored, it has them again (or what the
/// restore asks for), and can still be resized.
#[test]
fn resources_survive_a_snapshot() {
    setup_env();
    let Some(elf) = program("snap_threads") else {
        return;
    };
    const MIB: u64 = 1 << 20;
    for name in backends() {
        let Some(b) = backend(name) else { continue };
        let (code, want) = run_plain(&elf, backend(name).unwrap(), 1);
        let res = Resources::new(1, 256 * MIB)
            .with_max_cpus(3)
            .with_max_memory(512 * MIB);
        let Boot {
            mut kernel,
            vcpu,
            mem,
            out,
            _backend,
        } = boot_with(&elf, b, res.clone());
        let handle = kernel.snapshot_handle();
        let snap = Out::default();
        std::thread::scope(|s| {
            let run = s.spawn(|| kernel.run(vcpu, mem));
            wait_ready(&out);
            res.set_cpus(2).unwrap();
            res.set_memory(384 * MIB).unwrap();
            // Resizes racing the snapshot: each lands whole, before or after.
            let racer = s.spawn(|| {
                for i in 0..200 {
                    let _ = res.set_cpus(1 + i % 3);
                }
                res.set_cpus(2).unwrap();
            });
            handle
                .request(Box::new(snap.clone()), SnapshotOptions::default(), true)
                .expect("snapshot");
            racer.join().unwrap();
            let r = run.join().unwrap();
            assert!(matches!(r, Err(VcpuError::Stopped)), "{r:?}");
        });
        let bytes = snap.0.lock().unwrap().clone();
        let m = nixvm::snapshot::info(&bytes[..]).unwrap().manifest;
        assert!((1..=3).contains(&m.ncpus), "{name}: {}", m.ncpus);
        assert_eq!(
            (m.max_cpus, m.memory, m.max_memory),
            (3, 384 * MIB, 512 * MIB),
            "{name}"
        );

        // As it was: resizable within the same room.
        let mut r = Kernel::restore(
            &bytes[..],
            RestoreOptions::default().backend(backend(name).unwrap()),
        )
        .expect("restore");
        let rres = r.kernel.resources().clone();
        assert_eq!(
            (
                rres.cpus(),
                rres.max_cpus(),
                rres.memory(),
                rres.max_memory()
            ),
            (m.ncpus as usize, 3, 384 * MIB, 512 * MIB),
            "{name}"
        );
        rres.set_cpus(3).unwrap();
        let o = Out::default();
        r.kernel.set_stdout(Box::new(o.clone()));
        r.kernel.set_stderr(Box::new(o.clone()));
        r.kernel.set_stdin(Box::new(std::io::empty()));
        let got = r.kernel.resume().expect("resume");
        assert_eq!(rres.memory(), 384 * MIB, "{name}");
        let before = out.text();
        assert_eq!(
            (got, format!("{before}{}", o.text())),
            (code, want.clone()),
            "{name}"
        );

        // With more than it had room for: that's the new room.
        let opts = RestoreOptions::default()
            .backend(backend(name).unwrap())
            .ncpus(4)
            .mem_bytes(640 * MIB);
        let r = Kernel::restore(&bytes[..], opts).expect("restore bigger");
        let rres = r.kernel.resources();
        assert_eq!(
            (
                rres.cpus(),
                rres.max_cpus(),
                rres.memory(),
                rres.max_memory()
            ),
            (4, 4, 640 * MIB, 640 * MIB),
            "{name}"
        );
        eprintln!("{name}: resources kept across the snapshot");
    }
}

/// Check that `name`, run without a snapshot, does what its test relies on
/// (so a round trip can't pass by both runs failing alike).
fn expect_lines(name: &str, lines: &[&str]) {
    let Some(elf) = program(name) else { return };
    let (code, out) = run_plain(&elf, backend("rsemu").unwrap(), 1);
    assert_eq!(code, 0, "{out}");
    for l in lines {
        assert!(out.contains(l), "{name}: no `{l}` in:\n{out}");
    }
}

/// Shared anonymous memory across a fork (with a futex wait on it), a
/// sealed memfd, a file mapped shared and private, `/dev/shm`, memory
/// policies and pages with the same contents: each kept by a snapshot,
/// serial and SMP.
#[test]
fn memory_restores_in_process_and_across_backends() {
    expect_lines(
        "snap_mem",
        &[
            "shared counter 4000, child 3",
            "memfd: seals 0x6 byte Z size 12388 shrink -1/1 mapped ap",
            "file: shared S private PS, in the file S f",
            "devshm: in /dev/shm / in /dev/shm",
            "wipe-on-fork: child saw 10",
            "guard page: 0x5e",
            "mseal 0: mprotect -1/1",
            "membarrier 0",
        ],
    );
    for from in backends() {
        round_trip("snap_mem", from, 1, &backends());
    }
    round_trip("snap_mem", "kvm", 2, &["kvm", "rsemu"]);
    round_trip("snap_mem", "rsemu", 2, &["rsemu"]);
}

/// Locks held with a waiter, an OFD lock, fcntl attributes, an unlinked
/// open file, a mapping of a file renamed since, a program unlinked while it
/// runs, and working directories renamed, removed and mounted over: each kept by a snapshot, serial and SMP.
#[test]
fn files_restore_in_process_and_across_backends() {
    expect_lines(
        "snap_files",
        &[
            "memfd: stored into before",
            "owner 1234 sig 10",
            "posix lock write by parent 1; ofd lock read pid -1; flock -1/",
            "bound: posix lock write; flock -1",
            "directory: flock -1, a dup's -1, closed 0; O_PATH -1",
            "unlinked: unlinked data, name gone",
            "/tmp/moved: /tmp/up/to, there, its file, /tmp/up",
            "/tmp/removed: No such file or directory, no links, empty, /tmp",
            "/tmp/over: /tmp/over, there, its file, /tmp",
            "program: /tmp/program (deleted), 0 links, written: Text file busy",
            "program: run again",
            "mapped: stored, links 1",
            "waiter: setlkw 0 flock 0",
            "waiter exited 4",
        ],
    );
    for from in backends() {
        round_trip("snap_files", from, 1, &backends());
    }
    round_trip("snap_files", "kvm", 2, &["kvm", "rsemu"]);
    round_trip("snap_files", "rsemu", 2, &["rsemu"]);
}

/// `snap_big` with `zero_mb` MiB of zeros and `random_mb` MiB of random
/// bytes, built now; `None` without gcc.
fn snap_big(zero_mb: u32, random_mb: u32) -> Option<Vec<u8>> {
    built()?;
    let bin = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("snapshot_guests")
        .join(format!("snap_big_{zero_mb}_{random_mb}"));
    let ok = Command::new("gcc")
        .args(["-static", "-O1", "-w"])
        .arg(format!("-DZERO_MB={zero_mb}"))
        .arg(format!("-DRANDOM_MB={random_mb}"))
        .arg("-o")
        .arg(&bin)
        .arg("tests/guest/snap_big.c")
        .status()
        .ok()?;
    assert!(ok.success());
    Some(std::fs::read(&bin).unwrap())
}

/// A restore into less guest memory than the snapshot's pages need is
/// refused up front, saying how much it needs; with enough it runs. Zero
/// pages and pages with the same contents don't count.
#[test]
fn a_restore_into_too_little_memory_is_refused() {
    let Some(elf) = snap_big(64, 48) else { return };
    let Some(b) = backend("rsemu") else { return };
    let (snap, _) = snapshot_at_ready_with(&elf, b, Resources::new(1, 256 << 20));
    let info = nixvm::snapshot::info(&snap[..]).unwrap();
    let need = info.manifest.resident_bytes;
    // The random part, and of the zeros only one page in 64.
    assert!(
        (48 << 20..56 << 20).contains(&need),
        "resident {need} bytes"
    );
    let err = Kernel::restore(
        &snap[..],
        RestoreOptions::default()
            .backend(backend("rsemu").unwrap())
            .mem_bytes(40 << 20),
    )
    .unwrap_err();
    assert!(
        matches!(&err, SnapshotError::Incompatible(m) if m.contains("needs at least")),
        "{err}"
    );
    let (code, out) = restore_and_run_with(
        &snap,
        RestoreOptions::default()
            .backend(backend("rsemu").unwrap())
            .mem_bytes(80 << 20),
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.starts_with("sum "), "{out}");
}

/// How big and how fast snapshots are: a guest with 1 GiB of mostly-zero
/// memory and 256 MiB of random bytes (`cargo test --release --test
/// snapshot -- --ignored --nocapture measure`).
#[test]
#[ignore = "a measurement: takes 1.5 GiB of guest memory"]
fn measure_snapshot_size_and_time() {
    let Some(elf) = snap_big(1024, 256) else {
        return;
    };
    for name in ["kvm", "rsemu"] {
        let Some(b) = backend(name) else { continue };
        let Boot {
            mut kernel,
            vcpu,
            mem,
            out,
            _backend,
        } = boot_with(&elf, b, Resources::new(1, 2 << 30));
        let handle = kernel.snapshot_handle();
        let snap = Out::default();
        let mut took = Duration::ZERO;
        std::thread::scope(|s| {
            let run = s.spawn(|| kernel.run(vcpu, mem));
            wait_ready(&out);
            let t0 = Instant::now();
            handle
                .request(Box::new(snap.clone()), SnapshotOptions::default(), true)
                .unwrap();
            took = t0.elapsed();
            let _ = run.join();
        });
        let bytes = snap.0.lock().unwrap().clone();
        let info = nixvm::snapshot::info(&bytes[..]).unwrap();
        let t0 = Instant::now();
        let mut r = Kernel::restore(
            &bytes[..],
            RestoreOptions::default().backend(backend(name).unwrap()),
        )
        .unwrap();
        let restored = t0.elapsed();
        let o = Out::default();
        r.kernel.set_stdout(Box::new(o.clone()));
        assert_eq!(r.kernel.resume().unwrap(), 0);
        eprintln!(
            "{name}: snapshot {} KiB in {:.0} ms (resident {} MiB), restored in {:.0} ms; {}",
            bytes.len() >> 10,
            took.as_secs_f64() * 1e3,
            info.manifest.resident_bytes >> 20,
            restored.as_secs_f64() * 1e3,
            o.text().trim()
        );
    }
}

/// IPC and event state (area ipc): each guest holds its kind of state across
/// the snapshot, taken on every backend (and on SMP), restored on every one.
/// `want`: what it prints after `ready` (as on Linux), so a restored run that
/// matches an uninterrupted one is a run that worked.
fn ipc_round_trips(name: &str, want: &str) {
    let Some(elf) = program(name) else { return };
    let (_, out) = run_plain(&elf, backend("rsemu").unwrap(), 1);
    assert_eq!(out.split_once("ready\n").map(|t| t.1), Some(want), "{name}");
    for from in backends() {
        round_trip(name, from, 1, &backends());
    }
    round_trip(name, "kvm", 2, &["kvm", "rsemu"]);
    round_trip(name, "rsemu", 2, &["rsemu"]);
}

#[test]
fn event_descriptors_restore() {
    ipc_round_trips(
        "snap_events",
        "seen 0x1e eventfd 7 sem 3 oneshot 1 0 timer_not_early 1 signal 10 child 4\nagain 1 data 1\nnested 1 data 9 poll 0x1 drained 0 loop -1 1\ninotify -1 1\n",
    );
}

/// inotify instances keep their watches — by path, by a hidden name for a
/// file unlinked while open, by node for one whose watched name is gone —
/// their numbering, the events not read yet, a sleeping reader and an
/// edge-triggered poller's edge.
#[test]
fn inotify_instances_restore_with_their_watches_and_events() {
    ipc_round_trips(
        "inotify_snap",
        "queued 208 bytes, edge 1 then 0\n\
         before: 3/8000 1/40/c1/r 1/80/c1/r2 4/800 1/20/u 1/200/u 6/4 1/200/h2 (empty)\n\
         edge again 1 then 0\n\
         file: 1/20/f 1/2/f 2/2 1/8/f 2/8 (empty)\n\
         renamed: 1/20/r2 1/2/r2 4/2 1/8/r2 (empty)\n\
         unlinked: 1/2/u 5/2 1/8/u 5/8 5/400 5/8000 (empty)\n\
         other name: 1/20/h 1/2/h 6/2 1/8/h (empty)\n\
         oneshot: 1/20/o 1/2/o 7/2 7/8000 1/8/o 1/20/o 1/2/o 1/8/o (empty)\n\
         replaced: 1/100/new 1/20/new 1/2/new 1/8/new 1/40/c2/new 1/80/c2/f 2/4 2/400 2/8000 (empty)\n\
         numbers 8 2 4, gone -1\n\
         fdinfo 4\n\
         child 5\n",
    );
}

#[test]
fn unix_sockets_restore_with_descriptors_in_flight() {
    ipc_round_trips(
        "snap_unix",
        "dgram: 2 'd1' cred 1, 6 'dgram2'\n\
         seqpacket: 1 'm' trunc 1, 4 'msg2'\n\
         listener: 'hello listener', new connect 0 'again'\n\
         files: 0 'link', 0 'moved'\n\
         abstract: 9 'abs dgram' from 'snapb', then 'more'\n\
         child go: got 3 'fds' pipe 'piped' file 'file data' peer_is_parent 1; exit 0\n",
    );
}

#[test]
fn ptys_restore() {
    ipc_round_trips(
        "snap_pty",
        "raw: in 4 'abc' cr 1, out 4 lf_only 1, icanon 0 echo 0, 33x77, same name 1\n\
         cooked: 8 'partial' echo 9\n",
    );
}

#[test]
fn fifos_message_queues_and_sysv_ipc_restore() {
    ipc_round_trips(
        "snap_ipc",
        "reader: 'via fifo2'\nwaiter: semop 0, sees 'shared seg'\nfifo: 'fifo data'\n\
         mq: 'high' prio 5, 'low' prio 1\nmq: reopened by name 1\nmsg: 'one', 'two'\nsem: 0 5\n\
         shm: 'shared seg' 'from the waiter' 'far page' nattch 1 dest 1\n\
         shm: kept 'kept while detached', gone 1\n",
    );
}

/// The task-state chunk of a snapshot, if it has one.
fn task_state(snap: &[u8]) -> Option<nixvm::snapshot::image::TaskStateImage> {
    let mut r = nixvm::snapshot::container::Reader::new(snap).unwrap();
    while let Some(c) = r.next_chunk().unwrap() {
        if c.kind == nixvm::snapshot::kind::TASK_STATE {
            return Some(nixvm::snapshot::rec::from_slice(&c.data).unwrap());
        }
    }
    None
}

/// What `snap_futex` prints after `ready`, as on Linux.
const FUTEX_LINES: &str = "waitv: index 2 ok\n\
     waitv timed: -1 ETIMEDOUT waited=1\n\
     pi: lock 0 ok mine=1 unlock 0 word=0\n\
     pi shared: lock 0 ok mine=1 unlock 0 word=0\n\
     pi timed: -1 ETIMEDOUT waited=1\n\
     shared wait: 0 ok\n\
     requeued to shared: 0 ok\n\
     requeued to private: 0 ok\n\
     main: woke 1 stray 0 unlock 0 0 word 0; other process 0\n";

/// Futex waits of every kind (area futex) carry on across a snapshot: a
/// `futex_waitv` on private and shared words, PI lock waits (on a lock a
/// thread holds, on one another process holds through shared memory, one
/// timing out), a wait on a shared word, and waits requeued onto a shared
/// and onto a private word — each woken after the restore by a wake that
/// changes no word, so only a waiter back on its word hears it. On every
/// backend, serial and SMP.
#[test]
fn futex_waits_of_every_kind_restore() {
    let Some(elf) = program("snap_futex") else {
        return;
    };
    for (name, ncpus) in [("kvm", 1), ("kvm", 2), ("rsemu", 2)] {
        let Some(b) = backend(name) else { continue };
        let (code, out) = run_plain(&elf, b, ncpus);
        assert_eq!(
            (code, out.split_once("ready\n").map(|t| t.1)),
            (0, Some(FUTEX_LINES)),
            "{name} x{ncpus}"
        );
    }
    // The snapshot holds them parked, each on its words; and it says so in
    // a way an older nixvm refuses rather than restore them elsewhere.
    for name in backends() {
        let Some(b) = backend(name) else { continue };
        let (snap, _) = snapshot_at_ready(&elf, b, 1);
        let ts = task_state(&snap).expect("a task-state chunk");
        assert_eq!(ts.compat, 2, "{name}");
        let f: Vec<_> = ts.tasks.iter().filter_map(|t| t.futex.as_ref()).collect();
        let mut waitv: Vec<Vec<bool>> = f
            .iter()
            .filter(|f| !f.waitv.is_empty())
            .map(|f| f.waitv.iter().map(|w| w.shared).collect())
            .collect();
        waitv.sort();
        assert_eq!(waitv, [vec![false], vec![false, false, true]], "{name}");
        let mut pi: Vec<bool> = f
            .iter()
            .filter_map(|f| f.pi.as_ref())
            .map(|w| w.shared)
            .collect();
        pi.sort_unstable();
        assert_eq!(pi, [false, false, true], "{name}");
        let mut waits: Vec<(bool, bool)> = f
            .iter()
            .filter_map(|f| f.wait.as_ref().map(|(w, _)| (w.shared, f.requeued)))
            .collect();
        waits.sort_unstable();
        assert_eq!(waits, [(true, false), (true, true)], "{name}");
    }
    ipc_round_trips("snap_futex", FUTEX_LINES);
}

/// What `snap_notify` prints after `ready`, as on Linux.
const NOTIFY_LINES: &str = "A: valid=0 send=0\n\
     B: recv=0 nr_ok=1 arg=0x2222 distinct=1 send=0\n\
     C: extra=0\n\
     S2: recv=0 arg=0x3333 addfd_ok=1 send=0\n\
     ADDFD: 5 c2 hi\n\
     L3: recv=0 arg=0x4444 send=0\n\
     c1: a=111/0 b=-1/77 read=1 x usr1=1 exit=0\n\
     c2: ret_is_fd=1 write=5 exit=0\n\
     c3: ret=333 exit=0\n\
     hup=1 recv=ENOENT\n";

/// Seccomp user-notification listeners (area seccomp) carry on across a
/// snapshot with everything in flight on them: a notification a supervisor
/// received and hasn't answered (under `WAIT_KILLABLE_RECV`: a signal sent
/// after the restore still waits for the answer), one nobody received, a
/// call let through with `CONTINUE` that blocked (not notified again), a
/// supervisor blocked in `SECCOMP_IOCTL_NOTIF_RECV`, and a listener
/// descriptor in flight on a socket; `ADDFD` works on a restored listener,
/// and it hangs up once its filter's tasks are gone. On every backend,
/// serial and SMP.
#[test]
fn seccomp_user_notification_listeners_restore() {
    let Some(elf) = program("snap_notify") else {
        return;
    };
    for (name, ncpus) in [("kvm", 1), ("kvm", 2), ("rsemu", 2)] {
        let Some(b) = backend(name) else { continue };
        let (code, out) = run_plain(&elf, b, ncpus);
        assert_eq!(
            (code, out.split_once("ready\n").map(|t| t.1)),
            (0, Some(NOTIFY_LINES)),
            "{name} x{ncpus}"
        );
    }
    // The snapshot holds the three listeners and what's queued on them, at
    // a level an older nixvm (which would drop them) refuses.
    for name in backends() {
        let Some(b) = backend(name) else { continue };
        let (snap, _) = snapshot_at_ready(&elf, b, 1);
        let ts = task_state(&snap).expect("a task-state chunk");
        assert_eq!(ts.compat, 2, "{name}");
        assert!(ts.seccomp_listeners.iter().all(|l| !l.detached), "{name}");
        let mut queues: Vec<Vec<u32>> = ts
            .seccomp_listeners
            .iter()
            .map(|l| l.notifs.iter().map(|n| n.state).collect())
            .collect();
        queues.sort();
        // (Received and not answered, then not received.)
        assert_eq!(queues, [vec![], vec![], vec![1, 0]], "{name}");
        let named = ts.seccomp_filters.iter().filter_map(|f| f.listener);
        assert_eq!(named.count(), 3, "{name}");
        let sec: Vec<_> = ts.tasks.iter().filter_map(|t| t.seccomp.as_ref()).collect();
        assert_eq!(sec.iter().filter(|s| s.continued).count(), 1, "{name}");
        let mut waits: Vec<bool> = sec
            .iter()
            .filter_map(|s| s.wait.as_ref())
            .map(|w| w.killable_now)
            .collect();
        waits.sort_unstable();
        assert_eq!(waits, [false, true], "{name}");
    }
    ipc_round_trips("snap_notify", NOTIFY_LINES);
}

/// What `snap_sound` prints after `ready`.
const SOUND_LINES: &str = "tone: state 1 hw 96000 appl 96000, start moved 0, went back 0, in time 1\n\
     timer: 40 ticks, in order 1\n\
     mixer: events 1 4 3, playback 100/50, capture switch 0/1 volume 30/80\n\
     waiter: event 2\n\
     capture: state 2 avail_min 320, proc 1\n\
     capture: 3200 frames, quiet 1, in time 1\n\
     streams: busy 2, free again 1\n";

/// Someone listening to a sound card: every frame it plays, until told to
/// stop.
struct Listener {
    stop: Arc<std::sync::atomic::AtomicBool>,
    heard: std::thread::JoinHandle<Vec<[i16; 2]>>,
}

impl Listener {
    fn on(card: &nixvm::kernel::sound::Sound) -> Self {
        let out = card.audio_out();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let heard = std::thread::spawn(move || {
            let mut got = Vec::new();
            let mut buf = vec![0u8; 1 << 16];
            let mut last = false;
            // (Once more after the stop, for what played up to it.)
            while !last {
                last = stopped.load(std::sync::atomic::Ordering::Relaxed);
                if let Some(f) = out.format() {
                    assert_eq!((f.rate, f.channels), (48000, 2), "the tone's format");
                    loop {
                        let n = out.read(&mut buf);
                        got.extend(buf[..n].as_chunks::<4>().0.iter().map(|f| {
                            [
                                i16::from_le_bytes([f[0], f[1]]),
                                i16::from_le_bytes([f[2], f[3]]),
                            ]
                        }));
                        if n < buf.len() {
                            break;
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            got
        });
        Self { stop, heard }
    }

    /// Stop listening: what played, silence aside.
    fn heard(self) -> Vec<[i16; 2]> {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut frames = self.heard.join().expect("the listener");
        frames.retain(|f| *f != [0, 0]);
        frames
    }
}

/// Check `heard` is `snap_sound`'s tone, every frame once and in order,
/// the right channel at the half volume the mixer was left at.
fn assert_tone(heard: &[[i16; 2]], what: &str) {
    let want = |i: i32| {
        let l = ((i % 1000) - 500) * 50 + 1;
        let r = ((i % 500) - 250) * 100 + 2;
        [l as i16, (r * 50 / 100) as i16]
    };
    if let Some(i) = (0..heard.len().min(96000)).find(|&i| heard[i] != want(i as i32)) {
        panic!(
            "{what}: frame {i} is {:?}, not {:?} (the frame before: {:?})",
            heard[i],
            want(i as i32),
            i.checked_sub(1).map(|p| heard[p])
        );
    }
    assert_eq!(heard.len(), 96000, "{what}: frames heard");
}

/// Run `m`, a machine about to run `snap_sound`, to the end with a sound
/// card: it prints what it should and plays its tone.
fn sound_plain(m: Boot, what: &str) {
    let card = nixvm::kernel::sound::Sound::new();
    m.kernel.attach_sound(&card).unwrap();
    let ears = Listener::on(&card);
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = m;
    let code = kernel.run(vcpu, mem).unwrap();
    let text = out.text();
    assert_eq!(
        (code, text.split_once("ready\n").map(|t| t.1)),
        (0, Some(SOUND_LINES)),
        "{what}: {text}"
    );
    assert_tone(&ears.heard(), what);
}

/// Give `m`, a machine about to run `snap_sound`, a sound card, and
/// snapshot it at its `ready`: the snapshot, and what played before it
/// (heard until the guest is ready; what plays from then on stays in the
/// card, and so in the snapshot).
fn sound_snapshot(m: Boot, what: &str) -> (Vec<u8>, Vec<[i16; 2]>) {
    let card = nixvm::kernel::sound::Sound::new();
    m.kernel.attach_sound(&card).unwrap();
    let ears = Listener::on(&card);
    let mut before = Vec::new();
    let (snap, text) = snapshot_boot_at_ready_after(m, SnapshotOptions::default(), || {
        before = ears.heard();
    });
    assert!(text.ends_with("ready\n"), "{what}: {text}");
    assert!(
        (4800..48000).contains(&before.len()),
        "{what}: {} frames played before the snapshot",
        before.len()
    );
    // The card's own chunk, which an older nixvm refuses: both streams
    // set up, the playback one running, the mixer, the open files.
    let mut r = nixvm::snapshot::container::Reader::new(&snap[..]).unwrap();
    let mut image = None;
    while let Some(c) = r.next_chunk().unwrap() {
        if c.kind == nixvm::snapshot::kind::SOUND {
            assert!(c.critical && image.is_none(), "{what}");
            let i: nixvm::snapshot::image::SoundImage =
                nixvm::snapshot::rec::from_slice(&c.data).unwrap();
            image = Some(i);
        }
    }
    let image = image.expect("a sound chunk");
    let states: Vec<u32> = image.streams.iter().map(|s| s.state).collect();
    assert_eq!(states, [3, 2], "{what}: running, prepared");
    assert_eq!(image.volume, [100, 50, 30, 80], "{what}");
    assert_eq!(image.on, [true, true, false, true], "{what}");
    assert_eq!(
        (image.pcms.len(), image.ctls.len(), image.timers.len()),
        (2, 2, 1),
        "{what}: the open files, each once"
    );
    let unread: usize = image.ctls.iter().map(|c| c.events.len()).sum();
    assert_eq!(unread, 3, "{what}");
    (snap, before)
}

/// Restore `snap` (of [`sound_snapshot`]) as `opts` says and run it to the
/// end: it prints what an uninterrupted run does, and what played `before`
/// the snapshot and plays on the restored card is the tone.
fn sound_restored(snap: &[u8], before: &[[i16; 2]], opts: RestoreOptions, what: &str) {
    let mut r = Kernel::restore(snap, opts).expect("restore");
    let card = r.kernel.sound().expect("the restored card").clone();
    let ears = Listener::on(&card);
    let out = Out::default();
    r.kernel.set_stdout(Box::new(out.clone()));
    r.kernel.set_stderr(Box::new(out.clone()));
    r.kernel.set_stdin(Box::new(std::io::empty()));
    let code = r.kernel.resume().expect("resume");
    assert_eq!((code, out.text().as_str()), (0, SOUND_LINES), "{what}");
    let mut heard = before.to_vec();
    heard.extend(ears.heard());
    assert_tone(&heard, what);
}

/// The sound card (area sound) carries on across a snapshot: a mapped
/// playback stream that is running (what plays before the snapshot and
/// after the restore is the tone, no frame lost, repeated or late), its
/// period timer, a prepared capture stream, the mixer, control events
/// queued and waited for — taken on every backend (and on SMP), restored
/// on every one.
#[test]
fn a_sound_card_in_use_restores() {
    let Some(elf) = program("snap_sound") else {
        return;
    };
    sound_plain(boot(&elf, backend("rsemu").unwrap(), 1), "uninterrupted");
    let trip = |from: &'static str, ncpus: usize, to: &[&'static str]| {
        let Some(b) = backend(from) else { return };
        let (snap, before) = sound_snapshot(boot(&elf, b, ncpus), from);
        for target in to {
            let Some((opts, forced)) = restore_opts(&snap, from, target) else {
                continue;
            };
            let what = format!("snap_sound: {from} x{ncpus} -> {target}");
            sound_restored(&snap, &before, opts, &what);
            eprintln!("{what}: ok{forced}");
        }
    };
    for from in backends() {
        trip(from, 1, &backends());
    }
    trip("kvm", 2, &["kvm", "rsemu"]);
    trip("rsemu", 2, &["rsemu"]);
}

/// A machine whose futex waits an older nixvm restores rightly (plain
/// `FUTEX_WAIT`s on private words) is still written as it reads them.
#[test]
fn plain_futex_waits_stay_readable_by_older_readers() {
    let Some(elf) = program("snap_block") else {
        return;
    };
    let Some(b) = backend("rsemu") else { return };
    let (snap, _) = snapshot_at_ready(&elf, b, 1);
    if let Some(ts) = task_state(&snap) {
        assert_eq!(ts.compat, 1);
        assert!(ts.tasks.iter().all(|t| t.futex.is_none()));
    }
}

/// Stopping a machine for a snapshot over and over, and letting it carry on,
/// changes nothing it can see: blocked reads, futex waits, sleeps, polls, an
/// SA_RESTART read and a sleep a handler interrupts all end as without.
#[test]
fn quiescing_over_and_over_changes_nothing() {
    let Some(elf) = program("snap_block") else {
        return;
    };
    for (name, ncpus) in [("kvm", 1), ("rsemu", 1), ("kvm", 2), ("rsemu", 2)] {
        let Some(b) = backend(name) else { continue };
        let (code, want) = run_plain(&elf, b, ncpus);
        assert_eq!(code, 0, "{want}");
        for line in [
            "read: n=4 data",
            "cond: woken",
            "sleep: r=0 enough=1",
            "poll: r=1 revents=1 early=1",
            "restart: n=5 later handled=1",
            "eintr: r=-1 EINTR rem_ok=1 handled=1",
        ] {
            assert!(want.contains(line), "{name}: no `{line}` in:\n{want}");
        }
        check_quiesces(&format!("{name} x{ncpus}"), &want, || {
            boot(&elf, backend(name).unwrap(), ncpus)
        });
    }
}

/// The `MACHINE` record of `snap`.
fn machine(snap: &[u8]) -> nixvm::snapshot::image::MachineImage {
    use nixvm::snapshot::{container, kind, rec};
    let mut r = container::Reader::new(snap).unwrap();
    while let Some(c) = r.next_chunk().unwrap() {
        if c.kind == kind::MACHINE {
            return rec::from_slice(&c.data).unwrap();
        }
    }
    panic!("a snapshot without a machine record");
}

/// Pump a machine driven a step at a time ([`Kernel::pump`]) until `done`
/// says so with its tasks parked (`None`) or PID 1 exits (its code).
fn pump_until(kernel: &Kernel, done: impl Fn() -> bool) -> Option<i32> {
    let start = Instant::now();
    loop {
        if let Pumped::Exited(code) = kernel.pump().expect("pump") {
            return Some(code);
        }
        if done() {
            return None;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "the machine got nowhere"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Wait for `out` to hold `want` and no more (the guest's output reaches
/// it from a thread of its own).
fn wait_text(out: &Out, want: &str, what: &str) {
    let start = Instant::now();
    while out.text() != want {
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "{what}: wanted {want:?}, got {:?}",
            out.text()
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// What `snap_term` prints after its `ready`, typed `typed ahead`, `and
/// more` and `last line` and then the end of input.
const TERM_LINES: &str = "line: typed ahead\nline: and more\nline: last line\neof\n\
     size: 132 x 43 (1056 x 688)\nmodes: echo 0 icanon 0 isig 1 vmin 1\n\
     tty: reopened 1, 132 x 43\n";

/// Where [`TERM_LINES`] is at the second of [`term_snapshots`]'.
const TERM_READ: &str = "line: typed ahead\nline: and more\n";

/// Run `snap_term` (in `m`) at an interactive terminal to its end, typing
/// at it, with two snapshots on the way, both taken between two pumps:
/// one with input typed that nothing has read (the program sleeps), one
/// with the program waiting in its read, a line and the end of input
/// having come since.
fn term_snapshots(m: Boot, what: &str) -> (Vec<u8>, Vec<u8>) {
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = m;
    kernel.set_interactive(true);
    kernel.boot(vcpu, mem);
    kernel.feed_stdin(b"hello\n");
    // It reads that, says `ready` and sleeps: parked, it goes no further
    // before the next pump.
    assert_eq!(kernel.pump().unwrap(), Pumped::Blocked, "{what}");
    wait_text(&out, "ready\n", what);
    assert!(!kernel.awaiting_input(), "{what}");
    kernel.feed_stdin(b"typed ahead\nand more\n");
    let mut typed_ahead = Vec::new();
    kernel
        .snapshot(&mut typed_ahead, &SnapshotOptions::default())
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    let m = machine(&typed_ahead);
    assert_eq!(m.stdin_unread.0, b"typed ahead\nand more\n", "{what}");
    assert!(!m.stdin_closed, "{what}");

    // It reads both lines and waits for more.
    assert_eq!(pump_until(&kernel, || kernel.awaiting_input()), None);
    wait_text(&out, &format!("ready\n{TERM_READ}"), what);
    kernel.feed_stdin(b"last line\n");
    kernel.close_stdin();
    let mut reading = Vec::new();
    kernel
        .snapshot(&mut reading, &SnapshotOptions::default())
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    let m = machine(&reading);
    assert_eq!(m.stdin_unread.0, b"last line\n", "{what}");
    assert!(m.stdin_closed, "{what}");

    // Left alone, it ends as it does at a terminal on Linux.
    assert_eq!(pump_until(&kernel, || false), Some(0), "{}", out.text());
    assert_eq!(out.text(), format!("ready\n{TERM_LINES}"), "{what}");
    (typed_ahead, reading)
}

/// Restore one of [`term_snapshots`]' at an interactive terminal again and
/// pump it to its end, typing `then` once it waits for input (a snapshot
/// that holds the end of input never does).
fn term_restored(snap: &[u8], opts: RestoreOptions, then: Option<&[u8]>, what: &str) -> String {
    let mut r = Kernel::restore(snap, opts).unwrap_or_else(|e| panic!("{what}: {e}"));
    r.kernel
        .set_notice_sink(nixvm::kernel::notice::stderr_sink());
    let out = Out::default();
    r.kernel.set_stdout(Box::new(out.clone()));
    r.kernel.set_stderr(Box::new(out.clone()));
    r.kernel.set_interactive(true);
    r.kernel.boot_restored();
    let kernel = &mut r.kernel;
    if let Some(typed) = then {
        assert_eq!(pump_until(kernel, || kernel.awaiting_input()), None);
        wait_text(&out, TERM_READ, what);
        kernel.feed_stdin(typed);
        kernel.close_stdin();
    }
    assert_eq!(pump_until(kernel, || false), Some(0), "{what}");
    out.text()
}

/// Restore one of [`term_snapshots`]' as a machine that reads the host's
/// standard input, `stdin`, and run it to its end: what was typed and not
/// read comes first.
fn term_restored_on_stdin(snap: &[u8], opts: RestoreOptions, stdin: &[u8], what: &str) -> String {
    let mut r = Kernel::restore(snap, opts).unwrap_or_else(|e| panic!("{what}: {e}"));
    let out = Out::default();
    r.kernel.set_stdout(Box::new(out.clone()));
    r.kernel.set_stderr(Box::new(out.clone()));
    r.kernel
        .set_stdin(Box::new(std::io::Cursor::new(stdin.to_vec())));
    assert_eq!(r.kernel.resume().expect("resume"), 0, "{what}");
    out.text()
}

/// Every way [`term_snapshots`]' two snapshots are carried on, with
/// `opts` making the options of each restore.
fn term_round_trips(
    (typed_ahead, reading): &(Vec<u8>, Vec<u8>),
    opts: impl Fn(&[u8]) -> RestoreOptions,
    what: &str,
) {
    // Input typed and not read is read first, then what is typed next.
    let got = term_restored(typed_ahead, opts(typed_ahead), Some(b"last line\n"), what);
    assert_eq!(got, TERM_LINES, "{what}: typed ahead");
    // A read that waited is made again, and finds the line and the end
    // of input that came while it did.
    let got = term_restored(reading, opts(reading), None, what);
    assert_eq!(got, &TERM_LINES[TERM_READ.len()..], "{what}: reading");
    // Restored by an embedder that gives the guest a standard input of
    // its own: the same bytes in the same order. (The terminal, which the
    // program still holds open, isn't its session's any more.)
    let no_tty = TERM_LINES.replace("tty: reopened 1, 132 x 43", "tty: reopened 0");
    let got = term_restored_on_stdin(typed_ahead, opts(typed_ahead), b"last line\n", what);
    assert_eq!(got, no_tty, "{what}: typed ahead, on stdin");
    let got = term_restored_on_stdin(reading, opts(reading), b"", what);
    assert_eq!(got, &no_tty[TERM_READ.len()..], "{what}: reading, on stdin");
}

/// A machine at an interactive terminal (the browser's: `Kernel::pump`,
/// `Kernel::feed_stdin`) is snapshotted between two pumps, with input
/// typed ahead or with a read waiting on the terminal, and carries on
/// after a restore on every backend: it reads what was typed, in order,
/// then what is typed next; its terminal has the size and the modes it
/// gave it. The same snapshots restore as machines on a host standard
/// input too (docs/snapshot.md § 6, devices).
#[test]
fn an_interactive_terminal_restores_with_its_typed_input() {
    let Some(elf) = program("snap_term") else {
        return;
    };
    for from in backends() {
        let Some(b) = backend(from) else { continue };
        let snaps = term_snapshots(boot(&elf, b, 1), from);
        for target in backends() {
            if backend(target).is_none() {
                continue;
            }
            let what = format!("snap_term: {from} -> {target}");
            let opts = |snap: &[u8]| restore_opts(snap, from, target).unwrap().0;
            term_round_trips(&snaps, opts, &what);
            eprintln!("{what}: ok");
        }
    }
}

/// What snapshots don't cover is refused by name, before anything is
/// written, and the machine carries on.
#[test]
fn unsupported_state_is_refused_and_the_run_goes_on() {
    let Some(elf) = program("snap_refuse") else {
        return;
    };
    // A guest with a thread parked on a futex word of a shared page nothing
    // maps any more. Driven a step at a time, it isn't running between two
    // pumps, so `snapshot` is asked of it directly: refused naming that,
    // and the next pumps take the guest to its end.
    let Some(b) = backend("rsemu") else { return };
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot(&elf, b, 1);
    kernel.set_interactive(true);
    kernel.boot(vcpu, mem);
    assert_eq!(pump_until(&kernel, || out.text() == "ready\n"), None);
    let mut sink = Vec::new();
    let err = kernel
        .snapshot(&mut sink, &SnapshotOptions::default())
        .unwrap_err();
    assert!(
        matches!(&err, SnapshotError::Unsupported(m)
            if m.contains("a futex wait on shared memory no process maps any more")),
        "{err}"
    );
    assert!(sink.is_empty(), "nothing written");
    assert_eq!(pump_until(&kernel, || false), Some(3));
    assert_eq!(out.text(), "ready\nstill here 5\n");
    drop(kernel);

    // Running: the request (to stop, even) is refused naming it, and the
    // guest carries on to its end.
    for name in ["kvm", "rsemu"] {
        let Some(b) = backend(name) else { continue };
        let Boot {
            mut kernel,
            vcpu,
            mem,
            out,
            _backend,
        } = boot(&elf, b, 1);
        let handle = kernel.snapshot_handle();
        let snap = Out::default();
        let code = std::thread::scope(|s| {
            let run = s.spawn(|| kernel.run(vcpu, mem));
            wait_ready(&out);
            let err = handle
                .request(Box::new(snap.clone()), SnapshotOptions::default(), true)
                .unwrap_err();
            assert!(
                matches!(&err, SnapshotError::Unsupported(m)
                    if m.contains("a futex wait on shared memory no process maps any more")),
                "{name}: {err}"
            );
            run.join().unwrap().unwrap()
        });
        assert!(snap.0.lock().unwrap().is_empty(), "nothing written");
        assert_eq!((code, out.text()), (3, "ready\nstill here 5\n".to_string()));
        assert!(!kernel.stopped_for_snapshot());
    }
}

/// PID 1's exit takes a snapshot first: inspect it, pull a file out of it,
/// restore it (PID 1 exits again).
#[test]
fn a_snapshot_at_exit_holds_the_machine_as_it_ended() {
    let Some(elf) = program("snap_basic") else {
        return;
    };
    let Some(b) = backend("rsemu") else { return };
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot(&elf, b, 1);
    let snap = Out::default();
    kernel.snapshot_at_exit(Box::new(snap.clone()), SnapshotOptions::default());
    assert_eq!(kernel.run(vcpu, mem).unwrap(), 7);
    assert!(out.text().contains("heap sum"), "{}", out.text());
    kernel.snapshot_at_exit_result().unwrap().unwrap();
    let bytes = snap.0.lock().unwrap().clone();
    let info = nixvm::snapshot::info(&bytes[..]).unwrap();
    assert_eq!(info.manifest.exit_code, Some(7));
    let pid1 = info.manifest.tasks.iter().find(|t| t.pid == 1).unwrap();
    assert_eq!(pid1.cmdline, ["/prog"]);
    assert_eq!(pid1.cwd, "/");
    assert!(pid1.state.to_lowercase().contains("exit"), "{}", pid1.state);
    assert!(
        pid1.fds.iter().any(|(_, f)| f.starts_with("/tmp/data.txt")),
        "{:?}",
        pid1.fds
    );
    let file = nixvm::snapshot::extract_file(&bytes[..], "/tmp/data.txt")
        .unwrap()
        .unwrap();
    assert_eq!(file, b"hello tmpfs\nchild\nmore\n");
    let Some(b) = backend("rsemu") else { return };
    let (code, rest) = restore_and_run(&bytes, b);
    assert_eq!((code, rest.as_str()), (7, ""));
}

/// What the guest wrote before PID 1's exit is this run's to hand to the
/// host, however long the host takes over it: the snapshot of the exit
/// waits for it. One taken while the host was behind kept what was still
/// queued, and the restored machine wrote it a second time (which a host
/// with more to run than CPUs made of
/// `a_snapshot_at_exit_holds_the_machine_as_it_ended` now and then).
#[test]
fn a_snapshot_at_exit_waits_for_the_host_to_take_the_output() {
    /// A host that takes its time over the child's line, the last before
    /// the ones PID 1 writes as it exits: those are queued behind it.
    struct Slow(Out);
    impl Write for Slow {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            if b.windows(9).any(|w| w == b"child got") {
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
            self.0.write(b)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let Some(elf) = program("snap_basic") else {
        return;
    };
    let Some(b) = backend("rsemu") else { return };
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot(&elf, b, 1);
    kernel.set_stdout(Box::new(Slow(out.clone())));
    let snap = Out::default();
    kernel.snapshot_at_exit(Box::new(snap.clone()), SnapshotOptions::default());
    assert_eq!(kernel.run(vcpu, mem).unwrap(), 7);
    assert!(out.text().ends_with("pid 1 ppid 0\n"), "{}", out.text());
    kernel.snapshot_at_exit_result().unwrap().unwrap();
    let bytes = snap.0.lock().unwrap().clone();
    let Some(b) = backend("rsemu") else { return };
    let (code, rest) = restore_and_run(&bytes, b);
    assert_eq!((code, rest.as_str()), (7, ""));
}

/// A snapshot written to a file restores in another process: `nixvm
/// restore`, with that process's stdio.
#[cfg(feature = "cli")]
#[test]
fn a_snapshot_restores_in_another_process() {
    let Some(elf) = program("snap_basic") else {
        return;
    };
    let from = if backend("kvm").is_some() {
        "kvm"
    } else {
        "rsemu"
    };
    let Some(b) = backend(from) else { return };
    let (code, full) = run_plain(&elf, b, 1);
    let tail = full.split_once("ready\n").unwrap().1.to_string();
    let Some(b) = backend(from) else { return };
    let (snap, _) = snapshot_at_ready(&elf, b, 1);
    let file = Path::new(env!("CARGO_TARGET_TMPDIR")).join("snap_basic.nxs");
    std::fs::write(&file, &snap).unwrap();
    for args in [&["restore"][..], &["restore", "--interp"][..]] {
        let out = Command::new(env!("CARGO_BIN_EXE_nixvm"))
            .args(args)
            .arg(&file)
            .env("NIXVM_CPU", "baseline")
            .output()
            .unwrap();
        assert_eq!(
            (
                out.status.code(),
                String::from_utf8_lossy(&out.stdout).as_ref()
            ),
            (Some(code), tail.as_str()),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let info = Command::new(env!("CARGO_BIN_EXE_nixvm"))
        .args(["snapshot", "info"])
        .arg(&file)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&info.stdout);
    assert!(info.status.success(), "{text}");
    assert!(
        text.contains("pid 1") && text.contains("/tmp/data.txt"),
        "{text}"
    );
}

/// Sockets inside the machine carry on across a snapshot: a TCP server and
/// client mid-conversation, a connection waiting to be accepted that sent
/// and half-closed, IPv6, queued UDP datagrams with their sources, socket
/// options — on every backend, serial and SMP.
#[test]
fn sockets_restore_in_process_and_across_backends() {
    let Some(elf) = program("snap_net") else {
        return;
    };
    let (code, out) = run_plain(&elf, backend("rsemu").unwrap(), 1);
    assert_eq!(code, 0, "{out}");
    for line in [
        "s1 peek: 9 hellolate",
        "s1: hellolate",
        "c1: world",
        "c1 opts: nodelay=1 rcvbuf=131072",
        "c1 rcvtimeo: 7.250000",
        "l: reuseaddr=1 acceptconn=1 port=7777",
        "s2: peer is c2: 1",
        "s2: 7 pending",
        "s2 eof: 0",
        "c2: 3 bye",
        "s6: 3 six",
        "s6 again: -1 EAGAIN",
        "s6 nonblock: 1",
        "u1: 2 d1 from 7779",
        "u1: 3 dg2 from 7779",
        "u1: 0  from 7779",
        "u1: -1  from -11",
        "c3 connect: 0",
        "s3: 5 again",
    ] {
        assert!(out.contains(line), "no `{line}` in:\n{out}");
    }
    for from in backends() {
        round_trip("snap_net", from, 1, &backends());
    }
    round_trip("snap_net", "kvm", 2, &["kvm", "rsemu"]);
    round_trip("snap_net", "rsemu", 2, &["rsemu"]);
}

/// The test's egress: the guest's 203.0.113.7:443 is `port` on this host's
/// loopback.
#[derive(Debug)]
struct ToLocal(u16);

impl nixvm::kernel::egress::Egress for ToLocal {
    fn connect_tcp(
        &self,
        ip: [u8; 16],
        v6: bool,
        port: u16,
    ) -> std::io::Result<Box<dyn nixvm::kernel::egress::HostConn>> {
        assert!(!v6 && ip[..4] == [203, 0, 113, 7] && port == 443);
        let mut lo = [0u8; 16];
        lo[..4].copy_from_slice(&[127, 0, 0, 1]);
        nixvm::kernel::egress::HostEgress.connect_tcp(lo, false, self.0)
    }
    fn open_udp(&self) -> std::io::Result<Box<dyn nixvm::kernel::egress::HostDgram>> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

/// A listener on this host's loopback that greets each connection once it
/// said "hi", then holds it open until the listener is dropped.
fn greeter() -> (
    u16,
    std::thread::JoinHandle<()>,
    std::sync::mpsc::Sender<()>,
) {
    use std::io::Read;
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let (done, stop) = std::sync::mpsc::channel::<()>();
    let t = std::thread::spawn(move || {
        let (mut c, _) = l.accept().unwrap();
        let mut hi = [0u8; 2];
        c.read_exact(&mut hi).unwrap();
        assert_eq!(&hi, b"hi");
        c.write_all(b"greeting").unwrap();
        let _ = stop.recv();
    });
    (port, t, done)
}

/// A connection to the host can't move with the machine: restored, it's
/// reset — what had arrived reads first, then `POLLERR|POLLHUP` and
/// `ECONNRESET`, never a hang. A machine that had an embedder's backend
/// needs one to restore (or force), and in-VM sockets beside it carry on.
#[test]
fn a_host_connection_is_reset_on_restore() {
    let Some(elf) = program("snap_egress") else {
        return;
    };
    let want = "read: 8 greeting\npoll: 1 err=1 hup=1\nread again: -1 ECONNRESET\n\
                so_error: 0, poll: err=0 hup=1\nread at eof: 0 ok\n\
                write: -1 EPIPE\nloopback: 4 self\n";
    let mut cases: Vec<(&str, usize)> = backends().into_iter().map(|b| (b, 1)).collect();
    cases.extend([("kvm", 2), ("rsemu", 2)]);
    for (from, ncpus) in cases {
        let Some(b) = backend(from) else { continue };
        let (port, host, done) = greeter();
        let Boot {
            mut kernel,
            vcpu,
            mem,
            out,
            _backend,
        } = boot(&elf, b, ncpus);
        kernel.set_egress(Box::new(ToLocal(port)));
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
        drop(kernel);
        let _ = done.send(());
        host.join().unwrap();
        let snap = snap.0.lock().unwrap().clone();

        // The embedder's backend can't be made again: refused without one.
        let err = Kernel::restore(
            &snap[..],
            RestoreOptions::default().backend(backend(from).unwrap()),
        )
        .unwrap_err();
        assert!(
            matches!(&err, SnapshotError::Incompatible(m) if m.contains("network backend")),
            "{err}"
        );
        for target in backends() {
            let Some(b) = backend(target) else { continue };
            // Forced past the CPU check where it refuses (see `cpu_gap`).
            let opts = RestoreOptions::default()
                .backend(b)
                .force(needs_force(from, target))
                .egress(Box::new(ToLocal(1)));
            let (code, got) = restore_and_run_with(&snap, opts);
            assert_eq!(
                (code, got.as_str()),
                (0, want),
                "{from} x{ncpus} -> {target}"
            );
            eprintln!("snap_egress: {from} x{ncpus} -> {target}: ok");
        }
        // Forced without a backend: loopback only, the same reset.
        let opts = RestoreOptions::default()
            .backend(backend("rsemu").unwrap())
            .force(true);
        assert_eq!(restore_and_run_with(&snap, opts), (0, want.to_string()));
    }
}

/// The clocks carry on in another process too (`nixvm restore`), restored
/// after a wait.
#[cfg(feature = "cli")]
#[test]
fn clocks_carry_on_in_another_process() {
    let Some(elf) = program("snap_clock") else {
        return;
    };
    let from = if backend("kvm").is_some() {
        "kvm"
    } else {
        "rsemu"
    };
    let Some((code, tail)) = clock_baseline(&elf, from, 1) else {
        return;
    };
    let Some(b) = backend(from) else { return };
    let (snap, before) = snapshot_at_ready(&elf, b, 1);
    let rest = clock_rest(&before, &tail);
    let file = Path::new(env!("CARGO_TARGET_TMPDIR")).join("snap_clock.nxs");
    std::fs::write(&file, &snap).unwrap();
    std::thread::sleep(Duration::from_secs(3));
    for args in [&["restore"][..], &["restore", "--interp"][..]] {
        let out = Command::new(env!("CARGO_BIN_EXE_nixvm"))
            .args(args)
            .arg(&file)
            .env("NIXVM_CPU", "baseline")
            .output()
            .unwrap();
        assert_eq!(
            (
                out.status.code(),
                String::from_utf8_lossy(&out.stdout).as_ref()
            ),
            (Some(code), rest),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// What a run of `name` on `from` printed in full, checked to hold `lines`.
fn plain_has(name: &str, from: &str, lines: &[&str]) -> Option<String> {
    let elf = program(name)?;
    let b = backend(from)?;
    let (code, out) = run_plain(&elf, b, 1);
    assert_eq!(code, 0, "{name} on {from}:\n{out}");
    for line in lines {
        assert!(
            out.contains(line),
            "{name} on {from}: no `{line}` in:\n{out}"
        );
    }
    Some(out)
}

/// Capabilities dropped from each set, prctl settings, personality, umask,
/// nice, ioprio, a POSIX timer on CLOCK_MONOTONIC firing after the restore,
/// a SIGEV_NONE one, a POSIX timer on the process's CPU clock and
/// ITIMER_PROF expiring on CPU time used after it (the CPU time used before
/// carried over) — on every backend, serial and SMP. They travel in the
/// task-state chunk, which an older nixvm refuses rather than drop.
#[test]
fn timers_caps_and_prctl_restore_in_process_and_across_backends() {
    let Some(_) = plain_has(
        "snap_core",
        "rsemu",
        &[
            "monotonic timer: code=-2 value=77 id_ok=1 overrun=0",
            "sigev_none: interval=7 left_ok=1",
            "monotonic timer disarmed=1",
            "cpu timer fired=1 prof=1 cputime_ok=1",
            "caps: eff_raw=0 perm_raw=0 inh_chown=1 bset_time=0 bset_chown=1 keep=1",
            "prctl: slack=123456 reaper=1 thp=1 nnp=1 dumpable=0 pdeath=12 name=prog",
            "misc: personality=0x40000 umask=027 nice=5 ioprio=0x4004",
            "affinity: cpu0=1 count=1",
        ],
    ) else {
        return;
    };
    for from in backends() {
        round_trip("snap_core", from, 1, &backends());
    }
    round_trip("snap_core", "kvm", 2, &["kvm", "rsemu"]);
    round_trip("snap_core", "rsemu", 2, &["rsemu"]);

    // The state is in its own critical chunk.
    let elf = program("snap_core").unwrap();
    let (snap, _) = snapshot_at_ready(&elf, backend("rsemu").unwrap(), 2);
    let info = nixvm::snapshot::info(&snap[..]).unwrap();
    assert!(
        info.chunks
            .contains_key(&nixvm::snapshot::container::kind::TASK_STATE),
        "{:?}",
        info.chunks
    );

    // Pinned to CPU 1 of two, restored onto one: the mask is left with no
    // CPU online, so it may run anywhere again (as after a resize).
    let opts = RestoreOptions::default()
        .backend(backend("rsemu").unwrap())
        .ncpus(1);
    let (code, out) = restore_and_run_with(&snap, opts);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("affinity: cpu0=1 count=1\n"), "{out}");
    let (_, plain2) = run_plain(&elf, backend("rsemu").unwrap(), 2);
    assert!(plain2.contains("affinity: cpu0=0 count=1\n"), "{plain2}");

    // Under the embedder's time limits, what was used is recorded (and
    // counts as used once restored).
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot(&elf, backend("rsemu").unwrap(), 1);
    kernel.set_limits(nixvm::limits::Limits {
        cpu_time: Some(Duration::from_secs(3600)),
        wall_time: Some(Duration::from_secs(3600)),
        ..nixvm::limits::Limits::default()
    });
    let handle = kernel.snapshot_handle();
    let snap = Out::default();
    std::thread::scope(|s| {
        let run = s.spawn(|| kernel.run(vcpu, mem));
        wait_ready(&out);
        std::thread::sleep(Duration::from_millis(50));
        handle
            .request(Box::new(snap.clone()), SnapshotOptions::default(), true)
            .expect("snapshot");
        let _ = run.join().unwrap();
    });
    let bytes = snap.0.lock().unwrap().clone();
    let mut r = nixvm::snapshot::container::Reader::new(&bytes[..]).unwrap();
    let machine: nixvm::snapshot::image::MachineImage = loop {
        let c = r.next_chunk().unwrap().unwrap();
        if c.kind == nixvm::snapshot::kind::MACHINE {
            break nixvm::snapshot::rec::from_slice(&c.data).unwrap();
        }
    };
    let (cpu, wall) = machine.time_used;
    assert!(
        cpu > 0 && wall.is_some_and(|w| w >= 50_000_000),
        "{cpu} {wall:?}"
    );

    // Nothing of it: no such chunk.
    let elf = program("snap_basic").unwrap();
    let (snap, _) = snapshot_at_ready(&elf, backend("rsemu").unwrap(), 1);
    let info = nixvm::snapshot::info(&snap[..]).unwrap();
    assert!(
        !info
            .chunks
            .contains_key(&nixvm::snapshot::container::kind::TASK_STATE)
    );
}

/// Seccomp filters (stacked, inherited, saved verbatim) and strict mode are
/// still enforced after a restore, on every backend, serial and SMP.
#[test]
fn seccomp_is_enforced_after_a_restore() {
    let Some(_) = plain_has(
        "snap_seccomp",
        "rsemu",
        &[
            "parent: getppid=-1/11 getuid_ok=1 mode=2",
            "parent: Seccomp: 2",
            "parent: Seccomp_filters: 1",
            "child: getppid=-1/11 getuid=-1/22 getgid=0 mode=2",
            "child: Seccomp_filters: 2",
            "child exit=0",
            "strict: still here",
            "strict child: signaled=1 sig=9",
        ],
    ) else {
        return;
    };
    for from in backends() {
        round_trip("snap_seccomp", from, 1, &backends());
    }
    round_trip("snap_seccomp", "kvm", 2, &["kvm", "rsemu"]);
    round_trip("snap_seccomp", "rsemu", 2, &["rsemu"]);
}

/// A tracee in a syscall-entry stop, and one being single-stepped, restore
/// in their stop with the tracer able to carry on: change the call's result
/// at its exit stop, step on, let it go — on every backend, serial and SMP.
#[test]
fn a_ptrace_stop_restores_and_the_tracer_carries_on() {
    let Some(_) = plain_has(
        "snap_ptrace",
        "rsemu",
        &[
            "stopped: sig=19",
            "entry stop: rax=-38",
            "exit stop: sysgood=1 result_is_pid=1",
            "tracee exit=10",
        ],
    ) else {
        return;
    };
    for name in ["snap_ptrace", "snap_ptrace_step"] {
        // The snapshot holds the tracee in its stop.
        let elf = program(name).unwrap();
        let (snap, _) = snapshot_at_ready(&elf, backend("rsemu").unwrap(), 1);
        let info = nixvm::snapshot::info(&snap[..]).unwrap();
        assert!(
            info.manifest.tasks.iter().any(|t| t.state == "traced"),
            "{name}: {:?}",
            info.manifest.tasks
        );
        for from in backends() {
            round_trip(name, from, 1, &backends());
        }
        round_trip(name, "kvm", 2, &["kvm", "rsemu"]);
        round_trip(name, "rsemu", 2, &["rsemu"]);
    }
}

/// A single step armed but not yet trapped: the tracee was stepped out of
/// a `nanosleep`'s entry stop and is asleep in it when the snapshot is
/// taken. Restored, the sleep carries on and the step traps as the call
/// returns, as on Linux — every backend, serial and SMP.
#[test]
fn an_armed_single_step_traps_after_a_restore() {
    let Some(elf) = program("snap_ptrace_armed") else {
        return;
    };
    let (snap, _) = snapshot_at_ready(&elf, backend("rsemu").unwrap(), 1);
    let info = nixvm::snapshot::info(&snap[..]).unwrap();
    assert!(
        info.manifest
            .tasks
            .iter()
            .any(|t| t.pid != 1 && t.state.to_lowercase().contains("nanosleep")),
        "{:?}",
        info.manifest.tasks
    );
    let (_, plain) = run_plain(&elf, backend("rsemu").unwrap(), 1);
    assert!(
        plain.contains(
            "step trap: stopped=1 sig=5 ret=0 same_rip=1 slept_enough=1
"
        ),
        "{plain}"
    );
    for from in backends() {
        round_trip("snap_ptrace_armed", from, 1, &backends());
    }
    round_trip("snap_ptrace_armed", "kvm", 2, &["kvm", "rsemu"]);
    round_trip("snap_ptrace_armed", "rsemu", 2, &["rsemu"]);
}

/// A watchpoint a debugger set in the debug registers before the snapshot
/// traps the tracee's write after restore, including across CPU backends.
#[test]
fn debug_registers_restore() {
    let Some(_) = plain_has(
        "snap_hwbp",
        "rsemu",
        &[
            "watch set: 0 0",
            "watch: stop sig=5 dr6_b0=1 watched=5",
            "tracee exit=10",
        ],
    ) else {
        return;
    };
    for from in ["kvm", "rsemu"] {
        round_trip("snap_hwbp", from, 1, &["kvm", "rsemu"]);
    }
    round_trip("snap_hwbp", "kvm", 2, &["kvm", "rsemu"]);
}

/// What `snap_binds` prints after `ready`.
const BINDS_LINES: &str = "after: write EROFS create EROFS unlink EROFS truncate EROFS rename EROFS \
     rename-over EROFS link EPERM chmod EROFS, free ok, reads 'kept'\n\
     plain: 'rewritten'\n\
     ro: mapped 1 read 1 note 1 other 6 missing ENOENT write EROFS\n\
     after: widget chr 1 240:7 ino 9001, box dir 1 ino 9002, g0 chr 1 241:3 ino 9003, \
     listed 2 1, null 1\n\
     shm: 'written through the mapping' 'in the devtmpfs's shm'\n";

/// Host directories as an embedder sets them up, and a devtmpfs with device
/// nodes of its own (docs/snapshot.md § 6, filesystems), across a snapshot:
/// a writable bind with protected paths is restored with them protected
/// (and recorded as a kind an older nixvm refuses, rather than leave them
/// writable), a read-only bind declared unchanging reads the same, and the
/// devtmpfs has its added nodes and what was in its `shm` — on every
/// backend.
#[test]
fn protected_binds_unchanging_binds_and_added_device_nodes_restore() {
    use nixvm::fs::Passthrough;
    use nixvm::snapshot::{container, image, kind, rec};
    let Some(elf) = program("snap_binds") else {
        return;
    };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("snapshot_binds")
        .join(std::process::id().to_string());
    let _ = std::fs::remove_dir_all(&dir);
    let (work, ro) = (dir.join("work"), dir.join("ro"));
    std::fs::create_dir_all(work.join("keep")).unwrap();
    std::fs::create_dir_all(work.join("sub")).unwrap();
    std::fs::create_dir_all(&ro).unwrap();
    std::fs::write(work.join("keep/a.txt"), b"kept\n").unwrap();
    std::fs::write(work.join("sub/locked.txt"), b"locked\n").unwrap();
    std::fs::write(work.join("plain.txt"), b"plain\n").unwrap();
    let lib: Vec<u8> = (0..300_000u32).map(|i| (i * 13 % 251) as u8).collect();
    std::fs::write(ro.join("lib.bin"), &lib).unwrap();
    std::fs::write(ro.join("note.txt"), b"a note\n").unwrap();
    std::fs::write(ro.join("other.txt"), b"other\n").unwrap();
    // (glibc's `makedev`, for these small numbers.)
    let dev = |major: u64, minor: u64| (major << 8) | minor;
    let boot_it = |b: Box<dyn Backend>, ncpus: usize| {
        boot_full(
            &elf,
            b,
            Resources::new(ncpus, 256 << 20),
            &[],
            vec![
                (
                    "/work",
                    Box::new(Passthrough::new(&work).protect(["keep", "Sub/Locked.txt"]))
                        as Box<dyn MountFs>,
                ),
                (
                    "/ro",
                    Box::new(Passthrough::read_only(&ro).unchanging(|_, _| true)),
                ),
                (
                    "/gadgets",
                    Box::new(
                        DevFs::new()
                            .with_char_device("widget", dev(240, 7), 9001)
                            .with_dir("box", 9002)
                            .with_char_device("box/g0", dev(241, 3), 9003),
                    ),
                ),
            ],
        )
    };
    // Uninterrupted: the same lines before and after its `ready`.
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot_it(backend("rsemu").unwrap(), 1);
    assert_eq!(kernel.run(vcpu, mem).unwrap(), 0, "{}", out.text());
    let text = out.text();
    let (before, after) = text.split_once("ready\n").unwrap();
    assert_eq!(after, BINDS_LINES, "{text}");
    let said_before: Vec<&str> = before.lines().collect();
    let said_after: Vec<String> = [0, 3]
        .map(|l| after.lines().nth(l).unwrap().replacen("after", "before", 1))
        .to_vec();
    assert_eq!(said_before, said_after, "{text}");

    let trip = |from: &'static str, ncpus: usize, to: &[&'static str]| {
        let Some(b) = backend(from) else { return };
        let (snap, _) = snapshot_boot_at_ready(boot_it(b, ncpus));
        // How each is recorded.
        let mut r = container::Reader::new(&snap[..]).unwrap();
        let mut trees: Vec<image::FsTree> = Vec::new();
        let mut mounts = Vec::new();
        while let Some(c) = r.next_chunk().unwrap() {
            if c.kind == kind::FS_TREE {
                trees.push(rec::from_slice(&c.data).unwrap());
            } else if c.kind == kind::MACHINE {
                let m: image::MachineImage = rec::from_slice(&c.data).unwrap();
                mounts = m.mounts;
            }
        }
        let tree_at = |point: &str| {
            let fs = mounts.iter().find(|m| m.point == point).expect(point).fs;
            trees.iter().find(|t| t.index == fs).expect(point)
        };
        let work_tree = tree_at("/work");
        assert_eq!(work_tree.kind, "bind-protected", "{from}");
        assert_eq!(work_tree.protected, ["keep", "sub/locked.txt"], "{from}");
        assert!(!work_tree.read_only && !work_tree.host_id.is_empty());
        let ro_tree = tree_at("/ro");
        assert_eq!((ro_tree.kind.as_str(), ro_tree.read_only), ("bind", true));
        let gadgets = tree_at("/gadgets");
        assert_eq!(gadgets.kind, "devtmpfs-nodes", "{from}");
        let nodes: Vec<(&str, u64, Option<u64>)> = gadgets
            .dev_nodes
            .iter()
            .map(|n| (n.path.as_str(), n.inode, n.rdev))
            .collect();
        assert_eq!(
            nodes,
            [
                ("widget", 9001, Some(dev(240, 7))),
                ("box", 9002, None),
                ("box/g0", 9003, Some(dev(241, 3)))
            ],
            "{from}"
        );
        // (The plain devtmpfs at /dev is recorded as every nixvm reads it.)
        assert_eq!(tree_at("/dev").kind, "devtmpfs");
        let info = nixvm::snapshot::info(&snap[..]).unwrap();
        let needs: Vec<(&str, &str)> = info
            .manifest
            .needs
            .iter()
            .map(|n| (n.point.as_str(), n.kind.as_str()))
            .collect();
        assert_eq!(needs, [("/work", "bind"), ("/ro", "bind")], "{from}");
        for target in to {
            let Some((opts, forced)) = restore_opts(&snap, from, target) else {
                continue;
            };
            let (code, got) = restore_and_run_with(&snap, opts);
            assert_eq!(
                (code, got.as_str()),
                (0, BINDS_LINES),
                "snap_binds: {from} x{ncpus} -> {target}"
            );
            // The protected files are as they were on the host, and the
            // file beside them was written by the restored machine.
            assert_eq!(std::fs::read(work.join("keep/a.txt")).unwrap(), b"kept\n");
            assert_eq!(
                std::fs::read(work.join("sub/locked.txt")).unwrap(),
                b"locked\n"
            );
            assert_eq!(
                std::fs::read(work.join("plain.txt")).unwrap(),
                b"rewritten\n"
            );
            std::fs::write(work.join("plain.txt"), b"plain\n").unwrap();
            eprintln!("snap_binds: {from} x{ncpus} -> {target}: ok{forced}");
        }
    };
    for from in backends() {
        trip(from, 1, &backends());
    }
    trip("kvm", 2, &["kvm", "rsemu"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "fstool")]
/// A scratch directory of this test's, made empty.
fn scratch_dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("snapshot_fs")
        .join(format!("{name}.{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[cfg(feature = "fstool")]
/// A squashfs image at `path` holding `files` (name, contents), made with
/// the host's `tar` and fstool.
fn make_squashfs(path: &Path, files: &[(&str, &[u8])]) {
    let src = path.with_extension("src");
    let _ = std::fs::remove_dir_all(&src);
    std::fs::create_dir_all(&src).unwrap();
    for (name, data) in files {
        std::fs::write(src.join(name), data).unwrap();
    }
    let tar = Command::new("tar")
        .arg("-C")
        .arg(&src)
        .args(["-cf", "-", "."])
        .output()
        .unwrap();
    assert!(tar.status.success());
    let _ = std::fs::remove_file(path);
    nixvm::fs::FsToolMount::write_squashfs(&tar.stdout, path).unwrap();
}

#[cfg(feature = "fstool")]
/// The filesystems `snap_fsref` reads in [`image_files_and_host_dirs_restore_by_reference`].
fn fsref_mounts(img: &Path, host: &Path) -> Vec<(&'static str, Box<dyn MountFs>)> {
    vec![
        (
            "/img",
            Box::new(nixvm::fs::FsToolMount::open_squashfs(img).unwrap()) as Box<dyn MountFs>,
        ),
        (
            "/ov",
            Box::new(nixvm::fs::Overlay::new(
                Box::new(nixvm::fs::FsToolMount::open_squashfs(img).unwrap()),
                Box::new(TmpFs::new()),
            )),
        ),
        ("/host", Box::new(nixvm::fs::Passthrough::read_only(host))),
    ]
}

#[cfg(feature = "fstool")]
const FSREF_ARGS: &[&str] = &["/img/a.txt", "/ov/b.bin", "/host/c.txt"];

/// Filesystems by reference (docs/snapshot.md § 6, filesystems): an image
/// file (squashfs) mounted alone and under an overlay, and a host
/// directory, are recorded by what they are and made again on restore, on
/// every backend, the guest reading the same through descriptors it held
/// and by path. `snapshot info` lists them as needs; a restore where the
/// image changed or the directory is another one is refused naming it
/// (unless forced); with digests recorded, `verify` checks images whole.
#[cfg(feature = "fstool")]
#[test]
fn image_files_and_host_dirs_restore_by_reference() {
    let Some(elf) = program("snap_fsref") else {
        return;
    };
    let dir = scratch_dir("fsref");
    let img = dir.join("root.sqfs");
    let big: Vec<u8> = (0..300_000u32).map(|i| (i * 7 % 251) as u8).collect();
    make_squashfs(
        &img,
        &[("a.txt", b"hello from the image\n"), ("b.bin", &big)],
    );
    let host = dir.join("host");
    std::fs::create_dir_all(&host).unwrap();
    std::fs::write(host.join("c.txt"), b"a host file\n").unwrap();
    let boot_it = |b: Box<dyn Backend>| {
        boot_full(
            &elf,
            b,
            Resources::new(1, 256 << 20),
            FSREF_ARGS,
            fsref_mounts(&img, &host),
        )
    };
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot_it(backend("rsemu").unwrap());
    assert_eq!(kernel.run(vcpu, mem).unwrap(), 0, "{}", out.text());
    let want = out.text().split_once("ready\n").unwrap().1.to_string();
    assert_eq!(want.matches("same").count(), 3, "{want}");

    for from in backends() {
        let Some(b) = backend(from) else { continue };
        let (snap, _) = snapshot_boot_at_ready(boot_it(b));
        let info = nixvm::snapshot::info(&snap[..]).unwrap();
        let needs: Vec<(&str, &str)> = info
            .manifest
            .needs
            .iter()
            .map(|n| (n.point.as_str(), n.kind.as_str()))
            .collect();
        assert_eq!(
            needs,
            [("/img", "image"), ("/ov", "image"), ("/host", "bind")],
            "{:?}",
            info.manifest.needs
        );
        assert!(info.manifest.needs[0].what.contains("root.sqfs"));
        for target in backends() {
            let Some((opts, _)) = restore_opts(&snap, from, target) else {
                continue;
            };
            let (code, got) = restore_and_run_with(&snap, opts);
            assert_eq!(
                (code, got.as_str()),
                (0, want.as_str()),
                "{from} -> {target}"
            );
            eprintln!("snap_fsref: {from} -> {target}: ok");
        }
    }

    // Taken with the images' digests: `verify` reads them whole; without,
    // it says there is nothing to check against.
    let take = |opts: SnapshotOptions| {
        snapshot_boot_at_ready_with(boot_it(backend("rsemu").unwrap()), opts).0
    };
    let plain = take(SnapshotOptions::default());
    let digested = take(SnapshotOptions::default().image_digests(true));
    let verified = |snap: &[u8]| {
        Kernel::restore(
            snap,
            RestoreOptions::default()
                .backend(backend("rsemu").unwrap())
                .verify(true),
        )
    };
    assert!(verified(&digested).is_ok());
    let err = verified(&plain).unwrap_err();
    assert!(err.to_string().contains("no digest"), "{err}");

    // The image rewritten (same contents, a new time): refused, naming it;
    // forced, it restores.
    std::thread::sleep(Duration::from_millis(20));
    make_squashfs(
        &img,
        &[("a.txt", b"hello from the image\n"), ("b.bin", &big)],
    );
    let refused = |snap: &[u8], what: &str| {
        let err = Kernel::restore(
            snap,
            RestoreOptions::default().backend(backend("rsemu").unwrap()),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            matches!(err, SnapshotError::Incompatible(_)) && msg.contains(what),
            "{msg}"
        );
        msg
    };
    let msg = refused(&plain, img.to_str().unwrap());
    assert!(msg.contains("changed"), "{msg}");
    let (code, got) = restore_and_run_with(
        &plain,
        RestoreOptions::default()
            .backend(backend("rsemu").unwrap())
            .force(true),
    );
    assert_eq!((code, got.as_str()), (0, want.as_str()));

    // Gone: refused, naming it.
    std::fs::remove_file(&img).unwrap();
    let msg = refused(&plain, img.to_str().unwrap());
    assert!(msg.contains("isn't here"), "{msg}");
    make_squashfs(
        &img,
        &[("a.txt", b"hello from the image\n"), ("b.bin", &big)],
    );

    // The host directory replaced by another at the same path: refused,
    // naming it.
    std::fs::rename(&host, dir.join("old-host")).unwrap();
    std::fs::create_dir_all(&host).unwrap();
    std::fs::write(host.join("c.txt"), b"a host file\n").unwrap();
    let msg = refused(&plain, host.to_str().unwrap());
    assert!(msg.contains("another one"), "{msg}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A file served over HTTP on loopback, with ranges and an `ETag` the test
/// can change: `(its URL, the ETag to serve)`.
#[cfg(feature = "fetch")]
fn serve_file(data: Vec<u8>) -> (String, Arc<Mutex<String>>) {
    use std::io::{BufRead, BufReader};
    let etag = Arc::new(Mutex::new("\"v1\"".to_string()));
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/data.bin", l.local_addr().unwrap());
    let tag = Arc::clone(&etag);
    std::thread::spawn(move || {
        for c in l.incoming() {
            let Ok(mut c) = c else { continue };
            let data = data.clone();
            let tag = tag.lock().unwrap().clone();
            std::thread::spawn(move || {
                let mut r = BufReader::new(c.try_clone().unwrap());
                let mut from = None;
                loop {
                    let mut line = String::new();
                    if r.read_line(&mut line).unwrap_or(0) == 0 {
                        return;
                    }
                    let line = line.trim_end();
                    if line.is_empty() {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        from = v.split('-').next().and_then(|n| n.parse::<usize>().ok());
                    }
                }
                let head = match from {
                    Some(f) => format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {f}-{}/{}\r\n\
                         Content-Length: {}\r\n",
                        data.len() - 1,
                        data.len(),
                        data.len() - f
                    ),
                    None => format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n", data.len()),
                };
                let body = &data[from.unwrap_or(0)..];
                let _ = write!(
                    c,
                    "{head}ETag: {tag}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n"
                );
                let _ = c.write_all(body);
            });
        }
    });
    (url, etag)
}

/// A file of a URL (`urlfs`) is recorded by its URL and validators and
/// opened again on restore; changed on the server (another `ETag`), the
/// restore is refused naming the URL, unless forced.
#[cfg(feature = "fetch")]
#[test]
fn url_files_restore_by_reference() {
    let Some(elf) = program("snap_fsref") else {
        return;
    };
    let data: Vec<u8> = (0..200_000u32).map(|i| (i * 13 % 241) as u8).collect();
    let (url, etag) = serve_file(data);
    let client = nixvm::fs::UrlClient::new().address_policy(|_| true);
    let boot_it = |b: Box<dyn Backend>| {
        let mut fs = nixvm::fs::UrlFs::new();
        fs.add("data.bin", client.open(&url).unwrap()).unwrap();
        boot_full(
            &elf,
            b,
            Resources::new(1, 256 << 20),
            &["/urls/data.bin"],
            vec![("/urls", Box::new(fs))],
        )
    };
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot_it(backend("rsemu").unwrap());
    assert_eq!(kernel.run(vcpu, mem).unwrap(), 0, "{}", out.text());
    let want = out.text().split_once("ready\n").unwrap().1.to_string();
    assert!(want.contains("200000") && want.contains("same"), "{want}");
    for from in ["kvm", "rsemu"] {
        let Some(b) = backend(from) else { continue };
        let (snap, _) = snapshot_boot_at_ready(boot_it(b));
        let info = nixvm::snapshot::info(&snap[..]).unwrap();
        assert_eq!(info.manifest.needs.len(), 1);
        assert!(
            info.manifest.needs[0].what.contains(&url),
            "{:?}",
            info.manifest.needs
        );
        assert!(info.manifest.needs[0].what.contains("\"v1\""));
        for target in ["kvm", "rsemu"] {
            let opts = |b| {
                RestoreOptions::default()
                    .backend(b)
                    .url_client(client.clone())
            };
            let Some(b) = backend(target) else { continue };
            // The interpreter's guest may have seen CPU features KVM's
            // baseline lacks: forced past that check only.
            let forced = match Kernel::restore(&snap[..], opts(b)) {
                Err(SnapshotError::Incompatible(m)) if m.contains("CPU features") => true,
                Err(e) => panic!("{from} -> {target}: {e}"),
                Ok(_) => false,
            };
            let opts = opts(backend(target).unwrap()).force(forced);
            let (code, got) = restore_and_run_with(&snap, opts);
            assert_eq!(
                (code, got.as_str()),
                (0, want.as_str()),
                "{from} -> {target}"
            );
            eprintln!("urlfs: {from} -> {target}: ok");
        }
        if from == "rsemu" {
            *etag.lock().unwrap() = "\"v2\"".into();
            let err = Kernel::restore(
                &snap[..],
                RestoreOptions::default()
                    .backend(backend("rsemu").unwrap())
                    .url_client(client.clone()),
            )
            .unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains(&url) && msg.contains("changed"), "{msg}");
            let (code, got) = restore_and_run_with(
                &snap,
                RestoreOptions::default()
                    .backend(backend("rsemu").unwrap())
                    .url_client(client.clone())
                    .force(true),
            );
            assert_eq!((code, got.as_str()), (0, want.as_str()));
            *etag.lock().unwrap() = "\"v1\"".into();
        }
    }
}

#[test]
fn cgroup_device_restrictions_and_program_descriptors_restore() {
    use nixvm::snapshot::{Compression, container, image, kind, rec};

    let Some(elf) = program("snap_devices") else {
        return;
    };
    for root_only in [true, false] {
        let boot = boot_full(
            &elf,
            backend("rsemu").unwrap(),
            Resources::new(1, 256 << 20),
            if root_only { &["root"] } else { &[] },
            vec![],
        );
        let (snap, before) = snapshot_boot_at_ready(boot);
        assert_eq!(before, "ready\n");
        let (code, text) = restore_and_run(&snap, backend("rsemu").unwrap());
        assert_eq!((code, text.as_str()), (0, "device policy preserved\n"));
        if !root_only {
            continue;
        }

        // Reframe intentionally inconsistent state with valid checksums.
        // Compatibility and completeness checks must hold even with force.
        for edit in ["omit namespace", "drop filter", "downgrade"] {
            let mut reader = container::Reader::new(&snap[..]).unwrap();
            let mut writer = container::Writer::new(Vec::new(), Compression::None).unwrap();
            let damaged = loop {
                let mut chunk = reader.next_chunk().unwrap().unwrap();
                if chunk.kind == kind::END {
                    break writer.finish(&chunk.data).unwrap();
                }
                if chunk.kind == kind::NAMESPACES {
                    assert!(chunk.critical);
                    let mut ns: image::NsImage = rec::from_slice(&chunk.data).unwrap();
                    assert_eq!(ns.compat, 2);
                    match edit {
                        "omit namespace" => continue,
                        "drop filter" => ns.cgroups.as_mut().unwrap().nodes[0].devices = None,
                        _ => ns.compat = 1,
                    }
                    chunk.data = rec::to_vec(&ns);
                }
                writer
                    .chunk(chunk.kind, chunk.critical, &chunk.data)
                    .unwrap();
            };
            let opts = RestoreOptions::default()
                .backend(backend("rsemu").unwrap())
                .force(true);
            let err = Kernel::restore(&damaged[..], opts).expect_err("accepted a broken policy");
            assert!(
                matches!(err, SnapshotError::Corrupt(ref s) if s.contains("cgroup device")),
                "{edit}: {err}"
            );
        }
    }
}

/// A process in new user, mount, UTS, network, IPC, PID, cgroup and time
/// namespaces, in a cgroup with limits, with mounts of its own (a tmpfs and
/// a bind mount of it, in its mount namespace): restored on every backend,
/// serial and SMP, it is still PID 1 of its namespace, root by its uid map,
/// named as it named itself, its clock offset, its mounts there, its socket
/// bound, its cgroup's `pids.max` holding it to as many processes.
#[test]
fn namespaces_and_cgroups_restore() {
    for from in backends() {
        round_trip("snap_ns", from, 1, &backends());
    }
    round_trip("snap_ns", "kvm", 2, &["kvm", "rsemu"]);
    round_trip("snap_ns", "rsemu", 2, &["rsemu"]);
}

/// The fixture: a snapshot written by nixvm 0.0.16 of `snap_tiny` asleep.
/// Every later nixvm must restore it (if this fails, a change broke reading
/// old snapshots: make it read them again rather than regenerate this).
const FIXTURE: &[u8] = include_bytes!("fixtures/snapshot-v1.nxs");

#[test]
fn the_v1_fixture_still_restores() {
    let info = nixvm::snapshot::info(FIXTURE).unwrap();
    assert_eq!(info.container_version, 1);
    assert_eq!(info.manifest.arch, "x86_64");
    assert!(info.manifest.writer.starts_with("nixvm "));
    for name in backends() {
        let Some(b) = backend(name) else { continue };
        // Made on the interpreter: forced past the CPU check (its clock
        // carries on from its reading, whatever this host's is).
        let mut r = Kernel::restore(FIXTURE, RestoreOptions::default().backend(b).force(true))
            .expect("restore the fixture");
        // It predates resizing: its CPUs and RAM are what it had, no room
        // for more.
        let res = r.kernel.resources().clone();
        assert_eq!(info.manifest.max_cpus, 0);
        assert_eq!(res.max_cpus(), info.manifest.ncpus as usize);
        assert_eq!(res.cpus(), info.manifest.ncpus as usize);
        assert_eq!(res.memory(), res.max_memory());
        let out = Out::default();
        r.kernel.set_stdout(Box::new(out.clone()));
        let code = r.kernel.resume().unwrap();
        assert_eq!((code, out.text().as_str()), (42, "resumed\n"), "on {name}");
    }
}

/// Make tests/fixtures/snapshot-v1.nxs (`cargo test --test snapshot -- --ignored
/// make_fixture`). Only ever for a new fixture: the existing one is what
/// guards compatibility.
#[test]
#[ignore = "writes the committed fixture"]
fn make_fixture() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let bin = dir.join("snap_tiny");
    let ok = Command::new("gcc")
        .args(["-nostdlib", "-static", "-O1", "-fno-stack-protector", "-o"])
        .arg(&bin)
        .arg("tests/guest/snap_tiny.c")
        .status()
        .unwrap();
    assert!(ok.success());
    let elf = std::fs::read(&bin).unwrap();
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot(&elf, backend("rsemu").unwrap(), 1);
    let handle = kernel.snapshot_handle();
    let snap = Out::default();
    std::thread::scope(|s| {
        let run = s.spawn(|| kernel.run(vcpu, mem));
        let t0 = Instant::now();
        while !out.text().contains("start\n") {
            assert!(t0.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(1));
        }
        handle
            .request(Box::new(snap.clone()), SnapshotOptions::default(), true)
            .unwrap();
        let _ = run.join();
    });
    std::fs::create_dir_all("tests/fixtures").unwrap();
    std::fs::write("tests/fixtures/snapshot-v1.nxs", &*snap.0.lock().unwrap()).unwrap();
}

/// `MountFs` is used through the trait above.
#[allow(dead_code)]
fn _uses(_: &dyn MountFs) {}

/// aarch64 and 32-bit ARM guests (area arm).
#[path = "snapshot_arm/mod.rs"]
mod arm;

/// A failure snapshot of a machine whose PID 1 dies of a fault (`what`:
/// the program) on `from` with `ncpus`: the run's exit code and the
/// snapshot.
fn fault_snapshot(elf: &[u8], from: &str, ncpus: usize, mem: u64) -> Option<(i32, Vec<u8>)> {
    let b = backend(from)?;
    let Boot {
        mut kernel,
        vcpu,
        mem: guest,
        out,
        _backend,
    } = boot_with(elf, b, Resources::new(ncpus, mem));
    let snap = Out::default();
    kernel.snapshot_on_failure(Box::new(snap.clone()), SnapshotOptions::default());
    let code = kernel.run(vcpu, guest).unwrap();
    assert!(out.text().starts_with("ready\n"), "{}", out.text());
    assert!(!out.text().contains("survived"), "{}", out.text());
    kernel
        .snapshot_at_exit_result()
        .expect("a snapshot")
        .expect("taken");
    let bytes = snap.0.lock().unwrap().clone();
    Some((code, bytes))
}

/// PID 1 dying of a fault leaves a failure snapshot: PID 1 on the faulting
/// instruction (as a core dump has it), the signal and the fault's address
/// in the manifest, its child and files there. Restored on any backend it
/// faults again, at the same instruction, and dies of the same signal.
#[test]
fn a_fault_that_kills_pid_1_leaves_a_failure_snapshot() {
    let Some(elf) = program("snap_fault") else {
        return;
    };
    let mut configs: Vec<(&str, usize)> = backends().into_iter().map(|b| (b, 1)).collect();
    configs.extend([("kvm", 2), ("rsemu", 2)]);
    for (from, ncpus) in configs {
        let Some((code, bytes)) = fault_snapshot(&elf, from, ncpus, 256 << 20) else {
            continue;
        };
        assert_eq!(code, 128 + 11, "{from} x{ncpus}");
        let info = nixvm::snapshot::info(&bytes[..]).unwrap();
        let m = &info.manifest;
        assert_eq!(m.reason, "signal 11", "{from} x{ncpus}");
        assert_eq!(m.fault_addr, Some(0x1234), "{from} x{ncpus}");
        let pc = m.fault_pc.expect("the faulting instruction");
        let rep = nixvm::snapshot::report::report(&bytes[..]).unwrap();
        let p1 = rep.processes.iter().find(|p| p.pid == 1).unwrap();
        assert_eq!(p1.exit.and_then(|e| e.signal), Some(11));
        assert!(rep.processes.iter().any(|p| p.ppid == 1), "the child");
        let file = nixvm::snapshot::extract_file(&bytes[..], "/tmp/fault.txt")
            .unwrap()
            .unwrap();
        assert_eq!(file, b"before the fault\n");
        // Restored, it runs the store again: the same fault, at the same
        // instruction (a failure snapshot of the restored run says so).
        for to in backends() {
            let Some((opts, how)) = restore_opts(&bytes, from, to) else {
                continue;
            };
            let mut r = Kernel::restore(&bytes[..], opts).expect("restore");
            let out = Out::default();
            r.kernel.set_stdout(Box::new(out.clone()));
            r.kernel.set_stderr(Box::new(out.clone()));
            r.kernel.set_stdin(Box::new(std::io::empty()));
            let again = Out::default();
            r.kernel
                .snapshot_on_failure(Box::new(again.clone()), SnapshotOptions::default());
            let code = r.kernel.resume().expect("resume");
            assert_eq!(code, 128 + 11, "{from} x{ncpus} -> {to}");
            assert!(!out.text().contains("survived"));
            r.kernel.snapshot_at_exit_result().unwrap().unwrap();
            let again = again.0.lock().unwrap().clone();
            let m2 = nixvm::snapshot::info(&again[..]).unwrap().manifest;
            assert_eq!(
                (m2.reason.as_str(), m2.fault_addr, m2.fault_pc),
                ("signal 11", Some(0x1234), Some(pc)),
                "{from} x{ncpus} -> {to}"
            );
            eprintln!("snap_fault: {from} x{ncpus} -> {to}: ok{how}");
        }
    }
}

/// PID 1's own out-of-memory kill is a failure snapshot too (`signal 9`,
/// at the page it wanted), and restored it runs out of memory again.
#[test]
fn pid_1_killed_for_memory_leaves_a_failure_snapshot() {
    let Some(elf) = program("snap_oom") else {
        return;
    };
    for from in backends() {
        let Some((code, bytes)) = fault_snapshot(&elf, from, 1, 64 << 20) else {
            continue;
        };
        assert_eq!(code, 128 + 9, "{from}");
        let m = nixvm::snapshot::info(&bytes[..]).unwrap().manifest;
        assert_eq!(m.reason, "signal 9", "{from}");
        assert!(m.fault_addr.is_some() && m.fault_pc.is_some(), "{from}");
        let Some((opts, how)) = restore_opts(&bytes, from, from) else {
            continue;
        };
        let (code, rest) = restore_and_run_with(&bytes, opts);
        assert_eq!(code, 128 + 9, "{from}: {rest}");
        assert!(!rest.contains("survived"));
        eprintln!("snap_oom: {from} -> {from}: ok{how}");
    }
}

/// A host stream that takes nothing until it's opened (a pipe nobody
/// reads yet).
type Gate = (Mutex<(bool, Vec<u8>)>, std::sync::Condvar);

#[derive(Clone, Default)]
struct Valve(Arc<Gate>);

impl Write for Valve {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let (m, cv) = &*self.0;
        let mut st = m.lock().unwrap();
        while !st.0 {
            st = cv.wait(st).unwrap();
        }
        st.1.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Valve {
    fn open(&self) {
        let (m, cv) = &*self.0;
        m.lock().unwrap().0 = true;
        cv.notify_all();
    }
    fn bytes(&self) -> Vec<u8> {
        self.0.0.lock().unwrap().1.clone()
    }
}

/// What `snap_out` writes, given what its nonblocking phase took.
fn snap_out_stream(took: usize, summary: &str) -> Vec<u8> {
    let mut v = b"start\n".to_vec();
    v.extend((0..took).map(|j| b'a' + (j / 1000 % 26) as u8));
    v.extend((0..100_000).map(|k| b'0' + (k % 10) as u8));
    v.extend_from_slice(summary.as_bytes());
    v
}

/// A guest writing to a host stdout nobody reads doesn't hold the machine:
/// its nonblocking writes get `EAGAIN` once the buffer is full (and `poll`
/// says so), its blocking one waits, and a snapshot is taken meanwhile.
/// Restored, what the host hadn't taken comes out first: the two runs'
/// output together is the program's, in order, each byte once.
#[test]
fn a_blocked_host_stdout_holds_neither_the_machine_nor_its_bytes() {
    let Some(elf) = program("snap_out") else {
        return;
    };
    let mut configs: Vec<(&str, usize)> = backends().into_iter().map(|b| (b, 1)).collect();
    configs.extend([("kvm", 2), ("rsemu", 2)]);
    for (from, ncpus) in configs {
        let Some(b) = backend(from) else { continue };
        let Boot {
            mut kernel,
            vcpu,
            mem,
            out: _,
            _backend,
        } = boot(&elf, b, ncpus);
        let valve = Valve::default();
        kernel.set_stdout(Box::new(valve.clone()));
        kernel.set_stderr(Box::new(valve.clone()));
        let handle = kernel.snapshot_handle();
        let snap = Out::default();
        std::thread::scope(|s| {
            let run = s.spawn(|| kernel.run(vcpu, mem));
            // Let it fill the buffer and block; the request is served all
            // the same (the scheduler isn't stuck in a host write).
            std::thread::sleep(Duration::from_millis(1500));
            let (tx, rx) = std::sync::mpsc::channel();
            let h = handle.clone();
            let sink = snap.clone();
            s.spawn(move || {
                let _ = tx.send(h.request(Box::new(sink), SnapshotOptions::default(), true));
            });
            let r = rx
                .recv_timeout(Duration::from_secs(60))
                .expect("the snapshot was taken with the host stdout blocked");
            r.expect("snapshot");
            let r = run.join().unwrap();
            assert!(matches!(r, Err(VcpuError::Stopped)), "{r:?}");
        });
        // What the host was taking as it stopped still goes out here; the
        // rest went with the snapshot.
        valve.open();
        drop(kernel);
        let mut before = valve.bytes();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(300) {
            std::thread::sleep(Duration::from_millis(20));
            let now = valve.bytes();
            if now != before {
                before = now;
            }
        }
        let bytes = snap.0.lock().unwrap().clone();
        for to in backends() {
            let Some((opts, how)) = restore_opts(&bytes, from, to) else {
                continue;
            };
            let (code, rest) = restore_and_run_with(&bytes, opts);
            assert_eq!(code, 0, "{from} x{ncpus} -> {to}");
            let summary = rest
                .rsplit_once('\n')
                .and_then(|(head, _)| head.rsplit_once('\n'))
                .map(|(_, line)| format!("\n{line}\n"))
                .unwrap_or_default();
            assert!(
                summary.contains("eagain 1 poll 0 nb 1; blocking: 100000"),
                "{from} x{ncpus} -> {to}: {summary}"
            );
            let took: usize = summary
                .split("took ")
                .nth(1)
                .and_then(|t| t.split(' ').next())
                .and_then(|t| t.parse().ok())
                .expect("took");
            assert!(took > 0 && took < 64 << 10, "{took}");
            let mut all = before.clone();
            all.extend_from_slice(rest.as_bytes());
            assert!(
                all == snap_out_stream(took, &summary),
                "{from} x{ncpus} -> {to}: {} bytes before, {} after",
                before.len(),
                rest.len()
            );
            eprintln!(
                "snap_out: {from} x{ncpus} -> {to}: ok{how} ({} bytes out before, {} after)",
                before.len(),
                rest.len()
            );
        }
    }
}

/// A socket call blocked with `SO_RCVTIMEO`/`SO_SNDTIMEO` keeps its time
/// left across a snapshot: it times out when it would have, on the
/// machine's clock.
#[test]
fn socket_timeouts_keep_their_time_left_across_a_snapshot() {
    ipc_round_trips(
        "snap_sotimeo",
        "recv: eagain 1 on time 1\nsend: eagain 1 on time 1\nvdso clock in step 1\n",
    );
}

/// Timers armed for an absolute wall-clock time keep it across a restore
/// (Linux keeps them on the wall clock): restored after it passed, they
/// fire at once; a relative one keeps its time left on the machine's
/// clock; a `TFD_TIMER_CANCEL_ON_SET` timerfd is cancelled, a restore being
/// a jump of the wall clock as a resume from suspend is.
#[test]
fn wall_clock_timers_fire_at_their_wall_time_after_a_restore() {
    let Some(elf) = program("snap_walltimer") else {
        return;
    };
    let Some(b) = backend("rsemu") else { return };
    let (_, plain) = run_plain(&elf, b, 1);
    assert_eq!(
        plain,
        "ready\nabs: at its wall time 1, early on the machine's clock 0\n\
         timerfd abs: at its wall time 1, early 0\nrel: on the machine's clock 1\n\
         cancel-on-set: EAGAIN EAGAIN, set again: EAGAIN\n"
    );
    let want = "abs: at its wall time 1, early on the machine's clock 1\n\
                timerfd abs: at its wall time 1, early 1\nrel: on the machine's clock 1\n\
                cancel-on-set: ECANCELED ECANCELED, set again: EAGAIN\n";
    let mut configs: Vec<(&str, usize)> = backends().into_iter().map(|b| (b, 1)).collect();
    configs.push(("kvm", 2));
    for (from, ncpus) in configs {
        let Some(b) = backend(from) else { continue };
        let (snap, _) = snapshot_at_ready(&elf, b, ncpus);
        // Past the timers' wall time while the machine is stopped.
        std::thread::sleep(Duration::from_millis(3500));
        let Some((opts, how)) = restore_opts(&snap, from, from) else {
            continue;
        };
        assert_eq!(
            restore_and_run_with(&snap, opts),
            (0, want.to_string()),
            "{from} x{ncpus}"
        );
        eprintln!("snap_walltimer: {from} x{ncpus}: ok{how}");
    }
}

/// The chunk codecs a snapshot's stream uses, from its chunk headers.
fn codecs(snap: &[u8]) -> Vec<u8> {
    let mut at = 24;
    let mut out = Vec::new();
    while at + 24 <= snap.len() {
        let h = &snap[at..at + 24];
        out.push(h[6]);
        at += 24 + u32::from_le_bytes(h[12..16].try_into().unwrap()) as usize;
    }
    out
}

/// Make tests/fixtures/snapshot-v2.nxs (`cargo test --test snapshot --
/// --ignored make_fixture_v2`): the program of the v1 fixture, its chunks
/// compressed with zstd, ending with a SHA-256 digest. Only ever for a new
/// fixture: the committed one is what guards compatibility.
#[test]
#[ignore = "writes the committed fixture"]
fn make_fixture_v2() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let bin = dir.join("snap_tiny");
    let ok = Command::new("gcc")
        .args(["-nostdlib", "-static", "-O1", "-fno-stack-protector", "-o"])
        .arg(&bin)
        .arg("tests/guest/snap_tiny.c")
        .status()
        .unwrap();
    assert!(ok.success());
    let elf = std::fs::read(&bin).unwrap();
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot(&elf, backend("rsemu").unwrap(), 1);
    let handle = kernel.snapshot_handle();
    let snap = Out::default();
    let mut opts = SnapshotOptions::default();
    opts.compression = nixvm::snapshot::Compression::Zstd;
    opts.digest = true;
    std::thread::scope(|s| {
        let run = s.spawn(|| kernel.run(vcpu, mem));
        let t0 = Instant::now();
        while !out.text().contains("start\n") {
            assert!(t0.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(1));
        }
        handle.request(Box::new(snap.clone()), opts, true).unwrap();
        let _ = run.join();
    });
    std::fs::write("tests/fixtures/snapshot-v2.nxs", &*snap.0.lock().unwrap()).unwrap();
}

const FIXTURE_V2: &[u8] = include_bytes!("fixtures/snapshot-v2.nxs");

/// The second fixture (zstd chunks, a SHA-256 digest at its end) restores
/// on every backend, its digest checked; altered, it's refused.
#[test]
fn the_v2_fixture_still_restores() {
    assert!(codecs(FIXTURE_V2).contains(&2), "zstd chunks");
    let info = nixvm::snapshot::info(FIXTURE_V2).unwrap();
    assert!(info.manifest.digest);
    let digest = info.digest.expect("a checked digest");
    let rep = nixvm::snapshot::report::report(FIXTURE_V2).unwrap();
    assert_eq!(rep.digest, Some(digest));
    assert!(
        rep.to_json()
            .contains(&nixvm::snapshot::report::hex(&digest))
    );
    for name in backends() {
        let Some(b) = backend(name) else { continue };
        let mut r = Kernel::restore(FIXTURE_V2, RestoreOptions::default().backend(b).force(true))
            .expect("restore the fixture");
        let out = Out::default();
        r.kernel.set_stdout(Box::new(out.clone()));
        let code = r.kernel.resume().unwrap();
        assert_eq!((code, out.text().as_str()), (42, "resumed\n"), "on {name}");
    }
    // Its last chunk before the end is the digest: without it, or with a
    // byte of a stored chunk changed (its checksums made to match, as
    // someone altering it would), it's refused.
    let mut chunks = Vec::new();
    let mut at = 24;
    while at + 24 <= FIXTURE_V2.len() {
        let h = &FIXTURE_V2[at..at + 24];
        let len = 24 + u32::from_le_bytes(h[12..16].try_into().unwrap()) as usize;
        chunks.push((at, len, u32::from_le_bytes(h[0..4].try_into().unwrap())));
        at += len;
    }
    let (dat, dlen, dkind) = chunks[chunks.len() - 2];
    assert_eq!(dkind, nixvm::snapshot::kind::DIGEST);
    let mut cut = FIXTURE_V2[..dat].to_vec();
    cut.extend_from_slice(&FIXTURE_V2[dat + dlen..]);
    let e = Kernel::restore(&cut[..], RestoreOptions::default().force(true)).err();
    assert!(
        matches!(&e, Some(SnapshotError::Corrupt(m)) if m.contains("digest is missing")),
        "{e:?}"
    );
    // A stored chunk: its payload's byte flipped, both checksums redone.
    let (sat, slen, _) = *chunks
        .iter()
        .find(|(a, l, _)| FIXTURE_V2[a + 6] == 0 && *l > 24 + 8)
        .expect("a stored chunk");
    let mut bad = FIXTURE_V2.to_vec();
    bad[sat + 24 + 4] ^= 0x55;
    let crc = |b: &[u8]| {
        let mut c = 0xffff_ffffu32;
        for &x in b {
            c ^= u32::from(x);
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    (c >> 1) ^ 0xedb8_8320
                } else {
                    c >> 1
                };
            }
        }
        !c
    };
    let p = crc(&bad[sat + 24..sat + slen]);
    bad[sat + 16..sat + 20].copy_from_slice(&p.to_le_bytes());
    let h = crc(&bad[sat..sat + 20]);
    bad[sat + 20..sat + 24].copy_from_slice(&h.to_le_bytes());
    let e = nixvm::snapshot::info(&bad[..]).err();
    assert!(
        matches!(&e, Some(SnapshotError::Corrupt(m)) if m.contains("SHA-256")),
        "{e:?}"
    );
}
