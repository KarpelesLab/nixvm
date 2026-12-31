//! Run the C programs in `tests/guest` on the VM, on each backend, and check that
//! hostile ones are contained.
//!
//! Needs `gcc` with static libraries on an x86-64 Linux host; it skips itself
//! otherwise, printing why. The same programs run on an aarch64 guest too when
//! a cross compiler is installed (`aarch64-linux-gnu-gcc`, or whatever
//! `NIXVM_AARCH64_CC` names). See `tests/guest/README.md`.
//!
//! On a Mac (arm64) only the aarch64 (and 32-bit ARM) guests run: with
//! `run-elf` signed with the hypervisor entitlement, the aarch64 ones on
//! Hypervisor.framework. `scripts/hvf-itest.sh guest_conformance` builds
//! them (Apple's clang over an Alpine musl sysroot) and signs the runner.
#![cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "macos", target_arch = "aarch64")
))]

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::OnceLock;

const PROGRAMS: &[&str] = &[
    "sigshare",
    "ignored_signals",
    "sockopt",
    "multicast",
    "queues",
    "rlimits",
    "async_signals",
    "ns_uts_ipc",
    "ns_net",
    "ns_pid",
    "ns_mount",
    "ns_user",
    "cgroups",
    "sched",
    "exec",
    "fifo",
    "devfd",
    "threads_mm",
    "dualstack",
    "madvise",
    "execthread",
    "execargs",
    "epoll_et",
    "epoll_order",
    "epoll_nested",
    "userns_caps",
    "sandbox_fs",
    "ptrace",
    "seccomp_notify",
    "cpu_traps",
    "creation",
    "memfd",
    "sysv_shm",
    "ptrace_debug",
    "threadwait",
    "connect_again",
    "pty",
    "ctty",
    "wine_abi",
    "compat32",
    "exit_race",
    "exit_storm",
    "compat32_insn",
    "unix_scm",
    "ptrace_ia32",
    "ptrace_regs",
    "ptrace_restart",
    "clocks",
    "mmap_place",
    "cpu_timers",
    "trailing_slash",
    "empty_path",
    "dotdot",
    "open_flags",
    "script_name",
    "dac",
    "smp_traps",
    "inotify",
    "pauth",
    "fsgsbase",
    "filetimes",
    "fileflags",
    "uio",
    "ranges",
    "smp_threads",
    "chld_reap",
    "sigmap",
    "dir_remove",
    "open_files",
    "same_file",
    "path_errors",
    "busy_text",
    "oom_busy",
];

/// i386 programs (`gcc -m32 -static`), which the VM runs as ELFCLASS32
/// processes in compatibility mode. Skipped, with a note, without a 32-bit
/// C library to build them with.
const PROGRAMS32: &[&str] = &["ia32", "ptrace32", "ptrace_regs32"];

/// Programs not run as 32-bit ARM ones, and why.
const SKIP_ARM: &[(&str, &str)] = &[
    (
        "mmap_place",
        "a 64-bit address space's layout: hints at 0x5000000000 and 2^62, 4 GiB reservations",
    ),
    ("compat32", "x86-64's 32-bit code segments and int $0x80"),
    ("compat32_insn", "instructions only x86's 32-bit code has"),
    ("ptrace_ia32", "tracing x86-64's int $0x80 and i386 tracees"),
    (
        "ptrace_regs",
        "x86-64's debug registers, FP state and restarts",
    ),
];

/// How to build a program: `cc <pre> -static -O1 -w -pthread -o <out> <src>
/// -lrt <post>`.
struct Toolchain {
    cc: String,
    pre: Vec<String>,
    post: Vec<String>,
}

impl Toolchain {
    fn plain(cc: &str) -> Self {
        Self {
            cc: cc.into(),
            pre: Vec::new(),
            post: Vec::new(),
        }
    }
}

/// A directory of binaries, also used as the guest's root, so that a program can
/// `exec` itself there. `None` if there's no compiler to build them with.
fn built() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        if !cfg!(target_os = "linux") {
            eprintln!("the x86-64 guests are built on an x86-64 Linux host, skipping them");
            return None;
        }
        build_with(
            &Toolchain::plain("gcc"),
            "guest_root",
            PROGRAMS,
            &["attacks", "policy", "protect", "any_mode"],
        )
    })
    .as_deref()
}

/// Whether `cc --version` runs.
fn runs(cc: &str) -> bool {
    Command::new(cc)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// The same, built for an aarch64 guest by a cross compiler.
fn built_aarch64() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let named = std::env::var("NIXVM_AARCH64_CC").ok();
        let candidates = named.into_iter().chain([
            "aarch64-linux-gnu-gcc".into(),
            "aarch64-unknown-linux-gnu-gcc".into(),
        ]);
        let Some(cc) = candidates.into_iter().find(|cc| runs(cc)) else {
            eprintln!("no aarch64 cross compiler, skipping the aarch64 guest");
            return None;
        };
        // The attack and policy checks run on x86-64 only.
        build_with(&Toolchain::plain(&cc), "guest_root_aarch64", PROGRAMS, &[])
    })
    .as_deref()
}

/// The programs that run as 32-bit ARM ones: all but those about x86 alone
/// ([`SKIP_ARM`]).
fn programs_arm() -> Vec<&'static str> {
    PROGRAMS
        .iter()
        .copied()
        .filter(|p| !SKIP_ARM.iter().any(|(s, _)| s == p))
        .collect()
}

/// The programs built for 32-bit ARM (armv7, hard-float, Thumb-2 as Alpine
/// builds them; VFPv3-D16 and no NEON, which nixvm doesn't advertise), by
/// `NIXVM_ARM_CC` or `arm-linux-gnueabihf-gcc` when there is one, by clang
/// otherwise, over a musl sysroot from Alpine's armv7 packages
/// (`scripts/alpine-arm-sysroot.py`: fetched once into the target dir,
/// verified against Alpine's signed index).
fn built_arm() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let programs = programs_arm();
        let flags = [
            "-march=armv7-a",
            "-mthumb",
            "-mfpu=vfpv3-d16",
            "-mfloat-abi=hard",
        ];
        let named = std::env::var("NIXVM_ARM_CC").ok();
        let gcc = named
            .into_iter()
            .chain(["arm-linux-gnueabihf-gcc".into()])
            .find(|cc| runs(cc));
        if let Some(cc) = gcc {
            let tc = Toolchain {
                cc,
                pre: flags.map(String::from).to_vec(),
                post: Vec::new(),
            };
            return build_with(&tc, "guest_root_arm", &programs, &[]);
        }
        let Some(clang) = arm_clang() else {
            eprintln!("no ARM cross compiler or clang with lld, skipping the 32-bit ARM guest");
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
            eprintln!("no armv7 musl sysroot, skipping the 32-bit ARM guest: {why}");
            return None;
        }
        let lib = sysroot.join("usr/lib");
        let mut pre: Vec<String> = [
            "--target=armv7-alpine-linux-musleabihf",
            "-fuse-ld=lld",
            "-nostdlib",
        ]
        .into_iter()
        .chain(flags)
        .map(String::from)
        .collect();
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
        let tc = Toolchain {
            cc: clang,
            pre,
            post,
        };
        build_with(&tc, "guest_root_arm", &programs, &[])
    })
    .as_deref()
}

/// A clang that can link for ARM (with lld): `NIXVM_ARM_CLANG`, `clang`, or
/// the newest `/usr/lib/llvm/*/bin/clang`.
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

fn build_with(
    tc: &Toolchain,
    dir_name: &str,
    programs: &[&str],
    extra: &[&str],
) -> Option<PathBuf> {
    let cc = &tc.cc;
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(dir_name);
    for sub in ["tmp", "etc", "proc", "dev", "sys", "mnt"] {
        std::fs::create_dir_all(dir.join(sub)).expect("create guest root");
    }
    for name in programs.iter().chain(extra) {
        let built = Command::new(cc)
            .args(&tc.pre)
            .args(["-static", "-O1", "-w", "-pthread", "-o"])
            .arg(dir.join(name))
            .arg(Path::new("tests/guest").join(format!("{name}.c")))
            .arg("-lrt")
            .args(&tc.post)
            .output();
        match built {
            Ok(out) if out.status.success() => {}
            Ok(out) => {
                let why = String::from_utf8_lossy(&out.stderr);
                eprintln!("can't build {name} with {cc}, skipping: {why}");
                return None;
            }
            Err(e) => {
                eprintln!("no {cc}, skipping: {e}");
                return None;
            }
        }
    }
    // ns_user execs itself by this name.
    if dir.join("ns_user").exists() {
        std::fs::copy(dir.join("ns_user"), dir.join("ns5")).expect("copy");
    }
    // The i386 programs, for an x86-64 guest.
    if extra.contains(&"attacks") {
        for name in PROGRAMS32 {
            let built = Command::new(cc)
                .args(["-m32", "-static", "-O1", "-w", "-pthread", "-o"])
                .arg(dir.join(name))
                .arg(Path::new("tests/guest").join(format!("{name}.c")))
                .output();
            if !built.as_ref().is_ok_and(|o| o.status.success()) {
                let why = match &built {
                    Ok(o) => String::from_utf8_lossy(&o.stderr).into_owned(),
                    Err(e) => e.to_string(),
                };
                eprintln!(
                    "can't build {name} with {cc} -m32 (no 32-bit libc?), skipping it:\n{why}"
                );
                let _ = std::fs::remove_file(dir.join(name));
            }
        }
    }
    Some(dir)
}

/// Run `program` in the VM with `env` set, killing it after a while so that a hang
/// is a failure rather than a stuck test.
fn run(root: &Path, program: &str, args: &[&str], env: &[(&str, &str)], seconds: &str) -> Output {
    run_on(
        env!("CARGO_BIN_EXE_run-elf-x86"),
        root,
        program,
        args,
        env,
        seconds,
    )
}

/// [`run`] with a given runner: `run-elf-x86`, or `run-elf` for an aarch64 guest.
fn run_on(
    runner: &str,
    root: &Path,
    program: &str,
    args: &[&str],
    env: &[(&str, &str)],
    seconds: &str,
) -> Output {
    let mut cmd = Command::new("timeout");
    cmd.args(["--foreground", seconds])
        .arg(runner)
        .arg(root.join(program))
        .arg(program)
        .args(args)
        .env("NIXVM_ROOT", root)
        .env_remove("NIXVM_INTERP")
        .env_remove("NIXVM_CPUS")
        .stdin(Stdio::null());
    for (key, value) in env {
        cmd.env(key, value);
    }
    cmd.output().expect("run the VM")
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// Every program, on one configuration.
fn conformance(env: &[(&str, &str)], seconds: &str) {
    let Some(root) = built() else { return };
    conformance_of(
        env!("CARGO_BIN_EXE_run-elf-x86"),
        root,
        PROGRAMS,
        env,
        seconds,
    );
}

fn conformance_of(
    runner: &str,
    root: &Path,
    programs: &[&str],
    env: &[(&str, &str)],
    seconds: &str,
) {
    conformance_except(runner, root, programs, &[], env, seconds);
}

/// [`conformance_of`], leaving out the programs in `skip` (with a note).
fn conformance_except(
    runner: &str,
    root: &Path,
    programs: &[&str],
    skip: &[(&str, &str)],
    env: &[(&str, &str)],
    seconds: &str,
) {
    let mut failed = Vec::new();
    let built32 = PROGRAMS32.iter().filter(|p| root.join(p).exists());
    for name in programs.iter().chain(built32) {
        if let Some((_, why)) = skip.iter().find(|(p, _)| p == name) {
            eprintln!("not running {name} here: {why}");
            continue;
        }
        let out = run_on(runner, root, name, &[], env, seconds);
        let text = text(&out);
        let passed = text.lines().any(|l| l == "PASS");
        let failures: Vec<&str> = text.lines().filter(|l| l.starts_with("FAIL")).collect();
        if !passed || !failures.is_empty() {
            // The program's own output, which says what it measured; the
            // runner's lines (`run-elf: …`) say little.
            let tail: Vec<&str> = text
                .lines()
                .filter(|l| !l.starts_with("run-elf:") && !l.is_empty())
                .rev()
                .take(12)
                .collect();
            failed.push(format!("{name}: {failures:?} (last lines: {tail:?})"));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn programs_pass_on_the_default_backend() {
    conformance(&[], "120");
}

#[test]
fn programs_pass_on_the_interpreter() {
    conformance(&[("NIXVM_INTERP", "1")], "300");
}

#[test]
fn programs_pass_with_several_cpus() {
    conformance(&[("NIXVM_CPUS", "3")], "120");
}

/// Exercise forced software execution on a host where KVM may be present.
#[test]
fn programs_pass_on_rsemu_x86_with_several_cpus() {
    let Some(root) = built() else { return };
    let env = [("NIXVM_INTERP", "rsemu"), ("NIXVM_CPUS", "3")];
    let out = text(&run(root, "sigshare", &[], &env, "60"));
    assert!(
        out.contains("backend rsemu"),
        "unexpected CPU backend:\n{out}"
    );
    conformance(&env, "600");
}

/// A thread killed by a sibling's `exit_group` or `execve` while its worker
/// is between two steps never runs again: on the interpreter, a thread coming
/// back from a syscall went on into the torn-down address space and faulted on
/// its next instruction. The guest can't see that (its process had already
/// exited as asked), so the fault reports are what's checked.
#[test]
fn threads_of_an_exiting_process_stay_dead_on_several_cpus() {
    let Some(root) = built() else { return };
    for interp in ["1", "0"] {
        for _ in 0..2 {
            let env = [("NIXVM_INTERP", interp), ("NIXVM_CPUS", "4")];
            let out = text(&run(root, "exit_race", &[], &env, "120"));
            assert!(out.contains("ncpus=4"), "NIXVM_CPUS not read:\n{out}");
            assert!(
                out.lines().any(|l| l == "PASS") && !out.contains("[fault]"),
                "interp={interp}:\n{out}"
            );
        }
    }
}

/// A process killed while its many threads run on many CPUs, then reaped by
/// its parent at once (issue #31): a dead leader still finishing on its CPU
/// was reaped from under it, and its CPU's thread panicked ("dispatched task
/// is in the table") on 40 runs of 45. More CPUs than the guest has threads,
/// to have every thread out running.
#[test]
fn a_process_killed_on_many_cpus_is_reaped_once_its_cpus_let_go() {
    let Some(root) = built() else { return };
    for _ in 0..3 {
        let env = [("NIXVM_CPUS", "16")];
        let out = text(&run(root, "exit_storm", &[], &env, "300"));
        assert!(out.contains("ncpus=16"), "NIXVM_CPUS not read:\n{out}");
        assert!(out.lines().any(|l| l == "PASS"), "{out}");
    }
}

/// Eight threads of one process trapping into the kernel at once (page
/// faults, `syscall`s, `int $0x80`s, signals) on 4 and 8 CPUs, over and over:
/// each gets its own frames back. (On KVM, threads of a process shared one
/// kernel stack for their trap frames; `tests/snapshot.rs` runs the same
/// program restored, where they also run on their CPUs at once.)
#[test]
fn threads_trapping_at_once_on_several_cpus_keep_their_frames() {
    let Some(root) = built() else { return };
    for cpus in ["4", "8"] {
        for _ in 0..4 {
            let env = [("NIXVM_CPUS", cpus)];
            let out = text(&run(root, "smp_traps", &["1000"], &env, "120"));
            assert!(
                out.contains(&format!("ncpus={cpus}")),
                "NIXVM_CPUS not read:\n{out}"
            );
            assert!(
                out.lines().any(|l| l == "PASS") && !out.contains("FAIL"),
                "{cpus} CPUs:\n{out}"
            );
        }
    }
}

/// A parent told of its child's death (`SIGCHLD`) finds it with
/// `waitpid(WNOHANG)`, also while the child's threads are still on their
/// way off other CPUs: it was told there was none, 3 or 4 times in 150 on 4
/// CPUs, and a parent that asks once per `SIGCHLD` (coreutils' `timeout`,
/// .NET's child watcher under `dotnet run`) then waited for ever. On 2, 4
/// and 8 CPUs, a few times over.
#[test]
fn a_parent_told_of_its_childs_death_finds_it_on_several_cpus() {
    let Some(root) = built() else { return };
    for cpus in ["2", "4", "8"] {
        for _ in 0..3 {
            let env = [("NIXVM_CPUS", cpus)];
            let out = text(&run(root, "chld_reap", &[], &env, "120"));
            assert!(
                out.contains(&format!("ncpus={cpus}")),
                "NIXVM_CPUS not read:\n{out}"
            );
            assert!(
                out.lines().any(|l| l == "PASS") && !out.contains("FAIL"),
                "{cpus} CPUs:\n{out}"
            );
        }
    }
}

/// Threads that run at once on their own CPUs share their process's
/// mappings as they are: what `mprotect` (to read-only, or to `PROT_NONE`
/// of a page that keeps its frame), `munmap` or a copy-on-write takes
/// away from one is gone for the others when the call returns (on KVM each
/// CPU's TLB has to hear of it), a write waiting on a full pipe ends
/// where another thread unmapped its buffer, `membarrier` reaches them, and a
/// restartable sequence is aborted where its thread is interrupted. On 4
/// CPUs, a few times over, on each backend.
#[test]
fn threads_on_several_cpus_share_their_mappings_as_they_change() {
    let Some(root) = built() else { return };
    for interp in ["", "rsemu"] {
        for _ in 0..if interp.is_empty() { 6 } else { 1 } {
            let env = [("NIXVM_INTERP", interp), ("NIXVM_CPUS", "4")];
            let out = text(&run(
                root,
                "smp_threads",
                &[],
                &env[usize::from(interp.is_empty())..],
                "120",
            ));
            assert!(out.contains("guest cpus=4"), "NIXVM_CPUS not read:\n{out}");
            assert!(
                out.lines().any(|l| l == "PASS") && !out.contains("FAIL"),
                "NIXVM_INTERP={interp:?}:\n{out}"
            );
        }
    }
}

/// More guest threads with a TLS entry in use at once than the KVM backend
/// once had private GDTs for (512): `compat32 many`, on its own because it
/// is slow on a debug build.
#[test]
fn many_threads_keep_their_tls_entries() {
    let Some(root) = built() else { return };
    for env in [&[][..], &[("NIXVM_CPUS", "4")][..]] {
        let out = text(&run(root, "compat32", &["many"], env, "600"));
        assert!(
            out.lines().any(|l| l == "PASS") && !out.contains("FAIL"),
            "{env:?}:\n{out}"
        );
    }
}

/// On an aarch64 guest, which runs on the interpreter on this host (on a
/// Mac, on HVF when `run-elf` is signed for it).
#[test]
fn programs_pass_on_an_aarch64_guest() {
    let Some(root) = built_aarch64() else { return };
    conformance_of(env!("CARGO_BIN_EXE_run-elf"), root, PROGRAMS, &[], "300");
}

/// Which of its two halves `pauth` checks on an aarch64 guest: on rsemu's
/// core, which authenticates pointers, a process is told so and has keys,
/// all enabled; told of the portable CPU (`NIXVM_CPU=baseline`) or on the
/// hypervisor, whose Linux guests nixvm gives none, it isn't and has none,
/// and the program then checks that the kernel says so.
#[test]
fn an_aarch64_guest_has_pointer_authentication_keys_where_it_is_told_of_them() {
    let Some(root) = built_aarch64() else { return };
    let runner = env!("CARGO_BIN_EXE_run-elf");
    let told = |env: &[(&str, &str)]| text(&run_on(runner, root, "pauth", &["told"], env, "60"));
    const NONE: &str = "paca=0 pacg=0 enabled=0xffffffff";
    let out = told(&[]);
    if out.contains("backend rsemu") {
        assert!(out.contains("paca=1 pacg=1 enabled=0xf\n"), "{out}");
    } else {
        assert!(out.contains("backend hvf") && out.contains(NONE), "{out}");
    }
    let baseline = [("NIXVM_CPU", "baseline")];
    let out = told(&baseline);
    assert!(out.contains(NONE), "{out}");
    // Without keys the program passes too, on what it checks then.
    conformance_of(runner, root, &["pauth"], &baseline, "60");
}

/// Which of its two halves `fsgsbase` checks on an x86-64 guest: on rsemu's
/// core a process is told of FSGSBASE and reads and writes its segment
/// bases itself; on KVM it is where the host's CPU has the instructions;
/// told of the portable CPU (`NIXVM_CPU=baseline`) it isn't, they are
/// `SIGILL`, and the program then checks that.
#[test]
fn an_x86_guest_is_told_of_fsgsbase_where_its_cpu_has_it() {
    let Some(root) = built() else { return };
    let told = |env: &[(&str, &str)]| text(&run(root, "fsgsbase", &["told"], env, "60"));
    let passes = |env: &[(&str, &str)]| {
        let out = text(&run(root, "fsgsbase", &[], env, "120"));
        assert!(
            out.lines().any(|l| l == "PASS") && !out.contains("FAIL"),
            "{env:?}: {out}"
        );
    };
    let rsemu = [("NIXVM_INTERP", "rsemu")];
    let out = told(&rsemu);
    assert!(
        out.contains("backend rsemu") && out.contains("fsgsbase: told\n"),
        "{out}"
    );
    passes(&rsemu);
    let out = told(&[]);
    if !out.contains("backend kvm") {
        eprintln!("no KVM here, skipping its half");
        return;
    }
    let host = std::fs::read_to_string("/proc/cpuinfo").is_ok_and(|c| {
        c.lines()
            .any(|l| l.starts_with("flags") && l.split_whitespace().any(|f| f == "fsgsbase"))
    });
    assert_eq!(out.contains("fsgsbase: told\n"), host, "{out}");
    passes(&[]);
    let baseline = [("NIXVM_CPU", "baseline")];
    let out = told(&baseline);
    assert!(out.contains("fsgsbase: not told\n"), "{out}");
    passes(&baseline);
}

/// On an aarch64 guest with several CPUs, on a Mac: HVF's SMP scheduler,
/// each worker thread with its own `hv_vcpu` (`NIXVM_HVF=1`; the
/// interpreter's SMP runs are the x86-64 ones' on Linux).
#[cfg(target_os = "macos")]
#[test]
fn programs_pass_on_an_aarch64_guest_with_several_cpus() {
    if std::env::var_os("NIXVM_HVF").is_none() {
        eprintln!("NIXVM_HVF not set, skipping the SMP aarch64 guest");
        return;
    }
    let Some(root) = built_aarch64() else { return };
    let env = [("NIXVM_CPUS", "3")];
    let runner = env!("CARGO_BIN_EXE_run-elf");
    let out = text(&run_on(runner, root, "sigshare", &[], &env, "60"));
    assert!(out.contains("backend hvf"), "not on HVF:\n{out}");
    conformance_of(runner, root, PROGRAMS, &env, "300");
}

/// As 32-bit ARM (AArch32) programs on an aarch64 guest, on rsemu's
/// A-profile core: the one backend that runs AArch32 code.
#[test]
fn programs_pass_as_32_bit_arm() {
    let Some(root) = built_arm() else { return };
    let programs = programs_arm();
    let env = [("NIXVM_INTERP", "rsemu")];
    let runner = env!("CARGO_BIN_EXE_run-elf");
    let out = text(&run_on(runner, root, "sigshare", &[], &env, "60"));
    assert!(out.contains("backend rsemu"), "not on rsemu:\n{out}");
    conformance_of(runner, root, &programs, &env, "300");
}

/// Each attempt must come back as an ordinary error in the guest, or a clean kill of
/// the guest. What must never happen is the VM's own process dying from a signal or
/// a panic, or running out the clock.
fn contained(args: &[&str], env: &[(&str, &str)], seconds: &str) -> String {
    let Some(root) = built() else {
        return String::new();
    };
    let out = run(root, "attacks", args, env, seconds);
    let text = text(&out);
    assert!(
        !text.contains("panicked"),
        "{args:?} panicked the VM:\n{text}"
    );
    assert!(
        !text.contains("memory allocation of"),
        "{args:?} aborted the VM:\n{text}"
    );
    let code = out.status.code();
    assert!(
        code.is_some(),
        "{args:?} killed the VM: {:?}\n{text}",
        out.status
    );
    assert_ne!(code, Some(124), "{args:?} ran out the clock:\n{text}");
    text
}

#[test]
fn absurd_sizes_are_errors_not_crashes() {
    for (attack, expect) in [
        // A hole, as on Linux's tmpfs: it holds nothing, so it succeeds.
        ("ftruncate", "-> 0 "),
        ("pwrite", "errno 27"),
        ("fallocate", "errno 28"),
        ("poll", "errno 22"),
        ("mincore", "errno 12"),
        ("recvmsg", "errno 90"),
        ("mempolicy", "errno 22"),
    ] {
        let out = contained(&[attack], &[], "60");
        if !out.is_empty() {
            assert!(out.contains(expect), "{attack}: want {expect}:\n{out}");
        }
    }
}

#[test]
fn a_fork_bomb_stops_at_the_task_limit() {
    let out = contained(&["forkbomb"], &[("NIXVM_LIMIT_TASKS", "200")], "60");
    if !out.is_empty() {
        assert!(out.contains("errno 11"), "fork should be EAGAIN:\n{out}");
        assert!(out.contains("stopped at 200"), "{out}");
    }
}

#[test]
fn filling_tmpfs_stops_at_the_memory_limit() {
    let limit = ("NIXVM_LIMIT_KERNEL_MEMORY", "67108864");
    let out = contained(&["tmpfs"], &[limit], "60");
    if !out.is_empty() {
        assert!(out.contains("errno 28"), "write should be ENOSPC:\n{out}");
    }
}

#[test]
fn a_loop_of_forks_outlasts_the_kvm_vcpu_id_limit() {
    let out = contained(&["forkloop", "6000"], &[], "180");
    if !out.is_empty() {
        assert!(out.contains("done 6000"), "{out}");
    }
}

/// Out of guest RAM, a fault that can't get a frame is Linux's out-of-memory
/// kill (`SIGKILL`, said on stderr), not a segfault — on the interpreter too,
/// which once blamed it on address 0.
#[test]
fn running_out_of_guest_ram_on_copy_on_write_kills_the_task_not_the_vm() {
    for env in [&[][..], &[("NIXVM_INTERP", "1")][..]] {
        let out = contained(&["cowfill", "200"], env, "120");
        if !out.is_empty() {
            assert!(
                out.contains("child status 0x9\n"),
                "expected an out-of-memory SIGKILL ({env:?}):\n{out}"
            );
            assert!(
                out.contains("nixvm: out of memory: killed pid"),
                "expected the kill to be reported ({env:?}):\n{out}"
            );
            assert!(!out.contains("at 0x0 "), "the faulting page, not 0:\n{out}");
        }
    }
}

#[test]
fn a_spinning_guest_is_stopped_by_the_time_limits() {
    for (limit, env) in [
        ("run time", ("NIXVM_LIMIT_WALL_SECONDS", "1")),
        ("CPU time", ("NIXVM_LIMIT_CPU_SECONDS", "1")),
    ] {
        let out = contained(&["spin"], &[env], "60");
        if !out.is_empty() {
            assert!(out.contains(limit), "{limit}:\n{out}");
            assert!(out.contains("Ok(137)"), "killed with SIGKILL:\n{out}");
        }
    }
}

/// The embedder's syscall policy holds for every task, whatever the guest does,
/// and says what it refused.
#[test]
fn the_syscall_policy_binds_every_task() {
    let Some(root) = built() else { return };
    let env = [
        ("NIXVM_DENY_SYSCALLS", "@mount,unshare:EACCES,ptrace:kill"),
        ("NIXVM_LOG_DENIALS", "1"),
    ];
    let out = text(&run(root, "policy", &[], &env, "60"));
    for want in [
        "getpid=1 errno=0",
        "mount=-1 errno=1",
        "unshare=-1 errno=13",
        "thread-mount=-1 errno=1",
        "child-mount=-1 errno=1",
        "seccomp=0 errno=0",
        "after-seccomp-mount=-1 errno=1",
        "exec-mount=-1 errno=1",
        "ptrace-child-killed=1 errno=0",
        "done",
        "nixvm: denied Mount",
        "nixvm: denied Ptrace",
    ] {
        assert!(out.contains(want), "missing {want:?} in:\n{out}");
    }
    // A policy that can't be read refuses everything rather than nothing.
    let out = text(&run(
        root,
        "policy",
        &[],
        &[("NIXVM_DENY_SYSCALLS", "mout")],
        "60",
    ));
    assert!(out.contains("unknown syscall"), "{out}");
    assert!(!out.contains("getpid="), "ran with a broken policy:\n{out}");
}

/// A file is read and written through the descriptor that created it in a
/// host directory whatever its mode, the one it was made with (`0000`, as
/// `sed -i` makes its temporary file under `umask 0700`) or one given after,
/// as Linux checks permissions only at `open` (issues #30 and #34,
/// `tests/guest/any_mode.c`); the modes on the host are the guest's.
#[test]
fn a_file_of_any_mode_is_used_through_the_descriptor_that_made_it() {
    use std::os::unix::fs::PermissionsExt;
    let Some(root) = built() else { return };
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("any_mode_work");
    for backend in [None, Some("1")] {
        let _ = std::fs::remove_dir_all(&work);
        std::fs::create_dir_all(&work).unwrap();
        let mut cmd = Command::new("timeout");
        cmd.args(["--foreground", "60"])
            .arg(env!("CARGO_BIN_EXE_run-elf-x86"))
            .arg(root.join("any_mode"))
            .arg("any_mode")
            .current_dir(&work)
            .env("NIXVM_ROOT", root)
            .env_remove("NIXVM_CPUS")
            .stdin(Stdio::null());
        match backend {
            Some(v) => cmd.env("NIXVM_INTERP", v),
            None => cmd.env_remove("NIXVM_INTERP"),
        };
        let out = text(&cmd.output().expect("run the VM"));
        assert!(
            out.lines().any(|l| l == "PASS") && !out.contains("FAIL"),
            "{backend:?}:\n{out}"
        );
        for mode in [0o000, 0o200, 0o400, 0o444, 0o600, 0o100] {
            for suffix in ["", "w"] {
                let host = work.join(format!("f{mode:o}{suffix}"));
                let m = std::fs::metadata(&host).unwrap();
                assert_eq!(m.permissions().mode() & 0o7777, mode, "{host:?}");
                assert_eq!(m.len(), 8196, "{host:?}");
            }
        }
        let sed = work.join("sed");
        assert_eq!(
            std::fs::metadata(&sed).unwrap().permissions().mode() & 0o7777,
            0o644
        );
        assert_eq!(std::fs::read(&sed).unwrap().len(), 9000);
    }
    let _ = std::fs::remove_dir_all(&work);
}

/// How the host mount `dir` is on keeps access times, as
/// `tests/guest/filetimes.c` names the policies: the last mount at the
/// longest mount point over `dir` in `/proc/self/mountinfo`. `unknown`
/// (which the program doesn't check) where that can't be read, or where
/// directories are kept apart (`nodiratime`).
fn host_atime(dir: &Path) -> &'static str {
    let (Ok(dir), Ok(mounts)) = (
        dir.canonicalize(),
        std::fs::read_to_string("/proc/self/mountinfo"),
    ) else {
        return "unknown";
    };
    let mut best: Option<(usize, &str)> = None;
    for line in mounts.lines() {
        let mut fields = line.split(' ').skip(4);
        let (Some(point), Some(options)) = (fields.next(), fields.next()) else {
            continue;
        };
        if dir.starts_with(point) && best.is_none_or(|(len, _)| point.len() >= len) {
            best = Some((point.len(), options));
        }
    }
    let has = |name: &str| best.is_some_and(|(_, o)| o.split(',').any(|w| w == name));
    if best.is_none() || has("nodiratime") {
        "unknown"
    } else if has("noatime") {
        "noatime"
    } else if has("relatime") {
        "relatime"
    } else {
        "strictatime"
    }
}

/// A host directory's file times are the host files', to the nanosecond
/// both ways and updated by what Linux updates them for, `O_NOATIME`
/// included; its inode flags are the host's to grant, so the ones the user
/// nixvm runs as may set there are set and the others refused as that
/// user is refused them (`tests/guest/filetimes.c` and `fileflags.c`, each
/// in a `/work` of its own).
#[test]
fn file_times_and_flags_in_a_host_directory_are_the_hosts() {
    use std::os::unix::fs::MetadataExt;
    let Some(root) = built() else { return };
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("filetimes_work");
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    let times = format!("/work:{}", host_atime(&work));
    eprintln!("the host directory is checked as {times}");
    for backend in [None, Some("1")] {
        for (program, dir) in [("filetimes", times.as_str()), ("fileflags", "/work:host")] {
            let mut cmd = Command::new("timeout");
            cmd.args(["--foreground", "120"])
                .arg(env!("CARGO_BIN_EXE_run-elf-x86"))
                .arg(root.join(program))
                .args([program, dir])
                .current_dir(&work)
                .env("NIXVM_ROOT", root)
                .env_remove("NIXVM_CPUS")
                .stdin(Stdio::null());
            match backend {
                Some(v) => cmd.env("NIXVM_INTERP", v),
                None => cmd.env_remove("NIXVM_INTERP"),
            };
            let out = text(&cmd.output().expect("run the VM"));
            assert!(
                out.lines().any(|l| l == "PASS") && !out.contains("FAIL"),
                "{program} {backend:?}:\n{out}"
            );
            assert!(out.contains("== /work/"), "{program} ran elsewhere:\n{out}");
        }
        // What the guest set is on the host file, to the nanosecond.
        let kept = work.join("kept");
        let mut cmd = Command::new("timeout");
        cmd.args(["--foreground", "60"])
            .arg(env!("CARGO_BIN_EXE_run-elf-x86"))
            .arg(root.join("filetimes"))
            .args(["filetimes", "--stamp", "/work/kept"])
            .current_dir(&work)
            .env("NIXVM_ROOT", root)
            .env_remove("NIXVM_CPUS")
            .stdin(Stdio::null());
        match backend {
            Some(v) => cmd.env("NIXVM_INTERP", v),
            None => cmd.env_remove("NIXVM_INTERP"),
        };
        let out = text(&cmd.output().expect("run the VM"));
        assert!(out.lines().any(|l| l == "PASS"), "{backend:?}:\n{out}");
        let m = std::fs::metadata(&kept).unwrap();
        assert_eq!((m.atime(), m.atime_nsec()), (1_000_000_000, 123_456_789));
        assert_eq!((m.mtime(), m.mtime_nsec()), (1_500_000_000, 987_654_321));
        std::fs::remove_file(&kept).unwrap();
    }
    let _ = std::fs::remove_dir_all(&work);
}

/// Descriptors and mappings are of their files on a host directory too,
/// whatever becomes of the names, and no hidden one is left there
/// (`tests/guest/open_files.c`, in a `/work` of its own).
#[test]
fn open_files_in_a_host_directory_are_their_files() {
    passes_in_a_host_directory("open_files", &["/work"]);
}

/// A file in a host directory is one, however it's reached
/// (`tests/guest/same_file.c`).
#[test]
fn a_file_in_a_host_directory_is_one_however_it_is_reached() {
    passes_in_a_host_directory("same_file", &["/work"]);
}

/// The locks on a file of an overlay's lower layer hold once a write has
/// copied it up, and a FIFO stays the one that is open (`tests/guest/same_file.c`).
#[test]
fn what_is_open_goes_along_when_an_overlay_copies_it_up() {
    let Some(root) = built() else { return };
    // (Three: the guest uses one for each kind of lock.)
    for i in 0..3 {
        std::fs::write(root.join(format!("locked{i}")), "lower").unwrap();
    }
    std::fs::create_dir_all(root.join("lockedd")).unwrap();
    let fifo = root.join("lockedp");
    let _ = std::fs::remove_file(&fifo);
    assert!(
        Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success()
    );
    for env in [&[][..], &[("NIXVM_INTERP", "1")]] {
        let out = text(&run(root, "same_file", &["--lower", "/locked"], env, "60"));
        assert!(
            out.lines().any(|l| l == "PASS") && out.contains("== lower"),
            "{env:?}:\n{out}"
        );
    }
}

/// A program in a host directory can't be written while it runs, nor run while
/// it's written (`tests/guest/busy_text.c`).
#[test]
fn a_running_program_in_a_host_directory_is_not_written() {
    passes_in_a_host_directory("busy_text", &["/work"]);
}

/// `program` passes on both backends with an empty host directory at `/work`,
/// and leaves nothing there.
fn passes_in_a_host_directory(program: &str, args: &[&str]) {
    let Some(root) = built() else { return };
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{program}_work"));
    for backend in [None, Some("1")] {
        let _ = std::fs::remove_dir_all(&work);
        std::fs::create_dir_all(&work).unwrap();
        let mut cmd = Command::new("timeout");
        cmd.args(["--foreground", "120"])
            .arg(env!("CARGO_BIN_EXE_run-elf-x86"))
            .arg(root.join(program))
            .arg(program)
            .args(args)
            .current_dir(&work)
            .env("NIXVM_ROOT", root)
            .env_remove("NIXVM_CPUS")
            .stdin(Stdio::null());
        match backend {
            Some(v) => cmd.env("NIXVM_INTERP", v),
            None => cmd.env_remove("NIXVM_INTERP"),
        };
        let out = text(&cmd.output().expect("run the VM"));
        assert!(
            out.lines().any(|l| l == "PASS") && !out.contains("FAIL"),
            "{backend:?}:\n{out}"
        );
        let left: Vec<_> = std::fs::read_dir(&work)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert!(left.is_empty(), "{backend:?}: left on the host: {left:?}");
    }
    let _ = std::fs::remove_dir_all(&work);
}

/// Paths protected in a writable host directory stay unchanged on the host
/// whatever the guest tries, starting with renaming a parent out of the way
/// (`tests/guest/protect.c`).
#[test]
fn protected_host_paths_stay_unchanged() {
    let Some(root) = built() else { return };
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("protect_work");
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(work.join(".git/hooks")).unwrap();
    std::fs::create_dir_all(work.join("bare")).unwrap();
    std::fs::write(work.join(".git/hooks/pre-commit"), "good\n").unwrap();
    std::fs::write(work.join(".git/config"), "[core]\n").unwrap();
    std::fs::write(work.join("atelier.toml"), "safe = true\n").unwrap();
    for backend in [None, Some("1")] {
        let mut cmd = Command::new("timeout");
        cmd.args(["--foreground", "60"])
            .arg(env!("CARGO_BIN_EXE_run-elf-x86"))
            .arg(root.join("protect"))
            .arg("protect")
            .current_dir(&work)
            .env("NIXVM_ROOT", root)
            .env("NIXVM_PROTECT", ".git/hooks:atelier.toml:bare/.git/hooks")
            .env_remove("NIXVM_CPUS")
            .stdin(Stdio::null());
        match backend {
            Some(v) => cmd.env("NIXVM_INTERP", v),
            None => cmd.env_remove("NIXVM_INTERP"),
        };
        let out = text(&cmd.output().expect("run the VM"));
        assert!(out.contains("protecting"), "NIXVM_PROTECT not read:\n{out}");
        assert!(
            out.lines().any(|l| l == "PASS") && !out.contains("FAIL"),
            "{backend:?}:\n{out}"
        );
        assert_eq!(
            std::fs::read_to_string(work.join(".git/hooks/pre-commit")).unwrap(),
            "good\n"
        );
        assert_eq!(
            std::fs::read_dir(work.join(".git/hooks")).unwrap().count(),
            1
        );
        assert_eq!(
            std::fs::read_to_string(work.join("atelier.toml")).unwrap(),
            "safe = true\n"
        );
        assert!(!work.join("bare/.git/hooks").exists());
        // What the guest may change, it did; undo it for the next run.
        assert_eq!(
            std::fs::read_to_string(work.join(".git/config")).unwrap(),
            "[user]\n"
        );
        std::fs::remove_dir(work.join("bare/.git")).unwrap();
    }
    let _ = std::fs::remove_dir_all(&work);
}
