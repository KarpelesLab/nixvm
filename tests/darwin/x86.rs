//! x86-64 Darwin guests end to end, on KVM and on rsemu's x86 core: a
//! static program (`LC_UNIXTHREAD`, `x86_THREAD_STATE64`) and a dynamic one
//! (`LC_MAIN`) started through a stand-in `dyld`, making Darwin's system
//! calls the x86-64 way themselves (`static_x86.S`, `dyld_x86.S`,
//! `probe_x86.c`).
//!
//! Built when the test runs, with `clang -target x86_64-apple-macos13` and
//! `ld64.lld`; without them, or without `/dev/kvm` for the KVM run, the
//! test says "skipping".

use std::path::{Path, PathBuf};
use std::process::Command;

use nixvm::Sandbox;
use nixvm::abi::Arch;

use super::{Capture, TempDir, run, src, tool};

const TARGET: &str = "x86_64-apple-macos13";

/// The toolchain, or `None` having said why the test skips.
fn toolchain() -> Option<(PathBuf, PathBuf)> {
    let (Some(clang), Some(ld)) = (tool("NIXVM_CLANG", "clang"), tool("NIXVM_LD64", "ld64.lld"))
    else {
        eprintln!("no clang and ld64.lld to build x86-64 Mach-O test programs; skipping");
        return None;
    };
    let probe = Command::new(&clang)
        .args(["-target", TARGET, "--print-targets"])
        .output();
    if !probe
        .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("x86-64"))
    {
        eprintln!("{} can't target {TARGET}; skipping", clang.display());
        return None;
    }
    Some((clang, ld))
}

/// Assemble `file` and return its `__text` section's bytes (it must need no
/// relocations).
fn assemble(clang: &Path, file: &str, dir: &Path) -> Vec<u8> {
    let obj = dir.join(format!("{file}.o"));
    run(Command::new(clang)
        .args(["-target", TARGET, "-c"])
        .arg(src(file))
        .arg("-o")
        .arg(&obj));
    let o = std::fs::read(&obj).unwrap();
    let u32_at = |at: usize| u32::from_le_bytes(o[at..at + 4].try_into().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(o[at..at + 8].try_into().unwrap());
    let ncmds = u32_at(16);
    let mut at = 32;
    for _ in 0..ncmds {
        let (cmd, size) = (u32_at(at), u32_at(at + 4) as usize);
        if cmd == 0x19 {
            let nsects = u32_at(at + 64) as usize;
            for i in 0..nsects {
                let s = at + 72 + i * 80;
                if &o[s..s + 6] == b"__text" {
                    let (len, off, nreloc) = (u64_at(s + 40), u32_at(s + 48), u32_at(s + 60));
                    assert_eq!(nreloc, 0, "{file} must need no relocations");
                    return o[off as usize..off as usize + len as usize].to_vec();
                }
            }
        }
        at += size;
    }
    panic!("{file}: no __text section");
}

/// An x86-64 image of `filetype` (2: a program, 7: a dynamic linker) whose
/// `__TEXT` at `base` holds `code` at offset 0x1000, started there by an
/// `LC_UNIXTHREAD`.
fn thread_image(filetype: u32, base: u64, code: &[u8]) -> Vec<u8> {
    let mut cmds: Vec<u8> = Vec::new();
    let mut n = 0;
    let p32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
    let p64 = |v: &mut Vec<u8>, x: u64| v.extend_from_slice(&x.to_le_bytes());
    let segment =
        |cmds: &mut Vec<u8>, name: &[u8], addr: u64, size: u64, filesize: u64, prot: u32| {
            p32(cmds, 0x19);
            p32(cmds, 72);
            let mut nm = [0u8; 16];
            nm[..name.len()].copy_from_slice(name);
            cmds.extend_from_slice(&nm);
            p64(cmds, addr);
            p64(cmds, size);
            p64(cmds, 0);
            p64(cmds, filesize);
            p32(cmds, prot);
            p32(cmds, prot);
            p32(cmds, 0);
            p32(cmds, 0);
        };
    if filetype == 2 {
        segment(&mut cmds, b"__PAGEZERO", 0, base, 0, 0);
        n += 1;
    }
    let filesize = 0x1000 + code.len() as u64;
    segment(
        &mut cmds,
        b"__TEXT",
        base,
        filesize.div_ceil(0x1000) * 0x1000,
        filesize,
        5,
    );
    n += 1;
    // LC_UNIXTHREAD, x86_THREAD_STATE64: rax, rbx, rcx, rdx, rdi, rsi, rbp,
    // rsp, r8-r15, rip, rflags, cs, fs, gs.
    p32(&mut cmds, 0x5);
    p32(&mut cmds, 16 + 42 * 4);
    p32(&mut cmds, 4);
    p32(&mut cmds, 42);
    for i in 0..21 {
        p64(&mut cmds, if i == 16 { base + 0x1000 } else { 0 });
    }
    n += 1;
    let mut out = Vec::new();
    // MH_MAGIC_64, CPU_TYPE_X86_64, CPU_SUBTYPE_X86_64_ALL.
    for w in [
        0xfeed_facf,
        0x0100_0007,
        3,
        filetype,
        n,
        cmds.len() as u32,
        0,
        0,
    ] {
        p32(&mut out, w);
    }
    out.extend_from_slice(&cmds);
    out.resize(0x1000, 0);
    out.extend_from_slice(code);
    out
}

/// A root with the test programs: `/bin/static`, `/bin/probe` and its
/// `/usr/lib/dyld`, and the files `probe` looks at.
fn build_root(clang: &Path, ld: &Path, dir: &Path) -> PathBuf {
    let root = dir.join("root");
    for d in ["bin", "usr/lib", "etc", "probe-dir", "tmp"] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    let dyld = thread_image(7, 0, &assemble(clang, "dyld_x86.S", dir));
    std::fs::write(root.join("usr/lib/dyld"), dyld).unwrap();
    let st = thread_image(2, 0x1_0000_0000, &assemble(clang, "static_x86.S", dir));
    std::fs::write(root.join("bin/static"), st).unwrap();
    // (The probe spawns and execs it: it must be executable.)
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::Permissions::from_mode(0o755);
        std::fs::set_permissions(root.join("bin/static"), mode).unwrap();
    }
    let obj = dir.join("probe_x86.o");
    run(Command::new(clang)
        .args([
            "-target",
            TARGET,
            "-ffreestanding",
            "-fno-builtin",
            "-fno-stack-protector",
            "-fno-stack-check",
            "-O1",
            "-c",
        ])
        .arg(src("probe_x86.c"))
        .arg("-o")
        .arg(&obj));
    run(Command::new(ld)
        .args([
            "-arch",
            "x86_64",
            "-platform_version",
            "macos",
            "13.0",
            "13.0",
            "-e",
            "_main",
            "-o",
        ])
        .arg(root.join("bin/probe"))
        .arg(&obj));
    super::build_program(clang, ld, dir, &root, "sockets", "x86_64");
    super::build_program(clang, ld, dir, &root, "taskport", "x86_64");
    super::build_program(clang, ld, dir, &root, "excport", "x86_64");
    super::build_program(clang, ld, dir, &root, "qport", "x86_64");
    super::build_program(clang, ld, dir, &root, "host", "x86_64");
    std::fs::write(root.join("etc/darwin-probe"), "probe-data\n").unwrap();
    let mut pages = vec![b'a'; 0x1000];
    pages.extend_from_slice(b"second-page\n");
    std::fs::write(root.join("etc/darwin-pages"), pages).unwrap();
    std::fs::write(root.join("probe-dir/alpha"), "").unwrap();
    std::fs::write(root.join("probe-dir/beta"), "").unwrap();
    root
}

/// Run `argv` in `root` as an x86-64 guest, on rsemu's x86 core if `interp`
/// and on the host's best backend otherwise: (exit code, stdout, stderr).
fn boot(root: &Path, argv: &[&str], interp: bool) -> (i32, String, String) {
    let (out, err) = (Capture::default(), Capture::default());
    let outcome = Sandbox::builder()
        .arch(Arch::X86_64)
        .prefer_interp(interp)
        .mem_bytes(256 << 20)
        .root_dir(root)
        .no_work_dir()
        .command(argv.iter().copied())
        .stdout(out.clone())
        .stderr(err.clone())
        .execute()
        .expect("boot the Darwin program");
    for u in &outcome.unsupported {
        eprintln!("unsupported: {u:?}");
    }
    (outcome.exit_code, out.text(), err.text())
}

/// The static program and the probe, on the backend `interp` names, whose
/// clock the probe must find to be `clock` (the time-stamp counter's on
/// KVM, the kernel's on rsemu: which backend really ran).
fn programs_run(tag: &str, interp: bool, clock: &str) {
    let Some((clang, ld)) = toolchain() else {
        return;
    };
    let dir = TempDir::new(tag);
    let root = build_root(&clang, &ld, &dir.0);

    // Static: the carry-flag error convention, no dyld.
    let (code, out, err) = boot(&root, &["/bin/static"], interp);
    assert_eq!((code, out.as_str()), (0, "static hello\n"), "stderr: {err}");

    // Dynamic, through the stand-in dyld: one line per check.
    let (code, out, err) = boot(&root, &["/bin/probe", "first-arg"], interp);
    eprintln!("{out}{err}");
    let clock = format!("clock={clock}");
    let want = [
        "argc=2",
        "argv1=first-arg",
        "apple0=executable_path=/bin/probe",
        "ptr_munge=1",
        "stack_guard_page=1",
        "ostype=Darwin",
        "machine=x86_64",
        "pagesize=4096",
        "sysctl_unknown_errno=2",
        // PID 1 is launchd's: the first process is 2 to a Darwin task.
        "pid=2",
        "commpage=1",
        "commpage_ncpus=1",
        "commpage_caps=1",
        "read=probe-data",
        "fstat_size=11",
        "fstat_mode=33188", // 0o100644
        "stat_size=11",
        "enoent=2",
        "dirents=7",
        "indirect_stack_arg=1",
        "task_self=259", // 0x103
        "reply_port_ok=1",
        "timebase_kr=0",
        "timebase=1001",
        "abstime_monotonic=1",
        "abstime_agrees=1",
        "abstime_advances=1",
        clock.as_str(),
        "tsd=1",
        "machdep_unknown=4", // KERN_INVALID_ARGUMENT
        "mmap_aligned=1",
        "munmap_page=1",
        "vm_allocate_kr=0",
        "vm_aligned=1",
        "vm_deallocate_kr=0",
        "pipe=1",
        "fork=1",
        "bsdthread_register=1",
        "thread=1",
        "tsd_kept=1",
        "sigaction=1",
        "signal=1",
        "signal_frame=1",
        "sigreturn_fpu=1",
        "segv=1",
        "segv_code=1",       // SEGV_MAPERR
        "sigmask=536870912", // 1 << 29: SIGUSR1 (30)
        "rlimit_nofile_ok=1",
        "ulock_wake=2",
        // psynch: libpthread's mutexes, read/write locks and condition
        // variables, as its kernel half answers them.
        "mutexdrop=0",
        "mutexwait=771",       // its sequence, K and E
        "mutexwait_fair=771",  // the drop made for the waiter after its U
        "rw_unlock_kept=517",  // the unlock's own L: kept for its waiter
        "rw_wrlock=259",       // one grant, K and E
        "rw_rdlock=256",       // one grant
        "rw_overlap=320",      // one more, with M
        "rw_as_mutex=10022",   // EINVAL
        "rw_longrdlock=10003", // ESRCH
        "rw_downgrade=0",
        "rw_unlock2=10045", // ENOTSUP
        "cvwait_signaled=256",
        "cvwait_no_place=10022",
        "cvclrprepost=0",
        // The spawned child's line, and its exit status.
        "static hello",
        "spawn=1",
        "spawn_enoent=2",
        "no_child_errno=10", // ECHILD
        "hello from darwin",
    ];
    let lines: Vec<&str> = out.lines().collect();
    for w in want {
        assert!(
            lines.contains(&w),
            "missing `{w}` in:\n{out}\nstderr: {err}"
        );
    }
    // The probe ends by `execve` of the static program: its line again,
    // and its exit code.
    assert!(out.ends_with("hello from darwin\nstatic hello\n"), "{out}");
    assert_eq!(code, 0, "{out}{err}");

    // The socket calls: the same answers as an arm64 task gets.
    let (code, out, err) = boot(&root, &["/bin/sockets"], interp);
    eprintln!("{out}{err}");
    super::check_socket_lines(code, &out, &err);

    // Another task through its port: its memory and its registers
    // (`x86_THREAD_STATE64`).
    let (code, out, err) = boot(&root, &["/bin/taskport"], interp);
    eprintln!("{out}{err}");
    super::check_taskport_lines(code, &out, &err);

    // A fault told to the task's exception handler first.
    let (code, out, err) = boot(&root, &["/bin/excport"], interp);
    eprintln!("{out}{err}");
    super::check_excport_lines(code, &out, &err);

    // A port's queue limit.
    let (code, out, err) = boot(&root, &["/bin/qport"], interp);
    eprintln!("{out}{err}");
    super::check_lines(super::QPORT_LINES, code, &out, &err);

    // The machine as the host port tells it, and its clocks.
    let (code, out, err) = boot(&root, &["/bin/host"], interp);
    eprintln!("{out}{err}");
    super::check_lines(super::HOST_LINES, code, &out, &err);
}

#[test]
fn x86_64_darwin_programs_run_on_rsemu() {
    programs_run("x86-rsemu", true, "coarse");
}

#[test]
fn x86_64_darwin_programs_run_on_kvm() {
    let forced = std::env::var_os("NIXVM_INTERP").is_some_and(|v| !v.is_empty() && v != "0");
    if !matches!(nixvm::vcpu::kvm_status(), nixvm::vcpu::KvmStatus::Usable) || forced {
        eprintln!("no KVM here (or NIXVM_INTERP is set) for x86-64 Darwin programs; skipping");
        return;
    }
    programs_run("x86-kvm", false, "tsc");
}
