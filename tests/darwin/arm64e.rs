//! arm64e Darwin programs — code that signs and authenticates pointers — on
//! rsemu's AArch64 core, which is how they run off a Mac (docs/darwin.md,
//! milestone 4). Always on the software CPU, whatever the host has: its
//! pointer authentication is the architected one (QARMA5, with FEAT_FPAC),
//! and the kernel signs with it too.
//!
//! `pauth.c` is run three ways (every key, return addresses only, no key:
//! an arm64e program, and an arm64 one behind an arm64e and an arm64
//! `dyld`), with a synthetic shared cache whose authenticated pointers the
//! kernel signs; `probe.c` is run as arm64e and must say what it says as
//! arm64. `tstate.c` reads and sets thread state, signed for an arm64e
//! thread and plain for another, and `excport.c` — the exception messages
//! of tests/darwin.rs — answers as arm64e with the state it was told
//! signed.
//!
//! The programs are built when the test runs, as tests/darwin.rs builds its
//! own. `ld64.lld` (LLVM 20) links arm64e code but leaves the image's CPU
//! subtype plain arm64 and takes no authenticated pointers in data
//! (`ARM64_RELOC_AUTHENTICATED_POINTER`), so the programs sign every pointer
//! at run time and the test sets the subtype. A clang that can't target
//! arm64e at all leaves the hand-written instructions of `pauth.c`, run in
//! an arm64e image all the same; the test says so.

use std::path::{Path, PathBuf};
use std::process::Command;

use nixvm::Sandbox;
use nixvm::abi::Arch;

use super::{Capture, TempDir, assemble, run, src, thread_image, toolchain};

/// `CPU_SUBTYPE_ARM64E`, with the flag saying the image names its
/// pointer-authentication ABI version (0).
const ARM64E: u32 = 0x8000_0002;

/// Where `pauth.c` expects the synthetic shared cache, and where its
/// mappings go.
const CACHE_FILE: &str = "System/Library/dyld/dyld_shared_cache_arm64e";
const CACHE_BASE: u64 = 0x1_8000_0000;

/// Make `image` (a Mach-O file) an arm64e one.
fn set_arm64e(image: &mut [u8]) {
    image[8..12].copy_from_slice(&ARM64E.to_le_bytes());
}

/// Whether `clang` compiles C for arm64e; if not, what it said.
fn targets_arm64e(clang: &Path, dir: &Path) -> Result<(), String> {
    let c = dir.join("arm64e-check.c");
    std::fs::write(&c, "int f(int (*g)(int)) { return g(1); }\n").unwrap();
    let out = Command::new(clang)
        .args(["-target", "arm64e-apple-macos13", "-c"])
        .arg(&c)
        .arg("-o")
        .arg(dir.join("arm64e-check.o"))
        .output()
        .map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

/// Build `file` (C, freestanding, entered at `main` by the stand-in dyld)
/// as `out`: arm64e code if `code_e`, an arm64e image if `image_e`.
fn program(
    clang: &Path,
    ld: &Path,
    dir: &Path,
    file: &str,
    code_e: bool,
    image_e: bool,
    out: &Path,
) {
    let (target, arch) = if code_e {
        ("arm64e-apple-macos13", "arm64e")
    } else {
        ("arm64-apple-macos13", "arm64")
    };
    let obj = dir.join(format!("{file}.{arch}.o"));
    run(Command::new(clang)
        .args([
            "-target",
            target,
            "-ffreestanding",
            "-fno-builtin",
            "-fno-stack-protector",
            "-fno-stack-check",
            "-O1",
            "-c",
        ])
        .arg(src(file))
        .arg("-o")
        .arg(&obj));
    run(Command::new(ld)
        .args([
            "-arch",
            arch,
            "-platform_version",
            "macos",
            "13.0",
            "13.0",
            "-e",
            "_main",
            "-o",
        ])
        .arg(out)
        .arg(&obj));
    if image_e {
        let mut image = std::fs::read(out).unwrap();
        set_arm64e(&mut image);
        std::fs::write(out, image).unwrap();
    }
}

/// A shared cache in miniature, as `pauth.c` maps it: a read-only 16 KiB
/// mapping holding version 3 slide info at 0x100, then a two-page data
/// mapping whose first page chains a plain pointer and four authenticated
/// ones (IA and DA with a plain diversity, IA and DB with the address
/// blended in) and whose second has none.
fn cache_file() -> Vec<u8> {
    let mut f = vec![0u8; 0xC000];
    f[..16].copy_from_slice(b"dyld_v1  arm64e\0");
    let put =
        |f: &mut Vec<u8>, at: usize, bytes: &[u8]| f[at..at + bytes.len()].copy_from_slice(bytes);
    // dyld_cache_slide_info3: version, page_size, page_starts_count, (pad),
    // auth_value_add, page_starts[].
    put(&mut f, 0x100, &3u32.to_le_bytes());
    put(&mut f, 0x104, &0x4000u32.to_le_bytes());
    put(&mut f, 0x108, &2u32.to_le_bytes());
    put(&mut f, 0x110, &CACHE_BASE.to_le_bytes());
    put(&mut f, 0x118, &16u16.to_le_bytes());
    put(&mut f, 0x11a, &0xFFFFu16.to_le_bytes());
    // A plain pointer: 51 bits of value, then the words to the next link.
    let plain = |value: u64, next: u64| value | next << 51;
    // An authenticated one: the target's offset from the cache, the
    // diversity, whether the address is blended in, the key, the next link.
    let auth = |offset: u64, diversity: u64, address: u64, key: u64, next: u64| {
        1 << 63 | next << 51 | key << 49 | address << 48 | diversity << 32 | offset
    };
    let data = 0x4000;
    let links = [
        (2, plain(CACHE_BASE + 0x1234, 1)),
        (3, auth(0x4abc0, 0x1111, 0, 0, 6)),
        (9, auth(0x4abc0, 0x3333, 1, 0, 1)),
        (10, auth(0x4abc8, 0x2222, 0, 2, 10)),
        (20, auth(0x4abd0, 0x4444, 1, 3, 0)),
    ];
    for (word, link) in links {
        put(&mut f, data + word * 8, &link.to_le_bytes());
    }
    put(&mut f, data + 0x4000, b"2nd page");
    f
}

/// A root with `/bin/pauth` (and `/bin/probe` when `probe`) behind a
/// stand-in `/usr/lib/dyld`: arm64e code, an arm64e image and an arm64e
/// dynamic linker as asked.
fn build_root(
    clang: &Path,
    ld: &Path,
    dir: &Path,
    name: &str,
    (dyld_e, code_e, image_e): (bool, bool, bool),
    probe: bool,
) -> PathBuf {
    let root = dir.join(name);
    for d in [
        "bin",
        "usr/lib",
        "etc",
        "probe-dir",
        "tmp",
        "System/Library/dyld",
    ] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    // The stand-in dyld's code has nothing to sign; what makes it an arm64e
    // dynamic linker to the kernel is its header.
    let mut dyld = thread_image(7, 0, &assemble(clang, "dyld.S", dir));
    if dyld_e {
        set_arm64e(&mut dyld);
    }
    std::fs::write(root.join("usr/lib/dyld"), dyld).unwrap();
    program(
        clang,
        ld,
        dir,
        "pauth.c",
        code_e,
        image_e,
        &root.join("bin/pauth"),
    );
    if probe {
        program(
            clang,
            ld,
            dir,
            "probe.c",
            code_e,
            image_e,
            &root.join("bin/probe"),
        );
        std::fs::write(root.join("etc/darwin-probe"), "probe-data\n").unwrap();
        std::fs::write(root.join("probe-dir/alpha"), "").unwrap();
        std::fs::write(root.join("probe-dir/beta"), "").unwrap();
    }
    std::fs::write(root.join(CACHE_FILE), cache_file()).unwrap();
    root
}

/// Run `argv` in `root` on rsemu's core, whatever the host: (exit code,
/// stdout, stderr).
fn boot(root: &Path, argv: &[&str]) -> (i32, String, String) {
    let (out, err) = (Capture::default(), Capture::default());
    let outcome = Sandbox::builder()
        .arch(Arch::Aarch64)
        .prefer_interp(true)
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

/// What `pauth.c` must print in a mode: `keys` 2 for every key (an arm64e
/// image), 1 for the B instruction key alone (an arm64 one behind an arm64e
/// dyld), 0 for none; `code_e` when the compiler made arm64e code.
fn expected(keys: u8, code_e: bool) -> Vec<String> {
    let (all, some) = (u8::from(keys == 2), u8::from(keys >= 1));
    let mut want: Vec<String> = vec![
        format!("arm64e={}", u8::from(code_e)),
        format!("arm64e_abi={all}"),
        // The CPU is the same in every mode: rsemu's, with FEAT_PAuth2,
        // FEAT_FPAC and FEAT_FPACCOMBINE.
        "feat_pauth=1".into(),
        "feat_pauth2=1".into(),
        "feat_fpac=1".into(),
        "feat_fpaccombine=1".into(),
        "ptrauth=1".into(),
        "commpage_pauth=1".into(),
        format!("sign_ia={all}"),
        format!("sign_ib={some}"),
        format!("sign_da={all}"),
        format!("sign_db={all}"),
        "sound_ia=1".into(),
        "sound_ib=1".into(),
        "sound_da=1".into(),
        "sound_db=1".into(),
        "pacga=1".into(),
        // The kernel's pointers: signed for an arm64e process, plain
        // otherwise, right either way.
        "map_cache=0".into(),
        "region_base=1".into(),
        "cache=1".into(),
        "fork=1".into(),
        "bsdthread_register=1".into(),
        "thread=1".into(),
        "thread_signed=1".into(),
        "sigaction=1".into(),
        "signal=1".into(),
        "signal_state=1".into(),
        "signal_kept=1".into(),
        "spawn=1".into(),
        "keys_kept=1".into(),
        "pauth done".into(),
    ];
    // A new image's B instruction key is its own, where there are keys.
    let calls = if code_e { " calls=1" } else { "" };
    let ib_same = u8::from(keys == 0);
    for how in ["spawned", "execed"] {
        want.push(format!(
            "{how} ia_same=1 da_same=1 db_same=1 ib_same={ib_same} region=1 sound=1{calls}"
        ));
    }
    if keys >= 1 {
        want.extend(
            [
                "tbi=1",
                // An authentication that fails: SIGBUS (10), BUS_ADRALN,
                // at the instruction, a PAC Fail exception (class 0x1C)
                // naming the B instruction key.
                "fault_signal=10",
                "fault_code=1",
                "fault_at=1",
                "fault_class=28",
                "fault_key=1",
                "fault_resumed=1",
                "bad_return=10",
            ]
            .map(String::from),
        );
    }
    if keys == 2 {
        want.extend(["keys_differ=1", "tag_kept=1", "blraa=1", "ldraa=1"].map(String::from));
    }
    if code_e {
        want.extend(["returns=1", "fnptr=1", "fnptr_signed=1", "intrinsics=1"].map(String::from));
    }
    want
}

/// Pointer authentication end to end on the software CPU: `pauth.c` with
/// every key, with the B instruction key alone, and with none.
#[test]
fn arm64e_programs_sign_and_authenticate_on_rsemu() {
    let Some((clang, ld)) = toolchain() else {
        return;
    };
    let dir = TempDir::new("arm64e");
    // arm64e code if the compiler makes it; otherwise the hand-written
    // instructions alone, in an arm64e image.
    let code_e = match targets_arm64e(&clang, &dir.0) {
        Ok(()) => true,
        Err(why) => {
            eprintln!(
                "{} can't build arm64e objects ({why}): running only the hand-written PAC \
                 instructions of pauth.c, in an arm64e image",
                clang.display()
            );
            false
        }
    };
    // (dyld is arm64e, the code is, the image is), and the keys that gives.
    let modes = [
        ("full", (true, code_e, true), 2),
        ("rop", (true, false, false), 1),
        ("none", (false, false, false), 0),
    ];
    for (mode, how, keys) in modes {
        let root = build_root(&clang, &ld, &dir.0, mode, how, false);
        let (code, out, err) = boot(&root, &["/bin/pauth", mode]);
        eprintln!("--- {mode}\n{out}{err}");
        let lines: Vec<&str> = out.lines().collect();
        for w in expected(keys, how.1) {
            assert!(
                lines.contains(&w.as_str()),
                "{mode}: missing `{w}` in:\n{out}\nstderr: {err}"
            );
        }
        assert_eq!(code, 0, "{mode}: {out}{err}");
    }
}

/// `probe.c` — every call tests/darwin.rs checks — built as arm64e says
/// what it says built as arm64, on the same CPU.
#[test]
fn the_probe_runs_as_arm64e_on_rsemu() {
    let Some((clang, ld)) = toolchain() else {
        return;
    };
    let dir = TempDir::new("arm64e-probe");
    if let Err(why) = targets_arm64e(&clang, &dir.0) {
        eprintln!(
            "{} can't build arm64e objects ({why}); skipping the arm64e probe",
            clang.display()
        );
        return;
    }
    let arm64 = build_root(&clang, &ld, &dir.0, "arm64", (false, false, false), true);
    let arm64e = build_root(&clang, &ld, &dir.0, "arm64e", (true, true, true), true);
    let (code, plain, err) = boot(&arm64, &["/bin/probe", "first-arg"]);
    assert_eq!(code, 0, "arm64: {plain}{err}");
    let (code, signed, err) = boot(&arm64e, &["/bin/probe", "first-arg"]);
    eprintln!("{signed}{err}");
    assert_eq!(code, 0, "arm64e: {signed}{err}");
    assert!(
        plain.lines().count() > 200 && plain.ends_with("hello from darwin\n"),
        "{plain}"
    );
    for (a, b) in plain.lines().zip(signed.lines()) {
        assert_eq!(a, b, "arm64 and arm64e disagree");
    }
    assert_eq!(plain.lines().count(), signed.lines().count());
}

/// A root with `/bin/tstate` and `/bin/excport` behind the stand-in dyld:
/// arm64e all three, or arm64.
fn state_root(clang: &Path, ld: &Path, dir: &Path, name: &str, e: bool) -> PathBuf {
    let root = dir.join(name);
    for d in ["bin", "usr/lib"] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    let mut dyld = thread_image(7, 0, &assemble(clang, "dyld.S", dir));
    if e {
        set_arm64e(&mut dyld);
    }
    std::fs::write(root.join("usr/lib/dyld"), dyld).unwrap();
    for name in ["tstate", "excport"] {
        let out = root.join("bin").join(name);
        program(clang, ld, dir, &format!("{name}.c"), e, e, &out);
    }
    root
}

/// A thread's registers through its port and in an exception message:
/// signed for a thread that authenticates its pointers (an arm64e
/// program's) as XNU signs them, and authenticated when they are set;
/// plain for one that doesn't.
#[test]
fn thread_state_is_signed_for_arm64e_on_rsemu() {
    let Some((clang, ld)) = toolchain() else {
        return;
    };
    let dir = TempDir::new("arm64e-state");
    if let Err(why) = targets_arm64e(&clang, &dir.0) {
        eprintln!(
            "{} can't build arm64e objects ({why}); skipping the arm64e thread state",
            clang.display()
        );
        return;
    }
    // (The flags: the kernel signed pc and lr, 4 | 8; or nothing is
    // signed, 1. A pc nothing signed is one a thread with keys faults at.)
    for (mode, e, flags, unsigned) in [("arm64e", true, 12, 1000), ("arm64", false, 1, 78)] {
        let root = state_root(&clang, &ld, &dir.0, mode, e);
        let (code, out, err) = boot(&root, &["/bin/tstate"]);
        eprintln!("--- {mode}\n{out}{err}");
        let lines: Vec<&str> = out.lines().collect();
        for w in [
            "own=1".to_string(),
            format!("own_flags={flags}"),
            "own_sealed=1".into(),
            "other=1".into(),
            format!("other_flags={flags}"),
            "other_sealed=1".into(),
            "set=0".into(),
            "sent_exit=77".into(),
            "set_unsigned=0".into(),
            format!("unsigned_exit={unsigned}"),
            "done".into(),
        ] {
            assert!(
                lines.contains(&w.as_str()),
                "{mode}: missing `{w}` in:\n{out}\nstderr: {err}"
            );
        }
        assert_eq!(code, 0, "{mode}: {out}{err}");
        // The exception messages, their state told and answered signed.
        let (code, out, err) = boot(&root, &["/bin/excport"]);
        eprintln!("--- {mode} excport\n{out}{err}");
        super::check_excport_lines(code, &out, &err);
    }
}

/// Run one of tests/darwin.rs's real-root tests with its guests on rsemu's
/// core, whatever the host has: on a Mac, the arm64e userland the
/// hypervisor runs, signing with the software CPU's algorithm instead of
/// the host's. (It says "skipping" itself without `NIXVM_DARWIN_ROOT`.)
fn on_rsemu(test: fn()) {
    super::SOFT_CPU.set(true);
    let started = std::time::Instant::now();
    test();
    eprintln!("on rsemu's core: {:.1?}", started.elapsed());
}

/// [`super::a_macos_root_runs_echo`] on the software CPU: the real `dyld`
/// and arm64e shared cache, `/bin/echo`, `ls /`, `uname -a` and `sh -c`.
#[test]
fn rsemu_runs_echo_on_a_macos_root() {
    on_rsemu(super::a_macos_root_runs_echo);
}

/// [`super::a_macos_root_runs_pipelines`] on the software CPU: shells,
/// `fork`, `execve`, pipes and background jobs.
#[test]
fn rsemu_runs_pipelines_on_a_macos_root() {
    on_rsemu(super::a_macos_root_runs_pipelines);
}

/// Run `argv` in `root` on the host's CPU for Darwin guests (the
/// hypervisor on a Mac under `scripts/hvf-itest.sh`) and on rsemu's core:
/// both must end alike and say the same. What they said.
fn on_both(root: &Path, argv: &[&str]) -> String {
    let mem = 1 << 30;
    super::SOFT_CPU.set(false);
    let (code, out, err) = super::boot_with(root, argv, mem);
    assert_eq!(code, 0, "{argv:?} on the host's CPU: {out}{err}");
    super::SOFT_CPU.set(true);
    let started = std::time::Instant::now();
    let (soft_code, soft_out, soft_err) = super::boot_with(root, argv, mem);
    eprintln!("{argv:?} on rsemu's core: {:.1?}", started.elapsed());
    assert_eq!(
        (soft_code, soft_out.as_str()),
        (code, out.as_str()),
        "{argv:?}: rsemu's core and the host's CPU disagree; stderr: {soft_err}"
    );
    out
}

/// Tools of a real macOS userland (`NIXVM_DARWIN_ROOT`, as
/// [`super::a_macos_root_runs_echo`]) say on rsemu's core what they say on
/// the host's CPU: arithmetic in integers and floating point, the SHA and
/// AES instructions (`openssl`), compression, sorting and searching, three
/// more shells, the process table. (None of these needs `CASP` or
/// `DC ZVA`, which rsemu's core lacks: see the ignored tests below.)
#[test]
fn rsemu_and_the_host_cpu_agree_on_a_macos_root() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    let aes = "echo secret | /usr/bin/openssl enc -aes-128-cbc \
               -K 000102030405060708090a0b0c0d0e0f -iv 0f0e0d0c0b0a09080706050403020100 \
               | /usr/bin/xxd -p";
    let awk = r#"BEGIN{printf "%.12f %d %s\n", atan2(1,1)*4, 2^31, substr("hello",2,3)}"#;
    let cases: &[&[&str]] = &[
        &["/usr/bin/find", "/usr/share/man/man1", "-name", "ls*"],
        &["/bin/ps", "-axo", "pid=,ppid=,command="],
        &[
            "/usr/sbin/sysctl",
            "kern.ostype",
            "hw.pagesize",
            "hw.optional.arm.FEAT_LSE",
        ],
        &["/usr/bin/awk", awk],
        &["/usr/bin/dc", "-e", "2 100 ^ p"],
        &[
            "/bin/sh",
            "-c",
            "echo '2^200; scale=30; sqrt(2); e(1)' | /usr/bin/bc -l",
        ],
        &[
            "/usr/bin/sqlite3",
            ":memory:",
            "select 6*7, sqrt(2.0), upper('abc');",
        ],
        &["/usr/bin/units", "1 mile", "km"],
        &["/usr/bin/openssl", "dgst", "-sha1", "/etc/shells"],
        &["/usr/bin/openssl", "dgst", "-sha256", "/etc/shells"],
        &["/usr/bin/openssl", "dgst", "-sha512", "/etc/shells"],
        &["/bin/sh", "-c", aes],
        &["/sbin/md5", "-s", "abc"],
        &["/usr/bin/cksum", "/etc/services"],
        &[
            "/bin/sh",
            "-c",
            "/usr/bin/bzip2 -c /etc/shells | /usr/bin/bunzip2 | /usr/bin/cksum",
        ],
        &["/usr/bin/base64", "-i", "/etc/shells"],
        &["/usr/bin/od", "-c", "/etc/shells"],
        &["/usr/bin/sort", "-r", "/etc/shells"],
        &["/usr/bin/sed", "-n", "1,3p", "/etc/services"],
        &["/usr/bin/grep", "-c", "root", "/etc/passwd"],
        &["/usr/bin/file", "/bin/ls"],
        &["/usr/bin/iconv", "-l"],
        &["/usr/bin/id"],
        &["/bin/ksh", "-c", "echo $((2**10))"],
        &["/bin/csh", "-c", "echo csh"],
        &["/bin/dash", "-c", "echo dash"],
    ];
    let mut ran = 0;
    for argv in cases {
        if !root.join(argv[0].trim_start_matches('/')).exists() {
            eprintln!("no {} in this root; skipping it", argv[0]);
            continue;
        }
        let out = on_both(root, argv);
        assert!(!out.is_empty(), "{argv:?} said nothing");
        ran += 1;
    }
    assert!(ran > 10, "only {ran} of the tools are in this root");
}

/// `tests/darwin/signals.c`, `procs.c`, `ports.c`, `tasks.c`, `exc.c`,
/// `cold.c` and `events.c` — signal handlers and their frames, `fork`,
/// `posix_spawn`, process groups, Mach messages between processes and the
/// port notifications, one task reading and changing another's memory and
/// registers through its port, faults told to exception ports,
/// kqueue's process, signal and file events, libdispatch sources (those
/// whose first event comes while their process sleeps too) — built by the
/// Mac's own clang as arm64e and as arm64, say on rsemu's core what they
/// say on the hypervisor (`NIXVM_DARWIN_ROOT=/` on a Mac; skipping
/// elsewhere).
#[test]
fn rsemu_and_the_host_cpu_agree_on_signals_and_processes() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    if root != "/" || !cfg!(target_os = "macos") {
        eprintln!(
            "signals.c is built against the Mac's own SDK: needs NIXVM_DARWIN_ROOT=/ on a Mac; skipping"
        );
        return;
    }
    let dir = TempDir::new("arm64e-signals");
    for (name, last) in [
        ("signals", "done"),
        ("procs", "done"),
        ("ports", "done"),
        ("tasks", "done"),
        ("exc", "done"),
        ("cold", "done"),
        ("events", "dispatch vnode=1"),
    ] {
        let exe = dir.0.join(name);
        for arch in ["arm64e", "arm64"] {
            run(Command::new("clang")
                .args(["-arch", arch, "-O1", "-o"])
                .arg(&exe)
                .arg(src(&format!("{name}.c"))));
            let out = on_both(Path::new("/"), &[exe.to_str().unwrap()]);
            assert_eq!(out.lines().last(), Some(last), "{name} {arch}: {out}");
        }
    }
}

// The real-root tests rsemu's core doesn't pass yet, to run with
// `--ignored` when it may: what stops each is in its reason.

/// [`super::a_macos_root_runs_dispatch_tools`] on the software CPU.
#[test]
#[ignore = "rsemu's AArch64 core has no CASP (sw_vers, date, plutil)"]
fn rsemu_runs_dispatch_tools_on_a_macos_root() {
    on_rsemu(super::a_macos_root_runs_dispatch_tools);
}

/// [`super::threads_and_dispatch_run_on_a_macos_root`] on the software CPU.
#[test]
#[ignore = "rsemu's AArch64 core has no CASP (libpthread's read/write locks)"]
fn rsemu_runs_threads_and_dispatch_on_a_macos_root() {
    on_rsemu(super::threads_and_dispatch_run_on_a_macos_root);
}

/// [`super::a_macos_root_runs_file_tools`] on the software CPU.
#[test]
#[ignore = "rsemu's AArch64 core has no CASP (mount, ls -l, tar)"]
fn rsemu_runs_file_tools_on_a_macos_root() {
    on_rsemu(super::a_macos_root_runs_file_tools);
}

/// [`super::a_macos_root_lists_processes`] on the software CPU.
#[test]
#[ignore = "rsemu's AArch64 core has no CASP (zsh)"]
fn rsemu_lists_processes_on_a_macos_root() {
    on_rsemu(super::a_macos_root_lists_processes);
}

/// [`super::a_macos_root_runs_the_command_line_tools`] on the software CPU.
#[test]
#[ignore = "rsemu's AArch64 core has no CASP (the xcrun shims)"]
fn rsemu_runs_the_command_line_tools_on_a_macos_root() {
    on_rsemu(super::a_macos_root_runs_the_command_line_tools);
}

/// [`super::signals_and_processes_run_on_a_macos_root`] on the software
/// CPU. (All of it but `netsrc.c` passes:
/// [`rsemu_and_the_host_cpu_agree_on_signals_and_processes`].)
#[test]
#[ignore = "rsemu's AArch64 core has no CASP (netsrc.c: getaddrinfo of a name no resolver answers)"]
fn rsemu_runs_signals_and_processes_on_a_macos_root() {
    on_rsemu(super::signals_and_processes_run_on_a_macos_root);
}
