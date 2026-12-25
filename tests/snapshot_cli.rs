//! Snapshots asked of a running machine from outside it (docs/snapshot.md
//! § 5, § 8): `nixvm run --control`'s socket (a live snapshot while the
//! guest waits on its stdin, CPUs and memory changed, the machine stopped and
//! moved over a pipe into `nixvm restore -` in another process, a restored
//! machine controlled in turn), and the library's side of the same:
//! `Sandbox`'s controller, `Sandbox::restore`, and the snapshot a failing
//! run leaves (`snapshot_on_failure`) read back offline.
//!
//! The guest is `tests/guest/snap_stdin.c`, built with `gcc -static`; the
//! tests skip themselves (saying so) without it.
//!
//! And what a build tool does with a process that fails inside a run (§ 8):
//! the snapshot nixvm takes of the machine as any process crashes
//! (`snapshot_on_process_failure`), its filters and limit, what
//! `snapshot info` says of it, and the ELF core dump of the process made
//! from it (`snapshot core`), read back with a real debugger when one is
//! installed. Their guest is `tests/snapshot/crash.c`, built for x86-64,
//! i386 and aarch64 (each skipped, saying so, without its compiler).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use nixvm::kernel::RestoreOptions;
use nixvm::sandbox::{Capture, LimitHit, ProcessFailures, ProcessSnapshots, RunOutcome, Sandbox};
use nixvm::snapshot::core::{CoreInfo, CoreOptions, write_core};
use nixvm::snapshot::report;

const NIXVM: &str = env!("CARGO_BIN_EXE_nixvm");

/// The directory the guest is built in (`/work` in the guest); `None`
/// (after saying why) without gcc.
fn guest_dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("snapshot_cli");
        std::fs::create_dir_all(&dir).unwrap();
        let out = Command::new("gcc")
            .args(["-static", "-O1", "-w", "-o"])
            .arg(dir.join("snap_stdin"))
            .arg("tests/guest/snap_stdin.c")
            .output();
        match out {
            Ok(o) if o.status.success() => Some(dir),
            Ok(o) => {
                eprintln!(
                    "skipping: can't build snap_stdin: {}",
                    String::from_utf8_lossy(&o.stderr)
                );
                None
            }
            Err(e) => {
                eprintln!("skipping: no gcc: {e}");
                None
            }
        }
    })
    .as_deref()
}

/// A guest booted with only the CPU features every backend has, so its
/// snapshots restore on the interpreter too.
fn setup_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        nixvm::env::Env::from_process()
            .with("NIXVM_CPU", "baseline")
            .install();
    });
}

/// A fresh scratch path for this test.
fn scratch(name: &str) -> PathBuf {
    let p = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("snapshot_cli")
        .join(format!("{name}.{}", std::process::id()));
    let _ = std::fs::remove_file(&p);
    p
}

/// A child's stdout, line by line, as it comes.
struct Lines {
    rx: mpsc::Receiver<String>,
    seen: Vec<String>,
}

impl Lines {
    fn of(child: &mut Child) -> Self {
        let out = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for l in BufReader::new(out).lines() {
                let Ok(l) = l else { break };
                if tx.send(l).is_err() {
                    break;
                }
            }
        });
        Self {
            rx,
            seen: Vec::new(),
        }
    }

    /// Wait for line `want`.
    fn wait_for(&mut self, want: &str) {
        let end = Instant::now() + Duration::from_secs(60);
        while !self.seen.iter().any(|l| l == want) {
            let left = end.saturating_duration_since(Instant::now());
            match self.rx.recv_timeout(left) {
                Ok(l) => self.seen.push(l),
                Err(e) => panic!("no line {want:?} ({e}); saw {:?}", self.seen),
            }
        }
    }

    /// Everything until the end.
    fn rest(mut self) -> Vec<String> {
        while let Ok(l) = self.rx.recv_timeout(Duration::from_secs(60)) {
            self.seen.push(l);
        }
        self.seen
    }
}

/// `nixvm ctl --control sock <words>`: its stdout, after checking it worked.
fn ctl(sock: &Path, words: &[&str]) -> String {
    let out = Command::new(NIXVM)
        .arg("ctl")
        .arg("--control")
        .arg(sock)
        .args(words)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "ctl {words:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Wait for the control socket at `sock` to be there.
fn wait_socket(sock: &Path) {
    let end = Instant::now() + Duration::from_secs(60);
    while !sock.exists() {
        assert!(Instant::now() < end, "no control socket {}", sock.display());
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The value of `key` in `nixvm ctl status`'s answer.
fn status_value(status: &str, key: &str) -> String {
    status
        .lines()
        .find_map(|l| l.strip_prefix(key).and_then(|v| v.strip_prefix(' ')))
        .unwrap_or_else(|| panic!("no {key} in {status}"))
        .to_string()
}

/// `nixvm run --control`: a snapshot taken live while the guest waits on its
/// stdin, CPUs and memory changed through the socket, and the machine
/// stopped and streamed into `nixvm restore -` in another process — a
/// migration over a pipe; then a restored machine is controlled through its
/// own socket.
#[test]
fn control_socket_snapshots_resizes_and_migrates_a_running_machine() {
    let Some(dir) = guest_dir() else { return };
    let sock = scratch("run.sock");
    let snap = scratch("live.nxs");
    let mut run = Command::new(NIXVM)
        .args(["run", "--empty-root", "--control"])
        .arg(&sock)
        .args([
            "--cpus",
            "1",
            "--max-cpus",
            "2",
            "--mem",
            "256M",
            "--max-mem",
            "512M",
        ])
        .arg("--workdir")
        .arg(dir)
        .args(["--", "/work/snap_stdin"])
        .env("NIXVM_CPU", "baseline")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = run.stdin.take().unwrap();
    let mut lines = Lines::of(&mut run);
    lines.wait_for("ready");
    wait_socket(&sock);
    stdin.write_all(b"one\n").unwrap();
    lines.wait_for("got: one");

    // The socket is the caller's alone.
    let mode =
        std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(&sock).unwrap().permissions());
    assert_eq!(mode & 0o777, 0o600);

    let st = ctl(&sock, &["status"]);
    assert_eq!(status_value(&st, "running"), "yes", "{st}");
    assert_eq!(status_value(&st, "cpus"), "1", "{st}");
    assert_eq!(status_value(&st, "max-cpus"), "2", "{st}");
    ctl(&sock, &["set-cpus", "2"]);
    ctl(&sock, &["set-memory", "384M"]);
    let st = ctl(&sock, &["status"]);
    assert_eq!(status_value(&st, "cpus"), "2", "{st}");
    assert_eq!(
        status_value(&st, "memory"),
        (384u64 << 20).to_string(),
        "{st}"
    );
    // Beyond what it has room for: refused, nothing changes.
    let out = Command::new(NIXVM)
        .args(["ctl", "--control"])
        .arg(&sock)
        .args(["set-cpus", "3"])
        .output()
        .unwrap();
    assert!(!out.status.success());

    // Live network configuration can be changed while all vCPUs are
    // paused, and the first snapshot must retain the result.
    ctl(&sock, &["pause"]);
    ctl(&sock, &["network", "allow", "example.org", "*.example.org"]);
    ctl(&sock, &["network", "link", "1450", "10.7.0.3/24"]);
    ctl(&sock, &["network", "dns", "9.9.9.9"]);
    let policy = ctl(&sock, &["network"]);
    assert_eq!(status_value(&policy, "network"), "allow");
    assert!(policy.contains("allow-host *.example.org\n"));
    assert_eq!(status_value(&policy, "link"), "1450 10.7.0.3/24");
    assert_eq!(status_value(&policy, "dns"), "9.9.9.9");
    ctl(&sock, &["resume"]);

    // A live snapshot, the guest blocked in a read of its stdin: served
    // promptly, never waiting for input.
    let t0 = Instant::now();
    let out = Command::new(NIXVM)
        .args(["snapshot", "take", "--control"])
        .arg(&sock)
        .arg(&snap)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", t0.elapsed());
    // Looked into offline: PID 1 waits in `read`, its child sleeps, the
    // build tree is in /tmp, the machine had 2 CPUs.
    let rep = report::report(BufReader::new(std::fs::File::open(&snap).unwrap())).unwrap();
    let p1 = rep.processes.iter().find(|p| p.pid == 1).unwrap();
    assert_eq!(p1.syscall.as_deref(), Some("read"), "{p1:?}");
    assert_eq!(p1.cwd, "/tmp/build");
    assert!(rep.processes.iter().any(|p| p.ppid == 1), "{rep:?}");
    assert_eq!(rep.manifest.ncpus, 2);
    let json = Command::new(NIXVM)
        .args(["snapshot", "info", "--json"])
        .arg(&snap)
        .output()
        .unwrap();
    let json = String::from_utf8_lossy(&json.stdout);
    assert!(json.contains("\"syscall\": \"read\""), "{json}");
    let ls = Command::new(NIXVM)
        .args(["snapshot", "ls"])
        .arg(&snap)
        .arg("/tmp/build")
        .output()
        .unwrap();
    let ls = String::from_utf8_lossy(&ls.stdout);
    assert!(
        ls.contains(" config.log") && ls.contains("latest -> config.log"),
        "{ls}"
    );

    // The machine carries on after it.
    stdin.write_all(b"two\n").unwrap();
    lines.wait_for("got: two");

    // Migration: stopped as it's snapshotted, streamed into another process
    // through a pipe, carried on there (its stdin: what follows the
    // snapshot on the pipe — nothing).
    let mut take = Command::new(NIXVM)
        .args(["snapshot", "take", "--stop", "--control"])
        .arg(&sock)
        .arg("-")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let restore = Command::new(NIXVM)
        .args(["restore", "-"])
        .stdin(Stdio::from(take.stdout.take().unwrap()))
        .output()
        .unwrap();
    assert!(take.wait().unwrap().success());
    let st = run.wait().unwrap();
    let mut err = String::new();
    run.stderr.take().unwrap().read_to_string(&mut err).unwrap();
    assert!(st.success(), "{err}");
    assert!(err.contains("stopped"), "{err}");
    assert_eq!(lines.rest(), ["ready", "got: one", "got: two"]);
    assert!(!sock.exists(), "the socket is removed when the run ends");
    assert_eq!(
        (
            restore.status.code(),
            String::from_utf8_lossy(&restore.stdout).as_ref()
        ),
        (Some(0), "eof\n"),
        "{}",
        String::from_utf8_lossy(&restore.stderr)
    );

    // The live snapshot restored on the interpreter, with a control socket
    // of its own: it reads on from its new stdin, and is stopped through it.
    let sock2 = scratch("restored.sock");
    let mut restored = Command::new(NIXVM)
        .args(["restore", "--interp", "--control"])
        .arg(&sock2)
        .arg(&snap)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin2 = restored.stdin.take().unwrap();
    let mut lines2 = Lines::of(&mut restored);
    wait_socket(&sock2);
    assert_eq!(status_value(&ctl(&sock2, &["status"]), "cpus"), "2");
    stdin2.write_all(b"three\n").unwrap();
    lines2.wait_for("got: three");
    assert_eq!(ctl(&sock2, &["network", "status"]), policy);
    ctl(&sock2, &["network", "none"]);
    assert_eq!(status_value(&ctl(&sock2, &["network"]), "network"), "none");
    ctl(&sock2, &["network", "host"]);
    assert_eq!(status_value(&ctl(&sock2, &["network"]), "network"), "host");
    ctl(&sock2, &["stop"]);
    let st = restored.wait().unwrap();
    assert!(st.success());
    assert_eq!(lines2.rest(), ["got: three"]);

    // A snapshot and the first guest input share one pipe. A later
    // handoff while waiting on that pipe must keep reading at its offset.
    let mut piped = Command::new(NIXVM)
        .args(["restore", "--interp", "--control"])
        .arg(&sock2)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = piped.stdin.take().unwrap();
    let mut output = Lines::of(&mut piped);
    let mut bytes = std::fs::read(&snap).unwrap();
    bytes.extend_from_slice(b"four\n");
    input.write_all(&bytes).unwrap();
    output.wait_for("got: four");
    for _ in 0..2 {
        let updated = ctl(&sock2, &["update", "restart"]);
        assert_eq!(status_value(&updated, "ram-transfer"), "shared");
        let worker = status_value(&updated, "host-pid");
        let cpu_fds = std::fs::read_dir(format!("/proc/{worker}/fd")).unwrap();
        assert!(
            !cpu_fds
                .flatten()
                .filter_map(|entry| std::fs::read_link(entry.path()).ok())
                .any(|p| p.to_string_lossy().contains("kvm"))
        );
    }
    input.write_all(b"five\n").unwrap();
    drop(input);
    assert!(piped.wait().unwrap().success());
    assert_eq!(output.rest(), ["got: four", "got: five", "eof"]);
    let _ = std::fs::remove_file(&snap);
}

/// The library's side: a snapshot of a running sandbox taken from another
/// thread while its guest waits on stdin (the run carries on), restored with
/// `Sandbox::restore` on the interpreter with another stdin.
#[test]
fn a_running_sandbox_is_snapshotted_from_another_thread_and_restored() {
    let Some(dir) = guest_dir() else { return };
    setup_env();
    let (reader, mut writer) = std::io::pipe().unwrap();
    let out = Capture::new();
    let sandbox = Sandbox::builder()
        .work_dir(dir)
        .command(["/work/snap_stdin"])
        .stdin(reader)
        .stdout(out.writer())
        .build();
    let ctl = sandbox.controller();
    assert!(!ctl.is_running());
    let run = std::thread::spawn(move || sandbox.execute().unwrap());
    assert!(ctl.wait_running(Duration::from_secs(60)));
    let end = Instant::now() + Duration::from_secs(60);
    while !out.text().contains("ready") {
        assert!(Instant::now() < end, "{}", out.text());
        std::thread::sleep(Duration::from_millis(10));
    }
    let snap = Capture::new();
    ctl.snapshot(snap.writer()).unwrap();
    writer.write_all(b"a\n").unwrap();
    drop(writer);
    let outcome = run.join().unwrap();
    assert!(outcome.success(), "{outcome:?}");
    assert_eq!(out.text(), "ready\ngot: a\neof\n");
    assert!(!ctl.is_running());
    assert!(ctl.snapshot(std::io::sink()).is_err());

    let out2 = Capture::new();
    let restored = Sandbox::restore(
        &snap.contents()[..],
        RestoreOptions::default().backend(nixvm::vcpu::interpreter(nixvm::Arch::X86_64).unwrap()),
    )
    .unwrap();
    assert_eq!(restored.backend(), "rsemu");
    let outcome = restored
        .stdin(std::io::Cursor::new(b"z\n".to_vec()))
        .stdout(out2.writer())
        .execute()
        .unwrap();
    assert!(outcome.success(), "{outcome:?}");
    assert_eq!(out2.text(), "got: z\neof\n");
}

/// A run that fails leaves a snapshot to look into (apkg-build's failure
/// reports): PID 1 exiting with a status, dying of a signal, a wall-time
/// limit; a run that succeeds leaves none.
#[test]
fn a_failing_run_leaves_an_inspectable_snapshot() {
    let Some(dir) = guest_dir() else { return };
    setup_env();
    let run = |input: &str, path: &Path, wall: Option<Duration>| {
        let mut b = Sandbox::builder()
            .work_dir(dir)
            .command(["/work/snap_stdin"])
            .stdin(std::io::Cursor::new(input.as_bytes().to_vec()))
            .snapshot_on_failure(path);
        if let Some(w) = wall {
            b = b.wall_time(w);
        }
        b.execute().unwrap()
    };
    let read =
        |path: &Path| report::report(BufReader::new(std::fs::File::open(path).unwrap())).unwrap();

    // Success: no snapshot, no file.
    let ok = scratch("ok.nxs");
    let outcome = run("fine\n", &ok, None);
    assert!(outcome.success());
    assert_eq!(outcome.snapshot, None);
    assert!(!ok.exists());

    // Exit status 3: PID 1 on its way out, its child still there, the build
    // tree readable.
    let failed = scratch("fail.nxs");
    let outcome = run("x\nfail\n", &failed, None);
    assert_eq!(outcome.exit_code, 3);
    assert_eq!(outcome.snapshot, Some(Ok(())));
    let rep = read(&failed);
    assert_eq!(rep.manifest.reason, "exit 3");
    let p1 = rep.processes.iter().find(|p| p.pid == 1).unwrap();
    assert_eq!(p1.exit.and_then(|e| e.code), Some(3));
    assert_eq!(p1.cmdline, ["/work/snap_stdin"]);
    assert!(p1.resident_bytes > 0);
    let names: Vec<String> = report::ls(
        BufReader::new(std::fs::File::open(&failed).unwrap()),
        "/tmp/build",
    )
    .unwrap()
    .unwrap()
    .into_iter()
    .map(|e| e.name)
    .collect();
    assert_eq!(names, ["config.log", "latest"]);
    let log = nixvm::snapshot::extract_file(
        BufReader::new(std::fs::File::open(&failed).unwrap()),
        "/tmp/build/config.log",
    )
    .unwrap()
    .unwrap();
    assert_eq!(log, b"checking for a working compiler... no\n");
    // Restored, it exits 3 again.
    let outcome = Sandbox::restore(
        BufReader::new(std::fs::File::open(&failed).unwrap()),
        RestoreOptions::default().backend(nixvm::vcpu::interpreter(nixvm::Arch::X86_64).unwrap()),
    )
    .unwrap()
    .execute()
    .unwrap();
    assert_eq!(outcome.exit_code, 3);

    // Killed by a signal (abort()).
    let aborted = scratch("abort.nxs");
    let outcome = run("abort\n", &aborted, None);
    assert_eq!(outcome.signal, Some(6));
    assert_eq!(outcome.snapshot, Some(Ok(())));
    let rep = read(&aborted);
    assert_eq!(rep.manifest.reason, "signal 6");
    let p1 = rep.processes.iter().find(|p| p.pid == 1).unwrap();
    assert_eq!(p1.exit.and_then(|e| e.signal), Some(6));

    // A wall-time limit.
    let timed = scratch("wall.nxs");
    let outcome = run("spin\n", &timed, Some(Duration::from_secs(1)));
    assert_eq!(outcome.limit, Some(LimitHit::WallTime));
    assert_eq!(outcome.snapshot, Some(Ok(())));
    assert_eq!(read(&timed).manifest.reason, "wall-time limit");

    // Into a writer of the embedder's.
    let buf = Capture::new();
    let outcome = Sandbox::builder()
        .work_dir(dir)
        .command(["/work/snap_stdin"])
        .stdin(std::io::Cursor::new(b"fail\n".to_vec()))
        .snapshot_on_failure_to(buf.writer())
        .execute()
        .unwrap();
    assert_eq!(outcome.snapshot, Some(Ok(())));
    assert_eq!(
        nixvm::snapshot::info(&buf.contents()[..])
            .unwrap()
            .manifest
            .reason,
        "exit 3"
    );

    for p in [failed, aborted, timed] {
        let _ = std::fs::remove_file(p);
    }
}

/// A KVM guest that saw AES-NI must be refused by a software CPU
/// without that extension, with the missing flag in the diagnostic.
#[test]
fn a_real_cpu_kvm_snapshot_is_refused_on_the_interpreter() {
    let Some(dir) = guest_dir() else { return };
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let flags: Vec<&str> = cpuinfo
        .lines()
        .find(|l| l.starts_with("flags"))
        .map(|l| l.split_whitespace().collect())
        .unwrap_or_default();
    if std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/kvm")
        .is_err()
        || !flags.contains(&"aes")
    {
        eprintln!("skipping: no KVM, or a CPU without AES-NI");
        return;
    }
    let sock = scratch("realcpu.sock");
    let snap = scratch("realcpu.nxs");
    let mut run = Command::new(NIXVM)
        .args(["run", "--empty-root", "--control"])
        .arg(&sock)
        .arg("--workdir")
        .arg(dir)
        .args(["--", "/work/snap_stdin"])
        .env_remove("NIXVM_CPU")
        .env_remove("NIXVM_INTERP")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stdin = run.stdin.take().unwrap();
    let mut lines = Lines::of(&mut run);
    lines.wait_for("ready");
    wait_socket(&sock);
    let out = Command::new(NIXVM)
        .args(["snapshot", "take", "--stop", "--control"])
        .arg(&sock)
        .arg(&snap)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    drop(stdin);
    let _ = run.wait();
    let restore = Command::new(NIXVM)
        .args(["restore", "--interp"])
        .arg(&snap)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&restore.stderr);
    assert!(!restore.status.success(), "restored: {err}");
    assert!(
        err.contains("CPU features") && err.contains("rsemu") && err.contains("aes"),
        "{err}"
    );
    let _ = std::fs::remove_file(&snap);
}

/// The listener, stdio and VM move twice, including an already paused
/// guest. The foreground command must still return the guest's exit code.
#[test]
fn live_update_preserves_the_running_machine() {
    use std::os::unix::fs::MetadataExt;
    let Some(dir) = guest_dir() else { return };
    let sock = scratch("update.sock");
    let snap = scratch("update.nxs");
    let mut run = Command::new(NIXVM)
        .args(["run", "--empty-root", "--control"])
        .arg(&sock)
        .args([
            "--cpus",
            "2",
            "--max-cpus",
            "4",
            "--mem",
            "128M",
            "--max-mem",
            "256M",
        ])
        .arg("--snapshot-on-failure")
        .arg(&snap)
        .arg("--workdir")
        .arg(dir)
        .args(["--", "/work/snap_stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = run.stdin.take().unwrap();
    let mut lines = Lines::of(&mut run);
    lines.wait_for("ready");
    let ino = std::fs::metadata(&sock).unwrap().ino();
    let mut pid = run.id().to_string();
    ctl(&sock, &["set-memory", "192M"]);
    ctl(&sock, &["network", "allow", "*.example.org"]);
    let net = ctl(&sock, &["network"]);
    for (paused, input) in [(false, "one"), (true, "two")] {
        if paused {
            ctl(&sock, &["pause"]);
        }
        let out = Command::new(NIXVM)
            .args(["update", "--restart", "--control"])
            .arg(&sock)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let reply = String::from_utf8(out.stdout).unwrap();
        assert_eq!(status_value(&reply, "supervisor-pid"), run.id().to_string());
        assert!(status_value(&reply, "pause-us").parse::<u64>().unwrap() > 0);
        let next = status_value(&reply, "host-pid");
        assert_ne!(pid, next);
        pid = next;
        assert_eq!(std::fs::metadata(&sock).unwrap().ino(), ino);
        let status = ctl(&sock, &["status"]);
        assert_eq!(status_value(&status, "host-pid"), pid);
        assert_eq!(
            status_value(&status, "supervisor-pid"),
            run.id().to_string()
        );
        let proc_status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap();
        assert!(proc_status.lines().any(|l| {
            l.strip_prefix("PPid:")
                .is_some_and(|p| p.trim() == run.id().to_string())
        }));
        assert_eq!(
            status_value(&status, "paused"),
            if paused { "yes" } else { "no" }
        );
        assert_eq!(status_value(&status, "cpus"), "2");
        assert_eq!(status_value(&status, "max-cpus"), "4");
        assert_eq!(status_value(&status, "memory"), (192 << 20).to_string());
        assert_eq!(ctl(&sock, &["network"]), net);
        writeln!(stdin, "{input}").unwrap();
        if paused {
            ctl(&sock, &["resume"]);
        }
        lines.wait_for(&format!("got: {input}"));
    }
    stdin.write_all(b"fail\n").unwrap();
    assert_eq!(run.wait().unwrap().code(), Some(3));
    assert_eq!(lines.rest(), ["ready", "got: one", "got: two", "failing"]);
    let image = report::report(std::fs::File::open(&snap).unwrap()).unwrap();
    assert!(image.processes.iter().any(|task| task.cwd == "/tmp/build"));
    assert!(!sock.exists());
    std::fs::remove_file(snap).unwrap();
}

/// The limit on snapshots of process failures is the run's, through a live
/// update: the successor counts on from what its predecessor took (the
/// snapshots' numbers too, so it doesn't write over them), rather than
/// starting a count of its own.
#[test]
fn a_live_update_carries_the_count_of_process_snapshots() {
    let Some(dir) = guest_dir() else { return };
    let sock = scratch("count.sock");
    let out = out_dir("count");
    let mut run = Command::new(NIXVM)
        .args(["run", "--empty-root", "--control"])
        .arg(&sock)
        .arg("--snapshot-on-process-failure")
        .arg(out.join("crash-%n.nxs"))
        .args(["--snapshot-process-limit", "2"])
        .arg("--workdir")
        .arg(dir)
        .args(["--", "/work/snap_stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = run.stdin.take().unwrap();
    let mut stderr = run.stderr.take().unwrap();
    let mut lines = Lines::of(&mut run);
    lines.wait_for("ready");
    wait_socket(&sock);
    let (first, second, third) = (
        out.join("crash-1.nxs"),
        out.join("crash-2.nxs"),
        out.join("crash-3.nxs"),
    );
    let crash = |stdin: &mut std::process::ChildStdin, lines: &mut Lines, n: usize| {
        stdin.write_all(b"crash\n").unwrap();
        let end = Instant::now() + Duration::from_secs(60);
        while lines
            .seen
            .iter()
            .filter(|l| *l == "crashed: signal 6")
            .count()
            < n
        {
            let left = end.saturating_duration_since(Instant::now());
            match lines.rx.recv_timeout(left) {
                Ok(l) => lines.seen.push(l),
                Err(e) => panic!("no crash {n} ({e}); saw {:?}", lines.seen),
            }
        }
    };
    let update = || {
        let o = Command::new(NIXVM)
            .args(["update", "--restart", "--control"])
            .arg(&sock)
            .output()
            .unwrap();
        assert!(o.status.success(), "{o:?}");
    };
    // The first failure, in the first process.
    crash(&mut stdin, &mut lines, 1);
    let taken = report::report(std::fs::File::open(&first).unwrap()).unwrap();
    let f = taken.failure.as_ref().unwrap();
    assert_eq!(
        (f.seq, f.signal, f.comm.as_str()),
        (1, Some(6), "snap_stdin")
    );
    let written = std::fs::metadata(&first).unwrap().modified().unwrap();
    assert!(!second.exists());
    // The second in its successor: the run's second, not a first again.
    update();
    crash(&mut stdin, &mut lines, 2);
    let taken = report::report(std::fs::File::open(&second).unwrap()).unwrap();
    assert_eq!(taken.failure.as_ref().unwrap().seq, 2);
    assert_eq!(
        std::fs::metadata(&first).unwrap().modified().unwrap(),
        written,
        "the first snapshot was written over"
    );
    // The third is past the run's limit of two, and so is the fourth,
    // another update on: two failures with no snapshot, the last process
    // says, though it saw one of them.
    crash(&mut stdin, &mut lines, 3);
    update();
    crash(&mut stdin, &mut lines, 4);
    drop(stdin);
    assert_eq!(run.wait().unwrap().code(), Some(0));
    assert_eq!(lines.rest().last().map(String::as_str), Some("eof"));
    assert!(!third.exists(), "a third snapshot, past the limit of 2");
    assert!(!out.join("crash-4.nxs").exists());
    let mut said = String::new();
    std::io::Read::read_to_string(&mut stderr, &mut said).unwrap();
    assert!(
        said.contains("nixvm: 2 more process failure(s) left no snapshot (the limit is 2)"),
        "{said}"
    );
    let _ = std::fs::remove_dir_all(out);
}

/// Check the kernel's actual mapping, independent of the update reply.
fn shared_inode(pid: &str, sizes: std::ops::Range<u64>) -> String {
    std::fs::read_to_string(format!("/proc/{pid}/maps"))
        .unwrap()
        .lines()
        .find_map(|line| {
            let mut cols = line.split_whitespace();
            let (start, end) = cols.next()?.split_once('-')?;
            let size = u64::from_str_radix(end, 16).ok()? - u64::from_str_radix(start, 16).ok()?;
            if !sizes.contains(&size) || cols.next()? != "rw-s" || cols.next()? != "00000000" {
                return None;
            }
            let (device, inode) = (cols.next()?, cols.next()?);
            (inode != "0").then(|| format!("{device}/{inode}"))
        })
        .expect("shared mapping of the expected size")
}

#[test]
fn repeated_updates_keep_the_ram_mapping_and_guest_page_ownership() {
    let Some(dir) = guest_dir() else { return };
    assert!(
        Command::new("gcc")
            .args(["-static", "-O1", "tests/guest/snap_ram_objects.c", "-o"])
            .arg(dir.join("snap_ram_objects"))
            .status()
            .unwrap()
            .success()
    );
    let sock = scratch("ram.sock");
    let mut vm = Command::new(NIXVM)
        .args(["run", "--empty-root", "--control"])
        .arg(&sock)
        .args([
            "--no-network",
            "--cpus",
            "2",
            "--mem",
            "64M",
            "--max-mem",
            "128M",
            "--workdir",
        ])
        .arg(dir)
        .args(["--", "/work/snap_ram_objects"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = vm.stdin.take().unwrap();
    let mut lines = Lines::of(&mut vm);
    lines.wait_for("ready");
    let mut pid = vm.id().to_string();
    // The RAM mapping includes some page table overhead. The separate
    // sparse tmpfs pool must not be mistaken for that mapping.
    let pools = |pid: &str| {
        (
            shared_inode(pid, (128 << 20)..(256 << 20)),
            shared_inode(pid, (8 << 30)..(9 << 30)),
        )
    };
    let backing = pools(&pid);
    assert_ne!(backing.0, backing.1);
    for size in ["128M", "64M"] {
        ctl(&sock, &["set-memory", size]);
        let reply = ctl(&sock, &["update", "restart"]);
        assert_eq!(status_value(&reply, "ram-transfer"), "shared");
        let next = status_value(&reply, "host-pid");
        assert_ne!(next, pid);
        assert_eq!(pools(&next), backing);
        pid = next;
    }
    input.write_all(b"go\n").unwrap();
    drop(input);
    assert!(vm.wait().unwrap().success());
    assert_eq!(lines.rest(), ["ready", "objects ok"]);
}

#[test]
fn supervisor_forwards_termination_to_the_current_worker() {
    for handoffs in [1, 3] {
        terminate_worker(handoffs);
    }
}

fn terminate_worker(handoffs: usize) {
    let Some(dir) = guest_dir() else { return };
    let sock = scratch("terminate.sock");
    let mut vm = Command::new(NIXVM)
        .args(["run", "--empty-root", "--control"])
        .arg(&sock)
        .args(["--no-network", "--mem", "64M", "--workdir"])
        .arg(dir)
        .args(["--", "/work/snap_stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = Lines::of(&mut vm);
    lines.wait_for("ready");
    for _ in 1..handoffs {
        ctl(&sock, &["update", "restart"]);
    }
    // Signal the original PID as soon as the command returns. It may
    // still be releasing the source VM after the first handoff.
    let worker = status_value(&ctl(&sock, &["update", "restart"]), "host-pid");
    oscall::process::unix::send_signal(vm.id(), 15).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while vm.try_wait().unwrap().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    if vm.try_wait().unwrap().is_none() {
        let _ = oscall::process::unix::send_signal(worker.parse().unwrap(), 9);
        let _ = vm.kill();
    }
    let status = vm.wait().unwrap();
    let _ = std::fs::remove_file(sock);
    assert_eq!(status.code(), Some(143));
    assert!(!Path::new(&format!("/proc/{worker}")).exists());
}

// ---- Process failures and core dumps (docs/snapshot.md § 8) ---------------

/// How `tests/snapshot/crash.c` is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Guest {
    /// Static, x86-64.
    X86_64,
    /// Static, i386 (runs in compatibility mode).
    I386,
    /// Static, aarch64 (runs on the software CPU here).
    Aarch64,
    /// x86-64 linked against the host's shared libc, which it maps from a
    /// root directory made of the host's libraries.
    Dynamic,
    /// Static, armv7 (hard-float, Thumb-2): a 32-bit program of the aarch64
    /// software CPU.
    Arm,
}

impl Guest {
    fn name(self) -> &'static str {
        match self {
            Self::X86_64 => "crash",
            Self::I386 => "crash_32",
            Self::Aarch64 => "crash_a64",
            Self::Dynamic => "crash_dyn",
            Self::Arm => "crash_arm",
        }
    }
}

/// How to build a static armv7 program (hard-float, Thumb-2, VFPv3-D16, as
/// Alpine builds them): the compiler, what goes before the sources and what
/// goes after. `NIXVM_ARM_CC` or `arm-linux-gnueabihf-gcc` when there is
/// one, else a clang that links with lld (`NIXVM_ARM_CLANG`, `clang`, the
/// newest `/usr/lib/llvm/*/bin/clang`) over Alpine's armv7 musl
/// (`scripts/alpine-arm-sysroot.py`: fetched once into the target
/// directory); `Err` says what is missing.
fn arm_toolchain() -> Result<(String, Vec<String>, Vec<String>), String> {
    let runs = |cc: &str| {
        Command::new(cc)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    };
    let flags = [
        "-march=armv7-a",
        "-mthumb",
        "-mfpu=vfpv3-d16",
        "-mfloat-abi=hard",
    ]
    .map(String::from);
    let gcc = std::env::var("NIXVM_ARM_CC")
        .ok()
        .into_iter()
        .chain(["arm-linux-gnueabihf-gcc".into()])
        .find(|cc| runs(cc));
    if let Some(cc) = gcc {
        return Ok((cc, flags.to_vec(), Vec::new()));
    }
    let mut clangs: Vec<String> = std::env::var("NIXVM_ARM_CLANG").ok().into_iter().collect();
    if runs("ld.lld") {
        clangs.push("clang".into());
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
        clangs.extend(llvm.into_iter().rev().map(|(_, p)| p.display().to_string()));
    }
    let clang = clangs
        .into_iter()
        .find(|cc| runs(cc))
        .ok_or("no ARM cross compiler or clang with lld")?;
    let sysroot = Path::new(env!("CARGO_TARGET_TMPDIR")).join("alpine-armv7-sysroot");
    let made = Command::new("python3")
        .arg("-I")
        .arg("scripts/alpine-arm-sysroot.py")
        .arg(&sysroot)
        .output()
        .map_err(|e| format!("no armv7 musl sysroot: {e}"))?;
    if !made.status.success() {
        return Err(format!(
            "no armv7 musl sysroot: {}",
            String::from_utf8_lossy(&made.stderr)
        ));
    }
    let lib = sysroot.join("usr/lib");
    let in_lib = |name: &str| lib.join(name).display().to_string();
    let mut pre: Vec<String> = [
        "--target=armv7-alpine-linux-musleabihf",
        "-fuse-ld=lld",
        "-nostdlib",
    ]
    .map(String::from)
    .to_vec();
    pre.extend(flags);
    pre.extend([
        format!("--sysroot={}", sysroot.display()),
        in_lib("crt1.o"),
        in_lib("crti.o"),
    ]);
    let post = vec![
        "-lc".into(),
        in_lib("libclang_rt.builtins-armhf.a"),
        in_lib("crtn.o"),
    ];
    Ok((clang, pre, post))
}

/// Where the crash guests are built (`/work` in the guest).
fn crash_dir() -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("snapshot_crash");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The crash guest built as `guest`: the directory it's in; `None` (after
/// saying why) without the compiler for it.
fn crash_guest(guest: Guest) -> Option<PathBuf> {
    static BUILT: [OnceLock<bool>; 5] = [const { OnceLock::new() }; 5];
    let dir = crash_dir();
    let built = BUILT[guest as usize].get_or_init(|| {
        let aarch64 = std::env::var("NIXVM_AARCH64_CC").ok().into_iter().chain([
            "aarch64-linux-gnu-gcc".to_string(),
            "aarch64-unknown-linux-gnu-gcc".to_string(),
        ]);
        let own = |v: &[&str]| v.iter().map(ToString::to_string).collect::<Vec<_>>();
        let mut after = Vec::new();
        let (compilers, flags): (Vec<String>, Vec<String>) = match guest {
            Guest::X86_64 => (vec!["gcc".into()], own(&["-static"])),
            Guest::I386 => (vec!["gcc".into()], own(&["-static", "-m32", "-msse2"])),
            Guest::Aarch64 => (aarch64.collect(), own(&["-static"])),
            Guest::Dynamic => (vec!["gcc".into()], Vec::new()),
            Guest::Arm => match arm_toolchain() {
                Ok((cc, mut pre, post)) => {
                    pre.push("-static".into());
                    after = post;
                    (vec![cc], pre)
                }
                Err(why) => {
                    eprintln!("skipping: can't build {}: {why}", guest.name());
                    return false;
                }
            },
        };
        let mut why = String::from("no compiler");
        for cc in compilers {
            let out = Command::new(&cc)
                .args(&flags)
                .args(["-O0", "-g", "-w", "-pthread", "-o"])
                .arg(dir.join(guest.name()))
                .arg("tests/snapshot/crash.c")
                .args(&after)
                .output();
            match out {
                Ok(o) if o.status.success() => return true,
                Ok(o) => why = format!("{cc}: {}", String::from_utf8_lossy(&o.stderr)),
                Err(e) => why = format!("{cc}: {e}"),
            }
        }
        eprintln!("skipping: can't build {}: {why}", guest.name());
        false
    });
    built.then_some(dir)
}

/// A fresh directory for a test's snapshots and cores.
fn out_dir(test: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("snapshot_crash_out.{}", std::process::id()))
        .join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run the crash guest in `dir` as `/work/<name> <args>` with snapshots of
/// process failures: what it printed, and how the run went.
fn run_crash(
    dir: &Path,
    guest: Guest,
    args: &[&str],
    snapshots: ProcessSnapshots,
    interp: bool,
) -> (String, RunOutcome) {
    setup_env();
    let out = Capture::new();
    let mut argv = vec![format!("/work/{}", guest.name())];
    argv.extend(args.iter().map(ToString::to_string));
    let outcome = Sandbox::builder()
        .work_dir(dir)
        .command(argv)
        .stdout(out.writer())
        .prefer_interp(interp)
        .snapshot_on_process_failure(snapshots)
        .execute()
        .unwrap();
    (String::from_utf8(out.contents()).unwrap(), outcome)
}

/// The core of a snapshot's process (the one it was taken for, or `pid`),
/// written to `core`.
fn core_of(snapshot: &Path, pid: Option<i32>, core: &Path) -> CoreInfo {
    let mut opts = CoreOptions::new();
    if let Some(pid) = pid {
        opts = opts.pid(pid);
    }
    write_core(
        BufReader::new(std::fs::File::open(snapshot).unwrap()),
        &opts,
        std::io::BufWriter::new(std::fs::File::create(core).unwrap()),
    )
    .unwrap()
}

/// A tool's output, if it's installed and ran.
fn tool(program: &str, args: &[&std::ffi::OsStr]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    (out.status.success() || !text.is_empty()).then_some(text)
}

/// Read a core of the crash guest back with a debugger — gdb for x86, which
/// must show the failing thread first, on the faulting instruction, under
/// `crash_here` ← `middle` ← `middle` ← `outer`, the others in their waits,
/// and the program's data and vector registers; elfutils' `eu-stack` for
/// aarch64 and 32-bit ARM (gdb here has no target for either), which must
/// unwind every thread, the failing one first through the same frames — or
/// say that none is installed. `sysroot`: where the guest's libraries are,
/// for a dynamically linked one.
fn debugger_reads(guest: Guest, exe: &Path, core: &Path, sysroot: Option<&Path>, crash: &str) {
    let os = std::ffi::OsStr::new;
    if matches!(guest, Guest::Aarch64 | Guest::Arm) {
        let args = [
            os("--core"),
            core.as_os_str(),
            os("--executable"),
            exe.as_os_str(),
        ];
        let Some(text) = tool("eu-stack", &args) else {
            eprintln!("skipping: no eu-stack to read the {guest:?} core with");
            return;
        };
        for want in ["crash_here", "middle", "outer", "waiter", "sleeper", "main"] {
            assert!(text.contains(want), "eu-stack: no {want} in\n{text}");
        }
        // The failing thread first, and its frames in order.
        let frames: Vec<&str> = text
            .lines()
            .skip_while(|l| !l.starts_with("#0"))
            .take_while(|l| l.starts_with('#'))
            .filter_map(|l| l.split_whitespace().nth(2))
            .collect();
        assert_eq!(
            frames[..4],
            ["crash_here", "middle", "middle", "outer"],
            "{text}"
        );
        assert_eq!(text.lines().filter(|l| l.starts_with("TID ")).count(), 4);
        return;
    }
    let root = sysroot.map(|r| format!("set sysroot {}", r.display()));
    let mut args = vec![os("-nx"), os("-q"), os("-batch")];
    for cmd in root.iter().map(String::as_str).chain([
        "info threads",
        "bt",
        "info registers",
        "p/x marker",
        "p note",
        "p/x $xmm7.v2_int64",
        "p $_siginfo.si_signo",
        "thread apply all bt",
    ]) {
        args.extend([os("-ex"), os(cmd)]);
    }
    args.extend([exe.as_os_str(), core.as_os_str()]);
    let Some(text) = tool("gdb", &args) else {
        eprintln!("skipping: no gdb to read the {guest:?} core with");
        return;
    };
    let mut wants = vec![
        "in middle (depth=1",
        "in middle (depth=2",
        "in outer (",
        "in waiter (",
        "in sleeper (",
        "in main (",
        "0x5eed0123456789ab",
        "\"a note on the heap\"",
    ];
    if crash == "segv" {
        wants.extend([
            "Program terminated with signal SIGSEGV",
            "in crash_here (where=0x1234",
            // xmm7, set just before the store that faults.
            "{0x4142434445464748, 0x5152535455565758}",
            "= 11",
        ]);
    } else {
        wants.extend(["Program terminated with signal SIGABRT", "in crash_here ("]);
    }
    for want in wants {
        assert!(text.contains(want), "gdb: no {want:?} in\n{text}");
    }
    // Four threads, the failing one current.
    let threads: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("Thread 0x") && l.contains("(LWP ") && !l.starts_with("Thread "))
        .filter(|l| l.starts_with("* ") || l.starts_with("  "))
        .collect();
    assert_eq!(threads.len(), 4, "{text}");
    if crash == "segv" {
        assert!(threads[0].starts_with("* 1") && threads[0].contains("crash_here"));
    }
}

/// The notes of a 32-bit ARM core of the crash guest, as elfutils'
/// `eu-readelf -n` decodes them: the failing thread's registers first, on
/// the faulting instruction in Thumb state, the fault's address, and the
/// VFP registers with the pattern the program put in `d7`.
fn arm_notes_read(core: &Path, f: &nixvm::snapshot::image::FailureImage) {
    let os = std::ffi::OsStr::new;
    let Some(text) = tool("eu-readelf", &[os("-n"), core.as_os_str()]) else {
        eprintln!("skipping: no eu-readelf to read the ARM core's notes with");
        return;
    };
    let first = text.split("PRSTATUS").nth(1).expect("a PRSTATUS note");
    for want in [
        format!("pid: {}, ppid: 1,", f.tid),
        "cursig: 11".into(),
        "orig_r0: -1, fpvalid: 0".into(),
        format!("pc:    0x{:08x}", f.pc.unwrap()),
        // User mode, Thumb.
        "0030\n".into(),
    ] {
        assert!(first.contains(&want), "no {want:?} in{first}");
    }
    for want in [
        "fault address: 0x1234",
        "260  ARM_VFP",
        "d7:  0x4142434445464748",
        "4  ARM_TLS",
    ] {
        assert!(text.contains(want), "no {want:?} in\n{text}");
    }
    assert_eq!(text.matches("  PRSTATUS").count(), 4, "{text}");
    assert_eq!(text.matches("  ARM_VFP").count(), 4, "{text}");
    assert!(!text.contains("FPREGSET"), "{text}");
}

/// A child process that faults leaves a snapshot of the machine with its
/// threads still there, taken on the faulting instruction — on KVM (when
/// there is one), on the software CPU, as an i386 program, on aarch64 and
/// as a 32-bit ARM program there —
/// while the run itself carries on and succeeds. `snapshot info` says which
/// process failed and why; the core dump made from it reads in a debugger;
/// restored, the process faults the same way again.
#[test]
fn a_crashing_process_leaves_a_snapshot_and_a_core_a_debugger_reads() {
    let out = out_dir("crash");
    for (guest, interp) in [
        (Guest::X86_64, false),
        (Guest::X86_64, true),
        (Guest::I386, false),
        (Guest::Aarch64, false),
        (Guest::Arm, false),
    ] {
        let Some(dir) = crash_guest(guest) else {
            continue;
        };
        let name = guest.name();
        let tag = format!("{name}-{interp}");
        let pattern = out.join(format!("{tag}-%n-%p-%e-%s.nxs"));
        let (stdout, outcome) = run_crash(&dir, guest, &["child", "segv"], pattern.into(), interp);
        eprintln!("{name} ran on {}", outcome.backend);
        if interp {
            assert_eq!(outcome.backend, "rsemu");
        }
        // The run is as without: the parent reports its child's death.
        assert!(outcome.success(), "{outcome:?}");
        assert_eq!(stdout, "segv: signal 11\n");
        assert_eq!(outcome.process_failures_skipped, 0);
        let [snap] = &outcome.process_snapshots[..] else {
            panic!("one snapshot: {:?}", outcome.process_snapshots);
        };
        assert_eq!(snap.result, Ok(()));
        let f = &snap.failure;
        assert_eq!((f.pid, f.kind.as_str(), f.signal), (2, "fault", Some(11)));
        assert_eq!((f.addr, f.si_code, f.seq), (Some(0x1234), 1, 1));
        assert_eq!(
            (f.comm.as_str(), f.exe.as_str()),
            (name, &*format!("/work/{name}"))
        );
        assert!(f.tid > 2, "a thread of it: {f:?}");
        assert_eq!(snap.path, out.join(format!("{tag}-1-2-{name}-11.nxs")));

        // What `snapshot info` has to say.
        let read = || BufReader::new(std::fs::File::open(&snap.path).unwrap());
        let rep = report::report(read()).unwrap();
        assert_eq!(rep.manifest.reason, "process 2: signal 11");
        let rf = rep.failure.as_ref().unwrap();
        assert_eq!((rf.pid, rf.tid, rf.pc), (2, f.tid, f.pc));
        let words = report::describe_failure(rf);
        assert!(
            words.starts_with(&format!("PID 2 ({name}, thread {})", f.tid)),
            "{words}"
        );
        assert!(words.contains("killed by signal 11 (SIGSEGV)"), "{words}");
        assert!(words.ends_with("address 0x1234"), "{words}");
        let json = rep.to_json();
        assert!(json.contains("\"kind\": \"fault\""), "{json}");
        assert!(json.contains("\"signal_name\": \"SIGSEGV\""), "{json}");
        assert!(json.contains("\"fault_addr\": 4660"), "{json}");
        // The process is still there, all four threads of it.
        let p = rep.processes.iter().find(|p| p.pid == 2).unwrap();
        assert_eq!(p.exit.and_then(|e| e.signal), Some(11));

        // Its core.
        let core = out.join(format!("{tag}.core"));
        let info = core_of(&snap.path, None, &core);
        assert_eq!((info.pid, info.signal, info.threads.len()), (2, 11, 4));
        assert_eq!(info.threads[0], f.tid, "the thread that faulted first");
        assert_eq!(info.exe, format!("/work/{name}"));
        let machine = match guest {
            Guest::I386 => "i386",
            Guest::Aarch64 => "aarch64",
            Guest::Arm => "arm",
            _ => "x86_64",
        };
        assert_eq!(info.machine, machine);
        assert_eq!(std::fs::metadata(&core).unwrap().len(), info.size);
        debugger_reads(guest, &dir.join(name), &core, None, "segv");
        if guest == Guest::Arm {
            arm_notes_read(&core, f);
        }
        // And PID 1's, which was only waiting for it.
        let info = core_of(&snap.path, Some(1), &out.join(format!("{tag}.1.core")));
        assert_eq!((info.pid, info.signal, info.threads.len()), (1, 0, 1));

        // Restored on the software CPU, the child faults again where it
        // did, and the parent reports it again.
        let arch = if matches!(guest, Guest::Aarch64 | Guest::Arm) {
            nixvm::Arch::Aarch64
        } else {
            nixvm::Arch::X86_64
        };
        let again = Capture::new();
        let outcome = Sandbox::restore(
            read(),
            RestoreOptions::default().backend(nixvm::vcpu::interpreter(arch).unwrap()),
        )
        .unwrap()
        .stdout(again.writer())
        .snapshot_on_process_failure(out.join(format!("{tag}-again-%p.nxs")))
        .execute()
        .unwrap();
        assert!(outcome.success(), "{outcome:?}");
        assert_eq!(
            String::from_utf8(again.contents()).unwrap(),
            "segv: signal 11\n"
        );
        let [snap2] = &outcome.process_snapshots[..] else {
            panic!("one snapshot again: {:?}", outcome.process_snapshots);
        };
        let f2 = &snap2.failure;
        assert_eq!(
            (f2.pid, f2.tid, f2.pc, f2.addr),
            (f.pid, f.tid, f.pc, f.addr)
        );
        assert_eq!(snap2.path, out.join(format!("{tag}-again-2.nxs")));
    }
    let _ = std::fs::remove_dir_all(out);
}

/// `tests/guest/<name>.c` built as `guest` (static, with debug information)
/// next to the crash guests: the directory (`/work` in the guest) and the
/// program's name there; `None` (after saying why) without the compiler.
fn fail_guest(name: &str, guest: Guest) -> Option<(PathBuf, String)> {
    let dir = crash_dir();
    let aarch64 = std::env::var("NIXVM_AARCH64_CC").ok().into_iter().chain([
        "aarch64-linux-gnu-gcc".to_string(),
        "aarch64-unknown-linux-gnu-gcc".to_string(),
    ]);
    let (compilers, flags, suffix): (Vec<String>, &[&str], &str) = match guest {
        Guest::X86_64 => (vec!["gcc".into()], &["-static"], ""),
        Guest::I386 => (vec!["gcc".into()], &["-static", "-m32", "-msse2"], "_32"),
        Guest::Aarch64 => (aarch64.collect(), &["-static"], "_a64"),
        Guest::Dynamic | Guest::Arm => unreachable!("the crash guest's alone"),
    };
    let exe = format!("{name}{suffix}");
    let mut why = String::from("no compiler");
    for cc in compilers {
        let out = Command::new(&cc)
            .args(flags)
            .args(["-O0", "-g", "-w", "-pthread", "-o"])
            .arg(dir.join(&exe))
            .arg(format!("tests/guest/{name}.c"))
            .output();
        match out {
            Ok(o) if o.status.success() => return Some((dir, exe)),
            Ok(o) => why = format!("{cc}: {}", String::from_utf8_lossy(&o.stderr)),
            Err(e) => why = format!("{cc}: {e}"),
        }
    }
    eprintln!("skipping: can't build {exe}: {why}");
    None
}

/// Run `/work/<exe>` of `dir` with snapshots of process failures (`interp`:
/// on the software CPU; on `cpus` CPUs): what it printed, and how the run
/// went.
fn run_failing(
    dir: &Path,
    exe: &str,
    snapshots: ProcessSnapshots,
    (interp, cpus): (bool, u32),
) -> (String, RunOutcome) {
    setup_env();
    let out = Capture::new();
    let outcome = Sandbox::builder()
        .work_dir(dir)
        .command([format!("/work/{exe}")])
        .stdout(out.writer())
        .prefer_interp(interp)
        .ncpus(cpus as usize)
        .snapshot_on_process_failure(snapshots)
        .execute()
        .unwrap();
    (String::from_utf8(out.contents()).unwrap(), outcome)
}

/// A process-failure snapshot restored on the software CPU, with snapshots
/// of process failures asked for again (`again`: their pattern): what the
/// machine printed from there, and how that run went.
fn restore_failing(snapshot: &Path, guest: Guest, again: PathBuf) -> (String, RunOutcome) {
    let arch = if guest == Guest::Aarch64 {
        nixvm::Arch::Aarch64
    } else {
        nixvm::Arch::X86_64
    };
    let out = Capture::new();
    let outcome = Sandbox::restore(
        BufReader::new(std::fs::File::open(snapshot).unwrap()),
        RestoreOptions::default().backend(nixvm::vcpu::interpreter(arch).unwrap()),
    )
    .unwrap()
    .stdout(out.writer())
    .snapshot_on_process_failure(again)
    .execute()
    .unwrap();
    (String::from_utf8(out.contents()).unwrap(), outcome)
}

/// gdb's answers to `cmds` about an x86 core, or `None` (after saying so)
/// without gdb.
fn gdb_says(exe: &Path, core: &Path, cmds: &[&str]) -> Option<String> {
    let os = std::ffi::OsStr::new;
    let mut args = vec![os("-nx"), os("-q"), os("-batch")];
    for cmd in cmds {
        args.extend([os("-ex"), os(cmd)]);
    }
    args.extend([exe.as_os_str(), core.as_os_str()]);
    let text = tool("gdb", &args);
    if text.is_none() {
        eprintln!("skipping: no gdb to read the core with");
    }
    text
}

/// What a process failure is tried on: KVM (where there is one) with one
/// CPU and with three (the two schedulers), the software CPU, an i386
/// program, aarch64. (`interp`, CPUs.)
const FAILING: [(Guest, (bool, u32)); 5] = [
    (Guest::X86_64, (false, 1)),
    (Guest::X86_64, (false, 3)),
    (Guest::X86_64, (true, 1)),
    (Guest::I386, (false, 1)),
    (Guest::Aarch64, (false, 1)),
];

/// A process that runs into a breakpoint instruction with no debugger and
/// no handler dies of `SIGTRAP`: its snapshot has it on that instruction
/// (x86 leaves the pc past an `int3`; the snapshot has it back on it), so
/// that the restored process traps, and dies, again. One with a handler
/// runs it and goes on, with no snapshot.
#[test]
fn a_breakpoint_with_no_debugger_leaves_a_snapshot_on_the_instruction() {
    let out = out_dir("trap");
    for (guest, how) in FAILING {
        let Some((dir, exe)) = fail_guest("snap_fail_trap", guest) else {
            continue;
        };
        let tag = format!("{exe}-{}-{}", how.0, how.1);
        let x86 = guest != Guest::Aarch64;
        let pattern = out.join(format!("{tag}-%n.nxs"));
        let (stdout, outcome) = run_failing(&dir, &exe, pattern.into(), how);
        eprintln!("{exe} ran on {} x{}", outcome.backend, how.1);
        assert!(outcome.success(), "{outcome:?}");
        let (at, rest) = stdout.split_once('\n').unwrap();
        let at = u64::from_str_radix(at.strip_prefix("at 0x").unwrap(), 16).unwrap();
        let want = if x86 {
            "int3: signal 5\nint $3: signal 5\nhandled: exit 0\n"
        } else {
            "int3: signal 5\nhandled: exit 0\n"
        };
        assert_eq!(rest, want, "{tag}");
        let snaps = &outcome.process_snapshots;
        assert_eq!(snaps.len(), if x86 { 2 } else { 1 }, "{tag}: {snaps:?}");
        assert_eq!(outcome.process_failures_skipped, 0);
        let f = &snaps[0].failure;
        assert_eq!(snaps[0].result, Ok(()));
        assert_eq!(
            (f.pid, f.tid, f.kind.as_str(), f.signal, f.pc),
            (2, 2, "fault", Some(5), Some(at)),
            "{tag}"
        );
        // Linux's siginfo for it: x86 `int3` is SI_KERNEL with no address,
        // arm64 `brk` TRAP_BRKPT at the instruction.
        let (code, addr) = if x86 { (0x80, 0) } else { (1, at) };
        assert_eq!((f.si_code, f.addr), (code, Some(addr)), "{tag}");
        if x86 {
            // `int $3` is two bytes long: the pc is back on its first.
            let g = &snaps[1].failure;
            assert_eq!((g.kind.as_str(), g.signal), ("fault", Some(5)));
            assert!(g.pc.is_some_and(|pc| pc != at), "{g:?}");
        }
        let rep =
            report::report(BufReader::new(std::fs::File::open(&snaps[0].path).unwrap())).unwrap();
        assert_eq!(rep.manifest.reason, "process 2: signal 5");
        let words = report::describe_failure(rep.failure.as_ref().unwrap());
        assert!(words.contains("killed by signal 5 (SIGTRAP)"), "{words}");

        // Its core: the thread on the breakpoint, the store before it done.
        let core = out.join(format!("{tag}.core"));
        let info = core_of(&snaps[0].path, None, &core);
        assert_eq!((info.pid, info.signal, info.threads.len()), (2, 5, 1));
        if x86 {
            let cmds = ["bt", "x/i $pc", "p/x marker", "p $_siginfo.si_signo"];
            if let Some(text) = gdb_says(&dir.join(&exe), &core, &cmds) {
                for want in [
                    "Program terminated with signal SIGTRAP",
                    "#0  first_trap (",
                    "in main (",
                    "int3",
                    "0x5eed0123",
                    "= 5",
                ] {
                    assert!(text.contains(want), "gdb: no {want:?} in\n{text}");
                }
            }
        } else {
            let os = std::ffi::OsStr::new;
            let exe_path = dir.join(&exe);
            let args = [
                os("--core"),
                core.as_os_str(),
                os("--executable"),
                exe_path.as_os_str(),
            ];
            match tool("eu-stack", &args) {
                Some(text) => {
                    let first = text.lines().find(|l| l.starts_with("#0")).unwrap();
                    // (The label on the instruction, as elfutils names it.)
                    assert!(first.contains("trap_at"), "{text}");
                    assert!(text.contains("main"), "{text}");
                }
                None => eprintln!("skipping: no eu-stack to read the aarch64 core with"),
            }
        }

        // Restored, it traps where it did and dies of it again, and the
        // run goes on as it did.
        let again = out.join(format!("{tag}-again-%n.nxs"));
        let (stdout, outcome) = restore_failing(&snaps[0].path, guest, again);
        assert!(outcome.success(), "{outcome:?}");
        assert_eq!(stdout, want, "{tag} restored");
        let snaps2 = &outcome.process_snapshots;
        assert_eq!(snaps2.len(), snaps.len(), "{snaps2:?}");
        let f2 = &snaps2[0].failure;
        assert_eq!(
            (f2.pid, f2.tid, f2.pc, f2.signal),
            (f.pid, f.tid, f.pc, f.signal)
        );
    }
    let _ = std::fs::remove_dir_all(out);
}

/// What a process wrote before another's failure is this run's to hand to
/// the host, since the machine goes on: the failure's snapshot has none of
/// it, however far behind the host is. One taken while the host was behind
/// kept what was still queued, and the restored machine wrote it a second
/// time (which a busy host made of
/// `a_breakpoint_with_no_debugger_leaves_a_snapshot_on_the_instruction`
/// now and then).
#[test]
fn a_process_failure_snapshot_leaves_what_was_written_to_the_run_that_goes_on() {
    /// A host that takes its time over the program's first line: what the
    /// parent says of its first child is queued behind it as the second
    /// child fails.
    struct Slow<W>(W);
    impl<W: Write> Write for Slow<W> {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            if b.windows(5).any(|w| w == b"at 0x") {
                std::thread::sleep(Duration::from_secs(2));
            }
            self.0.write(b)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.0.flush()
        }
    }
    let Some((dir, exe)) = fail_guest("snap_fail_trap", Guest::X86_64) else {
        return;
    };
    let out = out_dir("trap-output");
    setup_env();
    let host = Capture::new();
    let outcome = Sandbox::builder()
        .work_dir(&dir)
        .command([format!("/work/{exe}")])
        .stdout(Slow(host.writer()))
        .prefer_interp(true)
        .ncpus(1)
        .snapshot_on_process_failure(out.join("%n.nxs"))
        .execute()
        .unwrap();
    assert!(outcome.success(), "{outcome:?}");
    let stdout = String::from_utf8(host.contents()).unwrap();
    let (_, rest) = stdout.split_once('\n').unwrap();
    assert_eq!(rest, "int3: signal 5\nint $3: signal 5\nhandled: exit 0\n");
    let snaps = &outcome.process_snapshots;
    assert_eq!(snaps.len(), 2, "{snaps:?}");
    // The second child's: the parent's line about the first was written
    // before it, and is not the restored machine's to write.
    let again = out.join("again-%n.nxs");
    let (stdout, outcome) = restore_failing(&snaps[1].path, Guest::X86_64, again);
    assert!(outcome.success(), "{outcome:?}");
    assert_eq!(stdout, "int $3: signal 5\nhandled: exit 0\n");
    let _ = std::fs::remove_dir_all(out);
}

/// A process its own seccomp filter kills (`RET_KILL_PROCESS`, or
/// `RET_KILL_THREAD` in its last thread) leaves a snapshot with the thread
/// on the call it was killed for, the registers those it made it with;
/// restored, it makes the call and is killed again. A handled signal
/// pending as the call is made doesn't have it return instead, and a
/// thread killed alone is no failure of its process.
#[test]
fn a_seccomp_kill_leaves_a_snapshot_on_the_forbidden_call() {
    const WANT: &str = "process: signal 31\nthread: signal 31\nthreads: signal 31\n\
                        pending: signal 31\nsibling: exit 0\n";
    let out = out_dir("seccomp");
    for (guest, how) in FAILING {
        let Some((dir, exe)) = fail_guest("snap_fail_seccomp", guest) else {
            continue;
        };
        let tag = format!("{exe}-{}-{}", how.0, how.1);
        let pattern = out.join(format!("{tag}-%n.nxs"));
        let (stdout, outcome) = run_failing(&dir, &exe, pattern.into(), how);
        eprintln!("{exe} ran on {} x{}", outcome.backend, how.1);
        assert!(outcome.success(), "{outcome:?}");
        assert_eq!(stdout, WANT, "{tag}");
        let snaps = &outcome.process_snapshots;
        assert_eq!(snaps.len(), 4, "{tag}: {snaps:?}");
        assert_eq!(outcome.process_failures_skipped, 0);
        for s in snaps {
            assert_eq!(s.result, Ok(()));
            let f = &s.failure;
            assert_eq!((f.kind.as_str(), f.signal), ("signal", Some(31)), "{f:?}");
            // (A command name is fifteen bytes at most.)
            assert_eq!(f.comm, exe[..exe.len().min(15)]);
        }
        let f = &snaps[0].failure;
        assert_eq!((f.pid, f.tid), (2, 2));
        // The second thread made the call in the third; the first in the
        // fourth, its signal's sender beside it.
        let g = &snaps[2].failure;
        assert_ne!(g.tid, g.pid, "{g:?}");
        let h = &snaps[3].failure;
        assert_eq!(h.tid, h.pid, "{h:?}");
        let rep =
            report::report(BufReader::new(std::fs::File::open(&snaps[0].path).unwrap())).unwrap();
        assert_eq!(rep.manifest.reason, "process 2: signal 31");
        let words = report::describe_failure(rep.failure.as_ref().unwrap());
        assert!(words.contains("killed by signal 31 (SIGSYS)"), "{words}");

        // Its core: about to make the call, `getppid`'s number in place.
        let core = out.join(format!("{tag}.core"));
        let info = core_of(&snaps[0].path, None, &core);
        assert_eq!((info.pid, info.signal, info.threads.len()), (2, 31, 1));
        let (call, nr) = match guest {
            Guest::I386 => ("int    $0x80", "p $eax"),
            _ => ("syscall", "p $rax"),
        };
        if guest != Guest::Aarch64
            && let Some(text) = gdb_says(&dir.join(&exe), &core, &["bt", "x/i $pc", nr])
        {
            // (An i386 program makes its calls in the vDSO, which gdb has
            // no unwind information for here: no frames above it.)
            let (getppid, from) = if guest == Guest::I386 {
                ("= 64", "#0  0x")
            } else {
                ("= 110", "in main (")
            };
            for want in ["Program terminated with signal SIGSYS", from, call, getppid] {
                assert!(text.contains(want), "gdb: no {want:?} in\n{text}");
            }
        }
        let core = out.join(format!("{tag}.threads.core"));
        let info = core_of(&snaps[2].path, None, &core);
        assert_eq!((info.signal, info.threads.len()), (31, 2));
        assert_eq!(
            info.threads[0], g.tid,
            "the thread that made the call first"
        );

        // Restored, it makes the call and is killed for it again.
        let again = out.join(format!("{tag}-again-%n.nxs"));
        let (stdout, outcome) = restore_failing(&snaps[0].path, guest, again);
        assert!(outcome.success(), "{outcome:?}");
        assert_eq!(stdout, WANT, "{tag} restored");
        let snaps2 = &outcome.process_snapshots;
        assert_eq!(snaps2.len(), 4, "{snaps2:?}");
        let f2 = &snaps2[0].failure;
        assert_eq!((f2.pid, f2.tid, f2.signal), (f.pid, f.tid, f.signal));
    }
    let _ = std::fs::remove_dir_all(out);
}

/// An `exit_group` held for the snapshot of the failure it is stays held
/// until the snapshot is taken, and then ends the process: a signal the
/// process handles, pending as it makes the call, doesn't have the call
/// return to it (it exited 7 then, having asked to exit 3), and a call that
/// is the first of its time slice, every other task asleep, isn't taken for
/// a deadlock of the machine.
#[test]
fn a_held_exit_neither_returns_to_the_program_nor_stalls_the_machine() {
    const WANT: &str = "first: exit 3\npending: exit 3\n";
    let out = out_dir("exit");
    for (guest, how) in FAILING {
        let Some((dir, exe)) = fail_guest("snap_fail_exit", guest) else {
            continue;
        };
        let tag = format!("{exe}-{}-{}", how.0, how.1);
        let snapshots =
            ProcessSnapshots::new(out.join(format!("{tag}-%n.nxs"))).which(ProcessFailures::Exits);
        let (stdout, outcome) = run_failing(&dir, &exe, snapshots, how);
        eprintln!("{exe} ran on {} x{}", outcome.backend, how.1);
        assert!(outcome.success(), "{outcome:?}");
        assert_eq!(stdout, WANT, "{tag}");
        let snaps = &outcome.process_snapshots;
        assert_eq!(snaps.len(), 2, "{tag}: {snaps:?}");
        for s in snaps {
            assert_eq!(s.result, Ok(()));
            let f = &s.failure;
            assert_eq!((f.kind.as_str(), f.code), ("exit", Some(3)), "{f:?}");
        }
        // Restored with its signal still pending, the second exits 3 too.
        let again = ProcessSnapshots::new(out.join(format!("{tag}-again-%n.nxs")))
            .which(ProcessFailures::Exits);
        let arch = if guest == Guest::Aarch64 {
            nixvm::Arch::Aarch64
        } else {
            nixvm::Arch::X86_64
        };
        let said = Capture::new();
        let outcome = Sandbox::restore(
            BufReader::new(std::fs::File::open(&snaps[1].path).unwrap()),
            RestoreOptions::default().backend(nixvm::vcpu::interpreter(arch).unwrap()),
        )
        .unwrap()
        .stdout(said.writer())
        .snapshot_on_process_failure(again)
        .execute()
        .unwrap();
        assert!(outcome.success(), "{outcome:?}");
        assert_eq!(
            String::from_utf8(said.contents()).unwrap(),
            "pending: exit 3\n",
            "{tag} restored"
        );
        assert_eq!(outcome.process_snapshots.len(), 1);
    }
    let _ = std::fs::remove_dir_all(out);
}

/// A memory cgroup's out-of-memory kill leaves a snapshot of the process
/// it picks, whoever asked for the memory: the process itself (held on the
/// page it touched), another of a cgroup killed as a group, or nobody (the
/// limit lowered on it) — each an `oom` failure, taken by default, where a
/// `SIGKILL` somebody sent is not. The kill is decided once: a restored
/// process dies of it, and the cgroup counts one.
#[test]
fn a_memory_cgroup_kill_leaves_a_snapshot_whoever_asked_for_the_memory() {
    const WANT: &str = "self: signal 9\nself: oom_kill 1\neater: signal 9\n\
                        sleeper: signal 9\nlowered: signal 9\nlowered: oom_kill 1\n";
    let out = out_dir("memcg");
    for (guest, how) in FAILING {
        // (Nothing of it is the machine's own: no i386 run.)
        if guest == Guest::I386 {
            continue;
        }
        let Some((dir, exe)) = fail_guest("snap_fail_memcg", guest) else {
            continue;
        };
        let tag = format!("{exe}-{}-{}", how.0, how.1);
        let pattern = out.join(format!("{tag}-%n.nxs"));
        let (stdout, outcome) = run_failing(&dir, &exe, pattern.into(), how);
        eprintln!("{exe} ran on {} x{}", outcome.backend, how.1);
        assert!(outcome.success(), "{outcome:?}");
        assert_eq!(stdout, WANT, "{tag}");
        let snaps = &outcome.process_snapshots;
        assert_eq!(snaps.len(), 4, "{tag}: {snaps:?}");
        assert_eq!(outcome.process_failures_skipped, 0);
        for s in snaps {
            assert_eq!(s.result, Ok(()));
            let f = &s.failure;
            assert_eq!((f.kind.as_str(), f.signal), ("oom", Some(9)), "{f:?}");
        }
        // The ones that asked are on the instruction that touched the page;
        // the others were asleep.
        // (With several CPUs the one killed asleep may get to its end
        // before the one whose allocation it was killed for.)
        let asleep = if snaps[1].failure.pc.is_none() { 1 } else { 2 };
        let [own, eater, sleeper, lowered] = [0, 3 - asleep, asleep, 3].map(|i| &snaps[i].failure);
        assert_eq!(own.pid, 2);
        assert!(own.pc.is_some() && own.addr.is_some(), "{own:?}");
        assert!(eater.pc.is_some() && eater.addr.is_some(), "{eater:?}");
        assert_eq!(eater.pid, sleeper.pid + 1);
        assert_eq!((sleeper.pc, sleeper.addr), (None, None), "{sleeper:?}");
        assert_eq!((lowered.pc, lowered.addr), (None, None), "{lowered:?}");
        let words = report::describe_failure(sleeper);
        assert!(
            words.ends_with("killed for want of memory (signal 9 (SIGKILL))"),
            "{words}"
        );
        let core = out.join(format!("{tag}.core"));
        let info = core_of(&snaps[0].path, None, &core);
        assert_eq!((info.pid, info.signal), (2, 9));

        // Restored, the process is killed — not asked whether it still
        // lacks memory — and the cgroup's count is the one kill.
        let again = out.join(format!("{tag}-again-%n.nxs"));
        let (stdout, outcome) = restore_failing(&snaps[0].path, guest, again);
        assert!(outcome.success(), "{outcome:?}");
        assert_eq!(stdout, WANT, "{tag} restored");
        let snaps2 = &outcome.process_snapshots;
        assert_eq!(snaps2.len(), 4, "{snaps2:?}");
        let own2 = &snaps2[0].failure;
        assert_eq!(
            (own2.pid, own2.kind.as_str(), own2.signal),
            (2, "oom", Some(9))
        );
        // The one killed asleep, restored: still its cgroup's kill.
        let again = out.join(format!("{tag}-asleep-%n.nxs"));
        let (stdout, outcome) = restore_failing(&snaps[asleep].path, guest, again);
        assert!(outcome.success(), "{outcome:?}");
        assert!(
            stdout.ends_with("sleeper: signal 9\nlowered: signal 9\nlowered: oom_kill 1\n"),
            "{tag} restored asleep: {stdout}"
        );
        let it = outcome
            .process_snapshots
            .iter()
            .find(|s| s.failure.pid == sleeper.pid)
            .expect("a snapshot of it again");
        assert_eq!((it.failure.kind.as_str(), it.failure.pc), ("oom", None));
    }
    let _ = std::fs::remove_dir_all(out);
}

/// Which failures leave a snapshot, and how many: by default only crashes
/// (a fault, `abort()`), so that a script whose commands return 1 all day
/// writes none; `Signals` adds the other signal deaths, `Exits` any status
/// but 0; never more than the limit, the rest counted.
#[test]
fn process_failure_snapshots_are_filtered_and_limited() {
    let Some(dir) = crash_guest(Guest::X86_64) else {
        return;
    };
    let out = out_dir("filters");
    // Twenty children exiting 1, then one killed by SIGTERM, one calling
    // abort(), one faulting.
    const SCRIPT: &str = "term: signal 15\nabort: signal 6\nsegv: signal 11\n";
    let run = |snapshots: ProcessSnapshots, interp: bool| {
        let (stdout, outcome) = run_crash(&dir, Guest::X86_64, &["script"], snapshots, interp);
        assert!(outcome.success(), "{outcome:?}");
        assert_eq!(stdout, SCRIPT);
        let took: Vec<(String, Option<i32>, Option<i32>)> = outcome
            .process_snapshots
            .iter()
            .map(|s| {
                assert_eq!(s.result, Ok(()), "{s:?}");
                assert!(s.path.exists());
                (s.failure.kind.clone(), s.failure.signal, s.failure.code)
            })
            .collect();
        (took, outcome)
    };
    let sig = |kind: &str, n: i32| (kind.to_string(), Some(n), None);

    // The default, on the hardware and on the software CPU.
    for interp in [false, true] {
        let pattern = out.join(format!("default-{interp}-%n-%e-%s.nxs"));
        let (took, outcome) = run(pattern.into(), interp);
        assert_eq!(took, [sig("signal", 6), sig("fault", 11)]);
        assert_eq!(outcome.process_failures_skipped, 0);
        let names: Vec<_> = (outcome.process_snapshots.iter())
            .map(|s| s.path.file_name().unwrap().to_str().unwrap().to_string())
            .collect();
        let want = [
            format!("default-{interp}-1-crash-6.nxs"),
            format!("default-{interp}-2-crash-11.nxs"),
        ];
        assert_eq!(names, want);
    }

    // Every signal death.
    let pattern = ProcessSnapshots::new(out.join("signals-%n.nxs")).which(ProcessFailures::Signals);
    let (took, outcome) = run(pattern, false);
    assert_eq!(
        took,
        [sig("signal", 15), sig("signal", 6), sig("fault", 11)]
    );
    assert_eq!(outcome.process_failures_skipped, 0);
    // The abort()'s core: the thread that called it under crash_here.
    let aborted = &outcome.process_snapshots[1];
    let core = out.join("abort.core");
    let info = core_of(&aborted.path, None, &core);
    assert_eq!((info.signal, info.threads[0]), (6, aborted.failure.tid));
    debugger_reads(Guest::X86_64, &dir.join("crash"), &core, None, "abort");

    // Every failing exit, but two snapshots at most: the first two.
    let pattern = ProcessSnapshots::new(out.join("exits-%p.nxs"))
        .which(ProcessFailures::Exits)
        .limit(2);
    let (took, outcome) = run(pattern, false);
    let exit1 = ("exit".to_string(), None, Some(1));
    assert_eq!(took, [exit1.clone(), exit1]);
    assert_eq!(outcome.process_failures_skipped, 21);
    let rep = report::report(BufReader::new(
        std::fs::File::open(&outcome.process_snapshots[0].path).unwrap(),
    ))
    .unwrap();
    assert_eq!(rep.manifest.reason, "process 2: exit 1");
    let words = report::describe_failure(rep.failure.as_ref().unwrap());
    assert_eq!(words, "PID 2 (crash) exiting with status 1");

    // A pattern that names one file gets one snapshot.
    let (took, outcome) = run(out.join("one.nxs").into(), false);
    assert_eq!(took, [sig("signal", 6)]);
    assert_eq!(outcome.process_failures_skipped, 1);
    let _ = std::fs::remove_dir_all(out);
}

/// PID 1's own failure goes to its own snapshot when one is asked for
/// (`snapshot_on_failure`), and to a process snapshot otherwise; either
/// way its core shows where it crashed.
#[test]
fn pid_1_crashing_is_snapshotted_once_and_dumped() {
    let Some(dir) = crash_guest(Guest::X86_64) else {
        return;
    };
    setup_env();
    let out = out_dir("pid1");
    let (own, pattern) = (out.join("own.nxs"), out.join("process-%p.nxs"));
    let run = |own: Option<&Path>| {
        let mut b = Sandbox::builder()
            .work_dir(&dir)
            .command(["/work/crash", "segv"])
            .snapshot_on_process_failure(&pattern);
        if let Some(own) = own {
            b = b.snapshot_on_failure(own);
        }
        b.execute().unwrap()
    };
    let outcome = run(Some(&own));
    assert_eq!(outcome.signal, Some(11));
    assert_eq!(outcome.snapshot, Some(Ok(())));
    assert!(
        outcome.process_snapshots.is_empty(),
        "{:?}",
        outcome.process_snapshots
    );
    let rep = report::report(BufReader::new(std::fs::File::open(&own).unwrap())).unwrap();
    let f = rep.failure.as_ref().unwrap();
    assert_eq!((f.pid, f.kind.as_str(), f.addr), (1, "fault", Some(0x1234)));
    let core = out.join("own.core");
    let info = core_of(&own, None, &core);
    assert_eq!((info.pid, info.signal, info.threads[0]), (1, 11, f.tid));
    debugger_reads(Guest::X86_64, &dir.join("crash"), &core, None, "segv");

    let outcome = run(None);
    assert_eq!(outcome.signal, Some(11));
    assert_eq!(outcome.snapshot, None);
    let [snap] = &outcome.process_snapshots[..] else {
        panic!("one snapshot: {:?}", outcome.process_snapshots);
    };
    assert_eq!((snap.failure.pid, snap.result.clone()), (1, Ok(())));
    assert_eq!(snap.path, out.join("process-1.nxs"));
    let _ = std::fs::remove_dir_all(out);
}

/// The same from the command line: `nixvm run`'s options, the lines it
/// prints, `snapshot info` (for a person and as JSON) and `snapshot core`.
#[test]
fn the_cli_snapshots_process_failures_and_writes_cores() {
    let Some(dir) = crash_guest(Guest::X86_64) else {
        return;
    };
    let out = out_dir("cli");
    let nixvm = |args: &[&std::ffi::OsStr]| {
        let o = Command::new(NIXVM)
            .args(args)
            .env("NIXVM_CPU", "baseline")
            .output()
            .unwrap();
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        (o.status.code(), text(&o.stdout), text(&o.stderr))
    };
    let os = std::ffi::OsStr::new;
    let pattern = out.join("cli-%n.nxs");
    let (code, stdout, stderr) = nixvm(&[
        os("run"),
        os("--empty-root"),
        os("--workdir"),
        dir.as_os_str(),
        os("--snapshot-on-process-failure"),
        pattern.as_os_str(),
        os("--snapshot-process-failures"),
        os("signals"),
        os("--snapshot-process-limit"),
        os("2"),
        os("--"),
        os("/work/crash"),
        os("script"),
    ]);
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(
        stdout,
        "term: signal 15\nabort: signal 6\nsegv: signal 11\n"
    );
    let (first, second) = (out.join("cli-1.nxs"), out.join("cli-2.nxs"));
    let line = |pid: &str, sig: &str, path: &Path| {
        format!(
            "nixvm: snapshot of PID {pid} (crash) killed by signal {sig}: {}",
            path.display()
        )
    };
    // (The twenty children that exited 1 were 2 to 21; each of the next ones
    // has two threads beside it as it dies.)
    assert!(
        stderr.contains(&line("22", "15 (SIGTERM)", &first)),
        "{stderr}"
    );
    assert!(stderr.contains("killed by signal 6 (SIGABRT)"), "{stderr}");
    assert!(
        stderr.contains(&format!(": {}", second.display())),
        "{stderr}"
    );
    assert!(
        stderr.contains("nixvm: 1 more process failure(s) left no snapshot (the limit is 2)"),
        "{stderr}"
    );
    assert!(first.exists() && second.exists() && !out.join("cli-3.nxs").exists());

    let (code, info, stderr) = nixvm(&[os("snapshot"), os("info"), second.as_os_str()]);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(info.contains("process 25: signal 6"), "{info}");
    let failed = info.lines().find(|l| l.starts_with("  failed:")).unwrap();
    assert!(failed.contains("PID 25 (crash, thread "), "{failed}");
    assert!(failed.ends_with("killed by signal 6 (SIGABRT)"), "{failed}");
    let (code, json, _) = nixvm(&[os("snapshot"), os("info"), os("--json"), second.as_os_str()]);
    assert_eq!(code, Some(0));
    for want in [
        "\"failure\": {",
        "\"pid\": 25",
        "\"kind\": \"signal\"",
        "\"signal_name\": \"SIGABRT\"",
    ] {
        assert!(json.contains(want), "no {want} in {json}");
    }

    // The core of the process it was taken for, and of another.
    let core = out.join("cli.core");
    let (code, text, stderr) = nixvm(&[
        os("snapshot"),
        os("core"),
        second.as_os_str(),
        os("-o"),
        core.as_os_str(),
    ]);
    assert_eq!(code, Some(0), "{stderr}");
    let head = format!(
        "core of PID 25 (crash), 4 threads, killed by signal 6 (SIGABRT): {}\n",
        core.display()
    );
    assert!(text.starts_with(&head), "{text}");
    assert!(text.contains("  executable: /work/crash\n"), "{text}");
    debugger_reads(Guest::X86_64, &dir.join("crash"), &core, None, "abort");
    let core1 = out.join("cli.1.core");
    let (code, json, stderr) = nixvm(&[
        os("snapshot"),
        os("core"),
        second.as_os_str(),
        os("--pid"),
        os("1"),
        os("--json"),
        os("-o"),
        core1.as_os_str(),
    ]);
    assert_eq!(code, Some(0), "{stderr}");
    for want in [
        "\"pid\": 1,",
        "\"threads\": [1],",
        "\"signal\": 0,",
        "\"machine\": \"x86_64\"",
    ] {
        assert!(json.contains(want), "no {want} in {json}");
    }
    assert_eq!(&std::fs::read(&core1).unwrap()[..4], b"\x7fELF");

    // What it can't dump it says, and leaves no file.
    let none = out.join("none.core");
    let (code, _, stderr) = nixvm(&[
        os("snapshot"),
        os("core"),
        second.as_os_str(),
        os("--pid"),
        os("4242"),
        os("-o"),
        none.as_os_str(),
    ]);
    assert_eq!(code, Some(1));
    assert!(
        stderr.contains("the snapshot has no process 4242"),
        "{stderr}"
    );
    assert!(!none.exists());
    let (code, _, stderr) = nixvm(&[os("snapshot"), os("core"), second.as_os_str()]);
    assert_eq!(code, Some(1));
    assert!(stderr.contains("-o"), "{stderr}");
    // Options that need the pattern say so.
    let (code, _, stderr) = nixvm(&[
        os("run"),
        os("--empty-root"),
        os("--snapshot-process-limit"),
        os("2"),
        os("--"),
        os("/work/crash"),
    ]);
    assert_ne!(code, Some(0));
    assert!(stderr.contains("--snapshot-on-process-failure"), "{stderr}");
    let _ = std::fs::remove_dir_all(out);
}

/// A dynamically linked process: the libraries it maps are files the
/// snapshot keeps by reference, so their unchanged pages are not in the
/// core — `NT_FILE` names them, and a debugger given the guest's root reads
/// them there (the backtraces run through libc's frames).
#[test]
fn a_core_leaves_mapped_files_to_the_debuggers_sysroot() {
    let Some(dir) = crash_guest(Guest::Dynamic) else {
        return;
    };
    setup_env();
    let out = out_dir("dynamic");
    // A root with the host's libraries the program needs, where it expects
    // them.
    let root = out.join("root");
    let Some(ldd) = tool("ldd", &[dir.join("crash_dyn").as_os_str()]) else {
        eprintln!("skipping: no ldd to find the dynamic guest's libraries with");
        return;
    };
    let libs: Vec<&str> = ldd
        .split_whitespace()
        .filter(|w| w.starts_with('/') && Path::new(w).is_file())
        .collect();
    assert!(libs.iter().any(|l| l.contains("libc.so")), "{ldd}");
    for lib in &libs {
        let to = root.join(lib.trim_start_matches('/'));
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        std::fs::copy(lib, to).unwrap();
    }
    let pattern = out.join("dyn-%p.nxs");
    let capture = Capture::new();
    let outcome = Sandbox::builder()
        .root_dir(&root)
        .work_dir(&dir)
        .command(["/work/crash_dyn", "child", "segv"])
        .stdout(capture.writer())
        .snapshot_on_process_failure(&pattern)
        .execute()
        .unwrap();
    assert!(outcome.success(), "{outcome:?}");
    assert_eq!(
        String::from_utf8(capture.contents()).unwrap(),
        "segv: signal 11\n"
    );
    let [snap] = &outcome.process_snapshots[..] else {
        panic!("one snapshot: {:?}", outcome.process_snapshots);
    };
    let core = out.join("dyn.core");
    let info = core_of(&snap.path, None, &core);
    assert_eq!((info.pid, info.signal, info.threads.len()), (2, 11, 4));
    // libc's text is the file's: not in the core, and said so.
    assert!(info.file_bytes > 0, "{info:?}");
    assert!(info.files.iter().any(|f| f.contains("libc.so")), "{info:?}");
    if let Some(notes) = tool("readelf", &[std::ffi::OsStr::new("-n"), core.as_os_str()]) {
        assert!(notes.contains("NT_FILE"), "{notes}");
        assert!(notes.contains("libc.so"), "{notes}");
    } else {
        eprintln!("skipping: no readelf to list the core's notes with");
    }
    debugger_reads(
        Guest::Dynamic,
        &dir.join("crash_dyn"),
        &core,
        Some(&root),
        "segv",
    );
    let _ = std::fs::remove_dir_all(out);
}
