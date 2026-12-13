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
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use nixvm::kernel::RestoreOptions;
use nixvm::sandbox::{Capture, LimitHit, Sandbox};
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
        .args(["run", "--control"])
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
    assert_eq!(restored.backend(), "interp-x86");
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

/// A guest booted on KVM's own CPU (no `NIXVM_CPU=baseline`) may have
/// seen — and glibc would use — XSAVEC and the rest of CPUID leaf 0xD,
/// which nixvm's interpreter lacks: its snapshot is refused there, naming
/// them, rather than restored to die of SIGILL.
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
        || !flags.contains(&"xsavec")
    {
        eprintln!("skipping: no KVM, or a CPU without XSAVEC");
        return;
    }
    let sock = scratch("realcpu.sock");
    let snap = scratch("realcpu.nxs");
    let mut run = Command::new(NIXVM)
        .args(["run", "--control"])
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
        err.contains("CPU features") && err.contains("xsavec") && err.contains("xsaveopt"),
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
        .args(["run", "--control"])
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
        .args(["run", "--control"])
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
        .args(["run", "--control"])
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
