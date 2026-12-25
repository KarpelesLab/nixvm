//! The v1 management protocol end to end, over an inherited socket pair
//! and an on-disk listener shared with legacy clients.
#![cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cli"))]

use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use nixvm::sandbox::control::{request, wire};

const NIXVM: &str = env!("CARGO_BIN_EXE_nixvm");

#[path = "guest/attached.rs"]
mod fixture;

struct Vm(Child);

impl Vm {
    fn start(cmd: &mut Command, dir: &Path) -> Self {
        let mut vm = Self(
            cmd.arg("--workdir")
                .arg(dir)
                .args(["--env", "LAUNCH_ENV=retained", "--", "/work/attached"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut ready = String::new();
        BufReader::new(vm.0.stdout.as_mut().unwrap())
            .read_line(&mut ready)
            .unwrap();
        assert_eq!(ready, "ready\n");
        vm
    }
}

impl Drop for Vm {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Client {
    reader: BufReader<UnixStream>,
    out: UnixStream,
}

impl Client {
    fn new(mut conn: UnixStream) -> Self {
        conn.set_read_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        let mut reader = BufReader::new(conn.try_clone().unwrap());
        wire::hello(&mut reader, &mut conn).unwrap();
        Self { reader, out: conn }
    }

    fn request(&mut self, id: u64, cmd: &str) {
        wire::send(&mut self.out, id, "request", cmd.as_bytes()).unwrap();
    }

    fn response(&mut self, id: u64, kind: &str) -> Vec<u8> {
        let f = wire::read(&mut self.reader).unwrap();
        assert_eq!(
            (f.id, f.kind.as_str()),
            (id, kind),
            "{}",
            String::from_utf8_lossy(&f.payload)
        );
        f.payload
    }

    fn command(&mut self, id: u64, cmd: &str) -> String {
        self.request(id, cmd);
        String::from_utf8(self.response(id, "ok")).unwrap()
    }
}

#[test]
fn inherited_control_multiplexes_exec_and_snapshots() {
    let Some(dir) = fixture::guest_dir("control") else {
        return;
    };
    let (client, server) = UnixStream::pair().unwrap();
    // Pass the socket through std::process's stderr slot. Move it to fd 3
    // before exec and keep both of the guest's stdin/stdout intact.
    let mut cmd = Command::new("sh");
    cmd.args([
        "-c",
        "exec \"$@\" 3<&2 2>/dev/null",
        "pass-fd",
        NIXVM,
        "run",
        "--empty-root",
        "--control-fd",
        "3",
        "--max-cpus",
        "2",
        "--no-network",
    ])
    .stderr(Stdio::from(OwnedFd::from(server)))
    .env("NIXVM_NET", "host");
    let mut vm = Vm::start(&mut cmd, dir);
    let mut c = Client::new(client);
    let caps = c.command(1, "capabilities");
    assert!(caps.contains("protocol 1\n"));
    assert!(
        !caps.contains("vnc-control"),
        "no screen, no listener: {caps}"
    );
    assert!(c.command(2, "network").contains("network none"));
    c.request(3, "invalid");
    assert!(c.response(3, "error").starts_with(b"unknown request"));
    c.command(4, "pause");
    assert!(c.command(5, "status").contains("paused yes"));
    c.request(6, "snapshot digest");
    let mut image = Vec::new();
    loop {
        let f = wire::read(&mut c.reader).unwrap();
        assert_eq!(f.id, 6);
        if f.kind == "ok" {
            break;
        }
        assert_eq!(f.kind, "data", "{}", String::from_utf8_lossy(&f.payload));
        image.extend(f.payload);
    }
    nixvm::snapshot::info(image.as_slice()).unwrap();
    // No reconnect or second hello. This very connection continues on a
    // new host process, still paused, with its original request sequence.
    let next = c.command(7, "update restart");
    assert!(next.contains("ram-transfer shared\n"), "{next}");
    assert!(next.contains("host-pid "));
    assert!(!next.contains(&format!("host-pid {}\n", vm.0.id())));
    c.request(8, "exec\0/work/attached\0pipe");
    assert!(c.response(8, "ready").starts_with(b"pid "));
    wire::send(&mut c.out, 8, "data", b"xyz\x00\xff\n").unwrap();
    wire::send(&mut c.out, 8, "eof", &[]).unwrap();
    c.response(8, "ack");
    c.request(9, "resume");
    let mut data = Vec::new();
    let (mut resumed, mut exited) = (false, false);
    while !resumed || !exited {
        let f = wire::read(&mut c.reader).unwrap();
        match (f.id, f.kind.as_str()) {
            (8, "data") => data.extend(f.payload),
            (8, "ok") => {
                exited = true;
                assert_eq!(f.payload, b"exit 37\n");
            }
            (9, "ok") => resumed = true,
            _ => panic!("unexpected frame {f:?}"),
        }
    }
    assert_eq!(data, b"retained\nxyz\x00\xff\nstderr\n");
    c.request(10, "exec\0/work/attached\0spin");
    c.response(10, "ready");
    wire::send(&mut c.out, 10, "cancel", &[]).unwrap();
    assert_eq!(c.response(10, "error"), b"cancelled");
    assert!(c.command(11, "processes").contains("pid"));
    c.request(12, "signal invalid 0");
    c.response(12, "error");
    c.command(13, "freeze");
    c.request(14, "exec tty 100 40\0/work/attached\0tty");
    let ready = String::from_utf8(c.response(14, "ready")).unwrap();
    assert!(ready.contains("mode tty"));
    let pid = ready.split_whitespace().nth(1).unwrap();
    wire::send(&mut c.out, 14, "detach", &[]).unwrap();
    c.response(14, "ok");
    assert!(
        c.command(15, "sessions")
            .contains(&format!("{pid}\ttty\tno"))
    );
    c.request(16, &format!("attach {pid}"));
    assert_eq!(c.response(16, "ready"), ready.as_bytes());
    wire::send(&mut c.out, 16, "cancel", &[]).unwrap();
    c.response(16, "error");
    assert!(c.command(17, "status").contains("paused yes"));
    c.command(18, "thaw");
    // A VM without a screen has no VNC listener to control, after an
    // update too.
    assert_eq!(c.command(19, "vnc status"), "control no\n");
    c.request(20, "vnc enable");
    c.response(20, "error");
    c.request(21, "vnc password set\0secret");
    c.response(21, "error");
    c.command(22, "stop");
    assert!(vm.0.wait().unwrap().success());
}

#[test]
fn socket_serves_events_graphics_and_terminal() {
    let Some(dir) = fixture::guest_dir("control") else {
        return;
    };
    let path = dir.join(format!("control-{}.sock", std::process::id()));
    let mut vm = Vm::start(
        Command::new(NIXVM)
            .args(["run", "--empty-root", "--control"])
            .arg(&path)
            .args(["--display", "320x200"]),
        dir,
    );
    let mut c = Client::new(UnixStream::connect(&path).unwrap());
    c.command(1, "subscribe");
    let mut line = String::new();
    request(&path, "pause")
        .unwrap()
        .read_to_string(&mut line)
        .unwrap();
    assert_eq!(line, "ok\n");
    assert_eq!(c.response(0, "event"), b"pause");
    c.command(2, "unsubscribe");
    c.command(3, "resume");
    let ctl = || {
        let mut cmd = Command::new(NIXVM);
        cmd.args(["ctl", "--control"]).arg(&path);
        cmd
    };
    let mut tty = ctl()
        .args(["exec", "-t", "--", "/work/attached", "tty"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    tty.stdin.take().unwrap().write_all(b"next\n").unwrap();
    let output = tty.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(42));
    assert!(output.stdout.ends_with(b"window 80 24\r\n"));
    let output = ctl()
        .args(["exec", "/work/attached", "spaces and\nnewlines"])
        .output()
        .unwrap();
    assert_eq!(output.stdout, b"spaces and\nnewlines\n");
    let output = ctl()
        .args(["exec", "-d", "-T", "--", "/work/attached", "pipe"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let result = String::from_utf8(output.stdout).unwrap();
    let pid = result.trim().strip_prefix("pid ").unwrap();
    let output = ctl().args(["attach", pid]).output().unwrap();
    assert_eq!(output.status.code(), Some(37));
    assert_eq!(output.stdout, b"retained\nstderr\n");
    assert!(c.command(4, "console").contains("width 320"));
    c.command(5, "console key 30 down");
    c.command(6, "console key 30 up");
    let screen = ctl().args(["console", "frame"]).output().unwrap();
    assert!(screen.status.success());
    let header = b"P6\n320 200\n255\n";
    assert!(screen.stdout.starts_with(header));
    assert_eq!(screen.stdout.len(), header.len() + 320 * 200 * 3);
    #[cfg(feature = "vnc")]
    {
        c.request(7, "vnc");
        c.response(7, "ready");
        assert_eq!(c.response(7, "data"), b"RFB 003.008\n");
        wire::send(&mut c.out, 7, "cancel", &[]).unwrap();
        c.response(7, "error");
    }
    assert!(c.command(8, "snapshot-status").contains("available yes"));
    let updated = c.command(9, "update restart");
    assert!(updated.contains("host-pid "));
    assert!(!updated.contains(&format!("host-pid {}\n", vm.0.id())));
    drop(c);
    let mut c = Client::new(UnixStream::connect(&path).unwrap());
    assert!(c.command(1, "console").contains("width 320"));
    c.command(2, "stop");
    assert!(vm.0.wait().unwrap().success());
    assert!(!path.exists());
}

#[test]
fn no_workdir_omits_the_implicit_host_mount() {
    let Some(dir) = fixture::guest_dir("control") else {
        return;
    };
    let run = |args: &[&str]| {
        Command::new(NIXVM)
            .current_dir(dir)
            .args(["run", "--no-network", "--no-workdir"])
            .args(args)
            .output()
            .unwrap()
    };
    let output = run(&["--root", ".", "--", "/attached"]);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"ready\n");
    let output = run(&["--empty-root", "--", "/work/attached"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("/work/attached"));
    let output = run(&["--workdir", ".", "--", "/work/attached"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("conflicts"));
}

#[test]
fn invalid_control_fd_is_a_clean_diagnostic() {
    for value in ["-1", "0", "2", "2147483647", "nonnumeric"] {
        let output = Command::new(NIXVM)
            .args(["run", "--control-fd", value, "--", "/missing"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&output.stderr).contains("--control-fd"));
    }
}
