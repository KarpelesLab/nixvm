//! The KMS display over VNC, end to end: the raw-ioctl KMS client
//! (`tests/guest/kms_dumb.c`) modesets and leaves a picture up; a VNC viewer
//! (`tests/rfb`) connected to `Sandbox::console()` sees it, and its key
//! press reaches the client through `/dev/input/event0`, which repaints
//! the screen — the viewer sees that too — and exits 0.
//!
//! Needs `gcc` with static libraries on an x86-64 Linux host; it skips
//! itself otherwise, printing why.
#![cfg(all(feature = "vnc", target_os = "linux", target_arch = "x86_64"))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use nixvm::Sandbox;
use nixvm::vnc::{self, Listener, Options};

mod rfb;
use rfb::Client;

fn root() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("vnc_kms_root");
        std::fs::create_dir_all(dir.join("tmp")).expect("create guest root");
        let out = Command::new("gcc")
            .args(["-static", "-O1", "-w", "-o"])
            .arg(dir.join("kms_dumb"))
            .arg("tests/guest/kms_dumb.c")
            .output();
        match out {
            Ok(o) if o.status.success() => Some(dir),
            Ok(o) => {
                eprintln!(
                    "can't build the client, skipping: {}",
                    String::from_utf8_lossy(&o.stderr)
                );
                None
            }
            Err(e) => {
                eprintln!("no gcc, skipping: {e}");
                None
            }
        }
    })
    .as_deref()
}

/// Ask for updates until `ok` holds of the viewer's framebuffer.
fn until(
    c: &mut Client,
    run: &std::thread::JoinHandle<impl Send>,
    what: &str,
    ok: impl Fn(&Client) -> bool,
) {
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut incremental = false;
    loop {
        c.request(incremental);
        incremental = true;
        c.update();
        if ok(c) {
            return;
        }
        assert!(!run.is_finished(), "the guest exited before {what}");
        assert!(Instant::now() < deadline, "no {what} after 60s");
    }
}

#[test]
fn the_kms_display_over_vnc() {
    nixvm::env::Env::from_process().install();
    let Some(root) = root() else { return };
    let sandbox = Sandbox::builder()
        .root_dir(root)
        .kms(320, 200)
        .command(["/kms_dumb"])
        .build();
    let console = sandbox.console().expect("a console");
    let server = vnc::serve(
        console,
        Listener::bind("127.0.0.1:0").expect("bind"),
        Options::default(),
    )
    .expect("serve");
    let run = std::thread::spawn(move || sandbox.run());
    let mut c = Client::open(server.addr(), 8, None, true).expect("handshake");
    assert_eq!((c.w, c.h), (320, 200), "the connector's preferred mode");
    c.set_encodings(&[16, 0]);
    // Top half green, bottom half white (the viewer's pixels are RGB).
    until(&mut c, &run, "the client's picture", |c| {
        c.fb[10 * 320 + 160] == [0, 0xff, 0] && c.fb[190 * 320 + 160] == [0xff; 3]
    });
    // `a`: the client reads KEY_A and paints it all blue.
    c.key(u32::from(b'a'), true);
    c.key(u32::from(b'a'), false);
    until(&mut c, &run, "the repaint", |c| {
        c.fb.iter().all(|p| *p == [0, 0, 0xff])
    });
    let code = run.join().expect("the VM thread").expect("the VM ran");
    assert_eq!(code, 0);
}

/// A file restore chooses its own listener. Two updates later, the original
/// authenticated RFB connection and its ZRLE stream must still work, including
/// keyboard input to the current VM.
#[cfg(feature = "cli")]
#[test]
fn restored_vnc_viewer_survives_two_live_updates() {
    use nixvm::sandbox::Capture;
    use std::io::{BufRead, BufReader};
    use std::process::{Child, Stdio};

    struct Vm(Child);
    impl Drop for Vm {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    nixvm::env::Env::from_process().install();
    let Some(root) = root() else { return };
    let stdout = Capture::new();
    let vm = Sandbox::builder()
        .root_dir(root)
        .kms(320, 200)
        .stdout(stdout.writer())
        .command(["/kms_dumb"])
        .build();
    let ctl = vm.controller();
    let run = std::thread::spawn(move || vm.run());
    let deadline = Instant::now() + Duration::from_secs(60);
    while !stdout.contents().ends_with(b"READY\n") {
        assert!(!run.is_finished() && Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(10));
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let image = dir.join("vnc_kms.nvm");
    let path = dir.join(format!("vnc-kms-{}.sock", std::process::id()));
    ctl.snapshot_and_stop(std::fs::File::create(&image).unwrap())
        .unwrap();
    let _ = run.join().unwrap();

    const NIXVM: &str = env!("CARGO_BIN_EXE_nixvm");
    let mut vm = Vm(Command::new(NIXVM)
        .args([
            "restore",
            "--vnc",
            "127.0.0.1:0",
            "--vnc-password",
            "secret",
            "--control",
        ])
        .arg(&path)
        .arg(&image)
        .stderr(Stdio::piped())
        .spawn()
        .unwrap());
    let mut stderr = BufReader::new(vm.0.stderr.take().unwrap());
    let mut line = String::new();
    let addr = loop {
        line.clear();
        assert_ne!(stderr.read_line(&mut line).unwrap(), 0, "no VNC listener");
        eprint!("{line}");
        if let Some(a) = line.strip_prefix("nixvm: VNC on ") {
            break a.split_once(": ").unwrap().0;
        }
    };
    let mut c = Client::open(addr, 8, Some("secret"), true).expect("handshake");
    let log = std::thread::spawn(move || {
        for line in stderr.lines().map_while(Result::ok) {
            eprintln!("{line}");
        }
    });
    c.set_encodings(&[16, 0]);
    let mut pids = Vec::new();
    for i in 0..=2 {
        c.request(false);
        c.update();
        assert_eq!(c.fb[10 * 320 + 160], [0, 255, 0]);
        assert_eq!(c.fb[190 * 320 + 160], [255; 3]);
        if i == 2 {
            break;
        }
        let res = Command::new(NIXVM)
            .args(["ctl", "--control"])
            .arg(&path)
            .args(["update", "restart"])
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "{}",
            String::from_utf8_lossy(&res.stderr)
        );
        let msg = String::from_utf8(res.stdout).unwrap();
        let pid = msg
            .lines()
            .find_map(|s| s.strip_prefix("host-pid "))
            .unwrap();
        pids.push(pid.parse::<u32>().unwrap());
    }
    assert_ne!(pids[0], pids[1]);
    c.key(u32::from(b'a'), true);
    c.key(u32::from(b'a'), false);
    until(&mut c, &log, "the repaint on the replacement VM", |c| {
        c.fb.iter().all(|p| *p == [0, 0, 0xff])
    });
    assert!(vm.0.wait().unwrap().success());
    log.join().unwrap();
    std::fs::remove_file(image).unwrap();
}

/// A VM started without `--vnc` gets a listener through the control socket,
/// whose password and state are changed there, before and after live
/// updates (when the worker relays the commands to the supervisor, which
/// keeps the listener and its settings).
#[cfg(feature = "cli")]
#[test]
fn the_listener_is_controlled_through_the_control_socket() {
    use std::io::{Read, Write};
    use std::process::{Child, Stdio};

    struct Vm(Child);
    impl Drop for Vm {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    const NIXVM: &str = env!("CARGO_BIN_EXE_nixvm");

    let Some(root) = root() else { return };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join(format!("vnc-ctl-{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let ctl = |args: &[&str], stdin: &str| -> Result<String, String> {
        let mut child = Command::new(NIXVM)
            .args(["ctl", "--control"])
            .arg(&path)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(stdin.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        if out.status.success() {
            Ok(String::from_utf8(out.stdout).unwrap())
        } else {
            Err(String::from_utf8(out.stderr).unwrap())
        }
    };
    let field = |reply: &str, key: &str| -> String {
        reply
            .lines()
            .find_map(|l| l.strip_prefix(key)?.strip_prefix(' '))
            .unwrap_or_else(|| panic!("no {key} in {reply}"))
            .to_owned()
    };
    let hung_up = |c: &mut Client| {
        c.s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let mut b = [0u8; 4096];
        loop {
            match c.s.read(&mut b) {
                Ok(0) | Err(_) => return true,
                Ok(_) => {}
            }
        }
    };

    // Opting out on the command line: refused for an address other
    // machines can reach, and beside a password.
    for (args, why) in [
        (&["--vnc", "0.0.0.0:0", "--vnc-no-password"][..], "reached"),
        (
            &[
                "--vnc",
                "127.0.0.1:0",
                "--vnc-no-password",
                "--vnc-password",
                "x",
            ][..],
            "conflicts",
        ),
    ] {
        let out = Command::new(NIXVM)
            .args(["run", "--root"])
            .arg(root)
            .args(["--kms", "320x200"])
            .args(args)
            .args(["--", "/kms_dumb"])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains(why), "{err}");
    }

    let mut vm = Vm(Command::new(NIXVM)
        .args(["run", "--root"])
        .arg(root)
        .args(["--kms", "320x200", "--no-network", "--control"])
        .arg(&path)
        .args(["--", "/kms_dumb"])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap());
    let mut out = std::io::BufReader::new(vm.0.stdout.take().unwrap());
    let mut line = String::new();
    while line != "READY\n" {
        line.clear();
        assert_ne!(
            std::io::BufRead::read_line(&mut out, &mut line).unwrap(),
            0,
            "the guest exited"
        );
    }
    let _drain = std::thread::spawn(move || std::io::copy(&mut out, &mut std::io::sink()));

    let caps = ctl(&["capabilities"], "").unwrap();
    assert!(caps.contains(" vnc-control"), "{caps}");
    let status = ctl(&["vnc", "status"], "").unwrap();
    assert!(status.contains("listening no\n"), "{status}");
    assert!(status.contains("control yes\n"), "{status}");
    // No password chosen: a TCP listener makes one up and says it.
    let on = ctl(&["vnc", "enable", "127.0.0.1:0"], "").unwrap();
    let addr = field(&on, "address");
    let generated = field(&on, "password");
    assert_eq!(generated.len(), 8);
    let mut a = Client::open(&addr, 8, Some(&generated), true).expect("generated password");
    assert!(Client::open(&addr, 8, None, true).is_err());
    assert!(ctl(&["vnc", "enable"], "").unwrap_err().contains("already"));
    assert!(
        ctl(&["vnc", "password", "set", "pw"], "").is_err(),
        "no word"
    );
    ctl(&["vnc", "password", "set"], "second\n").unwrap();
    let mut b = Client::open(&addr, 8, Some("second"), true).expect("the new password");
    assert!(Client::open(&addr, 8, Some(&generated), true).is_err());
    b.set_encodings(&[16, 0]);

    // The supervisor keeps the listener, its viewers and settings.
    for _ in 0..2 {
        let up = ctl(&["update", "restart"], "").unwrap();
        assert!(up.contains("host-pid "), "{up}");
    }
    b.request(false);
    b.update();
    assert_eq!(b.fb[10 * 320 + 160], [0, 255, 0], "a viewer kept");
    let status = ctl(&["vnc", "status"], "").unwrap();
    assert!(status.contains("listening yes\n"), "{status}");
    assert!(status.contains("auth password\n"), "{status}");
    assert!(status.contains("viewers 2\n"), "{status}");
    assert!(ctl(&["capabilities"], "").unwrap().contains(" vnc-control"));
    let file = dir.join(format!("vnc-ctl-{}.pw", std::process::id()));
    std::fs::write(&file, "third\n").unwrap();
    ctl(
        &["vnc", "password", "set", "--file", file.to_str().unwrap()],
        "",
    )
    .unwrap();
    std::fs::remove_file(&file).unwrap();
    let _c = Client::open(&addr, 8, Some("third"), true).expect("from a file");
    let fresh = field(
        &ctl(&["vnc", "password", "generate"], "").unwrap(),
        "password",
    );
    let _d = Client::open(&addr, 8, Some(&fresh), true).expect("generated again");
    let none = ctl(&["vnc", "password", "none"], "").unwrap();
    assert!(none.contains("any local user"), "{none}");
    let mut e = Client::open(&addr, 8, None, true).expect("no password");

    ctl(&["vnc", "disconnect"], "").unwrap();
    assert!(hung_up(&mut a) && hung_up(&mut e), "viewers dropped");
    let status = ctl(&["vnc", "status"], "").unwrap();
    assert!(status.contains("listening yes\n"), "{status}");
    ctl(&["vnc", "disable"], "").unwrap();
    assert!(std::net::TcpStream::connect(&addr).is_err(), "stopped");
    let status = ctl(&["vnc", "status"], "").unwrap();
    assert!(status.contains("listening no\n"), "{status}");
    assert!(status.contains("auth none\n"), "{status}");
    ctl(&["update", "restart"], "").unwrap();
    // Re-enabled at the last address, still without a password.
    let on = ctl(&["vnc", "enable"], "").unwrap();
    assert_eq!(field(&on, "address"), addr);
    assert!(on.contains("warning "), "{on}");
    let mut f = Client::open(&addr, 8, None, true).expect("re-enabled");
    f.set_encodings(&[16, 0]);
    f.key(u32::from(b'a'), true);
    f.key(u32::from(b'a'), false);
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    loop {
        f.request(true);
        f.update();
        if f.fb.iter().all(|p| *p == [0, 0, 0xff]) {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "no repaint");
    }
    assert!(vm.0.wait().unwrap().success());
}
