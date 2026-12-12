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
