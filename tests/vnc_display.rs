//! nixvm's built-in display over VNC, end to end: a guest Wayland client
//! (`tests/guest/wayland_client.c`, the wire protocol by hand) maps a
//! window of one color; a VNC viewer (`tests/rfb`) sees it, types the key
//! that makes the client copy text (which the viewer then receives as cut
//! text), gives the guest text of its own and types the key that makes the
//! client paste it — the client exits 0 if it read the viewer's text.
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
use rfb::{Client, Got};

/// A guest root holding the client, `None` without a compiler.
fn root() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("vnc_display_root");
        std::fs::create_dir_all(dir.join("tmp")).expect("create guest root");
        let out = Command::new("gcc")
            .args(["-static", "-O1", "-w", "-o"])
            .arg(dir.join("wayland_client"))
            .arg("tests/guest/wayland_client.c")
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

const COLOR: [u8; 3] = [0xc0, 0x30, 0x60];

fn press(c: &mut Client, sym: u32) {
    c.key(sym, true);
    c.key(sym, false);
}

fn the_display_over_vnc(ncpus: usize) {
    let Some(root) = root() else { return };
    let sandbox = Sandbox::builder()
        .root_dir(root)
        .display(320, 240)
        .ncpus(ncpus)
        .command([
            "/wayland_client",
            "clip",
            "c03060",
            "copied in the guest",
            "pasted from VNC",
        ])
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
    assert_eq!((c.w, c.h), (320, 240));
    c.set_encodings(&[16, 0]);
    // The window, as the viewer sees it.
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut incremental = false;
    loop {
        c.request(incremental);
        incremental = true;
        c.update();
        if c.fb[120 * 320 + 160] == COLOR {
            break;
        }
        assert!(
            !run.is_finished(),
            "the guest exited before its window showed: {:?}",
            run.join()
        );
        assert!(Instant::now() < deadline, "no window after 60s");
    }
    assert!(
        c.fb.iter().all(|p| *p == COLOR),
        "the window fills the screen"
    );

    // Guest to viewer: C makes the client copy; the viewer gets cut text.
    press(&mut c, u32::from(b'c'));
    let Got::CutText(text) = c.until(|g| matches!(g, Got::CutText(_))) else {
        unreachable!()
    };
    assert_eq!(text, b"copied in the guest");

    // Viewer to guest: cut text, then V makes the client paste it.
    c.cut_text(b"pasted from VNC", false);
    press(&mut c, u32::from(b'v'));
    let deadline = Instant::now() + Duration::from_secs(60);
    while !run.is_finished() {
        assert!(Instant::now() < deadline, "the paste never happened");
        std::thread::sleep(Duration::from_millis(20));
    }
    let code = run.join().expect("the VM thread").expect("the VM ran");
    assert_eq!(code, 0, "the client pasted the viewer's text");
}

#[test]
fn the_display_over_vnc_with_its_clipboard() {
    nixvm::env::Env::from_process().install();
    the_display_over_vnc(1);
}

#[test]
fn the_display_over_vnc_with_several_cpus() {
    nixvm::env::Env::from_process().install();
    the_display_over_vnc(4);
}
