//! X11 apps on nixvm's built-in display, end to end: the guest's own
//! Xwayland, rootless, with nixvm as its window manager (`--x11`). A raw-wire
//! X client (`tests/guest/x11_client.c`, no Xlib) maps a window, which a VNC
//! viewer (`tests/rfb`) sees filling the screen; keys typed in the viewer
//! reach it; the dialog it opens shows centered at its own size, an
//! override-redirect window where X put it; text it copies (large: INCR)
//! reaches the viewer as cut text, and the viewer's (large too) reaches it
//! when it pastes. Then real X apps from the root:
//! xterm, which reads a line typed in the viewer, and xeyes on screen.
//!
//! Needs a guest root with Xwayland, named by `NIXVM_X11_ROOT` (an Alpine
//! root with `xwayland xterm xeyes font-misc-misc`; see the README's GUI
//! section), and `gcc` with static libraries on an x86-64 Linux host; it
//! skips itself otherwise, printing why.
#![cfg(all(feature = "vnc", target_os = "linux", target_arch = "x86_64"))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use nixvm::Sandbox;
use nixvm::vnc::{self, Listener, Options};

mod rfb;
use rfb::{Client, Got};

/// The guest root with Xwayland, `None` (with a note) without one.
fn root() -> Option<PathBuf> {
    let Some(root) = std::env::var_os("NIXVM_X11_ROOT") else {
        eprintln!("NIXVM_X11_ROOT names no root with Xwayland; skipping");
        return None;
    };
    let root = PathBuf::from(root);
    if !root.join("usr/bin/Xwayland").exists() {
        eprintln!("{} has no usr/bin/Xwayland; skipping", root.display());
        return None;
    }
    Some(root)
}

/// A directory holding the clients (the X one and the Wayland one of
/// `tests/display.rs`), `None` without a compiler.
fn client_dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("x11_display_bin");
        std::fs::create_dir_all(&dir).expect("create the clients' directory");
        for name in ["x11_client", "wayland_client"] {
            let out = Command::new("gcc")
                .args(["-static", "-O1", "-w", "-o"])
                .arg(dir.join(name))
                .arg(format!("tests/guest/{name}.c"))
                .output();
            match out {
                Ok(o) if o.status.success() => {}
                Ok(o) => {
                    eprintln!(
                        "can't build {name}, skipping: {}",
                        String::from_utf8_lossy(&o.stderr)
                    );
                    return None;
                }
                Err(e) => {
                    eprintln!("no gcc, skipping: {e}");
                    return None;
                }
            }
        }
        Some(dir)
    })
    .as_deref()
}

const W: usize = 320;
const H: usize = 240;
const COLOR: [u8; 3] = [0xc0, 0x30, 0x60];
const DIALOG: [u8; 3] = [0x30, 0x60, 0xc0];

/// Byte `i` of the client's test text from `seed`.
fn pattern(len: usize, seed: usize) -> Vec<u8> {
    let alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789\n";
    (0..len).map(|i| alphabet[(i + seed) % 37]).collect()
}

fn press(c: &mut Client, sym: u32) {
    c.key(sym, true);
    c.key(sym, false);
}

type Run = std::thread::JoinHandle<Result<i32, nixvm::Error>>;

/// A sandbox running `command` with X, served over VNC; the viewer.
fn start(root: &Path, ncpus: usize, command: &[&str]) -> (Client, Run, vnc::Server) {
    start_with(root, ncpus, command, |b| b)
}

/// [`start`], with more of the sandbox set by `more`.
fn start_with(
    root: &Path,
    ncpus: usize,
    command: &[&str],
    more: impl FnOnce(nixvm::sandbox::SandboxBuilder) -> nixvm::sandbox::SandboxBuilder,
) -> (Client, Run, vnc::Server) {
    let mut b = Sandbox::builder()
        .root_dir(root)
        .display(W as u32, H as u32)
        .x11()
        .ncpus(ncpus)
        .command(command.iter().copied());
    if let Some(dir) = client_dir() {
        b = b.bind_ro(dir, "/opt/x11test");
    }
    let sandbox = more(b).build();
    let server = vnc::serve(
        sandbox.console().expect("a console"),
        Listener::bind("127.0.0.1:0").expect("bind"),
        Options::default(),
    )
    .expect("serve");
    let run = std::thread::spawn(move || sandbox.run());
    let mut c = Client::open(server.addr(), 8, None, true).expect("handshake");
    assert_eq!((c.w, c.h), (W as u16, H as u16));
    c.set_encodings(&[16, 0]);
    (c, run, server)
}

/// Update the viewer's picture until `ok` holds of it.
fn until_shown(c: &mut Client, run: &Run, what: &str, ok: impl Fn(&[[u8; 3]]) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        c.request(true);
        c.update();
        if ok(&c.fb) {
            return;
        }
        assert!(!run.is_finished(), "the guest exited before {what}");
        assert!(Instant::now() < deadline, "no {what} after 90s");
    }
}

fn wait_exit(run: Run, what: &str) -> i32 {
    let deadline = Instant::now() + Duration::from_secs(90);
    while !run.is_finished() {
        assert!(Instant::now() < deadline, "{what} never happened");
        std::thread::sleep(Duration::from_millis(20));
    }
    run.join().expect("the VM thread").expect("the VM ran")
}

fn an_x_client(ncpus: usize) {
    let Some(root) = root() else { return };
    if client_dir().is_none() {
        return;
    }
    let copied = 200_000;
    let pasted = pattern(150_000, 7);
    let (mut c, run, _server) = start(
        &root,
        ncpus,
        &[
            "/opt/x11test/x11_client",
            "c03060",
            "3060c0",
            &format!("big:{copied}"),
            &pasted.len().to_string(),
            "7",
        ],
    );
    // The window fills the screen.
    until_shown(&mut c, &run, "the X window", |fb| {
        fb.iter().all(|p| *p == COLOR)
    });

    // A key reaches it: D opens the dialog, centered at its size.
    press(&mut c, u32::from(b'd'));
    let (dx, dy) = ((W - 120) / 2, (H - 80) / 2);
    until_shown(&mut c, &run, "the dialog", |fb| {
        let at = |x: usize, y: usize| fb[y * W + x];
        at(dx, dy) == DIALOG
            && at(dx + 119, dy + 79) == DIALOG
            && at(dx - 1, dy) == COLOR
            && at(dx + 120, dy + 79) == COLOR
            && at(dx, dy + 80) == COLOR
            && at(5, 5) == COLOR
    });

    // O maps an override-redirect window: where X put it, above the rest.
    press(&mut c, u32::from(b'o'));
    until_shown(&mut c, &run, "the override-redirect window", |fb| {
        let at = |x: usize, y: usize| fb[y * W + x];
        at(10, 20) == DIALOG
            && at(59, 59) == DIALOG
            && at(9, 20) == COLOR
            && at(60, 59) == COLOR
            && at(10, 60) == COLOR
            && at(dx, dy) == DIALOG
    });

    // X to the viewer: C makes the client own the CLIPBOARD (INCR).
    press(&mut c, u32::from(b'c'));
    let Got::CutText(text) = c.until(|g| matches!(g, Got::CutText(_))) else {
        unreachable!()
    };
    assert_eq!(text.len(), copied, "the copied text's length");
    assert!(text == pattern(copied, 0), "the copied text");

    // The viewer to X: cut text, then V makes the client paste it (INCR).
    c.cut_text(&pasted, false);
    std::thread::sleep(Duration::from_millis(200));
    press(&mut c, u32::from(b'v'));
    assert_eq!(
        wait_exit(run, "the paste"),
        0,
        "the client pasted the viewer's text"
    );
}

#[test]
fn an_x_client_shows_types_opens_a_dialog_and_shares_the_clipboard() {
    nixvm::env::Env::from_process().install();
    an_x_client(1);
}

#[test]
fn an_x_client_with_several_cpus() {
    nixvm::env::Env::from_process().install();
    an_x_client(4);
}

/// X and Wayland windows stack together, the newest on top with the
/// keyboard: a Wayland window mapped after an X one covers it and gets the
/// key; when it goes, the X window is on top again and gets the next.
#[test]
fn x_and_wayland_windows_share_the_stack_and_the_keyboard() {
    nixvm::env::Env::from_process().install();
    let Some(root) = root() else { return };
    if client_dir().is_none() {
        return;
    }
    let (mut c, run, _server) = start(
        &root,
        1,
        &[
            "/bin/sh",
            "-c",
            "timeout 60 /opt/x11test/x11_client c03060 3060c0 x 1 0 >/tmp/x.log & \
             until grep -q MAPPED /tmp/x.log; do sleep 0.1; done; sleep 0.5; \
             /opt/x11test/wayland_client 60c030 >/dev/null; wait",
        ],
    );
    const WAYLAND: [u8; 3] = [0x60, 0xc0, 0x30];
    until_shown(&mut c, &run, "the Wayland window over the X one", |fb| {
        fb.iter().all(|p| *p == WAYLAND)
    });
    // The Wayland client exits on its key; then the X window has the keyboard.
    press(&mut c, u32::from(b'q'));
    until_shown(&mut c, &run, "the X window again", |fb| {
        fb.iter().all(|p| *p == COLOR)
    });
    press(&mut c, u32::from(b'd'));
    let (dx, dy) = ((W - 120) / 2, (H - 80) / 2);
    until_shown(&mut c, &run, "the X client's dialog", |fb| {
        fb[dy * W + dx] == DIALOG
    });
}

/// xterm (a real X app, from the root) reads a line typed in the viewer.
#[test]
fn xterm_takes_typed_input() {
    nixvm::env::Env::from_process().install();
    let Some(root) = root() else { return };
    if !root.join("usr/bin/xterm").exists() {
        eprintln!("no xterm in the root; skipping");
        return;
    }
    let (mut c, run, _server) = start(
        &root,
        1,
        &[
            "/usr/bin/xterm",
            "-fn",
            "fixed",
            "-bg",
            "black",
            "-fg",
            "white",
            "-e",
            "/bin/sh",
            "-c",
            "echo ready; read line; [ \"$line\" = hello ] && touch /tmp/ok; \
             test -f /tmp/ok && exit 0; sleep 1000",
        ],
    );
    // xterm's black fills the screen, its text in white.
    until_shown(&mut c, &run, "xterm's text", |fb| {
        fb[(H - 1) * W + (W - 1)] == [0, 0, 0] && fb.contains(&[0xff, 0xff, 0xff])
    });
    for b in b"hello\r" {
        press(&mut c, if *b == b'\r' { 0xff0d } else { u32::from(*b) });
    }
    let code = wait_exit(run, "the typed line");
    // xterm exits as its shell does.
    assert_eq!(code, 0, "xterm read the line");
}

/// glxgears renders on the virtual GPU (Mesa's virgl, through Xwayland's
/// glamor and DRI3) and shows up over VNC.
#[cfg(feature = "gpu")]
#[test]
fn glxgears_renders_on_the_gpu() {
    nixvm::env::Env::from_process().install();
    let Some(root) = root() else { return };
    if !root.join("usr/bin/glxgears").exists() {
        eprintln!("no glxgears in the root (Alpine: mesa-demos); skipping");
        return;
    }
    let Some(gpu) = nixvm::gpu::GpuDevice::from_spec("egl", false) else {
        eprintln!("no host EGL/GLES 3, skipping");
        return;
    };
    let (mut c, run, _server) = start_with(
        &root,
        1,
        &[
            "/bin/sh",
            "-c",
            "timeout 10 glxgears -info >/tmp/info 2>&1; grep -q 'GL_RENDERER.*virgl' /tmp/info",
        ],
        |b| b.gpu(gpu),
    );
    // The gears: red, green and blue on black.
    until_shown(&mut c, &run, "the gears", |fb| {
        let count = |f: fn(&[u8; 3]) -> bool| fb.iter().filter(|p| f(p)).count();
        let red = count(|p| p[0] > 0x90 && p[1] < 0x40 && p[2] < 0x40);
        let green = count(|p| p[1] > 0x90 && p[0] < 0x40 && p[2] < 0x40);
        let blue = count(|p| p[2] > 0x90 && p[0] < 0x60 && p[1] < 0x60);
        red > 1000 && green > 300 && blue > 300
    });
    assert_eq!(
        wait_exit(run, "glxgears' end"),
        0,
        "glxgears rendered on virgl"
    );
}

/// xeyes shows up over VNC.
#[test]
fn xeyes_shows() {
    nixvm::env::Env::from_process().install();
    let Some(root) = root() else { return };
    if !root.join("usr/bin/xeyes").exists() {
        eprintln!("no xeyes in the root; skipping");
        return;
    }
    let (mut c, run, _server) = start(&root, 1, &["/usr/bin/timeout", "60", "/usr/bin/xeyes"]);
    // White eyes on black, filling the screen.
    until_shown(&mut c, &run, "xeyes", |fb| {
        let white = fb.iter().filter(|p| **p == [0xff, 0xff, 0xff]).count();
        let black = fb.iter().filter(|p| **p == [0, 0, 0]).count();
        white > W * H / 4 && black > W * H / 8
    });
    drop(run);
}
