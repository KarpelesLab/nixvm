//! The KMS display and input devices (`SandboxBuilder::kms`), end to end.
//!
//! * A raw-ioctl KMS client (`tests/guest/kms_dumb.c`, no libdrm) modesets,
//!   page-flips reading its events, and leaves a picture up; the test reads
//!   it through the display's `Screen`, saves it as a PNG, and presses a key
//!   through its `Controls`, which the client reads from
//!   `/dev/input/event0` and answers by repainting.
//! * With `NIXVM_OCI_TESTS=1`: Alpine (by digest), weston and foot from its
//!   packages, `weston --backend=drm --renderer=pixman` on the display with
//!   `LIBSEAT_BACKEND=noop`; the test sees weston's desktop, types into the
//!   terminal (libinput reading the evdev devices) and checks the command
//!   it typed ran; a click on the panel's launcher starts another terminal,
//!   whose prompt shows and takes a command. Xorg (modesetting, libinput)
//!   with an interactive shell in xterm; weston and Xorg (`xrandr --auto`)
//!   following a new size; cage and sway (wlroots) running foot.
//!
//! Needs `gcc` with static libraries on an x86-64 Linux host for the first;
//! the network for the second. Each says why it skips.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use nixvm::Sandbox;
use nixvm::console::{Input, Screen};
use nixvm::kernel::ConsoleDevices;

/// A guest root holding the client, `None` without a compiler.
fn root() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("kms_root");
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

/// The frame as BGRX, if there is one.
fn frame(screen: &dyn Screen) -> Option<(Vec<u8>, u32, u32)> {
    let mut got = None;
    screen.frame(0, &mut |f| {
        let mut px = Vec::with_capacity(f.width as usize * f.height as usize * 4);
        for y in 0..f.height as usize {
            px.extend_from_slice(&f.data[y * f.stride as usize..][..f.width as usize * 4]);
        }
        got = Some((px, f.width, f.height));
    })?;
    got
}

fn pixel(f: &(Vec<u8>, u32, u32), x: u32, y: u32) -> [u8; 3] {
    let i = ((y * f.1 + x) * 4) as usize;
    [f.0[i], f.0[i + 1], f.0[i + 2]]
}

/// Wait until `ok` holds of the frame (or the guest ends, or time's up).
fn wait_for(
    devs: &ConsoleDevices,
    run: &std::thread::JoinHandle<impl Send>,
    what: &str,
    secs: u64,
    ok: impl Fn(&(Vec<u8>, u32, u32)) -> bool,
) -> (Vec<u8>, u32, u32) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    loop {
        if let Some(f) = frame(&devs.screen)
            && ok(&f)
        {
            return f;
        }
        assert!(!run.is_finished(), "the guest exited before {what}");
        if Instant::now() >= deadline {
            save_png(devs, "timeout.png");
            panic!("no {what} after {secs}s");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn save_png(devs: &ConsoleDevices, name: &str) {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let png = devs.screen.png().expect("a picture");
    assert_eq!(&png[1..4], b"PNG");
    std::fs::write(&path, png).unwrap();
    eprintln!("saved {}", path.display());
}

fn press(devs: &ConsoleDevices, code: u32) {
    use nixvm::console::Controls;
    devs.input.input(Input::Key {
        code,
        pressed: true,
    });
    devs.input.input(Input::Key {
        code,
        pressed: false,
    });
}

fn dumb_client(
    configure: impl FnOnce(nixvm::sandbox::SandboxBuilder) -> nixvm::sandbox::SandboxBuilder,
) {
    let Some(root) = root() else { return };
    let out = nixvm::sandbox::Capture::new();
    let sandbox = configure(
        Sandbox::builder()
            .root_dir(root)
            .kms(320, 200)
            .stdout(out.writer())
            .command(["/kms_dumb"]),
    )
    .build();
    let devs = sandbox.kms().expect("console devices");
    let run = std::thread::spawn(move || sandbox.run());
    let f = wait_for(&devs, &run, "the client's picture", 60, |f| {
        pixel(f, 160, 10) == [0, 0xff, 0] && pixel(f, 160, 190) == [0xff; 3]
    });
    assert_eq!((f.1, f.2), (320, 200), "the preferred mode");
    save_png(&devs, "kms_dumb.png");
    press(&devs, 30);
    wait_for(&devs, &run, "the repaint after the key", 60, |f| {
        pixel(f, 160, 100) == [0xff, 0, 0]
    });
    let code = run.join().expect("the VM thread").expect("the VM ran");
    let text = String::from_utf8_lossy(&out.contents()).into_owned();
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("8 flips") && text.ends_with("PASS\n"),
        "{text}"
    );
}

#[test]
fn a_raw_kms_client_modesets_flips_and_reads_a_key() {
    nixvm::env::Env::from_process().install();
    dumb_client(|b| b.ncpus(1));
}

#[test]
fn a_raw_kms_client_with_several_cpus() {
    nixvm::env::Env::from_process().install();
    dumb_client(|b| b.ncpus(4));
}

#[test]
fn a_raw_kms_client_on_the_interpreter() {
    nixvm::env::Env::from_process().install();
    dumb_client(|b| b.ncpus(1).prefer_interp(true));
}

#[test]
fn restore_preserves_scanout_buffer_aliases_and_queued_input() {
    use nixvm::kernel::RestoreOptions;
    use nixvm::sandbox::Capture;
    nixvm::env::Env::from_process().install();
    let Some(root) = root() else { return };
    let vm = Sandbox::builder()
        .root_dir(root)
        .kms(320, 200)
        .ncpus(2)
        .command(["/kms_dumb"])
        .build();
    let devs = vm.kms().unwrap();
    let ctl = vm.controller();
    let run = std::thread::spawn(move || vm.run());
    let original = wait_for(&devs, &run, "scanout", 60, |f| {
        pixel(f, 160, 10) == [0, 255, 0] && pixel(f, 160, 190) == [255; 3]
    });
    let first = Capture::new();
    assert_eq!(ctl.snapshot_blocker().unwrap(), None);
    ctl.snapshot_and_stop(first.writer()).unwrap();
    let _ = run.join().unwrap();

    let (tx, rx) = std::sync::mpsc::channel();
    let run = std::thread::spawn(move || {
        let restored = Sandbox::restore(&first.contents()[..], RestoreOptions::default()).unwrap();
        tx.send(restored.controller()).unwrap();
        restored.run()
    });
    let ctl = rx.recv().unwrap();
    assert!(ctl.wait_running(Duration::from_secs(30)));
    let console = ctl.console().unwrap();
    assert_eq!(frame(console.screen.unwrap().as_ref()).unwrap(), original);
    ctl.pause().unwrap();
    for pressed in [true, false] {
        console
            .controls
            .as_ref()
            .unwrap()
            .input(Input::Key { code: 30, pressed });
    }
    let second = Capture::new();
    ctl.snapshot_and_stop(second.writer()).unwrap();
    let _ = run.join().unwrap();

    let (tx, rx) = std::sync::mpsc::channel();
    let run = std::thread::spawn(move || {
        let restored = Sandbox::restore(&second.contents()[..], RestoreOptions::default()).unwrap();
        tx.send(restored.controller()).unwrap();
        restored.run()
    });
    let ctl = rx.recv().unwrap();
    assert!(ctl.wait_running(Duration::from_secs(30)));
    let screen = ctl.console().unwrap().screen.unwrap();
    let end = Instant::now() + Duration::from_secs(30);
    while frame(screen.as_ref()).is_none_or(|f| pixel(&f, 160, 100) != [255, 0, 0]) {
        assert!(Instant::now() < end && !run.is_finished(), "no repaint");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(run.join().unwrap().unwrap(), 0);
}

#[cfg(all(feature = "oci", feature = "fetch"))]
const ALPINE: &str = "docker.io/library/alpine:3.22@sha256:49340b346798875b5592e5d420241f2f9cfba5f47e62ebb1446a1b34734e898f";

/// Alpine by digest, from Docker Hub or its mirror; `None` (having said
/// why) unless `NIXVM_OCI_TESTS=1`.
#[cfg(all(feature = "oci", feature = "fetch"))]
fn alpine() -> Option<String> {
    if std::env::var_os("NIXVM_OCI_TESTS").is_none_or(|v| v != "1") {
        eprintln!("NIXVM_OCI_TESTS not set; skipping the Alpine display server test");
        return None;
    }
    let name = [
        ALPINE.to_string(),
        ALPINE.replacen("docker.io", "mirror.gcr.io", 1),
    ]
    .into_iter()
    .find(|n| match nixvm::oci::pull(n, nixvm::Arch::X86_64) {
        Ok(_) => true,
        Err(e) => {
            eprintln!("{n}: {e}");
            false
        }
    })
    .expect("pull alpine");
    Some(name)
}

/// Type `text` (lower case, digits, space, `/`, `.`, `-`, newline).
#[cfg(all(feature = "oci", feature = "fetch"))]
fn type_text(devs: &ConsoleDevices, text: &str) {
    const ROWS: [(&str, u32); 4] = [
        ("1234567890-", 2),
        ("qwertyuiop", 16),
        ("asdfghjkl", 30),
        ("zxcvbnm", 44),
    ];
    for c in text.chars() {
        let code = match c {
            ' ' => 57,
            '/' => 53,
            '.' => 52,
            '\n' => 28,
            _ => ROWS
                .iter()
                .find_map(|(row, first)| row.find(c).map(|i| first + i as u32))
                .unwrap_or_else(|| panic!("can't type {c:?}")),
        };
        press(devs, code);
        std::thread::sleep(Duration::from_millis(30));
    }
}

#[cfg(all(feature = "oci", feature = "fetch"))]
fn dark(p: [u8; 3]) -> bool {
    p.iter().all(|&c| c < 0x40)
}

/// weston on the KMS display, from Alpine's packages: its desktop shows, a
/// terminal opens on it, a click focuses it (the pointer, through libinput)
/// and a command typed there runs (the keyboard).
#[cfg(all(feature = "oci", feature = "fetch"))]
#[test]
fn weston_runs_on_the_kms_display_with_libinput() {
    use nixvm::console::Controls;
    nixvm::env::Env::from_process().install();
    let Some(image) = alpine() else { return };
    let script = "apk add --no-progress -q weston weston-backend-drm weston-shell-desktop \
                  weston-terminal font-dejavu xkeyboard-config >/tmp/apk.log 2>&1 \
                  || { cat /tmp/apk.log; exit 1; }
        export LIBSEAT_BACKEND=noop
        weston --backend=drm --renderer=pixman --log=/out/weston.log >/out/weston.out 2>&1 &
        until sock=$(ls $XDG_RUNTIME_DIR | grep -m1 '^wayland-[0-9]*$'); do sleep 1; done
        sleep 3
        WAYLAND_DISPLAY=$sock weston-terminal >/out/terminal.out 2>&1 &
        i=0
        while [ ! -e /tmp/typed ]; do
            sleep 1; i=$((i+1))
            [ $i -lt 300 ] || { tail -40 /out/weston.log; exit 1; }
        done
        echo TYPED
        grep -q 'using /dev/dri/card0' /out/weston.log && echo ON-CARD0
        kill %1 %2";
    let out = nixvm::sandbox::Capture::new();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("weston_out");
    std::fs::create_dir_all(&dir).unwrap();
    let sandbox = Sandbox::builder()
        .image(image)
        .bind(&dir, "/out")
        .network(nixvm::Network::Host)
        .kms(1024, 768)
        .stdout(out.writer())
        .stderr(out.writer())
        .command(["/bin/sh", "-c", script])
        .build();
    let devs = sandbox.kms().expect("console devices");
    let run = std::thread::spawn(move || sandbox.run());
    // The desktop: the panel along the top, the background below it.
    wait_for(&devs, &run, "weston's desktop", 600, |f| {
        f.1 == 1024 && dark(pixel(f, 600, 15)) && !dark(pixel(f, 600, 400))
    });
    save_png(&devs, "weston_desktop.png");
    // The terminal: a dark window somewhere on the background.
    let dark_box = |f: &(Vec<u8>, u32, u32)| {
        let (mut x0, mut y0, mut x1, mut y1, mut n) = (u32::MAX, u32::MAX, 0, 0, 0u32);
        for y in (40..f.2).step_by(4) {
            for x in (0..f.1).step_by(4) {
                if dark(pixel(f, x, y)) {
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                    n += 1;
                }
            }
        }
        (n > 4000).then_some((x0, y0, x1, y1))
    };
    let f = wait_for(&devs, &run, "a terminal window", 300, |f| {
        dark_box(f).is_some()
    });
    let (x0, y0, x1, y1) = dark_box(&f).unwrap();
    // Click into it (the pointer: libinput's absolute motion and buttons).
    let (cx, cy) = (f64::from(x0 + x1) / 2.0, f64::from(y0 + y1) / 2.0);
    devs.input.input(Input::PointerMove { x: cx, y: cy });
    std::thread::sleep(Duration::from_millis(200));
    for pressed in [true, false] {
        devs.input.input(Input::PointerButton {
            button: 0x110,
            pressed,
        });
        std::thread::sleep(Duration::from_millis(100));
    }
    // Let the shell come up, then type.
    std::thread::sleep(Duration::from_secs(3));
    type_text(&devs, "touch /tmp/typed");
    std::thread::sleep(Duration::from_millis(500));
    save_png(&devs, "weston_terminal.png");
    type_text(&devs, "\n");
    let deadline = Instant::now() + Duration::from_secs(120);
    while !run.is_finished() {
        assert!(Instant::now() < deadline, "the typed command never ran");
        std::thread::sleep(Duration::from_millis(100));
    }
    let code = run.join().expect("the VM thread").expect("the VM ran");
    let text = String::from_utf8_lossy(&out.contents()).into_owned();
    assert!(text.contains("TYPED\nON-CARD0"), "{text}");
    assert!(code == 0 || code == 143, "{code}: {text}");
}

/// Xorg with its modesetting driver and the libinput input driver (found
/// through udev) on the KMS display, from Alpine's packages: an xterm
/// shows with an interactive shell in it (its pty its controlling
/// terminal, job control on: busybox ash reads `$ENV` and says so), and a
/// command typed at its prompt (the pointer over it for focus) runs.
#[cfg(all(feature = "oci", feature = "fetch"))]
#[test]
fn xorg_modesetting_and_xterm_run_on_the_kms_display() {
    use nixvm::console::Controls;
    nixvm::env::Env::from_process().install();
    let Some(image) = alpine() else { return };
    let script = "apk add --no-progress -q xorg-server xf86-input-libinput xterm font-misc-misc \
                  font-cursor-misc xkeyboard-config xkbcomp >/tmp/apk.log 2>&1 \
                  || { cat /tmp/apk.log; exit 1; }
        Xorg :0 vt1 -noreset -nolisten tcp -sharevts -novtswitch -logfile /out/Xorg.log \
            >/out/xorg.out 2>&1 &
        sleep 5
        printf '%s\n' 'case $- in *i*) touch /tmp/interactive;; esac' \
            'case $- in *m*) touch /tmp/jobctl;; esac' >/tmp/rc
        DISPLAY=:0 ENV=/tmp/rc SHELL=/bin/sh xterm -geometry 80x24+100+100 >/out/xterm.out 2>&1 &
        i=0
        while [ ! -e /tmp/typed ]; do
            sleep 1; i=$((i+1))
            [ $i -lt 300 ] || { tail -40 /out/Xorg.log; exit 1; }
        done
        echo TYPED
        [ -e /tmp/interactive ] && echo INTERACTIVE
        [ -e /tmp/jobctl ] && echo JOBCTL
        grep -q 'modeset(0)' /out/Xorg.log && echo MODESETTING
        grep -q 'libinput.*nixvm keyboard' /out/Xorg.log && echo LIBINPUT
        kill %1 %2";
    let out = nixvm::sandbox::Capture::new();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("xorg_out");
    std::fs::create_dir_all(&dir).unwrap();
    let sandbox = Sandbox::builder()
        .image(image)
        .bind(&dir, "/out")
        .network(nixvm::Network::Host)
        .kms(1024, 768)
        .stdout(out.writer())
        .stderr(out.writer())
        .command(["/bin/sh", "-c", script])
        .build();
    let devs = sandbox.kms().expect("console devices");
    let run = std::thread::spawn(move || sandbox.run());
    // The xterm: white at +100+100 on the black root window.
    wait_for(&devs, &run, "the xterm", 600, |f| {
        f.1 == 1024 && pixel(f, 300, 300) == [0xff; 3] && dark(pixel(f, 800, 600))
    });
    devs.input.input(Input::PointerMove { x: 300.0, y: 300.0 });
    std::thread::sleep(Duration::from_secs(2));
    type_text(&devs, "touch /tmp/typed");
    std::thread::sleep(Duration::from_millis(500));
    save_png(&devs, "xorg_xterm.png");
    type_text(&devs, "\n");
    let deadline = Instant::now() + Duration::from_secs(120);
    while !run.is_finished() {
        assert!(Instant::now() < deadline, "the typed command never ran");
        std::thread::sleep(Duration::from_millis(100));
    }
    let code = run.join().expect("the VM thread").expect("the VM ran");
    let text = String::from_utf8_lossy(&out.contents()).into_owned();
    assert!(
        text.contains("TYPED\nINTERACTIVE\nJOBCTL\nMODESETTING\nLIBINPUT"),
        "{text}"
    );
    assert!(code == 0 || code == 143, "{code}: {text}");
}

/// The bounds of the dark pixels below the panel (a terminal window's
/// inside), if there are enough of them.
#[cfg(all(feature = "oci", feature = "fetch"))]
fn dark_box(f: &(Vec<u8>, u32, u32)) -> Option<(u32, u32, u32, u32)> {
    let (mut x0, mut y0, mut x1, mut y1, mut n) = (u32::MAX, u32::MAX, 0, 0, 0u32);
    for y in (40..f.2).step_by(4) {
        for x in (0..f.1).step_by(4) {
            if dark(pixel(f, x, y)) {
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                n += 1;
            }
        }
    }
    (n > 4000).then_some((x0, y0, x1, y1))
}

/// weston's panel launcher (its default one, weston-terminal): a click on
/// it starts a terminal (weston-desktop-shell forks and execs it), whose
/// shell prompts, and a command typed at the prompt runs.
#[cfg(all(feature = "oci", feature = "fetch"))]
#[test]
fn weston_panel_launcher_starts_a_terminal() {
    use nixvm::console::Controls;
    nixvm::env::Env::from_process().install();
    let Some(image) = alpine() else { return };
    // (busybox's `pgrep -x` matches argv[0], here a path: not used.)
    let script = "apk add --no-progress -q weston weston-backend-drm weston-shell-desktop \
                  weston-terminal font-dejavu xkeyboard-config >/tmp/apk.log 2>&1 \
                  || { cat /tmp/apk.log; exit 1; }
        export LIBSEAT_BACKEND=noop
        weston --backend=drm --renderer=pixman --log=/out/weston.log >/out/weston.out 2>&1 &
        i=0
        until pgrep weston-terminal >/dev/null; do
            sleep 1; i=$((i+1))
            [ $i -lt 300 ] || { tail -40 /out/weston.log; cat /out/weston.out; exit 1; }
        done
        echo LAUNCHED
        while [ ! -e /tmp/typed ]; do
            sleep 1; i=$((i+1))
            [ $i -lt 400 ] || { tail -40 /out/weston.log; exit 1; }
        done
        echo TYPED
        kill %1";
    let out = nixvm::sandbox::Capture::new();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("weston_launcher_out");
    std::fs::create_dir_all(&dir).unwrap();
    let sandbox = Sandbox::builder()
        .image(image)
        .bind(&dir, "/out")
        .network(nixvm::Network::Host)
        .kms(1024, 768)
        .stdout(out.writer())
        .stderr(out.writer())
        .command(["/bin/sh", "-c", script])
        .build();
    let devs = sandbox.kms().expect("console devices");
    let run = std::thread::spawn(move || sandbox.run());
    wait_for(&devs, &run, "weston's desktop", 600, |f| {
        f.1 == 1024 && dark(pixel(f, 600, 15)) && !dark(pixel(f, 600, 400))
    });
    std::thread::sleep(Duration::from_secs(2));
    assert!(dark_box(&frame(&devs.screen).unwrap()).is_none());
    // The launcher: the first icon on the panel, 10 px in, centred on it.
    devs.input.input(Input::PointerMove { x: 26.0, y: 16.0 });
    std::thread::sleep(Duration::from_millis(300));
    for pressed in [true, false] {
        devs.input.input(Input::PointerButton {
            button: 0x110,
            pressed,
        });
        std::thread::sleep(Duration::from_millis(100));
    }
    // A terminal window shows, its shell's prompt in the top left: light
    // pixels in its first line.
    let prompted = |f: &(Vec<u8>, u32, u32)| {
        dark_box(f).is_some_and(|(x0, y0, _, _)| {
            (y0 + 4..y0 + 20).any(|y| (x0 + 4..x0 + 40).any(|x| pixel(f, x, y)[0] > 0x80))
        })
    };
    let f = wait_for(&devs, &run, "the launched terminal's prompt", 120, prompted);
    save_png(&devs, "weston_launched.png");
    // Focus it and type at the prompt.
    let (x0, y0, x1, y1) = dark_box(&f).unwrap();
    devs.input.input(Input::PointerMove {
        x: f64::from(x0 + x1) / 2.0,
        y: f64::from(y0 + y1) / 2.0,
    });
    std::thread::sleep(Duration::from_millis(200));
    for pressed in [true, false] {
        devs.input.input(Input::PointerButton {
            button: 0x110,
            pressed,
        });
        std::thread::sleep(Duration::from_millis(100));
    }
    std::thread::sleep(Duration::from_secs(1));
    type_text(&devs, "touch /tmp/typed\n");
    let deadline = Instant::now() + Duration::from_secs(120);
    while !run.is_finished() {
        assert!(Instant::now() < deadline, "the typed command never ran");
        std::thread::sleep(Duration::from_millis(100));
    }
    let code = run.join().expect("the VM thread").expect("the VM ran");
    let text = String::from_utf8_lossy(&out.contents()).into_owned();
    assert!(text.contains("LAUNCHED\nTYPED"), "{text}");
    assert!(code == 0 || code == 143, "{code}: {text}");
}

/// Wait for the frame to be `w` × `h`.
#[cfg(all(feature = "oci", feature = "fetch"))]
fn wait_for_size(
    devs: &ConsoleDevices,
    run: &std::thread::JoinHandle<impl Send>,
    who: &str,
    (w, h): (u32, u32),
) {
    wait_for(devs, run, &format!("{who} at {w}x{h}"), 120, |f| {
        (f.1, f.2) == (w, h)
    });
}

/// A new size from the frontend (`Screen::request_size`, as a VNC viewer
/// resizing asks) reaches weston's DRM backend through the hotplug event:
/// its output takes the new preferred mode.
#[cfg(all(feature = "oci", feature = "fetch"))]
#[test]
fn weston_follows_a_new_size() {
    nixvm::env::Env::from_process().install();
    let Some(image) = alpine() else { return };
    let script = "apk add --no-progress -q weston weston-backend-drm weston-shell-desktop \
                  font-dejavu xkeyboard-config >/tmp/apk.log 2>&1 \
                  || { cat /tmp/apk.log; exit 1; }
        export LIBSEAT_BACKEND=noop
        weston --backend=drm --renderer=pixman --log=/out/weston.log >/out/weston.out 2>&1 &
        i=0
        while [ ! -e /out/done ]; do
            sleep 1; i=$((i+1))
            [ $i -lt 400 ] || { tail -40 /out/weston.log; exit 1; }
        done
        kill %1";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("weston_hotplug_out");
    std::fs::create_dir_all(&dir).unwrap();
    let _ = std::fs::remove_file(dir.join("done"));
    let sandbox = Sandbox::builder()
        .image(image)
        .bind(&dir, "/out")
        .network(nixvm::Network::Host)
        .kms(1024, 768)
        .command(["/bin/sh", "-c", script])
        .build();
    let devs = sandbox.kms().expect("console devices");
    let run = std::thread::spawn(move || sandbox.run());
    wait_for(&devs, &run, "weston's desktop", 600, |f| {
        f.1 == 1024 && dark(pixel(f, 600, 15)) && !dark(pixel(f, 600, 400))
    });
    std::thread::sleep(Duration::from_secs(2));
    for size in [(800, 600), (1280, 720)] {
        devs.screen.request_size(size.0, size.1);
        wait_for_size(&devs, &run, "weston", size);
        // Its desktop, panel and all, drawn at that size.
        wait_for(&devs, &run, "weston's desktop redrawn", 60, |f| {
            dark(pixel(f, size.0 - 100, 15)) && !dark(pixel(f, size.0 / 2, size.1 - 100))
        });
    }
    save_png(&devs, "weston_hotplug.png");
    std::fs::write(dir.join("done"), b"").unwrap();
    let code = run.join().expect("the VM thread").expect("the VM ran");
    assert!(code == 0 || code == 143, "{code}");
}

/// Xorg's modesetting driver hears of a new size through the hotplug
/// event: RandR's preferred mode is the new one, and `xrandr --auto` sets
/// it.
#[cfg(all(feature = "oci", feature = "fetch"))]
#[test]
fn xorg_follows_a_new_size_through_xrandr() {
    nixvm::env::Env::from_process().install();
    let Some(image) = alpine() else { return };
    let script = "apk add --no-progress -q xorg-server xf86-input-libinput xrandr xterm \
                  font-misc-misc font-cursor-misc xkeyboard-config xkbcomp >/tmp/apk.log 2>&1 \
                  || { cat /tmp/apk.log; exit 1; }
        Xorg :0 vt1 -noreset -nolisten tcp -sharevts -novtswitch -logfile /out/Xorg.log \
            >/out/xorg.out 2>&1 &
        sleep 5
        export DISPLAY=:0
        xterm -geometry 80x24+10+10 &
        for want in 800x600 1280x720; do
            i=0
            until xrandr | grep -q \"^ *$want .*+\"; do
                sleep 1; i=$((i+1))
                [ $i -lt 120 ] || { xrandr; tail -20 /out/Xorg.log; exit 1; }
            done
            xrandr --output Virtual-1 --auto
            xrandr | grep -m1 current
        done
        while [ ! -e /out/done ]; do sleep 1; done
        kill %1 %2";
    let out = nixvm::sandbox::Capture::new();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("xorg_hotplug_out");
    std::fs::create_dir_all(&dir).unwrap();
    let _ = std::fs::remove_file(dir.join("done"));
    let sandbox = Sandbox::builder()
        .image(image)
        .bind(&dir, "/out")
        .network(nixvm::Network::Host)
        .kms(1024, 768)
        .stdout(out.writer())
        .stderr(out.writer())
        .command(["/bin/sh", "-c", script])
        .build();
    let devs = sandbox.kms().expect("console devices");
    let run = std::thread::spawn(move || sandbox.run());
    wait_for(&devs, &run, "the xterm", 600, |f| {
        f.1 == 1024 && pixel(f, 100, 100) == [0xff; 3]
    });
    for size in [(800, 600), (1280, 720)] {
        devs.screen.request_size(size.0, size.1);
        wait_for_size(&devs, &run, "Xorg", size);
    }
    save_png(&devs, "xorg_hotplug.png");
    std::fs::write(dir.join("done"), b"").unwrap();
    let code = run.join().expect("the VM thread").expect("the VM ran");
    let text = String::from_utf8_lossy(&out.contents()).into_owned();
    assert!(code == 0 || code == 143, "{code}: {text}");
    assert!(
        text.contains("current 800 x 600") && text.contains("current 1280 x 720"),
        "{text}"
    );
}

/// A wlroots compositor from Alpine's packages on the KMS display: `cmd`
/// (with foot as its client) shows foot's dark window, takes a new size
/// from the frontend, and a command typed into foot runs.
#[cfg(all(feature = "oci", feature = "fetch"))]
fn wlroots_runs_foot(name: &str, packages: &str, cmd: &str) {
    use nixvm::console::Controls;
    nixvm::env::Env::from_process().install();
    let Some(image) = alpine() else { return };
    let script = format!(
        "apk add --no-progress -q {packages} foot font-dejavu xkeyboard-config \
         >/tmp/apk.log 2>&1 || {{ cat /tmp/apk.log; exit 1; }}
        export LIBSEAT_BACKEND=noop WLR_RENDERER=pixman WLR_NO_HARDWARE_CURSORS=1
        {cmd} >/out/{name}.log 2>&1 &
        i=0
        while [ ! -e /tmp/typed ]; do
            sleep 1; i=$((i+1))
            [ $i -lt 300 ] || {{ tail -40 /out/{name}.log; exit 1; }}
        done
        echo TYPED
        kill %1"
    );
    let out = nixvm::sandbox::Capture::new();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}_out"));
    std::fs::create_dir_all(&dir).unwrap();
    let sandbox = Sandbox::builder()
        .image(image)
        .bind(&dir, "/out")
        .network(nixvm::Network::Host)
        .kms(1024, 768)
        .stdout(out.writer())
        .stderr(out.writer())
        .command(["/bin/sh", "-c", &script])
        .build();
    let devs = sandbox.kms().expect("console devices");
    let run = std::thread::spawn(move || sandbox.run());
    // foot's window: dark, filling (most of) the screen.
    wait_for(&devs, &run, &format!("foot on {name}"), 600, |f| {
        f.1 == 1024
            && [(512, 384), (300, 600), (800, 200)]
                .iter()
                .all(|&(x, y)| dark(pixel(f, x, y)))
    });
    std::thread::sleep(Duration::from_secs(2));
    // A new size: the output follows it (the hotplug), foot with it.
    devs.screen.request_size(800, 600);
    wait_for_size(&devs, &run, name, (800, 600));
    wait_for(&devs, &run, "foot redrawn", 60, |f| {
        dark(pixel(f, 780, 580))
    });
    devs.input.input(Input::PointerMove { x: 400.0, y: 300.0 });
    std::thread::sleep(Duration::from_millis(300));
    type_text(&devs, "touch /tmp/typed");
    std::thread::sleep(Duration::from_millis(500));
    save_png(&devs, &format!("{name}_foot.png"));
    type_text(&devs, "\n");
    let deadline = Instant::now() + Duration::from_secs(120);
    while !run.is_finished() {
        assert!(Instant::now() < deadline, "the typed command never ran");
        std::thread::sleep(Duration::from_millis(100));
    }
    let code = run.join().expect("the VM thread").expect("the VM ran");
    let text = String::from_utf8_lossy(&out.contents()).into_owned();
    assert!(text.contains("TYPED"), "{text}");
    assert!(code == 0 || code == 143, "{code}: {text}");
}

/// cage (a wlroots kiosk) runs foot.
#[cfg(all(feature = "oci", feature = "fetch"))]
#[test]
fn cage_runs_on_the_kms_display() {
    wlroots_runs_foot("cage", "cage", "cage -- foot");
}

/// sway, with a configuration that starts foot.
#[cfg(all(feature = "oci", feature = "fetch"))]
#[test]
fn sway_runs_on_the_kms_display() {
    wlroots_runs_foot(
        "sway",
        "sway",
        "echo 'exec foot' >/tmp/sway.conf; sway -c /tmp/sway.conf",
    );
}
