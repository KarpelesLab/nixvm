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
//!   it typed ran.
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
        assert!(Instant::now() < deadline, "no {what} after {secs}s");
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
