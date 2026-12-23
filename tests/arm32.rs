//! 32-bit ARM guests end to end: the official Alpine image's `linux/arm/v7`
//! root ([`nixvm::image::ALPINE`], pulled by digest from the real registry)
//! booted through the library, its 32-bit ARM busybox, `apk` and a little
//! compute run on the AArch32 core of rsemu — chosen by the backend
//! selection itself, from PID 1's `EM_ARM` header, with nothing asking for it.
//!
//! Needs the `images` feature and a network; skips itself with a
//! "skipping" message otherwise (CI's armv7 job checks it doesn't):
//!
//! ```text
//! cargo test --release --features images --test arm32 -- --nocapture
//! ```
#![cfg(feature = "images")]

use std::io::Write;
use std::sync::{Arc, Mutex};

use nixvm::image::{ALPINE, PullOptions, Pulled};
use nixvm::oci::{OciError, Platform};
use nixvm::vm::Vm;

/// What the guest runs: the root's layout, the release, `apk`, the machine,
/// the CPU it is told of, and some compute (a checksum, an awk loop).
const SCRIPT: &str = "ls /; cat /etc/alpine-release; apk --version; uname -m; \
     grep -m2 -E 'model name|Features' /proc/cpuinfo; \
     echo hello | sha256sum; awk 'BEGIN { s = 0; for (i = 1; i <= 1000; i++) s += i; print s }'";

/// Check what [`SCRIPT`] printed.
fn check(out: &str) {
    for dir in ["bin", "etc", "lib", "usr"] {
        assert!(out.lines().any(|l| l == dir), "`ls /` lists /{dir}: {out}");
    }
    assert!(out.contains("\n3.22."), "the Alpine release: {out}");
    assert!(
        out.contains("compiled for armv7"),
        "the armv7 build of apk: {out}"
    );
    // An AArch32 task on arm64 reports `armv8l` (PER_LINUX32's machine).
    assert!(
        out.lines()
            .any(|l| l.starts_with("armv") && l.ends_with('l')),
        "uname -m names a 32-bit ARM machine: {out}"
    );
    // rsemu's Cortex-A53 in AArch32 state, as arm64 shows it to a 32-bit
    // task: NEON, no crypto extension.
    assert!(
        out.contains("model name\t: ARMv8 Processor rev 4 (v8l)"),
        "cpuinfo names the CPU: {out}"
    );
    let features = out
        .lines()
        .find(|l| l.starts_with("Features"))
        .unwrap_or_else(|| panic!("cpuinfo lists the features: {out}"));
    assert!(
        features.contains(" neon ") && features.contains(" vfpv4 ") && !features.contains("aes"),
        "{features}"
    );
    assert!(
        out.contains("5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03  -"),
        "sha256sum: {out}"
    );
    assert!(out.lines().any(|l| l == "500500"), "awk: {out}");
}

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("nixvm-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Alpine's `linux/arm/v7` root, pulled into `cache` from Google's Docker Hub
/// mirror (the digests are Docker Hub's); `None` (having said "skipping")
/// without a network.
fn pull(cache: &TempDir) -> Option<Pulled> {
    let opts = PullOptions {
        registry_base: Some("https://mirror.gcr.io".into()),
        ..PullOptions::default()
    };
    match nixvm::image::pull_image_platform(ALPINE, Platform::ArmV7, &cache.0, opts) {
        Ok(p) => Some(p),
        Err(OciError::Fetch(e)) => {
            eprintln!("no network ({e}); skipping the 32-bit ARM boot test");
            None
        }
        Err(e) => panic!("pull Alpine's linux/arm/v7 root: {e}"),
    }
}

/// Through [`Vm`] (what the browser demo and embedders boot): Alpine's armv7
/// busybox shell runs [`SCRIPT`].
#[test]
fn alpine_armv7_boots_in_a_vm() {
    nixvm::env::Env::from_process().install();
    let cache = TempDir::new("arm32-vm");
    let Some(pulled) = pull(&cache) else { return };
    let root = pulled.open().expect("open the root");
    let mut vm = Vm::boot_root(
        Box::new(root),
        vec![
            "/bin/busybox".into(),
            "sh".into(),
            "-c".into(),
            SCRIPT.into(),
        ],
        256 << 20,
    )
    .expect("boot Alpine's armv7 root");
    vm.close_stdin();
    let mut out = Vec::new();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(300);
    let code = loop {
        let step = vm.pump().expect("pump");
        out.extend_from_slice(&step.stdout);
        out.extend_from_slice(&step.stderr);
        if let Some(code) = step.exit_code {
            break code;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the guest didn't finish: {}",
            String::from_utf8_lossy(&out)
        );
    };
    let out = String::from_utf8_lossy(&out);
    eprintln!("--- armv7 Vm\n{out}");
    assert_eq!(code, 0, "{out}");
    check(&out);
}

/// A shared buffer a [`nixvm::sandbox::SandboxBuilder::stdout`] writes into.
#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Through [`nixvm::sandbox::Sandbox`] (what `nixvm run` uses): the same
/// script, `/bin/sh -c`, over the pulled squashfs.
#[test]
fn alpine_armv7_runs_in_a_sandbox() {
    nixvm::env::Env::from_process().install();
    let cache = TempDir::new("arm32-sandbox");
    let Some(pulled) = pull(&cache) else { return };
    let out = Capture::default();
    let code = nixvm::sandbox::Sandbox::builder()
        .root_squashfs(&pulled.path)
        .no_work_dir()
        .shell(SCRIPT)
        .stdout(out.clone())
        .stderr(out.clone())
        .wall_time(std::time::Duration::from_secs(300))
        .run()
        .expect("run Alpine's armv7 root");
    let out = String::from_utf8_lossy(&out.0.lock().unwrap()).into_owned();
    eprintln!("--- armv7 Sandbox\n{out}");
    assert_eq!(code, 0, "{out}");
    check(&out);
}
