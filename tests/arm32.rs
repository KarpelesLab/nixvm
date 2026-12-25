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
//!
//! [`armv7_speed`] is the report of what CPU-bound armhf work costs (nixvm
//! issue #39: Debian's `apt` is that), ignored by default; with the
//! `rsemu-jit` feature and `NIXVM_JIT=1` it measures rsemu's translating
//! engine instead of its interpreter (docs/rsemu-parity.md, "Speed"):
//!
//! ```text
//! cargo test --release --features images --test arm32 armv7_speed -- --ignored --nocapture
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
        features.contains(" neon ")
            && features.contains(" vfpv4 ")
            && features.ends_with(" aes pmull sha1 sha2 crc32"),
        "{features}"
    );
    // Integer divide in both instruction sets, which the core has; no LPAE,
    // which it hasn't.
    assert!(
        features.contains(" idiva idivt ") && !features.contains("lpae"),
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

/// What a guest command took, and what it printed.
fn timed(pulled: &Pulled, script: &str) -> (std::time::Duration, String) {
    let out = Capture::default();
    let start = std::time::Instant::now();
    let code = nixvm::sandbox::Sandbox::builder()
        .root_squashfs(&pulled.path)
        .no_work_dir()
        .shell(script)
        .stdout(out.clone())
        .stderr(out.clone())
        .wall_time(std::time::Duration::from_mins(30))
        .run()
        .expect("run Alpine's armv7 root");
    let took = start.elapsed();
    let out = String::from_utf8_lossy(&out.0.lock().unwrap()).into_owned();
    assert_eq!(code, 0, "{script}: {out}");
    (took, out)
}

/// A report, not a check of speed: how long CPU-bound work takes a 32-bit
/// ARM guest — starting a shell, hashing 8 MiB, deflating and inflating
/// busybox's own binary four times over, and an `awk` loop of additions,
/// all with busybox (Thumb-2 code, as every armhf userland). Each three
/// times; the results are checked, the times only printed.
#[test]
#[ignore = "a report: run with --release --ignored --nocapture"]
fn armv7_speed() {
    nixvm::env::Env::from_process().install();
    let cache = TempDir::new("arm32-speed");
    let Some(pulled) = pull(&cache) else { return };
    // Data that takes no computing to make: the guest's own busybox.
    const DATA: &str = "cat /bin/busybox /bin/busybox /bin/busybox /bin/busybox";
    let cases: [(&str, String, &str); 4] = [
        ("start a shell", "echo started".into(), "started"),
        (
            "sha256sum of 8 MiB",
            "head -c 8388608 /dev/zero | sha256sum".into(),
            "2daeb1f36095b44b318410b3f4e8b5d989dcc7bb023d1426c492dab0a3053e74",
        ),
        (
            "gzip -1 and gunzip of four busybox binaries",
            format!(
                "a=$({DATA} | sha256sum); b=$({DATA} | gzip -1 | gunzip | sha256sum); \
                 [ \"$a\" = \"$b\" ] && echo same $({DATA} | wc -c)"
            ),
            "same ",
        ),
        (
            "awk adds 20 000 numbers",
            "awk 'BEGIN { s = 0; for (i = 1; i <= 20000; i++) s += i; print s }'".into(),
            "200010000",
        ),
    ];
    eprintln!(
        "--- armv7 speed (NIXVM_JIT={})",
        std::env::var("NIXVM_JIT").unwrap_or_else(|_| "unset".into())
    );
    for (what, script, expect) in cases {
        let mut times = Vec::new();
        let mut last = String::new();
        for _ in 0..3 {
            let (took, out) = timed(&pulled, &script);
            assert!(out.contains(expect), "{what}: {out}");
            times.push(format!("{:.2}", took.as_secs_f64()));
            last = out;
        }
        eprintln!("{what}: {} s ({})", times.join(" "), last.trim());
    }
}
