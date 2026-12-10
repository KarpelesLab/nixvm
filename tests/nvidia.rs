//! The host's NVIDIA GPU in an AzusaOS guest (`nixvm run --azusa --nvidia`):
//! `nvidia-smi`, a CUDA driver API program (`tests/guest/cuda_probe.c`), and
//! ffmpeg's NVENC encoder and NVDEC decoder.
//!
//! The GPU tests touch the host's GPU (briefly: a 4 MiB copy, one tiny
//! kernel, a one-second clip), so they run only when asked: with
//! `NIXVM_NVIDIA=1`, an NVIDIA driver loaded and its device nodes open to
//! this user, KVM, and the AzusaOS package database (see `tests/azusa.rs`)
//! holding the userspace driver of the loaded module's version. Otherwise
//! they print `skipping` and why. The check that nothing NVIDIA is reachable
//! without the opt-in runs whenever the package database is there.

#![cfg(feature = "apkg")]

use std::path::{Path, PathBuf};
use std::time::Duration;

use nixvm::azusa::{self, Azusa, Root};
use nixvm::nvidia::NvidiaHost;
use nixvm::sandbox::{Capture, Network, Sandbox};

fn open(test: &str) -> Option<Azusa> {
    if std::env::var_os("NIXVM_AZUSA_TESTS").is_some_and(|v| v == "0") {
        eprintln!("{test}: NIXVM_AZUSA_TESTS=0; skipping");
        return None;
    }
    azusa::apkg::set_quiet(true);
    let cache =
        std::env::var_os("NIXVM_APKG_CACHE").map_or_else(azusa::default_cache_dir, PathBuf::from);
    match azusa::open(&cache) {
        Ok(az) => Some(az),
        Err(e) => {
            eprintln!("{test}: skipping: no AzusaOS package database: {e}");
            None
        }
    }
}

/// The host's driver and the packages, or `None` (having said why).
fn gpu(test: &str) -> Option<(Azusa, NvidiaHost)> {
    if std::env::var("NIXVM_NVIDIA").map_or(true, |v| v != "1") {
        eprintln!("{test}: skipping: set NIXVM_NVIDIA=1 to run it on the host's NVIDIA GPU");
        return None;
    }
    if !matches!(nixvm::vcpu::kvm_status(), nixvm::vcpu::KvmStatus::Usable) {
        eprintln!("{test}: skipping: no KVM");
        return None;
    }
    let host = match nixvm::nvidia::probe() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("{test}: skipping: {e}");
            return None;
        }
    };
    let az = open(test)?;
    if let Err(e) = az.nvidia(Sandbox::builder(), host.clone()) {
        eprintln!("{test}: skipping: {e}");
        return None;
    }
    Some((az, host))
}

/// Run `script` with `sh -c` in an AzusaOS root, with the host's GPU if
/// `host`, and `/work` the host directory `work`: its status and output.
fn run(az: &Azusa, host: Option<&NvidiaHost>, work: &Path, script: &str) -> (i32, String) {
    let out = Capture::new();
    let builder = Sandbox::builder()
        .work_dir(work)
        .network(Network::None)
        .wall_time(Duration::from_secs(300))
        .mem_bytes(4 << 30)
        .stdout(out.writer())
        .stderr(out.writer());
    let mut builder = az
        .sandbox(
            builder,
            &Root::Tmpfs,
            vec!["sh".into(), "-c".into(), script.into()],
        )
        .expect("the root");
    if let Some(h) = host {
        builder = az
            .nvidia(builder, h.clone())
            .expect("the driver's packages");
    }
    let outcome = builder.execute().expect("the run");
    let text = out.text();
    eprintln!("--- {script}\n{text}");
    (outcome.exit_code, text)
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("nixvm-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn nothing_nvidia_without_the_opt_in() {
    let Some(az) = open("nothing_nvidia_without_the_opt_in") else {
        return;
    };
    let work = TempDir::new("nv-off");
    let (code, out) = run(
        &az,
        None,
        &work.0,
        "for f in /dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm /dev/nvidia-caps \
         /proc/driver/nvidia /sys/module/nvidia; do \
         [ -e $f ] && echo present $f; done; \
         cat /dev/nvidiactl 2>/dev/null && echo opened; echo done",
    );
    assert_eq!(code, 0, "{out}");
    assert!(!out.contains("present") && !out.contains("opened"), "{out}");
    assert!(out.contains("done"), "{out}");
}

#[test]
fn nvidia_smi_cuda_nvenc_and_nvdec_in_the_guest() {
    let test = "nvidia_smi_cuda_nvenc_and_nvdec_in_the_guest";
    let Some((az, host)) = gpu(test) else {
        return;
    };
    let work = TempDir::new("nv-gpu");

    // nvidia-smi: the AzusaOS package of the loaded module's version.
    let (code, out) = run(&az, Some(&host), &work.0, "nvidia-smi -L; nvidia-smi");
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("GPU 0:"), "{out}");
    assert!(
        out.contains(&format!("Driver Version: {}", host.version())),
        "{out}"
    );

    // The CUDA driver API: init, device, context, a copy both ways, a kernel.
    let probe = work.0.join("cuda_probe");
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/guest/cuda_probe.c");
    match std::process::Command::new("gcc")
        .args(["-O2", "-o"])
        .arg(&probe)
        .arg(&src)
        .arg("-ldl")
        .output()
    {
        Ok(o) if o.status.success() => {
            let (code, out) = run(&az, Some(&host), &work.0, "/work/cuda_probe");
            assert_eq!(code, 0, "{out}");
            assert!(
                out.contains("memcpy round trip") && out.contains("PASS"),
                "{out}"
            );
        }
        Ok(o) => panic!("gcc: {}", String::from_utf8_lossy(&o.stderr)),
        Err(e) => eprintln!("{test}: no gcc ({e}), skipping the CUDA program"),
    }

    // NVENC, then NVDEC on what it made: decoded on the GPU, each frame as
    // the software decoder makes it.
    let (code, out) = run(
        &az,
        Some(&host),
        &work.0,
        "set -e; cd /work; \
         ffmpeg -hide_banner -loglevel error -f lavfi \
           -i testsrc=duration=1:size=640x360:rate=30 -pix_fmt yuv420p \
           -c:v h264_nvenc -y enc.mp4; \
         ffmpeg -hide_banner -loglevel error -hwaccel cuda -hwaccel_output_format cuda \
           -i enc.mp4 -vf hwdownload,format=nv12 -f framemd5 gpu.md5; \
         ffmpeg -hide_banner -loglevel error -i enc.mp4 -pix_fmt nv12 -f framemd5 cpu.md5; \
         grep -v '^#' gpu.md5 | cut -d, -f6 > g; grep -v '^#' cpu.md5 | cut -d, -f6 > c; \
         echo frames=$(wc -l < g); cmp g c && echo nvdec-matches",
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("frames=30"), "{out}");
    assert!(out.contains("nvdec-matches"), "{out}");
}
