//! The host's NVIDIA GPU in an AzusaOS guest (`nixvm run --azusa --nvidia`):
//! `nvidia-smi`, a CUDA driver API program (`tests/guest/cuda_probe.c`), and
//! ffmpeg's NVENC encoder and NVDEC decoder; in an Ubuntu image (`nixvm run
//! --image ... --nvidia`, the driver from the AzusaOS packages all the
//! same); and in an interactive [`Vm`].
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
use nixvm::sandbox::{Capture, Network, Sandbox, SandboxBuilder};
use nixvm::vm::{BootOptions, Vm};

/// Ubuntu 24.04 (amd64), by digest: an image root that isn't AzusaOS's.
#[cfg(all(feature = "oci", feature = "fetch"))]
const UBUNTU: &str = "mirror.gcr.io/library/ubuntu@sha256:\
                      b7521181b30c566b297c6b60a0a59124213353c05552c67c76285ffef2866486";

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

/// One GPU test at a time: the guests of one host process can't share the
/// GPU (each guest's UVM memory sits at the guest's own addresses in nixvm,
/// and the guests' addresses collide), and the timings of one test mustn't
/// count another's work.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The host's driver and the packages, and the GPU to this test alone
/// ([`GPU`]), or `None` (having said why).
fn gpu(test: &str) -> Option<(Azusa, NvidiaHost, std::sync::MutexGuard<'static, ()>)> {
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
    let gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Some((az, host, gpu))
}

/// Run `script` with `sh -c` in an AzusaOS root, with the host's GPU if
/// `host`, and `/work` the host directory `work`: its status and output.
fn run(az: &Azusa, host: Option<&NvidiaHost>, work: &Path, script: &str) -> (i32, String) {
    let builder = az
        .sandbox(
            Sandbox::builder(),
            &Root::Tmpfs,
            vec!["sh".into(), "-c".into(), script.into()],
        )
        .expect("the root");
    run_in(builder, az, host, work, script)
}

/// Run `builder` (a root and `script` its command), with the host's GPU if
/// `host`, and `/work` the host directory `work`: its status and output.
fn run_in(
    builder: SandboxBuilder,
    az: &Azusa,
    host: Option<&NvidiaHost>,
    work: &Path,
    script: &str,
) -> (i32, String) {
    let out = Capture::new();
    let mut builder = builder
        .work_dir(work)
        .network(Network::None)
        .wall_time(Duration::from_secs(300))
        .mem_bytes(4 << 30)
        .stdout(out.writer())
        .stderr(out.writer());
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
         ls /dev | grep nvidia && echo present-listed; \
         cat /dev/nvidiactl 2>/dev/null && echo opened; echo done",
    );
    assert_eq!(code, 0, "{out}");
    assert!(!out.contains("present") && !out.contains("opened"), "{out}");
    assert!(out.contains("done"), "{out}");
}

#[test]
fn nvidia_smi_cuda_nvenc_and_nvdec_in_the_guest() {
    let test = "nvidia_smi_cuda_nvenc_and_nvdec_in_the_guest";
    let Some((az, host, _gpu)) = gpu(test) else {
        return;
    };
    let work = TempDir::new("nv-gpu");

    // nvidia-smi: the AzusaOS package of the loaded module's version. The
    // nodes are /dev's own entries, with the host's numbers.
    let (code, out) = run(
        &az,
        Some(&host),
        &work.0,
        "ls /dev | grep '^nvidia' | tr '\\n' ' '; echo; \
         stat -c '%n %F %t:%T %a' /dev/nvidiactl /dev/nvidia0; \
         nvidia-smi -L; nvidia-smi",
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("nvidia0 nvidiactl"), "{out}");
    assert!(
        out.contains("/dev/nvidiactl character special file c3:ff 666"),
        "{out}"
    );
    assert!(
        out.contains("/dev/nvidia0 character special file c3:0 666"),
        "{out}"
    );
    assert!(out.contains("GPU 0:"), "{out}");
    assert!(
        out.contains(&format!("Driver Version: {}", host.version())),
        "{out}"
    );

    // The CUDA driver API: init, device, context, a copy both ways, a kernel.
    match build_cuda_probe(&work.0) {
        Ok(true) => {
            let (code, out) = run(&az, Some(&host), &work.0, "/work/cuda_probe");
            assert_eq!(code, 0, "{out}");
            assert!(
                out.contains("memcpy round trip") && out.contains("PASS"),
                "{out}"
            );
        }
        Ok(false) => panic!("gcc failed"),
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

/// `tests/guest/cuda_probe.c` built into `dir/cuda_probe` by the host's
/// gcc (against the host's glibc: it asks for nothing newer than 2.34).
fn build_cuda_probe(dir: &Path) -> std::io::Result<bool> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/guest/cuda_probe.c");
    let o = std::process::Command::new("gcc")
        .args(["-O2", "-o"])
        .arg(dir.join("cuda_probe"))
        .arg(&src)
        .arg("-ldl")
        .output()?;
    if !o.status.success() {
        eprintln!("gcc: {}", String::from_utf8_lossy(&o.stderr));
    }
    Ok(o.status.success())
}

/// An Ubuntu image's root with the opt-in (`nixvm run --image ... --nvidia`):
/// the driver's libraries from the AzusaOS package at `/pkg/main`, on
/// `LD_LIBRARY_PATH`; and without it, nothing of the kind.
#[cfg(all(feature = "oci", feature = "fetch"))]
#[test]
fn an_ubuntu_image_gets_the_gpu() {
    let test = "an_ubuntu_image_gets_the_gpu";
    let Some((az, host, _gpu)) = gpu(test) else {
        return;
    };
    let work = TempDir::new("nv-ubuntu");
    let image = |script: &str| {
        Sandbox::builder()
            .image(UBUNTU)
            .command(["sh", "-c", script])
    };

    let off = "ls /dev | grep nvidia && echo present-listed; \
               [ -e /dev/nvidiactl ] && echo present-ctl; [ -e /pkg ] && echo present-pkg; \
               [ -e /proc/driver/nvidia ] && echo present-proc; \
               echo ld=$LD_LIBRARY_PATH; echo done";
    let (code, out) = run_in(image(off), &az, None, &work.0, off);
    assert_eq!(code, 0, "{out}");
    assert!(!out.contains("present"), "{out}");
    assert!(out.contains("ld=\n") && out.contains("done"), "{out}");

    let on = "cat /etc/os-release | grep ^ID=; ls /dev | grep '^nvidia' | tr '\\n' ' '; echo; \
              stat -c '%n %F %t:%T' /dev/nvidiactl; echo ld=$LD_LIBRARY_PATH; nvidia-smi -L";
    let (code, out) = run_in(image(on), &az, Some(&host), &work.0, on);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("ID=ubuntu"), "{out}");
    assert!(out.contains("nvidia0 nvidiactl"), "{out}");
    assert!(
        out.contains("/dev/nvidiactl character special file c3:ff"),
        "{out}"
    );
    assert!(
        out.contains(&format!(
            "ld=/pkg/main/{}/lib64",
            nixvm::nvidia::libs_package(host.version())
        )),
        "{out}"
    );
    assert!(out.contains("GPU 0:"), "{out}");

    match build_cuda_probe(&work.0) {
        Ok(true) => {
            let script = "/work/cuda_probe";
            let (code, out) = run_in(image(script), &az, Some(&host), &work.0, script);
            assert_eq!(code, 0, "{out}");
            assert!(
                out.contains("memcpy round trip") && out.contains("PASS"),
                "{out}"
            );
        }
        Ok(false) => panic!("gcc failed"),
        Err(e) => eprintln!("{test}: no gcc ({e}), skipping the CUDA program"),
    }
}

/// Pump `vm` to its end (5 minutes at most): its status and output.
fn drive(vm: &mut Vm) -> (Option<i32>, String) {
    let mut out = Vec::new();
    let deadline = std::time::Instant::now() + Duration::from_secs(300);
    while vm.exit_code().is_none() && std::time::Instant::now() < deadline {
        let step = vm.pump_for(Duration::from_secs(1)).expect("pump");
        out.extend_from_slice(&step.stdout);
        out.extend_from_slice(&step.stderr);
        vm.close_stdin();
    }
    let out = String::from_utf8_lossy(&out).into_owned();
    eprintln!("--- vm\n{out}");
    (vm.exit_code(), out)
}

/// The interactive [`Vm`] with the opt-in ([`BootOptions::nvidia`]): an
/// AzusaOS root, and an Ubuntu image's; and without it, no nodes.
#[test]
fn an_interactive_vm_gets_the_gpu() {
    let test = "an_interactive_vm_gets_the_gpu";
    let Some((az, host, _gpu)) = gpu(test) else {
        return;
    };
    let driver = az.nvidia_driver(host).expect("the driver's packages");
    let script = "ls /dev | grep '^nvidia' | tr '\\n' ' '; echo; nvidia-smi -L";
    let argv = || vec!["sh".to_string(), "-c".to_string(), script.to_string()];

    let mut vm = Vm::boot_azusa_with_options(
        &az,
        Root::Tmpfs.open().unwrap(),
        argv(),
        2 << 30,
        &BootOptions::new().nvidia(driver.clone()),
    )
    .expect("boot");
    let (code, out) = drive(&mut vm);
    assert_eq!(code, Some(0), "{out}");
    assert!(
        out.contains("nvidia0 nvidiactl") && out.contains("GPU 0:"),
        "{out}"
    );

    let mut vm = Vm::boot_azusa(&az, Root::Tmpfs.open().unwrap(), argv(), 1 << 30).expect("boot");
    let (_, out) = drive(&mut vm);
    assert!(
        !out.contains("nvidiactl") && !out.contains("GPU 0:"),
        "{out}"
    );

    #[cfg(all(feature = "oci", feature = "fetch"))]
    {
        nixvm::env::Env::from_process().install();
        let img = nixvm::oci::pull(UBUNTU, nixvm::Arch::X86_64).expect("pull ubuntu");
        let opts = nixvm::oci::RunOptions {
            cmd: argv(),
            ..nixvm::oci::RunOptions::default()
        };
        let mut vm =
            Vm::boot_image_with_options(&img, &opts, 2 << 30, &BootOptions::new().nvidia(driver))
                .expect("boot");
        let (code, out) = drive(&mut vm);
        assert_eq!(code, Some(0), "{out}");
        assert!(
            out.contains("nvidia0 nvidiactl") && out.contains("GPU 0:"),
            "{out}"
        );
    }
}

/// Build `tests/guest/<name>.c` as `<dir>/<name>`: `false` (having said
/// so) if there's no gcc.
fn compile(test: &str, name: &str, dir: &Path) -> bool {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/guest/{name}.c"));
    match std::process::Command::new("gcc")
        .args(["-O2", "-o"])
        .arg(dir.join(name))
        .arg(&src)
        .arg("-ldl")
        .output()
    {
        Ok(o) if o.status.success() => true,
        Ok(o) => panic!("gcc: {}", String::from_utf8_lossy(&o.stderr)),
        Err(e) => {
            eprintln!("{test}: skipping: no gcc ({e})");
            false
        }
    }
}

/// The CPU time (user and system) of thread `task` of this process
/// (`/proc/self/task/<task>`), in clock ticks.
fn cpu_ticks(task: &str) -> u64 {
    let stat = std::fs::read_to_string(format!("/proc/self/task/{task}/stat")).unwrap();
    // After the parenthesized command: state is field 3, utime 14, stime 15.
    let rest = &stat[stat.rfind(')').unwrap() + 2..];
    let f: Vec<&str> = rest.split(' ').collect();
    f[11].parse::<u64>().unwrap() + f[12].parse::<u64>().unwrap()
}

#[test]
fn cuda_blocking_sync_waits_without_spinning() {
    let test = "cuda_blocking_sync_waits_without_spinning";
    let Some((az, host, _gpu)) = gpu(test) else {
        return;
    };
    let work = TempDir::new("nv-sync");
    if !compile(test, "cuda_sync", &work.0) {
        return;
    }
    // The host's CPU time over the guest's waits: the guest says when they
    // begin and end; a thread watching its output takes the time then. The
    // time of this thread, which runs the guest (one CPU: the serial
    // scheduler), not of the other tests'.
    let me = std::fs::read_link("/proc/thread-self").unwrap();
    let me = me.file_name().unwrap().to_string_lossy().into_owned();
    let out = Capture::new();
    let watch = out.clone();
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop = std::sync::Arc::clone(&done);
    let watcher = std::thread::spawn(move || {
        let mut begin = None;
        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
            let t = watch.text();
            if begin.is_none() && t.contains("SYNC-BEGIN") {
                begin = Some((std::time::Instant::now(), cpu_ticks(&me)));
            }
            if let Some((t0, c0)) = begin
                && t.contains("SYNC-END")
            {
                return Some((t0.elapsed(), cpu_ticks(&me) - c0));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        None
    });
    let builder = Sandbox::builder()
        .work_dir(&work.0)
        .network(Network::None)
        .wall_time(Duration::from_secs(120))
        .mem_bytes(4 << 30)
        .ncpus(1)
        .stdout(out.writer())
        .stderr(out.writer());
    let builder = az
        .sandbox(builder, &Root::Tmpfs, vec!["/work/cuda_sync".into()])
        .expect("the root");
    let builder = az.nvidia(builder, host).expect("the driver's packages");
    let outcome = builder.execute().expect("the run");
    done.store(true, std::sync::atomic::Ordering::Relaxed);
    let host_cpu = watcher.join().unwrap();
    let text = out.text();
    eprintln!("--- cuda_sync\n{text}");
    assert_eq!(outcome.exit_code, 0, "{text}");
    assert!(text.contains("PASS"), "{text}");
    let (wall, ticks) = host_cpu.expect("the guest said when its waits began and ended");
    // The clock tick of /proc/self/stat: 100 Hz on Linux x86-64.
    let cpu = Duration::from_millis(ticks * 10);
    eprintln!("host: {wall:?} of waits took {cpu:?} of CPU");
    assert!(
        cpu < wall / 3,
        "the host spun while the guest waited: {cpu:?} of CPU in {wall:?}"
    );
}

#[test]
fn cuda_host_registration_managed_memory_and_peers() {
    let test = "cuda_host_registration_managed_memory_and_peers";
    let Some((az, host, _gpu)) = gpu(test) else {
        return;
    };
    let work = TempDir::new("nv-mem");
    if !compile(test, "cuda_mem", &work.0) {
        return;
    }
    let (code, out) = run(&az, Some(&host), &work.0, "/work/cuda_mem /work");
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("PASS"), "{out}");
}
