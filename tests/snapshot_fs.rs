//! Snapshots of machines whose root comes from outside them
//! (docs/snapshot.md § 6, filesystems): an OCI image's root, recorded by its
//! manifest's digest and pulled again (from the blob cache) on restore, and
//! an AzusaOS root whose `/pkg/main` is recorded as the packages the guest
//! looked up — served by the host's own `/pkg/main`, or by nixvm from the
//! package index, and restored either way.
//!
//! The OCI test reaches a registry, so it's skipped unless
//! `NIXVM_OCI_TESTS=1` (as `tests/oci_images.rs`); the AzusaOS ones need the
//! package database (cached, or the network) and skip themselves, saying
//! so, without it (`NIXVM_AZUSA_TESTS=0` skips them outright).
#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(all(feature = "oci", feature = "fetch"), feature = "apkg")
))]

use std::sync::Mutex;
use std::time::{Duration, Instant};

use nixvm::kernel::RestoreOptions;
use nixvm::sandbox::{Capture, Sandbox, SandboxBuilder};

/// The environment the tests run in: a KVM guest told only of the CPU
/// features every backend has (so its snapshots restore on the
/// interpreter), plus `extra`. The tests here change it, one at a time.
fn set_env(extra: &[(&str, &str)]) {
    let mut env = nixvm::env::Env::from_process().with("NIXVM_CPU", "baseline");
    for (k, v) in extra {
        env = env.with(*k, *v);
    }
    env.install();
}

/// One test at a time changes the environment.
static ENV: Mutex<()> = Mutex::new(());

/// The backends to restore on: KVM (when there) and the interpreter.
fn backends() -> Vec<(&'static str, Box<dyn nixvm::vcpu::Backend>)> {
    let mut v: Vec<(&'static str, Box<dyn nixvm::vcpu::Backend>)> = Vec::new();
    if let Ok(b) = nixvm::vcpu::select(nixvm::Arch::X86_64)
        && b.name() == "kvm"
    {
        v.push(("kvm", b));
    }
    v.push((
        "interp",
        nixvm::vcpu::interpreter(nixvm::Arch::X86_64).unwrap(),
    ));
    v
}

/// Run `b` until it prints `ready`, snapshot it and stop it: the snapshot.
fn snapshot_at_ready(b: SandboxBuilder) -> Vec<u8> {
    let out = Capture::new();
    let sandbox = b.stdout(out.writer()).stderr(out.writer()).build();
    let ctl = sandbox.controller();
    let run = std::thread::spawn(move || sandbox.execute());
    let end = Instant::now() + Duration::from_secs(120);
    while !out.text().contains("ready\n") {
        assert!(Instant::now() < end, "never ready: {}", out.text());
        assert!(!run.is_finished(), "ended: {}", out.text());
        std::thread::sleep(Duration::from_millis(10));
    }
    let snap = Capture::new();
    ctl.snapshot_and_stop(snap.writer()).expect("snapshot");
    let _ = run.join().unwrap();
    snap.contents()
}

/// Restore `snap` with `opts` and run it to the end: exit code and output.
fn restore_and_run(snap: &[u8], opts: RestoreOptions) -> (i32, String) {
    let out = Capture::new();
    let outcome = Sandbox::restore(snap, opts)
        .expect("restore")
        .stdout(out.writer())
        .stderr(out.writer())
        .execute()
        .expect("run");
    (outcome.exit_code, out.text())
}

/// What an uninterrupted run of `b` prints after `ready`.
fn plain_tail(b: SandboxBuilder) -> String {
    let out = Capture::new();
    let outcome = b
        .stdout(out.writer())
        .stderr(out.writer())
        .build()
        .execute()
        .unwrap();
    assert_eq!(outcome.exit_code, 0, "{}", out.text());
    out.text()
        .split_once("ready\n")
        .unwrap_or_else(|| panic!("no ready: {}", out.text()))
        .1
        .to_string()
}

#[cfg(all(feature = "oci", feature = "fetch"))]
const ALPINE: &str = "docker.io/library/alpine:3.22@sha256:49340b346798875b5592e5d420241f2f9cfba5f47e62ebb1446a1b34734e898f";

/// An OCI image's root is recorded by its manifest's digest (`snapshot
/// info` names it) and made again from the image on restore, on each
/// backend; the guest's changes (in the overlay's upper) come with it.
#[cfg(all(feature = "oci", feature = "fetch"))]
#[test]
fn an_oci_image_root_restores_by_digest() {
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set_env(&[]);
    if std::env::var_os("NIXVM_OCI_TESTS").is_none_or(|v| v != "1") {
        eprintln!("NIXVM_OCI_TESTS not set; skipping the OCI image snapshot test");
        return;
    }
    // Docker Hub, or its mirror when it rate-limits.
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
    let script = "echo changed > /etc/motd; echo ready; sleep 1; cat /etc/alpine-release; \
                  cat /etc/motd; ls /bin | wc -l";
    let builder = || {
        Sandbox::builder()
            .image(name.clone())
            .command(["/bin/sh", "-c", script])
    };
    let want = plain_tail(builder());
    assert!(want.starts_with("3.22."), "{want}");
    let snap = snapshot_at_ready(builder());
    let info = nixvm::snapshot::info(&snap[..]).unwrap();
    let need = info
        .manifest
        .needs
        .iter()
        .find(|n| n.point == "/")
        .unwrap_or_else(|| panic!("{:?}", info.manifest.needs));
    assert_eq!(need.kind, "oci");
    assert!(
        need.what.contains("library/alpine") && need.what.contains("sha256:"),
        "{need:?}"
    );
    for (target, b) in backends() {
        let (code, got) = restore_and_run(&snap, RestoreOptions::default().backend(b));
        assert_eq!((code, got.as_str()), (0, want.as_str()), "on {target}");
        eprintln!("alpine by digest: restored on {target}: ok");
    }
}

/// The AzusaOS package database, or `None` (having said why).
#[cfg(feature = "apkg")]
fn azusa(host: nixvm::azusa::HostPkg) -> Option<nixvm::azusa::Azusa> {
    use nixvm::azusa;
    if std::env::var_os("NIXVM_AZUSA_TESTS").is_some_and(|v| v == "0") {
        eprintln!("NIXVM_AZUSA_TESTS=0; skipping");
        return None;
    }
    azusa::apkg::set_quiet(true);
    let cache = std::env::var_os("NIXVM_APKG_CACHE")
        .map_or_else(azusa::default_cache_dir, std::path::PathBuf::from);
    let opts = azusa::OpenOptions {
        host_pkg: host,
        ..azusa::OpenOptions::default()
    };
    match azusa::open_with(&cache, &opts) {
        Ok(az) => Some(az),
        Err(e) => {
            eprintln!("skipping: the AzusaOS packages can't be opened: {e}");
            None
        }
    }
}

/// An AzusaOS root: its `/pkg/main` recorded as the packages the guest
/// looked up, served by nixvm from the index (`NIXVM_HOST_PKG=0`) or by
/// the host's own `/pkg/main`, and restored on each backend — a snapshot
/// taken in host mode restores in host mode where the host has it, and
/// from the index (each name held to the package it led to) where it's
/// turned off.
#[cfg(feature = "apkg")]
#[test]
fn an_azusa_root_restores_with_its_packages() {
    use nixvm::azusa::{HostPkg, Root};
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set_env(&[]);
    let script = vec![
        "sh".to_string(),
        "-c".to_string(),
        "echo ready; sleep 1; readlink /pkg/main/sys-apps.busybox.core; \
         /pkg/main/sys-apps.busybox.core/bin/busybox echo from busybox; ls /usr/azusa | head -1"
            .to_string(),
    ];
    let host_there = nixvm::azusa::host::detect(nixvm::Arch::X86_64).is_some();
    for mode in [HostPkg::Off, HostPkg::On] {
        if mode == HostPkg::On && !host_there {
            eprintln!("no host /pkg/main: skipping the host mode");
            continue;
        }
        let Some(az) = azusa(mode) else { return };
        assert_eq!(az.host_dir().is_some(), mode == HostPkg::On);
        let builder = || {
            az.sandbox(Sandbox::builder(), &Root::Tmpfs, script.clone())
                .unwrap()
        };
        let want = plain_tail(builder());
        assert!(
            want.contains("sys-apps.busybox.core.") && want.contains("from busybox"),
            "{want}"
        );
        let mut taken = Vec::new();
        for (from, _) in backends() {
            set_env(if from == "interp" {
                &[("NIXVM_INTERP", "1")]
            } else {
                &[]
            });
            let snap = snapshot_at_ready(builder());
            set_env(&[]);
            let info = nixvm::snapshot::info(&snap[..]).unwrap();
            let need = info
                .manifest
                .needs
                .iter()
                .find(|n| n.point == "/pkg/main")
                .unwrap_or_else(|| panic!("{:?}", info.manifest.needs));
            assert_eq!(need.kind, "apkg");
            assert!(need.what.contains("sys-apps.busybox.core."), "{need:?}");
            for (target, b) in backends() {
                // glibc's loader, on KVM, saves registers with XSAVEC, which
                // the interpreter lacks (and the CPU check doesn't cover).
                if from == "kvm" && target == "interp" {
                    continue;
                }
                // The interpreter's guest could see RDRAND and RDTSCP, which
                // KVM's baseline model hides: forced past that check.
                let forced = from == "interp" && target == "kvm";
                let opts = RestoreOptions::default().backend(b).force(forced);
                let (code, got) = restore_and_run(&snap, opts);
                assert_eq!(
                    (code, got.as_str()),
                    (0, want.as_str()),
                    "{mode:?} {from} -> {target}"
                );
                eprintln!("azusa ({mode:?}): {from} -> {target}: ok");
            }
            taken.push(snap);
        }
        let snap = taken.pop().expect("taken on the interpreter");
        if mode == HostPkg::On {
            // The host's mount turned off: from the index.
            set_env(&[("NIXVM_HOST_PKG", "0")]);
            let (code, got) = restore_and_run(
                &snap,
                RestoreOptions::default()
                    .backend(nixvm::vcpu::interpreter(nixvm::Arch::X86_64).unwrap()),
            );
            set_env(&[]);
            assert_eq!((code, got.as_str()), (0, want.as_str()), "host -> index");
            eprintln!("azusa (host mode) restored from the index: ok");
        }
    }
}
