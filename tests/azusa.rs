//! AzusaOS userlands from the real package repository (`apkg` feature).
//!
//! These need the AzusaOS package database: a cached copy (in
//! `NIXVM_APKG_CACHE`, else `~/.nixvm/apkg`) or the network to fetch it
//! (`https://data.apkg.net/`). Without either — no index cached and the
//! repository unreachable (DNS or connection failure) — they print
//! `skipping` and the reason, and pass; any other failure to open the
//! database fails them. `NIXVM_AZUSA_TESTS=0` skips them outright.

#![cfg(feature = "apkg")]

use std::path::PathBuf;
use std::time::Duration;

use nixvm::azusa::{self, Azusa, Root};
use nixvm::fs::{MountFs, NodeKind};
use nixvm::sandbox::{Capture, Network, Sandbox};

fn cache_dir() -> PathBuf {
    std::env::var_os("NIXVM_APKG_CACHE").map_or_else(azusa::default_cache_dir, PathBuf::from)
}

/// Whether `e` says the repository can't be reached: a transport error
/// (rsurl's `io error: …` — DNS, connect, timeout), not an HTTP status, a
/// bad response or anything local. apkg hands network errors over as text.
fn unreachable(e: &azusa::apkg::Error) -> bool {
    e.is_unreachable()
}

/// The database, or `None` (having said why) when the tests can't run.
fn open(test: &str) -> Option<Azusa> {
    open_for(test, nixvm::Arch::X86_64)
}

/// [`open`] for `arch`'s packages.
fn open_for(test: &str, arch: nixvm::Arch) -> Option<Azusa> {
    if std::env::var_os("NIXVM_AZUSA_TESTS").is_some_and(|v| v == "0") {
        eprintln!("{test}: NIXVM_AZUSA_TESTS=0; skipping");
        return None;
    }
    azusa::apkg::set_quiet(true);
    let opts = azusa::OpenOptions {
        arch,
        ..azusa::OpenOptions::default()
    };
    match azusa::open_with(&cache_dir(), &opts) {
        Ok(az) => Some(az),
        Err(e) if unreachable(&e) && !cached(arch) => {
            eprintln!(
                "{test}: skipping: the AzusaOS package database is neither cached in {} nor \
                 downloadable (offline?): {e}",
                cache_dir().display()
            );
            None
        }
        Err(e) => panic!(
            "{test}: opening the AzusaOS package database in {}: {e}",
            cache_dir().display()
        ),
    }
}

/// Whether the cache holds `arch`'s index (then opening needs no network).
fn cached(arch: nixvm::Arch) -> bool {
    cache_dir()
        .join(format!(
            "{}.{}.apkgdb",
            azusa::DATABASE,
            azusa::platform(arch)
        ))
        .is_file()
}

struct TempDir(PathBuf);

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

#[test]
fn pkg_main_resolves_real_packages() {
    let Some(az) = open("pkg_main_resolves_real_packages") else {
        return;
    };
    let mut fs = az.pkg_fs();
    assert_eq!(fs.stat("").unwrap().kind, NodeKind::Dir);
    assert!(fs.readdir("").is_err(), "the root can't be listed");

    // A partial name is a link to the full name of its newest version...
    let a = fs.stat("sys-apps.busybox.core").expect("busybox resolves");
    assert_eq!(a.kind, NodeKind::Symlink);
    let full = fs.readlink("sys-apps.busybox.core").unwrap();
    assert!(
        full.starts_with("sys-apps.busybox.core.") && full.ends_with(".linux.amd64"),
        "{full}"
    );
    // ... as is one with the platform suffix,
    assert_eq!(
        fs.readlink("sys-apps.busybox.core.linux.amd64").unwrap(),
        full
    );
    // and the full name is the package's directory.
    assert_eq!(fs.stat(&full).unwrap().kind, NodeKind::Dir);
    assert!(
        fs.readdir(&format!("{full}/bin"))
            .unwrap()
            .iter()
            .any(|e| e.name == "busybox")
    );

    // A partial name traversed as a directory reaches the contents.
    let script = read(&mut *fs, "azusa.symlinks.core/azusa/makeroot.sh");
    assert!(script.starts_with("#!/bin/sh"), "{script}");
    assert!(script.contains("azusa.baselayout.core"));

    assert!(fs.stat("no-such.package.anywhere").is_none());
    assert!(fs.stat("ld.so.cache").unwrap().size > 0);
}

fn read(fs: &mut dyn MountFs, rel: &str) -> String {
    let size = fs.stat(rel).expect(rel).size as usize;
    let mut buf = vec![0; size];
    let mut done = 0;
    while done < size {
        match fs.read_at(rel, done as u64, &mut buf[done..]).unwrap() {
            0 => break,
            n => done += n,
        }
    }
    String::from_utf8_lossy(&buf[..done]).into_owned()
}

/// Run `script` with `sh -c` in an AzusaOS root; its exit status and output.
fn run(az: &Azusa, root: &Root, script: &str) -> (i32, String) {
    let out = Capture::new();
    let builder = Sandbox::builder()
        .no_work_dir()
        .network(Network::None)
        .wall_time(Duration::from_secs(300))
        .mem_bytes(2 << 30)
        .stdout(out.writer())
        .stderr(out.writer());
    let outcome = az
        .sandbox(builder, root, vec!["sh".into(), "-c".into(), script.into()])
        .expect("the root")
        .execute()
        .expect("the run");
    let text = out.text();
    eprintln!("--- {script}\n{text}");
    (outcome.exit_code, text)
}

#[test]
fn an_azusa_root_boots_and_runs_its_programs() {
    let Some(az) = open("an_azusa_root_boots_and_runs_its_programs") else {
        return;
    };
    let (code, out) = run(
        &az,
        &Root::Tmpfs,
        "echo shell=$BASH_VERSION; \
         ls /bin | grep -qx ls && echo ls-ok; \
         ls --version | head -n1; \
         grep -q '^ID=azusa' /etc/os-release && echo etc-ok; \
         grep -q '^root:' /etc/passwd && echo passwd-ok; \
         readlink /bin; \
         /pkg/main/dev-lang.python.core/bin/python3 -c 'print(\"py\", 6 * 7)'",
    );
    assert_eq!(code, 0, "{out}");
    // `sh` is the root's bash, `ls` its GNU coreutils: not busybox's applets.
    assert!(out.contains("shell=5."), "{out}");
    assert!(out.contains("GNU coreutils"), "{out}");
    for want in [
        "ls-ok",
        "etc-ok",
        "passwd-ok",
        "/pkg/main/azusa.symlinks.core.linux.amd64/bin",
        "py 42",
    ] {
        assert!(out.contains(want), "{want}: {out}");
    }
}

/// arm64: the root made by the x86-64 makeroot.sh with `amd64` swapped for
/// `arm64`, the programs arm64 builds (on the interpreter, on an x86-64 host).
#[test]
fn an_arm64_azusa_root_boots_and_runs_its_programs() {
    let Some(az) = open_for(
        "an_arm64_azusa_root_boots_and_runs_its_programs",
        nixvm::Arch::Aarch64,
    ) else {
        return;
    };
    let (code, out) = run(
        &az,
        &Root::Tmpfs,
        "uname -m; \
         grep -q '^ID=azusa' /etc/os-release && echo etc-ok; \
         readlink /bin; \
         python3 -c 'import platform; print(\"py\", platform.machine(), 6 * 7)'",
    );
    assert_eq!(code, 0, "{out}");
    for want in [
        "aarch64",
        "etc-ok",
        "/pkg/main/azusa.symlinks.core.linux.arm64/bin",
        "py aarch64 42",
    ] {
        assert!(out.contains(want), "{want}: {out}");
    }
}

/// Offline: with the index and the packages a run uses cached, a run that
/// may download nothing still boots and runs them.
#[test]
fn an_offline_database_serves_what_is_cached() {
    // Online first, so what the run needs is cached.
    let Some(az) = open("an_offline_database_serves_what_is_cached") else {
        return;
    };
    let script = "/pkg/main/dev-lang.python.core/bin/python3 -c 'print(\"py\", 6 * 7)'";
    assert_eq!(run(&az, &Root::Tmpfs, script).0, 0);
    let opts = azusa::OpenOptions {
        offline: true,
        ..azusa::OpenOptions::default()
    };
    let az = azusa::open_with(&cache_dir(), &opts).expect("the cached index, offline");
    let (code, out) = run(&az, &Root::Tmpfs, script);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("py 42"), "{out}");
}

/// A tmpfs root starts initialized (from the cached snapshot, makeroot.sh
/// isn't run in it), without the per-run files, and each run gets its own:
/// nothing one writes is there for the next.
#[test]
fn a_tmpfs_azusa_root_starts_initialized_and_is_thrown_away() {
    let Some(az) = open("a_tmpfs_azusa_root_starts_initialized_and_is_thrown_away") else {
        return;
    };
    let mut fs = az.open_root(&Root::Tmpfs).expect("the initialized root");
    assert!(fs.stat("usr/azusa/busybox").is_some(), "initialized");
    assert!(read(&mut *fs, "etc/os-release").contains("ID=azusa"));
    for per_run in ["etc/resolv.conf", "etc/hostname"] {
        assert!(fs.stat(per_run).is_none(), "{per_run} left to the run");
    }
    for dir in ["dev", "proc", "sys", "tmp", "pkg/main"] {
        assert_eq!(fs.stat(dir).unwrap().kind, NodeKind::Dir, "{dir}");
    }
    // An empty root (Root::open) is initialized by the guest instead.
    assert!(Root::Tmpfs.open().unwrap().stat("usr/azusa").is_none());

    let (code, out) = run(
        &az,
        &Root::Tmpfs,
        "cat /etc/hostname; echo kept >/root/note; echo '# mine' >>/etc/profile; echo done",
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("done") && out.contains("nixvm"), "{out}");
    let (code, out) = run(
        &az,
        &Root::Tmpfs,
        "test -e /root/note && echo note-kept; tail -n1 /etc/profile; echo done",
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("done"), "{out}");
    assert!(
        !out.contains("note-kept") && !out.contains("# mine"),
        "{out}"
    );
}

#[test]
fn a_persistent_azusa_root_is_initialized_once() {
    let Some(az) = open("a_persistent_azusa_root_is_initialized_once") else {
        return;
    };
    let dir = TempDir::new("azusa-root");
    let root = Root::Persistent(dir.0.clone());
    let (code, out) = run(
        &az,
        &root,
        "echo kept >/root/note; echo '# mine' >>/etc/profile; echo done",
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("done"), "{out}");
    // The second run finds the root as the first left it: initialized, with
    // its changes, and not initialized over.
    let (code, out) = run(
        &az,
        &root,
        "cat /root/note; tail -n1 /etc/profile; test -x /usr/azusa/busybox && echo init-ok",
    );
    assert_eq!(code, 0, "{out}");
    for want in ["kept", "# mine", "init-ok"] {
        assert!(out.contains(want), "{want}: {out}");
    }
    assert!(dir.0.join("etc/passwd").is_file());
}

#[test]
fn an_interactive_vm_boots_an_azusa_root() {
    let Some(az) = open("an_interactive_vm_boots_an_azusa_root") else {
        return;
    };
    // An empty root: the guest initializes it (makeroot.sh in the guest).
    let mut vm = nixvm::vm::Vm::boot_azusa(
        &az,
        Root::Tmpfs.open().unwrap(),
        vec![
            "sh".into(),
            "-c".into(),
            "echo vm=$(id -u):$(cat /etc/hostname 2>/dev/null || echo -)".into(),
        ],
        1 << 30,
    )
    .expect("boot");
    let mut out = Vec::new();
    let deadline = std::time::Instant::now() + Duration::from_secs(300);
    while vm.exit_code().is_none() && std::time::Instant::now() < deadline {
        let step = vm.pump_for(Duration::from_secs(1)).expect("pump");
        out.extend_from_slice(&step.stdout);
        out.extend_from_slice(&step.stderr);
    }
    let out = String::from_utf8_lossy(&out);
    assert_eq!(vm.exit_code(), Some(0), "{out}");
    assert!(out.contains("vm=0:"), "{out}");
}
