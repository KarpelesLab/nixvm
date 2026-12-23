//! Root images an embedder runs: an image pulled from a registry and booted
//! straight from its cached squashfs, and a persistent writable layer that
//! keeps what one guest did for the next.
//!
//! * `a_pulled_image_boots` needs `NIXVM_PULL_IMAGE`: an image reference, or
//!   `alpine` for `nixvm::image::ALPINE`; it pulls from the real registry,
//!   for `NIXVM_PULL_ARCH` (`x86_64`/`aarch64`; default the host's).
//!   With `NIXVM_NET=host` as well, it `apk add`s make into a persistent upper
//!   and checks that the next guest has it.
//! * `alpine_has_a_32_bit_arm_root` pulls `nixvm::image::ALPINE`'s
//!   `linux/arm/v7` root from the real registry (skipping itself without a
//!   network) and checks its programs are 32-bit ARM.
//! * `the_persistent_upper_outlives_the_guest` needs `NIXVM_ALPINE_TAR` (an
//!   uncompressed minirootfs `.tar`), as `tests/alpine_boot.rs`.
//!
//! * `real_tools_keep_file_times_and_flags` needs `NIXVM_PULL_IMAGE` too:
//!   it runs `tests/root_images/filetools.sh` with the image's busybox, and
//!   with `NIXVM_NET=host` as well installs coreutils, rsync, tar, make and
//!   e2fsprogs from Alpine's repositories for the rest of it.
//!
//! The first, this one and the last skip themselves without these (CI
//! checks they don't).

#![cfg(feature = "fstool")]

use nixvm::fs::{FsToolMount, MountFs, Overlay};
use nixvm::vm::Vm;

fn drain(vm: &mut Vm) -> String {
    let mut out = Vec::new();
    for _ in 0..256 {
        let step = vm.pump().expect("pump");
        out.extend_from_slice(&step.stdout);
        out.extend_from_slice(&step.stderr);
        if step.exit_code.is_some() || (step.stdout.is_empty() && step.stderr.is_empty()) {
            break;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Run `script` in a shell booted from `root`; everything it printed.
fn run(root: Box<dyn MountFs>, script: &str) -> String {
    let mut vm = Vm::boot_root(
        root,
        vec!["/bin/busybox".into(), "sh".into()],
        512 * 1024 * 1024,
    )
    .expect("boot");
    let _ = drain(&mut vm);
    vm.write_stdin(format!("{script}\necho END-OF-SCRIPT\nexit\n").as_bytes());
    let mut out = String::new();
    // Long enough for an `apk add` over the network.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(300);
    while std::time::Instant::now() < deadline {
        out.push_str(&drain(&mut vm));
        if vm.exit_code().is_some() {
            break;
        }
    }
    eprintln!("--- {script}\n{out}");
    assert!(
        out.contains("END-OF-SCRIPT"),
        "the script ran to the end: {out}"
    );
    out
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

#[cfg(feature = "images")]
#[test]
fn a_pulled_image_boots() {
    nixvm::env::Env::from_process().install();
    let Ok(reference) = std::env::var("NIXVM_PULL_IMAGE") else {
        eprintln!("NIXVM_PULL_IMAGE not set; skipping the registry pull test");
        return;
    };
    let reference = if reference == "alpine" {
        nixvm::image::ALPINE.to_string()
    } else {
        reference
    };
    let arch = match std::env::var("NIXVM_PULL_ARCH").as_deref() {
        Ok("aarch64") => nixvm::Arch::Aarch64,
        Ok("x86_64") => nixvm::Arch::X86_64,
        _ if cfg!(target_arch = "aarch64") => nixvm::Arch::Aarch64,
        _ => nixvm::Arch::X86_64,
    };
    let cache = TempDir::new("pull-cache");
    let opts = nixvm::image::PullOptions::default;
    let pulled =
        nixvm::image::pull_image(&reference, arch, &cache.0, opts()).expect("pull the image");
    let size = std::fs::metadata(&pulled.path).expect("the root").len();
    eprintln!(
        "pulled {} as {}: {} ({size} bytes)",
        pulled.reference,
        pulled.manifest_digest,
        pulled.path.display()
    );
    let lower = pulled.open().expect("open the root");
    let root = Overlay::new(Box::new(lower), Box::new(nixvm::fs::TmpFs::new()));
    let out = run(Box::new(root), "cat /etc/alpine-release; apk --version");
    assert!(out.contains("apk-tools"), "apk runs: {out}");

    // Pulled again: from the cache, the same root.
    let again = nixvm::image::pull_image(&reference, arch, &cache.0, opts()).expect("again");
    assert_eq!(again.path, pulled.path);

    // With the network, what `apk add` installs in a persistent upper is
    // there for the next guest: a "dev image" as a layer of one's own.
    if std::env::var("NIXVM_NET").as_deref() == Ok("host") {
        let upper = TempDir::new("pull-upper");
        let root = || {
            let lower = again.open().expect("open the root");
            Box::new(Overlay::persistent(Box::new(lower), &upper.0).expect("the upper"))
        };
        // apk's exit status isn't checked: as a host user who isn't root, the
        // upper directory can't take apk's chown to root (EPERM), which apk
        // reports as an error after installing.
        let out = run(root(), "apk add --no-progress make 2>&1 | tail -n 5");
        assert!(
            out.contains("OK:") || out.contains("MiB in"),
            "apk add: {out}"
        );
        let out = run(root(), "make --version | head -n1");
        assert!(out.contains("GNU Make"), "make is still there: {out}");
    }
}

/// Real tools on file times and flags, in the root's overlay (`/root`) and
/// on tmpfs (`/tmp`), by `tests/root_images/filetools.sh`.
///
/// Needs an image to pull (`NIXVM_PULL_IMAGE`, for `NIXVM_PULL_ARCH`, as
/// [`a_pulled_image_boots`]). With that alone, the image's own busybox makes
/// the checks it can: `stat`, `ls --full-time`, `touch -d`, `cp -p`, a `tar`
/// round trip and `find -newer` in whole seconds, writes moments apart
/// stamped apart, and `chattr +i`/`+a` with `lsattr` and what an immutable
/// and an append-only file refuse. With the network too (`NIXVM_NET=host`)
/// it installs coreutils, rsync, GNU tar, findutils, make and e2fsprogs
/// first, and they do the same to the nanosecond: `rsync -a` (which then
/// finds nothing to send), a pax `tar` round trip, `find -newer` a
/// nanosecond apart, and `make` rebuilding after edits within the same
/// second.
#[cfg(feature = "images")]
#[test]
fn real_tools_keep_file_times_and_flags() {
    nixvm::env::Env::from_process().install();
    let Ok(reference) = std::env::var("NIXVM_PULL_IMAGE") else {
        eprintln!("NIXVM_PULL_IMAGE not set; skipping the file tools test");
        return;
    };
    let reference = if reference == "alpine" {
        nixvm::image::ALPINE.to_string()
    } else {
        reference
    };
    let arch = match std::env::var("NIXVM_PULL_ARCH").as_deref() {
        Ok("aarch64") => nixvm::Arch::Aarch64,
        Ok("x86_64") => nixvm::Arch::X86_64,
        _ if cfg!(target_arch = "aarch64") => nixvm::Arch::Aarch64,
        _ => nixvm::Arch::X86_64,
    };
    let online = std::env::var("NIXVM_NET").as_deref() == Ok("host");
    let cache = TempDir::new("tools-cache");
    let opts = nixvm::image::PullOptions::default();
    let pulled =
        nixvm::image::pull_image(&reference, arch, &cache.0, opts).expect("pull the image");
    let lower = pulled.open().expect("open the root");
    let root = Overlay::new(Box::new(lower), Box::new(nixvm::fs::TmpFs::new()));
    let install = if online {
        "apk add --no-progress -q coreutils rsync tar findutils make e2fsprogs-extra 2>&1 | tail -n 3"
    } else {
        "echo with busybox alone"
    };
    let script = format!(
        "{install}\ncat > /tmp/filetools.sh <<'END-OF-TOOLS'\n{}\nEND-OF-TOOLS\n\
         sh /tmp/filetools.sh /tmp /root",
        include_str!("root_images/filetools.sh")
    );
    let out = run(Box::new(root), &script);
    // Whole lines: the script's own text may be in the output too.
    let lines = |want: &str| out.lines().filter(|l| l.trim_end() == want).count();
    assert_eq!(lines("ALL OK"), 1, "{out}");
    assert!(!out.lines().any(|l| l.starts_with("FAIL ")), "{out}");
    // Both directories went through the whole list, flags included.
    let with_busybox = [
        "ok   busybox touch -d + stat",
        "ok   busybox ls --full-time",
        "ok   busybox cp -p",
        "ok   busybox tar round trip",
        "ok   busybox find -newer",
        "ok   writes moments apart have times apart",
        "ok   lsattr +i",
        "ok   immutable refuses rm",
        "ok   append-only refuses truncation",
        "ok   lsattr +dA",
    ];
    let with_the_rest = [
        "ok   touch -d + stat",
        "ok   ls --full-time",
        "ok   cp -p",
        "ok   rsync -a again sends nothing",
        "ok   tar (pax) round trip file",
        "ok   find -newer (1 ns)",
        "ok   make after 5 sub-second edits",
    ];
    let rest: &[&str] = if online { &with_the_rest } else { &[] };
    for part in with_busybox.iter().chain(rest) {
        assert_eq!(lines(part), 2, "{part}: {out}");
    }
    eprintln!(
        "file tools: {} on {arch:?}",
        if online {
            "busybox, coreutils, rsync, tar, findutils, make, e2fsprogs"
        } else {
            "busybox alone (no NIXVM_NET=host to install the others)"
        }
    );
}

/// 32-bit ARM: [`nixvm::image::ALPINE`]'s `linux/arm/v7` build, from the
/// real registry (Google's Docker Hub mirror, against Docker Hub's rate
/// limit; the digests are the same). Its programs are `EM_ARM` ELF files.
/// Booted (on rsemu's AArch32 core) by `tests/arm32.rs`.
#[cfg(feature = "images")]
#[test]
fn alpine_has_a_32_bit_arm_root() {
    nixvm::env::Env::from_process().install();
    let cache = TempDir::new("pull-arm32");
    let opts = nixvm::image::PullOptions {
        registry_base: Some("https://mirror.gcr.io".into()),
        ..nixvm::image::PullOptions::default()
    };
    let pulled = match nixvm::image::pull_image_platform(
        nixvm::image::ALPINE,
        nixvm::oci::Platform::ArmV7,
        &cache.0,
        opts,
    ) {
        Ok(p) => p,
        Err(nixvm::oci::OciError::Fetch(e)) => {
            eprintln!("no network ({e}); skipping the 32-bit ARM Alpine pull test");
            return;
        }
        Err(e) => panic!("pull Alpine's linux/arm/v7 root: {e}"),
    };
    assert_eq!(pulled.config.architecture, "arm");
    assert_eq!(pulled.config.arch(), Some(nixvm::Arch::Aarch64));
    let mut root = pulled.open().expect("open the root");
    let mut elf = [0u8; 20];
    let n = root
        .read_at("bin/busybox", 0, &mut elf)
        .expect("/bin/busybox");
    assert_eq!(n, 20);
    assert_eq!(&elf[..5], b"\x7fELF\x01", "a 32-bit ELF");
    assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 40, "EM_ARM");
    eprintln!(
        "Alpine linux/arm/v7: {} ({} bytes)",
        pulled.manifest_digest,
        std::fs::metadata(&pulled.path).map_or(0, |m| m.len())
    );
}

#[cfg(any(unix, nixvm_linux))]
#[test]
fn the_persistent_upper_outlives_the_guest() {
    nixvm::env::Env::from_process().install();
    let Ok(tar_path) = std::env::var("NIXVM_ALPINE_TAR") else {
        eprintln!("NIXVM_ALPINE_TAR not set; skipping persistent upper test");
        return;
    };
    let tar = std::fs::read(&tar_path).expect("read Alpine tar");
    let upper = TempDir::new("persistent-upper");
    let root = || {
        let lower = FsToolMount::from_tar(&tar).expect("squashfs from the tar");
        Box::new(Overlay::persistent(Box::new(lower), &upper.0).expect("the upper"))
    };

    // The first guest adds, changes and deletes, in the base image and not.
    run(
        root(),
        "echo kept > /etc/kept; echo changed >> /etc/motd; rm /etc/issue; \
         mkdir -p /opt/tool/bin; echo '#!/bin/sh' > /opt/tool/bin/t; chmod 755 /opt/tool/bin/t; \
         rm -r /media; mkdir /media; touch /media/fresh; mv /mnt /mnt2",
    );
    assert!(upper.0.join("etc/kept").is_file());
    assert!(
        upper.0.join("etc/.wh.issue").is_file(),
        "a whiteout on the host"
    );

    // The next guest, over a fresh copy of the image, sees all of it.
    let out = run(
        root(),
        "cat /etc/kept; tail -n1 /etc/motd; ls /etc/issue; ls -l /opt/tool/bin/t; \
         echo media:$(ls /media); ls -d /mnt; ls -d /mnt2 && echo mnt2-there",
    );
    assert!(out.contains("kept"), "{out}");
    assert!(out.contains("changed"), "{out}");
    assert!(out.contains("/etc/issue: No such file"), "{out}");
    assert!(out.contains("-rwxr-xr-x"), "{out}");
    assert!(out.contains("media:fresh\n"), "only the new /media: {out}");
    assert!(out.contains("/mnt: No such file"), "{out}");
    assert!(out.contains("mnt2-there"), "{out}");

    // And it can undo what the first one did.
    run(root(), "rm /etc/kept; rm -r /opt; mkdir /mnt");
    let out = run(root(), "ls /etc/kept; ls /opt; echo mnt:$(ls /mnt | wc -l)");
    assert!(out.contains("/etc/kept: No such file"), "{out}");
    assert!(out.contains("/opt: No such file"), "{out}");
    assert!(out.contains("mnt:0"), "{out}");
}
