//! Writable ext4 on snapshottable qcow2, without external image tools.
#![cfg(all(feature = "fstool", not(target_arch = "wasm32")))]

use std::path::PathBuf;

use fstool::{Image, block::Qcow2Backend};
use nixvm::fs::{FsToolMount, MountFs};

struct Temp(PathBuf);
impl Temp {
    fn new(test: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("nixvm-qcow2-{test}-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        Self(dir.canonicalize().unwrap())
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn grows_and_reopens_with_metadata_and_a_hard_limit() {
    let dir = Temp::new("grow");
    let path = dir.0.join("data.qcow2");
    let mut fs = FsToolMount::open_qcow2(&path, Some(8 << 20)).unwrap();
    let (_, before, _) = fs.qcow2_info().unwrap();
    assert_eq!(fs.fs_type(), "ext4");
    #[cfg(unix)]
    assert!(FsToolMount::open_qcow2(&path, None).is_err(), "two writers");
    fs.create("blob", 0o600).unwrap();
    fs.set_owner("blob", Some(43), Some(71)).unwrap();
    fs.set_mode("blob", 0o701).unwrap();
    fs.link("blob", "copy").unwrap();
    let data = vec![0x41; 4 << 20];
    assert_eq!(fs.write_at("blob", 0, &data).unwrap(), data.len());
    let (_, after, cap) = fs.qcow2_info().unwrap();
    assert!(after >= data.len() as u64 && after > before);
    assert_eq!(cap, Some(8 << 20));
    let n = fs.write_at("blob", data.len() as u64, &data).unwrap();
    assert!(n < data.len());
    let err = fs
        .write_at("blob", (data.len() + n) as u64, b"more")
        .unwrap_err();
    assert_eq!(err.raw_os_error(), Some(28), "{err}");
    assert!(fs.qcow2_info().unwrap().1 <= 8 << 20);
    fs.close().unwrap();
    assert!(!dir.0.join("data.qcow2.journal").exists());
    assert!(FsToolMount::open_qcow2(&path, Some(1 << 20)).is_err());
    let mut reopened = FsToolMount::open_qcow2(&path, Some(12 << 20)).unwrap();
    let attrs = reopened.stat("copy").unwrap();
    assert_eq!(
        (attrs.uid, attrs.gid, attrs.mode & 0o7777, attrs.nlink),
        (43, 71, 0o701, 2)
    );
    assert_eq!(attrs.size, (data.len() + n) as u64);
    reopened.write_at("blob", attrs.size, b"more").unwrap();
    reopened.close().unwrap();
    assert!(
        Image::open_read_only(&path)
            .unwrap()
            .read("/copy")
            .unwrap()
            .ends_with(b"more")
    );
}

#[test]
fn checkpoint_preserves_the_active_name_and_divergent_branches() {
    let dir = Temp::new("split");
    let path = dir.0.join("live.qcow2");
    let mut fs = FsToolMount::open_qcow2(&path, None).unwrap();
    fs.create("file", 0o644).unwrap();
    fs.write_at("file", 0, b"alpha").unwrap();
    let parent = fs.snapshot_qcow2().unwrap();
    assert_eq!(
        Qcow2Backend::backing_chain(&path).unwrap(),
        vec![parent.clone()]
    );
    assert!(FsToolMount::open_qcow2(&parent, None).is_err());
    fs.write_at("file", 0, b"bravo").unwrap();
    let second = fs.snapshot_qcow2().unwrap();
    fs.write_at("file", 0, b"delta").unwrap();
    let branch = dir.0.join("retry.qcow2");
    let mut retry = FsToolMount::branch_qcow2(&parent, &branch, None).unwrap();
    retry.write_at("file", 0, b"gamma").unwrap();
    retry.close().unwrap();
    fs.close().unwrap();
    for (path, data) in [
        (&parent, b"alpha"),
        (&second, b"bravo"),
        (&path, b"delta"),
        (&branch, b"gamma"),
    ] {
        assert_eq!(
            Image::open_read_only(path).unwrap().read("/file").unwrap(),
            data
        );
    }
    assert!(FsToolMount::branch_qcow2(&parent, &branch, None).is_err());
}

#[test]
fn quota_and_duplicate_names_fail_without_overwriting() {
    let dir = Temp::new("quota");
    let path = dir.0.join("disk.qcow2");
    let mut fs = FsToolMount::open_qcow2(&path, None).unwrap();
    fs.create("keep", 0o755).unwrap();
    fs.write_at("keep", 0, b"kept").unwrap();
    assert_eq!(
        fs.create("keep", 0o600).unwrap_err().raw_os_error(),
        Some(17)
    );
    assert_eq!(
        fs.mkdir("keep", 0o600).unwrap_err().raw_os_error(),
        Some(17)
    );
    fs.attach_disk_quota(&nixvm::limits::Quota::new(0));
    assert_eq!(
        fs.write_at("keep", 4, b"lost").unwrap_err().raw_os_error(),
        Some(28)
    );
    fs.close().unwrap();
    assert_eq!(
        Image::open_read_only(path).unwrap().read("/keep").unwrap(),
        b"kept"
    );
}

#[test]
fn invalid_disk_is_never_reformatted() {
    let dir = Temp::new("invalid");
    let path = dir.0.join("existing.qcow2");
    std::fs::write(&path, b"do not truncate").unwrap();
    assert!(FsToolMount::open_qcow2(&path, None).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"do not truncate");
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cli"))]
#[test]
fn live_control_and_vm_restore_branch_both_an_overlay_and_a_disk() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Command, Stdio};

    const NIXVM: &str = env!("CARGO_BIN_EXE_nixvm");
    let dir = Temp::new("vm");
    let root = dir.0.join("root");
    std::fs::create_dir(&root).unwrap();
    if !Command::new("gcc")
        .args(["-static", "-O1", "tests/guest/qcow2.c", "-o"])
        .arg(root.join("test"))
        .status()
        .is_ok_and(|s| s.success())
    {
        eprintln!("skipping: need a static guest compiler");
        return;
    }
    let sock = dir.0.join("control");
    let path = dir.0.join("data.qcow2");
    let upper = dir.0.join("upper.qcow2");
    let snapshot = dir.0.join("vm.nxs");
    let mut run = Command::new(NIXVM)
        .args(["run", "--mem", "256M", "--root"])
        .arg(&root)
        .arg("--overlay-qcow2")
        .arg(format!("{}:16M", upper.display()))
        .arg("--qcow2")
        .arg(format!("{}:/data:16M", path.display()))
        .arg("--control")
        .arg(&sock)
        .args(["--", "/test"])
        .env("NIXVM_CPU", "baseline")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(run.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert_eq!(line, "ready\n", "guest status {:?}", run.try_wait());
    let control = |args: &[&str]| {
        let out = Command::new(NIXVM)
            .args(["ctl", "--control"])
            .arg(&sock)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    control(&["pause"]);
    let disks = control(&["disks"]);
    assert!(
        disks.contains("data.qcow2") && disks.contains("upper.qcow2"),
        "{disks}"
    );
    let frozen = control(&["disk-snapshot", "/data"]);
    assert_eq!(
        Image::open_read_only(frozen.trim())
            .unwrap()
            .read("/value")
            .unwrap(),
        b"a"
    );
    assert!(
        Command::new(NIXVM)
            .args(["snapshot", "take", "--image-digests", "--control"])
            .arg(&sock)
            .arg(&snapshot)
            .status()
            .unwrap()
            .success()
    );
    control(&["resume"]);
    run.stdin.take().unwrap().write_all(b"b").unwrap();
    assert!(run.wait().unwrap().success());
    for byte in *b"cd" {
        let mut restored = Command::new(NIXVM)
            .args(["restore", "--verify"])
            .arg(&snapshot)
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        restored.stdin.take().unwrap().write_all(&[byte]).unwrap();
        assert!(restored.wait().unwrap().success());
    }
    for live in [&path, &upper] {
        assert_eq!(
            Image::open_read_only(live).unwrap().read("/value").unwrap(),
            b"b"
        );
    }
    let mut values = Vec::new();
    for entry in std::fs::read_dir(&dir.0).unwrap().flatten() {
        if entry
            .file_name()
            .to_string_lossy()
            .starts_with("nixvm-restore-")
        {
            values.push(
                Image::open_read_only(entry.path())
                    .unwrap()
                    .read("/value")
                    .unwrap()[0],
            );
        }
    }
    values.sort_unstable();
    assert_eq!(values, b"ccdd");

    // Failure even at the very end must release both provisional disks.
    let truncated = dir.0.join("truncated.nxs");
    let mut stream = std::fs::read(&snapshot).unwrap();
    stream.pop();
    std::fs::write(&truncated, &stream).unwrap();
    assert!(
        !Command::new(NIXVM)
            .arg("restore")
            .arg(&truncated)
            .output()
            .unwrap()
            .status
            .success()
    );

    // The first disk-only checkpoint is an ancestor of the second.
    // A missing ancestor must refuse restore even if the leaf is intact.
    std::fs::rename(frozen.trim(), dir.0.join("missing.qcow2")).unwrap();
    let out = Command::new(NIXVM)
        .arg("restore")
        .arg(&snapshot)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("qcow2"));
    let kept = std::fs::read_dir(&dir.0)
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("nixvm-restore-")
        })
        .count();
    assert_eq!(kept, 4, "a failed restore left new volume files behind");

    // A populated ext4 volume can boot without a separate host root.
    let boot = dir.0.join("boot.qcow2");
    let mut disk = FsToolMount::open_qcow2(&boot, Some(16 << 20)).unwrap();
    disk.create("test", 0o755).unwrap();
    let guest = std::fs::read(root.join("test")).unwrap();
    assert_eq!(disk.write_at("test", 0, &guest).unwrap(), guest.len());
    disk.mkdir("data", 0o755).unwrap();
    disk.close().unwrap();
    let mut child = Command::new(NIXVM)
        .args(["run", "--mem", "256M", "--root-qcow2"])
        .arg(format!("{}:16M", boot.display()))
        .args(["--", "/test"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"z").unwrap();
    assert!(child.wait().unwrap().success());
    assert_eq!(
        Image::open_read_only(boot)
            .unwrap()
            .read("/data/value")
            .unwrap(),
        b"z"
    );
}
