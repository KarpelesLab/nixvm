//! Why an x86-64 guest would (not) run on KVM: what `/dev/kvm` says when
//! opened. [`select`](super::select) falls back to the interpreter quietly
//! whatever the reason; this is for saying why (`NIXVM_TIMING`, the `nixvm`
//! CLI's warning), so an inaccessible `/dev/kvm` — a user not in the `kvm`
//! group, 10–30× slower runs — doesn't go unnoticed.

use std::fmt;
use std::path::Path;

/// What opening `/dev/kvm` for reading and writing gave.
#[derive(Debug)]
pub enum KvmStatus {
    /// It opens: KVM is used (unless making a VM fails all the same).
    Usable,
    /// There is no `/dev/kvm` (a container, a VM without nested
    /// virtualization): the interpreter is expected.
    Missing,
    /// It's there but can't be opened — typically `EACCES`, a user not in
    /// the `kvm` group.
    Inaccessible(std::io::Error),
    /// Not a host KVM serves: not Linux on x86-64.
    Unsupported,
}

impl KvmStatus {
    /// Whether `/dev/kvm` exists but this process can't open it: the case
    /// worth telling the user about.
    #[must_use]
    pub fn is_inaccessible(&self) -> bool {
        matches!(self, Self::Inaccessible(_))
    }
}

impl fmt::Display for KvmStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usable => f.write_str("/dev/kvm usable"),
            Self::Missing => f.write_str("no /dev/kvm"),
            Self::Inaccessible(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                f.write_str("/dev/kvm: permission denied")
            }
            Self::Inaccessible(e) => write!(f, "/dev/kvm: {e}"),
            Self::Unsupported => f.write_str("not a Linux/x86-64 host"),
        }
    }
}

/// [`KvmStatus`] of this host's `/dev/kvm`.
#[must_use]
pub fn kvm_status() -> KvmStatus {
    if cfg!(all(nixvm_linux, target_arch = "x86_64")) {
        kvm_status_at(Path::new("/dev/kvm"))
    } else {
        KvmStatus::Unsupported
    }
}

/// [`kvm_status`] for a device at `path` (tests stand another file in).
#[must_use]
pub fn kvm_status_at(path: &Path) -> KvmStatus {
    match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
    {
        Ok(_) => KvmStatus::Usable,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => KvmStatus::Missing,
        Err(e) => KvmStatus::Inaccessible(e),
    }
}

#[cfg(all(test, any(unix, nixvm_linux), not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn an_unopenable_device_is_inaccessible() {
        let dir = std::env::temp_dir().join(format!("nixvm-kvmstatus-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dev = dir.join("kvm");
        std::fs::write(&dev, b"").unwrap();
        assert!(matches!(kvm_status_at(&dev), KvmStatus::Usable));
        std::fs::set_permissions(&dev, std::fs::Permissions::from_mode(0o000)).unwrap();
        let s = kvm_status_at(&dev);
        // root opens anything: then there's nothing to see here.
        if !matches!(s, KvmStatus::Usable) {
            assert!(s.is_inaccessible(), "{s:?}");
            assert_eq!(s.to_string(), "/dev/kvm: permission denied");
        }
        assert!(matches!(
            kvm_status_at(&dir.join("missing")),
            KvmStatus::Missing
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
