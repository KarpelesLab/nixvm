//! The host's own `/pkg/main`: on a host running the apkg daemon, its FUSE
//! mount (`fuse.apkg`) already serves the AzusaOS packages — verified,
//! decompressed, in the host's page cache. A guest of the host's own
//! architecture then gets that mount, read-only, at its `/pkg/main` (through
//! a [`Passthrough`]) instead of nixvm opening the package index and serving
//! the packages itself ([`ApkgFs`](crate::fs::ApkgFs)).
//!
//! What the guest sees is the same: the packages, read-only, and nothing else
//! of the host's. The passthrough walks every path a component at a time
//! from the mount, so no symlink in it reaches past it.
//!
//! Its files never change while mounted: a package's directory is named by
//! its full version, and the daemon serves only signed, hash-verified
//! package images under it; the inode numbers it hands out name one
//! package's file each for as long as the mount lives (they're allocated
//! per package, never reused). So they're marked unchanging
//! ([`Passthrough::unchanging`]) for the page cache, which keeps their pages
//! across processes as it does [`ApkgFs`](crate::fs::ApkgFs)'s, and the
//! passthrough remembers what each name led to rather than walking it again
//! (a walk is a system call per component). Only package directories and
//! what's inside them are: the top-level names that do change — the
//! unversioned links (repointed when a new version is installed),
//! `ld.so.cache` (rebuilt with the index), a package not installed yet —
//! are not, and the page cache refuses a file's contents when the name was
//! repointed between its `stat` and its open
//! ([`PageSource::inode`](crate::fs::PageSource::inode)). A name through an
//! unversioned link keeps leading where it first did for the rest of the
//! run, as it does with the index (opened once per run).
//!
//! The daemon dying mid-run makes the guest's next reads of what it hasn't
//! read yet fail (`ENOTCONN`, or `SIGBUS` on a mapping's page); a wedged
//! daemon blocks the guest thread reading it, as it would any host process.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::Arch;
use crate::fs::{NodeKind, Passthrough};

/// Where the apkg daemon mounts the packages on the host.
pub const HOST_PKG_MAIN: &str = "/pkg/main";

/// The filesystem type of the apkg daemon's mount, as `mountinfo` names it.
const FSTYPE: &str = "fuse.apkg";

/// Whether to use the host's own `/pkg/main` ([`OpenOptions::host_pkg`]).
///
/// [`OpenOptions::host_pkg`]: super::OpenOptions::host_pkg
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HostPkg {
    /// When the host has one (an apkg daemon's mount) and the guest is of
    /// the host's architecture; otherwise, or if it lacks something the
    /// root needs, the package index as usual.
    #[default]
    Auto,
    /// Never: always the package index.
    Off,
    /// Always for a guest of the host's architecture: a host without a
    /// usable one is an error rather than the package index.
    On,
}

impl HostPkg {
    /// What `NIXVM_HOST_PKG` asks for: `0` (or `off`, `no`, `false`)
    /// [`Off`](Self::Off), `1` (`on`, `yes`, `true`) [`On`](Self::On),
    /// anything else or unset [`Auto`](Self::Auto).
    #[must_use]
    pub fn from_env() -> Self {
        Self::parse(crate::env::var("NIXVM_HOST_PKG").as_deref())
    }

    fn parse(v: Option<&str>) -> Self {
        match v.map(str::to_ascii_lowercase).as_deref() {
            Some("0" | "off" | "no" | "false") => Self::Off,
            Some("1" | "on" | "yes" | "true") => Self::On,
            _ => Self::Auto,
        }
    }
}

/// The host's apkg mount, if it has one and it can serve `arch`'s guest:
/// a `fuse.apkg` mount at [`HOST_PKG_MAIN`] (the last one there, as it
/// shadows any earlier), `arch` the host's own.
#[must_use]
pub fn detect(arch: Arch) -> Option<PathBuf> {
    if Arch::host_native() != Some(arch) {
        return None;
    }
    let info = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    apkg_mount_in(&info).then(|| PathBuf::from(HOST_PKG_MAIN))
}

/// Whether `mountinfo` has an apkg daemon's mount at [`HOST_PKG_MAIN`].
fn apkg_mount_in(mountinfo: &str) -> bool {
    mountinfo
        .lines()
        .filter_map(mount_of)
        .rfind(|(point, _)| point == HOST_PKG_MAIN)
        .is_some_and(|(_, fstype)| fstype == FSTYPE)
}

/// A `mountinfo` line's mount point (unescaped) and filesystem type.
fn mount_of(line: &str) -> Option<(String, &str)> {
    // id parent major:minor root point options [optional...] - type source super
    let (head, tail) = line.split_once(" - ")?;
    let point = head.split(' ').nth(4)?;
    let fstype = tail.split(' ').next()?;
    Some((unescape(point), fstype))
}

/// `mountinfo`'s octal escapes (`\040` for a space, ...) undone.
fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\'
            && let Some(d) = b.get(i + 1..i + 4)
            && d.iter().all(|c| (b'0'..=b'7').contains(c))
        {
            out.push((d[0] - b'0') * 64 + (d[1] - b'0') * 8 + (d[2] - b'0'));
            i += 4;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// How long [`Azusa::host_at`](super::Azusa::host_at) waits for the host's
/// mount to answer before nixvm gives up on it: a daemon that died leaves its
/// mount failing every access (`ENOTCONN`), but one that's wedged leaves it
/// hanging.
pub const PROBE_TIMEOUT: Duration = Duration::from_millis(500);

/// `f`'s answer, if it comes within `limit`: `f` runs on a thread of its
/// own, left behind (blocked in the host kernel on a wedged FUSE daemon) if
/// it doesn't.
///
/// # Errors
/// `f`'s, or `TimedOut`.
pub(crate) fn within<T: Send + 'static>(
    limit: Duration,
    f: impl FnOnce() -> std::io::Result<T> + Send + 'static,
) -> std::io::Result<T> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("nixvm-host-pkg-probe".into())
        .spawn(move || {
            let _ = tx.send(f());
        })?;
    rx.recv_timeout(limit).unwrap_or_else(|_| {
        Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            format!("no answer within {limit:?}"),
        ))
    })
}

/// The full (versioned) name the host's `dir` gives package `name`: what
/// its link points at, one name in `dir`.
///
/// # Errors
/// Not there, not a link, or a link out of `dir`'s top level.
pub(crate) fn full_name(dir: &Path, name: &str) -> std::io::Result<String> {
    let target = std::fs::read_link(dir.join(name))?;
    let target = target
        .to_str()
        .filter(|t| !t.is_empty() && !t.contains('/') && *t != "." && *t != "..")
        .ok_or_else(|| {
            std::io::Error::other(format!(
                "{}/{name}: links to {}, not a package",
                dir.display(),
                target.display()
            ))
        })?;
    Ok(target.to_string())
}

/// `dir` as the guest's `/pkg/main`: read-only, and the files inside its
/// package directories unchanging (see the [module docs](self)).
pub(crate) fn mount(dir: &Path) -> Passthrough {
    Passthrough::read_only(dir).unchanging(unchanging)
}

/// What of the host's `/pkg/main` never changes: everything inside a
/// package's directory, and those directories (the full, versioned names);
/// not its other top-level names — the unversioned links, `ld.so.cache` —
/// nor what isn't there at the top (a package not installed yet).
fn unchanging(path: &[String], kind: Option<NodeKind>) -> bool {
    path.len() >= 2 || (path.len() == 1 && kind == Some(NodeKind::Dir))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mountinfo_lines_parse() {
        let l = "43 30 0:39 / /pkg/main ro,nosuid,nodev,noatime - fuse.apkg apkg ro,user_id=0";
        assert_eq!(mount_of(l), Some(("/pkg/main".into(), "fuse.apkg")));
        let l = "50 30 0:40 / /mnt/a\\040b rw shared:5 - tmpfs tmpfs rw";
        assert_eq!(mount_of(l), Some(("/mnt/a b".into(), "tmpfs")));
        assert_eq!(mount_of("garbage"), None);

        let apkg = "43 30 0:39 / /pkg/main ro - fuse.apkg apkg ro\n";
        let over = "44 43 0:40 / /pkg/main rw - tmpfs tmpfs rw\n";
        assert!(apkg_mount_in(apkg));
        assert!(!apkg_mount_in(&format!("{apkg}{over}")), "shadowed");
        assert!(!apkg_mount_in(over));
        assert!(!apkg_mount_in(
            "43 30 0:39 / /pkg/main/x ro - fuse.apkg apkg ro\n"
        ));
    }

    #[test]
    fn the_env_switch_parses() {
        assert_eq!(HostPkg::parse(None), HostPkg::Auto);
        assert_eq!(HostPkg::parse(Some("")), HostPkg::Auto);
        assert_eq!(HostPkg::parse(Some("auto")), HostPkg::Auto);
        for v in ["0", "off", "No", "false"] {
            assert_eq!(HostPkg::parse(Some(v)), HostPkg::Off, "{v}");
        }
        for v in ["1", "on", "YES", "true"] {
            assert_eq!(HostPkg::parse(Some(v)), HostPkg::On, "{v}");
        }
    }

    #[test]
    fn another_architecture_never_uses_the_host_mount() {
        let other = match Arch::host_native() {
            Some(Arch::X86_64) => Arch::Aarch64,
            _ => Arch::X86_64,
        };
        assert_eq!(detect(other), None);
    }

    #[test]
    fn a_mount_that_does_not_answer_is_given_up_on() {
        let slow = within(Duration::from_millis(20), || {
            std::thread::sleep(Duration::from_secs(5));
            Ok(())
        });
        assert_eq!(slow.unwrap_err().kind(), std::io::ErrorKind::TimedOut);
        assert_eq!(within(Duration::from_secs(5), || Ok(7)).unwrap(), 7);
        let enotconn = within(Duration::from_secs(5), || {
            Err::<(), _>(std::io::Error::from_raw_os_error(107))
        });
        assert_eq!(enotconn.unwrap_err().raw_os_error(), Some(107));
    }

    #[test]
    fn only_files_inside_a_package_are_unchanging() {
        let tmp = std::env::temp_dir().join(format!("nixvm-hostpkg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("p.core.1.0.linux.amd64/bin")).unwrap();
        std::fs::write(tmp.join("p.core.1.0.linux.amd64/bin/x"), b"hello").unwrap();
        std::fs::write(tmp.join("ld.so.cache"), b"cache").unwrap();
        std::os::unix::fs::symlink("p.core.1.0.linux.amd64", tmp.join("p.core.linux.amd64"))
            .unwrap();
        std::os::unix::fs::symlink("/etc", tmp.join("out")).unwrap();
        assert_eq!(
            full_name(&tmp, "p.core.linux.amd64").unwrap(),
            "p.core.1.0.linux.amd64"
        );
        assert!(
            full_name(&tmp, "out").is_err(),
            "a link out isn't a package"
        );
        assert!(full_name(&tmp, "ld.so.cache").is_err());

        let mut fs = mount(&tmp);
        use crate::fs::MountFs;
        assert!(fs.read_only());
        assert!(fs.page_source("ld.so.cache").is_none());
        for p in ["p.core.1.0.linux.amd64/bin/x", "p.core.linux.amd64/bin/x"] {
            let src = fs.page_source(p).expect(p);
            let mut buf = [0; 16];
            assert_eq!(src.read_at(1, &mut buf).unwrap(), 4);
            assert_eq!(&buf[..4], b"ello");
            assert_eq!(src.inode(), Some(fs.stat(p).unwrap().inode));
        }
        assert!(fs.page_source("p.core.1.0.linux.amd64/bin").is_none());
        assert!(fs.write_at("ld.so.cache", 0, b"x").is_err());

        // What's inside a package, the package's directory, and nothing
        // inside a package are remembered; the top-level names that change
        // are not.
        assert!(fs.stat("p.core.linux.amd64/bin/nope").is_none());
        assert!(fs.stat("p.core.1.0.linux.amd64").is_some());
        assert!(fs.stat("ld.so.cache").is_some());
        assert!(fs.stat("q.core.linux.amd64").is_none());
        assert_eq!(
            fs.readlink("p.core.linux.amd64").unwrap(),
            "p.core.1.0.linux.amd64"
        );
        std::fs::write(tmp.join("p.core.1.0.linux.amd64/bin/nope"), b"").unwrap();
        std::fs::create_dir(tmp.join("p.core.2.0.linux.amd64")).unwrap();
        std::fs::remove_file(tmp.join("p.core.linux.amd64")).unwrap();
        std::os::unix::fs::symlink("p.core.2.0.linux.amd64", tmp.join("p.core.linux.amd64"))
            .unwrap();
        std::fs::write(tmp.join("ld.so.cache"), b"rebuilt").unwrap();
        std::fs::write(tmp.join("q.core.linux.amd64"), b"").unwrap();
        assert!(
            fs.stat("p.core.linux.amd64/bin/nope").is_none(),
            "remembered"
        );
        assert_eq!(fs.stat("ld.so.cache").unwrap().size, 7, "looked up again");
        assert!(fs.stat("q.core.linux.amd64").is_some(), "looked up again");
        assert_eq!(
            fs.readlink("p.core.linux.amd64").unwrap(),
            "p.core.2.0.linux.amd64",
            "a top-level link is read again"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
