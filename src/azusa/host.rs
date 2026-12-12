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
//! Its paths never change while mounted: a package's directory is named by
//! its full version, and the daemon serves only signed, hash-verified
//! package images under it; the inode numbers it hands out name one
//! package's file each for as long as the mount lives (they're allocated
//! per package, never reused). Only the names directly in it change — the
//! unversioned links (repointed when a new version is installed),
//! `ld.so.cache` (rebuilt with the index), a package installed — and each
//! such update is atomic (a name is replaced, never rewritten in place). So
//! the whole mount is marked unchanging ([`Passthrough::unchanging`]), the
//! top-level names as they were first found: a run sees one consistent
//! snapshot of them, as it does with the index (opened once per run). The
//! page cache then keeps the files' pages across processes as it does
//! [`ApkgFs`](crate::fs::ApkgFs)'s, and the passthrough remembers what each
//! name led to — and keeps the directories it walks open — rather than
//! walking it again from the mount (a system call per component, each a
//! round trip to the daemon). The page cache still refuses a file's
//! contents when its name was repointed between its `stat` and its open
//! ([`PageSource::inode`](crate::fs::PageSource::inode)), so a link
//! repointed between the two can't mix one version's pages with another's.
//!
//! apkg's queries (`apkg-ctl`, the ioctl protocol of the `apkg` crate's
//! `docs/ioctl.md`) on the guest's `/pkg/main` are the daemon's to answer:
//! those requests alone — type `'a'`, read and write, numbers 1 to 4, a
//! buffer of 64 to 16383 bytes — are sent on the host node the guest's
//! descriptor names, with a copy of the guest's buffer, never anything else
//! of the guest's; any other ioctl stays the guest kernel's (`ENOTTY`). A
//! daemon that doesn't know them (an older one) answers `ENOTTY`, as does
//! an overlay over its mount, so then they are retried on `/pkg/.main-ro`,
//! the package tree under such an overlay, as the protocol says to.
//!
//! The daemon dying mid-run makes the guest's next reads of what it hasn't
//! read yet fail (`ENOTCONN`, or `SIGBUS` on a mapping's page); a wedged
//! daemon blocks the guest thread reading it, as it would any host process.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::Arch;
use crate::fs::{IoctlHandler, NodeKind, Passthrough};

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

/// `dir` as the guest's `/pkg/main`: read-only, and all of it unchanging
/// (see the [module docs](self)).
pub(crate) fn mount(dir: &Path) -> Passthrough {
    Passthrough::read_only(dir)
        .unchanging(unchanging)
        .ioctls(queries)
}

const ENOTTY: i32 = 25;

/// apkg's queries on `node`, a host node of the mount at `root`
/// ([`Passthrough::ioctls`]): see the [module docs](self).
fn queries(node: Option<std::fs::File>, root: &Path) -> Arc<dyn IoctlHandler> {
    // `<base>/.<db>-ro`, the package tree under an overlay at `<base>/<db>`.
    let ro = root
        .parent()
        .zip(root.file_name())
        .map(|(base, db)| base.join(format!(".{}-ro", db.to_string_lossy())));
    Arc::new(Queries { node, ro })
}

/// Whether `cmd`, with a buffer of `len` bytes, is one of apkg's queries:
/// `_IOWR('a', nr, char[size])`, `nr` from 1 to 4, `size` from 64 to 16383,
/// the buffer that size. Nothing else goes to the host.
fn is_query(cmd: u32, len: usize) -> bool {
    let size = ((cmd >> 16) & 0x3fff) as usize;
    cmd >> 30 == 3
        && (cmd >> 8) & 0xff == u32::from(b'a')
        && (1..=4).contains(&(cmd & 0xff))
        && (64..=apkg::provides::MAX_BUF).contains(&size)
        && len == size
}

/// [`queries`]' handler.
#[derive(Debug)]
struct Queries {
    /// The guest's node on the host, open.
    node: Option<std::fs::File>,
    /// Where to retry what the mount answers `ENOTTY`.
    ro: Option<PathBuf>,
}

impl IoctlHandler for Queries {
    fn ioctl(&self, cmd: u32, input: &[u8]) -> Result<Vec<u8>, i32> {
        if !is_query(cmd, input.len()) {
            return Err(ENOTTY);
        }
        let mut buf = input.to_vec();
        match self
            .node
            .as_ref()
            .map_or(Err(ENOTTY), |f| forward(f, cmd, &mut buf))
        {
            Err(ENOTTY) => {}
            r => return r.map(|()| buf),
        }
        let ro = self.ro.as_ref().ok_or(ENOTTY)?;
        let dir = std::fs::File::open(ro).map_err(|_| ENOTTY)?;
        buf.copy_from_slice(input);
        forward(&dir, cmd, &mut buf).map(|()| buf)
    }
}

/// `ioctl(file, cmd, buf)` on the host, `buf` the request's whole buffer.
#[cfg(any(target_os = "linux", nixvm_linux))]
fn forward(file: &std::fs::File, cmd: u32, buf: &mut [u8]) -> Result<(), i32> {
    use std::os::fd::AsRawFd;
    debug_assert_eq!(buf.len(), ((cmd >> 16) & 0x3fff) as usize);
    // SAFETY: `file` is open for the call.
    let fd = unsafe { oscall::BorrowedHandle::borrow_raw(file.as_raw_fd()) };
    // SAFETY: the request reads and writes exactly its size's bytes, which
    // is `buf`'s length (checked by `is_query`).
    unsafe { oscall::io::unix::ioctl(fd, cmd.into(), buf.as_mut_ptr().cast()) }
        .map(drop)
        .map_err(|e| std::io::Error::from(e).raw_os_error().unwrap_or(5))
}

/// No apkg daemon to ask off Linux.
#[cfg(not(any(target_os = "linux", nixvm_linux)))]
fn forward(_file: &std::fs::File, _cmd: u32, _buf: &mut [u8]) -> Result<(), i32> {
    Err(ENOTTY)
}

/// What of the host's `/pkg/main` is taken as never changing while
/// mounted: all of it — the mount itself, every package's directory and
/// what's in it, and the top-level names that do change (the unversioned
/// links, `ld.so.cache`, a package not installed yet), as they were first
/// found, since each of their updates is atomic.
fn unchanging(_path: &[String], _kind: Option<NodeKind>) -> bool {
    true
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
    fn only_apkg_queries_go_to_the_host() {
        let q = |nr: u32, size: u32| (3 << 30) | (size << 16) | (u32::from(b'a') << 8) | nr;
        for nr in 1..=4 {
            assert!(is_query(q(nr, 64), 64));
            assert!(is_query(q(nr, 16383), 16383));
        }
        assert!(!is_query(q(0, 64), 64));
        assert!(!is_query(q(5, 64), 64));
        assert!(!is_query(q(1, 63), 63), "too small");
        assert!(!is_query(q(1, 64), 32), "not the buffer's size");
        assert!(!is_query(q(1, 64) & !(1 << 31), 64), "write only");
        assert!(!is_query(q(1, 64) & !(1 << 30), 64), "read only");
        assert!(!is_query(q(1, 64) & !0xff00 | 0x5400, 64), "another type");
        assert!(!is_query(0x5413, 0), "TIOCGWINSZ");

        // Refused before anything is sent: no node, no overlay tree.
        let h = queries(None, Path::new("/nonexistent-nixvm/pkg/main"));
        assert_eq!(h.ioctl(0x5413, &[]), Err(ENOTTY));
        assert_eq!(h.ioctl(q(1, 64), &[0; 64]), Err(ENOTTY));
        // A host file that isn't the daemon's knows no query either.
        let me = std::fs::File::open(std::env::current_exe().unwrap()).ok();
        let h = queries(me, Path::new("/nonexistent-nixvm/pkg/main"));
        assert_eq!(h.ioctl(q(1, 64), &[0; 64]), Err(ENOTTY));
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
    fn the_whole_mount_is_one_snapshot() {
        let tmp = std::env::temp_dir().join(format!("nixvm-hostpkg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("p.core.1.0.linux.amd64/bin")).unwrap();
        std::fs::write(tmp.join("p.core.1.0.linux.amd64/bin/x"), b"hello").unwrap();
        std::fs::write(tmp.join("p.core.1.0.linux.amd64/bin/y"), b"one").unwrap();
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
        assert!(fs.page_source("ld.so.cache").is_some(), "unchanging too");
        for p in ["p.core.1.0.linux.amd64/bin/x", "p.core.linux.amd64/bin/x"] {
            let src = fs.page_source(p).expect(p);
            let mut buf = [0; 16];
            assert_eq!(src.read_at(1, &mut buf).unwrap(), 4);
            assert_eq!(&buf[..4], b"ello");
            assert_eq!(src.inode(), Some(fs.stat(p).unwrap().inode));
        }
        assert!(fs.page_source("p.core.1.0.linux.amd64/bin").is_none());
        assert!(fs.write_at("ld.so.cache", 0, b"x").is_err());

        // Everything is remembered as first found, the top-level names
        // that change included: one snapshot for the run.
        assert!(fs.stat("p.core.linux.amd64/bin/nope").is_none());
        assert!(fs.stat("p.core.1.0.linux.amd64").is_some());
        assert_eq!(fs.stat("ld.so.cache").unwrap().size, 5);
        assert!(fs.stat("q.core.linux.amd64").is_none());
        assert_eq!(
            fs.readlink("p.core.linux.amd64").unwrap(),
            "p.core.1.0.linux.amd64"
        );
        std::fs::write(tmp.join("p.core.1.0.linux.amd64/bin/nope"), b"").unwrap();
        std::fs::create_dir(tmp.join("p.core.2.0.linux.amd64")).unwrap();
        std::fs::create_dir(tmp.join("p.core.2.0.linux.amd64/bin")).unwrap();
        std::fs::write(tmp.join("p.core.2.0.linux.amd64/bin/y"), b"two").unwrap();
        std::fs::remove_file(tmp.join("p.core.linux.amd64")).unwrap();
        std::os::unix::fs::symlink("p.core.2.0.linux.amd64", tmp.join("p.core.linux.amd64"))
            .unwrap();
        std::fs::write(tmp.join("ld.so.cache.new"), b"rebuilt").unwrap();
        std::fs::rename(tmp.join("ld.so.cache.new"), tmp.join("ld.so.cache")).unwrap();
        std::fs::write(tmp.join("q.core.linux.amd64"), b"").unwrap();
        assert!(fs.stat("p.core.linux.amd64/bin/nope").is_none());
        assert_eq!(fs.stat("ld.so.cache").unwrap().size, 5, "as first found");
        assert!(fs.stat("q.core.linux.amd64").is_none(), "as first found");
        assert_eq!(
            fs.readlink("p.core.linux.amd64").unwrap(),
            "p.core.1.0.linux.amd64",
            "as first found"
        );
        // A walk through the link still leads where it first did.
        let mut buf = [0; 8];
        let n = fs.read_at("p.core.linux.amd64/bin/y", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"one");
        // A fresh mount sees the new snapshot.
        let mut fresh = mount(&tmp);
        assert_eq!(fresh.stat("ld.so.cache").unwrap().size, 7);
        let n = fresh
            .read_at("p.core.linux.amd64/bin/y", 0, &mut buf)
            .unwrap();
        assert_eq!(&buf[..n], b"two");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
