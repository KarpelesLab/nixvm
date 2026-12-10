//! The initialized AzusaOS root: the root as `makeroot.sh` leaves it, made
//! once and kept in the package cache as a snapshot, then loaded into a
//! fresh in-memory tmpfs for every run of a [`Root::Tmpfs`](super::Root)
//! (and every [`oneshot`](crate::oneshot) job).
//!
//! `makeroot.sh` takes a few hundred milliseconds (more on a busy host) and
//! does the same every time; loading its result is a copy of ~11 MB. The
//! snapshot holds the directories, regular files and symlinks of the
//! initialized root — what the scripts and the five packages it copies from
//! made, nothing of the host's — and is keyed on those packages' full names:
//! a new version of any of them, or of this format, makes it again. It is
//! made by a run of `makeroot.sh` alone: no user command, no user input, no
//! network. Files the sandbox writes for each run (`/etc/resolv.conf`,
//! `/etc/hostname`) are left out, so each run gets its own.
//!
//! The guest never sees the snapshot file: it gets a [`TmpFs`] filled from
//! it.

use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::{Azusa, PKG_MAIN};
use crate::fs::{MountFs, NodeKind, Shared, TmpFs};
use crate::sandbox::{Capture, Network, Sandbox, SandboxBuilder};

const MAGIC: &[u8] = b"nixvm-azusa-root-1\n";

/// Paths left out of a snapshot: the sandbox writes them for each run.
const PER_RUN: &[&str] = &["etc/resolv.conf", "etc/hostname"];

/// The packages an initialized root holds files of, or is made by.
const PACKAGES: &[&str] = &[
    "azusa.symlinks.core",
    "azusa.baselayout.core",
    "azusa.apkg.core",
    "azusa.init.core",
    "sys-apps.busybox.core",
];

#[derive(Debug, PartialEq, Eq)]
enum Body {
    Dir,
    /// The contents: where they are in [`RootImage::data`].
    File(Range<usize>),
    Symlink(String),
}

#[derive(Debug, PartialEq, Eq)]
struct Entry {
    /// Relative to the root; parents come before their contents. `""` is
    /// the root itself.
    path: String,
    mode: u32,
    uid: u32,
    gid: u32,
    body: Body,
}

/// An initialized root, in memory.
pub(crate) struct RootImage {
    key: String,
    entries: Vec<Entry>,
    /// The regular files' contents. A decoded snapshot keeps the bytes it
    /// was decoded from (the files' contents are most of them: ~10 MB of
    /// ~11) rather than copying each file out of them.
    data: Vec<u8>,
}

impl fmt::Debug for RootImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RootImage")
            .field("key", &self.key)
            .field("entries", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl RootImage {
    /// A fresh tmpfs holding the root.
    pub(crate) fn to_tmpfs(&self) -> TmpFs {
        let mut fs = TmpFs::new();
        for e in &self.entries {
            let p = e.path.as_str();
            let made = match &e.body {
                Body::Dir if p.is_empty() => Ok(()),
                Body::Dir => fs.mkdir(p, e.mode),
                Body::Symlink(t) => fs.symlink(t, p),
                Body::File(r) => fs.create(p, e.mode).and_then(|()| {
                    let data = &self.data[r.clone()];
                    let mut off = 0;
                    while off < data.len() {
                        off += fs.write_at(p, off as u64, &data[off..])?;
                    }
                    Ok(())
                }),
            };
            if made.is_ok() && !matches!(e.body, Body::Symlink(_)) {
                let _ = fs.set_mode(p, e.mode);
                let _ = fs.set_owner(p, Some(e.uid), Some(e.gid));
            }
        }
        fs
    }

    /// The root `fs` holds (its directories, regular files and symlinks).
    fn snapshot(fs: &mut dyn MountFs, key: String) -> std::io::Result<Self> {
        let mut entries = Vec::new();
        let mut data = Vec::new();
        let mut todo = vec![String::new()];
        while let Some(path) = todo.pop() {
            let Some(a) = fs.stat(&path) else { continue };
            let body = match a.kind {
                NodeKind::Dir => {
                    let mut names: Vec<_> = fs
                        .readdir(&path)?
                        .into_iter()
                        .map(|e| e.name)
                        .filter(|n| n != "." && n != "..")
                        .collect();
                    names.sort();
                    for n in names.into_iter().rev() {
                        let child = if path.is_empty() {
                            n
                        } else {
                            format!("{path}/{n}")
                        };
                        if !PER_RUN.contains(&child.as_str()) {
                            todo.push(child);
                        }
                    }
                    Body::Dir
                }
                NodeKind::Symlink => Body::Symlink(fs.readlink(&path)?),
                NodeKind::File => {
                    let start = data.len();
                    data.extend_from_slice(&read_file(fs, &path, a.size)?);
                    Body::File(start..data.len())
                }
                _ => continue,
            };
            entries.push(Entry {
                path,
                mode: a.mode & 0o7777,
                uid: a.uid,
                gid: a.gid,
                body,
            });
        }
        Ok(Self { key, entries, data })
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        put_bytes(&mut out, self.key.as_bytes());
        out.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        for e in &self.entries {
            let (kind, body): (u8, &[u8]) = match &e.body {
                Body::Dir => (0, &[]),
                Body::File(r) => (1, &self.data[r.clone()]),
                Body::Symlink(t) => (2, t.as_bytes()),
            };
            out.push(kind);
            for v in [e.mode, e.uid, e.gid] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            put_bytes(&mut out, e.path.as_bytes());
            put_bytes(&mut out, body);
        }
        out
    }

    /// The snapshot in `bytes`, if it's one, intact, of root `key`.
    fn decode(bytes: Vec<u8>, key: &str) -> Option<Self> {
        let mut r = Reader(bytes.strip_prefix(MAGIC)?);
        if r.bytes()? != key.as_bytes() {
            return None;
        }
        let n = r.u64()?;
        let mut entries = Vec::new();
        for _ in 0..n {
            let kind = r.take(1)?[0];
            let (mode, uid, gid) = (r.u32()?, r.u32()?, r.u32()?);
            let path = String::from_utf8(r.bytes()?.to_vec()).ok()?;
            if path.split('/').any(|c| c == "." || c == "..") || path.starts_with('/') {
                return None;
            }
            let body = r.bytes()?;
            let body = match kind {
                0 => Body::Dir,
                1 => {
                    // What is left of `bytes` follows `body`.
                    let end = bytes.len() - r.0.len();
                    Body::File(end - body.len()..end)
                }
                2 => Body::Symlink(String::from_utf8(body.to_vec()).ok()?),
                _ => return None,
            };
            entries.push(Entry {
                path,
                mode,
                uid,
                gid,
                body,
            });
        }
        if !r.0.is_empty() {
            return None;
        }
        Some(Self {
            key: key.into(),
            entries,
            data: bytes,
        })
    }
}

/// Regular file `rel` of `fs` (`size` bytes, by its `stat`).
fn read_file(fs: &mut dyn MountFs, rel: &str, size: u64) -> std::io::Result<Vec<u8>> {
    let mut buf = vec![0; usize::try_from(size).map_err(std::io::Error::other)?];
    let mut done = 0;
    while done < buf.len() {
        match fs.read_at(rel, done as u64, &mut buf[done..])? {
            0 => break,
            n => done += n,
        }
    }
    buf.truncate(done);
    Ok(buf)
}

fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u64).to_le_bytes());
    out.extend_from_slice(b);
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = usize::try_from(self.u64()?).ok()?;
        self.take(n)
    }
}

/// What the root of `az`'s packages is made of: the architecture and the
/// full names of [`PACKAGES`] (and, for arm64, of the x86-64 script it's
/// made with).
fn key(az: &Azusa) -> std::io::Result<String> {
    if let Some(k) = az.known_key() {
        return Ok(k.to_string());
    }
    let mut pkgs = az.pkg_fs();
    key_with(az.arch(), |n| pkgs.readlink(n))
}

/// [`key`] for `arch`'s packages, each name's full one by `full_name`.
pub(crate) fn key_with(
    arch: crate::Arch,
    mut full_name: impl FnMut(&str) -> std::io::Result<String>,
) -> std::io::Result<String> {
    let platform = super::platform(arch);
    let mut names: Vec<String> = PACKAGES.iter().map(|p| format!("{p}.{platform}")).collect();
    if arch != crate::Arch::X86_64 {
        names.push(format!("azusa.symlinks.core.{}", super::PLATFORM));
    }
    let mut key = format!("{platform}\n");
    for n in names {
        let full = full_name(&n)
            .map_err(|e| std::io::Error::new(e.kind(), format!("{PKG_MAIN}/{n}: {e}")))?;
        key.push_str(&full);
        key.push('\n');
    }
    Ok(key)
}

/// Where the root of `az`'s packages is kept: `roots/<platform>.root` in the
/// package cache, `<platform>.host.root` for the host's packages (so that
/// runs of both, with different versions, don't keep making each other's
/// again).
fn cache_file(az: &Azusa) -> PathBuf {
    let platform = super::platform(az.arch());
    let host = if az.host_dir().is_some() { ".host" } else { "" };
    az.cache_dir()
        .join("roots")
        .join(format!("{platform}{host}.root"))
}

/// The other file a root of the same packages may be kept in already: the
/// index's, for the host's packages (same versions, same key, same root).
fn other_cache_file(az: &Azusa) -> Option<PathBuf> {
    az.host_dir().is_some().then(|| {
        az.cache_dir()
            .join("roots")
            .join(format!("{}.root", super::platform(az.arch())))
    })
}

/// Initialize a root in a sandbox (`makeroot.sh`, with nothing else) and
/// take it.
fn make(az: &Azusa, key: String) -> std::io::Result<RootImage> {
    let root = Shared::new(TmpFs::new());
    let guest = root.clone();
    let log = Capture::new();
    let builder = Sandbox::builder()
        .no_work_dir()
        .network(Network::None)
        .wall_time(Duration::from_secs(300))
        .mem_bytes(1 << 30)
        .stdin(std::io::empty())
        .stdout(log.writer())
        .stderr(log.writer());
    // A root this side keeps a handle on.
    let run = in_root(az, builder, vec!["true".into()], move || {
        let mut fs: Box<dyn MountFs> = Box::new(guest.clone());
        for d in ["dev", "proc", "sys", "tmp", "pkg", "pkg/main"] {
            let _ = fs.mkdir(d, 0o755);
        }
        let _ = fs.set_mode("tmp", 0o1777);
        fs
    })
    .execute()
    .map_err(|e| std::io::Error::other(format!("initializing the root: {e}")))?;
    if !run.success() {
        return Err(std::io::Error::other(format!(
            "initializing the root failed ({}): {}",
            run.exit_code,
            log.text().trim()
        )));
    }
    let mut fs = root.lock();
    RootImage::snapshot(&mut *fs, key)
}

/// `builder` set up to run `command` in an AzusaOS root of `az`'s packages
/// that `root` makes (as [`Azusa::sandbox`] does with a [`Root`](super::Root)).
pub(crate) fn in_root<F>(
    az: &Azusa,
    builder: SandboxBuilder,
    command: Vec<String>,
    root: F,
) -> SandboxBuilder
where
    F: Fn() -> Box<dyn MountFs> + Send + Sync + 'static,
{
    let pkgs = az.clone();
    builder
        .arch(az.arch())
        .mount("/", root)
        .mount(PKG_MAIN, move || pkgs.pkg_fs())
        .command(az.pid1(command))
}

/// Snapshots loaded by this process, by cache file.
static LOADED: Mutex<Vec<(PathBuf, Arc<RootImage>)>> = Mutex::new(Vec::new());

/// The initialized root of `az`'s packages: from this process's memory, the
/// cache, or made now (and cached).
///
/// # Errors
/// The packages it's made of can't be found, or making it failed.
pub(crate) fn get(az: &Azusa) -> std::io::Result<Arc<RootImage>> {
    let key = key(az)?;
    let file = cache_file(az);
    let mut loaded = LOADED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, img)) = loaded.iter().find(|(f, i)| *f == file && i.key == key) {
        return Ok(Arc::clone(img));
    }
    let phase = crate::timing::Phase::start("root snapshot load");
    let cached = std::iter::once(file.clone())
        .chain(other_cache_file(az))
        .find_map(|f| RootImage::decode(std::fs::read(f).ok()?, &key));
    phase.end();
    let img = if let Some(img) = cached {
        img
    } else {
        let img = make(az, key)?;
        // Best effort: a cache that can't be written is made again next
        // time.
        let _ = store(&file, &img.encode());
        img
    };
    let img = Arc::new(img);
    loaded.retain(|(f, _)| *f != file);
    loaded.push((file, Arc::clone(&img)));
    Ok(img)
}

/// Write `bytes` to `file` atomically (a new file renamed into place).
fn store(file: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = file.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(
        ".{}.{}.tmp",
        file.file_name().and_then(|n| n.to_str()).unwrap_or("root"),
        std::process::id()
    ));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, file).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapshot_round_trips() {
        let mut fs = TmpFs::new();
        fs.mkdir("etc", 0o755).unwrap();
        fs.create("etc/passwd", 0o644).unwrap();
        fs.write_at("etc/passwd", 0, b"root:x:0:0::/root:/bin/sh\n")
            .unwrap();
        fs.create("etc/resolv.conf", 0o644).unwrap();
        fs.create("etc/shadow", 0o600).unwrap();
        fs.set_owner("etc/shadow", Some(0), Some(42)).unwrap();
        fs.symlink("/pkg/main/x/bin", "bin").unwrap();
        fs.mkdir("tmp", 0o755).unwrap();
        fs.set_mode("tmp", 0o1777).unwrap();
        let img = RootImage::snapshot(&mut fs, "k".into()).unwrap();
        let bytes = img.encode();
        assert!(RootImage::decode(bytes.clone(), "other").is_none());
        assert!(RootImage::decode(bytes[..bytes.len() - 1].to_vec(), "k").is_none());
        let back = RootImage::decode(bytes.clone(), "k").unwrap();
        assert_eq!(back.encode(), bytes);
        assert_eq!(back.entries.len(), img.entries.len());

        let mut fs = back.to_tmpfs();
        assert!(
            fs.stat("etc/resolv.conf").is_none(),
            "per-run files left out"
        );
        assert_eq!(fs.readlink("bin").unwrap(), "/pkg/main/x/bin");
        assert_eq!(fs.stat("tmp").unwrap().mode & 0o7777, 0o1777);
        let shadow = fs.stat("etc/shadow").unwrap();
        assert_eq!((shadow.mode & 0o777, shadow.gid), (0o600, 42));
        let mut buf = [0; 64];
        let n = fs.read_at("etc/passwd", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"root:x:0:0::/root:/bin/sh\n");
    }

    #[test]
    fn a_snapshot_with_escaping_paths_is_refused() {
        let img = RootImage {
            key: "k".into(),
            entries: vec![Entry {
                path: "../x".into(),
                mode: 0o644,
                uid: 0,
                gid: 0,
                body: Body::File(0..0),
            }],
            data: Vec::new(),
        };
        assert!(RootImage::decode(img.encode(), "k").is_none());
    }
}
