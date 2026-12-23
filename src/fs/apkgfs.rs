//! `/pkg/main`: the AzusaOS package tree, served from the signed package
//! database through the [`apkg`] crate. Built with the `apkg` feature.
//!
//! The layout is the one the apkg daemon's FUSE mount gives AzusaOS:
//!
//! * a **full name** (`sys-libs.zlib.libs.1.3.1.linux.amd64`) is the
//!   package's root directory;
//! * any shorter name ending at a `.` boundary (`sys-libs.zlib.libs`,
//!   `…libs.1.3`, `sys-apps.busybox.core.linux.amd64`) is a **symlink** to the
//!   full name of the version it resolves to (the latest, or the active
//!   release channel's pin) — and, traversed as a directory
//!   (`dev-lang.python.core/bin/python3`), that package's contents;
//! * `ld.so.cache` is the merged loader cache of every library package —
//!   with the 32-bit platform's too (`linux.386` for x86-64) once the guest
//!   uses its packages, as the daemon's has on a machine that runs them;
//! * the root itself can't be listed (`EPERM`, as the daemon answers): there
//!   are tens of thousands of packages, and nothing needs the list. It can be
//!   opened, though, for apkg's queries;
//! * apkg's queries — which packages provide a path, what is provided under a
//!   prefix, which packages and databases there are (`apkg-ctl`, the ioctl
//!   protocol of the `apkg` crate's `docs/ioctl.md`) — are answered on any
//!   file or directory of the mount, the root too, as the daemon does
//!   ([`MountFs::ioctl_handler`]), by [`apkg::provides::handle_ioctl`].
//!   A query without a platform asks the mount's own (the guest's); one
//!   naming another loads that platform's database, downloaded if need be.
//!
//! Resolution, signature checks, downloads and the package contents (SquashFS
//! images, fetched block by block, each block checked against the package's
//! signed hash table, and cached on disk) are all apkg's; this module maps
//! them onto [`MountFs`]. It is read-only. Lookups are memoized for the life
//! of the mount: within one run a name keeps resolving to the same package.
//! So are what a package holds (attributes, link targets) and what it
//! doesn't: a name under a missing directory or a file, or missing from a
//! directory it already listed, is not looked up in the package (the loader
//! probes many directories for each library). Nothing outlives the mount.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io;
use std::sync::{Arc, OnceLock};

use super::{Attrs, DirEntry, IoctlHandler, MountFs, NodeKind, PageSource};
use crate::timing::counters::{
    PKG_LOOKUP, PKG_OTHER, PKG_PAGE_AHEAD, PKG_PAGE_READ, PKG_READ, PKG_STAT,
};

mod prefetch;

const ENOENT: i32 = 2;

/// `/pkg/main`'s own inode: the root of a FUSE filesystem is always 1
/// (`FUSE_ROOT_ID`), and apkg's server numbers from it.
const ROOT_INO: u64 = 1;

/// `/pkg/main/ld.so.cache`'s inode: 2, as apkg's server numbers it, below
/// the packages' ranges (which start higher: [`apkg::Package::start_ino`]).
const LDSO_INO: u64 = 2;
const EIO: i32 = 5;
const EPERM: i32 = 1;
const EINVAL: i32 = 22;

/// Memoized entries kept before the caches are dropped and rebuilt.
const CACHE_MAX: usize = 1 << 16;

/// Misses in one directory after which it is listed, so that the next
/// misses there are answered from its names (see [`Known::absent`]). The
/// loader probes each `RUNPATH` directory for every library it needs, and a
/// lookup in a package's directory costs tens of microseconds (more in a
/// large one); a listing costs about two.
const LIST_AFTER: u32 = 2;

/// `/pkg/main` backed by an apkg database.
pub struct ApkgFs {
    src: Arc<dyn Source>,
    /// Top-level name → what it resolved to (`None`: no such package).
    top: HashMap<String, Option<Top>>,
    /// What is known of each package (by full name) so far.
    known: HashMap<String, Known>,
    /// Entries memoized in [`ApkgFs::known`], all packages together.
    entries: usize,
    /// The top-level names that resolved, each with the package's full name
    /// it resolved to (empty: `ld.so.cache`), in the order they first did:
    /// what a snapshot records ([`MountFs::snapshot_ref`]).
    seen: Vec<(String, String)>,
    /// Names a restore holds to what they resolved to before
    /// ([`ApkgFs::pin`]): answered before [`ApkgFs::top`]'s memo, and never
    /// forgotten.
    pinned: HashMap<String, Top>,
}

/// What one package's tree was found to hold, memoized. Paths are relative
/// to the package root, without a leading `/` (`""`: the root itself).
#[derive(Debug, Default)]
struct Known {
    /// Path → its attributes (`None`: no such file).
    attrs: HashMap<String, Option<Attrs>>,
    /// Symlink → its target, or the errno reading it gave.
    links: HashMap<String, Result<String, i32>>,
    /// Directory → the names it holds, once listed.
    names: HashMap<String, HashSet<String>>,
    /// Directory → lookups of names it doesn't hold, until it is listed.
    misses: HashMap<String, u32>,
}

impl Known {
    /// Whether `path` is known not to exist without asking the package: a
    /// directory above it doesn't exist or is a regular file, or its
    /// directory was listed without it.
    fn absent(&self, path: &str) -> bool {
        let mut parent = path;
        while let Some((p, _)) = parent.rsplit_once('/') {
            parent = p;
            if let Some(a) = self.attrs.get(parent)
                && a.as_ref().is_none_or(|a| a.kind == NodeKind::File)
            {
                return true;
            }
        }
        let (dir, name) = path.rsplit_once('/').unwrap_or(("", path));
        !path.is_empty() && self.names.get(dir).is_some_and(|n| !n.contains(name))
    }
}

impl fmt::Debug for ApkgFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApkgFs")
            .field("src", &self.src)
            .finish_non_exhaustive()
    }
}

impl ApkgFs {
    /// The package tree of `db` (an opened [`apkg::Db`], cheap to
    /// clone: one per mount is fine).
    #[must_use]
    pub fn new(db: ::apkg::Db) -> Self {
        Self::with_source(Arc::new(DbSource::new(db)))
    }

    fn with_source(src: Arc<dyn Source>) -> Self {
        Self {
            src,
            top: HashMap::new(),
            known: HashMap::new(),
            entries: 0,
            seen: Vec::new(),
            pinned: HashMap::new(),
        }
    }

    /// Hold each top-level name of `names` to the package (full name) it
    /// resolved to in the machine a snapshot was taken of, whatever the
    /// index says now (a newer one may name a newer version): the names in
    /// the order they first resolved, so packages get the inode numbers
    /// they had where nothing else was looked up first. A full name
    /// empty is `ld.so.cache`'s (looked up as usual).
    ///
    /// # Errors
    /// The first package the index doesn't have (any more), by its full
    /// name.
    pub fn pin(&mut self, names: &[(String, String)]) -> Result<(), String> {
        for (name, full) in names {
            if full.is_empty() {
                continue;
            }
            let tree = match self.src.lookup(full) {
                Ok(Top::Root(t)) => t,
                Ok(_) => return Err(full.clone()),
                Err(e) => return Err(format!("{full} ({e})")),
            };
            let top = if name == full {
                Top::Root(tree)
            } else {
                let ino = tree.ino();
                Top::Link(tree, ino)
            };
            self.pinned.insert(name.clone(), top);
            self.seen.push((name.clone(), full.clone()));
        }
        Ok(())
    }

    /// What the top-level `name` is, memoized.
    fn top(&mut self, name: &str) -> io::Result<Top> {
        if let Some(t) = self.pinned.get(name) {
            return Ok(t.clone());
        }
        if let Some(t) = self.top.get(name) {
            return t.clone().ok_or_else(|| errno(ENOENT));
        }
        let r = PKG_LOOKUP.time(|| self.src.lookup(name));
        // Only a definite answer is kept: a download that failed may work
        // the next time.
        match &r {
            Ok(t) => {
                if !self.seen.iter().any(|(n, _)| n == name) {
                    let full = match t {
                        Top::Ldso(_) => String::new(),
                        Top::Root(p) | Top::Link(p, _) => p.name().to_string(),
                    };
                    self.seen.push((name.to_string(), full));
                }
                self.remember_top(name, Some(t.clone()));
            }
            Err(e) if e.raw_os_error() == Some(ENOENT) => self.remember_top(name, None),
            Err(_) => {}
        }
        r
    }

    fn remember_top(&mut self, name: &str, t: Option<Top>) {
        if self.top.len() >= CACHE_MAX {
            self.top.clear();
        }
        self.top.insert(name.to_string(), t);
    }

    /// The package `name` names, whether it is the full name or a link to it.
    fn package(&mut self, name: &str) -> io::Result<Arc<dyn Tree>> {
        match self.top(name)? {
            Top::Root(t) | Top::Link(t, _) => Ok(t),
            Top::Ldso(_) => Err(errno(20)), // ENOTDIR
        }
    }

    /// What is known of package `pkg`, about to get `n` more entries: when
    /// that would make too many, everything known is dropped first.
    fn known(&mut self, pkg: &str, n: usize) -> &mut Known {
        if n > 0 {
            if self.entries + n > CACHE_MAX {
                self.known.clear();
                self.entries = 0;
            }
            self.entries += n;
        }
        if !self.known.contains_key(pkg) {
            self.known.insert(pkg.to_string(), Known::default());
        }
        self.known.get_mut(pkg).expect("just inserted")
    }

    /// Attributes of `path` (relative to the package root) in `pkg`,
    /// memoized.
    fn tree_stat(&mut self, pkg: &Arc<dyn Tree>, path: &str) -> io::Result<Attrs> {
        let known = self.known(pkg.name(), 0);
        if let Some(a) = known.attrs.get(path) {
            return a.clone().ok_or_else(|| errno(ENOENT));
        }
        if known.absent(path) {
            self.known(pkg.name(), 1)
                .attrs
                .insert(path.to_string(), None);
            return Err(errno(ENOENT));
        }
        let r = PKG_STAT.time(|| pkg.stat(&abs(path)));
        match &r {
            Ok(a) => {
                let a = a.clone();
                self.known(pkg.name(), 1)
                    .attrs
                    .insert(path.to_string(), Some(a));
            }
            Err(e) if e.raw_os_error() == Some(ENOENT) => {
                self.known(pkg.name(), 1)
                    .attrs
                    .insert(path.to_string(), None);
                self.missed(pkg, path.rsplit_once('/').map_or("", |(dir, _)| dir));
            }
            Err(_) => {}
        }
        r
    }

    /// A name directory `dir` of `pkg` doesn't hold was looked up: list
    /// `dir` at the [`LIST_AFTER`]th, if it is a directory.
    fn missed(&mut self, pkg: &Arc<dyn Tree>, dir: &str) {
        let known = self.known(pkg.name(), 0);
        if known.names.contains_key(dir) {
            return;
        }
        let misses = match known.misses.get_mut(dir) {
            Some(n) => n,
            None => known.misses.entry(dir.to_string()).or_insert(0),
        };
        *misses += 1;
        if *misses < LIST_AFTER
            || !matches!(known.attrs.get(dir), Some(Some(a)) if a.kind == NodeKind::Dir)
        {
            return;
        }
        if let Ok(list) = PKG_OTHER.time(|| pkg.read_dir(&abs(dir))) {
            self.remember_names(pkg.name(), dir, &list);
        }
    }

    /// Remember that directory `dir` of package `pkg` holds `list`.
    fn remember_names(&mut self, pkg: &str, dir: &str, list: &[DirEntry]) {
        // A name that isn't UTF-8 is listed altered: it wouldn't be found.
        if list
            .iter()
            .any(|e| e.name.contains(char::REPLACEMENT_CHARACTER))
        {
            return;
        }
        let known = self.known(pkg, list.len() + 1);
        known.misses.remove(dir);
        let names = list.iter().map(|e| e.name.clone()).collect();
        known.names.insert(dir.to_string(), names);
    }

    /// Target of symlink `path` (relative to the package root) in `pkg`,
    /// memoized.
    fn tree_readlink(&mut self, pkg: &Arc<dyn Tree>, path: &str) -> io::Result<String> {
        if let Some(r) = self.known(pkg.name(), 0).links.get(path) {
            return r.clone().map_err(errno);
        }
        let r = PKG_OTHER.time(|| pkg.read_link(&abs(path)));
        let keep = match &r {
            Ok(t) => Some(Ok(t.clone())),
            Err(e) => match e.raw_os_error() {
                Some(n @ (ENOENT | EINVAL)) => Some(Err(n)),
                _ => None,
            },
        };
        if let Some(v) = keep {
            self.known(pkg.name(), 1).links.insert(path.to_string(), v);
        }
        r
    }
}

/// `rel` split into its top-level name and the path inside the package,
/// relative to its root (`""` for the root itself).
fn split(rel: &str) -> (&str, &str) {
    let rel = rel.trim_start_matches('/');
    match rel.split_once('/') {
        Some((name, rest)) => (name, rest.trim_matches('/')),
        None => (rel, ""),
    }
}

/// `path` (relative to a package root) as the package's absolute path.
fn abs(path: &str) -> String {
    format!("/{path}")
}

fn errno(n: i32) -> io::Error {
    io::Error::from_raw_os_error(n)
}

fn dir_attrs(inode: u64) -> Attrs {
    Attrs {
        kind: NodeKind::Dir,
        size: 0,
        mode: 0o040_555,
        uid: 0,
        gid: 0,
        inode,
        nlink: 2,
        rdev: 0,
        dev: 0,
        blocks: None,
        ..Attrs::synthetic()
    }
}

impl MountFs for ApkgFs {
    fn fs_type(&self) -> &'static str {
        "fuse.apkg"
    }

    /// The packages it serves (the index) and the names the guest looked
    /// up in it, with what each resolved to.
    fn snapshot_ref(&self) -> Option<super::SnapRef<'_>> {
        let mut r = self.src.describe()?;
        r.names.clone_from(&self.seen);
        Some(super::SnapRef::Source(super::FsSource::Apkg(r)))
    }

    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        let (name, path) = split(rel);
        if name.is_empty() {
            return Some(dir_attrs(ROOT_INO));
        }
        match (self.top(name).ok()?, path) {
            (Top::Ldso(data), "") => Some(Attrs {
                kind: NodeKind::File,
                size: data.len() as u64,
                mode: 0o100_444,
                inode: LDSO_INO,
                nlink: 1,
                ..dir_attrs(0)
            }),
            (Top::Ldso(_), _) => None,
            (Top::Link(t, ino), "") => Some(Attrs {
                kind: NodeKind::Symlink,
                size: t.name().len() as u64,
                mode: 0o120_777,
                inode: ino,
                nlink: 1,
                ..dir_attrs(0)
            }),
            (Top::Root(t) | Top::Link(t, _), path) => self.tree_stat(&t, path).ok(),
        }
    }

    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        let (name, path) = split(rel);
        if name.is_empty() {
            return Err(errno(21)); // EISDIR
        }
        if let (Top::Ldso(data), "") = (self.top(name)?, path) {
            let start = usize::try_from(off).unwrap_or(usize::MAX).min(data.len());
            let n = buf.len().min(data.len() - start);
            buf[..n].copy_from_slice(&data[start..start + n]);
            return Ok(n);
        }
        let pkg = self.package(name)?;
        PKG_READ.time(|| pkg.read_at(&abs(path), off, buf))
    }

    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        let (name, path) = split(rel);
        if name.is_empty() {
            return Err(errno(EPERM));
        }
        let pkg = self.package(name)?;
        let list = PKG_OTHER.time(|| pkg.read_dir(&abs(path)))?;
        // What the guest lists, it then often looks names up in.
        self.remember_names(pkg.name(), path, &list);
        Ok(list)
    }

    fn readlink(&mut self, rel: &str) -> io::Result<String> {
        let (name, path) = split(rel);
        if name.is_empty() {
            return Err(errno(EINVAL));
        }
        match (self.top(name)?, path) {
            (Top::Link(t, _), "") => Ok(t.name().to_string()),
            (Top::Root(_) | Top::Ldso(_), "") => Err(errno(EINVAL)),
            (Top::Root(t) | Top::Link(t, _), path) => self.tree_readlink(&t, path),
            (Top::Ldso(_), _) => Err(errno(ENOENT)),
        }
    }

    fn page_source(&mut self, rel: &str) -> Option<Arc<dyn PageSource>> {
        let (name, path) = split(rel);
        if name.is_empty() {
            return None;
        }
        match (self.top(name).ok()?, path) {
            (Top::Ldso(data), "") => Some(Arc::new(Bytes(data))),
            (Top::Root(t) | Top::Link(t, _), path) if !path.is_empty() => {
                let a = self.tree_stat(&t, path).ok()?;
                if a.kind != NodeKind::File {
                    return None;
                }
                let file = t.page_source(&abs(path))?;
                let ahead =
                    prefetch::enabled().then(|| prefetch::Prefetch::new(Arc::clone(&file), a.size));
                Some(Arc::new(Mapped { file, ahead }))
            }
            _ => None,
        }
    }

    fn ioctl_handler(&mut self, _rel: &str) -> Option<Arc<dyn IoctlHandler>> {
        // Any node of the mount answers the same: the database's.
        Some(Arc::new(Queries(Arc::clone(&self.src))))
    }

    fn getxattr(&mut self, rel: &str, _name: &str) -> io::Result<Vec<u8>> {
        if self.stat(rel).is_none() {
            return Err(errno(ENOENT));
        }
        Err(errno(61)) // ENODATA
    }
}

/// The loader cache's bytes, as a [`PageSource`].
#[derive(Debug)]
struct Bytes(Arc<Vec<u8>>);

impl PageSource for Bytes {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        let start = usize::try_from(off).unwrap_or(usize::MAX).min(self.0.len());
        let n = buf.len().min(self.0.len() - start);
        buf[..n].copy_from_slice(&self.0[start..start + n]);
        Ok(n)
    }
}

/// apkg's queries on the mount ([`ApkgFs::ioctl_handler`]): its source's.
#[derive(Debug)]
struct Queries(Arc<dyn Source>);

impl IoctlHandler for Queries {
    fn ioctl(&self, cmd: u32, input: &[u8]) -> Result<Vec<u8>, i32> {
        self.0.ioctl(cmd, input)
    }
}

/// What a top-level name is.
#[derive(Clone, Debug)]
enum Top {
    /// The merged loader cache.
    Ldso(Arc<Vec<u8>>),
    /// A package's root (its full name).
    Root(Arc<dyn Tree>),
    /// A shorter name: a symlink (inode `.1`) to the package it resolves to.
    Link(Arc<dyn Tree>, u64),
}

/// Where packages come from: the apkg database, or a test's fake.
trait Source: Send + Sync + fmt::Debug {
    /// Resolve a top-level name.
    fn lookup(&self, name: &str) -> io::Result<Top>;
    /// Answer an apkg query (see [`IoctlHandler::ioctl`]).
    fn ioctl(&self, cmd: u32, input: &[u8]) -> Result<Vec<u8>, i32>;
    /// Which packages these are, for a snapshot; `None`: it can't say.
    fn describe(&self) -> Option<super::ApkgRef> {
        None
    }
}

/// One package's file tree. Paths are absolute within the package.
trait Tree: Send + Sync + fmt::Debug {
    /// The package's full name.
    fn name(&self) -> &str;
    /// The inode of its link (its root's is the next).
    fn ino(&self) -> u64 {
        0
    }
    fn stat(&self, path: &str) -> io::Result<Attrs>;
    fn read_dir(&self, path: &str) -> io::Result<Vec<DirEntry>>;
    fn read_link(&self, path: &str) -> io::Result<String>;
    fn read_at(&self, path: &str, off: u64, buf: &mut [u8]) -> io::Result<usize>;
    /// Regular file `path`'s contents, readable on their own: a package
    /// never changes.
    fn page_source(&self, _path: &str) -> Option<Arc<dyn PageSource>> {
        None
    }
}

/// apkg's errors as errno.
fn to_io(e: &::apkg::Error) -> io::Error {
    if e.is_not_found() {
        return errno(ENOENT);
    }
    match e {
        ::apkg::Error::Io(e) => e.raw_os_error().map_or_else(|| errno(EIO), errno),
        _ => errno(e.errno()),
    }
}

/// Hold the cache directory `dir`'s lock (`dir/.lock`, made if missing)
/// until the returned file is dropped: whoever downloads a package index
/// into the cache takes it, since apkg writes an index through a temp file
/// of a fixed name, which two writers at once would garble. An advisory
/// `flock`, so it orders threads (each opens its own) as well as processes.
pub(crate) fn lock_cache(dir: &std::path::Path) -> io::Result<std::fs::File> {
    std::fs::create_dir_all(dir)?;
    let f = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(".lock"))?;
    f.lock()?;
    Ok(f)
}

/// The database as a [`Source`].
#[derive(Debug)]
struct DbSource {
    db: ::apkg::Db,
    /// `ld.so.cache` with the 32-bit platform's libraries too, once made
    /// ([`DbSource::ldso_cache`]).
    with_compat: OnceLock<Arc<Vec<u8>>>,
}

impl DbSource {
    fn new(db: ::apkg::Db) -> Self {
        Self {
            db,
            with_compat: OnceLock::new(),
        }
    }

    /// The merged `ld.so.cache` this mount serves (decided when the guest
    /// first looks at it, then kept for the mount's life).
    ///
    /// The apkg daemon adds the libraries of the platform whose binaries
    /// the machine also runs (`ArchOs::compat`: `linux.386` on amd64,
    /// `linux.arm` on arm64; `Config::ldso_extra`), loading that platform's
    /// index at startup. Every guest runs them, but opening (or first
    /// downloading) that index for each run would cost every run, for a
    /// file AzusaOS's own loaders don't read (theirs is
    /// `azusa.ldso.data.<platform>/etc/ld.so.cache`, compiled in). So they
    /// are added once 32-bit packages are in use: once the database has
    /// that platform's index loaded, which looking up a 32-bit program's
    /// loader (in a `….linux.386` package) did before it could read any
    /// cache. A guest that read the cache before that keeps what it read.
    fn ldso_cache(&self) -> Arc<Vec<u8>> {
        if let Some(c) = self.with_compat.get() {
            return Arc::clone(c);
        }
        let Some(compat) = compat_in_use(&self.db) else {
            return self.db.ldso_cache();
        };
        match with_compat(&self.db, compat) {
            Ok(c) => Arc::clone(self.with_compat.get_or_init(|| c)),
            // Only indexes already on disk are read: this fails only if the
            // cache directory went from under the database.
            Err(_) => self.db.ldso_cache(),
        }
    }
}

/// The 32-bit platform whose libraries `db`'s `ld.so.cache` should include
/// too: its index is loaded, and the cache doesn't have them already.
fn compat_in_use(db: &::apkg::Db) -> Option<::apkg::ArchOs> {
    db.archos()
        .compat()
        .filter(|c| !db.config().ldso_extra.contains(c) && db.subs().contains(c))
}

/// `db`'s `ld.so.cache` with `compat`'s libraries: from a second database
/// on the same cache directory, configured to add them (apkg's own merge,
/// in which they never replace the primary platform's). Offline: both
/// indexes are there already.
fn with_compat(db: &::apkg::Db, compat: ::apkg::ArchOs) -> Result<Arc<Vec<u8>>, ::apkg::Error> {
    let mut cfg = db.config().clone();
    cfg.ldso_extra.push(compat);
    cfg.offline = true;
    Ok(::apkg::Db::open(cfg)?.ldso_cache())
}

impl Source for DbSource {
    fn describe(&self) -> Option<super::ApkgRef> {
        let c = self.db.config();
        Some(super::ApkgRef {
            cache_dir: c.path.clone(),
            platform: c.archos.to_string(),
            channel: self.db.channel(),
            prefix: c.prefix.clone(),
            version: self.db.version(),
            ..super::ApkgRef::default()
        })
    }

    fn lookup(&self, name: &str) -> io::Result<Top> {
        use ::apkg::{ArchOs, Lookup};
        // A `.os.arch` suffix of a platform not opened yet downloads that
        // platform's index: under the cache's lock.
        let _lock = match ArchOs::split_suffix(name) {
            Some((_, ao)) if !self.db.subs().contains(&ao) => {
                Some(lock_cache(&self.db.config().path)?)
            }
            _ => None,
        };
        Ok(match self.db.lookup(name).map_err(|e| to_io(&e))? {
            Lookup::LdsoCache => Top::Ldso(self.ldso_cache()),
            Lookup::PackageRoot(p) => {
                // A package's own nodes follow its symlink's inode.
                let base = p.start_ino();
                Top::Root(Arc::new(PkgTree { pkg: p, base }))
            }
            Lookup::PackageLink(p) => {
                let ino = p.start_ino();
                Top::Link(Arc::new(PkgTree { pkg: p, base: ino }), ino)
            }
            // A kind of name this apkg doesn't know how to serve.
            _ => return Err(errno(ENOENT)),
        })
    }

    fn ioctl(&self, cmd: u32, input: &[u8]) -> Result<Vec<u8>, i32> {
        // A query on a platform not opened yet downloads its index, as a
        // lookup with its suffix does: under the cache's lock.
        let _lock = match query_platform(input) {
            Some(ao) if ao != self.db.archos() && !self.db.subs().contains(&ao) => Some(
                lock_cache(&self.db.config().path).map_err(|e| e.raw_os_error().unwrap_or(EIO))?,
            ),
            _ => None,
        };
        ::apkg::provides::handle_ioctl(&self.db, cmd, input, input.len())
    }
}

/// The platform an apkg query names, if it names a valid one: its third
/// string (after the query and the resume key), from offset 8.
fn query_platform(input: &[u8]) -> Option<::apkg::ArchOs> {
    let mut strings = input.get(8..)?.split(|&b| b == 0);
    let platform = strings.nth(2)?;
    if platform.is_empty() {
        return None;
    }
    ::apkg::ArchOs::parse(std::str::from_utf8(platform).ok()?)
}

/// A package of the database. `base` is its symlink's inode; its local
/// inode `n` is `base + n`.
#[derive(Debug)]
struct PkgTree {
    pkg: Arc<::apkg::Package>,
    base: u64,
}

fn kind(k: ::apkg::FileKind) -> NodeKind {
    use ::apkg::FileKind as K;
    match k {
        K::File => NodeKind::File,
        K::Dir => NodeKind::Dir,
        K::Symlink => NodeKind::Symlink,
        K::CharDevice => NodeKind::CharDevice,
        K::BlockDevice => NodeKind::BlockDevice,
        K::Fifo => NodeKind::Fifo,
        K::Socket => NodeKind::Socket,
    }
}

impl Tree for PkgTree {
    fn name(&self) -> &str {
        self.pkg.name()
    }

    fn ino(&self) -> u64 {
        self.base
    }

    fn stat(&self, path: &str) -> io::Result<Attrs> {
        let a = self.pkg.stat(path).map_err(|e| to_io(&e))?;
        let kind = kind(a.kind);
        Ok(Attrs {
            kind,
            size: a.size,
            mode: a.mode(),
            uid: a.uid,
            gid: a.gid,
            inode: self.base + u64::from(a.ino),
            nlink: if kind == NodeKind::Dir { 2 } else { 1 },
            // A package (a squashfs image) records one time per node, in
            // whole seconds: when it was last modified.
            ..Attrs::at(kind, 0, super::Time::secs(i64::from(a.mtime)))
        })
    }

    fn read_dir(&self, path: &str) -> io::Result<Vec<DirEntry>> {
        let list = self.pkg.read_dir(path).map_err(|e| to_io(&e))?;
        Ok(list
            .into_iter()
            .map(|e| DirEntry {
                name: e.name,
                kind: kind(e.kind),
                inode: self.base + u64::from(e.ino),
            })
            .collect())
    }

    fn read_link(&self, path: &str) -> io::Result<String> {
        self.pkg.read_link(path).map_err(|e| to_io(&e))
    }

    fn read_at(&self, path: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        self.pkg.read_at(path, off, buf).map_err(|e| to_io(&e))
    }

    fn page_source(&self, path: &str) -> Option<Arc<dyn PageSource>> {
        Some(Arc::new(PkgFile {
            pkg: Arc::clone(&self.pkg),
            path: path.to_string(),
        }))
    }
}

/// A regular file of a package, as a [`PageSource`].
#[derive(Debug)]
struct PkgFile {
    pkg: Arc<::apkg::Package>,
    path: String,
}

impl PageSource for PkgFile {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        self.pkg
            .read_at(&self.path, off, buf)
            .map_err(|e| to_io(&e))
    }
}

/// A regular file of a package as the page cache reads it: from its
/// read-ahead ([`prefetch`]) where that has the bytes.
#[derive(Debug)]
struct Mapped {
    file: Arc<dyn PageSource>,
    ahead: Option<Arc<prefetch::Prefetch>>,
}

impl PageSource for Mapped {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(n) = self
            .ahead
            .as_ref()
            .and_then(|a| PKG_PAGE_AHEAD.time(|| a.take(off, buf)))
        {
            return Ok(n);
        }
        PKG_PAGE_READ.time(|| self.file.read_at(off, buf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A package as a list of `(path, contents)`; a path ending in `/` is a
    /// directory, contents starting with `->` a symlink.
    #[derive(Debug)]
    struct FakePkg {
        name: String,
        base: u64,
        files: Vec<(&'static str, &'static str)>,
        /// How many times a file was looked at (to check the memoizing).
        stats: Mutex<usize>,
        /// How many times a link was read.
        links: Mutex<usize>,
        /// How many times a directory was listed.
        lists: Mutex<usize>,
    }

    impl FakePkg {
        fn find(&self, path: &str) -> Option<(usize, &'static str, &'static str)> {
            if path == "/" {
                return Some((0, "/", ""));
            }
            self.files
                .iter()
                .enumerate()
                .find(|(_, (p, _))| p.trim_end_matches('/') == path)
                .map(|(i, (p, c))| (i + 1, *p, *c))
        }

        fn attrs(&self, path: &str) -> io::Result<Attrs> {
            let (i, p, c) = self.find(path).ok_or_else(|| errno(ENOENT))?;
            let (kind, mode) = if p.ends_with('/') {
                (NodeKind::Dir, 0o040_755)
            } else if c.starts_with("->") {
                (NodeKind::Symlink, 0o120_777)
            } else {
                (NodeKind::File, 0o100_644)
            };
            Ok(Attrs {
                kind,
                size: c.len() as u64,
                mode,
                inode: self.base + 1 + i as u64,
                ..dir_attrs(0)
            })
        }
    }

    impl Tree for FakePkg {
        fn name(&self) -> &str {
            &self.name
        }
        fn stat(&self, path: &str) -> io::Result<Attrs> {
            *self.stats.lock().unwrap() += 1;
            self.attrs(path)
        }
        fn read_dir(&self, path: &str) -> io::Result<Vec<DirEntry>> {
            *self.lists.lock().unwrap() += 1;
            let a = self.attrs(path)?;
            if a.kind != NodeKind::Dir {
                return Err(errno(20));
            }
            let prefix = if path == "/" {
                "/".to_string()
            } else {
                format!("{path}/")
            };
            Ok(self
                .files
                .iter()
                .filter_map(|(p, _)| {
                    let rest = p.strip_prefix(&prefix)?.trim_end_matches('/');
                    (!rest.is_empty() && !rest.contains('/')).then(|| {
                        let a = self.attrs(p.trim_end_matches('/')).unwrap();
                        DirEntry {
                            name: rest.to_string(),
                            kind: a.kind,
                            inode: a.inode,
                        }
                    })
                })
                .collect())
        }
        fn read_link(&self, path: &str) -> io::Result<String> {
            *self.links.lock().unwrap() += 1;
            let (_, _, c) = self.find(path).ok_or_else(|| errno(ENOENT))?;
            c.strip_prefix("->")
                .map(str::to_string)
                .ok_or_else(|| errno(EINVAL))
        }
        fn read_at(&self, path: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
            let (_, _, c) = self.find(path).ok_or_else(|| errno(ENOENT))?;
            let c = c.as_bytes();
            let start = (off as usize).min(c.len());
            let n = buf.len().min(c.len() - start);
            buf[..n].copy_from_slice(&c[start..start + n]);
            Ok(n)
        }
        fn page_source(&self, path: &str) -> Option<Arc<dyn PageSource>> {
            let (_, _, c) = self.find(path)?;
            Some(Arc::new(Bytes(Arc::new(c.as_bytes().to_vec()))))
        }
    }

    /// Two zlib versions: `sys-libs.zlib.libs` and `sys-libs.zlib.libs.1`
    /// resolve to the newest (1.3.1), `….1.2` to 1.2.13.
    #[derive(Debug)]
    struct FakeDb {
        pkgs: Vec<Arc<FakePkg>>,
        lookups: Mutex<usize>,
    }

    impl Source for FakeDb {
        fn lookup(&self, name: &str) -> io::Result<Top> {
            *self.lookups.lock().unwrap() += 1;
            if name == "ld.so.cache" {
                return Ok(Top::Ldso(Arc::new(b"ld.so-1.7.0".to_vec())));
            }
            if name == "broken.net.pkg" {
                return Err(errno(EIO));
            }
            let pick = |full: &str| {
                let p = self.pkgs.iter().find(|p| p.name == full).unwrap();
                Arc::clone(p) as Arc<dyn Tree>
            };
            Ok(match name {
                "sys-libs.zlib.libs.1.3.1.linux.amd64"
                | "sys-libs.zlib.libs.1.2.13.linux.amd64" => Top::Root(pick(name)),
                "sys-libs.zlib.libs"
                | "sys-libs.zlib.libs.1"
                | "sys-libs.zlib.libs.linux.amd64" => {
                    Top::Link(pick("sys-libs.zlib.libs.1.3.1.linux.amd64"), 1000)
                }
                "sys-libs.zlib.libs.1.2" => {
                    Top::Link(pick("sys-libs.zlib.libs.1.2.13.linux.amd64"), 2000)
                }
                _ => return Err(errno(ENOENT)),
            })
        }

        /// The query and the platform it was asked of, or `ENOTTY`.
        fn ioctl(&self, cmd: u32, input: &[u8]) -> Result<Vec<u8>, i32> {
            if !crate::fs::is_apkg_ioctl(cmd) {
                return Err(25);
            }
            let q = input[8..].split(|&b| b == 0).next().unwrap();
            let p = query_platform(input)
                .map(|p| p.to_string())
                .unwrap_or_default();
            Ok(format!("{}:{}@{p}", cmd & 0xff, String::from_utf8_lossy(q)).into_bytes())
        }
    }

    fn fake() -> (ApkgFs, Arc<FakePkg>) {
        let new = Arc::new(FakePkg {
            name: "sys-libs.zlib.libs.1.3.1.linux.amd64".into(),
            base: 1000,
            files: vec![
                ("/lib/", ""),
                ("/lib/libz.so.1.3.1", "\x7fELF new"),
                ("/lib/libz.so.1", "->libz.so.1.3.1"),
                ("/pkgconfig/", ""),
                ("/pkgconfig/zlib.pc", "Version: 1.3.1\n"),
            ],
            stats: Mutex::new(0),
            links: Mutex::new(0),
            lists: Mutex::new(0),
        });
        let old = Arc::new(FakePkg {
            name: "sys-libs.zlib.libs.1.2.13.linux.amd64".into(),
            base: 2000,
            files: vec![("/lib/", ""), ("/lib/libz.so.1.2.13", "\x7fELF old")],
            stats: Mutex::new(0),
            links: Mutex::new(0),
            lists: Mutex::new(0),
        });
        let db = FakeDb {
            pkgs: vec![Arc::clone(&new), old],
            lookups: Mutex::new(0),
        };
        (ApkgFs::with_source(Arc::new(db)), new)
    }

    fn read_all(fs: &mut ApkgFs, rel: &str) -> String {
        let mut buf = [0u8; 256];
        let n = fs.read_at(rel, 0, &mut buf).unwrap();
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }

    #[test]
    fn split_names_the_package_and_the_path_inside() {
        assert_eq!(split(""), ("", ""));
        assert_eq!(split("a.b"), ("a.b", ""));
        assert_eq!(split("a.b/"), ("a.b", ""));
        assert_eq!(split("a.b/bin/sh"), ("a.b", "bin/sh"));
        assert_eq!(split("/a.b/bin/"), ("a.b", "bin"));
        assert_eq!(abs(""), "/");
        assert_eq!(abs("bin/sh"), "/bin/sh");
    }

    #[test]
    fn root_is_a_directory_that_cannot_be_listed() {
        let (mut fs, _) = fake();
        let a = fs.stat("").unwrap();
        assert_eq!(a.kind, NodeKind::Dir);
        assert_eq!(a.inode, ROOT_INO);
        assert_eq!(fs.readdir("").unwrap_err().raw_os_error(), Some(EPERM));
        assert!(fs.read_only());
    }

    #[test]
    fn partial_name_is_a_symlink_to_the_resolved_full_name() {
        let (mut fs, _) = fake();
        for name in [
            "sys-libs.zlib.libs",
            "sys-libs.zlib.libs.1",
            "sys-libs.zlib.libs.linux.amd64",
        ] {
            let a = fs.stat(name).unwrap();
            assert_eq!(a.kind, NodeKind::Symlink, "{name}");
            assert_eq!(a.inode, 1000);
            assert_eq!(
                fs.readlink(name).unwrap(),
                "sys-libs.zlib.libs.1.3.1.linux.amd64"
            );
        }
        assert_eq!(
            fs.readlink("sys-libs.zlib.libs.1.2").unwrap(),
            "sys-libs.zlib.libs.1.2.13.linux.amd64"
        );
    }

    #[test]
    fn full_name_is_the_package_directory() {
        let (mut fs, _) = fake();
        let a = fs.stat("sys-libs.zlib.libs.1.3.1.linux.amd64").unwrap();
        assert_eq!(a.kind, NodeKind::Dir);
        assert_eq!(a.inode, 1001);
        let mut names: Vec<String> = fs
            .readdir("sys-libs.zlib.libs.1.3.1.linux.amd64")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        names.sort();
        assert_eq!(names, ["lib", "pkgconfig"]);
        assert_eq!(
            fs.readlink("sys-libs.zlib.libs.1.3.1.linux.amd64")
                .unwrap_err()
                .raw_os_error(),
            Some(EINVAL)
        );
    }

    #[test]
    fn partial_name_traversed_as_a_directory_is_the_package() {
        let (mut fs, _) = fake();
        let a = fs.stat("sys-libs.zlib.libs/lib/libz.so.1").unwrap();
        assert_eq!(a.kind, NodeKind::Symlink);
        assert_eq!(
            fs.readlink("sys-libs.zlib.libs/lib/libz.so.1").unwrap(),
            "libz.so.1.3.1"
        );
        assert_eq!(
            read_all(&mut fs, "sys-libs.zlib.libs/pkgconfig/zlib.pc"),
            "Version: 1.3.1\n"
        );
        assert_eq!(
            read_all(&mut fs, "sys-libs.zlib.libs.1.2/lib/libz.so.1.2.13"),
            "\x7fELF old"
        );
        let e = fs.readdir("sys-libs.zlib.libs/lib").unwrap();
        assert_eq!(e.len(), 2);
        // The same nodes, whichever name they were reached by.
        assert_eq!(
            fs.stat("sys-libs.zlib.libs/lib/libz.so.1.3.1")
                .unwrap()
                .inode,
            fs.stat("sys-libs.zlib.libs.1.3.1.linux.amd64/lib/libz.so.1.3.1")
                .unwrap()
                .inode
        );
    }

    #[test]
    fn misses_are_enoent_and_failures_are_not_remembered() {
        let (mut fs, _) = fake();
        assert!(fs.stat("nodots").is_none());
        assert!(fs.stat("no.such.package").is_none());
        assert!(fs.stat("sys-libs.zlib.libs/nope").is_none());
        assert_eq!(
            fs.readdir("no.such.package").unwrap_err().raw_os_error(),
            Some(ENOENT)
        );
        assert_eq!(
            fs.readdir("broken.net.pkg").unwrap_err().raw_os_error(),
            Some(EIO)
        );
        assert!(!fs.top.contains_key("broken.net.pkg"));
        assert!(matches!(fs.top.get("no.such.package"), Some(None)));
    }

    #[test]
    fn ld_so_cache_is_a_file() {
        let (mut fs, _) = fake();
        let a = fs.stat("ld.so.cache").unwrap();
        assert_eq!(a.kind, NodeKind::File);
        assert_eq!(a.size, 11);
        assert_eq!(a.inode, LDSO_INO);
        assert_eq!(read_all(&mut fs, "ld.so.cache"), "ld.so-1.7.0");
        let mut buf = [0u8; 4];
        assert_eq!(fs.read_at("ld.so.cache", 6, &mut buf).unwrap(), 4);
        assert_eq!(&buf, b"1.7.");
        assert_eq!(fs.read_at("ld.so.cache", 99, &mut buf).unwrap(), 0);
        assert!(fs.stat("ld.so.cache/x").is_none());
    }

    #[test]
    fn lookups_and_stats_are_memoized() {
        let (mut fs, pkg) = fake();
        for _ in 0..5 {
            fs.stat("sys-libs.zlib.libs/lib/libz.so.1.3.1").unwrap();
            assert!(fs.stat("sys-libs.zlib.libs/lib/missing").is_none());
        }
        assert_eq!(*pkg.stats.lock().unwrap(), 2);
        assert_eq!(fs.top.len(), 1);
    }

    #[test]
    fn links_are_memoized() {
        let (mut fs, pkg) = fake();
        for _ in 0..5 {
            assert_eq!(
                fs.readlink("sys-libs.zlib.libs/lib/libz.so.1").unwrap(),
                "libz.so.1.3.1"
            );
            assert_eq!(
                fs.readlink("sys-libs.zlib.libs/lib/libz.so.1.3.1")
                    .unwrap_err()
                    .raw_os_error(),
                Some(EINVAL)
            );
            assert_eq!(
                fs.readlink("sys-libs.zlib.libs/lib/nope")
                    .unwrap_err()
                    .raw_os_error(),
                Some(ENOENT)
            );
        }
        assert_eq!(*pkg.links.lock().unwrap(), 3);
        // The same package by its full name: what is known is shared.
        assert_eq!(
            fs.readlink("sys-libs.zlib.libs.1.3.1.linux.amd64/lib/libz.so.1")
                .unwrap(),
            "libz.so.1.3.1"
        );
        assert_eq!(*pkg.links.lock().unwrap(), 3);
    }

    #[test]
    fn nothing_is_looked_up_below_a_miss_or_a_file() {
        let (mut fs, pkg) = fake();
        assert!(fs.stat("sys-libs.zlib.libs/hwcaps").is_none());
        assert!(fs.stat("sys-libs.zlib.libs/lib/libz.so.1.3.1").is_some());
        assert_eq!(*pkg.stats.lock().unwrap(), 2);
        for p in [
            "sys-libs.zlib.libs/hwcaps/v3",
            "sys-libs.zlib.libs/hwcaps/v3/libz.so.1",
            "sys-libs.zlib.libs/lib/libz.so.1.3.1/x",
            "sys-libs.zlib.libs/lib/libz.so.1.3.1/x/y",
        ] {
            assert!(fs.stat(p).is_none(), "{p}");
        }
        assert_eq!(*pkg.stats.lock().unwrap(), 2);
        // A symlink is no answer: the package resolves it, not this.
        assert!(fs.stat("sys-libs.zlib.libs/lib/libz.so.1").is_some());
        assert!(fs.stat("sys-libs.zlib.libs/lib/libz.so.1/x").is_none());
        assert_eq!(*pkg.stats.lock().unwrap(), 4);
    }

    #[test]
    fn a_directory_missed_in_twice_is_listed_and_answers_misses() {
        let (mut fs, pkg) = fake();
        assert!(fs.stat("sys-libs.zlib.libs/lib").is_some());
        assert!(fs.stat("sys-libs.zlib.libs/lib/libc.so.6").is_none());
        assert_eq!(*pkg.lists.lock().unwrap(), 0);
        assert!(fs.stat("sys-libs.zlib.libs/lib/libm.so.6").is_none());
        assert_eq!(*pkg.lists.lock().unwrap(), 1);
        let asked = *pkg.stats.lock().unwrap();
        for p in ["libdl.so.2", "librt.so.1", "libpthread.so.0"] {
            assert!(fs.stat(&format!("sys-libs.zlib.libs/lib/{p}")).is_none());
        }
        assert_eq!(*pkg.stats.lock().unwrap(), asked);
        // Names it holds are still asked for (their attributes).
        let a = fs.stat("sys-libs.zlib.libs/lib/libz.so.1.3.1").unwrap();
        assert_eq!(a.kind, NodeKind::File);
        assert_eq!(*pkg.stats.lock().unwrap(), asked + 1);
        assert_eq!(*pkg.lists.lock().unwrap(), 1);
        // Only what is known to be a directory is listed.
        assert!(fs.stat("sys-libs.zlib.libs/a").is_none());
        assert!(fs.stat("sys-libs.zlib.libs/b").is_none());
        assert_eq!(*pkg.lists.lock().unwrap(), 1);
        assert!(fs.stat("sys-libs.zlib.libs.1.3.1.linux.amd64").is_some());
        assert!(fs.stat("sys-libs.zlib.libs/c").is_none());
        assert_eq!(*pkg.lists.lock().unwrap(), 2);
        assert!(fs.stat("sys-libs.zlib.libs/d").is_none());
        assert!(fs.stat("sys-libs.zlib.libs/pkgconfig").is_some());
        assert_eq!(*pkg.lists.lock().unwrap(), 2);
    }

    #[test]
    fn a_listed_directory_answers_misses() {
        let (mut fs, pkg) = fake();
        assert_eq!(fs.readdir("sys-libs.zlib.libs/lib").unwrap().len(), 2);
        assert!(fs.stat("sys-libs.zlib.libs/lib/libc.so.6").is_none());
        assert_eq!(*pkg.stats.lock().unwrap(), 0);
        assert!(fs.stat("sys-libs.zlib.libs/lib/libz.so.1").is_some());
        assert_eq!(*pkg.stats.lock().unwrap(), 1);
    }

    #[test]
    fn caches_are_bounded() {
        let (mut fs, _) = fake();
        for i in 0..CACHE_MAX + 10 {
            assert!(fs.stat(&format!("sys-libs.zlib.libs/f{i}")).is_none());
        }
        assert!(fs.entries <= CACHE_MAX);
        let known: usize = fs
            .known
            .values()
            .map(|k| {
                k.attrs.len() + k.links.len() + k.names.values().map(|n| n.len() + 1).sum::<usize>()
            })
            .sum();
        assert!(known <= CACHE_MAX, "{known}");
    }

    #[test]
    fn regular_files_are_page_sources() {
        let (mut fs, _) = fake();
        let mut buf = [0u8; 16];
        let src = fs
            .page_source("sys-libs.zlib.libs/lib/libz.so.1.3.1")
            .unwrap();
        let n = src.read_at(1, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"ELF new");
        let src = fs.page_source("ld.so.cache").unwrap();
        let n = src.read_at(0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"ld.so-1.7.0");
        for not_file in [
            "",
            "sys-libs.zlib.libs",
            "sys-libs.zlib.libs/lib",
            "sys-libs.zlib.libs/lib/libz.so.1",
            "sys-libs.zlib.libs/nope",
            "no.such.package/x",
        ] {
            assert!(fs.page_source(not_file).is_none(), "{not_file}");
        }
    }

    #[test]
    fn writes_are_refused() {
        let (mut fs, _) = fake();
        let erofs = Some(30);
        assert_eq!(
            fs.create("sys-libs.zlib.libs/x", 0o644)
                .unwrap_err()
                .raw_os_error(),
            erofs
        );
        assert_eq!(fs.mkdir("a.b", 0o755).unwrap_err().raw_os_error(), erofs);
        assert_eq!(
            fs.unlink("sys-libs.zlib.libs").unwrap_err().raw_os_error(),
            erofs
        );
    }

    /// A request's buffer: flags, then the query, key and platform.
    fn request(strings: &[&str]) -> Vec<u8> {
        let mut b = vec![0u8; 8];
        for s in strings {
            b.extend_from_slice(s.as_bytes());
            b.push(0);
        }
        b.resize(64, 0);
        b
    }

    #[test]
    fn queries_are_the_sources_on_any_node() {
        let (mut fs, _) = fake();
        let cmd = ::apkg::provides::ioc(::apkg::provides::IOC_PROVIDES, 64);
        assert_eq!(cmd, 0xc040_6101);
        assert!(crate::fs::is_apkg_ioctl(cmd));
        for rel in ["", "ld.so.cache", "sys-libs.zlib.libs/lib/libz.so.1"] {
            let h = fs.ioctl_handler(rel).expect(rel);
            assert_eq!(h.ioctl(cmd, &request(&["bin/sh"])).unwrap(), b"1:bin/sh@");
            assert_eq!(
                h.ioctl(cmd, &request(&["bin/sh", "", "linux.arm64"]))
                    .unwrap(),
                b"1:bin/sh@linux.arm64"
            );
        }
        // The root still can't be listed.
        assert_eq!(fs.readdir("").unwrap_err().raw_os_error(), Some(EPERM));
    }

    #[test]
    fn a_query_names_its_platform_third() {
        let ao = |s: &[&str]| query_platform(&request(s)).map(|p| p.to_string());
        assert_eq!(ao(&["bin/sh"]), None);
        assert_eq!(ao(&["bin/sh", "", ""]), None);
        assert_eq!(
            ao(&["bin/", "bin/a", "linux.386"]).as_deref(),
            Some("linux.386")
        );
        assert_eq!(ao(&["", "", "not a platform"]), None);
        assert_eq!(query_platform(&[0; 4]), None, "shorter than the header");
    }

    /// The real handler: requests not apkg's, malformed or too small are
    /// refused before the database is asked anything.
    #[test]
    fn the_database_handler_refuses_what_is_not_a_query() {
        use ::apkg::provides::{IOC_PROVIDES, handle_ioctl, ioc};
        // Any database will do: none of these reaches it.
        let dir = std::env::temp_dir().join(format!("nixvm-apkgioc-{}", std::process::id()));
        let mut cfg = ::apkg::Config::new("main", &dir);
        cfg.offline = true;
        cfg.unsigned = Some(dir.join("unsigned"));
        let _ = std::fs::create_dir_all(dir.join("unsigned"));
        let Ok(db) = ::apkg::Db::open(cfg) else {
            let _ = std::fs::remove_dir_all(&dir);
            eprintln!("skipping: no empty offline database could be opened");
            return;
        };
        let src = DbSource::new(db);
        let other = 0xc040_6201; // type 'b'
        assert_eq!(src.ioctl(other, &request(&["x"])), Err(25));
        let write_only = ioc(IOC_PROVIDES, 64) & !(1 << 31);
        assert_eq!(src.ioctl(write_only, &request(&["x"])), Err(25));
        // No NUL after the query.
        let cmd = ioc(IOC_PROVIDES, 64);
        assert_eq!(src.ioctl(cmd, &[b'x'; 64]), Err(22));
        assert_eq!(handle_ioctl(&src.db, cmd, &[b'x'; 64], 64), Err(22));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The 32-bit platform's libraries join `ld.so.cache` once its index is
    /// loaded, not before (opening it costs every run), and not twice.
    #[test]
    fn ld_so_cache_adds_the_32_bit_libraries_once_they_are_in_use() {
        ::apkg::set_quiet(true);
        let ao = |s| ::apkg::ArchOs::parse(s).unwrap();
        let dir = std::env::temp_dir().join(format!("nixvm-apkgcompat-{}", std::process::id()));
        let _ = std::fs::create_dir_all(dir.join("unsigned"));
        let open = |extra: &[::apkg::ArchOs]| {
            let mut cfg = ::apkg::Config::new("main", &dir);
            cfg.archos = ao("linux.amd64");
            cfg.offline = true;
            cfg.unsigned = Some(dir.join("unsigned"));
            cfg.ldso_extra = extra.to_vec();
            ::apkg::Db::open(cfg)
        };
        let Ok(db) = open(&[]) else {
            let _ = std::fs::remove_dir_all(&dir);
            eprintln!("skipping: no empty offline database could be opened");
            return;
        };
        let src = DbSource::new(db.clone());
        assert_eq!(compat_in_use(&db), None);
        let _ = src.ldso_cache();
        assert!(src.with_compat.get().is_none(), "nothing 32-bit in use");
        // A `….linux.386` lookup (or query) loads that index.
        db.sub(ao("linux.386"))
            .expect("an empty linux.386 database");
        assert_eq!(compat_in_use(&db), Some(ao("linux.386")));
        let _ = src.ldso_cache();
        assert!(src.with_compat.get().is_some(), "made with linux.386's");
        // A database that adds them itself is left to.
        let db = open(&[ao("linux.386")]).unwrap();
        assert_eq!(compat_in_use(&db), None);
        // arm64's is 32-bit ARM's.
        let mut cfg = db.config().clone();
        cfg.archos = ao("linux.arm64");
        cfg.ldso_extra.clear();
        let db = ::apkg::Db::open(cfg).unwrap();
        db.sub(ao("linux.arm")).unwrap();
        assert_eq!(compat_in_use(&db), Some(ao("linux.arm")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
