//! Open files, as the mount table keeps hold of them.
//!
//! Filesystems here answer by path ([`MountFs`](super::super::MountFs)), and
//! what the kernel holds of an open file is a path too — but a descriptor or
//! a mapping is of the file, not of the name it was opened by. An
//! [`OpenPath`] is that hold: *where the file is* (its filesystem, and its
//! path there), kept up to date by the mount table as it renames and removes
//! nodes, and the path that leads there in a mount namespace, worked out
//! again whenever the file or the mounts move. So
//!
//! - a rename or removal finds the open files it concerns by where they are,
//!   whichever way each side got there: through a symlinked directory,
//!   another mount of the filesystem, or another mount namespace;
//! - it reaches every holder at once, be it in the descriptor table of a task
//!   running on another CPU, in flight in a socket, or a mapping whose
//!   descriptor is closed;
//! - a file mounted over, or on a filesystem unmounted since, is reached
//!   through a mount no guest path can name (as a lazy unmount leaves one).
//!
//! A file that has lost its last name must have been moved to a hidden one to
//! go on being used: that is the kernel's doing (`kernel::orphan`), which asks
//! [`MountTable::is_open`] first. What is removed regardless (a directory)
//! keeps only the attributes it had.

use std::any::Any;
use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use super::{
    DETACHED_MARK, GLOBAL_DIR, Mount, MountTable, SharedFs, detached_root, enoent, fs_key,
    normalize, path_has_prefix, path_strip, rel_below,
};
use crate::fs::{Attrs, MountFs};

/// An open file (or directory), wherever it has been moved to since. A clone is
/// another hold of the same.
#[derive(Clone)]
pub struct OpenPath(Arc<Open>);

struct Open {
    at: Mutex<At>,
    /// What goes when this does ([`OpenPath::keep`]).
    kept: OnceLock<Arc<dyn Any + Send + Sync>>,
}

#[derive(Clone)]
struct At {
    /// The path that leads to the file in mount namespace `ns`.
    path: Arc<str>,
    ns: u32,
    /// The mount it goes through ([`Mount::id`]), what that shows of its
    /// filesystem, and whether it is read-only.
    mount: u64,
    subdir: String,
    read_only: bool,
    /// Its filesystem and its path there; `None` for a bare name, and once
    /// removed.
    place: Option<(SharedFs, String)>,
    /// What it was when it was removed.
    removed: Option<Attrs>,
    /// The directory it was removed from, and its name there: where `..` of a
    /// removed directory leads.
    parent: Option<(OpenPath, String)>,
    /// Its path from before something was mounted over it (or a directory
    /// above it): `path` is through a hidden mount until that is off again.
    covered: Option<Arc<str>>,
}

impl OpenPath {
    /// The root directory of a mount namespace, by its name: whatever is
    /// mounted there.
    #[must_use]
    pub fn root() -> Self {
        static ROOT: OnceLock<OpenPath> = OnceLock::new();
        ROOT.get_or_init(|| "/".into()).clone()
    }

    /// A directory that was at `path` when it was removed, and was `attrs`.
    #[must_use]
    pub fn gone(path: &str, attrs: Attrs) -> Self {
        let open = Self::from(path);
        open.0.at.lock().unwrap().removed = Some(attrs);
        open
    }

    /// The path the file is at now.
    #[must_use]
    pub fn get(&self) -> Arc<str> {
        let at = self.0.at.lock().unwrap();
        match &at.parent {
            Some((dir, name)) => join(dir.get().trim_end_matches('/'), name).into(),
            None => Arc::clone(&at.path),
        }
    }

    /// The directory it was removed from, if it has been: where its `..` leads.
    #[must_use]
    pub fn parent(&self) -> Option<Self> {
        let at = self.0.at.lock().unwrap();
        at.parent.as_ref().map(|(dir, _)| dir.clone())
    }

    /// The attributes it had when it was removed, if it has been.
    #[must_use]
    pub fn removed(&self) -> Option<Attrs> {
        self.0.at.lock().unwrap().removed.clone()
    }

    /// Keep `guard` for as long as any clone of this, or a hold of the same
    /// file made of it ([`MountTable::open_in`]), is left. (Only the first.)
    pub(crate) fn keep(&self, guard: Arc<dyn Any + Send + Sync>) {
        let _ = self.0.kept.set(guard);
    }

    /// The mount namespace its path is in.
    #[must_use]
    pub fn ns(&self) -> u32 {
        self.0.at.lock().unwrap().ns
    }

    /// The path it is known by while something is mounted over it.
    #[must_use]
    pub fn covered(&self) -> Option<Arc<str>> {
        self.0.at.lock().unwrap().covered.clone()
    }

    /// `path` is what [`Self::covered`] says from now on.
    pub fn cover(&self, path: &str) {
        self.0.at.lock().unwrap().covered = Some(path.into());
    }

    /// Its path in its mount namespace as the guest is told it: with
    /// `(unreachable)` before the path in the mount it is on when no path
    /// leads to that, as Linux does.
    #[must_use]
    pub fn shown(&self) -> String {
        if let Some(path) = self.covered() {
            return path.to_string();
        }
        let path = self.get();
        match detached_root(&path) {
            Some(root) if path.len() == root.len() => "(unreachable)/".to_string(),
            Some(root) => format!("(unreachable){}", &path[root.len()..]),
            None => path.to_string(),
        }
    }

    fn place(&self) -> Option<(SharedFs, String)> {
        self.0.at.lock().unwrap().place.clone()
    }
}

/// No file, by no name.
impl Default for OpenPath {
    fn default() -> Self {
        static NONE: OnceLock<OpenPath> = OnceLock::new();
        NONE.get_or_init(|| "".into()).clone()
    }
}

/// A bare name, which follows nothing: of no file in any mount table.
impl From<&str> for OpenPath {
    fn from(path: &str) -> Self {
        Self(Arc::new(Open {
            at: Mutex::new(At {
                path: path.into(),
                ns: 0,
                mount: 0,
                subdir: String::new(),
                read_only: false,
                place: None,
                removed: None,
                parent: None,
                covered: None,
            }),
            kept: OnceLock::new(),
        }))
    }
}

impl std::fmt::Display for OpenPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.get())
    }
}

impl std::fmt::Debug for OpenPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.get())
    }
}

/// Which filesystem ([`fs_key`]), and where in it.
type PlaceKey = (usize, String);

/// Every open file, by where it is.
#[derive(Default)]
pub(super) struct OpenFiles {
    at: BTreeMap<PlaceKey, Vec<Weak<Open>>>,
    /// Look for the entries of files closed since once there are this many.
    sweep_at: usize,
}

impl std::fmt::Debug for OpenFiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenFiles")
            .field("places", &self.at.len())
            .finish_non_exhaustive()
    }
}

impl OpenFiles {
    fn add(&mut self, key: PlaceKey, open: &Arc<Open>) {
        if self.at.len() >= self.sweep_at.max(64) {
            self.at.retain(|_, opens| {
                opens.retain(|o| o.strong_count() > 0);
                !opens.is_empty()
            });
            self.sweep_at = self.at.len() * 2;
        }
        let opens = self.at.entry(key).or_default();
        opens.retain(|o| o.strong_count() > 0);
        opens.push(Arc::downgrade(open));
    }

    fn live(&self) -> Vec<Arc<Open>> {
        self.at
            .values()
            .flatten()
            .filter_map(Weak::upgrade)
            .collect()
    }

    /// Take out the open files at `rel` of filesystem `fs`, and with
    /// `below` those under it.
    fn take(&mut self, fs: usize, rel: &str, below: bool) -> Vec<(String, Vec<Arc<Open>>)> {
        let mut keys = Vec::new();
        let at = (fs, rel.to_string());
        if self.at.contains_key(&at) {
            keys.push(at);
        }
        if below {
            // ('0' is what comes after '/'.)
            let under = (fs, format!("{rel}/"))..(fs, format!("{rel}0"));
            keys.extend(self.at.range(under).map(|(k, _)| k.clone()));
        }
        keys.into_iter()
            .map(|k| {
                let opens = self.at.remove(&k).unwrap_or_default();
                (k.1, opens.iter().filter_map(Weak::upgrade).collect())
            })
            .collect()
    }
}

impl MountTable {
    /// Take hold of the file at `abs_path` (its final component not
    /// followed), in the current mount namespace.
    pub fn open_path(&mut self, abs_path: &str) -> OpenPath {
        let open = OpenPath::from(abs_path);
        self.hold(&open);
        open
    }

    /// Make `name`, a bare one so far, a hold of the file it names
    /// ([`Self::open_path`]).
    pub fn hold(&mut self, name: &OpenPath) {
        let s = self.lookup(&name.get());
        let r = &self.resolved[s];
        let Some(i) = r.mount else {
            return;
        };
        let m = self.mount_ref(i);
        let key = (fs_key(m), r.rel.clone());
        *name.0.at.lock().unwrap() = At {
            path: r.canon.as_str().into(),
            ns: self.current,
            mount: m.id,
            subdir: m.subdir.clone(),
            read_only: m.read_only,
            place: Some((Arc::clone(&m.fs), r.rel.clone())),
            removed: None,
            parent: None,
            covered: None,
        };
        self.open.add(key, &name.0);
    }

    /// Take hold of the directory at `abs_path`, for a task that is to work in
    /// it. The root is a name still ([`OpenPath::root`]), and a directory
    /// come to through a hidden mount is found through another if one shows
    /// it (`..` from a directory mounted over).
    pub fn open_dir(&mut self, abs_path: &str) -> OpenPath {
        if normalize(abs_path) == "/" {
            return OpenPath::root();
        }
        let open = self.open_path(abs_path);
        let Some((fs, rel)) = open.place() else {
            return open;
        };
        if detached_root(&open.get()).is_none() {
            return open;
        }
        let seen = self.mounts.iter().rev().find_map(|m| {
            let path = through(m, &fs, &rel).filter(|p| detached_root(p).is_none())?;
            let i = leads(&self.mounts, &fs, &rel, &path)?;
            Some((path, i))
        });
        match seen {
            Some((path, _)) if path == "/" => return OpenPath::root(),
            Some((path, i)) => {
                let m = &self.mounts[i];
                let mut at = open.0.at.lock().unwrap();
                at.mount = m.id;
                at.subdir.clone_from(&m.subdir);
                at.read_only = m.read_only;
                at.path = path.into();
            }
            None => {}
        }
        open
    }

    /// A hold of the same file for the tasks of mount namespace `ns`, whose
    /// mounts may lead to it another way from now on.
    pub fn open_in(&mut self, file: &OpenPath, ns: u32) -> OpenPath {
        let at = At {
            ns,
            ..file.0.at.lock().unwrap().clone()
        };
        let key = at
            .place
            .as_ref()
            .map(|(fs, rel)| (Arc::as_ptr(fs).cast::<()>() as usize, rel.clone()));
        let open = Arc::new(Open {
            at: Mutex::new(at),
            kept: file.0.kept.clone(),
        });
        if let Some(key) = key {
            self.reach(&open, false);
            self.open.add(key, &open);
        }
        OpenPath(open)
    }

    /// Whether anything has the file at `abs_path` open.
    pub fn is_open(&mut self, abs_path: &str) -> bool {
        let s = self.lookup(abs_path);
        let r = &self.resolved[s];
        let Some(i) = r.mount else {
            return false;
        };
        let key = (fs_key(self.mount_ref(i)), r.rel.clone());
        self.holds(&key) > 0
    }

    /// Whether `file` is what `abs_path` names.
    pub fn is_at(&mut self, file: &OpenPath, abs_path: &str) -> bool {
        let s = self.lookup(abs_path);
        let r = &self.resolved[s];
        let (Some(i), Some((fs, rel))) = (r.mount, file.place()) else {
            return false;
        };
        Arc::ptr_eq(&self.mount_ref(i).fs, &fs) && r.rel == rel
    }

    /// Whether anything but `file` itself (and its clones) has that file open.
    #[must_use]
    pub fn is_open_elsewhere(&self, file: &OpenPath) -> bool {
        file.place()
            .is_some_and(|(fs, rel)| self.holds(&(Arc::as_ptr(&fs).cast::<()>() as usize, rel)) > 1)
    }

    fn holds(&self, key: &PlaceKey) -> usize {
        self.open
            .at
            .get(key)
            .map_or(0, |v| v.iter().filter(|o| o.strong_count() > 0).count())
    }

    /// `stat` of an open file, wherever it is.
    pub fn stat_open(&mut self, file: &OpenPath) -> Option<Attrs> {
        let Some((fs, rel)) = file.place() else {
            return file.removed();
        };
        let mut a = fs.lock().unwrap().stat(&rel)?;
        let key = Arc::as_ptr(&fs).cast::<()>() as usize;
        a.dev = self.devs.get(&key).copied().unwrap_or(1);
        Some(a)
    }

    /// Read an open file, wherever it is.
    pub fn read_open(&mut self, file: &OpenPath, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        let (fs, rel) = file.place().ok_or_else(enoent)?;
        with(&fs, |fs| fs.read_at(&rel, off, buf))
    }

    /// Write an open file, wherever it is: whoever holds it was let write it
    /// when it was opened.
    pub fn write_open(&mut self, file: &OpenPath, off: u64, buf: &[u8]) -> io::Result<usize> {
        let (fs, rel) = file.place().ok_or_else(enoent)?;
        with(&fs, |fs| fs.write_at(&rel, off, buf))
    }

    /// Remove the file `file` is, wherever it is.
    pub fn unlink_open(&mut self, file: &OpenPath) -> io::Result<()> {
        self.forget_resolved();
        let (fs, rel) = file.place().ok_or_else(enoent)?;
        with(&fs, |fs| fs.unlink(&rel))
    }

    /// The node at `from` of filesystem `fs` is at `to` now, and what is
    /// under it with it: the open files there go along, and so do the mounts
    /// that show it (a bind mount is of the directory, not of its name).
    pub(super) fn open_moved(&mut self, fs: &SharedFs, from: &str, to: &str) {
        let key = Arc::as_ptr(fs).cast::<()>() as usize;
        let parked = self.parked.values_mut().flatten();
        for m in self.mounts.iter_mut().chain(parked) {
            if !m.subdir.is_empty()
                && Arc::ptr_eq(&m.fs, fs)
                && let Some(below) = path_strip(&m.subdir, from)
            {
                m.subdir = join(to, &below);
            }
        }
        for (rel, opens) in self.open.take(key, from, true) {
            let now = format!("{to}{}", &rel[from.len()..]);
            for open in &opens {
                {
                    let mut at = open.at.lock().unwrap();
                    at.place = Some((Arc::clone(fs), now.clone()));
                    if let Some(below) =
                        path_strip(&at.subdir, from).filter(|_| !at.subdir.is_empty())
                    {
                        at.subdir = join(to, &below);
                    }
                }
                self.reach(open, true);
                self.open.add((key, now.clone()), open);
            }
        }
    }

    /// The node at `rel` of filesystem `fs`, which was `attrs`, is gone:
    /// what still has it open has only that left of it, and doesn't have
    /// whatever takes its name next.
    pub(super) fn open_removed(&mut self, fs: &SharedFs, rel: &str, attrs: Option<&Attrs>) {
        let key = Arc::as_ptr(fs).cast::<()>() as usize;
        let dev = self.devs.get(&key).copied().unwrap_or(1);
        for (_, opens) in self.open.take(key, rel, false) {
            for open in opens {
                let mut at = open.at.lock().unwrap();
                at.parent = self.hold_parent(&at, fs, rel);
                at.place = None;
                at.path = format!("{}{REMOVED}", at.path).into();
                at.removed = attrs.map(|a| Attrs {
                    nlink: 0,
                    dev,
                    ..a.clone()
                });
            }
        }
    }

    /// A hold of the directory the node at `rel` of filesystem `fs` is in, for
    /// one that was open as `at` says, and what the node is called there once
    /// removed. `None` for the root of what its mount shows.
    fn hold_parent(&mut self, at: &At, fs: &SharedFs, rel: &str) -> Option<(OpenPath, String)> {
        let (dir, name) = rel.rsplit_once('/').unwrap_or(("", rel));
        path_strip(dir, &at.subdir)?;
        let path = at.path.rsplit_once('/')?.0;
        let open = Arc::new(Open {
            at: Mutex::new(At {
                path: if path.is_empty() { "/" } else { path }.into(),
                place: Some((Arc::clone(fs), dir.to_string())),
                covered: None,
                ..at.clone()
            }),
            kept: OnceLock::new(),
        });
        let key = (Arc::as_ptr(fs).cast::<()>() as usize, dir.to_string());
        self.open.add(key, &open);
        Some((OpenPath(open), format!("{name}{REMOVED}")))
    }

    /// Whether anything has the node at `rel` of filesystem `fs` open.
    pub(super) fn holds_at(&self, fs: &SharedFs, rel: &str) -> bool {
        self.holds(&(Arc::as_ptr(fs).cast::<()>() as usize, rel.to_string())) > 0
    }

    /// The mounts have changed: find the way to each open file again.
    pub(super) fn open_remounted(&mut self) {
        for open in self.open.live() {
            self.reach(&open, false);
        }
    }

    /// The paths of every open file: what hidden mounts are kept for.
    pub(super) fn open_paths(&self) -> Vec<Arc<str>> {
        self.open
            .live()
            .iter()
            .map(|o| Arc::clone(&o.at.lock().unwrap().path))
            .collect()
    }

    /// Give `open` the path that leads to its file in its mount namespace
    /// now: through the mount it was opened through, another of the same
    /// filesystem, or a hidden one made for it. Unless the file has `moved`,
    /// a path that still leads there stays.
    fn reach(&mut self, open: &Arc<Open>, moved: bool) {
        let mut at = open.at.lock().unwrap();
        let Some((fs, rel)) = at.place.clone() else {
            return;
        };
        if path_has_prefix(&at.path, GLOBAL_DIR) {
            return;
        }
        let list = if at.ns == self.current {
            &mut self.mounts
        } else if let Some(list) = self.parked.get_mut(&at.ns) {
            list
        } else {
            return; // a namespace nobody is in any more
        };
        if moved {
            at.covered = None;
        } else if let Some(path) = at.covered.clone()
            && let Some(i) = leads(list, &fs, &rel, &path)
        {
            at.mount = list[i].id;
            at.subdir.clone_from(&list[i].subdir);
            at.path = path;
            at.covered = None;
            return;
        }
        if !moved && leads(list, &fs, &rel, &at.path).is_some() {
            return;
        }
        // The one it was opened through first, then those as writable.
        let own = list.iter().filter(|m| m.id == at.mount);
        let others = list
            .iter()
            .rev()
            .filter(|m| m.id != at.mount && m.read_only == at.read_only);
        let found = own
            .chain(others)
            .filter_map(|m| through(m, &fs, &rel))
            .find_map(|p| leads(list, &fs, &rel, &p).map(|i| (p, i)));
        // Where it still is, though a mount hides it.
        let covered = list
            .iter()
            .find(|m| m.id == at.mount && detached_root(&m.point).is_none())
            .and_then(|m| through(m, &fs, &rel));
        if let Some(path) = covered {
            at.covered = Some(path.into());
        }
        if let Some((path, i)) = found {
            let m = &list[i];
            at.mount = m.id;
            at.subdir.clone_from(&m.subdir);
            if detached_root(&path).is_none() {
                at.covered = None;
            }
            at.path = path.into();
            return;
        }
        // Nothing shows it: a mount of its own, of what its mount showed of
        // the filesystem — or, moved out of that, of the file alone, so that
        // `..` from a directory leads no further than it did.
        let hidden = format!("/{DETACHED_MARK}{}", self.detached);
        self.detached += 1;
        let (subdir, point, path) = if let Some(below) = path_strip(&rel, &at.subdir) {
            let path = normalize(&format!("{hidden}/{below}"));
            (at.subdir.clone(), hidden, path)
        } else {
            // (Its last name says what it is: `.nixvm-orphan-N`.)
            let name = rel.rsplit('/').next().unwrap_or_default();
            let point = format!("{hidden}/{name}");
            (rel, point.clone(), point)
        };
        let m = Mount {
            subdir: subdir.clone(),
            guest: true,
            read_only: at.read_only,
            ..Mount::of(point, fs)
        };
        at.mount = m.id;
        at.subdir = subdir;
        at.path = path.into();
        list.push(m);
        drop(at);
        self.forget_resolved();
    }
}

/// The path to the node at `rel` of filesystem `fs` through mount `m`, if
/// that shows it.
fn through(m: &Mount, fs: &SharedFs, rel: &str) -> Option<String> {
    if !Arc::ptr_eq(&m.fs, fs) {
        return None;
    }
    let below = path_strip(rel, &m.subdir)?;
    Some(normalize(&format!("{}/{below}", m.point)))
}

/// The mount of `list` that `path` goes through, if that leads to the node at
/// `rel` of filesystem `fs`.
fn leads(list: &[Mount], fs: &SharedFs, rel: &str, path: &str) -> Option<usize> {
    MountTable::owner(list, path).filter(|&i| {
        let m = &list[i];
        Arc::ptr_eq(&m.fs, fs) && m.fs_path(rel_below(path, &m.point)) == rel
    })
}

/// What `/proc/<pid>/fd` calls a removed node ends in.
const REMOVED: &str = " (deleted)";

fn with<T>(fs: &SharedFs, f: impl FnOnce(&mut dyn MountFs) -> T) -> T {
    f(&mut **fs.lock().unwrap())
}

fn join(dir: &str, below: &str) -> String {
    if below.is_empty() {
        dir.to_string()
    } else {
        format!("{dir}/{below}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::TmpFs;

    /// A table with `/` and, on another filesystem, `/m` with `/m/d/f`.
    fn table() -> MountTable {
        let mut t = MountTable::new();
        t.mount("/", Box::new(TmpFs::new()));
        t.mkdir("/m", 0o755).unwrap();
        t.mkdir("/b", 0o755).unwrap();
        t.mount_guest("/m", Box::new(TmpFs::new()));
        t.mkdir("/m/d", 0o755).unwrap();
        t.create("/m/d/f", 0o600).unwrap();
        t.write_at("/m/d/f", 0, b"file").unwrap();
        t
    }

    /// Whether `file`'s path leads to it, by the path and by where it is.
    #[track_caller]
    fn check(t: &mut MountTable, file: &OpenPath, path: &str) {
        assert_eq!(&*file.get(), path);
        leads(t, file);
    }

    #[track_caller]
    fn leads(t: &mut MountTable, file: &OpenPath) {
        let mut b = [0; 4];
        assert_eq!(t.read_open(file, 0, &mut b).unwrap(), 4);
        assert_eq!(&b, b"file");
        b = [0; 4];
        assert_eq!(t.read_at(&file.get(), 0, &mut b).unwrap(), 4, "{file}");
        assert_eq!(&b, b"file");
    }

    #[test]
    fn a_rename_takes_what_is_open_along_by_whatever_mount() {
        let mut t = table();
        t.bind("/m/d", "/b", false).unwrap();
        let a = t.open_path("/m/d/f");
        let b = t.open_path("/b/f");
        t.rename("/b/f", "/b/g").unwrap();
        check(&mut t, &a, "/m/d/g");
        check(&mut t, &b, "/b/g");
        // The directory: the bind mount is of it still.
        t.rename("/m/d", "/m/e").unwrap();
        check(&mut t, &a, "/m/e/g");
        check(&mut t, &b, "/b/g");
        // Out of what the bind mount shows: reached another way.
        t.rename("/m/e/g", "/m/out").unwrap();
        check(&mut t, &a, "/m/out");
        check(&mut t, &b, "/m/out");
        assert!(t.is_open("/m/out") && !t.is_open("/m/e/g"));
        drop(a);
        assert!(!t.is_open_elsewhere(&b));
        drop(b);
        assert!(!t.is_open("/m/out"));
    }

    /// Names that only begin alike aren't under a renamed directory.
    #[test]
    fn a_rename_leaves_the_neighbours_alone() {
        let mut t = table();
        for d in ["/m/d-", "/m/d0"] {
            t.mkdir(d, 0o755).unwrap();
            t.create(&format!("{d}/f"), 0o600).unwrap();
            t.write_at(&format!("{d}/f"), 0, b"file").unwrap();
        }
        let held = ["/m/d-/f", "/m/d/f", "/m/d0/f"].map(|p| t.open_path(p));
        t.rename("/m/d", "/m/x").unwrap();
        check(&mut t, &held[0], "/m/d-/f");
        check(&mut t, &held[1], "/m/x/f");
        check(&mut t, &held[2], "/m/d0/f");
    }

    #[test]
    fn a_name_taken_over_is_not_the_open_files() {
        let mut t = table();
        let ino = t.stat("/m/d/f").unwrap().inode;
        let f = t.open_path("/m/d/f");
        t.create("/m/new", 0o600).unwrap();
        t.write_at("/m/new", 0, b"new!").unwrap();
        t.rename("/m/new", "/m/d/f").unwrap();
        // (The kernel keeps such a file under a hidden name first.)
        assert_eq!(f.removed().map(|a| (a.inode, a.nlink)), Some((ino, 0)));
        assert!(t.write_open(&f, 0, b"lost").is_err());
        assert!(t.stat(&f.get()).is_none());
        let mut b = [0; 4];
        t.read_at("/m/d/f", 0, &mut b).unwrap();
        assert_eq!(&b, b"new!");
        // So too for a directory removed, and one made in its place.
        t.mkdir("/m/dir", 0o755).unwrap();
        let d = t.open_path("/m/dir");
        t.rmdir("/m/dir").unwrap();
        t.mkdir("/m/dir", 0o755).unwrap();
        assert!(d.removed().is_some() && t.stat(&d.get()).is_none());
        assert!(!t.is_open("/m/dir"));
    }

    #[test]
    fn a_mount_over_it_or_unmounted_leaves_the_open_file_reachable() {
        let mut t = table();
        let f = t.open_path("/m/d/f");
        t.mount_guest("/m", Box::new(TmpFs::new()));
        t.mkdir("/m/d", 0o755).unwrap();
        t.create("/m/d/f", 0o600).unwrap();
        leads(&mut t, &f);
        assert_ne!(&*f.get(), "/m/d/f");
        // Neither goes while it's open, by a table's count or the caller's.
        t.unmount("/m", true).unwrap();
        t.unmount("/m", true).unwrap();
        t.collect_detached(&[]);
        leads(&mut t, &f);
        let n = t.mounts.len();
        drop(f);
        t.collect_detached(&[]);
        assert!(t.mounts.len() < n);
    }

    #[test]
    fn a_directory_mounted_over_keeps_its_name() {
        let mut t = table();
        let d = t.open_dir("/m/d");
        t.mount_guest("/m", Box::new(TmpFs::new()));
        assert_ne!(&*d.get(), "/m/d");
        assert_eq!(d.shown(), "/m/d");
        assert!(t.stat(&format!("{}/f", d.get())).is_some());
        // Unmounted, it's reached by that name again.
        t.unmount("/m", true).unwrap();
        assert_eq!((&*d.get(), d.covered()), ("/m/d", None));
        // Its own mount taken off, by none.
        t.unmount("/m", true).unwrap();
        assert_eq!(d.shown(), "(unreachable)/d");
        assert!(t.stat(&format!("{}/f", d.get())).is_some());
    }

    #[test]
    fn a_removed_directory_knows_its_parent() {
        let mut t = table();
        t.mkdir("/m/d/e", 0o755).unwrap();
        let e = t.open_dir("/m/d/e");
        t.rmdir("/m/d/e").unwrap();
        assert_eq!(&*e.get(), "/m/d/e (deleted)");
        t.rename("/m/d", "/m/x").unwrap();
        assert_eq!(&*e.get(), "/m/x/e (deleted)");
        assert_eq!(t.resolve_dotdot(&e.get(), ".."), "/m/x");
        assert!(t.stat(&e.get()).is_none() && e.removed().is_some());
    }

    #[test]
    fn a_namespaces_own_hold_follows_its_own_mounts() {
        let mut t = table();
        let f = t.open_path("/m/d/f");
        t.copy_namespace(0, 1, false);
        let g = t.open_in(&f, 1);
        t.enter(1, "/");
        t.unmount("/m", true).unwrap();
        leads(&mut t, &g);
        t.enter(0, "/");
        check(&mut t, &f, "/m/d/f");
        // Renamed in one, it's found in the other too.
        t.rename("/m/d/f", "/m/f").unwrap();
        check(&mut t, &f, "/m/f");
        t.enter(1, "/");
        leads(&mut t, &g);
    }
}
