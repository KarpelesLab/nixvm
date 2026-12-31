//! Copy-on-write overlay filesystem.
//!
//! Presents a merged view of a read-only `lower` (e.g. the squashfs root) and a
//! writable `upper`. Reads prefer the upper and fall through to the lower; the
//! first write to a lower-only path *copies it up* into the upper; deletions
//! record a *whiteout* that hides the lower entry. The lower is never modified.
//!
//! With a [`TmpFs`](super::TmpFs) upper, `/` is mutable but ephemeral. With an
//! upper that outlives the guest — a host directory, see
//! [`Overlay::persistent`] — what one guest installs is there for the next.
//!
//! ## What the upper layer holds
//!
//! The upper is an ordinary filesystem tree: files written or copied up, at
//! their paths. What the overlay itself needs to remember is kept in the same
//! tree as empty marker files, in the AUFS / OCI-layer convention (no device
//! nodes, no extended attributes, so any host directory can hold them):
//!
//! * **whiteout** — `dir/.wh.<name>` says that the lower layer's `dir/<name>`
//!   was deleted and is hidden. It is written only when there is a lower entry
//!   to hide.
//! * **opaque directory** — `dir/.wh..wh..opq` says that nothing of the lower
//!   layer's `dir` shows through: `dir` was deleted and made again, or a
//!   directory was renamed onto it.
//! * **lock** — `.wh..wh..lock` at the top of a persistent upper, held while a
//!   guest uses it (see [`Overlay::persistent`]).
//!
//! Every name starting with `.wh.` belongs to the overlay: the guest sees none
//! of them in the upper, and cannot create one (`EPERM`). An upper written this
//! way reads the same as a Docker image layer, and can be inspected — or
//! repaired — with ordinary tools on the host.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use super::{Attrs, DirEntry, MountFs, NodeKind};

pub(super) mod guest;

/// High bit set on an upper-layer inode so it can never collide with a
/// lower-layer one. The upper (tmpfs, inodes from 2) and the lower (squashfs,
/// its own image inodes) each start numbering low, so without this an
/// apk-installed file and a base-image file share an inode number — and since
/// every node reports the same `st_dev`, `(dev, ino)` collides. musl's dynamic
/// linker dedups already-loaded libraries by `(dev, ino)`, so a collision made
/// it skip loading a library (e.g. libbrotlicommon), and the symbols it
/// exported went "not found" — which is what stopped `node` from starting.
const UPPER_INODE_TAG: u64 = 1 << 63;

/// The prefix of every name the overlay keeps for itself in the upper layer.
pub const MARKER_PREFIX: &str = ".wh.";
/// The marker that makes a directory opaque.
pub const OPAQUE_MARKER: &str = ".wh..wh..opq";
/// The lock file at the top of a persistent upper.
pub const LOCK_MARKER: &str = ".wh..wh..lock";

/// The type bits of the nodes a copy-up makes with `mknod`.
const S_IFIFO: u32 = 0o010_000;
const S_IFCHR: u32 = 0o020_000;
const S_IFBLK: u32 = 0o060_000;
const S_IFSOCK: u32 = 0o140_000;

/// Tag an upper-layer node's inode as distinct from the lower layer's.
fn tag_upper(mut a: Attrs) -> Attrs {
    a.inode |= UPPER_INODE_TAG;
    a
}

/// What the upper layer's markers say about one directory.
#[derive(Debug, Default)]
struct DirMarks {
    /// Names of the lower layer's entries hidden by a whiteout.
    whiteouts: BTreeSet<String>,
    /// Nothing of the lower layer's directory shows.
    opaque: bool,
}

/// Which layer a path's node is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layer {
    Upper,
    Lower,
}

#[derive(Debug)]
pub struct Overlay {
    upper: Box<dyn MountFs>,
    lower: Box<dyn MountFs>,
    /// The upper layer's markers, read per directory on first use and kept in
    /// step with every change the overlay makes. The overlay is the upper's
    /// only writer while it is mounted, so this never goes stale.
    marks: BTreeMap<String, DirMarks>,
    /// A persistent upper's lock, held for as long as this overlay exists.
    _lock: Option<std::fs::File>,
    /// For guest mounts, lower directories in priority order, then the
    /// upper directory if present. Each layer holds the owning Arc.
    guest: Option<guest::Layers>,
    /// Who is told that a copy-up gave a node its upper layer's inode
    /// number, and the device this overlay is (see [`super::NodeMoves`]).
    moves: Option<(u64, std::sync::Arc<dyn super::NodeMoves>)>,
}

impl Overlay {
    /// Build an overlay with `upper` (writable) over `lower` (read-only).
    ///
    /// `upper` may already hold a previous overlay's work — its files,
    /// whiteouts and opaque markers (see the [module docs](self)) — which is
    /// then what the merged view starts from.
    #[must_use]
    pub fn new(lower: Box<dyn MountFs>, upper: Box<dyn MountFs>) -> Self {
        Self::with_lock(lower, upper, None)
    }

    fn with_lock(
        lower: Box<dyn MountFs>,
        upper: Box<dyn MountFs>,
        lock: Option<std::fs::File>,
    ) -> Self {
        let mut o = Self {
            upper,
            lower,
            marks: BTreeMap::new(),
            _lock: lock,
            guest: None,
            moves: None,
        };
        // The merged root is the upper's, which must look like the lower's —
        // its mode and times (it stays root's: a host directory's owner isn't
        // the guest's business).
        if let Some(a) = o.lower.stat("") {
            let _ = o.upper.set_mode("", a.mode & 0o7777);
            // An upper that already holds something has its own times for
            // the root: the last run's, which are later than the lower's.
            if o.upper.readdir("").is_ok_and(|e| e.is_empty()) {
                let t = super::SetTime::at;
                let _ = o.upper.set_times("", t(a.atime), t(a.mtime));
            }
        }
        o
    }

    /// An overlay whose upper layer is the host directory `upper_dir` (made if
    /// missing), so the guest's changes to `/` — `apk add`, a config edit, a
    /// deleted file — are on the host's disk, and the next overlay made over
    /// the same directory starts from them.
    ///
    /// The directory holds the changed files at their guest paths and the
    /// overlay's markers (see the [module docs](self)). Keep one per lower
    /// image: over a different image, the files copied up from the old one
    /// shadow the new one's.
    ///
    /// One guest at a time: the overlay holds a lock on
    /// `upper_dir/.wh..wh..lock` until it is dropped, and a second overlay on
    /// the same directory meanwhile fails with `EBUSY` (where the host has no
    /// file locks, this isn't checked).
    ///
    /// # Errors
    /// The directory can't be made, or another overlay holds it (`EBUSY`).
    #[cfg(any(unix, nixvm_linux))]
    pub fn persistent(
        lower: Box<dyn MountFs>,
        upper_dir: impl AsRef<std::path::Path>,
    ) -> io::Result<Self> {
        let dir = upper_dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join(LOCK_MARKER))?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(io::Error::from_raw_os_error(16)); // EBUSY
            }
            Err(std::fs::TryLockError::Error(e)) if e.kind() == io::ErrorKind::Unsupported => {}
            Err(std::fs::TryLockError::Error(e)) => return Err(e),
        }
        Ok(Self::with_lock(
            lower,
            Box::new(super::Passthrough::new(dir)),
            Some(lock),
        ))
    }

    /// The upper layer, once the overlay is done with it (e.g. to mount it
    /// under another overlay later).
    #[must_use]
    pub fn into_upper(self) -> Box<dyn MountFs> {
        self.upper
    }

    /// The markers of upper directory `dir`, read from the upper on first use.
    fn marks(&mut self, dir: &str) -> &mut DirMarks {
        if !self.marks.contains_key(dir) {
            let mut m = DirMarks::default();
            match self.upper.stat(dir).map(|a| a.kind) {
                // A non-directory in the upper hides whatever the lower has
                // under that name.
                Some(k) if k != NodeKind::Dir => m.opaque = true,
                _ => {}
            }
            if !m.opaque
                && let Ok(entries) = self.upper.readdir(dir)
            {
                for e in entries {
                    if e.name == OPAQUE_MARKER {
                        m.opaque = true;
                    } else if let Some(name) = e.name.strip_prefix(MARKER_PREFIX)
                        && !name.starts_with(MARKER_PREFIX)
                        && !name.is_empty()
                    {
                        m.whiteouts.insert(name.to_string());
                    }
                }
            }
            self.marks.insert(dir.to_string(), m);
        }
        self.marks.get_mut(dir).expect("just inserted")
    }

    /// Forget the markers read for `dir` and everything under it (it was
    /// removed or moved); they are read again on next use.
    fn forget_marks(&mut self, dir: &str) {
        if dir.is_empty() {
            self.marks.clear();
            return;
        }
        let sub = format!("{dir}/");
        self.marks.retain(|k, _| k != dir && !k.starts_with(&sub));
    }

    /// Is `rel` (or an ancestor) hidden by a whiteout?
    fn is_whited(&mut self, rel: &str) -> bool {
        let mut p = rel;
        while !p.is_empty() {
            let (dir, name) = split(p);
            if self.marks(dir).whiteouts.contains(name) {
                return true;
            }
            p = dir;
        }
        false
    }

    /// Is the lower layer's `rel` out of the merged view — whited out, or under
    /// an opaque directory?
    fn lower_hidden(&mut self, rel: &str) -> bool {
        if self.is_whited(rel) {
            return true;
        }
        let mut p = rel;
        while !p.is_empty() {
            p = parent_of(p);
            if self.marks(p).opaque {
                return true;
            }
        }
        false
    }

    /// Does the merged view show the lower layer's `rel`?
    fn lower_visible(&mut self, rel: &str) -> bool {
        self.lower.stat(rel).is_some() && !self.lower_hidden(rel)
    }

    /// Does the merged view of directory `rel` show the lower's entries?
    fn lower_dir_shows(&mut self, rel: &str) -> bool {
        !self.marks(rel).opaque && self.lower_visible(rel)
    }

    /// The layer `rel` is read from, if it's in the merged view.
    fn layer(&mut self, rel: &str) -> Option<Layer> {
        if is_marker(rel) || self.is_whited(rel) {
            return None;
        }
        if self.upper.stat(rel).is_some() {
            Some(Layer::Upper)
        } else if self.lower_visible(rel) {
            Some(Layer::Lower)
        } else {
            None
        }
    }

    /// Hide the lower layer's `rel`, if there is one to hide.
    fn add_whiteout(&mut self, rel: &str, lower_was_visible: bool) -> io::Result<()> {
        if !lower_was_visible {
            return Ok(());
        }
        let (dir, name) = split(rel);
        self.ensure_dir_in_upper(dir)?;
        let marker = join(dir, &format!("{MARKER_PREFIX}{name}"));
        match self.upper.create(&marker, 0o600) {
            Ok(()) => {}
            Err(e) if e.raw_os_error() == Some(17) => {} // EEXIST: already hidden
            Err(e) => return Err(e),
        }
        self.marks(dir).whiteouts.insert(name.to_string());
        Ok(())
    }

    /// Drop the whiteout on `rel`, if any; whether there was one.
    fn clear_whiteout(&mut self, rel: &str) -> io::Result<bool> {
        let (dir, name) = split(rel);
        if !self.marks(dir).whiteouts.contains(name) {
            return Ok(false);
        }
        let marker = join(dir, &format!("{MARKER_PREFIX}{name}"));
        match self.upper.unlink(&marker) {
            Ok(()) => {}
            Err(e) if e.raw_os_error() == Some(2) => {}
            Err(e) => return Err(e),
        }
        self.marks(dir).whiteouts.remove(name);
        Ok(true)
    }

    /// Make upper directory `dir` opaque: none of the lower's `dir` shows.
    fn set_opaque(&mut self, dir: &str) -> io::Result<()> {
        let marker = join(dir, OPAQUE_MARKER);
        match self.keeping_times(dir, |o| o.upper.create(&marker, 0o600)) {
            Ok(()) => {}
            Err(e) if e.raw_os_error() == Some(17) => {}
            Err(e) => return Err(e),
        }
        self.marks(dir).opaque = true;
        Ok(())
    }

    /// Remove the markers in upper directory `dir`, so that it can be removed.
    fn clear_markers(&mut self, dir: &str) -> io::Result<()> {
        if let Ok(entries) = self.upper.readdir(dir) {
            for e in entries {
                if e.name.starts_with(MARKER_PREFIX) {
                    self.upper.unlink(&join(dir, &e.name))?;
                }
            }
        }
        self.forget_marks(dir);
        Ok(())
    }

    /// Refuse a name the overlay keeps for itself.
    fn check_name(rel: &str) -> io::Result<()> {
        if is_marker(rel) {
            Err(io::Error::from_raw_os_error(1)) // EPERM
        } else {
            Ok(())
        }
    }

    /// Give `rel`'s fresh upper copy the lower node's owner, permissions,
    /// extended attributes, times and flags, as overlayfs's copy-up does
    /// (`ovl_copy_up_metadata`), in an order none undoes another in: a new
    /// owner takes the set-ID bits away, and a flag may forbid the rest.
    fn copy_attrs_up(&mut self, rel: &str) -> io::Result<()> {
        let Some(a) = self.lower.stat(rel) else {
            return Ok(());
        };
        let _ = self.upper.set_owner(rel, Some(a.uid), Some(a.gid));
        if a.kind != NodeKind::Symlink {
            let _ = self.upper.set_mode(rel, a.mode & 0o7777);
        }
        self.copy_up_xattrs(rel)?;
        // To the nanosecond (`ovl_set_timestamps`); the status-change time is
        // the copy's own, as no call can set one.
        let t = super::SetTime::at;
        let _ = self.upper.set_times(rel, t(a.atime), t(a.mtime));
        // Its flags too, where the lower layer keeps any.
        if a.flags != 0 || a.bsd_flags != 0 {
            let _ = self.upper.set_flags(rel, a.flags, Some(a.bsd_flags));
        }
        Ok(())
    }

    /// Run `f`, which puts a copied-up name into upper directory `dir`, and
    /// give the directory its times back: a copy-up changes nothing the
    /// guest can see, a directory's modification time included (overlayfs
    /// restores the parent's times after one too, `ovl_copy_up_one`).
    fn keeping_times<T>(&mut self, dir: &str, f: impl FnOnce(&mut Self) -> T) -> T {
        let before = self.upper.stat(dir);
        let r = f(self);
        if let Some(a) = before {
            let t = super::SetTime::at;
            let _ = self.upper.set_times(dir, t(a.atime), t(a.mtime));
        }
        r
    }

    /// Whether a name only the lower layer has may be removed from `rel`'s
    /// directory. The upper refuses for its own nodes; this one goes by a
    /// whiteout, which an append-only directory would take for a creation.
    fn may_remove_lower(&mut self, rel: &str, victim: &Attrs) -> io::Result<()> {
        if self.upper.stat(rel).is_some() {
            return Ok(());
        }
        let dir = self.upper.stat(parent_of(rel)).map_or(0, |a| a.flags);
        super::flags::may_delete(dir, victim.flags)
    }

    /// Ensure directory `dir` exists in the upper layer, creating ancestors.
    fn ensure_dir_in_upper(&mut self, dir: &str) -> io::Result<()> {
        if dir.is_empty() || self.upper.stat(dir).is_some() {
            return Ok(());
        }
        self.ensure_dir_in_upper(parent_of(dir))?;
        self.make_copy(dir, |o| o.upper.mkdir(dir, 0o755))
    }

    /// Put a copy of the lower layer's `rel` in the upper layer: `make`
    /// makes the node and fills it, then it gets its attributes. All of it
    /// or, with an error, none: half a copy would hide the lower layer's.
    fn make_copy(
        &mut self,
        rel: &str,
        make: impl FnOnce(&mut Self) -> io::Result<()>,
    ) -> io::Result<()> {
        self.keeping_times(parent_of(rel), |o| {
            let r = make(o).and_then(|()| o.copy_attrs_up(rel));
            if r.is_err() {
                let _ = match o.upper.stat(rel).map(|a| a.kind) {
                    Some(NodeKind::Dir) => o.upper.rmdir(rel),
                    Some(_) => o.upper.unlink(rel),
                    None => Ok(()),
                };
            }
            r
        })?;
        self.copied_up(rel);
        Ok(())
    }

    /// `rel` was just copied up: it is its upper layer's inode from now on,
    /// which whoever watches it by inode number is told
    /// ([`super::NodeMoves`]).
    fn copied_up(&mut self, rel: &str) {
        let Some((dev, moves)) = &self.moves else {
            return;
        };
        if !moves.active() {
            return;
        }
        if let Some(lower) = self.lower.stat(rel)
            && let Some(upper) = self.upper.stat(rel)
        {
            moves.moved(*dev, lower.inode, upper.inode | UPPER_INODE_TAG);
        }
    }

    /// Carry `rel`'s lower-layer extended attributes onto its fresh upper copy
    /// (Linux overlayfs copies xattrs up with the data), so e.g. a `security.
    /// capability` on a base-image binary survives the first write to it.
    fn copy_up_xattrs(&mut self, rel: &str) -> io::Result<()> {
        let Ok(names) = self.lower.listxattr(rel) else {
            return Ok(());
        };
        for name in names {
            if let Ok(v) = self.lower.getxattr(rel, &name) {
                match self.upper.setxattr(rel, &name, &v) {
                    // An upper that keeps none (a host directory).
                    Err(e) if e.raw_os_error() == Some(95) => return Ok(()),
                    r => r?,
                }
            }
        }
        Ok(())
    }

    /// Make `rel` itself writable in the upper layer: a file or symlink with
    /// its contents, a directory as an empty one (the merged `readdir` still
    /// shows the lower children beneath it), a FIFO, socket or device as one
    /// (`EPERM` if the upper layer can't hold it). The caller has checked
    /// that `rel` is in the merged view.
    fn copy_up_node(&mut self, rel: &str) -> io::Result<()> {
        if self.upper.stat(rel).is_some() {
            return Ok(());
        }
        let Some(attrs) = self.lower.stat(rel) else {
            return Ok(()); // nothing to copy; caller creates fresh
        };
        self.ensure_dir_in_upper(parent_of(rel))?;
        let perm = attrs.mode & 0o7777;
        match attrs.kind {
            NodeKind::Dir => self.ensure_dir_in_upper(rel),
            NodeKind::Symlink => {
                let target = self.lower.readlink(rel)?;
                self.make_copy(rel, |o| o.upper.symlink(&target, rel))
            }
            NodeKind::Fifo => self.make_copy(rel, |o| o.upper.mknod(rel, S_IFIFO | perm)),
            NodeKind::Socket => self.make_copy(rel, |o| o.upper.mknod(rel, S_IFSOCK | perm)),
            NodeKind::CharDevice => {
                self.make_copy(rel, |o| o.upper.mkdev(rel, S_IFCHR | perm, attrs.rdev))
            }
            NodeKind::BlockDevice => {
                self.make_copy(rel, |o| o.upper.mkdev(rel, S_IFBLK | perm, attrs.rdev))
            }
            NodeKind::File => self.make_copy(rel, |o| {
                o.upper.create(rel, perm)?;
                o.copy_data(rel, attrs.size)
            }),
        }
    }

    /// Fill the fresh upper file `rel` with the lower one's `size` bytes.
    fn copy_data(&mut self, rel: &str, size: u64) -> io::Result<()> {
        const CHUNK: u64 = 1 << 20;
        let mut buf = vec![0; size.min(CHUNK) as usize];
        let mut off = 0;
        while off < size {
            let want = (size - off).min(CHUNK) as usize;
            // (Shorter than it was a moment ago: a host directory's.)
            let got = match self.lower.read_at(rel, off, &mut buf[..want])? {
                0 => break,
                n => n,
            };
            let mut done = 0;
            while done < got {
                match self
                    .upper
                    .write_at(rel, off + done as u64, &buf[done..got])?
                {
                    0 => return Err(io::ErrorKind::WriteZero.into()),
                    n => done += n,
                }
            }
            off += got as u64;
        }
        Ok(())
    }

    /// Copy `rel` and, for a directory, everything of the lower layer's under
    /// it that the merged view shows, into the upper — so that renaming it
    /// moves its whole subtree rather than an empty shell.
    fn copy_up_tree(&mut self, rel: &str) -> io::Result<()> {
        self.copy_up_node(rel)?;
        let is_dir = self
            .upper
            .stat(rel)
            .is_some_and(|a| a.kind == NodeKind::Dir);
        if !is_dir || !self.lower_dir_shows(rel) {
            return Ok(());
        }
        if let Ok(entries) = self.lower.readdir(rel) {
            for e in entries {
                let child = join(rel, &e.name);
                if !self.is_whited(&child) {
                    self.copy_up_tree(&child)?;
                }
            }
        }
        Ok(())
    }

    /// Clear the way for a new node at `rel`: lift its whiteout and make sure
    /// its parent is in the upper. Whether `rel` was whited out.
    fn prepare_new(&mut self, rel: &str) -> io::Result<bool> {
        Self::check_name(rel)?;
        if self.stat(rel).is_some() {
            return Err(eexist());
        }
        // (The upper layer lacking the directory is made good below; the
        // merged view lacking it isn't.)
        let parent = parent_of(rel);
        if !parent.is_empty() {
            match self.stat(parent) {
                Some(a) if a.kind == NodeKind::Dir => {}
                Some(_) => return Err(enotdir()),
                None => return Err(enoent()),
            }
        }
        let was_whited = self.clear_whiteout(rel)?;
        self.ensure_dir_in_upper(parent_of(rel))?;
        self.forget_marks(rel);
        Ok(was_whited)
    }
}

/// Is `rel`'s last component one of the overlay's own names?
fn is_marker(rel: &str) -> bool {
    split(rel).1.starts_with(MARKER_PREFIX)
}

/// `rel` as (parent directory, last component).
fn split(rel: &str) -> (&str, &str) {
    match rel.rfind('/') {
        Some(i) => (&rel[..i], &rel[i + 1..]),
        None => ("", rel),
    }
}

fn parent_of(rel: &str) -> &str {
    split(rel).0
}

fn join(dir: &str, name: &str) -> String {
    if dir.is_empty() {
        name.to_string()
    } else {
        format!("{dir}/{name}")
    }
}

fn enoent() -> io::Error {
    io::Error::from_raw_os_error(2)
}
fn eexist() -> io::Error {
    io::Error::from_raw_os_error(17)
}
fn enotdir() -> io::Error {
    io::Error::from_raw_os_error(20)
}
fn eisdir() -> io::Error {
    io::Error::from_raw_os_error(21)
}
fn einval() -> io::Error {
    io::Error::from_raw_os_error(22)
}
fn enodata() -> io::Error {
    io::Error::from_raw_os_error(61)
}
fn enotempty() -> io::Error {
    io::Error::from_raw_os_error(39)
}

impl MountFs for Overlay {
    fn fs_type(&self) -> &'static str {
        "overlay"
    }

    #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
    fn as_qcow2_mut(&mut self) -> Option<&mut super::FsToolMount> {
        self.upper.as_qcow2_mut()
    }

    /// Its upper layer whole and its lower by reference: a tmpfs upper over
    /// a read-only host directory (the form every nixvm reads) or over any
    /// filesystem a snapshot records by reference; a persistent overlay
    /// (its lock, `_lock`, held only to be dropped, says its upper is on the
    /// host) by its upper's path, over a lower by reference or an empty
    /// tmpfs.
    #[allow(clippy::used_underscore_binding)]
    fn snapshot_ref(&self) -> Option<super::SnapRef<'_>> {
        use super::{FsSource, SnapRef};
        if let Some(guest) = &self.guest {
            return Some(SnapRef::GuestOverlay {
                layers: &guest.layers,
                read_only: guest.read_only,
            });
        }
        let lower = match self.lower.snapshot_ref()? {
            SnapRef::Host { root, read_only } => FsSource::Host { root, read_only },
            SnapRef::Source(s) => s,
            SnapRef::Tmpfs(t) if t.is_empty() => FsSource::Empty,
            _ => return None,
        };
        match self.upper.snapshot_ref()? {
            #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
            SnapRef::Qcow2 { lower: None } if self._lock.is_none() => {
                Some(SnapRef::Qcow2 { lower: Some(lower) })
            }
            SnapRef::Tmpfs(upper) if self._lock.is_none() => Some(match lower {
                FsSource::Host {
                    root,
                    read_only: true,
                } => SnapRef::Overlay { lower: root, upper },
                FsSource::Host { .. } => return None,
                lower => SnapRef::OverlayOf { lower, upper },
            }),
            SnapRef::Host {
                root,
                read_only: false,
            } if self._lock.is_some() => Some(SnapRef::Persistent { lower, upper: root }),
            _ => None,
        }
    }

    fn attach_quota(&mut self, quota: &std::sync::Arc<crate::limits::Quota>) {
        self.upper.attach_quota(quota);
    }

    #[cfg(any(unix, nixvm_linux))]
    fn attach_tmp_pool(&mut self, pool: &std::sync::Arc<super::TmpPool>) {
        self.upper.attach_tmp_pool(pool);
    }

    fn attach_disk_quota(&mut self, quota: &std::sync::Arc<crate::limits::Quota>) {
        self.upper.attach_disk_quota(quota);
    }

    fn attach_disks(&mut self, disks: &super::blockdev::SharedDisks) {
        self.lower.attach_disks(disks);
        self.upper.attach_disks(disks);
    }

    fn attach_node_moves(&mut self, dev: u64, moves: &std::sync::Arc<dyn super::NodeMoves>) {
        self.moves = Some((dev, std::sync::Arc::clone(moves)));
    }

    fn data_dev(&mut self, rel: &str) -> Option<u64> {
        match self.layer(rel) {
            Some(Layer::Upper) => self.upper.data_dev(rel),
            Some(Layer::Lower) => self.lower.data_dev(rel),
            None => None,
        }
    }

    fn read_only(&self) -> bool {
        self.guest.as_ref().is_some_and(|g| g.read_only)
    }

    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        match self.layer(rel)? {
            Layer::Upper => self.upper.stat(rel).map(tag_upper),
            Layer::Lower => self.lower.stat(rel),
        }
    }

    /// A file still only in the lower layer is the lower layer's, unchanging
    /// if that says so; a copy-up gives it another inode, which the page
    /// cache tells apart ([`super::PageSource::inode`]).
    fn page_source(&mut self, rel: &str) -> Option<std::sync::Arc<dyn super::PageSource>> {
        match self.layer(rel)? {
            Layer::Upper => None,
            Layer::Lower => self.lower.page_source(rel),
        }
    }

    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        match self.layer(rel) {
            Some(Layer::Upper) => self.upper.read_at(rel, off, buf),
            Some(Layer::Lower) => self.lower.read_at(rel, off, buf),
            None => Err(enoent()),
        }
    }

    /// The lower layer is never changed, its access times included: only a
    /// node of the upper's has one that moves.
    fn read_accessed(
        &mut self,
        rel: &str,
        off: u64,
        buf: &mut [u8],
        atime: super::Atime,
    ) -> io::Result<usize> {
        match self.layer(rel) {
            Some(Layer::Upper) => self.upper.read_accessed(rel, off, buf, atime),
            Some(Layer::Lower) => self.lower.read_at(rel, off, buf),
            None => Err(enoent()),
        }
    }

    fn accessed(&mut self, rel: &str, atime: super::Atime) {
        if self.layer(rel) == Some(Layer::Upper) {
            self.upper.accessed(rel, atime);
        }
    }

    /// The upper's for a node there. One still only in the lower layer has
    /// the ones the lower layer reports for it ([`Attrs::flags`], which a
    /// copy-up carries), none where that keeps none (an image, a read-only
    /// host directory): the merged filesystem has flags, as overlayfs over
    /// a container runtime's layers has, so `lsattr` lists such a file with
    /// nothing set.
    fn get_flags(&mut self, rel: &str) -> io::Result<u32> {
        match self.layer(rel) {
            Some(Layer::Upper) => self.upper.get_flags(rel),
            Some(Layer::Lower) => Ok(self.lower.stat(rel).map_or(0, |a| a.flags)),
            None => Err(enoent()),
        }
    }

    /// On the upper's copy, made if need be (`ovl_fileattr_set`).
    fn set_flags(&mut self, rel: &str, flags: u32, bsd: Option<u32>) -> io::Result<()> {
        if self.layer(rel).is_none() {
            return Err(enoent());
        }
        self.copy_up_node(rel)?;
        self.upper.set_flags(rel, flags, bsd)
    }

    fn allocate(&mut self, rel: &str, off: u64, len: u64) -> io::Result<()> {
        match self.layer(rel) {
            Some(Layer::Upper) => self.upper.allocate(rel, off, len),
            _ => Err(io::Error::from_raw_os_error(95)), // EOPNOTSUPP
        }
    }

    fn punch_hole(&mut self, rel: &str, off: u64, len: u64) -> io::Result<()> {
        match self.layer(rel) {
            Some(Layer::Upper) => self.upper.punch_hole(rel, off, len),
            _ => Err(io::Error::from_raw_os_error(95)), // EOPNOTSUPP
        }
    }

    fn seek_data(&mut self, rel: &str, off: u64, size: u64, hole: bool) -> io::Result<u64> {
        match self.layer(rel) {
            Some(Layer::Upper) => self.upper.seek_data(rel, off, size, hole),
            Some(Layer::Lower) => self.lower.seek_data(rel, off, size, hole),
            None => Err(enoent()),
        }
    }

    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        let Some(layer) = self.layer(rel) else {
            return Err(enoent());
        };
        let mut seen: BTreeMap<String, DirEntry> = BTreeMap::new();
        // The lower's entries, unless the directory is opaque (or only the
        // upper's).
        if self.lower_dir_shows(rel)
            && let Ok(entries) = self.lower.readdir(rel)
        {
            let marks = self.marks(rel);
            for e in entries {
                if !marks.whiteouts.contains(&e.name) {
                    seen.insert(e.name.clone(), e);
                }
            }
        }
        if layer == Layer::Upper
            && let Ok(entries) = self.upper.readdir(rel)
        {
            for mut e in entries {
                if e.name.starts_with(MARKER_PREFIX) {
                    continue;
                }
                e.inode |= UPPER_INODE_TAG; // match `stat`'s upper-layer tag
                seen.insert(e.name.clone(), e); // upper shadows lower
            }
        }
        Ok(seen.into_values().collect())
    }

    fn write_at(&mut self, rel: &str, off: u64, buf: &[u8]) -> io::Result<usize> {
        if self.layer(rel).is_none() {
            return Err(enoent());
        }
        self.copy_up_node(rel)?;
        self.upper.write_at(rel, off, buf)
    }

    /// A lower file is copied up when it's opened for writing, as overlayfs
    /// does (`ovl_open`), not at the first write: the open file, its mappings
    /// and its locks are of one inode from then on.
    fn check_write(&mut self, rel: &str) -> io::Result<()> {
        if self.layer(rel) == Some(Layer::Lower) {
            self.copy_up_node(rel)?;
        }
        Ok(())
    }

    fn create(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.prepare_new(rel)?;
        self.upper.create(rel, mode)
    }

    fn mkdir(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        let was_whited = self.prepare_new(rel)?;
        self.upper.mkdir(rel, mode)?;
        // A directory made where a lower one was deleted starts empty.
        if was_whited {
            self.set_opaque(rel)?;
        }
        Ok(())
    }

    fn mknod(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.prepare_new(rel)?;
        self.upper.mknod(rel, mode)
    }

    fn mkdev(&mut self, rel: &str, mode: u32, rdev: u64) -> io::Result<()> {
        self.prepare_new(rel)?;
        self.upper.mkdev(rel, mode, rdev)
    }

    fn unlink(&mut self, rel: &str) -> io::Result<()> {
        match self.stat(rel) {
            None => return Err(enoent()),
            Some(a) if a.kind == NodeKind::Dir => return Err(eisdir()),
            Some(a) => self.may_remove_lower(rel, &a)?,
        }
        let lower_was_visible = self.lower_visible(rel);
        if self.upper.stat(rel).is_some() {
            self.upper.unlink(rel)?;
        }
        self.forget_marks(rel);
        self.add_whiteout(rel, lower_was_visible)
    }

    fn rmdir(&mut self, rel: &str) -> io::Result<()> {
        let victim = match self.stat(rel) {
            Some(a) if a.kind == NodeKind::Dir => a,
            Some(_) => return Err(enotdir()),
            None => return Err(enoent()),
        };
        // Whether it may go is asked before whether it is empty, whichever
        // layer has it (`may_delete` in `vfs_rmdir`).
        let dir = self.stat(parent_of(rel)).map_or(0, |a| a.flags);
        super::flags::may_delete(dir, victim.flags)?;
        if !self.readdir(rel)?.is_empty() {
            return Err(enotempty());
        }
        let lower_was_visible = self.lower_visible(rel);
        if self.upper.stat(rel).is_some() {
            self.clear_markers(rel)?;
            self.upper.rmdir(rel)?;
        }
        self.add_whiteout(rel, lower_was_visible)
    }

    fn truncate(&mut self, rel: &str, len: u64) -> io::Result<()> {
        if self.layer(rel).is_none() {
            return Err(enoent());
        }
        self.copy_up_node(rel)?;
        self.upper.truncate(rel, len)
    }

    fn set_times(
        &mut self,
        rel: &str,
        atime: super::SetTime,
        mtime: super::SetTime,
    ) -> io::Result<()> {
        if self.layer(rel).is_none() {
            return Err(enoent());
        }
        // Copy the node up so the timestamp change lands on a writable node
        // (the lower layer is immutable), then apply it there.
        self.copy_up_node(rel)?;
        self.upper.set_times(rel, atime, mtime)
    }

    fn set_mode(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        if self.layer(rel).is_none() {
            return Err(enoent());
        }
        self.copy_up_node(rel)?;
        self.upper.set_mode(rel, mode)
    }

    fn set_owner(&mut self, rel: &str, uid: Option<u32>, gid: Option<u32>) -> io::Result<()> {
        if self.layer(rel).is_none() {
            return Err(enoent());
        }
        self.copy_up_node(rel)?;
        self.upper.set_owner(rel, uid, gid)
    }

    fn getxattr(&mut self, rel: &str, name: &str) -> io::Result<Vec<u8>> {
        match self.layer(rel) {
            Some(Layer::Upper) => self.upper.getxattr(rel, name),
            // The merged filesystem supports xattrs even where the lower layer
            // doesn't: an attribute it can't produce is simply absent.
            Some(Layer::Lower) => match self.lower.getxattr(rel, name) {
                Err(e) if e.raw_os_error() == Some(95) => Err(enodata()),
                r => r,
            },
            None => Err(enoent()),
        }
    }

    fn setxattr(&mut self, rel: &str, name: &str, value: &[u8]) -> io::Result<()> {
        if self.layer(rel).is_none() {
            return Err(enoent());
        }
        self.copy_up_node(rel)?;
        self.upper.setxattr(rel, name, value)
    }

    fn listxattr(&mut self, rel: &str) -> io::Result<Vec<String>> {
        match self.layer(rel) {
            Some(Layer::Upper) => self.upper.listxattr(rel),
            Some(Layer::Lower) => Ok(self.lower.listxattr(rel).unwrap_or_default()),
            None => Err(enoent()),
        }
    }

    fn removexattr(&mut self, rel: &str, name: &str) -> io::Result<()> {
        match self.layer(rel) {
            None => return Err(enoent()),
            Some(Layer::Lower) => {
                // Lower-only: nothing to remove unless the lower node carries it.
                if self.lower.getxattr(rel, name).is_err() {
                    return Err(enodata());
                }
                self.copy_up_node(rel)?;
            }
            Some(Layer::Upper) => {}
        }
        self.upper.removexattr(rel, name)
    }

    fn symlink(&mut self, target: &str, linkpath: &str) -> io::Result<()> {
        self.prepare_new(linkpath)?;
        self.upper.symlink(target, linkpath)
    }

    /// A hard link: the source is copied up (if it lives only in the lower
    /// layer) and linked within the upper layer, so both names share one
    /// upper inode.
    fn link(&mut self, old_rel: &str, new_rel: &str) -> io::Result<()> {
        match self.stat(old_rel) {
            None => return Err(enoent()),
            Some(a) if a.kind == NodeKind::Dir => return Err(io::Error::from_raw_os_error(1)),
            Some(_) => {}
        }
        Self::check_name(new_rel)?;
        if self.stat(new_rel).is_some() {
            return Err(eexist());
        }
        self.copy_up_node(old_rel)?;
        self.prepare_new(new_rel)?;
        self.upper.link(old_rel, new_rel)
    }

    fn readlink(&mut self, rel: &str) -> io::Result<String> {
        match self.layer(rel) {
            Some(Layer::Upper) => self.upper.readlink(rel),
            Some(Layer::Lower) => self.lower.readlink(rel),
            None => Err(enoent()),
        }
    }

    fn rename(&mut self, from: &str, to: &str) -> io::Result<()> {
        if from == to {
            return if self.stat(from).is_some() {
                Ok(())
            } else {
                Err(enoent())
            };
        }
        Self::check_name(to)?;
        let Some(from_attrs) = self.stat(from) else {
            return Err(enoent());
        };
        let from_is_dir = from_attrs.kind == NodeKind::Dir;
        // Refuse to move a directory into itself or one of its own
        // descendants.
        if from_is_dir && to.starts_with(&format!("{from}/")) {
            return Err(einval());
        }
        if let Some(to_attrs) = self.stat(to) {
            let to_is_dir = to_attrs.kind == NodeKind::Dir;
            match (from_is_dir, to_is_dir) {
                // Directory onto directory: only if the destination is empty
                // in the merged view.
                (true, true) => {
                    if !self.readdir(to)?.is_empty() {
                        return Err(enotempty());
                    }
                }
                (true, false) => return Err(enotdir()),
                (false, true) => return Err(eisdir()),
                (false, false) => {}
            }
            // Clear the destination from the upper layer (if present there);
            // any lower counterpart is superseded once `to` reappears in the
            // upper below.
            if self.upper.stat(to).is_some() {
                if to_is_dir {
                    self.clear_markers(to)?;
                    self.upper.rmdir(to)?;
                } else {
                    self.upper.unlink(to)?;
                }
            }
        }
        let lower_had_from = self.lower_visible(from);

        // Copy the whole `from` subtree into the upper layer first (a no-op
        // for anything already upper-resident), then rename within the
        // upper — the lower layer is never mutated.
        self.copy_up_tree(from)?;
        self.ensure_dir_in_upper(parent_of(to))?;
        self.clear_whiteout(to)?;
        self.upper.rename(from, to)?;
        self.forget_marks(from);
        self.forget_marks(to);
        if from_is_dir {
            // The moved directory has all of its contents in the upper now: a
            // lower directory at `to` must not show through it.
            if self.lower.stat(to).is_some() {
                self.set_opaque(to)?;
            }
        }
        self.add_whiteout(from, lower_had_from) // hide any lower `from`
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::TmpFs;

    /// A lower layer with `/f` = "low" and directory `/d` containing `/d/x`.
    fn seeded_lower() -> Box<dyn MountFs> {
        let mut fs = TmpFs::new();
        fs.create("f", 0o644).unwrap();
        fs.write_at("f", 0, b"low").unwrap();
        fs.mkdir("d", 0o755).unwrap();
        fs.create("d/x", 0o644).unwrap();
        Box::new(fs)
    }

    fn overlay() -> Overlay {
        Overlay::new(seeded_lower(), Box::new(TmpFs::new()))
    }

    #[test]
    fn reads_fall_through_to_lower() {
        let mut o = overlay();
        let mut buf = [0u8; 3];
        assert_eq!(o.read_at("f", 0, &mut buf).unwrap(), 3);
        assert_eq!(&buf, b"low");
    }

    #[test]
    fn write_copies_up_without_touching_lower() {
        let mut lower = seeded_lower();
        let mut o = Overlay::new(
            {
                // fresh identical lower we can inspect separately
                let mut fs = TmpFs::new();
                fs.create("f", 0o644).unwrap();
                fs.write_at("f", 0, b"low").unwrap();
                Box::new(fs)
            },
            Box::new(TmpFs::new()),
        );
        o.write_at("f", 0, b"UP!").unwrap();
        let mut buf = [0u8; 3];
        o.read_at("f", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"UP!", "overlay sees the new contents");
        // The original lower is untouched.
        let mut lb = [0u8; 3];
        lower.read_at("f", 0, &mut lb).unwrap();
        assert_eq!(&lb, b"low");
    }

    #[test]
    fn whiteout_hides_lower_entry() {
        let mut o = overlay();
        assert!(o.stat("f").is_some());
        o.unlink("f").unwrap();
        assert!(o.stat("f").is_none(), "unlinked entry hidden");
        assert!(o.read_at("f", 0, &mut [0u8; 3]).is_err());
    }

    #[test]
    fn readdir_merges_layers_minus_whiteouts() {
        let mut o = overlay();
        o.create("newfile", 0o644).unwrap();
        let mut names: Vec<_> = o.readdir("").unwrap().into_iter().map(|e| e.name).collect();
        names.sort();
        assert_eq!(names, vec!["d", "f", "newfile"]);

        o.unlink("f").unwrap();
        let mut names: Vec<_> = o.readdir("").unwrap().into_iter().map(|e| e.name).collect();
        names.sort();
        assert_eq!(names, vec!["d", "newfile"]);
    }

    #[test]
    fn create_in_lower_only_subdir_copies_parent_up() {
        let mut o = overlay();
        // Write into a file under the lower-only dir /d.
        o.write_at("d/x", 0, b"z").unwrap();
        let mut buf = [0u8; 1];
        o.read_at("d/x", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"z");
    }

    #[test]
    fn unlink_lower_file_removes_it_from_readdir_and_stat() {
        let mut o = overlay();
        o.unlink("f").unwrap();
        assert!(o.stat("f").is_none());
        assert_eq!(
            o.read_at("f", 0, &mut [0u8; 3]).unwrap_err().raw_os_error(),
            Some(2) // ENOENT
        );
        let names: Vec<_> = o.readdir("").unwrap().into_iter().map(|e| e.name).collect();
        assert!(!names.contains(&"f".to_string()));
    }

    #[test]
    fn nothing_is_made_in_a_directory_that_is_not_there() {
        let mut o = overlay();
        let errno = |r: io::Result<()>| r.unwrap_err().raw_os_error();
        assert_eq!(errno(o.create("none/a", 0o644)), Some(2)); // ENOENT
        assert_eq!(errno(o.mkdir("none/a", 0o755)), Some(2));
        assert_eq!(errno(o.symlink("t", "none/a")), Some(2));
        assert_eq!(errno(o.create("f/a", 0o644)), Some(20)); // ENOTDIR
        assert!(o.stat("none").is_none());
    }

    #[test]
    fn a_lower_file_is_copied_up_when_opened_for_writing() {
        let mut o = overlay();
        let lower = o.stat("f").unwrap();
        o.check_write("f").unwrap();
        let open = o.stat("f").unwrap();
        assert_ne!(lower.inode, open.inode);
        assert_eq!((lower.size, lower.mode), (open.size, open.mode));
        o.write_at("f", 0, b"new").unwrap();
        assert_eq!(o.stat("f").unwrap().inode, open.inode);
        // One that isn't there yet is the open's to make.
        o.check_write("new").unwrap();
        assert!(o.stat("new").is_none());
    }

    #[test]
    fn recreating_after_unlink_clears_the_whiteout() {
        let mut o = overlay();
        o.unlink("f").unwrap();
        assert!(o.stat("f").is_none());
        o.create("f", 0o644).unwrap();
        o.write_at("f", 0, b"new").unwrap();
        assert!(o.stat("f").is_some());
        let mut buf = [0u8; 3];
        o.read_at("f", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"new");
        let names: Vec<_> = o.readdir("").unwrap().into_iter().map(|e| e.name).collect();
        assert!(names.contains(&"f".to_string()));
    }

    #[test]
    fn readdir_dedups_name_present_in_both_layers() {
        let mut o = overlay();
        // After a write, "f" is copied up: it now exists in both upper and
        // lower under the same name.
        o.write_at("f", 0, b"UP!").unwrap();
        let names: Vec<_> = o.readdir("").unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(names.iter().filter(|n| n.as_str() == "f").count(), 1);
    }

    #[test]
    fn recreating_dir_after_rmdir_does_not_leak_lower_children() {
        let mut o = overlay();
        // "d" (lower) contains only "d/x"; empty it out, then rmdir it.
        o.unlink("d/x").unwrap();
        o.rmdir("d").unwrap();
        assert!(o.stat("d").is_none());

        // Recreate "d" fresh and populate it differently.
        o.mkdir("d", 0o755).unwrap();
        o.create("d/y", 0o644).unwrap();

        let names: Vec<_> = o
            .readdir("d")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, vec!["y".to_string()]);
        assert!(o.stat("d/x").is_none(), "stale lower child must not leak");
    }

    #[test]
    fn mkdir_and_create_reject_existing_lower_entries() {
        let mut o = overlay();
        assert_eq!(o.mkdir("d", 0o755).unwrap_err().raw_os_error(), Some(17)); // EEXIST
        assert_eq!(o.create("f", 0o644).unwrap_err().raw_os_error(), Some(17)); // EEXIST
    }

    #[test]
    fn rename_copies_up_lower_file_then_moves_it() {
        let mut lower_check = seeded_lower();
        let mut o = overlay();
        o.rename("f", "g").unwrap();
        assert!(o.stat("f").is_none());
        let mut buf = [0u8; 3];
        o.read_at("g", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"low");
        // The lower layer was never touched.
        let mut lb = [0u8; 3];
        lower_check.read_at("f", 0, &mut lb).unwrap();
        assert_eq!(&lb, b"low");
    }

    #[test]
    fn upper_and_lower_inodes_never_collide() {
        // The lower's `/f` and a fresh upper file can have the same raw inode
        // (both tmpfs, both counting from low numbers). Without the layer tag
        // they'd report the same inode — which broke musl's `(dev,ino)` library
        // dedup and stopped node from loading. They must differ here.
        let mut o = overlay();
        o.create("g", 0o644).unwrap(); // upper-only file
        let lower_ino = o.stat("f").unwrap().inode; // lower `/f`
        let upper_ino = o.stat("g").unwrap().inode; // upper `/g`
        assert_ne!(
            lower_ino, upper_ino,
            "upper and lower inodes must be distinct"
        );
        assert_eq!(
            upper_ino & UPPER_INODE_TAG,
            UPPER_INODE_TAG,
            "upper is tagged"
        );
        assert_eq!(lower_ino & UPPER_INODE_TAG, 0, "lower is untagged");
        // readdir agrees with stat on the upper tag.
        let g = o
            .readdir("")
            .unwrap()
            .into_iter()
            .find(|e| e.name == "g")
            .unwrap();
        assert_eq!(g.inode, upper_ino, "readdir and stat agree on the inode");
    }

    #[test]
    fn rename_lower_only_dir_brings_its_subtree() {
        let mut o = overlay();
        o.rename("d", "e").unwrap();
        assert!(o.stat("d").is_none());
        let mut buf = [0u8; 1];
        o.read_at("e/x", 0, &mut buf).unwrap();
        let names: Vec<_> = o
            .readdir("e")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, vec!["x".to_string()]);
    }

    #[test]
    fn xattrs_copy_up_only_the_node_and_carry_lower_attributes() {
        let mut lower = TmpFs::new();
        lower.create("f", 0o644).unwrap();
        lower.setxattr("f", "user.a", b"1").unwrap();
        lower.mkdir("d", 0o755).unwrap();
        lower.create("d/x", 0o644).unwrap();
        let mut o = Overlay::new(Box::new(lower), Box::new(TmpFs::new()));
        // A lower attribute is visible; an absent one is ENODATA.
        assert_eq!(o.getxattr("f", "user.a").unwrap(), b"1");
        assert_eq!(
            o.getxattr("f", "user.b").unwrap_err().raw_os_error(),
            Some(61)
        );
        // Setting a second attribute copies the file up *with* the first.
        o.setxattr("f", "user.b", b"2").unwrap();
        let mut names = o.listxattr("f").unwrap();
        names.sort();
        assert_eq!(names, vec!["user.a".to_string(), "user.b".to_string()]);
        // Tagging a lower directory doesn't copy its children up.
        o.setxattr("d", "user.c", b"3").unwrap();
        assert!(o.upper.stat("d").is_some());
        assert!(o.upper.stat("d/x").is_none(), "child stays lower-only");
        assert_eq!(o.readdir("d").unwrap().len(), 1, "merged view keeps it");
        o.removexattr("d", "user.c").unwrap();
        assert_eq!(
            o.removexattr("d", "user.c").unwrap_err().raw_os_error(),
            Some(61)
        );
    }

    /// Names in the merged directory `dir`, sorted.
    fn names(o: &mut Overlay, dir: &str) -> Vec<String> {
        let mut v: Vec<_> = o
            .readdir(dir)
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        v.sort();
        v
    }

    #[test]
    fn whiteouts_are_marker_files_and_only_for_lower_entries() {
        let mut o = overlay();
        o.create("g", 0o644).unwrap();
        o.unlink("g").unwrap(); // upper-only: nothing to hide
        o.unlink("f").unwrap(); // lower: hidden by `.wh.f`
        assert!(o.upper.stat(".wh.g").is_none());
        assert!(o.upper.stat(".wh.f").is_some());
        assert_eq!(names(&mut o, ""), vec!["d"]);
    }

    #[test]
    fn marker_names_are_reserved_and_hidden() {
        let mut o = overlay();
        o.unlink("f").unwrap();
        for r in [
            o.create(".wh.f", 0o644),
            o.mkdir("d/.wh.x", 0o755),
            o.symlink("f", ".wh..wh..opq"),
            o.rename("d/x", ".wh.y"),
        ] {
            assert_eq!(r.unwrap_err().raw_os_error(), Some(1)); // EPERM
        }
        assert!(o.stat(".wh.f").is_none());
        assert!(o.read_at(".wh.f", 0, &mut [0u8; 1]).is_err());
        assert_eq!(names(&mut o, ""), vec!["d"]);
    }

    #[test]
    fn a_directory_made_again_is_opaque() {
        let mut o = overlay();
        o.unlink("d/x").unwrap();
        o.rmdir("d").unwrap();
        o.mkdir("d", 0o755).unwrap();
        assert!(o.upper.stat("d/.wh..wh..opq").is_some());
        assert!(o.readdir("d").unwrap().is_empty());
        assert!(o.stat("d/x").is_none());
        assert!(o.read_at("d/x", 0, &mut [0u8; 1]).is_err());
    }

    #[test]
    fn a_renamed_directory_leaves_nothing_behind() {
        let mut o = overlay();
        o.rename("d", "e").unwrap();
        // Making `d` again must not bring back the lower `d/x`, which moved.
        o.mkdir("d", 0o755).unwrap();
        assert!(o.readdir("d").unwrap().is_empty());
        assert_eq!(names(&mut o, "e"), vec!["x"]);
    }

    #[test]
    fn renaming_a_merged_directory_moves_both_layers() {
        let mut o = overlay();
        // `d` is in the upper (for `d/new`) and the lower (`d/x`).
        o.create("d/new", 0o644).unwrap();
        o.rename("d", "e").unwrap();
        assert_eq!(names(&mut o, "e"), vec!["new", "x"]);
        assert!(o.stat("d").is_none());
    }

    #[test]
    fn a_directory_renamed_onto_a_lower_one_hides_it() {
        let mut lower = TmpFs::new();
        lower.mkdir("a", 0o755).unwrap();
        lower.create("a/old", 0o644).unwrap();
        lower.mkdir("b", 0o755).unwrap();
        lower.create("b/mine", 0o644).unwrap();
        let mut o = Overlay::new(Box::new(lower), Box::new(TmpFs::new()));
        o.unlink("a/old").unwrap();
        o.rename("b", "a").unwrap();
        assert_eq!(names(&mut o, "a"), vec!["mine"]);
        // Even with the whiteout of `a/old` gone with the old upper `a`.
        assert!(o.upper.stat("a/.wh.old").is_none());
        assert!(o.upper.stat("a/.wh..wh..opq").is_some());
    }

    /// Whatever kind of node the lower layer has, a change to it, a rename or
    /// a link leaves it that, with all it had.
    #[test]
    fn a_copy_up_keeps_what_a_node_is() {
        use crate::fs::{SetTime, Time, flags};
        const NULL: u64 = 0x103;
        let kinds = [
            ("file", NodeKind::File),
            ("dir", NodeKind::Dir),
            ("link", NodeKind::Symlink),
            ("fifo", NodeKind::Fifo),
            ("sock", NodeKind::Socket),
            ("null", NodeKind::CharDevice),
            ("disk", NodeKind::BlockDevice),
        ];
        let lower = || {
            let mut fs = TmpFs::new();
            fs.mkdir("d", 0o755).unwrap();
            for (name, kind) in kinds {
                let p = &format!("d/{name}");
                match kind {
                    NodeKind::File => fs.create(p, 0o600).unwrap(),
                    NodeKind::Dir => fs.mkdir(p, 0o700).unwrap(),
                    NodeKind::Symlink => fs.symlink("target", p).unwrap(),
                    NodeKind::Fifo => fs.mknod(p, S_IFIFO | 0o600).unwrap(),
                    NodeKind::Socket => fs.mknod(p, S_IFSOCK | 0o600).unwrap(),
                    NodeKind::CharDevice => fs.mkdev(p, S_IFCHR | 0o600, NULL).unwrap(),
                    NodeKind::BlockDevice => fs.mkdev(p, S_IFBLK | 0o600, 0x700).unwrap(),
                }
                fs.set_owner(p, Some(12), Some(34)).unwrap();
                fs.set_mode(p, 0o4751).unwrap();
                fs.setxattr(p, "user.a", b"value").unwrap();
                fs.set_flags(p, flags::NODUMP, None).unwrap();
            }
            fs.setxattr("d", "user.d", b"dir").unwrap();
            for p in kinds
                .map(|(n, _)| format!("d/{n}"))
                .iter()
                .chain([&"d".into()])
            {
                let at = |sec, nsec| SetTime::Set { sec, nsec };
                fs.set_times(p, at(10, 1), at(20, 2)).unwrap();
            }
            fs
        };
        type Change = fn(&mut Overlay, &str) -> io::Result<()>;
        let changes: [(&str, Change); 4] = [
            ("chgrp", |o, p| o.set_owner(p, None, Some(34))),
            ("setxattr", |o, p| o.setxattr(p, "user.b", b"")),
            ("rename", |o, p| {
                o.rename(p, "d/moved")?;
                o.rename("d/moved", p)
            }),
            ("rename of the directory", |o, _| {
                o.rename("d", "e")?;
                o.rename("e", "d")
            }),
        ];
        for (what, change) in changes {
            for (name, kind) in kinds {
                let mut o = Overlay::new(Box::new(lower()), Box::new(TmpFs::new()));
                let p = &format!("d/{name}");
                let was = o.stat(p).unwrap();
                assert_eq!(was.kind, kind);
                change(&mut o, p).unwrap();
                let is = o.stat(p).unwrap();
                let ctx = format!("{what}: {name}");
                assert_ne!(is.inode, was.inode, "{ctx}: copied up");
                assert_eq!(
                    (is.kind, is.mode, is.uid, is.gid, is.rdev, is.size, is.flags),
                    (was.kind, was.mode, 12, 34, was.rdev, was.size, was.flags),
                    "{ctx}"
                );
                let times = (Time::new(10, 1), Time::new(20, 2));
                assert_eq!((is.atime, is.mtime), times, "{ctx}");
                assert_eq!(o.getxattr(p, "user.a").unwrap(), b"value", "{ctx}");
                assert_eq!(o.getxattr("d", "user.d").unwrap(), b"dir", "{ctx}");
                assert_eq!(o.readdir("d").unwrap().len(), kinds.len(), "{ctx}");
            }
        }
        // A device written to is written to, not made a file; and a
        // snapshot has them all.
        let mut o = Overlay::new(Box::new(lower()), Box::new(TmpFs::new()));
        assert_eq!(o.write_at("d/null", 0, b"gone").unwrap(), 4);
        assert_eq!(o.read_at("d/null", 0, &mut [0; 4]).unwrap(), 0);
        o.rename("d", "e").unwrap();
        let Some(crate::fs::SnapRef::Tmpfs(upper)) = o.upper.snapshot_ref() else {
            panic!("a tmpfs");
        };
        let (nodes, next) = upper.snapshot_nodes().unwrap();
        let mut back = TmpFs::from_snapshot(&nodes, next).unwrap();
        for (name, kind) in kinds {
            let p = &format!("e/{name}");
            let (was, is) = (o.upper.stat(p).unwrap(), back.stat(p).unwrap());
            assert_eq!(is.kind, kind);
            assert_eq!((is.mode, is.rdev), (was.mode, was.rdev), "{name}");
        }
    }

    /// A lower layer whose files can't be read past their first page.
    #[derive(Debug)]
    struct Unreadable(TmpFs);

    impl MountFs for Unreadable {
        fn stat(&mut self, rel: &str) -> Option<Attrs> {
            self.0.stat(rel)
        }
        fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
            if off > 0 {
                return Err(io::Error::from_raw_os_error(5));
            }
            let n = buf.len().min(4096);
            self.0.read_at(rel, off, &mut buf[..n])
        }
        fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
            self.0.readdir(rel)
        }
    }

    /// A file that can't be copied up whole isn't copied up at all: the
    /// change fails, and the lower layer's still shows.
    #[test]
    fn a_copy_up_that_fails_leaves_the_lower_layers_file() {
        let mut lower = TmpFs::new();
        lower.create("f", 0o644).unwrap();
        lower.write_at("f", 0, &[7; 10_000]).unwrap();
        let mut o = Overlay::new(Box::new(Unreadable(lower)), Box::new(TmpFs::new()));
        for _ in 0..2 {
            let e = o.write_at("f", 0, b"new").unwrap_err();
            assert_eq!(e.raw_os_error(), Some(5));
            assert!(o.upper.stat("f").is_none());
            assert_eq!(o.stat("f").unwrap().size, 10_000);
        }

        // No room for it in the upper layer.
        let mut lower = TmpFs::new();
        lower.create("f", 0o644).unwrap();
        lower.write_at("f", 0, &vec![7; 3 << 20]).unwrap();
        let mut o = Overlay::new(Box::new(lower), Box::new(TmpFs::new()));
        let quota = crate::limits::Quota::new(2 << 20);
        o.attach_quota(&quota);
        let before = quota.used();
        assert_eq!(o.set_mode("f", 0o600).unwrap_err().raw_os_error(), Some(28));
        assert_eq!(quota.used(), before);
        assert_eq!(o.stat("f").unwrap().size, 3 << 20);
    }

    #[test]
    fn a_copy_up_keeps_times_to_the_nanosecond_and_the_directory_untouched() {
        use crate::fs::{SetTime, Time};
        let mut lower = TmpFs::new();
        lower.mkdir("d", 0o755).unwrap();
        lower.create("d/f", 0o640).unwrap();
        lower.write_at("d/f", 0, b"lower").unwrap();
        let at = |sec, nsec| SetTime::Set { sec, nsec };
        lower
            .set_times("d/f", at(1_000, 123_456_789), at(2_000, 987_654_321))
            .unwrap();
        lower.set_times("d", at(10, 1), at(20, 2)).unwrap();
        let mut o = Overlay::new(Box::new(lower), Box::new(TmpFs::new()));
        let before = o.stat("d/f").unwrap();
        assert_eq!(before.mtime, Time::new(2_000, 987_654_321));

        // A change that isn't to the times: the copy has the lower's, to the
        // nanosecond, and its directory's are what they were.
        o.set_mode("d/f", 0o600).unwrap();
        let after = o.stat("d/f").unwrap();
        assert_ne!(after.inode, before.inode, "copied up");
        assert_eq!(after.atime, Time::new(1_000, 123_456_789));
        assert_eq!(after.mtime, Time::new(2_000, 987_654_321));
        assert!(after.ctime > before.ctime, "the copy's own change time");
        let dir = o.stat("d").unwrap();
        assert_eq!((dir.atime, dir.mtime), (Time::new(10, 1), Time::new(20, 2)));

        // A write is a change like any other: the file's time moves on.
        o.write_at("d/f", 0, b"upper").unwrap();
        assert!(o.stat("d/f").unwrap().mtime > Time::new(2_000, 987_654_321));
        // And a new name in the directory is the directory's.
        o.create("d/new", 0o644).unwrap();
        assert!(o.stat("d").unwrap().mtime > Time::new(20, 2));
    }

    #[test]
    fn flags_are_the_uppers_and_bind_the_lower_layers_names() {
        use crate::fs::flags;
        let mut lower = TmpFs::new();
        lower.mkdir("d", 0o755).unwrap();
        lower.create("d/f", 0o644).unwrap();
        lower.create("d/g", 0o644).unwrap();
        // A lower layer without flags (an image) shows none.
        let ro = crate::fs::ReadOnly::new(NoFlags(lower));
        let mut o = Overlay::new(Box::new(ro), Box::new(TmpFs::new()));
        assert_eq!(o.get_flags("d/f").unwrap(), 0);

        // Setting one copies the file up; then it can't be removed.
        o.set_flags("d/f", flags::IMMUTABLE, None).unwrap();
        assert_eq!(o.get_flags("d/f").unwrap(), flags::IMMUTABLE);
        assert_eq!(o.stat("d/f").unwrap().flags, flags::IMMUTABLE);
        assert_eq!(o.unlink("d/f").unwrap_err().raw_os_error(), Some(1));
        assert_eq!(
            o.set_mode("d/f", 0o600).unwrap_err().raw_os_error(),
            Some(1)
        );
        o.set_flags("d/f", 0, None).unwrap();
        o.unlink("d/f").unwrap();

        // An append-only directory keeps the lower layer's names too, which
        // go by a whiteout made in it.
        o.set_flags("d", flags::APPEND, None).unwrap();
        assert_eq!(o.unlink("d/g").unwrap_err().raw_os_error(), Some(1));
        assert!(o.stat("d/g").is_some());
        o.create("d/more", 0o644).unwrap();
        o.set_flags("d", 0, None).unwrap();
        o.unlink("d/g").unwrap();
        assert!(o.stat("d/g").is_none());
    }

    /// A filesystem that keeps no inode flags, as an image's is.
    #[derive(Debug)]
    struct NoFlags(TmpFs);

    impl MountFs for NoFlags {
        fn stat(&mut self, rel: &str) -> Option<Attrs> {
            self.0.stat(rel)
        }
        fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
            self.0.read_at(rel, off, buf)
        }
        fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
            self.0.readdir(rel)
        }
    }

    #[test]
    fn metadata_changes_to_a_directory_copy_up_only_the_directory() {
        let mut o = overlay();
        o.set_mode("d", 0o700).unwrap();
        assert_eq!(o.stat("d").unwrap().mode & 0o777, 0o700);
        assert!(o.upper.stat("d/x").is_none());
        assert_eq!(names(&mut o, "d"), vec!["x"]);
    }

    /// Changes a guest makes to `o`: writes `f`, deletes `d/x`, adds `n`, and
    /// remakes `d` empty with a new `d/y`.
    fn change(o: &mut Overlay) {
        o.write_at("f", 0, b"UP!").unwrap();
        o.create("n", 0o644).unwrap();
        o.write_at("n", 0, b"new").unwrap();
        o.unlink("d/x").unwrap();
        o.rmdir("d").unwrap();
        o.mkdir("d", 0o755).unwrap();
        o.create("d/y", 0o644).unwrap();
    }

    /// What [`change`] did, seen through a fresh overlay over the same upper.
    fn check_changed(o: &mut Overlay) {
        let mut buf = [0u8; 3];
        o.read_at("f", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"UP!");
        o.read_at("n", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"new");
        assert_eq!(names(o, ""), vec!["d", "f", "n"]);
        assert_eq!(names(o, "d"), vec!["y"]);
        assert!(o.stat("d/x").is_none());
    }

    #[test]
    fn an_upper_carries_the_changes_to_the_next_overlay() {
        let mut o = overlay();
        change(&mut o);
        let upper = o.into_upper();
        let mut o = Overlay::new(seeded_lower(), upper);
        check_changed(&mut o);
        // And deleting there works on what was carried over.
        o.unlink("f").unwrap();
        let mut o = Overlay::new(seeded_lower(), o.into_upper());
        assert_eq!(names(&mut o, ""), vec!["d", "n"]);
    }

    #[cfg(any(unix, nixvm_linux))]
    struct TempDir(std::path::PathBuf);

    #[cfg(any(unix, nixvm_linux))]
    impl TempDir {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU32, Ordering};
            static N: AtomicU32 = AtomicU32::new(0);
            let p = std::env::temp_dir().join(format!(
                "nixvm-overlay-{tag}-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&p);
            Self(p)
        }
    }

    #[cfg(any(unix, nixvm_linux))]
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn a_host_directory_upper_persists_across_overlays() {
        let dir = TempDir::new("persist");
        let mut o = Overlay::persistent(seeded_lower(), &dir.0).unwrap();
        change(&mut o);
        // One overlay at a time on a directory.
        let busy = Overlay::persistent(seeded_lower(), &dir.0).unwrap_err();
        assert_eq!(busy.raw_os_error(), Some(16));
        drop(o);

        // On the host: the changed files at their paths, and the markers.
        let host = &dir.0;
        assert_eq!(std::fs::read(host.join("f")).unwrap(), b"UP!");
        assert!(host.join("d/y").is_file());
        assert!(host.join("d/.wh..wh..opq").is_file());
        assert!(!host.join("d/.wh.x").exists(), "the opaque d needs none");

        let mut o = Overlay::persistent(seeded_lower(), &dir.0).unwrap();
        check_changed(&mut o);
        o.unlink("f").unwrap();
        assert!(host.join(".wh.f").is_file());
        drop(o);
        let mut o = Overlay::persistent(seeded_lower(), &dir.0).unwrap();
        assert_eq!(names(&mut o, ""), vec!["d", "n"]);
    }

    /// A persistent upper keeps a file's times as its host file's: to the
    /// nanosecond, there for the next overlay; a file copied up for a
    /// change of its attributes keeps the times it had below.
    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn a_host_directory_upper_keeps_times_across_overlays() {
        use crate::fs::{SetTime, Time};
        use std::os::unix::fs::MetadataExt;
        let dir = TempDir::new("persist-times");
        let at = Time::new(1_000_000_000, 123_456_789);
        let mt = Time::new(1_500_000_000, 987_654_321);
        let low = {
            let mut o = Overlay::persistent(seeded_lower(), &dir.0).unwrap();
            let low = o.stat("d/x").unwrap();
            o.create("new", 0o644).unwrap();
            o.set_times("new", SetTime::at(at), SetTime::at(mt))
                .unwrap();
            // Copied up by a chmod: its contents' time is the lower's.
            o.set_mode("d/x", 0o600).unwrap();
            assert_eq!(o.stat("d/x").unwrap().mtime, low.mtime);
            low
        };
        let mut o = Overlay::persistent(seeded_lower(), &dir.0).unwrap();
        let a = o.stat("new").unwrap();
        assert_eq!((a.atime, a.mtime), (at, mt));
        let x = o.stat("d/x").unwrap();
        assert_eq!(x.mode & 0o777, 0o600);
        assert_eq!(x.mtime, low.mtime, "kept from the lower, to the nanosecond");
        // And on the host itself.
        let m = std::fs::metadata(dir.0.join("new")).unwrap();
        assert_eq!((m.mtime(), m.mtime_nsec()), (1_500_000_000, 987_654_321));
    }
}
