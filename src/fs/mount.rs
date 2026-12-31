//! The mount table: composes [`MountFs`] backends by longest-prefix match.

use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex, MutexGuard};

use super::{Atime, Attrs, DirEntry, MountFs, NodeKind};

mod open;

pub use open::OpenPath;

/// Most symlinks followed while resolving one path's directories (Linux's
/// `MAXSYMLINKS`).
const SYMLINK_MAX: usize = 40;

/// The name [`MountTable::resolve_dotdot`] puts under a name that has no
/// parent to go up to, so that the path names nothing.
const NO_PARENT: &str = "..nowhere";

/// Where the filesystem every namespace shares lives ([`MountTable::mount_global`]):
/// memfds, which are in no directory. No guest path can name it — a path
/// can't hold a NUL — and every namespace and root sees it at the same place.
pub const GLOBAL_DIR: &str = "/\0memfd";

/// [`MountTable::best_mount`]'s index for the global mount.
const GLOBAL: usize = usize::MAX;

#[derive(Clone)]
// The flags are independent properties of a mount, as Linux's are.
#[allow(clippy::struct_excessive_bools)]
struct Mount {
    /// Which mount it is, whatever its mount point becomes: the same in
    /// another namespace's copy, another for a bind mount.
    id: u64,
    /// Absolute mount point, e.g. "/", "/work", "/proc".
    point: String,
    /// The filesystem, which a bind mount or another namespace's copy of this
    /// mount shares.
    fs: Arc<Mutex<Box<dyn MountFs>>>,
    /// Where in that filesystem this mount starts: empty for its root, and the
    /// source directory (or file) of a bind mount.
    subdir: String,
    /// Mounted at runtime by the guest (`mount(2)`), so `umount(2)` can
    /// remove it; the embedder's mounts are permanent.
    guest: bool,
    /// Writes through this mount fail with `EROFS`.
    read_only: bool,
    /// Came from a more privileged user namespace: can't be undone individually.
    locked: bool,
    /// A bind of an inherited read-only mount can be detached, but it
    /// still cannot be made writable (Linux MNT_LOCK_READONLY).
    lock_read_only: bool,
    /// Propagation arrives from a more privileged namespace. A bind of
    /// this slave can be removed, but it still receives locked submounts.
    lock_from_master: bool,
    /// Which pivot this mount was the old root's side of, 0 if none. After
    /// `pivot_root(".", ".")` an old root is stacked on the new one, and detaching
    /// it must take only its own mounts.
    pivot_side: u32,
    /// Its peer group if shared (mounts and unmounts below it happen on every
    /// peer, in any namespace), 0 if not.
    peer: u32,
    /// The peer group it's a slave of, 0 if none: what happens below that
    /// group's mounts happens below this one, but not the other way round.
    master: u32,
    /// Can't be bind mounted (`MS_UNBINDABLE`).
    unbindable: bool,
}

impl std::fmt::Debug for Mount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mount")
            .field("point", &self.point)
            .field("subdir", &self.subdir)
            .field("guest", &self.guest)
            .field("read_only", &self.read_only)
            .finish_non_exhaustive()
    }
}

impl Mount {
    fn new(point: String, fs: Box<dyn MountFs>, guest: bool) -> Self {
        Self {
            guest,
            ..Self::of(point, Arc::new(Mutex::new(fs)))
        }
    }

    /// A number for a new mount ([`Self::id`]).
    fn fresh_id() -> u64 {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        LAST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    }

    /// A mount of `fs`, mounted already or not, at `point`.
    fn of(point: String, fs: SharedFs) -> Self {
        Self {
            id: Self::fresh_id(),
            point,
            fs,
            subdir: String::new(),
            guest: false,
            read_only: false,
            locked: false,
            lock_read_only: false,
            lock_from_master: false,
            pivot_side: 0,
            peer: 0,
            master: 0,
            unbindable: false,
        }
    }

    /// The path in this mount's filesystem of `rel`, a path below its mount point.
    fn fs_path(&self, rel: &str) -> String {
        match (self.subdir.is_empty(), rel.is_empty()) {
            (true, _) => rel.to_string(),
            (false, true) => self.subdir.clone(),
            (false, false) => format!("{}/{rel}", self.subdir),
        }
    }

    /// [`Self::fs_path`], into `out` (which is empty).
    fn fs_path_into(&self, rel: &str, out: &mut String) {
        if !self.subdir.is_empty() {
            out.push_str(&self.subdir);
            if !rel.is_empty() {
                out.push('/');
            }
        }
        out.push_str(rel);
    }

    fn lock(&self) -> MutexGuard<'_, Box<dyn MountFs>> {
        self.fs.lock().unwrap()
    }
}

/// Resolves guest paths across a set of mounted backends.
#[derive(Debug, Default)]
pub struct MountTable {
    /// The mounts of the namespace in [`Self::current`]. Another namespace's are
    /// parked in [`Self::parked`], and swapped in by [`Self::enter`].
    mounts: Vec<Mount>,
    current: u32,
    parked: BTreeMap<u32, Vec<Mount>>,
    /// The caller's root directory (`chroot`), which absolute symlinks resolve
    /// against and `..` can't climb above. Empty means `/`.
    root: String,
    /// How many times `pivot_root` has run, to label each one's old mounts.
    pivots: u32,
    /// How many mounts have been detached, to give each a place of its own.
    detached: u32,
    /// The last peer group number handed out.
    groups: u32,
    /// What every mounted filesystem charges its in-memory contents to.
    quota: Option<std::sync::Arc<crate::limits::Quota>>,
    #[cfg(any(unix, nixvm_linux))]
    tmp_pool: Option<Arc<super::TmpPool>>,
    /// What every mounted filesystem charges growth on the host's disk to.
    disk_quota: Option<std::sync::Arc<crate::limits::Quota>>,
    /// This syscall's procfs renderer. Mounted filesystems are shared by
    /// readers, even across namespaces, so their live process data isn't.
    pub(crate) proc_view: Option<SharedFs>,
    /// The VM's disks (see [`super::blockdev`]).
    disks: super::blockdev::SharedDisks,
    /// What shared-memory filesystems keep their files' contents in.
    pages: Option<Arc<dyn super::PageStore>>,
    /// The filesystem at [`GLOBAL_DIR`], the same in every namespace.
    global: Option<Mount>,
    /// The device each mounted filesystem is (keyed by [`fs_key`]): its disk,
    /// or an anonymous device.
    devs: BTreeMap<usize, u64>,
    /// Who is told when a node gets another inode number (see
    /// [`super::NodeMoves`]): every filesystem mounted is given it.
    node_moves: Option<Arc<dyn super::NodeMoves>>,
    /// Paths resolved lately (see [`Self::lookup`]): a program reading or
    /// writing an open file a byte at a time asks about the same path again
    /// and again, and working out its mount each time cost more than the I/O.
    resolved: Vec<Resolved>,
    /// The entry of [`Self::resolved`] the next new path takes.
    next_resolved: usize,
    /// The files something has open (see [`open`]).
    open: open::OpenFiles,
}

/// The mount tables as a snapshot records them
/// ([`MountTable::snapshot_tables`]).
pub(crate) struct MountTables {
    /// Each filesystem once: the first mount point it's at, and it.
    pub filesystems: Vec<(String, SharedFs)>,
    pub mounts: Vec<MountRecord>,
    /// Only namespace 0, each filesystem mounted once, no flags,
    /// propagation or pivots: what [`MountTable::mount`] alone makes again.
    pub plain: bool,
    /// `pivot_root`s, peer groups, detached mounts so far.
    pub counters: [u32; 3],
}

/// A mounted filesystem, shared by its mounts.
pub(crate) type SharedFs = Arc<Mutex<Box<dyn MountFs>>>;

impl MountTables {
    /// Resolve a guest overlay's pinned filesystems to their snapshot
    /// indices. A detached layer with no other mount cannot be rebuilt.
    pub(crate) fn overlay_layers(&self, layers: &[(usize, String)]) -> Option<Vec<(u32, String)>> {
        layers
            .iter()
            .map(|(key, path)| {
                let index = self
                    .filesystems
                    .iter()
                    .position(|(_, fs)| Arc::as_ptr(fs) as usize == *key)?;
                Some((index as u32, path.clone()))
            })
            .collect()
    }
}

pub(crate) struct GuestOverlayMount {
    pub index: usize,
    pub layers: Vec<(u32, String)>,
    pub read_only: bool,
}

/// One mount of [`MountTables`].
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct MountRecord {
    pub ns: u32,
    pub point: String,
    /// Its filesystem: an index into [`MountTables::filesystems`].
    pub fs: usize,
    pub subdir: String,
    pub guest: bool,
    pub read_only: bool,
    pub locked: bool,
    pub lock_read_only: bool,
    pub lock_from_master: bool,
    pub pivot_side: u32,
    pub peer: u32,
    pub master: u32,
    pub unbindable: bool,
}

/// How many paths [`MountTable::resolved`] keeps.
const RESOLVED: usize = 8;

/// A path as [`MountTable::lookup`] resolved it.
#[derive(Debug, Default)]
struct Resolved {
    /// The path asked about, as given.
    key: String,
    /// It with the symlinks among its directories followed
    /// ([`MountTable::canonical`]).
    canon: String,
    /// The mount serving it ([`MountTable::best_mount`]).
    mount: Option<usize>,
    /// Its path in that mount's filesystem.
    rel: String,
    /// Whether a later lookup of `key` may take this answer. It may when no
    /// symlink was involved — `key`'s parent was a directory — until a mount
    /// changes or a call that can take a directory away runs
    /// ([`MountTable::forget_resolved`]). A path through a symlink is worked
    /// out each time: `/proc/self` is a different directory for each task.
    reusable: bool,
}

/// What tells one mounted filesystem from another: every mount of it (a bind
/// mount, a copy in another namespace) shares the one instance.
fn fs_key(m: &Mount) -> usize {
    Arc::as_ptr(&m.fs).cast::<()>() as usize
}

/// The [`MountTable::socket_identity`] of node `(dev, ino)`.
pub(crate) fn socket_key((dev, ino): (u64, u64)) -> String {
    format!("@{dev:x}:{ino:x}")
}

/// The node a [`socket_key`] names.
pub(crate) fn socket_node(key: &str) -> Option<(u64, u64)> {
    let (dev, ino) = key.strip_prefix('@')?.split_once(':')?;
    let hex = |s| u64::from_str_radix(s, 16).ok();
    Some((hex(dev)?, hex(ino)?))
}

impl MountTable {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Every mount of every mount namespace as a snapshot records it
    /// (docs/snapshot.md, area namespaces): the filesystems (each once,
    /// however many mounts share it), and each mount with its namespace,
    /// filesystem, flags and propagation. Namespace 0's mounts come first,
    /// in mount order.
    pub(crate) fn snapshot_tables(&self) -> MountTables {
        let mut nss: std::collections::BTreeSet<u32> = self.parked.keys().copied().collect();
        nss.insert(self.current);
        self.tables_for(nss)
    }

    /// Namespace copies are normally collected lazily under pressure.
    /// Omit unreachable ones before snapshotting: a removed container's
    /// old namespace can still name an overlay whose layers were deleted.
    pub(crate) fn live_tables(&self, mut nss: std::collections::BTreeSet<u32>) -> MountTables {
        let mut todo: Vec<u32> = nss.iter().copied().collect();
        while let Some(ns) = todo.pop() {
            let list = if ns == self.current {
                &self.mounts
            } else if let Some(list) = self.parked.get(&ns) {
                list
            } else {
                nss.remove(&ns);
                continue;
            };
            for mount in list {
                if let Some(("mnt", id)) = mount.lock().namespace()
                    && nss.insert(id)
                {
                    todo.push(id);
                }
            }
        }
        self.tables_for(nss)
    }

    fn tables_for(&self, nss: std::collections::BTreeSet<u32>) -> MountTables {
        let mut out = MountTables {
            filesystems: Vec::new(),
            mounts: Vec::new(),
            plain: self.parked.is_empty() && self.current == 0 && self.pivots == 0,
            counters: [self.pivots, self.groups, self.detached],
        };
        let mut keys: Vec<usize> = Vec::new();
        for ns in nss {
            let list = if ns == self.current {
                &self.mounts
            } else {
                &self.parked[&ns]
            };
            for m in list {
                let key = fs_key(m);
                let fs = if let Some(i) = keys.iter().position(|&k| k == key) {
                    out.plain = false;
                    i
                } else {
                    keys.push(key);
                    out.filesystems.push((m.point.clone(), Arc::clone(&m.fs)));
                    keys.len() - 1
                };
                if m.guest
                    || !m.subdir.is_empty()
                    || m.read_only
                    || m.locked
                    || m.pivot_side != 0
                    || m.peer != 0
                    || m.master != 0
                    || m.unbindable
                {
                    out.plain = false;
                }
                out.mounts.push(MountRecord {
                    ns,
                    point: m.point.clone(),
                    fs,
                    subdir: m.subdir.clone(),
                    guest: m.guest,
                    read_only: m.read_only,
                    locked: m.locked,
                    lock_read_only: m.lock_read_only,
                    lock_from_master: m.lock_from_master,
                    pivot_side: m.pivot_side,
                    peer: m.peer,
                    master: m.master,
                    unbindable: m.unbindable,
                });
            }
        }
        out
    }

    /// Put back the mount tables a snapshot holds ([`Self::snapshot_tables`])
    /// into this empty table: `filesystems` by index, each mounted where
    /// `mounts` says, in namespace 0 as the current one.
    pub(crate) fn restore_tables(
        &mut self,
        filesystems: Vec<Option<Box<dyn MountFs>>>,
        mounts: &[MountRecord],
        counters: [u32; 3],
        overlays: Vec<GuestOverlayMount>,
    ) -> Result<(), String> {
        self.forget_resolved();
        let mut arcs: Vec<Option<Mount>> = Vec::new();
        for fs in filesystems {
            let Some(mut fs) = fs else {
                arcs.push(None);
                continue;
            };
            if let Some(quota) = &self.quota {
                fs.attach_quota(quota);
            }
            if let Some(quota) = &self.disk_quota {
                fs.attach_disk_quota(quota);
            }
            if let Some(store) = &self.pages {
                fs.attach_pages(store);
            }
            let m = Mount::new(String::new(), fs, false);
            self.register(&m);
            arcs.push(Some(m));
        }
        // Resolve the original directories only after all of the base
        // filesystems exist. Binds and different namespaces keep sharing
        // those exact objects, including any writable overlay upper.
        for view in overlays {
            let mut dirs = Vec::new();
            for (index, path) in view.layers {
                let source = arcs
                    .get(index as usize)
                    .and_then(Option::as_ref)
                    .ok_or("missing or cyclic guest overlay layer")?;
                dirs.push((Arc::clone(&source.fs), path));
            }
            let fs = super::Overlay::guest(dirs, view.read_only)
                .map_err(|e| format!("invalid guest overlay: {e}"))?;
            let m = Mount::new(String::new(), Box::new(fs), true);
            self.register(&m);
            let slot = arcs
                .get_mut(view.index)
                .filter(|m| m.is_none())
                .ok_or("duplicate guest overlay")?;
            *slot = Some(m);
        }
        for r in mounts {
            let base = arcs
                .get(r.fs)
                .and_then(Option::as_ref)
                .ok_or("a mount of no filesystem")?;
            let m = Mount {
                id: Mount::fresh_id(),
                point: normalize(&r.point),
                fs: Arc::clone(&base.fs),
                subdir: r.subdir.clone(),
                guest: r.guest,
                read_only: r.read_only,
                locked: r.locked,
                lock_read_only: r.lock_read_only,
                lock_from_master: r.lock_from_master,
                pivot_side: r.pivot_side,
                peer: r.peer,
                master: r.master,
                unbindable: r.unbindable,
            };
            if r.ns == 0 {
                self.mounts.push(m);
            } else {
                self.parked.entry(r.ns).or_default().push(m);
            }
        }
        self.current = 0;
        [self.pivots, self.groups, self.detached] = counters;
        Ok(())
    }

    /// Answer calls from here on for a task in mount namespace `ns` whose root
    /// directory is `root`. Cheap when nothing changes, as it almost never does.
    pub fn enter(&mut self, ns: u32, root: &str) {
        self.proc_view = None;
        if self.current != ns {
            self.forget_resolved();
            let incoming = self.parked.remove(&ns).unwrap_or_default();
            let outgoing = std::mem::replace(&mut self.mounts, incoming);
            self.parked.insert(self.current, outgoing);
            self.current = ns;
        }
        let root = if root == "/" { "" } else { root };
        if self.root != root {
            self.forget_resolved();
            root.clone_into(&mut self.root);
        }
    }

    /// Drop every resolved path [`Self::lookup`] would reuse: the mounts
    /// changed, or a directory may have gone (and a symlink taken its place).
    fn forget_resolved(&mut self) {
        for r in &mut self.resolved {
            r.reusable = false;
        }
    }

    /// Resolve `abs_path` — its canonical form, the mount serving it and its
    /// path there — or find it resolved already: the index of the answer in
    /// [`Self::resolved`], good until the next lookup.
    fn lookup(&mut self, abs_path: &str) -> usize {
        if let Some(i) = self
            .resolved
            .iter()
            .position(|r| r.reusable && r.key == abs_path)
        {
            return i;
        }
        let (canon, reusable) = self.canonicalize(abs_path);
        let mount = self.best_mount(&canon);
        let slot = if self.resolved.len() < RESOLVED {
            self.resolved.push(Resolved::default());
            self.resolved.len() - 1
        } else {
            let i = self.next_resolved;
            self.next_resolved = (i + 1) % RESOLVED;
            i
        };
        let mut r = std::mem::take(&mut self.resolved[slot]);
        r.rel.clear();
        if let Some(i) = mount {
            let m = self.mount_ref(i);
            m.fs_path_into(rel_below(&canon, &m.point), &mut r.rel);
        }
        abs_path.clone_into(&mut r.key);
        r.canon = canon;
        r.mount = mount;
        r.reusable = reusable;
        self.resolved[slot] = r;
        slot
    }

    /// Start mount namespace `new` as a copy of `from`. The two share filesystems,
    /// but mounting or unmounting in one no longer shows in the other.
    ///
    /// With `lock_inherited`, the copy is going to a less privileged user namespace,
    /// which gets these mounts as they are: it can stack on them, but can't uncover
    /// what's beneath one or make a read-only one writable.
    pub fn copy_namespace(&mut self, from: u32, new: u32, lock_inherited: bool) {
        let mut copy = if from == self.current {
            self.mounts.clone()
        } else {
            self.parked.get(&from).cloned().unwrap_or_default()
        };
        if lock_inherited {
            for m in &mut copy {
                m.locked = true;
                m.lock_read_only |= m.read_only;
                // What was shared reaches it only one way: it's a slave here.
                if m.peer != 0 {
                    m.master = m.peer;
                    m.peer = 0;
                }
                m.lock_from_master = m.master != 0;
            }
        }
        self.parked.insert(new, copy);
    }

    /// Forget the mounts of namespaces not in `in_use`.
    pub fn collect_namespaces(&mut self, in_use: &[u32]) {
        self.parked.retain(|ns, _| *ns == 0 || in_use.contains(ns));
    }

    /// The mount namespace calls are answered for ([`Self::enter`]).
    pub(crate) fn current_namespace(&self) -> u32 {
        self.current
    }

    /// How many mount namespaces exist.
    #[must_use]
    pub fn namespace_count(&self) -> usize {
        self.parked.len() + 1
    }

    /// Bind `source` (a directory or file, as seen now) onto `target`. With
    /// `recursive`, mounts below `source` come along, as `MS_REC` asks.
    pub fn bind(&mut self, source: &str, target: &str, recursive: bool) -> io::Result<()> {
        let source = self.canonical(source);
        let target = normalize(target);
        let i = self.best_mount(&source).ok_or_else(enoent)?;
        if self.mount_ref(i).unbindable {
            return Err(einval());
        }
        // A bind mount of a shared mount is its peer, and of a slave a slave of
        // the same master (Linux's clone_mnt), so it keeps getting what they get.
        let mut new = vec![Mount {
            id: Mount::fresh_id(),
            point: target.clone(),
            subdir: self
                .mount_ref(i)
                .fs_path(&relative_to(&source, &self.mount_ref(i).point)),
            guest: true,
            locked: false,
            ..self.mount_ref(i).clone()
        }];
        // A mount on top of a directory hides its former submounts. Those
        // are attached to the lower layer, not to the tree being copied.
        for m in self.mounts.iter().skip(i.saturating_add(1)) {
            if m.point == source
                || !path_has_prefix(&m.point, &source)
                || detached_root(&m.point).is_some()
            {
                continue;
            }
            // Omitting a locked submount would reveal what it covers.
            // Recursive copies must keep those submounts locked as well.
            if !recursive || m.unbindable {
                if m.locked {
                    return Err(einval());
                }
                continue;
            }
            new.push(Mount {
                id: Mount::fresh_id(),
                point: normalize(&format!("{target}/{}", relative_to(&m.point, &source))),
                guest: true,
                ..m.clone()
            });
        }
        self.attach(new);
        Ok(())
    }

    /// Move the mount at `from`, and any below it, to `to` (`MS_MOVE`).
    pub fn move_mount(&mut self, from: &str, to: &str) -> io::Result<()> {
        self.forget_resolved();
        let from = normalize(from);
        let to = normalize(to);
        let top = self.top_at(&from).ok_or_else(einval)?;
        if self.mounts[top].locked || path_has_prefix(&to, &from) {
            return Err(einval());
        }
        // Only move the top layer and its descendants, stacking them above
        // any mounts already at the destination.
        let mut moved = Vec::new();
        for mut m in self.mounts.split_off(top) {
            if path_has_prefix(&m.point, &from) {
                m.point = normalize(&format!("{to}/{}", relative_to(&m.point, &from)));
                moved.push(m);
            } else {
                self.mounts.push(m);
            }
        }
        self.mounts.extend(moved);
        self.open_remounted();
        Ok(())
    }

    /// The top mount at this point and, for AT_RECURSIVE, its children.
    /// Earlier entries at and below the point belong to covered layers.
    fn mount_targets(&self, point: &str, recursive: bool) -> io::Result<Vec<usize>> {
        let point = normalize(point);
        let top = self.top_at(&point).ok_or_else(einval)?;
        let mut targets = vec![top];
        if recursive {
            targets.extend((top + 1..self.mounts.len()).filter(|&i| {
                path_has_prefix(&self.mounts[i].point, &point) && self.mounts[i].point != point
            }));
        }
        Ok(targets)
    }

    /// Set whether writes through the mount at `point` are refused.
    pub fn set_read_only(&mut self, point: &str, read_only: bool) -> io::Result<()> {
        self.set_tree_read_only(point, read_only, false)
    }

    /// Change a bind tree atomically. A locked read-only child prevents
    /// making any part of the requested tree writable.
    pub(crate) fn set_tree_read_only(
        &mut self,
        point: &str,
        read_only: bool,
        recursive: bool,
    ) -> io::Result<()> {
        let targets = self.mount_targets(point, recursive)?;
        if !read_only && targets.iter().any(|&i| self.mounts[i].lock_read_only) {
            return Err(io::Error::from_raw_os_error(1)); // EPERM
        }
        for i in targets {
            self.mounts[i].read_only = read_only;
        }
        Ok(())
    }

    /// Whether a mount sits at exactly `point`.
    #[must_use]
    pub fn is_mount_point(&self, point: &str) -> bool {
        self.top_at(&normalize(point)).is_some()
    }

    /// The visible mount at exactly this path. A matching entry beneath an
    /// overmounted ancestor can't be addressed through the new tree.
    fn top_at(&self, point: &str) -> Option<usize> {
        self.best_mount(point)
            .filter(|&i| i != GLOBAL && self.mounts[i].point == point)
    }

    /// `pivot_root`: make `new_root` the root, moving the old root to `put_old`
    /// (which must be at or below `new_root`). Every path in this namespace's view
    /// changes; returns how to translate one, for the kernel's own stored paths.
    pub fn pivot_root(&mut self, new_root: &str, put_old: &str) -> io::Result<PivotMap> {
        self.forget_resolved();
        let new_root = normalize(new_root);
        let put_old = normalize(put_old);
        if !path_has_prefix(&put_old, &new_root) || new_root == "/" {
            return Err(einval());
        }
        let map = PivotMap {
            new_root: new_root.clone(),
            put_old: normalize(&format!("/{}", relative_to(&put_old, &new_root))),
        };
        // The new root is the mount on top at that path, with what's been mounted
        // on it since. Anything earlier at or below the path is hidden beneath it,
        // and goes with the old root.
        let top = self.top_at(&new_root).ok_or_else(einval)?;
        if self.mounts[top].locked {
            return Err(einval());
        }
        // A less privileged namespace may discard the old root as a unit.
        // Keep any inherited mounts stacked over it locked to that root.
        if let Some(root) = self.mounts.iter_mut().find(|m| m.point == "/") {
            root.locked = false;
        }
        self.pivots += 1;
        let (mut kept, mut old) = (Vec::new(), Vec::new());
        for (i, mut m) in std::mem::take(&mut self.mounts).into_iter().enumerate() {
            if detached_root(&m.point).is_some() {
                kept.push(m);
            } else if i >= top && path_has_prefix(&m.point, &new_root) {
                m.point = normalize(&format!("/{}", relative_to(&m.point, &new_root)));
                kept.push(m);
            } else {
                m.point = normalize(&format!("{}/{}", map.put_old, m.point));
                m.pivot_side = self.pivots;
                old.push(m);
            }
        }
        // The old root goes on top, which is what "pivot_root(".", ".")" relies on.
        kept.append(&mut old);
        self.mounts = kept;
        self.open_remounted();
        Ok(map)
    }

    /// The mounts as `/proc/self/mountinfo` shows them to a task with the current
    /// root.
    #[must_use]
    pub fn listing(&self) -> Vec<MountEntry> {
        self.mounts
            .iter()
            .filter(|m| detached_root(&m.point).is_none())
            .filter(|m| self.root.is_empty() || path_has_prefix(&m.point, &self.root))
            .map(|m| (m, m.lock().fs_type().to_string()))
            .map(|(m, fs_type)| MountEntry {
                point: if self.root.is_empty() {
                    m.point.clone()
                } else {
                    normalize(&format!("/{}", relative_to(&m.point, &self.root)))
                },
                subdir: m.subdir.clone(),
                read_only: m.read_only,
                fs_type,
                dev: self.devs.get(&fs_key(m)).copied().unwrap_or(1),
                source: self.source_of(m),
                peer: m.peer,
                master: m.master,
                unbindable: m.unbindable,
            })
            .collect()
    }

    /// A name for what `abs_path` refers to whichever namespace is looking: the
    /// filesystem and the path inside it. Two paths with the same identity are the
    /// same file, however they're mounted.
    pub fn identity(&mut self, abs_path: &str) -> String {
        let s = self.lookup(abs_path);
        let r = &self.resolved[s];
        match r.mount {
            Some(i) => {
                let fs = Arc::as_ptr(&self.mount_ref(i).fs).cast::<()>() as usize;
                format!("{fs:x}:{}", r.rel)
            }
            None => r.canon.clone(),
        }
    }

    /// A name for the socket at `abs_path` (which leads through no symlink):
    /// its device and inode, by whichever of its names it's reached; where
    /// there is no node, the place ([`Self::identity`]). With it, whether
    /// there is none.
    pub(crate) fn socket_identity(&mut self, abs_path: &str) -> (String, bool) {
        match self.stat(abs_path) {
            Some(a) => (socket_key((a.dev, a.inode)), false),
            None => (self.identity(abs_path), true),
        }
    }

    /// The cgroup `abs_path` names in a `cgroup2` mount, with the file in it
    /// if it names one, and the hierarchy it's in; `None` anywhere else.
    pub fn cgroup_at(
        &mut self,
        abs_path: &str,
    ) -> Option<(super::cgroupfs::SharedTree, u32, Option<String>)> {
        let s = self.lookup(abs_path);
        let r = &self.resolved[s];
        let mut fs = self.mount_ref(r.mount?).lock();
        let cg = fs.as_cgroupfs_mut()?;
        let (node, file) = cg.resolve(&r.rel)?;
        Some((cg.tree().clone(), node, file))
    }

    /// A namespace file bound to a guest path (e.g. /run/docker/netns/...).
    pub(crate) fn namespace_at(&mut self, path: &str) -> Option<(&'static str, u32)> {
        let (fs, rel) = self.resolve(path)?;
        if rel.is_empty() { fs.namespace() } else { None }
    }

    /// The type of the filesystem `abs_path` is on (`"tmpfs"`, `"proc"`, ...).
    pub fn fs_type_at(&mut self, abs_path: &str) -> Option<&'static str> {
        let s = self.lookup(abs_path);
        let i = self.resolved[s].mount?;
        Some(self.mount_ref(i).lock().fs_type())
    }

    /// The name within procfs, including through a bind mount. An ordinary
    /// file overmounted on a proc path must never acquire proc semantics.
    pub(crate) fn proc_path(&mut self, abs: &str) -> Option<&str> {
        let s = self.lookup(abs);
        let r = &self.resolved[s];
        (self.mount_ref(r.mount?).lock().fs_type() == "proc").then_some(r.rel.as_str())
    }

    /// Call a volume operation on a disk mount or the writable upper of
    /// a persistent overlay without giving up the mount's lock.
    #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
    pub(crate) fn with_qcow2<T>(
        &mut self,
        path: &str,
        f: impl FnOnce(&mut super::FsToolMount) -> T,
    ) -> Option<T> {
        let (mut fs, _) = self.resolve(path)?;
        fs.as_qcow2_mut().map(f)
    }

    /// The hierarchy a `cgroup2` mount shows, if there is one.
    #[must_use]
    pub fn cgroup_tree(&self) -> Option<super::cgroupfs::SharedTree> {
        self.mounts
            .iter()
            .find_map(|m| m.lock().as_cgroupfs_mut().map(|c| c.tree().clone()))
    }

    /// Run `f` on each mounted procfs, so the kernel can refresh its live
    /// per-process data before serving a `/proc` read.
    pub fn with_procfs(&mut self, mut f: impl FnMut(&mut super::ProcFs)) {
        for m in &self.mounts {
            if let Some(procfs) = m.lock().as_procfs_mut() {
                f(procfs);
            }
        }
    }

    /// Relative symlink `target`, found in directory `dir`. Worked out from inside
    /// the caller's root, so however many `..` it has, it can't climb out.
    #[must_use]
    pub fn join_relative(&self, dir: &str, target: &str) -> String {
        match dir.strip_prefix(self.root.as_str()) {
            Some(inside) if !self.root.is_empty() => self.join_root(&format!("{inside}/{target}")),
            _ => normalize(&format!("{dir}/{target}")),
        }
    }

    /// `abs_path`, read from the caller's root (`chroot`), in the namespace's terms.
    #[must_use]
    pub fn join_root(&self, abs_path: &str) -> String {
        normalize(&format!("{}/{}", self.root, normalize(abs_path)))
    }

    /// The mount owning `abs_path` and its path in that mount's filesystem, for a
    /// call that changes something: fails `EROFS` on a read-only mount.
    fn resolve_for_write(
        &mut self,
        abs_path: &str,
    ) -> io::Result<(MutexGuard<'_, Box<dyn MountFs>>, &str)> {
        let s = self.lookup(abs_path);
        let r = &self.resolved[s];
        let m = self.mount_ref(r.mount.ok_or_else(enoent)?);
        if m.read_only {
            return Err(io::Error::from_raw_os_error(30)); // EROFS
        }
        Ok((m.lock(), &r.rel))
    }

    /// As [`Self::resolve_for_write`], for a call that creates `abs_path`: on a
    /// read-only mount, a name that already exists is `EEXIST` rather than
    /// `EROFS`, as Linux looks the name up first. `mkdir -p` and sandbox setup
    /// tools rely on that to walk read-only trees.
    fn resolve_for_create(
        &mut self,
        abs_path: &str,
    ) -> io::Result<(MutexGuard<'_, Box<dyn MountFs>>, &str)> {
        let s = self.lookup(abs_path);
        let i = self.resolved[s].mount.ok_or_else(enoent)?;
        if self.mount_ref(i).read_only && self.stat_slot(s).is_some() {
            return Err(io::Error::from_raw_os_error(17)); // EEXIST
        }
        self.resolve_for_write(abs_path)
    }

    /// Charge every filesystem's in-memory contents to `quota`, now and for
    /// anything mounted later.
    pub fn attach_quota(&mut self, quota: &std::sync::Arc<crate::limits::Quota>) {
        for mount in &self.mounts {
            mount.lock().attach_quota(quota);
        }
        self.quota = Some(quota.clone());
    }

    /// Make ordinary tmpfs and writable overlay pages transferable on
    /// this VM. If the host cannot allocate a pool, keep streaming them.
    #[cfg(any(unix, nixvm_linux))]
    pub(crate) fn share_tmpfs(&mut self) {
        if self.tmp_pool.is_none()
            && let Ok(pool) = super::TmpPool::new()
        {
            self.attach_tmp_pool(pool);
        }
    }

    #[cfg(any(unix, nixvm_linux))]
    pub(crate) fn attach_tmp_pool(&mut self, pool: Arc<super::TmpPool>) {
        for (_, fs) in self.snapshot_tables().filesystems {
            fs.lock().unwrap().attach_tmp_pool(&pool);
        }
        self.tmp_pool = Some(pool);
    }

    #[cfg(any(unix, nixvm_linux))]
    pub(crate) fn tmpfs_fd(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        self.tmp_pool.as_ref().map(|pool| pool.fd())
    }

    #[cfg(any(unix, nixvm_linux))]
    pub(crate) fn tmpfs_id(&self) -> Option<u128> {
        self.tmp_pool.as_ref().map(|pool| pool.id())
    }

    #[cfg(any(unix, nixvm_linux))]
    pub(crate) fn publish_tmpfs(&self) {
        if let Some(pool) = &self.tmp_pool {
            pool.publish();
        }
    }

    /// Keep shared-memory filesystems' file contents in `store`, now and for
    /// anything mounted later.
    pub fn attach_pages(&mut self, store: &Arc<dyn super::PageStore>) {
        let parked = self.parked.values().flatten();
        for mount in self.mounts.iter().chain(parked).chain(self.global.as_ref()) {
            mount.lock().attach_pages(store);
        }
        self.pages = Some(Arc::clone(store));
    }

    /// The filesystem at [`GLOBAL_DIR`] (where memfds live), if any.
    pub(crate) fn global_fs(&self) -> Option<Arc<Mutex<Box<dyn MountFs>>>> {
        self.global.as_ref().map(|m| Arc::clone(&m.fs))
    }

    /// Mount `fs` at [`GLOBAL_DIR`], in every namespace at once.
    pub fn mount_global(&mut self, mut fs: Box<dyn MountFs>) {
        self.forget_resolved();
        if let Some(quota) = &self.quota {
            fs.attach_quota(quota);
        }
        if let Some(store) = &self.pages {
            fs.attach_pages(store);
        }
        let m = Mount::new(GLOBAL_DIR.to_string(), fs, false);
        self.register(&m);
        self.global = Some(m);
    }

    /// The id in the page store of `abs_path`'s contents, if a shared-memory
    /// filesystem keeps them there.
    pub fn page_id(&mut self, abs_path: &str) -> Option<u64> {
        let (mut fs, rel) = self.resolve(abs_path)?;
        fs.page_id(rel)
    }

    /// `abs_path`'s contents, if its filesystem says they never change
    /// ([`MountFs::page_source`]).
    pub fn page_source(&mut self, abs_path: &str) -> Option<Arc<dyn super::PageSource>> {
        let (mut fs, rel) = self.resolve(abs_path)?;
        fs.page_source(rel)
    }

    /// Charge every filesystem's growth on the host's disk to `quota`, now and for
    /// anything mounted later.
    pub fn attach_disk_quota(&mut self, quota: &std::sync::Arc<crate::limits::Quota>) {
        for mount in &self.mounts {
            mount.lock().attach_disk_quota(quota);
        }
        self.disk_quota = Some(quota.clone());
    }

    /// Mount `fs` at absolute `point`. Deeper mount points win via
    /// longest-prefix resolution.
    ///
    /// `point` is normalized (see `normalize`) before being stored, so
    /// callers may pass e.g. `"/dev/"` or `"/dev/../dev"` and still get the
    /// expected `"/dev"` mount point.
    pub fn mount(&mut self, point: impl Into<String>, mut fs: Box<dyn MountFs>) {
        #[cfg(any(unix, nixvm_linux))]
        if let Some(pool) = &self.tmp_pool {
            fs.attach_tmp_pool(pool);
        }
        self.forget_resolved();
        if let Some(quota) = &self.quota {
            fs.attach_quota(quota);
        }
        if let Some(quota) = &self.disk_quota {
            fs.attach_disk_quota(quota);
        }
        if let Some(store) = &self.pages {
            fs.attach_pages(store);
        }
        let m = Mount::new(normalize(&point.into()), fs, false);
        self.register(&m);
        // Embedder mounts can be supplied in any order. Put parents first
        // so the last matching mount is the deepest. Guest mounts instead
        // stack in syscall order and can cover an entire existing subtree.
        let at = self
            .mounts
            .iter()
            .position(|old| old.point != m.point && path_has_prefix(&old.point, &m.point));
        self.mounts.insert(at.unwrap_or(self.mounts.len()), m);
    }

    /// Give a newly mounted filesystem its device: the disk it registers, if
    /// it's on one, or a fresh anonymous device.
    fn register(&mut self, m: &Mount) {
        // Called exactly once for each new filesystem. A previous mount
        // may have been freed and its Arc address reused. In that case
        // replace the stale device number to keep mapped files distinct.
        let mut fs = m.lock();
        fs.attach_disks(&self.disks);
        let dev = fs
            .own_dev()
            .unwrap_or_else(|| self.disks.lock().unwrap().anon());
        if let Some(moves) = &self.node_moves {
            fs.attach_node_moves(dev, moves);
        }
        drop(fs);
        self.devs.insert(fs_key(m), dev);
    }

    /// Tell `moves` when a node of a mounted filesystem gets another inode
    /// number, for those mounted now and anything mounted later.
    pub(crate) fn attach_node_moves(&mut self, moves: Arc<dyn super::NodeMoves>) {
        for m in self.mounts.iter().chain(self.parked.values().flatten()) {
            if let Some(&dev) = self.devs.get(&fs_key(m)) {
                m.lock().attach_node_moves(dev, &moves);
            }
        }
        self.node_moves = Some(moves);
    }

    /// The mount namespace and root directory calls are answered for
    /// ([`Self::enter`]).
    pub(crate) fn entered(&self) -> (u32, String) {
        (self.current, self.root.clone())
    }

    /// [`Self::stat`] of `abs_path` as a task in mount namespace `ns` with
    /// root directory `root` names it, whatever namespace calls are
    /// answered for now (which stays as it is). `None` too for a namespace
    /// that isn't there any more.
    pub(crate) fn stat_in(&mut self, ns: u32, root: &str, abs_path: &str) -> Option<Attrs> {
        if ns != self.current && !self.parked.contains_key(&ns) {
            return None;
        }
        let (was, was_root) = (self.current, self.root.clone());
        self.enter(ns, root);
        let found = self.stat(abs_path);
        self.enter(was, &was_root);
        found
    }

    /// Whether the filesystem that is device `dev` is mounted anywhere, in
    /// any mount namespace.
    pub(crate) fn dev_mounted(&self, dev: u64) -> bool {
        self.mounts
            .iter()
            .chain(self.parked.values().flatten())
            .any(|m| self.devs.get(&fs_key(m)) == Some(&dev))
    }

    /// The device filesystem `fs` is, if it's mounted.
    pub(crate) fn fs_dev(&self, fs: &SharedFs) -> Option<u64> {
        self.devs
            .get(&(Arc::as_ptr(fs).cast::<()>() as usize))
            .copied()
    }

    /// The device of the filesystem mounted at `point`, in this mount
    /// namespace if there is one there, else in another.
    pub(crate) fn dev_at(&self, point: &str) -> Option<u64> {
        let m = if point == GLOBAL_DIR {
            self.global.as_ref()
        } else {
            let mut elsewhere = self.parked.values().flatten().rev();
            let here = self.mounts.iter().rev().find(|m| m.point == point);
            here.or_else(|| elsewhere.find(|m| m.point == point))
        };
        self.devs.get(&fs_key(m?)).copied()
    }

    /// The host's file behind `abs_path`, if it is in a host directory
    /// (see [`MountFs::host_handle`]).
    #[cfg(any(target_os = "linux", nixvm_linux))]
    pub(crate) fn host_handle(&mut self, abs_path: &str) -> Option<std::os::fd::OwnedFd> {
        let (mut fs, rel) = self.resolve(abs_path)?;
        fs.host_handle(rel)
    }

    /// Where mount `m` is mounted from, as `mountinfo` says.
    fn source_of(&self, m: &Mount) -> String {
        let dev = self.devs.get(&fs_key(m)).copied().unwrap_or(1);
        let disks = self.disks.lock().unwrap();
        disks.list().iter().find(|d| d.dev == dev).map_or_else(
            || m.lock().fs_type().to_string(),
            |d| format!("/dev/{}", d.name),
        )
    }

    /// The VM's disks.
    #[must_use]
    pub fn disks(&self) -> super::blockdev::SharedDisks {
        self.disks.clone()
    }

    /// Mount `i` of [`Self::best_mount`]'s answers.
    fn mount_ref(&self, i: usize) -> &Mount {
        if i == GLOBAL {
            self.global.as_ref().expect("the global mount")
        } else {
            &self.mounts[i]
        }
    }

    /// Substitute the current reader's private view for a proc mount,
    /// including any bind mounts of its subtrees.
    fn fs_for_reader(&self, i: usize) -> MutexGuard<'_, Box<dyn MountFs>> {
        let fs = self.mount_ref(i).lock();
        if let Some(view) = &self.proc_view
            && fs.fs_type() == "proc"
        {
            drop(fs);
            return view.lock().unwrap();
        }
        fs
    }

    /// The device of mount `i`'s filesystem.
    fn dev_of(&self, i: usize) -> u64 {
        self.devs
            .get(&fs_key(self.mount_ref(i)))
            .copied()
            .unwrap_or(1)
    }

    /// The disk holding `abs_path`'s contents, if they're on one (see
    /// [`MountFs::data_dev`]).
    pub fn data_dev(&mut self, abs_path: &str) -> Option<u64> {
        let (mut fs, rel) = self.resolve(abs_path)?;
        fs.data_dev(rel)
    }

    /// Mount `fs` at `point` on the guest's behalf (`mount(2)`); it stacks
    /// over whatever was there and can be removed with [`Self::unmount`].
    pub fn mount_guest(&mut self, point: &str, fs: Box<dyn MountFs>) {
        self.mount_guest_with_mode(point, fs, false);
    }

    /// Pin a guest directory to its original filesystem, as for a bind.
    /// A submount hidden by this translation might otherwise expose data
    /// outside a container's view of the source.
    fn overlay_dir(&mut self, path: &str, writable: bool) -> io::Result<(SharedFs, String)> {
        let s = self.lookup(path);
        let r = &self.resolved[s];
        let m = self.mount_ref(r.mount.ok_or_else(enoent)?);
        if writable && (m.read_only || m.lock_read_only || m.lock().read_only()) {
            return Err(io::Error::from_raw_os_error(30));
        }
        if m.unbindable
            || self
                .mounts
                .iter()
                .any(|sub| sub.point != r.canon && path_has_prefix(&sub.point, &r.canon))
        {
            return Err(io::Error::from_raw_os_error(22));
        }
        match m.lock().stat(&r.rel) {
            Some(a) if a.kind == NodeKind::Dir => {}
            Some(_) => return Err(io::Error::from_raw_os_error(20)),
            None => return Err(enoent()),
        }
        Ok((Arc::clone(&m.fs), r.rel.clone()))
    }

    pub(crate) fn guest_overlay(
        &mut self,
        lower: &[String],
        upper_work: Option<(&str, &str)>,
    ) -> io::Result<super::Overlay> {
        let mut dirs = lower
            .iter()
            .map(|path| self.overlay_dir(path, false))
            .collect::<io::Result<Vec<_>>>()?;
        if let Some((upper, work)) = upper_work {
            let upper = self.overlay_dir(upper, true)?;
            let work = self.overlay_dir(work, true)?;
            if !Arc::ptr_eq(&upper.0, &work.0) {
                return Err(io::Error::from_raw_os_error(18)); // EXDEV
            }
            dirs.push(upper);
            if dirs.iter().any(|(fs, path)| {
                Arc::ptr_eq(fs, &work.0) && super::overlay::guest::overlap(path, &work.1)
            }) {
                return Err(io::Error::from_raw_os_error(22));
            }
        }
        let overlay = super::Overlay::guest(dirs, upper_work.is_none())?;
        if let Some((_, work)) = upper_work {
            // Linux creates this private scratch directory. overlay2
            // explicitly chowns it after a successful mount.
            let scratch = format!("{work}/work");
            match self.stat(&scratch) {
                None => self.mkdir(&scratch, 0o700)?,
                Some(a) if a.kind == NodeKind::Dir => {}
                Some(_) => return Err(io::Error::from_raw_os_error(22)),
            }
        }
        Ok(overlay)
    }

    /// Set the mount mode before propagation so peers get the same restrictions.
    pub(crate) fn mount_guest_with_mode(
        &mut self,
        point: &str,
        mut fs: Box<dyn MountFs>,
        read_only: bool,
    ) {
        self.forget_resolved();
        #[cfg(any(unix, nixvm_linux))]
        if let Some(pool) = &self.tmp_pool {
            fs.attach_tmp_pool(pool);
        }
        if let Some(quota) = &self.quota {
            fs.attach_quota(quota);
        }
        if let Some(quota) = &self.disk_quota {
            fs.attach_disk_quota(quota);
        }
        if let Some(store) = &self.pages {
            fs.attach_pages(store);
        }
        let mut m = Mount::new(normalize(point), fs, true);
        m.read_only = read_only;
        self.register(&m);
        self.attach(vec![m]);
    }

    /// Add `tree` (a mount, then any below it) where its first mount says, and
    /// propagate it: under a shared mount the tree becomes shared, and a copy
    /// of it goes under each of that mount's peers and their slaves, in every
    /// namespace (Linux's `propagate_mnt`).
    fn attach(&mut self, mut tree: Vec<Mount>) {
        self.forget_resolved();
        let Some(top_point) = tree.first().map(|m| m.point.clone()) else {
            return;
        };
        let parent = self
            .best_mount(&top_point)
            .map(|i| self.mount_ref(i).clone());
        let Some(parent) = parent.filter(|p| p.peer != 0) else {
            self.mounts.extend(tree);
            self.open_remounted();
            return;
        };
        for m in &mut tree {
            if m.peer == 0 {
                m.peer = self.fresh_group();
            }
        }
        // Where the tree sits in the parent's filesystem.
        let at = parent.fs_path(&relative_to(&top_point, &parent.point));
        // Each step: a peer group to copy into, and the peer group and master
        // each tree mount's copies there get.
        let groups: Vec<u32> = tree.iter().map(|m| m.peer).collect();
        let mut queue = vec![(parent.peer, groups, vec![0u32; tree.len()])];
        let mut seen = std::collections::BTreeSet::new();
        let mut copies: Vec<(u32, Mount)> = Vec::new();
        while let Some((group, peers, masters)) = queue.pop() {
            if !seen.insert(group) {
                continue;
            }
            for (ns, target) in self.all_mounts() {
                let is_source = ns == self.current && target.point == parent.point;
                let place = |copies: &mut Vec<(u32, Mount)>, peers: &[u32], masters: &[u32]| {
                    let Some(at_target) = path_strip(&at, &target.subdir) else {
                        return;
                    };
                    let point = normalize(&format!("{}/{at_target}", target.point));
                    for (k, m) in tree.iter().enumerate() {
                        let inherited = target.lock_from_master && masters[k] != 0;
                        copies.push((
                            ns,
                            Mount {
                                id: Mount::fresh_id(),
                                point: normalize(&format!(
                                    "{point}/{}",
                                    relative_to(&m.point, &top_point)
                                )),
                                guest: true,
                                locked: m.locked || inherited,
                                lock_read_only: m.lock_read_only || (inherited && m.read_only),
                                lock_from_master: m.lock_from_master || inherited,
                                pivot_side: target.pivot_side,
                                peer: peers[k],
                                master: masters[k],
                                ..m.clone()
                            },
                        ));
                    }
                };
                if target.peer == group && !is_source && Arc::ptr_eq(&target.fs, &parent.fs) {
                    place(&mut copies, &peers, &masters);
                } else if target.master == group && Arc::ptr_eq(&target.fs, &parent.fs) {
                    if target.peer == 0 {
                        place(&mut copies, &vec![0; tree.len()], &peers);
                    } else {
                        // A slave that's shared too: its peers get copies that
                        // are peers of each other and slaves of these.
                        let fresh: Vec<u32> = (0..tree.len()).map(|_| 0).collect();
                        queue.push((target.peer, fresh, peers.clone()));
                    }
                }
            }
            // Peer groups for a level whose copies are shared among themselves.
            for (_, peers, _) in &mut queue {
                for g in peers.iter_mut() {
                    if *g == 0 {
                        self.groups += 1;
                        *g = self.groups;
                    }
                }
            }
        }
        self.mounts.extend(tree);
        for (ns, m) in copies {
            self.list_mut(ns).push(m);
        }
        self.open_remounted();
    }

    /// Every mount, in any namespace, that gets what happens below the mounts
    /// of peer group `group`: its peers, their slaves, and so on down.
    fn receivers(&self, group: u32) -> Vec<(u32, Mount)> {
        let all = self.all_mounts();
        let mut groups = vec![group];
        let mut out = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        while let Some(g) = groups.pop() {
            if !seen.insert(g) {
                continue;
            }
            for (ns, m) in &all {
                if m.peer == g || m.master == g {
                    out.push((*ns, m.clone()));
                    if m.master == g && m.peer != 0 {
                        groups.push(m.peer);
                    }
                }
            }
        }
        out
    }

    /// The mount at `self.mounts[i]` is about to go: under a shared parent,
    /// its copies under the parent's peers and slaves go too, where nothing is
    /// mounted below them (Linux's `propagate_umount`).
    fn propagate_unmount(&mut self, i: usize) {
        self.forget_resolved();
        let gone = self.mounts[i].clone();
        let parent = Self::owner(&self.mounts[..i], &gone.point).map(|j| self.mounts[j].clone());
        let Some(parent) = parent.filter(|p| p.peer != 0) else {
            return;
        };
        let at = parent.fs_path(&relative_to(&gone.point, &parent.point));
        let current = self.current;
        for (ns, target) in self.receivers(parent.peer) {
            if (ns == current && target.point == parent.point)
                || !Arc::ptr_eq(&target.fs, &parent.fs)
            {
                continue;
            }
            let Some(below) = path_strip(&at, &target.subdir) else {
                continue;
            };
            let point = normalize(&format!("{}/{below}", target.point));
            let list = self.list_mut(ns);
            let Some(k) = Self::owner(list, &point) else {
                continue;
            };
            if list[k].point == point
                && Arc::ptr_eq(&list[k].fs, &gone.fs)
                && !list[k + 1..]
                    .iter()
                    .any(|m| path_has_prefix(&m.point, &point))
            {
                list.remove(k);
            }
        }
    }

    fn fresh_group(&mut self) -> u32 {
        self.groups += 1;
        self.groups
    }

    /// Every mount of every namespace, with its namespace.
    fn all_mounts(&self) -> Vec<(u32, Mount)> {
        let current = self.mounts.iter().map(|m| (self.current, m.clone()));
        let parked = self
            .parked
            .iter()
            .flat_map(|(&ns, list)| list.iter().map(move |m| (ns, m.clone())));
        current.chain(parked).collect()
    }

    /// Namespace `ns`'s mount list.
    fn list_mut(&mut self, ns: u32) -> &mut Vec<Mount> {
        self.forget_resolved();
        if ns == self.current {
            &mut self.mounts
        } else {
            self.parked.entry(ns).or_default()
        }
    }

    /// Change how the mount at `point` (and with `recursive`, every mount below
    /// it) propagates: `mount --make-shared`, `--make-slave`, `--make-private`,
    /// `--make-unbindable`. `EINVAL` if `point` isn't a mount point.
    pub fn set_propagation(
        &mut self,
        point: &str,
        kind: Propagation,
        recursive: bool,
    ) -> io::Result<()> {
        for i in self.mount_targets(point, recursive)? {
            match kind {
                Propagation::Shared => {
                    if self.mounts[i].peer == 0 {
                        self.mounts[i].peer = self.fresh_group();
                    }
                    self.mounts[i].unbindable = false;
                }
                Propagation::Private => {
                    let m = &mut self.mounts[i];
                    (m.peer, m.master, m.unbindable) = (0, 0, false);
                    m.lock_from_master = false;
                }
                Propagation::Unbindable => {
                    let m = &mut self.mounts[i];
                    (m.peer, m.master, m.unbindable) = (0, 0, true);
                    m.lock_from_master = false;
                }
                Propagation::Slave => {
                    // A shared mount becomes a slave of the group it leaves, if
                    // anything is left in it; one that's neither stays private.
                    let group = self.mounts[i].peer;
                    if group != 0 {
                        let others = self
                            .all_mounts()
                            .iter()
                            .filter(|(_, m)| m.peer == group)
                            .count()
                            > 1;
                        let m = &mut self.mounts[i];
                        if others {
                            m.master = group;
                        }
                        m.peer = 0;
                    }
                    self.mounts[i].unbindable = false;
                }
            }
        }
        Ok(())
    }

    /// Remove the most recent mount at exactly `point`: `Ok` if a guest mount
    /// went, `EBUSY` for one of the embedder's (the VM's own /proc, /dev, …),
    /// `EINVAL` if nothing is mounted there.
    pub fn unmount(&mut self, point: &str, detach: bool) -> io::Result<Option<PathMove>> {
        self.forget_resolved();
        let point = normalize(point);
        let Some(i) = self.top_at(&point) else {
            return Err(einval());
        };
        if self.mounts[i].locked {
            return Err(einval());
        }
        // Outside the initial namespace nothing is the VM's own: a container that
        // pivoted away from its old root drops those mounts like any other.
        if !self.mounts[i].guest && self.current == 0 {
            return Err(io::Error::from_raw_os_error(16)); // EBUSY
        }
        let child =
            |m: &Mount| detached_root(&m.point).is_none() && path_has_prefix(&m.point, &point);
        // Earlier descendants are attached to the covered layer. Including
        // them here would let detaching an overmount remove inherited locks.
        if !detach && self.mounts[i + 1..].iter().any(child) {
            return Err(io::Error::from_raw_os_error(16)); // EBUSY
        }
        // A failed unmount must leave peers intact. Propagation can remove a
        // peer earlier in this same namespace, so find our index again.
        self.propagate_unmount(i);
        let i = self.top_at(&point).ok_or_else(einval)?;
        if !detach {
            self.mounts.remove(i);
            self.open_remounted();
            return Ok(None);
        }
        // Linux keeps a detached mount alive for anything still using it. Paths are
        // what's held here, so it moves somewhere no guest path can name (a path from
        // the guest has no NUL in it), for the caller to send those users after it.
        let hidden = format!("/{DETACHED_MARK}{}", self.detached);
        self.detached += 1;
        for m in &mut self.mounts[i..] {
            if child(m) {
                m.point = normalize(&format!("{hidden}/{}", relative_to(&m.point, &point)));
            }
        }
        self.open_remounted();
        Ok(Some(PathMove {
            from: point,
            to: hidden,
        }))
    }

    /// Keep `paths`, as mount namespace `from` resolves them, reachable from the
    /// current namespace: what a task's open files need when it joins another
    /// one, since Linux's still name the file they were opened on. Each path's
    /// mount is shared under a hidden name, like a detached mount, and the path
    /// to use from now on is returned in its place (`None`: nothing there to
    /// carry). [`Self::collect_detached`] drops them once unused.
    pub fn carry_from(&mut self, from: u32, paths: &[String]) -> Vec<Option<String>> {
        self.carry_shared(from, paths, &[])
    }

    /// An fd table shared across a mount namespace change must keep
    /// resolving its open files in every namespace that uses the table.
    pub(crate) fn carry_shared(
        &mut self,
        from: u32,
        paths: &[String],
        peers: &[u32],
    ) -> Vec<Option<String>> {
        self.forget_resolved();
        if from == self.current {
            return paths.iter().cloned().map(Some).collect();
        }
        let Some(source) = self.parked.get(&from) else {
            return vec![None; paths.len()];
        };
        let mut carried: BTreeMap<usize, String> = BTreeMap::new();
        let mut added = Vec::new();
        let mut out = Vec::with_capacity(paths.len());
        for path in paths {
            let path = normalize(path);
            if path_has_prefix(&path, GLOBAL_DIR) {
                out.push(Some(path));
                continue;
            }
            let Some(i) = Self::owner(source, &path) else {
                out.push(None);
                continue;
            };
            let hidden = carried.entry(i).or_insert_with(|| {
                // A peer still in the source namespace must see its original
                // mount path through /proc/self/fd (e.g. /sys/fs/cgroup).
                let point = &source[i].point;
                let name = detached_root(point).map_or(point.as_str(), |r| &point[r.len()..]);
                let hidden = normalize(&format!("/{DETACHED_MARK}{}{name}", self.detached));
                self.detached += 1;
                added.push(Mount {
                    id: Mount::fresh_id(),
                    point: hidden.clone(),
                    peer: 0,
                    master: 0,
                    ..source[i].clone()
                });
                hidden
            });
            out.push(Some(normalize(&format!(
                "{hidden}/{}",
                relative_to(&path, &source[i].point)
            ))));
        }
        for peer in peers {
            if let Some(mounts) = self.parked.get_mut(peer) {
                mounts.extend(added.iter().cloned());
            }
        }
        self.mounts.extend(added);
        out
    }

    /// Drop detached mounts nothing refers to any more. `in_use` is every path held
    /// on behalf of a task, but for those of open files ([`OpenPath`]), which
    /// count by themselves.
    pub fn collect_detached(&mut self, in_use: &[&str]) {
        let open = self.open_paths();
        let is_used = |root: &str| {
            let open = open.iter().map(|p| &**p);
            in_use
                .iter()
                .copied()
                .chain(open)
                .any(|p| path_has_prefix(p, root))
        };
        let roots: Vec<String> = self
            .mounts
            .iter()
            .filter_map(|m| detached_root(&m.point))
            .map(str::to_string)
            .collect();
        let dead: Vec<String> = roots.into_iter().filter(|r| !is_used(r)).collect();
        if dead.is_empty() {
            return;
        }
        self.forget_resolved();
        self.mounts
            .retain(|m| detached_root(&m.point).is_none_or(|r| !dead.iter().any(|d| d == r)));
        for mounts in self.parked.values_mut() {
            mounts.retain(|m| detached_root(&m.point).is_none_or(|r| !dead.iter().any(|d| d == r)));
        }
    }

    /// A later mount over any ancestor hides the earlier tree, including
    /// its more specific mount points. A detached tree has its own root.
    fn owner(mounts: &[Mount], path: &str) -> Option<usize> {
        mounts.iter().rposition(|m| {
            path_has_prefix(path, &m.point) && (m.point != "/" || detached_root(path).is_none())
        })
    }

    /// Index of the visible mount owning `abs_path`.
    ///
    /// `abs_path` must already be normalized (callers go through [`resolve`]
    /// or normalize explicitly, e.g. [`rename`]) so that prefix matching
    /// happens at path-component boundaries only: `/dev` matches `/dev` and
    /// `/dev/null` but never `/devfoo`.
    ///
    /// [`resolve`]: Self::resolve
    /// [`rename`]: Self::rename
    fn best_mount(&self, abs_path: &str) -> Option<usize> {
        if self.global.is_some() && path_has_prefix(abs_path, GLOBAL_DIR) {
            return Some(GLOBAL);
        }
        Self::owner(&self.mounts, abs_path)
    }

    /// Find the backend owning `abs_path` and the path relative to its mount
    /// point. Returns the visible matching mount.
    ///
    /// `abs_path` is defensively normalized here (collapsing `//`, resolving
    /// `.`/`..` lexically without escaping `/`, and dropping any trailing
    /// slash) before being matched against mount points. The kernel layer
    /// already normalizes guest paths before calling into the mount table,
    /// but `MountTable` doesn't rely on that: an exact mount point (e.g.
    /// `stat("/dev")`) resolves to the backend's root (empty relative path),
    /// and equivalent spellings of a path (`/a/./b`, `/a//b`, `/a/x/../b`)
    /// all resolve to the same `(backend, relative path)` pair.
    fn resolve(&mut self, abs_path: &str) -> Option<(MutexGuard<'_, Box<dyn MountFs>>, &str)> {
        let s = self.lookup(abs_path);
        let r = &self.resolved[s];
        Some((self.fs_for_reader(r.mount?), &r.rel))
    }

    /// `abs_path` with its final component's symlink chain followed — inside
    /// this mount table, so an absolute target (`/bin/sh -> /bin/busybox`)
    /// resolves against the guest root, never the host's. `None` for a loop
    /// (more than 40 hops) or a dangling intermediate link.
    pub fn follow(&mut self, abs_path: &str) -> Option<String> {
        let mut p = normalize(abs_path);
        for _ in 0..SYMLINK_MAX {
            // The link's directories resolved first: a relative target is read
            // from where the link really is. Debian's `/lib64 -> usr/lib64`
            // holds `ld-linux-x86-64.so.2 -> ../lib/x86_64-linux-gnu/…`, whose
            // `..` is `/usr`, not `/`.
            p = self.canonical(&p);
            match self.stat_raw(&p) {
                Some(a) if a.kind == NodeKind::Symlink => {
                    let target = self.readlink(&p).ok()?;
                    let dir = p.rfind('/').map_or("", |i| &p[..i]);
                    p = if target.split('/').any(|c| c == "..") {
                        self.resolve_dotdot(dir, &target)
                    } else if target.starts_with('/') {
                        self.join_root(&target)
                    } else {
                        self.join_relative(dir, &target)
                    };
                }
                _ => return Some(p),
            }
        }
        None
    }

    /// Read a whole file, following symlinks as [`Self::follow`] does — how
    /// the host side loads the initial program and its dynamic linker.
    pub fn read_file(&mut self, abs_path: &str) -> Option<Vec<u8>> {
        let path = self.follow(abs_path)?;
        let size = self.stat(&path)?.size as usize;
        // A sparse file can claim any size at all.
        let mut buf = Vec::new();
        buf.try_reserve_exact(size).ok()?;
        buf.resize(size, 0);
        let mut off = 0;
        while off < size {
            match self.read_at(&path, off as u64, &mut buf[off..]) {
                Ok(0) => break,
                Ok(n) => off += n,
                Err(_) => return None,
            }
        }
        buf.truncate(off);
        Some(buf)
    }

    pub fn stat(&mut self, abs_path: &str) -> Option<Attrs> {
        let s = self.lookup(abs_path);
        self.stat_slot(s)
    }

    /// `stat` of the path [`Self::lookup`] resolved into entry `s`.
    fn stat_slot(&self, s: usize) -> Option<Attrs> {
        let r = &self.resolved[s];
        let i = r.mount?;
        let mut a = self.fs_for_reader(i).stat(&r.rel)?;
        a.dev = self.dev_of(i);
        Some(a)
    }

    /// `stat` of an already-canonical path, without resolving symlinks.
    fn stat_raw(&mut self, abs_path: &str) -> Option<Attrs> {
        let i = self.best_mount(abs_path)?;
        let rel = self
            .mount_ref(i)
            .fs_path(&relative_to(abs_path, &self.mount_ref(i).point));
        let mut a = self.fs_for_reader(i).stat(&rel)?;
        a.dev = self.dev_of(i);
        Some(a)
    }

    /// `abs_path`, normalized, with every symlink among its directories
    /// followed (the final component is left alone: whether to follow it is
    /// the caller's choice, e.g. `stat` vs `lstat`). Backends only know their
    /// own paths, so a link to a directory — possibly on another mount, like
    /// Alpine's `/var/lib/nginx/logs -> /var/log/nginx` — is resolved here.
    /// A symlink loop leaves the path as is, for the backend to fail on.
    pub(crate) fn canonical(&mut self, abs_path: &str) -> String {
        let s = self.lookup(abs_path);
        self.resolved[s].canon.clone()
    }

    /// Whether `abs_path`, normalized, is a directory with no symlink on the
    /// way to it.
    pub(crate) fn is_real_dir(&mut self, abs_path: &str) -> bool {
        self.stat_raw(abs_path)
            .is_some_and(|a| a.kind == NodeKind::Dir)
    }

    /// [`Self::canonical`], worked out, and whether no symlink was involved
    /// (so the answer holds until [`Self::forget_resolved`]).
    fn canonicalize(&mut self, abs_path: &str) -> (String, bool) {
        let path = normalize(abs_path);
        // Fast path: the parent is a real directory, so no symlink is involved.
        let parent = match path.rfind('/') {
            Some(0) | None => return (path, true),
            Some(i) => &path[..i],
        };
        if self
            .stat_raw(parent)
            .is_some_and(|a| a.kind == NodeKind::Dir)
        {
            return (path, true);
        }
        (self.canonical_slow(path), false)
    }

    /// [`Self::canonical`] of normalized `path` whose parent isn't simply a
    /// directory, walked a component at a time.
    fn canonical_slow(&mut self, path: String) -> String {
        let mut done = String::new();
        let mut rest: Vec<String> = path
            .split('/')
            .rev()
            .filter(|c| !c.is_empty())
            .map(str::to_string)
            .collect();
        let mut hops = 0;
        while let Some(c) = rest.pop() {
            if c == "." {
                continue;
            }
            if c == ".." {
                // `..` stops at the root, wherever that's been moved to.
                if done.len() > self.root.len() {
                    done.truncate(done.rfind('/').unwrap_or(0));
                }
                continue;
            }
            let cand = format!("{done}/{c}");
            if rest.is_empty() {
                done = cand;
                break;
            }
            match self.stat_raw(&cand) {
                Some(a) if a.kind == NodeKind::Symlink => {
                    hops += 1;
                    let Some(target) = (hops <= SYMLINK_MAX)
                        .then(|| {
                            let i = self.best_mount(&cand)?;
                            let m = &self.mount_ref(i);
                            let rel = m.fs_path(&relative_to(&cand, &m.point));
                            self.fs_for_reader(i).readlink(&rel).ok()
                        })
                        .flatten()
                    else {
                        return path;
                    };
                    if target.starts_with('/') {
                        // Absolute: from the caller's root, not the namespace's.
                        done.clone_from(&self.root);
                    }
                    rest.extend(
                        target
                            .split('/')
                            .rev()
                            .filter(|c| !c.is_empty())
                            .map(str::to_string),
                    );
                }
                // A missing or non-directory component: the rest can't
                // resolve; let the backend report it.
                None => {
                    done = cand;
                    for c in rest.drain(..).rev() {
                        done.push('/');
                        done.push_str(&c);
                    }
                    return normalize(&done);
                }
                Some(_) => done = cand,
            }
        }
        if done.is_empty() {
            "/".to_string()
        } else {
            done
        }
    }

    /// Where a lookup of `rel` from directory `base` (the caller's root when
    /// `rel` is absolute) gets to, as an absolute path with no `.` or `..`.
    ///
    /// A `..` is the parent of the directory the lookup has reached, not of
    /// the name written before it: a symlink before a `..` is followed first,
    /// and a name before one that is missing or not a directory fails the
    /// lookup (`nonexist/../f` is `ENOENT` though `f` is there). Such a path
    /// comes back naming something under that missing name, for the call to
    /// fail on. `..` stops at the caller's root. Components after the last
    /// `..` are left as they are, symlinks included.
    pub fn resolve_dotdot(&mut self, base: &str, rel: &str) -> String {
        let is_dotdot = |c: &String| c == "..";
        let mut done = if rel.starts_with('/') {
            self.root.clone()
        } else {
            normalize(base)
        };
        if done == "/" {
            done.clear();
        }
        let mut rest: Vec<String> = rel
            .split('/')
            .rev()
            .filter(|c| !c.is_empty() && *c != ".")
            .map(str::to_string)
            .collect();
        let mut hops = 0;
        while let Some(c) = rest.pop() {
            if c == ".." {
                // A base outside the root (a cwd from before `chroot`) keeps
                // resolving where it is.
                let floor = if !self.root.is_empty() && path_has_prefix(&done, &self.root) {
                    self.root.len()
                } else {
                    0
                };
                if done.len() > floor {
                    done.truncate(done.rfind('/').unwrap_or(0));
                }
                continue;
            }
            let cand = format!("{done}/{c}");
            if !rest.iter().any(is_dotdot) {
                done = cand;
                break;
            }
            let target = match self.stat_raw(&cand) {
                Some(a) if a.kind == NodeKind::Dir => {
                    done = cand;
                    continue;
                }
                Some(a) if a.kind == NodeKind::Symlink => {
                    hops += 1;
                    (hops <= SYMLINK_MAX)
                        .then(|| self.readlink(&cand).ok())
                        .flatten()
                }
                _ => None,
            };
            let Some(target) = target else {
                // Nothing to take the parent of: name something under it,
                // which no call finds or can create.
                done = cand;
                rest.retain(|c| !is_dotdot(c));
                if rest.is_empty() {
                    rest.push(NO_PARENT.to_string());
                }
                break;
            };
            if target.starts_with('/') {
                // Absolute: from the caller's root, not the namespace's.
                done.clone_from(&self.root);
            }
            rest.extend(
                target
                    .split('/')
                    .rev()
                    .filter(|c| !c.is_empty() && *c != ".")
                    .map(str::to_string),
            );
        }
        for c in rest.iter().rev() {
            done.push('/');
            done.push_str(c);
        }
        if done.is_empty() {
            "/".to_string()
        } else {
            done
        }
    }

    /// Walk `rel` from directory `start` (the caller's root when `None`, or
    /// when `rel` is absolute) as a path lookup does, calling `may_search`
    /// with each directory a name is looked up in — `start` itself, each
    /// directory component, and those a symlink among them leads through,
    /// its target's root included. The last component is not looked at.
    /// Stops at a missing or non-directory component, leaving it to the call
    /// to report; `false` as soon as `may_search` refuses one.
    pub fn walk_dirs(
        &mut self,
        start: Option<&str>,
        rel: &str,
        may_search: &mut dyn FnMut(&Attrs) -> bool,
    ) -> bool {
        let root = |root: &str| {
            if root.is_empty() {
                "/".to_string()
            } else {
                root.to_string()
            }
        };
        let mut done = match start {
            Some(s) if !rel.starts_with('/') => {
                let s = normalize(s);
                self.follow(&s).unwrap_or(s)
            }
            _ => root(&self.root),
        };
        let Some(mut cur) = self.stat_raw(&done).filter(|a| a.kind == NodeKind::Dir) else {
            return true;
        };
        if done == "/" {
            done.clear();
        }
        let mut rest: Vec<String> = rel
            .split('/')
            .rev()
            .filter(|c| !c.is_empty())
            .map(str::to_string)
            .collect();
        let mut hops = 0;
        while let Some(c) = rest.pop() {
            if !may_search(&cur) {
                return false;
            }
            if c == "." {
                continue;
            }
            if c == ".." {
                if done.len() > self.root.len() {
                    done.truncate(done.rfind('/').unwrap_or(0));
                    match self.stat_raw(if done.is_empty() { "/" } else { &done }) {
                        Some(a) => cur = a,
                        None => return true,
                    }
                }
                continue;
            }
            if rest.is_empty() {
                return true;
            }
            let cand = format!("{done}/{c}");
            match self.stat_raw(&cand) {
                Some(a) if a.kind == NodeKind::Dir => {
                    done = cand;
                    cur = a;
                }
                Some(a) if a.kind == NodeKind::Symlink => {
                    hops += 1;
                    if hops > SYMLINK_MAX {
                        return true;
                    }
                    let Ok(target) = self.readlink(&cand) else {
                        return true;
                    };
                    if target.starts_with('/') {
                        done = root(&self.root);
                        match self.stat_raw(&done) {
                            Some(a) => cur = a,
                            None => return true,
                        }
                        if done == "/" {
                            done.clear();
                        }
                    }
                    rest.extend(
                        target
                            .split('/')
                            .rev()
                            .filter(|c| !c.is_empty())
                            .map(str::to_string),
                    );
                }
                _ => return true,
            }
        }
        true
    }

    pub fn read_at(&mut self, abs_path: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        let (mut fs, rel) = self.resolve(abs_path).ok_or_else(enoent)?;
        fs.read_at(rel, off, buf)
    }

    /// A guest's read of the file at `abs_path`: [`Self::read_at`], and the
    /// file's access time brought up to date the way its mount says
    /// (`relatime`; not at all on a read-only mount or with `noatime`, a
    /// descriptor's `O_NOATIME`), in the one lookup.
    pub fn read_accessed(
        &mut self,
        abs_path: &str,
        off: u64,
        buf: &mut [u8],
        noatime: bool,
    ) -> io::Result<usize> {
        let s = self.lookup(abs_path);
        let r = &self.resolved[s];
        let i = r.mount.ok_or_else(enoent)?;
        let atime = self.atime_of(i, noatime);
        self.fs_for_reader(i).read_accessed(&r.rel, off, buf, atime)
    }

    /// The guest read `abs_path` some way that didn't go through
    /// [`Self::read_accessed`] — listed a directory, read a link, mapped a
    /// file or read it from the page cache: its access time is brought up
    /// to date as its mount says.
    pub fn accessed(&mut self, abs_path: &str, noatime: bool) {
        let s = self.lookup(abs_path);
        let r = &self.resolved[s];
        let Some(i) = r.mount else {
            return;
        };
        let atime = self.atime_of(i, noatime);
        if atime != Atime::Never {
            self.fs_for_reader(i).accessed(&r.rel, atime);
        }
    }

    /// How a read through mount `i` updates access times: `relatime`, as
    /// Linux mounts by default and as every mount here is; not at all on a
    /// read-only mount, or for a descriptor opened `O_NOATIME` (`noatime`).
    fn atime_of(&self, i: usize, noatime: bool) -> Atime {
        if noatime || self.mount_ref(i).read_only {
            Atime::Never
        } else {
            Atime::Relative
        }
    }

    /// The inode flags (`FS_*_FL`) of the node at `abs_path` (see
    /// [`MountFs::get_flags`]): `ENOTTY` on a filesystem that keeps none.
    pub fn get_flags(&mut self, abs_path: &str) -> io::Result<u32> {
        let (mut fs, rel) = self.resolve(abs_path).ok_or_else(enoent)?;
        fs.get_flags(rel)
    }

    /// Replace the inode flags of the node at `abs_path` (see
    /// [`MountFs::set_flags`]); `EROFS` on a read-only mount.
    pub fn set_flags(&mut self, abs_path: &str, flags: u32, bsd: Option<u32>) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_write(abs_path)?;
        fs.set_flags(rel, flags, bsd)
    }

    /// List the contents of the directory at `abs_path`.
    ///
    /// If `abs_path` is itself a mount point, this lists the mounted
    /// backend's root (not the parent backend's view of the mount-point
    /// directory). Note that `MountTable` does not synthesize entries for
    /// child mount points nested under `abs_path`: a `readdir` of `/dev`
    /// returns exactly what the `/dev` backend reports, even if e.g. `/dev/pts`
    /// is a separate mount — cross-mount directory-listing merge isn't
    /// modeled at this layer.
    pub fn readdir(&mut self, abs_path: &str) -> io::Result<Vec<DirEntry>> {
        let (mut fs, rel) = self.resolve(abs_path).ok_or_else(enoent)?;
        fs.readdir(rel)
    }

    /// Give the file at `abs_path` its memory or disk for a range now (see
    /// [`MountFs::allocate`]).
    pub fn allocate(&mut self, abs_path: &str, off: u64, len: u64) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_write(abs_path)?;
        fs.allocate(rel, off, len)
    }

    /// Punch a hole in the file at `abs_path` (see [`MountFs::punch_hole`]).
    pub fn punch_hole(&mut self, abs_path: &str, off: u64, len: u64) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_write(abs_path)?;
        fs.punch_hole(rel, off, len)
    }

    /// `lseek`'s `SEEK_DATA`/`SEEK_HOLE` on the regular file at `abs_path`
    /// (see [`MountFs::seek_data`]).
    pub fn seek_data(
        &mut self,
        abs_path: &str,
        off: u64,
        size: u64,
        hole: bool,
    ) -> io::Result<u64> {
        let (mut fs, rel) = self.resolve(abs_path).ok_or_else(enoent)?;
        fs.seek_data(rel, off, size, hole)
    }

    /// Whether the file at `abs_path` (which may not exist yet) may be opened
    /// for writing, or mapped shared and writable (see
    /// [`MountFs::check_write`]).
    pub fn check_write(&mut self, abs_path: &str) -> io::Result<()> {
        // No mount there: the open fails on its own.
        let s = self.lookup(abs_path);
        let Some(i) = self.resolved[s].mount else {
            return Ok(());
        };
        if self.mount_ref(i).read_only {
            return Err(io::Error::from_raw_os_error(30)); // EROFS
        }
        self.mount_ref(i).lock().check_write(&self.resolved[s].rel)
    }

    pub fn write_at(&mut self, abs_path: &str, off: u64, buf: &[u8]) -> io::Result<usize> {
        let (mut fs, rel) = self.resolve_for_write(abs_path)?;
        fs.write_at(rel, off, buf)
    }

    pub fn create(&mut self, abs_path: &str, mode: u32) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_create(abs_path)?;
        fs.create(rel, mode)
    }

    pub fn mkdir(&mut self, abs_path: &str, mode: u32) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_create(abs_path)?;
        fs.mkdir(rel, mode)
    }

    pub fn mknod(&mut self, abs_path: &str, mode: u32) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_create(abs_path)?;
        fs.mknod(rel, mode)
    }

    pub fn unlink(&mut self, abs_path: &str) -> io::Result<()> {
        self.remove(abs_path, |fs, rel| fs.unlink(rel))
    }

    pub fn rmdir(&mut self, abs_path: &str) -> io::Result<()> {
        self.remove(abs_path, |fs, rel| fs.rmdir(rel))
    }

    /// Remove the node at `abs_path` as `how` does it, which leaves what has
    /// it open its attributes ([`Self::open_removed`]).
    fn remove(
        &mut self,
        abs_path: &str,
        how: impl FnOnce(&mut dyn MountFs, &str) -> io::Result<()>,
    ) -> io::Result<()> {
        self.forget_resolved();
        let s = self.lookup(abs_path);
        let r = &self.resolved[s];
        let m = self.mount_ref(r.mount.ok_or_else(enoent)?);
        if m.read_only {
            return Err(io::Error::from_raw_os_error(30)); // EROFS
        }
        let was = if self.holds_at(&m.fs, &r.rel) {
            m.lock().stat(&r.rel)
        } else {
            None
        };
        how(&mut **m.lock(), &r.rel)?;
        if let Some(was) = was {
            let (fs, rel) = (Arc::clone(&m.fs), r.rel.clone());
            self.open_removed(&fs, &rel, Some(&was));
        }
        Ok(())
    }

    pub fn truncate(&mut self, abs_path: &str, len: u64) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_write(abs_path)?;
        fs.truncate(rel, len)
    }

    pub fn set_times(
        &mut self,
        abs_path: &str,
        atime: super::SetTime,
        mtime: super::SetTime,
    ) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_write(abs_path)?;
        fs.set_times(rel, atime, mtime)
    }

    pub fn set_owner(
        &mut self,
        abs_path: &str,
        uid: Option<u32>,
        gid: Option<u32>,
    ) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_write(abs_path)?;
        fs.set_owner(rel, uid, gid)
    }

    pub fn set_mode(&mut self, abs_path: &str, mode: u32) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_write(abs_path)?;
        fs.set_mode(rel, mode)
    }

    pub fn readlink(&mut self, abs_path: &str) -> io::Result<String> {
        let (mut fs, rel) = self.resolve(abs_path).ok_or_else(enoent)?;
        fs.readlink(rel)
    }

    /// Create a symlink at `abs_link` pointing at `target` (stored verbatim).
    pub fn symlink(&mut self, target: &str, abs_link: &str) -> io::Result<()> {
        self.forget_resolved();
        let (mut fs, rel) = self.resolve_for_create(abs_link)?;
        fs.symlink(target, rel)
    }

    /// Add a character device to the devtmpfs `abs_path` is on, if it's one
    /// ([`MountFs::add_char_device`]).
    pub fn add_char_device(&mut self, abs_path: &str, rdev: u64, inode: u64) {
        self.forget_resolved();
        let s = self.lookup(abs_path);
        let r = &self.resolved[s];
        if let Some(i) = r.mount {
            let fs = Arc::clone(&self.mount_ref(i).fs);
            fs.lock().unwrap().add_char_device(&r.rel, rdev, inode);
        }
        self.forget_resolved();
    }

    /// The mount point whose backend serves `abs_path` (after resolving the
    /// symlinks among its directories) — what `RESOLVE_NO_XDEV` and
    /// `st_dev`-style "same filesystem?" checks compare.
    pub fn mount_point_of(&mut self, abs_path: &str) -> Option<String> {
        let s = self.lookup(abs_path);
        let i = self.resolved[s].mount?;
        Some(self.mount_ref(i).point.clone())
    }

    /// What answers the filesystem's own `ioctl`s on the node at `abs_path`
    /// (see [`MountFs::ioctl_handler`]), if its filesystem has any.
    pub fn ioctl_handler(
        &mut self,
        abs_path: &str,
    ) -> Option<std::sync::Arc<dyn super::IoctlHandler>> {
        let (mut fs, rel) = self.resolve(abs_path)?;
        fs.ioctl_handler(rel)
    }

    /// Extended attribute `name` of the node at `abs_path` (see
    /// [`MountFs::getxattr`]). Like the other per-node operations the final
    /// component is not followed — the kernel decides follow vs. no-follow.
    pub fn getxattr(&mut self, abs_path: &str, name: &str) -> io::Result<Vec<u8>> {
        let (mut fs, rel) = self.resolve(abs_path).ok_or_else(enoent)?;
        fs.getxattr(rel, name)
    }

    /// Set extended attribute `name` on the node at `abs_path`.
    pub fn setxattr(&mut self, abs_path: &str, name: &str, value: &[u8]) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_write(abs_path)?;
        fs.setxattr(rel, name, value)
    }

    /// Every extended-attribute name on the node at `abs_path`.
    pub fn listxattr(&mut self, abs_path: &str) -> io::Result<Vec<String>> {
        let (mut fs, rel) = self.resolve(abs_path).ok_or_else(enoent)?;
        fs.listxattr(rel)
    }

    /// Remove extended attribute `name` from the node at `abs_path`.
    pub fn removexattr(&mut self, abs_path: &str, name: &str) -> io::Result<()> {
        let (mut fs, rel) = self.resolve_for_write(abs_path)?;
        fs.removexattr(rel, name)
    }

    /// Rename within a single backend. Cross-mount renames return `EXDEV`.
    /// What has the node open, or anything under it, goes along with it.
    pub fn rename(&mut self, from: &str, to: &str) -> io::Result<()> {
        self.forget_resolved();
        let from = self.canonical(from);
        let to = self.canonical(to);
        let from_idx = self.best_mount(&from).ok_or_else(enoent)?;
        let to_idx = self.best_mount(&to).ok_or_else(enoent)?;
        if from_idx != to_idx {
            return Err(io::Error::from_raw_os_error(18)); // EXDEV
        }
        let m = &self.mount_ref(from_idx);
        if m.read_only {
            return Err(io::Error::from_raw_os_error(30)); // EROFS
        }
        let from_rel = m.fs_path(&relative_to(&from, &m.point));
        let to_rel = m.fs_path(&relative_to(&to, &m.point));
        let fs = Arc::clone(&m.fs);
        // What it replaces, if something has that open.
        let replaced = if from_rel != to_rel && self.holds_at(&fs, &to_rel) {
            fs.lock().unwrap().stat(&to_rel)
        } else {
            None
        };
        fs.lock().unwrap().rename(&from_rel, &to_rel)?;
        if from_rel != to_rel {
            if replaced.is_some() {
                self.open_removed(&fs, &to_rel, replaced.as_ref());
            }
            self.open_moved(&fs, &from_rel, &to_rel);
        }
        Ok(())
    }

    /// Hard-link `new` to the existing `old` within a single backend. Returns
    /// `EOPNOTSUPP` for a cross-mount request (leaving the kernel to fall back
    /// to copying, its historical behavior) and otherwise delegates to the
    /// backend — which either makes a real hard link (host-backed) or itself
    /// reports `EOPNOTSUPP` (path-keyed in-memory backends → copy).
    pub fn link(&mut self, old: &str, new: &str) -> io::Result<()> {
        self.forget_resolved();
        let old = self.canonical(old);
        let new = self.canonical(new);
        let old_idx = self.best_mount(&old).ok_or_else(enoent)?;
        let new_idx = self.best_mount(&new).ok_or_else(enoent)?;
        if old_idx != new_idx {
            return Err(io::Error::from_raw_os_error(18)); // EXDEV, as Linux
        }
        let m = &self.mount_ref(old_idx);
        if m.read_only {
            return Err(io::Error::from_raw_os_error(30)); // EROFS
        }
        let old_rel = m.fs_path(&relative_to(&old, &m.point));
        let new_rel = m.fs_path(&relative_to(&new, &m.point));
        m.lock().link(&old_rel, &new_rel)
    }
}

fn enoent() -> io::Error {
    io::Error::from_raw_os_error(2)
}

fn einval() -> io::Error {
    io::Error::from_raw_os_error(22)
}

/// What marks a detached mount's path. No path from the guest can contain it.
const DETACHED_MARK: char = '\0';

/// The top of the detached mount `path` is in, if it's in one.
fn detached_root(path: &str) -> Option<&str> {
    let rest = path.strip_prefix('/')?;
    if !rest.starts_with(DETACHED_MARK) {
        return None;
    }
    let end = rest.find('/').map_or(path.len(), |i| i + 1);
    Some(&path[..end])
}

/// Where paths at or below `from` have gone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathMove {
    from: String,
    to: String,
}

impl PathMove {
    /// Where `path` is now.
    #[must_use]
    pub fn translate(&self, path: &str) -> String {
        if detached_root(path).is_some() || path_has_prefix(path, GLOBAL_DIR) {
            path.to_string()
        } else if path_has_prefix(path, &self.from) {
            normalize(&format!("{}/{}", self.to, relative_to(path, &self.from)))
        } else {
            path.to_string()
        }
    }
}

/// One mount, for `/proc/self/mountinfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MountEntry {
    pub point: String,
    pub subdir: String,
    pub read_only: bool,
    pub fs_type: String,
    /// The device its filesystem is (`st_dev` of its files).
    pub dev: u64,
    /// What `mountinfo` says it's mounted from: its disk (`/dev/vda`), or for
    /// a filesystem not on one its type.
    pub source: String,
    /// `shared:N`, `master:N` and `unbindable` in `mountinfo`; 0 for none.
    pub peer: u32,
    pub master: u32,
    pub unbindable: bool,
}

/// A mount's propagation type, as `mount(2)`'s `MS_SHARED`, `MS_SLAVE`,
/// `MS_PRIVATE` and `MS_UNBINDABLE` set it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Propagation {
    Shared,
    Slave,
    Private,
    Unbindable,
}

/// How paths change across a [`MountTable::pivot_root`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PivotMap {
    new_root: String,
    put_old: String,
}

impl PivotMap {
    /// Where `path`, from before the pivot, is now.
    #[must_use]
    pub fn translate(&self, path: &str) -> String {
        if detached_root(path).is_some() || path_has_prefix(path, GLOBAL_DIR) {
            path.to_string()
        } else if path_has_prefix(path, &self.new_root) {
            normalize(&format!("/{}", relative_to(path, &self.new_root)))
        } else {
            normalize(&format!("{}/{}", self.put_old, path))
        }
    }
}

/// Normalize an absolute guest path into a clean `/a/b/c` form.
///
/// Collapses duplicate slashes, drops `.` components, resolves `..`
/// lexically (never escaping above `/`), and strips any trailing slash
/// (the root itself normalizes to `/`, not the empty string). This mirrors
/// `kernel::path::normalize`'s behavior; it is duplicated here (rather than
/// imported) because that module is private to `kernel` and `MountTable`
/// must not assume every caller has already normalized its input — mount
/// registration and every path-taking method normalize defensively so
/// prefix matching is always done on a canonical path.
fn normalize(p: &str) -> String {
    // The global mount is the same whatever the root a path was joined to.
    // (Its name has a NUL, which no other path has: look for that first.)
    let p = if p.as_bytes().contains(&0) {
        p.find(GLOBAL_DIR).map_or(p, |i| &p[i..])
    } else {
        p
    };
    let mut stack: Vec<&str> = Vec::new();
    for comp in p.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            other => stack.push(other),
        }
    }
    if stack.is_empty() {
        "/".to_string()
    } else {
        let mut out = String::with_capacity(p.len());
        for c in stack {
            out.push('/');
            out.push_str(c);
        }
        out
    }
}

/// Does `path` fall under mount point `mp`? "/" matches everything.
///
/// Matching happens at path-component boundaries: `mp` must be either the
/// whole of `path` or a proper ancestor of it, so `/dev` matches `/dev` and
/// `/dev/null` but never `/devfoo` (the naive `str::starts_with` check would
/// wrongly match the latter). Both `path` and `mp` are expected to already
/// be normalized (no trailing slash, no `.`/`..`, no duplicate slashes).
fn path_has_prefix(path: &str, mp: &str) -> bool {
    if mp == "/" {
        return true;
    }
    if let Some(rest) = path.strip_prefix(mp) {
        rest.is_empty() || rest.starts_with('/')
    } else {
        false
    }
}

/// Strip the mount point, yielding a backend-relative path without the leading
/// slash (so backends see e.g. "bin/sh" for "/bin/sh"). When `path` is
/// exactly the mount point `mp`, the result is the empty string — the
/// backend's own root — so `stat`/`readdir` of a bare mount point reaches
/// the backend instead of failing.
/// `fs_path` (a path inside a filesystem, as [`Mount::fs_path`] gives it) below
/// `subdir`, relative to it; `None` if it isn't below it.
fn path_strip(fs_path: &str, subdir: &str) -> Option<String> {
    if subdir.is_empty() {
        return Some(fs_path.to_string());
    }
    if fs_path == subdir {
        return Some(String::new());
    }
    fs_path
        .strip_prefix(subdir)
        .and_then(|r| r.strip_prefix('/'))
        .map(str::to_string)
}

/// [`relative_to`], borrowed.
fn rel_below<'a>(path: &'a str, mp: &str) -> &'a str {
    let rest = if mp == "/" {
        path
    } else {
        path.strip_prefix(mp).unwrap_or(path)
    };
    rest.trim_start_matches('/')
}

fn relative_to(path: &str, mp: &str) -> String {
    let rest = if mp == "/" {
        path
    } else {
        path.strip_prefix(mp).unwrap_or(path)
    };
    rest.trim_start_matches('/').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::NodeKind;

    fn table_with_tmpfs_root() -> MountTable {
        let mut t = MountTable::new();
        t.mount("/", Box::new(crate::fs::TmpFs::new()));
        t.mkdir("/a", 0o755).unwrap();
        t.mkdir("/b", 0o755).unwrap();
        t
    }

    #[test]
    fn a_copied_namespace_shares_files_but_not_mounts() {
        let mut t = table_with_tmpfs_root();
        t.copy_namespace(0, 1, false);
        t.enter(1, "/");
        t.mount_guest("/a", Box::new(crate::fs::TmpFs::new()));
        t.create("/a/inner", 0o644).unwrap();
        t.create("/shared", 0o644).unwrap();
        t.enter(0, "/");
        assert!(
            t.stat("/a/inner").is_none(),
            "the mount stayed in namespace 1"
        );
        assert!(
            t.stat("/shared").is_some(),
            "the root filesystem is the same one"
        );
        t.enter(1, "/");
        assert!(t.stat("/a/inner").is_some());
    }

    #[test]
    fn a_bind_mount_is_the_same_files_and_can_be_read_only() {
        let mut t = table_with_tmpfs_root();
        t.create("/a/f", 0o644).unwrap();
        t.bind("/a", "/b", false).unwrap();
        assert!(t.stat("/b/f").is_some());
        t.create("/b/g", 0o644).unwrap();
        assert!(t.stat("/a/g").is_some());
        t.set_read_only("/b", true).unwrap();
        let erofs = |r: io::Result<()>| r.unwrap_err().raw_os_error() == Some(30);
        assert!(erofs(t.create("/b/h", 0o644)));
        assert!(erofs(t.unlink("/b/f")));
        assert!(erofs(t.mkdir("/b/d", 0o755)));
        assert!(erofs(t.rename("/b/f", "/b/f2")));
        t.create("/a/h", 0o644).unwrap();
        assert!(
            t.stat("/b/h").is_some(),
            "read-only is the mount's, not the file's"
        );
    }

    #[test]
    fn identity_sees_through_bind_mounts_and_tells_mounts_apart() {
        let mut t = table_with_tmpfs_root();
        t.bind("/a", "/b", false).unwrap();
        assert_eq!(t.identity("/a/sock"), t.identity("/b/sock"));
        t.mount_guest("/a", Box::new(crate::fs::TmpFs::new()));
        assert_ne!(t.identity("/a/sock"), t.identity("/b/sock"));
    }

    #[test]
    fn a_socket_is_its_node_whatever_names_it() {
        let mut t = table_with_tmpfs_root();
        let (nowhere, missing) = t.socket_identity("/a/s");
        assert!(missing);
        assert_eq!(socket_node(&nowhere), None);
        t.mknod("/a/s", 0o140_600).unwrap();
        let id = t.socket_identity("/a/s");
        assert!(!id.1);
        let a = t.stat("/a/s").unwrap();
        assert_eq!(socket_node(&id.0), Some((a.dev, a.inode)));
        t.bind("/a", "/b", false).unwrap();
        t.link("/a/s", "/a/t").unwrap();
        for p in ["/b/s", "/a/t", "/b/t"] {
            assert_eq!(t.socket_identity(p), id, "{p}");
        }
        t.unlink("/a/s").unwrap();
        t.mknod("/a/s", 0o140_600).unwrap();
        assert_ne!(t.socket_identity("/b/s"), id, "another one there");
        t.rename("/a/t", "/a/s").unwrap();
        assert_eq!(t.socket_identity("/b/s"), id, "renamed");
    }

    #[test]
    fn pivot_root_takes_the_top_mount_and_leaves_what_it_was_hiding() {
        let mut t = table_with_tmpfs_root();
        t.mount("/a", Box::new(crate::fs::TmpFs::new()));
        t.create("/a/hidden", 0o644).unwrap();
        t.copy_namespace(0, 1, false);
        t.enter(1, "/");
        // A tmpfs over the existing mount at /a becomes the new root.
        t.mount_guest("/a", Box::new(crate::fs::TmpFs::new()));
        t.mkdir("/a/old", 0o755).unwrap();
        t.create("/a/visible", 0o644).unwrap();
        t.pivot_root("/a", "/a/old").unwrap();
        assert!(t.stat("/visible").is_some());
        assert!(
            t.stat("/hidden").is_none(),
            "what it hid isn't in the new root"
        );
        assert!(
            t.stat("/old/a/hidden").is_some(),
            "it went with the old root"
        );
        // And dropping the old root leaves the new one in charge at /.
        t.unmount("/old", true).unwrap();
        assert!(t.stat("/visible").is_some());
        assert!(t.stat("/old/a/hidden").is_none());
    }

    #[test]
    fn pivot_root_rewrites_the_view_and_detaching_takes_the_old_root() {
        let mut t = table_with_tmpfs_root();
        t.copy_namespace(0, 1, false);
        t.enter(1, "/");
        t.mount_guest("/a", Box::new(crate::fs::TmpFs::new()));
        t.mkdir("/a/old", 0o755).unwrap();
        t.create("/a/mark", 0o644).unwrap();
        assert!(t.pivot_root("/b", "/b").is_err(), "not a mount point");
        let map = t.pivot_root("/a", "/a/old").unwrap();
        assert_eq!(map.translate("/a/mark"), "/mark");
        assert_eq!(map.translate("/b"), "/old/b");
        assert!(t.stat("/mark").is_some());
        assert!(t.stat("/old/b").is_some());
        t.unmount("/old", true).unwrap();
        assert!(t.stat("/old/b").is_none());
    }

    #[test]
    fn a_relative_link_is_read_from_where_it_really_is() {
        // Debian's merged /usr: the loader's path goes through a linked
        // directory, then ends in a link whose `..` is /usr, not /.
        let mut t = table_with_tmpfs_root();
        for d in [
            "/usr",
            "/usr/lib",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib64",
        ] {
            t.mkdir(d, 0o755).unwrap();
        }
        t.symlink("usr/lib64", "/lib64").unwrap();
        t.symlink(
            "../lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
            "/usr/lib64/ld-linux-x86-64.so.2",
        )
        .unwrap();
        let real = "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2";
        t.create(real, 0o755).unwrap();
        t.write_at(real, 0, b"\x7fELF").unwrap();
        assert_eq!(t.follow("/lib64/ld-linux-x86-64.so.2").unwrap(), real);
        assert_eq!(
            t.read_file("/lib64/ld-linux-x86-64.so.2").unwrap(),
            b"\x7fELF"
        );
    }

    #[test]
    fn a_chroot_holds_for_symlinks_and_dot_dot() {
        let mut t = table_with_tmpfs_root();
        t.mkdir("/a/in", 0o755).unwrap();
        t.create("/a/in/f", 0o644).unwrap();
        t.create("/secret", 0o644).unwrap();
        t.symlink("/in", "/a/abs").unwrap();
        t.symlink("../../secret", "/a/in/esc").unwrap();
        t.enter(0, "/a");
        assert_eq!(t.join_root("/in"), "/a/in");
        assert_eq!(t.follow("/a/abs").unwrap(), "/a/in");
        assert!(
            t.stat("/a/abs/f").is_some(),
            "an absolute link stays inside"
        );
        let climbed = t.follow("/a/in/esc").unwrap();
        assert_ne!(climbed, "/secret");
    }

    #[test]
    fn dot_dot_is_the_parent_of_where_the_lookup_got_to() {
        let mut t = table_with_tmpfs_root();
        t.mkdir("/a/d", 0o755).unwrap();
        t.mkdir("/a/other", 0o755).unwrap();
        t.mkdir("/a/other/deep", 0o755).unwrap();
        t.create("/a/f", 0o644).unwrap();
        t.symlink("other/deep", "/a/link").unwrap();
        t.symlink("/other/deep", "/a/abs").unwrap();
        // A directory, and no `..` at all: no more than joined.
        assert_eq!(t.resolve_dotdot("/a", "d/../f"), "/a/f");
        assert_eq!(t.resolve_dotdot("/a/d", "../f"), "/a/f");
        assert_eq!(t.resolve_dotdot("/", "/a/./d//../f"), "/a/f");
        assert_eq!(t.resolve_dotdot("/a", "../../.."), "/");
        // A symlink's destination's parent; one after the last `..` is left.
        assert_eq!(t.resolve_dotdot("/a", "link/../f"), "/a/other/f");
        assert_eq!(t.resolve_dotdot("/a", "d/../link"), "/a/link");
        // Missing, or a file: the path names nothing, whatever follows.
        for rel in [
            "nonexist/../f",
            "f/../f",
            "nonexist/..",
            "nonexist/x/../../f",
        ] {
            let got = t.resolve_dotdot("/a", rel);
            assert!(t.stat(&got).is_none(), "{rel} -> {got}");
            assert!(t.mkdir(&got, 0o755).is_err(), "{rel} -> {got}");
        }
        assert!(t.stat("/a/nonexist").is_none());
        // Below a chroot, `..` and an absolute link stop at it.
        t.enter(0, "/a");
        assert_eq!(t.resolve_dotdot("/a", "/d/../../../f"), "/a/f");
        assert_eq!(t.resolve_dotdot("/a/d", "../../f"), "/a/f");
        assert_eq!(t.resolve_dotdot("/a", "abs/../.."), "/a");
        assert_eq!(t.resolve_dotdot("/a", "/.."), "/a");
    }

    #[test]
    fn a_detached_mount_lives_on_for_paths_that_follow_it_until_they_let_go() {
        let mut t = table_with_tmpfs_root();
        t.mount_guest("/a", Box::new(crate::fs::TmpFs::new()));
        t.mount_guest("/a/sub", Box::new(crate::fs::TmpFs::new()));
        t.create("/a/f", 0o644).unwrap();
        t.create("/a/sub/g", 0o644).unwrap();
        let moved = t.unmount("/a", true).unwrap().unwrap();
        assert!(t.stat("/a/f").is_none(), "gone from the tree");
        assert!(t.stat("/a/sub/g").is_none());
        let held = moved.translate("/a/sub");
        assert!(held.contains(DETACHED_MARK));
        assert!(
            t.stat(&format!("{held}/g")).is_some(),
            "still there for its user"
        );
        assert!(t.listing().iter().all(|m| !m.point.contains(DETACHED_MARK)));
        assert_eq!(moved.translate("/other"), "/other");
        t.collect_detached(&[&held]);
        assert!(t.stat(&format!("{held}/g")).is_some(), "still in use");
        t.collect_detached(&[]);
        assert!(
            t.stat(&format!("{held}/g")).is_none(),
            "nothing holds it now"
        );
        assert_eq!(t.mounts.len(), 1);
    }

    #[test]
    fn only_the_initial_namespace_keeps_the_vms_own_mounts() {
        let mut t = table_with_tmpfs_root();
        assert_eq!(t.unmount("/", false).unwrap_err().raw_os_error(), Some(16));
        t.copy_namespace(0, 1, false);
        t.enter(1, "/");
        t.unmount("/", false).unwrap();
        t.enter(0, "/");
        assert!(t.stat("/a").is_some());
    }

    #[test]
    fn longest_prefix_and_relative() {
        assert!(path_has_prefix("/work/src/a.rs", "/work"));
        assert!(path_has_prefix("/anything", "/"));
        assert!(!path_has_prefix("/worker", "/work"));
        assert_eq!(relative_to("/work/src/a.rs", "/work"), "src/a.rs");
        assert_eq!(relative_to("/bin/sh", "/"), "bin/sh");
    }

    #[test]
    fn normalize_collapses_dot_dotdot_and_slashes() {
        assert_eq!(normalize("/"), "/");
        assert_eq!(normalize(""), "/");
        assert_eq!(normalize("/a/./b"), "/a/b");
        assert_eq!(normalize("/a//b"), "/a/b");
        assert_eq!(normalize("/a/../b"), "/b");
        assert_eq!(normalize("/a/b/"), "/a/b");
        assert_eq!(normalize("/../a"), "/a");
    }

    /// Minimal `MountFs` stub for exercising [`MountTable`] routing without a
    /// real backend. `stat`/`readdir` always succeed (never `ENOENT`) and
    /// report the exact relative path they were asked about, so tests can
    /// assert not just *which* backend was chosen but *what sub-path* it saw.
    #[derive(Debug)]
    struct TagFs {
        tag: &'static str,
    }

    impl MountFs for TagFs {
        fn stat(&mut self, rel: &str) -> Option<Attrs> {
            Some(Attrs {
                kind: NodeKind::Dir,
                // Encode the rel-path length so callers can tell an exact
                // mount-point hit (rel == "", size 0) from a sub-path.
                size: rel.len() as u64,
                mode: 0o755,
                uid: 0,
                gid: 0,
                inode: 0,
                nlink: 1,
                rdev: 0,
                dev: 0,
                blocks: None,
                ..Attrs::synthetic()
            })
        }

        fn read_at(&mut self, _rel: &str, _off: u64, _buf: &mut [u8]) -> io::Result<usize> {
            Ok(0)
        }

        fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
            Ok(vec![DirEntry {
                name: format!("{}:{rel}", self.tag),
                kind: NodeKind::File,
                inode: 0,
            }])
        }
    }

    fn tagged(tag: &'static str) -> Box<dyn MountFs> {
        Box::new(TagFs { tag })
    }

    /// Reads back which `(tag, rel)` pair a path routed to, via `readdir`'s
    /// synthesized entry name (`"tag:rel"`).
    fn route(table: &mut MountTable, path: &str) -> String {
        table.readdir(path).unwrap()[0].name.clone()
    }

    #[test]
    fn dev_does_not_match_devfoo() {
        let mut table = MountTable::new();
        table.mount("/", tagged("root"));
        table.mount("/dev", tagged("dev"));

        assert_eq!(route(&mut table, "/devfoo"), "root:devfoo");
        assert_eq!(route(&mut table, "/dev/null"), "dev:null");
        assert_eq!(route(&mut table, "/dev"), "dev:");
    }

    #[test]
    fn longest_prefix_picks_deepest_mount() {
        let mut table = MountTable::new();
        table.mount("/dev/pts", tagged("pts"));
        table.mount("/", tagged("root"));
        table.mount("/dev", tagged("dev"));

        assert_eq!(route(&mut table, "/etc/passwd"), "root:etc/passwd");
        assert_eq!(route(&mut table, "/dev/console"), "dev:console");
        assert_eq!(route(&mut table, "/dev/pts/0"), "pts:0");
        // Mount order shouldn't matter for the longest-prefix outcome.
        assert_eq!(route(&mut table, "/dev/pts"), "pts:");
    }

    #[test]
    fn a_guest_overmount_covers_prior_submounts_until_it_leaves() {
        let mut t = MountTable::new();
        t.mount("/", tagged("root"));
        t.mount("/a/locked", tagged("locked"));
        t.copy_namespace(0, 1, true);
        t.enter(1, "/");
        for lazy in [false, true] {
            t.mount_guest("/a", tagged("top"));
            assert_eq!(route(&mut t, "/a/locked"), "top:locked");
            assert!(!t.is_mount_point("/a/locked"));
            assert!(t.set_read_only("/a/locked", true).is_err());
            t.bind("/a", "/b", false).unwrap();
            assert_eq!(route(&mut t, "/b/locked"), "top:locked");
            t.unmount("/b", false).unwrap();
            t.bind("/a", "/b", true).unwrap();
            assert_eq!(route(&mut t, "/b/locked"), "top:locked");
            t.unmount("/b", false).unwrap();
            t.unmount("/a", lazy).unwrap();
            assert_eq!(route(&mut t, "/a/locked"), "locked:");
            assert_eq!(
                t.unmount("/a/locked", true).unwrap_err().raw_os_error(),
                Some(22)
            );
        }
    }

    #[test]
    fn moving_a_mount_stacks_it_above_the_destination() {
        let mut t = MountTable::new();
        t.mount("/", tagged("root"));
        t.mount_guest("/a", tagged("source"));
        t.mount_guest("/a/sub", tagged("sub"));
        t.mount_guest("/b", tagged("dest"));
        t.mount_guest("/b/inner", tagged("inner"));
        assert!(t.move_mount("/a", "/a/sub").is_err());
        t.move_mount("/a", "/b").unwrap();
        assert_eq!(route(&mut t, "/b"), "source:");
        assert_eq!(route(&mut t, "/b/sub"), "sub:");
        assert_eq!(route(&mut t, "/b/inner"), "source:inner");
        let detached = t.unmount("/b", true).unwrap().unwrap();
        assert_eq!(route(&mut t, &detached.translate("/b/sub")), "sub:");
        assert_eq!(route(&mut t, "/b/inner"), "inner:");
    }

    #[test]
    fn a_busy_unmount_leaves_the_peers_copy_in_place() {
        let mut t = MountTable::new();
        t.mount("/", tagged("root"));
        t.mount_guest("/a", tagged("a"));
        t.set_propagation("/a", Propagation::Shared, false).unwrap();
        t.bind("/a", "/b", false).unwrap();
        t.mount_guest("/a/m", tagged("shared"));
        t.set_propagation("/a/m", Propagation::Private, false)
            .unwrap();
        t.mount_guest("/a/m/n", tagged("child"));
        assert_eq!(
            t.unmount("/a/m", false).unwrap_err().raw_os_error(),
            Some(16)
        );
        assert_eq!(route(&mut t, "/b/m"), "shared:");
        t.unmount("/a/m/n", false).unwrap();
        t.unmount("/a/m", false).unwrap();
        assert_eq!(route(&mut t, "/b/m"), "a:m");
    }

    #[test]
    fn propagation_into_an_inherited_root_locks_new_read_only_mounts() {
        let mut t = MountTable::new();
        t.mount("/", tagged("root"));
        t.set_propagation("/", Propagation::Shared, false).unwrap();
        t.copy_namespace(0, 1, true);
        t.enter(1, "/");
        t.bind("/", "/copy", false).unwrap();
        // Both the inherited root and its removable alias still receive
        // the master's locked mounts after restoring the mount table.
        let snap = t.snapshot_tables();
        let mut t = MountTable::new();
        t.restore_tables(
            vec![Some(tagged("root"))],
            &snap.mounts,
            snap.counters,
            vec![],
        )
        .unwrap();
        t.mount_guest_with_mode("/a", tagged("a"), true);
        t.enter(1, "/");
        for path in ["/a", "/copy/a"] {
            assert_eq!(route(&mut t, path), "a:");
            assert!(t.set_read_only(path, false).is_err());
            assert!(t.unmount(path, true).is_err());
        }
        t.unmount("/copy", true).unwrap();
        t.mount_guest("/b", tagged("new-root"));
        t.pivot_root("/b", "/b").unwrap();
        t.unmount("/", true).unwrap();
        assert_eq!(route(&mut t, "/a"), "new-root:a");
    }

    #[test]
    fn recursive_mount_changes_validate_every_layer_before_mutating() {
        let mut t = MountTable::new();
        t.mount("/", tagged("root"));
        t.mount_guest("/tree", tagged("tree"));
        t.mount_guest_with_mode("/tree/child", tagged("child"), true);
        t.copy_namespace(0, 1, true);
        t.enter(1, "/");
        t.set_tree_read_only("/tree", true, true).unwrap();
        let e = t.set_tree_read_only("/tree", false, true).unwrap_err();
        assert_eq!(e.raw_os_error(), Some(1));
        assert!(t.mounts[t.top_at("/tree").unwrap()].read_only);
        assert!(t.mounts[t.top_at("/tree/child").unwrap()].read_only);
        t.mount_guest("/tree", tagged("top"));
        t.set_tree_read_only("/tree", false, true).unwrap();
        assert!(!t.mounts[t.top_at("/tree").unwrap()].read_only);
    }

    #[test]
    fn stat_of_bare_mount_point_works() {
        let mut table = MountTable::new();
        table.mount("/", tagged("root"));
        table.mount("/dev", tagged("dev"));

        // Must return Some (the backend's root attrs), never None/ENOENT.
        let attrs = table.stat("/dev").expect("stat of mount point itself");
        assert_eq!(attrs.size, 0); // rel == "" -> len 0
        assert_eq!(route(&mut table, "/dev"), "dev:");
    }

    #[test]
    fn dot_dotdot_and_double_slash_route_identically() {
        let mut table = MountTable::new();
        table.mount("/", tagged("root"));
        table.mount("/work", tagged("work"));

        let a = route(&mut table, "/work/x/./y");
        let b = route(&mut table, "/work/x//y");
        let c = route(&mut table, "/work/x/sub/../y");
        assert_eq!(a, "work:x/y");
        assert_eq!(a, b);
        assert_eq!(b, c);
    }

    #[test]
    fn directory_symlinks_resolve_across_mounts() {
        let mut t = MountTable::new();
        t.mount("/", Box::new(crate::fs::TmpFs::new()));
        t.mount("/run", Box::new(crate::fs::TmpFs::new()));
        for d in [
            "/var",
            "/var/log",
            "/var/log/nginx",
            "/var/lib",
            "/var/lib/nginx",
        ] {
            t.mkdir(d, 0o755).unwrap();
        }
        t.mkdir("/run/nginx", 0o755).unwrap();
        // Absolute, relative, and cross-mount links to directories.
        t.symlink("/var/log/nginx", "/var/lib/nginx/logs").unwrap();
        t.symlink("../log", "/var/lib/oldlog").unwrap();
        t.symlink("/run/nginx", "/var/lib/nginx/run").unwrap();
        t.create("/var/lib/nginx/logs/error.log", 0o644).unwrap();
        assert!(t.stat("/var/log/nginx/error.log").is_some());
        assert!(t.stat("/var/lib/oldlog/nginx/error.log").is_some());
        t.create("/var/lib/nginx/run/nginx.pid", 0o644).unwrap();
        assert!(
            t.readdir("/run/nginx")
                .unwrap()
                .iter()
                .any(|e| e.name == "nginx.pid")
        );
        // The final component itself is not followed.
        assert_eq!(
            t.stat("/var/lib/nginx/logs").unwrap().kind,
            NodeKind::Symlink
        );
        // A loop fails instead of hanging.
        t.symlink("/var/loop", "/var/loop").unwrap();
        assert!(t.stat("/var/loop/x").is_none());
    }

    #[test]
    fn a_path_resolved_before_is_resolved_again_once_things_change() {
        let mut t = MountTable::new();
        t.mount("/", Box::new(crate::fs::TmpFs::new()));
        for d in ["/a", "/real", "/real/d"] {
            t.mkdir(d, 0o755).unwrap();
        }
        t.create("/a/f", 0o644).unwrap();
        t.create("/real/d/f", 0o644).unwrap();
        t.write_at("/real/d/f", 0, b"link").unwrap();
        assert_eq!(t.stat("/a/f").unwrap().size, 0);
        // A directory replaced by a symlink: the path now goes through it.
        t.rename("/a", "/old").unwrap();
        t.symlink("/real/d", "/a").unwrap();
        assert_eq!(t.stat("/a/f").unwrap().size, 4);
        // A mount over the directory serves the path from then on, and an
        // unmount gives it back.
        t.mkdir("/m", 0o755).unwrap();
        t.create("/m/f", 0o644).unwrap();
        assert_eq!(t.stat("/m/f").unwrap().size, 0);
        let mut fs = crate::fs::TmpFs::new();
        fs.create("f", 0o644).unwrap();
        fs.write_at("f", 0, b"mounted").unwrap();
        t.mount_guest("/m", Box::new(fs));
        assert_eq!(t.stat("/m/f").unwrap().size, 7);
        t.unmount("/m", false).unwrap();
        assert_eq!(t.stat("/m/f").unwrap().size, 0);
        // Through `/proc/self`-like links, nothing is kept: each lookup reads
        // the link again.
        t.symlink("/real", "/self").unwrap();
        assert!(t.stat("/self/d/f").is_some());
        t.unlink("/self").unwrap();
        t.symlink("/old", "/self").unwrap();
        assert!(t.stat("/self/d/f").is_none());
        assert!(t.stat("/self/f").is_some());
    }

    #[test]
    fn trailing_slash_resolves() {
        let mut table = MountTable::new();
        table.mount("/", tagged("root"));
        table.mount("/work", tagged("work"));

        assert_eq!(route(&mut table, "/work/"), "work:");
        assert_eq!(route(&mut table, "/work"), "work:");
        assert_eq!(route(&mut table, "/work/sub/"), "work:sub");
    }

    #[test]
    fn root_fallback_catches_unmounted_paths() {
        let mut table = MountTable::new();
        table.mount("/", tagged("root"));
        table.mount("/work", tagged("work"));

        assert_eq!(route(&mut table, "/etc/hosts"), "root:etc/hosts");
        assert_eq!(route(&mut table, "/"), "root:");
    }

    #[test]
    fn mount_point_itself_is_normalized() {
        let mut table = MountTable::new();
        table.mount("/", tagged("root"));
        table.mount("/dev/", tagged("dev")); // trailing slash at registration

        assert_eq!(route(&mut table, "/dev/null"), "dev:null");
        assert_eq!(route(&mut table, "/dev"), "dev:");
    }
}
