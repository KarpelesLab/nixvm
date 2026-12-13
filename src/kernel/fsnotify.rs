//! Change notifications on filesystem nodes: who watches a node (by its
//! device and inode number), and what happens to it. kqueue's
//! `EVFILT_VNODE` (a Darwin task's) watches through it; Linux's inotify
//! can, later, on the same events.
//!
//! It costs nothing until something watches: the kernel looks at a call
//! that changes files only while a watch exists ([`FsNotify::active`]).
//! Then, before the call runs, it works out the nodes the call touches —
//! the file written or truncated, the name unlinked or renamed (and the
//! one a rename replaces), the directory an entry is made in or removed
//! from — and, if the call succeeds, posts what happened to each: the
//! events are OR'd into each of the node's watches, and their waiters woken.
//!
//! The events are BSD's `NOTE_*` values ([`ev`]), so a kqueue reports them
//! as they are.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::fd::Fd;
use super::{Kernel, ServiceCtx, parent_of};
use crate::abi::arch::Sysno;
use crate::fs::{MountTable, NodeKind};
use crate::kernel::futex::FutexKey;
use crate::vcpu::GuestMemory;

/// What can happen to a node (`EVFILT_VNODE`'s `NOTE_*`).
pub(crate) mod ev {
    /// Unlinked (or replaced by a rename).
    pub const DELETE: u32 = 0x1;
    /// Written; for a directory, an entry made or removed in it.
    pub const WRITE: u32 = 0x2;
    /// Grown.
    pub const EXTEND: u32 = 0x4;
    /// Its attributes changed (mode, owner, times, extended attributes,
    /// size by truncation).
    pub const ATTRIB: u32 = 0x8;
    /// Its link count changed (a hard link; a directory made or removed in
    /// a directory).
    pub const LINK: u32 = 0x10;
    /// Renamed.
    pub const RENAME: u32 = 0x20;
}

/// A node: its device and inode number.
pub(crate) type NodeKey = (u64, u64);

/// One watch on a node: what happened since it was last looked at, and who
/// to wake.
#[derive(Debug)]
pub(crate) struct NodeWatch {
    /// Each live watch holds one reference, including after a rename.
    _live: Arc<()>,
    events: AtomicU32,
    wake: Mutex<Vec<FutexKey>>,
}

impl NodeWatch {
    /// The events (of `mask`) that happened and weren't taken yet.
    pub(crate) fn pending(&self, mask: u32) -> u32 {
        self.events.load(Ordering::Acquire) & mask
    }

    /// Take the events of `mask` that happened.
    pub(crate) fn take(&self, mask: u32) -> u32 {
        self.events.fetch_and(!mask, Ordering::AcqRel) & mask
    }

    /// Wake `key` too when something happens.
    pub(crate) fn wake_too(&self, key: FutexKey) {
        let mut w = self.wake.lock().unwrap();
        if !w.contains(&key) {
            w.push(key);
        }
    }
}

/// The VM's watches, by node.
#[derive(Debug, Default)]
pub(crate) struct FsNotify {
    /// Shared only with live watches. Dropping the last watch switches off
    /// change tracking without waiting for another write to that inode.
    live: Arc<()>,
    watches: Mutex<HashMap<NodeKey, Vec<Weak<NodeWatch>>>>,
}

impl FsNotify {
    /// A new watch on `node` (it lasts as long as the `Arc` does).
    pub(crate) fn watch(&self, node: NodeKey) -> Arc<NodeWatch> {
        let w = Arc::new(NodeWatch {
            _live: Arc::clone(&self.live),
            events: AtomicU32::new(0),
            wake: Mutex::default(),
        });
        let mut t = self.watches.lock().unwrap();
        t.retain(|_, l| {
            l.retain(|w| w.strong_count() > 0);
            !l.is_empty()
        });
        t.entry(node).or_default().push(Arc::downgrade(&w));
        w
    }

    /// Whether anything watches (so calls that change files are worth
    /// looking at).
    pub(crate) fn active(&self) -> bool {
        Arc::strong_count(&self.live) > 1
    }

    /// `events` happened to `node`: the channels to wake.
    fn post(&self, node: NodeKey, events: u32) -> Vec<FutexKey> {
        let mut t = self.watches.lock().unwrap();
        let mut wake = Vec::new();
        if let Some(l) = t.get_mut(&node) {
            l.retain(|w| match w.upgrade() {
                Some(w) => {
                    w.events.fetch_or(events, Ordering::AcqRel);
                    wake.extend(w.wake.lock().unwrap().iter().copied());
                    true
                }
                None => false,
            });
            if l.is_empty() {
                t.remove(&node);
            }
        }
        wake
    }
}

/// A change a call is about to make, if it succeeds: the node, the events,
/// and for a write, the path and size before it (to tell `EXTEND`).
#[derive(Debug)]
pub(super) struct Pending {
    node: NodeKey,
    events: u32,
    grows: Option<(String, u64)>,
}

/// `AT_FDCWD`, `AT_SYMLINK_NOFOLLOW`, `AT_REMOVEDIR`, `AT_SYMLINK_FOLLOW`,
/// `O_CREAT`, `O_TRUNC` (Linux's: a Darwin task's calls are Linux calls by
/// now).
const AT_FDCWD: i64 = -100;
const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
const AT_REMOVEDIR: u64 = 0x200;
const AT_SYMLINK_FOLLOW: u64 = 0x400;
const O_CREAT: u64 = 0x40;
const O_TRUNC: u64 = 0x200;

impl Kernel {
    /// What call `sys` will change if it succeeds, while anything watches.
    pub(super) fn fsnotify_before(
        &self,
        cx: &ServiceCtx,
        sys: Sysno,
        a: &[u64; 6],
        mem: &GuestMemory,
    ) -> Vec<Pending> {
        if !self.fsnotify.active() {
            return Vec::new();
        }
        let mut c = Changes {
            k: self,
            vfs: None,
            cx,
            mem,
            out: Vec::new(),
        };
        let dirfd = |v: u64| v as i64;
        match sys {
            Sysno::Write
            | Sysno::Pwrite64
            | Sysno::Writev
            | Sysno::Pwritev
            | Sysno::Pwritev2
            | Sysno::Fallocate
            | Sysno::Sendfile => c.fd(a[0], ev::WRITE, true),
            Sysno::Ftruncate => c.fd(a[0], ev::WRITE | ev::ATTRIB, true),
            Sysno::CopyFileRange => c.fd(a[2], ev::WRITE, true),
            Sysno::Fchmod | Sysno::Fchown | Sysno::Fsetxattr | Sysno::Fremovexattr => {
                c.fd(a[0], ev::ATTRIB, false);
            }
            Sysno::Utimensat if a[1] == 0 => c.fd(a[0], ev::ATTRIB, false),
            Sysno::Utimensat | Sysno::Fchownat => {
                let follow =
                    a[if sys == Sysno::Utimensat { 3 } else { 4 }] & AT_SYMLINK_NOFOLLOW == 0;
                c.path(dirfd(a[0]), a[1], follow, ev::ATTRIB);
            }
            Sysno::Fchmodat | Sysno::Fchmodat2 => {
                let follow = sys == Sysno::Fchmodat || a[3] & AT_SYMLINK_NOFOLLOW == 0;
                c.path(dirfd(a[0]), a[1], follow, ev::ATTRIB);
            }
            Sysno::Chmod | Sysno::Chown | Sysno::Setxattr | Sysno::Removexattr => {
                c.path(AT_FDCWD, a[0], true, ev::ATTRIB);
            }
            Sysno::Lchown | Sysno::Lsetxattr | Sysno::Lremovexattr => {
                c.path(AT_FDCWD, a[0], false, ev::ATTRIB);
            }
            Sysno::Truncate => c.path_grows(AT_FDCWD, a[0], ev::WRITE | ev::ATTRIB),
            Sysno::Unlinkat => c.remove(dirfd(a[0]), a[1], a[2] & AT_REMOVEDIR != 0),
            Sysno::Unlink => c.remove(AT_FDCWD, a[0], false),
            Sysno::Rmdir => c.remove(AT_FDCWD, a[0], true),
            Sysno::Renameat | Sysno::Renameat2 => c.rename(dirfd(a[0]), a[1], dirfd(a[2]), a[3]),
            Sysno::Rename => c.rename(AT_FDCWD, a[0], AT_FDCWD, a[1]),
            Sysno::Linkat => {
                c.path(
                    dirfd(a[0]),
                    a[1],
                    a[4] & AT_SYMLINK_FOLLOW != 0,
                    ev::LINK | ev::ATTRIB,
                );
                c.entry_in(dirfd(a[2]), a[3], ev::WRITE);
            }
            Sysno::Link => {
                c.path(AT_FDCWD, a[0], false, ev::LINK | ev::ATTRIB);
                c.entry_in(AT_FDCWD, a[1], ev::WRITE);
            }
            Sysno::Mkdirat => c.entry_in(dirfd(a[0]), a[1], ev::WRITE | ev::LINK),
            Sysno::Mkdir => c.entry_in(AT_FDCWD, a[0], ev::WRITE | ev::LINK),
            Sysno::Mknodat => c.entry_in(dirfd(a[0]), a[1], ev::WRITE),
            Sysno::Mknod => c.entry_in(AT_FDCWD, a[0], ev::WRITE),
            Sysno::Symlinkat => c.entry_in(dirfd(a[1]), a[2], ev::WRITE),
            Sysno::Symlink => c.entry_in(AT_FDCWD, a[1], ev::WRITE),
            Sysno::Openat => c.open(dirfd(a[0]), a[1], a[2]),
            Sysno::Open => c.open(AT_FDCWD, a[0], a[1]),
            Sysno::Creat => c.open(AT_FDCWD, a[0], O_CREAT | O_TRUNC),
            _ => {}
        }
        c.out
    }

    /// The call is done (`ret`, `block`: whether it waits to run again):
    /// if it succeeded, what it changed is posted, and its watchers woken.
    pub(super) fn fsnotify_after(
        &self,
        cx: &ServiceCtx,
        sys: Sysno,
        pending: Vec<Pending>,
        ret: i64,
    ) {
        if pending.is_empty() || cx.block || (-4095..0).contains(&ret) {
            return;
        }
        if ret == 0
            && matches!(
                sys,
                Sysno::Write
                    | Sysno::Pwrite64
                    | Sysno::Writev
                    | Sysno::Pwritev
                    | Sysno::Pwritev2
                    | Sysno::Sendfile
                    | Sysno::CopyFileRange
            )
        {
            return;
        }
        let mut wake = Vec::new();
        for p in pending {
            let mut events = p.events;
            if let Some((path, before)) = &p.grows
                && self
                    .vfs_for(cx)
                    .stat(path)
                    .is_some_and(|a| a.size > *before)
            {
                events |= ev::EXTEND;
            }
            wake.extend(self.fsnotify.post(p.node, events));
        }
        if !wake.is_empty() {
            let mut sh = self.shared.lock().unwrap();
            for k in wake {
                Self::futex_wake_key(&mut sh, k, i64::from(i32::MAX), u32::MAX);
            }
        }
    }

    /// The node descriptor `fd` is open on.
    pub(super) fn fsnotify_fd_node(&self, cx: &ServiceCtx, fd: i32) -> Option<NodeKey> {
        let (Fd::File { path, .. } | Fd::Dir { path, .. }) = cx.cur.fds.get(fd)? else {
            return None;
        };
        let a = self.vfs_for(cx).stat(path)?;
        Some((a.dev, a.inode))
    }
}

/// Working out a call's changes.
struct Changes<'a> {
    k: &'a Kernel,
    vfs: Option<std::sync::MutexGuard<'a, MountTable>>,
    cx: &'a ServiceCtx,
    mem: &'a GuestMemory,
    out: Vec<Pending>,
}

impl Changes<'_> {
    // While a watch exists, unrelated syscalls still take no VFS lock.
    fn vfs(&mut self) -> &mut MountTable {
        self.vfs.get_or_insert_with(|| self.k.vfs_for(self.cx))
    }

    fn push(&mut self, abs: &str, events: u32, grows: bool) {
        if let Some(a) = self.vfs().stat(abs) {
            self.out.push(Pending {
                node: (a.dev, a.inode),
                events,
                grows: grows.then(|| (abs.to_owned(), a.size)),
            });
        }
    }

    /// The path a call's name argument at `ptr` names (relative to
    /// `dirfd`), its last link followed if `follow`.
    fn resolve(&mut self, dirfd: i64, ptr: u64, follow: bool) -> Option<String> {
        let rel = super::read_path(self.mem, ptr)?;
        if rel.is_empty() {
            return None;
        }
        let (k, cx) = (self.k, self.cx);
        k.lookup_at(self.vfs(), cx, dirfd, &rel, follow).ok()
    }

    /// The file descriptor `fd` is open on.
    fn fd(&mut self, fd: u64, events: u32, grows: bool) {
        if let Some(Fd::File { path, .. } | Fd::Dir { path, .. }) = self.cx.cur.fds.get(fd as i32) {
            self.push(path, events, grows);
        }
    }

    /// The node a name names.
    fn path(&mut self, dirfd: i64, ptr: u64, follow: bool, events: u32) {
        if let Some(abs) = self.resolve(dirfd, ptr, follow) {
            self.push(&abs, events, false);
        }
    }

    /// The node a name names, which may grow (`truncate`).
    fn path_grows(&mut self, dirfd: i64, ptr: u64, events: u32) {
        if let Some(abs) = self.resolve(dirfd, ptr, true) {
            self.push(&abs, events, true);
        }
    }

    /// The directory a new (or removed) entry's name is in.
    fn entry_in(&mut self, dirfd: i64, ptr: u64, events: u32) {
        if let Some(abs) = self.resolve(dirfd, ptr, false) {
            self.push(parent_of(&abs), events, false);
        }
    }

    /// `unlink`/`rmdir`: the node goes, its directory changes.
    fn remove(&mut self, dirfd: i64, ptr: u64, dir: bool) {
        if let Some(abs) = self.resolve(dirfd, ptr, false) {
            self.push(&abs, ev::DELETE, false);
            self.push(
                parent_of(&abs),
                ev::WRITE | if dir { ev::LINK } else { 0 },
                false,
            );
        }
    }

    /// `rename`: the node is renamed, the one it replaces deleted, both
    /// directories change.
    fn rename(&mut self, olddir: i64, old: u64, newdir: i64, new: u64) {
        let (Some(from), Some(to)) = (
            self.resolve(olddir, old, false),
            self.resolve(newdir, new, false),
        ) else {
            return;
        };
        let Some(a) = self.vfs().stat(&from) else {
            return;
        };
        if self
            .vfs()
            .stat(&to)
            .is_some_and(|b| (a.dev, a.inode) == (b.dev, b.inode))
        {
            return;
        }
        let is_dir = a.kind == NodeKind::Dir;
        self.push(&from, ev::RENAME, false);
        self.push(&to, ev::DELETE, false);
        let (pf, pt) = (parent_of(&from), parent_of(&to));
        let link = if is_dir && pf != pt { ev::LINK } else { 0 };
        self.push(pf, ev::WRITE | link, false);
        if pt != pf {
            self.push(pt, ev::WRITE | link, false);
        }
    }

    /// `open`: with `O_CREAT` of a name that isn't there, its directory
    /// changes; with `O_TRUNC` of a file that is, the file does.
    fn open(&mut self, dirfd: i64, ptr: u64, flags: u64) {
        if flags & (O_CREAT | O_TRUNC) == 0 {
            return;
        }
        let Some(abs) = self.resolve(dirfd, ptr, true) else {
            return;
        };
        if self.vfs().stat(&abs).is_some() {
            if flags & O_TRUNC != 0 {
                self.push(&abs, ev::WRITE | ev::ATTRIB, false);
            }
        } else if flags & O_CREAT != 0 {
            self.push(parent_of(&abs), ev::WRITE, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watches_see_what_is_posted_to_their_node() {
        let n = FsNotify::default();
        assert!(!n.active());
        let w = n.watch((1, 2));
        let other = n.watch((1, 3));
        w.wake_too(FutexKey::Shared(7));
        assert!(n.active());
        assert_eq!(
            n.post((1, 2), ev::WRITE | ev::EXTEND),
            [FutexKey::Shared(7)]
        );
        assert_eq!(w.pending(ev::WRITE), ev::WRITE);
        assert_eq!(w.take(ev::WRITE | ev::DELETE), ev::WRITE);
        assert_eq!(w.take(ev::WRITE), 0);
        assert_eq!(w.pending(!0), ev::EXTEND, "events not asked for stay");
        assert_eq!(other.pending(!0), 0);
        drop((w, other));
        assert!(!n.active(), "dropping the watches switches off tracking");
        assert_eq!(n.post((1, 2), ev::DELETE), []);
        assert_eq!(n.post((1, 3), ev::DELETE), []);
        assert!(!n.active(), "nothing watches any more");
    }
}
