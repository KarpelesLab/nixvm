//! Change notifications on filesystem nodes: who watches a node (by its
//! device and inode number), and what happens to it. Linux's inotify
//! ([`super::inotify`]) and kqueue's `EVFILT_VNODE` (a Darwin task's) both
//! watch through it.
//!
//! It costs nothing until something watches: every hook below starts with
//! one load of a counter ([`FsNotify::active`]) and returns when nothing in
//! the VM watches. Once something does, the kernel's file calls say what
//! they did where Linux's VFS says it (`include/linux/fsnotify.h`): a file
//! event ([`Kernel::fsn_file`]: open, read, write, attributes, close) goes to
//! the watches of the file's directory, with the file's name, and to the
//! file's own; a directory entry event ([`Kernel::fsn_created`] and the
//! like) to the directory's; a link count, a move or the end of an inode to
//! the inode's.
//!
//! A node is its device and inode number, so a watch follows a file through
//! renames and hard links and is reached by whichever path, mount or mount
//! namespace names it. An overlay gives a node another inode number when it
//! copies it up; it says so ([`crate::fs::NodeMoves`]) and the watches
//! follow.
//!
//! One lock holds all of it — the watches and every inotify queue — and it
//! is the last in the kernel's order (after `pollfds`): events are posted
//! with the mount table locked, and nothing here calls back into it.
//!
//! The kqueue side keeps BSD's `NOTE_*` values ([`ev`]), so a kqueue reports
//! them as they are.
//!
//! Where it differs from Linux, which tells these through its open files
//! and dentries and this kernel through paths:
//!
//! - Opening a device or a pty raises no `IN_OPEN` (nor its close an
//!   `IN_CLOSE_*`), and an `O_TMPFILE` open none either.
//! - A mapping doesn't hold its file open: the file's close is told at the
//!   last close of its descriptors, not at the `munmap` that follows.
//! - A descriptor sent over a socket and never received raises no close.
//! - A removed directory's watches end at the `rmdir`, also while a
//!   descriptor still has it open.
//! - What goes through the descriptors of a file unlinked while open is
//!   told to the directory it was in under one name: the first of its names
//!   that was unlinked with descriptors opened by it. Whether a descriptor
//!   was opened by a name is known of the tasks at rest only (a task
//!   running on another CPU counts as having opened by another name).
//! - The limits are the VM's (`/proc/sys/fs/inotify`), counted against the
//!   user who owns the task's user namespace as Linux counts them there;
//!   the per-namespace limits of `/proc/sys/user/max_inotify_*` are not
//!   kept apart.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use super::fd::Fd;
use super::orphan::ORPHAN_PREFIX;
use super::{Kernel, ServiceCtx, parent_of};
use crate::fs::{Attrs, MountTable, NodeKind, OpenPath};
use crate::kernel::futex::FutexKey;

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

/// inotify's event and flag bits (`include/uapi/linux/inotify.h`).
pub(crate) mod inm {
    pub const ACCESS: u32 = 0x1;
    pub const MODIFY: u32 = 0x2;
    pub const ATTRIB: u32 = 0x4;
    pub const CLOSE_WRITE: u32 = 0x8;
    pub const CLOSE_NOWRITE: u32 = 0x10;
    pub const OPEN: u32 = 0x20;
    pub const MOVED_FROM: u32 = 0x40;
    pub const MOVED_TO: u32 = 0x80;
    pub const CREATE: u32 = 0x100;
    pub const DELETE: u32 = 0x200;
    pub const DELETE_SELF: u32 = 0x400;
    pub const MOVE_SELF: u32 = 0x800;
    pub const UNMOUNT: u32 = 0x2000;
    pub const Q_OVERFLOW: u32 = 0x4000;
    pub const IGNORED: u32 = 0x8000;
    pub const ONLYDIR: u32 = 0x0100_0000;
    pub const DONT_FOLLOW: u32 = 0x0200_0000;
    pub const EXCL_UNLINK: u32 = 0x0400_0000;
    pub const MASK_CREATE: u32 = 0x1000_0000;
    pub const MASK_ADD: u32 = 0x2000_0000;
    pub const ISDIR: u32 = 0x4000_0000;
    pub const ONESHOT: u32 = 0x8000_0000;
    /// `IN_ALL_EVENTS`: what a watch can ask for.
    pub const ALL_EVENTS: u32 = 0xfff;
    /// `ALL_INOTIFY_BITS`: every bit `inotify_add_watch` takes.
    pub const ALL_BITS: u32 = ALL_EVENTS
        | UNMOUNT
        | Q_OVERFLOW
        | IGNORED
        | ONLYDIR
        | DONT_FOLLOW
        | EXCL_UNLINK
        | MASK_CREATE
        | MASK_ADD
        | ISDIR
        | ONESHOT;
    /// What an event read from the descriptor may carry
    /// (`inotify_mask_to_arg`).
    pub const REPORTED: u32 = ALL_EVENTS | ISDIR | UNMOUNT | IGNORED | Q_OVERFLOW;
    /// The events of a file its directory's watches are told too
    /// (`FS_EVENTS_POSS_ON_CHILD`).
    pub const ON_CHILD: u32 = ACCESS | MODIFY | ATTRIB | CLOSE_WRITE | CLOSE_NOWRITE | OPEN;
}

/// A node: its device and inode number.
pub(crate) type NodeKey = (u64, u64);

/// The defaults of `/proc/sys/fs/inotify/`: Linux's, but for the watches,
/// which Linux sizes by the machine's memory (8192 to 1048576) and
/// distributions raise to this.
pub(crate) const MAX_USER_WATCHES: u64 = 524_288;
pub(crate) const MAX_USER_INSTANCES: u64 = 128;
pub(crate) const MAX_QUEUED_EVENTS: u64 = 16_384;

/// The most the VM's root may raise each of those to: Linux takes up to
/// `INT_MAX`, but a VM's queues and watches are its host's memory. They are
/// charged to the VM's kernel memory too ([`Group::charge`]); these keep a
/// knob from promising what that will refuse anyway.
pub(crate) const CEILING_USER_WATCHES: u64 = 1 << 22;
pub(crate) const CEILING_USER_INSTANCES: u64 = 1 << 16;
pub(crate) const CEILING_QUEUED_EVENTS: u64 = 1 << 20;

/// What a watch costs the VM's kernel memory beyond its paths: its record,
/// and its entries in the instance's and the node's maps.
const WATCH_OVERHEAD: u64 = 256;

/// Counted in [`FsNotify::live`] for as long as it lives.
#[derive(Debug)]
struct Live(Arc<AtomicUsize>);

impl Live {
    fn new(count: &Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(count))
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// One kqueue watch on a node: what happened since it was last looked at,
/// and who to wake.
#[derive(Debug)]
pub(crate) struct NodeWatch {
    _live: Live,
    events: AtomicU32,
    wake: Mutex<Vec<FutexKey>>,
}

#[cfg_attr(not(feature = "darwin"), allow(dead_code))]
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

/// One event in an inotify queue (`struct inotify_event_info`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Event {
    pub wd: i32,
    pub mask: u32,
    pub cookie: u32,
    pub name: Option<Box<str>>,
}

impl Event {
    /// What it costs the VM's kernel memory while queued.
    fn cost(&self) -> u64 {
        (std::mem::size_of::<Self>() + self.name.as_ref().map_or(0, |n| n.len())) as u64
    }

    /// The bytes its name takes in a read: the name, a NUL, and padding to
    /// a multiple of the header's size (`round_event_name_len`).
    pub(crate) fn name_len(&self) -> usize {
        self.name
            .as_ref()
            .map_or(0, |n| (n.len() + 1).next_multiple_of(EVENT_HEADER))
    }

    /// The bytes it takes in a read.
    pub(crate) fn len(&self) -> usize {
        EVENT_HEADER + self.name_len()
    }
}

/// `sizeof(struct inotify_event)`.
pub(crate) const EVENT_HEADER: usize = 16;

/// One watch of an inotify instance (`struct inotify_inode_mark`).
#[derive(Debug, Clone)]
pub(crate) struct WatchRec {
    pub node: NodeKey,
    /// The events asked for (of `IN_ALL_EVENTS`).
    pub mask: u32,
    /// `IN_EXCL_UNLINK`.
    pub excl_unlink: bool,
    /// `IN_ONESHOT`.
    pub oneshot: bool,
    /// The node is a directory (its `IN_UNMOUNT` says `IN_ISDIR`).
    pub dir: bool,
    /// The path it was added by: how a snapshot finds the node again.
    pub at: WatchPath,
}

/// A path as a task named it: in its mount namespace, under its root
/// directory.
#[derive(Debug, Clone, Default)]
pub(crate) struct WatchPath {
    pub path: String,
    pub mnt_ns: u32,
    pub root: String,
}

impl WatchPath {
    /// What a watch added by it costs the VM's kernel memory.
    fn cost(&self) -> u64 {
        WATCH_OVERHEAD + (self.path.len() + self.root.len()) as u64
    }
}

/// One inotify instance (`struct fsnotify_group`).
#[derive(Debug, Default)]
pub(crate) struct Group {
    pub watches: BTreeMap<i32, WatchRec>,
    by_node: HashMap<NodeKey, i32>,
    /// The last watch descriptor given out: the next is the first free one
    /// after it (`idr_alloc_cyclic`).
    pub last_wd: i32,
    pub queue: VecDeque<Event>,
    /// The overflow event is in the queue.
    overflowed: bool,
    /// `max_queued_events` when the instance was made.
    pub max_events: usize,
    /// How many events were ever queued: an edge-triggered poller's level.
    pub queued: u64,
    /// Whose instance it is (the user its watches count against).
    pub uid: u32,
    /// The VM's kernel memory, which its queued events and its watches are
    /// charged to (`None`: charged nowhere).
    quota: Option<Arc<crate::limits::Quota>>,
    /// How much of it they hold, given back as they go and when it goes.
    charged: u64,
}

impl Drop for Group {
    fn drop(&mut self) {
        self.uncharge(self.charged);
    }
}

impl Group {
    /// Charge `bytes` to the VM's kernel memory: `false` if that would be
    /// past its limit, unless `force`d (for what a snapshot recorded).
    fn charge(&mut self, bytes: u64, force: bool) -> bool {
        match &self.quota {
            Some(q) if force => q.force_charge(bytes),
            Some(q) if !q.try_charge(bytes) => return false,
            _ => {}
        }
        self.charged += bytes;
        true
    }

    /// What its watches cost went from `was` to `is` (a rename made their
    /// paths longer or shorter): what can't be refused now is charged anyway.
    fn recharge(&mut self, was: u64, is: u64) {
        if is > was {
            self.charge(is - was, true);
        } else {
            self.uncharge(was - is);
        }
    }

    fn uncharge(&mut self, bytes: u64) {
        let bytes = bytes.min(self.charged);
        if let Some(q) = &self.quota {
            q.release(bytes);
        }
        self.charged -= bytes;
    }

    /// Queue `e` (`fsnotify_insert_event` with `inotify_merge`): dropped
    /// for an overflow event when the queue is full, or the VM's kernel
    /// memory is, or when it says what the queue's last event says. (The
    /// overflow event, one at most, is charged nothing.)
    fn push(&mut self, e: Event) {
        let full = self.queue.len() >= self.max_events;
        let e = if full || (!self.mergeable(&e) && !self.charge(e.cost(), false)) {
            if self.overflowed {
                return;
            }
            self.overflowed = true;
            Event {
                wd: -1,
                mask: inm::Q_OVERFLOW,
                cookie: 0,
                name: None,
            }
        } else if self.mergeable(&e) {
            return;
        } else {
            e
        };
        self.queue.push_back(e);
        self.queued += 1;
    }

    /// Whether `e` says what the queue's last event says, and is dropped.
    fn mergeable(&self, e: &Event) -> bool {
        self.queue.back().is_some_and(|last| {
            last.mask & inm::IGNORED == 0
                && last.mask == e.mask
                && last.wd == e.wd
                && last.name == e.name
        })
    }

    /// Take the first event (a read).
    pub(crate) fn pop(&mut self) -> Option<Event> {
        let e = self.queue.pop_front()?;
        if e.mask & inm::Q_OVERFLOW != 0 {
            self.overflowed = false;
        } else {
            self.uncharge(e.cost());
        }
        Some(e)
    }

    /// The watch descriptor a new watch gets.
    fn next_wd(&self) -> i32 {
        let mut wd = self.last_wd;
        loop {
            wd = if wd == i32::MAX { 1 } else { wd + 1 };
            if !self.watches.contains_key(&wd) {
                return wd;
            }
        }
    }

    /// Put back a queue a snapshot saved.
    pub(crate) fn restore_queue(&mut self, events: Vec<Event>, queued: u64) {
        self.overflowed = events.iter().any(|e| e.mask & inm::Q_OVERFLOW != 0);
        let held = events
            .iter()
            .filter(|e| e.mask & inm::Q_OVERFLOW == 0)
            .map(Event::cost)
            .sum();
        for e in self.queue.drain(..).collect::<Vec<_>>() {
            if e.mask & inm::Q_OVERFLOW == 0 {
                self.uncharge(e.cost());
            }
        }
        self.charge(held, true);
        self.queue = events.into();
        self.queued = queued;
    }
}

/// What watches a node.
#[derive(Debug, Default)]
struct Marks {
    vnode: Vec<Weak<NodeWatch>>,
    /// Inotify watches: the instance and its watch descriptor.
    inotify: Vec<(u64, i32)>,
    /// Its size when a kqueue watch last heard of it (to tell `EXTEND`).
    size: Option<u64>,
}

impl Marks {
    fn is_empty(&self) -> bool {
        self.inotify.is_empty() && self.vnode.iter().all(|w| w.strong_count() == 0)
    }
}

/// Everything behind the lock.
#[derive(Debug, Default)]
pub(crate) struct Hub {
    nodes: HashMap<NodeKey, Marks>,
    pub groups: HashMap<u64, Group>,
    next_group: u64,
    /// Per user: instances, watches.
    users: HashMap<u32, (u64, u64)>,
    /// Files unlinked while open (by the hidden name's node): the directory
    /// they were in and their name there, which their events still go to.
    unlinked: HashMap<NodeKey, (NodeKey, String)>,
    /// Sizes [`Kernel::fsnotify_fd_node`] saw, for the watch that follows.
    sizes: HashMap<NodeKey, u64>,
    /// kqueue waiters to wake once no kernel lock is held.
    wakes: Vec<FutexKey>,
    /// Watched nodes that got another inode number
    /// ([`FsNotify::node_moved`]), by the one they had: a call that looked a
    /// node up before it changed it (an unlink, a rename) still finds its
    /// watches.
    forward: HashMap<NodeKey, NodeKey>,
}

/// The node a file event is about, as a hook found it.
#[derive(Debug)]
pub(super) struct Subject {
    node: NodeKey,
    is_dir: bool,
    /// A device, FIFO or socket: its reads and writes aren't its
    /// directory's business (`d_is_special` in `__fsnotify_parent`).
    special: bool,
    size: u64,
    /// The directory it is in and its name there.
    parent: Option<(NodeKey, String)>,
    /// It has no name any more (unlinked while open).
    unlinked: bool,
}

/// A name about to be removed ([`Kernel::fsn_removing`]).
#[derive(Debug)]
pub(super) struct Gone {
    node: NodeKey,
    is_dir: bool,
    /// Its last link.
    last: bool,
    parent: Option<(NodeKey, String)>,
    /// A hidden name of an unlinked file, going for good.
    orphan: bool,
}

/// What keeps a file whose name is going (an unlink, a rename onto it)
/// alive, as Linux's dentries have it: the inode ends (`IN_DELETE_SELF`)
/// when the last name's dentry is dropped, which is at once unless a
/// descriptor was opened by that very name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kept {
    /// Nothing has it open.
    No,
    /// Descriptors opened by this name: its end waits for their last close.
    ByName,
    /// Descriptors opened by another name of it (gone too, if this is the
    /// last): its watches end now, though it lives on.
    Elsewhere,
}

/// A rename about to be made ([`Kernel::fsn_renaming`]).
#[derive(Debug)]
pub(super) struct Moving {
    node: NodeKey,
    is_dir: bool,
    from: Option<(NodeKey, String)>,
    to: Option<(NodeKey, String)>,
    /// What it replaces: the node, whether a directory, whether its last
    /// link.
    target: Option<(NodeKey, bool, bool)>,
    /// The two paths, as the task that renames names them.
    paths: WatchPath,
    new_path: String,
}

impl Hub {
    /// `node`, by the inode number it has now.
    #[inline]
    fn now(&self, mut node: NodeKey) -> NodeKey {
        if !self.forward.is_empty() {
            // A node moves once (an overlay's lower inode to its upper one).
            for _ in 0..4 {
                match self.forward.get(&node) {
                    Some(&to) => node = to,
                    None => break,
                }
            }
        }
        node
    }

    fn drop_watch(&mut self, live: &AtomicUsize, gid: u64, wd: i32, ignored: bool) {
        let Some(g) = self.groups.get_mut(&gid) else {
            return;
        };
        let Some(w) = g.watches.remove(&wd) else {
            return;
        };
        g.by_node.remove(&w.node);
        g.uncharge(w.at.cost());
        if ignored {
            g.push(Event {
                wd,
                mask: inm::IGNORED,
                cookie: 0,
                name: None,
            });
        }
        if let Some(u) = self.users.get_mut(&g.uid) {
            u.1 = u.1.saturating_sub(1);
        }
        live.fetch_sub(1, Ordering::AcqRel);
        if let Some(m) = self.nodes.get_mut(&w.node) {
            m.inotify.retain(|&(g2, w2)| (g2, w2) != (gid, wd));
            if m.is_empty() {
                self.nodes.remove(&w.node);
            }
        }
    }

    /// `mask` (with `IN_ISDIR` if about a directory) happened: tell `node`'s
    /// inotify watches. `excl`: the event is of a file with no name left, which
    /// `IN_EXCL_UNLINK` watches don't hear of.
    fn tell_marks(
        &mut self,
        live: &AtomicUsize,
        node: NodeKey,
        mut mask: u32,
        name: Option<&str>,
        cookie: u32,
        excl: bool,
    ) {
        let node = self.now(node);
        let Some(m) = self.nodes.get(&node) else {
            return;
        };
        if m.inotify.is_empty() {
            return;
        }
        // inotify never said `IN_ISDIR` with these two.
        if mask & (inm::MOVE_SELF | inm::DELETE_SELF) != 0 {
            mask &= !inm::ISDIR;
        }
        for (gid, wd) in m.inotify.clone() {
            let Some(g) = self.groups.get_mut(&gid) else {
                continue;
            };
            let Some(w) = g.watches.get(&wd) else {
                continue;
            };
            if excl && w.excl_unlink {
                continue;
            }
            // Every watch hears of an unmount (`fsnotify_inode` says
            // whether of a directory).
            if mask & (w.mask | inm::UNMOUNT) & (inm::ALL_EVENTS | inm::UNMOUNT) == 0 {
                continue;
            }
            let oneshot = w.oneshot;
            let isdir = if mask & inm::UNMOUNT != 0 && w.dir {
                inm::ISDIR
            } else {
                0
            };
            g.push(Event {
                wd,
                mask: (mask | isdir) & inm::REPORTED,
                cookie,
                name: name.map(Into::into),
            });
            if oneshot {
                self.drop_watch(live, gid, wd, true);
            }
        }
    }

    /// OR `note` into `node`'s kqueue watches.
    fn vnode(&mut self, node: NodeKey, mut note: u32, size: Option<u64>) {
        if note == 0 {
            return;
        }
        let node = self.now(node);
        let Some(m) = self.nodes.get_mut(&node) else {
            return;
        };
        if m.vnode.is_empty() {
            return;
        }
        if let Some(size) = size {
            if note & ev::WRITE != 0 && m.size.is_some_and(|old| size > old) {
                note |= ev::EXTEND;
            }
            m.size = Some(size);
        }
        let wakes = &mut self.wakes;
        m.vnode.retain(|w| match w.upgrade() {
            Some(w) => {
                w.events.fetch_or(note, Ordering::AcqRel);
                wakes.extend(w.wake.lock().unwrap().iter().copied());
                true
            }
            None => false,
        });
        if m.is_empty() {
            self.nodes.remove(&node);
        }
    }

    /// Every inotify watch on `node` ends, with an `IN_IGNORED`
    /// (`__fsnotify_inode_delete`).
    fn inode_gone(&mut self, live: &AtomicUsize, node: NodeKey) {
        let node = self.now(node);
        let Some(m) = self.nodes.get(&node) else {
            return;
        };
        for (gid, wd) in m.inotify.clone() {
            self.drop_watch(live, gid, wd, true);
        }
    }

    /// Whether anything watches `node`.
    fn watched(&self, node: NodeKey) -> bool {
        self.nodes.contains_key(&self.now(node))
    }

    /// The file that is `node` lost its name `name` in directory `dir` but
    /// is still open by it. (One name is kept for a file: the first, should
    /// descriptors opened by several names of it outlive them all.)
    fn unlinked(&mut self, node: NodeKey, dir: &(NodeKey, String)) {
        let (node, dir) = (self.now(node), (self.now(dir.0), dir.1.clone()));
        self.unlinked.entry(node).or_insert(dir);
    }
}

/// The VM's watches, by node, and its inotify instances.
#[derive(Debug)]
pub(crate) struct FsNotify {
    /// How many watches live (inotify's and kqueue's): the hooks' gate.
    live: Arc<AtomicUsize>,
    hub: Mutex<Hub>,
    /// kqueue waiters wait to be woken ([`Kernel::fsnotify_flush`]).
    wake_pending: AtomicBool,
    /// The last rename cookie given out (`fsnotify_get_cookie`).
    cookie: AtomicU32,
    /// `/proc/sys/fs/inotify/{max_user_watches,max_user_instances,max_queued_events}`.
    pub(crate) max_user_watches: AtomicU64,
    pub(crate) max_user_instances: AtomicU64,
    pub(crate) max_queued_events: AtomicU64,
    /// The VM's kernel memory, which each instance's events and watches
    /// are charged to.
    quota: Arc<crate::limits::Quota>,
    /// Changes made on the host in host directories the guest watches.
    #[cfg(any(target_os = "linux", nixvm_linux))]
    pub(crate) host: super::inotify::host::HostWatcher,
}

impl Default for FsNotify {
    fn default() -> Self {
        Self {
            live: Arc::default(),
            hub: Mutex::default(),
            wake_pending: AtomicBool::new(false),
            cookie: AtomicU32::new(0),
            max_user_watches: AtomicU64::new(MAX_USER_WATCHES),
            max_user_instances: AtomicU64::new(MAX_USER_INSTANCES),
            max_queued_events: AtomicU64::new(MAX_QUEUED_EVENTS),
            quota: crate::limits::Quota::unlimited(),
            #[cfg(any(target_os = "linux", nixvm_linux))]
            host: super::inotify::host::HostWatcher::default(),
        }
    }
}

/// Why an inotify call failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WatchError {
    /// `IN_MASK_CREATE` and the node is watched already.
    Exists,
    /// The user's watches are used up.
    NoSpace,
}

impl FsNotify {
    /// Notifications whose queues and watches are charged to `quota`.
    pub(crate) fn new(quota: &Arc<crate::limits::Quota>) -> Self {
        Self {
            quota: Arc::clone(quota),
            ..Self::default()
        }
    }

    /// Whether anything watches (so calls that change files are worth
    /// looking at).
    #[inline]
    pub(crate) fn active(&self) -> bool {
        self.live.load(Ordering::Relaxed) != 0
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, Hub> {
        self.hub.lock().unwrap()
    }

    /// A new kqueue watch on `node` (it lasts as long as the `Arc` does).
    #[cfg_attr(not(feature = "darwin"), allow(dead_code))]
    pub(crate) fn watch(&self, node: NodeKey) -> Arc<NodeWatch> {
        let w = Arc::new(NodeWatch {
            _live: Live::new(&self.live),
            events: AtomicU32::new(0),
            wake: Mutex::default(),
        });
        let mut h = self.lock();
        h.nodes.retain(|_, m| {
            m.vnode.retain(|w| w.strong_count() > 0);
            !m.is_empty()
        });
        let size = h.sizes.remove(&node);
        h.sizes.clear();
        let m = h.nodes.entry(node).or_default();
        m.vnode.push(Arc::downgrade(&w));
        if size.is_some() {
            m.size = size;
        }
        w
    }

    /// A new inotify instance of user `uid`: its id, or `None` past the
    /// user's instances (`EMFILE`).
    pub(crate) fn new_group(&self, uid: u32) -> Option<u64> {
        self.new_group_within(uid, self.max_user_instances.load(Ordering::Relaxed))
    }

    /// A new instance of user `uid` whatever the limit is: one a snapshot
    /// recorded, which was there.
    pub(crate) fn restored_group(&self, uid: u32) -> u64 {
        self.new_group_within(uid, u64::MAX)
            .expect("no limit to be past")
    }

    fn new_group_within(&self, uid: u32, max: u64) -> Option<u64> {
        let mut h = self.lock();
        let u = h.users.entry(uid).or_default();
        if u.0 >= max {
            return None;
        }
        u.0 += 1;
        h.next_group += 1;
        let id = h.next_group;
        let mut g = Group::default();
        g.max_events = self.max_queued_events.load(Ordering::Relaxed) as usize;
        g.uid = uid;
        g.quota = Some(Arc::clone(&self.quota));
        h.groups.insert(id, g);
        Some(id)
    }

    /// The instance's descriptor is closed for good: its watches go.
    pub(crate) fn close_group(&self, id: u64) {
        let mut h = self.lock();
        let Some(mut g) = h.groups.remove(&id) else {
            return;
        };
        if let Some(u) = h.users.get_mut(&g.uid) {
            u.0 = u.0.saturating_sub(1);
            u.1 = u.1.saturating_sub(g.watches.len() as u64);
        }
        self.live.fetch_sub(g.watches.len(), Ordering::AcqRel);
        for (wd, w) in std::mem::take(&mut g.watches) {
            if let Some(m) = h.nodes.get_mut(&w.node) {
                m.inotify.retain(|&(g2, w2)| (g2, w2) != (id, wd));
                if m.is_empty() {
                    h.nodes.remove(&w.node);
                }
            }
        }
    }

    /// A watch a snapshot recorded, with the descriptor it had: `None` if
    /// the instance has one on that node, or of that descriptor, already.
    /// `arg` says `IN_ISDIR` for a directory's.
    pub(crate) fn restore_watch(
        &self,
        id: u64,
        node: NodeKey,
        arg: u32,
        at: WatchPath,
        wd: i32,
    ) -> Option<i32> {
        {
            let h = self.lock();
            let g = h.groups.get(&id)?;
            if g.by_node.contains_key(&node) || g.watches.contains_key(&wd) {
                return None;
            }
        }
        self.add_watch_within(id, node, arg & inm::ISDIR != 0, arg, at, Some(wd), u64::MAX)
            .ok()
    }

    /// `inotify_add_watch` once the node is known (`dir`: a directory):
    /// the watch descriptor (`inotify_update_watch`). `arg` is the call's
    /// mask.
    pub(crate) fn add_watch(
        &self,
        id: u64,
        node: NodeKey,
        dir: bool,
        arg: u32,
        at: WatchPath,
    ) -> Result<i32, WatchError> {
        let max = self.max_user_watches.load(Ordering::Relaxed);
        self.add_watch_within(id, node, dir, arg, at, None, max)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_watch_within(
        &self,
        id: u64,
        node: NodeKey,
        dir: bool,
        arg: u32,
        at: WatchPath,
        wd: Option<i32>,
        max: u64,
    ) -> Result<i32, WatchError> {
        let mut h = self.lock();
        let h = &mut *h;
        let node = h.now(node);
        let Some(g) = h.groups.get_mut(&id) else {
            return Err(WatchError::NoSpace);
        };
        if let Some(&wd) = g.by_node.get(&node) {
            if arg & inm::MASK_CREATE != 0 {
                return Err(WatchError::Exists);
            }
            let w = g.watches.get_mut(&wd).expect("a watch by its node");
            if arg & inm::MASK_ADD == 0 {
                w.mask = 0;
                w.excl_unlink = false;
                w.oneshot = false;
            }
            w.mask |= arg & inm::ALL_EVENTS;
            w.excl_unlink |= arg & inm::EXCL_UNLINK != 0;
            w.oneshot |= arg & inm::ONESHOT != 0;
            return Ok(wd);
        }
        let u = h.users.entry(g.uid).or_default();
        if u.1 >= max {
            return Err(WatchError::NoSpace);
        }
        // Past the VM's kernel memory, as past the user's watches; but a
        // watch a snapshot recorded was there.
        if !g.charge(at.cost(), wd.is_some()) {
            return Err(WatchError::NoSpace);
        }
        u.1 += 1;
        let wd = wd.unwrap_or_else(|| {
            g.last_wd = g.next_wd();
            g.last_wd
        });
        g.watches.insert(
            wd,
            WatchRec {
                node,
                mask: arg & inm::ALL_EVENTS,
                excl_unlink: arg & inm::EXCL_UNLINK != 0,
                oneshot: arg & inm::ONESHOT != 0,
                dir,
                at,
            },
        );
        g.by_node.insert(node, wd);
        h.nodes.entry(node).or_default().inotify.push((id, wd));
        self.live.fetch_add(1, Ordering::AcqRel);
        Ok(wd)
    }

    /// `inotify_rm_watch`: whether the instance had the watch.
    pub(crate) fn rm_watch(&self, id: u64, wd: i32) -> bool {
        let mut h = self.lock();
        if !h
            .groups
            .get(&id)
            .is_some_and(|g| g.watches.contains_key(&wd))
        {
            return false;
        }
        h.drop_watch(&self.live, id, wd, true);
        true
    }

    /// The node at `from.path` (as a task of that mount namespace and root
    /// names it) is at `to` now: the watches added by that path, or for a
    /// directory by a path under it, are on what the new one names — which
    /// is how a snapshot records them.
    fn paths_renamed(&self, node: NodeKey, is_dir: bool, from: &WatchPath, to: &str) {
        let mut h = self.lock();
        let h = &mut *h;
        let same_view = |w: &WatchRec| w.at.mnt_ns == from.mnt_ns && w.at.root == from.root;
        if is_dir {
            let under = |p: &str| {
                p.strip_prefix(from.path.as_str())
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
            };
            for g in h.groups.values_mut() {
                let (mut was, mut is) = (0, 0);
                for w in g.watches.values_mut() {
                    if same_view(w) && under(&w.at.path) {
                        was += w.at.cost();
                        w.at.path = format!("{to}{}", &w.at.path[from.path.len()..]);
                        is += w.at.cost();
                    }
                }
                g.recharge(was, is);
            }
            return;
        }
        let node = h.now(node);
        let Some(m) = h.nodes.get(&node) else {
            return;
        };
        for &(gid, wd) in &m.inotify {
            if let Some(g) = h.groups.get_mut(&gid)
                && let Some(w) = g.watches.get_mut(&wd)
                && same_view(w)
                && w.at.path == from.path
            {
                let was = w.at.cost();
                to.clone_into(&mut w.at.path);
                let is = w.at.cost();
                g.recharge(was, is);
            }
        }
    }

    /// The files unlinked while open whose directory still hears of them:
    /// each with the directory and the name it had there (for a snapshot).
    pub(crate) fn unlinked_names(&self) -> Vec<(NodeKey, NodeKey, String)> {
        let h = self.lock();
        h.unlinked
            .iter()
            .map(|(&node, (dir, name))| (node, *dir, name.clone()))
            .collect()
    }

    /// Put back one of [`Self::unlinked_names`].
    pub(crate) fn restore_unlinked(&self, node: NodeKey, dir: NodeKey, name: String) {
        self.lock().unlinked.insert(node, (dir, name));
    }

    /// Rename cookies carry on after `cookie` (the last one a snapshot's
    /// queued events have): a new one pairs with nothing not read yet.
    pub(crate) fn cookies_after(&self, cookie: u32) {
        self.cookie.fetch_max(cookie, Ordering::Relaxed);
    }

    /// A new rename cookie.
    fn next_cookie(&self) -> u32 {
        self.cookie.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    /// The node of device `dev` that was inode `old` is inode `new` from now
    /// on (an overlay copied it up): its watches follow.
    pub(crate) fn node_moved(&self, dev: u64, old: u64, new: u64) {
        let mut h = self.lock();
        let h = &mut *h;
        let (from, to) = ((dev, old), (dev, new));
        if let Some(u) = h.unlinked.remove(&from) {
            h.unlinked.insert(to, u);
        }
        for u in h.unlinked.values_mut() {
            if u.0 == from {
                u.0 = to;
            }
        }
        let Some(m) = h.nodes.remove(&from) else {
            return;
        };
        h.forward.insert(from, to);
        for &(gid, wd) in &m.inotify {
            if let Some(g) = h.groups.get_mut(&gid) {
                g.by_node.remove(&from);
                g.by_node.insert(to, wd);
                if let Some(w) = g.watches.get_mut(&wd) {
                    w.node = to;
                }
            }
        }
        let into = h.nodes.entry(to).or_default();
        into.vnode.extend(m.vnode);
        into.inotify.extend(m.inotify);
        into.size = into.size.or(m.size);
    }

    /// The filesystem that is device `dev` is unmounted for good: its
    /// watches hear `IN_UNMOUNT`, then go (`fsnotify_unmount_inodes`).
    pub(crate) fn unmounted(&self, dev: u64) {
        if !self.active() {
            return;
        }
        let mut h = self.lock();
        let nodes: Vec<NodeKey> = h.nodes.keys().filter(|n| n.0 == dev).copied().collect();
        for node in nodes {
            h.tell_marks(&self.live, node, inm::UNMOUNT, None, 0, false);
            h.inode_gone(&self.live, node);
        }
        h.unlinked.retain(|n, _| n.0 != dev);
    }

    /// A file event (`fsnotify_parent`): to the directory's watches with
    /// the file's name, then to the file's own. `has_path`: it came through
    /// an open file (`fsnotify_file`), which is what `IN_EXCL_UNLINK` and
    /// the rule about special files look at. `note`: what kqueue watches of
    /// the file are told.
    fn file_event(&self, s: &Subject, mask: u32, has_path: bool, note: u32) {
        let mask = mask | if s.is_dir { inm::ISDIR } else { 0 };
        let excl = has_path && s.unlinked;
        let mut h = self.lock();
        if let Some((dir, name)) = &s.parent
            && mask & inm::ON_CHILD != 0
            && !(has_path && s.special && mask & (inm::ACCESS | inm::MODIFY) != 0)
        {
            h.tell_marks(&self.live, *dir, mask, Some(name), 0, excl);
        }
        h.tell_marks(&self.live, s.node, mask, None, 0, excl);
        h.vnode(s.node, note, Some(s.size));
        self.wake_pending
            .fetch_or(!h.wakes.is_empty(), Ordering::Release);
    }

    /// A directory entry event (`fsnotify_name`): to the directory's
    /// watches, with the entry's name.
    fn name_event(&self, dir: &(NodeKey, String), mask: u32, cookie: u32, note: u32) {
        let mut h = self.lock();
        h.tell_marks(&self.live, dir.0, mask, Some(&dir.1), cookie, false);
        h.vnode(dir.0, note, None);
        self.wake_pending
            .fetch_or(!h.wakes.is_empty(), Ordering::Release);
    }

    /// An event of the inode alone (`fsnotify_inode`).
    fn inode_event(&self, node: NodeKey, is_dir: bool, mask: u32, note: u32) {
        let mask = mask | if is_dir { inm::ISDIR } else { 0 };
        let mut h = self.lock();
        h.tell_marks(&self.live, node, mask, None, 0, false);
        h.vnode(node, note, None);
        self.wake_pending
            .fetch_or(!h.wakes.is_empty(), Ordering::Release);
    }

    /// The inode's last name is gone: `IN_DELETE_SELF`, then its watches
    /// end (`fsnotify_inoderemove`). `for_good`: nothing has it open either.
    fn inode_removed(&self, node: NodeKey, is_dir: bool, for_good: bool) {
        let mask = inm::DELETE_SELF | if is_dir { inm::ISDIR } else { 0 };
        let mut h = self.lock();
        h.tell_marks(&self.live, node, mask, None, 0, false);
        h.inode_gone(&self.live, node);
        if for_good {
            let node = h.now(node);
            h.unlinked.remove(&node);
        }
    }

    /// An event the host's own inotify told of a watched node
    /// (`name`: of an entry in it), as it is.
    #[cfg(any(target_os = "linux", nixvm_linux))]
    pub(crate) fn host_event(&self, node: NodeKey, mask: u32, name: Option<&str>, cookie: u32) {
        let mut h = self.lock();
        h.tell_marks(&self.live, node, mask, name, cookie, false);
        let note = if mask
            & (inm::MODIFY | inm::CREATE | inm::DELETE | inm::MOVED_FROM | inm::MOVED_TO)
            != 0
        {
            ev::WRITE
        } else if mask & inm::ATTRIB != 0 {
            ev::ATTRIB
        } else if mask & inm::DELETE_SELF != 0 {
            ev::DELETE
        } else if mask & inm::MOVE_SELF != 0 {
            ev::RENAME
        } else {
            0
        };
        h.vnode(node, note, None);
        if mask & inm::DELETE_SELF != 0 {
            h.inode_gone(&self.live, node);
        }
        self.wake_pending
            .fetch_or(!h.wakes.is_empty(), Ordering::Release);
    }

    /// Whether any instance watches `node` (a kqueue watch doesn't count).
    #[cfg(any(target_os = "linux", nixvm_linux))]
    pub(crate) fn inotify_watched(&self, node: NodeKey) -> bool {
        self.lock()
            .nodes
            .get(&node)
            .is_some_and(|m| !m.inotify.is_empty())
    }
}

/// A directory and an entry's name in it, as [`Kernel::host_settle`] takes
/// them.
fn named(dir: Option<&(NodeKey, String)>) -> Option<(NodeKey, Option<&str>)> {
    dir.map(|(node, name)| (*node, Some(name.as_str())))
}

impl crate::fs::NodeMoves for FsNotify {
    fn active(&self) -> bool {
        FsNotify::active(self)
    }

    fn moved(&self, dev: u64, from: u64, to: u64) {
        self.node_moved(dev, from, to);
    }
}

impl Kernel {
    /// Wake the kqueue waiters of what the call just serviced changed.
    /// Called with no lock held.
    #[inline]
    pub(super) fn fsnotify_flush(&self) {
        if self.fsnotify.wake_pending.load(Ordering::Acquire) {
            self.fsnotify_wake();
        }
    }

    #[cold]
    fn fsnotify_wake(&self) {
        self.fsnotify.wake_pending.store(false, Ordering::Release);
        let wakes = std::mem::take(&mut self.fsnotify.lock().wakes);
        if wakes.is_empty() {
            return;
        }
        let mut sh = self.shared.lock().unwrap();
        for k in wakes {
            // (Only a Darwin task's kqueue watches a node this way.)
            #[cfg(feature = "darwin")]
            Self::darwin_wake_watchers(&mut sh, k);
            #[cfg(not(feature = "darwin"))]
            Self::futex_wake_key(&mut sh, k, i64::from(i32::MAX), u32::MAX);
        }
    }

    /// The guest itself just changed these nodes (and entries of these
    /// directories): what the host's inotify says of them up to now is the
    /// guest's own doing, told by the hook that calls this, and is dropped;
    /// the rest of what the host has to say is passed on (see
    /// [`super::inotify::host`]).
    #[cfg(any(target_os = "linux", nixvm_linux))]
    #[inline]
    fn host_settle(&self, own: &[Option<(NodeKey, Option<&str>)>]) {
        if self.fsnotify.host.on() {
            self.fsnotify.host.pump(&self.fsnotify, own);
        }
    }

    /// Only a Linux host says what changes in its directories.
    #[cfg(not(any(target_os = "linux", nixvm_linux)))]
    #[inline]
    #[allow(clippy::unused_self)]
    fn host_settle(&self, _own: &[Option<(NodeKey, Option<&str>)>]) {}

    /// The node descriptor `fd` is open on.
    #[cfg_attr(not(feature = "darwin"), allow(dead_code))]
    pub(super) fn fsnotify_fd_node(&self, cx: &ServiceCtx, fd: i32) -> Option<NodeKey> {
        let (Fd::File { path, .. } | Fd::Dir { path, .. }) = cx.cur.fds.get(fd)? else {
            return None;
        };
        let a = self.vfs_for(cx).stat(&path.get())?;
        self.fsnotify.lock().sizes.insert((a.dev, a.inode), a.size);
        Some((a.dev, a.inode))
    }

    /// The directory `path` is an entry of, and its name there: `None` for
    /// the root of a mount (`IS_ROOT`), whose events its mount point's
    /// directory isn't told.
    fn fsn_dir_of(vfs: &mut MountTable, path: &str) -> Option<(NodeKey, String)> {
        if path == "/" || vfs.is_mount_point(path) {
            return None;
        }
        let name = path.rsplit('/').next()?;
        // The hidden name of a file unlinked while open is nobody's entry.
        if name.starts_with(ORPHAN_PREFIX) {
            return None;
        }
        let parent = parent_of(path);
        let mut dir = vfs.stat(parent)?;
        // The path may reach it through a link.
        if dir.kind == NodeKind::Symlink {
            dir = vfs.follow(parent).and_then(|p| vfs.stat(&p))?;
        }
        Some(((dir.dev, dir.inode), name.to_owned()))
    }

    /// The subject of a file event at `path`, if anything watches it or its
    /// directory.
    fn fsn_subject(&self, vfs: &mut MountTable, path: &str, a: &Attrs) -> Option<Subject> {
        let node = (a.dev, a.inode);
        let name = path.rsplit('/').next().unwrap_or_default();
        let (parent, unlinked) = if name.starts_with(ORPHAN_PREFIX) {
            (self.fsnotify.lock().unlinked.get(&node).cloned(), true)
        } else {
            (Self::fsn_dir_of(vfs, path), false)
        };
        {
            let h = self.fsnotify.lock();
            if !h.watched(node) && !parent.as_ref().is_some_and(|p| h.watched(p.0)) {
                return None;
            }
        }
        Some(Subject {
            node,
            is_dir: a.kind == NodeKind::Dir,
            special: matches!(
                a.kind,
                NodeKind::CharDevice | NodeKind::BlockDevice | NodeKind::Fifo | NodeKind::Socket
            ),
            size: a.size,
            parent,
            unlinked,
        })
    }

    /// Something happened to the file or directory at `path` (see
    /// [`FsNotify::file_event`]).
    #[cold]
    fn fsn_file_slow(
        &self,
        vfs: &mut MountTable,
        path: &str,
        mask: u32,
        has_path: bool,
        note: u32,
    ) {
        let Some(a) = vfs.stat(path) else {
            return;
        };
        if let Some(s) = self.fsn_subject(vfs, path, &a) {
            self.host_settle(&[Some((s.node, None)), named(s.parent.as_ref())]);
            self.fsnotify.file_event(&s, mask, has_path, note);
        }
    }

    #[inline]
    fn fsn_file(&self, vfs: &mut MountTable, path: &str, mask: u32, has_path: bool, note: u32) {
        if self.fsnotify.active() {
            self.fsn_file_slow(vfs, path, mask, has_path, note);
        }
    }

    /// `path` was opened (`fsnotify_open`).
    #[inline]
    pub(super) fn fsn_open(&self, vfs: &mut MountTable, path: &str) {
        self.fsn_file(vfs, path, inm::OPEN, true, 0);
    }

    /// The file at `path` was read through a descriptor, or the directory
    /// listed (`fsnotify_access`).
    #[inline]
    pub(super) fn fsn_access(&self, vfs: &mut MountTable, path: &str) {
        self.fsn_file(vfs, path, inm::ACCESS, true, 0);
    }

    /// The file at `path` was written through a descriptor
    /// (`fsnotify_modify`).
    #[inline]
    pub(super) fn fsn_modify(&self, vfs: &mut MountTable, path: &str) {
        self.fsn_file(vfs, path, inm::MODIFY, true, ev::WRITE);
    }

    /// [`Self::fsn_access`] of what descriptor `fd` is open on: it was read
    /// from, or the directory listed.
    #[inline]
    pub(super) fn fsn_access_fd(&self, vfs: &mut MountTable, cx: &ServiceCtx, fd: u64) {
        if self.fsnotify.active()
            && let Some(Fd::File { path, .. } | Fd::Dir { path, .. }) = cx.cur.fds.get(fd as i32)
        {
            self.fsn_file_slow(vfs, &path.get(), inm::ACCESS, true, 0);
        }
    }

    /// [`Self::fsn_modify`] of the file descriptor `fd` is open on: it was
    /// written to.
    #[inline]
    pub(super) fn fsn_modify_fd(&self, vfs: &mut MountTable, cx: &ServiceCtx, fd: u64) {
        if self.fsnotify.active()
            && let Some(Fd::File { path, .. }) = cx.cur.fds.get(fd as i32)
        {
            self.fsn_file_slow(vfs, &path.get(), inm::MODIFY, true, ev::WRITE);
        }
    }

    /// The kernel itself wrote the file at `path` — a shared mapping's
    /// pages going back to it — which Linux tells no watcher of: what the
    /// host's inotify says of that write isn't passed on either.
    #[inline]
    pub(super) fn fsn_quiet(&self, vfs: &mut MountTable, path: &str) {
        if self.fsnotify.active() && self.host_watches() {
            self.fsn_quiet_slow(vfs, path);
        }
    }

    #[cold]
    fn fsn_quiet_slow(&self, vfs: &mut MountTable, path: &str) {
        if let Some(a) = vfs.stat(path)
            && let Some(s) = self.fsn_subject(vfs, path, &a)
        {
            self.host_settle(&[Some((s.node, None)), named(s.parent.as_ref())]);
        }
    }

    /// Bytes went from the file descriptor `from` is open on to the one
    /// `to` is (`sendfile`, `copy_file_range`): one was read, the other
    /// written.
    #[inline]
    pub(super) fn fsn_copied(&self, vfs: &mut MountTable, cx: &ServiceCtx, from: u64, to: u64) {
        if self.fsnotify.active() {
            self.fsn_copied_slow(vfs, cx, from, to);
        }
    }

    #[cold]
    fn fsn_copied_slow(&self, vfs: &mut MountTable, cx: &ServiceCtx, from: u64, to: u64) {
        let mut subject = |fd: u64| {
            let Some(Fd::File { path, .. }) = cx.cur.fds.get(fd as i32) else {
                return None;
            };
            let a = vfs.stat(&path.get())?;
            self.fsn_subject(vfs, &path.get(), &a)
        };
        let (from, to) = (subject(from), subject(to));
        // (Both at once: what the host says of either is this call's.)
        self.host_settle(&[
            from.as_ref().map(|s| (s.node, None)),
            from.as_ref().and_then(|s| named(s.parent.as_ref())),
            to.as_ref().map(|s| (s.node, None)),
            to.as_ref().and_then(|s| named(s.parent.as_ref())),
        ]);
        if let Some(s) = &from {
            self.fsnotify.file_event(s, inm::ACCESS, true, 0);
        }
        if let Some(s) = &to {
            self.fsnotify.file_event(s, inm::MODIFY, true, ev::WRITE);
        }
    }

    /// The file at `path` was given a size (`fsnotify_change` with
    /// `ATTR_SIZE`).
    #[inline]
    pub(super) fn fsn_truncate(&self, vfs: &mut MountTable, path: &str) {
        self.fsn_file(vfs, path, inm::MODIFY, false, ev::WRITE | ev::ATTRIB);
    }

    /// The mode, owner or extended attributes of the node at `path` changed
    /// (`fsnotify_change`, `fsnotify_xattr`).
    #[inline]
    pub(super) fn fsn_attrib(&self, vfs: &mut MountTable, path: &str) {
        self.fsn_file(vfs, path, inm::ATTRIB, false, ev::ATTRIB);
    }

    /// The times of the node at `path` were set (`fsnotify_change`): both is
    /// an attribute change, the access time alone an access, the
    /// modification time alone a modification.
    #[inline]
    pub(super) fn fsn_times(&self, vfs: &mut MountTable, path: &str, atime: bool, mtime: bool) {
        let mask = match (atime, mtime) {
            (true, true) => inm::ATTRIB,
            (true, false) => inm::ACCESS,
            (false, true) => inm::MODIFY,
            (false, false) => return,
        };
        self.fsn_file(vfs, path, mask, false, ev::ATTRIB);
    }

    /// Descriptor `fd` is being closed, the caller's reference to it the
    /// one about to go: if it is the last of its open file description, the
    /// file was closed (`fsnotify_close`, from `__fput`). An `O_PATH`
    /// descriptor opened nothing.
    #[inline]
    pub(super) fn fsn_fd_closed(&self, vfs: &mut MountTable, fd: &Fd) {
        if !self.fsnotify.active() {
            return;
        }
        match fd {
            Fd::File {
                path,
                offset,
                readable,
                writable,
            } if (*readable || *writable) && offset.refs() == 1 => {
                let mask = if *writable {
                    inm::CLOSE_WRITE
                } else {
                    inm::CLOSE_NOWRITE
                };
                self.fsn_file_slow(vfs, &path.get(), mask, true, 0);
            }
            Fd::Dir {
                path,
                open: Some(open),
                ..
            } if Arc::strong_count(open) == 1 => {
                self.fsn_file_slow(vfs, &path.get(), inm::CLOSE_NOWRITE, true, 0);
            }
            _ => {}
        }
    }

    /// [`Self::fsn_fd_closed`] for a caller that doesn't hold the mount
    /// table (it holds at most `sh`, which sorts before it).
    #[inline]
    pub(super) fn fsn_fd_closed_unlocked(&self, cx: &ServiceCtx, fd: &Fd) {
        if self.fsnotify.active() && matches!(fd, Fd::File { .. } | Fd::Dir { .. }) {
            let mut vfs = self.vfs_for(cx);
            self.fsn_fd_closed(&mut vfs, fd);
        }
    }

    /// A name was made at `path`: `IN_CREATE` in its directory
    /// (`fsnotify_create`, `fsnotify_mkdir`).
    #[inline]
    pub(super) fn fsn_created(&self, vfs: &mut MountTable, path: &str) {
        if self.fsnotify.active() {
            self.fsn_created_slow(vfs, path);
        }
    }

    #[cold]
    fn fsn_created_slow(&self, vfs: &mut MountTable, path: &str) {
        let Some(dir) = Self::fsn_dir_of(vfs, path) else {
            return;
        };
        let is_dir = vfs.stat(path).is_some_and(|a| a.kind == NodeKind::Dir);
        self.host_settle(&[named(Some(&dir))]);
        let (isdir, link) = if is_dir {
            (inm::ISDIR, ev::LINK)
        } else {
            (0, 0)
        };
        self.fsnotify
            .name_event(&dir, inm::CREATE | isdir, 0, ev::WRITE | link);
    }

    /// `new` is a new link to the file `old` names (`fsnotify_link`): the
    /// file's link count changed, and its directory has a new entry.
    #[inline]
    pub(super) fn fsn_linked(&self, vfs: &mut MountTable, old: &str, new: &str) {
        if self.fsnotify.active() {
            self.fsn_linked_slow(vfs, old, new);
        }
    }

    #[cold]
    fn fsn_linked_slow(&self, vfs: &mut MountTable, old: &str, new: &str) {
        let node = vfs.stat(old).map(|a| (a.dev, a.inode));
        let old_dir = Self::fsn_dir_of(vfs, old);
        let new_dir = Self::fsn_dir_of(vfs, new);
        // (All at once: what the host says of any of them is this call's.)
        self.host_settle(&[
            node.map(|n| (n, None)),
            named(old_dir.as_ref()),
            named(new_dir.as_ref()),
        ]);
        if let Some(node) = node {
            // A file with no name that just got one has it from now on.
            self.fsnotify.lock().unlinked.remove(&node);
            self.fsnotify
                .inode_event(node, false, inm::ATTRIB, ev::LINK | ev::ATTRIB);
        }
        if let Some(dir) = new_dir {
            self.fsnotify.name_event(&dir, inm::CREATE, 0, ev::WRITE);
        }
    }

    /// The name `path` is about to be removed (`unlink`, `rmdir`): what a
    /// watcher is told once it is ([`Self::fsn_removed`]).
    #[inline]
    pub(super) fn fsn_removing(&self, vfs: &mut MountTable, path: &str) -> Option<Gone> {
        if !self.fsnotify.active() {
            return None;
        }
        self.fsn_removing_slow(vfs, path)
    }

    /// [`Self::fsn_removing`] of an orphan nothing has open any more.
    #[inline]
    pub(super) fn fsn_orphan_going(&self, vfs: &mut MountTable, file: &OpenPath) -> Option<Gone> {
        if !self.fsnotify.active() {
            return None;
        }
        let a = vfs.stat_open(file)?;
        Some(Gone {
            node: (a.dev, a.inode),
            is_dir: false,
            last: a.nlink <= 1,
            parent: None,
            orphan: true,
        })
    }

    #[cold]
    fn fsn_removing_slow(&self, vfs: &mut MountTable, path: &str) -> Option<Gone> {
        let a = vfs.stat(path)?;
        let node = (a.dev, a.inode);
        let is_dir = a.kind == NodeKind::Dir;
        // (The hidden names of a file unlinked while open aren't links to
        // Linux, which sees its last link go.)
        let hidden = if is_dir { 0 } else { self.hidden_links(node) };
        Some(Gone {
            node,
            is_dir,
            last: a.nlink <= 1 + hidden,
            parent: Self::fsn_dir_of(vfs, path),
            orphan: false,
        })
    }

    /// `kept`, or [`Kept::Elsewhere`] for a file nothing had open by the name
    /// that went but which lives on under a hidden one.
    fn kept_elsewhere(&self, node: NodeKey, kept: Kept) -> Kept {
        if kept == Kept::No && self.hidden_links(node) > 0 {
            Kept::Elsewhere
        } else {
            kept
        }
    }

    /// The name [`Self::fsn_removing`] looked at is gone. `kept`: whether
    /// the file lives on under a hidden name for the descriptors that have
    /// it open. As `vfs_unlink` and `vfs_rmdir` tell it: the link count
    /// (`IN_ATTRIB`), the inode's end (`IN_DELETE_SELF`, `IN_IGNORED`) if
    /// this was its last link and nothing was opened by this name, then the
    /// directory's `IN_DELETE`.
    pub(super) fn fsn_removed(&self, gone: Option<Gone>, kept: Kept) {
        let Some(g) = gone else {
            return;
        };
        let kept = self.kept_elsewhere(g.node, kept);
        self.host_settle(&[Some((g.node, None)), named(g.parent.as_ref())]);
        if !g.is_dir && !g.orphan {
            self.fsnotify
                .inode_event(g.node, false, inm::ATTRIB, ev::DELETE);
        }
        if g.is_dir {
            self.fsnotify.inode_event(g.node, true, 0, ev::DELETE);
        }
        if kept == Kept::ByName {
            if let Some(p) = &g.parent {
                self.fsnotify.lock().unlinked(g.node, p);
            }
        } else if g.is_dir || g.last {
            self.fsnotify
                .inode_removed(g.node, g.is_dir, kept == Kept::No);
        } else if g.orphan {
            let mut h = self.fsnotify.lock();
            let node = h.now(g.node);
            h.unlinked.remove(&node);
        }
        if let Some(dir) = &g.parent {
            let (isdir, link) = if g.is_dir {
                (inm::ISDIR, ev::LINK)
            } else {
                (0, 0)
            };
            self.fsnotify
                .name_event(dir, inm::DELETE | isdir, 0, ev::WRITE | link);
        }
    }

    /// `from` is about to be renamed to `to`: what a watcher is told once
    /// it is ([`Self::fsn_renamed`]). `None` too when both name one file
    /// (the rename does nothing, and says nothing).
    #[inline]
    pub(super) fn fsn_renaming(
        &self,
        vfs: &mut MountTable,
        from: &str,
        to: &str,
    ) -> Option<Moving> {
        if !self.fsnotify.active() {
            return None;
        }
        self.fsn_renaming_slow(vfs, from, to)
    }

    #[cold]
    fn fsn_renaming_slow(&self, vfs: &mut MountTable, from: &str, to: &str) -> Option<Moving> {
        let a = vfs.stat(from)?;
        let node = (a.dev, a.inode);
        let target = vfs.stat(to);
        if target.as_ref().is_some_and(|t| (t.dev, t.inode) == node) {
            return None;
        }
        // (A replaced file's hidden names, if it was unlinked while open,
        // aren't links to Linux.)
        let target = target.map(|t| {
            let key = (t.dev, t.inode);
            let last =
                t.nlink <= 1 || (t.kind != NodeKind::Dir && t.nlink <= 1 + self.hidden_links(key));
            (key, t.kind == NodeKind::Dir, last)
        });
        let (mnt_ns, root) = vfs.entered();
        Some(Moving {
            node,
            is_dir: a.kind == NodeKind::Dir,
            from: Self::fsn_dir_of(vfs, from),
            to: Self::fsn_dir_of(vfs, to),
            target,
            paths: WatchPath {
                path: from.to_owned(),
                mnt_ns,
                root,
            },
            new_path: to.to_owned(),
        })
    }

    /// The rename [`Self::fsn_renaming`] looked at is done (`fsnotify_move`):
    /// `IN_MOVED_FROM` and `IN_MOVED_TO` with one cookie, the replaced
    /// file's link count, `IN_MOVE_SELF`, and the replaced file's end unless
    /// it is `kept` by descriptors opened by that name. `exchanged`: the
    /// two names swapped
    /// (`RENAME_EXCHANGE`), which is two moves.
    pub(super) fn fsn_renamed(&self, moving: Option<Moving>, kept: Kept, exchanged: bool) {
        let Some(m) = moving else {
            return;
        };
        self.host_settle(&[
            Some((m.node, None)),
            named(m.from.as_ref()),
            named(m.to.as_ref()),
            m.target.map(|t| (t.0, None)),
        ]);
        let n = &self.fsnotify;
        let across = m.from.as_ref().map(|d| d.0) != m.to.as_ref().map(|d| d.0);
        let moved = |node: NodeKey,
                     is_dir: bool,
                     from: &Option<(NodeKey, String)>,
                     to: &Option<(NodeKey, String)>| {
            let cookie = n.next_cookie();
            let isdir = if is_dir { inm::ISDIR } else { 0 };
            let link = if is_dir && across { ev::LINK } else { 0 };
            if let Some(d) = from {
                n.name_event(d, inm::MOVED_FROM | isdir, cookie, ev::WRITE | link);
            }
            if let Some(d) = to {
                let note = if across { ev::WRITE | link } else { 0 };
                n.name_event(d, inm::MOVED_TO | isdir, cookie, note);
            }
            (node, is_dir)
        };
        let (node, is_dir) = moved(m.node, m.is_dir, &m.from, &m.to);
        if exchanged {
            n.inode_event(node, is_dir, inm::MOVE_SELF, ev::RENAME);
            if let Some((target, target_dir, _)) = m.target {
                let (node, is_dir) = moved(target, target_dir, &m.to, &m.from);
                n.inode_event(node, is_dir, inm::MOVE_SELF, ev::RENAME);
            }
            return;
        }
        if let Some((target, target_dir, _)) = m.target {
            n.inode_event(target, target_dir, inm::ATTRIB, ev::DELETE);
        }
        n.inode_event(node, is_dir, inm::MOVE_SELF, ev::RENAME);
        if let Some((target, target_dir, last)) = m.target {
            let kept = self.kept_elsewhere(target, kept);
            if kept == Kept::ByName {
                if let Some(p) = &m.to {
                    n.lock().unlinked(target, p);
                }
            } else if target_dir || last {
                n.inode_removed(target, target_dir, kept == Kept::No);
            }
        }
        n.paths_renamed(m.node, m.is_dir, &m.paths, &m.new_path);
    }

    /// The filesystem mounted at `point` is about to be unmounted: its
    /// device, to tell its watchers once it is ([`Self::fsn_unmounted`]).
    #[inline]
    pub(super) fn fsn_unmounting(&self, vfs: &mut MountTable, point: &str) -> Option<u64> {
        if !self.fsnotify.active() {
            return None;
        }
        vfs.stat(point).map(|a| a.dev)
    }

    /// The unmount [`Self::fsn_unmounting`] looked at is done: if that was
    /// the filesystem's last mount, its watches hear `IN_UNMOUNT` and end.
    pub(super) fn fsn_unmounted(&self, vfs: &mut MountTable, dev: Option<u64>) {
        if let Some(dev) = dev
            && !vfs.dev_mounted(dev)
        {
            self.fsnotify.unmounted(dev);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(n: u64, name: &str) -> (NodeKey, String) {
        ((1, n), name.to_owned())
    }

    #[test]
    fn watches_see_what_is_posted_to_their_node() {
        let n = FsNotify::default();
        assert!(!n.active());
        let w = n.watch((1, 2));
        let other = n.watch((1, 3));
        w.wake_too(FutexKey::Shared(7));
        assert!(n.active());
        n.inode_event((1, 2), false, 0, ev::WRITE | ev::EXTEND);
        assert_eq!(n.lock().wakes, [FutexKey::Shared(7)]);
        assert_eq!(w.pending(ev::WRITE), ev::WRITE);
        assert_eq!(w.take(ev::WRITE | ev::DELETE), ev::WRITE);
        assert_eq!(w.take(ev::WRITE), 0);
        assert_eq!(w.pending(!0), ev::EXTEND, "events not asked for stay");
        assert_eq!(other.pending(!0), 0);
        drop((w, other));
        assert!(!n.active(), "dropping the watches switches off tracking");
        n.inode_event((1, 2), false, 0, ev::DELETE);
        assert!(!n.active(), "nothing watches any more");
    }

    #[test]
    fn a_kqueue_watch_hears_of_growth_only_when_the_file_grew() {
        let n = FsNotify::default();
        n.lock().sizes.insert((1, 2), 10);
        let w = n.watch((1, 2));
        let file = |size| Subject {
            node: (1, 2),
            is_dir: false,
            special: false,
            size,
            parent: None,
            unlinked: false,
        };
        n.file_event(&file(10), inm::MODIFY, true, ev::WRITE);
        assert_eq!(w.take(!0), ev::WRITE);
        n.file_event(&file(12), inm::MODIFY, true, ev::WRITE);
        assert_eq!(w.take(!0), ev::WRITE | ev::EXTEND);
        n.file_event(&file(3), inm::MODIFY, false, ev::WRITE | ev::ATTRIB);
        assert_eq!(w.take(!0), ev::WRITE | ev::ATTRIB);
    }

    fn events(n: &FsNotify, id: u64) -> Vec<(i32, u32, Option<String>)> {
        let mut h = n.lock();
        let g = h.groups.get_mut(&id).unwrap();
        std::iter::from_fn(|| g.pop())
            .map(|e| (e.wd, e.mask, e.name.map(String::from)))
            .collect()
    }

    /// An instance's watches and queued events are charged to the VM's
    /// kernel memory: past it a watch is `ENOSPC` and an event the overflow,
    /// and what's read or closed is given back.
    #[test]
    fn inotify_events_and_watches_are_charged_to_kernel_memory() {
        let q = crate::limits::Quota::new(u64::MAX);
        let n = FsNotify::new(&q);
        let id = n.new_group(1000).unwrap();
        let at = WatchPath {
            path: "/d".into(),
            ..WatchPath::default()
        };
        let add = |node| n.add_watch(id, (1, node), true, inm::ALL_EVENTS, at.clone());
        assert_eq!(add(10), Ok(1));
        let watch = q.used();
        assert_eq!(watch, at.cost());
        let one = Event {
            wd: 1,
            mask: inm::CREATE,
            cookie: 0,
            name: Some("a".into()),
        }
        .cost();
        // Room for one event more: the second is the overflow.
        q.set_limit(watch + one);
        assert_eq!(add(11), Err(WatchError::NoSpace));
        n.name_event(&dir(10, "a"), inm::CREATE, 0, 0);
        n.name_event(&dir(10, "b"), inm::CREATE, 0, 0);
        assert_eq!(q.used(), watch + one);
        assert_eq!(
            events(&n, id),
            [
                (1, inm::CREATE, Some("a".into())),
                (-1, inm::Q_OVERFLOW, None)
            ]
        );
        assert_eq!(q.used(), watch);
        n.name_event(&dir(10, "c"), inm::CREATE, 0, 0);
        assert_eq!(q.used(), watch + one);
        n.close_group(id);
        assert_eq!(q.used(), 0);
    }

    #[test]
    fn inotify_watches_number_merge_overflow_and_end_as_linux_does() {
        let n = FsNotify::default();
        n.max_queued_events.store(3, Ordering::Relaxed);
        let id = n.new_group(1000).unwrap();
        let add = |node, arg| n.add_watch(id, (1, node), false, arg, WatchPath::default());
        assert_eq!(add(10, inm::ALL_EVENTS), Ok(1));
        assert_eq!(add(11, inm::MODIFY), Ok(2));
        assert_eq!(add(10, inm::MODIFY), Ok(1), "the same node, the same watch");
        assert_eq!(
            add(10, inm::MODIFY | inm::MASK_CREATE),
            Err(WatchError::Exists)
        );
        assert!(n.rm_watch(id, 2));
        assert!(!n.rm_watch(id, 2));
        assert_eq!(add(11, inm::MODIFY), Ok(3), "descriptors aren't reused");
        assert_eq!(events(&n, id), [(2, inm::IGNORED, None)]);

        // The replaced mask asks for modifications only.
        n.inode_event((1, 10), false, inm::ATTRIB, 0);
        n.name_event(&dir(10, "a"), inm::CREATE, 0, 0);
        assert_eq!(events(&n, id), []);
        assert_eq!(add(10, inm::CREATE | inm::MASK_ADD), Ok(1));
        // Twice the same event is one; a third after another isn't.
        n.name_event(&dir(10, "a"), inm::CREATE, 0, 0);
        n.name_event(&dir(10, "a"), inm::CREATE, 0, 0);
        n.name_event(&dir(10, "b"), inm::CREATE, 0, 0);
        n.name_event(&dir(10, "a"), inm::CREATE, 0, 0);
        // The queue holds three: the next is the overflow, once.
        n.name_event(&dir(10, "c"), inm::CREATE, 0, 0);
        n.name_event(&dir(10, "d"), inm::CREATE, 0, 0);
        assert_eq!(
            events(&n, id),
            [
                (1, inm::CREATE, Some("a".into())),
                (1, inm::CREATE, Some("b".into())),
                (1, inm::CREATE, Some("a".into())),
                (-1, inm::Q_OVERFLOW, None),
            ]
        );

        // A one-shot watch ends with its first event; a deleted inode's
        // watches end with it.
        assert_eq!(add(12, inm::MODIFY | inm::ONESHOT), Ok(4));
        n.inode_event((1, 12), false, inm::MODIFY, 0);
        n.inode_event((1, 12), false, inm::MODIFY, 0);
        n.inode_removed((1, 11), false, true);
        assert_eq!(
            events(&n, id),
            [
                (4, inm::MODIFY, None),
                (4, inm::IGNORED, None),
                (3, inm::IGNORED, None),
            ]
        );
        assert!(n.active());
        n.close_group(id);
        assert!(!n.active(), "closing the instance ends its watches");
    }

    #[test]
    fn users_have_their_own_instances_and_watches() {
        let n = FsNotify::default();
        n.max_user_instances.store(1, Ordering::Relaxed);
        n.max_user_watches.store(1, Ordering::Relaxed);
        let a = n.new_group(1).unwrap();
        assert_eq!(n.new_group(1), None);
        let b = n.new_group(2).unwrap();
        let add = |id, node| n.add_watch(id, (1, node), false, inm::MODIFY, WatchPath::default());
        assert_eq!(add(a, 5), Ok(1));
        assert_eq!(add(a, 6), Err(WatchError::NoSpace));
        assert_eq!(add(b, 5), Ok(1));
        n.close_group(a);
        let a = n.new_group(1).unwrap();
        assert_eq!(add(a, 6), Ok(1), "closing gave the user's watches back");
    }

    #[test]
    fn a_file_event_goes_to_its_directory_by_name_and_follows_a_copy_up() {
        let n = FsNotify::default();
        let id = n.new_group(0).unwrap();
        let add = |node, arg| n.add_watch(id, (1, node), node == 20, arg, WatchPath::default());
        assert_eq!(add(20, inm::ALL_EVENTS | inm::EXCL_UNLINK), Ok(1));
        assert_eq!(add(21, inm::ALL_EVENTS), Ok(2));
        let file = |node, unlinked| Subject {
            node: (1, node),
            is_dir: false,
            special: false,
            size: 0,
            parent: Some(dir(20, "f")),
            unlinked,
        };
        n.file_event(&file(21, false), inm::MODIFY, true, 0);
        // An overlay copied both up.
        n.node_moved(1, 20, 120);
        n.node_moved(1, 21, 121);
        n.file_event(&file(21, false), inm::MODIFY, true, 0);
        let mut moved = file(121, true);
        moved.parent = Some(dir(120, "f"));
        n.file_event(&moved, inm::OPEN, true, 0);
        n.file_event(&moved, inm::ATTRIB, false, 0);
        assert_eq!(
            events(&n, id),
            [
                (1, inm::MODIFY, Some("f".into())),
                (2, inm::MODIFY, None),
                // By the numbers they had when the call looked them up.
                (1, inm::MODIFY, Some("f".into())),
                (2, inm::MODIFY, None),
                // Unlinked: the directory's `IN_EXCL_UNLINK` watch hears
                // nothing of what goes through its descriptors.
                (2, inm::OPEN, None),
                (1, inm::ATTRIB, Some("f".into())),
                (2, inm::ATTRIB, None),
            ]
        );
        n.unmounted(1);
        let mut ended = events(&n, id);
        ended.sort();
        assert_eq!(
            ended,
            [
                (1, inm::IGNORED, None),
                // (As `fsnotify_inode` says it of a directory.)
                (1, inm::UNMOUNT | inm::ISDIR, None),
                (2, inm::UNMOUNT, None),
                (2, inm::IGNORED, None),
            ]
        );
        assert!(!n.active());
    }
}
