//! inotify (`fs/notify/inotify/` in Linux): `inotify_init1`,
//! `inotify_add_watch`, `inotify_rm_watch` and the descriptor they work on.
//!
//! An instance is a queue of events and a set of watches, each on a node (a
//! device and inode number) and numbered by a watch descriptor. The watches
//! and queues of every instance live in the notification core
//! ([`super::fsnotify`]), which the kernel's file calls post events to; the
//! descriptor ([`Inotify`]) is a reference to its instance, shared by `dup`,
//! `fork` and `SCM_RIGHTS` like any open file description, and its last
//! close ends the watches.
//!
//! What the guest does to files is told as Linux tells it. What changes
//! from outside the VM in a host directory the guest has mounted is told
//! too on a Linux host, through the host's own inotify ([`host`]); other
//! hosts (and the browser) tell of the guest's own changes only.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::fsnotify::{FsNotify, Group, WatchError, WatchPath, inm};
use super::{AT_FDCWD, Fd, Kernel, ServiceCtx, err, read_path};
use crate::abi::errno::Errno;
use crate::fs::{MountTable, NodeKind};
use crate::vcpu::GuestMemory;

/// `O_NONBLOCK` and `O_CLOEXEC`, which `IN_NONBLOCK` and `IN_CLOEXEC` are.
const O_NONBLOCK: u64 = 0o4000;
const O_CLOEXEC: u64 = 0o2_000_000;

/// `FIONREAD`, and `INOTIFY_IOC_SETNEXTWD` (`_IOW('I', 0, __s32)`).
const FIONREAD: u32 = 0x541B;
const INOTIFY_IOC_SETNEXTWD: u32 = 0x4004_4900;

/// An inotify descriptor's open file description: its instance in the
/// notification core, and its `O_NONBLOCK`.
pub struct Inotify {
    hub: Arc<FsNotify>,
    id: u64,
    nonblock: AtomicBool,
}

impl std::fmt::Debug for Inotify {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Inotify({})", self.id)
    }
}

impl Drop for Inotify {
    fn drop(&mut self) {
        self.hub.close_group(self.id);
    }
}

impl Inotify {
    /// Which instance this is: the same for every descriptor sharing it.
    pub(super) fn id(&self) -> u64 {
        self.id
    }

    pub(super) fn nonblock(&self) -> bool {
        self.nonblock.load(Ordering::Relaxed)
    }

    pub(super) fn set_nonblock(&self, on: bool) {
        self.nonblock.store(on, Ordering::Relaxed);
    }

    /// Look at (or change) the instance.
    pub(super) fn with<T>(&self, f: impl FnOnce(&mut Group) -> T) -> Option<T> {
        self.hub.lock().groups.get_mut(&self.id).map(f)
    }

    /// Whether a read would return events (`inotify_poll`).
    pub(super) fn readable(&self) -> bool {
        self.pump();
        self.with(|g| !g.queue.is_empty()).unwrap_or(false)
    }

    /// How many events were ever queued: what an edge-triggered poller
    /// compares.
    pub(super) fn level(&self) -> u64 {
        self.with(|g| g.queued).unwrap_or(0)
    }

    /// The bytes a read of everything queued would return (`FIONREAD`).
    fn queued_bytes(&self) -> usize {
        self.pump();
        self.with(|g| g.queue.iter().map(super::fsnotify::Event::len).sum())
            .unwrap_or(0)
    }

    /// Pass on what the host has to say first.
    #[allow(clippy::unused_self)]
    fn pump(&self) {
        #[cfg(any(target_os = "linux", nixvm_linux))]
        if self.hub.host.on() {
            self.hub.host.pump(&self.hub, &[]);
        }
    }

    /// The events a read into `count` bytes returns, as the bytes it
    /// returns (`inotify_read`): as many whole events as fit; `EINVAL` if
    /// not even the first does; nothing if none is queued.
    fn take(&self, count: usize) -> Result<Vec<u8>, Errno> {
        self.pump();
        let mut h = self.hub.lock();
        let Some(g) = h.groups.get_mut(&self.id) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        while let Some(next) = g.queue.front() {
            if next.len() > count - out.len() {
                if out.is_empty() {
                    return Err(Errno::EINVAL);
                }
                break;
            }
            let e = g.pop().expect("the event just looked at");
            let pad = e.name_len();
            out.extend_from_slice(&e.wd.to_le_bytes());
            out.extend_from_slice(&e.mask.to_le_bytes());
            out.extend_from_slice(&e.cookie.to_le_bytes());
            out.extend_from_slice(&(pad as u32).to_le_bytes());
            if let Some(name) = &e.name {
                let end = out.len() + pad;
                out.extend_from_slice(name.as_bytes());
                out.resize(end, 0);
            }
        }
        Ok(out)
    }

    /// `/proc/<pid>/fdinfo/<fd>`'s lines for the instance
    /// (`inotify_fdinfo`): one per watch, the node's device as the kernel
    /// numbers it (`MKDEV`) and a file handle of its inode number.
    pub(super) fn fdinfo(&self) -> String {
        use std::fmt::Write as _;
        self.with(|g| {
            let mut out = String::new();
            for (wd, w) in &g.watches {
                let (dev, ino) = w.node;
                let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
                let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
                let mask = w.mask
                    | if w.excl_unlink { inm::EXCL_UNLINK } else { 0 }
                    | if w.oneshot { inm::ONESHOT } else { 0 };
                let handle: String = (ino as u32).to_le_bytes().iter().chain(&[0u8; 4]).fold(
                    String::new(),
                    |mut s, b| {
                        let _ = write!(s, "{b:02x}");
                        s
                    },
                );
                let _ = writeln!(
                    out,
                    "inotify wd:{wd:x} ino:{ino:x} sdev:{:x} mask:{mask:x} ignored_mask:0 \
                     fhandle-bytes:8 fhandle-type:1 f_handle:{handle}",
                    (major << 20) | minor,
                );
            }
            out
        })
        .unwrap_or_default()
    }
}

impl Kernel {
    /// `inotify_init1(flags)`: a new instance, counted against the caller's
    /// user (`EMFILE` past `max_user_instances`).
    pub(super) fn sys_inotify_init1(&self, cx: &mut ServiceCtx, flags: u64) -> i64 {
        if flags & !(O_CLOEXEC | O_NONBLOCK) != 0 {
            return err(Errno::EINVAL);
        }
        let uid = self.inotify_user(cx);
        let Some(file) = self.new_inotify(uid, flags & O_NONBLOCK != 0) else {
            return err(Errno::EMFILE);
        };
        let fd = cx.cur.fds.alloc(Fd::Inotify(file));
        cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
        i64::from(fd)
    }

    /// A new instance of user `uid`: `None` past the user's instances.
    pub(super) fn new_inotify(&self, uid: u32, nonblock: bool) -> Option<Arc<Inotify>> {
        let id = self.fsnotify.new_group(uid)?;
        Some(Arc::new(Inotify {
            hub: Arc::clone(&self.fsnotify),
            id,
            nonblock: AtomicBool::new(nonblock),
        }))
    }

    /// The user a task's instances and their watches count against, where
    /// `/proc/sys/fs/inotify/`'s limits are: in the VM's own user namespace
    /// the task's effective uid, in another the user who made it (or made
    /// the one it is in, and so on up), as `inc_ucount` charges every
    /// level. (The levels below have limits of their own on Linux,
    /// `/proc/sys/user/max_inotify_*` of each namespace, unlimited unless
    /// set: those aren't kept here.)
    fn inotify_user(&self, cx: &ServiceCtx) -> u32 {
        let users = self.users.lock().unwrap();
        let (mut ns, mut uid) = (cx.cur.ns.user, cx.cur.creds.euid);
        while let Some((parent, owner)) = users.parent_and_owner(ns) {
            (ns, uid) = (parent, owner);
        }
        uid
    }

    /// An instance a snapshot recorded, of user `uid`: there again whatever
    /// the user's limit is now.
    pub(super) fn restored_inotify(&self, uid: u32, nonblock: bool) -> Arc<Inotify> {
        Arc::new(Inotify {
            hub: Arc::clone(&self.fsnotify),
            id: self.fsnotify.restored_group(uid),
            nonblock: AtomicBool::new(nonblock),
        })
    }

    /// `inotify_add_watch(fd, path, mask)`: watch the node `path` names
    /// (its last link followed unless `IN_DONT_FOLLOW`), or change the watch
    /// the instance already has on that node. Read permission on the node is
    /// checked before this (`perm.rs`).
    pub(super) fn sys_inotify_add_watch(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        pathptr: u64,
        mask: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let mask = mask as u32;
        if mask & !inm::ALL_BITS != 0 || mask & inm::ALL_BITS == 0 {
            return err(Errno::EINVAL);
        }
        let Some(file) = cx.cur.fds.get(fd as i32) else {
            return err(Errno::EBADF);
        };
        if mask & inm::MASK_ADD != 0 && mask & inm::MASK_CREATE != 0 {
            return err(Errno::EINVAL);
        }
        let Fd::Inotify(_) = file else {
            // An older snapshot's descriptor took any watch as number 1.
            if self.pollfds.lock().unwrap().is_old_inotify(file) {
                return 1;
            }
            return err(Errno::EINVAL);
        };
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        let at = match self.node_at(vfs, cx, AT_FDCWD, &rel, mask & inm::DONT_FOLLOW == 0) {
            Ok(at) => at,
            Err(e) => return e,
        };
        let (abs, a) = match (at.node, at.fd) {
            (Some(a), _) => (at.path, a),
            // A pipe: watched, though nothing is told of it.
            (None, Some(n)) => match self.fd_attrs(vfs, cx, n) {
                Ok(a) => (at.path, a),
                Err(e) => return e,
            },
            (None, None) => return err(Errno::ENOENT),
        };
        if mask & inm::ONLYDIR != 0 && a.kind != NodeKind::Dir {
            return err(Errno::ENOTDIR);
        }
        if let Err(e) = self.may_access_file(vfs, cx, &abs, &a, super::perm::MAY_READ) {
            return e;
        }
        let wd = self.inotify_watch(cx, fd, &a, mask, abs.clone());
        if wd >= 0 {
            self.host_watch(vfs, &abs, (a.dev, a.inode));
        }
        wd
    }

    /// Watch the node `a`, found at `path`, through inotify descriptor `fd`.
    pub(super) fn inotify_watch(
        &self,
        cx: &ServiceCtx,
        fd: u64,
        a: &crate::fs::Attrs,
        mask: u32,
        path: String,
    ) -> i64 {
        let Some(Fd::Inotify(file)) = cx.cur.fds.get(fd as i32) else {
            return err(Errno::EINVAL);
        };
        let at = WatchPath {
            path,
            mnt_ns: cx.cur.ns.mnt,
            root: cx.cur.root.to_string(),
        };
        let node = (a.dev, a.inode);
        match self
            .fsnotify
            .add_watch(file.id, node, a.kind == NodeKind::Dir, mask, at)
        {
            Ok(wd) => i64::from(wd),
            Err(WatchError::Exists) => err(Errno::EEXIST),
            Err(WatchError::NoSpace) => err(Errno::ENOSPC),
        }
    }

    /// Have the host tell what changes at `abs` from outside the VM, if it
    /// is in a host directory.
    #[cfg(any(target_os = "linux", nixvm_linux))]
    pub(super) fn host_watch(
        &self,
        vfs: &mut MountTable,
        abs: &str,
        node: super::fsnotify::NodeKey,
    ) {
        use std::os::fd::AsRawFd as _;
        if let Some(handle) = vfs.host_handle(abs) {
            self.fsnotify.host.watch(node, handle.as_raw_fd());
        }
    }

    /// Only a Linux host says what changes in its directories.
    #[cfg(not(any(target_os = "linux", nixvm_linux)))]
    #[allow(clippy::unused_self)]
    pub(super) fn host_watch(
        &self,
        _vfs: &mut MountTable,
        _abs: &str,
        _node: super::fsnotify::NodeKey,
    ) {
    }

    /// Whether the guest watches host directories, whose changes arrive
    /// with nothing to wake the scheduler: it has to look again.
    #[cfg_attr(not(any(target_os = "linux", nixvm_linux)), allow(clippy::unused_self))]
    pub(super) fn host_watches(&self) -> bool {
        #[cfg(any(target_os = "linux", nixvm_linux))]
        {
            self.fsnotify.host.on() && self.fsnotify.active()
        }
        #[cfg(not(any(target_os = "linux", nixvm_linux)))]
        {
            false
        }
    }

    /// `/proc/sys/fs/inotify/`'s `max_user_watches`, `max_user_instances`
    /// and `max_queued_events`.
    pub(super) fn inotify_limits(&self) -> [u64; 3] {
        let n = &self.fsnotify;
        [
            n.max_user_watches.load(Ordering::Relaxed),
            n.max_user_instances.load(Ordering::Relaxed),
            n.max_queued_events.load(Ordering::Relaxed),
        ]
    }

    /// A write to one of `/proc/sys/fs/inotify/`'s files (or their
    /// `/proc/sys/user/max_inotify_*` names), `name` saying which: one
    /// number from 0 to `INT_MAX`, as `proc_doulongvec_minmax` reads it, by
    /// the VM's root (`test_perm` asks who the writer is, not what it is
    /// capable of). An instance keeps the queue limit it was made with. A
    /// number past the knob's ceiling (`fsnotify::CEILING_*`: what's
    /// queued and watched is the host's memory) is taken as that ceiling.
    /// Returns the bytes taken.
    pub(super) fn write_inotify_limit(
        &self,
        cx: &ServiceCtx,
        name: &str,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let n = &self.fsnotify;
        let (knob, ceiling) = match name {
            "max_user_watches" | "watches" => {
                (&n.max_user_watches, super::fsnotify::CEILING_USER_WATCHES)
            }
            "max_user_instances" | "instances" => (
                &n.max_user_instances,
                super::fsnotify::CEILING_USER_INSTANCES,
            ),
            "max_queued_events" => (&n.max_queued_events, super::fsnotify::CEILING_QUEUED_EVENTS),
            _ => return err(Errno::ENOENT),
        };
        // The files are root's, the VM's own: another user namespace's root
        // is nobody to them.
        let root = self.users.lock().unwrap().kernel_id(
            cx.cur.ns.user,
            super::userns::IdKind::Uid,
            cx.cur.creds.euid,
        ) == 0;
        if !root {
            return err(Errno::EPERM);
        }
        let Ok(bytes) = mem.read_vec(buf, count.min(4096) as usize) else {
            return err(Errno::EFAULT);
        };
        match super::mem_syscalls::parse_sysctl_ulong(&bytes) {
            Some((v, taken)) if i32::try_from(v).is_ok() => {
                knob.store(v.min(ceiling), Ordering::Relaxed);
                taken as i64
            }
            _ => err(Errno::EINVAL),
        }
    }

    /// `inotify_rm_watch(fd, wd)`: the watch ends, with an `IN_IGNORED`.
    pub(super) fn sys_inotify_rm_watch(&self, cx: &ServiceCtx, fd: u64, wd: u64) -> i64 {
        match cx.cur.fds.get(fd as i32) {
            None => err(Errno::EBADF),
            Some(Fd::Inotify(file)) if self.fsnotify.rm_watch(file.id, wd as i32) => 0,
            Some(old) if self.pollfds.lock().unwrap().is_old_inotify(old) => 0,
            Some(_) => err(Errno::EINVAL),
        }
    }

    /// `read` (and `readv`: `bufs`) on an inotify descriptor: the queued
    /// events that fit, or wait for one (`EAGAIN` with `O_NONBLOCK`).
    pub(super) fn read_inotify(
        cx: &mut ServiceCtx,
        file: &Inotify,
        bufs: &[(u64, u64)],
        mem: &mut GuestMemory,
    ) -> i64 {
        let count = bufs
            .iter()
            .fold(0u64, |n, b| n.saturating_add(b.1))
            .min(super::MAX_RW_COUNT) as usize;
        match file.take(count) {
            Err(e) => err(e),
            Ok(bytes) if bytes.is_empty() => {
                if file.nonblock() {
                    return err(Errno::EAGAIN);
                }
                cx.block = true;
                0
            }
            Ok(bytes) => {
                let mut rest = bytes.as_slice();
                for &(buf, len) in bufs {
                    let (now, later) = rest.split_at(rest.len().min(len as usize));
                    if mem.write(buf, now).is_err() {
                        return err(Errno::EFAULT);
                    }
                    rest = later;
                }
                bytes.len() as i64
            }
        }
    }

    /// `ioctl` on an inotify descriptor (`inotify_ioctl`); `None` for a
    /// request that isn't its own.
    pub(super) fn inotify_ioctl(
        file: &Inotify,
        req: u32,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> Option<i64> {
        match req {
            FIONREAD => {
                let n = u32::try_from(file.queued_bytes()).unwrap_or(u32::MAX);
                Some(if mem.write(arg, &n.to_le_bytes()).is_ok() {
                    0
                } else {
                    err(Errno::EFAULT)
                })
            }
            // The next watch descriptor to give out (what a checkpoint
            // restorer sets to get the descriptors it saved again).
            INOTIFY_IOC_SETNEXTWD => {
                if !(1..=i32::MAX as u64).contains(&arg) {
                    return Some(err(Errno::EINVAL));
                }
                file.with(|g| g.last_wd = arg as i32 - 1);
                Some(0)
            }
            _ => None,
        }
    }
}

/// Changes made on the host in host directories the guest watches, from the
/// host's own inotify.
///
/// When the guest adds a watch on a node of a host directory, the host is
/// asked to watch the same node (through a descriptor of it, so no path is
/// followed again). Nothing runs in the background: what the host has
/// queued is read when the guest looks at one of its inotify descriptors
/// (a read, a poll) — the scheduler has blocked tasks look again every
/// millisecond while such a watch exists — and passed on to the node's
/// watches as it is.
///
/// The guest's own changes reach the host's queue too. They are told by the
/// kernel's hooks already, exactly as Linux orders them, so each hook first
/// reads the host's queue and drops what it says of the nodes and names the
/// call just changed; what it says of others is passed on. (Something else
/// changing the very same file in the same instant is dropped with it: the
/// guest still hears that the file changed.) Opens, reads and closes
/// without writing aren't asked of the host: the VM's own file access would
/// be all there is to hear.
#[cfg(any(target_os = "linux", nixvm_linux))]
pub(crate) mod host {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    use oscall::fs::linux::inotify::{self, Events};

    use crate::kernel::fs_ext::EXCHANGE_SUFFIX;
    use crate::kernel::fsnotify::{FsNotify, NodeKey, inm};
    use crate::kernel::orphan::ORPHAN_PREFIX;

    /// What the host is asked about (changes, not accesses), as the host's
    /// inotify names it and as the guest's does.
    const CHANGES: [(Events, u32); 9] = [
        (Events::MODIFY, inm::MODIFY),
        (Events::ATTRIB, inm::ATTRIB),
        (Events::CLOSE_WRITE, inm::CLOSE_WRITE),
        (Events::MOVED_FROM, inm::MOVED_FROM),
        (Events::MOVED_TO, inm::MOVED_TO),
        (Events::CREATE, inm::CREATE),
        (Events::DELETE, inm::DELETE),
        (Events::DELETE_SELF, inm::DELETE_SELF),
        (Events::MOVE_SELF, inm::MOVE_SELF),
    ];

    /// What else an event of the host's can say that the guest is told.
    const SAID: [(Events, u32); 1] = [(Events::ISDIR, inm::ISDIR)];

    #[derive(Debug)]
    struct State {
        instance: oscall::OwnedHandle,
        /// The guest node each host watch is of.
        nodes: HashMap<i32, NodeKey>,
    }

    /// The host's inotify instance for a VM, made with its first watch.
    #[derive(Debug, Default)]
    pub(crate) struct HostWatcher {
        on: AtomicBool,
        st: Mutex<Option<State>>,
    }

    impl HostWatcher {
        /// Whether the host watches anything.
        #[inline]
        pub(crate) fn on(&self) -> bool {
            self.on.load(Ordering::Relaxed)
        }

        /// Watch the host file descriptor `fd` is open on (`O_PATH` will
        /// do) for guest node `node`. A host that refuses (no inotify, its
        /// limits reached) leaves the guest with its own events only.
        pub(crate) fn watch(&self, node: NodeKey, fd: i32) {
            let mut st = self.st.lock().unwrap();
            if st.is_none() {
                let Ok(instance) = inotify::init(true) else {
                    return;
                };
                *st = Some(State {
                    instance,
                    nodes: HashMap::new(),
                });
            }
            let st = st.as_mut().expect("just made");
            // The descriptor's own link: nothing is looked up by name again.
            let path = format!("/proc/self/fd/{fd}");
            let events = CHANGES.iter().fold(Events::empty(), |all, &(e, _)| all | e);
            if let Ok(w) = inotify::add_watch(&st.instance, path.as_str(), events) {
                st.nodes.insert(w.0, node);
                self.on.store(true, Ordering::Relaxed);
            }
        }

        /// Read what the host has queued and pass it on, but for what it
        /// says of `own` (a node, or an entry of a directory by name): the
        /// guest's own doing.
        pub(crate) fn pump(&self, hub: &FsNotify, own: &[Option<(NodeKey, Option<&str>)>]) {
            let mut guard = self.st.lock().unwrap();
            let Some(st) = guard.as_mut() else {
                return;
            };
            let mut buf = [0u8; 16 * 1024];
            let mut stale = Vec::new();
            while let Ok(records) = inotify::read(&st.instance, &mut buf) {
                let mut any = false;
                for e in records {
                    any = true;
                    if e.events.contains(Events::IGNORED) {
                        st.nodes.remove(&e.watch.0);
                        continue;
                    }
                    let Some(&node) = st.nodes.get(&e.watch.0) else {
                        continue;
                    };
                    // A name the guest couldn't be told.
                    let name = e.name.map(std::str::from_utf8);
                    let Ok(name) = name.transpose() else {
                        continue;
                    };
                    // The hidden names of files unlinked while open, and
                    // the one an exchange passes through.
                    if name.is_some_and(|n| {
                        n.starts_with(ORPHAN_PREFIX) || n.ends_with(EXCHANGE_SUFFIX)
                    }) {
                        continue;
                    }
                    if own.iter().flatten().any(|&(n, nm)| n == node && nm == name) {
                        continue;
                    }
                    if !hub.inotify_watched(node) {
                        stale.push(e.watch);
                        continue;
                    }
                    let mask = CHANGES
                        .iter()
                        .chain(&SAID)
                        .filter(|(host, _)| e.events.contains(*host))
                        .fold(0, |mask, &(_, guest)| mask | guest);
                    hub.host_event(node, mask, name, e.cookie);
                }
                if !any {
                    break;
                }
            }
            // Nothing in the guest watches these any more.
            for w in stale {
                if st.nodes.remove(&w.0).is_some() {
                    let _ = inotify::remove_watch(&st.instance, w);
                }
            }
            if st.nodes.is_empty() {
                self.on.store(false, Ordering::Relaxed);
            }
        }
    }
}
