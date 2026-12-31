//! The per-process file-descriptor table.

use super::ns::NsKind;
use crate::fs::OpenPath;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// The shared state of an *open file description*: its file position and
/// its `O_APPEND` status flag. Shared — not copied — by every descriptor that
/// refers to the same open file: a `dup`, a `fork` child's inherited
/// descriptor, an `SCM_RIGHTS` copy. So when a shell runs `{ cmd1; cmd2; } >
/// out`, each child's writes advance the one position its siblings and
/// parent continue from (instead of every writer starting over at offset 0
/// and clobbering the previous output), and `>> log` followed by
/// `dup2(fd, 1)` keeps appending through fd 1. A fresh `open` makes a new
/// one. The pointer identity doubles as the description's identity
/// (`kcmp(KCMP_FILE)`, `F_DUPFD_QUERY`, OFD/`flock` lock ownership), and the
/// reference count says when its last descriptor closed.
#[derive(Debug, Clone)]
pub struct FileOffset(Arc<OfdState>);

#[derive(Debug)]
struct OfdState {
    pos: AtomicU64,
    append: AtomicBool,
    /// `O_NOATIME`: reads through it leave the file's access time alone.
    noatime: AtomicBool,
}

impl FileOffset {
    /// A new open file description positioned at `pos`.
    #[must_use]
    pub fn new(pos: u64) -> Self {
        Self(Arc::new(OfdState {
            pos: AtomicU64::new(pos),
            append: AtomicBool::new(false),
            noatime: AtomicBool::new(false),
        }))
    }
    #[must_use]
    pub fn get(&self) -> u64 {
        self.0.pos.load(Ordering::Relaxed)
    }
    pub fn set(&self, pos: u64) {
        self.0.pos.store(pos, Ordering::Relaxed);
    }
    pub fn add(&self, n: u64) {
        self.0.pos.fetch_add(n, Ordering::Relaxed);
    }
    /// The description's `O_APPEND` flag.
    #[must_use]
    pub fn append(&self) -> bool {
        self.0.append.load(Ordering::Relaxed)
    }
    pub fn set_append(&self, on: bool) {
        self.0.append.store(on, Ordering::Relaxed);
    }
    /// The description's `O_NOATIME` flag.
    #[must_use]
    pub fn noatime(&self) -> bool {
        self.0.noatime.load(Ordering::Relaxed)
    }
    pub fn set_noatime(&self, on: bool) {
        self.0.noatime.store(on, Ordering::Relaxed);
    }
    /// Whether two descriptors share this open file description.
    #[must_use]
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    /// A stable identity for the open file description.
    #[must_use]
    pub fn id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
    /// How many descriptors (across every task) refer to the description —
    /// 1 means the one about to be dropped is the last.
    #[must_use]
    pub fn refs(&self) -> usize {
        Arc::strong_count(&self.0)
    }
}

/// Per-descriptor attributes `fcntl` records and reports back: the
/// `F_SETOWN[_EX]` owner (`(F_OWNER_* type, id)`), the `F_SETSIG` signal, the
/// `F_SETLEASE` lease, the `F_NOTIFY` mask, and the `F_SET_RW_HINT` hint.
/// (Linux keeps several of these per open file description; per descriptor is
/// the approximation, and nothing is delivered through them — no `SIGIO`,
/// lease breaks or dnotify events.)
#[derive(Debug, Clone, Copy)]
pub struct FdMeta {
    pub owner: (i32, i32),
    pub sig: i32,
    pub lease: i32,
    pub notify: u64,
    pub rw_hint: u64,
}

impl Default for FdMeta {
    fn default() -> Self {
        Self {
            // F_OWNER_PID with no owner; no signal; F_UNLCK; no notify; NOT_SET.
            owner: (1, 0),
            sig: 0,
            lease: 2,
            notify: 0,
            rw_hint: 0,
        }
    }
}

/// What a guest file descriptor points at.
///
/// Expanded as backends land: pipes (Phase 7), sockets (Phase 8), epoll/timerfd
/// (Phase 7).
#[derive(Debug, Clone)]
pub enum Fd {
    Stdin,
    Stdout,
    Stderr,
    /// `/dev/tty` opened on the console: the controlling terminal, read from
    /// the guest's terminal input and written to its terminal output (a
    /// terminal device is one read/write file), with the terminal ioctls.
    Tty,
    /// An open file in the [`crate::fs::MountTable`], with the current offset.
    File {
        /// The file, which is where this says now, whatever name it was
        /// opened by.
        path: OpenPath,
        /// The (shared) position of the open file description.
        offset: FileOffset,
        /// Whether the open access mode permits reading (`O_RDONLY`/`O_RDWR`).
        /// A `read`/`pread` on a write-only fd must fail `EBADF`.
        readable: bool,
        /// Whether the open access mode permits writing (`O_WRONLY`/`O_RDWR`).
        /// A `write`/`pwrite`/`ftruncate` on a read-only fd must fail `EBADF`.
        writable: bool,
    },
    /// An open directory being walked by `getdents64`.
    Dir {
        path: OpenPath,
        pos: usize,
        /// Shared by every descriptor of this open (dups and forks clone
        /// it), so its last close can be told (a change notification);
        /// `None` for an `O_PATH` descriptor, which opened nothing.
        open: Option<Arc<()>>,
    },
    /// Read end of pipe `index` in the kernel's pipe table; for a named FIFO,
    /// its open (see [`FifoOpen`]), which may write too.
    PipeRead(usize, Option<FifoOpen>),
    /// Write end of pipe `index` in the kernel's pipe table; for a named FIFO,
    /// its open.
    PipeWrite(usize, Option<FifoOpen>),
    /// An endpoint of socket `sock` in the kernel's socket table. `end` is 0 or
    /// 1, selecting which side of a connected pair (and thus which direction is
    /// read vs. written). Unconnected/listening sockets always use `end == 0`.
    Socket {
        sock: usize,
        end: usize,
    },
    /// An `eventfd2` counter: index into the kernel's eventfd table.
    Eventfd(usize),
    /// An inotify instance (`inotify_init1`): its open file description,
    /// whose last close ends its watches.
    Inotify(Arc<super::inotify::Inotify>),
    /// A `signalfd4`: index into the kernel's signalfd table.
    Signalfd(usize),
    /// A `timerfd_create` timer: index into the kernel's timerfd table.
    Timerfd(usize),
    /// A `CLONE_PIDFD` process descriptor: index into the kernel's pidfd table.
    /// Becomes `POLLIN`-readable when the referenced process exits; `read` on it
    /// is `EINVAL` (matching Linux — a pidfd carries no data).
    Pidfd(usize),
    /// An immutable guest cgroup device policy, awaiting attachment.
    DeviceFilter(crate::fs::cgroupfs::DeviceFilter),
    /// A namespace, from opening `/proc/<pid>/ns/<kind>`: what `setns` takes.
    Namespace {
        kind: NsKind,
        id: u32,
    },
    /// An `epoll_create1` instance: index into the kernel's epoll table.
    Epoll(usize),
    /// The master end of pseudo-terminal `index` (`/dev/ptmx`).
    PtyMaster(usize),
    /// A slave end of pseudo-terminal `index` (`/dev/pts/index`).
    PtySlave(usize),
    /// A POSIX message-queue descriptor (`mq_open`): queue `q` in the poll
    /// subsystem's table, opened with `flags` (`O_ACCMODE | O_NONBLOCK`).
    /// `hold` is shared by every descriptor on the queue (dups and forks clone
    /// it), so the queue can tell when the last one is closed.
    Mqueue {
        q: usize,
        flags: u64,
        hold: std::sync::Arc<()>,
    },
    /// A seccomp user-notification listener (`SECCOMP_FILTER_FLAG_NEW_LISTENER`).
    SeccompNotify(super::seccomp::NotifFile),
    /// An open GPU render node (`/dev/dri/renderD128`).
    #[cfg(feature = "gpu")]
    Drm(super::drm::DrmFile),
    /// A dma-buf: a GPU buffer object exported from a render node.
    #[cfg(feature = "gpu")]
    DmaBuf(super::drm::DmaBuf),
    /// The KMS display, an input device, or a dma-buf exported from the
    /// display (`/dev/dri/card0`, `/dev/input/eventN`).
    Device(super::devices::DevFile),
    /// A GPU fence (`sync_file`), as an execbuffer returns it.
    #[cfg(feature = "gpu")]
    SyncFile(super::drm::SyncFile),
    /// An NVIDIA device (`/dev/nvidiactl`, `/dev/nvidia<N>`,
    /// `/dev/nvidia-uvm`), proxied to the host's.
    #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
    Nvidia(super::nvidia::NvFile),
    /// `/proc/<pid>/mem`: process `pid`'s address space `mm` as it was when
    /// opened, at the (shared) position `offset`.
    ProcMem {
        pid: i32,
        mm: usize,
        offset: FileOffset,
        readable: bool,
        writable: bool,
    },
}

/// One `open` of a named FIFO: an open file description of its own, shared by
/// the descriptors `dup` and `fork` make of it. Its `O_NONBLOCK` is its own —
/// another process opening the same FIFO blocking doesn't make this one block
/// — and an `O_RDWR` open both reads and writes. (An anonymous pipe's ends
/// are one description each, so their flags live with the pipe.)
#[derive(Debug, Clone)]
pub struct FifoOpen(Arc<FifoOpenState>);

#[derive(Debug)]
struct FifoOpenState {
    nonblock: AtomicBool,
    rdwr: bool,
    node: FifoNode,
}

/// Which node a named FIFO is, by device and inode: one record of it for its
/// pipe and all its opens, as it gets another inode number when an overlay
/// copies it up. `(0, 0)` for none.
#[derive(Debug, Clone, Default)]
pub(super) struct FifoNode(Arc<NodeId>);

/// A device and inode, which may change.
type NodeId = Mutex<(u64, u64)>;

impl FifoNode {
    pub(super) fn get(&self) -> (u64, u64) {
        *self.0.lock().unwrap()
    }
}

/// The nodes of the FIFOs in use, so that a copy-up can be told to them. A
/// leaf lock.
#[derive(Debug, Default)]
pub(super) struct FifoNodes(Mutex<Vec<Weak<NodeId>>>);

impl FifoNodes {
    /// The one record of `node`.
    pub(super) fn node(&self, node: (u64, u64)) -> FifoNode {
        if node == (0, 0) {
            return FifoNode::default();
        }
        let mut all = self.0.lock().unwrap();
        all.retain(|w| w.strong_count() > 0);
        let known = all.iter().filter_map(Weak::upgrade).map(FifoNode);
        if let Some(f) = known.into_iter().find(|f| f.get() == node) {
            return f;
        }
        let new = Arc::new(Mutex::new(node));
        all.push(Arc::downgrade(&new));
        FifoNode(new)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.lock().unwrap().is_empty()
    }

    /// The FIFO that was `from` is `to` from now on.
    pub(super) fn moved(&self, from: (u64, u64), to: (u64, u64)) {
        for f in self.0.lock().unwrap().iter().filter_map(Weak::upgrade) {
            let mut node = f.lock().unwrap();
            if *node == from {
                *node = to;
            }
        }
    }
}

impl FifoOpen {
    #[must_use]
    pub fn new(node: (u64, u64), nonblock: bool, rdwr: bool) -> Self {
        Self::of(FifoNode(Arc::new(Mutex::new(node))), nonblock, rdwr)
    }

    /// An open of the FIFO that `node` is.
    pub(super) fn of(node: FifoNode, nonblock: bool, rdwr: bool) -> Self {
        Self(Arc::new(FifoOpenState {
            nonblock: AtomicBool::new(nonblock),
            rdwr,
            node,
        }))
    }

    /// The FIFO's device and inode: what `fstat` on the descriptor reports,
    /// wherever the node has been renamed to since.
    #[must_use]
    pub fn node(&self) -> (u64, u64) {
        self.0.node.get()
    }

    #[must_use]
    pub fn nonblock(&self) -> bool {
        self.0.nonblock.load(Ordering::Relaxed)
    }

    pub fn set_nonblock(&self, on: bool) {
        self.0.nonblock.store(on, Ordering::Relaxed);
    }

    /// Opened `O_RDWR`: a reader and a writer of the FIFO at once.
    #[must_use]
    pub fn rdwr(&self) -> bool {
        self.0.rdwr
    }

    /// Which open this is: the same for every descriptor sharing it.
    #[must_use]
    pub fn id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
}

impl Fd {
    /// The pipe this descriptor reads, if it reads one.
    #[must_use]
    pub fn pipe_in(&self) -> Option<usize> {
        match self {
            Self::PipeRead(i, _) => Some(*i),
            _ => None,
        }
    }

    /// The pipe this descriptor writes, if it writes one: a write end, or a
    /// FIFO opened `O_RDWR`.
    #[must_use]
    pub fn pipe_out(&self) -> Option<usize> {
        match self {
            Self::PipeWrite(i, _) => Some(*i),
            Self::PipeRead(i, Some(o)) if o.rdwr() => Some(*i),
            _ => None,
        }
    }

    /// The FIFO open behind a pipe descriptor, if it's a named FIFO's.
    #[must_use]
    pub fn fifo_open(&self) -> Option<&FifoOpen> {
        match self {
            Self::PipeRead(_, o) | Self::PipeWrite(_, o) => o.as_ref(),
            _ => None,
        }
    }
}

/// Maps small integer descriptors to [`Fd`]s, allocating the lowest free number.
#[derive(Debug, Clone, Default)]
pub struct FdTable {
    map: BTreeMap<i32, Fd>,
    /// Descriptors with `FD_CLOEXEC` set (`O_CLOEXEC`/`SOCK_CLOEXEC`/
    /// `F_DUPFD_CLOEXEC`/`fcntl(F_SETFD)`): closed on `execve`, inherited on
    /// `fork` (the whole table is cloned).
    cloexec: BTreeSet<i32>,
    /// `fcntl`-recorded per-descriptor attributes (see [`FdMeta`]); absent =
    /// the defaults.
    meta: BTreeMap<i32, FdMeta>,
}

impl FdTable {
    /// A fresh table with 0/1/2 wired to the host stdio.
    #[must_use]
    pub fn with_standard_streams() -> Self {
        let mut map = BTreeMap::new();
        map.insert(0, Fd::Stdin);
        map.insert(1, Fd::Stdout);
        map.insert(2, Fd::Stderr);
        Self {
            map,
            cloexec: BTreeSet::new(),
            meta: BTreeMap::new(),
        }
    }

    /// Every descriptor, in order, with whether it's close-on-exec.
    pub(super) fn entries(&self) -> impl Iterator<Item = (i32, &Fd, bool)> + '_ {
        self.map
            .iter()
            .map(|(&n, fd)| (n, fd, self.cloexec.contains(&n)))
    }

    /// Every descriptor's `fcntl` attributes that aren't the defaults.
    pub(super) fn metas(&self) -> impl Iterator<Item = (i32, &FdMeta)> + '_ {
        self.meta.iter().map(|(&n, m)| (n, m))
    }

    /// Replace the hold of every open file and directory: the table's tasks
    /// see it another way from now on (another mount namespace).
    pub fn rewrite_paths(&mut self, rewrite: &mut dyn FnMut(&OpenPath) -> OpenPath) {
        for fd in self.map.values_mut() {
            if let Fd::File { path, .. } | Fd::Dir { path, .. } = fd {
                *path = rewrite(path);
            }
        }
    }

    /// How many descriptors are open.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether no descriptors are open.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Whether `wanted` more descriptors can be opened below `limit`, the
    /// process's `RLIMIT_NOFILE`.
    #[must_use]
    pub fn has_room_for(&self, wanted: u64, limit: u64) -> bool {
        let limit = i32::try_from(limit).unwrap_or(i32::MAX);
        let used = self.map.range(..limit).count() as u64;
        used + wanted <= u64::from(limit.unsigned_abs())
    }

    /// Insert `fd` at the lowest available descriptor, as POSIX `open` requires.
    /// This is normally 3 (0/1/2 hold stdio), but a program that closes one of
    /// the standard streams and reopens gets it back at that number — busybox
    /// ash relies on exactly this for background jobs: it does `close(0);
    /// open("/dev/null")` and *dies* unless the reopen lands on fd 0.
    pub fn alloc(&mut self, fd: Fd) -> i32 {
        self.alloc_from(fd, 0)
    }

    /// Allocate the lowest free descriptor `>= min` — POSIX `dup`/`fcntl(F_DUPFD)`
    /// semantics (also the base of [`Self::alloc`], with `min == 0`).
    pub fn alloc_from(&mut self, fd: Fd, min: i32) -> i32 {
        let mut n = min.max(0);
        while self.map.contains_key(&n) {
            n += 1;
        }
        self.map.insert(n, fd);
        n
    }

    /// Place `fd` at a specific descriptor number, replacing any existing entry
    /// (which is returned). Used by `dup2`/`dup3`. The new descriptor starts
    /// without `FD_CLOEXEC` (dup2 clears it; dup3 sets it afterward if asked).
    pub fn insert(&mut self, n: i32, fd: Fd) -> Option<Fd> {
        self.cloexec.remove(&n);
        self.meta.remove(&n);
        self.map.insert(n, fd)
    }

    /// Set or clear `FD_CLOEXEC` on `n` (a no-op if `n` isn't open).
    pub fn set_cloexec(&mut self, n: i32, on: bool) {
        if !self.map.contains_key(&n) {
            return;
        }
        if on {
            self.cloexec.insert(n);
        } else {
            self.cloexec.remove(&n);
        }
    }

    #[must_use]
    pub fn is_cloexec(&self, n: i32) -> bool {
        self.cloexec.contains(&n)
    }

    /// Set `O_APPEND` on the open file description behind `n` (shared with
    /// its dups; a no-op for anything but a regular file).
    pub fn set_append(&mut self, n: i32, on: bool) {
        if let Some(Fd::File { offset, .. }) = self.map.get(&n) {
            offset.set_append(on);
        }
    }

    /// Whether the open file description behind `n` is `O_APPEND`.
    #[must_use]
    pub fn is_append(&self, n: i32) -> bool {
        matches!(self.map.get(&n), Some(Fd::File { offset, .. }) if offset.append())
    }

    /// The `fcntl` attributes recorded for `n`.
    #[must_use]
    pub fn meta(&self, n: i32) -> FdMeta {
        self.meta.get(&n).copied().unwrap_or_default()
    }

    /// Mutable `fcntl` attributes of `n` (created with the defaults).
    pub fn meta_mut(&mut self, n: i32) -> &mut FdMeta {
        self.meta.entry(n).or_default()
    }

    /// Close every `FD_CLOEXEC` descriptor, returning the removed [`Fd`]s so the
    /// caller can drop backing refcounts (pipes/sockets). Runs on `execve`.
    pub fn close_cloexec(&mut self) -> Vec<Fd> {
        let fds: Vec<i32> = std::mem::take(&mut self.cloexec).into_iter().collect();
        fds.into_iter()
            .filter_map(|n| {
                self.meta.remove(&n);
                self.map.remove(&n)
            })
            .collect()
    }

    #[must_use]
    pub fn get(&self, fd: i32) -> Option<&Fd> {
        self.map.get(&fd)
    }

    pub fn get_mut(&mut self, fd: i32) -> Option<&mut Fd> {
        self.map.get_mut(&fd)
    }

    pub fn close(&mut self, fd: i32) -> Option<Fd> {
        self.cloexec.remove(&fd);
        self.meta.remove(&fd);
        self.map.remove(&fd)
    }

    /// Iterate over the open descriptors (used to adjust pipe refcounts on
    /// `fork` and `exit`).
    pub fn values(&self) -> impl Iterator<Item = &Fd> {
        self.map.values()
    }

    /// Iterate over `(fd number, descriptor)` pairs, ascending (backs the live
    /// `/proc/self/fd/` listing).
    pub fn iter(&self) -> impl Iterator<Item = (i32, &Fd)> {
        self.map.iter().map(|(&n, fd)| (n, fd))
    }

    /// Remove every descriptor, returning them (used on process exit).
    pub fn drain(&mut self) -> Vec<Fd> {
        self.cloexec.clear();
        self.meta.clear();
        std::mem::take(&mut self.map).into_values().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_starts_at_three_and_fills_gaps() {
        let mut t = FdTable::with_standard_streams();
        assert_eq!(t.alloc(Fd::Stdin), 3);
        assert_eq!(t.alloc(Fd::Stdin), 4);
        t.close(3);
        assert_eq!(t.alloc(Fd::Stdin), 3);
    }

    #[test]
    fn alloc_reuses_a_closed_standard_stream() {
        // POSIX `open` returns the lowest free fd — including 0/1/2 once closed.
        // busybox ash's background-job setup (`close(0); open("/dev/null")`)
        // dies unless the reopen lands back on fd 0.
        let mut t = FdTable::with_standard_streams();
        t.close(0);
        assert_eq!(t.alloc(Fd::Stdin), 0);
    }

    #[test]
    fn alloc_from_honors_the_minimum() {
        let mut t = FdTable::with_standard_streams();
        assert_eq!(t.alloc_from(Fd::Stdin, 10), 10, "lowest free >= 10");
        assert_eq!(t.alloc_from(Fd::Stdin, 10), 11, "then the next free");
    }

    #[test]
    fn cloexec_tracked_inherited_and_closed_on_exec() {
        let mut t = FdTable::with_standard_streams();
        let c = t.alloc(Fd::Stdin);
        let keep = t.alloc(Fd::Stdout);
        t.set_cloexec(c, true);
        assert!(t.is_cloexec(c) && !t.is_cloexec(keep));
        // fork inherits the flag (the whole table is cloned).
        let forked = t.clone();
        assert!(forked.is_cloexec(c));
        // execve closes the cloexec fd, keeps the rest.
        let closed = t.close_cloexec();
        assert_eq!(closed.len(), 1);
        assert!(t.get(c).is_none(), "cloexec fd closed on exec");
        assert!(t.get(keep).is_some(), "plain fd survives exec");
        assert!(!t.is_cloexec(c));
    }
}
