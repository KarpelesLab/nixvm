//! In-memory read-write filesystem.
//!
//! Backs `/tmp` and serves as the writable upper layer of the copy-on-write
//! overlay (Phase 4). The namespace is stored flat in a `BTreeMap` keyed by the
//! mount-relative path (`""` is the backend root, then `"a"`, `"a/b"`, …); this
//! keeps `readdir` (children of a directory) and subtree `rename` simple.
//! Everything under a directory is one range of the map's keys
//! (`TmpFs::subtree`), and a directory counts its own subdirectories, so
//! no operation's cost grows with how much the rest of the filesystem holds.
//!
//! Regular files are *inodes*: a path entry names a file by inode number and
//! the data, mode, owner, timestamps and xattrs live in `TmpFs::files`, so
//! several names can share one file — real hard links (`link(2)`), with
//! `st_nlink` counting the names and the file freed when the last name goes.
//! (`git clone` of a local repository verifies that its hard-linked objects
//! report the source's inode; a copy-on-"link" fails that check.) Symlinks,
//! FIFOs and sockets are inodes as well, in `TmpFs::specials`: they too can
//! have several names.

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;

use super::{Atime, Attrs, DirEntry, MountFs, NodeKind, PageStore, SetTime, Time, flags};
use crate::limits::Quota;

#[cfg(any(unix, nixvm_linux))]
mod shared;
#[cfg(any(unix, nixvm_linux))]
pub use shared::TmpPool;

/// Unix mode type bits.
const S_IFDIR: u32 = 0o040_000;
const S_IFREG: u32 = 0o100_000;
const S_IFLNK: u32 = 0o120_000;
const S_IFIFO: u32 = 0o010_000;
const S_IFCHR: u32 = 0o020_000;
const S_IFBLK: u32 = 0o060_000;
const S_IFMT: u32 = 0o170_000;
const S_IFSOCK: u32 = 0o140_000;

/// Per-node metadata common to every node kind: identity, owner, the
/// timestamps, the inode flags `chattr` sets, and the node's extended
/// attributes. Living with the node (or, for a regular file, its inode), the
/// attributes follow it through a `rename` and vanish with it — the inode
/// semantics a path-keyed side table would get wrong.
#[derive(Debug)]
struct Meta {
    inode: u64,
    uid: u32,
    gid: u32,
    atime: Time,
    mtime: Time,
    ctime: Time,
    /// When the node was made (`stx_btime`, Linux's `i_crtime`); `None` for
    /// one restored from a snapshot that didn't record it.
    btime: Option<Time>,
    /// Inode flags (`FS_*_FL`, see [`flags`]).
    flags: u32,
    /// The Darwin `st_flags` word a Darwin task set, kept whole.
    bsd_flags: u32,
    /// Somebody has looked at the times since they last changed: the next
    /// change must show a later one ([`Time::past`]).
    seen: bool,
    xattrs: BTreeMap<String, Vec<u8>>,
}

impl Meta {
    /// A new node's, made at `now` in a directory with flags `dir_flags`
    /// (which it takes the inherited ones of, as `shmem_get_inode` does).
    fn new(inode: u64, now: Time, dir_flags: u32) -> Self {
        Self {
            inode,
            uid: 0,
            gid: 0,
            atime: now,
            mtime: now,
            ctime: now,
            btime: Some(now),
            flags: dir_flags & flags::TMPFS_INHERITED,
            bsd_flags: 0,
            seen: false,
            xattrs: BTreeMap::new(),
        }
    }

    /// The node itself changed at `now` (mode, owner, links, attributes):
    /// its status-change time, which is returned.
    fn changed(&mut self, now: Time) -> Time {
        let t = now.past(self.ctime, self.seen);
        self.seen = false;
        self.ctime = t;
        t
    }

    /// Its contents changed at `now` (a file written, a name made in or
    /// removed from a directory): modification and status-change times.
    fn modified(&mut self, now: Time) {
        self.mtime = self.changed(now);
    }

    /// It was read at `now`: the access time, if `atime` says it changes and
    /// the node isn't `FS_NOATIME_FL`.
    fn read(&mut self, atime: Atime) {
        if atime == Atime::Never || self.flags & flags::NOATIME != 0 {
            return;
        }
        if let Some(t) = atime.update(self.atime, self.mtime, self.ctime, Time::now()) {
            self.atime = t;
        }
    }
}

/// A regular file's inode: shared by every name hard-linked to it.
#[derive(Debug)]
struct FileData {
    meta: Meta,
    data: Contents,
    /// Where the contents are instead, for a shared-memory filesystem's file:
    /// its id in the page store, which holds them in guest memory.
    paged: Option<(u64, Arc<dyn PageStore>)>,
    mode: u32,
    /// How many path entries name this inode (`st_nlink`).
    links: u32,
    /// Charged for `data`'s pages and `meta`'s attributes until dropped.
    quota: Arc<Quota>,
}

impl FileData {
    /// What this inode holds charged against its quota.
    fn cost(&self) -> u64 {
        self.data.held() + xattr_cost(&self.meta)
    }

    /// Bring the times up to the last store through a mapping, which the
    /// page store saw: before anyone sees or changes them.
    fn settle(&mut self) {
        if let Some((id, store)) = &self.paged
            && let Some(at) = store.stored(*id, true)
        {
            self.meta.modified(at.max(self.meta.ctime));
        }
    }

    /// The modification and status-change times as [`Self::settle`] would
    /// leave them.
    fn settled(&self) -> (Time, Time) {
        let m = &self.meta;
        let stored = |(id, s): &(u64, Arc<dyn PageStore>)| s.stored(*id, false);
        match self.paged.as_ref().and_then(stored) {
            Some(at) => {
                let t = at.max(m.ctime).past(m.ctime, m.seen);
                (t, t)
            }
            None => (m.mtime, m.ctime),
        }
    }
}

/// The unit a regular file's contents are held in, as Linux tmpfs holds them:
/// a page.
const PAGE: u64 = 4096;

/// One page of a file's contents.
#[derive(Debug)]
enum Page {
    Heap(Box<[u8; PAGE as usize]>),
    #[cfg(any(unix, nixvm_linux))]
    Shared(shared::Slot),
}

impl Page {
    fn read(&self, off: usize, out: &mut [u8]) {
        match self {
            Self::Heap(page) => out.copy_from_slice(&page[off..off + out.len()]),
            #[cfg(any(unix, nixvm_linux))]
            Self::Shared(slot) => slot.read(off, out),
        }
    }

    fn write(&mut self, off: usize, bytes: &[u8]) {
        match self {
            Self::Heap(page) => page[off..off + bytes.len()].copy_from_slice(bytes),
            #[cfg(any(unix, nixvm_linux))]
            Self::Shared(slot) => slot.write(off, bytes),
        }
    }
}

/// A regular file's contents: its size and the pages written so far. A page
/// never written (a hole, as `ftruncate` past the end or a write beyond it
/// leaves) holds no memory and reads as zeros, so a sparse file costs only
/// what's in it, as on Linux. Bytes of a held page past `len` are always zero,
/// so growing the file again shows zeros there.
#[derive(Debug, Default)]
struct Contents {
    len: u64,
    pages: BTreeMap<u64, Page>,
    #[cfg(any(unix, nixvm_linux))]
    pool: Option<Arc<TmpPool>>,
}

/// A new page holding `fill` (a whole page), or zeros; `None` if there's no
/// memory for it.
fn new_page(fill: Option<&[u8]>) -> Option<Page> {
    let mut v = Vec::new();
    v.try_reserve_exact(PAGE as usize).ok()?;
    match fill {
        Some(bytes) => v.extend_from_slice(bytes),
        None => v.resize(PAGE as usize, 0),
    }
    v.into_boxed_slice().try_into().ok().map(Page::Heap)
}

impl Contents {
    fn page(&self, fill: Option<&[u8]>) -> Option<Page> {
        #[cfg(any(unix, nixvm_linux))]
        if let Some(pool) = &self.pool
            && let Some(slot) = pool.allocate(fill)
        {
            return Some(Page::Shared(slot));
        }
        new_page(fill)
    }

    /// The memory the pages hold, which is what the file is charged.
    fn held(&self) -> u64 {
        self.pages.len() as u64 * PAGE
    }

    /// The pages covering `[off, end)` that aren't held yet.
    fn missing(&self, off: u64, end: u64) -> u64 {
        let (first, last) = (off / PAGE, end.div_ceil(PAGE));
        (last - first) - self.pages.range(first..last).count() as u64
    }

    /// Read from `off` into `buf`: how many bytes, up to the end of the file.
    fn read(&self, off: u64, buf: &mut [u8]) -> usize {
        if off >= self.len {
            return 0;
        }
        let n = (buf.len() as u64).min(self.len - off) as usize;
        let end = off + n as u64;
        // One walk over the held pages in range; the gaps between are holes.
        let mut done = 0;
        for (&idx, page) in self.pages.range(off / PAGE..end.div_ceil(PAGE)) {
            let start = (idx * PAGE).max(off);
            let hole = (start - off) as usize;
            buf[done..hole].fill(0);
            let at = (start % PAGE) as usize;
            let chunk = (PAGE as usize - at).min(n - hole);
            page.read(at, &mut buf[hole..hole + chunk]);
            done = hole + chunk;
        }
        buf[done..n].fill(0);
        n
    }

    /// Write `buf` at `off` (`off + buf.len()` already checked), charging the
    /// pages it adds to `quota`: all of it, or (`ENOSPC`) none of it.
    fn write(&mut self, off: u64, buf: &[u8], quota: &Quota) -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let end = off + buf.len() as u64;
        let missing = self.missing(off, end);
        if !quota.try_charge(missing * PAGE) {
            return Err(enospc());
        }
        // Allocate every new page first, so a failure changes nothing.
        let mut fresh = Vec::new();
        if missing > 0 {
            if fresh.try_reserve_exact(missing as usize).is_err() {
                quota.release(missing * PAGE);
                return Err(enospc());
            }
            for idx in off / PAGE..end.div_ceil(PAGE) {
                if self.pages.contains_key(&idx) {
                    continue;
                }
                // A page the write covers whole is made from it directly.
                let start = idx * PAGE;
                let whole = (start >= off && start + PAGE <= end).then(|| {
                    let at = (start - off) as usize;
                    &buf[at..at + PAGE as usize]
                });
                let Some(page) = self.page(whole) else {
                    quota.release(missing * PAGE);
                    return Err(enospc());
                };
                fresh.push((idx, page, whole.is_some()));
            }
        }
        // The pages made from the write already hold their part of it.
        let mut filled = Vec::new();
        for (idx, page, whole) in fresh {
            if whole {
                filled.push(idx);
            }
            self.pages.insert(idx, page);
        }
        let mut filled = filled.into_iter().peekable();
        for (&idx, page) in self.pages.range_mut(off / PAGE..end.div_ceil(PAGE)) {
            if filled.next_if_eq(&idx).is_some() {
                continue;
            }
            let start = (idx * PAGE).max(off);
            let at = (start % PAGE) as usize;
            let from = (start - off) as usize;
            let chunk = (PAGE as usize - at).min(buf.len() - from);
            page.write(at, &buf[from..from + chunk]);
        }
        self.len = self.len.max(end);
        Ok(())
    }

    /// Give `[off, end)` pages now (`fallocate`), charged to `quota`: all of
    /// them, or (`ENOSPC`) none. The size stays; pages past it read as zeros
    /// when the file grows over them.
    fn allocate(&mut self, off: u64, end: u64, quota: &Quota) -> io::Result<()> {
        let missing = self.missing(off, end);
        let bytes = missing.checked_mul(PAGE).ok_or_else(enospc)?;
        if !quota.try_charge(bytes) {
            return Err(enospc());
        }
        let mut fresh = Vec::new();
        if fresh.try_reserve_exact(missing as usize).is_err() {
            quota.release(bytes);
            return Err(enospc());
        }
        for idx in off / PAGE..end.div_ceil(PAGE) {
            if self.pages.contains_key(&idx) {
                continue;
            }
            let Some(page) = self.page(None) else {
                quota.release(bytes);
                return Err(enospc());
            };
            fresh.push((idx, page));
        }
        self.pages.extend(fresh);
        Ok(())
    }

    /// Make `[off, end)` within the file a hole (`FALLOC_FL_PUNCH_HOLE`): the
    /// pages wholly inside it are freed (released from `quota`), and the
    /// parts of the pages at its edges zeroed.
    fn punch(&mut self, off: u64, end: u64, quota: &Quota) {
        let end = end.min(self.len);
        if end <= off {
            return;
        }
        let (first_whole, end_whole) = (off.div_ceil(PAGE), end / PAGE);
        if first_whole < end_whole {
            let mut tail = self.pages.split_off(&end_whole);
            let gone = self.pages.split_off(&first_whole);
            quota.release(gone.len() as u64 * PAGE);
            self.pages.append(&mut tail);
        }
        for (&idx, page) in self.pages.range_mut(off / PAGE..end.div_ceil(PAGE)) {
            let (lo, hi) = (off.max(idx * PAGE), end.min((idx + 1) * PAGE));
            if lo < hi {
                page.write(
                    (lo % PAGE) as usize,
                    &[0; PAGE as usize][..(hi - lo) as usize],
                );
            }
        }
    }

    /// Make the file `len` bytes long. Growing adds a hole, holding nothing;
    /// shrinking frees the pages wholly past the end (released from `quota`)
    /// and zeroes the rest of the last one.
    fn set_len(&mut self, len: u64, quota: &Quota) {
        if len < self.len {
            let gone = self.pages.split_off(&len.div_ceil(PAGE));
            quota.release(gone.len() as u64 * PAGE);
            let at = (len % PAGE) as usize;
            if at != 0
                && let Some(page) = self.pages.get_mut(&(len / PAGE))
            {
                page.write(at, &[0; PAGE as usize][at..]);
            }
        }
        self.len = len;
    }

    /// `lseek`'s `SEEK_DATA` (`hole == false`) or `SEEK_HOLE` from `off`, which
    /// is below the size: where the next data or hole starts, page by page
    /// (the end of the file counts as a hole); `None` with no data after `off`.
    fn seek(&self, off: u64, hole: bool) -> Option<u64> {
        let idx = off / PAGE;
        let found = if hole {
            let mut next = idx;
            for &held in self.pages.range(idx..).map(|(i, _)| i) {
                if held != next {
                    break;
                }
                next += 1;
            }
            (next * PAGE).max(off).min(self.len)
        } else {
            let (&held, _) = self.pages.range(idx..).next()?;
            (held * PAGE).max(off)
        };
        (found < self.len || hole).then_some(found)
    }
}

impl Drop for FileData {
    fn drop(&mut self) {
        self.quota.release(self.cost());
        if let Some((id, store)) = &self.paged {
            store.release(*id);
        }
    }
}

/// The largest file offset, Linux's `s_maxbytes` for tmpfs.
const MAX_FILE_SIZE: u64 = i64::MAX as u64;

/// Roughly what a path entry costs on top of its name and contents.
const NODE_OVERHEAD: u64 = 256;

/// Host memory held by `meta`'s extended attributes.
fn xattr_cost(meta: &Meta) -> u64 {
    meta.xattrs
        .iter()
        .map(|(name, value)| (name.len() + value.len()) as u64 + NODE_OVERHEAD)
        .sum()
}

/// Read the device node `dev`, its type and number: one of the memory
/// devices (null, zero, full, random, urandom); there is no other.
fn read_device(dev: (NodeKind, u64), buf: &mut [u8]) -> io::Result<usize> {
    match dev {
        (NodeKind::CharDevice, 0x103) => return Ok(0),
        (NodeKind::CharDevice, 0x105 | 0x107) => buf.fill(0),
        (NodeKind::CharDevice, 0x108 | 0x109) => crate::entropy::fill(buf),
        _ => return Err(enxio()),
    }
    Ok(buf.len())
}

/// Write `len` bytes to the device node `dev` (see [`read_device`]).
fn write_device(dev: (NodeKind, u64), len: usize) -> io::Result<usize> {
    match dev {
        (NodeKind::CharDevice, 0x103 | 0x105 | 0x108 | 0x109) => Ok(len),
        (NodeKind::CharDevice, 0x107) => Err(enospc()),
        _ => Err(enxio()),
    }
}

#[derive(Debug)]
enum Node {
    Dir {
        meta: Meta,
        /// The permission bits (and set-group-ID / sticky).
        mode: u32,
        /// How many directories are directly in this one (`st_nlink` less
        /// two), kept as they come and go.
        subdirs: u32,
    },
    /// A regular file: its inode in `TmpFs::files`.
    File { ino: u64 },
    /// Anything else (see [`What`]): its inode in `TmpFs::specials`.
    Special { ino: u64 },
}

/// The inode of a node that is neither a directory nor a regular file,
/// shared by every name hard-linked to it.
#[derive(Debug)]
struct Special {
    meta: Meta,
    what: What,
    /// How many path entries name this inode (`st_nlink`).
    links: u32,
}

#[derive(Debug)]
enum What {
    /// A FIFO, the name a bound `AF_UNIX` socket made, or a device node
    /// (an overlay's copy of one, [`MountFs::mkdev`]), as `mode`'s type
    /// bits say.
    Node {
        mode: u32,
        rdev: u64,
    },
    Symlink {
        target: String,
    },
}

impl Special {
    /// What this inode holds charged against the filesystem's quota.
    fn cost(&self) -> u64 {
        let target = match &self.what {
            What::Node { .. } => 0,
            What::Symlink { target } => target.len() as u64,
        };
        target + xattr_cost(&self.meta)
    }

    fn kind(&self) -> NodeKind {
        match self.what {
            What::Node { mode, .. } => match mode & S_IFMT {
                S_IFSOCK => NodeKind::Socket,
                S_IFCHR => NodeKind::CharDevice,
                S_IFBLK => NodeKind::BlockDevice,
                _ => NodeKind::Fifo,
            },
            What::Symlink { .. } => NodeKind::Symlink,
        }
    }
}

#[derive(Debug)]
pub struct TmpFs {
    #[cfg(any(unix, nixvm_linux))]
    pool: Option<Arc<TmpPool>>,
    /// Shared memory (`/dev/shm`, memfds): regular files keep their contents
    /// in [`Self::pages`], once the kernel has given it one.
    shmem: bool,
    pages: Option<Arc<dyn PageStore>>,
    nodes: BTreeMap<String, Node>,
    /// Regular-file inodes by inode number.
    files: BTreeMap<u64, FileData>,
    /// The inodes of what is neither a directory nor a file by inode number.
    specials: BTreeMap<u64, Special>,
    next_inode: u64,
    /// What file data, names and attributes are charged to.
    quota: Arc<Quota>,
}

impl Default for TmpFs {
    fn default() -> Self {
        Self::new()
    }
}

impl TmpFs {
    /// Whether it holds nothing but its root directory.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.len() <= 1
    }

    #[must_use]
    pub fn new() -> Self {
        let mut nodes = BTreeMap::new();
        nodes.insert(
            String::new(),
            Node::Dir {
                // Made with the filesystem, as Linux's is at mount.
                meta: Meta::new(1, Time::now(), 0),
                // A fresh tmpfs's root is world-writable and sticky, as Linux's.
                mode: 0o1777,
                subdirs: 0,
            },
        );
        Self {
            shmem: false,
            #[cfg(any(unix, nixvm_linux))]
            pool: None,
            pages: None,
            nodes,
            files: BTreeMap::new(),
            specials: BTreeMap::new(),
            next_inode: 2,
            quota: Quota::unlimited(),
        }
    }

    /// A shared-memory tmpfs: its files' contents live in the page store the
    /// kernel attaches ([`MountFs::attach_pages`]) — guest memory, sparse,
    /// and what mappings of them map.
    #[must_use]
    pub fn shmem() -> Self {
        Self {
            shmem: true,
            ..Self::new()
        }
    }

    /// Every node as a snapshot records it (docs/snapshot.md), and the next
    /// inode number: a node per name (hard links share an
    /// `ino`), its contents to be had from [`Self::snapshot_pages`]. Inode
    /// numbers are kept, since a program may hold them (`st_ino`).
    pub fn snapshot_nodes(&self) -> Result<(Vec<crate::snapshot::image::FsNode>, u64), String> {
        use crate::snapshot::image::FsNode;
        use crate::snapshot::rec::Bytes;
        let xattrs = |m: &Meta| -> Vec<(String, Bytes)> {
            m.xattrs
                .iter()
                .map(|(k, v)| (k.clone(), Bytes(v.clone())))
                .collect()
        };
        let node = |path: &str, kind: &str, m: &Meta, mode: u32| FsNode {
            path: path.to_string(),
            kind: kind.to_string(),
            ino: m.inode,
            mode,
            uid: m.uid,
            gid: m.gid,
            atime: m.atime.sec,
            mtime: m.mtime.sec,
            atime_nsec: m.atime.nsec,
            mtime_nsec: m.mtime.nsec,
            ctime: Some((m.ctime.sec, m.ctime.nsec)),
            btime: m.btime.map(|t| (t.sec, t.nsec)),
            flags: m.flags,
            bsd_flags: m.bsd_flags,
            xattrs: xattrs(m),
            ..FsNode::default()
        };
        let mut out = Vec::with_capacity(self.nodes.len());
        for (path, n) in &self.nodes {
            out.push(match n {
                Node::Dir { meta, mode, .. } => node(path, "dir", meta, *mode),
                Node::Special { ino } => {
                    let s = self.specials.get(ino).ok_or("a dangling tmpfs inode")?;
                    match &s.what {
                        What::Node { mode, rdev } => {
                            let kind = match s.kind() {
                                NodeKind::Socket => "socket",
                                NodeKind::CharDevice => "chardev",
                                NodeKind::BlockDevice => "blockdev",
                                _ => "fifo",
                            };
                            FsNode {
                                rdev: *rdev,
                                ..node(path, kind, &s.meta, mode & 0o7777)
                            }
                        }
                        What::Symlink { target } => FsNode {
                            target: target.clone(),
                            ..node(path, "symlink", &s.meta, 0o777)
                        },
                    }
                }
                Node::File { ino } => {
                    let f = self.files.get(ino).ok_or("a dangling tmpfs inode")?;
                    // A shared-memory file's contents are in its page store
                    // (the kernel saves them with guest memory).
                    let size = match &f.paged {
                        Some((id, store)) => store.len(*id),
                        None => f.data.len,
                    };
                    let (mtime, ctime) = f.settled();
                    FsNode {
                        size,
                        mtime: mtime.sec,
                        mtime_nsec: mtime.nsec,
                        ctime: Some((ctime.sec, ctime.nsec)),
                        ..node(path, "file", &f.meta, f.mode)
                    }
                }
            });
        }
        Ok((out, self.next_inode))
    }

    /// Hand each page file `ino` holds to `f` (page index, contents); the
    /// pages it doesn't hold are holes.
    pub fn snapshot_pages(&self, ino: u64, mut f: impl FnMut(u64, &[u8])) {
        if let Some(file) = self.files.get(&ino) {
            for (idx, page) in &file.data.pages {
                let mut buf = [0; PAGE as usize];
                page.read(0, &mut buf);
                f(*idx, &buf);
            }
        }
    }

    /// A tmpfs holding the snapshot's `nodes` (as [`Self::snapshot_nodes`]
    /// gave them), its files empty of data until
    /// [`Self::restore_file_data`] fills them.
    pub fn from_snapshot(
        nodes: &[crate::snapshot::image::FsNode],
        next_inode: u64,
    ) -> Result<Self, String> {
        let mut fs = Self::new();
        fs.nodes.clear();
        // A snapshot from before these were kept has whole seconds, no
        // status-change time (it was reported as the modification time), no
        // birth time and no flags. One from anywhere may say anything:
        // nanoseconds stay under a second, and the flags are those a tmpfs
        // keeps.
        let time = |sec: i64, nsec: u32| Time::new(sec, nsec.min(999_999_999));
        let meta = |n: &crate::snapshot::image::FsNode| {
            let mtime = time(n.mtime, n.mtime_nsec);
            Meta {
                inode: n.ino,
                uid: n.uid,
                gid: n.gid,
                atime: time(n.atime, n.atime_nsec),
                mtime,
                ctime: n.ctime.map_or(mtime, |(s, ns)| time(s, ns)),
                btime: n.btime.map(|(s, ns)| time(s, ns)),
                flags: n.flags & flags::TMPFS_MODIFIABLE,
                bsd_flags: n.bsd_flags,
                seen: false,
                xattrs: n
                    .xattrs
                    .iter()
                    .map(|(k, v)| (k.clone(), v.0.clone()))
                    .collect(),
            }
        };
        for n in nodes {
            let node = match n.kind.as_str() {
                "dir" => Node::Dir {
                    meta: meta(n),
                    mode: n.mode,
                    subdirs: 0,
                },
                "fifo" | "socket" | "chardev" | "blockdev" | "symlink" => {
                    let special = fs.specials.entry(n.ino).or_insert_with(|| Special {
                        meta: meta(n),
                        what: if n.kind == "symlink" {
                            What::Symlink {
                                target: n.target.clone(),
                            }
                        } else {
                            let kind = match n.kind.as_str() {
                                "socket" => S_IFSOCK,
                                "chardev" => S_IFCHR,
                                "blockdev" => S_IFBLK,
                                _ => S_IFIFO,
                            };
                            What::Node {
                                mode: kind | (n.mode & 0o7777),
                                rdev: n.rdev,
                            }
                        },
                        links: 0,
                    });
                    special.links += 1;
                    Node::Special { ino: n.ino }
                }
                "file" => {
                    if let Some(f) = fs.files.get_mut(&n.ino) {
                        f.links += 1;
                    } else {
                        fs.files.insert(
                            n.ino,
                            FileData {
                                meta: meta(n),
                                data: Contents {
                                    len: n.size,
                                    ..Contents::default()
                                },
                                paged: None,
                                mode: n.mode,
                                links: 1,
                                quota: fs.quota.clone(),
                            },
                        );
                    }
                    Node::File { ino: n.ino }
                }
                other => return Err(format!("a tmpfs node of kind `{other}`")),
            };
            fs.nodes.insert(n.path.clone(), node);
        }
        if !matches!(fs.nodes.get(""), Some(Node::Dir { .. })) {
            return Err("a tmpfs without a root directory".into());
        }
        let dirs: Vec<String> = fs
            .nodes
            .iter()
            .filter(|(k, n)| !k.is_empty() && matches!(n, Node::Dir { .. }))
            .map(|(k, _)| k.clone())
            .collect();
        for dir in dirs {
            fs.count_subdir(Self::parent_of(&dir), 1);
        }
        // (One at the end of its range would overflow at the next file.)
        if next_inode > u64::MAX / 2 {
            return Err("a tmpfs whose inode counter has run out".into());
        }
        fs.next_inode = next_inode.max(2);
        Ok(fs)
    }

    /// Put a snapshot's pages of file `ino` back, from byte `offset` (a page
    /// boundary): whole pages, the last one possibly short.
    pub fn restore_file_data(&mut self, ino: u64, offset: u64, data: &[u8]) -> Result<(), String> {
        let file = self
            .files
            .get_mut(&ino)
            .ok_or_else(|| format!("data for tmpfs inode {ino}, which it doesn't have"))?;
        if !offset.is_multiple_of(PAGE) {
            return Err("unaligned tmpfs file data".into());
        }
        for (i, chunk) in data.chunks(PAGE as usize).enumerate() {
            let Some(mut page) = new_page(None) else {
                return Err("out of memory restoring a tmpfs file".into());
            };
            page.write(0, chunk);
            file.data.pages.insert(offset / PAGE + i as u64, page);
        }
        Ok(())
    }

    /// The files whose contents are in the page store: inode, id there.
    #[must_use]
    pub fn paged_files(&self) -> Vec<(u64, u64)> {
        self.files
            .iter()
            .filter_map(|(&ino, f)| f.paged.as_ref().map(|(id, _)| (ino, *id)))
            .collect()
    }

    /// Whether it keeps its files' contents in a page store (shared memory).
    #[must_use]
    pub fn is_shmem(&self) -> bool {
        self.shmem
    }

    /// A shared-memory tmpfs holding a snapshot's `nodes` (see
    /// [`Self::from_snapshot`]); its files' contents are given back with
    /// [`Self::restore_paged`] once it has its page store.
    pub fn shmem_from_snapshot(
        nodes: &[crate::snapshot::image::FsNode],
        next_inode: u64,
    ) -> Result<Self, String> {
        let mut fs = Self::from_snapshot(nodes, next_inode)?;
        fs.shmem = true;
        Ok(fs)
    }

    /// File `ino`'s contents are page-store object `id` (a restored
    /// shared-memory file's).
    pub fn restore_paged(&mut self, ino: u64, id: u64) -> Result<(), String> {
        let store = self
            .pages
            .clone()
            .ok_or("a shared-memory tmpfs without its page store")?;
        let f = self
            .files
            .get_mut(&ino)
            .ok_or_else(|| format!("no shared-memory file of inode {ino}"))?;
        f.paged = Some((id, store));
        Ok(())
    }

    /// Whether it holds nothing but its (untouched) root directory.
    pub(crate) fn is_pristine(&self) -> bool {
        self.nodes.len() == 1 && self.files.is_empty()
    }

    fn alloc_inode(&mut self) -> u64 {
        let i = self.next_inode;
        self.next_inode += 1;
        i
    }

    /// A fresh `Meta` for a node being made at `now` in the directory with
    /// flags `dir_flags`: owned by root, every timestamp `now`.
    fn new_meta(&mut self, now: Time, dir_flags: u32) -> Meta {
        Meta::new(self.alloc_inode(), now, dir_flags)
    }

    /// Whether a name may be made at `rel`, whose parent is a directory
    /// ([`Self::require_parent`]): not in an immutable one. The parent's
    /// flags.
    fn may_create_in(&self, rel: &str) -> io::Result<u32> {
        let dir = self.dir_flags(rel);
        flags::may_create(dir)?;
        Ok(dir)
    }

    /// The flags of `rel`'s parent directory.
    fn dir_flags(&self, rel: &str) -> u32 {
        self.meta_of(Self::parent_of(rel)).map_or(0, |m| m.flags)
    }

    /// A name was made in or removed from `rel`'s parent directory at `now`.
    fn dir_changed(&mut self, rel: &str, now: Time) {
        if let Some(Node::Dir { meta, .. }) = self.nodes.get_mut(Self::parent_of(rel)) {
            meta.modified(now);
        }
    }

    /// Create a fresh regular-file inode with one link and return its number.
    fn new_file(&mut self, mode: u32, now: Time, dir_flags: u32) -> u64 {
        let meta = self.new_meta(now, dir_flags);
        let ino = meta.inode;
        let paged = self
            .pages
            .as_ref()
            .and_then(|store| Some((store.create()?, Arc::clone(store))));
        self.files.insert(
            ino,
            FileData {
                meta,
                data: Contents {
                    #[cfg(any(unix, nixvm_linux))]
                    pool: self.pool.clone(),
                    ..Contents::default()
                },
                paged,
                mode,
                links: 1,
                quota: self.quota.clone(),
            },
        );
        ino
    }

    /// Make a symlink, FIFO, socket or device node of one name, `rel`.
    fn new_special(&mut self, rel: &str, meta: Meta, what: What) -> io::Result<()> {
        let ino = meta.inode;
        let special = Special {
            meta,
            what,
            links: 1,
        };
        let cost = special.cost();
        if !self.quota.try_charge(cost) {
            return Err(enospc());
        }
        if let Err(e) = self.insert_node(rel, Node::Special { ino }) {
            self.quota.release(cost);
            return Err(e);
        }
        self.specials.insert(ino, special);
        Ok(())
    }

    /// Make a [`What::Node`] at `rel`.
    fn make_node(&mut self, rel: &str, mode: u32, rdev: u64) -> io::Result<()> {
        self.require_parent(rel)?;
        if self.nodes.contains_key(rel) {
            return Err(eexist());
        }
        let dir = self.may_create_in(rel)?;
        let now = Time::now();
        let meta = self.new_meta(now, dir);
        let mode = mode & (S_IFMT | 0o7777);
        self.new_special(rel, meta, What::Node { mode, rdev })?;
        self.dir_changed(rel, now);
        Ok(())
    }

    /// The device node at `rel`, if it is one: its type and number.
    fn device(&self, rel: &str) -> Option<(NodeKind, u64)> {
        let Node::Special { ino } = self.nodes.get(rel)? else {
            return None;
        };
        let s = self.specials.get(ino)?;
        match (s.kind(), &s.what) {
            (k @ (NodeKind::CharDevice | NodeKind::BlockDevice), What::Node { rdev, .. }) => {
                Some((k, *rdev))
            }
            _ => None,
        }
    }

    /// The metadata of the node at `rel` (a directory's own, any other's in
    /// its inode).
    fn meta_of(&self, rel: &str) -> Option<&Meta> {
        match self.nodes.get(rel)? {
            Node::Dir { meta, .. } => Some(meta),
            Node::Special { ino } => self.specials.get(ino).map(|s| &s.meta),
            Node::File { ino } => self.files.get(ino).map(|f| &f.meta),
        }
    }

    fn meta_of_mut(&mut self, rel: &str) -> Option<&mut Meta> {
        match self.nodes.get_mut(rel)? {
            Node::Dir { meta, .. } => Some(meta),
            Node::Special { ino } => self.specials.get_mut(ino).map(|s| &mut s.meta),
            Node::File { ino } => self.files.get_mut(ino).map(|f| {
                f.settle();
                &mut f.meta
            }),
        }
    }

    /// The regular file named `rel`, if it is one.
    fn file_mut(&mut self, rel: &str) -> Option<&mut FileData> {
        match self.nodes.get(rel)? {
            Node::File { ino } => {
                let f = self.files.get_mut(ino)?;
                f.settle();
                Some(f)
            }
            _ => None,
        }
    }

    /// What the path entry `rel` holding `node` costs. What isn't a
    /// directory's belongs to its inode (see [`FileData::cost`],
    /// [`Special::cost`]).
    fn node_cost(rel: &str, node: &Node) -> u64 {
        let contents = match node {
            Node::File { .. } | Node::Special { .. } => 0,
            Node::Dir { meta, .. } => xattr_cost(meta),
        };
        NODE_OVERHEAD + rel.len() as u64 + contents
    }

    /// Add the path entry `rel`, if the quota has room for it.
    fn insert_node(&mut self, rel: &str, node: Node) -> io::Result<()> {
        if !self.quota.try_charge(Self::node_cost(rel, &node)) {
            return Err(enospc());
        }
        if matches!(node, Node::Dir { .. }) {
            self.count_subdir(Self::parent_of(rel), 1);
        }
        self.nodes.insert(rel.to_string(), node);
        Ok(())
    }

    /// A directory came to (`by` 1) or left (-1) directory `parent`.
    fn count_subdir(&mut self, parent: &str, by: i32) {
        if let Some(Node::Dir { subdirs, .. }) = self.nodes.get_mut(parent) {
            *subdirs = subdirs.saturating_add_signed(by);
        }
    }

    /// Every entry under directory `rel`, at any depth, in path order: the
    /// keys starting with `rel/`, which sort together (`0` is the character
    /// after `/`).
    fn subtree(&self, rel: &str) -> std::collections::btree_map::Range<'_, String, Node> {
        self.nodes.range(Self::subtree_bounds(rel))
    }

    /// The key range [`Self::subtree`] reads.
    fn subtree_bounds(rel: &str) -> (std::ops::Bound<String>, std::ops::Bound<String>) {
        use std::ops::Bound::{Excluded, Included, Unbounded};
        if rel.is_empty() {
            // Everything but the root itself, the smallest key.
            (Excluded(String::new()), Unbounded)
        } else {
            (Included(format!("{rel}/")), Excluded(format!("{rel}0")))
        }
    }

    /// Whether directory `rel` holds nothing.
    fn dir_is_empty(&self, rel: &str) -> bool {
        self.subtree(rel).next().is_none()
    }

    /// Drop the path entry `rel`, releasing its inode when it was the last
    /// name.
    fn remove_entry(&mut self, rel: &str) {
        let Some(node) = self.nodes.remove(rel) else {
            return;
        };
        self.quota.release(Self::node_cost(rel, &node));
        if matches!(node, Node::Dir { .. }) {
            self.count_subdir(Self::parent_of(rel), -1);
        }
        match node {
            Node::Dir { .. } => {}
            Node::File { ino } => {
                if let Some(f) = self.files.get_mut(&ino) {
                    f.links -= 1;
                    if f.links == 0 {
                        self.files.remove(&ino);
                    }
                }
            }
            Node::Special { ino } => {
                if let Some(s) = self.specials.get_mut(&ino) {
                    s.links -= 1;
                    if s.links == 0 {
                        self.quota.release(s.cost());
                        self.specials.remove(&ino);
                    }
                }
            }
        }
    }

    /// The mount-relative parent path of `rel` (`""` for a top-level entry).
    fn parent_of(rel: &str) -> &str {
        match rel.rfind('/') {
            Some(i) => &rel[..i],
            None => "",
        }
    }

    fn base_name(rel: &str) -> &str {
        match rel.rfind('/') {
            Some(i) => &rel[i + 1..],
            None => rel,
        }
    }

    /// What `readdir` says of the entry at `path`.
    fn dir_entry(&self, path: &str, node: &Node) -> DirEntry {
        let (kind, inode) = match node {
            Node::Dir { meta, .. } => (NodeKind::Dir, meta.inode),
            Node::File { ino } => (NodeKind::File, *ino),
            Node::Special { ino } => {
                let kind = self.specials.get(ino).map(Special::kind);
                (kind.unwrap_or(NodeKind::Fifo), *ino)
            }
        };
        DirEntry {
            name: Self::base_name(path).to_string(),
            kind,
            inode,
        }
    }

    /// `ENOTDIR` if any proper ancestor of `rel` exists but is not a directory
    /// (e.g. resolving `a/b/c` where `a` is a regular file). Missing ancestors
    /// are not an error here — the caller decides whether that's `ENOENT`.
    fn ancestors_are_dirs(&self, rel: &str) -> io::Result<()> {
        let parent = Self::parent_of(rel);
        if parent.is_empty() {
            return Ok(());
        }
        let mut prefix = String::new();
        for c in parent.split('/') {
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(c);
            match self.nodes.get(&prefix) {
                Some(Node::Dir { .. }) | None => {}
                Some(_) => return Err(enotdir()),
            }
        }
        Ok(())
    }

    /// Fail unless the parent directory of `rel` exists and is a directory:
    /// `ENOTDIR` if a component along the way is a non-directory, otherwise
    /// `ENOENT` if the immediate parent is missing.
    fn require_parent(&self, rel: &str) -> io::Result<()> {
        self.ancestors_are_dirs(rel)?;
        match self.nodes.get(Self::parent_of(rel)) {
            Some(Node::Dir { .. }) => Ok(()),
            Some(_) => Err(enotdir()),
            None => Err(enoent()),
        }
    }
}

fn enoent() -> io::Error {
    io::Error::from_raw_os_error(2)
}
fn enospc() -> io::Error {
    io::Error::from_raw_os_error(28)
}
fn efbig() -> io::Error {
    io::Error::from_raw_os_error(27)
}
fn eperm() -> io::Error {
    io::Error::from_raw_os_error(1)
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
fn enotempty() -> io::Error {
    io::Error::from_raw_os_error(39)
}
fn eopnotsupp() -> io::Error {
    io::Error::from_raw_os_error(95)
}
fn enxio() -> io::Error {
    io::Error::from_raw_os_error(6)
}
fn enodata() -> io::Error {
    io::Error::from_raw_os_error(61)
}

impl MountFs for TmpFs {
    #[cfg(any(unix, nixvm_linux))]
    fn attach_tmp_pool(&mut self, pool: &Arc<TmpPool>) {
        self.share_files(pool);
    }

    fn attach_pages(&mut self, store: &Arc<dyn PageStore>) {
        if self.shmem && self.pages.is_none() {
            self.pages = Some(Arc::clone(store));
        }
    }

    fn shm_tmpfs(&self) -> Option<&TmpFs> {
        self.shmem.then_some(self)
    }

    fn shm_tmpfs_mut(&mut self) -> Option<&mut TmpFs> {
        if self.shmem { Some(self) } else { None }
    }

    fn page_id(&mut self, rel: &str) -> Option<u64> {
        match self.nodes.get(rel)? {
            Node::File { ino } => self.files.get(ino)?.paged.as_ref().map(|(id, _)| *id),
            _ => None,
        }
    }

    fn attach_quota(&mut self, quota: &Arc<Quota>) {
        let nodes: u64 = self
            .nodes
            .iter()
            .map(|(k, n)| Self::node_cost(k, n))
            .chain(self.specials.values().map(Special::cost))
            .sum();
        self.quota.release(nodes);
        quota.force_charge(nodes);
        for f in self.files.values_mut() {
            f.quota.release(f.cost());
            quota.force_charge(f.cost());
            f.quota = quota.clone();
        }
        self.quota = quota.clone();
    }

    fn read_only(&self) -> bool {
        false
    }

    fn snapshot_ref(&self) -> Option<super::SnapRef<'_>> {
        // A shared-memory one's files live in guest memory (see `shmem`).
        (!self.shmem || self.files.is_empty()).then_some(super::SnapRef::Tmpfs(self))
    }

    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        let node = self.nodes.get(rel)?;
        let (mut blocks, mut rdev) = (None, 0);
        let (kind, mode, size, nlink) = match node {
            // Directory hard-link count: "." plus ".." plus one ".." per
            // immediate subdirectory (the standard Unix accounting).
            Node::Dir { mode, subdirs, .. } => {
                (NodeKind::Dir, S_IFDIR | mode, 0, subdirs.saturating_add(2))
            }
            Node::File { ino } => {
                let f = self.files.get(ino)?;
                let (size, pages) = match &f.paged {
                    Some((id, store)) => (store.len(*id), store.resident(*id)),
                    None => (f.data.len, f.data.pages.len() as u64),
                };
                blocks = Some(pages * (PAGE / 512));
                (NodeKind::File, S_IFREG | (f.mode & 0o7777), size, f.links)
            }
            Node::Special { ino } => {
                let s = self.specials.get(ino)?;
                let (mode, size) = match &s.what {
                    What::Node { mode, rdev: dev } => {
                        rdev = *dev;
                        (*mode, 0)
                    }
                    What::Symlink { target } => (S_IFLNK | 0o777, target.len() as u64),
                };
                (s.kind(), mode, size, s.links)
            }
        };
        let meta = self.meta_of_mut(rel)?;
        // The times have been seen: the next change shows a later one.
        meta.seen = true;
        Some(Attrs {
            kind,
            size,
            mode,
            uid: meta.uid,
            gid: meta.gid,
            atime: meta.atime,
            mtime: meta.mtime,
            ctime: meta.ctime,
            btime: meta.btime,
            flags: meta.flags,
            keeps_flags: true,
            bsd_flags: meta.bsd_flags,
            inode: meta.inode,
            nlink,
            rdev,
            dev: 0,
            blocks,
        })
    }

    fn seek_data(&mut self, rel: &str, off: u64, size: u64, hole: bool) -> io::Result<u64> {
        let f = match self.nodes.get(rel) {
            Some(Node::File { ino }) => self.files.get(ino).ok_or_else(enoent)?,
            Some(_) => return Err(einval()),
            None => return Err(enoent()),
        };
        if f.paged.is_some() {
            // Shared memory: its pages are the store's, which keeps no map
            // of its holes to ask; everything is data.
            return Ok(if hole { size } else { off });
        }
        f.data.seek(off, hole).ok_or_else(enxio)
    }

    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        match self.nodes.get(rel) {
            Some(Node::File { ino }) => {
                let f = self.files.get(ino).ok_or_else(enoent)?;
                if let Some((id, store)) = &f.paged {
                    return Ok(store.read(*id, off, buf));
                }
                Ok(f.data.read(off, buf))
            }
            Some(_) => match self.device(rel) {
                Some(dev) => read_device(dev, buf),
                None => Err(eisdir()),
            },
            None => Err(enoent()),
        }
    }

    fn read_accessed(
        &mut self,
        rel: &str,
        off: u64,
        buf: &mut [u8],
        atime: Atime,
    ) -> io::Result<usize> {
        match self.nodes.get(rel) {
            Some(Node::File { ino }) => {
                let f = self.files.get_mut(ino).ok_or_else(enoent)?;
                f.settle();
                f.meta.read(atime);
                if let Some((id, store)) = &f.paged {
                    return Ok(store.read(*id, off, buf));
                }
                Ok(f.data.read(off, buf))
            }
            _ => self.read_at(rel, off, buf),
        }
    }

    fn accessed(&mut self, rel: &str, atime: Atime) {
        if let Some(meta) = self.meta_of_mut(rel) {
            meta.read(atime);
        }
    }

    fn get_flags(&mut self, rel: &str) -> io::Result<u32> {
        Ok(self.meta_of(rel).ok_or_else(enoent)?.flags)
    }

    /// As `shmem_fileattr_set`: only the flags tmpfs has can be set (any
    /// other is `EOPNOTSUPP`), and the change is a status change.
    fn set_flags(&mut self, rel: &str, new: u32, bsd: Option<u32>) -> io::Result<()> {
        if new & !flags::TMPFS_MODIFIABLE != 0 {
            return Err(eopnotsupp());
        }
        let meta = self.meta_of_mut(rel).ok_or_else(enoent)?;
        meta.flags = (meta.flags & !flags::TMPFS_MODIFIABLE) | new;
        if let Some(bsd) = bsd {
            meta.bsd_flags = bsd;
        }
        meta.changed(Time::now());
        Ok(())
    }

    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        match self.nodes.get(rel) {
            Some(Node::Dir { .. }) => {}
            Some(_) => return Err(enotdir()),
            None => return Err(enoent()),
        }
        // The names directly in `rel`: what follows `rel/` in a key, when
        // that is one component. A longer key is inside a subdirectory, all
        // of which the scan then steps over.
        let base = if rel.is_empty() { 0 } else { rel.len() + 1 };
        let (mut from, end) = Self::subtree_bounds(rel);
        let mut out = Vec::new();
        'scan: loop {
            for (path, node) in self.nodes.range((from.clone(), end.clone())) {
                if let Some(i) = path[base..].find('/') {
                    from = std::ops::Bound::Included(format!("{}0", &path[..base + i]));
                    continue 'scan;
                }
                out.push(self.dir_entry(path, node));
            }
            break;
        }
        Ok(out)
    }

    fn write_at(&mut self, rel: &str, off: u64, buf: &[u8]) -> io::Result<usize> {
        match self.nodes.get(rel) {
            Some(Node::File { .. }) => {
                let f = self.file_mut(rel).ok_or_else(enoent)?;
                if let Some((id, store)) = &f.paged {
                    off.checked_add(buf.len() as u64)
                        .filter(|&end| end <= MAX_FILE_SIZE)
                        .ok_or_else(efbig)?;
                    store.write(*id, off, buf)?;
                    f.meta.modified(Time::now());
                    return Ok(buf.len());
                }
                off.checked_add(buf.len() as u64)
                    .filter(|&end| end <= MAX_FILE_SIZE)
                    .ok_or_else(efbig)?;
                f.data.write(off, buf, &f.quota)?;
                f.meta.modified(Time::now());
                Ok(buf.len())
            }
            Some(_) => match self.device(rel) {
                Some(dev) => write_device(dev, buf.len()),
                None => Err(eisdir()),
            },
            None => Err(enoent()),
        }
    }

    fn create(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.require_parent(rel)?;
        if self.nodes.contains_key(rel) {
            return Err(eexist());
        }
        let dir = self.may_create_in(rel)?;
        let now = Time::now();
        let ino = self.new_file(mode, now, dir);
        if let Err(e) = self.insert_node(rel, Node::File { ino }) {
            self.files.remove(&ino);
            return Err(e);
        }
        self.dir_changed(rel, now);
        Ok(())
    }

    fn mkdir(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.require_parent(rel)?;
        if self.nodes.contains_key(rel) {
            return Err(eexist());
        }
        let dir = self.may_create_in(rel)?;
        let now = Time::now();
        let meta = self.new_meta(now, dir);
        let mode = mode & 0o7777;
        self.insert_node(
            rel,
            Node::Dir {
                meta,
                mode,
                subdirs: 0,
            },
        )?;
        self.dir_changed(rel, now);
        Ok(())
    }

    fn mknod(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        // A type of 0 means a regular file (mknod(2) semantics); device nodes
        // report EPERM, matching an unprivileged mknod.
        match mode & S_IFMT {
            S_IFIFO | S_IFSOCK => return self.make_node(rel, mode, 0),
            0 | S_IFREG => {}
            _ => return Err(eperm()),
        }
        self.require_parent(rel)?;
        if self.nodes.contains_key(rel) {
            return Err(eexist());
        }
        let dir = self.may_create_in(rel)?;
        let now = Time::now();
        let ino = self.new_file(mode & 0o7777, now, dir);
        if let Err(e) = self.insert_node(rel, Node::File { ino }) {
            self.files.remove(&ino);
            return Err(e);
        }
        self.dir_changed(rel, now);
        Ok(())
    }

    fn mkdev(&mut self, rel: &str, mode: u32, rdev: u64) -> io::Result<()> {
        match mode & S_IFMT {
            S_IFCHR | S_IFBLK => self.make_node(rel, mode, rdev),
            _ => Err(einval()),
        }
    }

    fn unlink(&mut self, rel: &str) -> io::Result<()> {
        self.ancestors_are_dirs(rel)?;
        match self.nodes.get(rel) {
            Some(Node::Dir { .. }) => Err(eisdir()),
            Some(_) => {
                let victim = self.meta_of(rel).map_or(0, |m| m.flags);
                flags::may_delete(self.dir_flags(rel), victim)?;
                // The file lost a name (a status change, for whoever still
                // has it open or linked), the directory an entry.
                let now = Time::now();
                if let Some(meta) = self.meta_of_mut(rel) {
                    meta.changed(now);
                }
                self.remove_entry(rel);
                self.dir_changed(rel, now);
                Ok(())
            }
            None => Err(enoent()),
        }
    }

    fn rmdir(&mut self, rel: &str) -> io::Result<()> {
        self.ancestors_are_dirs(rel)?;
        match self.nodes.get(rel) {
            Some(Node::Dir { .. }) => {}
            Some(_) => return Err(enotdir()),
            None => return Err(enoent()),
        }
        // Whether it may go is asked before whether it is empty
        // (`may_delete` in `vfs_rmdir`).
        let victim = self.meta_of(rel).map_or(0, |m| m.flags);
        flags::may_delete(self.dir_flags(rel), victim)?;
        if !self.dir_is_empty(rel) {
            return Err(io::Error::from_raw_os_error(39)); // ENOTEMPTY
        }
        self.remove_entry(rel);
        self.dir_changed(rel, Time::now());
        Ok(())
    }

    fn truncate(&mut self, rel: &str, len: u64) -> io::Result<()> {
        match self.nodes.get(rel) {
            Some(Node::File { .. }) => {
                let f = self.file_mut(rel).ok_or_else(enoent)?;
                if let Some((id, store)) = &f.paged {
                    if len > MAX_FILE_SIZE {
                        return Err(efbig());
                    }
                    store.set_len(*id, len)?;
                    f.meta.modified(Time::now());
                    return Ok(());
                }
                if len > MAX_FILE_SIZE {
                    return Err(efbig());
                }
                f.data.set_len(len, &f.quota);
                f.meta.modified(Time::now());
                Ok(())
            }
            Some(Node::Dir { .. }) => Err(eisdir()),
            Some(_) => Err(einval()),
            None => Err(enoent()),
        }
    }

    fn allocate(&mut self, rel: &str, off: u64, len: u64) -> io::Result<()> {
        let f = self.file_mut(rel).ok_or_else(enoent)?;
        if f.paged.is_some() {
            return Err(eopnotsupp());
        }
        let end = off
            .checked_add(len)
            .filter(|&end| end <= MAX_FILE_SIZE)
            .ok_or_else(efbig)?;
        f.data.allocate(off, end, &f.quota)?;
        // As `shmem_fallocate`: a modification, even of nothing visible.
        f.meta.modified(Time::now());
        Ok(())
    }

    fn punch_hole(&mut self, rel: &str, off: u64, len: u64) -> io::Result<()> {
        let f = self.file_mut(rel).ok_or_else(enoent)?;
        if f.paged.is_some() {
            return Err(eopnotsupp());
        }
        f.data.punch(off, off.saturating_add(len), &f.quota);
        f.meta.modified(Time::now());
        Ok(())
    }

    fn set_mode(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        flags::may_change(self.meta_of(rel).ok_or_else(enoent)?.flags)?;
        match self.nodes.get_mut(rel) {
            // Symlinks have no mode of their own.
            Some(Node::File { ino }) => {
                let ino = *ino;
                if let Some(f) = self.files.get_mut(&ino) {
                    f.mode = (f.mode & !0o7777) | (mode & 0o7777);
                }
            }
            Some(Node::Dir { mode: m, .. }) => *m = (*m & !0o7777) | (mode & 0o7777),
            Some(Node::Special { ino }) => match self.specials.get_mut(ino).map(|s| &mut s.what) {
                Some(What::Node { mode: m, .. }) => *m = (*m & !0o7777) | (mode & 0o7777),
                _ => return Ok(()),
            },
            None => return Err(enoent()),
        }
        if let Some(meta) = self.meta_of_mut(rel) {
            meta.changed(Time::now());
        }
        Ok(())
    }

    /// As `notify_change` for `utimensat`: explicit times need a file that
    /// is neither immutable nor append-only, "now" for both only one that
    /// isn't immutable; setting either is a status change.
    fn set_times(&mut self, rel: &str, atime: SetTime, mtime: SetTime) -> io::Result<()> {
        let meta = self.meta_of_mut(rel).ok_or_else(enoent)?;
        if (atime, mtime) == (SetTime::Now, SetTime::Now) {
            flags::may_touch(meta.flags)?;
        } else {
            flags::may_change(meta.flags)?;
        }
        let now = meta.changed(Time::now());
        let apply = |slot: &mut Time, t: SetTime| match t {
            SetTime::Omit => {}
            SetTime::Now => *slot = now,
            SetTime::Set { sec, nsec } => *slot = Time::new(sec, nsec.clamp(0, 999_999_999) as u32),
        };
        apply(&mut meta.atime, atime);
        apply(&mut meta.mtime, mtime);
        // A store after this is after these times.
        if let Some((id, store)) = self.file_mut(rel).and_then(|f| f.paged.as_ref()) {
            store.rearm(*id);
        }
        Ok(())
    }

    fn set_owner(&mut self, rel: &str, uid: Option<u32>, gid: Option<u32>) -> io::Result<()> {
        let meta = self.meta_of_mut(rel).ok_or_else(enoent)?;
        flags::may_change(meta.flags)?;
        if let Some(u) = uid {
            meta.uid = u;
        }
        if let Some(g) = gid {
            meta.gid = g;
        }
        meta.changed(Time::now());
        Ok(())
    }

    fn getxattr(&mut self, rel: &str, name: &str) -> io::Result<Vec<u8>> {
        let meta = self.meta_of(rel).ok_or_else(enoent)?;
        meta.xattrs.get(name).cloned().ok_or_else(enodata)
    }

    fn setxattr(&mut self, rel: &str, name: &str, value: &[u8]) -> io::Result<()> {
        let quota = self.quota.clone();
        let meta = self.meta_of_mut(rel).ok_or_else(enoent)?;
        flags::may_change(meta.flags)?;
        let new_cost = (name.len() + value.len()) as u64 + NODE_OVERHEAD;
        if !quota.try_charge(new_cost) {
            return Err(enospc());
        }
        if let Some(old) = meta.xattrs.insert(name.to_string(), value.to_vec()) {
            quota.release((name.len() + old.len()) as u64 + NODE_OVERHEAD);
        }
        meta.changed(Time::now());
        Ok(())
    }

    fn listxattr(&mut self, rel: &str) -> io::Result<Vec<String>> {
        let meta = self.meta_of(rel).ok_or_else(enoent)?;
        Ok(meta.xattrs.keys().cloned().collect())
    }

    fn removexattr(&mut self, rel: &str, name: &str) -> io::Result<()> {
        let quota = self.quota.clone();
        let meta = self.meta_of_mut(rel).ok_or_else(enoent)?;
        flags::may_change(meta.flags)?;
        let old = meta.xattrs.remove(name).ok_or_else(enodata)?;
        quota.release((name.len() + old.len()) as u64 + NODE_OVERHEAD);
        meta.changed(Time::now());
        Ok(())
    }

    fn symlink(&mut self, target: &str, linkpath: &str) -> io::Result<()> {
        self.require_parent(linkpath)?;
        if self.nodes.contains_key(linkpath) {
            return Err(eexist());
        }
        let dir = self.may_create_in(linkpath)?;
        let now = Time::now();
        let meta = self.new_meta(now, dir);
        self.new_special(
            linkpath,
            meta,
            What::Symlink {
                target: target.to_string(),
            },
        )?;
        self.dir_changed(linkpath, now);
        Ok(())
    }

    /// Reading a link's target is an access to it (`touch_atime` in
    /// `vfs_readlink`): the kernel says so with [`Self::accessed`].
    fn readlink(&mut self, rel: &str) -> io::Result<String> {
        match self.nodes.get(rel) {
            Some(Node::Special { ino }) => match self.specials.get(ino).map(|s| &s.what) {
                Some(What::Symlink { target }) => Ok(target.clone()),
                _ => Err(einval()),
            },
            Some(_) => Err(einval()),
            None => Err(enoent()),
        }
    }

    /// A real hard link: `new_rel` names the same inode as `old_rel`,
    /// whatever it is but a directory (`EPERM`, as on Linux).
    fn link(&mut self, old_rel: &str, new_rel: &str) -> io::Result<()> {
        let node = match self.nodes.get(old_rel) {
            Some(Node::File { ino }) => Node::File { ino: *ino },
            Some(Node::Special { ino }) => Node::Special { ino: *ino },
            Some(Node::Dir { .. }) => return Err(eperm()),
            None => return Err(enoent()),
        };
        self.require_parent(new_rel)?;
        if self.nodes.contains_key(new_rel) {
            return Err(eexist());
        }
        // As `vfs_link`: not to an immutable or append-only file.
        flags::may_change(self.meta_of(old_rel).map_or(0, |m| m.flags))?;
        self.may_create_in(new_rel)?;
        self.insert_node(new_rel, node)?;
        let links = match self.nodes.get(new_rel) {
            Some(Node::File { ino }) => self.files.get_mut(ino).map(|f| &mut f.links),
            Some(Node::Special { ino }) => self.specials.get_mut(ino).map(|s| &mut s.links),
            _ => None,
        };
        if let Some(links) = links {
            *links += 1;
        }
        let now = Time::now();
        if let Some(meta) = self.meta_of_mut(new_rel) {
            meta.changed(now);
        }
        self.dir_changed(new_rel, now);
        Ok(())
    }

    fn rename(&mut self, from: &str, to: &str) -> io::Result<()> {
        if from == to {
            return if self.nodes.contains_key(from) {
                Ok(())
            } else {
                Err(enoent())
            };
        }
        let from_is_dir = match self.nodes.get(from) {
            Some(Node::Dir { .. }) => true,
            Some(_) => false,
            None => return Err(enoent()),
        };
        // Renaming one name of a file onto another name of the same file is
        // a successful no-op (POSIX), leaving both names.
        if let (
            Some(Node::File { ino: a } | Node::Special { ino: a }),
            Some(Node::File { ino: b } | Node::Special { ino: b }),
        ) = (self.nodes.get(from), self.nodes.get(to))
            && a == b
        {
            return Ok(());
        }
        // Refuse to move a directory into itself or one of its own
        // descendants (mirrors Linux `rename(2)`'s EINVAL).
        if from_is_dir && (to == from || to.starts_with(&format!("{from}/"))) {
            return Err(einval());
        }
        self.require_parent(to)?;
        // As `vfs_rename`: the old name must be free to go (`may_delete`),
        // and the new one to be replaced or made.
        let moved_flags = self.meta_of(from).map_or(0, |m| m.flags);
        flags::may_delete(self.dir_flags(from), moved_flags)?;
        match self.meta_of(to).map(|m| m.flags) {
            Some(victim) => flags::may_delete(self.dir_flags(to), victim)?,
            None => flags::may_create(self.dir_flags(to))?,
        }
        let now = Time::now();
        if let Some(to_node) = self.nodes.get(to) {
            match (from_is_dir, to_node) {
                // Directory onto directory: only if the destination is empty.
                (true, Node::Dir { .. }) => {
                    if !self.dir_is_empty(to) {
                        return Err(enotempty());
                    }
                }
                // Directory onto a non-directory, or vice versa: cross-type
                // rename is rejected.
                (true, _) => return Err(enotdir()),
                (false, Node::Dir { .. }) => return Err(eisdir()),
                // File/symlink onto an existing file/symlink: replaces it.
                (false, _) => {}
            }
            // What it replaces loses a name.
            if let Some(meta) = self.meta_of_mut(to) {
                meta.changed(now);
            }
            self.remove_entry(to);
        }
        // Move the node itself and, for a directory, every descendant, by
        // rewriting the path prefix.
        let mut moved = vec![from.to_string()];
        if from_is_dir {
            moved.extend(self.subtree(from).map(|(k, _)| k.clone()));
            self.count_subdir(Self::parent_of(from), -1);
            self.count_subdir(Self::parent_of(to), 1);
        }
        for key in moved {
            let node = self.nodes.remove(&key).expect("just collected from nodes");
            let new_key = if key == from {
                to.to_string()
            } else {
                format!("{to}{}", &key[from.len()..])
            };
            // A rename must not fail halfway through a subtree: a longer name
            // is charged even if it goes over, and released when removed.
            self.quota.force_charge(new_key.len() as u64);
            self.quota.release(key.len() as u64);
            self.nodes.insert(new_key, node);
        }
        // Both directories changed, and the node moved (`simple_rename_timestamp`).
        if let Some(meta) = self.meta_of_mut(to) {
            meta.changed(now);
        }
        self.dir_changed(from, now);
        self.dir_changed(to, now);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limited(limit: u64) -> (TmpFs, Arc<Quota>) {
        let mut fs = TmpFs::new();
        let quota = Quota::new(limit);
        fs.attach_quota(&quota);
        (fs, quota)
    }

    fn errno(e: &io::Error) -> i32 {
        e.raw_os_error().unwrap()
    }

    #[test]
    fn a_write_past_the_quota_is_enospc_and_leaves_the_file_alone() {
        let (mut fs, _quota) = limited(1024 * 1024);
        fs.create("f", 0o644).unwrap();
        fs.write_at("f", 0, b"keep").unwrap();
        let big = vec![0u8; 2 * 1024 * 1024];
        assert_eq!(errno(&fs.write_at("f", 0, &big).unwrap_err()), 28);
        assert_eq!(fs.stat("f").unwrap().size, 4);
    }

    #[test]
    fn freeing_a_file_returns_its_quota() {
        let (mut fs, quota) = limited(u64::MAX);
        let baseline = quota.used();
        fs.create("f", 0o644).unwrap();
        fs.write_at("f", 0, &vec![0; 100_000]).unwrap();
        fs.setxattr("f", "user.a", b"value").unwrap();
        fs.link("f", "g").unwrap();
        assert!(quota.used() >= baseline + 100_000);
        fs.unlink("f").unwrap();
        assert!(quota.used() >= baseline + 100_000, "still linked as g");
        fs.unlink("g").unwrap();
        assert_eq!(quota.used(), baseline);
    }

    #[test]
    fn extending_past_the_largest_offset_is_efbig() {
        let (mut fs, _quota) = limited(1024 * 1024);
        fs.create("f", 0o644).unwrap();
        assert_eq!(errno(&fs.truncate("f", u64::MAX).unwrap_err()), 27);
        assert_eq!(errno(&fs.write_at("f", u64::MAX, b"x").unwrap_err()), 27);
        assert_eq!(
            errno(&fs.write_at("f", i64::MAX as u64, b"x").unwrap_err()),
            27
        );
        assert_eq!(fs.stat("f").unwrap().size, 0);
        // Up to it, a byte far out is one page.
        fs.write_at("f", 1 << 62, b"x").unwrap();
        assert_eq!(fs.stat("f").unwrap().size, (1 << 62) + 1);
        assert_eq!(fs.stat("f").unwrap().blocks, Some(8));
    }

    #[test]
    fn a_sparse_file_costs_only_the_pages_written() {
        let (mut fs, quota) = limited(64 * 1024);
        fs.create("f", 0o644).unwrap();
        let start = quota.used();
        // Far past the quota, as a hole: nothing held, as on Linux.
        fs.truncate("f", 8 << 30).unwrap();
        assert_eq!(quota.used(), start);
        let a = fs.stat("f").unwrap();
        assert_eq!((a.size, a.blocks), (8 << 30, Some(0)));
        // Four bytes in the middle: one page; across a page boundary, two.
        fs.write_at("f", 4 << 30, b"abcd").unwrap();
        assert_eq!(quota.used(), start + PAGE);
        fs.write_at("f", (5 << 30) - 2, b"abcd").unwrap();
        assert_eq!(quota.used(), start + 3 * PAGE);
        assert_eq!(fs.stat("f").unwrap().blocks, Some(3 * 8));
        // A hole reads as zeros, around and between what was written.
        let mut buf = [0xffu8; 12];
        assert_eq!(fs.read_at("f", (4 << 30) - 4, &mut buf).unwrap(), 12);
        assert_eq!(&buf, b"\0\0\0\0abcd\0\0\0\0");
        let mut buf = vec![0xffu8; 3 * PAGE as usize];
        fs.read_at("f", 6 << 30, &mut buf).unwrap();
        assert!(buf.iter().all(|&b| b == 0));
        // Rewriting in place holds nothing more.
        fs.write_at("f", 4 << 30, b"ABCD").unwrap();
        assert_eq!(quota.used(), start + 3 * PAGE);
    }

    #[test]
    fn truncating_down_frees_pages_and_zeroes_the_tail() {
        let (mut fs, quota) = limited(u64::MAX);
        fs.create("f", 0o644).unwrap();
        let start = quota.used();
        fs.write_at("f", 0, &vec![7; 1_000_000]).unwrap();
        assert_eq!(quota.used(), start + 1_000_000u64.div_ceil(PAGE) * PAGE);
        fs.truncate("f", 10).unwrap();
        assert_eq!(quota.used(), start + PAGE);
        // Growing again shows zeros past the old end, not the old bytes.
        fs.truncate("f", 100).unwrap();
        assert_eq!(quota.used(), start + PAGE);
        let mut buf = [0xffu8; 100];
        assert_eq!(fs.read_at("f", 0, &mut buf).unwrap(), 100);
        assert_eq!(&buf[..10], &[7; 10]);
        assert!(buf[10..].iter().all(|&b| b == 0));
        fs.truncate("f", 0).unwrap();
        assert_eq!(quota.used(), start);
    }

    #[test]
    fn seek_data_and_hole_find_the_written_pages() {
        let mut fs = TmpFs::new();
        fs.create("f", 0o644).unwrap();
        let size = 10 * PAGE + 100;
        fs.truncate("f", size).unwrap();
        let seek = |fs: &mut TmpFs, off, hole| fs.seek_data("f", off, size, hole);
        // All hole: no data, and the hole is where we are.
        assert_eq!(errno(&seek(&mut fs, 0, false).unwrap_err()), 6);
        assert_eq!(seek(&mut fs, 5, true).unwrap(), 5);
        fs.write_at("f", 3 * PAGE + 1, &[1; 2 * PAGE as usize])
            .unwrap(); // pages 3..=5
        assert_eq!(seek(&mut fs, 0, false).unwrap(), 3 * PAGE);
        assert_eq!(seek(&mut fs, 4 * PAGE + 9, false).unwrap(), 4 * PAGE + 9);
        assert_eq!(seek(&mut fs, 3 * PAGE, true).unwrap(), 6 * PAGE);
        assert_eq!(errno(&seek(&mut fs, 6 * PAGE, false).unwrap_err()), 6);
        // Data in the last page: the next hole is the end of the file.
        fs.write_at("f", size - 1, b"z").unwrap();
        assert_eq!(seek(&mut fs, 6 * PAGE, false).unwrap(), 10 * PAGE);
        assert_eq!(seek(&mut fs, 10 * PAGE, true).unwrap(), size);
    }

    #[test]
    fn a_write_with_room_for_only_part_of_it_changes_nothing() {
        let (mut fs, quota) = limited(64 * 1024);
        fs.create("f", 0o644).unwrap();
        fs.write_at("f", 0, &[1; 100]).unwrap();
        let held = quota.used();
        assert_eq!(
            errno(&fs.write_at("f", 50, &vec![2; 128 * 1024]).unwrap_err()),
            28
        );
        assert_eq!(quota.used(), held);
        let mut buf = [0u8; 101];
        assert_eq!(fs.read_at("f", 0, &mut buf).unwrap(), 100);
        assert!(buf[..100].iter().all(|&b| b == 1));
    }

    #[test]
    fn fallocate_holds_pages_and_punching_frees_them() {
        let (mut fs, quota) = limited(64 * 1024);
        fs.create("f", 0o644).unwrap();
        let start = quota.used();
        // Allocating holds the pages, without changing the size.
        fs.allocate("f", 100, 3 * PAGE).unwrap();
        assert_eq!(quota.used(), start + 4 * PAGE);
        assert_eq!(fs.stat("f").unwrap().size, 0);
        // More than there's room for is ENOSPC, holding nothing more.
        assert_eq!(errno(&fs.allocate("f", 0, 1 << 62).unwrap_err()), 28);
        assert_eq!(errno(&fs.allocate("f", 0, 1 << 63).unwrap_err()), 27);
        assert_eq!(quota.used(), start + 4 * PAGE);
        // A hole punched in written data frees the pages wholly inside it
        // and zeroes the edges of the others.
        fs.write_at("f", 0, &[9; 4 * PAGE as usize]).unwrap();
        fs.punch_hole("f", 10, 2 * PAGE + 20).unwrap();
        assert_eq!(quota.used(), start + 3 * PAGE);
        let mut buf = vec![0u8; 4 * PAGE as usize];
        fs.read_at("f", 0, &mut buf).unwrap();
        let hole = 10..(2 * PAGE + 30) as usize;
        for (i, &b) in buf.iter().enumerate() {
            assert_eq!(b, if hole.contains(&i) { 0 } else { 9 }, "byte {i}");
        }
        assert_eq!(fs.stat("f").unwrap().size, 4 * PAGE);
    }

    #[test]
    fn empty_files_and_directories_cannot_grow_without_bound() {
        let (mut fs, quota) = limited(10_000);
        let mut made = 0;
        let failure = loop {
            match fs.create(&format!("f{made}"), 0o644) {
                Ok(()) => made += 1,
                Err(e) => break e,
            }
        };
        assert_eq!(errno(&failure), 28);
        assert!(made > 0 && quota.used() <= 10_000);
        assert_eq!(errno(&fs.mkdir("d", 0o755).unwrap_err()), 28);
        assert_eq!(errno(&fs.symlink("t", "l").unwrap_err()), 28);
        // Deleting makes room again, and a failed create left no stray inode.
        fs.unlink("f0").unwrap();
        fs.create("again", 0o644).unwrap();
        assert_eq!(fs.files.len(), made);
    }

    #[test]
    fn xattrs_are_charged_and_replacing_one_does_not_leak() {
        let (mut fs, quota) = limited(u64::MAX);
        fs.create("f", 0o644).unwrap();
        let start = quota.used();
        fs.setxattr("f", "user.a", &[0; 1000]).unwrap();
        fs.setxattr("f", "user.a", &[0; 1000]).unwrap();
        assert!(quota.used() >= start + 1000 && quota.used() < start + 2000);
        fs.removexattr("f", "user.a").unwrap();
        assert_eq!(quota.used(), start);
    }

    #[test]
    fn create_write_read_roundtrip() {
        let mut fs = TmpFs::new();
        fs.create("hello.txt", 0o644).unwrap();
        assert_eq!(fs.write_at("hello.txt", 0, b"hi there").unwrap(), 8);
        let mut buf = [0u8; 8];
        assert_eq!(fs.read_at("hello.txt", 0, &mut buf).unwrap(), 8);
        assert_eq!(&buf, b"hi there");
        assert_eq!(fs.stat("hello.txt").unwrap().size, 8);
    }

    #[test]
    fn mkdir_and_readdir() {
        let mut fs = TmpFs::new();
        fs.mkdir("d", 0o755).unwrap();
        fs.create("d/a", 0o644).unwrap();
        fs.create("d/b", 0o644).unwrap();
        fs.create("top", 0o644).unwrap();

        let mut names: Vec<_> = fs
            .readdir("d")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        names.sort();
        assert_eq!(names, vec!["a", "b"]);

        let root: Vec<_> = fs
            .readdir("")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert!(root.contains(&"d".to_string()) && root.contains(&"top".to_string()));
    }

    #[test]
    fn create_needs_parent_and_rejects_dup() {
        let mut fs = TmpFs::new();
        assert!(fs.create("missing/f", 0o644).is_err());
        fs.create("f", 0o644).unwrap();
        assert!(fs.create("f", 0o644).is_err());
    }

    #[test]
    fn rmdir_requires_empty() {
        let mut fs = TmpFs::new();
        fs.mkdir("d", 0o755).unwrap();
        fs.create("d/x", 0o644).unwrap();
        assert!(fs.rmdir("d").is_err());
        fs.unlink("d/x").unwrap();
        fs.rmdir("d").unwrap();
        assert!(fs.stat("d").is_none());
    }

    #[test]
    fn rename_moves_subtree() {
        let mut fs = TmpFs::new();
        fs.mkdir("a", 0o755).unwrap();
        fs.create("a/f", 0o644).unwrap();
        fs.write_at("a/f", 0, b"data").unwrap();
        fs.rename("a", "b").unwrap();
        assert!(fs.stat("a").is_none());
        assert!(fs.stat("b").is_some());
        let mut buf = [0u8; 4];
        fs.read_at("b/f", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"data");
    }

    #[test]
    fn symlink_readlink() {
        let mut fs = TmpFs::new();
        fs.symlink("/target", "link").unwrap();
        assert_eq!(fs.readlink("link").unwrap(), "/target");
        assert_eq!(fs.stat("link").unwrap().kind, NodeKind::Symlink);
    }

    #[test]
    fn rename_over_existing_file_replaces_it() {
        let mut fs = TmpFs::new();
        fs.create("a", 0o644).unwrap();
        fs.write_at("a", 0, b"AAA").unwrap();
        fs.create("b", 0o644).unwrap();
        fs.write_at("b", 0, b"B").unwrap();
        fs.rename("a", "b").unwrap();
        assert!(fs.stat("a").is_none());
        let mut buf = [0u8; 3];
        fs.read_at("b", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"AAA");
    }

    #[test]
    fn rename_dir_onto_empty_dir_succeeds() {
        let mut fs = TmpFs::new();
        fs.mkdir("a", 0o755).unwrap();
        fs.create("a/f", 0o644).unwrap();
        fs.mkdir("b", 0o755).unwrap();
        fs.rename("a", "b").unwrap();
        assert!(fs.stat("a").is_none());
        assert!(fs.stat("b/f").is_some());
    }

    #[test]
    fn rename_dir_onto_nonempty_dir_fails_enotempty() {
        let mut fs = TmpFs::new();
        fs.mkdir("a", 0o755).unwrap();
        fs.mkdir("b", 0o755).unwrap();
        fs.create("b/f", 0o644).unwrap();
        let err = fs.rename("a", "b").unwrap_err();
        assert_eq!(err.raw_os_error(), Some(39)); // ENOTEMPTY
        // Nothing moved.
        assert!(fs.stat("a").is_some());
        assert!(fs.stat("b/f").is_some());
    }

    #[test]
    fn rename_dir_into_own_subtree_fails_einval() {
        let mut fs = TmpFs::new();
        fs.mkdir("a", 0o755).unwrap();
        fs.mkdir("a/b", 0o755).unwrap();
        let err = fs.rename("a", "a/b/c").unwrap_err();
        assert_eq!(err.raw_os_error(), Some(22)); // EINVAL
    }

    #[test]
    fn rename_cross_type_rejected() {
        let mut fs = TmpFs::new();
        fs.mkdir("d", 0o755).unwrap();
        fs.create("f", 0o644).unwrap();
        // Directory onto a file: ENOTDIR.
        assert_eq!(fs.rename("d", "f").unwrap_err().raw_os_error(), Some(20));
        // File onto a directory: EISDIR.
        assert_eq!(fs.rename("f", "d").unwrap_err().raw_os_error(), Some(21));
    }

    #[test]
    fn rmdir_nonempty_fails_enotempty() {
        let mut fs = TmpFs::new();
        fs.mkdir("d", 0o755).unwrap();
        fs.create("d/x", 0o644).unwrap();
        let err = fs.rmdir("d").unwrap_err();
        assert_eq!(err.raw_os_error(), Some(39)); // ENOTEMPTY
    }

    #[test]
    fn mkdir_existing_path_fails_eexist() {
        let mut fs = TmpFs::new();
        fs.mkdir("d", 0o755).unwrap();
        let err = fs.mkdir("d", 0o755).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(17)); // EEXIST
        // Also EEXIST when the existing path is a file, not a dir.
        fs.create("f", 0o644).unwrap();
        assert_eq!(fs.mkdir("f", 0o755).unwrap_err().raw_os_error(), Some(17));
    }

    #[test]
    fn write_updates_mtime() {
        let mut fs = TmpFs::new();
        fs.create("f", 0o644).unwrap();
        let before = fs.stat("f").unwrap();
        fs.write_at("f", 0, b"x").unwrap();
        let after = fs.stat("f").unwrap();
        // It was looked at in between, so the write shows a later time,
        // however fast it came (Linux's multigrain timestamps).
        assert!(after.mtime > before.mtime && after.ctime == after.mtime);
        assert_eq!((after.atime, after.btime), (before.atime, before.btime));
        assert_eq!(before.btime, Some(before.mtime));
    }

    /// Each operation stamps what Linux's tmpfs stamps for it.
    #[test]
    fn operations_update_the_times_linux_updates() {
        let mut fs = TmpFs::new();
        fs.mkdir("d", 0o755).unwrap();
        fs.create("d/f", 0o644).unwrap();
        let look = |fs: &mut TmpFs, p: &str| fs.stat(p).unwrap();
        let (d0, f0) = (look(&mut fs, "d"), look(&mut fs, "d/f"));
        // A chmod, a chown and an xattr change the status time alone.
        for step in 0..3 {
            let before = look(&mut fs, "d/f");
            match step {
                0 => fs.set_mode("d/f", 0o600).unwrap(),
                1 => fs.set_owner("d/f", Some(7), None).unwrap(),
                _ => fs.setxattr("d/f", "user.k", b"v").unwrap(),
            }
            let after = look(&mut fs, "d/f");
            assert!(after.ctime > before.ctime, "step {step}");
            assert_eq!((after.mtime, after.atime), (before.mtime, before.atime));
        }
        // None of that touched the directory; a new name in it does, and
        // so does one leaving it.
        assert_eq!(look(&mut fs, "d").mtime, d0.mtime);
        fs.link("d/f", "d/g").unwrap();
        let (d1, f1) = (look(&mut fs, "d"), look(&mut fs, "d/f"));
        assert!(d1.mtime > d0.mtime && d1.ctime == d1.mtime);
        assert!(f1.ctime > f0.ctime && f1.mtime == f0.mtime && f1.nlink == 2);
        fs.unlink("d/g").unwrap();
        let (d2, f2) = (look(&mut fs, "d"), look(&mut fs, "d/f"));
        assert!(d2.mtime > d1.mtime && f2.ctime > f1.ctime && f2.nlink == 1);
        // A rename: both directories and the node moved.
        fs.mkdir("e", 0o755).unwrap();
        let e0 = look(&mut fs, "e");
        fs.rename("d/f", "e/f").unwrap();
        let (d3, e1, f3) = (look(&mut fs, "d"), look(&mut fs, "e"), look(&mut fs, "e/f"));
        assert!(d3.mtime > d2.mtime && e1.mtime > e0.mtime && f3.ctime > f2.ctime);
        assert_eq!(
            (f3.mtime, f3.btime, f3.inode),
            (f2.mtime, f0.btime, f0.inode)
        );
        // A truncation is a modification.
        fs.truncate("e/f", 10).unwrap();
        assert!(look(&mut fs, "e/f").mtime > f3.mtime);
    }

    #[test]
    fn reads_update_the_access_time_as_relatime_says() {
        let mut fs = TmpFs::new();
        fs.create("f", 0o644).unwrap();
        fs.write_at("f", 0, b"x").unwrap();
        let old = SetTime::Set { sec: 1000, nsec: 5 };
        let mut buf = [0u8; 1];
        // Older than the modification time: a read updates it; then not
        // again until the file changes. (The read is stamped by the clock
        // alone, so it waits here for the clock to pass the change that
        // `set_times` was: on a clock of microseconds the two could be one
        // stamp, and an access time no later than the last change is
        // updated again, as on Linux.)
        fs.set_times("f", old, SetTime::Omit).unwrap();
        while Time::now() <= fs.stat("f").unwrap().ctime {
            std::hint::spin_loop();
        }
        fs.read_accessed("f", 0, &mut buf, Atime::Relative).unwrap();
        let a1 = fs.stat("f").unwrap().atime;
        assert!(a1 > Time::new(1000, 5));
        fs.read_accessed("f", 0, &mut buf, Atime::Relative).unwrap();
        assert_eq!(fs.stat("f").unwrap().atime, a1);
        // A plain read (the kernel's own) and `noatime` never do.
        fs.set_times("f", old, SetTime::Omit).unwrap();
        fs.read_at("f", 0, &mut buf).unwrap();
        fs.read_accessed("f", 0, &mut buf, Atime::Never).unwrap();
        assert_eq!(fs.stat("f").unwrap().atime, Time::new(1000, 5));
        // Nor a file flagged `FS_NOATIME_FL`.
        fs.set_flags("f", flags::NOATIME, None).unwrap();
        fs.read_accessed("f", 0, &mut buf, Atime::Strict).unwrap();
        assert_eq!(fs.stat("f").unwrap().atime, Time::new(1000, 5));
    }

    #[test]
    fn immutable_and_append_only_are_enforced() {
        let mut fs = TmpFs::new();
        fs.mkdir("d", 0o755).unwrap();
        fs.create("d/f", 0o644).unwrap();
        fs.create("d/g", 0o644).unwrap();
        let eperm = |r: io::Result<()>| assert_eq!(r.unwrap_err().raw_os_error(), Some(1));
        // A flag tmpfs hasn't is EOPNOTSUPP (FS_COMPR_FL here).
        assert_eq!(errno(&fs.set_flags("d/f", 4, None).unwrap_err()), 95);
        for flag in [flags::IMMUTABLE, flags::APPEND] {
            fs.set_flags("d/f", flag, None).unwrap();
            assert_eq!(fs.get_flags("d/f").unwrap(), flag);
            assert_eq!(fs.stat("d/f").unwrap().flags, flag);
            eperm(fs.unlink("d/f"));
            eperm(fs.rename("d/f", "d/h"));
            eperm(fs.rename("d/g", "d/f"));
            eperm(fs.link("d/f", "d/h"));
            eperm(fs.set_mode("d/f", 0o600));
            eperm(fs.set_owner("d/f", Some(1), None));
            eperm(fs.setxattr("d/f", "user.a", b"1"));
            let t = SetTime::Set { sec: 1, nsec: 0 };
            eperm(fs.set_times("d/f", t, t));
            // "Now" is refused for an immutable file only.
            let touch = fs.set_times("d/f", SetTime::Now, SetTime::Now);
            assert_eq!(touch.is_err(), flag == flags::IMMUTABLE);
        }
        fs.set_flags("d/f", 0, None).unwrap();
        // An immutable directory takes no new names and loses none; an
        // append-only one takes new names.
        fs.set_flags("d", flags::IMMUTABLE, None).unwrap();
        eperm(fs.create("d/new", 0o644));
        eperm(fs.mkdir("d/sub", 0o755));
        eperm(fs.symlink("t", "d/l"));
        eperm(fs.unlink("d/f"));
        eperm(fs.rename("d/f", "top"));
        fs.create("top", 0o644).unwrap();
        eperm(fs.rename("top", "d/new"));
        fs.write_at("d/f", 0, b"an open file still writes").unwrap();
        fs.set_flags("d", flags::APPEND, None).unwrap();
        fs.create("d/new", 0o644).unwrap();
        eperm(fs.unlink("d/new"));
        fs.set_flags("d", flags::NODUMP | flags::NOATIME, None)
            .unwrap();
        // The inherited flags, and only those, pass to what is made there.
        fs.create("d/child", 0o644).unwrap();
        assert_eq!(
            fs.get_flags("d/child").unwrap(),
            flags::NODUMP | flags::NOATIME
        );
        fs.unlink("d/new").unwrap();
    }

    #[test]
    fn a_snapshot_keeps_times_birth_and_flags_and_an_older_one_restores_without() {
        use crate::snapshot::image::FsNode;
        let mut fs = TmpFs::new();
        fs.create("f", 0o644).unwrap();
        let at = SetTime::at(Time::new(1_000_000_000, 123_456_789));
        let mt = SetTime::at(Time::new(1_500_000_000, 987_654_321));
        fs.set_times("f", at, mt).unwrap();
        fs.set_flags("f", flags::NODUMP | flags::APPEND, Some(0x8004))
            .unwrap();
        let before = fs.stat("f").unwrap();
        let (nodes, next) = fs.snapshot_nodes().unwrap();
        // Through the snapshot's encoding, as a file holds them.
        let nodes: Vec<FsNode> =
            crate::snapshot::rec::from_slice(&crate::snapshot::rec::to_vec(&nodes)).unwrap();
        let mut back = TmpFs::from_snapshot(&nodes, next).unwrap();
        let after = back.stat("f").unwrap();
        assert_eq!(after.atime, Time::new(1_000_000_000, 123_456_789));
        assert_eq!(after.mtime, Time::new(1_500_000_000, 987_654_321));
        assert_eq!(after.ctime, before.ctime);
        assert_eq!(after.btime, before.btime);
        assert!(after.btime.is_some());
        assert_eq!(
            (after.flags, after.bsd_flags),
            (flags::NODUMP | flags::APPEND, 0x8004)
        );
        // The flags still bind.
        assert_eq!(back.unlink("f").unwrap_err().raw_os_error(), Some(1));

        // As a snapshot from before any of this was kept has them: whole
        // seconds, and nothing under the new keys.
        let old: Vec<FsNode> = nodes
            .iter()
            .map(|n| FsNode {
                atime_nsec: 0,
                mtime_nsec: 0,
                ctime: None,
                btime: None,
                flags: 0,
                bsd_flags: 0,
                ..n.clone()
            })
            .collect();
        let mut back = TmpFs::from_snapshot(&old, next).unwrap();
        let a = back.stat("f").unwrap();
        assert_eq!(a.atime, Time::secs(1_000_000_000));
        assert_eq!(a.mtime, Time::secs(1_500_000_000));
        assert_eq!(
            a.ctime, a.mtime,
            "the change time was the modification time"
        );
        assert_eq!((a.btime, a.flags, a.bsd_flags), (None, 0, 0));
        back.unlink("f").unwrap();

        // And one that somebody made up: more than a second of nanoseconds,
        // every flag there is.
        let odd: Vec<FsNode> = nodes
            .iter()
            .map(|n| FsNode {
                atime_nsec: u32::MAX,
                ctime: Some((i64::MAX, u32::MAX)),
                btime: Some((i64::MIN, 1_000_000_000)),
                flags: u32::MAX,
                ..n.clone()
            })
            .collect();
        let mut back = TmpFs::from_snapshot(&odd, next).unwrap();
        let a = back.stat("f").unwrap();
        assert_eq!(a.atime, Time::new(1_000_000_000, 999_999_999));
        assert_eq!(a.ctime, Time::new(i64::MAX, 999_999_999));
        assert_eq!(a.btime, Some(Time::new(i64::MIN, 999_999_999)));
        assert_eq!(a.flags, flags::TMPFS_MODIFIABLE);
        // It is read and changed as any other, whatever its times say.
        let mut buf = [0u8; 4];
        back.read_accessed("f", 0, &mut buf, Atime::Relative)
            .unwrap();
        back.set_flags("f", 0, None).unwrap();
        back.write_at("f", 0, b"x").unwrap();
        assert_eq!(back.stat("f").unwrap().size, 1);
        // (Its directory was made immutable too.)
        assert_eq!(back.unlink("f").unwrap_err().raw_os_error(), Some(1));
        back.set_flags("", 0, None).unwrap();
        back.unlink("f").unwrap();
    }

    #[test]
    fn set_mode_updates_permission_bits() {
        let mut fs = TmpFs::new();
        fs.create("f", 0o644).unwrap();
        fs.set_mode("f", 0o755).unwrap();
        assert_eq!(fs.stat("f").unwrap().mode & 0o777, 0o755);
        assert!(fs.set_mode("nope", 0o755).is_err());
    }

    #[test]
    fn set_times_honors_each_field_and_omit() {
        let mut fs = TmpFs::new();
        fs.create("f", 0o644).unwrap();
        let set = |sec| SetTime::Set { sec, nsec: 7 };
        let t = |sec| Time::new(sec, 7);
        // Both fields stored independently, to the nanosecond; the status
        // time is when it was done, not what was set.
        fs.set_times("f", set(111), set(222)).unwrap();
        let a = fs.stat("f").unwrap();
        assert_eq!((a.atime, a.mtime), (t(111), t(222)));
        assert!(a.ctime > t(444) && a.btime.is_some_and(|b| b <= a.ctime));
        // UTIME_OMIT on mtime leaves it, sets atime only.
        fs.set_times("f", set(333), SetTime::Omit).unwrap();
        let b = fs.stat("f").unwrap();
        assert_eq!((b.atime, b.mtime), (t(333), t(222)));
        assert!(b.ctime > a.ctime);
        // UTIME_OMIT on atime leaves it, sets mtime only.
        fs.set_times("f", SetTime::Omit, set(444)).unwrap();
        let a = fs.stat("f").unwrap();
        assert_eq!((a.atime, a.mtime), (t(333), t(444)));
        // "Now" for one field is the status time's own stamp.
        fs.set_times("f", SetTime::Omit, SetTime::Now).unwrap();
        let a = fs.stat("f").unwrap();
        assert_eq!((a.atime, a.mtime), (t(333), a.ctime));
        // A missing node is ENOENT.
        assert!(fs.set_times("nope", set(1), set(1)).is_err());
    }

    #[test]
    fn set_owner_stores_uid_gid() {
        let mut fs = TmpFs::new();
        fs.create("f", 0o644).unwrap();
        fs.set_owner("f", Some(1000), Some(1001)).unwrap();
        let a = fs.stat("f").unwrap();
        assert_eq!((a.uid, a.gid), (1000, 1001));
        // -1/None leaves a field unchanged.
        fs.set_owner("f", None, Some(2002)).unwrap();
        let a = fs.stat("f").unwrap();
        assert_eq!((a.uid, a.gid), (1000, 2002));
        assert!(fs.set_owner("nope", Some(1), None).is_err());
    }

    #[test]
    fn mknod_fifo_reports_as_fifo() {
        let mut fs = TmpFs::new();
        fs.mknod("p", S_IFIFO | 0o644).unwrap();
        assert_eq!(fs.stat("p").unwrap().kind, NodeKind::Fifo);
        assert_eq!(fs.stat("p").unwrap().mode & 0o170_000, S_IFIFO);
        // A plain (S_IFREG) mknod makes a regular file.
        fs.mknod("r", S_IFREG | 0o600).unwrap();
        assert_eq!(fs.stat("r").unwrap().kind, NodeKind::File);
    }

    /// What `readdir` and a directory's link count must say, worked out
    /// from every path in the filesystem.
    fn check_dirs(fs: &mut TmpFs) {
        let paths: Vec<String> = fs.nodes.keys().cloned().collect();
        for dir in &paths {
            if !matches!(fs.nodes[dir], Node::Dir { .. }) {
                continue;
            }
            let children: Vec<&String> = paths
                .iter()
                .filter(|p| !p.is_empty() && TmpFs::parent_of(p) == dir)
                .collect();
            let mut want: Vec<&str> = children.iter().map(|p| TmpFs::base_name(p)).collect();
            want.sort_unstable();
            let mut got: Vec<String> = fs
                .readdir(dir)
                .unwrap()
                .into_iter()
                .map(|e| e.name)
                .collect();
            got.sort_unstable();
            assert_eq!(got, want, "readdir of {dir:?}");
            let subdirs = children
                .iter()
                .filter(|p| matches!(fs.nodes[**p], Node::Dir { .. }))
                .count();
            assert_eq!(fs.stat(dir).unwrap().nlink as usize, 2 + subdirs, "{dir:?}");
            assert_eq!(fs.dir_is_empty(dir), children.is_empty(), "{dir:?}");
        }
    }

    /// Names that sort around `/` (`-`, `.` before it, `0` after) next to a
    /// directory's own entries, through every way a directory comes and goes.
    #[test]
    fn listings_and_link_counts_follow_creates_renames_and_removals() {
        let mut fs = TmpFs::new();
        for d in [
            "a", "a/b", "a/b/c", "a/b-x", "a/b.d", "a/b0", "a0", "a-", "z",
        ] {
            fs.mkdir(d, 0o755).unwrap();
        }
        for f in [
            "a/b/f", "a/b/c/g", "a/b.d/h", "a/b0/i", "a.txt", "a/b-", "z/k",
        ] {
            fs.create(f, 0o644).unwrap();
        }
        fs.symlink("a/b", "a/l").unwrap();
        check_dirs(&mut fs);
        assert_eq!(fs.stat("a").unwrap().nlink, 6);
        // A directory moved to another parent, its subtree with it.
        fs.rename("a/b", "z/b").unwrap();
        check_dirs(&mut fs);
        assert_eq!(fs.stat("a").unwrap().nlink, 5);
        assert_eq!(fs.stat("z").unwrap().nlink, 3);
        assert!(fs.stat("z/b/c/g").is_some() && fs.stat("a/b/c/g").is_none());
        assert!(fs.stat("a/b-x").is_some() && fs.stat("a/b.d/h").is_some());
        // Onto an empty directory, and within one parent.
        fs.rename("z/b", "a0").unwrap();
        fs.rename("a/b0", "a/b1").unwrap();
        check_dirs(&mut fs);
        // A file's move changes no count.
        fs.rename("a.txt", "a/b.d/t").unwrap();
        check_dirs(&mut fs);
        // Removals: a non-empty directory stays.
        assert_eq!(errno(&fs.rmdir("a0").unwrap_err()), 39);
        fs.unlink("a0/c/g").unwrap();
        fs.rmdir("a0/c").unwrap();
        fs.rmdir("a/b-x").unwrap();
        fs.rmdir("a-").unwrap();
        check_dirs(&mut fs);
        // And a snapshot's copy counts the same.
        let (nodes, next) = fs.snapshot_nodes().unwrap();
        let mut copy = TmpFs::from_snapshot(&nodes, next).unwrap();
        check_dirs(&mut copy);
        assert_eq!(copy.stat("a").unwrap().nlink, fs.stat("a").unwrap().nlink);
        assert_eq!(copy.stat("").unwrap().nlink, fs.stat("").unwrap().nlink);
    }

    #[test]
    fn dir_nlink_counts_subdirectories() {
        let mut fs = TmpFs::new();
        fs.mkdir("d", 0o755).unwrap();
        assert_eq!(fs.stat("d").unwrap().nlink, 2);
        fs.mkdir("d/sub1", 0o755).unwrap();
        fs.mkdir("d/sub2", 0o755).unwrap();
        fs.create("d/file", 0o644).unwrap();
        assert_eq!(fs.stat("d").unwrap().nlink, 4);
    }

    #[test]
    fn hard_links_share_one_inode() {
        let mut fs = TmpFs::new();
        fs.create("a", 0o644).unwrap();
        fs.write_at("a", 0, b"one").unwrap();
        fs.link("a", "b").unwrap();
        let (sa, sb) = (fs.stat("a").unwrap(), fs.stat("b").unwrap());
        assert_eq!(sa.inode, sb.inode);
        assert_eq!((sa.nlink, sb.nlink), (2, 2));
        // A write through one name shows through the other.
        fs.write_at("b", 0, b"TWO").unwrap();
        let mut buf = [0u8; 3];
        fs.read_at("a", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"TWO");
        // Unlinking one name keeps the file under the other.
        fs.unlink("a").unwrap();
        assert_eq!(fs.stat("b").unwrap().nlink, 1);
        // Renaming a name onto another name of the same file is a no-op.
        fs.link("b", "c").unwrap();
        fs.rename("b", "c").unwrap();
        assert!(fs.stat("b").is_some() && fs.stat("c").is_some());
        // Linking a directory is EPERM; over an existing name, EEXIST.
        fs.mkdir("d", 0o755).unwrap();
        assert_eq!(fs.link("d", "e").unwrap_err().raw_os_error(), Some(1));
        assert_eq!(fs.link("b", "c").unwrap_err().raw_os_error(), Some(17));
        // The inode goes with its last name.
        fs.unlink("b").unwrap();
        fs.unlink("c").unwrap();
        assert!(fs.files.is_empty());
    }

    /// A symlink, a FIFO and a socket too, across a snapshot as well.
    #[test]
    fn hard_links_of_what_is_no_file_share_one_inode() {
        let (mut fs, quota) = limited(u64::MAX);
        let empty = quota.used();
        fs.symlink("target", "l").unwrap();
        fs.mknod("p", S_IFIFO | 0o600).unwrap();
        fs.mknod("s", S_IFSOCK | 0o600).unwrap();
        for (a, b) in [("l", "l2"), ("p", "p2"), ("s", "s2")] {
            fs.setxattr(a, "user.a", b"value").unwrap();
            fs.link(a, b).unwrap();
        }
        let (nodes, next) = fs.snapshot_nodes().unwrap();
        let mut back = TmpFs::from_snapshot(&nodes, next).unwrap();
        for fs in [&mut fs, &mut back] {
            for (a, b) in [("l", "l2"), ("p", "p2"), ("s", "s2")] {
                let (sa, sb) = (fs.stat(a).unwrap(), fs.stat(b).unwrap());
                assert_eq!((sa.inode, sa.kind), (sb.inode, sb.kind), "{a}");
                assert_eq!((sa.nlink, sb.nlink), (2, 2), "{a}");
                // What's done to one name is done to the other.
                fs.set_owner(b, Some(7), None).unwrap();
                assert_eq!(fs.stat(a).unwrap().uid, 7, "{a}");
                // One renamed onto the other: both stay.
                fs.rename(a, b).unwrap();
                fs.unlink(a).unwrap();
                assert_eq!(fs.stat(b).unwrap().nlink, 1, "{a}");
            }
            assert_eq!(fs.readlink("l2").unwrap(), "target");
            for b in ["l2", "p2", "s2"] {
                fs.unlink(b).unwrap();
            }
            assert!(fs.specials.is_empty());
        }
        assert_eq!(quota.used(), empty);
    }
}
