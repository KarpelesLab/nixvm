//! A page cache for file mappings, so a shared file mapping is *shared*:
//! every process (and every `mmap` within one) that maps the same page of the
//! same file maps the same physical frame, a `fork` child aliases it, and
//! `read`/`write` on the file stay coherent with the mappings. A private
//! mapping is copy-on-write over the same frames, so it reads the file as it
//! is until it writes a page of its own.
//!
//! A file's pages are a [`FileObj`] (see [`crate::vcpu::filemap`]), which the
//! mappings reference; the cache holds one per mapped regular file, keyed by
//! the file's identity. Shared-memory files — memfds and `/dev/shm` — need no
//! cache: their contents *are* such pages ([`ShmStore`]), so they are sparse,
//! never written back, and mapped straight from there.
//!
//! Before this, a `MAP_SHARED` file mapping was a private copy written back on
//! `munmap`, so two mappers never saw each other's stores — which broke every
//! process-shared object living in a file: musl/glibc named semaphores and
//! POSIX shared memory in `/dev/shm` (Python `multiprocessing` locks, queues,
//! `shared_memory`), SQLite's WAL index, LMDB. Pages are keyed by the file's
//! identity — `(device, inode)` — so a rename, a bind mount, and carrying
//! an open descriptor into a new mount namespace all keep the same pages.
//!
//! Frames are allocated from the shared pool, filled from the file before a
//! mapping maps them, and owned by the [`FileObj`] (one reference) while also
//! mapped (one reference per page table entry). Coherency rules: file writes
//! (`write`, `pwrite`, `splice`, …) are written through into cached pages;
//! file reads overlay cached pages (a mapping's stores are visible to `read`
//! before any flush); `truncate` zeroes cached bytes past the new end and
//! takes the pages past it from every mapping (touching them is `SIGBUS`).
//! The write-back of writable shared mappings (`munmap`, `msync`, exit, and
//! `fsync` and its relatives) persists the contents into the backend. When no address space maps a
//! file any more, [`Kernel::pc_gc`] drops its pages — except a file that
//! never changes (a package's, read from a [`PageSource`]), whose pages the
//! frame pool keeps, bounded and first to be reclaimed, for the next process
//! to map or exec it ([`FrameAllocator::keep`]).
//!
//! [`PageSource`]: crate::fs::PageSource
//!
//! The cache sits behind its own leaf lock ([`Kernel::page_cache`]): it is
//! taken after `vfs` (the file paths call it with `vfs` held) and nothing is
//! acquired while holding it.

use std::collections::BTreeMap;
use std::sync::Arc;

use std::sync::Mutex;

use super::{Kernel, err};
use crate::abi::errno::Errno;
use crate::fs::{MountTable, OpenPath, PageSource, PageStore, Time};
use crate::vcpu::GuestMemory;
use crate::vcpu::filemap::FileObj;
use crate::vcpu::mem::PAGE_SIZE;
use crate::vcpu::phys::{FrameAllocator, KeepKey, PhysMem};

/// The task whose syscall this host thread is servicing, as file I/O needs
/// it: set by [`IoTask::enter`] for the length of a step.
pub(super) struct IoTask {
    pid: i32,
    memcg: u16,
    fa: Arc<std::sync::Mutex<crate::vcpu::phys::FrameAllocator>>,
    /// Until when its I/O has it wait, by its cgroups' `io.max`.
    delay_until: Option<u128>,
}

thread_local! {
    static IO_TASK: std::cell::RefCell<Option<IoTask>> = const { std::cell::RefCell::new(None) };
}

impl IoTask {
    /// File I/O on this thread is task `pid`'s (memory cgroup `memcg`, in
    /// `mem`'s frame pool) until [`IoTask::leave`].
    pub(super) fn enter(pid: i32, memcg: u16, mem: &GuestMemory) {
        let fa = mem.allocator();
        IO_TASK.with(|t| {
            *t.borrow_mut() = Some(Self {
                pid,
                memcg,
                fa,
                delay_until: None,
            });
        });
    }

    /// The step is over: until when its I/O has the task wait, if it does.
    pub(super) fn leave() -> Option<u128> {
        IO_TASK.with(|t| t.borrow_mut().take().and_then(|t| t.delay_until))
    }

    /// The memory cgroup the task's I/O allocates in (0 outside a step).
    pub(super) fn memcg() -> u16 {
        IO_TASK.with(|t| t.borrow().as_ref().map_or(0, |t| t.memcg))
    }
}

/// How many files the page cache may hold before a `read` that would add
/// one collects those no mapping holds any more.
const MAX_UNMAPPED: usize = 256;

/// Pages a file that's only read (no mapping holds it) keeps in the page
/// cache between reads: 1 MiB. Past that, all but those of the last read are
/// the frame pool's to keep or reclaim (see [`Kernel::pc_shed`]).
const UNMAPPED_HELD: u64 = 256;

/// A filesystem has one device across all its mounts. Unrelated mounts
/// can occupy the same path in different namespaces and reuse inode numbers.
type FileKey = (u64, u64);

/// The shared-file page cache.
#[derive(Debug, Default)]
pub(super) struct PageCache {
    /// File → its pages.
    files: BTreeMap<FileKey, Arc<FileObj>>,
}

impl Kernel {
    /// `vfs.read_at` with the page cache's view laid over the result: every
    /// file read the syscalls do goes through this, so a mapping's stores are
    /// visible to `read` without waiting for a flush. The read is an access
    /// to the file, whose access time moves as its mount says, unless
    /// `noatime` (a descriptor opened `O_NOATIME`, the kernel's own reads).
    /// A file read from its unchanging pages is on a filesystem that never
    /// changes, its times included.
    pub(super) fn vfs_read(
        &self,
        vfs: &mut MountTable,
        path: &str,
        off: u64,
        buf: &mut [u8],
        noatime: bool,
    ) -> std::io::Result<usize> {
        let cached = self.cached(vfs, path);
        let cached = match self.read_from_cache(vfs, cached, path, off, buf) {
            Ok(n) => {
                self.disk_io(vfs, path, off, n as u64, false);
                return Ok(n);
            }
            Err(cached) => cached,
        };
        let n = vfs.read_accessed(path, off, buf, noatime)?;
        // Cached (possibly newer, mapped-and-stored) pages over the bytes read.
        if let Some(obj) = cached
            && n > 0
        {
            obj.overlay(off, &mut buf[..n]);
        }
        self.disk_io(vfs, path, off, n as u64, false);
        Ok(n)
    }

    /// A read of a file whose pages come from a [`PageSource`] (a package
    /// file, a URL's, which never change), served from its page-cache pages,
    /// the runs of them the read covers that aren't there yet read in for it
    /// ([`FileObj::read_through`]) — as a mapping's fault would read them, so
    /// a run is unpacked once for every `read` and mapping of the file, and
    /// a loop of small reads unpacks each run once.
    ///
    /// A file no mapping holds keeps at most [`UNMAPPED_HELD`] pages in its
    /// object, besides those of the read: past that, the others go to the
    /// frame pool's kept pages ([`Self::pc_shed`]), which are bounded and the
    /// first to go when memory is short, so reading a big file through takes
    /// no more of the pool than they may.
    ///
    /// `cached` is the file's pages in the cache already, if it has any:
    /// given back for a file without a source, or a run that couldn't be
    /// had, which the caller reads the usual way.
    fn read_from_cache(
        &self,
        vfs: &mut MountTable,
        cached: Option<Arc<FileObj>>,
        path: &str,
        off: u64,
        buf: &mut [u8],
    ) -> Result<usize, Option<Arc<FileObj>>> {
        let obj = match cached {
            Some(obj) if obj.has_source() => obj,
            Some(obj) => return Err(Some(obj)),
            None => {
                let mut new = || {
                    let (phys, fa) = self.shm.pool()?;
                    let src = vfs.page_source(path)?;
                    // Files only read (not mapped) go at the next
                    // collection; don't let them pile up before it.
                    if self.page_cache.lock().unwrap().files.len() >= MAX_UNMAPPED {
                        self.pc_collect();
                    }
                    self.file_obj_in(vfs, phys, fa, path, Some(src)).ok()
                };
                new().ok_or(None)?
            }
        };
        let Some(n) = obj.read_through(off, buf, IoTask::memcg()) else {
            return Err(Some(obj));
        };
        Self::pc_shed(&obj, off, n);
        Ok(n)
    }

    /// After a read of `[off, off + n)` through `obj`: if no mapping holds
    /// the file and it holds more than [`UNMAPPED_HELD`] pages, its pages
    /// but the runs that read covers go to the frame pool's kept pages
    /// ([`FileObj::shed_except`]), to be taken back if they're read again.
    fn pc_shed(obj: &Arc<FileObj>, off: u64, n: usize) {
        use crate::vcpu::filemap::SOURCE_RUN;
        // Held by the caller and the cache alone: no mapping holds it.
        if Arc::strong_count(obj) > 2 || obj.resident() <= UNMAPPED_HELD {
            return;
        }
        let first = off / PAGE_SIZE / SOURCE_RUN * SOURCE_RUN;
        let end = (off + n as u64)
            .div_ceil(PAGE_SIZE)
            .next_multiple_of(SOURCE_RUN);
        obj.shed_except(first, end);
    }

    /// After `n` bytes at `off` of `path` were read (or with `write`
    /// written): if they're on one of the VM's disks, run them through the
    /// page cache's accounting (charged to the task's memory cgroup), count
    /// what had to go to the disk — what a read didn't find in memory, all of
    /// a write — in `/proc/diskstats` and the task's `io.stat`, and hold it to
    /// its cgroups' `io.max` (see [`IoTask`]).
    fn disk_io(&self, vfs: &mut MountTable, path: &str, off: u64, n: u64, write: bool) {
        if n == 0 {
            return;
        }
        let Some(dev) = vfs.data_dev(path) else {
            return;
        };
        let Some(inode) = vfs.stat(path).map(|a| a.inode) else {
            return;
        };
        IO_TASK.with(|t| {
            let mut t = t.borrow_mut();
            let Some(task) = t.as_mut() else { return };
            let first = off / PAGE_SIZE;
            let pages = (off + n).div_ceil(PAGE_SIZE) - first;
            let missed =
                task.fa
                    .lock()
                    .unwrap()
                    .cache_access((dev, inode), first, pages, task.memcg);
            let bytes = if write { n } else { missed * PAGE_SIZE };
            if bytes == 0 {
                return;
            }
            vfs.disks().lock().unwrap().account(dev, write, bytes);
            let mut tree = self.cgroups.lock().unwrap();
            let node = tree.node_of(task.pid);
            if let Some(until) = tree.io_account(node, dev, write, bytes) {
                task.delay_until = task.delay_until.max(Some(until));
            }
        });
    }

    /// Drop pages `[first, end)` of the file at `path` from the page cache,
    /// if it's on a disk.
    pub(super) fn cache_drop(vfs: &mut MountTable, path: &str, first: u64, end: u64) {
        let (Some(dev), Some(a)) = (vfs.data_dev(path), vfs.stat(path)) else {
            return;
        };
        IO_TASK.with(|t| {
            if let Some(task) = t.borrow().as_ref() {
                task.fa
                    .lock()
                    .unwrap()
                    .cache_drop((dev, a.inode), first, end);
            }
        });
    }

    /// `vfs.write_at`, written through into any cached pages of the file.
    pub(super) fn vfs_write(
        &self,
        vfs: &mut MountTable,
        path: &str,
        off: u64,
        data: &[u8],
    ) -> std::io::Result<usize> {
        // memfd seals (F_SEAL_WRITE/F_SEAL_GROW) refuse the write outright.
        if self.seal_blocks_write(vfs, path, off, data.len() as u64) {
            return Err(std::io::Error::from_raw_os_error(1)); // EPERM
        }
        let n = vfs.write_at(path, off, data)?;
        self.pc_after_write(vfs, path, off, &data[..n]);
        self.disk_io(vfs, path, off, n as u64, true);
        Ok(n)
    }

    /// `vfs.truncate`, keeping cached pages in step.
    pub(super) fn vfs_truncate(
        &self,
        vfs: &mut MountTable,
        path: &str,
        len: u64,
    ) -> std::io::Result<()> {
        if self.seal_blocks_truncate(vfs, path, len) {
            return Err(std::io::Error::from_raw_os_error(1)); // EPERM
        }
        vfs.truncate(path, len)?;
        self.pc_after_truncate(vfs, path, len);
        Self::cache_drop(vfs, path, len.div_ceil(PAGE_SIZE), u64::MAX);
        Ok(())
    }

    /// Write back to `file` those of its pages `[first, last)` in `obj` that
    /// differ from it: what mappings stored there. (Only those: a file whose
    /// mapping stored nothing keeps its times, and its holes.)
    pub(super) fn write_back_obj(
        &self,
        vfs: &mut MountTable,
        file: &OpenPath,
        obj: &FileObj,
        first: u64,
        last: u64,
    ) {
        if !obj.may_hold_stores() {
            return;
        }
        // Don't grow the file past its real size (the mapping is page-
        // rounded, but the file was `ftruncate`d to the exact length).
        let Some(attrs) = vfs.stat_open(file) else {
            return;
        };
        let size = attrs.size.min(obj.size());
        let last = last.min(size.div_ceil(PAGE_SIZE));
        // A megabyte at a time: the mapping is as large as the file, and a
        // copy of all of it was as much host memory again.
        const PIECE: u64 = (1 << 20) / PAGE_SIZE;
        let ps = PAGE_SIZE as usize;
        let (mut now, mut was) = (Vec::new(), Vec::new());
        let mut wrote = false;
        let mut at = first;
        // (The pages the file has in memory: no other was stored to.)
        'file: while at < last {
            let stop = (at + PIECE).min(last);
            let held = obj.held_in(at, stop);
            at = stop;
            for run in held.chunk_by(|a, b| a + 1 == *b) {
                let off = run[0] * PAGE_SIZE;
                let n = (run.len() as u64 * PAGE_SIZE).min(size - off) as usize;
                now.resize(n, 0);
                obj.overlay(off, &mut now);
                was.resize(n, 0);
                let mut got = 0;
                while got < n {
                    match vfs.read_open(file, off + got as u64, &mut was[got..]) {
                        Ok(k) if k > 0 => got += k,
                        _ => break,
                    }
                }
                // (What couldn't be read is written.)
                let differs = |p: usize| {
                    let end = ((p + 1) * ps).min(n);
                    end > got || now[p * ps..end] != was[p * ps..end]
                };
                let pages = n.div_ceil(ps);
                let mut p = 0;
                while p < pages {
                    if !differs(p) {
                        p += 1;
                        continue;
                    }
                    let from = p * ps;
                    while p < pages && differs(p) {
                        p += 1;
                    }
                    let data = &now[from..(p * ps).min(n)];
                    if vfs.write_open(file, off + from as u64, data).is_err() {
                        break 'file;
                    }
                    wrote = true;
                }
            }
        }
        if wrote {
            // (Stores through a mapping are told to no watcher.)
            self.fsn_quiet(vfs, &file.get());
        }
    }

    /// Write back what mappings stored in the bytes `[off, end)` of the file
    /// at `path`, for a call that is to see it in the file (`fsync`).
    pub(super) fn write_back_stores(
        &self,
        vfs: &mut MountTable,
        path: &OpenPath,
        off: u64,
        end: u64,
    ) {
        if let Some(obj) = self.cached(vfs, &path.get())
            && obj.may_hold_stores()
        {
            let last = end.div_ceil(PAGE_SIZE);
            self.write_back_obj(vfs, path, &obj, off / PAGE_SIZE, last);
        }
    }

    /// [`Self::write_back_stores`] of every file mapped, or of those on the
    /// filesystem that is device `dev`.
    pub(super) fn write_back_all_stores(&self, vfs: &mut MountTable, dev: Option<u64>) {
        let stored: Vec<_> = {
            let pc = self.page_cache.lock().unwrap();
            let files = pc.files.iter();
            files
                .filter(|(key, _)| dev.is_none_or(|dev| key.0 == dev))
                .filter_map(|(_, obj)| Some((obj.stores_for()?, Arc::clone(obj))))
                .collect()
        };
        for (file, obj) in stored {
            self.write_back_obj(vfs, &file, &obj, 0, u64::MAX);
        }
    }

    /// The pages of the file at `path`, as mappings map them: a
    /// shared-memory file's own (its contents), or the page cache's for any
    /// other regular file (made now if the file has none).
    pub(super) fn file_obj(
        &self,
        vfs: &mut MountTable,
        mem: &GuestMemory,
        path: &str,
    ) -> Result<Arc<FileObj>, i64> {
        if let Some(id) = vfs.page_id(path) {
            self.shm.attach_pool(mem);
            return self.shm.obj(id).ok_or_else(|| err(Errno::ENODEV));
        }
        self.file_obj_in(vfs, mem.phys_arc(), mem.allocator(), path, None)
    }

    /// [`Self::file_obj`] of a file that isn't shared memory, in the frame
    /// pool of `phys`/`fa`; `src` is its page source, if the caller has it
    /// already.
    fn file_obj_in(
        &self,
        vfs: &mut MountTable,
        phys: Arc<PhysMem>,
        fa: Arc<Mutex<FrameAllocator>>,
        path: &str,
        src: Option<Arc<dyn PageSource>>,
    ) -> Result<Arc<FileObj>, i64> {
        let attrs = vfs.stat(path).ok_or_else(|| err(Errno::ENOENT))?;
        let size = attrs.size;
        let key = (attrs.dev, attrs.inode);
        let keep = KeepKey {
            point: Arc::from(vfs.mount_point_of(path).ok_or_else(|| err(Errno::ENOENT))?),
            dev: attrs.dev,
            ino: attrs.inode,
            size,
            epoch: fa.lock().unwrap().keep_epoch(),
        };
        let mut pc = self.page_cache.lock().unwrap();
        let obj = pc
            .files
            .entry(key)
            .or_insert_with(|| FileObj::new(phys, fa, size, false));
        obj.set_origin(path);
        let obj = Arc::clone(obj);
        drop(pc);
        // A file that never changes is read as its mappings touch it, not
        // whole when mapped: a program maps every library it links in full,
        // and uses little of most (ffprobe maps ~470 MB, CUDA's among them).
        // A source of another file than the one keyed (`path` now names
        // another: see `PageSource::inode`) isn't this file's.
        if !obj.has_source()
            && let Some(src) = src
                .or_else(|| vfs.page_source(path))
                .filter(|s| s.inode().is_none_or(|ino| ino == attrs.inode))
        {
            obj.set_source(src);
        }
        // Its pages outlive its mappings, kept in the pool for the next.
        obj.keep_as(keep);
        Ok(obj)
    }

    /// The page cache's pages of the file at `path` if they come from a
    /// [`PageSource`](crate::fs::PageSource) (the file never changes), made
    /// now if the file has none yet: what `execve` reads a program through,
    /// so its pages are kept for the next exec of it.
    pub(super) fn pc_source_obj(&self, vfs: &mut MountTable, path: &str) -> Option<Arc<FileObj>> {
        let obj = if let Some(obj) = self.cached(vfs, path) {
            obj
        } else {
            let (phys, fa) = self.shm.pool()?;
            let src = vfs.page_source(path)?;
            if self.page_cache.lock().unwrap().files.len() >= MAX_UNMAPPED {
                self.pc_collect();
            }
            self.file_obj_in(vfs, phys, fa, path, Some(src)).ok()?
        };
        obj.has_source().then_some(obj)
    }

    /// Fill the page cache's pages `[first, first + n)` of a (non
    /// shared-memory) file from the file, which `read` reads, where they're
    /// inside it and not cached yet: what a mapping of them is about to map.
    pub(super) fn pc_populate(
        read: &mut dyn FnMut(u64, &mut [u8]) -> std::io::Result<usize>,
        obj: &FileObj,
        first: u64,
        n: u64,
        memcg: u16,
    ) -> Result<(), i64> {
        // A shared-memory file's pages are the file; a source fills them as
        // they're touched.
        if obj.is_shmem() || obj.has_source() {
            return Ok(());
        }
        let t0 = super::stats::start();
        let end = (first + n).min(obj.size().div_ceil(PAGE_SIZE));
        // Read runs of missing pages a chunk at a time: a read through the
        // filesystems costs far more per call than per byte.
        const CHUNK: u64 = 256;
        let ps = PAGE_SIZE as usize;
        let mut buf = Vec::new();
        let mut idx = first;
        while idx < end {
            if obj.has_page(idx) {
                idx += 1;
                continue;
            }
            let mut run = 1;
            while run < CHUNK && idx + run < end && !obj.has_page(idx + run) {
                run += 1;
            }
            buf.clear();
            buf.resize(run as usize * ps, 0);
            let mut got = 0;
            while got < buf.len() {
                match read(idx * PAGE_SIZE + got as u64, &mut buf[got..]) {
                    Ok(k) if k > 0 => got += k,
                    _ => break,
                }
            }
            for (k, page) in buf.chunks(ps).enumerate() {
                obj.fill(idx + k as u64, page, memcg)
                    .map_err(|_| err(Errno::ENOMEM))?;
            }
            super::stats::bytes(super::stats::Bytes::FileFill, got as u64);
            idx += run;
        }
        super::stats::event(super::stats::Event::FileFill, t0);
        Ok(())
    }

    /// The page cache's pages of the (non shared-memory) file at `path`, if
    /// it has any.
    fn cached(&self, vfs: &mut MountTable, path: &str) -> Option<Arc<FileObj>> {
        if self.page_cache.lock().unwrap().files.is_empty() {
            return None;
        }
        let attrs = vfs.stat(path)?;
        self.page_cache
            .lock()
            .unwrap()
            .files
            .get(&(attrs.dev, attrs.inode))
            .cloned()
    }

    /// Whether the page cache holds pages of the file at `path`.
    pub(super) fn pc_is_cached(&self, vfs: &mut MountTable, path: &str) -> bool {
        self.cached(vfs, path).is_some()
    }

    /// After `read` of `buf.len()` bytes at `off` from `path`: lay any cached
    /// (possibly newer, mapped-and-stored) pages over the bytes read.
    pub(super) fn pc_after_read(&self, vfs: &mut MountTable, path: &str, off: u64, buf: &mut [u8]) {
        if buf.is_empty() {
            return;
        }
        if let Some(obj) = self.cached(vfs, path) {
            obj.overlay(off, buf);
        }
    }

    /// After writing `data` at `off` of `path`: write it through into cached
    /// pages so every mapping sees it, growing the cached file with it and
    /// caching the pages it wrote that weren't (a mapping past the old end of
    /// the file maps them next).
    pub(super) fn pc_after_write(&self, vfs: &mut MountTable, path: &str, off: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let Some(obj) = self.cached(vfs, path) else {
            return;
        };
        obj.write_through(off, data);
        let end = off + data.len() as u64;
        if end > obj.size() {
            obj.set_size(end);
        }
        let first = off / PAGE_SIZE;
        let pages = end.div_ceil(PAGE_SIZE) - first;
        let memcg = IoTask::memcg();
        let mut read = |off, buf: &mut [u8]| vfs.read_at(path, off, buf);
        let _ = Self::pc_populate(&mut read, &obj, first, pages, memcg);
    }

    /// After `path` was truncated to `len`: cached bytes past the new end read
    /// as zero, and pages past it are gone from every mapping (`SIGBUS`).
    pub(super) fn pc_after_truncate(&self, vfs: &mut MountTable, path: &str, len: u64) {
        if let Some(obj) = self.cached(vfs, path) {
            obj.set_size(len);
        }
    }

    /// Drop the cached files no address space maps any more.
    /// Called after mappings go away (`munmap`, `execve`, exit).
    pub(super) fn pc_gc(&self, _mem: &GuestMemory) {
        self.pc_collect();
    }

    /// [`Self::pc_gc`].
    fn pc_collect(&self) {
        let mut pc = self.page_cache.lock().unwrap();
        if pc.files.is_empty() {
            return;
        }
        let dead: Vec<Arc<FileObj>> = {
            let mut dead = Vec::new();
            pc.files.retain(|_, obj| {
                let live = Arc::strong_count(obj) > 1;
                if !live {
                    dead.push(Arc::clone(obj));
                }
                live
            });
            dead
        };
        drop(pc);
        // Their frames go back to the pool as the last references drop.
        drop(dead);
    }
}

/// Where shared-memory files (memfds, `/dev/shm`) keep their contents: one
/// [`FileObj`] per file, in guest memory. See [`crate::fs::PageStore`].
#[derive(Default)]
pub(super) struct ShmStore {
    /// The frame pool (the first address space's, which every other shares).
    pool: std::sync::OnceLock<(Arc<PhysMem>, Arc<Mutex<FrameAllocator>>)>,
    objs: Mutex<BTreeMap<u64, Arc<FileObj>>>,
    next: std::sync::atomic::AtomicU64,
}

impl std::fmt::Debug for ShmStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShmStore")
            .field("files", &self.objs.lock().unwrap().len())
            .finish_non_exhaustive()
    }
}

impl ShmStore {
    /// The frame pool, once known.
    fn pool(&self) -> Option<(Arc<PhysMem>, Arc<Mutex<FrameAllocator>>)> {
        self.pool.get().map(|(p, f)| (Arc::clone(p), Arc::clone(f)))
    }

    /// Learn the frame pool from an address space in it, once.
    pub(super) fn attach_pool(&self, mem: &GuestMemory) {
        if self.pool.get().is_none() {
            let _ = self.pool.set((mem.phys_arc(), mem.allocator()));
        }
    }

    /// The pages of shared-memory file `id`.
    pub(super) fn obj(&self, id: u64) -> Option<Arc<FileObj>> {
        self.objs.lock().unwrap().get(&id).cloned()
    }

    fn with<T>(&self, id: u64, f: impl FnOnce(&FileObj) -> T) -> Option<T> {
        let obj = self.obj(id)?;
        Some(f(&obj))
    }
}

impl PageStore for ShmStore {
    fn create(&self) -> Option<u64> {
        let (phys, fa) = self.pool.get()?;
        let id = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let obj = FileObj::new(Arc::clone(phys), Arc::clone(fa), 0, true);
        obj.watch_stores();
        self.objs.lock().unwrap().insert(id, obj);
        Some(id)
    }

    fn release(&self, id: u64) {
        let obj = self.objs.lock().unwrap().remove(&id);
        drop(obj);
    }

    fn len(&self, id: u64) -> u64 {
        self.with(id, FileObj::size).unwrap_or(0)
    }

    fn read(&self, id: u64, off: u64, buf: &mut [u8]) -> usize {
        self.with(id, |o| o.read(off, buf)).unwrap_or(0)
    }

    fn write(&self, id: u64, off: u64, data: &[u8]) -> std::io::Result<()> {
        let memcg = IoTask::memcg();
        match self.with(id, |o| o.write(off, data, memcg)) {
            Some(Ok(())) => Ok(()),
            Some(Err(_)) => Err(std::io::Error::from_raw_os_error(28)), // ENOSPC
            None => Err(std::io::Error::from_raw_os_error(2)),
        }
    }

    fn set_len(&self, id: u64, len: u64) -> std::io::Result<()> {
        self.with(id, |o| o.set_size(len))
            .ok_or_else(|| std::io::Error::from_raw_os_error(2))
    }

    fn resident(&self, id: u64) -> u64 {
        self.with(id, FileObj::resident).unwrap_or(0)
    }

    fn stored(&self, id: u64, take: bool) -> Option<Time> {
        self.with(id, |o| if take { o.take_stored() } else { o.stored() })?
    }

    fn rearm(&self, id: u64) {
        self.with(id, FileObj::rearm);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::super::ServiceCtx;
    use super::super::testutil::{BASE, DummyVcpu, call, put_str, setup};
    use super::{Kernel, UNMAPPED_HELD};
    use crate::abi::Arch;
    use crate::abi::arch::Sysno;
    use crate::fs::{Attrs, DirEntry, MountFs, MountTable, NodeKind, PageSource, TmpFs};
    use crate::vcpu::GuestMemory;
    use crate::vcpu::filemap::SOURCE_RUN;
    use crate::vcpu::mem::{PAGE_SIZE, Prot};

    const AT_FDCWD: u64 = (-100i64) as u64;
    const MAP_SHARED: u64 = 1;

    #[test]
    fn bind_aliases_share_pages_and_same_path_overmounts_start_fresh() {
        let (k, mem, _, cx) = setup();
        let mut vfs = k.vfs_for(&cx);
        let path = "/data/db";
        vfs.mount_guest("/data", Box::new(TmpFs::new()));
        vfs.create(path, 0o600).unwrap();
        let file = k.file_obj(&mut vfs, &mem, path).unwrap();
        let original = vfs.stat(path).unwrap();
        vfs.bind("/data", "/alias", false).unwrap();
        let bound = k.file_obj(&mut vfs, &mem, "/alias/db").unwrap();
        assert!(Arc::ptr_eq(&file, &bound));

        // Reusing the path and inode on an independent mount must not
        // give that filesystem the old file's still-mapped pages.
        vfs.copy_namespace(0, 1, false);
        vfs.enter(1, "/");
        vfs.mount_guest("/data", Box::new(TmpFs::new()));
        vfs.create(path, 0o600).unwrap();
        let other = vfs.stat(path).unwrap();
        assert_eq!(original.inode, other.inode);
        assert_ne!(original.dev, other.dev);
        assert!(!Arc::ptr_eq(
            &file,
            &k.file_obj(&mut vfs, &mem, path).unwrap()
        ));
    }

    #[test]
    fn shared_file_mappings_share_pages_and_stay_coherent_with_io() {
        let (k, mut mem, mut v, mut cx) = setup();
        let (path, buf) = (BASE, BASE + 0x1000);
        put_str(&mut mem, path, "/f");
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, path, 0o102, 0o644, 0, 0],
        ) as u64;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Ftruncate,
                [fd, 8192, 0, 0, 0, 0]
            ),
            0
        );
        mem.write(buf, b"seed").unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Pwrite64,
                [fd, buf, 4, 0, 0, 0]
            ),
            4
        );
        // Two independent shared mappings of the same file.
        let a = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Mmap,
            [0, 8192, 3, MAP_SHARED, fd, 0],
        ) as u64;
        let b = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Mmap,
            [0, 8192, 3, MAP_SHARED, fd, 0],
        ) as u64;
        assert_ne!(a, b);
        assert_eq!(mem.read_vec(b, 4).unwrap(), b"seed");
        // A store through one is visible through the other…
        mem.write(a + 4096, b"page two").unwrap();
        assert_eq!(mem.read_vec(b + 4096, 8).unwrap(), b"page two");
        // …and to read() before any flush.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Pread64,
                [fd, buf, 8, 4096, 0, 0]
            ),
            8
        );
        assert_eq!(mem.read_vec(buf, 8).unwrap(), b"page two");
        // write() is visible through the mappings.
        mem.write(buf, b"WRITE").unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Pwrite64,
                [fd, buf, 5, 0, 0, 0]
            ),
            5
        );
        assert_eq!(mem.read_vec(a, 5).unwrap(), b"WRITE");
        // A fork child aliases the shared pages.
        let mut child = mem.fork();
        child.write(b, b"kid").unwrap();
        assert_eq!(mem.read_vec(a, 3).unwrap(), b"kid");
        child.retire(); // the child exits: its mappings go away
        // Unmapping both releases the cache entry.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Munmap,
                [a, 8192, 0, 0, 0, 0]
            ),
            0
        );
        assert!(
            !k.page_cache.lock().unwrap().files.is_empty(),
            "still mapped at b"
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Munmap,
                [b, 8192, 0, 0, 0, 0]
            ),
            0
        );
        assert!(k.page_cache.lock().unwrap().files.is_empty(), "collected");
        // The stores reached the file.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Pread64,
                [fd, buf, 3, 0, 0, 0]
            ),
            3
        );
        assert_eq!(mem.read_vec(buf, 3).unwrap(), b"kid");
    }

    /// A file whose byte `i` is `i % 251`, as a page source counting the
    /// bytes read from it.
    #[derive(Debug)]
    struct Pattern {
        size: u64,
        read: AtomicU64,
    }

    impl Pattern {
        fn fill(&self, off: u64, buf: &mut [u8]) -> usize {
            let n = self.size.saturating_sub(off).min(buf.len() as u64) as usize;
            for (k, b) in buf[..n].iter_mut().enumerate() {
                *b = ((off + k as u64) % 251) as u8;
            }
            n
        }
    }

    impl PageSource for Pattern {
        fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.fill(off, buf);
            self.read.fetch_add(n as u64, Ordering::Relaxed);
            Ok(n)
        }
    }

    /// A read-only filesystem holding one such file, `f`.
    #[derive(Debug)]
    struct Source(Arc<Pattern>);

    impl MountFs for Source {
        fn stat(&mut self, rel: &str) -> Option<Attrs> {
            let (kind, size, mode, inode) = match rel.trim_matches('/') {
                "" => (NodeKind::Dir, 0, 0o040_555, 1),
                "f" => (NodeKind::File, self.0.size, 0o100_444, 2),
                _ => return None,
            };
            Some(Attrs {
                kind,
                size,
                mode,
                uid: 0,
                gid: 0,
                inode,
                nlink: 1,
                rdev: 0,
                dev: 0,
                blocks: None,
                ..Attrs::synthetic()
            })
        }
        fn read_at(&mut self, _rel: &str, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
            // What the page cache doesn't serve: not counted.
            Ok(self.0.fill(off, buf))
        }
        fn readdir(&mut self, _rel: &str) -> std::io::Result<Vec<DirEntry>> {
            Ok(Vec::new())
        }
        fn page_source(&mut self, rel: &str) -> Option<Arc<dyn PageSource>> {
            (rel.trim_matches('/') == "f").then(|| Arc::clone(&self.0) as Arc<dyn PageSource>)
        }
    }

    #[test]
    fn reads_of_a_file_that_never_changes_unpack_each_run_once_and_hold_little() {
        let run = SOURCE_RUN * PAGE_SIZE;
        let size = 24 * run + 100; // 3 MiB and a bit
        let pat = Arc::new(Pattern {
            size,
            read: AtomicU64::new(0),
        });
        let read = || pat.read.load(Ordering::Relaxed);
        let mut mounts = MountTable::new();
        mounts.mount("/", Box::new(TmpFs::new()));
        mounts.mount("/src", Box::new(Source(Arc::clone(&pat))));
        let k = Kernel::new(Arch::Aarch64, mounts);
        let mut cx = ServiceCtx::for_test();
        cx.cur.pid = 1;
        cx.cur.tgid = 1;
        // 32 MiB of frames, an eighth of which (4 MiB) may be kept.
        let mut mem = GuestMemory::new(BASE, 32 << 20);
        mem.map(BASE, 32 * PAGE_SIZE, Prot::rw()).unwrap();
        k.shm.attach_pool(&mem);
        let mut v = DummyVcpu;
        let (path, buf) = (BASE, BASE + PAGE_SIZE);
        put_str(&mut mem, path, "/src/f");
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, path, 0, 0, 0, 0],
        ) as u64;
        let want =
            |off: u64, n: u64| -> Vec<u8> { (off..off + n).map(|i| (i % 251) as u8).collect() };
        let held = || {
            k.page_cache
                .lock()
                .unwrap()
                .files
                .values()
                .map(|o| o.resident())
                .sum::<u64>()
        };
        // Byte by byte through the first run: it is unpacked once.
        for off in 0..300 {
            let n = call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [fd, buf, 1, 0, 0, 0],
            );
            assert_eq!(n, 1);
            assert_eq!(mem.read_vec(buf, 1).unwrap(), want(off, 1));
        }
        assert_eq!(read(), run);
        // The rest in 64 KiB reads: each run once, and a file nothing maps
        // holds no more than its allowance between reads.
        let mut off = 300;
        loop {
            let n = call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [fd, buf, 16 * PAGE_SIZE, 0, 0, 0],
            );
            assert!(n >= 0, "{n}");
            if n == 0 {
                break;
            }
            let n = n as u64;
            assert_eq!(mem.read_vec(buf, n as usize).unwrap(), want(off, n));
            off += n;
            assert!(held() <= UNMAPPED_HELD, "{}", held());
        }
        assert_eq!(off, size);
        assert_eq!(read(), size, "each run unpacked once");
        // What it gave up is kept, and taken back when read again.
        let fa = mem.allocator();
        let kept = || fa.lock().unwrap().kept_pages();
        let before = kept();
        assert!(before + held() >= size / PAGE_SIZE, "{before}");
        for at in [size - 64, 0, 5 * run + 7] {
            let n = call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Pread64,
                [fd, buf, 64, at, 0, 0],
            );
            assert_eq!(n, 64);
            assert_eq!(mem.read_vec(buf, 64).unwrap(), want(at, 64));
        }
        assert_eq!(read(), size, "nothing unpacked again");
        assert!(kept() < before);
    }
}
