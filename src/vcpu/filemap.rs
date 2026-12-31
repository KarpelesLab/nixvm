//! The pages of a file, as the address spaces that map it see them.
//!
//! A [`FileObj`] is one file's pages in the shared frame pool: what every
//! `mmap` of the file maps, a fork child inherits, and `read`/`write` stay
//! coherent with. For a shared-memory file (a memfd, `/dev/shm`) the pages
//! *are* the file — it has no other contents — and a page nobody has written
//! is a hole, read as zero and given a frame on first touch, so a sparse
//! terabyte costs nothing until used. For any other file the kernel's page
//! cache fills the pages from the file before they're mapped.
//!
//! Mappings reach the pages lazily: a page is put in an address space's page
//! tables on its first touch ([`GuestMemory::file_fault`]), a touch past the
//! end of the file is `SIGBUS`, and a file shrinking under its mappings
//! ([`FileObj::set_size`]) bumps [`SHRINK_EPOCH`] so every address space drops
//! the pages it lost before it next runs ([`GuestMemory::revalidate_files`]).
//!
//! A store through a mapping is a change of the file, which its times show
//! ([`FileObj::watch_stores`]). Where the pages are the file, nothing is ever
//! written back that would find it, so the first store is caught instead: a
//! shared mapping's leaves start read-only, and the fault that makes them
//! writable, a page table's worth at a time, notes it. No later store there
//! costs anything.
//!
//! Locking: an object's own lock is taken before the frame allocator's, never
//! after — a caller holding the allocator must not touch an object.
//!
//! [`GuestMemory::file_fault`]: super::GuestMemory::file_fault
//! [`GuestMemory::revalidate_files`]: super::GuestMemory::revalidate_files

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::mem::PAGE_SIZE;
use super::phys::{FrameAllocator, KeepKey, PhysMem};
use crate::fs::{OpenPath, PageSource, Time};

/// Bumped whenever a mapped file loses pages (a shrinking `ftruncate`, a hole
/// punched), or the stores into it are to be caught again: every address space compares it with what it saw last.
pub static SHRINK_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Why a page of a file can't be had.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageError {
    /// It's past the end of the file: `SIGBUS` for a mapping, as on Linux.
    Beyond,
    /// The frame pool (or the memory cgroup) has no frame for it.
    NoMemory,
    /// Reading it from its [`PageSource`] failed: `SIGBUS`, as Linux has an
    /// I/O error in a fault.
    Io,
}

/// Pages read from a [`PageSource`] at a time, aligned: 128 KiB, a SquashFS
/// block — what a package file is read by anyway.
pub const SOURCE_RUN: u64 = 32;

/// One file's pages. See the module docs.
pub struct FileObj {
    phys: Arc<PhysMem>,
    fa: Arc<Mutex<FrameAllocator>>,
    inner: Mutex<Inner>,
    writers: Mutex<Writers>,
    /// Set while the pages may hold stores the file doesn't have: a shared
    /// mapping has been writable (not only one that could be made so) since
    /// there last was none.
    stored: AtomicBool,
    /// Set once a mapping could have stored into the pages: they may differ
    /// from the file's, and are written back before being dropped.
    dirty: AtomicBool,
    /// The [`SHRINK_EPOCH`] of the last time this file lost pages.
    shrunk_at: AtomicU64,
    /// A shared-memory file: these pages are its only contents.
    shmem: bool,
    /// Whether stores through mappings are to be caught, for the file's
    /// times.
    watched: AtomicBool,
    /// What has been caught (a leaf lock).
    stores: Mutex<Stores>,
    /// The [`SHRINK_EPOCH`] of the last [`Self::rearm`].
    armed_at: AtomicU64,
    /// Where the kernel last found the file (another file's pages come from
    /// it), for filling pages a mapping grows over.
    origin: Mutex<String>,
    /// Where pages the object doesn't hold yet are read from when touched,
    /// for a file whose contents never change; without one, the kernel fills
    /// the pages before mapping them.
    source: std::sync::OnceLock<Arc<dyn PageSource>>,
    /// The file the pages are of, for a file with a source: they're kept in
    /// the pool when this goes ([`FrameAllocator::keep`]), for the next
    /// object of the same file to take up ([`Self::keep_as`]).
    keep: std::sync::OnceLock<KeepKey>,
    /// The device window whose pages these are ([`Self::device`]), given
    /// up when the object goes.
    device: Option<u64>,
}

/// The shared mappings that could store into a file (`VM_SHARED` with
/// `VM_MAYWRITE`).
#[derive(Default)]
struct Writers {
    /// How many: what `F_SEAL_WRITE` waits for to be none.
    count: usize,
    /// While there are any, the file their stores are written back to
    /// (unless the pages are the file).
    file: Option<OpenPath>,
}

/// The stores caught of a watched file.
#[derive(Default)]
struct Stores {
    /// When the last one was, until its file's times say so.
    at: Option<Time>,
    /// One was caught since the mappings were last made to.
    caught: bool,
}

#[derive(Default)]
struct Inner {
    /// Page index → frame (the object's own reference).
    pages: BTreeMap<u64, u64>,
    /// The file's size in bytes.
    size: u64,
}

impl std::fmt::Debug for FileObj {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.lock().unwrap();
        f.debug_struct("FileObj")
            .field("size", &inner.size)
            .field("pages", &inner.pages.len())
            .field("shmem", &self.shmem)
            .finish_non_exhaustive()
    }
}

const PS: usize = PAGE_SIZE as usize;

impl FileObj {
    /// A file of `size` bytes with no pages yet, in the pool of `phys`/`fa`.
    #[must_use]
    pub fn new(
        phys: Arc<PhysMem>,
        fa: Arc<Mutex<FrameAllocator>>,
        size: u64,
        shmem: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            phys,
            fa,
            inner: Mutex::new(Inner {
                pages: BTreeMap::new(),
                size,
            }),
            writers: Mutex::default(),
            stored: AtomicBool::new(false),
            dirty: AtomicBool::new(false),
            shrunk_at: AtomicU64::new(0),
            watched: AtomicBool::new(false),
            stores: Mutex::default(),
            armed_at: AtomicU64::new(0),
            shmem,
            origin: Mutex::new(String::new()),
            source: std::sync::OnceLock::new(),
            keep: std::sync::OnceLock::new(),
            device: None,
        })
    }

    /// The pages of the device window at guest-physical `pa`
    /// (`PhysMem::map_device`), `len` bytes, as a shared-memory file:
    /// what a shared `mmap` of a device maps. Every page is there from the
    /// start (no hole is ever filled from the pool), and the window is given
    /// up (`PhysMem::unmap_device`) when the last mapping of the object
    /// goes with it.
    #[must_use]
    pub fn device(
        phys: Arc<PhysMem>,
        fa: Arc<Mutex<FrameAllocator>>,
        pa: u64,
        len: u64,
    ) -> Arc<Self> {
        let pages = (0..len.div_ceil(PAGE_SIZE))
            .map(|i| (i, pa + i * PAGE_SIZE))
            .collect();
        Arc::new(Self {
            phys,
            fa,
            inner: Mutex::new(Inner { pages, size: len }),
            writers: Mutex::default(),
            stored: AtomicBool::new(false),
            dirty: AtomicBool::new(false),
            shrunk_at: AtomicU64::new(0),
            watched: AtomicBool::new(false),
            stores: Mutex::default(),
            armed_at: AtomicU64::new(0),
            shmem: true,
            origin: Mutex::new(String::new()),
            source: std::sync::OnceLock::new(),
            keep: std::sync::OnceLock::new(),
            device: Some(pa),
        })
    }

    /// The pages are file `key`'s, which never changes (the object has a
    /// [`PageSource`]): take up the pages kept of it since its last object
    /// went, and keep them again when this one goes. The first key given
    /// stays; without a source, or of a different size, nothing is done.
    pub fn keep_as(&self, key: KeepKey) {
        if !self.has_source() || self.keep.get().is_some() {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        if inner.size != key.size || self.keep.set(key).is_err() {
            return;
        }
        let mut fa = self.fa.lock().unwrap();
        let Some(pages) = self.keep.get().and_then(|key| fa.adopt(key)) else {
            return;
        };
        if inner.pages.is_empty() {
            // The usual case: nothing read yet, so the kept pages are all.
            let reused = pages.len() as u64;
            inner.pages = pages;
            drop(fa);
            drop(inner);
            crate::kernel::stats::bytes(crate::kernel::stats::Bytes::Kept, reused * PAGE_SIZE);
            return;
        }
        let mut reused = 0;
        for (idx, f) in pages {
            if let std::collections::btree_map::Entry::Vacant(e) = inner.pages.entry(idx) {
                e.insert(f);
                reused += 1;
            } else {
                fa.decref(f);
            }
        }
        drop(fa);
        drop(inner);
        crate::kernel::stats::bytes(crate::kernel::stats::Bytes::Kept, reused * PAGE_SIZE);
    }

    /// Read the pages not held yet from `src` as they're asked for (by a
    /// mapping's fault, or a kernel copy through it), the file's contents
    /// never changing. The first source given stays.
    pub fn set_source(&self, src: Arc<dyn PageSource>) {
        if !self.shmem {
            let _ = self.source.set(src);
        }
    }

    /// Whether pages come from a [`PageSource`] as they're touched.
    #[must_use]
    pub fn has_source(&self) -> bool {
        self.source.get().is_some()
    }

    /// With a source, give page `idx` (and the others of its aligned run not
    /// held yet) its frame from it, unless it has one. Called without the
    /// object's lock: the read may be slow, and racing fills keep the first.
    fn fill_from_source(&self, idx: u64, memcg: u16) -> Result<(), PageError> {
        let Some(src) = self.source.get() else {
            return Ok(());
        };
        let pages = {
            let inner = self.inner.lock().unwrap();
            if inner.pages.contains_key(&idx) || !Self::within(&inner, idx) {
                return Ok(());
            }
            inner.size.div_ceil(PAGE_SIZE)
        };
        let first = idx - idx % SOURCE_RUN;
        let end = (first + SOURCE_RUN).min(pages);
        if self.adopt_kept(first, end, idx) {
            return Ok(());
        }
        let t0 = crate::kernel::stats::start();
        let mut buf = vec![0u8; ((end - first) * PAGE_SIZE) as usize];
        let mut got = 0;
        while got < buf.len() {
            match src.read_at(first * PAGE_SIZE + got as u64, &mut buf[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return Err(PageError::Io),
            }
        }
        crate::kernel::stats::bytes(crate::kernel::stats::Bytes::SourceRead, got as u64);
        crate::kernel::stats::event(crate::kernel::stats::Event::SourceRead, t0);
        for (k, page) in buf.chunks(PS).enumerate() {
            let i = first + k as u64;
            match self.fill(i, page, memcg) {
                Ok(()) => {}
                // The page asked for must be had; the others are read-ahead.
                Err(e) if i == idx => return Err(e),
                Err(_) => break,
            }
        }
        Ok(())
    }

    /// Take back the pages of `[first, end)` this object gave the frame pool
    /// to keep ([`Self::shed_except`]): whether page `idx` is held now.
    fn adopt_kept(&self, first: u64, end: u64, idx: u64) -> bool {
        let Some(key) = self.keep.get() else {
            return false;
        };
        let mut inner = self.inner.lock().unwrap();
        let mut fa = self.fa.lock().unwrap();
        let got = fa.adopt_range(key, first, end);
        if got.is_empty() {
            return false;
        }
        let mut reused = 0;
        for (idx, f) in got {
            if let std::collections::btree_map::Entry::Vacant(e) = inner.pages.entry(idx) {
                e.insert(f);
                reused += 1;
            } else {
                fa.decref(f);
            }
        }
        drop(fa);
        let held = inner.pages.contains_key(&idx);
        drop(inner);
        crate::kernel::stats::bytes(crate::kernel::stats::Bytes::Kept, reused * PAGE_SIZE);
        held
    }

    /// Give the frame pool the pages outside `[first, end)` to keep, as it
    /// keeps those of a file nothing maps any more: bounded,
    /// and the first to go when memory is short. What a file only read (not
    /// mapped) does, so reading a big one through doesn't hold all of it;
    /// the pages are taken back as they're needed again. Only for a file
    /// that never changes ([`Self::keep_as`]), whose pages no mapping could
    /// have stored into.
    pub fn shed_except(&self, first: u64, end: u64) {
        let Some(key) = self.keep.get() else {
            return;
        };
        if self.dirty.load(Ordering::Acquire) {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        if key.size != inner.size {
            return;
        }
        let mut tail = inner.pages.split_off(&end);
        let mid = inner.pages.split_off(&first);
        let mut out = std::mem::replace(&mut inner.pages, mid);
        out.append(&mut tail);
        if out.is_empty() {
            return;
        }
        self.fa.lock().unwrap().keep(key.clone(), out);
    }

    /// Where the file was last found.
    #[must_use]
    pub fn origin(&self) -> String {
        self.origin.lock().unwrap().clone()
    }

    pub fn set_origin(&self, path: &str) {
        let mut o = self.origin.lock().unwrap();
        if *o != path {
            path.clone_into(&mut o);
        }
    }

    /// Whether the pages are the file (a memfd, `/dev/shm`).
    #[must_use]
    pub fn is_shmem(&self) -> bool {
        self.shmem
    }

    /// For a device's pages ([`FileObj::device`]): the guest-physical
    /// address of its window, where page 0 is.
    #[must_use]
    pub fn device_pa(&self) -> Option<u64> {
        self.device
    }

    #[must_use]
    pub fn size(&self) -> u64 {
        self.inner.lock().unwrap().size
    }

    /// How many pages hold a frame (`st_blocks`, in pages).
    #[must_use]
    pub fn resident(&self) -> u64 {
        self.inner.lock().unwrap().pages.len() as u64
    }

    /// Whether the page is in the file (pages up to its size rounded up).
    fn within(inner: &Inner, idx: u64) -> bool {
        idx < inner.size.div_ceil(PAGE_SIZE)
    }

    /// A frame for page `idx`, holding a new reference for the caller (a
    /// mapping): the page's own, or a fresh zeroed one for a hole, charged to
    /// memory cgroup `memcg`.
    ///
    /// # Errors
    /// [`PageError::Beyond`] past the end of the file, [`PageError::NoMemory`]
    /// with no frame to be had.
    pub fn get(&self, idx: u64, memcg: u16) -> Result<u64, PageError> {
        self.fill_from_source(idx, memcg)?;
        let mut inner = self.inner.lock().unwrap();
        if !Self::within(&inner, idx) {
            return Err(PageError::Beyond);
        }
        let mut fa = self.fa.lock().unwrap();
        if let Some(&f) = inner.pages.get(&idx) {
            fa.incref(f);
            return Ok(f);
        }
        fa.charge_to = memcg;
        let f = fa.alloc(&self.phys).ok_or(PageError::NoMemory)?;
        fa.incref(f);
        drop(fa);
        inner.pages.insert(idx, f);
        Ok(f)
    }

    /// Page `idx`'s frame, given one now if it's a hole, taking no reference:
    /// what names the page while it's the file's (a process-shared futex).
    ///
    /// # Errors
    /// As [`Self::get`].
    pub fn frame(&self, idx: u64, memcg: u16) -> Result<u64, PageError> {
        let f = self.get(idx, memcg)?;
        self.fa.lock().unwrap().decref(f);
        Ok(f)
    }

    /// Page `idx`'s frame if it has one, taking no reference: `None` for a
    /// hole (it reads as zero). A page its [`PageSource`] has is read now,
    /// charged to memory cgroup `memcg`.
    ///
    /// # Errors
    /// [`PageError::Beyond`] past the end of the file; for a page its source
    /// couldn't give, [`PageError::Io`] or [`PageError::NoMemory`].
    pub fn peek(&self, idx: u64, memcg: u16) -> Result<Option<u64>, PageError> {
        self.fill_from_source(idx, memcg)?;
        let inner = self.inner.lock().unwrap();
        if !Self::within(&inner, idx) {
            return Err(PageError::Beyond);
        }
        Ok(inner.pages.get(&idx).copied())
    }

    /// Page `idx`'s frame if it holds one now (reading nothing, taking no
    /// reference).
    #[must_use]
    pub fn held(&self, idx: u64) -> Option<u64> {
        self.inner.lock().unwrap().pages.get(&idx).copied()
    }

    /// Visit the held (page index, physical frame) pairs in order while the
    /// guest is stopped. A local handoff never faults in or reads a page.
    pub(crate) fn snapshot_frames(
        &self,
        mut visit: impl FnMut(u64, u64),
    ) -> Result<(), &'static str> {
        let inner = self.inner.lock().unwrap();
        if self.device.is_some() {
            return Err("a device mapping in shared RAM");
        }
        if let Some((&last, _)) = inner.pages.last_key_value()
            && !Self::within(&inner, last)
        {
            return Err("a page past the end of a memory object");
        }
        for (&index, &frame) in &inner.pages {
            visit(index, frame);
        }
        Ok(())
    }

    /// Take ownership of frames already validated and reserved in the new
    /// pool. Each reservation is the object's reference. Mappings acquire
    /// their own references later through `get`.
    pub(crate) fn adopt_frames(&self, first: u64, frames: &[u64]) -> Result<(), &'static str> {
        let mut inner = self.inner.lock().unwrap();
        let end = first
            .checked_add(frames.len() as u64)
            .filter(|&end| end <= inner.size.div_ceil(PAGE_SIZE))
            .ok_or("frames past the end of a memory object")?;
        if self.device.is_some() || inner.pages.range(first..end).next().is_some() {
            return Err("frames overlapping existing object pages");
        }
        inner.pages.extend((first..end).zip(frames.iter().copied()));
        Ok(())
    }

    /// Every page held, in order, with its contents: what a snapshot saves
    /// of the object.
    pub fn snapshot_pages(&self, mut f: impl FnMut(u64, &[u8; PS])) {
        let pages: Vec<(u64, u64)> = self
            .inner
            .lock()
            .unwrap()
            .pages
            .iter()
            .map(|(&i, &f)| (i, f))
            .collect();
        let mut buf = Box::new([0u8; PS]);
        for (idx, frame) in pages {
            self.phys.read(frame, &mut buf[..]);
            f(idx, &buf);
        }
    }

    /// How many pages it holds.
    #[must_use]
    pub fn held_count(&self) -> u64 {
        self.inner.lock().unwrap().pages.len() as u64
    }

    /// Whether page `idx` has a frame.
    #[must_use]
    pub fn has_page(&self, idx: u64) -> bool {
        self.inner.lock().unwrap().pages.contains_key(&idx)
    }

    /// The pages in `[first, end)` that have frames, in order.
    #[must_use]
    pub fn pages_in(&self, first: u64, end: u64) -> Vec<(u64, u64)> {
        let inner = self.inner.lock().unwrap();
        inner
            .pages
            .range(first..end)
            .map(|(&i, &f)| (i, f))
            .collect()
    }

    /// Which pages of `[first, end)` have a frame, in order.
    #[must_use]
    pub fn held_in(&self, first: u64, end: u64) -> Vec<u64> {
        let inner = self.inner.lock().unwrap();
        inner.pages.range(first..end).map(|(&i, _)| i).collect()
    }

    /// Read from byte `off` into `buf`, up to the end of the file (holes read
    /// as zero); how many bytes that was.
    pub fn read(&self, off: u64, buf: &mut [u8]) -> usize {
        let inner = self.inner.lock().unwrap();
        let n = inner.size.saturating_sub(off).min(buf.len() as u64) as usize;
        self.copy_out(&inner, off, &mut buf[..n]);
        n
    }

    /// Read from byte `off` into `buf` (up to the end of the file) from the
    /// pages held, if every page the read covers has a frame — or, with
    /// `fill` and a [`PageSource`], if the read lies within one aligned run
    /// of the source, which is read in first (as a fault would read it, so
    /// the pages a `read` brought in are there for the mappings, and the
    /// other way round). `None` if not: the caller reads the file another
    /// way.
    pub fn read_held(&self, off: u64, buf: &mut [u8], fill: bool, memcg: u16) -> Option<usize> {
        let size = self.size();
        if off >= size {
            return Some(0);
        }
        let n = (size - off).min(buf.len() as u64) as usize;
        if n == 0 {
            return Some(0);
        }
        let (first, end) = (off / PAGE_SIZE, (off + n as u64).div_ceil(PAGE_SIZE));
        let held = |inner: &Inner| inner.pages.range(first..end).count() as u64 == end - first;
        {
            let inner = self.inner.lock().unwrap();
            if held(&inner) {
                self.copy_out(&inner, off, &mut buf[..n]);
                return Some(n);
            }
        }
        if !fill || !self.has_source() || first / SOURCE_RUN != (end - 1) / SOURCE_RUN {
            return None;
        }
        self.fill_from_source(first, memcg).ok()?;
        let inner = self.inner.lock().unwrap();
        if !held(&inner) {
            return None;
        }
        self.copy_out(&inner, off, &mut buf[..n]);
        Some(n)
    }

    /// Read from byte `off` into `buf` (up to the end of the file) through
    /// the pages, reading those not held yet from the [`PageSource`] a whole
    /// aligned run at a time (as a fault reads them): a `read` of a file that
    /// never changes, so each run is unpacked once for every `read` and
    /// mapping of it. `None` without a source, or when a run couldn't be had
    /// (no frame, an I/O error): the caller reads the file another way.
    pub fn read_through(&self, off: u64, buf: &mut [u8], memcg: u16) -> Option<usize> {
        if !self.has_source() {
            return None;
        }
        let size = self.size();
        let n = size.saturating_sub(off).min(buf.len() as u64) as usize;
        if n == 0 {
            return Some(0);
        }
        let (first, end) = (off / PAGE_SIZE, (off + n as u64).div_ceil(PAGE_SIZE));
        let mut idx = first;
        while idx < end {
            let run_end = end.min((idx / SOURCE_RUN + 1) * SOURCE_RUN);
            // The first page of this run's part that isn't held, if any.
            let missing = {
                let inner = self.inner.lock().unwrap();
                (idx..run_end).find(|i| !inner.pages.contains_key(i))
            };
            if let Some(i) = missing {
                self.fill_from_source(i, memcg).ok()?;
            }
            idx = run_end;
        }
        let inner = self.inner.lock().unwrap();
        if inner.pages.range(first..end).count() as u64 != end - first {
            return None;
        }
        self.copy_out(&inner, off, &mut buf[..n]);
        Some(n)
    }

    /// Lay the pages that have frames over `buf`, which holds the file's
    /// bytes from `off` as another layer had them.
    pub fn overlay(&self, off: u64, buf: &mut [u8]) {
        let inner = self.inner.lock().unwrap();
        let end = off + buf.len() as u64;
        for (&idx, &frame) in inner.pages.range(off / PAGE_SIZE..end.div_ceil(PAGE_SIZE)) {
            let (lo, hi) = (off.max(idx * PAGE_SIZE), end.min((idx + 1) * PAGE_SIZE));
            if lo < hi {
                self.phys.read(
                    frame + lo % PAGE_SIZE,
                    &mut buf[(lo - off) as usize..(hi - off) as usize],
                );
            }
        }
    }

    fn copy_out(&self, inner: &Inner, off: u64, buf: &mut [u8]) {
        let mut done = 0usize;
        while done < buf.len() {
            let pos = off + done as u64;
            let in_page = (pos % PAGE_SIZE) as usize;
            let n = (buf.len() - done).min(PS - in_page);
            match inner.pages.get(&(pos / PAGE_SIZE)) {
                Some(&f) => self.phys.read(f + in_page as u64, &mut buf[done..done + n]),
                None => buf[done..done + n].fill(0),
            }
            done += n;
        }
    }

    /// Write `data` at byte `off`, giving holes frames as needed and growing
    /// the file if it ends past it (a shared-memory file's `write`).
    ///
    /// # Errors
    /// [`PageError::NoMemory`] with no frame for a page; what was written
    /// before it stays.
    pub fn write(&self, off: u64, data: &[u8], memcg: u16) -> Result<(), PageError> {
        let mut inner = self.inner.lock().unwrap();
        let mut done = 0usize;
        while done < data.len() {
            let pos = off + done as u64;
            let idx = pos / PAGE_SIZE;
            let in_page = (pos % PAGE_SIZE) as usize;
            let n = (data.len() - done).min(PS - in_page);
            let frame = if let Some(&f) = inner.pages.get(&idx) {
                f
            } else {
                let mut fa = self.fa.lock().unwrap();
                fa.charge_to = memcg;
                let f = fa.alloc(&self.phys).ok_or(PageError::NoMemory)?;
                drop(fa);
                inner.pages.insert(idx, f);
                f
            };
            self.phys
                .write(frame + in_page as u64, &data[done..done + n]);
            done += n;
            inner.size = inner.size.max(pos + n as u64);
        }
        Ok(())
    }

    /// Write `data` at byte `off` into the pages that have frames only (a
    /// write to the file another layer holds, kept coherent here).
    pub fn write_through(&self, off: u64, data: &[u8]) {
        let inner = self.inner.lock().unwrap();
        let end = off + data.len() as u64;
        for (&idx, &frame) in inner.pages.range(off / PAGE_SIZE..end.div_ceil(PAGE_SIZE)) {
            let (lo, hi) = (off.max(idx * PAGE_SIZE), end.min((idx + 1) * PAGE_SIZE));
            if lo < hi {
                self.phys.write(
                    frame + lo % PAGE_SIZE,
                    &data[(lo - off) as usize..(hi - off) as usize],
                );
            }
        }
    }

    /// Give page `idx` a frame holding `bytes` (the rest zero) unless it has
    /// one already: filling the page cache from the file.
    ///
    /// # Errors
    /// [`PageError::NoMemory`] with no frame for it.
    pub fn fill(&self, idx: u64, bytes: &[u8], memcg: u16) -> Result<(), PageError> {
        let mut inner = self.inner.lock().unwrap();
        if inner.pages.contains_key(&idx) {
            return Ok(());
        }
        let mut fa = self.fa.lock().unwrap();
        fa.charge_to = memcg;
        let f = fa.alloc(&self.phys).ok_or(PageError::NoMemory)?;
        drop(fa);
        self.phys.write(f, &bytes[..bytes.len().min(PS)]);
        inner.pages.insert(idx, f);
        Ok(())
    }

    /// The file is now `len` bytes: pages wholly past the end go (their
    /// frames live on in mappings until those drop them), the part of the
    /// last page past it reads zero, and a file that grew has holes to its
    /// new end. Mappings are told about lost pages through [`SHRINK_EPOCH`].
    pub fn set_size(&self, len: u64) {
        if self.device.is_some() {
            return; // a device's memory is the size it is
        }
        let mut inner = self.inner.lock().unwrap();
        let shrinking = len < inner.size;
        inner.size = len;
        if !shrinking {
            return;
        }
        let keep = len.div_ceil(PAGE_SIZE);
        let gone = inner.pages.split_off(&keep);
        if !len.is_multiple_of(PAGE_SIZE)
            && let Some(&f) = inner.pages.get(&(len / PAGE_SIZE))
        {
            let from = len % PAGE_SIZE;
            self.phys
                .write(f + from, &vec![0u8; (PAGE_SIZE - from) as usize]);
        }
        drop(inner);
        self.lost_pages();
        if !gone.is_empty() {
            let mut fa = self.fa.lock().unwrap();
            for f in gone.into_values() {
                fa.decref(f);
            }
        }
    }

    /// Zero `[off, off + len)` (within the file), dropping the frames of the
    /// pages wholly inside it — a punched hole (`FALLOC_FL_PUNCH_HOLE`,
    /// `MADV_REMOVE`).
    pub fn punch(&self, off: u64, len: u64) {
        if self.device.is_some() {
            return; // a device's pages aren't the object's to drop
        }
        let mut inner = self.inner.lock().unwrap();
        let end = off.saturating_add(len).min(inner.size);
        if end <= off {
            return;
        }
        let (first_whole, end_whole) = (off.div_ceil(PAGE_SIZE), end / PAGE_SIZE);
        let mut gone = Vec::new();
        if first_whole < end_whole {
            let tail = inner.pages.split_off(&end_whole);
            gone = inner.pages.split_off(&first_whole).into_values().collect();
            inner.pages.extend(tail);
        }
        for (&idx, &frame) in inner.pages.range(off / PAGE_SIZE..end.div_ceil(PAGE_SIZE)) {
            let (lo, hi) = (off.max(idx * PAGE_SIZE), end.min((idx + 1) * PAGE_SIZE));
            if lo < hi {
                self.phys
                    .write(frame + lo % PAGE_SIZE, &vec![0u8; (hi - lo) as usize]);
            }
        }
        drop(inner);
        if !gone.is_empty() {
            self.lost_pages();
            let mut fa = self.fa.lock().unwrap();
            for f in gone {
                fa.decref(f);
            }
        }
    }

    fn lost_pages(&self) {
        let epoch = SHRINK_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
        self.shrunk_at.store(epoch, Ordering::Release);
    }

    /// Catch stores through shared mappings of the file, from its first
    /// mapping on: it has times to show them.
    pub fn watch_stores(&self) {
        self.watched.store(true, Ordering::Relaxed);
    }

    /// Whether a shared mapping's pages are to be mapped read-only until the
    /// first store ([`Self::watch_stores`]).
    #[must_use]
    pub fn watched(&self) -> bool {
        self.watched.load(Ordering::Relaxed)
    }

    /// A first store through a mapping was caught, now.
    pub fn store_caught(&self) {
        let mut s = self.stores.lock().unwrap();
        s.at = Some(Time::now());
        s.caught = true;
    }

    /// When the last store caught was, if that hasn't been asked before.
    #[must_use]
    pub fn take_stored(&self) -> Option<Time> {
        self.stores.lock().unwrap().at.take()
    }

    /// [`Self::take_stored`], leaving it to be taken.
    #[must_use]
    pub fn stored(&self) -> Option<Time> {
        self.stores.lock().unwrap().at
    }

    /// The file was given times: catch the next store through any mapping,
    /// wherever there was one before.
    pub fn rearm(&self) {
        if std::mem::take(&mut self.stores.lock().unwrap().caught) {
            let epoch = SHRINK_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
            self.armed_at.store(epoch, Ordering::Release);
        }
    }

    /// The [`SHRINK_EPOCH`] of the last [`Self::rearm`].
    #[must_use]
    pub fn armed_at(&self) -> u64 {
        self.armed_at.load(Ordering::Acquire)
    }

    /// The [`SHRINK_EPOCH`] of the last time this file lost pages.
    #[must_use]
    pub fn shrunk_at(&self) -> u64 {
        self.shrunk_at.load(Ordering::Acquire)
    }

    /// How many shared mappings could store into the file.
    #[must_use]
    pub fn writable_maps(&self) -> usize {
        self.writers.lock().unwrap().count
    }

    /// Note that a shared mapping of the file is writable.
    pub fn note_stores(&self) {
        self.stored.store(true, Ordering::Release);
    }

    /// Whether the pages may hold stores the file doesn't have.
    #[must_use]
    pub fn may_hold_stores(&self) -> bool {
        self.stored.load(Ordering::Acquire) && !self.shmem
    }

    /// The file to write the pages' stores back to, if they may hold any.
    #[must_use]
    pub fn stores_for(&self) -> Option<OpenPath> {
        if !self.may_hold_stores() {
            return None;
        }
        self.writers.lock().unwrap().file.clone()
    }

    /// Whether a mapping could have stored into the pages since they were
    /// filled (they may differ from the file's), clearing the mark when `clear`.
    pub fn take_dirty(&self, clear: bool) -> bool {
        if clear {
            self.dirty.swap(false, Ordering::AcqRel)
        } else {
            self.dirty.load(Ordering::Acquire)
        }
    }

    /// Note that a mapping may store into the pages.
    pub fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }
}

impl Drop for FileObj {
    fn drop(&mut self) {
        if let Some(pa) = self.device {
            // No page of the allocator's: nothing to give back but the window.
            self.phys.unmap_device(pa);
            return;
        }
        let inner = self.inner.get_mut().unwrap();
        let pages = std::mem::take(&mut inner.pages);
        if pages.is_empty() {
            return;
        }
        // A file that never changes keeps its pages for its next mapper,
        // unless a mapping could have stored into them.
        let keep = self
            .keep
            .take()
            .filter(|k| k.size == inner.size && !*self.dirty.get_mut());
        let mut fa = self.fa.lock().unwrap();
        if let Some(key) = keep {
            fa.keep(key, pages);
            return;
        }
        for f in pages.into_values() {
            fa.decref(f);
        }
    }
}

/// A shared mapping that could store into its file, counted in
/// [`FileObj::writable_maps`] for as long as it lives (a copy — a fork
/// child's, a split mapping's — counts again). The last one goes after what
/// its mapping stored was written back.
#[derive(Debug)]
pub struct WriteRef(Arc<FileObj>);

impl WriteRef {
    #[must_use]
    pub fn new(obj: &Arc<FileObj>, file: Option<&OpenPath>) -> Self {
        let mut writers = obj.writers.lock().unwrap();
        writers.count += 1;
        if writers.file.is_none() && !obj.shmem {
            writers.file = file.cloned();
        }
        drop(writers);
        obj.mark_dirty();
        Self(Arc::clone(obj))
    }
}

impl Clone for WriteRef {
    fn clone(&self) -> Self {
        Self::new(&self.0, None)
    }
}

impl Drop for WriteRef {
    fn drop(&mut self) {
        let mut writers = self.0.writers.lock().unwrap();
        writers.count -= 1;
        if writers.count == 0 {
            self.0.stored.store(false, Ordering::Release);
            let file = writers.file.take();
            drop(writers);
            drop(file);
        }
    }
}

/// What a file mapping maps: which file, from which page, how, and what
/// `/proc/<pid>/maps` calls it.
#[derive(Debug, Clone)]
pub struct FileMap {
    /// The file's pages; `None` for a named mapping of frames installed
    /// otherwise (a SysV shared-memory attachment).
    pub obj: Option<Arc<FileObj>>,
    /// The file page the mapping starts at.
    pub pgoff: u64,
    /// `MAP_SHARED`: stores reach the file and every other mapper.
    pub shared: bool,
    /// Could be made writable (`VM_MAYWRITE`): `mprotect` to add `PROT_WRITE`
    /// is `EACCES` otherwise.
    pub maywrite: bool,
    /// What `/proc/<pid>/maps` names it, and its device and inode there.
    pub name: Arc<str>,
    pub dev: u64,
    pub ino: u64,
    /// The open file it is of (`vm_file`), which the mapping holds open for
    /// as long as it lives, and what a shared one's stores are written back
    /// to; `None` for what no filesystem has.
    pub file: Option<OpenPath>,
}

impl FileMap {
    /// The file a mapping's stores must be written back to, and its pages:
    /// a shared mapping's that may be written, unless the pages are the file
    /// (shared memory).
    #[must_use]
    pub fn written_back(&self) -> Option<(&OpenPath, &Arc<FileObj>)> {
        let obj = self.obj.as_ref().filter(|o| !o.is_shmem())?;
        let file = self.file.as_ref()?;
        (self.shared && self.maywrite).then_some((file, obj))
    }
}

/// A file mapping in an address space: [`FileMap`] over `pages` pages.
#[derive(Debug, Clone)]
pub(crate) struct FileVma {
    pub(crate) pages: usize,
    pub(crate) map: FileMap,
    /// Held while the mapping counts as writable.
    pub(crate) wref: Option<WriteRef>,
}

impl FileVma {
    pub(crate) fn new(pages: usize, map: FileMap) -> Self {
        let wref = match &map.obj {
            Some(obj) if map.shared && map.maywrite => Some(WriteRef::new(obj, map.file.as_ref())),
            _ => None,
        };
        Self { pages, map, wref }
    }

    /// The part of this mapping from `skip` pages in, `pages` long.
    pub(crate) fn slice(&self, skip: usize, pages: usize) -> Self {
        let mut map = self.map.clone();
        map.pgoff += skip as u64;
        Self {
            pages,
            map,
            wref: self.wref.clone(),
        }
    }
}

/// One line of `/proc/<pid>/maps`: `[start, end)` with one protection, one
/// kind of sharing and one backing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Region {
    pub start: u64,
    pub end: u64,
    pub prot: super::Prot,
    pub shared: bool,
    /// File offset in bytes (0 for anonymous memory).
    pub offset: u64,
    pub dev: u64,
    pub ino: u64,
    /// The file's name, or empty for anonymous memory.
    pub name: Arc<str>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    /// A file whose byte `i` is `i % 251`, counting the bytes read from it;
    /// `fail` makes every read an I/O error.
    #[derive(Debug)]
    struct Pattern {
        read: AtomicU64,
        size: u64,
        fail: bool,
    }

    impl PageSource for Pattern {
        fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.fail {
                return Err(std::io::Error::from_raw_os_error(5));
            }
            let n = self.size.saturating_sub(off).min(buf.len() as u64) as usize;
            for (k, b) in buf[..n].iter_mut().enumerate() {
                *b = ((off + k as u64) % 251) as u8;
            }
            self.read.fetch_add(n as u64, Ordering::Relaxed);
            Ok(n)
        }
    }

    fn want(off: u64, n: u64) -> Vec<u8> {
        (off..off + n).map(|i| (i % 251) as u8).collect()
    }

    fn sourced(size: u64, fail: bool) -> (super::super::GuestMemory, Arc<FileObj>, Arc<Pattern>) {
        let m = super::super::GuestMemory::new(0x1_0000, 4 * SOURCE_RUN * PAGE_SIZE);
        let src = Arc::new(Pattern {
            read: AtomicU64::new(0),
            size,
            fail,
        });
        let obj = FileObj::new(m.phys_arc(), m.allocator(), size, false);
        obj.set_source(Arc::clone(&src) as Arc<dyn PageSource>);
        (m, obj, src)
    }

    /// Host memory a "device" gives: two pages, noting when they go.
    #[repr(C, align(4096))]
    struct DevPages([u8; 2 * PS], Arc<std::sync::atomic::AtomicBool>);

    impl Drop for DevPages {
        fn drop(&mut self) {
            self.1.store(true, Ordering::Release);
        }
    }

    #[test]
    fn a_device_window_maps_host_memory_until_its_last_mapping_goes() {
        use super::super::mem::Prot;
        let mut m = super::super::GuestMemory::new(0x1_0000, 64 * PAGE_SIZE);
        let gone = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut dev = Box::new(DevPages([0; 2 * PS], Arc::clone(&gone)));
        dev.0[PS + 5] = 0x5a;
        let host = dev.0.as_mut_ptr();
        let phys = m.phys_arc();
        let len = 2 * PAGE_SIZE;
        // SAFETY: `dev` is the two pages at `host`, and the window owns it.
        let pa = unsafe { phys.map_device(host, len, true, dev) }.expect("a window");
        assert!(pa >= phys.len() as u64, "past the pool");
        let gen0 = phys.device_gen();
        let obj = FileObj::device(Arc::clone(&phys), m.allocator(), pa, len);
        let map = FileMap {
            obj: Some(obj),
            pgoff: 0,
            shared: true,
            maywrite: true,
            name: "/dev/nvidiactl".into(),
            dev: 6,
            ino: 1,
            file: None,
        };
        let va = 0x2_0000;
        m.map_file(va, len, Prot::rw(), map).expect("mapped");
        // Reads and writes through the guest's mapping reach the host pages.
        let mut b = [0u8; 1];
        m.read(va + PAGE_SIZE + 5, &mut b).unwrap();
        assert_eq!(b[0], 0x5a);
        m.write(va + 3, &[0xa5]).unwrap();
        // SAFETY: the window keeps the pages mapped; nothing else writes them.
        assert_eq!(unsafe { *host.add(3) }, 0xa5);
        // The pages are no frames of the pool's: nothing was counted.
        let used = m.frames_in_use();
        m.unmap(va, len).unwrap();
        assert!(m.frames_in_use() <= used);
        // The last mapping gone, so is the window (no hardware backend took
        // it: its memory goes at once).
        assert!(gone.load(Ordering::Acquire));
        assert_ne!(phys.device_gen(), gen0);
        phys.read(pa, &mut b);
        assert_eq!(b[0], 0, "nothing there any more");
    }

    #[test]
    fn a_hardware_backend_lets_a_window_go_only_once_unmapped() {
        let phys = PhysMem::new(16 * PS);
        let gone = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut dev = Box::new(DevPages([0; 2 * PS], Arc::clone(&gone)));
        let host = dev.0.as_mut_ptr();
        // SAFETY: as above.
        let pa = unsafe { phys.map_device(host, PAGE_SIZE, false, dev) }.unwrap();
        // A backend maps it...
        let live = phys.device_windows();
        assert_eq!(live.len(), 1);
        assert!(!live[0].writable());
        // ...a read-only window takes no stores...
        phys.write(pa, &[1]);
        // SAFETY: as above.
        assert_eq!(unsafe { *host }, 0);
        drop(live);
        // ...and it's given up: kept until the backend takes it.
        phys.unmap_device(pa);
        assert!(!gone.load(Ordering::Acquire));
        let retired = phys.take_retired();
        assert_eq!(retired.len(), 1);
        drop(retired);
        assert!(gone.load(Ordering::Acquire));
        // Its range is free again.
        let dev = Box::new(DevPages(
            [0; 2 * PS],
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        ));
        let host = dev.0.as_ptr().cast_mut();
        // SAFETY: as above.
        let again = unsafe { phys.map_device(host, PAGE_SIZE, true, dev) }.unwrap();
        assert_eq!(again, pa);
    }

    #[test]
    fn a_read_through_unpacks_each_run_it_covers_once() {
        let run = SOURCE_RUN * PAGE_SIZE;
        let size = 2 * run + 100;
        let (_m, obj, src) = sourced(size, false);
        let read = || src.read.load(Ordering::Relaxed);
        // Across the first two runs: both come in, whole.
        let mut buf = vec![0u8; 64];
        assert_eq!(obj.read_through(run - 8, &mut buf, 0), Some(64));
        assert_eq!(buf, want(run - 8, 64));
        assert_eq!(read(), 2 * run);
        // Byte by byte through them: from the pages, not the source.
        for off in (0..2 * run).step_by(4093) {
            assert_eq!(obj.read_through(off, &mut buf[..1], 0), Some(1));
            assert_eq!(buf[0], want(off, 1)[0]);
        }
        assert_eq!(read(), 2 * run, "held runs aren't read again");
        // The short last run, up to the end of the file; nothing past it.
        assert_eq!(obj.read_through(2 * run + 90, &mut buf, 0), Some(10));
        assert_eq!(buf[..10], want(2 * run + 90, 10)[..]);
        assert_eq!(read(), size);
        assert_eq!(obj.read_through(size, &mut buf, 0), Some(0));
        // A whole-file read is the pages the reads brought in.
        let mut all = vec![0u8; size as usize + 7];
        assert_eq!(obj.read_through(0, &mut all, 0), Some(size as usize));
        assert_eq!(all[..size as usize], want(0, size)[..]);
        assert_eq!(read(), size);
    }

    #[test]
    fn a_read_through_without_a_source_or_failing_is_left_to_the_caller() {
        let (_m, obj, _) = sourced(3 * PAGE_SIZE, true);
        let mut buf = [0u8; 16];
        assert_eq!(obj.read_through(0, &mut buf, 0), None);
        let m = super::super::GuestMemory::new(0x1_0000, 16 * PAGE_SIZE);
        let plain = FileObj::new(m.phys_arc(), m.allocator(), 3 * PAGE_SIZE, false);
        assert_eq!(plain.read_through(0, &mut buf, 0), None);
    }
}
