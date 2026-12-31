//! Read-ahead of the package files a program maps, on other cores.
//!
//! A file of `/pkg/main` is read as its mappings touch it, a block at a time,
//! and each read decompresses a SquashFS block — about 0.15 ms of the guest
//! waiting, per fault. When a program starts, the dynamic loader touches the
//! same parts of every library it maps, and touches them all: the dynamic
//! symbol, string, hash and relocation tables, and the whole writable
//! segment (relocations write the GOT and `.data.rel.ro`). Those parts are
//! known from the ELF headers alone, so as soon as a library is mapped
//! ([`Prefetch::new`]) a pool of worker threads reads them in parallel, and
//! the faults that follow mostly find their block decompressed already. A
//! small file that is not ELF (the loader's 5 MB `ld.so.cache`, which a
//! binary search touches all over) is read whole. Code is touched in runs:
//! a fault the read-ahead did not have reads the next few chunks ahead.
//!
//! What is read ahead is what a fault would read: the same verified reads of
//! the same [`PageSource`], only earlier. A block is handed out once (the
//! page cache keeps it then) and dropped; one not asked for is dropped with
//! the page source.
//!
//! It is on unless `NIXVM_APKG_PREFETCH=0` ([`DEFAULT_ON`]): since 0.0.9,
//! apkg reads a package's files in parallel, with a shared cache of
//! decompressed blocks, so the workers' reads overlap the guest's (a
//! `convert` ~13% faster, an `ffprobe -version` ~5%). Against apkg 0.0.7,
//! which held a lock per package while decompressing, it made runs ~30%
//! slower.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::Duration;

use crate::fs::PageSource;
use crate::timing::counters::PKG_AHEAD;

/// The read-ahead unit: what the page cache reads from a source at a time
/// (and a SquashFS block).
pub(super) const CHUNK: u64 = 128 << 10;

/// Most chunks read ahead for one file.
const MAX_CHUNKS: usize = 256;

/// Chunks read ahead after one a fault had to read itself.
const MISS_AHEAD: usize = 4;

/// Largest non-ELF file read whole.
const MAX_WHOLE: u64 = 8 << 20;

/// How long a fault waits for a worker already reading its chunk before
/// reading it itself.
const WAIT: Duration = Duration::from_millis(50);

/// Whether read-ahead is on when `NIXVM_APKG_PREFETCH` doesn't say (`1` or
/// `0`): on, now that apkg reads one package's files in parallel (see the
/// module's documentation).
const DEFAULT_ON: bool = true;

/// Whether read-ahead is on.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("NIXVM_APKG_PREFETCH").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => DEFAULT_ON,
    })
}

/// One chunk's read-ahead.
#[derive(Debug)]
enum Slot {
    /// Not read (nor planned to be, or not yet).
    Empty,
    /// A worker is reading it.
    Busy,
    /// Read, waiting for its fault.
    Ready(Vec<u8>),
    /// Handed out, or read by the fault itself: nothing more to do.
    Gone,
}

/// The read-ahead of one file.
#[derive(Debug)]
pub(super) struct Prefetch {
    me: Weak<Prefetch>,
    src: Arc<dyn PageSource>,
    size: u64,
    slots: Mutex<Vec<Slot>>,
    done: Condvar,
}

impl Prefetch {
    /// Start reading ahead the parts of `src` (`size` bytes) a program
    /// mapping it will touch. The read-ahead stops when the returned value
    /// is dropped.
    pub(super) fn new(src: Arc<dyn PageSource>, size: u64) -> Arc<Self> {
        let chunks = usize::try_from(size.div_ceil(CHUNK)).unwrap_or(usize::MAX);
        let pf = Arc::new_cyclic(|me| Self {
            me: me.clone(),
            src,
            size,
            slots: Mutex::new(
                std::iter::repeat_with(|| Slot::Empty)
                    .take(chunks)
                    .collect(),
            ),
            done: Condvar::new(),
        });
        pool().push(Task::Plan(Arc::downgrade(&pf)));
        pf
    }

    /// The file's bytes at `off` into `buf` if they were read ahead (all of
    /// them in one chunk), else `None`: then the caller reads them, and no
    /// worker will.
    pub(super) fn take(&self, off: u64, buf: &mut [u8]) -> Option<usize> {
        let k = usize::try_from(off / CHUNK).ok()?;
        let start = off % CHUNK;
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(slots.get(k), Some(Slot::Busy)) {
            slots = self
                .done
                .wait_timeout_while(slots, WAIT, |s| matches!(s[k], Slot::Busy))
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
        let last = (k as u64 + 1) * CHUNK >= self.size;
        let slot = slots.get_mut(k)?;
        let data = match std::mem::replace(slot, Slot::Gone) {
            Slot::Ready(data) => data,
            Slot::Empty => {
                // A miss: code and data are touched in runs, read the
                // chunks after this one ahead (first, before the plan's).
                let next: Vec<usize> = (k + 1..slots.len().min(k + 1 + MISS_AHEAD))
                    .filter(|&i| matches!(slots[i], Slot::Empty))
                    .collect();
                drop(slots);
                pool().push_first(next.into_iter().map(|i| Task::Chunk(self.me.clone(), i)));
                return None;
            }
            _ => return None,
        };
        let s = usize::try_from(start).ok()?.min(data.len());
        // all of it, or up to the end of the file
        if s + buf.len() > data.len() && !last {
            return None;
        }
        let n = buf.len().min(data.len() - s);
        buf[..n].copy_from_slice(&data[s..s + n]);
        Some(n)
    }

    /// The chunks worth reading ahead.
    fn plan(&self) -> Vec<usize> {
        let mut head = [0u8; 4096];
        let Ok(n) = read_full(&*self.src, 0, &mut head) else {
            return Vec::new();
        };
        let head = &head[..n];
        let chunks = |ranges: &[(u64, u64)]| {
            let mut v: Vec<usize> = ranges
                .iter()
                .filter(|&&(_, len)| len > 0)
                .flat_map(|&(off, len)| {
                    let end = off.saturating_add(len).min(self.size);
                    (off / CHUNK)..end.div_ceil(CHUNK)
                })
                .filter_map(|k| usize::try_from(k).ok())
                .collect();
            v.sort_unstable();
            v.dedup();
            v.truncate(MAX_CHUNKS);
            v
        };
        match elf_ranges(head, |off, buf| read_full(&*self.src, off, buf).ok()) {
            Some(ranges) => chunks(&ranges),
            None if !head.starts_with(b"\x7fELF") && self.size <= MAX_WHOLE => {
                chunks(&[(0, self.size)])
            }
            None => Vec::new(),
        }
    }

    /// Read chunk `k` ahead, unless it is no longer wanted.
    fn fill(&self, k: usize) {
        {
            let mut slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match slots.get_mut(k) {
                Some(s @ Slot::Empty) => *s = Slot::Busy,
                _ => return,
            }
        }
        let off = k as u64 * CHUNK;
        let len = CHUNK.min(self.size - off);
        let mut data = vec![0u8; usize::try_from(len).unwrap_or(0)];
        let got = PKG_AHEAD.time(|| read_full(&*self.src, off, &mut data));
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // (a fault that stopped waiting for it read it itself: Gone)
        if let Some(s @ Slot::Busy) = slots.get_mut(k) {
            *s = match got {
                Ok(n) if n == data.len() => Slot::Ready(data),
                // (a failed read is the fault's to report)
                _ => Slot::Gone,
            };
        }
        drop(slots);
        self.done.notify_all();
    }
}

/// Read `buf.len()` bytes of `src` at `off` (fewer at its end).
fn read_full(src: &dyn PageSource, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut got = 0;
    while got < buf.len() {
        match src.read_at(off + got as u64, &mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(got)
}

/// The file ranges `(offset, length)` of a 64-bit little-endian ELF object
/// (whose first bytes are `head`) the dynamic loader touches: its writable
/// segments, and the dynamic tables (hash, symbols, versions, strings,
/// relocations) its dynamic section points to. `read` reads the file.
fn elf_ranges(
    head: &[u8],
    read: impl Fn(u64, &mut [u8]) -> Option<usize>,
) -> Option<Vec<(u64, u64)>> {
    let u16_at = |b: &[u8], o: usize| {
        Some(u64::from(u16::from_le_bytes(
            b.get(o..o + 2)?.try_into().ok()?,
        )))
    };
    let u32_at = |b: &[u8], o: usize| {
        Some(u64::from(u32::from_le_bytes(
            b.get(o..o + 4)?.try_into().ok()?,
        )))
    };
    let u64_at = |b: &[u8], o: usize| Some(u64::from_le_bytes(b.get(o..o + 8)?.try_into().ok()?));
    // ELFCLASS64, ELFDATA2LSB
    if !head.starts_with(b"\x7fELF\x02\x01") {
        return None;
    }
    let phoff = usize::try_from(u64_at(head, 32)?).ok()?;
    let phentsize = usize::try_from(u16_at(head, 54)?).ok()?;
    let phnum = usize::try_from(u16_at(head, 56)?).ok()?;
    if phentsize < 56 {
        return None;
    }
    // (offset, vaddr, filesz) of each PT_LOAD
    let mut loads = Vec::new();
    let mut ranges = Vec::new();
    let mut dynamic = None;
    for i in 0..phnum.min(64) {
        let o = phoff.checked_add(i.checked_mul(phentsize)?)?;
        let ph = head.get(o..o + 56)?;
        let (kind, flags) = (u32_at(ph, 0)?, u32_at(ph, 4)?);
        let (off, vaddr, filesz) = (u64_at(ph, 8)?, u64_at(ph, 16)?, u64_at(ph, 32)?);
        match kind {
            // PT_LOAD
            1 => {
                loads.push((off, vaddr, filesz));
                // PF_W
                if flags & 2 != 0 {
                    ranges.push((off, filesz));
                }
            }
            // PT_DYNAMIC
            2 => dynamic = Some((off, filesz)),
            _ => {}
        }
    }
    let Some((doff, dlen)) = dynamic else {
        return Some(ranges);
    };
    let mut dynbuf = vec![0u8; usize::try_from(dlen.min(64 << 10)).ok()?];
    let n = read(doff, &mut dynbuf)?;
    let mut tags = std::collections::HashMap::new();
    for e in dynbuf[..n].as_chunks::<16>().0 {
        let (tag, val) = (u64_at(e, 0)?, u64_at(e, 8)?);
        if tag == 0 {
            break;
        }
        tags.insert(tag, val);
    }
    let file_off = |va: u64| {
        loads
            .iter()
            .find(|&&(_, v, len)| va >= v && va - v < len)
            .map(|&(off, v, _)| va - v + off)
    };
    // The tables are laid out together at the start of the file: from the
    // first of them to the end of the last whose size is known.
    const DT_GNU_HASH: u64 = 0x6fff_fef5;
    const DT_VERSYM: u64 = 0x6fff_fff0;
    const DT_VERDEF: u64 = 0x6fff_fffc;
    const DT_VERNEED: u64 = 0x6fff_fffe;
    // (table, its size's tag) — DT_STRTAB/STRSZ, DT_RELA/RELASZ,
    // DT_JMPREL/PLTRELSZ, DT_HASH, DT_SYMTAB, versions
    let tables = [
        (DT_GNU_HASH, None),
        (4, None),
        (6, None),
        (5, Some(10)),
        (DT_VERSYM, None),
        (DT_VERDEF, None),
        (DT_VERNEED, None),
        (7, Some(8)),
        (23, Some(2)),
    ];
    let (mut lo, mut hi) = (u64::MAX, 0);
    for (tag, size) in tables {
        if let Some(off) = tags.get(&tag).and_then(|&va| file_off(va)) {
            lo = lo.min(off);
            let len = size.and_then(|t| tags.get(&t)).copied().unwrap_or(0);
            hi = hi.max(off.saturating_add(len));
        }
    }
    if lo < hi {
        ranges.push((lo, hi - lo));
    }
    Some(ranges)
}

/// Work for the pool.
enum Task {
    /// Find what to read ahead of a file.
    Plan(Weak<Prefetch>),
    /// Read a chunk ahead.
    Chunk(Weak<Prefetch>, usize),
}

/// The worker threads and their queue.
struct Pool {
    queue: Mutex<VecDeque<Task>>,
    ready: Condvar,
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            queue: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
        }));
        // A few cores: the guest waits on one, the machine may be shared.
        let n = std::thread::available_parallelism().map_or(2, |n| (n.get() / 4).clamp(2, 8));
        for _ in 0..n {
            let _ = std::thread::Builder::new()
                .name("nixvm-prefetch".into())
                .spawn(move || pool.work());
        }
        pool
    })
}

impl Pool {
    /// Queue `tasks` before the others, in their order.
    fn push_first(&self, tasks: impl DoubleEndedIterator<Item = Task>) {
        let mut q = self
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut n = 0;
        for t in tasks.rev() {
            q.push_front(t);
            n += 1;
        }
        drop(q);
        if n > 0 {
            self.ready.notify_all();
        }
    }

    fn push(&self, t: Task) {
        self.queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back(t);
        self.ready.notify_one();
    }

    fn work(&self) {
        loop {
            let task = {
                let mut q = self
                    .queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                loop {
                    if let Some(t) = q.pop_front() {
                        break t;
                    }
                    q = self
                        .ready
                        .wait(q)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            };
            match task {
                Task::Plan(w) => {
                    let Some(pf) = w.upgrade() else { continue };
                    let plan = pf.plan();
                    let mut q = self
                        .queue
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.extend(plan.into_iter().map(|k| Task::Chunk(w.clone(), k)));
                    drop(q);
                    self.ready.notify_all();
                }
                Task::Chunk(w, k) => {
                    if let Some(pf) = w.upgrade() {
                        pf.fill(k);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file of `len` bytes whose byte `i` is `i % 251`, counting reads.
    #[derive(Debug)]
    struct Pattern {
        len: u64,
        head: Vec<u8>,
        reads: Mutex<Vec<u64>>,
    }

    impl PageSource for Pattern {
        fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
            self.reads.lock().unwrap().push(off);
            let n = buf.len().min(self.len.saturating_sub(off) as usize);
            for (i, b) in buf[..n].iter_mut().enumerate() {
                let at = off + i as u64;
                *b = self
                    .head
                    .get(at as usize)
                    .copied()
                    .unwrap_or((at % 251) as u8);
            }
            Ok(n)
        }
    }

    fn wait_ready(pf: &Prefetch, k: usize) {
        for _ in 0..2000 {
            if matches!(pf.slots.lock().unwrap()[k], Slot::Ready(_)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("chunk {k} never read ahead");
    }

    #[test]
    fn a_small_data_file_is_read_ahead_whole_and_handed_out_once() {
        let len = 3 * CHUNK + 100;
        let src = Arc::new(Pattern {
            len,
            head: b"glibc-ld.so.cache1.1".to_vec(),
            reads: Mutex::new(Vec::new()),
        });
        let pf = Prefetch::new(src.clone(), len);
        for k in 0..4 {
            wait_ready(&pf, k);
        }
        let mut buf = vec![0u8; CHUNK as usize];
        assert_eq!(pf.take(CHUNK, &mut buf), Some(CHUNK as usize));
        assert!(
            buf.iter()
                .enumerate()
                .all(|(i, &b)| b == ((CHUNK + i as u64) % 251) as u8)
        );
        // handed out once
        assert_eq!(pf.take(CHUNK, &mut buf), None);
        // the short last chunk
        assert_eq!(pf.take(3 * CHUNK, &mut buf), Some(100));
        assert_eq!(
            &buf[..3],
            &[
                (3 * CHUNK % 251) as u8,
                ((3 * CHUNK + 1) % 251) as u8,
                ((3 * CHUNK + 2) % 251) as u8
            ]
        );
        // the first chunk's bytes are the file's
        assert_eq!(pf.take(0, &mut buf), Some(CHUNK as usize));
        assert_eq!(&buf[..5], b"glibc");
    }

    #[test]
    fn a_big_data_file_is_not_read_ahead() {
        let len = MAX_WHOLE + 1;
        let src = Arc::new(Pattern {
            len,
            head: Vec::new(),
            reads: Mutex::new(Vec::new()),
        });
        let pf = Prefetch::new(src.clone(), len);
        std::thread::sleep(Duration::from_millis(50));
        // only the head was looked at (checked before the miss below, which
        // has the next chunks read ahead)
        assert!(src.reads.lock().unwrap().iter().all(|&o| o == 0));
        let mut buf = vec![0u8; 16];
        assert_eq!(pf.take(0, &mut buf), None);
    }

    #[test]
    fn a_miss_reads_the_next_chunks_ahead() {
        let len = MAX_WHOLE + 1;
        let src = Arc::new(Pattern {
            len,
            head: Vec::new(),
            reads: Mutex::new(Vec::new()),
        });
        let pf = Prefetch::new(src, len);
        let mut buf = vec![0u8; CHUNK as usize];
        // not read ahead: the caller reads it, the next ones are queued
        assert_eq!(pf.take(2 * CHUNK, &mut buf), None);
        for k in 3..3 + MISS_AHEAD {
            wait_ready(&pf, k);
        }
        assert_eq!(pf.take(3 * CHUNK, &mut buf), Some(CHUNK as usize));
        assert_eq!(buf[0], (3 * CHUNK % 251) as u8);
        let slots = pf.slots.lock().unwrap();
        assert!(matches!(slots[2], Slot::Gone));
        assert!(matches!(slots[1], Slot::Empty));
        assert!(matches!(slots[3 + MISS_AHEAD], Slot::Empty));
    }

    /// A 64-bit ELF header with program headers `phdrs` (type, flags,
    /// offset, vaddr, filesz).
    fn elf(phdrs: &[(u32, u32, u64, u64, u64)]) -> Vec<u8> {
        let mut h = vec![0u8; 64];
        h[..6].copy_from_slice(b"\x7fELF\x02\x01");
        h[32..40].copy_from_slice(&64u64.to_le_bytes());
        h[54..56].copy_from_slice(&56u16.to_le_bytes());
        h[56..58].copy_from_slice(&(phdrs.len() as u16).to_le_bytes());
        for &(t, f, off, va, sz) in phdrs {
            let mut p = vec![0u8; 56];
            p[0..4].copy_from_slice(&t.to_le_bytes());
            p[4..8].copy_from_slice(&f.to_le_bytes());
            p[8..16].copy_from_slice(&off.to_le_bytes());
            p[16..24].copy_from_slice(&va.to_le_bytes());
            p[32..40].copy_from_slice(&sz.to_le_bytes());
            h.extend(p);
        }
        h
    }

    #[test]
    fn elf_ranges_are_the_writable_segment_and_the_dynamic_tables() {
        // text at 0 (vaddr 0), data at 0x500000 (vaddr 0x600000), dynamic
        // section inside it
        let head = elf(&[
            (1, 5, 0, 0, 0x400000),
            (1, 6, 0x500000, 0x600000, 0x30000),
            (2, 6, 0x510000, 0x610000, 7 * 16),
        ]);
        let mut dynamic = Vec::new();
        // DT_GNU_HASH 0x300, DT_SYMTAB 0x1000, DT_STRTAB 0x9000 + STRSZ
        // 0x2000, DT_RELA 0x20000 + RELASZ 0x40000
        for (t, v) in [
            (0x6fff_fef5u64, 0x300u64),
            (6, 0x1000),
            (5, 0x9000),
            (10, 0x2000),
            (7, 0x20000),
            (8, 0x40000),
            (0, 0),
        ] {
            dynamic.extend(t.to_le_bytes());
            dynamic.extend(v.to_le_bytes());
        }
        let read = |off: u64, buf: &mut [u8]| {
            assert_eq!(off, 0x510000);
            let n = buf.len().min(dynamic.len());
            buf[..n].copy_from_slice(&dynamic[..n]);
            Some(n)
        };
        let r = elf_ranges(&head, read).unwrap();
        assert_eq!(r, vec![(0x500000, 0x30000), (0x300, 0x60000 - 0x300)]);
        // not ELF, or 32-bit: no ranges
        assert!(elf_ranges(b"glibc-ld.so.cache", |_, _| None).is_none());
        assert!(elf_ranges(b"\x7fELF\x01\x01", |_, _| None).is_none());
    }
}
