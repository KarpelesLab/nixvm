//! `mach_vm_remap` with `copy = FALSE`: the same pages in two places.
//!
//! XNU answers it by having the new mapping point at the source's VM
//! objects: a store through either is read through the other, in one task
//! (a ring buffer mapped twice, a JIT's writable view of its code) or in
//! two (a tool reading a stopped task's heap without copying it).
//!
//! Here memory two mappings share is a shared-memory object
//! ([`FileObj`]), as `MAP_SHARED` memory is. A stretch of the source that
//! is one already (a shared mapping, or memory an earlier remap shared) is
//! mapped again as it is. A private stretch is made one first
//! ([`share_out`]): its pages' contents go into a new object, which then
//! replaces them in the source, at the same addresses with the same
//! protections — the source reads what it read, and now shares it. A page
//! nothing was ever stored in stays a hole of the object, filled when
//! first touched.
//!
//! **Inheritance.** What `fork` gives a child of a mapping is the
//! mapping's own to say (`vm_inherit_t`), not the memory's: the source's
//! stretch stays memory a child gets a copy of (`VM_INHERIT_COPY`, what
//! private memory is), and the new mapping is what the call asked for —
//! shared with the child, copied for it, or absent from it. The kernel's
//! `fork` shares shared memory, so the stretches a child is to have a copy
//! of are kept by their task ([`Copied`]) and made the child's own when it
//! is forked ([`privatize`]); `VM_INHERIT_NONE` is `MADV_DONTFORK`.

use std::sync::{Arc, Weak};

use super::task::{KERN_INVALID_ADDRESS, KERN_NOT_SUPPORTED, KERN_PROTECTION_FAILURE};
use crate::fs::OpenPath;
use crate::vcpu::filemap::{FileMap, FileObj};
use crate::vcpu::mem::PAGE_SIZE;
use crate::vcpu::{GuestMemory, Prot};

/// `KERN_RESOURCE_SHORTAGE`.
pub(super) const KERN_RESOURCE_SHORTAGE: i32 = 6;

/// `VM_INHERIT_COPY` and `VM_INHERIT_NONE` (`VM_INHERIT_SHARE` is 0).
pub(super) const VM_INHERIT_COPY: u32 = 1;
pub(super) const VM_INHERIT_NONE: u32 = 2;

/// The most stretches a task keeps as [`Copied`]: a remap past it (with
/// none of them gone) is `KERN_RESOURCE_SHORTAGE`.
const MAX_COPIED: usize = 4096;

/// A stretch of a remapped range: `len` bytes at `off` into it, pages of
/// `obj` from page `pgoff`, which the source maps with `prot`.
#[derive(Debug, Clone)]
pub(super) struct Piece {
    off: u64,
    len: u64,
    prot: Prot,
    obj: Arc<FileObj>,
    pgoff: u64,
    /// Whether a mapping of it may ever be written (a file opened read-only
    /// mapped shared may not).
    maywrite: bool,
    name: Arc<str>,
    dev: u64,
    ino: u64,
    /// The file it's written back to, if it's of one.
    file: Option<OpenPath>,
    /// It was the source's private memory until now.
    #[cfg(test)]
    fresh: bool,
}

/// A stretch a task shares with another mapping that a child it forks gets
/// a copy of: `len` bytes at `addr`, mapping `obj` from page `pgoff`.
#[derive(Debug, Clone)]
pub(super) struct Copied {
    addr: u64,
    len: u64,
    obj: Weak<FileObj>,
    pgoff: u64,
}

impl Copied {
    /// Whether the page at `va` of `m` is still this stretch's.
    fn has(&self, m: &GuestMemory, obj: &Arc<FileObj>, va: u64) -> bool {
        shared_object(m, va).is_some_and(|(map, idx)| {
            map.obj.as_ref().is_some_and(|o| Arc::ptr_eq(o, obj))
                && idx == self.pgoff + (va - self.addr) / PAGE_SIZE
        })
    }
}

/// The stretches of a task a forked child gets copies of.
#[derive(Debug, Default)]
pub(super) struct CopiedSet(Vec<Copied>);

impl CopiedSet {
    /// How many more it takes.
    fn room(&self) -> usize {
        MAX_COPIED.saturating_sub(self.0.len())
    }

    /// Forget the stretches `m`, the task's memory, maps no more: it
    /// unmapped them, or mapped something else there.
    fn prune(&mut self, m: &GuestMemory) {
        let maps = m.file_maps();
        self.0.retain(|c| {
            let Some(obj) = c.obj.upgrade() else {
                return false;
            };
            // (Mappings come in address order and don't overlap.)
            let first = maps.partition_point(|(_, end, _)| *end <= c.addr);
            maps[first..]
                .iter()
                .take_while(|(start, ..)| *start < c.addr + c.len)
                .any(|(start, ..)| c.has(m, &obj, (*start).max(c.addr)))
        });
        // (A mapping made again where it was is kept once.)
        self.0
            .sort_by_key(|c| (c.addr, c.len, c.pgoff, c.obj.as_ptr() as usize));
        self.0.dedup_by(|a, b| {
            a.addr == b.addr && a.len == b.len && a.pgoff == b.pgoff && a.obj.ptr_eq(&b.obj)
        });
    }

    /// Make room for `n` more, forgetting what `m` maps no more if it takes
    /// that.
    ///
    /// # Errors
    /// `KERN_RESOURCE_SHORTAGE` with [`MAX_COPIED`] of them still mapped.
    fn reserve(&mut self, n: usize, m: &GuestMemory) -> Result<(), i32> {
        if self.room() < n {
            self.prune(m);
        }
        if self.room() < n {
            return Err(KERN_RESOURCE_SHORTAGE);
        }
        Ok(())
    }

    /// Keep the stretches of `pieces` as mapped at `addr` in `m`, the
    /// task's memory: a new mapping made with `VM_INHERIT_COPY`.
    ///
    /// # Errors
    /// `KERN_RESOURCE_SHORTAGE` past [`MAX_COPIED`] of them.
    pub(super) fn add(&mut self, pieces: &[Piece], addr: u64, m: &GuestMemory) -> Result<(), i32> {
        let mut more: Vec<Copied> = Vec::new();
        for p in pieces {
            // One stretch for as long as one object goes on.
            if let Some(last) = more.last_mut()
                && last.addr + last.len == addr + p.off
                && last.obj.ptr_eq(&Arc::downgrade(&p.obj))
                && last.pgoff + last.len / PAGE_SIZE == p.pgoff
            {
                last.len += p.len;
                continue;
            }
            more.push(Copied {
                addr: addr + p.off,
                len: p.len,
                obj: Arc::downgrade(&p.obj),
                pgoff: p.pgoff,
            });
        }
        self.reserve(more.len(), m)?;
        self.0.extend(more);
        Ok(())
    }

    /// What a forked child starts from: the same stretches, to be made its
    /// own ([`privatize`]).
    pub(super) fn snapshot(&self) -> Vec<Copied> {
        self.0.clone()
    }
}

/// The shared mapping of an object covering `addr` in `m`, and the file
/// page `addr` is.
fn shared_object(m: &GuestMemory, addr: u64) -> Option<(FileMap, u64)> {
    m.file_map_at(addr)
        .filter(|(map, _)| map.shared && map.obj.is_some())
}

/// What a private page is a mapping of: a file's page (the private mapping
/// of one), or nothing.
type Origin = Option<(FileMap, u64)>;

/// Whether the private page `pages` after one of `a` goes on as `b`: the
/// next page of the same file, or anonymous memory after anonymous memory.
fn goes_on(a: &Origin, b: &Origin, pages: u64) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some((x, ix)), Some((y, iy))) => {
            let same = match (&x.obj, &y.obj) {
                (Some(x), Some(y)) => Arc::ptr_eq(x, y),
                (None, None) => true,
                _ => false,
            };
            same && x.name == y.name && x.dev == y.dev && x.ino == y.ino && *iy == ix + pages
        }
        _ => false,
    }
}

/// A run of pages `share_out` deals with at once.
enum Run {
    /// Pages of one shared object, protected alike: mapped again as it is.
    Shared {
        at: u64,
        len: u64,
        prot: Prot,
        map: FileMap,
        pgoff: u64,
    },
    /// Private memory of one origin: a new object for it.
    Private { at: u64, len: u64, origin: Origin },
}

/// `[addr, end)` of `m` as runs, in order; nothing is changed.
fn runs(m: &GuestMemory, addr: u64, end: u64) -> Result<Vec<Run>, i32> {
    let mut out = Vec::new();
    let mut at = addr;
    while at < end {
        let prot = m.page_prot(at).ok_or(KERN_INVALID_ADDRESS)?;
        let mut pages = 1;
        if let Some((map, pgoff)) = shared_object(m, at) {
            // As far as the same object goes on with the same protection.
            while at + pages * PAGE_SIZE < end {
                let next = at + pages * PAGE_SIZE;
                let on = m.page_prot(next) == Some(prot)
                    && shared_object(m, next).is_some_and(|(n, idx)| {
                        idx == pgoff + pages
                            && n.maywrite == map.maywrite
                            && matches!((&n.obj, &map.obj), (Some(x), Some(y)) if Arc::ptr_eq(x, y))
                    });
                if !on {
                    break;
                }
                pages += 1;
            }
            out.push(Run::Shared {
                at,
                len: pages * PAGE_SIZE,
                prot,
                map,
                pgoff,
            });
        } else if m.shared_phys(at).is_some() {
            // Frames shared with no object behind them (a System V
            // segment's): what keeps count of them wouldn't know of another
            // mapping.
            return Err(KERN_NOT_SUPPORTED);
        } else {
            let origin = m.file_map_at(at);
            while at + pages * PAGE_SIZE < end {
                let next = at + pages * PAGE_SIZE;
                let on = m.page_prot(next).is_some()
                    && shared_object(m, next).is_none()
                    && m.shared_phys(next).is_none()
                    && goes_on(&origin, &m.file_map_at(next), pages);
                if !on {
                    break;
                }
                pages += 1;
            }
            out.push(Run::Private {
                at,
                len: pages * PAGE_SIZE,
                origin,
            });
        }
        at += pages * PAGE_SIZE;
    }
    Ok(out)
}

/// Make `[addr, addr + len)` of `m` (page-aligned) memory other mappings
/// can share, and say what it is made of: its stretches in order. Pages
/// already shared stay as they are; private ones go into new shared-memory
/// objects (charged to `memcg`, an anonymous one numbered by `ino`), mapped
/// in their place — under the name they had, if they were a file's — and
/// kept in `kept`, the stretches of `m`'s task a forked child gets copies
/// of.
///
/// # Errors
/// Nothing is changed for a hole in the range (`KERN_INVALID_ADDRESS`),
/// for frames shared with no object (`KERN_NOT_SUPPORTED`) and with no room
/// in `kept` (`KERN_RESOURCE_SHORTAGE`). With no memory for an object's
/// pages (`KERN_RESOURCE_SHORTAGE` too) the stretches before it are shared
/// memory already, and kept.
pub(super) fn share_out(
    m: &mut GuestMemory,
    addr: u64,
    len: u64,
    memcg: u16,
    ino: &mut dyn FnMut() -> u64,
    kept: &mut CopiedSet,
) -> Result<Vec<Piece>, i32> {
    let end = addr.checked_add(len).ok_or(KERN_INVALID_ADDRESS)?;
    let runs = runs(m, addr, end)?;
    let new = runs
        .iter()
        .filter(|r| matches!(r, Run::Private { .. }))
        .count();
    kept.reserve(new, m)?;
    let mut out = Vec::new();
    for run in runs {
        match run {
            Run::Shared {
                at,
                len,
                prot,
                map,
                pgoff,
            } => out.push(Piece {
                off: at - addr,
                len,
                prot,
                obj: map.obj.expect("a shared object's mapping"),
                pgoff,
                maywrite: map.maywrite,
                name: map.name,
                dev: map.dev,
                ino: map.ino,
                file: map.file,
                #[cfg(test)]
                fresh: false,
            }),
            Run::Private { at, len, origin } => {
                // The object's pages are where the file's were, so that the
                // mapping reads as before to whoever asks what it maps.
                let (first, name, dev, number) = match origin {
                    Some((map, idx)) => (idx, map.name, map.dev, map.ino),
                    None => (0, "".into(), 0, ino()),
                };
                let obj = object_of(m, at, len, first, memcg)?;
                kept.0.push(Copied {
                    addr: at,
                    len,
                    obj: Arc::downgrade(&obj),
                    pgoff: first,
                });
                // Mapped in place of what it was made from, a protection at
                // a time.
                let stop = at + len;
                let mut run = at;
                while run < stop {
                    let prot = m.page_prot(run).ok_or(KERN_INVALID_ADDRESS)?;
                    let mut run_end = run + PAGE_SIZE;
                    while run_end < stop && m.page_prot(run_end) == Some(prot) {
                        run_end += PAGE_SIZE;
                    }
                    let piece = Piece {
                        off: run - addr,
                        len: run_end - run,
                        prot,
                        obj: Arc::clone(&obj),
                        pgoff: first + (run - at) / PAGE_SIZE,
                        maywrite: true,
                        name: Arc::clone(&name),
                        dev,
                        ino: number,
                        file: None,
                        #[cfg(test)]
                        fresh: true,
                    };
                    m.map_file(run, piece.len, prot, piece.map(true))
                        .map_err(|_| KERN_RESOURCE_SHORTAGE)?;
                    out.push(piece);
                    run = run_end;
                }
            }
        }
    }
    Ok(out)
}

/// A shared-memory object holding, from its page `first`, what
/// `[addr, addr + len)` of `m` (private memory, all mapped) reads: a page
/// that reads zeros is left a hole.
fn object_of(
    m: &mut GuestMemory,
    addr: u64,
    len: u64,
    first: u64,
    memcg: u16,
) -> Result<Arc<FileObj>, i32> {
    let size = (first * PAGE_SIZE)
        .checked_add(len)
        .ok_or(KERN_RESOURCE_SHORTAGE)?;
    let obj = FileObj::new(m.phys_arc(), m.allocator(), size, true);
    let mut page = vec![0u8; PAGE_SIZE as usize];
    for i in 0..len / PAGE_SIZE {
        let va = addr + i * PAGE_SIZE;
        // A page with no frame that no file fills reads zeros.
        if !m.is_resident(va) && m.file_map_at(va).is_none() {
            continue;
        }
        let prot = m.page_prot(va).ok_or(KERN_INVALID_ADDRESS)?;
        let hidden = !prot.contains(Prot::READ);
        if hidden && m.protect(va, PAGE_SIZE, Prot::READ).is_err() {
            return Err(KERN_RESOURCE_SHORTAGE);
        }
        let read = m.read(va, &mut page);
        if hidden {
            let _ = m.protect(va, PAGE_SIZE, prot);
        }
        // (Past the end of a mapped file: nothing to keep.)
        if read.is_ok() && page.iter().any(|&b| b != 0) {
            obj.fill(first + i, &page, memcg)
                .map_err(|_| KERN_RESOURCE_SHORTAGE)?;
        }
    }
    Ok(obj)
}

impl Piece {
    /// The mapping of it; `writable` says whether this one may ever be made
    /// writable.
    fn map(&self, writable: bool) -> FileMap {
        FileMap {
            obj: Some(Arc::clone(&self.obj)),
            pgoff: self.pgoff,
            shared: true,
            maywrite: self.maywrite && writable,
            name: Arc::clone(&self.name),
            dev: self.dev,
            ino: self.ino,
            file: self.file.clone(),
        }
    }
}

/// Whether every stretch of `pieces` may be mapped writable.
pub(super) fn may_write(pieces: &[Piece]) -> bool {
    pieces.iter().all(|p| p.maywrite)
}

/// Map `pieces` at `at` in `m` (a range the caller reserved there), each
/// with `prot`, or as its source maps it (`None`); `writable` says whether
/// the mapping may ever be made writable.
///
/// # Errors
/// `KERN_PROTECTION_FAILURE` for a stretch that can't be mapped writable,
/// `KERN_RESOURCE_SHORTAGE` with no memory for the mapping.
pub(super) fn map_in(
    m: &mut GuestMemory,
    at: u64,
    pieces: &[Piece],
    prot: Option<Prot>,
    writable: bool,
) -> Result<(), i32> {
    for p in pieces {
        let prot = prot.unwrap_or(p.prot);
        if prot.contains(Prot::WRITE) && !(p.maywrite && writable) {
            return Err(KERN_PROTECTION_FAILURE);
        }
        m.map_file(at + p.off, p.len, prot, p.map(writable))
            .map_err(|_| KERN_RESOURCE_SHORTAGE)?;
    }
    Ok(())
}

/// In `m`, a forked child's memory: every stretch of `copied` that still
/// maps its object becomes the child's own memory holding what the object
/// held at the fork. Stretches unmapped or mapped over since are skipped.
///
/// Returns whether all of it was done: with no memory for a copy, the
/// child has nothing mapped there (it must not share what it was to have a
/// copy of).
pub(super) fn privatize(m: &mut GuestMemory, copied: &[Copied]) -> bool {
    /// Bytes copied at a time.
    const CHUNK: u64 = 256 * PAGE_SIZE;
    let mut done = true;
    for c in copied {
        let Some(obj) = c.obj.upgrade() else {
            continue;
        };
        let end = c.addr + c.len;
        let mut at = c.addr;
        while at < end {
            let Some(prot) = m.page_prot(at).filter(|_| c.has(m, &obj, at)) else {
                at += PAGE_SIZE;
                continue;
            };
            let mut stop = at + PAGE_SIZE;
            while stop < end
                && stop - at < CHUNK
                && m.page_prot(stop) == Some(prot)
                && c.has(m, &obj, stop)
            {
                stop += PAGE_SIZE;
            }
            let mut bytes = vec![0u8; (stop - at) as usize];
            obj.read(c.pgoff * PAGE_SIZE + (at - c.addr), &mut bytes);
            let copy = m.map(at, stop - at, prot).is_ok()
                && bytes
                    .chunks(PAGE_SIZE as usize)
                    .enumerate()
                    .filter(|(_, page)| page.iter().any(|&b| b != 0))
                    .all(|(i, page)| m.write_init(at + i as u64 * PAGE_SIZE, page).is_ok());
            if !copy {
                let _ = m.unmap(at, stop - at);
                done = false;
            }
            at = stop;
        }
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1_0000;

    fn memory() -> GuestMemory {
        let mut m = GuestMemory::new(BASE, 256 * PAGE_SIZE);
        m.map(BASE, 8 * PAGE_SIZE, Prot::rw()).unwrap();
        m
    }

    fn number() -> impl FnMut() -> u64 {
        let mut n = 0;
        move || {
            n += 1;
            n
        }
    }

    fn share(m: &mut GuestMemory, addr: u64, len: u64, kept: &mut CopiedSet) -> Vec<Piece> {
        share_out(m, addr, len, 0, &mut number(), kept).unwrap()
    }

    #[test]
    fn private_memory_becomes_shared_and_reads_the_same() {
        let mut m = memory();
        let mut kept = CopiedSet::default();
        m.write(BASE + 8, b"kept").unwrap();
        m.write(BASE + 3 * PAGE_SIZE, b"third").unwrap();
        m.protect(BASE + 3 * PAGE_SIZE, PAGE_SIZE, Prot::READ)
            .unwrap();
        let pieces = share(&mut m, BASE, 4 * PAGE_SIZE, &mut kept);
        // Two stretches of one object: read-write, then read-only.
        assert_eq!(pieces.len(), 2);
        assert!(pieces.iter().all(|p| p.fresh) && may_write(&pieces));
        assert_eq!((pieces[0].off, pieces[0].len), (0, 3 * PAGE_SIZE));
        assert_eq!(pieces[1].prot, Prot::READ);
        assert_eq!(kept.0.len(), 1);
        assert_eq!(m.read_vec(BASE + 8, 4).unwrap(), b"kept");
        assert_eq!(m.read_vec(BASE + 3 * PAGE_SIZE, 5).unwrap(), b"third");
        assert_eq!(m.page_prot(BASE + 3 * PAGE_SIZE), Some(Prot::READ));
        // Mapped again elsewhere: one memory, both ways.
        let alias = BASE + 16 * PAGE_SIZE;
        map_in(&mut m, alias, &pieces, None, true).unwrap();
        assert_eq!(m.read_vec(alias + 8, 4).unwrap(), b"kept");
        m.write(alias + PAGE_SIZE, b"through the alias").unwrap();
        assert_eq!(
            m.read_vec(BASE + PAGE_SIZE, 17).unwrap(),
            b"through the alias"
        );
        m.write(BASE + 2 * PAGE_SIZE, b"and back").unwrap();
        assert_eq!(m.read_vec(alias + 2 * PAGE_SIZE, 8).unwrap(), b"and back");
        // Shared a second time, it is what it already was: nothing new is
        // kept.
        let again = share(&mut m, BASE, 4 * PAGE_SIZE, &mut kept);
        assert!(again.iter().all(|p| !p.fresh));
        assert_eq!(again.len(), 2);
        assert_eq!(kept.0.len(), 1);
    }

    #[test]
    fn a_hole_is_refused_and_changes_nothing() {
        let mut m = memory();
        let mut kept = CopiedSet::default();
        let r = share_out(
            &mut m,
            BASE + 6 * PAGE_SIZE,
            4 * PAGE_SIZE,
            0,
            &mut number(),
            &mut kept,
        );
        assert_eq!(r.unwrap_err(), KERN_INVALID_ADDRESS);
        assert!(m.file_map_at(BASE + 6 * PAGE_SIZE).is_none());
        assert!(kept.0.is_empty());
    }

    #[test]
    fn frames_shared_with_no_object_are_refused() {
        let mut m = memory();
        let mut kept = CopiedSet::default();
        m.map_shared_anon(BASE + 16 * PAGE_SIZE, PAGE_SIZE, Prot::rw())
            .unwrap();
        m.write(BASE + 16 * PAGE_SIZE, b"x").unwrap();
        let r = share_out(
            &mut m,
            BASE + 16 * PAGE_SIZE,
            PAGE_SIZE,
            0,
            &mut number(),
            &mut kept,
        );
        assert_eq!(r.unwrap_err(), KERN_NOT_SUPPORTED);
    }

    #[test]
    fn a_read_only_mapping_of_shared_memory_stays_read_only() {
        let mut m = memory();
        let mut kept = CopiedSet::default();
        m.write(BASE, b"data").unwrap();
        let pieces = share(&mut m, BASE, PAGE_SIZE, &mut kept);
        let alias = BASE + 16 * PAGE_SIZE;
        assert_eq!(
            map_in(&mut m, alias, &pieces, Some(Prot::rw()), false).unwrap_err(),
            KERN_PROTECTION_FAILURE
        );
        map_in(&mut m, alias, &pieces, Some(Prot::READ), false).unwrap();
        assert_eq!(m.read_vec(alias, 4).unwrap(), b"data");
        assert!(m.write_forbidden(alias, PAGE_SIZE));
        assert!(!m.write_forbidden(BASE, PAGE_SIZE));
        // Mapped from the read-only mapping, it can't be written either.
        let from_alias = share(&mut m, alias, PAGE_SIZE, &mut kept);
        assert!(!may_write(&from_alias));
    }

    #[test]
    fn a_forked_child_gets_its_own_copy_of_what_is_kept_for_it() {
        let mut m = memory();
        let mut kept = CopiedSet::default();
        m.write(BASE, b"before").unwrap();
        let pieces = share(&mut m, BASE, 2 * PAGE_SIZE, &mut kept);
        let alias = BASE + 16 * PAGE_SIZE;
        map_in(&mut m, alias, &pieces, None, true).unwrap();
        // (The alias is `VM_INHERIT_SHARE`: not kept.)
        let mut child = m.fork();
        assert!(privatize(&mut child, &kept.snapshot()));
        assert_eq!(child.read_vec(BASE, 6).unwrap(), b"before");
        child.write(BASE, b"child").unwrap();
        assert_eq!(m.read_vec(BASE, 6).unwrap(), b"before");
        m.write(BASE, b"parent").unwrap();
        assert_eq!(child.read_vec(BASE, 5).unwrap(), b"child");
        // The child's alias still is the parent's memory.
        assert_eq!(child.read_vec(alias, 6).unwrap(), b"parent");
        assert!(child.file_map_at(BASE).is_none());
    }

    #[test]
    fn stretches_kept_are_bounded_and_forgotten_with_their_mapping() {
        let mut m = GuestMemory::new(BASE, (2 * MAX_COPIED as u64 + 64) * PAGE_SIZE);
        m.map(BASE, 8 * PAGE_SIZE, Prot::rw()).unwrap();
        let mut kept = CopiedSet::default();
        let pieces = share(&mut m, BASE, PAGE_SIZE, &mut kept);
        // A mapping kept for a child, made and unmapped over and over (or
        // made again where it is), is forgotten when room is needed.
        let alias = BASE + 16 * PAGE_SIZE;
        let mut mine = CopiedSet::default();
        for i in 0..3 * MAX_COPIED {
            map_in(&mut m, alias, &pieces, None, true).unwrap();
            mine.add(&pieces, alias, &m).unwrap();
            if i % 2 == 0 {
                m.unmap(alias, PAGE_SIZE).unwrap();
            }
        }
        assert!(mine.0.len() <= MAX_COPIED);
        m.unmap(alias, PAGE_SIZE).unwrap();
        // Still mapped, each somewhere else, they are kept, and no more are
        // taken.
        let mut mine = CopiedSet::default();
        for i in 0..MAX_COPIED as u64 {
            let at = alias + 2 * i * PAGE_SIZE;
            map_in(&mut m, at, &pieces, None, true).unwrap();
            mine.add(&pieces, at, &m).unwrap();
        }
        let last = alias + 2 * MAX_COPIED as u64 * PAGE_SIZE;
        map_in(&mut m, last, &pieces, None, true).unwrap();
        assert_eq!(
            mine.add(&pieces, last, &m).unwrap_err(),
            KERN_RESOURCE_SHORTAGE
        );
        // The same for a source's own stretches: nothing is changed.
        let mut full = CopiedSet(mine.0.clone());
        let r = share_out(
            &mut m,
            BASE + PAGE_SIZE,
            PAGE_SIZE,
            0,
            &mut number(),
            &mut full,
        );
        assert_eq!(r.unwrap_err(), KERN_RESOURCE_SHORTAGE);
        assert!(m.file_map_at(BASE + PAGE_SIZE).is_none());
    }
}
