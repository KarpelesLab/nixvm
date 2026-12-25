//! A per-page table for a large, sparse address space.
//!
//! A guest reserves far more address space than it touches, and every `fork`
//! needs its own copy of the per-page tables. A flat `Vec` costs one entry per
//! page of *reservable* address space on every fork, whether used or not (tens
//! of MiB per process, outside any guest limit). This stores runs of pages in
//! chunks that exist only once written and are shared copy-on-write, so memory
//! follows what the guest actually uses. The chunks hang off directories,
//! shared copy-on-write the same way, so a clone (each `fork` makes four)
//! copies one small top-level table: a flat table of chunks still cost a
//! pointer per 16 MiB of reservable space, half a megabyte per table for a
//! big address space.

use std::ops::{Index, IndexMut};
use std::sync::Arc;

/// Pages per chunk: 16 MiB of address space.
const CHUNK: usize = 4096;

/// Chunks per directory: 8 GiB of address space.
const DIR: usize = 512;

/// Pages per directory.
const DIR_PAGES: usize = CHUNK * DIR;

type Chunk<T> = Arc<[T; CHUNK]>;
type Dir<T> = Arc<[Option<Chunk<T>>; DIR]>;

/// A table of `len` values of `T`, all initially `default`.
#[derive(Debug, Clone)]
pub(crate) struct PageVec<T> {
    dirs: Vec<Option<Dir<T>>>,
    len: usize,
    default: T,
    /// The chunk every whole chunk filled with one value shares, for each
    /// value so filled (a handful: the protections, a flag's two states).
    /// A slot that points at one of these is known to hold that value in
    /// every page without a look at its 4096 entries, which is what lets a
    /// reservation of terabytes be counted, searched and listed for the
    /// price of its slots. A write to such a chunk copies it first (this
    /// list holds a reference), so these never change.
    uniform: Vec<(T, Chunk<T>)>,
    /// How many slots hold a chunk of their own (not a shared uniform
    /// one): what the table costs the host, 4096 entries each. A clone
    /// counts the chunks it shares with its original as its own, as it
    /// will once either writes them.
    own: usize,
}

/// Whether `chunk` is one of the shared uniform chunks of `uniform`.
fn is_uniform<T>(uniform: &[(T, Chunk<T>)], chunk: &Chunk<T>) -> bool {
    uniform.iter().any(|(_, c)| Arc::ptr_eq(c, chunk))
}

impl<T: Copy + PartialEq> PageVec<T> {
    pub(crate) fn new(len: usize, default: T) -> Self {
        Self {
            dirs: vec![None; len.div_ceil(DIR_PAGES)],
            len,
            default,
            uniform: Vec::new(),
            own: 0,
        }
    }

    /// How many chunks of its own the table holds (see [`Self::own`]): a
    /// 16 MiB stretch of the address space in which not every page holds
    /// one value, or one written a page at a time.
    pub(crate) fn own_chunks(&self) -> usize {
        self.own
    }

    /// How many chunks of its own a write of pages `[first, end)` could
    /// add: one for each end of the range inside a chunk that has none.
    pub(crate) fn splits(&self, first: usize, end: usize) -> usize {
        if first >= end {
            return 0;
        }
        let own = |c: usize| match self.dirs.get(c / DIR) {
            Some(Some(dir)) => dir[c % DIR]
                .as_ref()
                .is_some_and(|chunk| !is_uniform(&self.uniform, chunk)),
            _ => false,
        };
        let (a, b) = (first / CHUNK, (end - 1) / CHUNK);
        let partial_a = !first.is_multiple_of(CHUNK) || (a == b && end - first < CHUNK);
        let partial_b = a != b && !end.is_multiple_of(CHUNK);
        usize::from(partial_a && !own(a)) + usize::from(partial_b && !own(b))
    }

    /// Give chunk `c` back if a write left it holding one value: the
    /// default (no chunk), or another (the shared uniform chunk), so that
    /// what a mapping cost the table goes when the mapping does.
    fn settle(&mut self, c: usize) {
        let Some(Some(dir)) = self.dirs.get(c / DIR) else {
            return;
        };
        let Some(chunk) = dir[c % DIR].as_ref() else {
            return;
        };
        if is_uniform(&self.uniform, chunk) {
            return;
        }
        let v = chunk[0];
        if chunk.iter().any(|x| *x != v) {
            return;
        }
        let with = (v != self.default).then(|| self.shared_chunk(v));
        let dir = Arc::make_mut(self.dirs[c / DIR].as_mut().expect("present"));
        dir[c % DIR] = with;
        self.own -= 1;
    }

    /// The value all of `chunk` holds, if it is one of the shared uniform
    /// chunks.
    fn shared_value(&self, chunk: &Chunk<T>) -> Option<T> {
        self.uniform
            .iter()
            .find(|(_, c)| Arc::ptr_eq(c, chunk))
            .map(|(v, _)| *v)
    }

    /// The shared chunk holding `v` in every page.
    fn shared_chunk(&mut self, v: T) -> Chunk<T> {
        if let Some((_, c)) = self.uniform.iter().find(|(x, _)| *x == v) {
            return Arc::clone(c);
        }
        let c: Chunk<T> = Arc::new([v; CHUNK]);
        self.uniform.push((v, Arc::clone(&c)));
        c
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The entry for page `p`, if `p` is in range.
    pub(crate) fn get(&self, p: usize) -> Option<&T> {
        (p < self.len).then(|| &self[p])
    }

    /// Reset every entry to the default, freeing all memory behind them.
    pub(crate) fn clear(&mut self) {
        self.dirs = Vec::new();
        self.uniform = Vec::new();
        self.own = 0;
    }

    /// Set pages `[first, end)` to `v`, a chunk at a time where the range
    /// covers whole chunks.
    pub(crate) fn fill(&mut self, first: usize, end: usize, v: T) {
        assert!(end <= self.len, "pages {first}..{end} out of range");
        if first >= end {
            return;
        }
        if self.dirs.is_empty() {
            if v == self.default {
                return;
            }
            self.dirs.resize(self.len.div_ceil(DIR_PAGES), None);
        }
        let default = self.default;
        // The whole chunks of a fill are one chunk, shared until a page of
        // it is written: a reservation of the whole address space (a guest
        // may map it) costs a pointer for every 16 MiB, not a chunk.
        let whole_chunks = first.next_multiple_of(CHUNK) + CHUNK <= end;
        let uniform = (v != default && whole_chunks).then(|| self.shared_chunk(v));
        let last = (end - 1) / CHUNK;
        let mut c = first / CHUNK;
        while c <= last {
            let (lo, hi) = (first.max(c * CHUNK), end.min((c + 1) * CHUNK));
            let whole = hi - lo == CHUNK;
            let slot = &mut self.dirs[c / DIR];
            if v == default {
                // Already the default: a directory never written a whole
                // directory at a time, so clearing a range costs what was
                // set in it.
                if slot.is_none() {
                    c = (c / DIR + 1) * DIR;
                    continue;
                }
                if slot.as_ref().unwrap()[c % DIR].is_none() {
                    c += 1;
                    continue;
                }
            }
            let dir = Arc::make_mut(slot.get_or_insert_with(|| Arc::new([const { None }; DIR])));
            let chunk = &mut dir[c % DIR];
            let was_own = chunk
                .as_ref()
                .is_some_and(|ch| !is_uniform(&self.uniform, ch));
            if whole {
                chunk.clone_from(&uniform);
                self.own -= usize::from(was_own);
            } else {
                let chunk = chunk.get_or_insert_with(|| Arc::new([default; CHUNK]));
                Arc::make_mut(chunk)[lo % CHUNK..lo % CHUNK + (hi - lo)].fill(v);
                self.own += usize::from(!was_own);
            }
            c += 1;
        }
        // Only the chunks at the ends were written in part.
        self.settle(first / CHUNK);
        if last != first / CHUNK {
            self.settle(last);
        }
    }

    /// How many of pages `[first, end)` hold `v`. A stretch never written
    /// is counted a directory at a time and a shared uniform chunk without
    /// a look inside, so the cost is what was written a page at a time.
    pub(crate) fn count(&self, first: usize, end: usize, v: T) -> usize {
        assert!(end <= self.len, "pages {first}..{end} out of range");
        let mut n = 0;
        self.walk(first, end, |lo, hi, part| {
            n += match part {
                Part::All(x) => usize::from(x == v) * (hi - lo),
                Part::Each(vals) => vals.iter().filter(|x| **x == v).count(),
            };
            true
        });
        n
    }

    /// The first of pages `[first, end)` whose value `pred` holds for, at
    /// the cost [`Self::count`] has.
    pub(crate) fn find(&self, first: usize, end: usize, pred: impl Fn(T) -> bool) -> Option<usize> {
        assert!(end <= self.len, "pages {first}..{end} out of range");
        let mut found = None;
        self.walk(first, end, |lo, _, part| {
            found = match part {
                Part::All(x) => pred(x).then_some(lo),
                Part::Each(vals) => vals.iter().position(|x| pred(*x)).map(|i| lo + i),
            };
            found.is_none()
        });
        found
    }

    /// Where the run of pages holding what page `p` holds ends, at `limit`
    /// at the latest.
    pub(crate) fn run_end(&self, p: usize, limit: usize) -> usize {
        let v = self[p];
        self.find(p, limit, |x| x != v).unwrap_or(limit)
    }

    /// Hand `visit` the pages `[first, end)` in order as stretches
    /// `[lo, hi)` that hold one value throughout ([`Part::All`]: a
    /// directory or a chunk never written, a shared uniform chunk) or the
    /// values of a chunk's pages ([`Part::Each`]), until it answers false.
    fn walk(
        &self,
        first: usize,
        end: usize,
        mut visit: impl FnMut(usize, usize, Part<'_, T>) -> bool,
    ) {
        if first >= end {
            return;
        }
        let last = (end - 1) / CHUNK;
        let mut c = first / CHUNK;
        while c <= last {
            let lo = first.max(c * CHUNK);
            let Some(Some(dir)) = self.dirs.get(c / DIR) else {
                // Nothing written in this directory (or anywhere).
                let next = (c / DIR + 1) * DIR;
                if !visit(lo, end.min(next * CHUNK), Part::All(self.default)) {
                    return;
                }
                c = next;
                continue;
            };
            let hi = end.min((c + 1) * CHUNK);
            let part = match &dir[c % DIR] {
                None => Part::All(self.default),
                Some(chunk) => match self.shared_value(chunk) {
                    Some(v) => Part::All(v),
                    None => Part::Each(&chunk[lo % CHUNK..lo % CHUNK + (hi - lo)]),
                },
            };
            if !visit(lo, hi, part) {
                return;
            }
            c += 1;
        }
    }

    /// How many chunks exist: what the table costs in memory. (One that
    /// many slots share is one.)
    #[cfg(test)]
    pub(crate) fn chunks(&self) -> usize {
        self.dirs
            .iter()
            .flatten()
            .flat_map(|dir| dir.iter().flatten().map(Arc::as_ptr))
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    }

    /// Chunk `c`, if it was ever written.
    #[cfg(test)]
    fn chunk(&self, c: usize) -> Option<&Chunk<T>> {
        self.dirs.get(c / DIR)?.as_ref()?[c % DIR].as_ref()
    }

    /// The pages `[first, end)` the chunks ever written lie in, if one was:
    /// every page outside them holds the default.
    pub(crate) fn span(&self) -> Option<(usize, usize)> {
        let mut chunks = self.dirs.iter().enumerate().flat_map(|(d, dir)| {
            dir.iter().flat_map(move |dir| {
                dir.iter()
                    .enumerate()
                    .filter_map(move |(c, chunk)| chunk.as_ref().map(|_| d * DIR + c))
            })
        });
        let first = chunks.next()?;
        let last = chunks.last().unwrap_or(first);
        Some((first * CHUNK, ((last + 1) * CHUNK).min(self.len)))
    }

    /// The runs `[start, end)` of pages of `[first, end)` that hold one
    /// value, with it, in order and leaving out those that hold `skip`: at
    /// the cost [`Self::count`] has, plus a run for each change of value.
    pub(crate) fn runs(&self, first: usize, end: usize, skip: T) -> Vec<(usize, usize, T)> {
        assert!(end <= self.len, "pages {first}..{end} out of range");
        let mut out: Vec<(usize, usize, T)> = Vec::new();
        let mut push = |lo: usize, hi: usize, v: T| {
            if v == skip {
                return;
            }
            match out.last_mut() {
                Some(last) if last.1 == lo && last.2 == v => last.1 = hi,
                _ => out.push((lo, hi, v)),
            }
        };
        self.walk(first, end, |lo, hi, part| {
            match part {
                Part::All(v) => push(lo, hi, v),
                Part::Each(vals) => {
                    let mut i = 0;
                    while i < vals.len() {
                        let v = vals[i];
                        let n = vals[i..].iter().position(|x| *x != v);
                        let j = n.map_or(vals.len(), |n| i + n);
                        push(lo + i, lo + j, v);
                        i = j;
                    }
                }
            }
            true
        });
        out
    }
}

/// A stretch of pages as [`PageVec::walk`] hands it out.
enum Part<'a, T> {
    /// Every page holds this.
    All(T),
    /// What each page holds.
    Each(&'a [T]),
}

impl<T> Index<usize> for PageVec<T> {
    type Output = T;

    fn index(&self, p: usize) -> &T {
        assert!(p < self.len, "page {p} out of range");
        match self.dirs.get(p / DIR_PAGES) {
            Some(Some(dir)) => match &dir[(p / CHUNK) % DIR] {
                Some(chunk) => &chunk[p % CHUNK],
                None => &self.default,
            },
            _ => &self.default,
        }
    }
}

impl<T: Copy> IndexMut<usize> for PageVec<T> {
    fn index_mut(&mut self, p: usize) -> &mut T {
        assert!(p < self.len, "page {p} out of range");
        // After `clear`, writes rebuild the table on demand.
        if self.dirs.is_empty() {
            self.dirs.resize(self.len.div_ceil(DIR_PAGES), None);
        }
        let default = self.default;
        let dir = self.dirs[p / DIR_PAGES].get_or_insert_with(|| Arc::new([const { None }; DIR]));
        let slot = &mut Arc::make_mut(dir)[(p / CHUNK) % DIR];
        let was_own = slot
            .as_ref()
            .is_some_and(|ch| !is_uniform(&self.uniform, ch));
        self.own += usize::from(!was_own);
        let chunk = slot.get_or_insert_with(|| Arc::new([default; CHUNK]));
        &mut Arc::make_mut(chunk)[p % CHUNK]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwritten_pages_read_as_the_default_and_cost_nothing() {
        let v: PageVec<u8> = PageVec::new(1 << 24, 7);
        assert_eq!(v[12_345], 7);
        assert_eq!(v.get(1 << 24), None);
        assert!(v.dirs.iter().all(Option::is_none));
    }

    #[test]
    fn a_clone_is_independent_and_shares_until_written() {
        let mut a: PageVec<u8> = PageVec::new(CHUNK * 4, 0);
        a[5] = 1;
        let mut b = a.clone();
        let chunk = |v: &PageVec<u8>| v.chunk(0).unwrap().clone();
        assert!(Arc::ptr_eq(&chunk(&a), &chunk(&b)), "shared after clone");
        b[6] = 2;
        assert!(!Arc::ptr_eq(&chunk(&a), &chunk(&b)), "split on write");
        assert_eq!((a[5], a[6]), (1, 0));
        assert_eq!((b[5], b[6]), (1, 2));
    }

    #[test]
    fn the_whole_chunks_of_a_fill_are_one_chunk_until_written() {
        let mut v: PageVec<u8> = PageVec::new(CHUNK * 8, 0);
        v.fill(CHUNK - 1, 6 * CHUNK + 1, 7);
        let chunk = |v: &PageVec<u8>, c: usize| v.chunk(c).unwrap().clone();
        for c in 2..6 {
            assert!(Arc::ptr_eq(&chunk(&v, 1), &chunk(&v, c)), "chunk {c}");
        }
        // (The partial ones at either end are their own.)
        assert!(!Arc::ptr_eq(&chunk(&v, 0), &chunk(&v, 1)));
        assert!(!Arc::ptr_eq(&chunk(&v, 6), &chunk(&v, 1)));
        // A write splits its chunk off, and only it.
        v[3 * CHUNK + 5] = 9;
        assert!(!Arc::ptr_eq(&chunk(&v, 3), &chunk(&v, 1)));
        assert!(Arc::ptr_eq(&chunk(&v, 2), &chunk(&v, 4)));
        assert_eq!(
            (v[3 * CHUNK + 5], v[3 * CHUNK + 4], v[2 * CHUNK + 5]),
            (9, 7, 7)
        );
        assert_eq!(v.count(0, CHUNK * 8, 7), 5 * CHUNK + 2 - 1);
        assert_eq!(v.run_end(CHUNK - 1, CHUNK * 8), 3 * CHUNK + 5);
    }

    /// A table the size of a big address space, all of it filled at once
    /// and then counted, searched and cleared: each costs its 16 MiB slots,
    /// not its pages (of which there are 2^33 here: a page at a time, this
    /// test would not end).
    #[test]
    fn a_reservation_of_the_address_space_is_counted_and_searched_by_its_slots() {
        let n = 1usize << 33;
        let mut v: PageVec<bool> = PageVec::new(n, false);
        assert_eq!(v.count(0, n, true), 0);
        assert_eq!(v.find(0, n, |x| x), None);
        assert_eq!(v.run_end(0, n), n);
        v.fill(3, n - 5, true);
        assert_eq!(v.count(0, n, true), n - 8);
        assert_eq!(v.count(CHUNK + 1, 9 * CHUNK, false), 0);
        assert_eq!(v.find(0, n, |x| x), Some(3));
        assert_eq!(v.find(3, n, |x| !x), Some(n - 5));
        assert_eq!(v.run_end(3, n), n - 5);
        assert_eq!(v.run_end(3, 77), 77);
        // Two chunks of its own (the ends) and the one the rest share.
        let own: std::collections::BTreeSet<_> = (0..n / CHUNK)
            .step_by(4097)
            .chain([0, n / CHUNK - 1])
            .filter_map(|c| v.chunk(c).map(Arc::as_ptr))
            .collect();
        assert_eq!(own.len(), 3);
        // A page written in the middle of it is found, and ends the run.
        v[n / 2] = false;
        assert_eq!(v.find(3, n, |x| !x), Some(n / 2));
        assert_eq!(v.run_end(n / 2 + 1, n), n - 5);
        assert_eq!(v.count(0, n, true), n - 9);
        v.fill(0, n, false);
        assert_eq!(v.count(0, n, true), 0);
        assert_eq!(v.chunks(), 0);
    }

    #[test]
    fn find_and_run_end_match_a_page_by_page_search() {
        let n = DIR_PAGES + 3 * CHUNK;
        let mut v: PageVec<u8> = PageVec::new(n, 0);
        v.fill(CHUNK - 2, 3 * CHUNK + 1, 2);
        v[2 * CHUNK + 9] = 5;
        v.fill(DIR_PAGES - 1, DIR_PAGES + CHUNK + 5, 3);
        v[7] = 1;
        for (lo, hi) in [
            (0, n),
            (8, n),
            (CHUNK, 3 * CHUNK),
            (3 * CHUNK + 1, n),
            (5, 5),
        ] {
            for q in [0u8, 1, 2, 3, 5, 9] {
                let want = (lo..hi).find(|&p| v[p] == q);
                assert_eq!(v.find(lo, hi, |x| x == q), want, "{q} in {lo}..{hi}");
                let want = (lo..hi).find(|&p| v[p] != q);
                assert_eq!(v.find(lo, hi, |x| x != q), want, "not {q} in {lo}..{hi}");
            }
        }
        for p in [0, 7, 8, CHUNK - 2, 2 * CHUNK + 9, 2 * CHUNK + 10, DIR_PAGES] {
            let want = (p..n).find(|&q| v[q] != v[p]).unwrap_or(n);
            assert_eq!(v.run_end(p, n), want, "from {p}");
        }
    }

    #[test]
    fn clear_frees_everything_and_the_table_still_works() {
        let mut v: PageVec<u8> = PageVec::new(CHUNK * 4, 0);
        v[CHUNK * 3] = 9;
        v.clear();
        assert_eq!(v.dirs.len(), 0);
        assert_eq!(v[CHUNK * 3], 0);
        assert_eq!(v.len(), CHUNK * 4);
        v[1] = 3;
        assert_eq!(v[1], 3);
    }

    #[test]
    fn span_bounds_the_chunks_that_were_written() {
        let mut v: PageVec<bool> = PageVec::new(DIR_PAGES + 4 * CHUNK - 7, false);
        assert_eq!(v.span(), None);
        v[CHUNK + 3] = true;
        assert_eq!(v.span(), Some((CHUNK, 2 * CHUNK)));
        v.fill(DIR_PAGES + 2 * CHUNK, DIR_PAGES + 4 * CHUNK - 7, true);
        assert_eq!(v.span(), Some((CHUNK, DIR_PAGES + 4 * CHUNK - 7)));
    }

    #[test]
    fn runs_list_what_was_set_as_ranges() {
        let n = DIR_PAGES + 4 * CHUNK;
        let mut v: PageVec<u8> = PageVec::new(n, 0);
        assert_eq!(v.runs(0, n, 0), vec![]);
        v[3] = 1;
        v[4] = 1;
        v[5] = 2;
        v[3 + 4] = 5;
        v[3 + 4] = 0;
        // Across a chunk's edge, whole chunks, and a directory's.
        v.fill(CHUNK - 1, 3 * CHUNK + 2, 7);
        v.fill(DIR_PAGES - 2, DIR_PAGES + 1, 7);
        let want = vec![
            (3, 5, 1),
            (5, 6, 2),
            (CHUNK - 1, 3 * CHUNK + 2, 7),
            (DIR_PAGES - 2, DIR_PAGES + 1, 7),
        ];
        assert_eq!(v.runs(0, n, 0), want);
        // A part of the table, cut at its ends; and the default's own runs.
        assert_eq!(
            v.runs(4, CHUNK + 9, 0),
            vec![(4, 5, 1), (5, 6, 2), (CHUNK - 1, CHUNK + 9, 7)]
        );
        assert_eq!(v.runs(0, 6, 7), vec![(0, 3, 0), (3, 5, 1), (5, 6, 2)]);
        v.clear();
        assert_eq!(v.runs(0, n, 0), vec![]);
    }

    #[test]
    fn fill_and_count_match_page_by_page_writes() {
        let n = DIR_PAGES + 3 * CHUNK;
        let mut a: PageVec<u8> = PageVec::new(n, 0);
        let mut b: PageVec<u8> = PageVec::new(n, 0);
        let ranges = [
            (5, 9, 1u8),
            (CHUNK - 2, 3 * CHUNK + 1, 2),
            (CHUNK, 2 * CHUNK, 0),
            (DIR_PAGES - 1, DIR_PAGES + CHUNK + 5, 3),
            (0, n, 0),
            (DIR_PAGES + CHUNK, DIR_PAGES + 2 * CHUNK, 4),
        ];
        for (i, &(first, end, v)) in ranges.iter().enumerate() {
            a.fill(first, end, v);
            for p in first..end {
                b[p] = v;
            }
            for q in [0u8, 1, 2, 3, 4] {
                for (lo, hi) in [(0, n), (3, CHUNK + 7), (DIR_PAGES - 9, n)] {
                    let want = (lo..hi).filter(|&p| b[p] == q).count();
                    assert_eq!(a.count(lo, hi, q), want, "step {i}, value {q}, {lo}..{hi}");
                }
            }
            assert!((0..n).all(|p| a[p] == b[p]), "step {i}");
        }
        // Filling with the default frees whole chunks.
        assert!(a.chunk(0).is_none());
        let mut c: PageVec<u8> = PageVec::new(n, 0);
        c.fill(0, n, 0);
        assert!(c.dirs.iter().all(Option::is_none));
    }

    #[test]
    fn a_clone_of_a_big_table_shares_its_directories() {
        let mut a: PageVec<u8> = PageVec::new(DIR_PAGES * 3, 0);
        a[DIR_PAGES * 2 + 7] = 4;
        let mut b = a.clone();
        assert!(Arc::ptr_eq(
            a.dirs[2].as_ref().unwrap(),
            b.dirs[2].as_ref().unwrap()
        ));
        b[DIR_PAGES * 2 + CHUNK] = 5;
        assert!(!Arc::ptr_eq(
            a.dirs[2].as_ref().unwrap(),
            b.dirs[2].as_ref().unwrap()
        ));
        assert!(Arc::ptr_eq(
            a.chunk(DIR * 2).unwrap(),
            b.chunk(DIR * 2).unwrap()
        ));
        assert_eq!((a[DIR_PAGES * 2 + 7], a[DIR_PAGES * 2 + CHUNK]), (4, 0));
        assert_eq!((b[DIR_PAGES * 2 + 7], b[DIR_PAGES * 2 + CHUNK]), (4, 5));
        assert_eq!(
            b.runs(0, DIR_PAGES * 3, 0),
            vec![
                (DIR_PAGES * 2 + 7, DIR_PAGES * 2 + 8, 4),
                (DIR_PAGES * 2 + CHUNK, DIR_PAGES * 2 + CHUNK + 1, 5)
            ]
        );
        assert_eq!(a.run_end(DIR_PAGES * 2 + 8, DIR_PAGES * 3), DIR_PAGES * 3);
        assert_eq!(
            b.run_end(DIR_PAGES * 2 + 8, DIR_PAGES * 3),
            DIR_PAGES * 2 + CHUNK
        );
    }

    /// The slots holding a chunk of their own, counted the slow way.
    fn own_recounted<T: Copy + PartialEq>(v: &PageVec<T>) -> usize {
        v.dirs
            .iter()
            .flatten()
            .flat_map(|dir| dir.iter().flatten())
            .filter(|c| !is_uniform(&v.uniform, c))
            .count()
    }

    /// A page mapped in every 16 MiB costs the table a chunk each, which
    /// the count tells; and unmapping it gives the chunk back, so a guest
    /// that maps and unmaps scattered pages doesn't pile them up.
    #[test]
    fn own_chunks_are_counted_and_given_back_when_a_write_evens_them() {
        let n = DIR_PAGES + 8 * CHUNK;
        let mut v: PageVec<bool> = PageVec::new(n, false);
        for c in (0..n / CHUNK).step_by(3) {
            assert_eq!(v.splits(c * CHUNK + 1, c * CHUNK + 2), 1);
            v.fill(c * CHUNK + 1, c * CHUNK + 2, true);
            assert_eq!(v.splits(c * CHUNK + 1, c * CHUNK + 2), 0);
        }
        let want = (n / CHUNK).div_ceil(3);
        assert_eq!((v.own_chunks(), own_recounted(&v)), (want, want));
        v[5 * CHUNK] = true;
        assert_eq!((v.own_chunks(), own_recounted(&v)), (want + 1, want + 1));
        let w = v.clone();
        for c in (0..n / CHUNK).step_by(3) {
            v.fill(c * CHUNK + 1, c * CHUNK + 2, false);
        }
        assert_eq!((v.own_chunks(), own_recounted(&v)), (1, 1));
        // The rest of a chunk filled in parts is the shared uniform one.
        v.fill(5 * CHUNK + 1, 6 * CHUNK, true);
        assert_eq!((v.own_chunks(), own_recounted(&v)), (0, 0));
        assert!(v[5 * CHUNK] && v[6 * CHUNK - 1] && !v[6 * CHUNK]);
        // A whole-chunk fill drops the chunk; the clone kept its own.
        assert_eq!(w.own_chunks(), own_recounted(&w));
        let mut w = w;
        w.fill(0, n, false);
        assert_eq!((w.own_chunks(), own_recounted(&w)), (0, 0));
        // Ends: a range in one chunk, across two, on chunk edges, and a
        // table whose last chunk is short.
        let m: PageVec<u8> = PageVec::new(3 * CHUNK + 5, 0);
        assert_eq!(m.splits(0, CHUNK), 0);
        assert_eq!(m.splits(0, 2), 1);
        assert_eq!(m.splits(CHUNK - 1, CHUNK + 1), 2);
        assert_eq!(m.splits(CHUNK, 3 * CHUNK + 5), 1);
    }
}
