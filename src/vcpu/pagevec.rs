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
}

impl<T: Copy + PartialEq> PageVec<T> {
    pub(crate) fn new(len: usize, default: T) -> Self {
        Self {
            dirs: vec![None; len.div_ceil(DIR_PAGES)],
            len,
            default,
        }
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
        // The whole chunks of one fill are one chunk, shared until a page of
        // it is written: a reservation of the whole address space (a guest
        // may map it) costs a pointer for every 16 MiB, not a chunk.
        let mut uniform: Option<Chunk<T>> = None;
        for c in first / CHUNK..=(end - 1) / CHUNK {
            let (lo, hi) = (first.max(c * CHUNK), end.min((c + 1) * CHUNK));
            let whole = hi - lo == CHUNK;
            let slot = &mut self.dirs[c / DIR];
            if v == default && (slot.is_none() || slot.as_ref().unwrap()[c % DIR].is_none()) {
                continue; // already the default
            }
            let dir = Arc::make_mut(slot.get_or_insert_with(|| Arc::new([const { None }; DIR])));
            let chunk = &mut dir[c % DIR];
            if whole {
                *chunk = (v != default)
                    .then(|| Arc::clone(uniform.get_or_insert_with(|| Arc::new([v; CHUNK]))));
            } else {
                let chunk = chunk.get_or_insert_with(|| Arc::new([default; CHUNK]));
                Arc::make_mut(chunk)[lo % CHUNK..lo % CHUNK + (hi - lo)].fill(v);
            }
        }
    }

    /// How many of pages `[first, end)` hold `v`.
    pub(crate) fn count(&self, first: usize, end: usize, v: T) -> usize {
        assert!(end <= self.len, "pages {first}..{end} out of range");
        if first >= end {
            return 0;
        }
        (first / CHUNK..=(end - 1) / CHUNK)
            .map(|c| {
                let (lo, hi) = (first.max(c * CHUNK), end.min((c + 1) * CHUNK));
                match self.chunk(c) {
                    Some(chunk) => chunk[lo % CHUNK..lo % CHUNK + (hi - lo)]
                        .iter()
                        .filter(|x| **x == v)
                        .count(),
                    None if v == self.default => hi - lo,
                    None => 0,
                }
            })
            .sum()
    }

    /// How many chunks exist: what the table costs in memory.
    #[cfg(test)]
    pub(crate) fn chunks(&self) -> usize {
        self.dirs
            .iter()
            .flatten()
            .map(|dir| dir.iter().flatten().count())
            .sum()
    }

    /// Pages per chunk: what [`Self::uniform_chunk`] answers for.
    pub(crate) const CHUNK: usize = CHUNK;

    /// Chunk `c`, if it was ever written.
    fn chunk(&self, c: usize) -> Option<&Chunk<T>> {
        self.dirs.get(c / DIR)?.as_ref()?[c % DIR].as_ref()
    }

    /// The value every page of chunk `c` (pages `c * CHUNK ..`) holds, if
    /// they all hold one: the default for a chunk never written.
    pub(crate) fn uniform_chunk(&self, c: usize) -> Option<T> {
        match self.chunk(c) {
            Some(chunk) => {
                let first = chunk[0];
                chunk.iter().all(|v| *v == first).then_some(first)
            }
            None => Some(self.default),
        }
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

    /// The pages holding something other than the default, in order. Only
    /// visits chunks that exist, so it doesn't scan the whole address space.
    pub(crate) fn non_default(&self) -> impl Iterator<Item = (usize, T)> + '_ {
        let chunks = self.dirs.iter().enumerate().flat_map(|(d, dir)| {
            dir.iter().flat_map(move |dir| {
                dir.iter()
                    .enumerate()
                    .filter_map(move |(c, chunk)| Some((d * DIR + c, chunk.as_ref()?)))
            })
        });
        chunks.flat_map(move |(c, chunk)| {
            chunk
                .iter()
                .enumerate()
                .filter(move |(_, v)| **v != self.default)
                .map(move |(i, v)| (c * CHUNK + i, *v))
        })
    }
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
        let chunk =
            Arc::make_mut(dir)[(p / CHUNK) % DIR].get_or_insert_with(|| Arc::new([default; CHUNK]));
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
        assert_eq!(v.uniform_chunk(2), Some(7));
        assert_eq!(v.uniform_chunk(3), None);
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
    fn non_default_lists_only_what_was_set() {
        let mut v: PageVec<u8> = PageVec::new(CHUNK * 4, 0);
        v[3] = 1;
        v[CHUNK * 2 + 1] = 2;
        v[3 + 1] = 5;
        v[3 + 1] = 0;
        let got: Vec<_> = v.non_default().collect();
        assert_eq!(got, vec![(3, 1), (CHUNK * 2 + 1, 2)]);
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
            b.non_default().collect::<Vec<_>>(),
            vec![(DIR_PAGES * 2 + 7, 4), (DIR_PAGES * 2 + CHUNK, 5)]
        );
        assert_eq!(a.uniform_chunk(DIR * 2 + 1), Some(0));
        assert_eq!(b.uniform_chunk(DIR * 2 + 1), None);
    }
}
