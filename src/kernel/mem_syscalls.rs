//! Memory-management syscalls layered on top of the anonymous `mmap` arena:
//! `mremap`, `madvise`, and `mincore`. The `mlock`/`munlock` family, `mlockall`,
//! and `msync` model no swapping or dirty write-back, so they succeed as no-ops
//! directly in [`Kernel::dispatch`] rather than here.
//!
//! These handlers only touch [`GuestMemory`]'s public API plus the per-process
//! arena cursor via [`Kernel::alloc_mmap`]; they never alter fork/COW semantics
//! and never service file-backed mappings.

use super::{Kernel, ServiceCtx, Shared, err};
use crate::abi::errno::Errno;
use crate::vcpu::GuestMemory;
use crate::vcpu::mem::{PAGE_SIZE, Prot};

/// `MREMAP_MAYMOVE`: the kernel may relocate the mapping to satisfy a grow.
const MREMAP_MAYMOVE: u64 = 1;
/// `MREMAP_FIXED`: relocate the mapping to a caller-chosen address (requires
/// `MREMAP_MAYMOVE`), replacing whatever is currently mapped there.
const MREMAP_FIXED: u64 = 2;
/// `MADV_DONTNEED`: drop the pages; a later access reads fresh zeros.
const MADV_DONTNEED: u64 = 4;
/// `MADV_REMOVE`: punch the pages out of the shared file behind them.
const MADV_REMOVE: u64 = 9;

/// Round `v` up to the next page boundary.
fn page_up(v: u64) -> u64 {
    v.div_ceil(PAGE_SIZE) * PAGE_SIZE
}

/// Round `v` down to its page boundary.
fn page_down(v: u64) -> u64 {
    v - v % PAGE_SIZE
}

/// Whether every page in `[start, end)` is currently mapped (an
/// out-of-bounds page isn't).
fn range_is_mapped(mem: &GuestMemory, start: u64, end: u64) -> bool {
    mem.first_unmapped(start, end).is_none()
}

/// Whether every page in `[start, end)` is unmapped (and thus in-bounds room we
/// could grow a mapping into). A mapped or out-of-bounds page counts as "not
/// free".
pub(super) fn range_is_free(mem: &GuestMemory, start: u64, end: u64) -> bool {
    mem.range_unmapped(start, end)
}

impl Kernel {
    /// `mremap(old_addr, old_size, new_size, flags, new_addr)` — resize an
    /// existing mapping.
    ///
    /// Shrinking unmaps the tail and keeps the base. Growing tries to claim the
    /// following pages in place; if they are free it succeeds at the same
    /// address. When that is not possible and `MREMAP_MAYMOVE` is set, a fresh
    /// region is taken from the `mmap` arena (or `new_addr` with
    /// `MREMAP_FIXED`) and the pages move there: a *shared* mapping's frames
    /// are remapped (so it keeps sharing with its other mappers), private
    /// pages are copied. The mapping keeps its protection, a writable shared
    /// file mapping's write-back follows it, and `MREMAP_DONTUNMAP` leaves the
    /// old range mapped (empty). Linux's argument checks apply: page-aligned
    /// addresses, known flags, `FIXED`/`DONTUNMAP` only with `MAYMOVE`,
    /// `DONTUNMAP` without resizing, non-overlapping `FIXED` ranges.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn sys_mremap(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        old_addr: u64,
        old_size: u64,
        new_size: u64,
        flags: u64,
        new_addr: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const MREMAP_DONTUNMAP: u64 = 4;
        // Linux rounds both sizes up to a page before it looks at them
        // (`do_mremap`), and one that wraps is then 0.
        let old_size = old_size.checked_next_multiple_of(PAGE_SIZE).unwrap_or(0);
        let new_size = new_size.checked_next_multiple_of(PAGE_SIZE).unwrap_or(0);
        if new_size == 0 || !old_addr.is_multiple_of(PAGE_SIZE) {
            return err(Errno::EINVAL);
        }
        if flags & !(MREMAP_MAYMOVE | MREMAP_FIXED | MREMAP_DONTUNMAP) != 0
            || (flags & (MREMAP_FIXED | MREMAP_DONTUNMAP) != 0 && flags & MREMAP_MAYMOVE == 0)
        {
            return err(Errno::EINVAL);
        }
        // No old size asks for a second mapping of a shared one, which isn't
        // done here: EINVAL, as Linux answers for a private mapping, and
        // EFAULT where nothing is mapped (`check_prep_vma`).
        if old_size == 0 {
            return err(if mem.page_prot(old_addr).is_some() {
                Errno::EINVAL
            } else {
                Errno::EFAULT
            });
        }
        if Self::address_space_exceeded(cx, mem, new_size.saturating_sub(old_size)) {
            return err(Errno::ENOMEM);
        }
        let dontunmap = flags & MREMAP_DONTUNMAP != 0;
        if dontunmap && old_size != new_size {
            return err(Errno::EINVAL);
        }
        // Nothing may reach past TASK_SIZE (an i386 program's 4 GiB).
        let task_size = Self::task_size(mem);
        if new_size > task_size || (flags & MREMAP_FIXED != 0 && new_addr > task_size - new_size) {
            return err(Errno::EINVAL);
        }

        // The source must actually be mapped; Linux answers EFAULT otherwise.
        // musl's `pthread_getattr_np` finds the main thread's stack extent by
        // walking `mremap` *down* the stack until the call stops failing with
        // ENOMEM, so this is a hot path with a load-bearing errno — silently
        // succeeding here would both mis-size the guest's stack and map stray
        // pages under it.
        // (A source that runs off the end of the address space isn't.)
        let Some(old_end) = old_addr.checked_add(old_size) else {
            return err(Errno::EFAULT);
        };
        if !range_is_mapped(mem, old_addr, old_end) {
            return err(Errno::EFAULT);
        }
        // And lie in one mapping, as Linux finds it in one VMA (`vma_lookup`;
        // an `old_len` past its end is EFAULT): the mapping moves and grows
        // as itself, its protection and backing those of every page. A range
        // across two would grow the second with the first's protection — a
        // read-only shared file mapping after a writable one made writable,
        // its stores landing in the file every other mapper reads.
        if !mem.one_mapping(old_addr, old_end) {
            return err(Errno::EFAULT);
        }
        let prot = mem.page_prot(old_addr).unwrap_or(Prot::rw());

        if flags & MREMAP_FIXED != 0 {
            if !new_addr.is_multiple_of(PAGE_SIZE) {
                return err(Errno::EINVAL);
            }
            if new_addr < old_addr + old_size && old_addr < new_addr + new_size {
                return err(Errno::EINVAL); // overlapping ranges
            }
            // Below `vm.mmap_min_addr`, as `mmap` (`security_mmap_addr`).
            if new_addr < mem.base() || !self.may_map_at(cx, new_addr) {
                return err(Errno::EPERM);
            }
            sh.arena(cx).claim(new_addr, new_size);
            if let Err(e) = self.mremap_move(
                cx, old_addr, old_size, new_addr, new_size, prot, dontunmap, mem,
            ) {
                return e;
            }
            if !dontunmap {
                sh.arena(cx).free_range(old_addr, old_size);
            }
            return new_addr as i64;
        }

        if new_size <= old_size && !dontunmap {
            // Shrink (or no-op): drop the tail, keep the base. The tail goes
            // back to the arena — leaking it here would bleed the arena dry in
            // a guest that resizes buffers in a loop.
            let tail = old_addr + new_size;
            let freed = old_size - new_size;
            self.write_back(cx, (tail, tail + freed), mem);
            let _ = mem.unmap(tail, freed);
            sh.arena(cx).free_range(tail, freed);
            return old_addr as i64;
        }

        // Grow: first try to claim the following pages in place — only when
        // they are freed arena space (so nothing else owns them, and the arena
        // is told they are taken; an unmapped page above the arena may be the
        // stack guard gap or an image's neighbour).
        let extra_start = old_addr + old_size;
        let extra_len = new_size - old_size;
        if !dontunmap
            && old_addr + new_size <= task_size
            && sh.arena(cx).is_free(extra_start, extra_len)
            && range_is_free(mem, extra_start, extra_start + extra_len)
        {
            if let Err(e) = self.mremap_extend(cx, old_addr + old_size, extra_len, prot, mem) {
                return e;
            }
            sh.arena(cx).claim(extra_start, extra_len);
            return old_addr as i64;
        }

        // In-place grow is not clean; relocate only if allowed.
        if flags & MREMAP_MAYMOVE == 0 {
            return err(Errno::ENOMEM);
        }
        // Placed as `mmap` would place it (below 4 GiB for an i386 call),
        // `MREMAP_DONTUNMAP`'s address the hint.
        let hint = if dontunmap { new_addr } else { 0 };
        let Some(base) = self.place(sh, cx, hint, new_size, mem) else {
            return err(Errno::ENOMEM);
        };
        if let Err(e) =
            self.mremap_move(cx, old_addr, old_size, base, new_size, prot, dontunmap, mem)
        {
            return e;
        }
        // The old block is ours again — without this, every relocating mremap
        // leaks its source and the arena runs out (Bun resizes buffers by the
        // thousand, which exhausted it and turned every later allocation into a
        // NULL the guest promptly dereferenced).
        if !dontunmap {
            sh.arena(cx).free_range(old_addr, old_size);
        }
        base as i64
    }

    /// Grow the mapping that ends at `at` by `len` bytes there, as `mremap`
    /// grows it: a file mapping over the file's next pages, shared anonymous
    /// memory with more of it, anything else with fresh private memory.
    fn mremap_extend(
        &self,
        cx: &ServiceCtx,
        at: u64,
        len: u64,
        prot: Prot,
        mem: &mut GuestMemory,
    ) -> Result<(), i64> {
        let below = at - PAGE_SIZE;
        if let Some((mut map, idx)) = mem.file_map_at(below)
            && let Some(obj) = map.obj.clone()
        {
            map.pgoff = idx + 1;
            if !obj.is_shmem() {
                let mut vfs = self.vfs_for(cx);
                let mut read = |off, buf: &mut [u8]| match &map.file {
                    Some(file) => vfs.read_open(file, off, buf),
                    None => vfs.read_at(&obj.origin(), off, buf),
                };
                let pages = len / PAGE_SIZE;
                Self::pc_populate(&mut read, &obj, map.pgoff, pages, cx.cur.memcg)?;
            }
            return mem
                .map_file(at, len, prot, map)
                .map_err(|_| err(Errno::ENOMEM));
        }
        let grown = if mem.shared_phys(below).is_some() {
            mem.map_shared_anon(at, len, prot)
        } else {
            mem.map(at, len, prot)
        };
        grown.map_err(|_| err(Errno::ENOMEM))
    }

    /// Move `[old, old + old_size)` to `[new, new + new_size)` with `prot`:
    /// the pages keep their frames (shared ones keep sharing, private ones
    /// move without a copy) and file mappings their files, growing as
    /// [`Self::mremap_extend`] does; then the source is unmapped (or,
    /// `dontunmap`, left mapped and empty). What this unmaps of shared file
    /// mappings is written back first.
    #[allow(clippy::too_many_arguments)]
    fn mremap_move(
        &self,
        cx: &mut ServiceCtx,
        old: u64,
        old_size: u64,
        new: u64,
        new_size: u64,
        prot: Prot,
        dontunmap: bool,
        mem: &mut GuestMemory,
    ) -> Result<(), i64> {
        let keep = old_size.min(new_size);
        self.write_back(cx, (new, new + new_size), mem);
        if old_size > keep {
            self.write_back(cx, (old + keep, old + old_size), mem);
            // A shrinking move leaves the tail behind, unmapped.
            let _ = mem.unmap(old + keep, old_size - keep);
        }
        mem.move_range(old, new, keep, dontunmap)
            .map_err(|_| err(Errno::ENOMEM))?;
        if new_size > keep {
            self.mremap_extend(cx, new + keep, new_size - keep, prot, mem)?;
        }
        Ok(())
    }

    /// `madvise(addr, len, advice)`. After Linux's checks — a page-aligned
    /// `addr`, a known `advice` (`EINVAL`), and for the advice that acts on
    /// pages a fully mapped range (`ENOMEM`) — the advice that changes what
    /// the guest observes is honored:
    /// - `MADV_DONTNEED`/`MADV_FREE`: private anonymous pages read back as
    ///   zero (`FREE` may legally keep contents; zeroing is the conservative
    ///   answer); shared pages keep their contents, as Linux refaults them from
    ///   the shared object; file-backed (ELF) pages keep theirs too.
    /// - `MADV_REMOVE`: punches the backing out of shared memory (zeros),
    ///   only through shared mappings that may be written (`EACCES`, or
    ///   `EINVAL` for private anonymous memory, otherwise).
    /// - `MADV_DONTFORK`/`MADV_WIPEONFORK` (and `DOFORK`/`KEEPONFORK`): the
    ///   fork policy, applied by the next `fork` (glibc's `arc4random` and
    ///   OpenSSL rely on WIPEONFORK so a child never reuses the parent's
    ///   random state).
    ///
    /// A range with holes gives the advice to what is mapped in it and
    /// answers `ENOMEM`, as Linux does.
    ///
    /// Everything else is a hint with nothing to act on in memory that is
    /// never paged out: accepted. `MADV_GUARD_INSTALL` (6.13) is `EINVAL`, as
    /// on kernels without it.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_madvise(
        &self,
        addr: u64,
        len: u64,
        advice: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        // NORMAL..DONTNEED, FREE..DODUMP, WIPEONFORK..COLLAPSE, HWPOISON,
        // SOFT_OFFLINE.
        let known = matches!(advice, 0..=4 | 8..=25 | 100 | 101);
        if !known || !addr.is_multiple_of(PAGE_SIZE) {
            return err(Errno::EINVAL);
        }
        if len == 0 {
            return 0;
        }
        let start = addr;
        // A range that wraps (a length within a page of 2^64, or one that
        // runs off the end of the address space) is EINVAL, as on Linux.
        let Some(end) = len
            .checked_next_multiple_of(PAGE_SIZE)
            .and_then(|len| addr.checked_add(len))
        else {
            return err(Errno::EINVAL);
        };
        // Linux gives the advice to each mapping in the range and answers
        // ENOMEM if any of the range wasn't mapped (`madvise_walk_vmas`,
        // `mm/madvise.c`: a gap "does not cause the operation to abort").
        // musl's allocator relies on the error to detect gaps.
        let holes = !range_is_mapped(mem, start, end);
        // MADV_REMOVE punches a hole in the file behind a shared mapping
        // that may be written (`madvise_remove`): through one that may not
        // (a read-only or sealed file's, a SysV `SHM_RDONLY` attachment)
        // it is EACCES, and private anonymous memory has no file (EINVAL).
        // Nothing is removed then: it would zero what every other mapper
        // of the file reads.
        if advice == MADV_REMOVE {
            match mem.may_remove(start, end) {
                Ok(()) => {}
                Err(true) => return err(Errno::EACCES),
                Err(false) => return err(Errno::EINVAL),
            }
        }
        let mut at = start;
        while let Some(from) = mem.first_mapped(at, end) {
            let to = mem.first_unmapped(from, end).unwrap_or(end);
            Self::advise(advice, from, to, mem);
            at = to;
        }
        if holes { err(Errno::ENOMEM) } else { 0 }
    }

    /// Give `advice` to `[start, end)`, all of it mapped.
    fn advise(advice: u64, start: u64, end: u64, mem: &mut GuestMemory) {
        const MADV_FREE: u64 = 8;
        const MADV_DONTFORK: u64 = 10;
        const MADV_DOFORK: u64 = 11;
        const MADV_WIPEONFORK: u64 = 18;
        const MADV_KEEPONFORK: u64 = 19;
        match advice {
            MADV_DONTNEED | MADV_FREE | MADV_REMOVE => {
                // Private anonymous pages lose their frames and read zeros on
                // the next touch, whatever their protection now (a runtime
                // often discards PROT_NONE pages, then maps them writable and
                // expects zeros). File-backed (ELF-segment) pages keep their
                // contents: on Linux the next access reloads the file (Bun's
                // embedded bytecode lives in such a segment). Shared pages are
                // refaulted from the shared object, so they keep theirs too.
                let _ = mem.discard(start, end - start);
                // MADV_REMOVE frees a shared object's backing: its pages read
                // zeros for every process sharing them (a hole is punched in
                // shared memory's file).
                if advice == MADV_REMOVE {
                    let zero = [0u8; PAGE_SIZE as usize];
                    // A mapping at a time, and of what lies between them the
                    // pages that have a frame: the range may be a terabyte
                    // of a sparse file's mapping.
                    for (from, to, map, idx) in mem.file_maps_in(start, end) {
                        if !map.shared {
                            continue;
                        }
                        if let Some(obj) = map.obj.filter(|o| o.is_shmem()) {
                            obj.punch(idx * PAGE_SIZE, to - from);
                            continue;
                        }
                        // Another file's pages are written as zeros, as far
                        // as there is memory to hold them.
                        let mut p = from;
                        while p < to && mem.write(p, &zero).is_ok() {
                            p += PAGE_SIZE;
                        }
                    }
                    // (Shared anonymous memory has all its frames.)
                    for p in mem.resident_pages(start, end) {
                        if mem.file_map_at(p).is_none()
                            && mem.shared_phys(p).is_some()
                            && !mem.is_file_backed(p)
                        {
                            let _ = mem.write(p, &zero);
                        }
                    }
                    mem.revalidate_files();
                }
            }
            MADV_DONTFORK | MADV_DOFORK | MADV_WIPEONFORK | MADV_KEEPONFORK => {
                let policy = match advice {
                    MADV_DONTFORK => crate::vcpu::mem::FORK_DONT,
                    MADV_WIPEONFORK => crate::vcpu::mem::FORK_WIPE,
                    _ => 0,
                };
                let _ = mem.set_fork_policy(start, end - start, policy);
            }
            _ => {}
        }
    }

    /// `mincore(addr, len, vec)` — report per-page residency. Bit 0 of each byte
    /// is set only for pages that actually have a backing frame right now; a
    /// mapped-but-untouched (demand-paged, lazy) page reports 0, matching Linux.
    /// A range with any unmapped page is rejected with ENOMEM.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_mincore(&self, addr: u64, len: u64, vec: u64, mem: &mut GuestMemory) -> i64 {
        if len == 0 {
            return 0;
        }
        // addr must be page-aligned (Linux answers EINVAL otherwise).
        if !addr.is_multiple_of(PAGE_SIZE) {
            return err(Errno::EINVAL);
        }
        let start = page_down(addr);
        // Beyond any address space: ENOMEM, like a hole.
        let Some(end) = addr.checked_add(len).filter(|&e| e < (1 << 57)) else {
            return err(Errno::ENOMEM);
        };
        let end = page_up(end);
        // The vector is looked at first (`access_ok`, `mm/mincore.c`), and
        // the range then taken 4096 pages at a time, each lot written out
        // before the next is looked at: what a call costs is what its
        // vector takes. A hole fails the call with the pages before it
        // answered (`do_mincore` answers a mapping at a time); a vector
        // that can't be written fails it too. (All of a reservation's
        // pages were asked about before the first byte was written: a
        // quarter of a gigabyte of answers for a terabyte, for a vector
        // that wasn't there.)
        if !super::uio::access_ok(mem, vec, (end - start) / PAGE_SIZE) {
            return err(Errno::EFAULT);
        }
        let mut resident = [0u8; 4096];
        let (mut at, mut out) = (start, vec);
        while at < end {
            let n = ((end - at) / PAGE_SIZE).min(resident.len() as u64);
            let hole = mem.first_unmapped(at, at + n * PAGE_SIZE);
            let mapped = hole.map_or(n, |h| (h - at) / PAGE_SIZE);
            let lot = &mut resident[..mapped as usize];
            mem.residency(at, lot);
            if mem.write(out, lot).is_err() {
                return err(Errno::EFAULT);
            }
            if hole.is_some() {
                return err(Errno::ENOMEM);
            }
            at += n * PAGE_SIZE;
            out += n;
        }
        0
    }
}

impl Kernel {
    /// A write to `/proc/sys/vm/mmap_min_addr`, as Linux's
    /// `mmap_min_addr_handler`: `CAP_SYS_RAWIO` (over the whole machine) or
    /// `EPERM`, then one unsigned number as `proc_doulongvec_minmax` reads
    /// it (decimal, octal or hex, after any white space, and ending at white
    /// space): `EINVAL` for anything else. Returns the bytes taken.
    pub(super) fn write_mmap_min_addr(
        &self,
        cx: &ServiceCtx,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        if !cx.cur.host_capable(super::caps::CAP_SYS_RAWIO) {
            return err(Errno::EPERM);
        }
        let Ok(bytes) = mem.read_vec(buf, count.min(4096) as usize) else {
            return err(Errno::EFAULT);
        };
        match parse_sysctl_ulong(&bytes) {
            Some((v, taken)) => {
                self.mmap_min_addr
                    .store(v, std::sync::atomic::Ordering::Relaxed);
                taken as i64
            }
            None => err(Errno::EINVAL),
        }
    }
}

/// The first number of a sysctl write, as `proc_doulongvec_minmax` reads
/// one value: white space skipped, an unsigned number in C's notation
/// (`0x` hex, leading-`0` octal), then white space or the end. Returns it
/// and how many bytes the write took (the trailing white space too).
pub(super) fn parse_sysctl_ulong(text: &[u8]) -> Option<(u64, usize)> {
    let space = |c: &u8| matches!(c, b' ' | b'\t' | b'\n' | b'\x0b' | b'\x0c' | b'\r');
    let start = text.iter().position(|c| !space(c))?;
    let rest = &text[start..];
    // `proc_get_long` reads at most 22 characters of it.
    let len = rest
        .iter()
        .take(22)
        .take_while(|c| c.is_ascii_alphanumeric())
        .count();
    let word = std::str::from_utf8(&rest[..len]).ok()?;
    if rest
        .get(len)
        .is_some_and(|c| !matches!(c, b' ' | b'\t' | b'\n'))
    {
        return None;
    }
    let value = if let Some(hex) = word.strip_prefix("0x").or_else(|| word.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()?
    } else if word.len() > 1 && word.starts_with('0') {
        u64::from_str_radix(&word[1..], 8).ok()?
    } else {
        word.parse().ok()?
    };
    let end = start + len;
    let trailing = text[end..].iter().take_while(|c| space(c)).count();
    Some((value, end + trailing))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::Arch;
    use crate::abi::arch::Sysno;
    use crate::fs::{MountTable, TmpFs};
    use crate::vcpu::mem::MemError;

    #[test]
    fn a_sysctl_number_reads_as_proc_doulongvec_minmax_reads_it() {
        assert_eq!(parse_sysctl_ulong(b"4096\n"), Some((4096, 5)));
        assert_eq!(parse_sysctl_ulong(b"  0x1000"), Some((4096, 8)));
        assert_eq!(parse_sysctl_ulong(b"010 20\n"), Some((8, 4)));
        assert_eq!(parse_sysctl_ulong(b"0"), Some((0, 1)));
        for bad in [&b"-1"[..], b"4k", b"\n", b"", b"99999999999999999999999"] {
            assert_eq!(parse_sysctl_ulong(bad), None, "{bad:?}");
        }
    }
    use crate::vcpu::{Exit, Vcpu, VcpuError};

    const PAGE: u64 = PAGE_SIZE;

    /// A no-op vcpu so we can exercise `dispatch` for the no-op syscalls.
    #[derive(Clone)]
    struct DummyVcpu;
    impl Vcpu for DummyVcpu {
        fn run(&mut self, _m: &mut GuestMemory) -> Result<Exit, VcpuError> {
            Ok(Exit::Halt)
        }
        fn syscall_nr(&self) -> u64 {
            0
        }
        fn syscall_args(&self) -> [u64; 6] {
            [0; 6]
        }
        fn set_syscall_ret(&mut self, _v: u64) {}
        fn reg(&self, _i: usize) -> u64 {
            0
        }
        fn set_reg(&mut self, _i: usize, _v: u64) {}
        fn pc(&self) -> u64 {
            0
        }
        fn set_pc(&mut self, _v: u64) {}
        fn sp(&self) -> u64 {
            0
        }
        fn set_sp(&mut self, _v: u64) {}
        fn set_tls(&mut self, _v: u64) {}
        fn fork(&self) -> Result<Box<dyn Vcpu>, crate::vcpu::VcpuError> {
            Ok(Box::new(self.clone()))
        }
        fn reset(&mut self, _e: u64, _s: u64) {}
    }

    fn setup() -> (Kernel, GuestMemory, ServiceCtx) {
        let mut mounts = MountTable::new();
        mounts.mount("/", Box::new(TmpFs::new()));
        let mut kernel = Kernel::new(Arch::Aarch64, mounts);
        let mut cx = ServiceCtx::default();
        cx.cur.pid = 1;
        // These tests drive the handlers directly (no boot/run), so mm 0 needs
        // its mmap arena set up here.
        cx.cur.mm = 0;
        kernel.set_mmap_area(0x1_0000 + 16 * PAGE, 0x1_0000);
        kernel
            .shared
            .get_mut()
            .unwrap()
            .mmap_areas
            .push(crate::kernel::Arena::new(0x1_0000 + 16 * PAGE, 0x1_0000));
        let mem = GuestMemory::new(0x1_0000, 16 * PAGE);
        (kernel, mem, cx)
    }

    #[test]
    fn mremap_grow_in_place_keeps_address_and_new_pages_work() {
        let (k, mut mem, mut cx) = setup();
        let mut sh = k.shared.lock().unwrap();
        // Two arena blocks, `lo` right below `hi` (the arena grows down); free
        // `hi`, so `lo` can grow into it in place.
        let hi = k.alloc_mmap(&mut sh, &mut cx, 2 * PAGE).unwrap();
        mem.map(hi, 2 * PAGE, Prot::rw()).unwrap();
        let lo = k.alloc_mmap(&mut sh, &mut cx, 2 * PAGE).unwrap();
        mem.map(lo, 2 * PAGE, Prot::rw()).unwrap();
        assert_eq!(lo + 2 * PAGE, hi);
        mem.write_u64(lo, 0x1111).unwrap();
        assert_eq!(k.sys_munmap(&mut sh, &mut cx, hi, 2 * PAGE, &mut mem), 0);

        let ret = k.sys_mremap(&mut sh, &mut cx, lo, 2 * PAGE, 4 * PAGE, 0, 0, &mut mem);
        assert_eq!(ret, lo as i64, "grow-in-place returns the same address");
        mem.write_u64(hi, 0xabcd_ef01).unwrap();
        assert_eq!(mem.read_u64(hi).unwrap(), 0xabcd_ef01, "grown pages usable");

        // The regression: the arena must know those pages are taken again, or
        // the next mmap gets them and zero-fills the grown buffer (musl's
        // allocator then aborts on the wiped chunk header — apk update).
        let next = k.alloc_mmap(&mut sh, &mut cx, 2 * PAGE).unwrap();
        assert!(next + 2 * PAGE <= lo || next >= lo + 4 * PAGE, "no overlap");
        assert_eq!(mem.read_u64(lo).unwrap(), 0x1111);
    }

    #[test]
    fn mremap_grow_never_takes_pages_outside_the_arena() {
        let (k, mut mem, mut cx) = setup();
        let mut sh = k.shared.lock().unwrap();
        // The topmost arena block: above it is not arena space (the stack guard
        // gap in a real process), so growing must relocate, not extend.
        let top = k.alloc_mmap(&mut sh, &mut cx, PAGE).unwrap();
        mem.map(top, PAGE, Prot::rw()).unwrap();
        let ret = k.sys_mremap(&mut sh, &mut cx, top, PAGE, 2 * PAGE, 0, 0, &mut mem);
        assert_eq!(ret, err(Errno::ENOMEM), "no in-place grow past the arena");
    }

    #[test]
    fn mremap_shrink_unmaps_tail() {
        let (k, mut mem, mut cx) = setup();
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();

        let ret = k.sys_mremap(
            &mut k.shared.lock().unwrap(),
            &mut cx,
            0x1_0000,
            4 * PAGE,
            2 * PAGE,
            0,
            0,
            &mut mem,
        );
        assert_eq!(ret, 0x1_0000, "shrink returns the old address");

        // The tail is gone: an access there now faults.
        let tail = 0x1_0000 + 2 * PAGE;
        assert!(matches!(mem.read_u64(tail), Err(MemError::Unmapped(_))));
        // The kept head still works.
        mem.write_u64(0x1_0000, 7).unwrap();
        assert_eq!(mem.read_u64(0x1_0000).unwrap(), 7);
    }

    #[test]
    fn mremap_maymove_relocates_when_blocked() {
        let (mut k, mut mem, mut cx) = setup();
        k.set_mmap_area(0x1_0000 + 16 * PAGE, 0x1_0000);
        // 1-page mapping immediately followed by an occupied page, so an
        // in-place grow is impossible.
        mem.map(0x1_0000, PAGE, Prot::rw()).unwrap();
        mem.map(0x1_1000, PAGE, Prot::rw()).unwrap();
        mem.write_u64(0x1_0000, 0x1122_3344).unwrap();

        let ret = k.sys_mremap(
            &mut k.shared.lock().unwrap(),
            &mut cx,
            0x1_0000,
            PAGE,
            2 * PAGE,
            MREMAP_MAYMOVE,
            0,
            &mut mem,
        );
        assert_ne!(ret, 0x1_0000, "MAYMOVE relocated the mapping");
        assert!(ret >= 0);
        // Old bytes were copied to the new region.
        assert_eq!(mem.read_u64(ret as u64).unwrap(), 0x1122_3344);
        // The old range is unmapped.
        assert!(matches!(mem.read_u64(0x1_0000), Err(MemError::Unmapped(_))));
    }

    #[test]
    fn mremap_fixed_honors_requested_destination() {
        let (k, mut mem, mut cx) = setup();
        // Source page with content, and a distinct reserved destination page.
        mem.map(0x1_0000, PAGE, Prot::rw()).unwrap();
        mem.write_u64(0x1_0000, 0x7777).unwrap();
        let dst = 0x1_5000;
        mem.map(dst, PAGE, Prot::rw()).unwrap();

        let ret = k.sys_mremap(
            &mut k.shared.lock().unwrap(),
            &mut cx,
            0x1_0000,
            PAGE,
            PAGE,
            MREMAP_MAYMOVE | MREMAP_FIXED,
            dst,
            &mut mem,
        );
        assert_eq!(ret, dst as i64, "MREMAP_FIXED lands at the requested addr");
        // Content moved to the destination; the source is unmapped.
        assert_eq!(mem.read_u64(dst).unwrap(), 0x7777);
        assert!(matches!(mem.read_u64(0x1_0000), Err(MemError::Unmapped(_))));
    }

    #[test]
    fn mremap_validates_arguments_like_linux() {
        let (k, mut mem, mut cx) = setup();
        mem.map(0x1_0000, 2 * PAGE, Prot::rw()).unwrap();
        let mut go = |old: u64, os: u64, ns: u64, fl: u64, na: u64, mem: &mut GuestMemory| {
            k.sys_mremap(
                &mut k.shared.lock().unwrap(),
                &mut cx,
                old,
                os,
                ns,
                fl,
                na,
                mem,
            )
        };
        let inval = -i64::from(Errno::EINVAL.0);
        assert_eq!(
            go(0x1_0010, PAGE, PAGE, 0, 0, &mut mem),
            inval,
            "unaligned old_addr"
        );
        assert_eq!(
            go(0x1_0000, PAGE, PAGE, 0x80, 0, &mut mem),
            inval,
            "unknown flag"
        );
        assert_eq!(
            go(0x1_0000, PAGE, PAGE, MREMAP_FIXED, 0x1_8000, &mut mem),
            inval,
            "FIXED w/o MAYMOVE"
        );
        assert_eq!(
            go(0x1_0000, PAGE, 2 * PAGE, 1 | 4, 0, &mut mem),
            inval,
            "DONTUNMAP resizing"
        );
        assert_eq!(
            go(
                0x1_0000,
                PAGE,
                PAGE,
                MREMAP_MAYMOVE | MREMAP_FIXED,
                0x1_1000 - PAGE / 2,
                &mut mem
            ),
            inval,
            "unaligned new_addr"
        );
        assert_eq!(
            go(
                0x1_0000,
                2 * PAGE,
                2 * PAGE,
                MREMAP_MAYMOVE | MREMAP_FIXED,
                0x1_1000,
                &mut mem
            ),
            inval,
            "overlapping FIXED ranges"
        );
    }

    #[test]
    fn mremap_keeps_protection_and_shared_frames() {
        let (k, mut mem, mut cx) = setup();
        // A read-only private page keeps PROT_READ at its new home.
        mem.map(0x1_0000, PAGE, Prot::rw()).unwrap();
        mem.write_u64(0x1_0000, 0x55).unwrap();
        mem.protect(0x1_0000, PAGE, Prot::READ).unwrap();
        let dst = 0x1_8000;
        let fl = MREMAP_MAYMOVE | MREMAP_FIXED;
        let ret = k.sys_mremap(
            &mut k.shared.lock().unwrap(),
            &mut cx,
            0x1_0000,
            PAGE,
            PAGE,
            fl,
            dst,
            &mut mem,
        );
        assert_eq!(ret, dst as i64);
        assert_eq!(mem.page_prot(dst), Some(Prot::READ));
        assert_eq!(mem.read_u64(dst).unwrap(), 0x55);

        // A shared page moves by frame: the new address aliases the same
        // physical memory (what a forked sibling still maps), not a copy.
        mem.map_shared_anon(0x1_2000, PAGE, Prot::rw()).unwrap();
        mem.write_u64(0x1_2000, 0x99).unwrap();
        let pa = mem.shared_phys(0x1_2000).unwrap();
        let dst2 = 0x1_a000;
        let ret = k.sys_mremap(
            &mut k.shared.lock().unwrap(),
            &mut cx,
            0x1_2000,
            PAGE,
            PAGE,
            fl,
            dst2,
            &mut mem,
        );
        assert_eq!(ret, dst2 as i64);
        assert_eq!(mem.shared_phys(dst2), Some(pa));
        assert_eq!(mem.read_u64(dst2).unwrap(), 0x99);

        // DONTUNMAP leaves the source mapped, empty.
        let dst3 = 0x1_c000;
        let ret = k.sys_mremap(
            &mut k.shared.lock().unwrap(),
            &mut cx,
            dst,
            PAGE,
            PAGE,
            MREMAP_MAYMOVE | 4 | MREMAP_FIXED,
            dst3,
            &mut mem,
        );
        assert_eq!(ret, dst3 as i64);
        assert_eq!(mem.read_u64(dst3).unwrap(), 0x55);
        assert_eq!(mem.read_u64(dst).unwrap(), 0);
    }

    /// A read-only shared memfd mapping (`maywrite` clear: sealed, or
    /// opened read-only) at `at`, `pages` long, over a shmem object of 8
    /// pages.
    fn map_sealed_memfd(mem: &mut GuestMemory, at: u64, pages: u64) {
        let obj =
            crate::vcpu::filemap::FileObj::new(mem.phys_arc(), mem.allocator(), 8 * PAGE, true);
        map_memfd(mem, &obj, at, pages, false);
    }

    /// A shared mapping of `obj` at `at`, `pages` long: writable if
    /// `maywrite`, else read-only and never to be made writable.
    fn map_memfd(
        mem: &mut GuestMemory,
        obj: &std::sync::Arc<crate::vcpu::filemap::FileObj>,
        at: u64,
        pages: u64,
        maywrite: bool,
    ) {
        let map = crate::vcpu::filemap::FileMap {
            obj: Some(std::sync::Arc::clone(obj)),
            pgoff: 0,
            shared: true,
            maywrite,
            name: "/memfd:sealed (deleted)".into(),
            dev: 1,
            ino: 9,
            file: None,
        };
        let prot = if maywrite { Prot::rw() } else { Prot::READ };
        mem.map_file(at, pages * PAGE, prot, map).unwrap();
    }

    /// MADV_REMOVE punches the file behind a shared mapping only through
    /// one that may be written (`madvise_remove`'s EACCES): through a
    /// read-only one it zeroed a sealed memfd's (or a read-only shared
    /// file's) pages for every other mapper. Private anonymous memory has
    /// no file: EINVAL.
    #[test]
    fn madvise_remove_needs_a_shared_mapping_that_may_be_written() {
        let (k, mut mem, _cx) = setup();
        let obj =
            crate::vcpu::filemap::FileObj::new(mem.phys_arc(), mem.allocator(), 8 * PAGE, true);
        map_memfd(&mut mem, &obj, 0x1_0000, 1, true);
        map_memfd(&mut mem, &obj, 0x1_2000, 1, false);
        mem.write_u64(0x1_0000, 0x5ec2e7).unwrap();
        assert_eq!(mem.read_u64(0x1_2000).unwrap(), 0x5ec2e7);
        let eacces = err(Errno::EACCES);
        assert_eq!(k.sys_madvise(0x1_2000, PAGE, MADV_REMOVE, &mut mem), eacces);
        // (And with the writable one in the range too: nothing is removed.)
        assert_eq!(
            k.sys_madvise(0x1_0000, 3 * PAGE, MADV_REMOVE, &mut mem),
            eacces
        );
        assert_eq!(mem.read_u64(0x1_0000).unwrap(), 0x5ec2e7, "kept");
        mem.map(0x1_4000, PAGE, Prot::rw()).unwrap();
        mem.write_u64(0x1_4000, 7).unwrap();
        let einval = err(Errno::EINVAL);
        assert_eq!(k.sys_madvise(0x1_4000, PAGE, MADV_REMOVE, &mut mem), einval);
        assert_eq!(mem.read_u64(0x1_4000).unwrap(), 7);
        // Through the writable mapping, or shared anonymous memory: zeros.
        assert_eq!(k.sys_madvise(0x1_0000, PAGE, MADV_REMOVE, &mut mem), 0);
        assert_eq!(mem.read_u64(0x1_2000).unwrap(), 0);
        mem.map_shared_anon(0x1_6000, PAGE, Prot::rw()).unwrap();
        mem.write_u64(0x1_6000, 9).unwrap();
        assert_eq!(k.sys_madvise(0x1_6000, PAGE, MADV_REMOVE, &mut mem), 0);
        assert_eq!(mem.read_u64(0x1_6000).unwrap(), 0);
    }

    /// The old range of an `mremap` must lie in one mapping (Linux's
    /// `vma_lookup`, EFAULT past its end): one that took in a writable
    /// page and then a read-only shared file mapping grew the file mapping
    /// writable with the first page's protection, letting the guest store
    /// into a sealed memfd's (or a root-owned file's) shared pages.
    #[test]
    fn mremap_of_a_range_across_two_mappings_is_efault() {
        let (k, mut mem, mut cx) = setup();
        mem.map(0x1_0000, PAGE, Prot::rw()).unwrap();
        map_sealed_memfd(&mut mem, 0x1_1000, 1);
        let mut go = |old: u64, os: u64, ns: u64, mem: &mut GuestMemory| {
            let mut sh = k.shared.lock().unwrap();
            k.sys_mremap(&mut sh, &mut cx, old, os, ns, MREMAP_MAYMOVE, 0, mem)
        };
        let efault = err(Errno::EFAULT);
        assert_eq!(go(0x1_0000, 2 * PAGE, 3 * PAGE, &mut mem), efault);
        // Two mappings of one protection but another backing, likewise.
        mem.map(0x1_4000, PAGE, Prot::READ).unwrap();
        map_sealed_memfd(&mut mem, 0x1_5000, 1);
        assert_eq!(go(0x1_4000, 2 * PAGE, 3 * PAGE, &mut mem), efault);
        // And two of one protection but another protection after them.
        mem.map(0x1_8000, PAGE, Prot::rw()).unwrap();
        mem.map(0x1_9000, PAGE, Prot::READ).unwrap();
        assert_eq!(go(0x1_8000, 2 * PAGE, 2 * PAGE, &mut mem), efault);
        // The file mapping on its own grows as itself: read-only, and never
        // to be made writable.
        let moved = go(0x1_1000, PAGE, 2 * PAGE, &mut mem);
        assert!(moved > 0, "{moved}");
        let moved = moved as u64;
        assert_eq!(mem.page_prot(moved + PAGE), Some(Prot::READ));
        assert!(mem.write_forbidden(moved, 2 * PAGE));
        // Adjacent anonymous mappings alike are one (Linux merges them).
        mem.map(0x1_a000, PAGE, Prot::rw()).unwrap();
        mem.map(0x1_b000, PAGE, Prot::rw()).unwrap();
        assert!(go(0x1_a000, 2 * PAGE, 3 * PAGE, &mut mem) > 0);
    }

    #[test]
    fn madvise_dontneed_zeros_pages() {
        let (k, mut mem, _cx) = setup();
        mem.map(0x1_0000, PAGE, Prot::rw()).unwrap();
        mem.write_u64(0x1_0010, 0xdead_beef).unwrap();

        assert_eq!(k.sys_madvise(0x1_0000, PAGE, MADV_DONTNEED, &mut mem), 0);
        assert_eq!(mem.read_u64(0x1_0010).unwrap(), 0, "page was zeroed");
    }

    #[test]
    fn madvise_dontneed_over_unmapped_is_enomem() {
        let (k, mut mem, _cx) = setup();
        // A mapped page, an unmapped hole and another mapped page: DONTNEED
        // across them answers ENOMEM for the hole, and the pages either
        // side of it took the advice all the same (`madvise_walk_vmas`).
        mem.map(0x1_0000, PAGE, Prot::rw()).unwrap();
        mem.map(0x1_2000, PAGE, Prot::rw()).unwrap();
        mem.write_u64(0x1_0000, 0x41).unwrap();
        mem.write_u64(0x1_2000, 0x42).unwrap();
        assert_eq!(
            k.sys_madvise(0x1_0000, 3 * PAGE, MADV_DONTNEED, &mut mem),
            err(Errno::ENOMEM),
        );
        assert_eq!(mem.read_u64(0x1_0000).unwrap(), 0);
        assert_eq!(mem.read_u64(0x1_2000).unwrap(), 0);
        // (Nothing mapped at all in it: just the error.)
        assert_eq!(
            k.sys_madvise(0x1_4000, 2 * PAGE, MADV_DONTNEED, &mut mem),
            err(Errno::ENOMEM),
        );
    }

    #[test]
    fn mincore_reports_real_residency() {
        let (k, mut mem, _cx) = setup();
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();
        // Touch pages 0 and 2 so they get a backing frame; 1 and 3 stay lazy.
        mem.write_u64(0x1_0000, 1).unwrap();
        mem.write_u64(0x1_0000 + 2 * PAGE, 1).unwrap();
        let out = 0x1_0000; // report vector shares page 0 (already resident)
        assert_eq!(k.sys_mincore(0x1_0000, 4 * PAGE, out, &mut mem), 0);
        // 1 only for the touched (resident) pages, 0 for the demand-paged ones.
        assert_eq!(mem.read_vec(out, 4).unwrap(), vec![1, 0, 1, 0]);
    }

    #[test]
    fn mincore_over_unmapped_is_enomem() {
        let (k, mut mem, _cx) = setup();
        mem.map(0x1_0000, PAGE, Prot::rw()).unwrap();
        // Range extends into an unmapped page → ENOMEM.
        assert_eq!(
            k.sys_mincore(0x1_0000, 2 * PAGE, 0x1_0000, &mut mem),
            err(Errno::ENOMEM),
        );
    }

    #[test]
    fn msync_rejects_bad_flags() {
        let (k, mut mem, mut cx) = setup();
        let mut v = DummyVcpu;
        // MS_SYNC(4) | MS_ASYNC(1) together is mutually exclusive → EINVAL.
        assert_eq!(
            k.dispatch(
                &mut cx,
                Sysno::Msync,
                0,
                &[0, PAGE, 5, 0, 0, 0],
                &mut v,
                &mut mem
            ),
            err(Errno::EINVAL),
        );
        // An unknown flag bit → EINVAL.
        assert_eq!(
            k.dispatch(
                &mut cx,
                Sysno::Msync,
                0,
                &[0, PAGE, 0x10, 0, 0, 0],
                &mut v,
                &mut mem
            ),
            err(Errno::EINVAL),
        );
        // MS_SYNC alone is fine (no shared maps: a plain no-op success).
        assert_eq!(
            k.dispatch(
                &mut cx,
                Sysno::Msync,
                0,
                &[0, PAGE, 4, 0, 0, 0],
                &mut v,
                &mut mem
            ),
            0,
        );
    }

    #[test]
    fn mlock_family_are_noops() {
        let (k, mut mem, mut cx) = setup();
        let mut v = DummyVcpu;
        for s in [
            Sysno::Mlock,
            Sysno::Mlock2,
            Sysno::Munlock,
            Sysno::Munlockall,
            Sysno::Msync,
        ] {
            assert_eq!(
                k.dispatch(&mut cx, s, 0, &[0; 6], &mut v, &mut mem),
                0,
                "{s:?}"
            );
        }
        // mlockall needs MCL_CURRENT and/or MCL_FUTURE; MCL_ONFAULT alone or
        // nothing at all is EINVAL, as are unknown bits.
        let ml = |k: &Kernel, cx: &mut ServiceCtx, mem: &mut GuestMemory, f: u64| {
            k.dispatch(
                cx,
                Sysno::Mlockall,
                0,
                &[f, 0, 0, 0, 0, 0],
                &mut DummyVcpu,
                mem,
            )
        };
        assert_eq!(ml(&k, &mut cx, &mut mem, 1 | 2), 0);
        assert_eq!(ml(&k, &mut cx, &mut mem, 0), err(Errno::EINVAL));
        assert_eq!(ml(&k, &mut cx, &mut mem, 4), err(Errno::EINVAL));
        assert_eq!(ml(&k, &mut cx, &mut mem, 8 | 1), err(Errno::EINVAL));
        // mlock over an unmapped range is ENOMEM; mlock2's only flag is ONFAULT.
        let r = k.dispatch(
            &mut cx,
            Sysno::Mlock,
            0,
            &[0x7_0000, 4096, 0, 0, 0, 0],
            &mut v,
            &mut mem,
        );
        assert_eq!(r, err(Errno::ENOMEM));
        let r = k.dispatch(
            &mut cx,
            Sysno::Mlock2,
            0,
            &[0, 0, 2, 0, 0, 0],
            &mut v,
            &mut mem,
        );
        assert_eq!(r, err(Errno::EINVAL));
        // madvise: unknown advice / unaligned address are EINVAL.
        let r = k.dispatch(
            &mut cx,
            Sysno::Madvise,
            0,
            &[0x1_0000, 4096, 77, 0, 0, 0],
            &mut v,
            &mut mem,
        );
        assert_eq!(r, err(Errno::EINVAL));
        let r = k.dispatch(
            &mut cx,
            Sysno::Madvise,
            0,
            &[0x1_0001, 4096, 4, 0, 0, 0],
            &mut v,
            &mut mem,
        );
        assert_eq!(r, err(Errno::EINVAL));
    }
}
