//! Per-process x86-64 page tables + a software page-walker.
//!
//! Phase 2 of the MMU refactor. [`crate::vcpu::phys`] (Phase 1) gave us a single
//! always-resident pool of guest-*physical* RAM plus a refcounting frame
//! allocator; this module builds a *real* 4-level x86-64 page-table tree over
//! those frames — one tree per process, each rooted at its own PML4 frame (its
//! `CR3`). An [`AddrSpace`] maps guest *virtual* addresses to physical frames and
//! carries a software walker ([`AddrSpace::translate`]) so the host side (the
//! interpreter, syscall copy-in/out, the loader) can resolve a guest pointer the
//! same way the hardware walker will once this is wired into KVM.
//!
//! # Why real page tables
//! The old model ([`crate::vcpu::mem::GuestMemory`]) keeps a flat protection
//! bitmap and rebuilds identity-mapped shadow tables from it. Here each process
//! instead *owns* a tree of `PhysMem` frames: interior tables (PML4 → PDPT → PD →
//! PT) and 4 KiB leaf pages. This is what lets two processes share a physical
//! frame copy-on-write (see [`AddrSpace::fork_cow`]) and what a per-process `CR3`
//! switch selects between.
//!
//! # 4 KiB leaves only
//! User memory is mapped exclusively with 4 KiB leaf pages — no huge pages. That
//! keeps the walker and the CoW machinery uniform (every leaf is one frame), at
//! the cost of a PT page per 2 MiB of mapped address space.
//!
//! # Atomic PTE publish
//! Every entry (interior or leaf) is installed with a single aligned 64-bit store
//! ([`PhysMem::write_u64_atomic`]). Once these tables back a KVM memslot, a
//! sibling vcpu's hardware walker runs lockless against them; an aligned store is
//! atomic on x86-64, so that walker sees either the whole old or the whole new
//! entry, never a torn mix. We adopt the same discipline now even though nothing
//! walks these concurrently yet, so the invariant holds by construction when
//! Phase 3 wires them in.
//!
//! # Threads running at once
//! The threads of one process share its tree, and on a hardware backend each
//! runs on a vcpu of its own with the address space's lock released. A vcpu
//! caches translations (its TLB), so a mapping taken away or narrowed must
//! be out of every one of them before its frame is used for anything else,
//! and before the call that took it away returns (`munmap`, `mprotect`, a
//! copy-on-write break, `fork`). So each vcpu out there is on a list here
//! ([`Runners`]), and whatever changes a present entry first calls them all
//! out of the guest ([`Runners::stop`]): a TLB shootdown. None gets back in
//! before the change is done, since going in takes the lock the changer
//! holds, and each flushes its TLB on the way in (see
//! `GuestMemory::tlb_generation`). An entry that only *appears* needs none
//! of this: a CPU caches no translation for a page that isn't there.
//!
//! # `destroy`, not `Drop`
//! An [`AddrSpace`] owns frames in the shared pool, but freeing them requires the
//! `FrameAllocator` and `PhysMem`, which `Drop` cannot borrow. So teardown is the
//! explicit by-value [`AddrSpace::destroy`]; simply dropping an `AddrSpace` leaks
//! every frame it owns. Callers *must* `destroy` it (a debug leak-check would be a
//! reasonable future addition).
//!
//! This module is self-contained and not yet wired into the rest of the crate;
//! its whole public surface is exercised by the tests below, so the module-wide
//! `allow(dead_code)` keeps a non-test release build warning-free (matching the
//! Phase 1 convention in [`crate::vcpu::phys`]).
#![allow(dead_code)]

use super::mem::{PAGE_SIZE, Prot};
use super::phys::{FrameAllocator, PhysMem};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// One run of a vcpu with its address space's lock released, as the thread
/// running it and [`Runners::stop`] both see it.
#[derive(Debug, Default)]
pub(crate) struct UnlockedRun {
    /// Set, under the address space's lock, before the lock is released for
    /// the run; cleared by the vcpu's thread once it is out of the guest.
    in_guest: AtomicBool,
    /// [`Runners::stop`] kicked it out of the guest, and the interruption
    /// that makes hasn't been taken for one yet.
    called_out: AtomicBool,
}

impl UnlockedRun {
    /// Whether an interruption of the run is (also) [`Runners::stop`]'s
    /// doing, rather than the end of the task's time on its CPU. Asked once
    /// per interruption.
    pub(crate) fn was_called_out(&self) -> bool {
        self.called_out.swap(false, Ordering::SeqCst)
    }

    /// The vcpu is out of the guest: it uses none of its cached translations
    /// again before it has taken the address space's lock.
    pub(crate) fn left(&self) {
        self.in_guest.store(false, Ordering::SeqCst);
    }
}

/// The vcpus running an address space's threads with its lock released.
#[derive(Default)]
pub(crate) struct Runners(Vec<(Arc<UnlockedRun>, super::Kick)>);

impl std::fmt::Debug for Runners {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Runners({})", self.0.len())
    }
}

impl Runners {
    /// A vcpu is about to run with the lock released: `kick` brings it out
    /// of the guest, and it calls [`UnlockedRun::left`] once it is.
    pub(crate) fn enter(&mut self, run: &Arc<UnlockedRun>, kick: super::Kick) {
        self.0.retain(|(r, _)| r.in_guest.load(Ordering::SeqCst));
        run.in_guest.store(true, Ordering::SeqCst);
        self.0.push((Arc::clone(run), kick));
    }

    /// Call every vcpu out of the guest and wait until each is. The caller
    /// holds the address space's lock, which they need to go back in: none
    /// runs again until it is released.
    pub(crate) fn stop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        let t0 = crate::kernel::stats::start();
        let mut out = false;
        for (run, kick) in &self.0 {
            if run.in_guest.load(Ordering::SeqCst) {
                run.called_out.store(true, Ordering::SeqCst);
                kick();
                out = true;
            }
        }
        // A kick ends a run within microseconds, unless the host has the
        // vcpu's thread descheduled.
        let mut spins = 0u32;
        while self
            .0
            .iter()
            .any(|(r, _)| r.in_guest.load(Ordering::SeqCst))
        {
            if spins < 200 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        self.0.clear();
        if out {
            crate::kernel::stats::event(crate::kernel::stats::Event::Shootdown, t0);
        }
    }
}

/// The descriptor format of a page-table tree. Both are 4-level, 4 KiB-granule,
/// 48-bit trees of 512 eight-byte entries indexed by the same virtual-address
/// bits, so one walker serves both; only what the bits *in* an entry mean
/// differs. Each tree is in its guest architecture's format so that
/// architecture's hardware walker can use it (KVM/x86-64, HVF/arm64); the
/// software walker reads either. All the address spaces of one physical pool
/// share its format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PtFormat {
    /// x86-64 long-mode PTEs.
    X86_64 = 0,
    /// arm64 VMSAv8-64 stage-1 descriptors (4 KiB granule).
    Aarch64 = 1,
}

impl PtFormat {
    pub(crate) fn from_u8(v: u8) -> Self {
        if v == Self::Aarch64 as u8 {
            Self::Aarch64
        } else {
            Self::X86_64
        }
    }

    /// The format a guest of `arch` walks.
    #[must_use]
    pub fn for_arch(arch: crate::abi::Arch) -> Self {
        match arch {
            crate::abi::Arch::Aarch64 => Self::Aarch64,
            crate::abi::Arch::X86_64 => Self::X86_64,
        }
    }
}

// Bit 0 is "present"/"valid" in both formats, so a zero entry is empty in both.
const P: u64 = 1 << 0;

// x86-64 PTE flag bits (identical across all four levels).
const RW: u64 = 1 << 1; // writable
const US: u64 = 1 << 2; // user-accessible
const NX: u64 = 1 << 63; // no-execute (needs EFER.NXE)
/// Mask selecting the frame's physical address out of an x86-64 PTE (bits
/// 12..=51). The low 12 bits are flags; the top 12 bits are NX + reserved.
/// Accessed/Dirty (bits 5, 6), set by the CPU, fall outside it and outside
/// what [`leaf_prot`] reads, so they never change the mapping we installed.
const ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;

// arm64 stage-1 descriptor bits (4 KiB granule).
/// Bit 1: "table" at levels 0–2, "page" at level 3 — set in every entry we write.
const A_TABLE_PAGE: u64 = 1 << 1;
/// `AttrIndx` = 0: `MAIR_EL1` attribute 0, normal write-back memory.
const A_ATTR_NORMAL: u64 = 0 << 2;
/// `AP[1]`: EL0 may access the page.
const A_AP_EL0: u64 = 1 << 6;
/// `AP[2]`: read-only (at every level of privilege).
const A_AP_RO: u64 = 1 << 7;
/// `SH` = inner shareable.
const A_SH_INNER: u64 = 3 << 8;
/// The access flag. Set from the start: nothing here wants access-flag faults.
const A_AF: u64 = 1 << 10;
/// Not global: the TLB tags the translation with the address space's ASID, so
/// switching processes needs no flush (each space has its own ASID).
const A_NG: u64 = 1 << 11;
/// Privileged (EL1) execute-never.
const A_PXN: u64 = 1 << 53;
/// Unprivileged (EL0) execute-never.
const A_UXN: u64 = 1 << 54;
/// The output address of a descriptor (bits 12..=47).
const A_ADDR: u64 = 0x0000_ffff_ffff_f000;

/// Entries per table at every level (a 4 KiB table of 8-byte entries).
const ENTRIES: u64 = 512;

/// Number of paging levels (PML4=4, PDPT=3, PD=2, PT=1).
const PML4_LEVEL: u32 = 4;

/// Index into the level-`n` table for `vaddr`. Level 4 uses bits 39..47, 3 uses
/// 30..38, 2 uses 21..29, 1 uses 12..20 — 9 bits each.
fn table_index(vaddr: u64, level: u32) -> u64 {
    let shift = 12 + 9 * (level - 1);
    (vaddr >> shift) & 0x1ff
}

/// Interior (non-leaf) entry flags. x86-64: present, writable, user — effective
/// permission is the AND down the walk, so interior tables stay permissive and
/// the leaf carries the real protection. The same three bits are a valid arm64
/// table descriptor (valid + table; bit 2 is ignored there) with no
/// hierarchical restrictions.
const INTERIOR: u64 = P | RW | US;

/// How the entries of one pool's tables are encoded: its [`PtFormat`] and the
/// guest-physical address its physical address 0 appears at to the hardware
/// walker ([`PhysMem::base`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Enc {
    arm: bool,
    base: u64,
}

impl Enc {
    pub(crate) fn of(phys: &PhysMem) -> Self {
        Self {
            arm: phys.format() == PtFormat::Aarch64,
            base: phys.base(),
        }
    }

    /// Whether putting leaf `new` where the present leaf `old` is takes
    /// anything away from a CPU that has `old` cached: another frame, or a
    /// kind of access no longer allowed. One that only allows more does not:
    /// a CPU going by the old entry faults, and the fault finds the access
    /// allowed and goes back (the CPU drops the entry it faulted on).
    fn narrows(self, old: u64, new: u64) -> bool {
        if self.arm {
            return old != new;
        }
        (old ^ new) & ADDR_MASK != 0
            || (old & RW != 0 && new & RW == 0)
            || (old & US != 0 && new & US == 0)
            || (old & NX == 0 && new & NX != 0)
    }

    /// The pool physical address an entry points at.
    fn addr(self, e: u64) -> u64 {
        let mask = if self.arm { A_ADDR } else { ADDR_MASK };
        (e & mask).wrapping_sub(self.base)
    }

    /// An interior entry pointing at the table at pool address `pa`.
    pub(crate) fn interior(self, pa: u64) -> u64 {
        (pa + self.base) | INTERIOR
    }

    /// A leaf mapping pool address `pa` with protection `prot`. `supervisor`
    /// makes the page reachable only from the kernel (ring 0 / EL1).
    pub(crate) fn leaf(self, pa: u64, prot: Prot, supervisor: bool) -> u64 {
        let pa = pa + self.base;
        if !self.arm {
            let mut f = P;
            // A user page that grants nothing (PROT_NONE with a frame behind
            // it) is kept present but kernel-only, so CPL 3 faults on it: a
            // present user leaf is readable whatever else it says, and a
            // page touched and then made PROT_NONE stayed so.
            if !supervisor && prot != Prot::NONE {
                f |= US;
            }
            if prot.contains(Prot::WRITE) {
                f |= RW;
            }
            if !prot.contains(Prot::EXEC) {
                f |= NX;
            }
            return pa | f;
        }
        let mut f = P | A_TABLE_PAGE | A_ATTR_NORMAL | A_SH_INNER | A_AF | A_NG;
        // A user page that grants nothing (PROT_NONE with a frame behind it) is
        // kept present but kernel-only, so EL0 faults on it.
        if !supervisor && prot.contains(Prot::READ) {
            f |= A_AP_EL0;
        }
        if !prot.contains(Prot::WRITE) {
            f |= A_AP_RO;
        }
        // The kernel never runs user pages, nor EL0 kernel ones.
        let exec = prot.contains(Prot::EXEC);
        if supervisor {
            f |= A_UXN | if exec { 0 } else { A_PXN };
        } else {
            f |= A_PXN
                | if exec && prot.contains(Prot::READ) {
                    0
                } else {
                    A_UXN
                };
        }
        pa | f
    }

    /// The protection of the present leaf `e`, and whether it is kernel-only.
    /// A present page is always readable (to the level that may access it).
    fn leaf_prot(self, e: u64) -> (Prot, bool) {
        let mut bits = Prot::READ.0;
        if !self.arm {
            if e & RW != 0 {
                bits |= Prot::WRITE.0;
            }
            if e & NX == 0 {
                bits |= Prot::EXEC.0;
            }
            return (Prot(bits), e & US == 0);
        }
        let supervisor = e & A_AP_EL0 == 0;
        if e & A_AP_RO == 0 {
            bits |= Prot::WRITE.0;
        }
        let xn = if supervisor { A_PXN } else { A_UXN };
        if e & xn == 0 {
            bits |= Prot::EXEC.0;
        }
        (Prot(bits), supervisor)
    }

    /// Whether the present leaf `e` is writable.
    fn writable(self, e: u64) -> bool {
        if self.arm {
            e & A_AP_RO == 0
        } else {
            e & RW != 0
        }
    }

    /// The present leaf `e` with write permission taken away.
    fn read_only(self, e: u64) -> u64 {
        if self.arm { e | A_AP_RO } else { e & !RW }
    }
}

/// The result of a successful software walk: the physical byte address the guest
/// virtual address resolves to, plus the leaf's effective protection and whether
/// it is supervisor-only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Translation {
    /// Physical byte address: `frame_pa | (vaddr & 0xfff)`.
    pub paddr: u64,
    /// Effective protection of the leaf page.
    pub prot: Prot,
    /// `true` if the leaf's `US` bit is clear (kernel-only).
    pub supervisor: bool,
}

/// Why a [`AddrSpace::map`] could not install a mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapErr {
    /// The address space belongs to a process that has exited.
    Retired,
    /// `vaddr` or `frame_pa` was not 4 KiB-aligned; the offending address.
    Misaligned(u64),
    /// The frame allocator was exhausted while allocating an interior table. Any
    /// interior tables allocated before the failure stay linked into the tree
    /// (reachable, reused by a later `map`, and freed by `destroy`) — nothing is
    /// leaked, but the mapping was not installed.
    OutOfFrames,
}

/// One process's virtual address space: a 4-level x86-64 page-table tree whose
/// frames come from the shared [`FrameAllocator`]/[`PhysMem`] pool.
///
/// The `pml4` physical address is both the tree root and the identity of the
/// address space (it goes into KVM `sregs.cr3`). An `AddrSpace` must be torn down
/// with [`AddrSpace::destroy`], never merely dropped — see the module docs.
#[derive(Debug)]
pub struct AddrSpace {
    /// Physical address of the PML4 frame (the `CR3` value).
    pml4: u64,
    /// The vcpus running this space's threads with its lock released, to
    /// call out before a present entry changes (see the module docs).
    pub(crate) runners: Runners,
    // TODO: a small direct-mapped software TLB (last N vaddr→paddr+prot),
    // flushed on every map/unmap/protect/fork_cow, to make repeated `translate`
    // cheap for the Phase 3 interpreter. Correctness first; omitted for now.
}

impl AddrSpace {
    /// Create an empty address space: allocate a zeroed PML4 frame. `None` if the
    /// allocator is exhausted.
    #[must_use]
    pub fn new(fa: &mut FrameAllocator, phys: &PhysMem) -> Option<Self> {
        let pml4 = fa.alloc(phys)?; // alloc returns a zeroed frame
        Some(Self {
            pml4,
            runners: Runners::default(),
        })
    }

    /// The PML4 physical address — the `CR3` value and the address space's
    /// identity.
    #[must_use]
    pub fn cr3(&self) -> u64 {
        self.pml4
    }

    /// A space holding no frames at all, for a process that has exited. Frame 0
    /// is the permanently pinned, zeroed null frame, so every lookup finds nothing
    /// and [`AddrSpace::map`] refuses.
    pub(crate) fn retired() -> Self {
        Self {
            pml4: 0,
            runners: Runners::default(),
        }
    }

    /// Read the entry at slot `idx` of the table at `table_pa`.
    fn entry(phys: &PhysMem, table_pa: u64, idx: u64) -> u64 {
        phys.read_u64(table_pa + idx * 8)
    }

    /// Follow the present interior entry at `table_pa[idx]`, or allocate a fresh
    /// zeroed sub-table and link it in (`INTERIOR` flags, atomic publish).
    /// Returns the child table's physical address, or `None` on exhaustion.
    fn next_or_alloc(
        enc: Enc,
        table_pa: u64,
        idx: u64,
        fa: &mut FrameAllocator,
        phys: &PhysMem,
    ) -> Option<u64> {
        let e = Self::entry(phys, table_pa, idx);
        if e & P != 0 {
            return Some(enc.addr(e));
        }
        let child = fa.alloc(phys)?;
        phys.write_u64_atomic(table_pa + idx * 8, enc.interior(child));
        Some(child)
    }

    /// Follow the present interior entry at `table_pa[idx]`, or `None` if it is
    /// not present (read-only walk; used by `translate`/`unmap`/`protect`).
    fn next(enc: Enc, phys: &PhysMem, table_pa: u64, idx: u64) -> Option<u64> {
        let e = Self::entry(phys, table_pa, idx);
        (e & P != 0).then(|| enc.addr(e))
    }

    /// Install `vaddr -> frame_pa` with protection `prot`, allocating any missing
    /// interior tables. Both addresses must be 4 KiB-aligned.
    ///
    /// If a leaf already existed at `vaddr` it is overwritten and its old
    /// `frame_pa` is returned as `Ok(Some(old))` so the caller can `decref` the
    /// clobbered frame; `Ok(None)` means the slot was previously empty. On
    /// allocation failure returns `Err(MapErr::OutOfFrames)` with no leak (see
    /// [`MapErr::OutOfFrames`]).
    pub fn map(
        &mut self,
        vaddr: u64,
        frame_pa: u64,
        prot: Prot,
        supervisor: bool,
        fa: &mut FrameAllocator,
        phys: &PhysMem,
    ) -> Result<Option<u64>, MapErr> {
        if self.pml4 == 0 {
            return Err(MapErr::Retired);
        }
        if !vaddr.is_multiple_of(PAGE_SIZE) {
            return Err(MapErr::Misaligned(vaddr));
        }
        if !frame_pa.is_multiple_of(PAGE_SIZE) {
            return Err(MapErr::Misaligned(frame_pa));
        }
        let enc = Enc::of(phys);
        let pdpt = Self::next_or_alloc(enc, self.pml4, table_index(vaddr, 4), fa, phys)
            .ok_or(MapErr::OutOfFrames)?;
        let pd = Self::next_or_alloc(enc, pdpt, table_index(vaddr, 3), fa, phys)
            .ok_or(MapErr::OutOfFrames)?;
        let pt = Self::next_or_alloc(enc, pd, table_index(vaddr, 2), fa, phys)
            .ok_or(MapErr::OutOfFrames)?;

        let leaf_pa = pt + table_index(vaddr, 1) * 8;
        let old = phys.read_u64(leaf_pa);
        let old_frame = (old & P != 0).then(|| enc.addr(old));
        let new = enc.leaf(frame_pa, prot, supervisor);
        // Another mapping where one was: out of every TLB first.
        if old & P != 0 && enc.narrows(old, new) {
            self.runners.stop();
        }

        // Single aligned store: a concurrent hardware walker sees whole-old or
        // whole-new, never a torn PTE.
        phys.write_u64_atomic(leaf_pa, new);
        Ok(old_frame)
    }

    /// Walk to the leaf PTE physical address for `vaddr`, following only present
    /// interior entries. `None` if any interior level is not present.
    fn leaf_pte_pa(&self, enc: Enc, phys: &PhysMem, vaddr: u64) -> Option<u64> {
        let pdpt = Self::next(enc, phys, self.pml4, table_index(vaddr, 4))?;
        let pd = Self::next(enc, phys, pdpt, table_index(vaddr, 3))?;
        let pt = Self::next(enc, phys, pd, table_index(vaddr, 2))?;
        Some(pt + table_index(vaddr, 1) * 8)
    }

    /// Software 4-level walk: resolve `vaddr` to a physical byte address plus the
    /// leaf's protection. `None` if any level (including the leaf) is not present.
    #[must_use]
    pub fn translate(&self, vaddr: u64, phys: &PhysMem) -> Option<Translation> {
        let enc = Enc::of(phys);
        let leaf_pa = self.leaf_pte_pa(enc, phys, vaddr)?;
        let entry = phys.read_u64(leaf_pa);
        if entry & P == 0 {
            return None;
        }
        let (prot, supervisor) = enc.leaf_prot(entry);
        Some(Translation {
            paddr: enc.addr(entry) | (vaddr & (PAGE_SIZE - 1)),
            prot,
            supervisor,
        })
    }

    /// Rewrite the permission bits of an existing leaf (same frame). Returns
    /// whether `vaddr` was mapped. AD bits are dropped in the rewrite, which is
    /// correct — the CPU re-sets them on the next access.
    pub fn protect(&mut self, vaddr: u64, prot: Prot, supervisor: bool, phys: &PhysMem) -> bool {
        let enc = Enc::of(phys);
        let Some(leaf_pa) = self.leaf_pte_pa(enc, phys, vaddr) else {
            return false;
        };
        let entry = phys.read_u64(leaf_pa);
        if entry & P == 0 {
            return false;
        }
        let new = enc.leaf(enc.addr(entry), prot, supervisor);
        if enc.narrows(entry, new) {
            self.runners.stop();
        }
        phys.write_u64_atomic(leaf_pa, new);
        true
    }

    /// Whether every entry of the table at `table_pa` is zero (not present).
    fn table_is_empty(phys: &PhysMem, table_pa: u64) -> bool {
        (0..ENTRIES).all(|i| phys.read_u64(table_pa + i * 8) == 0)
    }

    /// Remove the mapping at `vaddr`. Clears the leaf PTE (atomic store of 0) and
    /// returns the frame it pointed at so the caller can `decref` it — this does
    /// *not* touch the data frame's refcount. `None` if `vaddr` was not mapped.
    ///
    /// Any interior table (PT, then PD, then PDPT) that becomes entirely empty as
    /// a result is freed back to `fa` and unlinked from its parent, so an address
    /// space does not accumulate empty tables after churn.
    pub fn unmap(&mut self, vaddr: u64, fa: &mut FrameAllocator, phys: &PhysMem) -> Option<u64> {
        // Resolve the full chain of tables, bailing if any level is absent.
        let enc = Enc::of(phys);
        let pdpt = Self::next(enc, phys, self.pml4, table_index(vaddr, 4))?;
        let pd = Self::next(enc, phys, pdpt, table_index(vaddr, 3))?;
        let pt = Self::next(enc, phys, pd, table_index(vaddr, 2))?;
        let leaf_pa = pt + table_index(vaddr, 1) * 8;
        let entry = phys.read_u64(leaf_pa);
        if entry & P == 0 {
            return None;
        }
        let frame = enc.addr(entry);
        self.runners.stop();
        phys.write_u64_atomic(leaf_pa, 0);

        // Walk back up: free each table that just became empty and clear the
        // parent slot that pointed at it. Stop at the first non-empty level (and
        // never free the PML4 — it lives for the address space's lifetime).
        if Self::table_is_empty(phys, pt) {
            phys.write_u64_atomic(pd + table_index(vaddr, 2) * 8, 0);
            fa.free(pt);
            if Self::table_is_empty(phys, pd) {
                phys.write_u64_atomic(pdpt + table_index(vaddr, 3) * 8, 0);
                fa.free(pd);
                if Self::table_is_empty(phys, pdpt) {
                    phys.write_u64_atomic(self.pml4 + table_index(vaddr, 4) * 8, 0);
                    fa.free(pdpt);
                }
            }
        }
        Some(frame)
    }

    /// [`Self::unmap`] every page of `[start, end)` (page-aligned), in one
    /// walk of the tree that skips what isn't there: the frames the leaves
    /// pointed at, for the caller to `decref`. Tables left empty are freed.
    pub fn unmap_range(
        &mut self,
        start: u64,
        end: u64,
        fa: &mut FrameAllocator,
        phys: &PhysMem,
    ) -> Vec<u64> {
        let mut frames = Vec::new();
        if self.pml4 != 0 && start < end {
            let enc = Enc::of(phys);
            unmap_subtree(
                enc,
                PML4_LEVEL,
                self.pml4,
                0,
                (start, end),
                fa,
                phys,
                (&mut frames, &mut self.runners),
            );
        }
        frames
    }

    /// The pages of `[start, end)` (page-aligned) that have a leaf, in order:
    /// one walk of the tree that skips what isn't there.
    #[must_use]
    pub fn leaves_in(&self, start: u64, end: u64, phys: &PhysMem) -> Vec<u64> {
        let mut pages = Vec::new();
        if self.pml4 != 0 && start < end {
            let enc = Enc::of(phys);
            leaves_subtree(
                enc,
                PML4_LEVEL,
                self.pml4,
                0,
                (start, end),
                phys,
                &mut pages,
            );
        }
        pages
    }

    /// Create a copy-on-write child of this address space.
    ///
    /// The child gets fresh interior tables (its own PML4/PDPT/PD/PT frames) but
    /// *shares* every mapped leaf frame with the parent: for each present leaf we
    /// `incref` the frame and give the child a read-only leaf pointing at it, then
    /// clear write in the parent's matching leaf too — so a store on either side
    /// faults and the (later-phase) fault handler privatizes the frame. NX/US are
    /// preserved on both sides.
    ///
    /// Failure semantics: the parent is left **untouched** on failure. The child
    /// is built (and its shared frames `incref`ed) in a first pass that never
    /// mutates the parent; only after that pass fully succeeds does a second pass
    /// clear write in the parent. On allocation failure the half-built child is
    /// `destroy`ed (freeing its interior tables and `decref`ing the frames the
    /// first pass shared, exactly undoing the increfs) and `None` is returned.
    #[must_use]
    pub fn fork_cow(&mut self, fa: &mut FrameAllocator, phys: &PhysMem) -> Option<Self> {
        let enc = Enc::of(phys);
        let child_pml4 = fa.alloc(phys)?;
        let child = Self {
            pml4: child_pml4,
            runners: Runners::default(),
        };
        // The other threads stay out while the tree is copied and then made
        // read-only: a store of theirs in between would be in one copy only.
        self.runners.stop();
        if clone_subtree(enc, PML4_LEVEL, self.pml4, child_pml4, fa, phys).is_err() {
            // Undo everything the first pass did without having touched the parent.
            child.destroy(fa, phys);
            return None;
        }
        // Second pass, now that the child is fully built: make the parent's leaves
        // read-only so both sides fault-on-write.
        clear_leaf_write(enc, PML4_LEVEL, self.pml4, phys);
        Some(child)
    }

    /// Rewrite every entry of the tree from encoding `from` to `to` (another
    /// format, another guest-physical base) in place: the same tables, frames
    /// and protections, readable by the other walker. For a pool whose format
    /// changes after its first tables were built.
    pub(crate) fn reencode(&mut self, from: Enc, to: Enc, phys: &PhysMem) {
        if self.pml4 != 0 && from != to {
            self.runners.stop();
            reencode_subtree(from, to, PML4_LEVEL, self.pml4, phys);
        }
    }

    /// Tear down the whole tree: `decref` every mapped data frame and free every
    /// page-table frame (leaves up through the PML4) back to `fa`. Consumes the
    /// `AddrSpace` — see the module docs on why this can't be `Drop`.
    pub fn destroy(mut self, fa: &mut FrameAllocator, phys: &PhysMem) {
        if self.pml4 == 0 {
            return;
        }
        // (A thread still in the guest is one its process's `execve` or exit
        // has already killed.)
        self.runners.stop();
        free_subtree(Enc::of(phys), PML4_LEVEL, self.pml4, fa, phys);
        fa.free(self.pml4);
    }
}

/// Recursively copy the parent table at `parent_pa` (level `level`) into the
/// freshly-allocated child table at `child_pa`. Interior levels allocate new
/// child sub-tables; the leaf level (`level == 1`) shares the parent's data
/// frames copy-on-write: `incref` and install a read-only child leaf. Returns
/// `Err(())` on allocator exhaustion, leaving the child partially built but fully
/// reachable (so [`AddrSpace::destroy`] can reclaim it and balance the increfs).
fn clone_subtree(
    enc: Enc,
    level: u32,
    parent_pa: u64,
    child_pa: u64,
    fa: &mut FrameAllocator,
    phys: &PhysMem,
) -> Result<(), ()> {
    for idx in 0..ENTRIES {
        let e = AddrSpace::entry(phys, parent_pa, idx);
        if e & P == 0 {
            continue;
        }
        if level == 1 {
            // Leaf: share the frame read-only. Preserve every bit (frame, user,
            // execute, …) except write, which goes so a write faults on both sides.
            fa.incref(enc.addr(e));
            phys.write_u64_atomic(child_pa + idx * 8, enc.read_only(e));
        } else {
            // Interior: allocate the child's own sub-table and recurse.
            let child_sub = fa.alloc(phys).ok_or(())?;
            phys.write_u64_atomic(child_pa + idx * 8, enc.interior(child_sub));
            clone_subtree(enc, level - 1, enc.addr(e), child_sub, fa, phys)?;
        }
    }
    Ok(())
}

/// [`AddrSpace::leaves_in`] for the part of `[start, end)` the table at
/// `table_pa` (level `level`, mapping from `base`) covers.
fn leaves_subtree(
    enc: Enc,
    level: u32,
    table_pa: u64,
    base: u64,
    (start, end): (u64, u64),
    phys: &PhysMem,
    pages: &mut Vec<u64>,
) {
    let span = 1u64 << (12 + 9 * (level - 1));
    let first = start.max(base).saturating_sub(base) / span;
    let last = ((end.min(base + span * ENTRIES) - 1).saturating_sub(base) / span).min(ENTRIES - 1);
    for idx in first..=last {
        let e = AddrSpace::entry(phys, table_pa, idx);
        if e & P == 0 {
            continue;
        }
        let at = base + idx * span;
        if level == 1 {
            pages.push(at);
        } else {
            leaves_subtree(enc, level - 1, enc.addr(e), at, (start, end), phys, pages);
        }
    }
}

/// [`AddrSpace::unmap_range`] for the part of `[start, end)` the table at
/// `table_pa` (level `level`, mapping from `base`) covers. Returns whether
/// the table is empty now.
#[allow(clippy::too_many_arguments)]
fn unmap_subtree(
    enc: Enc,
    level: u32,
    table_pa: u64,
    base: u64,
    (start, end): (u64, u64),
    fa: &mut FrameAllocator,
    phys: &PhysMem,
    (frames, runners): (&mut Vec<u64>, &mut Runners),
) -> bool {
    let span = 1u64 << (12 + 9 * (level - 1));
    let first = start.max(base).saturating_sub(base) / span;
    let last = ((end.min(base + span * ENTRIES) - 1).saturating_sub(base) / span).min(ENTRIES - 1);
    let mut changed = false;
    for idx in first..=last {
        let e = AddrSpace::entry(phys, table_pa, idx);
        if e & P == 0 {
            continue;
        }
        let pa = enc.addr(e);
        if level == 1 {
            // (Once: the list is empty after.)
            runners.stop();
            frames.push(pa);
            phys.write_u64_atomic(table_pa + idx * 8, 0);
            changed = true;
        } else {
            let sub_base = base + idx * span;
            let out = (&mut *frames, &mut *runners);
            if unmap_subtree(enc, level - 1, pa, sub_base, (start, end), fa, phys, out) {
                phys.write_u64_atomic(table_pa + idx * 8, 0);
                fa.free(pa);
                changed = true;
            }
        }
    }
    changed && AddrSpace::table_is_empty(phys, table_pa)
}

/// [`AddrSpace::reencode`] for the table at `table_pa` (level `level`) and
/// everything below it.
fn reencode_subtree(from: Enc, to: Enc, level: u32, table_pa: u64, phys: &PhysMem) {
    for idx in 0..ENTRIES {
        let e = AddrSpace::entry(phys, table_pa, idx);
        if e & P == 0 {
            continue;
        }
        let pa = from.addr(e);
        let new = if level == 1 {
            let (prot, supervisor) = from.leaf_prot(e);
            to.leaf(pa, prot, supervisor)
        } else {
            reencode_subtree(from, to, level - 1, pa, phys);
            to.interior(pa)
        };
        phys.write_u64_atomic(table_pa + idx * 8, new);
    }
}

/// Clear the `RW` bit on every present leaf reachable from the table at
/// `table_pa` (level `level`), republishing each atomically. Used to make a
/// parent read-only after a CoW fork. Idempotent on already-read-only leaves.
fn clear_leaf_write(enc: Enc, level: u32, table_pa: u64, phys: &PhysMem) {
    for idx in 0..ENTRIES {
        let e = AddrSpace::entry(phys, table_pa, idx);
        if e & P == 0 {
            continue;
        }
        if level == 1 {
            if enc.writable(e) {
                phys.write_u64_atomic(table_pa + idx * 8, enc.read_only(e));
            }
        } else {
            clear_leaf_write(enc, level - 1, enc.addr(e), phys);
        }
    }
}

/// Recursively free every frame reachable from the table at `table_pa` (level
/// `level`), *excluding* `table_pa` itself (the caller frees that). At the leaf
/// level each present entry's data frame is `decref`ed; at interior levels each
/// child table is recursed into and then freed.
fn free_subtree(enc: Enc, level: u32, table_pa: u64, fa: &mut FrameAllocator, phys: &PhysMem) {
    for idx in 0..ENTRIES {
        let e = AddrSpace::entry(phys, table_pa, idx);
        if e & P == 0 {
            continue;
        }
        let child = enc.addr(e);
        if level == 1 {
            // Data frame: drop this address space's reference (CoW-shared frames
            // survive until their last owner frees them).
            fa.free(child);
        } else {
            free_subtree(enc, level - 1, child, fa, phys);
            fa.free(child);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: u64 = PAGE_SIZE;

    /// A small pool + allocator, sized in frames so counters stay cheap.
    fn pool(nframes: u64) -> (PhysMem, FrameAllocator) {
        let phys = PhysMem::new(nframes as usize * FRAME as usize);
        let fa = FrameAllocator::new(phys.nframes());
        (phys, fa)
    }

    /// Raw leaf PTE for `vaddr` (following present interiors), or 0 if any level
    /// is absent — for asserting the exact bits `map`/`protect` published.
    fn raw_leaf(space: &AddrSpace, phys: &PhysMem, vaddr: u64) -> u64 {
        match space.leaf_pte_pa(Enc::of(phys), phys, vaddr) {
            Some(pa) => phys.read_u64(pa),
            None => 0,
        }
    }

    /// [`pool`] with arm64 descriptors (and so an IPA window as its base).
    fn arm_pool(nframes: u64) -> (PhysMem, FrameAllocator) {
        let (phys, fa) = pool(nframes);
        phys.set_format(PtFormat::Aarch64);
        (phys, fa)
    }

    /// A vcpu "in the guest" on `space`, and how many times it was called
    /// out: its kick counts and leaves, as a vcpu's thread does.
    fn runner(space: &mut AddrSpace) -> Arc<std::sync::atomic::AtomicUsize> {
        let run = Arc::new(UnlockedRun::default());
        let kicks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (r, k) = (Arc::clone(&run), Arc::clone(&kicks));
        space.runners.enter(
            &run,
            Arc::new(move || {
                k.fetch_add(1, Ordering::SeqCst);
                r.left();
            }),
        );
        kicks
    }

    /// The other vcpus are called out of the guest before a mapping they
    /// may have cached is taken away or narrowed, and not for one that
    /// only appears or allows more.
    #[test]
    fn a_change_that_takes_a_mapping_away_calls_the_other_cpus_out_first() {
        let (phys, mut fa) = pool(64);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let f0 = fa.alloc(&phys).unwrap();
        let f1 = fa.alloc(&phys).unwrap();
        let out = |space: &mut AddrSpace, change: &mut dyn FnMut(&mut AddrSpace)| {
            let kicks = runner(space);
            change(space);
            kicks.load(Ordering::SeqCst)
        };
        // A page that appears: nothing to forget.
        let n = out(&mut space, &mut |s| {
            s.map(0x1000, f0, Prot::READ, false, &mut fa, &phys)
                .unwrap();
        });
        assert_eq!(n, 0, "a new mapping");
        // More allowed (read-only to writable): a fault finds it.
        let n = out(&mut space, &mut |s| {
            assert!(s.protect(0x1000, Prot::rw(), false, &phys));
        });
        assert_eq!(n, 0, "a wider protection");
        // The same again.
        let n = out(&mut space, &mut |s| {
            assert!(s.protect(0x1000, Prot::rw(), false, &phys));
        });
        assert_eq!(n, 0, "no change");
        // Less allowed, another frame, and gone: each calls them out.
        let n = out(&mut space, &mut |s| {
            assert!(s.protect(0x1000, Prot::READ, false, &phys));
        });
        assert_eq!(n, 1, "a narrower protection");
        let n = out(&mut space, &mut |s| {
            s.map(0x1000, f1, Prot::READ, false, &mut fa, &phys)
                .unwrap();
        });
        assert_eq!(n, 1, "another frame");
        let n = out(&mut space, &mut |s| {
            assert_eq!(s.unmap(0x1000, &mut fa, &phys), Some(f1));
        });
        assert_eq!(n, 1, "an unmap");
        // A range, once however many pages it has; nothing where none is mapped.
        for va in [0x4000, 0x5000, 0x6000] {
            let f = fa.alloc(&phys).unwrap();
            space.map(va, f, Prot::rw(), false, &mut fa, &phys).unwrap();
        }
        let n = out(&mut space, &mut |s| {
            assert_eq!(s.unmap_range(0x4000, 0x7000, &mut fa, &phys).len(), 3);
        });
        assert_eq!(n, 1, "a range");
        let n = out(&mut space, &mut |s| {
            assert_eq!(s.unmap_range(0x4000, 0x7000, &mut fa, &phys), [0u64; 0]);
        });
        assert_eq!(n, 0, "an empty range");
        // A fork makes the parent's pages read-only.
        let f = fa.alloc(&phys).unwrap();
        space
            .map(0x8000, f, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        let kicks = runner(&mut space);
        let child = space.fork_cow(&mut fa, &phys).unwrap();
        assert_eq!(kicks.load(Ordering::SeqCst), 1, "a fork");
        child.destroy(&mut fa, &phys);
        // One that already left isn't kicked.
        let run = Arc::new(UnlockedRun::default());
        let kicked = Arc::new(AtomicBool::new(false));
        let k = Arc::clone(&kicked);
        space
            .runners
            .enter(&run, Arc::new(move || k.store(true, Ordering::SeqCst)));
        run.left();
        assert!(!run.was_called_out());
        space.unmap(0x8000, &mut fa, &phys).unwrap();
        assert!(!kicked.load(Ordering::SeqCst), "it had left");
        space.destroy(&mut fa, &phys);
    }

    #[test]
    fn arm64_leaves_carry_the_hardware_bits() {
        let (phys, mut fa) = arm_pool(64);
        let base = phys.base();
        assert_ne!(base, 0, "an arm64 pool has an IPA window");
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let (rw, rx, sup) = (
            fa.alloc(&phys).unwrap(),
            fa.alloc(&phys).unwrap(),
            fa.alloc(&phys).unwrap(),
        );
        space
            .map(0x1000, rw, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        space
            .map(0x2000, rx, Prot::rx(), false, &mut fa, &phys)
            .unwrap();
        space
            .map(0x3000, sup, Prot::rx(), true, &mut fa, &phys)
            .unwrap();
        let none = fa.alloc(&phys).unwrap();
        space
            .map(0x4000, none, Prot::NONE, false, &mut fa, &phys)
            .unwrap();

        let e = raw_leaf(&space, &phys, 0x1000);
        assert_eq!(e & A_ADDR, base + rw, "output address is in the window");
        assert_eq!(e & 3, 3, "valid page");
        assert_ne!(e & A_AF, 0, "access flag set");
        assert_ne!(e & A_AP_EL0, 0, "EL0 may access");
        assert_eq!(e & A_AP_RO, 0, "writable");
        assert_ne!(e & A_UXN, 0, "not executable");
        assert_ne!(e & A_PXN, 0, "never executable by the kernel");

        let e = raw_leaf(&space, &phys, 0x2000);
        assert_ne!(e & A_AP_RO, 0, "read-only");
        assert_eq!(e & A_UXN, 0, "executable at EL0");
        assert_ne!(e & A_PXN, 0);

        let e = raw_leaf(&space, &phys, 0x3000);
        assert_eq!(e & A_AP_EL0, 0, "kernel only");
        assert_ne!(e & A_UXN, 0);
        assert_eq!(e & A_PXN, 0, "kernel-executable");

        let e = raw_leaf(&space, &phys, 0x4000);
        assert_eq!(e & A_AP_EL0, 0, "PROT_NONE: no EL0 access at all");
        assert_ne!(e & A_UXN, 0);

        let t = space.translate(0x1abc, &phys).unwrap();
        assert_eq!(
            (t.paddr, t.prot, t.supervisor),
            (rw | 0xabc, Prot::rw(), false)
        );
        let t = space.translate(0x2000, &phys).unwrap();
        assert_eq!((t.prot, t.supervisor), (Prot::rx(), false));
        let t = space.translate(0x3000, &phys).unwrap();
        assert_eq!((t.prot, t.supervisor), (Prot::rx(), true));

        // Interior entries point into the window too.
        let l0 = phys.read_u64(space.cr3());
        assert_eq!(l0 & 3, 3, "valid table");
        assert!((l0 & A_ADDR) >= base);
        space.destroy(&mut fa, &phys);
    }

    #[test]
    fn arm64_fork_cow_takes_write_away_on_both_sides() {
        let (phys, mut fa) = arm_pool(64);
        let mut parent = AddrSpace::new(&mut fa, &phys).unwrap();
        let f = fa.alloc(&phys).unwrap();
        parent
            .map(0x5000, f, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        let child = parent.fork_cow(&mut fa, &phys).unwrap();
        for space in [&parent, &child] {
            let t = space.translate(0x5000, &phys).unwrap();
            assert_eq!(t.paddr, f);
            assert_eq!(t.prot, Prot::READ, "shared read-only");
        }
        assert_eq!(fa.refcount(f), 2);
        child.destroy(&mut fa, &phys);
        parent.destroy(&mut fa, &phys);
    }

    #[test]
    fn reencode_keeps_every_mapping() {
        let (phys, mut fa) = pool(64);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let maps = [
            (0x1000u64, Prot::rw(), false),
            (0x2000, Prot::rx(), false),
            (0x40_0000_0000, Prot::READ, false),
            (0x7f_ffff_f000, Prot::rx(), true),
        ];
        let mut frames = Vec::new();
        for &(va, prot, sup) in &maps {
            let f = fa.alloc(&phys).unwrap();
            frames.push(f);
            space.map(va, f, prot, sup, &mut fa, &phys).unwrap();
        }
        let check = |space: &AddrSpace, phys: &PhysMem| {
            for (&(va, prot, sup), &f) in maps.iter().zip(&frames) {
                let t = space.translate(va, phys).unwrap();
                assert_eq!((t.paddr, t.prot, t.supervisor), (f, prot, sup), "{va:#x}");
            }
        };
        let x86 = Enc::of(&phys);
        phys.set_format(PtFormat::Aarch64);
        let arm = Enc::of(&phys);
        space.reencode(x86, arm, &phys);
        check(&space, &phys);
        assert_eq!(
            raw_leaf(&space, &phys, 0x1000) & A_ADDR,
            arm.base + frames[0]
        );
        phys.set_format(PtFormat::X86_64);
        space.reencode(arm, Enc::of(&phys), &phys);
        check(&space, &phys);
        assert_eq!(raw_leaf(&space, &phys, 0x1000) & ADDR_MASK, frames[0]);
        space.destroy(&mut fa, &phys);
    }

    #[test]
    fn map_then_translate_and_raw_bits() {
        let (phys, mut fa) = pool(32);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let frame = fa.alloc(&phys).unwrap();

        let vaddr = 0x1234_5000;
        assert_eq!(
            space
                .map(vaddr, frame, Prot::rw(), false, &mut fa, &phys)
                .unwrap(),
            None,
            "fresh slot clobbers nothing"
        );

        let t = space.translate(vaddr + 0x10, &phys).unwrap();
        assert_eq!(t.paddr, frame + 0x10, "frame | offset");
        assert_eq!(t.prot, Prot::rw());
        assert!(!t.supervisor);

        // Raw PTE bits: present, writable, user, and NX set (no EXEC).
        let e = raw_leaf(&space, &phys, vaddr);
        assert_eq!(e & ADDR_MASK, frame);
        assert_ne!(e & P, 0, "present");
        assert_ne!(e & RW, 0, "writable");
        assert_ne!(e & US, 0, "user");
        assert_ne!(e & NX, 0, "NX set for non-exec");

        space.destroy(&mut fa, &phys);
    }

    #[test]
    fn exec_mapping_has_no_nx() {
        let (phys, mut fa) = pool(16);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let frame = fa.alloc(&phys).unwrap();
        space
            .map(0x4000, frame, Prot::rx(), false, &mut fa, &phys)
            .unwrap();
        let e = raw_leaf(&space, &phys, 0x4000);
        assert_eq!(e & NX, 0, "executable leaf clears NX");
        assert_eq!(e & RW, 0, "read-exec is not writable");
        let t = space.translate(0x4000, &phys).unwrap();
        assert_eq!(t.prot, Prot::rx());
        space.destroy(&mut fa, &phys);
    }

    #[test]
    fn supervisor_mapping_clears_us() {
        let (phys, mut fa) = pool(16);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let frame = fa.alloc(&phys).unwrap();
        space
            .map(0x8000, frame, Prot::rw(), true, &mut fa, &phys)
            .unwrap();
        let e = raw_leaf(&space, &phys, 0x8000);
        assert_eq!(e & US, 0, "supervisor leaf has US clear");
        let t = space.translate(0x8000, &phys).unwrap();
        assert!(t.supervisor, "translate reports supervisor-only");
        space.destroy(&mut fa, &phys);
    }

    /// A user page that grants nothing keeps its frame behind a leaf the
    /// user can't use: a present user leaf is readable on x86 whatever its
    /// other bits, so a page touched and then made `PROT_NONE` could still
    /// be read. Any other protection is a user leaf again, and a fork's
    /// copy keeps it as it is.
    #[test]
    fn a_user_leaf_that_grants_nothing_is_kernel_only() {
        let (phys, mut fa) = pool(32);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let frame = fa.alloc(&phys).unwrap();
        space
            .map(0x8000, frame, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        assert!(space.protect(0x8000, Prot::NONE, false, &phys));
        let e = raw_leaf(&space, &phys, 0x8000);
        assert_ne!(e & P, 0, "the frame is kept");
        assert_eq!(e & (US | RW), 0, "and no user access to it");
        let t = space.translate(0x8000, &phys).unwrap();
        assert!(t.supervisor);
        assert_eq!(t.paddr, frame);
        let child = space.fork_cow(&mut fa, &phys).unwrap();
        assert_eq!(
            raw_leaf(&child, &phys, 0x8000) & US,
            0,
            "nor in a fork's copy"
        );
        for prot in [Prot::READ, Prot::rw(), Prot::rx(), Prot::WRITE, Prot::EXEC] {
            assert!(space.protect(0x8000, prot, false, &phys));
            assert_ne!(raw_leaf(&space, &phys, 0x8000) & US, 0, "{prot:?}");
        }
        child.destroy(&mut fa, &phys);
        space.destroy(&mut fa, &phys);
    }

    #[test]
    fn spanning_slots_allocates_the_right_interior_tables() {
        let (phys, mut fa) = pool(64);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let base = fa.alloc_count(); // 1: the PML4

        // Same PML4/PDPT/PD, different PT slot: +1 PT + data frame (2 allocs).
        let f0 = fa.alloc(&phys).unwrap();
        space.map(0, f0, Prot::rw(), false, &mut fa, &phys).unwrap();
        assert_eq!(fa.alloc_count() - base, 1 /*data*/ + 3 /*PDPT,PD,PT*/);

        // Different PD index (bit 21): new PT only (share PDPT+PD) + data frame.
        let after0 = fa.alloc_count();
        let f1 = fa.alloc(&phys).unwrap();
        let v1 = 1u64 << 21;
        space
            .map(v1, f1, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        assert_eq!(fa.alloc_count() - after0, 1 /*data*/ + 1 /*PT*/);

        // Different PDPT index (bit 30): new PD + PT + data frame.
        let after1 = fa.alloc_count();
        let f2 = fa.alloc(&phys).unwrap();
        let v2 = 1u64 << 30;
        space
            .map(v2, f2, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        assert_eq!(fa.alloc_count() - after1, 1 /*data*/ + 2 /*PD,PT*/);

        // Different PML4 index (bit 39): new PDPT + PD + PT + data frame.
        let after2 = fa.alloc_count();
        let f3 = fa.alloc(&phys).unwrap();
        let v3 = 1u64 << 39;
        space
            .map(v3, f3, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        assert_eq!(
            fa.alloc_count() - after2,
            1 /*data*/ + 3 /*PDPT,PD,PT*/
        );

        // Every mapping resolves to its own frame.
        assert_eq!(space.translate(0, &phys).unwrap().paddr, f0);
        assert_eq!(space.translate(v1, &phys).unwrap().paddr, f1);
        assert_eq!(space.translate(v2, &phys).unwrap().paddr, f2);
        assert_eq!(space.translate(v3, &phys).unwrap().paddr, f3);

        // `map` transferred each freshly-allocated data frame's single reference
        // to the page table (it does not incref), so `destroy` frees the four data
        // frames along with every interior table and the PML4 — nothing is left,
        // and the test must not free the data frames again.
        space.destroy(&mut fa, &phys);
        assert_eq!(fa.alloc_count(), 0, "no frames leaked");
    }

    #[test]
    fn map_overwrite_returns_old_frame() {
        let (phys, mut fa) = pool(16);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let a = fa.alloc(&phys).unwrap();
        let b = fa.alloc(&phys).unwrap();
        space
            .map(0x2000, a, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        let old = space
            .map(0x2000, b, Prot::rx(), false, &mut fa, &phys)
            .unwrap();
        assert_eq!(old, Some(a), "overwrite returns the clobbered frame");
        assert_eq!(space.translate(0x2000, &phys).unwrap().paddr, b);
        space.destroy(&mut fa, &phys);
    }

    #[test]
    fn misaligned_map_is_rejected() {
        let (phys, mut fa) = pool(8);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        assert_eq!(
            space.map(0x1001, 0x1000, Prot::rw(), false, &mut fa, &phys),
            Err(MapErr::Misaligned(0x1001))
        );
        assert_eq!(
            space.map(0x1000, 0x1001, Prot::rw(), false, &mut fa, &phys),
            Err(MapErr::Misaligned(0x1001))
        );
        space.destroy(&mut fa, &phys);
    }

    #[test]
    fn unmap_returns_frame_and_frees_empty_interior_tables() {
        let (phys, mut fa) = pool(16);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let baseline = fa.alloc_count(); // just the PML4
        let frame = fa.alloc(&phys).unwrap();
        space
            .map(0x9000, frame, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        // PML4 + PDPT + PD + PT + data.
        assert_eq!(fa.alloc_count(), baseline + 4);

        let got = space.unmap(0x9000, &mut fa, &phys);
        assert_eq!(got, Some(frame), "unmap returns the data frame");
        assert!(space.translate(0x9000, &phys).is_none(), "gone");
        // The now-empty PT/PD/PDPT were freed; only the PML4 (baseline) plus the
        // still-owned data frame remain — unmap doesn't decref the data frame.
        assert_eq!(
            fa.alloc_count(),
            baseline + 1,
            "empty interior tables reclaimed"
        );
        assert_eq!(fa.refcount(frame), 1, "caller still owns the data frame");

        assert_eq!(space.unmap(0x9000, &mut fa, &phys), None, "already gone");
        fa.free(frame);
        space.destroy(&mut fa, &phys);
        assert_eq!(fa.alloc_count(), 0);
    }

    #[test]
    fn unmap_range_takes_just_the_range_and_frees_emptied_tables() {
        let (phys, mut fa) = pool(64);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let baseline = fa.alloc_count();
        // Pages around a 2 MiB (PT) boundary, and one under another PML4 entry.
        let vas = [0x1f_e000, 0x1f_f000, 0x20_0000, 0x20_1000, 0x80_0000_0000];
        let frames: Vec<u64> = vas
            .iter()
            .map(|&va| {
                let f = fa.alloc(&phys).unwrap();
                space.map(va, f, Prot::rw(), false, &mut fa, &phys).unwrap();
                f
            })
            .collect();
        // [0x1f_f000, 0x20_1000): the second and third pages.
        let got = space.unmap_range(0x1f_f000, 0x20_1000, &mut fa, &phys);
        assert_eq!(got, vec![frames[1], frames[2]]);
        for (i, &va) in vas.iter().enumerate() {
            assert_eq!(
                space.translate(va, &phys).is_some(),
                ![1, 2].contains(&i),
                "{va:#x}"
            );
        }
        // The first 512 GiB: the first PML4 entry's whole subtree empties.
        let got = space.unmap_range(0, 0x80_0000_0000, &mut fa, &phys);
        assert_eq!(got, vec![frames[0], frames[3]]);
        assert!(space.translate(0x80_0000_0000, &phys).is_some());
        let got = space.unmap_range(0x80_0000_0000, 0x80_0000_1000, &mut fa, &phys);
        assert_eq!(got, vec![frames[4]]);
        for f in frames {
            fa.free(f);
        }
        assert_eq!(fa.alloc_count(), baseline, "every interior table freed");
        space.destroy(&mut fa, &phys);
        assert_eq!(fa.alloc_count(), 0);
    }

    #[test]
    fn unmap_keeps_shared_interior_tables() {
        let (phys, mut fa) = pool(16);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let f0 = fa.alloc(&phys).unwrap();
        let f1 = fa.alloc(&phys).unwrap();
        // Two leaves sharing the same PT (adjacent pages).
        space.map(0, f0, Prot::rw(), false, &mut fa, &phys).unwrap();
        space
            .map(FRAME, f1, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        let with_both = fa.alloc_count();

        // Unmapping one leaf must not free the still-shared PT/PD/PDPT. unmap
        // hands the frame back without decref'ing, so the live count is unchanged
        // by the unmap itself; the surviving mapping still resolves.
        assert_eq!(space.unmap(0, &mut fa, &phys), Some(f0));
        assert_eq!(fa.alloc_count(), with_both, "shared interior tables kept");
        assert_eq!(space.translate(FRAME, &phys).unwrap().paddr, f1);
        assert!(
            space.translate(0, &phys).is_none(),
            "the unmapped leaf is gone"
        );

        fa.free(f0); // caller decrefs the frame unmap handed back
        space.unmap(FRAME, &mut fa, &phys).unwrap();
        fa.free(f1);
        space.destroy(&mut fa, &phys);
        assert_eq!(fa.alloc_count(), 0);
    }

    #[test]
    fn protect_flips_rw_and_nx() {
        let (phys, mut fa) = pool(16);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        let frame = fa.alloc(&phys).unwrap();
        space
            .map(0x5000, frame, Prot::rw(), false, &mut fa, &phys)
            .unwrap();

        assert!(space.protect(0x5000, Prot::rx(), false, &phys));
        let e = raw_leaf(&space, &phys, 0x5000);
        assert_eq!(e & RW, 0, "write cleared");
        assert_eq!(e & NX, 0, "exec set (NX cleared)");
        assert_eq!(e & ADDR_MASK, frame, "same frame kept");
        let t = space.translate(0x5000, &phys).unwrap();
        assert_eq!(t.prot, Prot::rx());

        // Back to read-only data (NX set again, no write).
        assert!(space.protect(0x5000, Prot::READ, false, &phys));
        let e = raw_leaf(&space, &phys, 0x5000);
        assert_ne!(e & NX, 0);
        assert_eq!(e & RW, 0);

        assert!(!space.protect(0x6000, Prot::rw(), false, &phys), "unmapped");
        space.destroy(&mut fa, &phys);
    }

    #[test]
    fn not_present_walk_returns_none_at_each_level() {
        let (phys, mut fa) = pool(16);
        let mut space = AddrSpace::new(&mut fa, &phys).unwrap();
        // Nothing mapped at all: PML4 slot empty.
        assert!(space.translate(0, &phys).is_none());

        // Map one page, then probe addresses that diverge at each interior level
        // — each shares the levels above but hits an absent entry below.
        let frame = fa.alloc(&phys).unwrap();
        space
            .map(0, frame, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        assert!(
            space.translate(1u64 << 39, &phys).is_none(),
            "absent PML4 entry"
        );
        assert!(
            space.translate(1u64 << 30, &phys).is_none(),
            "absent PDPT entry"
        );
        assert!(
            space.translate(1u64 << 21, &phys).is_none(),
            "absent PD entry"
        );
        assert!(
            space.translate(1u64 << 12, &phys).is_none(),
            "absent PT entry"
        );
        assert!(
            space.translate(0, &phys).is_some(),
            "the mapped page still resolves"
        );

        space.unmap(0, &mut fa, &phys);
        fa.free(frame);
        space.destroy(&mut fa, &phys);
    }

    #[test]
    fn fork_cow_shares_frames_read_only_and_no_leaks() {
        let (phys, mut fa) = pool(64);
        // Full baseline: an empty allocator before any AddrSpace exists.
        let alloc_baseline = fa.alloc_count();
        assert_eq!(alloc_baseline, 0);

        let mut parent = AddrSpace::new(&mut fa, &phys).unwrap();
        // Two parent mappings in different PD slots (exercise interior copying).
        let d0 = fa.alloc(&phys).unwrap();
        let d1 = fa.alloc(&phys).unwrap();
        parent
            .map(0x1000, d0, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        parent
            .map(1u64 << 21, d1, Prot::rwx(), false, &mut fa, &phys)
            .unwrap();

        let before_fork = fa.alloc_count();
        let child = parent.fork_cow(&mut fa, &phys).unwrap();

        // Child interior tables: PML4 + PDPT + PD + 2×PT = 5 new frames; the two
        // data frames are shared (incref, not alloc), so alloc_count grew by 5.
        assert_eq!(
            fa.alloc_count() - before_fork,
            5,
            "only child interior tables allocated"
        );

        // Child translates every parent mapping to the SAME frames.
        assert_eq!(child.translate(0x1000, &phys).unwrap().paddr, d0);
        assert_eq!(child.translate(1u64 << 21, &phys).unwrap().paddr, d1);

        // Both sides are read-only on the shared frames; refcount == 2 each.
        for &v in &[0x1000u64, 1u64 << 21] {
            assert!(
                !parent
                    .translate(v, &phys)
                    .unwrap()
                    .prot
                    .contains(Prot::WRITE),
                "parent RO"
            );
            assert!(
                !child
                    .translate(v, &phys)
                    .unwrap()
                    .prot
                    .contains(Prot::WRITE),
                "child RO"
            );
        }
        // NX/US preserved: the rwx page stays executable on both sides.
        assert!(
            child
                .translate(1u64 << 21, &phys)
                .unwrap()
                .prot
                .contains(Prot::EXEC)
        );
        assert!(
            parent
                .translate(1u64 << 21, &phys)
                .unwrap()
                .prot
                .contains(Prot::EXEC)
        );
        assert_eq!(fa.refcount(d0), 2);
        assert_eq!(fa.refcount(d1), 2);

        // Destroy the child: shared frames drop to 1 (still mapped in parent),
        // the child's interior frames are freed.
        child.destroy(&mut fa, &phys);
        assert_eq!(fa.refcount(d0), 1, "still owned by parent");
        assert_eq!(fa.refcount(d1), 1);
        assert_eq!(fa.alloc_count(), before_fork, "child interior reclaimed");

        // Destroy the parent: everything returns to the pre-test baseline.
        parent.destroy(&mut fa, &phys);
        assert_eq!(fa.refcount(d0), 0, "no owner left");
        assert_eq!(fa.refcount(d1), 0);
        assert_eq!(
            fa.alloc_count(),
            alloc_baseline,
            "no frames leaked anywhere"
        );
    }

    #[test]
    fn fork_cow_out_of_frames_leaves_parent_untouched() {
        // Sized so the parent + its mappings fit, but the child's interior tables
        // cannot all be allocated — fork_cow must fail cleanly.
        let (phys, mut fa) = pool(8);
        let mut parent = AddrSpace::new(&mut fa, &phys).unwrap();
        let d0 = fa.alloc(&phys).unwrap();
        parent
            .map(0x1000, d0, Prot::rw(), false, &mut fa, &phys)
            .unwrap();
        // Drain the pool so fork_cow's first interior alloc (after the child PML4)
        // eventually fails.
        let mut drained = Vec::new();
        while let Some(f) = fa.alloc(&phys) {
            drained.push(f);
        }
        // Free just enough for the child PML4 but not the whole interior chain.
        fa.free(drained.pop().unwrap());

        let live_before = fa.alloc_count();
        let d0_rc_before = fa.refcount(d0);
        assert!(
            parent.fork_cow(&mut fa, &phys).is_none(),
            "exhausted -> None"
        );

        // Parent leaf is unchanged (still writable) and the shared-frame refcount
        // is back to its pre-fork value — no half-applied CoW.
        assert!(
            parent
                .translate(0x1000, &phys)
                .unwrap()
                .prot
                .contains(Prot::WRITE),
            "parent still writable"
        );
        assert_eq!(fa.refcount(d0), d0_rc_before, "increfs undone");
        assert_eq!(
            fa.alloc_count(),
            live_before,
            "no frames leaked by the failed fork"
        );

        for f in drained {
            fa.free(f);
        }
        // `d0`'s single reference was transferred to the parent's page table by
        // `map`; `destroy` releases it, so the test must not free it again.
        parent.destroy(&mut fa, &phys);
    }
}
