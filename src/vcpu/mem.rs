//! Guest memory: one process's virtual address space over the shared pool.
//!
//! Each process owns a four-level page table in the guest architecture's
//! descriptor format. KVM, HVF and rsemu use the same physical pool as
//! the kernel and loader. CPU writes to read-only pages, instruction
//! fetches from NX pages and writes to copy-on-write pages all fault
//! through the CPU's translation path.
//!
//! Copy-on-write: [`GuestMemory::fork`] shares every mapped frame read-only with
//! the child (via `AddrSpace::fork_cow`); the first write on either side
//! privatizes the frame ([`GuestMemory::cow_fault`], or transparently inside
//! `write`/`write_init`). Only touched pages ever consume a private frame.

/// Note a page-table edit that can leave a stale TLB entry (fields only, so
/// it works while a lock guard borrows another part of the memory).
macro_rules! mark_tlb_dirty {
    ($m:expr) => {{
        $m.tlb_dirty = true;
        $m.tlb_gen = $m.tlb_gen.wrapping_add(1);
    }};
}

use super::ctrl;
use super::filemap::{FileMap, FileVma, PageError, Region, SHRINK_EPOCH};
pub(crate) use super::pagetable::UnlockedRun;
use super::pagetable::{AddrSpace, Enc, PtFormat};
use super::pagevec::PageVec;
use super::phys::{FrameAllocator, PhysMem};
use super::region::HOST_PAGE;
#[cfg(any(unix, nixvm_linux))]
use std::os::fd::{BorrowedFd, OwnedFd};
use std::sync::{Arc, Mutex};

/// Guest page size advertised to the guest (`AT_PAGESZ`, `sysconf(_SC_PAGESIZE)`).
pub const PAGE_SIZE: u64 = 4096;

/// Where a process address space starts ([`GuestMemory::with_default_layout`]):
/// at 0, as on Linux, where nothing is mapped unless a task asks for it —
/// below `vm.mmap_min_addr` (64 KiB) only one with `CAP_SYS_RAWIO`, as
/// Wine and DOS emulators do for real-mode memory. Programs are loaded from
/// [`crate::loader::LOAD_FLOOR`] up.
pub const DEFAULT_GUEST_BASE: u64 = 0;

/// The virtual extent of a process address space
/// ([`GuestMemory::with_default_layout`]), decoupled from the physical RAM
/// pool. A JS engine (JSC/V8, i.e. Bun/Node) reserves tens of GiB of
/// `MAP_NORESERVE` virtual address space at startup but commits only a small
/// working set; if the virtual arena is too small a plain `mmap` fails with
/// `ENOMEM` and the engine traps. V8's caged heaps alone (Oilpan's, in Deno)
/// reserve 32-48 GiB at a time; 1 TiB fits them. The per-page metadata is
/// sparse (only touched 16 MiB chunks cost anything, plus ~2 MiB of chunk
/// tables), and the pool (physical RAM, demand-paged, lazily host-committed)
/// bounds the actual footprint. It ends at 1 TiB exactly: like Linux's
/// (`TASK_SIZE`, just under 2^47), the top of the address space is a power
/// of two, which programs probe for — Wine finds it by `mmap`ing at each
/// power of two down from 2^63 and takes twice the first that fits as the
/// end. It may change between releases; use
/// [`GuestMemory::with_default_layout`] rather than copying it.
pub const DEFAULT_GUEST_VSIZE: u64 = (1 << 40) - DEFAULT_GUEST_BASE;

/// Page size as a `usize`, for indexing metadata.
const PS: usize = PAGE_SIZE as usize;

/// `vm.max_map_count`'s default (what `/proc/sys/vm/max_map_count` reads):
/// the most mappings an address space may have, counted by what they
/// cost the host (file mappings, and the per-page tables' chunks).
pub const MAX_MAP_COUNT: usize = 65530;

/// Page protection bits (mirrors `PROT_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prot(pub u8);

impl Prot {
    pub const NONE: Prot = Prot(0);
    pub const READ: Prot = Prot(1);
    pub const WRITE: Prot = Prot(2);
    pub const EXEC: Prot = Prot(4);

    #[must_use]
    pub const fn rw() -> Prot {
        Prot(Self::READ.0 | Self::WRITE.0)
    }
    #[must_use]
    pub const fn rx() -> Prot {
        Prot(Self::READ.0 | Self::EXEC.0)
    }
    #[must_use]
    pub const fn rwx() -> Prot {
        Prot(Self::READ.0 | Self::WRITE.0 | Self::EXEC.0)
    }
    #[must_use]
    pub const fn contains(self, other: Prot) -> bool {
        self.0 & other.0 == other.0
    }
    /// This protection with `WRITE` removed — the leaf a copy-on-write-shared
    /// frame carries so the next store faults.
    #[must_use]
    const fn read_only(self) -> Prot {
        Prot(self.0 & !Self::WRITE.0)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum MemError {
    /// Address (range) lies outside `[base, base + size)`.
    OutOfBounds(u64),
    /// Address is within bounds but the page is not mapped.
    Unmapped(u64),
    /// The page is mapped but the access violates its protection.
    Protection { addr: u64, needed: Prot },
    /// Host-side allocation/mapping failure.
    Host(String),
    /// No frame could be had for the page at this address: the pool is
    /// exhausted, or the task's memory cgroup is at its `memory.max`.
    NoMemory(u64),
    /// The page maps a part of a file past its end: `SIGBUS` for the guest,
    /// `EFAULT` for a syscall.
    Bus(u64),
}

impl MemError {
    /// The guest address the fault is attributed to: for an access the
    /// pages refuse (`Unmapped`, `Protection`), its first byte on the
    /// offending page.
    #[must_use]
    pub fn fault_addr(&self) -> u64 {
        match self {
            MemError::OutOfBounds(a)
            | MemError::Unmapped(a)
            | MemError::Bus(a)
            | MemError::NoMemory(a) => *a,
            MemError::Protection { addr, .. } => *addr,
            MemError::Host(_) => 0,
        }
    }
}

/// The guest address space for one process. Not `Clone` — use [`GuestMemory::fork`].
/// A process's heap: where it starts, the current program break (`brk`), and
/// the highest address the break may reach.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Heap {
    pub start: u64,
    pub brk: u64,
    pub limit: u64,
}

impl Heap {
    /// A heap starting (empty) at `start`, growing up to `limit`.
    #[must_use]
    pub fn new(start: u64, limit: u64) -> Self {
        Self {
            start,
            brk: start,
            limit,
        }
    }
}

#[allow(clippy::struct_excessive_bools)] // independent per-space flags
pub struct GuestMemory {
    base: u64,
    size: u64,
    /// The shared physical-RAM pool (one KVM memslot). Cloned across `fork`/
    /// `exec` so every address space and the memslot see the same frames.
    phys: Arc<PhysMem>,
    /// The shared frame allocator, locked briefly for map/unmap/fork/CoW.
    fa: Arc<Mutex<FrameAllocator>>,
    /// The allocator's [`FrameAllocator::due`], readable without its lock.
    due: Arc<std::sync::atomic::AtomicU64>,
    /// This process's page tables (its `CR3`).
    space: AddrSpace,
    /// Per-page *intended* protection (what `map`/`protect` requested), meaningful
    /// only when `mapped[i]`. The page-table leaf may be more restrictive than
    /// this — a copy-on-write-shared writable page reads `Prot::rw()` here but is
    /// installed read-only until privatized — so this is the authority on "was
    /// this page meant to be writable?" that [`GuestMemory::cow_fault`] needs.
    prot: PageVec<Prot>,
    mapped: PageVec<bool>,
    /// How many entries of [`Self::mapped`] are set.
    mapped_count: usize,
    /// Per-page: loaded from a file (an ELF segment). `MADV_DONTNEED` preserves
    /// these; cleared when a page is re-`map`ped anonymously.
    file_backed: PageVec<bool>,
    /// Per-page `MAP_SHARED | MAP_ANONYMOUS` marker. These pages back a shared
    /// anonymous region: they are eagerly frame-backed at `mmap`, and across
    /// `fork` the child *aliases* the same frame writable (not copy-on-write),
    /// so parent and child see each other's stores — the standard shared-memory
    /// IPC primitive. `make_writable`/`leaf_prot` therefore never privatize them.
    shared_anon: PageVec<bool>,
    /// Pages with a `madvise` fork policy (almost always none):
    /// [`FORK_DONT`] (`MADV_DONTFORK` — absent from a fork child) or
    /// [`FORK_WIPE`] (`MADV_WIPEONFORK` — zero-filled in a fork child). A
    /// table like the others, so advice over a reservation costs its
    /// 16 MiB slots: an entry a page (as this was) made one `madvise` of a
    /// terabyte gigabytes of host memory.
    fork_policy: PageVec<u8>,
    /// Pages locked by `mlock`/`mlockall`, what `RLIMIT_MEMLOCK` charges. Not
    /// inherited by a fork child and dropped by `execve`, as on Linux.
    locks: super::pagelocks::PageLocks,
    /// Set whenever a *present* page-table leaf is cleared or changed from the
    /// host (unmap, protect, copy-on-write privatize). A KVM vcpu running this
    /// address space must flush its TLB before its next run, or a stale entry
    /// would keep serving the old (now-unmapped or reused) frame. Consumed by
    /// [`GuestMemory::take_tlb_dirty`]; irrelevant to the interpreter (no TLB).
    tlb_dirty: bool,
    /// Bumped with every such page-table edit ([`GuestMemory::tlb_generation`]):
    /// each vcpu of this address space — every thread's — flushes its TLB
    /// before running once this has moved since its last flush, not only the
    /// vcpu whose syscall made the edit.
    tlb_gen: u64,
    /// The program break and the window it may move in: the address space's,
    /// so a process's threads share it (as on Linux) and a fork copies it.
    pub heap: Heap,
    /// How many times this address space was handed a new program
    /// (`execve`): an SMP worker holding a thread from before checks it
    /// rather than run the old image's thread in the new image.
    pub exec_gen: u64,
    /// How many times a task of this address space killed its sibling
    /// threads (`exit_group`, a fatal signal): an SMP worker between two steps
    /// of one of those threads checks it before running the thread again, so a
    /// thread that was killed while its worker held no lock doesn't go back to
    /// user code in an address space its exit tore down.
    pub kill_gen: u64,
    /// How many times a thread asked that its process's others start their
    /// restartable sequences over (`membarrier`'s `PRIVATE_EXPEDITED_RSEQ`):
    /// each looks before it goes back to user code.
    pub rseq_gen: u64,
    /// Set whenever the host puts bytes into a page the guest may execute, or a
    /// frame behind an executable mapping changes (a copy-on-write copy): an
    /// arm64 hardware vcpu must invalidate its instruction cache before running
    /// this space again, since stores on the host's side don't reach the
    /// instruction fetch path by themselves. Code the guest writes itself is its
    /// own to synchronize, as on Linux. Consumed by
    /// [`GuestMemory::take_icache_dirty`]; x86-64 and the interpreters need none.
    icache_dirty: bool,
    /// How many times [`GuestMemory::code_generation`] found `icache_dirty`
    /// set or another core asking, and the core that asked last.
    code_gen: u64,
    code_core: u64,
    /// Physical address of this address space's private kernel-stack frame (the
    /// page mapped at [`ctrl::KSTACK_PAGE_VA`]): the shared TSS's kernel stack,
    /// which rsemu's x86 core pushes its exception frames onto. (A KVM vcpu
    /// runs on its host thread's own: [`ctrl::CPU_SLOTS`].) See
    /// [`GuestMemory::kstack_pa`].
    kstack_pa: u64,
    /// True once a second task shares this address space (`CLONE_VM`/`CLONE_THREAD`
    /// — a pthread). Its threads share one page-table tree; on KVM each
    /// still runs on a vcpu of its own, at once, with the space's lock
    /// released, and a thread that takes a mapping away calls the others
    /// out of the guest first ([`GuestMemory::enter_unlocked`]). (On the
    /// other backends they take turns under that lock.)
    /// (Each host thread has its own kernel stack for their `#PF` frames:
    /// [`ctrl::CPU_SLOTS`].) Sticky: stays set after a thread exits.
    shared: bool,
    /// The memory cgroup (allocator slot) frames this address space allocates
    /// are charged to: its tasks' cgroup's, set by the kernel as they run.
    memcg: u16,
    /// Fault-around state (see [`GuestMemory::demand_fault`]): the page the
    /// last demand fault backed last, the direction the faults are walking
    /// (+1 up, -1 down — a stack), and how many pages the next fault in that
    /// direction backs.
    fault_last: u64,
    fault_dir: i64,
    fault_window: u64,
    /// Which incarnation of an address space this is: a new value for every
    /// page-table tree (`new`, `fork`, `execve`), never reused, so a hardware
    /// backend can tag its translations by address space (arm64 ASIDs) without
    /// confusing a tree with an earlier one at the same root frame.
    space_id: u64,
    /// File mappings (`mmap` of a file, a memfd, `/dev/shm`; a named SysV
    /// attachment), by first page: where a page's frame comes from when
    /// it's first touched, and what `/proc/<pid>/maps` calls it. See
    /// [`super::filemap`].
    files: std::collections::BTreeMap<usize, FileVma>,
    /// The [`SHRINK_EPOCH`] this space last dropped lost file pages at.
    shrink_seen: u64,
    /// Whether a file whose stores are to be caught was ever mapped here
    /// ([`Self::watches`]).
    any_watched: bool,
    /// The most mappings this address space may have: [`MAX_MAP_COUNT`]
    /// (lowered by tests). See [`GuestMemory::room_for`].
    max_map_count: usize,
    /// The process's local descriptor table (`modify_ldt`), shared by its
    /// threads, copied by a fork and emptied by `execve`, as Linux's
    /// `mm->context.ldt`: the 8-byte descriptors, empty when it has none.
    /// Replaced whole on a change, so a vcpu can keep the one it loaded.
    ldt: Arc<[u64]>,
    /// The frames backing the LDT at [`ctrl::LDT_VA`] in this address space,
    /// for a hardware vcpu: one per page of descriptors.
    ldt_frames: Vec<u64>,
    /// The frame of the 64-bit vDSO image a restored process carried over
    /// from the nixvm that took its snapshot, when that differs from this
    /// one's: mapped at `AT_SYSINFO_EHDR` in place of the control block's
    /// (the process holds pointers into it), kept by `fork`, dropped by
    /// `execve`. 0: the current one.
    vdso_carried: u64,
    /// Where this process's 32-bit vDSO is mapped (0: it has none), whose
    /// `int $0x80` landing pad a fast 32-bit system call returns to.
    vdso32: u64,
    /// How the CPU the guest runs on enters the kernel from 32-bit code, so
    /// how the 32-bit vDSO's `__kernel_vsyscall` does (set by the kernel from
    /// its vcpu; kept by `fork` and `execve`).
    fast32: crate::vcpu::vdso32::FastEntry,
    /// The program is an i386 one (ELFCLASS32): it runs in compatibility
    /// mode, its stack tops out under 4 GiB and its mappings go below there,
    /// as for a Linux compat task (`TIF_ADDR32`). Kept by `fork`, cleared by
    /// `execve`.
    ia32: bool,
    /// The program is a 32-bit ARM one (an AArch32 task): its stack tops out
    /// under the `[vectors]` page at 0xffff0000, its mappings stay below
    /// `TASK_SIZE_32` (4 GiB less a page) and its words are 4 bytes, as for
    /// a Linux/arm64 compat task. Kept by `fork`, cleared by `execve`.
    arm32: bool,
    /// Where this ARM process's `[sigpage]` is mapped (0: it has none).
    sigpage: u64,
    /// The frame of the one user page this address space maps above its own
    /// extent ([`GuestMemory::map_high_page`]), or 0. Shared by `fork` (both
    /// sides read the one frame), dropped by `execve`.
    high_page: u64,
}

/// A run of mapped pages, as a snapshot records an address space
/// ([`GuestMemory::snapshot_runs`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotRun {
    pub start: u64,
    pub end: u64,
    pub prot: Prot,
    /// Loaded from a file (an ELF segment): `MADV_DONTNEED` keeps it.
    pub file_backed: bool,
}

/// An address space's memory policies ([`GuestMemory::snapshot_policies`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SnapshotPolicies {
    /// `madvise` fork policies: a range `[start, end)` and its
    /// [`FORK_DONT`] or [`FORK_WIPE`].
    pub fork: Vec<(u64, u64, u8)>,
    /// `mlock`ed ranges `[start, end)`.
    pub locked: Vec<(u64, u64)>,
    /// `mlockall(MCL_FUTURE)` is in force.
    pub lock_future: bool,
}

/// What [`GuestMemory::file_fault`] made of a fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileFault {
    /// Not a fault on a file mapping's missing page.
    NotFile,
    /// The page is mapped now: run the access again.
    Resolved,
    /// The page is past the end of the file: `SIGBUS`.
    Bus,
}

/// The next [`GuestMemory::space_id`].
static NEXT_SPACE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn new_space_id() -> u64 {
    NEXT_SPACE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// The most pages one demand fault backs: 64 KiB, Linux's `fault_around_bytes`.
const FAULT_AROUND_MAX: u64 = 16;

/// The window of a file mapping's pages one fault maps, of those the file
/// has: 128 KiB, a page source's run ([`super::filemap::SOURCE_RUN`]).
const FILE_FAULT_AROUND: u64 = super::filemap::SOURCE_RUN;

impl std::fmt::Debug for GuestMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuestMemory")
            .field("base", &self.base)
            .field("size", &self.size)
            .field("cr3", &self.space.cr3())
            .finish_non_exhaustive()
    }
}

/// [`GuestMemory::set_fork_policy`]: the page is not inherited by a fork child.
pub const FORK_DONT: u8 = 1;
/// [`GuestMemory::set_fork_policy`]: a fork child sees the page zero-filled.
pub const FORK_WIPE: u8 = 2;

/// Take the frame allocator `fa`, charging what's allocated to memory cgroup
/// `memcg` (an address space's: see [`GuestMemory::set_memcg`]).
fn lock_fa(fa: &Mutex<FrameAllocator>, memcg: u16) -> std::sync::MutexGuard<'_, FrameAllocator> {
    let mut fa = fa.lock().unwrap();
    fa.charge_to = memcg;
    fa
}

const fn round_up(v: u64, align: u64) -> u64 {
    v.div_ceil(align) * align
}

/// The page-aligned bounds of `[addr, addr + len)`. `OutOfBounds` for a range
/// that passes the top of the 64-bit address space (the wild address and
/// length of a guest's `mprotect` or `munmap`): no address space holds it.
fn page_span(addr: u64, len: u64) -> Result<(u64, u64), MemError> {
    let end = addr
        .checked_add(len)
        .and_then(|end| end.checked_next_multiple_of(PAGE_SIZE))
        .ok_or(MemError::OutOfBounds(addr))?;
    Ok((addr - addr % PAGE_SIZE, end))
}

/// Allocate a fresh private kernel-stack frame and map it into `space` at
/// [`ctrl::KSTACK_PAGE_VA`], releasing any frame the mapping replaced (a
/// CoW-shared kstack inherited from `fork_cow`). Returns the new frame's physical
/// address. Every address space gets its own so concurrent `#PF`s under SMP push
/// their exception frames onto distinct pages.
fn install_kstack(space: &mut AddrSpace, fa: &mut FrameAllocator, phys: &PhysMem) -> u64 {
    try_install_kstack(space, fa, phys).expect("kstack: frame pool exhausted")
}

fn try_install_kstack(
    space: &mut AddrSpace,
    fa: &mut FrameAllocator,
    phys: &PhysMem,
) -> Option<u64> {
    let frame = fa.alloc(phys)?;
    if let Some(old) = ctrl::map_kstack(space, fa, phys, frame) {
        fa.free(old);
    }
    Some(frame)
}

impl GuestMemory {
    /// Reserve a flat guest region `[base, base + size)` backed by a fresh shared
    /// pool. `base` must be page-aligned; `size` is rounded up to a whole host
    /// page. The pool is sized to hold the region's data pages plus the page
    /// tables and the shared control block, with slack — so `fork`ing and small
    /// churn never exhaust it. Mapped-but-unwritten pages read as zero.
    ///
    /// This is the *only* constructor that mints a pool; every other address
    /// space in a run comes from [`GuestMemory::fork`] (which shares this pool) or
    /// `GuestMemory::exec_reset` (which rebuilds within it).
    #[must_use]
    pub fn new(base: u64, size: u64) -> Self {
        // The tied form (virtual bound == physical pool), used by tests.
        Self::new_split(base, size, size)
    }

    /// A process address space laid out as [`crate::Sandbox`] lays out its
    /// own: from [`DEFAULT_GUEST_BASE`] over [`DEFAULT_GUEST_VSIZE`] of
    /// virtual space, backed by a pool of `phys_bytes` of guest RAM (rounded
    /// up to a page; capped by [`crate::limits::guest_memory_ceiling`]). Use
    /// this rather than a size of one's own: the extent is what this release
    /// of nixvm is tested with, on every backend.
    #[must_use]
    pub fn with_default_layout(phys_bytes: u64) -> Self {
        Self::new_split(
            DEFAULT_GUEST_BASE,
            DEFAULT_GUEST_VSIZE,
            phys_bytes.div_ceil(PAGE_SIZE) * PAGE_SIZE,
        )
    }

    /// Calibrate the guest's clock vDSO for `vcpu` (TSC to nanoseconds) and
    /// publish it in this address space's shared vvar page, so the guest
    /// reads the time without a syscall. Call once, after loading the first
    /// program and creating its vcpu, before running it. A no-op for a
    /// backend that can't calibrate (the interpreters): the guest then falls
    /// back to the `clock_gettime` syscall.
    pub fn calibrate_vdso(&self, vcpu: &dyn crate::vcpu::Vcpu) {
        self.calibrate_vdso_at(vcpu, 0);
    }

    /// [`Self::calibrate_vdso`] for a machine whose monotonic clock is the
    /// host's moved by `mono_offset_ns` (a restored one's).
    pub fn calibrate_vdso_at(&self, vcpu: &dyn crate::vcpu::Vcpu, mono_offset_ns: i64) {
        if let Some(c) = vcpu.vdso_calibration() {
            crate::vcpu::ctrl::write_vvar(
                &self.phys_arc(),
                c.mult,
                c.shift,
                c.base_tsc,
                c.base_mono_ns.wrapping_add_signed(mono_offset_ns),
                c.base_wall_ns,
            );
        }
    }

    /// Bring the vDSO's clocks up to the host's (`ctrl::resync_vvar`), for
    /// a machine whose monotonic clock is the host's moved by
    /// `mono_offset_ns`: as a task comes back from a call that waited, so
    /// its own clock agrees the wait was as long as the kernel timed it.
    /// Nothing on a backend with no vDSO clock (the interpreters).
    pub fn resync_vdso(&self, vcpu: &dyn crate::vcpu::Vcpu, mono_offset_ns: i64) {
        if let Some(c) = vcpu.vdso_calibration() {
            ctrl::resync_vvar(
                &self.phys,
                c.base_tsc,
                c.base_mono_ns.wrapping_add_signed(mono_offset_ns),
                c.base_wall_ns,
            );
        }
    }

    /// The 64-bit vDSO image this address space's processes see at
    /// `AT_SYSINFO_EHDR` (a carried-over one, or this nixvm's).
    #[must_use]
    pub fn vdso_image(&self) -> Vec<u8> {
        let pa = if self.vdso_carried != 0 {
            self.vdso_carried
        } else {
            ctrl::vdso_frame()
        };
        let mut page = vec![0u8; PAGE_SIZE as usize];
        self.phys.read(pa, &mut page);
        page
    }

    /// Give this address space the 64-bit vDSO `image` (one page, from a
    /// snapshot) in place of this nixvm's, if it differs: the restored
    /// processes hold pointers into it. `execve` brings back the current one.
    pub fn carry_vdso(&mut self, image: &[u8]) -> Result<(), MemError> {
        if image.len() != PAGE_SIZE as usize {
            return Err(MemError::Unmapped(ctrl::VDSO_VA));
        }
        if image == self.vdso_image().as_slice() {
            return Ok(());
        }
        let mut fa = lock_fa(&self.fa, self.memcg);
        let frame = if self.vdso_carried != 0 {
            self.vdso_carried
        } else {
            let f = fa
                .alloc(&self.phys)
                .ok_or(MemError::NoMemory(ctrl::VDSO_VA))?;
            match self
                .space
                .map(ctrl::VDSO_VA, f, Prot::rx(), false, &mut fa, &self.phys)
            {
                Ok(Some(old)) => fa.free(old), // the control block's: pinned
                Ok(None) => {}
                Err(_) => {
                    fa.free(f);
                    return Err(MemError::NoMemory(ctrl::VDSO_VA));
                }
            }
            f
        };
        self.phys.write(frame, image);
        self.vdso_carried = frame;
        drop(fa);
        mark_tlb_dirty!(self);
        self.icache_dirty = true;
        Ok(())
    }

    /// Move the vDSO's monotonic clock by `by_ns` (the machine's monotonic
    /// clock was moved by as much).
    pub fn shift_vdso_monotonic(&self, by_ns: i64) {
        crate::vcpu::ctrl::shift_vvar_monotonic(&self.phys, by_ns);
    }

    /// Reserve a guest address space whose *virtual* extent (`[base, base+vsize)`)
    /// is decoupled from the *physical* RAM pool (`phys_bytes`). A real MMU with
    /// demand paging needs this: a JS engine (JSC/V8) reserves tens of GiB of
    /// `MAP_NORESERVE` virtual address space up front but commits (touches) only a
    /// small working set, so the virtual bound must be large (else the mmap arena
    /// exhausts and a plain 128 MiB `mmap` fails with `ENOMEM`, which the engine
    /// treats as unreachable and traps) while the physical pool stays modest and
    /// is filled on first touch. `vsize` also sizes the per-page metadata vectors
    /// (~3 bytes/page — 48 MiB for a 64 GiB virtual space), so it is generous, not
    /// unbounded; the pool bounds the actual committed working set.
    #[must_use]
    pub fn new_split(base: u64, vsize: u64, phys_bytes: u64) -> Self {
        Self::new_growable(base, vsize, phys_bytes, phys_bytes)
    }

    /// The frames a pool holding `phys_bytes` of guest RAM has: the committed
    /// working set — one frame per *touched* page — plus interior page tables
    /// (a PT per 512 touched pages; the /16 allowance is generous headroom for
    /// sparse mappings and a fork's second tree), the control block, the null
    /// frame, and slack. This is bounded by physical RAM, NOT the (much
    /// larger) virtual extent — untouched `MAP_NORESERVE` reservations cost no
    /// frame.
    #[must_use]
    pub(crate) fn pool_frames(phys_bytes: u64) -> u64 {
        let phys_pages = phys_bytes.next_multiple_of(HOST_PAGE as u64) / PAGE_SIZE;
        phys_pages + phys_pages / 16 + ctrl::CTRL_FRAMES + 128
    }

    /// [`GuestMemory::new_split`] with room to grow: the pool is reserved for
    /// `max_phys_bytes` of guest RAM, of which `phys_bytes` is in use from the
    /// start; [`crate::resources::Resources::set_memory`] moves it anywhere up
    /// to the reservation while the guest runs. The reservation is host
    /// address space only (and KVM maps it whole, once): what isn't in use
    /// costs no host memory.
    #[must_use]
    pub fn new_growable(base: u64, vsize: u64, phys_bytes: u64, max_phys_bytes: u64) -> Self {
        Self::new_pool(base, vsize, phys_bytes, max_phys_bytes, PhysMem::new)
    }

    /// As [`Self::new_growable`], requesting transferable RAM for a managed
    /// VM. If the host cannot provide it, keep the regular private pool and
    /// let the updater fall back to a conventional snapshot.
    #[cfg(any(unix, nixvm_linux))]
    #[must_use]
    pub(crate) fn new_growable_shared(
        base: u64,
        vsize: u64,
        phys_bytes: u64,
        max_phys_bytes: u64,
    ) -> Self {
        Self::new_pool(base, vsize, phys_bytes, max_phys_bytes, PhysMem::new_shared)
    }

    fn new_pool(
        base: u64,
        vsize: u64,
        phys_bytes: u64,
        max_phys_bytes: u64,
        allocate: fn(usize) -> PhysMem,
    ) -> Self {
        assert_eq!(base % PAGE_SIZE, 0, "base must be page-aligned");
        let size = vsize.max(PAGE_SIZE).next_multiple_of(HOST_PAGE as u64);
        let ceiling = crate::limits::guest_memory_ceiling();
        let phys_bytes = phys_bytes.min(ceiling);
        let max_phys_bytes = max_phys_bytes.clamp(phys_bytes, ceiling.max(phys_bytes));

        let pool_frames = Self::pool_frames(max_phys_bytes);
        let phys = allocate((pool_frames * PAGE_SIZE) as usize);
        let fa = Self::pool_allocator(&phys, phys_bytes, max_phys_bytes);
        Self::bootstrap(base, size, phys, fa).expect("pool too small for initial page tables")
    }

    fn pool_allocator(phys: &PhysMem, phys_bytes: u64, max_phys_bytes: u64) -> FrameAllocator {
        let mut fa = FrameAllocator::new_partial(phys.nframes(), Self::pool_frames(phys_bytes));
        fa.ram = phys_bytes;
        fa.max_ram = max_phys_bytes;
        // Well inside the slack the pool was given above, so a guest still gets
        // all of the RAM it was promised.
        fa.set_reserve(64);
        fa
    }

    /// Stage a stopped donor's RAM for a same-host handoff. `frames` names
    /// each distinct live data frame once, by its byte offset in the pool.
    /// The donor keeps its own tables until [`Self::publish_shared`]. Dropping
    /// the staged pool instead leaves the donor's RAM completely unchanged.
    #[cfg(any(unix, nixvm_linux))]
    pub(crate) fn from_shared(
        base: u64,
        vsize: u64,
        phys_bytes: u64,
        max_phys_bytes: u64,
        fd: OwnedFd,
        frames: &[u64],
    ) -> Result<Self, String> {
        let size = vsize
            .checked_next_multiple_of(HOST_PAGE as u64)
            .filter(|&n| {
                n != 0
                    && base.is_multiple_of(PAGE_SIZE)
                    && base.checked_add(n).is_some_and(|end| end <= ctrl::CTRL_GPA)
                    && usize::try_from(n / PAGE_SIZE).is_ok()
            })
            .ok_or("invalid shared RAM virtual extent")?;
        // The free list uses u32 frame numbers. Check the requested size
        // before any rounding, then the full pool including slack.
        if phys_bytes == 0
            || phys_bytes > max_phys_bytes
            || max_phys_bytes > crate::limits::guest_memory_ceiling()
            || max_phys_bytes > u64::from(u32::MAX) * PAGE_SIZE
        {
            return Err("invalid shared RAM capacity".into());
        }
        let nframes =
            Self::pool_frames(max_phys_bytes).next_multiple_of(HOST_PAGE as u64 / PAGE_SIZE);
        if nframes > u64::from(u32::MAX) {
            return Err("shared RAM has too many frames".into());
        }
        let len = usize::try_from(nframes * PAGE_SIZE).map_err(|_| "shared RAM is too large")?;
        let phys = PhysMem::stage_shared(fd, len).map_err(|e| format!("staging RAM: {e}"))?;
        let mut fa = Self::pool_allocator(&phys, phys_bytes, max_phys_bytes);
        fa.reserve(ctrl::CTRL_PHYS_BASE, ctrl::CTRL_SIZE);
        let fa = fa.import_frames(frames)?;

        // Leave the pool ID in the reserved null guard. Control pages
        // (including partially written descriptor tables and per-CPU stacks)
        // and fresh page-table frames must not inherit any donor bytes.
        for pa in (ctrl::CTRL_PHYS_BASE..ctrl::CTRL_PHYS_BASE + ctrl::CTRL_SIZE).step_by(PS) {
            phys.zero_frame(pa);
        }
        Self::bootstrap(base, size, phys, fa)
            .ok_or_else(|| "insufficient RAM for the restored page tables".into())
    }

    /// The transferable RAM backing for duplication into a same-host
    /// handoff. Never resize the backing or modify it through this handle.
    #[cfg(any(unix, nixvm_linux))]
    #[must_use]
    pub(crate) fn shared_fd(&self) -> Option<BorrowedFd<'_>> {
        self.phys.shared_fd()
    }

    #[cfg(any(unix, nixvm_linux))]
    pub(crate) fn ram_id(&self) -> u128 {
        let mut id = [0; 16];
        self.phys.read(0, &mut id);
        u128::from_le_bytes(id)
    }

    /// Publish a staged restore once the donor has yielded the pool and
    /// before any guest CPU can access it. All spaces share one publication.
    #[cfg(any(unix, nixvm_linux))]
    pub(crate) fn publish_shared(&self) {
        lock_fa(&self.fa, self.memcg).finish_import();
        self.phys.publish_shared();
    }

    fn bootstrap(base: u64, size: u64, phys: PhysMem, mut fa: FrameAllocator) -> Option<Self> {
        let npages = (size / PAGE_SIZE) as usize;
        let phys = Arc::new(phys);
        ctrl::reserve_and_build(&mut fa, &phys);
        let mut space = AddrSpace::new(&mut fa, &phys)?;
        ctrl::map_into(&mut space, &mut fa, &phys);
        let kstack_pa = try_install_kstack(&mut space, &mut fa, &phys)?;
        if fa.take_exhausted() {
            return None;
        }

        Some(Self {
            base,
            size,
            phys,
            due: Arc::clone(&fa.due),
            fa: Arc::new(Mutex::new(fa)),
            space,
            prot: PageVec::new(npages, Prot::NONE),
            mapped: PageVec::new(npages, false),
            mapped_count: 0,
            file_backed: PageVec::new(npages, false),
            shared_anon: PageVec::new(npages, false),
            fork_policy: PageVec::new(npages, 0),
            locks: super::pagelocks::PageLocks::default(),
            tlb_dirty: false,
            tlb_gen: 0,
            heap: Heap::default(),
            exec_gen: 0,
            kill_gen: 0,
            rseq_gen: 0,
            icache_dirty: true,
            code_gen: 0,
            code_core: 0,
            kstack_pa,
            shared: false,
            memcg: 0,
            fault_last: 0,
            fault_dir: 1,
            fault_window: 1,
            space_id: new_space_id(),
            files: std::collections::BTreeMap::new(),
            shrink_seen: SHRINK_EPOCH.load(std::sync::atomic::Ordering::Acquire),
            any_watched: false,
            max_map_count: MAX_MAP_COUNT,
            ldt: Arc::from([]),
            ldt_frames: Vec::new(),
            vdso_carried: 0,
            vdso32: 0,
            fast32: crate::vcpu::vdso32::FastEntry::Int80,
            ia32: false,
            arm32: false,
            sigpage: 0,
            high_page: 0,
        })
    }

    /// Build this space's page tables for a guest of `arch` from now on (its
    /// descriptor format: what `arch`'s hardware MMU walks), converting those
    /// already built. A new [`GuestMemory`] starts in the x86-64 format; an
    /// aarch64 guest that is to run on hardware switches before it runs. All the
    /// address spaces of a pool share one format, so this must come before the
    /// pool has a second (before a `fork`).
    ///
    /// # Errors
    /// The format would change once the pool is shared with another space.
    pub fn set_guest_arch(&mut self, arch: crate::abi::Arch) -> Result<(), MemError> {
        let want = PtFormat::for_arch(arch);
        if self.phys.format() == want {
            return Ok(());
        }
        if Arc::strong_count(&self.phys) != 1 {
            return Err(MemError::Host(
                "a guest's page-table format is chosen before its memory is shared".into(),
            ));
        }
        let from = Enc::of(&self.phys);
        self.phys.set_format(want);
        self.space.reencode(from, Enc::of(&self.phys), &self.phys);
        ctrl::build_arm_kernel_tables(&self.phys);
        mark_tlb_dirty!(self);
        Ok(())
    }

    /// The local descriptor table (`modify_ldt`): its descriptors, in the
    /// CPU's 8-byte format; empty when the process has none.
    #[must_use]
    pub fn ldt(&self) -> &Arc<[u64]> {
        &self.ldt
    }

    /// Install a new local descriptor table (the whole of it), and back it
    /// at `ctrl::LDT_VA` for a hardware vcpu.
    pub fn set_ldt(&mut self, ldt: Arc<[u64]>) {
        let pages = (ldt.len() * 8).div_ceil(PAGE_SIZE as usize);
        if self.ldt_frames.len() < pages {
            let mut fa = lock_fa(&self.fa, self.memcg);
            while self.ldt_frames.len() < pages {
                let Some(frame) = fa.alloc(&self.phys) else {
                    break;
                };
                let va = ctrl::LDT_VA + self.ldt_frames.len() as u64 * PAGE_SIZE;
                let Ok(old) = self
                    .space
                    .map(va, frame, Prot::rw(), true, &mut fa, &self.phys)
                else {
                    fa.free(frame);
                    break;
                };
                if let Some(old) = old {
                    fa.free(old);
                }
                self.ldt_frames.push(frame);
            }
        }
        for (i, d) in ldt.iter().enumerate() {
            let page = i * 8 / PAGE_SIZE as usize;
            if let Some(&pa) = self.ldt_frames.get(page) {
                self.phys
                    .write(pa + (i * 8) as u64 % PAGE_SIZE, &d.to_le_bytes());
            }
        }
        self.ldt = ldt;
    }

    /// How many LDT descriptors the CPU can read at `ctrl::LDT_VA`.
    #[must_use]
    pub fn ldt_backed(&self) -> usize {
        self.ldt
            .len()
            .min(self.ldt_frames.len() * (PAGE_SIZE as usize / 8))
    }

    /// Where the 32-bit vDSO is mapped, if the process has one.
    #[must_use]
    pub fn vdso32(&self) -> Option<u64> {
        (self.vdso32 != 0).then_some(self.vdso32)
    }

    /// Record where the 32-bit vDSO is mapped.
    pub fn set_vdso32(&mut self, base: u64) {
        self.vdso32 = base;
    }

    /// Whether the program is an i386 one (see the field).
    #[must_use]
    pub fn ia32(&self) -> bool {
        self.ia32
    }

    /// Mark the program as an i386 one.
    pub fn set_ia32(&mut self, on: bool) {
        self.ia32 = on;
    }

    /// Whether the program is a 32-bit ARM one (see the field).
    #[must_use]
    pub fn arm32(&self) -> bool {
        self.arm32
    }

    /// Mark the program as a 32-bit ARM one.
    pub fn set_arm32(&mut self, on: bool) {
        self.arm32 = on;
    }

    /// Where the ARM `[sigpage]` is mapped, if the process has one.
    #[must_use]
    pub fn sigpage(&self) -> Option<u64> {
        (self.sigpage != 0).then_some(self.sigpage)
    }

    /// Record where the ARM `[sigpage]` is mapped.
    pub fn set_sigpage(&mut self, base: u64) {
        self.sigpage = base;
    }

    /// Map one read-only user page holding `bytes` at `va`, which is above
    /// this address space's own extent (and clear of the control block):
    /// where Darwin/x86-64 keeps its commpage, at the top of the 47-bit half.
    /// The guest can read it and nothing else: no `mmap`, `mprotect` or
    /// `munmap` reaches there. `fork` shares the frame; `execve` drops it.
    /// The kernel reads and updates it with [`Self::high_page_read`] and
    /// [`Self::high_page_write`].
    ///
    /// # Errors
    /// `OutOfBounds` for a `va` that isn't a page above the extent in the
    /// user half, or when a page is already there; `NoMemory` when the pool
    /// is full.
    pub fn map_high_page(&mut self, va: u64, bytes: &[u8]) -> Result<(), MemError> {
        let free = va.is_multiple_of(PAGE_SIZE)
            && va >= self.base + self.size
            && va < 1 << 47
            && !(ctrl::CTRL_GPA - PAGE_SIZE..ctrl::CTRL_GPA + (2 << 20)).contains(&va)
            && bytes.len() <= PS
            && self.high_page == 0;
        if !free {
            return Err(MemError::OutOfBounds(va));
        }
        let mut fa = lock_fa(&self.fa, self.memcg);
        let frame = fa.alloc(&self.phys).ok_or(MemError::NoMemory(va))?;
        if self
            .space
            .map(va, frame, Prot::READ, false, &mut fa, &self.phys)
            .is_err()
        {
            fa.free(frame);
            return Err(MemError::NoMemory(va));
        }
        drop(fa);
        self.phys.write(frame, bytes);
        self.high_page = frame;
        mark_tlb_dirty!(self);
        Ok(())
    }

    /// Whether this address space has a page from [`Self::map_high_page`].
    #[must_use]
    pub fn has_high_page(&self) -> bool {
        self.high_page != 0
    }

    /// Store `bytes` at `off` in the page [`Self::map_high_page`] mapped
    /// (nothing without one, or past its end). Every address space forked
    /// from this one reads the same frame.
    pub fn high_page_write(&self, off: usize, bytes: &[u8]) {
        if self.high_page != 0 && off + bytes.len() <= PS {
            self.phys.write(self.high_page + off as u64, bytes);
        }
    }

    /// Read `buf.len()` bytes at `off` of the page [`Self::map_high_page`]
    /// mapped; `false` (and `buf` untouched) without one, or past its end.
    #[must_use]
    pub fn high_page_read(&self, off: usize, buf: &mut [u8]) -> bool {
        if self.high_page == 0 || off + buf.len() > PS {
            return false;
        }
        self.phys.read(self.high_page + off as u64, buf);
        true
    }

    /// The top of the user address space the program has: where its stack
    /// starts. The end of the region, or just under 4 GiB for an i386
    /// program ([`crate::loader::IA32_STACK_TOP`]), or under the `[vectors]`
    /// page for a 32-bit ARM one ([`crate::loader::ARM_STACK_TOP`]).
    #[must_use]
    pub fn stack_top(&self) -> u64 {
        let top = self.base + self.size;
        if self.ia32 {
            top.min(crate::loader::IA32_STACK_TOP)
        } else if self.arm32 {
            top.min(crate::loader::ARM_STACK_TOP)
        } else {
            top
        }
    }

    /// `TASK_SIZE`: the end of the address space a mapping may reach. The
    /// stack top, but for a 32-bit ARM program, whose space goes on past
    /// its stack and the `[vectors]` page to 4 GiB less a page
    /// ([`crate::loader::ARM_TASK_SIZE`]).
    #[must_use]
    pub fn task_size(&self) -> u64 {
        if self.arm32 {
            (self.base + self.size).min(crate::loader::ARM_TASK_SIZE)
        } else {
            self.stack_top()
        }
    }

    /// How the 32-bit vDSO enters the kernel.
    #[must_use]
    pub fn fast32(&self) -> crate::vcpu::vdso32::FastEntry {
        self.fast32
    }

    /// Set how the 32-bit vDSO enters the kernel, for the CPU the guest
    /// runs on (from the next program loaded on).
    pub fn set_fast32(&mut self, entry: crate::vcpu::vdso32::FastEntry) {
        self.fast32 = entry;
    }

    /// Where a fast 32-bit system call (`sysenter`, or `syscall` from
    /// compatibility mode) returns: the vDSO's `int $0x80` landing pad,
    /// just past an `int $0x80`, as Linux's `do_fast_syscall_32` does. `None`
    /// without a 32-bit vDSO.
    #[must_use]
    pub fn vdso32_landing(&self) -> Option<u64> {
        self.vdso32()
            .map(|b| b + crate::vcpu::vdso32::INT80_LANDING_PAD)
    }

    /// The format of this space's page tables.
    #[must_use]
    pub fn page_table_format(&self) -> PtFormat {
        self.phys.format()
    }

    /// Charge frames this address space allocates from now on to memory cgroup
    /// `slot` (what it already has stays where it was charged, as on Linux).
    pub fn set_memcg(&mut self, slot: u16) {
        self.memcg = slot;
    }

    /// The memory cgroup whose `memory.max` refused this thread a frame since
    /// its last call, if one did.
    #[must_use]
    pub fn take_memcg_oom(&self) -> Option<u16> {
        self.fa.lock().unwrap().take_memcg_oom()
    }

    /// Whether the frame pool ran dry for an allocation of this thread's since
    /// its last call:
    /// none free and nothing to reclaim — the whole guest out of memory, as
    /// opposed to a memory cgroup at its `memory.max`.
    #[must_use]
    pub fn take_exhausted(&self) -> bool {
        self.fa.lock().unwrap().take_exhausted()
    }

    /// Whether the kernel wants this space's task back as soon as it can be
    /// had: a batch was charged past its memory cgroup's `memory.high`, a
    /// penalty to pay (the frame allocator's `due`). Lock-free, for an
    /// interpreter to poll.
    #[must_use]
    pub fn kernel_due(&self) -> bool {
        self.due.load(std::sync::atomic::Ordering::Relaxed) & (1 << (self.memcg % 64)) != 0
    }

    /// The frame allocator's `take_over_high`: frames charged to `slot` past
    /// `memory.high` and the overage, once a batch is due.
    #[must_use]
    pub fn take_memcg_over_high(&self, slot: u16) -> Option<(u64, u64)> {
        self.fa.lock().unwrap().take_over_high(slot)
    }

    /// The frame allocator every address space shares.
    #[must_use]
    pub fn allocator(&self) -> Arc<Mutex<FrameAllocator>> {
        Arc::clone(&self.fa)
    }

    /// Run `f` on the frame allocator every address space shares, for the
    /// kernel's memory cgroup bookkeeping.
    pub fn with_allocator<T>(&self, f: impl FnOnce(&mut FrameAllocator) -> T) -> T {
        f(&mut self.fa.lock().unwrap())
    }

    // ---- KVM/backend hooks (crate-internal) ------------------------------

    /// The `CR3` value (PML4 physical address) for this address space.
    #[must_use]
    #[cfg_attr(
        not(any(
            all(nixvm_linux, target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )),
        allow(dead_code)
    )] // hardware backends only
    pub(crate) fn cr3(&self) -> u64 {
        self.space.cr3()
    }

    /// Host pointer to physical address 0 of the shared pool — the single KVM
    /// memslot's `userspace_addr`.
    #[must_use]
    #[cfg_attr(
        not(any(
            all(nixvm_linux, target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )),
        allow(dead_code)
    )] // hardware backends only
    pub(crate) fn phys_ptr(&self) -> *mut u8 {
        self.phys.as_ptr()
    }

    /// Size of the shared pool in bytes — the memslot's `memory_size`.
    #[must_use]
    #[cfg_attr(
        not(any(
            all(nixvm_linux, target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )),
        allow(dead_code)
    )] // hardware backends only
    pub(crate) fn phys_len(&self) -> u64 {
        self.phys.len() as u64
    }

    /// A clone of the shared pool handle, so the KVM VM can read the control block
    /// out of it on the fault path without a `GuestMemory` borrow.
    #[must_use]
    pub(crate) fn phys_arc(&self) -> Arc<PhysMem> {
        Arc::clone(&self.phys)
    }

    /// The pool's [`PhysMem::device_gen`]: changes as device windows come and
    /// go, for a hardware backend to bring its memory slots up to date.
    #[must_use]
    #[cfg_attr(not(all(nixvm_linux, target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn device_gen(&self) -> u64 {
        self.phys.device_gen()
    }

    /// Physical address of this address space's private kernel-stack frame,
    /// where rsemu's x86 core reads back the exception frame it pushed (KVM
    /// vcpus use their host thread's CPU slot's stack instead: see
    /// [`ctrl::CPU_SLOTS`]). Changes on `fork`/`exec_reset`.
    #[must_use]
    pub(crate) fn kstack_pa(&self) -> u64 {
        self.kstack_pa
    }

    /// Whether a second task shares this address space (a `CLONE_VM` thread).
    #[must_use]
    pub(crate) fn is_shared(&self) -> bool {
        self.shared
    }

    /// Mark this address space as shared by more than one task (called when a
    /// `CLONE_VM`/`CLONE_THREAD` task is created against it). Sticky.
    pub(crate) fn mark_shared(&mut self) {
        self.shared = true;
    }

    /// A vcpu is about to run one of this space's threads with the space's
    /// lock released (a hardware backend's [`Vcpu::run_bare`](super::Vcpu::run_bare)):
    /// `kick` ends that run, and the vcpu's thread calls
    /// [`UnlockedRun::left`] once it is out of the guest. Until then
    /// whatever takes a mapping away from this space calls it out first
    /// ([`Self::stop_runners`]), so its TLB never outlives a mapping.
    pub(crate) fn enter_unlocked(&mut self, run: &Arc<UnlockedRun>, kick: super::Kick) {
        self.space.runners.enter(run, kick);
    }

    /// Bring every vcpu running this space's threads out of the guest, and
    /// wait until each is. None goes back in before the caller releases the
    /// space's lock. What a thread did before this returns has happened as
    /// far as the others can tell, and each sees memory as it is now: what
    /// `membarrier` asks, and what an `exit_group` needs of the threads it
    /// kills. (Changing a mapping does it by itself.)
    pub(crate) fn stop_runners(&mut self) {
        self.space.runners.stop();
    }

    /// Take and clear the "page tables changed" flag: whether a present leaf was
    /// unmapped, re-protected, or copy-on-write-privatized since the last check.
    /// The scheduler flushes the running KVM vcpu's TLB when this is set, so a
    /// stale entry never serves an unmapped or replaced frame.
    pub(crate) fn take_tlb_dirty(&mut self) -> bool {
        std::mem::take(&mut self.tlb_dirty)
    }

    /// How many TLB-staling page-table edits this address space has had. A
    /// vcpu that last flushed at another value holds entries that may be
    /// stale — one of a process's other threads unmapped, re-protected or
    /// replaced a page since — and must flush before it runs.
    #[must_use]
    pub fn tlb_generation(&self) -> u64 {
        self.tlb_gen
    }

    /// Take and clear the "code changed behind the guest's back" flag (see the
    /// field): whether the host wrote into a page the guest may execute since
    /// the last check.
    #[cfg_attr(
        not(all(target_os = "macos", target_arch = "aarch64")),
        allow(dead_code)
    )]
    pub(crate) fn take_icache_dirty(&mut self) -> bool {
        std::mem::take(&mut self.icache_dirty)
    }

    /// A number that moves whenever the code of this address space may have
    /// changed behind the back of `core` (a vcpu's own nonzero number) since
    /// it was last asked for: [`GuestMemory::take_icache_dirty`], counted,
    /// and another core having asked in between — a thread of the same
    /// process, which ran, and whose stores `core` did not see. For a
    /// backend whose vcpus each keep something made from guest code (rsemu's
    /// translating engines) and ask before every run. Takes the flag, so not
    /// for a backend that also asks the other way.
    pub(crate) fn code_generation(&mut self, core: u64) -> u64 {
        let dirty = std::mem::take(&mut self.icache_dirty);
        if dirty | (std::mem::replace(&mut self.code_core, core) != core) {
            self.code_gen += 1;
        }
        self.code_gen
    }

    /// Where physical address 0 of the pool appears to a hardware page-table
    /// walker (see [`PhysMem::base`]).
    #[must_use]
    #[cfg_attr(
        not(all(target_os = "macos", target_arch = "aarch64")),
        allow(dead_code)
    )]
    pub(crate) fn phys_base(&self) -> u64 {
        self.phys.base()
    }

    /// This page-table tree's incarnation (see the field).
    #[must_use]
    #[cfg_attr(
        not(all(target_os = "macos", target_arch = "aarch64")),
        allow(dead_code)
    )]
    pub(crate) fn space_id(&self) -> u64 {
        self.space_id
    }

    /// `TTBR1_EL1` for this (arm64) pool: its upper-half kernel tables.
    #[must_use]
    #[cfg_attr(
        not(all(target_os = "macos", target_arch = "aarch64")),
        allow(dead_code)
    )]
    pub(crate) fn arm_ttbr1(&self) -> u64 {
        ctrl::arm_ttbr1(&self.phys)
    }

    /// Whether any page of `[first, last]` may be executed.
    fn any_exec(&self, first: usize, last: usize) -> bool {
        self.prot
            .find(first, last + 1, |p| p.contains(Prot::EXEC))
            .is_some()
    }

    /// Send guests' clock reads through the kernel from now on, by leaving the vDSO
    /// with no calibration to use.
    pub fn disable_vdso_clocks(&self) {
        super::ctrl::write_vvar(&self.phys, 0, 0, 0, 0, 0);
    }

    /// Total size of this space's mappings, what `RLIMIT_AS` measures.
    #[must_use]
    pub fn mapped_bytes(&self) -> u64 {
        self.mapped_count as u64 * PAGE_SIZE
    }

    /// Bytes locked by `mlock`/`mlockall`, what `RLIMIT_MEMLOCK` measures.
    #[must_use]
    pub fn locked_bytes(&self) -> u64 {
        self.locks.pages() as u64 * PAGE_SIZE
    }

    /// The page range `[first, end)` covering `[addr, addr + len)`, if in bounds.
    fn lock_span(&self, addr: u64, len: u64) -> Option<(usize, usize)> {
        let start = addr - addr % PAGE_SIZE;
        let end = round_up(addr.checked_add(len)?, PAGE_SIZE);
        let (first, last) = self.page_range(start, (end - start) as usize).ok()?;
        Some((first, last + 1))
    }

    /// How many bytes of `[addr, addr + len)` aren't locked yet.
    #[must_use]
    pub fn unlocked_bytes_in(&self, addr: u64, len: u64) -> u64 {
        if len == 0 {
            return 0;
        }
        self.lock_span(addr, len).map_or(0, |(first, end)| {
            (end - first - self.locks.locked_within(first, end)) as u64 * PAGE_SIZE
        })
    }

    /// Lock (`mlock`) or unlock (`munlock`) the pages of `[addr, addr + len)`.
    pub fn set_locked(&mut self, addr: u64, len: u64, locked: bool) {
        if len == 0 {
            return;
        }
        if let Some((first, end)) = self.lock_span(addr, len) {
            if locked {
                self.locks.insert(first, end);
            } else {
                self.locks.remove(first, end);
            }
        }
    }

    /// `mlockall`: lock every page mapped now if `current`, and every one mapped
    /// from now on if `future`.
    pub fn lock_all(&mut self, current: bool, future: bool) {
        if current {
            // (A run at a time: what is mapped may be a terabyte.)
            for (s, e, _) in self.mapped.runs(0, self.mapped.len(), false) {
                self.locks.insert(s, e);
            }
        }
        self.locks.future = future;
    }

    /// `munlockall`: unlock everything and stop locking new mappings.
    pub fn unlock_all(&mut self) {
        self.locks.clear();
    }

    /// Whether `mlockall(MCL_FUTURE)` is in force.
    #[must_use]
    pub fn locks_future(&self) -> bool {
        self.locks.future
    }

    /// Number of live (allocated) frames in the shared pool — for leak checks.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn frames_in_use(&self) -> usize {
        lock_fa(&self.fa, self.memcg).alloc_count()
    }

    // ---- geometry --------------------------------------------------------

    #[must_use]
    pub fn base(&self) -> u64 {
        self.base
    }
    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Base guest address of page index `p`.
    fn page_base(&self, p: usize) -> u64 {
        self.base + (p as u64) * PAGE_SIZE
    }

    /// Page index for an in-bounds address.
    fn page_index(&self, addr: u64) -> Option<usize> {
        if addr < self.base || addr >= self.base + self.size {
            return None;
        }
        Some(((addr - self.base) / PAGE_SIZE) as usize)
    }

    /// Bounds-check `addr` (`OutOfBounds` otherwise).
    fn offset_ok(&self, addr: u64) -> Result<(), MemError> {
        if addr < self.base || addr >= self.base + self.size {
            return Err(MemError::OutOfBounds(addr));
        }
        Ok(())
    }

    /// Page indices `[first, last]` covering `[addr, addr + len)`.
    fn page_range(&self, addr: u64, len: usize) -> Result<(usize, usize), MemError> {
        if len == 0 {
            self.offset_ok(addr)?;
            let p = ((addr - self.base) / PAGE_SIZE) as usize;
            return Ok((p, p));
        }
        let end = addr
            .checked_add(len as u64 - 1)
            .ok_or(MemError::OutOfBounds(addr))?;
        self.offset_ok(addr)?;
        self.offset_ok(end)?;
        let first = ((addr - self.base) / PAGE_SIZE) as usize;
        let last = ((end - self.base) / PAGE_SIZE) as usize;
        Ok((first, last))
    }

    // ---- mapping ---------------------------------------------------------

    /// The effective leaf protection for page `p` pointing at `frame`: the
    /// intended protection, but read-only if the frame is copy-on-write-shared
    /// (so the next store faults and privatizes), or of a file whose first
    /// store is to be caught.
    fn leaf_prot(&self, p: usize, frame: u64, fa: &FrameAllocator) -> Prot {
        // A shared-anonymous page is deliberately aliased across address spaces:
        // it stays writable even at refcount > 1 (writes go to the shared frame,
        // not a private copy).
        let aside = if self.shared_anon[p] {
            self.watches(p).is_some()
        } else {
            self.prot[p].contains(Prot::WRITE) && fa.refcount(frame) > 1
        };
        if aside {
            self.prot[p].read_only()
        } else {
            self.prot[p]
        }
    }

    /// The file page `p` is a shared mapping of, if stores into it are to be
    /// caught ([`FileObj::watch_stores`]).
    ///
    /// [`FileObj::watch_stores`]: super::filemap::FileObj::watch_stores
    fn watches(&self, p: usize) -> Option<&super::filemap::FileObj> {
        if !self.any_watched {
            return None;
        }
        let (_, vma) = self.file_at(p)?;
        let obj = vma.map.obj.as_ref().filter(|_| vma.map.shared)?;
        obj.watched().then_some(obj.as_ref())
    }

    /// The first store into page `p` of a shared mapping, whose leaf was made
    /// writable for it: tell the file ([`Self::watches`]), and make the other
    /// leaves of its page table writable too, so that a mapping takes a fault
    /// for this once in 2 MiB, not once a page.
    fn store_caught(&mut self, p: usize) {
        let Some(obj) = self.watches(p) else {
            return;
        };
        obj.store_caught();
        let Some((start, vma)) = self.file_at(p) else {
            return;
        };
        let (table, prot) = (self.page_base(p) & !0x1f_ffff, self.prot[p]);
        let lo = table.max(self.page_base(start));
        let hi = (table + 0x20_0000).min(self.page_base(start + vma.pages));
        // Nothing to do beside a page that isn't there or was done before: a
        // file filled a page at a time doesn't go over its table each time.
        let waits = |va: u64| {
            let leaf = self.space.translate(va, &self.phys);
            (lo..hi).contains(&va) && leaf.is_some_and(|t| !t.prot.contains(Prot::WRITE))
        };
        let va = self.page_base(p);
        if !waits(va.wrapping_sub(PAGE_SIZE)) && !waits(va + PAGE_SIZE) {
            return;
        }
        for va in self.space.leaves_in(lo, hi, &self.phys) {
            let q = ((va - self.base) / PAGE_SIZE) as usize;
            if self.mapped[q] && self.prot[q] == prot {
                self.space.protect(va, prot, false, &self.phys);
            }
        }
        // (More is allowed than was: no translation has to go for it, but
        // the caller changed one, and says so.)
    }

    /// Whether a change to pages `[first, end)` keeps the address space
    /// within `vm.max_map_count` ([`Self::max_map_count`]), `new_files` the file
    /// mappings it adds; `MemError::NoMemory` (`ENOMEM`, as Linux answers a
    /// mapping, `mprotect`, `munmap` or `madvise` that would split one VMA
    /// too many) otherwise.
    ///
    /// There are no VMAs to count, so this bounds what mappings cost the
    /// host instead, and does so where Linux's count would: file mappings
    /// (each an entry in [`Self::files`]) are counted as VMAs, a change
    /// inside one splitting it in two; and the per-page tables may hold
    /// twice as many chunks of their own each, 4096 entries for every
    /// 16 MiB in which not every page is alike. Such a stretch holds an
    /// end of a mapping (or a change of protection or fork policy, which
    /// split a VMA too), and 65530 VMAs have twice as many ends, so no
    /// layout Linux allows is refused; one mapped page every 16 MiB, which
    /// cost the host 8 KiB of tables each with nothing to stop it, is,
    /// after as many as Linux would have allowed.
    fn room_for(&self, first: usize, end: usize, new_files: usize) -> Result<(), MemError> {
        let split = usize::from(
            self.file_at(first)
                .is_some_and(|(s, v)| s < first && s + v.pages > end),
        );
        let tables = [
            (self.mapped.own_chunks(), self.mapped.splits(first, end)),
            (self.prot.own_chunks(), self.prot.splits(first, end)),
            (
                self.fork_policy.own_chunks(),
                self.fork_policy.splits(first, end),
            ),
        ];
        // (Only what a change adds is refused: one that adds nothing, an
        // `munmap` of a whole mapping, always has room.)
        let max = self.max_map_count;
        let mut files = new_files + split;
        if files > 0 && self.files.len() + files > max {
            // What the change replaces whole goes.
            let gone = self
                .files
                .range(first..end)
                .take_while(|(s, v)| *s + v.pages <= end)
                .take(files)
                .count();
            files -= gone;
        }
        if (files > 0 && self.files.len() + files > max)
            || tables
                .iter()
                .any(|&(own, add)| add > 0 && own + add > 2 * max)
        {
            return Err(MemError::NoMemory(self.page_base(first)));
        }
        Ok(())
    }

    /// Map (or remap) the pages covering `[addr, addr + len)` with `prot`.
    ///
    /// Demand-paged: this records the mapping (and drops any old backing so a
    /// remap reads as zero) but allocates **no** frames — a page's frame is minted
    /// on first touch (a write, or a fault). This is what lets a runtime reserve
    /// huge regions cheaply (JSC/Bun reserve multi-hundred-MiB — and `MAP_NORESERVE`
    /// gigabyte — arenas up front and commit them sparsely); eager allocation would
    /// exhaust the frame pool on the first such reservation.
    pub fn map(&mut self, addr: u64, len: u64, prot: Prot) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        let (start, end) = page_span(addr, len)?;
        let (first, last) = self.page_range(start, (end - start) as usize)?;
        self.room_for(first, last + 1, 0)?;
        // (Dropped once the allocator is let go: a file's last reference
        // frees its frames.)
        let _gone = self.cut_files(first, last + 1);
        let mut fa = lock_fa(&self.fa, self.memcg);
        // Fresh mapping: drop any existing backing so the pages read as zero.
        // A vcpu may still hold the old leaves in its TLB (Wine decommits by
        // mapping PROT_NONE over committed memory), and the freed frames go
        // to the next fault anywhere. A range a whole walk at a time, so a
        // big mapping costs little more than a small one.
        let end = last + 1;
        let fresh = self.mapped.count(first, end, false);
        if fresh < end - first {
            let frames = self.space.unmap_range(
                self.page_base(first),
                self.page_base(last) + PAGE_SIZE,
                &mut fa,
                &self.phys,
            );
            for &frame in &frames {
                fa.free(frame);
            }
            if !frames.is_empty() {
                mark_tlb_dirty!(self);
            }
        }
        self.mapped_count += fresh;
        self.mapped.fill(first, end, true);
        self.prot.fill(first, end, prot);
        self.file_backed.fill(first, end, false);
        // A fresh mapping is private until tagged.
        self.shared_anon.fill(first, end, false);
        self.fork_policy.fill(first, end, 0);
        // A mapping replaced by a new one is no longer locked.
        self.locks.remove(first, last + 1);
        drop(fa);
        Ok(())
    }

    /// Give the mapped pages of `[addr, addr + len)` a fork policy
    /// ([`FORK_DONT`], [`FORK_WIPE`], or 0 to inherit normally) — the
    /// `MADV_DONTFORK`/`MADV_WIPEONFORK` (and `DOFORK`/`KEEPONFORK`) advice.
    /// `MemError::Unmapped` if any page in the range isn't mapped.
    pub fn set_fork_policy(&mut self, addr: u64, len: u64, policy: u8) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        let (start, end) = page_span(addr, len)?;
        let (first, last) = self.page_range(start, (end - start) as usize)?;
        if let Some(p) = self.mapped.find(first, last + 1, |m| !m) {
            return Err(MemError::Unmapped(self.page_base(p)));
        }
        self.room_for(first, last + 1, 0)?;
        self.fork_policy.fill(first, last + 1, policy);
        Ok(())
    }

    /// The first page of `[start, end)` (page-aligned) that isn't mapped,
    /// if one isn't: one outside the address space counts. A range is
    /// searched by what was mapped a page at a time in it, not by its
    /// length (a reservation is a terabyte).
    #[must_use]
    pub fn first_unmapped(&self, start: u64, end: u64) -> Option<u64> {
        if start >= end {
            return None;
        }
        if start < self.base || start >= self.base + self.size {
            return Some(start);
        }
        let first = ((start - self.base) / PAGE_SIZE) as usize;
        let last = (end.min(self.base + self.size) - self.base).div_ceil(PAGE_SIZE) as usize;
        match self.mapped.find(first, last, |m| !m) {
            Some(p) => Some(self.page_base(p)),
            None if end > self.base + self.size => Some(self.base + self.size),
            None => None,
        }
    }

    /// The first page of `[start, end)` (page-aligned) that is mapped, if
    /// one is, searched as [`Self::first_unmapped`] searches. Pages outside
    /// the address space are not.
    #[must_use]
    pub fn first_mapped(&self, start: u64, end: u64) -> Option<u64> {
        let (lo, hi) = (start.max(self.base), end.min(self.base + self.size));
        if lo >= hi {
            return None;
        }
        let first = ((lo - self.base) / PAGE_SIZE) as usize;
        let last = (hi - self.base).div_ceil(PAGE_SIZE) as usize;
        let p = self.mapped.find(first, last, |m| m)?;
        Some(self.page_base(p))
    }

    /// The first page of `[start, end)` (page-aligned) that is mapped with
    /// a protection `pred` holds for, searched as [`Self::first_unmapped`]
    /// searches. Pages outside the address space are passed over.
    #[must_use]
    pub fn first_prot(&self, start: u64, end: u64, pred: impl Fn(Prot) -> bool) -> Option<u64> {
        let (lo, hi) = (start.max(self.base), end.min(self.base + self.size));
        if lo >= hi {
            return None;
        }
        let first = ((lo - self.base) / PAGE_SIZE) as usize;
        let last = (hi - self.base).div_ceil(PAGE_SIZE) as usize;
        let mut p = first;
        // (A page of a mapping gone keeps no protection: `unmap` clears
        // it. One mapped is asked about its own.)
        while let Some(q) = self.prot.find(p, last, &pred) {
            if self.mapped[q] {
                return Some(self.page_base(q));
            }
            p = self.mapped.find(q, last, |m| m)?;
        }
        None
    }

    /// Which pages of the `out.len()` from `start` (page-aligned, in the
    /// address space) have a frame, a byte each as `mincore` reports them:
    /// one walk of the page tables for the lot.
    pub fn residency(&self, start: u64, out: &mut [u8]) {
        out.fill(0);
        let end = start + out.len() as u64 * PAGE_SIZE;
        for va in self.space.leaves_in(start, end, &self.phys) {
            out[((va - start) / PAGE_SIZE) as usize] = 1;
        }
    }

    /// Map a `MAP_SHARED | MAP_ANONYMOUS` region: like [`Self::map`], but tag the
    /// pages shared and **eagerly** back each with a frame. Eager backing is what
    /// makes cross-`fork` sharing work — a shared page must have a real frame at
    /// fork time so the child can alias it; a lazily-faulted page would mint a
    /// private frame per address space and defeat the sharing. Returns `ENOMEM`
    /// (as `Host`) if the pool can't back the whole region.
    pub fn map_shared_anon(&mut self, addr: u64, len: u64, prot: Prot) -> Result<(), MemError> {
        self.map(addr, len, prot)?;
        let (start, end) = page_span(addr, len)?;
        let (first, last) = self.page_range(start, (end - start) as usize)?;
        let mut fa = lock_fa(&self.fa, self.memcg);
        for p in first..=last {
            self.shared_anon[p] = true;
            let va = self.base + (p as u64) * PAGE_SIZE;
            if !Self::ensure_backed(&mut self.space, &self.phys, self.prot[p], &mut fa, va) {
                return Err(MemError::NoMemory(va));
            }
        }
        Ok(())
    }

    /// Allocate `n` zeroed frames from the shared pool for an owner that lives
    /// outside any one address space — a SysV shared-memory segment — each
    /// carrying one reference held by that owner (drop it with
    /// [`Self::release_frames`]). All-or-nothing: on exhaustion every frame
    /// taken so far is returned and `None` comes back.
    #[must_use]
    pub fn alloc_frames(&self, n: usize) -> Option<Vec<u64>> {
        let mut fa = lock_fa(&self.fa, self.memcg);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if let Some(f) = fa.alloc(&self.phys) {
                out.push(f);
            } else {
                for f in out {
                    fa.free(f);
                }
                return None;
            }
        }
        Some(out)
    }

    /// Drop the owner's reference to each of `frames` (see
    /// [`Self::alloc_frames`]); a frame still mapped somewhere lives on until
    /// its last mapping goes.
    pub fn release_frames(&self, frames: &[u64]) {
        let mut fa = lock_fa(&self.fa, self.memcg);
        for &f in frames {
            fa.free(f);
        }
    }

    /// How many owners hold `frame` right now — every mapping of it plus any
    /// outside owner (a SysV segment, the shared-file page cache). An outside
    /// owner seeing 1 knows no address space maps the frame any more.
    #[must_use]
    pub fn frame_refcount(&self, frame: u64) -> u32 {
        lock_fa(&self.fa, self.memcg).refcount(frame)
    }

    /// The frames behind `[addr, addr + len)` if *every* page there is a
    /// shared page with a frame installed (a `MAP_SHARED` region, a SysV
    /// segment): what `mremap` moves instead of copying, so the moved mapping
    /// still shares memory with the other mappers. `None` otherwise.
    #[must_use]
    pub fn shared_frames(&self, addr: u64, len: u64) -> Option<Vec<u64>> {
        let mut out = Vec::new();
        let mut p = addr;
        while p < addr.checked_add(len)? {
            out.push(self.shared_phys(p)? & !(PAGE_SIZE - 1));
            p += PAGE_SIZE;
        }
        Some(out)
    }

    /// The physical address behind `addr` if its page is a *shared* page — one
    /// aliased across address spaces (`MAP_SHARED`, a SysV segment) — else
    /// `None`. This is what a process-shared futex is keyed by: two processes
    /// waiting and waking on the same shared word see the same physical
    /// address even when it is mapped at different virtual addresses.
    #[must_use]
    pub fn shared_phys(&self, addr: u64) -> Option<u64> {
        let p = self.page_index(addr)?;
        if !self.mapped[p] || !self.shared_anon[p] {
            return None;
        }
        if let Some(t) = self.space.translate(addr, &self.phys) {
            return Some(t.paddr);
        }
        // A shared file mapping's page not touched here yet: the file's page.
        let (start, vma) = self.file_at(p)?;
        let obj = vma.map.obj.as_ref().filter(|_| vma.map.shared)?;
        let frame = obj
            .frame(vma.map.pgoff + (p - start) as u64, self.memcg)
            .ok()?;
        Some(frame + addr % PAGE_SIZE)
    }

    /// Map `frames` (one per page) at `addr` with `prot`, *sharing* them: each
    /// page takes its own reference on its frame, is tagged shared like a
    /// `MAP_SHARED | MAP_ANONYMOUS` page (writable at any refcount, aliased —
    /// not copied — across `fork`), and gives the reference back on
    /// `unmap`/`exec`/exit. This is how a SysV shared-memory segment
    /// (`shmat`) appears in several address spaces at once: every attachment
    /// points at the same physical frames. Any existing mapping in the range is
    /// replaced.
    pub fn map_frames(&mut self, addr: u64, frames: &[u64], prot: Prot) -> Result<(), MemError> {
        self.map_frames_as(addr, frames, prot, true)
    }

    /// Map the 64-bit vDSO's vvar frame — the clock calibration the host
    /// writes — as a read-only private page at `addr`, for the 32-bit vDSO
    /// to read: what Linux's `[vvar]` is. Private, like the image the
    /// loader maps, so that a store to it (after an `mprotect`, or a
    /// debugger's poke) copies the page instead of reaching the frame every
    /// process reads its clock from; and kept by `MADV_DONTNEED`.
    pub fn map_vvar(&mut self, addr: u64) -> Result<(), MemError> {
        self.map_frames_as(addr, &[ctrl::vvar_frame()], Prot::READ, false)?;
        self.mark_file_backed(addr, PAGE_SIZE);
        Ok(())
    }

    fn map_frames_as(
        &mut self,
        addr: u64,
        frames: &[u64],
        prot: Prot,
        shared: bool,
    ) -> Result<(), MemError> {
        if frames.is_empty() {
            return Ok(());
        }
        let len = frames.len() as u64 * PAGE_SIZE;
        let (first, last) = self.page_range(addr, len as usize)?;
        self.room_for(first, last + 1, 0)?;
        let _gone = self.cut_files(first, last + 1);
        let mut fa = lock_fa(&self.fa, self.memcg);
        for (i, p) in (first..=last).enumerate() {
            let va = self.page_base(p);
            if self.mapped[p]
                && let Some(old) = self.space.unmap(va, &mut fa, &self.phys)
            {
                fa.free(old);
                mark_tlb_dirty!(self);
            }
            let frame = frames[i];
            fa.incref(frame);
            match self.space.map(va, frame, prot, false, &mut fa, &self.phys) {
                Ok(Some(old)) => fa.free(old),
                Ok(None) => {}
                Err(_) => {
                    fa.free(frame);
                    return Err(MemError::NoMemory(va));
                }
            }
            self.mapped_count += usize::from(!self.mapped[p]);
            self.mapped[p] = true;
            self.prot[p] = prot;
            self.file_backed[p] = false;
            self.shared_anon[p] = shared;
        }
        drop(fa);
        self.icache_dirty |= prot.contains(Prot::EXEC);
        Ok(())
    }

    // ---- file mappings ----------------------------------------------------

    /// The file mapping covering page `p`, with the page its first page is.
    fn file_at(&self, p: usize) -> Option<(usize, &FileVma)> {
        if self.files.is_empty() {
            return None;
        }
        let (&start, vma) = self.files.range(..=p).next_back()?;
        (p < start + vma.pages).then_some((start, vma))
    }

    /// Take the file mappings' pages `[first, end)` out of them, splitting a
    /// mapping that reaches past either end. What was taken is returned, for
    /// the caller to drop once it holds no allocator lock (a file's last
    /// reference frees its frames).
    fn cut_files(&mut self, first: usize, end: usize) -> Vec<FileVma> {
        if self.files.is_empty() {
            return Vec::new();
        }
        let mut gone = Vec::new();
        let keys: Vec<usize> = self
            .files
            .range(..end)
            .rev()
            .take_while(|(s, v)| *s + v.pages > first)
            .map(|(s, _)| *s)
            .collect();
        for start in keys {
            let vma = self.files.remove(&start).expect("listed");
            let vend = start + vma.pages;
            if start < first {
                self.files.insert(start, vma.slice(0, first - start));
            }
            if vend > end {
                self.files.insert(end, vma.slice(end - start, vend - end));
            }
            gone.push(vma);
        }
        gone
    }

    /// Map `[addr, addr + len)` (page-aligned) as `map` describes, with
    /// `prot`: the file's pages come in as they're first touched (and those
    /// it has already are put in now), past the end of the file is `SIGBUS`,
    /// and a shared mapping's stores are the file's — seen by every other
    /// mapper, kept across `fork`. A private one is copy-on-write over the
    /// file's pages: until a page is written, it reads what the file holds.
    /// Whatever was mapped in the range is replaced.
    ///
    /// A shared mapping that may never be writable (`!map.maywrite`: a
    /// file opened read-only, a memfd sealed against writes) is refused
    /// a writable `prot` (`MemError::Protection`, nothing mapped): its
    /// stores would land in the file's pages every other mapper sees.
    pub fn map_file(
        &mut self,
        addr: u64,
        len: u64,
        prot: Prot,
        map: FileMap,
    ) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        if map.shared && !map.maywrite && prot.contains(Prot::WRITE) {
            return Err(MemError::Protection {
                addr,
                needed: Prot::WRITE,
            });
        }
        let (first, last) = self.page_range(addr, len as usize)?;
        self.room_for(first, last + 1, 1)?;
        self.map(addr, len, prot)?;
        self.shared_anon.fill(first, last + 1, map.shared);
        // (Keeps fault-around off the pages: they come from the file.)
        self.file_backed.fill(first, last + 1, !map.shared);
        let pages = last + 1 - first;
        let obj = map.obj.clone();
        if let Some(obj) = obj
            .as_ref()
            .filter(|_| map.shared && prot.contains(Prot::WRITE))
        {
            obj.note_stores();
        }
        self.any_watched |= map.shared && obj.as_ref().is_some_and(|o| o.watched());
        let pgoff = map.pgoff;
        self.files.insert(first, FileVma::new(pages, map));
        let Some(obj) = obj else {
            return Ok(());
        };
        if prot == Prot::NONE {
            return Ok(());
        }
        // The pages the file has already: put them in now rather than take a
        // fault for each.
        for (idx, _) in obj.pages_in(pgoff, pgoff + pages as u64) {
            let p = first + (idx - pgoff) as usize;
            let Ok(frame) = obj.get(idx, self.memcg) else {
                continue;
            };
            self.install_file_page(p, frame);
        }
        self.icache_dirty |= prot.contains(Prot::EXEC);
        Ok(())
    }

    /// Put `frame` (a reference the caller took for this mapping) at page `p`.
    fn install_file_page(&mut self, p: usize, frame: u64) -> bool {
        let va = self.page_base(p);
        let mut fa = lock_fa(&self.fa, self.memcg);
        let lp = self.leaf_prot(p, frame, &fa);
        let Ok(old) = self.space.map(va, frame, lp, false, &mut fa, &self.phys) else {
            fa.free(frame);
            return false;
        };
        if let Some(old) = old {
            fa.free(old);
            mark_tlb_dirty!(self);
        }
        true
    }

    /// Name `[addr, addr + len)` in `/proc/<pid>/maps` as `map` says, its
    /// frames being already in place (a SysV attachment, shared anonymous
    /// memory). `map.obj` should be `None`.
    pub fn name_range(&mut self, addr: u64, len: u64, map: FileMap) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        let (first, last) = self.page_range(addr, len as usize)?;
        self.room_for(first, last + 1, 1)?;
        let _gone = self.cut_files(first, last + 1);
        self.files
            .insert(first, FileVma::new(last + 1 - first, map));
        Ok(())
    }

    /// Resolve a fault at `addr` on a file mapping's page that isn't in the
    /// page tables: put the file's page there ([`FileFault::Resolved`]), or
    /// find it past the end of the file ([`FileFault::Bus`]).
    pub fn file_fault(&mut self, addr: u64) -> FileFault {
        let page = addr - addr % PAGE_SIZE;
        let Some(p) = self.page_index(page) else {
            return FileFault::NotFile;
        };
        if !self.mapped[p] || self.prot[p] == Prot::NONE {
            return FileFault::NotFile;
        }
        if self.space.translate(page, &self.phys).is_some() {
            return FileFault::NotFile;
        }
        match self.back_file_page(p) {
            Ok(true) => {
                self.file_fault_around(p);
                FileFault::Resolved
            }
            Ok(false) => FileFault::NotFile,
            Err(_) => FileFault::Bus,
        }
    }

    /// After a file page's fault: put in the pages around it that the file
    /// already has (the aligned [`FILE_FAULT_AROUND`] pages of the file it's
    /// in, within the mapping, the same page table and protection), as
    /// Linux's fault-around maps what's in the page cache — a code page the
    /// JIT wrote through its writable view, say, the first time its
    /// executable view runs it. The window is a page source's run: reading
    /// the page in brought all of them, and each one mapped now is a fault
    /// (a VM exit) the guest doesn't take.
    fn file_fault_around(&mut self, p: usize) {
        let Some((start, vma)) = self.file_at(p) else {
            return;
        };
        let Some(obj) = vma.map.obj.clone() else {
            return;
        };
        let (vma_pgoff, vma_pages) = (vma.map.pgoff, vma.pages as u64);
        let pgoff = vma_pgoff + (p - start) as u64;
        let window = pgoff - pgoff % FILE_FAULT_AROUND;
        let lo = window.max(vma_pgoff);
        let hi = (window + FILE_FAULT_AROUND).min(vma_pgoff + vma_pages);
        let table = self.page_base(p) & !0x1f_ffff;
        let prot = self.prot[p];
        for (idx, _) in obj.pages_in(lo, hi) {
            if idx == pgoff {
                continue;
            }
            let q = start + (idx - vma_pgoff) as usize;
            let va = self.page_base(q);
            if va & !0x1f_ffff != table
                || !self.mapped[q]
                || self.prot[q] != prot
                || self.space.translate(va, &self.phys).is_some()
            {
                continue;
            }
            let Ok(frame) = obj.get(idx, self.memcg) else {
                break;
            };
            self.install_file_page(q, frame);
        }
    }

    /// Give page `p` its file page if it's a file mapping's and has none:
    /// `Ok(true)` if it did, `Ok(false)` if there was nothing to do (or no
    /// frame to be had), `Bus` past the end of the file.
    fn back_file_page(&mut self, p: usize) -> Result<bool, MemError> {
        let Some((start, vma)) = self.file_at(p) else {
            return Ok(false);
        };
        let Some(obj) = vma.map.obj.clone() else {
            return Ok(false);
        };
        let idx = vma.map.pgoff + (p - start) as u64;
        let exec = self.prot[p].contains(Prot::EXEC);
        match obj.get(idx, self.memcg) {
            Ok(frame) => {
                let done = self.install_file_page(p, frame);
                self.icache_dirty |= exec;
                Ok(done)
            }
            Err(PageError::Beyond | PageError::Io) => Err(MemError::Bus(self.page_base(p))),
            Err(PageError::NoMemory) => Ok(false),
        }
    }

    /// [`Self::back_file_page`] for each of pages `[first, last]` not in the
    /// page tables: what a kernel copy into a file mapping needs first.
    fn back_file_pages(&mut self, first: usize, last: usize) -> Result<(), MemError> {
        if self.files.is_empty() {
            return Ok(());
        }
        for p in first..=last {
            if self.mapped[p]
                && self.file_at(p).is_some()
                && self
                    .space
                    .translate(self.page_base(p), &self.phys)
                    .is_none()
            {
                self.back_file_page(p)?;
            }
        }
        Ok(())
    }

    /// Drop the pages mapped files have lost since this space last looked
    /// (a file shrank under its mappings, or had a hole punched): touching
    /// one again finds the file as it is now — `SIGBUS` past its end, zeros
    /// in a hole. Cheap when nothing shrank. Called before the space runs.
    pub fn revalidate_files(&mut self) {
        let epoch = SHRINK_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        if epoch == self.shrink_seen {
            return;
        }
        let seen = std::mem::replace(&mut self.shrink_seen, epoch);
        self.rearm_files(seen);
        let mut lost = Vec::new();
        for (&start, vma) in &self.files {
            let Some(obj) = &vma.map.obj else { continue };
            if obj.shrunk_at() <= seen {
                continue;
            }
            // (Only a page with a leaf can be stale: the mapping may be of
            // a terabyte of a file that holds little.)
            let (lo, hi) = (self.page_base(start), self.page_base(start + vma.pages));
            for va in self.space.leaves_in(lo, hi, &self.phys) {
                let k = ((va - lo) / PAGE_SIZE) as usize;
                let Some(t) = self.space.translate(va, &self.phys) else {
                    continue;
                };
                let frame = t.paddr & !(PAGE_SIZE - 1);
                let stale = match obj.peek(vma.map.pgoff + k as u64, self.memcg) {
                    Err(_) => true,
                    // A shared page must be the file's own; a private one may
                    // be its own copy.
                    Ok(f) => vma.map.shared && f != Some(frame),
                };
                if stale {
                    lost.push(va);
                }
            }
        }
        if lost.is_empty() {
            return;
        }
        let mut fa = lock_fa(&self.fa, self.memcg);
        for va in lost {
            if let Some(frame) = self.space.unmap(va, &mut fa, &self.phys) {
                fa.free(frame);
            }
        }
        mark_tlb_dirty!(self);
    }

    /// Catch the next store into each file that wants it again since `seen`
    /// ([`FileObj::rearm`]).
    ///
    /// [`FileObj::rearm`]: super::filemap::FileObj::rearm
    fn rearm_files(&mut self, seen: u64) {
        if !self.any_watched {
            return;
        }
        let mut changed = false;
        for (&start, vma) in &self.files {
            let obj = vma.map.obj.as_ref().filter(|_| vma.map.shared);
            if obj.is_none_or(|o| o.armed_at() <= seen) {
                continue;
            }
            let (lo, hi) = (self.page_base(start), self.page_base(start + vma.pages));
            for va in self.space.leaves_in(lo, hi, &self.phys) {
                let prot = self.prot[((va - self.base) / PAGE_SIZE) as usize];
                if prot.contains(Prot::WRITE) {
                    changed |= self.space.protect(va, prot.read_only(), false, &self.phys);
                }
            }
        }
        if changed {
            mark_tlb_dirty!(self);
        }
    }

    /// The file mapping at `addr`: what it maps, and the file page `addr` is.
    #[must_use]
    pub fn file_map_at(&self, addr: u64) -> Option<(FileMap, u64)> {
        let p = self.page_index(addr)?;
        let (start, vma) = self.file_at(p)?;
        Some((vma.map.clone(), vma.map.pgoff + (p - start) as u64))
    }

    /// The parts of file mappings within `[start, end)` (page-aligned), in
    /// address order: where each starts and ends, what it maps, and the
    /// file page its first page is.
    #[must_use]
    pub fn file_maps_in(&self, start: u64, end: u64) -> Vec<(u64, u64, FileMap, u64)> {
        let (lo, hi) = (start.max(self.base), end.min(self.base + self.size));
        if lo >= hi {
            return Vec::new();
        }
        let first = ((lo - self.base) / PAGE_SIZE) as usize;
        let last = (hi - self.base).div_ceil(PAGE_SIZE) as usize;
        let mut out: Vec<_> = self
            .files
            .range(..last)
            .rev()
            .take_while(|(s, v)| *s + v.pages > first)
            .map(|(&s, v)| {
                let (a, b) = (s.max(first), (s + v.pages).min(last));
                (
                    self.page_base(a),
                    self.page_base(b),
                    v.map.clone(),
                    v.map.pgoff + (a - s) as u64,
                )
            })
            .collect();
        out.reverse();
        out
    }

    /// The pages of `[start, end)` (page-aligned) that have a frame, in
    /// order: one walk of the page tables.
    #[must_use]
    pub fn resident_pages(&self, start: u64, end: u64) -> Vec<u64> {
        let (lo, hi) = (start.max(self.base), end.min(self.base + self.size));
        if lo >= hi {
            return Vec::new();
        }
        self.space.leaves_in(lo, hi, &self.phys)
    }

    /// Whether a shared file mapping in `[addr, addr + len)` can never be made
    /// writable (`VM_MAYWRITE` clear: the file wasn't opened for writing, or
    /// is sealed against it), or the range takes in an ARM program's
    /// `[vectors]` page — `mprotect`'s `EACCES`.
    #[must_use]
    pub fn write_forbidden(&self, addr: u64, len: u64) -> bool {
        // An ARM program's `[vectors]` page is never writable.
        let vectors = crate::vcpu::kuser32::VECTORS_BASE;
        if self.arm32
            && addr < vectors + PAGE_SIZE
            && addr.saturating_add(len) > vectors
            && self.page_prot(vectors).is_some()
        {
            return true;
        }
        let (Some(first), Some(last)) = (
            self.page_index(addr),
            self.page_index(addr.saturating_add(len.max(1) - 1)),
        ) else {
            return false;
        };
        self.files
            .range(..=last)
            .rev()
            .take_while(|(s, v)| *s + v.pages > first)
            .any(|(_, v)| v.map.shared && !v.map.maywrite)
    }

    /// Whether `[start, end)` (page-aligned, non-empty) lies within one
    /// mapping: every page mapped alike (protection, sharing, backing),
    /// and in one file mapping or in none. What `mremap` asks of its old
    /// range, as Linux finds the old range in one VMA (`vma_lookup`, and
    /// `EFAULT` for an `old_len` past its end).
    #[must_use]
    pub fn one_mapping(&self, start: u64, end: u64) -> bool {
        let (Some(first), Some(last)) = (self.page_index(start), self.page_index(end - 1)) else {
            return false;
        };
        let end = last + 1;
        if !self.mapped[first] || self.run_end(first, end) != end {
            return false;
        }
        let mut vmas: Vec<_> = self
            .files
            .range(..end)
            .rev()
            .take_while(|(s, v)| *s + v.pages > first)
            .collect();
        vmas.reverse();
        let (Some(&(&s, _)), Some(&(&ls, lv))) = (vmas.first(), vmas.last()) else {
            return true;
        };
        // File mappings that carry one on (the same object, mapped alike,
        // each starting where the last ended at the file page after its
        // last) are one, as Linux merges them: an mremap that grew a
        // mapping records its new pages apart.
        s <= first
            && ls + lv.pages >= end
            && vmas.windows(2).all(|w| {
                let ((&a, va), (&b, vb)) = (w[0], w[1]);
                let (ma, mb) = (&va.map, &vb.map);
                b == a + va.pages
                    && mb.pgoff == ma.pgoff + va.pages as u64
                    && ma.shared == mb.shared
                    && ma.maywrite == mb.maywrite
                    && (ma.dev, ma.ino) == (mb.dev, mb.ino)
                    && match (&ma.obj, &mb.obj) {
                        (Some(x), Some(y)) => Arc::ptr_eq(x, y),
                        (None, None) => true,
                        _ => false,
                    }
            })
    }

    /// Whether `MADV_REMOVE` may punch the backing out of the mapped pages
    /// of `[start, end)` (page-aligned): every one in a shared mapping that
    /// may be written (`vma_is_shared_maywrite`, whatever its protection
    /// now). `Err(true)` where one is a file's that isn't (Linux's
    /// `EACCES`), `Err(false)` where one is private anonymous memory, which
    /// has no file to punch (`EINVAL`).
    pub fn may_remove(&self, start: u64, end: u64) -> Result<(), bool> {
        if self
            .file_maps_in(start, end)
            .iter()
            .any(|(_, _, map, _)| !(map.shared && map.maywrite))
        {
            return Err(true);
        }
        let (lo, hi) = (start.max(self.base), end.min(self.base + self.size));
        if lo >= hi {
            return Ok(());
        }
        let last = (hi - self.base).div_ceil(PAGE_SIZE) as usize;
        let mut p = ((lo - self.base) / PAGE_SIZE) as usize;
        while let Some(q) = self.mapped.find(p, last, |m| m) {
            if !self.shared_anon[q] {
                return Err(self.file_backed[q]);
            }
            p = self.run_end(q, last);
        }
        Ok(())
    }

    /// Every file mapping, as `(start, end, what it maps)`.
    #[must_use]
    pub fn file_maps(&self) -> Vec<(u64, u64, FileMap)> {
        self.files
            .iter()
            .map(|(&s, v)| {
                let start = self.page_base(s);
                (start, start + v.pages as u64 * PAGE_SIZE, v.map.clone())
            })
            .collect()
    }

    /// Move `[old, old + len)` to `[new, new + len)` (page-aligned, not
    /// overlapping) — `mremap`'s move: the pages keep their frames (a shared
    /// page keeps sharing, a private one moves without a copy), protection
    /// and file mappings. The old range is then unmapped, or with
    /// `dontunmap` stays mapped with nothing in it: a private anonymous page
    /// reads zero, a file mapping's page comes from the file again.
    pub fn move_range(
        &mut self,
        old: u64,
        new: u64,
        len: u64,
        dontunmap: bool,
    ) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        let (of, ol) = self.page_range(old, len as usize)?;
        let (nf, _) = self.page_range(new, len as usize)?;
        // What the old range holds: its runs of pages mapped alike, the
        // frames it has, and its file mappings. Runs and frames, not pages:
        // the range may be a reservation of a terabyte with little in it,
        // and an entry a page of it was gigabytes of host memory.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut p = of;
        while p <= ol {
            let q = self.run_end(p, ol + 1);
            runs.push((p, q));
            p = q;
        }
        let frames: Vec<(usize, u64)> = self
            .space
            .leaves_in(old, old + len, &self.phys)
            .into_iter()
            .filter_map(|va| {
                let p = ((va - self.base) / PAGE_SIZE) as usize;
                let t = self.space.translate(va, &self.phys)?;
                self.mapped[p].then_some((p - of, t.paddr & !(PAGE_SIZE - 1)))
            })
            .collect();
        let vmas: Vec<(usize, FileVma)> = self
            .files
            .range(..=ol)
            .rev()
            .take_while(|(s, v)| *s + v.pages > of)
            .map(|(&s, v)| {
                let lo = s.max(of);
                let hi = (s + v.pages).min(ol + 1);
                (lo - of, v.slice(lo - s, hi - lo))
            })
            .collect();
        // The new range: mapped, tagged and named like the old (and the old
        // one cut out of its mappings, unless it stays).
        if !dontunmap {
            self.room_for(of, ol + 1, 0)?;
        }
        self.room_for(nf, nf + (ol + 1 - of), vmas.len())?;
        self.map(new, len, Prot::NONE)?;
        for &(p, q) in &runs {
            let (a, b) = (nf + (p - of), nf + (q - of));
            if !self.mapped[p] {
                self.mapped_count -= self.mapped.count(a, b, true);
                self.mapped.fill(a, b, false);
                continue;
            }
            self.prot.fill(a, b, self.prot[p]);
            self.shared_anon.fill(a, b, self.shared_anon[p]);
            self.file_backed.fill(a, b, self.file_backed[p]);
        }
        for (off, vma) in &vmas {
            self.files.insert(nf + off, vma.clone());
        }
        {
            let mut fa = lock_fa(&self.fa, self.memcg);
            for &(k, frame) in &frames {
                let p = nf + k;
                fa.incref(frame);
                let lp = self.leaf_prot(p, frame, &fa);
                if self
                    .space
                    .map(self.page_base(p), frame, lp, false, &mut fa, &self.phys)
                    .is_err()
                {
                    fa.free(frame);
                    return Err(MemError::NoMemory(self.page_base(p)));
                }
            }
        }
        self.icache_dirty = true;
        if !dontunmap {
            return self.unmap(old, len);
        }
        // The old range stays, empty: its frames go, and the private copies'
        // leaves with them; it keeps its protection and file mappings.
        let mut fa = lock_fa(&self.fa, self.memcg);
        for frame in self.space.unmap_range(old, old + len, &mut fa, &self.phys) {
            fa.free(frame);
        }
        // Shared anonymous memory has no file to come back from: what
        // stays is fresh private memory (Linux's anonymous DONTUNMAP).
        let mut p = of;
        while p <= ol {
            if let Some((start, vma)) = self.file_at(p) {
                p = start + vma.pages;
                continue;
            }
            let next = self.files.range(p + 1..).next().map_or(ol + 1, |(&s, _)| s);
            let q = next.min(ol + 1);
            self.shared_anon.fill(p, q, false);
            self.file_backed.fill(p, q, false);
            p = q;
        }
        mark_tlb_dirty!(self);
        drop(fa);
        self.locks.remove(of, ol + 1);
        Ok(())
    }

    /// The `/proc/<pid>/maps` regions: runs of mapped pages with one
    /// protection, sharing and backing, in address order (the program break's
    /// region one of its own). Walks runs, a whole chunk of pages at a time
    /// where nothing changes in it, so a runtime's hundreds of gigabytes of
    /// reservations cost little.
    #[must_use]
    pub fn regions(&self) -> Vec<Region> {
        let mut out: Vec<Region> = Vec::new();
        let none: Arc<str> = Arc::from("");
        let n = self.mapped.len();
        let heap_edges = [
            self.page_index(round_up(self.heap.start, PAGE_SIZE)),
            self.page_index(round_up(self.heap.brk, PAGE_SIZE)),
        ];
        // Where page `p`'s run must stop regardless: a heap edge.
        let heap_edge = |p: usize| -> usize {
            heap_edges
                .into_iter()
                .flatten()
                .filter(|&e| e > p)
                .min()
                .unwrap_or(n)
        };
        let mut next = 0;
        // (From one mapped page to the next, over what isn't.)
        while let Some(p) = self.mapped.find(next, n, |m| m) {
            let (prot, sh) = (self.prot[p], self.shared_anon[p]);
            let vma = self.file_at(p);
            // A run stays within one file mapping (or the gap between two).
            let limit = match vma {
                Some((s, v)) => s + v.pages,
                None => self.files.range(p + 1..).next().map_or(n, |(&s, _)| s),
            }
            .min(heap_edge(p))
            .min(n);
            let q = self.run_end(p, limit);
            let (start, end) = (self.page_base(p), self.page_base(q));
            let (shared, offset, dev, ino, name) = match vma {
                Some((s, v)) => (
                    v.map.shared,
                    (v.map.pgoff + (p - s) as u64) * PAGE_SIZE,
                    v.map.dev,
                    v.map.ino,
                    Arc::clone(&v.map.name),
                ),
                None => (sh, 0, 0, 0, Arc::clone(&none)),
            };
            // Two file mappings of one file, one after the other, are one.
            let joins = out.last().is_some_and(|last| {
                last.end == start
                    && last.prot == prot
                    && last.shared == shared
                    && last.name == name
                    && last.dev == dev
                    && last.ino == ino
                    && !name.is_empty()
                    && last.offset + (last.end - last.start) == offset
            });
            if joins {
                out.last_mut().expect("checked").end = end;
            } else {
                out.push(Region {
                    start,
                    end,
                    prot,
                    shared,
                    offset,
                    dev,
                    ino,
                    name,
                });
            }
            next = q;
        }
        out
    }

    /// Where the run of pages mapped as page `p` is (its protection, its
    /// sharing, its file-backed marker) ends, at `limit` at the latest:
    /// found by what was written a page at a time in each table, so a
    /// reservation of a terabyte is one step.
    fn run_end(&self, p: usize, limit: usize) -> usize {
        let q = self.mapped.run_end(p, limit);
        let q = self.prot.run_end(p, q);
        let q = self.shared_anon.run_end(p, q);
        self.file_backed.run_end(p, q)
    }

    /// The address space as a snapshot records it (docs/snapshot.md): runs
    /// of mapped pages with one protection and file-backed marker, in address
    /// order — or what it holds that snapshots don't cover yet.
    pub fn snapshot_runs(&self) -> Result<Vec<SnapshotRun>, String> {
        // A mapping with no object is a System V segment's attachment: the
        // snapshot's System V state names its frames (and refuses any other).
        for vma in self.files.values() {
            if vma
                .map
                .obj
                .as_ref()
                .is_some_and(|o| o.device_pa().is_some())
            {
                return Err("a mapping of a device's memory".into());
            }
        }
        // A 32-bit program's state beside its runs: an i386 one's LDT,
        // vDSO32 and `[vvar]` (`ia32`, `vdso32`, `ldt`); a 32-bit ARM one's
        // `[vectors]` and `[sigpage]` are pages like any other, the snapshot
        // records `arm32` and where the sigpage is.
        let n = self.mapped.len();
        let mut out: Vec<SnapshotRun> = Vec::new();
        let mut next = 0;
        while let Some(p) = self.mapped.find(next, n, |m| m) {
            let q = self.run_end(p, n);
            // Shared pages are a file mapping's (whose object the snapshot
            // holds); any other is aliased frames it can't name.
            if self.shared_anon[p] {
                let mut at = p;
                while at < q {
                    match self.file_at(at) {
                        Some((start, vma)) => at = start + vma.pages,
                        None => return Err("shared memory outside a mapping of an object".into()),
                    }
                }
            }
            out.push(SnapshotRun {
                start: self.page_base(p),
                end: self.page_base(q),
                prot: self.prot[p],
                file_backed: self.file_backed[p],
            });
            next = q;
        }
        Ok(out)
    }

    /// The contents of the page at `va` (page-aligned) if it has a frame —
    /// whatever its protection, without touching it. A mapped page with no
    /// frame yet reads as zeros, so a snapshot leaves it out.
    #[must_use]
    pub fn resident_page(&self, va: u64) -> Option<Box<[u8; PS]>> {
        self.page_index(va)?;
        let t = self.space.translate(va, &self.phys)?;
        let mut page = Box::new([0u8; PS]);
        self.phys.read(t.paddr - t.paddr % PAGE_SIZE, &mut page[..]);
        Some(page)
    }

    /// Recreate a snapshot's run: map it with its protection (the pages are
    /// zero until [`Self::restore_page`] fills them) and its file-backed
    /// marker.
    pub fn restore_run(&mut self, run: &SnapshotRun) -> Result<(), MemError> {
        let len = run.end.saturating_sub(run.start);
        self.map(run.start, len, run.prot)?;
        if run.file_backed {
            self.mark_file_backed(run.start, len);
        }
        Ok(())
    }

    /// Fill mapped page `va` with a snapshot's contents, whatever its
    /// protection.
    pub fn restore_page(&mut self, va: u64, bytes: &[u8]) -> Result<(), MemError> {
        self.write_init(va, bytes)
    }

    /// The frame behind page `va` if its contents are this address space's
    /// own, as a snapshot saves them: a private page with a frame — not a
    /// shared mapping's page (its object's), nor a private file mapping's
    /// page still the file's (not written since). `None` otherwise.
    #[must_use]
    pub fn snapshot_private_frame(&self, va: u64) -> Option<u64> {
        let p = self.page_index(va)?;
        if !self.mapped[p] || self.shared_anon[p] {
            return None;
        }
        let frame = self.space.translate(va, &self.phys)?.paddr & !(PAGE_SIZE - 1);
        if let Some((start, vma)) = self.file_at(p)
            && let Some(obj) = &vma.map.obj
            && obj.held(vma.map.pgoff + (p - start) as u64) == Some(frame)
        {
            return None;
        }
        Some(frame)
    }

    /// The contents of frame `frame` of the pool.
    #[must_use]
    pub fn frame_page(&self, frame: u64) -> Box<[u8; PS]> {
        let mut page = Box::new([0u8; PS]);
        self.phys.read(frame, &mut page[..]);
        page
    }

    /// Write `data` (at most a page) at the start of physical frame
    /// `frame`, one the caller owns: a restored System V segment's.
    pub fn fill_frame(&self, frame: u64, data: &[u8]) {
        self.phys.write(frame, &data[..data.len().min(PS)]);
    }

    /// The address space's memory policies, as a snapshot keeps them.
    #[must_use]
    pub fn snapshot_policies(&self) -> SnapshotPolicies {
        let fork = self
            .fork_policy
            .runs(0, self.fork_policy.len(), 0)
            .into_iter()
            .map(|(s, e, v)| (self.page_base(s), self.page_base(e), v))
            .collect();
        let locked = self
            .locks
            .ranges()
            .map(|(s, e)| (self.page_base(s), self.page_base(e)))
            .collect();
        SnapshotPolicies {
            fork,
            locked,
            lock_future: self.locks.future,
        }
    }

    /// Install a reserved donor frame as the first mapping of a private
    /// page, consuming its initial reference. Any further copy-on-write
    /// mappings use [`Self::cow_protect`] and [`Self::restore_share`].
    #[cfg(any(unix, nixvm_linux))]
    pub(crate) fn restore_import(&mut self, va: u64, frame: u64) -> Result<(), MemError> {
        let p = self.page_index(va).ok_or(MemError::OutOfBounds(va))?;
        if !self.mapped[p] || self.shared_anon[p] {
            return Err(MemError::Unmapped(va));
        }
        // map_file can eagerly install a file object's clean leaf. The
        // donor's private copy must replace that leaf, but never another
        // private page already restored at this address.
        if !va.is_multiple_of(PAGE_SIZE) || self.snapshot_private_frame(va).is_some() {
            return Err(MemError::Host(format!(
                "invalid RAM import address {va:#x}"
            )));
        }
        let mut fa = lock_fa(&self.fa, self.memcg);
        if !fa.is_import(frame) {
            return Err(MemError::Host(format!("unreserved RAM frame {frame:#x}")));
        }
        if let Some(old) = self
            .space
            .map(va, frame, self.prot[p], false, &mut fa, &self.phys)
            .map_err(|_| MemError::NoMemory(va))?
        {
            fa.free(old);
            mark_tlb_dirty!(self);
        }
        fa.consume_import(frame);
        self.icache_dirty |= self.prot[p].contains(Prot::EXEC);
        Ok(())
    }

    /// Put `frame` (another page's, restored already) at private page `va`,
    /// shared copy-on-write as a fork leaves it: a restored snapshot's
    /// page whose contents another page has. The other page must be made
    /// copy-on-write too ([`Self::cow_protect`]).
    pub fn restore_share(&mut self, va: u64, frame: u64) -> Result<(), MemError> {
        let p = self.page_index(va).ok_or(MemError::OutOfBounds(va))?;
        if !self.mapped[p] || self.shared_anon[p] {
            return Err(MemError::Unmapped(va));
        }
        let mut fa = lock_fa(&self.fa, self.memcg);
        fa.incref(frame);
        let leaf = self.prot[p].read_only();
        match self.space.map(va, frame, leaf, false, &mut fa, &self.phys) {
            Ok(Some(old)) => {
                fa.free(old);
                mark_tlb_dirty!(self);
            }
            Ok(None) => {}
            Err(_) => {
                fa.free(frame);
                return Err(MemError::NoMemory(va));
            }
        }
        drop(fa);
        self.icache_dirty |= self.prot[p].contains(Prot::EXEC);
        Ok(())
    }

    /// The frame behind private page `va`, made copy-on-write (its leaf
    /// read-only) for [`Self::restore_share`] to share it.
    pub fn cow_protect(&mut self, va: u64) -> Option<u64> {
        let p = self.page_index(va)?;
        if !self.mapped[p] || self.shared_anon[p] {
            return None;
        }
        let t = self.space.translate(va, &self.phys)?;
        if t.prot.contains(Prot::WRITE)
            && self
                .space
                .protect(va, self.prot[p].read_only(), false, &self.phys)
        {
            mark_tlb_dirty!(self);
        }
        Some(t.paddr & !(PAGE_SIZE - 1))
    }

    /// Ensure the page at `va` has a backing frame installed (demand paging): a
    /// no-op if already backed, otherwise a fresh zeroed frame with `prot`. Returns
    /// `false` only on pool exhaustion. Associated fn over the disjoint
    /// `space`/`phys` fields so the caller can hold the `fa` guard at once.
    fn ensure_backed(
        space: &mut AddrSpace,
        phys: &PhysMem,
        prot: Prot,
        fa: &mut FrameAllocator,
        va: u64,
    ) -> bool {
        if space.translate(va, phys).is_some() {
            return true;
        }
        let Some(frame) = fa.alloc(phys) else {
            return false;
        };
        if space.map(va, frame, prot, false, fa, phys).is_ok() {
            true
        } else {
            fa.free(frame);
            false
        }
    }

    /// Back a demand-paged page on a fault (the hardware `#PF` / translation
    /// fault path). Returns `true` if `addr` was a mapped-but-unbacked page and
    /// is now backed, so the faulting access retries and succeeds; `false` if
    /// the fault is something else (unmapped, or an already-backed page — e.g. a
    /// copy-on-write or protection fault the caller must handle).
    ///
    /// Fault-around: a guest touching fresh memory in order (a `memset`, a
    /// growing heap or stack) would take one exit per page, and on hardware the
    /// exit, not the work, is the cost. So when faults walk the space page after
    /// page, each backs a growing run of the pages ahead of it (up to
    /// 16, `FAULT_AROUND_MAX`) — pages already mapped there, unbacked, private
    /// anonymous with the same protection, within the same page table — taken
    /// only from frames nobody needs (the allocator's `alloc_spare`: never
    /// past a memory cgroup's `high` or `max`, never by reclaiming). A fault
    /// anywhere else starts over at one page, so sparse touches of a huge
    /// reservation still cost one frame each.
    pub fn demand_fault(&mut self, addr: u64) -> bool {
        self.demand_fault_for(addr, true)
    }

    /// A CPU reading a private anonymous hole needs a present PTE even
    /// when the backing bytes are all zero. Share a read-only zero frame
    /// until the first write, including after a sparse snapshot restore.
    pub(crate) fn demand_fault_for(&mut self, addr: u64, write: bool) -> bool {
        let page = addr - addr % PAGE_SIZE;
        let Some(p) = self.page_index(page) else {
            return false;
        };
        if !self.mapped[p] || self.space.translate(page, &self.phys).is_some() {
            return false;
        }
        // A file mapping's page comes from the file (`file_fault`).
        if self.file_at(p).is_some_and(|(_, v)| v.map.obj.is_some()) {
            return false;
        }
        // A PROT_NONE page grants no access — never install a backing frame for
        // it. Returning `false` lets the read/write fault propagate as SIGSEGV
        // (guard pages, redzones, poisoned regions), matching the interpreter,
        // which enforces this in software via `check()`. Backing it would leave a
        // present, readable KVM leaf and let out-of-bounds reads sail through.
        if self.prot[p] == Prot::NONE {
            return false;
        }
        let mut fa = lock_fa(&self.fa, self.memcg);
        if !write && !self.shared_anon[p] && !self.file_backed[p] {
            let Some(frame) = fa.share_zero(&self.phys) else {
                return false;
            };
            let prot = self.prot[p].read_only();
            if self
                .space
                .map(page, frame, prot, false, &mut fa, &self.phys)
                .is_err()
            {
                fa.free(frame);
                return false;
            }
            return true;
        }
        if !Self::ensure_backed(&mut self.space, &self.phys, self.prot[p], &mut fa, page) {
            return false;
        }
        // Walking on from the last run (up, or down for a stack)? Back more.
        let dir = if page.wrapping_add(PAGE_SIZE) == self.fault_last {
            -1
        } else {
            1
        };
        let walking = page == self.fault_last.wrapping_add_signed(dir * PAGE_SIZE as i64);
        let window = match (walking, dir == self.fault_dir) {
            (false, _) => 1,
            (true, true) => (self.fault_window * 2).min(FAULT_AROUND_MAX),
            (true, false) => 2,
        };
        let mut last = page;
        if !self.shared_anon[p] && !self.file_backed[p] {
            let prot = self.prot[p];
            for k in 1..window {
                let Some(va) = page.checked_add_signed(dir * (k * PAGE_SIZE) as i64) else {
                    break;
                };
                let same_table = va >> 21 == page >> 21;
                let Some(q) = self.page_index(va).filter(|_| same_table) else {
                    break;
                };
                if !self.mapped[q]
                    || self.prot[q] != prot
                    || self.shared_anon[q]
                    || self.file_backed[q]
                    || self.space.translate(va, &self.phys).is_some()
                {
                    break;
                }
                let Some(frame) = fa.alloc_spare(&self.phys) else {
                    break;
                };
                if self
                    .space
                    .map(va, frame, prot, false, &mut fa, &self.phys)
                    .is_err()
                {
                    fa.free(frame);
                    break;
                }
                last = va;
            }
        }
        self.fault_last = last;
        self.fault_dir = dir;
        self.fault_window = window;
        true
    }

    /// Mark `[addr, addr + len)` as file-backed (an ELF segment): `MADV_DONTNEED`
    /// preserves rather than zeroes these pages. Ignores pages outside the region.
    pub fn mark_file_backed(&mut self, addr: u64, len: u64) {
        if len == 0 || addr < self.base {
            return;
        }
        let Ok((_, end)) = page_span(addr, len) else {
            return;
        };
        let start = ((addr - self.base) / PAGE_SIZE) as usize;
        let end = (((end - self.base) / PAGE_SIZE) as usize).min(self.file_backed.len());
        if start < end {
            self.file_backed.fill(start, end, true);
        }
    }

    /// Whether the page containing `addr` is file-backed.
    #[must_use]
    pub fn is_file_backed(&self, addr: u64) -> bool {
        if addr < self.base {
            return false;
        }
        let p = ((addr - self.base) / PAGE_SIZE) as usize;
        self.file_backed.get(p).copied().unwrap_or(false)
    }

    /// Whether the page containing `addr` is *resident* — has a backing frame
    /// installed in the page tables right now. A mapped-but-never-touched
    /// (demand-paged) page is not resident until its first access mints a frame;
    /// an unmapped or out-of-bounds page is never resident. Read-only; installs
    /// nothing. This is exactly what `mincore` reports per page.
    #[must_use]
    pub fn is_resident(&self, addr: u64) -> bool {
        let page = addr - addr % PAGE_SIZE;
        if self.page_index(page).is_none() {
            return false;
        }
        self.space.translate(page, &self.phys).is_some()
    }

    /// Whether a user access to `addr` (a store with `write`, an instruction
    /// fetch with `exec`) would go through as the page tables are now: the
    /// page is mapped for it and has a frame whose leaf allows it. A fault on
    /// such a page was spurious — what it faulted on has changed since.
    #[must_use]
    pub fn access_allowed(&self, addr: u64, write: bool, exec: bool) -> bool {
        let need = if write {
            Prot::WRITE
        } else if exec {
            Prot::EXEC
        } else {
            Prot::READ
        };
        let page = addr - addr % PAGE_SIZE;
        self.page_prot(addr).is_some_and(|p| p.contains(need))
            && self
                .space
                .translate(page, &self.phys)
                .is_some_and(|t| !t.supervisor && t.prot.contains(need))
    }

    /// The effective (intended) protection of the page containing `addr`, or
    /// `None` if unmapped.
    #[must_use]
    pub fn page_prot(&self, addr: u64) -> Option<Prot> {
        let p = self.page_index(addr)?;
        self.mapped[p].then(|| self.prot[p])
    }

    /// Whether `[start, end)` (page-aligned) lies in the address space with
    /// no page of it mapped. A never-touched stretch is skipped a chunk at
    /// a time, so a large range (a JIT's multi-GiB reservation) is cheap.
    #[must_use]
    pub fn range_unmapped(&self, start: u64, end: u64) -> bool {
        if start > end || start < self.base || end > self.base + self.size {
            return false;
        }
        let first = ((start - self.base) / PAGE_SIZE) as usize;
        let last = (end - self.base).div_ceil(PAGE_SIZE) as usize;
        self.mapped.find(first, last, |m| m).is_none()
    }

    /// Change protection on already-mapped pages covering `[addr, addr + len)`.
    pub fn protect(&mut self, addr: u64, len: u64, prot: Prot) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        let (start, end) = page_span(addr, len)?;
        let (first, last) = self.page_range(start, (end - start) as usize)?;
        // The pages before a hole take the protection and the hole is the
        // error, as Linux changes the mappings it meets before one
        // (`do_mprotect_pkey`'s `ENOMEM`).
        let hole = self.mapped.find(first, last + 1, |m| !m);
        let end = hole.unwrap_or(last + 1);
        self.room_for(first, end, 0)?;
        // The range as one fill of the table, and the leaves there are as
        // one walk of the page tables: a guest may reprotect a reservation
        // of the whole address space, and that must cost what it has
        // touched of it. A page at a time it cost the host seconds, and a
        // chunk of the table for every 16 MiB of the range.
        self.prot.fill(first, end, prot);
        if prot.contains(Prot::WRITE) {
            let maps = self.files.range(..end).rev();
            for (_, v) in maps.take_while(|(s, v)| *s + v.pages > first) {
                if let Some(obj) = v.map.obj.as_ref().filter(|_| v.map.shared) {
                    obj.note_stores();
                }
            }
        }
        let fa = lock_fa(&self.fa, self.memcg);
        let leaves = self
            .space
            .leaves_in(self.page_base(first), self.page_base(end), &self.phys);
        for va in leaves {
            let p = ((va - self.base) / PAGE_SIZE) as usize;
            if let Some(t) = self.space.translate(va, &self.phys) {
                let frame = t.paddr & !(PAGE_SIZE - 1);
                let lp = self.leaf_prot(p, frame, &fa);
                if self.space.protect(va, lp, false, &self.phys) {
                    mark_tlb_dirty!(self); // a present leaf's permissions changed
                }
            }
        }
        match hole {
            Some(p) => Err(MemError::Unmapped(self.page_base(p))),
            None => Ok(()),
        }
    }

    /// Drop the backing of the private anonymous pages covering
    /// `[addr, addr + len)`, keeping them mapped with their protection: the next touch reads
    /// zeros (Linux's `MADV_DONTNEED`), and the frames go back to the pool now.
    /// File-backed pages keep their contents (they'd be re-read from the file)
    /// and shared ones their frame. Unmapped pages are skipped.
    pub fn discard(&mut self, addr: u64, len: u64) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        let (start, end) = page_span(addr, len)?;
        let (first, last) = self.page_range(start, (end - start) as usize)?;
        let mut fa = lock_fa(&self.fa, self.memcg);
        // Only a page with a frame has one to drop, so the leaves of the
        // range are what is looked at, not its pages: advice over a
        // reservation of the address space costs what was touched of it.
        let leaves = self.space.leaves_in(
            self.page_base(first),
            self.page_base(last) + PAGE_SIZE,
            &self.phys,
        );
        for va in leaves {
            let p = ((va - self.base) / PAGE_SIZE) as usize;
            // A file mapping's page is read from the file again on the next
            // touch: a private copy is gone, a shared page is the file's.
            let file = self.file_at(p).is_some_and(|(_, v)| v.map.obj.is_some());
            if self.mapped[p]
                && (file || (!self.file_backed[p] && !self.shared_anon[p]))
                && let Some(frame) = self.space.unmap(va, &mut fa, &self.phys)
            {
                fa.free(frame);
                mark_tlb_dirty!(self); // a present leaf was cleared
            }
        }
        Ok(())
    }

    /// Unmap the pages covering `[addr, addr + len)`, returning their frames to
    /// the pool.
    pub fn unmap(&mut self, addr: u64, len: u64) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        let (start, end) = page_span(addr, len)?;
        let (first, last) = self.page_range(start, (end - start) as usize)?;
        self.room_for(first, last + 1, 0)?;
        let _gone = self.cut_files(first, last + 1);
        let mut fa = lock_fa(&self.fa, self.memcg);
        // A range a whole walk at a time, as `map` takes it: a guest may
        // unmap all of its address space, and that must cost what is mapped
        // there. A page at a time, it took the host seconds and, a chunk of
        // each per-page table written for every 16 MiB of the range, a
        // gigabyte of tables no limit of the guest's counts.
        let end = last + 1;
        let mapped = self.mapped.count(first, end, true);
        if mapped != 0 {
            let frames = self.space.unmap_range(
                self.page_base(first),
                self.page_base(last) + PAGE_SIZE,
                &mut fa,
                &self.phys,
            );
            for &frame in &frames {
                fa.free(frame);
            }
            if !frames.is_empty() {
                mark_tlb_dirty!(self); // present leaves were cleared
            }
        }
        self.mapped_count -= mapped;
        self.mapped.fill(first, end, false);
        self.prot.fill(first, end, Prot::NONE);
        self.file_backed.fill(first, end, false);
        self.shared_anon.fill(first, end, false);
        self.fork_policy.fill(first, end, 0);
        self.locks.remove(first, last + 1);
        drop(fa);
        Ok(())
    }

    // ---- access ----------------------------------------------------------

    /// Verify `[addr, addr + len)` is mapped and every page grants `need`
    /// (intended protection).
    ///
    /// Ordinary guest memory lives in the flat `[base, base+size)` extent tracked
    /// by the per-page `prot`/`mapped` vectors. But some legitimately-mapped pages
    /// sit *above* that extent — the user-accessible control-block pages (the vDSO
    /// and its vvar, which the loader advertises to libc via `AT_SYSINFO_EHDR`).
    /// KVM reaches those through the hardware page-table walk; the interpreter
    /// reaches all memory through this method, so an out-of-extent address is
    /// validated against the page tables instead (which is also what [`Self::copy_out`]
    /// already translates through). Access is granted only to *user* (non-supervisor)
    /// leaves — exactly what a CPL3 guest could touch — so the supervisor control
    /// pages (GDT/IDT/kstack) stay unreadable.
    fn check(&self, addr: u64, len: usize, need: Prot) -> Result<(), MemError> {
        let end = addr
            .checked_add(len as u64)
            .ok_or(MemError::OutOfBounds(addr))?;
        if addr < self.base || end > self.base + self.size {
            return self.check_paged(addr, len, need);
        }
        let (first, last) = self.page_range(addr, len)?;
        for p in first..=last {
            // The first byte of the access the page refuses, as the CPU
            // reports it (`si_addr`).
            let at = self.page_base(p).max(addr);
            if !self.mapped[p] {
                return Err(MemError::Unmapped(at));
            }
            if !self.prot[p].contains(need) {
                return Err(MemError::Protection {
                    addr: at,
                    needed: need,
                });
            }
        }
        Ok(())
    }

    /// [`Self::check`] for an address outside the flat extent: validate every page
    /// against the page tables, granting access only to present, user-accessible
    /// leaves that carry `need`. An address the tables don't map is genuinely out
    /// of bounds (there is no per-page slot for it), preserving the historical
    /// `OutOfBounds` fault for addresses beyond the guest's extent.
    fn check_paged(&self, addr: u64, len: usize, need: Prot) -> Result<(), MemError> {
        let mut cur = addr - addr % PAGE_SIZE;
        let end = addr.saturating_add(len.max(1) as u64);
        while cur < end {
            match self.space.translate(cur, &self.phys) {
                Some(t) if !t.supervisor && t.prot.contains(need) => {}
                Some(_) => {
                    return Err(MemError::Protection {
                        addr: cur,
                        needed: need,
                    });
                }
                None => return Err(MemError::OutOfBounds(addr)),
            }
            cur += PAGE_SIZE;
        }
        Ok(())
    }

    /// Whether the page at `addr` is mapped and executable.
    #[must_use]
    pub fn can_exec(&self, addr: u64) -> bool {
        self.check(addr, 1, Prot::EXEC).is_ok()
    }

    /// Copy from the pool at guest `addr` into `buf`, translating per page. The
    /// caller must have verified access. A mapped-but-unbacked page (demand-paged,
    /// never touched) reads as zero without allocating a frame.
    /// A file mapping's page not yet in the page tables reads the file's page
    /// (`Bus` past the end of the file).
    fn copy_out(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        let mut done = 0usize;
        while done < buf.len() {
            let cur = addr + done as u64;
            let page = cur - cur % PAGE_SIZE;
            let off = (cur - page) as usize;
            let n = (buf.len() - done).min(PS - off);
            match self.space.translate(cur, &self.phys) {
                Some(t) => self.phys.read(t.paddr, &mut buf[done..done + n]),
                None => match self.file_page(page)? {
                    Some(frame) => self.phys.read(frame + off as u64, &mut buf[done..done + n]),
                    None => buf[done..done + n].fill(0),
                },
            }
            done += n;
        }
        Ok(())
    }

    /// The frame a file mapping's page at `page` (not in the page tables)
    /// would map, `None` for a hole or for no file mapping there.
    fn file_page(&self, page: u64) -> Result<Option<u64>, MemError> {
        let Some(p) = self.page_index(page) else {
            return Ok(None);
        };
        let Some((start, vma)) = self.file_at(p) else {
            return Ok(None);
        };
        let Some(obj) = &vma.map.obj else {
            return Ok(None);
        };
        obj.peek(vma.map.pgoff + (p - start) as u64, self.memcg)
            .map_err(|_| MemError::Bus(page))
    }

    /// Read `buf.len()` bytes from guest `addr` (requires `READ`).
    /// Copying nothing never faults, whatever `addr` is, as with Linux's
    /// `copy_from_user`: a guest passes an empty buffer with any pointer.
    pub fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        if buf.is_empty() {
            return Ok(());
        }
        self.check(addr, buf.len(), Prot::READ)?;
        self.copy_out(addr, buf)
    }

    /// Read `len` bytes into a fresh `Vec` (requires `READ`).
    pub fn read_vec(&self, addr: u64, len: usize) -> Result<Vec<u8>, MemError> {
        /// The most one call copies out of the guest: what the largest
        /// read or write transfers (Linux's `MAX_RW_COUNT`).
        const MOST: usize = 0x7fff_f000;
        if len == 0 {
            return Ok(Vec::new());
        }
        // Validate before allocating: a guest-supplied length (a write of
        // SSIZE_MAX bytes from a bogus pointer) must fault, not make the host
        // try to allocate it.
        self.check(addr, len, Prot::READ)?;
        // Nor is every mapped length the host's to copy: a reservation costs
        // the guest nothing, and a length that names all of one would have
        // the host commit as much. Callers bound what they ask for by what
        // they take; this is the bound for one that doesn't.
        if len > MOST {
            return Err(MemError::Host(format!(
                "a copy of {len} bytes of guest memory"
            )));
        }
        // Mapped isn't the same as backed: a huge untouched mapping passes the
        // check, and its length mustn't abort the host.
        let mut v = Vec::new();
        v.try_reserve_exact(len)
            .map_err(|e| MemError::Host(e.to_string()))?;
        v.resize(len, 0);
        self.read(addr, &mut v)?;
        Ok(v)
    }

    /// Ensure the page at `va` (intended protection `prot`) is backed by a private
    /// (unshared) frame its protection can write, privatizing a copy-on-write
    /// frame if needed. A no-op on an already-private page beyond restoring its
    /// leaf write bit. An associated fn over the disjoint `space`/`phys` fields so
    /// callers can hold the `fa` guard (which borrows the `fa` field) at once.
    /// Fails if a copy-on-write page can't be privatized for lack of a frame.
    /// Otherwise returns whether it changed a present leaf (so the caller flags the TLB).
    fn make_writable(
        space: &mut AddrSpace,
        phys: &PhysMem,
        prot: Prot,
        fa: &mut FrameAllocator,
        va: u64,
        shared_anon: bool,
    ) -> Result<bool, MemError> {
        let Some(t) = space.translate(va, phys) else {
            return Ok(false);
        };
        let frame = t.paddr & !(PAGE_SIZE - 1);
        if !shared_anon && fa.refcount(frame) > 1 {
            // Copy-on-write shared: privatize into a fresh frame. (A shared-anon
            // page is intentionally aliased — writes go to the shared frame, so
            // it takes the `else` branch and just gets its leaf write bit set.)
            // No frame must be an error: carrying on would write into the frame
            // another process still shares.
            let exhausted = || MemError::NoMemory(va);
            let new = fa.alloc(phys).ok_or_else(exhausted)?;
            phys.copy_frame(new, frame);
            let Ok(old) = space.map(va, new, prot, false, fa, phys) else {
                fa.free(new);
                return Err(exhausted());
            };
            if let Some(of) = old {
                fa.decref(of);
            }
            Ok(true)
        } else if t.prot == prot {
            // Private already, and the leaf says so: nothing changed (so no TLB
            // flush is owed — every kernel copy into a user buffer comes here).
            Ok(false)
        } else {
            // Private already: make sure the leaf carries the intended write bit
            // (a prior fork may have cleared it).
            Ok(space.protect(va, prot, false, phys))
        }
    }

    /// Copy `buf` into the pool at guest `addr`, privatizing copy-on-write pages
    /// first. The caller must have verified the pages are mapped (and, for a guest
    /// store, writable).
    fn copy_in(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        let (first, last) = self.page_range(addr, buf.len())?;
        self.back_file_pages(first, last)?;
        {
            let mut fa = lock_fa(&self.fa, self.memcg);
            let (mut changed, mut caught) = (false, Vec::new());
            for p in first..=last {
                let va = self.base + (p as u64) * PAGE_SIZE;
                // Demand-back the page (first touch), then privatize if it is a
                // copy-on-write share.
                if !Self::ensure_backed(&mut self.space, &self.phys, self.prot[p], &mut fa, va) {
                    return Err(MemError::NoMemory(va));
                }
                let shared = self.shared_anon[p];
                if Self::make_writable(
                    &mut self.space,
                    &self.phys,
                    self.prot[p],
                    &mut fa,
                    va,
                    shared,
                )? {
                    changed = true;
                    if shared {
                        caught.push(p);
                    }
                }
            }
            if changed {
                mark_tlb_dirty!(self);
            }
            drop(fa);
            for p in caught {
                self.store_caught(p);
            }
        }
        self.icache_dirty |= self.any_exec(first, last);
        let mut done = 0usize;
        while done < buf.len() {
            let cur = addr + done as u64;
            let page = cur - cur % PAGE_SIZE;
            let off = (cur - page) as usize;
            let n = (buf.len() - done).min(PS - off);
            let t = self
                .space
                .translate(cur, &self.phys)
                .ok_or(MemError::Unmapped(page))?;
            self.phys.write(t.paddr, &buf[done..done + n]);
            done += n;
        }
        Ok(())
    }

    /// Write `buf` to guest `addr` (requires `WRITE`). Kernel copy-out.
    /// Like [`Self::read`], writing nothing never faults.
    pub fn write(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        if buf.is_empty() {
            return Ok(());
        }
        self.check(addr, buf.len(), Prot::WRITE)?;
        self.copy_in(addr, buf)
    }

    /// Write `buf` on behalf of an executing guest store. Identical to
    /// [`GuestMemory::write`]; copy-on-write pages privatize transparently, so the
    /// interpreter's store to a shared page just succeeds (no kernel round-trip).
    pub fn write_trap(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        self.write(addr, buf)
    }

    /// Resolve a copy-on-write fault at `addr` (the KVM/hardware path). Privatizes
    /// the page and returns `true` so the faulting store retries and succeeds;
    /// returns `false` when the fault is genuine (unmapped, or a write to a page
    /// that was never meant to be writable), which the kernel turns into a signal.
    pub fn cow_fault(&mut self, addr: u64, write: bool) -> bool {
        if !write {
            return false;
        }
        let Some(p) = self.page_index(addr) else {
            return false;
        };
        if !self.mapped[p] || !self.prot[p].contains(Prot::WRITE) {
            return false;
        }
        let va = self.base + (p as u64) * PAGE_SIZE;
        // Not backed at all (demand paging found no frame for it): nothing to
        // copy, and nothing resolved — reporting success here retried the
        // store forever instead of the out-of-memory kill.
        if self.space.translate(va, &self.phys).is_none() {
            return false;
        }
        self.icache_dirty |= self.prot[p].contains(Prot::EXEC);
        let mut fa = lock_fa(&self.fa, self.memcg);
        // Out of frames is a real fault: reporting success here would retry the
        // store forever.
        match Self::make_writable(
            &mut self.space,
            &self.phys,
            self.prot[p],
            &mut fa,
            va,
            self.shared_anon[p],
        ) {
            Ok(changed) => {
                // The page has a new frame: a sibling thread's vcpu may still
                // translate it to the old one (now another process's copy),
                // and would read that.
                if changed {
                    mark_tlb_dirty!(self);
                }
                drop(fa);
                if changed && self.shared_anon[p] {
                    self.store_caught(p);
                } else {
                    self.cow_around(p);
                }
                true
            }
            Err(_) => false,
        }
    }

    /// After a store privatized page `p` of a private mapping of a file that
    /// never changes (a library's data a dynamic linker is relocating): give
    /// the pages after it that are mapped read-only their copies too (up to
    /// [`FAULT_AROUND_MAX`], the same page table and protection), as the
    /// relocation goes on to store into them. Each is a fault (a VM exit)
    /// the guest doesn't take; for a file that never changes, an early copy
    /// reads the same as a late one. Only with memory to spare.
    fn cow_around(&mut self, p: usize) {
        let Some((start, vma)) = self.file_at(p) else {
            return;
        };
        if vma.map.shared || !vma.map.obj.as_ref().is_some_and(|o| o.has_source()) {
            return;
        }
        let end = (start + vma.pages).min(p + FAULT_AROUND_MAX as usize);
        let table = self.page_base(p) & !0x1f_ffff;
        let prot = self.prot[p];
        let mut fa = lock_fa(&self.fa, self.memcg);
        let mut changed = false;
        for q in p + 1..end {
            let va = self.page_base(q);
            if va & !0x1f_ffff != table || !self.mapped[q] || self.prot[q] != prot {
                break;
            }
            match self.space.translate(va, &self.phys) {
                Some(t) if !t.prot.contains(Prot::WRITE) => {}
                _ => continue,
            }
            // Only from memory nobody else needs, as fault-around.
            if !fa.has_spare() {
                break;
            }
            match Self::make_writable(&mut self.space, &self.phys, prot, &mut fa, va, false) {
                Ok(c) => changed |= c,
                Err(_) => break,
            }
        }
        if changed {
            mark_tlb_dirty!(self);
        }
    }

    /// Write `buf` to guest `addr`, bypassing protection but requiring the pages
    /// be mapped. For host-side initialization (ELF segments into read-only pages,
    /// populating a file-backed `mmap`). Privatizes copy-on-write pages so it can
    /// never corrupt a shared frame.
    pub fn write_init(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        let (first, last) = self.page_range(addr, buf.len())?;
        for p in first..=last {
            if !self.mapped[p] {
                return Err(MemError::Unmapped(self.page_base(p)));
            }
        }
        // Demand-back each page and privatize any copy-on-write share, then write
        // straight to the frames (bypassing the leaf's protection — the host write
        // goes to the pool, not through the guest MMU).
        self.back_file_pages(first, last)?;
        {
            let mut fa = lock_fa(&self.fa, self.memcg);
            let (mut changed, mut caught) = (false, Vec::new());
            for p in first..=last {
                let va = self.base + (p as u64) * PAGE_SIZE;
                if !Self::ensure_backed(&mut self.space, &self.phys, self.prot[p], &mut fa, va) {
                    return Err(MemError::NoMemory(va));
                }
                let shared = self.shared_anon[p];
                if Self::make_writable(
                    &mut self.space,
                    &self.phys,
                    self.prot[p],
                    &mut fa,
                    va,
                    shared,
                )? {
                    changed = true;
                    if shared {
                        caught.push(p);
                    }
                }
            }
            if changed {
                mark_tlb_dirty!(self);
            }
            drop(fa);
            for p in caught {
                self.store_caught(p);
            }
        }
        self.icache_dirty |= self.any_exec(first, last);
        let mut done = 0usize;
        while done < buf.len() {
            let cur = addr + done as u64;
            let page = cur - cur % PAGE_SIZE;
            let off = (cur - page) as usize;
            let n = (buf.len() - done).min(PS - off);
            let t = self
                .space
                .translate(cur, &self.phys)
                .ok_or(MemError::Unmapped(page))?;
            self.phys.write(t.paddr, &buf[done..done + n]);
            done += n;
        }
        Ok(())
    }

    // ---- fork / exec / release ------------------------------------------

    /// Fork this address space for a new process: the child shares every mapped
    /// frame copy-on-write (both sides go read-only; the first store privatizes).
    /// Only touched pages ever cost a private frame. The child shares the pool.
    ///
    /// # Panics
    /// If the frame pool is exhausted. Guest-driven forks use
    /// [`GuestMemory::try_fork`]; this is for setting up known-small spaces.
    #[must_use]
    pub fn fork(&mut self) -> Self {
        self.try_fork().expect("fork: frame pool exhausted")
    }

    /// [`GuestMemory::fork`], or `None` with this space untouched if the frame
    /// pool can't hold the child's page tables.
    #[must_use]
    pub fn try_fork(&mut self) -> Option<Self> {
        let policies = self.fork_policy.runs(0, self.fork_policy.len(), 0);
        let (child_space, parent_kstack, child_kstack, child_ldt) = {
            let mut fa = lock_fa(&self.fa, self.memcg);
            let mut child = self.space.fork_cow(&mut fa, &self.phys)?;
            // Past this point the fork can't fail, and it needs a couple more
            // frames: `fork_cow` just left us above the reserve, so these dip into
            // it by a bounded amount, and the next fork fails first.
            fa.set_use_reserve(true);
            // `fork_cow` cleared the write bit on *every* leaf, including the
            // shared supervisor control block. Restore it, RW-supervisor, on both
            // sides.
            ctrl::map_into(&mut self.space, &mut fa, &self.phys);
            ctrl::map_into(&mut child, &mut fa, &self.phys);
            // A carried-over vDSO stays on both sides: `map_into` replaced
            // the two leaves without dropping their references (the parent's
            // own and the one `fork_cow` took for the child), which the
            // republished leaves hold again.
            if self.vdso_carried != 0 {
                for s in [&mut self.space, &mut child] {
                    let _ = s.map(
                        ctrl::VDSO_VA,
                        self.vdso_carried,
                        Prot::rx(),
                        false,
                        &mut fa,
                        &self.phys,
                    );
                }
            }
            // The kernel stack must be private per address space, not CoW-shared:
            // give the parent and child each a fresh frame (each `install_kstack`
            // releases the CoW-shared kstack `fork_cow` handed it). Its contents
            // are transient supervisor scratch, so nothing is lost by not copying.
            let parent_kstack = install_kstack(&mut self.space, &mut fa, &self.phys);
            let child_kstack = install_kstack(&mut child, &mut fa, &self.phys);
            fa.set_use_reserve(false);
            // `MAP_SHARED | MAP_ANONYMOUS` pages must stay a *single writable*
            // frame shared between parent and child, not copy-on-write. fork_cow
            // already increffed the frame and installed a (read-only) child leaf;
            // republish both sides' leaves writable so stores land in the shared
            // frame and each side sees the other's writes. These pages are eagerly
            // backed at mmap, so a frame always exists here.
            //
            // Only a page with a leaf has one to republish, so the leaves
            // are what is walked, where any page is shared at all: a shared
            // mapping costs a guest nothing until it is touched, and one of
            // half the address space made each fork look at a hundred
            // million pages that had none.
            if let Some((first, end)) = self.shared_anon.span() {
                let at = |p: usize| self.base + (p as u64) * PAGE_SIZE;
                for va in self.space.leaves_in(at(first), at(end), &self.phys) {
                    let p = ((va - self.base) / PAGE_SIZE) as usize;
                    // (A watched file's stay as they are: its next store,
                    // on either side, is to be caught.)
                    if self.shared_anon[p] && self.mapped[p] && self.watches(p).is_none() {
                        self.space.protect(va, self.prot[p], false, &self.phys);
                        child.protect(va, self.prot[p], false, &self.phys);
                    }
                }
            }
            // madvise fork policies: drop the child's leaf (its reference to
            // the parent's frame) for DONTFORK/WIPEONFORK pages — a WIPEONFORK
            // page stays mapped and demand-faults a fresh zero frame. (The
            // parent's own leaf was downgraded to copy-on-write by fork_cow; a
            // now-unshared frame is simply made writable again on first store.)
            // (The leaves the child has there, a range at a time: the
            // advice may cover a reservation, of which little has a frame.)
            for &(s, e, _) in &policies {
                let at = |p: usize| self.base + (p as u64) * PAGE_SIZE;
                for frame in child.unmap_range(at(s), at(e), &mut fa, &self.phys) {
                    fa.free(frame);
                }
            }
            // The LDT's frames are the address space's own too: the child
            // gets a copy (the CPU never writes them: their accessed bits are
            // set).
            let mut child_ldt = Vec::with_capacity(self.ldt_frames.len());
            for (i, &pa) in self.ldt_frames.iter().enumerate() {
                let Some(frame) = fa.alloc(&self.phys) else {
                    break;
                };
                let mut page = vec![0u8; PAGE_SIZE as usize];
                self.phys.read(pa, &mut page);
                self.phys.write(frame, &page);
                let va = ctrl::LDT_VA + i as u64 * PAGE_SIZE;
                if let Ok(Some(old)) = child.map(va, frame, Prot::rw(), true, &mut fa, &self.phys) {
                    fa.free(old);
                }
                child_ldt.push(frame);
            }
            (child, parent_kstack, child_kstack, child_ldt)
        };
        // Every page is copy-on-write now, read-only in this space too: each
        // vcpu running it — every thread's, not only the forking one — must
        // drop the writable translations it holds, or a sibling thread's next
        // store goes straight into the frame the child now shares.
        mark_tlb_dirty!(self);
        self.kstack_pa = parent_kstack;
        let mut mapped = self.mapped.clone();
        let mut mapped_count = self.mapped_count;
        let mut shared_anon = self.shared_anon.clone();
        let mut fork_policy = self.fork_policy.clone();
        for &(s, e, policy) in &policies {
            shared_anon.fill(s, e, false);
            if policy == FORK_DONT {
                mapped_count -= mapped.count(s, e, true);
                mapped.fill(s, e, false);
                fork_policy.fill(s, e, 0);
            }
        }
        Some(Self {
            base: self.base,
            size: self.size,
            phys: Arc::clone(&self.phys),
            fa: Arc::clone(&self.fa),
            due: Arc::clone(&self.due),
            space: child_space,
            prot: self.prot.clone(),
            mapped,
            mapped_count,
            file_backed: self.file_backed.clone(),
            shared_anon,
            fork_policy,
            locks: super::pagelocks::PageLocks::default(),
            tlb_dirty: false,
            tlb_gen: 0,
            heap: self.heap,
            exec_gen: 0,
            kill_gen: 0,
            rseq_gen: 0,
            icache_dirty: true,
            code_gen: 0,
            code_core: 0,
            kstack_pa: child_kstack,
            shared: self.shared,
            memcg: self.memcg,
            fault_last: 0,
            fault_dir: 1,
            fault_window: 1,
            space_id: new_space_id(),
            files: self.files.clone(),
            shrink_seen: self.shrink_seen,
            any_watched: self.any_watched,
            max_map_count: self.max_map_count,
            ldt: Arc::clone(&self.ldt),
            ldt_frames: child_ldt,
            vdso_carried: self.vdso_carried,
            vdso32: self.vdso32,
            fast32: self.fast32,
            ia32: self.ia32,
            arm32: self.arm32,
            sigpage: self.sigpage,
            high_page: self.high_page,
        })
    }

    /// Tear down the current page tables (returning their frames to the pool) and
    /// install a fresh empty address space in the *same* pool — the `execve` seam.
    /// The `CR3` changes; a KVM vcpu picks the new value up on its next run. The
    /// loader then maps the new image into this same `GuestMemory`.
    pub(crate) fn exec_reset(&mut self) {
        self.reset_space();
        self.ldt = Arc::from([]);
        self.ldt_frames.clear();
        self.vdso_carried = 0;
        self.vdso32 = 0;
        self.ia32 = false;
        self.arm32 = false;
        self.sigpage = 0;
        self.high_page = 0;
        self.exec_gen = self.exec_gen.wrapping_add(1);
    }

    /// Give up everything this address space holds when its last task exits,
    /// including its page tables and kernel stack. The
    /// task never runs again, but the slot outlives it, so anything kept here
    /// would add up over a long-lived process tree until the pool ran dry.
    pub(crate) fn retire(&mut self) {
        let mut fa = lock_fa(&self.fa, self.memcg);
        let old = std::mem::replace(&mut self.space, AddrSpace::retired());
        old.destroy(&mut fa, &self.phys);
        drop(fa);
        self.files.clear();
        self.kstack_pa = 0;
        self.high_page = 0;
        self.ldt_frames.clear();
        self.prot.clear();
        self.mapped.clear();
        self.mapped_count = 0;
        self.file_backed.clear();
        self.shared_anon.clear();
        self.fork_policy.clear();
        mark_tlb_dirty!(self);
    }

    fn reset_space(&mut self) {
        let mut fa = lock_fa(&self.fa, self.memcg);
        // Exit and exec must always work, and this is what frees the frames a
        // full pool needs: the reserve guarantees the few it takes first. The
        // allocator lock is held throughout, so the old space's frames are back
        // before anyone else can dip in.
        fa.set_use_reserve(true);
        let mut ns = AddrSpace::new(&mut fa, &self.phys).expect("reset: pool exhausted");
        ctrl::map_into(&mut ns, &mut fa, &self.phys);
        let kstack_pa = install_kstack(&mut ns, &mut fa, &self.phys);
        let old = std::mem::replace(&mut self.space, ns);
        // The old space's private kstack frame is an ordinary (non-pinned) leaf,
        // so `destroy` frees it along with the rest; the shared control frames it
        // also references are pinned and survive.
        old.destroy(&mut fa, &self.phys);
        fa.set_use_reserve(false);
        self.kstack_pa = kstack_pa;
        drop(fa);
        self.files.clear();
        self.prot.clear();
        self.mapped.clear();
        self.mapped_count = 0;
        self.file_backed.clear();
        self.shared_anon.clear();
        self.fork_policy.clear();
        self.locks.clear();
        self.fault_last = 0;
        self.fault_window = 1;
        self.space_id = new_space_id();
    }

    // ---- fixed-width helpers --------------------------------------------

    /// Read a little-endian `u32` (requires `READ`).
    pub fn read_u32(&self, addr: u64) -> Result<u32, MemError> {
        let mut b = [0u8; 4];
        self.read(addr, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    /// Read a little-endian `u64` (requires `READ`).
    pub fn read_u64(&self, addr: u64) -> Result<u64, MemError> {
        let mut b = [0u8; 8];
        self.read(addr, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// Read the two little-endian `u64`s at `addr` (requires `READ`): a
    /// `timespec`, a `timeval`, an `iovec`, an `rlimit`. One range, so an
    /// address in the last bytes of the address space is a fault like any
    /// other and not an `addr + 8` that overflows in the caller.
    pub fn read_u64_pair(&self, addr: u64) -> Result<(u64, u64), MemError> {
        let mut b = [0u8; 16];
        self.read(addr, &mut b)?;
        let word = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        Ok((word(0), word(8)))
    }

    /// Write a little-endian `u64` (requires `WRITE`).
    pub fn write_u64(&mut self, addr: u64, val: u64) -> Result<(), MemError> {
        self.write(addr, &val.to_le_bytes())
    }

    /// Read a NUL-terminated string starting at `addr` (requires `READ`),
    /// scanning at most `max` bytes.
    pub fn read_cstr(&self, addr: u64, max: usize) -> Result<Vec<u8>, MemError> {
        let mut out = Vec::new();
        for i in 0..max as u64 {
            let mut b = [0u8; 1];
            self.read(addr + i, &mut b)?;
            if b[0] == 0 {
                return Ok(out);
            }
            out.push(b[0]);
        }
        Ok(out)
    }
}

#[cfg(all(test, any(nixvm_linux, target_os = "macos")))]
mod handoff_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn mem() -> GuestMemory {
        // 64 KiB region at 0x1_0000 (page-aligned base).
        GuestMemory::new(0x1_0000, 16 * PAGE_SIZE)
    }

    /// A file whose byte `i` is `i % 251`, counting the bytes read from it;
    /// `fail` makes every read an I/O error.
    #[derive(Debug)]
    struct Pattern {
        read: std::sync::atomic::AtomicU64,
        size: u64,
        fail: bool,
    }

    impl crate::fs::PageSource for Pattern {
        fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.fail {
                return Err(std::io::Error::from_raw_os_error(5));
            }
            let n = self.size.saturating_sub(off).min(buf.len() as u64) as usize;
            for (k, b) in buf[..n].iter_mut().enumerate() {
                *b = ((off + k as u64) % 251) as u8;
            }
            self.read
                .fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            Ok(n)
        }
    }

    fn sourced_map(m: &mut GuestMemory, size: u64, pages: u64, fail: bool) -> Arc<Pattern> {
        let src = Arc::new(Pattern {
            read: std::sync::atomic::AtomicU64::new(0),
            size,
            fail,
        });
        let obj = super::super::filemap::FileObj::new(m.phys_arc(), m.allocator(), size, false);
        obj.set_source(Arc::clone(&src) as Arc<dyn crate::fs::PageSource>);
        let map = FileMap {
            obj: Some(obj),
            pgoff: 0,
            shared: false,
            maywrite: false,
            name: "lib.so".into(),
            dev: 1,
            ino: 7,
            file: None,
        };
        m.map_file(0x1_0000, pages * PAGE_SIZE, Prot::READ, map)
            .unwrap();
        src
    }

    /// A shared mapping that may never be writable is never mapped
    /// writable, whoever asks: its stores would be the file's.
    #[test]
    fn a_shared_mapping_without_maywrite_is_never_mapped_writable() {
        let mut m = mem();
        let obj = super::super::filemap::FileObj::new(m.phys_arc(), m.allocator(), PAGE_SIZE, true);
        let map = FileMap {
            obj: Some(obj),
            pgoff: 0,
            shared: true,
            maywrite: false,
            name: "ro".into(),
            dev: 1,
            ino: 7,
            file: None,
        };
        assert!(matches!(
            m.map_file(0x1_0000, PAGE_SIZE, Prot::rw(), map.clone()),
            Err(MemError::Protection { .. })
        ));
        assert_eq!(m.page_prot(0x1_0000), None, "nothing mapped");
        m.map_file(0x1_0000, PAGE_SIZE, Prot::READ, map).unwrap();
        assert_eq!(m.page_prot(0x1_0000), Some(Prot::READ));
    }

    /// The first store into a shared mapping of a watched file is caught, by
    /// a fault that later ones in the page table don't take; again in a
    /// fork's two sides, and once the file wants it again.
    #[test]
    fn the_first_store_into_a_watched_file_is_caught() {
        const AT: u64 = 0x1_0000;
        let mut m = mem();
        let obj =
            super::super::filemap::FileObj::new(m.phys_arc(), m.allocator(), 4 * PAGE_SIZE, true);
        obj.watch_stores();
        obj.write(0, &[1; 3 * PAGE_SIZE as usize], 0).unwrap();
        let map = FileMap {
            obj: Some(obj.clone()),
            pgoff: 0,
            shared: true,
            maywrite: true,
            name: "f".into(),
            dev: 1,
            ino: 7,
            file: None,
        };
        m.map_file(AT, 4 * PAGE_SIZE, Prot::rw(), map).unwrap();
        // (Whether the guest's own store would go through, without a fault.)
        let writable = |m: &GuestMemory, i: u64| {
            let leaf = m.space.translate(AT + i * PAGE_SIZE, &m.phys);
            leaf.is_some_and(|t| t.prot.contains(Prot::WRITE))
        };
        assert_eq!([0, 1, 2, 3].map(|i| writable(&m, i)), [false; 4]);
        m.read_vec(AT, 8).unwrap();
        assert_eq!(obj.take_stored(), None, "a read is no store");
        // One fault, and the pages there are all writable.
        assert!(m.cow_fault(AT + PAGE_SIZE, true));
        assert_eq!([0, 1, 2].map(|i| writable(&m, i)), [true; 3]);
        assert!(obj.stored().is_some() && obj.take_stored().is_some());
        m.write(AT, &[2]).unwrap();
        assert_eq!(obj.take_stored(), None);
        // A hole filled by a store is a first one again.
        m.write(AT + 3 * PAGE_SIZE, &[2]).unwrap();
        assert!(obj.take_stored().is_some());

        let mut child = m.fork();
        for side in [&mut child, &mut m] {
            assert!(!writable(side, 0));
            side.write(AT, &[3]).unwrap();
            assert!(writable(side, 1));
            assert!(obj.take_stored().is_some());
        }
        obj.rearm();
        for side in [&mut child, &mut m] {
            side.revalidate_files();
            assert!(!writable(side, 0));
            side.write_init(AT, &[4]).unwrap();
            assert!(obj.take_stored().is_some());
        }
        // Protection taken away and given back, and moved.
        m.protect(AT, 4 * PAGE_SIZE, Prot::READ).unwrap();
        assert!(!m.cow_fault(AT, true));
        m.protect(AT, 4 * PAGE_SIZE, Prot::rw()).unwrap();
        assert!(!writable(&m, 0) && m.cow_fault(AT, true));
        assert!(obj.take_stored().is_some());
        assert_eq!(m.read_vec(AT, 1).unwrap(), [4]);
    }

    /// `vm.max_map_count`: a page mapped every 16 MiB costs the host a
    /// chunk of each per-page table, so after as many as Linux allows
    /// mappings more such are ENOMEM (as are an `mprotect`, `munmap` or
    /// fork advice that would split one), while what adds nothing, or
    /// gives a chunk back, still works; and file mappings are counted.
    #[test]
    fn mappings_are_bounded_by_max_map_count() {
        const CHUNK: u64 = 4096 * PAGE_SIZE;
        let mut m = GuestMemory::new_split(0, 64 * CHUNK, 64 * PAGE_SIZE);
        m.max_map_count = 4;
        // Eight ends: a page in each of eight chunks.
        for c in 0..8 {
            m.map(c * CHUNK + PAGE_SIZE, PAGE_SIZE, Prot::rw()).unwrap();
        }
        let at = 9 * CHUNK + PAGE_SIZE;
        assert!(matches!(
            m.map(at, PAGE_SIZE, Prot::rw()),
            Err(MemError::NoMemory(_))
        ));
        // Within the chunks it has, or whole chunks, still fine.
        m.map(3 * PAGE_SIZE, PAGE_SIZE, Prot::READ).unwrap();
        m.map(16 * CHUNK, 4 * CHUNK, Prot::rw()).unwrap();
        // Splitting the whole-chunk mapping is not, by any call.
        let mid = 17 * CHUNK + PAGE_SIZE;
        assert!(m.protect(mid, PAGE_SIZE, Prot::READ).is_err());
        assert!(m.unmap(mid, PAGE_SIZE).is_err());
        assert!(m.set_fork_policy(mid, PAGE_SIZE, FORK_DONT).is_err());
        assert_eq!(m.page_prot(mid), Some(Prot::rw()), "left as it was");
        // An unmap gives its chunk back, and makes room for another.
        m.unmap(7 * CHUNK + PAGE_SIZE, PAGE_SIZE).unwrap();
        m.map(at, PAGE_SIZE, Prot::rw()).unwrap();
        m.unmap(16 * CHUNK, 4 * CHUNK).unwrap();
        // File mappings are counted one each.
        let mut f = mem();
        f.max_map_count = 3;
        let named = |n: &str| FileMap {
            obj: None,
            pgoff: 0,
            shared: true,
            maywrite: true,
            name: n.into(),
            dev: 0,
            ino: 0,
            file: None,
        };
        for p in 0..3 {
            f.name_range(0x1_0000 + 2 * p * PAGE_SIZE, PAGE_SIZE, named("a"))
                .unwrap();
        }
        assert!(
            f.name_range(0x1_0000 + 7 * PAGE_SIZE, PAGE_SIZE, named("b"))
                .is_err()
        );
        // One replaced is not one more.
        f.name_range(0x1_0000, PAGE_SIZE, named("c")).unwrap();
    }

    #[test]
    fn a_sourced_file_mapping_is_read_as_it_is_touched() {
        let mut m = mem();
        let size = 3 * PAGE_SIZE + 100;
        let src = sourced_map(&mut m, size, 5, false);
        let read = || src.read.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(read(), 0, "nothing read when mapped");
        // A kernel copy out of a page not faulted in reads the file.
        let got = m.read_vec(0x1_0000 + PAGE_SIZE + 10, 4).unwrap();
        let want: Vec<u8> = (0..4).map(|k| ((PAGE_SIZE + 10 + k) % 251) as u8).collect();
        assert_eq!(got, want);
        assert_eq!(read(), size, "one aligned run, up to the end of the file");
        // A fault maps it without reading again.
        assert_eq!(m.file_fault(0x1_0000 + 3 * PAGE_SIZE), FileFault::Resolved);
        let last = m.read_vec(0x1_0000 + 3 * PAGE_SIZE + 99, 2).unwrap();
        assert_eq!(last, [((3 * PAGE_SIZE + 99) % 251) as u8, 0]);
        assert_eq!(read(), size);
        // Past the end of the file: SIGBUS.
        assert_eq!(m.file_fault(0x1_0000 + 4 * PAGE_SIZE), FileFault::Bus);
    }

    #[test]
    fn a_file_fault_maps_its_whole_run_around_it() {
        let mut m = GuestMemory::new(0x1_0000, 64 * PAGE_SIZE);
        let run = super::super::filemap::SOURCE_RUN;
        sourced_map(&mut m, (run + 8) * PAGE_SIZE, run + 8, false);
        let mapped = |m: &GuestMemory, page: u64| {
            m.space
                .translate(0x1_0000 + page * PAGE_SIZE, &m.phys)
                .is_some()
        };
        assert_eq!(m.file_fault(0x1_0000 + 5 * PAGE_SIZE), FileFault::Resolved);
        assert!(
            (0..run).all(|p| mapped(&m, p)),
            "the run, before the page too"
        );
        assert!(!mapped(&m, run), "not the next run");
    }

    #[test]
    fn a_store_into_a_private_package_mapping_copies_the_pages_after_it() {
        // Big enough to have frames to spare.
        let mut m = GuestMemory::new(0x1_0000, 1024 * PAGE_SIZE);
        let src = Arc::new(Pattern {
            read: std::sync::atomic::AtomicU64::new(0),
            size: 40 * PAGE_SIZE,
            fail: false,
        });
        let obj =
            super::super::filemap::FileObj::new(m.phys_arc(), m.allocator(), 40 * PAGE_SIZE, false);
        obj.set_source(src as Arc<dyn crate::fs::PageSource>);
        let map = FileMap {
            obj: Some(obj),
            pgoff: 0,
            shared: false,
            maywrite: true,
            name: "lib.so".into(),
            dev: 1,
            ino: 7,
            file: None,
        };
        m.map_file(0x1_0000, 40 * PAGE_SIZE, Prot::rw(), map)
            .unwrap();
        let writable = |m: &GuestMemory, page: u64| {
            m.space
                .translate(0x1_0000 + page * PAGE_SIZE, &m.phys)
                .is_some_and(|t| t.prot.contains(Prot::WRITE))
        };
        assert_eq!(m.file_fault(0x1_0000 + 2 * PAGE_SIZE), FileFault::Resolved);
        assert!(
            !writable(&m, 2) && !writable(&m, 3),
            "mapped read-only first"
        );
        assert!(m.cow_fault(0x1_0000 + 2 * PAGE_SIZE, true));
        let around = FAULT_AROUND_MAX;
        assert!((2..2 + around).all(|p| writable(&m, p)), "copied ahead");
        assert!(!writable(&m, 1) && !writable(&m, 2 + around));
        // Each is a copy: storing into one leaves the file's page alone.
        m.write(0x1_0000 + 5 * PAGE_SIZE, &[0xde, 0xad, 0xbe, 0xef])
            .unwrap();
        let mut b = [0u8; 4];
        let obj = m.file_at(0).unwrap().1.map.obj.clone().unwrap();
        obj.read(5 * PAGE_SIZE, &mut b);
        let want: Vec<u8> = (0..4).map(|k| ((5 * PAGE_SIZE + k) % 251) as u8).collect();
        assert_eq!(b.to_vec(), want);
    }

    #[test]
    fn a_read_of_a_sourced_file_fills_its_run_once() {
        use super::super::filemap::{FileObj, SOURCE_RUN};
        let m = mem();
        let run = SOURCE_RUN * PAGE_SIZE;
        let size = 2 * run + 100;
        let src = Arc::new(Pattern {
            read: std::sync::atomic::AtomicU64::new(0),
            size,
            fail: false,
        });
        let read = || src.read.load(std::sync::atomic::Ordering::Relaxed);
        let obj = FileObj::new(m.phys_arc(), m.allocator(), size, false);
        obj.set_source(Arc::clone(&src) as Arc<dyn crate::fs::PageSource>);
        let want =
            |off: u64, n: u64| -> Vec<u8> { (off..off + n).map(|i| (i % 251) as u8).collect() };
        // Not held, not to be filled: the caller reads it another way.
        let mut buf = [0u8; 64];
        assert_eq!(obj.read_held(10, &mut buf, false, 0), None);
        assert_eq!(read(), 0);
        // Filled: the whole first run comes in, once.
        assert_eq!(obj.read_held(10, &mut buf, true, 0), Some(64));
        assert_eq!(buf.to_vec(), want(10, 64));
        assert_eq!(read(), run);
        assert_eq!(obj.read_held(run - 32, &mut buf[..32], false, 0), Some(32));
        assert_eq!(buf[..32].to_vec(), want(run - 32, 32));
        assert_eq!(read(), run, "held pages are read without the source");
        // A read across two runs isn't filled; one past the end reads nothing.
        assert_eq!(obj.read_held(run - 8, &mut buf, true, 0), None);
        assert_eq!(read(), run);
        assert_eq!(obj.read_held(size, &mut buf, true, 0), Some(0));
        // The file's short last run: up to its end.
        assert_eq!(obj.read_held(2 * run + 90, &mut buf, true, 0), Some(10));
        assert_eq!(buf[..10].to_vec(), want(2 * run + 90, 10));
    }

    #[test]
    fn a_sourced_files_pages_outlive_its_object_for_the_next() {
        use super::super::filemap::{FileObj, SOURCE_RUN};
        use super::super::phys::KeepKey;
        let m = mem();
        let run = SOURCE_RUN * PAGE_SIZE;
        let size = run + 100;
        let src = Arc::new(Pattern {
            read: std::sync::atomic::AtomicU64::new(0),
            size,
            fail: false,
        });
        let read = || src.read.load(std::sync::atomic::Ordering::Relaxed);
        let key = |size| KeepKey {
            point: Arc::from("/pkg"),
            dev: 3,
            ino: 7,
            size,
            epoch: m.allocator().lock().unwrap().keep_epoch(),
        };
        let open = |dirty: bool| {
            let obj = FileObj::new(m.phys_arc(), m.allocator(), size, false);
            obj.set_source(Arc::clone(&src) as Arc<dyn crate::fs::PageSource>);
            obj.keep_as(key(size));
            if dirty {
                obj.mark_dirty();
            }
            obj
        };
        m.allocator().lock().unwrap().set_keep_cap(SOURCE_RUN);
        let mut buf = [0u8; 16];
        let obj = open(false);
        assert_eq!(obj.read_held(0, &mut buf, true, 0), Some(16));
        assert_eq!(read(), run);
        let used = m.allocator().lock().unwrap().alloc_count();
        drop(obj);
        assert_eq!(m.allocator().lock().unwrap().kept_pages(), SOURCE_RUN);
        assert_eq!(m.allocator().lock().unwrap().alloc_count(), used);
        // The next object of the file takes the pages up: no source read.
        let obj = open(true);
        assert_eq!(m.allocator().lock().unwrap().kept_pages(), 0);
        assert_eq!(obj.read_held(64, &mut buf, true, 0), Some(16));
        assert_eq!(buf[0], 64, "byte 64 of the pattern");
        assert_eq!(read(), run);
        // Pages a mapping could have stored into aren't kept.
        drop(obj);
        assert_eq!(m.allocator().lock().unwrap().kept_pages(), 0);
        assert_eq!(
            m.allocator().lock().unwrap().alloc_count(),
            used - SOURCE_RUN as usize
        );
        // Nor are those of an object without a source.
        let obj = FileObj::new(m.phys_arc(), m.allocator(), size, false);
        obj.keep_as(key(size));
        obj.write(0, b"x", 0).unwrap();
        drop(obj);
        assert_eq!(m.allocator().lock().unwrap().kept_pages(), 0);
    }

    #[test]
    fn a_failing_source_is_sigbus() {
        let mut m = mem();
        sourced_map(&mut m, 2 * PAGE_SIZE, 2, true);
        assert_eq!(m.file_fault(0x1_0000), FileFault::Bus);
        assert!(m.read_vec(0x1_0000, 4).is_err());
    }

    #[test]
    fn unmapped_access_faults() {
        let m = mem();
        assert_eq!(m.read_u32(0x1_0000), Err(MemError::Unmapped(0x1_0000)));
    }

    #[test]
    fn out_of_bounds_faults() {
        let m = mem();
        assert!(matches!(
            m.read_u32(0x9_0000),
            Err(MemError::OutOfBounds(_))
        ));
        assert!(matches!(
            m.read_u32(0x0_0000),
            Err(MemError::OutOfBounds(_))
        ));
    }

    /// A restored process keeps the vDSO image it had (an older nixvm's), in
    /// its children too; `execve` gives it this nixvm's again, and the
    /// machine's other processes never see it.
    #[test]
    fn a_carried_vdso_is_kept_by_fork_and_dropped_by_exec() {
        let mut m =
            GuestMemory::new_growable(DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE, 64 << 20, 64 << 20);
        let current = m.vdso_image();
        assert_eq!(&current[..4], b"\x7fELF");
        let free0 = m.allocator().lock().unwrap().free_count();
        let mut old = current.clone();
        old[PAGE_SIZE as usize - 1] = 0xAB; // an older nixvm's
        m.carry_vdso(&old).unwrap();
        assert_eq!(m.vdso_image(), old);
        assert_eq!(
            m.read_vec(ctrl::VDSO_VA + PAGE_SIZE - 1, 1).unwrap(),
            [0xAB]
        );
        assert!(m.can_exec(ctrl::VDSO_VA));
        // The same image again changes nothing.
        m.carry_vdso(&old).unwrap();
        let mut child = m.try_fork().unwrap();
        assert_eq!(
            child.read_vec(ctrl::VDSO_VA + PAGE_SIZE - 1, 1).unwrap(),
            [0xAB]
        );
        assert_eq!(
            m.read_vec(ctrl::VDSO_VA + PAGE_SIZE - 1, 1).unwrap(),
            [0xAB]
        );
        // Another space forked off and exec'd has the current one.
        child.exec_reset();
        assert_eq!(child.vdso_image(), current);
        assert_eq!(child.read_vec(ctrl::VDSO_VA, 4).unwrap(), b"\x7fELF");
        assert_eq!(
            child.read_vec(ctrl::VDSO_VA + PAGE_SIZE - 1, 1).unwrap(),
            [current[PAGE_SIZE as usize - 1]]
        );
        child.retire();
        drop(child);
        m.exec_reset();
        assert_eq!(m.vdso_image(), current);
        // The carried frame went back to the pool with the last mapping.
        let fa = m.allocator();
        let free = fa.lock().unwrap().free_count();
        assert!(free + 4 >= free0, "{free} free, {free0} before");
    }

    #[test]
    fn vdso_is_reachable_but_supervisor_control_pages_are_not() {
        // The vDSO/vvar sit in the control block *above* the flat extent (the
        // loader hands their address to libc via AT_SYSINFO_EHDR). A software
        // backend reaches memory through `check`, so those user pages must be
        // readable — the ELF header the guest parses starts with "\x7fELF".
        let m = mem();
        let ehdr = m.read_vec(ctrl::VDSO_VA, 4).expect("vDSO must be readable");
        assert_eq!(&ehdr, b"\x7fELF", "vDSO ELF magic at AT_SYSINFO_EHDR");
        assert!(m.can_exec(ctrl::VDSO_VA), "vDSO code page is executable");
        assert!(
            m.read_vec(ctrl::VVAR_VA, 8).is_ok(),
            "vvar page is readable"
        );
        // Supervisor-only control pages (GDT) stay unreachable from the guest.
        assert!(
            m.read_u32(ctrl::GDT_BASE).is_err(),
            "GDT is supervisor-only"
        );
    }

    #[test]
    fn map_then_read_write_roundtrip() {
        let mut m = mem();
        m.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        m.write_u64(0x1_0010, 0xdead_beef_cafe_babe).unwrap();
        assert_eq!(m.read_u64(0x1_0010).unwrap(), 0xdead_beef_cafe_babe);
    }

    #[test]
    fn write_to_readonly_faults_but_write_init_succeeds() {
        let mut m = mem();
        m.map(0x1_0000, PAGE_SIZE, Prot::rx()).unwrap();
        assert_eq!(
            m.write(0x1_0000, &[1, 2, 3]),
            Err(MemError::Protection {
                addr: 0x1_0000,
                needed: Prot::WRITE,
            })
        );
        m.write_init(0x1_0000, &[1, 2, 3]).unwrap();
        assert_eq!(m.read_vec(0x1_0000, 3).unwrap(), vec![1, 2, 3]);
    }

    #[test]
    fn cross_page_access_checks_every_page() {
        let mut m = mem();
        m.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        let boundary = 0x1_0000 + PAGE_SIZE - 8;
        assert!(matches!(
            m.read_u64(boundary + 4),
            Err(MemError::Unmapped(_))
        ));
        m.map(0x1_0000 + PAGE_SIZE, PAGE_SIZE, Prot::rw()).unwrap();
        m.write_u64(boundary + 4, 42).unwrap();
        assert_eq!(m.read_u64(boundary + 4).unwrap(), 42);
    }

    #[test]
    fn read_cstr_stops_at_nul() {
        let mut m = mem();
        m.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        m.write(0x1_0000, b"hi\0rest").unwrap();
        assert_eq!(m.read_cstr(0x1_0000, 64).unwrap(), b"hi");
    }

    #[test]
    fn protect_changes_access() {
        let mut m = mem();
        m.map(0x1_0000, PAGE_SIZE, Prot::READ).unwrap();
        assert!(m.write(0x1_0000, &[9]).is_err());
        m.protect(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        m.write(0x1_0000, &[9]).unwrap();
        assert_eq!(m.read_vec(0x1_0000, 1).unwrap(), vec![9]);
    }

    #[test]
    fn private_read_faults_share_zero_until_the_first_store() {
        let mut m = mem();
        let a = 0x1_0000;
        let b = a + PAGE_SIZE;
        m.map(a, PAGE_SIZE * 2, Prot::rw()).unwrap();
        assert!(m.demand_fault_for(a, false));
        assert!(m.demand_fault_for(b, false));
        let zero = m.snapshot_private_frame(a).unwrap();
        assert_eq!(m.snapshot_private_frame(b), Some(zero));
        assert!(m.cow_fault(a, true));
        m.write(a, &[23]).unwrap();
        assert_eq!(m.read_vec(b, 1).unwrap(), [0]);
        // A kernel write must also privatize the last zero mapping.
        m.write(b, &[42]).unwrap();
        assert_eq!(m.frame_refcount(zero), 0);
        assert_eq!(m.read_vec(a, 1).unwrap(), [23]);
        assert_eq!(m.read_vec(b, 1).unwrap(), [42]);
    }

    #[test]
    fn mapped_but_unwritten_reads_zero() {
        let mut m = mem();
        m.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        assert_eq!(m.read_vec(0x1_0000, 8).unwrap(), vec![0u8; 8]);
    }

    #[test]
    fn spanning_read_write_across_pages() {
        let mut m = mem();
        m.map(0x1_0000, 2 * PAGE_SIZE, Prot::rw()).unwrap();
        m.write(0x1_0000 + PAGE_SIZE, &[0xEE]).unwrap();
        let boundary = 0x1_0000 + PAGE_SIZE - 2;
        assert_eq!(
            m.read_vec(boundary, 4).unwrap(),
            vec![0x00, 0x00, 0xEE, 0x00]
        );
    }

    #[test]
    fn unmap_then_remap_reads_zero() {
        let mut m = mem();
        m.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        m.write(0x1_0000, &[0x77]).unwrap();
        m.unmap(0x1_0000, PAGE_SIZE).unwrap();
        assert!(m.read_vec(0x1_0000, 1).is_err(), "unmapped is inaccessible");
        m.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        assert_eq!(m.read_vec(0x1_0000, 1).unwrap(), vec![0], "remap is zeroed");
    }

    /// A mapping costs a guest nothing until it is touched, so a length that
    /// is mapped isn't yet one the host can afford to copy: `read_vec` has a
    /// bound of its own, the most one read or write transfers.
    #[test]
    fn read_vec_copies_no_more_than_the_largest_transfer() {
        let mut m = GuestMemory::new_split(DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE, 1 << 20);
        let at = 0x1_0000_0000;
        m.map(at, 4 << 30, Prot::READ).unwrap();
        assert!(matches!(
            m.read_vec(at, 0x7fff_f001),
            Err(MemError::Host(_))
        ));
        assert_eq!(m.read_vec(at, 0x1000).unwrap(), vec![0; 0x1000]);
        // What isn't mapped is still a fault, whatever its length.
        assert!(!matches!(
            m.read_vec(at + (4 << 30) - 0x1000, 0x7fff_f001),
            Err(MemError::Host(_)) | Ok(_)
        ));
    }

    /// What a guest may ask of a reservation of all its address space, a
    /// terabyte that cost it one `mmap`: a new protection, advice that
    /// drops its pages or sets what a fork does with them, a lock on what
    /// is mapped, a move, a fork, its list of regions, its snapshot runs.
    /// Each costs the pages that are there (three, here) and the 16 MiB
    /// slots of the range, and no table grows a chunk for the pages it
    /// only covers. A page at a time each took a debug build the better
    /// part of a minute, and `MADV_DONTFORK` and the move gigabytes of
    /// host memory for their per-page lists.
    #[test]
    fn range_operations_on_a_reservation_cost_what_is_there() {
        let mut m = GuestMemory::new_split(DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE, 4 << 20);
        let (lo, len) = (0x1_0000_0000u64, 1 << 39);
        let pages = [lo, lo + (1 << 30) + 5 * PAGE_SIZE, lo + len - PAGE_SIZE];
        let tables = |m: &GuestMemory| {
            m.mapped.chunks()
                + m.prot.chunks()
                + m.file_backed.chunks()
                + m.shared_anon.chunks()
                + m.fork_policy.chunks()
        };
        // (In CPU time: on the clock it is the host's load that is measured.)
        let t0 = crate::clock::now_cpu_thread();
        m.map(lo, len, Prot::READ).unwrap();
        // One chunk for each table that holds something other than its
        // default: `mapped` and `prot` (shared by all of their slots).
        assert_eq!(tables(&m), 2);
        m.protect(lo, len, Prot::rw()).unwrap();
        for (i, at) in pages.iter().enumerate() {
            m.write(*at, &[i as u8 + 1]).unwrap();
        }
        // (A page written is no table's entry: the tables still share.)
        assert_eq!(tables(&m), 2);
        let used = |m: &GuestMemory| m.allocator().lock().unwrap().alloc_count();
        let touched = used(&m);

        // mprotect: the leaves follow, and a hole is the error after the
        // pages before it took the protection.
        m.protect(lo, len, Prot::READ).unwrap();
        assert!(m.write(pages[1], &[9]).is_err());
        assert_eq!(m.read_vec(pages[1], 1).unwrap(), [2]);
        assert!(!m.access_allowed(pages[1], true, false));
        m.protect(lo, len, Prot::rw()).unwrap();
        assert_eq!(m.page_prot(pages[2]), Some(Prot::rw()));
        assert!(matches!(
            m.protect(lo - PAGE_SIZE, len, Prot::rw()),
            Err(MemError::Unmapped(a)) if a == lo - PAGE_SIZE
        ));
        assert!(matches!(
            m.protect(lo, len + PAGE_SIZE, Prot::READ),
            Err(MemError::Unmapped(a)) if a == lo + len
        ));
        assert_eq!(m.page_prot(pages[0]), Some(Prot::READ));
        m.protect(lo, len, Prot::rw()).unwrap();

        // The searches the system calls make of a range.
        assert_eq!(m.first_unmapped(lo, lo + len), None);
        assert_eq!(m.first_unmapped(lo, lo + len + PAGE_SIZE), Some(lo + len));
        assert_eq!(m.first_mapped(0, lo + len), Some(lo));
        assert_eq!(m.first_mapped(lo + len, DEFAULT_GUEST_VSIZE), None);
        assert_eq!(
            m.first_prot(lo, lo + len, |p| !p.contains(Prot::WRITE)),
            None
        );
        assert!(m.range_unmapped(lo + len, DEFAULT_GUEST_VSIZE));
        assert!(!m.range_unmapped(0, DEFAULT_GUEST_VSIZE));
        assert_eq!(m.resident_pages(lo, lo + len), pages);
        let mut some = [9u8; 8];
        m.residency(pages[1] - 2 * PAGE_SIZE, &mut some);
        assert_eq!(some, [0, 0, 1, 0, 0, 0, 0, 0]);

        // mlockall, /proc/<pid>/maps, a snapshot's runs.
        m.lock_all(true, false);
        assert_eq!(m.locked_bytes(), len);
        m.unlock_all();
        assert_eq!(m.regions().len(), 1);
        assert_eq!(m.snapshot_runs().unwrap().len(), 1);

        // MADV_DONTNEED drops the frames there are.
        m.discard(lo, len).unwrap();
        assert!(used(&m) < touched);
        assert_eq!(m.read_vec(pages[1], 1).unwrap(), [0]);
        for (i, at) in pages.iter().enumerate() {
            m.write(*at, &[i as u8 + 1]).unwrap();
        }

        // MADV_WIPEONFORK and MADV_DONTFORK over all of it, and forks.
        m.set_fork_policy(lo, len, FORK_WIPE).unwrap();
        m.set_fork_policy(lo, 1 << 30, FORK_DONT).unwrap();
        assert_eq!(m.snapshot_policies().fork.len(), 2);
        let mut child = m.fork();
        assert!(child.read_vec(pages[0], 1).is_err(), "DONTFORK: not there");
        assert_eq!(child.read_vec(pages[1], 1).unwrap(), [0], "WIPEONFORK");
        assert_eq!(child.mapped_bytes(), len - (1 << 30));
        assert_eq!(m.read_vec(pages[1], 1).unwrap(), [2]);
        child.retire();
        m.set_fork_policy(lo, len, 0).unwrap();
        assert_eq!(m.snapshot_policies().fork, []);
        let mut child = m.fork();
        assert_eq!(child.read_vec(pages[2], 1).unwrap(), [3]);
        child.retire();

        // mremap's move, down by a gigabyte (the ranges don't overlap: the
        // move is of the first 2 GiB), and one that leaves the old range.
        let to = lo + len;
        m.move_range(lo, to, 2 << 30, false).unwrap();
        assert_eq!(m.read_vec(to, 1).unwrap(), [1]);
        assert_eq!(m.read_vec(to + (1 << 30) + 5 * PAGE_SIZE, 1).unwrap(), [2]);
        assert!(m.read_vec(lo, 1).is_err());
        assert_eq!(m.mapped_bytes(), len);
        m.move_range(to, lo, 2 << 30, true).unwrap();
        assert_eq!(m.read_vec(lo, 1).unwrap(), [1]);
        assert_eq!(m.read_vec(to, 1).unwrap(), [0], "left mapped, and empty");
        assert_eq!(m.mapped_bytes(), len + (2 << 30));

        // No table holds a chunk of its own for any of it.
        assert!(tables(&m) <= 4, "{}", tables(&m));
        assert!(
            crate::clock::now_cpu_thread().saturating_sub(t0) < std::time::Duration::from_secs(10),
            "{:?}",
            crate::clock::now_cpu_thread().saturating_sub(t0)
        );
    }

    /// A guest may unmap its whole address space, a terabyte of it. That
    /// costs what is mapped there: no per-page table grows a chunk for the
    /// pages that weren't (a gigabyte of them, written a page at a time),
    /// and what was mapped is gone, its tables' chunks with it.
    #[test]
    fn unmap_of_the_whole_address_space_writes_no_tables() {
        let mut m = GuestMemory::new_split(DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE, 1 << 20);
        let (lo, hi) = (0x1_0000, 0x80_0000_0000);
        for at in [lo, hi] {
            m.map(at, 2 * PAGE_SIZE, Prot::rw()).unwrap();
            m.write(at, &[0x77]).unwrap();
        }
        m.set_locked(lo, PAGE_SIZE, true);
        let tables = |m: &GuestMemory| {
            [
                m.mapped.chunks(),
                m.prot.chunks(),
                m.file_backed.chunks(),
                m.shared_anon.chunks(),
            ]
        };
        assert_eq!(tables(&m)[..2], [2, 2]);
        let used = |m: &GuestMemory| m.allocator().lock().unwrap().alloc_count();
        let before = used(&m);
        // (In CPU time: on the clock it is the host's load that is measured.)
        let t0 = crate::clock::now_cpu_thread();
        m.unmap(DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE).unwrap();
        assert_eq!(
            tables(&m),
            [0; 4],
            "nothing is mapped: no table holds a chunk"
        );
        assert_eq!(m.mapped_bytes(), 0);
        assert_eq!(m.locked_bytes(), 0);
        assert!(used(&m) < before, "the pages' frames went back to the pool");
        for at in [lo, hi] {
            assert!(m.read_vec(at, 1).is_err(), "{at:#x} is unmapped");
        }
        // (A page at a time, this took most of a minute in a debug build.)
        assert!(
            crate::clock::now_cpu_thread().saturating_sub(t0) < std::time::Duration::from_secs(5),
            "{:?}",
            crate::clock::now_cpu_thread().saturating_sub(t0)
        );
        // And a range in the middle takes just its pages.
        m.map(lo, 4 * PAGE_SIZE, Prot::rw()).unwrap();
        m.write(lo + 3 * PAGE_SIZE, &[0x55]).unwrap();
        m.unmap(lo + PAGE_SIZE, 2 * PAGE_SIZE).unwrap();
        assert_eq!(m.mapped_bytes(), 2 * PAGE_SIZE);
        assert!(m.read_vec(lo + PAGE_SIZE, 1).is_err());
        assert!(m.read_vec(lo + 2 * PAGE_SIZE, 1).is_err());
        assert_eq!(m.read_vec(lo + 3 * PAGE_SIZE, 1).unwrap(), [0x55]);
        assert_eq!(m.read_vec(lo, 1).unwrap(), [0]);
    }

    #[test]
    fn fork_isolates_parent_and_child_both_directions() {
        let mut parent = mem();
        parent.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        parent.write(0x1_0000, &[0xAA]).unwrap();
        let mut child = parent.fork();
        assert_eq!(child.read_vec(0x1_0000, 1).unwrap(), vec![0xAA]);
        parent.write(0x1_0000, &[0xBB]).unwrap();
        child.write(0x1_0000, &[0xCC]).unwrap();
        assert_eq!(parent.read_vec(0x1_0000, 1).unwrap(), vec![0xBB]);
        assert_eq!(child.read_vec(0x1_0000, 1).unwrap(), vec![0xCC]);
    }

    #[test]
    fn fork_copies_only_mapped_pages() {
        let mut parent = mem();
        parent.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        parent
            .map(0x1_0000 + 2 * PAGE_SIZE, PAGE_SIZE, Prot::rw())
            .unwrap();
        parent.write(0x1_0000, &[1]).unwrap();
        parent.write(0x1_0000 + 2 * PAGE_SIZE, &[2]).unwrap();
        let child = parent.fork();
        assert_eq!(child.read_vec(0x1_0000, 1).unwrap(), vec![1]);
        assert_eq!(
            child.read_vec(0x1_0000 + 2 * PAGE_SIZE, 1).unwrap(),
            vec![2]
        );
        assert!(child.read_vec(0x1_0000 + PAGE_SIZE, 1).is_err());
    }

    #[test]
    fn write_trap_matches_write_and_cow_fault_privatizes() {
        let mut m = mem();
        m.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        m.write_trap(0x1_0000, &[0x5A]).unwrap();
        assert_eq!(m.read_vec(0x1_0000, 1).unwrap(), vec![0x5A]);
        // A write to genuinely read-only memory is a real fault (not CoW).
        m.protect(0x1_0000, PAGE_SIZE, Prot::READ).unwrap();
        assert!(m.write_trap(0x1_0000, &[0]).is_err());
        assert!(
            !m.cow_fault(0x1_0000, true),
            "read-only page is a genuine fault"
        );
    }

    #[test]
    fn fork_policies_wipe_or_drop_pages_in_the_child_only() {
        let mut m = mem();
        m.map(0x1_0000, 3 * PAGE_SIZE, Prot::rw()).unwrap();
        for i in 0..3 {
            m.write_u64(0x1_0000 + i * PAGE_SIZE, 0x1111 * (i + 1))
                .unwrap();
        }
        m.set_fork_policy(0x1_0000, PAGE_SIZE, FORK_WIPE).unwrap();
        m.set_fork_policy(0x1_0000 + PAGE_SIZE, PAGE_SIZE, FORK_DONT)
            .unwrap();
        assert!(
            m.set_fork_policy(0x1_0000 + 9 * PAGE_SIZE, PAGE_SIZE, FORK_DONT)
                .is_err()
        );
        let mut child = m.fork();
        // WIPEONFORK: zero in the child, intact in the parent (still writable).
        assert_eq!(child.read_u64(0x1_0000).unwrap(), 0);
        assert_eq!(m.read_u64(0x1_0000).unwrap(), 0x1111);
        m.write_u64(0x1_0000, 7).unwrap();
        // DONTFORK: absent from the child.
        assert!(child.read_u64(0x1_0000 + PAGE_SIZE).is_err());
        assert_eq!(m.read_u64(0x1_0000 + PAGE_SIZE).unwrap(), 0x2222);
        // An ordinary page is inherited.
        assert_eq!(child.read_u64(0x1_0000 + 2 * PAGE_SIZE).unwrap(), 0x3333);
        child.retire();
    }

    /// A policy covers a range however large, and a mapping made over part
    /// of it (or an unmapping) takes only that part's policy away.
    #[test]
    fn a_fork_policy_ends_where_a_new_mapping_replaces_the_range() {
        let mut m = mem();
        let at = |i: u64| 0x1_0000 + i * PAGE_SIZE;
        m.map(at(0), 8 * PAGE_SIZE, Prot::rw()).unwrap();
        for i in 0..8 {
            m.write_u64(at(i), 0x100 + i).unwrap();
        }
        m.set_fork_policy(at(0), 8 * PAGE_SIZE, FORK_DONT).unwrap();
        // A new mapping over two of the pages, and one unmapped and mapped
        // again: fresh mappings, inherited like any other.
        m.map(at(2), 2 * PAGE_SIZE, Prot::rw()).unwrap();
        m.write_u64(at(3), 0x333).unwrap();
        m.unmap(at(5), PAGE_SIZE).unwrap();
        m.map(at(5), PAGE_SIZE, Prot::rw()).unwrap();
        let advised: Vec<u64> = m
            .snapshot_policies()
            .fork
            .iter()
            .flat_map(|&(start, end, _)| (start..end).step_by(PAGE_SIZE as usize))
            .collect();
        assert_eq!(advised, [at(0), at(1), at(4), at(6), at(7)]);
        let mut child = m.fork();
        for i in [0, 1, 4, 6, 7] {
            assert!(child.read_u64(at(i)).is_err(), "page {i} is DONTFORK");
            assert_eq!(m.read_u64(at(i)).unwrap(), 0x100 + i);
        }
        assert_eq!(child.read_u64(at(2)).unwrap(), 0);
        assert_eq!(child.read_u64(at(3)).unwrap(), 0x333);
        assert_eq!(child.read_u64(at(5)).unwrap(), 0);
        child.retire();
    }

    #[test]
    fn fork_and_retire_in_a_loop_leaks_no_frames() {
        let mut parent = mem();
        parent.map(0x1_0000, 4 * PAGE_SIZE, Prot::rw()).unwrap();
        parent.write_u64(0x1_0000, 1).unwrap();
        // The first pass settles the parent into copy-on-write shape.
        let mut first = parent.fork();
        first.retire();
        let settled = parent.frames_in_use();
        for _ in 0..50 {
            let mut child = parent.fork();
            child.write_u64(0x1_0000, 2).unwrap();
            child.retire();
            assert_eq!(parent.frames_in_use(), settled);
        }
        assert_eq!(parent.read_u64(0x1_0000).unwrap(), 1);
    }

    #[test]
    fn a_retired_space_finds_nothing_and_refuses_new_pages() {
        let mut m = mem();
        m.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        m.write_u64(0x1_0000, 1).unwrap();
        m.retire();
        assert!(m.read_u64(0x1_0000).is_err());
        assert!(m.write_u64(0x1_0000, 1).is_err());
    }

    #[test]
    fn a_fork_that_does_not_fit_in_the_pool_fails_and_changes_nothing() {
        let mut parent = GuestMemory::new(0x1_0000, 4 * 1024 * PAGE_SIZE);
        parent.map(0x1_0000, 16 * PAGE_SIZE, Prot::rw()).unwrap();
        parent.write_u64(0x1_0000, 7).unwrap();
        // Hold every frame the allocator will hand out.
        let held: Vec<u64> = {
            let mut fa = parent.fa.lock().unwrap();
            std::iter::from_fn(|| fa.alloc(&parent.phys)).collect()
        };
        let before = parent.frames_in_use();
        assert!(parent.try_fork().is_none());
        assert_eq!(parent.frames_in_use(), before);
        assert_eq!(parent.read_u64(0x1_0000).unwrap(), 7);
        // A write that would need a new frame fails too, rather than panicking,
        // and tearing the space down still works with the pool this full.
        assert!(parent.write_u64(0x1_0000 + PAGE_SIZE, 1).is_err());
        parent.release_frames(&held);
        assert!(parent.try_fork().is_some());
    }

    #[test]
    fn copy_on_write_with_no_frame_left_fails_without_touching_the_shared_page() {
        let mut parent = GuestMemory::new(0x1_0000, 4 * 1024 * PAGE_SIZE);
        parent.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        parent.write_u64(0x1_0000, 7).unwrap();
        let mut child = parent.fork();
        let held: Vec<u64> = {
            let mut fa = parent.fa.lock().unwrap();
            std::iter::from_fn(|| fa.alloc(&parent.phys)).collect()
        };
        // The error names the page (an interpreter reports the fault there)
        // and the pool remembers running dry: the kernel's cue for an
        // out-of-memory kill rather than a segfault.
        let _ = child.take_exhausted();
        assert_eq!(
            child.write_u64(0x1_0008, 99),
            Err(MemError::NoMemory(0x1_0000))
        );
        assert!(child.take_exhausted());
        assert!(!child.take_exhausted(), "taken once");
        assert!(!child.cow_fault(0x1_0000, true), "reported, not retried");
        assert!(child.take_exhausted());
        assert_eq!(parent.read_u64(0x1_0000).unwrap(), 7);
        parent.release_frames(&held);
        child.write_u64(0x1_0000, 99).unwrap();
        assert_eq!(parent.read_u64(0x1_0000).unwrap(), 7);
    }

    #[test]
    fn exec_reset_returns_frames_to_the_pool() {
        let mut m = mem();
        let baseline = m.frames_in_use(); // empty space: PML4 + control-block tables
        // Touch several pages so real data frames are allocated (demand-paged).
        m.map(0x1_0000, 8 * PAGE_SIZE, Prot::rw()).unwrap();
        for i in 0..8 {
            m.write_u64(0x1_0000 + i * PAGE_SIZE, 0xdead).unwrap();
        }
        assert!(
            m.frames_in_use() > baseline,
            "touched pages consumed frames"
        );
        // execve must return every data + table frame the process held.
        m.exec_reset();
        assert_eq!(
            m.frames_in_use(),
            baseline,
            "exec_reset returned all frames"
        );
    }

    /// A shared mapping costs nothing until it is touched, and a fork hands
    /// on the pages that were: the ones on either side of 64 GiB of it that
    /// nothing touched are still the parent's and the child's both.
    #[test]
    fn fork_shares_the_touched_pages_around_a_shared_reservation() {
        let mut parent = GuestMemory::new_split(DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE, 1 << 20);
        let (at, len) = (0x1_0000_0000u64, 64u64 << 30);
        let reservation = FileMap {
            obj: None,
            pgoff: 0,
            shared: true,
            maywrite: true,
            name: "reserved".into(),
            dev: 0,
            ino: 0,
            file: None,
        };
        parent.map_file(at, len, Prot::NONE, reservation).unwrap();
        let touched = [at - PAGE_SIZE, at + len];
        for va in touched {
            parent.map_shared_anon(va, PAGE_SIZE, Prot::rw()).unwrap();
            parent.write_u64(va, 100).unwrap();
        }
        let mut child = parent.fork();
        for va in touched {
            child.write_u64(va, 999).unwrap();
            assert_eq!(parent.read_u64(va).unwrap(), 999, "{va:#x}");
            parent.write_u64(va, 42).unwrap();
            assert_eq!(child.read_u64(va).unwrap(), 42, "{va:#x}");
        }
    }

    #[test]
    fn shared_anon_pages_are_visible_across_fork() {
        let mut parent = mem();
        // A MAP_SHARED|ANON page and an ordinary (private/COW) page.
        parent
            .map_shared_anon(0x1_0000, PAGE_SIZE, Prot::rw())
            .unwrap();
        parent.map(0x1_1000, PAGE_SIZE, Prot::rw()).unwrap();
        parent.write_u64(0x1_0000, 100).unwrap();
        parent.write_u64(0x1_1000, 100).unwrap();

        let mut child = parent.fork();
        child.write_u64(0x1_0000, 999).unwrap();
        child.write_u64(0x1_1000, 999).unwrap();

        // The shared-anon page reflects the child's write; the private page stays
        // copy-on-write isolated.
        assert_eq!(
            parent.read_u64(0x1_0000).unwrap(),
            999,
            "shared-anon visible across fork"
        );
        assert_eq!(
            parent.read_u64(0x1_1000).unwrap(),
            100,
            "private page stays COW-isolated"
        );

        // Sharing is bidirectional: the parent's write is visible to the child.
        parent.write_u64(0x1_0000, 42).unwrap();
        assert_eq!(
            child.read_u64(0x1_0000).unwrap(),
            42,
            "shared-anon is bidirectional"
        );
    }

    #[test]
    fn exec_reset_clears_mappings_and_reuses_pool() {
        let mut m = mem();
        m.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        m.write(0x1_0000, &[0x11]).unwrap();
        let old_cr3 = m.cr3();
        m.exec_reset();
        assert_ne!(m.cr3(), old_cr3, "execve installs fresh page tables");
        assert!(m.read_vec(0x1_0000, 1).is_err(), "old mapping is gone");
        m.map(0x1_0000, PAGE_SIZE, Prot::rw()).unwrap();
        assert_eq!(m.read_vec(0x1_0000, 1).unwrap(), vec![0], "fresh zero page");
    }

    #[test]
    fn switching_to_arm64_tables_keeps_the_contents() {
        use crate::abi::Arch;
        let base = 0x1_0000;
        let mut m = GuestMemory::new(base, 64 * PAGE_SIZE);
        m.map(base, 4 * PAGE_SIZE, Prot::rw()).unwrap();
        m.write_init(base + 0x10, b"before").unwrap();
        assert_eq!(m.page_table_format(), PtFormat::X86_64);
        m.set_guest_arch(Arch::Aarch64).unwrap();
        assert_eq!(m.page_table_format(), PtFormat::Aarch64);
        assert_ne!(m.phys_base(), 0);
        assert_eq!(m.read_vec(base + 0x10, 6).unwrap(), b"before");
        m.write(base + 2 * PAGE_SIZE, b"after").unwrap();
        assert_eq!(m.read_vec(base + 2 * PAGE_SIZE, 5).unwrap(), b"after");
        // Copy-on-write still works in the new format.
        let mut child = m.fork();
        child.write(base + 0x10, b"child!").unwrap();
        assert_eq!(m.read_vec(base + 0x10, 6).unwrap(), b"before");
        assert_eq!(child.read_vec(base + 0x10, 6).unwrap(), b"child!");
        assert!(
            m.set_guest_arch(Arch::X86_64).is_err(),
            "a shared pool keeps its format"
        );
        m.set_guest_arch(Arch::Aarch64).unwrap(); // no change is fine
    }
}
