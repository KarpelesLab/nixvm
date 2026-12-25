//! AArch32 tasks on rsemu's A-profile core: a 32-bit ARM (`EM_ARM`) program
//! in an aarch64 task ([`Vcpu::set_aarch32`](crate::vcpu::Vcpu::set_aarch32)).
//!
//! The core is a Cortex-A53 in AArch32 state (`Config::CORTEX_A53_A32_SIMD`):
//! ARMv8-A's A32 and T32 instruction sets with Advanced SIMD (NEON), a
//! VFPv4-D32 unit, integer divide, and ARMv8's acquire/release loads and
//! stores (`lda`, `stl`, `ldaex`, `stlex`) and scalar floating-point additions
//! (`vsel`, `vrint*`, `vmaxnm`, `vcvta`...) — what an armhf (and, as a
//! superset, armv6) userland runs on, and what Linux/arm64 shows a 32-bit
//! task — with the CRC32 instructions and the Cryptographic Extension (AES,
//! SHA-1, SHA-256, `vmull.p64`), which `AT_HWCAP2` names. It runs in
//! User mode with the level-3 exit mask armed (`SVC`, aborts, Undefined
//! Instruction, `BKPT`), so it never vectors.
//!
//! # Memory
//!
//! The process's page tables are the same arm64 tables the AArch64 path (and
//! Hypervisor.framework) walks, built in nixvm's physical pool; the core walks
//! them through [`Tables`], a nixvm [`Mmu`] that reads the descriptors
//! straight from the pool: 32-bit virtual addresses are `TTBR0` addresses
//! with a zero top, a leaf grants EL0 access with `AP[1]`, writes unless
//! `AP[2]`, execution unless `UXN`. A missing entry is a translation fault, a
//! denied access a permission fault; the core leaves with the address and the
//! access kind, which become [`Exit::MemFault`] (an instruction fetch is a
//! read, as on the AArch64 path).
//!
//! The walk answers with a physical address in the core's own address space,
//! which every AArch32 vcpu over one pool shares ([`Pool32`]): the pool is
//! mapped there as host RAM from address zero, so a physical address is a
//! pool offset and a load, a store or a fetch is the core's direct RAM access
//! (no call back into nixvm per access, which is where half of an AArch32
//! guest's time used to go).
//!
//! The A-profile core's physical addresses are 32 bits wide, and nixvm's pool
//! may be larger than that (8 GiB by default). Pool offsets below
//! [`Layout::low`] (3.75 GiB) are the RAM mapping; a frame above it is
//! reached through the *high window*, the last 256 MiB of the core's physical
//! space: an I/O region ([`High`]) whose pages are assigned to high frames as
//! the walk meets them. When every page of the window is assigned, the vcpu
//! that needs one more waits for the others to leave their cores, empties the
//! window and has every core drop its TLB ([`High::recycle`]). The frame
//! allocator hands out the lowest frames first, so the window only sees use
//! once a guest holds more than 3.75 GiB.
//!
//! The TLB is flushed through [`Mmu::regime_stamp`]: when the vcpu sees the
//! address space change (root table, incarnation, [`GuestMemory::tlb_generation`](crate::vcpu::GuestMemory::tlb_generation),
//! [`Vcpu::flush_tlb`](crate::vcpu::Vcpu::flush_tlb)), it moves the stamp, and
//! the core drops its TLB at the next instruction; the walk's own leaf cache
//! is keyed by the same stamp.
//!
//! # Exclusives
//!
//! `LDREX`/`STREX` are the core's: every core over the pool holds a slot in
//! the shared address space's exclusive monitor, which any store into the
//! space breaks, and a store-exclusive to RAM is a compare-exchange against
//! what the load-exclusive read, made under the same guard as other cores'
//! plain stores — so two threads on two host threads cannot both pass, and a
//! plain store cannot be lost under a store-exclusive. In the high window
//! (a device region to the core) store-exclusives are still serialized
//! against each other and broken by other cores' stores, without the
//! compare-exchange.
//!
//! What nixvm adds is [`Port`], a per-core flag behind the core's
//! global-monitor seam: Linux clears the monitor on every return to user
//! mode, the core has no call for that, so a load-exclusive raises the flag,
//! a store-exclusive needs it, and the kernel taking over ([`A32::left`])
//! lowers it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock, Weak};

use rsemu_core::error::BusError;
use rsemu_core::exec::{Access, Exit as CoreExit, ExitMask, ExitReason, ExitingCore};
use rsemu_core::space::{
    AccessConstraints, AddressSpace, MemAttrs, MemOps, MemResult, RamStore, Region, RequesterId,
};
use rsemu_cpu_arm::aprofile::cp::{
    AccessKind, Fault, Mmu, Pa, PhysMem as DescriptorMem, Regime, Va,
};
use rsemu_cpu_arm::aprofile::monitor::GlobalMonitor;
use rsemu_cpu_arm::aprofile::vfp::VfpRegs;
use rsemu_cpu_arm::aprofile::{Arm, Config, fault_detail, psr};

use super::Engine;
use crate::vcpu::phys::PhysMem;
use crate::vcpu::{Exit, VcpuError};

/// arm64 descriptor bits (DDI 0487 D8.3), as `pagetable` builds them.
mod desc {
    /// Valid.
    pub const VALID: u64 = 1;
    /// A table (levels 0–2) or page (level 3) descriptor, not a block.
    pub const TABLE: u64 = 1 << 1;
    /// `AP[1]`: EL0 may access.
    pub const AP_EL0: u64 = 1 << 6;
    /// `AP[2]`: read-only.
    pub const AP_RO: u64 = 1 << 7;
    /// The access flag.
    pub const AF: u64 = 1 << 10;
    /// Unprivileged execute-never.
    pub const UXN: u64 = 1 << 54;
    /// The output address.
    pub const ADDR: u64 = 0x0000_ffff_ffff_f000;
}

/// What the leaf cache keeps of a leaf beside its frame (low bits).
mod perm {
    pub const USER: u64 = 1;
    pub const WRITE: u64 = 1 << 1;
    pub const EXEC: u64 = 1 << 2;
    pub const AF: u64 = 1 << 3;
    pub const ALL: u64 = 0xf;
}

/// Entries in the walk's leaf cache (a power of two): 16 MiB of guest memory
/// at 4 KiB pages.
const CACHE: usize = 4096;

const PAGE: u32 = 4096;

/// A cache line's key when it holds nothing.
const EMPTY: u64 = u64::MAX;

/// How a pool is laid out in the core's 4 GiB of physical addresses.
#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    /// Pool offsets below this are RAM at the same physical address.
    pub low: u64,
    /// Pages in the high window, which ends at 4 GiB.
    pub slots: usize,
}

impl Default for Layout {
    fn default() -> Self {
        const HIGH: u64 = 256 << 20;
        Self {
            low: (1 << 32) - HIGH,
            slots: (HIGH / u64::from(PAGE)) as usize,
        }
    }
}

/// The high window: the pages at the top of the core's physical space, each
/// standing for one pool frame above [`Layout::low`].
#[derive(Debug)]
struct High {
    phys: Arc<PhysMem>,
    /// The physical address of the first page.
    base: u64,
    /// Each page's frame (a pool offset) with bit 0 set, or zero.
    frames: Box<[AtomicU64]>,
    /// The page each assigned frame has.
    pages: Mutex<HashMap<u64, u32>>,
    /// Moved when the window is emptied: every physical address in it means
    /// another frame from then on.
    epoch: AtomicU64,
    /// Held shared by a core while it runs, exclusively to empty the window.
    gate: RwLock<()>,
}

impl High {
    fn new(phys: Arc<PhysMem>, slots: usize) -> Self {
        Self {
            phys,
            base: (1 << 32) - slots as u64 * u64::from(PAGE),
            frames: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            pages: Mutex::new(HashMap::new()),
            epoch: AtomicU64::new(0),
            gate: RwLock::new(()),
        }
    }

    /// The physical address of `frame`'s page, assigning one if it has none;
    /// `None` when the window is full.
    fn page(&self, frame: u64) -> Option<u64> {
        let mut pages = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
        let slot = if let Some(&slot) = pages.get(&frame) {
            slot
        } else {
            let slot = pages.len();
            self.frames.get(slot)?.store(frame | 1, Ordering::Release);
            pages.insert(frame, slot as u32);
            slot as u32
        };
        Some(self.base + u64::from(slot) * u64::from(PAGE))
    }

    /// Empty a full window, once no core is running: every core then drops
    /// its TLB (and its reservation) before it runs again, see
    /// [`A32::gated`].
    fn recycle(&self) {
        let _stopped = self.gate.write().unwrap_or_else(PoisonError::into_inner);
        let mut pages = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
        if pages.len() < self.frames.len() {
            // Another vcpu got here first.
            return;
        }
        pages.clear();
        for frame in &*self.frames {
            frame.store(0, Ordering::Release);
        }
        self.epoch.fetch_add(1, Ordering::Release);
    }

    /// Run `f` over the pool pieces of the window's `[offset, offset + len)`.
    fn each_piece(
        &self,
        offset: u64,
        len: usize,
        mut f: impl FnMut(u64, usize, usize),
    ) -> MemResult {
        let mut done = 0usize;
        while done < len {
            let at = offset + done as u64;
            let frame = usize::try_from(at / u64::from(PAGE))
                .ok()
                .and_then(|slot| self.frames.get(slot))
                .map_or(0, |f| f.load(Ordering::Acquire));
            if frame == 0 {
                return Err(BusError::Unassigned);
            }
            let within = at % u64::from(PAGE);
            let n = ((u64::from(PAGE) - within) as usize).min(len - done);
            f((frame & !1) + within, done, n);
            done += n;
        }
        Ok(())
    }
}

impl MemOps for High {
    fn read(&self, offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        self.each_piece(offset, dst.len(), |pa, at, n| {
            self.phys.read(pa, &mut dst[at..at + n]);
        })
    }

    fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        self.each_piece(offset, src.len(), |pa, at, n| {
            self.phys.write(pa, &src[at..at + n]);
        })
    }

    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::ANY
    }

    fn steady_read(&self, _offset: u64, _len: u64) -> bool {
        true
    }

    fn plain_write(&self, _offset: u64, _len: u64) -> bool {
        true
    }
}

/// One pool as the A-profile cores over it see it: the address space they
/// all attach to.
#[derive(Debug)]
pub(super) struct Pool32 {
    // Drop the mapping before its backing allocation.
    space: Arc<AddressSpace>,
    /// Pool offsets below this are RAM at the same physical address.
    low: u64,
    /// The window the rest of the pool is reached through, if there is more.
    high: Option<Arc<High>>,
    phys: Arc<PhysMem>,
}

impl Pool32 {
    fn new(phys: Arc<PhysMem>, layout: Layout) -> Result<Self, VcpuError> {
        let fail = |e| VcpuError::Backend(format!("rsemu: mapping the a32 pool: {e}"));
        let len = phys.len() as u64;
        let low = len.min(layout.low) & !u64::from(PAGE - 1);
        let space = AddressSpace::new("nixvm-a32", 32);
        // SAFETY: as in `bridge::Pool::new`: PhysMem owns a fixed raw
        // allocation of at least this length, the region reaches it through
        // raw pointers and atomics, and every core attached to the space
        // holds this `Pool32` (through its `Tables`) and is dropped first.
        let store = unsafe { RamStore::from_host(phys.as_ptr(), low) };
        space
            .topology()
            .map(Region::ram("nixvm-a32-pool", Arc::new(store)), 0)
            .map_err(fail)?;
        let high = if len > low {
            let high = Arc::new(High::new(Arc::clone(&phys), layout.slots));
            if high.base < low {
                return Err(VcpuError::Backend(
                    "rsemu: the a32 high window overlaps the pool".into(),
                ));
            }
            let region = Region::io(
                "nixvm-a32-high",
                layout.slots as u64 * u64::from(PAGE),
                Arc::clone(&high) as Arc<dyn MemOps>,
            );
            space.topology().map(region, high.base).map_err(fail)?;
            Some(high)
        } else {
            None
        };
        Ok(Self {
            space: Arc::new(space),
            low,
            high,
            phys,
        })
    }
}

/// The [`Pool32`] of every pool this backend's AArch32 vcpus run on (one,
/// outside tests and handoffs).
#[derive(Debug, Default)]
pub(super) struct Pools {
    layout: Layout,
    live: Mutex<Vec<Weak<Pool32>>>,
}

impl Pools {
    /// With another layout than the default.
    #[cfg(test)]
    pub(super) fn with_layout(layout: Layout) -> Self {
        Self {
            layout,
            live: Mutex::default(),
        }
    }

    /// The address space the cores over `phys` share.
    fn of(&self, phys: &Arc<PhysMem>) -> Result<Arc<Pool32>, VcpuError> {
        let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
        live.retain(|pool| pool.strong_count() > 0);
        if let Some(pool) = live
            .iter()
            .filter_map(Weak::upgrade)
            .find(|pool| Arc::ptr_eq(&pool.phys, phys))
        {
            return Ok(pool);
        }
        let pool = Arc::new(Pool32::new(Arc::clone(phys), self.layout)?);
        live.push(Arc::downgrade(&pool));
        Ok(pool)
    }
}

/// One process's arm64 page tables, as the A-profile core's MMU.
#[derive(Debug)]
pub(super) struct Tables {
    /// The pool, once the vcpu has run on one.
    pool: OnceLock<Arc<Pool32>>,
    /// The pool offset of the level-0 table (`GuestMemory::cr3`).
    root: AtomicU64,
    /// Moved whenever a translation may have gone stale: the core's
    /// [`Mmu::regime_stamp`] and [`Regime::generation`], and part of every
    /// cache key.
    stamp: AtomicU64,
    /// `(stamp << 20 | page)` and `frame | perm` pairs, direct-mapped by page.
    cache: Box<[[AtomicU64; 2]]>,
    /// A translation found the high window full: the run it ended empties
    /// the window and goes again ([`A32::recycled`]).
    full: AtomicBool,
}

impl Tables {
    fn new() -> Self {
        Self {
            pool: OnceLock::new(),
            root: AtomicU64::new(0),
            stamp: AtomicU64::new(1),
            cache: (0..CACHE)
                .map(|_| [AtomicU64::new(EMPTY), AtomicU64::new(0)])
                .collect(),
            full: AtomicBool::new(false),
        }
    }

    /// Point at the tables rooted at pool offset `root` and forget every
    /// translation.
    fn invalidate(&self, root: u64) {
        self.root.store(root, Ordering::Relaxed);
        self.stamp.fetch_add(1, Ordering::Release);
    }

    /// Walk to the level-3 leaf for `va`: its frame (a pool offset) and
    /// [`perm`] bits, or the fault.
    fn walk(&self, va: u32) -> Result<u64, Fault> {
        let phys = &self.pool.get().ok_or(Fault::EXTERNAL_L1)?.phys;
        let base = phys.base();
        let len = phys.len() as u64;
        let mut table = self.root.load(Ordering::Relaxed);
        for level in 0..4u32 {
            let idx = (u64::from(va) >> (39 - 9 * level)) & 0x1ff;
            let at = table + idx * 8;
            if at + 8 > len {
                return Err(Fault::EXTERNAL_L2);
            }
            let e = phys.read_u64(at);
            if e & (desc::VALID | desc::TABLE) != desc::VALID | desc::TABLE {
                // nixvm builds no blocks: anything but a table or a page is
                // a hole.
                return Err(Fault::TRANSLATION_PAGE);
            }
            let next = (e & desc::ADDR).wrapping_sub(base);
            if next + u64::from(PAGE) > len {
                return Err(Fault::EXTERNAL_L2);
            }
            if level == 3 {
                let mut p = 0;
                if e & desc::AP_EL0 != 0 {
                    p |= perm::USER;
                }
                if e & desc::AP_RO == 0 {
                    p |= perm::WRITE;
                }
                if e & desc::UXN == 0 {
                    p |= perm::EXEC;
                }
                if e & desc::AF != 0 {
                    p |= perm::AF;
                }
                return Ok(next | p);
            }
            table = next;
        }
        unreachable!("four levels")
    }

    /// The leaf for `va` through the cache: frame | [`perm`] bits.
    fn leaf(&self, va: u32) -> Result<u64, Fault> {
        let page = u64::from(va >> 12);
        let key = (self.stamp.load(Ordering::Acquire) << 20) | page;
        let line = &self.cache[page as usize & (CACHE - 1)];
        if line[0].load(Ordering::Relaxed) == key {
            return Ok(line[1].load(Ordering::Relaxed));
        }
        let leaf = self.walk(va)?;
        line[1].store(leaf, Ordering::Relaxed);
        line[0].store(key, Ordering::Relaxed);
        Ok(leaf)
    }

    /// Check an access to `va` the way the core's MMU does: the pool offset,
    /// or the fault.
    fn check(&self, va: u32, kind: AccessKind, privileged: bool) -> Result<u64, Fault> {
        let leaf = self.leaf(va)?;
        let need = match kind {
            AccessKind::Fetch => perm::EXEC,
            AccessKind::Read => 0,
            AccessKind::Write => perm::WRITE,
        } | if privileged { 0 } else { perm::USER };
        if leaf & need != need {
            return Err(Fault::PERMISSION_PAGE);
        }
        if leaf & perm::AF == 0 {
            return Err(Fault::ACCESS_FLAG_PAGE);
        }
        Ok((leaf & !perm::ALL) | u64::from(va & (PAGE - 1)))
    }

    /// The core's physical address for pool offset `at`. A frame the high
    /// window has no page left for is an external abort, and `full` is
    /// raised if `claim`.
    fn pa(&self, at: u64, claim: bool) -> Result<Pa, Fault> {
        let pool = self.pool.get().ok_or(Fault::EXTERNAL_L1)?;
        if at < pool.low {
            return Ok(Pa(at as u32));
        }
        let within = at & u64::from(PAGE - 1);
        if let Some(page) = pool.high.as_ref().and_then(|high| high.page(at - within)) {
            return Ok(Pa((page + within) as u32));
        }
        if claim && pool.high.is_some() {
            self.full.store(true, Ordering::Relaxed);
        }
        Err(Fault::EXTERNAL_L2)
    }
}

impl Mmu for Tables {
    fn regime(&self) -> Regime {
        Regime {
            generation: self.stamp.load(Ordering::Acquire) as u32,
            translating: true,
            high_vectors: false,
            alignment_faults: false,
            // As Linux runs a 32-bit task: unaligned single loads and
            // stores are performed.
            unaligned: true,
            vector_base: 0,
            thumb_exceptions: false,
            big_endian_exceptions: false,
            cp_access: CPACR,
        }
    }

    fn translating(&self) -> bool {
        true
    }

    fn regime_stamp(&self) -> Option<&AtomicU64> {
        Some(&self.stamp)
    }

    fn translate(
        &self,
        _mem: &dyn DescriptorMem,
        va: Va,
        kind: AccessKind,
        privileged: bool,
    ) -> Result<Pa, Fault> {
        let at = self.check(va.0, kind, privileged)?;
        self.pa(at, true)
    }

    fn translate_debug(&self, _mem: &dyn DescriptorMem, va: Va) -> Result<Pa, Fault> {
        let leaf = self.leaf(va.0)?;
        self.pa((leaf & !perm::ALL) | u64::from(va.0 & (PAGE - 1)), false)
    }
}

/// What nixvm adds to the core's exclusive monitors: whether a
/// load-exclusive has run since the kernel last took over.
#[derive(Debug, Default)]
struct Port {
    armed: AtomicBool,
}

impl Port {
    /// The next store-exclusive fails.
    fn clear(&self) {
        self.armed.store(false, Ordering::Relaxed);
    }
}

impl GlobalMonitor for Port {
    fn mark(&self, _requester: RequesterId, _pa: u64, _size: u32) {
        self.armed.store(true, Ordering::Relaxed);
    }

    fn store_exclusive(&self, _requester: RequesterId, _pa: u64, _size: u32) -> bool {
        self.armed.swap(false, Ordering::Relaxed)
    }

    fn observe_store(&self, _requester: RequesterId, _pa: u64, _size: u32) {}
}

/// `CPSR` bits a user task may hold (Linux's `valid_user_regs`): the flags,
/// `Q`, `IT`, `GE`, `E` and `T`; the mode is always User.
const CPSR_USER: u32 = 0xF800_0000 // NZCVQ
    | 0x0600_FC00 // IT[1:0], IT[7:2]
    | 0x000F_0000 // GE
    | psr::E
    | psr::T;

/// The core's `MIDR`: a Cortex-A53 r0p4 (rsemu's `Config::CORTEX_A53_A32`),
/// which a 32-bit task's `/proc/cpuinfo` is written from.
pub(crate) const MIDR: u32 = 0x410f_d034;

/// `CPACR` as Linux leaves it for a task: full access to `cp10` and `cp11`
/// (VFP and Advanced SIMD), `ASEDIS` and `D32DIS` clear.
const CPACR: u32 = 0x00f0_0000;

/// `CPSR.M` for User mode.
const MODE_USR: u32 = 0x10;

/// `FPSCR` bits a signal frame may restore (Linux's `VFP` ABI): everything
/// but the reserved bits.
const FPSCR_MASK: u32 = 0xFFFF_9F9F;

/// The ARM-state and Thumb `UDF`s Linux takes for a breakpoint
/// (`arch/arm/kernel/ptrace.c`, `BREAKINST_ARM`/`BREAKINST_THUMB`).
const BREAKINST_ARM: u32 = 0xe7f0_01f0;
const BREAKINST_THUMB: u16 = 0xde01;

/// One guest thread in AArch32 state, on an rsemu A-profile core.
pub(super) struct A32 {
    // Before `tables`, which keeps the pool its address space maps.
    cpu: Arm,
    tables: Arc<Tables>,
    port: Arc<Port>,
    pools: Arc<Pools>,
    /// The high window's epoch the core's TLB was filled in.
    epoch: AtomicU64,
    /// What this core and its copies run on.
    engine: Engine,
}

impl std::fmt::Debug for A32 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("A32")
            .field("pc", &format_args!("{:#x}", self.cpu.pc()))
            .field("cpsr", &format_args!("{:#x}", self.cpu.cpsr()))
            .finish_non_exhaustive()
    }
}

/// The core a 32-bit task runs on, as built: the Cortex-A53 in AArch32
/// state with Advanced SIMD and the Cryptographic Extension, whose
/// [`Arm::features`] are what `AT_HWCAP2` names
/// ([`crate::loader::compat_hwcaps`]).
pub(super) fn part() -> Arm {
    Arm::new(Config::CORTEX_A53_A32_SIMD)
        .with_crypto(true)
        .expect("the Advanced SIMD part takes the Cryptographic Extension")
}

impl A32 {
    /// A core in User mode, its registers zero, the VFP unit on; it gets
    /// its memory at [`A32::bind`].
    pub(super) fn new(pools: Arc<Pools>, engine: Engine) -> Self {
        let cpu = part();
        #[cfg(feature = "rsemu-jit")]
        let cpu = cpu.with_engine(match engine {
            Engine::Interp => rsemu_cpu_arm::aprofile::Engine::Interp,
            Engine::Jit => rsemu_cpu_arm::aprofile::Engine::Jit,
            Engine::JitHost => rsemu_cpu_arm::aprofile::Engine::JitHost,
        });
        #[cfg(not(feature = "rsemu-jit"))]
        let _ = engine;
        let port = Arc::new(Port::default());
        cpu.attach_global_monitor(Arc::clone(&port) as Arc<dyn GlobalMonitor>);
        cpu.set_exit_mask(ExitMask::USER.with(ExitReason::BREAKPOINT));
        cpu.enter_user_mode();
        Self {
            cpu,
            tables: Arc::new(Tables::new()),
            port,
            pools,
            epoch: AtomicU64::new(0),
            engine,
        }
    }

    /// Attach to `phys`'s address space: whether the core is (now) over that
    /// pool. A core already over another one stays there (see
    /// [`A32::copy`]).
    ///
    /// A core takes its slot in the space's exclusive monitor here, which is
    /// why a forked vcpu binds before its thread starts.
    pub(super) fn bind(&self, phys: &Arc<PhysMem>) -> Result<bool, VcpuError> {
        if let Some(pool) = self.tables.pool.get() {
            return Ok(Arc::ptr_eq(&pool.phys, phys));
        }
        let pool = self.pools.of(phys)?;
        let space = Arc::clone(&pool.space);
        let _ = self.tables.pool.set(pool);
        self.cpu.attach_space(space);
        self.cpu
            .attach_mmu(Arc::clone(&self.tables) as Arc<dyn Mmu>);
        Ok(true)
    }

    /// The pool the core is over, if any.
    pub(super) fn phys(&self) -> Option<&Arc<PhysMem>> {
        self.tables.pool.get().map(|pool| &pool.phys)
    }

    /// A new core with this one's whole user state, not yet bound.
    pub(super) fn copy(&self) -> Self {
        let new = Self::new(Arc::clone(&self.pools), self.engine);
        new.cpu.set_regs(self.cpu.regs());
        if let Some(vfp) = self.cpu.vfp() {
            new.cpu.set_vfp(vfp);
        }
        let _ = new.cpu.set_tpidruro(self.cpu.tpidruro().unwrap_or(0));
        if let (Some(from), Some(to)) = (self.cpu.cp15v7(), new.cpu.cp15v7()) {
            to.set_tpidrurw(from.tpidrurw());
        }
        new
    }

    /// Start a fresh image at `entry` (bit 0: Thumb) with stack `sp`.
    pub(super) fn start(&self, entry: u64, sp: u64) {
        let mut vfp = self.cpu.vfp().unwrap_or_default();
        vfp.d = [0; 32];
        vfp.fpscr = 0;
        self.cpu.set_vfp(vfp);
        let thumb = if entry & 1 != 0 { psr::T } else { 0 };
        self.cpu.set_cpsr(MODE_USR | thumb);
        for r in 0..13 {
            self.cpu.set_reg(r, 0);
        }
        self.cpu.set_reg(13, sp as u32);
        self.cpu.set_reg(14, 0);
        self.cpu.set_pc(entry as u32 & !1);
        let _ = self.cpu.set_tpidruro(0);
        if let Some(cp) = self.cpu.cp15v7() {
            cp.set_tpidrurw(0);
        }
    }

    /// Load the tables rooted at pool offset `root` and drop every cached
    /// translation.
    pub(super) fn flush(&self, root: u64) {
        self.tables.invalidate(root);
    }

    /// Run `f` on the core while the high window stays as it is, after
    /// dropping what the core kept from a window since emptied.
    fn gated<R>(&self, f: impl FnOnce() -> R) -> R {
        let Some(high) = self.tables.pool.get().and_then(|pool| pool.high.as_ref()) else {
            return f();
        };
        let _running = high.gate.read().unwrap_or_else(PoisonError::into_inner);
        let epoch = high.epoch.load(Ordering::Acquire);
        if self.epoch.swap(epoch, Ordering::Relaxed) != epoch {
            self.tables.stamp.fetch_add(1, Ordering::Release);
            self.port.clear();
        }
        f()
    }

    /// Whether the run that ended with `exit` stopped for a full high
    /// window, now emptied: the instruction goes again.
    fn recycled(&self, exit: Option<&CoreExit>) -> bool {
        if !self.tables.full.swap(false, Ordering::Relaxed) {
            return false;
        }
        if let Some(high) = self.tables.pool.get().and_then(|pool| pool.high.as_ref()) {
            high.recycle();
        }
        exit.is_some_and(|e| e.reason == ExitReason::FAULT)
    }

    /// Run for at most `ticks`, with WFE waking at once and a WFI (which
    /// nothing will interrupt) ending the run: the core's exit, if any, and
    /// whether it made progress.
    pub(super) fn run(&self, ticks: u64) -> (Option<CoreExit>, u64) {
        let mut spent = 0;
        loop {
            let run = self.gated(|| {
                // A WFE falls straight through: the event register may be
                // set at any time (DDI 0406C B1.8.13), and nothing here
                // would send one.
                self.cpu.send_event();
                self.cpu.run_to_exit(rsemu_core::sched::Budget::of(ticks))
            });
            spent += run.consumed.ticks;
            if self.recycled(run.exit.as_ref()) {
                continue;
            }
            if run.exit.is_none() && self.cpu.is_halted() {
                self.wake();
            }
            return (run.exit, spent);
        }
    }

    /// One instruction, for a single step.
    pub(super) fn step(&self) -> Option<CoreExit> {
        loop {
            let run = self.gated(|| {
                let debt = self.cpu.cycle_debt();
                if debt > 0 {
                    // Pays what the last instruction overran by, executing
                    // nothing.
                    let _ = self.cpu.run_to_exit_ticks(debt);
                }
                self.cpu.send_event();
                self.cpu.run_to_exit_ticks(1)
            });
            if self.recycled(run.exit.as_ref()) {
                continue;
            }
            if run.exit.is_none() && self.cpu.is_halted() {
                self.wake();
            }
            return run.exit;
        }
    }

    /// Bring a core a `WFI` halted back to running, as the interrupt that
    /// never comes would: `enter_user_mode` clears the halt, and everything
    /// it resets besides is put back.
    fn wake(&self) {
        let (regs, vfp) = (self.cpu.regs(), self.cpu.vfp());
        self.cpu.enter_user_mode();
        self.cpu.set_regs(regs);
        if let Some(vfp) = vfp {
            self.cpu.set_vfp(vfp);
        }
    }

    /// The run ended and the kernel takes over: an exception return clears
    /// the exclusive monitor.
    pub(super) fn left(&self) {
        self.port.clear();
    }

    /// What a core exit means to nixvm's kernel. A syscall leaves
    /// the pc on the `svc` (rsemu leaves it past), and `syscall` is set.
    pub(super) fn exit_of(&self, e: CoreExit, syscall: &mut bool) -> Exit {
        if self.cpu.mode().0 != MODE_USR as u8 {
            // Not something a User-mode program can cause with every trap
            // armed.
            return Exit::Halt;
        }
        match e.reason {
            ExitReason::SYSCALL => {
                self.cpu.set_pc(e.pc as u32);
                *syscall = true;
                Exit::Syscall
            }
            ExitReason::BREAKPOINT => Exit::Breakpoint {
                pc: e.pc,
                code: e.detail & 0xffff,
            },
            ExitReason::FAULT => match e.detail & fault_detail::VECTOR {
                fault_detail::PREFETCH_ABORT | fault_detail::DATA_ABORT => {
                    let write = e.access == Access::Write;
                    // FS = 0b00001: an alignment fault (SIGBUS).
                    let fsr = fault_detail::fsr(e.detail);
                    if fsr & 0x40f == 0b0001 {
                        Exit::Misaligned {
                            addr: e.address,
                            write,
                        }
                    } else {
                        Exit::MemFault {
                            addr: e.address,
                            write,
                        }
                    }
                }
                _ => self.undefined(e.pc),
            },
            ExitReason::HALT => Exit::Interrupted,
            _ => Exit::IllegalInstruction { pc: e.pc },
        }
    }

    /// An Undefined Instruction at `pc`: a Linux breakpoint or `SIGILL`.
    fn undefined(&self, pc: u64) -> Exit {
        let va = pc as u32;
        if self.cpu.is_thumb() {
            let mut half = [0u8; 2];
            if self.read(va, &mut half, AccessKind::Fetch).is_ok()
                && u16::from_le_bytes(half) == BREAKINST_THUMB
            {
                return Exit::Breakpoint { pc, code: 0 };
            }
            return Exit::IllegalInstruction { pc };
        }
        let mut word = [0u8; 4];
        if let Err(addr) = self.read(va, &mut word, AccessKind::Fetch) {
            return Exit::MemFault { addr, write: false };
        }
        if u32::from_le_bytes(word) == BREAKINST_ARM {
            return Exit::Breakpoint { pc, code: 0 };
        }
        Exit::IllegalInstruction { pc }
    }

    /// Read guest memory at `va` as the core would for `kind`; the faulting
    /// address otherwise.
    fn read(&self, va: u32, buf: &mut [u8], kind: AccessKind) -> Result<(), u64> {
        for (i, byte) in buf.iter_mut().enumerate() {
            let va = va.wrapping_add(i as u32);
            let at = self
                .tables
                .check(va, kind, false)
                .map_err(|_| u64::from(va))?;
            let pool = self.tables.pool.get().ok_or(u64::from(va))?;
            pool.phys.read(at, std::slice::from_mut(byte));
        }
        Ok(())
    }

    // ---- the AArch32 register contract (`Vcpu::set_aarch32`) ----

    pub(super) fn reg(&self, idx: usize) -> u64 {
        match idx {
            0..=14 => u64::from(self.cpu.reg(idx as u8)),
            15 => self.pc(),
            _ => 0,
        }
    }

    pub(super) fn set_reg(&self, idx: usize, value: u64) {
        match idx {
            0..=14 => self.cpu.set_reg(idx as u8, value as u32),
            15 => self.set_pc(value),
            _ => {}
        }
    }

    pub(super) fn pc(&self) -> u64 {
        u64::from(self.cpu.pc())
    }

    /// `r15`; an odd address switches to Thumb, as a `BX` would.
    pub(super) fn set_pc(&self, pc: u64) {
        if pc & 1 != 0 {
            self.cpu.set_cpsr(self.cpu.cpsr() | psr::T);
        }
        self.cpu.set_pc(pc as u32 & !1);
    }

    pub(super) fn sp(&self) -> u64 {
        u64::from(self.cpu.reg(13))
    }

    pub(super) fn set_sp(&self, sp: u64) {
        self.cpu.set_reg(13, sp as u32);
    }

    pub(super) fn thumb(&self) -> bool {
        self.cpu.is_thumb()
    }

    pub(super) fn cpsr(&self) -> u64 {
        u64::from(self.cpu.cpsr())
    }

    pub(super) fn set_cpsr(&self, value: u64) {
        self.cpu.set_cpsr((value as u32 & CPSR_USER) | MODE_USR);
    }

    pub(super) fn syscall_nr(&self) -> u64 {
        u64::from(self.cpu.reg(7))
    }

    pub(super) fn syscall_args(&self) -> [u64; 6] {
        std::array::from_fn(|i| u64::from(self.cpu.reg(i as u8)))
    }

    /// The length of the `svc` the pc is on.
    pub(super) fn svc_len(&self) -> u64 {
        if self.thumb() { 2 } else { 4 }
    }

    pub(super) fn set_syscall_ret(&self, value: u64) {
        self.cpu.set_reg(0, value as u32);
        self.cpu
            .set_pc(self.cpu.pc().wrapping_add(self.svc_len() as u32));
    }

    pub(super) fn set_tls(&self, value: u64) {
        let _ = self.cpu.set_tpidruro(value as u32);
    }

    /// `TPIDRURW`, the thread register User mode writes itself.
    pub(super) fn tpidrurw(&self) -> u64 {
        self.cpu.cp15v7().map_or(0, |cp| u64::from(cp.tpidrurw()))
    }

    pub(super) fn set_tpidrurw(&self, value: u64) {
        if let Some(cp) = self.cpu.cp15v7() {
            cp.set_tpidrurw(value as u32);
        }
    }

    /// `d0`–`d31` then `FPSCR`: Linux's `vfp_sigframe` payload.
    pub(super) fn vfp_state(&self) -> Vec<u8> {
        let vfp = self.cpu.vfp().unwrap_or_default();
        let mut out = Vec::with_capacity(32 * 8 + 4);
        for d in vfp.d {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&vfp.fpscr.to_le_bytes());
        out
    }

    pub(super) fn set_vfp_state(&self, bytes: &[u8]) {
        if bytes.len() < 32 * 8 + 4 {
            return;
        }
        let mut vfp: VfpRegs = self.cpu.vfp().unwrap_or_default();
        for (i, d) in vfp.d.iter_mut().enumerate() {
            *d = u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
        }
        let fpscr = u32::from_le_bytes(bytes[256..260].try_into().unwrap());
        vfp.fpscr = fpscr & FPSCR_MASK;
        self.cpu.set_vfp(vfp);
    }
}
