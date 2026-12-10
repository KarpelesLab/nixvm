//! AArch32 tasks on rsemu's A-profile core: a 32-bit ARM (`EM_ARM`) program
//! in an aarch64 task ([`Vcpu::set_aarch32`](crate::vcpu::Vcpu::set_aarch32)).
//!
//! The core is a Cortex-A9 (`Config::CORTEX_A9`): ARMv7-A with Thumb-2, the
//! ARMv6K exclusives and a VFPv3-D32 unit, and no Advanced SIMD (NEON), which
//! rsemu does not implement — what an armhf (and, as a superset, armv6)
//! userland runs on. It runs in User mode with the level-3 exit mask armed
//! (`SVC`, aborts, Undefined Instruction, `BKPT`), so it never vectors.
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
//! The A-profile core's physical addresses are 32 bits wide, and nixvm's pool
//! is larger than that (8 GiB by default). So the core's physical address
//! space is a *window*: [`Tables::translate`] checks the access and answers
//! with the virtual address itself, and the window — one 4 GiB I/O region,
//! [`Tables`] again as its [`MemOps`] — maps each access to the pool frame
//! the tables name, through a small direct-mapped cache the walk fills (and
//! a fresh walk when an entry has been evicted). Permissions are the walk's,
//! and the core's software TLB (split by access kind) keeps their answer.
//!
//! The TLB is flushed through [`Mmu::regime_stamp`]: when the vcpu sees the
//! address space change (root table, incarnation, [`GuestMemory::tlb_generation`](crate::vcpu::GuestMemory::tlb_generation),
//! [`Vcpu::flush_tlb`](crate::vcpu::Vcpu::flush_tlb)), it moves the stamp, and
//! the core drops its TLB at the next instruction; the window's cache is keyed
//! by the same stamp.
//!
//! # Exclusives
//!
//! See `exclusive`: the core's global monitor is shared by every AArch32
//! vcpu of the VM, marks by physical address, and serializes store-exclusives
//! so two threads on two host threads cannot both pass.
//!
//! # ARMv8 additions
//!
//! A Cortex-A9 has none of ARMv8's AArch32 additions, which Linux/arm64's own
//! kuser helpers use (`stlex`, `stlexd`; `crate::vcpu::kuser32`): those two
//! are emulated here when they come out as Undefined Instruction exits.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use rsemu::core::error::BusError;
use rsemu::core::exec::{Access, Exit as CoreExit, ExitMask, ExitReason, ExitingCore};
use rsemu::core::space::{
    AccessConstraints, AddressSpace, MemAttrs, MemOps, MemResult, Region, RequesterId,
};
use rsemu::cpu::arm::aprofile::cp::{
    AccessKind, Fault, Mmu, Pa, PhysMem as DescriptorMem, Regime, Va,
};
use rsemu::cpu::arm::aprofile::monitor::GlobalMonitor;
use rsemu::cpu::arm::aprofile::vfp::VfpRegs;
use rsemu::cpu::arm::aprofile::{Arm, Config, fault_detail, psr};

use super::exclusive::{Exclusives, Port};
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

/// What the window cache keeps of a leaf beside its frame (low bits).
mod perm {
    pub const USER: u64 = 1;
    pub const WRITE: u64 = 1 << 1;
    pub const EXEC: u64 = 1 << 2;
    pub const AF: u64 = 1 << 3;
    pub const ALL: u64 = 0xf;
}

/// Entries in the window's translation cache (a power of two): 16 MiB of
/// guest memory at 4 KiB pages.
const CACHE: usize = 4096;

const PAGE: u32 = 4096;

/// A cache line's key when it holds nothing.
const EMPTY: u64 = u64::MAX;

/// One process's arm64 page tables, as the A-profile core's MMU and as the
/// window its physical addresses go through.
#[derive(Debug)]
pub(super) struct Tables {
    /// The pool, once the vcpu has run on one.
    phys: OnceLock<Arc<PhysMem>>,
    /// The pool offset of the level-0 table (`GuestMemory::cr3`).
    root: AtomicU64,
    /// Moved whenever a translation may have gone stale: the core's
    /// [`Mmu::regime_stamp`] and [`Regime::generation`], and part of every
    /// cache key.
    stamp: AtomicU64,
    /// `(stamp << 20 | page)` and `frame | perm` pairs, direct-mapped by page.
    cache: Box<[[AtomicU64; 2]]>,
}

impl Tables {
    fn new() -> Self {
        Self {
            phys: OnceLock::new(),
            root: AtomicU64::new(0),
            stamp: AtomicU64::new(1),
            cache: (0..CACHE)
                .map(|_| [AtomicU64::new(EMPTY), AtomicU64::new(0)])
                .collect(),
        }
    }

    /// Tables over `phys` rooted at `root`, outside any core.
    #[cfg(test)]
    pub(super) fn for_test(phys: Arc<PhysMem>, root: u64) -> Arc<Self> {
        let tables = Self::new();
        let _ = tables.phys.set(phys);
        tables.invalidate(root);
        Arc::new(tables)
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
        let phys = self.phys.get().ok_or(Fault::EXTERNAL_L1)?;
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

    /// The pool offset `va` is mapped at, whatever the permissions.
    pub(super) fn resolve(&self, va: u32) -> Option<u64> {
        let leaf = self.leaf(va).ok()?;
        Some((leaf & !perm::ALL) | u64::from(va & (PAGE - 1)))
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

    /// Run `f` over the pool pieces of `[va, va + len)`, page by page.
    fn each_piece(
        &self,
        va: u64,
        len: usize,
        mut f: impl FnMut(&PhysMem, u64, usize, usize),
    ) -> MemResult {
        let phys = self.phys.get().ok_or(BusError::Unassigned)?;
        let mut done = 0usize;
        while done < len {
            let at = va + done as u64;
            if at > u64::from(u32::MAX) {
                return Err(BusError::Unassigned);
            }
            let in_page = (PAGE - (at as u32 & (PAGE - 1))) as usize;
            let n = in_page.min(len - done);
            let pa = self.resolve(at as u32).ok_or(BusError::Unassigned)?;
            f(phys, pa, done, n);
            done += n;
        }
        Ok(())
    }
}

impl Mmu for Tables {
    fn regime(&self) -> Regime {
        Regime {
            generation: self.stamp.load(Ordering::Acquire) as u32,
            translating: true,
            high_vectors: false,
            alignment_faults: false,
            // ARMv7: unaligned single loads and stores are performed.
            unaligned: true,
            vector_base: 0,
            thumb_exceptions: false,
            big_endian_exceptions: false,
            cp_access: u32::MAX,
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
        // The window: the core's physical address is the virtual one.
        self.check(va.0, kind, privileged).map(|_| Pa(va.0))
    }

    fn translate_debug(&self, _mem: &dyn DescriptorMem, va: Va) -> Result<Pa, Fault> {
        self.leaf(va.0).map(|_| Pa(va.0))
    }
}

/// The window: the core's physical address `offset` is a virtual address,
/// mapped to the pool frame the tables name.
impl MemOps for Tables {
    fn read(&self, offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        let len = dst.len();
        self.each_piece(offset, len, |phys, pa, at, n| {
            phys.read(pa, &mut dst[at..at + n]);
        })
    }

    fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        self.each_piece(offset, src.len(), |phys, pa, at, n| {
            phys.write(pa, &src[at..at + n]);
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

/// `CPSR` bits a user task may hold (Linux's `valid_user_regs`): the flags,
/// `Q`, `IT`, `GE`, `E` and `T`; the mode is always User.
const CPSR_USER: u32 = 0xF800_0000 // NZCVQ
    | 0x0600_FC00 // IT[1:0], IT[7:2]
    | 0x000F_0000 // GE
    | psr::E
    | psr::T;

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
    cpu: Arm,
    tables: Arc<Tables>,
    port: Arc<Port>,
}

impl std::fmt::Debug for A32 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("A32")
            .field("pc", &format_args!("{:#x}", self.cpu.pc()))
            .field("cpsr", &format_args!("{:#x}", self.cpu.cpsr()))
            .finish_non_exhaustive()
    }
}

impl A32 {
    /// A core in User mode, its registers zero, the VFP unit on; its
    /// window opens on a pool at [`A32::bind`].
    pub(super) fn new(ex: Arc<Exclusives>) -> Result<Self, VcpuError> {
        let tables = Arc::new(Tables::new());
        let space = AddressSpace::new("nixvm-a32", 32);
        space
            .topology()
            .map(
                Region::io(
                    "nixvm-a32-window",
                    1 << 32,
                    Arc::clone(&tables) as Arc<dyn MemOps>,
                ),
                0,
            )
            .map_err(|e| VcpuError::Backend(format!("rsemu: mapping the a32 window: {e}")))?;
        let space = Arc::new(space);
        let cpu = Arm::new(Config::CORTEX_A9);
        cpu.attach_space(Arc::clone(&space));
        cpu.attach_mmu(Arc::clone(&tables) as Arc<dyn Mmu>);
        let port = Arc::new(Port::new(ex, Arc::clone(&tables)));
        cpu.attach_global_monitor(Arc::clone(&port) as Arc<dyn GlobalMonitor>);
        cpu.set_exit_mask(ExitMask::USER.with(ExitReason::BREAKPOINT));
        cpu.enter_user_mode();
        Ok(Self { cpu, tables, port })
    }

    /// Open the window on `phys`: whether it is (now) over that pool. A core
    /// already over another one stays there (see [`A32::copy`]).
    pub(super) fn bind(&self, phys: &Arc<PhysMem>) -> bool {
        Arc::ptr_eq(self.tables.phys.get_or_init(|| Arc::clone(phys)), phys)
    }

    /// The pool the window is over, if any.
    pub(super) fn phys(&self) -> Option<&Arc<PhysMem>> {
        self.tables.phys.get()
    }

    /// A new core with this one's whole user state, its window not yet
    /// bound.
    pub(super) fn copy(&self) -> Result<Self, VcpuError> {
        let new = Self::new(Arc::clone(self.port.exclusives()))?;
        new.cpu.set_regs(self.cpu.regs());
        if let Some(vfp) = self.cpu.vfp() {
            new.cpu.set_vfp(vfp);
        }
        let _ = new.cpu.set_tpidruro(self.cpu.tpidruro().unwrap_or(0));
        if let (Some(from), Some(to)) = (self.cpu.cp15v7(), new.cpu.cp15v7()) {
            to.set_tpidrurw(from.tpidrurw());
        }
        Ok(new)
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

    /// Run for at most `ticks`, with WFE waking at once and a WFI (which
    /// nothing will interrupt) ending the run: the core's exit, if any, and
    /// whether it made progress.
    pub(super) fn run(&self, ticks: u64) -> (Option<CoreExit>, u64) {
        // A WFE falls straight through: the event register may be set at
        // any time (DDI 0406C B1.8.13), and nothing here would send one.
        self.cpu.send_event();
        let run = self.cpu.run_to_exit(rsemu::core::sched::Budget::of(ticks));
        self.port.settle();
        if run.exit.is_none() && self.cpu.is_halted() {
            self.wake();
        }
        let exit = run
            .exit
            .or_else(|| self.lost_fetch_fault(run.consumed.ticks));
        (exit, run.consumed.ticks)
    }

    /// The Prefetch Abort a run that did nothing took, if it took one.
    ///
    /// rsemu (at ca98e48f) charges a fetch abort no cycles, and its run loop
    /// takes a step that charged nothing for "no address space" and stops
    /// *before* collecting the step's exit: a budget whose first instruction
    /// cannot be fetched ends empty-handed, every time. So an empty run is
    /// checked here the way the core's fetch would have.
    fn lost_fetch_fault(&self, ticks: u64) -> Option<CoreExit> {
        if ticks != 0 {
            return None;
        }
        let pc = self.cpu.pc();
        let mut at = vec![pc];
        if self.cpu.is_thumb() {
            at.push(pc.wrapping_add(2));
        }
        at.into_iter().find_map(|va| {
            let fault = self.tables.check(va, AccessKind::Fetch, false).err()?;
            let fsr = u64::from(fault.to_fsr_v7() & !0xf0);
            Some(
                CoreExit::new(ExitReason::FAULT, u64::from(pc), 0)
                    .with_detail(fault_detail::PREFETCH_ABORT | (fsr << fault_detail::FSR_SHIFT))
                    .with_access(u64::from(va), Access::Execute),
            )
        })
    }

    /// One instruction, for a single step.
    pub(super) fn step(&self) -> Option<CoreExit> {
        let debt = self.cpu.cycle_debt();
        if debt > 0 {
            // Pays what the last instruction overran by, executing nothing.
            let _ = self.cpu.run_to_exit_ticks(debt);
        }
        self.cpu.send_event();
        let run = self.cpu.run_to_exit_ticks(1);
        self.port.settle();
        if run.exit.is_none() && self.cpu.is_halted() {
            self.wake();
        }
        run.exit
            .or_else(|| self.lost_fetch_fault(run.consumed.ticks))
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

    /// What a core exit means to nixvm's kernel; `None` when it was handled
    /// here (an emulated instruction) and the guest runs on. A syscall leaves
    /// the pc on the `svc` (rsemu leaves it past), and `syscall` is set.
    pub(super) fn exit_of(&self, e: CoreExit, syscall: &mut bool) -> Option<Exit> {
        if self.cpu.mode().0 != MODE_USR as u8 {
            // Not something a User-mode program can cause with every trap
            // armed.
            return Some(Exit::Halt);
        }
        match e.reason {
            ExitReason::SYSCALL => {
                self.cpu.set_pc(e.pc as u32);
                *syscall = true;
                Some(Exit::Syscall)
            }
            ExitReason::BREAKPOINT => Some(Exit::Breakpoint {
                pc: e.pc,
                code: e.detail & 0xffff,
            }),
            ExitReason::FAULT => match e.detail & fault_detail::VECTOR {
                fault_detail::PREFETCH_ABORT | fault_detail::DATA_ABORT => {
                    let write = e.access == Access::Write;
                    // FS = 0b00001: an alignment fault (SIGBUS).
                    let fsr = fault_detail::fsr(e.detail);
                    if fsr & 0x40f == 0b0001 {
                        Some(Exit::Misaligned {
                            addr: e.address,
                            write,
                        })
                    } else {
                        Some(Exit::MemFault {
                            addr: e.address,
                            write,
                        })
                    }
                }
                _ => self.undefined(e.pc),
            },
            ExitReason::HALT => Some(Exit::Interrupted),
            _ => Some(Exit::IllegalInstruction { pc: e.pc }),
        }
    }

    /// An Undefined Instruction at `pc`: a Linux breakpoint, an ARMv8
    /// instruction emulated here, or `SIGILL`.
    fn undefined(&self, pc: u64) -> Option<Exit> {
        let va = pc as u32;
        if self.cpu.is_thumb() {
            let mut half = [0u8; 2];
            if self.read(va, &mut half, AccessKind::Fetch).is_ok()
                && u16::from_le_bytes(half) == BREAKINST_THUMB
            {
                return Some(Exit::Breakpoint { pc, code: 0 });
            }
            return Some(Exit::IllegalInstruction { pc });
        }
        let mut word = [0u8; 4];
        if let Err(addr) = self.read(va, &mut word, AccessKind::Fetch) {
            return Some(Exit::MemFault { addr, write: false });
        }
        let word = u32::from_le_bytes(word);
        if word == BREAKINST_ARM {
            return Some(Exit::Breakpoint { pc, code: 0 });
        }
        match self.emulate_v8(word) {
            Ok(true) => {
                self.cpu.set_pc(va.wrapping_add(4));
                None
            }
            Ok(false) => Some(Exit::IllegalInstruction { pc }),
            Err(exit) => Some(exit),
        }
    }

    /// Whether the condition of the ARM-state instruction `word` passes.
    fn condition_passed(&self, word: u32) -> bool {
        let cpsr = self.cpu.cpsr();
        let (n, z, c, v) = (
            cpsr & psr::N != 0,
            cpsr & psr::Z != 0,
            cpsr & psr::C != 0,
            cpsr & psr::V != 0,
        );
        let cond = word >> 28;
        let pass = match cond >> 1 {
            0 => z,
            1 => c,
            2 => n,
            3 => v,
            4 => c && !z,
            5 => n == v,
            6 => !z && n == v,
            _ => true,
        };
        // Odd conditions are the even ones negated; 0b1111 is not one.
        cond != 0xf && pass != (cond & 1 != 0 && cond != 0xe)
    }

    /// Emulate ARMv8's `STLEX` and `STLEXD` (A32; DDI 0487 F5.1.229/231): a
    /// store-exclusive with release semantics, which Linux/arm64's kuser
    /// helpers use. `Ok(true)` when done, `Ok(false)` when `word` is
    /// something else, `Err` for the fault it took.
    fn emulate_v8(&self, word: u32) -> Result<bool, Exit> {
        // cond 0001 1 sz(2) 0 Rn Rd 1110 1001 Rt: STLEX (sz 00), STLEXD (01),
        // STLEXB (10), STLEXH (11).
        if word & 0x0F90_0FF0 != 0x0180_0E90 || word >> 28 == 0xf {
            return Ok(false);
        }
        if !self.condition_passed(word) {
            return Ok(true);
        }
        let (rn, rd, rt) = ((word >> 16) & 0xf, (word >> 12) & 0xf, word & 0xf);
        let bytes: u32 = match (word >> 21) & 3 {
            0 => 4,
            1 => 8,
            2 => 1,
            _ => 2,
        };
        if rn == 15 || rd == 15 || rt == 15 || (bytes == 8 && (rt & 1 != 0 || rt == 14)) {
            return Ok(false);
        }
        let va = self.cpu.reg(rn as u8);
        if !va.is_multiple_of(bytes) {
            return Err(Exit::Misaligned {
                addr: u64::from(va),
                write: true,
            });
        }
        // Translation first, pass or fail, as `ExclusiveMonitorsPass`.
        if let Err(_fault) = self.tables.check(va, AccessKind::Write, false) {
            return Err(Exit::MemFault {
                addr: u64::from(va),
                write: true,
            });
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        let local = self.cpu.exclusive_tag() == Some(va & !31);
        let me = RequesterId::ANONYMOUS;
        let passed = local && self.port.store_exclusive(me, u64::from(va), bytes);
        if passed {
            let lo = self.cpu.reg(rt as u8);
            let mut data = lo.to_le_bytes().to_vec();
            if bytes == 8 {
                data.extend_from_slice(&self.cpu.reg(rt as u8 + 1).to_le_bytes());
            }
            data.truncate(bytes as usize);
            let stored = self.tables.write(u64::from(va), &data, MemAttrs::DEFAULT);
            self.port.observe_store(me, u64::from(va), bytes);
            self.port.settle();
            if stored.is_err() {
                return Err(Exit::MemFault {
                    addr: u64::from(va),
                    write: true,
                });
            }
        }
        self.cpu.set_reg(rd as u8, u32::from(!passed));
        std::sync::atomic::fence(Ordering::SeqCst);
        Ok(true)
    }

    /// Read guest memory at `va` as the core would for `kind`; the faulting
    /// address otherwise.
    fn read(&self, va: u32, buf: &mut [u8], kind: AccessKind) -> Result<(), u64> {
        self.tables
            .check(va, kind, false)
            .map_err(|_| u64::from(va))?;
        self.tables
            .read(u64::from(va), buf, MemAttrs::DEFAULT)
            .map_err(|_| u64::from(va))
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
