//! x86-64 guests on rsemu's x86 core.
//!
//! The same bridge as the AArch64 core's (`bridge`): nixvm's physical pool is
//! one rsemu address space, and the core runs in long mode at CPL 3 with
//! paging on and `CR3` naming the process's own x86-64 page tables — the
//! tables KVM's hardware walker uses — so translation, `NX`, user/supervisor
//! protection, copy-on-write write protection and demand paging are the core's
//! own walk of them. A `#PF` leaves the core (rsemu's `ExitingCore` seam, with
//! `FAULT` in the exit mask) and becomes [`Exit::MemFault`].
//!
//! # The descriptor tables
//!
//! The control block every x86 address space maps (`ctrl`) has Linux's GDT
//! at `ctrl::GDT_BASE`, private GDTs for threads with TLS entries
//! (`set_thread_area`) and the process's LDT (`modify_ldt`) at
//! `ctrl::LDT_VA`, all supervisor-only. The core's `GDTR`/`LDTR` point at
//! them, so a guest's own segment loads — `mov %gs`, a far `ljmp`/`lret`/
//! `iret` into the 32-bit code segment, a selector in the LDT — read the
//! descriptors the way KVM's CPU does, and compatibility mode (i386
//! programs) is the core's own. As on KVM, a thread with TLS entries runs on
//! the private GDT of the host thread it runs on, rewritten when another
//! guest thread's entries were last loaded there.
//!
//! # System calls
//!
//! `syscall`, `int $0x80` and `sysenter` exit (`SYSCALL` in the mask, vector
//! 0x80 armed); the vcpu leaves the pc on the instruction, as nixvm's x86
//! interpreter does, and [`Vcpu::set_syscall_ret`] steps over it. `sysenter`
//! (the 32-bit vDSO's fast entry, the CPU being a `GenuineIntel` one) is
//! turned into the `int $0x80` before the vDSO's landing pad, the sixth
//! argument read from the user stack, as the interpreter does. `int $3` is
//! armed too, for `SIGTRAP`.
//!
//! # What the guest is told
//!
//! The core answers `CPUID` itself, from its own feature set (x86-64-v3:
//! [`FEATURES`]); [`features`] derives the same words for the guest's
//! `AT_HWCAP` and `/proc/cpuinfo`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use rsemu::core::exec::{Access, Exit as CoreExit, ExitMask, ExitReason, ExitingCore};
use rsemu::core::space::AddressSpace;
use rsemu::cpu::x86::fpu::{Sse, Tag, X87};
use rsemu::cpu::x86::isa::seg;
use rsemu::cpu::x86::prot::{RawDesc, SegReg, Sys, TableReg, cr0, cr4, efer, xcr0};
use rsemu::cpu::x86::{Config, FaultDetail, Features, Regs, VectorSet, X86, flags};
use rsemu::float::x87::F80;

use super::{CHUNK, MAX_TICKS, bridge};
use crate::abi::Arch;
use crate::vcpu::ctrl::{
    self, GDT_BASE, GDT_ENTRIES, GDT_ENTRY_TLS_MIN, GDT_LIMIT, GDT_POOL_SLOTS, GDT_TLS_ENTRIES,
};
use crate::vcpu::features::X86Cpuid;
use crate::vcpu::phys::PhysMem;
use crate::vcpu::{CpuFeatures, Exit, GuestMemory, Kick, PtFormat, Vcpu, VcpuError};

/// The part: rsemu's x86-64-v3 (AVX2, FMA, F16C, BMI1/2, `LZCNT`, `MOVBE`,
/// XSAVE) — everything the core implements.
pub(crate) const FEATURES: Features = Features::X86_64_V3;

/// `__USER_CS`, `__USER_DS`, `__USER32_CS`.
const USER_CS: u16 = 0x33;
const USER_DS: u16 = 0x2b;
const USER32_CS: u16 = 0x23;

/// `CR0`: protection, paging, `WP` (copy-on-write needs supervisor writes
/// to honour read-only pages too), and the FPU bits Linux sets (`MP`, `NE`
/// for `#MF`, `ET`).
const CR0: u32 = cr0::PE | cr0::MP | cr0::ET | cr0::NE | cr0::WP | cr0::PG;
/// `CR4`: PAE (the four-level walk), and the OS support bits for
/// `FXSAVE`/SSE, unmasked SIMD exceptions (`#XM`) and XSAVE/AVX.
const CR4: u64 = cr4::PAE | cr4::OSFXSR | cr4::OSXMMEXCPT | cr4::OSXSAVE;
/// `EFER`: long mode, active, with `NX`.
const EFER: u64 = efer::SCE | efer::LME | efer::LMA | efer::NXE;
/// `XCR0`: x87, SSE and AVX state, as Linux enables on such a CPU.
const XCR0: u64 = xcr0::X87 | xcr0::SSE | xcr0::AVX;

/// `RFLAGS` bits a user program (and so a signal frame) may set: the
/// arithmetic flags, `TF`, `DF`, `NT`, `RF`, `AC`, `ID`.
const USER_FLAGS: u32 = flags::CF
    | flags::PF
    | flags::AF
    | flags::ZF
    | flags::SF
    | flags::TF
    | flags::DF
    | flags::OF
    | flags::NT
    | flags::RF
    | flags::AC
    | flags::ID;

/// The exception vectors (`#DE`, `#DB`, `#BP`, …).
mod vec {
    pub const DE: u8 = 0;
    pub const DB: u8 = 1;
    pub const BP: u8 = 3;
    pub const UD: u8 = 6;
    pub const NM: u8 = 7;
    pub const PF: u8 = 14;
    pub const MF: u8 = 16;
    pub const AC: u8 = 17;
    pub const XM: u8 = 19;
}

/// `DR6.BS`: a single step completed.
const DR6_BS: u64 = 1 << 14;

/// The CPU a guest on rsemu's x86 core is told it runs on: the `CPUID`
/// words the core answers for [`FEATURES`] (its `cpuid`, which builds them
/// bit by bit from the same feature set), with `OSXSAVE` set as [`CR4`]
/// sets it.
pub(crate) fn features() -> CpuFeatures {
    let f = FEATURES;
    let bit = |on: bool, b: u32| u32::from(on) << b;
    let leaf1_edx = bit(f.fpu, 0)
        | bit(f.pse, 3)
        | bit(f.msr, 4) // TSC: the counter exists with the MSRs
        | bit(f.msr, 5)
        | bit(f.pae, 6)
        | bit(f.cx8, 8)
        | bit(f.mtrr, 12)
        | bit(f.pge, 13)
        | bit(f.cmov, 15)
        | bit(f.mmx, 23)
        | bit(f.fxsr, 24)
        | bit(f.sse, 25)
        | bit(f.sse2, 26);
    let leaf1_ecx = bit(f.sse3, 0)
        | bit(f.ssse3, 9)
        | bit(f.fma, 12)
        | bit(f.cx16, 13)
        | bit(f.sse41, 19)
        | bit(f.sse42, 20)
        | bit(f.movbe, 22)
        | bit(f.popcnt, 23)
        | bit(f.xsave, 26)
        | bit(f.xsave, 27) // OSXSAVE: CR4.OSXSAVE is set
        | bit(f.avx, 28)
        | bit(f.f16c, 29);
    let leaf7_ebx = bit(f.bmi1, 3) | bit(f.avx2, 5) | bit(f.bmi2, 8);
    let ext1_ecx = bit(f.lahf_lm, 0) | bit(f.lzcnt, 5);
    let ext1_edx = bit(f.syscall, 11) | bit(f.nx, 20) | bit(f.long, 29);
    let mut x86 = X86Cpuid::INTERP;
    x86.leaf1_ecx = leaf1_ecx;
    x86.leaf1_edx = leaf1_edx;
    x86.leaf7_ebx = leaf7_ebx;
    x86.leaf7_ecx = 0;
    x86.ext1_ecx = ext1_ecx;
    x86.ext1_edx = ext1_edx;
    // `XSAVEOPT`, `XSAVEC` and `XGETBV` 1 come with `XSAVE`; x87, SSE and
    // (with it) AVX state.
    x86.leafd1_eax = if f.xsave { 0b111 } else { 0 };
    x86.xcr0 = if f.avx { 0b111 } else { 0b11 };
    CpuFeatures::INTERP.with_x86(x86)
}

/// A core of [`FEATURES`] whose power-on reset is behind it (on a scratch
/// space when `space` is `None`), exiting on what a user-mode host serves.
fn new_core(space: Option<Arc<AddressSpace>>) -> X86 {
    let cpu = X86::new(Config::X86_64.with_features(FEATURES));
    cpu.attach_space(space.unwrap_or_else(|| Arc::new(AddressSpace::new("nixvm-none", 48))));
    cpu.complete_reset();
    cpu.set_exit_mask(
        ExitMask::USER
            .with(ExitReason::BREAKPOINT)
            .with(ExitReason::HALT)
            .with(ExitReason::SHUTDOWN),
    );
    cpu.set_syscall_vectors(VectorSet::NONE.with(0x80).with(3));
    cpu
}

/// The segment register a selector with descriptor `d` loads.
fn seg_of(selector: u16, d: u64) -> SegReg {
    RawDesc {
        low: d as u32,
        high: (d >> 32) as u32,
        upper: 0,
    }
    .to_seg(selector)
}

/// The 64-bit user state Linux starts a thread in, at `entry` with `sp`.
fn user_regs(entry: u64, sp: u64) -> Regs {
    let mut r = Regs::new();
    r.rip = entry;
    r.rsp = sp;
    r.cs = USER_CS;
    r.ss = USER_DS;
    r.ds = 0;
    r.es = 0;
    r.fs = 0;
    r.gs = 0;
    r.eflags = flags::ALWAYS_SET | flags::IF;
    r
}

/// The system registers of a user thread in long mode on nixvm's tables:
/// `sys`'s, with the control registers, the descriptor tables and the flat
/// 64-bit user segments (null data segments; the `FS`/`GS` bases kept).
fn user_sys(mut sys: Sys) -> Sys {
    let gdt = ctrl::default_gdt();
    sys.cr0 = CR0;
    sys.cr4 = CR4;
    sys.efer = EFER;
    sys.xcr0 = XCR0;
    sys.gdtr = TableReg {
        base: GDT_BASE,
        limit: u32::from(GDT_LIMIT),
    };
    // nixvm's IDT and TSS (KVM's): an exception the exit mask doesn't take
    // out of the core is delivered to a `hlt` of its own on the kernel stack
    // (see `X86Vcpu::vectored`).
    sys.idtr = TableReg {
        base: ctrl::IDT_BASE,
        limit: 0xfff,
    };
    sys.ldtr = SegReg::null();
    sys.task = SegReg {
        selector: ctrl::SEL_TSS,
        base: ctrl::TSS_BASE,
        limit: 0x67,
        // A busy 64-bit TSS.
        ar: rsemu::cpu::x86::prot::ar::PRESENT | 0xB << 8,
    };
    sys.segs[usize::from(seg::CS)] = seg_of(USER_CS, gdt[usize::from(USER_CS >> 3)]);
    sys.segs[usize::from(seg::SS)] = seg_of(USER_DS, gdt[usize::from(USER_DS >> 3)]);
    for s in [seg::DS, seg::ES, seg::FS, seg::GS] {
        sys.segs[usize::from(s)] = SegReg::null();
    }
    sys
}

// ---- private GDTs ---------------------------------------------------------

/// The private GDT slots of each pool in use (`ctrl::gdt_slot_va`): a bit
/// per slot.
static SLOTS: Mutex<Vec<(Weak<PhysMem>, [u64; GDT_POOL_SLOTS.div_ceil(64)])>> =
    Mutex::new(Vec::new());

/// Take a free private GDT slot of `phys`.
fn alloc_slot(phys: &Arc<PhysMem>) -> Option<usize> {
    let mut all = SLOTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    all.retain(|(p, _)| p.strong_count() > 0);
    let known = all
        .iter()
        .position(|(p, _)| p.as_ptr() == Arc::as_ptr(phys));
    let i = known.unwrap_or_else(|| {
        all.push((Arc::downgrade(phys), [0; GDT_POOL_SLOTS.div_ceil(64)]));
        all.len() - 1
    });
    let bits = &mut all[i].1;
    let (word, w) = bits.iter_mut().enumerate().find(|(_, w)| **w != u64::MAX)?;
    let slot = word * 64 + w.trailing_ones() as usize;
    if slot >= GDT_POOL_SLOTS {
        return None;
    }
    *w |= 1 << (slot % 64);
    Some(slot)
}

/// Give a slot from [`alloc_slot`] back.
fn free_slot(phys: &Weak<PhysMem>, slot: usize) {
    let mut all = SLOTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, bits)) = all.iter_mut().find(|(p, _)| p.ptr_eq(phys)) {
        bits[slot / 64] &= !(1 << (slot % 64));
    }
}

/// A host thread's private GDT in one pool, and whose TLS entries it holds.
struct ThreadGdt {
    pool: Weak<PhysMem>,
    slot: usize,
    tag: u64,
}

/// A host thread's private GDTs, given back when it ends.
struct ThreadGdts(Vec<ThreadGdt>);

impl Drop for ThreadGdts {
    fn drop(&mut self) {
        for g in &self.0 {
            free_slot(&g.pool, g.slot);
        }
    }
}

thread_local! {
    static THREAD_GDT: RefCell<ThreadGdts> = const { RefCell::new(ThreadGdts(Vec::new())) };
}

/// Tags for a thread's set of TLS entries (0: none in use).
static NEXT_TLS_TAG: AtomicU64 = AtomicU64::new(1);

// ---- the vcpu ---------------------------------------------------------------

/// One x86-64 guest thread on an rsemu x86 core.
#[allow(clippy::struct_excessive_bools)] // independent per-thread flags
pub(super) struct X86Vcpu {
    cpu: X86,
    /// The pool the core's address space maps, once it has run.
    pool: Option<bridge::Pool>,
    /// What the TLB was last flushed for (as the AArch64 vcpu's).
    cr3: u64,
    space_id: u64,
    tlb_gen: u64,
    flush: bool,
    /// The `GDTR` base the core has: the shared GDT, or a private one.
    gdt_base: u64,
    /// This thread's TLS entries (`set_thread_area`) and their tag.
    tls: [u64; GDT_TLS_ENTRIES],
    tls_tag: u64,
    /// The process's LDT as last loaded, and how much of it is backed.
    ldt: Arc<[u64]>,
    ldt_backed: usize,
    /// Where a `sysenter` returns (the 32-bit vDSO's landing pad).
    landing32: Option<u64>,
    kicked: Arc<AtomicBool>,
    single_step: bool,
    /// Stopped at a syscall whose result hasn't been written (see the
    /// AArch64 vcpu's): reported again without running.
    in_syscall: bool,
    /// The pending syscall came in through `int $0x80` (or `sysenter`).
    syscall32: bool,
    /// The length of the pending syscall instruction.
    sys_len: u64,
}

impl std::fmt::Debug for X86Vcpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RsemuX86Vcpu")
            .field("rip", &format_args!("{:#x}", self.cpu.pc()))
            .finish_non_exhaustive()
    }
}

impl X86Vcpu {
    pub(super) fn new(entry: u64, stack: u64) -> Self {
        let cpu = new_core(None);
        cpu.set_sys(user_sys(cpu.sys()));
        cpu.set_regs(user_regs(entry, stack));
        Self {
            cpu,
            pool: None,
            cr3: 0,
            space_id: 0,
            tlb_gen: 0,
            flush: true,
            gdt_base: GDT_BASE,
            tls: [0; GDT_TLS_ENTRIES],
            tls_tag: 0,
            ldt: Arc::from([]),
            ldt_backed: 0,
            landing32: None,
            kicked: Arc::new(AtomicBool::new(false)),
            single_step: false,
            in_syscall: false,
            syscall32: false,
            sys_len: 2,
        }
    }

    /// Point the core at `mem`: its pool, page tables, GDT and LDT.
    fn sync(&mut self, mem: &mut GuestMemory) -> Result<(), VcpuError> {
        if mem.page_table_format() != PtFormat::X86_64 {
            mem.set_guest_arch(Arch::X86_64).map_err(VcpuError::Mem)?;
        }
        let phys = mem.phys_arc();
        if !self.pool.as_ref().is_some_and(|p| p.serves(&phys)) {
            let pool = bridge::Pool::new(Arc::clone(&phys))?;
            self.cpu.attach_space(pool.space());
            self.pool = Some(pool);
            self.flush = true;
        }
        self.landing32 = mem.vdso32_landing();
        let backed = mem.ldt_backed();
        let ldt_moved = !Arc::ptr_eq(&self.ldt, mem.ldt()) || self.ldt_backed != backed;
        if ldt_moved {
            self.ldt = Arc::clone(mem.ldt());
            self.ldt_backed = backed;
        }
        let gdt_base = self.bind_gdt(&phys)?;
        let cr3 = mem.phys_base() + mem.cr3();
        let (id, generation) = (mem.space_id(), mem.tlb_generation());
        if self.flush
            || ldt_moved
            || gdt_base != self.gdt_base
            || cr3 != self.cr3
            || id != self.space_id
            || generation != self.tlb_gen
        {
            let mut sys = self.cpu.sys();
            sys.cr3 = cr3;
            sys.gdtr.base = gdt_base;
            sys.ldtr = if backed == 0 {
                SegReg::null()
            } else {
                SegReg {
                    // Linux's GDT_ENTRY_LDT.
                    selector: 10 << 3,
                    base: ctrl::LDT_VA,
                    limit: (backed * 8 - 1) as u32,
                    ar: rsemu::cpu::x86::prot::ar::PRESENT | 2 << 8,
                }
            };
            // `set_sys` drops the TLB with the old state.
            self.cpu.set_sys(sys);
            self.cr3 = cr3;
            self.gdt_base = gdt_base;
            self.space_id = id;
            self.tlb_gen = generation;
            self.flush = false;
        }
        Ok(())
    }

    /// The GDT this thread runs on: the shared one, or (TLS entries in use)
    /// this host thread's private one, loaded with its entries.
    fn bind_gdt(&self, phys: &Arc<PhysMem>) -> Result<u64, VcpuError> {
        if self.tls_tag == 0 {
            return Ok(GDT_BASE);
        }
        let gdt = self.gdt();
        THREAD_GDT.with(|t| {
            let mut t = t.borrow_mut();
            let me = Arc::downgrade(phys);
            let i = if let Some(i) = t.0.iter().position(|g| g.pool.ptr_eq(&me)) {
                i
            } else {
                let slot = alloc_slot(phys).ok_or_else(|| {
                    VcpuError::Backend("rsemu: more host threads than private GDTs".into())
                })?;
                t.0.push(ThreadGdt {
                    pool: me,
                    slot,
                    tag: 0,
                });
                t.0.len() - 1
            };
            let g = &mut t.0[i];
            if g.tag != self.tls_tag {
                ctrl::write_gdt_slot(phys, g.slot, &gdt);
                g.tag = self.tls_tag;
            }
            Ok(ctrl::gdt_slot_va(g.slot))
        })
    }

    /// Linux's GDT with this thread's TLS entries.
    fn gdt(&self) -> [u64; GDT_ENTRIES] {
        let mut g = ctrl::default_gdt();
        g[GDT_ENTRY_TLS_MIN..GDT_ENTRY_TLS_MIN + GDT_TLS_ENTRIES].copy_from_slice(&self.tls);
        g
    }

    /// The segment a CPL-3 load of `sel` gives, or `None` where it would
    /// fault: not RPL 3, outside its table, not present, a system
    /// descriptor, or not DPL 3. (The null selector is the caller's.)
    fn user_seg(&self, sel: u16) -> Option<SegReg> {
        let idx = usize::from(sel >> 3);
        if sel & 3 != 3 {
            return None;
        }
        let d = if sel & 4 != 0 {
            *self.ldt.get(idx).filter(|_| idx < self.ldt_backed)?
        } else {
            if idx == 0 || idx >= GDT_ENTRIES {
                return None;
            }
            self.gdt()[idx]
        };
        let s = seg_of(sel, d);
        (s.present() && s.is_app() && s.dpl() == 3).then_some(s)
    }

    /// Read-modify-write the system registers.
    fn with_sys(&self, f: impl FnOnce(&mut Sys)) {
        let mut sys = self.cpu.sys();
        f(&mut sys);
        self.cpu.set_sys(sys);
    }

    /// Read-modify-write the register file.
    fn with_regs(&self, f: impl FnOnce(&mut Regs)) {
        let mut regs = self.cpu.regs();
        f(&mut regs);
        self.cpu.set_regs(regs);
    }

    /// Load data segment register `s` with `sel` (or the null selector).
    fn load_seg(&self, s: u8, sel: u16) -> bool {
        let loaded = if sel & !3 == 0 {
            SegReg {
                selector: sel,
                ..SegReg::null()
            }
        } else {
            match self.user_seg(sel) {
                Some(d) if d.is_data() || d.readable() => d,
                _ => return false,
            }
        };
        self.with_sys(|sys| {
            sys.segs[usize::from(s)] = loaded;
            // In 64-bit mode `FS`/`GS` address through the base MSRs, which a
            // non-null load sets to the descriptor's 32-bit base.
            if loaded.present() {
                match s {
                    seg::FS => sys.fs_base = loaded.base & 0xffff_ffff,
                    seg::GS => sys.gs_base = loaded.base & 0xffff_ffff,
                    _ => {}
                }
            }
        });
        self.with_regs(|r| r.set_segment(s, sel));
        true
    }

    /// What an exit the core took means to the kernel, or `None` when the
    /// guest runs on (a `sysenter` whose stack couldn't be read).
    fn exit_of(&mut self, e: CoreExit, mem: &GuestMemory) -> Option<Exit> {
        match e.reason {
            ExitReason::SYSCALL => self.syscall_exit(e, mem),
            ExitReason::BREAKPOINT => {
                // `int3` (CC) or `int1` (F1): traps, the pc past them.
                let mut b = [0u8; 1];
                let code = if mem.read(e.pc, &mut b).is_ok() && b[0] == 0xF1 {
                    1
                } else {
                    3
                };
                let pc = e.pc + u64::from(e.len);
                self.cpu.set_pc(pc);
                Some(Exit::Breakpoint { pc, code })
            }
            ExitReason::FAULT => Some(self.fault(e)),
            ExitReason::HALT if self.cpu.regs().cs & 3 == 0 => Some(self.vectored(e.pc, mem)),
            ExitReason::HALT => Some(Exit::Interrupted),
            ExitReason::SHUTDOWN => Some(Exit::Halt),
            _ => Some(Exit::IllegalInstruction { pc: e.pc }),
        }
    }

    /// The core stopped at CPL 0, past the `hlt` of an exception's gate in
    /// nixvm's IDT (`ctrl::exc_tramp_va`): the guest took an exception the
    /// exit mask doesn't cover — the single-step `#DB` of a `TF` it set
    /// itself. Return to the user state the CPU pushed on the kernel stack and
    /// report what the exception was, as the KVM backend does.
    fn vectored(&mut self, resume: u64, mem: &GuestMemory) -> Exit {
        let tramp = resume.wrapping_sub(1);
        let Some(&vector) = ctrl::EXC_VECTORS
            .iter()
            .chain(&[ctrl::INT80_VECTOR])
            .find(|&&v| ctrl::exc_tramp_va(v) == tramp)
        else {
            return Exit::Halt;
        };
        let mut regs = self.cpu.regs();
        let has_code = matches!(vector, 8 | 10..=14 | 17);
        let ksp = regs.rsp + if has_code { 8 } else { 0 };
        let phys = mem.phys_arc();
        let kstack = mem.kstack_pa();
        let at = |va: u64| phys.read_u64(kstack + (va & (crate::vcpu::mem::PAGE_SIZE - 1)));
        let (rip, cs, rflags, rsp, ss) = (
            at(ksp),
            at(ksp + 8),
            at(ksp + 16),
            at(ksp + 24),
            at(ksp + 32),
        );
        let (cs, ss) = (cs as u16, ss as u16);
        let code = self.user_seg(cs).filter(|c| c.is_code());
        let stack = self.user_seg(ss);
        let (cs, code) = code.map_or_else(
            || {
                (
                    USER_CS,
                    seg_of(USER_CS, ctrl::default_gdt()[usize::from(USER_CS >> 3)]),
                )
            },
            |c| (cs, c),
        );
        self.with_sys(|sys| {
            sys.segs[usize::from(seg::CS)] = code;
            sys.segs[usize::from(seg::SS)] = stack.unwrap_or_else(SegReg::null);
        });
        regs.rip = rip;
        regs.rsp = rsp;
        regs.eflags = (rflags as u32 & USER_FLAGS) | flags::ALWAYS_SET | flags::IF;
        regs.cs = cs;
        regs.ss = if stack.is_some() { ss } else { 0 };
        self.cpu.set_regs(regs);
        match vector as u8 {
            vec::DB => Exit::DebugTrap {
                pc: rip,
                dr6: DR6_BS,
            },
            vec::BP => Exit::Breakpoint { pc: rip, code: 3 },
            vec::UD => Exit::IllegalInstruction { pc: rip },
            vec::DE => Exit::ArithmeticFault {
                pc: rip,
                code: 1,
                vector: 0,
            },
            vec::AC => Exit::Misaligned {
                addr: 0,
                write: false,
            },
            _ => Exit::ProtectionFault { pc: rip },
        }
    }

    /// A `syscall`, `int $0x80`, `int $3` or `sysenter` exit.
    fn syscall_exit(&mut self, e: CoreExit, mem: &GuestMemory) -> Option<Exit> {
        let len = u64::from(e.len).max(2);
        let mut op = [0u8; 2];
        if mem.read(e.pc + len - 2, &mut op).is_err() {
            return Some(Exit::IllegalInstruction { pc: e.pc });
        }
        match op {
            [0x0F, 0x05] | [0xCD, 0x80] => {
                // rsemu leaves rip past it; the kernel expects it on it.
                // `syscall` itself leaves the return address in `rcx` and
                // the flags in `r11` (rsemu's host exit bypasses that).
                if op[0] == 0x0F {
                    self.with_regs(|r| {
                        r.rcx = e.pc + len;
                        r.r[3] = u64::from(r.eflags & !flags::RF);
                    });
                }
                self.cpu.set_pc(e.pc);
                self.sys_len = len;
                self.syscall32 = op[0] == 0xCD;
                self.in_syscall = true;
                Some(Exit::Syscall)
            }
            [0xCD, 0x03] => Some(Exit::Breakpoint {
                pc: e.pc + len,
                code: 3,
            }),
            [0x0F, 0x34] => self.sysenter(e.pc, mem),
            _ => {
                self.cpu.set_pc(e.pc);
                Some(Exit::IllegalInstruction { pc: e.pc })
            }
        }
    }

    /// `sysenter` from the 32-bit vDSO (`mov %esp,%ebp; sysenter`): back in
    /// 32-bit user mode at the `int $0x80` before its landing pad, with the
    /// sixth argument loaded from the user stack into `%ebp` — the syscall
    /// Linux's `do_fast_syscall_32` makes of it.
    fn sysenter(&mut self, pc: u64, mem: &GuestMemory) -> Option<Exit> {
        let (Some(landing), Some(cs)) = (self.landing32, self.user_seg(USER32_CS)) else {
            self.cpu.set_pc(pc);
            return Some(Exit::ProtectionFault { pc });
        };
        let ss = self.user_seg(USER_DS);
        let mut regs = self.cpu.regs();
        let sp = regs.rbp & 0xffff_ffff;
        let arg6 = mem.read_u32(sp).ok();
        self.with_sys(|sys| {
            sys.segs[usize::from(seg::CS)] = cs;
            if let Some(ss) = ss {
                sys.segs[usize::from(seg::SS)] = ss;
            }
        });
        regs.cs = USER32_CS;
        regs.ss = USER_DS;
        regs.rsp = sp;
        let exit = if let Some(v) = arg6 {
            regs.rbp = u64::from(v);
            regs.rip = landing.wrapping_sub(2);
            self.sys_len = 2;
            self.syscall32 = true;
            self.in_syscall = true;
            Some(Exit::Syscall)
        } else {
            regs.rax = u64::from(-14i32 as u32); // -EFAULT
            regs.rip = landing;
            None
        };
        self.cpu.set_regs(regs);
        exit
    }

    /// An exception an instruction raised, the core back on it.
    fn fault(&mut self, e: CoreExit) -> Exit {
        let pc = e.pc;
        match FaultDetail::from_detail(e.detail).vector {
            vec::PF => Exit::MemFault {
                addr: e.address,
                write: e.access == Access::Write,
            },
            vec::DE => Exit::ArithmeticFault {
                pc,
                code: 1, // FPE_INTDIV
                vector: 0,
            },
            vec::DB => Exit::DebugTrap {
                pc: self.cpu.pc(),
                dr6: DR6_BS,
            },
            vec::BP => Exit::Breakpoint {
                pc: self.cpu.pc(),
                code: 3,
            },
            vec::UD | vec::NM => Exit::IllegalInstruction { pc },
            vec::MF => {
                let x = self.cpu.x87();
                let err = u32::from(x.status & !x.control & 0x3f);
                Exit::ArithmeticFault {
                    pc,
                    code: crate::vcpu::interp_x86::fpe_code(err),
                    vector: 16,
                }
            }
            vec::XM => {
                let m = self.cpu.sse().mxcsr;
                Exit::ArithmeticFault {
                    pc,
                    code: crate::vcpu::interp_x86::fpe_code(m & !(m >> 7) & 0x3f),
                    vector: 19,
                }
            }
            vec::AC => Exit::Misaligned {
                addr: 0,
                write: false,
            },
            _ => Exit::ProtectionFault { pc },
        }
    }

    /// One instruction, for an armed single step.
    fn step(&mut self, mem: &GuestMemory) -> Exit {
        self.single_step = false;
        let (_, exit) = self.cpu.step_to_exit();
        if let Some(e) = exit
            && let Some(exit) = self.exit_of(e, mem)
        {
            // A memory fault didn't complete the instruction: the step stays
            // armed for when it runs again (`Vcpu::set_single_step`), as
            // after a copy-on-write fault the kernel resolves.
            if matches!(exit, Exit::MemFault { .. }) {
                self.single_step = true;
            }
            return exit;
        }
        Exit::DebugTrap {
            pc: self.cpu.pc(),
            dr6: DR6_BS,
        }
    }

    /// The standard-format `XSAVE` area of the x87, SSE and AVX state (see
    /// [`Vcpu::simd_state`]).
    fn xsave_image(&self) -> Vec<u8> {
        let (x, s) = (self.cpu.x87(), self.cpu.sse());
        let mut out = vec![0u8; crate::vcpu::X86_XSAVE_SIZE];
        out[0..2].copy_from_slice(&x.control.to_le_bytes());
        out[2..4].copy_from_slice(&x.status.to_le_bytes());
        // The abridged tag: a bit per physical register, set unless empty.
        out[4] = (0..8u8).fold(0, |t, p| {
            t | (u8::from(!matches!(x.tag_at(p), Tag::Empty)) << p)
        });
        out[6..8].copy_from_slice(&(x.last_op & 0x7ff).to_le_bytes());
        out[8..16].copy_from_slice(&x.last_ip.to_le_bytes());
        out[16..24].copy_from_slice(&x.last_dp.to_le_bytes());
        out[24..28].copy_from_slice(&s.mxcsr.to_le_bytes());
        out[28..32].copy_from_slice(&rsemu::cpu::x86::fpu::mxcsr::SUPPORTED.to_le_bytes());
        for i in 0..8u8 {
            let r = x.raw(i);
            let o = 32 + 16 * usize::from(i);
            out[o..o + 8].copy_from_slice(&r.sig.to_le_bytes());
            out[o + 8..o + 10].copy_from_slice(&r.sign_exp.to_le_bytes());
        }
        for (i, v) in s.xmm.iter().enumerate() {
            out[160 + 16 * i..168 + 16 * i].copy_from_slice(&v[0].to_le_bytes());
            out[168 + 16 * i..176 + 16 * i].copy_from_slice(&v[1].to_le_bytes());
        }
        out[512..520].copy_from_slice(&XCR0.to_le_bytes());
        for (i, v) in s.ymm_hi.iter().enumerate() {
            out[576 + 16 * i..584 + 16 * i].copy_from_slice(&v[0].to_le_bytes());
            out[584 + 16 * i..592 + 16 * i].copy_from_slice(&v[1].to_le_bytes());
        }
        out
    }

    /// Load an `XSAVE` area or a bare `FXSAVE` image (see
    /// [`Vcpu::set_simd_state`]); a component whose `XSTATE_BV` bit is clear
    /// returns to its initial state, and an `MXCSR` with reserved bits set
    /// leaves everything as it was.
    fn xrstor_image(&self, bytes: &[u8]) {
        if bytes.len() < 512 {
            return;
        }
        let u16_at = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]);
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let bv = if bytes.len() >= crate::vcpu::X86_XSAVE_SIZE {
            u64_at(512) & XCR0
        } else {
            xcr0::X87 | xcr0::SSE
        };
        let mxcsr = u32_at(24);
        if bv & xcr0::SSE != 0 && mxcsr & !rsemu::cpu::x86::fpu::mxcsr::SUPPORTED != 0 {
            return;
        }
        let mut x = X87::new();
        if bv & xcr0::X87 != 0 {
            x.control = u16_at(0);
            x.status = u16_at(2);
            x.last_op = u16_at(6) & 0x7ff;
            x.last_ip = u64_at(8);
            x.last_dp = u64_at(16);
            let top = x.top();
            for i in 0..8u8 {
                let o = 32 + 16 * usize::from(i);
                let p = (top + i) & 7;
                let r = F80 {
                    sig: u64_at(o),
                    sign_exp: u16_at(o + 8),
                };
                x.regs[usize::from(p)] = r;
            }
            let abridged = bytes[4];
            for p in 0..8u8 {
                let tag = if abridged >> p & 1 == 0 {
                    Tag::Empty
                } else {
                    Tag::of(x.regs[usize::from(p)])
                };
                x.set_tag_at(p, tag);
            }
        }
        let mut s = Sse::new();
        if bv & xcr0::SSE != 0 {
            s.mxcsr = mxcsr;
            for (i, v) in s.xmm.iter_mut().enumerate() {
                *v = [u64_at(160 + 16 * i), u64_at(168 + 16 * i)];
            }
        } else {
            // `XRSTOR` leaves `MXCSR` alone when only the registers are
            // initialised (its own `XSTATE_BV` bit is SSE's, though, and
            // Linux's frames always have it).
            s.mxcsr = self.cpu.sse().mxcsr;
        }
        if bv & xcr0::AVX != 0 {
            for (i, v) in s.ymm_hi.iter_mut().enumerate() {
                *v = [u64_at(576 + 16 * i), u64_at(584 + 16 * i)];
            }
        }
        self.cpu.set_x87(x);
        self.cpu.set_sse(s);
    }
}

impl Vcpu for X86Vcpu {
    fn run(&mut self, mem: &mut GuestMemory) -> Result<Exit, VcpuError> {
        if self.in_syscall {
            return Ok(Exit::Syscall);
        }
        self.sync(mem)?;
        if self.single_step {
            return Ok(self.step(mem));
        }
        let deadline = crate::vcpu::preempt_quantum().map(|q| crate::clock::now_monotonic() + q);
        let mut spent = 0u64;
        loop {
            if self.kicked.swap(false, Ordering::Relaxed)
                || mem.kernel_due()
                || crate::vcpu::yield_due()
                || deadline.is_some_and(|d| crate::clock::now_monotonic() >= d)
            {
                return Ok(Exit::Interrupted);
            }
            let run = self.cpu.run_to_exit_ticks(CHUNK);
            spent += run.consumed.ticks;
            if let Some(e) = run.exit {
                if let Some(exit) = self.exit_of(e, mem) {
                    return Ok(exit);
                }
            } else if run.consumed.ticks == 0 {
                return Ok(Exit::Interrupted);
            }
            if spent >= MAX_TICKS {
                return Ok(Exit::Interrupted);
            }
        }
    }

    fn syscall_nr(&self) -> u64 {
        let rax = self.cpu.regs().rax;
        if self.syscall32 {
            rax & 0xffff_ffff
        } else {
            rax
        }
    }

    fn syscall_ia32(&self) -> bool {
        self.syscall32
    }

    fn fast_syscall32(&self) -> crate::vcpu::vdso32::FastEntry {
        // The core is a `GenuineIntel` one: 32-bit code enters with
        // `sysenter` (`syscall` is `#UD` outside 64-bit mode there).
        crate::vcpu::vdso32::FastEntry::Sysenter
    }

    fn syscall_args(&self) -> [u64; 6] {
        let r = self.cpu.regs();
        if self.syscall32 {
            return [r.rbx, r.rcx, r.rdx, r.rsi, r.rdi, r.rbp].map(|v| v & 0xffff_ffff);
        }
        [r.rdi, r.rsi, r.rdx, r.r[2], r.r[0], r.r[1]]
    }

    fn set_syscall_ret(&mut self, value: u64) {
        let len = self.sys_len;
        self.with_regs(|r| {
            r.rax = value;
            r.rip = r.rip.wrapping_add(len);
        });
        self.in_syscall = false;
        self.syscall32 = false;
    }

    fn reg(&self, idx: usize) -> u64 {
        if idx < 16 {
            self.cpu.regs().qword(idx as u8)
        } else {
            0
        }
    }

    fn set_reg(&mut self, idx: usize, value: u64) {
        if idx < 16 {
            self.with_regs(|r| r.set_qword(idx as u8, value));
        }
    }

    fn pc(&self) -> u64 {
        self.cpu.pc()
    }

    fn set_pc(&mut self, pc: u64) {
        self.in_syscall = false;
        self.cpu.set_pc(pc);
    }

    fn syscall_ip(&self) -> u64 {
        self.cpu.pc().wrapping_add(self.sys_len)
    }

    fn sp(&self) -> u64 {
        self.cpu.sp()
    }

    fn set_sp(&mut self, sp: u64) {
        self.cpu.set_sp(sp);
    }

    fn rflags(&self) -> u64 {
        u64::from(self.cpu.regs().eflags)
    }

    fn set_rflags(&mut self, value: u64) {
        self.with_regs(|r| {
            r.eflags = (value as u32 & USER_FLAGS) | flags::ALWAYS_SET | flags::IF;
        });
    }

    fn simd_state(&self) -> Vec<u8> {
        self.xsave_image()
    }

    fn set_simd_state(&mut self, bytes: &[u8]) {
        self.xrstor_image(bytes);
    }

    fn set_tls(&mut self, value: u64) {
        // `ARCH_SET_FS`: the null selector, then the base.
        self.with_sys(|sys| {
            sys.segs[usize::from(seg::FS)] = SegReg::null();
            sys.fs_base = value;
        });
        self.with_regs(|r| r.fs = 0);
    }

    fn set_gs_base(&mut self, value: u64) -> bool {
        self.with_sys(|sys| {
            sys.segs[usize::from(seg::GS)] = SegReg::null();
            sys.gs_base = value;
        });
        self.with_regs(|r| r.gs = 0);
        true
    }

    fn gs_base(&self) -> u64 {
        self.cpu.sys().gs_base
    }

    fn syscall_fast32(&self) -> bool {
        false
    }

    fn user_segments(&self) -> (u16, u16) {
        let r = self.cpu.regs();
        (r.cs, r.ss)
    }

    fn set_user_segments(&mut self, cs: u16, ss: u16) -> bool {
        let Some(code) = self.user_seg(cs).filter(|s| s.is_code()) else {
            return false;
        };
        let Some(stack) = self.user_seg(ss).filter(|s| s.writable()) else {
            return false;
        };
        self.with_sys(|sys| {
            sys.segs[usize::from(seg::CS)] = code;
            sys.segs[usize::from(seg::SS)] = stack;
        });
        self.with_regs(|r| {
            r.cs = cs;
            r.ss = ss;
        });
        self.in_syscall = false;
        self.syscall32 = false;
        true
    }

    fn segment_selector(&self, s: usize) -> u16 {
        if s < seg::COUNT {
            self.cpu.regs().segment(s as u8)
        } else {
            0
        }
    }

    fn load_data_segment(&mut self, s: usize, sel: u16) -> bool {
        let s = s as u8;
        matches!(s, seg::ES | seg::DS | seg::FS | seg::GS) && self.load_seg(s, sel)
    }

    fn tls_desc(&self, i: usize) -> u64 {
        self.tls.get(i).copied().unwrap_or(0)
    }

    fn set_tls_desc(&mut self, i: usize, desc: u64) -> bool {
        if i >= GDT_TLS_ENTRIES {
            return false;
        }
        self.tls[i] = desc;
        self.tls_tag = if self.tls.iter().all(|&d| d == 0) {
            0
        } else {
            NEXT_TLS_TAG.fetch_add(1, Ordering::Relaxed)
        };
        // A data segment register holding the selector is reloaded from the
        // new descriptor (or nulled, if it is gone), as Linux does.
        let sel = ((GDT_ENTRY_TLS_MIN + i) << 3) as u16 | 3;
        let regs = self.cpu.regs();
        for s in [seg::DS, seg::ES, seg::FS, seg::GS] {
            if regs.segment(s) == sel && !self.load_seg(s, sel) {
                self.load_seg(s, 0);
            }
        }
        true
    }

    fn set_single_step(&mut self, on: bool) {
        self.single_step = on;
    }

    fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
        let cpu = new_core(self.pool.as_ref().map(bridge::Pool::space));
        cpu.set_regs(self.cpu.regs());
        cpu.set_sys(self.cpu.sys());
        cpu.set_x87(self.cpu.x87());
        cpu.set_sse(self.cpu.sse());
        cpu.set_cycles(self.cpu.tsc());
        Ok(Box::new(Self {
            cpu,
            pool: self.pool.clone(),
            cr3: self.cr3,
            space_id: self.space_id,
            tlb_gen: self.tlb_gen,
            // The child runs on its own (forked) tables.
            flush: true,
            gdt_base: self.gdt_base,
            tls: self.tls,
            tls_tag: self.tls_tag,
            ldt: Arc::clone(&self.ldt),
            ldt_backed: self.ldt_backed,
            landing32: self.landing32,
            kicked: Arc::new(AtomicBool::new(false)),
            single_step: false,
            in_syscall: self.in_syscall,
            syscall32: self.syscall32,
            sys_len: self.sys_len,
        }))
    }

    fn reset(&mut self, entry: u64, sp: u64) {
        // 64-bit mode, Linux's selectors, no TLS entries (`flush_thread`).
        self.tls = [0; GDT_TLS_ENTRIES];
        self.tls_tag = 0;
        self.with_sys(|sys| {
            *sys = user_sys(*sys);
            sys.fs_base = 0;
            sys.gs_base = 0;
        });
        self.cpu.set_regs(user_regs(entry, sp));
        self.cpu.set_x87(X87::new());
        self.cpu.set_sse(Sse::new());
        self.single_step = false;
        self.in_syscall = false;
        self.syscall32 = false;
        self.sys_len = 2;
        // execve freed the old image's tables.
        self.flush = true;
    }

    fn flush_tlb(&mut self) {
        self.flush = true;
    }

    fn settle_syscall_return(&mut self) {
        self.in_syscall = false;
    }

    fn async_signal_boundary(&self) -> bool {
        !self.in_syscall
    }

    /// A trapped syscall's pc is already back on the instruction (see
    /// `exit_of`): forgetting that it was trapped makes the next run issue it
    /// again, as a blocked one is.
    /// (An `int $0x80` too, and a `sysenter`, made the vDSO's `int $0x80`
    /// with its sixth argument in `ebp`.)
    fn quiesce(&mut self) -> crate::vcpu::Quiesced {
        self.in_syscall = false;
        self.syscall32 = false;
        crate::vcpu::Quiesced::Ready
    }

    fn load_ldt(&mut self, mem: &GuestMemory) {
        self.ldt = Arc::clone(mem.ldt());
        self.ldt_backed = mem.ldt_backed();
        // `LDTR` itself is loaded at the next run.
        self.flush = true;
    }

    fn kicker(&self) -> Option<Kick> {
        let kicked = Arc::clone(&self.kicked);
        Some(Arc::new(move || kicked.store(true, Ordering::Relaxed)))
    }
}

#[cfg(test)]
#[path = "tests_x86.rs"]
mod tests;
