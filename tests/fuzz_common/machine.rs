//! A machine whose guest is a script: the real [`Kernel`], its scheduler,
//! signal delivery, `fork`, `execve` and the compat tables, driven by a
//! [`Vcpu`] that executes no instruction. Each time the kernel runs a task its
//! vcpu asks a [`Script`] for that task's next move (a system call with its
//! registers, after writing its argument blocks to guest memory, or a fault)
//! and reports it as the exit. So a hostile guest's whole kernel-facing
//! behaviour is reachable at the speed of the kernel alone, through the
//! library's public API.
//!
//! The guest's address space is a real one, loaded from a small ELF by the
//! real loader (so `execve` of the same file lays it out again): a page of
//! "code", a writable scratch area the scripts put arguments in, a read-only
//! page, and the stack.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use nixvm::abi::Arch;
use nixvm::abi::arch::{self, Sysno};
use nixvm::fs::{CgroupFs, CgroupTree, DevFs, MountFs, MountTable, Overlay, ProcFs, SysFs, TmpFs};
use nixvm::kernel::{Kernel, Pumped};
use nixvm::limits::Limits;
use nixvm::loader::{ProcessSpec, load_static};
use nixvm::resources::Resources;
use nixvm::vcpu::mem::{DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE, PAGE_SIZE};
use nixvm::vcpu::{Backend, Exit, GuestMemory, PacCpu, PauthKeys, Quiesced, Vcpu, VcpuError};

/// The page the tasks' program counters walk.
pub const CODE: u64 = 0x40_0000;
/// Writable memory for argument blocks: paths, structures, buffers.
pub const SCRATCH: u64 = 0x50_0000;
pub const SCRATCH_LEN: u64 = 0x2_0000;
/// One read-only page.
pub const RO: u64 = 0x60_0000;
/// Nothing is mapped here (unless the guest maps it).
pub const HOLE: u64 = 0x70_0000;
/// Guest RAM.
pub const PHYS: u64 = 48 << 20;

/// The program every task "runs": three segments at the addresses above.
/// `class32` makes it an i386 or 32-bit ARM one, so that `execve` of it
/// turns the task into a compat task.
pub fn elf(arch: Arch, class32: bool) -> Vec<u8> {
    let segs: [(u64, u64, u64, u32); 3] = [
        // vaddr, filesz, memsz, flags
        (CODE, 0x400, 0x1000, 5),
        (SCRATCH, 0, SCRATCH_LEN, 6),
        (RO, 0x10, 0x1000, 4),
    ];
    let mut f = vec![0u8; 0x400];
    f[0..4].copy_from_slice(b"\x7fELF");
    f[4] = if class32 { 1 } else { 2 };
    f[5] = 1;
    f[6] = 1;
    f[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    let machine: u16 = match (arch, class32) {
        (Arch::X86_64, false) => 62,
        (Arch::X86_64, true) => 3,
        (Arch::Aarch64, false) => 183,
        (Arch::Aarch64, true) => 40,
    };
    f[18..20].copy_from_slice(&machine.to_le_bytes());
    f[20..24].copy_from_slice(&1u32.to_le_bytes());
    let entry = CODE + 0x200;
    if class32 {
        f[24..28].copy_from_slice(&(entry as u32).to_le_bytes());
        f[28..32].copy_from_slice(&52u32.to_le_bytes()); // e_phoff
        if machine == 40 {
            f[36..40].copy_from_slice(&0x0500_0000u32.to_le_bytes()); // EABI v5
        }
        f[40..42].copy_from_slice(&52u16.to_le_bytes());
        f[42..44].copy_from_slice(&32u16.to_le_bytes());
        f[44..46].copy_from_slice(&(segs.len() as u16).to_le_bytes());
        for (i, (vaddr, filesz, memsz, flags)) in segs.into_iter().enumerate() {
            let p = 52 + i * 32;
            let w = |f: &mut Vec<u8>, o: usize, v: u64| {
                f[p + o..p + o + 4].copy_from_slice(&(v as u32).to_le_bytes());
            };
            w(&mut f, 0, 1); // PT_LOAD
            w(&mut f, 4, 0);
            w(&mut f, 8, vaddr);
            w(&mut f, 12, vaddr);
            w(&mut f, 16, filesz);
            w(&mut f, 20, memsz);
            w(&mut f, 24, u64::from(flags));
            w(&mut f, 28, 0x1000);
        }
    } else {
        f[24..32].copy_from_slice(&entry.to_le_bytes());
        f[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        f[52..54].copy_from_slice(&64u16.to_le_bytes());
        f[54..56].copy_from_slice(&56u16.to_le_bytes());
        f[56..58].copy_from_slice(&(segs.len() as u16).to_le_bytes());
        for (i, (vaddr, filesz, memsz, flags)) in segs.into_iter().enumerate() {
            let p = 64 + i * 56;
            f[p..p + 4].copy_from_slice(&1u32.to_le_bytes());
            f[p + 4..p + 8].copy_from_slice(&flags.to_le_bytes());
            f[p + 16..p + 24].copy_from_slice(&vaddr.to_le_bytes());
            f[p + 24..p + 32].copy_from_slice(&vaddr.to_le_bytes());
            f[p + 32..p + 40].copy_from_slice(&filesz.to_le_bytes());
            f[p + 40..p + 48].copy_from_slice(&memsz.to_le_bytes());
            f[p + 48..p + 56].copy_from_slice(&0x1000u64.to_le_bytes());
        }
    }
    f
}

// ---- what a task does next ---------------------------------------------------------

/// One move of a task.
#[derive(Clone, Debug, PartialEq)]
pub enum What {
    /// A system call: the raw number and the six argument registers.
    /// `compat` makes it a 32-bit one from a 64-bit x86 task (`int $0x80`);
    /// a 32-bit task's calls are 32-bit ones whatever this says.
    Sys {
        nr: u64,
        args: [u64; 6],
        compat: bool,
    },
    /// Any other way out of user mode: a fault, a trap, an interrupt.
    Leave(Exit),
}

/// A move, with the guest memory written and the stack pointer set first.
#[derive(Clone, Debug, PartialEq)]
pub struct Op {
    pub task: u32,
    pub pokes: Vec<(u64, Vec<u8>)>,
    pub sp: Option<u64>,
    pub what: What,
}

impl Op {
    pub fn sys(task: u32, nr: u64, args: [u64; 6]) -> Self {
        Self {
            task,
            pokes: Vec::new(),
            sp: None,
            what: What::Sys {
                nr,
                args,
                compat: false,
            },
        }
    }

    pub fn leave(task: u32, exit: Exit) -> Self {
        Self {
            task,
            pokes: Vec::new(),
            sp: None,
            what: What::Leave(exit),
        }
    }

    #[must_use]
    pub fn poke(mut self, addr: u64, bytes: &[u8]) -> Self {
        self.pokes.push((addr, bytes.to_vec()));
        self
    }

    #[must_use]
    pub fn sp(mut self, sp: u64) -> Self {
        self.sp = Some(sp);
        self
    }

    #[must_use]
    pub fn compat(mut self) -> Self {
        if let What::Sys { compat, .. } = &mut self.what {
            *compat = true;
        }
        self
    }

    /// This move as the Rust expression that makes it, for a regression test.
    pub fn code(&self, arch: Arch, mode32: bool) -> String {
        let mut s = match &self.what {
            What::Sys { nr, args, compat } => {
                let name = if *compat || mode32 {
                    let nr64 = match arch {
                        Arch::X86_64 => arch::i386::entry(*nr).nr64(),
                        Arch::Aarch64 => arch::arm::entry(*nr).nr64(),
                    };
                    match nr64 {
                        Some(n) if n != u64::MAX => {
                            format!("32-bit {:?}", arch::decode(arch, n))
                        }
                        _ => String::from("32-bit"),
                    }
                } else {
                    format!("{:?}", arch::decode(arch, *nr))
                };
                let a: Vec<String> = args.iter().map(|a| format!("{a:#x}")).collect();
                format!(
                    "Op::sys({}, {nr}, [{}]){} /* {name} */",
                    self.task,
                    a.join(", "),
                    if *compat { ".compat()" } else { "" }
                )
            }
            What::Leave(e) => format!("Op::leave({}, Exit::{e:?})", self.task),
        };
        if let Some(sp) = self.sp {
            s.push_str(&format!(".sp({sp:#x})"));
        }
        for (addr, bytes) in &self.pokes {
            s.push_str(&format!(
                "\n        .poke({addr:#x}, {})",
                super::literal(bytes)
            ));
        }
        s
    }
}

/// What decides the tasks' moves.
pub trait Script: Send {
    /// The next move of `task`, which may read and prepare `mem`; `None`
    /// when it has no more (the task then exits).
    fn next(&mut self, task: u32, mode32: bool, mem: &mut GuestMemory) -> Option<Op>;
    /// What the system call `op` returned.
    fn result(&mut self, _task: u32, _op: &Op, _ret: u64) {}
    /// `parent`'s `fork`/`clone` made task `child`.
    fn forked(&mut self, _parent: u32, _child: u32) {}
}

/// A fixed list of moves, each task taking its own in order.
pub struct Replay {
    per_task: BTreeMap<u32, VecDeque<Op>>,
}

impl Replay {
    pub fn new(ops: &[Op]) -> Self {
        let mut per_task: BTreeMap<u32, VecDeque<Op>> = BTreeMap::new();
        for op in ops {
            per_task.entry(op.task).or_default().push_back(op.clone());
        }
        Self { per_task }
    }
}

impl Script for Replay {
    fn next(&mut self, task: u32, _mode32: bool, _mem: &mut GuestMemory) -> Option<Op> {
        self.per_task.get_mut(&task)?.pop_front()
    }
}

/// Calls of [`Kernel::pump`] by [`Machine::run`], in all: with the ticks a
/// vcpu counts (its `run` calls), this tells a kernel that keeps coming back
/// to its caller from one that spins inside a single pump.
pub static PUMPS: AtomicU64 = AtomicU64::new(0);

/// How many times in a row a task may issue again a call it has already
/// issued (one that blocked and was woken, or that the kernel sent it back
/// to) before it moves on.
const REISSUES: u32 = 64;

/// The time budget of one pump of [`Machine::run`]: long, for a budget that
/// runs out ends a task's slice where the clock says, and the tasks of a
/// case then take turns differently from one run of its seed to the next.
pub const PUMP_BUDGET: std::time::Duration = std::time::Duration::from_millis(250);

/// How many budgets in a row [`Machine::run`] lets the kernel stay busy
/// without a task making a move: three seconds, less what the pumps waited
/// for a CPU (a budget is the clock's, and one that passes with this thread
/// kept off its CPU by a loaded host is no work done, and no move missed).
const BUSY_BUDGETS: u32 = 12;

/// How many exits [`Machine::run`] lets the tasks make once the script's
/// moves are used up, before it gives up on a guest whose exits don't end it.
const OVERTIME: u64 = 4096;

/// What the tasks' vcpus share.
pub struct Shared {
    pub script: Box<dyn Script>,
    /// Every move made, in the order the kernel ran them.
    pub trace: Vec<Op>,
    /// What each answered system call returned, in the order they returned.
    pub rets: Vec<i64>,
    /// Moves left before every task exits.
    pub budget: u64,
    /// Moves made, those exits included (which `trace` doesn't hold).
    issued: u64,
    next_task: u32,
}

type Sh = Arc<Mutex<Shared>>;

fn lock(sh: &Sh) -> MutexGuard<'_, Shared> {
    sh.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A vcpu that executes no instruction: it reports its task's next scripted
/// move. It keeps registers as the software CPUs do (the program counter
/// stays on the "instruction" of a system call until the call is answered,
/// so a call the kernel leaves unanswered, blocked or interrupted, is issued
/// again when the task comes back to that address).
pub struct ScriptVcpu {
    sh: Sh,
    tick: Arc<AtomicU64>,
    arch: Arch,
    task: u32,
    regs: [u64; 32],
    sp64: u64,
    pc: u64,
    flags: u64,
    /// A compat task (an i386 one, an AArch32 one).
    mode32: bool,
    /// The call in flight came through the i386 entry.
    call32: bool,
    /// Calls issued and not answered, by the address they were issued at.
    pending: Vec<(u64, Op)>,
    /// Runs in a row that issued such a call again instead of a new move.
    again: u32,
    step: bool,
    simd: Vec<u8>,
    tls: u64,
    tls_ro: u64,
    gs: u64,
    tls_desc: [u64; 3],
    /// The pointer-authentication keys the kernel gave the task: nothing
    /// signs with them here, but the kernel keeps them in the task's vcpu
    /// and its `prctl` and `ptrace` options read and write them.
    pauth: Option<PauthKeys>,
}

impl ScriptVcpu {
    fn new(sh: Sh, tick: Arc<AtomicU64>, arch: Arch, entry: u64, sp: u64) -> Self {
        let task = {
            let mut s = lock(&sh);
            s.next_task += 1;
            s.next_task - 1
        };
        let mut v = Self {
            sh,
            tick,
            arch,
            task,
            regs: [0; 32],
            sp64: 0,
            pc: entry,
            flags: 0x202,
            mode32: false,
            call32: false,
            pending: Vec::new(),
            again: 0,
            step: false,
            simd: Vec::new(),
            tls: 0,
            tls_ro: 0,
            gs: 0,
            tls_desc: [0; 3],
            pauth: None,
        };
        v.set_sp(sp);
        v
    }

    fn insn_len(&self) -> u64 {
        match self.arch {
            Arch::X86_64 => 2,
            Arch::Aarch64 => 4,
        }
    }

    /// The registers a system call's number and arguments are in.
    fn call_regs(&self) -> (usize, [usize; 6]) {
        match (self.arch, self.call32 || self.mode32) {
            (Arch::X86_64, false) => (0, [7, 6, 2, 10, 8, 9]),
            (Arch::X86_64, true) => (0, [3, 1, 2, 6, 7, 5]),
            (Arch::Aarch64, false) => (8, [0, 1, 2, 3, 4, 5]),
            (Arch::Aarch64, true) => (7, [0, 1, 2, 3, 4, 5]),
        }
    }

    fn exit_op(&self) -> Op {
        let nr = match (self.arch, self.mode32) {
            (Arch::X86_64, false) => 231,
            (Arch::X86_64, true) => 252,
            (Arch::Aarch64, false) => 94,
            (Arch::Aarch64, true) => 248,
        };
        Op::sys(self.task, nr, [0; 6])
    }
}

impl Vcpu for ScriptVcpu {
    fn run(&mut self, mem: &mut GuestMemory) -> Result<Exit, VcpuError> {
        self.tick.fetch_add(1, Ordering::Relaxed);
        if std::mem::take(&mut self.step) {
            return Ok(Exit::DebugTrap {
                pc: self.pc,
                dr6: 1 << 14,
            });
        }
        let pc = self.pc;
        // A guest whose every return lands on a call it has already made (a
        // `sigreturn` whose handler returns to it, say) loops for good, which
        // is its right and the scheduler's business. Here it would never use
        // up its moves: after enough rounds the "instruction" at this address
        // becomes the next move instead.
        if self.again >= REISSUES {
            if std::env::var_os("NIXVM_FUZZ_DEBUG").is_some() {
                eprintln!(
                    "task {} went round {REISSUES} times at pc {pc:#x} sp {:#x}: {:?}",
                    self.task,
                    self.sp(),
                    self.pending
                        .iter()
                        .map(|(at, op)| (*at, &op.what))
                        .collect::<Vec<_>>()
                );
            }
            self.pending.retain(|(at, _)| *at != pc);
        }
        let op = if let Some((_, op)) = self.pending.iter().find(|(at, _)| *at == pc) {
            self.again += 1;
            op.clone()
        } else {
            self.again = 0;
            let mut sh = lock(&self.sh);
            sh.issued += 1;
            let next = if sh.budget == 0 {
                None
            } else {
                sh.script.next(self.task, self.mode32, mem)
            };
            let op = match next {
                Some(mut op) => {
                    op.task = self.task;
                    sh.budget -= 1;
                    sh.trace.push(op.clone());
                    op
                }
                None => self.exit_op(),
            };
            drop(sh);
            for (addr, bytes) in &op.pokes {
                let _ = mem.write_init(*addr, bytes);
            }
            if let Some(sp) = op.sp {
                self.set_sp(sp);
            }
            if self.pending.len() >= 32 {
                self.pending.remove(0);
            }
            if matches!(op.what, What::Sys { .. }) {
                self.pending.push((pc, op.clone()));
            }
            op
        };
        match op.what {
            What::Sys { nr, args, compat } => {
                self.call32 = compat && self.arch == Arch::X86_64;
                let (n, a) = self.call_regs();
                self.regs[n] = nr;
                for (r, v) in a.into_iter().zip(args) {
                    self.regs[r] = v;
                }
                Ok(Exit::Syscall)
            }
            What::Leave(exit) => Ok(exit),
        }
    }

    fn syscall_nr(&self) -> u64 {
        let (n, _) = self.call_regs();
        if self.call32 || self.mode32 {
            self.regs[n] & 0xffff_ffff
        } else {
            self.regs[n]
        }
    }

    fn syscall_args(&self) -> [u64; 6] {
        let (_, a) = self.call_regs();
        let wide = !(self.call32 || self.mode32);
        a.map(|r| {
            if wide {
                self.regs[r]
            } else {
                self.regs[r] & 0xffff_ffff
            }
        })
    }

    fn set_syscall_ret(&mut self, value: u64) {
        let pc = self.pc;
        if let Some(i) = self.pending.iter().position(|(at, _)| *at == pc) {
            let (_, op) = self.pending.remove(i);
            // (Not the exit a task makes when its script has no more moves.)
            if op != self.exit_op() {
                let mut sh = lock(&self.sh);
                sh.rets.push(value as i64);
                sh.script.result(self.task, &op, value);
            }
        }
        self.regs[0] = value;
        self.pc = self.pc.wrapping_add(self.insn_len());
        self.call32 = false;
    }

    fn reg(&self, idx: usize) -> u64 {
        match self.arch {
            Arch::X86_64 if idx < 16 => self.regs[idx],
            Arch::Aarch64 if self.mode32 && idx < 16 => self.regs[idx],
            Arch::Aarch64 if idx < 31 => self.regs[idx],
            Arch::Aarch64 if idx == 31 => self.sp64,
            _ => 0,
        }
    }

    fn set_reg(&mut self, idx: usize, value: u64) {
        match self.arch {
            Arch::X86_64 if idx < 16 => self.regs[idx] = value,
            Arch::Aarch64 if self.mode32 && idx < 16 => self.regs[idx] = value & 0xffff_ffff,
            Arch::Aarch64 if idx < 31 => self.regs[idx] = value,
            Arch::Aarch64 if idx == 31 => self.sp64 = value,
            _ => {}
        }
    }

    fn pc(&self) -> u64 {
        self.pc
    }

    fn set_pc(&mut self, pc: u64) {
        self.call32 = false;
        self.pc = pc;
    }

    fn syscall_ip(&self) -> u64 {
        match self.arch {
            Arch::X86_64 => self.pc.wrapping_add(2),
            Arch::Aarch64 => self.pc,
        }
    }

    fn sp(&self) -> u64 {
        match (self.arch, self.mode32) {
            (Arch::X86_64, _) => self.regs[4],
            (Arch::Aarch64, true) => self.regs[13],
            (Arch::Aarch64, false) => self.sp64,
        }
    }

    fn set_sp(&mut self, sp: u64) {
        match (self.arch, self.mode32) {
            (Arch::X86_64, _) => self.regs[4] = sp,
            (Arch::Aarch64, true) => self.regs[13] = sp & 0xffff_ffff,
            (Arch::Aarch64, false) => self.sp64 = sp,
        }
    }

    fn rflags(&self) -> u64 {
        self.flags
    }

    fn set_rflags(&mut self, value: u64) {
        self.flags = value;
    }

    fn simd_state(&self) -> Vec<u8> {
        let want = match (self.arch, self.mode32) {
            (Arch::X86_64, _) => nixvm::vcpu::X86_XSAVE_SIZE,
            (Arch::Aarch64, false) => 8 + 32 * 16,
            (Arch::Aarch64, true) => 32 * 8 + 4,
        };
        let mut s = self.simd.clone();
        s.resize(want, 0);
        s
    }

    fn set_simd_state(&mut self, bytes: &[u8]) {
        self.simd = bytes[..bytes.len().min(4096)].to_vec();
    }

    fn set_single_step(&mut self, on: bool) {
        self.step = on;
    }

    fn set_debug_regs(&mut self, _dr: &[u64; 8]) -> bool {
        true
    }

    fn set_tls(&mut self, value: u64) {
        self.tls = value;
    }

    fn tpidr(&self) -> Option<u64> {
        (self.arch == Arch::Aarch64).then_some(self.tls)
    }

    fn set_tpidr(&mut self, value: u64) -> bool {
        self.tls = value;
        self.arch == Arch::Aarch64
    }

    fn set_tls_ro(&mut self, value: u64) -> bool {
        self.tls_ro = value;
        self.arch == Arch::Aarch64
    }

    fn tls_ro(&self) -> u64 {
        self.tls_ro
    }

    fn set_gs_base(&mut self, value: u64) -> bool {
        self.gs = value;
        self.arch == Arch::X86_64
    }

    fn gs_base(&self) -> u64 {
        self.gs
    }

    fn syscall_ia32(&self) -> bool {
        self.arch == Arch::X86_64 && (self.call32 || self.mode32)
    }

    fn user_segments(&self) -> (u16, u16) {
        if self.mode32 && self.arch == Arch::X86_64 {
            (0x23, 0x2b)
        } else {
            (0x33, 0x2b)
        }
    }

    fn set_user_segments(&mut self, cs: u16, ss: u16) -> bool {
        if self.arch != Arch::X86_64 || ss != 0x2b {
            return false;
        }
        match cs {
            0x33 => self.mode32 = false,
            0x23 => self.mode32 = true,
            _ => return false,
        }
        self.call32 = false;
        true
    }

    fn tls_desc(&self, i: usize) -> u64 {
        self.tls_desc.get(i).copied().unwrap_or(0)
    }

    fn set_tls_desc(&mut self, i: usize, desc: u64) -> bool {
        match self.tls_desc.get_mut(i) {
            Some(d) => {
                *d = desc;
                true
            }
            None => false,
        }
    }

    // As the software AArch64 core has it: keys for a 64-bit task, none for
    // an AArch32 one.
    fn set_pauth(&mut self, keys: Option<PauthKeys>) -> bool {
        if keys.is_some() && self.pac_cpu().is_none() {
            return false;
        }
        self.pauth = keys;
        true
    }

    fn pac_cpu(&self) -> Option<PacCpu> {
        (self.arch == Arch::Aarch64 && !self.mode32).then_some(PacCpu::Rsemu)
    }

    fn pauth_keys(&self) -> Option<PauthKeys> {
        self.pauth
    }

    fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
        let task = {
            let mut s = lock(&self.sh);
            s.next_task += 1;
            let child = s.next_task - 1;
            s.script.forked(self.task, child);
            child
        };
        Ok(Box::new(Self {
            sh: Arc::clone(&self.sh),
            tick: Arc::clone(&self.tick),
            arch: self.arch,
            task,
            regs: self.regs,
            sp64: self.sp64,
            pc: self.pc,
            flags: self.flags,
            again: 0,
            mode32: self.mode32,
            call32: self.call32,
            // The `clone` in flight is the child's too, until it is answered.
            pending: self
                .pending
                .iter()
                .filter(|(at, _)| *at == self.pc)
                .cloned()
                .collect(),
            step: false,
            simd: self.simd.clone(),
            tls: self.tls,
            tls_ro: self.tls_ro,
            gs: self.gs,
            tls_desc: self.tls_desc,
            pauth: self.pauth,
        }))
    }

    fn reset(&mut self, entry: u64, sp: u64) {
        self.regs = [0; 32];
        self.pending.clear();
        self.pc = entry;
        self.flags = 0x202;
        self.call32 = false;
        self.step = false;
        self.simd.clear();
        self.tls = 0;
        self.pauth = None;
        self.set_sp(sp);
    }

    fn set_aarch32(&mut self, on: bool) -> bool {
        if self.arch != Arch::Aarch64 {
            return !on;
        }
        self.mode32 = on;
        true
    }

    fn aarch32(&self) -> bool {
        self.arch == Arch::Aarch64 && self.mode32
    }

    fn syscall_aarch32(&self) -> bool {
        self.arch == Arch::Aarch64 && self.mode32
    }

    fn quiesce(&mut self) -> Quiesced {
        Quiesced::Ready
    }
}

/// Makes [`ScriptVcpu`]s: what a restored machine's tasks run on.
pub struct ScriptBackend {
    sh: Sh,
    tick: Arc<AtomicU64>,
    arch: Arch,
}

impl Backend for ScriptBackend {
    fn name(&self) -> &'static str {
        "script"
    }
    fn guest_arch(&self) -> Arch {
        self.arch
    }
    fn new_vcpu(&self, entry: u64, stack: u64) -> Result<Box<dyn Vcpu>, VcpuError> {
        Ok(Box::new(ScriptVcpu::new(
            Arc::clone(&self.sh),
            Arc::clone(&self.tick),
            self.arch,
            entry,
            stack,
        )))
    }
}

// ---- the machine -----------------------------------------------------------------

/// Which machine a script runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub arch: Arch,
    /// PID 1 is a 32-bit program (i386 on x86-64, ARM on aarch64).
    pub mode32: bool,
    /// Console devices, a sound card and the Wayland compositor are attached.
    pub devices: bool,
    /// Moves before every task exits.
    pub budget: u64,
}

impl Config {
    pub fn new(arch: Arch) -> Self {
        Self {
            arch,
            mode32: false,
            devices: false,
            budget: 256,
        }
    }

    pub fn code(&self) -> String {
        format!(
            "Config {{ arch: Arch::{:?}, mode32: {}, devices: {}, budget: {} }}",
            self.arch, self.mode32, self.devices, self.budget
        )
    }
}

/// The files a machine starts with: a root with the programs `execve` can
/// run and a few of every kind of node, and the kernel's own filesystems.
fn mounts(cfg: &Config) -> MountTable {
    let mut root = TmpFs::new();
    for d in [
        "bin", "tmp", "dev", "proc", "sys", "etc", "d", "d/e", "ovl", "mnt",
    ] {
        root.mkdir(d, 0o755).unwrap();
    }
    for (name, class32) in [("bin/elf", false), ("bin/elf32", true)] {
        root.create(name, 0o755).unwrap();
        root.write_at(name, 0, &elf(cfg.arch, class32)).unwrap();
    }
    root.create("bin/script", 0o755).unwrap();
    root.write_at("bin/script", 0, b"#!/bin/elf -x\n").unwrap();
    root.create("bin/loop", 0o755).unwrap();
    root.write_at("bin/loop", 0, b"#!/bin/loop\n").unwrap();
    root.create("etc/passwd", 0o644).unwrap();
    root.write_at("etc/passwd", 0, b"root:x:0:0:root:/:/bin/sh\n")
        .unwrap();
    root.create("d/f", 0o600).unwrap();
    root.write_at("d/f", 0, &[0x5a; 5000]).unwrap();
    root.symlink("f", "d/l").unwrap();
    root.symlink("l2", "d/l1").unwrap();
    root.symlink("l1", "d/l2").unwrap();
    root.symlink("/", "d/root").unwrap();
    root.symlink("../../../../..", "d/up").unwrap();
    let _ = root.mknod("d/fifo", 0o010_644);
    let mut lower = TmpFs::new();
    lower.mkdir("a", 0o755).unwrap();
    lower.create("a/x", 0o644).unwrap();
    lower.write_at("a/x", 0, b"lower").unwrap();
    lower.create("y", 0o644).unwrap();

    let res = Resources::new(1, PHYS);
    let mut m = MountTable::new();
    m.mount("/", Box::new(root));
    m.mount("/tmp", Box::new(TmpFs::new()));
    m.mount("/dev", Box::new(DevFs::new()));
    m.mount("/proc", Box::new(ProcFs::with_resources(res.clone())));
    m.mount("/sys", Box::new(SysFs::with_resources(res)));
    m.mount(
        "/sys/fs/cgroup",
        Box::new(CgroupFs::new(
            CgroupTree::shared(),
            nixvm::fs::cgroupfs::ROOT,
        )),
    );
    m.mount(
        "/ovl",
        Box::new(Overlay::new(Box::new(lower), Box::new(TmpFs::new()))),
    );
    m
}

/// Which devices a machine has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Devices {
    None,
    /// The console devices, a sound card and the Wayland compositor.
    All,
    /// The console devices and the sound card: what a snapshot can hold
    /// together.
    Console,
    /// The Wayland compositor alone, which a snapshot can hold too.
    Display,
    /// The compositor as the window manager of an Xwayland too: PID 1
    /// starts with the X display's listening socket at descriptor 3, the
    /// X server's end of the window manager's connection at 4 and
    /// Xwayland's connection to the compositor at 5.
    X11,
}

/// A machine ready to run a script.
pub struct Machine {
    pub kernel: Kernel,
    sh: Sh,
    /// The vcpus' runs, counted.
    tick: Arc<AtomicU64>,
    pub cfg: Config,
    display: Option<nixvm::display::Display>,
    /// The host's side of the devices attached, as a frontend holds them:
    /// the console devices' (with the sound card's two ends), then the
    /// compositor's.
    pub consoles: Vec<nixvm::console::Console>,
}

/// How a run ended.
#[derive(Debug)]
pub struct Ran {
    /// Every move made.
    pub trace: Vec<Op>,
    /// What each answered system call returned, in the order they returned.
    pub rets: Vec<i64>,
    /// PID 1's exit code, if it exited.
    pub exited: Option<i32>,
}

impl Machine {
    pub fn new(cfg: Config, script: Box<dyn Script>, tick: Arc<AtomicU64>) -> Self {
        Self::with_mounts(cfg, mounts(&cfg), script, tick)
    }

    /// [`Machine::new`], over `mounts` (a root that holds `/bin/elf`).
    pub fn with_mounts(
        cfg: Config,
        mounts: MountTable,
        script: Box<dyn Script>,
        tick: Arc<AtomicU64>,
    ) -> Self {
        let devices = if cfg.devices {
            Devices::All
        } else {
            Devices::None
        };
        Self::with_devices(cfg, mounts, devices, script, tick)
    }

    /// [`Machine::with_mounts`], with `devices` attached whatever `cfg` says.
    pub fn with_devices(
        cfg: Config,
        mounts: MountTable,
        devices: Devices,
        script: Box<dyn Script>,
        tick: Arc<AtomicU64>,
    ) -> Self {
        let sh: Sh = Arc::new(Mutex::new(Shared {
            script,
            trace: Vec::new(),
            rets: Vec::new(),
            budget: cfg.budget,
            issued: 0,
            next_task: 0,
        }));
        let mut mem = GuestMemory::new_split(DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE, PHYS);
        mem.set_guest_arch(cfg.arch).expect("the guest's arch");
        let image = elf(cfg.arch, cfg.mode32);
        let argv = vec!["/bin/elf".to_string(), "a".to_string()];
        let spec = ProcessSpec::new(argv.clone(), vec!["PATH=/bin".to_string()]);
        let img = load_static(&mut mem, &image, &spec).expect("the fuzz program loads");
        let mut vcpu = ScriptVcpu::new(
            Arc::clone(&sh),
            Arc::clone(&tick),
            cfg.arch,
            img.entry,
            img.stack_pointer,
        );
        if cfg.mode32 && cfg.arch == Arch::Aarch64 {
            assert!(vcpu.set_aarch32(true));
        }
        let mid =
            (img.program_break + (img.stack_bottom - img.program_break) / 2) & !(PAGE_SIZE - 1);
        let mut kernel = Kernel::new(cfg.arch, mounts);
        // Small ceilings: a case is a few hundred calls.
        kernel.set_limits(Limits {
            kernel_memory: 64 << 20,
            tasks: 48,
            open_files: 512,
            disk_bytes: 16 << 20,
            cpu_time: None,
            wall_time: None,
        });
        kernel.set_stdout(Box::new(std::io::sink()));
        kernel.set_stderr(Box::new(std::io::sink()));
        kernel.set_stdin(Box::new(std::io::empty()));
        kernel.set_cwd("/");
        kernel.set_exe("/bin/elf");
        kernel.set_cmdline(argv);
        kernel.set_heap(img.program_break, mid);
        kernel.set_mmap_area(img.stack_bottom, mid);
        kernel.set_resources(Resources::new(1, PHYS));
        let mut display = None;
        let mut consoles = Vec::new();
        if matches!(devices, Devices::All | Devices::Console) {
            let devs = nixvm::kernel::ConsoleDevices::new(640, 480);
            kernel
                .attach_console_devices(&devs)
                .expect("console devices");
            let sound = nixvm::kernel::sound::Sound::new();
            kernel.attach_sound(&sound).expect("the sound card");
            consoles.push(nixvm::console::Console {
                audio_out: Some(sound.audio_out()),
                audio_in: Some(sound.audio_in()),
                ..devs.console()
            });
        }
        // A virtio-gpu that draws nowhere, where there is one to attach.
        #[cfg(feature = "gpu")]
        if devices == Devices::All {
            let gpu = nixvm::gpu::GpuDevice::from_spec("null", false).expect("the null GPU");
            kernel.attach_gpu(gpu).expect("the GPU");
        }
        if matches!(devices, Devices::All | Devices::Display | Devices::X11) {
            let d = nixvm::display::Display::new(320, 200);
            if devices == Devices::X11 {
                // (The X socket's directory is the root's to have.)
                let fds = d
                    .attach_x11(&kernel, nixvm::display::DEFAULT_SOCKET)
                    .expect("the compositor's and the X display's sockets");
                for (n, fd) in fds {
                    kernel.served_seed_fd(n, fd);
                }
            } else {
                d.attach(&kernel, nixvm::display::DEFAULT_SOCKET)
                    .expect("the compositor's socket");
            }
            consoles.push(d.console());
            display = Some(d);
        }
        kernel.boot(Box::new(vcpu), mem);
        Self {
            kernel,
            sh,
            tick,
            cfg,
            display,
            consoles,
        }
    }

    /// What makes vcpus for this machine's script (a restore's backend).
    pub fn backend(&self, tick: Arc<AtomicU64>) -> ScriptBackend {
        ScriptBackend {
            sh: Arc::clone(&self.sh),
            tick,
            arch: self.cfg.arch,
        }
    }

    pub fn trace(&self) -> Vec<Op> {
        lock(&self.sh).trace.clone()
    }

    /// A handle on the moves made so far, for a report from elsewhere.
    pub fn tracer(&self) -> impl Fn() -> Vec<Op> + Send + 'static {
        let sh = Arc::clone(&self.sh);
        move || match sh.try_lock() {
            Ok(s) => s.trace.clone(),
            Err(_) => Vec::new(),
        }
    }

    /// Run until PID 1 exits, the script's moves are used up, or every task
    /// waits for something that won't come.
    ///
    /// The kernel is pumped as a single-threaded embedder (the browser tab)
    /// pumps it, a time budget at a time: [`Kernel::pump`] itself runs for as
    /// long as a task is runnable, which a guest may be for good, and the
    /// budget is the kernel's own bound on that (these vcpus never raise the
    /// quantum interrupt a real one does).
    pub fn run(&self) -> Option<i32> {
        let mut stalls = 0;
        // Budgets spent since the guest last made a move: a kernel that stays
        // busy that long over calls it neither answers nor parks is stuck.
        let (mut idle, mut moves) = (std::time::Duration::ZERO, 0);
        loop {
            PUMPS.fetch_add(1, Ordering::Relaxed);
            let pump = super::Awake::start();
            let r = self.kernel.pump_for(PUMP_BUDGET);
            let pump = pump.elapsed();
            if std::env::var_os("NIXVM_FUZZ_DEBUG").is_some() {
                let s = lock(&self.sh);
                eprintln!(
                    "pump -> {r:?}; {} runs, {} issued, {} moves, last {:?}",
                    self.tick.load(Ordering::Relaxed),
                    s.issued,
                    s.trace.len(),
                    s.trace
                        .last()
                        .map(|op| (op.task, op.code(self.cfg.arch, self.cfg.mode32)))
                );
            }
            match r {
                Ok(Pumped::Exited(code)) => return Some(code),
                Ok(Pumped::Busy) => {
                    let (now, overtime) = {
                        let s = lock(&self.sh);
                        (s.issued, s.issued - s.trace.len() as u64)
                    };
                    // The moves are used up and the tasks have been told to
                    // exit, which a guest can keep from working (a seccomp
                    // filter that answers `exit_group` with an error): a
                    // real one then runs into what follows the call, these
                    // would exit again for ever.
                    if overtime > OVERTIME {
                        return None;
                    }
                    idle = if now == moves {
                        idle + pump
                    } else {
                        std::time::Duration::ZERO
                    };
                    moves = now;
                    assert!(
                        idle < BUSY_BUDGETS * PUMP_BUDGET,
                        "the kernel stays busy without the guest making a move"
                    );
                }
                // Waiting: on a timer (pump again, it may be due) or for good.
                Ok(Pumped::Blocked) => {
                    stalls += 1;
                    if stalls > 3 || !self.kernel.has_pending_work() {
                        return None;
                    }
                }
                Err(_) => return None,
            }
        }
    }

    pub fn finish(self) -> Ran {
        let exited = self.run();
        let trace = self.trace();
        let rets = lock(&self.sh).rets.clone();
        Ran {
            trace,
            rets,
            exited,
        }
    }
}

/// Run `ops` on a fresh machine: what a regression test calls with a
/// minimized reproducer.
pub fn replay(cfg: Config, ops: &[Op]) -> Ran {
    let cfg = Config {
        budget: ops.len() as u64 + 1,
        ..cfg
    };
    Machine::new(cfg, Box::new(Replay::new(ops)), Arc::new(AtomicU64::new(0))).finish()
}

/// The raw number of `sys` in `arch`'s 64-bit table.
pub fn numbers(arch: Arch) -> BTreeMap<String, u64> {
    let mut m = BTreeMap::new();
    for nr in 0..1100u64 {
        let s = arch::decode(arch, nr);
        if !matches!(s, Sysno::Unknown(_) | Sysno::NiSyscall) {
            m.entry(format!("{s:?}")).or_insert(nr);
        }
    }
    m
}

/// `ops` as the body of a regression test.
pub fn reproducer(cfg: &Config, ops: &[Op]) -> String {
    let mut s = format!("    replay(\n        {},\n        &[\n", cfg.code());
    for op in ops {
        s.push_str(&format!("            {},\n", op.code(cfg.arch, cfg.mode32)));
    }
    s.push_str("        ],\n    );");
    s
}

// ---- machines out of snapshots (tests/fuzz_snapshot.rs) ------------------------------

/// The mounts of a machine a snapshot can be taken of: [`mounts`] without
/// the overlay over an in-memory lower layer, which a snapshot has no way
/// to name.
pub fn snapshot_mounts(cfg: &Config) -> MountTable {
    mounts_with(cfg, &[])
}

/// [`snapshot_mounts`], with `files` in the root too: each a path under it
/// (its directories are made) and what it holds, executable.
pub fn mounts_with(cfg: &Config, files: &[(&str, &[u8])]) -> MountTable {
    let mut root = TmpFs::new();
    for d in ["bin", "tmp", "dev", "proc", "sys", "etc", "d", "d/e", "mnt"] {
        root.mkdir(d, 0o755).unwrap();
    }
    for (name, class32) in [("bin/elf", false), ("bin/elf32", true)] {
        root.create(name, 0o755).unwrap();
        root.write_at(name, 0, &elf(cfg.arch, class32)).unwrap();
    }
    root.create("bin/script", 0o755).unwrap();
    root.write_at("bin/script", 0, b"#!/bin/elf -x\n").unwrap();
    root.create("etc/passwd", 0o644).unwrap();
    root.write_at("etc/passwd", 0, b"root:x:0:0:root:/:/bin/sh\n")
        .unwrap();
    root.create("d/f", 0o600).unwrap();
    root.write_at("d/f", 0, &[0x5a; 5000]).unwrap();
    root.symlink("f", "d/l").unwrap();
    root.symlink("../../../../..", "d/up").unwrap();
    let _ = root.mknod("d/fifo", 0o010_644);
    for (path, bytes) in files {
        let mut dir = String::new();
        let mut parts: Vec<&str> = path.split('/').collect();
        parts.pop();
        for part in parts {
            if !dir.is_empty() {
                dir.push('/');
            }
            dir.push_str(part);
            let _ = root.mkdir(&dir, 0o755);
        }
        root.create(path, 0o755).unwrap();
        root.write_at(path, 0, bytes).unwrap();
    }
    let res = Resources::new(1, PHYS);
    let mut m = MountTable::new();
    m.mount("/", Box::new(root));
    m.mount("/tmp", Box::new(TmpFs::new()));
    m.mount("/dev", Box::new(DevFs::new()));
    m.mount("/proc", Box::new(ProcFs::with_resources(res.clone())));
    m.mount("/sys", Box::new(SysFs::with_resources(res)));
    m.mount(
        "/sys/fs/cgroup",
        Box::new(CgroupFs::new(
            CgroupTree::shared(),
            nixvm::fs::cgroupfs::ROOT,
        )),
    );
    m
}

impl ScriptBackend {
    /// A backend whose vcpus take their moves from `script`, `budget` of
    /// them in all: what a snapshot is restored on, with no machine it was
    /// taken of at hand.
    pub fn new(arch: Arch, script: Box<dyn Script>, budget: u64, tick: Arc<AtomicU64>) -> Self {
        Self {
            sh: Arc::new(Mutex::new(Shared {
                script,
                trace: Vec::new(),
                rets: Vec::new(),
                budget,
                issued: 0,
                next_task: 0,
            })),
            tick,
            arch,
        }
    }

    /// The same backend again (`Kernel::restore` takes one whole).
    pub fn again(&self) -> Self {
        Self {
            sh: Arc::clone(&self.sh),
            tick: Arc::clone(&self.tick),
            arch: self.arch,
        }
    }
}

impl Machine {
    /// The machine `Kernel::restore` made on `backend`, ready for
    /// [`Machine::run`].
    pub fn restored(mut kernel: Kernel, backend: &ScriptBackend, cfg: Config) -> Self {
        kernel.set_stdout(Box::new(std::io::sink()));
        kernel.set_stderr(Box::new(std::io::sink()));
        kernel.set_stdin(Box::new(std::io::empty()));
        kernel.boot_restored();
        Self {
            kernel,
            sh: Arc::clone(&backend.sh),
            tick: Arc::clone(&backend.tick),
            cfg,
            display: None,
            consoles: Vec::new(),
        }
    }
}
