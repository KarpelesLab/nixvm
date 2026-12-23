//! An ELF core dump of one process of a snapshot, for a debugger
//! (docs/snapshot.md, § 8): the file Linux writes when a process dumps core
//! (`fs/binfmt_elf.c`), made from a snapshot's records without restoring it.
//!
//! [`write_core`] reads the snapshot twice — once for the machine's state and
//! for which pages it holds, once for the pages — and writes:
//!
//! * a `PT_NOTE` segment in Linux's order: the first thread's `NT_PRSTATUS`
//!   (the thread that failed, when the snapshot was taken for this process's
//!   failure), `NT_PRPSINFO`, `NT_SIGINFO`, `NT_AUXV`, `NT_FILE`, that
//!   thread's floating-point and TLS notes, then each other thread's
//!   `NT_PRSTATUS` and its own;
//! * `PT_LOAD` segments for the address space, with the memory the snapshot
//!   holds: every private page (the program and its interpreter, which nixvm
//!   loads by copy, heap, stacks, pages a process changed in a file it
//!   mapped), pages of shared memory, and the vDSO. A page the snapshot
//!   doesn't hold is not in the file: in anonymous memory it reads as zeros
//!   (`p_filesz` < `p_memsz`, as a `.bss` is); in a mapping of a file it is
//!   the file's own, which the snapshot keeps by reference — left to the
//!   file with no contents, as Linux's default `coredump_filter` leaves it,
//!   and named in `NT_FILE` so that a debugger given the guest's files
//!   (`set sysroot`) reads it there.
//!
//! A thread that was waiting in a system call is shown about to make it: its
//! pc on the `syscall` instruction, the call's number and arguments in its
//! registers (that is how a snapshot keeps it).
//!
//! What can't be written rightly is refused by name ([`CoreError`]): a
//! process that has exited, a 32-bit ARM one, CPU state beyond AVX, a
//! live-update handoff (whose pages aren't in the stream).

use super::{SnapshotError, container, image as img, kind, rec, report};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{self, Read, Seek, SeekFrom, Write};

/// The guest's page size.
const PAGE: u64 = 4096;

/// Pages that read as zeros (a snapshot doesn't hold those) between two
/// pages it holds of one anonymous mapping: up to this many are part of the
/// segment's contents (a hole in the file, where the filesystem can), a
/// longer run ends them — so a sparse heap makes a small file, and a stack
/// or a structure with a zero page in it stays in one piece.
const GAP_FILL: u64 = 256;

// Note types (`include/uapi/linux/elf.h`).
const NT_PRSTATUS: u32 = 1;
const NT_PRFPREG: u32 = 2;
const NT_PRPSINFO: u32 = 3;
const NT_AUXV: u32 = 6;
const NT_SIGINFO: u32 = 0x5349_4749;
const NT_FILE: u32 = 0x4649_4c45;
const NT_PRXFPREG: u32 = 0x46e6_2b7f;
const NT_386_TLS: u32 = 0x200;
const NT_X86_XSTATE: u32 = 0x202;
const NT_X86_XSAVE_LAYOUT: u32 = 0x205;
const NT_ARM_TLS: u32 = 0x401;

/// `AT_SYSINFO_EHDR`: where the vDSO is.
const AT_SYSINFO_EHDR: u64 = 33;

/// `PN_XNUM`: the program header count is in the first section header.
const PN_XNUM: u64 = 0xffff;

/// The first of the three GDT entries `set_thread_area` fills, as a 64-bit
/// kernel numbers them (`GDT_ENTRY_TLS_MIN`).
const GDT_ENTRY_TLS_MIN: u32 = 12;

/// Which process of a snapshot to dump.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct CoreOptions {
    /// The process, or one of its threads (which is then the core's first,
    /// the one a debugger shows). `None`: the process the snapshot was taken
    /// for the failure of, else PID 1.
    pub pid: Option<i32>,
}

impl CoreOptions {
    /// The process the snapshot was taken for, else PID 1.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Dump process (or thread) `pid`.
    #[must_use]
    pub fn pid(mut self, pid: i32) -> Self {
        self.pid = Some(pid);
        self
    }
}

/// What [`write_core`] wrote.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct CoreInfo {
    /// The process (its thread-group id).
    pub pid: i32,
    pub comm: String,
    /// Its executable's guest path: what to give the debugger with the core.
    pub exe: String,
    /// `x86_64`, `i386` or `aarch64`.
    pub machine: String,
    /// Its threads; the first is the one a debugger shows first.
    pub threads: Vec<i32>,
    /// The signal it was dying of (0: none, it was dumped as it ran or as
    /// it exited).
    pub signal: i32,
    /// Its failure, when the snapshot was taken for it.
    pub failure: Option<img::FailureImage>,
    /// `PT_LOAD` segments.
    pub segments: u64,
    /// Bytes of its memory in the core.
    pub memory_bytes: u64,
    /// Bytes of file mappings left to their files (not in the core).
    pub file_bytes: u64,
    /// Those files' guest paths: what a debugger needs beside the core and
    /// the executable to read that memory.
    pub files: Vec<String>,
    /// The core file's length (it may be sparse).
    pub size: u64,
}

impl CoreInfo {
    /// The core in one line: `PID 2 (crash), 3 threads, killed by signal 11
    /// (SIGSEGV)`.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut s = format!("PID {}", self.pid);
        if !self.comm.is_empty() {
            let _ = write!(s, " ({})", self.comm);
        }
        let n = self.threads.len();
        let _ = write!(s, ", {n} thread{}", if n == 1 { "" } else { "s" });
        match (&self.failure, self.signal) {
            (_, sig) if sig != 0 => {
                let _ = write!(s, ", killed by signal {sig}");
                if let Some(name) = report::signal_name(sig) {
                    let _ = write!(s, " ({name})");
                }
            }
            (Some(f), _) if f.kind == "exit" => {
                let _ = write!(s, ", exiting with status {}", f.code.unwrap_or(0));
            }
            _ => {}
        }
        s
    }

    /// This as JSON, for a tool (`nixvm snapshot core --json`).
    #[must_use]
    pub fn to_json(&self) -> String {
        let list = |v: &mut dyn Iterator<Item = String>| v.collect::<Vec<_>>().join(", ");
        let mut o = String::from("{\n");
        let _ = writeln!(o, "  \"pid\": {},", self.pid);
        let _ = writeln!(o, "  \"comm\": {},", report::js(&self.comm));
        let _ = writeln!(o, "  \"exe\": {},", report::js(&self.exe));
        let _ = writeln!(o, "  \"machine\": {},", report::js(&self.machine));
        let _ = writeln!(
            o,
            "  \"threads\": [{}],",
            list(&mut self.threads.iter().map(ToString::to_string))
        );
        let _ = writeln!(o, "  \"signal\": {},", self.signal);
        let name = report::signal_name(self.signal).map_or("null".into(), report::js);
        let _ = writeln!(o, "  \"signal_name\": {name},");
        let _ = writeln!(o, "  \"summary\": {},", report::js(&self.summary()));
        let _ = writeln!(o, "  \"segments\": {},", self.segments);
        let _ = writeln!(o, "  \"memory_bytes\": {},", self.memory_bytes);
        let _ = writeln!(o, "  \"file_bytes\": {},", self.file_bytes);
        let _ = writeln!(
            o,
            "  \"files\": [{}],",
            list(&mut self.files.iter().map(|f| report::js(f)))
        );
        let _ = writeln!(o, "  \"size\": {}", self.size);
        o.push_str("}\n");
        o
    }
}

/// Why a core couldn't be written.
#[derive(Debug)]
#[non_exhaustive]
pub enum CoreError {
    /// Reading the snapshot failed.
    Snapshot(SnapshotError),
    /// Writing the core failed.
    Io(io::Error),
    /// The snapshot has no such process, or nothing of it is left.
    NoProcess(String),
    /// The process holds what this writer can't put in a core rightly: what
    /// it is. (The core written so far is not one to use.)
    Unsupported(String),
}

impl std::fmt::Display for CoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Snapshot(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "writing the core: {e}"),
            Self::NoProcess(m) => write!(f, "{m}"),
            Self::Unsupported(m) => write!(f, "can't write a core of this process: {m}"),
        }
    }
}

impl std::error::Error for CoreError {}

impl From<SnapshotError> for CoreError {
    fn from(e: SnapshotError) -> Self {
        Self::Snapshot(e)
    }
}

impl From<rec::DecodeError> for CoreError {
    fn from(e: rec::DecodeError) -> Self {
        Self::Snapshot(e.into())
    }
}

fn corrupt(m: impl Into<String>) -> CoreError {
    CoreError::Snapshot(SnapshotError::Corrupt(m.into()))
}

fn unsupported(m: impl Into<String>) -> CoreError {
    CoreError::Unsupported(m.into())
}

/// What the core is of: its ELF class and machine, and its note layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Machine {
    X86_64,
    I386,
    Aarch64,
}

impl Machine {
    /// 64-bit (`ELFCLASS64`, 8-byte `long`s in the notes).
    fn wide(self) -> bool {
        self != Self::I386
    }

    fn e_machine(self) -> u16 {
        match self {
            Self::X86_64 => 62,
            Self::I386 => 3,
            Self::Aarch64 => 183,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::I386 => "i386",
            Self::Aarch64 => "aarch64",
        }
    }
}

/// Little-endian fields of a guest structure, its `long`s 4 or 8 bytes.
struct Buf {
    b: Vec<u8>,
    wide: bool,
}

impl Buf {
    fn new(wide: bool) -> Self {
        Self {
            b: Vec::new(),
            wide,
        }
    }

    fn u16(&mut self, v: u16) {
        self.b.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.b.extend_from_slice(&v.to_le_bytes());
    }

    fn i32(&mut self, v: i32) {
        self.b.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.b.extend_from_slice(&v.to_le_bytes());
    }

    /// A `long` or a pointer.
    fn word(&mut self, v: u64) {
        if self.wide {
            self.u64(v);
        } else {
            self.u32(v as u32);
        }
    }

    fn bytes(&mut self, v: &[u8]) {
        self.b.extend_from_slice(v);
    }

    /// `v` in a field of `n` bytes: cut to it, or padded with zeros.
    fn fixed(&mut self, v: &[u8], n: usize) {
        let k = v.len().min(n);
        self.b.extend_from_slice(&v[..k]);
        self.b.resize(self.b.len() + n - k, 0);
    }

    /// Pad to a `long`'s alignment.
    fn align(&mut self) {
        let a = if self.wide { 8 } else { 4 };
        self.b.resize(self.b.len().next_multiple_of(a), 0);
    }

    /// A `struct __kernel_old_timeval` of `ns` nanoseconds.
    fn timeval(&mut self, ns: u128) {
        self.word((ns / 1_000_000_000) as u64);
        self.word((ns % 1_000_000_000 / 1000) as u64);
    }
}

/// Append an ELF note.
fn note(out: &mut Vec<u8>, name: &str, ty: u32, desc: &[u8]) {
    let pad = |out: &mut Vec<u8>| out.resize(out.len().next_multiple_of(4), 0);
    out.extend_from_slice(&(name.len() as u32 + 1).to_le_bytes());
    out.extend_from_slice(&(desc.len() as u32).to_le_bytes());
    out.extend_from_slice(&ty.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    pad(out);
    out.extend_from_slice(desc);
    pad(out);
}

/// Sorted, merged address ranges `[start, end)`.
#[derive(Debug, Default, Clone)]
struct Runs(Vec<(u64, u64)>);

impl Runs {
    fn new(mut v: Vec<(u64, u64)>) -> Self {
        v.retain(|r| r.0 < r.1);
        v.sort_unstable();
        let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
        for (a, b) in v {
            match out.last_mut() {
                Some(l) if a <= l.1 => l.1 = l.1.max(b),
                _ => out.push((a, b)),
            }
        }
        Self(out)
    }

    /// The ranges inside `[lo, hi)`, cut to it.
    fn within(&self, lo: u64, hi: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
        let i = self.0.partition_point(|r| r.1 <= lo);
        self.0[i..]
            .iter()
            .take_while(move |r| r.0 < hi)
            .map(move |r| (r.0.max(lo), r.1.min(hi)))
    }

    /// The parts of `[lo, hi)` in no range.
    fn gaps(&self, lo: u64, hi: u64) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        let mut at = lo;
        for (a, b) in self.within(lo, hi) {
            if a > at {
                out.push((at, a));
            }
            at = b;
        }
        if at < hi {
            out.push((at, hi));
        }
        out
    }
}

/// Bytes of a source (an address space, an object, a System V segment) from
/// `src` on that belong at address `dst` of the dumped address space.
#[derive(Debug, Clone, Copy)]
struct Span {
    src: u64,
    len: u64,
    dst: u64,
}

/// What the dumped address space takes from other sources, by source.
#[derive(Debug, Default)]
struct Copies<K> {
    by: HashMap<K, (Vec<Span>, u64)>,
}

impl<K: std::hash::Hash + Eq> Copies<K> {
    fn add(&mut self, key: K, c: Span) {
        if c.len != 0 {
            self.by.entry(key).or_default().0.push(c);
        }
    }

    /// Sort each source's list, for [`Self::each`].
    fn finish(&mut self) {
        for (v, longest) in self.by.values_mut() {
            v.sort_unstable_by_key(|c| c.src);
            *longest = v.iter().map(|c| c.len).max().unwrap_or(0);
        }
    }

    /// For the `len` bytes of source `key` from `src` on: `f(offset into
    /// them, destination address, length)` for each part that belongs
    /// somewhere (a part can belong at several addresses).
    fn each<E>(
        &self,
        key: &K,
        src: u64,
        len: u64,
        mut f: impl FnMut(u64, u64, u64) -> Result<(), E>,
    ) -> Result<(), E> {
        let Some((v, longest)) = self.by.get(key) else {
            return Ok(());
        };
        let end = src + len;
        let first = v.partition_point(|c| c.src.saturating_add(*longest) <= src);
        for c in v[first..].iter().take_while(|c| c.src < end) {
            let (lo, hi) = (c.src.max(src), (c.src + c.len).min(end));
            if lo < hi {
                f(lo - src, c.dst + (lo - c.src), hi - lo)?;
            }
        }
        Ok(())
    }
}

/// What the first pass over the snapshot keeps: its state, and which pages
/// it holds (not the pages).
#[derive(Default)]
struct Scan {
    manifest: Option<img::Manifest>,
    machine: Option<img::MachineImage>,
    memory: Option<img::MemoryImage>,
    /// Page runs: address space, address, bytes.
    pages: Vec<(u32, u64, u64)>,
    refs: Vec<img::PageRefImage>,
    /// Objects' pages: object, byte offset, bytes.
    obj_pages: Vec<(u32, u64, u64)>,
    /// System V segments' pages: segment, byte offset, bytes.
    shm_pages: Vec<(i32, u64, u64)>,
}

/// A run of whole pages at a page boundary, or the snapshot is damaged.
fn page_run(addr: u64, len: usize) -> Result<u64, CoreError> {
    if !addr.is_multiple_of(PAGE) || !(len as u64).is_multiple_of(PAGE) {
        return Err(corrupt("pages not page-aligned"));
    }
    Ok(len as u64)
}

impl Scan {
    fn read(r: impl Read) -> Result<Self, CoreError> {
        let mut s = Self::default();
        let mut reader = container::Reader::new(r).map_err(SnapshotError::from)?;
        while let Some(c) = reader.next_chunk().map_err(SnapshotError::from)? {
            match c.kind {
                kind::MANIFEST => {
                    s.manifest = Some(super::decode_compat(
                        &c.data,
                        "manifest",
                        img::MANIFEST_COMPAT,
                        |m: &img::Manifest| m.compat,
                    )?);
                }
                kind::MACHINE => {
                    s.machine = Some(super::decode_compat(
                        &c.data,
                        "machine state",
                        img::MACHINE_COMPAT,
                        |m: &img::MachineImage| m.compat,
                    )?);
                }
                kind::MEMORY => {
                    s.memory = Some(super::decode_compat(
                        &c.data,
                        "memory state",
                        img::MEMORY_COMPAT,
                        |m: &img::MemoryImage| m.compat,
                    )?);
                }
                kind::PAGES => {
                    let p: img::PageRun = rec::from_slice(&c.data)?;
                    s.pages
                        .push((p.space, p.addr, page_run(p.addr, p.data.0.len())?));
                }
                kind::PAGE_REFS => {
                    let p: img::PageRefs = rec::from_slice(&c.data)?;
                    s.refs.extend(p.refs);
                }
                kind::OBJ_PAGES => {
                    let p: img::ObjPages = rec::from_slice(&c.data)?;
                    s.obj_pages
                        .push((p.obj, p.offset, page_run(p.offset, p.data.0.len())?));
                }
                kind::SYSV_SHM_PAGES => {
                    let p: img::SysvShmPages = rec::from_slice(&c.data)?;
                    s.shm_pages
                        .push((p.id, p.offset, page_run(p.offset, p.data.0.len())?));
                }
                kind::HANDOFF | kind::FRAME_RUN | kind::FILE_SLOTS => {
                    return Err(unsupported(
                        "the snapshot is a live update's handoff: its pages aren't in the stream",
                    ));
                }
                k if c.critical && !kind::ALL.iter().any(|&(n, _)| n == k) => {
                    return Err(CoreError::Snapshot(SnapshotError::Incompatible(format!(
                        "it holds state this nixvm doesn't know (chunk kind {k})"
                    ))));
                }
                _ => {}
            }
        }
        Ok(s)
    }
}

/// One `PT_LOAD`.
#[derive(Debug)]
struct Seg {
    vaddr: u64,
    memsz: u64,
    filesz: u64,
    /// `PF_*`.
    flags: u32,
    /// Where its contents are in the file.
    offset: u64,
    /// Contents that aren't pages of the snapshot's (the vDSO).
    inline: Option<Vec<u8>>,
}

/// The signal a core says its process died of, as `NT_SIGINFO` has it.
#[derive(Debug, Default, Clone, Copy)]
struct Sig {
    signo: i32,
    code: i32,
    errno: i32,
    /// A fault's address (`si_addr`); `None`: a signal someone sent
    /// (`si_pid`, `si_uid`).
    addr: Option<u64>,
    pid: i32,
    uid: u32,
}

/// The general registers of `t`, as `elf_gregset_t` has them.
fn gregs(m: Machine, t: &img::TaskImage, b: &mut Buf) -> Result<(), CoreError> {
    let c = &t.cpu;
    if m == Machine::Aarch64 {
        if c.x.len() != 31 {
            return Err(corrupt("aarch64 registers of the wrong shape"));
        }
        // `struct user_pt_regs`.
        for &v in &c.x {
            b.u64(v);
        }
        b.u64(c.sp);
        b.u64(c.pc);
        b.u64(c.pstate);
        return Ok(());
    }
    let (Ok(g), Ok(s)) = (
        <[u64; 16]>::try_from(c.gpr.as_slice()),
        <[u32; 6]>::try_from(c.segs.as_slice()),
    ) else {
        return Err(corrupt("x86 registers of the wrong shape"));
    };
    let [
        rax,
        rcx,
        rdx,
        rbx,
        rsp,
        rbp,
        rsi,
        rdi,
        r8,
        r9,
        r10,
        r11,
        r12,
        r13,
        r14,
        r15,
    ] = g;
    let [es, cs, ss, ds, fs, gs] = s.map(u64::from);
    // A snapshot keeps the flags a program can set; the bit that always
    // reads 1 and `IF` (always set in a process) are as Linux shows them.
    let flags = c.rflags | 0x202;
    // Not in a system call (a thread waiting in one is back on its
    // `syscall` instruction, about to make it).
    let orig = u64::MAX;
    if m == Machine::X86_64 {
        // `struct user_regs_struct`.
        for v in [
            r15, r14, r13, r12, rbp, rbx, r11, r10, r9, r8, rax, rcx, rdx, rsi, rdi, orig, c.rip,
            cs, flags, rsp, ss, t.fs_base, c.gs_base, ds, es, fs, gs,
        ] {
            b.u64(v);
        }
    } else {
        // `struct user_regs_struct32`.
        for v in [
            rbx, rcx, rdx, rsi, rdi, rbp, rax, ds, es, fs, gs, orig, c.rip, cs, flags, rsp, ss,
        ] {
            b.u32(v as u32);
        }
    }
    Ok(())
}

/// `struct elf_prstatus` of thread `t` of a process (`leader`: what the
/// group shares) dying of `sig`; `cpu_ns` is the CPU time to show for it.
fn prstatus(
    m: Machine,
    t: &img::TaskImage,
    leader: &img::TaskImage,
    sig: i32,
    cpu_ns: u128,
    fpvalid: bool,
) -> Result<Vec<u8>, CoreError> {
    let mut b = Buf::new(m.wide());
    // `pr_info`: `si_signo`, `si_code`, `si_errno` (Linux fills the first).
    b.i32(sig);
    b.i32(0);
    b.i32(0);
    b.u16(sig as u16); // pr_cursig
    b.u16(0);
    b.word(t.pending); // pr_sigpend
    b.word(t.blocked); // pr_sighold
    b.i32(t.pid);
    b.i32(leader.ppid);
    b.i32(leader.pgid);
    b.i32(leader.sid);
    b.timeval(cpu_ns); // pr_utime
    b.timeval(0); // pr_stime
    b.timeval(leader.child_cpu_ns); // pr_cutime
    b.timeval(0); // pr_cstime
    gregs(m, t, &mut b)?;
    b.i32(i32::from(fpvalid));
    b.align();
    Ok(b.b)
}

/// `struct elf_prpsinfo` of the process `t` leads.
fn prpsinfo(m: Machine, t: &img::TaskImage) -> Vec<u8> {
    let mut b = Buf::new(m.wide());
    let (state, sname) = match t.run.state.as_str() {
        "stopped" => (3, b'T'),
        "zombie" => (4, b'Z'),
        _ => (0, b'R'),
    };
    let nice = t.sched.get(2).copied().unwrap_or(0);
    b.bytes(&[state, sname, u8::from(sname == b'Z'), nice as i8 as u8]);
    b.align();
    b.word(0); // pr_flag
    let id = |i: usize| t.creds.get(i).copied().unwrap_or(0);
    if m.wide() {
        b.u32(id(0));
        b.u32(id(4));
    } else {
        // `__kernel_uid_t` is 16 bits there.
        b.u16(id(0) as u16);
        b.u16(id(4) as u16);
    }
    b.i32(t.tgid);
    b.i32(t.ppid);
    b.i32(t.pgid);
    b.i32(t.sid);
    let comm = t.comm.as_bytes();
    b.fixed(&comm[..comm.len().min(15)], 16);
    // `pr_psargs`: the start of the argument list, its NULs spaces.
    let args: Vec<u8> = t
        .cmdline
        .0
        .iter()
        .take(79)
        .map(|&c| if c == 0 { b' ' } else { c })
        .collect();
    b.fixed(&args, 80);
    b.align();
    b.b
}

/// `siginfo_t` (128 bytes).
fn siginfo(m: Machine, s: &Sig) -> Vec<u8> {
    let mut b = Buf::new(m.wide());
    b.i32(s.signo);
    b.i32(s.errno);
    b.i32(s.code);
    b.align();
    match s.addr {
        Some(a) => b.word(a),
        None => {
            b.i32(s.pid);
            b.u32(s.uid);
        }
    }
    b.b.resize(128, 0);
    b.b
}

/// The `NT_FILE` note's contents: every mapping of a file, with its name.
fn files_note(m: Machine, vmas: &[img::VmaImage]) -> Option<Vec<u8>> {
    let named: Vec<&img::VmaImage> = vmas.iter().filter(|v| !v.name.is_empty()).collect();
    if named.is_empty() {
        return None;
    }
    let mut b = Buf::new(m.wide());
    b.word(named.len() as u64);
    b.word(PAGE);
    for v in &named {
        b.word(v.start);
        b.word(v.start + v.pages * PAGE);
        b.word(v.pgoff);
    }
    for v in &named {
        b.bytes(v.name.as_bytes());
        b.bytes(&[0]);
    }
    Some(b.b)
}

/// The i387 `FSAVE` image (`struct user_i387_ia32_struct`) of an `FXSAVE`
/// one, as Linux's `convert_from_fxsr` makes it for a 32-bit process of a
/// 64-bit kernel.
fn fsave_of(fx: &[u8; 512], cs: u32, ds: u32) -> Vec<u8> {
    let u16_at = |o: usize| u32::from(u16::from_le_bytes([fx[o], fx[o + 1]]));
    let (cwd, swd, ftw) = (u16_at(0), u16_at(2), fx[4]);
    let tos = (swd >> 11) & 7;
    // The full tag word, from the abridged one and the registers.
    let mut twd = 0xffff_0000u32;
    for i in 0..8u32 {
        let tag = if ftw & (1 << i) == 0 {
            3 // empty
        } else {
            let st = &fx[32 + 16 * (i.wrapping_sub(tos) & 7) as usize..][..10];
            match u16::from_le_bytes([st[8], st[9]]) & 0x7fff {
                0x7fff => 2,                               // special
                0 if st[..8].iter().all(|&b| b == 0) => 1, // zero
                0 => 2,
                _ if st[7] & 0x80 != 0 => 0, // valid
                _ => 2,
            }
        };
        twd |= tag << (2 * i);
    }
    let mut b = Buf::new(false);
    b.u32(cwd | 0xffff_0000);
    b.u32(swd | 0xffff_0000);
    b.u32(twd);
    b.bytes(&fx[8..12]); // fip
    b.u32(cs);
    b.bytes(&fx[16..20]); // foo
    b.u32(ds | 0xffff_0000);
    for i in 0..8 {
        b.bytes(&fx[32 + 16 * i..][..10]);
    }
    b.b
}

/// An x86 thread's floating-point (and for an i386 one, TLS) notes, in
/// Linux's order; whether there's an `NT_PRFPREG`; and whether its state is
/// an `XSAVE` one with AVX (the core then ends with the layout note).
fn x86_fp_notes(
    m: Machine,
    t: &img::TaskImage,
    xcr0: u64,
) -> Result<(Vec<u8>, bool, bool), CoreError> {
    let mut out = Vec::new();
    let xs = &t.cpu.xsave.0;
    let mut avx = false;
    if !xs.is_empty() {
        if xs.len() < 512 {
            return Err(corrupt("an XSAVE area too short"));
        }
        let bv = if xs.len() >= 576 {
            u64::from_le_bytes(xs[512..520].try_into().unwrap())
        } else {
            3
        };
        if bv & !7 != 0 {
            return Err(unsupported(format!(
                "CPU state beyond AVX (XSAVE components {bv:#x})"
            )));
        }
        if bv & 4 != 0 && xs.len() < 832 {
            return Err(corrupt(
                "an XSAVE area without the AVX state it says it has",
            ));
        }
        // The guest's XCR0, or for a snapshot from before it was kept what
        // the area has room for.
        let xcr0 = if xcr0 == 0 {
            if xs.len() >= 832 { 7 } else { 3 }
        } else {
            xcr0 & 7
        };
        avx = (xcr0 | bv) & 4 != 0 && xs.len() >= 832;
        // The legacy area as Linux's `copy_xstate_to_uabi_buf` gives it: a
        // component in its initial state reads as that, whatever the area
        // holds.
        let mut fx = [0u8; 512];
        fx[..416].copy_from_slice(&xs[..416]);
        if bv & 1 == 0 {
            fx[..24].fill(0);
            fx[..2].copy_from_slice(&0x37fu16.to_le_bytes());
            fx[32..160].fill(0);
        }
        if bv & 2 == 0 {
            fx[160..416].fill(0);
        }
        if bv & 6 == 0 {
            fx[24..28].copy_from_slice(&0x1f80u32.to_le_bytes());
        }
        if m == Machine::I386 {
            let seg = |i: usize| t.cpu.segs.get(i).copied().unwrap_or(0);
            note(&mut out, "CORE", NT_PRFPREG, &fsave_of(&fx, seg(1), seg(3)));
            note(&mut out, "LINUX", NT_PRXFPREG, &fx);
        } else {
            note(&mut out, "CORE", NT_PRFPREG, &fx);
        }
        if avx {
            // The standard-format area, XCR0 where Linux keeps it for a
            // debugger (the first of the software-reserved words).
            let mut x = vec![0u8; 832];
            x[..512].copy_from_slice(&fx);
            x[464..472].copy_from_slice(&7u64.to_le_bytes());
            x[512..520].copy_from_slice(&bv.to_le_bytes());
            if bv & 4 != 0 {
                x[576..832].copy_from_slice(&xs[576..832]);
            }
            note(&mut out, "LINUX", NT_X86_XSTATE, &x);
        }
    }
    if m == Machine::I386 && t.cpu.tls_desc.iter().any(|&d| d != 0) {
        // `struct user_desc` × 3, as `fill_user_desc` makes them.
        let mut b = Buf::new(false);
        for (i, &d) in t.cpu.tls_desc.iter().take(3).enumerate() {
            let ty = (d >> 40) & 0xf;
            let bit = |n: u32| u32::from(d & (1 << n) != 0);
            b.u32(GDT_ENTRY_TLS_MIN + i as u32);
            b.u32((((d >> 16) & 0xff_ffff) | ((d >> 56) << 24)) as u32);
            b.u32(((d & 0xffff) | ((d >> 32) & 0xf_0000)) as u32);
            b.u32(
                bit(54)
                    | ((ty >> 2) as u32) << 1
                    | u32::from(ty & 2 == 0) << 3
                    | bit(55) << 4
                    | (1 - bit(47)) << 5
                    | bit(52) << 6
                    | bit(53) << 7,
            );
        }
        note(&mut out, "LINUX", NT_386_TLS, &b.b);
    }
    Ok((out, !xs.is_empty(), avx))
}

/// An aarch64 thread's `NT_PRFPREG` (`struct user_fpsimd_state`) and
/// `NT_ARM_TLS`, and whether there's the first.
fn a64_fp_notes(t: &img::TaskImage) -> Result<(Vec<u8>, bool), CoreError> {
    let mut out = Vec::new();
    // A snapshot's is the signal frame's order: FPSR, FPCR, V0-V31.
    let f = &t.cpu.fpsimd.0;
    if !f.is_empty() {
        if f.len() != 520 {
            return Err(corrupt("aarch64 FP registers of the wrong shape"));
        }
        let mut d = Vec::with_capacity(528);
        d.extend_from_slice(&f[8..]);
        d.extend_from_slice(&f[..8]);
        d.extend_from_slice(&[0; 8]);
        note(&mut out, "CORE", NT_PRFPREG, &d);
    }
    note(&mut out, "LINUX", NT_ARM_TLS, &t.cpu.tpidr.to_le_bytes());
    Ok((out, !f.is_empty()))
}

/// The value of `key` in an auxiliary vector of `long`s.
fn auxv_get(auxv: &[u8], wide: bool, key: u64) -> Option<u64> {
    let w = if wide { 8 } else { 4 };
    let word = |b: &[u8]| {
        if wide {
            u64::from_le_bytes(b.try_into().unwrap())
        } else {
            u64::from(u32::from_le_bytes(b.try_into().unwrap()))
        }
    };
    auxv.chunks_exact(2 * w)
        .map(|p| (word(&p[..w]), word(&p[w..])))
        .take_while(|&(k, _)| k != 0)
        .find(|&(k, _)| k == key)
        .map(|(_, v)| v)
}

/// The process to dump: its threads (the first is the core's first), its
/// leader's record (what the group shares), its address space.
struct Target<'a> {
    machine: Machine,
    tgid: i32,
    threads: Vec<&'a img::TaskImage>,
    leader: &'a img::TaskImage,
    mm: u32,
    space: &'a img::SpaceImage,
    failure: Option<img::FailureImage>,
}

impl<'a> Target<'a> {
    fn find(
        manifest: &img::Manifest,
        machine: &'a img::MachineImage,
        opts: &CoreOptions,
    ) -> Result<Self, CoreError> {
        let failure = manifest
            .failure
            .clone()
            .or_else(|| report::legacy_failure(manifest));
        let want = opts
            .pid
            .or(failure.as_ref().map(|f| f.pid))
            .filter(|&p| p > 0)
            .unwrap_or(1);
        let Some(asked) = machine.tasks.iter().find(|t| t.pid == want) else {
            return Err(CoreError::NoProcess(format!(
                "the snapshot has no process {want}"
            )));
        };
        let tgid = asked.tgid;
        let failure = failure.filter(|f| f.pid == tgid);
        let mut threads: Vec<&img::TaskImage> = machine
            .tasks
            .iter()
            .filter(|t| t.tgid == tgid && t.run.state != "zombie")
            .collect();
        if threads.is_empty() {
            return Err(CoreError::NoProcess(format!(
                "process {tgid} has exited (a zombie nobody has waited for yet): \
                 nothing of it is left to dump"
            )));
        }
        // The first thread: the one asked for, the one that failed, the
        // leader.
        threads.sort_by_key(|t| t.pid);
        let live = |tid: i32| threads.iter().any(|t| t.pid == tid);
        let first = Some(want)
            .filter(|&p| p != tgid && live(p))
            .or(failure.as_ref().map(|f| f.tid).filter(|&p| live(p)))
            .or(Some(tgid).filter(|&p| live(p)))
            .unwrap_or(threads[0].pid);
        threads.sort_by_key(|t| (t.pid != first, t.pid));
        let leader = machine
            .tasks
            .iter()
            .find(|t| t.pid == tgid)
            .unwrap_or(threads[0]);
        let mm = threads[0].mm;
        if threads.iter().any(|t| t.mm != mm) {
            return Err(corrupt("a process's threads in different address spaces"));
        }
        let space = machine
            .spaces
            .get(mm as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| corrupt("a process with no address space"))?;
        let arch = threads[0].cpu.arch.as_str();
        if threads.iter().any(|t| t.cpu.arch != arch) {
            return Err(corrupt("a process's threads of different architectures"));
        }
        let kind = match arch {
            "x86_64" if space.ia32 => Machine::I386,
            "x86_64" => Machine::X86_64,
            "aarch64" => Machine::Aarch64,
            "arm" => {
                return Err(unsupported(
                    "it is a 32-bit ARM process, and 32-bit ARM cores aren't written",
                ));
            }
            other => {
                return Err(unsupported(format!("its registers are {other}'s")));
            }
        };
        Ok(Self {
            machine: kind,
            tgid,
            threads,
            leader,
            mm,
            space,
            failure,
        })
    }

    /// The signal the process was dying of.
    fn signal(&self) -> Sig {
        let Some(f) = self.failure.as_ref() else {
            return Sig::default();
        };
        let Some(signo) = f.signal.filter(|&s| s > 0) else {
            return Sig::default();
        };
        let mut s = Sig {
            signo,
            code: f.si_code,
            addr: f.addr,
            ..Sig::default()
        };
        if f.kind == "signal" {
            // One somebody sent: it's still queued for the thread.
            s.addr = None;
            let queued = self
                .threads
                .iter()
                .flat_map(|t| &t.queued)
                .find(|q| q.sig as i32 == signo);
            if let Some(q) = queued {
                (s.code, s.errno, s.pid, s.uid) = (q.code, q.errno, q.pid, q.uid);
            }
        }
        s
    }
}

/// The `PT_LOAD`s of one run of an address space, `[lo, hi)`, all of one
/// kind — anonymous memory, or (`by_ref`) a mapping of a file the snapshot
/// keeps by reference: a segment with contents from each run of pages the
/// snapshot holds (`held`), the pages after it that it doesn't hold as the
/// rest of its size. Returns the bytes with contents and without.
fn piece(
    segs: &mut Vec<Seg>,
    (lo, hi): (u64, u64),
    flags: u32,
    by_ref: bool,
    held: &Runs,
) -> (u64, u64) {
    // A file's own pages are not zeros: nothing fills a gap of those.
    let gap = if by_ref { 0 } else { GAP_FILL * PAGE };
    let mut extents: Vec<(u64, u64)> = Vec::new();
    for (a, b) in held.within(lo, hi) {
        match extents.last_mut() {
            Some(e) if a - e.1 <= gap => e.1 = b,
            _ => extents.push((a, b)),
        }
    }
    let seg = |vaddr: u64, end: u64, filesz: u64| Seg {
        vaddr,
        memsz: end - vaddr,
        filesz,
        flags,
        offset: 0,
        inline: None,
    };
    let first = extents.first().map_or(hi, |e| e.0);
    if first > lo {
        segs.push(seg(lo, first, 0));
    }
    let mut with = 0;
    for (i, &(a, b)) in extents.iter().enumerate() {
        let end = extents.get(i + 1).map_or(hi, |n| n.0);
        segs.push(seg(a, end, b - a));
        with += b - a;
    }
    (with, hi - lo - with)
}

/// Writes pages where they belong in the core.
struct PageWriter<'a, W> {
    w: W,
    /// Segments' contents, in address order: address, length, file offset.
    extents: &'a [(u64, u64, u64)],
    /// Where the file's cursor is.
    pos: Option<u64>,
    written: u64,
}

impl<W: Write + Seek> PageWriter<'_, W> {
    /// Write `data`, the memory at `addr` on (what of it is in a segment).
    fn put(&mut self, mut addr: u64, mut data: &[u8]) -> io::Result<()> {
        while !data.is_empty() {
            let i = self.extents.partition_point(|e| e.0 + e.1 <= addr);
            let Some(&(start, len, offset)) = self.extents.get(i) else {
                break;
            };
            let from = addr.max(start);
            let Some(rest) = data.get((from - addr) as usize..) else {
                break;
            };
            let n = (rest.len() as u64).min(start + len - from) as usize;
            let at = offset + (from - start);
            if self.pos != Some(at) {
                self.w.seek(SeekFrom::Start(at))?;
            }
            self.w.write_all(&rest[..n])?;
            self.pos = Some(at + n as u64);
            self.written += n as u64;
            addr = from + n as u64;
            data = &rest[n..];
        }
        Ok(())
    }
}

/// Write an ELF core dump of one process of the snapshot read from
/// `snapshot` (a file: it's read twice) to `out`, which should be empty
/// (pages that read as zeros are skipped over, so the file comes out
/// sparse). What a debugger makes of it:
/// `gdb <the process's executable> <core>`, with `set sysroot <the guest's
/// root>` for the libraries it had mapped.
pub fn write_core<R: Read + Seek, W: Write + Seek>(
    mut snapshot: R,
    opts: &CoreOptions,
    mut out: W,
) -> Result<CoreInfo, CoreError> {
    let start = snapshot.stream_position().map_err(SnapshotError::from)?;
    let scan = Scan::read(&mut snapshot)?;
    let manifest = scan
        .manifest
        .as_ref()
        .ok_or_else(|| corrupt("no manifest"))?;
    let machine = scan
        .machine
        .as_ref()
        .ok_or_else(|| corrupt("no machine state"))?;
    let t = Target::find(manifest, machine, opts)?;
    let m = t.machine;
    let mut vmas: Vec<img::VmaImage> = scan
        .memory
        .iter()
        .flat_map(|mi| &mi.spaces)
        .filter(|s| s.space == t.mm)
        .flat_map(|s| s.vmas.iter().cloned())
        .collect();
    vmas.sort_by_key(|v| v.start);
    let objs: &[img::MemObjImage] = scan.memory.as_ref().map_or(&[][..], |mi| &mi.objs[..]);

    // The pages of its own the snapshot holds, and those it holds of what
    // it maps (an object's, a System V segment's) where it has none of its
    // own.
    let private = Runs::new(
        scan.pages
            .iter()
            .filter(|p| p.0 == t.mm)
            .map(|&(_, addr, len)| (addr, addr + len))
            .chain(
                scan.refs
                    .iter()
                    .filter(|r| r.space == t.mm)
                    .map(|r| (r.addr, r.addr + r.pages * PAGE)),
            )
            .collect(),
    );
    let mut refs = Copies::<u32>::default();
    for r in scan.refs.iter().filter(|r| r.space == t.mm) {
        if !r.addr.is_multiple_of(PAGE) || !r.src_addr.is_multiple_of(PAGE) {
            return Err(corrupt("pages not page-aligned"));
        }
        let c = Span {
            src: r.src_addr,
            len: r.pages * PAGE,
            dst: r.addr,
        };
        refs.add(r.src_space, c);
    }
    refs.finish();
    let mut obj_copies = Copies::<u32>::default();
    for v in &vmas {
        if objs.get(v.obj as usize).is_none() {
            return Err(corrupt("a mapping of no object"));
        }
        for (lo, hi) in private.gaps(v.start, v.start + v.pages * PAGE) {
            let c = Span {
                src: v.pgoff * PAGE + (lo - v.start),
                len: hi - lo,
                dst: lo,
            };
            obj_copies.add(v.obj, c);
        }
    }
    obj_copies.finish();
    let mut shm_copies = Copies::<i32>::default();
    let segments = machine.sysv.iter().flat_map(|s| &s.shms);
    for seg in segments {
        for a in seg.attaches.iter().filter(|a| a.space == t.mm) {
            for (lo, hi) in private.gaps(a.addr, a.addr + seg.pages * PAGE) {
                let c = Span {
                    src: lo - a.addr,
                    len: hi - lo,
                    dst: lo,
                };
                shm_copies.add(seg.id, c);
            }
        }
    }
    shm_copies.finish();
    let mut held = private.0.clone();
    let mut hold = |_: u64, dst: u64, len: u64| {
        held.push((dst, dst + len));
        Ok::<(), CoreError>(())
    };
    for &(obj, off, len) in &scan.obj_pages {
        obj_copies.each(&obj, off, len, &mut hold)?;
    }
    for &(id, off, len) in &scan.shm_pages {
        shm_copies.each(&id, off, len, &mut hold)?;
    }
    let held = Runs::new(held);

    // The segments.
    let mut info = CoreInfo {
        pid: t.tgid,
        comm: t.leader.comm.clone(),
        exe: t.leader.exe.clone(),
        machine: m.name().into(),
        threads: t.threads.iter().map(|t| t.pid).collect(),
        failure: t.failure.clone(),
        ..CoreInfo::default()
    };
    let mut segs: Vec<Seg> = Vec::new();
    let mut last = 0;
    for r in &t.space.regions {
        if r.start >= r.end
            || r.start < last
            || !r.start.is_multiple_of(PAGE)
            || !r.end.is_multiple_of(PAGE)
        {
            return Err(corrupt("an address space's mappings out of order"));
        }
        last = r.end;
        // PROT_READ, PROT_WRITE, PROT_EXEC → PF_R, PF_W, PF_X.
        let flags = (r.prot & 1) << 2 | (r.prot & 2) | (r.prot & 4) >> 2;
        let mut at = r.start;
        while at < r.end {
            // The mapping `at` is in, or the anonymous memory up to the next.
            let i = vmas.partition_point(|v| v.start <= at);
            let vma = i
                .checked_sub(1)
                .map(|i| &vmas[i])
                .filter(|v| at < v.start + v.pages * PAGE);
            let end = match vma {
                Some(v) => v.start + v.pages * PAGE,
                None => vmas.get(i).map_or(r.end, |v| v.start),
            }
            .min(r.end);
            let by_ref = vma.is_some_and(|v| objs[v.obj as usize].kind == "file");
            let (with, without) = piece(&mut segs, (at, end), flags, by_ref, &held);
            info.memory_bytes += with;
            if let Some(v) = vma
                && by_ref
                && without != 0
            {
                info.file_bytes += without;
                if !info.files.contains(&v.name) {
                    info.files.push(v.name.clone());
                }
            }
            at = end;
        }
    }
    // The 64-bit vDSO isn't a page of the address space's: its image is the
    // space's record, where the auxiliary vector says.
    let auxv = &t.leader.auxv.0;
    if !t.space.vdso.0.is_empty()
        && let Some(va) = auxv_get(auxv, m.wide(), AT_SYSINFO_EHDR)
    {
        let mut image = t.space.vdso.0.clone();
        image.resize(image.len().next_multiple_of(PAGE as usize), 0);
        let len = image.len() as u64;
        if !segs
            .iter()
            .any(|s| s.vaddr < va + len && va < s.vaddr + s.memsz)
        {
            info.memory_bytes += len;
            segs.push(Seg {
                vaddr: va,
                memsz: len,
                filesz: len,
                flags: 5,
                offset: 0,
                inline: Some(image),
            });
            segs.sort_by_key(|s| s.vaddr);
        }
    }

    // The notes.
    let sig = t.signal();
    info.signal = sig.signo;
    let xcr0 = manifest.cpu.x86_xcr0;
    let mut notes = Vec::new();
    let mut xsave_layout = false;
    for (n, th) in t.threads.iter().enumerate() {
        let (fp, fpvalid) = if m == Machine::Aarch64 {
            a64_fp_notes(th)?
        } else {
            let (fp, valid, avx) = x86_fp_notes(m, th, xcr0)?;
            xsave_layout |= avx;
            (fp, valid)
        };
        // The leader's time is the group's.
        let cpu_ns = if th.pid == t.tgid {
            machine
                .rlimits
                .get(th.rlimits as usize)
                .map_or(th.cpu_ns, |r| u128::from(r.cpu_ns).max(th.cpu_ns))
        } else {
            th.cpu_ns
        };
        let status = prstatus(m, th, t.leader, sig.signo, cpu_ns, fpvalid)?;
        note(&mut notes, "CORE", NT_PRSTATUS, &status);
        if n == 0 {
            note(&mut notes, "CORE", NT_PRPSINFO, &prpsinfo(m, t.leader));
            if sig.signo != 0 {
                note(&mut notes, "CORE", NT_SIGINFO, &siginfo(m, &sig));
            }
            if !auxv.is_empty() {
                note(&mut notes, "CORE", NT_AUXV, auxv);
            }
            if let Some(files) = files_note(m, &vmas) {
                note(&mut notes, "CORE", NT_FILE, &files);
            }
        }
        notes.extend_from_slice(&fp);
    }
    if xsave_layout {
        // `struct x86_xfeat_component` for each extended component: AVX's.
        let mut b = Buf::new(true);
        for v in [2, 256, 576, 0] {
            b.u32(v);
        }
        note(&mut notes, "LINUX", NT_X86_XSAVE_LAYOUT, &b.b);
    }

    // The file: header, program headers, notes, then the segments' contents
    // from a page boundary on.
    let wide = m.wide();
    let (ehsize, phentsize, shentsize): (u64, u64, u64) =
        if wide { (64, 56, 64) } else { (52, 32, 40) };
    let phnum = segs.len() as u64 + 1;
    let notes_at = ehsize + phnum * phentsize;
    let data_at = (notes_at + notes.len() as u64).next_multiple_of(PAGE);
    let mut offset = data_at;
    for s in &mut segs {
        s.offset = offset;
        offset += s.filesz;
    }
    let data_end = offset;
    // More segments than `e_phnum` can say: the count goes in a section
    // header, after the contents (`PN_XNUM`).
    let xnum = phnum >= PN_XNUM;
    let size = if xnum { data_end + shentsize } else { data_end };
    if !wide && (size > u64::from(u32::MAX) || segs.iter().any(|s| s.vaddr + s.memsz > 1 << 32)) {
        return Err(unsupported("more memory than a 32-bit core file can hold"));
    }
    info.segments = segs.len() as u64;
    info.size = size;

    let mut h = Buf::new(wide);
    h.bytes(b"\x7fELF");
    h.bytes(&[if wide { 2 } else { 1 }, 1, 1, 0]); // class, LSB, EV_CURRENT, ELFOSABI_NONE
    h.bytes(&[0; 8]);
    h.u16(4); // ET_CORE
    h.u16(m.e_machine());
    h.u32(1); // e_version
    h.word(0); // e_entry
    h.word(ehsize); // e_phoff
    h.word(if xnum { data_end } else { 0 }); // e_shoff
    h.u32(0); // e_flags
    h.u16(ehsize as u16);
    h.u16(phentsize as u16);
    h.u16(phnum.min(PN_XNUM) as u16);
    h.u16(if xnum { shentsize as u16 } else { 0 });
    h.u16(u16::from(xnum)); // e_shnum
    h.u16(0); // e_shstrndx
    let mut phdr = |ty: u32, flags: u32, [off, vaddr, filesz, memsz, align]: [u64; 5]| {
        h.u32(ty);
        if wide {
            h.u32(flags);
        }
        h.word(off);
        h.word(vaddr);
        h.word(0); // p_paddr
        h.word(filesz);
        h.word(memsz);
        if !wide {
            h.u32(flags);
        }
        h.word(align);
    };
    phdr(4, 0, [notes_at, 0, notes.len() as u64, 0, 4]); // PT_NOTE
    for s in &segs {
        phdr(1, s.flags, [s.offset, s.vaddr, s.filesz, s.memsz, PAGE]); // PT_LOAD
    }
    h.bytes(&notes);
    out.seek(SeekFrom::Start(0)).map_err(CoreError::Io)?;
    out.write_all(&h.b).map_err(CoreError::Io)?;
    for s in &segs {
        if let Some(image) = &s.inline {
            out.seek(SeekFrom::Start(s.offset)).map_err(CoreError::Io)?;
            out.write_all(image).map_err(CoreError::Io)?;
        }
    }

    // The pages, as the second pass comes by them.
    let extents: Vec<(u64, u64, u64)> = segs
        .iter()
        .filter(|s| s.filesz != 0 && s.inline.is_none())
        .map(|s| (s.vaddr, s.filesz, s.offset))
        .collect();
    let expected: u64 = extents
        .iter()
        .map(|&(a, len, _)| held.within(a, a + len).map(|(a, b)| b - a).sum::<u64>())
        .sum();
    let mut pw = PageWriter {
        w: &mut out,
        extents: &extents,
        pos: None,
        written: 0,
    };
    snapshot
        .seek(SeekFrom::Start(start))
        .map_err(SnapshotError::from)?;
    let mut reader = container::Reader::new(&mut snapshot).map_err(SnapshotError::from)?;
    while let Some(c) = reader.next_chunk().map_err(SnapshotError::from)? {
        match c.kind {
            kind::PAGES => {
                let p: img::PageRun = rec::from_slice(&c.data)?;
                let data = &p.data.0;
                if p.space == t.mm {
                    pw.put(p.addr, data).map_err(CoreError::Io)?;
                }
                refs.each(&p.space, p.addr, data.len() as u64, |off, dst, len| {
                    pw.put(dst, &data[off as usize..(off + len) as usize])
                })
                .map_err(CoreError::Io)?;
            }
            kind::OBJ_PAGES => {
                let p: img::ObjPages = rec::from_slice(&c.data)?;
                let data = &p.data.0;
                obj_copies
                    .each(&p.obj, p.offset, data.len() as u64, |off, dst, len| {
                        pw.put(dst, &data[off as usize..(off + len) as usize])
                    })
                    .map_err(CoreError::Io)?;
            }
            kind::SYSV_SHM_PAGES => {
                let p: img::SysvShmPages = rec::from_slice(&c.data)?;
                let data = &p.data.0;
                shm_copies
                    .each(&p.id, p.offset, data.len() as u64, |off, dst, len| {
                        pw.put(dst, &data[off as usize..(off + len) as usize])
                    })
                    .map_err(CoreError::Io)?;
            }
            _ => {}
        }
    }
    // Every page counted on is in: a page two records give, or one a
    // record promises of a page that isn't there, would make a core that
    // reads wrongly.
    if pw.written != expected {
        return Err(corrupt(format!(
            "its pages don't add up for process {} ({} bytes found, {expected} expected)",
            t.tgid, pw.written
        )));
    }
    if xnum {
        // The section header that holds the count (`fill_extnum_info`).
        let mut s = Buf::new(wide);
        s.u32(0); // sh_name
        s.u32(0); // SHT_NULL
        s.word(0); // sh_flags
        s.word(0); // sh_addr
        s.word(0); // sh_offset
        s.word(1); // sh_size: e_shnum
        s.u32(0); // sh_link: e_shstrndx
        s.u32(phnum as u32); // sh_info
        s.word(0);
        s.word(0);
        out.seek(SeekFrom::Start(data_end)).map_err(CoreError::Io)?;
        out.write_all(&s.b).map_err(CoreError::Io)?;
    }
    // Contents that end in a hole still make the file that long.
    let len = out.seek(SeekFrom::End(0)).map_err(CoreError::Io)?;
    if len < size {
        out.seek(SeekFrom::Start(size - 1)).map_err(CoreError::Io)?;
        out.write_all(&[0]).map_err(CoreError::Io)?;
    }
    out.flush().map_err(CoreError::Io)?;
    Ok(info)
}
