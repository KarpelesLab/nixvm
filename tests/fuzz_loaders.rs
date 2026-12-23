//! Fuzzes what reads a program: the ELF loader ([`nixvm::loader`]: static,
//! static-PIE and dynamic programs with their interpreter, 64-bit and the
//! 32-bit i386 and ARM ones), `execve` of such files and of `#!` scripts
//! through the real kernel, and with feature `darwin` the Mach-O reader and
//! loader ([`nixvm::darwin::macho`], [`nixvm::darwin::load`]) and the dyld
//! shared cache's slide info ([`nixvm::darwin::cache`]). A program is a
//! file out of an image from anywhere, and the guest writes its own: one
//! that is damaged or made up must fail to load (or load, and fault when it
//! runs), and never make the host panic, allocate by a number in it, or
//! hang.
//!
//! The files are made here, field by field (a header, program headers or
//! load commands, a dynamic section with relocations, an interpreter's
//! name, notes), then some of the fields are given a hostile value (a size
//! past the file, an address that wraps, a count that lies, an alignment
//! that isn't one) and now and then bytes are changed at random. Four
//! fuzzers:
//!
//! - `elf_load`: [`nixvm::loader::check`], `interp_path`, `load_static` and
//!   `load_dynamic` on a program and an interpreter, into a fresh address
//!   space;
//! - `elf_exec`: `execve` of such a program, its interpreter and `#!`
//!   scripts (long lines, no line, loops, one another) in the scripted
//!   machine of `tests/fuzz_common/machine.rs`, which then makes a few
//!   calls in whatever image it got and runs another program; with feature
//!   `darwin` the program may be a Mach-O one with its `dyld`;
//! - `macho_load` (feature `darwin`): thin and fat files through
//!   `macho::slices`, `select`, `MachO::parse` and `load::load`;
//! - `slide_info` (feature `darwin`): `SlideInfo::parse` and `slide_page`
//!   over pages of chained pointers.
//!
//! ```text
//! cargo test --test fuzz_loaders -- --nocapture            # a few seconds
//! cargo test --features darwin --test fuzz_loaders -- --nocapture
//! NIXVM_FUZZ_SECS=300 cargo test --release --test fuzz_loaders -- --nocapture
//! ```
//!
//! The knobs are `tests/fuzz_syscalls.rs`'s.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod fuzz_common;

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use fuzz_common::machine::{self, Config, Machine, Op, Replay, mounts_with};
use fuzz_common::{Rng, check_bytes, drive, mutate};
use nixvm::abi::Arch;
use nixvm::kernel::Pumped;
use nixvm::loader::{self, ProcessSpec};
use nixvm::vcpu::GuestMemory;
use nixvm::vcpu::mem::{DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE};

#[global_allocator]
static ALLOC: fuzz_common::CapAlloc = fuzz_common::CapAlloc;

// ---- files made field by field -------------------------------------------------------

/// A number in a file: where, how wide, and which way round.
#[derive(Clone, Copy)]
struct Field {
    at: usize,
    width: usize,
    big: bool,
}

/// A file and the numbers in it.
#[derive(Clone, Default)]
struct Image {
    bytes: Vec<u8>,
    fields: Vec<Field>,
}

impl Image {
    fn of(len: usize) -> Self {
        Self {
            bytes: vec![0; len],
            fields: Vec::new(),
        }
    }

    fn write(&mut self, f: Field, v: u64) {
        if self.bytes.len() < f.at + f.width {
            self.bytes.resize(f.at + f.width, 0);
        }
        let le = v.to_le_bytes();
        for i in 0..f.width {
            let b = if f.big { f.width - 1 - i } else { i };
            self.bytes[f.at + i] = le[b];
        }
    }

    fn read(&self, f: Field) -> u64 {
        let mut le = [0u8; 8];
        for i in 0..f.width {
            let b = if f.big { f.width - 1 - i } else { i };
            le[b] = self.bytes[f.at + i];
        }
        u64::from_le_bytes(le)
    }

    /// A little-endian number of `width` bytes at `at`.
    fn put(&mut self, at: usize, width: usize, v: u64) {
        let f = Field {
            at,
            width,
            big: false,
        };
        self.write(f, v);
        self.fields.push(f);
    }

    /// A big-endian one (a fat Mach-O header's).
    #[cfg(feature = "darwin")]
    fn put_be(&mut self, at: usize, width: usize, v: u64) {
        let f = Field {
            at,
            width,
            big: true,
        };
        self.write(f, v);
        self.fields.push(f);
    }

    fn text(&mut self, at: usize, s: &[u8]) {
        if self.bytes.len() < at + s.len() {
            self.bytes.resize(at + s.len(), 0);
        }
        self.bytes[at..at + s.len()].copy_from_slice(s);
    }

    /// Give up to three of the numbers a value that lies.
    fn lie(&mut self, rng: &mut Rng) {
        if self.fields.is_empty() {
            return;
        }
        for _ in 0..rng.range(1, 4) {
            let f = self.fields[rng.below(self.fields.len() as u64) as usize];
            let old = self.read(f);
            let max = if f.width == 8 {
                u64::MAX
            } else {
                (1u64 << (f.width * 8)) - 1
            };
            let near = rng.below(0x21);
            let top = DEFAULT_GUEST_BASE + DEFAULT_GUEST_VSIZE;
            let v = match rng.below(14) {
                0 => 0,
                1 => max,
                2 => max - near,
                3 => old.wrapping_add(near),
                4 => old.wrapping_sub(near),
                5 => old | (1 << (f.width * 8 - 1)),
                6 => rng.interesting(),
                7 => (self.bytes.len() as u64)
                    .wrapping_add(near)
                    .wrapping_sub(0x10),
                8 => 1 << rng.below(64),
                9 => top.wrapping_add(near << 8).wrapping_sub(0x1000),
                10 => (old & !0xfff).wrapping_sub(0x1000 * near),
                11 => u64::MAX - (rng.below(4) << 12) - near,
                12 => machine::PHYS.wrapping_add(near << 12),
                // Another number of the file.
                _ => {
                    let g = self.fields[rng.below(self.fields.len() as u64) as usize];
                    self.read(g)
                }
            };
            self.write(f, v);
        }
    }

    /// The file as a fuzzer gives it: as made one time in eight, else with
    /// numbers that lie, and one time in four bytes changed anywhere.
    fn hostile(mut self, rng: &mut Rng) -> Vec<u8> {
        if rng.chance(7, 8) {
            self.lie(rng);
        }
        if rng.chance(1, 4) {
            mutate(rng, &mut self.bytes);
        }
        self.bytes
    }
}

// ---- ELF ----------------------------------------------------------------------------------

const PT_LOAD: u64 = 1;
const PT_DYNAMIC: u64 = 2;
const PT_INTERP: u64 = 3;
const PT_NOTE: u64 = 4;
const PT_PHDR: u64 = 6;
const PT_TLS: u64 = 7;
const PT_GNU_STACK: u64 = 0x6474_e551;
const PT_GNU_PROPERTY: u64 = 0x6474_e553;

/// The name a made program gives its interpreter.
const INTERP: &str = "/bin/interp";

/// What an ELF file is made as.
#[derive(Clone, Copy, Debug)]
struct ElfKind {
    arch: Arch,
    class32: bool,
    /// `ET_DYN`: a PIE, or an interpreter.
    pie: bool,
    /// It names an interpreter.
    interp: bool,
}

impl ElfKind {
    fn any(rng: &mut Rng) -> Self {
        Self {
            arch: if rng.flip() {
                Arch::X86_64
            } else {
                Arch::Aarch64
            },
            class32: rng.chance(1, 3),
            pie: rng.flip(),
            interp: rng.flip(),
        }
    }

    const fn machine(self) -> u64 {
        match (self.arch, self.class32) {
            (Arch::X86_64, false) => 62,
            (Arch::X86_64, true) => 3,
            (Arch::Aarch64, false) => 183,
            (Arch::Aarch64, true) => 40,
        }
    }
}

/// A small ELF program of `kind`: its headers and a read-and-execute
/// segment, a writable one with a `.bss`, and whatever of a dynamic section
/// with relative relocations, an interpreter's name, a stack note, a
/// property note, a TLS template and a `PT_PHDR` that `with` has a bit for.
fn elf(kind: ElfKind, with: u64) -> Image {
    let mut f = Image::of(0x700);
    let (eh, ph) = if kind.class32 { (52, 32) } else { (64, 56) };
    let base: u64 = match (kind.pie, kind.class32) {
        (true, _) => 0,
        (false, true) => 0x0804_8000,
        (false, false) => 0x40_0000,
    };
    let data = base + 0x1400;
    // type, flags, offset, vaddr, filesz, memsz, align
    let mut phs: Vec<[u64; 7]> = Vec::new();
    if with & 1 != 0 {
        phs.push([PT_PHDR, 4, eh as u64, base + eh as u64, 0, 0, 8]);
    }
    if kind.interp {
        let n = INTERP.len() as u64 + 1;
        phs.push([PT_INTERP, 4, 0x3c0, base + 0x3c0, n, n, 1]);
    }
    phs.push([PT_LOAD, 5, 0, base, 0x400, 0x400, 0x1000]);
    phs.push([PT_LOAD, 6, 0x400, data, 0x300, 0x3000, 0x1000]);
    if kind.pie || with & 2 != 0 {
        phs.push([PT_DYNAMIC, 6, 0x400, data, 0x80, 0x80, 8]);
    }
    if with & 4 != 0 {
        phs.push([PT_GNU_STACK, 6 | (with >> 8 & 1), 0, 0, 0, 0, 16]);
    }
    if with & 8 != 0 {
        phs.push([PT_GNU_PROPERTY, 4, 0x3e0, base + 0x3e0, 0x20, 0x20, 8]);
        phs.push([PT_NOTE, 4, 0x3e0, base + 0x3e0, 0x20, 0x20, 4]);
    }
    if with & 16 != 0 {
        phs.push([PT_TLS, 4, 0x400, data, 0x10, 0x40, 8]);
    }
    let n = phs.len();
    for p in &mut phs {
        if p[0] == PT_PHDR {
            (p[4], p[5]) = ((n * ph) as u64, (n * ph) as u64);
        }
    }

    f.text(0, b"\x7fELF");
    f.bytes[4] = if kind.class32 { 1 } else { 2 };
    f.bytes[5] = 1;
    f.bytes[6] = 1;
    f.put(16, 2, if kind.pie { 3 } else { 2 });
    f.put(18, 2, kind.machine());
    f.put(20, 4, 1);
    let entry = base + 0x200;
    if kind.class32 {
        f.put(24, 4, entry);
        f.put(28, 4, eh as u64);
        f.put(32, 4, 0);
        // EABI version 5, for an ARM one.
        f.put(36, 4, if kind.machine() == 40 { 0x0500_0000 } else { 0 });
        f.put(40, 2, eh as u64);
        f.put(42, 2, ph as u64);
        f.put(44, 2, n as u64);
        f.put(46, 2, 40);
        f.put(48, 2, 0);
        f.put(50, 2, 0);
        for (i, p) in phs.iter().enumerate() {
            let at = eh + i * ph;
            // type, offset, vaddr, paddr, filesz, memsz, flags, align
            for (j, v) in [p[0], p[2], p[3], p[3], p[4], p[5], p[1], p[6]]
                .into_iter()
                .enumerate()
            {
                f.put(at + j * 4, 4, v);
            }
        }
    } else {
        f.put(24, 8, entry);
        f.put(32, 8, eh as u64);
        f.put(40, 8, 0);
        f.put(48, 4, 0);
        f.put(52, 2, eh as u64);
        f.put(54, 2, ph as u64);
        f.put(56, 2, n as u64);
        f.put(58, 2, 64);
        f.put(60, 2, 0);
        f.put(62, 2, 0);
        for (i, p) in phs.iter().enumerate() {
            let at = eh + i * ph;
            f.put(at, 4, p[0]);
            f.put(at + 4, 4, p[1]);
            // offset, vaddr, paddr, filesz, memsz, align
            for (j, v) in [p[2], p[3], p[3], p[4], p[5], p[6]].into_iter().enumerate() {
                f.put(at + 8 + j * 8, 8, v);
            }
        }
        // The dynamic section: three RELA and two REL relative
        // relocations, of words in the data segment.
        let relative = if kind.arch == Arch::X86_64 { 8 } else { 1027 };
        let dynamic: [(u64, u64); 8] = [
            (7, data + 0x100),  // DT_RELA
            (8, 3 * 24),        // DT_RELASZ
            (9, 24),            // DT_RELAENT
            (17, data + 0x200), // DT_REL
            (18, 2 * 16),       // DT_RELSZ
            (19, 16),           // DT_RELENT
            (0x6fff_fff9, 3),   // DT_RELACOUNT
            (0, 0),
        ];
        for (i, (tag, val)) in dynamic.into_iter().enumerate() {
            f.put(0x400 + i * 16, 8, tag);
            f.put(0x408 + i * 16, 8, val);
        }
        for i in 0..3 {
            f.put(0x500 + i * 24, 8, data + 0x280 + i as u64 * 8);
            f.put(0x508 + i * 24, 8, relative);
            f.put(0x510 + i * 24, 8, 0x200);
        }
        for i in 0..2 {
            f.put(0x600 + i * 16, 8, data + 0x2a0 + i as u64 * 8);
            f.put(0x608 + i * 16, 8, relative);
        }
    }
    if kind.interp {
        f.text(0x3c0, INTERP.as_bytes());
    }
    // An NT_GNU_PROPERTY_TYPE_0 note: one property of four bytes.
    f.put(0x3e0, 4, 4);
    f.put(0x3e4, 4, 0x10);
    f.put(0x3e8, 4, 5);
    f.text(0x3ec, b"GNU\0");
    f.put(0x3f0, 4, 0xc000_0002);
    f.put(0x3f4, 4, 4);
    f.put(0x3f8, 4, 3);
    f
}

/// A fresh address space for a guest of `arch`.
fn space(arch: Arch) -> GuestMemory {
    let mut mem = GuestMemory::new_split(DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE, machine::PHYS);
    mem.set_guest_arch(arch).expect("the guest's arch");
    mem
}

fn spec() -> ProcessSpec {
    ProcessSpec::new(
        vec!["/bin/x".to_string(), "a".to_string()],
        vec!["PATH=/bin".to_string()],
    )
}

/// What holds of a loaded image, whatever the file said.
fn loaded(mem: &GuestMemory, img: &loader::LoadedImage) {
    assert!(
        img.stack_bottom <= img.stack_pointer && img.stack_pointer <= img.stack_top,
        "the stack pointer {:#x} is outside the stack {:#x}..{:#x}",
        img.stack_pointer,
        img.stack_bottom,
        img.stack_top
    );
    assert_eq!(img.program_break % 4096, 0, "a break off its page");
    let auxv = if img.abi32.is_some() {
        loader::read_auxv_words(mem, img.stack_pointer, 4)
    } else {
        loader::read_auxv(mem, img.stack_pointer)
    };
    assert!(auxv.len() <= 4096, "an auxv of {} bytes", auxv.len());
}

/// Two files out of one input: the first's length (two bytes), the first,
/// the second.
fn two(input: &[u8]) -> (&[u8], &[u8]) {
    let Some((n, rest)) = input.split_first_chunk::<2>() else {
        return (input, &[]);
    };
    let n = usize::from(u16::from_le_bytes(*n)).min(rest.len());
    rest.split_at(n)
}

fn joined(a: &[u8], b: &[u8]) -> Vec<u8> {
    let mut out = (a.len() as u16).to_le_bytes().to_vec();
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out
}

/// What `elf_load` gives its input to: a program and an interpreter.
pub fn elf_load_target(input: &[u8]) {
    let (exe, interp) = two(input);
    for arch in [Arch::X86_64, Arch::Aarch64] {
        let _ = loader::check(exe, arch);
        let _ = loader::check(interp, arch);
    }
    let _ = loader::interp_path(exe);
    let _ = loader::is_arm32(exe);
    // The machine's architecture is the file's, and the other one.
    let named = match exe.get(18) {
        Some(183 | 40) => Arch::Aarch64,
        _ => Arch::X86_64,
    };
    let other = if named == Arch::X86_64 {
        Arch::Aarch64
    } else {
        Arch::X86_64
    };
    for arch in [named, other] {
        let mut mem = space(arch);
        if let Ok(img) = loader::load_static(&mut mem, exe, &spec()) {
            loaded(&mem, &img);
        }
        let mut mem = space(arch);
        if let Ok(img) = loader::load_dynamic(&mut mem, exe, interp, &spec()) {
            loaded(&mem, &img);
        }
    }
}

#[test]
fn elf_load() {
    let name = "elf_load";
    fuzz_common::on_small_stack(1024, || {
        drive(name, 2000, |seed| {
            let mut rng = Rng::new(seed);
            let kind = ElfKind::any(&mut rng);
            let exe = elf(kind, rng.next()).hostile(&mut rng);
            // An interpreter is a PIE of the same machine: most of the time.
            let mut of = ElfKind {
                pie: rng.chance(7, 8),
                interp: rng.chance(1, 8),
                ..kind
            };
            if rng.chance(1, 8) {
                of = ElfKind::any(&mut rng);
            }
            let interp = elf(of, rng.next()).hostile(&mut rng);
            let input = joined(&exe, &interp);
            check_bytes(name, seed, &input, &elf_load_target).map(|()| 1)
        });
    });
}

// ---- execve -------------------------------------------------------------------------------

/// The files a case's machine has, in the order an input holds them.
const FILES: [&str; 6] = [
    "bin/x",
    "bin/interp",
    "bin/s0",
    "bin/s1",
    "bin/s2",
    "usr/lib/dyld",
];

/// A `#!` file: a line that names one of the machine's files, or doesn't.
fn script(rng: &mut Rng) -> Vec<u8> {
    const NAMES: [&str; 12] = [
        "/bin/elf",
        "/bin/elf32",
        "/bin/x",
        "/bin/interp",
        "/bin/s0",
        "/bin/s1",
        "/bin/s2",
        "/bin/script",
        "/bin",
        "/d/l",
        "/nowhere",
        "bin/elf",
    ];
    let name = rng.pick(&NAMES);
    let mut s = b"#!".to_vec();
    match rng.below(12) {
        0 => {}
        1 => s.extend_from_slice(b"  \t \n"),
        2 => s.extend(std::iter::repeat_n(b'a', rng.range(200, 400) as usize)),
        3 => {
            s.extend_from_slice(name.as_bytes());
            s.push(b' ');
            s.extend(std::iter::repeat_n(b'b', rng.range(200, 6000) as usize));
        }
        4 => {
            s.extend_from_slice(b" \t");
            s.extend_from_slice(name.as_bytes());
            s.extend_from_slice(b"\t an argument  with spaces \t\n");
        }
        5 => {
            s.push(0);
            s.extend_from_slice(name.as_bytes());
            s.push(b'\n');
        }
        6 => {
            s.extend_from_slice(name.as_bytes());
            s.extend_from_slice(b"\xff\xfe\xc0 \x80\n");
        }
        7 => {
            let n = rng.below(64) as usize;
            s.extend(rng.bytes(n));
        }
        8 => {
            // A line that ends where only the first 256 bytes count.
            let pad = 254usize.saturating_sub(name.len() + rng.below(4) as usize);
            s.extend_from_slice(name.as_bytes());
            s.extend(std::iter::repeat_n(b' ', pad));
            s.extend_from_slice(b"x\n");
        }
        _ => {
            s.extend_from_slice(name.as_bytes());
            if rng.flip() {
                s.extend_from_slice(b" -x");
            }
            s.push(b'\n');
        }
    }
    if rng.chance(1, 8) {
        mutate(rng, &mut s);
    }
    s
}

/// What `elf_exec` gives its input to. The input: a byte of which machine
/// (bit 0: aarch64) and which file to run (the rest), then each of
/// [`FILES`] as its length (two bytes) and its bytes.
pub fn elf_exec_target(input: &[u8]) {
    let (&how, mut rest) = input.split_first().unwrap_or((&0, &[]));
    let arch = if how & 1 == 0 {
        Arch::X86_64
    } else {
        Arch::Aarch64
    };
    let mut files: Vec<(&str, &[u8])> = Vec::new();
    for name in FILES {
        let Some((n, more)) = rest.split_first_chunk::<2>() else {
            break;
        };
        let n = usize::from(u16::from_le_bytes(*n)).min(more.len());
        let (file, more) = more.split_at(n);
        files.push((name, file));
        rest = more;
    }
    let run = format!("/{}\0", FILES[usize::from(how >> 1) % 5]);
    // execve, then in whatever image that left: getpid, brk, a mapping to
    // put paths in, a read of /proc/self/maps, and another program.
    let (execve, getpid, brk, mmap, openat, read, exit) = match arch {
        Arch::X86_64 => (59, 39, 12, 9, 257, 0, 231),
        Arch::Aarch64 => (221, 172, 214, 222, 56, 63, 94),
    };
    const AT: u64 = 0x7000_0000;
    let at_fdcwd = -100i64 as u64;
    let ops = [
        Op::sys(0, execve, [machine::SCRATCH, 0, 0, 0, 0, 0])
            .poke(machine::SCRATCH, run.as_bytes()),
        Op::sys(0, getpid, [0; 6]),
        Op::sys(0, brk, [0; 6]),
        Op::sys(0, mmap, [AT, 0x4000, 3, 0x32, u64::MAX, 0]),
        Op::sys(0, openat, [at_fdcwd, AT, 0, 0, 0, 0]).poke(AT, b"/proc/self/maps\0"),
        Op::sys(0, read, [3, AT + 0x1000, 0x3000, 0, 0, 0]),
        Op::sys(0, openat, [at_fdcwd, AT, 0, 0, 0, 0]).poke(AT, b"/proc/self/smaps\0"),
        Op::sys(0, read, [4, AT + 0x1000, 0x3000, 0, 0, 0]),
        Op::sys(0, brk, [0x1000_0000, 0, 0, 0, 0, 0]),
        Op::sys(0, execve, [AT, 0, 0, 0, 0, 0]).poke(AT, b"/bin/elf\0"),
        Op::sys(0, getpid, [0; 6]),
        Op::sys(0, exit, [0; 6]),
    ];
    let cfg = Config {
        budget: ops.len() as u64 + 1,
        ..Config::new(arch)
    };
    let m = Machine::with_mounts(
        cfg,
        mounts_with(&cfg, &files),
        Box::new(Replay::new(&ops)),
        Arc::new(AtomicU64::new(0)),
    );
    // Until PID 1 exits or the calls are made: a task that `execve` made a
    // Darwin one answers the exit that follows them with an error, for ever.
    for _ in 0..256 {
        match m.kernel.pump_for(std::time::Duration::from_millis(2)) {
            Ok(Pumped::Busy) if m.trace().len() < ops.len() => {}
            _ => break,
        }
    }
}

fn exec_input(how: u8, files: &[Vec<u8>]) -> Vec<u8> {
    let mut input = vec![how];
    for f in files {
        let f = &f[..f.len().min(0xffff)];
        input.extend_from_slice(&(f.len() as u16).to_le_bytes());
        input.extend_from_slice(f);
    }
    input
}

#[test]
fn elf_exec() {
    let name = "elf_exec";
    fuzz_common::on_small_stack(1024, || {
        drive(name, 500, |seed| {
            let mut rng = Rng::new(seed);
            let how = rng.next() as u8;
            let arch = if how & 1 == 0 {
                Arch::X86_64
            } else {
                Arch::Aarch64
            };
            // Programs of the machine's architecture, most of the time.
            let mut kind = ElfKind {
                arch,
                ..ElfKind::any(&mut rng)
            };
            if rng.chance(1, 16) {
                kind = ElfKind::any(&mut rng);
            }
            let mut files = Vec::new();
            #[cfg(feature = "darwin")]
            let macho = rng.chance(1, 3);
            #[cfg(not(feature = "darwin"))]
            let macho = false;
            if macho {
                #[cfg(feature = "darwin")]
                files.push(darwin::program(&mut rng, arch).hostile(&mut rng));
            } else {
                files.push(elf(kind, rng.next()).hostile(&mut rng));
            }
            let of = ElfKind {
                pie: rng.chance(7, 8),
                interp: rng.chance(1, 8),
                ..kind
            };
            files.push(elf(of, rng.next()).hostile(&mut rng));
            for _ in 0..3 {
                files.push(script(&mut rng));
            }
            #[cfg(feature = "darwin")]
            files.push(darwin::linker(&mut rng, arch).hostile(&mut rng));
            let input = exec_input(how, &files);
            check_bytes(name, seed, &input, &elf_exec_target).map(|()| 1)
        });
    });
}

/// What the fuzzers make loads when nothing in it lies: or they would only
/// ever try the loader's first checks.
#[test]
fn the_programs_made_load() {
    for arch in [Arch::X86_64, Arch::Aarch64] {
        for class32 in [false, true] {
            for pie in [false, true] {
                for with in [0, 0xff, 0x1ff] {
                    let kind = ElfKind {
                        arch,
                        class32,
                        pie,
                        interp: false,
                    };
                    let exe = elf(kind, with).bytes;
                    loader::check(&exe, arch).unwrap_or_else(|e| panic!("{kind:?}: {e}"));
                    let mut mem = space(arch);
                    let img = loader::load_static(&mut mem, &exe, &spec())
                        .unwrap_or_else(|e| panic!("{kind:?} {with:#x}: {e}"));
                    loaded(&mem, &img);
                    assert_eq!(img.abi32.is_some(), class32);
                    // And with an interpreter.
                    let named = ElfKind {
                        interp: true,
                        ..kind
                    };
                    let exe = elf(named, with).bytes;
                    assert_eq!(loader::interp_path(&exe).as_deref(), Some(INTERP));
                    let of = ElfKind { pie: true, ..kind };
                    let interp = elf(of, with).bytes;
                    let mut mem = space(arch);
                    let img = loader::load_dynamic(&mut mem, &exe, &interp, &spec())
                        .unwrap_or_else(|e| panic!("{named:?} {with:#x}: {e}"));
                    loaded(&mem, &img);
                    // Through execve: the calls after it are answered.
                    for run in [0u8, 2] {
                        let script = b"#!/bin/x -x\n".to_vec();
                        let files = [exe.clone(), interp.clone(), script];
                        let how = u8::from(arch == Arch::Aarch64) | run << 1;
                        elf_exec_target(&exec_input(how, &files));
                    }
                }
            }
        }
    }
}

// ---- what the fuzzers found, in ELF files ---------------------------------------------------
//
// One test for each finding: a program made as the fuzzers make them, with
// the numbers that lie set by name.

/// A 64-bit number of program header `i` of a 64-bit ELF file: its offset
/// (8), address (16), size in the file (32) or in memory (40).
fn ph64(f: &mut Image, i: usize, field: usize, v: u64) {
    let at = 64 + i * 56 + field;
    f.write(
        Field {
            at,
            width: 8,
            big: false,
        },
        v,
    );
}

const P_OFFSET: usize = 8;
const P_VADDR: usize = 16;
const P_FILESZ: usize = 32;
const P_MEMSZ: usize = 40;

/// A PIE of x86-64 without an interpreter: its headers are two `PT_LOAD`
/// (0 and 1) and its `PT_DYNAMIC` (2).
fn pie() -> Image {
    let kind = ElfKind {
        arch: Arch::X86_64,
        class32: false,
        pie: true,
        interp: false,
    };
    elf(kind, 0)
}

/// `PT_INTERP`'s offset and size were added to find the name: a pair that
/// wraps panicked every `execve` of the file.
#[test]
fn an_interpreter_name_whose_place_wraps_is_no_name() {
    let kind = ElfKind {
        arch: Arch::X86_64,
        class32: false,
        pie: false,
        interp: true,
    };
    // Its first header is PT_INTERP.
    let mut f = elf(kind, 0);
    assert_eq!(loader::interp_path(&f.bytes).as_deref(), Some(INTERP));
    for (offset, size) in [(u64::MAX, 12), (0x3c0, u64::MAX), (u64::MAX - 5, 6)] {
        ph64(&mut f, 0, P_OFFSET, offset);
        ph64(&mut f, 0, P_FILESZ, size);
        assert_eq!(loader::interp_path(&f.bytes), None, "{offset:#x} {size:#x}");
        elf_load_target(&joined(&f.bytes, &pie().bytes));
        // Through execve: the file is its own interpreter's name's holder.
        elf_exec_target(&exec_input(0, &[f.bytes.clone(), pie().bytes]));
    }
}

/// A static PIE's relocations are read from its `PT_DYNAMIC`: one at the
/// end of the file's offsets overflowed the walk over it, and a table in a
/// segment whose end or whose place in the file wraps the lookup of where
/// the table is.
#[test]
fn a_dynamic_section_or_relocation_table_that_wraps_is_not_followed() {
    assert!(loader::load_static(&mut space(Arch::X86_64), &pie().bytes, &spec()).is_ok());
    // PT_DYNAMIC, of no bytes, at the last offsets there are.
    let mut f = pie();
    ph64(&mut f, 2, P_OFFSET, u64::MAX - 5);
    ph64(&mut f, 2, P_FILESZ, 0);
    assert!(loader::load_static(&mut space(Arch::X86_64), &f.bytes, &spec()).is_ok());
    elf_load_target(&joined(&f.bytes, &[]));
    // DT_RELA (the dynamic section's first entry, its value at 0x408) in a
    // segment that isn't mapped (no size in memory) and ends past the end
    // of the address space...
    let mut f = pie();
    ph64(&mut f, 0, P_MEMSZ, 0);
    ph64(&mut f, 0, P_VADDR, u64::MAX - 0xff);
    f.bytes[0x408..0x410].copy_from_slice(&(u64::MAX - 0x10).to_le_bytes());
    let _ = loader::load_static(&mut space(Arch::X86_64), &f.bytes, &spec());
    elf_load_target(&joined(&f.bytes, &[]));
    // ... and in one whose bytes are past the end of the file's offsets.
    let mut f = pie();
    ph64(&mut f, 0, P_MEMSZ, 0);
    ph64(&mut f, 0, P_VADDR, 0x5000);
    ph64(&mut f, 0, P_OFFSET, u64::MAX - 1);
    f.bytes[0x408..0x410].copy_from_slice(&0x5010u64.to_le_bytes());
    let e = loader::load_static(&mut space(Arch::X86_64), &f.bytes, &spec()).unwrap_err();
    assert!(e.to_string().contains("DT_RELA"), "{e}");
    elf_load_target(&joined(&f.bytes, &[]));
}

// ---- Mach-O -------------------------------------------------------------------------------

#[cfg(feature = "darwin")]
pub mod darwin {
    use super::*;
    use nixvm::darwin::cache::SlideInfo;
    use nixvm::darwin::{load, macho};

    const DYLD: &str = "/usr/lib/dyld";

    /// A thin Mach-O image for `arch`: a program (with `__PAGEZERO`, an
    /// `LC_MAIN` or a thread, a dynamic linker's name) or a dynamic linker,
    /// and the load commands nixvm steps over.
    fn thin(rng: &mut Rng, arch: Arch, linker: bool) -> Image {
        let x86 = arch == Arch::X86_64;
        let mut f = Image::of(0x1000);
        let text: u64 = if linker { 0 } else { 0x1_0000_0000 };
        let thread = linker || rng.chance(1, 4);
        let names_dyld = !linker && (!thread || rng.flip());
        let mut at = 32;
        let mut ncmds = 0;
        let mut segment = |f: &mut Image, name: &[u8], seg: [u64; 4], prot: u64| {
            f.put(at, 4, 0x19);
            f.put(at + 4, 4, 72);
            f.text(at + 8, name);
            for (i, v) in seg.into_iter().enumerate() {
                f.put(at + 24 + i * 8, 8, v);
            }
            f.put(at + 56, 4, prot);
            f.put(at + 60, 4, prot);
            f.put(at + 64, 4, 0);
            f.put(at + 68, 4, 0);
            at += 72;
            ncmds += 1;
        };
        if !linker {
            segment(&mut f, b"__PAGEZERO", [0, 0x1_0000_0000, 0, 0], 0);
        }
        // vmaddr, vmsize, fileoff, filesize
        segment(&mut f, b"__TEXT", [text, 0x4000, 0, 0x800], 5);
        segment(&mut f, b"__DATA", [text + 0x4000, 0x8000, 0x800, 0x400], 3);
        segment(
            &mut f,
            b"__LINKEDIT",
            [text + 0xc000, 0x4000, 0xc00, 0x400],
            1,
        );
        if thread {
            // The thread's registers, the pc among them.
            let (flavor, words, pc) = if x86 { (4, 21, 16) } else { (6, 34, 32) };
            f.put(at, 4, 5);
            f.put(at + 4, 4, 16 + words * 8);
            f.put(at + 8, 4, flavor);
            f.put(at + 12, 4, words * 2);
            f.put(at + 16 + pc as usize * 8, 8, text + 0x400);
            at += 16 + words as usize * 8;
        } else {
            f.put(at, 4, 0x8000_0028);
            f.put(at + 4, 4, 24);
            f.put(at + 8, 8, 0x400);
            f.put(at + 16, 8, 0);
            at += 24;
        }
        ncmds += 1;
        if names_dyld {
            f.put(at, 4, 0xe);
            f.put(at + 4, 4, 32);
            f.put(at + 8, 4, 12);
            f.text(at + 12, DYLD.as_bytes());
            at += 32;
            ncmds += 1;
        }
        // LC_UUID, LC_CODE_SIGNATURE, LC_DYLD_CHAINED_FIXUPS: into __LINKEDIT.
        f.put(at, 4, 0x1b);
        f.put(at + 4, 4, 24);
        at += 24;
        for cmd in [0x1d, 0x8000_0034] {
            f.put(at, 4, cmd);
            f.put(at + 4, 4, 16);
            f.put(at + 8, 4, 0xc00);
            f.put(at + 12, 4, 0x200);
            at += 16;
        }
        ncmds += 3;
        f.put(0, 4, 0xfeed_facf);
        f.put(4, 4, if x86 { 0x0100_0007 } else { 0x0100_000c });
        let sub = if x86 {
            3
        } else {
            rng.pick(&[0, 0, 1, 2, 0x8000_0002])
        };
        f.put(8, 4, sub);
        f.put(12, 4, if linker { 7 } else { 2 });
        f.put(16, 4, ncmds);
        f.put(20, 4, at as u64 - 32);
        f.put(24, 4, 0x20_0085);
        f.put(28, 4, 0);
        // A super blob's and a chained fixups header's first words.
        f.put_be(0xc00, 4, 0xfade_0cc0);
        f.put_be(0xc04, 4, 0x200);
        f.put_be(0xc08, 4, 1);
        f
    }

    /// Thin images as the slices of one fat file.
    fn fat(rng: &mut Rng, thin: &[Image]) -> Image {
        let wide = rng.chance(1, 4);
        let entry = if wide { 32 } else { 20 };
        let mut f = Image::default();
        f.put_be(0, 4, if wide { 0xcafe_babf } else { 0xcafe_babe });
        f.put_be(4, 4, thin.len() as u64);
        let mut at = (8 + thin.len() * entry).next_multiple_of(16);
        for (i, t) in thin.iter().enumerate() {
            let e = 8 + i * entry;
            // Its cputype and cpusubtype.
            for (i, at) in [4, 8].into_iter().enumerate() {
                let v = u32::from_le_bytes(t.bytes[at..at + 4].try_into().unwrap());
                f.put_be(e + i * 4, 4, u64::from(v));
            }
            let w = if wide { 8 } else { 4 };
            f.put_be(e + 8, w, at as u64);
            f.put_be(e + 8 + w, w, t.bytes.len() as u64);
            f.put_be(e + 8 + 2 * w, 4, 4);
            f.text(at, &t.bytes);
            f.fields.extend(t.fields.iter().map(|x| Field {
                at: x.at + at,
                ..*x
            }));
            at = (at + t.bytes.len()).next_multiple_of(16);
        }
        f
    }

    fn thin_or_fat(rng: &mut Rng, arch: Arch, linker: bool) -> Image {
        if rng.chance(2, 3) {
            return thin(rng, arch, linker);
        }
        let mut all = vec![thin(rng, arch, linker)];
        for _ in 0..rng.below(3) {
            let other = if rng.flip() {
                Arch::X86_64
            } else {
                Arch::Aarch64
            };
            let l = if rng.chance(1, 8) { !linker } else { linker };
            all.push(thin(rng, other, l));
        }
        // The one the machine runs is not always the first.
        let n = all.len();
        all.swap(0, rng.below(n as u64) as usize);
        fat(rng, &all)
    }

    /// A program of `arch`.
    pub(super) fn program(rng: &mut Rng, arch: Arch) -> Image {
        thin_or_fat(rng, arch, false)
    }

    /// A dynamic linker of `arch`.
    pub(super) fn linker(rng: &mut Rng, arch: Arch) -> Image {
        thin_or_fat(rng, arch, true)
    }

    fn space(arch: Arch) -> GuestMemory {
        let mut mem = GuestMemory::new_split(0x1_0000, 1 << 40, machine::PHYS);
        mem.set_guest_arch(arch).expect("the guest's arch");
        mem
    }

    /// What `macho_load` gives its input to: a program and its dynamic
    /// linker.
    pub fn macho_load_target(input: &[u8]) {
        let (exe, dyld) = two(input);
        for file in [exe, dyld] {
            let _ = macho::is_macho(file);
            let _ = load::arch_of(file);
            for want in [None, Some(Arch::X86_64), Some(Arch::Aarch64)] {
                let _ = load::arch_for(file, want);
            }
            if let Ok(all) = macho::slices(file) {
                assert!(all.len() <= 32, "{} slices", all.len());
                for s in all {
                    let _ = s.cpu();
                    if let Ok(m) = macho::MachO::parse(s.data) {
                        let _ = (m.span(), m.header_vmaddr(), m.is_pie());
                        assert!(m.mapped_segments().count() <= s.data.len() / 72);
                    }
                }
            }
        }
        for (arch, pauth) in [
            (Arch::Aarch64, false),
            (Arch::Aarch64, true),
            (Arch::X86_64, false),
        ] {
            let accept = load::accepted(arch, pauth);
            // (No slice for this CPU is all a load would say.)
            if macho::select(exe, accept).is_err() {
                continue;
            }
            for dyld in [Some(dyld), None] {
                let mut mem = space(arch);
                if let Ok(l) = load::load(&mut mem, exe, dyld, accept, "/bin/x", &spec(), 2) {
                    let img = &l.image;
                    assert!(
                        img.stack_bottom <= img.stack_pointer && img.stack_pointer <= img.stack_top,
                        "the stack pointer {:#x} is outside the stack",
                        img.stack_pointer
                    );
                    assert_eq!(l.cpu.arch(), arch);
                }
            }
        }
    }

    #[test]
    fn macho_load() {
        let name = "macho_load";
        fuzz_common::on_small_stack(1024, || {
            drive(name, 2000, |seed| {
                let mut rng = Rng::new(seed);
                let arch = if rng.flip() {
                    Arch::X86_64
                } else {
                    Arch::Aarch64
                };
                let exe = program(&mut rng, arch).hostile(&mut rng);
                let dyld = linker(&mut rng, arch).hostile(&mut rng);
                let input = joined(&exe, &dyld);
                check_bytes(name, seed, &input, &macho_load_target).map(|()| 1)
            });
        });
    }

    #[test]
    fn the_mach_o_programs_made_load() {
        let mut rng = Rng::new(1);
        for arch in [Arch::X86_64, Arch::Aarch64] {
            for _ in 0..32 {
                let exe = thin(&mut rng, arch, false).bytes;
                let dyld = thin(&mut rng, arch, true).bytes;
                assert!(macho::is_macho(&exe));
                let accept = load::accepted(arch, true);
                let mut mem = space(arch);
                let l = load::load(&mut mem, &exe, Some(&dyld), accept, "/bin/x", &spec(), 2)
                    .unwrap_or_else(|e| panic!("{arch:?}: {e}"));
                assert_eq!(l.cpu.arch(), arch);
                let all = [
                    thin(&mut rng, Arch::X86_64, false),
                    thin(&mut rng, Arch::Aarch64, false),
                ];
                let both = fat(&mut rng, &all).bytes;
                assert_eq!(macho::slices(&both).map(|s| s.len()), Ok(2));
                let mut mem = space(arch);
                load::load(&mut mem, &both, Some(&dyld), accept, "/bin/x", &spec(), 2)
                    .unwrap_or_else(|e| panic!("fat, {arch:?}: {e}"));
                // And through execve.
                let files = [exe, Vec::new(), Vec::new(), Vec::new(), Vec::new(), dyld];
                elf_exec_target(&exec_input(u8::from(arch == Arch::Aarch64), &files));
            }
        }
    }

    /// Slide info: a version 2, 3 or 5 header and its page starts.
    fn slide(rng: &mut Rng) -> Image {
        let mut f = Image::of(64);
        let pages = rng.range(1, 6);
        let page_size = if rng.flip() { 0x1000 } else { 0x4000 };
        let start = |rng: &mut Rng| match rng.below(4) {
            0 => 0xffff,
            1 => rng.below(0x10000),
            _ => rng.below(page_size / 8) * 8,
        };
        let version = rng.pick(&[2, 3, 5]);
        f.put(0, 4, version);
        f.put(4, 4, page_size);
        if version == 2 {
            f.put(8, 4, 40);
            f.put(12, 4, pages);
            f.put(16, 4, 40 + pages * 2);
            f.put(20, 4, 4);
            f.put(24, 8, 0x00ff_ff00_0000_0000);
            f.put(32, 8, 0x1_8000_0000);
            for i in 0..pages + 4 {
                let v = match rng.below(4) {
                    0 => 0x4000,
                    1 => 0x8000 | rng.below(4),
                    2 => rng.below(0x10000),
                    _ => rng.below(page_size / 4),
                };
                f.put(40 + i as usize * 2, 2, v);
            }
        } else {
            f.put(8, 4, pages);
            f.put(12, 4, 0);
            f.put(16, 8, 0x1_8000_0000);
            for i in 0..pages {
                let v = start(rng);
                f.put(24 + i as usize * 2, 2, v);
            }
        }
        f
    }

    /// What `slide_info` gives its input to: slide info (its length in two
    /// bytes first), then what the pages hold.
    pub fn slide_info_target(input: &[u8]) {
        let (info, fill) = two(input);
        let Ok(info) = SlideInfo::parse(info) else {
            return;
        };
        let size = info.page_size() as usize;
        assert!(matches!(size, 0x1000 | 0x4000));
        let _ = info.authenticates();
        let (&how, fill) = fill.split_first().unwrap_or((&0, &[]));
        let slide = match how & 3 {
            0 => 0,
            1 => 0x4000,
            2 => 0x7fff_ffff_c000,
            _ => u64::MAX - 0xfff,
        };
        let addr = if how & 4 == 0 {
            0x1_8000_0000
        } else {
            u64::MAX - 0x3fff
        };
        for index in 0..=info.pages().min(8) {
            let mut page: Vec<u8> = (0..size)
                .map(|i| {
                    fill.get((i + index * 7) % fill.len().max(1))
                        .copied()
                        .unwrap_or(0)
                })
                .collect();
            let mut auth = Vec::new();
            let _ = info.slide_page(index, &mut page, addr, slide, &mut auth);
            assert!(auth.len() <= size / 8, "{} pointers in a page", auth.len());
            assert!(auth.iter().all(|a| a.offset + 8 <= size));
        }
    }

    #[test]
    fn slide_info() {
        let name = "slide_info";
        fuzz_common::on_small_stack(1024, || {
            drive(name, 6000, |seed| {
                let mut rng = Rng::new(seed);
                let info = slide(&mut rng).hostile(&mut rng);
                // Pages of chained pointers: mostly zeros, links of every
                // length, the bits that make one authenticated.
                let mut fill = vec![rng.next() as u8];
                for _ in 0..rng.range(1, 64) {
                    let v = match rng.below(6) {
                        0 => 0,
                        1 => rng.below(0x800) << 51,
                        2 => rng.below(0x800) << 52 | 1 << 63,
                        3 => rng.below(0x100) << 40 | rng.below(1 << 32),
                        4 => rng.interesting(),
                        _ => rng.next(),
                    };
                    fill.extend_from_slice(&v.to_le_bytes());
                }
                let input = joined(&info, &fill);
                check_bytes(name, seed, &input, &slide_info_target).map(|()| 1)
            });
        });
    }

    // ---- what the fuzzers found, in Mach-O files and slide info ----------------------

    /// A 64-bit number of segment `i` of a thin image: its address (24),
    /// its size (32), its offset in the file (40), its size there (48).
    fn seg(f: &mut Image, i: usize, field: usize, v: u64) {
        let at = 32 + i * 72 + field;
        f.write(
            Field {
                at,
                width: 8,
                big: false,
            },
            v,
        );
    }

    const VMADDR: usize = 24;
    const VMSIZE: usize = 32;
    const FILEOFF: usize = 40;
    const FILESIZE: usize = 48;

    /// A program (its segments: `__PAGEZERO`, `__TEXT`, `__DATA`,
    /// `__LINKEDIT`) and a dynamic linker (`__TEXT`, `__DATA`,
    /// `__LINKEDIT`) of `arch`, as the `n`th the fuzzers make.
    fn pair(arch: Arch, n: u64) -> (Image, Image) {
        let mut rng = Rng::new(n);
        (thin(&mut rng, arch, false), thin(&mut rng, arch, true))
    }

    fn load_of(arch: Arch, exe: &Image, dyld: &Image) -> Result<load::Loaded, load::LoadError> {
        macho_load_target(&joined(&exe.bytes, &dyld.bytes));
        let accept = load::accepted(arch, true);
        let dyld = Some(&dyld.bytes[..]);
        load::load(
            &mut space(arch),
            &exe.bytes,
            dyld,
            accept,
            "/bin/x",
            &spec(),
            2,
        )
    }

    /// A segment's offset and size in the file were added, and its size in
    /// memory rounded up to a page: numbers that wrap panicked the load.
    #[test]
    fn a_segment_whose_file_range_or_size_wraps_is_refused() {
        for arch in [Arch::X86_64, Arch::Aarch64] {
            for n in 0..4 {
                let (mut exe, dyld) = pair(arch, n);
                assert!(load_of(arch, &exe, &dyld).is_ok());
                // __DATA's bytes: one, at the last offset there is.
                seg(&mut exe, 2, FILEOFF, u64::MAX);
                seg(&mut exe, 2, FILESIZE, 1);
                assert!(load_of(arch, &exe, &dyld).is_err());
                // __LINKEDIT: nearly all of the address space, from 0.
                let (mut exe, dyld) = pair(arch, n);
                seg(&mut exe, 3, VMADDR, 0);
                seg(&mut exe, 3, VMSIZE, u64::MAX - 0x10);
                let e = load_of(arch, &exe, &dyld).map(|_| ()).unwrap_err();
                assert!(e.to_string().contains("a segment's size wraps"), "{e}");
            }
        }
    }

    /// The dynamic linker goes above the program, and the break above
    /// both: a segment of no size at the end of the address space (which
    /// maps nothing, so nothing refused it) made the page after it, and
    /// the linker's extent, overflow.
    #[test]
    fn a_segment_at_the_end_of_the_address_space_is_refused() {
        for arch in [Arch::X86_64, Arch::Aarch64] {
            for n in 0..8 {
                // The program's __LINKEDIT.
                let (mut exe, dyld) = pair(arch, n);
                seg(&mut exe, 3, VMADDR, u64::MAX - 0x100);
                seg(&mut exe, 3, VMSIZE, 0);
                seg(&mut exe, 3, FILESIZE, 0);
                assert!(load_of(arch, &exe, &dyld).is_err());
                // The linker's.
                let (exe, mut dyld) = pair(arch, n);
                seg(&mut dyld, 2, VMADDR, u64::MAX - 0x100);
                seg(&mut dyld, 2, VMSIZE, 0);
                seg(&mut dyld, 2, FILESIZE, 0);
                let _ = load_of(arch, &exe, &dyld);
            }
        }
    }
    /// Version 3 or 5 slide info of one page of `size` bytes whose chain
    /// starts at its first word.
    fn chained(version: u32, size: u32, value_add: u64) -> SlideInfo {
        let mut b = Vec::new();
        for v in [version, size, 1, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&value_add.to_le_bytes());
        b.extend_from_slice(&[0, 0]);
        SlideInfo::parse(&b).expect("slide info")
    }

    /// A page whose first word is `pointer`, rebased: that word after.
    fn rebased(info: &SlideInfo, pointer: u64, slide: u64) -> u64 {
        let mut page = vec![0u8; info.page_size() as usize];
        page[..8].copy_from_slice(&pointer.to_le_bytes());
        let mut auth = Vec::new();
        info.slide_page(0, &mut page, u64::MAX - 0xfff, slide, &mut auth)
            .expect("a chain of one");
        u64::from_le_bytes(page[..8].try_into().unwrap())
    }

    /// A rebased pointer is what the page holds plus what the cache's slide
    /// info and the slide add: sums that pass the end of the address space
    /// wrap, as they do for dyld, where they panicked.
    #[test]
    fn slide_info_rebases_pointers_that_wrap() {
        // Version 5, a plain pointer: its target, `value_add`, the slide,
        // and its high byte.
        let v5 = chained(5, 0x4000, u64::MAX);
        assert_eq!(rebased(&v5, 1, 0), 0);
        assert_eq!(rebased(&v5, 1, 0x4000), 0x4000);
        let v5 = chained(5, 0x1000, 0xff00_0000_0000_0000);
        assert_eq!(rebased(&v5, 0xff << 34 | 1, 0), 0xfe00_0000_0000_0001);
        // Version 3: an authenticated pointer (bit 63), then a plain one.
        let v3 = chained(3, 0x1000, u64::MAX);
        assert_eq!(rebased(&v3, 1 << 63 | 5, 0), 4);
        let v3 = chained(3, 0x1000, 0);
        assert_eq!(rebased(&v3, 0x2000, u64::MAX - 0xfff), 0x1000);
        // Version 2: a link as long as the mask lets it be is one that
        // leaves the page.
        let mut b = Vec::new();
        for v in [2u32, 0x1000, 40, 1, 42, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        b.extend_from_slice(&[0; 8]);
        b.extend_from_slice(&[0, 0]);
        let v2 = SlideInfo::parse(&b).expect("slide info");
        let mut page = vec![0xffu8; 0x1000];
        assert!(v2.slide_page(0, &mut page, 0, 0, &mut Vec::new()).is_err());
        slide_info_target(&joined(&b, &[0, 0xff]));
    }

    /// A fat file's header names each slice's CPU, and so does the slice:
    /// one picked by the first was loaded as the second, an x86-64 program
    /// on an arm64 machine.
    #[test]
    fn a_fat_slice_of_another_cpu_than_its_header_names_is_refused() {
        for n in 0..8 {
            let mut rng = Rng::new(n);
            let all = [
                thin(&mut rng, Arch::X86_64, false),
                thin(&mut rng, Arch::Aarch64, false),
            ];
            let mut both = fat(&mut rng, &all).bytes;
            let dyld = [
                thin(&mut rng, Arch::X86_64, true),
                thin(&mut rng, Arch::Aarch64, true),
            ];
            let dyld = fat(&mut rng, &dyld).bytes;
            let load = |file: &[u8], arch: Arch| {
                macho_load_target(&joined(file, &dyld));
                let accept = load::accepted(arch, true);
                load::load(
                    &mut space(arch),
                    file,
                    Some(&dyld),
                    accept,
                    "/bin/x",
                    &spec(),
                    2,
                )
            };
            for arch in [Arch::X86_64, Arch::Aarch64] {
                assert_eq!(load(&both, arch).map(|l| l.cpu.arch()).ok(), Some(arch));
            }
            // The two entries' cputype and cpusubtype, each other's.
            let entry = if both[3] == 0xbf { 32 } else { 20 };
            for i in 8..16 {
                both.swap(i, i + entry);
            }
            for arch in [Arch::X86_64, Arch::Aarch64] {
                let e = load(&both, arch).map(|_| ()).unwrap_err();
                assert!(e.to_string().contains("another CPU"), "{e}");
            }
        }
    }
}
