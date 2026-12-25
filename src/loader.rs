//! Turning an ELF file into a ready-to-run guest process image.
//!
//! Responsibilities:
//! * parse ELF64 headers and program headers (hand-rolled, no external dep),
//! * map `PT_LOAD` segments into [`GuestMemory`] with correct protections,
//! * build the initial stack: `argc`, `argv`, `envp`, and the auxiliary vector
//!   (`AT_PHDR`, `AT_ENTRY`, `AT_RANDOM`, `AT_EXECFN`, …),
//! * report the entry PC, initial SP, and program break.
//!
//! Static executables work now, including statically-linked position-independent
//! executables (`ET_DYN`, the default `musl-gcc -static-pie` output): the loader
//! picks a load bias, maps segments at `p_vaddr + bias`, and applies the
//! `R_*_RELATIVE` relocations a static PIE carries in its `.rela.dyn`. The
//! dynamic linker (`PT_INTERP` → `ld-musl`) and a vDSO arrive in ROADMAP Phase 5.

use crate::abi::Abi32;
use crate::vcpu::mem::{PAGE_SIZE, Prot};
use crate::vcpu::{CpuFeatures, GuestMemory, MemError};

// ---- ELF constants -------------------------------------------------------

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS32: u8 = 1;
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
/// `EM_386`: an i386 program, which an x86-64 kernel runs in compatibility
/// mode (`CONFIG_IA32_EMULATION`).
const EM_386: u16 = 3;
/// `EM_ARM`: a 32-bit ARM program, which an aarch64 kernel runs as an
/// AArch32 task (`CONFIG_COMPAT`).
const EM_ARM: u16 = 40;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
/// `EF_ARM_EABI_MASK`: an ARM image's EABI version in `e_flags`, 0 for the
/// old ABI, which arm64 refuses (`compat_elf_check_arch`).
const EF_ARM_EABI_MASK: u32 = 0xff00_0000;

/// `e_type` for executables that require no relocation (fixed load address).
const ET_EXEC: u16 = 2;
/// `e_type` shared by shared objects and position-independent executables.
/// For a *static* PIE (no `PT_INTERP`), this is what modern musl toolchains
/// emit by default; the loader gives it a load bias and applies its
/// `R_*_RELATIVE` relocations itself, in place of a dynamic linker.
const ET_DYN: u16 = 3;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
/// Program header naming the dynamic linker (`ld-musl`) for a dynamic executable.
const PT_INTERP: u32 = 3;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const EHDR_LEN: usize = 64;
const PHDR_LEN: usize = 56;
/// `Elf32_Phdr`'s size.
const PHDR32_LEN: usize = 32;
/// Size of one `Elf64_Dyn` entry: `{ d_tag: u64, d_val/d_ptr: u64 }`.
const DYN_LEN: usize = 16;
/// Size of one `Elf64_Rela` entry: `{ r_offset, r_info, r_addend }`, all `u64`.
const RELA_LEN: usize = 24;
/// Size of one `Elf64_Rel` entry: `{ r_offset, r_info }`.
const REL_LEN: usize = 16;

// `PT_DYNAMIC` tags the loader cares about (ELF64 `Elf64_Dyn.d_tag`).
const DT_NULL: u64 = 0;
const DT_REL: u64 = 17;
const DT_RELSZ: u64 = 18;
const DT_RELENT: u64 = 19;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_RELAENT: u64 = 9;
/// Count of `R_*_RELATIVE` entries at the front of `.rela.dyn`. A pure hint
/// (the loader classifies every entry by its own `r_type` instead), but
/// still recognised here so the table walk doesn't misparse it as unknown.
const DT_RELACOUNT: u64 = 0x6fff_fff9;

// Relocation types a static PIE can legally contain: `RELATIVE` (base +
// addend, always resolvable by the loader) and `IRELATIVE` (an ifunc
// resolver the loader would have to *execute* to resolve, which a
// host-side loader can't do before the guest's first instruction runs).
const R_X86_64_RELATIVE: u32 = 8;
const R_X86_64_IRELATIVE: u32 = 37;
const R_AARCH64_RELATIVE: u32 = 1027;
const R_AARCH64_IRELATIVE: u32 = 1032;

// Auxiliary-vector tags.
const AT_NULL: u64 = 0;
const AT_PHDR: u64 = 3;
const AT_PHENT: u64 = 4;
const AT_PHNUM: u64 = 5;
const AT_PAGESZ: u64 = 6;
const AT_BASE: u64 = 7;
const AT_FLAGS: u64 = 8;
const AT_ENTRY: u64 = 9;
const AT_UID: u64 = 11;
const AT_EUID: u64 = 12;
const AT_GID: u64 = 13;
const AT_EGID: u64 = 14;
const AT_PLATFORM: u64 = 15;
const AT_HWCAP: u64 = 16;
const AT_CLKTCK: u64 = 17;
const AT_SECURE: u64 = 23;
const AT_RANDOM: u64 = 25;
const AT_HWCAP2: u64 = 26;
const AT_EXECFN: u64 = 31;
// Deliberately never emitted: this loader never maps a vDSO, and a bogus
// AT_SYSINFO_EHDR pointer would make libc's vDSO-symbol lookup at startup
// dereference memory that isn't a valid ELF header.

/// x86-64 `HWCAP` bits: exactly the CPUID leaf-1 `EDX` feature word the
/// portable CPU reports, which is what the Linux
/// kernel exposes via `AT_HWCAP` on that arch (`arch/x86/include/asm/elf.h`).
const HWCAP_X86_64: u64 = (1 << 0)   // FPU
    | (1 << 3)   // PSE
    | (1 << 4)   // TSC
    | (1 << 5)   // MSR
    | (1 << 6)   // PAE
    | (1 << 8)   // CX8
    | (1 << 13)  // PGE
    | (1 << 15)  // CMOV
    | (1 << 19)  // CLFSH
    | (1 << 23)  // MMX
    | (1 << 24)  // FXSR
    | (1 << 25)  // SSE
    | (1 << 26); // SSE2

/// x86-64 reports no `HWCAP2` features.
const HWCAP2_NONE: u64 = 0;

/// The 32-bit ARM `HWCAP` bits (`arch/arm/include/uapi/asm/hwcap.h`) an
/// AArch32 task gets from arm64 (`compat_elf_hwcap`,
/// `arch/arm64/kernel/cpufeature.c`): `COMPAT_ELF_HWCAP_DEFAULT` (`HALF`,
/// `THUMB`, `FAST_MULT`, `EDSP`, `TLS`, `IDIVA`, `IDIVT`) but its `LPAE`,
/// the FP and SIMD ones every ARMv8 CPU has (`VFP`, `NEON`, `VFPv3`,
/// `VFPv4`), and `EVTSTRM` (the timer event stream: a `wfe` returns). Not
/// `SWP` (ARMv8 has no `swp`; arm64 never sets it), and not the
/// half-precision and dot-product ones rsemu's A-profile core (a
/// Cortex-A53, `vcpu::rsemu`) doesn't implement.
///
/// Not `LPAE` either, which arm64 sets for every CPU because every ARMv8
/// one has it: rsemu's core doesn't (its `ID_MMFR0` says VMSAv7 with 32-bit
/// descriptors), and what the bit promises a program is what LPAE brings
/// with it, an `ldrd` or `strd` that is one access (`arch/arm/kernel/
/// setup.c`: "LPAE implies atomic ldrd/strd instructions"). The core's are
/// two word accesses, which a process on another virtual CPU sharing the
/// memory can come between. A program not told of it uses `ldrexd` and
/// `strexd`, which the core has.
const HWCAP_ARM32: u64 = (1 << 1) // HALF
    | (1 << 2)   // THUMB
    | (1 << 4)   // FAST_MULT
    | (1 << 6)   // VFP
    | (1 << 7)   // EDSP
    | (1 << 12)  // NEON
    | (1 << 13)  // VFPv3
    | (1 << 15)  // TLS
    | (1 << 16)  // VFPv4
    | (1 << 17)  // IDIVA
    | (1 << 18)  // IDIVT
    | (1 << 21); // EVTSTRM

/// The 32-bit ARM `HWCAP2` features: the Cryptographic Extension and the
/// CRC32 instructions, which rsemu's A-profile core runs as the Cortex-A53
/// arm64 shows a 32-bit task as (`ID_ISAR5`). Not `SB` or `SSBS`.
const HWCAP2_ARM32: u64 = (1 << 0) // AES
    | (1 << 1) // PMULL
    | (1 << 2) // SHA1
    | (1 << 3) // SHA2
    | (1 << 4); // CRC32

/// The initial thread's stack *reservation* (its growth limit), clamped so a
/// small test address space still leaves room for the image. Deliberately
/// larger than the reported `RLIMIT_STACK` (8 MiB): a runtime that reserves a
/// full `RLIMIT_STACK` frame anchored a little below the stack top (JSC does)
/// needs that much room *below* the current SP, so the growable region must
/// exceed `RLIMIT_STACK` by more than the startup usage. Only
/// [`INITIAL_STACK_MAP`] is mapped up front; the rest grows down on demand.
fn stack_size(mem_size: u64) -> u64 {
    const RESERVATION: u64 = 8 * 1024 * 1024;
    const FLOOR: u64 = 256 * 1024;
    RESERVATION.min(mem_size / 8).max(FLOOR)
}

/// How much of the initial stack is mapped up front; the rest grows down on
/// demand (Linux's `VM_GROWSDOWN`). Big enough for the loader's argv/envp/auxv
/// block and the first frames, small enough that a runtime probing for its own
/// stack size measures roughly a freshly-started stack, not the whole
/// reservation (which made JSC size structures to 8 MiB and overflow).
const INITIAL_STACK_MAP: u64 = 256 * 1024;

// ---- public API ----------------------------------------------------------

/// The lowest address a program is loaded at: Linux's default
/// `vm.mmap_min_addr`, below which the address space (which starts at 0) is
/// left to programs that ask for it.
pub const LOAD_FLOOR: u64 = 0x1_0000;

/// The top of an i386 process's address space and its stack
/// (`IA32_PAGE_OFFSET`, `STACK_TOP` for a compat task): just under 4 GiB.
pub const IA32_STACK_TOP: u64 = 0xFFFF_E000;

/// The top of a 32-bit ARM process's stack (`STACK_TOP` for an AArch32 task
/// on arm64): `AARCH32_VECTORS_BASE`, the `[vectors]` page
/// ([`crate::vcpu::kuser32`]) above it.
pub const ARM_STACK_TOP: u64 = crate::vcpu::kuser32::VECTORS_BASE;

/// The end of a 32-bit ARM process's address space (`TASK_SIZE_32` on arm64
/// with 4 KiB pages): 4 GiB less a page. The vectors page is below it.
pub const ARM_TASK_SIZE: u64 = 0x1_0000_0000 - PAGE_SIZE;

/// Where a 32-bit program's PIE goes (`ELF_ET_DYN_BASE` for an i386 compat
/// task, `COMPAT_ELF_ET_DYN_BASE` for an ARM one): 4 MiB.
pub const COMPAT_ET_DYN_BASE: u64 = 0x40_0000;

/// The top of a 32-bit process's stack: [`IA32_STACK_TOP`] or
/// [`ARM_STACK_TOP`].
#[must_use]
pub const fn compat_stack_top(abi: Abi32) -> u64 {
    match abi {
        Abi32::I386 => IA32_STACK_TOP,
        Abi32::Arm => ARM_STACK_TOP,
    }
}

/// Where the stack of the program `ehdr` describes starts: the top of the
/// address space, or under 4 GiB for a 32-bit one.
fn stack_top(mem: &GuestMemory, ehdr: &Ehdr) -> u64 {
    let top = mem.base() + mem.size();
    match ehdr.abi32 {
        Some(abi) => top.min(compat_stack_top(abi)),
        None => top,
    }
}

/// Where to start executing and how the stack was laid out.
#[derive(Debug, Clone)]
pub struct LoadedImage {
    /// Entry PC (the interpreter's entry for dynamic executables).
    pub entry: u64,
    /// Initial stack pointer, pointing at `argc`.
    pub stack_pointer: u64,
    /// Program break (end of the highest `PT_LOAD`), where `brk` starts.
    pub program_break: u64,
    /// Lowest address of the initial stack region (top of the address space
    /// minus the reserved stack). The mmap arena lives below this.
    pub stack_bottom: u64,
    /// The top of the stack (and of the address space the program uses).
    pub stack_top: u64,
    /// An i386 program: it starts in compatibility mode (`__USER32_CS`), and
    /// its system calls are the i386 ones. (False for an ARM one, which has
    /// [`LoadedImage::abi32`].)
    pub compat32: bool,
    /// A 32-bit program, and which ABI: i386 (with `compat32`) or ARM (an
    /// AArch32 task: its system calls are [`crate::abi::arch::arm`]'s, its
    /// stack tops out at [`ARM_STACK_TOP`] under the `[vectors]` page the
    /// kernel maps, and it starts in ARM or Thumb state as bit 0 of `entry`
    /// says, `compat_start_thread`). `None` for a 64-bit program.
    pub abi32: Option<Abi32>,
}

/// What the guest should be started with. Arguments and environment strings
/// are raw bytes, as on Linux: they need not be UTF-8.
#[derive(Debug, Clone)]
pub struct ProcessSpec {
    pub argv: Vec<Vec<u8>>,
    pub envp: Vec<Vec<u8>>,
}

impl ProcessSpec {
    /// A spec from any string-like arguments and environment.
    pub fn new<A, E>(argv: A, envp: E) -> Self
    where
        A: IntoIterator,
        A::Item: Into<Vec<u8>>,
        E: IntoIterator,
        E::Item: Into<Vec<u8>>,
    {
        Self {
            argv: argv.into_iter().map(Into::into).collect(),
            envp: envp.into_iter().map(Into::into).collect(),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum LoadError {
    NotElf,
    UnsupportedArch,
    Truncated,
    Malformed(&'static str),
    Mem(MemError),
    Unimplemented(&'static str),
}

impl core::fmt::Display for LoadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotElf => write!(f, "not an ELF64 file"),
            Self::UnsupportedArch => write!(f, "unsupported ELF machine type"),
            Self::Truncated => write!(f, "ELF file is truncated"),
            Self::Malformed(m) => write!(f, "malformed ELF: {m}"),
            Self::Mem(e) => write!(f, "guest memory error: {e:?}"),
            Self::Unimplemented(w) => write!(f, "loader: {w} not implemented"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<MemError> for LoadError {
    fn from(e: MemError) -> Self {
        Self::Mem(e)
    }
}

/// Load a statically-linked ELF64 executable into `mem`.
///
/// Handles both fixed-address executables (`ET_EXEC`) and static
/// position-independent executables (`ET_DYN` with no `PT_INTERP`, i.e. a
/// static PIE): the latter get a nonzero load bias applied to every segment,
/// the entry point and the phdr address, followed by the `R_*_RELATIVE`
/// fixups recorded in `PT_DYNAMIC`.
///
/// Uses rsemu's guest features. [`load_static_for_cpu`] names another.
pub fn load_static(
    mem: &mut GuestMemory,
    elf: &[u8],
    spec: &ProcessSpec,
) -> Result<LoadedImage, LoadError> {
    load_static_for_cpu(mem, elf, spec, &crate::vcpu::rsemu::loader_features())
}

/// [`load_static`] for a program told it runs on `cpu` (its `AT_HWCAP`/
/// `AT_HWCAP2`, for an aarch64 program: the backend's
/// [`Backend::cpu_features`](crate::vcpu::Backend::cpu_features)).
pub fn load_static_for_cpu(
    mem: &mut GuestMemory,
    elf: &[u8],
    spec: &ProcessSpec,
    cpu: &CpuFeatures,
) -> Result<LoadedImage, LoadError> {
    let ehdr = Ehdr::parse(elf)?;

    // A static PIE has no preferred load address (its PT_LOAD `p_vaddr`s are
    // normally already 0-based), so any page-aligned bias works as long as
    // every reference to a link-time address gets the same bias added and the
    // result stays inside the guest region. `GuestMemory` is one flat,
    // bounds-checked `[base, base + size)` window rather than a full 64-bit
    // address space, so we anchor the bias at the region's own base: that is
    // guaranteed page-aligned (`GuestMemory::new` asserts it) and keeps
    // biased addresses in the same place an `ET_EXEC` image with `p_vaddr`
    // starting at 0 would land, regardless of how large the caller's region
    // is. `ET_EXEC` images keep their existing, unbiased behavior.
    //
    // Linux treats an `ET_DYN` with no `PT_INTERP` as a *loader* (ld.so run
    // directly, or Wine's preloader) and maps it away from where programs go
    // (in the mmap region rather than at `ELF_ET_DYN_BASE`), so the program it
    // then loads, and the low fixed ranges it may reserve, don't land on it.
    // Wine's preloader reserves `0x10000..0x68000000` with `MAP_FIXED` first
    // thing: loaded at the region base it unmapped its own code. So a loader
    // goes halfway up the address space, when it fits there.
    let bias: u64 = if ehdr.e_type == ET_DYN {
        loader_bias(mem, elf, &ehdr)?
    } else {
        0
    };

    let mapped = map_image(mem, elf, &ehdr, bias)?;

    // A 32-bit (i386, ARM) static PIE relocates itself, as Linux expects of
    // every program.
    if ehdr.e_type == ET_DYN && !ehdr.class32 {
        apply_relative_relocations(mem, elf, &mapped.phdrs, bias, ehdr.machine)?;
    }

    let entry = ehdr
        .entry
        .checked_add(bias)
        .ok_or(LoadError::Malformed("entry + bias overflow"))?;

    // No separate interpreter: AT_BASE is 0.
    let stack_pointer = build_stack(mem, spec, cpu, &ehdr, entry, mapped.phdr_vaddr, 0)?;

    let top = stack_top(mem, &ehdr);
    Ok(LoadedImage {
        entry,
        stack_pointer,
        program_break: mapped.program_break,
        stack_bottom: top - stack_size(mem.size()),
        stack_top: top,
        compat32: ehdr.abi32 == Some(Abi32::I386),
        abi32: ehdr.abi32,
    })
}

/// Where a static PIE (a loader, to Linux) is mapped: halfway between the
/// region base and the stack reservation, aligned to its segments' largest
/// `p_align`, or at the region base when the region is too small for that.
/// The brk follows the image, and the kernel's mmap arena takes the upper half
/// of what's left, so the low part of the address space stays free for a
/// program's fixed mappings.
fn loader_bias(mem: &GuestMemory, elf: &[u8], ehdr: &Ehdr) -> Result<u64, LoadError> {
    let mut span = 0u64;
    let mut align = PAGE_SIZE;
    for i in 0..ehdr.phnum {
        let ph = ehdr.phdr(elf, i)?;
        if ph.p_type != PT_LOAD {
            continue;
        }
        span = span.max(ph.vaddr.saturating_add(ph.memsz));
        let a = ph.align;
        if a.is_power_of_two() && a <= 1 << 30 {
            align = align.max(a);
        }
    }
    let base = mem.base().max(LOAD_FLOOR);
    let top = stack_top(mem, ehdr) - stack_size(mem.size());
    let bias = round_up(base + (top - base) / 2, align);
    // Room for the image plus as much again for its brk, or the old place.
    if bias.saturating_add(span.saturating_mul(2)) < top {
        Ok(bias)
    } else {
        Ok(base)
    }
}

/// The result of mapping one ELF image's `PT_LOAD` segments.
struct MappedImage {
    /// All program headers (needed for the relocation pass).
    phdrs: Vec<Phdr>,
    /// End of the highest segment, page-aligned (the program break / next base).
    program_break: u64,
    /// Biased vaddr of the program headers, for `AT_PHDR`.
    phdr_vaddr: Option<u64>,
}

/// Parse the program headers and map every `PT_LOAD` segment at `bias`. Shared
/// by the static loader and the dynamic loader (which maps the executable and
/// the interpreter at different biases).
fn map_image(
    mem: &mut GuestMemory,
    elf: &[u8],
    ehdr: &Ehdr,
    bias: u64,
) -> Result<MappedImage, LoadError> {
    let mut phdrs = Vec::with_capacity(ehdr.phnum as usize);
    for i in 0..ehdr.phnum {
        phdrs.push(ehdr.phdr(elf, i)?);
    }

    let mut program_break = 0u64;
    let mut phdr_vaddr: Option<u64> = None;

    for ph in &phdrs {
        if ph.p_type != PT_LOAD || ph.memsz == 0 {
            continue;
        }
        let vaddr = ph
            .vaddr
            .checked_add(bias)
            .ok_or(LoadError::Malformed("segment vaddr + bias overflow"))?;

        // Map the segment's pages with its final protection, then load the file
        // bytes via write_init (which bypasses protection). The tail
        // [filesz, memsz) is .bss and stays zeroed.
        let prot = seg_prot(ph.flags);
        mem.map(vaddr, ph.memsz, prot)?;
        if ph.filesz > 0 {
            let file_end = ph
                .offset
                .checked_add(ph.filesz)
                .ok_or(LoadError::Malformed("segment offset overflow"))?;
            let bytes = elf
                .get(ph.offset as usize..file_end as usize)
                .ok_or(LoadError::Truncated)?;
            mem.write_init(vaddr, bytes)?;
            // These pages hold file contents (like a MAP_PRIVATE file mapping),
            // so MADV_DONTNEED must preserve them rather than zero them — a
            // runtime may lazily re-read read-only data from here after
            // advising it away (Bun's embedded bytecode does exactly this).
            mem.mark_file_backed(vaddr, ph.filesz);
            // Debug: read the segment back from guest memory and compare with
            // the source, to catch a loader/memory bug that drops bytes on a
            // large segment.
            if crate::env::is_set("NIXVM_VERIFY_LOAD") {
                let back = mem.read_vec(vaddr, ph.filesz as usize).unwrap_or_default();
                let mism = back.iter().zip(bytes).position(|(a, b)| a != b);
                eprintln!(
                    "[load] seg vaddr={vaddr:#x} filesz={:#x} verify={}",
                    ph.filesz,
                    match mism {
                        None if back.len() == bytes.len() => "OK".to_string(),
                        None => format!("SHORT readback {} vs {}", back.len(), bytes.len()),
                        Some(i) => format!(
                            "MISMATCH at +{i:#x} (guest {:#04x} != file {:#04x})",
                            back[i], bytes[i]
                        ),
                    }
                );
            }
        }

        program_break = program_break.max(round_up(vaddr + ph.memsz, PAGE_SIZE));

        if ph.offset <= ehdr.phoff && ehdr.phoff < ph.offset + ph.filesz {
            phdr_vaddr = Some(vaddr + (ehdr.phoff - ph.offset));
        }
    }

    if program_break == 0 {
        return Err(LoadError::Malformed("no loadable segments"));
    }

    Ok(MappedImage {
        phdrs,
        program_break,
        phdr_vaddr,
    })
}

/// Check, without touching guest memory, that `elf` is an image
/// [`load_static`]/[`load_dynamic`] can load for a guest of `arch`: its
/// headers parse, every segment's bytes are in the file, and something is
/// loaded. `execve` calls this before it tears down the caller's image, so a
/// bad file fails with `ENOEXEC` and leaves the caller running, as Linux's
/// checks before `begin_new_exec` do.
///
/// # Errors
/// What loading `elf` would fail with, short of running out of memory.
pub fn check(elf: &[u8], arch: crate::abi::Arch) -> Result<(), LoadError> {
    let ehdr = Ehdr::parse(elf)?;
    let ok = match arch {
        // An aarch64 kernel runs 32-bit ARM programs too.
        crate::abi::Arch::Aarch64 => matches!(ehdr.machine, EM_AARCH64 | EM_ARM),
        // An x86-64 kernel runs i386 programs too.
        crate::abi::Arch::X86_64 => matches!(ehdr.machine, EM_X86_64 | EM_386),
    };
    if !ok {
        return Err(LoadError::UnsupportedArch);
    }
    let mut loads = false;
    for i in 0..ehdr.phnum {
        let ph = ehdr.phdr(elf, i)?;
        if ph.p_type != PT_LOAD || ph.memsz == 0 {
            continue;
        }
        let end = ph
            .offset
            .checked_add(ph.filesz)
            .ok_or(LoadError::Malformed("segment offset overflow"))?;
        if end > elf.len() as u64 {
            return Err(LoadError::Truncated);
        }
        if ph.filesz > ph.memsz {
            return Err(LoadError::Malformed(
                "segment file size over its memory size",
            ));
        }
        loads = true;
    }
    if loads {
        Ok(())
    } else {
        Err(LoadError::Malformed("no loadable segments"))
    }
}

/// The dynamic-linker path (`PT_INTERP`) named by a dynamic executable, if any.
/// The caller reads that file and hands its bytes to [`load_dynamic`].
#[must_use]
pub fn interp_path(elf: &[u8]) -> Option<String> {
    let ehdr = Ehdr::parse(elf).ok()?;
    for i in 0..ehdr.phnum {
        let ph = ehdr.phdr(elf, i).ok()?;
        if ph.p_type == PT_INTERP {
            let start = usize::try_from(ph.offset).ok()?;
            let end = start.checked_add(usize::try_from(ph.filesz).ok()?)?;
            let bytes = elf.get(start..end)?;
            let path = bytes.split(|&b| b == 0).next()?;
            return Some(String::from_utf8_lossy(path).into_owned());
        }
    }
    None
}

/// Load a dynamically-linked executable and its interpreter (`ld-musl`).
///
/// Maps the executable at its bias and the interpreter at a separate base
/// above it, applies each image's `R_*_RELATIVE` fixups, and starts execution
/// at the *interpreter's* entry with the auxv describing the executable
/// (`AT_ENTRY`/`AT_PHDR`/`AT_PHNUM`) and the interpreter's load base
/// (`AT_BASE`). The interpreter then maps and relocates the executable's shared
/// libraries at runtime (via file-backed `mmap`) and jumps to `AT_ENTRY`.
///
/// Uses rsemu's guest features. [`load_dynamic_for_cpu`] names another.
pub fn load_dynamic(
    mem: &mut GuestMemory,
    exe: &[u8],
    interp: &[u8],
    spec: &ProcessSpec,
) -> Result<LoadedImage, LoadError> {
    load_dynamic_for_cpu(
        mem,
        exe,
        interp,
        spec,
        &crate::vcpu::rsemu::loader_features(),
    )
}

/// [`load_dynamic`] for a program told it runs on `cpu` (see
/// [`load_static_for_cpu`]).
pub fn load_dynamic_for_cpu(
    mem: &mut GuestMemory,
    exe: &[u8],
    interp: &[u8],
    spec: &ProcessSpec,
    cpu: &CpuFeatures,
) -> Result<LoadedImage, LoadError> {
    let exe_hdr = Ehdr::parse(exe)?;
    // A 32-bit PIE goes at `ELF_ET_DYN_BASE` for a compat task (4 MiB, i386
    // and ARM alike).
    let exe_bias = match exe_hdr.e_type {
        ET_DYN if exe_hdr.class32 => mem.base().max(COMPAT_ET_DYN_BASE),
        ET_DYN => mem.base().max(LOAD_FLOOR),
        _ => 0,
    };
    let exe_map = map_image(mem, exe, &exe_hdr, exe_bias)?;
    // The dynamic linker relocates a 32-bit program (and itself), as on Linux.
    if exe_hdr.e_type == ET_DYN && !exe_hdr.class32 {
        apply_relative_relocations(mem, exe, &exe_map.phdrs, exe_bias, exe_hdr.machine)?;
    }
    let exe_entry = exe_hdr
        .entry
        .checked_add(exe_bias)
        .ok_or(LoadError::Malformed("entry + bias overflow"))?;

    // Load the interpreter above the executable image, page-group aligned so it
    // never overlaps the executable's segments.
    let interp_hdr = Ehdr::parse(interp)?;
    if interp_hdr.class32 != exe_hdr.class32 || interp_hdr.abi32 != exe_hdr.abi32 {
        return Err(LoadError::UnsupportedArch);
    }
    let interp_base = if interp_hdr.e_type == ET_DYN {
        round_up(exe_map.program_break, 0x1_0000)
    } else {
        0
    };
    let interp_map = map_image(mem, interp, &interp_hdr, interp_base)?;
    if interp_hdr.e_type == ET_DYN && !interp_hdr.class32 {
        apply_relative_relocations(
            mem,
            interp,
            &interp_map.phdrs,
            interp_base,
            interp_hdr.machine,
        )?;
    }
    let interp_entry = interp_hdr
        .entry
        .checked_add(interp_base)
        .ok_or(LoadError::Malformed("interp entry + bias overflow"))?;

    // The stack/auxv describe the *executable* (AT_ENTRY/AT_PHDR/AT_PHNUM), but
    // AT_BASE is the interpreter's load base and control starts at its entry.
    let stack_pointer = build_stack(
        mem,
        spec,
        cpu,
        &exe_hdr,
        exe_entry,
        exe_map.phdr_vaddr,
        interp_base,
    )?;

    let top = stack_top(mem, &exe_hdr);
    Ok(LoadedImage {
        entry: interp_entry,
        stack_pointer,
        program_break: interp_map.program_break.max(exe_map.program_break),
        stack_bottom: top - stack_size(mem.size()),
        stack_top: top,
        compat32: exe_hdr.abi32 == Some(Abi32::I386),
        abi32: exe_hdr.abi32,
    })
}

// ---- static-PIE relocations -----------------------------------------------

/// Apply `R_*_RELATIVE` fixups from `PT_DYNAMIC`'s `.rela.dyn`/`.rel.dyn` to
/// an already-mapped, already-populated image. `phdrs` must be the segment's
/// *unbiased* (link-time) program headers; `bias` is added to every link-time
/// address (segment vaddrs, `r_offset`, and the RELATIVE addend/base).
///
/// A static PIE only ever needs `RELATIVE` (and, in principle, `IRELATIVE`)
/// relocations — there is no symbol table to resolve against. `IRELATIVE`
/// entries require *executing* an ifunc resolver, which a host-side loader
/// cannot do before the guest's first instruction runs, so those are skipped;
/// any other relocation type is likewise skipped (it should not occur in a
/// static PIE and there is nothing sound the loader can do with it anyway).
fn apply_relative_relocations(
    mem: &mut GuestMemory,
    elf: &[u8],
    phdrs: &[Phdr],
    bias: u64,
    machine: u16,
) -> Result<(), LoadError> {
    let Some(dyn_ph) = phdrs.iter().find(|p| p.p_type == PT_DYNAMIC) else {
        // No PT_DYNAMIC: nothing to relocate.
        return Ok(());
    };

    let relative_type = match machine {
        EM_AARCH64 => R_AARCH64_RELATIVE,
        EM_X86_64 => R_X86_64_RELATIVE,
        _ => return Err(LoadError::UnsupportedArch),
    };
    let irelative_type = match machine {
        EM_AARCH64 => R_AARCH64_IRELATIVE,
        EM_X86_64 => R_X86_64_IRELATIVE,
        _ => return Err(LoadError::UnsupportedArch),
    };

    let mut dt_rela: Option<u64> = None;
    let mut dt_relasz: Option<u64> = None;
    let mut dt_relaent: Option<u64> = None;
    let mut dt_rel: Option<u64> = None;
    let mut dt_relsz: Option<u64> = None;
    let mut dt_relent: Option<u64> = None;
    // A pure hint (count of RELATIVE entries at the front of `.rela.dyn`).
    // Parsed for completeness/recognition, but not relied on: every entry's
    // own r_type is checked below regardless of this count.
    let mut dt_relacount: Option<u64> = None;

    let dyn_start = dyn_ph.offset as usize;
    let dyn_end = dyn_start
        .checked_add(dyn_ph.filesz as usize)
        .ok_or(LoadError::Malformed("PT_DYNAMIC size overflow"))?;
    let mut off = dyn_start;
    while off.checked_add(DYN_LEN).is_some_and(|end| end <= dyn_end) {
        let tag = read_u64(elf, off)?;
        let val = read_u64(elf, off + 8)?;
        match tag {
            DT_NULL => break,
            DT_RELA => dt_rela = Some(val),
            DT_RELASZ => dt_relasz = Some(val),
            DT_RELAENT => dt_relaent = Some(val),
            DT_REL => dt_rel = Some(val),
            DT_RELSZ => dt_relsz = Some(val),
            DT_RELENT => dt_relent = Some(val),
            DT_RELACOUNT => dt_relacount = Some(val),
            // Every other tag (DT_SYMTAB, DT_STRTAB, DT_FLAGS, ...) is
            // irrelevant to a static loader that only ever applies RELATIVE
            // fixups.
            _ => {}
        }
        off += DYN_LEN;
    }
    let _ = dt_relacount; // recognized, not required (see comment above)

    if let (Some(rela_vaddr), Some(relasz)) = (dt_rela, dt_relasz) {
        let entsz = dt_relaent.unwrap_or(RELA_LEN as u64);
        if entsz as usize != RELA_LEN {
            return Err(LoadError::Malformed("unexpected DT_RELAENT"));
        }
        let file_off = vaddr_to_file_offset(phdrs, rela_vaddr).ok_or(LoadError::Malformed(
            "DT_RELA not backed by a PT_LOAD segment",
        ))?;
        let count = relasz as usize / RELA_LEN;
        for i in 0..count {
            let e = (file_off as usize)
                .checked_add(i * RELA_LEN)
                .ok_or(LoadError::Malformed("DT_RELA entry overflow"))?;
            let r_offset = read_u64(elf, e)?;
            let r_info = read_u64(elf, e + 8)?;
            let r_addend = read_u64(elf, e + 16)?;
            let r_type = (r_info & 0xffff_ffff) as u32;

            if r_type == relative_type {
                let target = r_offset
                    .checked_add(bias)
                    .ok_or(LoadError::Malformed("relocation offset overflow"))?;
                let value = bias.wrapping_add(r_addend);
                mem.write_init(target, &value.to_le_bytes())?;
            } else if r_type == irelative_type {
                // Best-effort: cannot execute the resolver here. Skip; a
                // musl static-pie built without ifuncs never hits this path.
            }
            // Any other type has no place in a static PIE; skip it.
        }
    }

    // Elf64_Rel (no explicit addend) — parsed for completeness. musl's
    // static-pie relocator only ever emits Elf64_Rela, so this is untested by
    // musl output in practice but kept for spec-compliant loaders.
    if let (Some(rel_vaddr), Some(relsz)) = (dt_rel, dt_relsz) {
        let entsz = dt_relent.unwrap_or(REL_LEN as u64);
        if entsz as usize != REL_LEN {
            return Err(LoadError::Malformed("unexpected DT_RELENT"));
        }
        let file_off = vaddr_to_file_offset(phdrs, rel_vaddr).ok_or(LoadError::Malformed(
            "DT_REL not backed by a PT_LOAD segment",
        ))?;
        let count = relsz as usize / REL_LEN;
        for i in 0..count {
            let e = (file_off as usize)
                .checked_add(i * REL_LEN)
                .ok_or(LoadError::Malformed("DT_REL entry overflow"))?;
            let r_offset = read_u64(elf, e)?;
            let r_info = read_u64(elf, e + 8)?;
            let r_type = (r_info & 0xffff_ffff) as u32;

            if r_type == relative_type {
                let target = r_offset
                    .checked_add(bias)
                    .ok_or(LoadError::Malformed("relocation offset overflow"))?;
                // Elf64_Rel has an implicit addend: whatever is already
                // stored at the target (usually the link-time vaddr).
                let existing = mem.read_u64(target)?;
                let value = bias.wrapping_add(existing);
                mem.write_init(target, &value.to_le_bytes())?;
            }
        }
    }

    Ok(())
}

/// Translate a link-time (unbiased) vaddr to a file offset via the `PT_LOAD`
/// segment that covers it, or `None` if no segment's file-backed range does.
fn vaddr_to_file_offset(phdrs: &[Phdr], vaddr: u64) -> Option<u64> {
    phdrs.iter().find_map(|ph| {
        if ph.p_type == PT_LOAD && vaddr >= ph.vaddr && vaddr - ph.vaddr < ph.filesz {
            ph.offset.checked_add(vaddr - ph.vaddr)
        } else {
            None
        }
    })
}

// ---- header parsing ------------------------------------------------------

struct Ehdr {
    e_type: u16,
    machine: u16,
    entry: u64,
    phoff: u64,
    phnum: u16,
    /// An ELFCLASS32 (i386 or ARM) image: 32-bit headers, and a process
    /// that runs in compatibility mode below 4 GiB.
    class32: bool,
    /// Which 32-bit ABI, for an ELFCLASS32 image.
    abi32: Option<Abi32>,
}

impl Ehdr {
    fn parse(elf: &[u8]) -> Result<Self, LoadError> {
        if elf.len() < 52 {
            return Err(LoadError::Truncated);
        }
        if elf[0..4] != ELF_MAGIC {
            return Err(LoadError::NotElf);
        }
        if elf[5] != ELFDATA2LSB {
            return Err(LoadError::UnsupportedArch);
        }
        let class32 = match elf[4] {
            ELFCLASS64 => false,
            ELFCLASS32 => true,
            _ => return Err(LoadError::UnsupportedArch),
        };
        if !class32 && elf.len() < EHDR_LEN {
            return Err(LoadError::Truncated);
        }
        let e_type = read_u16(elf, 16)?;
        if e_type != ET_EXEC && e_type != ET_DYN {
            return Err(LoadError::Malformed("unsupported e_type"));
        }
        let machine = read_u16(elf, 18)?;
        let abi32 = if class32 {
            Abi32::from_machine(machine)
        } else {
            None
        };
        let known = if class32 {
            abi32.is_some()
        } else {
            machine == EM_AARCH64 || machine == EM_X86_64
        };
        if !known {
            return Err(LoadError::UnsupportedArch);
        }
        // arm64 runs an EABI image (any version), not an old-ABI one; a
        // big-endian (BE8) one is ELFDATA2MSB, refused above.
        if machine == EM_ARM && read_u32(elf, 36)? & EF_ARM_EABI_MASK == 0 {
            return Err(LoadError::UnsupportedArch);
        }
        if class32 {
            if read_u16(elf, 42)? as usize != PHDR32_LEN {
                return Err(LoadError::Malformed("unexpected e_phentsize"));
            }
            return Ok(Self {
                e_type,
                machine,
                entry: u64::from(read_u32(elf, 24)?),
                phoff: u64::from(read_u32(elf, 28)?),
                phnum: read_u16(elf, 44)?,
                class32,
                abi32,
            });
        }
        let phentsize = read_u16(elf, 54)?;
        if phentsize as usize != PHDR_LEN {
            return Err(LoadError::Malformed("unexpected e_phentsize"));
        }
        Ok(Self {
            e_type,
            machine,
            entry: read_u64(elf, 24)?,
            phoff: read_u64(elf, 32)?,
            phnum: read_u16(elf, 56)?,
            class32,
            abi32,
        })
    }

    /// The size of one program header.
    const fn phent(&self) -> usize {
        if self.class32 { PHDR32_LEN } else { PHDR_LEN }
    }

    /// Program header `i`.
    fn phdr(&self, elf: &[u8], i: u16) -> Result<Phdr, LoadError> {
        let off = (self.phoff as usize)
            .checked_add(usize::from(i) * self.phent())
            .ok_or(LoadError::Truncated)?;
        if self.class32 {
            Phdr::parse32(elf, off)
        } else {
            Phdr::parse(elf, off)
        }
    }
}

struct Phdr {
    p_type: u32,
    flags: u32,
    offset: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
    align: u64,
}

impl Phdr {
    fn parse(elf: &[u8], off: usize) -> Result<Self, LoadError> {
        if off.checked_add(PHDR_LEN).is_none_or(|end| end > elf.len()) {
            return Err(LoadError::Truncated);
        }
        Ok(Self {
            p_type: read_u32(elf, off)?,
            flags: read_u32(elf, off + 4)?,
            offset: read_u64(elf, off + 8)?,
            vaddr: read_u64(elf, off + 16)?,
            filesz: read_u64(elf, off + 32)?,
            memsz: read_u64(elf, off + 40)?,
            align: read_u64(elf, off + 48)?,
        })
    }

    /// An `Elf32_Phdr`.
    fn parse32(elf: &[u8], off: usize) -> Result<Self, LoadError> {
        if off
            .checked_add(PHDR32_LEN)
            .is_none_or(|end| end > elf.len())
        {
            return Err(LoadError::Truncated);
        }
        let w = |o: usize| read_u32(elf, off + o).map(u64::from);
        Ok(Self {
            p_type: read_u32(elf, off)?,
            offset: w(4)?,
            vaddr: w(8)?,
            filesz: w(16)?,
            memsz: w(20)?,
            flags: read_u32(elf, off + 24)?,
            align: w(28)?,
        })
    }
}

fn seg_prot(flags: u32) -> Prot {
    let mut p = Prot::NONE.0;
    if flags & PF_R != 0 {
        p |= Prot::READ.0;
    }
    if flags & PF_W != 0 {
        p |= Prot::WRITE.0;
    }
    if flags & PF_X != 0 {
        p |= Prot::EXEC.0;
    }
    Prot(p)
}

// ---- initial stack -------------------------------------------------------

/// The `AT_HWCAP`/`AT_HWCAP2` words a process of `arch` is given on `cpu`
/// (an aarch64 one's come from its ID registers, [`CpuFeatures::hwcaps`]; an
/// x86-64 one's from its `CPUID` words, [`CpuFeatures::x86_hwcaps`]) — the one source `/proc/cpuinfo`'s feature line
/// is derived from, so the two can't drift apart.
#[must_use]
pub const fn hwcaps(arch: crate::abi::Arch, cpu: &CpuFeatures) -> (u64, u64) {
    match arch {
        crate::abi::Arch::X86_64 => cpu.x86_hwcaps(),
        crate::abi::Arch::Aarch64 => cpu.hwcaps(),
    }
}

/// [`hwcaps`] for a 32-bit program, and its `AT_PLATFORM`: an i386 one has
/// the x86-64 CPUID word and `i686`, an ARM one arm64's `compat_elf_hwcap`
/// and `v8l` (its `/proc/cpuinfo` lists the 32-bit names: `half thumb
/// fastmult vfp edsp neon vfpv3 tls vfpv4 idiva idivt evtstrm aes pmull
/// sha1 sha2 crc32`, on an ARMv8 CPU with the Cryptographic Extension).
#[must_use]
pub const fn compat_hwcaps(abi: Abi32) -> (u64, u64, &'static str) {
    match abi {
        Abi32::I386 => (HWCAP_X86_64, HWCAP2_NONE, "i686"),
        Abi32::Arm => (HWCAP_ARM32, HWCAP2_ARM32, "v8l"),
    }
}

/// Copy the auxiliary vector out of a freshly built initial stack (`sp` at
/// `argc`): the `(type, value)` pairs through `AT_NULL`, as raw little-endian
/// words — what Linux saves at `execve` and serves as `/proc/self/auxv`.
/// Empty if the stack can't be walked.
#[must_use]
pub fn read_auxv(mem: &GuestMemory, sp: u64) -> Vec<u8> {
    read_auxv_words(mem, sp, 8)
}

/// [`read_auxv`] for a stack of `w`-byte words: 4 for an i386 program, whose
/// `/proc/self/auxv` holds 32-bit pairs.
#[must_use]
pub fn read_auxv_words(mem: &GuestMemory, sp: u64, w: u64) -> Vec<u8> {
    let word = |a: u64| read_word(mem, a, w);
    let Some(mut p) = auxv_start(mem, sp, w) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for _ in 0..256 {
        let (Some(tag), Some(val)) = (word(p), word(p + w)) else {
            return Vec::new();
        };
        out.extend_from_slice(&tag.to_le_bytes()[..w as usize]);
        out.extend_from_slice(&val.to_le_bytes()[..w as usize]);
        if tag == AT_NULL {
            break;
        }
        p += 2 * w;
    }
    out
}

/// A `w`-byte stack word at `a`.
fn read_word(mem: &GuestMemory, a: u64, w: u64) -> Option<u64> {
    if w == 4 {
        mem.read_u32(a).ok().map(u64::from)
    } else {
        mem.read_u64(a).ok()
    }
}

/// Where the auxiliary vector of an initial stack (`sp` at `argc`) starts:
/// past argc, argv and its NULL, and envp through its NULL.
fn auxv_start(mem: &GuestMemory, sp: u64, w: u64) -> Option<u64> {
    let argc = read_word(mem, sp, w)?;
    let mut p = sp + w * (argc.min(1 << 20) + 2);
    for _ in 0..(1 << 20) {
        match read_word(mem, p, w)? {
            0 => break,
            _ => p += w,
        }
    }
    Some(p + w)
}

/// The identity a program is started with, as its auxiliary vector tells
/// it: `AT_UID`, `AT_EUID`, `AT_GID`, `AT_EGID`, and `AT_SECURE`, which
/// a dynamic linker and libc read to ignore `LD_PRELOAD` and the like in
/// a program that runs with more privilege than its caller (Linux's
/// `bprm->secureexec`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AuxCreds {
    pub uid: u32,
    pub euid: u32,
    pub gid: u32,
    pub egid: u32,
    pub secure: bool,
}

/// Write `creds` into the auxiliary vector of a freshly built initial stack
/// of `w`-byte words (`sp` at `argc`), where the loader put root's ids and
/// `AT_SECURE` 0. False if the stack can't be walked.
pub fn set_auxv_creds(mem: &mut GuestMemory, sp: u64, w: u64, creds: AuxCreds) -> bool {
    let Some(mut p) = auxv_start(mem, sp, w) else {
        return false;
    };
    for _ in 0..256 {
        let Some(tag) = read_word(mem, p, w) else {
            return false;
        };
        let val = match tag {
            AT_NULL => return true,
            AT_UID => u64::from(creds.uid),
            AT_EUID => u64::from(creds.euid),
            AT_GID => u64::from(creds.gid),
            AT_EGID => u64::from(creds.egid),
            AT_SECURE => u64::from(creds.secure),
            _ => {
                p += 2 * w;
                continue;
            }
        };
        if mem
            .write_init(p + w, &val.to_le_bytes()[..w as usize])
            .is_err()
        {
            return false;
        }
        p += 2 * w;
    }
    false
}

/// `AT_HWCAP`/`AT_HWCAP2` masks and `AT_PLATFORM` string for `e_machine`.
/// Defaults to aarch64 for any value other than `EM_X86_64`, `EM_386` and
/// `EM_ARM` (in practice only `EM_AARCH64`, the only other machine
/// `Ehdr::parse` accepts).
fn arch_hints(machine: u16, cpu: &CpuFeatures) -> (u64, u64, &'static str) {
    if machine == EM_X86_64 {
        let (hwcap, hwcap2) = cpu.x86_hwcaps();
        (hwcap, hwcap2, "x86_64")
    } else if machine == EM_386 {
        let (hwcap, hwcap2) = cpu.x86_hwcaps();
        (hwcap, hwcap2, "i686")
    } else if let Some(abi) = Abi32::from_machine(machine) {
        // `COMPAT_ELF_HWCAP`s and `COMPAT_ELF_PLATFORM`.
        compat_hwcaps(abi)
    } else {
        let (hwcap, hwcap2) = cpu.hwcaps();
        (hwcap, hwcap2, "aarch64")
    }
}

fn build_stack(
    mem: &mut GuestMemory,
    spec: &ProcessSpec,
    cpu: &CpuFeatures,
    ehdr: &Ehdr,
    entry: u64,
    phdr_vaddr: Option<u64>,
    interp_base: u64,
) -> Result<u64, LoadError> {
    // The memory's i386 or ARM mark: its stack top, 32-bit vDSO (or
    // `[vectors]` page), mmap limit, and auxv width.
    mem.set_ia32(ehdr.abi32 == Some(Abi32::I386));
    mem.set_arm32(ehdr.abi32 == Some(Abi32::Arm));
    let top = stack_top(mem, ehdr);
    let size = stack_size(mem.size());
    // A 32-bit program's words are 4 bytes.
    let w: u64 = if ehdr.class32 { 4 } else { 8 };
    // `stack_bottom` is the growth *limit* (the lowest the stack may reach); the
    // stack grows down to it on demand (see the kernel's stack-fault handler).
    // Only a small initial window is mapped up front — a fully-mapped stack
    // makes a runtime that probes for its own stack size (JSC walks the mapping)
    // measure the whole reservation and then size structures to it, overflowing.
    let stack_bottom = top - size;

    let (hwcap, hwcap2, platform_name) = arch_hints(ehdr.machine, cpu);

    // String blob: argv, then envp, then the AT_PLATFORM name, each
    // NUL-terminated, placed high.
    let mut blob = Vec::new();
    let mut arg_off = Vec::with_capacity(spec.argv.len());
    for a in &spec.argv {
        arg_off.push(blob.len() as u64);
        blob.extend_from_slice(a);
        blob.push(0);
    }
    let mut env_off = Vec::with_capacity(spec.envp.len());
    for e in &spec.envp {
        env_off.push(blob.len() as u64);
        blob.extend_from_slice(e);
        blob.push(0);
    }
    let platform_off = blob.len() as u64;
    blob.extend_from_slice(platform_name.as_bytes());
    blob.push(0);

    let str_base = (top - blob.len() as u64) & !0x7;
    let random_addr = (str_base - 16) & !0xf;
    let execfn = str_base + arg_off.first().copied().unwrap_or(0);
    let platform_addr = str_base + platform_off;
    // The 16 bytes libc seeds its stack canary (and musl's `arc4random`)
    // from: they must be unpredictable, as on Linux.
    let mut random_bytes = [0u8; 16];
    crate::entropy::fill(&mut random_bytes);

    // Advertise the vDSO in the control block via AT_SYSINFO_EHDR so libc reads
    // the clock without a syscall: the x86-64 one, or the aarch64 one once the
    // memory's page tables are arm64 (that's when it is written). AT_IGNORE
    // otherwise. The vDSO falls back to the syscall until the host writes its
    // counter calibration, so this is always safe.
    const AT_SYSINFO_EHDR: u64 = 33;
    const AT_IGNORE: u64 = 1;
    let vdso_matches = match ehdr.machine {
        EM_X86_64 => mem.page_table_format() == crate::vcpu::PtFormat::X86_64,
        EM_AARCH64 => mem.page_table_format() == crate::vcpu::PtFormat::Aarch64,
        _ => false,
    };
    let (sysinfo_tag, sysinfo_val) = if vdso_matches {
        (AT_SYSINFO_EHDR, crate::vcpu::ctrl::VDSO_VA)
    } else {
        (AT_IGNORE, 0)
    };
    // An i386 program gets the 32-bit vDSO, mapped under its stack, and
    // `AT_SYSINFO`, its `__kernel_vsyscall` (`ARCH_DLINFO_IA32`).
    const AT_SYSINFO: u64 = 32;
    // An ARM one gets no vDSO (arm64 has one for it only with
    // `CONFIG_COMPAT_VDSO`): its libc makes the system calls.
    let (sysinfo_tag, sysinfo_val, vsys_tag, vsys_val) = if ehdr.abi32 == Some(Abi32::I386) {
        let base = map_vdso32(mem, stack_bottom)?;
        (
            AT_SYSINFO_EHDR,
            base,
            AT_SYSINFO,
            base + crate::vcpu::vdso32::VSYSCALL,
        )
    } else {
        (sysinfo_tag, sysinfo_val, AT_IGNORE, 0)
    };
    let auxv: [(u64, u64); 21] = [
        (vsys_tag, vsys_val),
        (sysinfo_tag, sysinfo_val),
        (AT_PHDR, phdr_vaddr.unwrap_or(0)),
        (AT_PHENT, ehdr.phent() as u64),
        (AT_PHNUM, u64::from(ehdr.phnum)),
        (AT_PAGESZ, PAGE_SIZE),
        // The dynamic linker's load base (0 when there is no interpreter, i.e.
        // static executables and static PIEs relocated in-place by this loader).
        (AT_BASE, interp_base),
        (AT_FLAGS, 0),
        (AT_ENTRY, entry),
        (AT_UID, 0),
        (AT_EUID, 0),
        (AT_GID, 0),
        (AT_EGID, 0),
        (AT_HWCAP, hwcap),
        (AT_HWCAP2, hwcap2),
        (AT_CLKTCK, 100),
        (AT_SECURE, 0),
        (AT_RANDOM, random_addr),
        (AT_PLATFORM, platform_addr),
        (AT_EXECFN, execfn),
        (AT_NULL, 0),
    ];

    let nwords = 1                       // argc
        + spec.argv.len() + 1            // argv + NULL
        + spec.envp.len() + 1            // envp + NULL
        + auxv.len() * 2; // auxv pairs (incl. AT_NULL)
    let vec_bytes = nwords as u64 * w;
    // Rounding down to 16 bytes here is what makes `sp` land 16-byte aligned
    // regardless of `vec_bytes`'s parity (the SysV ABI requires
    // `sp % 16 == 0` at process entry, with argc at `[sp]`); any slack
    // between `sp + vec_bytes` and `random_addr` is unused padding.
    let sp = (random_addr - vec_bytes) & !0xf;

    if sp < stack_bottom {
        return Err(LoadError::Malformed("initial stack does not fit"));
    }
    // Map the initial window: at least `INITIAL_STACK_MAP`, and for a large
    // argv/envp block (up to `ARG_MAX`'s worth) the block plus 128 KiB to run
    // in, as Linux's `setup_arg_pages` expands the stack by `stack_expand`.
    let block = top - (sp & !(PAGE_SIZE - 1));
    let initial = INITIAL_STACK_MAP.max(block + 128 * 1024).min(size);
    mem.map(top - initial, initial, Prot::rw())?;

    // Populate the string/random areas, then the vector.
    mem.write_init(str_base, &blob)?;
    mem.write_init(random_addr, &random_bytes)?;

    let mut cur = sp;
    let mut push = |val: u64, mem: &mut GuestMemory| -> Result<(), LoadError> {
        mem.write_init(cur, &val.to_le_bytes()[..w as usize])?;
        cur += w;
        Ok(())
    };

    push(spec.argv.len() as u64, mem)?;
    for off in &arg_off {
        push(str_base + off, mem)?;
    }
    push(0, mem)?; // argv NULL
    for off in &env_off {
        push(str_base + off, mem)?;
    }
    push(0, mem)?; // envp NULL
    for (tag, val) in auxv {
        push(tag, mem)?;
        push(val, mem)?;
    }

    Ok(sp)
}

/// Map the 32-bit vDSO for an i386 program, two pages under the stack's
/// reservation `stack_bottom` (between it and the `mmap` arena's guard gap),
/// with its vvar page under it, and record it: its base.
/// `__kernel_vsyscall` enters the kernel the way the memory says the CPU
/// does ([`GuestMemory::fast32`]).
fn map_vdso32(mem: &mut GuestMemory, stack_bottom: u64) -> Result<u64, LoadError> {
    let base = stack_bottom - 2 * PAGE_SIZE;
    let image = crate::vcpu::vdso32::build_image(mem.fast32());
    mem.map_vvar(base - crate::vcpu::vdso32::VVAR_BELOW)?;
    mem.map(base, PAGE_SIZE, Prot::rx())?;
    mem.write_init(base, &image)?;
    mem.mark_file_backed(base, PAGE_SIZE);
    mem.set_vdso32(base);
    Ok(base)
}

// ---- little-endian readers ----------------------------------------------

fn read_u16(b: &[u8], off: usize) -> Result<u16, LoadError> {
    let s = b.get(off..off + 2).ok_or(LoadError::Truncated)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}
fn read_u32(b: &[u8], off: usize) -> Result<u32, LoadError> {
    let s = b.get(off..off + 4).ok_or(LoadError::Truncated)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn read_u64(b: &[u8], off: usize) -> Result<u64, LoadError> {
    let s = b.get(off..off + 8).ok_or(LoadError::Truncated)?;
    let mut a = [0u8; 8];
    a.copy_from_slice(s);
    Ok(u64::from_le_bytes(a))
}

const fn round_up(v: u64, align: u64) -> u64 {
    v.div_ceil(align) * align
}

/// Whether `elf` is a 32-bit ARM program (`EM_ARM`): it loads as an
/// AArch32 task, which only a backend that runs AArch32 (rsemu's) can start;
/// the sandbox picks that backend for an ARM PID 1, and elsewhere the kernel
/// refuses one (`ENOEXEC`) rather than run its code as AArch64.
#[must_use]
pub fn is_arm32(elf: &[u8]) -> bool {
    const EM_ARM: u16 = 40;
    elf.get(..4) == Some(b"\x7fELF")
        && elf.get(18..20).map(|m| u16::from_le_bytes([m[0], m[1]])) == Some(EM_ARM)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal static ELF64 with one RWX PT_LOAD segment carrying
    /// `code` at `vaddr`, entry == vaddr. The ELF header and program header sit
    /// at the front of the file and are covered by the segment (offset 0).
    fn tiny_elf(machine: u16, vaddr: u64, code: &[u8]) -> Vec<u8> {
        let mut f = vec![0u8; EHDR_LEN + PHDR_LEN];
        f[0..4].copy_from_slice(&ELF_MAGIC);
        f[4] = ELFCLASS64;
        f[5] = ELFDATA2LSB;
        f[6] = 1; // EI_VERSION
        f[16..18].copy_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC
        f[18..20].copy_from_slice(&machine.to_le_bytes());
        f[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version
        let code_off = (EHDR_LEN + PHDR_LEN) as u64;
        f[24..32].copy_from_slice(&(vaddr + code_off).to_le_bytes()); // e_entry
        f[32..40].copy_from_slice(&(EHDR_LEN as u64).to_le_bytes()); // e_phoff
        f[52..54].copy_from_slice(&(EHDR_LEN as u16).to_le_bytes()); // e_ehsize
        f[54..56].copy_from_slice(&(PHDR_LEN as u16).to_le_bytes()); // e_phentsize
        f[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

        // one PT_LOAD, RWX, offset 0, covering the whole file + code.
        let p = EHDR_LEN;
        let total = code_off + code.len() as u64;
        f[p..p + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        f[p + 4..p + 8].copy_from_slice(&(PF_R | PF_W | PF_X).to_le_bytes());
        f[p + 8..p + 16].copy_from_slice(&0u64.to_le_bytes()); // p_offset
        f[p + 16..p + 24].copy_from_slice(&vaddr.to_le_bytes()); // p_vaddr
        f[p + 24..p + 32].copy_from_slice(&vaddr.to_le_bytes()); // p_paddr
        f[p + 32..p + 40].copy_from_slice(&total.to_le_bytes()); // p_filesz
        f[p + 40..p + 48].copy_from_slice(&total.to_le_bytes()); // p_memsz
        f[p + 48..p + 56].copy_from_slice(&PAGE_SIZE.to_le_bytes()); // p_align

        f.extend_from_slice(code);
        f
    }

    fn spec() -> ProcessSpec {
        ProcessSpec {
            argv: vec!["prog".into(), "arg1".into()],
            envp: vec!["PATH=/bin".into()],
        }
    }

    /// A dynamic executable: `PT_INTERP` (naming the linker) + one RWX `PT_LOAD`
    /// covering the whole file. Layout: `[Ehdr][Phdr×2][interp\0][code]`.
    fn dyn_elf(machine: u16, e_type: u16, interp: &str, vaddr: u64, code: &[u8]) -> Vec<u8> {
        let interp_off = EHDR_LEN + 2 * PHDR_LEN;
        let mut interp_bytes = interp.as_bytes().to_vec();
        interp_bytes.push(0);
        let code_off = (interp_off + interp_bytes.len()) as u64;
        let total = code_off + code.len() as u64;
        let mut f = vec![0u8; total as usize];
        f[0..4].copy_from_slice(&ELF_MAGIC);
        f[4] = ELFCLASS64;
        f[5] = ELFDATA2LSB;
        f[6] = 1;
        f[16..18].copy_from_slice(&e_type.to_le_bytes());
        f[18..20].copy_from_slice(&machine.to_le_bytes());
        f[20..24].copy_from_slice(&1u32.to_le_bytes());
        f[24..32].copy_from_slice(&(vaddr + code_off).to_le_bytes()); // e_entry
        f[32..40].copy_from_slice(&(EHDR_LEN as u64).to_le_bytes()); // e_phoff
        f[52..54].copy_from_slice(&(EHDR_LEN as u16).to_le_bytes());
        f[54..56].copy_from_slice(&(PHDR_LEN as u16).to_le_bytes());
        f[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum

        let p0 = EHDR_LEN;
        f[p0..p0 + 4].copy_from_slice(&PT_INTERP.to_le_bytes());
        f[p0 + 4..p0 + 8].copy_from_slice(&PF_R.to_le_bytes());
        f[p0 + 8..p0 + 16].copy_from_slice(&(interp_off as u64).to_le_bytes()); // p_offset
        f[p0 + 32..p0 + 40].copy_from_slice(&(interp_bytes.len() as u64).to_le_bytes()); // p_filesz

        let p1 = EHDR_LEN + PHDR_LEN;
        f[p1..p1 + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        f[p1 + 4..p1 + 8].copy_from_slice(&(PF_R | PF_W | PF_X).to_le_bytes());
        f[p1 + 16..p1 + 24].copy_from_slice(&vaddr.to_le_bytes()); // p_vaddr
        f[p1 + 24..p1 + 32].copy_from_slice(&vaddr.to_le_bytes()); // p_paddr
        f[p1 + 32..p1 + 40].copy_from_slice(&total.to_le_bytes()); // p_filesz
        f[p1 + 40..p1 + 48].copy_from_slice(&total.to_le_bytes()); // p_memsz
        f[p1 + 48..p1 + 56].copy_from_slice(&PAGE_SIZE.to_le_bytes());

        f[interp_off..interp_off + interp_bytes.len()].copy_from_slice(&interp_bytes);
        f[code_off as usize..].copy_from_slice(code);
        f
    }

    #[test]
    fn interp_path_reads_pt_interp() {
        let exe = dyn_elf(
            EM_AARCH64,
            ET_DYN,
            "/lib/ld-musl-aarch64.so.1",
            0,
            &[0xD4, 0, 0, 1],
        );
        assert_eq!(
            interp_path(&exe).as_deref(),
            Some("/lib/ld-musl-aarch64.so.1")
        );
        // A plain static ELF has no interpreter.
        let stat = tiny_elf(EM_AARCH64, 0x1_0000, &[0xD4, 0, 0, 1]);
        assert_eq!(interp_path(&stat), None);
    }

    #[test]
    fn load_dynamic_maps_both_and_starts_at_the_interpreter() {
        let mut mem = GuestMemory::new(0x1_0000, 256 * PAGE_SIZE);
        // Executable: dynamic, its own code never runs (control goes to interp).
        let exe = dyn_elf(EM_AARCH64, ET_DYN, "/lib/ld", 0, &[0xD4, 0, 0, 1]);
        // Interpreter: a static ELF at a high, non-overlapping vaddr.
        let interp = tiny_elf(EM_AARCH64, 0x8_0000, &[0xD4, 0, 0, 1]);
        let img = load_dynamic(&mut mem, &exe, &interp, &spec()).unwrap();
        // Entry is the interpreter's entry (its vaddr + header size), not the exe's.
        assert_eq!(img.entry, 0x8_0000 + (EHDR_LEN + PHDR_LEN) as u64);
        // Both images are mapped: the exe at the guest base, the interp at 0x80000.
        assert!(mem.read_u32(mem.base()).is_ok(), "exe mapped at base");
        assert!(mem.read_u32(0x8_0000).is_ok(), "interp mapped");
    }

    /// Build a minimal static-PIE ELF64 (`ET_DYN`, no `PT_INTERP`): a single
    /// RWX `PT_LOAD` at link-time `p_vaddr = 0` covering the whole file (like
    /// `tiny_elf`, but 0-based since a PIE has no preferred load address),
    /// plus a `PT_DYNAMIC` segment describing one `R_*_RELATIVE` entry in a
    /// `.rela.dyn`-style table.
    ///
    /// File layout: `[Ehdr][Phdr×2][code][Dyn×4][Rela×1][reloc target u64]`.
    /// Returns `(file, unbiased entry, unbiased reloc-target vaddr, r_addend)`.
    fn tiny_pie_elf(machine: u16, code: &[u8]) -> (Vec<u8>, u64, u64, u64) {
        let phnum = 2u64;
        let headers_len = EHDR_LEN as u64 + phnum * PHDR_LEN as u64;
        let code_off = headers_len;
        let code_len = code.len() as u64;
        let dyn_off = code_off + code_len;
        let dyn_len = 4 * DYN_LEN as u64; // DT_RELA, DT_RELASZ, DT_RELAENT, DT_NULL
        let rela_off = dyn_off + dyn_len;
        let rela_len = RELA_LEN as u64; // one entry
        let reloc_target_off = rela_off + rela_len;
        let total = reloc_target_off + 8;

        let relative_type = match machine {
            EM_AARCH64 => R_AARCH64_RELATIVE,
            EM_X86_64 => R_X86_64_RELATIVE,
            _ => panic!("tiny_pie_elf: unsupported test machine"),
        };
        let r_addend = 0x1234u64;

        let mut f = vec![0u8; total as usize];
        f[0..4].copy_from_slice(&ELF_MAGIC);
        f[4] = ELFCLASS64;
        f[5] = ELFDATA2LSB;
        f[6] = 1; // EI_VERSION
        f[16..18].copy_from_slice(&ET_DYN.to_le_bytes());
        f[18..20].copy_from_slice(&machine.to_le_bytes());
        f[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version
        f[24..32].copy_from_slice(&code_off.to_le_bytes()); // e_entry
        f[32..40].copy_from_slice(&(EHDR_LEN as u64).to_le_bytes()); // e_phoff
        f[52..54].copy_from_slice(&(EHDR_LEN as u16).to_le_bytes()); // e_ehsize
        f[54..56].copy_from_slice(&(PHDR_LEN as u16).to_le_bytes()); // e_phentsize
        f[56..58].copy_from_slice(&(phnum as u16).to_le_bytes()); // e_phnum

        // Phdr 0: PT_LOAD, p_vaddr = p_offset = 0, covers the whole file.
        let p0 = EHDR_LEN;
        f[p0..p0 + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        f[p0 + 4..p0 + 8].copy_from_slice(&(PF_R | PF_W | PF_X).to_le_bytes());
        f[p0 + 8..p0 + 16].copy_from_slice(&0u64.to_le_bytes()); // p_offset
        f[p0 + 16..p0 + 24].copy_from_slice(&0u64.to_le_bytes()); // p_vaddr
        f[p0 + 24..p0 + 32].copy_from_slice(&0u64.to_le_bytes()); // p_paddr
        f[p0 + 32..p0 + 40].copy_from_slice(&total.to_le_bytes()); // p_filesz
        f[p0 + 40..p0 + 48].copy_from_slice(&total.to_le_bytes()); // p_memsz
        f[p0 + 48..p0 + 56].copy_from_slice(&PAGE_SIZE.to_le_bytes()); // p_align

        // Phdr 1: PT_DYNAMIC, vaddr == offset == dyn_off (PT_LOAD is 1:1
        // vaddr<->file-offset here since it starts at vaddr 0 / offset 0).
        let p1 = EHDR_LEN + PHDR_LEN;
        f[p1..p1 + 4].copy_from_slice(&PT_DYNAMIC.to_le_bytes());
        f[p1 + 4..p1 + 8].copy_from_slice(&(PF_R | PF_W).to_le_bytes());
        f[p1 + 8..p1 + 16].copy_from_slice(&dyn_off.to_le_bytes()); // p_offset
        f[p1 + 16..p1 + 24].copy_from_slice(&dyn_off.to_le_bytes()); // p_vaddr
        f[p1 + 24..p1 + 32].copy_from_slice(&dyn_off.to_le_bytes()); // p_paddr
        f[p1 + 32..p1 + 40].copy_from_slice(&dyn_len.to_le_bytes()); // p_filesz
        f[p1 + 40..p1 + 48].copy_from_slice(&dyn_len.to_le_bytes()); // p_memsz
        f[p1 + 48..p1 + 56].copy_from_slice(&8u64.to_le_bytes()); // p_align

        f[code_off as usize..(code_off + code_len) as usize].copy_from_slice(code);

        // Dynamic array: DT_RELA, DT_RELASZ, DT_RELAENT, DT_NULL.
        let d = dyn_off as usize;
        f[d..d + 8].copy_from_slice(&DT_RELA.to_le_bytes());
        f[d + 8..d + 16].copy_from_slice(&rela_off.to_le_bytes());
        f[d + 16..d + 24].copy_from_slice(&DT_RELASZ.to_le_bytes());
        f[d + 24..d + 32].copy_from_slice(&rela_len.to_le_bytes());
        f[d + 32..d + 40].copy_from_slice(&DT_RELAENT.to_le_bytes());
        f[d + 40..d + 48].copy_from_slice(&(RELA_LEN as u64).to_le_bytes());
        f[d + 48..d + 56].copy_from_slice(&DT_NULL.to_le_bytes());
        f[d + 56..d + 64].copy_from_slice(&0u64.to_le_bytes());

        // Rela entry: r_offset = reloc_target_off, r_info = relative_type
        // (r_sym == 0), r_addend.
        let r = rela_off as usize;
        f[r..r + 8].copy_from_slice(&reloc_target_off.to_le_bytes());
        f[r + 8..r + 16].copy_from_slice(&u64::from(relative_type).to_le_bytes());
        f[r + 16..r + 24].copy_from_slice(&r_addend.to_le_bytes());

        (f, code_off, reloc_target_off, r_addend)
    }

    #[test]
    fn rejects_non_elf() {
        let mut mem = GuestMemory::new(0x1_0000, 16 * PAGE_SIZE);
        let bytes = vec![b'x'; 128];
        assert!(matches!(
            load_static(&mut mem, &bytes, &spec()),
            Err(LoadError::NotElf)
        ));
    }

    #[test]
    fn loads_segment_and_reports_entry() {
        let vaddr = 0x1_0000u64;
        let code = 0xD400_0001u32.to_le_bytes(); // svc #0
        let elf = tiny_elf(EM_AARCH64, vaddr, &code);
        let mut mem = GuestMemory::new(vaddr, 128 * PAGE_SIZE);

        let img = load_static(&mut mem, &elf, &spec()).unwrap();

        let code_addr = vaddr + (EHDR_LEN + PHDR_LEN) as u64;
        assert_eq!(img.entry, code_addr);
        // The code is present at the entry and executable.
        assert_eq!(mem.read_u32(code_addr).unwrap(), 0xD400_0001);
        // Break is above the loaded image, page-aligned.
        assert!(img.program_break > code_addr);
        assert_eq!(img.program_break % PAGE_SIZE, 0);
    }

    #[test]
    fn stack_has_argc_argv_envp_and_auxv() {
        let vaddr = 0x1_0000u64;
        let elf = tiny_elf(EM_AARCH64, vaddr, &[0xD4, 0x00, 0x00, 0x01]);
        let mut mem = GuestMemory::new(vaddr, 128 * PAGE_SIZE);
        let img = load_static(&mut mem, &elf, &spec()).unwrap();
        let sp = img.stack_pointer;

        assert_eq!(sp % 16, 0, "sp must be 16-byte aligned");
        assert_eq!(mem.read_u64(sp).unwrap(), 2, "argc == 2");

        // argv[0] -> "prog"
        let argv0 = mem.read_u64(sp + 8).unwrap();
        assert_eq!(mem.read_cstr(argv0, 64).unwrap(), b"prog");
        // argv[1] -> "arg1", then NULL terminator.
        let argv1 = mem.read_u64(sp + 16).unwrap();
        assert_eq!(mem.read_cstr(argv1, 64).unwrap(), b"arg1");
        assert_eq!(mem.read_u64(sp + 24).unwrap(), 0, "argv NULL");

        // envp[0] -> "PATH=/bin", then NULL.
        let env0 = mem.read_u64(sp + 32).unwrap();
        assert_eq!(mem.read_cstr(env0, 64).unwrap(), b"PATH=/bin");
        assert_eq!(mem.read_u64(sp + 40).unwrap(), 0, "envp NULL");

        // Walk the auxv (starts after envp NULL) and find AT_ENTRY.
        let mut a = sp + 48;
        let mut found_entry = None;
        loop {
            let tag = mem.read_u64(a).unwrap();
            let val = mem.read_u64(a + 8).unwrap();
            if tag == AT_NULL {
                break;
            }
            if tag == AT_ENTRY {
                found_entry = Some(val);
            }
            a += 16;
        }
        assert_eq!(found_entry, Some(img.entry), "AT_ENTRY matches entry");
    }

    #[test]
    fn set_auxv_creds_rewrites_the_ids_and_at_secure() {
        let vaddr = 0x1_0000u64;
        let elf = tiny_elf(EM_AARCH64, vaddr, &[0xD4, 0x00, 0x00, 0x01]);
        let mut mem = GuestMemory::new(vaddr, 128 * PAGE_SIZE);
        let img = load_static(&mut mem, &elf, &spec()).unwrap();
        let sp = img.stack_pointer;
        let creds = AuxCreds {
            uid: 1000,
            euid: 0,
            gid: 100,
            egid: 50,
            secure: true,
        };
        assert!(set_auxv_creds(&mut mem, sp, 8, creds));
        let auxv = read_auxv(&mem, sp);
        let pairs: Vec<(u64, u64)> = auxv
            .chunks(16)
            .map(|c| {
                (
                    u64::from_le_bytes(c[..8].try_into().unwrap()),
                    u64::from_le_bytes(c[8..].try_into().unwrap()),
                )
            })
            .collect();
        let get = |t| pairs.iter().find(|p| p.0 == t).map(|p| p.1);
        assert_eq!(get(AT_UID), Some(1000));
        assert_eq!(get(AT_EUID), Some(0));
        assert_eq!(get(AT_GID), Some(100));
        assert_eq!(get(AT_EGID), Some(50));
        assert_eq!(get(AT_SECURE), Some(1));
        // The rest is untouched.
        assert_eq!(get(AT_PAGESZ), Some(PAGE_SIZE));
    }

    #[test]
    fn auxv_has_random_hwcap_platform_execfn_and_aligned_sp() {
        let vaddr = 0x1_0000u64;
        let elf = tiny_elf(EM_AARCH64, vaddr, &[0xD4, 0x00, 0x00, 0x01]);
        let mut mem = GuestMemory::new(vaddr, 128 * PAGE_SIZE);
        let img = load_static(&mut mem, &elf, &spec()).unwrap();
        let sp = img.stack_pointer;

        // ABI: sp is 16-byte aligned and argc sits at [sp].
        assert_eq!(sp % 16, 0, "sp must be 16-byte aligned");
        assert_eq!(mem.read_u64(sp).unwrap(), spec().argv.len() as u64);

        // argv[0]'s address, to check AT_EXECFN against below.
        let argv0 = mem.read_u64(sp + 8).unwrap();

        // Walk the auxv (starts right after argc/argv/envp and their NULs).
        let aux_start = sp + 8 * (1 + spec().argv.len() as u64 + 1 + spec().envp.len() as u64 + 1);
        let mut a = aux_start;
        let mut found_random = None;
        let mut found_pagesz = None;
        let mut found_phnum = None;
        let mut found_execfn = None;
        let mut found_hwcap = None;
        let mut found_platform = None;
        loop {
            let tag = mem.read_u64(a).unwrap();
            let val = mem.read_u64(a + 8).unwrap();
            if tag == AT_NULL {
                break;
            }
            match tag {
                AT_RANDOM => found_random = Some(val),
                AT_PAGESZ => found_pagesz = Some(val),
                AT_PHNUM => found_phnum = Some(val),
                AT_EXECFN => found_execfn = Some(val),
                AT_HWCAP => found_hwcap = Some(val),
                AT_PLATFORM => found_platform = Some(val),
                _ => {}
            }
            a += 16;
        }

        assert_eq!(found_pagesz, Some(PAGE_SIZE));
        assert_eq!(found_phnum, Some(1), "tiny_elf carries exactly one phdr");
        assert_eq!(found_execfn, Some(argv0), "AT_EXECFN points at argv[0]");

        let hwcap = found_hwcap.expect("AT_HWCAP present");
        assert_ne!(hwcap, 0, "AT_HWCAP must advertise some feature bits");

        // AT_RANDOM points at 16 readable bytes on the stack.
        let random_addr = found_random.expect("AT_RANDOM present");
        let random_bytes = mem.read_vec(random_addr, 16).unwrap();
        assert_eq!(random_bytes.len(), 16);

        // AT_PLATFORM points at the arch name string.
        let platform_addr = found_platform.expect("AT_PLATFORM present");
        assert_eq!(mem.read_cstr(platform_addr, 16).unwrap(), b"aarch64");
        // `read_auxv` (what /proc/self/auxv serves) captures the same vector,
        // through AT_NULL.
        let saved = read_auxv(&mem, sp);
        assert_eq!(
            saved,
            mem.read_vec(aux_start, (a + 16 - aux_start) as usize)
                .unwrap()
        );
        assert_eq!(
            hwcap,
            crate::vcpu::interpreter(crate::abi::Arch::Aarch64)
                .unwrap()
                .cpu_features()
                .hwcaps()
                .0
        );
    }

    /// The `(AT_HWCAP, AT_HWCAP2)` pair of a saved auxv.
    fn auxv_hwcaps(auxv: &[u8]) -> (u64, u64) {
        let word = |c: &[u8]| u64::from_le_bytes(c.try_into().unwrap());
        let mut out = (None, None);
        for pair in auxv.as_chunks::<16>().0 {
            match word(&pair[..8]) {
                AT_HWCAP => out.0 = Some(word(&pair[8..])),
                AT_HWCAP2 => out.1 = Some(word(&pair[8..])),
                _ => {}
            }
        }
        (out.0.unwrap(), out.1.unwrap())
    }

    /// Standalone loaders and the selected software CPU agree even
    /// when the migration model is requested.
    #[test]
    fn standalone_auxv_matches_software_cpu() {
        let vaddr = 0x1_0000u64;
        let elf = tiny_elf(EM_AARCH64, vaddr, &[0xD4, 0x00, 0x00, 0x01]);
        let mut mem = GuestMemory::new(vaddr, 128 * PAGE_SIZE);
        let img = load_static(&mut mem, &elf, &spec()).unwrap();
        let default = read_auxv(&mem, img.stack_pointer);
        let cpu = crate::vcpu::interpreter(crate::abi::Arch::Aarch64)
            .unwrap()
            .cpu_features();
        assert_eq!(auxv_hwcaps(&default), cpu.hwcaps());
        let mut mem = GuestMemory::new(vaddr, 128 * PAGE_SIZE);
        let img = load_static_for_cpu(&mut mem, &elf, &spec(), &cpu).unwrap();
        assert_eq!(read_auxv(&mem, img.stack_pointer), default);
    }

    /// A narrower backend CPU narrows an aarch64 program's hwcaps, and leaves
    /// x86-64's and a 32-bit ARM program's alone.
    #[test]
    fn the_cpu_named_sets_the_aarch64_hwcaps() {
        let narrow = CpuFeatures::new(0x410F_D0C0, 0x11, (1 << 16) | (2 << 20));
        let vaddr = 0x1_0000u64;
        let elf = tiny_elf(EM_AARCH64, vaddr, &[0xD4, 0x00, 0x00, 0x01]);
        let mut mem = GuestMemory::new(vaddr, 128 * PAGE_SIZE);
        let img = load_static_for_cpu(&mut mem, &elf, &spec(), &narrow).unwrap();
        let (hwcap, hwcap2) = auxv_hwcaps(&read_auxv(&mem, img.stack_pointer));
        assert_eq!((hwcap, hwcap2), narrow.hwcaps());
        assert_eq!(hwcap & (1 << 3), 0, "no AES");
        assert_eq!(hwcap2, 0);
        assert_eq!(arch_hints(EM_ARM, &narrow), compat_hwcaps(Abi32::Arm));
        assert_eq!(
            arch_hints(EM_X86_64, &narrow),
            (HWCAP_X86_64, HWCAP2_NONE, "x86_64")
        );
        assert_eq!(hwcaps(crate::abi::Arch::X86_64, &narrow), (HWCAP_X86_64, 0));
    }

    /// Where `load_static` puts a small static PIE in a region: halfway
    /// between its base and the stack reservation.
    fn loader_place(base: u64, size: u64) -> u64 {
        let top = base + size - stack_size(size);
        base + (top - base) / 2
    }

    #[test]
    fn static_pie_loads_relocates_and_biases_entry() {
        let code = 0xD400_0001u32.to_le_bytes(); // svc #0, content is irrelevant
        let (elf, entry_unbiased, reloc_target_off, r_addend) = tiny_pie_elf(EM_AARCH64, &code);

        // A region base unrelated to any vaddr baked into the file: proves
        // the bias, not a coincidence of matching numbers, drove the result.
        let region_base = 0x40_0000u64;
        let mut mem = GuestMemory::new(region_base, 128 * PAGE_SIZE);

        // (1) it loads without error.
        let img = load_static(&mut mem, &elf, &spec()).unwrap();

        // A static PIE is a loader to Linux: it goes halfway up the region
        // (between its base and the stack reservation), not at the base.
        let bias = loader_place(region_base, 128 * PAGE_SIZE);
        assert!(bias > region_base && bias.is_multiple_of(PAGE_SIZE));

        // (3) entry equals the biased entry.
        assert_eq!(img.entry, bias + entry_unbiased);

        // (2) the relocated word at base + r_offset equals base + r_addend.
        let relocated = mem.read_u64(bias + reloc_target_off).unwrap();
        assert_eq!(relocated, bias + r_addend);

        // Break accounts for the bias and is page-aligned.
        assert!(img.program_break > bias);
        assert_eq!(img.program_break % PAGE_SIZE, 0);

        // AT_ENTRY and AT_BASE in the built stack agree with the biased image.
        let sp = img.stack_pointer;
        let mut a = sp + 8 * (1 + spec().argv.len() as u64 + 1 + spec().envp.len() as u64 + 1);
        let mut found_entry = None;
        let mut found_base = None;
        loop {
            let tag = mem.read_u64(a).unwrap();
            let val = mem.read_u64(a + 8).unwrap();
            if tag == AT_NULL {
                break;
            }
            if tag == AT_ENTRY {
                found_entry = Some(val);
            }
            if tag == AT_BASE {
                found_base = Some(val);
            }
            a += 16;
        }
        assert_eq!(found_entry, Some(img.entry));
        assert_eq!(
            found_base,
            Some(0),
            "no separate interpreter for a static PIE"
        );
    }

    #[test]
    fn static_pie_relocates_on_x86_64_too() {
        let code = [0x90u8]; // nop, content is irrelevant
        let (elf, entry_unbiased, reloc_target_off, r_addend) = tiny_pie_elf(EM_X86_64, &code);
        let region_base = 0x80_0000u64;
        let mut mem = GuestMemory::new(region_base, 128 * PAGE_SIZE);

        let img = load_static(&mut mem, &elf, &spec()).unwrap();
        let bias = loader_place(region_base, 128 * PAGE_SIZE);

        assert_eq!(img.entry, bias + entry_unbiased);
        let relocated = mem.read_u64(bias + reloc_target_off).unwrap();
        assert_eq!(relocated, bias + r_addend);
    }

    #[test]
    fn et_exec_still_loads_with_zero_bias() {
        // Existing ET_EXEC behavior is untouched: the region base and the
        // file's own p_vaddr coincide, and img.entry lands exactly on the
        // link-time vaddr (bias == 0), not the region base plus vaddr.
        let vaddr = 0x1_0000u64;
        let code = 0xD400_0001u32.to_le_bytes();
        let elf = tiny_elf(EM_AARCH64, vaddr, &code);
        let mut mem = GuestMemory::new(vaddr, 128 * PAGE_SIZE);

        let img = load_static(&mut mem, &elf, &spec()).unwrap();

        let code_addr = vaddr + (EHDR_LEN + PHDR_LEN) as u64;
        assert_eq!(img.entry, code_addr, "ET_EXEC entry is unbiased");
    }

    /// A minimal static ELF32 (`ET_EXEC`, one RWX `PT_LOAD` covering the
    /// file), `code` after the headers, entry there (plus `entry_bit`, the
    /// Thumb bit of an ARM entry).
    fn tiny_elf32(machine: u16, e_flags: u32, vaddr: u32, code: &[u8], entry_bit: u32) -> Vec<u8> {
        const EHDR32_LEN: usize = 52;
        let code_off = (EHDR32_LEN + PHDR32_LEN) as u32;
        let total = code_off + code.len() as u32;
        let mut f = vec![0u8; EHDR32_LEN + PHDR32_LEN];
        f[0..4].copy_from_slice(&ELF_MAGIC);
        f[4] = ELFCLASS32;
        f[5] = ELFDATA2LSB;
        f[6] = 1;
        f[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
        f[18..20].copy_from_slice(&machine.to_le_bytes());
        f[20..24].copy_from_slice(&1u32.to_le_bytes());
        f[24..28].copy_from_slice(&(vaddr + code_off + entry_bit).to_le_bytes());
        f[28..32].copy_from_slice(&(EHDR32_LEN as u32).to_le_bytes()); // e_phoff
        f[36..40].copy_from_slice(&e_flags.to_le_bytes());
        f[40..42].copy_from_slice(&(EHDR32_LEN as u16).to_le_bytes());
        f[42..44].copy_from_slice(&(PHDR32_LEN as u16).to_le_bytes());
        f[44..46].copy_from_slice(&1u16.to_le_bytes());
        let p = EHDR32_LEN;
        f[p..p + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        f[p + 8..p + 12].copy_from_slice(&vaddr.to_le_bytes());
        f[p + 12..p + 16].copy_from_slice(&vaddr.to_le_bytes());
        f[p + 16..p + 20].copy_from_slice(&total.to_le_bytes());
        f[p + 20..p + 24].copy_from_slice(&total.to_le_bytes());
        f[p + 24..p + 28].copy_from_slice(&(PF_R | PF_W | PF_X).to_le_bytes());
        f[p + 28..p + 32].copy_from_slice(&(PAGE_SIZE as u32).to_le_bytes());
        f.extend_from_slice(code);
        f
    }

    /// `EF_ARM_EABI_VER5 | EF_ARM_ABI_FLOAT_HARD`, what an armhf toolchain
    /// writes.
    const ARMHF_FLAGS: u32 = 0x0500_0400;

    /// The auxv of a 32-bit program's initial stack, as (tag, value) pairs.
    fn auxv32(mem: &GuestMemory, sp: u64) -> Vec<(u64, u64)> {
        read_auxv_words(mem, sp, 4)
            .chunks(8)
            .map(|p| {
                (
                    u64::from(u32::from_le_bytes(p[..4].try_into().unwrap())),
                    u64::from(u32::from_le_bytes(p[4..].try_into().unwrap())),
                )
            })
            .collect()
    }

    #[test]
    fn arm_eabi_programs_load_as_aarch32_tasks() {
        // `svc #0` in Thumb, the entry's bit 0 set.
        let elf = tiny_elf32(EM_ARM, ARMHF_FLAGS, 0x1_0000, &[0x00, 0xdf], 1);
        assert_eq!(
            crate::abi::Arch::from_elf(&elf),
            Some(crate::abi::Arch::Aarch64)
        );
        assert_eq!(check(&elf, crate::abi::Arch::Aarch64), Ok(()));
        assert_eq!(
            check(&elf, crate::abi::Arch::X86_64),
            Err(LoadError::UnsupportedArch)
        );
        let mut mem = GuestMemory::with_default_layout(32 << 20);
        let img = load_static(&mut mem, &elf, &spec()).unwrap();
        assert_eq!(img.abi32, Some(Abi32::Arm));
        assert!(!img.compat32, "not an i386 program");
        assert!(!mem.ia32());
        assert!(mem.arm32(), "the memory's ARM mark");
        assert_eq!(mem.stack_top(), ARM_STACK_TOP);
        assert_eq!(img.entry, 0x1_0000 + 52 + 32 + 1, "the Thumb bit is kept");
        assert_eq!(img.stack_top, ARM_STACK_TOP);
        assert_eq!(ARM_STACK_TOP, 0xffff_0000);
        assert!(img.stack_pointer < ARM_STACK_TOP && img.stack_pointer.is_multiple_of(16));
        // 4-byte words: argc, argv, envp, auxv.
        let sp = img.stack_pointer;
        assert_eq!(mem.read_u32(sp).unwrap(), 2);
        let argv0 = u64::from(mem.read_u32(sp + 4).unwrap());
        assert_eq!(mem.read_cstr(argv0, 16).unwrap(), b"prog");
        let aux = auxv32(&mem, sp);
        let get = |t: u64| aux.iter().find(|&&(tag, _)| tag == t).map(|&(_, v)| v);
        assert_eq!(get(AT_HWCAP), Some(0x0027_b0d6));
        assert_eq!(get(AT_HWCAP), Some(compat_hwcaps(Abi32::Arm).0));
        assert_ne!(get(AT_HWCAP).unwrap() & (1 << 12), 0, "NEON");
        assert_eq!(get(AT_HWCAP).unwrap() & (1 << 20), 0, "no LPAE");
        assert_eq!(get(AT_HWCAP2), Some(0x1f), "aes pmull sha1 sha2 crc32");
        assert_eq!(get(AT_PAGESZ), Some(PAGE_SIZE));
        assert_eq!(get(AT_PHENT), Some(32));
        assert_eq!(get(AT_ENTRY), Some(img.entry));
        assert_eq!(get(33), None, "no AT_SYSINFO_EHDR: no 32-bit vDSO");
        let platform = get(AT_PLATFORM).unwrap();
        assert_eq!(mem.read_cstr(platform, 16).unwrap(), b"v8l");
        assert_eq!(aux.last(), Some(&(AT_NULL, 0)));
    }

    #[test]
    fn old_abi_and_big_endian_arm_programs_are_refused() {
        let oabi = tiny_elf32(EM_ARM, 0, 0x1_0000, &[0; 4], 0);
        assert_eq!(
            check(&oabi, crate::abi::Arch::Aarch64),
            Err(LoadError::UnsupportedArch)
        );
        let mut be = tiny_elf32(EM_ARM, ARMHF_FLAGS, 0x1_0000, &[0; 4], 0);
        be[5] = 2; // ELFDATA2MSB
        assert_eq!(
            check(&be, crate::abi::Arch::Aarch64),
            Err(LoadError::UnsupportedArch)
        );
        // An EABI version 4 soft-float (armel) one is fine, as on arm64.
        let eabi4 = tiny_elf32(EM_ARM, 0x0400_0000, 0x1_0000, &[0; 4], 0);
        assert_eq!(check(&eabi4, crate::abi::Arch::Aarch64), Ok(()));
    }

    #[test]
    fn i386_programs_still_load_as_ia32_ones() {
        let elf = tiny_elf32(EM_386, 0, 0x1_0000, &[0xcd, 0x80], 0);
        let mut mem = GuestMemory::with_default_layout(32 << 20);
        let img = load_static(&mut mem, &elf, &spec()).unwrap();
        assert!(img.compat32);
        assert_eq!(img.abi32, Some(Abi32::I386));
        assert!(mem.ia32());
        assert_eq!(img.stack_top, IA32_STACK_TOP);
        let aux = auxv32(&mem, img.stack_pointer);
        let get = |t: u64| aux.iter().find(|&&(tag, _)| tag == t).map(|&(_, v)| v);
        let cpu = crate::vcpu::interpreter(crate::abi::Arch::X86_64)
            .unwrap()
            .cpu_features();
        assert_eq!(get(AT_HWCAP), Some(cpu.x86_hwcaps().0));
        assert_eq!(get(33), mem.vdso32(), "the 32-bit vDSO");
        let platform = get(AT_PLATFORM).unwrap();
        assert_eq!(mem.read_cstr(platform, 16).unwrap(), b"i686");
    }
}
