//! Mach-O: the executable format of Darwin programs, as far as a kernel
//! loading one needs it.
//!
//! A file is either *thin* (one `mach_header_64` and its load commands) or
//! *fat* (a big-endian `fat_header` listing one thin image per CPU, each at
//! its own offset). The kernel picks the slice for the CPU it runs, maps its
//! `LC_SEGMENT_64`s and starts it at the entry its load commands name:
//! `LC_UNIXTHREAD` (a register state: a static program, or `dyld` itself)
//! or `LC_MAIN` (an offset into `__TEXT`, which only the dynamic linker named
//! by `LC_LOAD_DYLINKER` calls).
//!
//! The layouts are those of `<mach-o/loader.h>` and `<mach-o/fat.h>` as
//! published in Apple's open-source `cctools`/`xnu` headers; this is an
//! independent reader of them.

/// `MH_MAGIC_64`: a 64-bit thin image, in the file's (little-endian) order.
pub const MH_MAGIC_64: u32 = 0xfeed_facf;
/// `FAT_MAGIC`: a fat file with 32-bit offsets (stored big-endian).
pub const FAT_MAGIC: u32 = 0xcafe_babe;
/// `FAT_MAGIC_64`: a fat file with 64-bit offsets (stored big-endian).
pub const FAT_MAGIC_64: u32 = 0xcafe_babf;

/// `CPU_TYPE_ARM64` (`CPU_TYPE_ARM | CPU_ARCH_ABI64`).
pub const CPU_TYPE_ARM64: u32 = 0x0100_000c;
/// `CPU_TYPE_X86_64` (`CPU_TYPE_X86 | CPU_ARCH_ABI64`).
pub const CPU_TYPE_X86_64: u32 = 0x0100_0007;
/// `CPU_SUBTYPE_ARM64E`: arm64 with pointer authentication.
pub const CPU_SUBTYPE_ARM64E: u32 = 2;
/// The capability bits in a subtype's top byte (`CPU_SUBTYPE_MASK`), such
/// as arm64e's pointer-authentication ABI version.
pub const CPU_SUBTYPE_MASK: u32 = 0xff00_0000;

/// `MH_EXECUTE`: a program.
pub const MH_EXECUTE: u32 = 2;
/// `MH_DYLIB`: a shared library.
pub const MH_DYLIB: u32 = 6;
/// `MH_DYLINKER`: the dynamic linker (`/usr/lib/dyld`).
pub const MH_DYLINKER: u32 = 7;
/// `MH_PIE`: the program may be loaded at any address (it is slid).
pub const MH_PIE: u32 = 0x20_0000;

/// `LC_REQ_DYLD`: a load command the dynamic linker must understand.
pub const LC_REQ_DYLD: u32 = 0x8000_0000;
/// `LC_UNIXTHREAD`: the initial thread's register state.
pub const LC_UNIXTHREAD: u32 = 0x5;
/// `LC_LOAD_DYLINKER`: the dynamic linker to run the program with.
pub const LC_LOAD_DYLINKER: u32 = 0xe;
/// `LC_SEGMENT_64`: a range of the file mapped into memory.
pub const LC_SEGMENT_64: u32 = 0x19;
/// `LC_UUID`.
pub const LC_UUID: u32 = 0x1b;
/// `LC_MAIN`: the program's entry, as an offset into its `__TEXT`.
pub const LC_MAIN: u32 = 0x28 | LC_REQ_DYLD;

/// `ARM_THREAD_STATE64`, the `LC_UNIXTHREAD` flavor of an arm64 image.
const ARM_THREAD_STATE64: u32 = 6;
/// `x86_THREAD_STATE64`, the `LC_UNIXTHREAD` flavor of an x86-64 image.
const X86_THREAD_STATE64: u32 = 4;

/// `VM_PROT_READ`/`WRITE`/`EXECUTE`: a segment's protection bits, the same
/// values as nixvm's [`Prot`](crate::vcpu::mem::Prot).
pub const VM_PROT_READ: u32 = 1;
/// See [`VM_PROT_READ`].
pub const VM_PROT_WRITE: u32 = 2;
/// See [`VM_PROT_READ`].
pub const VM_PROT_EXECUTE: u32 = 4;

/// A CPU a Mach-O slice is built for, as far as nixvm tells them apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cpu {
    /// arm64 without pointer authentication (`CPU_SUBTYPE_ARM64_ALL`,
    /// `_V8`).
    Arm64,
    /// arm64e: arm64 code that signs and authenticates pointers (Apple's
    /// own binaries and the system shared cache are built this way).
    Arm64e,
    /// x86-64.
    X86_64,
}

impl Cpu {
    /// The CPU of a `cputype`/`cpusubtype` pair, if nixvm knows it.
    #[must_use]
    pub const fn from_header(cputype: u32, cpusubtype: u32) -> Option<Self> {
        match cputype {
            CPU_TYPE_ARM64 => match cpusubtype & !CPU_SUBTYPE_MASK {
                CPU_SUBTYPE_ARM64E => Some(Self::Arm64e),
                // `_ALL` and `_V8`. Other subtypes are newer ABIs (macOS 27's
                // dyld carries one, built for CPUs with features this one may
                // lack): not run.
                0 | 1 => Some(Self::Arm64),
                _ => None,
            },
            CPU_TYPE_X86_64 => Some(Self::X86_64),
            _ => None,
        }
    }

    /// The guest architecture whose CPU runs it.
    #[must_use]
    pub const fn arch(self) -> crate::abi::Arch {
        match self {
            Self::Arm64 | Self::Arm64e => crate::abi::Arch::Aarch64,
            Self::X86_64 => crate::abi::Arch::X86_64,
        }
    }

    /// The name `lipo`/`file` use for it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Arm64 => "arm64",
            Self::Arm64e => "arm64e",
            Self::X86_64 => "x86_64",
        }
    }
}

/// Why a file isn't a Mach-O image nixvm can load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MachoError {
    /// Neither a thin 64-bit image nor a fat file.
    NotMachO,
    /// The headers or load commands run past the end of the file.
    Truncated,
    /// A header or load command that makes no sense.
    Malformed(&'static str),
    /// A fat file without a slice for the CPU; lists the slices it has.
    NoSlice(String),
    /// A slice for a CPU nixvm doesn't run.
    UnsupportedCpu(u32, u32),
}

impl core::fmt::Display for MachoError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotMachO => write!(f, "not a Mach-O file"),
            Self::Truncated => write!(f, "Mach-O file is truncated"),
            Self::Malformed(m) => write!(f, "malformed Mach-O: {m}"),
            Self::NoSlice(have) => write!(f, "no slice for this CPU (the file has: {have})"),
            Self::UnsupportedCpu(t, s) => {
                write!(f, "unsupported Mach-O CPU (type {t:#x}, subtype {s:#x})")
            }
        }
    }
}

impl std::error::Error for MachoError {}

fn le32(b: &[u8], off: usize) -> Result<u32, MachoError> {
    b.get(off..off + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .ok_or(MachoError::Truncated)
}

fn le64(b: &[u8], off: usize) -> Result<u64, MachoError> {
    b.get(off..off + 8)
        .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
        .ok_or(MachoError::Truncated)
}

fn be32(b: &[u8], off: usize) -> Result<u32, MachoError> {
    b.get(off..off + 4)
        .map(|s| u32::from_be_bytes(s.try_into().unwrap()))
        .ok_or(MachoError::Truncated)
}

fn be64(b: &[u8], off: usize) -> Result<u64, MachoError> {
    b.get(off..off + 8)
        .map(|s| u64::from_be_bytes(s.try_into().unwrap()))
        .ok_or(MachoError::Truncated)
}

/// A fat file lists at most this many slices; more is taken for something
/// else (a Java class file shares `0xcafebabe`, its version where the count
/// would be — 45 and up).
const MAX_FAT_ARCHS: u32 = 32;

/// Whether `bytes` starts like a Mach-O file nixvm reads: a thin 64-bit
/// image or a fat file. Cheap: only the magic (and a fat file's count).
#[must_use]
pub fn is_macho(bytes: &[u8]) -> bool {
    match le32(bytes, 0) {
        Ok(MH_MAGIC_64) => true,
        Ok(_) => {
            matches!(be32(bytes, 0), Ok(FAT_MAGIC | FAT_MAGIC_64))
                && be32(bytes, 4).is_ok_and(|n| (1..=MAX_FAT_ARCHS).contains(&n))
        }
        Err(_) => false,
    }
}

/// One thin image inside a file: the whole file when it is thin.
#[derive(Debug, Clone, Copy)]
pub struct Slice<'a> {
    /// `cputype`.
    pub cputype: u32,
    /// `cpusubtype`.
    pub cpusubtype: u32,
    /// Its offset in the file (0 for a thin file).
    pub offset: u64,
    /// The thin image's bytes.
    pub data: &'a [u8],
}

impl Slice<'_> {
    /// The CPU it is built for, if nixvm knows it.
    #[must_use]
    pub const fn cpu(&self) -> Option<Cpu> {
        Cpu::from_header(self.cputype, self.cpusubtype)
    }
}

/// Every thin image in `bytes`.
///
/// # Errors
/// [`MachoError::NotMachO`] for anything else, [`MachoError::Truncated`]
/// when a slice lies outside the file.
pub fn slices(bytes: &[u8]) -> Result<Vec<Slice<'_>>, MachoError> {
    if le32(bytes, 0)? == MH_MAGIC_64 {
        return Ok(vec![Slice {
            cputype: le32(bytes, 4)?,
            cpusubtype: le32(bytes, 8)?,
            offset: 0,
            data: bytes,
        }]);
    }
    let wide = match be32(bytes, 0)? {
        FAT_MAGIC => false,
        FAT_MAGIC_64 => true,
        _ => return Err(MachoError::NotMachO),
    };
    let n = be32(bytes, 4)?;
    if !(1..=MAX_FAT_ARCHS).contains(&n) {
        return Err(MachoError::NotMachO);
    }
    let entry = if wide { 32 } else { 20 };
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n as usize {
        let at = 8 + i * entry;
        let cputype = be32(bytes, at)?;
        let cpusubtype = be32(bytes, at + 4)?;
        let (offset, size) = if wide {
            (be64(bytes, at + 8)?, be64(bytes, at + 16)?)
        } else {
            (
                u64::from(be32(bytes, at + 8)?),
                u64::from(be32(bytes, at + 12)?),
            )
        };
        let end = offset.checked_add(size).ok_or(MachoError::Truncated)?;
        let data = usize::try_from(offset)
            .ok()
            .zip(usize::try_from(end).ok())
            .and_then(|(o, e)| bytes.get(o..e))
            .ok_or(MachoError::Truncated)?;
        out.push(Slice {
            cputype,
            cpusubtype,
            offset,
            data,
        });
    }
    Ok(out)
}

/// The slice to run on a CPU that runs `accept` (in order of preference):
/// the first CPU in `accept` the file has a slice for.
///
/// # Errors
/// [`MachoError::NoSlice`] naming what the file has, what [`slices`] fails
/// with, or [`MachoError::Malformed`] for a slice that isn't built for the
/// CPU the fat header names.
pub fn select<'a>(bytes: &'a [u8], accept: &[Cpu]) -> Result<Slice<'a>, MachoError> {
    let all = slices(bytes)?;
    for want in accept {
        if let Some(s) = all.iter().find(|s| s.cpu() == Some(*want)) {
            // A fat header can say anything of its slices: the one picked
            // must itself be built for that CPU, or an image of another
            // architecture would be loaded as this one's.
            let own = le32(s.data, 4).and_then(|t| Ok(Cpu::from_header(t, le32(s.data, 8)?)));
            if own != Ok(Some(*want)) {
                return Err(MachoError::Malformed(
                    "a slice built for another CPU than the fat header names",
                ));
            }
            return Ok(*s);
        }
    }
    let have: Vec<String> = all
        .iter()
        .map(|s| match s.cpu() {
            Some(c) => c.as_str().to_string(),
            None => format!("cpu {:#x}/{:#x}", s.cputype, s.cpusubtype),
        })
        .collect();
    Err(MachoError::NoSlice(have.join(", ")))
}

/// An `LC_SEGMENT_64`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// `segname`, such as `__TEXT`.
    pub name: String,
    /// Where it goes (before any slide).
    pub vmaddr: u64,
    /// How much address space it takes.
    pub vmsize: u64,
    /// Where its bytes are in the slice.
    pub fileoff: u64,
    /// How many bytes come from the file (the rest is zero-filled).
    pub filesize: u64,
    /// The most protection it may ever have (`VM_PROT_*`).
    pub maxprot: u32,
    /// The protection it starts with.
    pub initprot: u32,
}

impl Segment {
    /// `__PAGEZERO` and its like: address space reserved inaccessible, with
    /// nothing from the file — not mapped.
    #[must_use]
    pub const fn is_reservation(&self) -> bool {
        self.initprot == 0 && self.maxprot == 0 && self.filesize == 0
    }
}

/// Where a program starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Entry {
    /// `LC_MAIN`: `main` at `entryoff` bytes into the image (from its
    /// `mach_header`), called by the dynamic linker.
    Main {
        /// Offset of the entry point from the image's start.
        entryoff: u64,
        /// The main thread's requested stack size (0: the default).
        stacksize: u64,
    },
    /// `LC_UNIXTHREAD`: the kernel starts the thread at `pc` (before any
    /// slide).
    Thread {
        /// The initial program counter.
        pc: u64,
        /// The initial stack pointer, when the image asks for one (0: the
        /// kernel's stack).
        sp: u64,
    },
}

/// A parsed thin 64-bit Mach-O image.
#[derive(Debug, Clone)]
pub struct MachO<'a> {
    /// The image's bytes (the slice, not the whole fat file).
    pub data: &'a [u8],
    /// The CPU it is for.
    pub cpu: Cpu,
    /// `filetype`: [`MH_EXECUTE`], [`MH_DYLINKER`], …
    pub filetype: u32,
    /// `flags` (`MH_PIE`, …).
    pub flags: u32,
    /// Its `LC_SEGMENT_64`s, in order.
    pub segments: Vec<Segment>,
    /// Its entry point, if it names one.
    pub entry: Option<Entry>,
    /// The dynamic linker `LC_LOAD_DYLINKER` names.
    pub dylinker: Option<String>,
}

impl<'a> MachO<'a> {
    /// Parse a thin image (a [`Slice`]'s data).
    ///
    /// # Errors
    /// What is wrong with it: not a 64-bit image, a CPU nixvm doesn't run,
    /// or load commands that are truncated or inconsistent.
    pub fn parse(data: &'a [u8]) -> Result<Self, MachoError> {
        if le32(data, 0)? != MH_MAGIC_64 {
            return Err(MachoError::NotMachO);
        }
        let cputype = le32(data, 4)?;
        let cpusubtype = le32(data, 8)?;
        let cpu = Cpu::from_header(cputype, cpusubtype)
            .ok_or(MachoError::UnsupportedCpu(cputype, cpusubtype))?;
        let filetype = le32(data, 12)?;
        let ncmds = le32(data, 16)?;
        let sizeofcmds = le32(data, 20)? as usize;
        let flags = le32(data, 24)?;
        const HEADER: usize = 32;
        if data.len() < HEADER + sizeofcmds {
            return Err(MachoError::Truncated);
        }
        let mut out = Self {
            data,
            cpu,
            filetype,
            flags,
            segments: Vec::new(),
            entry: None,
            dylinker: None,
        };
        let mut at = HEADER;
        let end = HEADER + sizeofcmds;
        for _ in 0..ncmds {
            if at + 8 > end {
                return Err(MachoError::Malformed("load commands overrun sizeofcmds"));
            }
            let cmd = le32(data, at)?;
            let size = le32(data, at + 4)? as usize;
            if size < 8 || at + size > end {
                return Err(MachoError::Malformed("a load command's size"));
            }
            let lc = &data[at..at + size];
            match cmd {
                LC_SEGMENT_64 => out.segments.push(parse_segment(lc)?),
                LC_MAIN => {
                    if out.entry.is_some() {
                        return Err(MachoError::Malformed("more than one entry point"));
                    }
                    out.entry = Some(Entry::Main {
                        entryoff: le64(lc, 8)?,
                        stacksize: le64(lc, 16)?,
                    });
                }
                LC_UNIXTHREAD => {
                    if out.entry.is_some() {
                        return Err(MachoError::Malformed("more than one entry point"));
                    }
                    out.entry = Some(parse_thread(lc, cpu)?);
                }
                LC_LOAD_DYLINKER => {
                    let off = le32(lc, 8)? as usize;
                    let name = lc
                        .get(off..)
                        .ok_or(MachoError::Malformed("LC_LOAD_DYLINKER name offset"))?;
                    let name = name.split(|&b| b == 0).next().unwrap_or_default();
                    out.dylinker = Some(String::from_utf8_lossy(name).into_owned());
                }
                _ => {}
            }
            at += size;
        }
        Ok(out)
    }

    /// Whether it may be loaded anywhere (`MH_PIE`, or a dynamic linker,
    /// which always is).
    #[must_use]
    pub const fn is_pie(&self) -> bool {
        self.flags & MH_PIE != 0 || self.filetype == MH_DYLINKER
    }

    /// The segments that are mapped (all but reservations like
    /// `__PAGEZERO`).
    pub fn mapped_segments(&self) -> impl Iterator<Item = &Segment> {
        self.segments.iter().filter(|s| !s.is_reservation())
    }

    /// The address range its mapped segments span, before any slide:
    /// `(lowest vmaddr, highest end)`.
    #[must_use]
    pub fn span(&self) -> Option<(u64, u64)> {
        let lo = self.mapped_segments().map(|s| s.vmaddr).min()?;
        let hi = self
            .mapped_segments()
            .map(|s| s.vmaddr.saturating_add(s.vmsize))
            .max()?;
        Some((lo, hi))
    }

    /// Where its `mach_header` lands, before any slide: the segment that
    /// maps file offset 0 (`__TEXT`).
    #[must_use]
    pub fn header_vmaddr(&self) -> Option<u64> {
        self.mapped_segments()
            .find(|s| s.fileoff == 0 && s.filesize > 0)
            .map(|s| s.vmaddr)
    }
}

fn parse_segment(lc: &[u8]) -> Result<Segment, MachoError> {
    if lc.len() < 72 {
        return Err(MachoError::Malformed("LC_SEGMENT_64 too short"));
    }
    let name = lc[8..24].split(|&b| b == 0).next().unwrap_or_default();
    let seg = Segment {
        name: String::from_utf8_lossy(name).into_owned(),
        vmaddr: le64(lc, 24)?,
        vmsize: le64(lc, 32)?,
        fileoff: le64(lc, 40)?,
        filesize: le64(lc, 48)?,
        maxprot: le32(lc, 56)?,
        initprot: le32(lc, 60)?,
    };
    if seg.vmaddr.checked_add(seg.vmsize).is_none() {
        return Err(MachoError::Malformed("a segment wraps the address space"));
    }
    if seg.filesize > seg.vmsize && seg.vmsize != 0 {
        return Err(MachoError::Malformed(
            "a segment's filesize exceeds its vmsize",
        ));
    }
    Ok(seg)
}

/// An `LC_UNIXTHREAD`'s entry: the pc (and sp) of its thread state, whose
/// flavor must be the CPU's.
fn parse_thread(lc: &[u8], cpu: Cpu) -> Result<Entry, MachoError> {
    let flavor = le32(lc, 8)?;
    let state = lc.get(16..).ok_or(MachoError::Truncated)?;
    match (cpu, flavor) {
        // x0-x28, fp, lr, sp, pc, cpsr.
        (Cpu::Arm64 | Cpu::Arm64e, ARM_THREAD_STATE64) => Ok(Entry::Thread {
            pc: le64(state, 32 * 8)?,
            sp: le64(state, 31 * 8)?,
        }),
        // rax rbx rcx rdx rdi rsi rbp rsp r8-r15 rip …
        (Cpu::X86_64, X86_THREAD_STATE64) => Ok(Entry::Thread {
            pc: le64(state, 16 * 8)?,
            sp: le64(state, 7 * 8)?,
        }),
        _ => Err(MachoError::Malformed(
            "LC_UNIXTHREAD of another CPU's flavor",
        )),
    }
}

/// Build Mach-O images in memory, for tests (here and in the kernel): a
/// header, segments with their bytes, and an entry.
#[cfg(test)]
pub(crate) mod build {
    use super::*;

    /// One segment to emit: its name, address, protection and bytes
    /// (`vmsize` is at least the bytes' length, rounded to 16 KiB).
    pub(crate) struct Seg<'b> {
        pub name: &'b str,
        pub vmaddr: u64,
        pub vmsize: u64,
        pub prot: u32,
        pub bytes: &'b [u8],
    }

    /// The entry to emit.
    pub(crate) enum Start<'b> {
        /// `LC_UNIXTHREAD` with this pc.
        Thread(u64),
        /// `LC_MAIN` at this offset, with `LC_LOAD_DYLINKER` naming this.
        Main(u64, &'b str),
    }

    fn put32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }

    fn put64(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_le_bytes());
    }

    /// An arm64 image of `filetype`: `__PAGEZERO` when `pagezero`, then the
    /// segments, the first of which holds the header and load commands
    /// (its bytes follow them at file offset 0x1000).
    pub(crate) fn image(
        filetype: u32,
        pagezero: bool,
        segs: &[Seg<'_>],
        start: &Start<'_>,
    ) -> Vec<u8> {
        image_for(false, filetype, pagezero, segs, start)
    }

    /// [`image`] for x86-64: 4 KiB pages, and an `LC_UNIXTHREAD` holding an
    /// `x86_THREAD_STATE64`.
    pub(crate) fn image_x86(
        filetype: u32,
        pagezero: bool,
        segs: &[Seg<'_>],
        start: &Start<'_>,
    ) -> Vec<u8> {
        image_for(true, filetype, pagezero, segs, start)
    }

    fn image_for(
        x86: bool,
        filetype: u32,
        pagezero: bool,
        segs: &[Seg<'_>],
        start: &Start<'_>,
    ) -> Vec<u8> {
        let page = if x86 { 0x1000 } else { 0x4000 };
        let mut cmds = Vec::new();
        let mut n = 0u32;
        if pagezero {
            put32(&mut cmds, LC_SEGMENT_64);
            put32(&mut cmds, 72);
            cmds.extend_from_slice(b"__PAGEZERO\0\0\0\0\0\0");
            put64(&mut cmds, 0);
            put64(&mut cmds, segs[0].vmaddr);
            put64(&mut cmds, 0);
            put64(&mut cmds, 0);
            put32(&mut cmds, 0);
            put32(&mut cmds, 0);
            put32(&mut cmds, 0);
            put32(&mut cmds, 0);
            n += 1;
        }
        // File layout: page 0 = header + commands; then each segment's bytes
        // at 0x1000-aligned offsets (the first segment maps from offset 0 and
        // so also covers the header).
        let mut offs = Vec::new();
        let mut off = 0x1000u64;
        for s in segs {
            offs.push(off);
            off += (s.bytes.len() as u64).div_ceil(0x1000).max(1) * 0x1000;
        }
        for (i, s) in segs.iter().enumerate() {
            let (fileoff, filesize) = if i == 0 {
                (0, offs[0] + s.bytes.len() as u64)
            } else {
                (offs[i], s.bytes.len() as u64)
            };
            put32(&mut cmds, LC_SEGMENT_64);
            put32(&mut cmds, 72);
            let mut name = [0u8; 16];
            name[..s.name.len()].copy_from_slice(s.name.as_bytes());
            cmds.extend_from_slice(&name);
            put64(&mut cmds, s.vmaddr);
            put64(&mut cmds, s.vmsize.max(filesize.div_ceil(page) * page));
            put64(&mut cmds, fileoff);
            put64(&mut cmds, filesize);
            put32(&mut cmds, s.prot);
            put32(&mut cmds, s.prot);
            put32(&mut cmds, 0);
            put32(&mut cmds, 0);
            n += 1;
        }
        match start {
            // rax … r15, then rip: the seventeenth of 21 words.
            Start::Thread(pc) if x86 => {
                put32(&mut cmds, LC_UNIXTHREAD);
                put32(&mut cmds, 16 + 42 * 4);
                put32(&mut cmds, X86_THREAD_STATE64);
                put32(&mut cmds, 42);
                for i in 0..21u64 {
                    put64(&mut cmds, if i == 16 { *pc } else { 0 });
                }
                n += 1;
            }
            Start::Thread(pc) => {
                put32(&mut cmds, LC_UNIXTHREAD);
                put32(&mut cmds, 16 + 68 * 4);
                put32(&mut cmds, ARM_THREAD_STATE64);
                put32(&mut cmds, 68);
                for i in 0..34u64 {
                    put64(&mut cmds, if i == 32 { *pc } else { 0 });
                }
                n += 1;
            }
            Start::Main(entryoff, dyld) => {
                put32(&mut cmds, LC_MAIN);
                put32(&mut cmds, 24);
                put64(&mut cmds, *entryoff);
                put64(&mut cmds, 0);
                let len = (12 + dyld.len() + 1).div_ceil(8) * 8;
                put32(&mut cmds, LC_LOAD_DYLINKER);
                put32(&mut cmds, len as u32);
                put32(&mut cmds, 12);
                cmds.extend_from_slice(dyld.as_bytes());
                cmds.resize(cmds.len() + len - 12 - dyld.len(), 0);
                n += 2;
            }
        }
        let mut out = Vec::new();
        put32(&mut out, MH_MAGIC_64);
        put32(&mut out, if x86 { CPU_TYPE_X86_64 } else { CPU_TYPE_ARM64 });
        put32(&mut out, if x86 { 3 } else { 0 });
        put32(&mut out, filetype);
        put32(&mut out, n);
        put32(&mut out, cmds.len() as u32);
        put32(&mut out, 0); // flags
        put32(&mut out, 0); // reserved
        out.extend_from_slice(&cmds);
        assert!(out.len() <= 0x1000, "load commands overflow the first page");
        for (i, s) in segs.iter().enumerate() {
            out.resize(offs[i] as usize, 0);
            out.extend_from_slice(s.bytes);
        }
        out
    }

    /// A fat file of `thin` images, each with its CPU type/subtype.
    pub(crate) fn fat(thin: &[(u32, u32, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&FAT_MAGIC.to_be_bytes());
        out.extend_from_slice(&(thin.len() as u32).to_be_bytes());
        let mut off = 0x4000u32;
        let mut body = Vec::new();
        for (t, s, data) in thin {
            out.extend_from_slice(&t.to_be_bytes());
            out.extend_from_slice(&s.to_be_bytes());
            out.extend_from_slice(&off.to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(&14u32.to_be_bytes());
            body.push((off, *data));
            off += (data.len() as u32).div_ceil(0x4000) * 0x4000;
        }
        for (o, d) in body {
            out.resize(o as usize, 0);
            out.extend_from_slice(d);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::build::*;
    use super::*;

    fn exe() -> Vec<u8> {
        image(
            MH_EXECUTE,
            true,
            &[Seg {
                name: "__TEXT",
                vmaddr: 0x1_0000_0000,
                vmsize: 0,
                prot: VM_PROT_READ | VM_PROT_EXECUTE,
                bytes: &[0x1f, 0x20, 0x03, 0xd5],
            }],
            &Start::Main(0x1000, "/usr/lib/dyld"),
        )
    }

    #[test]
    fn a_thin_program_parses() {
        let f = exe();
        assert!(is_macho(&f));
        let m = MachO::parse(&f).unwrap();
        assert_eq!(m.cpu, Cpu::Arm64);
        assert_eq!(m.filetype, MH_EXECUTE);
        assert_eq!(m.segments.len(), 2);
        assert!(m.segments[0].is_reservation());
        assert_eq!(m.segments[1].name, "__TEXT");
        assert_eq!(m.header_vmaddr(), Some(0x1_0000_0000));
        assert_eq!(
            m.entry,
            Some(Entry::Main {
                entryoff: 0x1000,
                stacksize: 0
            })
        );
        assert_eq!(m.dylinker.as_deref(), Some("/usr/lib/dyld"));
        assert_eq!(m.span(), Some((0x1_0000_0000, 0x1_0000_4000)));
    }

    #[test]
    fn a_thread_entry_reads_the_pc() {
        let f = image(
            MH_DYLINKER,
            false,
            &[Seg {
                name: "__TEXT",
                vmaddr: 0,
                vmsize: 0,
                prot: 5,
                bytes: &[0; 4],
            }],
            &Start::Thread(0x1000),
        );
        let m = MachO::parse(&f).unwrap();
        assert_eq!(m.entry, Some(Entry::Thread { pc: 0x1000, sp: 0 }));
        assert!(m.is_pie());
        assert_eq!(m.dylinker, None);
    }

    #[test]
    fn a_fat_file_picks_the_preferred_slice() {
        let thin = exe();
        let mut e = thin.clone();
        e[8..12].copy_from_slice(&(CPU_SUBTYPE_ARM64E | 0x8000_0000).to_le_bytes());
        let mut x = thin.clone();
        x[4..8].copy_from_slice(&CPU_TYPE_X86_64.to_le_bytes());
        let fat = fat(&[
            (CPU_TYPE_X86_64, 3, &x),
            (CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64E | 0x8000_0000, &e),
            (CPU_TYPE_ARM64, 0, &thin),
        ]);
        assert!(is_macho(&fat));
        assert_eq!(slices(&fat).unwrap().len(), 3);
        let s = select(&fat, &[Cpu::Arm64, Cpu::Arm64e]).unwrap();
        assert_eq!(s.cpu(), Some(Cpu::Arm64));
        assert_eq!(s.data, &thin[..]);
        let s = select(&fat, &[Cpu::Arm64e]).unwrap();
        assert_eq!(MachO::parse(s.data).unwrap().cpu, Cpu::Arm64e);
        let only_x = super::build::fat(&[(CPU_TYPE_X86_64, 3, &x)]);
        assert_eq!(
            select(&only_x, &[Cpu::Arm64]).unwrap_err(),
            MachoError::NoSlice("x86_64".into())
        );
    }

    #[test]
    fn other_files_are_not_macho() {
        assert!(!is_macho(b"\x7fELF\x02\x01\x01\0"));
        // A Java class file: 0xcafebabe, then its version (52 = Java 8).
        assert!(!is_macho(&[0xca, 0xfe, 0xba, 0xbe, 0, 0, 0, 52]));
        assert!(!is_macho(b"#!"));
        assert_eq!(MachO::parse(b"\x7fELF").unwrap_err(), MachoError::NotMachO);
        assert_eq!(MachO::parse(b"\xcf").unwrap_err(), MachoError::Truncated);
        let mut f = exe();
        f[20..24].copy_from_slice(&0x10_0000u32.to_le_bytes()); // sizeofcmds
        assert_eq!(MachO::parse(&f).unwrap_err(), MachoError::Truncated);
    }
}
