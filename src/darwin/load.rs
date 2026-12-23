//! Loading a Darwin program: what XNU's `exec_mach_imgact` does before the
//! first instruction runs.
//!
//! The program's segments are mapped at their addresses (no ASLR slide: a
//! program runs as with `_POSIX_SPAWN_DISABLE_ASLR`), the dynamic linker it
//! names (`LC_LOAD_DYLINKER`, `/usr/lib/dyld`) is mapped just above it —
//! slid, as XNU always slides it — and the thread starts at the dynamic
//! linker's `LC_UNIXTHREAD` pc, or at the program's own when it is static.
//!
//! # The stack
//!
//! The kernel hands `dyld` (`__dyld_start`) this, at `sp`, 16-byte aligned:
//!
//! ```text
//! sp ->  mach_header *   the program's header (only when a dyld runs)
//!        argc
//!        argv[0..argc]   NULL-terminated
//!        envp[..]        NULL-terminated
//!        apple[..]       NULL-terminated: "executable_path=…", "ptr_munge=…",
//!                        "main_stack=…", "stack_guard=…", "malloc_entropy=…",
//!                        "th_port=…" (and "arm64e_abi=os" for arm64e)
//!        … the strings, at the top of the stack
//! ```
//!
//! # The commpage
//!
//! A read-only page at a fixed address ([`COMMPAGE_ARM64`]) that libSystem
//! reads instead of making system calls: the CPU's capabilities and count,
//! the page size, the cache line size, the memory size, and the time base.
//! nixvm fills the fields libSystem reads at startup; its user time base is
//! off, so `mach_absolute_time` traps (`-3`), which nixvm answers in
//! nanoseconds ([`crate::darwin::TIMEBASE`]).
//!
//! An x86-64 program's is elsewhere, laid out differently, and holds the
//! clock `mach_absolute_time` reads without a trap: see
//! [`super::commpage_x86`]. Its pages are 4 KiB ([`page_size`]).

use super::macho::{Cpu, Entry, MH_DYLINKER, MH_EXECUTE, MachO, MachoError};
use crate::loader::{LoadedImage, ProcessSpec};
use crate::vcpu::mem::{GuestMemory, MemError, PAGE_SIZE, Prot};

/// Where the arm64 commpage is (`_COMM_PAGE64_BASE_ADDRESS`).
pub const COMMPAGE_ARM64: u64 = 0x0000_000F_FFFF_C000;
/// The read-only commpage (`_COMM_PAGE64_RO_ADDRESS`).
pub const COMMPAGE_RO_ARM64: u64 = 0x0000_000F_FFFF_4000;
/// Its length: one 16 KiB Darwin page.
pub const COMMPAGE_LEN: u64 = 0x4000;
/// Darwin/arm64's page size (16 KiB), which the commpage reports and
/// segments are aligned to.
pub const DARWIN_PAGE: u64 = 0x4000;
/// Darwin/x86-64's page size (4 KiB).
pub const DARWIN_PAGE_X86: u64 = 0x1000;

/// The page size a Darwin task of `arch` is told (`hw.pagesize`,
/// `vm_page_size`, the commpage's page shift) and its mappings are aligned
/// to: 16 KiB on arm64, 4 KiB on x86-64.
#[must_use]
pub const fn page_size(arch: crate::abi::Arch) -> u64 {
    match arch {
        crate::abi::Arch::Aarch64 => DARWIN_PAGE,
        crate::abi::Arch::X86_64 => DARWIN_PAGE_X86,
    }
}
/// The shared region: where the dyld shared cache is mapped, from
/// `SHARED_REGION_BASE_ARM64`. Kept free of anything else. 8 GiB: XNU's
/// `SHARED_REGION_SIZE_ARM64` says 6, but a macOS 26 cache spans 7.2 (its
/// header's `sharedRegionSize`) plus up to 512 MiB of slide.
pub const SHARED_REGION_ARM64: (u64, u64) = (0x1_8000_0000, 0x2_0000_0000);
/// x86-64's (`SHARED_REGION_BASE_X86_64`, `SHARED_REGION_SIZE_X86_64`):
/// just under the commpage, far above what nixvm's address space spans
/// today (docs/darwin.md).
pub const SHARED_REGION_X86_64: (u64, u64) = (0x7FF8_0000_0000, 0x7_FE00_0000);
/// The main thread's stack reservation (`DFLSSIZ`, 8 MiB); only the top is
/// mapped up front, the rest grows on demand.
const STACK_SIZE: u64 = 8 * 1024 * 1024;
/// How much of it is mapped up front.
const STACK_MAPPED: u64 = 256 * 1024;

/// The Mach port name of a task's own task port, which `task_self_trap`
/// answers and `th_port=` / `mach_task_self_` hold. (Any name works; this
/// is the one XNU's first allocation gives.)
pub const TASK_SELF_NAME: u32 = 0x103;
/// The name of the main thread's thread port.
pub const THREAD_SELF_NAME: u32 = 0x203;
/// The name of the host port (`host_self_trap`).
pub const HOST_SELF_NAME: u32 = 0x303;

/// Why a Darwin program couldn't be loaded.
#[derive(Debug)]
pub enum LoadError {
    /// The file (or the dynamic linker) isn't a usable Mach-O image.
    Macho(MachoError),
    /// Something the loader doesn't handle (yet).
    Unsupported(String),
    /// Guest memory refused a mapping.
    Mem(MemError),
}

impl core::fmt::Display for LoadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Macho(e) => write!(f, "{e}"),
            Self::Unsupported(w) => write!(f, "{w}"),
            Self::Mem(e) => write!(f, "guest memory: {e:?}"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<MachoError> for LoadError {
    fn from(e: MachoError) -> Self {
        Self::Macho(e)
    }
}

impl From<MemError> for LoadError {
    fn from(e: MemError) -> Self {
        Self::Mem(e)
    }
}

/// What a loaded Darwin program is, beyond [`LoadedImage`].
#[derive(Debug, Clone)]
pub struct Loaded {
    /// Entry, stack and address-space layout, as for a Linux program.
    pub image: LoadedImage,
    /// The CPU the program runs as.
    pub cpu: Cpu,
    /// Where its `mach_header` is.
    pub mach_header: u64,
    /// The CPU its dynamic linker runs as, if one runs: the best this CPU
    /// takes, which needn't be the program's (an arm64 program runs with
    /// the arm64e `dyld` on a Mac, as on XNU).
    pub dyld_cpu: Option<Cpu>,
    /// Where the dynamic linker's `mach_header` is, if one runs.
    pub dyld: Option<u64>,
}

/// The CPUs a program may be run as, best first: where the CPU authenticates
/// pointers an arm64e slice, then an arm64 one (XNU's grading on arm64e
/// hardware); elsewhere only arm64. Or x86-64.
#[must_use]
pub fn accepted(arch: crate::abi::Arch, pauth: bool) -> &'static [Cpu] {
    match (arch, pauth) {
        (crate::abi::Arch::Aarch64, true) => &[Cpu::Arm64e, Cpu::Arm64],
        (crate::abi::Arch::Aarch64, false) => &[Cpu::Arm64],
        (crate::abi::Arch::X86_64, _) => &[Cpu::X86_64],
    }
}

/// The guest architecture a Mach-O file runs as, if it has a slice nixvm
/// knows: arm64(e) before x86-64.
#[must_use]
pub fn arch_of(file: &[u8]) -> Option<crate::abi::Arch> {
    let all = super::macho::slices(file).ok()?;
    let cpus: Vec<Cpu> = all.iter().filter_map(super::macho::Slice::cpu).collect();
    if cpus.iter().any(|c| matches!(c, Cpu::Arm64 | Cpu::Arm64e)) {
        Some(crate::abi::Arch::Aarch64)
    } else if cpus.contains(&Cpu::X86_64) {
        Some(crate::abi::Arch::X86_64)
    } else {
        None
    }
}

/// [`arch_of`], unless `want` is given and `file` has a slice for it: a
/// universal program runs as the architecture that was asked for.
#[must_use]
pub fn arch_for(file: &[u8], want: Option<crate::abi::Arch>) -> Option<crate::abi::Arch> {
    let has = |arch| {
        super::macho::slices(file).is_ok_and(|all| {
            all.iter()
                .filter_map(super::macho::Slice::cpu)
                .any(|c| accepted(arch, true).contains(&c))
        })
    };
    match want {
        Some(arch) if has(arch) => Some(arch),
        _ => arch_of(file),
    }
}

/// Load the Darwin program `file` (thin or fat) into `mem`, with `dyld` (the
/// dynamic linker's file) when the program names one, for a CPU that runs
/// `accept` (see [`accepted`]). `path` is the program's path, for
/// `executable_path=`.
///
/// # Errors
/// A file that isn't a loadable program (no slice for the CPU, no entry,
/// `LC_MAIN` without a dynamic linker), a missing dynamic linker, or memory
/// that runs out.
pub fn load(
    mem: &mut GuestMemory,
    file: &[u8],
    dyld: Option<&[u8]>,
    accept: &[Cpu],
    path: &str,
    spec: &ProcessSpec,
    ncpus: u32,
) -> Result<Loaded, LoadError> {
    let exe = MachO::parse(super::macho::select(file, accept)?.data)?;
    if exe.filetype != MH_EXECUTE {
        return Err(MachoError::Malformed("not an executable (MH_EXECUTE)").into());
    }
    let x86 = exe.cpu == Cpu::X86_64;
    let page = if x86 { DARWIN_PAGE_X86 } else { DARWIN_PAGE };
    let entry = exe.entry.ok_or(MachoError::Malformed("no entry point"))?;
    let mach_header = exe
        .header_vmaddr()
        .ok_or(MachoError::Malformed("no segment maps the header"))?;
    let (_, exe_end) = exe.span().ok_or(MachoError::Malformed("nothing to map"))?;
    map_segments(mem, &exe, 0)?;
    let mut top_of_images = exe_end;

    let mut dyld_cpu = None;
    let (pc, dyld_base) = match (entry, &exe.dylinker) {
        (Entry::Main { .. }, None) => {
            return Err(MachoError::Malformed("LC_MAIN without LC_LOAD_DYLINKER").into());
        }
        (_, Some(name)) => {
            let bytes = dyld.ok_or_else(|| {
                LoadError::Unsupported(format!("the dynamic linker {name} wasn't given"))
            })?;
            // XNU grades the linker's slices for the CPU, not the program:
            // an arm64e CPU runs arm64e `dyld` for an arm64 program too.
            let ld = MachO::parse(super::macho::select(bytes, accept)?.data)?;
            dyld_cpu = Some(ld.cpu);
            if ld.filetype != MH_DYLINKER {
                return Err(MachoError::Malformed("the dynamic linker isn't MH_DYLINKER").into());
            }
            let Some(Entry::Thread { pc, .. }) = ld.entry else {
                return Err(
                    MachoError::Malformed("the dynamic linker has no LC_UNIXTHREAD").into(),
                );
            };
            let (lo, hi) = ld
                .span()
                .ok_or(MachoError::Malformed("empty dynamic linker"))?;
            // Just above the program, clear of the shared region.
            let mut base = exe_end
                .checked_next_multiple_of(page)
                .ok_or(MachoError::Malformed(
                    "a segment at the end of the address space",
                ))?;
            let (sr, sr_len) = if x86 {
                SHARED_REGION_X86_64
            } else {
                SHARED_REGION_ARM64
            };
            if base < sr + sr_len && base.saturating_add(hi - lo) > sr {
                base = sr + sr_len;
            }
            let slide = base.wrapping_sub(lo);
            map_segments(mem, &ld, slide)?;
            top_of_images = top_of_images.max(hi.wrapping_add(slide));
            let header = ld
                .header_vmaddr()
                .ok_or(MachoError::Malformed("the dynamic linker maps no header"))?;
            (pc.wrapping_add(slide), Some(header.wrapping_add(slide)))
        }
        (Entry::Thread { pc, .. }, None) => (pc, None),
    };

    if x86 {
        map_commpage_x86(mem, ncpus)?;
    } else {
        // (A CPU that takes arm64e slices authenticates pointers.)
        map_commpage(mem, ncpus, accept.contains(&Cpu::Arm64e))?;
    }

    let top = mem.base() + mem.size();
    let stack_bottom = top - STACK_SIZE;
    mem.map(top - STACK_MAPPED, STACK_MAPPED, Prot::rw())?;
    let sp = build_stack(
        mem,
        spec,
        path,
        top,
        exe.cpu,
        dyld_base.map(|_| mach_header),
    )?;
    let program_break =
        top_of_images
            .checked_next_multiple_of(PAGE_SIZE)
            .ok_or(MachoError::Malformed(
                "a segment at the end of the address space",
            ))?;
    Ok(Loaded {
        image: LoadedImage {
            entry: pc,
            stack_pointer: sp,
            program_break,
            stack_bottom,
            stack_top: top,
            compat32: false,
            abi32: None,
        },
        cpu: exe.cpu,
        mach_header,
        dyld: dyld_base,
        dyld_cpu,
    })
}

/// Map `m`'s segments, slid by `slide`, with their initial protection and
/// their bytes from the file.
fn map_segments(mem: &mut GuestMemory, m: &MachO<'_>, slide: u64) -> Result<(), LoadError> {
    for seg in m.mapped_segments() {
        if seg.vmsize == 0 {
            continue;
        }
        let addr = seg.vmaddr.wrapping_add(slide);
        if addr % PAGE_SIZE != 0 {
            return Err(MachoError::Malformed("a segment isn't page-aligned").into());
        }
        let len = seg
            .vmsize
            .checked_next_multiple_of(PAGE_SIZE)
            .ok_or(MachoError::Malformed("a segment's size wraps"))?;
        let prot = Prot((seg.initprot & 7) as u8);
        mem.map(addr, len, prot)?;
        if seg.filesize > 0 {
            let bytes = usize::try_from(seg.fileoff)
                .ok()
                .zip(usize::try_from(seg.fileoff.saturating_add(seg.filesize)).ok())
                .and_then(|(a, b)| m.data.get(a..b))
                .ok_or(MachoError::Truncated)?;
            mem.write_init(addr, bytes)?;
            mem.mark_file_backed(addr, seg.filesize);
        }
    }
    Ok(())
}

/// `kHasFeatPAuth` in the commpage's capabilities: the CPU authenticates
/// pointers.
const CAP_PAUTH: u64 = 1 << 51;

/// Fill and map the arm64 commpage (`osfmk/arm/cpu_capabilities.h`), for a
/// CPU that authenticates pointers (`pauth`) or doesn't.
fn map_commpage(mem: &mut GuestMemory, ncpus: u32, pauth: bool) -> Result<(), LoadError> {
    let mut page = vec![0u8; COMMPAGE_LEN as usize];
    let ncpus = ncpus.clamp(1, 255) as u8;
    // The signature, then the 64-bit capabilities word.
    page[..15].copy_from_slice(b"commpage 64-bit");
    // kHasNeon, the CPU count in bits 16-23 (kNumCPUs), kHasFeatPAuth.
    let mut caps: u64 = 0x100 | u64::from(ncpus) << 16;
    if pauth {
        caps |= CAP_PAUTH;
    }
    page[0x10..0x18].copy_from_slice(&caps.to_le_bytes());
    page[0x1e..0x20].copy_from_slice(&3u16.to_le_bytes()); // _COMM_PAGE_VERSION
    page[0x20..0x24].copy_from_slice(&(caps as u32).to_le_bytes());
    // (_COMM_PAGE_NCPUS, 0x22, is that byte of the 32-bit word.)
    page[0x24] = 14; // _COMM_PAGE_USER_PAGE_SHIFT_32
    page[0x25] = 14; // _COMM_PAGE_USER_PAGE_SHIFT_64
    page[0x26..0x28].copy_from_slice(&64u16.to_le_bytes()); // cache line size
    // _COMM_PAGE_CPU_CLUSTERS: one cluster (and _COMM_PAGE_CPU_TO_CLUSTER,
    // at 0x200, all zeros: every CPU in it). libmalloc sizes its
    // per-cluster arrays by this; 0 leaves them empty.
    page[0x2f] = 1;
    page[0x34] = ncpus; // active CPUs
    page[0x35] = ncpus; // physical CPUs
    page[0x36] = ncpus; // logical CPUs
    page[0x37] = 14; // kernel page shift
    let memsize = mem.with_allocator(|fa| fa.free_count() + fa.alloc_count()) as u64 * PAGE_SIZE;
    page[0x38..0x40].copy_from_slice(&memsize.to_le_bytes());
    // _COMM_PAGE_USER_TIMEBASE (0x90) stays 0: mach_absolute_time traps.
    mem.map(COMMPAGE_ARM64, COMMPAGE_LEN, Prot::READ)?;
    mem.write_init(COMMPAGE_ARM64, &page)?;
    // The read-only copy newer libSystems read the page shifts and
    // `DEV_FIRM` from (at the same offsets).
    mem.map(COMMPAGE_RO_ARM64, COMMPAGE_LEN, Prot::READ)?;
    mem.write_init(COMMPAGE_RO_ARM64, &page)?;
    Ok(())
}

/// Fill and map the x86-64 commpage ([`super::commpage_x86`]), above the
/// address space's own extent. Its CPU is the software model's and its
/// clock stands still until whoever runs the program says otherwise
/// ([`set_commpage_cpu`], the kernel's clock).
fn map_commpage_x86(mem: &mut GuestMemory, ncpus: u32) -> Result<(), LoadError> {
    use super::commpage_x86 as cp;
    let memsize = mem.with_allocator(|fa| fa.free_count() + fa.alloc_count()) as u64 * PAGE_SIZE;
    let now = crate::clock::now_monotonic().as_nanos() as u64;
    let page = cp::page(
        ncpus,
        memsize,
        &crate::vcpu::features::X86Cpuid::INTERP,
        &cp::Nanotime::coarse(now),
    );
    mem.map_high_page(cp::BASE, &page).map_err(|e| match e {
        MemError::OutOfBounds(_) => LoadError::Unsupported(
            "the x86-64 commpage's address is inside the guest's address space".into(),
        ),
        e => LoadError::Mem(e),
    })
}

/// Tell an x86-64 Darwin program in `mem` the CPU it runs on (`cpu`, of
/// `ncpus`): the commpage's capability words, which the loader filled for
/// the software model. Nothing for a program without that commpage.
pub fn set_commpage_cpu(mem: &GuestMemory, cpu: &crate::vcpu::CpuFeatures, ncpus: u32) {
    use super::commpage_x86::{capabilities, off};
    let caps = capabilities(&cpu.x86, ncpus);
    mem.high_page_write(off::CPU_CAPABILITIES64, &caps.to_le_bytes());
    mem.high_page_write(off::CPU_CAPABILITIES, &(caps as u32).to_le_bytes());
}

/// Lay out the initial stack below `top` (see the module docs); returns the
/// stack pointer.
fn build_stack(
    mem: &mut GuestMemory,
    spec: &ProcessSpec,
    path: &str,
    top: u64,
    cpu: Cpu,
    mach_header: Option<u64>,
) -> Result<u64, LoadError> {
    let mut rand = [0u8; 40];
    crate::entropy::fill(&mut rand);
    let word = |i: usize| u64::from_le_bytes(rand[i * 8..i * 8 + 8].try_into().unwrap());
    let mut apple: Vec<Vec<u8>> = vec![
        format!("executable_path={path}").into_bytes(),
        format!("ptr_munge={:#x}", word(0)).into_bytes(),
        format!(
            "main_stack={:#x},{:#x},{:#x},{:#x}",
            top,
            STACK_SIZE,
            top - STACK_SIZE,
            if cpu == Cpu::X86_64 {
                DARWIN_PAGE_X86
            } else {
                DARWIN_PAGE
            }
        )
        .into_bytes(),
        format!("stack_guard={:#x}", word(1) & !0xff).into_bytes(),
        format!("malloc_entropy={:#x},{:#x}", word(2), word(3)).into_bytes(),
        format!("th_port={THREAD_SELF_NAME:#x}").into_bytes(),
    ];
    if cpu == Cpu::Arm64e {
        apple.push(b"arm64e_abi=os".to_vec());
    }
    // The strings, highest first: apple, envp, argv.
    let mut blob: Vec<u8> = Vec::new();
    let offs = |list: &[Vec<u8>], blob: &mut Vec<u8>| -> Vec<usize> {
        list.iter()
            .map(|s| {
                let o = blob.len();
                blob.extend_from_slice(s);
                blob.push(0);
                o
            })
            .collect()
    };
    let argv_off = offs(&spec.argv, &mut blob);
    let envp_off = offs(&spec.envp, &mut blob);
    let apple_off = offs(&apple, &mut blob);
    let strings = (top - 16 - blob.len() as u64) & !15;
    let n = usize::from(mach_header.is_some())
        + 1
        + spec.argv.len()
        + 1
        + spec.envp.len()
        + 1
        + apple.len()
        + 1;
    let sp = (strings - (n as u64) * 8) & !15;
    if top - sp > STACK_MAPPED {
        return Err(LoadError::Unsupported(
            "the arguments and environment don't fit the initial stack".into(),
        ));
    }
    let mut words: Vec<u64> = Vec::with_capacity(n);
    if let Some(mh) = mach_header {
        words.push(mh);
    }
    words.push(spec.argv.len() as u64);
    for list in [&argv_off, &envp_off, &apple_off] {
        words.extend(list.iter().map(|&o| strings + o as u64));
        words.push(0);
    }
    let mut bytes = Vec::with_capacity(words.len() * 8);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    mem.write_init(sp, &bytes)?;
    mem.write_init(strings, &blob)?;
    Ok(sp)
}

#[cfg(test)]
mod tests {
    use super::super::macho::build::{Seg, Start, image};
    use super::super::macho::{MH_DYLINKER, MH_EXECUTE};
    use super::*;

    fn mem() -> GuestMemory {
        let mut m = GuestMemory::new_split(0x1_0000, 1 << 40, 64 << 20);
        m.set_guest_arch(crate::abi::Arch::Aarch64).unwrap();
        m
    }

    #[test]
    fn a_program_and_its_dyld_load_with_the_startup_stack() {
        let exe = image(
            MH_EXECUTE,
            true,
            &[Seg {
                name: "__TEXT",
                vmaddr: 0x1_0000_0000,
                vmsize: 0,
                prot: 5,
                bytes: &[0xaa; 16],
            }],
            &Start::Main(0x1000, "/usr/lib/dyld"),
        );
        let dyld = image(
            MH_DYLINKER,
            false,
            &[Seg {
                name: "__TEXT",
                vmaddr: 0,
                vmsize: 0,
                prot: 5,
                bytes: &[0xbb; 16],
            }],
            &Start::Thread(0x1000),
        );
        let mut m = mem();
        let spec = ProcessSpec::new(["/bin/x", "a"], ["K=V"]);
        let l = load(&mut m, &exe, Some(&dyld), &[Cpu::Arm64], "/bin/x", &spec, 2).unwrap();
        assert_eq!(l.mach_header, 0x1_0000_0000);
        // dyld goes right above the program, slid from 0.
        let dyld_base = l.dyld.unwrap();
        assert_eq!(dyld_base, 0x1_0000_4000);
        assert_eq!(l.image.entry, dyld_base + 0x1000);
        assert_eq!(m.read_vec(dyld_base + 0x1000, 2).unwrap(), [0xbb, 0xbb]);
        assert_eq!(m.read_vec(0x1_0000_1000, 2).unwrap(), [0xaa, 0xaa]);
        // The header is mapped.
        assert_eq!(m.read_u32(0x1_0000_0000).unwrap(), 0xfeed_facf);
        // The stack: mh, argc, argv, NULL, envp, NULL, apple…, NULL.
        let sp = l.image.stack_pointer;
        assert_eq!(sp % 16, 0);
        let w = |i: u64| m.read_u64(sp + i * 8).unwrap();
        let s = |p: u64| String::from_utf8(m.read_cstr(p, 256).unwrap()).unwrap();
        assert_eq!(w(0), 0x1_0000_0000);
        assert_eq!(w(1), 2);
        assert_eq!(s(w(2)), "/bin/x");
        assert_eq!(s(w(3)), "a");
        assert_eq!(w(4), 0);
        assert_eq!(s(w(5)), "K=V");
        assert_eq!(w(6), 0);
        assert_eq!(s(w(7)), "executable_path=/bin/x");
        assert!(s(w(8)).starts_with("ptr_munge=0x"));
        // The commpage: 16 KiB pages, 2 CPUs, a CPU that doesn't
        // authenticate pointers.
        assert_eq!(m.read_vec(COMMPAGE_ARM64 + 0x22, 1).unwrap(), [2]);
        assert_eq!(m.read_vec(COMMPAGE_ARM64 + 0x25, 1).unwrap(), [14]);
        assert_eq!(m.read_u64(COMMPAGE_ARM64 + 0x10).unwrap() & CAP_PAUTH, 0);

        // On a CPU that does, the commpage says so — whichever slice runs —
        // and the program's arm64e slice is the one taken.
        let mut exe_e = exe.clone();
        exe_e[8..12].copy_from_slice(&0x8000_0002u32.to_le_bytes());
        for (file, cpu) in [(&exe, Cpu::Arm64), (&exe_e, Cpu::Arm64e)] {
            let mut m = mem();
            let accept = accepted(crate::abi::Arch::Aarch64, true);
            let l = load(&mut m, file, Some(&dyld), accept, "/bin/x", &spec, 2).unwrap();
            assert_eq!((l.cpu, l.dyld_cpu), (cpu, Some(Cpu::Arm64)));
            assert_ne!(m.read_u64(COMMPAGE_ARM64 + 0x10).unwrap() & CAP_PAUTH, 0);
            let apple = (0..64)
                .map_while(|i| m.read_u64(l.image.stack_pointer + i * 8).ok())
                .filter(|&p| p > 0x1_0000_0000)
                .filter_map(|p| m.read_cstr(p, 64).ok())
                .any(|s| s == b"arm64e_abi=os");
            assert_eq!(apple, cpu == Cpu::Arm64e, "arm64e_abi for {cpu:?}");
        }
    }

    #[test]
    fn an_x86_64_program_loads_with_its_own_pages_and_commpage() {
        use super::super::commpage_x86 as cp;
        use super::super::macho::build::{fat, image_x86};
        let text = |b: u8| [b; 16];
        let (arm, x86) = (text(0xaa), text(0xcc));
        let seg = |bytes| {
            [Seg {
                name: "__TEXT",
                vmaddr: 0x1_0000_0000,
                vmsize: 0,
                prot: 5,
                bytes,
            }]
        };
        let start = Start::Main(0x1000, "/usr/lib/dyld");
        let thin_arm = image(MH_EXECUTE, true, &seg(&arm), &start);
        let thin_x86 = image_x86(MH_EXECUTE, true, &seg(&x86), &start);
        let exe = fat(&[(0x0100_000c, 0, &thin_arm), (0x0100_0007, 3, &thin_x86)]);
        let ld_text = [0xdd; 16];
        let dyld = image_x86(
            MH_DYLINKER,
            false,
            &[Seg {
                name: "__TEXT",
                vmaddr: 0,
                vmsize: 0,
                prot: 5,
                bytes: &ld_text,
            }],
            &Start::Thread(0x1000),
        );
        // A universal program is arm64 unless x86-64 was asked for.
        use crate::abi::Arch;
        assert_eq!(arch_of(&exe), Some(Arch::Aarch64));
        assert_eq!(arch_for(&exe, Some(Arch::X86_64)), Some(Arch::X86_64));
        assert_eq!(arch_for(&thin_arm, Some(Arch::X86_64)), Some(Arch::Aarch64));
        assert_eq!(arch_of(&thin_x86), Some(Arch::X86_64));

        let mut m = GuestMemory::new_split(0x1_0000, 1 << 40, 64 << 20);
        m.set_guest_arch(Arch::X86_64).unwrap();
        let spec = ProcessSpec::new(["/bin/x"], Vec::<String>::new());
        let accept = accepted(Arch::X86_64, false);
        let l = load(&mut m, &exe, Some(&dyld), accept, "/bin/x", &spec, 3).unwrap();
        assert_eq!(l.cpu, Cpu::X86_64);
        // The x86-64 slice, and dyld a 4 KiB page above its 0x1010 bytes.
        assert_eq!(m.read_vec(0x1_0000_1000, 2).unwrap(), [0xcc, 0xcc]);
        let dyld_base = l.dyld.unwrap();
        assert_eq!(dyld_base, 0x1_0000_2000);
        assert_eq!(l.image.entry, dyld_base + 0x1000);
        assert_eq!(m.read_vec(dyld_base + 0x1000, 2).unwrap(), [0xdd, 0xdd]);
        // The stack says its guard is a 4 KiB page.
        let sp = l.image.stack_pointer;
        let s = |p: u64| String::from_utf8(m.read_cstr(p, 256).unwrap()).unwrap();
        assert_eq!(m.read_u64(sp).unwrap(), 0x1_0000_0000);
        // mh, argc, argv[0], NULL, NULL, then apple: the third string.
        let main_stack = s(m.read_u64(sp + 7 * 8).unwrap());
        assert!(main_stack.starts_with("main_stack="), "{main_stack}");
        assert!(main_stack.ends_with(",0x1000"), "{main_stack}");
        // The commpage is x86-64's: above the address space, not arm64's,
        // and read-only to the kernel's copies too.
        assert!(m.read_vec(COMMPAGE_ARM64, 1).is_err());
        assert_eq!(m.read_vec(cp::BASE, 8).unwrap(), b"commpage");
        assert!(m.write(cp::BASE, &[1]).is_err());
        let mut b = [0u8; 16];
        assert!(m.high_page_read(0, &mut b));
        assert_eq!(&b, b"commpage 64-bit\0");
        let mut n = [0u8; 1];
        assert!(m.high_page_read(cp::off::NCPUS, &mut n));
        assert_eq!(n, [3]);
        // The CPU it runs on is told afterwards.
        let mut cpu = crate::vcpu::CpuFeatures::INTERP;
        cpu.x86.leaf7_ebx = 0;
        set_commpage_cpu(&m, &cpu, 3);
        let mut caps = [0u8; 8];
        assert!(m.high_page_read(cp::off::CPU_CAPABILITIES64, &mut caps));
        let caps = u64::from_le_bytes(caps);
        assert_eq!(caps & 0x2000_0000, 0, "no AVX2 without leaf 7");
        assert_eq!(caps >> 16 & 0xff, 3);
        // A forked child reads the same page; a new program starts without.
        let mut child = m.fork();
        m.high_page_write(cp::off::NT_NS_BASE, &77u64.to_le_bytes());
        let mut ns = [0u8; 8];
        assert!(child.high_page_read(cp::off::NT_NS_BASE, &mut ns));
        assert_eq!(u64::from_le_bytes(ns), 77);
        child.exec_reset();
        assert!(!child.has_high_page());
        assert!(m.has_high_page());
    }

    #[test]
    fn a_static_program_starts_at_its_thread_pc_without_a_header_word() {
        let exe = image(
            MH_EXECUTE,
            true,
            &[Seg {
                name: "__TEXT",
                vmaddr: 0x1_0000_0000,
                vmsize: 0,
                prot: 5,
                bytes: &[0; 4],
            }],
            &Start::Thread(0x1_0000_1000),
        );
        let mut m = mem();
        let spec = ProcessSpec::new(["/s"], Vec::<String>::new());
        let l = load(&mut m, &exe, None, &[Cpu::Arm64], "/s", &spec, 1).unwrap();
        assert_eq!(l.image.entry, 0x1_0000_1000);
        assert_eq!(l.dyld, None);
        assert_eq!(m.read_u64(l.image.stack_pointer).unwrap(), 1); // argc
    }

    #[test]
    fn lc_main_needs_a_dynamic_linker() {
        let mut exe = image(
            MH_EXECUTE,
            true,
            &[Seg {
                name: "__TEXT",
                vmaddr: 0x1_0000_0000,
                vmsize: 0,
                prot: 5,
                bytes: &[0; 4],
            }],
            &Start::Main(0x1000, "/usr/lib/dyld"),
        );
        let mut m = mem();
        let spec = ProcessSpec::new(["/x"], Vec::<String>::new());
        assert!(load(&mut m, &exe, None, &[Cpu::Arm64], "/x", &spec, 1).is_err());
        // An arm64e-only file on a CPU without pointer authentication.
        exe[8..12].copy_from_slice(&2u32.to_le_bytes());
        let e = load(&mut m, &exe, None, &[Cpu::Arm64], "/x", &spec, 1).unwrap_err();
        assert!(e.to_string().contains("arm64e"), "{e}");
    }
}
