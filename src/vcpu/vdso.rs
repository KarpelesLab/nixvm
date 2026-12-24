//! A minimal x86-64 vDSO so the guest can read the clock **without a syscall**.
//!
//! Clock-polling runtimes (Bun/JSC issues ~89% `clock_gettime`) otherwise pay a
//! full KVM exit per clock read (~6µs) where native hardware pays a vDSO read
//! (~150ns). We map a tiny ELF exporting the clock functions the real Linux
//! x86-64 vDSO provides — `__vdso_clock_gettime`, `__vdso_gettimeofday`,
//! `__vdso_clock_getres`, `__vdso_time`, `__vdso_getcpu` — plus a "vvar" data
//! page the host fills with a `rdtsc` → nanoseconds calibration; the vDSO code
//! reads `rdtsc` and scales it, all in guest userspace.
//!
//! libc finds the symbols via `AT_SYSINFO_EHDR` + the ELF's `DT_HASH`/
//! `DT_SYMTAB`. Like Linux's, they're versioned (`DT_VERSYM`/`DT_VERDEF`):
//! `LINUX_2.6` on x86-64 and `LINUX_2.6.39` on arm64, under the base
//! `linux-vdso.so.1`. glibc and musl look them up by that version, and Go's
//! runtime walks the version definitions without checking they exist (a Go
//! 1.26 binary crashed on startup reading a null `verdef`). Every function falls back to the raw syscall for the cases the
//! calibration can't serve — an uncalibrated vvar, and the clocks the real vDSO
//! also punts (`CLOCK_PROCESS_CPUTIME_ID`/`CLOCK_THREAD_CPUTIME_ID` and anything
//! above `CLOCK_MONOTONIC_COARSE`) — so it only ever *adds* a fast path and never
//! returns a wrong answer for a clock it doesn't truly compute.
//!
//! Both the code and the vvar page live in the shared control block
//! ([`super::ctrl`]) mapped user-readable/executable into every address space at
//! a fixed high VA — outside the guest's 32 GiB range, so it never collides with
//! its heap/mmap/stack and is inherited by `fork`/`execve` for free.

/// Byte layout of the vvar data page the host fills (all little-endian). The
/// vDSO reads these; the host writes them once at startup after calibrating the
/// TSC. Kept in sync with the assembled code's `[r8+N]` offsets.
pub mod vvar {
    // Offset 0 is a reserved sequence field (for a future seqlock); the set-once
    // v1 does not use it.
    /// `mult`: `ns ≈ (tsc_delta * mult) >> shift`.
    pub const MULT: u64 = 8;
    /// `shift` (only the low byte is read by `shrd`).
    pub const SHIFT: u64 = 16;
    /// `base_tsc`: the `rdtsc` value captured at calibration.
    pub const BASE_TSC: u64 = 24;
    /// `base_mono_ns`: `CLOCK_MONOTONIC` nanoseconds at `base_tsc`.
    pub const BASE_MONO_NS: u64 = 32;
    /// `base_wall_ns`: `CLOCK_REALTIME` nanoseconds at `base_tsc`.
    pub const BASE_WALL_NS: u64 = 40;
}

/// The assembled vDSO function bytes (assembled from `vdso_x86.s`; see the source
/// tree for the `.s`). Each `movabs r8, <imm64>` placeholder (offsets
/// [`VVAR_PATCH`]) gets the real vvar VA written in at build time. Symbol entry
/// offsets are [`SYMS`].
const CODE: &[u8] = &[
    0x83, 0xff, 0x06, 0x77, 0x5e, 0x83, 0xff, 0x02, 0x74, 0x59, 0x83, 0xff, 0x03, 0x74, 0x54, 0x49,
    0xb8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x49, 0x83, 0x78, 0x08, 0x00, 0x74, 0x43,
    0x0f, 0x31, 0x48, 0xc1, 0xe2, 0x20, 0x48, 0x09, 0xd0, 0x49, 0x2b, 0x40, 0x18, 0x49, 0xf7, 0x60,
    0x08, 0x41, 0x8a, 0x48, 0x10, 0x48, 0x0f, 0xad, 0xd0, 0x83, 0xff, 0x00, 0x74, 0x0b, 0x83, 0xff,
    0x05, 0x74, 0x06, 0x49, 0x03, 0x40, 0x20, 0xeb, 0x04, 0x49, 0x03, 0x40, 0x28, 0x31, 0xd2, 0x48,
    0xc7, 0xc1, 0x00, 0xca, 0x9a, 0x3b, 0x48, 0xf7, 0xf1, 0x48, 0x89, 0x06, 0x48, 0x89, 0x56, 0x08,
    0x31, 0xc0, 0xc3, 0xb8, 0xe4, 0x00, 0x00, 0x00, 0x0f, 0x05, 0xc3, 0x48, 0x85, 0xf6, 0x74, 0x0d,
    0xc7, 0x06, 0x00, 0x00, 0x00, 0x00, 0xc7, 0x46, 0x04, 0x00, 0x00, 0x00, 0x00, 0x48, 0x85, 0xff,
    0x74, 0x50, 0x49, 0xb8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x49, 0x83, 0x78, 0x08,
    0x00, 0x74, 0x42, 0x0f, 0x31, 0x48, 0xc1, 0xe2, 0x20, 0x48, 0x09, 0xd0, 0x49, 0x2b, 0x40, 0x18,
    0x49, 0xf7, 0x60, 0x08, 0x41, 0x8a, 0x48, 0x10, 0x48, 0x0f, 0xad, 0xd0, 0x49, 0x03, 0x40, 0x28,
    0x31, 0xd2, 0x48, 0xc7, 0xc1, 0x00, 0xca, 0x9a, 0x3b, 0x48, 0xf7, 0xf1, 0x48, 0x89, 0x07, 0x48,
    0x89, 0xd0, 0x31, 0xd2, 0x48, 0xc7, 0xc1, 0xe8, 0x03, 0x00, 0x00, 0x48, 0xf7, 0xf1, 0x48, 0x89,
    0x47, 0x08, 0x31, 0xc0, 0xc3, 0xb8, 0x60, 0x00, 0x00, 0x00, 0x0f, 0x05, 0xc3, 0x83, 0xff, 0x06,
    0x77, 0x21, 0x83, 0xff, 0x02, 0x74, 0x1c, 0x83, 0xff, 0x03, 0x74, 0x17, 0x48, 0x85, 0xf6, 0x74,
    0x0f, 0x48, 0xc7, 0x06, 0x00, 0x00, 0x00, 0x00, 0x48, 0xc7, 0x46, 0x08, 0x01, 0x00, 0x00, 0x00,
    0x31, 0xc0, 0xc3, 0xb8, 0xe5, 0x00, 0x00, 0x00, 0x0f, 0x05, 0xc3, 0x49, 0xb8, 0x88, 0x77, 0x66,
    0x55, 0x44, 0x33, 0x22, 0x11, 0x49, 0x83, 0x78, 0x08, 0x00, 0x74, 0x32, 0x0f, 0x31, 0x48, 0xc1,
    0xe2, 0x20, 0x48, 0x09, 0xd0, 0x49, 0x2b, 0x40, 0x18, 0x49, 0xf7, 0x60, 0x08, 0x41, 0x8a, 0x48,
    0x10, 0x48, 0x0f, 0xad, 0xd0, 0x49, 0x03, 0x40, 0x28, 0x31, 0xd2, 0x48, 0xc7, 0xc1, 0x00, 0xca,
    0x9a, 0x3b, 0x48, 0xf7, 0xf1, 0x48, 0x85, 0xff, 0x74, 0x03, 0x48, 0x89, 0x07, 0xc3, 0xb8, 0xc9,
    0x00, 0x00, 0x00, 0x0f, 0x05, 0xc3, 0x48, 0x85, 0xff, 0x74, 0x06, 0xc7, 0x07, 0x00, 0x00, 0x00,
    0x00, 0x48, 0x85, 0xf6, 0x74, 0x06, 0xc7, 0x06, 0x00, 0x00, 0x00, 0x00, 0x31, 0xc0, 0xc3,
];
/// Offsets of the `movabs r8, VVAR_VA` immediates to patch (one per function that
/// reads the calibration).
const VVAR_PATCH: [usize; 3] = [17, 132, 269];

/// One exported function: its name (in dynstr) and its byte offset within [`CODE`].
struct Sym {
    name: &'static str,
    off: u64,
}
/// The exported symbol set, matching the real Linux x86-64 vDSO. Order defines
/// the `.dynsym` layout (index 1..=N; index 0 is the reserved null entry) and the
/// hash chain.
const SYMS: &[Sym] = &[
    Sym {
        name: "__vdso_clock_gettime",
        off: 0x0,
    },
    Sym {
        name: "__vdso_gettimeofday",
        off: 0x6b,
    },
    Sym {
        name: "__vdso_clock_getres",
        off: 0xdd,
    },
    Sym {
        name: "__vdso_time",
        off: 0x10b,
    },
    Sym {
        name: "__vdso_getcpu",
        off: 0x156,
    },
];

/// The aarch64 vDSO's code (assembled from `vdso_aarch64.s`): Linux's arm64
/// vDSO symbols, reading `cntvct_el0` against the same vvar calibration. The
/// vvar VA is one shared literal, at [`VVAR_PATCH_AARCH64`].
const CODE_AARCH64: &[u8] = &[
    0x1f, 0x18, 0x00, 0x71, 0x08, 0x04, 0x00, 0x54, 0x1f, 0x08, 0x00, 0x71, 0xc0, 0x03, 0x00, 0x54,
    0x1f, 0x0c, 0x00, 0x71, 0x80, 0x03, 0x00, 0x54, 0x49, 0x08, 0x00, 0x58, 0x2a, 0x05, 0x40, 0xf9,
    0x2a, 0x03, 0x00, 0xb4, 0xdf, 0x3f, 0x03, 0xd5, 0x4b, 0xe0, 0x3b, 0xd5, 0x2c, 0x0d, 0x40, 0xf9,
    0x6b, 0x01, 0x0c, 0xcb, 0x6d, 0x7d, 0x0a, 0x9b, 0x6e, 0x7d, 0xca, 0x9b, 0x2f, 0x09, 0x40, 0xf9,
    0xad, 0x25, 0xcf, 0x9a, 0xef, 0x03, 0x0f, 0xcb, 0xce, 0x21, 0xcf, 0x9a, 0xad, 0x01, 0x0e, 0xaa,
    0x1f, 0x00, 0x00, 0x71, 0x04, 0x18, 0x45, 0x7a, 0x2c, 0x11, 0x40, 0xf9, 0x2e, 0x15, 0x40, 0xf9,
    0xcc, 0x01, 0x8c, 0x9a, 0xad, 0x01, 0x0c, 0x8b, 0x0f, 0x40, 0x99, 0xd2, 0x4f, 0x73, 0xa7, 0xf2,
    0xb0, 0x09, 0xcf, 0x9a, 0x11, 0xb6, 0x0f, 0x9b, 0x30, 0x44, 0x00, 0xa9, 0x00, 0x00, 0x80, 0xd2,
    0xc0, 0x03, 0x5f, 0xd6, 0x28, 0x0e, 0x80, 0xd2, 0x01, 0x00, 0x00, 0xd4, 0xc0, 0x03, 0x5f, 0xd6,
    0x41, 0x00, 0x00, 0xb4, 0x3f, 0x00, 0x00, 0xf9, 0x00, 0x03, 0x00, 0xb4, 0x29, 0x04, 0x00, 0x58,
    0x2a, 0x05, 0x40, 0xf9, 0xea, 0x02, 0x00, 0xb4, 0xdf, 0x3f, 0x03, 0xd5, 0x4b, 0xe0, 0x3b, 0xd5,
    0x2c, 0x0d, 0x40, 0xf9, 0x6b, 0x01, 0x0c, 0xcb, 0x6d, 0x7d, 0x0a, 0x9b, 0x6e, 0x7d, 0xca, 0x9b,
    0x2f, 0x09, 0x40, 0xf9, 0xad, 0x25, 0xcf, 0x9a, 0xef, 0x03, 0x0f, 0xcb, 0xce, 0x21, 0xcf, 0x9a,
    0xad, 0x01, 0x0e, 0xaa, 0x2c, 0x15, 0x40, 0xf9, 0xad, 0x01, 0x0c, 0x8b, 0x0f, 0x40, 0x99, 0xd2,
    0x4f, 0x73, 0xa7, 0xf2, 0xb0, 0x09, 0xcf, 0x9a, 0x11, 0xb6, 0x0f, 0x9b, 0x0f, 0x7d, 0x80, 0xd2,
    0x31, 0x0a, 0xcf, 0x9a, 0x10, 0x44, 0x00, 0xa9, 0x00, 0x00, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6,
    0x28, 0x15, 0x80, 0xd2, 0x01, 0x00, 0x00, 0xd4, 0xc0, 0x03, 0x5f, 0xd6, 0x48, 0x0e, 0x80, 0xd2,
    0x01, 0x00, 0x00, 0xd4, 0xc0, 0x03, 0x5f, 0xd6, 0x68, 0x11, 0x80, 0xd2, 0x01, 0x00, 0x00, 0xd4,
    0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11,
];
const VVAR_PATCH_AARCH64: [usize; 1] = [0x120];
const SYMS_AARCH64: &[Sym] = &[
    Sym {
        name: "__kernel_clock_gettime",
        off: 0x0,
    },
    Sym {
        name: "__kernel_gettimeofday",
        off: 0x90,
    },
    Sym {
        name: "__kernel_clock_getres",
        off: 0x10c,
    },
    Sym {
        name: "__kernel_rt_sigreturn",
        off: 0x118,
    },
];

// ---- ELF-image layout (all within one 4 KiB page, ET_DYN, load base = 0) ----
// The ELF header sits at offset 0. Everything below is a fixed offset into the
// one-page image; `build_image` writes each region there. Sized for the 5-symbol
// table (see the overlap assertions in `build_image`).
const PHDR: u64 = 0x40; // 2 × 56-byte program headers
const HASH: u64 = 0xb0; // SysV hash: (2 + nbucket + nchain) × 4 = 36 bytes
const DYNSYM: u64 = 0xe0; // (1 + SYMS.len()) × 24-byte symbols
const VERSYM: u64 = 0x170; // one u16 version index per symbol
const VERDEF: u64 = 0x180; // 2 × (20-byte Verdef + 8-byte Verdaux)
const DYNSTR: u64 = 0x1c0;
const DYNAMIC: u64 = 0x280; // DYN_ENTRIES × 16-byte entries
const DYN_ENTRIES: u64 = 9;
const TEXT: u64 = 0x340;
// The fixed parts of the layout don't overlap.
const _: () = assert!(VERDEF + 2 * 28 <= DYNSTR, "verdef overlaps dynstr");
const _: () = assert!(
    DYNAMIC + DYN_ENTRIES * 16 <= TEXT,
    "dynamic overlaps the code"
);

/// Where the aarch64 image ([`build_image_aarch64`]) has
/// `__kernel_rt_sigreturn` (`mov x8, #139; svc #0`): what a signal handler
/// installed without `SA_RESTORER` returns to.
pub const RT_SIGRETURN_AARCH64: u64 = TEXT + 0x118;

/// The vDSO's base version (its soname), as Linux names it.
const SONAME: &str = "linux-vdso.so.1";

/// Size of the vDSO ELF page (one page).
pub const PAGE: usize = 4096;

fn w64(buf: &mut [u8], off: u64, v: u64) {
    buf[off as usize..off as usize + 8].copy_from_slice(&v.to_le_bytes());
}
fn w32(buf: &mut [u8], off: u64, v: u32) {
    buf[off as usize..off as usize + 4].copy_from_slice(&v.to_le_bytes());
}
fn w16(buf: &mut [u8], off: u64, v: u16) {
    buf[off as usize..off as usize + 2].copy_from_slice(&v.to_le_bytes());
}

/// Build the 4 KiB x86-64 vDSO ELF image, with the `movabs` clock-page
/// immediates patched to `vvar_va` (the absolute guest VA the vvar page is
/// mapped at).
#[must_use]
pub fn build_image(vvar_va: u64) -> [u8; PAGE] {
    build(62, CODE, SYMS, &VVAR_PATCH, "LINUX_2.6", vvar_va)
}

/// [`build_image`] for an aarch64 guest.
#[must_use]
pub fn build_image_aarch64(vvar_va: u64) -> [u8; PAGE] {
    build(
        183,
        CODE_AARCH64,
        SYMS_AARCH64,
        &VVAR_PATCH_AARCH64,
        "LINUX_2.6.39",
        vvar_va,
    )
}

/// The SysV ELF hash of `name` (what `Verdef::vd_hash` holds).
pub(crate) fn elf_hash(name: &str) -> u32 {
    let mut h: u32 = 0;
    for &c in name.as_bytes() {
        h = (h << 4).wrapping_add(u32::from(c));
        let g = h & 0xf000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
    }
    h
}

/// Lay out the one-page vDSO for `machine` (`e_machine`) around `code`,
/// exporting `syms` (all at version `version`) and patching the vvar VA in at
/// `patches`.
fn build(
    machine: u16,
    code: &[u8],
    syms: &[Sym],
    patches: &[usize],
    version: &str,
    vvar_va: u64,
) -> [u8; PAGE] {
    let mut b = [0u8; PAGE];

    // ELF header: ET_DYN.
    b[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
    b[4] = 2; // ELFCLASS64
    b[5] = 1; // ELFDATA2LSB
    b[6] = 1; // EV_CURRENT
    w16(&mut b, 16, 3); // e_type = ET_DYN
    w16(&mut b, 18, machine); // e_machine
    w32(&mut b, 20, 1); // e_version
    w64(&mut b, 32, PHDR); // e_phoff
    w16(&mut b, 52, 64); // e_ehsize
    w16(&mut b, 54, 56); // e_phentsize
    w16(&mut b, 56, 2); // e_phnum

    // Program header 0: PT_LOAD covering the whole page, R+X.
    w32(&mut b, PHDR, 1); // p_type = PT_LOAD
    w32(&mut b, PHDR + 4, 0x5); // p_flags = R|X
    w64(&mut b, PHDR + 8, 0); // p_offset
    w64(&mut b, PHDR + 16, 0); // p_vaddr
    w64(&mut b, PHDR + 24, 0); // p_paddr
    w64(&mut b, PHDR + 32, PAGE as u64); // p_filesz
    w64(&mut b, PHDR + 40, PAGE as u64); // p_memsz
    w64(&mut b, PHDR + 48, PAGE as u64); // p_align

    // Program header 1: PT_DYNAMIC.
    w32(&mut b, PHDR + 56, 2); // p_type = PT_DYNAMIC
    w32(&mut b, PHDR + 56 + 4, 0x4); // p_flags = R
    w64(&mut b, PHDR + 56 + 8, DYNAMIC); // p_offset
    w64(&mut b, PHDR + 56 + 16, DYNAMIC); // p_vaddr
    w64(&mut b, PHDR + 56 + 24, DYNAMIC); // p_paddr
    w64(&mut b, PHDR + 56 + 32, DYN_ENTRIES * 16); // p_filesz
    w64(&mut b, PHDR + 56 + 40, DYN_ENTRIES * 16); // p_memsz
    w64(&mut b, PHDR + 56 + 48, 8); // p_align

    let nsym = syms.len() as u64; // exported symbols (index 1..=nsym)
    let nchain = nsym + 1; // + the reserved null symbol at index 0

    // SysV hash: a single bucket whose chain threads every symbol (1→2→…→N→end),
    // so a lookup walks all names — fine for this tiny table and version-agnostic.
    w32(&mut b, HASH, 1); // nbucket
    w32(&mut b, HASH + 4, nchain as u32); // nchain (= total symbol slots)
    w32(&mut b, HASH + 8, 1); // bucket[0] = first symbol index
    w32(&mut b, HASH + 12, 0); // chain[0] (null symbol)
    for i in 1..=nsym {
        // chain[i] → i+1, and the last links to STN_UNDEF (0) to end the chain.
        let next = if i == nsym { 0 } else { i + 1 };
        w32(&mut b, HASH + 12 + i * 4, next as u32);
    }

    // Dynamic string table: a leading NUL, then each name NUL-terminated. Record
    // each name's offset for the matching .dynsym entry.
    let mut str_off = 1u64; // byte 0 is the empty string
    let mut name_offs = [0u64; 8];
    for (i, s) in syms.iter().enumerate() {
        name_offs[i] = str_off;
        let at = (DYNSTR + str_off) as usize;
        b[at..at + s.name.len()].copy_from_slice(s.name.as_bytes());
        str_off += s.name.len() as u64 + 1; // + the NUL terminator
    }
    // The version names: the base (soname) and the one every symbol has.
    let mut add_str = |name: &str| {
        let at = (DYNSTR + str_off) as usize;
        b[at..at + name.len()].copy_from_slice(name.as_bytes());
        let off = str_off;
        str_off += name.len() as u64 + 1;
        off
    };
    let soname_off = add_str(SONAME);
    let version_off = add_str(version);
    let strsz = str_off;

    // Symbol versions: the null symbol is local (0), every export has the
    // version defined second (index 2; 1 is the base).
    for i in 1..=nsym {
        w16(&mut b, VERSYM + i * 2, 2);
    }
    // Version definitions: Verdef { vd_version, vd_flags, vd_ndx, vd_cnt,
    // vd_hash, vd_aux, vd_next } each followed by its Verdaux { vda_name,
    // vda_next }.
    for (k, (flags, name, off)) in [(1u16, SONAME, soname_off), (0, version, version_off)]
        .into_iter()
        .enumerate()
    {
        let d = VERDEF + k as u64 * 28;
        w16(&mut b, d, 1); // vd_version
        w16(&mut b, d + 2, flags); // VER_FLG_BASE for the soname
        w16(&mut b, d + 4, k as u16 + 1); // vd_ndx
        w16(&mut b, d + 6, 1); // vd_cnt
        w32(&mut b, d + 8, elf_hash(name)); // vd_hash
        w32(&mut b, d + 12, 20); // vd_aux: the Verdaux right after
        w32(&mut b, d + 16, if k == 0 { 28 } else { 0 }); // vd_next
        w32(&mut b, d + 20, off as u32); // vda_name
        w32(&mut b, d + 24, 0); // vda_next
    }

    // Dynamic symbols. sym[0] is the reserved null entry (already zero); each
    // exported function follows. st_info = (STB_GLOBAL<<4)|STT_FUNC = 0x12;
    // st_shndx = 1 (defined in the single load segment).
    for (i, s) in syms.iter().enumerate() {
        let sym = DYNSYM + (i as u64 + 1) * 24;
        w32(&mut b, sym, name_offs[i] as u32); // st_name
        b[sym as usize + 4] = 0x12; // st_info
        w16(&mut b, sym + 6, 1); // st_shndx
        w64(&mut b, sym + 8, TEXT + s.off); // st_value
        let end = syms.get(i + 1).map_or(code.len() as u64, |n| n.off);
        w64(&mut b, sym + 16, end - s.off); // st_size
    }

    // Dynamic section.
    let dyn_entries: [(u64, u64); DYN_ENTRIES as usize] = [
        (4, HASH),             // DT_HASH
        (5, DYNSTR),           // DT_STRTAB
        (6, DYNSYM),           // DT_SYMTAB
        (10, strsz),           // DT_STRSZ
        (11, 24),              // DT_SYMENT
        (0x6fff_fff0, VERSYM), // DT_VERSYM
        (0x6fff_fffc, VERDEF), // DT_VERDEF
        (0x6fff_fffd, 2),      // DT_VERDEFNUM
        (0, 0),                // DT_NULL
    ];
    for (i, (tag, val)) in dyn_entries.iter().enumerate() {
        let o = DYNAMIC + (i as u64) * 16;
        w64(&mut b, o, *tag);
        w64(&mut b, o + 8, *val);
    }

    // Guard the fixed layout against overlap as the table grows.
    debug_assert!(
        HASH + 8 + nchain * 4 <= DYNSYM,
        "hash table overlaps dynsym"
    );
    debug_assert!(DYNSYM + nchain * 24 <= VERSYM, "dynsym overlaps versym");
    debug_assert!(VERSYM + nchain * 2 <= VERDEF, "versym overlaps verdef");
    debug_assert!(DYNSTR + strsz <= DYNAMIC, "dynstr overlaps dynamic");
    debug_assert!(TEXT as usize + code.len() <= PAGE, "code overruns the page");

    // Code, with the vvar VA patched into each `movabs` immediate.
    b[TEXT as usize..TEXT as usize + code.len()].copy_from_slice(code);
    for &p in patches {
        assert_eq!(
            &b[TEXT as usize + p..TEXT as usize + p + 8],
            &0x1122_3344_5566_7788u64.to_le_bytes(),
            "VVAR_PATCH offset must land on the movabs sentinel"
        );
        w64(&mut b, TEXT + p as u64, vvar_va);
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse the built image the way musl's `__vdsosym` / glibc's `setup_vdso`
    /// do and confirm every exported symbol resolves to its code offset — a
    /// regression guard on the ELF.
    /// The hashes Go's runtime looks the versions up by (`vdsoLinuxVersion`).
    #[test]
    fn version_hashes_are_the_ones_runtimes_expect() {
        assert_eq!(elf_hash("LINUX_2.6"), 0x3ae_75f6);
        assert_eq!(elf_hash("LINUX_2.6.39"), 0x75f_cb89);
    }

    #[test]
    fn image_exports_all_clock_symbols() {
        check_image(&build_image(0xF_FFE4_9000), 62, SYMS, &VVAR_PATCH);
    }

    #[test]
    fn aarch64_image_exports_the_arm64_symbols() {
        let img = build_image_aarch64(0xF_FFE4_9000);
        check_image(&img, 183, SYMS_AARCH64, &VVAR_PATCH_AARCH64);
        // The vvar literal is 8-aligned, as `ldr x9, <literal>` needs.
        assert_eq!((TEXT as usize + VVAR_PATCH_AARCH64[0]) % 8, 0);
        // A signal handler returns through `__kernel_rt_sigreturn`, which
        // is where the kernel says it is: `mov x8, #139; svc #0`.
        let at = RT_SIGRETURN_AARCH64 as usize;
        assert_eq!(
            img[at..at + 8],
            [0x68, 0x11, 0x80, 0xd2, 0x01, 0x00, 0x00, 0xd4]
        );
        let sym = SYMS_AARCH64
            .iter()
            .find(|s| s.name == "__kernel_rt_sigreturn")
            .unwrap();
        assert_eq!(TEXT + sym.off, RT_SIGRETURN_AARCH64);
    }

    fn check_image(img: &[u8; PAGE], machine: u16, syms: &[Sym], patches: &[usize]) {
        let vvar = 0xF_FFE4_9000u64;
        assert_eq!(u16::from_le_bytes([img[18], img[19]]), machine);
        // ELF magic + ET_DYN.
        assert_eq!(&img[0..4], &[0x7f, b'E', b'L', b'F']);
        assert_eq!(u16::from_le_bytes([img[16], img[17]]), 3);

        // Walk PT_DYNAMIC → collect DT_HASH/DT_STRTAB/DT_SYMTAB.
        let phoff = u64::from_le_bytes(img[32..40].try_into().unwrap());
        let (mut hash, mut strtab, mut symtab, mut versym, mut verdef) =
            (0u64, 0u64, 0u64, 0u64, 0u64);
        for i in 0..2u64 {
            let p = (phoff + i * 56) as usize;
            if u32::from_le_bytes(img[p..p + 4].try_into().unwrap()) == 2 {
                let mut d = u64::from_le_bytes(img[p + 8..p + 16].try_into().unwrap());
                loop {
                    let tag =
                        u64::from_le_bytes(img[d as usize..d as usize + 8].try_into().unwrap());
                    let val = u64::from_le_bytes(
                        img[d as usize + 8..d as usize + 16].try_into().unwrap(),
                    );
                    match tag {
                        4 => hash = val,
                        5 => strtab = val,
                        6 => symtab = val,
                        0x6fff_fff0 => versym = val,
                        0x6fff_fffc => verdef = val,
                        0 => break,
                        _ => {}
                    }
                    d += 16;
                }
            }
        }
        assert!(hash != 0 && strtab != 0 && symtab != 0 && versym != 0 && verdef != 0);
        let rd16 = |o: u64| u16::from_le_bytes([img[o as usize], img[o as usize + 1]]);
        let rd32 = |o: u64| u32::from_le_bytes(img[o as usize..o as usize + 4].try_into().unwrap());
        let cstr = |o: u64| {
            let start = (strtab + o) as usize;
            let end = img[start..].iter().position(|&c| c == 0).unwrap() + start;
            String::from_utf8_lossy(&img[start..end]).into_owned()
        };
        // Walk the version definitions as musl's `checkver` and Go's
        // `vdsoFindVersion` do: the base, then the symbols' version.
        let mut names = Vec::new();
        let mut d = verdef;
        loop {
            assert_eq!(rd16(d), 1, "vd_version");
            let name = cstr(u64::from(rd32(d + u64::from(rd32(d + 12)))));
            assert_eq!(rd32(d + 8), elf_hash(&name), "vd_hash of {name}");
            names.push((rd16(d + 4), rd16(d + 2), name));
            match rd32(d + 16) {
                0 => break,
                n => d += u64::from(n),
            }
        }
        let want = if machine == 62 {
            "LINUX_2.6"
        } else {
            "LINUX_2.6.39"
        };
        assert_eq!(
            names,
            vec![(1, 1, SONAME.to_string()), (2, 0, want.to_string())]
        );
        for i in 1..=syms.len() as u64 {
            assert_eq!(rd16(versym + i * 2), 2, "symbol {i} has the {want} version");
        }

        // Walk the whole hash chain from bucket 0 and match names, exactly as a
        // dynamic linker resolving against DT_HASH would.
        let nbucket = u32::from_le_bytes(img[hash as usize..hash as usize + 4].try_into().unwrap());
        assert_eq!(nbucket, 1);
        let sym_name = |idx: u64| -> String {
            let s = (symtab + idx * 24) as usize;
            let n = u64::from(u32::from_le_bytes(img[s..s + 4].try_into().unwrap()));
            let start = (strtab + n) as usize;
            let end = img[start..].iter().position(|&c| c == 0).unwrap() + start;
            String::from_utf8_lossy(&img[start..end]).into_owned()
        };
        let val = |idx: u64| {
            u64::from_le_bytes(
                img[(symtab + idx * 24 + 8) as usize..(symtab + idx * 24 + 16) as usize]
                    .try_into()
                    .unwrap(),
            )
        };
        // Follow bucket[0] → chain until STN_UNDEF, collecting (name → value).
        let mut resolved = std::collections::HashMap::new();
        let mut idx = u64::from(u32::from_le_bytes(
            img[hash as usize + 8..hash as usize + 12]
                .try_into()
                .unwrap(),
        ));
        while idx != 0 {
            resolved.insert(sym_name(idx), val(idx));
            let chain = hash + 8 + u64::from(nbucket) * 4 + idx * 4;
            idx = u64::from(u32::from_le_bytes(
                img[chain as usize..chain as usize + 4].try_into().unwrap(),
            ));
        }
        // Every exported symbol resolves to the right code offset.
        for s in syms {
            assert_eq!(
                resolved.get(s.name),
                Some(&(TEXT + s.off)),
                "symbol {}",
                s.name
            );
        }
        assert_eq!(
            resolved.len(),
            syms.len(),
            "chain reaches exactly the exports"
        );

        // The vvar VA was patched into every immediate/literal.
        for &p in patches {
            let got = u64::from_le_bytes(
                img[(TEXT + p as u64) as usize..(TEXT + p as u64) as usize + 8]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(got, vvar);
        }
    }
}
