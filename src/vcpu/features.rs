//! The aarch64 CPU a guest is told it runs on: the one source of its
//! advertised features.
//!
//! Linux tells a program what the CPU can do three ways — `AT_HWCAP`/
//! `AT_HWCAP2` in the auxiliary vector, EL0 `MRS` of the identification
//! registers (trapped and emulated, `HWCAP_CPUID`), and the `Features` line of
//! `/proc/cpuinfo` — and derives all three from the same sanitised ID
//! registers. [`CpuFeatures`] is those registers; the hwcaps
//! ([`CpuFeatures::hwcaps`]), the `MRS` answers
//! ([`CpuFeatures::el0_id_register`]) and the `cpuinfo` names (which are the
//! hwcaps' names) all come from it, so they can't disagree. Each backend says
//! which CPU it is ([`super::Backend::cpu_features`]): a guest library that
//! picks code paths from them (OpenSSL, glibc's string functions) must only
//! be offered what the backend actually executes.
//!
//! An x86-64 guest is told the same way, from [`X86Cpuid`]: the `CPUID`
//! feature words of the CPU the backend executes, from which its
//! `AT_HWCAP` (leaf 1 `EDX`, for 64-bit and i386 programs alike) and the
//! `flags` line of `/proc/cpuinfo` are derived ([`CpuFeatures::x86_hwcaps`],
//! [`CpuFeatures::x86_flags`]); the guest's own `CPUID` is answered by the
//! backend, which must agree with them. 32-bit ARM (AArch32) tasks don't read
//! this: their hwcaps are fixed (`loader::compat_hwcaps`).

/// The guest-visible aarch64 identification registers, as Linux's EL0
/// emulation reports them (the sanitised, user-visible fields only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CpuFeatures {
    /// `MIDR_EL1`.
    pub midr: u64,
    /// `ID_AA64PFR0_EL1`: `FP`, `AdvSIMD` (half precision at 1), `DIT`.
    pub id_aa64pfr0: u64,
    /// `ID_AA64ISAR0_EL1`: the crypto, CRC32, atomics, dot-product, … fields.
    pub id_aa64isar0: u64,
    /// `ID_AA64ISAR1_EL1`: `DPB`, `JSCVT`, `FCMA`, `LRCPC`, `FRINTTS`, `SB`,
    /// `BF16`, `I8MM`, pointer authentication.
    pub id_aa64isar1: u64,
    /// `ID_AA64MMFR2_EL1`: `AT` (LSE2's unaligned atomicity, `USCAT`).
    pub id_aa64mmfr2: u64,
    /// What an x86-64 guest's `CPUID` reports (unused for an aarch64 one).
    pub x86: X86Cpuid,
}

/// The `CPUID` feature words an x86-64 guest sees: what the backend's CPU
/// executes, and so what the guest's `AT_HWCAP` and `/proc/cpuinfo` say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct X86Cpuid {
    /// Leaf 1 `ECX`: SSE3 … AVX, F16C, RDRAND (`OSXSAVE`, bit 27, is the
    /// operating system's: set, since the guest's state is saved with
    /// `XSAVE`).
    pub leaf1_ecx: u32,
    /// Leaf 1 `EDX`: FPU … SSE2 — Linux's x86 `AT_HWCAP`.
    pub leaf1_edx: u32,
    /// Leaf 7 subleaf 0 `EBX`: BMI1, AVX2, BMI2, ADX, SHA, …
    pub leaf7_ebx: u32,
    /// Leaf 7 subleaf 0 `ECX`: VAES, VPCLMULQDQ, RDPID, …
    pub leaf7_ecx: u32,
    /// Leaf `0x8000_0001` `ECX`: `LAHF`/`SAHF` in 64-bit mode, `LZCNT`, …
    pub ext1_ecx: u32,
    /// Leaf `0x8000_0001` `EDX`: `SYSCALL`, NX, `RDTSCP`, long mode.
    pub ext1_edx: u32,
    /// Leaf `0xD` subleaf 1 `EAX`: `XSAVEOPT`, `XSAVEC` (glibc's lazy
    /// binding saves registers with it when it's there), `XGETBV` with
    /// `ECX` = 1, `XSAVES`.
    pub leafd1_eax: u32,
    /// The `XSAVE` state components the guest's `XCR0` enables (x87, SSE,
    /// AVX, …), as leaf `0xD` subleaf 0 reports them.
    pub xcr0: u64,
}

impl X86Cpuid {
    /// What every nixvm x86-64 backend runs: nixvm's interpreter's words
    /// without `RDRAND` and `RDTSCP`, which rsemu's x86 core lacks. The CPU
    /// model `NIXVM_CPU=baseline` gives a KVM guest, so that a snapshot of
    /// it restores on any backend (docs/snapshot.md).
    pub const BASELINE: Self = Self {
        // (No `XSAVEOPT`/`XSAVEC`/`XSAVES`, and x87|SSE|AVX state: the
        // interpreter's, from `..`.)
        leaf1_ecx: Self::INTERP.leaf1_ecx & !(1 << 30),
        ext1_edx: Self::INTERP.ext1_edx & !(1 << 27),
        ..Self::INTERP
    };

    /// nixvm's own x86-64 interpreter (`interp_x86`'s `CPUID`): x86-64-v3
    /// (AVX2, FMA, F16C, BMI1/2, `LZCNT`, `MOVBE`) plus `RDRAND` and
    /// `RDTSCP`; no AES-NI, `PCLMULQDQ`, SHA, ADX or AVX-512. The default
    /// for any backend that doesn't say otherwise.
    pub const INTERP: Self = Self {
        // SSE3, FMA, SSSE3, CX16, SSE4.1, SSE4.2, MOVBE, POPCNT, XSAVE,
        // OSXSAVE, AVX, F16C, RDRAND.
        leaf1_ecx: 1
            | 1 << 9
            | 1 << 12
            | 1 << 13
            | 1 << 19
            | 1 << 20
            | 1 << 22
            | 1 << 23
            | 1 << 26
            | 1 << 27
            | 1 << 28
            | 1 << 29
            | 1 << 30,
        // FPU, PSE, TSC, MSR, PAE, CX8, PGE, CMOV, CLFSH, MMX, FXSR, SSE,
        // SSE2.
        leaf1_edx: 1
            | 1 << 3
            | 1 << 4
            | 1 << 5
            | 1 << 6
            | 1 << 8
            | 1 << 13
            | 1 << 15
            | 1 << 19
            | 1 << 23
            | 1 << 24
            | 1 << 25
            | 1 << 26,
        // BMI1, AVX2, BMI2.
        leaf7_ebx: 1 << 3 | 1 << 5 | 1 << 8,
        leaf7_ecx: 0,
        // LAHF-SAHF, ABM (LZCNT).
        ext1_ecx: 1 | 1 << 5,
        // SYSCALL, NX, RDTSCP, LM.
        ext1_edx: 1 << 11 | 1 << 20 | 1 << 27 | 1 << 29,
        // Plain `XSAVE`/`XRSTOR` only.
        leafd1_eax: 0,
        // x87, SSE, AVX.
        xcr0: 0b111,
    };
}

impl Default for CpuFeatures {
    /// [`CpuFeatures::INTERP`].
    fn default() -> Self {
        Self::INTERP
    }
}

impl CpuFeatures {
    /// nixvm's own aarch64 interpreter: an Arm Neoverse-N1 `MIDR` with every
    /// feature the interpreter implements (each verified against hardware by
    /// `tests/aarch64_diff.rs`). The default for any backend that doesn't
    /// say otherwise.
    pub const INTERP: Self = Self {
        // An Arm Neoverse-N1 r0p0 (implementer 0x41, part 0xD0C) — a plain
        // v8.2 server core; nothing in userland keys behaviour off it beyond
        // errata/tuning tables, and those only on exact matches.
        midr: 0x410F_D0C0,
        // `EL0`=`EL1`=1 (AArch64 only), `FP`=`AdvSIMD`=1 (with
        // half-precision arithmetic), `DIT`=1.
        id_aa64pfr0: 0x0001_0000_0011_0011,
        // `AES`=2 (AES + PMULL), `SHA1`=1, `SHA2`=2 (SHA-256 + SHA-512),
        // `CRC32`=1, `Atomic`=2 (LSE), `RDM`=1, `SHA3`=1, `DP`=1, `FHM`=1,
        // `TS`=2 (FlagM + FlagM2); SM3/SM4, TME, TLB and RNDR absent.
        id_aa64isar0: 0x0021_1001_1021_2120,
        // `DPB`=2 (DC CVAP + CVADP), `JSCVT`=1, `FCMA`=1, `LRCPC`=2 (LDAPR +
        // LDAPUR/STLUR), `FRINTTS`=1, `SB`=1, `BF16`=1, `I8MM`=1; no pointer
        // authentication.
        id_aa64isar1: 0x0010_1011_0021_1002,
        // `AT`=1 — LSE2's unaligned single-copy atomicity (`HWCAP_USCAT`).
        id_aa64mmfr2: 1 << 32,
        x86: X86Cpuid::INTERP,
    };

    /// What every nixvm aarch64 backend runs: rsemu's Neoverse-N1 part —
    /// Armv8.0 FP and Advanced SIMD (no half precision), CRC32 and LSE
    /// atomics; no crypto, dot product, `DIT`, nothing in `ID_AA64ISAR1_EL1`
    /// or `ID_AA64MMFR2_EL1`. The CPU model `NIXVM_CPU=baseline` gives an
    /// aarch64 guest on nixvm's interpreter or HVF ([`CpuFeatures::model`]),
    /// so that a snapshot of it restores on any backend (docs/snapshot.md),
    /// as [`X86Cpuid::BASELINE`] is for x86-64.
    pub const BASELINE: Self = Self {
        midr: Self::INTERP.midr,
        // `EL0`=`EL1`=1, `FP`=`AdvSIMD`=0 (present, no half precision).
        id_aa64pfr0: 0x11,
        // `CRC32`=1, `Atomic`=2.
        id_aa64isar0: 1 << 16 | 2 << 20,
        id_aa64isar1: 0,
        id_aa64mmfr2: 0,
        x86: X86Cpuid::INTERP,
    };

    /// The aarch64 CPU nixvm's interpreter and HVF tell a guest about:
    /// [`CpuFeatures::INTERP`], or [`CpuFeatures::BASELINE`]'s ID registers
    /// with `NIXVM_CPU=baseline` (for snapshots that restore on every
    /// backend). The x86 words are [`X86Cpuid::INTERP`] either way (KVM reads
    /// `NIXVM_CPU` itself).
    #[must_use]
    pub fn model() -> Self {
        if crate::env::var("NIXVM_CPU").as_deref() == Some("baseline") {
            Self::BASELINE
        } else {
            Self::INTERP
        }
    }

    /// A CPU with the given `MIDR_EL1`, `ID_AA64PFR0_EL1` and
    /// `ID_AA64ISAR0_EL1`, and nothing in `ID_AA64ISAR1_EL1`/
    /// `ID_AA64MMFR2_EL1`.
    #[must_use]
    pub const fn new(midr: u64, id_aa64pfr0: u64, id_aa64isar0: u64) -> Self {
        Self {
            midr,
            id_aa64pfr0,
            id_aa64isar0,
            id_aa64isar1: 0,
            id_aa64mmfr2: 0,
            x86: X86Cpuid::INTERP,
        }
    }

    /// The same CPU, with `x86` as its x86-64 `CPUID` words.
    #[must_use]
    pub const fn with_x86(mut self, x86: X86Cpuid) -> Self {
        self.x86 = x86;
        self
    }

    /// The `AT_HWCAP`/`AT_HWCAP2` words of an x86-64 or i386 program on this
    /// CPU: Linux's are `CPUID` leaf 1 `EDX` and nothing (`ELF_HWCAP`,
    /// `arch/x86/include/asm/elf.h`; `HWCAP2_FSGSBASE` only with the
    /// instructions enabled, which they aren't).
    #[must_use]
    pub const fn x86_hwcaps(&self) -> (u64, u64) {
        (self.x86.leaf1_edx as u64, 0)
    }

    /// The `flags` line of an x86 `/proc/cpuinfo`: the name of every
    /// feature [`Self::x86`] reports, in Linux's order (`x86_cap_flags`:
    /// leaf 1 `EDX`, `0x8000_0001` `EDX`, Linux's own synthetic flags, leaf
    /// 1 `ECX`, `0x8000_0001` `ECX`, leaf 7 `EBX`, leaf `0xD` subleaf 1
    /// `EAX`, leaf 7 `ECX`).
    #[must_use]
    pub fn x86_flags(&self) -> String {
        let c = &self.x86;
        let mut out: Vec<&str> = Vec::new();
        let mut word = |w: u32, names: &[(u32, &'static str)]| {
            out.extend(
                names
                    .iter()
                    .filter(|&&(bit, _)| w >> bit & 1 == 1)
                    .map(|&(_, n)| n),
            );
        };
        word(c.leaf1_edx, X86_LEAF1_EDX);
        word(c.ext1_edx, X86_EXT1_EDX);
        // Linux's synthetic word: the TSC ticks at a constant rate, string
        // moves are good, `NOPL` exists, and `CPUID` does.
        word(
            u32::MAX,
            &[
                (0, "constant_tsc"),
                (1, "rep_good"),
                (2, "nopl"),
                (3, "cpuid"),
            ],
        );
        word(c.leaf1_ecx, X86_LEAF1_ECX);
        word(c.ext1_ecx, X86_EXT1_ECX);
        word(c.leaf7_ebx, X86_LEAF7_EBX);
        word(c.leafd1_eax, X86_LEAFD1_EAX);
        word(c.leaf7_ecx, X86_LEAF7_ECX);
        out.join(" ")
    }

    /// What an EL0 `MRS` of the CPU identification register `key`
    /// (`op0:op1:CRn:CRm:op2`, instruction bits 20:5) reads under Linux,
    /// which traps and emulates those reads (`HWCAP_CPUID`). `None` outside
    /// the ID space.
    #[must_use]
    pub const fn el0_id_register(&self, key: u32) -> Option<u64> {
        Some(match key {
            MIDR_EL1 => self.midr,
            // Linux's `SYS_MPIDR_SAFE_VAL`: only the RES1 bit 31.
            MPIDR_EL1 => 1 << 31,
            REVIDR_EL1 => 0,
            ID_AA64PFR0_EL1 => self.id_aa64pfr0,
            ID_AA64ISAR0_EL1 => self.id_aa64isar0,
            // Linux exposes only `DebugVer`, as its safe value 6 (Armv8
            // debug).
            ID_AA64DFR0_EL1 => 0x6,
            // Every field hidden from EL0, so Linux reports the safe values —
            // `TGran4`/`TGran64` = 0xf ("not implemented"), the rest 0.
            ID_AA64MMFR0_EL1 => 0xFF00_0000,
            ID_AA64ISAR1_EL1 => self.id_aa64isar1,
            ID_AA64MMFR2_EL1 => self.id_aa64mmfr2,
            // The rest of the ID space (op0=3, op1=0, CRn=0, CRm=1..7) reads
            // as zero: AArch32 ID registers, and the AArch64 ones whose every
            // user-visible field is "not implemented" (ISAR2, PFR1, MMFR1,
            // ZFR0, …).
            k if k & 0xff80 == 0xc000 && matches!((k >> 3) & 0xf, 1..=7) => 0,
            _ => return None,
        })
    }

    /// The `AT_HWCAP`/`AT_HWCAP2` words of this CPU, derived from its ID
    /// registers the way Linux does (`arm64_elf_hwcaps[]` in
    /// `arch/arm64/kernel/cpufeature.c`); `/proc/cpuinfo`'s `Features` line
    /// names exactly these bits.
    #[must_use]
    pub const fn hwcaps(&self) -> (u64, u64) {
        let pfr0 = self.id_aa64pfr0;
        let isar0 = self.id_aa64isar0;
        let isar1 = self.id_aa64isar1;
        let mmfr2 = self.id_aa64mmfr2;
        let mut h = 0u64;
        let mut h2 = 0u64;
        // `FP`/`AdvSIMD` are signed: 0xf is "not implemented", 0 the base
        // feature, 1 with half precision.
        let fp = sfield(pfr0, 16);
        let simd = sfield(pfr0, 20);
        set(&mut h, 0, fp >= 0); // FP
        set(&mut h, 9, fp >= 1); // FPHP
        set(&mut h, 1, simd >= 0); // ASIMD
        set(&mut h, 10, simd >= 1); // ASIMDHP
        set(&mut h, 24, field(pfr0, 48) >= 1); // DIT
        set(&mut h, 3, field(isar0, 4) >= 1); // AES
        set(&mut h, 4, field(isar0, 4) >= 2); // PMULL
        set(&mut h, 5, field(isar0, 8) >= 1); // SHA1
        set(&mut h, 6, field(isar0, 12) >= 1); // SHA2
        set(&mut h, 21, field(isar0, 12) >= 2); // SHA512
        set(&mut h, 7, field(isar0, 16) >= 1); // CRC32
        set(&mut h, 8, field(isar0, 20) >= 2); // ATOMICS
        set(&mut h, 12, field(isar0, 28) >= 1); // ASIMDRDM
        set(&mut h, 17, field(isar0, 32) >= 1); // SHA3
        set(&mut h, 18, field(isar0, 36) >= 1); // SM3
        set(&mut h, 19, field(isar0, 40) >= 1); // SM4
        set(&mut h, 20, field(isar0, 44) >= 1); // ASIMDDP
        set(&mut h, 23, field(isar0, 48) >= 1); // ASIMDFHM
        set(&mut h, 27, field(isar0, 52) >= 1); // FLAGM
        set(&mut h2, 7, field(isar0, 52) >= 2); // FLAGM2
        set(&mut h2, 16, field(isar0, 60) >= 1); // RNG
        set(&mut h, 16, field(isar1, 0) >= 1); // DCPOP
        set(&mut h2, 0, field(isar1, 0) >= 2); // DCPODP
        // Address authentication: `APA` (7:4) or `API` (11:8); generic: `GPA`
        // (27:24) or `GPI` (31:28).
        set(&mut h, 30, field(isar1, 4) >= 1 || field(isar1, 8) >= 1); // PACA
        set(&mut h, 31, field(isar1, 24) >= 1 || field(isar1, 28) >= 1); // PACG
        set(&mut h, 13, field(isar1, 12) >= 1); // JSCVT
        set(&mut h, 14, field(isar1, 16) >= 1); // FCMA
        set(&mut h, 15, field(isar1, 20) >= 1); // LRCPC
        set(&mut h, 26, field(isar1, 20) >= 2); // ILRCPC
        set(&mut h2, 8, field(isar1, 32) >= 1); // FRINT
        set(&mut h, 29, field(isar1, 36) >= 1); // SB
        set(&mut h2, 14, field(isar1, 44) >= 1); // BF16
        set(&mut h2, 15, field(isar1, 48) >= 1); // DGH
        set(&mut h2, 13, field(isar1, 52) >= 1); // I8MM
        set(&mut h, 25, field(mmfr2, 32) >= 1); // USCAT
        // EL0 reads of the ID registers are always emulated.
        set(&mut h, 11, true); // CPUID
        (h, h2)
    }
}

// Linux's `/proc/cpuinfo` names of the `CPUID` feature bits
// (`arch/x86/include/asm/cpufeatures.h`), for the bits a CPU nixvm offers
// can have. `OSXSAVE` has no name there.
/// The `CPUID` feature bits `saw` has and `has` lacks, by their Linux flag
/// names (`CPUID.<leaf>:<reg> bit N` for one without a name here): what a
/// guest that saw `saw` may use and a CPU that is `has` can't run. Bits
/// describing the operating system or the machine rather than instructions
/// (`OSXSAVE`, the hypervisor bit, APIC, machine-check, …, and AMD's copies
/// of leaf 1's in leaf `0x8000_0001`) don't count.
pub(crate) fn x86_missing(saw: &X86Cpuid, has: &X86Cpuid) -> Vec<String> {
    // Leaf 1 EDX: FPU, TSC, CX8, CMOV, MMX, FXSR, SSE, SSE2 are code paths.
    const LEAF1_EDX: u32 = 1 | 1 << 4 | 1 << 8 | 1 << 15 | 1 << 23 | 1 << 24 | 1 << 25 | 1 << 26;
    // Leaf 1 ECX without DTES64, MONITOR, DS-CPL, VMX, SMX, EST, TM2, CNXT-ID,
    // xTPR, PDCM, PCID, DCA, x2APIC, TSC-deadline, OSXSAVE, hypervisor.
    const LEAF1_ECX: u32 = !(1 << 2
        | 1 << 3
        | 1 << 4
        | 1 << 5
        | 1 << 6
        | 1 << 7
        | 1 << 8
        | 1 << 10
        | 1 << 14
        | 1 << 15
        | 1 << 17
        | 1 << 18
        | 1 << 21
        | 1 << 24
        | 1 << 27
        | 1 << 31);
    // Leaf 0x8000_0001 EDX: SYSCALL, NX, MMXEXT, RDTSCP, LM, 3DNow!.
    const EXT1_EDX: u32 = 1 << 11 | 1 << 20 | 1 << 22 | 1 << 27 | 1 << 29 | 1 << 30 | 1 << 31;
    let words = [
        (
            "1:EDX",
            saw.leaf1_edx & !has.leaf1_edx & LEAF1_EDX,
            X86_LEAF1_EDX,
        ),
        (
            "1:ECX",
            saw.leaf1_ecx & !has.leaf1_ecx & LEAF1_ECX,
            X86_LEAF1_ECX,
        ),
        ("7:EBX", saw.leaf7_ebx & !has.leaf7_ebx, X86_LEAF7_EBX),
        ("7:ECX", saw.leaf7_ecx & !has.leaf7_ecx, X86_LEAF7_ECX),
        ("80000001:ECX", saw.ext1_ecx & !has.ext1_ecx, X86_EXT1_ECX),
        (
            "D.1:EAX",
            saw.leafd1_eax & !has.leafd1_eax & 0xf,
            X86_LEAFD1_EAX,
        ),
        (
            "80000001:EDX",
            saw.ext1_edx & !has.ext1_edx & EXT1_EDX,
            X86_EXT1_EDX,
        ),
    ];
    let mut out = Vec::new();
    // State components first: an `XSAVE` area the restored guest's would
    // be laid out for.
    for bit in (0..64).filter(|b| (saw.xcr0 & !has.xcr0) >> b & 1 == 1) {
        out.push(
            X86_XCR0
                .iter()
                .find(|(b, _)| *b == bit)
                .map_or_else(|| format!("XCR0 bit {bit}"), |(_, n)| format!("XCR0.{n}")),
        );
    }
    for (word, bits, names) in words {
        for bit in (0..32).filter(|b| bits >> b & 1 == 1) {
            out.push(names.iter().find(|(b, _)| *b == bit).map_or_else(
                || format!("CPUID.{word} bit {bit}"),
                |(_, n)| (*n).to_string(),
            ));
        }
    }
    out
}

/// The aarch64 features `saw` has and `has` lacks: each user-visible ID
/// register field at a higher level in `saw`, by name (`ID_AA64ISAR0_EL1.AES
/// = 2 (have 0)`). `FP` and `AdvSIMD` are signed (0xf: not implemented); the
/// exception-level fields of `ID_AA64PFR0_EL1` describe the machine, not
/// instructions, and don't count, nor does `MIDR_EL1`.
pub(crate) fn aarch64_missing(saw: &CpuFeatures, has: &CpuFeatures) -> Vec<String> {
    const PFR0: &[(u32, &str)] = &[(16, "FP"), (20, "AdvSIMD"), (48, "DIT")];
    const ISAR0: &[(u32, &str)] = &[
        (4, "AES"),
        (8, "SHA1"),
        (12, "SHA2"),
        (16, "CRC32"),
        (20, "Atomic"),
        (28, "RDM"),
        (32, "SHA3"),
        (36, "SM3"),
        (40, "SM4"),
        (44, "DP"),
        (48, "FHM"),
        (52, "TS"),
        (60, "RNDR"),
    ];
    const ISAR1: &[(u32, &str)] = &[
        (0, "DPB"),
        (4, "APA"),
        (8, "API"),
        (12, "JSCVT"),
        (16, "FCMA"),
        (20, "LRCPC"),
        (24, "GPA"),
        (28, "GPI"),
        (32, "FRINTTS"),
        (36, "SB"),
        (44, "BF16"),
        (48, "DGH"),
        (52, "I8MM"),
    ];
    const MMFR2: &[(u32, &str)] = &[(32, "AT")];
    let regs = [
        ("ID_AA64PFR0_EL1", saw.id_aa64pfr0, has.id_aa64pfr0, PFR0),
        (
            "ID_AA64ISAR0_EL1",
            saw.id_aa64isar0,
            has.id_aa64isar0,
            ISAR0,
        ),
        (
            "ID_AA64ISAR1_EL1",
            saw.id_aa64isar1,
            has.id_aa64isar1,
            ISAR1,
        ),
        (
            "ID_AA64MMFR2_EL1",
            saw.id_aa64mmfr2,
            has.id_aa64mmfr2,
            MMFR2,
        ),
    ];
    let mut out = Vec::new();
    for (reg, s, h, names) in regs {
        for shift in (0..64).step_by(4) {
            let name = names.iter().find(|(b, _)| *b == shift).map(|(_, n)| *n);
            if reg == "ID_AA64PFR0_EL1" && name.is_none() {
                continue;
            }
            let signed = matches!(name, Some("FP" | "AdvSIMD"));
            let (a, b) = if signed {
                (sfield(s, shift), sfield(h, shift))
            } else {
                (field(s, shift) as i64, field(h, shift) as i64)
            };
            if a > b {
                let what =
                    name.map_or_else(|| format!("[{}:{shift}]", shift + 3), |n| format!(".{n}"));
                out.push(format!("{reg}{what} = {a} (have {b})"));
            }
        }
    }
    out
}

const X86_LEAF1_EDX: &[(u32, &str)] = &[
    (0, "fpu"),
    (1, "vme"),
    (2, "de"),
    (3, "pse"),
    (4, "tsc"),
    (5, "msr"),
    (6, "pae"),
    (7, "mce"),
    (8, "cx8"),
    (9, "apic"),
    (11, "sep"),
    (12, "mtrr"),
    (13, "pge"),
    (14, "mca"),
    (15, "cmov"),
    (16, "pat"),
    (17, "pse36"),
    (19, "clflush"),
    (23, "mmx"),
    (24, "fxsr"),
    (25, "sse"),
    (26, "sse2"),
    (28, "ht"),
];
const X86_EXT1_EDX: &[(u32, &str)] = &[
    (11, "syscall"),
    (20, "nx"),
    (26, "pdpe1gb"),
    (27, "rdtscp"),
    (29, "lm"),
];
const X86_LEAF1_ECX: &[(u32, &str)] = &[
    (0, "pni"),
    (1, "pclmulqdq"),
    (3, "monitor"),
    (9, "ssse3"),
    (12, "fma"),
    (13, "cx16"),
    (19, "sse4_1"),
    (20, "sse4_2"),
    (21, "x2apic"),
    (22, "movbe"),
    (23, "popcnt"),
    (25, "aes"),
    (26, "xsave"),
    (28, "avx"),
    (29, "f16c"),
    (30, "rdrand"),
    (31, "hypervisor"),
];
const X86_EXT1_ECX: &[(u32, &str)] = &[(0, "lahf_lm"), (5, "abm"), (8, "3dnowprefetch")];
const X86_LEAF7_EBX: &[(u32, &str)] = &[
    (0, "fsgsbase"),
    (3, "bmi1"),
    (5, "avx2"),
    (8, "bmi2"),
    (9, "erms"),
    (16, "avx512f"),
    (18, "rdseed"),
    (19, "adx"),
    (23, "clflushopt"),
    (29, "sha_ni"),
];
const X86_LEAF7_ECX: &[(u32, &str)] = &[(9, "vaes"), (10, "vpclmulqdq"), (22, "rdpid")];
const X86_LEAFD1_EAX: &[(u32, &str)] = &[
    (0, "xsaveopt"),
    (1, "xsavec"),
    (2, "xgetbv1"),
    (3, "xsaves"),
];
/// `XCR0`'s state components, by the names Linux's `xfeature_names` uses.
const X86_XCR0: &[(u32, &str)] = &[
    (0, "x87"),
    (1, "sse"),
    (2, "avx"),
    (3, "bndregs"),
    (4, "bndcsr"),
    (5, "opmask"),
    (6, "zmm_hi256"),
    (7, "hi16_zmm"),
    (9, "pkru"),
    (17, "amx_tilecfg"),
    (18, "amx_tiledata"),
];

/// The unsigned 4-bit ID field at `shift`.
const fn field(reg: u64, shift: u32) -> u64 {
    (reg >> shift) & 0xf
}

/// The signed 4-bit ID field at `shift`.
const fn sfield(reg: u64, shift: u32) -> i64 {
    ((reg << (60 - shift)) as i64) >> 60
}

const fn set(word: &mut u64, bit: u32, on: bool) {
    if on {
        *word |= 1 << bit;
    }
}

// System-register keys: `op0:op1:CRn:CRm:op2` (instruction bits 20:5).
const fn sysreg(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32) -> u32 {
    (op0 << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2
}
const MIDR_EL1: u32 = sysreg(3, 0, 0, 0, 0);
const MPIDR_EL1: u32 = sysreg(3, 0, 0, 0, 5);
const REVIDR_EL1: u32 = sysreg(3, 0, 0, 0, 6);
const ID_AA64PFR0_EL1: u32 = sysreg(3, 0, 0, 4, 0);
const ID_AA64DFR0_EL1: u32 = sysreg(3, 0, 0, 5, 0);
const ID_AA64ISAR0_EL1: u32 = sysreg(3, 0, 0, 6, 0);
const ID_AA64ISAR1_EL1: u32 = sysreg(3, 0, 0, 6, 1);
const ID_AA64MMFR0_EL1: u32 = sysreg(3, 0, 0, 7, 0);
const ID_AA64MMFR2_EL1: u32 = sysreg(3, 0, 0, 7, 2);

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::abi::Arch;
    use crate::vcpu::mem::{PAGE_SIZE, Prot};
    use crate::vcpu::{Backend, Exit, GuestMemory};

    /// `cpuid` for `leaf`/`sub` on a vcpu of `backend` (an x86-64 one):
    /// `(eax, ebx, ecx, edx)`.
    pub(crate) fn cpuid_on(backend: &dyn Backend, leaf: u32, sub: u32) -> (u32, u32, u32, u32) {
        const CODE: u64 = 0x1_0000;
        // mov eax, leaf; mov ecx, sub; cpuid; mov esi, ecx; syscall (which
        // writes rcx)
        let mut code = vec![0xB8];
        code.extend_from_slice(&leaf.to_le_bytes());
        code.push(0xB9);
        code.extend_from_slice(&sub.to_le_bytes());
        code.extend_from_slice(&[0x0F, 0xA2, 0x89, 0xCE, 0x0F, 0x05]);
        let mut mem = GuestMemory::new(0, 0x40_0000);
        mem.set_guest_arch(Arch::X86_64).unwrap();
        mem.map(CODE, PAGE_SIZE, Prot::rx()).unwrap();
        mem.write_init(CODE, &code).unwrap();
        let mut vcpu = backend.new_vcpu(CODE, 0x3_0000).unwrap();
        loop {
            match vcpu.run(&mut mem).unwrap() {
                Exit::Interrupted => {}
                Exit::Syscall => break,
                e => panic!("cpuid: {e:?}"),
            }
        }
        let r = |i| vcpu.reg(i) as u32;
        (r(0), r(3), r(6), r(2))
    }

    /// nixvm's x86 interpreter answers `CPUID` with [`X86Cpuid::INTERP`].
    #[test]
    fn interp_x86_cpuid_is_its_advertised_cpu() {
        let backend = crate::vcpu::interp_x86::X86Backend::new(Arch::X86_64).unwrap();
        let c = X86Cpuid::INTERP;
        let (_, _, ecx, edx) = cpuid_on(&backend, 1, 0);
        assert_eq!((ecx, edx), (c.leaf1_ecx, c.leaf1_edx));
        let (_, ebx, ecx, _) = cpuid_on(&backend, 7, 0);
        assert_eq!((ebx, ecx), (c.leaf7_ebx, c.leaf7_ecx));
        let (_, _, ecx, edx) = cpuid_on(&backend, 0x8000_0001, 0);
        assert_eq!((ecx, edx), (c.ext1_ecx, c.ext1_edx));
        let (eax, _, _, edx) = cpuid_on(&backend, 0xD, 0);
        assert_eq!(u64::from(edx) << 32 | u64::from(eax), c.xcr0);
        assert_eq!(cpuid_on(&backend, 0xD, 1).0, c.leafd1_eax);
        assert_eq!(
            CpuFeatures::INTERP.x86_hwcaps(),
            (u64::from(c.leaf1_edx), 0)
        );
    }

    /// What a KVM guest may have used that the interpreter lacks includes
    /// the `XSAVE` variants and state components (leaf `0xD`).
    #[test]
    fn missing_x86_features_include_leaf_0xd() {
        let mut kvm = X86Cpuid::INTERP;
        kvm.leafd1_eax = 0xf;
        kvm.xcr0 = 0b1110_0111;
        let missing = x86_missing(&kvm, &X86Cpuid::INTERP);
        assert_eq!(
            missing,
            [
                "XCR0.opmask",
                "XCR0.zmm_hi256",
                "XCR0.hi16_zmm",
                "xsaveopt",
                "xsavec",
                "xgetbv1",
                "xsaves"
            ]
        );
        assert_eq!(x86_missing(&X86Cpuid::INTERP, &kvm), Vec::<String>::new());
        let flags = CpuFeatures::INTERP.with_x86(kvm).x86_flags();
        assert!(flags.contains(" xsaveopt xsavec xgetbv1 xsaves"), "{flags}");
    }

    #[test]
    fn x86_flags_name_the_cpuid_bits() {
        let flags = CpuFeatures::INTERP.x86_flags();
        assert!(flags.starts_with("fpu pse tsc msr pae cx8 pge cmov clflush mmx fxsr sse sse2 "));
        for f in [
            "syscall nx rdtscp lm constant_tsc",
            "avx f16c rdrand lahf_lm abm bmi1 avx2 bmi2",
        ] {
            assert!(flags.contains(f), "{f} in {flags}");
        }
        assert!(
            !flags.contains("aes") && !flags.contains("pclmulqdq"),
            "{flags}"
        );
    }

    /// The interpreter's hwcaps are exactly what the loader advertised before
    /// they were derived from its ID registers.
    #[test]
    fn interp_hwcaps_are_unchanged() {
        assert_eq!(CpuFeatures::INTERP.hwcaps(), (0x2FB3_FFFB, 0x6181));
        assert_eq!(CpuFeatures::default(), CpuFeatures::INTERP);
    }

    #[test]
    fn interp_id_registers_are_unchanged() {
        let c = CpuFeatures::INTERP;
        assert_eq!(c.el0_id_register(MIDR_EL1), Some(0x410F_D0C0));
        assert_eq!(c.el0_id_register(MPIDR_EL1), Some(1 << 31));
        assert_eq!(
            c.el0_id_register(ID_AA64ISAR0_EL1),
            Some(0x0021_1001_1021_2120)
        );
        assert_eq!(
            c.el0_id_register(ID_AA64ISAR1_EL1),
            Some(0x0010_1011_0021_1002)
        );
        assert_eq!(
            c.el0_id_register(ID_AA64PFR0_EL1),
            Some(0x0001_0000_0011_0011)
        );
        assert_eq!(c.el0_id_register(ID_AA64MMFR2_EL1), Some(1 << 32));
        assert_eq!(c.el0_id_register(ID_AA64DFR0_EL1), Some(6));
        assert_eq!(c.el0_id_register(ID_AA64MMFR0_EL1), Some(0xFF00_0000));
        assert_eq!(c.el0_id_register(sysreg(3, 0, 0, 4, 1)), Some(0)); // PFR1
        assert_eq!(c.el0_id_register(sysreg(3, 3, 4, 2, 0)), None); // NZCV
    }

    /// A bare FP + SIMD + CRC32 + LSE part (rsemu's): no crypto, no half
    /// precision, nothing from ISAR1.
    #[test]
    fn narrow_part_derives_narrow_hwcaps() {
        let c = CpuFeatures::new(0x410F_D0C0, 0x11, (1 << 16) | (2 << 20));
        let (h, h2) = c.hwcaps();
        // FP, ASIMD, CRC32, ATOMICS, CPUID.
        assert_eq!(h, (1 << 0) | (1 << 1) | (1 << 7) | (1 << 8) | (1 << 11));
        assert_eq!(h2, 0);
        // No FP at all: 0xf in `FP` and `AdvSIMD`.
        let none = CpuFeatures::new(0, 0xff_0011, 0);
        assert_eq!(none.hwcaps(), (1 << 11, 0));
    }

    /// The baseline is in every model, and the interpreter's extras are named.
    #[test]
    fn aarch64_missing_compares_fields() {
        let (base, interp) = (CpuFeatures::BASELINE, CpuFeatures::INTERP);
        assert_eq!(aarch64_missing(&base, &interp), Vec::<String>::new());
        assert_eq!(aarch64_missing(&base, &base), Vec::<String>::new());
        let m = aarch64_missing(&interp, &base);
        for f in [
            "ID_AA64PFR0_EL1.FP = 1 (have 0)",
            "ID_AA64PFR0_EL1.DIT = 1 (have 0)",
            "ID_AA64ISAR0_EL1.AES = 2 (have 0)",
            "ID_AA64ISAR1_EL1.BF16 = 1 (have 0)",
            "ID_AA64MMFR2_EL1.AT = 1 (have 0)",
        ] {
            assert!(m.iter().any(|x| x == f), "{f} in {m:?}");
        }
        assert!(
            !m.iter()
                .any(|x| x.contains("CRC32") || x.contains("Atomic"))
        );
        // `FP` is signed: none at all (0xf) is less than the base (0).
        let no_fp = CpuFeatures::new(0, 0xff_0011, 0);
        assert_eq!(aarch64_missing(&no_fp, &base), Vec::<String>::new());
        assert_eq!(
            aarch64_missing(&base, &no_fp),
            [
                "ID_AA64PFR0_EL1.FP = 0 (have -1)",
                "ID_AA64PFR0_EL1.AdvSIMD = 0 (have -1)",
                "ID_AA64ISAR0_EL1.CRC32 = 1 (have 0)",
                "ID_AA64ISAR0_EL1.Atomic = 2 (have 0)",
            ]
        );
    }
}
