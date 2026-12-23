//! The x86-64 commpage (`osfmk/i386/cpu_capabilities.h`): one read-only
//! page at the top of the 47-bit user half that libSystem reads instead of
//! making system calls — the CPU's capabilities and count, the page shifts,
//! the memory size and, unlike arm64's, the **clock**.
//!
//! # The clock
//!
//! `mach_absolute_time` on x86-64 never traps. It reads the time-stamp
//! counter and scales it with what the kernel published here (libsyscall's
//! `mach_absolute_time.s`):
//!
//! ```text
//! do { g = NT_GENERATION } while g == 0
//! ns = (((rdtsc - NT_TSC_BASE) << NT_SHIFT) * NT_SCALE >> 32) + NT_NS_BASE
//! (again if NT_GENERATION changed)
//! ```
//!
//! So the page must agree with the CPU's counter. Where the counter is the
//! host's and its rate is known (KVM), nixvm publishes that rate
//! ([`Nanotime::from_calibration`]) and the guest's clock is exact. Where it
//! isn't a clock at all (rsemu's x86 core counts the cycles it charged, each
//! thread's core its own), the scale is 0 and nixvm stores the time in
//! `NT_NS_BASE` each time the task enters the kernel ([`Nanotime::coarse`]):
//! a clock as fine as the task's time slices, the same for every thread.
//!
//! `gettimeofday` falls back to its system call while the page's
//! `NEWTIMEOFDAY` data is zero, which it stays; `mach_continuous_time` adds
//! `CONT_TIMEBASE` (0: no sleep to account for), and
//! `mach_approximate_time` isn't offered (`APPROX_TIME_SUPPORTED` 0).
//!
//! The second commpage page (`_COMM_PAGE_TEXT_START`, the preemption-free
//! zone's routines behind `OSAtomicFifoEnqueue`) isn't mapped: no `pfz=`
//! is passed, and a program calling into it faults.

use crate::vcpu::features::X86Cpuid;

/// `_COMM_PAGE64_BASE_ADDRESS`.
pub const BASE: u64 = 0x0000_7FFF_FFE0_0000;
/// `_COMM_PAGE64_AREA_USED`: one 4 KiB page.
pub const LEN: usize = 4096;
/// `_COMM_PAGE_THIS_VERSION`.
const VERSION: u16 = 14;

/// Offsets in the page.
pub mod off {
    /// `_COMM_PAGE_CPU_CAPABILITIES64`.
    pub const CPU_CAPABILITIES64: usize = 0x10;
    /// `_COMM_PAGE_VERSION`.
    pub const VERSION: usize = 0x1e;
    /// `_COMM_PAGE_CPU_CAPABILITIES` (whose third byte is `_COMM_PAGE_NCPUS`).
    pub const CPU_CAPABILITIES: usize = 0x20;
    /// `_COMM_PAGE_NCPUS`.
    pub const NCPUS: usize = 0x22;
    /// `_COMM_PAGE_CACHE_LINESIZE`.
    pub const CACHE_LINESIZE: usize = 0x26;
    /// `_COMM_PAGE_ACTIVE_CPUS`, `…PHYSICAL_CPUS`, `…LOGICAL_CPUS`.
    pub const ACTIVE_CPUS: usize = 0x34;
    /// `_COMM_PAGE_MEMORY_SIZE`.
    pub const MEMORY_SIZE: usize = 0x38;
    /// `_COMM_PAGE_CPUFAMILY`.
    pub const CPUFAMILY: usize = 0x40;
    /// `_COMM_PAGE_KERNEL_PAGE_SHIFT`, then `_COMM_PAGE_USER_PAGE_SHIFT_64`.
    pub const KERNEL_PAGE_SHIFT: usize = 0x4d;
    /// `_COMM_PAGE_NT_TSC_BASE` (`u64`).
    pub const NT_TSC_BASE: usize = 0x50;
    /// `_COMM_PAGE_NT_SCALE` (`u32`).
    pub const NT_SCALE: usize = 0x58;
    /// `_COMM_PAGE_NT_SHIFT` (`u32`).
    pub const NT_SHIFT: usize = 0x5c;
    /// `_COMM_PAGE_NT_NS_BASE` (`u64`).
    pub const NT_NS_BASE: usize = 0x60;
    /// `_COMM_PAGE_NT_GENERATION` (`u32`): 0 while the data changes.
    pub const NT_GENERATION: usize = 0x68;
}

/// `hw.cpufamily` for a CPU nixvm doesn't name: `CPUFAMILY_INTEL_SKYLAKE`,
/// the newest family every x86-64 macOS release since 10.11 knows.
pub const CPUFAMILY: u32 = 0x37fc_219f;

/// The capability bits (`kHasMMX` …) of a CPU reporting `cpu`, with `ncpus`
/// CPUs: what `_cpu_capabilities` and the commpage say.
#[must_use]
pub fn capabilities(cpu: &X86Cpuid, ncpus: u32) -> u64 {
    let has = |word: u32, bit: u32| word >> bit & 1 != 0;
    let (c, d, b7) = (cpu.leaf1_ecx, cpu.leaf1_edx, cpu.leaf7_ebx);
    // (bit, present): kHasMMX, kHasSSE, kHasSSE2, kHasSSE3, kCache64,
    // kHasSupplementalSSE3, k64Bit, kHasSSE4_1, kHasSSE4_2, kHasAES,
    // kHasAVX1_0, kHasRDRAND, kHasF16C, kHasENFSTRG, kHasFMA, kHasAVX2_0,
    // kHasBMI1, kHasBMI2.
    let avx = has(c, 28) && cpu.xcr0 & 0b110 == 0b110;
    let bits: [(u64, bool); 18] = [
        (0x1, has(d, 23)),
        (0x2, has(d, 25)),
        (0x4, has(d, 26)),
        (0x8, has(c, 0)),
        (0x20, true),
        (0x100, has(c, 9)),
        (0x200, true),
        (0x400, has(c, 19)),
        (0x800, has(c, 20)),
        (0x1000, has(c, 25)),
        (0x0100_0000, avx),
        (0x0200_0000, has(c, 30)),
        (0x0400_0000, avx && has(c, 29)),
        (0x0800_0000, has(b7, 9)),
        (0x1000_0000, avx && has(c, 12)),
        (0x2000_0000, avx && has(b7, 5)),
        (0x4000_0000, has(b7, 3)),
        (0x8000_0000, has(b7, 8)),
    ];
    let mut caps = bits
        .iter()
        .filter(|(_, on)| *on)
        .fold(0u64, |acc, (bit, _)| acc | bit);
    let ncpus = u64::from(ncpus.clamp(1, 255));
    if ncpus == 1 {
        caps |= 0x8000; // kUP
    }
    caps | ncpus << 16 // kNumCPUs
}

/// What `mach_absolute_time` computes with (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nanotime {
    /// `NT_TSC_BASE`: the counter at `ns_base`.
    pub tsc_base: u64,
    /// `NT_SCALE`: nanoseconds per (shifted) tick, as a 32.32 fraction.
    pub scale: u32,
    /// `NT_SHIFT`: how far a tick count is shifted left first (a counter
    /// slower than 1 GHz, whose scale wouldn't fit otherwise).
    pub shift: u32,
    /// `NT_NS_BASE`: the time at `tsc_base`, in nanoseconds.
    pub ns_base: u64,
}

impl Nanotime {
    /// The clock of a CPU whose counter isn't one: always `ns`, until the
    /// kernel stores a later time.
    #[must_use]
    pub const fn coarse(ns: u64) -> Self {
        Self {
            tsc_base: 0,
            scale: 0,
            shift: 0,
            ns_base: ns,
        }
    }

    /// From the calibration the Linux vDSO uses (`ns = ticks * mult >>
    /// shift` past `base_tsc`, which was read at `base_mono_ns`). `None`
    /// when it can't be put XNU's way.
    #[must_use]
    pub fn from_calibration(cal: &crate::vcpu::VdsoCal) -> Option<Self> {
        if cal.mult == 0 || cal.shift > 63 {
            return None;
        }
        // As a 32.32 fraction, whatever the calibration's own shift.
        let frac = if cal.shift >= 32 {
            u128::from(cal.mult) >> (cal.shift - 32)
        } else {
            u128::from(cal.mult) << (32 - cal.shift)
        };
        // A slow counter (under 1 GHz) is more than a nanosecond a tick:
        // XNU shifts the ticks left until the scale fits 32 bits.
        let shift = (128 - frac.leading_zeros()).saturating_sub(32);
        let scale = u32::try_from(frac >> shift).ok().filter(|&s| s != 0)?;
        Some(Self {
            tsc_base: cal.base_tsc,
            scale,
            shift,
            ns_base: cal.base_mono_ns,
        })
    }

    /// What `mach_absolute_time` answers when the counter reads `tsc`.
    #[must_use]
    pub const fn at(&self, tsc: u64) -> u64 {
        let ticks = tsc.wrapping_sub(self.tsc_base).wrapping_shl(self.shift);
        let ns = (ticks as u128 * self.scale as u128) >> 32;
        (ns as u64).wrapping_add(self.ns_base)
    }

    /// The time fields, as they are in the page from
    /// [`off::NT_TSC_BASE`] to the generation (which isn't included).
    #[must_use]
    pub fn bytes(&self) -> [u8; 24] {
        let mut b = [0u8; 24];
        b[..8].copy_from_slice(&self.tsc_base.to_le_bytes());
        b[8..12].copy_from_slice(&self.scale.to_le_bytes());
        b[12..16].copy_from_slice(&self.shift.to_le_bytes());
        b[16..24].copy_from_slice(&self.ns_base.to_le_bytes());
        b
    }
}

/// The page for a machine of `ncpus` CPUs and `memsize` bytes whose CPU
/// reports `cpu`, its clock `clock` (generation 1: readable at once).
#[must_use]
pub fn page(ncpus: u32, memsize: u64, cpu: &X86Cpuid, clock: &Nanotime) -> Vec<u8> {
    let mut p = vec![0u8; LEN];
    let n = ncpus.clamp(1, 255) as u8;
    // `commpage 64-bit`, NUL-padded to 16 bytes.
    p[..15].copy_from_slice(b"commpage 64-bit");
    let caps = capabilities(cpu, ncpus);
    p[off::CPU_CAPABILITIES64..off::CPU_CAPABILITIES64 + 8].copy_from_slice(&caps.to_le_bytes());
    p[off::VERSION..off::VERSION + 2].copy_from_slice(&VERSION.to_le_bytes());
    p[off::CPU_CAPABILITIES..off::CPU_CAPABILITIES + 4]
        .copy_from_slice(&(caps as u32).to_le_bytes());
    debug_assert_eq!(p[off::NCPUS], n);
    p[off::CACHE_LINESIZE..off::CACHE_LINESIZE + 2].copy_from_slice(&64u16.to_le_bytes());
    p[off::ACTIVE_CPUS] = n;
    p[off::ACTIVE_CPUS + 1] = n; // physical
    p[off::ACTIVE_CPUS + 2] = n; // logical
    p[off::MEMORY_SIZE..off::MEMORY_SIZE + 8].copy_from_slice(&memsize.to_le_bytes());
    p[off::CPUFAMILY..off::CPUFAMILY + 4].copy_from_slice(&CPUFAMILY.to_le_bytes());
    p[off::KERNEL_PAGE_SHIFT] = 12;
    p[off::KERNEL_PAGE_SHIFT + 1] = 12; // the user page shift
    p[off::NT_TSC_BASE..off::NT_TSC_BASE + 24].copy_from_slice(&clock.bytes());
    p[off::NT_GENERATION..off::NT_GENERATION + 4].copy_from_slice(&1u32.to_le_bytes());
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_page_says_what_libsystem_reads() {
        let p = page(4, 1 << 30, &X86Cpuid::INTERP, &Nanotime::coarse(77));
        assert_eq!(&p[..16], b"commpage 64-bit\0");
        assert_eq!(p[off::NCPUS], 4);
        assert_eq!(u16::from_le_bytes([p[0x1e], p[0x1f]]), 14);
        assert_eq!(p[0x4e], 12);
        let caps = u64::from_le_bytes(p[0x10..0x18].try_into().unwrap());
        // SSE2, 64-bit, SSE4.2, AVX2 and four CPUs; not a uniprocessor.
        assert_eq!(caps & 0x4, 0x4);
        assert_eq!(caps & 0x200, 0x200);
        assert_eq!(caps & 0x800, 0x800);
        assert_eq!(caps & 0x2000_0000, 0x2000_0000);
        assert_eq!(caps >> 16 & 0xff, 4);
        assert_eq!(caps & 0x8000, 0);
        // A clock that reads 77 whatever the counter says.
        assert_eq!(u32::from_le_bytes(p[0x68..0x6c].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(p[0x60..0x68].try_into().unwrap()), 77);
        assert_eq!(Nanotime::coarse(77).at(123_456), 77);
        assert_eq!(capabilities(&X86Cpuid::INTERP, 1) & 0x8000, 0x8000);
    }

    #[test]
    fn a_calibrated_counter_scales_to_nanoseconds() {
        let cal = |khz: u64| crate::vcpu::VdsoCal {
            mult: ((1_000_000u128 << 32) / u128::from(khz)) as u64,
            shift: 32,
            base_tsc: 1000,
            base_mono_ns: 5_000,
            base_wall_ns: 0,
        };
        // 3 GHz: a third of a nanosecond a tick, no shift.
        let fast = Nanotime::from_calibration(&cal(3_000_000)).unwrap();
        assert_eq!(fast.shift, 0);
        assert_eq!(fast.at(1000), 5_000);
        let ns = fast.at(1000 + 3_000_000_000);
        assert!((1_000_004_990..=1_000_005_000).contains(&ns), "{ns}");
        // 250 MHz: four nanoseconds a tick, which only fits shifted.
        let slow = Nanotime::from_calibration(&cal(250_000)).unwrap();
        assert!(slow.shift >= 1, "{slow:?}");
        let ns = slow.at(1000 + 250_000_000);
        assert!((1_000_004_990..=1_000_005_000).contains(&ns), "{ns}");
        // No rate: no clock.
        let none = crate::vcpu::VdsoCal {
            mult: 0,
            ..cal(1_000_000)
        };
        assert_eq!(Nanotime::from_calibration(&none), None);
    }
}
