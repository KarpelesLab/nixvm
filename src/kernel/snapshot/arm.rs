//! aarch64 machines in snapshots (docs/snapshot.md, area **arm**): the
//! registers of an aarch64 task and of a 32-bit ARM (AArch32) one, read and
//! written through the [`Vcpu`] accessors only, so a snapshot taken on one
//! backend (rsemu or HVF) restores on another.
//!
//! An aarch64 task's image is `X0`–`X30`, `SP_EL0`, the `PC`, `PSTATE`'s
//! user bits (`NZCV`, `DIT`), the `fpsimd_context` payload (`FPSR`, `FPCR`,
//! `V0`–`V31`) and `TPIDR_EL0` ([`Vcpu::tpidr`]: the guest writes it with
//! `msr`, so the kernel's `fs_base` may be stale). `TPIDRRO_EL0` is always 0
//! for one, as under Linux. A task with pointer-authentication keys (a
//! Linux one told of `paca`: on rsemu's core) has them in its image too,
//! with the address keys it turned off; it restores only where a backend
//! takes them, which the snapshot's CPU features say before any task is
//! loaded (`ID_AA64ISAR1_EL1`'s `APA`). An image without them, as every
//! snapshot before they were kept has, is a task that runs without.
//!
//! An AArch32 task's (`arch` = `arm`) is `r0`–`r14`, `r15`, the `CPSR` (the
//! flags, `Q`, `GE`, the `IT` state of a Thumb-2 `IT` block it stopped in,
//! `E` and `T`), the VFP registers `D0`–`D31` and `FPSCR`, and `TPIDRURW`;
//! its `TPIDRURO` is what it set with `set_tls`, the task's `fs_base`. The
//! exclusive monitor isn't kept: quiescing clears it as a return from the
//! kernel does, so a `strex` whose `ldrex` came before the snapshot fails
//! and its loop goes round again. The `[vectors]` page with the kuser helpers
//! and the `[sigpage]` are pages of the address space, saved and restored as
//! they were; the space records that it is an ARM program's and where its
//! sigpage is ([`img::SpaceImage::arm32`]).

use super::{SnapshotError, corrupt};
use crate::kernel::pauth;
use crate::snapshot::image::{self as img, CpuImage};
use crate::snapshot::rec::Bytes;
use crate::vcpu::{GuestMemory, Vcpu};

/// The `PSTATE` bits an aarch64 task's image keeps: `NZCV` and `DIT`.
const PSTATE_USER: u64 = 0xF100_0000;

/// The `fpsimd_context` payload's size (`FPSR`, `FPCR`, 32 × 16 bytes).
const FPSIMD_LEN: usize = 8 + 32 * 16;

/// The `vfp_sigframe` payload's size (32 × 8 bytes, `FPSCR`).
const VFP_LEN: usize = 32 * 8 + 4;

/// A quiesced aarch64-machine vcpu's registers (`fs_base`: the kernel's
/// record of its thread pointer, for a backend that can't be asked).
pub(super) fn cpu_image(v: &dyn Vcpu, fs_base: u64) -> CpuImage {
    if v.aarch32() {
        return CpuImage {
            arch: "arm".into(),
            x: (0..15).map(|i| v.reg(i) & 0xffff_ffff).collect(),
            sp: v.sp() & 0xffff_ffff,
            pc: v.pc() & 0xffff_ffff,
            pstate: v.rflags() & 0xffff_ffff,
            fpsimd: Bytes(v.simd_state()),
            tpidr: v.tpidr().unwrap_or(0),
            ..CpuImage::default()
        };
    }
    CpuImage {
        arch: "aarch64".into(),
        x: (0..31).map(|i| v.reg(i)).collect(),
        sp: v.sp(),
        pc: v.pc(),
        pstate: v.rflags() & PSTATE_USER,
        fpsimd: Bytes(v.simd_state()),
        tpidr: v.tpidr().unwrap_or(fs_base),
        pauth: pauth::linux_keys(v).as_ref().map(pauth::to_words),
        ..CpuImage::default()
    }
}

/// Whether a task's image is an AArch32 one (it needs a backend that runs
/// AArch32 code).
pub(super) fn is_aarch32(c: &CpuImage) -> bool {
    c.arch == "arm"
}

/// Put an aarch64 machine's task registers into a fresh vcpu of the
/// `backend` backend.
pub(super) fn load_cpu(
    v: &mut dyn Vcpu,
    c: &CpuImage,
    fs_base: u64,
    backend: &str,
) -> Result<(), SnapshotError> {
    match c.arch.as_str() {
        "aarch64" => {
            if c.x.len() != 31 || (!c.fpsimd.0.is_empty() && c.fpsimd.0.len() != FPSIMD_LEN) {
                return Err(corrupt("aarch64 registers of the wrong shape"));
            }
            for (i, &r) in c.x.iter().enumerate() {
                v.set_reg(i, r);
            }
            v.set_sp(c.sp);
            v.set_pc(c.pc);
            v.set_rflags(c.pstate & PSTATE_USER);
            if !c.fpsimd.0.is_empty() {
                v.set_simd_state(&c.fpsimd.0);
            }
            // `TPIDR_EL0`; a backend without the accessor has only `set_tls`,
            // the same register.
            if !v.set_tpidr(c.tpidr) {
                v.set_tls(c.tpidr);
            }
            // Its pointer-authentication keys: the pointers it signed are
            // only good with them, on a CPU that signs as its own did.
            if let Some(words) = &c.pauth {
                let keys = pauth::from_words(words)
                    .ok_or_else(|| corrupt("pointer-authentication keys of the wrong shape"))?;
                if !v.set_pauth(Some(keys)) {
                    return Err(SnapshotError::Incompatible(format!(
                        "a task with pointer-authentication keys, which the {backend} backend \
                         can't give it (rsemu's AArch64 core does)"
                    )));
                }
            }
            Ok(())
        }
        "arm" => {
            if c.x.len() != 15 || (!c.fpsimd.0.is_empty() && c.fpsimd.0.len() != VFP_LEN) {
                return Err(corrupt("32-bit ARM registers of the wrong shape"));
            }
            if !v.set_aarch32(true) {
                return Err(SnapshotError::Incompatible(format!(
                    "a 32-bit ARM task, which the {backend} backend can't run (rsemu's does)"
                )));
            }
            // The `CPSR` first: its `T` bit says how `r15` is aligned.
            v.set_rflags(c.pstate);
            for (i, &r) in c.x.iter().enumerate() {
                v.set_reg(i, r);
            }
            v.set_pc(c.pc & !1);
            if !c.fpsimd.0.is_empty() {
                v.set_simd_state(&c.fpsimd.0);
            }
            v.set_tls(fs_base);
            if c.tpidr != 0 && !v.set_tpidr(c.tpidr) {
                return Err(SnapshotError::Incompatible(format!(
                    "the {backend} backend has no TPIDRURW"
                )));
            }
            Ok(())
        }
        other => Err(corrupt(format!(
            "a task's registers are {other}'s in an aarch64 machine"
        ))),
    }
}

/// What a snapshot records of an address space beyond its pages: whether
/// it is a 32-bit ARM program's, and where its `[sigpage]` is (0: none).
pub(super) fn space_marks(mem: &GuestMemory) -> (bool, u64) {
    (mem.arm32(), mem.sigpage().unwrap_or(0))
}

/// Put [`space_marks`] back.
pub(super) fn restore_space(mem: &mut GuestMemory, s: &img::SpaceImage) {
    if s.arm32 {
        mem.set_arm32(true);
    }
    if s.sigpage != 0 {
        mem.set_sigpage(s.sigpage);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::Arch;
    use crate::vcpu::{Backend as _, PacKey};

    fn image() -> CpuImage {
        CpuImage {
            arch: "aarch64".into(),
            x: (0..31).collect(),
            sp: 0x7000,
            pc: 0x4000,
            ..CpuImage::default()
        }
    }

    /// A task's pointer-authentication keys go into its image and come
    /// back, with the address keys turned off; an image without (an older
    /// snapshot's, a task that has none) restores a task without.
    #[test]
    fn pointer_authentication_keys_are_saved_and_restored() {
        let backend = crate::vcpu::rsemu::RsemuBackend::new(Arch::Aarch64).unwrap();
        let mut v = backend.new_vcpu(0x4000, 0x7000).unwrap();
        assert_eq!(cpu_image(v.as_ref(), 0).pauth, None);
        let keys = pauth::set_enabled_keys(pauth::fresh_keys(), 0b1000, 0).unwrap();
        assert!(v.set_pauth(Some(keys)));
        let saved = cpu_image(v.as_ref(), 0);
        assert_eq!(saved.pauth, Some(pauth::to_words(&keys)));

        let mut fresh = backend.new_vcpu(0, 0).unwrap();
        load_cpu(fresh.as_mut(), &saved, 0, "rsemu").unwrap();
        assert_eq!(fresh.pauth_keys(), Some(keys));
        assert!(!keys.enabled(PacKey::Db) && keys.enabled(PacKey::Da));
        assert_eq!((fresh.pc(), fresh.sp()), (0x4000, 0x7000));

        // Without keys, as every image was before they were kept.
        let mut fresh = backend.new_vcpu(0, 0).unwrap();
        load_cpu(fresh.as_mut(), &image(), 0, "rsemu").unwrap();
        assert_eq!(fresh.pauth_keys(), None);

        // Not what a snapshot writes.
        let odd = CpuImage {
            pauth: Some(vec![1, 2, 3]),
            ..image()
        };
        let mut fresh = backend.new_vcpu(0, 0).unwrap();
        assert!(matches!(
            load_cpu(fresh.as_mut(), &odd, 0, "rsemu"),
            Err(SnapshotError::Corrupt(_))
        ));
    }

    /// A CPU that can't take a task's keys doesn't get the task: restored
    /// without them, it would fail at the first return through a frame it
    /// signed.
    #[test]
    fn keys_a_cpu_cannot_take_refuse_the_restore() {
        let mut v = crate::kernel::testutil::DummyVcpu;
        load_cpu(&mut v, &image(), 0, "dummy").unwrap();
        let keyed = CpuImage {
            pauth: Some(pauth::to_words(&pauth::fresh_keys())),
            ..image()
        };
        let err = load_cpu(&mut v, &keyed, 0, "dummy").unwrap_err();
        assert!(
            matches!(&err, SnapshotError::Incompatible(m)
                if m.contains("pointer-authentication keys") && m.contains("dummy")),
            "{err}"
        );
    }
}
