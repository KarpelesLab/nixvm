//! Pointer authentication for Linux tasks on arm64
//! (`arch/arm64/kernel/pointer_auth.c`), where the CPU a task runs on has
//! it and the task is told so (`HWCAP_PACA` in its `AT_HWCAP`: today the
//! software CPU alone).
//!
//! A 64-bit program starts with five keys of its own, all four address keys
//! enabled (`ptrauth_thread_init_user`). They are the thread's: a `fork` or
//! `clone` copies them ([`Vcpu::fork`] keeps a task's), an `execve` makes
//! new ones. `prctl` makes new ones on request (`PR_PAC_RESET_KEYS`) and
//! turns address keys off and on (`PR_PAC_SET_ENABLED_KEYS`,
//! `PR_PAC_GET_ENABLED_KEYS`); `ptrace` shows a tracer the mask of a
//! pointer's code, the keys and which are enabled (`NT_ARM_PAC_MASK`,
//! `NT_ARM_PACA_KEYS`, `NT_ARM_PACG_KEYS`, `NT_ARM_PAC_ENABLED_KEYS`); a
//! snapshot carries the keys with the task's registers.
//!
//! The keys live in the task's vcpu ([`Vcpu::set_pauth`]), marked as
//! Linux's ([`PauthKeys::code_tags`]: the top byte of every user address is
//! a tag, so a code is bits 54 to 48). A failed authentication is the CPU's
//! FPAC exception, which the fault path turns into `SIGILL`/`ILL_ILLOPN`
//! (`do_el0_fpac`).

use super::{Kernel, ProcInfo, err};
use crate::abi::errno::Errno;
use crate::vcpu::{PacKey, PauthKeys, Vcpu};

/// `AT_HWCAP`, and `HWCAP_PACA` in it.
const AT_HWCAP: u64 = 16;
const HWCAP_PACA: u64 = 1 << 30;

/// `PR_PAC_RESET_KEYS`, `PR_PAC_SET_ENABLED_KEYS`, `PR_PAC_GET_ENABLED_KEYS`.
const PR_PAC_RESET_KEYS: u64 = 54;
const PR_PAC_SET_ENABLED_KEYS: u64 = 60;
const PR_PAC_GET_ENABLED_KEYS: u64 = 61;

/// `PR_PAC_APIAKEY`, `APIBKEY`, `APDAKEY`, `APDBKEY` (bits 0 to 3, in
/// [`PacKey`]'s order: `PR_PAC_ENABLED_KEYS_MASK`), and `PR_PAC_APGAKEY`.
pub(super) const ADDRESS_KEYS: u64 = 0b1111;
const GENERIC_KEY: u64 = 1 << 4;

/// The bits of a signed user pointer its code is in
/// (`ptrauth_user_pac_mask`: from bit 54 down to the 48 an address has),
/// for data and instruction pointers alike.
const PAC_MASK: u64 = 0x007f_0000_0000_0000;

/// ptrace's regsets (`PTRACE_GETREGSET`): `struct user_pac_mask` (two
/// words, read-only), `struct user_pac_address_keys` (four 128-bit keys),
/// `struct user_pac_generic_keys` (one), and the enabled address keys (a
/// word of `PR_PAC_AP*KEY` bits). The first and last of them bound the
/// notes this module answers ([`regset`]).
pub(super) const NT_ARM_PAC_MASK: u64 = 0x406;
const NT_ARM_PACA_KEYS: u64 = 0x407;
const NT_ARM_PACG_KEYS: u64 = 0x408;
pub(super) const NT_ARM_PAC_ENABLED_KEYS: u64 = 0x40a;

fn random_key() -> u128 {
    u128::from(crate::entropy::u64()) << 64 | u128::from(crate::entropy::u64())
}

/// A new program's keys, every one random and enabled
/// (`ptrauth_keys_init_user`).
#[must_use]
pub(super) fn fresh_keys() -> PauthKeys {
    PauthKeys {
        ia: random_key(),
        ib: random_key(),
        da: random_key(),
        db: random_key(),
        ga: random_key(),
        rop_only: false,
        disabled: 0,
        code_tags: true,
    }
}

/// Whether a program was told its CPU authenticates addresses: `HWCAP_PACA`
/// in the `AT_HWCAP` of its auxiliary vector (64-bit pairs).
fn told(auxv: &[u8]) -> bool {
    auxv.as_chunks::<16>().0.iter().any(|pair| {
        let key = u64::from_le_bytes(pair[..8].try_into().expect("8 bytes"));
        let value = u64::from_le_bytes(pair[8..].try_into().expect("8 bytes"));
        key == AT_HWCAP && value & HWCAP_PACA != 0
    })
}

/// The keys a Linux task runs with, if it has some (a Darwin task's are
/// not these: its own personality's).
pub(super) fn linux_keys(vcpu: &dyn Vcpu) -> Option<PauthKeys> {
    vcpu.pauth_keys().filter(|k| k.code_tags)
}

/// The `PR_PAC_AP*KEY` bits of the address keys `keys` has enabled.
pub(super) fn enabled_keys(keys: &PauthKeys) -> u64 {
    u64::from(!keys.disabled) & ADDRESS_KEYS
}

/// `keys` with the address keys in `mask` (`PR_PAC_AP*KEY` bits) set to
/// what `enabled` has of them. `None`: not a request Linux takes.
pub(super) fn set_enabled_keys(mut keys: PauthKeys, mask: u64, enabled: u64) -> Option<PauthKeys> {
    if mask & !ADDRESS_KEYS != 0 || enabled & !mask != 0 {
        return None;
    }
    keys.disabled = (keys.disabled & !(mask as u8)) | (mask & !enabled) as u8;
    Some(keys)
}

/// A Linux task's keys as a snapshot holds them: each key's low half then
/// its high one (`ia`, `ib`, `da`, `db`, `ga`), then the address keys
/// turned off.
pub(super) fn to_words(keys: &PauthKeys) -> Vec<u64> {
    let mut words = Vec::with_capacity(11);
    for key in [keys.ia, keys.ib, keys.da, keys.db, keys.ga] {
        words.extend([key as u64, (key >> 64) as u64]);
    }
    words.push(u64::from(keys.disabled));
    words
}

/// [`to_words`] back. `None`: not what it writes.
pub(super) fn from_words(words: &[u64]) -> Option<PauthKeys> {
    let &[ia0, ia1, ib0, ib1, da0, da1, db0, db1, ga0, ga1, disabled] = words else {
        return None;
    };
    if disabled & !ADDRESS_KEYS != 0 {
        return None;
    }
    let key = |lo: u64, hi: u64| u128::from(hi) << 64 | u128::from(lo);
    Some(PauthKeys {
        ia: key(ia0, ia1),
        ib: key(ib0, ib1),
        da: key(da0, da1),
        db: key(db0, db1),
        ga: key(ga0, ga1),
        rop_only: false,
        disabled: disabled as u8,
        code_tags: true,
    })
}

/// What a tracer reads of a stopped task's `keys` as regset `note`, and
/// the size of the regset's unit (a transfer is a multiple of it). `None`:
/// not one of these regsets.
pub(super) fn regset(keys: &PauthKeys, note: u64) -> Option<(Vec<u8>, usize)> {
    let keys128 = |keys: &[u128]| keys.iter().flat_map(|k| k.to_le_bytes()).collect();
    Some(match note {
        NT_ARM_PAC_MASK => {
            let mask = PAC_MASK.to_le_bytes();
            ([mask, mask].concat(), 8)
        }
        NT_ARM_PACA_KEYS => (keys128(&[keys.ia, keys.ib, keys.da, keys.db]), 16),
        NT_ARM_PACG_KEYS => (keys128(&[keys.ga]), 16),
        NT_ARM_PAC_ENABLED_KEYS => (enabled_keys(keys).to_le_bytes().to_vec(), 8),
        _ => return None,
    })
}

/// `keys` once a tracer wrote `bytes`, the whole of regset `note` (what
/// [`regset`] gave with the tracer's part over it).
pub(super) fn set_regset(mut keys: PauthKeys, note: u64, bytes: &[u8]) -> Result<PauthKeys, Errno> {
    let key = |i: usize| -> Option<u128> {
        let bytes = bytes.get(i * 16..i * 16 + 16)?;
        Some(u128::from_le_bytes(bytes.try_into().ok()?))
    };
    match note {
        // No regset of that note takes a write (`user_regset::set`).
        NT_ARM_PAC_MASK => return Err(Errno::EOPNOTSUPP),
        NT_ARM_PACA_KEYS => {
            let (Some(ia), Some(ib), Some(da), Some(db)) = (key(0), key(1), key(2), key(3)) else {
                return Err(Errno::EINVAL);
            };
            (keys.ia, keys.ib, keys.da, keys.db) = (ia, ib, da, db);
        }
        NT_ARM_PACG_KEYS => keys.ga = key(0).ok_or(Errno::EINVAL)?,
        NT_ARM_PAC_ENABLED_KEYS => {
            let enabled = bytes.first_chunk::<8>().ok_or(Errno::EINVAL)?;
            let enabled = u64::from_le_bytes(*enabled);
            keys = set_enabled_keys(keys, ADDRESS_KEYS, enabled).ok_or(Errno::EINVAL)?;
        }
        _ => return Err(Errno::EINVAL),
    }
    Ok(keys)
}

impl Kernel {
    /// A new program image starts (`ptrauth_thread_init_user`): keys of its
    /// own, if it is a 64-bit (`wide`) Linux program told of them (`auxv`,
    /// its auxiliary vector) on a CPU that has them.
    pub(super) fn pauth_start(vcpu: &mut dyn Vcpu, info: &ProcInfo, auxv: &[u8], wide: bool) {
        #[cfg(feature = "darwin")]
        let linux = info.darwin.is_none();
        #[cfg(not(feature = "darwin"))]
        let linux = {
            let _ = info;
            true
        };
        if linux && wide && !vcpu.aarch32() && vcpu.pac_cpu().is_some() && told(auxv) {
            // (A CPU that can't take Linux's keys leaves the program
            // without: its instructions then leave pointers as they are.)
            let _ = vcpu.set_pauth(Some(fresh_keys()));
        }
    }

    /// `prctl`'s pointer-authentication options for the calling thread:
    /// the result, or `None` for any other option and for a task without
    /// Linux keys (no such CPU, a 32-bit task: `EINVAL`, as `prctl` answers
    /// the options of features that aren't there).
    pub(super) fn prctl_pauth(args: &[u64; 6], vcpu: &mut dyn Vcpu) -> Option<i64> {
        let [option, a2, a3, a4, a5, _] = *args;
        if !matches!(
            option,
            PR_PAC_RESET_KEYS | PR_PAC_SET_ENABLED_KEYS | PR_PAC_GET_ENABLED_KEYS
        ) {
            return None;
        }
        let mut keys = linux_keys(vcpu)?;
        let einval = Some(err(Errno::EINVAL));
        match option {
            PR_PAC_RESET_KEYS => {
                if a3 | a4 | a5 != 0 || a2 & !(ADDRESS_KEYS | GENERIC_KEY) != 0 {
                    return einval;
                }
                // No key named: all of them.
                let which = if a2 == 0 {
                    ADDRESS_KEYS | GENERIC_KEY
                } else {
                    a2
                };
                for (key, slot) in [
                    (PacKey::Ia, &mut keys.ia),
                    (PacKey::Ib, &mut keys.ib),
                    (PacKey::Da, &mut keys.da),
                    (PacKey::Db, &mut keys.db),
                    (PacKey::Ga, &mut keys.ga),
                ] {
                    if which & (1 << key as u8) != 0 {
                        *slot = random_key();
                    }
                }
            }
            PR_PAC_SET_ENABLED_KEYS => {
                if a4 | a5 != 0 {
                    return einval;
                }
                let Some(set) = set_enabled_keys(keys, a2, a3) else {
                    return einval;
                };
                keys = set;
            }
            _ => {
                if a2 | a3 | a4 | a5 != 0 {
                    return einval;
                }
                return Some(enabled_keys(&keys) as i64);
            }
        }
        Some(if vcpu.set_pauth(Some(keys)) {
            0
        } else {
            err(Errno::EINVAL)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_is_told_by_its_auxiliary_vector() {
        let auxv = |hwcap: u64| -> Vec<u8> {
            [6u64, 4096, AT_HWCAP, hwcap, 0, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect()
        };
        assert!(told(&auxv(HWCAP_PACA | 0xff)));
        assert!(!told(&auxv(1 << 31 | 0xff)));
        assert!(!told(&[]));
    }

    #[test]
    fn enabled_keys_follow_linux() {
        let keys = fresh_keys();
        assert!(keys.code_tags);
        assert_eq!(enabled_keys(&keys), 0b1111);
        // Turn DA and DB off: only they are named.
        let k = set_enabled_keys(keys, 0b1100, 0).unwrap();
        assert_eq!(enabled_keys(&k), 0b0011);
        assert!(k.enabled(PacKey::Ia) && !k.enabled(PacKey::Da) && !k.enabled(PacKey::Db));
        // IB off and DA back on at once.
        let k = set_enabled_keys(k, 0b0110, 0b0100).unwrap();
        assert_eq!(enabled_keys(&k), 0b0101);
        // The keys themselves are as they were.
        assert_eq!(
            (k.ia, k.ib, k.da, k.db, k.ga),
            (keys.ia, keys.ib, keys.da, keys.db, keys.ga)
        );
        // A key enabled that isn't named, the generic key, an unknown bit.
        assert_eq!(set_enabled_keys(keys, 0b0001, 0b0011), None);
        assert_eq!(set_enabled_keys(keys, 0b1_0000, 0), None);
        assert_eq!(set_enabled_keys(keys, 1 << 9, 0), None);
    }

    #[test]
    fn keys_go_through_a_snapshot_and_a_tracers_regsets() {
        let keys = set_enabled_keys(fresh_keys(), 0b0100, 0).unwrap();
        let words = to_words(&keys);
        assert_eq!(words.len(), 11);
        assert_eq!(from_words(&words), Some(keys));
        assert_eq!(from_words(&words[..10]), None);
        let mut odd = words.clone();
        odd[10] = 1 << 4;
        assert_eq!(from_words(&odd), None);

        // The mask: two words, bits 54 to 48, and not written.
        let (mask, unit) = regset(&keys, NT_ARM_PAC_MASK).unwrap();
        assert_eq!((mask.len(), unit), (16, 8));
        assert_eq!(mask[..8], 0x007f_0000_0000_0000_u64.to_le_bytes());
        assert_eq!(mask[..8], mask[8..]);
        assert_eq!(
            set_regset(keys, NT_ARM_PAC_MASK, &mask),
            Err(Errno::EOPNOTSUPP)
        );
        // The keys, `apiakey` first, each a little-endian `__uint128_t`.
        let (addr, unit) = regset(&keys, NT_ARM_PACA_KEYS).unwrap();
        assert_eq!((addr.len(), unit), (64, 16));
        assert_eq!(addr[16..32], keys.ib.to_le_bytes());
        let mut wrote = addr.clone();
        wrote[32..48].copy_from_slice(&7u128.to_le_bytes());
        let set = set_regset(keys, NT_ARM_PACA_KEYS, &wrote).unwrap();
        assert_eq!(set, PauthKeys { da: 7, ..keys });
        assert_eq!(
            set_regset(keys, NT_ARM_PACA_KEYS, &wrote[..48]),
            Err(Errno::EINVAL)
        );
        let (generic, unit) = regset(&keys, NT_ARM_PACG_KEYS).unwrap();
        assert_eq!((generic.as_slice(), unit), (&keys.ga.to_le_bytes()[..], 16));
        let set = set_regset(keys, NT_ARM_PACG_KEYS, &9u128.to_le_bytes()).unwrap();
        assert_eq!(set, PauthKeys { ga: 9, ..keys });
        // Which are enabled: every address key is named by a write.
        let (enabled, unit) = regset(&keys, NT_ARM_PAC_ENABLED_KEYS).unwrap();
        assert_eq!(
            (enabled.as_slice(), unit),
            (&0b1011u64.to_le_bytes()[..], 8)
        );
        let set = set_regset(keys, NT_ARM_PAC_ENABLED_KEYS, &0b0110u64.to_le_bytes()).unwrap();
        assert_eq!(enabled_keys(&set), 0b0110);
        assert_eq!(
            set_regset(keys, NT_ARM_PAC_ENABLED_KEYS, &(1u64 << 9).to_le_bytes()),
            Err(Errno::EINVAL)
        );
        // The tagged-address control between them isn't one of these.
        assert_eq!(regset(&keys, 0x409), None);
        assert_eq!(set_regset(keys, 0x409, &[0; 8]), Err(Errno::EINVAL));
    }

    #[test]
    fn prctl_resets_and_switches_the_calling_threads_keys() {
        use crate::abi::Arch;
        use crate::vcpu::Backend as _;
        let backend = crate::vcpu::rsemu::RsemuBackend::new(Arch::Aarch64).unwrap();
        let mut vcpu = backend.new_vcpu(0x1_0000, 0x2_0000).unwrap();
        let v = vcpu.as_mut();
        let call = |v: &mut dyn Vcpu, a: [u64; 5]| {
            Kernel::prctl_pauth(&[a[0], a[1], a[2], a[3], a[4], 0], v)
        };
        // Not these options; and no keys yet: not ours to answer.
        assert_eq!(call(v, [15, 0, 0, 0, 0]), None);
        assert_eq!(call(v, [PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0]), None);
        let first = fresh_keys();
        assert!(v.set_pauth(Some(first)));
        assert_eq!(call(v, [PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0]), Some(0b1111));
        let einval = Some(err(Errno::EINVAL));
        assert_eq!(call(v, [PR_PAC_GET_ENABLED_KEYS, 1, 0, 0, 0]), einval);
        // One key, then all.
        assert_eq!(call(v, [PR_PAC_RESET_KEYS, 0b10, 0, 0, 0]), Some(0));
        let k = v.pauth_keys().unwrap();
        assert_ne!(k.ib, first.ib);
        assert_eq!(
            (k.ia, k.da, k.db, k.ga),
            (first.ia, first.da, first.db, first.ga)
        );
        assert_eq!(call(v, [PR_PAC_RESET_KEYS, 0, 0, 0, 0]), Some(0));
        let all = v.pauth_keys().unwrap();
        assert!(all.ia != k.ia && all.ib != k.ib && all.da != k.da && all.db != k.db);
        assert_ne!(all.ga, k.ga);
        assert_eq!(call(v, [PR_PAC_RESET_KEYS, 1 << 5, 0, 0, 0]), einval);
        assert_eq!(call(v, [PR_PAC_RESET_KEYS, 1, 1, 0, 0]), einval);
        // Enables, which a reset leaves alone.
        assert_eq!(
            call(v, [PR_PAC_SET_ENABLED_KEYS, 0b0101, 0b0001, 0, 0]),
            Some(0)
        );
        assert_eq!(call(v, [PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0]), Some(0b1011));
        assert_eq!(
            call(v, [PR_PAC_SET_ENABLED_KEYS, 0b0001, 0b0010, 0, 0]),
            einval
        );
        assert_eq!(
            call(v, [PR_PAC_SET_ENABLED_KEYS, 0b1_0000, 0, 0, 0]),
            einval
        );
        assert_eq!(call(v, [PR_PAC_SET_ENABLED_KEYS, 1, 1, 1, 0]), einval);
        assert_eq!(call(v, [PR_PAC_RESET_KEYS, 0b100, 0, 0, 0]), Some(0));
        assert_eq!(call(v, [PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0]), Some(0b1011));
        // A fork has the same keys and enables; a new image none until it
        // is given its own.
        let child = v.fork().unwrap();
        assert_eq!(child.pauth_keys(), v.pauth_keys());
        v.reset(0x1_0000, 0x2_0000);
        assert_eq!(call(v, [PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0]), None);
    }
}
