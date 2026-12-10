//! The data a 32-bit system-call table is made of, for a 32-bit task on a
//! 64-bit kernel: an i386 one on x86-64 ([`super::i386`]), an ARM (AArch32)
//! one on aarch64 ([`super::arm`]), as Linux's `CONFIG_COMPAT` runs them.
//!
//! Each 32-bit call is an [`Entry`]: the 64-bit call it amounts to once its
//! arguments are widened ([`Entry::Call`]: [`Arg`]s, and the structures it
//! points to converted through a scratch copy, [`Ptr`]s and their
//! [`Layout`]s), a translation of its own (`Entry::Compat`, each table's own
//! `Compat` enum), or nothing (`Entry::Absent`, `ENOSYS`).
//!
//! In a [`Layout`], "32" is the 32-bit ABI's structure and "64" the 64-bit
//! kernel's; the generic 64-bit structures (`long`s, pointers) are the same on
//! x86-64 and aarch64, so a layout between them serves both tables.

/// Where one argument of the 64-bit call comes from, in the 32-bit argument
/// registers (numbered from 0: i386's `ebx`, `ecx`, `edx`, `esi`, `edi`,
/// `ebp`; ARM's `r0`-`r5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arg {
    /// Register `n`, zero-extended (a pointer, an unsigned value).
    U(u8),
    /// Register `n`, sign-extended (an `int`, a `long`, an `off_t`).
    S(u8),
    /// A 64-bit value whose low half is register `lo` and high half `hi`.
    Pair(u8, u8),
    /// A 16-bit user or group ID in register `n`: `(u16)-1` is `-1`
    /// (`low2highuid`).
    Id16(u8),
    /// A constant.
    K(u64),
}

/// Which way a structure an argument points to goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    /// Read from the caller, converted for the call.
    In,
    /// Converted back to the caller when the call succeeds.
    Out,
    /// Both.
    InOut,
    /// Read, and converted back whatever the call returns (but `EFAULT`):
    /// what is left of a timeout (`nanosleep`'s remainder, `ppoll`'s).
    Rem,
}

/// How a field converts between the 32-bit and the 64-bit layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Sign-extended in, truncated out.
    S,
    /// Zero-extended in, truncated out.
    U,
    /// Zero-extended in; out, `EOVERFLOW` when the value doesn't fit.
    C,
    /// As [`Kind::C`], but all ones (an unknown count) goes out as all ones.
    CAll,
    /// A resource limit: `RLIM_INFINITY` is `COMPAT_RLIM_INFINITY` (all ones)
    /// both ways, and a limit too large saturates to it.
    Rlim,
    /// A limit for the old `getrlimit`: saturating at 0x7fffffff.
    RlimOld,
    /// A 16-bit user or group ID: in, `(u16)-1` is `-1`; out, an ID above
    /// 65535 is the overflow ID (65534, `high2lowuid`).
    Id16,
    /// A file size where a 32-bit `off_t` is: `EOVERFLOW` above 0x7fffffff
    /// (`MAX_NON_LFS`).
    Lfs,
    /// An old 16-bit device number: `EOVERFLOW` unless major and minor both
    /// fit a byte (`old_valid_dev`).
    OldDev,
    /// The high half of a 64-bit value whose low half is another field (the
    /// SysV IPC `*_high` times); ignored on the way in.
    Hi,
}

/// One field of a structure: its offset and size in the 32-bit layout and in
/// the 64-bit one, and how it converts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field {
    pub o32: u16,
    pub s32: u8,
    pub o64: u16,
    pub s64: u8,
    pub kind: Kind,
}

/// A structure laid out differently in the 32-bit ABI: its sizes in both, and
/// the fields to convert (bytes not covered are zero in a converted copy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub size32: usize,
    pub size64: usize,
    pub fields: &'static [Field],
}

/// An argument that points to a structure to convert: argument `arg` of the
/// 64-bit call (its 32-bit value is the user pointer; the call gets a converted
/// copy), `count` of them in a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ptr {
    pub arg: u8,
    pub dir: Dir,
    pub layout: &'static Layout,
    pub count: u8,
}

/// What the call returns, converted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ret {
    /// As it is.
    Plain,
    /// A 16-bit user or group ID (`high2lowuid`).
    Id16,
}

/// A 32-bit system call, with `C` the table's own translations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry<C> {
    /// The 64-bit call `nr`, its arguments the 32-bit ones with the `int`s
    /// (bit `i` of `signed` for argument `i`) sign-extended, or built by
    /// `args`; `ptrs` point to structures to convert, and `ret` is how the
    /// result goes back.
    Call {
        nr: u64,
        signed: u8,
        args: Option<&'static [Arg]>,
        ptrs: &'static [Ptr],
        ret: Ret,
    },
    /// A translation of its own; `nr` is the 64-bit call it amounts to, for
    /// the embedder's policy (`u64::MAX` for none).
    Compat { nr: u64, how: C },
    /// Not a call a 64-bit kernel has: `ENOSYS`.
    Absent,
}

impl<C> Entry<C> {
    /// The 64-bit call this one amounts to, for the embedder's policy (a
    /// tracer and seccomp see the 32-bit call); `None` for an absent one.
    #[must_use]
    pub const fn nr64(&self) -> Option<u64> {
        match *self {
            Self::Call { nr, .. } | Self::Compat { nr, .. } => Some(nr),
            Self::Absent => None,
        }
    }
}

pub(super) const fn n<C>(nr: u64, signed: u8) -> Entry<C> {
    Entry::Call {
        nr,
        signed,
        args: None,
        ptrs: &[],
        ret: Ret::Plain,
    }
}

pub(super) const fn a<C>(nr: u64, args: &'static [Arg]) -> Entry<C> {
    Entry::Call {
        nr,
        signed: 0,
        args: Some(args),
        ptrs: &[],
        ret: Ret::Plain,
    }
}

pub(super) const fn p<C>(nr: u64, signed: u8, ptrs: &'static [Ptr]) -> Entry<C> {
    Entry::Call {
        nr,
        signed,
        args: None,
        ptrs,
        ret: Ret::Plain,
    }
}

pub(super) const fn ap<C>(nr: u64, args: &'static [Arg], ptrs: &'static [Ptr]) -> Entry<C> {
    Entry::Call {
        nr,
        signed: 0,
        args: Some(args),
        ptrs,
        ret: Ret::Plain,
    }
}

pub(super) const fn c<C>(nr: u64, how: C) -> Entry<C> {
    Entry::Compat { nr, how }
}

pub(super) const fn ptr(arg: u8, dir: Dir, layout: &'static Layout) -> Ptr {
    Ptr {
        arg,
        dir,
        layout,
        count: 1,
    }
}

pub(super) const fn ptrn(arg: u8, dir: Dir, layout: &'static Layout, count: u8) -> Ptr {
    Ptr {
        arg,
        dir,
        layout,
        count,
    }
}

pub(super) const fn f(o32: u16, s32: u8, o64: u16, s64: u8, kind: Kind) -> Field {
    Field {
        o32,
        s32,
        o64,
        s64,
        kind,
    }
}

/// Widen 32-bit argument registers `regs` (each the 32-bit value,
/// zero-extended) for the 64-bit call: sign-extend the `int`s (bit `i` of
/// `signed`), or build them as `args` says.
#[must_use]
pub fn widen(signed: u8, args: Option<&[Arg]>, regs: [u64; 6]) -> [u64; 6] {
    let sx = |v: u64| i64::from(v as u32 as i32) as u64;
    let Some(args) = args else {
        let mut out = regs;
        for (i, a) in out.iter_mut().enumerate() {
            if signed & (1 << i) != 0 {
                *a = sx(*a);
            }
        }
        return out;
    };
    let mut out = [0u64; 6];
    for (o, a) in out.iter_mut().zip(args) {
        *o = match *a {
            Arg::U(r) => regs[usize::from(r)],
            Arg::S(r) => sx(regs[usize::from(r)]),
            Arg::Pair(lo, hi) => {
                (regs[usize::from(lo)] & 0xffff_ffff) | regs[usize::from(hi)] << 32
            }
            Arg::Id16(r) => {
                let v = regs[usize::from(r)] & 0xffff;
                if v == 0xffff { u64::from(u32::MAX) } else { v }
            }
            Arg::K(k) => k,
        };
    }
    out
}

/// Why a structure couldn't be converted for the 32-bit caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Overflow;

pub(super) fn get(b: &[u8], off: usize, size: usize) -> u64 {
    let mut w = [0u8; 8];
    w[..size].copy_from_slice(&b[off..off + size]);
    u64::from_le_bytes(w)
}

pub(super) fn put(b: &mut [u8], off: usize, size: usize, v: u64) {
    b[off..off + size].copy_from_slice(&v.to_le_bytes()[..size]);
}

impl Layout {
    /// The 64-bit structure from the 32-bit one (`raw`: `size32` bytes).
    #[must_use]
    pub fn widen(&self, raw: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; self.size64];
        for fl in self.fields {
            let (o32, s32, o64, s64) = (
                usize::from(fl.o32),
                usize::from(fl.s32),
                usize::from(fl.o64),
                usize::from(fl.s64),
            );
            let v = get(raw, o32, s32);
            let bits = s32 * 8;
            let all = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            let w = match fl.kind {
                Kind::Hi => continue,
                Kind::S | Kind::Lfs => {
                    let shift = 64 - bits;
                    (((v << shift) as i64) >> shift) as u64
                }
                Kind::Rlim | Kind::RlimOld | Kind::Id16 if v == all => u64::MAX,
                _ => v,
            };
            put(&mut out, o64, s64, w);
        }
        out
    }

    /// The 32-bit structure from the 64-bit one (`raw`: `size64` bytes), or
    /// `Overflow` when a value doesn't fit and the call must fail with
    /// `EOVERFLOW`.
    ///
    /// # Errors
    /// A checked field's value doesn't fit.
    pub fn narrow(&self, raw: &[u8]) -> Result<Vec<u8>, Overflow> {
        let mut out = vec![0u8; self.size32];
        for fl in self.fields {
            let (o32, s32, o64, s64) = (
                usize::from(fl.o32),
                usize::from(fl.s32),
                usize::from(fl.o64),
                usize::from(fl.s64),
            );
            let v = get(raw, o64, s64);
            let bits = s32 * 8;
            let all = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            let in_all = if s64 == 8 {
                u64::MAX
            } else {
                (1u64 << (s64 * 8)) - 1
            };
            let w = match fl.kind {
                Kind::CAll if v == in_all => all,
                Kind::Rlim => v.min(all),
                Kind::RlimOld => v.min(0x7fff_ffff),
                Kind::Id16 if v > 0xffff => 65534,
                Kind::Hi => v >> 32,
                _ => v,
            };
            // The most a checked field may hold: `old_valid_dev` is a major
            // and minor below 256 in the new encoding (`minor & 0xff |
            // major << 8 | ...`).
            let max = match fl.kind {
                Kind::C | Kind::CAll => all,
                Kind::Lfs => 0x7fff_ffff,
                Kind::OldDev => 0xffff,
                _ => u64::MAX,
            };
            if w > max {
                return Err(Overflow);
            }
            put(&mut out, o32, s32, w);
        }
        Ok(out)
    }
}
