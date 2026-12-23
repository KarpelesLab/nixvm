//! The dyld shared cache's slide info: how the kernel rebases the cache's
//! data pages as it maps them (XNU's `vm_shared_region_slide_page`).
//!
//! The cache's pointers are stored as chains: each 16 KiB (or 4 KiB) page of
//! a slid mapping has a start in the slide info's `page_starts`, and each
//! pointer on the page holds, besides its target, the distance to the next.
//! Rebasing a page walks its chain and replaces every link by the pointer it
//! stands for — even at slide 0 the link bits must go. Three formats:
//!
//! - **v2** (arm64 and x86-64 caches): `delta_mask` says which bits are the
//!   link (in 4-byte units), the rest plus `value_add` is the target; pages
//!   may have several chains (`page_extras`).
//! - **v3** (arm64e, macOS 11-13): 8-byte links; a pointer is either plain
//!   (51 bits: 8 high, 43 low) or *authenticated*: a 32-bit offset from the
//!   cache, a 16-bit diversity, address diversity and a key (IA, IB, DA, DB).
//! - **v5** (arm64e, macOS 14+): 8-byte links, 34-bit cache offsets; an
//!   authenticated pointer's key is IA or DA.
//!
//! An authenticated pointer must be *signed* with the process's keys: that
//! needs the CPU (Apple's PAC algorithm is its own), so [`SlideInfo::slide_page`]
//! hands those back as [`AuthPointer`]s for the caller to sign and store.

use crate::vcpu::PacKey;

/// Whether `path` (a root's components) is a dyld shared cache file
/// (`dyld_shared_cache_<arch>[.<n>…]`): one a system update replaces but
/// nothing writes in place, so its pages may be kept for as long as the
/// root is used (a [`crate::fs::Passthrough::unchanging`] rule).
#[must_use]
pub fn is_cache_file(path: &[String], kind: Option<crate::fs::NodeKind>) -> bool {
    kind == Some(crate::fs::NodeKind::File)
        && path
            .last()
            .is_some_and(|n| n.starts_with("dyld_shared_cache_"))
}

/// `DYLD_CACHE_SLIDE_PAGE_ATTR_EXTRA` (v2): the start indexes `page_extras`.
const V2_EXTRA: u16 = 0x8000;
/// `DYLD_CACHE_SLIDE_PAGE_ATTR_NO_REBASE` (v2).
const V2_NO_REBASE: u16 = 0x4000;
/// `DYLD_CACHE_SLIDE_PAGE_ATTR_END` (v2): the last of a page's extras.
const V2_END: u16 = 0x8000;
/// `DYLD_CACHE_SLIDE_PAGE_VALUE` (v2).
const V2_VALUE: u16 = 0x3FFF;
/// `DYLD_CACHE_SLIDE_V3_PAGE_ATTR_NO_REBASE`, and v5's.
const V3_NO_REBASE: u16 = 0xFFFF;

/// One mapping's slide info.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlideInfo {
    V2 {
        page_size: u64,
        delta_mask: u64,
        value_add: u64,
        starts: Vec<u16>,
        extras: Vec<u16>,
    },
    V3 {
        page_size: u64,
        value_add: u64,
        starts: Vec<u16>,
    },
    V5 {
        page_size: u64,
        value_add: u64,
        starts: Vec<u16>,
    },
}

/// An authenticated pointer [`SlideInfo::slide_page`] found: `value` (its
/// target, slid) is to be signed with `key` and `modifier` and stored at
/// byte `offset` of the page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuthPointer {
    pub offset: usize,
    pub value: u64,
    pub modifier: u64,
    pub key: PacKey,
}

/// Why slide info can't be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlideError {
    /// Too short for what its header says, or a version nixvm doesn't know.
    Malformed(&'static str),
    /// A chain runs off its page or names a page past the starts.
    BadChain,
}

impl core::fmt::Display for SlideError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Malformed(w) => write!(f, "malformed slide info: {w}"),
            Self::BadChain => write!(f, "a slide chain leaves its page"),
        }
    }
}

impl std::error::Error for SlideError {}

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}
fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}
fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

fn u16s(b: &[u8], at: usize, n: usize) -> Option<Vec<u16>> {
    (0..n).map(|i| u16_at(b, at + 2 * i)).collect()
}

/// `__builtin_ptrauth_blend_discriminator`: the address with the 16-bit
/// diversity in its top bits.
#[must_use]
pub const fn blend(addr: u64, diversity: u16) -> u64 {
    (addr & 0x0000_FFFF_FFFF_FFFF) | (diversity as u64) << 48
}

impl SlideInfo {
    /// Parse slide info (`dyld_cache_slide_info2`/`3`/`5`).
    ///
    /// # Errors
    /// [`SlideError::Malformed`] for a short buffer or an unknown version.
    pub fn parse(b: &[u8]) -> Result<Self, SlideError> {
        let short = SlideError::Malformed("short");
        let version = u32_at(b, 0).ok_or(short.clone())?;
        let page_size = u64::from(u32_at(b, 4).ok_or(short.clone())?);
        if !matches!(page_size, 0x1000 | 0x4000) {
            return Err(SlideError::Malformed("page size"));
        }
        match version {
            2 => {
                let starts_off = u32_at(b, 8).ok_or(short.clone())? as usize;
                let starts_n = u32_at(b, 12).ok_or(short.clone())? as usize;
                let extras_off = u32_at(b, 16).ok_or(short.clone())? as usize;
                let extras_n = u32_at(b, 20).ok_or(short.clone())? as usize;
                let delta_mask = u64_at(b, 24).ok_or(short.clone())?;
                let value_add = u64_at(b, 32).ok_or(short.clone())?;
                if delta_mask == 0 {
                    return Err(SlideError::Malformed("delta mask"));
                }
                Ok(Self::V2 {
                    page_size,
                    delta_mask,
                    value_add,
                    starts: u16s(b, starts_off, starts_n).ok_or(short.clone())?,
                    extras: u16s(b, extras_off, extras_n).ok_or(short)?,
                })
            }
            3 | 5 => {
                let n = u32_at(b, 8).ok_or(short.clone())? as usize;
                let value_add = u64_at(b, 16).ok_or(short.clone())?;
                let starts = u16s(b, 24, n).ok_or(short)?;
                Ok(if version == 3 {
                    Self::V3 {
                        page_size,
                        value_add,
                        starts,
                    }
                } else {
                    Self::V5 {
                        page_size,
                        value_add,
                        starts,
                    }
                })
            }
            _ => Err(SlideError::Malformed("version")),
        }
    }

    /// The page size the starts are counted in.
    #[must_use]
    pub fn page_size(&self) -> u64 {
        match self {
            Self::V2 { page_size, .. }
            | Self::V3 { page_size, .. }
            | Self::V5 { page_size, .. } => *page_size,
        }
    }

    /// How many pages it covers.
    #[must_use]
    pub fn pages(&self) -> usize {
        match self {
            Self::V2 { starts, .. } | Self::V3 { starts, .. } | Self::V5 { starts, .. } => {
                starts.len()
            }
        }
    }

    /// Whether it may hold authenticated pointers (arm64e's formats).
    #[must_use]
    pub fn authenticates(&self) -> bool {
        !matches!(self, Self::V2 { .. })
    }

    /// Rebase page `index` (`page`, [`Self::page_size`] bytes, which the
    /// process sees at `addr`) for a cache slid by `slide`. Plain pointers
    /// are stored; authenticated ones get their target stored *unsigned* and
    /// are pushed on `auth` (their modifiers blend `addr`), for the caller to
    /// sign and store over it.
    ///
    /// # Errors
    /// [`SlideError::BadChain`] for a chain that leaves the page (or a page
    /// beyond the slide info); the page is then partly rebased.
    pub fn slide_page(
        &self,
        index: usize,
        page: &mut [u8],
        addr: u64,
        slide: u64,
        auth: &mut Vec<AuthPointer>,
    ) -> Result<(), SlideError> {
        match self {
            Self::V2 {
                delta_mask,
                value_add,
                starts,
                extras,
                ..
            } => {
                let &start = starts.get(index).ok_or(SlideError::BadChain)?;
                if start == V2_NO_REBASE {
                    return Ok(());
                }
                if start & V2_EXTRA == 0 {
                    return v2_chain(page, usize::from(start) * 4, *delta_mask, *value_add, slide);
                }
                let mut i = usize::from(start & V2_VALUE);
                loop {
                    let &info = extras.get(i).ok_or(SlideError::BadChain)?;
                    v2_chain(
                        page,
                        usize::from(info & V2_VALUE) * 4,
                        *delta_mask,
                        *value_add,
                        slide,
                    )?;
                    if info & V2_END != 0 {
                        return Ok(());
                    }
                    i += 1;
                }
            }
            Self::V3 {
                value_add, starts, ..
            } => {
                let &start = starts.get(index).ok_or(SlideError::BadChain)?;
                if start == V3_NO_REBASE {
                    return Ok(());
                }
                walk(page, usize::from(start), |at, v| {
                    let next = ((v & 0x3FF8_0000_0000_0000) >> 51) as usize * 8;
                    if v & (1 << 63) != 0 {
                        let target = (v & 0xFFFF_FFFF)
                            .wrapping_add(slide)
                            .wrapping_add(*value_add);
                        let diversity = (v >> 32) as u16;
                        let key = match (v >> 49) & 3 {
                            0 => PacKey::Ia,
                            1 => PacKey::Ib,
                            2 => PacKey::Da,
                            _ => PacKey::Db,
                        };
                        let modifier = if v & (1 << 48) != 0 {
                            blend(addr.wrapping_add(at as u64), diversity)
                        } else {
                            u64::from(diversity)
                        };
                        auth.push(AuthPointer {
                            offset: at,
                            value: target,
                            modifier,
                            key,
                        });
                        (target, next)
                    } else {
                        let top8 = v & 0x0007_F800_0000_0000;
                        let low43 = v & 0x0000_07FF_FFFF_FFFF;
                        ((top8 << 13 | low43).wrapping_add(slide), next)
                    }
                })
            }
            Self::V5 {
                value_add, starts, ..
            } => {
                let &start = starts.get(index).ok_or(SlideError::BadChain)?;
                if start == V3_NO_REBASE {
                    return Ok(());
                }
                walk(page, usize::from(start), |at, v| {
                    let next = ((v & 0x7FF0_0000_0000_0000) >> 52) as usize * 8;
                    let target = (v & 0x3_FFFF_FFFF)
                        .wrapping_add(*value_add)
                        .wrapping_add(slide);
                    if v & (1 << 63) != 0 {
                        let diversity = ((v >> 34) & 0xFFFF) as u16;
                        let key = if v & (1 << 51) != 0 {
                            PacKey::Da
                        } else {
                            PacKey::Ia
                        };
                        let modifier = if v & (1 << 50) != 0 {
                            blend(addr.wrapping_add(at as u64), diversity)
                        } else {
                            u64::from(diversity)
                        };
                        auth.push(AuthPointer {
                            offset: at,
                            value: target,
                            modifier,
                            key,
                        });
                        (target, next)
                    } else {
                        let high8 = (v << 22) & 0xFF00_0000_0000_0000;
                        (target.wrapping_add(high8), next)
                    }
                })
            }
        }
    }
}

/// Walk a v3/v5 chain from byte `start`: `link(offset, raw)` gives each
/// link's new value and the distance to the next (0: the last).
fn walk(
    page: &mut [u8],
    start: usize,
    mut link: impl FnMut(usize, u64) -> (u64, usize),
) -> Result<(), SlideError> {
    let mut at = start;
    loop {
        let slot = page.get_mut(at..at + 8).ok_or(SlideError::BadChain)?;
        let raw = u64::from_le_bytes(slot.try_into().unwrap());
        let (value, next) = link(at, raw);
        slot.copy_from_slice(&value.to_le_bytes());
        if next == 0 {
            return Ok(());
        }
        at += next;
    }
}

/// One v2 chain (64-bit) from byte `start` (XNU's `rebase_chain_64`).
fn v2_chain(
    page: &mut [u8],
    start: usize,
    delta_mask: u64,
    value_add: u64,
    slide: u64,
) -> Result<(), SlideError> {
    let shift = delta_mask.trailing_zeros().saturating_sub(2);
    let last = page.len() - 8;
    let mut at = start;
    let mut delta = 1;
    while delta != 0 && at <= last {
        let slot = &mut page[at..at + 8];
        let mut v = u64::from_le_bytes(slot.try_into().unwrap());
        delta = ((v & delta_mask) >> shift) as usize;
        v &= !delta_mask;
        if v != 0 {
            v = v.wrapping_add(value_add).wrapping_add(slide);
        }
        slot.copy_from_slice(&v.to_le_bytes());
        at = at.saturating_add(delta);
    }
    if at.checked_add(4) == Some(page.len()) {
        // A pointer straddling the page: its low half is here.
        let slot = &mut page[at..at + 4];
        let v = u32::from_le_bytes(slot.try_into().unwrap()).wrapping_add(slide as u32);
        slot.copy_from_slice(&v.to_le_bytes());
    } else if at > last && delta != 0 {
        return Err(SlideError::BadChain);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(version: u32, page_size: u32, n: u32, value_add: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&version.to_le_bytes());
        b.extend_from_slice(&page_size.to_le_bytes());
        b.extend_from_slice(&n.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&value_add.to_le_bytes());
        b
    }

    #[test]
    fn v5_rebases_plain_and_hands_back_authenticated_pointers() {
        let base = 0x1_8000_0000u64;
        let mut info = header(5, 0x4000, 2, base);
        info.extend_from_slice(&0x0010u16.to_le_bytes()); // page 0 starts at 16
        info.extend_from_slice(&0xFFFFu16.to_le_bytes()); // page 1: nothing
        let si = SlideInfo::parse(&info).unwrap();
        assert_eq!(si.pages(), 2);
        assert!(si.authenticates());
        let mut page = vec![0u8; 0x4000];
        // At 16: plain, target offset 0x1234, high8 0xAB, next 2 (16 bytes on).
        let plain = 0x1234u64 | 0xABu64 << 34 | 2u64 << 52;
        page[16..24].copy_from_slice(&plain.to_le_bytes());
        // At 32: auth, offset 0x5678, diversity 0xBEEF, addrDiv, data key, last.
        let authp = 0x5678u64 | 0xBEEFu64 << 34 | 1 << 50 | 1 << 51 | 1 << 63;
        page[32..40].copy_from_slice(&authp.to_le_bytes());
        let mut auth = Vec::new();
        let addr = 0x1_9000_0000;
        si.slide_page(0, &mut page, addr, 0, &mut auth).unwrap();
        let read = |at: usize| u64::from_le_bytes(page[at..at + 8].try_into().unwrap());
        assert_eq!(read(16), base + 0x1234 + (0xABu64 << 56));
        assert_eq!(read(32), base + 0x5678, "unsigned target stored");
        assert_eq!(
            auth,
            [AuthPointer {
                offset: 32,
                value: base + 0x5678,
                modifier: blend(addr + 32, 0xBEEF),
                key: PacKey::Da,
            }]
        );
        let mut untouched = vec![7u8; 0x4000];
        si.slide_page(1, &mut untouched, addr, 0, &mut auth)
            .unwrap();
        assert!(untouched.iter().all(|&b| b == 7));
        assert_eq!(
            si.slide_page(2, &mut untouched, addr, 0, &mut auth),
            Err(SlideError::BadChain)
        );
    }

    #[test]
    fn v3_keys_and_plain_pointers_with_a_slide() {
        let mut info = header(3, 0x4000, 1, 0x1_8000_0000);
        info.extend_from_slice(&0u16.to_le_bytes());
        let si = SlideInfo::parse(&info).unwrap();
        let mut page = vec![0u8; 0x4000];
        // Plain: top8 0x12 in bits 43..51, low43 0x4000, next 1 (8 bytes).
        let plain = 0x4000u64 | 0x12u64 << 43 | 1u64 << 51;
        page[0..8].copy_from_slice(&plain.to_le_bytes());
        // Auth with the IB key, no address diversity, last.
        let authp = 0x100u64 | 0x42u64 << 32 | 1 << 49 | 1 << 63;
        page[8..16].copy_from_slice(&authp.to_le_bytes());
        let mut auth = Vec::new();
        si.slide_page(0, &mut page, 0x1_8000_0000, 0x4000, &mut auth)
            .unwrap();
        let read = |at: usize| u64::from_le_bytes(page[at..at + 8].try_into().unwrap());
        assert_eq!(read(0), (0x12u64 << 56 | 0x4000) + 0x4000);
        assert_eq!(auth[0].key, PacKey::Ib);
        assert_eq!(auth[0].modifier, 0x42);
        assert_eq!(auth[0].value, 0x1_8000_0000 + 0x100 + 0x4000);
    }

    #[test]
    fn v2_strips_the_links_and_follows_extras() {
        let mut b = Vec::new();
        for w in [2u32, 0x1000, 40, 2, 44, 2] {
            b.extend_from_slice(&w.to_le_bytes());
        }
        let delta_mask = 0x00FF_FF00_0000_0000u64;
        b.extend_from_slice(&delta_mask.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        // starts: page 0 at 0, page 1 via extras[0].
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&(V2_EXTRA).to_le_bytes());
        // extras: a chain at 8, then (last) one at 64.
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&(16 | V2_END).to_le_bytes());
        let si = SlideInfo::parse(&b).unwrap();
        assert!(!si.authenticates());
        let shift = delta_mask.trailing_zeros() - 2;
        let link = |target: u64, next_bytes: u64| target | (next_bytes << shift);
        let mut page = vec![0u8; 0x1000];
        page[0..8].copy_from_slice(&link(0x1_8000_1000, 8).to_le_bytes());
        page[8..16].copy_from_slice(&link(0x1_8000_2000, 0).to_le_bytes());
        let mut auth = Vec::new();
        si.slide_page(0, &mut page, 0, 0x10, &mut auth).unwrap();
        let read = |p: &[u8], at: usize| u64::from_le_bytes(p[at..at + 8].try_into().unwrap());
        assert_eq!(read(&page, 0), 0x1_8000_1010);
        assert_eq!(read(&page, 8), 0x1_8000_2010);
        let mut p1 = vec![0u8; 0x1000];
        p1[8..16].copy_from_slice(&link(0x1_8000_3000, 0).to_le_bytes());
        p1[64..72].copy_from_slice(&link(0x1_8000_4000, 0).to_le_bytes());
        si.slide_page(1, &mut p1, 0, 0, &mut auth).unwrap();
        assert_eq!(read(&p1, 8), 0x1_8000_3000);
        assert_eq!(read(&p1, 64), 0x1_8000_4000);
        assert_eq!(auth, []);
    }

    #[test]
    fn bad_slide_info_is_refused() {
        assert!(SlideInfo::parse(&[1, 0, 0]).is_err());
        assert!(SlideInfo::parse(&header(4, 0x4000, 0, 0)).is_err());
        assert!(SlideInfo::parse(&header(5, 0x2000, 0, 0)).is_err());
        // A chain running off the page.
        let mut info = header(5, 0x4000, 1, 0);
        info.extend_from_slice(&0x3FFCu16.to_le_bytes());
        let si = SlideInfo::parse(&info).unwrap();
        let mut page = vec![0u8; 0x4000];
        assert_eq!(
            si.slide_page(0, &mut page, 0, 0, &mut Vec::new()),
            Err(SlideError::BadChain)
        );
    }
}
