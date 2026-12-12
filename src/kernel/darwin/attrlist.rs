//! `getattrlistbulk`: a directory's entries with the attributes an
//! `attrlist` asks for, packed Darwin's way — what libSystem's `fts` (and
//! so `ls`, `find`) reads directories with.
//!
//! An entry is its length (`u32`), then — with `ATTR_CMN_RETURNED_ATTRS` —
//! the `attribute_set_t` of what is valid, then each asked-for attribute in
//! bit order, packed at 4-byte alignment (a name is an `attrreference_t`
//! whose bytes follow the fixed part), padded to 8 bytes. Common attributes
//! come first, then a directory's or a file's own; with
//! `FSOPT_PACK_INVAL_ATTRS` the ones that don't apply are there as zeros
//! (not marked returned), without it they are left out.

use super::{Call, Kernel, Post, SCRATCH_BIG, ServiceCtx, is_err, linux_nr};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::vcpu::{GuestMemory, Vcpu};

/// `ATTR_CMN_*` sizes in the fixed part, by bit; 0: not one nixvm packs.
const COMMON: [usize; 31] = [
    8,  // NAME (attrreference_t)
    4,  // DEVID
    8,  // FSID
    4,  // OBJTYPE
    4,  // OBJTAG
    8,  // OBJID
    8,  // OBJPERMANENTID
    8,  // PAROBJID
    4,  // SCRIPT
    16, // CRTIME
    16, // MODTIME
    16, // CHGTIME
    16, // ACCTIME
    16, // BKUPTIME
    32, // FNDRINFO
    4,  // OWNERID
    4,  // GRPID
    4,  // ACCESSMASK
    4,  // FLAGS
    4,  // GEN_COUNT
    4,  // DOCUMENT_ID
    4,  // USERACCESS
    8,  // EXTENDED_SECURITY (attrreference_t, empty)
    16, // UUID
    16, // GRPUUID
    8,  // FILEID
    8,  // PARENTID
    0,  // FULLPATH
    16, // ADDEDTIME
    4,  // ERROR
    4,  // DATA_PROTECT_FLAGS
];
/// `ATTR_FILE_*` sizes: LINKCOUNT, TOTALSIZE, ALLOCSIZE, IOBLOCKSIZE,
/// CLUMPSIZE, DEVTYPE, FILETYPE, FORKCOUNT, (FORKLIST), DATALENGTH,
/// DATAALLOCSIZE, (DATAEXTENTS), RSRCLENGTH, RSRCALLOCSIZE.
const FILE: [usize; 14] = [4, 8, 8, 4, 4, 4, 4, 4, 0, 8, 8, 0, 8, 8];
/// `ATTR_DIR_*` sizes: LINKCOUNT, ENTRYCOUNT, MOUNTSTATUS, ALLOCSIZE,
/// IOBLOCKSIZE, DATALENGTH.
const DIR: [usize; 6] = [4, 4, 4, 8, 4, 8];
/// `ATTR_CMN_RETURNED_ATTRS`.
const RETURNED: u32 = 0x8000_0000;
/// `FSOPT_PACK_INVAL_ATTRS`.
const PACK_INVAL: u64 = 8;

/// What one entry is, from a Linux `struct stat` (arm64's layout).
struct Stat<'a>(&'a [u8]);

impl Stat<'_> {
    fn u64(&self, o: usize) -> u64 {
        u64::from_le_bytes(self.0[o..o + 8].try_into().unwrap())
    }
    fn u32(&self, o: usize) -> u32 {
        u32::from_le_bytes(self.0[o..o + 4].try_into().unwrap())
    }
    fn mode(&self) -> u32 {
        self.u32(16)
    }
    fn is_dir(&self) -> bool {
        self.mode() & 0o170_000 == 0o040_000
    }
    /// `fsobj_type_t`: VREG 1, VDIR 2, VBLK 3, VCHR 4, VLNK 5, VSOCK 6,
    /// VFIFO 7.
    fn objtype(&self) -> u32 {
        match self.mode() & 0o170_000 {
            0o100_000 => 1,
            0o040_000 => 2,
            0o060_000 => 3,
            0o020_000 => 4,
            0o120_000 => 5,
            0o140_000 => 6,
            0o010_000 => 7,
            _ => 0,
        }
    }
    fn time(&self, o: usize) -> [u8; 16] {
        let mut t = [0u8; 16];
        t[..8].copy_from_slice(&self.u64(o).to_le_bytes());
        t[8..].copy_from_slice(&self.u64(o + 8).to_le_bytes());
        t
    }
}

/// Validate `list`'s asks: whether nixvm packs every one.
fn supported(common: u32, dir: u32, file: u32) -> bool {
    let ok = |bits: u32, sizes: &[usize]| {
        (0..32).all(|b| bits & (1 << b) == 0 || sizes.get(b).is_some_and(|&s| s != 0))
    };
    ok(common & !RETURNED, &COMMON) && ok(dir, &DIR) && ok(file, &FILE)
}

/// One entry, as asked: `(common, dir, file)` attribute bits, `pack_inval`.
fn entry(name: &[u8], st: &Stat<'_>, asks: (u32, u32, u32), pack_inval: bool) -> Vec<u8> {
    let (common, dir, file) = asks;
    let is_dir = st.is_dir();
    let mut fixed: Vec<u8> = vec![0; 4];
    let ret_at = if common & RETURNED != 0 {
        fixed.extend_from_slice(&[0; 20]);
        Some(4)
    } else {
        None
    };
    let mut returned = [common, 0, 0, 0, 0];
    let mut name_ref = None;
    for (b, &size) in COMMON.iter().enumerate() {
        if common & (1 << b) == 0 {
            continue;
        }
        let v: Vec<u8> = match 1u32 << b {
            0x1 => {
                name_ref = Some(fixed.len());
                vec![0; 8]
            }
            0x2 => (st.u64(0) as u32).to_le_bytes().to_vec(),
            0x4 => {
                let mut v = (st.u64(0) as u32).to_le_bytes().to_vec();
                v.extend_from_slice(&[0; 4]);
                v
            }
            0x8 => st.objtype().to_le_bytes().to_vec(),
            0x20 | 0x40 => {
                let mut v = (st.u64(8) as u32).to_le_bytes().to_vec();
                v.extend_from_slice(&[0; 4]);
                v
            }
            // Birth time: the change time is the best there is.
            0x200 | 0x800 => st.time(104).to_vec(),
            0x400 => st.time(88).to_vec(),
            0x1000 => st.time(72).to_vec(),
            0x8000 => st.u32(24).to_le_bytes().to_vec(),
            0x10000 => st.u32(28).to_le_bytes().to_vec(),
            0x20000 => (st.mode() & 0o7777).to_le_bytes().to_vec(),
            0x0200_0000 => st.u64(8).to_le_bytes().to_vec(),
            // What nixvm doesn't keep: zeros, not marked returned (but the
            // flags, generation and protection class, whose zero is right).
            other => {
                if !matches!(other, 0x40000 | 0x80000 | 0x4000_0000) {
                    returned[0] &= !other;
                }
                vec![0; size]
            }
        };
        fixed.extend_from_slice(&v);
    }
    // A directory's attributes, then a file's.
    for (bits, sizes, applies, slot) in [(dir, &DIR[..], is_dir, 2), (file, &FILE[..], !is_dir, 3)]
    {
        if bits == 0 || (!applies && !pack_inval) {
            continue;
        }
        if applies {
            returned[slot] = bits;
        }
        for (b, &size) in sizes.iter().enumerate() {
            if bits & (1 << b) == 0 {
                continue;
            }
            let blocks = st.u64(64) * 512;
            let v: Vec<u8> = if !applies {
                vec![0; size]
            } else if slot == 2 {
                match b {
                    0 => st.u32(20).to_le_bytes().to_vec(),
                    3 => blocks.to_le_bytes().to_vec(),
                    4 => st.u32(56).to_le_bytes().to_vec(),
                    5 => st.u64(48).to_le_bytes().to_vec(),
                    _ => vec![0; size],
                }
            } else {
                match b {
                    0 => st.u32(20).to_le_bytes().to_vec(),
                    1 | 9 => st.u64(48).to_le_bytes().to_vec(),
                    2 | 10 => blocks.to_le_bytes().to_vec(),
                    3 => st.u32(56).to_le_bytes().to_vec(),
                    5 => (st.u64(32) as u32).to_le_bytes().to_vec(),
                    6 => (st.mode() & 0o170_000).to_le_bytes().to_vec(),
                    7 => 1u32.to_le_bytes().to_vec(),
                    _ => vec![0; size],
                }
            };
            fixed.extend_from_slice(&v);
        }
    }
    if let Some(at) = ret_at {
        for (i, w) in returned.iter().enumerate() {
            fixed[at + i * 4..at + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    if let Some(at) = name_ref {
        let off = (fixed.len() - at) as u32;
        fixed[at..at + 4].copy_from_slice(&off.to_le_bytes());
        fixed[at + 4..at + 8].copy_from_slice(&(name.len() as u32 + 1).to_le_bytes());
        fixed.extend_from_slice(name);
        fixed.push(0);
    }
    fixed.resize(fixed.len().div_ceil(8) * 8, 0);
    let len = fixed.len() as u32;
    fixed[..4].copy_from_slice(&len.to_le_bytes());
    fixed
}

impl Kernel {
    /// `getattrlistbulk(dirfd, attrlist *, buf, size, options)`: the next
    /// entries of `dirfd` that fit, and how many.
    pub(super) fn darwin_getattrlistbulk(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = i64::from(a[0] as i32) as u64;
        let Ok(list) = mem.read_vec(a[1], 24) else {
            return Call::fail(Errno::EFAULT);
        };
        let word = |o: usize| u32::from_le_bytes(list[o..o + 4].try_into().unwrap());
        let (common, vol, dir, file, fork) = (word(4), word(8), word(12), word(16), word(20));
        // A name is required; volume and fork attributes aren't for
        // directory entries.
        if u16::from_le_bytes([list[0], list[1]]) != 5
            || common & 1 == 0
            || vol != 0
            || fork != 0
            || !supported(common, dir, file)
        {
            return Call::fail(Errno::EINVAL);
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let call = |k: &Self,
                    cx: &mut ServiceCtx,
                    sys: Sysno,
                    args: [u64; 6],
                    vcpu: &mut dyn Vcpu,
                    mem: &mut GuestMemory| {
            k.dispatch(cx, sys, linux_nr(sys), &args, vcpu, mem)
        };
        let start = call(self, cx, Sysno::Lseek, [fd, 0, 1, 0, 0, 0], vcpu, mem);
        if is_err(start) {
            return Call::done(start, Post::Bsd);
        }
        let room = (a[3] & 0xffff_ffff).min(super::SCRATCH_LEN - SCRATCH_BIG);
        let n = call(
            self,
            cx,
            Sysno::Getdents64,
            [fd, s + SCRATCH_BIG, room, 0, 0, 0],
            vcpu,
            mem,
        );
        if is_err(n) {
            return Call::done(n, Post::Bsd);
        }
        let Ok(raw) = mem.read_vec(s + SCRATCH_BIG, n as usize) else {
            return Call::fail(Errno::EFAULT);
        };
        let mut out = Vec::new();
        let mut count = 0u64;
        let mut at = 0usize;
        let mut resume = None;
        let mut last_off = start as u64;
        while at + 19 <= raw.len() {
            let off = u64::from_le_bytes(raw[at + 8..at + 16].try_into().unwrap());
            let reclen = usize::from(u16::from_le_bytes([raw[at + 16], raw[at + 17]]));
            if reclen == 0 || at + reclen > raw.len() {
                break;
            }
            let name = &raw[at + 19..at + reclen];
            let name = &name[..name.iter().position(|&b| b == 0).unwrap_or(name.len())];
            if name != b"." && name != b".." {
                // fstatat(dirfd, name, AT_SYMLINK_NOFOLLOW) into the scratch.
                let mut cname = name.to_vec();
                cname.push(0);
                if cname.len() > 0x700 || mem.write(s + 0x100, &cname).is_err() {
                    return Call::fail(Errno::EFAULT);
                }
                let r = call(
                    self,
                    cx,
                    Sysno::Newfstatat,
                    [fd, s + 0x100, s + 0x800, 0x100, 0, 0],
                    vcpu,
                    mem,
                );
                if !is_err(r)
                    && let Ok(st) = mem.read_vec(s + 0x800, 128)
                {
                    let e = entry(
                        name,
                        &Stat(&st),
                        (common, dir, file),
                        a[4] & PACK_INVAL != 0,
                    );
                    if out.len() + e.len() > (a[3] & 0xffff_ffff) as usize {
                        resume = Some(last_off);
                        break;
                    }
                    out.extend_from_slice(&e);
                    count += 1;
                }
            }
            last_off = off;
            at += reclen;
        }
        if let Some(pos) = resume {
            call(self, cx, Sysno::Lseek, [fd, pos, 0, 0, 0, 0], vcpu, mem);
            if count == 0 {
                return Call::fail(Errno::EINVAL);
            }
        }
        if mem.write(a[2], &out).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(count as i64, Post::Bsd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stat(mode: u32, size: u64) -> Vec<u8> {
        let mut st = vec![0u8; 128];
        st[8..16].copy_from_slice(&42u64.to_le_bytes());
        st[16..20].copy_from_slice(&mode.to_le_bytes());
        st[20..24].copy_from_slice(&1u32.to_le_bytes());
        st[48..56].copy_from_slice(&size.to_le_bytes());
        st
    }

    #[test]
    fn an_entry_is_packed_as_fts_reads_it() {
        // fts's ask: RETURNED_ATTRS|NAME|DEVID|OBJTYPE|CRTIME|MODTIME|
        // CHGTIME|ACCTIME|OWNERID|GRPID|ACCESSMASK|FLAGS|FILEID, and
        // LINKCOUNT|ALLOCSIZE|IOBLOCKSIZE|DEVTYPE|DATALENGTH.
        let common = 0x8000_0000
            | 0x1
            | 0x2
            | 0x8
            | 0x200
            | 0x400
            | 0x800
            | 0x1000
            | 0x8000
            | 0x10000
            | 0x20000
            | 0x40000
            | 0x0200_0000;
        let file = 0x1 | 0x4 | 0x8 | 0x20 | 0x200;
        assert!(supported(common, 0, file));
        let st = stat(0o100_644, 11);
        let e = entry(b"probe", &Stat(&st), (common, 0, file), true);
        // length, attribute_set_t, name ref, dev, objtype, 4 times, uid,
        // gid, mask, flags, ino; nlink, allocsize, blksize, rdev, size.
        let fixed: usize = 4 + 20 + 8 + 4 + 4 + 64 + 4 * 4 + 8 + 4 + 8 + 4 + 4 + 8;
        assert_eq!(e.len(), (fixed + 6).div_ceil(8) * 8);
        assert_eq!(
            u32::from_le_bytes(e[..4].try_into().unwrap()) as usize,
            e.len()
        );
        let name_off = u32::from_le_bytes(e[24..28].try_into().unwrap()) as usize;
        assert_eq!(&e[24 + name_off..24 + name_off + 6], b"probe\0");
        assert_eq!(u32::from_le_bytes(e[36..40].try_into().unwrap()), 1, "VREG");
        let size_at = fixed - 8;
        assert_eq!(
            u64::from_le_bytes(e[size_at..size_at + 8].try_into().unwrap()),
            11
        );
        // A directory: the file attributes are zeros, not returned.
        let d = entry(b"d", &Stat(&stat(0o040_755, 0)), (common, 0, file), true);
        assert_eq!(u32::from_le_bytes(d[36..40].try_into().unwrap()), 2, "VDIR");
        assert_eq!(
            u32::from_le_bytes(d[16..20].try_into().unwrap()),
            0,
            "no file attrs"
        );
    }
}
