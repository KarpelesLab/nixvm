//! The attribute-list calls: `getattrlist`, `fgetattrlist`,
//! `getattrlistat` (one node's attributes) and `getattrlistbulk` (a
//! directory's entries with theirs — what libSystem's `fts`, and so `ls`
//! and `find`, reads directories with).
//!
//! The answer is its length (`u32`), then — with `ATTR_CMN_RETURNED_ATTRS`
//! — the `attribute_set_t` of what is valid, then each asked-for attribute,
//! packed at 4-byte alignment: the common ones, the volume's, a
//! directory's or a file's own, the extended common ones. A string is an
//! `attrreference_t` (the offset from itself to the bytes, their length
//! with the NUL) whose bytes follow the fixed part.
//!
//! What nixvm doesn't keep for a file (Finder info, an ACL, the time it
//! was added to its directory) is left out when the caller asked which
//! attributes are valid — the space it would have taken stays at the end
//! of the fixed part, as XNU leaves it — and reads as zeros when it
//! didn't. With `FSOPT_PACK_INVAL_ATTRS` (`getattrlistbulk`) it is zeros
//! in place.
//!
//! The layouts, the packing order and which attributes a program may ask
//! for are as a Mac answers the same requests.

use super::files::{CWD, LinuxStat, NOFOLLOW, SCRATCH_AUX, SCRATCH_NAME};
use super::statfs::Volume;
use super::{Call, Kernel, Post, SCRATCH_BIG, ServiceCtx, is_err};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::vcpu::{GuestMemory, Vcpu};

/// `ATTR_BIT_MAP_COUNT`.
const BITMAP_COUNT: u16 = 5;
/// `ATTR_CMN_RETURNED_ATTRS`, `ATTR_CMN_ERROR`.
const RETURNED: u32 = 0x8000_0000;
const CMN_ERROR: u32 = 0x2000_0000;
/// `ATTR_CMN_GEN_COUNT`, `ATTR_CMN_DOCUMENT_ID`: not a program's to ask for.
const CMN_PRIVATE: u32 = 0x0018_0000;
/// The `ATTR_DIR_*`, `ATTR_FILE_*` and `ATTR_CMNEXT_*` a program may ask
/// for (the obsolete fork and extent lists are `EINVAL`).
const DIR_VALID: u32 = 0x3f;
const FILE_VALID: u32 = 0x363f;
const EXT_VALID: u32 = 0x1ffc;
/// The `ATTR_VOL_*` there are (`ATTR_VOL_INFO` among them).
const VOL_VALID: u32 = 0xf0ff_ffff;
/// `FSOPT_NOFOLLOW`, `FSOPT_PACK_INVAL_ATTRS`, `FSOPT_ATTR_CMN_EXTENDED`.
const FSOPT_NOFOLLOW: u64 = 0x1;
const FSOPT_PACK_INVAL: u64 = 0x8;
const FSOPT_CMN_EXTENDED: u64 = 0x20;
/// `VOL_CAP_FMT_*` nixvm's filesystems have: persistent object IDs,
/// symlinks, hard links, sparse files, case-sensitive and -preserving
/// names, a fast `statfs`, files past 2 TB, 64-bit object IDs — and all
/// there are (files can be immutable: `VOL_CAP_FMT_NO_IMMUTABLE_FILES`
/// is known and not set).
const CAP_FORMAT: (u32, u32) = (0x0002_0f47, 0x07ff_ffff);
/// `VOL_CAP_INT_*`: attribute lists, `F_PREALLOCATE`, advisory locks,
/// `flock`, `access` by attribute, extended attributes, clones
/// (`clonefileat`, which copies), renames that swap and that don't
/// replace.
const CAP_INTERFACES: (u32, u32) = (0x000d_4b42, 0x01ff_ffff);

/// What a call asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Ask {
    common: u32,
    vol: u32,
    dir: u32,
    file: u32,
    /// `ATTR_CMNEXT_*` (the fork attributes' word, with
    /// `FSOPT_ATTR_CMN_EXTENDED`).
    ext: u32,
}

impl Ask {
    /// From a `struct attrlist` and the call's options: `EINVAL` for one
    /// that isn't, or that names an attribute there isn't.
    fn read(list: &[u8], options: u64) -> Result<Self, Errno> {
        let word = |o: usize| u32::from_le_bytes(list[o..o + 4].try_into().unwrap());
        if u16::from_le_bytes([list[0], list[1]]) != BITMAP_COUNT {
            return Err(Errno::EINVAL);
        }
        let ask = Self {
            common: word(4),
            vol: word(8),
            dir: word(12),
            file: word(16),
            // The fork attributes proper are long gone: ignored.
            ext: if options & FSOPT_CMN_EXTENDED != 0 {
                word(20)
            } else {
                0
            },
        };
        if ask.common & CMN_PRIVATE != 0
            || ask.dir & !DIR_VALID != 0
            || ask.file & !FILE_VALID != 0
            || ask.ext & !EXT_VALID != 0
            || ask.vol & !VOL_VALID != 0
            || (ask.vol != 0 && (ask.dir != 0 || ask.file != 0))
        {
            return Err(Errno::EINVAL);
        }
        Ok(ask)
    }

    /// The attributes nixvm answers, as `ATTR_VOL_ATTRIBUTES` lists them:
    /// common, volume, directory, file, extended.
    const SUPPORTED: [u32; 5] = [0xcfa7_bfff, 0xf0fa_f9ff, 0x3d, 0x362f, 0x2fc];
}

/// What is known of a node.
struct Node<'a> {
    /// Its name: a path's last component, a volume's name for its root.
    name: &'a [u8],
    st: &'a LinuxStat,
    /// Its path from the root, every symlink on the way resolved.
    path: Option<&'a [u8]>,
    /// Its path from its volume's mount point.
    relpath: Option<&'a [u8]>,
    /// Its directory's inode.
    parent: Option<u64>,
    /// What the caller may do with it: `R_OK | W_OK | X_OK`.
    access: u32,
    /// Its filesystem's `f_type`, and whether it is where one is mounted.
    fstype: u32,
    mount_root: bool,
    /// Its volume, when the volume's attributes are asked for.
    vol: Option<&'a Volume>,
}

/// `fsobj_type_t` of a mode: VREG 1, VDIR 2, VBLK 3, VCHR 4, VLNK 5,
/// VSOCK 6, VFIFO 7.
pub(super) fn objtype(mode: u32) -> u32 {
    match mode & 0o170_000 {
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

/// `fsobj_tag_t` of a filesystem type: `VT_APFS`, `VT_DEVFS`, `VT_OTHER`.
const fn objtag(fstype: u32) -> u32 {
    match fstype {
        0x1a => 25,
        0x13 => 18,
        _ => 24,
    }
}

/// What a caller with `euid`, `egid` and `groups` may do with `st`'s node.
fn user_access(st: &LinuxStat, euid: u32, egid: u32, groups: &[u32]) -> u32 {
    let mode = st.mode();
    if euid == 0 {
        return 6 | u32::from(st.is_dir() || mode & 0o111 != 0);
    }
    let bits = if euid == st.uid() {
        mode >> 6
    } else if egid == st.gid() || groups.contains(&st.gid()) {
        mode >> 3
    } else {
        mode
    };
    bits & 7
}

/// An answer being packed.
struct Packer {
    fixed: Vec<u8>,
    var: Vec<u8>,
    /// `attrreference_t`s to fill in: where in `fixed`, where in `var`.
    refs: Vec<(usize, usize)>,
    returned: [u32; 5],
    /// The caller asked which attributes are valid: the others are left
    /// out, their room kept at the end of the fixed part.
    valid: bool,
    pack_inval: bool,
    gap: usize,
}

impl Packer {
    /// Attribute `bit` of `group`: its value.
    fn put(&mut self, group: usize, bit: u32, v: &[u8]) {
        self.fixed.extend_from_slice(v);
        self.returned[group] |= bit;
    }

    fn put_u32(&mut self, group: usize, bit: u32, v: u32) {
        self.put(group, bit, &v.to_le_bytes());
    }

    fn put_u64(&mut self, group: usize, bit: u32, v: u64) {
        self.put(group, bit, &v.to_le_bytes());
    }

    /// A string attribute: its reference here, its bytes (and a NUL) after
    /// the fixed part.
    fn put_str(&mut self, group: usize, bit: u32, s: &[u8]) {
        self.refs.push((self.fixed.len(), self.var.len()));
        self.fixed.extend_from_slice(&[0; 4]);
        self.fixed
            .extend_from_slice(&(s.len() as u32 + 1).to_le_bytes());
        self.var.extend_from_slice(s);
        self.var.push(0);
        self.var.resize(self.var.len().div_ceil(4) * 4, 0);
        self.returned[group] |= bit;
    }

    /// An attribute of `size` bytes there is no value for.
    fn skip(&mut self, size: usize) {
        if self.valid && !self.pack_inval {
            self.gap += size;
        } else {
            self.fixed.resize(self.fixed.len() + size, 0);
        }
    }

    /// The answer: `bulk` entries are padded to 8 bytes.
    fn finish(mut self, bulk: bool) -> Vec<u8> {
        self.fixed.resize(self.fixed.len() + self.gap, 0);
        let base = self.fixed.len();
        for (at, off) in self.refs {
            let rel = (base - at + off) as u32;
            self.fixed[at..at + 4].copy_from_slice(&rel.to_le_bytes());
        }
        self.fixed.extend_from_slice(&self.var);
        if self.valid {
            for (i, w) in self.returned.iter().enumerate() {
                self.fixed[4 + i * 4..8 + i * 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        if bulk {
            self.fixed.resize(self.fixed.len().div_ceil(8) * 8, 0);
        }
        let len = self.fixed.len() as u32;
        self.fixed[..4].copy_from_slice(&len.to_le_bytes());
        self.fixed
    }
}

/// A `(seconds, nanoseconds)` time as a `struct timespec`.
fn timespec(t: (u64, u64)) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&t.0.to_le_bytes());
    b[8..].copy_from_slice(&t.1.to_le_bytes());
    b
}

/// `n`'s answer to `ask`.
#[allow(clippy::too_many_lines, clippy::match_same_arms)] // the attributes, in their order
fn pack(ask: &Ask, n: &Node<'_>, pack_inval: bool, bulk: bool) -> Vec<u8> {
    let st = n.st;
    let valid = ask.common & RETURNED != 0;
    let mut p = Packer {
        fixed: vec![0; if valid { 24 } else { 4 }],
        var: Vec::new(),
        refs: Vec::new(),
        returned: [if valid { RETURNED } else { 0 }, 0, 0, 0, 0],
        valid,
        pack_inval,
        gap: 0,
    };
    // An entry's error comes first; there is none.
    if ask.common & CMN_ERROR != 0 {
        p.skip(4);
    }
    let fsid = |fstype: u32| {
        let mut f = [0u8; 8];
        f[..4].copy_from_slice(&st.darwin_dev().to_le_bytes());
        f[4..].copy_from_slice(&fstype.to_le_bytes());
        f
    };
    for b in 0..31 {
        let bit = 1u32 << b;
        if ask.common & bit == 0 {
            continue;
        }
        match bit {
            0x1 => p.put_str(0, bit, n.name),
            0x2 => p.put_u32(0, bit, st.darwin_dev()),
            0x4 => p.put(0, bit, &fsid(n.fstype)),
            0x8 => p.put_u32(0, bit, objtype(st.mode())),
            0x10 => p.put_u32(0, bit, objtag(n.fstype)),
            // fsobj_id_t: the object's number, a generation.
            0x20 | 0x40 => p.put_u64(0, bit, st.ino() & 0xffff_ffff),
            0x80 => match n.parent {
                Some(ino) => p.put_u64(0, bit, ino & 0xffff_ffff),
                None => p.skip(8),
            },
            // The text encoding of its name: XNU's default.
            0x100 => p.put_u32(0, bit, 0x7e),
            // When it was made, where its filesystem keeps that (the
            // change time where not); when it last changed.
            0x200 => p.put(0, bit, &timespec(st.birth())),
            0x800 => p.put(0, bit, &timespec(st.time(2))),
            0x400 => p.put(0, bit, &timespec(st.time(1))),
            0x1000 => p.put(0, bit, &timespec(st.time(0))),
            // Never backed up.
            0x2000 => p.put(0, bit, &[0; 16]),
            // Finder info.
            0x4000 => p.skip(32),
            0x8000 => p.put_u32(0, bit, st.uid()),
            0x1_0000 => p.put_u32(0, bit, st.gid()),
            0x2_0000 => p.put_u32(0, bit, st.mode()),
            // Its flags (see `setattr`).
            0x4_0000 => p.put_u32(0, bit, st.flags()),
            0x20_0000 => p.put_u32(0, bit, n.access),
            // Its ACL: none.
            0x40_0000 => p.skip(8),
            // Its owner's and group's UUIDs: the null one.
            0x80_0000 | 0x100_0000 => p.put(0, bit, &[0; 16]),
            0x200_0000 => p.put_u64(0, bit, st.ino()),
            0x400_0000 => match n.parent {
                Some(ino) => p.put_u64(0, bit, ino),
                None => p.skip(8),
            },
            0x800_0000 => match n.path {
                Some(path) => p.put_str(0, bit, path),
                None => p.skip(8),
            },
            // When it was added to its directory.
            0x1000_0000 => p.skip(16),
            // Its data protection class: none.
            0x4000_0000 => p.put_u32(0, bit, 0),
            _ => {}
        }
    }
    if let Some(v) = n.vol {
        pack_volume(&mut p, ask.vol, v);
    }
    let is_dir = st.is_dir();
    let allocated = st.blocks() * 512;
    if ask.dir != 0 && (is_dir || pack_inval) {
        for b in 0..6 {
            let bit = 1u32 << b;
            if ask.dir & bit == 0 {
                continue;
            }
            let wide = matches!(bit, 0x8 | 0x20);
            if !is_dir {
                p.fixed.resize(p.fixed.len() + if wide { 8 } else { 4 }, 0);
                continue;
            }
            match bit {
                0x1 => p.put_u32(2, bit, st.nlink()),
                // How many entries it has: not counted.
                0x2 => p.skip(4),
                // DIR_MNTSTATUS_MNTPOINT.
                0x4 => p.put_u32(2, bit, u32::from(n.mount_root)),
                0x8 => p.put_u64(2, bit, allocated),
                0x10 => p.put_u32(2, bit, st.blksize()),
                _ => p.put_u64(2, bit, st.size()),
            }
        }
    }
    if ask.file != 0 && (!is_dir || pack_inval) {
        for b in 0..14 {
            let bit = 1u32 << b;
            if ask.file & bit == 0 {
                continue;
            }
            let wide = !matches!(bit, 0x1 | 0x8 | 0x10 | 0x20);
            if is_dir {
                p.fixed.resize(p.fixed.len() + if wide { 8 } else { 4 }, 0);
                continue;
            }
            match bit {
                0x1 => p.put_u32(3, bit, st.nlink()),
                0x2 | 0x200 => p.put_u64(3, bit, st.size()),
                0x4 | 0x400 => p.put_u64(3, bit, allocated),
                0x8 => p.put_u32(3, bit, st.blksize()),
                // The clump size: gone.
                0x10 => p.skip(4),
                0x20 => {
                    let dev = if matches!(st.kind(), 0o020_000 | 0o060_000) {
                        super::files::darwin_dev(st.rdev())
                    } else {
                        0
                    };
                    p.put_u32(3, bit, dev);
                }
                // The resource fork: none.
                _ => p.put_u64(3, bit, 0),
            }
        }
    }
    for b in 2..13 {
        let bit = 1u32 << b;
        if ask.ext & bit == 0 {
            continue;
        }
        match bit {
            0x4 => match n.relpath {
                Some(path) => p.put_str(4, bit, path),
                None => p.skip(8),
            },
            // What it alone takes on disk: all of it, with no clones.
            0x8 => p.put_u64(4, bit, allocated),
            0x10 => p.put_u64(4, bit, st.ino()),
            // nixvm has no firmlinks: the path is the path.
            0x20 => match n.path {
                Some(path) => p.put_str(4, bit, path),
                None => p.skip(8),
            },
            0x40 => p.put_u32(4, bit, st.darwin_dev()),
            0x80 => p.put(4, bit, &fsid(n.fstype)),
            // Its extended flags: none.
            0x200 => p.put_u64(4, bit, 0),
            // CLONE_REFCNT.
            0x1000 => p.skip(4),
            // CLONEID, RECURSIVE_GENCOUNT, ATTRIBUTION_TAG.
            _ => p.skip(8),
        }
    }
    p.finish(bulk)
}

/// The volume attributes `bits` of `v`, in the order XNU packs them
/// (the bits', but `SPACEUSED` after `SPACEAVAIL` and the names last).
#[allow(clippy::match_same_arms)] // the attributes, in their order
fn pack_volume(p: &mut Packer, bits: u32, v: &Volume) {
    const ORDER: [u32; 27] = [
        0x1,
        0x2,
        0x4,
        0x8,
        0x10,
        0x80_0000,
        0x20,
        0x40,
        0x80,
        0x100,
        0x200,
        0x400,
        0x800,
        0x1000,
        0x2000,
        0x4000,
        0x8000,
        0x1_0000,
        0x2_0000,
        0x4_0000,
        0x8_0000,
        0x1000_0000,
        0x2000_0000,
        0x4000_0000,
        0x10_0000,
        0x20_0000,
        0x40_0000,
    ];
    let bsize = u64::from(v.bsize);
    for bit in ORDER {
        if bits & bit == 0 {
            continue;
        }
        match bit {
            0x1 => p.put_u32(1, bit, v.kind.1),
            // The signature every volume without one of its own reads.
            0x2 => p.put_u32(1, bit, 0x4244),
            0x4 => p.put_u64(1, bit, v.blocks * bsize),
            0x8 => p.put_u64(1, bit, v.bfree * bsize),
            0x10 => p.put_u64(1, bit, v.bavail * bsize),
            0x80_0000 => p.put_u64(1, bit, v.blocks.saturating_sub(v.bfree) * bsize),
            0x20 | 0x40 => p.put_u64(1, bit, bsize),
            0x80 => p.put_u32(1, bit, 0x10_0000),
            0x100 => {
                let used = v.files.saturating_sub(v.ffree);
                p.put_u32(1, bit, used.min(u64::from(u32::MAX)) as u32);
            }
            // How many of its objects are files, how many directories.
            0x200 | 0x400 => p.skip(4),
            0x800 => p.put_u32(1, bit, v.files.min(u64::from(u32::MAX)) as u32),
            0x1000 => p.put_str(1, bit, v.on.as_bytes()),
            0x2000 => p.put_str(1, bit, v.name().as_bytes()),
            0x4000 => p.put_u32(1, bit, v.flags),
            0x8000 => p.put_str(1, bit, v.from.as_bytes()),
            // The text encodings in use.
            0x1_0000 => p.skip(8),
            0x2_0000 => {
                // vol_capabilities_attr_t: capabilities[4], valid[4].
                let mut c = [0u8; 32];
                for (i, w) in [CAP_FORMAT.0, CAP_INTERFACES.0, 0, 0]
                    .into_iter()
                    .chain([CAP_FORMAT.1, CAP_INTERFACES.1, 0, 0])
                    .enumerate()
                {
                    c[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }
                p.put(1, bit, &c);
            }
            // Its UUID: none.
            0x4_0000 => p.skip(16),
            // MOUNTEXTFLAGS: none.
            0x8_0000 => p.put_u32(1, bit, 0),
            // No quota, nothing reserved.
            0x1000_0000 | 0x2000_0000 => p.put_u64(1, bit, 0),
            0x4000_0000 => {
                // vol_attributes_attr_t: validattr, nativeattr.
                let mut a = [0u8; 40];
                for (i, w) in Ask::SUPPORTED.into_iter().chain(Ask::SUPPORTED).enumerate() {
                    a[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }
                p.put(1, bit, &a);
            }
            0x10_0000 => p.put_str(1, bit, v.kind.0.as_bytes()),
            // FSSUBTYPE, OWNER.
            _ => p.put_u32(1, bit, 0),
        }
    }
}

impl Kernel {
    /// `getattrlist(path, attrlist *, buf, size, options)`,
    /// `fgetattrlist(fd, …)` (`by_fd`) and `getattrlistat(dirfd, path, …)`:
    /// `a` is the Linux `dirfd` (or the descriptor), the path, then the
    /// call's arguments from the `attrlist` on.
    pub(super) fn darwin_getattrlist(
        &self,
        cx: &mut ServiceCtx,
        by_fd: bool,
        a: [u64; 6],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let options = a[5] & 0xffff_ffff;
        let Ok(list) = mem.read_vec(a[2], 24) else {
            return Call::fail(Errno::EFAULT);
        };
        let ask = match Ask::read(&list, options) {
            Ok(ask) => ask,
            Err(e) => return Call::fail(e),
        };
        if a[4] < 4 {
            return Call::fail(Errno::ERANGE);
        }
        let sys = if by_fd {
            Sysno::Fstat
        } else {
            Sysno::Newfstatat
        };
        if let Some(denied) = self.darwin_denied(cx, sys, mem) {
            return denied;
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let nofollow = options & FSOPT_NOFOLLOW != 0;
        let flags = if nofollow { NOFOLLOW } else { 0 };
        let at = s + SCRATCH_AUX;
        let mut st = match self.darwin_lstat(cx, a[0], a[1], flags, at, vcpu, mem) {
            Ok(st) => st,
            Err(e) => return Call::done(e, Post::Bsd),
        };
        // Where it is, every symlink on the way resolved.
        let mut abs = if by_fd {
            match Self::darwin_fd_abs(cx, a[0]) {
                Ok(p) => p,
                Err(e) => return Call::done(e, Post::Bsd),
            }
        } else {
            match self.darwin_canonical_at(cx, a[0], a[1], !nofollow, mem) {
                Ok(p) => Some(p),
                Err(e) => return Call::done(e, Post::Bsd),
            }
        };
        // A volume's attributes are its root's.
        let mut vol = None;
        if ask.vol != 0 {
            let Some(node) = abs.as_deref() else {
                return Call::fail(Errno::EINVAL);
            };
            let v = match self.darwin_volume_of(cx, node, vcpu, mem) {
                Ok(v) => v,
                Err(e) => return Call::done(e, Post::Bsd),
            };
            let Ok(name) = Self::darwin_put_cstr(mem, s + SCRATCH_NAME, v.on.as_bytes()) else {
                return Call::fail(Errno::EFAULT);
            };
            st = match self.darwin_lstat(cx, CWD, name, 0, at, vcpu, mem) {
                Ok(st) => st,
                Err(e) => return Call::done(e, Post::Bsd),
            };
            abs = Some(Self::under_root(&cx.cur.root.get(), &v.on));
            vol = Some(v);
        }
        let seen = abs.as_deref().map(|p| Self::as_seen_from_root(cx, p));
        let (fstype, mount_point, parent) = match abs.as_deref() {
            Some(p) => {
                let mut vfs = self.vfs_for(cx);
                let kind = super::statfs::kind_of(vfs.fs_type_at(p).unwrap_or(""));
                let point = vfs.mount_point_of(p);
                let dir = match p.rsplit_once('/') {
                    Some(("", _)) | None => "/",
                    Some((dir, _)) => dir,
                };
                (kind.1, point, vfs.stat(dir).map(|d| d.inode))
            }
            None => (0x13, None, None),
        };
        let mount_seen = mount_point
            .as_deref()
            .map(|p| Self::as_seen_from_root(cx, p));
        let mount_root = seen.is_some() && seen == mount_seen;
        // Its path from its volume, the leading slash kept.
        let relpath = match (seen.as_deref(), mount_seen.as_deref()) {
            (Some(p), Some("/")) => Some(p.to_string()),
            (Some(p), Some(m)) => match p.strip_prefix(m) {
                Some("") => Some("/".to_string()),
                Some(rest) => Some(rest.to_string()),
                None => None,
            },
            _ => None,
        };
        let volume_name;
        let name: &[u8] = match (&vol, seen.as_deref()) {
            (Some(v), _) => {
                volume_name = v.name();
                volume_name.as_bytes()
            }
            (None, Some(p)) if mount_root => {
                volume_name = super::statfs::volume_name(p);
                volume_name.as_bytes()
            }
            (None, Some(p)) => p.rsplit('/').next().unwrap_or("").as_bytes(),
            (None, None) => b"",
        };
        let node = Node {
            name,
            st: &st,
            path: seen.as_deref().map(str::as_bytes),
            relpath: relpath.as_deref().map(str::as_bytes),
            parent,
            access: user_access(&st, cx.cur.creds.euid, cx.cur.creds.egid, &cx.cur.groups),
            fstype,
            mount_root,
            vol: vol.as_ref(),
        };
        let out = pack(&ask, &node, false, false);
        // What fits; the length in front is the whole answer's.
        let n = out.len().min(a[4] as usize);
        if mem.write(a[3], &out[..n]).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(0, Post::Bsd)
    }

    /// The node `(dirfd, path)` names — `dirfd` Linux's — as an absolute
    /// path in the task's mount namespace with every symlink among its
    /// directories resolved, and its last component's too if `follow`.
    fn darwin_canonical_at(
        &self,
        cx: &ServiceCtx,
        dirfd: u64,
        path: u64,
        follow: bool,
        mem: &GuestMemory,
    ) -> Result<String, i64> {
        let efault = -i64::from(Errno::EFAULT.0);
        let raw = mem.read_cstr(path, 1025).map_err(|_| efault)?;
        let rel = String::from_utf8_lossy(&raw).into_owned();
        let mut vfs = self.vfs_for(cx);
        if follow {
            return self.lookup_at(&mut vfs, cx, dirfd as i64, &rel, true);
        }
        let abs = self.resolve_path(&mut vfs, cx, dirfd as i64, &rel);
        Ok(vfs.follow_until(&abs, &mut |_| true).unwrap_or(abs))
    }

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
        // What is valid must be asked for; a volume's attributes aren't an
        // entry's.
        let ask = match Ask::read(&list, a[4]) {
            Ok(ask) if ask.common & RETURNED != 0 && ask.vol == 0 => ask,
            _ => return Call::fail(Errno::EINVAL),
        };
        if let Some(denied) = self.darwin_denied(cx, Sysno::Getdents64, mem) {
            return denied;
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let start = self.darwin_sys(cx, Sysno::Lseek, [fd, 0, 1, 0, 0, 0], vcpu, mem);
        if is_err(start) {
            return Call::done(start, Post::Bsd);
        }
        // The directory: its entries' parent, the front of their paths.
        let dir = match self.darwin_lstat(cx, fd, 0, 0, s + SCRATCH_AUX, vcpu, mem) {
            Ok(st) => st,
            Err(e) => return Call::done(e, Post::Bsd),
        };
        let dir_abs = Self::darwin_fd_abs(cx, fd).ok().flatten();
        let dir_seen = dir_abs.as_deref().map(|p| Self::as_seen_from_root(cx, p));
        let (fstype, mount_seen) = match dir_abs.as_deref() {
            Some(p) => {
                let mut vfs = self.vfs_for(cx);
                let kind = super::statfs::kind_of(vfs.fs_type_at(p).unwrap_or(""));
                let point = vfs.mount_point_of(p);
                (kind.1, point.map(|m| Self::as_seen_from_root(cx, &m)))
            }
            None => (0x1a, None),
        };
        let room = (a[3] & 0xffff_ffff).min(super::SCRATCH_LEN - SCRATCH_BIG);
        let big = s + SCRATCH_BIG;
        let n = self.darwin_sys(cx, Sysno::Getdents64, [fd, big, room, 0, 0, 0], vcpu, mem);
        if is_err(n) {
            return Call::done(n, Post::Bsd);
        }
        let Ok(raw) = mem.read_vec(big, n as usize) else {
            return Call::fail(Errno::EFAULT);
        };
        let (euid, egid, groups) = (cx.cur.creds.euid, cx.cur.creds.egid, cx.cur.groups.clone());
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
                let Ok(cname) = Self::darwin_put_cstr(mem, s + SCRATCH_NAME, name) else {
                    return Call::fail(Errno::EFAULT);
                };
                let st = self.darwin_lstat(cx, fd, cname, NOFOLLOW, s + SCRATCH_AUX, vcpu, mem);
                if let Ok(st) = st {
                    let path = dir_seen.as_deref().map(|d| {
                        let mut p = d.trim_end_matches('/').as_bytes().to_vec();
                        p.push(b'/');
                        p.extend_from_slice(name);
                        p
                    });
                    let relpath = match (path.as_deref(), mount_seen.as_deref()) {
                        (Some(p), Some("/")) => Some(p),
                        (Some(p), Some(m)) => p.strip_prefix(m.as_bytes()),
                        _ => None,
                    };
                    let node = Node {
                        name,
                        st: &st,
                        path: path.as_deref(),
                        relpath,
                        parent: Some(dir.ino()),
                        access: user_access(&st, euid, egid, &groups),
                        fstype,
                        mount_root: st.dev() != dir.dev(),
                        vol: None,
                    };
                    let e = pack(&ask, &node, a[4] & FSOPT_PACK_INVAL != 0, true);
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
            self.darwin_sys(cx, Sysno::Lseek, [fd, pos, 0, 0, 0, 0], vcpu, mem);
            if count == 0 {
                return Call::fail(Errno::ERANGE);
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
    use crate::abi::Arch;

    fn stat(mode: u32, size: u64) -> LinuxStat {
        let mut st = vec![0u8; LinuxStat::LEN];
        st[..8].copy_from_slice(&0x801u64.to_le_bytes());
        st[8..16].copy_from_slice(&42u64.to_le_bytes());
        st[16..20].copy_from_slice(&mode.to_le_bytes());
        st[20..24].copy_from_slice(&1u32.to_le_bytes());
        st[48..56].copy_from_slice(&size.to_le_bytes());
        st[56..60].copy_from_slice(&4096u32.to_le_bytes());
        LinuxStat::new(Arch::Aarch64, st)
    }

    fn node<'a>(name: &'a [u8], st: &'a LinuxStat, path: &'a [u8]) -> Node<'a> {
        Node {
            name,
            st,
            path: Some(path),
            relpath: Some(path),
            parent: Some(7),
            access: 4,
            fstype: 0x1a,
            mount_root: false,
            vol: None,
        }
    }

    fn words(b: &[u8]) -> Vec<u32> {
        b.chunks(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    }

    fn ask(common: u32, vol: u32, dir: u32, file: u32, ext: u32) -> Ask {
        let mut list = vec![0u8; 24];
        list[0] = 5;
        for (i, w) in [common, vol, dir, file, ext].into_iter().enumerate() {
            list[4 + i * 4..8 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        Ask::read(&list, FSOPT_CMN_EXTENDED).unwrap()
    }

    #[test]
    fn a_files_attributes_are_packed_as_a_mac_packs_them() {
        // RETURNED_ATTRS | NAME | OBJTYPE | FULLPATH of /private/etc/passwd:
        // 72 bytes on a Mac — the length, what is valid, the name's
        // reference, the type, the path's reference, "passwd" padded to
        // 8 bytes, the path and its NUL.
        let st = stat(0o100_644, 9350);
        let n = node(b"passwd", &st, b"/private/etc/passwd");
        let out = pack(&ask(0x8800_0009, 0, 0, 0, 0), &n, false, false);
        let w = words(&out);
        assert_eq!(out.len(), 72);
        assert_eq!(&w[..9], &[72, 0x8800_0009, 0, 0, 0, 0, 0x14, 7, 1]);
        assert_eq!(&w[9..11], &[0x10, 0x14]);
        assert_eq!(&out[44..52], b"passwd\0\0");
        assert_eq!(&out[52..72], b"/private/etc/passwd\0");
    }

    #[test]
    fn what_isnt_kept_is_left_out_of_a_valid_answer() {
        let st = stat(0o100_644, 0);
        let n = node(b"f", &st, b"/f");
        // Finder info with RETURNED_ATTRS: not returned, its 32 bytes kept
        // at the end (as on a Mac); the owner after it is where a reader
        // that skips it looks.
        let out = pack(&ask(0x8000_c000, 0, 0, 0, 0), &n, false, false);
        let w = words(&out);
        assert_eq!((out.len(), w[1]), (60, 0x8000_8000));
        assert_eq!(w[6], 0, "the owner");
        // Without it: zeros in place.
        let out = pack(&ask(0xc000, 0, 0, 0, 0), &n, false, false);
        assert_eq!(out.len(), 4 + 32 + 4);
        // The mode is the whole of it, the type too (0x81a4 for a file's
        // 0644 on a Mac); the object IDs are the inode's low half.
        let out = pack(&ask(0x0202_0020, 0, 0, 0, 0), &n, false, false);
        assert_eq!(&words(&out)[1..], &[42, 0, 0o100_644, 42, 0]);
    }

    #[test]
    fn a_directorys_and_a_files_own_attributes_follow_the_common_ones() {
        // A directory asked for both: only its own (file attributes are
        // not returned, and take no room).
        let d = stat(0o040_755, 2464);
        let n = node(b"etc", &d, b"/private/etc");
        let out = pack(&ask(0x8000_0009, 0, 0x3d, 0x3, 0), &n, false, false);
        let w = words(&out);
        assert_eq!(&w[1..6], &[0x8000_0009, 0, 0x3d, 0, 0]);
        // name ref, type, link count, mount status, allocated, block
        // size, length.
        assert_eq!(&w[6..9], &[0x28, 4, 2]);
        assert_eq!(&w[9..11], &[1, 0]);
        assert_eq!(&w[13..16], &[4096, 2464, 0]);
        assert_eq!(&out[64..68], b"etc\0");
        // A file asked for a directory's: nothing of them.
        let f = stat(0o100_644, 11);
        let n = node(b"f", &f, b"/f");
        let out = pack(&ask(0x8, 0, 0x7, 0x1, 0), &n, false, false);
        assert_eq!(words(&out), [12, 1, 1]);
        // With FSOPT_PACK_INVAL_ATTRS (an fts entry), zeros in their place.
        let out = pack(&ask(0x8000_0008, 0, 0x1, 0x201, 0), &n, true, true);
        let w = words(&out);
        assert_eq!(out.len() % 8, 0);
        assert_eq!(&w[1..6], &[0x8000_0008, 0, 0, 0x201, 0]);
        assert_eq!(&w[6..11], &[1, 0, 1, 11, 0]);
    }

    #[test]
    fn a_volumes_attributes_keep_xnus_order() {
        let v = Volume {
            bsize: 4096,
            blocks: 100,
            bfree: 40,
            bavail: 30,
            files: 1000,
            ffree: 900,
            dev: 0x0100_0010,
            kind: ("apfs", 0x1a),
            flags: 0x5000,
            on: "/".into(),
            from: "overlay".into(),
        };
        let st = stat(0o040_755, 0);
        let mut n = node(b"nixvm", &st, b"/");
        n.vol = Some(&v);
        // SPACEAVAIL | MINALLOCATION | IOBLOCKSIZE | FSTYPENAME | FSSUBTYPE
        // | OWNER | SPACEUSED | QUOTA_SIZE: the space used comes after the
        // space available, the type's name after the quota.
        let out = pack(&ask(RETURNED, 0x90f0_00b0, 0, 0, 0), &n, false, false);
        let w = words(&out);
        assert_eq!(w[2], 0x10f0_00b0, "ATTR_VOL_INFO isn't returned");
        assert_eq!(&w[6..8], &[30 * 4096, 0]);
        assert_eq!(&w[8..10], &[60 * 4096, 0]);
        assert_eq!(&w[10..13], &[4096, 0, 0x10_0000]);
        assert_eq!(&w[13..15], &[0, 0], "the quota");
        assert_eq!(&w[15..19], &[0x10, 5, 0, 0]);
        assert_eq!(&out[76..81], b"apfs\0");
        // The capabilities, then the attributes there are.
        let out = pack(&ask(RETURNED, 0xc002_0000, 0, 0, 0), &n, false, false);
        let w = words(&out);
        assert_eq!(out.len(), 96);
        assert_eq!((w[6], w[10]), (CAP_FORMAT.0, CAP_FORMAT.1));
        assert_eq!(&w[14..19], &Ask::SUPPORTED);
    }

    #[test]
    fn an_attrlist_is_checked_as_a_mac_checks_it() {
        let read = |common: u32, vol: u32, dir: u32, file: u32, fork: u32, options: u64| {
            let mut list = vec![0u8; 24];
            list[0] = 5;
            for (i, w) in [common, vol, dir, file, fork].into_iter().enumerate() {
                list[4 + i * 4..8 + i * 4].copy_from_slice(&w.to_le_bytes());
            }
            Ask::read(&list, options)
        };
        // The generation count and document ID, the fork count, the
        // extents: not a program's to ask for.
        for (c, d, f) in [(0x8_0000, 0, 0), (0x10_0000, 0, 0), (0, 0x40, 0)] {
            assert_eq!(read(c, 0, d, f, 0, 0), Err(Errno::EINVAL));
        }
        for f in [0x40, 0x80, 0x100, 0x800, 0x4000] {
            assert_eq!(read(0, 0, 0, f, 0, 0), Err(Errno::EINVAL));
        }
        // A volume's attributes go with no file's.
        assert_eq!(read(0, 0x8000_0001, 0, 1, 0, 0), Err(Errno::EINVAL));
        // The fork attributes are ignored, but as the extended common ones.
        assert_eq!(read(8, 0, 0, 0, 1, 0).unwrap().ext, 0);
        assert_eq!(read(8, 0, 0, 0, 4, FSOPT_CMN_EXTENDED).unwrap().ext, 4);
        assert_eq!(read(8, 0, 0, 0, 1, FSOPT_CMN_EXTENDED), Err(Errno::EINVAL));
        // A wrong count isn't an attrlist.
        let mut list = vec![0u8; 24];
        list[0] = 4;
        assert_eq!(Ask::read(&list, 0), Err(Errno::EINVAL));
    }

    #[test]
    fn access_is_the_callers() {
        let mut raw = vec![0u8; LinuxStat::LEN];
        raw[16..20].copy_from_slice(&0o100_640u32.to_le_bytes());
        raw[24..28].copy_from_slice(&501u32.to_le_bytes());
        raw[28..32].copy_from_slice(&20u32.to_le_bytes());
        let st = LinuxStat::new(Arch::Aarch64, raw);
        assert_eq!(user_access(&st, 501, 20, &[]), 6);
        assert_eq!(user_access(&st, 502, 20, &[]), 4);
        assert_eq!(user_access(&st, 502, 7, &[20]), 4);
        assert_eq!(user_access(&st, 502, 7, &[]), 0);
        // Root reads and writes anything, and runs what anyone may.
        assert_eq!(user_access(&st, 0, 0, &[]), 6);
    }
}
