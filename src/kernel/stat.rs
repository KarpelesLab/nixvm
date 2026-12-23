//! Encoding guest ABI structures: `struct stat` and `linux_dirent64`.
//!
//! `linux_dirent64` and `struct statfs` follow the shared 64-bit definitions,
//! but `struct stat` is genuinely **per-arch**: arm64 uses the asm-generic
//! layout (u32 `st_mode` at offset 16, u32 `st_nlink` at 20, 128 bytes) while
//! x86-64 predates it (u64 `st_nlink` at 16, u32 `st_mode` at 24, 144 bytes).
//! Writing the arm64 layout to an x86-64 guest puts zeros where it reads
//! `st_mode` — every file looks unexecutable ("Permission denied" from a
//! shell's PATH walk), which is how the mismatch was found.

use crate::abi::Arch;
use crate::fs::{Attrs, NodeKind};

const S_IFCHR: u32 = 0o020_000;
const S_IFIFO: u32 = 0o010_000;
const S_IFSOCK: u32 = 0o140_000;

/// Encode a device number from its `major`/`minor` parts using the Linux glibc
/// `makedev` layout (the encoding of `st_rdev`). For the small all-in-range
/// values used by `/dev` nodes this reduces to `major * 256 + minor`.
///
/// Exposed for the kernel's `mknod`/`stat` path to build `st_rdev` values; the
/// `allow` keeps the lib build warning-free until that call site lands.
#[must_use]
#[allow(dead_code)]
pub fn makedev(major: u64, minor: u64) -> u64 {
    ((major & 0xfff) << 8) | (minor & 0xff) | ((minor & !0xff) << 12) | ((major & !0xfff) << 32)
}

/// The guest's `struct stat` for `attrs`, in `arch`'s layout (arm64: 128
/// bytes; x86-64: 144). The tail — `st_size`(48), `st_blksize`(56),
/// `st_blocks`(64) and the three timestamps, each seconds then nanoseconds
/// (72/88/104) — happens to coincide between the two; only the
/// `st_nlink`/`st_mode`/`st_uid`/`st_gid`/`st_rdev` block differs. The 32-bit
/// layouts (`stat64`, the old `stat`) are made from this one
/// (`abi::arch::{arm, i386}`), nanoseconds included.
pub fn encode_stat(attrs: &Attrs, arch: Arch) -> Vec<u8> {
    let len = match arch {
        Arch::Aarch64 => 128,
        Arch::X86_64 => 144,
    };
    let mut b = vec![0u8; len];
    let put64 =
        |b: &mut [u8], off: usize, v: u64| b[off..off + 8].copy_from_slice(&v.to_le_bytes());
    let put32 =
        |b: &mut [u8], off: usize, v: u32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());

    put64(&mut b, 0, st_dev(attrs)); // st_dev
    put64(&mut b, 8, attrs.inode); // st_ino
    match arch {
        Arch::Aarch64 => {
            put32(&mut b, 16, attrs.mode); // st_mode (type + perms)
            put32(&mut b, 20, attrs.nlink); // st_nlink
            put32(&mut b, 24, attrs.uid);
            put32(&mut b, 28, attrs.gid);
            put64(&mut b, 32, attrs.rdev); // st_rdev
            // 40: __pad1
        }
        Arch::X86_64 => {
            put64(&mut b, 16, u64::from(attrs.nlink)); // st_nlink (u64 here)
            put32(&mut b, 24, attrs.mode); // st_mode
            put32(&mut b, 28, attrs.uid);
            put32(&mut b, 32, attrs.gid);
            // 36: __pad0
            put64(&mut b, 40, attrs.rdev); // st_rdev
        }
    }
    put64(&mut b, 48, attrs.size); // st_size
    put32(&mut b, 56, 4096); // st_blksize
    // st_blocks (512-byte units): what the backend holds, or the size in whole
    // 4 KiB pages (= 8 × 512-byte blocks) — what `du`/`ls -s` see.
    put64(&mut b, 64, attrs.st_blocks());
    for (off, t) in [(72, attrs.atime), (88, attrs.mtime), (104, attrs.ctime)] {
        put64(&mut b, off, t.sec as u64); // st_atime, st_mtime, st_ctime
        put64(&mut b, off + 8, u64::from(t.nsec)); // st_*time_nsec
    }
    b
}

/// `statx`'s `STATX_BASIC_STATS`: type|mode|nlink|uid|gid|atime|mtime|ctime|
/// ino|size|blocks, which every filesystem here fills.
pub const STATX_BASIC_STATS: u32 = 0x7ff;
/// `STATX_BTIME`: the birth time.
pub const STATX_BTIME: u32 = 0x800;
/// `STATX_ATTR_MOUNT_ROOT`: the node is the root of a mount.
pub const STATX_ATTR_MOUNT_ROOT: u64 = 0x2000;

/// The 256-byte `struct statx` for `attrs` — the modern arch-neutral stat
/// (glibc's `fstatat`/`stat` go through this on recent systems), answering a
/// request for `request` (`statx`'s mask argument).
///
/// As Linux fills it: the basic stats whatever was asked (`generic_fillattr`);
/// the birth time only when asked for and only where the filesystem has one
/// (`STATX_BTIME` is then in `stx_mask`, as tmpfs and ext4 set it); the
/// attributes a filesystem with inode flags supports in `stx_attributes_mask`
/// with the ones set in `stx_attributes`, plus `STATX_ATTR_MOUNT_ROOT`
/// (always supported) when `mount_root`.
pub fn encode_statx(attrs: &Attrs, request: u32, mount_root: bool) -> [u8; 256] {
    use crate::fs::flags;
    let mut b = [0u8; 256];
    let put16 = |b: &mut [u8; 256], o: usize, v: u16| b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    let put32 = |b: &mut [u8; 256], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    let put64 = |b: &mut [u8; 256], o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
    // One `struct statx_timestamp { s64 tv_sec; u32 tv_nsec; s32 pad }`.
    let put_ts = |b: &mut [u8; 256], o: usize, t: crate::fs::Time| {
        b[o..o + 8].copy_from_slice(&t.sec.to_le_bytes());
        b[o + 8..o + 12].copy_from_slice(&t.nsec.to_le_bytes());
    };

    let btime = attrs.btime.filter(|_| request & STATX_BTIME != 0);
    let mask = STATX_BASIC_STATS | if btime.is_some() { STATX_BTIME } else { 0 };
    put32(&mut b, 0, mask); // stx_mask
    put32(&mut b, 4, 4096); // stx_blksize
    let mut attributes = flags::statx_attributes(attrs.flags);
    // What the filesystem could say: the three flags, where it keeps flags
    // (tmpfs and what's over it; a birth time tells those apart here).
    let mut attributes_mask = STATX_ATTR_MOUNT_ROOT;
    if attrs.btime.is_some() || attributes != 0 {
        attributes_mask |= flags::statx_attributes(u32::MAX);
    }
    if mount_root {
        attributes |= STATX_ATTR_MOUNT_ROOT;
    }
    put64(&mut b, 8, attributes); // stx_attributes
    put32(&mut b, 16, attrs.nlink); // stx_nlink
    put32(&mut b, 20, attrs.uid); // stx_uid
    put32(&mut b, 24, attrs.gid); // stx_gid
    put16(&mut b, 28, attrs.mode as u16); // stx_mode (type + perms)
    put64(&mut b, 32, attrs.inode); // stx_ino
    put64(&mut b, 40, attrs.size); // stx_size
    put64(&mut b, 48, attrs.st_blocks()); // stx_blocks
    put64(&mut b, 56, attributes_mask); // stx_attributes_mask
    put_ts(&mut b, 64, attrs.atime); // stx_atime
    if let Some(t) = btime {
        put_ts(&mut b, 80, t); // stx_btime
    }
    put_ts(&mut b, 96, attrs.ctime); // stx_ctime
    put_ts(&mut b, 112, attrs.mtime); // stx_mtime
    // stx_rdev_major/minor @128/132, stx_dev_major/minor @136/140.
    let rdev = attrs.rdev;
    put32(&mut b, 128, ((rdev >> 8) & 0xfff) as u32); // major
    put32(&mut b, 132, (rdev & 0xff | ((rdev >> 12) & !0xff)) as u32); // minor
    let dev = st_dev(attrs);
    put32(&mut b, 136, crate::fs::blockdev::major(dev)); // stx_dev_major
    put32(&mut b, 140, crate::fs::blockdev::minor(dev)); // stx_dev_minor
    b
}

/// The device `attrs`' node is on: the one the mount table found it on, or,
/// for one that isn't on a filesystem (a pipe, a socket), `0:1`.
fn st_dev(attrs: &Attrs) -> u64 {
    if attrs.dev == 0 { 1 } else { attrs.dev }
}

/// The `f_type` `statfs` reports for a filesystem of type `fs_type` (as
/// `/proc/self/mountinfo` names it). Programs tell filesystems apart by it:
/// systemd, runc and Docker find cgroup v2 that way. Anything else in memory is
/// tmpfs.
pub fn fs_magic(fs_type: &str) -> u64 {
    match fs_type {
        "proc" => 0x9fa0,
        "nsfs" => 0x6e73_6673,
        "sysfs" => 0x6265_6572,
        "cgroup2" => 0x6367_7270,
        "overlay" => 0x794c_7630,
        "squashfs" => 0x7371_7368,
        "ext4" => 0xef53,
        _ => 0x0102_1994, // TMPFS_MAGIC
    }
}

/// The 120-byte `struct statfs` (arm64 / x86-64 layout) of a filesystem with
/// magic number `magic`. Reports a large, mostly-empty filesystem with 4 KiB
/// blocks.
pub fn encode_statfs(magic: u64) -> [u8; 120] {
    let mut b = [0u8; 120];
    let put64 =
        |b: &mut [u8; 120], off: usize, v: u64| b[off..off + 8].copy_from_slice(&v.to_le_bytes());

    put64(&mut b, 0, magic); // f_type
    put64(&mut b, 8, 4096); // f_bsize
    put64(&mut b, 16, 1 << 20); // f_blocks
    put64(&mut b, 24, 1 << 19); // f_bfree
    put64(&mut b, 32, 1 << 19); // f_bavail
    put64(&mut b, 40, 1 << 16); // f_files
    put64(&mut b, 48, 1 << 15); // f_ffree
    // 56: f_fsid[2] left zero
    put64(&mut b, 64, 255); // f_namelen
    put64(&mut b, 72, 4096); // f_frsize
    // 80: f_flags, 88..120: f_spare[4] left zero
    b
}

/// Attributes for a stdio character device (fd 0/1/2 under `fstat`).
pub fn char_device_attrs() -> Attrs {
    Attrs {
        kind: NodeKind::CharDevice,
        size: 0,
        mode: S_IFCHR | 0o620,
        uid: 0,
        gid: 0,
        inode: 0,
        nlink: 1,
        rdev: 0,
        dev: 0,
        blocks: None,
        ..Attrs::synthetic()
    }
}

/// Attributes for a pipe end (`fstat` on a pipe fd).
pub fn fifo_attrs() -> Attrs {
    Attrs {
        kind: NodeKind::Fifo,
        size: 0,
        mode: S_IFIFO | 0o600,
        uid: 0,
        gid: 0,
        inode: 0,
        nlink: 1,
        rdev: 0,
        dev: 0,
        blocks: None,
        ..Attrs::synthetic()
    }
}

/// Attributes for a socket endpoint (`fstat` on a socket fd).
pub fn socket_attrs() -> Attrs {
    Attrs {
        kind: NodeKind::Socket,
        size: 0,
        mode: S_IFSOCK | 0o777,
        uid: 0,
        gid: 0,
        inode: 0,
        nlink: 1,
        rdev: 0,
        dev: 0,
        blocks: None,
        ..Attrs::synthetic()
    }
}

/// `DT_*` value for a node kind.
fn d_type(kind: NodeKind) -> u8 {
    match kind {
        NodeKind::Fifo => 1,
        NodeKind::CharDevice => 2,
        NodeKind::Dir => 4,
        NodeKind::BlockDevice => 6,
        NodeKind::File => 8,
        NodeKind::Symlink => 10,
        NodeKind::Socket => 12,
    }
}

/// Encode `linux_dirent64` records for `entries[pos..]` into at most `cap`
/// bytes. Returns the encoded bytes and the index of the first unencoded entry.
pub fn encode_dirents(
    entries: &[(String, NodeKind, u64)],
    pos: usize,
    cap: usize,
) -> (Vec<u8>, usize) {
    let mut out = Vec::new();
    let mut i = pos;
    while i < entries.len() {
        let (name, kind, ino) = &entries[i];
        // d_ino(8) d_off(8) d_reclen(2) d_type(1) name(len+1), padded to 8.
        let reclen = (19 + name.len() + 1).div_ceil(8) * 8;
        if out.len() + reclen > cap {
            break;
        }
        let start = out.len();
        out.resize(start + reclen, 0);
        out[start..start + 8].copy_from_slice(&ino.to_le_bytes());
        out[start + 8..start + 16].copy_from_slice(&((i + 1) as i64).to_le_bytes());
        out[start + 16..start + 18].copy_from_slice(&(reclen as u16).to_le_bytes());
        out[start + 18] = d_type(*kind);
        out[start + 19..start + 19 + name.len()].copy_from_slice(name.as_bytes());
        i += 1;
    }
    (out, i)
}

/// Encode x86-64 legacy `getdents` records (`struct linux_dirent`) for
/// `entries[pos..]` into at most `cap` bytes — `d_ino(8) d_off(8) d_reclen(2)
/// d_name(len+1)`, padded to 8, with `d_type` in the record's *last* byte (the
/// layout predates `linux_dirent64`, which moved the type before the name).
/// Returns the encoded bytes and the index of the first unencoded entry.
pub fn encode_dirents_legacy(
    entries: &[(String, NodeKind, u64)],
    pos: usize,
    cap: usize,
) -> (Vec<u8>, usize) {
    let mut out = Vec::new();
    let mut i = pos;
    while i < entries.len() {
        let (name, kind, ino) = &entries[i];
        // 18-byte header, the NUL-terminated name, and one trailing type byte.
        let reclen = (18 + name.len() + 2).div_ceil(8) * 8;
        if out.len() + reclen > cap {
            break;
        }
        let start = out.len();
        out.resize(start + reclen, 0);
        out[start..start + 8].copy_from_slice(&ino.to_le_bytes());
        out[start + 8..start + 16].copy_from_slice(&((i + 1) as i64).to_le_bytes());
        out[start + 16..start + 18].copy_from_slice(&(reclen as u16).to_le_bytes());
        out[start + 18..start + 18 + name.len()].copy_from_slice(name.as_bytes());
        out[start + reclen - 1] = d_type(*kind);
        i += 1;
    }
    (out, i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_dirents_put_the_type_in_the_last_byte() {
        let entries = vec![("abc".to_string(), NodeKind::Dir, 7)];
        let (b, n) = encode_dirents_legacy(&entries, 0, 4096);
        assert_eq!(n, 1);
        assert_eq!(b.len(), 24); // 18 + "abc\0" + type, rounded to 8
        assert_eq!(u16::from_le_bytes([b[16], b[17]]), 24);
        assert_eq!(&b[18..22], b"abc\0");
        assert_eq!(b[23], 4); // DT_DIR
    }

    #[test]
    fn stat_size_and_mode() {
        let attrs = Attrs {
            kind: NodeKind::File,
            size: 1234,
            mode: 0o100_644,
            uid: 0,
            gid: 0,
            inode: 42,
            nlink: 1,
            rdev: 0,
            dev: 0,
            blocks: None,
            ..Attrs::synthetic()
        };
        let b = encode_stat(&attrs, Arch::Aarch64);
        assert_eq!(u64::from_le_bytes(b[8..16].try_into().unwrap()), 42); // st_ino
        assert_eq!(u32::from_le_bytes(b[16..20].try_into().unwrap()), 0o100_644);
        assert_eq!(u64::from_le_bytes(b[48..56].try_into().unwrap()), 1234); // st_size
    }

    #[test]
    fn stat_encodes_rdev() {
        let attrs = Attrs {
            kind: NodeKind::CharDevice,
            size: 0,
            mode: S_IFCHR | 0o666,
            uid: 0,
            gid: 0,
            inode: 7,
            nlink: 1,
            rdev: makedev(1, 3), // /dev/null
            dev: 0,
            blocks: None,
            ..Attrs::synthetic()
        };
        let b = encode_stat(&attrs, Arch::Aarch64);
        // st_rdev sits at offset 32 and must round-trip the attrs value.
        assert_eq!(
            u64::from_le_bytes(b[32..40].try_into().unwrap()),
            attrs.rdev
        );
        assert_eq!(attrs.rdev, makedev(1, 3));
    }

    #[test]
    fn stat_x86_64_layout_places_mode_at_24() {
        let attrs = Attrs {
            kind: NodeKind::File,
            size: 1234,
            mode: 0o100_755,
            uid: 3,
            gid: 4,
            inode: 42,
            nlink: 2,
            rdev: 0,
            dev: 0,
            blocks: None,
            ..Attrs::synthetic()
        };
        let b = encode_stat(&attrs, Arch::X86_64);
        assert_eq!(b.len(), 144, "x86-64 struct stat is 144 bytes");
        assert_eq!(u64::from_le_bytes(b[16..24].try_into().unwrap()), 2); // st_nlink (u64)
        assert_eq!(u32::from_le_bytes(b[24..28].try_into().unwrap()), 0o100_755); // st_mode
        assert_eq!(u32::from_le_bytes(b[28..32].try_into().unwrap()), 3); // st_uid
        assert_eq!(u32::from_le_bytes(b[32..36].try_into().unwrap()), 4); // st_gid
        assert_eq!(u64::from_le_bytes(b[48..56].try_into().unwrap()), 1234); // st_size
    }

    #[test]
    fn makedev_small_values_are_major_times_256_plus_minor() {
        assert_eq!(makedev(1, 3), 256 + 3);
        assert_eq!(makedev(5, 0), 5 * 256);
        assert_eq!(makedev(1, 9), 256 + 9);
    }

    #[test]
    fn dirents_paginate() {
        let entries = vec![
            (".".to_string(), NodeKind::Dir, 1),
            ("file".to_string(), NodeKind::File, 2),
        ];
        let (bytes, next) = encode_dirents(&entries, 0, 4096);
        assert_eq!(next, 2);
        // First record: reclen at offset 16, d_type '.' is dir(4) at 18.
        assert_eq!(bytes[18], 4);
        // Too-small buffer encodes nothing.
        let (empty, n) = encode_dirents(&entries, 0, 8);
        assert_eq!(empty.len(), 0);
        assert_eq!(n, 0);
    }
}
