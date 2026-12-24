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
    // and says them to `stat` (tmpfs and what's over it).
    let mut attributes_mask = STATX_ATTR_MOUNT_ROOT;
    if attrs.keeps_flags {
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

/// Where a directory read to its end is left, and the `d_off` of its last
/// entry: past every entry's position.
pub const DIR_END: u64 = 0x7000_0000_0000_0000;

/// [`DIR_END`] for a reader that keeps positions in 32 bits: a 32-bit task,
/// whose `off_t` and `d_off` may be that small (ext4 gives those a 32-bit
/// hash too), and the Darwin personality, whose `/dev` has a position of
/// its own past this one for when its terminals are listed. Two names of a
/// directory may share a position then (one pair in 2^31), which a reader
/// that comes back into the middle of such a pair sees the first of again.
pub const DIR_END_32: u64 = 0x7000_0000;

/// One entry of a directory on its way to `getdents`: its position in the
/// listing (see [`dir_position`]), name, kind and inode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dirent {
    pub at: u64,
    pub name: String,
    pub kind: NodeKind,
    pub ino: u64,
}

/// Where the entry called `name` is in the listing of a directory whose
/// end is `end` ([`DIR_END`] or [`DIR_END_32`]): a number its name alone
/// gives (as ext4's hashed directories have it), so that the
/// place a reader has got to, which is the position of the next entry,
/// names the same entry whatever was removed from or added to the directory
/// meanwhile. Counted as an index into the listing, the place moved when
/// entries before it went: `rm -r`, which unlinks what one `getdents`
/// returned before it asks for more, skipped as many entries as it had
/// removed and left half of any directory of more than a buffer's worth,
/// which it then could not remove ("Directory not empty").
#[must_use]
pub fn dir_position(name: &str, end: u64) -> u64 {
    match name {
        "." => 0,
        ".." => 1,
        _ => {
            // FNV-1a, its bits then mixed: the same on every host and
            // across a snapshot.
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in name.bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            h = (h ^ (h >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
            2 + (h ^ (h >> 33)) % (end - 2)
        }
    }
}

/// The entries a `getdents` of a directory at position `pos`, with room for
/// `cap` bytes, goes on with: `.`, `..` and `entries` (name, kind, inode)
/// from that position on, in the listing's order — more of them than `cap`
/// bytes hold, so the one after the last that fits is there (its position is
/// where the reader is left), and the rest only when they are few. `end`
/// is the directory's end for this reader (see [`dir_position`]).
pub fn dirents_from(
    entries: impl IntoIterator<Item = (String, NodeKind, u64)>,
    pos: u64,
    cap: usize,
    end: u64,
) -> Vec<Dirent> {
    let dots = [".", ".."].map(|n| (n.to_string(), NodeKind::Dir, 1));
    let mut rest: Vec<Dirent> = dots
        .into_iter()
        .chain(entries)
        .map(|(name, kind, ino)| Dirent {
            at: dir_position(&name, end),
            name,
            kind,
            ino,
        })
        .filter(|e| e.at >= pos)
        .collect();
    // (Two names may share a position: then by name.)
    let order = |a: &Dirent, b: &Dirent| a.at.cmp(&b.at).then_with(|| a.name.cmp(&b.name));
    // The smallest record is 24 bytes: no more than this many fit.
    let most = cap / 24 + 2;
    if rest.len() > most {
        rest.select_nth_unstable_by(most - 1, order);
        rest.truncate(most);
    }
    rest.sort_unstable_by(order);
    rest
}

/// Encode as many of `entries` (in the listing's order, see
/// [`dirents_from`]) as fit in `cap` bytes, as `linux_dirent64` records or,
/// `legacy`, as x86-64 `getdents` ones (`struct linux_dirent`: `d_ino(8)
/// d_off(8) d_reclen(2) d_name(len+1)`, padded to 8, with `d_type` in the
/// record's *last* byte — the layout predates `linux_dirent64`, which moved
/// the type before the name). Each entry's `d_off` is the position of the
/// one after it, `end` for the last. Returns the bytes and how many
/// entries they hold: the reader is left at the position of the next.
///
/// Entries that share a position go together or not at all: the reader
/// comes back to a position, not to a name. (Nothing is encoded when the
/// first of them are more than `cap` bytes hold: the buffer is too small.)
pub fn encode_dirents(entries: &[Dirent], cap: usize, legacy: bool, end: u64) -> (Vec<u8>, usize) {
    let mut out = Vec::new();
    let mut starts = Vec::new();
    let mut i = 0;
    while i < entries.len() {
        let Dirent {
            name, kind, ino, ..
        } = &entries[i];
        // d_ino(8) d_off(8) d_reclen(2) d_type(1) name(len+1), padded to 8;
        // legacy: an 18-byte header, the NUL-terminated name, the type byte.
        let reclen = if legacy {
            (18 + name.len() + 2).div_ceil(8) * 8
        } else {
            (19 + name.len() + 1).div_ceil(8) * 8
        };
        if out.len() + reclen > cap {
            break;
        }
        let start = out.len();
        starts.push(start);
        out.resize(start + reclen, 0);
        let next = entries.get(i + 1).map_or(end, |e| e.at);
        out[start..start + 8].copy_from_slice(&ino.to_le_bytes());
        out[start + 8..start + 16].copy_from_slice(&(next as i64).to_le_bytes());
        out[start + 16..start + 18].copy_from_slice(&(reclen as u16).to_le_bytes());
        if legacy {
            out[start + 18..start + 18 + name.len()].copy_from_slice(name.as_bytes());
            out[start + reclen - 1] = d_type(*kind);
        } else {
            out[start + 18] = d_type(*kind);
            out[start + 19..start + 19 + name.len()].copy_from_slice(name.as_bytes());
        }
        i += 1;
    }
    if let Some(cut) = entries.get(i) {
        let first = entries[..i].partition_point(|e| e.at < cut.at);
        if first < i {
            out.truncate(starts[first]);
            i = first;
        }
    }
    (out, i)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listing(names: &[&str], pos: u64, cap: usize, end: u64) -> Vec<Dirent> {
        dirents_from(
            names
                .iter()
                .enumerate()
                .map(|(i, n)| ((*n).to_string(), NodeKind::File, 10 + i as u64)),
            pos,
            cap,
            end,
        )
    }

    /// The names in `bytes` (`linux_dirent64` records) and the last `d_off`.
    fn names(bytes: &[u8]) -> (Vec<String>, u64) {
        let (mut at, mut out, mut off) = (0, Vec::new(), 0);
        while at < bytes.len() {
            let reclen = usize::from(u16::from_le_bytes([bytes[at + 16], bytes[at + 17]]));
            off = u64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap());
            let name = &bytes[at + 19..at + reclen];
            let end = name.iter().position(|&b| b == 0).unwrap();
            out.push(String::from_utf8(name[..end].to_vec()).unwrap());
            at += reclen;
        }
        (out, off)
    }

    #[test]
    fn legacy_dirents_put_the_type_in_the_last_byte() {
        let entries = [Dirent {
            at: dir_position("abc", DIR_END),
            name: "abc".to_string(),
            kind: NodeKind::Dir,
            ino: 7,
        }];
        let (b, n) = encode_dirents(&entries, 4096, true, DIR_END);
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
        let entries = listing(&["file"], 0, 4096, DIR_END);
        assert_eq!(entries.len(), 3);
        assert_eq!((entries[0].name.as_str(), entries[0].at), (".", 0));
        assert_eq!((entries[1].name.as_str(), entries[1].at), ("..", 1));
        let (bytes, n) = encode_dirents(&entries, 4096, false, DIR_END);
        assert_eq!(n, 3);
        // First record: reclen at offset 16, d_type '.' is dir(4) at 18.
        assert_eq!(bytes[18], 4);
        // Each `d_off` is where the next entry is, the last one's the end.
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 1);
        assert_eq!(
            names(&bytes),
            (vec![".".into(), "..".into(), "file".into()], DIR_END)
        );
        // Too-small buffer encodes nothing.
        let (empty, n) = encode_dirents(&entries, 8, false, DIR_END);
        assert_eq!(empty.len(), 0);
        assert_eq!(n, 0);
    }

    /// A reader that removes what each read returned before it reads on (as
    /// `rm -r` does) is given every entry once, and so is one that only
    /// reads while others add and remove names. With positions of either
    /// width.
    #[test]
    fn a_position_in_a_directory_holds_while_entries_before_it_go() {
        for end in [DIR_END, DIR_END_32] {
            let all: Vec<String> = (0..500).map(|i| format!("f{i}")).collect();
            let mut left: Vec<&str> = all.iter().map(String::as_str).collect();
            let (mut pos, mut seen) = (0, Vec::new());
            loop {
                let entries = listing(&left, pos, 512, end);
                let (bytes, n) = encode_dirents(&entries, 512, false, end);
                if n == 0 {
                    assert_eq!(entries, []);
                    break;
                }
                assert!(bytes.len() <= 512);
                let (got, off) = names(&bytes);
                pos = entries.get(n).map_or(end, |e| e.at);
                assert_eq!(off, pos, "the last d_off is where the reader is left");
                // What was returned goes, and so does a name not yet reached.
                left.retain(|n| !got.iter().any(|g| g == n));
                seen.extend(got);
            }
            assert_eq!(pos, end);
            assert_eq!(left, [""; 0], "entries that were never returned");
            seen.sort();
            let mut want: Vec<String> = all.clone();
            want.extend([".".to_string(), "..".to_string()]);
            want.sort();
            assert_eq!(seen, want, "each entry once");
            // Every position is below the end, whatever the name.
            assert!(all.iter().all(|n| (2..end).contains(&dir_position(n, end))));
        }
        // A reader of 32-bit positions is given none that a signed 32-bit
        // `off_t` does not hold, the end included.
        assert!(i32::try_from(DIR_END_32).is_ok() && i64::try_from(DIR_END).is_ok());
    }

    /// Names that share a position are returned by one read, so a reader
    /// that comes back to the position misses neither and repeats neither.
    #[test]
    fn entries_at_one_position_are_not_split_between_reads() {
        let e = |at, name: &str| Dirent {
            at,
            name: name.to_string(),
            kind: NodeKind::File,
            ino: 1,
        };
        let entries = [e(5, "a"), e(9, "b"), e(9, "c"), e(12, "d")];
        let end = DIR_END_32;
        // Room for two records: "b" alone would leave the reader at 9 again.
        let (bytes, n) = encode_dirents(&entries, 48, false, end);
        assert_eq!((n, names(&bytes)), (1, (vec!["a".into()], 9)));
        let (bytes, n) = encode_dirents(&entries[1..], 48, false, end);
        assert_eq!((n, names(&bytes)), (2, (vec!["b".into(), "c".into()], 12)));
        // Too small for the two of them: nothing, rather than "b" for ever.
        assert_eq!(
            encode_dirents(&entries[1..], 24, false, end),
            (Vec::new(), 0)
        );
    }
}
