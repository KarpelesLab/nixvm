//! Setting a file's attributes: `utimes`/`futimes`, the `setattrlist`
//! family (which libSystem's `utimensat`, `futimens`, `lutimes` and
//! `lchflags` are made of — so `touch`, `cp -p`, `tar`), and
//! `chflags`/`fchflags`.
//!
//! `setattrlist`'s buffer is the attributes the `attrlist` names, in bit
//! order, with no length in front. The ones nixvm's files have are set:
//! the modification and access times, the owner, the group, the mode and
//! the flags. The others a Mac's filesystem keeps (a backup time, Finder
//! info, an ACL) fail with `ENOTSUP` and are counted as unsupported:
//! nothing here would remember them.
//!
//! A file's creation time is when the VFS made it (see `docs/darwin.md`):
//! it is read, and setting another is refused the same way.

use super::files::{CWD, NOFOLLOW, SCRATCH_AUX};
use super::{Call, Kernel, Post, ServiceCtx, is_err};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::darwin::abi;
use crate::fs::flags as inode_flags;
use crate::vcpu::{GuestMemory, Vcpu};

/// `ATTR_BIT_MAP_COUNT`.
const BITMAP_COUNT: u16 = 5;
/// `ATTR_CMN_*` a program may set (XNU's `ATTR_CMN_SETMASK`).
const SETTABLE: u32 = 0x51c7_ff00;
const CMN_MODTIME: u32 = 0x400;
const CMN_ACCTIME: u32 = 0x1000;
const CMN_OWNERID: u32 = 0x8000;
const CMN_GRPID: u32 = 0x1_0000;
const CMN_ACCESSMASK: u32 = 0x2_0000;
const CMN_FLAGS: u32 = 0x4_0000;
/// `FSOPT_NOFOLLOW`.
const FSOPT_NOFOLLOW: u64 = 0x1;
/// Linux's `UTIME_OMIT`.
const UTIME_OMIT: u64 = 0x3fff_fffe;

/// `KAUTH_UID_NONE`, `KAUTH_GID_NONE`: no owner given.
const KAUTH_ID_NONE: u32 = u32::MAX - 100;
/// Where a `struct kauth_filesec`'s ACL entry count is, and the count
/// that says it has no ACL (`KAUTH_FILESEC_NOACL`).
const FILESEC_ACL_COUNT: u64 = 36;
const FILESEC_NOACL: u32 = u32::MAX;

/// What a call sets the attributes of.
#[derive(Clone, Copy, Debug)]
pub(super) enum Target {
    /// `(dirfd, path)` — `dirfd` Linux's — and whether a symlink is itself
    /// the target.
    Path {
        dirfd: u64,
        path: u64,
        nofollow: bool,
    },
    /// An open descriptor.
    Fd(u64),
}

/// The size in a `setattrlist` buffer of settable common attribute `bit`.
const fn set_size(bit: u32) -> usize {
    match bit {
        // SCRIPT, OWNERID, GRPID, ACCESSMASK, FLAGS, DATA_PROTECT_FLAGS.
        0x100 | 0x8000 | 0x1_0000 | 0x2_0000 | 0x4_0000 | 0x4000_0000 => 4,
        // CRTIME, MODTIME, CHGTIME, ACCTIME, BKUPTIME, ADDEDTIME: timespecs;
        // UUID, GRPUUID: guid_t.
        0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x1000_0000 | 0x80_0000 | 0x100_0000 => 16,
        // FNDRINFO.
        0x4000 => 32,
        // EXTENDED_SECURITY: an attrreference_t.
        0x40_0000 => 8,
        _ => 0,
    }
}

/// What a `setattrlist` buffer asks for, of what nixvm sets.
#[derive(Debug, Default, PartialEq, Eq)]
struct Sets {
    mtime: Option<(u64, u64)>,
    atime: Option<(u64, u64)>,
    uid: Option<u32>,
    gid: Option<u32>,
    mode: Option<u32>,
    flags: Option<u32>,
}

/// Read `buf` as the common attributes `common` names: `Err` is the bit
/// nixvm can't set (`Ok(None)`: the buffer is too short).
fn parse(common: u32, buf: &[u8]) -> Result<Option<Sets>, u32> {
    let mut sets = Sets::default();
    let mut at = 0usize;
    for b in 0..32 {
        let bit = 1u32 << b;
        if common & bit == 0 {
            continue;
        }
        let size = set_size(bit);
        let Some(v) = buf.get(at..at + size) else {
            return Ok(None);
        };
        at += size;
        let word = || u32::from_le_bytes(v[..4].try_into().unwrap());
        let time = || {
            (
                u64::from_le_bytes(v[..8].try_into().unwrap()),
                u64::from_le_bytes(v[8..16].try_into().unwrap()),
            )
        };
        match bit {
            CMN_MODTIME => sets.mtime = Some(time()),
            CMN_ACCTIME => sets.atime = Some(time()),
            CMN_OWNERID => sets.uid = Some(word()),
            CMN_GRPID => sets.gid = Some(word()),
            CMN_ACCESSMASK => sets.mode = Some(word() & 0o7777),
            CMN_FLAGS => sets.flags = Some(word()),
            other => return Err(other),
        }
    }
    Ok(Some(sets))
}

impl Kernel {
    /// Linux's `utimensat` on `target` with the two timespecs at `times`
    /// (0: now).
    fn darwin_utimens(target: Target, times: u64) -> Call {
        let args = match target {
            Target::Path {
                dirfd,
                path,
                nofollow,
            } => [
                dirfd,
                path,
                times,
                if nofollow { NOFOLLOW } else { 0 },
                0,
                0,
            ],
            Target::Fd(fd) => [fd, 0, times, 0, 0, 0],
        };
        Call::linux(Sysno::Utimensat, args, Post::Zero)
    }

    /// `utimes(path, struct timeval[2])` and `futimes(fd, …)`: Darwin's
    /// timevals (seconds, then 32 bits of microseconds) as the timespecs
    /// `utimensat` takes; none is now.
    pub(super) fn darwin_utimes(
        &self,
        cx: &mut ServiceCtx,
        target: Target,
        tv: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        if tv == 0 {
            return Self::darwin_utimens(target, 0);
        }
        let Ok(raw) = mem.read_vec(tv, 32) else {
            return Call::fail(Errno::EFAULT);
        };
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let mut ts = [0u8; 32];
        for i in 0..2 {
            let usec = i32::from_le_bytes(raw[i * 16 + 8..i * 16 + 12].try_into().unwrap());
            if !(0..1_000_000).contains(&usec) {
                return Call::fail(Errno::EINVAL);
            }
            ts[i * 16..i * 16 + 8].copy_from_slice(&raw[i * 16..i * 16 + 8]);
            ts[i * 16 + 8..i * 16 + 16].copy_from_slice(&(i64::from(usec) * 1000).to_le_bytes());
        }
        if mem.write(s + SCRATCH_AUX, &ts).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Self::darwin_utimens(target, s + SCRATCH_AUX)
    }

    /// `setattrlist(path, attrlist *, buf, size, options)`,
    /// `fsetattrlist(fd, …)` and `setattrlistat(dirfd, path, …)`, as
    /// `target`: `a` is the call's arguments from the `attrlist` on.
    pub(super) fn darwin_setattrlist(
        &self,
        cx: &mut ServiceCtx,
        target: Target,
        a: [u64; 4],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Ok(list) = mem.read_vec(a[0], 24) else {
            return Call::fail(Errno::EFAULT);
        };
        let word = |o: usize| u32::from_le_bytes(list[o..o + 4].try_into().unwrap());
        let common = word(4);
        if u16::from_le_bytes([list[0], list[1]]) != BITMAP_COUNT || common & !SETTABLE != 0 {
            return Call::fail(Errno::EINVAL);
        }
        // A volume's name, a device's type: not kept here.
        for (group, bits) in [(1u64, word(8)), (2, word(12)), (3, word(16)), (4, word(20))] {
            if bits != 0 {
                self.note_unsupported("Darwin setattrlist attribute group", group);
                return Call::fail(Errno::EOPNOTSUPP);
            }
        }
        let size = (a[2] as usize).min(0x1000);
        let Ok(buf) = mem.read_vec(a[1], size) else {
            return Call::fail(Errno::EFAULT);
        };
        let sets = match parse(common, &buf) {
            Ok(Some(s)) => s,
            Ok(None) => return Call::fail(Errno::EINVAL),
            Err(bit) => {
                self.note_unsupported("Darwin setattrlist attribute", u64::from(bit));
                return Call::fail(Errno::EOPNOTSUPP);
            }
        };
        let target = match target {
            Target::Path { dirfd, path, .. } => Target::Path {
                dirfd,
                path,
                nofollow: a[3] & FSOPT_NOFOLLOW != 0,
            },
            fd @ Target::Fd(_) => fd,
        };
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let times = (sets.mtime.is_some() || sets.atime.is_some()).then(|| {
            let mut ts = [0u8; 32];
            for (i, t) in [sets.atime, sets.mtime].into_iter().enumerate() {
                let (sec, nsec) = t.unwrap_or((0, UTIME_OMIT));
                ts[i * 16..i * 16 + 8].copy_from_slice(&sec.to_le_bytes());
                ts[i * 16 + 8..i * 16 + 16].copy_from_slice(&nsec.to_le_bytes());
            }
            ts
        });
        let only_times =
            sets.uid.is_none() && sets.gid.is_none() && sets.mode.is_none() && sets.flags.is_none();
        if only_times {
            // touch, utimensat: one Linux call, run as the task's own.
            let Some(ts) = times else {
                return Call::done(0, Post::Bsd);
            };
            if mem.write(s + SCRATCH_AUX, &ts).is_err() {
                return Call::fail(Errno::EFAULT);
            }
            return Self::darwin_utimens(target, s + SCRATCH_AUX);
        }
        // Several: each the Linux call it is, the first failure the
        // call's.
        let mut calls = Vec::new();
        if sets.uid.is_some() || sets.gid.is_some() {
            let (u, g) = (
                sets.uid.map_or(u64::MAX, u64::from),
                sets.gid.map_or(u64::MAX, u64::from),
            );
            calls.push(match target {
                Target::Path {
                    dirfd,
                    path,
                    nofollow,
                } => (
                    Sysno::Fchownat,
                    [dirfd, path, u, g, if nofollow { NOFOLLOW } else { 0 }, 0],
                ),
                Target::Fd(fd) => (Sysno::Fchown, [fd, u, g, 0, 0, 0]),
            });
        }
        if let Some(mode) = sets.mode {
            calls.push(match target {
                Target::Path { nofollow: true, .. } => {
                    // A symlink's own mode: Linux has none to set.
                    self.note_unsupported(
                        "Darwin setattrlist attribute",
                        u64::from(CMN_ACCESSMASK),
                    );
                    return Call::fail(Errno::EOPNOTSUPP);
                }
                Target::Path { dirfd, path, .. } => {
                    (Sysno::Fchmodat, [dirfd, path, u64::from(mode), 0, 0, 0])
                }
                Target::Fd(fd) => (Sysno::Fchmod, [fd, u64::from(mode), 0, 0, 0, 0]),
            });
        }
        if let Some(ts) = times {
            if mem.write(s + SCRATCH_AUX, &ts).is_err() {
                return Call::fail(Errno::EFAULT);
            }
            let call = Self::darwin_utimens(target, s + SCRATCH_AUX);
            calls.push((Sysno::Utimensat, call.linux.expect("a Linux call").1));
        }
        for (sys, _) in &calls {
            if let Some(denied) = self.darwin_denied(cx, *sys, mem) {
                return denied;
            }
        }
        if let Some(flags) = sets.flags {
            let r = self.darwin_set_flags(cx, target, flags, vcpu, mem);
            if is_err(r) {
                return Call::done(r, Post::Bsd);
            }
        }
        for (sys, args) in calls {
            let r = self.darwin_sys(cx, sys, args, vcpu, mem);
            if is_err(r) {
                return Call::done(r, Post::Bsd);
            }
        }
        Call::done(0, Post::Bsd)
    }

    /// `chmod_extended(path, uid, gid, mode, xsecurity)` and
    /// `fchmod_extended(fd, …)` — what `chmodx_np`, `copyfile` and `cp -p`
    /// set an owner, a mode and an ACL with at once. `uid`/`gid` of
    /// `KAUTH_UID_NONE` and a `mode` of -1 are left alone. There are no
    /// ACLs: removing one (`xsecurity` null), leaving it (-1) and a file
    /// security with none in it are all the same; a real one is `ENOTSUP`.
    pub(super) fn darwin_chmod_extended(
        &self,
        cx: &mut ServiceCtx,
        target: Target,
        a: [u64; 4],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let [uid, gid, mode, xsecurity] = a;
        let (uid, gid, mode) = (uid as u32, gid as u32, mode as u32);
        if xsecurity != 0 && xsecurity != u64::MAX {
            // struct kauth_filesec: a magic, two GUIDs, then the ACL's
            // entry count — KAUTH_FILESEC_NOACL for none.
            let Ok(entries) = mem.read_u32(xsecurity + FILESEC_ACL_COUNT) else {
                return Call::fail(Errno::EFAULT);
            };
            if entries != FILESEC_NOACL {
                self.note_unsupported("Darwin ACL", u64::from(entries));
                return Call::fail(Errno::EOPNOTSUPP);
            }
        }
        let mut calls = Vec::new();
        if uid != KAUTH_ID_NONE || gid != KAUTH_ID_NONE {
            let id = |v: u32| {
                if v == KAUTH_ID_NONE {
                    u64::MAX
                } else {
                    u64::from(v)
                }
            };
            calls.push(match target {
                Target::Path { dirfd, path, .. } => {
                    (Sysno::Fchownat, [dirfd, path, id(uid), id(gid), 0, 0])
                }
                Target::Fd(fd) => (Sysno::Fchown, [fd, id(uid), id(gid), 0, 0, 0]),
            });
        }
        if mode != u32::MAX {
            let mode = u64::from(mode & 0o7777);
            calls.push(match target {
                Target::Path { dirfd, path, .. } => (Sysno::Fchmodat, [dirfd, path, mode, 0, 0, 0]),
                Target::Fd(fd) => (Sysno::Fchmod, [fd, mode, 0, 0, 0, 0]),
            });
        }
        // One Linux call is the task's own; two are made for it, the
        // policy asked first.
        if let [(sys, args)] = calls[..] {
            return Call::linux(sys, args, Post::Zero);
        }
        for (sys, _) in &calls {
            if let Some(denied) = self.darwin_denied(cx, *sys, mem) {
                return denied;
            }
        }
        for (sys, args) in calls {
            let r = self.darwin_sys(cx, sys, args, vcpu, mem);
            if is_err(r) {
                return Call::done(r, Post::Bsd);
            }
        }
        Call::done(0, Post::Bsd)
    }

    /// `chflags(path, flags)` and `fchflags(fd, flags)`.
    pub(super) fn darwin_chflags(
        &self,
        cx: &mut ServiceCtx,
        target: Target,
        flags: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let r = self.darwin_set_flags(cx, target, flags as u32, vcpu, mem);
        Call::done(r, Post::Bsd)
    }

    /// Set `target`'s BSD flags (`st_flags`): 0, or the error.
    ///
    /// The flags Linux has too are the file's inode flags, which is what
    /// enforces them, for Linux tasks as well: `UF_IMMUTABLE` and
    /// `SF_IMMUTABLE` make it immutable, `UF_APPEND` and `SF_APPEND`
    /// append-only, `UF_NODUMP` is no-dump. The others (hidden, archived,
    /// …) are kept with the file and read back. Who may is XNU's rule,
    /// not Linux's: the file's owner or root, and root alone for the
    /// system's (`SF_*`). A filesystem that keeps no flags (a host
    /// directory for any but the ones its host lets nixvm's user set, an
    /// image) answers `ENOTSUP`, counted as unsupported; setting what is
    /// already so succeeds anywhere.
    fn darwin_set_flags(
        &self,
        cx: &mut ServiceCtx,
        target: Target,
        flags: u32,
        _vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        /// The system's flags (`SF_SETTABLE`).
        const SF_ALL: u32 = 0xffff_0000;
        let (dirfd, path, how) = match target {
            Target::Path {
                dirfd,
                path,
                nofollow,
            } => (dirfd, path, if nofollow { NOFOLLOW } else { 0 }),
            Target::Fd(fd) => (fd, 0, 0),
        };
        let (attrs, abs) = match self.darwin_node(cx, dirfd, path, how, mem) {
            Ok(found) => found,
            Err(e) => return e,
        };
        // The owner's to set, or root's.
        let euid = cx.cur.creds.euid;
        if euid != 0 && euid != attrs.uid {
            return -i64::from(Errno::EPERM.0);
        }
        let old = inode_flags::to_bsd(attrs.flags, attrs.bsd_flags);
        if euid != 0 && (old ^ flags) & SF_ALL != 0 {
            return -i64::from(Errno::EPERM.0);
        }
        if old == flags {
            return 0;
        }
        let inode = (attrs.flags
            & !(inode_flags::IMMUTABLE | inode_flags::APPEND | inode_flags::NODUMP))
            | inode_flags::from_bsd(flags);
        let set = match abs {
            Some(abs) => self.vfs_for(cx).set_flags(&abs, inode, Some(flags)),
            None => Err(std::io::Error::from_raw_os_error(25)),
        };
        match set {
            Ok(()) => 0,
            // No flags there (ENOTTY), or not that one (EOPNOTSUPP).
            Err(e) if matches!(e.raw_os_error(), Some(25 | 95)) => {
                self.note_unsupported("Darwin file flags", u64::from(flags));
                -i64::from(Errno::EOPNOTSUPP.0)
            }
            Err(e) => crate::kernel::io_errno(&e),
        }
    }

    /// The target of a path call: `(dirfd, path)` with Darwin's `dirfd`.
    pub(super) fn darwin_path_target(dirfd: u64, path: u64) -> Target {
        Target::Path {
            dirfd: abi::dirfd(dirfd),
            path,
            nofollow: false,
        }
    }

    /// The target of a call on the working directory's `path`.
    pub(super) fn darwin_cwd_target(path: u64) -> Target {
        Target::Path {
            dirfd: CWD,
            path,
            nofollow: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_setattrlist_buffer_is_read_in_bit_order() {
        // utimensat's: MODTIME then ACCTIME, a timespec each.
        let mut buf = Vec::new();
        for v in [100u64, 5, 200, 6] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let sets = parse(CMN_MODTIME | CMN_ACCTIME, &buf).unwrap().unwrap();
        assert_eq!(sets.mtime, Some((100, 5)));
        assert_eq!(sets.atime, Some((200, 6)));
        // Owner, mode and flags: a word each, the mode's type bits dropped.
        let mut buf = Vec::new();
        for v in [501u32, 0o100_640, 0x8000] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let sets = parse(CMN_OWNERID | CMN_ACCESSMASK | CMN_FLAGS, &buf)
            .unwrap()
            .unwrap();
        assert_eq!(
            (sets.uid, sets.gid, sets.mode, sets.flags),
            (Some(501), None, Some(0o640), Some(0x8000))
        );
        // Too short a buffer; a creation time, which nothing here keeps.
        assert_eq!(parse(CMN_MODTIME, &[0; 8]), Ok(None));
        assert_eq!(parse(0x200 | CMN_MODTIME, &[0; 32]), Err(0x200));
    }
}
