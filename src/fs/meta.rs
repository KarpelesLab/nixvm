//! File metadata beyond size and mode: timestamps to the nanosecond, and the
//! inode flags `chattr` sets.
//!
//! # Timestamps
//!
//! Every node has an access, a modification and a status-change time
//! ([`Time`]), and, on a filesystem that records it, a birth time. A
//! filesystem nixvm keeps itself (tmpfs, an overlay's upper) stamps them from
//! the host's wall clock with one read of it per change ([`Time::now`], no
//! system call where the host has a vDSO): the clock is the one the guest's
//! `CLOCK_REALTIME` reads, so a file is never older than a `clock_gettime`
//! taken before it was written. Linux stamps from a coarser clock (the last
//! tick's) and only reads the fine one when a timestamp that was looked at
//! would not otherwise change (multigrain timestamps, `inode_set_ctime_current`
//! in `fs/inode.c`); what a program can rely on is the same either way, and
//! is kept here where the clock itself is coarse (a browser's): a change made
//! after a `stat` always shows a later time ([`Time::after`]).
//!
//! A host directory's files carry the host's own timestamps, which the host
//! kernel stamps from its coarse clock: one written right after a tmpfs file
//! can be up to a tick (1 to 10 ms) older than it.
//!
//! # Inode flags
//!
//! [`flags`] are the `FS_*_FL` bits of `FS_IOC_GETFLAGS`/`FS_IOC_SETFLAGS`.
//! Immutable and append-only are enforced as Linux enforces them: by the
//! filesystem for what holds whatever descriptor is used (names made and
//! removed, attributes changed: [`flags::may_create`] and friends, which a
//! filesystem that stores flags calls), and by the kernel for what depends on
//! how a file is opened (`open`, `truncate`, `fallocate`).

use std::io;

/// A file timestamp: seconds and nanoseconds since the Unix epoch, as a
/// `struct timespec` (`nsec` below one second).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Time {
    pub sec: i64,
    pub nsec: u32,
}

impl Time {
    /// The epoch: what a node whose times nobody keeps reports.
    pub const ZERO: Self = Self { sec: 0, nsec: 0 };

    /// `sec` whole seconds after the epoch.
    #[must_use]
    pub const fn secs(sec: i64) -> Self {
        Self { sec, nsec: 0 }
    }

    /// `sec` seconds and `nsec` nanoseconds (below one second) after the epoch.
    #[must_use]
    pub const fn new(sec: i64, nsec: u32) -> Self {
        Self { sec, nsec }
    }

    /// The host's wall clock now: one clock read (wasm32-safe, see
    /// [`crate::clock`]).
    #[must_use]
    pub fn now() -> Self {
        let d = crate::clock::now_unix();
        Self {
            sec: d.as_secs() as i64,
            nsec: d.subsec_nanos(),
        }
    }

    /// When this VM's synthetic filesystems were made (the first call): what
    /// `/proc`, `/sys` and the fixed `/dev` nodes report, as Linux shows the
    /// time such an inode was set up.
    #[must_use]
    pub fn boot() -> Self {
        static BOOT: std::sync::OnceLock<Time> = std::sync::OnceLock::new();
        *BOOT.get_or_init(Self::now)
    }

    /// Now, for a change to a node whose status-change time is `prev`: see
    /// [`Self::past`].
    #[must_use]
    pub fn after(prev: Self, queried: bool) -> Self {
        Self::now().past(prev, queried)
    }

    /// This time (the clock's, just read) as the stamp of a change to a node
    /// whose status-change time is `prev`: later than `prev` if `queried`
    /// (somebody has seen `prev`), whatever the clock's resolution — the
    /// guarantee of Linux's multigrain timestamps.
    #[must_use]
    pub fn past(self, prev: Self, queried: bool) -> Self {
        if queried && self <= prev {
            prev.next()
        } else {
            self
        }
    }

    /// One nanosecond later.
    #[must_use]
    pub const fn next(self) -> Self {
        if self.nsec >= 999_999_999 {
            Self {
                sec: self.sec.saturating_add(1),
                nsec: 0,
            }
        } else {
            Self {
                sec: self.sec,
                nsec: self.nsec + 1,
            }
        }
    }

    /// Nanoseconds since the epoch.
    #[must_use]
    pub const fn as_nanos(self) -> i128 {
        self.sec as i128 * 1_000_000_000 + self.nsec as i128
    }

    /// The time `nanos` nanoseconds after the epoch (before it, if negative).
    #[must_use]
    pub const fn from_nanos(nanos: i128) -> Self {
        Self {
            sec: nanos.div_euclid(1_000_000_000) as i64,
            nsec: nanos.rem_euclid(1_000_000_000) as u32,
        }
    }

    /// Cut down to a granularity of `gran` nanoseconds, as Linux's
    /// `timestamp_truncate` does for a filesystem that stores coarser times
    /// (`s_time_gran`): 1 keeps everything, 1 000 000 000 whole seconds.
    #[must_use]
    pub const fn truncate(self, gran: u32) -> Self {
        match gran {
            0 | 1 => self,
            g => Self {
                sec: self.sec,
                nsec: self.nsec - self.nsec % g,
            },
        }
    }
}

impl From<std::time::SystemTime> for Time {
    /// A host timestamp (before the epoch too).
    fn from(t: std::time::SystemTime) -> Self {
        match t.duration_since(std::time::UNIX_EPOCH) {
            Ok(d) => Self {
                sec: d.as_secs() as i64,
                nsec: d.subsec_nanos(),
            },
            Err(e) => {
                let d = e.duration();
                Self::from_nanos(-(d.as_nanos() as i128))
            }
        }
    }
}

/// How reading a node updates its access time: a mount's `relatime`
/// (the default), `strictatime` or `noatime`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Atime {
    /// Only when the access time is not later than the modification or
    /// status-change time, or is a day old (`relatime_need_update`).
    #[default]
    Relative,
    /// On every read.
    Strict,
    /// Never.
    Never,
}

impl Atime {
    /// The access time to store for a node read at `now`, if it changes
    /// (Linux's `atime_needs_update`).
    #[must_use]
    pub fn update(self, atime: Time, mtime: Time, ctime: Time, now: Time) -> Option<Time> {
        let due = match self {
            Self::Never => false,
            Self::Strict => true,
            Self::Relative => {
                mtime >= atime || ctime >= atime || now.sec.saturating_sub(atime.sec) >= 24 * 3600
            }
        };
        (due && now != atime).then_some(now)
    }
}

/// Inode flags (`FS_*_FL` in `include/uapi/linux/fs.h`), and what immutable
/// and append-only forbid.
pub mod flags {
    use std::io;

    /// `FS_IMMUTABLE_FL`: nothing about the file may change.
    pub const IMMUTABLE: u32 = 0x10;
    /// `FS_APPEND_FL`: its contents may only grow at the end.
    pub const APPEND: u32 = 0x20;
    /// `FS_NODUMP_FL`: `dump` leaves it out.
    pub const NODUMP: u32 = 0x40;
    /// `FS_NOATIME_FL`: reading it doesn't update its access time.
    pub const NOATIME: u32 = 0x80;

    /// The flags tmpfs lets a caller set (`SHMEM_FL_USER_MODIFIABLE`, less
    /// case folding, which nixvm's tmpfs hasn't).
    pub const TMPFS_MODIFIABLE: u32 = IMMUTABLE | APPEND | NODUMP | NOATIME;
    /// The flags a new node takes from its directory on tmpfs
    /// (`SHMEM_FL_INHERITED`).
    pub const TMPFS_INHERITED: u32 = NODUMP | NOATIME;

    fn eperm() -> io::Error {
        io::Error::from_raw_os_error(1)
    }

    /// A name may be made in a directory with flags `dir`: not in an
    /// immutable one (`inode_permission` refuses `MAY_WRITE`).
    ///
    /// # Errors
    /// `EPERM`.
    pub fn may_create(dir: u32) -> io::Result<()> {
        if dir & IMMUTABLE != 0 {
            return Err(eperm());
        }
        Ok(())
    }

    /// The name of a node with flags `victim` may be removed from a
    /// directory with flags `dir` (`may_delete`): not an immutable or
    /// append-only node's, nor from an immutable or append-only directory.
    ///
    /// # Errors
    /// `EPERM`.
    pub fn may_delete(dir: u32, victim: u32) -> io::Result<()> {
        if (dir | victim) & (IMMUTABLE | APPEND) != 0 {
            return Err(eperm());
        }
        Ok(())
    }

    /// A node with flags `node` may have its mode, owner, explicit times or
    /// extended attributes changed, or another name linked to it
    /// (`may_setattr`, `xattr_permission`, `vfs_link`): not an immutable or
    /// append-only one.
    ///
    /// # Errors
    /// `EPERM`.
    pub fn may_change(node: u32) -> io::Result<()> {
        if node & (IMMUTABLE | APPEND) != 0 {
            return Err(eperm());
        }
        Ok(())
    }

    /// A node with flags `node` may have its times set to now (`utimensat`
    /// with no times, `may_setattr`'s `ATTR_TOUCH`): not an immutable one.
    ///
    /// # Errors
    /// `EPERM`.
    pub fn may_touch(node: u32) -> io::Result<()> {
        if node & IMMUTABLE != 0 {
            return Err(eperm());
        }
        Ok(())
    }

    /// The `stx_attributes` bits `statx` reports for `flags`: the numbers
    /// are the same (`STATX_ATTR_IMMUTABLE`, `_APPEND`, `_NODUMP`).
    #[must_use]
    pub const fn statx_attributes(flags: u32) -> u64 {
        (flags & (IMMUTABLE | APPEND | NODUMP)) as u64
    }

    /// The flags `FS_IOC_GETFLAGS` and `struct fsxattr`'s `fsx_xflags`
    /// both have (`FS_COMMON_FL`, `FS_XFLAG_COMMON`), as `(FS_*_FL,
    /// FS_XFLAG_*)`: immutable, append, sync, noatime, nodump, DAX and
    /// project inheritance.
    const COMMON: [(u32, u32); 7] = [
        (IMMUTABLE, 0x8),
        (APPEND, 0x10),
        (0x8, 0x20),
        (NOATIME, 0x40),
        (NODUMP, 0x80),
        (0x0200_0000, 0x8000),
        (0x2000_0000, 0x200),
    ];

    /// `FS_XFLAG_*` for `flags`, as Linux's `fileattr_fill_flags`
    /// translates the ones both forms have.
    #[must_use]
    pub const fn to_xflags(flags: u32) -> u32 {
        let (mut x, mut i) = (0, 0);
        while i < COMMON.len() {
            if flags & COMMON[i].0 != 0 {
                x |= COMMON[i].1;
            }
            i += 1;
        }
        x
    }

    /// Darwin's `st_flags` that say what an inode flag says, the owner's
    /// and the system's: `UF_NODUMP`, `UF_IMMUTABLE`, `UF_APPEND`,
    /// `SF_IMMUTABLE`, `SF_APPEND`. A file's other Darwin flags (hidden,
    /// archived, …) are only kept ([`super::super::Attrs::bsd_flags`]).
    pub const BSD_NODUMP: u32 = 0x1;
    /// See [`BSD_NODUMP`].
    pub const BSD_UF_IMMUTABLE: u32 = 0x2;
    /// See [`BSD_NODUMP`].
    pub const BSD_UF_APPEND: u32 = 0x4;
    /// See [`BSD_NODUMP`].
    pub const BSD_SF_IMMUTABLE: u32 = 0x2_0000;
    /// See [`BSD_NODUMP`].
    pub const BSD_SF_APPEND: u32 = 0x4_0000;
    /// All of them.
    pub const BSD_INODE: u32 =
        BSD_NODUMP | BSD_UF_IMMUTABLE | BSD_UF_APPEND | BSD_SF_IMMUTABLE | BSD_SF_APPEND;

    /// The inode flags a Darwin `st_flags` word asks for: immutable and
    /// append-only by either of their two flags, no-dump.
    #[must_use]
    pub const fn from_bsd(bsd: u32) -> u32 {
        let mut flags = 0;
        if bsd & (BSD_UF_IMMUTABLE | BSD_SF_IMMUTABLE) != 0 {
            flags |= IMMUTABLE;
        }
        if bsd & (BSD_UF_APPEND | BSD_SF_APPEND) != 0 {
            flags |= APPEND;
        }
        if bsd & BSD_NODUMP != 0 {
            flags |= NODUMP;
        }
        flags
    }

    /// The Darwin `st_flags` of a node with inode flags `flags` whose last
    /// `chflags` kept `kept`: what was kept, with the flags that have an
    /// inode flag as that now is — `chattr` may have changed it since, and
    /// an immutable or append-only file nobody said which kind of is the
    /// system's (it took a capability to make it so).
    #[must_use]
    pub const fn to_bsd(flags: u32, kept: u32) -> u32 {
        let mut bsd = kept & !BSD_INODE;
        if flags & NODUMP != 0 {
            bsd |= BSD_NODUMP;
        }
        if flags & IMMUTABLE != 0 {
            let which = kept & (BSD_UF_IMMUTABLE | BSD_SF_IMMUTABLE);
            bsd |= if which != 0 { which } else { BSD_SF_IMMUTABLE };
        }
        if flags & APPEND != 0 {
            let which = kept & (BSD_UF_APPEND | BSD_SF_APPEND);
            bsd |= if which != 0 { which } else { BSD_SF_APPEND };
        }
        bsd
    }

    /// `FS_*_FL` for the `FS_XFLAG_*` in `xflags` that both forms have
    /// (`fileattr_fill_xflags`).
    #[must_use]
    pub const fn from_xflags(xflags: u32) -> u32 {
        let (mut flags, mut i) = (0, 0);
        while i < COMMON.len() {
            if xflags & COMMON[i].1 != 0 {
                flags |= COMMON[i].0;
            }
            i += 1;
        }
        flags
    }
}

/// `ENOTTY`: what a filesystem without inode flags answers
/// `FS_IOC_GETFLAGS` with (Linux's `-ENOIOCTLCMD`).
pub(super) fn enotty() -> io::Error {
    io::Error::from_raw_os_error(25)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn darwin_flags_follow_the_inode_flags() {
        use flags::*;
        // uchg and hidden: the inode is immutable, and both read back.
        let bsd = BSD_UF_IMMUTABLE | 0x8000;
        assert_eq!(from_bsd(bsd), IMMUTABLE);
        assert_eq!(to_bsd(IMMUTABLE, bsd), bsd);
        // chattr -i since: the flag is gone, the hidden one stays.
        assert_eq!(to_bsd(0, bsd), 0x8000);
        // chattr +i +a +d on a file Darwin never flagged: the system's.
        assert_eq!(
            to_bsd(IMMUTABLE | APPEND | NODUMP | NOATIME, 0),
            BSD_SF_IMMUTABLE | BSD_SF_APPEND | BSD_NODUMP
        );
        assert_eq!(from_bsd(BSD_SF_APPEND | BSD_NODUMP), APPEND | NODUMP);
        assert_eq!(from_bsd(0x8000), 0);
    }

    #[test]
    fn times_order_and_convert() {
        let a = Time::new(5, 999_999_999);
        assert_eq!(a.next(), Time::new(6, 0));
        assert!(a < a.next() && Time::new(5, 1) < a);
        assert_eq!(Time::from_nanos(a.as_nanos()), a);
        assert_eq!(Time::from_nanos(-1), Time::new(-1, 999_999_999));
        assert_eq!(
            Time::new(7, 123_456_789).truncate(1000),
            Time::new(7, 123_456_000)
        );
        assert_eq!(
            Time::new(7, 123_456_789).truncate(1_000_000_000),
            Time::secs(7)
        );
        let before = std::time::UNIX_EPOCH - std::time::Duration::from_millis(1500);
        assert_eq!(Time::from(before), Time::new(-2, 500_000_000));
    }

    #[test]
    fn a_change_after_a_look_is_later() {
        let far = Time::new(i64::MAX / 2, 0);
        assert_eq!(Time::after(far, true), far.next());
        assert!(Time::after(far, false) < far);
    }

    #[test]
    fn relatime_updates_as_linux_does() {
        let t = Time::secs;
        let now = t(1_000_000);
        // A new file (all equal): the first read updates it.
        assert_eq!(Atime::Relative.update(t(10), t(10), t(10), now), Some(now));
        // Read since it was written: not again within a day.
        assert_eq!(Atime::Relative.update(t(999_000), t(10), t(10), now), None);
        assert_eq!(
            Atime::Relative.update(t(900_000), t(10), t(10), now),
            Some(now)
        );
        // Changed since it was read.
        assert_eq!(
            Atime::Relative.update(t(999_000), t(10), t(999_500), now),
            Some(now)
        );
        assert_eq!(
            Atime::Strict.update(t(999_000), t(10), t(10), now),
            Some(now)
        );
        assert_eq!(Atime::Strict.update(now, t(10), t(10), now), None);
        assert_eq!(Atime::Never.update(t(10), t(10), t(10), now), None);
    }

    #[test]
    fn immutable_and_append_forbid_what_linux_forbids() {
        use flags::*;
        let errno = |r: io::Result<()>| r.err().and_then(|e| e.raw_os_error());
        assert_eq!(errno(may_create(IMMUTABLE)), Some(1));
        assert_eq!(errno(may_create(APPEND | NODUMP)), None);
        assert_eq!(errno(may_delete(APPEND, 0)), Some(1));
        assert_eq!(errno(may_delete(0, IMMUTABLE)), Some(1));
        assert_eq!(errno(may_delete(NODUMP, NOATIME)), None);
        assert_eq!(errno(may_change(APPEND)), Some(1));
        assert_eq!(errno(may_touch(APPEND)), None);
        assert_eq!(errno(may_touch(IMMUTABLE)), Some(1));
        assert_eq!(statx_attributes(IMMUTABLE | NOATIME), 0x10);
        assert_eq!(to_xflags(IMMUTABLE | APPEND | NODUMP | NOATIME), 0xd8);
    }
}
