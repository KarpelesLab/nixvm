//! `fcntl(2)` and the file-locking family: POSIX record locks (`F_SETLK`/
//! `F_SETLKW`/`F_GETLK`), open-file-description locks (`F_OFD_*`), `flock(2)`,
//! memfd seals (`F_ADD_SEALS`/`F_GET_SEALS`), and the descriptor attributes
//! (`F_SETOWN[_EX]`, `F_SETSIG`, leases, `F_NOTIFY`, write-life hints, …).
//!
//! Locks are real and machine-wide — the VM can run several processes that
//! coordinate through them (two SQLite connections in different processes, a
//! `flock -n` single-instance guard, a daemon's pid file). They follow
//! Linux's ownership rules:
//! - POSIX record locks belong to the *process* (thread group): a conflicting
//!   request from another process fails `EAGAIN` (`F_SETLK`) or waits
//!   (`F_SETLKW`, re-trapping until the range frees); the process's own locks
//!   on a file are converted/split in place; and closing *any* descriptor of
//!   the file drops all of the process's locks on it (the infamous POSIX
//!   rule), as does exit.
//! - OFD locks and `flock` locks belong to the *open file description*
//!   ([`super::FileOffset`] identity, a directory's `open`), shared by dups and fork children, and
//!   go away when its last descriptor closes.
//!
//! Files are identified by device and inode, so every way to a file (another
//! link, a bind mount, another mount namespace) meets the same locks, which
//! go along when an overlay's copy-up gives the file another inode ([`Moves`]).
//! Lock state sits behind a leaf lock ([`Kernel::locks`]).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use super::{Fd, Kernel, ServiceCtx, Shared, err};
use crate::abi::errno::Errno;
use crate::fs::{MountTable, OpenPath};
use crate::vcpu::GuestMemory;

const F_RDLCK: i16 = 0;
const F_WRLCK: i16 = 1;
const F_UNLCK: i16 = 2;
const SEEK_SET: i16 = 0;
const SEEK_CUR: i16 = 1;
const SEEK_END: i16 = 2;
/// memfd seals.
const F_SEAL_SEAL: u32 = 0x01;
const F_SEAL_SHRINK: u32 = 0x02;
const F_SEAL_GROW: u32 = 0x04;
const F_SEAL_WRITE: u32 = 0x08;
const F_SEAL_FUTURE_WRITE: u32 = 0x10;
const F_SEAL_EXEC: u32 = 0x20;

/// The most record locks one file may have, and the whole VM: each is host
/// memory, and each request looks at every lock of its file. Linux charges
/// them to the memory cgroup; past either a request that would add one is
/// `ENOLCK`. (A process's adjacent or overlapping locks of a kind are one,
/// as on Linux, so this counts ranges, not calls.)
const MOST_RECORD_LOCKS_PER_FILE: usize = 1 << 14;
const MOST_RECORD_LOCKS: usize = 1 << 17;

/// A locked file: its device and inode.
type FileKey = (u64, u64);

/// Who holds a record lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    /// A POSIX lock: the thread group.
    Process(i32),
    /// An OFD lock: the open file description.
    Ofd(usize),
}

/// One record lock: `[start, end)` (`end == u64::MAX` = to EOF and beyond).
#[derive(Clone, Copy, Debug)]
struct RecLock {
    owner: Owner,
    write: bool,
    start: u64,
    end: u64,
    /// The pid `F_GETLK` reports (`-1` for an OFD lock).
    pid: i32,
}

/// One `flock` lock, held by an open file description.
#[derive(Clone, Copy, Debug)]
struct Flock {
    ofd: usize,
    exclusive: bool,
}

/// Machine-wide lock and seal state.
#[derive(Debug, Default)]
pub(super) struct FileLocks {
    records: BTreeMap<FileKey, Vec<RecLock>>,
    /// How many locks `records` holds, over all files.
    record_count: usize,
    flocks: BTreeMap<FileKey, Vec<Flock>>,
    /// memfd seals by the memfd's (hidden) path.
    seals: BTreeMap<String, u32>,
}

impl FileLocks {
    fn is_empty(&self) -> bool {
        self.records.is_empty() && self.flocks.is_empty()
    }

    /// The file `from` is `to` from now on, with the locks on it.
    fn moved(&mut self, from: FileKey, to: FileKey) {
        if let Some(mut v) = self.records.remove(&from) {
            self.records.entry(to).or_default().append(&mut v);
        }
        if let Some(mut v) = self.flocks.remove(&from) {
            self.flocks.entry(to).or_default().append(&mut v);
        }
    }

    /// The locks and seals as a snapshot records them, an open file
    /// description named by its index (`ofd` of its identity), a device by
    /// its filesystem's index and where that is mounted (`fs_of`); an error
    /// naming what can't be: a lock of a description no descriptor holds.
    pub(super) fn snapshot_image(
        &self,
        ofd: impl Fn(usize) -> Option<Holder>,
        fs_of: impl Fn(u64) -> Option<(Option<u32>, String)>,
        out: &mut crate::snapshot::image::FilesImage,
    ) -> Result<(), String> {
        use crate::snapshot::image::{FlockImage, RecLockImage};
        let lost = || "a lock held by an open file description in flight".to_string();
        let nowhere = || "a lock on a file of a filesystem that isn't mounted".to_string();
        for ((dev, ino), v) in &self.records {
            let (fs, point) = fs_of(*dev).ok_or_else(nowhere)?;
            for l in v {
                let (list, process, o) = match l.owner {
                    Owner::Process(p) => (&mut out.records, p, None),
                    Owner::Ofd(id) => match ofd(id).ok_or_else(lost)? {
                        Holder::File(i) => (&mut out.records, 0, Some(i)),
                        Holder::Dir(i) => (&mut out.dir_records, 0, Some(i)),
                    },
                };
                list.push(RecLockImage {
                    point: point.clone(),
                    ino: *ino,
                    process,
                    ofd: o,
                    write: l.write,
                    start: l.start,
                    end: l.end,
                    pid: l.pid,
                    fs,
                });
            }
        }
        for ((dev, ino), v) in &self.flocks {
            let (fs, point) = fs_of(*dev).ok_or_else(nowhere)?;
            for l in v {
                let (list, holder) = match ofd(l.ofd).ok_or_else(lost)? {
                    Holder::File(i) => (&mut out.flocks, i),
                    Holder::Dir(i) => (&mut out.dir_flocks, i),
                };
                list.push(FlockImage {
                    point: point.clone(),
                    ino: *ino,
                    ofd: holder,
                    exclusive: l.exclusive,
                    fs,
                });
            }
        }
        out.seals = self.seals.iter().map(|(p, &s)| (p.clone(), s)).collect();
        Ok(())
    }

    /// Put a snapshot's locks and seals back, `ofd` giving the identity of
    /// the restored open file description of an index, `dev` the device of a
    /// filesystem as [`Self::snapshot_image`] named it.
    pub(super) fn restore_image(
        &mut self,
        img: &crate::snapshot::image::FilesImage,
        ofd: impl Fn(Holder) -> Option<usize>,
        dev: impl Fn(Option<u32>, &str) -> Option<u64>,
    ) -> Result<(), String> {
        let bad = || "a lock of no open file description".to_string();
        let on = |fs, point: &str| {
            dev(fs, point).ok_or_else(|| format!("a lock on {point:?}, which isn't mounted"))
        };
        let files = img.records.iter().map(|l| (l, l.ofd.map(Holder::File)));
        let dirs = img.dir_records.iter();
        for (l, holder) in files.chain(dirs.map(|l| (l, l.ofd.map(Holder::Dir)))) {
            let owner = match holder {
                Some(h) => Owner::Ofd(ofd(h).ok_or_else(bad)?),
                None => Owner::Process(l.process),
            };
            self.records
                .entry((on(l.fs, &l.point)?, l.ino))
                .or_default()
                .push(RecLock {
                    owner,
                    write: l.write,
                    start: l.start,
                    end: l.end,
                    pid: l.pid,
                });
            self.record_count += 1;
        }
        let files = img.flocks.iter().map(|l| (l, Holder::File(l.ofd)));
        let dirs = img.dir_flocks.iter();
        for (l, holder) in files.chain(dirs.map(|l| (l, Holder::Dir(l.ofd)))) {
            self.flocks
                .entry((on(l.fs, &l.point)?, l.ino))
                .or_default()
                .push(Flock {
                    ofd: ofd(holder).ok_or_else(bad)?,
                    exclusive: l.exclusive,
                });
        }
        for (p, s) in &img.seals {
            self.seals.insert(p.clone(), *s);
        }
        Ok(())
    }

    /// The first lock (by another owner) that conflicts with a `write`/read
    /// request over `[start, end)` by `owner`.
    fn conflict(
        &self,
        key: &FileKey,
        owner: Owner,
        write: bool,
        start: u64,
        end: u64,
    ) -> Option<RecLock> {
        self.records
            .get(key)?
            .iter()
            .copied()
            .find(|l| l.owner != owner && l.start < end && start < l.end && (write || l.write))
    }

    /// Set (or, `typ == F_UNLCK`, clear) `owner`'s lock over `[start, end)`:
    /// the owner's existing locks are trimmed/split around the range first,
    /// so a new lock *replaces* whatever the owner held there (POSIX lock
    /// conversion), and its locks of the same kind the range overlaps or
    /// touches become one with it (`posix_lock_inode`). `ENOLCK`, changing
    /// nothing, where that would take the file or the VM past the locks it
    /// may have.
    fn set(
        &mut self,
        key: &FileKey,
        owner: Owner,
        typ: i16,
        start: u64,
        end: u64,
        pid: i32,
    ) -> Result<(), Errno> {
        let v = self.records.get(key).map_or(&[][..], Vec::as_slice);
        let write = typ == F_WRLCK;
        let (mut from, mut to) = (start, end);
        let mut out = Vec::with_capacity(v.len() + 2);
        for &l in v {
            if l.owner == owner
                && typ != F_UNLCK
                && l.write == write
                && l.start <= end
                && start <= l.end
            {
                from = from.min(l.start);
                to = to.max(l.end);
                continue;
            }
            if l.owner != owner || l.end <= start || end <= l.start {
                out.push(l);
                continue;
            }
            if l.start < start {
                out.push(RecLock { end: start, ..l });
            }
            if end < l.end {
                out.push(RecLock { start: end, ..l });
            }
        }
        if typ != F_UNLCK {
            out.push(RecLock {
                owner,
                write,
                start: from,
                end: to,
                pid,
            });
        }
        let had = v.len();
        if out.len() > had
            && (out.len() > MOST_RECORD_LOCKS_PER_FILE
                || self.record_count + (out.len() - had) > MOST_RECORD_LOCKS)
        {
            return Err(Errno::ENOLCK);
        }
        self.record_count = self.record_count + out.len() - had;
        if out.is_empty() {
            self.records.remove(key);
        } else {
            self.records.insert(*key, out);
        }
        Ok(())
    }

    /// Drop every lock `pred` matches; returns whether any went.
    fn drop_where(
        &mut self,
        key: Option<&FileKey>,
        rec: impl Fn(&RecLock) -> bool,
        fl: impl Fn(&Flock) -> bool,
    ) -> bool {
        let mut any = false;
        for (k, v) in &mut self.records {
            if key.is_none_or(|key| key == k) {
                let n = v.len();
                v.retain(|l| !rec(l));
                any |= v.len() != n;
                self.record_count -= n - v.len();
            }
        }
        for (k, v) in &mut self.flocks {
            if key.is_none_or(|key| key == k) {
                let n = v.len();
                v.retain(|l| !fl(l));
                any |= v.len() != n;
            }
        }
        self.records.retain(|_, v| !v.is_empty());
        self.flocks.retain(|_, v| !v.is_empty());
        any
    }
}

/// Who hears of nodes that get another inode number: whoever watches one,
/// the pipe of a FIFO, and the locks on it.
#[derive(Debug)]
pub(super) struct Moves {
    pub(super) fsnotify: Arc<super::fsnotify::FsNotify>,
    pub(super) fifos: Arc<super::FifoNodes>,
    pub(super) locks: Arc<Mutex<FileLocks>>,
}

impl crate::fs::NodeMoves for Moves {
    fn active(&self) -> bool {
        crate::fs::NodeMoves::active(&*self.fsnotify)
            || !self.fifos.is_empty()
            || !self.locks.lock().unwrap().is_empty()
    }

    fn moved(&self, dev: u64, from: u64, to: u64) {
        crate::fs::NodeMoves::moved(&*self.fsnotify, dev, from, to);
        self.fifos.moved((dev, from), (dev, to));
        self.locks.lock().unwrap().moved((dev, from), (dev, to));
    }
}

/// Decode a `struct flock { i16 l_type; i16 l_whence; i64 l_start; i64
/// l_len; i32 l_pid; }` into `(type, start, end, pid)` given the descriptor's
/// position and the file's size (for `SEEK_CUR`/`SEEK_END`).
fn read_flock(
    mem: &GuestMemory,
    arg: u64,
    pos: u64,
    size: u64,
) -> Result<(i16, u64, u64, i32), i64> {
    let Ok(raw) = mem.read_vec(arg, 32) else {
        return Err(err(Errno::EFAULT));
    };
    let typ = i16::from_le_bytes([raw[0], raw[1]]);
    let whence = i16::from_le_bytes([raw[2], raw[3]]);
    let start = i64::from_le_bytes(raw[8..16].try_into().unwrap());
    let len = i64::from_le_bytes(raw[16..24].try_into().unwrap());
    let pid = i32::from_le_bytes(raw[24..28].try_into().unwrap());
    if !matches!(typ, F_RDLCK | F_WRLCK | F_UNLCK) {
        return Err(err(Errno::EINVAL));
    }
    let base: i64 = match whence {
        SEEK_SET => 0,
        SEEK_CUR => pos as i64,
        SEEK_END => size as i64,
        _ => return Err(err(Errno::EINVAL)),
    };
    let mut s = base
        .checked_add(start)
        .ok_or_else(|| err(Errno::EOVERFLOW))?;
    // l_len 0 = to EOF and beyond; a negative length covers the bytes
    // *before* l_start.
    let e: i64 = match len.cmp(&0) {
        std::cmp::Ordering::Equal => i64::MAX,
        std::cmp::Ordering::Greater => s.checked_add(len).ok_or_else(|| err(Errno::EOVERFLOW))?,
        std::cmp::Ordering::Less => {
            let e = s;
            // (A start before the file's is EINVAL below, as one this takes
            // out of range is.)
            s = s.saturating_add(len);
            e
        }
    };
    if s < 0 {
        return Err(err(Errno::EINVAL));
    }
    let end = if e == i64::MAX { u64::MAX } else { e as u64 };
    Ok((typ, s as u64, end, pid))
}

/// An open file description in a snapshot: its index among those of files,
/// or among the opens of directories.
#[derive(Clone, Copy)]
pub(super) enum Holder {
    File(u64),
    Dir(u64),
}

/// The open file or directory a descriptor's locks are on, and held by.
struct Locked<'a> {
    path: &'a OpenPath,
    /// The open file description, and whether this is its last descriptor.
    ofd: usize,
    last: bool,
    pos: u64,
    readable: bool,
    writable: bool,
}

impl<'a> Locked<'a> {
    /// What `f` can lock: `EBADF` for an `O_PATH` descriptor, `None` for
    /// one of a kind nothing contends over here (a pipe, a socket).
    fn of(f: &'a Fd) -> Result<Option<Self>, Errno> {
        Ok(Some(match f {
            Fd::File {
                readable: false,
                writable: false,
                ..
            }
            | Fd::Dir { open: None, .. } => return Err(Errno::EBADF),
            Fd::File {
                path,
                offset,
                readable,
                writable,
            } => Self {
                path,
                ofd: offset.id(),
                last: offset.refs() == 1,
                pos: offset.get(),
                readable: *readable,
                writable: *writable,
            },
            Fd::Dir {
                path,
                pos,
                open: Some(open),
            } => Self {
                path,
                ofd: dir_open_id(open),
                last: Arc::strong_count(open) == 1,
                pos: *pos as u64,
                readable: true,
                writable: false,
            },
            _ => return Ok(None),
        }))
    }
}

/// The identity of a directory's open file description, as
/// [`super::FileOffset::id`] is a file's: no two live ones share it.
pub(super) fn dir_open_id(open: &Arc<()>) -> usize {
    Arc::as_ptr(open) as usize
}

impl Kernel {
    /// The lock key of the file at `path`.
    fn lock_key(vfs: &mut MountTable, path: &str) -> Option<FileKey> {
        vfs.stat(path).map(|a| (a.dev, a.inode))
    }

    /// Release the locks closing descriptor `f` drops: the process's POSIX
    /// locks on the file (any close does that), and — when `f` was the open
    /// file description's last descriptor — its OFD and `flock` locks. Wakes
    /// waiters if anything was released. `f` is the value just removed from a
    /// table (still alive here, so `refs() == 1` means "last").
    pub(super) fn release_fd_locks(&self, sh: &mut Shared, cx: &ServiceCtx, f: &Fd) {
        if !matches!(f, Fd::File { .. } | Fd::Dir { .. }) || self.locks.lock().unwrap().is_empty() {
            return;
        }
        let mut vfs = self.vfs_for(cx);
        self.release_fd_locks_with(sh, cx, &mut vfs, f);
    }

    /// [`Self::release_fd_locks`] for a caller already holding `vfs`.
    pub(super) fn release_fd_locks_with(
        &self,
        sh: &mut Shared,
        cx: &ServiceCtx,
        vfs: &mut MountTable,
        f: &Fd,
    ) {
        let Ok(Some(Locked {
            path, ofd, last, ..
        })) = Locked::of(f)
        else {
            return;
        };
        if self.locks.lock().unwrap().is_empty() {
            return;
        }
        // (A file that can't be found has no locks of the process's left to
        // tell from its others.)
        let key = Self::lock_key(vfs, &path.get());
        let found = key.is_some();
        let tgid = cx.cur.tgid;
        let released = self.locks.lock().unwrap().drop_where(
            key.as_ref(),
            |l| (found && l.owner == Owner::Process(tgid)) || (last && l.owner == Owner::Ofd(ofd)),
            |l| last && l.ofd == ofd,
        );
        if released {
            sh.unpark_all();
        }
    }

    /// The thread group `tgid` is gone: drop its POSIX locks everywhere.
    pub(super) fn release_process_locks(&self, sh: &mut Shared, tgid: i32) {
        let mut locks = self.locks.lock().unwrap();
        if locks.is_empty() {
            return;
        }
        if locks.drop_where(None, |l| l.owner == Owner::Process(tgid), |_| false) {
            drop(locks);
            sh.unpark_all();
        }
    }

    /// The memfd seals for `path` (memfds only).
    pub(super) fn seals_of(&self, path: &str) -> Option<u32> {
        let l = self.locks.lock().unwrap();
        if l.seals.is_empty() {
            return None;
        }
        l.seals.get(path).copied()
    }

    /// Register a new memfd's seal state: a sealable one starts with none, or
    /// (`MFD_NOEXEC_SEAL`) with `F_SEAL_EXEC`; the rest start sealed against
    /// further sealing (`F_SEAL_SEAL`), as Linux.
    pub(super) fn memfd_register(&self, path: &str, allow_sealing: bool, noexec: bool) {
        let seals = match (allow_sealing, noexec) {
            (_, true) => F_SEAL_EXEC,
            (true, false) => 0,
            (false, false) => F_SEAL_SEAL,
        };
        self.locks
            .lock()
            .unwrap()
            .seals
            .insert(path.to_string(), seals);
    }

    /// The seals on the file at `path` that keep a shared mapping from writing
    /// to it: `F_SEAL_WRITE` and `F_SEAL_FUTURE_WRITE`.
    pub(super) fn seals_against_mapping(&self, path: &str) -> bool {
        self.seals_of(path)
            .is_some_and(|s| s & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE) != 0)
    }

    /// Whether the seals on `path` forbid `chmod` to `mode`: `F_SEAL_EXEC`
    /// freezes the execute bits.
    pub(super) fn seal_blocks_chmod(&self, vfs: &mut MountTable, path: &str, mode: u32) -> bool {
        self.seals_of(path).is_some_and(|s| {
            s & F_SEAL_EXEC != 0 && vfs.stat(path).is_some_and(|a| (a.mode ^ mode) & 0o111 != 0)
        })
    }

    /// Whether the seals on `path` forbid writing `[off, off + len)` (`EPERM`).
    /// Costs a map probe; the file is only stat'ed when it is actually sealed.
    pub(super) fn seal_blocks_write(
        &self,
        vfs: &mut MountTable,
        path: &str,
        off: u64,
        len: u64,
    ) -> bool {
        self.seals_of(path).is_some_and(|s| {
            s & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE) != 0
                || (s & F_SEAL_GROW != 0 && off + len > vfs.stat(path).map_or(0, |a| a.size))
        })
    }

    /// Whether the seals on `path` forbid resizing it to `len`.
    pub(super) fn seal_blocks_truncate(&self, vfs: &mut MountTable, path: &str, len: u64) -> bool {
        self.seals_of(path).is_some_and(|s| {
            let size = vfs.stat(path).map_or(0, |a| a.size);
            (s & F_SEAL_SHRINK != 0 && len < size) || (s & F_SEAL_GROW != 0 && len > size)
        })
    }

    /// `fcntl(fd, cmd, arg)`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn sys_fcntl(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        fd: u64,
        cmd: u64,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const F_DUPFD: u64 = 0;
        const F_GETFD: u64 = 1;
        const F_SETFD: u64 = 2;
        const F_GETFL: u64 = 3;
        const F_SETFL: u64 = 4;
        const F_GETLK: u64 = 5;
        const F_SETLK: u64 = 6;
        const F_SETLKW: u64 = 7;
        const F_SETOWN: u64 = 8;
        const F_GETOWN: u64 = 9;
        const F_SETSIG: u64 = 10;
        const F_GETSIG: u64 = 11;
        const F_SETOWN_EX: u64 = 15;
        const F_GETOWN_EX: u64 = 16;
        const F_GETOWNER_UIDS: u64 = 17;
        const F_OFD_GETLK: u64 = 36;
        const F_OFD_SETLK: u64 = 37;
        const F_OFD_SETLKW: u64 = 38;
        const F_SETLEASE: u64 = 1024;
        const F_GETLEASE: u64 = 1025;
        const F_NOTIFY: u64 = 1026;
        const F_DUPFD_QUERY: u64 = 1027;
        const F_CREATED_QUERY: u64 = 1028;
        const F_CANCELLK: u64 = 1029;
        const F_DUPFD_CLOEXEC: u64 = 1030;
        const F_SETPIPE_SZ: u64 = 1031;
        const F_GETPIPE_SZ: u64 = 1032;
        const F_ADD_SEALS: u64 = 1033;
        const F_GET_SEALS: u64 = 1034;
        const F_GET_RW_HINT: u64 = 1035;
        const F_SET_RW_HINT: u64 = 1036;
        const F_GET_FILE_RW_HINT: u64 = 1037;
        const F_SET_FILE_RW_HINT: u64 = 1038;
        const FD_CLOEXEC: u64 = 1;
        const O_WRONLY: i64 = 1;
        const O_RDWR: i64 = 2;
        const O_APPEND: u64 = 0o2000;
        const O_NONBLOCK: u64 = 0o4000;
        let (o_directory, o_largefile): (i64, i64) = match self.arch {
            crate::abi::Arch::X86_64 => (0o200000, 0o100000),
            crate::abi::Arch::Aarch64 => (0o40000, 0o400000),
        };
        // Every fcntl command operates on an open fd. Returning success for a
        // closed fd breaks the common "mark every fd from 3 up cloexec until
        // EBADF" loop (node/libuv do this at startup) into an unbounded spin —
        // it must see EBADF to stop.
        let n = fd as i32;
        let Some(f) = cx.cur.fds.get(n).cloned() else {
            return err(Errno::EBADF);
        };
        match cmd {
            // Duplicate to the lowest free fd `>= arg`, optionally close-on-exec.
            F_DUPFD | F_DUPFD_CLOEXEC => {
                if !(0..4096).contains(&(arg as i32)) {
                    return err(Errno::EINVAL);
                }
                self.bump_pipe(&f, true);
                let m = cx.cur.fds.alloc_from(f, arg as i32);
                cx.cur.fds.set_cloexec(m, cmd == F_DUPFD_CLOEXEC);
                i64::from(m)
            }
            // Pipe capacity. Only pipes have one.
            F_GETPIPE_SZ | F_SETPIPE_SZ => {
                let (Fd::PipeRead(i, ..) | Fd::PipeWrite(i, ..)) = f else {
                    return err(Errno::EBADF);
                };
                let mut pipes = self.pipes.lock().unwrap();
                if cmd == F_GETPIPE_SZ {
                    return pipes[i].capacity as i64;
                }
                if arg > super::PIPE_MAX_CAPACITY as u64
                    && !Self::capable(cx, super::caps::CAP_SYS_RESOURCE)
                {
                    return err(Errno::EPERM);
                }
                // Root may ask for more on Linux, but it's memory the host pays
                // for: everyone gets the same ceiling here.
                let capacity = (arg as usize)
                    .clamp(4096, super::PIPE_MAX_CAPACITY)
                    .next_power_of_two();
                let p = &mut pipes[i];
                if capacity < p.buf.len() {
                    return err(Errno::EBUSY);
                }
                // The new capacity is charged to the VM's kernel memory in
                // place of the old: a pipe that can't grow within it fails
                // with `EPERM`, as Linux's does past `pipe-user-pages-soft`.
                // (A pipe charged nothing is one nixvm made for itself, or
                // restored from a snapshot, and stays out of the account.)
                let want = capacity as u64;
                if p.charged > 0 {
                    if want > p.charged && !self.memory_quota.try_charge(want - p.charged) {
                        return err(Errno::EPERM);
                    }
                    self.memory_quota.release(p.charged.saturating_sub(want));
                    p.charged = want;
                }
                p.buf.shrink_to(capacity);
                p.capacity = capacity;
                capacity as i64
            }
            // The close-on-exec flag (`FD_CLOEXEC`) — the only `F_*FD` bit.
            F_GETFD => i64::from(cx.cur.fds.is_cloexec(n)),
            F_SETFD => {
                cx.cur.fds.set_cloexec(n, arg & FD_CLOEXEC != 0);
                0
            }
            // Status flags: O_NONBLOCK (wired to every subsystem's blocking
            // mode — libuv/c-ares rely on it), O_APPEND and O_NOATIME (shared
            // by the open file description); O_ASYNC/O_DIRECT are accepted.
            // The access mode and creation flags can't change.
            F_SETFL => {
                // `setfl`'s two refusals: O_APPEND doesn't change on an
                // append-only file, and O_NOATIME is the file's owner's to
                // ask for.
                if let Fd::File { path, offset, .. } = &f {
                    let append = offset.append() != (arg & O_APPEND != 0);
                    let noatime = arg & super::fileattr::O_NOATIME != 0 && !offset.noatime();
                    if (append || noatime)
                        && let Some(a) = self.vfs_for(cx).stat(&path.get())
                        && ((append && a.flags & crate::fs::flags::APPEND != 0)
                            || (noatime && !self.owns(cx, &a)))
                    {
                        return err(Errno::EPERM);
                    }
                    offset.set_noatime(arg & super::fileattr::O_NOATIME != 0);
                }
                self.fd_set_nonblock(&f, arg & O_NONBLOCK != 0);
                if let Some(Fd::Mqueue { flags, .. }) = cx.cur.fds.get_mut(n) {
                    *flags = (*flags & !O_NONBLOCK) | (arg & O_NONBLOCK);
                }
                cx.cur.fds.set_append(n, arg & O_APPEND != 0);
                0
            }
            F_GETFL => {
                let access = match &f {
                    Fd::File {
                        readable: false,
                        writable: false,
                        ..
                    } => 0o10_000_000, // O_PATH
                    Fd::File {
                        readable, writable, ..
                    } => {
                        let acc = match (readable, writable) {
                            (true, true) => O_RDWR,
                            (false, true) => O_WRONLY,
                            _ => 0,
                        };
                        acc | o_largefile
                    }
                    Fd::Dir { .. } => o_directory | o_largefile,
                    Fd::PipeRead(_, Some(o)) if o.rdwr() => O_RDWR,
                    Fd::PipeRead(..) | Fd::Inotify(_) => 0,
                    Fd::PipeWrite(..) => O_WRONLY,
                    Fd::Mqueue { flags, .. } => (*flags & 3) as i64,
                    _ => O_RDWR,
                };
                let nb = if self.fd_is_nonblock(&f)
                    || matches!(f, Fd::Mqueue { flags, .. } if flags & O_NONBLOCK != 0)
                {
                    O_NONBLOCK as i64
                } else {
                    0
                };
                let ap = if cx.cur.fds.is_append(n) {
                    O_APPEND as i64
                } else {
                    0
                };
                let noatime = match &f {
                    Fd::File { offset, .. } if offset.noatime() => {
                        super::fileattr::O_NOATIME as i64
                    }
                    _ => 0,
                };
                access | nb | ap | noatime
            }
            F_SETLK | F_SETLKW | F_OFD_SETLK | F_OFD_SETLKW | F_GETLK | F_OFD_GETLK => {
                self.fcntl_lock(sh, cx, &f, cmd, arg, mem)
            }
            F_CANCELLK => err(Errno::EINVAL),
            // Signal-driven I/O ownership: recorded and reported (no SIGIO is
            // ever raised — readiness is only observable through poll/epoll).
            F_SETOWN => {
                let who = arg as i32;
                // (A process group that has no number: `f_setown`,
                // fs/fcntl.c. Negating it overflowed.)
                if who == i32::MIN {
                    return err(Errno::EINVAL);
                }
                cx.cur.fds.meta_mut(n).owner = if who < 0 { (2, -who) } else { (1, who) };
                0
            }
            F_GETOWN => {
                let (typ, who) = cx.cur.fds.meta(n).owner;
                i64::from(if typ == 2 { -who } else { who })
            }
            F_SETOWN_EX => {
                let (Ok(typ), Ok(who)) = (mem.read_u32(arg), mem.read_u32(arg.wrapping_add(4)))
                else {
                    return err(Errno::EFAULT);
                };
                if typ > 2 {
                    return err(Errno::EINVAL);
                }
                cx.cur.fds.meta_mut(n).owner = (typ as i32, who as i32);
                0
            }
            F_GETOWN_EX => {
                let (typ, who) = cx.cur.fds.meta(n).owner;
                let mut b = [0u8; 8];
                b[0..4].copy_from_slice(&typ.to_le_bytes());
                b[4..8].copy_from_slice(&who.to_le_bytes());
                if mem.write(arg, &b).is_err() {
                    return err(Errno::EFAULT);
                }
                0
            }
            F_GETOWNER_UIDS => {
                let uid = cx.cur.creds.ruid;
                let euid = cx.cur.creds.euid;
                let mut b = [0u8; 8];
                b[0..4].copy_from_slice(&uid.to_le_bytes());
                b[4..8].copy_from_slice(&euid.to_le_bytes());
                if mem.write(arg, &b).is_err() {
                    return err(Errno::EFAULT);
                }
                0
            }
            F_SETSIG => {
                if arg > 64 {
                    return err(Errno::EINVAL);
                }
                cx.cur.fds.meta_mut(n).sig = arg as i32;
                0
            }
            F_GETSIG => i64::from(cx.cur.fds.meta(n).sig),
            // Leases: only on regular files; a write lease needs the only
            // open descriptor. Recorded; there is nobody else to break them.
            F_SETLEASE => {
                if !matches!(f, Fd::File { .. }) {
                    return err(Errno::EINVAL);
                }
                let typ = arg as i16;
                if !matches!(typ, F_RDLCK | F_WRLCK | F_UNLCK) {
                    return err(Errno::EINVAL);
                }
                if typ == F_WRLCK
                    && let Fd::File { offset, .. } = &f
                    && offset.refs() > 2
                {
                    return err(Errno::EAGAIN);
                }
                cx.cur.fds.meta_mut(n).lease = i32::from(typ);
                0
            }
            F_GETLEASE => i64::from(cx.cur.fds.meta(n).lease),
            // dnotify: directories only; recorded (no events are delivered).
            F_NOTIFY => {
                if !matches!(f, Fd::Dir { .. }) {
                    return err(Errno::ENOTDIR);
                }
                cx.cur.fds.meta_mut(n).notify = arg;
                0
            }
            // Is `arg` the same open file as `fd`?
            F_DUPFD_QUERY => match cx.cur.fds.get(arg as i32) {
                None => err(Errno::EBADF),
                Some(Fd::File { offset: a, .. }) => {
                    i64::from(matches!(&f, Fd::File { offset: b, .. } if a.same(b)))
                }
                Some(g) => i64::from(format!("{g:?}") == format!("{f:?}")),
            },
            // Whether this open created the file — not tracked: "no".
            F_CREATED_QUERY => 0,
            F_ADD_SEALS | F_GET_SEALS => self.fcntl_seals(cx, &f, cmd == F_ADD_SEALS, arg),
            F_GET_RW_HINT | F_GET_FILE_RW_HINT => {
                let h = cx.cur.fds.meta(n).rw_hint;
                if mem.write_u64(arg, h).is_err() {
                    return err(Errno::EFAULT);
                }
                0
            }
            F_SET_RW_HINT | F_SET_FILE_RW_HINT => match mem.read_u64(arg) {
                Ok(h) if h <= 5 => {
                    cx.cur.fds.meta_mut(n).rw_hint = h;
                    0
                }
                Ok(_) => err(Errno::EINVAL),
                Err(_) => err(Errno::EFAULT),
            },
            _ => {
                self.note_unsupported("fcntl", cmd);
                err(Errno::EINVAL)
            }
        }
    }

    /// `F_ADD_SEALS`/`F_GET_SEALS` on a memfd (`EINVAL` on anything else).
    fn fcntl_seals(&self, cx: &ServiceCtx, f: &Fd, add: bool, arg: u64) -> i64 {
        let Fd::File { path, writable, .. } = f else {
            return err(Errno::EINVAL);
        };
        // F_SEAL_WRITE can't go on while a shared mapping could still write
        // (`EBUSY`), as Linux's `mapping_deny_writable`.
        let mapped_writable =
            add && arg as u32 & F_SEAL_WRITE != 0 && self.seals_of(&path.get()).is_some() && {
                let mut vfs = self.vfs_for(cx);
                vfs.page_id(&path.get())
                    .and_then(|id| self.shm.obj(id))
                    .is_some_and(|o| o.writable_maps() > 0)
            };
        let mut l = self.locks.lock().unwrap();
        let Some(cur) = l.seals.get(&*path.get()).copied() else {
            return err(Errno::EINVAL);
        };
        if !add {
            return i64::from(cur);
        }
        let new = arg as u32;
        if new
            & !(F_SEAL_SEAL
                | F_SEAL_SHRINK
                | F_SEAL_GROW
                | F_SEAL_WRITE
                | F_SEAL_FUTURE_WRITE
                | F_SEAL_EXEC)
            != 0
        {
            return err(Errno::EINVAL);
        }
        if !writable {
            return err(Errno::EPERM);
        }
        if cur & F_SEAL_SEAL != 0 {
            return err(Errno::EPERM);
        }
        if mapped_writable && cur & F_SEAL_WRITE == 0 {
            return err(Errno::EBUSY);
        }
        l.seals.insert(path.to_string(), cur | new);
        0
    }

    /// The record-lock commands.
    #[allow(clippy::too_many_arguments)]
    fn fcntl_lock(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        f: &Fd,
        cmd: u64,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const F_GETLK: u64 = 5;
        const F_SETLKW: u64 = 7;
        const F_OFD_GETLK: u64 = 36;
        const F_OFD_SETLKW: u64 = 38;
        let ofd_cmd = cmd >= 36;
        let on = match Locked::of(f) {
            Ok(on) => on,
            Err(e) => return err(e),
        };
        // Locks only apply to files and directories; other descriptors have
        // nothing to contend over (Linux accepts them too), so grant/report
        // "free".
        let Some(Locked {
            path,
            ofd,
            pos,
            readable,
            writable,
            ..
        }) = on
        else {
            if matches!(cmd, F_GETLK | F_OFD_GETLK)
                && mem.write(arg, &F_UNLCK.to_le_bytes()).is_err()
            {
                return err(Errno::EFAULT);
            }
            return 0;
        };
        let (key, size) = {
            let mut vfs = self.vfs_for(cx);
            let size = vfs.stat(&path.get()).map_or(0, |a| a.size);
            (Self::lock_key(&mut vfs, &path.get()), size)
        };
        let Some(key) = key else {
            return err(Errno::EBADF);
        };
        let (typ, start, end, l_pid) = match read_flock(mem, arg, pos, size) {
            Ok(v) => v,
            Err(e) => return e,
        };
        if ofd_cmd && l_pid != 0 {
            return err(Errno::EINVAL);
        }
        let owner = if ofd_cmd {
            Owner::Ofd(ofd)
        } else {
            Owner::Process(cx.cur.tgid)
        };
        let mut locks = self.locks.lock().unwrap();
        if matches!(cmd, F_GETLK | F_OFD_GETLK) {
            if typ == F_UNLCK {
                return err(Errno::EINVAL);
            }
            let mut b = [0u8; 32];
            match locks.conflict(&key, owner, typ == F_WRLCK, start, end) {
                None => b[0..2].copy_from_slice(&F_UNLCK.to_le_bytes()),
                Some(l) => {
                    b[0..2]
                        .copy_from_slice(&(if l.write { F_WRLCK } else { F_RDLCK }).to_le_bytes());
                    b[8..16].copy_from_slice(&(l.start as i64).to_le_bytes());
                    let len = if l.end == u64::MAX {
                        0
                    } else {
                        (l.end - l.start) as i64
                    };
                    b[16..24].copy_from_slice(&len.to_le_bytes());
                    b[24..28].copy_from_slice(&l.pid.to_le_bytes());
                }
            }
            return if mem.write(arg, &b[..28]).is_ok() {
                0
            } else {
                err(Errno::EFAULT)
            };
        }
        // A read lock needs a readable descriptor, a write lock a writable one.
        if (typ == F_RDLCK && !readable) || (typ == F_WRLCK && !writable) {
            return err(Errno::EBADF);
        }
        if typ != F_UNLCK
            && locks
                .conflict(&key, owner, typ == F_WRLCK, start, end)
                .is_some()
        {
            return if matches!(cmd, F_SETLKW | F_OFD_SETLKW) {
                cx.block = true;
                0
            } else {
                err(Errno::EAGAIN)
            };
        }
        let pid = if ofd_cmd { -1 } else { cx.cur.tgid };
        if let Err(e) = locks.set(&key, owner, typ, start, end, pid) {
            return err(e);
        }
        drop(locks);
        if typ != F_WRLCK {
            // Unlocking or downgrading may let a waiter in.
            sh.unpark_all();
        }
        0
    }

    /// `flock(fd, operation)`: whole-file advisory locks owned by the open
    /// file description. `LOCK_SH`/`LOCK_EX` convert any lock the description
    /// already holds; a conflict blocks (or `EWOULDBLOCK` with `LOCK_NB`).
    pub(super) fn sys_flock(&self, sh: &mut Shared, cx: &mut ServiceCtx, fd: u64, op: u64) -> i64 {
        const LOCK_SH: u64 = 1;
        const LOCK_EX: u64 = 2;
        const LOCK_NB: u64 = 4;
        const LOCK_UN: u64 = 8;
        let Some(f) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        let kind = op & !LOCK_NB;
        if !matches!(kind, LOCK_SH | LOCK_EX | LOCK_UN) {
            return err(Errno::EINVAL);
        }
        let (path, ofd) = match Locked::of(&f) {
            Ok(Some(on)) => (on.path, on.ofd),
            Ok(None) => return 0, // nothing contends over it
            Err(e) => return err(e),
        };
        let key = {
            let mut vfs = self.vfs_for(cx);
            Self::lock_key(&mut vfs, &path.get())
        };
        let Some(key) = key else {
            return err(Errno::EBADF);
        };
        let mut locks = self.locks.lock().unwrap();
        let list = locks.flocks.entry(key).or_default();
        if kind == LOCK_UN {
            list.retain(|l| l.ofd != ofd);
            if list.is_empty() {
                locks.flocks.remove(&key);
            }
            drop(locks);
            sh.unpark_all();
            return 0;
        }
        let exclusive = kind == LOCK_EX;
        let blocked = list
            .iter()
            .any(|l| l.ofd != ofd && (exclusive || l.exclusive));
        if blocked {
            if list.is_empty() {
                locks.flocks.remove(&key);
            }
            return if op & LOCK_NB != 0 {
                err(Errno::EAGAIN)
            } else {
                cx.block = true;
                0
            };
        }
        list.retain(|l| l.ofd != ofd);
        list.push(Flock { ofd, exclusive });
        if !exclusive {
            drop(locks);
            sh.unpark_all();
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::super::testutil::{BASE, call, e, put_str, setup};
    use crate::abi::arch::Sysno;
    use crate::abi::errno::Errno;

    const AT_FDCWD: u64 = (-100i64) as u64;

    fn flock_struct(mem: &mut crate::vcpu::GuestMemory, at: u64, typ: i16, start: i64, len: i64) {
        let mut b = [0u8; 32];
        b[0..2].copy_from_slice(&typ.to_le_bytes());
        b[8..16].copy_from_slice(&start.to_le_bytes());
        b[16..24].copy_from_slice(&len.to_le_bytes());
        mem.write(at, &b).unwrap();
    }

    /// A process's locks of a kind that touch or overlap are one, as on
    /// Linux, and past the locks a file may have one more is `ENOLCK`.
    #[test]
    fn record_locks_merge_and_stop_at_a_ceiling() {
        use super::{F_RDLCK, F_UNLCK, F_WRLCK, FileLocks, MOST_RECORD_LOCKS_PER_FILE, Owner};
        let mut l = FileLocks::default();
        let key = (1, 7);
        let me = Owner::Process(1);
        let ranges = |l: &FileLocks| {
            let mut r: Vec<_> = l.records[&key]
                .iter()
                .map(|r| (r.write, r.start, r.end))
                .collect();
            r.sort_by_key(|r| r.1);
            r
        };
        // Byte by byte, a thousand calls are one lock.
        for b in 0..1000 {
            l.set(&key, me, F_WRLCK, b, b + 1, 1).unwrap();
        }
        assert_eq!(ranges(&l), [(true, 0, 1000)]);
        // Another kind splits it; the same kind over the gap joins it again.
        l.set(&key, me, F_RDLCK, 10, 20, 1).unwrap();
        assert_eq!(
            ranges(&l),
            [(true, 0, 10), (false, 10, 20), (true, 20, 1000)]
        );
        l.set(&key, me, F_WRLCK, 5, 25, 1).unwrap();
        assert_eq!(ranges(&l), [(true, 0, 1000)]);
        assert_eq!(l.record_count, 1);
        l.set(&key, me, F_UNLCK, 0, u64::MAX, 1).unwrap();
        assert!(l.records.is_empty());
        assert_eq!(l.record_count, 0);
        // Ranges with gaps between them stay apart, up to the ceiling.
        let most = MOST_RECORD_LOCKS_PER_FILE as u64;
        for i in 0..most {
            l.set(&key, me, F_WRLCK, 2 * i, 2 * i + 1, 1).unwrap();
        }
        assert_eq!(
            l.set(&key, me, F_WRLCK, 2 * most, 2 * most + 1, 1),
            Err(Errno::ENOLCK)
        );
        assert_eq!(l.record_count, MOST_RECORD_LOCKS_PER_FILE);
        // One that joins two takes none more.
        l.set(&key, me, F_WRLCK, 1, 2, 1).unwrap();
        assert_eq!(l.record_count, MOST_RECORD_LOCKS_PER_FILE - 1);
        assert!(l.drop_where(None, |_| true, |_| false));
        assert_eq!(l.record_count, 0);
    }

    #[test]
    fn posix_locks_conflict_across_processes_and_drop_on_close() {
        let (k, mut mem, mut v, mut cx) = setup();
        let (path, fl) = (BASE, BASE + 0x100);
        put_str(&mut mem, path, "/db");
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, path, 0o102, 0o600, 0, 0],
        ) as u64;
        flock_struct(&mut mem, fl, 1, 0, 100); // write-lock [0,100)
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 6, fl, 0, 0, 0]
            ),
            0
        );
        // Another process (tgid 2) can't take an overlapping read lock…
        let me = cx.cur.tgid;
        cx.cur.tgid = 2;
        flock_struct(&mut mem, fl, 0, 50, 10);
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 6, fl, 0, 0, 0]
            ),
            e(Errno::EAGAIN)
        );
        // …F_GETLK reports the holder…
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 5, fl, 0, 0, 0]
            ),
            0
        );
        assert_eq!(mem.read_vec(fl, 2).unwrap(), 1i16.to_le_bytes());
        assert_eq!(mem.read_u32(fl + 24).unwrap(), me as u32);
        // …F_SETLKW parks, and a disjoint range is fine.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 7, fl, 0, 0, 0]
            ),
            0
        );
        assert!(cx.block);
        cx.block = false;
        flock_struct(&mut mem, fl, 0, 100, 10);
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 6, fl, 0, 0, 0]
            ),
            0
        );
        // Back as the owner: closing *a* descriptor of the file drops its locks.
        cx.cur.tgid = me;
        let dup = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Dup,
            [fd, 0, 0, 0, 0, 0],
        ) as u64;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Close,
                [dup, 0, 0, 0, 0, 0]
            ),
            0
        );
        cx.cur.tgid = 2;
        flock_struct(&mut mem, fl, 1, 0, 50);
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 6, fl, 0, 0, 0]
            ),
            0
        );
    }

    #[test]
    fn flock_is_per_open_file_description() {
        let (k, mut mem, mut v, mut cx) = setup();
        let path = BASE;
        put_str(&mut mem, path, "/lk");
        let a = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, path, 0o102, 0o600, 0, 0],
        ) as u64;
        let b = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, path, 2, 0, 0, 0],
        ) as u64;
        let a2 = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Dup,
            [a, 0, 0, 0, 0, 0],
        ) as u64;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Flock,
                [a, 2, 0, 0, 0, 0]
            ),
            0
        );
        // A dup shares the lock; a separate open conflicts.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Flock,
                [a2, 2 | 4, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Flock,
                [b, 1 | 4, 0, 0, 0, 0]
            ),
            e(Errno::EAGAIN)
        );
        // Closing one of two descriptors keeps it; closing the last frees it.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Close,
                [a, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Flock,
                [b, 1 | 4, 0, 0, 0, 0]
            ),
            e(Errno::EAGAIN)
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Close,
                [a2, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Flock,
                [b, 1 | 4, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Flock,
                [b, 16, 0, 0, 0, 0]
            ),
            e(Errno::EINVAL)
        );
    }

    #[test]
    fn getfl_owner_and_seals() {
        let (k, mut mem, mut v, mut cx) = setup();
        let (path, buf) = (BASE, BASE + 0x100);
        put_str(&mut mem, path, "/ro");
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, path, 0o101, 0o600, 0, 0],
        ) as u64;
        // O_WRONLY | O_LARGEFILE (arm64 value).
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 3, 0, 0, 0, 0]
            ),
            1 | 0o400000
        );
        // O_APPEND set through one descriptor shows through its dup.
        let d = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Dup,
            [fd, 0, 0, 0, 0, 0],
        ) as u64;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 4, 0o2000, 0, 0, 0]
            ),
            0
        );
        assert_ne!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [d, 3, 0, 0, 0, 0]
            ) & 0o2000,
            0
        );
        // F_SETOWN with a negative id is a process group.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 8, (-7i64) as u64, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 9, 0, 0, 0, 0]
            ),
            -7
        );
        // Unknown command: EINVAL. Seals on a non-memfd: EINVAL.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 999, 0, 0, 0, 0]
            ),
            e(Errno::EINVAL)
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [fd, 1034, 0, 0, 0, 0]
            ),
            e(Errno::EINVAL)
        );
        // A sealable memfd: seal against writes, then writes fail EPERM.
        put_str(&mut mem, path, "m");
        let m = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::MemfdCreate,
            [path, 2, 0, 0, 0, 0],
        ) as u64;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [m, 1034, 0, 0, 0, 0]
            ),
            0
        );
        mem.write(buf, b"abc").unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [m, buf, 3, 0, 0, 0]
            ),
            3
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [m, 1033, 0x8 | 0x2, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [m, buf, 3, 0, 0, 0]
            ),
            e(Errno::EPERM)
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Ftruncate,
                [m, 0, 0, 0, 0, 0]
            ),
            e(Errno::EPERM)
        );
        // A memfd without MFD_ALLOW_SEALING can't be sealed.
        let m2 = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::MemfdCreate,
            [path, 0, 0, 0, 0, 0],
        ) as u64;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [m2, 1034, 0, 0, 0, 0]
            ),
            1
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Fcntl,
                [m2, 1033, 0x8, 0, 0, 0]
            ),
            e(Errno::EPERM)
        );
    }
}
