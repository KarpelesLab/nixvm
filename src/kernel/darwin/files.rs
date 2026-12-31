//! What the Darwin file calls share: Linux calls made on a Darwin call's
//! behalf, the embedder's policy on them, and the node a path or descriptor
//! argument names.
//!
//! A Darwin call that is one Linux call runs as that call
//! ([`Call::linux`](super::Call)): the embedder's syscall policy, the file
//! watches and a wait all work as for the task's own calls. One that takes
//! several, or whose result has another layout, makes them itself
//! ([`Kernel::darwin_sys`]) after asking the policy about the call it
//! amounts to ([`Kernel::darwin_denied`]).

use super::{Call, Kernel, Post, ServiceCtx, linux_nr};
use crate::abi::Arch;
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::darwin::abi::{self, sys};
use crate::fs::{Attrs, NodeKind, SetTime, flags as inode_flags};
use crate::kernel::{Fd, err, io_errno};
use crate::vcpu::{GuestMemory, Vcpu};

/// Linux `AT_FDCWD`, as a register.
pub(super) const CWD: u64 = abi::LINUX_AT_FDCWD as u64;
/// Linux `AT_SYMLINK_NOFOLLOW`.
pub(super) const NOFOLLOW: u64 = 0x100;
/// Darwin's `MAXPATHLEN`.
pub(super) const MAXPATHLEN: usize = 1024;

/// Where a call's path or attribute name goes in the scratch area (up to
/// [`NAME_ROOM`] bytes), and a second small structure.
pub(super) const SCRATCH_NAME: u64 = 0x100;
pub(super) const NAME_ROOM: usize = 0x700;
pub(super) const SCRATCH_AUX: u64 = 0x800;

/// What a file call's result still needs once its Linux call has
/// succeeded ([`Post::After`]).
#[derive(Debug, Clone, Copy)]
pub(in crate::kernel) enum After {
    /// `TIOCGETA`: a Linux `termios` at `scratch`, Darwin's for `user`.
    Termios { user: u64, scratch: u64 },
    /// `F_GETLK`: a Linux `struct flock` at `scratch`, Darwin's for `user`.
    Flock { user: u64, scratch: u64 },
    /// A process (group) ID Linux wrote at `user` (an `int`): Darwin's.
    PidAt { user: u64 },
    /// `TIOCPTYGNAME`: a pty's number at `scratch`, its slave's path for
    /// `user` (128 bytes).
    PtyName { user: u64, scratch: u64 },
    /// The call answered: `value` (an `int`) for `user`.
    Word { user: u64, value: u32 },
    /// `select`: the three sets Linux answered in at `scratch` (each in
    /// its [`SET_ROOM`](super::select::SET_ROOM)), `bytes` of each for
    /// `user`'s (0: not asked).
    Select {
        user: [u64; 3],
        scratch: u64,
        bytes: u64,
    },
    /// `poll`: `n` Linux `pollfd`s at `scratch`, their `revents` for
    /// `user`'s. The count ready is the call's result.
    Poll { user: u64, scratch: u64, n: u64 },
}

/// What a Linux `struct stat` has no room for: when the node was made,
/// where its filesystem says, and its Darwin flags (`st_flags`: the ones
/// `chflags` kept, with those an inode flag stands for as that now is).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::kernel) struct Extra {
    birth: Option<(u64, u64)>,
    flags: u32,
}

impl Extra {
    pub(in crate::kernel) fn of(a: &Attrs) -> Self {
        Self {
            birth: a.btime.map(|t| (t.sec as u64, u64::from(t.nsec))),
            flags: inode_flags::to_bsd(a.flags, a.bsd_flags),
        }
    }

    /// Into a Darwin `struct stat64`: `st_birthtimespec` (which the
    /// change time stood in for) and `st_flags`.
    pub(in crate::kernel) fn put(self, stat64: &mut [u8]) {
        if let Some((sec, nsec)) = self.birth {
            stat64[80..88].copy_from_slice(&sec.to_le_bytes());
            stat64[88..96].copy_from_slice(&nsec.to_le_bytes());
        }
        stat64[116..120].copy_from_slice(&self.flags.to_le_bytes());
    }
}

/// A Linux `struct stat`, as the VM's handlers write it for its
/// architecture, with what it leaves out ([`Extra`]).
pub(super) struct LinuxStat {
    raw: Vec<u8>,
    x86: bool,
    extra: Extra,
}

impl LinuxStat {
    /// Its size in the task's memory (x86-64's: arm64's is 128).
    pub(super) const LEN: usize = 144;

    pub(super) fn new(arch: Arch, raw: Vec<u8>) -> Self {
        Self {
            raw,
            x86: arch == Arch::X86_64,
            extra: Extra::default(),
        }
    }

    fn with(mut self, extra: Extra) -> Self {
        self.extra = extra;
        self
    }

    /// `(seconds, nanoseconds)` of when it was made: its change time on a
    /// filesystem that doesn't say.
    pub(super) fn birth(&self) -> (u64, u64) {
        self.extra.birth.unwrap_or_else(|| self.time(2))
    }

    /// Its Darwin flags (`st_flags`).
    pub(super) fn flags(&self) -> u32 {
        self.extra.flags
    }

    fn u64(&self, o: usize) -> u64 {
        u64::from_le_bytes(self.raw[o..o + 8].try_into().unwrap())
    }
    fn u32(&self, o: usize) -> u32 {
        u32::from_le_bytes(self.raw[o..o + 4].try_into().unwrap())
    }
    pub(super) fn dev(&self) -> u64 {
        self.u64(0)
    }
    pub(super) fn ino(&self) -> u64 {
        self.u64(8)
    }
    pub(super) fn mode(&self) -> u32 {
        self.u32(if self.x86 { 24 } else { 16 })
    }
    pub(super) fn nlink(&self) -> u32 {
        if self.x86 {
            self.u64(16).min(u64::from(u32::MAX)) as u32
        } else {
            self.u32(20)
        }
    }
    pub(super) fn uid(&self) -> u32 {
        self.u32(if self.x86 { 28 } else { 24 })
    }
    pub(super) fn gid(&self) -> u32 {
        self.u32(if self.x86 { 32 } else { 28 })
    }
    pub(super) fn rdev(&self) -> u64 {
        self.u64(if self.x86 { 40 } else { 32 })
    }
    pub(super) fn size(&self) -> u64 {
        self.u64(48)
    }
    pub(super) fn blksize(&self) -> u32 {
        self.u32(56)
    }
    pub(super) fn blocks(&self) -> u64 {
        self.u64(64)
    }
    /// `(seconds, nanoseconds)` of the access, modification and change
    /// times (0, 1, 2).
    pub(super) fn time(&self, which: usize) -> (u64, u64) {
        let o = 72 + which * 16;
        (self.u64(o), self.u64(o + 8))
    }
    /// The file type bits of its mode (`S_IFMT`).
    pub(super) fn kind(&self) -> u32 {
        self.mode() & 0o170_000
    }
    pub(super) fn is_dir(&self) -> bool {
        self.kind() == 0o040_000
    }
    /// Darwin's `dev_t` for its device.
    pub(super) fn darwin_dev(&self) -> u32 {
        darwin_dev(self.dev())
    }
}

/// A Linux `dev_t` as Darwin's: 8 bits of major over 24 of minor.
pub(super) fn darwin_dev(linux: u64) -> u32 {
    let major = ((linux >> 8) & 0xfff) as u32;
    let minor = ((linux & 0xff) | ((linux >> 12) & 0xfff00)) as u32;
    (major << 24) | (minor & 0xff_ffff)
}

impl Kernel {
    /// Linux call `sys` with `args`, made on a Darwin call's behalf: its
    /// result, Linux-style.
    pub(super) fn darwin_sys(
        &self,
        cx: &mut ServiceCtx,
        sys: Sysno,
        args: [u64; 6],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        self.dispatch(cx, sys, linux_nr(sys), &args, vcpu, mem)
    }

    /// Finish a file call: `(x0, x1, error?)`.
    pub(super) fn darwin_after(after: After, ret: i64, mem: &mut GuestMemory) -> (u64, u64, bool) {
        let efault = (abi::errno::EFAULT, 0, true);
        let done = |ok: bool| if ok { (0, 0, false) } else { efault };
        match after {
            After::Termios { user, scratch } => {
                let Ok(l) = mem.read_vec(scratch, super::termios::LINUX_LEN) else {
                    return efault;
                };
                done(mem.write(user, &super::termios::from_linux(&l)).is_ok())
            }
            After::Flock { user, scratch } => {
                let Ok(l) = mem.read_vec(scratch, 32) else {
                    return efault;
                };
                done(mem.write(user, &super::flock::from_linux(&l)).is_ok())
            }
            After::PidAt { user } => {
                let Ok(pid) = mem.read_u32(user) else {
                    return efault;
                };
                let pid = abi::pid_from_linux(i64::from(pid as i32)) as u32;
                done(mem.write(user, &pid.to_le_bytes()).is_ok())
            }
            After::PtyName { user, scratch } => {
                let Ok(n) = mem.read_u32(scratch) else {
                    return efault;
                };
                let name = format!("{}\0", super::ttyname::path(n as usize));
                done(mem.write(user, name.as_bytes()).is_ok())
            }
            After::Word { user, value } => done(mem.write(user, &value.to_le_bytes()).is_ok()),
            After::Select {
                user,
                scratch,
                bytes,
            } => {
                for (i, set) in user.into_iter().enumerate() {
                    if set == 0 {
                        continue;
                    }
                    let from = scratch + i as u64 * super::select::SET_ROOM;
                    let Ok(bits) = mem.read_vec(from, bytes as usize) else {
                        return efault;
                    };
                    if mem.write(set, &bits).is_err() {
                        return efault;
                    }
                }
                (ret as u64, 0, false)
            }
            After::Poll { user, scratch, n } => {
                let Ok(fds) = mem.read_vec(scratch, n as usize * 8) else {
                    return efault;
                };
                for (i, pfd) in fds.chunks(8).enumerate() {
                    let revents = u16::from_le_bytes([pfd[6], pfd[7]]);
                    let d = super::select::events_from_linux(revents);
                    if mem
                        .write(user + i as u64 * 8 + 6, &d.to_le_bytes())
                        .is_err()
                    {
                        return efault;
                    }
                }
                (ret as u64, 0, false)
            }
        }
    }

    /// The embedder's policy on Linux call `sys`, which a Darwin call that
    /// makes its Linux calls itself amounts to: the call's result if denied.
    pub(super) fn darwin_denied(
        &self,
        cx: &mut ServiceCtx,
        sys: Sysno,
        mem: &mut GuestMemory,
    ) -> Option<Call> {
        if !self.policy.is_active() {
            return None;
        }
        let r = self.policy_check(cx, linux_nr(sys), mem)?;
        Some(Call::done(r, Post::Bsd))
    }

    /// [`Self::darwin_denied`] for each of `calls`, the Linux calls a Darwin
    /// one makes itself (a fork's `clone`, a spawn's file actions, another
    /// task's memory read as `process_vm_readv` would): the result of the
    /// first one the policy refuses (0 if it killed the caller).
    pub(super) fn darwin_policy(
        &self,
        cx: &mut ServiceCtx,
        calls: &[Sysno],
        mem: &mut GuestMemory,
    ) -> Result<(), i64> {
        if !self.policy.is_active() {
            return Ok(());
        }
        for &sys in calls {
            if let Some(r) = self.policy_check(cx, linux_nr(sys), mem) {
                return Err(r);
            }
        }
        Ok(())
    }

    /// The path at `ptr`, NUL-terminated in the scratch area at `at` (for a
    /// Linux call to take): its address there.
    pub(super) fn darwin_put_cstr(
        mem: &mut GuestMemory,
        at: u64,
        bytes: &[u8],
    ) -> Result<u64, Errno> {
        if bytes.len() >= NAME_ROOM {
            return Err(Errno::ENAMETOOLONG);
        }
        let mut c = bytes.to_vec();
        c.push(0);
        mem.write(at, &c).map_err(|_| Errno::EFAULT)?;
        Ok(at)
    }

    /// The node `(dirfd, path)` names — `dirfd` Darwin's (`AT_FDCWD` is -2)
    /// — as an absolute path in the task's mount namespace, its last
    /// component's symlink followed if `follow`. The node may not exist.
    pub(super) fn darwin_abs_at(
        &self,
        cx: &ServiceCtx,
        dirfd: u64,
        path: u64,
        follow: bool,
        mem: &GuestMemory,
    ) -> Result<String, i64> {
        let Ok(raw) = mem.read_cstr(path, MAXPATHLEN + 1) else {
            return Err(err(Errno::EFAULT));
        };
        if raw.is_empty() {
            return Err(err(Errno::ENOENT));
        }
        if raw.len() > MAXPATHLEN {
            return Err(err(Errno::ENAMETOOLONG));
        }
        let rel = String::from_utf8_lossy(&raw).into_owned();
        let dirfd = abi::dirfd(dirfd) as i64;
        let mut vfs = self.vfs_for(cx);
        self.lookup_at(&mut vfs, cx, dirfd, &rel, follow)
    }

    /// The path descriptor `fd` was opened by (a file or directory), in the
    /// task's mount namespace: `EBADF` for none, `None` for one with no
    /// file behind it (a pipe, a socket, a terminal).
    pub(super) fn darwin_fd_abs(cx: &ServiceCtx, fd: u64) -> Result<Option<String>, i64> {
        match cx.cur.fds.get(fd as i32) {
            None => Err(err(Errno::EBADF)),
            Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => Ok(Some(path.to_string())),
            Some(_) => Ok(None),
        }
    }

    /// `fstatat(dirfd, path, flags)` — Linux's arguments — or `fstat(fd)`
    /// (`path` 0) into the scratch area at `at`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn darwin_lstat(
        &self,
        cx: &mut ServiceCtx,
        dirfd: u64,
        path: u64,
        flags: u64,
        at: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<LinuxStat, i64> {
        let r = if path == 0 {
            self.darwin_sys(cx, Sysno::Fstat, [dirfd, at, 0, 0, 0, 0], vcpu, mem)
        } else {
            let a = [dirfd, path, at, flags, 0, 0];
            self.darwin_sys(cx, Sysno::Newfstatat, a, vcpu, mem)
        };
        if super::is_err(r) {
            return Err(r);
        }
        let extra = self
            .darwin_node(cx, dirfd, path, flags, mem)
            .map_or_else(|_| Extra::default(), |(a, _)| Extra::of(&a));
        mem.read_vec(at, LinuxStat::LEN)
            .map(|raw| LinuxStat::new(self.arch, raw).with(extra))
            .map_err(|_| err(Errno::EFAULT))
    }

    /// The node `fstatat(dirfd, path, flags)` — Linux's arguments — or
    /// `fstat(dirfd)` (`path` 0) describes, as the filesystem has it, and
    /// the path it was found at (none for a pipe, a socket, a terminal).
    pub(in crate::kernel) fn darwin_node(
        &self,
        cx: &ServiceCtx,
        dirfd: u64,
        path: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> Result<(Attrs, Option<String>), i64> {
        let mut vfs = self.vfs_for(cx);
        if path == 0 {
            let abs = Self::darwin_fd_abs(cx, dirfd)?;
            self.fd_attrs(&mut vfs, cx, dirfd as i32).map(|a| (a, abs))
        } else {
            self.stat_at_path(&mut vfs, cx, dirfd as i64, path, flags & NOFOLLOW, mem)
        }
    }
}

/// Calls the name table lacks: `fsetattrlist`, `chmod_extended` and
/// `fchmod_extended`, `stat64_extended` and its kin, `open_dprotected_np`, `guarded_pwrite_np`, `guarded_writev_np`,
/// `setattrlistat`.
const FSETATTRLIST: u64 = 229;
const OPEN_DPROTECTED_NP: u64 = 216;
const CHMOD_EXTENDED: u64 = 282;
const FCHMOD_EXTENDED: u64 = 283;
const STAT64_EXTENDED: u64 = 341;
const LSTAT64_EXTENDED: u64 = 342;
const FSTAT64_EXTENDED: u64 = 343;
const GUARDED_PWRITE_NP: u64 = 486;
const GUARDED_WRITEV_NP: u64 = 487;
const SETATTRLISTAT: u64 = 524;

/// `RENAME_SECLUDE`, `RENAME_SWAP`, `RENAME_EXCL`: `renameatx_np`'s flags.
const RENAME_SWAP: u64 = 0x2;
const RENAME_EXCL: u64 = 0x4;
/// `O_CLOEXEC`, Darwin's.
const O_CLOEXEC: u64 = 0x0100_0000;
/// `GUARD_CLOSE`, `GUARD_DUP`, `GUARD_SOCKET_IPC`, `GUARD_FILEPORT`,
/// `GUARD_WRITE`: what a guarded descriptor may not have done to it.
const GUARD_DUP: u64 = 0x2;
const GUARD_ALL: u64 = 0x1f;
/// `CLONE_NOFOLLOW`, `CLONE_NOOWNERCOPY`, `CLONE_ACL`.
const CLONE_FLAGS: u64 = 0x7;
const CLONE_NOFOLLOW: u64 = 0x1;
const CLONE_NOOWNERCOPY: u64 = 0x2;
/// Darwin's `O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC`: how a
/// clone's file is made.
const O_CLONE_TO: u64 = 0x1 | 0x200 | 0x800 | 0x100 | O_CLOEXEC;
/// How much of a file a clone copies at a time.
const CLONE_CHUNK: u64 = 1 << 20;

/// What `pathconf` is asked of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConfNode {
    /// A file, a directory, a symlink.
    File,
    /// A character or block device (a terminal among them).
    Device,
    /// A pipe or a socket.
    Stream,
}

/// `pathconf` variable `name` of a `node`: what an APFS volume, a `devfs`
/// node and a pipe answer on a Mac, but where nixvm's filesystems differ —
/// names are case-sensitive, there are no ACLs, a file's size is 64 bits
/// and an extended attribute's at most 64 KiB.
#[allow(clippy::match_same_arms)] // one arm per name, or group of names
fn pathconf(node: ConfNode, name: u64) -> Option<i64> {
    // _PC_PIPE_BUF.
    if name == 6 {
        return Some(512);
    }
    let v = match (node, name) {
        (ConfNode::Stream, _) => return None,
        // LINK_MAX.
        (_, 1) => 32767,
        // MAX_CANON, MAX_INPUT, VDISABLE: a terminal's.
        (ConfNode::Device, 2 | 3) => 1024,
        (ConfNode::Device, 9) => 255,
        // NAME_MAX, NAME_CHARS_MAX, SYMLINK_MAX.
        (ConfNode::File, 4 | 10) | (_, 24) => 255,
        // PATH_MAX.
        (ConfNode::File, 5) => 1024,
        // CHOWN_RESTRICTED, NO_TRUNC.
        (_, 7) | (ConfNode::File, 8) => 200_112,
        // CASE_SENSITIVE, CASE_PRESERVING.
        (ConfNode::File, 11 | 12) => 1,
        // EXTENDED_SECURITY_NP, AUTH_OPAQUE_NP, PRIO_IO, SYNC_IO.
        (_, 13 | 14 | 19 | 25) => 0,
        // 2_SYMLINKS, ASYNC_IO.
        (_, 15 | 17) => 1,
        // ALLOC_SIZE_MIN, MIN_HOLE_SIZE.
        (ConfNode::File, 16 | 27) => 4096,
        (ConfNode::Device, 16) => 1,
        // FILESIZEBITS.
        (ConfNode::File, 18) => 64,
        // REC_INCR_XFER_SIZE, REC_MIN_XFER_SIZE, REC_XFER_ALIGN.
        (_, 20 | 22 | 23) => 4096,
        // REC_MAX_XFER_SIZE.
        (_, 21) => 65536,
        // XATTR_SIZE_BITS.
        (ConfNode::File, 26) => 17,
        (ConfNode::Device, 26) => 31,
        _ => return None,
    };
    Some(v)
}

/// A Darwin `dev_t` (8 bits of major over 24 of minor) as Linux's.
fn linux_dev(darwin: u64) -> u64 {
    let (major, minor) = ((darwin >> 24) & 0xff, darwin & 0xff_ffff);
    (minor & 0xff) | (major << 8) | ((minor & !0xff) << 12)
}

impl Kernel {
    /// The file calls of `docs/darwin.md`'s "Files and structs": `None`
    /// for a call that isn't one.
    #[allow(clippy::too_many_lines)] // a flat syscall table
    pub(super) fn darwin_file_call(
        &self,
        cx: &mut ServiceCtx,
        nr: u64,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<Call> {
        use super::setattr::Target;
        let int = super::bsd::int;
        let cwd = Self::darwin_cwd_target;
        Some(match nr {
            sys::STATFS64 => self.darwin_statfs(cx, false, a, vcpu, mem),
            sys::FSTATFS64 => self.darwin_statfs(cx, true, a, vcpu, mem),
            sys::GETFSSTAT64 => self.darwin_getfsstat(cx, a, vcpu, mem),
            sys::GETXATTR => self.darwin_getxattr(cx, false, a, vcpu, mem),
            sys::FGETXATTR => self.darwin_getxattr(cx, true, a, vcpu, mem),
            sys::SETXATTR => self.darwin_setxattr(cx, false, a, vcpu, mem),
            sys::FSETXATTR => self.darwin_setxattr(cx, true, a, vcpu, mem),
            sys::REMOVEXATTR => self.darwin_removexattr(cx, false, a, vcpu, mem),
            sys::FREMOVEXATTR => self.darwin_removexattr(cx, true, a, vcpu, mem),
            sys::LISTXATTR => self.darwin_listxattr(cx, false, a, vcpu, mem),
            sys::FLISTXATTR => self.darwin_listxattr(cx, true, a, vcpu, mem),
            sys::PATHCONF => self.darwin_pathconf(cx, false, a, vcpu, mem),
            sys::FPATHCONF => self.darwin_pathconf(cx, true, a, vcpu, mem),
            sys::UTIMES => self.darwin_utimes(cx, cwd(a[0]), a[1], vcpu, mem),
            sys::FUTIMES => self.darwin_utimes(cx, Target::Fd(int(a[0])), a[1], vcpu, mem),
            sys::SETATTRLIST => {
                self.darwin_setattrlist(cx, cwd(a[0]), [a[1], a[2], a[3], a[4]], vcpu, mem)
            }
            FSETATTRLIST => {
                let t = Target::Fd(int(a[0]));
                self.darwin_setattrlist(cx, t, [a[1], a[2], a[3], a[4]], vcpu, mem)
            }
            SETATTRLISTAT => {
                let t = Self::darwin_path_target(a[0], a[1]);
                self.darwin_setattrlist(cx, t, [a[2], a[3], a[4], a[5]], vcpu, mem)
            }
            sys::CHFLAGS => self.darwin_chflags(cx, cwd(a[0]), a[1], vcpu, mem),
            sys::FCHFLAGS => self.darwin_chflags(cx, Target::Fd(int(a[0])), a[1], vcpu, mem),
            sys::GETATTRLIST => {
                let at = [CWD, a[0], a[1], a[2], a[3], a[4]];
                self.darwin_getattrlist(cx, false, at, vcpu, mem)
            }
            sys::FGETATTRLIST => {
                let at = [int(a[0]), 0, a[1], a[2], a[3], a[4]];
                self.darwin_getattrlist(cx, true, at, vcpu, mem)
            }
            sys::GETATTRLISTAT => {
                let at = [abi::dirfd(a[0]), a[1], a[2], a[3], a[4], a[5]];
                self.darwin_getattrlist(cx, false, at, vcpu, mem)
            }
            sys::GETATTRLISTBULK => self.darwin_getattrlistbulk(cx, a, vcpu, mem),
            sys::CLONEFILEAT => {
                let from = (abi::dirfd(a[0]), a[1]);
                self.darwin_clonefile(cx, from, (abi::dirfd(a[2]), a[3]), a[4], vcpu, mem)
            }
            sys::FCLONEFILEAT => {
                let from = (int(a[0]), 0);
                self.darwin_clonefile(cx, from, (abi::dirfd(a[1]), a[2]), a[3], vcpu, mem)
            }
            sys::RENAMEATX_NP => {
                // RENAME_SWAP is Linux's RENAME_EXCHANGE (2), RENAME_EXCL
                // its RENAME_NOREPLACE (1).
                let flags = match a[4] & 0xffff_ffff {
                    0 => 0,
                    RENAME_SWAP => 2,
                    RENAME_EXCL => 1,
                    f if f & !(RENAME_SWAP | RENAME_EXCL) == 0 => {
                        return Some(Call::fail(Errno::EINVAL));
                    }
                    f => {
                        // RENAME_SECLUDE, RENAME_NOFOLLOW_ANY and the like.
                        self.note_unsupported("Darwin renameatx_np flags", f);
                        return Some(Call::fail(Errno::EINVAL));
                    }
                };
                Call::linux(
                    Sysno::Renameat2,
                    [abi::dirfd(a[0]), a[1], abi::dirfd(a[2]), a[3], flags, 0],
                    Post::Zero,
                )
            }
            // open_dprotected_np(path, flags, class, dpflags, mode): the
            // protection class is a Mac's volume encryption's; files here
            // have none, as on a volume without it. Raw-encrypted opens
            // (dpflags) can't be.
            OPEN_DPROTECTED_NP => {
                if a[3] & 0xffff_ffff != 0 {
                    self.note_unsupported("Darwin open_dprotected_np flags", a[3]);
                    return Some(Call::fail(Errno::EINVAL));
                }
                let flags = abi::open_flags(self.arch, a[1]);
                Call::linux(
                    Sysno::Openat,
                    [CWD, a[0], flags, a[4] & 0o7777, 0, 0],
                    Post::Bsd,
                )
            }
            // guarded_open_np(path, guard *, guardflags, flags, mode): a
            // descriptor only its guard's holder may close or duplicate.
            // It is opened and closed as asked; the guard isn't enforced
            // (a Mac ends a process that breaks one).
            sys::GUARDED_OPEN_NP => {
                let guard = mem.read_u64(a[1]).unwrap_or(0);
                if a[3] & O_CLOEXEC == 0
                    || a[2] & GUARD_DUP == 0
                    || a[2] & !GUARD_ALL != 0
                    || guard == 0
                {
                    return Some(Call::fail(Errno::EINVAL));
                }
                let flags = abi::open_flags(self.arch, a[3]);
                Call::linux(
                    Sysno::Openat,
                    [CWD, a[0], flags, a[4] & 0o7777, 0, 0],
                    Post::Bsd,
                )
            }
            sys::GUARDED_CLOSE_NP => match mem.read_u64(a[1]) {
                Ok(_) => Call::linux(Sysno::Close, [int(a[0]), 0, 0, 0, 0, 0], Post::Bsd),
                Err(_) => Call::fail(Errno::EFAULT),
            },
            sys::GUARDED_WRITE_NP => {
                Call::linux(Sysno::Write, [int(a[0]), a[2], a[3], 0, 0, 0], Post::Bsd)
            }
            GUARDED_PWRITE_NP => Call::linux(
                Sysno::Pwrite64,
                [int(a[0]), a[2], a[3], a[4], 0, 0],
                Post::Bsd,
            ),
            GUARDED_WRITEV_NP => {
                Call::linux(Sysno::Writev, [int(a[0]), a[2], a[3], 0, 0, 0], Post::Bsd)
            }
            sys::FSGETPATH => self.darwin_fsgetpath(cx, a, mem),
            // stat with the file's ACL: none here — its size reads 0.
            STAT64_EXTENDED | LSTAT64_EXTENDED | FSTAT64_EXTENDED => {
                if a[3] != 0 && mem.write_u64(a[3], 0).is_err() {
                    return Some(Call::fail(Errno::EFAULT));
                }
                match nr {
                    STAT64_EXTENDED => {
                        self.darwin_stat(cx, Sysno::Newfstatat, [CWD, a[0], 0, 0], a[1], vcpu, mem)
                    }
                    LSTAT64_EXTENDED => self.darwin_stat(
                        cx,
                        Sysno::Newfstatat,
                        [CWD, a[0], 0, NOFOLLOW],
                        a[1],
                        vcpu,
                        mem,
                    ),
                    _ => self.darwin_stat(cx, Sysno::Fstat, [int(a[0]), 0, 0, 0], a[1], vcpu, mem),
                }
            }
            // gettid(uid *, gid *): the identity a thread has assumed
            // (settid) — none has, here.
            sys::GETTID => Call::fail(Errno::ESRCH),
            CHMOD_EXTENDED => {
                self.darwin_chmod_extended(cx, cwd(a[0]), [a[1], a[2], a[3], a[4]], vcpu, mem)
            }
            FCHMOD_EXTENDED => {
                let fd = Target::Fd(int(a[0]));
                self.darwin_chmod_extended(cx, fd, [a[1], a[2], a[3], a[4]], vcpu, mem)
            }
            sys::MKFIFO => Call::linux(
                Sysno::Mknodat,
                [CWD, a[0], 0o010_000 | (a[1] & 0o7777), 0, 0, 0],
                Post::Zero,
            ),
            sys::MKNOD => Call::linux(
                Sysno::Mknodat,
                [CWD, a[0], a[1] & 0o177_777, linux_dev(a[2]), 0, 0],
                Post::Zero,
            ),
            _ => return None,
        })
    }

    /// `pathconf(path, name)` and `fpathconf(fd, name)` (`by_fd`).
    fn darwin_pathconf(
        &self,
        cx: &mut ServiceCtx,
        by_fd: bool,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let at = s + SCRATCH_AUX;
        let st = if by_fd {
            self.darwin_lstat(cx, super::bsd::int(a[0]), 0, 0, at, vcpu, mem)
        } else {
            self.darwin_lstat(cx, CWD, a[0], 0, at, vcpu, mem)
        };
        let st = match st {
            Ok(st) => st,
            Err(e) => return Call::done(e, Post::Bsd),
        };
        let node = match st.kind() {
            0o020_000 | 0o060_000 => ConfNode::Device,
            0o010_000 | 0o140_000 => ConfNode::Stream,
            _ => ConfNode::File,
        };
        match pathconf(node, a[1] & 0xffff_ffff) {
            Some(v) => Call::done(v, Post::Bsd),
            None => Call::fail(Errno::EINVAL),
        }
    }

    /// `clonefileat(src_dirfd, src, dst_dirfd, dst, flags)` and
    /// `fclonefileat(srcfd, …)` (`from.1` 0): a new file with the
    /// source's contents and attributes, which on a Mac shares its blocks
    /// until one of the two is written.
    ///
    /// None of nixvm's filesystems shares blocks, so the clone is a copy:
    /// a new inode holding the same bytes, with the source's mode (less
    /// its set-id bits, as XNU clears them), its owner if root asks and
    /// `CLONE_NOOWNERCOPY` doesn't say otherwise (the caller's if not),
    /// its access and modification times, its flags and its extended
    /// attributes (those the caller could set: no system flags but
    /// root's, no file capabilities without `CAP_SETFCAP`, no `trusted.*`
    /// or other `security.*` without `CAP_SYS_ADMIN`) — everything a program can see of a clone but the disk
    /// space it saves. A file or, with `CLONE_NOFOLLOW`, a symbolic link;
    /// a directory's tree is not cloned (`ENOTSUP`, counted). `EEXIST` if
    /// the name is taken, `EXDEV` across volumes, as on a Mac.
    fn darwin_clonefile(
        &self,
        cx: &mut ServiceCtx,
        from: (u64, u64),
        to: (u64, u64),
        flags: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        if flags & !CLONE_FLAGS != 0 {
            return Call::fail(Errno::EINVAL);
        }
        if let Some(denied) = self.darwin_denied(cx, Sysno::CopyFileRange, mem) {
            return denied;
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        // CLONE_NOFOLLOW: a symlink is itself the source.
        let nofollow = if flags & CLONE_NOFOLLOW != 0 {
            NOFOLLOW
        } else {
            0
        };
        let (src, src_abs) = match self.darwin_node(cx, from.0, from.1, nofollow, mem) {
            Ok((a, Some(abs))) => (a, abs),
            Ok((_, None)) => return Call::fail(Errno::EINVAL),
            Err(e) => return Call::done(e, Post::Bsd),
        };
        match self.darwin_node(cx, to.0, to.1, NOFOLLOW, mem) {
            Ok(_) => return Call::fail(Errno::EEXIST),
            Err(e) if e == err(Errno::ENOENT) => {}
            Err(e) => return Call::done(e, Post::Bsd),
        }
        // The Linux calls the clone is made of, each the embedder's policy's
        // to refuse before anything is made: the copy (or the link), taking
        // it away again, and its attributes.
        let make: &[Sysno] = match src.kind {
            NodeKind::File => &[Sysno::Openat, Sysno::Sendfile],
            NodeKind::Symlink => &[Sysno::Symlinkat],
            _ => &[],
        };
        let attrs = [
            Sysno::Unlinkat,
            Sysno::Fchownat,
            Sysno::Fchmodat,
            Sysno::Setxattr,
            Sysno::Utimensat,
        ];
        if let Err(r) = self.darwin_policy(cx, make, mem) {
            return Call::done(r, Post::Bsd);
        }
        if let Err(r) = self.darwin_policy(cx, &attrs, mem) {
            return Call::done(r, Post::Bsd);
        }
        let made = match src.kind {
            NodeKind::File => self.darwin_clone_file(cx, from, to, s, vcpu, mem),
            NodeKind::Symlink => {
                let target = self.vfs_for(cx).readlink(&src_abs);
                match target {
                    Ok(t) if t.len() < NAME_ROOM => {
                        let mut bytes = t.into_bytes();
                        bytes.push(0);
                        if mem.write(s + SCRATCH_NAME, &bytes).is_err() {
                            return Call::fail(Errno::EFAULT);
                        }
                        let a = [s + SCRATCH_NAME, to.0, to.1, 0, 0, 0];
                        self.darwin_sys(cx, Sysno::Symlinkat, a, vcpu, mem)
                    }
                    Ok(_) => err(Errno::ENAMETOOLONG),
                    Err(e) => io_errno(&e),
                }
            }
            NodeKind::Dir => {
                self.note_unsupported("Darwin clonefile of a directory", flags);
                err(Errno::EOPNOTSUPP)
            }
            _ => err(Errno::EINVAL),
        };
        if super::is_err(made) {
            return Call::done(made, Post::Bsd);
        }
        // The clone is there: give it what the source has, and take it
        // away again if it turns out to be on another volume.
        let Ok((dst, Some(dst_abs))) = self.darwin_node(cx, to.0, to.1, NOFOLLOW, mem) else {
            return Call::done(0, Post::Bsd);
        };
        if dst.dev != src.dev {
            self.darwin_sys(cx, Sysno::Unlinkat, [to.0, to.1, 0, 0, 0, 0], vcpu, mem);
            return Call::fail(Errno::EXDEV);
        }
        let own = cx.cur.creds.euid == 0 && flags & CLONE_NOOWNERCOPY == 0;
        let mut vfs = self.vfs_for(cx);
        if own {
            let _ = vfs.set_owner(&dst_abs, Some(src.uid), Some(src.gid));
        }
        if src.kind == NodeKind::File {
            let _ = vfs.set_mode(&dst_abs, src.mode & 0o1777);
        }
        // The attributes the caller could set itself: a file's
        // capabilities take CAP_SETFCAP, `trusted.*` CAP_SYS_ADMIN.
        let setfcap = Self::capable(cx, crate::kernel::caps::CAP_SETFCAP);
        let admin = Self::capable(cx, crate::kernel::caps::CAP_SYS_ADMIN);
        for name in vfs.listxattr(&src_abs).unwrap_or_default() {
            if !clone_copies_xattr(&name, setfcap, admin) {
                continue;
            }
            if let Ok(value) = vfs.getxattr(&src_abs, &name) {
                let _ = vfs.setxattr(&dst_abs, &name, &value);
            }
        }
        let _ = vfs.set_times(&dst_abs, SetTime::at(src.atime), SetTime::at(src.mtime));
        // Last: an immutable clone takes no more changes. The system's
        // flags (`SF_*`) are root's to set, as `chflags` has it.
        let (inode, bsd) = clone_flags(src.flags, src.bsd_flags, cx.cur.creds.euid == 0);
        if inode != 0 || bsd != 0 {
            let _ = vfs.set_flags(&dst_abs, inode, Some(bsd));
        }
        Call::done(0, Post::Bsd)
    }

    /// The file part of a clone: `to` made anew (never over a name that
    /// is there) and filled with the bytes of `from` (a path, or the
    /// descriptor `from.0` when `from.1` is 0, whose position stays where
    /// it is). 0, or the error, with nothing left behind.
    fn darwin_clone_file(
        &self,
        cx: &mut ServiceCtx,
        from: (u64, u64),
        to: (u64, u64),
        scratch: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        let close = |k: &Self, cx: &mut ServiceCtx, fd: i64, vcpu: &mut dyn Vcpu, mem: &mut _| {
            k.darwin_sys(cx, Sysno::Close, [fd as u64, 0, 0, 0, 0, 0], vcpu, mem);
        };
        let src = if from.1 == 0 {
            from.0 as i64
        } else {
            let how = abi::open_flags(self.arch, O_CLOEXEC);
            let a = [from.0, from.1, how, 0, 0, 0];
            let fd = self.darwin_sys(cx, Sysno::Openat, a, vcpu, mem);
            if super::is_err(fd) {
                return fd;
            }
            fd
        };
        let how = abi::open_flags(self.arch, O_CLONE_TO);
        let dst = self.darwin_sys(cx, Sysno::Openat, [to.0, to.1, how, 0o600, 0, 0], vcpu, mem);
        let mut r = dst;
        if !super::is_err(dst) {
            // sendfile from an offset of its own, so that a descriptor's
            // position isn't moved.
            let at = scratch + SCRATCH_AUX;
            r = if mem.write(at, &0u64.to_le_bytes()).is_ok() {
                loop {
                    let a = [dst as u64, src as u64, at, CLONE_CHUNK, 0, 0];
                    let n = self.darwin_sys(cx, Sysno::Sendfile, a, vcpu, mem);
                    if n <= 0 {
                        break n;
                    }
                }
            } else {
                err(Errno::EFAULT)
            };
            close(self, cx, dst, vcpu, mem);
            if super::is_err(r) {
                self.darwin_sys(cx, Sysno::Unlinkat, [to.0, to.1, 0, 0, 0, 0], vcpu, mem);
            }
        }
        if from.1 != 0 {
            close(self, cx, src, vcpu, mem);
        }
        r
    }

    /// `fsgetpath(buf, size, fsid *, objid)`: the path of file `objid` on
    /// volume `fsid`, and its length with the NUL.
    ///
    /// nixvm's filesystems don't find a file by number. What the task
    /// could have the number of from a path it still holds is found: its
    /// program, its working and root directories, its open files, the
    /// mounts' roots. Anything else is a volume's that can't say
    /// (`ENOTSUP`).
    fn darwin_fsgetpath(&self, cx: &mut ServiceCtx, a: [u64; 8], mem: &mut GuestMemory) -> Call {
        let (Ok(dev), Ok(_kind)) = (mem.read_u32(a[2]), mem.read_u32(a[2] + 4)) else {
            return Call::fail(Errno::EFAULT);
        };
        let mut held: Vec<String> = vec![
            cx.cur.exe.clone(),
            cx.cur.cwd.to_string(),
            cx.cur.root.to_string(),
        ];
        for (_, fd) in cx.cur.fds.iter() {
            if let Fd::File { path, .. } | Fd::Dir { path, .. } = fd {
                held.push(path.to_string());
            }
        }
        let found = {
            let mut vfs = self.vfs_for(cx);
            let root = cx.cur.root.to_string();
            held.extend(
                vfs.listing()
                    .into_iter()
                    .map(|e| Self::under_root(&root, &e.point)),
            );
            held.into_iter().find(|p| {
                vfs.stat(p)
                    .is_some_and(|at| darwin_dev(at.dev) == dev && at.inode == a[3])
            })
        };
        let Some(abs) = found else {
            return Call::fail(Errno::EOPNOTSUPP);
        };
        let mut path = Self::as_seen_from_root(cx, &abs).into_bytes();
        path.push(0);
        if path.len() > a[1] as usize {
            return Call::fail(Errno::ENOSPC);
        }
        if mem.write(a[0], &path).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(path.len() as i64, Post::Bsd)
    }
}

/// Whether a clone gets the source's extended attribute `name`: one in
/// `user.*` or an ACL, which the clone's owner may set; a file's
/// capabilities if the caller holds `CAP_SETFCAP` (`setfcap`); any other
/// (`trusted.*`, `security.*`) if it holds `CAP_SYS_ADMIN` (`admin`).
fn clone_copies_xattr(name: &str, setfcap: bool, admin: bool) -> bool {
    if name.starts_with("user.")
        || matches!(name, "system.posix_acl_access" | "system.posix_acl_default")
    {
        true
    } else if name == "security.capability" {
        setfcap
    } else {
        admin
    }
}

/// The inode and BSD flags a clone gets of a source's `(inode, bsd)`:
/// all of them for root; for anyone else, none of the system's (`SF_*`,
/// and so no `SF_IMMUTABLE` or `SF_APPEND` in the inode's either).
fn clone_flags(inode: u32, bsd: u32, root: bool) -> (u32, u32) {
    /// The system's flags (`SF_SETTABLE`).
    const SF_ALL: u32 = 0xffff_0000;
    if root {
        return (inode, bsd);
    }
    let theirs = inode_flags::to_bsd(inode, bsd) & !SF_ALL;
    let keep = inode & !(inode_flags::IMMUTABLE | inode_flags::APPEND | inode_flags::NODUMP);
    (keep | inode_flags::from_bsd(theirs), theirs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clone_gets_only_the_attributes_and_flags_its_maker_may_set() {
        assert!(clone_copies_xattr(
            "user.com.apple.quarantine",
            false,
            false
        ));
        assert!(clone_copies_xattr("system.posix_acl_access", false, false));
        assert!(!clone_copies_xattr("security.capability", false, true));
        assert!(clone_copies_xattr("security.capability", true, false));
        assert!(!clone_copies_xattr("trusted.overlay.opaque", true, false));
        assert!(!clone_copies_xattr("security.selinux", true, false));
        assert!(clone_copies_xattr("trusted.overlay.opaque", false, true));
        // SF_IMMUTABLE (0x2_0000) with UF_HIDDEN (0x8000): root keeps both,
        // anyone else the user's alone, and no immutable inode.
        let (inode, bsd) = (inode_flags::IMMUTABLE, 0x8000);
        let full = inode_flags::to_bsd(inode, bsd);
        assert_ne!(full & 0x2_0000, 0);
        assert_eq!(clone_flags(inode, bsd, true), (inode, bsd));
        let (i, b) = clone_flags(inode, bsd, false);
        assert_eq!(i & inode_flags::IMMUTABLE, 0);
        assert_eq!(inode_flags::to_bsd(i, b) & 0xffff_0000, 0);
        assert_ne!(inode_flags::to_bsd(i, b) & 0x8000, 0);
        // UF_IMMUTABLE (2) is the owner's: it stays.
        let (i, _) = clone_flags(inode_flags::from_bsd(2), 2, false);
        assert_ne!(i & inode_flags::IMMUTABLE, 0);
    }

    #[test]
    fn the_linux_calls_a_darwin_call_makes_itself_go_by_the_policy() {
        let mut mounts = crate::fs::MountTable::new();
        mounts.mount("/", Box::new(crate::fs::TmpFs::new()));
        let mut k = Kernel::new(Arch::Aarch64, mounts);
        let mut cx = ServiceCtx::for_test();
        let mut mem = GuestMemory::new(0x1_0000, 0x1_0000);
        // No policy: nothing asked.
        assert_eq!(k.darwin_policy(&mut cx, &[Sysno::Clone], &mut mem), Ok(()));
        let policy = crate::policy::SyscallPolicy::parse("clone,process_vm_writev:EACCES").unwrap();
        k.set_syscall_policy(&policy);
        let calls = [Sysno::Openat, Sysno::ProcessVmReadv];
        assert_eq!(k.darwin_policy(&mut cx, &calls, &mut mem), Ok(()));
        // The first refused of them answers.
        let calls = [Sysno::Openat, Sysno::Clone, Sysno::ProcessVmWritev];
        let r = k.darwin_policy(&mut cx, &calls, &mut mem);
        assert_eq!(r, Err(err(Errno::EPERM)));
        let r = k.darwin_policy(&mut cx, &[Sysno::ProcessVmWritev], &mut mem);
        assert_eq!(r, Err(err(Errno::EACCES)));
        assert_eq!(k.denials().len(), 2);
    }

    #[test]
    fn a_linux_device_number_becomes_darwins() {
        // major 8, minor 1 (sda1).
        assert_eq!(darwin_dev(0x801), (8 << 24) | 1);
        // A minor past 8 bits keeps its high part.
        assert_eq!(darwin_dev((1 << 20) | 0x105), (1 << 24) | 0x105);
    }

    #[test]
    fn pathconf_answers_by_kind_of_node() {
        assert_eq!(pathconf(ConfNode::File, 4), Some(255));
        assert_eq!(pathconf(ConfNode::File, 5), Some(1024));
        assert_eq!(pathconf(ConfNode::File, 11), Some(1), "case-sensitive");
        // A terminal's limits are a device's only; a pipe has its buffer.
        assert_eq!(pathconf(ConfNode::File, 2), None);
        assert_eq!(pathconf(ConfNode::Device, 2), Some(1024));
        assert_eq!(pathconf(ConfNode::Device, 9), Some(255));
        assert_eq!(pathconf(ConfNode::Device, 4), None);
        assert_eq!(pathconf(ConfNode::Stream, 6), Some(512));
        assert_eq!(pathconf(ConfNode::Stream, 1), None);
        assert_eq!(pathconf(ConfNode::File, 28), None);
    }

    #[test]
    fn a_darwin_device_number_becomes_linuxs() {
        assert_eq!(linux_dev((8 << 24) | 1), 0x801);
        assert_eq!(darwin_dev(linux_dev((1 << 24) | 0x105)), (1 << 24) | 0x105);
    }

    #[test]
    fn a_linux_stat_is_read_by_field() {
        let mut b = vec![0u8; LinuxStat::LEN];
        b[16..20].copy_from_slice(&0o040_755u32.to_le_bytes());
        b[48..56].copy_from_slice(&9u64.to_le_bytes());
        b[88..96].copy_from_slice(&77u64.to_le_bytes());
        let st = LinuxStat::new(Arch::Aarch64, b.clone());
        assert!(st.is_dir());
        assert_eq!(st.size(), 9);
        assert_eq!(st.time(1), (77, 0));
        // x86-64 keeps the link count before the mode.
        b[24..28].copy_from_slice(&0o100_600u32.to_le_bytes());
        b[16..24].copy_from_slice(&3u64.to_le_bytes());
        let st = LinuxStat::new(Arch::X86_64, b);
        assert_eq!((st.kind(), st.nlink()), (0o100_000, 3));
    }
}
