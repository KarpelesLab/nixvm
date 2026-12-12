//! Discretionary access control: whether a task may read, write, execute or
//! search a file, as Linux's `generic_permission` decides it.
//!
//! A file's owner gets its owner bits, a member of its group the group bits,
//! anyone else the other bits (`acl_permission_check`; there are no POSIX ACLs
//! here). The ids that count are the task's filesystem ids and supplementary
//! groups — `access` swaps in the real ids — and privilege comes from
//! capabilities alone: `CAP_DAC_READ_SEARCH` reads any file and searches any
//! directory, `CAP_DAC_OVERRIDE` writes anything and executes a file with an
//! execute bit, and either counts in a user namespace only for a file whose
//! owner and group are mapped there (`capable_wrt_inode_uidgid`).
//!
//! The path calls are checked before they run ([`Kernel::dac_gate`]): search
//! permission on every directory a lookup passes through, then what the call
//! does — `may_open`, `may_create`, `may_delete` with its sticky-directory
//! rule, `rename`'s, `link`'s protected hardlinks. A task that holds
//! `CAP_DAC_OVERRIDE`, `CAP_DAC_READ_SEARCH` and `CAP_FOWNER` in the initial
//! user namespace (root, as the VM starts) passes every one of those, so it
//! skips them without a look at the filesystem; only `execve`'s need of an
//! execute bit and `access(X_OK)` apply to it. Calls on a file already open
//! (and `O_PATH` opens) are not checked again, as on Linux.
//!
//! The synthetic filesystems — `/proc`, `/sys`, `/dev`, cgroups — enforce
//! their own rules (their nodes don't carry the owners Linux gives them), so
//! only the search permission of their directories applies there.

use std::borrow::Cow;
use std::sync::Mutex;

use super::caps::{CAP_DAC_OVERRIDE, CAP_DAC_READ_SEARCH, CAP_FOWNER};
use super::userns::{IdKind, OVERFLOW_ID, UserNamespaces};
use super::{AT_FDCWD, Fd, Kernel, ServiceCtx, err, read_path};
use crate::abi::Arch;
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::fs::{Attrs, MountTable, NodeKind};
use crate::vcpu::GuestMemory;

/// Execute a file, search a directory (`MAY_EXEC`).
pub(super) const MAY_EXEC: u32 = 1;
/// `MAY_WRITE`.
pub(super) const MAY_WRITE: u32 = 2;
/// `MAY_READ`.
pub(super) const MAY_READ: u32 = 4;

const S_ISUID: u32 = 0o4000;
const S_ISGID: u32 = 0o2000;
const S_ISVTX: u32 = 0o1000;
const S_IXGRP: u32 = 0o010;

/// The capabilities that pass every check here but `execve`'s.
const DAC_CAPS: u64 = 1 << CAP_DAC_OVERRIDE | 1 << CAP_DAC_READ_SEARCH | 1 << CAP_FOWNER;

/// Who a permission check is for: ids as the VM knows them (the initial
/// namespace's), effective capabilities, and the user namespace they're in.
pub(super) struct Who<'a> {
    uid: u32,
    gid: u32,
    groups: Cow<'a, [u32]>,
    caps: u64,
    ns: u32,
    users: &'a Mutex<UserNamespaces>,
}

impl Who<'_> {
    /// Privileged enough that only an execute bit is ever asked of it.
    pub(super) fn exempt(&self) -> bool {
        self.ns == 0 && self.caps & DAC_CAPS == DAC_CAPS
    }

    fn in_group(&self, gid: u32) -> bool {
        self.gid == gid || self.groups.contains(&gid)
    }

    /// Whether `cap` counts for the file `a` (`capable_wrt_inode_uidgid`).
    fn capable_wrt(&self, a: &Attrs, cap: u32) -> bool {
        if self.caps >> cap & 1 == 0 {
            return false;
        }
        if self.ns == 0 {
            return true;
        }
        let users = self.users.lock().unwrap();
        let mapped = |kind, id| {
            id == OVERFLOW_ID || users.seen_from_global(self.ns, kind, id) != OVERFLOW_ID
        };
        mapped(IdKind::Uid, a.uid) && mapped(IdKind::Gid, a.gid)
    }

    /// Owns `a`, or may act as if it did (`inode_owner_or_capable`).
    fn owner_or_capable(&self, a: &Attrs) -> bool {
        self.uid == a.uid || self.capable_wrt(a, CAP_FOWNER)
    }

    /// Whether `mask` (`MAY_READ`/`MAY_WRITE`/`MAY_EXEC`) is granted on the
    /// file `a` (`generic_permission`).
    pub(super) fn permission(&self, a: &Attrs, mask: u32) -> bool {
        let mask = mask & (MAY_READ | MAY_WRITE | MAY_EXEC);
        let bits = if a.uid == self.uid {
            a.mode >> 6
        } else if self.in_group(a.gid) {
            a.mode >> 3
        } else {
            a.mode
        } & 7;
        if bits & mask == mask {
            return true;
        }
        if a.kind == NodeKind::Dir {
            if mask & MAY_WRITE == 0 && self.capable_wrt(a, CAP_DAC_READ_SEARCH) {
                return true;
            }
            return self.capable_wrt(a, CAP_DAC_OVERRIDE);
        }
        if mask == MAY_READ && self.capable_wrt(a, CAP_DAC_READ_SEARCH) {
            return true;
        }
        (mask & MAY_EXEC == 0 || a.mode & 0o111 != 0) && self.capable_wrt(a, CAP_DAC_OVERRIDE)
    }

    /// Whether a name in directory `dir` may go (`may_delete`): write and
    /// search on the directory (`EACCES`), and in a sticky one, owning it or
    /// the victim `v` (`EPERM`).
    fn may_delete(&self, dir: &Attrs, v: &Attrs) -> Result<(), i64> {
        if !self.permission(dir, MAY_WRITE | MAY_EXEC) {
            return Err(err(Errno::EACCES));
        }
        if dir.mode & S_ISVTX != 0
            && self.uid != v.uid
            && self.uid != dir.uid
            && !self.capable_wrt(v, CAP_FOWNER)
        {
            return Err(err(Errno::EPERM));
        }
        Ok(())
    }

    /// Whether a name may be made in directory `dir` (`may_create`).
    fn may_create(&self, dir: &Attrs) -> Result<(), i64> {
        if self.permission(dir, MAY_WRITE | MAY_EXEC) {
            Ok(())
        } else {
            Err(err(Errno::EACCES))
        }
    }

    /// Whether `a` may be hard-linked (`may_linkat` with
    /// `fs.protected_hardlinks = 1`, as distributions set it): by its owner, or
    /// if it's a plain file the caller could read and write.
    fn may_link(&self, a: &Attrs) -> Result<(), i64> {
        let safe = a.kind == NodeKind::File
            && a.mode & S_ISUID == 0
            && a.mode & (S_ISGID | S_IXGRP) != S_ISGID | S_IXGRP
            && self.permission(a, MAY_READ | MAY_WRITE);
        if safe || self.owner_or_capable(a) {
            Ok(())
        } else {
            Err(err(Errno::EPERM))
        }
    }
}

/// What a path call does to the path it names, for [`Kernel::dac_gate`].
#[derive(Clone, Copy)]
enum Op {
    /// Only looks it up (`stat`, `chmod`, `readlink`, `execve`'s lookup, …).
    Search,
    /// `open` with these flags.
    Open(u64),
    /// Makes a name there.
    Create,
    /// Removes the name.
    Delete,
    /// `chdir`/`chroot`: search permission on the directory itself.
    Chdir,
    /// `truncate`.
    Truncate,
    /// `inotify_add_watch` with this mask.
    Watch(u64),
}

/// The parent directory of normalized absolute `abs`.
fn parent_of(abs: &str) -> &str {
    match abs.rfind('/') {
        Some(0) | None => "/",
        Some(i) => &abs[..i],
    }
}

/// Whether the file at `abs` carries the owners and modes Linux checks, i.e.
/// isn't on a synthetic filesystem (see the module docs).
fn dac_applies(vfs: &mut MountTable, abs: &str) -> bool {
    !matches!(
        vfs.fs_type_at(abs),
        Some("proc" | "sysfs" | "cgroup2" | "devtmpfs")
    )
}

impl Kernel {
    /// The caller, for a permission check: its filesystem ids, supplementary
    /// groups and effective capabilities.
    pub(super) fn fs_who<'a>(&'a self, cx: &'a ServiceCtx) -> Who<'a> {
        let c = &cx.cur.creds;
        self.who(cx, c.fsuid, c.fsgid, cx.cur.caps.effective)
    }

    /// The caller as `access` sees it (`access_override_creds`): its real ids,
    /// with the capabilities root has (its permitted set) if the real uid is
    /// root and none otherwise — unless `SECBIT_NO_SETUID_FIXUP`. With
    /// `AT_EACCESS`, its usual self.
    pub(super) fn access_who<'a>(&'a self, cx: &'a ServiceCtx, eaccess: bool) -> Who<'a> {
        if eaccess {
            return self.fs_who(cx);
        }
        let (c, caps) = (&cx.cur.creds, &cx.cur.caps);
        let eff = if caps.no_setuid_fixup() {
            caps.effective
        } else if c.ruid == 0 {
            caps.permitted
        } else {
            0
        };
        self.who(cx, c.ruid, c.rgid, eff)
    }

    fn who<'a>(&'a self, cx: &'a ServiceCtx, uid: u32, gid: u32, caps: u64) -> Who<'a> {
        let ns = cx.cur.ns.user;
        if ns == 0 {
            return Who {
                uid,
                gid,
                groups: Cow::Borrowed(&cx.cur.groups),
                caps,
                ns,
                users: &self.users,
            };
        }
        let users = self.users.lock().unwrap();
        let gid_of = |g| users.kernel_id(ns, IdKind::Gid, g);
        Who {
            uid: users.kernel_id(ns, IdKind::Uid, uid),
            gid: gid_of(gid),
            groups: Cow::Owned(cx.cur.groups.iter().map(|&g| gid_of(g)).collect()),
            caps,
            ns,
            users: &self.users,
        }
    }

    /// Search permission on every directory a lookup of `rel` from `dirfd`
    /// passes through (`may_lookup`): `EACCES` at the first that `who` can't
    /// search. A relative path starts at `dirfd`'s directory, which is
    /// checked, and not at its parents.
    pub(super) fn may_walk(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        who: &Who<'_>,
        dirfd: i64,
        rel: &str,
    ) -> Result<(), i64> {
        if rel.is_empty() {
            return Ok(());
        }
        let ok = if rel.starts_with('/') {
            vfs.walk_dirs(None, rel, &mut |a| who.permission(a, MAY_EXEC))
        } else if rel.split('/').any(|c| c == "..") {
            // `..` is lexical here (see `resolve_path`): walk what it comes to.
            let abs = self.resolve_path(cx, dirfd, rel);
            let inside = Self::as_seen_from_root(cx, &abs);
            vfs.walk_dirs(None, &inside, &mut |a| who.permission(a, MAY_EXEC))
        } else {
            let base = if dirfd == AT_FDCWD {
                cx.cur.cwd.clone()
            } else {
                match cx.cur.fds.get(dirfd as i32) {
                    Some(Fd::Dir { path, .. }) => path.clone(),
                    // Not a directory: the call itself says what's wrong.
                    _ => return Ok(()),
                }
            };
            vfs.walk_dirs(Some(&base), rel, &mut |a| who.permission(a, MAY_EXEC))
        };
        if ok { Ok(()) } else { Err(err(Errno::EACCES)) }
    }

    /// [`Self::may_walk`] for absolute (namespace) path `abs`, a symlink's
    /// destination.
    fn may_walk_abs(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        who: &Who<'_>,
        abs: &str,
    ) -> Result<(), i64> {
        let inside = Self::as_seen_from_root(cx, abs);
        self.may_walk(vfs, cx, who, AT_FDCWD, &inside)
    }

    /// Whether the caller may execute the regular file `a` found at `abs`
    /// (`execve`, a script's interpreter, a program's dynamic linker). Root
    /// needs an execute bit too.
    pub(super) fn may_exec(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        a: &Attrs,
        abs: &str,
    ) -> bool {
        let who = self.fs_who(cx);
        if who.exempt() || !dac_applies(vfs, abs) {
            return a.mode & 0o111 != 0;
        }
        who.permission(a, MAY_EXEC)
    }

    /// `access`/`faccessat`'s check of `mode` (`R_OK`/`W_OK`/`X_OK`, the
    /// `MAY_*` values) on the file `a` at `abs`, for `who`.
    pub(super) fn may_access(
        vfs: &mut MountTable,
        who: &Who<'_>,
        a: &Attrs,
        abs: &str,
        mode: u32,
    ) -> bool {
        if who.exempt() || !dac_applies(vfs, abs) {
            // Only an execute bit is asked of root (a directory needs none).
            return mode & MAY_EXEC == 0 || a.kind == NodeKind::Dir || a.mode & 0o111 != 0;
        }
        who.permission(a, mode)
    }

    /// Check a path call against the caller's permissions before it runs:
    /// `Some(-errno)` to fail it with, or `None` to let it run (and report
    /// anything else that's wrong with it). `access`, whose ids differ, checks
    /// in `sys_faccessat`; `execve`'s execute permission is checked as it loads.
    pub(super) fn dac_gate(
        &self,
        cx: &ServiceCtx,
        sys: Sysno,
        args: &[u64; 6],
        mem: &GuestMemory,
    ) -> Option<i64> {
        let who = self.fs_who(cx);
        if who.exempt() {
            return None;
        }
        let at = |i: usize| i64::from(args[i] as i32);
        let (dirfd, ptr, op) = match sys {
            Sysno::Open => (AT_FDCWD, args[0], Op::Open(args[1])),
            // O_CREAT | O_WRONLY | O_TRUNC
            Sysno::Creat => (AT_FDCWD, args[0], Op::Open(0o1101)),
            Sysno::Openat => (at(0), args[1], Op::Open(args[2])),
            Sysno::Openat2 => (at(0), args[1], Op::Open(mem.read_u64(args[2]).ok()?)),
            Sysno::Stat
            | Sysno::Lstat
            | Sysno::Readlink
            | Sysno::Chmod
            | Sysno::Chown
            | Sysno::Lchown
            | Sysno::Utime
            | Sysno::Utimes
            | Sysno::Statfs
            | Sysno::Setxattr
            | Sysno::Lsetxattr
            | Sysno::Getxattr
            | Sysno::Lgetxattr
            | Sysno::Listxattr
            | Sysno::Llistxattr
            | Sysno::Removexattr
            | Sysno::Lremovexattr
            | Sysno::Execve => (AT_FDCWD, args[0], Op::Search),
            Sysno::Newfstatat
            | Sysno::Statx
            | Sysno::Readlinkat
            | Sysno::Fchmodat
            | Sysno::Fchmodat2
            | Sysno::Fchownat
            | Sysno::Futimesat
            | Sysno::Setxattrat
            | Sysno::Getxattrat
            | Sysno::Listxattrat
            | Sysno::Removexattrat
            | Sysno::Execveat => (at(0), args[1], Op::Search),
            Sysno::Utimensat if args[1] != 0 => (at(0), args[1], Op::Search),
            Sysno::Chdir | Sysno::Chroot => (AT_FDCWD, args[0], Op::Chdir),
            Sysno::Truncate => (AT_FDCWD, args[0], Op::Truncate),
            Sysno::InotifyAddWatch => (AT_FDCWD, args[1], Op::Watch(args[2])),
            Sysno::Mkdir | Sysno::Mknod => (AT_FDCWD, args[0], Op::Create),
            Sysno::Mkdirat | Sysno::Mknodat => (at(0), args[1], Op::Create),
            Sysno::Symlink => (AT_FDCWD, args[1], Op::Create),
            Sysno::Symlinkat => (at(1), args[2], Op::Create),
            Sysno::Unlink | Sysno::Rmdir => (AT_FDCWD, args[0], Op::Delete),
            Sysno::Unlinkat => (at(0), args[1], Op::Delete),
            Sysno::Fchdir => {
                let Some(Fd::Dir { path, .. }) = cx.cur.fds.get(args[0] as i32) else {
                    return None;
                };
                let mut vfs = self.vfs_for(cx);
                let a = vfs.stat(path)?;
                let denied = dac_applies(&mut vfs, path) && !who.permission(&a, MAY_EXEC);
                return denied.then(|| err(Errno::EACCES));
            }
            Sysno::Link => {
                return self.gate_link(
                    cx,
                    &who,
                    (AT_FDCWD, args[0]),
                    (AT_FDCWD, args[1]),
                    false,
                    mem,
                );
            }
            Sysno::Linkat => {
                const AT_SYMLINK_FOLLOW: u64 = 0x400;
                let follow = args[4] & AT_SYMLINK_FOLLOW != 0;
                return self.gate_link(cx, &who, (at(0), args[1]), (at(2), args[3]), follow, mem);
            }
            Sysno::Rename => {
                return self.gate_rename(
                    cx,
                    &who,
                    (AT_FDCWD, args[0]),
                    (AT_FDCWD, args[1]),
                    0,
                    mem,
                );
            }
            Sysno::Renameat => {
                return self.gate_rename(cx, &who, (at(0), args[1]), (at(2), args[3]), 0, mem);
            }
            Sysno::Renameat2 => {
                return self.gate_rename(
                    cx,
                    &who,
                    (at(0), args[1]),
                    (at(2), args[3]),
                    args[4],
                    mem,
                );
            }
            _ => return None,
        };
        let rel = read_path(mem, ptr)?;
        let mut vfs = self.vfs_for(cx);
        let vfs = &mut *vfs;
        if let Err(e) = self.may_walk(vfs, cx, &who, dirfd, &rel) {
            return Some(e);
        }
        if rel.is_empty() {
            return None;
        }
        let abs = self.resolve_path(cx, dirfd, &rel);
        let denied = |ok: bool| (!ok).then(|| err(Errno::EACCES));
        match op {
            Op::Search => None,
            Op::Open(flags) => self.gate_open(vfs, cx, &who, &rel, &abs, flags).err(),
            Op::Create => {
                if vfs.stat(&abs).is_some() {
                    return None;
                }
                let dir = vfs.follow(parent_of(&abs)).and_then(|p| vfs.stat(&p))?;
                who.may_create(&dir).err()
            }
            Op::Delete => {
                let victim = vfs.stat(&abs)?;
                let dir = vfs.follow(parent_of(&abs)).and_then(|p| vfs.stat(&p))?;
                who.may_delete(&dir, &victim).err()
            }
            Op::Chdir | Op::Truncate | Op::Watch(_) => {
                const IN_DONT_FOLLOW: u64 = 0x0200_0000;
                let target = match op {
                    Op::Watch(mask) if mask & IN_DONT_FOLLOW != 0 => abs.clone(),
                    _ => vfs.follow(&abs)?,
                };
                if target != abs
                    && let Err(e) = self.may_walk_abs(vfs, cx, &who, &target)
                {
                    return Some(e);
                }
                let a = vfs.stat(&target)?;
                if !dac_applies(vfs, &target) {
                    return None;
                }
                match op {
                    Op::Chdir if a.kind == NodeKind::Dir => denied(who.permission(&a, MAY_EXEC)),
                    Op::Truncate if a.kind == NodeKind::File => {
                        denied(who.permission(&a, MAY_WRITE))
                    }
                    Op::Watch(_) => denied(who.permission(&a, MAY_READ)),
                    _ => None,
                }
            }
        }
    }

    /// `open`'s checks (`may_open`, `may_o_create`): read and/or write
    /// permission on a file that's there, as the access mode and `O_TRUNC`
    /// ask; write and search on the directory to make one in. A file the call
    /// makes is opened as asked whatever its mode (issue #30's 0444 file
    /// opened for writing). `O_PATH` asks nothing of the file itself.
    fn gate_open(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        who: &Who<'_>,
        rel: &str,
        abs: &str,
        flags: u64,
    ) -> Result<(), i64> {
        const O_CREAT: u64 = 0o100;
        const O_EXCL: u64 = 0o200;
        const O_TRUNC: u64 = 0o1000;
        const O_PATH: u64 = 0o10_000_000;
        const O_TMPFILE: u64 = 0o20_000_000;
        let o_nofollow = match self.arch {
            Arch::X86_64 => 0o400_000,
            Arch::Aarch64 => 0o100_000,
        };
        let eacces = || err(Errno::EACCES);
        if flags & O_TMPFILE != 0 {
            // An unnamed file in directory `abs`: made there (`vfs_tmpfile`).
            let Some(dir) = vfs.follow(abs) else {
                return Ok(());
            };
            if let Some(a) = vfs.stat(&dir).filter(|a| a.kind == NodeKind::Dir) {
                self.may_walk_abs(vfs, cx, who, &dir)?;
                return who.may_create(&a);
            }
            return Ok(());
        }
        let lstat = vfs.stat(abs);
        let excl = flags & (O_CREAT | O_EXCL) == O_CREAT | O_EXCL;
        if excl && lstat.is_some() {
            return Ok(()); // EEXIST
        }
        let is_link = lstat.as_ref().is_some_and(|a| a.kind == NodeKind::Symlink);
        if is_link && flags & o_nofollow != 0 && !Self::trailing_slash(rel) {
            return Ok(()); // ELOOP
        }
        let mut magic = false;
        let target = if is_link && !excl {
            let Some(t) = vfs.follow_until(abs, &mut |p| {
                magic = self.own_fd_link(cx, p).is_some();
                magic
            }) else {
                return Ok(()); // ELOOP
            };
            if magic {
                return Ok(());
            }
            self.may_walk_abs(vfs, cx, who, &t)?;
            t
        } else {
            abs.to_string()
        };
        let Some(a) = (if is_link { vfs.stat(&target) } else { lstat }) else {
            if flags & O_CREAT == 0 || Self::trailing_slash(rel) {
                return Ok(());
            }
            let parent = parent_of(&target);
            let Some(dir) = vfs.follow(parent).and_then(|p| vfs.stat(&p)) else {
                return Ok(());
            };
            return if dir.kind == NodeKind::Dir {
                who.may_create(&dir)
            } else {
                Ok(())
            };
        };
        if flags & O_PATH != 0 || !dac_applies(vfs, &target) {
            return Ok(());
        }
        let mut mask = match flags & 3 {
            0 => MAY_READ,
            1 => MAY_WRITE,
            _ => MAY_READ | MAY_WRITE,
        };
        if flags & O_TRUNC != 0 {
            mask |= MAY_WRITE;
        }
        // A directory opened for writing is `EISDIR`, whatever its mode.
        if a.kind == NodeKind::Dir && mask & MAY_WRITE != 0 {
            return Ok(());
        }
        if who.permission(&a, mask) {
            Ok(())
        } else {
            Err(eacces())
        }
    }

    /// `link`/`linkat`'s checks: search along both paths, protected hardlinks,
    /// then making the new name.
    fn gate_link(
        &self,
        cx: &ServiceCtx,
        who: &Who<'_>,
        (olddir, oldptr): (i64, u64),
        (newdir, newptr): (i64, u64),
        follow: bool,
        mem: &GuestMemory,
    ) -> Option<i64> {
        let old = read_path(mem, oldptr)?;
        let new = read_path(mem, newptr)?;
        let mut vfs = self.vfs_for(cx);
        let vfs = &mut *vfs;
        if let Err(e) = self.may_walk(vfs, cx, who, olddir, &old) {
            return Some(e);
        }
        let mut old_abs = if old.is_empty() {
            match cx.cur.fds.get(olddir as i32) {
                Some(Fd::File { path, .. }) => path.clone(),
                _ => return None,
            }
        } else {
            self.resolve_path(cx, olddir, &old)
        };
        if follow {
            old_abs = vfs.follow(&old_abs)?;
        }
        let src = vfs.stat(&old_abs)?;
        if let Err(e) = self.may_walk(vfs, cx, who, newdir, &new) {
            return Some(e);
        }
        let new_abs = self.resolve_path(cx, newdir, &new);
        if new.is_empty() || vfs.stat(&new_abs).is_some() || src.kind == NodeKind::Dir {
            return None;
        }
        if let Err(e) = who.may_link(&src) {
            return Some(e);
        }
        let dir = vfs.follow(parent_of(&new_abs)).and_then(|p| vfs.stat(&p))?;
        who.may_create(&dir).err()
    }

    /// `rename`'s checks (`vfs_rename`): the old name may go, the new one be
    /// made or replaced, and a directory moving to another parent must be
    /// writable (its `..` changes).
    fn gate_rename(
        &self,
        cx: &ServiceCtx,
        who: &Who<'_>,
        (olddir, oldptr): (i64, u64),
        (newdir, newptr): (i64, u64),
        flags: u64,
        mem: &GuestMemory,
    ) -> Option<i64> {
        const RENAME_EXCHANGE: u64 = 2;
        let old = read_path(mem, oldptr)?;
        let new = read_path(mem, newptr)?;
        let mut vfs = self.vfs_for(cx);
        let vfs = &mut *vfs;
        if let Err(e) = self.may_walk(vfs, cx, who, olddir, &old) {
            return Some(e);
        }
        if let Err(e) = self.may_walk(vfs, cx, who, newdir, &new) {
            return Some(e);
        }
        if old.is_empty() || new.is_empty() {
            return None;
        }
        let old_abs = self.resolve_path(cx, olddir, &old);
        let new_abs = self.resolve_path(cx, newdir, &new);
        let src = vfs.stat(&old_abs)?;
        let dst = vfs.stat(&new_abs);
        if dst
            .as_ref()
            .is_some_and(|d| (d.dev, d.inode) == (src.dev, src.inode))
        {
            return None; // the same file: nothing to do
        }
        let old_parent = vfs.follow(parent_of(&old_abs))?;
        let new_parent = vfs.follow(parent_of(&new_abs))?;
        let old_dir = vfs.stat(&old_parent)?;
        let new_dir = vfs.stat(&new_parent)?;
        if let Err(e) = who.may_delete(&old_dir, &src) {
            return Some(e);
        }
        let r = match &dst {
            Some(d) => who.may_delete(&new_dir, d),
            None => who.may_create(&new_dir),
        };
        if let Err(e) = r {
            return Some(e);
        }
        if old_parent != new_parent {
            if src.kind == NodeKind::Dir && !who.permission(&src, MAY_WRITE) {
                return Some(err(Errno::EACCES));
            }
            if flags & RENAME_EXCHANGE != 0
                && let Some(d) = &dst
                && d.kind == NodeKind::Dir
                && !who.permission(d, MAY_WRITE)
            {
                return Some(err(Errno::EACCES));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attrs(kind: NodeKind, mode: u32, uid: u32, gid: u32) -> Attrs {
        Attrs {
            kind,
            size: 0,
            mode,
            uid,
            gid,
            atime: 0,
            mtime: 0,
            inode: 1,
            nlink: 1,
            rdev: 0,
            dev: 0,
            blocks: None,
        }
    }

    fn who<'a>(
        users: &'a Mutex<UserNamespaces>,
        uid: u32,
        groups: &'a [u32],
        caps: u64,
    ) -> Who<'a> {
        Who {
            uid,
            gid: uid,
            groups: Cow::Borrowed(groups),
            caps,
            ns: 0,
            users,
        }
    }

    const F: NodeKind = NodeKind::File;
    const D: NodeKind = NodeKind::Dir;

    #[test]
    fn the_owner_group_and_other_bits_each_apply_alone() {
        let users = Mutex::new(UserNamespaces::default());
        let me = who(&users, 1000, &[50], 0);
        // The owner gets the owner bits, even if others get more.
        assert!(!me.permission(&attrs(F, 0o077, 1000, 1000), MAY_READ));
        assert!(me.permission(&attrs(F, 0o400, 1000, 0), MAY_READ));
        assert!(!me.permission(&attrs(F, 0o400, 1000, 0), MAY_WRITE));
        // A supplementary group's member gets the group bits.
        assert!(me.permission(&attrs(F, 0o060, 0, 50), MAY_READ | MAY_WRITE));
        assert!(!me.permission(&attrs(F, 0o604, 0, 50), MAY_READ));
        // Anyone else the other bits.
        assert!(me.permission(&attrs(F, 0o004, 0, 0), MAY_READ));
        assert!(!me.permission(&attrs(F, 0o440, 0, 0), MAY_READ));
        assert!(me.permission(&attrs(D, 0o001, 0, 0), MAY_EXEC));
        assert!(!me.permission(&attrs(D, 0o754, 0, 0), MAY_EXEC));
    }

    #[test]
    fn capabilities_override_but_execute_needs_a_bit() {
        let users = Mutex::new(UserNamespaces::default());
        let root = who(&users, 0, &[], super::super::caps::CAP_ALL);
        assert!(root.exempt());
        let theirs = attrs(F, 0o000, 1000, 1000);
        assert!(root.permission(&theirs, MAY_READ | MAY_WRITE));
        assert!(!root.permission(&theirs, MAY_EXEC));
        assert!(root.permission(&attrs(F, 0o001, 1000, 1000), MAY_EXEC));
        assert!(root.permission(&attrs(D, 0o000, 1000, 1000), MAY_EXEC | MAY_WRITE));
        // Only CAP_DAC_READ_SEARCH: read and search, not write.
        let reader = who(&users, 1000, &[], 1 << CAP_DAC_READ_SEARCH);
        assert!(!reader.exempt());
        assert!(reader.permission(&attrs(F, 0, 0, 0), MAY_READ));
        assert!(!reader.permission(&attrs(F, 0, 0, 0), MAY_WRITE));
        assert!(reader.permission(&attrs(D, 0, 0, 0), MAY_READ | MAY_EXEC));
        assert!(!reader.permission(&attrs(D, 0, 0, 0), MAY_WRITE | MAY_EXEC));
        // Root without its capabilities is just uid 0.
        let bare = who(&users, 0, &[], 0);
        assert!(!bare.permission(&attrs(F, 0o600, 1000, 1000), MAY_READ));
        assert!(bare.permission(&attrs(F, 0o600, 0, 0), MAY_READ));
    }

    #[test]
    fn a_sticky_directory_keeps_others_names() {
        let users = Mutex::new(UserNamespaces::default());
        let me = who(&users, 1000, &[], 0);
        let tmp = attrs(D, 0o1777, 0, 0);
        assert_eq!(
            me.may_delete(&tmp, &attrs(F, 0o666, 1001, 1001)),
            Err(err(Errno::EPERM))
        );
        assert_eq!(me.may_delete(&tmp, &attrs(F, 0o000, 1000, 1000)), Ok(()));
        // The directory's owner may remove anything in it.
        assert_eq!(
            me.may_delete(&attrs(D, 0o1777, 1000, 0), &attrs(F, 0, 1001, 1001)),
            Ok(())
        );
        // Not writable: EACCES comes first.
        assert_eq!(
            me.may_delete(&attrs(D, 0o1755, 0, 0), &attrs(F, 0, 1000, 1000)),
            Err(err(Errno::EACCES))
        );
        let fowner = who(&users, 1000, &[], 1 << CAP_FOWNER);
        assert_eq!(fowner.may_delete(&tmp, &attrs(F, 0, 1001, 1001)), Ok(()));
    }

    #[test]
    fn only_a_file_one_could_write_or_owns_may_be_hard_linked() {
        let users = Mutex::new(UserNamespaces::default());
        let me = who(&users, 1000, &[], 0);
        assert_eq!(me.may_link(&attrs(F, 0o600, 1000, 1000)), Ok(()));
        assert_eq!(me.may_link(&attrs(F, 0o644, 0, 0)), Err(err(Errno::EPERM)));
        assert_eq!(me.may_link(&attrs(F, 0o666, 0, 0)), Ok(()));
        assert_eq!(me.may_link(&attrs(F, 0o4666, 0, 0)), Err(err(Errno::EPERM)));
    }

    /// Through the dispatcher: what root makes, a user dropped to uid 1000
    /// can't get at, and root itself only can't execute.
    #[test]
    fn path_calls_are_checked_for_a_user_and_not_for_root() {
        use super::super::testutil::{BASE, call, e, put_str, setup};
        const FD: u64 = AT_FDCWD as u64;
        const O_CREAT: u64 = 0o100;
        const O_WRONLY: u64 = 1;
        const O_PATH: u64 = 0o10_000_000;
        let (k, mut mem, mut v, mut cx) = setup();
        let (p1, p2) = (BASE, BASE + 0x200);
        let mut sys =
            |cx: &mut ServiceCtx, mem: &mut GuestMemory, s, a| call(&k, cx, mem, &mut v, s, a);
        let path = |mem: &mut GuestMemory, a: &str| {
            put_str(mem, p1, a);
            p1
        };
        let new =
            |cx: &mut ServiceCtx,
             mem: &mut GuestMemory,
             sys: &mut dyn FnMut(&mut ServiceCtx, &mut GuestMemory, Sysno, [u64; 6]) -> i64,
             p: u64,
             mode: u64| {
                let fd = sys(
                    cx,
                    mem,
                    Sysno::Openat,
                    [FD, p, O_CREAT | O_WRONLY, mode, 0, 0],
                );
                assert!(fd >= 0);
                sys(cx, mem, Sysno::Close, [fd as u64, 0, 0, 0, 0, 0]);
            };
        cx.cur.umask = 0;
        // (A fresh tmpfs's root is 1777.)
        let p = path(&mut mem, "/");
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Fchmodat, [FD, p, 0o755, 0, 0, 0]),
            0
        );
        let p = path(&mut mem, "/secret");
        new(&mut cx, &mut mem, &mut sys, p, 0o600);
        let p = path(&mut mem, "/plain");
        new(&mut cx, &mut mem, &mut sys, p, 0o644);
        let p = path(&mut mem, "/closed");
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Mkdirat, [FD, p, 0o700, 0, 0, 0]),
            0
        );
        let p = path(&mut mem, "/closed/inner");
        new(&mut cx, &mut mem, &mut sys, p, 0o644);
        let p = path(&mut mem, "/tmp");
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Mkdirat, [FD, p, 0o1777, 0, 0, 0]),
            0
        );
        let p = path(&mut mem, "/tmp/roots");
        new(&mut cx, &mut mem, &mut sys, p, 0o666);
        // Root: everything but executing a file with no execute bit.
        let p = path(&mut mem, "/plain");
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Faccessat, [FD, p, 1, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Faccessat, [FD, p, 6, 0, 0, 0]),
            0
        );
        let p = path(&mut mem, "/closed");
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Faccessat, [FD, p, 1, 0, 0, 0]),
            0
        );

        assert_eq!(
            sys(
                &mut cx,
                &mut mem,
                Sysno::Setresuid,
                [1000, 1000, 1000, 0, 0, 0]
            ),
            0
        );
        let p = path(&mut mem, "/secret");
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Openat, [FD, p, 0, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert!(sys(&mut cx, &mut mem, Sysno::Openat, [FD, p, O_PATH, 0, 0, 0]) >= 0);
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Faccessat, [FD, p, 4, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Faccessat, [FD, p, 0, 0, 0, 0]),
            0
        );
        let p = path(&mut mem, "/plain");
        assert!(sys(&mut cx, &mut mem, Sysno::Openat, [FD, p, 0, 0, 0, 0]) >= 0);
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Openat, [FD, p, O_WRONLY, 0, 0, 0]),
            e(Errno::EACCES)
        );
        let p = path(&mut mem, "/closed/inner");
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Openat, [FD, p, 0, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(
            sys(
                &mut cx,
                &mut mem,
                Sysno::Newfstatat,
                [FD, p, BASE + 0x400, 0, 0, 0]
            ),
            e(Errno::EACCES)
        );
        let p = path(&mut mem, "/new");
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Mkdirat, [FD, p, 0o755, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(
            sys(
                &mut cx,
                &mut mem,
                Sysno::Openat,
                [FD, p, O_CREAT | O_WRONLY, 0o644, 0, 0]
            ),
            e(Errno::EACCES)
        );
        let p = path(&mut mem, "/plain");
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Unlinkat, [FD, p, 0, 0, 0, 0]),
            e(Errno::EACCES)
        );
        // In a sticky directory: its own file is made, written and goes; root's stays.
        let p = path(&mut mem, "/tmp/mine");
        let fd = sys(
            &mut cx,
            &mut mem,
            Sysno::Openat,
            [FD, p, O_CREAT | O_WRONLY, 0o444, 0, 0],
        );
        assert!(fd >= 0);
        put_str(&mut mem, p2, "hi");
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Write, [fd as u64, p2, 2, 0, 0, 0]),
            2
        );
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Openat, [FD, p, O_WRONLY, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Unlinkat, [FD, p, 0, 0, 0, 0]),
            0
        );
        let p = path(&mut mem, "/tmp/roots");
        assert_eq!(
            sys(&mut cx, &mut mem, Sysno::Unlinkat, [FD, p, 0, 0, 0, 0]),
            e(Errno::EPERM)
        );
    }
}
