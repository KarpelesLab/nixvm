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
//! The walk of a path (`namei.rs`) checks search permission on every directory
//! it passes through, and the calls what they do, where Linux does:
//! `may_open`, `may_create`, `may_delete` with its sticky-directory rule,
//! `rename`'s, `link`'s protected hardlinks. A task that holds
//! `CAP_DAC_OVERRIDE`, `CAP_DAC_READ_SEARCH` and `CAP_FOWNER` in the initial
//! user namespace (root, as the VM starts) passes every one of those, so it
//! skips them; only `execve`'s need of an execute bit and `access(X_OK)`
//! apply to it. Calls on a file already open
//! (and `O_PATH` opens) are not checked again, as on Linux.
//!
//! The synthetic filesystems — `/proc`, `/sys`, `/dev`, cgroups — enforce
//! their own rules (their nodes don't carry the owners Linux gives them), so
//! only the search permission of their directories applies there.

use std::borrow::Cow;
use std::sync::Mutex;

use super::caps::{CAP_DAC_OVERRIDE, CAP_DAC_READ_SEARCH, CAP_FOWNER};
use super::namei::{OpenHow, Opening};
use super::userns::{IdKind, OVERFLOW_ID, UserNamespaces};
use super::{Kernel, ServiceCtx, err};
use crate::abi::errno::Errno;
use crate::fs::{Attrs, MountTable, NodeKind};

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
    pub(super) fn owner_or_capable(&self, a: &Attrs) -> bool {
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

/// The parent directory of normalized absolute `abs`.
pub(super) fn parent_of(abs: &str) -> &str {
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

/// Whether `abs` is a directory of a procfs that is a task's, which Linux
/// makes immutable (`proc_pid_instantiate`): nobody writes to it.
pub(super) fn is_task_dir(vfs: &mut MountTable, abs: &str) -> bool {
    vfs.proc_path(abs)
        .is_some_and(crate::fs::ProcFs::is_task_dir)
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

    /// Whether the caller may make a name in directory `dir`, which is `node`.
    pub(super) fn may_create_in(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dir: &str,
        node: &Attrs,
    ) -> Result<(), i64> {
        let who = self.fs_who(cx);
        if who.exempt() || !dac_applies(vfs, dir) {
            return Ok(());
        }
        who.may_create(node)
    }

    /// Whether the caller may take the name of `victim` out of directory
    /// `dir`, which is `node`.
    pub(super) fn may_delete_from(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dir: &str,
        node: &Attrs,
        victim: &Attrs,
    ) -> Result<(), i64> {
        if is_task_dir(vfs, dir) {
            return Err(err(Errno::EPERM));
        }
        let who = self.fs_who(cx);
        // In procfs no directory is anyone's to write, though a task's of its
        // descriptors passes as one that is (`proc_fd_permission`).
        let proc_dir = |vfs: &mut MountTable| {
            let rel = vfs.proc_path(dir);
            rel.is_some_and(|d| !d.ends_with("/fd") && !d.ends_with("/fdinfo"))
        };
        if who.exempt() || !dac_applies(vfs, dir) && !proc_dir(vfs) {
            return Ok(());
        }
        who.may_delete(node, victim)
    }

    /// Whether the caller has `mask` permission on the file `a` at `abs`, for
    /// a call that asks it of the very file it acts on (`truncate`, `chdir`,
    /// `inotify_add_watch`): `EACCES` if not, `EPERM` to write to one that is
    /// immutable.
    pub(super) fn may_access_file(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        abs: &str,
        a: &Attrs,
        mask: u32,
    ) -> Result<(), i64> {
        if mask & MAY_WRITE != 0 && is_task_dir(vfs, abs) {
            return Err(err(Errno::EPERM));
        }
        let who = self.fs_who(cx);
        if who.exempt() || !dac_applies(vfs, abs) || who.permission(a, mask) {
            Ok(())
        } else {
            Err(err(Errno::EACCES))
        }
    }

    /// Whether the caller may hard-link the file `a`.
    pub(super) fn may_link_file(&self, cx: &ServiceCtx, a: &Attrs) -> Result<(), i64> {
        let who = self.fs_who(cx);
        if who.exempt() {
            return Ok(());
        }
        who.may_link(a)
    }

    /// `open`'s checks (`may_open`, `may_o_create`) of what its path came to:
    /// read and/or write permission on a file that's there, as the access mode
    /// and `O_TRUNC` ask; write and search on the directory to make one in. A
    /// file the call makes is opened as asked whatever its mode (issue #30's
    /// 0444 file opened for writing). `O_PATH` asks nothing of the file itself.
    pub(super) fn may_open(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        at: &Opening,
        how: &OpenHow,
    ) -> Result<(), i64> {
        use super::namei::{O_PATH, O_TMPFILE, O_TRUNC};
        // (procfs finds no name that isn't there.)
        if at.fd.is_none() && at.node.is_none() && vfs.proc_path(&at.path).is_some() {
            return Err(err(Errno::ENOENT));
        }
        if at.fd.is_some() || self.fs_who(cx).exempt() {
            return Ok(());
        }
        let Some(a) = &at.node else {
            let dir = parent_of(&at.path);
            let Some(node) = vfs.stat(dir) else {
                return Ok(());
            };
            return self.may_create_in(vfs, cx, dir, &node);
        };
        if how.has(O_TMPFILE) {
            // An unnamed file in that directory: made there (`vfs_tmpfile`).
            return self.may_create_in(vfs, cx, &at.path, a);
        }
        if how.has(O_PATH) {
            return Ok(());
        }
        let mut mask = match how.flags & 3 {
            0 => MAY_READ,
            1 => MAY_WRITE,
            _ => MAY_READ | MAY_WRITE,
        };
        if how.has(O_TRUNC) {
            mask |= MAY_WRITE;
        }
        self.may_access_file(vfs, cx, &at.path, a, mask)
    }
}

#[cfg(test)]
mod tests {
    use super::super::AT_FDCWD;
    use super::*;
    use crate::abi::arch::Sysno;
    use crate::vcpu::GuestMemory;

    fn attrs(kind: NodeKind, mode: u32, uid: u32, gid: u32) -> Attrs {
        Attrs {
            kind,
            size: 0,
            mode,
            uid,
            gid,
            inode: 1,
            nlink: 1,
            rdev: 0,
            dev: 0,
            blocks: None,
            ..Attrs::synthetic()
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

    /// A kernel to drive through the dispatcher, a path at a time.
    struct T {
        k: Kernel,
        mem: GuestMemory,
        v: super::super::testutil::DummyVcpu,
        cx: ServiceCtx,
    }

    impl T {
        const P: u64 = super::super::testutil::BASE;
        const BUF: u64 = super::super::testutil::BASE + 0x400;

        fn sys(&mut self, s: Sysno, a: [u64; 6]) -> i64 {
            super::super::testutil::call(&self.k, &mut self.cx, &mut self.mem, &mut self.v, s, a)
        }

        /// `s` with `path` as its second argument (after `AT_FDCWD`).
        fn at(&mut self, s: Sysno, path: &str, rest: [u64; 4]) -> i64 {
            super::super::testutil::put_str(&mut self.mem, Self::P, path);
            let [a, b, c, d] = rest;
            self.sys(s, [AT_FDCWD as u64, Self::P, a, b, c, d])
        }

        fn create(&mut self, path: &str, mode: u64) {
            let fd = self.at(Sysno::Openat, path, [0o101, mode, 0, 0]);
            assert!(fd >= 0, "{path}: {fd}");
            self.sys(Sysno::Close, [fd as u64, 0, 0, 0, 0, 0]);
        }
    }

    /// Through the dispatcher: what root makes, a user dropped to uid 1000
    /// can't get at, and root itself only can't execute.
    #[test]
    fn path_calls_are_checked_for_a_user_and_not_for_root() {
        use super::super::testutil::{e, put_str, setup};
        const O_WRONLY: u64 = 1;
        const O_CREAT_WRONLY: u64 = 0o101;
        const O_PATH: u64 = 0o10_000_000;
        let (k, mem, v, cx) = setup();
        let mut t = T { k, mem, v, cx };
        t.cx.cur.umask = 0;
        // (A fresh tmpfs's root is 1777.)
        assert_eq!(t.at(Sysno::Fchmodat, "/", [0o755, 0, 0, 0]), 0);
        t.create("/secret", 0o600);
        t.create("/plain", 0o644);
        assert_eq!(t.at(Sysno::Mkdirat, "/closed", [0o700, 0, 0, 0]), 0);
        t.create("/closed/inner", 0o644);
        assert_eq!(t.at(Sysno::Mkdirat, "/tmp", [0o1777, 0, 0, 0]), 0);
        t.create("/tmp/roots", 0o666);
        // Root: everything but executing a file with no execute bit.
        assert_eq!(
            t.at(Sysno::Faccessat, "/plain", [1, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(t.at(Sysno::Faccessat, "/plain", [6, 0, 0, 0]), 0);
        assert_eq!(t.at(Sysno::Faccessat, "/closed", [1, 0, 0, 0]), 0);

        assert_eq!(t.sys(Sysno::Setresuid, [1000, 1000, 1000, 0, 0, 0]), 0);
        assert_eq!(
            t.at(Sysno::Openat, "/secret", [0, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert!(t.at(Sysno::Openat, "/secret", [O_PATH, 0, 0, 0]) >= 0);
        assert_eq!(
            t.at(Sysno::Faccessat, "/secret", [4, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(t.at(Sysno::Faccessat, "/secret", [0, 0, 0, 0]), 0);
        assert!(t.at(Sysno::Openat, "/plain", [0, 0, 0, 0]) >= 0);
        assert_eq!(
            t.at(Sysno::Openat, "/plain", [O_WRONLY, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(
            t.at(Sysno::Openat, "/closed/inner", [0, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(
            t.at(Sysno::Newfstatat, "/closed/inner", [T::BUF, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(
            t.at(Sysno::Mkdirat, "/new", [0o755, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(
            t.at(Sysno::Openat, "/new", [O_CREAT_WRONLY, 0o644, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(
            t.at(Sysno::Unlinkat, "/plain", [0, 0, 0, 0]),
            e(Errno::EACCES)
        );
        // In a sticky directory: its own file is made, written and goes; root's stays.
        let fd = t.at(Sysno::Openat, "/tmp/mine", [O_CREAT_WRONLY, 0o444, 0, 0]);
        assert!(fd >= 0);
        put_str(&mut t.mem, T::BUF, "hi");
        assert_eq!(t.sys(Sysno::Write, [fd as u64, T::BUF, 2, 0, 0, 0]), 2);
        assert_eq!(
            t.at(Sysno::Openat, "/tmp/mine", [O_WRONLY, 0, 0, 0]),
            e(Errno::EACCES)
        );
        assert_eq!(t.at(Sysno::Unlinkat, "/tmp/mine", [0, 0, 0, 0]), 0);
        assert_eq!(
            t.at(Sysno::Unlinkat, "/tmp/roots", [0, 0, 0, 0]),
            e(Errno::EPERM)
        );
    }
}
