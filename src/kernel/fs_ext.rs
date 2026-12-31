//! Breadth for the filesystem syscalls: the `*at` family, `statfs`, xattr
//! stubs, and permission/ownership/timestamp no-ops.
//!
//! These mirror the core handlers in the parent module (`sys_openat`,
//! `sys_newfstatat`, …): read the guest path with [`read_path`], resolve it
//! with [`Kernel::resolve_path`] (honoring `AT_FDCWD`), and delegate to the
//! [`crate::fs::MountTable`]. Handlers for state nixvm does not model yet
//! (permissions, ownership, timestamps, extended attributes) accept the call
//! and either succeed or report the benign "unset" error.

use crate::abi::errno::Errno;
use crate::fs::{MountTable, NodeKind, OpenPath, TaskPart};
use crate::vcpu::GuestMemory;

use super::namei::{Detour, Opening};
use super::orphan::ORPHAN_PREFIX;
use super::{AT_FDCWD, Fd, Kernel, ServiceCtx, Shared, err, io_errno, read_path, stat};

mod overlay;

/// `unlinkat` flag: remove a directory, like `rmdir(2)`.
const AT_REMOVEDIR: u64 = 0x200;

/// What the name one of two exchanged entries passes through ends with
/// (`RENAME_EXCHANGE` is three renames here).
pub(super) const EXCHANGE_SUFFIX: &str = ".__nixvm_xchg__";

impl Kernel {
    /// `mount(source, target, fstype, flags, data)`. The in-memory pseudo
    /// filesystems really mount (`tmpfs`/`ramfs`, `proc`, `sysfs`,
    /// `devtmpfs`), stacking over the target directory until `umount`; the
    /// remount, bind and move variants work, as does propagation (shared, slave,
    /// private and unbindable mounts); the kernel's other virtual filesystems (`devpts`, `mqueue`, `cgroup2`, `debugfs`, `binfmt_misc`,
    /// …, which nixvm already provides or doesn't model) are accepted as
    /// no-ops; a filesystem that needs a block device (`ext4`, `vfat`, …) is
    /// `ENODEV` — there are none. Root only (`EPERM`); the target must be an
    /// existing directory.
    pub(super) fn sys_mount(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        a: &[u64; 6],
        mem: &GuestMemory,
        namespace: Option<super::ns::NamespaceFile>,
    ) -> i64 {
        const MS_REMOUNT: u64 = 32;
        const MS_BIND: u64 = 4096;
        const MS_MOVE: u64 = 8192;
        const MS_PROPAGATION: u64 = (1 << 17) | (1 << 18) | (1 << 19) | (1 << 20);
        let (target, fstype, flags) = (a[1], a[2], a[3]);
        if !self.may_administer(cx, cx.cur.ns.mnt) {
            return err(Errno::EPERM);
        }
        let Some(rel) = read_path(mem, target) else {
            return err(Errno::EFAULT);
        };
        let abs = match self.lookup_at(vfs, cx, AT_FDCWD, &rel, true) {
            Ok(p) => p,
            Err(e) => return e,
        };
        if self.trace {
            self.trace_line(format!(
                "[mount] pid={} target {rel:?} -> {abs:?} flags={flags:#x}",
                cx.cur.pid
            ));
        }
        match vfs.stat(&abs) {
            Some(st) if st.kind == NodeKind::Dir => {}
            Some(_) if flags & (MS_BIND | MS_PROPAGATION | MS_REMOUNT | MS_MOVE) != 0 => {}
            Some(_) => return err(Errno::ENOTDIR),
            None => return err(Errno::ENOENT),
        }
        const MS_RDONLY: u64 = 1;
        const MS_REC: u64 = 0x4000;
        if flags & MS_REMOUNT != 0 {
            // A remount changes how the existing mount behaves: here, read-only.
            return match vfs.set_read_only(&abs, flags & MS_RDONLY != 0) {
                Ok(()) => 0,
                Err(e) => io_errno(&e),
            };
        }
        if let Some(namespace) = namespace {
            if vfs.stat(&abs).is_some_and(|a| a.kind == NodeKind::Dir) {
                return err(Errno::ENOTDIR);
            }
            vfs.mount_guest(&abs, Box::new(namespace));
            return 0;
        }
        if flags & (MS_BIND | MS_MOVE) != 0 {
            let Some(source) = read_path(mem, a[0]) else {
                return err(Errno::EFAULT);
            };
            if source.is_empty() {
                return err(Errno::ENOENT); // `kern_path("")`
            }
            let source = match self.lookup_at(vfs, cx, AT_FDCWD, &source, true) {
                Ok(p) => p,
                Err(e) => return e,
            };
            if vfs.stat(&source).is_none() {
                return err(Errno::ENOENT);
            }
            let moved = if flags & MS_BIND != 0 {
                vfs.bind(&source, &abs, flags & MS_REC != 0)
            } else {
                vfs.move_mount(&source, &abs)
            };
            return match moved {
                Ok(()) => 0,
                Err(e) => io_errno(&e),
            };
        }
        // Propagation: exactly one type, on a mount point, and with MS_REC on
        // everything below it too.
        if flags & MS_PROPAGATION != 0 {
            use crate::fs::Propagation;
            let kind = match flags & MS_PROPAGATION {
                f if f == 1 << 20 => Propagation::Shared,
                f if f == 1 << 19 => Propagation::Slave,
                f if f == 1 << 18 => Propagation::Private,
                f if f == 1 << 17 => Propagation::Unbindable,
                _ => return err(Errno::EINVAL),
            };
            return match vfs.set_propagation(&abs, kind, flags & MS_REC != 0) {
                Ok(()) => 0,
                Err(e) => io_errno(&e),
            };
        }
        let fstype = if fstype == 0 {
            String::new()
        } else {
            match mem.read_cstr(fstype, 64) {
                Ok(b) => String::from_utf8_lossy(&b).into_owned(),
                Err(_) => return err(Errno::EFAULT),
            }
        };
        let mut fs: Box<dyn crate::fs::MountFs> = match fstype.as_str() {
            "overlay" => {
                return self.mount_overlay(vfs, cx, mem, &abs, flags & MS_RDONLY != 0, a[4]);
            }
            "tmpfs" | "ramfs" => Box::new(crate::fs::TmpFs::new()),
            "proc" => Box::new(crate::fs::ProcFs::with_resources(self.resources.clone())),
            "sysfs" => Box::new(crate::fs::SysFs::with_resources(self.resources.clone())),
            "devtmpfs" => Box::new(crate::fs::DevFs::new()),
            "cgroup2" => {
                let root = match self.cgroup_mount_root(cx) {
                    Ok(root) => root,
                    Err(e) => return e,
                };
                self.cgroup_mounted
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                Box::new(crate::fs::CgroupFs::new(self.cgroups.clone(), root))
            }
            "devpts" | "mqueue" | "securityfs" | "debugfs" | "tracefs" | "bpf" | "fusectl"
            | "configfs" | "pstore" | "efivarfs" | "binfmt_misc" | "hugetlbfs" | "autofs"
            | "rpc_pipefs" => return 0,
            // cgroup v1 isn't offered either: there's one v2 hierarchy, as on a
            // system booted with cgroup_no_v1=all.
            _ => return err(Errno::ENODEV),
        };
        if matches!(fstype.as_str(), "tmpfs" | "ramfs") {
            self.tmpfs_root(fs.as_mut(), cx, a[4], mem);
        }
        vfs.mount_guest_with_mode(&abs, fs, flags & MS_RDONLY != 0);
        0
    }

    /// A new tmpfs's root belongs to who mounted it, with the `mode=`, `uid=`
    /// and `gid=` its options give (Linux's `shmem_fill_super`).
    fn tmpfs_root(
        &self,
        fs: &mut dyn crate::fs::MountFs,
        cx: &ServiceCtx,
        data: u64,
        mem: &GuestMemory,
    ) {
        use super::userns::IdKind;
        let opts = if data == 0 {
            String::new()
        } else {
            mem.read_cstr(data, 4096)
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .unwrap_or_default()
        };
        let (mut uid, mut gid) = (cx.cur.creds.fsuid, cx.cur.creds.fsgid);
        let mut mode = None;
        for opt in opts.split(',') {
            match opt.split_once('=') {
                Some(("mode", v)) => mode = u32::from_str_radix(v, 8).ok(),
                Some(("uid", v)) => uid = v.parse().unwrap_or(uid),
                Some(("gid", v)) => gid = v.parse().unwrap_or(gid),
                _ => {}
            }
        }
        let (uid, gid) = {
            let users = self.users.lock().unwrap();
            let ns = cx.cur.ns.user;
            (
                users.kernel_id(ns, IdKind::Uid, uid),
                users.kernel_id(ns, IdKind::Gid, gid),
            )
        };
        if uid != 0 || gid != 0 {
            let _ = fs.set_owner("", Some(uid), Some(gid));
        }
        // Linux's default for a tmpfs root is 1777.
        let _ = fs.set_mode("", mode.unwrap_or(0o1777) & 0o7777);
    }

    /// `mount_setattr(2)` applies a mount attribute to one mount or
    /// recursively to a tree. Docker uses this for recursive read-only binds.
    pub(super) fn sys_mount_setattr(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        args: &[u64; 6],
        mem: &GuestMemory,
    ) -> i64 {
        use crate::fs::Propagation;
        const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
        const AT_NO_AUTOMOUNT: u64 = 0x800;
        const AT_EMPTY_PATH: u64 = 0x1000;
        const AT_RECURSIVE: u64 = 0x8000;
        const MOUNT_ATTR_RDONLY: u64 = 1;
        const ATTR_SIZE: u64 = 32;
        let (dirfd, flags, attr, size) = (i64::from(args[0] as i32), args[2], args[3], args[4]);
        if !self.may_administer(cx, cx.cur.ns.mnt) {
            return err(Errno::EPERM);
        }
        if flags & !(AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT | AT_EMPTY_PATH | AT_RECURSIVE) != 0
            || size < ATTR_SIZE
        {
            return err(Errno::EINVAL);
        }
        if size > 4096 {
            return err(Errno::E2BIG);
        }
        let Ok(bytes) = mem.read_vec(attr, size as usize) else {
            return err(Errno::EFAULT);
        };
        if bytes[ATTR_SIZE as usize..].iter().any(|&v| v != 0) {
            return err(Errno::E2BIG);
        }
        let field = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        let (set, clear) = (field(0), field(8));
        // Never report success for mount restrictions that the VFS
        // cannot enforce, or for an unsupported id-mapped mount.
        if (set | clear) & !MOUNT_ATTR_RDONLY != 0 {
            return err(Errno::EINVAL);
        }
        let propagation = match field(16) {
            0 => None,
            0x10_0000 => Some(Propagation::Shared),
            0x8_0000 => Some(Propagation::Slave),
            0x4_0000 => Some(Propagation::Private),
            0x2_0000 => Some(Propagation::Unbindable),
            _ => return err(Errno::EINVAL),
        };
        let Some(rel) = read_path(mem, args[1]) else {
            return err(Errno::EFAULT);
        };
        let abs = if rel.is_empty() {
            if flags & AT_EMPTY_PATH == 0 {
                return err(Errno::ENOENT);
            }
            match Self::empty_path_target(cx, dirfd) {
                Ok(p) => p,
                Err(e) => return e,
            }
        } else {
            match self.lookup_at(vfs, cx, dirfd, &rel, flags & AT_SYMLINK_NOFOLLOW == 0) {
                Ok(p) => p,
                Err(e) => return e,
            }
        };
        if vfs.stat(&abs).is_none() {
            return err(Errno::ENOENT);
        }
        let recursive = flags & AT_RECURSIVE != 0;
        if set | clear != 0
            && let Err(e) = vfs.set_tree_read_only(&abs, set != 0, recursive)
        {
            return io_errno(&e);
        }
        if let Some(kind) = propagation
            && let Err(e) = vfs.set_propagation(&abs, kind, recursive)
        {
            return io_errno(&e);
        }
        0
    }

    /// `chroot(path)`: make `path` this task's root. Later paths resolve below it,
    /// including absolute symlinks, and `..` stops there. Root only.
    pub(super) fn sys_chroot(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        path: u64,
        mem: &GuestMemory,
    ) -> i64 {
        if !cx.cur.caps.has(super::caps::CAP_SYS_CHROOT) {
            return err(Errno::EPERM);
        }
        let Some(rel) = read_path(mem, path) else {
            return err(Errno::EFAULT);
        };
        match self.directory_at(vfs, cx, &rel) {
            Ok(dir) => {
                cx.cur.root = dir;
                0
            }
            Err(e) => e,
        }
    }

    /// `pivot_root(new_root, put_old)`: swap the namespace's root. The programs
    /// of the namespace's tasks are names, not references, so they're rewritten
    /// to match; the mount table sees to what is held open itself.
    pub(super) fn sys_pivot_root(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        new_root: u64,
        put_old: u64,
        mem: &GuestMemory,
    ) -> i64 {
        if !self.may_administer(cx, cx.cur.ns.mnt) {
            return err(Errno::EPERM);
        }
        // From inside a chroot this isn't allowed, as on Linux.
        if &*cx.cur.root.get() != "/" || cx.cur.ns.mnt == 0 {
            return err(Errno::EINVAL);
        }
        let (Some(new_root), Some(put_old)) = (read_path(mem, new_root), read_path(mem, put_old))
        else {
            return err(Errno::EFAULT);
        };
        if new_root.is_empty() || put_old.is_empty() {
            return err(Errno::ENOENT); // `getname`
        }
        let mut vfs = self.vfs_for(cx);
        let follow =
            |this: &Self, vfs: &mut MountTable, p: &str| this.lookup_at(vfs, cx, AT_FDCWD, p, true);
        let new_root = match follow(self, &mut vfs, &new_root) {
            Ok(p) => p,
            Err(e) => return e,
        };
        let put_old = match follow(self, &mut vfs, &put_old) {
            Ok(p) => p,
            Err(e) => return e,
        };
        for dir in [&new_root, &put_old] {
            match vfs.stat(dir) {
                Some(st) if st.kind == NodeKind::Dir => {}
                Some(_) => return err(Errno::ENOTDIR),
                None => return err(Errno::ENOENT),
            }
        }
        let ns = cx.cur.ns.mnt;
        let mut cwds = Vec::new();
        for p in sh.procs.iter().flatten() {
            if p.info.ns.mnt == ns {
                cwds.push(p.info.fs);
            }
        }
        cwds.sort_unstable();
        cwds.dedup();
        let mut dirs = vec![&mut cx.cur.cwd];
        for (i, fs) in sh.cwd_tables.iter_mut().enumerate() {
            if let Some(fs) = fs.as_mut().filter(|_| cwds.binary_search(&i).is_ok()) {
                dirs.extend([&mut fs.cwd, &mut fs.root]);
            }
        }
        let were: Vec<_> = dirs.iter().map(|d| d.get()).collect();
        let map = match vfs.pivot_root(&new_root, &put_old) {
            Ok(map) => map,
            Err(e) => return io_errno(&e),
        };
        drop(vfs);
        // What is at the new root is at `/`, by that name, though the old root may
        // be on top there. A directory at the old root is too, rather than with
        // the old root, which is what makes `pivot_root(".", ".")` usable.
        for (dir, was) in dirs.into_iter().zip(were) {
            if &*was != "/" && map.translate(&was) == "/" {
                *dir = OpenPath::root();
            }
        }
        cx.cur.exe = map.translate(&cx.cur.exe);
        for p in sh.procs.iter_mut().flatten() {
            if p.info.ns.mnt == ns {
                p.info.exe = map.translate(&p.info.exe);
            }
        }
        0
    }

    /// `umount2(target, flags)`: remove a mount. The VM's own in its first namespace
    /// are busy (`EBUSY`), and a non-mount-point `EINVAL`. With `MNT_DETACH` what's
    /// below it goes too, and files open there keep working.
    pub(super) fn sys_umount2(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        target: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const MNT_DETACH: u64 = 2;
        // MNT_FORCE | MNT_DETACH | MNT_EXPIRE | UMOUNT_NOFOLLOW.
        if flags & !0xf != 0 || (flags & 4 != 0 && flags & 3 != 0) {
            return err(Errno::EINVAL);
        }
        if !self.may_administer(cx, cx.cur.ns.mnt) {
            return err(Errno::EPERM);
        }
        let Some(rel) = read_path(mem, target) else {
            return err(Errno::EFAULT);
        };
        if rel.is_empty() {
            return err(Errno::ENOENT); // `getname`
        }
        let mut vfs = self.vfs_for(cx);
        let abs = match self.lookup_at(&mut vfs, cx, AT_FDCWD, &rel, flags & 8 == 0) {
            Ok(p) => p,
            Err(e) => return e,
        };
        let dev = self.fsn_unmounting(&mut vfs, &abs);
        let unmounted = vfs.unmount(&abs, flags & MNT_DETACH != 0);
        if unmounted.is_ok() {
            // Files found there may be other files under the same names now.
            mem.allocator().lock().unwrap().forget_kept();
            // Who watched files of a filesystem that is gone hears of it.
            self.fsn_unmounted(&mut vfs, dev);
        }
        let moved = match unmounted {
            Ok(Some(moved)) => moved,
            Ok(None) => return 0,
            Err(e) => return io_errno(&e),
        };
        let ns = cx.cur.ns.mnt;
        // What is held in the detached tree still is. A working directory at `/`
        // is there by name, and goes with a stacked old root that is dropped;
        // the root itself stays.
        let mut go_along = |cwd: &mut OpenPath| {
            if &*cwd.get() == "/" {
                let to = moved.translate("/");
                if to != "/" {
                    *cwd = vfs.open_path(&to);
                }
            }
        };
        go_along(&mut cx.cur.cwd);
        let mut cwds = Vec::new();
        for p in sh.procs.iter().flatten() {
            if p.info.ns.mnt == ns {
                cwds.push(p.info.fs);
            }
        }
        for c in cwds {
            if let Some(Some(fs)) = sh.cwd_tables.get_mut(c) {
                go_along(&mut fs.cwd);
            }
        }
        Self::collect_unused_hidden_mounts(sh, cx, &mut vfs);
        0
    }

    /// Drop the hidden mounts (detached, or carried across `setns`) that no open
    /// file, mapping or working directory refers to any more.
    pub(super) fn collect_unused_hidden_mounts(sh: &Shared, cx: &ServiceCtx, vfs: &mut MountTable) {
        let in_use: Vec<_> = sh
            .cwd_tables
            .iter()
            .flatten()
            .flat_map(|fs| [fs.cwd.get(), fs.root.get()])
            .chain([cx.cur.cwd.get(), cx.cur.root.get()])
            .collect();
        vfs.collect_detached(&in_use.iter().map(|p| &**p).collect::<Vec<_>>());
    }

    /// The task just joined mount namespace `cx.cur.ns.mnt` from `old`: keep its
    /// open files on the files they were opened on, which the same paths may
    /// not name here. (Its mappings' are written back wherever they are.)
    pub(super) fn carry_open_files(&self, sh: &Shared, cx: &mut ServiceCtx, old: u32) {
        if old == cx.cur.ns.mnt {
            return;
        }
        let mut paths: Vec<String> = cx
            .cur
            .fds
            .iter()
            .filter_map(|(_, fd)| match fd {
                Fd::File { path, .. } | Fd::Dir { path, .. } => Some(path.to_string()),
                _ => None,
            })
            .collect();
        paths.sort();
        paths.dedup();
        let mut vfs = self.vfs_for(cx);
        let mut peers: Vec<_> = sh
            .procs
            .iter()
            .flatten()
            .filter(|p| {
                p.info.pid != cx.cur.pid
                    && p.info.files == cx.cur.files
                    && p.info.ns.mnt != cx.cur.ns.mnt
            })
            .map(|p| p.info.ns.mnt)
            .collect();
        peers.sort_unstable();
        peers.dedup();
        let carried = vfs.carry_shared(old, &paths, &peers);
        let moved: std::collections::BTreeMap<String, String> = paths
            .into_iter()
            .zip(carried)
            .filter_map(|(from, to)| Some((from, to?)))
            .collect();
        cx.cur.fds.rewrite_paths(&mut |p| {
            // (A removed file's name leads nowhere, here or there.)
            match moved.get(&*p.get()).filter(|_| p.removed().is_none()) {
                Some(to) => vfs.open_path(to),
                None => p.clone(),
            }
        });
        Self::collect_unused_hidden_mounts(sh, cx, &mut vfs);
    }

    /// Descriptors have just come to the task from another (`SCM_RIGHTS`,
    /// `pidfd_getfd`, a seccomp supervisor's `ADDFD`): those opened in another
    /// mount namespace are found in this one's mounts from now on.
    pub(super) fn adopt_open_files(&self, cx: &mut ServiceCtx) {
        let mut vfs = self.vfs_for(cx);
        if vfs.namespace_count() <= 1 {
            return;
        }
        let ns = cx.cur.ns.mnt;
        cx.cur.fds.rewrite_paths(&mut |p| {
            if p.ns() == ns {
                p.clone()
            } else {
                vfs.open_in(p, ns)
            }
        });
    }

    /// `statfs(path, buf)` — write a plausible `struct statfs` for the
    /// filesystem containing `path`.
    pub(super) fn sys_statfs(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        pathptr: u64,
        buf: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        match self.file_at(vfs, cx, AT_FDCWD, &rel, true) {
            Ok(abs) => write_statfs_or_fault(mem, buf, vfs, abs.as_deref()),
            Err(e) => e,
        }
    }

    /// `fstatfs(fd, buf)` — as `statfs`, keyed by an open fd.
    pub(super) fn sys_fstatfs(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        buf: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let path = match cx.cur.fds.get(fd as i32) {
            None => return err(Errno::EBADF),
            Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => Some(path.clone()),
            Some(Fd::Namespace { .. }) => {
                return if mem
                    .write(buf, &stat::encode_statfs(stat::fs_magic("nsfs")))
                    .is_ok()
                {
                    0
                } else {
                    err(Errno::EFAULT)
                };
            }
            Some(_) => None,
        };
        let mut vfs = self.vfs_for(cx);
        let path = path.map(|p| p.get());
        write_statfs_or_fault(mem, buf, &mut vfs, path.as_deref())
    }

    /// Everything visible from this task, with the numbers it knows them by. Threads
    /// don't get an entry of their own at the top level, on Linux or here.
    /// With them, the directories of the tasks (as this one numbers them) of
    /// `parts`, with those parts of them, which are more work to tell: each
    /// has to be one this one may trace (`EACCES`). `EAGAIN` if another CPU
    /// has what tells of one for now.
    #[allow(clippy::type_complexity)]
    pub(super) fn visible_tasks(
        &self,
        cx: &ServiceCtx,
        parts: &[(u32, TaskPart)],
        mem: &GuestMemory,
    ) -> Result<(Vec<crate::fs::ProcTask>, Vec<crate::fs::ProcSelf>), i64> {
        use super::RunState;
        let sh = self.shared.lock().unwrap();
        let describe = |info: &super::ProcInfo| {
            let pid = self.visible_pid(cx, info.tgid) as u32;
            if pid == 0 {
                return Ok(None);
            }
            let traceable = self.may_trace_proc(cx, info);
            let (owner, status_ids, id_files) = {
                let users = self.users.lock().unwrap();
                let (owner, ids) = Self::task_ids(&users, cx.cur.ns.user, info);
                let (u, g, s) = users.identity_files(info.ns.user);
                (owner, ids, [u, g, s])
            };
            Ok(Some(crate::fs::ProcTask {
                pid,
                oom_score_adj: info
                    .oom_score_adj
                    .load(std::sync::atomic::Ordering::Relaxed),
                ppid: self.visible_pid(cx, info.ppid) as u32,
                tracer: self.visible_pid(cx, info.tracer()) as u32,
                comm: info.comm.clone(),
                cmdline: info.cmdline.clone(),
                state: match info.run {
                    // A killable wait (TASK_KILLABLE) reads as D, as Linux shows it.
                    RunState::Running if info.asleep() && info.seccomp.killable_wait() => 'D',
                    RunState::Running if info.asleep() => 'S',
                    RunState::Running => 'R',
                    RunState::Stopped(_) => 'T',
                    RunState::Traced => 't',
                    RunState::Zombie(_) => 'Z',
                },
                uid: owner.0,
                gid: owner.1,
                status_ids,
                id_files,
                cgroup: self.cgroup_line(cx, info.pid),
                sandbox: sandbox_of(info),
                syscall: if !traceable {
                    String::new()
                } else if info.asleep() || info.run != RunState::Running {
                    syscall_line(info)
                } else {
                    "running\n".to_string()
                },
                auxv: if traceable {
                    info.auxv.clone()
                } else {
                    Vec::new()
                },
                // Memory sorts before the task list. Retry the syscall
                // if a concurrent reader holds it instead of reporting EOF.
                maps: if !traceable || !parts.contains(&(pid, TaskPart::Maps)) {
                    String::new()
                } else if info.mm == cx.cur.mm {
                    Self::render_maps(cx, mem)
                } else if let Some(space) = sh.spaces.get(info.mm) {
                    let m = space.try_lock().map_err(|_| err(Errno::EAGAIN))?;
                    Self::render_maps(cx, &m)
                } else {
                    String::new()
                },
                traceable,
            }))
        };
        let processes = || {
            sh.procs
                .iter()
                .flatten()
                .map(|p| &p.info)
                // SMP leaves an in-flight stand-in for the current task.
                .filter(|info| info.pid != cx.cur.pid)
                .chain([&cx.cur])
                .filter(|info| !info.is_thread)
        };
        let tasks = processes()
            .filter_map(|info| describe(info).transpose())
            .collect::<Result<Vec<_>, i64>>()?;
        let mut others = Vec::new();
        for info in processes() {
            let pid = self.visible_pid(cx, info.tgid) as u32;
            let asked = |part| parts.contains(&(pid, part));
            if pid == 0 || !parts.iter().any(|(p, _)| *p == pid) {
                continue;
            }
            if !self.may_trace_proc(cx, info) {
                return Err(err(Errno::EACCES));
            }
            // A zombie has let go of all it held.
            let live = !matches!(info.run, RunState::Zombie(_));
            let nothing = super::FdTable::default();
            // A running task's descriptors and directories are checked out.
            let busy = || err(Errno::EAGAIN);
            let fds = if !live || !asked(TaskPart::Fds) {
                &nothing
            } else if info.files == cx.cur.files {
                &cx.cur.fds
            } else {
                let table = sh.file_tables.get(info.files).ok_or_else(busy)?;
                table.as_ref().ok_or_else(busy)?
            };
            // (Another mount namespace's paths lead elsewhere here.)
            let seen = info.ns.mnt == cx.cur.ns.mnt;
            let (cwd, root) = if !live || !seen || !asked(TaskPart::Cwd) {
                (None, None)
            } else if info.fs == cx.cur.fs {
                (Some(&cx.cur.cwd), Some(&cx.cur.root))
            } else {
                let fs = sh.cwd_tables.get(info.fs).ok_or_else(busy)?;
                let fs = fs.as_ref().ok_or_else(busy)?;
                (Some(&fs.cwd), Some(&fs.root))
            };
            let mut of = self.proc_task_live(cx, info, fds, cwd, root);
            of.tids = self.visible_thread_ids(cx, &sh, info.tgid);
            if !live {
                of.exe.clear();
            }
            of.maps = tasks
                .iter()
                .find(|t| t.pid == pid)
                .map(|t| t.maps.clone())
                .unwrap_or_default();
            others.push(of);
        }
        Ok((tasks, others))
    }

    /// The threads of process `tgid`, as this task numbers them.
    pub(super) fn visible_thread_ids(&self, cx: &ServiceCtx, sh: &Shared, tgid: i32) -> Vec<u32> {
        use super::RunState;
        let mut tids: Vec<u32> = sh
            .procs
            .iter()
            .flatten()
            .map(|p| &p.info)
            .filter(|i| i.tgid == tgid && !matches!(i.run, RunState::Zombie(_)))
            .chain((cx.cur.tgid == tgid).then_some(&cx.cur))
            .map(|i| self.visible_pid(cx, i.pid) as u32)
            .filter(|&t| t != 0)
            .collect();
        tids.sort_unstable();
        tids.dedup();
        tids
    }

    /// Build the live `/proc/self` view (comm, cmdline, exe, cwd, pid/ppid, open
    /// fds) for the running task, so procfs renders the real running program
    /// instead of the boot-time placeholder. Called just before a `/proc` read.
    pub(super) fn proc_self_live(&self, cx: &ServiceCtx) -> crate::fs::ProcSelf {
        crate::fs::ProcSelf {
            status_ids: self.status_id_lines(cx),
            ..self.proc_task_live(
                cx,
                &cx.cur,
                &cx.cur.fds,
                Some(&cx.cur.cwd),
                Some(&cx.cur.root),
            )
        }
    }

    /// The links of another task's `/proc` directory that lead to a file by
    /// what they read as no path leads to, and that file.
    fn hidden_links_of(
        cx: &ServiceCtx,
        info: &super::ProcInfo,
        fds: &super::FdTable,
        dirs: [(&str, Option<&OpenPath>); 2],
    ) -> Vec<(String, OpenPath)> {
        // (The running task's own are known to the lookup, and paths in
        // another mount namespace lead elsewhere here.)
        if info.tgid == cx.cur.tgid || info.ns.mnt != cx.cur.ns.mnt {
            return Vec::new();
        }
        let hidden = |p: &str| p.contains(ORPHAN_PREFIX) || super::memfd_display(p).is_some();
        let exe = info.exe_path();
        let exe = hidden(&exe).then(|| ("exe".to_string(), exe.as_str().into()));
        let fds = fds.iter().filter_map(|(n, fd)| match fd {
            Fd::File { path, .. } | Fd::Dir { path, .. }
                if hidden(&path.get()) || path.removed().is_some() =>
            {
                Some((format!("fd/{n}"), path.clone()))
            }
            _ => None,
        });
        // (Removed, or with something mounted over it.)
        let dirs = dirs.into_iter().filter_map(|(link, dir)| {
            let dir = dir.filter(|d| *d.shown() != *d.get() || d.removed().is_some())?;
            Some((link.to_string(), dir.clone()))
        });
        exe.into_iter().chain(fds).chain(dirs).collect()
    }

    /// [`Self::proc_self_live`] of task `info`, with these descriptors and
    /// directories, for the running one to read.
    fn proc_task_live(
        &self,
        cx: &ServiceCtx,
        info: &super::ProcInfo,
        fds: &super::FdTable,
        cwd: Option<&OpenPath>,
        root: Option<&OpenPath>,
    ) -> crate::fs::ProcSelf {
        // (Only `getcwd` says of one that it is unreachable.)
        let shown = |dir: Option<&OpenPath>| {
            let shown = dir.map(|dir| Self::cwd_shown(cx, dir)).unwrap_or_default();
            match shown.strip_prefix("(unreachable)") {
                Some(path) => path.to_string(),
                None => shown,
            }
        };
        let (uid_map, gid_map, setgroups) = self.users.lock().unwrap().identity_files(info.ns.user);
        let boot = self.guest_monotonic();
        crate::fs::ProcSelf {
            uptime: Some(self.uptime(cx)),
            btime: Some(crate::clock::now_unix().saturating_sub(boot).as_secs()),
            tasks: Vec::new(),
            uid_map,
            gid_map,
            setgroups,
            timens_offsets: super::userns::render_time_offsets(self.time_offsets_of(info.ns.time)),
            limits: render_limits(&info.rlimits),
            hostname: String::new(),
            domainname: String::new(),
            cgroup: self.cgroup_line(cx, info.pid),
            mounts: Vec::new(),
            comm: info.comm.clone(),
            cmdline: info.cmdline.clone(),
            exe: Self::as_seen_from_root(cx, &self.open_name(&info.exe_path())),
            held: Self::hidden_links_of(cx, info, fds, [("cwd", cwd), ("root", root)]),
            cwd: shown(cwd),
            root: shown(root),
            pid: self.visible_pid(cx, info.tgid) as u32,
            ppid: self.visible_pid(cx, info.ppid) as u32,
            owner: {
                let users = self.users.lock().unwrap();
                Self::task_ids(&users, cx.cur.ns.user, info).0
            },
            tid: self.visible_pid(cx, info.pid) as u32,
            tids: Vec::new(),
            status_ids: String::new(),
            status_security: format!("{}{}", info.caps.status_lines(), sandbox_of(info).lines()),
            tracer: self.visible_pid(cx, info.tracer()) as u32,
            fds: fds
                .iter()
                .map(|(n, fd)| {
                    let to = match fd {
                        Fd::File { path, .. } if path.get().contains(ORPHAN_PREFIX) => {
                            self.open_name(&path.get())
                        }
                        _ => fd_link_target(fd),
                    };
                    (n as u32, Self::as_seen_from_root(cx, &to))
                })
                .collect(),
            auxv: info.auxv.clone(),
            arch: Some(self.arch),
            compat32: cx.cur.personality & 0xff == super::PER_LINUX32,
            cpu: self.cpu_features,
            syscall: syscall_line(info),
            seccomp_logged: Some(super::seccomp::logged_names(
                self.seccomp_logged
                    .load(std::sync::atomic::Ordering::Relaxed),
            )),
            mmap_min_addr: Some(
                self.mmap_min_addr
                    .load(std::sync::atomic::Ordering::Relaxed),
            ),
            inotify_limits: Some(self.inotify_limits()),
            fdinfo: fds
                .iter()
                .filter_map(|(n, fd)| match fd {
                    Fd::Inotify(file) => Some((n as u32, file.fdinfo())),
                    _ => None,
                })
                .collect(),
            maps: String::new(),
        }
    }

    /// A task's effective ids as the VM sees them, which own its `/proc/<pid>`,
    /// and its `status` id lines as user namespace `reader` sees them.
    fn task_ids(
        users: &super::userns::UserNamespaces,
        reader: u32,
        info: &super::ProcInfo,
    ) -> ((u32, u32), String) {
        use super::userns::IdKind;
        use std::fmt::Write as _;
        let ns = info.ns.user;
        let global = |kind, id| users.kernel_id(ns, kind, id);
        let seen = |kind, id| users.seen_from_global(reader, kind, global(kind, id));
        let c = info.creds;
        let line = |kind, ids: [u32; 4]| ids.map(|id| seen(kind, id).to_string()).join("\t");
        // Supplementary groups are kept as the VM sees them.
        let mut groups = String::new();
        for &g in &info.groups {
            let _ = write!(
                groups,
                "{} ",
                users.seen_from_global(reader, IdKind::Gid, g)
            );
        }
        let ids = format!(
            "Uid:\t{}\nGid:\t{}\nGroups:\t{groups}\n{}NoNewPrivs:\t{}\nSeccomp:\t{}\n",
            line(IdKind::Uid, [c.ruid, c.euid, c.suid, c.fsuid]),
            line(IdKind::Gid, [c.rgid, c.egid, c.sgid, c.fsgid]),
            info.caps.status_lines(),
            u8::from(info.no_new_privs),
            info.seccomp.mode()
        );
        (
            (global(IdKind::Uid, c.euid), global(IdKind::Gid, c.egid)),
            ids,
        )
    }

    /// `status`'s `Uid:`, `Gid:` and `Groups:` lines, in the reader's user
    /// namespace.
    fn status_id_lines(&self, cx: &ServiceCtx) -> String {
        use std::fmt::Write as _;
        let c = cx.cur.creds;
        let mut out = format!(
            "Uid:\t{}\t{}\t{}\t{}\nGid:\t{}\t{}\t{}\t{}\nGroups:\t",
            c.ruid, c.euid, c.suid, c.fsuid, c.rgid, c.egid, c.sgid, c.fsgid
        );
        for g in self.visible_groups(cx) {
            let _ = write!(out, "{g} ");
        }
        out.push('\n');
        out
    }

    /// `/proc/self/maps` for the running task, laid out as Linux does: one
    /// line per run of pages with one protection and backing, the file it
    /// maps (`/memfd:NAME (deleted)`, `/SYSV00000000 (deleted)`, a path) or
    /// what it is (`[heap]`, `[stack]`, `[vvar]`, `[vdso]`).
    pub(super) fn render_maps(cx: &ServiceCtx, mem: &GuestMemory) -> String {
        use std::fmt::Write as _;
        let stack_top = mem.stack_top();
        let heap = mem.heap;
        let mut lines: Vec<(u64, String)> = Vec::new();
        let vdso = crate::vcpu::ctrl::VDSO_VA;
        let vvar = crate::vcpu::ctrl::VVAR_VA;
        let page = crate::vcpu::mem::PAGE_SIZE;
        let fixed = [
            (vvar, vvar + page, "r--p", "[vvar]"),
            (vdso, vdso + page, "r-xp", "[vdso]"),
        ];
        // An i386 program's vDSO is its 32-bit one, an ordinary mapping; an
        // ARM one has none, but its `[vectors]` and `[sigpage]`.
        let fixed = if mem.ia32() || mem.arm32() {
            &fixed[..0]
        } else {
            &fixed[..]
        };
        let vdso32 = mem.vdso32();
        let sigpage = mem.sigpage();
        let vectors = mem.arm32().then_some(crate::vcpu::kuser32::VECTORS_BASE);
        for &(start, end, perms, name) in fixed {
            let mut l = format!("{start:08x}-{end:08x} {perms} 00000000 00:00 0");
            pad_maps_line(&mut l);
            l.push_str(name);
            lines.push((start, l));
        }
        let _ = cx;
        for r in mem.regions() {
            let p = r.prot;
            let perms = format!(
                "{}{}{}{}",
                if p.contains(crate::vcpu::Prot::READ) {
                    'r'
                } else {
                    '-'
                },
                if p.contains(crate::vcpu::Prot::WRITE) {
                    'w'
                } else {
                    '-'
                },
                if p.contains(crate::vcpu::Prot::EXEC) {
                    'x'
                } else {
                    '-'
                },
                if r.shared { 's' } else { 'p' },
            );
            let (major, minor) = (
                ((r.dev >> 8) & 0xfff) | ((r.dev >> 32) & !0xfff),
                (r.dev & 0xff) | ((r.dev >> 12) & !0xff),
            );
            let mut l = String::new();
            let _ = write!(
                l,
                "{:08x}-{:08x} {perms} {:08x} {major:02x}:{minor:02x} {}",
                r.start, r.end, r.offset, r.ino
            );
            let name: &str = if !r.name.is_empty() {
                &r.name
            } else if heap.start < heap.brk
                && r.start >= heap.start
                && r.end <= heap.brk.next_multiple_of(page)
            {
                "[heap]"
            } else if r.end == stack_top {
                "[stack]"
            } else if vectors == Some(r.start) && r.end - r.start == page {
                crate::vcpu::kuser32::VECTORS.name
            } else if sigpage == Some(r.start) && r.end - r.start == page {
                crate::vcpu::kuser32::SIGPAGE.name
            } else if vdso32 == Some(r.start) {
                "[vdso]"
            } else if vdso32 == Some(r.end) && r.end - r.start == page {
                "[vvar]"
            } else {
                ""
            };
            if !name.is_empty() {
                pad_maps_line(&mut l);
                l.push_str(name);
            }
            lines.push((r.start, l));
        }
        lines.sort_by_key(|(start, _)| *start);
        let mut out = String::new();
        for (_, l) in lines {
            out.push_str(&l);
            out.push('\n');
        }
        out
    }

    /// `readlinkat(dirfd, path, buf, bufsz)` — copy the link target (truncated
    /// to `bufsz`, not NUL-terminated) and return the byte count.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_readlinkat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        buf: u64,
        bufsz: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        // An empty name is `dirfd` itself (`LOOKUP_EMPTY`, always, here):
        // a symlink opened `O_PATH | O_NOFOLLOW` reads; anything else (the
        // cwd included) is `ENOENT`, not `EINVAL`.
        if rel.is_empty() {
            if dirfd as i32 == AT_FDCWD as i32 {
                return err(Errno::ENOENT);
            }
            let path = match cx.cur.fds.get(dirfd as i32) {
                Some(Fd::File { path, .. }) => path.clone(),
                Some(_) => return err(Errno::ENOENT),
                None => return err(Errno::EBADF),
            };
            return match vfs.readlink(&path.get()) {
                Ok(t) => {
                    let bytes = t.as_bytes();
                    let n = bytes.len().min(bufsz as usize);
                    if mem.write(buf, &bytes[..n]).is_err() {
                        return err(Errno::EFAULT);
                    }
                    n as i64
                }
                Err(_) => err(Errno::ENOENT),
            };
        }
        // "link/" names the directory the link leads to, which isn't a link
        // (EINVAL from the backend), and a non-directory there is ENOTDIR.
        let abs = match self.lookup_at(vfs, cx, dirfd, &rel, false) {
            Ok(p) => p,
            Err(e) => return e,
        };
        // (A namespace's name is known with the task list only.)
        if let Some(link) = vfs.proc_path(&abs)
            && super::ns::parse_ns_path(&format!("/proc/{link}")).is_some()
        {
            let link = link.to_string();
            return Self::detour(cx, Detour::Ns(link));
        }
        let target = vfs.readlink(&abs);
        if let Err(e) = self.proc_seen(cx) {
            return e;
        }
        let target = match target {
            Ok(t) => t,
            Err(e) => return io_errno(&e),
        };
        let bytes = target.as_bytes();
        let n = bytes.len().min(bufsz as usize);
        if mem.write(buf, &bytes[..n]).is_err() {
            return err(Errno::EFAULT);
        }
        // Reading a link is an access to it (`vfs_readlink`'s `touch_atime`).
        vfs.accessed(&abs, false);
        n as i64
    }

    /// `symlinkat(target, newdirfd, linkpath)` — the target is stored verbatim.
    pub(super) fn sys_symlinkat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        targetptr: u64,
        newdirfd: i64,
        linkptr: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let (Some(target), Some(link)) = (read_path(mem, targetptr), read_path(mem, linkptr))
        else {
            return err(Errno::EFAULT);
        };
        let abs = match self.name_to_make(vfs, cx, newdirfd, &link, false) {
            Ok(p) => p,
            Err(e) => return e,
        };
        match vfs.symlink(&target, &abs) {
            Ok(()) => {
                self.own_new_node(vfs, cx, &abs);
                self.fsn_created(vfs, &abs);
                0
            }
            Err(e) => io_errno(&e),
        }
    }

    /// Make the node just created at `abs` its creator's (Linux's
    /// `inode_init_owner`): owned by its fsuid, and its fsgid or, in a
    /// set-group-ID directory, the directory's group. Seen from a user
    /// namespace these are the ids it maps; a backend makes everything root's.
    pub(super) fn own_new_node(&self, vfs: &mut MountTable, cx: &ServiceCtx, abs: &str) {
        use super::userns::IdKind;
        const S_ISGID: u32 = 0o2000;
        let (uid, gid) = {
            let users = self.users.lock().unwrap();
            let ns = cx.cur.ns.user;
            (
                users.kernel_id(ns, IdKind::Uid, cx.cur.creds.fsuid),
                users.kernel_id(ns, IdKind::Gid, cx.cur.creds.fsgid),
            )
        };
        let parent = match abs.rsplit_once('/') {
            Some(("", _)) | None => "/",
            Some((dir, _)) => dir,
        };
        let gid = vfs
            .stat(parent)
            .filter(|a| a.mode & S_ISGID != 0)
            .map_or(gid, |a| a.gid);
        if uid != 0 || gid != 0 {
            let _ = vfs.set_owner(abs, Some(uid), Some(gid));
        }
    }

    /// `mkdirat(dirfd, path, mode)`.
    pub(super) fn sys_mkdirat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        mode: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        let abs = match self.name_to_make(vfs, cx, dirfd, &rel, true) {
            Ok(p) => p,
            Err(e) => return e,
        };
        match vfs.mkdir(&abs, (mode & 0o1777) as u32 & !cx.cur.umask) {
            Ok(()) => {
                self.own_new_node(vfs, cx, &abs);
                // A subdirectory of a set-group-ID directory is set-group-ID too.
                if let Some(parent) = abs
                    .rsplit_once('/')
                    .map(|(d, _)| if d.is_empty() { "/" } else { d })
                    && vfs.stat(parent).is_some_and(|a| a.mode & 0o2000 != 0)
                    && let Some(a) = vfs.stat(&abs)
                {
                    let _ = vfs.set_mode(&abs, (a.mode & 0o7777) | 0o2000);
                }
                // A new cgroup belongs to whoever made it, so a delegate can
                // manage what it creates.
                if self
                    .cgroup_mounted
                    .load(std::sync::atomic::Ordering::Relaxed)
                    && vfs.cgroup_at(&abs).is_some()
                {
                    let _ = vfs.set_owner(&abs, Some(cx.cur.creds.euid), Some(cx.cur.creds.egid));
                }
                self.fsn_created(vfs, &abs);
                0
            }
            Err(e) => io_errno(&e),
        }
    }

    /// `unlinkat(dirfd, path, flags)` — `rmdir` when `AT_REMOVEDIR` is set,
    /// otherwise `unlink`.
    pub(super) fn sys_unlinkat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        let rmdir = flags & AT_REMOVEDIR != 0;
        match self.name_to_remove(vfs, cx, dirfd, &rel, rmdir) {
            Ok(abs) => self.remove_name(vfs, &abs, rmdir),
            Err(e) => e,
        }
    }

    /// Remove the file, or with `rmdir` the directory, at `abs`.
    pub(super) fn remove_name(&self, vfs: &mut MountTable, abs: &str, rmdir: bool) -> i64 {
        let gone = self.fsn_removing(vfs, abs);
        let r = if rmdir {
            vfs.rmdir(abs)
        } else {
            vfs.unlink(abs)
        };
        match r {
            Ok(()) => {
                self.fsn_removed(gone, super::fsnotify::Kept::No);
                0
            }
            Err(e) => io_errno(&e),
        }
    }

    /// `utimensat(dirfd, path, times, flags)` — set a node's access and
    /// modification times, to the nanosecond. `times` is `[atime, mtime]`,
    /// each a `struct timespec` (`{ tv_sec, tv_nsec }`); a `tv_nsec` of
    /// `UTIME_NOW` uses the current time, `UTIME_OMIT` leaves that field
    /// unchanged, and a NULL `times` sets both to now. A NULL `path` targets
    /// `dirfd` itself (`futimens`); `AT_SYMLINK_NOFOLLOW` acts on the link
    /// rather than its target. Both fields `UTIME_OMIT` is nothing to do,
    /// whatever the path (it isn't even looked up).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_utimensat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        times: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        // Decode the timespec at `times + off` into a `SetTime`.
        let read_field = |off: u64| -> Option<crate::fs::SetTime> {
            const UTIME_NOW: u64 = 0x3fff_ffff;
            const UTIME_OMIT: u64 = 0x3fff_fffe;
            let (sec, nsec) = mem.read_u64_pair(times.wrapping_add(off)).ok()?;
            Some(match nsec {
                UTIME_OMIT => crate::fs::SetTime::Omit,
                UTIME_NOW => crate::fs::SetTime::Now,
                _ => crate::fs::SetTime::Set {
                    sec: sec as i64,
                    nsec: nsec as i64,
                },
            })
        };
        // atime is the first timespec (offset 0), mtime the second (offset 16).
        let (atime, mtime) = if times == 0 {
            (crate::fs::SetTime::Now, crate::fs::SetTime::Now)
        } else {
            let (Some(a), Some(m)) = (read_field(0), read_field(16)) else {
                return err(Errno::EFAULT);
            };
            if (a, m) == (crate::fs::SetTime::Omit, crate::fs::SetTime::Omit) {
                return 0;
            }
            (a, m)
        };
        // `do_utimes_fd` takes no flags; `do_utimes_path` these two.
        const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
        const AT_EMPTY_PATH: u64 = 0x1000;
        let known = if pathptr == 0 && dirfd != super::AT_FDCWD {
            0
        } else {
            AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH
        };
        if flags & !known != 0 {
            return err(Errno::EINVAL);
        }
        self.set_times_at(vfs, cx, dirfd, pathptr, atime, mtime, flags, mem)
    }

    /// The legacy x86-64 timestamp setters, lowered onto [`Self::set_times_at`]:
    /// `utime(path, struct utimbuf *)` (`utimbuf` = `{ actime, modtime }` in
    /// whole seconds; `utimbuf == true`) and `utimes`/`futimesat(dirfd, path,
    /// struct timeval[2])`. A NULL times pointer means "now" for both, and a
    /// `tv_usec` outside `0..1_000_000` is `EINVAL`, as Linux checks. Both
    /// follow symlinks (there is no `AT_SYMLINK_NOFOLLOW` spelling).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_utimes_legacy(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        times: u64,
        utimbuf: bool,
        mem: &GuestMemory,
    ) -> i64 {
        use crate::fs::SetTime;
        let (atime, mtime) = if times == 0 {
            (SetTime::Now, SetTime::Now)
        } else if utimbuf {
            let Ok((a, m)) = mem.read_u64_pair(times) else {
                return err(Errno::EFAULT);
            };
            (
                SetTime::Set {
                    sec: a as i64,
                    nsec: 0,
                },
                SetTime::Set {
                    sec: m as i64,
                    nsec: 0,
                },
            )
        } else {
            let mut tv = [0i64; 4];
            for (i, slot) in tv.iter_mut().enumerate() {
                let Ok(v) = mem.read_u64(times + 8 * i as u64) else {
                    return err(Errno::EFAULT);
                };
                *slot = v as i64;
            }
            if !(0..1_000_000).contains(&tv[1]) || !(0..1_000_000).contains(&tv[3]) {
                return err(Errno::EINVAL);
            }
            (
                SetTime::Set {
                    sec: tv[0],
                    nsec: tv[1] * 1000,
                },
                SetTime::Set {
                    sec: tv[2],
                    nsec: tv[3] * 1000,
                },
            )
        };
        if pathptr == 0 {
            return err(Errno::EFAULT); // only utimensat accepts a NULL path
        }
        self.set_times_at(vfs, cx, dirfd, pathptr, atime, mtime, 0, mem)
    }

    /// Resolve `(dirfd, pathptr, flags)` like `utimensat` does and store the
    /// decoded timestamps. A NULL `pathptr` targets `dirfd` itself (`futimens`).
    ///
    /// As `vfs_utimes` and `may_setattr`: a `tv_nsec` that is no nanosecond
    /// count is `EINVAL`; setting both times to now takes owning the file or
    /// being allowed to write it (`EACCES`), an explicit time owning it
    /// (`EPERM`); the filesystem refuses for an immutable or append-only
    /// file, and stamps the status-change time.
    #[allow(clippy::too_many_arguments)]
    fn set_times_at(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        atime: crate::fs::SetTime,
        mtime: crate::fs::SetTime,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
        const AT_EMPTY_PATH: u64 = 0x1000;
        let of_fd = |cx: &ServiceCtx| match cx.cur.fds.get(dirfd as i32) {
            Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => Ok(path.to_string()),
            _ => Err(err(Errno::EBADF)),
        };
        // A NULL path means dirfd *is* the file (futimens), and so does an
        // empty one with AT_EMPTY_PATH; otherwise resolve.
        let abs = if pathptr == 0 {
            of_fd(cx)
        } else {
            let Some(rel) = read_path(mem, pathptr) else {
                return err(Errno::EFAULT);
            };
            if rel.is_empty() && flags & AT_EMPTY_PATH != 0 {
                if dirfd == super::AT_FDCWD {
                    Ok(cx.cur.cwd.to_string())
                } else {
                    of_fd(cx)
                }
            } else {
                match self.file_at(vfs, cx, dirfd, &rel, flags & AT_SYMLINK_NOFOLLOW == 0) {
                    Ok(None) => return 0, // a pipe
                    found => found.map(Option::unwrap_or_default),
                }
            }
        };
        let abs = match abs {
            Ok(p) => p,
            Err(e) => return e,
        };
        use crate::fs::SetTime::{Now, Omit, Set};
        for t in [atime, mtime] {
            if matches!(t, Set { nsec, .. } if !(0..1_000_000_000).contains(&nsec)) {
                return err(Errno::EINVAL);
            }
        }
        let who = self.fs_who(cx);
        if !who.exempt()
            && let Some(a) = vfs.stat(&abs)
            && !who.owner_or_capable(&a)
        {
            if (atime, mtime) != (Now, Now) {
                return err(Errno::EPERM);
            }
            if !who.permission(&a, super::perm::MAY_WRITE) {
                return err(Errno::EACCES);
            }
        }
        match vfs.set_times(&abs, atime, mtime) {
            Ok(()) => {
                self.fsn_times(vfs, &abs, atime != Omit, mtime != Omit);
                0
            }
            Err(e) => io_errno(&e),
        }
    }

    /// `fchmodat(dirfd, path, mode, flags)` / `chmod(path, mode)` — set a file's
    /// permission bits. `fchmod(fd, mode)` shares the store via the fd's path.
    pub(super) fn sys_fchmodat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        mode: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        let abs = match self.node_at(vfs, cx, dirfd, &rel, true) {
            // A link's own mode, by a descriptor `O_PATH` opened of it.
            Ok(Opening { node: Some(a), .. }) if a.kind == NodeKind::Symlink => {
                return err(Errno::EOPNOTSUPP);
            }
            Ok(Opening { node: None, .. }) => return 0, // a pipe
            Ok(Opening { path, .. }) => path,
            Err(e) => return e,
        };
        if self.seal_blocks_chmod(vfs, &abs, mode as u32) {
            return err(Errno::EPERM);
        }
        match vfs.set_mode(&abs, mode as u32) {
            Ok(()) => {
                self.fsn_attrib(vfs, &abs);
                0
            }
            Err(e) => io_errno(&e),
        }
    }

    /// `fchmodat2(dirfd, path, mode, flags)` — `fchmodat` with the flags the
    /// original syscall ignored. `AT_SYMLINK_NOFOLLOW` acts on the final
    /// component itself: a symlink's own mode can't be changed on Linux, so that
    /// is `EOPNOTSUPP`, while a non-link is chmod'ed normally. `AT_EMPTY_PATH`
    /// with an empty path targets `dirfd` (like `fchmod`). Any other flag bit is
    /// `EINVAL`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_fchmodat2(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        mode: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
        const AT_EMPTY_PATH: u64 = 0x1000;
        if flags & !(AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH) != 0 {
            return err(Errno::EINVAL);
        }
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        if rel.is_empty() {
            return if flags & AT_EMPTY_PATH != 0 && dirfd as i32 == AT_FDCWD as i32 {
                self.sys_fchmodat(vfs, cx, dirfd, pathptr, mode, mem) // the cwd
            } else if flags & AT_EMPTY_PATH != 0 {
                self.sys_fchmod(vfs, cx, dirfd as u64, mode)
            } else {
                err(Errno::ENOENT)
            };
        }
        if flags & AT_SYMLINK_NOFOLLOW == 0 {
            return self.sys_fchmodat(vfs, cx, dirfd, pathptr, mode, mem);
        }
        let abs = match self.lookup_at(vfs, cx, dirfd, &rel, false) {
            Ok(p) => p,
            Err(e) => return e,
        };
        match vfs.stat(&abs) {
            None => err(Errno::ENOENT),
            Some(a) if a.kind == crate::fs::NodeKind::Symlink => err(Errno::EOPNOTSUPP),
            Some(_) => match vfs.set_mode(&abs, mode as u32) {
                Ok(()) => {
                    self.fsn_attrib(vfs, &abs);
                    0
                }
                Err(e) => io_errno(&e),
            },
        }
    }

    /// `fchmod(fd, mode)` — chmod on an open file, resolved via its path.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_fchmod(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        mode: u64,
    ) -> i64 {
        let path = match cx.cur.fds.get(fd as i32) {
            Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => path.clone(),
            Some(_) => return 0, // non-file fds: accept (nothing to chmod)
            None => return err(Errno::EBADF),
        };
        if self.seal_blocks_chmod(vfs, &path.get(), mode as u32) {
            return err(Errno::EPERM);
        }
        match vfs.set_mode(&path.get(), mode as u32) {
            Ok(()) => {
                self.fsn_attrib(vfs, &path.get());
                0
            }
            Err(e) => io_errno(&e),
        }
    }

    /// `fchownat(dirfd, path, uid, gid, flags)` — and the `chown`/`lchown`
    /// spellings, which route here with `AT_FDCWD` and the appropriate
    /// follow/no-follow flag. A `uid`/`gid` of `(uid_t)-1` leaves that id
    /// unchanged. Symlinks are followed unless `AT_SYMLINK_NOFOLLOW` is set.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_fchownat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        uid: u64,
        gid: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
        const AT_EMPTY_PATH: u64 = 0x1000;
        if flags & !(AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH) != 0 {
            return err(Errno::EINVAL);
        }
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        // `AT_EMPTY_PATH` with an empty name: `dirfd` itself (`fchown`), or
        // the cwd for `AT_FDCWD`. Without the flag it never gets here.
        let abs = if rel.is_empty() {
            if flags & AT_EMPTY_PATH == 0 {
                return err(Errno::ENOENT);
            }
            if dirfd != AT_FDCWD {
                return self.sys_fchown(vfs, cx, dirfd as u64, uid, gid);
            }
            cx.cur.cwd.to_string()
        } else {
            match self.file_at(vfs, cx, dirfd, &rel, flags & AT_SYMLINK_NOFOLLOW == 0) {
                Ok(Some(p)) => p,
                Ok(None) => return 0, // a pipe
                Err(e) => return e,
            }
        };
        match vfs.set_owner(&abs, decode_id(uid), decode_id(gid)) {
            Ok(()) => {
                Self::chown_kills_caps(vfs, &abs, uid, gid);
                // (Giving it no owner and no group changes nothing.)
                if decode_id(uid).is_some() || decode_id(gid).is_some() {
                    self.fsn_attrib(vfs, &abs);
                }
                0
            }
            Err(e) => io_errno(&e),
        }
    }

    /// A file given an owner loses its capabilities (Linux's killpriv).
    fn chown_kills_caps(vfs: &mut MountTable, path: &str, uid: u64, gid: u64) {
        if decode_id(uid).is_some() || decode_id(gid).is_some() {
            let _ = vfs.removexattr(path, super::xattr::FILE_CAPS);
        }
    }

    /// `fchown(fd, uid, gid)` — chown on an open file, resolved via its path.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_fchown(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        fd: u64,
        uid: u64,
        gid: u64,
    ) -> i64 {
        let path = match cx.cur.fds.get(fd as i32) {
            Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => path.clone(),
            Some(_) => return 0, // non-file fds: accept (nothing to chown)
            None => return err(Errno::EBADF),
        };
        match vfs.set_owner(&path.get(), decode_id(uid), decode_id(gid)) {
            Ok(()) => {
                Self::chown_kills_caps(vfs, &path.get(), uid, gid);
                if decode_id(uid).is_some() || decode_id(gid).is_some() {
                    self.fsn_attrib(vfs, &path.get());
                }
                0
            }
            Err(e) => io_errno(&e),
        }
    }

    /// `mknodat(dirfd, path, mode, dev)` / `mknod(path, mode, dev)` /
    /// `mkfifo` (glibc issues `mknodat` with `S_IFIFO`). Creates a regular file
    /// or FIFO; device/socket nodes are left for the backend to reject
    /// (`EPERM` on the in-memory backends).
    pub(super) fn sys_mknodat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        mode: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        let abs = match self.name_to_make(vfs, cx, dirfd, &rel, false) {
            Ok(p) => p,
            Err(e) => return e,
        };
        // The type bits as given, the permissions less the umask.
        let mode = mode as u32 & !(cx.cur.umask & 0o777);
        match vfs.mknod(&abs, mode) {
            Ok(()) => {
                self.own_new_node(vfs, cx, &abs);
                self.fsn_created(vfs, &abs);
                0
            }
            Err(e) => io_errno(&e),
        }
    }

    /// Rename `from` to `to`, which [`Self::names_to_rename`] found, or with
    /// `exchange` swap them.
    pub(super) fn rename_found(vfs: &mut MountTable, from: &str, to: &str, exchange: bool) -> i64 {
        if exchange {
            // Swapped by way of a temporary name (in-memory, single-
            // threaded per syscall, so the temp path is safe to reuse).
            let tmp = format!("{to}{EXCHANGE_SUFFIX}");
            if vfs.rename(from, &tmp).is_err()
                || vfs.rename(to, from).is_err()
                || vfs.rename(&tmp, to).is_err()
            {
                return err(Errno::EIO);
            }
            return 0;
        }
        match vfs.rename(from, to) {
            Ok(()) => 0,
            Err(e) => io_errno(&e),
        }
    }

    /// `faccessat2(dirfd, path, mode, flags)` (and `faccessat`, `access`, with
    /// no flags): whether the caller could read, write or execute the file —
    /// as its real ids would, unless `AT_EACCESS` (see `perm.rs`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_faccessat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        mode: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
        const AT_EACCESS: u64 = 0x200;
        const AT_EMPTY_PATH: u64 = 0x1000;
        if mode & !7 != 0 || flags & !(AT_SYMLINK_NOFOLLOW | AT_EACCESS | AT_EMPTY_PATH) != 0 {
            return err(Errno::EINVAL);
        }
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        if self.trace {
            self.trace_line(format!("[access] pid={} {rel:?}", cx.cur.pid));
        }
        let who = self.access_who(cx, flags & AT_EACCESS != 0);
        let (abs, attrs) = if rel.is_empty() {
            // `""` names nothing (`ENOENT`, dash's `[ -x "" ]`) but with
            // `AT_EMPTY_PATH`: then `dirfd`, or the cwd for `AT_FDCWD`.
            if flags & AT_EMPTY_PATH == 0 {
                return err(Errno::ENOENT);
            }
            let abs = if dirfd as i32 == AT_FDCWD as i32 {
                cx.cur.cwd.to_string()
            } else {
                match cx.cur.fds.get(dirfd as i32) {
                    Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => path.to_string(),
                    Some(_) => return 0,
                    None => return err(Errno::EBADF),
                }
            };
            let attrs = vfs.stat(&abs);
            if let Err(e) = self.proc_seen(cx) {
                return e;
            }
            let Some(attrs) = attrs else {
                return err(Errno::ENOENT);
            };
            (abs, attrs)
        } else {
            let follow = flags & AT_SYMLINK_NOFOLLOW == 0;
            match self.node_as(vfs, cx, &who, dirfd, &rel, follow) {
                Ok(Opening {
                    path,
                    node: Some(node),
                    ..
                }) => (path, node),
                // A pipe or a terminal of its own, which isn't to be run.
                Ok(_) if mode & 1 != 0 => return err(Errno::EACCES),
                Ok(_) => return 0,
                Err(e) => return e,
            }
        };
        // Nobody writes to an immutable file (`inode_permission`, before
        // the mode bits are looked at).
        if mode & 2 != 0
            && (attrs.flags & crate::fs::flags::IMMUTABLE != 0
                || super::perm::is_task_dir(vfs, &abs))
        {
            return err(Errno::EPERM);
        }
        if mode != 0 && !Self::may_access(vfs, &who, &attrs, &abs, mode as u32) {
            return err(Errno::EACCES);
        }
        0
    }

    /// `umask(mask)` — set the file-creation mask, returning the previous one.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_umask(cx: &mut ServiceCtx, mask: u64) -> i64 {
        let old = cx.cur.umask;
        cx.cur.umask = (mask & 0o777) as u32;
        i64::from(old)
    }
}

/// Decode a `chown` uid/gid argument: `(uid_t)-1` (`0xFFFF_FFFF`, how the guest
/// zero-extends a 32-bit `-1`) means "leave unchanged" → `None`.
fn decode_id(v: u64) -> Option<u32> {
    let id = v as u32;
    if id == u32::MAX { None } else { Some(id) }
}

/// Write a `struct statfs` at `addr`, or return `-EFAULT`.
fn write_statfs_or_fault(
    mem: &mut GuestMemory,
    addr: u64,
    vfs: &mut MountTable,
    path: Option<&str>,
) -> i64 {
    let fs_type = path.and_then(|p| vfs.fs_type_at(p)).unwrap_or("tmpfs");
    #[cfg_attr(
        not(all(feature = "fstool", not(target_arch = "wasm32"))),
        allow(unused_mut)
    )]
    let mut buf = stat::encode_statfs(stat::fs_magic(fs_type));
    #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
    if let Some(stats) = path.and_then(|p| vfs.with_qcow2(p, crate::fs::FsToolMount::capacity)) {
        let Ok(stats) = stats else {
            return err(Errno::EIO);
        };
        let bs = u64::from(stats.block_size);
        for (offset, value) in [
            (8, bs),
            (16, stats.blocks),
            (24, stats.blocks_free),
            (32, stats.blocks_avail),
            (40, stats.inodes),
            (48, stats.inodes_free),
            (64, u64::from(stats.name_max)),
            (72, bs),
        ] {
            buf[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }
    }
    if mem.write(addr, &buf).is_err() {
        err(Errno::EFAULT)
    } else {
        0
    }
}

/// `/proc/<pid>/syscall` for a task in a syscall: its number, arguments, and
/// stack and return addresses.
fn syscall_line(info: &super::ProcInfo) -> String {
    let (nr, a, sp, pc) = info.last_syscall;
    format!(
        "{} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {sp:#x} {pc:#x}\n",
        nr as i64, a[0], a[1], a[2], a[3], a[4], a[5]
    )
}

/// A task's `NoNewPrivs:`/`Seccomp:`/`Seccomp_filters:` status lines.
fn sandbox_of(info: &super::ProcInfo) -> crate::fs::Sandbox {
    crate::fs::Sandbox {
        no_new_privs: info.no_new_privs,
        seccomp: info.seccomp.mode(),
        filters: info.seccomp.filter_count(),
    }
}

/// The `/proc/self/fd/<n>` symlink target for a descriptor: the path for a
/// file/dir, an `anon_inode:`/`pipe:`/`socket:` name otherwise (matching the
/// kernel's spellings).
pub(super) fn fd_link_target(fd: &Fd) -> String {
    match fd {
        Fd::File { path, .. } if super::memfd_display(&path.get()).is_some() => {
            super::memfd_display(&path.get()).unwrap_or_default()
        }
        // A file on a hidden mount (detached, or kept from another mount
        // namespace) reads as its path within that mount, as Linux shows it.
        Fd::File { path, .. } | Fd::Dir { path, .. } => {
            let path = path.get();
            match path.strip_prefix("/\0") {
                Some(rest) => rest
                    .find('/')
                    .map_or_else(|| "/".to_string(), |i| rest[i..].to_string()),
                None => path.to_string(),
            }
        }
        Fd::Stdin | Fd::Stdout | Fd::Stderr => "/dev/null".to_string(),
        Fd::Tty => "/dev/tty".to_string(),
        Fd::PipeRead(i, ..) | Fd::PipeWrite(i, ..) => format!("pipe:[{i}]"),
        Fd::Socket { sock, .. } => format!("socket:[{sock}]"),
        Fd::Eventfd(_) => "anon_inode:[eventfd]".to_string(),
        Fd::Inotify(_) => "anon_inode:inotify".to_string(),
        Fd::Signalfd(_) => "anon_inode:[signalfd]".to_string(),
        Fd::Timerfd(_) => "anon_inode:[timerfd]".to_string(),
        Fd::Pidfd(_) => "anon_inode:[pidfd]".to_string(),
        Fd::Namespace { kind, id } => kind.link(*id),
        Fd::DeviceFilter(_) => "anon_inode:bpf-prog".into(),
        Fd::Epoll(_) => "anon_inode:[eventpoll]".to_string(),
        Fd::PtyMaster(_) => "/dev/ptmx".to_string(),
        Fd::PtySlave(i) => format!("/dev/pts/{i}"),
        Fd::Mqueue { q, .. } => format!("mqueue:[{q}]"),
        Fd::SeccompNotify(_) => "anon_inode:seccomp notify".to_string(),
        Fd::ProcMem { pid, .. } => format!("/proc/{pid}/mem"),
        Fd::Device(d) => d.path(),
        #[cfg(feature = "gpu")]
        Fd::Drm(_) => crate::gpu::nodes::RENDER_NODE.to_string(),
        #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
        Fd::Nvidia(f) => f.node().path(),
        #[cfg(feature = "gpu")]
        Fd::DmaBuf(_) => "/dmabuf:".to_string(),
        #[cfg(feature = "gpu")]
        Fd::SyncFile(_) => "anon_inode:sync_file".to_string(),
    }
}

/// Pad a `maps` line to where Linux starts the name column.
fn pad_maps_line(l: &mut String) {
    const NAME_COLUMN: usize = 73;
    while l.len() < NAME_COLUMN {
        l.push(' ');
    }
}

/// `/proc/<pid>/limits`, laid out exactly as Linux prints it.
fn render_limits(limits: &super::RLimits) -> String {
    const ROWS: [(&str, &str); super::sys_misc::RLIM_NLIMITS] = [
        ("Max cpu time", "seconds"),
        ("Max file size", "bytes"),
        ("Max data size", "bytes"),
        ("Max stack size", "bytes"),
        ("Max core file size", "bytes"),
        ("Max resident set", "bytes"),
        ("Max processes", "processes"),
        ("Max open files", "files"),
        ("Max locked memory", "bytes"),
        ("Max address space", "bytes"),
        ("Max file locks", "locks"),
        ("Max pending signals", "signals"),
        ("Max msgqueue size", "bytes"),
        ("Max nice priority", ""),
        ("Max realtime priority", ""),
        ("Max realtime timeout", "us"),
    ];
    use std::fmt::Write as _;
    let show = |v: u64| {
        if v == super::sys_misc::RLIM_INFINITY {
            "unlimited".to_string()
        } else {
            v.to_string()
        }
    };
    let mut out = format!(
        "{:<25} {:<20} {:<20} {:<10}\n",
        "Limit", "Soft Limit", "Hard Limit", "Units"
    );
    for (i, (name, unit)) in ROWS.iter().enumerate() {
        let (soft, hard) = limits.get(i as u64);
        let _ = write!(out, "{name:<25} {:<20} {:<20} ", show(soft), show(hard));
        if !unit.is_empty() {
            let _ = write!(out, "{unit:<10}");
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::Arch;
    use crate::fs::{MountTable, NodeKind, TmpFs};
    use crate::vcpu::GuestMemory;
    use crate::vcpu::mem::Prot;

    const PAGE: u64 = 4096;

    fn setup() -> (Kernel, GuestMemory, ServiceCtx) {
        let mut mounts = MountTable::new();
        mounts.mount("/", Box::new(TmpFs::new()));
        let kernel = Kernel::new(Arch::Aarch64, mounts);
        let mut cx = ServiceCtx::default();
        cx.cur.pid = 1;
        let mut mem = GuestMemory::new(0x1_0000, 16 * PAGE);
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();
        (kernel, mem, cx)
    }

    #[test]
    fn renameat2_noreplace_and_exchange() {
        let (k, mut mem, mut cx) = setup();
        let (pa, pb) = (0x1_0000, 0x1_0010);
        mem.write_init(pa, b"/a\0").unwrap();
        mem.write_init(pb, b"/b\0").unwrap();
        {
            let mut vfs = k.vfs.lock().unwrap();
            vfs.create("/a", 0o644).unwrap();
            vfs.write_at("/a", 0, b"AAA").unwrap();
            vfs.create("/b", 0o644).unwrap();
            vfs.write_at("/b", 0, b"BBB").unwrap();
        }
        // RENAME_NOREPLACE onto an existing target → EEXIST, both untouched.
        assert_eq!(
            k.sys_rename_keep_open(
                &mut k.vfs.lock().unwrap(),
                &mut cx,
                AT_FDCWD,
                pa,
                AT_FDCWD,
                pb,
                1,
                &mem
            ),
            err(Errno::EEXIST)
        );
        assert!(k.vfs.lock().unwrap().stat("/a").is_some());
        // RENAME_EXCHANGE swaps the two files' contents.
        assert_eq!(
            k.sys_rename_keep_open(
                &mut k.vfs.lock().unwrap(),
                &mut cx,
                AT_FDCWD,
                pa,
                AT_FDCWD,
                pb,
                2,
                &mem
            ),
            0
        );
        let mut buf = [0u8; 3];
        k.vfs.lock().unwrap().read_at("/a", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"BBB", "/a now holds what /b had");
        k.vfs.lock().unwrap().read_at("/b", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"AAA");
    }

    #[test]
    fn mkdirat_then_faccessat_and_stat() {
        let (k, mut mem, mut cx) = setup();
        let path = 0x1_0000;
        mem.write_init(path, b"/d\0").unwrap();
        assert_eq!(
            k.sys_mkdirat(
                &mut k.vfs.lock().unwrap(),
                &mut cx,
                AT_FDCWD,
                path,
                0o755,
                &mem
            ),
            0
        );
        // A directory (0o755) is searchable (X_OK).
        assert_eq!(
            k.sys_faccessat(
                &mut k.vfs.lock().unwrap(),
                &mut cx,
                AT_FDCWD,
                path,
                1,
                0,
                &mem
            ),
            0
        );
        assert_eq!(
            k.vfs.lock().unwrap().stat("/d").unwrap().kind,
            NodeKind::Dir
        );
    }

    #[test]
    fn symlinkat_then_readlinkat() {
        let (k, mut mem, mut cx) = setup();
        let target = 0x1_0000;
        let link = 0x1_0100;
        let buf = 0x1_1000;
        mem.write_init(target, b"/target\0").unwrap();
        mem.write_init(link, b"/l\0").unwrap();
        assert_eq!(
            k.sys_symlinkat(
                &mut k.vfs.lock().unwrap(),
                &mut cx,
                target,
                AT_FDCWD,
                link,
                &mem
            ),
            0
        );
        assert_eq!(
            k.sys_readlinkat(
                &mut k.vfs.lock().unwrap(),
                &mut cx,
                AT_FDCWD,
                link,
                buf,
                64,
                &mut mem
            ),
            7
        );
        assert_eq!(mem.read_vec(buf, 7).unwrap(), b"/target");
    }

    #[test]
    fn statfs_writes_bsize() {
        let (k, mut mem, mut cx) = setup();
        let path = 0x1_0000;
        let buf = 0x1_1000;
        mem.write_init(path, b"/\0").unwrap();
        assert_eq!(
            k.sys_statfs(&mut k.vfs.lock().unwrap(), &mut cx, path, buf, &mut mem),
            0
        );
        assert_eq!(mem.read_u64(buf + 8).unwrap(), 4096); // f_bsize
    }

    #[test]
    fn unlinkat_removes_file() {
        let (k, mut mem, mut cx) = setup();
        k.vfs.lock().unwrap().create("/f", 0o644).unwrap();
        let path = 0x1_0000;
        mem.write_init(path, b"/f\0").unwrap();
        assert_eq!(
            k.sys_unlinkat(&mut k.vfs.lock().unwrap(), &mut cx, AT_FDCWD, path, 0, &mem),
            0
        );
        assert!(k.vfs.lock().unwrap().stat("/f").is_none());
    }

    #[test]
    fn umask_returns_previous() {
        let (_k, _mem, mut cx) = setup();
        assert_eq!(Kernel::sys_umask(&mut cx, 0o077), 0o022);
        assert_eq!(Kernel::sys_umask(&mut cx, 0o022), 0o077);
    }
}

/// A trailing slash on a path, through the real dispatcher on a tmpfs root:
/// it follows a final symlink to a directory even where the call otherwise
/// doesn't follow, and the name-changing calls apply `fs/namei.c`'s rules.
#[cfg(test)]
mod slash_tests {
    use super::super::testutil::{BASE, DummyVcpu, call, e, put_str, setup};
    use super::{AT_FDCWD, Kernel, ServiceCtx};
    use crate::abi::arch::Sysno;
    use crate::abi::errno::Errno;
    use crate::fs::NodeKind;
    use crate::vcpu::GuestMemory;

    const FD: u64 = AT_FDCWD as u64;
    const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
    const AT_REMOVEDIR: u64 = 0x200;
    // aarch64's spellings (the test kernel's arch).
    const O_DIRECTORY: u64 = 0o40000;
    const O_NOFOLLOW: u64 = 0o100000;
    const O_CREAT: u64 = 0o100;
    const O_WRONLY: u64 = 1;
    const P1: u64 = BASE;
    const P2: u64 = BASE + 0x100;
    const BUF: u64 = BASE + 0x200;

    struct T {
        k: Kernel,
        mem: GuestMemory,
        v: DummyVcpu,
        cx: ServiceCtx,
    }

    impl T {
        /// `/d` (with `/d/x`), `/f`, and links `/ld -> d`, `/lld -> ld`,
        /// `/lf -> f`, `/dangling -> missing`.
        fn new() -> Self {
            let (k, mem, v, cx) = setup();
            {
                let mut vfs = k.vfs.lock().unwrap();
                vfs.mkdir("/d", 0o755).unwrap();
                vfs.create("/d/x", 0o644).unwrap();
                vfs.create("/f", 0o644).unwrap();
                vfs.symlink("d", "/ld").unwrap();
                vfs.symlink("ld", "/lld").unwrap();
                vfs.symlink("f", "/lf").unwrap();
                vfs.symlink("missing", "/dangling").unwrap();
            }
            Self { k, mem, v, cx }
        }
        fn sys(&mut self, s: Sysno, a: [u64; 6]) -> i64 {
            call(&self.k, &mut self.cx, &mut self.mem, &mut self.v, s, a)
        }
        fn path(&mut self, p: &str) -> u64 {
            put_str(&mut self.mem, P1, p);
            P1
        }
        fn paths(&mut self, a: &str, b: &str) -> (u64, u64) {
            put_str(&mut self.mem, P1, a);
            put_str(&mut self.mem, P2, b);
            (P1, P2)
        }
        /// `fstatat(path, flags)`: the inode, or the error.
        fn stat(&mut self, p: &str, flags: u64) -> Result<u64, i64> {
            let p = self.path(p);
            match self.sys(Sysno::Newfstatat, [FD, p, BUF, flags, 0, 0]) {
                0 => Ok(self.mem.read_u64(BUF + 8).unwrap()),
                r => Err(r),
            }
        }
        fn kind(&self, p: &str) -> Option<NodeKind> {
            self.k.vfs.lock().unwrap().stat(p).map(|a| a.kind)
        }
    }

    #[test]
    fn nofollow_lookups_follow_through_a_trailing_slash() {
        let mut t = T::new();
        let dir = t.stat("/d", 0).unwrap();
        let link = t.stat("/ld", AT_SYMLINK_NOFOLLOW).unwrap();
        assert_ne!(link, dir);
        for p in ["/ld/", "/lld/", "/ld//", "ld/", "/ld/."] {
            assert_eq!(t.stat(p, AT_SYMLINK_NOFOLLOW), Ok(dir), "lstat {p}");
        }
        for p in ["/lf/", "/f/"] {
            assert_eq!(
                t.stat(p, AT_SYMLINK_NOFOLLOW),
                Err(e(Errno::ENOTDIR)),
                "{p}"
            );
            assert_eq!(t.stat(p, 0), Err(e(Errno::ENOTDIR)), "{p}");
        }
        assert_eq!(
            t.stat("/dangling/", AT_SYMLINK_NOFOLLOW),
            Err(e(Errno::ENOENT))
        );

        // open: O_NOFOLLOW only refuses a final link the slash doesn't follow.
        let p = t.path("/ld");
        assert_eq!(
            t.sys(Sysno::Openat, [FD, p, O_NOFOLLOW, 0, 0, 0]),
            e(Errno::ELOOP)
        );
        let p = t.path("/ld/");
        let fd = t.sys(Sysno::Openat, [FD, p, O_NOFOLLOW | O_DIRECTORY, 0, 0, 0]);
        assert!(fd >= 0, "open(ld/, O_NOFOLLOW|O_DIRECTORY) = {fd}");
        let p = t.path("/lld/");
        assert!(t.sys(Sysno::Openat, [FD, p, O_NOFOLLOW, 0, 0, 0]) >= 0);
        let p = t.path("/lf/");
        assert_eq!(
            t.sys(Sysno::Openat, [FD, p, O_NOFOLLOW, 0, 0, 0]),
            e(Errno::ENOTDIR)
        );
        for name in ["/new/", "/f/", "/d/"] {
            let p = t.path(name);
            let r = t.sys(Sysno::Openat, [FD, p, O_CREAT | O_WRONLY, 0o644, 0, 0]);
            assert_eq!(r, e(Errno::EISDIR), "open({name}, O_CREAT)");
        }
        assert_eq!(t.kind("/new"), None);

        // readlink: "link/" is the directory, which isn't a link.
        let p = t.path("/ld");
        assert_eq!(t.sys(Sysno::Readlinkat, [FD, p, BUF, 64, 0, 0]), 1);
        let p = t.path("/ld/");
        assert_eq!(
            t.sys(Sysno::Readlinkat, [FD, p, BUF, 64, 0, 0]),
            e(Errno::EINVAL)
        );
        let p = t.path("/lf/");
        assert_eq!(
            t.sys(Sysno::Readlinkat, [FD, p, BUF, 64, 0, 0]),
            e(Errno::ENOTDIR)
        );

        // utimensat(AT_SYMLINK_NOFOLLOW) on "link/" stamps the directory.
        t.mem.write_init(BUF, &[0; 32]).unwrap();
        t.mem
            .write_init(BUF + 16, &77_777u64.to_le_bytes())
            .unwrap();
        let p = t.path("/ld/");
        assert_eq!(
            t.sys(Sysno::Utimensat, [FD, p, BUF, AT_SYMLINK_NOFOLLOW, 0, 0]),
            0
        );
        let mtime = |t: &T, p: &str| t.k.vfs.lock().unwrap().stat(p).unwrap().mtime.sec;
        assert_eq!(mtime(&t, "/d"), 77_777);
        assert_ne!(mtime(&t, "/ld"), 77_777);
        let p = t.path("/lf/");
        let r = t.sys(Sysno::Utimensat, [FD, p, BUF, AT_SYMLINK_NOFOLLOW, 0, 0]);
        assert_eq!(r, e(Errno::ENOTDIR));

        // The following calls refuse "file/" too.
        let p = t.path("/f/");
        assert_eq!(
            t.sys(Sysno::Truncate, [p, 0, 0, 0, 0, 0]),
            e(Errno::ENOTDIR)
        );
        assert_eq!(
            t.sys(Sysno::Fchmodat, [FD, p, 0o600, 0, 0, 0]),
            e(Errno::ENOTDIR)
        );
        let r = t.sys(Sysno::Fchownat, [FD, p, 0, 0, AT_SYMLINK_NOFOLLOW, 0]);
        assert_eq!(r, e(Errno::ENOTDIR));
        assert_eq!(
            t.sys(Sysno::Faccessat, [FD, p, 0, 0, 0, 0]),
            e(Errno::ENOTDIR)
        );
        let p = t.path("/ld/");
        assert_eq!(t.sys(Sysno::Faccessat, [FD, p, 0, 0, 0, 0]), 0);
    }

    #[test]
    fn removing_and_renaming_with_a_trailing_slash() {
        let mut t = T::new();
        for (name, want) in [
            ("/f/", Errno::ENOTDIR),
            ("/lf/", Errno::ENOTDIR),
            ("/ld/", Errno::ENOTDIR),
            ("/d/", Errno::EISDIR),
            ("/nothing/", Errno::ENOENT),
        ] {
            let p = t.path(name);
            assert_eq!(
                t.sys(Sysno::Unlinkat, [FD, p, 0, 0, 0, 0]),
                e(want),
                "unlink {name}"
            );
        }
        for name in ["/ld/", "/f/"] {
            let p = t.path(name);
            let r = t.sys(Sysno::Unlinkat, [FD, p, AT_REMOVEDIR, 0, 0, 0]);
            assert_eq!(r, e(Errno::ENOTDIR), "rmdir {name}");
        }
        assert_eq!(t.kind("/f"), Some(NodeKind::File));
        assert_eq!(t.kind("/ld"), Some(NodeKind::Symlink));
        assert_eq!(t.kind("/d"), Some(NodeKind::Dir));
        let p = t.path("/new/");
        assert_eq!(t.sys(Sysno::Mkdirat, [FD, p, 0o755, 0, 0, 0]), 0);
        assert_eq!(t.sys(Sysno::Unlinkat, [FD, p, AT_REMOVEDIR, 0, 0, 0]), 0);
        assert_eq!(t.kind("/new"), None);

        for (a, b) in [("/f/", "/g"), ("/f", "/g/"), ("/ld/", "/g"), ("/lf", "/g/")] {
            let (pa, pb) = t.paths(a, b);
            let r = t.sys(Sysno::Renameat2, [FD, pa, FD, pb, 0, 0]);
            assert_eq!(r, e(Errno::ENOTDIR), "rename {a} {b}");
        }
        assert_eq!(t.kind("/g"), None);
        // RENAME_EXCHANGE: a slash on a target that isn't a directory.
        let (pa, pb) = t.paths("/d", "/f/");
        assert_eq!(
            t.sys(Sysno::Renameat2, [FD, pa, FD, pb, 2, 0]),
            e(Errno::ENOTDIR)
        );
        let (pa, pb) = t.paths("/d/", "/e/");
        assert_eq!(t.sys(Sysno::Renameat2, [FD, pa, FD, pb, 0, 0]), 0);
        assert_eq!(t.kind("/e"), Some(NodeKind::Dir));

        // Making a non-directory "name/": EEXIST if it's there, else ENOENT.
        let (pt, pn) = t.paths("e", "/s/");
        assert_eq!(
            t.sys(Sysno::Symlinkat, [pt, FD, pn, 0, 0, 0]),
            e(Errno::ENOENT)
        );
        let (pt, pn) = t.paths("e", "/f/");
        assert_eq!(
            t.sys(Sysno::Symlinkat, [pt, FD, pn, 0, 0, 0]),
            e(Errno::EEXIST)
        );
        let p = t.path("/n/");
        let r = t.sys(Sysno::Mknodat, [FD, p, 0o010_644, 0, 0, 0]);
        assert_eq!(r, e(Errno::ENOENT));
        let (po, pn) = t.paths("/f", "/h/");
        assert_eq!(
            t.sys(Sysno::Linkat, [FD, po, FD, pn, 0, 0]),
            e(Errno::ENOENT)
        );
        let (po, pn) = t.paths("/f", "/e/");
        assert_eq!(
            t.sys(Sysno::Linkat, [FD, po, FD, pn, 0, 0]),
            e(Errno::EEXIST)
        );
        let (po, pn) = t.paths("/lld/", "/h");
        // `/lld -> ld -> d`, and `/d` moved: a slash follows it to nothing.
        assert_eq!(
            t.sys(Sysno::Linkat, [FD, po, FD, pn, 0, 0]),
            e(Errno::ENOENT)
        );
        let (po, pn) = t.paths("/e/", "/h");
        assert_eq!(
            t.sys(Sysno::Linkat, [FD, po, FD, pn, 0, 0]),
            e(Errno::EPERM)
        );
        for name in ["/s", "/n", "/h"] {
            assert_eq!(t.kind(name), None, "{name}");
        }
    }
}

/// `utimensat` through the real dispatcher on a tmpfs root: what it stores,
/// what it validates and whom it lets (`vfs_utimes`, `may_setattr`).
#[cfg(test)]
mod times_tests {
    use super::super::testutil::{BASE, call, e, put_str, setup};
    use super::AT_FDCWD;
    use crate::abi::arch::Sysno;
    use crate::abi::errno::Errno;
    use crate::fs::Time;

    const FD: u64 = AT_FDCWD as u64;
    const P: u64 = BASE;
    const TS: u64 = BASE + 0x200;
    const UTIME_NOW: i64 = (1 << 30) - 1;
    const UTIME_OMIT: i64 = (1 << 30) - 2;

    #[test]
    fn utimensat_stores_nanoseconds_and_asks_who_is_setting_them() {
        let (k, mut mem, mut v, mut cx) = setup();
        k.vfs.lock().unwrap().create("/f", 0o644).unwrap();
        let times = |mem: &mut crate::vcpu::GuestMemory, a: (i64, i64), m: (i64, i64)| {
            for (i, x) in [a.0, a.1, m.0, m.1].into_iter().enumerate() {
                mem.write(TS + 8 * i as u64, &x.to_le_bytes()).unwrap();
            }
        };
        let mut set = |cx: &mut _, mem: &mut _, path: &str, ts: u64, flags: u64| {
            put_str(mem, P, path);
            call(
                &k,
                cx,
                mem,
                &mut v,
                Sysno::Utimensat,
                [FD, P, ts, flags, 0, 0],
            )
        };
        let stat = || k.vfs.lock().unwrap().stat("/f").unwrap();

        times(&mut mem, (10, 123_456_789), (20, 999_999_999));
        assert_eq!(set(&mut cx, &mut mem, "/f", TS, 0), 0);
        let a = stat();
        assert_eq!(a.atime, Time::new(10, 123_456_789));
        assert_eq!(a.mtime, Time::new(20, 999_999_999));
        assert!(a.ctime > a.mtime, "the change time is now");

        // One left alone, the other to now.
        times(&mut mem, (0, UTIME_OMIT), (0, UTIME_NOW));
        assert_eq!(set(&mut cx, &mut mem, "/f", TS, 0), 0);
        let a = stat();
        assert_eq!(a.atime, Time::new(10, 123_456_789));
        assert!(a.mtime.sec > 1_000_000_000);

        // Nothing to set is nothing looked up; a nanosecond count out of
        // range and an unknown flag are EINVAL.
        times(&mut mem, (0, UTIME_OMIT), (0, UTIME_OMIT));
        assert_eq!(set(&mut cx, &mut mem, "/missing", TS, 0), 0);
        times(&mut mem, (1, 1_000_000_000), (1, 0));
        assert_eq!(set(&mut cx, &mut mem, "/f", TS, 0), e(Errno::EINVAL));
        times(&mut mem, (1, -1), (1, 0));
        assert_eq!(set(&mut cx, &mut mem, "/f", TS, 0), e(Errno::EINVAL));
        times(&mut mem, (1, 0), (1, 0));
        assert_eq!(set(&mut cx, &mut mem, "/f", TS, 0x8000), e(Errno::EINVAL));
        assert_eq!(set(&mut cx, &mut mem, "/missing", TS, 0), e(Errno::ENOENT));

        // Somebody else's file: a time of one's choosing takes owning it;
        // now takes being allowed to write it.
        cx.cur.creds.fsuid = 1000;
        cx.cur.creds.fsgid = 1000;
        cx.cur.caps.effective = 0;
        assert_eq!(set(&mut cx, &mut mem, "/f", TS, 0), e(Errno::EPERM));
        assert_eq!(set(&mut cx, &mut mem, "/f", 0, 0), e(Errno::EACCES));
        times(&mut mem, (0, UTIME_NOW), (0, UTIME_NOW));
        assert_eq!(set(&mut cx, &mut mem, "/f", TS, 0), e(Errno::EACCES));
        k.vfs.lock().unwrap().set_mode("/f", 0o666).unwrap();
        assert_eq!(set(&mut cx, &mut mem, "/f", 0, 0), 0);
        assert_eq!(set(&mut cx, &mut mem, "/f", TS, 0), 0);
        times(&mut mem, (0, UTIME_NOW), (0, UTIME_OMIT));
        assert_eq!(set(&mut cx, &mut mem, "/f", TS, 0), e(Errno::EPERM));
        k.vfs
            .lock()
            .unwrap()
            .set_owner("/f", Some(1000), None)
            .unwrap();
        assert_eq!(set(&mut cx, &mut mem, "/f", TS, 0), 0);
    }
}
