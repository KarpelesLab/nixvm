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
use crate::fs::{MountTable, NodeKind};
use crate::vcpu::GuestMemory;

use super::fd::FdTable;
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
        let abs = match self.resolve_followed(vfs, cx, &rel) {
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
            let source = match self.resolve_followed(vfs, cx, &source) {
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
            if !rel.starts_with('/') && dirfd != AT_FDCWD {
                match cx.cur.fds.get(dirfd as i32) {
                    Some(Fd::Dir { .. }) => {}
                    Some(_) => return err(Errno::ENOTDIR),
                    None => return err(Errno::EBADF),
                }
            }
            let abs = self.resolve_path(vfs, cx, dirfd, &rel);
            if flags & AT_SYMLINK_NOFOLLOW != 0 {
                abs
            } else {
                match self.follow_or_eloop(vfs, cx, &abs) {
                    Ok(p) => p,
                    Err(e) => return e,
                }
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
        let abs = match self.resolve_followed(vfs, cx, &rel) {
            Ok(p) => p,
            Err(e) => return e,
        };
        match vfs.stat(&abs) {
            Some(st) if st.kind == NodeKind::Dir => {
                cx.cur.root = abs;
                0
            }
            Some(_) => err(Errno::ENOTDIR),
            None => err(Errno::ENOENT),
        }
    }

    /// `pivot_root(new_root, put_old)`: swap the namespace's root. Paths the kernel
    /// holds on the namespace's tasks' behalf (working directories, open files) are
    /// names, not references, so they're rewritten to match.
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
        if cx.cur.root != "/" || cx.cur.ns.mnt == 0 {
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
        let follow = |this: &Self, vfs: &mut MountTable, p: &str| this.resolve_followed(vfs, cx, p);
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
        let map = match vfs.pivot_root(&new_root, &put_old) {
            Ok(map) => map,
            Err(e) => return io_errno(&e),
        };
        drop(vfs);
        let ns = cx.cur.ns.mnt;
        // A working directory at the old root moves to the new one rather than with
        // the old root, which is what makes `pivot_root(".", ".")` usable.
        let moved = |path: &str| {
            if path == "/" {
                "/".to_string()
            } else {
                map.translate(path)
            }
        };
        cx.cur.cwd = moved(&cx.cur.cwd);
        cx.cur.exe = map.translate(&cx.cur.exe);
        cx.cur.fds.rewrite_paths(&|p| map.translate(p));
        let (mut files, mut cwds) = (Vec::new(), Vec::new());
        for p in sh.procs.iter_mut().flatten() {
            if p.info.ns.mnt == ns {
                p.info.exe = map.translate(&p.info.exe);
                files.push(p.info.files);
                cwds.push(p.info.fs);
            }
        }
        // Threads sharing a table should move it exactly once.
        files.sort_unstable();
        files.dedup();
        cwds.sort_unstable();
        cwds.dedup();
        for f in files {
            if let Some(Some(table)) = sh.file_tables.get_mut(f) {
                table.rewrite_paths(&|p| map.translate(p));
            }
        }
        for c in cwds {
            if let Some(Some(fs)) = sh.cwd_tables.get_mut(c) {
                fs.cwd = moved(&fs.cwd);
                fs.root = moved(&fs.root);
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
        let abs = self.resolve_path(&mut vfs, cx, AT_FDCWD, &rel);
        let abs = if flags & 8 == 0 {
            match self.follow_or_eloop(&mut vfs, cx, &abs) {
                Ok(p) => p,
                Err(e) => return e,
            }
        } else {
            abs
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
        // A chroot inside the detached tree still names the original
        // directory, even if the same path exists on the layer underneath.
        // The namespace root stays at / when dropping a stacked old root.
        let move_root = |root: &mut String| {
            if root != "/" {
                *root = moved.translate(root);
            }
        };
        move_root(&mut cx.cur.root);
        cx.cur.cwd = moved.translate(&cx.cur.cwd);
        cx.cur.fds.rewrite_paths(&|p| moved.translate(p));
        let (mut files, mut cwds) = (Vec::new(), Vec::new());
        for p in sh.procs.iter().flatten() {
            if p.info.ns.mnt == ns {
                files.push(p.info.files);
                cwds.push(p.info.fs);
            }
        }
        for f in files {
            if let Some(Some(table)) = sh.file_tables.get_mut(f) {
                table.rewrite_paths(&|p| moved.translate(p));
            }
        }
        for c in cwds {
            if let Some(Some(fs)) = sh.cwd_tables.get_mut(c) {
                fs.cwd = moved.translate(&fs.cwd);
                move_root(&mut fs.root);
            }
        }
        Self::collect_unused_hidden_mounts(sh, cx, &mut vfs);
        0
    }

    /// Drop the hidden mounts (detached, or carried across `setns`) that no open
    /// file, mapping or working directory refers to any more.
    pub(super) fn collect_unused_hidden_mounts(sh: &Shared, cx: &ServiceCtx, vfs: &mut MountTable) {
        let tables = sh.file_tables.iter().flatten().chain([&cx.cur.fds]);
        let open = tables
            .flat_map(FdTable::iter)
            .filter_map(|(_, fd)| match fd {
                Fd::File { path, .. } | Fd::Dir { path, .. } => Some(path.as_str()),
                _ => None,
            });
        let dirs = sh
            .cwd_tables
            .iter()
            .flatten()
            .flat_map(|fs| [fs.cwd.as_str(), fs.root.as_str()]);
        let map_paths: Vec<String> = sh
            .procs
            .iter()
            .flatten()
            .map(|p| &p.info.shared_maps)
            .chain([&cx.cur.shared_maps])
            .flat_map(|maps| {
                maps.lock()
                    .iter()
                    .map(|m| m.path.clone())
                    .collect::<Vec<_>>()
            })
            .collect();
        let in_use: Vec<&str> = open
            .chain(dirs)
            .chain(map_paths.iter().map(String::as_str))
            .chain([cx.cur.cwd.as_str(), cx.cur.root.as_str()])
            .collect();
        vfs.collect_detached(&in_use);
    }

    /// The task just joined mount namespace `cx.cur.ns.mnt` from `old`: keep its
    /// open files and shared file mappings on the files they were opened on,
    /// which the same paths may not name here.
    pub(super) fn carry_open_files(&self, sh: &Shared, cx: &mut ServiceCtx, old: u32) {
        if old == cx.cur.ns.mnt {
            return;
        }
        let mut paths: Vec<String> = cx
            .cur
            .fds
            .iter()
            .filter_map(|(_, fd)| match fd {
                Fd::File { path, .. } | Fd::Dir { path, .. } => Some(path.clone()),
                _ => None,
            })
            .chain(cx.cur.shared_maps.lock().iter().map(|m| m.path.clone()))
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
        let translate = |p: &str| moved.get(p).cloned().unwrap_or_else(|| p.to_string());
        cx.cur.fds.rewrite_paths(&translate);
        for m in cx.cur.shared_maps.lock().iter_mut() {
            m.path = translate(&m.path);
        }
        Self::collect_unused_hidden_mounts(sh, cx, &mut vfs);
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
        let abs = match self.lookup_at(vfs, cx, AT_FDCWD, &rel, true) {
            Ok(p) => p,
            Err(e) => return e,
        };
        if vfs.stat(&abs).is_none() {
            return err(Errno::ENOENT);
        }
        write_statfs_or_fault(mem, buf, vfs, Some(&abs))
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
        write_statfs_or_fault(mem, buf, &mut self.vfs_for(cx), path.as_deref())
    }

    /// `readlinkat(dirfd, path, buf, bufsz)` — copy the link target (truncated
    /// to `bufsz`, not NUL-terminated) and return the byte count.
    /// If `abs` is `/proc/self/fd/<n>` or `/proc/<this-pid>/fd/<n>`, return the
    /// symlink target for descriptor `n` from the running task's live fd table
    /// (the path for a file/dir, an `anon_inode:`/`pipe:`/`socket:` name
    /// otherwise). Another task's table may be checked out on an SMP
    /// worker. In that case block the call so the scheduler retries it.
    pub(super) fn proc_fd_link(&self, cx: &mut ServiceCtx, abs: &str) -> Option<String> {
        let rest = abs.strip_prefix("/proc/")?;
        let me = self.visible_pid(cx, cx.cur.tgid).to_string();
        if rest == "self" {
            return Some(me);
        }
        let (who, tail) = rest.split_once('/')?;
        if who != "self" && who != "thread-self" && who != me {
            // Another process's program, for a reader that may trace it (a
            // debugger attaching by pid finds the binary there).
            if tail != "exe" && !tail.starts_with("fd/") {
                return None;
            }
            let pid: i32 = who.parse().ok()?;
            if pid <= 0 {
                return None; // invisible tasks have visible_pid == 0
            }
            let sh = self.shared.lock().unwrap();
            let info = sh
                .procs
                .iter()
                .flatten()
                .map(|p| &p.info)
                .find(|i| !i.is_thread && self.visible_pid(cx, i.tgid) == pid)?;
            if !self.may_trace_proc(cx, info) || matches!(info.run, super::RunState::Zombie(_)) {
                return None;
            }
            if tail == "exe" {
                return (!info.exe.is_empty()).then(|| Self::as_seen_from_root(cx, &info.exe));
            }
            let fd: i32 = tail.strip_prefix("fd/")?.parse().ok()?;
            let table = if info.files == cx.cur.files {
                &cx.cur.fds
            } else if let Some(table) = sh.file_tables.get(info.files)? {
                table
            } else {
                // Checking a table back in doesn't wake a parked reader.
                cx.retry_busy();
                return None;
            };
            return Some(Self::as_seen_from_root(cx, &fd_link_target(table.get(fd)?)));
        }
        // `/proc/self/{exe,cwd,root}` resolve to *live* per-task state, not
        // procfs's static snapshot — programs read these to locate themselves.
        match tail {
            "exe" => {
                return (!cx.cur.exe.is_empty()).then(|| Self::as_seen_from_root(cx, &cx.cur.exe));
            }
            "cwd" => return Some(Self::as_seen_from_root(cx, &cx.cur.cwd)),
            "root" => return Some("/".to_string()),
            _ => {}
        }
        let n: i32 = tail.strip_prefix("fd/")?.parse().ok()?;
        Some(Self::as_seen_from_root(
            cx,
            &fd_link_target(cx.cur.fds.get(n)?),
        ))
    }

    /// Everything visible from this task, with the numbers it knows them by. Threads
    /// don't get an entry of their own at the top level, on Linux or here.
    /// `maps_of` is the task (as this one numbers it) whose `maps` is being
    /// read, if any: only its address space is rendered, a walk of all of it.
    pub(super) fn visible_tasks(
        &self,
        cx: &ServiceCtx,
        maps_of: Option<u32>,
        protected: Option<u32>,
    ) -> Result<Vec<crate::fs::ProcTask>, i64> {
        use super::RunState;
        let sh = self.shared.lock().unwrap();
        let describe = |info: &super::ProcInfo| {
            let pid = self.visible_pid(cx, info.tgid) as u32;
            if pid == 0 {
                return Ok(None);
            }
            let traceable = self.may_trace_proc(cx, info);
            if protected == Some(pid) && !traceable {
                return Err(err(Errno::EACCES));
            }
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
                maps: if maps_of == Some(pid)
                    && info.mm != cx.cur.mm
                    && traceable
                    && let Some(space) = sh.spaces.get(info.mm)
                {
                    let m = space.try_lock().map_err(|_| err(Errno::EAGAIN))?;
                    Self::render_maps(cx, &m)
                } else {
                    String::new()
                },
            }))
        };
        sh.procs
            .iter()
            .flatten()
            .map(|p| &p.info)
            // SMP leaves an in-flight stand-in for the current task.
            .filter(|info| info.pid != cx.cur.pid)
            .chain([&cx.cur])
            .filter(|info| !info.is_thread)
            .filter_map(|info| describe(info).transpose())
            .collect()
    }

    /// The threads of this task's process, as it numbers them.
    pub(super) fn visible_thread_ids(&self, cx: &ServiceCtx) -> Vec<u32> {
        use super::RunState;
        let sh = self.shared.lock().unwrap();
        let mut tids: Vec<u32> = sh
            .procs
            .iter()
            .flatten()
            .map(|p| &p.info)
            .filter(|i| i.tgid == cx.cur.tgid && !matches!(i.run, RunState::Zombie(_)))
            .chain([&cx.cur])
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
        let fds = cx
            .cur
            .fds
            .iter()
            .map(|(n, fd)| (n as u32, Self::as_seen_from_root(cx, &fd_link_target(fd))))
            .collect();
        let (uid_map, gid_map, setgroups) = self.proc_identity_files(cx);
        let boot = self.guest_monotonic();
        crate::fs::ProcSelf {
            uptime: Some(self.uptime(cx)),
            btime: Some(crate::clock::now_unix().saturating_sub(boot).as_secs()),
            tasks: Vec::new(),
            uid_map,
            gid_map,
            setgroups,
            timens_offsets: super::userns::render_time_offsets(self.time_offsets_for(cx)),
            limits: render_limits(&cx.cur.rlimits),
            hostname: String::new(),
            domainname: String::new(),
            cgroup: self.cgroup_line(cx, cx.cur.pid),
            mounts: Vec::new(),
            comm: cx.cur.comm.clone(),
            cmdline: cx.cur.cmdline.clone(),
            exe: Self::as_seen_from_root(cx, &cx.cur.exe),
            cwd: Self::as_seen_from_root(cx, &cx.cur.cwd),
            pid: self.visible_pid(cx, cx.cur.tgid) as u32,
            ppid: self.visible_pid(cx, cx.cur.ppid) as u32,
            owner: {
                let users = self.users.lock().unwrap();
                Self::task_ids(&users, cx.cur.ns.user, &cx.cur).0
            },
            tid: self.visible_pid(cx, cx.cur.pid) as u32,
            tids: Vec::new(),
            status_ids: self.status_id_lines(cx),
            status_security: format!(
                "{}{}",
                cx.cur.caps.status_lines(),
                sandbox_of(&cx.cur).lines()
            ),
            tracer: self.visible_pid(cx, cx.cur.tracer()) as u32,
            fds,
            auxv: cx.cur.auxv.clone(),
            arch: Some(self.arch),
            compat32: cx.cur.personality & 0xff == super::PER_LINUX32,
            cpu: self.cpu_features,
            syscall: syscall_line(&cx.cur),
            seccomp_logged: Some(super::seccomp::logged_names(
                self.seccomp_logged
                    .load(std::sync::atomic::Ordering::Relaxed),
            )),
            mmap_min_addr: Some(
                self.mmap_min_addr
                    .load(std::sync::atomic::Ordering::Relaxed),
            ),
            inotify_limits: Some(self.inotify_limits()),
            fdinfo: cx
                .cur
                .fds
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

    /// Making a non-directory under a name with a trailing slash ("name/"):
    /// Linux's `filename_create` drops the create intent for it, so the name
    /// is `EEXIST` if something is there and `ENOENT` if not. (`mkdir` is the
    /// one creator a slash suits; it doesn't come here.)
    pub(super) fn create_with_slash(vfs: &mut MountTable, abs: &str) -> i64 {
        if vfs.stat(abs).is_some() {
            err(Errno::EEXIST)
        } else {
            err(Errno::ENOENT)
        }
    }

    /// The error removing `rel` (resolved, unfollowed: `abs`) gets from a
    /// trailing slash, if any. The slash doesn't follow the name being
    /// removed: `unlink("name/")` is `EISDIR` for a directory and `ENOTDIR`
    /// for anything else, a symlink to a directory included (`do_unlinkat`'s
    /// `slashes:`), and `rmdir("link/")` is `ENOTDIR` (`may_delete`).
    pub(super) fn remove_with_slash(
        vfs: &mut MountTable,
        rel: &str,
        abs: &str,
        rmdir: bool,
    ) -> Option<i64> {
        if !Self::trailing_slash(rel) {
            return None;
        }
        let kind = vfs.stat(abs)?.kind;
        if kind != NodeKind::Dir {
            Some(err(Errno::ENOTDIR))
        } else if rmdir {
            None
        } else {
            Some(err(Errno::EISDIR))
        }
    }

    /// The error a rename gets from a trailing slash, if any: unless the
    /// source is a directory (unfollowed — a link to one isn't), a slash on
    /// either name is `ENOTDIR`; for `RENAME_EXCHANGE`, likewise a slash on a
    /// target that isn't a directory (`do_renameat2`). A missing source is
    /// left to the rename itself (`ENOENT`).
    pub(super) fn rename_with_slash(
        vfs: &mut MountTable,
        (old, from): (&str, &str),
        (new, to): (&str, &str),
        flags: u64,
    ) -> Option<i64> {
        const RENAME_NOREPLACE: u64 = 1;
        const RENAME_EXCHANGE: u64 = 2;
        let (old_slash, new_slash) = (Self::trailing_slash(old), Self::trailing_slash(new));
        if !old_slash && !new_slash {
            return None;
        }
        let is_dir = |vfs: &mut MountTable, p: &str| vfs.stat(p).map(|a| a.kind == NodeKind::Dir);
        let from_dir = is_dir(vfs, from)?;
        if flags & RENAME_NOREPLACE != 0 && vfs.stat(to).is_some() {
            return Some(err(Errno::EEXIST));
        }
        let exchange = flags & RENAME_EXCHANGE != 0;
        if exchange && new_slash && is_dir(vfs, to) == Some(false) {
            return Some(err(Errno::ENOTDIR));
        }
        if !from_dir && (old_slash || (!exchange && new_slash)) {
            return Some(err(Errno::ENOTDIR));
        }
        None
    }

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
            return match vfs.readlink(&path) {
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
        let target = match vfs.readlink(&abs) {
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
        if let Some(e) = self.dot_name(vfs, cx, newdirfd, &link, Errno::EEXIST) {
            return e;
        }
        let abs = self.resolve_path(vfs, cx, newdirfd, &link);
        if Self::trailing_slash(&link) {
            return Self::create_with_slash(vfs, &abs);
        }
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
        if let Some(e) = self.dot_name(vfs, cx, dirfd, &rel, Errno::EEXIST) {
            return e;
        }
        let abs = self.resolve_path(vfs, cx, dirfd, &rel);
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
        // An empty path names nothing (`unlink("")` is ENOENT, as CUDA
        // expects before it binds its abstract socket).
        if rel.is_empty() {
            return err(Errno::ENOENT);
        }
        // `rmdir` of `.` or `..`, which can't be what goes (`do_rmdir`).
        let up = rel.trim_end_matches('/').ends_with("..");
        let e = match flags & AT_REMOVEDIR != 0 {
            true if up => Errno::ENOTEMPTY,
            true => Errno::EINVAL,
            false => Errno::EISDIR,
        };
        if let Some(e) = self.dot_name(vfs, cx, dirfd, &rel, e) {
            return e;
        }
        let abs = self.resolve_path(vfs, cx, dirfd, &rel);
        if let Some(e) = Self::remove_with_slash(vfs, &rel, &abs, flags & AT_REMOVEDIR != 0) {
            return e;
        }
        let gone = self.fsn_removing(vfs, &abs);
        let r = if flags & AT_REMOVEDIR != 0 {
            vfs.rmdir(&abs)
        } else {
            vfs.unlink(&abs)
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
            Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => Ok(path.clone()),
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
                    Ok(cx.cur.cwd.clone())
                } else {
                    of_fd(cx)
                }
            } else {
                self.lookup_at(vfs, cx, dirfd, &rel, flags & AT_SYMLINK_NOFOLLOW == 0)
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
        let abs = match self.lookup_at(vfs, cx, dirfd, &rel, true) {
            Ok(p) => p,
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
        if self.seal_blocks_chmod(vfs, &path, mode as u32) {
            return err(Errno::EPERM);
        }
        match vfs.set_mode(&path, mode as u32) {
            Ok(()) => {
                self.fsn_attrib(vfs, &path);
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
            cx.cur.cwd.clone()
        } else {
            match self.lookup_at(vfs, cx, dirfd, &rel, flags & AT_SYMLINK_NOFOLLOW == 0) {
                Ok(p) => p,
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
        match vfs.set_owner(&path, decode_id(uid), decode_id(gid)) {
            Ok(()) => {
                Self::chown_kills_caps(vfs, &path, uid, gid);
                if decode_id(uid).is_some() || decode_id(gid).is_some() {
                    self.fsn_attrib(vfs, &path);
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
        if let Some(e) = self.dot_name(vfs, cx, dirfd, &rel, Errno::EEXIST) {
            return e;
        }
        let abs = self.resolve_path(vfs, cx, dirfd, &rel);
        if Self::trailing_slash(&rel) {
            return Self::create_with_slash(vfs, &abs);
        }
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

    /// Whether `from` and `to` are two names of one file (hard links), which
    /// a rename leaves both as they are (`vfs_rename`'s `source == target`)
    /// on every filesystem.
    pub(super) fn same_file(vfs: &mut MountTable, from: &str, to: &str) -> bool {
        from != to
            && vfs
                .stat(from)
                .filter(|a| a.kind != NodeKind::Dir && a.nlink > 1)
                .is_some_and(|a| {
                    vfs.stat(to)
                        .is_some_and(|b| (a.dev, a.inode) == (b.dev, b.inode))
                })
    }

    /// `renameat(olddirfd, old, newdirfd, new)` / `renameat2(..., flags)`.
    /// `RENAME_NOREPLACE` fails with `EEXIST` if the target exists (atomic
    /// create-if-absent); `RENAME_EXCHANGE` atomically swaps the two paths.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_renameat(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        olddirfd: i64,
        oldptr: u64,
        newdirfd: i64,
        newptr: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const RENAME_NOREPLACE: u64 = 1;
        const RENAME_EXCHANGE: u64 = 2;
        let (Some(old), Some(new)) = (read_path(mem, oldptr), read_path(mem, newptr)) else {
            return err(Errno::EFAULT);
        };
        let from = self.resolve_path(vfs, cx, olddirfd, &old);
        let to = self.resolve_path(vfs, cx, newdirfd, &new);
        if let Some(e) = Self::rename_with_slash(vfs, (&old, &from), (&new, &to), flags) {
            return e;
        }
        if flags & RENAME_NOREPLACE != 0 && vfs.stat(&to).is_some() {
            return err(Errno::EEXIST);
        }
        if Self::same_file(vfs, &from, &to) {
            return 0;
        }
        if flags & RENAME_EXCHANGE != 0 {
            // Both must exist; swap via a temporary name (in-memory, single-
            // threaded per syscall, so the temp path is safe to reuse).
            if vfs.stat(&from).is_none() || vfs.stat(&to).is_none() {
                return err(Errno::ENOENT);
            }
            let tmp = format!("{to}{EXCHANGE_SUFFIX}");
            if vfs.rename(&from, &tmp).is_err()
                || vfs.rename(&to, &from).is_err()
                || vfs.rename(&tmp, &to).is_err()
            {
                return err(Errno::EIO);
            }
            return 0;
        }
        match vfs.rename(&from, &to) {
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
            let abs = self.resolve_path(vfs, cx, dirfd, &rel);
            self.trace_line(format!("[access] pid={} {abs:?}", cx.cur.pid));
        }
        let who = self.access_who(cx, flags & AT_EACCESS != 0);
        if !who.exempt()
            && let Err(e) = self.may_walk(vfs, cx, &who, dirfd, &rel)
        {
            return e;
        }
        let abs = if rel.is_empty() {
            // `""` names nothing (`ENOENT`, dash's `[ -x "" ]`) but with
            // `AT_EMPTY_PATH`: then `dirfd`, or the cwd for `AT_FDCWD`.
            if flags & AT_EMPTY_PATH == 0 {
                return err(Errno::ENOENT);
            }
            if dirfd as i32 == AT_FDCWD as i32 {
                cx.cur.cwd.clone()
            } else {
                match cx.cur.fds.get(dirfd as i32) {
                    Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => path.clone(),
                    Some(_) => return 0,
                    None => return err(Errno::EBADF),
                }
            }
        } else {
            let follow = flags & AT_SYMLINK_NOFOLLOW == 0;
            match self.lookup_at(vfs, cx, dirfd, &rel, follow) {
                Ok(p) => p,
                Err(e) => return e,
            }
        };
        let Some(attrs) = vfs.stat(&abs) else {
            if self.has_nondir_component(vfs, &abs) {
                return err(Errno::ENOTDIR);
            }
            return err(Errno::ENOENT);
        };
        if !who.exempt()
            && abs != self.resolve_path(vfs, cx, dirfd, &rel)
            && let Err(e) =
                self.may_walk(vfs, cx, &who, AT_FDCWD, &Self::as_seen_from_root(cx, &abs))
        {
            return e;
        }
        // Nobody writes to an immutable file (`inode_permission`, before
        // the mode bits are looked at).
        if mode & 2 != 0 && attrs.flags & crate::fs::flags::IMMUTABLE != 0 {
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
        Fd::File { path, .. } if super::memfd_display(path).is_some() => {
            super::memfd_display(path).unwrap_or_default()
        }
        // A file on a hidden mount (detached, or kept from another mount
        // namespace) reads as its path within that mount, as Linux shows it.
        Fd::File { path, .. } | Fd::Dir { path, .. } => match path.strip_prefix("/\0") {
            Some(rest) => rest
                .find('/')
                .map_or_else(|| "/".to_string(), |i| rest[i..].to_string()),
            None => path.clone(),
        },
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
            k.sys_renameat(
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
            k.sys_renameat(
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
