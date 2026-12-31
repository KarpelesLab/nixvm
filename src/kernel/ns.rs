//! Namespaces: what a task sees of the VM's global resources.
//!
//! Each task holds one id per namespace kind in an [`NsProxy`], which it inherits
//! and which `clone`, `unshare` and `setns` change. Id 0 of every kind is the VM's
//! initial namespace.
//!
//! A namespace is mostly a label on the things it isolates. SysV IPC objects record
//! the namespace that made them and are invisible from any other, and hostnames
//! live in a table by id, rather than each kind needing a whole copy of its
//! subsystem and every call site having to pick the right one.

use crate::abi::errno::Errno;

use super::namei::{O_CREAT, OpenHow};
use super::{Fd, Kernel, RunState, ServiceCtx, Shared, err};
use crate::vcpu::GuestMemory;

/// The `CLONE_NEW*` flags.
pub(super) const CLONE_NEWTIME: u64 = 0x80;
pub(super) const CLONE_NEWNS: u64 = 0x2_0000;
pub(super) const CLONE_NEWCGROUP: u64 = 0x200_0000;
pub(super) const CLONE_NEWUTS: u64 = 0x400_0000;
pub(super) const CLONE_NEWIPC: u64 = 0x800_0000;
pub(super) const CLONE_NEWUSER: u64 = 0x1000_0000;
pub(super) const CLONE_NEWPID: u64 = 0x2000_0000;
pub(super) const CLONE_NEWNET: u64 = 0x4000_0000;

/// One kind of namespace, as named under `/proc/<pid>/ns`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NsKind {
    Cgroup,
    Ipc,
    Mnt,
    Net,
    Pid,
    PidForChildren,
    Time,
    TimeForChildren,
    User,
    Uts,
}

impl NsKind {
    /// Every kind, in the order `/proc/<pid>/ns` lists them.
    pub(super) const ALL: [Self; 10] = [
        Self::Cgroup,
        Self::Ipc,
        Self::Mnt,
        Self::Net,
        Self::Pid,
        Self::PidForChildren,
        Self::Time,
        Self::TimeForChildren,
        Self::User,
        Self::Uts,
    ];

    /// Its file name under `/proc/<pid>/ns`.
    pub(super) fn file_name(self) -> &'static str {
        match self {
            Self::Cgroup => "cgroup",
            Self::Ipc => "ipc",
            Self::Mnt => "mnt",
            Self::Net => "net",
            Self::Pid => "pid",
            Self::PidForChildren => "pid_for_children",
            Self::Time => "time",
            Self::TimeForChildren => "time_for_children",
            Self::User => "user",
            Self::Uts => "uts",
        }
    }

    pub(super) fn from_file_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.file_name() == name)
    }

    /// The name inside a namespace link's target, such as `pid` in `pid:[4026...]`.
    fn link_name(self) -> &'static str {
        match self {
            Self::PidForChildren => "pid",
            Self::TimeForChildren => "time",
            other => other.file_name(),
        }
    }

    /// The `CLONE_NEW*` flag `setns` names this kind by.
    pub(super) fn flag(self) -> u64 {
        match self {
            Self::Cgroup => CLONE_NEWCGROUP,
            Self::Ipc => CLONE_NEWIPC,
            Self::Mnt => CLONE_NEWNS,
            Self::Net => CLONE_NEWNET,
            Self::Pid | Self::PidForChildren => CLONE_NEWPID,
            Self::Time | Self::TimeForChildren => CLONE_NEWTIME,
            Self::User => CLONE_NEWUSER,
            Self::Uts => CLONE_NEWUTS,
        }
    }

    /// This kind's namespaces share an inode range, as on Linux, where comparing
    /// two links or two `st_ino`s is how a program tells if it shares a namespace.
    pub(crate) fn inode(self, id: u32) -> u64 {
        let base = match self {
            Self::Cgroup => 0xF000_0000_u64,
            Self::Ipc => 0xF100_0000,
            Self::Mnt => 0xF200_0000,
            Self::Net => 0xF300_0000,
            Self::Pid | Self::PidForChildren => 0xF400_0000,
            Self::Time | Self::TimeForChildren => 0xF500_0000,
            Self::User => 0xF600_0000,
            Self::Uts => 0xF700_0000,
        };
        base + u64::from(id)
    }

    /// The target of a `/proc/<pid>/ns` link: `uts:[4026531838]`.
    pub(crate) fn link(self, id: u32) -> String {
        format!("{}:[{}]", self.link_name(), self.inode(id))
    }
}

/// A bind of a proc namespace symlink pins the namespace itself. Neither
/// a later PID reuse nor changing the caller's namespace retargets this file.
#[derive(Debug)]
pub(super) struct NamespaceFile(pub(super) NsKind, pub(super) u32);

impl NsKind {
    pub(super) fn attrs(self, id: u32) -> crate::fs::Attrs {
        crate::fs::Attrs {
            kind: crate::fs::NodeKind::File,
            mode: 0o100_444,
            inode: self.inode(id),
            dev: 4,
            ..super::stat::char_device_attrs()
        }
    }
}

impl crate::fs::MountFs for NamespaceFile {
    fn stat(&mut self, rel: &str) -> Option<crate::fs::Attrs> {
        rel.is_empty().then(|| self.0.attrs(self.1))
    }
    fn own_dev(&self) -> Option<u64> {
        Some(4)
    }
    fn fs_type(&self) -> &'static str {
        "nsfs"
    }
    fn namespace(&self) -> Option<(&'static str, u32)> {
        Some((self.0.file_name(), self.1))
    }
    fn snapshot_ref(&self) -> Option<crate::fs::SnapRef<'_>> {
        Some(crate::fs::SnapRef::Namespace {
            kind: self.0.file_name(),
            id: self.1,
        })
    }
    fn read_at(&mut self, _: &str, _: u64, _: &mut [u8]) -> std::io::Result<usize> {
        Err(std::io::Error::from_raw_os_error(Errno::EINVAL.0))
    }
    fn readdir(&mut self, _: &str) -> std::io::Result<Vec<crate::fs::DirEntry>> {
        Err(std::io::Error::from_raw_os_error(Errno::ENOTDIR.0))
    }
}

/// The namespaces one task is in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct NsProxy {
    pub(super) cgroup: u32,
    pub(super) ipc: u32,
    pub(super) mnt: u32,
    pub(super) net: u32,
    pub(super) pid: u32,
    /// What this task's children will join. Not the same as [`Self::pid`] after
    /// `unshare(CLONE_NEWPID)`, which never moves the caller itself.
    pub(super) pid_for_children: u32,
    pub(super) time: u32,
    /// As [`Self::pid_for_children`], for `unshare(CLONE_NEWTIME)`.
    pub(super) time_for_children: u32,
    pub(super) user: u32,
    pub(super) uts: u32,
}

impl NsProxy {
    /// The id this task has for `kind`.
    pub(super) fn get(&self, kind: NsKind) -> u32 {
        match kind {
            NsKind::Cgroup => self.cgroup,
            NsKind::Ipc => self.ipc,
            NsKind::Mnt => self.mnt,
            NsKind::Net => self.net,
            NsKind::Pid => self.pid,
            NsKind::PidForChildren => self.pid_for_children,
            NsKind::Time => self.time,
            NsKind::TimeForChildren => self.time_for_children,
            NsKind::User => self.user,
            NsKind::Uts => self.uts,
        }
    }
}

/// A UTS namespace's names, what `uname` reports.
#[derive(Clone, Debug)]
pub(super) struct UtsNs {
    pub(super) hostname: String,
    pub(super) domainname: String,
}

impl Default for UtsNs {
    fn default() -> Self {
        Self {
            hostname: "nixvm".to_string(),
            domainname: "(none)".to_string(),
        }
    }
}

/// How many mount namespaces may exist (`user.max_mnt_namespaces`, about).
pub(super) const MAX_MOUNT_NAMESPACES: usize = 1 << 16;

/// How many UTS namespaces may exist. Linux has a limit of about this size too
/// (`user.max_uts_namespaces`); each one here is a little host memory.
const MAX_UTS_NAMESPACES: usize = 1 << 16;

impl Shared {
    fn fresh_ns_id(&mut self) -> u32 {
        self.next_ns_id += 1;
        self.next_ns_id
    }

    /// The names in UTS namespace `id`.
    pub(super) fn uts(&mut self, id: u32) -> &mut UtsNs {
        self.uts_namespaces.entry(id).or_default()
    }

    /// Put `ns` in new namespaces for each `CLONE_NEW*` in `flags`. A new PID or
    /// time namespace is only for its children when `moves_self` is false (the
    /// `unshare` rule); a new task (`clone`) is itself inside it.
    fn enter_new_namespaces(
        &mut self,
        cx: &ServiceCtx,
        ns: &mut NsProxy,
        flags: u64,
        moves_self: bool,
    ) -> Result<(), i64> {
        // First, since it owns whatever else this call creates.
        if flags & CLONE_NEWUSER != 0 {
            ns.user = self.fresh_ns_id();
        }
        let before = *ns;
        if flags & CLONE_NEWUTS != 0 {
            let in_use: Vec<u32> = self
                .procs
                .iter()
                .flatten()
                .map(|p| p.info.ns.uts)
                .chain([cx.cur.ns.uts])
                .collect();
            self.uts_namespaces
                .retain(|id, _| *id == 0 || in_use.contains(id));
            if self.uts_namespaces.len() >= MAX_UTS_NAMESPACES {
                return Err(err(Errno::ENOSPC));
            }
            let copy = self.uts(ns.uts).clone();
            ns.uts = self.fresh_ns_id();
            self.uts_namespaces.insert(ns.uts, copy);
        }
        if flags & CLONE_NEWIPC != 0 {
            ns.ipc = self.fresh_ns_id();
        }
        if flags & CLONE_NEWNET != 0 {
            ns.net = self.fresh_ns_id();
        }
        if flags & CLONE_NEWNS != 0 {
            ns.mnt = self.fresh_ns_id();
        }
        if flags & CLONE_NEWCGROUP != 0 {
            ns.cgroup = self.fresh_ns_id();
            // Rooted at the caller's cgroup (a new task's own is set once it
            // has one, in `do_clone`).
            let mut tree = self.cgroups.lock().unwrap();
            let node = tree.node_of(cx.cur.pid);
            tree.set_ns_root(ns.cgroup, node);
        }
        if flags & CLONE_NEWPID != 0 {
            ns.pid_for_children = self.fresh_ns_id();
            if moves_self {
                ns.pid = ns.pid_for_children;
            }
        }
        if flags & CLONE_NEWTIME != 0 {
            ns.time_for_children = self.fresh_ns_id();
            if moves_self {
                ns.time = ns.time_for_children;
            }
        }
        let mut users = self.users.lock().unwrap();
        if users.owned_count() >= super::userns::COLLECT_ABOVE {
            let tasks = self.procs.iter().flatten().map(|p| p.info.ns);
            let in_use: Vec<u32> = tasks
                .chain([cx.cur.ns, *ns])
                .flat_map(|n| NsKind::ALL.into_iter().map(move |kind| n.get(kind)))
                .collect();
            users.collect_garbage(&in_use);
        }
        for kind in [
            NsKind::Cgroup,
            NsKind::Ipc,
            NsKind::Mnt,
            NsKind::Net,
            NsKind::PidForChildren,
            NsKind::TimeForChildren,
            NsKind::Uts,
        ] {
            if ns.get(kind) != before.get(kind) {
                users.set_owner(ns.get(kind), ns.user).map_err(err)?;
            }
        }
        Ok(())
    }

    /// The namespaces of a task `clone` is creating: the parent's, except that it
    /// joins what the parent set aside for children, and new ones as asked.
    pub(super) fn namespaces_for_clone(
        &mut self,
        cx: &ServiceCtx,
        flags: u64,
    ) -> Result<NsProxy, i64> {
        let mut ns = cx.cur.ns;
        ns.pid = ns.pid_for_children;
        ns.time = ns.time_for_children;
        self.enter_new_namespaces(cx, &mut ns, flags, true)?;
        Ok(ns)
    }

    /// Move the calling task into new namespaces (`unshare`).
    pub(super) fn unshare_namespaces(
        &mut self,
        cx: &mut ServiceCtx,
        flags: u64,
    ) -> Result<(), i64> {
        let mut ns = cx.cur.ns;
        self.enter_new_namespaces(cx, &mut ns, flags, false)?;
        cx.cur.ns = ns;
        Ok(())
    }
}

/// What a guest path is, if it names a namespace link: `/proc/<pid>/ns/<kind>`.
///
/// The mount table has already mapped the real proc mount to `/proc`.
pub(super) fn parse_ns_path(path: &str) -> Option<(NsTarget, NsKind)> {
    let rest = path.strip_prefix("/proc/")?;
    let (who, rest) = rest.split_once('/')?;
    let (target, rest) = if let Some(task) = rest.strip_prefix("task/") {
        let (tid, tail) = task.split_once('/')?;
        let group = match who {
            "self" => None,
            pid => Some(pid.parse().ok()?),
        };
        (NsTarget::Thread(group, tid.parse().ok()?), tail)
    } else {
        let target = match who {
            "self" | "thread-self" => NsTarget::Current,
            pid => NsTarget::Pid(pid.parse().ok()?),
        };
        (target, rest)
    };
    let name = rest.strip_prefix("ns/")?;
    let kind = NsKind::from_file_name(name)?;
    Some((target, kind))
}

/// Whose namespace link a path names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NsTarget {
    Current,
    Pid(i32),
    /// /proc/<tgid>/task/<tid>, with None for /proc/self/task.
    Thread(Option<i32>, i32),
}

impl Kernel {
    /// The namespace id of `kind` for `target`, or `ENOENT` if there's no such
    /// process. A process that has exited has no namespaces left to open.
    fn ns_of_target(&self, cx: &ServiceCtx, target: NsTarget, kind: NsKind) -> Result<u32, i64> {
        let global = |id| self.global_pid(cx, id).ok_or_else(|| err(Errno::ENOENT));
        let (pid, group) = match target {
            NsTarget::Current => return Ok(cx.cur.ns.get(kind)),
            NsTarget::Pid(local) => (global(local)?, None),
            NsTarget::Thread(tgid, tid) => {
                (global(tid)?, Some(tgid.map_or(Ok(cx.cur.tgid), global)?))
            }
        };
        if pid == cx.cur.pid && group.is_none_or(|g| g == cx.cur.tgid) {
            return Ok(cx.cur.ns.get(kind));
        }
        let sh = self.shared.lock().unwrap();
        let task = sh.procs.iter().flatten().find(|p| {
            p.info.pid == pid
                && group.is_none_or(|g| g == p.info.tgid)
                && !matches!(p.info.run, RunState::Zombie(_))
        });
        let task = task.ok_or_else(|| err(Errno::ENOENT))?;
        if !self.may_trace_proc(cx, &task.info) {
            return Err(err(Errno::EACCES));
        }
        Ok(task.info.ns.get(kind))
    }

    /// An open proc file is read in the current caller's view. File
    /// descriptors can also arrive through inheritance and SCM_RIGHTS.
    pub(super) fn refresh_procfs_for_fd(
        &self,
        cx: &mut ServiceCtx,
        sys: crate::abi::arch::Sysno,
        args: &[u64; 6],
        mem: &GuestMemory,
    ) -> Option<i64> {
        use crate::abi::arch::Sysno;
        let fd = match sys {
            Sysno::Read
            | Sysno::Readv
            | Sysno::Pread64
            | Sysno::Preadv
            | Sysno::Preadv2
            | Sysno::Getdents
            | Sysno::Getdents64
            | Sysno::Fstat
            | Sysno::Lseek
            | Sysno::Splice
            | Sysno::CopyFileRange => args[0],
            Sysno::Sendfile => args[1],
            _ => return None,
        };
        let (Fd::File { path, .. } | Fd::Dir { path, .. }) = cx.cur.fds.get(fd as i32)? else {
            return None;
        };
        let inside = format!("/proc/{}", self.vfs_for(cx).proc_path(&path.get())?);
        self.refresh_procfs(cx, &inside, mem)
    }

    /// Prepare a private procfs renderer for this syscall before taking
    /// the VFS lock for I/O. The task list sorts before the VFS. Releasing
    /// and reacquiring that lock mustn't switch views to another reader's.
    fn refresh_procfs(&self, cx: &mut ServiceCtx, path: &str, mem: &GuestMemory) -> Option<i64> {
        let maps = path.ends_with("/maps") || path.ends_with("/smaps");
        let protected = matches!(
            path.rsplit('/').next()?,
            "maps" | "smaps" | "auxv" | "syscall" | "exe"
        ) || path.contains("/fd/");
        let pid = maps_pid(path);
        let tasks = match self.visible_tasks(cx, pid.filter(|_| maps), pid.filter(|_| protected)) {
            Ok(tasks) => tasks,
            Err(e) if e == err(Errno::EAGAIN) => {
                cx.retry_busy();
                return Some(0);
            }
            Err(e) => return Some(e),
        };
        let tids = self.visible_thread_ids(cx);
        let mut live = self.proc_self_live(cx);
        live.tasks = tasks;
        live.tids = tids;
        if maps {
            live.maps = Self::render_maps(cx, mem);
        }
        {
            let mut sh = self.shared.lock().unwrap();
            let uts = sh.uts(cx.cur.ns.uts);
            live.hostname.clone_from(&uts.hostname);
            live.domainname.clone_from(&uts.domainname);
        }
        let mut view = crate::fs::ProcFs::with_resources(self.resources.clone());
        {
            let vfs = self.vfs_for(cx);
            live.mounts = vfs.listing();
            crate::fs::MountFs::attach_disks(&mut view, &vfs.disks());
        }
        if matches!(
            path,
            "/proc/net/dev" | "/proc/net/route" | "/proc/sys/net/ipv4/ip_forward"
        ) {
            let (devices, routes) = self.net.lock().unwrap().proc_network(cx.cur.ns.net);
            view.set_network(devices, routes, cx.cur.ns.net == 0);
        }
        view.update_self(live);
        cx.proc_view = Some(std::sync::Arc::new(std::sync::Mutex::new(Box::new(view))));
        None
    }

    /// Answer a syscall aimed at a `/proc/<pid>/ns/<kind>` link, if this is one.
    /// These don't resolve through the filesystem: a link's target only names the
    /// namespace, and opening it gives a descriptor for the namespace itself.
    pub(super) fn ns_path_syscall(
        &self,
        cx: &mut ServiceCtx,
        sys: crate::abi::arch::Sysno,
        args: &[u64; 6],
        mem: &mut GuestMemory,
    ) -> Option<i64> {
        use crate::abi::arch::Sysno;
        const AT_FDCWD: i64 = -100;
        const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
        // Either mount(2) operand can walk through /proc/thread-self/fd/N.
        // Install the caller's live links before resolving either operand.
        if matches!(sys, Sysno::Mount | Sysno::MountSetattr | Sysno::PivotRoot)
            && let Some(result) = self.refresh_procfs(cx, "/proc", mem)
        {
            return Some(result);
        }
        let (dirfd, ptr) = match sys {
            Sysno::Mount if args[3] & 4096 != 0 && args[3] & 32 == 0 => (AT_FDCWD, args[0]),
            Sysno::Open
            | Sysno::Stat
            | Sysno::Lstat
            | Sysno::Readlink
            | Sysno::Access
            | Sysno::Execve
            | Sysno::Chdir
            | Sysno::Chroot
            | Sysno::Statfs
            | Sysno::Umount2 => (AT_FDCWD, args[0]),
            Sysno::Openat
            | Sysno::Execveat
            | Sysno::Openat2
            | Sysno::Readlinkat
            | Sysno::Newfstatat
            | Sysno::Statx
            | Sysno::Faccessat
            | Sysno::Faccessat2 => (args[0] as i64, args[1]),
            _ => return None,
        };
        let raw = super::read_path(mem, ptr)?;
        let abs = self.resolve_path(&mut self.vfs_for(cx), cx, dirfd, &raw);
        // A bind mount (or a fresh proc mount) can have any name. A
        // directory named "proc" can equally well be on another filesystem.
        let inside = format!("/proc/{}", self.vfs_for(cx).proc_lookup_path(&abs)?);
        if let Some(result) = self.refresh_procfs(cx, &inside, mem) {
            return Some(result);
        }
        // Intermediate links such as thread-self now use the live task.
        let inside = format!("/proc/{}", self.vfs_for(cx).proc_path(&abs)?);
        // Look up another task's descriptors before taking the VFS lock
        // for readlink. The task list always precedes it in the lock order.
        let link =
            if matches!(sys, Sysno::Readlink | Sysno::Readlinkat) && !Self::trailing_slash(&raw) {
                let link = self.proc_fd_link(cx, &inside);
                if cx.block {
                    return Some(0);
                }
                link
            } else {
                None
            };
        if let Some(link) = link {
            let (buf, size) = if sys == Sysno::Readlink {
                (args[1], args[2])
            } else {
                (args[2], args[3])
            };
            let n = link.len().min(size as usize);
            return Some(if mem.write(buf, &link.as_bytes()[..n]).is_ok() {
                n as i64
            } else {
                err(Errno::EFAULT)
            });
        }
        if matches!(sys, Sysno::Open | Sysno::Openat | Sysno::Openat2)
            && let Some(who) = inside.strip_prefix("/proc/")?.strip_suffix("/mem")
        {
            let flags = match sys {
                Sysno::Open => args[1],
                Sysno::Openat => args[2],
                Sysno::Openat2
                    if args[3] == 24 && mem.read_u64(args[2].wrapping_add(16)).ok()? == 0 =>
                {
                    mem.read_u64(args[2]).ok()?
                }
                _ => return None,
            };
            return Some(self.open_proc_mem(cx, who, flags));
        }
        let (target, kind) = parse_ns_path(&inside)?;
        let id = match self.ns_of_target(cx, target, kind) {
            Ok(id) => id,
            Err(e) => return Some(e),
        };
        let attrs = || kind.attrs(id);
        Some(match sys {
            Sysno::Mount => self.sys_mount(
                &mut self.vfs_for(cx),
                cx,
                args,
                mem,
                Some(NamespaceFile(kind, id)),
            ),
            Sysno::Open | Sysno::Openat | Sysno::Openat2 => {
                let how = match sys {
                    Sysno::Open => OpenHow::of_open(self.arch, args[1], args[2]),
                    // Let the regular openat2 path enforce resolution restrictions.
                    Sysno::Openat2
                        if args[3] != 24 || mem.read_u64(args[2].wrapping_add(16)).ok()? != 0 =>
                    {
                        return None;
                    }
                    Sysno::Openat2 => {
                        let mode = mem.read_u64(args[2].wrapping_add(8)).ok()?;
                        OpenHow::of_openat2(self.arch, mem.read_u64(args[2]).ok()?, mode, 0)
                    }
                    _ => OpenHow::of_open(self.arch, args[2], args[3]),
                };
                let how = match how {
                    Ok(how) => how,
                    Err(e) => return Some(e),
                };
                let slash = Self::trailing_slash(&raw);
                if !how.follow && !slash || slash && how.has(O_CREAT) {
                    return None; // the link itself, which is the filesystem's
                }
                if how.directory || slash {
                    return Some(err(Errno::ENOTDIR));
                }
                let flags = how.flags;
                let fd = cx.cur.fds.alloc(Fd::Namespace { kind, id });
                cx.cur.fds.set_cloexec(fd, flags & 0o2000000 != 0);
                i64::from(fd)
            }
            Sysno::Readlink | Sysno::Readlinkat => {
                let (buf, size) = if sys == Sysno::Readlink {
                    (args[1], args[2])
                } else {
                    (args[2], args[3])
                };
                let link = kind.link(id);
                let n = link.len().min(size as usize);
                if mem.write(buf, &link.as_bytes()[..n]).is_err() {
                    return Some(err(Errno::EFAULT));
                }
                n as i64
            }
            // These see the link itself, which is the filesystem's.
            Sysno::Newfstatat if args[3] & AT_SYMLINK_NOFOLLOW != 0 => return None,
            Sysno::Statx if args[2] & AT_SYMLINK_NOFOLLOW != 0 => return None,
            Sysno::Stat | Sysno::Newfstatat => {
                let buf = if sys == Sysno::Stat { args[1] } else { args[2] };
                super::write_stat_or_fault(mem, buf, &attrs(), self.arch)
            }
            Sysno::Statx => {
                let bytes = super::stat::encode_statx(&attrs(), args[3] as u32, false);
                if mem.write(args[4], &bytes).is_err() {
                    return Some(err(Errno::EFAULT));
                }
                0
            }
            // It exists; like Linux's nsfs files, it can be read but not run.
            Sysno::Access | Sysno::Faccessat | Sysno::Faccessat2 => {
                let mode = if sys == Sysno::Access {
                    args[1]
                } else {
                    args[2]
                };
                if mode & 1 != 0 { err(Errno::EACCES) } else { 0 }
            }
            _ => return None,
        })
    }

    /// `setns(fd, nstype)`: join the namespace `fd` refers to, or with a pidfd,
    /// those of the kinds in `nstype` that the process it names is in. Every
    /// namespace is checked before any is joined (Linux's `validate_nsset`),
    /// with the caller's credentials as they were: `CAP_SYS_ADMIN` over each
    /// namespace and in the user namespace the caller ends up in.
    pub(super) fn sys_setns(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        fd: u64,
        nstype: u64,
    ) -> i64 {
        use super::caps::{CAP_SYS_ADMIN, CAP_SYS_CHROOT};
        const ALL: u64 = CLONE_NEWTIME
            | CLONE_NEWNS
            | CLONE_NEWCGROUP
            | CLONE_NEWUTS
            | CLONE_NEWIPC
            | CLONE_NEWUSER
            | CLONE_NEWPID
            | CLONE_NEWNET;
        /// The order Linux installs them in, the user namespace first.
        const ORDER: [NsKind; 8] = [
            NsKind::User,
            NsKind::Mnt,
            NsKind::Uts,
            NsKind::Ipc,
            NsKind::Pid,
            NsKind::Cgroup,
            NsKind::Net,
            NsKind::Time,
        ];
        if nstype & !ALL != 0 {
            return err(Errno::EINVAL);
        }
        let targets: Vec<(NsKind, u32)> = match cx.cur.fds.get(fd as i32).cloned() {
            Some(Fd::Namespace { kind, id }) => {
                if nstype != 0 && nstype != kind.flag() {
                    return err(Errno::EINVAL);
                }
                vec![(kind, id)]
            }
            Some(Fd::Pidfd(i)) => {
                if nstype == 0 {
                    return err(Errno::EINVAL);
                }
                let pid = self.pollfds.lock().unwrap().pidfds[i].target_pid;
                let target = if pid == cx.cur.pid {
                    cx.cur.ns
                } else {
                    let task = sh.procs.iter().flatten().find(|p| p.info.pid == pid);
                    match task {
                        Some(p) if !matches!(p.info.run, RunState::Zombie(_)) => p.info.ns,
                        _ => return err(Errno::ESRCH),
                    }
                };
                ORDER
                    .into_iter()
                    .filter(|k| nstype & k.flag() != 0)
                    .map(|k| (k, target.get(k)))
                    .collect()
            }
            Some(_) => return err(Errno::EINVAL),
            None => return err(Errno::EBADF),
        };
        let others_share_tgid = sh.procs.iter().flatten().any(|p| {
            p.info.tgid == cx.cur.tgid
                && p.info.pid != cx.cur.pid
                && !matches!(p.info.run, RunState::Zombie(_))
        });
        // Mount setns changes root and cwd. A thread may do this after
        // unshare(CLONE_FS), but a process sharing fs_struct may not.
        let shared_fs = sh.procs.iter().flatten().any(|p| {
            p.info.fs == cx.cur.fs
                && p.info.pid != cx.cur.pid
                && !matches!(p.info.run, RunState::Zombie(_))
        });
        // The user namespace the caller will be in, where it needs privilege too.
        let mut user_after = cx.cur.ns.user;
        for &(kind, id) in &targets {
            if kind == NsKind::User {
                if id == cx.cur.ns.user || others_share_tgid || shared_fs {
                    return err(Errno::EINVAL);
                }
                if !self.ns_capable(cx, id, CAP_SYS_ADMIN) {
                    return err(Errno::EPERM);
                }
                user_after = id;
                continue;
            }
            if kind == NsKind::Mnt && shared_fs {
                return err(Errno::EINVAL);
            }
            let chroot_ok = kind != NsKind::Mnt || self.ns_capable(cx, user_after, CAP_SYS_CHROOT);
            if !self.may_administer(cx, id)
                || !self.ns_capable(cx, user_after, CAP_SYS_ADMIN)
                || !chroot_ok
            {
                return err(Errno::EPERM);
            }
            if matches!(kind, NsKind::Pid | NsKind::PidForChildren)
                && !self.may_join_pid_namespace(cx, id)
            {
                return err(Errno::EINVAL);
            }
        }
        let old_mnt = cx.cur.ns.mnt;
        for (kind, id) in targets {
            if kind == NsKind::User {
                self.join_user_namespace(cx, id);
            } else {
                Self::join_namespace(&mut cx.cur.ns, kind, id);
            }
        }
        if cx.cur.ns.mnt != old_mnt {
            Self::reset_to_new_root(cx);
            self.carry_open_files(sh, cx, old_mnt);
        }
        0
    }

    /// Move into user namespace `id`, which `setns` has checked. It gets every
    /// capability there; its ids stay the same ids, seen through the new maps.
    fn join_user_namespace(&self, cx: &mut ServiceCtx, id: u32) {
        use super::userns::IdKind;
        let current = cx.cur.ns.user;
        let users = self.users.lock().unwrap();
        let c = cx.cur.creds;
        let view = |kind, value| {
            let global = users.to_global(current, kind, value).unwrap_or(value);
            users.seen_from_global(id, kind, global)
        };
        cx.cur.creds = super::Creds {
            ruid: view(IdKind::Uid, c.ruid),
            euid: view(IdKind::Uid, c.euid),
            suid: view(IdKind::Uid, c.suid),
            fsuid: view(IdKind::Uid, c.fsuid),
            rgid: view(IdKind::Gid, c.rgid),
            egid: view(IdKind::Gid, c.egid),
            sgid: view(IdKind::Gid, c.sgid),
            fsgid: view(IdKind::Gid, c.fsgid),
        };
        drop(users);
        cx.cur.ns.user = id;
        cx.cur.caps = super::caps::CapSets::full();
    }

    /// A task entering a mount namespace starts at its root, as paths from where
    /// it was don't mean anything there.
    fn reset_to_new_root(cx: &mut ServiceCtx) {
        cx.cur.root = super::OpenPath::root();
        cx.cur.cwd = super::OpenPath::root();
    }

    /// Join one namespace. Joining a PID or time namespace affects only the
    /// children the task goes on to create, as on Linux.
    fn join_namespace(ns: &mut NsProxy, kind: NsKind, id: u32) {
        match kind {
            NsKind::Cgroup => ns.cgroup = id,
            NsKind::Ipc => ns.ipc = id,
            NsKind::Mnt => ns.mnt = id,
            NsKind::Net => ns.net = id,
            NsKind::Pid | NsKind::PidForChildren => ns.pid_for_children = id,
            NsKind::Time | NsKind::TimeForChildren => ns.time_for_children = id,
            NsKind::User => ns.user = id,
            NsKind::Uts => ns.uts = id,
        }
    }
}

/// The task a `/proc/<pid>/maps` (or `/proc/<pid>/task/<tid>/maps`) path
/// names, by the number the reader knows it by; `None` for `self` and
/// `thread-self`, or a path of another shape.
fn maps_pid(path: &str) -> Option<u32> {
    let rest = path.strip_prefix("/proc/")?;
    rest.split('/').next()?.parse().ok()
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_maps_path_names_its_task() {
        assert_eq!(super::maps_pid("/proc/42/maps"), Some(42));
        assert_eq!(super::maps_pid("/proc/42/task/43/smaps"), Some(42));
        assert_eq!(super::maps_pid("/proc/x/proc/7/maps"), None);
        assert_eq!(super::maps_pid("/proc/self/maps"), None);
        assert_eq!(super::maps_pid("/proc/thread-self/maps"), None);
    }

    use super::*;

    #[test]
    fn procfs_view_survives_an_interleaved_read_by_another_cpu() {
        let (k, mem, _, mut outer) = super::super::testutil::setup();
        let mut inner = ServiceCtx::for_test();
        outer.cur.comm = "outer".into();
        inner.cur.pid = 7;
        inner.cur.tgid = 7;
        inner.cur.comm = "inner".into();
        inner.cur.ns.pid = 1;
        {
            let mut pids = k.pids.lock().unwrap();
            pids.create(1, 0).unwrap();
            pids.add_task(7, 1);
        }
        let path = "/view/1/comm";
        k.vfs_for(&outer)
            .mount("/view", Box::new(crate::fs::ProcFs::default()));
        assert_eq!(k.refresh_procfs(&mut outer, "/proc/1/comm", &mem), None);
        assert_eq!(k.refresh_procfs(&mut inner, "/proc/1/comm", &mem), None);
        // Both readers see themselves as PID 1.
        assert_eq!(k.vfs_for(&outer).read_file(path).unwrap(), b"outer\n");
        assert_eq!(k.vfs_for(&inner).read_file(path).unwrap(), b"inner\n");
    }

    #[test]
    fn paths_naming_a_namespace_link_are_recognized() {
        let cur = NsTarget::Current;
        assert_eq!(parse_ns_path("/proc/self/ns/uts"), Some((cur, NsKind::Uts)));
        assert_eq!(
            parse_ns_path("/proc/thread-self/ns/mnt"),
            Some((cur, NsKind::Mnt))
        );
        assert_eq!(
            parse_ns_path("/proc/42/ns/pid_for_children"),
            Some((NsTarget::Pid(42), NsKind::PidForChildren))
        );
        for other in [
            "/proc/nonexistent/proc/self/ns/uts",
            "/proc/self/ns",
            "/proc/self/ns/nope",
            "/proc/x/ns/uts",
            "/tmp/ns/uts",
        ] {
            assert_eq!(parse_ns_path(other), None, "{other}");
        }
    }

    #[test]
    fn links_look_like_linux_and_differ_by_namespace() {
        assert!(NsKind::Uts.link(0).starts_with("uts:["));
        assert!(NsKind::PidForChildren.link(5).starts_with("pid:["));
        assert_eq!(NsKind::Pid.link(5), NsKind::PidForChildren.link(5));
        assert_ne!(NsKind::Uts.inode(1), NsKind::Uts.inode(2));
        assert_ne!(NsKind::Ipc.inode(1), NsKind::Uts.inode(1));
    }
}
