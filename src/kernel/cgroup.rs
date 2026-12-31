//! The kernel's side of cgroups (see [`crate::fs::cgroupfs`]): putting new
//! tasks in their cgroup and enforcing `pids.max`, charging CPU time to
//! `cpu.max` and handing tasks their cgroup's `cpu` settings, keeping the
//! frame allocator's memory cgroups in step and killing a task when one is out
//! of memory, the writes that act on tasks
//! (`cgroup.procs`, `cgroup.threads`, `cgroup.kill`, `cgroup.freeze`), the pids
//! a reader of `cgroup.procs` sees, and `/proc/<pid>/cgroup`.
//!
//! The tree's lock is a leaf, taken after `shared` when both are needed.

use super::{Fd, GuestMemory, Kernel, ProcInfo, RunState, ServiceCtx, Shared, err, poll};
use crate::abi::errno::Errno;
use crate::fs::cgroupfs::{CgroupTree, KERNEL_FILES, SCHED_FILES, SchedState};

const SIGKILL_BIT: u64 = 1 << (9 - 1);

/// What a write to `memory.max` is to do next (see [`Kernel::memcg_shrink`]).
pub(super) enum Shrink {
    /// The cgroup fits, or there's no one left to kill.
    Done,
    /// A task was killed to make room: try again once it's gone.
    Wait,
    /// The writer itself was picked.
    KillSelf,
}

fn live(p: &ProcInfo) -> bool {
    !matches!(p.run, RunState::Zombie(_))
}

/// Kill `victim` for memory cgroup `slot`'s `memory.max` (and, with
/// `memory.oom.group`, the cgroup asking for that), counting it in
/// `memory.events`. Returns whether the caller is among them.
fn oom_kill(
    sh: &mut Shared,
    tree: &mut CgroupTree,
    cx: &ServiceCtx,
    victim: i32,
    slot: u16,
) -> bool {
    let node = tree.node_of(victim);
    let group = tree.record_oom(node, slot);
    let doomed =
        |pid: i32| pid == victim || group.is_some_and(|g| tree.is_within(tree.node_of(pid), g));
    for p in sh.procs.iter_mut().flatten() {
        if doomed(p.info.pid) && live(&p.info) && p.info.pid != cx.cur.pid {
            p.info.pending |= SIGKILL_BIT;
            p.info.oom_victim = true;
            p.info.parked = false;
            p.info.frozen = false;
            p.info.run = RunState::Running;
        }
    }
    doomed(cx.cur.pid)
}

/// What the cgroup code needs of a task.
struct TaskState {
    pid: i32,
    tgid: i32,
    zombie: bool,
    cpu_ns: u64,
}

fn tasks_of(sh: &Shared, cx: &ServiceCtx) -> Vec<TaskState> {
    sh.procs
        .iter()
        .flatten()
        .map(|p| &p.info)
        .chain([&cx.cur])
        .map(|i| TaskState {
            pid: i.pid,
            tgid: i.tgid,
            zombie: matches!(i.run, RunState::Zombie(_)),
            cpu_ns: i.cpu_ns as u64,
        })
        .collect()
}

/// Mark the tasks that have exited since the tree last looked: they no longer
/// make their cgroup populated, and their CPU time is the cgroup's to keep.
fn sync_exits(tree: &mut CgroupTree, tasks: &[TaskState]) {
    for tid in tree.live_members() {
        match tasks.iter().find(|t| t.pid == tid) {
            Some(t) if !t.zombie => {}
            Some(t) => tree.exit(tid, t.cpu_ns),
            None => tree.exit(tid, 0),
        }
    }
}

impl Kernel {
    /// Whether a new task forked by the caller may go into `into` (or the
    /// caller's own cgroup): `EAGAIN` past a `pids.max` on the way up. A new
    /// thread goes elsewhere only within the caller's resource domain.
    pub(super) fn cgroup_can_fork(
        &self,
        cx: &ServiceCtx,
        into: Option<u32>,
        thread: bool,
    ) -> Result<(), i64> {
        let mut tree = self.cgroups.lock().unwrap();
        if let Some(node) = into {
            // A directory descriptor (even O_PATH) does not confer the
            // right to move a new task into the directory's cgroup.
            Self::check_cgroup_move(cx, &tree, tree.node_of(cx.cur.pid), node)?;
            Self::check_cgroup_write(cx, &tree, node)?;
            if thread {
                tree.check_thread_attach(cx.cur.pid, node)
                    .map_err(|e| err(Errno(e)))?;
            }
        }
        let node = into.unwrap_or_else(|| tree.node_of(cx.cur.pid));
        tree.can_fork(node, into.is_some())
            .map_err(|e| err(Errno(e)))
    }

    /// Put new task `tid` in its cgroup. Returns how it's to be scheduled.
    pub(super) fn cgroup_fork(&self, cx: &ServiceCtx, tid: i32, into: Option<u32>) -> SchedState {
        let mut tree = self.cgroups.lock().unwrap();
        let node = into.unwrap_or_else(|| tree.node_of(cx.cur.pid));
        tree.attach_new(tid, node);
        tree.sched_state(node, poll::now_ns())
    }

    /// Charge `ns` of CPU time the running task used to the `cpu.max` quotas
    /// of its cgroup and those above. One that runs out holds every task below
    /// it until its next period.
    pub(super) fn cgroup_charge_cpu(&self, cx: &mut ServiceCtx, ns: u64) {
        let now = poll::now_ns();
        let (until, newly) = {
            let mut tree = self.cgroups.lock().unwrap();
            let node = tree.node_of(cx.cur.pid);
            tree.charge_cpu(node, ns, now)
        };
        cx.cur.throttled_until = until;
        if let Some(node) = newly {
            let mut sh = self.shared.lock().unwrap();
            let tree = self.cgroups.lock().unwrap();
            let below = tree.subtree(node);
            for p in sh.procs.iter_mut().flatten() {
                if below.contains(&tree.node_of(p.info.pid)) {
                    p.info.throttled_until = p.info.throttled_until.max(until);
                }
            }
        }
    }

    /// Share the CPU among cgroups by their `cpu.weight`, as runnable tasks
    /// stand now (see [`CgroupTree::group_scales`]): done before the
    /// schedulers pick, when some cgroup has the `cpu` controller.
    pub(super) fn rebalance_cpu_weights(&self, sh: &mut Shared) {
        let tree = self.cgroups.lock().unwrap();
        if !tree.weights_active() {
            return;
        }
        let runnable = |p: &ProcInfo| {
            p.run == RunState::Running && !p.parked && !p.held() && super::rt_priority(p).is_none()
        };
        let tasks: Vec<(i32, u128)> = sh
            .procs
            .iter()
            .flatten()
            .filter(|p| runnable(&p.info))
            .map(|p| (p.info.pid, super::task_weight(&p.info)))
            .collect();
        let scales = tree.group_scales(&tasks);
        drop(tree);
        let mut scales = tasks.iter().map(|t| t.0).zip(scales);
        let mut next = scales.next();
        for p in sh.procs.iter_mut().flatten() {
            match next {
                Some((pid, scale)) if pid == p.info.pid => {
                    p.info.cg_scale = scale;
                    next = scales.next();
                }
                _ => {}
            }
        }
    }

    /// Hand every task its cgroup's current settings (frozen, `cpu.weight`,
    /// `cpu.max`, memory cgroup), after a write that may have changed them,
    /// first giving the frame allocator the memory cgroups and limits there
    /// now are.
    pub(super) fn cgroup_resync(&self, cx: &mut ServiceCtx, mem: &GuestMemory) {
        let mut sh = self.shared.lock().unwrap();
        let mut tree = self.cgroups.lock().unwrap();
        mem.with_allocator(|fa| tree.sync_memcgs(fa));
        let now = poll::now_ns();
        let apply = |p: &mut ProcInfo| {
            let st = tree.sched_state(tree.node_of(p.pid), now);
            p.frozen = st.frozen;
            p.cg_scale = st.scale;
            p.throttled_until = st.throttled_until;
            p.memcg = st.memcg;
        };
        for p in sh.procs.iter_mut().flatten() {
            apply(&mut p.info);
        }
        apply(&mut cx.cur);
    }

    /// Memory cgroup `slot` refused memory at its `memory.max`, while the
    /// caller ran: kill a task in it, as Linux's out-of-memory killer does —
    /// the caller, if it's in there (it asked for the memory), or else another
    /// task of that cgroup — and, with `memory.oom.group`, every task of the
    /// cgroup that asks for it. Returns whether the caller is to die.
    pub(super) fn memcg_oom(&self, cx: &mut ServiceCtx, slot: u16) -> bool {
        let mut sh = self.shared.lock().unwrap();
        let mut tree = self.cgroups.lock().unwrap();
        let Some(domain) = tree.node_of_memcg(slot) else {
            return false;
        };
        let me = tree.node_of(cx.cur.pid);
        let victim = if tree.is_within(me, domain) {
            Some(cx.cur.pid)
        } else {
            sh.procs
                .iter()
                .flatten()
                .map(|p| &p.info)
                .find(|p| live(p) && tree.is_within(tree.node_of(p.pid), domain))
                .map(|p| p.pid)
        };
        victim.is_some_and(|v| oom_kill(&mut sh, &mut tree, cx, v, slot))
    }

    /// A write to `memory.reclaim` of cgroup `node`: reclaim that much from
    /// it, `EAGAIN` if there wasn't that much to take, as Linux's
    /// `memory_reclaim` (which takes the page cache only, with no swap).
    fn memcg_reclaim(&self, node: u32, text: &str, mem: &GuestMemory) -> Result<(), i64> {
        let mut words = text.split_whitespace();
        let pages = words
            .next()
            .and_then(|w| crate::fs::cgroupfs::parse_mem_pages(w).ok().flatten())
            .ok_or_else(|| err(Errno::EINVAL))?;
        // The only key Linux takes is `swappiness=N` (0..=200, or "max").
        for w in words {
            let ok = w
                .strip_prefix("swappiness=")
                .is_some_and(|v| v == "max" || v.parse::<u32>().is_ok_and(|n| n <= 200));
            if !ok {
                return Err(err(Errno::EINVAL));
            }
        }
        let Some(slot) = self.cgroups.lock().unwrap().memcg_slot(node) else {
            return Err(err(Errno::EAGAIN));
        };
        let got = mem.with_allocator(|fa| fa.reclaim_pages(slot, pages));
        if got < pages {
            return Err(err(Errno::EAGAIN));
        }
        Ok(())
    }

    /// After a write to `memory.max` of cgroup `node`: while what it's
    /// charged is over the new limit, reclaim its page cache and then kill
    /// its tasks, biggest first, as Linux's `memory_max_write` does.
    /// One victim at a time: while one is dying, the writer waits for it.
    pub(super) fn memcg_shrink(&self, cx: &mut ServiceCtx, node: u32, mem: &GuestMemory) -> Shrink {
        let mut sh = self.shared.lock().unwrap();
        let mut tree = self.cgroups.lock().unwrap();
        let Some(slot) = tree.memcg_slot(node) else {
            return Shrink::Done;
        };
        let over = mem.with_allocator(|fa| fa.shrink_to_max(slot));
        if !over {
            return Shrink::Done;
        }
        let tasks: Vec<&ProcInfo> = sh
            .procs
            .iter()
            .flatten()
            .map(|p| &p.info)
            .chain([&cx.cur])
            .filter(|p| live(p) && tree.is_within(tree.node_of(p.pid), node))
            .collect();
        if tasks.iter().any(|p| p.pending & SIGKILL_BIT != 0) {
            return Shrink::Wait;
        }
        // Linux's `oom_badness` ranks processes by what they hold; here that's
        // what their address space maps (one that's busy elsewhere counts 0).
        let size = |p: &ProcInfo| {
            if p.mm == cx.cur.mm {
                mem.mapped_bytes()
            } else {
                sh.spaces
                    .get(p.mm)
                    .and_then(|s| s.try_lock().ok().map(|m| m.mapped_bytes()))
                    .unwrap_or(0)
            }
        };
        // Guest OOM adjustments bias the choice, never the hard limit.
        let score = |p: &ProcInfo| {
            let adj = p.oom_score_adj.load(std::sync::atomic::Ordering::Relaxed);
            i128::from(size(p)) + i128::from(adj) * i128::from(self.resources.memory()) / 1000
        };
        let Some(victim) = tasks
            .iter()
            .max_by_key(|p| (score(p), p.pid))
            .map(|p| p.pid)
        else {
            tree.record_oom_attempt(slot);
            return Shrink::Done;
        };
        if oom_kill(&mut sh, &mut tree, cx, victim, slot) {
            Shrink::KillSelf
        } else {
            Shrink::Wait
        }
    }

    /// Control writes require a writable fd and mount, including for files
    /// whose writes are handled here before ordinary filesystem dispatch.
    pub(super) fn cgroup_file_of(&self, cx: &ServiceCtx, fd: u64) -> Option<(u32, String)> {
        let Some(Fd::File {
            path,
            writable: true,
            ..
        }) = cx.cur.fds.get(fd as i32)
        else {
            return None;
        };
        let mut vfs = self.vfs_for(cx);
        let at = vfs.cgroup_at(&path.get())?;
        vfs.check_write(&path.get()).ok()?;
        Some((at.1, at.2?))
    }

    /// Whether cgroup file `name` is one whose writes change how tasks are
    /// scheduled, so [`Self::cgroup_resync`] is due after one.
    pub(super) fn is_cgroup_sched_file(name: &str) -> bool {
        SCHED_FILES.contains(&name)
    }

    /// The cgroup a `clone3` `CLONE_INTO_CGROUP` descriptor names.
    pub(super) fn cgroup_of_fd(&self, cx: &ServiceCtx, fd: u64) -> Result<u32, i64> {
        self.cgroup_directory(cx, fd, true)
    }

    fn cgroup_directory(&self, cx: &ServiceCtx, fd: u64, write: bool) -> Result<u32, i64> {
        let fd = i32::try_from(fd).map_err(|_| err(Errno::EBADF))?;
        let path = match cx.cur.fds.get(fd) {
            Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => path.clone(),
            _ => return Err(err(Errno::EBADF)),
        };
        let mut vfs = self.vfs_for(cx);
        let Some((_, node, None)) = vfs.cgroup_at(&path.get()) else {
            return Err(err(Errno::EBADF));
        };
        if write {
            vfs.check_write(&path.get())
                .map_err(|e| super::io_errno(&e))?;
        }
        Ok(node)
    }

    /// Work out what readers of the cgroup files see, from the caller's point
    /// of view: the pids in each cgroup by its numbers, and CPU time used.
    /// Done when the caller opens a file in a `cgroup2` mount.
    pub(super) fn cgroup_refresh(&self, cx: &ServiceCtx, mem: &GuestMemory) {
        let (tasks, threads) = {
            let sh = self.shared.lock().unwrap();
            let threads: Vec<bool> = sh
                .procs
                .iter()
                .flatten()
                .map(|p| p.info.is_thread)
                .chain([cx.cur.is_thread])
                .collect();
            (tasks_of(&sh, cx), threads)
        };
        let mut tree = self.cgroups.lock().unwrap();
        sync_exits(&mut tree, &tasks);
        let mut view = crate::fs::cgroupfs::View::default();
        for (t, _) in tasks.iter().zip(&threads).filter(|(t, _)| !t.zombie) {
            let node = tree.node_of(t.pid);
            let tid = self.visible_pid(cx, t.pid);
            let tgid = self.visible_pid(cx, t.tgid);
            view.threads.entry(node).or_default().push(tid);
            // A process in a threaded subtree is listed in its thread root.
            let procs = view.procs.entry(tree.domain_of(node)).or_default();
            if !procs.contains(&tgid) {
                procs.push(tgid);
            }
            for n in tree.chain(node) {
                *view.cpu_ns.entry(n).or_default() += t.cpu_ns;
            }
        }
        for list in view.procs.values_mut().chain(view.threads.values_mut()) {
            list.sort_unstable();
        }
        for (node, cpu) in &mut view.cpu_ns {
            *cpu += tree.dead_cpu_ns(*node);
        }
        tree.view = view;
        mem.with_allocator(|fa| {
            tree.sync_memcgs(fa);
            tree.refresh_memory(fa);
        });
    }

    /// Before an open: if it's of a file in a `cgroup2` mount, bring what it
    /// will read up to date (see [`Self::cgroup_refresh`]).
    pub(super) fn cgroup_open_hook(
        &self,
        cx: &ServiceCtx,
        sys: crate::abi::arch::Sysno,
        args: &[u64; 6],
        mem: &GuestMemory,
    ) {
        use crate::abi::arch::Sysno;
        const AT_FDCWD: i64 = -100;
        let (dirfd, ptr) = match sys {
            Sysno::Open => (AT_FDCWD, args[0]),
            Sysno::Openat | Sysno::Openat2 => (args[0] as i64, args[1]),
            _ => return,
        };
        let Some(raw) = super::read_path(mem, ptr) else {
            return;
        };
        let abs = self.resolve_path(&mut self.vfs_for(cx), cx, dirfd, &raw);
        let in_cgroup = self.vfs_for(cx).cgroup_at(&abs).is_some();
        if in_cgroup {
            self.cgroup_refresh(cx, mem);
        }
    }

    /// `/proc/<pid>/cgroup` for task `tid`, as the caller sees it: its path
    /// below the caller's cgroup namespace root.
    pub(super) fn cgroup_line(&self, cx: &ServiceCtx, tid: i32) -> String {
        let tree = self.cgroups.lock().unwrap();
        let root = tree.ns_root(cx.cur.ns.cgroup);
        format!("0::{}\n", tree.path_from(root, tree.node_of(tid)))
    }

    /// A write to `cgroup.procs`, `cgroup.threads`, `cgroup.kill` or
    /// `cgroup.freeze`, which act on tasks; `None` for any other write.
    /// `node` and `file` are the file written ([`Self::cgroup_file_of`]).
    pub(super) fn cgroup_control_write(
        &self,
        cx: &mut ServiceCtx,
        (node, file): (u32, &str),
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> Option<i64> {
        if !KERNEL_FILES.contains(&file) {
            return None;
        }
        let Ok(bytes) = mem.read_vec(buf, count.min(4096) as usize) else {
            return Some(err(Errno::EFAULT));
        };
        let text = String::from_utf8_lossy(&bytes).trim().to_string();
        let result = match file {
            "cgroup.procs" | "cgroup.threads" => {
                self.cgroup_move(cx, node, &text, file == "cgroup.threads")
            }
            "cgroup.kill" => self.cgroup_kill(cx, node, &text),
            "memory.reclaim" => self.memcg_reclaim(node, &text, mem),
            _ => self.cgroup_freeze(cx, node, &text),
        };
        Some(result.map_or_else(|e| e, |()| count as i64))
    }

    /// A delegated cgroup's owner may write its `cgroup.procs`.
    fn check_cgroup_write(cx: &ServiceCtx, tree: &CgroupTree, node: u32) -> Result<(), i64> {
        if !Self::capable(cx, super::caps::CAP_DAC_OVERRIDE)
            && tree.owner(node).0 != cx.cur.creds.fsuid
        {
            return Err(err(Errno::EACCES));
        }
        Ok(())
    }

    /// Moving a task (including at birth) requires access to both ends in
    /// the caller's namespace and write permission at their common ancestor.
    fn check_cgroup_move(
        cx: &ServiceCtx,
        tree: &CgroupTree,
        from: u32,
        node: u32,
    ) -> Result<(), i64> {
        let root = tree
            .live_ns_root(cx.cur.ns.cgroup)
            .ok_or_else(|| err(Errno::ENOENT))?;
        if !tree.is_within(node, root) || !tree.is_within(from, root) {
            return Err(err(Errno::ENOENT));
        }
        Self::check_cgroup_write(cx, tree, tree.common_ancestor(from, node))
    }

    /// Move the process (or, for `cgroup.threads`, the thread) whose id is
    /// `text` (0 for the caller) into cgroup `node`.
    fn cgroup_move(
        &self,
        cx: &mut ServiceCtx,
        node: u32,
        text: &str,
        thread: bool,
    ) -> Result<(), i64> {
        let local: i32 = text.parse().map_err(|_| err(Errno::EINVAL))?;
        let target = if local == 0 {
            cx.cur.pid
        } else {
            self.global_pid(cx, local)
                .ok_or_else(|| err(Errno::ESRCH))?
        };
        let mut sh = self.shared.lock().unwrap();
        let tasks = tasks_of(&sh, cx);
        let Some(task) = tasks.iter().find(|t| t.pid == target && !t.zombie) else {
            return Err(err(Errno::ESRCH));
        };
        let tgid = task.tgid;
        let mut tree = self.cgroups.lock().unwrap();
        sync_exits(&mut tree, &tasks);
        Self::check_cgroup_move(cx, &tree, tree.node_of(target), node)?;
        if thread {
            // A thread moves on its own only within its resource domain.
            tree.check_thread_attach(target, node)
                .map_err(|e| err(Errno(e)))?;
        } else {
            tree.check_attach(node).map_err(|e| err(Errno(e)))?;
        }
        let moving: Vec<(i32, bool)> = tasks
            .iter()
            .filter(|t| {
                if thread {
                    t.pid == target
                } else {
                    t.tgid == tgid
                }
            })
            .map(|t| (t.pid, !t.zombie))
            .collect();
        tree.migrate(&moving, node);
        let st = tree.sched_state(node, poll::now_ns());
        drop(tree);
        let apply = |p: &mut ProcInfo| {
            if moving.iter().any(|&(t, _)| t == p.pid) {
                p.frozen = st.frozen;
                p.cg_scale = st.scale;
                p.throttled_until = st.throttled_until;
                p.memcg = st.memcg;
            }
        };
        for p in sh.procs.iter_mut().flatten() {
            apply(&mut p.info);
        }
        apply(&mut cx.cur);
        Ok(())
    }

    /// `cgroup.kill`: `1` kills every task in the cgroup and below.
    fn cgroup_kill(&self, cx: &mut ServiceCtx, node: u32, text: &str) -> Result<(), i64> {
        if text != "1" {
            return Err(err(Errno::EINVAL));
        }
        let mut sh = self.shared.lock().unwrap();
        let tree = self.cgroups.lock().unwrap();
        // Killing is per process, so not something a threaded cgroup does.
        if tree.is_threaded(node) {
            return Err(err(Errno::EOPNOTSUPP));
        }
        let doomed = tree.subtree(node);
        let hit = |tid: i32| doomed.contains(&tree.node_of(tid));
        for p in sh.procs.iter_mut().flatten() {
            if hit(p.info.pid) && !matches!(p.info.run, RunState::Zombie(_)) {
                p.info.pending |= SIGKILL_BIT;
                p.info.parked = false;
                p.info.run = RunState::Running;
            }
        }
        if hit(cx.cur.pid) {
            cx.cur.pending |= SIGKILL_BIT;
        }
        Ok(())
    }

    /// `cgroup.freeze`: `1` stops every task in the cgroup and below from
    /// running until it's `0` again (and no cgroup above is frozen).
    fn cgroup_freeze(&self, cx: &mut ServiceCtx, node: u32, text: &str) -> Result<(), i64> {
        let on = match text {
            "0" => false,
            "1" => true,
            _ => return Err(err(Errno::EINVAL)),
        };
        let mut sh = self.shared.lock().unwrap();
        let mut tree = self.cgroups.lock().unwrap();
        if !tree.set_freeze(node, on) {
            return Ok(());
        }
        let below = tree.subtree(node);
        for p in sh.procs.iter_mut().flatten() {
            let n = tree.node_of(p.info.pid);
            if below.contains(&n) {
                p.info.frozen = tree.frozen(n);
                p.info.parked = false;
            }
        }
        let n = tree.node_of(cx.cur.pid);
        if below.contains(&n) {
            cx.cur.frozen = tree.frozen(n);
        }
        Ok(())
    }

    /// The root a new `cgroup2` mount shows: the mounter's namespace's.
    pub(super) fn cgroup_mount_root(&self, cx: &ServiceCtx) -> Result<u32, i64> {
        if !self.may_administer(cx, cx.cur.ns.cgroup) {
            return Err(err(Errno::EPERM));
        }
        self.cgroups
            .lock()
            .unwrap()
            .live_ns_root(cx.cur.ns.cgroup)
            .ok_or_else(|| err(Errno::ENOENT))
    }
}

impl Kernel {
    /// A narrow guest-only subset of bpf(2) for cgroup device rules.
    /// Device creation is already refused for all guest mknod calls.
    pub(super) fn device_bpf(
        &self,
        cx: &mut ServiceCtx,
        args: &[u64; 6],
        mem: &mut GuestMemory,
    ) -> i64 {
        use crate::fs::cgroupfs::DeviceFilter;
        const PROG_LOAD: u64 = 5;
        const PROG_ATTACH: u64 = 8;
        const PROG_QUERY: u64 = 16;
        const CGROUP_DEVICE: u32 = 6;
        const DEVICE_PROG: u32 = 15;
        let min = match args[0] {
            PROG_LOAD => 24,
            PROG_ATTACH => 16,
            PROG_QUERY => 28,
            _ => return err(Errno::ENOSYS),
        };
        if !cx.cur.host_capable(super::caps::CAP_SYS_ADMIN) {
            return err(Errno::EPERM);
        }
        if args[2] < min || args[2] > 4096 {
            return err(Errno::EINVAL);
        }
        let a = args[1];
        let Ok(attr) = mem.read_vec(a, args[2] as usize) else {
            return err(Errno::EFAULT);
        };
        let word = |at: usize| u32::from_le_bytes(attr[at..at + 4].try_into().unwrap());
        let ptr = |at: usize| u64::from_le_bytes(attr[at..at + 8].try_into().unwrap());
        if args[0] == PROG_LOAD {
            if word(0) != DEVICE_PROG {
                return err(Errno::ENOSYS);
            }
            let count = word(4) as usize;
            if count == 0 || count > DeviceFilter::MAX_INSNS {
                return err(Errno::EINVAL);
            }
            let Ok(bytes) = mem.read_vec(ptr(8), count * 8) else {
                return err(Errno::EFAULT);
            };
            let Some(filter) = DeviceFilter::decode(&bytes) else {
                return err(Errno::EINVAL);
            };
            let fd = cx.cur.fds.alloc(Fd::DeviceFilter(filter));
            cx.cur.fds.set_cloexec(fd, true);
            return i64::from(fd);
        }
        let query = args[0] == PROG_QUERY;
        if word(if query { 4 } else { 8 }) != CGROUP_DEVICE {
            return err(Errno::ENOSYS);
        }
        let node = match self.cgroup_directory(cx, u64::from(word(0)), !query) {
            Ok(n) => n,
            Err(e) => return e,
        };
        if query {
            if word(8) != 0 {
                return err(Errno::EINVAL);
            }
            let present = self.cgroups.lock().unwrap().device_filter(node).is_some();
            if mem
                .write(a.wrapping_add(24), &u32::from(present).to_le_bytes())
                .is_err()
            {
                return err(Errno::EFAULT);
            }
            if present && ptr(16) != 0 {
                if word(24) == 0 {
                    return err(Errno::ENOSPC);
                }
                if mem
                    .write(ptr(16), &node.wrapping_add(1).to_le_bytes())
                    .is_err()
                {
                    return err(Errno::EFAULT);
                }
            }
            return 0;
        }
        // Only a single, immutable policy per cgroup. Never overwrite
        // or detach an existing restriction.
        if !matches!(word(12), 0 | 2) {
            return err(Errno::EINVAL);
        }
        let Some(Fd::DeviceFilter(policy)) = cx.cur.fds.get(word(4) as i32) else {
            return err(Errno::EBADF);
        };
        self.cgroups
            .lock()
            .unwrap()
            .attach_device_filter(node, policy.clone())
            .map_or_else(err, |()| 0)
    }
}
