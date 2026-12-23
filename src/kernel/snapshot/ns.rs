//! Namespaces and cgroups in a snapshot (area namespaces, docs/snapshot.md
//! § 6): each task's namespace ids; the PID namespaces' numbering, the user
//! namespaces' maps and owners, the time namespaces' offsets, every UTS
//! namespace's names; every mount namespace's mount table (mounts the guest
//! made, bind mounts, flags, propagation, `pivot_root`); the cgroup
//! hierarchy (its cgroups' settings and counters, which task is where, the
//! cgroup namespaces' roots). One record, [`img::NsImage`], in a critical
//! chunk an older nixvm refuses rather than restore without them; a machine
//! with none of it writes no chunk and stays readable by older ones.
//!
//! Sockets and System V objects record the network or IPC namespace they
//! are in themselves (areas network, ipc).

use std::collections::BTreeMap;

use super::{Kernel, Process, SnapshotError, corrupt};
use crate::fs::mount::{MountRecord, MountTables};
use crate::snapshot::image as img;

/// Both an open namespace descriptor and an nsfs mount pin the original
/// namespace. Reopening the old proc path could select a different task.
pub(super) fn pinned(
    name: &str,
    id: u64,
    last: u32,
) -> Result<super::super::ns::NamespaceFile, SnapshotError> {
    use super::super::ns::{NamespaceFile, NsKind};
    let kind = NsKind::from_file_name(name).ok_or_else(|| corrupt("unknown namespace kind"))?;
    if id > u64::from(last) {
        return Err(corrupt("namespace ID outside the saved range"));
    }
    Ok(NamespaceFile(kind, id as u32))
}

/// A task's namespaces as [`img::NsImage::tasks`] lists them.
fn ns_ids(n: &super::super::ns::NsProxy) -> Vec<u32> {
    vec![
        n.cgroup,
        n.ipc,
        n.mnt,
        n.net,
        n.pid,
        n.pid_for_children,
        n.time,
        n.time_for_children,
        n.user,
        n.uts,
    ]
}

/// [`ns_ids`] read back (missing ones are the initial namespace's).
fn ns_proxy(v: &[u32]) -> super::super::ns::NsProxy {
    let g = |i: usize| v.get(i).copied().unwrap_or(0);
    super::super::ns::NsProxy {
        cgroup: g(0),
        ipc: g(1),
        mnt: g(2),
        net: g(3),
        pid: g(4),
        pid_for_children: g(5),
        time: g(6),
        time_for_children: g(7),
        user: g(8),
        uts: g(9),
    }
}

/// The mount tables' records as a snapshot writes them: `fs_index` maps
/// [`MountTables::filesystems`]' indexes to the snapshot's filesystems'.
pub(super) fn mount_images(t: &MountTables) -> Vec<img::NsMountImage> {
    t.mounts
        .iter()
        .map(|m| img::NsMountImage {
            ns: m.ns,
            point: m.point.clone(),
            fs: m.fs as u32,
            subdir: m.subdir.clone(),
            guest: m.guest,
            read_only: m.read_only,
            locked: m.locked,
            lock_read_only: m.lock_read_only,
            lock_from_master: m.lock_from_master,
            pivot_side: m.pivot_side,
            peer: m.peer,
            master: m.master,
            unbindable: m.unbindable,
        })
        .collect()
}

/// [`mount_images`] read back.
pub(super) fn mount_records(m: &[img::NsMountImage]) -> Vec<MountRecord> {
    m.iter()
        .map(|m| MountRecord {
            ns: m.ns,
            point: m.point.clone(),
            fs: m.fs as usize,
            subdir: m.subdir.clone(),
            guest: m.guest,
            read_only: m.read_only,
            locked: m.locked,
            // Older snapshots used a single lock for both restrictions.
            lock_read_only: m.lock_read_only || (m.locked && m.read_only),
            lock_from_master: m.lock_from_master || (m.locked && m.master != 0),
            pivot_side: m.pivot_side,
            peer: m.peer,
            master: m.master,
            unbindable: m.unbindable,
        })
        .collect()
}

/// The machine record and the namespace record must agree on exactly
/// which cgroups carry device restrictions.
pub(super) fn device_cgroups(ns: Option<&img::NsImage>) -> impl Iterator<Item = u32> {
    ns.and_then(|ns| ns.cgroups.as_ref())
        .into_iter()
        .flat_map(|tree| &tree.nodes)
        .filter(|n| n.devices.is_some())
        .map(|n| n.id)
}

impl Kernel {
    /// The namespaces and cgroups of the machine (stopped, `sh` locked),
    /// `None` if it has nothing beyond the initial namespaces, one plain
    /// mount table and an untouched cgroup hierarchy.
    pub(super) fn capture_ns(
        &self,
        sh: &super::super::Shared,
        live: &[&Process],
        tables: &MountTables,
    ) -> Option<img::NsImage> {
        let pids = self.pids.lock().unwrap();
        let users = self.users.lock().unwrap();
        let times = self.time_offsets.lock().unwrap();
        let cgroups = self.cgroups.lock().unwrap();
        let default = super::super::ns::NsProxy::default();
        let any = sh.next_ns_id != 0
            || pids.count() != 0
            || users.count() != 0
            || !times.is_empty()
            || !cgroups.is_pristine()
            || !tables.plain
            || sh.uts_namespaces.keys().any(|&k| k != 0)
            || live.iter().any(|p| p.info.ns != default);
        if !any {
            return None;
        }
        let (user_ns, owners) = users.snapshot_image();
        Some(img::NsImage {
            // An older restore must refuse to run a restricted task if
            // it would skip the policy field on its cgroup or an ancestor.
            compat: if cgroups.has_device_filters() { 2 } else { 1 },
            next_ns_id: sh.next_ns_id,
            tasks: live
                .iter()
                .filter(|p| p.info.ns != default)
                .map(|p| (p.info.pid, ns_ids(&p.info.ns)))
                .collect(),
            uts: sh
                .uts_namespaces
                .iter()
                .filter(|&(&k, _)| k != 0)
                .map(|(&k, u)| (k, (u.hostname.clone(), u.domainname.clone())))
                .collect(),
            pid_ns: pids.snapshot_image(),
            user_ns,
            owners,
            time_ns: times
                .iter()
                .map(|(&id, t)| img::TimeNsImage {
                    id,
                    monotonic: t.offsets.monotonic,
                    boottime: t.offsets.boottime,
                    entered: t.entered,
                })
                .collect(),
            mounts: if tables.plain {
                Vec::new()
            } else {
                mount_images(tables)
            },
            mount_counters: tables.counters.to_vec(),
            cgroups: (!cgroups.is_pristine()).then(|| cgroups.snapshot_image()),
        })
    }

    /// Put the namespaces and cgroups a snapshot holds into this restored
    /// machine (its tasks loaded): what each task is in, the tables, and
    /// each task's cgroup settings (frozen, weight, `cpu.max`, memory
    /// cgroup), the memory cgroups made in the frame allocator.
    pub(super) fn load_ns(&mut self, ns: Option<&img::NsImage>) -> Result<(), SnapshotError> {
        let Some(ns) = ns else {
            return Ok(());
        };
        // Counters at the end of their range overflow at the next namespace
        // or task: no machine counts that far.
        if ns.next_ns_id > u32::MAX / 2 {
            return Err(corrupt("a namespace counter that has run out"));
        }
        if ns
            .pid_ns
            .iter()
            .any(|n| !(1..=i32::MAX / 2).contains(&n.next))
        {
            return Err(corrupt(
                "a PID namespace whose next task id is out of range",
            ));
        }
        // A namespace's ancestors end at the initial one, as deep as a
        // machine nests them (`MAX_DEPTH` of pidns.rs and userns.rs): one
        // that is its own ancestor would be walked for ever.
        let nests = |parents: std::collections::BTreeMap<u32, u32>| {
            parents.keys().all(|&id| {
                let mut at = id;
                for _ in 0..32 {
                    match parents.get(&at) {
                        Some(&parent) => at = parent,
                        None => return true,
                    }
                }
                false
            })
        };
        if !nests(ns.pid_ns.iter().map(|n| (n.id, n.parent)).collect())
            || !nests(ns.user_ns.iter().map(|n| (n.id, n.parent)).collect())
        {
            return Err(corrupt("a namespace that is its own ancestor"));
        }
        if let Some(cg) = &ns.cgroups {
            self.cgroups
                .lock()
                .unwrap()
                .load_image(cg)
                .map_err(corrupt)?;
        }
        self.pids.lock().unwrap().load_image(&ns.pid_ns);
        self.users
            .lock()
            .unwrap()
            .load_image(&ns.user_ns, &ns.owners);
        {
            let mut times = self.time_offsets.lock().unwrap();
            for t in &ns.time_ns {
                times.insert(
                    t.id,
                    super::super::userns::TimeNs {
                        offsets: super::super::userns::TimeOffsets {
                            monotonic: t.monotonic,
                            boottime: t.boottime,
                        },
                        entered: t.entered,
                    },
                );
            }
        }
        let by_pid: BTreeMap<i32, &Vec<u32>> = ns.tasks.iter().map(|(p, v)| (*p, v)).collect();
        let sh = self.shared.get_mut().unwrap();
        // The vDSO can't apply a time namespace's offsets: once one has
        // any, clock reads go through the kernel (as `timens_offsets` set
        // it up; the vvar page is the machine's).
        if ns
            .time_ns
            .iter()
            .any(|t| t.monotonic != 0 || t.boottime != 0)
            && let Some(space) = sh.spaces.first()
        {
            space.lock().unwrap().disable_vdso_clocks();
        }
        sh.next_ns_id = ns.next_ns_id;
        for (id, (hostname, domainname)) in &ns.uts {
            sh.uts_namespaces.insert(
                *id,
                super::super::ns::UtsNs {
                    hostname: hostname.clone(),
                    domainname: domainname.clone(),
                },
            );
        }
        for p in sh.procs.iter_mut().flatten() {
            if let Some(v) = by_pid.get(&p.info.pid) {
                p.info.ns = ns_proxy(v);
            }
        }
        // Each task's cgroup settings, the memory cgroups made first.
        if ns.cgroups.is_some() {
            let mut tree = self.cgroups.lock().unwrap();
            if let Some(space) = sh.spaces.first() {
                space
                    .lock()
                    .unwrap()
                    .with_allocator(|fa| tree.sync_memcgs(fa));
            }
            let now = super::poll::now_ns();
            for p in sh.procs.iter_mut().flatten() {
                let st = tree.sched_state(tree.node_of(p.info.pid), now);
                p.info.frozen = st.frozen;
                p.info.cg_scale = st.scale;
                p.info.throttled_until = st.throttled_until;
                p.info.memcg = st.memcg;
            }
        }
        Ok(())
    }
}
