//! Snapshot areas core, debug and security: what tasks hold beyond the
//! round-1 task image — capabilities (`TaskImage::caps`), `prctl` settings,
//! mempolicy and ioprio, POSIX timers (wall, monotonic and CPU clocks),
//! `ITIMER_VIRTUAL`/`ITIMER_PROF`, a sleep on a CPU clock, `restart_syscall`'s
//! block, seccomp (strict, and filters saved verbatim, shared by identity),
//! ptrace (the tracer, its options, the stop a tracee is in and how far the
//! system call it stopped in got) and x86 debug registers. Also: affinity
//! masks narrowed to the CPUs a restore has online.
//!
//! All of it but the capabilities goes in one critical chunk
//! ([`img::TaskStateImage`]), written only when some task has any of it: an
//! older nixvm refuses such a snapshot rather than restore it without (a
//! seccomp filter, a timer, a tracee's stop). Capabilities live in the task
//! image (key 39, empty in older snapshots: all of them); any task with fewer
//! than all writes the chunk too, for the same reason.
//!
//! Wall-clock and monotonic deadlines are saved as the time left and re-armed
//! from the restore (stopped time doesn't count, § 3.4); CPU-clock ones as
//! their expiry on that clock, whose CPU time is saved too.

use std::sync::Arc;

use super::super::{Kernel, Process, RLimits, RunState, seccomp, signal, sys_misc};
use super::{SnapshotError, corrupt, img};

/// The index of limit set `r` in a snapshot's table of them (by identity),
/// adding it if it isn't there yet.
pub(super) fn rlimit_index(table: &mut Vec<(RLimits, img::RLimitsImage)>, r: &RLimits) -> usize {
    if let Some(n) = table.iter().position(|(t, _)| Arc::ptr_eq(&t.0, &r.0)) {
        return n;
    }
    let limits = (0..sys_misc::RLIM_NLIMITS as u64)
        .map(|n| r.get(n))
        .collect();
    table.push((
        r.clone(),
        img::RLimitsImage {
            limits,
            cpu_ns: r.cpu_ns() as u64,
        },
    ));
    table.len() - 1
}

/// The online-CPU mask of `n` CPUs (as `sched_getaffinity` has them).
fn online_mask(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

impl Kernel {
    /// What the machine has used against the embedder's time limits: CPU
    /// time, and wall time since it started (if a limit started the clock).
    pub(super) fn time_used(&self) -> (u64, Option<u64>) {
        let cpu = self.total_cpu_ns.load(std::sync::atomic::Ordering::Relaxed);
        let wall = self.started_at.lock().unwrap().map(|s| {
            crate::clock::now_monotonic()
                .saturating_sub(s)
                .as_nanos()
                .try_into()
                .unwrap_or(u64::MAX)
        });
        (cpu, wall)
    }

    /// The task state of `live` (the machine is stopped), at wall time
    /// `now`; `rlimits` is the snapshot's table of limit sets, which a CPU
    /// timer's clock may add to. `None` when no task has any.
    pub(super) fn task_state_image(
        &self,
        live: &[&Process],
        now: u128,
        rlimits: &mut Vec<(RLimits, img::RLimitsImage)>,
        mut futexes: std::collections::BTreeMap<i32, img::FutexStateImage>,
        listeners: super::seccomp::Listeners,
    ) -> Result<Option<img::TaskStateImage>, SnapshotError> {
        let mut filters: Vec<Arc<seccomp::Filter>> = Vec::new();
        let mut tasks = Vec::new();
        let mut caps_dropped = false;
        for p in live {
            let i = &p.info;
            caps_dropped |= i.caps != super::super::caps::CapSets::full();
            let mut x = img::TaskExtraImage {
                pid: i.pid,
                prctl: (!i.pr.is_default()).then(|| i.pr.image()),
                mempolicy: (u32::from(i.mempolicy.0), i.mempolicy.1),
                ioprio: u32::from(i.ioprio),
                cpu_sleep: i.cpu_sleep,
                signal_resume: i.signal_resume,
                oom_victim: i.oom_victim,
                ..img::TaskExtraImage::default()
            };
            x.ptimers = i
                .ptimers
                .iter()
                .map(|t| t.image(now, &mut |r| rlimit_index(rlimits, r) as u32))
                .collect();
            x.restart_block = i.restart_block.as_ref().map(|b| img::RestartBlockImage {
                left_ns: b.deadline.saturating_sub(now) as u64,
                call: b.call.map(|(nr, arm, args)| {
                    let mut v = vec![nr, u64::from(arm)];
                    v.extend_from_slice(&args);
                    v
                }),
            });
            if !i.seccomp.is_off() {
                x.seccomp = Some(
                    i.seccomp
                        .image(&mut filters, &listeners.set)
                        .map_err(SnapshotError::Busy)?,
                );
            }
            x.ptrace = i.ptrace.as_ref().map(|t| {
                let mut t = t.image();
                if self.arch == crate::abi::Arch::X86_64 {
                    normalize_xsave(&mut t.fp.0);
                }
                t
            });
            x.debugregs = i.debugregs.as_ref().map(|d| d.image());
            x.futex = futexes.remove(&i.pid);
            let plain = img::TaskExtraImage {
                pid: i.pid,
                ..img::TaskExtraImage::default()
            };
            if x != plain {
                tasks.push(x);
            }
        }
        let itimers: Vec<img::ItimersImage> = rlimits
            .iter()
            .enumerate()
            .filter_map(|(n, (r, _))| {
                r.cpu_timers()
                    .itimers_image()
                    .map(|timers| img::ItimersImage {
                        rlimits: n as u32,
                        timers,
                    })
            })
            .collect();
        let logged = self
            .seccomp_logged
            .load(std::sync::atomic::Ordering::Relaxed);
        let seccomp_logged = (logged != seccomp::DEFAULT_LOGGED).then_some(logged);
        if tasks.is_empty()
            && itimers.is_empty()
            && seccomp_logged.is_none()
            && !caps_dropped
            && listeners.images.is_empty()
        {
            return Ok(None);
        }
        // What an older nixvm would restore wrongly rather than refuse.
        let newer = !listeners.images.is_empty()
            || tasks.iter().any(|t| {
                t.futex.as_ref().is_some_and(super::futex::beyond_reissue)
                    || t.seccomp.as_ref().is_some_and(super::seccomp::waits)
            });
        let seccomp_filters = filters
            .iter()
            .map(|f| f.image(&listeners.set))
            .collect::<Result<_, _>>()
            .map_err(SnapshotError::Busy)?;
        Ok(Some(img::TaskStateImage {
            compat: if newer { img::TASK_STATE_COMPAT } else { 1 },
            tasks,
            seccomp_filters,
            itimers,
            seccomp_logged,
            seccomp_listeners: listeners.images,
        }))
    }

    /// Put a snapshot's task state into the tasks [`Kernel::load_machine`]
    /// made: capabilities, affinity narrowed to the CPUs online now, and what
    /// the task-state chunk holds, if it was there.
    #[allow(clippy::too_many_lines)]
    pub(super) fn load_task_state(
        &mut self,
        m: &img::MachineImage,
        ts: Option<&img::TaskStateImage>,
        listeners: &super::seccomp::Load,
    ) -> Result<(), SnapshotError> {
        let now = self.snapshot_wall_ns();
        let online = online_mask(self.resources.cpus());
        if let Some(l) = ts.and_then(|t| t.seccomp_logged) {
            self.seccomp_logged
                .store(l, std::sync::atomic::Ordering::Relaxed);
        }
        // Time used against the embedder's limits counts as used.
        let (cpu_used, wall_used) = m.time_used;
        self.total_cpu_ns
            .store(cpu_used, std::sync::atomic::Ordering::Relaxed);
        if let Some(w) = wall_used {
            let now = crate::clock::now_monotonic();
            *self.started_at.get_mut().unwrap() =
                Some(now.saturating_sub(std::time::Duration::from_nanos(w)));
        }
        let sh = self.shared.get_mut().unwrap();
        // The limit sets, by index: the one a task of it has now, or (a CPU
        // clock's process that is gone) one made afresh.
        let limits: Vec<RLimits> = m
            .rlimits
            .iter()
            .enumerate()
            .map(|(n, r)| {
                m.tasks
                    .iter()
                    .filter(|t| t.rlimits as usize == n)
                    .find_map(|t| sh.procs.iter().flatten().find(|p| p.info.pid == t.pid))
                    .map_or_else(
                        || {
                            let mut l = sys_misc::default_rlimits();
                            for (d, &s) in l.iter_mut().zip(&r.limits) {
                                *d = s;
                            }
                            let set = RLimits::with_limits(l);
                            set.0
                                .cpu_ns
                                .store(r.cpu_ns, std::sync::atomic::Ordering::Relaxed);
                            set
                        },
                        |p| p.info.rlimits.clone(),
                    )
            })
            .collect();
        for t in &m.tasks {
            let Some(p) = sh.procs.iter_mut().flatten().find(|p| p.info.pid == t.pid) else {
                continue;
            };
            let i = &mut p.info;
            if let [
                effective,
                permitted,
                inheritable,
                bounding,
                ambient,
                securebits,
            ] = t.caps[..]
            {
                let all = super::super::caps::CapSets::full();
                i.caps = super::super::caps::CapSets {
                    effective: effective & all.effective,
                    permitted: permitted & all.permitted,
                    inheritable: inheritable & all.effective,
                    bounding: bounding & all.bounding,
                    ambient: ambient & all.effective,
                    securebits: u32::try_from(securebits)
                        .map_err(|_| corrupt("securebits out of range"))?,
                };
            }
            // A mask left with no CPU online may run anywhere again, as
            // after a resize took its CPUs offline.
            if i.affinity & online == 0 {
                i.affinity = 0;
            }
        }
        if let Some(ts) = ts {
            for it in &ts.itimers {
                limits
                    .get(it.rlimits as usize)
                    .ok_or_else(|| corrupt("itimers of no limit set"))?
                    .cpu_timers()
                    .load_itimers(&it.timers);
            }
            let filters = ts
                .seccomp_filters
                .iter()
                .map(|f| seccomp::Filter::from_image(f, listeners.listeners()))
                .collect::<Result<Vec<_>, _>>()
                .map_err(corrupt)?;
            for x in &ts.tasks {
                let p = sh
                    .procs
                    .iter_mut()
                    .flatten()
                    .find(|p| p.info.pid == x.pid)
                    .ok_or_else(|| corrupt("task state of no task"))?;
                let i = &mut p.info;
                if let Some(pr) = &x.prctl {
                    i.pr = super::super::prctl::PrctlState::from_image(pr);
                }
                i.mempolicy = (
                    u16::try_from(x.mempolicy.0).map_err(|_| corrupt("a mempolicy mode"))?,
                    x.mempolicy.1,
                );
                i.ioprio = u16::try_from(x.ioprio).map_err(|_| corrupt("an ioprio"))?;
                i.ptimers = x
                    .ptimers
                    .iter()
                    .map(|t| super::super::ptimer::PosixTimer::from_image(t, now, i.pid, &limits))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(corrupt)?;
                i.cpu_sleep = x.cpu_sleep;
                i.restart_block = match &x.restart_block {
                    None => None,
                    Some(b) => Some(signal::RestartBlock {
                        deadline: now + u128::from(b.left_ns),
                        call: match b.call.as_deref() {
                            None => None,
                            Some(&[nr, arm, a0, a1, a2, a3, a4, a5]) => {
                                Some((nr, arm != 0, [a0, a1, a2, a3, a4, a5]))
                            }
                            Some(_) => return Err(corrupt("a restart block of the wrong shape")),
                        },
                    }),
                };
                i.signal_resume = x.signal_resume;
                i.oom_victim = x.oom_victim;
                if let Some(f) = &x.futex {
                    super::futex::restore(&sh.spaces, i, f)?;
                }
                if let Some(s) = &x.seccomp {
                    i.seccomp =
                        seccomp::SeccompState::from_image(s, &filters, listeners.listeners())
                            .map_err(corrupt)?;
                }
                if let Some(t) = &x.ptrace {
                    i.ptrace = Some(Box::new(
                        super::super::ptrace::PtraceState::from_image(t).map_err(corrupt)?,
                    ));
                    // Taken between a `PTRACE_SINGLESTEP` and its trap: the
                    // step is armed again (`TF` alone isn't every backend's
                    // way of stepping).
                    const TF: u64 = 0x100;
                    let stepping = m.tasks.iter().any(|t| {
                        t.pid == x.pid && t.cpu.arch == "x86_64" && t.cpu.rflags & TF != 0
                    });
                    if stepping
                        && i.run != RunState::Traced
                        && let Some(v) = p.vcpu.as_mut()
                    {
                        v.set_single_step(true);
                    }
                }
                if let Some(d) = &x.debugregs {
                    let mut d = super::super::hwbp::DebugRegs::from_image(d).map_err(corrupt)?;
                    if d.armed() {
                        let vcpu = p.vcpu.as_mut().expect("restored with a vcpu");
                        if !vcpu.set_debug_regs(&d.hw()) {
                            return Err(SnapshotError::Incompatible(
                                "a task has debug registers set, which this backend lacks".into(),
                            ));
                        }
                        d.dirty = false;
                    }
                    p.info.debugregs = Some(Box::new(d));
                }
            }
        }
        // PR_SET_CHILD_SUBREAPER is shared even if no thread had any
        // non-default prctl state at capture time.
        let mut reapers = std::collections::BTreeMap::new();
        for p in sh.procs.iter_mut().flatten() {
            let flag = &mut p.info.pr.child_subreaper;
            *flag = Arc::clone(
                reapers
                    .entry(p.info.tgid)
                    .or_insert_with(|| Arc::clone(flag)),
            );
        }
        // A task in a ptrace stop has its tracer and the stop.
        for p in sh.procs.iter().flatten() {
            if p.info.run == RunState::Traced && p.info.ptrace.is_none() {
                return Err(corrupt("a traced task of no tracer"));
            }
        }
        Ok(())
    }
}

/// An x86 `XSAVE` image cut to the components every backend has (x87, SSE,
/// AVX), in the standard form, as the task image keeps its registers.
fn normalize_xsave(x: &mut [u8]) {
    if x.len() >= 528 {
        let bv = u64::from_le_bytes(x[512..520].try_into().unwrap()) & 7;
        x[512..520].copy_from_slice(&bv.to_le_bytes());
        x[520..528].fill(0);
    }
}
