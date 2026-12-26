//! Tasks and threads through their ports: what a debugger, a profiler or
//! `ps` asks of a task that may not be its own.
//!
//! A task's *control* port ([`Kobj::Task`]: `mach_task_self`, `task_for_pid`,
//! or one its owner sent in a message) lets its holder list, suspend and
//! resume its threads, read and write its memory and its threads'
//! registers; a *read* port ([`Kobj::TaskRead`], `task_read_for_pid`) only
//! lets it look; a *name* port ([`Kobj::TaskName`], `task_name_for_pid`)
//! only tells the basics. Thread ports come the same way, from
//! `task_threads`.
//!
//! Who may: holding a port is not enough here. Every use of another task's
//! port is checked as the kernel checks `ptrace` and `process_vm_readv`
//! ([`Kernel::may_ptrace`]: the same user with no more privilege, in a
//! user namespace the caller has a say in), the target has to be a Darwin
//! task, and one the caller's PID namespace shows. There is nothing outside
//! the VM to name: a PID is one of the VM's processes or nothing.
//!
//! How: a thread that isn't running has its registers in the process
//! table, read and written there through the [`Vcpu`] trait. One that is on
//! a CPU now (SMP) has to come off it first: the `mach_msg` that carries the
//! request waits for that before it sends ([`Kernel::darwin_mig_must_wait`]).
//! A suspended thread is held as a frozen cgroup's is (`ProcInfo::held`):
//! the schedulers pass it over until it is resumed, and `SIGKILL` still
//! reaches it. Setting the state of a thread waiting in a call, or aborting
//! it, takes it out of the call: it goes on from the registers it was
//! given, or returns interrupted.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

use super::ipc::{Desc, Kmsg, Kobj, Port, Right, disp};
use super::mig::{Reply, arg, arg64};
use super::thread_state::{self, Where};
use super::{Kernel, ServiceCtx};
use crate::abi::arch::Sysno;
use crate::kernel::{ProcInfo, RunState};
use crate::vcpu::{GuestMemory, Vcpu};

/// `kern_return_t`s.
pub(super) const KERN_INVALID_ADDRESS: i32 = 1;
pub(super) const KERN_PROTECTION_FAILURE: i32 = 2;
pub(super) const KERN_NO_SPACE: i32 = 3;
pub(super) const KERN_INVALID_ARGUMENT: i32 = 4;
pub(super) const KERN_FAILURE: i32 = 5;
pub(super) const KERN_ABORTED: i32 = 14;
pub(super) const KERN_NOT_SUPPORTED: i32 = 46;

/// What a task or thread port lets its holder do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Access {
    Name,
    Read,
    Control,
}

impl Kobj {
    /// The task (its kernel process ID) a task port is of, and what the
    /// port allows.
    pub(super) fn task(&self) -> Option<(i32, Access)> {
        match *self {
            Self::Task(p) => Some((p, Access::Control)),
            Self::TaskRead(p) => Some((p, Access::Read)),
            Self::TaskName(p) => Some((p, Access::Name)),
            _ => None,
        }
    }

    /// The thread (its kernel thread ID) a thread port is of.
    pub(super) fn thread(&self) -> Option<(i32, Access)> {
        match *self {
            Self::Thread(t) => Some((t, Access::Control)),
            Self::ThreadRead(t) => Some((t, Access::Read)),
            _ => None,
        }
    }
}

/// `TH_STATE_RUNNING`, `_STOPPED`, `_WAITING`.
const TH_STATE_RUNNING: u32 = 1;
const TH_STATE_STOPPED: u32 = 2;
const TH_STATE_WAITING: u32 = 3;

/// What is told of one thread.
#[derive(Debug, Clone)]
pub(super) struct ThreadFacts {
    pub(super) tid: i32,
    pub(super) cpu_ns: u128,
    /// `TH_STATE_*`.
    pub(super) state: u32,
    pub(super) suspended: u32,
    /// Its `pthread_t`'s TSD (what libpthread calls the thread's handle);
    /// 0 for one on a CPU now.
    pub(super) handle: u64,
    /// The name it gave itself, if it did.
    pub(super) name: String,
}

impl ThreadFacts {
    fn of(t: &ProcInfo, vcpu: Option<&dyn Vcpu>, arch: crate::abi::Arch, process: &str) -> Self {
        let suspended = t.darwin.as_ref().map_or(0, |d| d.suspend_count());
        Self {
            tid: t.pid,
            cpu_ns: t.cpu_ns,
            state: if suspended > 0 {
                TH_STATE_STOPPED
            } else if t.asleep() {
                TH_STATE_WAITING
            } else {
                TH_STATE_RUNNING
            },
            suspended,
            handle: vcpu.map_or(0, |v| match arch {
                crate::abi::Arch::Aarch64 => v.tls_ro(),
                crate::abi::Arch::X86_64 => v.gs_base(),
            }),
            name: if t.is_thread && t.comm != process {
                t.comm.clone()
            } else {
                String::new()
            },
        }
    }

    /// `struct thread_extended_info`, which is also `struct
    /// proc_threadinfo`: user and system time (nanoseconds), CPU usage,
    /// policy, run state, flags, sleep time, three priorities, the name.
    pub(super) fn extended(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(112);
        o.extend_from_slice(&(self.cpu_ns.min(u128::from(u64::MAX)) as u64).to_le_bytes());
        o.extend_from_slice(&0u64.to_le_bytes());
        // POLICY_TIMESHARE; BASEPRI_DEFAULT twice, MAXPRI_USER.
        for v in [0, 1, self.state, 0, 0, 31, 31, 63] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        let mut name = [0u8; 64];
        let n = self.name.len().min(63);
        name[..n].copy_from_slice(&self.name.as_bytes()[..n]);
        o.extend_from_slice(&name);
        o
    }
}

/// A `time_value_t` (seconds, microseconds) of `ns`.
fn time_value(ns: u128) -> [u32; 2] {
    [
        (ns / 1_000_000_000).min(u128::from(u32::MAX)) as u32,
        (ns % 1_000_000_000 / 1000) as u32,
    ]
}

fn split(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}

/// One suspension less, unless there is none to take back.
fn one_less(count: &std::sync::atomic::AtomicU32) -> bool {
    let mut n = count.load(Ordering::Acquire);
    while n > 0 {
        match count.compare_exchange_weak(n, n - 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(now) => n = now,
        }
    }
    false
}

/// One suspension of a task: taken back by `task_resume` or
/// `task_resume2`, or when the port that stands for it is gone (its holder
/// died without resuming: the task isn't left held for good).
#[derive(Debug)]
pub(super) struct Suspension {
    hold: Arc<std::sync::atomic::AtomicU32>,
    live: std::sync::atomic::AtomicBool,
}

impl Suspension {
    /// Hold the task whose count `hold` is.
    fn new(hold: &Arc<std::sync::atomic::AtomicU32>) -> Arc<Self> {
        hold.fetch_add(1, Ordering::AcqRel);
        Arc::new(Self {
            hold: Arc::clone(hold),
            live: true.into(),
        })
    }

    /// Take the suspension back; whether it was still on.
    pub(super) fn release(&self) -> bool {
        self.live.swap(false, Ordering::AcqRel) && one_less(&self.hold)
    }

    fn is_of(&self, hold: &Arc<std::sync::atomic::AtomicU32>) -> bool {
        Arc::ptr_eq(&self.hold, hold) && self.live.load(Ordering::Acquire)
    }
}

impl Drop for Suspension {
    fn drop(&mut self) {
        self.release();
    }
}

/// What is told of a task: taken with the process table held, used after.
struct TaskFacts {
    tgid: i32,
    space: Arc<Mutex<GuestMemory>>,
    mine: bool,
    creds: [u32; 4],
    /// CPU time of all its threads, the ended ones too; and of the live.
    cpu_ns: u128,
    live_cpu_ns: u128,
    suspended: u32,
    /// Where its dynamic linker said its image infos are.
    dyld: Option<(u64, u64)>,
    threads: Vec<(ThreadFacts, Option<Arc<Port>>)>,
    /// What its threads share.
    state: Arc<Mutex<super::ProcState>>,
    /// Its port names.
    ports: Arc<Mutex<super::ipc::Space>>,
}

impl Kernel {
    /// Whether the caller may look into and change the task `t` is a
    /// thread of: its own always; another's by the rule for `ptrace` and
    /// `process_vm_readv`, if it is a Darwin task its PID namespace shows.
    pub(super) fn darwin_may_reach(&self, cx: &ServiceCtx, t: &ProcInfo) -> bool {
        t.tgid == cx.cur.tgid
            || (t.darwin.is_some()
                && !matches!(t.run, RunState::Zombie(_))
                && self.visible_pid(cx, t.tgid) != 0
                && self.may_ptrace(cx, t))
    }

    /// Whether the caller may know of task `t` (`task_name_for_pid`): the
    /// above, or the same user's in its own user namespace.
    fn darwin_may_name(&self, cx: &ServiceCtx, t: &ProcInfo) -> bool {
        self.darwin_may_reach(cx, t)
            || (t.darwin.is_some()
                && !matches!(t.run, RunState::Zombie(_))
                && self.visible_pid(cx, t.tgid) != 0
                && cx.cur.ns.user == t.ns.user
                && cx.cur.creds.euid == t.creds.euid)
    }

    /// `task_for_pid`, `task_read_for_pid`, `task_inspect_for_pid` and
    /// `task_name_for_pid`: a port of process `pid` (Darwin's number) at
    /// `access`, if the caller may have it. XNU answers `KERN_FAILURE` for
    /// every refusal, as here.
    pub(super) fn darwin_task_port(
        &self,
        cx: &ServiceCtx,
        pid: u64,
        access: Access,
    ) -> Result<Right, i32> {
        let tgid = crate::darwin::abi::pid_to_linux(pid & 0xffff_ffff)
            .map(|p| p as i32)
            .filter(|&p| p > 0)
            .ok_or(KERN_FAILURE)?;
        self.darwin_task_port_of(cx, tgid, access)
    }

    /// A port of the process whose kernel ID is `tgid` at `access`, if the
    /// caller may have it (`KERN_FAILURE` if not).
    pub(super) fn darwin_task_port_of(
        &self,
        cx: &ServiceCtx,
        tgid: i32,
        access: Access,
    ) -> Result<Right, i32> {
        let sh = self.shared.lock().unwrap();
        let leader = if tgid == cx.cur.tgid {
            &cx.cur
        } else {
            sh.procs
                .iter()
                .flatten()
                .map(|p| &p.info)
                .find(|i| i.tgid == tgid && !i.is_thread)
                .ok_or(KERN_FAILURE)?
        };
        let allowed = match access {
            Access::Name => self.darwin_may_name(cx, leader),
            _ => self.darwin_may_reach(cx, leader),
        };
        let d = leader
            .darwin
            .as_ref()
            .filter(|_| allowed)
            .ok_or(KERN_FAILURE)?;
        Ok(match access {
            Access::Control => d.kport.send_right(),
            Access::Read => Port::new(Some(Kobj::TaskRead(tgid))).send_right(),
            Access::Name => Port::new(Some(Kobj::TaskName(tgid))).send_right(),
        })
    }

    /// Whether a request `id` to kernel port `port` has to wait: it needs
    /// another thread's registers, or another task's memory, and a CPU has
    /// them now. (The caller makes its `mach_msg` again when it may.)
    pub(super) fn darwin_mig_must_wait(&self, cx: &ServiceCtx, port: &Port, id: i32) -> bool {
        let Some(kobj) = port.kobj.as_ref() else {
            return false;
        };
        let sh = self.shared.lock().unwrap();
        // (An exception's answer may carry the thread's new state.)
        let answered = match kobj {
            Kobj::ExcReply(token) => Some(token.thread()),
            _ => None,
        };
        if let Some(tid) = answered.or_else(|| kobj.thread().map(|(tid, _)| tid)) {
            return tid != cx.cur.pid
                && (answered.is_some() || matches!(id, 3603 | 3604 | 3607 | 3608 | 3612))
                && sh
                    .procs
                    .iter()
                    .flatten()
                    .find(|p| p.info.pid == tid)
                    .is_some_and(|p| p.info.in_flight || p.vcpu.is_none());
        }
        if let Some((tgid, _)) = kobj.task() {
            if tgid == cx.cur.tgid || !matches!(id, 3402 | 3405 | 4800..=4899) {
                return false;
            }
            let mm = sh
                .procs
                .iter()
                .flatten()
                .find(|p| p.info.tgid == tgid)
                .map(|p| p.info.mm);
            return mm
                .filter(|&mm| mm != cx.cur.mm)
                .and_then(|mm| sh.spaces.get(mm))
                .is_some_and(|s| s.try_lock().is_err());
        }
        false
    }

    /// What is told of task `tgid`, if the caller may reach it.
    fn darwin_task_facts(&self, cx: &ServiceCtx, tgid: i32, vcpu: &dyn Vcpu) -> Option<TaskFacts> {
        let sh = self.shared.lock().unwrap();
        let mine = tgid == cx.cur.tgid;
        // (SMP leaves a stand-in for the caller in the table.)
        let all = || {
            sh.procs
                .iter()
                .flatten()
                .filter(|p| p.info.pid != cx.cur.pid)
                .map(|p| (&p.info, p.vcpu.as_deref().filter(|_| !p.info.in_flight)))
                .chain([(&cx.cur, Some(vcpu))])
                .filter(|(i, _)| i.tgid == tgid)
        };
        let (leader, _) = all().find(|(i, _)| !i.is_thread).or_else(|| all().next())?;
        if !self.darwin_may_name(cx, leader) {
            return None;
        }
        let d = leader.darwin.as_ref()?;
        let c = &leader.creds;
        let live = |i: &ProcInfo| !matches!(i.run, RunState::Zombie(_));
        let mut threads: Vec<_> = all()
            .filter(|(i, _)| live(i))
            .map(|(i, v)| {
                (
                    ThreadFacts::of(i, v, self.arch, &leader.comm),
                    i.darwin.as_ref().map(|d| Arc::clone(&d.thread_kport)),
                )
            })
            .collect();
        threads.sort_by_key(|(t, _)| t.tid);
        Some(TaskFacts {
            tgid,
            space: Arc::clone(sh.spaces.get(leader.mm)?),
            mine: mine || leader.mm == cx.cur.mm,
            creds: [c.euid, c.egid, c.ruid, c.rgid],
            cpu_ns: all().map(|(i, _)| i.cpu_ns).sum(),
            live_cpu_ns: all().filter(|(i, _)| live(i)).map(|(i, _)| i.cpu_ns).sum(),
            suspended: d.hold.load(Ordering::Relaxed),
            dyld: d.dyld_info(),
            threads,
            state: Arc::clone(&d.state),
            ports: Arc::clone(&d.space),
        })
    }

    /// The threads of process `tgid` for `proc_info`'s thread flavours, if
    /// the caller may look.
    pub(super) fn darwin_thread_facts(
        &self,
        cx: &ServiceCtx,
        tgid: i32,
        vcpu: &dyn Vcpu,
    ) -> Option<Vec<ThreadFacts>> {
        let f = self.darwin_task_facts(cx, tgid, vcpu)?;
        Some(f.threads.into_iter().map(|(t, _)| t).collect())
    }

    /// Run `f` on the memory of the task `facts` tell of: the caller's own
    /// (`mem`), or another's — whose lock sorts before what is held here, so
    /// it is only tried, a few times (it is held a moment at a time).
    fn darwin_task_mem<R>(
        facts: &TaskFacts,
        mem: &mut GuestMemory,
        f: impl FnOnce(&mut GuestMemory) -> R,
    ) -> Result<R, i32> {
        if facts.mine {
            return Ok(f(mem));
        }
        for _ in 0..4096 {
            if let Ok(mut other) = facts.space.try_lock() {
                return Ok(f(&mut other));
            }
            std::thread::yield_now();
        }
        Err(KERN_ABORTED)
    }

    /// A `task`, `mach_vm` or thread-listing routine sent to a port of task
    /// `tgid` — the caller's own or another — that is served the same way
    /// for both: `None` if `req` isn't one of them.
    pub(super) fn darwin_task_routine(
        &self,
        cx: &mut ServiceCtx,
        tgid: i32,
        access: Access,
        req: &mut Kmsg,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<Reply> {
        let id = req.id;
        // mach_vm_remap(_new) into the caller's own task, from the task
        // whose port the request carries.
        if matches!(id, 4813 | 4821) && tgid == cx.cur.tgid && access == Access::Control {
            return Some(self.darwin_vm_remap(cx, req, vcpu, mem));
        }
        let need = match id {
            3405 | 3455 => Access::Name,
            3235 | 3402 | 3407 | 3408 | 3436 | 4804 | 4808 | 4815 | 4816 | 4818 | 4820 => {
                Access::Read
            }
            3413..=3415 | 3443 | 3450 | 3457 | 3458 | 3465 | 4802 | 4806 => Access::Control,
            _ => return None,
        };
        if access < need {
            return Some(Reply::err(id, KERN_INVALID_ARGUMENT));
        }
        let Some(facts) = self.darwin_task_facts(cx, tgid, vcpu) else {
            return Some(Reply::err(id, KERN_FAILURE));
        };
        // Past its name, a task is only shown to who may reach into it.
        let reach = self.darwin_reaches(cx, &facts);
        // Reaching into another task is what `process_vm_readv`,
        // `process_vm_writev` and `ptrace` do on Linux: the embedder's
        // policy on those has its say (its name and basics aside).
        if !facts.mine && reach {
            let calls: &[Sysno] = match id {
                3405 | 3455 | 3443 | 3450 | 3457 | 3458 => &[],
                4804 | 4808 | 4815 | 4816 | 4818 | 4820 => &[Sysno::ProcessVmReadv],
                4802 | 4806 => &[Sysno::ProcessVmWritev],
                _ => &[Sysno::Ptrace],
            };
            if self.darwin_policy(cx, calls, mem).is_err() {
                return Some(Reply::err(id, KERN_FAILURE));
            }
        }
        Some(match id {
            3405 => {
                // task_info(flavor, count)
                let flavor = arg(req, 0);
                let basic = matches!(flavor, 4 | 5 | 18 | 20);
                if !basic && (access < Access::Read || !reach) {
                    return Some(Reply::err(id, KERN_INVALID_ARGUMENT));
                }
                match self.darwin_task_info(&facts, flavor, arg(req, 1), mem) {
                    Ok(words) => Reply::ok(id).ints(&words, arg(req, 1)),
                    Err(k) => Reply::err(id, k),
                }
            }
            // mach_task_is_self.
            3455 => Reply::ok(id).u32(u32::from(tgid == cx.cur.tgid)),
            _ if !reach => Reply::err(id, KERN_FAILURE),
            // task_map_corpse_info(_64): no task here is a corpse; and
            // task_identity_token_get_task_port, of what is no token.
            3443 | 3450 | 3458 => Reply::err(id, KERN_INVALID_ARGUMENT),
            // task_set_exception_ports, _get_, _swap_.
            3413..=3415 => self.darwin_exception_ports(cx, false, tgid, req, vcpu),
            3465 => self.darwin_exception_harden(cx, tgid, req, vcpu),
            // task_create_identity_token: a port that names the task and
            // gives nothing of it.
            3457 => {
                let token = Port::new(Some(Kobj::TaskToken(tgid)));
                Reply::ports(id, vec![Some(token.send_right())])
            }
            // mach_port_space_basic_info: an ipc_info_space_basic_t. The
            // generation bits of a name, the size of its table of names
            // (the ones in use and the first, which never is; nixvm keeps
            // no free entries), a word no longer used, the names in use.
            3235 => {
                let inuse = facts.ports.lock().unwrap().names_in_use();
                [0xff, inuse + 1, 0, inuse, 0, 0]
                    .into_iter()
                    .fold(Reply::ok(id), Reply::u32)
            }
            3402 => {
                // task_threads: a port for each, the oldest first.
                let rights: Vec<Option<Right>> = facts
                    .threads
                    .iter()
                    .map(|(t, port)| match access {
                        Access::Control => port.as_ref().map(Port::send_right),
                        _ => Some(Port::new(Some(Kobj::ThreadRead(t.tid))).send_right()),
                    })
                    .collect();
                let n = rights.len() as u32;
                Reply {
                    ports: Some(vec![Desc::OolPorts(rights, disp::PORT_SEND)]),
                    ..Reply::ok(id).u32(n)
                }
            }
            3407 | 3408 | 3436 => {
                // task_suspend, task_suspend2 and task_resume: every thread
                // of the task is held while a suspension of it is on. Each
                // is a port: `task_suspend2` hands it over, `task_suspend`
                // keeps it in the caller's space for `task_resume` to find
                // (as XNU does), so neither outlives its holder.
                let sh = self.shared.lock().unwrap();
                let hold = sh
                    .procs
                    .iter()
                    .flatten()
                    .map(|p| &p.info)
                    .chain([&cx.cur])
                    .find(|i| i.tgid == tgid)
                    .and_then(|i| i.darwin.as_ref())
                    .map(|d| Arc::clone(&d.hold));
                drop(sh);
                let (Some(hold), Some(space)) = (hold, self.darwin_space(cx)) else {
                    return Some(Reply::err(id, KERN_FAILURE));
                };
                let reply = if id == 3408 {
                    let mut sp = space.lock().unwrap();
                    let name =
                        sp.kernel_name(|k| matches!(k, Kobj::Suspension(s) if s.is_of(&hold)));
                    match name {
                        Some(name) => {
                            sp.deallocate(name);
                            Reply::ok(id)
                        }
                        None => Reply::err(id, KERN_FAILURE),
                    }
                } else {
                    let token = Port::new(Some(Kobj::Suspension(Suspension::new(&hold))));
                    if id == 3436 {
                        // (A send-once right: resuming uses it up.)
                        Reply::ports(id, vec![Some(token.make_send_once())])
                    } else {
                        space.lock().unwrap().insert(token.send_right());
                        Reply::ok(id)
                    }
                };
                self.darwin_held_changed();
                reply
            }
            4802 => {
                // mach_vm_protect(address, size, set_maximum, new_protection)
                let (addr, size, max, prot) =
                    (arg64(req, 0), arg64(req, 2), arg(req, 4), arg(req, 5));
                if max != 0 {
                    // A maximum isn't kept.
                    return Some(Reply::ok(id));
                }
                let r = Self::darwin_task_mem(&facts, mem, |m| {
                    super::vmregion::protect(m, addr, size, prot)
                });
                Reply::err(id, r.unwrap_or_else(|k| k))
            }
            4804 => {
                // mach_vm_read(address, size): the bytes, out of line.
                let (addr, size) = (arg64(req, 0), arg64(req, 2));
                // (Held of the memory limit until the reply is, charged
                // itself.)
                let quota = &self.memory_quota;
                let r = Self::darwin_task_mem(&facts, mem, |m| {
                    super::vmregion::read_charged(m, addr, size, quota)
                })
                .and_then(|r| r);
                match r {
                    Ok((data, _held)) => {
                        let n = data.len() as u32;
                        Reply {
                            ports: Some(vec![Desc::Ool(data)]),
                            ..Reply::ok(id).u32(n)
                        }
                    }
                    Err(k) => Reply::err(id, k),
                }
            }
            4808 => {
                // mach_vm_read_overwrite(address, size, data): into the
                // caller's own memory at `data`; the size read.
                let (addr, size, to) = (arg64(req, 0), arg64(req, 2), arg64(req, 4));
                let quota = &self.memory_quota;
                let r = Self::darwin_task_mem(&facts, mem, |m| {
                    super::vmregion::read_charged(m, addr, size, quota)
                })
                .and_then(|r| r);
                match r {
                    Ok((data, _held)) if mem.write(to, &data).is_ok() => Reply::ok(id).u64(size),
                    Ok(_) => Reply::err(id, KERN_INVALID_ADDRESS),
                    Err(k) => Reply::err(id, k),
                }
            }
            4806 => {
                // mach_vm_write(address, data): the out-of-line bytes.
                let addr = arg64(req, 0);
                let Some(Desc::Ool(data)) = req.descs.first() else {
                    return Some(Reply::err(id, KERN_INVALID_ARGUMENT));
                };
                let r =
                    Self::darwin_task_mem(&facts, mem, |m| super::vmregion::write(m, addr, data));
                Reply::err(id, r.unwrap_or_else(|k| k))
            }
            // mach_vm_purgable_control(address, control, state): no memory
            // is purgeable here, which is what XNU says of memory that
            // isn't.
            4818 => {
                let addr = arg64(req, 0);
                let r =
                    Self::darwin_task_mem(&facts, mem, |m| super::vmregion::protection(m, addr, 1))
                        .and_then(|r| r);
                Reply::err(id, r.err().unwrap_or(KERN_INVALID_ARGUMENT))
            }
            4820 => {
                // mach_vm_page_range_query(address, size, dispositions,
                // count): an int for each page, into the caller's own
                // memory at `dispositions`; how many.
                let (addr, size, to, max) =
                    (arg64(req, 0), arg64(req, 2), arg64(req, 4), arg64(req, 6));
                let page = crate::darwin::load::page_size(self.arch);
                let r = Self::darwin_task_mem(&facts, mem, |m| {
                    super::vmregion::page_dispositions(m, addr, size, max, page)
                })
                .and_then(|r| r);
                match r {
                    Ok(d) => {
                        let bytes: Vec<u8> = d.iter().flat_map(|v| v.to_le_bytes()).collect();
                        if mem.write(to, &bytes).is_ok() {
                            Reply::ok(id).u64(d.len() as u64)
                        } else {
                            Reply::err(id, KERN_INVALID_ADDRESS)
                        }
                    }
                    Err(k) => Reply::err(id, k),
                }
            }
            4815 | 4816 => {
                let r = Self::darwin_task_mem(&facts, mem, |m| {
                    super::vmregion::region(m, id == 4815, req, self.arch)
                });
                match r {
                    Ok(reply) => reply,
                    Err(k) => Reply::err(id, k),
                }
            }
            _ => return None,
        })
    }

    /// Whether the caller may reach into the task `facts` tell of.
    fn darwin_reaches(&self, cx: &ServiceCtx, facts: &TaskFacts) -> bool {
        facts.mine || {
            let sh = self.shared.lock().unwrap();
            sh.procs
                .iter()
                .flatten()
                .find(|p| p.info.tgid == facts.tgid)
                .is_some_and(|p| self.darwin_may_reach(cx, &p.info))
        }
    }

    /// `mach_vm_remap(target_address, size, mask, flags, src_task,
    /// src_address, copy, inheritance)` and `mach_vm_remap_new` on the
    /// caller's own task: the pages of `src_task` holding the range, mapped
    /// in the caller too — the same pages (`copy = FALSE`: a store through
    /// either mapping is read through the other, [`super::remap`]) or a
    /// copy of them in new memory of the caller's.
    ///
    /// The older call maps them as the source is protected and says so.
    /// The newer one is told the protection to give the mapping (current
    /// within maximum, else `KERN_INVALID_ARGUMENT`; no more than the source
    /// allows — for a copy its own and writing, a copy being the caller's —
    /// else `KERN_PROTECTION_FAILURE`), makes a copy read-only whatever was
    /// asked under `VM_FLAGS_RESILIENT_CODESIGN`, and always answers with
    /// the address of the data, not of its page.
    ///
    /// Whose port: the older call wants the source's control port. The
    /// newer one takes a read port for a copy, and for a mapping that can
    /// never be written (a maximum of reading), as XNU does; sharing memory
    /// to write needs the control port.
    fn darwin_vm_remap(
        &self,
        cx: &mut ServiceCtx,
        req: &Kmsg,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Reply {
        /// `VM_FLAGS_RETURN_DATA_ADDR`.
        const RETURN_DATA_ADDR: u32 = 0x10_0000;
        /// `VM_FLAGS_RESILIENT_CODESIGN`.
        const RESILIENT_CODESIGN: u32 = 0x20;
        /// What says where the mapping goes: `VM_FLAGS_ANYWHERE`,
        /// `VM_FLAGS_RANDOM_ADDR`, `VM_FLAGS_OVERWRITE`.
        const PLACING: u32 = 0x1 | 0x8 | 0x4000;
        /// `VM_FLAGS_USER_REMAP`: those, the two above and
        /// `VM_FLAGS_RESILIENT_MEDIA`.
        const USER_REMAP: u32 = PLACING | RETURN_DATA_ADDR | RESILIENT_CODESIGN | 0x40;
        let id = req.id;
        let (target, size, mask, flags, src, copy) = (
            arg64(req, 0),
            arg64(req, 2),
            arg64(req, 4),
            arg(req, 6),
            arg64(req, 7),
            arg(req, 9),
        );
        let want = (id == 4821).then(|| (arg(req, 10), arg(req, 11)));
        let inherit = arg(req, if id == 4821 { 12 } else { 10 });
        if flags & !USER_REMAP != 0 || want.is_some_and(|(cur, max)| (cur | max) & !7 != 0) {
            return Reply::err(id, KERN_INVALID_ARGUMENT);
        }
        if want.is_some_and(|(cur, max)| cur & !max != 0) {
            return Reply::err(id, KERN_INVALID_ARGUMENT);
        }
        if inherit > super::remap::VM_INHERIT_NONE {
            return Reply::err(id, KERN_INVALID_ARGUMENT);
        }
        let from = match req.descs.first() {
            Some(Desc::Port(Some(right))) => right.port.kobj.as_ref().and_then(Kobj::task),
            _ => None,
        };
        // What the port has to allow: looking, unless the pages are shared
        // into a mapping that may be written (or the call is the old one,
        // which takes a control port only).
        let looking = want.is_some_and(|(_, max)| copy != 0 || max & !1 == 0);
        let need = if looking {
            Access::Read
        } else {
            Access::Control
        };
        let Some((tgid, _)) = from.filter(|&(_, access)| access >= need) else {
            return Reply::err(id, KERN_INVALID_ARGUMENT);
        };
        // Another task's pages, read (and, shared to be written, written):
        // the embedder's policy on `process_vm_readv` (`_writev`) has its say.
        if tgid != cx.cur.tgid {
            let calls: &[Sysno] = if looking {
                &[Sysno::ProcessVmReadv]
            } else {
                &[Sysno::ProcessVmReadv, Sysno::ProcessVmWritev]
            };
            if self.darwin_policy(cx, calls, mem).is_err() {
                return Reply::err(id, KERN_FAILURE);
            }
        }
        if copy == 0 {
            return self.darwin_vm_remap_shared(cx, req, tgid, vcpu, mem);
        }
        let Some(facts) = self
            .darwin_task_facts(cx, tgid, vcpu)
            .filter(|f| self.darwin_reaches(cx, f))
        else {
            return Reply::err(id, KERN_FAILURE);
        };
        // Whole pages, as the task counts them.
        let page = crate::darwin::load::page_size(self.arch);
        let off = src % page;
        let Some(len) = size
            .checked_add(off)
            .and_then(|n| n.checked_next_multiple_of(page))
            .filter(|&n| n != 0)
        else {
            return Reply::err(id, KERN_INVALID_ARGUMENT);
        };
        let got = Self::darwin_task_mem(&facts, mem, |m| {
            let prot = super::vmregion::protection(m, src - off, len)?;
            let quota = &self.memory_quota;
            Ok((
                super::vmregion::read_charged(m, src - off, len, quota)?,
                prot,
            ))
        })
        .and_then(|r| r);
        let ((data, _held), has) = match got {
            Ok(v) => v,
            Err(k) => return Reply::err(id, k),
        };
        let (prot, max) = match want {
            Some((_, max)) if max & !(has | 3) != 0 => {
                return Reply::err(id, KERN_PROTECTION_FAILURE);
            }
            _ if flags & RESILIENT_CODESIGN != 0 => (1, 1),
            None => (has, 7),
            Some(asked) => asked,
        };
        let placing = u64::from(flags & PLACING);
        let at = match self.darwin_vm_map_now(cx, target, len, mask, placing, 3, vcpu, mem) {
            Ok(at) => at,
            Err(k) => return Reply::err(id, k as i32),
        };
        if mem.write(at, &data).is_err() {
            return Reply::err(id, KERN_FAILURE);
        }
        if prot != 3 {
            super::vmregion::protect(mem, at, len, prot);
        }
        let told = if want.is_some() || flags & RETURN_DATA_ADDR != 0 {
            at + off
        } else {
            at
        };
        Reply::ok(id).u64(told).u32(prot).u32(max)
    }

    /// [`Self::darwin_vm_remap`] with `copy = FALSE`, its arguments checked:
    /// the pages of task `tgid` mapped in the caller as well.
    fn darwin_vm_remap_shared(
        &self,
        cx: &mut ServiceCtx,
        req: &Kmsg,
        tgid: i32,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Reply {
        use super::remap;
        use crate::vcpu::Prot;
        let id = req.id;
        let (target, size, mask, flags, src) = (
            arg64(req, 0),
            arg64(req, 2),
            arg64(req, 4),
            arg(req, 6),
            arg64(req, 7),
        );
        let want = (id == 4821).then(|| (arg(req, 10), arg(req, 11)));
        let inherit = arg(req, if id == 4821 { 12 } else { 10 });
        // `VM_FLAGS_RESILIENT_CODESIGN`: a mapping to read, whatever was
        // asked (and whichever call asked).
        let read_only = flags & 0x20 != 0;
        let Some(facts) = self
            .darwin_task_facts(cx, tgid, vcpu)
            .filter(|f| self.darwin_reaches(cx, f))
        else {
            return Reply::err(id, KERN_FAILURE);
        };
        let page = crate::darwin::load::page_size(self.arch);
        let off = src % page;
        let Some(len) = size
            .checked_add(off)
            .and_then(|n| n.checked_next_multiple_of(page))
            .filter(|&n| n != 0)
        else {
            return Reply::err(id, KERN_INVALID_ARGUMENT);
        };
        let asked = match want {
            _ if read_only => Some(Prot::READ),
            Some((cur, _)) => Some(Prot((cur & 7) as u8)),
            None => None,
        };
        let writable = !read_only && want.is_none_or(|(_, max)| max & 2 != 0);
        // The source's memory in the range made memory to share, and what
        // it allows found, under its lock: nobody else is at it meanwhile.
        let memcg = cx.cur.memcg;
        let state = Arc::clone(&facts.state);
        let shared = Self::darwin_task_mem(&facts, mem, |m| {
            let has = super::vmregion::protection(m, src - off, len)?;
            // What the new mapping is to allow has to be what the source
            // allows now (XNU asks the same of the newer call).
            if want.is_some_and(|(cur, max)| cur & !has != 0 || max & !(has | 3) != 0) {
                return Err(KERN_PROTECTION_FAILURE);
            }
            let mut number = || self.orphan_seq.fetch_add(1, Ordering::Relaxed);
            let kept = &mut state.lock().unwrap().copied;
            let pieces = remap::share_out(m, src - off, len, memcg, &mut number, kept)?;
            Ok((pieces, has))
        })
        .and_then(|r| r);
        let (pieces, has) = match shared {
            Ok(v) => v,
            Err(KERN_NOT_SUPPORTED) => {
                self.note_unsupported("Darwin mach_vm_remap sharing a System V segment", 0);
                return Reply::err(id, KERN_NOT_SUPPORTED);
            }
            Err(k) => return Reply::err(id, k),
        };
        if asked.is_some_and(|p| p.contains(Prot::WRITE)) && !remap::may_write(&pieces) {
            return Reply::err(id, KERN_PROTECTION_FAILURE);
        }
        const PLACING: u32 = 0x1 | 0x8 | 0x4000;
        let placing = u64::from(flags & PLACING);
        let at = match self.darwin_vm_map_now(cx, target, len, mask, placing, 0, vcpu, mem) {
            Ok(at) => at,
            Err(k) => return Reply::err(id, k as i32),
        };
        // A forked child's share of the new mapping: the same pages, a copy
        // of them (kept by the caller's task until then), or nothing.
        let kept = match (inherit, cx.cur.darwin.as_ref()) {
            (remap::VM_INHERIT_COPY, Some(d)) => {
                d.state.lock().unwrap().copied.add(&pieces, at, mem)
            }
            (remap::VM_INHERIT_COPY, None) => Err(KERN_FAILURE),
            _ => Ok(()),
        };
        let mapped = kept.and_then(|()| remap::map_in(mem, at, &pieces, asked, writable));
        if let Err(k) = mapped {
            let _ = mem.unmap(at, len);
            return Reply::err(id, k);
        }
        if inherit == remap::VM_INHERIT_NONE {
            let _ = mem.set_fork_policy(at, len, crate::vcpu::mem::FORK_DONT);
        }
        let (prot, max) = match want {
            _ if read_only => (1, 1),
            None => (has, 7),
            Some(asked) => asked,
        };
        let told = if want.is_some() || flags & 0x10_0000 != 0 {
            at + off
        } else {
            at
        };
        Reply::ok(id).u64(told).u32(prot).u32(max)
    }

    /// A thread was suspended or resumed: the schedulers look again (one
    /// that goes by progress counts this as some).
    pub(super) fn darwin_held_changed(&self) {
        let mut sh = self.shared.lock().unwrap();
        sh.wakes = sh.wakes.wrapping_add(1);
    }

    /// `task_info(flavor)`'s words for the task `f` tells of.
    fn darwin_task_info(
        &self,
        f: &TaskFacts,
        flavor: u32,
        count: u32,
        mem: &mut GuestMemory,
    ) -> Result<Vec<u32>, i32> {
        let sizes = |mem: &mut GuestMemory| {
            Self::darwin_task_mem(f, mem, |m| {
                (
                    m.mapped_bytes(),
                    super::vmregion::resident_bytes(m),
                    m.regions().len() as u32,
                    m.task_size(),
                )
            })
        };
        let user = time_value(f.cpu_ns);
        Ok(match flavor {
            // TASK_BASIC_INFO_64 (and arm's _64_2): suspend count, virtual
            // and resident size, user and system time, policy.
            5 | 18 => {
                let (virt, res, _, _) = sizes(mem)?;
                let mut w = vec![f.suspended];
                w.extend(split(virt));
                w.extend(split(res));
                w.extend(user);
                w.extend([0, 0, 1]);
                w
            }
            // MACH_TASK_BASIC_INFO: virtual, resident and the most resident
            // (not kept: what it is now), the times, policy, suspend count.
            20 => {
                let (virt, res, _, _) = sizes(mem)?;
                let mut w = Vec::new();
                for v in [virt, res, res] {
                    w.extend(split(v));
                }
                w.extend(user);
                w.extend([0, 0, 1, f.suspended]);
                w
            }
            // TASK_THREAD_TIMES_INFO: the live threads' times.
            3 => {
                let mut w = time_value(f.live_cpu_ns).to_vec();
                w.extend([0, 0]);
                w
            }
            // TASK_VM_INFO, as far as its second revision (`min_address`
            // and `max_address`): virtual size, region count, page size,
            // resident size and its peak; nothing is device memory, shared
            // with a pager, reusable, purgeable or compressed here, so
            // what is resident is internal, and is the footprint.
            // (TASK_VM_INFO_PURGEABLE is the same, with the purgeable
            // sizes worked out: none.)
            22 | 23 => {
                const REV0: usize = 36;
                if (count as usize) < REV0 {
                    return Err(KERN_INVALID_ARGUMENT);
                }
                let (virt, res, regions, top) = sizes(mem)?;
                let mut w = Vec::new();
                w.extend(split(virt));
                w.extend([regions, crate::darwin::load::page_size(self.arch) as u32]);
                for v in [res, res, 0, 0, res, res] {
                    w.extend(split(v));
                }
                w.resize(REV0, 0);
                w.extend(split(res)); // phys_footprint
                w.extend(split(crate::darwin::load::page_size(self.arch)));
                w.extend(split(top));
                // (A caller with room for less gets the revision that fits.)
                let fits = [42, 38, REV0].into_iter().find(|&n| n <= count as usize);
                w.truncate(fits.unwrap_or(REV0));
                w
            }
            // TASK_DYLD_INFO: where dyld's all_image_infos is in the task
            // and its size, format 64. Where dyld said it is, if it did
            // (the one in the shared cache does, taking over); else in the
            // dyld the program was loaded with; none for a program
            // without one.
            17 => {
                let (addr, size) = match f.dyld {
                    Some(told) => told,
                    None => {
                        Self::darwin_task_mem(f, mem, |m| super::vmregion::dyld_all_image_info(m))?
                            .unwrap_or_default()
                    }
                };
                let mut w = split(addr).to_vec();
                w.extend(split(size));
                w.push(1);
                w
            }
            // TASK_AUDIT_TOKEN.
            15 => {
                let [euid, egid, ruid, rgid] = f.creds;
                let pid = crate::darwin::abi::pid_from_linux(f.tgid.into()) as u32;
                vec![euid, euid, egid, ruid, rgid, pid, 0, 1]
            }
            // TASK_SECURITY_TOKEN.
            13 => vec![f.creds[0], f.creds[1]],
            // TASK_FLAGS_INFO: TF_LP64 | TF_64B_DATA.
            28 => vec![3],
            // TASK_EVENTS_INFO, TASK_ABSOLUTETIME_INFO, TASK_KERNELMEMORY_INFO,
            // TASK_AFFINITY_TAG_INFO, TASK_EXTMOD_INFO, TASK_POWER_INFO(_V2),
            // TASK_WAIT_STATE_INFO and the like: nothing is counted for
            // them here.
            1 | 2 | 6 | 8 | 10 | 11 | 12 | 16 | 19 | 21 | 24..=27 | 29..=34 => vec![0; 64],
            _ => return Err(KERN_INVALID_ARGUMENT),
        })
    }

    /// Whether thread `tid` is another process's (whose registers and state
    /// a `thread_act` routine reaches into as `ptrace` would).
    pub(super) fn darwin_thread_foreign(&self, cx: &ServiceCtx, tid: i32) -> bool {
        tid != cx.cur.pid && {
            let sh = self.shared.lock().unwrap();
            sh.procs
                .iter()
                .flatten()
                .find(|p| p.info.pid == tid)
                .is_some_and(|p| p.info.tgid != cx.cur.tgid)
        }
    }

    /// A `thread_act` routine sent to a port of thread `tid`: `None` if
    /// `req` isn't one served here.
    pub(super) fn darwin_thread_routine(
        &self,
        cx: &mut ServiceCtx,
        tid: i32,
        access: Access,
        req: &Kmsg,
        vcpu: &mut dyn Vcpu,
    ) -> Option<Reply> {
        let id = req.id;
        let need = match id {
            3603 | 3612 => Access::Read,
            3604..=3608 | 3613..=3615 | 3631 => Access::Control,
            _ => return None,
        };
        if access < need {
            return Some(Reply::err(id, KERN_INVALID_ARGUMENT));
        }
        // thread_set_exception_ports, _get_, _swap_.
        if matches!(id, 3613..=3615) {
            return Some(self.darwin_exception_ports(cx, true, tid, req, vcpu));
        }
        // thread_adopt_exception_handler.
        if id == 3631 {
            return Some(self.darwin_exception_adopt(cx, tid, req));
        }
        let mut sh = self.shared.lock().unwrap();
        let slot = if tid == cx.cur.pid {
            None
        } else {
            let Some(i) = sh.procs.iter().position(|p| {
                p.as_ref().is_some_and(|p| {
                    p.info.pid == tid && !matches!(p.info.run, RunState::Zombie(_))
                })
            }) else {
                return Some(Reply::err(id, KERN_INVALID_ARGUMENT));
            };
            if !self.darwin_may_reach(cx, &sh.procs[i].as_ref().unwrap().info) {
                return Some(Reply::err(id, KERN_FAILURE));
            }
            Some(i)
        };
        Some(match id {
            3605 | 3606 => {
                // thread_suspend, thread_resume.
                let info = match slot {
                    Some(i) => &sh.procs[i].as_ref().unwrap().info,
                    None => &cx.cur,
                };
                let Some(d) = info.darwin.as_ref() else {
                    return Some(Reply::err(id, KERN_FAILURE));
                };
                if id == 3605 {
                    d.suspend.fetch_add(1, Ordering::AcqRel);
                } else if !one_less(&d.suspend) {
                    return Some(Reply::err(id, KERN_FAILURE));
                }
                sh.wakes = sh.wakes.wrapping_add(1);
                Reply::ok(id)
            }
            3607 | 3608 => {
                // thread_abort, thread_abort_safely: a thread waiting in a
                // call comes out of it interrupted; one that isn't has
                // nothing to abort.
                if let Some(p) = slot.and_then(|i| sh.procs[i].as_mut()) {
                    if p.info.in_flight {
                        return Some(Reply::err(id, KERN_ABORTED));
                    }
                    if p.info.retry_pc.is_some()
                        && let Some(d) = p.info.darwin.as_ref()
                    {
                        d.aborted.store(true, Ordering::Release);
                        p.info.parked = false;
                        sh.wakes = sh.wakes.wrapping_add(1);
                    }
                }
                Reply::ok(id)
            }
            3603 | 3604 | 3612 => {
                let arch = self.arch;
                // Whether who asks authenticates its own pointers, and so
                // can use a state signed with such a thread's keys.
                let asker = thread_state::Pac::of(vcpu);
                let (info, target, at): (&mut ProcInfo, &mut dyn Vcpu, Where) = match slot {
                    None => (&mut cx.cur, vcpu, Where::InCall),
                    Some(i) => {
                        let p = sh.procs[i].as_mut().unwrap();
                        let Some(v) = p.vcpu.as_mut().filter(|_| !p.info.in_flight) else {
                            return Some(Reply::err(id, KERN_ABORTED));
                        };
                        // Out of a completed call's return path first.
                        v.settle_syscall_return();
                        (&mut p.info, v.as_mut(), Where::User)
                    }
                };
                let fault = info
                    .darwin
                    .as_ref()
                    .map_or_else(Default::default, |d| d.fault);
                match id {
                    3603 => {
                        // thread_get_state(flavor, count)
                        // (Signed for a thread that authenticates its
                        // pointers, told to a caller that does too.)
                        let signing = asker
                            .and(thread_state::Pac::of(target))
                            .map(thread_state::Signing::plain);
                        match thread_state::get(arch, target, arg(req, 0), at, fault, signing) {
                            Ok(w) if w.len() > arg(req, 1) as usize => {
                                Reply::err(id, KERN_INVALID_ARGUMENT)
                            }
                            Ok(w) => {
                                let n = w.len() as u32;
                                Reply::ok(id).ints(&w, n)
                            }
                            Err(k) => Reply::err(id, k),
                        }
                    }
                    3604 => {
                        // thread_set_state(flavor, count, state)
                        let n = (arg(req, 1) as usize).min(thread_state::STATE_MAX);
                        let w: Vec<u32> = (0..n).map(|i| arg(req, 2 + i)).collect();
                        if req.data.len() < 8 + 8 + 4 * n {
                            return Some(Reply::err(id, KERN_INVALID_ARGUMENT));
                        }
                        // A caller that authenticates nothing doesn't set
                        // the state of a thread that does.
                        let signing =
                            thread_state::Pac::of(target).map(thread_state::Signing::plain);
                        if signing.is_some() && asker.is_none() {
                            return Some(Reply::err(id, KERN_PROTECTION_FAILURE));
                        }
                        match thread_state::set(arch, target, arg(req, 0), &w, signing) {
                            Ok(()) => {
                                if at == Where::User && info.retry_pc.is_some() {
                                    // It was waiting in a call: it goes on
                                    // from its new registers instead.
                                    Self::darwin_leave_call(info);
                                }
                                Reply::ok(id)
                            }
                            Err(k) => {
                                if k == KERN_NOT_SUPPORTED {
                                    drop(sh);
                                    self.note_unsupported(
                                        "Darwin thread state to set",
                                        arg(req, 0).into(),
                                    );
                                }
                                Reply::err(id, k)
                            }
                        }
                    }
                    _ => {
                        // thread_info(flavor, count)
                        let process = String::new();
                        let v: &dyn Vcpu = target;
                        let t = ThreadFacts::of(info, Some(v), arch, &process);
                        let words: Vec<u32> = match arg(req, 0) {
                            // THREAD_BASIC_INFO: user and system time, CPU
                            // usage, policy, run state, flags, suspend
                            // count, sleep time.
                            3 => {
                                let mut w = time_value(t.cpu_ns).to_vec();
                                w.extend([0, 0, 0, 1, t.state, 0, t.suspended, 0]);
                                w
                            }
                            // THREAD_IDENTIFIER_INFO: its ID, its handle,
                            // and where its dispatch queue is kept.
                            4 => {
                                let state = info.darwin.as_ref().map(|d| Arc::clone(&d.state));
                                // (The process's own lock isn't taken with
                                // the process table's held.)
                                drop(sh);
                                let queue = state
                                    .and_then(|s| s.lock().unwrap().pthread)
                                    .filter(|_| t.handle != 0)
                                    .map_or(0, |p| t.handle + p.dispatch_queue_offset);
                                // (What `thread_selfid` tells the thread.)
                                let mut w = split(self.visible_pid(cx, t.tid) as u64).to_vec();
                                w.extend(split(t.handle));
                                w.extend(split(queue));
                                w
                            }
                            // THREAD_EXTENDED_INFO.
                            5 => {
                                let b = t.extended();
                                let (chunks, _) = b.as_chunks::<4>();
                                chunks.iter().map(|c| u32::from_le_bytes(*c)).collect()
                            }
                            _ => return Some(Reply::err(id, KERN_INVALID_ARGUMENT)),
                        };
                        if words.len() > arg(req, 1) as usize {
                            return Some(Reply::err(id, KERN_INVALID_ARGUMENT));
                        }
                        let n = words.len() as u32;
                        Reply::ok(id).ints(&words, n)
                    }
                }
            }
            _ => return None,
        })
    }

    /// Thread `t`, waiting in a call it would make again, is out of it:
    /// nothing of the wait is left for its next call to trip on.
    pub(super) fn darwin_leave_call(t: &mut ProcInfo) {
        t.futex_wait = None;
        t.futex_woken = false;
        t.wake_deadline = None;
        t.retry_pc = None;
        t.restart_block = None;
        t.parked = false;
        if let Some(d) = t.darwin.as_mut() {
            d.wait_until = None;
            d.wl_wait = None;
            d.cv_wait = None;
        }
    }
}
