//! The kernel's MIG servers: the requests libSystem and dyld send to the
//! kernel's ports (the task's, a thread's, the host's, a clock, the
//! bootstrap port) and their replies.
//!
//! A request is a message: after its header the NDR record (8 bytes), then
//! its arguments, 4-byte packed; a reply has `msgh_id` the request's + 100,
//! and the NDR record, a `RetCode` and the results — or, when it returns
//! port rights, the descriptors instead (and then any scalar results after
//! an NDR record). IDs are the `.defs` files' (`mach_host` 200, `task` 3400,
//! `thread_act` 3600, `mach_port` 3200, `mach_vm` 4800, `clock` 1000).
//! An unknown request is answered `MIG_BAD_ID` and counted.

// A table of routines, each a reply; most need nothing of the kernel.
#![allow(clippy::unused_self, clippy::match_same_arms)]

use std::sync::Arc;

use super::ipc::{Desc, Kmsg, Kobj, Port, Right, disp};
use super::notify::NDR;
use super::{Kernel, ServiceCtx};
use crate::vcpu::{GuestMemory, Vcpu};

/// `MIG_BAD_ID`: no such routine.
const MIG_BAD_ID: i32 = -303;
/// `KERN_INVALID_ARGUMENT`, `KERN_FAILURE`.
const KERN_INVALID_ARGUMENT: i32 = 4;
const KERN_FAILURE: i32 = 5;
/// `KERN_NOT_SUPPORTED`.
const KERN_NOT_SUPPORTED: i32 = 46;
/// `TASK_BOOTSTRAP_PORT`.
const TASK_BOOTSTRAP_PORT: u32 = 4;
/// `TASK_MAX_SPECIAL_PORT` (`TASK_RESOURCE_NOTIFY_PORT`): the last slot.
const TASK_MAX_SPECIAL_PORT: u32 = 11;
/// `CPU_TYPE_ARM64` and `CPU_SUBTYPE_ARM64E` (the host's preferred user
/// architecture).
const CPU_TYPE_ARM64: u32 = 0x0100_000C;
const CPU_SUBTYPE_ARM64E: u32 = 2;

/// A reply under construction.
pub(super) struct Reply {
    pub(super) id: i32,
    pub(super) ret: i32,
    pub(super) out: Vec<u8>,
    /// What it returns out of line: port rights, memory (a complex reply).
    pub(super) ports: Option<Vec<Desc>>,
}

impl Reply {
    pub(super) fn ok(id: i32) -> Self {
        Self {
            id,
            ret: 0,
            out: Vec::new(),
            ports: None,
        }
    }
    pub(super) fn err(id: i32, ret: i32) -> Self {
        Self {
            ret,
            ..Self::ok(id)
        }
    }
    pub(super) fn u32(mut self, v: u32) -> Self {
        self.out.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub(super) fn u64(mut self, v: u64) -> Self {
        self.out.extend_from_slice(&v.to_le_bytes());
        self
    }
    /// An `int` array result: its count, then its words.
    pub(super) fn ints(self, words: &[u32], max: u32) -> Self {
        let n = (words.len() as u32).min(max);
        let mut r = self.u32(n);
        for w in &words[..n as usize] {
            r = r.u32(*w);
        }
        r
    }
    /// A complex reply returning `rights` (a send right each, or null).
    pub(super) fn ports(id: i32, rights: Vec<Option<Right>>) -> Self {
        Self {
            ports: Some(rights.into_iter().map(Desc::Port).collect()),
            ..Self::ok(id)
        }
    }

    pub(super) fn into_kmsg(self) -> Kmsg {
        let mut data = Vec::new();
        let (complex, descs) = match self.ports {
            Some(d) if self.ret == 0 => {
                if !self.out.is_empty() {
                    data.extend_from_slice(&NDR);
                    data.extend_from_slice(&self.out);
                }
                (true, d)
            }
            _ => {
                data.extend_from_slice(&NDR);
                data.extend_from_slice(&self.ret.to_le_bytes());
                if self.ret == 0 {
                    data.extend_from_slice(&self.out);
                }
                (false, Vec::new())
            }
        };
        Kmsg {
            complex,
            dest_kind: disp::PORT_SEND_ONCE,
            dest: None,
            id: self.id.wrapping_add(100),
            reply: None,
            descs,
            data,
            sender: [0; 5],
            charge: super::ipc::Charge::default(),
        }
    }
}

/// A request's scalar argument `i` (32-bit words after the NDR record).
pub(super) fn arg(req: &Kmsg, i: usize) -> u32 {
    let at = 8 + 4 * i;
    req.data
        .get(at..at + 4)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
}

/// A 64-bit argument at word `i`.
pub(super) fn arg64(req: &Kmsg, i: usize) -> u64 {
    u64::from(arg(req, i)) | u64::from(arg(req, i + 1)) << 32
}

impl Kernel {
    /// Serve `req`, sent to kernel port `port`: the right to reply on and
    /// the reply, if the request wants one.
    pub(super) fn darwin_mig(
        &self,
        cx: &mut ServiceCtx,
        port: &Arc<Port>,
        req: Kmsg,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<(Right, Kmsg)> {
        let kobj = port.kobj.clone()?;
        let mut req = req;
        let reply = match &kobj {
            Kobj::Host => match self.darwin_host_routine(cx, &req, mem) {
                Some(reply) => reply,
                None => self.darwin_mig_host(cx, &req, mem),
            },
            Kobj::IoMain => super::host::iokit(&req),
            Kobj::IoIterator => super::host::io_iterator(&req),
            Kobj::ProcessorSet(control) => self.darwin_mig_pset(cx, *control, &req),
            Kobj::Task(_) | Kobj::TaskRead(_) | Kobj::TaskName(_) => {
                let (tgid, access) = kobj.task()?;
                // What is served alike for the caller's own task and
                // another's ([`super::task`]) first; the rest only a task's
                // own control port has.
                match self.darwin_task_routine(cx, tgid, access, &mut req, vcpu, mem) {
                    Some(reply) => reply,
                    None if matches!(kobj, Kobj::Task(_)) && tgid == cx.cur.tgid => {
                        self.darwin_mig_task(cx, &mut req, vcpu, mem)
                    }
                    None => {
                        self.note_unsupported("Darwin MIG routine on another task", req.id as u64);
                        Reply::err(req.id, KERN_INVALID_ARGUMENT)
                    }
                }
            }
            Kobj::Thread(_) | Kobj::ThreadRead(_) => {
                let (tid, access) = kobj.thread()?;
                // Another process's thread: the embedder's policy on the
                // `ptrace` this amounts to has its say.
                if self.policy.is_active()
                    && self.darwin_thread_foreign(cx, tid)
                    && self
                        .darwin_policy(cx, &[crate::abi::arch::Sysno::Ptrace], mem)
                        .is_err()
                {
                    Reply::err(req.id, KERN_FAILURE)
                } else {
                    match self.darwin_thread_routine(cx, tid, access, &req, vcpu) {
                        Some(reply) => reply,
                        None if matches!(kobj, Kobj::Thread(_)) => {
                            self.darwin_mig_thread(tid, &req)
                        }
                        None => Reply::err(req.id, KERN_INVALID_ARGUMENT),
                    }
                }
            }
            Kobj::Clock(which) => self.darwin_mig_clock(cx, *which, &req),
            Kobj::Bootstrap => {
                if let Some(answer) = self
                    .darwin_bootstrap
                    .get_or_init(Default::default)
                    .serve(&req, &self.memory_quota)
                {
                    return Some((req.reply.take()?, answer));
                }
                Reply::err(req.id, 1102) // BOOTSTRAP_UNKNOWN_SERVICE
            }
            // task_resume2(suspend_token)
            Kobj::Suspension(token) if req.id == 3437 => {
                if token.release() {
                    Reply::ok(req.id)
                } else {
                    Reply::err(req.id, KERN_FAILURE)
                }
            }
            // task_identity_token_get_task_port(flavor): the task's
            // control, read (inspect) or name port, to who may have it.
            Kobj::TaskToken(tgid) if req.id == 3458 => {
                let access = match arg(&req, 0) {
                    0 => Some(super::task::Access::Control),
                    1 | 2 => Some(super::task::Access::Read),
                    3 => Some(super::task::Access::Name),
                    _ => None,
                };
                match access.map(|a| self.darwin_task_port_of(cx, *tgid, a)) {
                    Some(Ok(right)) => Reply::ports(req.id, vec![Some(right)]),
                    Some(Err(e)) => Reply::err(req.id, e),
                    None => Reply::err(req.id, KERN_INVALID_ARGUMENT),
                }
            }
            // The answer to an exception message: nothing answers it.
            Kobj::ExcReply(token) => {
                self.darwin_exception_reply(cx, token, &req);
                return None;
            }
            Kobj::Semaphore(_) | Kobj::Suspension(_) | Kobj::TaskToken(_) | Kobj::Inert => {
                Reply::err(req.id, MIG_BAD_ID)
            }
        };
        if reply.ret == MIG_BAD_ID {
            self.note_unsupported("Darwin MIG routine", req.id as u64);
        }
        if crate::darwin::trace_enabled() {
            let words: Vec<String> = (0..req.data.len().saturating_sub(8).min(56) / 4)
                .map(|i| format!("{:#x}", arg(&req, i)))
                .collect();
            self.trace_line(format!(
                "[darwin] pid={} mig {kobj:?} #{}({}) = {}",
                cx.cur.pid,
                req.id,
                words.join(", "),
                reply.ret
            ));
        }
        let to = req.reply.take()?;
        Some((to, reply.into_kmsg()))
    }

    /// `mach_host` routines.
    fn darwin_mig_host(&self, cx: &ServiceCtx, req: &Kmsg, mem: &GuestMemory) -> Reply {
        let id = req.id;
        match id {
            200 => match host_info(mem, arg(req, 0)) {
                Some(words) => Reply::ok(id).ints(&words, arg(req, 1)),
                None => Reply::err(id, KERN_INVALID_ARGUMENT),
            },
            201 => {
                // host_kernel_version: a kernel_version_t (offset, count, chars).
                let v = format!("{}\0", self.darwin_kernel_version(cx));
                let mut b = v.into_bytes();
                let n = b.len() as u32;
                b.resize(b.len().div_ceil(4) * 4, 0);
                let mut r = Reply::ok(id).u32(0).u32(n);
                r.out.extend_from_slice(&b);
                r
            }
            202 => Reply::ok(id).u64(crate::darwin::load::page_size(self.arch)),
            // host_get_atm_diagnostic_flag, host_get_multiuser_config_flags,
            // host_check_multiuser_mode: off.
            226 | 229 | 230 => Reply::ok(id).u32(0),
            222 => Reply::ports(id, vec![Some(Port::new(Some(Kobj::Inert)).send_right())]),
            // host_get_special_port(node, which): the host port for
            // HOST_PORT (libdispatch's host_get_host_port), no others.
            412 => {
                let right = (arg(req, 1) == 1).then(|| super::ipc::host_port().send_right());
                Reply::ports(id, vec![right])
            }
            // (Its statistics, processors, clocks and the I/O Kit port:
            // [`super::host`].)
            _ => Reply::err(id, MIG_BAD_ID),
        }
    }

    /// `task` routines (and `mach_port`/`mach_vm` ones sent to the task
    /// port).
    fn darwin_mig_task(
        &self,
        cx: &mut ServiceCtx,
        req: &mut Kmsg,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Reply {
        let id = req.id;
        match id {
            3409 => {
                // task_get_special_port(which)
                let Some(d) = cx.cur.darwin.as_ref() else {
                    return Reply::err(id, KERN_FAILURE);
                };
                let which = arg(req, 0);
                let right = match which {
                    1 | 3 => Some(d.kport.send_right()),
                    2 => Some(super::ipc::host_port().send_right()),
                    _ => {
                        let ports = d.ports.lock().unwrap();
                        match ports.special.get(&which) {
                            Some(r) => Some(r.copy_send()),
                            None if which == TASK_BOOTSTRAP_PORT => Some(
                                self.darwin_bootstrap
                                    .get_or_init(Default::default)
                                    .port
                                    .send_right(),
                            ),
                            None => None,
                        }
                    }
                };
                Reply::ports(id, vec![right])
            }
            3410 => {
                // task_set_special_port(which, port): kept for the task and
                // the children it forks or spawns (a null port: back to the
                // default). XNU's slots are 1 to TASK_MAX_SPECIAL_PORT; the
                // kernel, host and name ports aren't the task's to set.
                let which = arg(req, 0);
                if !matches!(which, TASK_BOOTSTRAP_PORT..=TASK_MAX_SPECIAL_PORT) {
                    return Reply::err(id, KERN_INVALID_ARGUMENT);
                }
                let right = match req.descs.first_mut() {
                    Some(Desc::Port(r)) if r.as_ref().is_none_or(|r| r.kind == disp::PORT_SEND) => {
                        r.take()
                    }
                    _ => return Reply::err(id, KERN_INVALID_ARGUMENT),
                };
                if crate::darwin::trace_enabled() {
                    self.trace_line(format!(
                        "[darwin] pid={} task_set_special_port({which}, {})",
                        cx.cur.pid,
                        right.is_some()
                    ));
                }
                let Some(d) = cx.cur.darwin.as_ref() else {
                    return Reply::err(id, KERN_FAILURE);
                };
                let old = {
                    let mut ports = d.ports.lock().unwrap();
                    match right {
                        Some(r) => ports.special.insert(which, r),
                        None => ports.special.remove(&which),
                    }
                };
                drop(old);
                Reply::ok(id)
            }
            3403 => {
                // mach_ports_register: at most TASK_PORT_REGISTER_MAX ports,
                // kept for the task and its children. libSystem sends them
                // as three port descriptors (`mach_ports_register3`); an
                // out-of-line array is taken too.
                let mut rights = Vec::new();
                for d in &mut req.descs {
                    match d {
                        Desc::Port(r) => rights.push(r.take()),
                        Desc::OolPorts(r, _) => rights.append(r),
                        Desc::Ool(_) => {}
                    }
                }
                if rights.len() > 3 || rights.iter().flatten().any(|r| r.kind != disp::PORT_SEND) {
                    return Reply::err(id, KERN_INVALID_ARGUMENT);
                }
                let Some(d) = cx.cur.darwin.as_ref() else {
                    return Reply::err(id, KERN_FAILURE);
                };
                let mut rights = rights.into_iter();
                let old: Vec<_> = {
                    let mut ports = d.ports.lock().unwrap();
                    ports
                        .registered
                        .iter_mut()
                        .map(|slot| std::mem::replace(slot, rights.next().flatten()))
                        .collect()
                };
                drop(old);
                Reply::ok(id)
            }
            // task_policy_set, task_set_mach_voucher, the dyld image-info
            // registrations, task_set_exc_guard_behavior: taken.
            3420 | 3440 | 3444..=3448 | 3453 => Reply::ok(id),
            3421 => {
                // task_policy_get(flavor, count, get_default): zeros.
                let n = arg(req, 1).min(32);
                Reply::ok(id).ints(&vec![0; n as usize], n).u32(0)
            }
            3452 => Reply::ok(id).u32(0), // task_get_exc_guard_behavior
            3439 => Reply::ports(id, vec![None]), // task_get_mach_voucher
            3418 => {
                // semaphore_create(policy, value)
                let value = i64::from(arg(req, 1) as i32);
                let sem = Port::new(Some(Kobj::Semaphore(super::ipc::Semaphore::new(value))));
                Reply::ports(id, vec![Some(sem.send_right())])
            }
            3419 => Reply::ok(id), // semaphore_destroy
            3404 => {
                // mach_ports_lookup (`mach_ports_lookup3`): the registered
                // ports, all TASK_PORT_REGISTER_MAX of them (null ones too),
                // as three port descriptors.
                let Some(d) = cx.cur.darwin.as_ref() else {
                    return Reply::err(id, KERN_FAILURE);
                };
                let rights: Vec<Option<Right>> = d
                    .ports
                    .lock()
                    .unwrap()
                    .registered
                    .iter()
                    .map(|r| r.as_ref().map(Right::copy_send))
                    .collect();
                Reply::ports(id, rights)
            }
            // mach_port routines on this task's space.
            3200..=3299 => self.darwin_mig_port(cx, req),
            4800 => {
                // mach_vm_allocate(address, size, flags)
                match self.darwin_vm_map_now(
                    cx,
                    arg64(req, 0),
                    arg64(req, 2),
                    0,
                    u64::from(arg(req, 4)),
                    3,
                    vcpu,
                    mem,
                ) {
                    Ok(at) => Reply::ok(id).u64(at),
                    Err(k) => Reply::err(id, k as i32),
                }
            }
            4811 => {
                // mach_vm_map(address, size, mask, flags, [object], offset,
                // copy, cur_protection, max_protection, inheritance): only
                // anonymous memory (no memory object) yet.
                if matches!(req.descs.first(), Some(Desc::Port(Some(_)))) {
                    return Reply::err(id, KERN_INVALID_ARGUMENT);
                }
                match self.darwin_vm_map_now(
                    cx,
                    arg64(req, 0),
                    arg64(req, 2),
                    arg64(req, 4),
                    u64::from(arg(req, 6)),
                    u64::from(arg(req, 10)),
                    vcpu,
                    mem,
                ) {
                    Ok(at) => Reply::ok(id).u64(at),
                    Err(k) => Reply::err(id, k as i32),
                }
            }
            // mach_vm_behavior_set, mach_vm_msync, mach_vm_inherit,
            // mach_vm_machine_attribute: advice taken.
            4803 | 4809 | 4810 | 4812 => Reply::ok(id),
            4818 => Reply::ok(id).u32(0), // mach_vm_purgable_control: state 0
            // mach_vm_deferred_reclamation_buffer_allocate: libmalloc frees
            // without one.
            4822 => Reply::err(id, KERN_NOT_SUPPORTED),
            // task_restartable_ranges_register and _synchronize: nixvm
            // never moves a thread back to a range's start; nothing to keep.
            8000 | 8001 => Reply::ok(id),
            _ => Reply::err(id, MIG_BAD_ID),
        }
    }

    /// `mach_port` routines (the ones libSystem sends as messages rather
    /// than traps).
    fn darwin_mig_port(&self, cx: &mut ServiceCtx, req: &mut Kmsg) -> Reply {
        let id = req.id;
        let Some(space) = cx.cur.darwin.as_ref().map(|d| Arc::clone(&d.space)) else {
            return Reply::err(id, KERN_FAILURE);
        };
        let mut sp = space.lock().unwrap();
        let name = arg(req, 0);
        match id {
            3201 => match sp.get(name) {
                Some(e) => Reply::ok(id).u32(e.type_bits()),
                None => Reply::err(id, super::ipc::kr::INVALID_NAME as i32),
            },
            3207 => {
                // mach_port_get_refs(name, right)
                let Some(e) = sp.get(name) else {
                    return Reply::err(id, super::ipc::kr::INVALID_NAME as i32);
                };
                let refs = match u64::from(arg(req, 1)) {
                    super::ipc::right::SEND => e.send,
                    super::ipc::right::RECEIVE => u32::from(e.receive),
                    super::ipc::right::SEND_ONCE => e.send_once,
                    super::ipc::right::PORT_SET => u32::from(e.set),
                    _ => e.dead,
                };
                Reply::ok(id).u32(refs)
            }
            3217 => {
                // mach_port_get_attributes(name, flavor, count)
                match port_attributes(&mut sp, name, arg(req, 1), arg(req, 2)) {
                    Ok(words) => {
                        let n = words.len() as u32;
                        Reply::ok(id).ints(&words, n)
                    }
                    Err(k) => Reply::err(id, k as i32),
                }
            }
            3213 => {
                // mach_port_request_notification(name, msgid, sync,
                // notify): the previous request's right.
                let notify = match req.descs.first_mut() {
                    Some(Desc::Port(r)) => r.take(),
                    _ => None,
                };
                match sp.request_notification(name, arg(req, 1) as i32, arg(req, 2), notify) {
                    Ok(previous) => Reply::ports(id, vec![previous]),
                    Err(k) => Reply::err(id, k as i32),
                }
            }
            3214 => {
                // mach_port_insert_right(name, poly)
                let taken = match req.descs.first_mut() {
                    Some(Desc::Port(r)) => r.take(),
                    _ => None,
                };
                match taken {
                    Some(r) => Reply::err(id, sp.insert_right_at(name, r) as i32),
                    None => Reply::err(id, super::ipc::kr::INVALID_CAPABILITY as i32),
                }
            }
            3215 => {
                // mach_port_extract_right(name, msgt_name): the right, out
                // of the task's space.
                match sp.take(name, arg(req, 1)) {
                    Ok(right @ Some(_)) => Reply::ports(id, vec![right]),
                    Ok(None) => Reply::err(id, super::ipc::kr::INVALID_RIGHT as i32),
                    Err(k) => Reply::err(id, k as i32),
                }
            }
            3228 => {
                let ctx = sp
                    .get(name)
                    .and_then(|e| e.port.as_ref())
                    .map_or(0, |p| *p.context.lock().unwrap());
                Reply::ok(id).u64(ctx)
            }
            3229 => Reply::err(id, sp.set_context(name, arg64(req, 1)) as i32),
            // mach_port_guard(name, guard, strict), mach_port_unguard(name,
            // guard), mach_port_guard_with_flags(name, guard, flags),
            // mach_port_swap_guard(name, old_guard, new_guard).
            3233 | 3237 => Reply::err(id, sp.guard(name, arg64(req, 1)) as i32),
            3234 => Reply::err(id, sp.unguard(name, arg64(req, 1), None) as i32),
            3238 => Reply::err(
                id,
                sp.unguard(name, arg64(req, 1), Some(arg64(req, 3))) as i32,
            ),
            3205 => Reply::err(id, sp.destroy_name(name) as i32),
            3206 => {
                let k = sp.deallocate(name);
                Reply::err(id, k as i32)
            }
            3208 => {
                let k = sp.mod_refs(name, u64::from(arg(req, 1)), arg(req, 2) as i32);
                Reply::err(id, k as i32)
            }
            // move_member(member, after), insert_member(member, set),
            // extract_member(member, set).
            3212 => Reply::err(id, sp.move_member(name, arg(req, 1), false) as i32),
            3226 => Reply::err(id, sp.move_member(name, arg(req, 1), true) as i32),
            3227 => Reply::err(id, sp.extract_member(name, arg(req, 1)) as i32),
            // mach_port_set_attributes(name, flavor, info, count):
            // MACH_PORT_LIMITS_INFO sets the queue limit — senders that
            // waited for room look again.
            3218 if arg(req, 1) == 1 => {
                let limit = arg(req, 3);
                match sp.receive_port(name) {
                    _ if arg(req, 2) < 1 || req.data.len() < 8 + 16 => Reply::err(id, KERN_FAILURE),
                    None => Reply::err(id, super::ipc::kr::INVALID_RIGHT as i32),
                    Some(_) if limit > super::ipc::QLIMIT_MAX => {
                        Reply::err(id, super::ipc::kr::INVALID_VALUE as i32)
                    }
                    Some(port) => {
                        port.qlimit
                            .store(limit, std::sync::atomic::Ordering::Release);
                        port.made_room();
                        Reply::ok(id)
                    }
                }
            }
            // The other attributes that can be set (who owns it for a
            // while, importance, de-nap: hints), set_mscount, set_seqno,
            // assert_attributes: taken.
            3210 | 3216 | 3218 | 3242 => Reply::ok(id),
            _ => Reply::err(id, MIG_BAD_ID),
        }
    }

    /// `thread_act` routines that need nothing of the thread (the others:
    /// [`super::task`]).
    fn darwin_mig_thread(&self, tid: i32, req: &Kmsg) -> Reply {
        let id = req.id;
        let _ = tid;
        match id {
            // thread_policy_set, thread_set_mach_voucher: taken.
            3616 | 3617 | 3626 => Reply::ok(id),
            3618 => {
                let n = arg(req, 1).min(32);
                Reply::ok(id).ints(&vec![0; n as usize], n).u32(0)
            }
            3625 => Reply::ports(id, vec![None]),
            _ => Reply::err(id, MIG_BAD_ID),
        }
    }
}

/// `mach_port_get_attributes(name, flavor)`'s words (at most `count`).
pub(super) fn port_attributes(
    sp: &mut super::ipc::Space,
    name: u32,
    flavor: u32,
    count: u32,
) -> Result<Vec<u32>, u64> {
    let count = count.min(16) as usize;
    match flavor {
        // MACH_PORT_LIMITS_INFO: the queue limit.
        1 => {
            let port = sp.receive_port(name).ok_or(super::ipc::kr::INVALID_RIGHT)?;
            let limit = port.qlimit.load(std::sync::atomic::Ordering::Acquire);
            Ok(vec![limit; count.min(1)])
        }
        // MACH_PORT_RECEIVE_STATUS: a mach_port_status_t.
        2 => {
            if count < 10 {
                return Err(KERN_FAILURE as u64);
            }
            Ok(sp.receive_status(name)?.to_vec())
        }
        // MACH_PORT_DNREQUESTS_SIZE and the rest: zeros.
        _ => Ok(vec![0; count]),
    }
}

/// The host's CPU type and subtype as a task is told them. An x86-64
/// task (the one with that commpage) is on an x86-64 host: `CPU_TYPE_X86`
/// and `CPU_SUBTYPE_X86_ARCH1` (a CPU not told to take `x86_64h` slices),
/// which is also the user architecture it prefers.
pub(super) fn host_cpu(mem: &GuestMemory) -> (u32, u32) {
    if mem.has_high_page() {
        (7, 4)
    } else {
        (CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64E)
    }
}

/// `host_info(flavor)`'s words.
fn host_info(mem: &GuestMemory, flavor: u32) -> Option<Vec<u32>> {
    let cpu = host_cpu(mem);
    let preferred = cpu;
    let (ncpus, mem) = super::sysctl::host_facts(mem);
    Some(match flavor {
        // HOST_BASIC_INFO: max/avail CPUs, memory (32-bit), CPU type,
        // subtype, threadtype, physical and logical CPUs (and max), max_mem.
        1 => vec![
            ncpus,
            ncpus,
            mem.min(u64::from(u32::MAX)) as u32,
            cpu.0,
            cpu.1,
            0,
            ncpus,
            ncpus,
            ncpus,
            ncpus,
            mem as u32,
            (mem >> 32) as u32,
        ],
        // HOST_SCHED_INFO: min timeout, min quantum (ms).
        3 => vec![1, 1],
        // HOST_RESOURCE_SIZES.
        4 => vec![0; 5],
        // HOST_PRIORITY_INFO: kernel, system, server, user, depress,
        // idle, min, max priorities.
        5 => vec![80, 64, 63, 31, 0, 0, 0, 127],
        // HOST_CAN_HAS_DEBUGGER.
        11 => vec![0],
        // HOST_PREFERRED_USER_ARCH.
        12 => vec![preferred.0, preferred.1],
        _ => return None,
    })
}
