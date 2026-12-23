//! Mach traps and the arm64 platform calls: the task's own ports, port
//! rights in its name space ([`super::ipc`]), messages ([`super::msg`]),
//! memory (`mach_vm_*`), the time base, semaphores and yielding.

use std::sync::Arc;

use super::ipc::{self, Kobj, right};
use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::arch::Sysno;
use crate::darwin::abi::{self, kern, trap};
use crate::vcpu::{GuestMemory, Vcpu};

/// `VM_FLAGS_ANYWHERE`: the kernel picks the address.
const VM_FLAGS_ANYWHERE: u64 = 1;

impl Kernel {
    /// Mach trap `nr` (positive: the task put `-nr` in `x16`).
    #[allow(clippy::too_many_lines)] // a flat trap table
    pub(super) fn darwin_trap(
        &self,
        cx: &mut ServiceCtx,
        nr: u64,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let ok = || Call::done(kern::SUCCESS as i64, Post::Mach);
        let kr = |k: u64| Call::done(k as i64, Post::Mach);
        // Store a port name (or other u32) for the task, as most traps do.
        let put32 = |mem: &mut GuestMemory, at: u64, v: u32| -> Call {
            if mem.write(at, &v.to_le_bytes()).is_err() {
                kr(kern::INVALID_ADDRESS)
            } else {
                ok()
            }
        };
        // The traps that are short cuts for a routine on the caller's own
        // task: for any other task's port (or none) they say so, and the
        // caller sends the routine as a message instead, as on XNU.
        if matches!(
            nr,
            trap::MACH_VM_ALLOCATE
                | trap::MACH_VM_PURGABLE_CONTROL
                | trap::MACH_VM_DEALLOCATE
                | trap::MACH_VM_PROTECT
                | trap::MACH_VM_MAP
                | trap::MACH_PORT_ALLOCATE
                | trap::MACH_PORT_DEALLOCATE
                | trap::MACH_PORT_MOD_REFS
                | trap::MACH_PORT_MOVE_MEMBER
                | trap::MACH_PORT_INSERT_RIGHT
                | trap::MACH_PORT_INSERT_MEMBER
                | trap::MACH_PORT_EXTRACT_MEMBER
                | trap::MACH_PORT_CONSTRUCT
                | trap::MACH_PORT_DESTRUCT
                | trap::MACH_PORT_GET_ATTRIBUTES
                | trap::MACH_PORT_GUARD
                | trap::MACH_PORT_UNGUARD
                | trap::MACH_PORT_TYPE
                | trap::MACH_PORT_REQUEST_NOTIFICATION
        ) && !self.darwin_names_own_task(cx, a[0] as u32)
        {
            return kr(super::msg::mr::SEND_INVALID_DEST);
        }
        match nr {
            trap::MACH_ABSOLUTE_TIME | trap::MACH_CONTINUOUS_TIME => {
                let ns = crate::clock::now_monotonic().as_nanos() as u64;
                Call::done(ns as i64, Post::Raw)
            }
            // A send right more to the task's, the thread's, the host's
            // port (mach_host_self's callers deallocate it).
            trap::TASK_SELF | trap::THREAD_SELF | trap::HOST_SELF => {
                let Some(d) = cx.cur.darwin.as_ref() else {
                    return kr(0);
                };
                let port = match nr {
                    trap::TASK_SELF => std::sync::Arc::clone(&d.kport),
                    trap::THREAD_SELF => std::sync::Arc::clone(&d.thread_kport),
                    _ => ipc::host_port(),
                };
                let name = d.space.lock().unwrap().insert(port.send_right());
                kr(u64::from(name))
            }
            trap::MACH_REPLY_PORT => kr(self
                .darwin_space(cx)
                .and_then(|s| s.lock().unwrap().allocate(None, 0, None).ok())
                .map_or(0, u64::from)),
            trap::THREAD_GET_SPECIAL_REPLY_PORT => {
                let Some(space) = self.darwin_space(cx) else {
                    return kr(0);
                };
                let mut sp = space.lock().unwrap();
                let Some(d) = cx.cur.darwin.as_mut() else {
                    return kr(0);
                };
                if d.special_reply == 0 || sp.receive_port(d.special_reply).is_none() {
                    d.special_reply = sp.allocate(None, 0, None).unwrap_or(0);
                }
                kr(u64::from(d.special_reply))
            }
            trap::MACH_PORT_ALLOCATE => {
                // (task, right, name *)
                let Some(space) = self.darwin_space(cx) else {
                    return kr(kern::FAILURE);
                };
                let mut sp = space.lock().unwrap();
                let name = match a[1] {
                    right::RECEIVE => match sp.allocate(None, 0, None) {
                        Ok(n) => n,
                        Err(e) => return kr(e),
                    },
                    right::PORT_SET | right::DEAD_NAME => {
                        match sp.allocate_other(a[1] == right::PORT_SET) {
                            Ok(n) => n,
                            Err(e) => return kr(e),
                        }
                    }
                    _ => return kr(ipc::kr::INVALID_VALUE),
                };
                put32(mem, a[2], name)
            }
            trap::MACH_PORT_CONSTRUCT => {
                // (task, mach_port_options_t *, context, name *): the
                // options' flags first (MPO_INSERT_SEND_RIGHT 0x10), then
                // the queue limit MPO_QLIMIT (2) says to take.
                let flags = mem.read_u32(a[1]).unwrap_or(0);
                let qlimit = (flags & 2 != 0).then(|| mem.read_u32(a[1] + 4).unwrap_or(0));
                if qlimit.is_some_and(|q| q > ipc::QLIMIT_MAX) {
                    return kr(ipc::kr::INVALID_VALUE);
                }
                let Some(space) = self.darwin_space(cx) else {
                    return kr(kern::FAILURE);
                };
                let mut sp = space.lock().unwrap();
                let name = match sp.allocate(None, u32::from(flags & 0x10 != 0), None) {
                    Ok(n) => n,
                    Err(e) => return kr(e),
                };
                if let Some(p) = sp.receive_port(name) {
                    *p.context.lock().unwrap() = a[2];
                    // MPO_CONTEXT_AS_GUARD.
                    p.guarded
                        .store(flags & 1 != 0, std::sync::atomic::Ordering::Release);
                    // MPO_EXCEPTION_PORT.
                    p.exception
                        .store(flags & 0x8000 != 0, std::sync::atomic::Ordering::Release);
                    if let Some(q) = qlimit {
                        p.qlimit.store(q, std::sync::atomic::Ordering::Release);
                    }
                }
                put32(mem, a[3], name)
            }
            trap::MACH_PORT_TYPE => {
                // (task, name, mach_port_type_t *)
                let t = self.darwin_space(cx).and_then(|s| {
                    s.lock()
                        .unwrap()
                        .get(a[1] as u32)
                        .map(ipc::Entry::type_bits)
                });
                match t {
                    Some(t) => put32(mem, a[2], t),
                    None => kr(ipc::kr::INVALID_NAME),
                }
            }
            trap::MACH_PORT_DEALLOCATE => self.darwin_port_op(cx, |sp| sp.deallocate(a[1] as u32)),
            trap::MACH_PORT_MOD_REFS => self.darwin_port_op(cx, |sp| {
                sp.mod_refs(a[1] as u32, a[2] & 0xffff_ffff, a[3] as i32)
            }),
            trap::MACH_PORT_DESTRUCT => {
                // (task, name, srdelta, guard)
                self.darwin_port_op(cx, |sp| sp.destruct(a[1] as u32, a[2] as i32, a[3]))
            }
            trap::MACH_PORT_INSERT_RIGHT => self.darwin_port_op(cx, |sp| {
                sp.insert_right(a[1] as u32, a[2] as u32, a[3] as u32)
            }),
            // (task, member, set)
            trap::MACH_PORT_INSERT_MEMBER => {
                self.darwin_port_op(cx, |sp| sp.move_member(a[1] as u32, a[2] as u32, true))
            }
            trap::MACH_PORT_MOVE_MEMBER => {
                self.darwin_port_op(cx, |sp| sp.move_member(a[1] as u32, a[2] as u32, false))
            }
            trap::MACH_PORT_EXTRACT_MEMBER => {
                self.darwin_port_op(cx, |sp| sp.extract_member(a[1] as u32, a[2] as u32))
            }
            // (task, name, guard, strict), (task, name, guard)
            trap::MACH_PORT_GUARD => self.darwin_port_op(cx, |sp| sp.guard(a[1] as u32, a[2])),
            trap::MACH_PORT_UNGUARD => {
                self.darwin_port_op(cx, |sp| sp.unguard(a[1] as u32, a[2], None))
            }
            trap::MACH_PORT_REQUEST_NOTIFICATION => {
                // (task, name, msgid, sync, notify, notify_poly, previous *)
                if a[4] as u32 != 0
                    && !matches!(
                        a[5] as u32,
                        ipc::disp::MAKE_SEND_ONCE | ipc::disp::MOVE_SEND_ONCE
                    )
                {
                    return kr(ipc::kr::INVALID_CAPABILITY);
                }
                let Some(space) = self.darwin_space(cx) else {
                    return kr(kern::FAILURE);
                };
                let mut sp = space.lock().unwrap();
                let notify = match sp.take(a[4] as u32, a[5] as u32) {
                    Ok(r) => r,
                    Err(k) => return kr(k),
                };
                match sp.request_notification(a[1] as u32, a[2] as i32, a[3] as u32, notify) {
                    Ok(previous) => {
                        let name = previous.map_or(0, |r| sp.insert(r));
                        put32(mem, a[6], name)
                    }
                    Err(k) => kr(k),
                }
            }
            trap::MACH_PORT_GET_ATTRIBUTES => {
                // (task, name, flavor, info *, count *)
                let count = mem.read_u32(a[4]).unwrap_or(0);
                let Some(space) = self.darwin_space(cx) else {
                    return kr(kern::FAILURE);
                };
                let words = super::mig::port_attributes(
                    &mut space.lock().unwrap(),
                    a[1] as u32,
                    a[2] as u32,
                    count,
                );
                let words = match words {
                    Ok(w) => w,
                    Err(k) => return kr(k),
                };
                let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                if mem.write(a[3], &raw).is_err()
                    || mem
                        .write(a[4], &(words.len() as u32).to_le_bytes())
                        .is_err()
                {
                    return kr(kern::INVALID_ADDRESS);
                }
                ok()
            }
            trap::PID_FOR_TASK => {
                // (task, pid *): the process a task port is of (its name
                // port tells as much).
                let pid = self.darwin_space(cx).and_then(|s| {
                    let port = s.lock().unwrap().send_port(a[0] as u32)?;
                    port.kobj.as_ref()?.task()
                });
                match pid {
                    Some((pid, _)) => put32(mem, a[1], abi::pid_from_linux(pid.into()) as u32),
                    None => kr(kern::FAILURE),
                }
            }
            trap::TASK_FOR_PID | trap::TASK_NAME_FOR_PID => {
                // (target, pid, task *): the task's control port, or its
                // name port, for who may have it ([`super::task`]).
                let access = if nr == trap::TASK_FOR_PID {
                    super::task::Access::Control
                } else {
                    super::task::Access::Name
                };
                self.darwin_task_for_pid(cx, a[1], access, a[2], mem)
            }
            trap::MACH_TIMEBASE_INFO => {
                let (numer, denom) = crate::darwin::TIMEBASE;
                let mut b = [0u8; 8];
                b[..4].copy_from_slice(&numer.to_le_bytes());
                b[4..].copy_from_slice(&denom.to_le_bytes());
                if mem.write(a[0], &b).is_err() {
                    return kr(kern::INVALID_ADDRESS);
                }
                ok()
            }
            trap::MACH_WAIT_UNTIL => {
                // A deadline in mach_absolute_time units (ns): sleep what is
                // left of it (worked out again if the sleep is restarted).
                let now = crate::clock::now_monotonic().as_nanos() as u64;
                let left = a[0].saturating_sub(now);
                let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
                    return kr(kern::RESOURCE_SHORTAGE);
                };
                let ts = [left / 1_000_000_000, left % 1_000_000_000];
                if mem.write_u64(s, ts[0]).is_err() || mem.write_u64(s + 8, ts[1]).is_err() {
                    return kr(kern::FAILURE);
                }
                Call::linux(Sysno::Nanosleep, [s, 0, 0, 0, 0, 0], Post::Mach)
            }
            trap::CLOCK_SLEEP => {
                // (clock, TIME_ABSOLUTE (1) or TIME_RELATIVE, sec, nsec,
                // wakeup_time *): what is left of it, slept.
                let at = u64::from(a[2] as u32) * 1_000_000_000 + u64::from(a[3] as u32);
                let left = if a[1] == 1 {
                    let now = crate::clock::now_monotonic().as_nanos() as u64;
                    at.saturating_sub(now)
                } else {
                    at
                };
                let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
                    return kr(kern::RESOURCE_SHORTAGE);
                };
                let ts = [left / 1_000_000_000, left % 1_000_000_000];
                if mem.write_u64(s, ts[0]).is_err() || mem.write_u64(s + 8, ts[1]).is_err() {
                    return kr(kern::FAILURE);
                }
                Call::linux(Sysno::Nanosleep, [s, 0, 0, 0, 0, 0], Post::Mach)
            }
            trap::SWTCH_PRI | trap::SWTCH | trap::THREAD_SWITCH => {
                Call::linux(Sysno::SchedYield, [0; 6], Post::Mach)
            }
            trap::MK_TIMER_CREATE => {
                let Some(space) = self.darwin_space(cx) else {
                    return kr(0);
                };
                // (The null name if there is no room for one more.)
                let name = space.lock().unwrap().allocate_timer().unwrap_or(0);
                kr(u64::from(name))
            }
            trap::MK_TIMER_DESTROY => self.darwin_port_op(cx, |sp| sp.destruct(a[0] as u32, 0, 0)),
            // (name, expire_time) and (name, flags, expire_time, leeway).
            trap::MK_TIMER_ARM | trap::MK_TIMER_ARM_LEEWAY => {
                let at = if nr == trap::MK_TIMER_ARM { a[1] } else { a[2] };
                self.darwin_mk_timer(cx, a[0] as u32, Some(at), 0, mem)
            }
            // (name, uint64_t *result_time)
            trap::MK_TIMER_CANCEL => self.darwin_mk_timer(cx, a[0] as u32, None, a[1], mem),
            trap::HOST_CREATE_MACH_VOUCHER => {
                // (host, recipes, size, voucher *): a voucher port (one that
                // carries nothing, nixvm keeping no voucher attributes).
                let Some(space) = self.darwin_space(cx) else {
                    return kr(kern::FAILURE);
                };
                let port = ipc::Port::new(Some(Kobj::Inert));
                let name = space.lock().unwrap().insert(port.send_right());
                put32(mem, a[3], name)
            }
            trap::MACH_GENERATE_ACTIVITY_ID => {
                // (target, count, u64 *id)
                let id = crate::entropy::u64() >> 8;
                if mem.write_u64(a[2], id).is_err() {
                    return kr(kern::INVALID_ADDRESS);
                }
                ok()
            }
            trap::MACH_VM_ALLOCATE => {
                // (target, mach_vm_address_t *addr, size, flags)
                self.darwin_vm_allocate(cx, a[1], a[2], 0, a[3], 3, vcpu, mem)
            }
            trap::MACH_VM_MAP => {
                // (target, *addr, size, mask, flags, cur_protection)
                self.darwin_vm_allocate(cx, a[1], a[2], a[3], a[4], a[5] & 7, vcpu, mem)
            }
            trap::MACH_VM_DEALLOCATE => {
                if a[2] == 0 {
                    return ok();
                }
                Call::linux(Sysno::Munmap, [a[1], a[2], 0, 0, 0, 0], Post::Mach)
            }
            trap::MACH_VM_PROTECT => {
                // (target, addr, size, set_maximum, new_protection): a
                // maximum isn't kept; the current protection is.
                if a[3] != 0 {
                    return ok();
                }
                Call::linux(Sysno::Mprotect, [a[1], a[2], a[4] & 7, 0, 0, 0], Post::Mach)
            }
            trap::MACH_MSG | trap::MACH_MSG_OVERWRITE | trap::MACH_MSG2 => {
                self.darwin_mach_msg(cx, nr, a, vcpu, mem)
            }
            trap::SEMAPHORE_SIGNAL | trap::SEMAPHORE_SIGNAL_ALL | trap::SEMAPHORE_SIGNAL_THREAD => {
                self.darwin_semaphore(cx, nr, a[0] as u32)
            }
            trap::SEMAPHORE_WAIT => self.darwin_semaphore_wait(cx, a[0] as u32, None),
            trap::SEMAPHORE_TIMEDWAIT => {
                // (semaphore, sec, nsec): relative.
                let ns = u64::from(a[1] as u32) * 1_000_000_000 + u64::from(a[2] as u32);
                self.darwin_semaphore_wait(cx, a[0] as u32, Some(ns))
            }
            trap::SEMAPHORE_WAIT_SIGNAL | trap::SEMAPHORE_TIMEDWAIT_SIGNAL => {
                // (wait, signal[, sec, nsec]): the signal goes first (once:
                // not again when the wait runs again).
                if cx.cur.futex_wait.is_none() && a[1] as u32 != 0 {
                    let r = self.darwin_semaphore(cx, trap::SEMAPHORE_SIGNAL, a[1] as u32);
                    if r.done != Some(kern::SUCCESS as i64) {
                        return r;
                    }
                }
                let t = (nr == trap::SEMAPHORE_TIMEDWAIT_SIGNAL)
                    .then(|| u64::from(a[2] as u32) * 1_000_000_000 + u64::from(a[3] as u32));
                self.darwin_semaphore_wait(cx, a[0] as u32, t)
            }
            _ => {
                self.note_unsupported("Darwin Mach trap", nr);
                kr(kern::FAILURE)
            }
        }
    }

    /// Whether `name` is the caller's own task (its control port).
    fn darwin_names_own_task(&self, cx: &ServiceCtx, name: u32) -> bool {
        self.darwin_space(cx).is_some_and(|s| {
            let port = s.lock().unwrap().send_port(name);
            port.is_some_and(|p| matches!(p.kobj, Some(Kobj::Task(pid)) if pid == cx.cur.tgid))
        })
    }

    /// `task_for_pid` and its kin: a port of process `pid` at `access`,
    /// named in the caller's space at `out`.
    pub(super) fn darwin_task_for_pid(
        &self,
        cx: &ServiceCtx,
        pid: u64,
        access: super::task::Access,
        out: u64,
        mem: &mut GuestMemory,
    ) -> Call {
        let (Some(space), Ok(right)) = (
            self.darwin_space(cx),
            self.darwin_task_port(cx, pid, access),
        ) else {
            return Call::done(kern::FAILURE as i64, Post::Mach);
        };
        let name = space.lock().unwrap().insert(right);
        if mem.write(out, &name.to_le_bytes()).is_err() {
            return Call::done(kern::INVALID_ADDRESS as i64, Post::Mach);
        }
        Call::done(kern::SUCCESS as i64, Post::Mach)
    }

    /// The calling task's port name space.
    #[allow(clippy::unused_self)]
    pub(super) fn darwin_space(
        &self,
        cx: &ServiceCtx,
    ) -> Option<std::sync::Arc<std::sync::Mutex<ipc::Space>>> {
        cx.cur
            .darwin
            .as_ref()
            .map(|d| std::sync::Arc::clone(&d.space))
    }

    /// A port call on the task's space, its `kern_return_t` the result.
    fn darwin_port_op(&self, cx: &ServiceCtx, op: impl FnOnce(&mut ipc::Space) -> u64) -> Call {
        let k = match self.darwin_space(cx) {
            Some(space) => op(&mut space.lock().unwrap()),
            None => kern::FAILURE,
        };
        Call::done(k as i64, Post::Mach)
    }

    /// Arm (`at`, in `mach_absolute_time` units) or cancel the timer port
    /// `name` names; a cancel stores the deadline it had at `result` (if
    /// not 0). Whoever waits on it looks again.
    fn darwin_mk_timer(
        &self,
        cx: &ServiceCtx,
        name: u32,
        at: Option<u64>,
        result: u64,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(port) = self
            .darwin_space(cx)
            .and_then(|s| s.lock().unwrap().receive_port(name))
        else {
            return Call::done(kern::INVALID_NAME as i64, Post::Mach);
        };
        let Some(timer) = &port.timer else {
            return Call::done(kern::INVALID_ARGUMENT as i64, Post::Mach);
        };
        let before = std::mem::replace(&mut *timer.lock().unwrap(), at);
        if at.is_none() && result != 0 {
            let _ = mem.write_u64(result, before.unwrap_or(0));
        }
        // Receivers, kqueues and idle workqueue threads work out their
        // deadlines again.
        self.darwin_wake_port(&port);
        if let Some(d) = cx.cur.darwin.as_ref() {
            let chan = d.state.lock().unwrap().workq.channel();
            self.darwin_wake(chan, i64::from(i32::MAX));
        }
        Call::done(kern::SUCCESS as i64, Post::Mach)
    }

    /// The semaphore `name` names in the caller's space.
    fn darwin_semaphore_of(&self, cx: &ServiceCtx, name: u32) -> Option<Arc<ipc::Semaphore>> {
        self.darwin_space(cx).and_then(|s| {
            let sp = s.lock().unwrap();
            match sp.send_port(name)?.kobj.clone()? {
                Kobj::Semaphore(c) => Some(c),
                _ => None,
            }
        })
    }

    /// `semaphore_signal`, `semaphore_signal_thread` (any thread: one),
    /// `semaphore_signal_all` (every thread waiting) on the semaphore `name`
    /// names.
    pub(super) fn darwin_semaphore(&self, cx: &ServiceCtx, nr: u64, name: u32) -> Call {
        let Some(sem) = self.darwin_semaphore_of(cx, name) else {
            return Call::done(kern::INVALID_ARGUMENT as i64, Post::Mach);
        };
        if nr == trap::SEMAPHORE_SIGNAL_ALL {
            let waiting = self.darwin_waiters(sem.chan);
            if waiting > 0 {
                *sem.count.lock().unwrap() += waiting as i64;
                self.darwin_wake(sem.chan, waiting as i64);
            }
        } else {
            *sem.count.lock().unwrap() += 1;
            self.darwin_wake(sem.chan, 1);
        }
        Call::done(kern::SUCCESS as i64, Post::Mach)
    }

    /// `semaphore_wait`/`semaphore_timedwait` (`timeout` in ns, relative):
    /// take one from the count, waiting until there is one.
    fn darwin_semaphore_wait(&self, cx: &mut ServiceCtx, name: u32, timeout: Option<u64>) -> Call {
        let Some(sem) = self.darwin_semaphore_of(cx, name) else {
            Self::darwin_unpark(cx);
            return Call::done(kern::INVALID_ARGUMENT as i64, Post::Mach);
        };
        let deadline = Self::darwin_deadline(cx, timeout);
        {
            let mut count = sem.count.lock().unwrap();
            if *count > 0 {
                *count -= 1;
                Self::darwin_unpark(cx);
                return Call::done(kern::SUCCESS as i64, Post::Mach);
            }
        }
        if timeout == Some(0) || Self::darwin_expired(deadline) {
            Self::darwin_unpark(cx);
            return Call::done(kern::OPERATION_TIMED_OUT as i64, Post::Mach);
        }
        Self::darwin_park(cx, sem.chan);
        Call::done(kern::SUCCESS as i64, Post::Mach)
    }

    /// `mach_vm_allocate`/`mach_vm_map`: zeroed memory at `*addr_p` (where
    /// the kernel likes, 16 KiB-aligned or as `mask` asks, unless the flags
    /// say fixed).
    #[allow(clippy::too_many_arguments)]
    fn darwin_vm_allocate(
        &self,
        cx: &mut ServiceCtx,
        addr_p: u64,
        size: u64,
        mask: u64,
        flags: u64,
        prot: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        if size == 0 {
            return Call::done(kern::SUCCESS as i64, Post::Mach);
        }
        let fixed = if flags & VM_FLAGS_ANYWHERE != 0 {
            0
        } else {
            let Ok(at) = mem.read_u64(addr_p) else {
                return Call::done(kern::INVALID_ADDRESS as i64, Post::Mach);
            };
            at
        };
        let (at, len) = match self.darwin_vm_place(cx, fixed, size, mask, flags, vcpu, mem) {
            Ok(p) => p,
            Err(k) => return Call::done(k as i64, Post::Mach),
        };
        // MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED over the reservation.
        Call::linux(
            Sysno::Mmap,
            [at, len, prot, 0x32, u64::MAX, 0],
            Post::VmAddress { user: addr_p },
        )
    }

    /// Where a `mach_vm_allocate`/`mach_vm_map` of `size` goes: `fixed`
    /// unless the flags say anywhere (then a reservation, aligned as `mask`
    /// asks). The address and the length (in Darwin pages).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn darwin_vm_place(
        &self,
        cx: &mut ServiceCtx,
        fixed: u64,
        size: u64,
        mask: u64,
        flags: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<(u64, u64), u64> {
        let page = crate::darwin::load::page_size(self.arch);
        let len = size.div_ceil(page) * page;
        if flags & VM_FLAGS_ANYWHERE != 0 {
            let align = (mask.saturating_add(1)).max(page);
            if !align.is_power_of_two() {
                return Err(kern::INVALID_ARGUMENT);
            }
            let at = self
                .darwin_reserve_aligned(cx, len, align, vcpu, mem)
                .map_err(|_| kern::NO_SPACE)?;
            Ok((at, len))
        } else {
            // Without VM_FLAGS_OVERWRITE a fixed allocation mustn't replace
            // a mapping.
            if !mem.range_unmapped(fixed, fixed.saturating_add(len)) && flags & 0x4000 == 0 {
                return Err(kern::NO_SPACE);
            }
            Ok((fixed, len))
        }
    }

    /// `mach_vm_map` (or `_allocate`) done now, for a MIG request: anonymous
    /// zeroed memory, `prot`; its address.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn darwin_vm_map_now(
        &self,
        cx: &mut ServiceCtx,
        fixed: u64,
        size: u64,
        mask: u64,
        flags: u64,
        prot: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<u64, u64> {
        let (at, len) = self.darwin_vm_place(cx, fixed, size, mask, flags, vcpu, mem)?;
        let r = self.dispatch(
            cx,
            Sysno::Mmap,
            super::linux_nr(Sysno::Mmap),
            &[at, len, prot & 7, 0x32, u64::MAX, 0],
            vcpu,
            mem,
        );
        if super::is_err(r) {
            return Err(kern::NO_SPACE);
        }
        Ok(at)
    }

    /// The arm64 platform call whose code is in `x3`.
    pub(super) fn darwin_platform(&self, a: [u64; 8], vcpu: &mut dyn Vcpu) -> Call {
        match a[3] {
            abi::PLATFORM_SET_TSD => {
                if !vcpu.set_tls_ro(a[0]) {
                    self.note_unsupported("Darwin TSD base (TPIDRRO_EL0) on this CPU", 0);
                }
                // The registers come back as they were.
                Call::done(a[0] as i64, Post::Raw)
            }
            abi::PLATFORM_GET_TSD => Call::done(vcpu.tls_ro() as i64, Post::Raw),
            abi::PLATFORM_ICACHE | abi::PLATFORM_DCACHE => {
                vcpu.flush_icache(a[0], a[0].saturating_add(a[1]));
                Call::done(a[0] as i64, Post::Raw)
            }
            code => {
                self.note_unsupported("Darwin platform call", code);
                Call::done(a[0] as i64, Post::Raw)
            }
        }
    }
}
