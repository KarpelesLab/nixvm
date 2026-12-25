//! The workqueue: libdispatch's thread pool (`workq_open`,
//! `workq_kernreturn`), as XNU's `bsd/pthread/workqueue.c` keeps it, in a
//! simple form.
//!
//! libdispatch asks for threads (`WQOPS_QUEUE_REQTHREADS`: *n* threads at a
//! priority) and the kernel runs them at the entry libpthread registered
//! (`start_wqthread`), each with a stack and a `pthread_t` the kernel
//! allocates; a thread done with its work goes back to the kernel
//! (`WQOPS_THREAD_RETURN`) and is either handed the next request at once (it
//! starts over at the entry, `WQ_FLAG_THREAD_REUSE`) or parks, idle, until
//! one comes. Threads that answer kevents ([`super::kqueue`]) come the same
//! way, with the events on their stack (`WQ_FLAG_THREAD_KEVENT`, and
//! `_EVENT_MANAGER` for libdispatch's manager: its timers and wake-ups).
//!
//! The policy: a request goes to an idle thread if there is one, else to a
//! new thread, up to [`MAX_THREADS`]; past that it waits for a thread to come
//! back. No narrowing, no per-QoS limits, idle threads never time out.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::thread::Start;
use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::errno::Errno;
use crate::kernel::futex::FutexKey;
use crate::vcpu::{GuestMemory, Vcpu};

/// `WQOPS_*`: what `workq_kernreturn` is asked.
mod op {
    pub const THREAD_RETURN: u64 = 0x04;
    pub const QUEUE_NEWSPISUPP: u64 = 0x10;
    pub const QUEUE_REQTHREADS: u64 = 0x20;
    pub const QUEUE_REQTHREADS2: u64 = 0x30;
    pub const THREAD_KEVENT_RETURN: u64 = 0x40;
    pub const SET_EVENT_MANAGER_PRIORITY: u64 = 0x80;
    pub const THREAD_WORKLOOP_RETURN: u64 = 0x100;
    pub const SHOULD_NARROW: u64 = 0x200;
    pub const SETUP_DISPATCH: u64 = 0x400;
}

/// `WQ_FLAG_THREAD_*`: what a thread starting at `start_wqthread` is for.
pub(super) mod flag {
    pub const PRIO_QOS: u64 = 0x4000;
    pub const OVERCOMMIT: u64 = 0x1_0000;
    pub const REUSE: u64 = 0x2_0000;
    pub const NEWSPI: u64 = 0x4_0000;
    pub const KEVENT: u64 = 0x8_0000;
    pub const EVENT_MANAGER: u64 = 0x10_0000;
    pub const TSD_BASE_SET: u64 = 0x20_0000;
    pub const WORKLOOP: u64 = 0x40_0000;
}

/// `pthread_priority_t` bits.
mod pp {
    pub const OVERCOMMIT: u64 = 0x8000_0000;
    pub const EVENT_MANAGER: u64 = 0x0200_0000;
    pub const QOS_MASK: u64 = 0x003f_ff00;
}

/// `THREAD_QOS_LEGACY`: what a request without a QoS class runs at.
const QOS_LEGACY: u64 = 4;

/// The most workqueue threads a process gets (XNU's `kern.wq_max_threads`
/// is 512; a sandbox needs far fewer).
pub(super) const MAX_THREADS: u32 = 64;

/// A workqueue thread's stack (XNU's `PTHREAD_STACK_SIZE`), above a guard
/// page, below its `pthread_t`.
const STACK: u64 = 512 * 1024;
/// Darwin's page: the guard below each stack.
const GUARD: u64 = crate::darwin::load::DARWIN_PAGE;

/// The process's workqueue.
#[derive(Debug, Default)]
pub(super) struct Workq {
    /// Thread requests no thread has taken yet: their upcall flags.
    pending: VecDeque<u64>,
    /// Workqueue threads, and how many of them are parked idle.
    pub(super) threads: u32,
    pub(super) idle: u32,
    /// Where idle threads park, and what is rung when something the
    /// process's kqueues watch happens.
    pub(super) bell: Arc<Bell>,
    /// A thread is the event manager now (one at a time).
    pub(super) manager_busy: bool,
}

impl Workq {
    /// Where idle threads park.
    pub(super) fn channel(&self) -> FutexKey {
        self.bell.chan
    }
}

/// How a process hears that something its workqueue kqueue or a workloop
/// watches has happened — a message on a port, a process gone, a signal, a
/// file changed — whoever made it happen: itself, another process, the
/// kernel.
///
/// Its idle workqueue threads park on [`Bell::chan`], and what a knote
/// watches wakes that channel. But the event may find no idle thread there
/// (a process that has started none yet, or whose threads are all at work),
/// and then it needs a *new* thread, which only a thread of the process
/// itself can make: a thread is a clone of its maker, its stack a mapping
/// its maker asks for. XNU's knote makes the thread request from wherever
/// the event came; here the event leaves the request [owed](Bell::ring),
/// and a thread of the process sleeping in the kernel is sent back through
/// its call's entry, where it [pays](Bell::owes) it
/// ([`Kernel::darwin_enter`], `darwin_workq_kick`). Without this a
/// libdispatch source whose first event came from another process, while
/// its own slept, never fired.
#[derive(Debug)]
pub(in crate::kernel) struct Bell {
    pub(in crate::kernel) chan: FutexKey,
    owed: AtomicBool,
}

impl Default for Bell {
    fn default() -> Self {
        Self {
            chan: super::wait::channel(),
            owed: AtomicBool::new(false),
        }
    }
}

impl Bell {
    /// Something the process watches happened: a thread request is owed.
    pub(in crate::kernel) fn ring(&self) {
        self.owed.store(true, Ordering::Release);
    }

    /// Whether a thread request is owed, taken: the caller makes it.
    pub(super) fn owes(&self) -> bool {
        self.owed.swap(false, Ordering::AcqRel)
    }
}

/// A workqueue thread's own state.
#[derive(Debug, Clone, Copy)]
pub(super) struct WqThread {
    /// Its `pthread_t`, at the top of its stack.
    pub(super) pthread: u64,
    /// The lowest address of its stack (above the guard page).
    pub(super) stack_bottom: u64,
    /// Counted among the idle threads.
    pub(super) idle: bool,
    /// Running as the event manager.
    pub(super) manager: bool,
    /// The workloop it serves, if it does.
    pub(super) workloop: Option<u64>,
}

/// The upcall flags for a request at `priority` (a `pthread_priority_t`).
pub(super) fn request_flags(priority: u64) -> u64 {
    if priority & pp::EVENT_MANAGER != 0 {
        return flag::NEWSPI | flag::KEVENT | flag::EVENT_MANAGER;
    }
    let classes = (priority & pp::QOS_MASK) >> 8;
    let qos = if classes == 0 {
        QOS_LEGACY
    } else {
        u64::from(classes.trailing_zeros()) + 1
    };
    let mut f = flag::NEWSPI | flag::PRIO_QOS | qos.min(6);
    if priority & pp::OVERCOMMIT != 0 {
        f |= flag::OVERCOMMIT;
    }
    f
}

impl Kernel {
    /// `workq_kernreturn(options, item, affinity, prio)`.
    pub(super) fn darwin_workq(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        match a[0] & 0xffff_ffff {
            op::QUEUE_NEWSPISUPP | op::SET_EVENT_MANAGER_PRIORITY | op::SETUP_DISPATCH => {
                Call::done(0, Post::Bsd)
            }
            // Never asked to narrow.
            op::SHOULD_NARROW => Call::done(0, Post::Bsd),
            op::QUEUE_REQTHREADS | op::QUEUE_REQTHREADS2 => {
                let n = (a[2] as u32 as i32).max(0) as u32;
                if n == 0 {
                    return Call::fail(Errno::EINVAL);
                }
                let flags = request_flags(a[3] & 0xffff_ffff);
                self.darwin_workq_request(cx, n, flags, vcpu, mem);
                Call::done(0, Post::Bsd)
            }
            op::THREAD_RETURN | op::THREAD_KEVENT_RETURN | op::THREAD_WORKLOOP_RETURN => {
                // The thread's changes, applied before it goes back: to the
                // workloop it served, or the workqueue kqueue. (Not again
                // when an idle thread's wait runs again: `x1` is cleared.)
                let served = cx
                    .cur
                    .darwin
                    .as_ref()
                    .and_then(|d| d.wq)
                    .and_then(|w| w.workloop);
                match served {
                    Some(id) => self.darwin_workloop_return(cx, id, a[1], a[2], mem),
                    None if a[1] != 0 && a[2] != 0 => {
                        self.darwin_kevent_apply_returned(cx, a[1], a[2], mem);
                    }
                    None => {}
                }
                super::x86::set_arg(self.arch, vcpu, 1, 0);
                self.darwin_workq_return(cx, vcpu, mem)
            }
            other => {
                self.note_unsupported("Darwin workq_kernreturn op", other);
                Call::fail(Errno::EINVAL)
            }
        }
    }

    /// `n` more thread requests with upcall `flags`: to idle threads first,
    /// then to new ones.
    pub(super) fn darwin_workq_request(
        &self,
        cx: &mut ServiceCtx,
        n: u32,
        flags: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) {
        let Some(state) = cx
            .cur
            .darwin
            .as_ref()
            .map(|d| std::sync::Arc::clone(&d.state))
        else {
            return;
        };
        // How many new threads to start, each taking a request now.
        let (wake, chan, new) = {
            let mut st = state.lock().unwrap();
            let wq = &mut st.workq;
            // No more requests waiting than a process may have threads
            // many times over: one call asked for up to 2^31 of them, each
            // an entry here until a thread took it. (What is over is let
            // go: a request is a hint, made again while there is work.)
            const PENDING_MOST: usize = 4096;
            let room = PENDING_MOST.saturating_sub(wq.pending.len());
            for _ in 0..(n as usize).min(room) {
                wq.pending.push_back(flags);
            }
            let spare = MAX_THREADS.saturating_sub(wq.threads);
            let unserved = (wq.pending.len() as u32).saturating_sub(wq.idle);
            let new = unserved.min(spare);
            let mut take = Vec::new();
            for _ in 0..new {
                take.extend(wq.pending.pop_front());
            }
            wq.threads += take.len() as u32;
            let wake = wq.pending.len().min(wq.idle as usize);
            (wake, wq.channel(), take)
        };
        if wake > 0 {
            self.darwin_wake(chan, wake as i64);
        }
        for flags in new {
            let d = super::kqueue::Delivery {
                flags,
                events: Vec::new(),
                workloop: None,
            };
            if self.darwin_wq_thread(cx, &d, vcpu, mem).is_err() {
                state.lock().unwrap().workq.threads -= 1;
                self.note_unsupported("Darwin workqueue thread that couldn't start", flags);
            }
        }
    }

    /// Start a new workqueue thread: its stack and `pthread_t`, then the
    /// thread, at `start_wqthread` with what it is handed (the event
    /// manager's role, a workloop to serve, events on its stack).
    pub(super) fn darwin_wq_thread(
        &self,
        cx: &mut ServiceCtx,
        d: &super::kqueue::Delivery,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<(), i64> {
        let einval = crate::kernel::err(Errno::EINVAL);
        // A new thread is a `clone`, the embedder's policy's to refuse.
        self.darwin_policy(cx, &[crate::abi::arch::Sysno::Clone], mem)?;
        let flags = d.flags;
        let reg = cx
            .cur
            .darwin
            .as_ref()
            .and_then(|d| d.state.lock().unwrap().pthread)
            .ok_or(einval)?;
        let page = crate::darwin::load::page_size(self.arch);
        let size = GUARD + STACK + reg.size.div_ceil(page) * page;
        // VM_FLAGS_ANYWHERE, read/write.
        let at = self
            .darwin_vm_map_now(cx, 0, size, 0, 1, 3, vcpu, mem)
            .map_err(|_| crate::kernel::err(Errno::ENOMEM))?;
        let _ = self.dispatch(
            cx,
            crate::abi::arch::Sysno::Mprotect,
            super::linux_nr(crate::abi::arch::Sysno::Mprotect),
            &[at, GUARD, 0, 0, 0, 0],
            vcpu,
            mem,
        );
        let wq = WqThread {
            pthread: at + GUARD + STACK,
            stack_bottom: at + GUARD,
            idle: false,
            manager: flags & flag::EVENT_MANAGER != 0,
            workloop: d.workloop,
        };
        let (list, n) = d.write(wq.pthread, mem).ok_or(einval)?;
        let start = upcall(self.arch, &reg, &wq, flags | flag::TSD_BASE_SET, list, n);
        let mut sh = self.shared.lock().unwrap();
        let (tid, port) = self.darwin_new_thread(&mut sh, cx, &start, vcpu, mem)?;
        if let Some(d) = sh
            .procs
            .iter_mut()
            .flatten()
            .find(|p| p.info.pid == tid)
            .and_then(|p| p.info.darwin.as_mut())
        {
            d.wq = Some(wq);
        }
        drop(sh);
        if let Some(id) = wq.workloop
            && let Some(t) = cx.cur.darwin.as_ref()
            && let Some(wl) = t.state.lock().unwrap().wls.get_mut(&id)
        {
            wl.servicer = Some(port);
        }
        Ok(())
    }

    /// A workqueue thread back from its work: the next request at once, or
    /// park until there is one.
    fn darwin_workq_return(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(d) = cx.cur.darwin.as_ref() else {
            return Call::fail(Errno::EINVAL);
        };
        let (Some(mut wq), state) = (d.wq, std::sync::Arc::clone(&d.state)) else {
            // Not a workqueue thread.
            return Call::fail(Errno::EINVAL);
        };
        // Back from managing events: another thread may now; from serving
        // a workloop: it's free for another.
        if wq.manager {
            wq.manager = false;
            state.lock().unwrap().workq.manager_busy = false;
        }
        if let Some(id) = wq.workloop.take()
            && let Some(wl) = state.lock().unwrap().wls.get_mut(&id)
        {
            wl.servicer = None;
        }
        // Kevents ready for a thread come first ([`super::kqueue`]).
        let next = {
            let mut st = state.lock().unwrap();
            let reg = st.pthread;
            let found = match self.darwin_kevent_for_thread(&mut st, cx, &mut wq, mem) {
                Some(k) => Some(k),
                None => st.workq.pending.pop_front().map(|f| (f, 0, 0)),
            };
            if found.is_some() {
                if wq.idle {
                    wq.idle = false;
                    st.workq.idle -= 1;
                }
                // The last idle thread goes to work: nobody is left to take
                // what else is ready (another workloop's events: XNU gives
                // each its own thread), to wake for the next timer or to
                // look at the descriptors again. The next thread in the
                // kernel sees to it.
                if st.workq.idle == 0 {
                    st.workq.bell.ring();
                }
            } else if !wq.idle {
                wq.idle = true;
                st.workq.idle += 1;
            }
            found.map(|f| (reg, f))
        };
        let deadline = Self::darwin_kevent_deadline(&state.lock().unwrap());
        if let Some(d) = cx.cur.darwin.as_mut() {
            d.wq = Some(wq);
        }
        match next {
            Some((Some(reg), (flags, list, n))) => {
                Self::darwin_unpark(cx);
                let start = upcall(self.arch, &reg, &wq, flags | flag::REUSE, list, n);
                let port = cx.cur.darwin.as_ref().map_or(0, |d| d.thread_port);
                start.apply(vcpu, port);
                Call::done(0, Post::Redirect)
            }
            Some((None, _)) => Call::fail(Errno::EINVAL),
            None => {
                let chan = state.lock().unwrap().workq.channel();
                // (With no timer left there is no deadline either: the one
                // of an earlier park, kept, would be a time already past.)
                let now = crate::kernel::poll::now_ns();
                cx.cur.wake_deadline = idle_until(deadline, now);
                Self::darwin_park(cx, chan);
                Call::done(0, Post::Bsd)
            }
        }
    }
}

/// How long an idle thread waits before it looks again at a timer that is
/// due and wasn't handed to it.
const RETRY_NS: u128 = 10_000_000;

/// Until when an idle thread that was handed nothing waits, its kqueues'
/// next timer being due at `timer` (`None`: no timer, until it is woken).
/// A timer already due is another's to take (its workloop has its thread
/// or its owner, the manager is at work): soon, not at once. A deadline in
/// the past has the scheduler run the thread's call again and again, ahead
/// of the threads that have work to do — a process whose workqueue threads
/// had once waited for a timer stood still for tens of seconds.
fn idle_until(timer: Option<u128>, now: u128) -> Option<u128> {
    timer.map(|at| at.max(now + RETRY_NS))
}

/// Where a workqueue thread starts, for a request with upcall `flags` (and
/// `n` kevents at `events`): `start_wqthread(self, kport, stacklowaddr,
/// keventlist, flags, nkevents)`, on the stack below its `pthread_t` (or
/// below the events, when they are on it).
fn upcall(
    arch: crate::abi::Arch,
    reg: &super::thread::Pthread,
    wq: &WqThread,
    flags: u64,
    events: u64,
    n: u64,
) -> Start {
    // Below the events and a workloop's id just before them.
    let top = if events != 0 { events - 8 } else { wq.pthread };
    Start {
        arch,
        pc: reg.wqthread,
        sp: top & !15,
        regs: [wq.pthread, 0, wq.stack_bottom, events, flags, n],
        tsd: wq.pthread + reg.tsd_offset,
        thread_self: reg.thread_self_offset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_idle_thread_never_waits_for_a_time_already_past() {
        let now = 5_000_000_000;
        assert_eq!(
            idle_until(Some(now + 1_000_000_000), now),
            Some(now + 1_000_000_000)
        );
        // Due and not handed out: it is somebody else's.
        assert_eq!(idle_until(Some(now - 1), now), Some(now + RETRY_NS));
        assert_eq!(idle_until(Some(0), now), Some(now + RETRY_NS));
        // No timer: no deadline, whatever an earlier wait had.
        assert_eq!(idle_until(None, now), None);
    }

    #[test]
    fn requests_carry_their_qos_class() {
        // QOS_CLASS_DEFAULT (thread QoS 4, the 0x800 bit), overcommit.
        assert_eq!(
            request_flags(0x8000_08ff),
            flag::NEWSPI | flag::PRIO_QOS | flag::OVERCOMMIT | 4
        );
        // QOS_CLASS_USER_INITIATED (5).
        assert_eq!(request_flags(0x10ff), flag::NEWSPI | flag::PRIO_QOS | 5);
        // No class: legacy.
        assert_eq!(request_flags(0), flag::NEWSPI | flag::PRIO_QOS | 4);
        assert_eq!(
            request_flags(pp::EVENT_MANAGER),
            flag::NEWSPI | flag::KEVENT | flag::EVENT_MANAGER
        );
    }
}
