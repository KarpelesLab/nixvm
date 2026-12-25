//! Workloops: the kqueues `kevent_id` names, by which libdispatch runs its
//! serial queues (each a workloop, its address the workloop's id) and hands
//! a queue between threads (`dispatch_sync`), as XNU's `EVFILT_WORKLOOP`
//! (`bsd/kern/kern_event.c`, `filt_wl*`) has it:
//!
//! - the *thread request* knote (`NOTE_WL_THREAD_REQUEST`, its ident the
//!   workloop's id): attaching or touching it asks for a thread to drain the
//!   queue; a workqueue thread gets it as its one event
//!   (`WQ_FLAG_THREAD_WORKLOOP`, the workloop's id just before the event
//!   list) and is the workloop's *servicer* until it comes back
//!   (`WQOPS_THREAD_WORKLOOP_RETURN`, with the changes it leaves); a request
//!   isn't served while there is a servicer or an *owner* (a thread that
//!   holds the queue in a `dispatch_sync`, `NOTE_WL_DISCOVER_OWNER`);
//! - *sync* knotes (their ident a waiting thread's port): `NOTE_WL_SYNC_WAIT`
//!   blocks the caller until a `NOTE_WL_SYNC_WAKE` of the same knote (which
//!   may come first) or its deletion;
//! - every change may carry a *debounce* (`ext[1]` an address, `ext[2]` a
//!   mask, `ext[3]` the value expected there): a word that moved on fails it
//!   with `ESTALE` (the word's value in `ext[3]`), or skips it silently under
//!   `NOTE_WL_IGNORE_ESTALE`.
//!
//! No priority inheritance or QoS overrides (`NOTE_WL_UPDATE_QOS` is taken
//! and ignored), no sync IPC (`NOTE_WL_SYNC_IPC` answers `ENOENT`, which
//! libdispatch takes as "nothing to do").

use std::collections::HashMap;

use super::kqueue::{Budget, Kev, Layout, Ready};
use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::errno::Errno;
use crate::darwin::abi::errno as derr;
use crate::kernel::futex::FutexKey;
use crate::vcpu::{GuestMemory, Vcpu};

/// `EVFILT_WORKLOOP`.
pub(super) const EVFILT_WORKLOOP: i16 = -17;

mod note {
    pub const THREAD_REQUEST: u32 = 0x1;
    pub const SYNC_WAIT: u32 = 0x4;
    pub const SYNC_WAKE: u32 = 0x8;
    pub const SYNC_IPC: u32 = 0x8000_0000;
    pub const COMMANDS: u32 = 0x8000_000f;
    pub const END_OWNERSHIP: u32 = 0x20;
    pub const DISCOVER_OWNER: u32 = 0x80;
    pub const IGNORE_ESTALE: u32 = 0x100;
    pub const UPDATES: u32 = 0x1f0;
}

mod ev {
    pub const ADD: u16 = 0x1;
    pub const DELETE: u16 = 0x2;
    pub const ENABLE: u16 = 0x4;
    pub const DISABLE: u16 = 0x8;
    pub const CLEAR: u16 = 0x20;
    pub const ERROR: u16 = 0x4000;
}

/// `ext[]` slots: the debounce address, mask and value.
const ADDR: usize = 1;
const MASK: usize = 2;
const VALUE: usize = 3;

/// `ESTALE` (Darwin's number).
const ESTALE: u64 = 70;

/// The bits of a queue's state word that go with its owner's thread port
/// name (`DLOCK_OWNER_MASK` is the rest): XNU takes the name with them set.
const OWNER_FLAGS: u32 = 3;

/// A workloop.
#[derive(Debug, Default)]
pub(super) struct Workloop {
    /// Its thread request knote, and whether it is active (wants a thread).
    request: Option<Kev>,
    active: bool,
    /// A thread is draining it (its port name; `Some(0)` until known).
    pub(super) servicer: Option<u32>,
    /// The thread holding it in a `dispatch_sync` (port name; 0: none).
    owner: u32,
    /// Sync knotes, by ident: their `NOTE_WL_*` command bits.
    sync: HashMap<u64, u32>,
    /// Where sync waiters park.
    chan: Option<FutexKey>,
    /// Its other knotes (`EVFILT_MACHPORT`, timers…): their events go to its
    /// servicer, with the thread request.
    pub(super) kq: super::kqueue::Kq,
}

/// What applying one change did.
enum Applied {
    Done,
    /// The caller waits on this sync knote.
    Wait(u64),
}

impl Workloop {
    /// The knotes it counts as of its process's ([`super::kqueue::Budget`]):
    /// itself, its sync knotes and its other ones.
    pub(super) fn knotes(&self) -> usize {
        1 + self.sync.len() + self.kq.len()
    }

    fn channel(&mut self) -> FutexKey {
        *self.chan.get_or_insert_with(super::wait::channel)
    }

    /// Whether it wants a thread now: its thread request, or an event
    /// (`ready`: what the descriptors it watches are ready for), and nobody
    /// serving or owning it.
    pub(super) fn wants_thread(&self, ready: &Ready) -> bool {
        self.servicer.is_none()
            && self.owner == 0
            && ((self.active && self.request.is_some())
                || self.kq.any(crate::kernel::poll::now_ns(), ready, &|_| true))
    }

    /// What a thread serving it is handed (its thread request, its events);
    /// it serves it from now.
    pub(super) fn take_request(&mut self, ready: &Ready) -> Option<Vec<Kev>> {
        if !self.wants_thread(ready) {
            return None;
        }
        self.servicer = Some(0);
        let mut out = Vec::new();
        if self.active
            && let Some(mut k) = self.request
        {
            k.flags = ev::ADD | ev::ENABLE | ev::CLEAR;
            k.data = 0;
            out.push(k);
        }
        self.active = false;
        let now = crate::kernel::poll::now_ns();
        let room = super::kqueue::WQ_LIST - out.len();
        out.extend(self.kq.harvest(room, now, ready, &|_| true));
        Some(out)
    }

    /// When its next timer is due.
    pub(super) fn next_timer(&self) -> Option<u128> {
        self.kq.next_timer()
    }

    /// The `pthread_priority_t` its thread runs at.
    pub(super) fn priority(&self) -> i32 {
        self.request
            .map(|k| k.qos)
            .filter(|&q| q != 0)
            .unwrap_or(0x8ff)
    }

    /// Apply change `c` for the thread whose port is `me`: what it did, or
    /// its error (with the change as it is to be returned).
    /// A new sync knote is one of the process's `budget`.
    fn apply(
        &mut self,
        id: u64,
        c: &Kev,
        me: u32,
        mem: &GuestMemory,
        wake: &mut bool,
        budget: &mut Budget,
    ) -> Result<Applied, (u64, Kev)> {
        let mut c = *c;
        let cmd = c.fflags & note::COMMANDS;
        if cmd == note::SYNC_IPC {
            return Err((derr::ENOENT, c));
        }
        if !matches!(
            cmd,
            note::THREAD_REQUEST | note::SYNC_WAIT | note::SYNC_WAKE
        ) {
            return Err((derr::EINVAL, c));
        }
        // The debounce: the word, compared with what the change expects
        // (and returned in its place).
        let mut stale = false;
        let mut loaded = None;
        if c.ext[ADDR] != 0 {
            let Ok(v) = mem.read_u64(c.ext[ADDR]) else {
                return Err((derr::EFAULT, c));
            };
            stale = v & c.ext[MASK] != c.ext[VALUE] & c.ext[MASK];
            loaded = Some(v);
            c.ext[VALUE] = v;
        }
        let ignore = c.fflags & note::IGNORE_ESTALE != 0;
        let fail_stale = |c: Kev| -> Result<Applied, (u64, Kev)> {
            if ignore {
                Ok(Applied::Done)
            } else {
                Err((ESTALE, c))
            }
        };
        let is_request = cmd == note::THREAD_REQUEST;
        let exists = if is_request {
            self.request.is_some()
        } else {
            self.sync.contains_key(&c.ident)
        };
        if c.flags & ev::DELETE != 0 {
            if !exists {
                return if c.flags & ev::ADD != 0 {
                    Ok(Applied::Done)
                } else {
                    Err((derr::ENOENT, c))
                };
            }
            if stale {
                return fail_stale(c);
            }
            self.own(&c, loaded, me);
            if is_request {
                self.request = None;
                self.active = false;
            } else if let Some(bits) = self.sync.remove(&c.ident)
                && bits & (note::SYNC_WAIT | note::SYNC_WAKE) == note::SYNC_WAIT
            {
                // A waiter not woken yet is let go.
                *wake = true;
            }
            return Ok(Applied::Done);
        }
        if !exists {
            if c.flags & ev::ADD == 0 {
                return Err((derr::ENOENT, c));
            }
            if is_request != (c.ident == id) {
                return Err((derr::EINVAL, c));
            }
            if !is_request && (c.flags & ev::DISABLE == 0 || c.fflags & note::END_OWNERSHIP != 0) {
                return Err((derr::EINVAL, c));
            }
            if stale {
                return fail_stale(c);
            }
            self.own(&c, loaded, me);
            if is_request {
                self.request = Some(c);
                self.active = true;
                return Ok(Applied::Done);
            }
            // (So many sync knotes a workloop, as a queue has knotes.)
            if self.sync.len() >= Self::SYNC_MOST || !budget.admit() {
                return Err((derr::ENOMEM, c));
            }
            self.sync.insert(c.ident, cmd);
            if cmd == note::SYNC_WAKE {
                *wake = true;
                return Ok(Applied::Done);
            }
            return Ok(Applied::Wait(c.ident));
        }
        // A touch: thread requests update themselves, sync knotes each other.
        if !is_request && (c.flags & (ev::ENABLE | ev::DELETE)) == ev::ENABLE {
            return Err((derr::EINVAL, c));
        }
        if stale {
            return fail_stale(c);
        }
        self.own(&c, loaded, me);
        if is_request {
            if let Some(r) = self.request.as_mut() {
                r.fflags = (r.fflags & !note::UPDATES) | c.fflags;
                r.qos = c.qos;
                r.udata = c.udata;
                r.ext = c.ext;
            }
            self.active = true;
            return Ok(Applied::Done);
        }
        let bits = self.sync.entry(c.ident).or_default();
        *bits |= cmd;
        if cmd == note::SYNC_WAKE {
            *wake = true;
            Ok(Applied::Done)
        } else if *bits & note::SYNC_WAKE != 0 {
            Ok(Applied::Done)
        } else {
            Ok(Applied::Wait(c.ident))
        }
    }

    /// Ownership as change `c` has it (`loaded`: the debounce word), for
    /// the thread whose port is `me`. The word names its owner by its
    /// thread port with the two low bits its own (a lock's flags): threads
    /// are told apart with those bits off.
    fn own(&mut self, c: &Kev, loaded: Option<u64>, me: u32) {
        let mut owner = self.owner;
        if c.fflags & note::DISCOVER_OWNER != 0
            && let Some(v) = loaded
        {
            let name = (v as u32) & !OWNER_FLAGS;
            if name != 0 {
                owner = name;
            }
        }
        if c.fflags & note::END_OWNERSHIP != 0 && owner == me & !OWNER_FLAGS {
            owner = 0;
        }
        if self.servicer.is_some_and(|s| s & !OWNER_FLAGS == owner) {
            owner = 0;
        }
        self.owner = owner;
    }
}

impl Workloop {
    /// The workloops of a process, at most.
    const MOST: usize = 4096;
    /// The sync knotes of a workloop, at most.
    const SYNC_MOST: usize = 4096;
}

impl Kernel {
    /// `kevent_id(id, changelist, nchanges, eventlist, nevents, data_out,
    /// data_available, flags)`: changes to workloop `id`.
    pub(super) fn darwin_kevent_id(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(d) = cx.cur.darwin.as_ref() else {
            return Call::fail(Errno::EINVAL);
        };
        let state = std::sync::Arc::clone(&d.state);
        let me = d.thread_port;
        let id = a[0];
        let (nchanges, events, nevents, flags) = (a[2] as u32, a[3], a[4] as u32, a[7]);
        // Back from a sync wait (the changes were applied: `x2` is 0).
        if nchanges == 0
            && let Some((wid, ident)) = d.wl_wait
            && wid == id
        {
            let mut st = state.lock().unwrap();
            let wl = st.wls.entry(id).or_default();
            let woken = wl.sync.get(&ident).is_none_or(|b| b & note::SYNC_WAKE != 0);
            if woken {
                drop(st);
                if let Some(d) = cx.cur.darwin.as_mut() {
                    d.wl_wait = None;
                }
                Self::darwin_unpark(cx);
                return Call::done(0, Post::Bsd);
            }
            let chan = wl.channel();
            drop(st);
            Self::darwin_park(cx, chan);
            return Call::done(0, Post::Bsd);
        }
        let Some(list) = super::kqueue::read_list(mem, a[1], u64::from(nchanges), Layout::Qos)
        else {
            return Call::fail(Errno::EFAULT);
        };
        if crate::darwin::trace_enabled() {
            for c in &list {
                self.trace_line(format!(
                    "[darwin] pid={} workloop {id:#x} change {c:x?} (flags {flags:#x})",
                    cx.cur.pid
                ));
            }
        }
        let mut errors = Vec::new();
        let mut wait = None;
        let mut wake = false;
        let ports = self.darwin_knote_watches(cx, &list, None);
        let now = crate::kernel::poll::now_ns();
        let chan = {
            let mut guard = state.lock().unwrap();
            let st = &mut *guard;
            let held = st.knotes();
            let mut budget = Budget::new(held, &mut st.knote_charge, Some(&self.memory_quota));
            // A process has so many workloops, ENOMEM past it: each id it
            // made up was one more, kept for as long as it lived.
            if !st.wls.contains_key(&id) && (st.wls.len() >= Workloop::MOST || !budget.admit()) {
                return Call::fail(Errno::ENOMEM);
            }
            let wl = st.wls.entry(id).or_default();
            for (c, port) in list.iter().zip(ports) {
                if c.filter != EVFILT_WORKLOOP {
                    if let Err(e) = wl.kq.apply(c, now, port, &mut budget) {
                        let mut k = *c;
                        k.flags |= ev::ERROR;
                        k.data = e as i64;
                        errors.push(k);
                    }
                    continue;
                }
                match wl.apply(id, c, me, mem, &mut wake, &mut budget) {
                    Ok(Applied::Done) => {}
                    Ok(Applied::Wait(ident)) => wait = Some(ident),
                    Err((e, mut k)) => {
                        k.flags |= ev::ERROR;
                        k.data = e as i64;
                        errors.push(k);
                    }
                }
            }
            wl.channel()
        };
        if wake {
            self.darwin_wake(chan, i64::from(i32::MAX));
        }
        // A thread request may now be served.
        self.darwin_workq_kick(cx, vcpu, mem);
        if !errors.is_empty() {
            Self::darwin_unpark(cx);
            if nevents == 0 {
                let e = errors[0].data as u64;
                return Call::done(-super::kqueue::darwin_to_linux_errno(e), Post::Bsd);
            }
            errors.truncate(nevents as usize);
            if !super::kqueue::write_list(mem, events, &errors, Layout::Qos) {
                return Call::fail(Errno::EFAULT);
            }
            return Call::done(errors.len() as i64, Post::Bsd);
        }
        if let Some(ident) = wait {
            if let Some(d) = cx.cur.darwin.as_mut() {
                d.wl_wait = Some((id, ident));
            }
            // Applied: the wait's re-runs mustn't apply them again.
            super::x86::set_arg(self.arch, vcpu, 2, 0);
            Self::darwin_park(cx, chan);
            return Call::done(0, Post::Bsd);
        }
        Self::darwin_unpark(cx);
        Call::done(0, Post::Bsd)
    }

    /// A workloop's servicer coming back (`WQOPS_THREAD_WORKLOOP_RETURN`):
    /// the `n` changes at `list` it leaves, then it serves it no longer.
    pub(super) fn darwin_workloop_return(
        &self,
        cx: &mut ServiceCtx,
        id: u64,
        list: u64,
        n: u64,
        mem: &mut GuestMemory,
    ) {
        let Some(d) = cx.cur.darwin.as_ref() else {
            return;
        };
        let (state, me) = (std::sync::Arc::clone(&d.state), d.thread_port);
        let changes = if list != 0 && n != 0 {
            super::kqueue::read_list(mem, list, n.min(64), Layout::Qos).unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut wake = false;
        let chan = {
            let mut guard = state.lock().unwrap();
            let st = &mut *guard;
            let held = st.knotes();
            let mut budget = Budget::new(held, &mut st.knote_charge, Some(&self.memory_quota));
            // (The workloop it served: none is made here.)
            let Some(wl) = st.wls.get_mut(&id) else {
                return;
            };
            let now = crate::kernel::poll::now_ns();
            for c in &changes {
                if c.filter == EVFILT_WORKLOOP {
                    let _ = wl.apply(id, c, me, mem, &mut wake, &mut budget);
                } else {
                    let _ = wl.kq.apply(c, now, None, &mut budget);
                }
            }
            wl.servicer = None;
            wl.channel()
        };
        if wake {
            self.darwin_wake(chan, i64::from(i32::MAX));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn change(fflags: u32) -> Kev {
        Kev {
            filter: EVFILT_WORKLOOP,
            fflags,
            ..Kev::default()
        }
    }

    #[test]
    fn a_queues_owner_is_its_thread_whatever_the_locks_flag_bits() {
        // Thread port names end in the generation bits a lock word keeps
        // for itself: 0x203 owns a queue whose word says 0x200, 0x201…
        let me = 0x203;
        let mut wl = Workloop::default();
        wl.own(
            &change(note::THREAD_REQUEST | note::DISCOVER_OWNER),
            Some(0x0060_00a4_0000_0201),
            me,
        );
        assert_eq!(wl.owner, 0x200);
        let ready = Ready::default();
        wl.request = Some(change(note::THREAD_REQUEST));
        wl.active = true;
        assert!(!wl.wants_thread(&ready), "its owner drains it");
        // Another thread's end of ownership isn't this one's.
        wl.own(&change(note::SYNC_WAKE | note::END_OWNERSHIP), None, 0x503);
        assert_eq!(wl.owner, 0x200);
        wl.own(&change(note::SYNC_WAKE | note::END_OWNERSHIP), None, me);
        assert_eq!(wl.owner, 0);
        assert!(
            wl.wants_thread(&ready),
            "nobody has it: a thread is asked for"
        );
        // The thread serving it isn't told to be its owner besides.
        wl.servicer = Some(me);
        wl.own(
            &change(note::THREAD_REQUEST | note::DISCOVER_OWNER),
            Some(0x202),
            me,
        );
        assert_eq!(wl.owner, 0);
    }
}
