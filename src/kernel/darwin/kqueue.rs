//! kqueues: `kqueue`, `kevent`, `kevent64`, `kevent_qos`, and the process's
//! workqueue kqueue, whose events go to workqueue threads ([`super::workq`]).
//!
//! A kqueue is kept here, per process: its knotes (an `(ident, filter)` each)
//! with their state. The filters:
//!
//! - `EVFILT_USER`: triggered by `NOTE_TRIGGER`, its flags combined by the
//!   `NOTE_FF*` operations;
//! - `EVFILT_TIMER`: relative (milliseconds, or `NOTE_SECONDS`/`USECONDS`/
//!   `NSECONDS`/`MACHTIME`) or absolute (`NOTE_ABSOLUTE`: `mach_absolute_time`
//!   with `NOTE_MACHTIME`, the wall clock otherwise), periodic unless
//!   `EV_ONESHOT`; `data` is how many times it fired;
//! - `EVFILT_READ`/`EVFILT_WRITE` on a descriptor: what `poll` says of it;
//! - `EVFILT_PROC`: `NOTE_FORK`, `NOTE_EXEC` and `NOTE_EXIT` (with `NOTE_EXITSTATUS`, the wait status in
//!   `data`) when the process ends — `EV_EOF`, and the knote goes;
//! - `EVFILT_SIGNAL`: each signal sent to the process (caught, ignored or
//!   blocked), `data` how many since the last event;
//! - `EVFILT_VNODE`: what happens to the file or directory a descriptor is
//!   open on (`NOTE_WRITE`, `EXTEND`, `ATTRIB`, `LINK`, `DELETE`, `RENAME`),
//!   through the kernel's change notifications (`kernel::fsnotify`).
//!
//! Waiters are woken when what a knote watches happens (a message on its
//! port, the process forking, exec'ing or ending, a signal, a change to the
//! file); only descriptors' readiness is looked at again every 10 ms.
//!
//! `EV_ADD`/`EV_DELETE`/`EV_ENABLE`/`EV_DISABLE`/`EV_ONESHOT`/`EV_CLEAR`/
//! `EV_DISPATCH`/`EV_RECEIPT` and error events behave as XNU's. A kqueue
//! descriptor is a Linux eventfd standing in for it (so `close`, `dup` and
//! `fork` have something to act on), the kqueue itself known by the
//! descriptor's number.
//!
//! A `kevent` that waits parks ([`super::wait`]) until another thread's
//! `NOTE_TRIGGER` wakes it, the next timer is due, its timeout passes, or the
//! scheduler has parked tasks look again (a descriptor that became ready is
//! seen then).
//!
//! The workqueue kqueue (`kevent_qos(-1, …, KEVENT_FLAG_WORKQ)`) is
//! libdispatch's: its events are handed to workqueue threads, on their stack,
//! as XNU does (`WQ_FLAG_THREAD_KEVENT`): those registered at the event
//! manager's priority to one manager thread at a time
//! (`WQ_FLAG_THREAD_EVENT_MANAGER`), the others to a thread at their QoS. An
//! idle workqueue thread parks until the next timer.

use std::collections::HashMap;

use super::workloop::Workloop;
use super::workq::{self, WqThread, flag};
use super::{Call, Kernel, Post, ProcState, ServiceCtx};
use crate::abi::errno::Errno;
use crate::darwin::abi::errno as derr;
use crate::kernel::futex::FutexKey;
use crate::kernel::net::darwin::State as SockState;
use crate::kernel::poll;
use crate::vcpu::{GuestMemory, Vcpu};

/// `EVFILT_*`.
mod filt {
    pub const READ: i16 = -1;
    pub const WRITE: i16 = -2;
    pub const TIMER: i16 = -7;
    pub const MACHPORT: i16 = -8;
    pub const USER: i16 = -10;
    pub const PROC: i16 = -5;
    pub const SIGNAL: i16 = -6;
    pub const VNODE: i16 = -4;
    /// Filters taken but never firing: `EVFILT_FS`, `_VM`, `_MEMORYSTATUS`
    /// (libdispatch's memory-pressure source), `_EXCEPT`.
    pub const INERT: [i16; 4] = [-9, -12, -14, -15];
}

/// `EV_*`.
mod ev {
    pub const ADD: u16 = 0x1;
    pub const DELETE: u16 = 0x2;
    pub const ENABLE: u16 = 0x4;
    pub const DISABLE: u16 = 0x8;
    pub const ONESHOT: u16 = 0x10;
    pub const CLEAR: u16 = 0x20;
    pub const RECEIPT: u16 = 0x40;
    pub const DISPATCH: u16 = 0x80;
    pub const UDATA_SPECIFIC: u16 = 0x100;
    pub const ERROR: u16 = 0x4000;
    pub const EOF: u16 = 0x8000;
    /// What a knote keeps of the flags it was added with.
    pub const KEPT: u16 = ONESHOT | CLEAR | DISPATCH | UDATA_SPECIFIC;
}

/// `NOTE_*`.
mod note {
    /// `EVFILT_READ`/`EVFILT_WRITE` on a socket: the knote's `data` is its
    /// low-water mark.
    pub const LOWAT: u32 = 0x0000_0001;
    pub const TRIGGER: u32 = 0x0100_0000;
    pub const FFAND: u32 = 0x4000_0000;
    pub const FFOR: u32 = 0x8000_0000;
    pub const FFCOPY: u32 = 0xc000_0000;
    pub const FFCTRLMASK: u32 = 0xc000_0000;
    pub const FFLAGSMASK: u32 = 0x00ff_ffff;
    pub const SECONDS: u32 = 0x1;
    pub const USECONDS: u32 = 0x2;
    pub const NSECONDS: u32 = 0x4;
    pub const ABSOLUTE: u32 = 0x8;
    pub const MACHTIME: u32 = 0x100;
    /// `EVFILT_PROC`'s.
    pub const EXIT: u32 = 0x8000_0000;
    pub const FORK: u32 = 0x4000_0000;
    pub const EXEC: u32 = 0x2000_0000;
    pub const EXITSTATUS: u32 = 0x0400_0000;
}

/// `KEVENT_FLAG_*`.
mod kf {
    pub const IMMEDIATE: u64 = 0x1;
    pub const ERROR_EVENTS: u64 = 0x2;
    pub const WORKQ: u64 = 0x20;
}

/// `POLLIN`, `POLLOUT`, `POLLERR`, `POLLHUP`, `POLLNVAL`.
const POLLIN: u32 = 0x1;
const POLLOUT: u32 = 0x4;
const POLLERR: u32 = 0x8;
const POLLHUP: u32 = 0x10;
const POLLNVAL: u32 = 0x20;

/// How many events a workqueue thread is handed at once
/// (`WQ_KEVENT_LIST_LEN`).
pub(super) const WQ_LIST: usize = 16;

/// `_PTHREAD_PRIORITY_EVENT_MANAGER_FLAG`.
const PP_EVENT_MANAGER: i32 = 0x0200_0000;

/// The kevent structure a call uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Layout {
    /// `struct kevent` (`kevent`): 32 bytes.
    Kevent,
    /// `struct kevent64_s` (`kevent64`): 48 bytes.
    Kevent64,
    /// `struct kevent_qos_s` (`kevent_qos`, `kevent_id`, workqueue
    /// threads): 72 bytes.
    Qos,
}

/// An event, in any of the layouts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Kev {
    pub(super) ident: u64,
    pub(super) filter: i16,
    pub(super) flags: u16,
    pub(super) fflags: u32,
    pub(super) data: i64,
    pub(super) udata: u64,
    pub(super) qos: i32,
    pub(super) ext: [u64; 4],
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}

impl Layout {
    pub(super) const fn size(self) -> usize {
        match self {
            Self::Kevent => 32,
            Self::Kevent64 => 48,
            Self::Qos => 72,
        }
    }

    fn read(self, b: &[u8]) -> Kev {
        let mut k = Kev {
            ident: u64_at(b, 0),
            filter: u16_at(b, 8) as i16,
            flags: u16_at(b, 10),
            ..Kev::default()
        };
        match self {
            Self::Kevent => {
                k.fflags = u32_at(b, 12);
                k.data = u64_at(b, 16) as i64;
                k.udata = u64_at(b, 24);
            }
            Self::Kevent64 => {
                k.fflags = u32_at(b, 12);
                k.data = u64_at(b, 16) as i64;
                k.udata = u64_at(b, 24);
                k.ext[0] = u64_at(b, 32);
                k.ext[1] = u64_at(b, 40);
            }
            Self::Qos => {
                k.qos = u32_at(b, 12) as i32;
                k.udata = u64_at(b, 16);
                k.fflags = u32_at(b, 24);
                k.data = u64_at(b, 32) as i64;
                for (i, e) in k.ext.iter_mut().enumerate() {
                    *e = u64_at(b, 40 + i * 8);
                }
            }
        }
        k
    }

    pub(super) fn write(self, k: &Kev) -> Vec<u8> {
        let mut b = vec![0u8; self.size()];
        b[0..8].copy_from_slice(&k.ident.to_le_bytes());
        b[8..10].copy_from_slice(&k.filter.to_le_bytes());
        b[10..12].copy_from_slice(&k.flags.to_le_bytes());
        match self {
            Self::Kevent | Self::Kevent64 => {
                b[12..16].copy_from_slice(&k.fflags.to_le_bytes());
                b[16..24].copy_from_slice(&k.data.to_le_bytes());
                b[24..32].copy_from_slice(&k.udata.to_le_bytes());
                if self == Self::Kevent64 {
                    b[32..40].copy_from_slice(&k.ext[0].to_le_bytes());
                    b[40..48].copy_from_slice(&k.ext[1].to_le_bytes());
                }
            }
            Self::Qos => {
                b[12..16].copy_from_slice(&k.qos.to_le_bytes());
                b[16..24].copy_from_slice(&k.udata.to_le_bytes());
                b[24..28].copy_from_slice(&k.fflags.to_le_bytes());
                b[32..40].copy_from_slice(&k.data.to_le_bytes());
                for (i, e) in k.ext.iter().enumerate() {
                    b[40 + i * 8..48 + i * 8].copy_from_slice(&e.to_le_bytes());
                }
            }
        }
        b
    }
}

/// What the descriptors knotes watch are ready for.
#[derive(Debug, Default)]
pub(super) struct Ready {
    /// Each descriptor's poll bits.
    bits: HashMap<i32, u32>,
    /// A socket's counts besides: XNU's socket filters report bytes and
    /// room, not just readiness.
    socks: HashMap<i32, SockState>,
}

impl Ready {
    fn bits(&self, fd: u64) -> u32 {
        self.bits.get(&(fd as i32)).copied().unwrap_or(0)
    }

    /// What a socket's `EVFILT_READ` (or, `write`, `EVFILT_WRITE`) knote
    /// `k` reports now, as XNU's `filt_soread`/`filt_sowrite`: whether it
    /// fires, its `data`, and whether the stream has ended (`EV_EOF`, with
    /// the pending error in `fflags`). `None`: not a socket.
    ///
    /// It fires for a waiting connection (a listener's `data` counts
    /// them), for the end of the stream or an error, and for bytes (or
    /// room) at or above the low-water mark — one byte, or the knote's
    /// `NOTE_LOWAT`. With `EV_CLEAR` it fires once per change of what it
    /// reports, not while the same state lasts.
    fn sock(&self, k: &Knote, write: bool) -> Option<SockEvent> {
        let s = self.socks.get(&(k.ident as i32))?;
        let low = if k.fflags & note::LOWAT != 0 && k.data > 0 {
            k.data as u64
        } else {
            1
        };
        let mut e = if write {
            SockEvent {
                data: s.space,
                eof: s.write_eof,
                error: s.error,
                edge: s.edge,
                fires: s.write_eof || s.error != 0 || (s.can_write && s.space >= low),
            }
        } else {
            SockEvent {
                data: s.readable,
                eof: s.read_eof && !s.listening,
                error: s.error,
                edge: s.edge,
                fires: if s.listening {
                    s.readable > 0
                } else {
                    s.read_eof || s.error != 0 || s.readable >= low
                },
            }
        };
        if k.flags & ev::CLEAR != 0 && k.last == Some((e.data, e.eof, e.edge)) {
            e.fires = false;
        }
        Some(e)
    }
}

/// A socket knote's report ([`Ready::sock`]).
#[derive(Debug, Clone, Copy)]
struct SockEvent {
    fires: bool,
    data: u64,
    eof: bool,
    /// The pending error (a Linux errno).
    error: i32,
    /// The socket's arrival count, for `EV_CLEAR`.
    edge: u64,
}

/// A registered event source.
#[derive(Debug, Clone)]
struct Knote {
    ident: u64,
    filter: i16,
    udata: u64,
    qos: i32,
    /// The flags it keeps ([`ev::KEPT`]), plus `EV_ADD` as XNU reports it.
    flags: u16,
    /// `EVFILT_USER`'s flags; a timer's unit and mode.
    fflags: u32,
    data: i64,
    ext: [u64; 4],
    enabled: bool,
    /// `EVFILT_USER`: triggered.
    triggered: bool,
    /// `EVFILT_TIMER`: when it is next due (in [`poll::now_ns`] time), and
    /// its period if it repeats.
    due: Option<u128>,
    period: Option<u128>,
    /// What it watches beyond itself: `EVFILT_MACHPORT`'s port (whose
    /// receive right the ident names; `None`: a name nixvm can't watch),
    /// `EVFILT_PROC`'s process, `EVFILT_SIGNAL`'s counts.
    watch: Option<Watch>,
    /// `EVFILT_SIGNAL`: the count last reported; `EVFILT_PROC`: the forks
    /// and execs.
    seen: u32,
    seen_exec: u32,
    /// A socket's `EV_CLEAR` knote: what it last reported (`data`, the end
    /// of the stream, the arrival count).
    last: Option<(u64, bool, u64)>,
}

/// What a knote watches outside its kqueue.
#[derive(Debug, Clone)]
pub(super) enum Watch {
    Port(super::ipc::Source),
    Proc(std::sync::Arc<super::ProcWatch>),
    Signals(std::sync::Arc<super::SigCounts>),
    Vnode(std::sync::Arc<crate::kernel::fsnotify::NodeWatch>),
}

/// `MACH_RCV_MSG`, in an `EVFILT_MACHPORT` knote's flags: receive the
/// message with the event.
const MACH_RCV_MSG: u32 = 0x2;
/// `MACH_RCV_TOO_LARGE`: what an `EVFILT_MACHPORT` event says instead of
/// carrying the message (its size in `ext[1]`, the port in `data`), so the
/// thread receives it itself — what libdispatch does for a message too
/// large for the event's buffer.
const MACH_RCV_TOO_LARGE: u32 = 0x1000_4004;

/// A kqueue.
#[derive(Debug, Default)]
pub(super) struct Kq {
    notes: Vec<Knote>,
    /// Where `kevent` callers park.
    chan: Option<FutexKey>,
}

/// A timer's unit, in nanoseconds.
fn timer_unit(fflags: u32) -> u128 {
    if fflags & note::SECONDS != 0 {
        1_000_000_000
    } else if fflags & note::USECONDS != 0 {
        1_000
    } else if fflags & (note::NSECONDS | note::MACHTIME) != 0 {
        1
    } else {
        1_000_000
    }
}

/// Arm timer `k` for `data` (in its unit) from `now`.
fn arm_timer(k: &mut Knote, data: i64, now: u128) {
    let unit = timer_unit(k.fflags);
    let n = u128::from(data.max(0) as u64) * unit;
    if k.fflags & note::ABSOLUTE != 0 {
        k.due = Some(if k.fflags & note::MACHTIME != 0 {
            let mono = crate::clock::now_monotonic().as_nanos();
            (now + n).saturating_sub(mono)
        } else {
            n
        });
        k.period = None;
    } else {
        k.due = Some(now + n);
        k.period = (k.flags & ev::ONESHOT == 0 && n > 0).then_some(n);
    }
}

/// What a process's knotes (its kqueues', its workloops' and the
/// workloops themselves) hold of the VM's memory limit, and how many more
/// it may have: one change list's worth of additions, each admitted or
/// refused (`ENOMEM`) as it comes.
pub(super) struct Budget<'a> {
    held: usize,
    charge: &'a mut super::ipc::Charge,
    quota: Option<&'a std::sync::Arc<crate::limits::Quota>>,
}

impl<'a> Budget<'a> {
    /// The knotes of a process, at most.
    pub(super) const MOST: usize = 1 << 16;
    /// What one is counted as of the memory limit.
    const COST: u64 = 256;

    /// The budget of a process holding `held` knotes, charged to `charge`
    /// (of `quota`, if there is one).
    pub(super) fn new(
        held: usize,
        charge: &'a mut super::ipc::Charge,
        quota: Option<&'a std::sync::Arc<crate::limits::Quota>>,
    ) -> Self {
        // What was removed since is given back (what was added, held).
        let _ = charge.resize(quota, held as u64 * Self::COST);
        Self {
            held,
            charge,
            quota,
        }
    }

    /// One more knote, if the process may have it.
    pub(super) fn admit(&mut self) -> bool {
        if self.held >= Self::MOST
            || !self
                .charge
                .resize(self.quota, (self.held as u64 + 1) * Self::COST)
        {
            return false;
        }
        self.held += 1;
        true
    }
}

impl ProcState {
    /// How many knotes the process holds (a workloop counting as one).
    pub(super) fn knotes(&self) -> usize {
        let kqs: usize = self.kqs.values().map(Kq::len).sum();
        let wls: usize = self.wls.values().map(Workloop::knotes).sum();
        kqs + self.wkq.len() + wls
    }

    /// The descriptors the workqueue kqueue and the workloops watch.
    fn workq_fds(&self) -> Vec<i32> {
        let mut fds = self.wkq.fds();
        for wl in self.wls.values() {
            fds.extend(wl.kq.fds());
        }
        fds
    }
}

impl super::Task {
    /// A reused descriptor number must not inherit a kqueue or its watches.
    pub(in crate::kernel) fn fd_closed(&self, fd: i32) {
        let mut state = self.state.lock().unwrap();
        state.kqs.remove(&fd);
        for q in state.kqs.values_mut() {
            q.forget_fd(fd);
        }
        state.wkq.forget_fd(fd);
        for wl in state.wls.values_mut() {
            wl.kq.forget_fd(fd);
        }
    }
}

impl Kq {
    /// The knotes of a queue, at most.
    const NOTES_MOST: usize = 1 << 16;

    /// How many knotes it holds.
    pub(super) fn len(&self) -> usize {
        self.notes.len()
    }

    fn forget_fd(&mut self, fd: i32) {
        self.notes.retain(|k| {
            k.ident != fd as u64 || !matches!(k.filter, filt::READ | filt::WRITE | filt::VNODE)
        });
    }

    /// Where this kqueue's waiters park.
    pub(super) fn channel(&mut self) -> FutexKey {
        *self.chan.get_or_insert_with(super::wait::channel)
    }

    fn find(&self, c: &Kev) -> Option<usize> {
        self.notes.iter().position(|k| {
            k.ident == c.ident
                && k.filter == c.filter
                && (c.flags & ev::UDATA_SPECIFIC == 0 || k.udata == c.udata)
        })
    }

    /// Apply change `c` (`watch`: what an `EVFILT_MACHPORT`, `_PROC` or
    /// `_SIGNAL` change's ident names): an error (Darwin's number) if it
    /// fails.
    /// A new knote is one of the process's `budget`.
    pub(super) fn apply(
        &mut self,
        c: &Kev,
        now: u128,
        watch: Option<Watch>,
        budget: &mut Budget,
    ) -> Result<(), u64> {
        if !matches!(
            c.filter,
            filt::READ
                | filt::WRITE
                | filt::TIMER
                | filt::USER
                | filt::MACHPORT
                | filt::PROC
                | filt::SIGNAL
                | filt::VNODE
        ) && !filt::INERT.contains(&c.filter)
        {
            return Err(if c.filter < 0 && c.filter >= -17 {
                derr::ENOTSUP
            } else {
                derr::EINVAL
            });
        }
        let at = self.find(c);
        // A process that isn't there (or isn't a Darwin one) can't be
        // watched.
        if c.filter == filt::PROC && c.flags & ev::ADD != 0 && at.is_none() && watch.is_none() {
            return Err(derr::ESRCH);
        }
        if c.filter == filt::VNODE && c.flags & ev::ADD != 0 && watch.is_none() {
            return Err(derr::EBADF);
        }
        if c.flags & ev::DELETE != 0 {
            return match at {
                Some(i) => {
                    self.notes.remove(i);
                    Ok(())
                }
                None => Err(derr::ENOENT),
            };
        }
        let i = match at {
            Some(i) => i,
            // A queue holds so many knotes, and past it an add is the
            // ENOMEM of an allocation that fails: each `EVFILT_USER` or
            // `EVFILT_TIMER` ident a process made up was one more, kept
            // and searched for as long as the queue lived.
            None if c.flags & ev::ADD != 0
                && (self.notes.len() >= Self::NOTES_MOST || !budget.admit()) =>
            {
                return Err(derr::ENOMEM);
            }
            None if c.flags & ev::ADD != 0 => {
                self.notes.push(Knote {
                    ident: c.ident,
                    filter: c.filter,
                    udata: c.udata,
                    qos: c.qos,
                    flags: ev::ADD,
                    fflags: 0,
                    data: 0,
                    ext: c.ext,
                    enabled: true,
                    triggered: false,
                    due: None,
                    period: None,
                    watch: None,
                    seen: 0,
                    seen_exec: 0,
                    last: None,
                });
                self.notes.len() - 1
            }
            None => return Err(derr::ENOENT),
        };
        let k = &mut self.notes[i];
        if c.flags & ev::ADD != 0 {
            k.flags = ev::ADD | (c.flags & ev::KEPT);
            k.udata = c.udata;
            k.qos = c.qos;
            k.ext = c.ext;
            k.enabled = true;
        }
        if c.flags & ev::ENABLE != 0 {
            k.enabled = true;
        }
        if c.flags & ev::DISABLE != 0 {
            k.enabled = false;
        }
        match c.filter {
            filt::USER => {
                let f = c.fflags & note::FFLAGSMASK;
                k.fflags = match c.fflags & note::FFCTRLMASK {
                    note::FFAND => k.fflags & f,
                    note::FFOR => k.fflags | f,
                    note::FFCOPY => f,
                    _ => k.fflags,
                };
                if c.flags & ev::ADD != 0 || c.fflags & note::FFCTRLMASK != 0 {
                    k.data = c.data;
                }
                if c.fflags & note::TRIGGER != 0 {
                    k.triggered = true;
                }
            }
            filt::TIMER if c.flags & ev::ADD != 0 => {
                k.fflags = c.fflags;
                arm_timer(k, c.data, now);
            }
            // A socket's low-water mark (`NOTE_LOWAT`); a knote added
            // again reports afresh.
            filt::READ | filt::WRITE if c.flags & ev::ADD != 0 => {
                k.fflags = c.fflags;
                k.data = c.data;
                k.last = None;
            }
            filt::VNODE if c.flags & ev::ADD != 0 => {
                k.fflags = c.fflags;
                // Re-adding a knote updates its mask. Keep pending events.
                if k.watch.is_none() {
                    k.watch = watch;
                }
            }
            filt::MACHPORT if c.flags & ev::ADD != 0 => {
                k.fflags = c.fflags;
                if watch.is_some() {
                    k.watch = watch;
                }
            }
            filt::PROC if c.flags & ev::ADD != 0 => {
                k.fflags = c.fflags;
                if let Some(Watch::Proc(w)) = &watch {
                    if !matches!(k.watch, Some(Watch::Proc(_))) {
                        (k.seen, k.seen_exec) = w.counts();
                    }
                    k.watch = watch;
                }
            }
            filt::SIGNAL if c.flags & ev::ADD != 0 => {
                if let Some(Watch::Signals(counts)) = &watch {
                    if !matches!(k.watch, Some(Watch::Signals(_))) {
                        k.seen = counts.get(c.ident);
                    }
                    k.watch = watch;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// When the next enabled timer (or Mach timer port a knote watches) is
    /// due.
    pub(super) fn next_timer(&self) -> Option<u128> {
        let now = poll::now_ns();
        let mono = crate::clock::now_monotonic().as_nanos() as u64;
        self.notes
            .iter()
            .filter(|k| k.enabled)
            .filter_map(|k| {
                k.due.or_else(|| {
                    let Some(Watch::Port(p)) = &k.watch else {
                        return None;
                    };
                    let at = p.next_timer()?;
                    Some(now + u128::from(at.saturating_sub(mono)))
                })
            })
            .min()
    }

    /// Whether it has knotes nothing wakes a waiter for, to be looked at
    /// again now and then: descriptors.
    pub(super) fn polled(&self) -> bool {
        self.notes
            .iter()
            .any(|k| k.enabled && matches!(k.filter, filt::READ | filt::WRITE))
    }

    /// The descriptors its knotes watch.
    fn fds(&self) -> Vec<i32> {
        self.notes
            .iter()
            .filter(|k| k.enabled && matches!(k.filter, filt::READ | filt::WRITE))
            .map(|k| k.ident as i32)
            .collect()
    }

    /// Whether knote `k` would fire now (`ready`: its descriptor's poll
    /// bits).
    fn fires(k: &Knote, now: u128, ready: &Ready) -> bool {
        if !k.enabled {
            return false;
        }
        match k.filter {
            filt::USER => k.triggered,
            filt::TIMER => k.due.is_some_and(|d| now >= d),
            filt::MACHPORT => match &k.watch {
                Some(Watch::Port(p)) => p.ready(k.ident as u32).is_some(),
                _ => false,
            },
            filt::VNODE => match &k.watch {
                Some(Watch::Vnode(w)) => w.pending(k.fflags) != 0,
                _ => false,
            },
            filt::PROC => match &k.watch {
                Some(Watch::Proc(w)) => proc_events(k, w, w.counts()) != 0,
                _ => false,
            },
            filt::SIGNAL => match &k.watch {
                Some(Watch::Signals(c)) => c.get(k.ident) != k.seen,
                _ => false,
            },
            filt::READ => ready.sock(k, false).map_or_else(
                || ready.bits(k.ident) & (POLLIN | POLLHUP | POLLERR | POLLNVAL) != 0,
                |e| e.fires,
            ),
            filt::WRITE => ready.sock(k, true).map_or_else(
                || ready.bits(k.ident) & (POLLOUT | POLLHUP | POLLERR | POLLNVAL) != 0,
                |e| e.fires,
            ),
            _ => false,
        }
    }

    /// Whether anything would fire now that `take` accepts.
    pub(super) fn any(&self, now: u128, ready: &Ready, take: &dyn Fn(i32) -> bool) -> bool {
        self.notes
            .iter()
            .any(|k| take(k.qos) && Self::fires(k, now, ready))
    }

    /// Up to `max` events that fire now (of knotes whose QoS `take` accepts),
    /// each knote updated for having been delivered.
    pub(super) fn harvest(
        &mut self,
        max: usize,
        now: u128,
        ready: &Ready,
        take: &dyn Fn(i32) -> bool,
    ) -> Vec<Kev> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.notes.len() && out.len() < max {
            let k = &mut self.notes[i];
            if !take(k.qos) || !Self::fires(k, now, ready) {
                i += 1;
                continue;
            }
            let mut e = Kev {
                ident: k.ident,
                filter: k.filter,
                flags: k.flags,
                fflags: 0,
                data: 0,
                udata: k.udata,
                qos: k.qos,
                ext: k.ext,
            };
            match k.filter {
                filt::USER => {
                    e.fflags = k.fflags;
                    e.data = k.data;
                    if k.flags & ev::CLEAR != 0 {
                        k.triggered = false;
                    }
                }
                filt::MACHPORT => {
                    // The port with the message (a set's member) names it.
                    let port = match &k.watch {
                        Some(Watch::Port(p)) => Some(p),
                        _ => None,
                    };
                    let (name, size) = port.and_then(|p| p.ready(k.ident as u32)).map_or(
                        (k.ident as u32, 0),
                        |(n, p)| {
                            let size = p
                                .queue
                                .lock()
                                .unwrap()
                                .front()
                                .map_or(0, super::ipc::Kmsg::size);
                            (n, size)
                        },
                    );
                    e.data = i64::from(name);
                    e.ext = [0, 0, 0, 0];
                    if k.fflags & MACH_RCV_MSG != 0 {
                        e.fflags = MACH_RCV_TOO_LARGE;
                        e.ext[1] = size as u64;
                    }
                }
                filt::PROC => {
                    let Some(Watch::Proc(w)) = &k.watch else {
                        i += 1;
                        continue;
                    };
                    let counts = w.counts();
                    e.fflags = proc_events(k, w, counts);
                    (k.seen, k.seen_exec) = counts;
                    if e.fflags & note::EXIT != 0 {
                        e.fflags |= k.fflags & note::EXITSTATUS;
                        if k.fflags & note::EXITSTATUS != 0 {
                            e.data = i64::from(darwin_status(w.exited().unwrap_or(0)));
                        }
                        // The process is gone: so is the knote.
                        e.flags |= ev::EOF | ev::ONESHOT;
                        k.flags |= ev::ONESHOT;
                    }
                }
                filt::VNODE => {
                    if let Some(Watch::Vnode(w)) = &k.watch {
                        // Level-triggered unless cleared, as XNU's
                        // `filt_vnode`.
                        e.fflags = if k.flags & (ev::CLEAR | ev::ONESHOT | ev::DISPATCH) != 0 {
                            w.take(k.fflags)
                        } else {
                            w.pending(k.fflags)
                        };
                    }
                }
                filt::SIGNAL => {
                    let now_count = match &k.watch {
                        Some(Watch::Signals(c)) => c.get(k.ident),
                        _ => k.seen,
                    };
                    e.data = i64::from(now_count.wrapping_sub(k.seen));
                    k.seen = now_count;
                }
                filt::TIMER => {
                    let due = k.due.unwrap_or(now);
                    let fired = if let Some(p) = k.period {
                        let n = 1 + (now - due) / p;
                        k.due = Some(due + n * p);
                        n
                    } else {
                        k.due = None;
                        1
                    };
                    e.data = fired.min(i64::MAX as u128) as i64;
                }
                _ => {
                    let r = ready.bits(k.ident);
                    if let Some(s) = ready.sock(k, k.filter == filt::WRITE) {
                        // A socket: how much, and whether that is all.
                        e.data = s.data.min(i64::MAX as u64) as i64;
                        if s.eof {
                            e.flags |= ev::EOF;
                            if s.error != 0 {
                                e.fflags = crate::darwin::abi::errno_from_linux(u64::from(
                                    s.error.unsigned_abs(),
                                )) as u32;
                            }
                        }
                        k.last = Some((s.data, s.eof, s.edge));
                    } else if r & POLLNVAL != 0 {
                        e.flags |= ev::ERROR;
                        e.data = derr::EBADF as i64;
                    } else if r & POLLHUP != 0 {
                        e.flags |= ev::EOF;
                    } else {
                        e.data = 1;
                    }
                }
            }
            out.push(e);
            if k.flags & ev::ONESHOT != 0 {
                self.notes.remove(i);
                continue;
            }
            if k.flags & ev::DISPATCH != 0 {
                k.enabled = false;
            }
            i += 1;
        }
        out
    }
}

/// What an `EVFILT_PROC` knote has to report of the process `w` watches:
/// the `NOTE_*` events it asked for that happened since it last reported.
fn proc_events(k: &Knote, w: &super::ProcWatch, (forks, execs): (u32, u32)) -> u32 {
    let mut f = 0;
    if k.fflags & note::FORK != 0 && forks != k.seen {
        f |= note::FORK;
    }
    if k.fflags & note::EXEC != 0 && execs != k.seen_exec {
        f |= note::EXEC;
    }
    if k.fflags & note::EXIT != 0 && w.exited().is_some() {
        f |= note::EXIT;
    }
    f
}

/// A (Linux) wait status with Darwin's signal numbers.
fn darwin_status(status: u32) -> u32 {
    let sig = status & 0x7f;
    if sig != 0 && sig != 0x7f {
        (status & !0x7f) | crate::darwin::abi::signal_from_linux(u64::from(sig)) as u32
    } else {
        status
    }
}

/// Whether a knote registered at QoS `qos` is the event manager's.
fn is_manager(qos: i32) -> bool {
    qos == 0 || qos & PP_EVENT_MANAGER != 0
}

/// Read `n` kevents of `layout` at `at`.
pub(super) fn read_list(mem: &GuestMemory, at: u64, n: u64, layout: Layout) -> Option<Vec<Kev>> {
    let size = layout.size();
    let n = usize::try_from(n).ok()?.min(4096);
    let raw = mem.read_vec(at, n * size).ok()?;
    Some(raw.chunks(size).map(|c| layout.read(c)).collect())
}

/// Write `evs` at `at` in `layout`.
pub(super) fn write_list(mem: &mut GuestMemory, at: u64, evs: &[Kev], layout: Layout) -> bool {
    let mut raw = Vec::with_capacity(evs.len() * layout.size());
    for e in evs {
        raw.extend(layout.write(e));
    }
    mem.write(at, &raw).is_ok()
}

impl Kernel {
    /// `kqueue()`: a descriptor standing for a new kqueue.
    pub(super) fn darwin_kqueue(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(state) = cx
            .cur
            .darwin
            .as_ref()
            .map(|d| std::sync::Arc::clone(&d.state))
        else {
            return Call::fail(Errno::EINVAL);
        };
        // eventfd2(0, EFD_CLOEXEC): kqueues aren't inherited across exec.
        let sys = crate::abi::arch::Sysno::Eventfd2;
        let fd = self.dispatch(
            cx,
            sys,
            super::linux_nr(sys),
            &[0, 0o2_000_000, 0, 0, 0, 0],
            vcpu,
            mem,
        );
        if super::is_err(fd) {
            return Call::done(fd, Post::Bsd);
        }
        state.lock().unwrap().kqs.insert(fd as i32, Kq::default());
        Call::done(fd, Post::Bsd)
    }

    /// `kevent` (`layout` `Kevent`), `kevent64` and `kevent_qos`: apply the
    /// changes, then return the events that fire (waiting for one up to the
    /// timeout, `None` forever, unless `KEVENT_FLAG_IMMEDIATE`).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn darwin_kevent(
        &self,
        cx: &mut ServiceCtx,
        layout: Layout,
        a: [u64; 8],
        flags: u64,
        timeout: Option<u64>,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(state) = cx
            .cur
            .darwin
            .as_ref()
            .map(|d| std::sync::Arc::clone(&d.state))
        else {
            return Call::fail(Errno::EINVAL);
        };
        let kqfd = a[0] as i32;
        let workq = kqfd == -1 && flags & kf::WORKQ != 0;
        let (changes, nchanges, events, nevents) = (a[1], a[2] as u32, a[3], a[4] as u32);
        let Some(list) = read_list(mem, changes, u64::from(nchanges), layout) else {
            return Call::fail(Errno::EFAULT);
        };
        let now = poll::now_ns();
        if crate::darwin::trace_enabled() {
            for c in &list {
                self.trace_line(format!(
                    "[darwin] pid={} kevent change {c:x?} (kq {kqfd}, flags {flags:#x})",
                    cx.cur.pid
                ));
            }
        }
        // The changes (on a re-run after a wait, there are none: `x2` was
        // cleared when it parked).
        let kq_chan = if workq {
            None
        } else {
            state.lock().unwrap().kqs.get_mut(&kqfd).map(Kq::channel)
        };
        let ports = self.darwin_knote_watches(cx, &list, kq_chan);
        let mut out = Vec::new();
        let mut first_error = None;
        {
            let mut guard = state.lock().unwrap();
            let st = &mut *guard;
            let held = st.knotes();
            let mut budget = Budget::new(held, &mut st.knote_charge, Some(&self.memory_quota));
            let kq = if workq {
                &mut st.wkq
            } else {
                match st.kqs.get_mut(&kqfd) {
                    Some(kq) => kq,
                    None => return Call::fail(Errno::EBADF),
                }
            };
            for (c, port) in list.iter().zip(ports) {
                let r = kq.apply(c, now, port, &mut budget);
                if let Err(e) = r {
                    first_error.get_or_insert(e);
                }
                if r.is_err() || c.flags & ev::RECEIPT != 0 {
                    out.push(Kev {
                        flags: c.flags | ev::ERROR,
                        data: r.err().unwrap_or(0) as i64,
                        ..*c
                    });
                }
            }
        }
        if !list.is_empty() && workq {
            self.darwin_workq_kick(cx, vcpu, mem);
        } else if !list.is_empty() {
            // A trigger may be what another thread's `kevent` waits for.
            let chan = state.lock().unwrap().kqs.get_mut(&kqfd).map(Kq::channel);
            if let Some(chan) = chan {
                self.darwin_wake(chan, i64::from(i32::MAX));
            }
        }
        if !out.is_empty() || flags & kf::ERROR_EVENTS != 0 {
            if out.is_empty() {
                Self::darwin_unpark(cx);
                return Call::done(0, Post::Bsd);
            }
            if nevents == 0 {
                Self::darwin_unpark(cx);
                let e = first_error.unwrap_or(derr::EINVAL);
                return Call::done(-(darwin_to_linux_errno(e)), Post::Bsd);
            }
            out.truncate(nevents as usize);
            Self::darwin_unpark(cx);
            if !write_list(mem, events, &out, layout) {
                return Call::fail(Errno::EFAULT);
            }
            return Call::done(out.len() as i64, Post::Bsd);
        }
        if nevents == 0 {
            Self::darwin_unpark(cx);
            return Call::done(0, Post::Bsd);
        }
        // The events.
        let fds = {
            let st = state.lock().unwrap();
            let kq = if workq {
                Some(&st.wkq)
            } else {
                st.kqs.get(&kqfd)
            };
            kq.map(Kq::fds).unwrap_or_default()
        };
        let ready = self.darwin_fd_readiness(cx, &fds);
        let (got, chan, next) = {
            let mut st = state.lock().unwrap();
            let kq = if workq {
                &mut st.wkq
            } else {
                match st.kqs.get_mut(&kqfd) {
                    Some(kq) => kq,
                    None => return Call::fail(Errno::EBADF),
                }
            };
            let got = kq.harvest(nevents as usize, now, &ready, &|_| true);
            (got, kq.channel(), kq.next_timer())
        };
        if !got.is_empty() {
            Self::darwin_unpark(cx);
            if !write_list(mem, events, &got, layout) {
                return Call::fail(Errno::EFAULT);
            }
            return Call::done(got.len() as i64, Post::Bsd);
        }
        if workq || flags & kf::IMMEDIATE != 0 || timeout == Some(0) {
            Self::darwin_unpark(cx);
            return Call::done(0, Post::Bsd);
        }
        // Wait: until the timeout (worked out on the first run), the next
        // timer, or a wake.
        let rerun = cx.cur.futex_wait == Some(chan);
        let until = cx.cur.darwin.as_mut().and_then(|d| {
            if !rerun {
                d.wait_until = timeout.map(|ns| now + u128::from(ns));
            }
            d.wait_until
        });
        if until.is_some_and(|u| now >= u) {
            Self::darwin_unpark(cx);
            return Call::done(0, Post::Bsd);
        }
        cx.cur.wake_deadline = match (until, next) {
            (Some(u), Some(n)) => Some(u.min(n)),
            (u, n) => u.or(n),
        };
        // A descriptor becoming ready wakes nobody here: look again soon.
        let polled = {
            let st = state.lock().unwrap();
            if workq {
                st.wkq.polled()
            } else {
                st.kqs.get(&kqfd).is_some_and(Kq::polled)
            }
        };
        if polled {
            let soon = now + 10_000_000;
            cx.cur.wake_deadline = Some(cx.cur.wake_deadline.map_or(soon, |d| d.min(soon)));
        }
        // The changes are applied: the re-run mustn't apply them again.
        super::x86::set_arg(self.arch, vcpu, 2, 0);
        Self::darwin_park(cx, chan);
        Call::done(0, Post::Bsd)
    }

    /// What each change's ident names for its knote to watch: an
    /// `EVFILT_MACHPORT`'s port (the receive right in the caller's space),
    /// an `EVFILT_PROC`'s process (a Darwin one), an `EVFILT_SIGNAL`'s
    /// process (the caller's). What they watch wakes the process's idle
    /// workqueue threads when it happens, and `kq_chan` (a kqueue's
    /// waiters) if it's given.
    pub(super) fn darwin_knote_watches(
        &self,
        cx: &ServiceCtx,
        list: &[Kev],
        kq_chan: Option<FutexKey>,
    ) -> Vec<Option<Watch>> {
        let space = self.darwin_space(cx);
        let wq_chan = cx
            .cur
            .darwin
            .as_ref()
            .map(|d| d.state.lock().unwrap().workq.channel());
        let chans: Vec<FutexKey> = wq_chan.into_iter().chain(kq_chan).collect();
        list.iter()
            .map(|c| {
                if c.flags & ev::ADD == 0 {
                    return None;
                }
                let w = match c.filter {
                    filt::MACHPORT => space
                        .as_ref()?
                        .lock()
                        .unwrap()
                        .source(c.ident as u32)
                        .map(Watch::Port),
                    filt::PROC => self.darwin_proc_watch(cx, c.ident).map(Watch::Proc),
                    filt::SIGNAL => cx
                        .cur
                        .darwin
                        .as_ref()
                        .map(|d| Watch::Signals(std::sync::Arc::clone(&d.sigs))),
                    filt::VNODE => self
                        .fsnotify_fd_node(cx, c.ident as i32)
                        .map(|node| Watch::Vnode(self.fsnotify.watch(node))),
                    _ => None,
                }?;
                for &k in &chans {
                    match &w {
                        Watch::Port(src) => src.watch(k),
                        Watch::Proc(p) => p.watchers.add(k),
                        Watch::Signals(s) => s.watchers.add(k),
                        Watch::Vnode(v) => v.wake_too(k),
                    }
                }
                Some(w)
            })
            .collect()
    }

    /// The watch of process `pid` (Darwin's number), if it is a live Darwin
    /// process.
    fn darwin_proc_watch(
        &self,
        cx: &ServiceCtx,
        pid: u64,
    ) -> Option<std::sync::Arc<super::ProcWatch>> {
        let pid = crate::darwin::abi::pid_to_linux(pid)? as i32;
        if pid <= 0 {
            return None;
        }
        if pid == cx.cur.tgid {
            return cx
                .cur
                .darwin
                .as_ref()
                .map(|d| std::sync::Arc::clone(&d.watch));
        }
        let sh = self.shared.lock().unwrap();
        sh.procs
            .iter()
            .flatten()
            .find(|p| {
                p.info.tgid == pid && !matches!(p.info.run, crate::kernel::RunState::Zombie(_))
            })
            .and_then(|p| p.info.darwin.as_ref())
            .map(|d| std::sync::Arc::clone(&d.watch))
    }

    /// What `fds` are ready for, by descriptor: poll bits, and a socket's
    /// counts.
    fn darwin_fd_readiness(&self, cx: &mut ServiceCtx, fds: &[i32]) -> Ready {
        if fds.is_empty() {
            return Ready::default();
        }
        let r = self.fds_readiness(cx, fds);
        let mut ready = Ready {
            bits: fds.iter().copied().zip(r).collect(),
            socks: HashMap::new(),
        };
        let socks: Vec<(i32, usize, usize)> = fds
            .iter()
            .filter_map(|&fd| match cx.cur.fds.get(fd) {
                Some(crate::kernel::Fd::Socket { sock, end }) => Some((fd, *sock, *end)),
                _ => None,
            })
            .collect();
        if !socks.is_empty() {
            let mut net = self.net.lock().unwrap();
            for (fd, sock, end) in socks {
                if let Some(st) = self.darwin_sock_state(&mut net, sock, end) {
                    ready.socks.insert(fd, st);
                }
            }
        }
        ready
    }

    /// The workqueue kqueue or a workloop changed: hand what fires (or the
    /// thread request) to a thread — an idle one woken, or a new one — and
    /// make sure a thread will be there for the next timer.
    pub(super) fn darwin_workq_kick(
        &self,
        cx: &mut ServiceCtx,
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
        let fds = state.lock().unwrap().workq_fds();
        let ready = self.darwin_fd_readiness(cx, &fds);
        let now = poll::now_ns();
        enum Do {
            Nothing,
            Wake(FutexKey),
            Spawn(Delivery),
        }
        let what = {
            let mut st = state.lock().unwrap();
            let busy = st.workq.manager_busy;
            let take = |q: i32| !is_manager(q) || !busy;
            let wanted =
                st.wkq.any(now, &ready, &take) || st.wls.values().any(|wl| wl.wants_thread(&ready));
            if wanted {
                if st.workq.idle > 0 {
                    Do::Wake(st.workq.channel())
                } else if st.workq.threads < workq::MAX_THREADS {
                    match deliverable(&mut st, now, &ready) {
                        Some(d) => {
                            st.workq.threads += 1;
                            Do::Spawn(d)
                        }
                        None => Do::Nothing,
                    }
                } else {
                    Do::Nothing
                }
            } else if Self::darwin_kevent_deadline(&st).is_some()
                && st.workq.idle == 0
                && !busy
                && st.workq.threads < workq::MAX_THREADS
            {
                // Nobody to see the next timer (the workqueue kqueue's or a
                // workloop's), or to look at the descriptors again: a
                // manager with nothing to do yet, which comes back and
                // waits for it.
                st.workq.threads += 1;
                st.workq.manager_busy = true;
                Do::Spawn(Delivery {
                    flags: flag::NEWSPI | flag::KEVENT | flag::EVENT_MANAGER,
                    events: Vec::new(),
                    workloop: None,
                })
            } else {
                Do::Nothing
            }
        };
        match what {
            Do::Nothing => {}
            Do::Wake(chan) => {
                self.darwin_wake(chan, 1);
            }
            Do::Spawn(d) => {
                let manager = d.flags & flag::EVENT_MANAGER != 0;
                if self.darwin_wq_thread(cx, &d, vcpu, mem).is_err() {
                    let mut st = state.lock().unwrap();
                    st.workq.threads -= 1;
                    if manager {
                        st.workq.manager_busy = false;
                    }
                    if let Some(wl) = d.workloop.and_then(|id| st.wls.get_mut(&id)) {
                        wl.servicer = None;
                    }
                } else if !d.events.is_empty() || d.workloop.is_some() {
                    // It has its work; more may be ready (one thread a
                    // call), and nobody idle is there for what comes next:
                    // the next thread in the kernel looks again.
                    state.lock().unwrap().workq.bell.ring();
                }
            }
        }
    }

    /// What workqueue thread `wq`, coming back, is handed now: kevents or a
    /// workloop's thread request (their upcall flags, the events written on
    /// its stack and their count), if any.
    pub(super) fn darwin_kevent_for_thread(
        &self,
        st: &mut ProcState,
        cx: &mut ServiceCtx,
        wq: &mut WqThread,
        mem: &mut GuestMemory,
    ) -> Option<(u64, u64, u64)> {
        let fds = st.workq_fds();
        let ready = self.darwin_fd_readiness(cx, &fds);
        let now = poll::now_ns();
        let d = deliverable(st, now, &ready)?;
        wq.manager = d.flags & flag::EVENT_MANAGER != 0;
        wq.workloop = d.workloop;
        if let Some(wl) = d.workloop.and_then(|id| st.wls.get_mut(&id)) {
            wl.servicer = Some(cx.cur.darwin.as_ref().map_or(0, |t| t.thread_port));
        }
        let (list, n) = d.write(wq.pthread, mem)?;
        Some((d.flags, list, n))
    }

    /// When an idle workqueue thread has to look at the workqueue kqueue
    /// again: its next timer, or soon if it watches descriptors.
    pub(super) fn darwin_kevent_deadline(st: &ProcState) -> Option<u128> {
        let polled = st.wkq.polled() || st.wls.values().any(|wl| wl.kq.polled());
        let soon = polled.then(|| poll::now_ns() + 10_000_000);
        let timers = st
            .wls
            .values()
            .filter_map(Workloop::next_timer)
            .chain(st.wkq.next_timer())
            .min();
        match (timers, soon) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// The changes a kevent thread hands back (`WQOPS_THREAD_KEVENT_RETURN`:
    /// `n` `kevent_qos_s` at `list`).
    pub(super) fn darwin_kevent_apply_returned(
        &self,
        cx: &mut ServiceCtx,
        list: u64,
        n: u64,
        mem: &mut GuestMemory,
    ) {
        let Some(changes) = read_list(mem, list, n.min(WQ_LIST as u64), Layout::Qos) else {
            return;
        };
        let watches = self.darwin_knote_watches(cx, &changes, None);
        if let Some(d) = cx.cur.darwin.as_ref() {
            let now = poll::now_ns();
            let mut guard = d.state.lock().unwrap();
            let st = &mut *guard;
            let held = st.knotes();
            let mut budget = Budget::new(held, &mut st.knote_charge, Some(&self.memory_quota));
            for (c, w) in changes.iter().zip(watches) {
                let _ = st.wkq.apply(c, now, w, &mut budget);
            }
        }
    }
}

/// What a workqueue thread is handed: its upcall flags, its events, and
/// the workloop it serves (if it does).
#[derive(Debug)]
pub(super) struct Delivery {
    pub(super) flags: u64,
    pub(super) events: Vec<Kev>,
    pub(super) workloop: Option<u64>,
}

impl Delivery {
    /// Write the events (and a workloop's id just before them) below the
    /// thread's `pthread_t` at `pthread`: where they are and how many.
    pub(super) fn write(&self, pthread: u64, mem: &mut GuestMemory) -> Option<(u64, u64)> {
        if self.events.is_empty() {
            return Some((0, 0));
        }
        let list = pthread - (WQ_LIST * Layout::Qos.size()) as u64;
        if !write_list(mem, list, &self.events, Layout::Qos) {
            return None;
        }
        if let Some(id) = self.workloop
            && mem.write_u64(list - 8, id).is_err()
        {
            return None;
        }
        Some((list, self.events.len() as u64))
    }
}

/// What a workqueue thread may be handed now: the manager's events if no
/// thread is the manager (this one becomes it), else a workloop's thread
/// request, else other events of one QoS.
fn deliverable(st: &mut ProcState, now: u128, ready: &Ready) -> Option<Delivery> {
    if !st.workq.manager_busy && st.wkq.any(now, ready, &is_manager) {
        let events = st.wkq.harvest(WQ_LIST, now, ready, &is_manager);
        st.workq.manager_busy = true;
        return Some(Delivery {
            flags: flag::NEWSPI | flag::KEVENT | flag::EVENT_MANAGER,
            events,
            workloop: None,
        });
    }
    if let Some((&id, wl)) = st.wls.iter_mut().find(|(_, wl)| wl.wants_thread(ready)) {
        let qos = wl.priority();
        let events = wl.take_request(ready)?;
        let flags = workq::request_flags(u64::from(qos as u32)) | flag::KEVENT | flag::WORKLOOP;
        return Some(Delivery {
            flags,
            events,
            workloop: Some(id),
        });
    }
    let qos = st
        .wkq
        .notes
        .iter()
        .find(|k| !is_manager(k.qos) && Kq::fires(k, now, ready))
        .map(|k| k.qos)?;
    let events = st.wkq.harvest(WQ_LIST, now, ready, &|q| q == qos);
    let flags = workq::request_flags(u64::from(qos as u32)) | flag::KEVENT;
    Some(Delivery {
        flags,
        events,
        workloop: None,
    })
}

/// A Darwin error number as the Linux one the result path converts back.
pub(super) fn darwin_to_linux_errno(e: u64) -> i64 {
    match e {
        derr::ENOENT => 2,
        derr::ESRCH => 3,
        derr::EBADF => 9,
        derr::ENOTSUP => 95,
        derr::EFAULT => 14,
        70 => 116, // ESTALE
        _ => 22,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Kq {
        fn apply_t(&mut self, c: &Kev, now: u128) -> Result<(), u64> {
            let mut charge = super::super::ipc::Charge::default();
            let mut budget = Budget::new(0, &mut charge, None);
            self.apply(c, now, None, &mut budget)
        }
    }

    fn kev(ident: u64, filter: i16, flags: u16, fflags: u32, data: i64) -> Kev {
        Kev {
            ident,
            filter,
            flags,
            fflags,
            data,
            ..Kev::default()
        }
    }

    /// A process's knotes are charged to the VM's memory limit, and past
    /// what it has, or past the most a process may hold, an add is ENOMEM;
    /// what is deleted is given back.
    #[test]
    fn knotes_are_charged_and_bounded_per_process() {
        let quota = crate::limits::Quota::new(3 * Budget::COST);
        let mut charge = super::super::ipc::Charge::default();
        let mut q = Kq::default();
        let add = |i| kev(i, filt::USER, ev::ADD, 0, 0);
        {
            let mut budget = Budget::new(0, &mut charge, Some(&quota));
            for i in 1..=3 {
                assert_eq!(q.apply(&add(i), 0, None, &mut budget), Ok(()));
            }
            assert_eq!(q.apply(&add(4), 0, None, &mut budget), Err(derr::ENOMEM));
            // A change to one it has costs nothing.
            assert_eq!(q.apply(&add(2), 0, None, &mut budget), Ok(()));
            let del = kev(1, filt::USER, ev::DELETE, 0, 0);
            assert_eq!(q.apply(&del, 0, None, &mut budget), Ok(()));
        }
        assert_eq!(quota.used(), 3 * Budget::COST);
        // The next change list counts what is there.
        {
            let mut budget = Budget::new(q.len(), &mut charge, Some(&quota));
            assert_eq!(quota.used(), 2 * Budget::COST);
            assert_eq!(q.apply(&add(5), 0, None, &mut budget), Ok(()));
        }
        drop(charge);
        assert_eq!(quota.used(), 0);
        // However much memory there is, a process holds so many.
        let mut charge = super::super::ipc::Charge::default();
        let mut budget = Budget::new(Budget::MOST, &mut charge, None);
        assert_eq!(q.apply(&add(6), 0, None, &mut budget), Err(derr::ENOMEM));
    }

    #[test]
    fn layouts_round_trip() {
        let k = Kev {
            ident: 7,
            filter: filt::TIMER,
            flags: ev::ADD | ev::ONESHOT,
            fflags: note::NSECONDS,
            data: 1234,
            udata: 0xdead,
            qos: 0x8ff,
            ext: [1, 2, 3, 4],
        };
        assert_eq!(Layout::Qos.read(&Layout::Qos.write(&k)), k);
        let k64 = Kev {
            qos: 0,
            ext: [1, 2, 0, 0],
            ..k
        };
        assert_eq!(Layout::Kevent64.read(&Layout::Kevent64.write(&k64)), k64);
        let k32 = Kev { ext: [0; 4], ..k64 };
        assert_eq!(Layout::Kevent.read(&Layout::Kevent.write(&k32)), k32);
    }

    /// A queue holds so many knotes: the add past it is ENOMEM, one
    /// deleted makes room, and what is there is still changed.
    #[test]
    fn a_queue_holds_so_many_knotes() {
        let mut q = Kq::default();
        q.apply_t(&kev(0, filt::USER, ev::ADD, 0, 0), 0).unwrap();
        // (The rest as that one, without the search an add makes.)
        for ident in 1..Kq::NOTES_MOST as u64 {
            let note = Knote {
                ident,
                ..q.notes[0].clone()
            };
            q.notes.push(note);
        }
        let more = kev(u64::MAX, filt::USER, ev::ADD, 0, 0);
        assert_eq!(q.apply_t(&more, 0), Err(derr::ENOMEM));
        assert_eq!(q.notes.len(), Kq::NOTES_MOST);
        q.apply_t(&kev(7, filt::USER, ev::ADD | ev::CLEAR, 0, 0), 0)
            .unwrap();
        q.apply_t(&kev(7, filt::USER, ev::DELETE, 0, 0), 0).unwrap();
        q.apply_t(&more, 0).unwrap();
    }

    #[test]
    fn user_events_trigger_and_clear() {
        let mut q = Kq::default();
        let none = Ready::default();
        q.apply_t(&kev(1, filt::USER, ev::ADD | ev::CLEAR, 0, 0), 0)
            .unwrap();
        assert_eq!(q.harvest(8, 0, &none, &|_| true), []);
        q.apply_t(
            &kev(1, filt::USER, 0, note::TRIGGER | note::FFCOPY | 5, 0),
            0,
        )
        .unwrap();
        let got = q.harvest(8, 0, &none, &|_| true);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].fflags, 5);
        // EV_CLEAR: delivered once.
        assert_eq!(q.harvest(8, 0, &none, &|_| true), []);
        assert_eq!(
            q.apply_t(&kev(2, filt::USER, 0, note::TRIGGER, 0), 0),
            Err(derr::ENOENT)
        );
        q.apply_t(&kev(1, filt::USER, ev::DELETE, 0, 0), 0).unwrap();
        assert!(q.notes.is_empty());
    }

    #[test]
    fn timers_fire_when_due() {
        let mut q = Kq::default();
        let none = Ready::default();
        // 5 ms, repeating.
        q.apply_t(&kev(3, filt::TIMER, ev::ADD, 0, 5), 1_000)
            .unwrap();
        assert_eq!(q.next_timer(), Some(5_001_000));
        assert_eq!(q.harvest(8, 2_000_000, &none, &|_| true), []);
        let got = q.harvest(8, 16_001_000, &none, &|_| true);
        assert_eq!(got[0].data, 3);
        assert_eq!(q.next_timer(), Some(20_001_000));
        // One-shot, in nanoseconds: gone once delivered.
        q.apply_t(
            &kev(4, filt::TIMER, ev::ADD | ev::ONESHOT, note::NSECONDS, 10),
            0,
        )
        .unwrap();
        let got = q.harvest(8, 100, &none, &|_| true);
        assert_eq!(got.len(), 1);
        assert_eq!(q.notes.len(), 1);
    }

    #[test]
    fn descriptors_fire_as_poll_says() {
        let mut q = Kq::default();
        q.apply_t(&kev(5, filt::READ, ev::ADD | ev::DISPATCH, 0, 0), 0)
            .unwrap();
        let mut ready = Ready::default();
        ready.bits.insert(5, POLLOUT);
        assert_eq!(q.harvest(8, 0, &ready, &|_| true), []);
        ready.bits.insert(5, POLLIN);
        assert_eq!(q.harvest(8, 0, &ready, &|_| true).len(), 1);
        // EV_DISPATCH: disabled until enabled again.
        assert_eq!(q.harvest(8, 0, &ready, &|_| true), []);
        q.apply_t(&kev(5, filt::READ, ev::ENABLE, 0, 0), 0).unwrap();
        assert_eq!(q.harvest(8, 0, &ready, &|_| true).len(), 1);
        // EVFILT_FS is taken (it never fires); a filter nixvm has nothing
        // for (EVFILT_NW_CHANNEL) isn't.
        assert_eq!(q.apply_t(&kev(5, -9, ev::ADD, 0, 0), 0), Ok(()));
        assert_eq!(
            q.apply_t(&kev(5, -16, ev::ADD, 0, 0), 0),
            Err(derr::ENOTSUP)
        );
    }

    #[test]
    fn sockets_report_counts_eof_and_low_water() {
        let mut q = Kq::default();
        q.apply_t(&kev(7, filt::READ, ev::ADD, 0, 0), 0).unwrap();
        q.apply_t(&kev(7, filt::WRITE, ev::ADD, 0, 0), 0).unwrap();
        let mut ready = Ready::default();
        let mut st = SockState {
            can_write: true,
            space: 4096,
            ..SockState::default()
        };
        ready.socks.insert(7, st);
        // Nothing to read; room to write, counted.
        let got = q.harvest(8, 0, &ready, &|_| true);
        assert_eq!(got.len(), 1);
        assert_eq!((got[0].filter, got[0].data), (filt::WRITE, 4096));
        // Bytes to read are counted; the end of the stream comes with
        // what is still queued, and with the pending error.
        st.readable = 12;
        st.read_eof = true;
        st.error = 104; // Linux ECONNRESET
        ready.socks.insert(7, st);
        let got = q.harvest(8, 0, &ready, &|_| true);
        assert_eq!((got[0].filter, got[0].data), (filt::READ, 12));
        assert_ne!(got[0].flags & ev::EOF, 0);
        assert_eq!(got[0].fflags, 54); // Darwin's ECONNRESET
        // A listener's count is of connections, and it has no end.
        let listener = SockState {
            listening: true,
            readable: 3,
            read_eof: true,
            ..SockState::default()
        };
        ready.socks.insert(7, listener);
        let got = q.harvest(8, 0, &ready, &|_| true);
        assert_eq!((got.len(), got[0].data, got[0].flags & ev::EOF), (1, 3, 0));
        // NOTE_LOWAT: not below the mark.
        q.apply_t(&kev(7, filt::WRITE, ev::DELETE, 0, 0), 0)
            .unwrap();
        q.apply_t(&kev(7, filt::READ, ev::ADD, note::LOWAT, 8), 0)
            .unwrap();
        st = SockState {
            readable: 7,
            ..SockState::default()
        };
        ready.socks.insert(7, st);
        assert_eq!(q.harvest(8, 0, &ready, &|_| true), []);
        st.readable = 8;
        ready.socks.insert(7, st);
        assert_eq!(q.harvest(8, 0, &ready, &|_| true).len(), 1);
        // EV_CLEAR: once per change.
        q.apply_t(&kev(7, filt::READ, ev::ADD | ev::CLEAR, 0, 0), 0)
            .unwrap();
        assert_eq!(q.harvest(8, 0, &ready, &|_| true).len(), 1);
        assert_eq!(q.harvest(8, 0, &ready, &|_| true), []);
        st.edge = 1;
        ready.socks.insert(7, st);
        assert_eq!(q.harvest(8, 0, &ready, &|_| true).len(), 1);
        assert_eq!(q.harvest(8, 0, &ready, &|_| true), []);
        // An unconnected stream can't be written to.
        q.apply_t(&kev(7, filt::WRITE, ev::ADD, 0, 0), 0).unwrap();
        ready.socks.insert(7, SockState::default());
        assert_eq!(q.harvest(8, 0, &ready, &|_| true), []);
    }
}
