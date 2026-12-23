//! Event-notification / readiness syscalls: `poll`, `ppoll`, `select`,
//! `pselect6`, `epoll_create1`/`epoll_ctl`/`epoll_wait`/`epoll_pwait`,
//! `eventfd2`, and `timerfd_create`/`timerfd_settime`/`timerfd_gettime`.
//!
//! Readiness is computed synchronously against the existing pollable fd kinds
//! (pipes, sockets, eventfds, timerfds) via [`Kernel::fd_ready`]. A caller with
//! a zero timeout always gets an immediate answer; a caller willing to wait
//! (nonzero or infinite timeout) that finds nothing ready sets `self.block`
//! and re-traps, exactly like `read_pipe`/`accept4`/`wait4` — the scheduler
//! retries the same syscall once another process makes progress. There is no
//! wall-clock-driven wakeup (nixvm's cooperative scheduler has none), so a
//! finite timeout behaves like an infinite one when nothing else in the VM
//! ever changes the awaited state; this mirrors the rest of the kernel's
//! blocking primitives.
//!
//! Socket readiness is necessarily best-effort: `net.rs` is a sibling module
//! and its connection state is private to it, so a connected socket fd is
//! reported as always read/write ready rather than risk incorrectly blocking
//! forever on state this module cannot observe.

use std::collections::BTreeMap;

use super::net::Net;
use super::{Fd, Kernel, Pipe, ServiceCtx, err};
use crate::abi::Arch;
use crate::abi::errno::Errno;
use crate::snapshot::image as img;
use crate::vcpu::GuestMemory;

const POLLIN: u32 = 0x0001;
const POLLOUT: u32 = 0x0004;
const POLLRDNORM: u32 = 0x0040;
const POLLERR: u32 = 0x0008;
const POLLHUP: u32 = 0x0010;
const POLLNVAL: u32 = 0x0020;

/// The poll/event subsystem (step B5), peeled out of the coarse
/// [`Shared`](super::Shared) lock onto its own sibling lock
/// [`Kernel::pollfds`](super::Kernel). The three
/// tables are grouped behind ONE lock because the poll/select/epoll readiness
/// scan and `epoll_wait` touch all of them as a unit — three separate locks
/// would only add intra-scan ordering for no benefit. `pollfds` is the
/// innermost/LAST lock in the order memory → sh → vfs → net → pipes → pollfds.
#[derive(Debug, Default)]
pub(super) struct PollFds {
    /// `eventfd2` counters, indexed by [`Fd::Eventfd`].
    pub(super) eventfds: Vec<EventFdInst>,
    /// `timerfd_create` timers, indexed by [`Fd::Timerfd`].
    pub(super) timerfds: Vec<TimerFdInst>,
    /// `epoll_create1` instances, indexed by [`Fd::Epoll`].
    pub(super) epolls: Vec<EpollInst>,
    /// `signalfd4` instances, indexed by [`Fd::Signalfd`].
    pub(super) signalfds: Vec<SignalFdInst>,
    /// `CLONE_PIDFD` process descriptors, indexed by [`Fd::Pidfd`].
    pub(super) pidfds: Vec<PidfdInst>,
    /// POSIX message queues, indexed by [`Fd::Mqueue`]'s `q`.
    pub(super) mqueues: Vec<super::mqueue::MqInst>,
    /// The message-queue namespace: name (without the leading `/`) → queue.
    pub(super) mq_names: BTreeMap<String, usize>,
}

/// One `CLONE_PIDFD` process descriptor: the pid it refers to and whether that
/// process has exited yet. A poll reports `POLLIN` once `exited` is set (the
/// child became a zombie); [`Kernel::sys_exit`](super::Kernel) flips it.
#[derive(Debug, Default)]
pub(super) struct PidfdInst {
    pub(super) target_pid: i32,
    pub(super) exited: bool,
    /// `PIDFD_NONBLOCK` (`O_NONBLOCK`): a `waitid(P_PIDFD)` that would block
    /// fails `EAGAIN` instead.
    pub(super) nonblock: bool,
}

/// One `signalfd4`: the accepted-signal mask. Readable when the owning process
/// has a pending signal in `mask` (the process must block those signals so they
/// stay pending rather than reaching a handler); `read` dequeues them.
#[derive(Debug, Default)]
pub(super) struct SignalFdInst {
    pub(super) mask: u64,
    nonblock: bool,
}

/// One `eventfd2` counter.
#[derive(Debug, Default)]
pub(super) struct EventFdInst {
    count: u64,
    semaphore: bool,
    nonblock: bool,
    /// What `inotify_init1` made before inotify was real, restored from a
    /// snapshot of then: an eventfd that never fires, as it never did
    /// (nothing was recorded of what it was asked to watch). Kept apart so
    /// a snapshot still says what it is.
    inotify: bool,
}

/// One `timerfd_create` timer. `expiry_ns` is the absolute host-clock deadline
/// (nanoseconds since the UNIX epoch) of the next expiration, or `None` while
/// disarmed; `expirations` accumulates until drained by `read`.
#[derive(Debug, Default)]
#[allow(clippy::struct_excessive_bools)] // independent flags, as Linux's ctx has
pub(super) struct TimerFdInst {
    /// The clock `timerfd_create` was given: what an absolute expiry
    /// (`TFD_TIMER_ABSTIME`) is a time on.
    clock: Option<super::time::Clock>,
    expiry_ns: Option<u128>,
    interval_ns: u128,
    expirations: u64,
    nonblock: bool,
    /// Armed with `TFD_TIMER_ABSTIME` on a wall clock: `expiry_ns` is a
    /// wall time, kept across a restore.
    abs_wall: bool,
    /// `TFD_TIMER_CANCEL_ON_SET` on an absolute wall-clock timer (Linux's
    /// `might_cancel`).
    cancel_on_set: bool,
    /// The wall clock jumped (a restore, as a resume from suspend does):
    /// reads fail with `ECANCELED` until it's set again.
    canceled: bool,
    /// The cancel, not reported yet: the timer is readable (a tick).
    cancel_pending: bool,
}

/// Whether a timerfd's clock is a wall clock (`CLOCK_REALTIME`, `_ALARM`).
fn wall_clock(c: Option<super::time::Clock>) -> bool {
    matches!(
        c,
        Some(super::time::Clock::Realtime | super::time::Clock::RealtimeAlarm)
    )
}

/// One registered `epoll_ctl` interest: the requested event mask and the
/// opaque `data` the kernel echoes back on `epoll_wait`.
#[derive(Debug, Clone, Copy)]
struct EpollWatch {
    events: u32,
    data: u64,
    /// Edge-trigger (`EPOLLET`) memory: the fd's "level" at the previous scan, so
    /// `epoll_wait` re-fires only when it *changes*. For a counter fd
    /// (eventfd/timerfd) the level is the count — this is deliberately finer than
    /// the readiness mask, so every new post wakes a guest that leaves the fd
    /// signalled without draining it (libuv's async eventfd), instead of either
    /// spinning (level-triggered) or hanging (mask-edge, no new rise). For other
    /// fds the level is the readiness mask. Unused for level-triggered interest.
    last_level: u64,
    /// `EPOLLONESHOT`: once an event is reported the watch is disabled until
    /// re-armed by `EPOLL_CTL_MOD`, so a fd is handed to exactly one waiter.
    disarmed: bool,
    /// The socket event clock ([`super::net::Net::tick`]) when this watch was
    /// last reported. With the socket's own latest event it orders a scan's
    /// results: an fd goes to the back of the line once reported, as Linux
    /// moves a level-triggered fd to the tail of its ready list.
    reported: u64,
    /// The process (tgid) whose fd table the watched number belongs to. A
    /// forked child inherits the epoll fd, but closing *its* copy of a watched
    /// fd must not drop the parent's registration (Linux keeps it while any
    /// reference to the file is open) — Ruby's fork child closes the inherited
    /// timer eventfd, which otherwise left the parent's timer thread deaf.
    owner: i32,
}

/// How many epoll instances deep nesting may go: Linux's `EP_MAX_NESTS`
/// (an `EPOLL_CTL_ADD` making a longer chain fails with `ELOOP`).
const EPOLL_MAX_NESTS: u32 = 4;

const EPOLLET: u32 = 0x8000_0000;
const EPOLLONESHOT: u32 = 0x4000_0000;

/// One watch of an [`Kernel::epoll_scan`].
struct EpollScan {
    fd: i32,
    w: EpollWatch,
    /// Its readiness, cut to the events asked for.
    ready: u32,
    /// Its edge-trigger level now.
    level: u64,
    /// Whether `epoll_wait` reports it now.
    deliver: bool,
}

/// One `epoll_create1` instance: fd -> interest, keyed by the watched fd
/// number (fd numbers are per-process, but an epoll instance only ever
/// watches fds from the process that created it, so this is unambiguous).
#[derive(Debug, Default)]
pub(super) struct EpollInst {
    interest: BTreeMap<i32, EpollWatch>,
}

impl PollFds {
    /// `fcntl(F_SETFL, O_NONBLOCK)` on an eventfd/timerfd.
    pub(super) fn set_nonblock(&mut self, fd: &super::Fd, nb: bool) {
        match fd {
            super::Fd::Eventfd(i) => {
                if let Some(e) = self.eventfds.get_mut(*i) {
                    e.nonblock = nb;
                }
            }
            super::Fd::Timerfd(i) => {
                if let Some(t) = self.timerfds.get_mut(*i) {
                    t.nonblock = nb;
                }
            }
            super::Fd::Signalfd(i) => {
                if let Some(s) = self.signalfds.get_mut(*i) {
                    s.nonblock = nb;
                }
            }
            _ => {}
        }
    }

    /// Bytes an `ioctl(FIONREAD)` reports for an eventfd/timerfd: a full 8-byte
    /// counter word when it is signalled (its `read` returns 8 bytes), else 0.
    pub(super) fn readable_bytes(&self, fd: &super::Fd) -> u64 {
        match fd {
            super::Fd::Eventfd(i) => {
                u64::from(self.eventfds.get(*i).is_some_and(|e| e.count > 0)) * 8
            }
            super::Fd::Timerfd(i) => {
                u64::from(self.timerfds.get(*i).is_some_and(|t| t.expirations > 0)) * 8
            }
            // signalfd readability depends on the process's pending mask, not
            // available here — poll (`fd_ready`, which has `cx`) is the real path.
            _ => 0,
        }
    }

    /// Whether `fd` is an older snapshot's inotify descriptor (see
    /// [`EventFdInst`]), which took any watch and never reported one.
    pub(super) fn is_old_inotify(&self, fd: &super::Fd) -> bool {
        matches!(fd, super::Fd::Eventfd(i) if self.eventfds.get(*i).is_some_and(|e| e.inotify))
    }

    /// `fcntl(F_GETFL)` on an eventfd/timerfd.
    pub(super) fn is_nonblock(&self, fd: &super::Fd) -> bool {
        match fd {
            super::Fd::Eventfd(i) => self.eventfds.get(*i).is_some_and(|e| e.nonblock),
            super::Fd::Timerfd(i) => self.timerfds.get(*i).is_some_and(|t| t.nonblock),
            super::Fd::Signalfd(i) => self.signalfds.get(*i).is_some_and(|s| s.nonblock),
            _ => false,
        }
    }
}

/// Install the `p`-variant poll sigmask (`ppoll`/`pselect6`/`epoll_pwait`): for
/// the duration of the wait the caller's signal mask is replaced with `*mask_ptr`,
/// then restored — atomically, so a signal the caller blocked to avoid a race can
/// interrupt only during the poll. Reuses the `sigsuspend_prev` temp-mask slot
/// (they are mutually exclusive): the mask is re-installed on each re-trap and the
/// original is restored by `deliver_pending_signals` when the wait ends (or taken
/// as the delivered handler's `uc_sigmask` on interruption). A null `mask_ptr` is
/// a no-op (plain poll/select/epoll_wait).
pub(super) fn install_poll_sigmask(cx: &mut ServiceCtx, mask_ptr: u64, mem: &GuestMemory) {
    if mask_ptr == 0 {
        return;
    }
    let Ok(mask) = mem.read_u64(mask_ptr) else {
        return;
    };
    if cx.cur.sigsuspend_prev.is_none() {
        cx.cur.sigsuspend_prev = Some(cx.cur.blocked);
    }
    cx.cur.blocked = mask;
}

/// Nanoseconds since the UNIX epoch on the host wall clock. Routed through
/// [`crate::clock`] — the platform-safe source that also works on
/// wasm32-unknown-unknown (which has no `std::time` clock and would otherwise
/// panic "time not implemented on this platform" the first time the demo's
/// pump loop consulted a poll/timeout deadline).
pub(super) fn now_ns() -> u128 {
    crate::clock::now_unix().as_nanos()
}

fn read_u16(mem: &GuestMemory, addr: u64) -> Option<u16> {
    let b = mem.read_vec(addr, 2).ok()?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

fn write_u16(mem: &mut GuestMemory, addr: u64, v: u16) -> bool {
    mem.write(addr, &v.to_le_bytes()).is_ok()
}

/// Read a `struct timespec { i64 tv_sec; i64 tv_nsec; }` (16 bytes).
fn read_timespec(mem: &GuestMemory, ptr: u64) -> Option<(u64, u64)> {
    let sec = mem.read_u64(ptr).ok()?;
    let nsec = mem.read_u64(ptr + 8).ok()?;
    Some((sec, nsec))
}

/// Convert a `timespec` duration to whole milliseconds, rounding a non-zero
/// sub-millisecond remainder up to 1 (so a tiny timeout still parks briefly
/// rather than collapsing to the zero-timeout "poll and return" case).
///
/// `None` for a `timespec` Linux refuses with `EINVAL` (a negative `tv_sec`,
/// or a `tv_nsec` outside `0..1_000_000_000`); a duration too long to count
/// in milliseconds is as long as one can be.
fn timespec_to_ms(sec: u64, nsec: u64) -> Option<i64> {
    if (sec as i64) < 0 || nsec >= 1_000_000_000 {
        return None;
    }
    let ms = sec.saturating_mul(1000).saturating_add(nsec / 1_000_000);
    Some(if ms == 0 && nsec > 0 {
        1
    } else {
        ms.min(i64::MAX as u64) as i64
    })
}

/// Write a `struct timespec` (16 bytes).
fn write_timespec(mem: &mut GuestMemory, ptr: u64, sec: u64, nsec: u64) -> bool {
    mem.write(ptr, &sec.to_le_bytes()).is_ok() && mem.write(ptr + 8, &nsec.to_le_bytes()).is_ok()
}

/// Number of `u64` words a `fd_set` covering `nfds` descriptors spans.
fn fdset_word_count(nfds: u64) -> u64 {
    nfds.div_ceil(64)
}

/// Read an `fd_set` into one bool per descriptor `0..nfds`. A null pointer
/// means "no fds requested" (all `false`), matching `select`/`pselect6`.
fn read_fdset(mem: &GuestMemory, ptr: u64, nfds: u64) -> Option<Vec<bool>> {
    if ptr == 0 {
        return Some(vec![false; nfds as usize]);
    }
    let mut bits = Vec::with_capacity(nfds as usize);
    for i in 0..nfds {
        let word = mem.read_u64(ptr + (i / 64) * 8).ok()?;
        bits.push(word & (1u64 << (i % 64)) != 0);
    }
    Some(bits)
}

/// Write an `fd_set` from one bool per descriptor. A null pointer is a no-op.
fn write_fdset(mem: &mut GuestMemory, ptr: u64, nfds: u64, bits: &[bool]) -> bool {
    if ptr == 0 {
        return true;
    }
    let words = fdset_word_count(nfds) as usize;
    let mut out = vec![0u64; words];
    for (i, &b) in bits.iter().enumerate() {
        if b {
            out[i / 64] |= 1u64 << (i % 64);
        }
    }
    for (w, val) in out.iter().enumerate() {
        if mem.write(ptr + (w as u64) * 8, &val.to_le_bytes()).is_err() {
            return false;
        }
    }
    true
}

impl Kernel {
    /// The readiness mask (`POLLIN`/`POLLOUT`/`POLLERR`/`POLLHUP`/`POLLNVAL`)
    /// of guest fd `fd_num` right now. `POLLNVAL` if the fd is not open.
    ///
    /// Takes `net`, `pipes`, and `pf`: socket readiness lives in `net`, pipe
    /// readiness in `pipes`, eventfd/timerfd readiness in `pf` (the peeled
    /// pollfds subsystem). Callers acquire `net` then `pipes` then `pollfds`
    /// once around the whole scan — always *after* `sh` (strict order
    /// sh → net → pipes → pollfds) — and pass all three in. `pf` is the
    /// innermost lock, so nothing is acquired below it here.
    fn fd_ready(
        &self,
        net: &mut Net,
        pipes: &[Pipe],
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        fd_num: i32,
    ) -> u32 {
        self.fd_ready_at(net, pipes, pf, cx, fd_num, 0)
    }

    /// The readiness (`POLLIN`, `POLLOUT`, `POLLERR`, `POLLHUP`, `POLLNVAL`)
    /// of each of the caller's `fds` now, as `poll` sees it: for a Darwin
    /// kqueue's `EVFILT_READ`/`EVFILT_WRITE`. Takes `net`, `pipes` and
    /// `pollfds` (the caller holds none of them, nor anything after them).
    #[cfg(feature = "darwin")]
    pub(super) fn fds_readiness(&self, cx: &mut ServiceCtx, fds: &[i32]) -> Vec<u32> {
        let mut net = self.net.lock().unwrap();
        let pipes = self.pipes.lock().unwrap();
        let mut pf = self.pollfds.lock().unwrap();
        fds.iter()
            .map(|&fd| self.fd_ready(&mut net, &pipes, &mut pf, cx, fd))
            .collect()
    }

    /// [`Kernel::fd_ready`] for an fd `depth` epoll instances down (an
    /// epoll watched by an epoll…): an epoll fd's readiness is its own scan.
    fn fd_ready_at(
        &self,
        net: &mut Net,
        pipes: &[Pipe],
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        fd_num: i32,
        depth: u32,
    ) -> u32 {
        let Some(fd) = cx.cur.fds.get(fd_num).cloned() else {
            return POLLNVAL;
        };
        match fd {
            // Host stdin readiness isn't tracked; assume data may be waiting.
            Fd::Stdin => POLLIN,
            // The host streams: writable while their buffer has room.
            Fd::Stdout => {
                if self.host_out.writable(0) {
                    POLLOUT
                } else {
                    0
                }
            }
            Fd::Stderr => {
                if self.host_out.writable(1) {
                    POLLOUT
                } else {
                    0
                }
            }
            // Regular files/dirs never block in this kernel; the console
            // terminal is treated alike (input readiness isn't tracked).
            Fd::File { .. } | Fd::Dir { .. } | Fd::ProcMem { .. } | Fd::Tty => POLLIN | POLLOUT,
            // Nothing is ever pending: the device completes work as it's
            // submitted (and sends no DRM events).
            #[cfg(feature = "gpu")]
            Fd::Drm(_) => POLLOUT,
            // An NVIDIA device: what the host's says (events waiting); one
            // not ready is remembered for the idle scheduler to wait on.
            #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
            Fd::Nvidia(ref f) => self.nvidia_ready(f) | POLLOUT,
            // The display's events, an input device's.
            Fd::Device(ref d) => d.poll(),
            // A dma-buf's implicit fences are always signalled.
            #[cfg(feature = "gpu")]
            Fd::DmaBuf(_) => POLLIN | POLLOUT,
            // So is every fence.
            #[cfg(feature = "gpu")]
            Fd::SyncFile(_) => POLLIN,
            // A host-bridged socket gets a precise readable answer (a peek);
            // in-VM loopback sockets stay best-effort always-ready, since
            // their queues aren't observable from here.
            Fd::Socket { sock, end } => self.sock_readiness(net, sock, end),
            // A FIFO opened O_RDWR is its own writer: never at EOF, and
            // writable while there's room.
            Fd::PipeRead(i, Some(o)) if o.rdwr() => {
                let p = &pipes[i];
                let mut m = if p.buf.is_empty() { 0 } else { POLLIN };
                if p.buf.len() < p.capacity {
                    m |= POLLOUT;
                }
                m
            }
            Fd::PipeRead(i, ..) => {
                let p = &pipes[i];
                if !p.buf.is_empty() {
                    POLLIN
                } else if p.writers == 0 {
                    // EOF: the writer is gone and the buffer is drained. Linux
                    // reports POLLHUP *without* POLLIN here (POLLIN means data is
                    // available; at EOF a read returns 0) — confirmed by probing a
                    // real host. A poller watching POLLIN still wakes, since poll
                    // always reports POLLHUP regardless of the requested mask.
                    POLLHUP
                } else {
                    0
                }
            }
            Fd::PipeWrite(i, ..) => {
                // Writable while there's room; a vanished read end adds POLLERR
                // on top (POLLOUT | POLLERR, not POLLERR alone), the readiness a
                // real host reports here.
                if pipes[i].readers == 0 {
                    POLLOUT | POLLERR
                } else if pipes[i].buf.len() < pipes[i].capacity {
                    POLLOUT
                } else {
                    0
                }
            }
            Fd::Eventfd(i) => {
                let mut m = POLLOUT;
                if pf.eventfds[i].count > 0 {
                    m |= POLLIN;
                }
                m
            }
            // Readable while events are queued (`inotify_poll`).
            Fd::Inotify(file) => {
                if file.readable() {
                    POLLIN | POLLRDNORM
                } else {
                    0
                }
            }
            Fd::Timerfd(i) => {
                self.update_timerfd(pf, i);
                if pf.timerfds[i].expirations > 0 || pf.timerfds[i].cancel_pending {
                    POLLIN
                } else {
                    0
                }
            }
            // A signalfd is readable when the owning process has a pending signal
            // in its mask (the process blocks those so they stay pending).
            Fd::Signalfd(i) => {
                let mask = pf.signalfds.get(i).map_or(0, |s| s.mask);
                if cx.cur.pending & mask != 0 {
                    POLLIN
                } else {
                    0
                }
            }
            // A pidfd is readable (POLLIN) once its target process has exited.
            Fd::Pidfd(i) => {
                if pf.pidfds.get(i).is_some_and(|p| p.exited) {
                    POLLIN
                } else {
                    0
                }
            }
            // A message queue: readable with a message, writable with room.
            Fd::Mqueue { q, .. } => pf.mq_ready(q),
            // A seccomp listener: notifications to receive, to answer.
            Fd::SeccompNotify(ref l) => l.listener().poll(),
            // An epoll instance is readable while an `epoll_wait` on it
            // would return something (Linux: its ready list isn't empty);
            // never writable. Loops can't be made (`EPOLL_CTL_ADD` refuses
            // them), and the depth bound keeps a scan finite regardless.
            Fd::Epoll(j) => {
                if depth < EPOLL_MAX_NESTS + 1
                    && self
                        .epoll_scan(net, pipes, pf, cx, j, depth + 1)
                        .iter()
                        .any(|c| c.deliver)
                {
                    POLLIN
                } else {
                    0
                }
            }
            Fd::Namespace { .. } | Fd::DeviceFilter(_) => 0,
            // Pseudo-terminal ends — `ptys` is the innermost lock (after
            // pollfds), so acquiring it here keeps the order consistent.
            Fd::PtyMaster(i) => self.ptys.lock().unwrap().master_ready(i),
            Fd::PtySlave(i) => self.ptys.lock().unwrap().slave_ready(i),
        }
    }

    /// Decide what a timed wait with no ready fd should do. Returns `true` if
    /// the caller should return "timed out" (0 ready) — either because the
    /// deadline has now passed, or (defensively) `timeout_ms == 0`. Returns
    /// `false` after arranging to park (`self.block = true`); a negative
    /// `timeout_ms` means "wait forever" and always parks.
    ///
    /// The absolute deadline lives on `cur.wake_deadline`, seeded on the first
    /// call and re-checked on every re-trap of the same blocking syscall (the
    /// guest PC never advanced past the `svc`). [`Kernel::service`] clears it
    /// once the syscall finally completes.
    #[allow(clippy::unused_self)]
    fn block_or_timeout(&self, cx: &mut ServiceCtx, timeout_ms: i64) -> bool {
        let timeout_ns = u128::try_from(timeout_ms).ok().map(|ms| ms * 1_000_000);
        self.block_or_timeout_ns(cx, timeout_ns)
    }

    /// [`Kernel::block_or_timeout`] to the nanosecond (`select`'s timeval and
    /// `pselect6`'s timespec are finer than poll's milliseconds); `None`
    /// waits forever.
    #[allow(clippy::unused_self)]
    fn block_or_timeout_ns(&self, cx: &mut ServiceCtx, timeout_ns: Option<u128>) -> bool {
        if timeout_ns == Some(0) {
            return true;
        }
        // poll/ppoll/epoll_wait are never restarted after a signal (Linux returns
        // EINTR regardless of SA_RESTART) — a restart would silently reset the
        // remaining timeout.
        cx.restartable = false;
        let Some(timeout_ns) = timeout_ns else {
            cx.block = true;
            return false;
        };
        let now = now_ns();
        match cx.cur.wake_deadline {
            Some(dl) if now >= dl => {
                cx.cur.wake_deadline = None;
                true
            }
            Some(_) => {
                cx.block = true;
                false
            }
            None => {
                cx.cur.wake_deadline = Some(now + timeout_ns);
                cx.block = true;
                false
            }
        }
    }

    // ---- poll / ppoll -------------------------------------------------

    /// `poll(fds, nfds, timeout_ms)`.
    pub(super) fn sys_poll(
        &self,
        cx: &mut ServiceCtx,
        fds_ptr: u64,
        nfds: u64,
        timeout_ms: i64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const STRIDE: u64 = 8; // struct pollfd { int fd; short events; short revents; }
        // More descriptors than a process can hold is EINVAL on Linux.
        if nfds > super::sys_misc::NOFILE_HARD_CAP {
            return err(Errno::EINVAL);
        }
        let mut entries = Vec::with_capacity(nfds as usize);
        for i in 0..nfds {
            let addr = fds_ptr + i * STRIDE;
            let Ok(fd_raw) = mem.read_u32(addr) else {
                return err(Errno::EFAULT);
            };
            let Some(events) = read_u16(mem, addr + 4) else {
                return err(Errno::EFAULT);
            };
            entries.push((addr, fd_raw as i32, events));
        }

        // Readiness lives in `net` (sockets), `pipes` (pipes), and `pollfds`
        // (eventfds/timerfds): take all three once for the whole scan, after
        // `sh` (held by `dispatch_shared`) and in strict order
        // (sh → net → pipes → pollfds), and drop them when the loop ends.
        let mut net = self.net.lock().unwrap();
        let pipes = self.pipes.lock().unwrap();
        let mut pf = self.pollfds.lock().unwrap();
        let mut ready_count = 0i64;
        for (addr, fd, events) in entries {
            let revents = if fd < 0 {
                0
            } else {
                self.fd_ready(&mut net, &pipes, &mut pf, cx, fd)
                    & (u32::from(events) | POLLERR | POLLHUP | POLLNVAL)
            };
            if !write_u16(mem, addr + 6, revents as u16) {
                return err(Errno::EFAULT);
            }
            if revents != 0 {
                ready_count += 1;
            }
        }

        if ready_count > 0 {
            return ready_count;
        }
        self.block_or_timeout(cx, timeout_ms);
        0
    }

    /// `ppoll(fds, nfds, timeout, sigmask, sigsetsize)`. The sigmask, if given, is
    /// installed for the duration of the wait (see [`install_poll_sigmask`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_ppoll(
        &self,
        cx: &mut ServiceCtx,
        fds_ptr: u64,
        nfds: u64,
        timeout_ts: u64,
        sigmask: u64,
        _sigsetsize: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let timeout_ms = if timeout_ts == 0 {
            -1
        } else {
            let Some((sec, nsec)) = read_timespec(mem, timeout_ts) else {
                return err(Errno::EFAULT);
            };
            let Some(ms) = timespec_to_ms(sec, nsec) else {
                return err(Errno::EINVAL);
            };
            ms
        };
        install_poll_sigmask(cx, sigmask, mem);
        self.sys_poll(cx, fds_ptr, nfds, timeout_ms, mem)
    }

    // ---- select / pselect6 ---------------------------------------------

    /// Shared `select`/`pselect6` body: compute readiness for every fd named
    /// in `r`/`w`/`e`, write the ready subsets back, and return the total
    /// count set across all three sets. With none ready it waits up to
    /// `timeout_ns` (`None`: forever), and at the deadline returns 0 with the
    /// sets cleared. Either way, like Linux, it tells `remaining` (the
    /// caller's timeout, written back by it) how much of the wait is left.
    #[allow(clippy::too_many_arguments)]
    fn sys_select_core(
        &self,
        cx: &mut ServiceCtx,
        nfds: u64,
        r: u64,
        w: u64,
        e: u64,
        timeout_ns: Option<u128>,
        remaining: &mut u128,
        mem: &mut GuestMemory,
    ) -> i64 {
        // A negative count is EINVAL; beyond the highest possible fd, Linux just
        // ignores the rest.
        if nfds as u32 > i32::MAX as u32 {
            return err(Errno::EINVAL);
        }
        let nfds = nfds.min(super::sys_misc::NOFILE_HARD_CAP);
        let Some(rbits) = read_fdset(mem, r, nfds) else {
            return err(Errno::EFAULT);
        };
        let Some(wbits) = read_fdset(mem, w, nfds) else {
            return err(Errno::EFAULT);
        };
        let Some(ebits) = read_fdset(mem, e, nfds) else {
            return err(Errno::EFAULT);
        };

        let mut rout = vec![false; nfds as usize];
        let mut wout = vec![false; nfds as usize];
        let mut eout = vec![false; nfds as usize];
        let mut total = 0i64;
        // Readiness lives in `net` (sockets), `pipes` (pipes), and `pollfds`
        // (eventfds/timerfds): take all three once for the whole scan, after
        // `sh` (held by `dispatch_shared`) and in strict order
        // (sh → net → pipes → pollfds), and drop them when the loop ends.
        let mut net = self.net.lock().unwrap();
        let pipes = self.pipes.lock().unwrap();
        let mut pf = self.pollfds.lock().unwrap();
        for fd in 0..nfds as usize {
            if !rbits[fd] && !wbits[fd] && !ebits[fd] {
                continue;
            }
            let ready = self.fd_ready(&mut net, &pipes, &mut pf, cx, fd as i32);
            if rbits[fd] && ready & (POLLIN | POLLHUP) != 0 {
                rout[fd] = true;
                total += 1;
            }
            if wbits[fd] && ready & POLLOUT != 0 {
                wout[fd] = true;
                total += 1;
            }
            if ebits[fd] && ready & POLLERR != 0 {
                eout[fd] = true;
                total += 1;
            }
        }

        // select(2), like poll, always fails with EINTR after a handler.
        if total > 0 || self.block_or_timeout_ns(cx, timeout_ns) {
            if !write_fdset(mem, r, nfds, &rout)
                || !write_fdset(mem, w, nfds, &wout)
                || !write_fdset(mem, e, nfds, &eout)
            {
                return err(Errno::EFAULT);
            }
            *remaining = match (timeout_ns, cx.cur.wake_deadline) {
                (Some(_), Some(dl)) => dl.saturating_sub(now_ns()),
                (Some(t), None) if total > 0 => t,
                _ => 0,
            };
            return total;
        }
        0
    }

    /// `pselect6(nfds, readfds, writefds, exceptfds, timeout, sigmask)`. Its 6th
    /// argument is *indirect* — a pointer to `{ const sigset_t *ss; size_t ss_len }`
    /// (the syscall's 7th logical arg packed behind a pointer) — so it is
    /// dereferenced to reach the mask, then installed for the wait.
    #[allow(clippy::too_many_arguments)] // one parameter per syscall argument
    pub(super) fn sys_pselect6(
        &self,
        cx: &mut ServiceCtx,
        nfds: u64,
        r: u64,
        w: u64,
        e: u64,
        timeout_ts: u64,
        sigmask: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let timeout_ns = if timeout_ts == 0 {
            None
        } else {
            let Some((sec, nsec)) = read_timespec(mem, timeout_ts) else {
                return err(Errno::EFAULT);
            };
            if (sec as i64) < 0 || nsec >= 1_000_000_000 {
                return err(Errno::EINVAL);
            }
            Some(u128::from(sec) * 1_000_000_000 + u128::from(nsec))
        };
        // Deref the argpack: `ss` is the sigset pointer at offset 0.
        if sigmask != 0
            && let Ok(ss) = mem.read_u64(sigmask)
        {
            install_poll_sigmask(cx, ss, mem);
        }
        let mut left = 0;
        let ret = self.sys_select_core(cx, nfds, r, w, e, timeout_ns, &mut left, mem);
        if timeout_ns.is_some() && !cx.block && ret >= 0 {
            let (sec, nsec) = ((left / 1_000_000_000) as u64, (left % 1_000_000_000) as u64);
            if !write_timespec(mem, timeout_ts, sec, nsec) {
                return err(Errno::EFAULT);
            }
        }
        ret
    }

    /// The legacy `select(nfds, readfds, writefds, exceptfds, timeout)`
    /// (x86-64 only); `timeout` is a `struct timeval { i64 sec; i64 usec; }`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_select(
        &self,
        cx: &mut ServiceCtx,
        nfds: u64,
        r: u64,
        w: u64,
        e: u64,
        timeout_tv: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let timeout_ns = if timeout_tv == 0 {
            None
        } else {
            let (Ok(sec), Ok(usec)) = (mem.read_u64(timeout_tv), mem.read_u64(timeout_tv + 8))
            else {
                return err(Errno::EFAULT);
            };
            // Linux folds whole seconds out of `tv_usec`; only a negative
            // field is invalid.
            if (sec as i64) < 0 || (usec as i64) < 0 {
                return err(Errno::EINVAL);
            }
            Some(u128::from(sec) * 1_000_000_000 + u128::from(usec) * 1000)
        };
        let mut left = 0;
        let ret = self.sys_select_core(cx, nfds, r, w, e, timeout_ns, &mut left, mem);
        // Linux's select writes back how much of the timeout is left.
        if timeout_ns.is_some() && !cx.block && ret >= 0 {
            let usec = left.div_ceil(1000);
            let (sec, usec) = ((usec / 1_000_000) as u64, (usec % 1_000_000) as u64);
            if !write_timespec(mem, timeout_tv, sec, usec) {
                return err(Errno::EFAULT);
            }
        }
        ret
    }

    // ---- epoll ------------------------------------------------------------

    /// `(data_offset, struct_size)` of `struct epoll_event` for the guest
    /// arch: x86-64's is `__attribute__((packed))` (12 bytes); every other
    /// arch (aarch64 included) naturally aligns the 8-byte `data` union to a
    /// 16-byte struct.
    fn epoll_event_layout(&self) -> (u64, u64) {
        match self.arch {
            Arch::X86_64 => (4, 12),
            Arch::Aarch64 => (8, 16),
        }
    }

    fn read_epoll_event(&self, mem: &GuestMemory, ptr: u64) -> Option<(u32, u64)> {
        let events = mem.read_u32(ptr).ok()?;
        let (data_off, _) = self.epoll_event_layout();
        let data = mem.read_u64(ptr + data_off).ok()?;
        Some((events, data))
    }

    fn write_epoll_event(&self, mem: &mut GuestMemory, ptr: u64, events: u32, data: u64) -> bool {
        let (data_off, _) = self.epoll_event_layout();
        mem.write(ptr, &events.to_le_bytes()).is_ok()
            && mem.write(ptr + data_off, &data.to_le_bytes()).is_ok()
    }

    /// `epoll_create`/`epoll_create1(flags)` — a fresh, empty interest set.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_epoll_create1(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        flags: u64,
    ) -> i64 {
        let idx = pf.epolls.len();
        pf.epolls.push(EpollInst::default());
        let fd = cx.cur.fds.alloc(Fd::Epoll(idx));
        cx.cur.fds.set_cloexec(fd, flags & 0o2000000 != 0); // EPOLL_CLOEXEC
        i64::from(fd)
    }

    /// Drop fd `fd` (just closed, or replaced by `dup2`) from the interest of
    /// every epoll instance this process holds. Linux removes a registration
    /// when its file is closed; keyed by fd number here, a stale one would
    /// make the next `EPOLL_CTL_ADD` of a reused number fail with `EEXIST`
    /// (nginx's second connection) and report events for the wrong file.
    /// Only this process's own registrations go: one made by the parent of a
    /// fork (on the shared instance) names the parent's still-open file.
    pub(super) fn epoll_forget(&self, cx: &ServiceCtx, fd: i32) {
        let mut pf = self.pollfds.lock().unwrap();
        for f in cx.cur.fds.values() {
            if let Fd::Epoll(idx) = f
                && let Some(ep) = pf.epolls.get_mut(*idx)
                && ep.interest.get(&fd).is_some_and(|w| w.owner == cx.cur.tgid)
            {
                ep.interest.remove(&fd);
            }
        }
    }

    /// `epoll_ctl(epfd, op, fd, event)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_epoll_ctl(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        epfd: u64,
        op: u64,
        fd: u64,
        event_ptr: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const EPOLL_CTL_ADD: u64 = 1;
        const EPOLL_CTL_DEL: u64 = 2;
        const EPOLL_CTL_MOD: u64 = 3;

        let Some(Fd::Epoll(idx)) = cx.cur.fds.get(epfd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        if cx.cur.fds.get(fd as i32).is_none() {
            return err(Errno::EBADF);
        }
        let target = fd as i32;
        match op {
            EPOLL_CTL_ADD => {
                if pf.epolls[idx].interest.contains_key(&target) {
                    return err(Errno::EEXIST);
                }
                // An epoll in an epoll: not itself, no loop, not too deep.
                if let Some(Fd::Epoll(to)) = cx.cur.fds.get(target) {
                    if *to == idx {
                        return err(Errno::EINVAL);
                    }
                    if Self::epoll_loop_check(pf, cx, idx, *to) {
                        return err(Errno::ELOOP);
                    }
                }
                let Some((events, data)) = self.read_epoll_event(mem, event_ptr) else {
                    return err(Errno::EFAULT);
                };
                pf.epolls[idx].interest.insert(
                    target,
                    EpollWatch {
                        events,
                        data,
                        last_level: 0,
                        disarmed: false,
                        reported: 0,
                        owner: cx.cur.tgid,
                    },
                );
                0
            }
            EPOLL_CTL_MOD => {
                if !pf.epolls[idx].interest.contains_key(&target) {
                    return err(Errno::ENOENT);
                }
                let Some((events, data)) = self.read_epoll_event(mem, event_ptr) else {
                    return err(Errno::EFAULT);
                };
                pf.epolls[idx].interest.insert(
                    target,
                    EpollWatch {
                        events,
                        data,
                        last_level: 0,
                        disarmed: false,
                        reported: 0,
                        owner: cx.cur.tgid,
                    },
                );
                0
            }
            EPOLL_CTL_DEL => {
                if pf.epolls[idx].interest.remove(&target).is_none() {
                    return err(Errno::ENOENT);
                }
                0
            }
            _ => err(Errno::EINVAL),
        }
    }

    /// `epoll_wait`/`epoll_pwait(epfd, events, maxevents, timeout_ms, ...)`.
    /// The `epoll_pwait` sigmask argument is accepted but not honored.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_epoll_wait(
        &self,
        cx: &mut ServiceCtx,
        epfd: u64,
        events_ptr: u64,
        maxevents: u64,
        timeout_ms: i64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let Some(Fd::Epoll(idx)) = cx.cur.fds.get(epfd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        if maxevents == 0 {
            return err(Errno::EINVAL);
        }

        let (_, stride) = self.epoll_event_layout();
        let mut n = 0u64;
        // Readiness lives in `net` (sockets), `pipes` (pipes), and `pollfds`
        // (the interest set itself plus eventfd/timerfd readiness): take all
        // three once for the whole scan, after `sh` (held by `dispatch_shared`)
        // and in strict order (sh → net → pipes → pollfds), and drop them when
        // the loop ends.
        let mut net = self.net.lock().unwrap();
        let pipes = self.pipes.lock().unwrap();
        let mut pf = self.pollfds.lock().unwrap();
        let computed = self.epoll_scan(&mut net, &pipes, &mut pf, cx, idx, 0);
        for c in computed {
            if n >= maxevents {
                break;
            }
            // Edge-triggered: always record the level (even when not ready)
            // so a drain-then-post re-arms.
            if c.w.events & EPOLLET != 0
                && let Some(e) = pf.epolls[idx].interest.get_mut(&c.fd)
            {
                e.last_level = c.level;
            }
            if !c.deliver {
                continue;
            }
            let addr = events_ptr + n * stride;
            if !self.write_epoll_event(mem, addr, c.ready, c.w.data) {
                return err(Errno::EFAULT);
            }
            n += 1;
            let now = net.tick();
            if let Some(e) = pf.epolls[idx].interest.get_mut(&c.fd) {
                e.reported = now;
                // EPOLLONESHOT: disable the watch until EPOLL_CTL_MOD re-arms it.
                if c.w.events & EPOLLONESHOT != 0 {
                    e.disarmed = true;
                }
            }
        }

        if n > 0 {
            return n as i64;
        }
        self.block_or_timeout(cx, timeout_ms);
        0
    }

    /// One scan of epoll instance `idx`'s interest list, in ready-list
    /// order, changing nothing: each watch with its readiness, its
    /// edge-trigger level and whether `epoll_wait` would report it now.
    /// `depth` is how many epolls up this one is being looked at from (0:
    /// the `epoll_wait`ed one).
    fn epoll_scan(
        &self,
        net: &mut Net,
        pipes: &[Pipe],
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        idx: usize,
        depth: u32,
    ) -> Vec<EpollScan> {
        let Some(ep) = pf.epolls.get(idx) else {
            return Vec::new();
        };
        let watches: Vec<(i32, EpollWatch)> = ep
            .interest
            .iter()
            .filter(|(_, w)| !w.disarmed) // an EPOLLONESHOT watch that already fired
            .map(|(&fd, &w)| (fd, w))
            .collect();
        let mut computed: Vec<(EpollScan, u64)> = Vec::with_capacity(watches.len());
        for (fd, w) in watches {
            let ready =
                self.fd_ready_at(net, pipes, pf, cx, fd, depth) & (w.events | POLLERR | POLLHUP);
            // Edge level: a counter fd's count (so a fresh post is a new edge even
            // when it stays signalled); the readiness mask for everything else.
            let level = match cx.cur.fds.get(fd) {
                Some(Fd::Eventfd(i)) => pf.eventfds.get(*i).map_or(0, |e| e.count),
                Some(Fd::Timerfd(i)) => pf.timerfds.get(*i).map_or(0, |t| t.expirations),
                // An inotify instance: its count of events ever queued, so
                // one arriving after a read is a new edge.
                Some(Fd::Inotify(file)) => (file.level() << 32) | u64::from(ready),
                // A socket: its mask plus a count of data moved through it, so
                // an arrival after a read is a new edge even when the mask
                // didn't change (see `Sock::edge_seq`).
                Some(Fd::Socket { sock, .. }) => (net.edge_seq(*sock) << 32) | u64::from(ready),
                // A pipe's read end, likewise with its count of writes.
                Some(Fd::PipeRead(i, ..)) => {
                    (pipes.get(*i).map_or(0, |p| p.writes) << 32) | u64::from(ready)
                }
                _ => u64::from(ready),
            };
            // Ready-list position: when the fd last had an event, or was last
            // reported if that is later. Only sockets carry event stamps;
            // other fds keep fd order among themselves.
            let since = match cx.cur.fds.get(fd) {
                Some(Fd::Socket { sock, .. }) => net.last_event(*sock),
                _ => 0,
            }
            .max(w.reported);
            // Edge-triggered (`EPOLLET`): report only when the fd's level
            // *changed* since the previous scan, not on the raw level. A
            // persistently-ready fd (libuv's async eventfd, left signalled)
            // otherwise re-fires on every wait, so `epoll_pwait2` never
            // blocks and the loop spins; the level comparison still catches
            // each new post.
            let deliver = if w.events & EPOLLET != 0 {
                ready != 0 && level != w.last_level
            } else {
                ready != 0
            };
            computed.push((
                EpollScan {
                    fd,
                    w,
                    ready,
                    level,
                    deliver,
                },
                since,
            ));
        }
        // Oldest first, as Linux's FIFO ready list hands them out (stable, so
        // ties keep fd order).
        computed.sort_by_key(|c| c.1);
        computed.into_iter().map(|c| c.0).collect()
    }

    /// Whether `EPOLL_CTL_ADD` of epoll instance `to` into `into` would make
    /// a loop or a chain deeper than Linux allows (`ep_loop_check`: the
    /// epolls below `to`, plus the link, plus the epolls above `into`, at
    /// most [`EPOLL_MAX_NESTS`] links). Nesting is resolved through the
    /// caller's descriptors, as the interest lists are keyed by its fds.
    fn epoll_loop_check(pf: &PollFds, cx: &ServiceCtx, into: usize, to: usize) -> bool {
        // Height below `i`, or None on reaching `into` (a loop) or going
        // past the limit.
        fn down(
            i: usize,
            depth: u32,
            into: usize,
            children: &dyn Fn(usize) -> Vec<usize>,
        ) -> Option<u32> {
            let mut h = 0;
            for c in children(i) {
                if c == into || depth > EPOLL_MAX_NESTS {
                    return None;
                }
                h = h.max(down(c, depth + 1, into, children)? + 1);
                if h > EPOLL_MAX_NESTS {
                    return None;
                }
            }
            Some(h)
        }
        // Height above `i`: the longest chain of epolls watching it (no
        // loops exist: every link was checked as it was made).
        fn up(i: usize, depth: u32, parents: &dyn Fn(usize) -> Vec<usize>) -> u32 {
            if depth > EPOLL_MAX_NESTS {
                return depth;
            }
            parents(i)
                .into_iter()
                .map(|p| up(p, depth + 1, parents) + 1)
                .max()
                .unwrap_or(0)
        }
        // The epoll instances one instance watches directly.
        let children = |i: usize| -> Vec<usize> {
            pf.epolls.get(i).map_or_else(Vec::new, |ep| {
                ep.interest
                    .keys()
                    .filter_map(|fd| match cx.cur.fds.get(*fd) {
                        Some(Fd::Epoll(j)) => Some(*j),
                        _ => None,
                    })
                    .collect()
            })
        };
        let parents = |i: usize| -> Vec<usize> {
            (0..pf.epolls.len())
                .filter(|&p| children(p).contains(&i))
                .collect()
        };
        let Some(depth) = down(to, 0, into, &children) else {
            return true;
        };
        depth + 1 + up(into, 0, &parents) > EPOLL_MAX_NESTS
    }

    /// `epoll_pwait2(epfd, events, maxevents, timeout, sigmask, sigsetsize)` —
    /// like `epoll_pwait` but the timeout is a `struct timespec*`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_epoll_pwait2(
        &self,
        cx: &mut ServiceCtx,
        epfd: u64,
        events_ptr: u64,
        maxevents: u64,
        timeout_ts: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let timeout_ms = if timeout_ts == 0 {
            -1
        } else {
            let Some((sec, nsec)) = read_timespec(mem, timeout_ts) else {
                return err(Errno::EFAULT);
            };
            let Some(ms) = timespec_to_ms(sec, nsec) else {
                return err(Errno::EINVAL);
            };
            ms
        };
        self.sys_epoll_wait(cx, epfd, events_ptr, maxevents, timeout_ms, mem)
    }

    // ---- signalfd -----------------------------------------------------------

    /// `signalfd4(fd, mask, sizemask, flags)` — create (`fd == -1`) or re-target
    /// (an existing signalfd) a descriptor that reports the process's pending
    /// signals in `mask`. The caller is expected to block those signals so they
    /// stay pending (rather than reaching a handler) for the fd to read.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_signalfd4(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        fd: i64,
        mask_ptr: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const SFD_NONBLOCK: u64 = 0o4000;
        let Ok(mask) = mem.read_u64(mask_ptr) else {
            return err(Errno::EFAULT);
        };
        let nonblock = flags & SFD_NONBLOCK != 0;
        if fd == -1 {
            let idx = pf.signalfds.len();
            pf.signalfds.push(SignalFdInst { mask, nonblock });
            let nfd = cx.cur.fds.alloc(Fd::Signalfd(idx));
            cx.cur.fds.set_cloexec(nfd, flags & 0o2000000 != 0); // SFD_CLOEXEC
            return i64::from(nfd);
        }
        // Re-target an existing signalfd (same fd, new mask).
        if let Some(Fd::Signalfd(i)) = cx.cur.fds.get(fd as i32).cloned() {
            if let Some(s) = pf.signalfds.get_mut(i) {
                s.mask = mask;
            }
            return fd;
        }
        err(Errno::EINVAL)
    }

    /// `read(signalfd_fd, buf, count)` — dequeue the pending signals in the fd's
    /// mask, one `struct signalfd_siginfo` (128 bytes) each, and clear their
    /// pending bits. Blocks (or `EAGAIN`) when none are pending.
    #[allow(clippy::unused_self)]
    pub(super) fn read_signalfd(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        i: usize,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if count < 128 {
            return err(Errno::EINVAL);
        }
        let mask = pf.signalfds.get(i).map_or(0, |s| s.mask);
        let mut off = 0u64;
        // Emit one siginfo per pending masked signal, up to what `count` holds.
        while off + 128 <= count {
            let ready = cx.cur.pending & mask;
            if ready == 0 {
                break;
            }
            let sig = ready.trailing_zeros() + 1;
            cx.cur.pending &= !(1u64 << (sig - 1));
            // One queued instance per entry, as a handler would get it; a
            // real-time signal with more queued stays pending for the next.
            let (info, more) = cx.cur.take_siginfo(u64::from(sig));
            if more {
                cx.cur.pending |= 1u64 << (sig - 1);
            }
            let mut si = [0u8; 128];
            si[0..4].copy_from_slice(&sig.to_le_bytes()); // ssi_signo
            if let Some(q) = info {
                si[4..8].copy_from_slice(&q.errno.to_le_bytes()); // ssi_errno
                si[8..12].copy_from_slice(&q.code.to_le_bytes()); // ssi_code
            }
            // seccomp's SIGSYS (`SIL_SYS`): the call address, syscall and
            // arch, which ride in the pid/uid/value slots.
            if let Some(q) = info.filter(|q| sig == 31 && q.code == 1) {
                let call_addr = u64::from(q.pid as u32) | u64::from(q.uid) << 32;
                si[84..88].copy_from_slice(&(q.value as u32).to_le_bytes()); // ssi_syscall
                si[88..96].copy_from_slice(&call_addr.to_le_bytes()); // ssi_call_addr
                si[96..100].copy_from_slice(&((q.value >> 32) as u32).to_le_bytes()); // ssi_arch
            } else if let Some(q) = info {
                si[12..16].copy_from_slice(&q.pid.to_le_bytes()); // ssi_pid
                si[16..20].copy_from_slice(&q.uid.to_le_bytes()); // ssi_uid
                si[44..48].copy_from_slice(&(q.value as u32).to_le_bytes()); // ssi_int
                si[48..56].copy_from_slice(&q.value.to_le_bytes()); // ssi_ptr
                if sig == 17 {
                    // SIGCHLD keeps the child's status where si_status is.
                    si[40..44].copy_from_slice(&(q.value as u32).to_le_bytes()); // ssi_status
                }
            }
            if mem.write(buf + off, &si).is_err() {
                return err(Errno::EFAULT);
            }
            off += 128;
        }
        if off == 0 {
            if pf.signalfds.get(i).is_some_and(|s| s.nonblock) {
                return err(Errno::EAGAIN);
            }
            cx.block = true;
            return 0;
        }
        off as i64
    }

    // ---- eventfd ------------------------------------------------------------

    /// `eventfd`/`eventfd2(initval, flags)`.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_eventfd2(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        initval: u64,
        flags: u64,
    ) -> i64 {
        const EFD_SEMAPHORE: u64 = 1;
        const EFD_NONBLOCK: u64 = 0o4000;
        let idx = pf.eventfds.len();
        pf.eventfds.push(EventFdInst {
            count: initval,
            semaphore: flags & EFD_SEMAPHORE != 0,
            nonblock: flags & EFD_NONBLOCK != 0,
            inotify: false,
        });
        let fd = cx.cur.fds.alloc(Fd::Eventfd(idx));
        cx.cur.fds.set_cloexec(fd, flags & 0o2000000 != 0); // EFD_CLOEXEC
        i64::from(fd)
    }

    /// `read(eventfd_fd, buf, count)` — drain the counter (called from
    /// [`Kernel::sys_read`](super::Kernel)).
    #[allow(clippy::unused_self)]
    pub(super) fn read_eventfd(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        i: usize,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if count < 8 {
            return err(Errno::EINVAL);
        }
        if pf.eventfds[i].count == 0 {
            if pf.eventfds[i].nonblock {
                return err(Errno::EAGAIN);
            }
            cx.block = true;
            return 0;
        }
        let value = if pf.eventfds[i].semaphore {
            pf.eventfds[i].count -= 1;
            1u64
        } else {
            std::mem::replace(&mut pf.eventfds[i].count, 0)
        };
        if mem.write(buf, &value.to_le_bytes()).is_err() {
            return err(Errno::EFAULT);
        }
        8
    }

    /// `write(eventfd_fd, buf, count)` — add to the counter (called from
    /// [`Kernel::sys_write`](super::Kernel)).
    #[allow(clippy::unused_self)]
    pub(super) fn write_eventfd(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        i: usize,
        data: &[u8],
    ) -> i64 {
        if data.len() < 8 {
            return err(Errno::EINVAL);
        }
        let mut b = [0u8; 8];
        b.copy_from_slice(&data[..8]);
        let value = u64::from_le_bytes(b);
        if value == u64::MAX {
            return err(Errno::EINVAL);
        }
        let cur = pf.eventfds[i].count;
        match cur.checked_add(value) {
            Some(sum) if sum < u64::MAX => {
                pf.eventfds[i].count = sum;
                8
            }
            _ if pf.eventfds[i].nonblock => err(Errno::EAGAIN),
            _ => {
                cx.block = true;
                0
            }
        }
    }

    // ---- timerfd ------------------------------------------------------------

    /// `timerfd_create(clockid, flags)`: on `CLOCK_REALTIME`,
    /// `CLOCK_MONOTONIC`, `CLOCK_BOOTTIME` or their `*_ALARM` twins (with
    /// `CAP_WAKE_ALARM`, `EPERM` without), as Linux allows; any other clock or
    /// flag is `EINVAL`. The timer counts down on the host wall clock; the
    /// clock says what an absolute expiry is a time on.
    #[allow(clippy::unused_self)]
    pub(super) fn sys_timerfd_create(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        clockid: u64,
        flags: u64,
    ) -> i64 {
        use super::time::Clock;
        const TFD_NONBLOCK: u64 = 0o4000;
        const TFD_CLOEXEC: u64 = 0o2000000;
        let clock = Clock::decode(clockid);
        let allowed = matches!(
            clock,
            Some(
                Clock::Realtime
                    | Clock::Monotonic
                    | Clock::Boottime
                    | Clock::RealtimeAlarm
                    | Clock::BoottimeAlarm
            )
        );
        if flags as u32 & !((TFD_NONBLOCK | TFD_CLOEXEC) as u32) != 0 || !allowed {
            return err(Errno::EINVAL);
        }
        if clock.is_some_and(Clock::is_alarm) && !Self::may_wake_alarm(cx) {
            return err(Errno::EPERM);
        }
        let idx = pf.timerfds.len();
        pf.timerfds.push(TimerFdInst {
            clock,
            expiry_ns: None,
            interval_ns: 0,
            expirations: 0,
            nonblock: flags & TFD_NONBLOCK != 0,
            ..TimerFdInst::default()
        });
        let fd = cx.cur.fds.alloc(Fd::Timerfd(idx));
        cx.cur.fds.set_cloexec(fd, flags & 0o2000000 != 0); // TFD_CLOEXEC
        i64::from(fd)
    }

    /// Advance timer `i` to the current time: if its deadline has passed,
    /// accumulate the elapsed expiration count and (for a periodic timer)
    /// rearm the deadline, or (for a one-shot) disarm it.
    #[allow(clippy::unused_self)]
    fn update_timerfd(&self, pf: &mut PollFds, i: usize) {
        let Some(expiry) = pf.timerfds[i].expiry_ns else {
            return;
        };
        let now = now_ns();
        if now < expiry {
            return;
        }
        let interval = pf.timerfds[i].interval_ns;
        if let Some(periods) = (now - expiry).checked_div(interval) {
            // Periodic: rearm `elapsed` periods past the missed deadline.
            let elapsed = periods + 1;
            pf.timerfds[i].expirations = pf.timerfds[i]
                .expirations
                .saturating_add(u64::try_from(elapsed).unwrap_or(u64::MAX));
            pf.timerfds[i].expiry_ns = Some(expiry + elapsed * interval);
        } else {
            // `interval == 0`: a one-shot timer, disarmed after firing once.
            pf.timerfds[i].expirations = pf.timerfds[i].expirations.saturating_add(1);
            pf.timerfds[i].expiry_ns = None;
        }
    }

    /// The `(sec, nsec)` remaining until timer `i`'s next expiration (after
    /// bringing its state up to date), or `(0, 0)` while disarmed.
    fn timerfd_remaining(&self, pf: &mut PollFds, i: usize) -> (u64, u64) {
        self.update_timerfd(pf, i);
        match pf.timerfds[i].expiry_ns {
            None => (0, 0),
            Some(exp) => {
                let now = now_ns();
                let rem = exp.saturating_sub(now);
                (
                    u64::try_from(rem / 1_000_000_000).unwrap_or(u64::MAX),
                    (rem % 1_000_000_000) as u64,
                )
            }
        }
    }

    /// `timerfd_settime(fd, flags, new_value, old_value)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_timerfd_settime(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        fd: u64,
        flags: u64,
        new_value: u64,
        old_value: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        const TFD_TIMER_ABSTIME: u64 = 1;
        const TFD_TIMER_CANCEL_ON_SET: u64 = 2;

        if flags as u32 & !((TFD_TIMER_ABSTIME | TFD_TIMER_CANCEL_ON_SET) as u32) != 0 {
            return err(Errno::EINVAL);
        }
        let Some(Fd::Timerfd(i)) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        let Some((int_sec, int_nsec)) = read_timespec(mem, new_value) else {
            return err(Errno::EFAULT);
        };
        let Some((val_sec, val_nsec)) = read_timespec(mem, new_value + 16) else {
            return err(Errno::EFAULT);
        };
        if int_nsec >= 1_000_000_000
            || val_nsec >= 1_000_000_000
            || (int_sec as i64) < 0
            || (val_sec as i64) < 0
        {
            return err(Errno::EINVAL);
        }

        if old_value != 0 {
            let interval_ns = pf.timerfds[i].interval_ns;
            let (rem_sec, rem_nsec) = self.timerfd_remaining(pf, i);
            if !write_timespec(
                mem,
                old_value,
                u64::try_from(interval_ns / 1_000_000_000).unwrap_or(u64::MAX),
                (interval_ns % 1_000_000_000) as u64,
            ) || !write_timespec(mem, old_value + 16, rem_sec, rem_nsec)
            {
                return err(Errno::EFAULT);
            }
        }

        let interval_ns = u128::from(int_sec) * 1_000_000_000 + u128::from(int_nsec);
        let value_ns = u128::from(val_sec) * 1_000_000_000 + u128::from(val_nsec);
        pf.timerfds[i].expiry_ns = if value_ns == 0 {
            None
        } else if flags & TFD_TIMER_ABSTIME != 0 {
            // A time on the timer's clock, as a wall-clock deadline: a past
            // one expires at once.
            let now = now_ns();
            let clock_now = pf.timerfds[i]
                .clock
                .and_then(|c| self.guest_clock(c, cx))
                .map_or(now, |d| d.as_nanos());
            Some(now + value_ns.saturating_sub(clock_now))
        } else {
            Some(now_ns() + value_ns)
        };
        pf.timerfds[i].interval_ns = interval_ns;
        pf.timerfds[i].expirations = 0;
        let wall = wall_clock(pf.timerfds[i].clock) && flags & TFD_TIMER_ABSTIME != 0;
        let t = &mut pf.timerfds[i];
        t.abs_wall = wall && value_ns != 0;
        t.cancel_on_set = wall && flags & TFD_TIMER_CANCEL_ON_SET != 0;
        t.canceled = false;
        t.cancel_pending = false;
        0
    }

    /// `timerfd_gettime(fd, curr_value)`.
    pub(super) fn sys_timerfd_gettime(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        fd: u64,
        curr_value: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let Some(Fd::Timerfd(i)) = cx.cur.fds.get(fd as i32).cloned() else {
            return err(Errno::EBADF);
        };
        let interval_ns = pf.timerfds[i].interval_ns;
        let (sec, nsec) = self.timerfd_remaining(pf, i);
        if !write_timespec(
            mem,
            curr_value,
            u64::try_from(interval_ns / 1_000_000_000).unwrap_or(u64::MAX),
            (interval_ns % 1_000_000_000) as u64,
        ) || !write_timespec(mem, curr_value + 16, sec, nsec)
        {
            return err(Errno::EFAULT);
        }
        0
    }

    /// `read(timerfd_fd, buf, count)` — drain the accumulated expiration
    /// count (called from [`Kernel::sys_read`](super::Kernel)).
    pub(super) fn read_timerfd(
        &self,
        pf: &mut PollFds,
        cx: &mut ServiceCtx,
        i: usize,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if count < 8 {
            return err(Errno::EINVAL);
        }
        self.update_timerfd(pf, i);
        // Cancelled by a jump of the wall clock: `ECANCELED` (once there's
        // a tick to wake a blocking read), the ticks dropped.
        let t = &mut pf.timerfds[i];
        if t.canceled && (t.nonblock || t.cancel_pending || t.expirations > 0) {
            t.cancel_pending = false;
            t.expirations = 0;
            return err(Errno::ECANCELED);
        }
        if pf.timerfds[i].expirations == 0 {
            if pf.timerfds[i].nonblock {
                return err(Errno::EAGAIN);
            }
            // Asleep until the next expiration (for ever while disarmed).
            cx.cur.wake_deadline = pf.timerfds[i].expiry_ns;
            cx.block = true;
            return 0;
        }
        let val = pf.timerfds[i].expirations;
        pf.timerfds[i].expirations = 0;
        if mem.write(buf, &val.to_le_bytes()).is_err() {
            return err(Errno::EFAULT);
        }
        8
    }
}

/// Snapshots (docs/snapshot.md, area ipc): the event descriptors' state in
/// guest terms, and back. A timer's deadline is kept as the time left, so it
/// is re-armed relative to the restore, as timed waits are.
impl PollFds {
    pub(super) fn eventfd_image(&self, i: usize) -> img::EventFdImage {
        let e = &self.eventfds[i];
        img::EventFdImage {
            count: e.count,
            semaphore: e.semaphore,
            nonblock: e.nonblock,
            inotify: e.inotify,
        }
    }

    pub(super) fn push_eventfd(&mut self, e: &img::EventFdImage) -> usize {
        self.eventfds.push(EventFdInst {
            count: e.count,
            semaphore: e.semaphore,
            nonblock: e.nonblock,
            inotify: e.inotify,
        });
        self.eventfds.len() - 1
    }

    /// Timer `i` (brought up to date with `now`, the host's ns since the
    /// epoch, first).
    pub(super) fn timerfd_image(&mut self, i: usize, now: u128) -> img::TimerFdImage {
        let t = &mut self.timerfds[i];
        if let Some(expiry) = t.expiry_ns
            && now >= expiry
        {
            if let Some(periods) = (now - expiry).checked_div(t.interval_ns) {
                let elapsed = periods + 1;
                t.expirations = t
                    .expirations
                    .saturating_add(u64::try_from(elapsed).unwrap_or(u64::MAX));
                t.expiry_ns = Some(expiry + elapsed * t.interval_ns);
            } else {
                t.expirations = t.expirations.saturating_add(1);
                t.expiry_ns = None;
            }
        }
        img::TimerFdImage {
            clock: t.clock.map_or(-1, clock_id),
            left_ns: t
                .expiry_ns
                .map(|e| u64::try_from(e.saturating_sub(now)).unwrap_or(u64::MAX)),
            interval_ns: u64::try_from(t.interval_ns).unwrap_or(u64::MAX),
            expirations: t.expirations,
            nonblock: t.nonblock,
            wall_ns: t
                .expiry_ns
                .filter(|_| t.abs_wall)
                .map(|e| u64::try_from(e).unwrap_or(u64::MAX)),
            cancel_on_set: t.cancel_on_set,
            canceled: t.canceled,
            cancel_pending: t.cancel_pending,
        }
    }

    pub(super) fn push_timerfd(&mut self, t: &img::TimerFdImage, now: u128) -> usize {
        self.timerfds.push(TimerFdInst {
            clock: u64::try_from(t.clock)
                .ok()
                .and_then(super::time::Clock::decode),
            // An absolute wall-clock expiry stays one (at once if it
            // passed while the machine was stopped).
            expiry_ns: match (t.wall_ns, t.left_ns) {
                (Some(w), Some(_)) => Some(u128::from(w)),
                (_, l) => l.map(|l| now + u128::from(l)),
            },
            interval_ns: u128::from(t.interval_ns),
            expirations: t.expirations,
            nonblock: t.nonblock,
            abs_wall: t.wall_ns.is_some(),
            cancel_on_set: t.cancel_on_set,
            // A restore is a jump of the wall clock, as a resume from
            // suspend is (`timerfd_resume`): it cancels such a timer.
            canceled: t.canceled || t.cancel_on_set,
            cancel_pending: t.cancel_pending || (t.cancel_on_set && !t.canceled),
        });
        self.timerfds.len() - 1
    }

    pub(super) fn signalfd_image(&self, i: usize) -> img::SignalFdImage {
        let s = &self.signalfds[i];
        img::SignalFdImage {
            mask: s.mask,
            nonblock: s.nonblock,
        }
    }

    pub(super) fn push_signalfd(&mut self, s: &img::SignalFdImage) -> usize {
        self.signalfds.push(SignalFdInst {
            mask: s.mask,
            nonblock: s.nonblock,
        });
        self.signalfds.len() - 1
    }

    pub(super) fn pidfd_image(&self, i: usize) -> img::PidfdImage {
        let p = &self.pidfds[i];
        img::PidfdImage {
            pid: p.target_pid,
            exited: p.exited,
            nonblock: p.nonblock,
        }
    }

    pub(super) fn push_pidfd(&mut self, p: &img::PidfdImage) -> usize {
        self.pidfds.push(PidfdInst {
            target_pid: p.pid,
            exited: p.exited,
            nonblock: p.nonblock,
        });
        self.pidfds.len() - 1
    }

    pub(super) fn epoll_image(&self, i: usize) -> img::EpollImage {
        img::EpollImage {
            watches: self.epolls[i]
                .interest
                .iter()
                .map(|(&fd, w)| img::EpollWatchImage {
                    fd,
                    events: w.events,
                    data: w.data,
                    last_level: w.last_level,
                    disarmed: w.disarmed,
                    reported: w.reported,
                    owner: w.owner,
                })
                .collect(),
        }
    }

    pub(super) fn push_epoll(&mut self, e: &img::EpollImage) -> usize {
        self.epolls.push(EpollInst {
            interest: e
                .watches
                .iter()
                .map(|w| {
                    (
                        w.fd,
                        EpollWatch {
                            events: w.events,
                            data: w.data,
                            last_level: w.last_level,
                            disarmed: w.disarmed,
                            reported: w.reported,
                            owner: w.owner,
                        },
                    )
                })
                .collect(),
        });
        self.epolls.len() - 1
    }
}

/// The `clockid_t` of a clock a timerfd can be made on.
fn clock_id(c: super::time::Clock) -> i32 {
    use super::time::Clock;
    match c {
        Clock::Realtime => 0,
        Clock::Monotonic => 1,
        Clock::Boottime => 7,
        Clock::RealtimeAlarm => 8,
        Clock::BoottimeAlarm => 9,
        // No other clock makes a timerfd.
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::Arch;
    use crate::abi::arch::Sysno;
    use crate::fs::{MountTable, TmpFs};
    use crate::vcpu::mem::Prot;
    use crate::vcpu::{Exit, Vcpu, VcpuError};

    /// A no-op vcpu, matching the one in the `kernel` module's tests.
    #[derive(Clone)]
    struct DummyVcpu;
    impl Vcpu for DummyVcpu {
        fn run(&mut self, _m: &mut GuestMemory) -> Result<Exit, VcpuError> {
            Ok(Exit::Halt)
        }
        fn syscall_nr(&self) -> u64 {
            0
        }
        fn syscall_args(&self) -> [u64; 6] {
            [0; 6]
        }
        fn set_syscall_ret(&mut self, _v: u64) {}
        fn reg(&self, _i: usize) -> u64 {
            0
        }
        fn set_reg(&mut self, _i: usize, _v: u64) {}
        fn pc(&self) -> u64 {
            0
        }
        fn set_pc(&mut self, _v: u64) {}
        fn sp(&self) -> u64 {
            0
        }
        fn set_sp(&mut self, _v: u64) {}
        fn set_tls(&mut self, _v: u64) {}
        fn fork(&self) -> Result<Box<dyn Vcpu>, crate::vcpu::VcpuError> {
            Ok(Box::new(self.clone()))
        }
        fn reset(&mut self, _e: u64, _s: u64) {}
    }

    const PAGE: u64 = 4096;

    fn setup() -> (Kernel, GuestMemory, DummyVcpu, ServiceCtx) {
        let mut mounts = MountTable::new();
        mounts.mount("/", Box::new(TmpFs::new()));
        let kernel = Kernel::new(Arch::Aarch64, mounts);
        let mut cx = ServiceCtx::default();
        cx.cur.pid = 1;
        let mut mem = GuestMemory::new(0x1_0000, 16 * PAGE);
        mem.map(0x1_0000, 4 * PAGE, Prot::rw()).unwrap();
        (kernel, mem, DummyVcpu, cx)
    }

    fn call(
        k: &Kernel,
        cx: &mut ServiceCtx,
        mem: &mut GuestMemory,
        v: &mut DummyVcpu,
        s: Sysno,
        a: [u64; 6],
    ) -> i64 {
        k.dispatch(cx, s, 0, &a, v, mem)
    }

    #[test]
    fn eventfd_write_then_read_counter() {
        let (k, mut mem, mut v, mut cx) = setup();
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Eventfd2,
            [0, 0, 0, 0, 0, 0],
        );
        assert!(fd >= 3);
        let fd = fd as u64;

        let buf = 0x1_0000;
        mem.write_init(buf, &3u64.to_le_bytes()).unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [fd, buf, 8, 0, 0, 0]
            ),
            8
        );
        mem.write_init(buf, &4u64.to_le_bytes()).unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [fd, buf, 8, 0, 0, 0]
            ),
            8
        );

        let out = 0x1_1000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [fd, out, 8, 0, 0, 0]
            ),
            8
        );
        assert_eq!(mem.read_u64(out).unwrap(), 7);

        // Drained: read again with count == 0 (non-blocking check via the
        // `block` flag, mirroring the pipe test's convention).
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [fd, out, 8, 0, 0, 0]
            ),
            0
        );
        assert!(cx.block);
    }

    #[test]
    fn eventfd_semaphore_mode_decrements_by_one() {
        const EFD_SEMAPHORE: u64 = 1;
        let (k, mut mem, mut v, mut cx) = setup();
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Eventfd2,
            [5, EFD_SEMAPHORE, 0, 0, 0, 0],
        ) as u64;

        let out = 0x1_0000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [fd, out, 8, 0, 0, 0]
            ),
            8
        );
        assert_eq!(mem.read_u64(out).unwrap(), 1);
    }

    #[test]
    fn poll_reports_pollin_when_pipe_has_data() {
        let (k, mut mem, mut v, mut cx) = setup();
        let fds = 0x1_0000;
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Pipe2,
            [fds, 0, 0, 0, 0, 0],
        );
        let rfd = u64::from(mem.read_u32(fds).unwrap());
        let wfd = u64::from(mem.read_u32(fds + 4).unwrap());

        let msg = 0x1_1000;
        mem.write_init(msg, b"hi").unwrap();
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Write,
            [wfd, msg, 2, 0, 0, 0],
        );

        // A zero-timeout poll on the read end: no data yet on an *empty*
        // pipe would report 0; here data is buffered so it must report ready.
        let pollfds = 0x1_2000;
        mem.write_init(pollfds, &(rfd as u32).to_le_bytes())
            .unwrap();
        mem.write_init(pollfds + 4, &1u16.to_le_bytes()).unwrap(); // POLLIN
        mem.write_init(pollfds + 6, &0u16.to_le_bytes()).unwrap();

        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Poll,
            [pollfds, 1, 0, 0, 0, 0],
        );
        assert_eq!(n, 1);
        assert_eq!(mem.read_vec(pollfds + 6, 2).unwrap(), 1u16.to_le_bytes());
    }

    #[test]
    fn poll_reports_pollhup_without_pollin_at_pipe_eof() {
        let (k, mut mem, mut v, mut cx) = setup();
        let fds = 0x1_0000;
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Pipe2,
            [fds, 0, 0, 0, 0, 0],
        );
        let rfd = u64::from(mem.read_u32(fds).unwrap());
        let wfd = u64::from(mem.read_u32(fds + 4).unwrap());
        // Close the write end: the empty read end is now at EOF.
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Close,
            [wfd, 0, 0, 0, 0, 0],
        );

        let pollfds = 0x1_2000;
        mem.write_init(pollfds, &(rfd as u32).to_le_bytes())
            .unwrap();
        mem.write_init(pollfds + 4, &1u16.to_le_bytes()).unwrap(); // POLLIN
        mem.write_init(pollfds + 6, &0u16.to_le_bytes()).unwrap();

        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Poll,
            [pollfds, 1, 0, 0, 0, 0],
        );
        assert_eq!(n, 1);
        // Linux reports POLLHUP (0x10) alone at EOF, not POLLIN — a read would
        // return 0, so there is no data to signal with POLLIN.
        assert_eq!(mem.read_vec(pollfds + 6, 2).unwrap(), 0x10u16.to_le_bytes());
    }

    #[test]
    fn poll_idle_socket_is_not_readable_but_wakes_on_data() {
        let (k, mut mem, mut v, mut cx) = setup();
        let fds = 0x1_0000;
        // socketpair(AF_UNIX, SOCK_STREAM, 0, fds)
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Socketpair,
                [1, 1, 0, fds, 0, 0]
            ),
            0
        );
        let a = u64::from(mem.read_u32(fds).unwrap());
        let b = u64::from(mem.read_u32(fds + 4).unwrap());

        let pollfds = 0x1_2000;
        mem.write_init(pollfds, &(a as u32).to_le_bytes()).unwrap();
        mem.write_init(pollfds + 4, &1u16.to_le_bytes()).unwrap(); // POLLIN
        mem.write_init(pollfds + 6, &0u16.to_le_bytes()).unwrap();
        // Idle connected socket with no buffered data must NOT report POLLIN —
        // otherwise a level-triggered event loop busy-spins (recv → EAGAIN).
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Poll,
                [pollfds, 1, 0, 0, 0, 0]
            ),
            0
        );

        // A write to the peer end makes it readable.
        let msg = 0x1_3000;
        mem.write_init(msg, b"hi").unwrap();
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Write,
            [b, msg, 2, 0, 0, 0],
        );
        mem.write_init(pollfds + 6, &0u16.to_le_bytes()).unwrap();
        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Poll,
            [pollfds, 1, 0, 0, 0, 0],
        );
        assert_eq!(n, 1);
        assert_eq!(mem.read_vec(pollfds + 6, 2).unwrap(), 1u16.to_le_bytes());
    }

    #[test]
    fn poll_write_end_of_broken_pipe_is_pollout_plus_pollerr() {
        let (k, mut mem, mut v, mut cx) = setup();
        let fds = 0x1_0000;
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Pipe2,
            [fds, 0, 0, 0, 0, 0],
        );
        let rfd = u64::from(mem.read_u32(fds).unwrap());
        let wfd = u64::from(mem.read_u32(fds + 4).unwrap());
        // Close the read end: the write end is now broken.
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Close,
            [rfd, 0, 0, 0, 0, 0],
        );

        let pollfds = 0x1_2000;
        mem.write_init(pollfds, &(wfd as u32).to_le_bytes())
            .unwrap();
        mem.write_init(pollfds + 4, &4u16.to_le_bytes()).unwrap(); // POLLOUT
        mem.write_init(pollfds + 6, &0u16.to_le_bytes()).unwrap();

        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Poll,
            [pollfds, 1, 0, 0, 0, 0],
        );
        assert_eq!(n, 1);
        // POLLOUT (0x4) | POLLERR (0x8) — writable but the reader is gone.
        assert_eq!(mem.read_vec(pollfds + 6, 2).unwrap(), 0x0cu16.to_le_bytes());
    }

    #[test]
    fn poll_zero_timeout_on_empty_pipe_returns_immediately() {
        let (k, mut mem, mut v, mut cx) = setup();
        let fds = 0x1_0000;
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Pipe2,
            [fds, 0, 0, 0, 0, 0],
        );
        let rfd = u64::from(mem.read_u32(fds).unwrap());

        let pollfds = 0x1_2000;
        mem.write_init(pollfds, &(rfd as u32).to_le_bytes())
            .unwrap();
        mem.write_init(pollfds + 4, &1u16.to_le_bytes()).unwrap();

        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Poll,
            [pollfds, 1, 0, 0, 0, 0],
        );
        assert_eq!(n, 0, "no data and writer still open, but timeout=0");
        assert!(!cx.block, "zero timeout must not block");
    }

    #[test]
    fn epoll_create_ctl_wait_on_ready_pipe() {
        let (k, mut mem, mut v, mut cx) = setup();
        let fds = 0x1_0000;
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Pipe2,
            [fds, 0, 0, 0, 0, 0],
        );
        let rfd = u64::from(mem.read_u32(fds).unwrap());
        let wfd = u64::from(mem.read_u32(fds + 4).unwrap());

        let msg = 0x1_1000;
        mem.write_init(msg, b"yo").unwrap();
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Write,
            [wfd, msg, 2, 0, 0, 0],
        );

        let epfd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::EpollCreate1,
            [0, 0, 0, 0, 0, 0],
        );
        assert!(epfd >= 3);
        let epfd = epfd as u64;

        let ev = 0x1_2000;
        mem.write_init(ev, &1u32.to_le_bytes()).unwrap(); // EPOLLIN
        mem.write_init(ev + 8, &0x1234_5678u64.to_le_bytes())
            .unwrap(); // data (aarch64 offset)
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::EpollCtl,
                [epfd, 1, rfd, ev, 0, 0]
            ),
            0
        );

        let out = 0x1_3000;
        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::EpollPwait,
            [epfd, out, 4, 0, 0, 0],
        );
        assert_eq!(n, 1);
        assert_eq!(mem.read_u32(out).unwrap() & 1, 1, "POLLIN reported");
        assert_eq!(mem.read_u64(out + 8).unwrap(), 0x1234_5678);
    }

    #[test]
    fn fork_child_closing_watched_fd_keeps_parents_registration() {
        let (k, mut mem, mut v, mut cx) = setup();
        cx.cur.tgid = 1;
        let efd = call(&k, &mut cx, &mut mem, &mut v, Sysno::Eventfd2, [0; 6]) as u64;
        let epfd = call(&k, &mut cx, &mut mem, &mut v, Sysno::EpollCreate1, [0; 6]) as u64;
        let ev = 0x1_2000;
        mem.write_init(ev, &1u32.to_le_bytes()).unwrap(); // EPOLLIN
        mem.write_init(ev + 8, &7u64.to_le_bytes()).unwrap();
        let ctl = [epfd, 1, efd, ev, 0, 0];
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::EpollCtl, ctl), 0);

        // A forked child (its own copy of the fd table, the epoll instance
        // shared) closes its copy of the eventfd: the parent's file is still
        // open, so its registration stays.
        let parent_fds = cx.cur.fds.clone();
        cx.cur.tgid = 2;
        let close = [efd, 0, 0, 0, 0, 0];
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Close, close), 0);
        cx.cur.fds = parent_fds;
        cx.cur.tgid = 1;

        let one = 0x1_1000;
        mem.write_init(one, &1u64.to_le_bytes()).unwrap();
        let w = [efd, one, 8, 0, 0, 0];
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Write, w), 8);
        let out = 0x1_3000;
        let wait = [epfd, out, 4, 0, 0, 0];
        assert_eq!(
            call(&k, &mut cx, &mut mem, &mut v, Sysno::EpollPwait, wait),
            1
        );
        assert_eq!(mem.read_u64(out + 8).unwrap(), 7);

        // The parent's own close does drop it: the reused number adds afresh.
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::Close, close), 0);
        let again = call(&k, &mut cx, &mut mem, &mut v, Sysno::Eventfd2, [0; 6]) as u64;
        assert_eq!(again, efd);
        assert_eq!(call(&k, &mut cx, &mut mem, &mut v, Sysno::EpollCtl, ctl), 0);
    }

    #[test]
    fn timerfd_create_settime_gettime() {
        let (k, mut mem, mut v, mut cx) = setup();
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::TimerfdCreate,
            [0, 0, 0, 0, 0, 0],
        );
        assert!(fd >= 3);
        let fd = fd as u64;

        // Arm with a 10-second one-shot value.
        let newval = 0x1_0000;
        mem.write_init(newval, &0u64.to_le_bytes()).unwrap(); // interval sec
        mem.write_init(newval + 8, &0u64.to_le_bytes()).unwrap(); // interval nsec
        mem.write_init(newval + 16, &10u64.to_le_bytes()).unwrap(); // value sec
        mem.write_init(newval + 24, &0u64.to_le_bytes()).unwrap(); // value nsec
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::TimerfdSettime,
                [fd, 0, newval, 0, 0, 0]
            ),
            0
        );

        let curval = 0x1_1000;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::TimerfdGettime,
                [fd, curval, 0, 0, 0, 0]
            ),
            0
        );
        // Interval is 0; remaining value should be <= 10s and > 0.
        assert_eq!(mem.read_u64(curval).unwrap(), 0);
        assert_eq!(mem.read_u64(curval + 8).unwrap(), 0);
        let rem_sec = mem.read_u64(curval + 16).unwrap();
        assert!(rem_sec <= 10, "remaining seconds should be at most 10");

        // A zero-timeout read must not block forever (armed but not yet
        // expired -> EAGAIN via O_NONBLOCK-equivalent isn't set, so it would
        // normally block; assert it sets the block flag instead of hanging).
        let out = 0x1_2000;
        let ret = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Read,
            [fd, out, 8, 0, 0, 0],
        );
        assert_eq!(ret, 0);
        assert!(cx.block);
    }

    #[test]
    fn timerfd_disarm_with_zero_value() {
        let (k, mut mem, mut v, mut cx) = setup();
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::TimerfdCreate,
            [0, 0, 0, 0, 0, 0],
        ) as u64;

        let newval = 0x1_0000;
        mem.write_init(newval, &[0u8; 32]).unwrap(); // all-zero itimerspec disarms
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::TimerfdSettime,
                [fd, 0, newval, 0, 0, 0]
            ),
            0
        );

        let curval = 0x1_1000;
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::TimerfdGettime,
            [fd, curval, 0, 0, 0, 0],
        );
        assert_eq!(mem.read_u64(curval + 16).unwrap(), 0);
        assert_eq!(mem.read_u64(curval + 24).unwrap(), 0);
    }
}
