//! Mach IPC: ports, port rights, a task's port name space, and messages.
//!
//! A *port* is a kernel message queue. A task holds *rights* to ports under
//! *names* (`mach_port_name_t`) in its own name space: the receive right
//! (one task at a time may dequeue), send rights (counted references) and
//! send-once rights (one message, typically a reply). `mach_msg` sends a
//! message to the port a send right names — carrying a reply right, inline
//! data, and *descriptors*: port rights and out-of-line memory, moved or
//! copied into the receiver — and receives from a port the task has the
//! receive right of.
//!
//! Some ports are the kernel's own (their *kobject*): the task's and each
//! thread's port, the host port, semaphores, the bootstrap port. A message
//! to one of those is a request to the kernel's MIG server ([`super::mig`]),
//! which answers on the request's reply port — so `host_info(mach_host_self())`
//! is a message to the host port and a reply on the caller's reply port,
//! received in the same `mach_msg` call.
//!
//! Ports are the VM's, not a task's: a task's name space (`Task::space`,
//! shared by its threads) names them, and a right moves from one task's
//! space to another's in a message, so processes talk as on XNU. Each port
//! counts the send rights to it wherever they are — under names, in
//! messages in transit, held by the kernel (a task's special and registered
//! ports) — and the send rights ever made from its receive right; a
//! [`Right`] in transit is a value that releases itself when dropped (a
//! message destroyed, a task gone). From that come the port notifications
//! ([`super::notify`]): no more senders, dead names, a port destroyed, a
//! send-once right dropped unused, a name deleted.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};

use crate::limits::Quota;

use super::notify;
use crate::kernel::futex::FutexKey;

/// `MACH_MSG_TYPE_*` dispositions.
pub(super) mod disp {
    pub const MOVE_RECEIVE: u32 = 16;
    pub const MOVE_SEND: u32 = 17;
    pub const MOVE_SEND_ONCE: u32 = 18;
    pub const COPY_SEND: u32 = 19;
    pub const MAKE_SEND: u32 = 20;
    pub const MAKE_SEND_ONCE: u32 = 21;
    /// `MACH_MSG_TYPE_PORT_*`, as a receiver sees them.
    pub const PORT_RECEIVE: u32 = MOVE_RECEIVE;
    pub const PORT_SEND: u32 = MOVE_SEND;
    pub const PORT_SEND_ONCE: u32 = MOVE_SEND_ONCE;
}

/// `MACH_MSGH_BITS_COMPLEX`: the body starts with descriptors.
pub(super) const MSGH_COMPLEX: u32 = 0x8000_0000;
/// `sizeof(mach_msg_header_t)`.
pub(super) const HEADER: usize = 24;

/// `MACH_PORT_RIGHT_*`.
pub(super) mod right {
    pub const SEND: u64 = 0;
    pub const RECEIVE: u64 = 1;
    pub const SEND_ONCE: u64 = 2;
    pub const PORT_SET: u64 = 3;
    pub const DEAD_NAME: u64 = 4;
}

/// `MACH_PORT_TYPE_*` bits (`mach_port_type`).
pub(super) mod ptype {
    pub const SEND: u32 = 1 << 16;
    pub const RECEIVE: u32 = 1 << 17;
    pub const SEND_ONCE: u32 = 1 << 18;
    pub const PORT_SET: u32 = 1 << 19;
    pub const DEAD_NAME: u32 = 1 << 20;
    /// `MACH_PORT_TYPE_DNREQUEST`: a dead-name request is registered.
    pub const DNREQUEST: u32 = 1 << 31;
}

/// What a kernel port stands for.
#[derive(Debug, Clone)]
pub(super) enum Kobj {
    /// A task (its kernel process ID): its control port.
    Task(i32),
    /// A task's read port (`task_read_for_pid`) and its name port
    /// (`task_name_for_pid`): what each allows is [`super::task`]'s.
    TaskRead(i32),
    TaskName(i32),
    /// A thread (its kernel thread ID): its control port.
    Thread(i32),
    /// A thread's read port (a read task port's `task_threads`).
    ThreadRead(i32),
    Host,
    /// The bootstrap port: the VM's stand-in for launchd
    /// ([`super::bootstrap`]).
    Bootstrap,
    /// A semaphore (`semaphore_create`).
    Semaphore(Arc<Semaphore>),
    /// A clock (`host_get_clock_service`): `SYSTEM_CLOCK` or
    /// `CALENDAR_CLOCK` ([`super::host`]).
    Clock(u32),
    /// The I/O Kit registry's main port (`host_get_io_main`), and the
    /// default processor set's name port or (`true`) control port.
    IoMain,
    ProcessorSet(bool),
    /// An I/O Kit iterator: over nothing, the registry being empty.
    IoIterator,
    /// A task suspension (`task_suspend`, `task_suspend2`): the task is
    /// held until it is resumed through the port, or the port is gone.
    Suspension(Arc<super::task::Suspension>),
    /// The reply port of an exception message: what is sent to it is the
    /// handler's answer ([`super::exception`]).
    ExcReply(Arc<super::exception::Token>),
    /// A task identity token: it names the task (its kernel ID) and gives
    /// nothing of it. What the identity-protected exception messages carry
    /// in place of the task's port.
    TaskToken(i32),
    /// A voucher, or anything else the kernel names but serves nothing on.
    Inert,
}

/// A Mach semaphore: its count, and where its waiters park.
#[derive(Debug)]
pub(super) struct Semaphore {
    pub(super) count: Mutex<i64>,
    pub(super) chan: FutexKey,
}

impl Semaphore {
    pub(super) fn new(value: i64) -> Arc<Self> {
        Arc::new(Self {
            count: Mutex::new(value),
            chan: super::wait::channel(),
        })
    }
}

/// What a port keeps of the rights to it, and the notifications asked of
/// it.
#[derive(Debug, Default)]
pub(super) struct Rights {
    /// Send rights to it, wherever they are (a name holding any number of
    /// references is one).
    pub(super) srights: u32,
    /// Send rights made from its receive right (`MAKE_SEND`).
    pub(super) mscount: u32,
    /// Send-once rights made from its receive right and not yet used or
    /// dropped.
    pub(super) sorights: u32,
    /// A no-more-senders request: the make-send count it wants reached,
    /// and the send-once right it goes to.
    pub(super) nsrequest: Option<(u32, Right)>,
    /// A port-destroyed request: where its receive right goes instead of
    /// dying.
    pub(super) pdrequest: Option<Right>,
    /// Dead-name requests on names for it.
    pub(super) dnrequests: Vec<Arc<DnRequest>>,
}

/// A dead-name request: a task's name for a port, and the send-once right
/// the notification goes to (taken when it goes, or when the name is
/// deleted first: then a port-deleted notification).
#[derive(Debug)]
pub(super) struct DnRequest {
    pub(super) name: u32,
    pub(super) notify: Mutex<Option<Right>>,
    /// A send with `MACH_SEND_NOTIFY` through the name found the port's
    /// queue full: the request is told (a send-possible notification) when
    /// there is room.
    pub(super) armed: AtomicBool,
}

/// A port: a queue, or a kernel object.
#[derive(Debug)]
pub(super) struct Port {
    pub(super) kobj: Option<Kobj>,
    pub(super) queue: Mutex<VecDeque<Kmsg>>,
    /// Its context (`mach_port_construct`'s, `mach_port_set_context`),
    /// which is its guard while it is guarded (`mach_port_guard`): then the
    /// receive right goes only by `mach_port_destruct` with the guard.
    pub(super) context: Mutex<u64>,
    pub(super) guarded: AtomicBool,
    /// Made to be a task's hardened exception handler
    /// (`mach_port_construct` with `MPO_EXCEPTION_PORT`).
    pub(super) exception: AtomicBool,
    /// How many messages may wait in its queue before a sender through a
    /// send right has to (`MACH_PORT_QLIMIT_*`; the kernel's own messages
    /// and those through a send-once right go in regardless).
    pub(super) qlimit: AtomicU32,
    /// Where senders wait for room in its queue.
    pub(super) room: FutexKey,
    /// The kernel-memory limit of the VM it is a port of — what it and the
    /// kernel's own messages to it are charged to; `None` for the kernel's
    /// own ports, which queue nothing.
    pub(super) quota: Option<Arc<Quota>>,
    /// What the port itself holds of that limit.
    charge: Charge,
    /// Its receive right is gone: messages to it are dropped, its send
    /// rights are dead names.
    pub(super) dead: AtomicBool,
    /// Where threads receiving from it park.
    pub(super) chan: FutexKey,
    /// Where threads receiving from the port sets it's in, and kqueue
    /// waiters and workqueue threads watching it (or a set it's in), park:
    /// woken when it has a message.
    pub(super) sets: Mutex<Vec<FutexKey>>,
    /// A Mach timer port's (`mk_timer_create`) deadline when armed, in
    /// `mach_absolute_time` units; `None` for any other port.
    pub(super) timer: Option<Mutex<Option<u64>>>,
    /// The rights to it and the notifications asked of it.
    pub(super) rights: Mutex<Rights>,
}

/// A port set: ports received from together (`MACH_PORT_RIGHT_PORT_SET`).
#[derive(Debug)]
pub(super) struct PortSet {
    /// Its members, with their names in the task's space.
    pub(super) members: Mutex<Vec<(u32, Arc<Port>)>>,
    /// Where threads receiving from it park.
    pub(super) chan: FutexKey,
    /// Kqueue waiters watching it: each member wakes them too.
    pub(super) watchers: Mutex<Vec<FutexKey>>,
}

impl PortSet {
    /// The first member with a message queued: its name and port.
    pub(super) fn ready(&self) -> Option<(u32, Arc<Port>)> {
        self.members
            .lock()
            .unwrap()
            .iter()
            .find(|(_, p)| !p.queue.lock().unwrap().is_empty())
            .map(|(n, p)| (*n, Arc::clone(p)))
    }
}

/// What a receive (or an `EVFILT_MACHPORT` knote) takes messages from: a
/// port, or a port set.
#[derive(Debug, Clone)]
pub(super) enum Source {
    Port(Arc<Port>),
    Set(Arc<PortSet>),
}

/// Add `key` to `list` unless it's there.
fn add_key(list: &Mutex<Vec<FutexKey>>, key: FutexKey) {
    let mut l = list.lock().unwrap();
    if !l.contains(&key) {
        l.push(key);
    }
}

impl Source {
    /// Where its receivers park.
    pub(super) fn chan(&self) -> FutexKey {
        match self {
            Self::Port(p) => p.chan,
            Self::Set(s) => s.chan,
        }
    }

    /// Have a message to it (to a member, for a set) wake `key` too: a
    /// kqueue's waiters, a workqueue's idle threads.
    pub(super) fn watch(&self, key: FutexKey) {
        match self {
            Self::Port(p) => add_key(&p.sets, key),
            Self::Set(s) => {
                add_key(&s.watchers, key);
                for (_, p) in s.members.lock().unwrap().iter() {
                    add_key(&p.sets, key);
                }
            }
        }
    }

    /// When the next timer port in it fires (`mach_absolute_time` units).
    pub(super) fn next_timer(&self) -> Option<u64> {
        match self {
            Self::Port(p) => p.timer_deadline(),
            Self::Set(s) => s
                .members
                .lock()
                .unwrap()
                .iter()
                .filter_map(|(_, p)| p.timer_deadline())
                .min(),
        }
    }

    /// The port with a message now (a timer that is due has its message
    /// now), and its name (`name`: the source's own, for a port).
    pub(super) fn ready(&self, name: u32) -> Option<(u32, Arc<Port>)> {
        match self {
            Self::Port(p) => p.poll_timer(),
            Self::Set(s) => {
                for (_, p) in s.members.lock().unwrap().iter() {
                    p.poll_timer();
                }
            }
        }
        match self {
            Self::Port(p) => (!p.queue.lock().unwrap().is_empty()).then(|| (name, Arc::clone(p))),
            Self::Set(s) => s.ready(),
        }
    }
}

impl Port {
    pub(super) fn new(kobj: Option<Kobj>) -> Arc<Self> {
        Arc::new(Self::bare(kobj, None))
    }

    /// A task's port, charged to `quota` (its VM's kernel-memory limit) if
    /// it has room for one; `timer`: a Mach timer port, disarmed.
    pub(super) fn charged(quota: Option<&Arc<Quota>>, timer: bool) -> Option<Arc<Self>> {
        let mut p = Self::bare(None, timer.then(|| Mutex::new(None)));
        if let Some(q) = quota {
            p.charge = Charge::take(q, PORT_COST)?;
            p.quota = Some(Arc::clone(q));
        }
        Some(Arc::new(p))
    }

    /// A message left its queue, or its limit changed: if there is room
    /// now, the senders waiting for it look again, and the requests armed
    /// by a send that found it full are told (`MACH_NOTIFY_SEND_POSSIBLE`,
    /// which uses the request's right up: XNU's `ipc_port_spnotify`).
    pub(super) fn made_room(&self) {
        if self.full() {
            return;
        }
        notify::wake_room(self);
        let armed: Vec<Arc<DnRequest>> = self
            .rights
            .lock()
            .unwrap()
            .dnrequests
            .iter()
            .filter(|d| d.armed.swap(false, Ordering::AcqRel))
            .cloned()
            .collect();
        for d in armed {
            let to = d.notify.lock().unwrap().take();
            if let Some(to) = to {
                notify::send_possible(to, d.name);
            }
        }
    }

    /// Whether a message sent through a send right has to wait: its queue
    /// is at its limit. (With a limit of none it always is, as on XNU: the
    /// port takes what comes through send-once rights and from the kernel,
    /// and a send right's message once its limit is raised.)
    pub(super) fn full(&self) -> bool {
        let limit = self.qlimit.load(Ordering::Acquire) as usize;
        self.queue.lock().unwrap().len() >= limit
    }

    fn bare(kobj: Option<Kobj>, timer: Option<Mutex<Option<u64>>>) -> Self {
        Self {
            kobj,
            queue: Mutex::new(VecDeque::new()),
            context: Mutex::new(0),
            guarded: AtomicBool::new(false),
            exception: AtomicBool::new(false),
            qlimit: AtomicU32::new(QLIMIT_DEFAULT),
            room: super::wait::channel(),
            quota: None,
            charge: Charge::default(),
            dead: AtomicBool::new(false),
            chan: super::wait::channel(),
            sets: Mutex::new(Vec::new()),
            timer,
            rights: Mutex::new(Rights::default()),
        }
    }

    /// Whether its receive right is gone.
    pub(super) fn is_dead(&self) -> bool {
        self.dead.load(Ordering::Acquire)
    }

    /// A timer port past its deadline gets its expiry message
    /// (`mk_timer_expire_msg_t`: a header and 24 zero bytes; one queued at
    /// most, as XNU's preallocated one) and is disarmed.
    pub(super) fn poll_timer(&self) {
        let Some(t) = &self.timer else {
            return;
        };
        let mut armed = t.lock().unwrap();
        let now = crate::clock::now_monotonic().as_nanos() as u64;
        if armed.is_some_and(|at| now >= at) {
            *armed = None;
            let mut q = self.queue.lock().unwrap();
            if q.is_empty() {
                q.push_back(Kmsg::new(0, vec![0; 24], disp::PORT_SEND));
            }
        }
    }

    /// When an armed timer port fires (`mach_absolute_time` units).
    pub(super) fn timer_deadline(&self) -> Option<u64> {
        *self.timer.as_ref()?.lock().unwrap()
    }

    /// A new send right to it, copied from one held (or the kernel's own,
    /// for a kernel port).
    pub(super) fn send_right(self: &Arc<Self>) -> Right {
        self.rights.lock().unwrap().srights += 1;
        Right::new(Arc::clone(self), disp::PORT_SEND)
    }

    /// A send right made from its receive right (`MAKE_SEND`).
    pub(super) fn make_send(self: &Arc<Self>) -> Right {
        let mut r = self.rights.lock().unwrap();
        r.srights += 1;
        r.mscount = r.mscount.wrapping_add(1);
        drop(r);
        Right::new(Arc::clone(self), disp::PORT_SEND)
    }

    /// A send-once right made from its receive right (`MAKE_SEND_ONCE`).
    pub(super) fn make_send_once(self: &Arc<Self>) -> Right {
        self.rights.lock().unwrap().sorights += 1;
        Right::new(Arc::clone(self), disp::PORT_SEND_ONCE)
    }

    /// One send right fewer: with none left, the no-more-senders
    /// notification asked for goes.
    pub(super) fn release_send(&self) {
        let fire = {
            let mut r = self.rights.lock().unwrap();
            r.srights = r.srights.saturating_sub(1);
            if r.srights == 0 && !self.is_dead() {
                r.nsrequest.take().map(|(_, to)| (to, r.mscount))
            } else {
                None
            }
        };
        if let Some((to, mscount)) = fire {
            notify::no_senders(to, mscount);
        }
    }

    /// A send-once right to it dropped unused: a send-once notification
    /// goes to it (through that right), as XNU's `ipc_notify_send_once`.
    fn release_send_once(self: &Arc<Self>) {
        if !self.is_dead() && self.kobj.is_none() {
            // The notification itself takes over the outstanding right.
            notify::send_once(Right::new(Arc::clone(self), disp::PORT_SEND_ONCE));
        } else {
            self.used_send_once();
        }
    }

    /// A send-once right to it was used (a message went through it).
    pub(super) fn used_send_once(&self) {
        let mut r = self.rights.lock().unwrap();
        r.sorights = r.sorights.saturating_sub(1);
    }

    /// Its receive right is destroyed: with a port-destroyed request it
    /// goes there instead (with its queue); otherwise the port dies — its
    /// messages are destroyed, the dead-name requests on it fire, and the
    /// rights to it become dead names.
    pub(super) fn destroy_receive(self: &Arc<Self>) {
        let mut r = self.rights.lock().unwrap();
        if self.is_dead() {
            return;
        }
        if let Some(to) = r.pdrequest.take() {
            drop(r);
            notify::port_destroyed(to, Right::new(Arc::clone(self), disp::PORT_RECEIVE));
            return;
        }
        // Serialize death with registering or cancelling a request. Each
        // name with a request at this instant gets one extra dead uref.
        self.dead.store(true, Ordering::Release);
        let dns = std::mem::take(&mut r.dnrequests);
        let ns = r.nsrequest.take();
        drop(r);
        // Outside the locks: dropping them releases the rights they carry.
        let queued = std::mem::take(&mut *self.queue.lock().unwrap());
        drop(queued);
        drop(ns);
        for d in dns {
            let to = d.notify.lock().unwrap().take();
            if let Some(to) = to {
                notify::dead_name(to, d.name);
            }
        }
        // Whoever receives from it, watches it, or waits to send to it
        // looks again.
        notify::wake_port(self);
        notify::wake_room(self);
    }
}

/// `MACH_PORT_QLIMIT_DEFAULT`, and `MACH_PORT_QLIMIT_MAX` (`_LARGE`).
pub(super) const QLIMIT_DEFAULT: u32 = 5;
pub(super) const QLIMIT_MAX: u32 = 1024;
/// What a port, a message in transit less its data, and a name in a
/// task's space are counted as of the kernel-memory limit; and the most
/// names a space holds.
const PORT_COST: u64 = 512;
const KMSG_COST: u64 = 256;
const NAME_COST: u64 = 128;
const NAMES_MAX: usize = 1 << 18;

/// What a port or a message in transit holds of its VM's kernel-memory
/// limit ([`Quota`]): given back when it goes.
#[derive(Default)]
pub(super) struct Charge(Option<(Arc<Quota>, u64)>);

impl Charge {
    /// `bytes` of `quota`, if it has them.
    pub(super) fn take(quota: &Arc<Quota>, bytes: u64) -> Option<Self> {
        quota
            .try_charge(bytes)
            .then(|| Self(Some((Arc::clone(quota), bytes))))
    }

    /// `more` bytes besides, if the limit has them (of nothing, if nothing
    /// is charged).
    pub(super) fn grow(&mut self, more: u64) -> bool {
        match &mut self.0 {
            Some((q, n)) if q.try_charge(more) => {
                *n += more;
                true
            }
            Some(_) => false,
            None => true,
        }
    }

    /// Hold `want` bytes of `quota` and no more: whether the limit had
    /// them (with no limit to charge, nothing is held).
    pub(super) fn resize(&mut self, quota: Option<&Arc<Quota>>, want: u64) -> bool {
        let Some(quota) = quota else {
            return true;
        };
        match &mut self.0 {
            None => match Self::take(quota, want) {
                Some(c) => *self = c,
                None => return false,
            },
            Some((q, n)) if want > *n => {
                if !q.try_charge(want - *n) {
                    return false;
                }
                *n = want;
            }
            Some((q, n)) => {
                q.release(*n - want);
                *n = want;
            }
        }
        true
    }

    fn is_none(&self) -> bool {
        self.0.is_none()
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        if let Some((q, n)) = self.0.take() {
            q.release(n);
        }
    }
}

impl std::fmt::Debug for Charge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Charge({})", self.0.as_ref().map_or(0, |c| c.1))
    }
}

/// The host port: one for the whole VM.
pub(super) fn host_port() -> Arc<Port> {
    static HOST: std::sync::OnceLock<Arc<Port>> = std::sync::OnceLock::new();
    Arc::clone(HOST.get_or_init(|| Port::new(Some(Kobj::Host))))
}

/// A right held outside any name: in a message in transit, or by the
/// kernel. Dropping it releases it (a send right one fewer, a send-once
/// right's notification, a receive right's port destroyed) unless it was
/// [settled](Right::settle) — moved under a name, or used.
#[derive(Debug)]
pub(super) struct Right {
    pub(super) port: Arc<Port>,
    /// `disp::PORT_RECEIVE`, `PORT_SEND` or `PORT_SEND_ONCE`.
    pub(super) kind: u32,
    armed: bool,
}

impl Right {
    /// A right already counted by the port (made, copied or taken out of a
    /// name).
    pub(super) fn new(port: Arc<Port>, kind: u32) -> Self {
        Self {
            port,
            kind,
            armed: true,
        }
    }

    /// It has found a holder (a name took it over, or a message went
    /// through it): dropping it releases nothing. Its port.
    pub(super) fn settle(mut self) -> Arc<Port> {
        self.armed = false;
        Arc::clone(&self.port)
    }

    /// Another send right to its port (as `COPY_SEND` makes).
    pub(super) fn copy_send(&self) -> Self {
        self.port.send_right()
    }
}

impl Drop for Right {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        match self.kind {
            disp::PORT_SEND => self.port.release_send(),
            disp::PORT_SEND_ONCE => self.port.release_send_once(),
            _ => self.port.destroy_receive(),
        }
    }
}

/// The destination right stays counted while a message is queued. A
/// send-once right has already been used, even if the message is discarded.
/// The queue belongs to the port, so keep only a weak reference back to it.
#[derive(Debug)]
pub(super) struct Destination {
    port: Weak<Port>,
    once: bool,
}

impl Destination {
    pub(super) fn new(to: Right) -> Self {
        let once = to.kind == disp::PORT_SEND_ONCE;
        Self {
            port: Arc::downgrade(&to.settle()),
            once,
        }
    }
}

impl Drop for Destination {
    fn drop(&mut self) {
        if let Some(p) = self.port.upgrade() {
            if self.once {
                p.used_send_once();
            } else {
                p.release_send();
            }
        }
    }
}

impl Kmsg {
    /// A simple message with id `id` and inline `data`, received as sent
    /// through a right of kind `dest_kind`.
    pub(super) fn new(id: i32, data: Vec<u8>, dest_kind: u32) -> Self {
        Self {
            complex: false,
            dest_kind,
            dest: None,
            id,
            reply: None,
            descs: Vec::new(),
            data,
            sender: [0; 5],
            charge: Charge::default(),
        }
    }

    /// What it is counted as of the kernel-memory limit while in transit:
    /// its inline and out-of-line data, and something for itself and each
    /// right it carries.
    pub(super) fn cost(&self) -> u64 {
        let descs: u64 = self
            .descs
            .iter()
            .map(|d| match d {
                Desc::Port(_) => 32,
                Desc::Ool(data) => 32 + data.len() as u64,
                Desc::OolPorts(rights, _) => 32 + 16 * rights.len() as u64,
            })
            .sum();
        KMSG_COST + self.data.len() as u64 + descs
    }

    /// Charge it to `quota`, if that isn't done and the limit has room:
    /// whether it is charged now.
    pub(super) fn charge_to(&mut self, quota: &Arc<Quota>) -> bool {
        if self.charge.is_none() {
            match Charge::take(quota, self.cost()) {
                Some(c) => self.charge = c,
                None => return false,
            }
        }
        true
    }

    /// Its size as received (`msgh_size`: header, descriptors, inline data;
    /// no trailer).
    pub(super) fn size(&self) -> usize {
        let descs: usize = self
            .descs
            .iter()
            .map(|d| if matches!(d, Desc::Port(_)) { 12 } else { 16 })
            .sum();
        HEADER + usize::from(self.complex) * 4 + descs + self.data.len()
    }
}

/// A queued message: its header's fields and its body with the rights and
/// memory it carries pulled out (put back in the receiver's terms at receive).
#[derive(Debug)]
pub(super) struct Kmsg {
    /// `msgh_bits` less the dispositions, which the rights carry.
    pub(super) complex: bool,
    /// The kind of right it was sent with (`disp::PORT_SEND` or
    /// `PORT_SEND_ONCE`): its receiver's `msgh_local_port` disposition.
    pub(super) dest_kind: u32,
    /// That right, held until the message is received (a send right then
    /// released, a send-once right used), or destroyed with it.
    pub(super) dest: Option<Destination>,
    pub(super) id: i32,
    /// The reply right (the sender's `msgh_local_port`).
    pub(super) reply: Option<Right>,
    /// The descriptors, in order.
    pub(super) descs: Vec<Desc>,
    /// The inline data after the descriptors.
    pub(super) data: Vec<u8>,
    /// Who sent it: its Darwin PID, effective and real IDs (the audit
    /// trailer's).
    pub(super) sender: [u32; 5],
    /// What it holds of the kernel-memory limit while in transit.
    pub(super) charge: Charge,
}

/// A descriptor of a message in transit.
#[derive(Debug)]
pub(super) enum Desc {
    Port(Option<Right>),
    /// Out-of-line memory (copied).
    Ool(Vec<u8>),
    /// Out-of-line port rights.
    OolPorts(Vec<Option<Right>>, u32),
}

/// One name of a task's space: the rights it holds there.
#[derive(Debug)]
pub(super) struct Entry {
    pub(super) port: Option<Arc<Port>>,
    pub(super) receive: bool,
    /// Send-right user references (all of them one send right of the
    /// port's count).
    pub(super) send: u32,
    pub(super) send_once: u32,
    pub(super) dead: u32,
    pub(super) set: bool,
    /// Its dead-name request, if one is registered.
    pub(super) dn: Option<Arc<DnRequest>>,
}

impl Entry {
    fn empty(port: Option<Arc<Port>>) -> Self {
        Self {
            port,
            receive: false,
            send: 0,
            send_once: 0,
            dead: 0,
            set: false,
            dn: None,
        }
    }

    pub(super) fn type_bits(&self) -> u32 {
        let mut t = 0;
        if self.send > 0 {
            t |= ptype::SEND;
        }
        if self.receive {
            t |= ptype::RECEIVE;
        }
        if self.send_once > 0 {
            t |= ptype::SEND_ONCE;
        }
        if self.set {
            t |= ptype::PORT_SET;
        }
        if self.dead > 0 {
            t |= ptype::DEAD_NAME;
        }
        if self.dn.is_some() {
            t |= ptype::DNREQUEST;
        }
        t
    }

    fn unused(&self) -> bool {
        !self.receive && self.send == 0 && self.send_once == 0 && self.dead == 0 && !self.set
    }
}

/// A task's port name space.
#[derive(Debug, Default)]
pub(super) struct Space {
    names: HashMap<u32, Entry>,
    /// A port's name here, for its send and receive rights (a send-once
    /// right gets a name of its own each time).
    by_port: HashMap<usize, u32>,
    next: u32,
    /// Its port sets, by name.
    sets: HashMap<u32, Arc<PortSet>>,
    /// The kernel-memory limit of its VM, which its ports are charged to
    /// (told at the task's first call: [`Space::set_quota`]).
    quota: Option<Arc<Quota>>,
    /// What its names hold of that limit.
    charge: Charge,
}

/// `kern_return_t`s the port calls give.
pub(super) mod kr {
    pub const SUCCESS: u64 = 0;
    pub const NO_SPACE: u64 = 3;
    pub const INVALID_ARGUMENT: u64 = 4;
    pub const RESOURCE_SHORTAGE: u64 = 6;
    pub const RIGHT_EXISTS: u64 = 12;
    pub const NAME_EXISTS: u64 = 13;
    pub const INVALID_NAME: u64 = 15;
    pub const INVALID_RIGHT: u64 = 17;
    pub const INVALID_VALUE: u64 = 18;
    pub const UREFS_OVERFLOW: u64 = 19;
    pub const INVALID_CAPABILITY: u64 = 20;
}

fn key(p: &Arc<Port>) -> usize {
    Arc::as_ptr(p) as usize
}

impl Space {
    /// A space holding the task's, the main thread's and the host's ports
    /// at the names the loader told the task (`load::TASK_SELF_NAME`...).
    pub(super) fn new(task: &Arc<Port>, thread: &Arc<Port>) -> Self {
        let mut s = Self::default();
        s.next = 0x1000;
        use crate::darwin::load::{HOST_SELF_NAME, TASK_SELF_NAME, THREAD_SELF_NAME};
        for (name, port) in [
            (TASK_SELF_NAME, Arc::clone(task)),
            (THREAD_SELF_NAME, Arc::clone(thread)),
            (HOST_SELF_NAME, host_port()),
        ] {
            s.put(name, port.send_right());
        }
        s
    }

    /// A forked process's space: [`Space::new`]'s, the thread's port under
    /// `thread_name` (the forking thread's name for its own port).
    pub(super) fn forked(task: &Arc<Port>, thread: &Arc<Port>, thread_name: u32) -> Self {
        let mut s = Self::new(task, thread);
        use crate::darwin::load::THREAD_SELF_NAME;
        if thread_name != THREAD_SELF_NAME
            && thread_name != 0
            && !s.names.contains_key(&thread_name)
            && let Some(e) = s.names.remove(&THREAD_SELF_NAME)
        {
            s.by_port.insert(key(thread), thread_name);
            s.names.insert(thread_name, e);
        }
        s
    }

    /// A fresh name.
    fn fresh(&mut self) -> u32 {
        loop {
            self.next = self.next.wrapping_add(1).max(0x1000);
            let name = (self.next << 8) | 3;
            if !self.names.contains_key(&name) {
                return name;
            }
        }
    }

    /// How many names the space has.
    pub(super) fn names_in_use(&self) -> u32 {
        self.names.len() as u32
    }

    /// The rights `name` holds, a name whose port died seen as the dead
    /// name it now is.
    pub(super) fn get(&mut self, name: u32) -> Option<&Entry> {
        self.check(name);
        self.names.get(&name)
    }

    /// If `name`'s port died, it's a dead name now: its send and send-once
    /// references are dead-name ones (one more for a dead-name
    /// notification that went), as XNU's `ipc_right_check` makes them.
    fn check(&mut self, name: u32) {
        let Some(e) = self.names.get_mut(&name) else {
            return;
        };
        if e.receive || !e.port.as_ref().is_some_and(|p| p.is_dead()) {
            return;
        }
        let port = e.port.take().expect("checked");
        let fired = e.dn.take().is_some();
        e.dead += e.send + e.send_once + u32::from(fired);
        e.send = 0;
        e.send_once = 0;
        if self.by_port.get(&key(&port)) == Some(&name) {
            self.by_port.remove(&key(&port));
        }
        self.forget_if_unused(name);
    }

    /// The task's port for kernel object `kobj` of its own (the task's,
    /// the host's), as the space names it.
    pub(super) fn kernel_name(&self, want: impl Fn(&Kobj) -> bool) -> Option<u32> {
        self.names
            .iter()
            .find(|(_, e)| {
                e.port
                    .as_ref()
                    .and_then(|p| p.kobj.as_ref())
                    .is_some_and(&want)
            })
            .map(|(&n, _)| n)
    }

    /// Put `right` under `name` (free, or this port's name here already).
    fn put(&mut self, name: u32, right: Right) {
        let k = key(&right.port);
        let e = self
            .names
            .entry(name)
            .or_insert_with(|| Entry::empty(Some(Arc::clone(&right.port))));
        match right.kind {
            disp::PORT_SEND_ONCE => {
                e.send_once += 1;
                right.settle();
            }
            disp::PORT_RECEIVE => {
                e.receive = true;
                self.by_port.insert(k, name);
                right.settle();
            }
            _ => {
                e.send = e.send.saturating_add(1);
                self.by_port.insert(k, name);
                if e.send == 1 {
                    // The name holds the port's count of it now.
                    right.settle();
                }
                // Otherwise the name had one: this one merges into it
                // (dropped, one fewer).
            }
        }
    }

    /// A new port with its receive right (and `send` send rights) under a
    /// fresh name, or under `want` if it's given and free.
    pub(super) fn allocate(
        &mut self,
        kobj: Option<Kobj>,
        send: u32,
        want: Option<u32>,
    ) -> Result<u32, u64> {
        let name = match want {
            Some(n) if self.names.contains_key(&n) => return Err(kr::NAME_EXISTS),
            Some(0 | u32::MAX) => return Err(kr::INVALID_VALUE),
            _ if !self.room() => return Err(kr::NO_SPACE),
            Some(n) => n,
            None => self.fresh(),
        };
        let port = match kobj {
            Some(_) => Port::new(kobj),
            None => Port::charged(self.quota.as_ref(), false).ok_or(kr::RESOURCE_SHORTAGE)?,
        };
        self.put(name, Right::new(Arc::clone(&port), disp::PORT_RECEIVE));
        for _ in 0..send {
            self.put(name, port.make_send());
        }
        Ok(name)
    }

    /// The kernel-memory limit its ports are charged to from now on.
    pub(super) fn set_quota(&mut self, quota: &Arc<Quota>) {
        self.quota = Some(Arc::clone(quota));
    }

    /// Whether the space may hold one name more: it has fewer than the
    /// most there may be, and the kernel-memory limit has room for what
    /// its names are counted as (by the 64, given back as they go).
    fn room(&mut self) -> bool {
        if self.names.len() >= NAMES_MAX {
            return false;
        }
        let held = (self.names.len() as u64 + 1).next_multiple_of(64);
        self.charge.resize(self.quota.as_ref(), held * NAME_COST)
    }

    /// A new Mach timer port (`mk_timer_create`), disarmed: its name, if
    /// there is room for one.
    pub(super) fn allocate_timer(&mut self) -> Result<u32, u64> {
        if !self.room() {
            return Err(kr::NO_SPACE);
        }
        let port = Port::charged(self.quota.as_ref(), true).ok_or(kr::RESOURCE_SHORTAGE)?;
        Ok(self.insert_receive(port))
    }

    /// A port set, or a dead name: its name, if there is room for one.
    pub(super) fn allocate_other(&mut self, set: bool) -> Result<u32, u64> {
        if !self.room() {
            return Err(kr::NO_SPACE);
        }
        let name = self.fresh();
        let mut e = Entry::empty(None);
        if set {
            e.set = true;
            self.sets.insert(
                name,
                Arc::new(PortSet {
                    members: Mutex::new(Vec::new()),
                    chan: super::wait::channel(),
                    watchers: Mutex::new(Vec::new()),
                }),
            );
        } else {
            e.dead = 1;
        }
        self.names.insert(name, e);
        Ok(name)
    }

    /// A receive right to `port` (a new one) under a fresh name.
    pub(super) fn insert_receive(&mut self, port: Arc<Port>) -> u32 {
        let name = self.fresh();
        self.put(name, Right::new(port, disp::PORT_RECEIVE));
        name
    }

    /// What receiving on `name` takes messages from: its port (a receive
    /// right) or its port set.
    pub(super) fn source(&self, name: u32) -> Option<Source> {
        if let Some(s) = self.sets.get(&name) {
            return Some(Source::Set(Arc::clone(s)));
        }
        self.receive_port(name).map(Source::Port)
    }

    /// Take member `member` (a receive right) out of whatever set it's in,
    /// and put it in set `set` (0: none) — `mach_port_move_member`; with
    /// `only_into`, `mach_port_insert_member` (it may be in others too).
    pub(super) fn move_member(&mut self, member: u32, set: u32, only_into: bool) -> u64 {
        let Some(port) = self.receive_port(member) else {
            return kr::INVALID_RIGHT;
        };
        let into = if set == 0 {
            None
        } else {
            match self.sets.get(&set) {
                Some(s) => Some(Arc::clone(s)),
                None => return kr::INVALID_NAME,
            }
        };
        if !only_into {
            self.leave_sets(member, &port);
        }
        if let Some(s) = into {
            let mut m = s.members.lock().unwrap();
            if !m.iter().any(|(n, _)| *n == member) {
                m.push((member, Arc::clone(&port)));
                add_key(&port.sets, s.chan);
                for w in s.watchers.lock().unwrap().iter() {
                    add_key(&port.sets, *w);
                }
            }
        }
        kr::SUCCESS
    }

    /// Take `member` (`port`) out of every set it's in.
    fn leave_sets(&self, member: u32, port: &Arc<Port>) {
        for s in self.sets.values() {
            s.members.lock().unwrap().retain(|(n, _)| *n != member);
            port.sets.lock().unwrap().retain(|c| *c != s.chan);
        }
    }

    /// `mach_port_extract_member(member, set)`.
    pub(super) fn extract_member(&mut self, member: u32, set: u32) -> u64 {
        let Some(s) = self.sets.get(&set) else {
            return kr::INVALID_NAME;
        };
        let mut m = s.members.lock().unwrap();
        let before = m.len();
        m.retain(|(n, _)| *n != member);
        if m.len() == before {
            return 0x0f; // KERN_NOT_IN_SET
        }
        if let Some(p) = self.receive_port(member) {
            p.sets.lock().unwrap().retain(|c| *c != s.chan);
        }
        kr::SUCCESS
    }

    /// Take `right` into the space: its name here — or, with no room for
    /// a name more, the null name, the right gone (as a message's rights
    /// go on XNU when its receiver's space is full).
    pub(super) fn insert(&mut self, right: Right) -> u32 {
        let named = right.kind != disp::PORT_SEND_ONCE
            && !right.port.is_dead()
            && self
                .by_port
                .get(&key(&right.port))
                .is_some_and(|n| self.names.contains_key(n));
        if !named && !self.room() {
            return 0;
        }
        if right.port.is_dead() && right.kind != disp::PORT_RECEIVE {
            right.settle();
            let name = self.fresh();
            let mut e = Entry::empty(None);
            e.dead = 1;
            self.names.insert(name, e);
            return name;
        }
        if right.kind == disp::PORT_SEND_ONCE {
            let name = self.fresh();
            self.put(name, right);
            return name;
        }
        let k = key(&right.port);
        let name = match self.by_port.get(&k) {
            Some(&n) if self.names.contains_key(&n) => n,
            _ => self.fresh(),
        };
        self.put(name, right);
        name
    }

    /// Take the right `disposition` says out of `name`, for a message: what
    /// it carries. `Ok(None)` for `MACH_PORT_NULL`/`DEAD`.
    pub(super) fn take(&mut self, name: u32, disposition: u32) -> Result<Option<Right>, u64> {
        if name == 0 || name == u32::MAX {
            return Ok(None);
        }
        self.check(name);
        let e = self.names.get_mut(&name).ok_or(kr::INVALID_NAME)?;
        let Some(port) = e.port.clone() else {
            // A dead name: what it sends is a dead right.
            return if e.dead > 0 {
                if matches!(disposition, disp::MOVE_SEND | disp::MOVE_SEND_ONCE) {
                    e.dead -= 1;
                    self.forget_if_unused(name);
                }
                Ok(None)
            } else {
                Err(kr::INVALID_RIGHT)
            };
        };
        let right = match disposition {
            disp::COPY_SEND if e.send > 0 => port.send_right(),
            disp::MOVE_SEND if e.send > 1 => {
                e.send -= 1;
                port.send_right()
            }
            disp::MOVE_SEND if e.send == 1 => {
                // The name's send right itself leaves.
                e.send = 0;
                Right::new(Arc::clone(&port), disp::PORT_SEND)
            }
            disp::MAKE_SEND if e.receive => port.make_send(),
            disp::MAKE_SEND_ONCE if e.receive => port.make_send_once(),
            disp::MOVE_SEND_ONCE if e.send_once > 0 => {
                e.send_once -= 1;
                Right::new(Arc::clone(&port), disp::PORT_SEND_ONCE)
            }
            disp::MOVE_RECEIVE if e.receive => {
                e.receive = false;
                self.leave_sets(name, &port);
                Right::new(Arc::clone(&port), disp::PORT_RECEIVE)
            }
            // (A send right asked to be copied as send-once, and the like.)
            _ => return Err(kr::INVALID_RIGHT),
        };
        self.forget_if_unused(name);
        Ok(Some(right))
    }

    /// The port `name` holds the receive right of.
    pub(super) fn receive_port(&self, name: u32) -> Option<Arc<Port>> {
        let e = self.names.get(&name)?;
        if e.receive { e.port.clone() } else { None }
    }

    /// A send with `MACH_SEND_NOTIFY` through `name` found its port's
    /// queue full: its send-possible request, if it has one, is armed.
    pub(super) fn arm_send_possible(&self, name: u32) {
        if let Some(d) = self.names.get(&name).and_then(|e| e.dn.as_ref()) {
            d.armed.store(true, Ordering::Release);
        }
    }

    /// The port `name` names, by whatever right.
    pub(super) fn port_named(&self, name: u32) -> Option<Arc<Port>> {
        self.names.get(&name)?.port.clone()
    }

    /// The port `name` holds a send (or send-once) right to.
    pub(super) fn send_port(&self, name: u32) -> Option<Arc<Port>> {
        let e = self.names.get(&name)?;
        if e.send > 0 || e.send_once > 0 {
            e.port.clone().filter(|p| !p.is_dead())
        } else {
            None
        }
    }

    /// `name`'s send references become `n`: with none left the name no
    /// longer holds a send right (one fewer for the port).
    fn set_send(&mut self, name: u32, n: u32) {
        let Some(e) = self.names.get_mut(&name) else {
            return;
        };
        let had = e.send > 0;
        e.send = n;
        if had && n == 0 {
            let port = e.port.clone();
            if !e.receive
                && let Some(p) = &port
                && self.by_port.get(&key(p)) == Some(&name)
            {
                self.by_port.remove(&key(p));
            }
            if let Some(p) = port {
                p.release_send();
            }
        }
    }

    /// `name`'s receive right is destroyed (`mach_port_mod_refs(RECEIVE,
    /// -1)`, `mach_port_destruct`, `mach_port_destroy`).
    fn drop_receive(&mut self, name: u32) {
        let Some(e) = self.names.get_mut(&name) else {
            return;
        };
        if !e.receive {
            return;
        }
        e.receive = false;
        if let Some(p) = e.port.clone() {
            self.leave_sets(name, &p);
            p.destroy_receive();
        }
        // Its send rights under the same name are dead names now.
        self.check(name);
    }

    /// `mach_port_mod_refs(name, right, delta)`.
    pub(super) fn mod_refs(&mut self, name: u32, which: u64, delta: i32) -> u64 {
        self.check(name);
        if which == right::RECEIVE && delta != 0 && self.guarded(name) {
            return kr::INVALID_RIGHT;
        }
        let Some(e) = self.names.get_mut(&name) else {
            return kr::INVALID_NAME;
        };
        let adjust = |v: u32| -> Result<u32, u64> {
            let n = i64::from(v) + i64::from(delta);
            if n < 0 {
                return Err(kr::INVALID_VALUE);
            }
            if n > i64::from(u16::MAX) {
                return Err(kr::UREFS_OVERFLOW);
            }
            Ok(n as u32)
        };
        let r = match which {
            right::SEND => {
                if e.send == 0 && delta != 0 {
                    return kr::INVALID_RIGHT;
                }
                match adjust(e.send) {
                    Ok(n) => {
                        self.set_send(name, n);
                        kr::SUCCESS
                    }
                    Err(k) => k,
                }
            }
            right::SEND_ONCE => {
                if e.send_once == 0 {
                    return kr::INVALID_RIGHT;
                }
                match delta {
                    0 => kr::SUCCESS,
                    -1 => {
                        e.send_once -= 1;
                        if let Some(p) = e.port.clone() {
                            p.release_send_once();
                        }
                        kr::SUCCESS
                    }
                    _ => kr::INVALID_VALUE,
                }
            }
            right::DEAD_NAME => {
                if e.dead == 0 {
                    return kr::INVALID_RIGHT;
                }
                match adjust(e.dead) {
                    Ok(n) => {
                        e.dead = n;
                        kr::SUCCESS
                    }
                    Err(k) => k,
                }
            }
            right::RECEIVE => {
                if !e.receive {
                    return kr::INVALID_RIGHT;
                }
                if !(-1..=0).contains(&delta) {
                    return kr::INVALID_VALUE;
                }
                if delta < 0 {
                    self.drop_receive(name);
                }
                kr::SUCCESS
            }
            right::PORT_SET => {
                if !e.set {
                    return kr::INVALID_RIGHT;
                }
                if delta < 0 {
                    e.set = false;
                    self.sets.remove(&name);
                }
                kr::SUCCESS
            }
            _ => return kr::INVALID_VALUE,
        };
        self.forget_if_unused(name);
        r
    }

    /// `mach_port_deallocate(name)`: one send, send-once or dead-name
    /// reference fewer.
    pub(super) fn deallocate(&mut self, name: u32) -> u64 {
        self.check(name);
        let Some(e) = self.names.get_mut(&name) else {
            return kr::INVALID_NAME;
        };
        if e.send > 0 {
            let n = e.send - 1;
            self.set_send(name, n);
        } else if e.send_once > 0 {
            e.send_once -= 1;
            if let Some(p) = e.port.clone() {
                p.release_send_once();
            }
        } else if e.dead > 0 {
            e.dead -= 1;
        } else {
            return kr::INVALID_RIGHT;
        }
        self.forget_if_unused(name);
        kr::SUCCESS
    }

    /// The port whose receive right `name` is here.
    fn received(&self, name: u32) -> Result<&Arc<Port>, u64> {
        let e = self.names.get(&name).ok_or(kr::INVALID_NAME)?;
        e.port
            .as_ref()
            .filter(|_| e.receive)
            .ok_or(kr::INVALID_RIGHT)
    }

    /// Whether `name` is a guarded receive right: one that doesn't go by
    /// `mach_port_destroy` or `mach_port_mod_refs`.
    fn guarded(&self, name: u32) -> bool {
        self.received(name)
            .is_ok_and(|p| p.guarded.load(Ordering::Acquire))
    }

    /// `mach_port_guard(name, guard, strict)`: `guard` becomes the port's
    /// context and has to be given to take the guard off or destruct the
    /// port. A port is guarded once.
    pub(super) fn guard(&mut self, name: u32, guard: u64) -> u64 {
        match self.received(name) {
            Err(k) => k,
            Ok(p) if p.guarded.swap(true, Ordering::AcqRel) => kr::INVALID_ARGUMENT,
            Ok(p) => {
                *p.context.lock().unwrap() = guard;
                kr::SUCCESS
            }
        }
    }

    /// `mach_port_unguard(name, guard)`, and `mach_port_swap_guard(name,
    /// guard, new)` with a guard to put in its place.
    pub(super) fn unguard(&mut self, name: u32, guard: u64, new: Option<u64>) -> u64 {
        let p = match self.received(name) {
            Ok(p) => p,
            Err(k) => return k,
        };
        let mut context = p.context.lock().unwrap();
        if !p.guarded.load(Ordering::Acquire) || *context != guard {
            return kr::INVALID_ARGUMENT;
        }
        *context = new.unwrap_or(0);
        p.guarded.store(new.is_some(), Ordering::Release);
        kr::SUCCESS
    }

    /// `mach_port_set_context(name, context)`: not a guarded port's.
    pub(super) fn set_context(&mut self, name: u32, context: u64) -> u64 {
        match self.received(name) {
            Err(k) => k,
            Ok(p) if p.guarded.load(Ordering::Acquire) => kr::INVALID_ARGUMENT,
            Ok(p) => {
                *p.context.lock().unwrap() = context;
                kr::SUCCESS
            }
        }
    }

    /// `mach_port_destruct(name, srdelta, guard)`: the receive right goes
    /// (the port dies), and `srdelta` send rights with it. A guarded port
    /// goes for its guard; one that isn't guarded has none to give.
    pub(super) fn destruct(&mut self, name: u32, srdelta: i32, guard: u64) -> u64 {
        let Some(e) = self.names.get(&name) else {
            return kr::INVALID_NAME;
        };
        if !e.receive {
            return kr::INVALID_RIGHT;
        }
        if let Some(p) = &e.port {
            let guarded = p.guarded.load(Ordering::Acquire);
            if (guarded && *p.context.lock().unwrap() != guard) || (!guarded && guard != 0) {
                return kr::INVALID_ARGUMENT;
            }
        }
        if srdelta > 0 || srdelta.unsigned_abs() > e.send {
            return kr::INVALID_VALUE;
        }
        let send = e.send - srdelta.unsigned_abs();
        self.set_send(name, send);
        self.drop_receive(name);
        self.forget_if_unused(name);
        kr::SUCCESS
    }

    /// `mach_port_insert_right(name, poly, disposition)`: give the task (it's
    /// this space) a right to the port `poly` names, under `name`.
    pub(super) fn insert_right(&mut self, name: u32, poly: u32, disposition: u32) -> u64 {
        if name == 0 || name == u32::MAX {
            return kr::INVALID_VALUE;
        }
        let right = match self.take(poly, disposition) {
            Ok(Some(r)) => r,
            Ok(None) => return kr::INVALID_CAPABILITY,
            Err(e) => return e,
        };
        self.insert_right_at(name, right)
    }

    /// Put `right` under `name`, as `mach_port_insert_right` does: a name
    /// free (and the port named nowhere else here), or this port's name.
    pub(super) fn insert_right_at(&mut self, name: u32, right: Right) -> u64 {
        if name == 0 || name == u32::MAX {
            return kr::INVALID_VALUE;
        }
        self.check(name);
        let here = self.by_port.get(&key(&right.port)).copied();
        match self.names.get(&name) {
            // The name is another port's.
            Some(e)
                if e.send_once != 0
                    || right.kind == disp::PORT_SEND_ONCE
                    || !e.port.as_ref().is_some_and(|p| Arc::ptr_eq(p, &right.port)) =>
            {
                return kr::NAME_EXISTS;
            }
            // The port has another name here (only a send-once right gets
            // a name of its own).
            None if here.is_some() && right.kind != disp::PORT_SEND_ONCE => {
                return kr::RIGHT_EXISTS;
            }
            _ => {}
        }
        self.put(name, right);
        kr::SUCCESS
    }

    /// Ask for notification `msgid` about `name` (`sync` as
    /// `mach_port_request_notification` takes it), sent through `notify` (a
    /// send-once right; `None` cancels): the previous request's right.
    pub(super) fn request_notification(
        &mut self,
        name: u32,
        msgid: i32,
        sync: u32,
        notify: Option<Right>,
    ) -> Result<Option<Right>, u64> {
        if notify
            .as_ref()
            .is_some_and(|r| r.kind != disp::PORT_SEND_ONCE)
        {
            return Err(kr::INVALID_CAPABILITY);
        }
        self.check(name);
        let e = self.names.get_mut(&name).ok_or(kr::INVALID_NAME)?;
        match msgid {
            // A send-possible request is a dead-name request too (XNU keeps
            // them in the same table, and a port's death answers both with
            // a dead-name notification); the send-possible notification
            // goes when a send with MACH_SEND_NOTIFY found the queue full
            // and there is room again ([`Port::made_room`]).
            notify::id::DEAD_NAME | notify::id::SEND_POSSIBLE => {
                let Some(port) = e.port.clone() else {
                    // Dead already: the notification goes at once (the
                    // name one reference more for it) — for a dead-name
                    // request if `sync` says so, else it is refused; for a
                    // send-possible request always, as XNU's
                    // `ipc_right_request_alloc` treats those. (libdispatch
                    // watches a port it sends to this way, and may only
                    // get to ask after the port's owner is gone.)
                    if e.dead == 0 {
                        return Err(kr::INVALID_RIGHT);
                    }
                    if sync == 0 && msgid != notify::id::SEND_POSSIBLE {
                        return Err(kr::INVALID_ARGUMENT);
                    }
                    if let Some(to) = notify {
                        e.dead += 1;
                        notify::dead_name(to, name);
                    }
                    return Ok(None);
                };
                if e.send == 0 && e.send_once == 0 && !e.receive {
                    return Err(kr::INVALID_RIGHT);
                }
                let mut rights = port.rights.lock().unwrap();
                if port.is_dead() {
                    // It died between check() and taking the lock. Retry
                    // as a dead name, including the old request's uref.
                    drop(rights);
                    return self.request_notification(name, msgid, sync, notify);
                }
                let previous = e.dn.take().and_then(|d| {
                    rights.dnrequests.retain(|r| !Arc::ptr_eq(r, &d));
                    d.notify.lock().unwrap().take()
                });
                if let Some(to) = notify {
                    let d = Arc::new(DnRequest {
                        name,
                        notify: Mutex::new(Some(to)),
                        armed: AtomicBool::new(false),
                    });
                    e.dn = Some(Arc::clone(&d));
                    rights.dnrequests.push(d);
                }
                Ok(previous)
            }
            notify::id::NO_SENDERS => {
                let Some(port) = e.port.clone().filter(|_| e.receive) else {
                    return Err(kr::INVALID_RIGHT);
                };
                let mut r = port.rights.lock().unwrap();
                let previous = r.nsrequest.take().map(|(_, to)| to);
                if let Some(to) = notify {
                    if r.srights == 0 && r.mscount >= sync {
                        let mscount = r.mscount;
                        drop(r);
                        notify::no_senders(to, mscount);
                    } else {
                        r.nsrequest = Some((sync, to));
                    }
                }
                Ok(previous)
            }
            notify::id::PORT_DESTROYED => {
                let Some(port) = e.port.clone().filter(|_| e.receive) else {
                    return Err(kr::INVALID_RIGHT);
                };
                if sync != 0 {
                    return Err(kr::INVALID_VALUE);
                }
                let mut r = port.rights.lock().unwrap();
                let previous = r.pdrequest.take();
                r.pdrequest = notify;
                Ok(previous)
            }
            _ => Err(kr::INVALID_VALUE),
        }
    }

    /// The port `name` holds the receive right of: its receive status
    /// (`mach_port_status_t`'s words).
    pub(super) fn receive_status(&mut self, name: u32) -> Result<[u32; 10], u64> {
        let port = self.receive_port(name).ok_or(kr::INVALID_RIGHT)?;
        let set = self
            .sets
            .iter()
            .find(|(_, s)| {
                s.members
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|(_, p)| Arc::ptr_eq(p, &port))
            })
            .map_or(0, |(&n, _)| n);
        let queued = port.queue.lock().unwrap().len() as u32;
        let r = port.rights.lock().unwrap();
        // pset, seqno, mscount, qlimit, msgcount, sorights, srights,
        // pdrequest, nsrequest, flags.
        Ok([
            set,
            0,
            r.mscount,
            port.qlimit.load(Ordering::Acquire),
            queued,
            r.sorights,
            u32::from(r.srights > 0),
            u32::from(r.pdrequest.is_some()),
            u32::from(r.nsrequest.is_some()),
            0,
        ])
    }

    /// `name` holds nothing any more: it goes, and a dead-name request on
    /// it with it (a port-deleted notification).
    fn forget_if_unused(&mut self, name: u32) {
        if !self.names.get(&name).is_some_and(Entry::unused) {
            return;
        }
        let e = self.names.remove(&name).expect("checked");
        if let Some(p) = &e.port {
            let k = key(p);
            if self.by_port.get(&k) == Some(&name) {
                self.by_port.remove(&k);
            }
        }
        cancel_dn(e);
    }

    /// `mach_port_destroy` removes all rights under one name.
    pub(super) fn destroy_name(&mut self, name: u32) -> u64 {
        if self.guarded(name) {
            return kr::INVALID_RIGHT;
        }
        let Some(e) = self.names.remove(&name) else {
            return kr::INVALID_NAME;
        };
        if e.set {
            self.sets.remove(&name);
        }
        if let Some(port) = &e.port {
            if e.receive {
                self.leave_sets(name, port);
            }
            if self.by_port.get(&key(port)) == Some(&name) {
                self.by_port.remove(&key(port));
            }
        }
        e.release();
        kr::SUCCESS
    }

    /// The task is gone (or exec'd a new image): every right it holds is
    /// released — receive rights destroyed (their ports die), send rights
    /// one fewer, send-once rights dropped (their notifications), dead-name
    /// requests cancelled (port-deleted).
    pub(super) fn destroy(&mut self) {
        self.by_port.clear();
        self.sets.clear();
        for (_, e) in self.names.drain() {
            e.release();
        }
    }
}

impl Entry {
    fn release(self) {
        if let Some(p) = &self.port {
            if self.receive {
                p.destroy_receive();
            }
            if self.send > 0 {
                p.release_send();
            }
            for _ in 0..self.send_once {
                p.release_send_once();
            }
        }
        cancel_dn(self);
    }
}

impl Drop for Space {
    fn drop(&mut self) {
        self.destroy();
    }
}

/// An entry going away with a dead-name request: the request is
/// cancelled, its right told the name is deleted.
fn cancel_dn(e: Entry) {
    let Some(d) = e.dn else {
        return;
    };
    if let Some(p) = &e.port {
        let mut rights = p.rights.lock().unwrap();
        if p.is_dead() {
            return; // Death took the request and will deliver DEAD_NAME.
        }
        rights.dnrequests.retain(|r| !Arc::ptr_eq(r, &d));
    }
    let to = d.notify.lock().unwrap().take();
    if let Some(to) = to {
        notify::port_deleted(to, d.name);
    }
}

/// `MACH_MSG_*_DESCRIPTOR` types.
pub(super) mod desc {
    pub const PORT: u8 = 0;
    pub const OOL: u8 = 1;
    pub const OOL_PORTS: u8 = 2;
    pub const OOL_VOLATILE: u8 = 3;
    pub const GUARDED_PORT: u8 = 4;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn space(pid: i32) -> Space {
        Space::new(
            &Port::new(Some(Kobj::Task(pid))),
            &Port::new(Some(Kobj::Thread(pid))),
        )
    }

    fn srights(s: &Space, name: u32) -> u32 {
        let p = s.names.get(&name).unwrap().port.clone().unwrap();
        p.rights.lock().unwrap().srights
    }

    #[test]
    fn rights_come_and_go_by_name() {
        let mut s = space(1);
        let n = s.allocate(None, 0, None).unwrap();
        assert_eq!(s.get(n).unwrap().type_bits(), ptype::RECEIVE);
        assert_eq!(s.insert_right(n, n, disp::MAKE_SEND), kr::SUCCESS);
        assert_eq!(s.get(n).unwrap().type_bits(), ptype::RECEIVE | ptype::SEND);
        assert_eq!(srights(&s, n), 1);
        // A send-once right made for a message, and taken back in elsewhere.
        let once = s.take(n, disp::MAKE_SEND_ONCE).unwrap().unwrap();
        let m = s.insert(once);
        assert_ne!(m, n, "a send-once right has a name of its own");
        assert_eq!(s.deallocate(m), kr::SUCCESS);
        assert!(s.get(m).is_none());
        // Dropped unused: a send-once notification on the port.
        let p = s.receive_port(n).unwrap();
        assert_eq!(p.queue.lock().unwrap().pop_front().unwrap().id, 71);
        // A second send right to the same port is the same name.
        let send = s.take(n, disp::COPY_SEND).unwrap().unwrap();
        assert_eq!(srights(&s, n), 2, "one under the name, one in transit");
        assert_eq!(s.insert(send), n);
        assert_eq!(s.get(n).unwrap().send, 2);
        assert_eq!(srights(&s, n), 1, "merged into the name's");
        assert_eq!(s.mod_refs(n, right::SEND, -2), kr::SUCCESS);
        assert_eq!(srights(&s, n), 0);
        assert_eq!(s.destruct(n, 0, 0), kr::SUCCESS);
        assert!(s.get(n).is_none(), "nothing left under the name");
        assert_eq!(s.deallocate(n), kr::INVALID_NAME);
    }

    #[test]
    fn the_task_and_host_ports_are_there_from_the_start() {
        let mut s = space(7);
        let t = s.get(crate::darwin::load::TASK_SELF_NAME).unwrap();
        assert!(matches!(t.port.as_ref().unwrap().kobj, Some(Kobj::Task(7))));
        assert_eq!(t.type_bits(), ptype::SEND);
        assert_eq!(
            s.kernel_name(|k| matches!(k, Kobj::Host)),
            Some(crate::darwin::load::HOST_SELF_NAME)
        );
    }

    #[test]
    fn a_guarded_port_goes_only_for_its_guard() {
        let mut s = space(1);
        let n = s.allocate(None, 1, None).unwrap();
        // No guard to give for a port that has none.
        assert_eq!(s.destruct(n, 0, 7), kr::INVALID_ARGUMENT);
        assert_eq!(s.unguard(n, 7, None), kr::INVALID_ARGUMENT);
        assert_eq!(s.set_context(n, 5), kr::SUCCESS);
        // Guarded, the guard is its context; it is guarded once.
        assert_eq!(s.guard(n, 7), kr::SUCCESS);
        assert_eq!(*s.receive_port(n).unwrap().context.lock().unwrap(), 7);
        assert_eq!(s.guard(n, 8), kr::INVALID_ARGUMENT);
        assert_eq!(s.set_context(n, 5), kr::INVALID_ARGUMENT);
        // The receive right stays, whatever else is asked.
        assert_eq!(s.mod_refs(n, right::RECEIVE, -1), kr::INVALID_RIGHT);
        assert_eq!(s.destroy_name(n), kr::INVALID_RIGHT);
        assert_eq!(s.destruct(n, 0, 8), kr::INVALID_ARGUMENT);
        assert_eq!(s.mod_refs(n, right::SEND, -1), kr::SUCCESS);
        assert!(s.receive_port(n).is_some());
        // Another guard in its place, then none: it goes as any port.
        assert_eq!(s.unguard(n, 8, Some(9)), kr::INVALID_ARGUMENT);
        assert_eq!(s.unguard(n, 7, Some(9)), kr::SUCCESS);
        assert_eq!(s.unguard(n, 7, None), kr::INVALID_ARGUMENT);
        assert_eq!(s.destruct(n, 0, 9), kr::SUCCESS);
        assert_eq!(s.guard(n, 1), kr::INVALID_NAME);
        // A send right has nothing to guard.
        let m = s.allocate(None, 1, None).unwrap();
        let r = s.take(m, disp::COPY_SEND).unwrap().unwrap();
        let mut other = space(2);
        let o = other.insert(r);
        assert_eq!(other.guard(o, 1), kr::INVALID_RIGHT);
        assert_eq!(s.guard(m, 3), kr::SUCCESS);
        assert_eq!(s.unguard(m, 3, None), kr::SUCCESS);
        assert_eq!(s.destroy_name(m), kr::SUCCESS);
    }

    #[test]
    fn a_dead_port_sends_dead_names() {
        let mut s = space(1);
        let n = s.allocate(None, 1, None).unwrap();
        let r = s.take(n, disp::COPY_SEND).unwrap().unwrap();
        assert_eq!(s.destruct(n, 0, 0), kr::SUCCESS);
        let d = s.insert(r);
        assert_eq!(s.get(d).unwrap().type_bits(), ptype::DEAD_NAME);
    }

    #[test]
    fn a_request_on_a_dead_name_is_answered_at_once_when_it_may_be() {
        let mut s = space(1);
        let n = s.allocate(None, 1, None).unwrap();
        let r = s.take(n, disp::COPY_SEND).unwrap().unwrap();
        let listener = s.allocate(None, 0, None).unwrap();
        assert_eq!(s.destruct(n, 0, 0), kr::SUCCESS);
        let dead = s.insert(r);
        let once = |s: &mut Space| s.take(listener, disp::MAKE_SEND_ONCE).unwrap();
        // A dead-name request that doesn't ask for it (`sync` 0): refused.
        let to = once(&mut s);
        assert_eq!(
            s.request_notification(dead, notify::id::DEAD_NAME, 0, to)
                .unwrap_err(),
            kr::INVALID_ARGUMENT
        );
        let q = s.receive_port(listener).unwrap();
        // (The right the refused request carried was dropped unused.)
        assert_eq!(
            q.queue.lock().unwrap().pop_front().unwrap().id,
            notify::id::SEND_ONCE
        );
        // A send-possible request always is, `sync` or not: the port its
        // sender watches may have died before it got to ask.
        let to = once(&mut s);
        assert!(
            s.request_notification(dead, notify::id::SEND_POSSIBLE, 0, to)
                .unwrap()
                .is_none()
        );
        let m = q.queue.lock().unwrap().pop_front().unwrap();
        assert_eq!(m.id, notify::id::DEAD_NAME);
        assert_eq!(&m.data[8..12], &dead.to_le_bytes());
        assert_eq!(
            s.get(dead).unwrap().dead,
            2,
            "one more for the notification"
        );
        // And a dead-name request with `sync`.
        let to = once(&mut s);
        s.request_notification(dead, notify::id::DEAD_NAME, 1, to)
            .unwrap();
        assert_eq!(
            q.queue.lock().unwrap().pop_front().unwrap().id,
            notify::id::DEAD_NAME
        );
        assert_eq!(s.get(dead).unwrap().dead, 3);
    }

    #[test]
    fn rights_cross_spaces_and_die_with_them() {
        let (mut a, mut b) = (space(1), space(2));
        let port = a.allocate(None, 0, None).unwrap();
        let notify = a.allocate(None, 0, None).unwrap();
        // b gets a send right; a asks to hear when b's last one goes.
        let r = a.take(port, disp::MAKE_SEND).unwrap().unwrap();
        let in_b = b.insert(r);
        let to = a.take(notify, disp::MAKE_SEND_ONCE).unwrap().unwrap();
        assert!(
            a.request_notification(port, notify::id::NO_SENDERS, 1, Some(to))
                .unwrap()
                .is_none()
        );
        // a's own port for b's: a dead-name request on it.
        let bport = b.allocate(None, 0, None).unwrap();
        let r = b.take(bport, disp::MAKE_SEND).unwrap().unwrap();
        let in_a = a.insert(r);
        let to = a.take(notify, disp::MAKE_SEND_ONCE).unwrap().unwrap();
        assert!(
            a.request_notification(in_a, notify::id::DEAD_NAME, 0, Some(to))
                .unwrap()
                .is_none()
        );
        assert_ne!(in_b, 0);
        // b goes: no senders left of a's port, b's port dead.
        b.destroy();
        let q = a.receive_port(notify).unwrap();
        let mut ids: Vec<i32> = q.queue.lock().unwrap().iter().map(|m| m.id).collect();
        // Unrelated names are released in arbitrary order.
        ids.sort_unstable();
        assert_eq!(ids, [notify::id::NO_SENDERS, notify::id::DEAD_NAME]);
        let e = a.get(in_a).unwrap();
        assert_eq!(e.type_bits(), ptype::DEAD_NAME);
        assert_eq!(e.dead, 2, "one for the right, one for the notification");
    }

    #[test]
    fn a_destroyed_port_goes_where_it_was_asked() {
        let mut a = space(1);
        let port = a.allocate(None, 0, None).unwrap();
        let notify = a.allocate(None, 0, None).unwrap();
        let to = a.take(notify, disp::MAKE_SEND_ONCE).unwrap().unwrap();
        a.request_notification(port, notify::id::PORT_DESTROYED, 0, Some(to))
            .unwrap();
        let p = a.receive_port(port).unwrap();
        assert_eq!(a.mod_refs(port, right::RECEIVE, -1), kr::SUCCESS);
        assert!(!p.is_dead(), "its receive right went to the notify port");
        let q = a.receive_port(notify).unwrap();
        let m = q.queue.lock().unwrap().pop_front().unwrap();
        assert_eq!(m.id, notify::id::PORT_DESTROYED);
        let Some(Desc::Port(Some(r))) = m.descs.into_iter().next() else {
            panic!("no receive right");
        };
        assert_eq!(r.kind, disp::PORT_RECEIVE);
        let back = a.insert(r);
        assert!(a.receive_port(back).is_some());
    }

    #[test]
    fn a_deleted_name_cancels_its_dead_name_request() {
        let mut a = space(1);
        let port = a.allocate(None, 0, None).unwrap();
        let notify = a.allocate(None, 0, None).unwrap();
        let once = a.take(port, disp::MAKE_SEND_ONCE).unwrap().unwrap();
        let so = a.insert(once);
        let to = a.take(notify, disp::MAKE_SEND_ONCE).unwrap().unwrap();
        a.request_notification(so, notify::id::DEAD_NAME, 0, Some(to))
            .unwrap();
        assert_eq!(a.deallocate(so), kr::SUCCESS);
        let q = a.receive_port(notify).unwrap();
        let m = q.queue.lock().unwrap().pop_front().unwrap();
        assert_eq!(m.id, notify::id::PORT_DELETED);
        assert_eq!(&m.data[8..12], &so.to_le_bytes());
        let p = a.receive_port(port).unwrap();
        assert_eq!(
            p.queue.lock().unwrap().pop_front().unwrap().id,
            notify::id::SEND_ONCE
        );
    }

    #[test]
    fn a_discarded_notification_cannot_notify_again() {
        let p = Port::new(None);
        let held = p.make_send_once();
        drop(p.make_send_once());
        assert_eq!(p.rights.lock().unwrap().sorights, 2);
        let msg = p.queue.lock().unwrap().pop_front().unwrap();
        assert_eq!(msg.id, notify::id::SEND_ONCE);
        drop(msg);
        assert_eq!(p.queue.lock().unwrap().len(), 0);
        assert_eq!(p.rights.lock().unwrap().sorights, 1);
        p.destroy_receive();
        drop(held);
        assert_eq!(p.rights.lock().unwrap().sorights, 0);
    }

    #[test]
    fn queued_sends_count_until_delivery_and_cancellation_returns_the_right() {
        let mut s = space(1);
        let name = s.allocate(None, 0, None).unwrap();
        let p = s.receive_port(name).unwrap();
        let listener = Port::new(None);
        notify::enqueue(p.make_send(), Kmsg::new(100, vec![], 0));
        s.request_notification(
            name,
            notify::id::NO_SENDERS,
            1,
            Some(listener.make_send_once()),
        )
        .unwrap();
        assert_eq!(listener.queue.lock().unwrap().len(), 0);
        let right = s
            .request_notification(name, notify::id::NO_SENDERS, 0, None)
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&listener, &right.port));
        let msg = p.queue.lock().unwrap().pop_front().unwrap();
        drop(msg);
        assert_eq!(listener.queue.lock().unwrap().len(), 0);
        // No sender remains. Re-registering now must fire immediately.
        s.request_notification(name, notify::id::NO_SENDERS, 1, Some(right))
            .unwrap();
        let m = listener.queue.lock().unwrap().pop_front().unwrap();
        assert_eq!(m.id, notify::id::NO_SENDERS);
        assert_eq!(&m.data[8..], &1u32.to_le_bytes());
    }

    #[test]
    fn ports_names_and_messages_are_charged_and_given_back() {
        let quota = Quota::new(1 << 20);
        let mut s = space(1);
        s.set_quota(&quota);
        let name = s.allocate(None, 0, None).unwrap();
        let held = quota.used();
        // The port, and its space's names by the 64.
        assert_eq!(held, PORT_COST + 64 * NAME_COST);
        let p = s.receive_port(name).unwrap();
        // A message the kernel makes is charged to the port's VM when it
        // is queued, with what it carries.
        let mut k = Kmsg::new(7, vec![0; 100], 0);
        k.descs.push(Desc::Ool(vec![0; 4096]));
        assert!(notify::enqueue(p.make_send_once(), k));
        assert_eq!(quota.used(), held + KMSG_COST + 100 + 32 + 4096);
        // Received (or destroyed with the port), it is given back.
        drop(p.queue.lock().unwrap().pop_front());
        assert_eq!(quota.used(), held);
        drop(p);
        assert_eq!(s.destroy_name(name), kr::SUCCESS);
        assert_eq!(quota.used(), 64 * NAME_COST);
        drop(s);
        assert_eq!(quota.used(), 0);
    }

    #[test]
    fn a_full_kernel_memory_limit_makes_no_port_and_queues_no_message() {
        // Room for the names and one port, and no more.
        let quota = Quota::new(64 * NAME_COST + PORT_COST + KMSG_COST);
        let mut s = space(1);
        s.set_quota(&quota);
        let name = s.allocate(None, 0, None).unwrap();
        assert_eq!(s.allocate(None, 0, None), Err(kr::RESOURCE_SHORTAGE));
        assert_eq!(s.allocate_timer(), Err(kr::RESOURCE_SHORTAGE));
        let p = s.receive_port(name).unwrap();
        // A message the limit has no room for is dropped, the right it was
        // sent through used.
        assert!(!notify::enqueue(
            p.make_send_once(),
            Kmsg::new(7, vec![0; 4096], 0)
        ));
        assert_eq!(p.queue.lock().unwrap().len(), 0);
        assert_eq!(p.rights.lock().unwrap().sorights, 0);
        assert!(notify::enqueue(p.make_send_once(), Kmsg::new(7, vec![], 0)));
        // With no room for the names, a right that needs a new one is
        // gone, and its name is the null one.
        let tiny = Quota::new(64 * NAME_COST);
        let mut t = space(2);
        t.set_quota(&tiny);
        let other = Port::new(None);
        // (Its own three names, a send right's, and sixty send-once
        // rights' are 64.)
        let send = t.insert(other.make_send());
        assert_ne!(send, 0);
        for _ in 0..60 {
            assert_ne!(t.insert(other.make_send_once()), 0);
        }
        assert_eq!(other.queue.lock().unwrap().len(), 0);
        assert_eq!(t.insert(other.make_send_once()), 0);
        // (Gone unused: its port is told so.)
        let m = other.queue.lock().unwrap().pop_front().unwrap();
        assert_eq!(m.id, notify::id::SEND_ONCE);
        drop(m);
        assert_eq!(other.rights.lock().unwrap().sorights, 60);
        assert_eq!(t.allocate_other(false), Err(kr::NO_SPACE));
        // One more reference to a right it has a name for needs none.
        assert_eq!(t.insert(other.make_send()), send);
        assert_eq!(t.get(send).unwrap().send, 2);
    }

    #[test]
    fn a_queue_is_full_at_its_limit_and_tells_who_asked_when_it_has_room() {
        let mut s = space(1);
        let name = s.allocate(None, 1, None).unwrap();
        let p = s.receive_port(name).unwrap();
        assert_eq!(p.qlimit.load(Ordering::Acquire), QLIMIT_DEFAULT);
        for _ in 0..QLIMIT_DEFAULT {
            assert!(!p.full());
            notify::enqueue(p.make_send(), Kmsg::new(1, vec![], 0));
        }
        assert!(p.full());
        // A send-possible request on the name, armed by a send that found
        // the queue full: told once there is room, and only once.
        let listener = Port::new(None);
        s.request_notification(
            name,
            notify::id::SEND_POSSIBLE,
            0,
            Some(listener.make_send_once()),
        )
        .unwrap();
        p.made_room();
        assert_eq!(listener.queue.lock().unwrap().len(), 0, "not armed");
        s.arm_send_possible(name);
        p.made_room();
        assert_eq!(listener.queue.lock().unwrap().len(), 0, "still full");
        drop(p.queue.lock().unwrap().pop_front());
        p.made_room();
        let m = listener.queue.lock().unwrap().pop_front().unwrap();
        assert_eq!(m.id, notify::id::SEND_POSSIBLE);
        assert_eq!(&m.data[8..12], &name.to_le_bytes());
        p.made_room();
        assert_eq!(listener.queue.lock().unwrap().len(), 0);
        // A limit of none: a send right's message always has to wait.
        p.qlimit.store(0, Ordering::Release);
        while p.queue.lock().unwrap().pop_front().is_some() {}
        assert!(p.full());
        p.qlimit.store(1, Ordering::Release);
        assert!(!p.full());
        notify::take_wakes();
    }
}
