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
//! A task's name space is shared by its threads (`Task::space`). Messages
//! between tasks need the other task's space, which comes with
//! `fork`/`posix_spawn` (later); for now every port lives in one task.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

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
}

/// What a kernel port stands for.
#[derive(Debug, Clone)]
pub(super) enum Kobj {
    /// A task (its kernel process ID).
    Task(i32),
    /// A thread (its kernel thread ID).
    Thread(i32),
    Host,
    /// The bootstrap port: there is no launchd; every lookup fails.
    Bootstrap,
    /// A semaphore (`semaphore_create`).
    Semaphore(Arc<Semaphore>),
    /// A clock (`host_get_clock_service`).
    Clock,
    /// A voucher, or anything else the kernel names but serves nothing on.
    Inert,
}

/// A Mach semaphore: its count, and where its waiters park.
#[derive(Debug)]
pub(super) struct Semaphore {
    pub(super) count: Mutex<i64>,
    pub(super) chan: crate::kernel::futex::FutexKey,
}

impl Semaphore {
    pub(super) fn new(value: i64) -> Arc<Self> {
        Arc::new(Self {
            count: Mutex::new(value),
            chan: super::wait::channel(),
        })
    }
}

/// A port: a queue, or a kernel object.
#[derive(Debug)]
pub(super) struct Port {
    pub(super) kobj: Option<Kobj>,
    pub(super) queue: Mutex<VecDeque<Kmsg>>,
    /// Its context (`mach_port_construct`'s, `mach_port_set_context`).
    pub(super) context: Mutex<u64>,
    /// Its receive right is gone: messages to it are dropped, its send
    /// rights are dead names.
    pub(super) dead: std::sync::atomic::AtomicBool,
    /// Where threads receiving from it park.
    pub(super) chan: crate::kernel::futex::FutexKey,
    /// Where threads receiving from the port sets it's in park.
    pub(super) sets: Mutex<Vec<crate::kernel::futex::FutexKey>>,
    /// A Mach timer port's (`mk_timer_create`) deadline when armed, in
    /// `mach_absolute_time` units; `None` for any other port.
    pub(super) timer: Option<Mutex<Option<u64>>>,
}

/// A port set: ports received from together (`MACH_PORT_RIGHT_PORT_SET`).
#[derive(Debug)]
pub(super) struct PortSet {
    /// Its members, with their names in the task's space.
    pub(super) members: Mutex<Vec<(u32, Arc<Port>)>>,
    /// Where threads receiving from it park.
    pub(super) chan: crate::kernel::futex::FutexKey,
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

impl Source {
    /// Where its receivers park.
    pub(super) fn chan(&self) -> crate::kernel::futex::FutexKey {
        match self {
            Self::Port(p) => p.chan,
            Self::Set(s) => s.chan,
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
        Arc::new(Self {
            kobj,
            queue: Mutex::new(VecDeque::new()),
            context: Mutex::new(0),
            dead: std::sync::atomic::AtomicBool::new(false),
            chan: super::wait::channel(),
            sets: Mutex::new(Vec::new()),
            timer: None,
        })
    }

    /// A new Mach timer port (`mk_timer_create`), disarmed.
    pub(super) fn new_timer() -> Arc<Self> {
        Arc::new(Self {
            kobj: None,
            queue: Mutex::new(VecDeque::new()),
            context: Mutex::new(0),
            dead: std::sync::atomic::AtomicBool::new(false),
            chan: super::wait::channel(),
            sets: Mutex::new(Vec::new()),
            timer: Some(Mutex::new(None)),
        })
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
                q.push_back(Kmsg {
                    complex: false,
                    dest_kind: disp::PORT_SEND,
                    id: 0,
                    reply: None,
                    descs: Vec::new(),
                    data: vec![0; 24],
                    sender: [0; 5],
                });
            }
        }
    }

    /// When an armed timer port fires (`mach_absolute_time` units).
    pub(super) fn timer_deadline(&self) -> Option<u64> {
        *self.timer.as_ref()?.lock().unwrap()
    }
}

/// The host port: one for the whole VM.
pub(super) fn host_port() -> Arc<Port> {
    static HOST: std::sync::OnceLock<Arc<Port>> = std::sync::OnceLock::new();
    Arc::clone(HOST.get_or_init(|| Port::new(Some(Kobj::Host))))
}

/// A right in transit, or held.
#[derive(Debug, Clone)]
pub(super) struct Right {
    pub(super) port: Arc<Port>,
    /// `disp::PORT_RECEIVE`, `PORT_SEND` or `PORT_SEND_ONCE`.
    pub(super) kind: u32,
}

impl Kmsg {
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
#[derive(Debug, Clone)]
pub(super) struct Entry {
    pub(super) port: Option<Arc<Port>>,
    pub(super) receive: bool,
    /// Send-right user references.
    pub(super) send: u32,
    pub(super) send_once: u32,
    pub(super) dead: u32,
    pub(super) set: bool,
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
}

/// `kern_return_t`s the port calls give.
pub(super) mod kr {
    pub const SUCCESS: u64 = 0;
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
        let mut s = Self {
            next: 0x1000,
            ..Self::default()
        };
        use crate::darwin::load::{HOST_SELF_NAME, TASK_SELF_NAME, THREAD_SELF_NAME};
        for (name, port) in [
            (TASK_SELF_NAME, Arc::clone(task)),
            (THREAD_SELF_NAME, Arc::clone(thread)),
            (HOST_SELF_NAME, host_port()),
        ] {
            s.by_port.insert(key(&port), name);
            let mut e = Entry::empty(Some(port));
            e.send = 1;
            s.names.insert(name, e);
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

    pub(super) fn get(&self, name: u32) -> Option<&Entry> {
        self.names.get(&name)
    }

    /// The task's port for kernel object `kobj` of its own (the task's,
    /// the host's), as the space names it.
    #[cfg(test)]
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
            Some(n) => n,
            None => self.fresh(),
        };
        let port = Port::new(kobj);
        self.by_port.insert(key(&port), name);
        let mut e = Entry::empty(Some(port));
        e.receive = true;
        e.send = send;
        self.names.insert(name, e);
        Ok(name)
    }

    /// A port set, or a dead name.
    pub(super) fn allocate_other(&mut self, set: bool) -> u32 {
        let name = self.fresh();
        let mut e = Entry::empty(None);
        if set {
            e.set = true;
            self.sets.insert(
                name,
                Arc::new(PortSet {
                    members: Mutex::new(Vec::new()),
                    chan: super::wait::channel(),
                }),
            );
        } else {
            e.dead = 1;
        }
        self.names.insert(name, e);
        name
    }

    /// A receive right to `port` under a fresh name.
    pub(super) fn insert_receive(&mut self, port: Arc<Port>) -> u32 {
        let name = self.fresh();
        self.by_port.insert(key(&port), name);
        let mut e = Entry::empty(Some(port));
        e.receive = true;
        self.names.insert(name, e);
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
            for s in self.sets.values() {
                s.members.lock().unwrap().retain(|(n, _)| *n != member);
                port.sets.lock().unwrap().retain(|c| *c != s.chan);
            }
        }
        if let Some(s) = into {
            let mut m = s.members.lock().unwrap();
            if !m.iter().any(|(n, _)| *n == member) {
                m.push((member, Arc::clone(&port)));
                port.sets.lock().unwrap().push(s.chan);
            }
        }
        kr::SUCCESS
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

    /// Take `right` into the space: its name here.
    pub(super) fn insert(&mut self, right: Right) -> u32 {
        if right.port.dead.load(std::sync::atomic::Ordering::Acquire)
            && right.kind != disp::PORT_RECEIVE
        {
            let name = self.fresh();
            let mut e = Entry::empty(None);
            e.dead = 1;
            self.names.insert(name, e);
            return name;
        }
        if right.kind == disp::PORT_SEND_ONCE {
            let name = self.fresh();
            let mut e = Entry::empty(Some(right.port));
            e.send_once = 1;
            self.names.insert(name, e);
            return name;
        }
        let k = key(&right.port);
        let name = match self.by_port.get(&k) {
            Some(&n) if self.names.contains_key(&n) => n,
            _ => {
                let n = self.fresh();
                self.by_port.insert(k, n);
                self.names
                    .insert(n, Entry::empty(Some(Arc::clone(&right.port))));
                n
            }
        };
        let e = self.names.get_mut(&name).expect("just named");
        if right.kind == disp::PORT_RECEIVE {
            e.receive = true;
        } else {
            e.send = e.send.saturating_add(1);
        }
        name
    }

    /// Take the right `disposition` says out of `name`, for a message: what
    /// it carries. `Ok(None)` for `MACH_PORT_NULL`/`DEAD`.
    pub(super) fn take(&mut self, name: u32, disposition: u32) -> Result<Option<Right>, u64> {
        if name == 0 || name == u32::MAX {
            return Ok(None);
        }
        let e = self.names.get_mut(&name).ok_or(kr::INVALID_NAME)?;
        let Some(port) = e.port.clone() else {
            // A dead name: what it sends is a dead right.
            return if e.dead > 0 {
                Ok(None)
            } else {
                Err(kr::INVALID_RIGHT)
            };
        };
        let kind = match disposition {
            disp::COPY_SEND if e.send > 0 => disp::PORT_SEND,
            disp::MOVE_SEND if e.send > 0 => {
                e.send -= 1;
                disp::PORT_SEND
            }
            disp::MAKE_SEND if e.receive => disp::PORT_SEND,
            disp::MAKE_SEND_ONCE if e.receive => disp::PORT_SEND_ONCE,
            disp::MOVE_SEND_ONCE if e.send_once > 0 => {
                e.send_once -= 1;
                disp::PORT_SEND_ONCE
            }
            disp::MOVE_RECEIVE if e.receive => {
                e.receive = false;
                disp::PORT_RECEIVE
            }
            // (A send right asked to be copied as send-once, and the like.)
            _ => return Err(kr::INVALID_RIGHT),
        };
        let unused = e.unused();
        if unused {
            self.names.remove(&name);
            self.by_port.remove(&key(&port));
        }
        Ok(Some(Right { port, kind }))
    }

    /// The port `name` holds the receive right of.
    pub(super) fn receive_port(&self, name: u32) -> Option<Arc<Port>> {
        let e = self.names.get(&name)?;
        if e.receive { e.port.clone() } else { None }
    }

    /// The port `name` holds a send (or send-once) right to.
    pub(super) fn send_port(&self, name: u32) -> Option<Arc<Port>> {
        let e = self.names.get(&name)?;
        if e.send > 0 || e.send_once > 0 {
            e.port.clone()
        } else {
            None
        }
    }

    /// `mach_port_mod_refs(name, right, delta)`.
    pub(super) fn mod_refs(&mut self, name: u32, which: u64, delta: i32) -> u64 {
        let Some(e) = self.names.get_mut(&name) else {
            return kr::INVALID_NAME;
        };
        let adjust = |v: &mut u32| -> u64 {
            let n = i64::from(*v) + i64::from(delta);
            if n < 0 {
                return kr::INVALID_VALUE;
            }
            if n > i64::from(u16::MAX) {
                return kr::UREFS_OVERFLOW;
            }
            *v = n as u32;
            kr::SUCCESS
        };
        let r = match which {
            right::SEND => {
                if e.send == 0 && delta != 0 {
                    return kr::INVALID_RIGHT;
                }
                adjust(&mut e.send)
            }
            right::SEND_ONCE => {
                if e.send_once == 0 {
                    return kr::INVALID_RIGHT;
                }
                adjust(&mut e.send_once)
            }
            right::DEAD_NAME => {
                if e.dead == 0 {
                    return kr::INVALID_RIGHT;
                }
                adjust(&mut e.dead)
            }
            right::RECEIVE => {
                if !e.receive {
                    return kr::INVALID_RIGHT;
                }
                if delta < 0 {
                    e.receive = false;
                    if let Some(p) = &e.port {
                        p.dead.store(true, std::sync::atomic::Ordering::Release);
                        p.queue.lock().unwrap().clear();
                    }
                }
                kr::SUCCESS
            }
            right::PORT_SET => {
                if !e.set {
                    return kr::INVALID_RIGHT;
                }
                if delta < 0 {
                    e.set = false;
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
        let Some(e) = self.names.get_mut(&name) else {
            return kr::INVALID_NAME;
        };
        if e.send > 0 {
            e.send -= 1;
        } else if e.send_once > 0 {
            e.send_once -= 1;
        } else if e.dead > 0 {
            e.dead -= 1;
        } else {
            return kr::INVALID_RIGHT;
        }
        self.forget_if_unused(name);
        kr::SUCCESS
    }

    /// `mach_port_destruct(name, srdelta, guard)`: the receive right goes
    /// (the port dies), and `srdelta` send rights with it.
    pub(super) fn destruct(&mut self, name: u32, srdelta: i32) -> u64 {
        let Some(e) = self.names.get_mut(&name) else {
            return kr::INVALID_NAME;
        };
        if !e.receive {
            return kr::INVALID_RIGHT;
        }
        e.receive = false;
        e.send = (i64::from(e.send) + i64::from(srdelta)).max(0) as u32;
        if let Some(p) = &e.port {
            p.dead.store(true, std::sync::atomic::Ordering::Release);
            p.queue.lock().unwrap().clear();
        }
        self.forget_if_unused(name);
        kr::SUCCESS
    }

    /// `mach_port_insert_right(name, poly, disposition)`: give the task (it's
    /// this space) a right to the port `poly` names, under `name`.
    pub(super) fn insert_right(&mut self, name: u32, poly: u32, disposition: u32) -> u64 {
        if name != poly {
            // Rights under another name: only for a port it doesn't hold.
            let right = match self.take(poly, disposition) {
                Ok(Some(r)) => r,
                Ok(None) => return kr::INVALID_CAPABILITY,
                Err(e) => return e,
            };
            if self.names.contains_key(&name) || self.by_port.contains_key(&key(&right.port)) {
                return kr::NAME_EXISTS;
            }
            self.by_port.insert(key(&right.port), name);
            let mut e = Entry::empty(Some(right.port));
            match right.kind {
                disp::PORT_SEND_ONCE => e.send_once = 1,
                disp::PORT_RECEIVE => e.receive = true,
                _ => e.send = 1,
            }
            self.names.insert(name, e);
            return kr::SUCCESS;
        }
        let Some(e) = self.names.get_mut(&name) else {
            return kr::INVALID_NAME;
        };
        match disposition {
            disp::MAKE_SEND if e.receive => e.send = e.send.saturating_add(1),
            disp::COPY_SEND | disp::MOVE_SEND if e.send > 0 => {
                if disposition == disp::COPY_SEND {
                    e.send = e.send.saturating_add(1);
                }
            }
            disp::MAKE_SEND_ONCE if e.receive => e.send_once = e.send_once.saturating_add(1),
            _ => return kr::INVALID_RIGHT,
        }
        kr::SUCCESS
    }

    fn forget_if_unused(&mut self, name: u32) {
        if let Some(e) = self.names.get(&name)
            && e.unused()
        {
            if let Some(p) = &e.port {
                let k = key(p);
                if self.by_port.get(&k) == Some(&name) {
                    self.by_port.remove(&k);
                }
            }
            self.names.remove(&name);
        }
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

    #[test]
    fn rights_come_and_go_by_name() {
        let mut s = space(1);
        let n = s.allocate(None, 0, None).unwrap();
        assert_eq!(s.get(n).unwrap().type_bits(), ptype::RECEIVE);
        assert_eq!(s.insert_right(n, n, disp::MAKE_SEND), kr::SUCCESS);
        assert_eq!(s.get(n).unwrap().type_bits(), ptype::RECEIVE | ptype::SEND);
        // A send-once right made for a message, and taken back in elsewhere.
        let once = s.take(n, disp::MAKE_SEND_ONCE).unwrap().unwrap();
        let m = s.insert(once);
        assert_ne!(m, n, "a send-once right has a name of its own");
        assert_eq!(s.deallocate(m), kr::SUCCESS);
        assert!(s.get(m).is_none());
        // A second send right to the same port is the same name.
        let send = s.take(n, disp::COPY_SEND).unwrap().unwrap();
        assert_eq!(s.insert(send), n);
        assert_eq!(s.get(n).unwrap().send, 2);
        assert_eq!(s.mod_refs(n, right::SEND, -2), kr::SUCCESS);
        assert_eq!(s.destruct(n, 0), kr::SUCCESS);
        assert!(s.get(n).is_none(), "nothing left under the name");
        assert_eq!(s.deallocate(n), kr::INVALID_NAME);
    }

    #[test]
    fn the_task_and_host_ports_are_there_from_the_start() {
        let s = space(7);
        let t = s.get(crate::darwin::load::TASK_SELF_NAME).unwrap();
        assert!(matches!(t.port.as_ref().unwrap().kobj, Some(Kobj::Task(7))));
        assert_eq!(t.type_bits(), ptype::SEND);
        assert_eq!(
            s.kernel_name(|k| matches!(k, Kobj::Host)),
            Some(crate::darwin::load::HOST_SELF_NAME)
        );
    }

    #[test]
    fn a_dead_port_sends_dead_names() {
        let mut s = space(1);
        let n = s.allocate(None, 1, None).unwrap();
        let r = s.take(n, disp::COPY_SEND).unwrap().unwrap();
        assert_eq!(s.destruct(n, 0), kr::SUCCESS);
        let d = s.insert(r);
        assert_eq!(s.get(d).unwrap().type_bits(), ptype::DEAD_NAME);
    }
}
