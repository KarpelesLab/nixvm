//! Port notifications (`<mach/notify.h>`), and queueing a message the
//! kernel makes.
//!
//! A notification is a message the kernel sends through a send-once right
//! a task gave it through [`super::ipc::Space::request_notification`]:
//! a port's last send right gone (`NO_SENDERS`,
//! with the make-send count), a port dead (`DEAD_NAME`, with the
//! requester's name for it), a receive right destroyed with a request on
//! it (`PORT_DESTROYED`, carrying the receive right), a send-once right
//! dropped unused (`SEND_ONCE`, through that right itself), a name with a
//! dead-name request deleted first (`PORT_DELETED`).
//!
//! These happen wherever a right is released — a message destroyed, a task
//! gone, a reference dropped — often with a name space or the kernel's
//! process table locked. So queueing one never waits on anything but the
//! port's queue: the threads to wake (the port's receivers, its sets', the
//! kqueues and workqueues watching it) are noted for the calling host
//! thread, and woken when the kernel is back where it may lock the
//! scheduler ([`Kernel::darwin_flush_wakes`]).

use std::cell::RefCell;
use std::sync::Arc;

use super::Kernel;
use super::ipc::{Desc, Destination, Kmsg, Port, Right};
use crate::kernel::futex::FutexKey;

/// `MACH_NOTIFY_*` message IDs.
pub(super) mod id {
    pub const PORT_DELETED: i32 = 0o101;
    pub const SEND_POSSIBLE: i32 = 0o102;
    pub const PORT_DESTROYED: i32 = 0o105;
    pub const NO_SENDERS: i32 = 0o106;
    pub const SEND_ONCE: i32 = 0o107;
    pub const DEAD_NAME: i32 = 0o110;
}

/// `NDR_record`: little-endian integers, IEEE floats, ASCII.
pub(super) const NDR: [u8; 8] = [0, 0, 0, 0, 1, 0, 0, 0];

thread_local! {
    /// Channels to wake once the kernel may lock its process table.
    static WAKES: RefCell<Vec<FutexKey>> = const { RefCell::new(Vec::new()) };
}

/// Note `port`'s receivers and watchers to be woken.
pub(super) fn wake_port(port: &Port) {
    let sets = port.sets.lock().unwrap().clone();
    WAKES.with(|w| {
        let mut w = w.borrow_mut();
        for k in std::iter::once(port.chan).chain(sets) {
            if !w.contains(&k) {
                w.push(k);
            }
        }
    });
}

/// The channels noted to be woken, taken.
pub(super) fn take_wakes() -> Vec<FutexKey> {
    WAKES.with(|w| std::mem::take(&mut *w.borrow_mut()))
}

/// Who waits for something outside its kqueue (a process's exit, a
/// signal): the channels to wake when it happens.
#[derive(Debug, Default)]
pub(super) struct Watchers(std::sync::Mutex<Vec<FutexKey>>);

impl Watchers {
    /// Wake `key` too when it happens.
    pub(super) fn add(&self, key: FutexKey) {
        let mut l = self.0.lock().unwrap();
        if !l.contains(&key) {
            l.push(key);
        }
    }

    /// It happened: note them to be woken.
    pub(super) fn wake_later(&self) {
        let keys = self.0.lock().unwrap().clone();
        WAKES.with(|w| {
            let mut w = w.borrow_mut();
            for k in keys {
                if !w.contains(&k) {
                    w.push(k);
                }
            }
        });
    }
}

/// Queue `kmsg` on the port `to` is a right to, sent through it: whether it
/// went (a dead port's messages are dropped, the rights they carry with
/// them).
pub(super) fn enqueue(to: Right, mut kmsg: Kmsg) -> bool {
    let port = Arc::clone(&to.port);
    kmsg.dest_kind = to.kind;
    kmsg.dest = Some(Destination::new(to));
    let mut q = port.queue.lock().unwrap();
    // Checked under the queue's lock: a port dying takes its queue after it
    // is marked dead, so nothing is queued on it after that.
    if port.is_dead() {
        drop(q);
        drop(kmsg);
        return false;
    }
    q.push_back(kmsg);
    drop(q);
    wake_port(&port);
    true
}

/// A notification carrying a name (`DEAD_NAME`, `PORT_DELETED`) or a
/// count (`NO_SENDERS`): the NDR record, then it.
fn with_word(to: Right, id: i32, word: u32) {
    let mut data = NDR.to_vec();
    data.extend_from_slice(&word.to_le_bytes());
    enqueue(to, Kmsg::new(id, data, 0));
}

/// `MACH_NOTIFY_DEAD_NAME`: the port `name` named died.
pub(super) fn dead_name(to: Right, name: u32) {
    with_word(to, id::DEAD_NAME, name);
}

/// `MACH_NOTIFY_PORT_DELETED`: `name` (with a dead-name request) is gone.
pub(super) fn port_deleted(to: Right, name: u32) {
    with_word(to, id::PORT_DELETED, name);
}

/// `MACH_NOTIFY_NO_SENDERS`: no send rights are left; the make-send count.
pub(super) fn no_senders(to: Right, mscount: u32) {
    with_word(to, id::NO_SENDERS, mscount);
}

/// `MACH_NOTIFY_SEND_ONCE`: sent through the send-once right dropped.
pub(super) fn send_once(to: Right) {
    enqueue(to, Kmsg::new(id::SEND_ONCE, Vec::new(), 0));
}

/// `MACH_NOTIFY_PORT_DESTROYED`: a receive right that was to be destroyed,
/// handed over.
pub(super) fn port_destroyed(to: Right, receive: Right) {
    let mut k = Kmsg::new(id::PORT_DESTROYED, Vec::new(), 0);
    k.complex = true;
    k.descs.push(Desc::Port(Some(receive)));
    enqueue(to, k);
}

impl Kernel {
    /// Wake what messages queued on this host thread left to wake.
    pub(in crate::kernel) fn darwin_flush_wakes(&self) {
        let keys = take_wakes();
        if keys.is_empty() {
            return;
        }
        let mut sh = self.shared.lock().unwrap();
        for k in keys {
            Self::futex_wake_key(&mut sh, k, i64::from(i32::MAX), u32::MAX);
        }
    }

    /// [`Kernel::darwin_flush_wakes`] with the process table held.
    pub(in crate::kernel) fn darwin_flush_wakes_locked(sh: &mut crate::kernel::Shared) {
        for k in take_wakes() {
            Self::futex_wake_key(sh, k, i64::from(i32::MAX), u32::MAX);
        }
    }
}
