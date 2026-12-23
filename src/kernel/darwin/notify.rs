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

/// Note the senders waiting for room in `port`'s queue to be woken.
pub(super) fn wake_room(port: &Port) {
    WAKES.with(|w| {
        let mut w = w.borrow_mut();
        if !w.contains(&port.room) {
            w.push(port.room);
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
    // is marked dead, so nothing is queued on it after that. A message the
    // kernel made is charged to the port's VM here, and dropped if its
    // kernel-memory limit has no room for it.
    if port.is_dead()
        || !port
            .quota
            .as_ref()
            .is_none_or(|quota| kmsg.charge_to(quota))
    {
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

/// `MACH_NOTIFY_SEND_POSSIBLE`: the queue of the port `name` names, which
/// a send found full, has room.
pub(super) fn send_possible(to: Right, name: u32) {
    with_word(to, id::SEND_POSSIBLE, name);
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
            Self::darwin_wake_watchers(&mut sh, k);
        }
    }

    /// [`Kernel::darwin_flush_wakes`] with the process table held.
    pub(in crate::kernel) fn darwin_flush_wakes_locked(sh: &mut crate::kernel::Shared) {
        for k in take_wakes() {
            Self::darwin_wake_watchers(sh, k);
        }
    }

    /// What a Darwin process watches happened, and `key` is to hear of it:
    /// the threads parked on it wake. If it is a process's workqueue
    /// channel with no idle workqueue thread parked on it, the process
    /// owes the event a thread ([`super::workq::Bell`]): one of its
    /// threads asleep in the kernel is sent back through its call's entry
    /// to make it (a thread that is awake gets there by itself).
    pub(in crate::kernel) fn darwin_wake_watchers(sh: &mut crate::kernel::Shared, key: FutexKey) {
        if Self::futex_wake_key(sh, key, i64::from(i32::MAX), u32::MAX) > 0 {
            // Idle workqueue threads (or a kqueue's waiters): they look.
            return;
        }
        let mut rung = false;
        for p in sh.procs.iter_mut().flatten() {
            let Some(d) = p.info.darwin.as_ref().filter(|d| d.bell.chan == key) else {
                continue;
            };
            if !rung {
                d.bell.ring();
                rung = true;
            }
            if p.info.parked && p.info.run == crate::kernel::RunState::Running {
                p.info.parked = false;
                // To the SMP scheduler, which goes by progress and not by
                // `parked`, a wake is progress: the thread looks again.
                sh.wakes = sh.wakes.wrapping_add(1);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{ProcInfo, Process, RunState};

    /// A thread of Darwin task `task`, asleep in the kernel (on `wait`, if
    /// it waits on a channel).
    fn sleeper(task: &super::super::Task, pid: i32, wait: Option<FutexKey>) -> Process {
        Process {
            vcpu: None,
            info: ProcInfo {
                pid,
                run: RunState::Running,
                parked: true,
                futex_wait: wait,
                futex_bitset: u32::MAX,
                darwin: Some(Box::new(task.clone())),
                ..ProcInfo::default()
            },
        }
    }

    #[test]
    fn an_event_nobody_is_idle_for_sends_a_sleeping_thread_to_ask_for_a_thread() {
        let mut mounts = crate::fs::MountTable::new();
        mounts.mount("/", Box::new(crate::fs::TmpFs::new()));
        let k = Kernel::new(crate::abi::Arch::Aarch64, mounts);
        let mut sh = k.shared.lock().unwrap();
        let (watcher, other) = (super::super::Task::new(1, 1), super::super::Task::new(3, 3));
        // The watcher's main thread sleeps on something of its own; so
        // does another thread of it, and another process.
        let elsewhere = super::super::wait::channel();
        sh.procs.push(Some(sleeper(&watcher, 1, Some(elsewhere))));
        sh.procs.push(Some(sleeper(&watcher, 2, None)));
        sh.procs.push(Some(sleeper(&other, 3, None)));
        let parked = |sh: &crate::kernel::Shared| -> Vec<bool> {
            sh.procs.iter().flatten().map(|p| p.info.parked).collect()
        };
        // What it watches happens (a message from another process, say):
        // no workqueue thread is parked on its channel, so it owes the
        // event one, and one of its threads goes to make it.
        let wakes = sh.wakes;
        Kernel::darwin_wake_watchers(&mut sh, watcher.bell.chan);
        assert_eq!(parked(&sh), [false, true, true]);
        assert_ne!(sh.wakes, wakes, "progress, to the SMP scheduler");
        assert!(watcher.bell.owes());
        assert!(!watcher.bell.owes(), "paid once");
        assert!(!other.bell.owes(), "nobody else's business");
        // Its wait itself wasn't answered: it parks again after looking.
        let main = sh.procs[0].as_mut().unwrap();
        assert!(!main.info.futex_woken);
        main.info.parked = true;
        // With an idle workqueue thread parked there, that one wakes and
        // takes it: nothing is owed.
        sh.procs
            .push(Some(sleeper(&watcher, 4, Some(watcher.bell.chan))));
        Kernel::darwin_wake_watchers(&mut sh, watcher.bell.chan);
        assert_eq!(parked(&sh), [true, true, true, false]);
        assert!(sh.procs[3].as_ref().unwrap().info.futex_woken);
        assert!(!watcher.bell.owes());
        // Any other channel is only woken.
        Kernel::darwin_wake_watchers(&mut sh, elsewhere);
        assert!(!sh.procs[0].as_ref().unwrap().info.parked);
        assert!(!watcher.bell.owes());
    }
}
