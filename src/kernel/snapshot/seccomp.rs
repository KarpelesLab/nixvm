//! Snapshot area **seccomp user notification** (docs/snapshot.md, § 6):
//! the listeners `SECCOMP_FILTER_FLAG_NEW_LISTENER` filters have, with what
//! is in flight on them.
//!
//! * A **listener** is its filter's notification queue: the next id, each
//!   notification (the task, its `seccomp_data`, whether a supervisor has
//!   received it, the answer once given), the `SECCOMP_IOCTL_NOTIF_ADDFD`
//!   requests queued on one (each with the descriptor it installs, until
//!   the task has taken it) and the results of those whose notification is
//!   gone. Filters, descriptors and waiting tasks name it by its index in
//!   [`img::TaskStateImage::seccomp_listeners`].
//! * A **listener descriptor** is a descriptor of kind `seccomp-notify`:
//!   every one of a listener is the same open file (its last close
//!   detaches the listener), in a descriptor table, in flight on a socket or
//!   queued by an `ADDFD`.
//! * A **task waiting for its supervisor** has the notification it waits on
//!   in its [`img::SeccompImage`]: its call, issued again after the
//!   restore, finds the wait and carries on with it rather than being
//!   filtered (and notified) a second time. Likewise a call a supervisor
//!   let through (`SECCOMP_USER_NOTIF_FLAG_CONTINUE`) that then blocked,
//!   and a supervisor waiting in `ADDFD` for its task to take the
//!   descriptor. A supervisor blocked in `SECCOMP_IOCTL_NOTIF_RECV` or in
//!   `poll` holds nothing: its call is issued again.
//!
//! An older nixvm knows none of this and would restore the filters without
//! their listeners: a snapshot holding a listener is written at task-state
//! `compat` 2, which it refuses.

use std::cell::RefCell;
use std::sync::Arc;

use super::super::seccomp::{Listener, ListenerSet, NotifFile};
use super::super::{Fd, Process};
use super::{FdCapture, SnapshotError, corrupt, img, unsupported};

/// The listeners a snapshot being taken holds.
#[derive(Default)]
pub(super) struct Capture {
    set: ListenerSet,
    /// Each listener's image, once made.
    images: Vec<Option<img::SeccompListenerImage>>,
    /// Which have a descriptor in the snapshot.
    held: Vec<bool>,
}

impl Capture {
    /// The index a listener descriptor's image names.
    pub(super) fn descriptor(&mut self, file: &NotifFile) -> u64 {
        let n = self.set.index(file.listener()) as usize;
        if self.held.len() <= n {
            self.held.resize(n + 1, false);
        }
        self.held[n] = true;
        n as u64
    }

    /// The image of listener `n`, its queued descriptors recorded by `file`.
    fn image(&mut self, n: usize, image: img::SeccompListenerImage) -> &img::SeccompListenerImage {
        if self.images.len() <= n {
            self.images.resize(n + 1, None);
        }
        self.images[n].insert(image)
    }

    /// Every listener's image, once every descriptor of the machine is
    /// recorded.
    pub(super) fn finish(mut self) -> Result<Listeners, SnapshotError> {
        let mut images = Vec::with_capacity(self.set.list().len());
        for n in 0..self.set.list().len() {
            // One only a descriptor in flight on a socket named was found
            // after the tasks': no task is under its filter or waits on it,
            // so it has nothing queued (and what a queued descriptor refers
            // to could no longer be recorded).
            let image = if let Some(i) = self.images.get_mut(n).and_then(Option::take) {
                i
            } else {
                let l = Arc::clone(&self.set.list()[n]);
                l.image(&mut |_| {
                    Err(unsupported(
                        "a seccomp notification no task waits on, with a descriptor to install",
                    ))
                })?
            };
            // Its descriptors are all in tables, on sockets or queued by an
            // `ADDFD`; one held any other way couldn't be put back, and
            // without it the listener would never be detached.
            if !image.detached && !self.held.get(n).copied().unwrap_or(false) {
                return Err(unsupported(
                    "a seccomp user-notification listener whose descriptor is out of reach",
                ));
            }
            images.push(image);
        }
        Ok(Listeners {
            set: self.set,
            images,
        })
    }
}

/// The listeners of a snapshot being taken, all recorded.
pub(super) struct Listeners {
    /// By index, for what names them.
    pub(super) set: ListenerSet,
    pub(super) images: Vec<img::SeccompListenerImage>,
}

/// Record the listeners the tasks' filters and blocked calls name, and
/// every listener known so far (the descriptor tables are recorded by now).
/// A notification's queued `ADDFD` descriptors can be of any kind, so this
/// comes before the tables descriptors refer to are written; one may be a
/// listener's too, which is recorded in turn.
pub(super) fn capture_tasks(live: &[&Process], cap: &mut FdCapture) -> Result<(), SnapshotError> {
    for p in live {
        for l in p.info.seccomp.listeners() {
            cap.seccomp.set.index(l);
        }
    }
    let mut n = 0;
    while n < cap.seccomp.set.list().len() {
        let l = Arc::clone(&cap.seccomp.set.list()[n]);
        let image = l.image(&mut |fd: &Fd| cap.image(fd))?;
        cap.seccomp.image(n, image);
        n += 1;
    }
    Ok(())
}

/// Whether a task's seccomp state names a listener's queue (what an older
/// nixvm would drop).
pub(super) fn waits(s: &img::SeccompImage) -> bool {
    s.wait.is_some() || s.addfd.is_some() || s.continued
}

/// The listeners of a snapshot being restored.
pub(super) struct Load {
    listeners: Vec<Arc<Listener>>,
    /// Each listener's open file, once a descriptor of it was made.
    files: RefCell<Vec<Option<NotifFile>>>,
}

impl Load {
    /// The listeners `ts` holds, with nothing naming them yet.
    pub(super) fn new(ts: Option<&img::TaskStateImage>) -> Result<Self, SnapshotError> {
        let images = ts.map_or(&[][..], |t| &t.seccomp_listeners[..]);
        let listeners = images
            .iter()
            .map(|i| Listener::from_image(i).map_err(corrupt))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            files: RefCell::new(vec![None; listeners.len()]),
            listeners,
        })
    }

    /// The listeners, by index.
    pub(super) fn listeners(&self) -> &[Arc<Listener>] {
        &self.listeners
    }

    /// A descriptor of listener `index`: the one open file all of them are.
    pub(super) fn descriptor(&self, index: u64) -> Result<Fd, SnapshotError> {
        let n = usize::try_from(index)
            .ok()
            .filter(|&n| n < self.listeners.len())
            .ok_or_else(|| corrupt("a descriptor of no seccomp listener"))?;
        if self.listeners[n].detached() {
            return Err(corrupt("a descriptor of a detached seccomp listener"));
        }
        let mut files = self.files.borrow_mut();
        let file =
            files[n].get_or_insert_with(|| NotifFile::restored(Arc::clone(&self.listeners[n])));
        Ok(Fd::SeccompNotify(file.clone()))
    }

    /// Give the notifications in flight the descriptors queued on them
    /// (`fd` makes one), once the tables descriptors refer to are in; and
    /// check that every listener still attached has a descriptor somewhere.
    pub(super) fn load_files(
        &self,
        ts: Option<&img::TaskStateImage>,
        fd: &mut dyn FnMut(&img::FdImage) -> Result<Fd, SnapshotError>,
    ) -> Result<(), SnapshotError> {
        let Some(ts) = ts else { return Ok(()) };
        for (l, i) in self.listeners.iter().zip(&ts.seccomp_listeners) {
            l.load_files(i, fd)?;
        }
        let files = self.files.borrow();
        for (l, file) in self.listeners.iter().zip(files.iter()) {
            if file.is_none() && !l.detached() {
                return Err(corrupt("a seccomp listener with no descriptor"));
            }
        }
        Ok(())
    }
}
