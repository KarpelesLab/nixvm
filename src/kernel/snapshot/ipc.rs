//! Snapshots of IPC and event state (docs/snapshot.md, area ipc): eventfds,
//! timerfds, signalfds, pidfds, epoll instances, `AF_UNIX` sockets (with the
//! descriptors in flight on them), named FIFOs, pseudo-terminals, POSIX
//! message queues and System V message queues and semaphores.
//!
//! Each kind lives in its own table; descriptors refer to an entry by index.
//! Capture walks the descriptor tables (and, through the sockets, the
//! descriptors in flight), gathering the entries they refer to; restore
//! rebuilds the tables first, so descriptors made from the snapshot point
//! at them. Ptys and message queues keep their slots (the guest sees them
//! in `/dev/pts/N`, `mqueue:[N]`); the anonymous ones are renumbered
//! densely. The socket table is saved whole, with area network's
//! ([`crate::kernel::net`]'s snapshot module), `AF_UNIX` sockets in it.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::{FdCapture, SnapshotError, corrupt, unsupported};
use crate::fs::MountTable;
use crate::kernel::fd::FifoOpen;
use crate::kernel::{Fd, GroupLife, Kernel, Shared};
use crate::snapshot::image::{self as img, MachineImage};

/// A mounted filesystem, as the mount table hands it out.
type MountedFs = Arc<std::sync::Mutex<Box<dyn crate::fs::MountFs>>>;

/// Where filesystem identities point, for translating them into terms that
/// survive a restore: a device number or a mounted filesystem's address,
/// to the mount point.
#[derive(Default)]
pub(super) struct NodeNames {
    devs: BTreeMap<u64, String>,
    fs_ptrs: BTreeMap<usize, String>,
}

impl NodeNames {
    pub(super) fn new(vfs: &mut MountTable, mounts: &[(String, MountedFs)]) -> Self {
        let mut n = Self::default();
        for (point, fs) in mounts {
            n.fs_ptrs
                .insert(Arc::as_ptr(fs).cast::<()>() as usize, point.clone());
            if let Some(a) = vfs.stat(point) {
                n.devs.entry(a.dev).or_insert_with(|| point.clone());
            }
        }
        n
    }

    /// A node's `(dev, ino)` as the mount it's on and its inode.
    pub(super) fn node(&self, (dev, ino): (u64, u64)) -> Result<img::NodeImage, SnapshotError> {
        if (dev, ino) == (0, 0) {
            // A pipe reopened through `/proc/self/fd`: no node at all.
            return Ok(img::NodeImage::default());
        }
        let mount = self
            .devs
            .get(&dev)
            .ok_or_else(|| unsupported("a FIFO on a filesystem not mounted"))?;
        Ok(img::NodeImage {
            mount: mount.clone(),
            ino,
        })
    }

    /// An `AF_UNIX` routing key in restorable terms: an abstract name's
    /// stays as it is, a file's becomes its path.
    fn unix_key(&self, raw: &str) -> img::UnixKeyImage {
        let mut k = img::UnixKeyImage {
            raw: raw.to_string(),
            path: String::new(),
        };
        if raw.contains('\0') {
            return k;
        }
        if let Some((ptr, rel)) = raw.split_once(':')
            && let Ok(ptr) = usize::from_str_radix(ptr, 16)
            && let Some(point) = self.fs_ptrs.get(&ptr)
        {
            let rel = rel.trim_start_matches('/');
            k.path = match (point.as_str(), rel) {
                (p, "") => p.to_string(),
                ("/", r) => format!("/{r}"),
                (p, r) => format!("{p}/{r}"),
            };
        }
        k
    }
}

/// The node a [`img::NodeImage`] names in the restored machine, as `(dev,
/// ino)`.
fn node_key(vfs: &mut MountTable, n: &img::NodeImage) -> Result<(u64, u64), SnapshotError> {
    if n.mount.is_empty() {
        return Ok((0, 0));
    }
    let a = vfs
        .stat(&n.mount)
        .ok_or_else(|| corrupt(format!("a FIFO on {}, which isn't mounted", n.mount)))?;
    Ok((a.dev, n.ino))
}

/// What the descriptors met so far refer to, in this area's tables.
#[derive(Default)]
pub(super) struct Capture {
    eventfds: BTreeMap<usize, u64>,
    timerfds: BTreeMap<usize, u64>,
    signalfds: BTreeMap<usize, u64>,
    pidfds: BTreeMap<usize, u64>,
    epolls: BTreeMap<usize, u64>,
    fifo_opens: BTreeMap<usize, (u64, FifoOpen)>,
}

/// `i`'s index among the entries met so far, giving it the next one.
fn dense(map: &mut BTreeMap<usize, u64>, i: usize) -> u64 {
    let n = map.len() as u64;
    *map.entry(i).or_insert(n)
}

impl Capture {
    /// Fill in `f` for descriptor `fd` if it's of this area: whether it was.
    pub(super) fn fd(&mut self, fd: &Fd, f: &mut img::FdImage) -> bool {
        let (kind, index) = match fd {
            Fd::Eventfd(i) => ("eventfd", dense(&mut self.eventfds, *i)),
            Fd::Timerfd(i) => ("timerfd", dense(&mut self.timerfds, *i)),
            Fd::Signalfd(i) => ("signalfd", dense(&mut self.signalfds, *i)),
            Fd::Pidfd(i) => ("pidfd", dense(&mut self.pidfds, *i)),
            Fd::Epoll(i) => ("epoll", dense(&mut self.epolls, *i)),
            Fd::PtyMaster(n) => ("pty-master", *n as u64),
            Fd::PtySlave(n) => ("pty-slave", *n as u64),
            Fd::Tty => ("tty", 0),
            Fd::Mqueue { q, flags, .. } => {
                f.flags = *flags;
                ("mqueue", *q as u64)
            }
            _ => return false,
        };
        kind.clone_into(&mut f.kind);
        f.index = index;
        true
    }

    /// The index of a named FIFO's open.
    pub(super) fn fifo_open(&mut self, o: &FifoOpen) -> u64 {
        let n = self.fifo_opens.len() as u64;
        self.fifo_opens.entry(o.id()).or_insert((n, o.clone())).0
    }
}

/// Gather this area's state the descriptors (all imaged by now, in `cap`)
/// refer to, into `m`. The machine is stopped, with `sh` locked.
pub(super) fn capture(
    k: &Kernel,
    sh: &Shared,
    cap: &mut FdCapture,
    names: &NodeNames,
    m: &mut MachineImage,
) -> Result<(), SnapshotError> {
    // The socket table (area network's), with what's in flight on its
    // `AF_UNIX` sockets.
    {
        let key = |raw: &str| names.unix_key(raw);
        m.net = Some(
            k.net
                .lock()
                .unwrap()
                .snapshot_image(&key, &mut |fd| cap.image(fd))?,
        );
    }
    // Named-FIFO opens.
    let mut opens: Vec<_> = cap.ipc.fifo_opens.values().collect();
    opens.sort_by_key(|(n, _)| *n);
    for (_, o) in opens {
        m.fifo_opens.push(img::FifoOpenImage {
            node: names.node(o.node())?,
            nonblock: o.nonblock(),
            rdwr: o.rdwr(),
        });
    }
    // The event descriptors, in their snapshot order.
    {
        let mut pf = k.pollfds.lock().unwrap();
        let now = super::poll::now_ns();
        let order = |map: &BTreeMap<usize, u64>| {
            let mut v: Vec<(u64, usize)> = map.iter().map(|(&i, &n)| (n, i)).collect();
            v.sort_unstable();
            v.into_iter().map(|(_, i)| i).collect::<Vec<_>>()
        };
        let ipc = &cap.ipc;
        let check = |i: usize, len: usize, what: &str| {
            if i < len {
                Ok(i)
            } else {
                Err(corrupt(format!("a descriptor of no {what}")))
            }
        };
        for i in order(&ipc.eventfds) {
            let i = check(i, pf.eventfds.len(), "eventfd")?;
            m.eventfds.push(pf.eventfd_image(i));
        }
        for i in order(&ipc.timerfds) {
            let i = check(i, pf.timerfds.len(), "timerfd")?;
            m.timerfds.push(pf.timerfd_image(i, now));
        }
        for i in order(&ipc.signalfds) {
            let i = check(i, pf.signalfds.len(), "signalfd")?;
            m.signalfds.push(pf.signalfd_image(i));
        }
        for i in order(&ipc.pidfds) {
            let i = check(i, pf.pidfds.len(), "pidfd")?;
            m.pidfds.push(pf.pidfd_image(i));
        }
        for i in order(&ipc.epolls) {
            let i = check(i, pf.epolls.len(), "epoll instance")?;
            m.epolls.push(pf.epoll_image(i));
        }
        m.mqueues = pf.mqueue_images();
    }
    m.ptys = k.ptys.lock().unwrap().snapshot_image();
    m.sysv = sh.ipc.snapshot_image().map_err(unsupported)?;
    Ok(())
}

/// What a descriptor made from the snapshot needs from this area's tables.
#[derive(Default)]
pub(super) struct Load {
    counts: [usize; 5],
    fifo_opens: Vec<FifoOpen>,
    holds: BTreeMap<usize, Arc<()>>,
    ptys: usize,
}

impl Load {
    /// The descriptor `f` names, if it's of this area.
    pub(super) fn fd(&self, f: &img::FdImage) -> Result<Option<Fd>, SnapshotError> {
        let i = usize::try_from(f.index).map_err(|_| corrupt("a descriptor index"))?;
        let check = |n: usize, what: &str| {
            if i < self.counts[n] {
                Ok(i)
            } else {
                Err(corrupt(format!("a descriptor of no {what}")))
            }
        };
        Ok(Some(match f.kind.as_str() {
            "eventfd" => Fd::Eventfd(check(0, "eventfd")?),
            "timerfd" => Fd::Timerfd(check(1, "timerfd")?),
            "signalfd" => Fd::Signalfd(check(2, "signalfd")?),
            "pidfd" => Fd::Pidfd(check(3, "pidfd")?),
            "epoll" => Fd::Epoll(check(4, "epoll instance")?),
            "pty-master" | "pty-slave" => {
                if i >= self.ptys {
                    return Err(corrupt("a descriptor of no terminal"));
                }
                if f.kind == "pty-master" {
                    Fd::PtyMaster(i)
                } else {
                    Fd::PtySlave(i)
                }
            }
            "tty" => Fd::Tty,
            "mqueue" => Fd::Mqueue {
                q: i,
                flags: f.flags,
                hold: Arc::clone(
                    self.holds
                        .get(&i)
                        .ok_or_else(|| corrupt("a descriptor of no message queue"))?,
                ),
            },
            _ => return Ok(None),
        }))
    }

    /// A named FIFO's open by index.
    pub(super) fn fifo_open(&self, n: u64) -> Result<FifoOpen, SnapshotError> {
        self.fifo_opens
            .get(n as usize)
            .cloned()
            .ok_or_else(|| corrupt("a descriptor of no FIFO open"))
    }
}

/// A named FIFO's node in the restored machine.
pub(super) fn fifo_node(k: &mut Kernel, n: &img::NodeImage) -> Result<(u64, u64), SnapshotError> {
    node_key(k.vfs.get_mut().unwrap(), n)
}

/// Build this area's tables (but sockets) from `m`, into the new machine
/// `k`, before its descriptors are made.
pub(super) fn load_tables(k: &mut Kernel, m: &MachineImage) -> Result<Load, SnapshotError> {
    let now = super::poll::now_ns();
    let mut load = Load::default();
    {
        let vfs = k.vfs.get_mut().unwrap();
        for o in &m.fifo_opens {
            let node = node_key(vfs, &o.node)?;
            load.fifo_opens
                .push(FifoOpen::new(node, o.nonblock, o.rdwr));
        }
    }
    let pf = k.pollfds.get_mut().unwrap();
    for e in &m.eventfds {
        pf.push_eventfd(e);
    }
    for t in &m.timerfds {
        pf.push_timerfd(t, now);
    }
    for s in &m.signalfds {
        pf.push_signalfd(s);
    }
    for p in &m.pidfds {
        pf.push_pidfd(p);
    }
    for e in &m.epolls {
        pf.push_epoll(e);
    }
    load.counts = [
        m.eventfds.len(),
        m.timerfds.len(),
        m.signalfds.len(),
        m.pidfds.len(),
        m.epolls.len(),
    ];
    let mut held = 0;
    for q in &m.mqueues {
        held += pf.restore_mqueue(q).map_err(corrupt)?;
    }
    for q in &m.mqueues {
        let slot = q.slot as usize;
        if let Some(h) = pf.mq_hold(slot) {
            load.holds.insert(slot, h);
        }
    }
    if let Some(p) = &m.ptys {
        let ptys = k.ptys.get_mut().unwrap();
        ptys.restore_image(p).map_err(corrupt)?;
        load.ptys = ptys.len();
    }
    if let Some(s) = &m.sysv {
        held += k
            .shared
            .get_mut()
            .unwrap()
            .ipc
            .restore_image(s)
            .map_err(corrupt)?;
    }
    // Queued messages count against the kernel's memory, as when sent.
    k.memory_quota.force_charge(held);
    Ok(load)
}

/// The second half of restoring the socket table, once the new machine `k`
/// has its descriptor tables and tasks (`lives`: each thread group's
/// liveness): the descriptors in flight on `AF_UNIX` sockets (`dec` makes
/// one), the processes their credentials name, and the names that are
/// files.
pub(super) fn load_sockets(
    k: &mut Kernel,
    m: &MachineImage,
    lives: &BTreeMap<i32, GroupLife>,
    dec: &mut dyn FnMut(&img::FdImage) -> Result<Fd, SnapshotError>,
) -> Result<(), SnapshotError> {
    let Some(n) = &m.net else { return Ok(()) };
    let vfs = k.vfs.get_mut().unwrap();
    let life = |pid: i32| lives.get(&pid).cloned();
    k.net
        .get_mut()
        .unwrap()
        .load_unix(n, &mut |path| vfs.identity(path), dec, &life)
}
