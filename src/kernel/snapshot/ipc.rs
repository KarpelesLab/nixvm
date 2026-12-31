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

use super::memory::FRAMES_PER_RUN;
use super::{FdCapture, SnapshotError, corrupt, unsupported};
use crate::fs::MountTable;
use crate::fs::mount::{socket_key, socket_node};
use crate::kernel::fd::FifoOpen;
use crate::kernel::ipc::ShmFrames;
use crate::kernel::net::UnixFile;
use crate::kernel::{Fd, GroupLife, Kernel, Shared};
use crate::snapshot::SnapshotWriter;
use crate::snapshot::container::kind;
use crate::snapshot::image::{self as img, MachineImage};
use crate::snapshot::rec::Bytes;
use crate::vcpu::GuestMemory;
use crate::vcpu::mem::{PAGE_SIZE, Prot};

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
    /// stays as it is, a file's becomes the path it was made at (`place`,
    /// the key itself where it's bound to no node), and its node if that
    /// path names another by now, or none.
    fn unix_key(&self, vfs: &mut MountTable, raw: &str, place: Option<&str>) -> img::UnixKeyImage {
        let mut k = img::UnixKeyImage {
            raw: raw.to_string(),
            ..img::UnixKeyImage::default()
        };
        if raw.contains('\0') {
            return k;
        }
        if let Some((ptr, rel)) = place.unwrap_or(raw).split_once(':')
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
        if let Some(node) = socket_node(raw)
            && (k.path.is_empty() || vfs.socket_identity(&k.path).0 != raw)
        {
            k.node = self.node(node).ok();
        }
        k
    }
}

/// The file `u` names in the restored machine.
fn unix_file(vfs: &mut MountTable, u: &img::UnixKeyImage) -> Result<UnixFile, SnapshotError> {
    Ok(UnixFile {
        key: match &u.node {
            Some(n) => socket_key(node_key(vfs, n)?),
            None => vfs.socket_identity(&u.path).0,
        },
        place: vfs.identity(&u.path),
    })
}

/// The node a [`img::NodeImage`] names in the restored machine, as `(dev,
/// ino)`.
fn node_key(vfs: &mut MountTable, n: &img::NodeImage) -> Result<(u64, u64), SnapshotError> {
    if n.mount.is_empty() {
        return Ok((0, 0));
    }
    let a = vfs
        .stat(&n.mount)
        .ok_or_else(|| corrupt(format!("a FIFO or socket on {}, not mounted", n.mount)))?;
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
/// refer to, into `m`. The machine is stopped, with `sh` locked; `mm_map`
/// is the snapshot's index of each address-space slot. The System V
/// shared-memory segments' frames, whose pages [`write_shm_pages`] writes.
pub(super) fn capture(
    k: &Kernel,
    sh: &Shared,
    cap: &mut FdCapture,
    names: &NodeNames,
    mm_map: &BTreeMap<usize, u32>,
    m: &mut MachineImage,
    handoff: bool,
) -> Result<ShmFrames, SnapshotError> {
    // The socket table (area network's), with what's in flight on its
    // `AF_UNIX` sockets.
    {
        let mut vfs = k.vfs.lock().unwrap();
        let mut key = |raw: &str, place: Option<&str>| names.unix_key(&mut vfs, raw, place);
        m.net = Some(k.net.lock().unwrap().snapshot_image(
            &mut key,
            &mut |fd| cap.image(fd),
            handoff,
        )?);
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
        let now = k.snapshot_wall_ns();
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
    let mut frames = ShmFrames::new();
    if let Some((im, f)) = sh
        .ipc
        .snapshot_image(mm_map, &sh.spaces)
        .map_err(unsupported)?
    {
        m.sysv = Some(im);
        frames = f;
    }
    Ok(frames)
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
    let now = k.snapshot_wall_ns();
    let mut load = Load::default();
    {
        let vfs = k.vfs.get_mut().unwrap();
        for o in &m.fifo_opens {
            let node = node_key(vfs, &o.node)?;
            load.fifo_opens
                .push(FifoOpen::of(k.fifos.node(node), o.nonblock, o.rdwr));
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
        .lock()
        .unwrap()
        .load_unix(n, &mut |u| unix_file(vfs, u), dec, &life)
}

/// Pages a [`img::SysvShmPages`] chunk holds at most.
const SHM_PAGES_PER_CHUNK: usize = 64;

/// A System V segment owns one frame per page even while detached.
/// A local handoff sends just their physical addresses in segment order.
pub(super) fn capture_segments(
    frames: &ShmFrames,
    runs: &mut Vec<img::FrameRun>,
) -> Result<(), SnapshotError> {
    for (id, pages) in frames {
        if pages.is_empty() || pages.len() > 1 << 28 {
            return Err(unsupported("invalid shared-memory segment size"));
        }
        for (index, chunk) in pages.chunks(FRAMES_PER_RUN).enumerate() {
            runs.push(img::FrameRun {
                kind: 2,
                target: id.cast_unsigned(),
                addr: (index * FRAMES_PER_RUN) as u64 * PAGE_SIZE,
                frames: chunk.to_vec(),
            });
        }
    }
    Ok(())
}

/// Reassemble each segment's frame list in order. The restored pool owns
/// the reservations until each segment takes over its initial references.
fn segment_frames(runs: &[img::FrameRun]) -> Result<BTreeMap<i32, Vec<u64>>, SnapshotError> {
    let mut segments = BTreeMap::<i32, Vec<u64>>::new();
    for run in runs.iter().filter(|r| r.kind == 2) {
        let pages = segments.entry(run.target.cast_signed()).or_default();
        if run.addr != pages.len() as u64 * PAGE_SIZE
            || !(1..=FRAMES_PER_RUN).contains(&run.frames.len())
        {
            return Err(corrupt("invalid shared-memory segment frame run"));
        }
        pages.extend_from_slice(&run.frames);
    }
    Ok(segments)
}

/// Write the System V shared-memory segments' pages that hold something
/// (`mem`: any address space, for the pool they're in).
pub(super) fn write_shm_pages<W: std::io::Write>(
    out: &mut SnapshotWriter<W>,
    frames: &ShmFrames,
    mem: &GuestMemory,
) -> Result<(), SnapshotError> {
    let cap = SHM_PAGES_PER_CHUNK * PAGE_SIZE as usize;
    for (id, fr) in frames {
        let mut pending: Option<img::SysvShmPages> = None;
        for (n, &f) in fr.iter().enumerate() {
            let page = mem.frame_page(f);
            if page.iter().all(|&b| b == 0) {
                continue;
            }
            let off = n as u64 * PAGE_SIZE;
            let contiguous = pending
                .as_ref()
                .is_some_and(|p| p.offset + p.data.0.len() as u64 == off && p.data.0.len() < cap);
            if !contiguous {
                if let Some(p) = pending.take() {
                    out.record(kind::SYSV_SHM_PAGES, true, &p)?;
                }
                pending = Some(img::SysvShmPages {
                    id: *id,
                    offset: off,
                    data: Bytes(Vec::with_capacity(cap)),
                });
            }
            pending
                .as_mut()
                .expect("just made")
                .data
                .0
                .extend_from_slice(&page[..]);
        }
        if let Some(p) = pending {
            out.record(kind::SYSV_SHM_PAGES, true, &p)?;
        }
    }
    Ok(())
}

/// The System V shared-memory segments of `m`, made again over the
/// restored address spaces (`spaces`, their pages in): each segment's
/// frames mapped where it's attached, with the protection its pages had
/// (`regions`). A shared pool already holds the pages named in `runs`.
/// Otherwise allocate fresh frames for [`fill_shm_pages`]. Return the
/// frames by segment id for [`load_shm`].
pub(super) fn restore_shm_frames(
    m: &MachineImage,
    spaces: &mut [GuestMemory],
    runs: Option<&[img::FrameRun]>,
) -> Result<BTreeMap<i32, Vec<u64>>, SnapshotError> {
    let mut out = BTreeMap::new();
    let mut shared = segment_frames(runs.unwrap_or_default())?;
    for g in m.sysv.iter().flat_map(|s| &s.shms) {
        let pages = usize::try_from(g.pages)
            .ok()
            .filter(|&p| p > 0 && p <= 1 << 28)
            .ok_or_else(|| corrupt("a shared-memory segment's size"))?;
        let pool = spaces
            .first()
            .ok_or_else(|| corrupt("shared memory with no address space"))?;
        let frames = if runs.is_some() {
            shared
                .remove(&g.id)
                .filter(|fr| fr.len() == pages && g.size.div_ceil(PAGE_SIZE) == g.pages)
                .ok_or_else(|| corrupt("incomplete shared-memory segment frame list"))?
        } else {
            pool.alloc_frames(pages)
                .ok_or_else(super::memory::out_of_memory)?
        };
        let len = g.pages * PAGE_SIZE;
        for a in &g.attaches {
            let s = m
                .spaces
                .get(a.space as usize)
                .and_then(Option::as_ref)
                .ok_or_else(|| corrupt("a segment attached in no address space"))?;
            let prot_at = |va: u64| {
                s.regions
                    .iter()
                    .find(|r| r.start <= va && va < r.end)
                    .map(|r| Prot(r.prot as u8))
            };
            let prot = prot_at(a.addr).ok_or_else(|| corrupt("a segment attached at no pages"))?;
            let mem = spaces
                .get_mut(a.space as usize)
                .ok_or_else(|| corrupt("a segment attached in no address space"))?;
            mem.map_frames(a.addr, &frames, prot)
                .map_err(|_| super::memory::out_of_memory())?;
            mem.name_range(
                a.addr,
                len,
                crate::vcpu::filemap::FileMap {
                    obj: None,
                    pgoff: 0,
                    shared: true,
                    maywrite: a.maywrite,
                    name: format!("/SYSV{:08x} (deleted)", g.perm.key as u32).into(),
                    dev: 1,
                    ino: g.id as u64,
                    file: None,
                },
            )
            .map_err(|e| corrupt(format!("a segment's mapping: {e:?}")))?;
            // Parts of it `mprotect`ed otherwise.
            for r in &s.regions {
                let (lo, hi) = (r.start.max(a.addr), r.end.min(a.addr + len));
                if lo < hi && Prot(r.prot as u8) != prot {
                    mem.protect(lo, hi - lo, Prot(r.prot as u8))
                        .map_err(|e| corrupt(format!("a segment's protection: {e:?}")))?;
                }
            }
        }
        out.insert(g.id, frames);
    }
    if !shared.is_empty() {
        return Err(corrupt("frames of no shared-memory segment"));
    }
    Ok(out)
}

/// Put an [`img::SysvShmPages`] chunk's pages into their segment.
pub(super) fn fill_shm_pages(
    frames: &BTreeMap<i32, Vec<u64>>,
    p: &img::SysvShmPages,
    mem: &GuestMemory,
) -> Result<(), SnapshotError> {
    let fr = frames
        .get(&p.id)
        .ok_or_else(|| corrupt("pages of no shared-memory segment"))?;
    if !p.offset.is_multiple_of(PAGE_SIZE) {
        return Err(corrupt("unaligned shared-memory pages"));
    }
    for (k, page) in p.data.0.chunks(PAGE_SIZE as usize).enumerate() {
        let n = (p.offset / PAGE_SIZE) as usize + k;
        let f = fr
            .get(n)
            .ok_or_else(|| corrupt("pages past a shared-memory segment"))?;
        mem.fill_frame(*f, page);
    }
    Ok(())
}

/// Put the restored segments (their frames from [`restore_shm_frames`])
/// into the new machine's System V namespace, with their attachments.
pub(super) fn load_shm(
    k: &mut Kernel,
    m: &MachineImage,
    mut frames: BTreeMap<i32, Vec<u64>>,
) -> Result<(), SnapshotError> {
    let Some(sysv) = &m.sysv else { return Ok(()) };
    let ipc = &mut k.shared.get_mut().unwrap().ipc;
    for g in &sysv.shms {
        let fr = frames
            .remove(&g.id)
            .ok_or_else(|| corrupt("a shared-memory segment without its frames"))?;
        let attaches = g
            .attaches
            .iter()
            .map(|a| (a.space as usize, a.addr))
            .collect();
        ipc.restore_shm(g, fr, attaches).map_err(corrupt)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{FRAMES_PER_RUN, PAGE_SIZE, capture_segments, segment_frames};
    use crate::snapshot::image as img;
    use crate::snapshot::rec::{self, Bytes};

    #[test]
    fn shared_ram_segment_runs_are_bounded_and_gap_free() {
        let frames = vec![(
            9,
            (0..=FRAMES_PER_RUN)
                .map(|n| (n as u64 + 1) * PAGE_SIZE)
                .collect(),
        )];
        let mut runs = Vec::new();
        capture_segments(&frames, &mut runs).unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].frames.len(), FRAMES_PER_RUN);
        assert_eq!(runs[1].frames.len(), 1);
        assert_eq!(runs[1].addr, FRAMES_PER_RUN as u64 * PAGE_SIZE);
        assert_eq!(segment_frames(&runs).unwrap()[&9], frames[0].1);
        runs[1].addr += PAGE_SIZE;
        assert!(segment_frames(&runs).is_err());
        runs[1].addr = 0;
        assert!(segment_frames(&runs).is_err());
    }

    #[cfg(any(nixvm_linux, target_os = "macos"))]
    #[test]
    fn shared_ram_segments_keep_detached_frames_and_share_each_attachment() {
        use super::{GuestMemory, Prot, restore_shm_frames};
        const RAM: u64 = 8 << 20;
        let donor = GuestMemory::new_growable_shared(0, RAM, RAM, RAM);
        let frames = vec![
            (7, donor.alloc_frames(2).unwrap()),
            (12, donor.alloc_frames(1).unwrap()),
        ];
        let first = frames[0].1[0];
        let detached = frames[1].1[0];
        donor.fill_frame(first, b"hello");
        donor.fill_frame(detached, b"kept");
        let mut runs = Vec::new();
        capture_segments(&frames, &mut runs).unwrap();
        let fd = donor.shared_fd().unwrap().try_clone_to_owned().unwrap();
        let offsets = [first, frames[0].1[1], detached];
        let mut spaces = [GuestMemory::from_shared(0, RAM, RAM, RAM, fd, &offsets).unwrap()];
        let a = 0x1_0000;
        let b = 0x1_4000;
        let attach = |addr| img::SysvAttachImage {
            space: 0,
            addr,
            maywrite: true,
        };
        let image = img::MachineImage {
            spaces: vec![Some(img::SpaceImage {
                regions: vec![img::RegionImage {
                    start: a,
                    end: b + 2 * PAGE_SIZE,
                    prot: u32::from(Prot::rw().0),
                    file_backed: false,
                }],
                ..img::SpaceImage::default()
            })],
            sysv: Some(img::SysvImage {
                shms: vec![
                    img::SysvShmImage {
                        id: 7,
                        size: PAGE_SIZE + 1,
                        pages: 2,
                        attaches: vec![attach(a), attach(b)],
                        ..img::SysvShmImage::default()
                    },
                    img::SysvShmImage {
                        id: 12,
                        size: PAGE_SIZE,
                        pages: 1,
                        ..img::SysvShmImage::default()
                    },
                ],
                ..img::SysvImage::default()
            }),
            ..img::MachineImage::default()
        };
        assert!(restore_shm_frames(&image, &mut spaces, Some(&runs[1..])).is_err());
        assert!(
            restore_shm_frames(&img::MachineImage::default(), &mut spaces, Some(&runs)).is_err()
        );

        let restored = restore_shm_frames(&image, &mut spaces, Some(&runs)).unwrap();
        assert_eq!(restored[&7], frames[0].1);
        assert_eq!(restored[&12], frames[1].1);
        let mem = &mut spaces[0];
        assert_eq!(mem.frame_refcount(first), 3);
        assert_eq!(mem.frame_refcount(detached), 1);
        assert_eq!(&mem.frame_page(detached)[..4], b"kept");
        assert_eq!(mem.read_vec(a, 5).unwrap(), b"hello");
        mem.publish_shared();
        mem.write(b, b"alias").unwrap();
        assert_eq!(mem.read_vec(a, 5).unwrap(), b"alias");
        assert_eq!(&donor.frame_page(first)[..5], b"alias");
        for addr in [a, b] {
            mem.unmap(addr, 2 * PAGE_SIZE).unwrap();
        }
        assert_eq!(mem.frame_refcount(first), 1);
        for pages in restored.values() {
            mem.release_frames(pages);
        }
        assert_eq!(mem.frame_refcount(first), 0);
        assert_eq!(mem.frame_refcount(detached), 0);
    }

    /// Every key this area added to the machine state reads back as written,
    /// beside the other areas' (a key two areas both took would not).
    #[test]
    fn the_machine_state_keeps_every_ipc_field() {
        let m = img::MachineImage {
            eventfds: vec![img::EventFdImage {
                count: 3,
                inotify: true,
                ..Default::default()
            }],
            timerfds: vec![img::TimerFdImage {
                clock: 1,
                left_ns: Some(5),
                ..Default::default()
            }],
            signalfds: vec![img::SignalFdImage {
                mask: 1 << 9,
                ..Default::default()
            }],
            pidfds: vec![img::PidfdImage {
                pid: 7,
                ..Default::default()
            }],
            epolls: vec![img::EpollImage::default()],
            fifo_opens: vec![img::FifoOpenImage::default()],
            ptys: Some(img::PtysImage::default()),
            sysv: Some(img::SysvImage {
                next: 4,
                ..Default::default()
            }),
            mqueues: vec![img::MqueueImage {
                slot: 2,
                ..Default::default()
            }],
            stdin_unread: Bytes(b"typed".to_vec()),
            ..Default::default()
        };
        assert_eq!(
            rec::from_slice::<img::MachineImage>(&rec::to_vec(&m)).unwrap(),
            m
        );
    }
}
