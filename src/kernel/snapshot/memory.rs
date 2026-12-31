//! Snapshot area **memory** (docs/snapshot.md, § 6 "Memory"): what address
//! spaces map besides private anonymous memory, and how their pages are
//! written.
//!
//! * **Objects**: every [`FileObj`] a mapping maps — shared anonymous memory
//!   (`MAP_SHARED|MAP_ANONYMOUS`, its pages all there is), a shared-memory
//!   file (a memfd, a `/dev/shm` file: its pages are its contents), or a
//!   regular file's page cache (by its path; its pages too if a mapping may
//!   have stored into them, as they're newer than the file's until written
//!   back). Saved once however many mappings and processes share them, and
//!   restored as one object they all map again, so they go on sharing.
//! * **Mappings** per address space (start, length, object and page, shared
//!   or private, `VM_MAYWRITE`, `/proc/<pid>/maps` name), the write-back list
//!   of writable shared file mappings, `MADV_DONTFORK`/`WIPEONFORK` pages and
//!   `mlock` state.
//! * **Shared-memory filesystems**: the one memfds live in, and `/dev/shm`
//!   of each devtmpfs: their nodes, each file's contents an object.
//! * **Pages**: a private page is saved once whatever shares it. A plan pass
//!   ([`plan_pages`]) walks the address spaces' private pages: zero pages
//!   are left out (they read as zero restored), a frame seen before (a
//!   fork's copy-on-write sharing) and a page whose contents an earlier one
//!   has (by a hash, then compared) become references ([`img::PageRefs`]),
//!   restored sharing that page's frame copy-on-write. So a restored machine
//!   takes no more memory than the one snapshotted, and usually less. The
//!   plan also says how much memory the restore needs, which a restore into
//!   less refuses up front.
//!
//! All of it is in critical chunks ([`kind::MEMORY`], [`kind::OBJ_PAGES`],
//! [`kind::PAGE_REFS`]) written only when there is any, so an older nixvm
//! refuses a snapshot holding it.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::sync::{Arc, Mutex};

use super::super::{Kernel, Shared};
use super::{PAGES_PER_CHUNK, corrupt, unsupported};
use crate::fs::{MountFs, MountTable, PageStore, TmpFs};
use crate::snapshot::image as img;
use crate::snapshot::rec::Bytes;
use crate::snapshot::{SnapshotError, SnapshotWriter, kind};
use crate::vcpu::filemap::{FileMap, FileObj};
use crate::vcpu::mem::{PAGE_SIZE, SnapshotRun};
use crate::vcpu::{GuestMemory, Prot};

/// Page references a [`img::PageRefs`] chunk holds at most.
const REFS_PER_CHUNK: usize = 8192;

/// A mount as a snapshot walks them: point, kind, filesystem.
type FsEntry = (String, String, Arc<Mutex<Box<dyn MountFs>>>);

/// A shared-memory filesystem found while the filesystems are walked.
pub(super) struct ShmFs {
    image: img::ShmFsImage,
    /// Its files' contents: inode, page-store id.
    paged: Vec<(u64, u64)>,
}

/// The memory area's state, taken with the machine stopped.
#[derive(Default)]
pub(super) struct MemCapture {
    image: img::MemoryImage,
    /// The objects, as `image.objs` lists them.
    objs: Vec<Arc<FileObj>>,
}

impl MemCapture {
    /// A KMS dumb buffer can outlive its mappings. Keep it in the same
    /// object table as any VMAs and transfer its pages exactly once.
    pub(super) fn graphics_object(&mut self, obj: &Arc<FileObj>) -> Result<u32, SnapshotError> {
        if !obj.is_shmem() || obj.device_pa().is_some() {
            return Err(unsupported("a display buffer outside guest RAM"));
        }
        if let Some(i) = self.objs.iter().position(|o| Arc::ptr_eq(obj, o)) {
            return Ok(i as u32);
        }
        let i =
            u32::try_from(self.objs.len()).map_err(|_| unsupported("too many memory objects"))?;
        self.image.objs.push(img::MemObjImage {
            kind: "anon".into(),
            size: obj.size(),
            ..img::MemObjImage::default()
        });
        self.objs.push(Arc::clone(obj));
        Ok(i)
    }

    /// Whether there's anything to write.
    fn is_empty(&self) -> bool {
        self.image.objs.is_empty()
            && self.image.shm_fs.is_empty()
            && self.image.spaces.iter().all(|s| {
                s.vmas.is_empty()
                    && s.shared_maps.is_empty()
                    && s.fork_policy.is_empty()
                    && s.fork_ranges.is_empty()
                    && s.locked.is_empty()
                    && !s.lock_future
                    && s.membarrier == 0
                    && s.sealed.is_empty()
            })
    }

    /// The pages its objects hold: guest memory a restore needs for them.
    pub(super) fn resident_pages(&self) -> u64 {
        self.objs
            .iter()
            .zip(&self.image.objs)
            .filter(|(_, i)| i.kind != "file" || i.dirty)
            .map(|(o, _)| o.held_count())
            .sum()
    }
}

/// Which pages of the address spaces a snapshot writes, and which it
/// writes as references to others ([`plan_pages`]).
#[derive(Default)]
pub(super) struct PagePlan {
    /// Pages written: address space, address, frame — in order.
    pub(super) unique: Vec<(u32, u64, u64)>,
    /// Runs of pages whose contents are another's: space, address, source
    /// space, source address, pages.
    refs: Vec<img::PageRefImage>,
}

impl PagePlan {
    /// The pages it writes.
    pub(super) fn pages(&self) -> u64 {
        self.unique.len() as u64
    }
}

fn hash_page(page: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    page.hash(&mut h);
    h.finish()
}

/// Plan the private pages of `spaces` (snapshot index, memory, runs), each
/// address space's in address order (see the module docs).
pub(super) fn plan_pages(spaces: &[(u32, &GuestMemory, &[SnapshotRun])], shared: bool) -> PagePlan {
    let mut plan = PagePlan::default();
    // Frame → the page first seen with it (`None`: it's all zeros).
    let mut by_frame: HashMap<u64, Option<(u32, u64)>> = HashMap::new();
    // Contents' hash → the pages written with it: space, address, frame.
    let mut by_hash: HashMap<u64, Vec<(u32, u64, u64)>> = HashMap::new();
    let push_ref = |plan: &mut PagePlan, space: u32, va: u64, src: (u32, u64)| {
        if let Some(last) = plan.refs.last_mut()
            && last.space == space
            && last.src_space == src.0
            && last.addr + last.pages * PAGE_SIZE == va
            && last.src_addr + last.pages * PAGE_SIZE == src.1
        {
            last.pages += 1;
            return;
        }
        plan.refs.push(img::PageRefImage {
            space,
            addr: va,
            src_space: src.0,
            src_addr: src.1,
            pages: 1,
        });
    };
    for &(space, mem, runs) in spaces {
        for r in runs {
            // (Only a page with a frame has contents of its own: a run may
            // be a reservation of a terabyte.)
            for here in mem.resident_pages(r.start, r.end) {
                let Some(frame) = mem.snapshot_private_frame(here) else {
                    continue;
                };
                // The receiver installs its own clock page below the
                // 32-bit vDSO. This pinned frame belongs to the monitor.
                if shared && frame == crate::vcpu::ctrl::vvar_frame() {
                    continue;
                }
                if let Some(seen) = by_frame.get(&frame) {
                    if let Some(src) = *seen {
                        push_ref(&mut plan, space, here, src);
                    }
                    continue;
                }
                if shared {
                    // The existing frame already holds the right bytes.
                    // Never read, hash or merge distinct resident frames.
                    by_frame.insert(frame, Some((space, here)));
                    plan.unique.push((space, here, frame));
                    continue;
                }
                let page = mem.frame_page(frame);
                if page.iter().all(|&b| b == 0) {
                    by_frame.insert(frame, None);
                    continue;
                }
                let same = by_hash.entry(hash_page(&page[..])).or_default();
                if let Some(&(s, a, _)) = same
                    .iter()
                    .find(|&&(_, _, f)| mem.frame_page(f)[..] == page[..])
                {
                    by_frame.insert(frame, Some((s, a)));
                    push_ref(&mut plan, space, here, (s, a));
                    continue;
                }
                same.push((space, here, frame));
                by_frame.insert(frame, Some((space, here)));
                plan.unique.push((space, here, frame));
            }
        }
    }
    plan
}

/// Write the pages `plan` has of address space `space` (`mem`).
pub(super) fn write_planned_pages<W: Write>(
    out: &mut SnapshotWriter<W>,
    plan: &PagePlan,
    space: u32,
    mem: &GuestMemory,
) -> Result<(), SnapshotError> {
    let mut pending: Option<img::PageRun> = None;
    let cap = PAGES_PER_CHUNK * PAGE_SIZE as usize;
    for &(s, va, frame) in plan.unique.iter().filter(|u| u.0 == space) {
        let contiguous = pending
            .as_ref()
            .is_some_and(|p| p.addr + p.data.0.len() as u64 == va && p.data.0.len() < cap);
        if !contiguous {
            if let Some(run) = pending.take() {
                out.record(kind::PAGES, true, &run)?;
            }
            pending = Some(img::PageRun {
                space: s,
                addr: va,
                data: Bytes(Vec::with_capacity(cap)),
            });
        }
        let p = pending.as_mut().expect("just made");
        p.data.0.extend_from_slice(&mem.frame_page(frame)[..]);
    }
    if let Some(run) = pending {
        out.record(kind::PAGES, true, &run)?;
    }
    Ok(())
}

/// Write the page references of `plan` (after every page).
pub(super) fn write_page_refs<W: Write>(
    out: &mut SnapshotWriter<W>,
    plan: &PagePlan,
) -> Result<(), SnapshotError> {
    for refs in plan.refs.chunks(REFS_PER_CHUNK) {
        out.record(
            kind::PAGE_REFS,
            true,
            &img::PageRefs {
                refs: refs.to_vec(),
            },
        )?;
    }
    Ok(())
}

/// Limit contiguous runs of physical frame addresses in a local handoff.
pub(super) const FRAMES_PER_RUN: usize = 8192;

/// A shared pool keeps every resident page, including clean file-cache
/// pages and zero-filled pages. Sparse holes still have no frame.
pub(super) fn capture_objects(
    cap: &MemCapture,
    runs: &mut Vec<img::FrameRun>,
) -> Result<(), SnapshotError> {
    let mut seen = HashSet::with_capacity(cap.objs.len());
    for (n, (obj, image)) in cap.objs.iter().zip(&cap.image.objs).enumerate() {
        if !seen.insert(Arc::as_ptr(obj)) {
            return Err(unsupported("duplicate owner of shared object frames"));
        }
        if obj.size() != image.size
            || (image.kind == "file" && obj.take_dirty(false) != image.dirty)
        {
            return Err(unsupported("a memory object changed during handoff"));
        }
        let target = u32::try_from(n).map_err(|_| unsupported("too many memory objects"))?;
        obj.snapshot_frames(|index, frame| {
            if let Some(run) = runs.last_mut()
                && run.kind == 1
                && run.target == target
                && run.frames.len() < FRAMES_PER_RUN
                && run.addr / PAGE_SIZE + run.frames.len() as u64 == index
            {
                run.frames.push(frame);
            } else {
                runs.push(img::FrameRun {
                    kind: 1,
                    target,
                    addr: index * PAGE_SIZE,
                    frames: vec![frame],
                });
            }
        })
        .map_err(unsupported)?;
    }
    Ok(())
}

/// Install the object owners before mapping any of their pages. The pool
/// has already checked and reserved every physical frame in the transfer.
pub(super) fn restore_objects(
    objs: &[Arc<FileObj>],
    runs: &[img::FrameRun],
) -> Result<(), SnapshotError> {
    for run in runs.iter().filter(|r| r.kind == 1) {
        let obj = objs
            .get(run.target as usize)
            .ok_or_else(|| corrupt("frames of no memory object"))?;
        if !run.addr.is_multiple_of(PAGE_SIZE) || !(1..=FRAMES_PER_RUN).contains(&run.frames.len())
        {
            return Err(corrupt("invalid memory object frame run"));
        }
        obj.adopt_frames(run.addr / PAGE_SIZE, &run.frames)
            .map_err(corrupt)?;
    }
    Ok(())
}

/// A shared-memory tmpfs's image, or what keeps it from being taken.
fn shm_fs_image(which: &str, point: &str, t: &TmpFs) -> Result<ShmFs, SnapshotError> {
    let (nodes, next_inode) = t
        .snapshot_nodes()
        .map_err(|e| unsupported(format!("{e} (in shared memory)")))?;
    let paged = t.paged_files();
    // A file of it whose contents aren't in the page store (made before it
    // had one) would be lost.
    for n in nodes.iter().filter(|n| n.kind == "file") {
        if n.size != 0 && !paged.iter().any(|&(ino, _)| ino == n.ino) {
            return Err(unsupported("a shared-memory file outside guest memory"));
        }
    }
    Ok(ShmFs {
        image: img::ShmFsImage {
            which: which.into(),
            point: point.into(),
            nodes,
            next_inode,
        },
        paged,
    })
}

impl Kernel {
    /// The shared-memory filesystems that hold anything: the one memfds live
    /// in, and `/dev/shm` of the devtmpfs mounts (`mounts`).
    pub(super) fn capture_shm_fs(
        vfs: &MountTable,
        mounts: &[FsEntry],
    ) -> Result<Vec<ShmFs>, SnapshotError> {
        let mut out = Vec::new();
        if let Some(g) = vfs.global_fs() {
            let g = g.lock().unwrap();
            if let Some(t) = g.shm_tmpfs()
                && !t.is_pristine()
            {
                out.push(shm_fs_image("global", "", t)?);
            }
        }
        for (point, kind, fs) in mounts {
            if !super::fs::is_devtmpfs(kind) {
                continue;
            }
            let g = fs.lock().unwrap();
            if let Some(t) = g.shm_tmpfs()
                && !t.is_pristine()
            {
                out.push(shm_fs_image("devshm", point, t)?);
            }
        }
        Ok(out)
    }

    /// The memory area's state (the machine stopped, `sh` locked):
    /// `mm_map` gives the snapshot's index of each address-space slot.
    pub(super) fn capture_memory(
        &self,
        sh: &Shared,
        mm_map: &BTreeMap<usize, u32>,
        shm_fs: Vec<ShmFs>,
    ) -> Result<MemCapture, SnapshotError> {
        let mut cap = MemCapture::default();
        cap.image.compat = img::MEMORY_COMPAT;
        // The shared-memory files first: a mapping of one maps its object.
        for (fs, s) in shm_fs.into_iter().enumerate() {
            for &(ino, id) in &s.paged {
                let obj = self
                    .shm
                    .obj(id)
                    .ok_or_else(|| unsupported("a shared-memory file without its pages"))?;
                cap.image.objs.push(img::MemObjImage {
                    kind: "shm".into(),
                    size: obj.size(),
                    fs: fs as u32,
                    ino,
                    ..img::MemObjImage::default()
                });
                cap.objs.push(obj);
            }
            cap.image.shm_fs.push(s.image);
        }
        for (&slot, &idx) in mm_map {
            let mem = sh.spaces[slot].lock().unwrap();
            let mut sm = img::SpaceMemImage {
                space: idx,
                ..img::SpaceMemImage::default()
            };
            for (start, end, map) in mem.file_maps() {
                // A System V segment's attachment is area ipc's.
                if map.obj.is_none() && sh.ipc.is_shm_attach(slot, start) {
                    continue;
                }
                let obj = map
                    .obj
                    .as_ref()
                    .ok_or_else(|| unsupported("a mapping with no file"))?;
                let n = if let Some(n) = cap.objs.iter().position(|o| Arc::ptr_eq(o, obj)) {
                    n
                } else {
                    let image = if obj.device_pa().is_some() {
                        return Err(unsupported("a mapping of a device's memory"));
                    } else if obj.is_shmem() {
                        img::MemObjImage {
                            kind: "anon".into(),
                            size: obj.size(),
                            ..img::MemObjImage::default()
                        }
                    } else {
                        // (Where it is now, if the mapping knows.)
                        let path = match &map.file {
                            Some(file) => file.to_string(),
                            None => obj.origin(),
                        };
                        if path.is_empty() {
                            return Err(unsupported("a mapping of a file with no name"));
                        }
                        img::MemObjImage {
                            kind: "file".into(),
                            path,
                            size: obj.size(),
                            dirty: obj.take_dirty(false),
                            ..img::MemObjImage::default()
                        }
                    };
                    cap.image.objs.push(image);
                    cap.objs.push(Arc::clone(obj));
                    cap.objs.len() - 1
                };
                if let Some((file, _)) = map.written_back() {
                    sm.shared_maps.push(img::SharedMapImage {
                        base: start,
                        len: end - start,
                        path: file.to_string(),
                        offset: map.pgoff * PAGE_SIZE,
                    });
                }
                sm.vmas.push(img::VmaImage {
                    start,
                    pages: (end - start) / PAGE_SIZE,
                    obj: n as u32,
                    pgoff: map.pgoff,
                    shared: map.shared,
                    maywrite: map.maywrite,
                    name: map.name.to_string(),
                    dev: map.dev,
                    ino: map.ino,
                });
            }
            let pol = mem.snapshot_policies();
            sm.fork_ranges = pol
                .fork
                .into_iter()
                .map(|(start, end, p)| ((start, end), u32::from(p)))
                .collect();
            sm.locked = pol.locked;
            sm.lock_future = pol.lock_future;
            drop(mem);
            sm.membarrier = sh.membarrier.get(&slot).copied().unwrap_or(0);
            sm.sealed = sh
                .sealed
                .iter()
                .filter(|s| s.0 == slot)
                .map(|&(_, a, e)| (a, e))
                .collect();
            cap.image.spaces.push(sm);
        }
        Ok(cap)
    }

    /// Write the memory area's state. When the receiver has the same RAM,
    /// [`capture_objects`] already supplied the object pages by reference.
    pub(super) fn write_memory<W: Write>(
        out: &mut SnapshotWriter<W>,
        cap: &MemCapture,
        shared: bool,
    ) -> Result<(), SnapshotError> {
        if cap.is_empty() {
            return Ok(());
        }
        out.record(kind::MEMORY, true, &cap.image)?;
        if shared {
            return Ok(());
        }
        let chunk = PAGES_PER_CHUNK * PAGE_SIZE as usize;
        for (n, (obj, i)) in cap.objs.iter().zip(&cap.image.objs).enumerate() {
            // A file's pages only when they may be newer than the file's —
            // and then even a zero page is the file's newer contents.
            let file = i.kind == "file";
            if file && !i.dirty {
                continue;
            }
            let mut pending: Option<img::ObjPages> = None;
            let mut result = Ok(());
            obj.snapshot_pages(|idx, page| {
                if result.is_err() || (!file && page.iter().all(|&b| b == 0)) {
                    return;
                }
                let off = idx * PAGE_SIZE;
                let contiguous = pending.as_ref().is_some_and(|p| {
                    p.offset + p.data.0.len() as u64 == off && p.data.0.len() < chunk
                });
                if !contiguous {
                    if let Some(p) = pending.take() {
                        result = out.record(kind::OBJ_PAGES, true, &p);
                    }
                    pending = Some(img::ObjPages {
                        obj: n as u32,
                        offset: off,
                        data: Bytes(Vec::with_capacity(chunk)),
                    });
                }
                pending
                    .as_mut()
                    .expect("just made")
                    .data
                    .0
                    .extend_from_slice(&page[..]);
            });
            result?;
            if let Some(p) = pending {
                out.record(kind::OBJ_PAGES, true, &p)?;
            }
        }
        Ok(())
    }

    /// The shared-memory filesystem images of `m` for devtmpfs at `point`:
    /// put into `fs` (a fresh devtmpfs) before it's mounted.
    pub(super) fn restore_devshm(
        m: &img::MemoryImage,
        point: &str,
        fs: &mut dyn MountFs,
    ) -> Result<(), SnapshotError> {
        if let Some(s) = m
            .shm_fs
            .iter()
            .find(|s| s.which == "devshm" && s.point == point)
        {
            let t = TmpFs::shmem_from_snapshot(&s.nodes, s.next_inode).map_err(corrupt)?;
            *fs.shm_tmpfs_mut()
                .ok_or_else(|| corrupt("/dev/shm of no devtmpfs"))? = t;
        }
        Ok(())
    }

    /// Mount the filesystem memfds live in as `m` has it (before anything
    /// is opened in it).
    pub(super) fn restore_global_shm(&mut self, m: &img::MemoryImage) -> Result<(), SnapshotError> {
        if let Some(s) = m.shm_fs.iter().find(|s| s.which == "global") {
            let t = TmpFs::shmem_from_snapshot(&s.nodes, s.next_inode).map_err(corrupt)?;
            self.vfs.get_mut().unwrap().mount_global(Box::new(t));
        }
        Ok(())
    }

    /// Make the objects of `m` again, in the frame pool of `base`, their
    /// shared-memory files given their contents' objects. Their pages
    /// follow through [`Self::restore_obj_pages`] or [`restore_objects`].
    pub(super) fn restore_objs(
        &self,
        m: &img::MemoryImage,
        base: &GuestMemory,
        shared: bool,
    ) -> Result<Vec<Arc<FileObj>>, SnapshotError> {
        self.shm.attach_pool(base);
        let mut vfs = self.vfs.lock().unwrap();
        let mounts = vfs.snapshot_tables().filesystems;
        let mut out = Vec::with_capacity(m.objs.len());
        let mut seen = HashSet::new();
        for o in &m.objs {
            let obj = match o.kind.as_str() {
                "anon" => FileObj::new(base.phys_arc(), base.allocator(), o.size, true),
                "shm" => {
                    let s = m
                        .shm_fs
                        .get(o.fs as usize)
                        .ok_or_else(|| corrupt("a shared-memory file of no filesystem"))?;
                    let id = self
                        .shm
                        .create()
                        .ok_or_else(|| corrupt("no guest memory for shared memory"))?;
                    let obj = self.shm.obj(id).expect("just made");
                    obj.set_size(o.size);
                    let fs = if s.which == "global" {
                        vfs.global_fs()
                    } else {
                        mounts
                            .iter()
                            .find(|(p, _)| *p == s.point)
                            .map(|(_, fs)| Arc::clone(fs))
                    }
                    .ok_or_else(|| corrupt("a shared-memory filesystem not mounted"))?;
                    let mut g = fs.lock().unwrap();
                    g.shm_tmpfs_mut()
                        .ok_or_else(|| corrupt("shared memory in no shared-memory filesystem"))?
                        .restore_paged(o.ino, id)
                        .map_err(corrupt)?;
                    obj
                }
                "file" => {
                    let obj = self.file_obj(&mut vfs, base, &o.path).map_err(|_| {
                        SnapshotError::Incompatible(format!(
                            "its mapped file {} isn't there",
                            o.path
                        ))
                    })?;
                    if shared && (obj.is_shmem() || obj.size() != o.size) {
                        return Err(SnapshotError::Incompatible(format!(
                            "mapped file {} changed during handoff",
                            o.path
                        )));
                    }
                    if o.dirty {
                        obj.mark_dirty();
                        obj.note_stores();
                    }
                    obj
                }
                other => {
                    return Err(SnapshotError::Incompatible(format!(
                        "memory of kind `{other}`"
                    )));
                }
            };
            if shared && !seen.insert(Arc::as_ptr(&obj)) {
                return Err(corrupt("duplicate owner of shared object frames"));
            }
            out.push(obj);
        }
        Ok(out)
    }

    /// Put an [`img::ObjPages`] chunk's pages into their object.
    pub(super) fn restore_obj_pages(
        objs: &[Arc<FileObj>],
        p: &img::ObjPages,
    ) -> Result<(), SnapshotError> {
        let obj = objs
            .get(p.obj as usize)
            .ok_or_else(|| corrupt("pages of no object"))?;
        if !p.offset.is_multiple_of(PAGE_SIZE) {
            return Err(corrupt("unaligned object pages"));
        }
        for (k, page) in p.data.0.chunks(PAGE_SIZE as usize).enumerate() {
            obj.fill(p.offset / PAGE_SIZE + k as u64, page, 0)
                .map_err(|_| out_of_memory())?;
        }
        Ok(())
    }

    /// Map address space `n`'s file mappings again (its runs are mapped) and
    /// put its memory policies back.
    pub(super) fn restore_space_mem(
        &self,
        m: &img::MemoryImage,
        objs: &[Arc<FileObj>],
        n: u32,
        mem: &mut GuestMemory,
        regions: &[img::RegionImage],
    ) -> Result<(), SnapshotError> {
        let Some(sm) = m.spaces.iter().find(|s| s.space == n) else {
            return Ok(());
        };
        let prot_at = |va: u64| {
            regions
                .iter()
                .find(|r| r.start <= va && va < r.end)
                .map(|r| Prot(r.prot as u8))
        };
        for v in &sm.vmas {
            let obj = objs
                .get(v.obj as usize)
                .ok_or_else(|| corrupt("a mapping of no object"))?;
            // Where it ends, and where in the file: neither wraps.
            let len = v
                .pages
                .checked_mul(PAGE_SIZE)
                .filter(|len| v.start.checked_add(*len).is_some())
                .filter(|_| {
                    v.pgoff
                        .checked_add(v.pages)
                        .is_some_and(|end| end.checked_mul(PAGE_SIZE).is_some())
                })
                .ok_or_else(|| corrupt("a file mapping that wraps"))?;
            let prot = prot_at(v.start).ok_or_else(|| corrupt("a mapping of no pages"))?;
            let file = if obj.is_shmem() {
                None
            } else {
                // The file it's written back to, or else its object's.
                let back = |s: &&img::SharedMapImage| {
                    v.shared && v.maywrite && s.base <= v.start && v.start - s.base < s.len
                };
                let path = match sm.shared_maps.iter().find(back) {
                    Some(s) => s.path.clone(),
                    None => obj.origin(),
                };
                let mut vfs = self.vfs.lock().unwrap();
                let file = vfs.open_path(&path);
                // The file's pages it maps, as `mmap` fills them.
                let mut read = |off, buf: &mut [u8]| vfs.read_open(&file, off, buf);
                Self::pc_populate(&mut read, obj, v.pgoff, v.pages, 0)
                    .map_err(|_| out_of_memory())?;
                // (Of a file open for writing: a private one may have been
                // too, which isn't told.)
                if v.shared
                    && v.maywrite
                    && super::super::memfd_display(&path).is_none()
                    && let Some(a) = vfs.stat_open(&file)
                {
                    self.count_writer(&file, &a);
                }
                Some(file)
            };
            mem.map_file(
                v.start,
                len,
                prot,
                FileMap {
                    obj: Some(Arc::clone(obj)),
                    pgoff: v.pgoff,
                    shared: v.shared,
                    maywrite: v.maywrite,
                    name: v.name.as_str().into(),
                    dev: v.dev,
                    ino: v.ino,
                    file,
                },
            )
            .map_err(|e| corrupt(format!("a file mapping: {e:?}")))?;
            // Parts of it `mprotect`ed otherwise.
            for r in regions {
                let (lo, hi) = (r.start.max(v.start), r.end.min(v.start + len));
                if lo < hi && Prot(r.prot as u8) != prot {
                    mem.protect(lo, hi - lo, Prot(r.prot as u8))
                        .map_err(|e| corrupt(format!("a mapping's protection: {e:?}")))?;
                }
            }
        }
        for &(va, policy) in &sm.fork_policy {
            mem.set_fork_policy(va, PAGE_SIZE, policy as u8)
                .map_err(|e| corrupt(format!("a fork policy: {e:?}")))?;
        }
        for &((start, end), policy) in &sm.fork_ranges {
            mem.set_fork_policy(start, end.saturating_sub(start), policy as u8)
                .map_err(|e| corrupt(format!("a fork policy: {e:?}")))?;
        }
        for &(start, end) in &sm.locked {
            mem.set_locked(start, end.saturating_sub(start), true);
        }
        if sm.lock_future {
            mem.lock_all(false, true);
        }
        Ok(())
    }

    /// Give the restored address spaces their `membarrier` registrations and
    /// sealed ranges.
    pub(super) fn restore_space_state(sh: &mut Shared, m: &img::MemoryImage) {
        for sm in &m.spaces {
            let mm = sm.space as usize;
            if sm.membarrier != 0 {
                sh.membarrier.insert(mm, sm.membarrier);
            }
            sh.sealed.extend(sm.sealed.iter().map(|&(a, e)| (mm, a, e)));
        }
    }
}

/// Share the pages a [`img::PageRefs`] chunk names, copy-on-write.
pub(super) fn restore_page_refs(
    spaces: &mut [GuestMemory],
    refs: &img::PageRefs,
) -> Result<(), SnapshotError> {
    for r in &refs.refs {
        let ends = |at: u64| r.pages.checked_mul(PAGE_SIZE)?.checked_add(at);
        if ends(r.src_addr).is_none() || ends(r.addr).is_none() {
            return Err(corrupt("a reference to pages that wrap"));
        }
        for k in 0..r.pages {
            let (src, dst) = (r.src_addr + k * PAGE_SIZE, r.addr + k * PAGE_SIZE);
            let frame = spaces
                .get_mut(r.src_space as usize)
                .and_then(|m| m.cow_protect(src))
                .ok_or_else(|| corrupt("a reference to a page not restored"))?;
            spaces
                .get_mut(r.space as usize)
                .ok_or_else(|| corrupt("a reference into no address space"))?
                .restore_share(dst, frame)
                .map_err(|e| match e {
                    crate::vcpu::mem::MemError::NoMemory(_) => out_of_memory(),
                    e => corrupt(format!("a shared page: {e:?}")),
                })?;
        }
    }
    Ok(())
}

/// The restore ran out of guest memory.
pub(super) fn out_of_memory() -> SnapshotError {
    SnapshotError::Incompatible(
        "it doesn't fit in the guest memory it's restored into (restore with more)".into(),
    )
}

#[cfg(all(test, any(nixvm_linux, target_os = "macos")))]
mod tests {
    use super::{
        FileMap, FileObj, GuestMemory, Kernel, MemCapture, PAGE_SIZE, Prot, SnapshotWriter,
        capture_objects, img, kind, restore_objects,
    };
    use crate::snapshot::{Compression, container::Reader, rec};
    use std::sync::Arc;

    fn write(cap: &MemCapture, shared: bool) -> Vec<u32> {
        let mut writer = SnapshotWriter::new(Vec::new(), Compression::None).unwrap();
        Kernel::write_memory(&mut writer, cap, shared).unwrap();
        let bytes = writer.finish().unwrap();
        let mut reader = Reader::new(bytes.as_slice()).unwrap();
        let mut kinds = Vec::new();
        while let Some(c) = reader.next_chunk().unwrap() {
            kinds.push(c.kind);
        }
        kinds
    }

    #[test]
    fn shared_ram_keeps_sparse_objects_clean_cache_and_dirty_zero_pages() {
        const RAM: u64 = 8 << 20;
        let donor = GuestMemory::new_growable_shared(0, RAM, RAM, RAM);
        let size = 4 * PAGE_SIZE + 7;
        let new = |anon| FileObj::new(donor.phys_arc(), donor.allocator(), size, anon);
        let mut cap = MemCapture::default();
        let anon = new(true);
        anon.fill(0, b"start", 0).unwrap();
        anon.fill(1, &[], 0).unwrap();
        anon.fill(4, b"end", 0).unwrap();
        let clean = new(false);
        clean.fill(0, b"cache", 0).unwrap();
        let dirty = new(false);
        dirty.fill(1, &[], 0).unwrap();
        dirty.mark_dirty();
        cap.objs = vec![anon, clean, dirty];
        cap.image.objs = cap
            .objs
            .iter()
            .map(|obj| img::MemObjImage {
                size,
                kind: if obj.is_shmem() { "anon" } else { "file" }.into(),
                dirty: obj.take_dirty(false),
                ..img::MemObjImage::default()
            })
            .collect();

        let mut runs = Vec::new();
        capture_objects(&cap, &mut runs).unwrap();
        let layout: Vec<_> = runs
            .iter()
            .map(|r| (r.kind, r.target, r.addr, r.frames.len()))
            .collect();
        assert_eq!(
            layout,
            [
                (1, 0, 0, 2),
                (1, 0, 4 * PAGE_SIZE, 1),
                (1, 1, 0, 1),
                (1, 2, PAGE_SIZE, 1)
            ]
        );
        assert_eq!(write(&cap, true), [kind::MEMORY, kind::END]);
        assert_eq!(
            write(&cap, false),
            [
                kind::MEMORY,
                kind::OBJ_PAGES,
                kind::OBJ_PAGES,
                kind::OBJ_PAGES,
                kind::END
            ]
        );

        let runs: Vec<img::FrameRun> = rec::from_slice(&rec::to_vec(&runs)).unwrap();
        let frames = runs
            .iter()
            .flat_map(|r| r.frames.iter().copied())
            .collect::<Vec<_>>();
        let fd = donor.shared_fd().unwrap().try_clone_to_owned().unwrap();
        let mut mem = GuestMemory::from_shared(0, RAM, RAM, RAM, fd, &frames).unwrap();
        let new = |anon| FileObj::new(mem.phys_arc(), mem.allocator(), size, anon);
        let objs = [new(true), new(false), new(false)];
        restore_objects(&objs, &runs).unwrap();
        assert_eq!(objs[0].held(2), None);
        assert_eq!(objs[0].held(4), Some(frames[2]));
        assert_eq!(objs[1].held(0), Some(frames[3]));
        assert_eq!(objs[2].held(1), Some(frames[4]));
        assert!(frames.iter().all(|&f| mem.frame_refcount(f) == 1));

        let addr = 0x1_0000;
        mem.map_file(
            addr,
            PAGE_SIZE,
            Prot::rw(),
            FileMap {
                obj: Some(Arc::clone(&objs[0])),
                pgoff: 0,
                shared: true,
                maywrite: true,
                dev: 0,
                ino: 0,
                file: None,
                name: "".into(),
            },
        )
        .unwrap();
        assert_eq!(mem.frame_refcount(frames[0]), 2);
        assert_eq!(mem.read_vec(addr, 5).unwrap(), b"start");
        mem.publish_shared();
        mem.write(addr, b"alias").unwrap();
        assert_eq!(&donor.frame_page(frames[0])[..5], b"alias");
        let mut got = [0; 5];
        assert_eq!(objs[0].read(0, &mut got), 5);
        assert_eq!(&got, b"alias");
        mem.unmap(addr, PAGE_SIZE).unwrap();
        drop(objs);
        assert!(frames.iter().all(|&f| mem.frame_refcount(f) == 0));
    }

    #[test]
    fn shared_ram_rejects_unknown_misaligned_or_overlapping_object_frames() {
        let mem = GuestMemory::new(PAGE_SIZE, 8 << 20);
        let objs = [FileObj::new(
            mem.phys_arc(),
            mem.allocator(),
            PAGE_SIZE,
            true,
        )];
        let mut run = img::FrameRun {
            kind: 1,
            target: 0,
            addr: 0,
            frames: mem.alloc_frames(1).unwrap(),
        };
        for (target, addr) in [(1, 0), (0, 1), (0, PAGE_SIZE)] {
            run.target = target;
            run.addr = addr;
            assert!(restore_objects(&objs, std::slice::from_ref(&run)).is_err());
        }
        run.addr = 0;
        restore_objects(&objs, std::slice::from_ref(&run)).unwrap();
        assert!(restore_objects(&objs, &[run]).is_err());
        assert_eq!(objs[0].held_count(), 1);
    }
}
