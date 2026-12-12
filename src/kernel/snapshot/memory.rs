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

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::sync::{Arc, Mutex};

use super::super::{Kernel, Shared, SharedMap, SharedMaps, futex};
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
    /// Whether there's anything to write.
    fn is_empty(&self) -> bool {
        self.image.objs.is_empty()
            && self.image.shm_fs.is_empty()
            && self.image.spaces.iter().all(|s| {
                s.vmas.is_empty()
                    && s.shared_maps.is_empty()
                    && s.fork_policy.is_empty()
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
    unique: Vec<(u32, u64, u64)>,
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
pub(super) fn plan_pages(spaces: &[(u32, &GuestMemory, &[SnapshotRun])]) -> PagePlan {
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
            let mut va = r.start;
            while va < r.end {
                let here = va;
                va += PAGE_SIZE;
                let Some(frame) = mem.snapshot_private_frame(here) else {
                    continue;
                };
                if let Some(seen) = by_frame.get(&frame) {
                    if let Some(src) = *seen {
                        push_ref(&mut plan, space, here, src);
                    }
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
            if kind != "devtmpfs" {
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
                        let path = obj.origin();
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
            sm.fork_policy = pol
                .fork
                .into_iter()
                .map(|(va, p)| (va, u32::from(p)))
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
            // The write-back list is the address space's (its tasks share
            // it).
            if let Some(p) = sh.procs.iter().flatten().find(|p| p.info.mm == slot) {
                sm.shared_maps = p
                    .info
                    .shared_maps
                    .lock()
                    .iter()
                    .map(|m| img::SharedMapImage {
                        base: m.base,
                        len: m.len,
                        path: m.path.clone(),
                        offset: m.offset,
                    })
                    .collect();
            }
            cap.image.spaces.push(sm);
        }
        // A wait on a futex in shared memory is issued again restored (the
        // task's registers re-issue it), keyed by the frame then: only a
        // waiter moved to another word (`FUTEX_CMP_REQUEUE`) can't be.
        for p in sh.procs.iter().flatten() {
            if let Some(futex::FutexKey::Shared(pa)) = p.info.futex_wait {
                let uaddr = p.vcpu.as_ref().map_or(0, |v| v.reg(7));
                let here = sh.spaces[p.info.mm].lock().unwrap().shared_phys(uaddr);
                if here != Some(pa) {
                    return Err(unsupported(format!(
                        "a futex wait requeued in shared memory (task {})",
                        p.info.pid
                    )));
                }
            }
        }
        Ok(cap)
    }

    /// Write the memory area's state, then its objects' pages.
    pub(super) fn write_memory<W: Write>(
        out: &mut SnapshotWriter<W>,
        cap: &MemCapture,
    ) -> Result<(), SnapshotError> {
        if cap.is_empty() {
            return Ok(());
        }
        out.record(kind::MEMORY, true, &cap.image)?;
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
    /// follow ([`Self::restore_obj_pages`]).
    pub(super) fn restore_objs(
        &self,
        m: &img::MemoryImage,
        base: &GuestMemory,
    ) -> Result<Vec<Arc<FileObj>>, SnapshotError> {
        self.shm.attach_pool(base);
        let mut vfs = self.vfs.lock().unwrap();
        let mounts = vfs.snapshot_mounts().map_err(corrupt)?;
        let mut out = Vec::with_capacity(m.objs.len());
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
                    if o.dirty {
                        obj.mark_dirty();
                    }
                    obj
                }
                other => {
                    return Err(SnapshotError::Incompatible(format!(
                        "memory of kind `{other}`"
                    )));
                }
            };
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
            let len = v.pages * PAGE_SIZE;
            let prot = prot_at(v.start).ok_or_else(|| corrupt("a mapping of no pages"))?;
            if !obj.is_shmem() {
                // The file's pages it maps, as `mmap` fills them.
                let mut vfs = self.vfs.lock().unwrap();
                Self::pc_populate(&mut vfs, obj, &obj.origin(), v.pgoff, v.pages, 0)
                    .map_err(|_| out_of_memory())?;
            }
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
        for &(start, end) in &sm.locked {
            mem.set_locked(start, end.saturating_sub(start), true);
        }
        if sm.lock_future {
            mem.lock_all(false, true);
        }
        Ok(())
    }

    /// Give the restored address spaces their write-back lists, `membarrier`
    /// registrations and sealed ranges.
    pub(super) fn restore_space_state(sh: &mut Shared, m: &img::MemoryImage) {
        for sm in &m.spaces {
            let mm = sm.space as usize;
            if sm.membarrier != 0 {
                sh.membarrier.insert(mm, sm.membarrier);
            }
            sh.sealed.extend(sm.sealed.iter().map(|&(a, e)| (mm, a, e)));
        }
        for sm in m.spaces.iter().filter(|s| !s.shared_maps.is_empty()) {
            let maps = SharedMaps::default();
            maps.lock().extend(sm.shared_maps.iter().map(|s| SharedMap {
                base: s.base,
                len: s.len,
                path: s.path.clone(),
                offset: s.offset,
            }));
            for p in sh.procs.iter_mut().flatten() {
                if p.info.mm == sm.space as usize {
                    p.info.shared_maps = maps.clone();
                }
            }
        }
    }
}

/// Share the pages a [`img::PageRefs`] chunk names, copy-on-write.
pub(super) fn restore_page_refs(
    spaces: &mut [GuestMemory],
    refs: &img::PageRefs,
) -> Result<(), SnapshotError> {
    for r in &refs.refs {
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
