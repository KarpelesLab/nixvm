//! Snapshot area **futex** (docs/snapshot.md, § 6): what a task blocked in
//! a futex call is parked on, beyond the restart record's `futex` (a
//! `FUTEX_WAIT` on a word of its own address space).
//!
//! * a `FUTEX_WAIT` parked on a word of **shared memory** (`MAP_SHARED`, a
//!   System V segment), where its call put it or a `FUTEX_CMP_REQUEUE` moved
//!   it — or requeued onto a word private to another process;
//! * a **`futex_waitv`** wait: every word it's parked on, and the one a
//!   wake picked;
//! * a **PI lock** wait (`FUTEX_LOCK_PI`, `FUTEX_LOCK_PI2`): the lock word.
//!   The lock's owner and its waiters bit are the word itself, in the
//!   guest's memory; the kernel keeps nothing more of a PI lock than who
//!   waits for it.
//!
//! The kernel keys a word on a shared page by its frame, which a snapshot
//! never holds: such a word is saved as one place the page is mapped (an
//! address space and an address there), and keyed again by the frame the
//! restored machine has there. Every waiter is put back on its words before
//! any task runs, so a wake issued by a task that happens to run first
//! finds it, as it would have (the call, issued again, finds itself parked,
//! or already woken).
//!
//! The state rides in the task-state chunk
//! ([`img::TaskExtraImage::futex`]). A plain wait on a shared word is what
//! an older nixvm restores by issuing the call again; anything else here
//! makes the chunk's `compat` 2, which an older nixvm refuses.

use std::collections::BTreeMap;

use super::super::futex::FutexKey;
use super::super::{ProcInfo, RunState, Shared};
use super::{SnapshotError, corrupt, img, unsupported};
use crate::vcpu::GuestMemory;
use crate::vcpu::mem::PAGE_SIZE;

/// The most words a `futex_waitv` takes (`FUTEX_WAITV_MAX`).
const WAITV_MAX: usize = 128;

/// The snapshot's index of each address-space slot in use, as
/// `Kernel::snapshot_now` numbers them.
pub(super) fn space_indexes(sh: &Shared) -> BTreeMap<usize, u32> {
    let mut map = BTreeMap::new();
    for p in sh.procs.iter().flatten() {
        let n = map.len() as u32;
        map.entry(p.info.mm).or_insert(n);
    }
    map
}

/// Whether the page of `mem` at `va` is the shared page at `page` (a
/// physical address), without giving a hole a frame.
fn maps_shared(mem: &GuestMemory, va: u64, page: u64) -> bool {
    match mem.file_map_at(va) {
        // A mapping of an object: only a page the object already holds can
        // be it (asking for another would make one).
        Some((map, idx)) if map.obj.is_some() => {
            map.shared
                && map.obj.as_ref().and_then(|o| o.held(idx)) == Some(page)
                && mem.shared_phys(va & !(PAGE_SIZE - 1)) == Some(page)
        }
        // A System V segment's attachment (its frames are mapped), or
        // nothing shared at all.
        _ => mem.shared_phys(va & !(PAGE_SIZE - 1)) == Some(page),
    }
}

/// One place the shared page behind physical address `pa` is mapped — an
/// address-space slot of `spaces` and the address of `pa` there — trying
/// `hint` first.
fn mapping_of(
    sh: &Shared,
    spaces: &BTreeMap<usize, u32>,
    pa: u64,
    hint: Option<(usize, u64)>,
) -> Option<(usize, u64)> {
    let (page, off) = (pa & !(PAGE_SIZE - 1), pa & (PAGE_SIZE - 1));
    if let Some((slot, va)) = hint
        && va & (PAGE_SIZE - 1) == off
        && maps_shared(&sh.spaces[slot].lock().unwrap(), va, page)
    {
        return Some((slot, va));
    }
    for &slot in spaces.keys() {
        let mem = sh.spaces[slot].lock().unwrap();
        for (start, end, map) in mem.file_maps() {
            // Only a page the object holds, or (a System V segment's
            // attachment) one with a frame here, can be it: the mapping may
            // be of a terabyte.
            let candidates: Vec<u64> = match &map.obj {
                Some(obj) => obj
                    .pages_in(map.pgoff, map.pgoff + (end - start) / PAGE_SIZE)
                    .into_iter()
                    .filter(|&(_, frame)| frame == page)
                    .map(|(idx, _)| start + (idx - map.pgoff) * PAGE_SIZE)
                    .collect(),
                None => mem.resident_pages(start, end),
            };
            for va in candidates {
                if maps_shared(&mem, va, page) {
                    return Some((slot, va + off));
                }
            }
        }
    }
    None
}

/// A futex word's image: `hint` is where the waiter's own call names it,
/// if it's that word.
fn word(
    sh: &Shared,
    spaces: &BTreeMap<usize, u32>,
    key: FutexKey,
    hint: Option<(usize, u64)>,
    pid: i32,
) -> Result<img::FutexWordImage, SnapshotError> {
    match key {
        FutexKey::Private(mm, addr) => match spaces.get(&mm) {
            Some(&space) => Ok(img::FutexWordImage {
                shared: false,
                space,
                addr,
            }),
            None => Err(unsupported(format!(
                "a futex wait requeued into an address space that is gone (task {pid})"
            ))),
        },
        FutexKey::Shared(pa) => match mapping_of(sh, spaces, pa, hint) {
            Some((slot, addr)) => Ok(img::FutexWordImage {
                shared: true,
                space: spaces[&slot],
                addr,
            }),
            None => Err(unsupported(format!(
                "a futex wait on shared memory no process maps any more (task {pid})"
            ))),
        },
    }
}

/// What task `i` is parked on that its restart record doesn't hold, if
/// anything.
fn task_state(
    sh: &Shared,
    spaces: &BTreeMap<usize, u32>,
    i: &ProcInfo,
) -> Result<Option<img::FutexStateImage>, SnapshotError> {
    let mut f = img::FutexStateImage::default();
    // The blocked call's first argument: a `futex`'s word, a `futex_waitv`'s
    // list. (Only ever a hint: what it leads to is checked against the key.)
    let arg0 = i.last_syscall.1[0];
    if let Some(key) = i.futex_wait {
        let own = matches!(key, FutexKey::Private(mm, _) if mm == i.mm);
        if i.futex_pi {
            f.pi = Some(word(sh, spaces, key, Some((i.mm, arg0)), i.pid)?);
        } else if !own {
            let w = word(sh, spaces, key, Some((i.mm, arg0)), i.pid)?;
            f.requeued = !(w.shared && w.space == spaces[&i.mm] && w.addr == arg0);
            f.wait = Some((w, i.futex_bitset));
        }
    }
    if !i.futex_waitv.is_empty() {
        let mem = sh.spaces[i.mm].lock().unwrap();
        let named: Vec<Option<u64>> = (0..i.futex_waitv.len() as u64)
            .map(|n| mem.read_u64(arg0.wrapping_add(n * 24 + 8)).ok())
            .collect();
        drop(mem);
        for (&key, named) in i.futex_waitv.iter().zip(named) {
            let hint = named.map(|va| (i.mm, va));
            f.waitv.push(word(sh, spaces, key, hint, i.pid)?);
        }
        f.waitv_woken = i.futex_waitv_idx as u32;
    }
    Ok((f != img::FutexStateImage::default()).then_some(f))
}

/// Every task's futex state beyond its restart record, by pid (`spaces`:
/// [`space_indexes`]); or what keeps it from being taken.
pub(super) fn capture(
    sh: &Shared,
    spaces: &BTreeMap<usize, u32>,
) -> Result<BTreeMap<i32, img::FutexStateImage>, SnapshotError> {
    let mut out = BTreeMap::new();
    for p in sh.procs.iter().flatten() {
        if matches!(p.info.run, RunState::Zombie(_)) {
            continue;
        }
        if let Some(f) = task_state(sh, spaces, &p.info)? {
            out.insert(p.info.pid, f);
        }
    }
    Ok(out)
}

/// Whether an older nixvm (which issues a futex call again and knows no
/// more of it) would restore `f` wrongly.
pub(super) fn beyond_reissue(f: &img::FutexStateImage) -> bool {
    f.requeued || !f.waitv.is_empty() || f.pi.is_some()
}

/// The key of a snapshot's futex word in the restored machine.
fn key(
    spaces: &[std::sync::Arc<std::sync::Mutex<GuestMemory>>],
    w: &img::FutexWordImage,
) -> Result<FutexKey, SnapshotError> {
    let mem = spaces
        .get(w.space as usize)
        .ok_or_else(|| corrupt("a futex word of no address space"))?;
    if !w.shared {
        return Ok(FutexKey::Private(w.space as usize, w.addr));
    }
    mem.lock()
        .unwrap()
        .shared_phys(w.addr)
        .map(FutexKey::Shared)
        .ok_or_else(|| corrupt("a shared futex word on no shared page"))
}

/// Park the restored task `i` on what `f` says it was parked on.
pub(super) fn restore(
    spaces: &[std::sync::Arc<std::sync::Mutex<GuestMemory>>],
    i: &mut ProcInfo,
    f: &img::FutexStateImage,
) -> Result<(), SnapshotError> {
    let kinds = usize::from(f.wait.is_some())
        + usize::from(!f.waitv.is_empty())
        + usize::from(f.pi.is_some());
    if kinds > 1 || f.waitv.len() > WAITV_MAX {
        return Err(corrupt("a task parked in several futex calls at once"));
    }
    if let Some((w, bitset)) = &f.wait {
        i.futex_wait = Some(key(spaces, w)?);
        i.futex_bitset = *bitset;
    }
    if let Some(w) = &f.pi {
        i.futex_wait = Some(key(spaces, w)?);
        i.futex_pi = true;
    }
    if !f.waitv.is_empty() {
        if f.waitv_woken as usize >= f.waitv.len() {
            return Err(corrupt("a futex_waitv woken by a word it doesn't wait on"));
        }
        i.futex_waitv = f
            .waitv
            .iter()
            .map(|w| key(spaces, w))
            .collect::<Result<_, _>>()?;
        i.futex_waitv_idx = f.waitv_woken as usize;
    }
    Ok(())
}
