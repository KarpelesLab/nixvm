//! Transfer the existing physical frames with a local update. The stream
//! describes ownership, never raw page tables or allocator internals. All
//! offsets are relative to byte zero of the shared descriptor.
use super::{GuestMemory, PAGE_SIZE, SnapshotError, corrupt, img, memory};
use crate::vcpu::mem::{DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE};

#[cfg(any(unix, nixvm_linux))]
use std::os::fd::OwnedFd;

#[cfg(any(unix, nixvm_linux))]
#[derive(Clone, Copy, Default)]
pub(super) enum Backing {
    #[default]
    Private,
    Shareable,
}

pub(super) fn private_runs(plan: &memory::PagePlan) -> Vec<img::FrameRun> {
    let mut runs: Vec<img::FrameRun> = Vec::new();
    for &(target, addr, frame) in &plan.unique {
        if let Some(run) = runs.last_mut()
            && run.target == target
            && run.frames.len() < memory::FRAMES_PER_RUN
            && run.addr + run.frames.len() as u64 * PAGE_SIZE == addr
        {
            run.frames.push(frame);
        } else {
            runs.push(img::FrameRun {
                kind: 0,
                target,
                addr,
                frames: vec![frame],
            });
        }
    }
    runs
}

pub(super) fn resident_bytes(runs: &[img::FrameRun]) -> u64 {
    runs.iter().map(|r| r.frames.len() as u64).sum::<u64>() * PAGE_SIZE
}

pub(super) fn validate(run: &img::FrameRun) -> Result<(), SnapshotError> {
    if run.kind > 2
        || !(1..=memory::FRAMES_PER_RUN).contains(&run.frames.len())
        || !run.addr.is_multiple_of(PAGE_SIZE)
        || run
            .addr
            .checked_add(run.frames.len() as u64 * PAGE_SIZE)
            .is_none()
    {
        return Err(corrupt("invalid shared RAM frame run"));
    }
    Ok(())
}

/// Claim all the donor's data frames before the first allocation. Even
/// temporary page tables must never overlap the incoming guest's pages.
pub(super) fn pool(
    resources: &crate::resources::Resources,
    #[cfg(any(unix, nixvm_linux))] backing: Backing,
    #[cfg(any(unix, nixvm_linux))] incoming: Option<(OwnedFd, &[img::FrameRun])>,
) -> Result<GuestMemory, SnapshotError> {
    let bytes = resources.memory();
    let max = resources.max_memory();
    #[cfg(any(unix, nixvm_linux))]
    if let Some((fd, runs)) = incoming {
        let offsets: Vec<_> = runs.iter().flat_map(|r| r.frames.iter().copied()).collect();
        return GuestMemory::from_shared(
            DEFAULT_GUEST_BASE,
            DEFAULT_GUEST_VSIZE,
            bytes,
            max,
            fd,
            &offsets,
        )
        .map_err(SnapshotError::Incompatible);
    } else if matches!(backing, Backing::Shareable) {
        return Ok(GuestMemory::new_growable_shared(
            DEFAULT_GUEST_BASE,
            DEFAULT_GUEST_VSIZE,
            bytes,
            max,
        ));
    }
    Ok(GuestMemory::new_growable(
        DEFAULT_GUEST_BASE,
        DEFAULT_GUEST_VSIZE,
        bytes,
        max,
    ))
}

#[cfg(any(unix, nixvm_linux))]
pub(super) fn restore_private(
    spaces: &mut [GuestMemory],
    runs: &[img::FrameRun],
) -> Result<(), SnapshotError> {
    for run in runs.iter().filter(|r| r.kind == 0) {
        let mem = spaces
            .get_mut(run.target as usize)
            .ok_or_else(|| corrupt("frames of no address space"))?;
        for (i, &frame) in run.frames.iter().enumerate() {
            mem.restore_import(run.addr + i as u64 * PAGE_SIZE, frame)
                .map_err(|e| corrupt(format!("a shared RAM frame: {e:?}")))?;
        }
    }
    Ok(())
}
