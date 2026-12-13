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

#[cfg(all(test, any(nixvm_linux, target_os = "macos")))]
mod tests {
    use super::super::{
        Arch, Handoff, Kernel, MountTable, Prot, RestoreOptions, SnapshotOptions, container, kind,
    };
    use super::*;
    use crate::fs::MountFs;
    use std::sync::{Arc, Mutex};

    const RAM: u64 = 64 << 20;
    const WORKING_SET: u64 = 32 << 20;
    const ENTRY: u64 = 0x1_0000;

    #[derive(Default, Debug)]
    struct Transfer(Mutex<Vec<OwnedFd>>);

    impl Handoff for Transfer {
        fn begin(&self, fds: Vec<OwnedFd>) -> std::io::Result<()> {
            *self.0.lock().unwrap() = fds;
            Ok(())
        }

        fn commit(&self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn pool() -> GuestMemory {
        GuestMemory::new_growable_shared(DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE, RAM, RAM)
    }

    #[test]
    fn shared_update_stream_has_frame_offsets_and_no_page_data() {
        let mut mem = pool();
        let backend = crate::vcpu::interpreter(Arch::X86_64).unwrap();
        mem.map(ENTRY, PAGE_SIZE, Prot::rx()).unwrap();
        // exit(42)
        mem.write_init(ENTRY, &[0xbf, 42, 0, 0, 0, 0xb8, 60, 0, 0, 0, 0x0f, 5])
            .unwrap();
        let base = ENTRY + PAGE_SIZE;
        mem.map(base, WORKING_SET, Prot::rw()).unwrap();
        for offset in (0..WORKING_SET).step_by(PAGE_SIZE as usize) {
            mem.write_u64(base + offset, offset).unwrap();
        }
        let mut mounts = MountTable::new();
        let mut fs = crate::fs::TmpFs::new();
        fs.create("sparse", 0o600).unwrap();
        fs.write_at("sparse", 0, &vec![0x5a; 1024 * 1024]).unwrap();
        fs.write_at("sparse", WORKING_SET, b"tail").unwrap();
        mounts.mount("/", Box::new(fs));
        mounts.share_tmpfs();
        let mut k = Kernel::new(Arch::X86_64, mounts);
        k.set_resources(crate::Resources::new(1, RAM));
        k.set_guest_cpu(backend.name(), backend.guest_cpu());
        k.set_cpu_features(backend.cpu_features());
        k.boot(backend.new_vcpu(ENTRY, base + WORKING_SET).unwrap(), mem);

        let transfer = Arc::new(Transfer::default());
        let opts = SnapshotOptions {
            handoff: Some(transfer.clone()),
            digest: true,
            ..SnapshotOptions::default()
        };
        let mut bytes = Vec::new();
        k.snapshot(&mut bytes, &opts).unwrap();
        drop(k);
        let fds = std::mem::take(&mut *transfer.0.lock().unwrap());
        assert_eq!(fds.len(), 2);
        let mut reader = container::Reader::new(&bytes[..]).unwrap();
        let mut count = 0;
        let mut slots = 0;
        while let Some(c) = reader.next_chunk().unwrap() {
            match c.kind {
                kind::FRAME_RUN => {
                    let run: img::FrameRun = crate::snapshot::rec::from_slice(&c.data).unwrap();
                    count += run.frames.len();
                }
                kind::FILE_SLOTS => {
                    let run: img::FileSlots = crate::snapshot::rec::from_slice(&c.data).unwrap();
                    slots += run.slots.len();
                }
                kind::FILE_DATA | kind::PAGES | kind::OBJ_PAGES | kind::SYSV_SHM_PAGES => {
                    panic!("unexpected RAM payload")
                }
                _ => {}
            }
        }
        eprintln!(
            "{count} resident frames, {} bytes in the handoff stream",
            bytes.len()
        );
        assert_eq!(count as u64, WORKING_SET / PAGE_SIZE + 1);
        assert_eq!(slots, 257);
        assert!(bytes.len() < 256 * 1024);

        let restore = |opts| Kernel::restore(&bytes[..], opts);
        let options =
            || RestoreOptions::default().backend(crate::vcpu::interpreter(Arch::X86_64).unwrap());
        assert!(restore(options()).is_err());
        assert!(restore(options().handoff(vec![])).is_err());
        let wrong = pool().shared_fd().unwrap().try_clone_to_owned().unwrap();
        let other = crate::fs::TmpPool::new().unwrap();
        let err = restore(options().handoff(vec![
            other.fd().try_clone_to_owned().unwrap(),
            fds[1].try_clone().unwrap(),
        ]))
        .unwrap_err();
        assert!(
            err.to_string().contains("wrong shared tmpfs descriptor"),
            "{err}"
        );
        let err = restore(options().handoff(vec![fds[0].try_clone().unwrap(), wrong])).unwrap_err();
        assert!(
            err.to_string().contains("wrong shared RAM descriptor"),
            "{err}"
        );

        let mut restored = restore(options().handoff(fds)).unwrap();
        {
            let sh = restored.kernel.shared.lock().unwrap();
            let mem = sh.spaces[0].lock().unwrap();
            for offset in (0..WORKING_SET).step_by(PAGE_SIZE as usize) {
                assert_eq!(mem.read_u64(base + offset).unwrap(), offset);
            }
        }
        {
            let mut mounts = restored.kernel.vfs.lock().unwrap();
            let mut buf = [0; 8];
            mounts
                .read_at("/sparse", WORKING_SET - 4, &mut buf)
                .unwrap();
            assert_eq!(&buf, b"\0\0\0\0tail");
            mounts.read_at("/sparse", PAGE_SIZE, &mut buf).unwrap();
            assert_eq!(buf, [0x5a; 8]);
        }
        assert_eq!(restored.kernel.resume().unwrap(), 42);
    }
}
