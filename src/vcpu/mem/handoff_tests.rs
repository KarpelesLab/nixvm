use super::*;

const RAM: u64 = 1 << 20;
const MAX: u64 = 4 << 20;
const VA: u64 = 0x1_0000;

fn donor() -> GuestMemory {
    GuestMemory::new_growable_shared(0, MAX, RAM, MAX)
}

fn duplicate(donor: &GuestMemory) -> OwnedFd {
    donor.shared_fd().unwrap().try_clone_to_owned().unwrap()
}

fn stage(donor: &GuestMemory, frames: &[u64]) -> GuestMemory {
    GuestMemory::from_shared(0, MAX, RAM, MAX, duplicate(donor), frames).unwrap()
}

#[test]
fn reserving_frames_precedes_rebuilding_tables_and_rollback_keeps_the_donor() {
    assert!(
        GuestMemory::new_growable(0, MAX, RAM, MAX)
            .shared_fd()
            .is_none()
    );
    let mut old = donor();
    // A real data page can occupy the frame the receiver would ordinarily
    // use as its new root. Recycle the original root after an exec.
    let data = old.cr3();
    old.exec_reset();
    let frames = old.alloc_frames(5).unwrap();
    assert!(frames.contains(&data));
    old.map_frames(VA, &[data], Prot::rw()).unwrap();
    old.release_frames(&frames);
    old.write_u64(VA, 42).unwrap();
    let unused = ctrl::CTRL_PHYS_BASE + PAGE_SIZE - 8;
    old.phys.write_u64_atomic(unused, 77);

    let mut new = stage(&old, &[data]);
    assert_ne!(new.cr3(), data);
    assert_eq!(new.phys.read_u64(unused), 0);
    assert_eq!(new.phys.read_u64(data), 42);
    assert_eq!(new.frame_refcount(data), 1);
    new.map(VA, PAGE_SIZE, Prot::rw()).unwrap();
    new.restore_import(VA, data).unwrap();
    new.write_u64(VA, 43).unwrap();
    assert_eq!(new.read_u64(VA).unwrap(), 43);
    drop(new);
    assert_eq!(old.phys.read_u64(unused), 77);
    assert_eq!(old.read_u64(VA).unwrap(), 42);

    let mut new = stage(&old, &[data]);
    new.map(VA, PAGE_SIZE, Prot::rw()).unwrap();
    new.restore_import(VA, data).unwrap();
    new.write_u64(VA, 44).unwrap();
    new.publish_shared();
    assert_eq!(old.phys.read_u64(data), 44);
    assert_eq!(old.phys.read_u64(unused), 0);
    assert_eq!(new.read_u64(VA).unwrap(), 44);
    // A second handoff must use the committed backing.
    assert_eq!(stage(&new, &[data]).phys.read_u64(data), 44);
}

#[test]
fn imports_keep_private_permissions_cow_and_shared_ownership() {
    let old = donor();
    let frames = old.alloc_frames(3).unwrap();
    let (data, code, shared) = (frames[0], frames[1], frames[2]);
    old.fill_frame(data, &123u64.to_le_bytes());
    let mut new = stage(&old, &frames);
    let other = VA + PAGE_SIZE;
    let readonly = other + PAGE_SIZE;
    let alias = readonly + PAGE_SIZE;
    assert!(new.restore_import(VA, data).is_err());
    new.map(VA, 2 * PAGE_SIZE, Prot::rw()).unwrap();
    new.map(readonly, PAGE_SIZE, Prot::rx()).unwrap();
    new.map_frames(alias, &[shared], Prot::rw()).unwrap();
    assert!(new.restore_import(alias, data).is_err());
    assert!(new.restore_import(VA + 1, data).is_err());
    for invalid in [new.cr3(), data + 1, 0, ctrl::CTRL_PHYS_BASE, u64::MAX] {
        assert!(new.restore_import(VA, invalid).is_err());
    }
    new.restore_import(VA, data).unwrap();
    assert_eq!(new.frame_refcount(data), 1);
    assert!(new.restore_import(other, data).is_err());
    assert!(new.restore_import(VA, code).is_err());
    new.restore_import(readonly, code).unwrap();
    assert!(new.write_u64(readonly, 7).is_err());
    assert_eq!(new.space.translate(VA, &new.phys).unwrap().prot, Prot::rw());
    assert_eq!(
        new.space.translate(readonly, &new.phys).unwrap().prot,
        Prot::rx()
    );

    assert_eq!(new.cow_protect(VA), Some(data));
    new.restore_share(other, data).unwrap();
    assert_eq!(new.frame_refcount(data), 2);
    new.publish_shared();
    new.write_u64(other, 456).unwrap();
    assert_eq!(new.read_u64(VA).unwrap(), 123);
    assert_eq!(new.read_u64(other).unwrap(), 456);
    assert_eq!(new.frame_refcount(data), 1);
    assert_eq!(new.frame_refcount(shared), 2);
    new.write_u64(alias, 789).unwrap();
    assert_eq!(old.phys.read_u64(shared), 789);
    new.release_frames(&[shared]);
    assert_eq!(new.frame_refcount(shared), 1);
}

#[test]
fn a_private_copy_replaces_only_the_file_leaf_installed_by_map_file() {
    use crate::vcpu::filemap::FileObj;

    let old = donor();
    let frames = old.alloc_frames(3).unwrap();
    old.fill_frame(frames[0], b"file");
    old.fill_frame(frames[1], b"copy");
    let mut new = stage(&old, &frames);
    let obj = FileObj::new(new.phys_arc(), new.allocator(), PAGE_SIZE, false);
    obj.adopt_frames(0, &frames[..1]).unwrap();
    new.map_file(
        VA,
        PAGE_SIZE,
        Prot::rw(),
        FileMap {
            obj: Some(Arc::clone(&obj)),
            pgoff: 0,
            shared: false,
            maywrite: true,
            dev: 0,
            ino: 7,
            file: None,
            name: "lib.so".into(),
        },
    )
    .unwrap();
    assert_eq!(new.read_vec(VA, 4).unwrap(), b"file");
    assert_eq!(new.frame_refcount(frames[0]), 2);
    new.restore_import(VA, frames[1]).unwrap();
    assert!(new.restore_import(VA, frames[2]).is_err());
    assert_eq!(new.frame_refcount(frames[0]), 1);
    assert_eq!(new.snapshot_private_frame(VA), Some(frames[1]));
    assert_eq!(new.read_vec(VA, 4).unwrap(), b"copy");
    assert_eq!(obj.held(0), Some(frames[0]));
}

#[test]
fn a_shrunk_pools_high_frames_stay_online_exactly_once() {
    let old = GuestMemory::new_growable_shared(0, MAX, MAX, MAX);
    let small = GuestMemory::pool_frames(RAM) as usize;
    let full = GuestMemory::pool_frames(MAX) as usize;
    let mut held = old.alloc_frames(small).unwrap();
    let live = held.pop().unwrap();
    let released = held.pop().unwrap();
    assert!(released >= small as u64 * PAGE_SIZE);
    old.release_frames(&held);
    old.fill_frame(live, &987u64.to_le_bytes());
    old.with_allocator(|a| a.set_capacity(small, &old.phys))
        .unwrap();
    let new = stage(&old, &[live, released]);
    assert_eq!(
        old.with_allocator(|a| a.free_count()),
        new.with_allocator(|a| a.free_count())
    );
    new.release_frames(&[released]);
    new.publish_shared();
    new.with_allocator(|a| {
        assert_eq!(a.capacity(), small);
        for target in [small - 1, small, full, small, full] {
            a.set_capacity(target, &new.phys).unwrap();
            assert_eq!(a.capacity(), target);
        }
        let mut seen = std::collections::HashSet::new();
        while let Some(f) = a.alloc(&new.phys) {
            assert!(seen.insert(f));
            assert_ne!(f, live);
        }
        assert!(seen.contains(&released));
        assert_eq!(a.refcount(live), 1);
    });
    assert_eq!(new.phys.read_u64(live), 987);
}

#[test]
fn bad_geometry_offsets_and_capacity_fail_without_writing_ram() {
    let old = donor();
    let first = ctrl::CTRL_PHYS_BASE + ctrl::CTRL_SIZE;
    let unused = ctrl::CTRL_PHYS_BASE + PAGE_SIZE - 8;
    old.phys.write_u64_atomic(unused, 77);
    for (base, size, ram, max) in [
        (1, MAX, RAM, MAX),
        (0, u64::MAX, RAM, MAX),
        (u64::MAX - PAGE_SIZE + 1, MAX, RAM, MAX),
        (0, MAX, MAX, RAM),
        (0, MAX, RAM, u64::MAX),
        (0, MAX, RAM, RAM), // valid sizes but the wrong backing length
    ] {
        assert!(GuestMemory::from_shared(base, size, ram, max, duplicate(&old), &[]).is_err());
    }
    for bad in [
        0,
        first - PAGE_SIZE,
        first + 1,
        first,
        old.phys_len(),
        u64::MAX,
    ] {
        assert!(
            GuestMemory::from_shared(0, MAX, RAM, MAX, duplicate(&old), &[first, bad]).is_err()
        );
    }
    let count = old.with_allocator(|a| a.free_count()) - 64;
    let mut frames: Vec<_> = (0..count as u64).map(|i| first + i * PAGE_SIZE).collect();
    // Exactly enough room for bootstrap, but no further page tables.
    let mut new = stage(&old, &frames);
    new.map(VA, PAGE_SIZE, Prot::rw()).unwrap();
    assert_eq!(new.restore_import(VA, first), Err(MemError::NoMemory(VA)));
    assert_eq!(new.frame_refcount(first), 1);
    drop(new);
    frames.push(first + count as u64 * PAGE_SIZE);
    assert!(GuestMemory::from_shared(0, MAX, RAM, MAX, duplicate(&old), &frames).is_err());
    assert_eq!(old.phys.read_u64(unused), 77);
}
