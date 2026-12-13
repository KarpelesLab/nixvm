//! A VM-wide, sparse backing for ordinary tmpfs data and overlay uppers.
//! File lengths, hole maps, links and quotas stay in tmpfs. Only the pages
//! themselves are transferred by descriptor.

use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::{Arc, Mutex};

use super::{PAGE, Page, TmpFs};
use crate::vcpu::region::Region;

const SIZE: usize = PAGE as usize;
// The default kernel-memory quota tops out at 8 GiB. A larger quota or
// a constrained address space can fall back to ordinary streamed pages.
#[cfg(target_pointer_width = "64")]
const CAPACITY: usize = 8 << 30;
#[cfg(target_pointer_width = "32")]
const CAPACITY: usize = 256 << 20;
const MAGIC: &[u8; 16] = b"nixvm-tmpfs-v1\0\0";

#[derive(Debug)]
struct State {
    region: Region,
    used: Vec<bool>,
    next: usize,
}

/// Opaque backing shared among all the VM's writable memory filesystems.
#[derive(Debug)]
pub struct TmpPool {
    state: Mutex<State>,
    fd: OwnedFd,
    id: u128,
}

impl TmpPool {
    pub(crate) fn new() -> io::Result<Arc<Self>> {
        let region = Region::new_shared(CAPACITY)?;
        let mut id = [0; 16];
        oscall::rand::fill(&mut id)?;
        region.write(0, MAGIC);
        region.write(MAGIC.len(), &id);
        Self::make(region, u128::from_le_bytes(id))
    }

    pub(crate) fn stage(fd: OwnedFd) -> io::Result<Arc<Self>> {
        let region = Region::stage_shared(fd, CAPACITY)?;
        let mut magic = [0; 16];
        region.read(0, &mut magic);
        if &magic != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "wrong tmpfs backing",
            ));
        }
        let mut id = [0; 16];
        region.read(MAGIC.len(), &mut id);
        Self::make(region, u128::from_le_bytes(id))
    }

    fn make(region: Region, id: u128) -> io::Result<Arc<Self>> {
        let fd = region
            .shared_fd()
            .ok_or(io::ErrorKind::Unsupported)?
            .try_clone_to_owned()?;
        let mut used = vec![false; CAPACITY / SIZE];
        used[0] = true; // reserved header
        Ok(Arc::new(Self {
            state: Mutex::new(State {
                region,
                used,
                next: 1,
            }),
            fd,
            id,
        }))
    }

    pub(crate) fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    pub(crate) fn id(&self) -> u128 {
        self.id
    }

    pub(crate) fn publish(&self) {
        self.state.lock().unwrap().region.publish();
    }

    pub(super) fn allocate(self: &Arc<Self>, fill: Option<&[u8]>) -> Option<Slot> {
        let mut state = self.state.lock().unwrap();
        while *state.used.get(state.next)? {
            state.next += 1;
        }
        let index = state.next;
        state.used[index] = true;
        state.next += 1;
        match fill {
            Some(data) => state.region.write(index * SIZE, data),
            None => state.region.fill(index * SIZE, SIZE, 0),
        }
        Some(Slot {
            pool: Arc::clone(self),
            index,
        })
    }

    /// Import a run of file pages. A backing slot must have exactly one
    /// owner across all filesystems. Hard links share the inode itself.
    pub(crate) fn import(
        self: &Arc<Self>,
        fs: &mut TmpFs,
        ino: u64,
        offset: u64,
        slots: &[u64],
    ) -> Result<(), String> {
        let file = fs.files.get_mut(&ino).ok_or("missing shared tmpfs inode")?;
        if !offset.is_multiple_of(PAGE)
            || slots.is_empty()
            || offset
                .checked_add((slots.len() as u64).saturating_mul(PAGE))
                .is_none()
        {
            return Err("invalid shared tmpfs range".into());
        }
        let mut claimed = Vec::with_capacity(slots.len());
        for (i, &number) in slots.iter().enumerate() {
            let logical = offset / PAGE + i as u64;
            let index = usize::try_from(number).map_err(|_| "invalid tmpfs slot")?;
            if file.data.pages.contains_key(&logical) {
                return Err("duplicate tmpfs file page".into());
            }
            let mut state = self.state.lock().unwrap();
            let used = state.used.get_mut(index).ok_or("invalid tmpfs slot")?;
            if *used {
                return Err("aliased or reserved tmpfs slot".into());
            }
            *used = true;
            claimed.push((
                logical,
                Page::Shared(Slot {
                    pool: Arc::clone(self),
                    index,
                }),
            ));
        }
        file.data.pages.extend(claimed);
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct Slot {
    pool: Arc<TmpPool>,
    index: usize,
}

impl Slot {
    pub(super) fn read(&self, off: usize, buf: &mut [u8]) {
        self.pool
            .state
            .lock()
            .unwrap()
            .region
            .read(self.index * SIZE + off, buf);
    }

    pub(super) fn write(&mut self, off: usize, bytes: &[u8]) {
        self.pool
            .state
            .lock()
            .unwrap()
            .region
            .write(self.index * SIZE + off, bytes);
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut state = self.pool.state.lock().unwrap();
        // The retired donor drops all of its inodes after the receiver
        // starts. Never clear or discard their backing on that path.
        state.used[self.index] = false;
        state.next = state.next.min(self.index);
    }
}

impl TmpFs {
    pub(super) fn share_files(&mut self, pool: &Arc<TmpPool>) {
        if self.shmem || self.pool.as_ref().is_some_and(|p| Arc::ptr_eq(p, pool)) {
            return;
        }
        self.pool = Some(pool.clone());
        for file in self.files.values_mut() {
            file.data.pool = Some(pool.clone());
            for page in file.data.pages.values_mut() {
                if matches!(page, Page::Shared(slot) if Arc::ptr_eq(&slot.pool, pool)) {
                    continue;
                }
                let mut buf = [0; SIZE];
                page.read(0, &mut buf);
                if let Some(slot) = pool.allocate(Some(&buf)) {
                    *page = Page::Shared(slot);
                }
            }
        }
    }

    /// (Logical page number, backing slot). A file with any private
    /// pages uses the ordinary snapshot stream for the entire inode.
    pub(crate) fn snapshot_slots(&self, ino: u64) -> Option<Vec<(u64, u64)>> {
        let pool = self.pool.as_ref()?;
        self.files
            .get(&ino)?
            .data
            .pages
            .iter()
            .map(|(&idx, page)| match page {
                Page::Shared(slot) if Arc::ptr_eq(&slot.pool, pool) => {
                    Some((idx, slot.index as u64))
                }
                _ => None,
            })
            .collect()
    }
}

#[cfg(all(test, any(nixvm_linux, target_os = "macos")))]
mod tests {
    use super::*;
    use crate::fs::{MountFs, MountTable, Overlay, SnapRef};

    #[test]
    fn sparse_slots_survive_rollback_publication_and_reuse() {
        let pool = TmpPool::new().unwrap();
        let mut fs = TmpFs::new();
        fs.create("a", 0o600).unwrap();
        fs.write_at("a", PAGE - 1, b"ab").unwrap();
        fs.link("a", "b").unwrap();
        fs.attach_tmp_pool(&pool);
        fs.write_at("b", 4 * PAGE + 3, b"tail").unwrap();
        let inode = fs.stat("a").unwrap().inode;
        let slots = fs.snapshot_slots(inode).unwrap();
        assert_eq!(slots.iter().map(|s| s.0).collect::<Vec<_>>(), [0, 1, 4]);
        let (nodes, next) = fs.snapshot_nodes().unwrap();
        for commit in [false, true] {
            let staged = TmpPool::stage(pool.fd().try_clone_to_owned().unwrap()).unwrap();
            assert_eq!(staged.id(), pool.id());
            let mut copy = TmpFs::from_snapshot(&nodes, next).unwrap();
            for &(page, slot) in &slots {
                staged
                    .import(&mut copy, inode, page * PAGE, &[slot])
                    .unwrap();
            }
            copy.attach_tmp_pool(&staged);
            assert_eq!(copy.snapshot_slots(inode).unwrap(), slots);
            let mut buf = [0; 5];
            copy.read_at("b", 4 * PAGE + 2, &mut buf).unwrap();
            assert_eq!(&buf, b"\0tail");
            copy.write_at("b", 4 * PAGE + 3, b"next").unwrap();
            if commit {
                staged.publish();
            }
            fs.read_at("a", 4 * PAGE + 2, &mut buf).unwrap();
            assert_eq!(&buf, if commit { b"\0next" } else { b"\0tail" });
        }
        fs.truncate("a", 0).unwrap();
        fs.write_at("b", 8, b"z").unwrap();
        assert_eq!(fs.snapshot_slots(inode).unwrap(), [slots[0]]);
        let mut buf = [0xff; 9];
        fs.read_at("b", 0, &mut buf).unwrap();
        assert_eq!(&buf, b"\0\0\0\0\0\0\0\0z");
    }

    #[test]
    fn refuse_invalid_duplicate_and_reserved_slots() {
        let pool = TmpPool::new().unwrap();
        let staged = TmpPool::stage(pool.fd().try_clone_to_owned().unwrap()).unwrap();
        let mut fs = TmpFs::new();
        fs.create("f", 0o600).unwrap();
        let ino = fs.stat("f").unwrap().inode;
        for (offset, slots) in [
            (0, vec![]),
            (1, vec![1]),
            (0, vec![1, 0]),
            (0, vec![1, 1]),
            (0, vec![u64::MAX]),
        ] {
            assert!(staged.import(&mut fs, ino, offset, &slots).is_err());
        }
        staged.import(&mut fs, ino, 0, &[1, 2]).unwrap();
        assert!(staged.import(&mut fs, ino, 0, &[3]).is_err());
        assert!(staged.import(&mut fs, ino, 2 * PAGE, &[2]).is_err());
        let foreign = Region::new_shared(CAPACITY).unwrap();
        assert!(
            TmpPool::stage(foreign.shared_fd().unwrap().try_clone_to_owned().unwrap()).is_err()
        );
    }

    #[test]
    fn existing_overlay_upper_and_new_guest_tmpfs_share_the_same_pool() {
        let mut table = MountTable::new();
        table.mount(
            "/",
            Box::new(Overlay::new(Box::new(TmpFs::new()), Box::new(TmpFs::new()))),
        );
        table.mkdir("/tmp", 0o755).unwrap();
        table.share_tmpfs();
        table.mount_guest("/tmp", Box::new(TmpFs::new()));
        for path in ["/a", "/tmp/b"] {
            table.create(path, 0o600).unwrap();
            table.write_at(path, 0, b"data").unwrap();
        }
        let mut slots = Vec::new();
        for (_, fs) in table.snapshot_tables().filesystems {
            let g = fs.lock().unwrap();
            let (t, name) = match g.snapshot_ref().unwrap() {
                SnapRef::Tmpfs(t) => (t, "b"),
                SnapRef::OverlayOf { upper, .. } => (upper, "a"),
                _ => panic!("expected tmpfs or overlay"),
            };
            let ino = t
                .snapshot_nodes()
                .unwrap()
                .0
                .into_iter()
                .find(|n| n.path == name)
                .unwrap()
                .ino;
            slots.push(t.snapshot_slots(ino).unwrap()[0].1);
        }
        assert_ne!(slots[0], slots[1]);
    }
}
