//! RAM passed between processes on the same host. Keep one stable shared
//! mapping for the backend. Restore sees a private overlay of dirty guest
//! frames until takeover, even on macOS where shm refuses MAP_PRIVATE.

use std::collections::BTreeMap;
use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use super::{HOST_PAGE, Region, sys};

const FRAME: usize = crate::vcpu::mem::PAGE_SIZE as usize;
type Pages = BTreeMap<usize, Box<[u8; FRAME]>>;

#[derive(Default)]
pub(super) struct Backing {
    fd: Option<OwnedFd>,
    staged: AtomicBool,
    pages: Mutex<Pages>,
}

impl Region {
    /// A zeroed, transferable pool with the same rounding as `Region::new`.
    pub(crate) fn new_shared(len: usize) -> io::Result<Self> {
        let len = len
            .max(HOST_PAGE)
            .checked_next_multiple_of(HOST_PAGE)
            .filter(|&n| isize::try_from(n).is_ok())
            .ok_or(io::ErrorKind::InvalidInput)?;
        #[cfg(any(nixvm_linux, target_os = "macos"))]
        {
            let fd = oscall::mem::create_shared(len)?;
            Self::map_shared(fd.into(), len, false)
        }
        #[cfg(not(any(nixvm_linux, target_os = "macos")))]
        {
            let _ = len;
            Err(io::ErrorKind::Unsupported.into())
        }
    }

    /// The transferable backing, always starting at offset zero. The handle
    /// is for duplication and passing to the receiver only. Neither process
    /// may truncate the backing or modify it outside the handoff protocol.
    #[must_use]
    pub(crate) fn shared_fd(&self) -> Option<BorrowedFd<'_>> {
        self.backing.fd.as_ref().map(AsFd::as_fd)
    }

    /// Map a stopped donor's RAM without changing it. `len` is the exact
    /// size of the donor region, including its host-page rounding.
    pub(crate) fn stage_shared(fd: OwnedFd, len: usize) -> io::Result<Self> {
        if len == 0 || isize::try_from(len).is_err() || !len.is_multiple_of(HOST_PAGE) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        #[cfg(any(nixvm_linux, target_os = "macos"))]
        {
            let meta = oscall::fs::handle_metadata(oscall::BorrowedHandle::from(fd.as_fd()))?;
            // Linux memfd and the immediately unlinked Darwin shm object
            // both have zero links. Never map a named disk file writable.
            if meta.links() != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "expected anonymous shared RAM",
                ));
            }
            if meta.len() != len as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "shared RAM size does not match the guest pool",
                ));
            }
            Self::map_shared(fd, len, true)
        }
        #[cfg(not(any(nixvm_linux, target_os = "macos")))]
        {
            drop(fd);
            Err(io::ErrorKind::Unsupported.into())
        }
    }

    #[cfg(any(nixvm_linux, target_os = "macos"))]
    fn map_shared(fd: OwnedFd, len: usize, staged: bool) -> io::Result<Self> {
        let ptr = aligned_mapping(fd.as_fd(), len)?;
        sys::no_huge_pages(ptr, len);
        Ok(Self {
            ptr,
            len,
            map: (ptr, len),
            backing: Backing {
                fd: Some(fd),
                staged: AtomicBool::new(staged),
                pages: Mutex::default(),
            },
        })
    }

    /// The normal path needs no lock. Recheck after taking the lock in
    /// case publication finished while waiting for a staged access.
    #[inline]
    pub(super) fn staging(&self) -> Option<Stage<'_>> {
        if !self.backing.staged.load(Ordering::Acquire) {
            return None;
        }
        let pages = self.backing.pages.lock().unwrap();
        self.backing
            .staged
            .load(Ordering::Relaxed)
            .then_some(Stage {
                region: self,
                pages,
            })
    }

    /// Commit only dirty frames. The donor has ceded ownership, all guest
    /// CPUs are stopped and no backend is accessing the pool. No changes
    /// reach the donor if the receiver drops this region before this point.
    pub(crate) fn publish(&self) {
        if let Some(mut stage) = self.staging() {
            for (&base, page) in &*stage.pages {
                self.write_mapped(base, &page[..]);
            }
            stage.pages.clear();
            self.backing.staged.store(false, Ordering::Release);
        }
    }

    /// MADV_FREE requires private memory. On Linux punch holes in the
    /// memfd for whole host pages of unused RAM. Never discard donor data.
    #[cfg(nixvm_linux)]
    pub(super) fn discard_shared(&self, off: usize, len: usize) {
        if self.backing.staged.load(Ordering::Acquire) {
            return;
        }
        let page = oscall::mem::page_size();
        let start = off.next_multiple_of(page);
        let end = (off + len) / page * page;
        if start < end {
            const MADV_REMOVE: i32 = 9;
            let ptr = self.ptr.wrapping_add(start);
            // SAFETY: discard checked the range. These are whole pages of
            // a writable shared mapping that the allocator has freed.
            let _ = unsafe { oscall::raw::linux::syscall!(MADVISE, ptr, end - start, MADV_REMOVE) };
        }
    }

    #[cfg(not(nixvm_linux))]
    pub(super) fn discard_shared(&self, _off: usize, _len: usize) {}
}

/// Over-reserve address space, then place the mapping inside it. Padding
/// is virtual only and can differ between the two processes.
#[cfg(any(nixvm_linux, target_os = "macos"))]
fn aligned_mapping(fd: BorrowedFd<'_>, len: usize) -> io::Result<*mut u8> {
    use oscall::mem::{MapOptions, Sharing, page_size, reserve_placeholder};

    let file = oscall::BorrowedHandle::from(fd);
    if page_size().is_multiple_of(HOST_PAGE) {
        return Ok(MapOptions::new().map_file(&file, 0, len, Sharing::Shared)?);
    }
    let reserved = len + HOST_PAGE;
    let raw = reserve_placeholder(reserved)?;
    let prefix = raw.addr().next_multiple_of(HOST_PAGE) - raw.addr();
    let base = raw.wrapping_add(prefix);
    // SAFETY: `base` is page-aligned and the whole len-byte range lies in
    // the placeholder we exclusively own. No other thread has its address.
    let options = unsafe { MapOptions::new().in_placeholder(base) };
    let mapped = options.map_file(&file, 0, len, Sharing::Shared);
    // SAFETY: on success only the remaining prefix and suffix placeholders
    // are released. On failure the reservation is still whole.
    unsafe {
        if mapped.is_ok() {
            if prefix != 0 {
                sys::unmap(raw, prefix);
            }
            sys::unmap(raw.wrapping_add(prefix + len), HOST_PAGE - prefix);
        } else {
            sys::unmap(raw, reserved);
        }
    }
    Ok(mapped?)
}

pub(super) struct Stage<'a> {
    region: &'a Region,
    pages: MutexGuard<'a, Pages>,
}

impl Stage<'_> {
    pub(super) fn read(&self, mut off: usize, mut buf: &mut [u8]) {
        while !buf.is_empty() {
            let start = off % FRAME;
            let n = (FRAME - start).min(buf.len());
            if let Some(page) = self.pages.get(&(off - start)) {
                buf[..n].copy_from_slice(&page[start..start + n]);
            } else {
                self.region.read_mapped(off, &mut buf[..n]);
            }
            off += n;
            buf = &mut buf[n..];
        }
    }

    pub(super) fn write(&mut self, off: usize, buf: &[u8]) {
        self.edit(off, buf.len(), |i, chunk| {
            chunk.copy_from_slice(&buf[i..i + chunk.len()]);
        });
    }

    pub(super) fn fill(&mut self, off: usize, len: usize, val: u8) {
        self.edit(off, len, |_, chunk| chunk.fill(val));
    }

    fn edit(&mut self, off: usize, len: usize, mut edit: impl FnMut(usize, &mut [u8])) {
        let mut i = 0;
        while i < len {
            let start = (off + i) % FRAME;
            let base = off + i - start;
            let n = (FRAME - start).min(len - i);
            let page = self.pages.entry(base).or_insert_with(|| {
                let mut page = Box::new([0; FRAME]);
                // A complete overwrite does not need any donor bytes.
                // The region's size is a multiple of FRAME so partial
                // writes can always read the rest of the frame.
                if n != FRAME {
                    self.region.read_mapped(base, &mut page[..]);
                }
                page
            });
            edit(i, &mut page[start..start + n]);
            i += n;
        }
    }
}

#[cfg(all(test, any(nixvm_linux, target_os = "macos")))]
mod tests {
    use super::*;

    fn duplicate(region: &Region) -> OwnedFd {
        region.shared_fd().unwrap().try_clone_to_owned().unwrap()
    }

    fn bytes(region: &Region, offset: usize, len: usize) -> Vec<u8> {
        let mut buf = vec![0; len];
        region.read(offset, &mut buf);
        buf
    }

    #[test]
    fn validate_pool_size_and_alignment() {
        let anon = Region::new(1);
        anon.publish();
        assert!(anon.shared_fd().is_none());
        let donor = Region::new_shared(HOST_PAGE + 1).unwrap();
        assert_eq!(donor.len(), 2 * HOST_PAGE);
        assert!(donor.as_ptr().addr().is_multiple_of(HOST_PAGE));
        assert!(bytes(&donor, 0, donor.len()).iter().all(|&b| b == 0));
        for len in [0, 1, HOST_PAGE, 3 * HOST_PAGE, usize::MAX] {
            assert!(Region::stage_shared(duplicate(&donor), len).is_err());
        }
        assert!(Region::new_shared(usize::MAX).is_err());
        let staged = Region::stage_shared(duplicate(&donor), donor.len()).unwrap();
        assert!(staged.as_ptr().addr().is_multiple_of(HOST_PAGE));
        assert_ne!(staged.as_ptr(), donor.as_ptr());
    }

    #[test]
    fn reject_named_file_even_when_it_has_the_right_size() {
        let path = std::env::temp_dir().join(format!("nixvm-ram-{}", std::process::id()));
        let file = std::fs::File::options()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        file.set_len(HOST_PAGE as u64).unwrap();
        let result = Region::stage_shared(file.into(), HOST_PAGE);
        std::fs::remove_file(path).unwrap();
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn rollback_leaves_all_donor_bytes_untouched() {
        let donor = Region::new_shared(2 * HOST_PAGE).unwrap();
        donor.fill(0, donor.len(), 0xaa);
        let staged = Region::stage_shared(duplicate(&donor), donor.len()).unwrap();
        staged.fill(FRAME - 1, FRAME + 2, 0xbb);
        staged.write(FRAME - 2, &[1, 2, 3]);
        staged.write_u64_atomic(2 * FRAME + 8, 0x1234);
        staged.discard(0, staged.len());
        let copy = Region::new(donor.len());
        copy.copy_from(&staged, 0, staged.len());
        assert_eq!(bytes(&copy, FRAME - 3, 5), [0xaa, 1, 2, 3, 0xbb]);
        assert_eq!(bytes(&copy, 2 * FRAME, 2), [0xbb, 0xaa]);
        assert_eq!(bytes(&copy, 2 * FRAME + 8, 8), 0x1234_u64.to_ne_bytes());
        assert_eq!(staged.backing.pages.lock().unwrap().len(), 3);
        drop(staged);
        assert!(bytes(&donor, 0, donor.len()).iter().all(|&b| b == 0xaa));
    }

    #[test]
    fn publish_keeps_the_registered_address_and_shares_future_writes() {
        let donor = Region::new_shared(16 * HOST_PAGE).unwrap();
        donor.write(0, b"donor");
        donor.write(donor.len() - 1, &[42]);
        let staged = Region::stage_shared(duplicate(&donor), donor.len()).unwrap();
        let base = staged.as_ptr();
        assert_eq!(bytes(&staged, staged.len() - 1, 1), [42]);
        assert!(staged.backing.pages.lock().unwrap().is_empty());
        let scratch = Region::new(HOST_PAGE);
        scratch.write(1, b"ata");
        staged.copy_from(&scratch, 1, 3);
        assert_eq!(bytes(&staged, 0, 5), b"datar");
        assert_eq!(bytes(&donor, 0, 5), b"donor");
        assert_eq!(staged.backing.pages.lock().unwrap().len(), 1);
        staged.publish();
        assert_eq!(base, staged.as_ptr());
        assert!(staged.backing.pages.lock().unwrap().is_empty());
        assert_eq!(bytes(&donor, 0, 5), b"datar");
        assert_eq!(bytes(&donor, donor.len() - 1, 1), [42]);
        staged.write(0, b"again");
        staged.publish();
        assert_eq!(bytes(&donor, 0, 5), b"again");
        drop(donor);
        let next = Region::stage_shared(duplicate(&staged), staged.len()).unwrap();
        assert_eq!(bytes(&next, 0, 5), b"again");
    }
}
