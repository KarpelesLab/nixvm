//! A task's memory by address: what `madvise(MADV_ZERO)` makes of it.

use crate::abi::errno::Errno;
use crate::vcpu::GuestMemory;
use crate::vcpu::mem::PAGE_SIZE;

/// `madvise`'s `MADV_ZERO`.
pub(super) const MADV_ZERO: u32 = 11;

/// `madvise(addr, len, MADV_ZERO)`: the pages covering the range (the
/// task's pages, `page` bytes each) read zeros from now on. Only memory of
/// the task's own that it may write can be zeroed this way, as on XNU: a
/// hole is `EINVAL`, a page it may not write `EPERM`, a file's or shared
/// memory `ENOTSUP` (the caller clears those itself).
pub(super) fn zero(m: &mut GuestMemory, addr: u64, len: u64, page: u64) -> Result<(), Errno> {
    let start = addr - addr % page;
    let end = addr
        .checked_add(len)
        .and_then(|e| e.checked_next_multiple_of(page))
        .ok_or(Errno::EINVAL)?;
    let regions = m.regions();
    let mut at = start;
    while at < end {
        let r = regions
            .iter()
            .find(|r| r.start <= at && at < r.end)
            .ok_or(Errno::EINVAL)?;
        if r.prot.0 & 2 == 0 {
            return Err(Errno::EPERM);
        }
        if r.shared || !r.name.is_empty() || r.ino != 0 {
            return Err(Errno::EOPNOTSUPP);
        }
        at = r.end;
    }
    // (A program image's pages are the kernel's copy of a file's.)
    let mut p = start;
    while p < end {
        if m.is_file_backed(p) {
            return Err(Errno::EOPNOTSUPP);
        }
        p += PAGE_SIZE;
    }
    m.discard(start, end - start).map_err(|_| Errno::EINVAL)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcpu::Prot;

    const BASE: u64 = 0x1_0000;

    fn memory() -> GuestMemory {
        let mut m = GuestMemory::new(BASE, 64 * PAGE_SIZE);
        m.map(BASE, 2 * PAGE_SIZE, Prot::rw()).unwrap();
        m.map(BASE + 4 * PAGE_SIZE, PAGE_SIZE, Prot::READ).unwrap();
        m
    }

    #[test]
    fn zeroing_is_for_memory_of_its_own_the_task_may_write() {
        let mut m = memory();
        m.write(BASE + 8, b"dirt").unwrap();
        m.write(BASE + PAGE_SIZE, b"more").unwrap();
        // The whole of the task's page the range touches, and no more.
        assert_eq!(zero(&mut m, BASE + 16, 8, PAGE_SIZE), Ok(()));
        assert_eq!(m.read_vec(BASE + 8, 4).unwrap(), [0; 4]);
        assert_eq!(m.read_vec(BASE + PAGE_SIZE, 4).unwrap(), b"more");
        assert_eq!(zero(&mut m, BASE, 2 * PAGE_SIZE, PAGE_SIZE), Ok(()));
        assert_eq!(m.read_vec(BASE + PAGE_SIZE, 4).unwrap(), [0; 4]);
        m.write(BASE + PAGE_SIZE, b"again").unwrap();
        // A hole, a page it may not write, a length that wraps.
        assert_eq!(
            zero(&mut m, BASE, 3 * PAGE_SIZE, PAGE_SIZE),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            zero(&mut m, BASE + 4 * PAGE_SIZE, 1, PAGE_SIZE),
            Err(Errno::EPERM)
        );
        assert_eq!(zero(&mut m, BASE, u64::MAX, PAGE_SIZE), Err(Errno::EINVAL));
        assert_eq!(m.read_vec(BASE + PAGE_SIZE, 5).unwrap(), b"again");
        // Shared memory isn't the task's own to drop.
        m.map_shared_anon(BASE + 16 * PAGE_SIZE, PAGE_SIZE, Prot::rw())
            .unwrap();
        assert_eq!(
            zero(&mut m, BASE + 16 * PAGE_SIZE, PAGE_SIZE, PAGE_SIZE),
            Err(Errno::EOPNOTSUPP)
        );
    }
}
