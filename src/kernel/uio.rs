//! What a write or a send takes from the guest: left in guest memory until
//! the destination has room for it, and copied a bounded piece at a time.
//!
//! A length is the guest's to choose, and so is what backs it: a
//! `MAP_NORESERVE` mapping of gigabytes costs its maker nothing. A write
//! path that copied the whole buffer into the host before its destination
//! took any (a socket with a few kilobytes of room, a full pipe) committed
//! that much host memory, for every task that asked, outside every limit of
//! the guest's. So a [`Src`] names the bytes without holding them: a
//! destination asks for the piece it has room for ([`Src::read`],
//! [`Src::append`], [`Src::with`]), which is read from guest memory then.
//! That is also what Linux's `copy_from_iter` gives a thread that changes or
//! unmaps the buffer while a sibling writes it: whatever was there when each
//! piece was copied, and a short count (or `EFAULT`, nothing written) at the
//! first byte that can't be read.

use std::collections::VecDeque;

use super::{MAX_RW_COUNT, err};
use crate::abi::errno::Errno;
use crate::vcpu::GuestMemory;
use crate::vcpu::mem::PAGE_SIZE;
use crate::vcpu::pagetable::PtFormat;

/// The most segments one vectored call takes (`UIO_MAXIOV`).
pub(super) const UIO_MAXIOV: u64 = 1024;

/// Pieces up to this size are staged on the stack by [`Src::with`]: a small
/// write makes no host allocation.
const INLINE: usize = 4096;

/// The most [`Src::with`] stages at once, whatever it is asked for.
pub(super) const PIECE: usize = 256 << 10;

/// Whether `[base, base + len)` is in the half of the address space a user
/// pointer may name (Linux's `access_ok`: a range check, whatever is mapped
/// there). `TASK_SIZE_MAX` is 47 bits less a page on x86-64 and 48 bits on
/// arm64, for a 32-bit task too.
pub(super) fn access_ok(mem: &GuestMemory, base: u64, len: u64) -> bool {
    let top = match mem.page_table_format() {
        PtFormat::X86_64 => (1u64 << 47) - PAGE_SIZE,
        PtFormat::Aarch64 => 1u64 << 48,
    };
    base.checked_add(len).is_some_and(|end| end <= top)
}

/// The segments of a guest `iovec` array, as Linux's `import_iovec` takes
/// them (`lib/iov_iter.c`): read once, at the start of the call, the total
/// cut at [`MAX_RW_COUNT`]. A few segments (nearly every call) cost no
/// allocation.
pub(super) struct IoVec {
    few: [(u64, u64); Self::FEW],
    many: Vec<(u64, u64)>,
    n: usize,
    total: u64,
}

impl IoVec {
    /// Linux's `UIO_FASTIOV`.
    const FEW: usize = 8;

    /// The `cnt` segments at `iov`, or the error `import_iovec` answers:
    /// `EINVAL` for more than [`UIO_MAXIOV`] and for a length below zero as
    /// a `ssize_t` (`copy_iovec_from_user`), `EFAULT` for an array that
    /// can't be read and for a segment outside the user half of the address
    /// space, mapped or not (`access_ok`). A total past [`MAX_RW_COUNT`] is
    /// cut there, the segments after it empty.
    pub(super) fn import(mem: &GuestMemory, iov: u64, cnt: u64) -> Result<Self, i64> {
        if cnt > UIO_MAXIOV {
            return Err(err(Errno::EINVAL));
        }
        let mut v = Self {
            few: [(0, 0); Self::FEW],
            many: Vec::new(),
            n: cnt as usize,
            total: 0,
        };
        if v.n > Self::FEW {
            v.many = vec![(0, 0); v.n];
        }
        // (The array is copied in, every length looked at, before any
        // segment's range is: a negative length after a wild pointer is
        // still `EINVAL`.)
        for i in 0..cnt {
            let Ok((base, len)) = mem.read_u64_pair(iov.wrapping_add(i * 16)) else {
                return Err(err(Errno::EFAULT));
            };
            if (len as i64) < 0 {
                return Err(err(Errno::EINVAL));
            }
            v.segs_mut()[i as usize] = (base, len);
        }
        let mut total = 0u64;
        for seg in v.segs_mut() {
            if !access_ok(mem, seg.0, seg.1) {
                return Err(err(Errno::EFAULT));
            }
            seg.1 = seg.1.min(MAX_RW_COUNT - total);
            total += seg.1;
        }
        v.total = total;
        Ok(v)
    }

    fn segs_mut(&mut self) -> &mut [(u64, u64)] {
        if self.n > Self::FEW {
            &mut self.many
        } else {
            &mut self.few[..self.n]
        }
    }

    /// The segments, `(base, len)`.
    pub(super) fn segs(&self) -> &[(u64, u64)] {
        if self.n > Self::FEW {
            &self.many
        } else {
            &self.few[..self.n]
        }
    }

    /// The bytes they name in all, at most [`MAX_RW_COUNT`].
    pub(super) fn total(&self) -> u64 {
        self.total
    }

    /// The vector as the source of a write.
    pub(super) fn src<'a>(&'a self, mem: &'a GuestMemory) -> Src<'a> {
        Src::Vector {
            mem,
            segs: self.segs(),
            len: self.total,
        }
    }
}

/// The bytes of a write or a send, wherever they are.
#[derive(Clone, Copy)]
pub(super) enum Src<'a> {
    /// In the host already (a `splice`, a message the kernel made).
    Bytes(&'a [u8]),
    /// One buffer of the guest's (`write`, `sendto`).
    User {
        mem: &'a GuestMemory,
        base: u64,
        len: u64,
    },
    /// A vector of them (`writev`, `sendmsg`): [`IoVec::src`].
    Vector {
        mem: &'a GuestMemory,
        segs: &'a [(u64, u64)],
        len: u64,
    },
}

impl<'a> Src<'a> {
    /// `len` bytes of the guest's at `base`, cut at the most one call
    /// transfers.
    pub(super) fn user(mem: &'a GuestMemory, base: u64, len: u64) -> Self {
        Src::User {
            mem,
            base,
            len: len.min(MAX_RW_COUNT),
        }
    }

    /// How many bytes the call asks to transfer.
    pub(super) fn len(&self) -> u64 {
        match self {
            Src::Bytes(b) => b.len() as u64,
            Src::User { len, .. } | Src::Vector { len, .. } => *len,
        }
    }

    /// Fill `out` with the bytes from offset `off` on. `false` if some of
    /// them can't be read (or aren't in the source), `out` then holding
    /// anything.
    pub(super) fn read(&self, off: u64, out: &mut [u8]) -> bool {
        if out.is_empty() {
            return true;
        }
        match self {
            Src::Bytes(b) => {
                let Some(from) = usize::try_from(off)
                    .ok()
                    .and_then(|o| b.get(o..o.checked_add(out.len())?))
                else {
                    return false;
                };
                out.copy_from_slice(from);
                true
            }
            Src::User { mem, base, len } => {
                if off.checked_add(out.len() as u64).is_none_or(|e| e > *len) {
                    return false;
                }
                base.checked_add(off)
                    .is_some_and(|at| mem.read(at, out).is_ok())
            }
            Src::Vector { mem, segs, .. } => {
                let (mut skip, mut done) = (off, 0usize);
                for &(base, len) in *segs {
                    if skip >= len {
                        skip -= len;
                        continue;
                    }
                    let n = ((len - skip) as usize).min(out.len() - done);
                    let Some(at) = base.checked_add(skip) else {
                        return false;
                    };
                    if mem.read(at, &mut out[done..done + n]).is_err() {
                        return false;
                    }
                    done += n;
                    skip = 0;
                    if done == out.len() {
                        return true;
                    }
                }
                false
            }
        }
    }

    /// As [`Self::read`], but as far as the bytes can be read: how many of
    /// `out` were filled, a page of the guest's at a time once the whole
    /// doesn't read. What a write takes of a buffer whose tail is unmapped.
    pub(super) fn read_some(&self, off: u64, out: &mut [u8]) -> usize {
        if self.read(off, out) {
            return out.len();
        }
        let mut done = 0;
        while done < out.len() {
            // Up to the next page boundary of whichever segment this is in:
            // one byte at a time finds it without knowing the segment.
            let n = (out.len() - done).min(PAGE_SIZE as usize);
            if self.read(off + done as u64, &mut out[done..done + n]) {
                done += n;
                continue;
            }
            while done < out.len() && self.read(off + done as u64, &mut out[done..=done]) {
                done += 1;
            }
            break;
        }
        done
    }

    /// Append up to `n` bytes from offset `off` on to `queue`, straight from
    /// where they are: how many went in, fewer than `n` only where the
    /// source can't be read past them.
    pub(super) fn append(&self, off: u64, n: usize, queue: &mut VecDeque<u8>) -> usize {
        if n == 0 {
            return 0;
        }
        if let Src::Bytes(b) = self {
            let from = usize::try_from(off)
                .ok()
                .and_then(|o| b.get(o..o.checked_add(n)?));
            return match from {
                Some(from) => {
                    queue.extend(from);
                    n
                }
                None => 0,
            };
        }
        let old = queue.len();
        queue.resize(old + n, 0);
        let (a, b) = queue.as_mut_slices();
        let got = if old >= a.len() {
            self.read_some(off, &mut b[old - a.len()..])
        } else {
            let first = a.len() - old;
            let got = self.read_some(off, &mut a[old..]);
            if got == first {
                first + self.read_some(off + first as u64, b)
            } else {
                got
            }
        };
        queue.truncate(old + got);
        got
    }

    /// Up to `n` bytes from offset `off` on as one `Vec`, for a destination
    /// that keeps them (a datagram's payload): `None` if they can't all be
    /// read. The caller has bounded `n` by what the destination holds.
    pub(super) fn vec(&self, off: u64, n: usize) -> Option<Vec<u8>> {
        let mut v = Vec::new();
        v.try_reserve_exact(n).ok()?;
        v.resize(n, 0);
        self.read(off, &mut v).then_some(v)
    }

    /// Hand `f` the bytes from offset `off` on, up to `n` and up to
    /// [`PIECE`] of them: as many as can be read, staged on the stack when
    /// they are few. For a destination that takes a slice and says how much
    /// of it it took (a host stream, a host socket).
    pub(super) fn with<R>(&self, off: u64, n: usize, f: impl FnOnce(&[u8]) -> R) -> R {
        if let Src::Bytes(b) = self {
            let from = usize::try_from(off).ok().and_then(|o| b.get(o..));
            let from = from.unwrap_or(&[]);
            return f(&from[..n.min(from.len())]);
        }
        let n = n.min(PIECE);
        if n <= INLINE {
            let mut buf = [0u8; INLINE];
            let got = self.read_some(off, &mut buf[..n]);
            return f(&buf[..got]);
        }
        let mut buf = vec![0u8; n];
        let got = self.read_some(off, &mut buf);
        f(&buf[..got])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcpu::mem::Prot;

    const BASE: u64 = 0x10_0000;

    /// Three pages mapped at [`BASE`], a hole, then one more.
    fn mem() -> GuestMemory {
        let mut m = GuestMemory::with_default_layout(64 << 20);
        m.map(BASE, 3 * PAGE_SIZE, Prot::rw()).unwrap();
        m.map(BASE + 4 * PAGE_SIZE, PAGE_SIZE, Prot::rw()).unwrap();
        let bytes: Vec<u8> = (0..3 * PAGE_SIZE).map(|i| (i % 251) as u8).collect();
        m.write(BASE, &bytes).unwrap();
        m
    }

    fn pattern(from: u64, n: usize) -> Vec<u8> {
        (from..from + n as u64).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn a_buffer_is_read_piece_by_piece_and_as_far_as_it_is_mapped() {
        let m = mem();
        let src = Src::user(&m, BASE + 100, 4 * PAGE_SIZE);
        assert_eq!(src.len(), 4 * PAGE_SIZE);
        let mut out = [0u8; 300];
        assert!(src.read(5000, &mut out));
        assert_eq!(out[..], pattern(5100, 300)[..]);
        // Past the source's own length is not the source's, mapped or not.
        assert!(!Src::user(&m, BASE, 10).read(8, &mut out[..4]));
        // The tail that runs into the hole: what is mapped of it.
        let mut out = vec![0u8; 2 * PAGE_SIZE as usize];
        let at = 2 * PAGE_SIZE - 100 - 7;
        assert!(!src.read(at, &mut out));
        let got = src.read_some(at, &mut out);
        assert_eq!(got, PAGE_SIZE as usize + 7);
        assert_eq!(out[..got], pattern(at + 100, got)[..]);
        // And nothing of one that starts in it.
        assert_eq!(src.read_some(3 * PAGE_SIZE, &mut out), 0);
    }

    #[test]
    fn a_vector_reads_across_its_segments() {
        let m = mem();
        let segs = [(BASE + 10, 5), (0, 0), (BASE + 4000, 200), (BASE + 20, 3)];
        let src = Src::Vector {
            mem: &m,
            segs: &segs,
            len: 208,
        };
        let mut out = vec![0u8; 208];
        assert!(src.read(0, &mut out));
        let mut want = pattern(10, 5);
        want.extend(pattern(4000, 200));
        want.extend(pattern(20, 3));
        assert_eq!(out, want);
        let mut out = [0u8; 6];
        assert!(src.read(203, &mut out[..5]));
        assert_eq!(out[..5], want[203..208]);
        assert!(!src.read(203, &mut out), "past the end");
        // A segment in the hole ends the readable part where it starts.
        let segs = [(BASE, 16), (BASE + 3 * PAGE_SIZE, 16), (BASE, 16)];
        let src = Src::Vector {
            mem: &m,
            segs: &segs,
            len: 48,
        };
        let mut out = [0u8; 48];
        assert_eq!(src.read_some(0, &mut out), 16);
        assert_eq!(src.read_some(8, &mut out), 8);
    }

    #[test]
    fn append_puts_what_reads_on_the_queue_and_nothing_else() {
        let m = mem();
        let src = Src::user(&m, BASE, 4 * PAGE_SIZE);
        // A queue whose free space wraps around the end of its buffer.
        let mut q: VecDeque<u8> = VecDeque::with_capacity(64);
        q.extend([9u8; 40]);
        q.drain(..30);
        let cap = q.capacity();
        assert_eq!(src.append(3, cap - 10, &mut q), cap - 10);
        assert_eq!(q.len(), cap);
        let got: Vec<u8> = q.iter().copied().skip(10).collect();
        assert_eq!(got, pattern(3, cap - 10));
        // Into the hole: the queue grows by what was read.
        let before = q.len();
        let at = 3 * PAGE_SIZE - 50;
        assert_eq!(src.append(at, 500, &mut q), 50);
        assert_eq!(q.len(), before + 50);
        assert_eq!(src.append(3 * PAGE_SIZE, 500, &mut q), 0);
        assert_eq!(q.len(), before + 50);
        // Host bytes go in as they are.
        let mut q = VecDeque::new();
        assert_eq!(Src::Bytes(b"hello").append(1, 3, &mut q), 3);
        assert_eq!(q, b"ell".iter().copied().collect::<VecDeque<u8>>());
        assert_eq!(Src::Bytes(b"hello").append(3, 3, &mut q), 0);
    }

    #[test]
    fn with_stages_no_more_than_a_piece() {
        let m = mem();
        let src = Src::user(&m, BASE, 3 * PAGE_SIZE);
        assert_eq!(src.with(7, 100, <[u8]>::to_vec), pattern(7, 100));
        assert_eq!(src.with(7, 9000, <[u8]>::to_vec), pattern(7, 9000));
        // Short where the buffer ends being readable.
        let long = Src::user(&m, BASE, 1 << 30);
        assert_eq!(long.with(0, 1 << 30, <[u8]>::len), 3 * PAGE_SIZE as usize);
        let mut big = GuestMemory::with_default_layout(64 << 20);
        big.map(BASE, 1 << 30, Prot::rw()).unwrap();
        let huge = Src::user(&big, BASE, 1 << 30);
        assert_eq!(huge.with(0, 1 << 30, <[u8]>::len), PIECE);
        assert_eq!(Src::Bytes(b"abcdef").with(2, 3, <[u8]>::to_vec), b"cde");
        assert_eq!(Src::Bytes(b"abcdef").with(9, 3, <[u8]>::len), 0);
    }

    #[test]
    fn an_iovec_is_imported_as_linux_takes_it() {
        let mut m = mem();
        let at = BASE + 4 * PAGE_SIZE;
        let put = |m: &mut GuestMemory, segs: &[(u64, u64)]| {
            for (i, (b, l)) in segs.iter().enumerate() {
                m.write_u64(at + i as u64 * 16, *b).unwrap();
                m.write_u64(at + i as u64 * 16 + 8, *l).unwrap();
            }
        };
        put(&mut m, &[(BASE, 10), (0, 0), (BASE + 100, 20)]);
        let v = IoVec::import(&m, at, 3).unwrap();
        assert_eq!(v.segs(), [(BASE, 10), (0, 0), (BASE + 100, 20)]);
        assert_eq!(v.total(), 30);
        assert_eq!(v.src(&m).len(), 30);
        assert_eq!(IoVec::import(&m, at, 0).unwrap().total(), 0);
        // More segments than fit inline.
        let many: Vec<(u64, u64)> = (0..20).map(|i| (BASE + i, 2)).collect();
        put(&mut m, &many);
        let v = IoVec::import(&m, at, 20).unwrap();
        assert_eq!(v.segs(), many);
        assert_eq!(v.total(), 40);
        // The total is cut at the most one call transfers.
        put(&mut m, &[(BASE, MAX_RW_COUNT - 5), (BASE, 100), (BASE, 7)]);
        let v = IoVec::import(&m, at, 3).unwrap();
        assert_eq!(v.segs(), [(BASE, MAX_RW_COUNT - 5), (BASE, 5), (BASE, 0)]);
        assert_eq!(v.total(), MAX_RW_COUNT);
        // The errors, in Linux's order.
        assert_eq!(IoVec::import(&m, at, 1025).err(), Some(err(Errno::EINVAL)));
        put(&mut m, &[(BASE, 10), (BASE, 1 << 63)]);
        assert_eq!(IoVec::import(&m, at, 2).err(), Some(err(Errno::EINVAL)));
        put(&mut m, &[(u64::MAX - 4, 10), (BASE, 1 << 63)]);
        assert_eq!(IoVec::import(&m, at, 2).err(), Some(err(Errno::EINVAL)));
        put(&mut m, &[(u64::MAX - 4, 10), (BASE, 1)]);
        assert_eq!(IoVec::import(&m, at, 2).err(), Some(err(Errno::EFAULT)));
        put(&mut m, &[(1 << 62, 0)]);
        assert_eq!(IoVec::import(&m, at, 1).err(), Some(err(Errno::EFAULT)));
        // Unmapped is not out of range: that is found when it is copied.
        put(&mut m, &[(BASE + 3 * PAGE_SIZE, 10)]);
        assert_eq!(IoVec::import(&m, at, 1).unwrap().total(), 10);
        assert_eq!(
            IoVec::import(&m, BASE + 3 * PAGE_SIZE, 1).err(),
            Some(err(Errno::EFAULT))
        );
        assert_eq!(
            IoVec::import(&m, u64::MAX - 7, 2).err(),
            Some(err(Errno::EFAULT))
        );
    }
}
