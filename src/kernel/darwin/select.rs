//! `select` and `poll`: waiting on descriptors, as the Linux calls they
//! amount to (`pselect6`, `ppoll`) — what `script`, an editor and a shell
//! reading a terminal wait in.
//!
//! The sets and the `pollfd`s go through the scratch area. Darwin's
//! `fd_set` is words of 32 bits where Linux's are of 64: the bits are in
//! the same places, but Linux reads and writes whole 64-bit words, which a
//! set sized for exactly `nd` descriptors may not have. And `poll`'s
//! `POLLWRBAND` is another bit; the vnode events only Darwin has
//! (`POLLEXTEND`, `POLLATTRIB`, `POLLNLINK`, `POLLWRITE`) never happen
//! here and are counted as unsupported.

use super::files::{After, SCRATCH_AUX};
use super::{Call, Kernel, Post, SCRATCH_BIG, SCRATCH_LEN, ServiceCtx};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::vcpu::{GuestMemory, Vcpu};

/// The room each of `select`'s three sets has in the scratch area.
pub(super) const SET_ROOM: u64 = 0x400;
/// Darwin's `POLLWRBAND` (Linux's is 0x200) and its vnode events.
const D_POLLWRBAND: u16 = 0x100;
const D_VNODE_EVENTS: u16 = 0x1e00;
const L_POLLWRBAND: u16 = 0x200;

/// `poll` events, Darwin's as Linux's: the low eight bits are the same.
const fn events_to_linux(d: u16) -> u16 {
    (d & 0xff)
        | if d & D_POLLWRBAND != 0 {
            L_POLLWRBAND
        } else {
            0
        }
}

/// And back.
pub(super) const fn events_from_linux(l: u16) -> u16 {
    (l & 0xff)
        | if l & L_POLLWRBAND != 0 {
            D_POLLWRBAND
        } else {
            0
        }
}

/// A Darwin `struct timeval` (seconds, 32 bits of microseconds) at `at` as
/// a `timespec`: `None` if it can't be read, `Err` if it isn't a time.
fn timeval(mem: &GuestMemory, at: u64) -> Option<Result<[u8; 16], Errno>> {
    let raw = mem.read_vec(at, 16).ok()?;
    let sec = i64::from_le_bytes(raw[..8].try_into().unwrap());
    let usec = i32::from_le_bytes(raw[8..12].try_into().unwrap());
    if sec < 0 || !(0..1_000_000).contains(&usec) {
        return Some(Err(Errno::EINVAL));
    }
    let mut ts = [0u8; 16];
    ts[..8].copy_from_slice(&sec.to_le_bytes());
    ts[8..].copy_from_slice(&(i64::from(usec) * 1000).to_le_bytes());
    Some(Ok(ts))
}

impl Kernel {
    /// `select(nd, in, ou, ex, tv)`.
    pub(super) fn darwin_select(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let nd = a[0] as i32;
        // Darwin's sets are read 32 bits at a time.
        let bytes = (nd.max(0) as u64).div_ceil(32) * 4;
        if nd < 0 || bytes > SET_ROOM - 8 {
            return Call::fail(Errno::EINVAL);
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let base = s + SCRATCH_BIG;
        let mut sets = [0u64; 3];
        for (i, set) in sets.iter_mut().enumerate() {
            let user = a[1 + i];
            if user == 0 {
                continue;
            }
            let Ok(mut bits) = mem.read_vec(user, bytes as usize) else {
                return Call::fail(Errno::EFAULT);
            };
            bits.resize(bits.len().div_ceil(8) * 8, 0);
            *set = base + i as u64 * SET_ROOM;
            if mem.write(*set, &bits).is_err() {
                return Call::fail(Errno::EFAULT);
            }
        }
        let ts = if a[4] == 0 {
            0
        } else {
            match timeval(mem, a[4]) {
                None => return Call::fail(Errno::EFAULT),
                Some(Err(e)) => return Call::fail(e),
                Some(Ok(ts)) => {
                    if mem.write(s + SCRATCH_AUX, &ts).is_err() {
                        return Call::fail(Errno::EFAULT);
                    }
                    s + SCRATCH_AUX
                }
            }
        };
        Call::linux(
            Sysno::Pselect6,
            [a[0], sets[0], sets[1], sets[2], ts, 0],
            Post::After(After::Select {
                user: [a[1], a[2], a[3]],
                scratch: base,
                bytes,
            }),
        )
    }

    /// `poll(fds, nfds, timeout_ms)`.
    pub(super) fn darwin_poll(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let n = a[1] & 0xffff_ffff;
        if n > (SCRATCH_LEN - SCRATCH_BIG) / 8 {
            return Call::fail(Errno::EINVAL);
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let Ok(mut fds) = mem.read_vec(a[0], n as usize * 8) else {
            return Call::fail(Errno::EFAULT);
        };
        for pfd in fds.chunks_mut(8) {
            let events = u16::from_le_bytes([pfd[4], pfd[5]]);
            if events & D_VNODE_EVENTS != 0 {
                self.note_unsupported("Darwin poll events", u64::from(events & D_VNODE_EVENTS));
            }
            pfd[4..6].copy_from_slice(&events_to_linux(events).to_le_bytes());
        }
        let base = s + SCRATCH_BIG;
        if mem.write(base, &fds).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        // A negative timeout waits for good.
        let ms = a[2] as i32;
        let ts = if ms < 0 {
            0
        } else {
            let mut ts = [0u8; 16];
            ts[..8].copy_from_slice(&i64::from(ms / 1000).to_le_bytes());
            ts[8..].copy_from_slice(&(i64::from(ms % 1000) * 1_000_000).to_le_bytes());
            if mem.write(s + SCRATCH_AUX, &ts).is_err() {
                return Call::fail(Errno::EFAULT);
            }
            s + SCRATCH_AUX
        };
        Call::linux(
            Sysno::Ppoll,
            [base, n, ts, 0, 8, 0],
            Post::After(After::Poll {
                user: a[0],
                scratch: base,
                n,
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_events_keep_their_meaning() {
        // POLLIN|POLLOUT|POLLHUP are the same bits; POLLWRBAND moves.
        assert_eq!(events_to_linux(0x1 | 0x4 | 0x10), 0x15);
        assert_eq!(events_to_linux(0x100), 0x200);
        assert_eq!(events_from_linux(0x200 | 0x8), 0x108);
        // The vnode events have no Linux bit.
        assert_eq!(events_to_linux(0x1e00), 0);
    }
}
