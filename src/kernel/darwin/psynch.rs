//! `psynch` condition variables: the kernel half of libpthread's
//! `pthread_cond_*` (`psynch_cvwait`, `psynch_cvsignal`, `psynch_cvbroad`,
//! `psynch_cvclrprepost`).
//!
//! A condition variable keeps three sequence words in user memory, in units
//! of `PTHRW_INC` (0x100): `L`, the waiters that have come (each waiter's own
//! `L` is its place in line), `U`, the wake-ups handed out (a signal moves it
//! one past the waiters already gone, a broadcast up to `L`), and `S`, the
//! waiters that have gone again — each returning waiter adds its
//! `PTHRW_INC` to `S` itself, from what the kernel returns (or, after a
//! timeout or an interruption, on its own). The kernel's part is to block a
//! waiter until a wake-up covers its place: here it keeps, per condition
//! variable, the highest `U` the signals and broadcasts made, and a waiter
//! whose place is at or below it goes (one that came after its wake-up was
//! handed out — a "prepost" to XNU — goes at once). The rest park
//! ([`super::wait`]) and look again when woken.
//!
//! libpthread's mutexes on this macOS are `ulock`-based (they reach the
//! kernel as `ulock_wait`/`ulock_wake`), so `psynch_cvwait` names no mutex
//! to drop and the `psynch_mutex*` calls aren't used; read/write locks'
//! `psynch_rw_*` aren't there yet.

use std::collections::HashMap;

use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::errno::Errno;
use crate::kernel::futex::FutexKey;

/// `PTHRW_INC`: one waiter, in the sequence words.
const INC: u32 = 0x100;
/// `PTHRW_COUNT_MASK`: the count bits of a sequence word.
const COUNT: u32 = 0xffff_ff00;

/// The process's condition variables the kernel has seen.
#[derive(Debug, Default)]
pub(super) struct Cvs {
    by_addr: HashMap<u64, Cv>,
}

#[derive(Debug)]
struct Cv {
    /// The highest `U` signals and broadcasts made: waiters at or below it
    /// may go.
    u: u32,
    /// Where its waiters park.
    chan: FutexKey,
}

/// `a` is at or before `b`, in sequence order (wrapping).
fn seq_le(a: u32, b: u32) -> bool {
    (b & COUNT).wrapping_sub(a & COUNT) as i32 >= 0
}

/// The later of two sequence values.
fn seq_max(a: u32, b: u32) -> u32 {
    if seq_le(a, b) { b } else { a }
}

impl Cvs {
    fn get(&mut self, addr: u64) -> &mut Cv {
        self.by_addr.entry(addr).or_insert_with(|| Cv {
            u: 0,
            chan: super::wait::channel(),
        })
    }
}

impl Kernel {
    /// `psynch_cvwait(cv, cvlsgen, cvugen, mutex, mugen, flags, sec, nsec)`:
    /// `PTHRW_INC` for `S` once a wake-up covers the waiter.
    pub(super) fn darwin_cvwait(&self, cx: &mut ServiceCtx, a: [u64; 8]) -> Call {
        let Some(state) = cx
            .cur
            .darwin
            .as_ref()
            .map(|d| std::sync::Arc::clone(&d.state))
        else {
            return Call::fail(Errno::EINVAL);
        };
        if a[3] != 0 {
            // A psynch mutex to drop: libpthread's mutexes here are ulocks.
            self.note_unsupported("Darwin psynch_cvwait with a psynch mutex", 0);
        }
        let place = a[1] as u32 & COUNT;
        let ns = a[6]
            .saturating_mul(1_000_000_000)
            .saturating_add(a[7] & 0xffff_ffff);
        let deadline = Self::darwin_deadline(cx, (ns != 0).then_some(ns));
        let mut st = state.lock().unwrap();
        let cv = st.cvs.get(a[0]);
        if seq_le(place, cv.u) {
            Self::darwin_unpark(cx);
            return Call::done(i64::from(INC), Post::Bsd);
        }
        if Self::darwin_expired(deadline) {
            Self::darwin_unpark(cx);
            return Call::fail(Errno::ETIMEDOUT);
        }
        let chan = cv.chan;
        drop(st);
        Self::darwin_park(cx, chan);
        Call::done(0, Post::Bsd)
    }

    /// `psynch_cvsignal(cv, cvlsgen, cvugen, thread, mugen, mutex, flags)`
    /// and `psynch_cvbroad(cv, cvlsgen, cvudgen, flags, mutex, mugen,
    /// tid)`: hand out the wake-up(s), wake the waiters to look.
    pub(super) fn darwin_cvsignal(&self, cx: &ServiceCtx, a: [u64; 8], all: bool) -> Call {
        let Some(state) = cx
            .cur
            .darwin
            .as_ref()
            .map(|d| std::sync::Arc::clone(&d.state))
        else {
            return Call::fail(Errno::EINVAL);
        };
        let (l, s) = (a[1] as u32 & COUNT, (a[1] >> 32) as u32 & COUNT);
        // The U the caller started from (a broadcast's is the high word).
        let u = if all {
            (a[2] >> 32) as u32
        } else {
            a[2] as u32
        } & COUNT;
        let new_u = if all {
            l
        } else if !seq_le(s, u) {
            // U behind S (waiters timed out): one past those gone.
            s.wrapping_add(INC)
        } else {
            u.wrapping_add(INC)
        };
        let chan = {
            let mut st = state.lock().unwrap();
            let cv = st.cvs.get(a[0]);
            cv.u = seq_max(cv.u, new_u);
            cv.chan
        };
        self.darwin_wake(chan, i64::from(i32::MAX));
        Call::done(0, Post::Bsd)
    }

    /// `psynch_cvclrprepost(cv, cvgen, cvugen, cvsgen, prepocnt, preposeq,
    /// flags)`: every waiter has gone (`L` = `S`): forget the variable, so
    /// one made again at its address starts afresh.
    #[allow(clippy::unused_self)]
    pub(super) fn darwin_cvclrprepost(&self, cx: &ServiceCtx, a: [u64; 8]) -> Call {
        if let Some(d) = cx.cur.darwin.as_ref() {
            let mut st = d.state.lock().unwrap();
            let gone = st.cvs.by_addr.get(&a[0]).is_some_and(|cv| {
                let l = a[1] as u32 & COUNT;
                seq_le(l, cv.u)
            });
            if gone {
                st.cvs.by_addr.remove(&a[0]);
            }
        }
        Call::done(0, Post::Bsd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequences_compare_across_the_wrap() {
        assert!(seq_le(0x100, 0x200));
        assert!(seq_le(0x200, 0x200));
        assert!(!seq_le(0x300, 0x200));
        assert!(seq_le(0xffff_ff00, 0x100));
        assert_eq!(seq_max(0xffff_ff00, 0x100), 0x100);
        // The bits below the count don't matter.
        assert!(seq_le(0x101, 0x100));
    }
}
