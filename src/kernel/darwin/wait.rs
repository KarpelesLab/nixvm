//! Waits that really block: a Darwin call that has to wait (a semaphore at
//! zero, an idle workqueue thread, a receive with nothing queued) parks its
//! thread the way a Linux `futex` wait does — on a [`FutexKey`], re-trapping
//! the call when woken (or at its deadline, or at the schedulers' periodic
//! re-check) — so the schedulers, SMP, signals and exit treat it as any
//! other blocked task. Each re-run looks at its condition again, which also
//! covers a wake that raced ahead of the park.
//!
//! A wait on a guest word (`ulock`) is keyed as a futex on it is; a wait on a
//! kernel object (a semaphore, a workqueue) gets a *channel*: a key no
//! guest word has ([`channel`]).

use std::sync::atomic::{AtomicU64, Ordering};

use super::{Kernel, ServiceCtx};
use crate::kernel::futex::FutexKey;
use crate::kernel::poll;

/// Channel keys live above every physical address.
const CHANNEL_BASE: u64 = 0xc0de_0000_0000_0000;

/// A fresh wait channel.
pub(super) fn channel() -> FutexKey {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    FutexKey::Shared(CHANNEL_BASE | NEXT.fetch_add(1, Ordering::Relaxed))
}

impl Kernel {
    /// The caller's wait deadline (in [`poll::now_ns`] time): `ns` from the
    /// wait's first run, kept across its re-runs (`None`: no timeout).
    pub(super) fn darwin_deadline(cx: &mut ServiceCtx, ns: Option<u64>) -> Option<u128> {
        let ns = ns?;
        Some(
            *cx.cur
                .wake_deadline
                .get_or_insert_with(|| poll::now_ns() + u128::from(ns)),
        )
    }

    /// An absolute deadline in `mach_absolute_time` units (nanoseconds of
    /// the monotonic clock), as a wait deadline.
    pub(super) fn darwin_deadline_at(cx: &mut ServiceCtx, abs: u64) -> u128 {
        let now = crate::clock::now_monotonic().as_nanos() as u64;
        Self::darwin_deadline(cx, Some(abs.saturating_sub(now))).unwrap_or_default()
    }

    /// Whether the caller's wait is past `deadline`.
    pub(super) fn darwin_expired(deadline: Option<u128>) -> bool {
        deadline.is_some_and(|d| poll::now_ns() >= d)
    }

    /// Park the caller on `key` (its call runs again when woken, at its
    /// deadline, or when the scheduler has parked tasks look again).
    pub(super) fn darwin_park(cx: &mut ServiceCtx, key: FutexKey) {
        cx.cur.futex_wait = Some(key);
        cx.cur.futex_bitset = u32::MAX;
        cx.cur.futex_woken = false;
        cx.block = true;
    }

    /// The caller's wait is over (it returns now).
    pub(super) fn darwin_unpark(cx: &mut ServiceCtx) {
        cx.cur.futex_wait = None;
        cx.cur.futex_woken = false;
    }

    /// Wake up to `n` threads parked on `key`: how many were.
    pub(super) fn darwin_wake(&self, key: FutexKey, n: i64) -> i64 {
        let mut sh = self.shared.lock().unwrap();
        Self::futex_wake_key(&mut sh, key, n, u32::MAX)
    }

    /// How many threads are parked on `key` (the caller not counted).
    pub(super) fn darwin_waiters(&self, key: FutexKey) -> usize {
        let sh = self.shared.lock().unwrap();
        sh.procs
            .iter()
            .flatten()
            .filter(|p| p.info.futex_wait == Some(key) && !p.info.futex_woken)
            .count()
    }
}
