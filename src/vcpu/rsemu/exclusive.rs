//! The global exclusive monitor AArch32 vcpus share: `LDREX`/`STREX` across
//! guest threads that run on different host threads at once.
//!
//! rsemu's A-profile core keeps the *local* monitor itself and asks a
//! [`GlobalMonitor`] about the rest at three points: a load-exclusive marks,
//! a store-exclusive checks (then stores), and every store reports itself
//! afterwards. rsemu's own `SharedMonitor` is built for the cores of one
//! machine, stepped in turn: its store-exclusive is a check followed — later,
//! outside any lock — by the store, so two cores on two host threads can both
//! pass the check on one granule and both store (a lost update: two threads
//! in one mutex), and its slots are claimed for good, where nixvm's threads
//! come and go. This one differs in both:
//!
//! - **A passing store-exclusive holds a lock until its store lands.** The
//!   check takes [`Exclusives::lock`]; the `observe_store` that follows the
//!   write — which clears every other vcpu's mark on the granule — releases
//!   it, so a second store-exclusive to the granule checks only after the
//!   first one's store has cleared its mark, and fails. If the store never
//!   happens (it faulted), the vcpu's run loop releases the lock when the run
//!   leaves the core ([`Port::settle`]). The window that remains is a
//!   *plain* store by another thread landing between a store-exclusive's
//!   check and its write: rsemu reports stores after they are made, so it
//!   cannot be closed from here, and guest code does not race plain stores
//!   against its own atomic updates of one word.
//! - **A mark is dropped when an exclusive store landed since the load.**
//!   rsemu's load-exclusive loads, *then* marks: a load that reads the old
//!   value, another vcpu's store-exclusive landing (clearing marks, but not
//!   this one yet), then the mark, would leave a stale mark whose
//!   store-exclusive passes and overwrites the other's update. So every
//!   landed exclusive store counts itself ([`Exclusives::stores`], before it
//!   clears marks), and a [`Port`] remembers the count at its last hook,
//!   which comes before its next load: a mark taken after the count moved
//!   is dropped (the store-exclusive fails and its loop retries, a spurious
//!   failure the architecture allows); one taken before is seen and cleared
//!   by the store.
//! - **Marks are by physical address.** The core's physical addresses are
//!   the guest's virtual ones (see `aarch32`), so each [`Port`] translates
//!   through its own vcpu's tables first: two processes sharing a page at
//!   different addresses see each other's stores.
//!
//! Slots are taken per vcpu and given back when it is dropped.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use rsemu::core::space::RequesterId;
use rsemu::cpu::arm::aprofile::monitor::GlobalMonitor;

use super::aarch32::Tables;

/// The Exclusives Reservation Granule: 32 bytes, rsemu's Cortex-A9 value.
const GRANULE: u64 = 32;

/// How many vcpus can hold marks at once. A vcpu past this many has no slot:
/// its store-exclusives answer to its local monitor alone (still serialized
/// by the lock), and its stores still clear the others' marks.
const SLOTS: usize = 512;

/// A slot's tag when nothing is marked.
const UNMARKED: u64 = u64::MAX;

/// The monitor of one VM's AArch32 vcpus. Shared by every vcpu of a backend
/// and by their forks.
#[derive(Debug)]
pub(super) struct Exclusives {
    slots: Box<[Slot]>,
    /// One past the highest slot ever taken: how far a store has to look.
    high: AtomicUsize,
    /// Held from a passing store-exclusive's check until its store lands: 0
    /// when free, else the holder's slot + 1 (or `SLOTS + 1` for a vcpu with
    /// no slot).
    lock: AtomicU64,
    /// How many exclusive stores have landed, counted before each clears
    /// the other marks.
    stores: AtomicU64,
}

#[derive(Debug)]
struct Slot {
    taken: AtomicBool,
    tag: AtomicU64,
}

impl Exclusives {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            slots: (0..SLOTS)
                .map(|_| Slot {
                    taken: AtomicBool::new(false),
                    tag: AtomicU64::new(UNMARKED),
                })
                .collect(),
            high: AtomicUsize::new(0),
            lock: AtomicU64::new(0),
            stores: AtomicU64::new(0),
        })
    }

    /// A free slot, taken.
    fn take(&self) -> Option<usize> {
        let i = self.slots.iter().position(|s| {
            s.taken
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        })?;
        self.slots[i].tag.store(UNMARKED, Ordering::Release);
        self.high.fetch_max(i + 1, Ordering::AcqRel);
        Some(i)
    }

    fn acquire(&self, who: u64) {
        let mut spins = 0u32;
        while self
            .lock
            .compare_exchange_weak(0, who, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    fn release(&self, who: u64) {
        let _ = self
            .lock
            .compare_exchange(who, 0, Ordering::Release, Ordering::Relaxed);
    }

    /// Whether any slot but `me` holds a mark.
    fn others_marked(&self, me: Option<usize>) -> bool {
        let high = self.high.load(Ordering::Acquire);
        self.slots[..high]
            .iter()
            .enumerate()
            .any(|(i, s)| Some(i) != me && s.tag.load(Ordering::SeqCst) != UNMARKED)
    }

    /// Clear every mark but `me`'s on the granules `[first, last]` touches.
    fn clear_others(&self, me: Option<usize>, first: u64, last: u64) {
        let high = self.high.load(Ordering::Acquire);
        for (i, s) in self.slots[..high].iter().enumerate() {
            if Some(i) == me {
                continue;
            }
            let tag = s.tag.load(Ordering::SeqCst);
            if tag != UNMARKED && (tag == first || tag == last) {
                let _ = s
                    .tag
                    .compare_exchange(tag, UNMARKED, Ordering::AcqRel, Ordering::Relaxed);
            }
        }
    }
}

/// One vcpu's view of the [`Exclusives`]: what its core is attached to.
#[derive(Debug)]
pub(super) struct Port {
    ex: Arc<Exclusives>,
    slot: Option<usize>,
    /// Its vcpu's tables, to turn the core's addresses into physical ones.
    tables: Arc<Tables>,
    /// Bytes of a passing store-exclusive still to be stored, while this
    /// port holds the lock.
    pending: AtomicU32,
    /// [`Exclusives::stores`] at this port's last hook (before the core's
    /// next load-exclusive loads).
    seen: AtomicU64,
}

impl Port {
    pub(super) fn new(ex: Arc<Exclusives>, tables: Arc<Tables>) -> Self {
        let slot = ex.take();
        let seen = AtomicU64::new(ex.stores.load(Ordering::SeqCst));
        Self {
            ex,
            slot,
            tables,
            pending: AtomicU32::new(0),
            seen,
        }
    }

    /// The monitor this port is a slot of.
    pub(super) fn exclusives(&self) -> &Arc<Exclusives> {
        &self.ex
    }

    fn who(&self) -> u64 {
        self.slot.map_or(SLOTS as u64 + 1, |s| s as u64 + 1)
    }

    /// The physical granule of the core's address `pa`, if it is mapped.
    fn granule(&self, pa: u64) -> Option<u64> {
        let phys = self.tables.resolve(pa as u32)?;
        Some(phys & !(GRANULE - 1))
    }

    /// The run left the core: drop a lock a store-exclusive whose store never
    /// landed (it faulted) still holds.
    pub(super) fn settle(&self) {
        if self.pending.swap(0, Ordering::Relaxed) != 0 {
            self.ex.release(self.who());
        }
    }

    /// Clear this vcpu's mark, as Linux's `clrex` on every exception return
    /// does: a store-exclusive after a syscall, a fault or a preemption fails
    /// and its loop retries.
    pub(super) fn clear(&self) {
        if let Some(slot) = self.slot {
            self.ex.slots[slot].tag.store(UNMARKED, Ordering::Release);
        }
        self.see();
    }

    /// Note the exclusive stores landed so far.
    fn see(&self) -> u64 {
        let now = self.ex.stores.load(Ordering::SeqCst);
        self.seen.store(now, Ordering::Relaxed);
        now
    }

    fn tag(&self) -> Option<&AtomicU64> {
        self.slot.map(|s| &self.ex.slots[s].tag)
    }
}

impl Drop for Port {
    fn drop(&mut self) {
        self.settle();
        if let Some(slot) = self.slot {
            let s = &self.ex.slots[slot];
            s.tag.store(UNMARKED, Ordering::Release);
            s.taken.store(false, Ordering::Release);
        }
    }
}

impl GlobalMonitor for Port {
    fn mark(&self, _requester: RequesterId, pa: u64, _size: u32) {
        if let Some(tag) = self.tag() {
            let seen = self.seen.load(Ordering::Relaxed);
            tag.store(self.granule(pa).unwrap_or(UNMARKED), Ordering::SeqCst);
            // An exclusive store landed since the last hook, perhaps after
            // the core's load: its value may be stale. (A store counted after
            // this check sees the mark and clears it.)
            if self.see() != seen {
                tag.store(UNMARKED, Ordering::SeqCst);
            }
        }
    }

    fn store_exclusive(&self, _requester: RequesterId, pa: u64, size: u32) -> bool {
        let who = self.who();
        self.ex.acquire(who);
        let passed = match (self.tag(), self.granule(pa)) {
            (Some(tag), Some(granule)) => tag.swap(UNMARKED, Ordering::AcqRel) == granule,
            (Some(tag), None) => {
                tag.store(UNMARKED, Ordering::Release);
                false
            }
            // No slot: the local monitor (which passed) decides.
            (None, _) => true,
        };
        if passed {
            // Held until the store's `observe_store`.
            self.pending.store(size.max(1), Ordering::Relaxed);
        } else {
            self.ex.release(who);
        }
        self.see();
        passed
    }

    fn observe_store(&self, _requester: RequesterId, pa: u64, size: u32) {
        let pending = self.pending.load(Ordering::Relaxed);
        if pending != 0 {
            // A store-exclusive's store landed: counted before the marks are
            // read, so a mark this misses sees the count move. Not this
            // port's own next mark, unless others' stores counted too.
            let before = self.ex.stores.fetch_add(1, Ordering::SeqCst);
            let _ = self.seen.compare_exchange(
                before,
                before + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
        if self.ex.others_marked(self.slot) {
            let first = self.tables.resolve(pa as u32);
            let last = self
                .tables
                .resolve((pa + u64::from(size.max(1)) - 1) as u32);
            if let (Some(first), Some(last)) = (first, last) {
                self.ex
                    .clear_others(self.slot, first & !(GRANULE - 1), last & !(GRANULE - 1));
            }
        }
        if pending != 0 {
            let left = pending.saturating_sub(size);
            self.pending.store(left, Ordering::Relaxed);
            if left == 0 {
                self.ex.release(self.who());
            }
        }
    }
}
