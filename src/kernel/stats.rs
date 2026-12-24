//! `NIXVM_SYSCALL_STATS=1`: where a run's guest-side time goes.
//!
//! With the switch on, every syscall is counted and timed (host time spent
//! servicing it, by raw number), and so are the guest's page faults by how
//! they were resolved, the reads of file pages that faults and mappings
//! pull in, the time the vcpu spent running guest code, and a few other
//! kernel-side costs. When the machine's first process exits, [`report`]
//! prints the tables to stderr, sorted by time, and clears them for the
//! next run in the same process.
//!
//! Off (the default), every hook is one relaxed atomic load and a branch:
//! nothing is timed or counted. The clock is [`crate::clock`]'s (never
//! `std::time::Instant`, which panics on wasm32).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use crate::abi::Arch;

static ON: AtomicBool = AtomicBool::new(false);

/// Raw syscall numbers tracked one by one; larger ones share the last slot.
const SLOTS: usize = 1024;

/// A count and the host nanoseconds it took.
struct Cell {
    n: AtomicU64,
    ns: AtomicU64,
}

impl Cell {
    const fn new() -> Self {
        Self {
            n: AtomicU64::new(0),
            ns: AtomicU64::new(0),
        }
    }
    fn add(&self, ns: u64) {
        self.n.fetch_add(1, Relaxed);
        self.ns.fetch_add(ns, Relaxed);
    }
    fn take(&self) -> (u64, u64) {
        (self.n.swap(0, Relaxed), self.ns.swap(0, Relaxed))
    }
}

static SYSCALLS: [Cell; SLOTS] = [const { Cell::new() }; SLOTS];

/// What a guest exit or kernel-side event was, for the non-syscall table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Event {
    /// A page fault resolved by mapping a page of a file.
    FaultFile,
    /// A page fault resolved by backing an anonymous page.
    FaultDemand,
    /// A write fault resolved by copying a copy-on-write page.
    FaultCow,
    /// Any other page fault (a stale permission, stack growth, a signal).
    FaultOther,
    /// A run of a file's pages (a SquashFS block, for a package file) read
    /// from its [`PageSource`](crate::fs::PageSource) as a fault, a kernel
    /// copy or a `read` asked for one of them (bytes in [`Bytes::SourceRead`]).
    SourceRead,
    /// A file's pages filled from its backend before mapping it (eagerly).
    FileFill,
    /// Time the vcpu ran guest code (and the backend's own exit handling).
    GuestRun,
    /// An address space copied for a `fork`.
    ForkCopy,
    /// A process's other threads called out of the guest on their CPUs, for
    /// a mapping one of them takes away (a TLB shootdown).
    Shootdown,
}

const EVENTS: usize = 9;
const EVENT_NAMES: [&str; EVENTS] = [
    "fault:file",
    "fault:anon",
    "fault:cow",
    "fault:other",
    "file:source-read",
    "file:eager-fill",
    "guest:run",
    "fork:copy-mm",
    "tlb:shootdown",
];

static EVENTS_T: [Cell; EVENTS] = [const { Cell::new() }; EVENTS];

/// Byte counters.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Bytes {
    /// Read from page sources into the page cache.
    SourceRead,
    /// Read from backends to fill a file's pages before mapping it.
    FileFill,
    /// Pages of a file nothing mapped any more, kept and used again.
    Kept,
}

const BYTES: usize = 3;
const BYTE_NAMES: [&str; BYTES] = ["file:source-read", "file:eager-fill", "file:kept-reused"];
static BYTES_T: [AtomicU64; BYTES] = [const { AtomicU64::new(0) }; BYTES];

/// Turn the counters on if `NIXVM_SYSCALL_STATS` is set (called once per
/// kernel).
pub fn init() {
    if crate::env::is_set("NIXVM_SYSCALL_STATS") {
        ON.store(true, Relaxed);
    }
}

/// Whether stats are being kept.
#[inline]
pub fn on() -> bool {
    ON.load(Relaxed)
}

/// The clock reading to time something from, when stats are on.
#[inline]
pub fn start() -> Option<u64> {
    on().then(now)
}

fn now() -> u64 {
    u64::try_from(crate::clock::now_monotonic().as_nanos()).unwrap_or(u64::MAX)
}

/// Count syscall `raw`, which took the time since `t0`.
#[inline]
pub fn syscall(raw: u64, t0: Option<u64>) {
    if let Some(t0) = t0 {
        let slot = usize::try_from(raw).map_or(SLOTS - 1, |r| r.min(SLOTS - 1));
        SYSCALLS[slot].add(now().saturating_sub(t0));
    }
}

/// Count `ev`, which took the time since `t0`.
#[inline]
pub fn event(ev: Event, t0: Option<u64>) {
    if let Some(t0) = t0 {
        EVENTS_T[ev as usize].add(now().saturating_sub(t0));
    }
}

/// Add `n` bytes to counter `b`.
#[inline]
pub fn bytes(b: Bytes, n: u64) {
    if on() {
        BYTES_T[b as usize].fetch_add(n, Relaxed);
    }
}

#[allow(clippy::cast_precision_loss)]
fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

/// Print the tables to stderr and clear them (if stats are on).
#[allow(clippy::cast_precision_loss)]
pub fn report(arch: Arch) {
    use std::fmt::Write as _;
    if !on() {
        return;
    }
    let mut rows: Vec<(String, u64, u64)> = SYSCALLS
        .iter()
        .enumerate()
        .filter_map(|(raw, c)| {
            let (n, ns) = c.take();
            (n > 0).then(|| {
                let name = format!("{:?}", crate::abi::arch::decode(arch, raw as u64));
                (name, n, ns)
            })
        })
        .collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.2));
    let (total_n, total_ns) = rows.iter().fold((0, 0), |(a, b), r| (a + r.1, b + r.2));
    let mut out = String::new();
    let _ = writeln!(
        out,
        "[stats] syscalls: {total_n} calls, {:.2} ms host time",
        ms(total_ns)
    );
    let _ = writeln!(
        out,
        "[stats] {:<22} {:>8} {:>10} {:>9}",
        "syscall", "calls", "ms", "us/call"
    );
    for (name, n, ns) in &rows {
        let _ = writeln!(
            out,
            "[stats] {name:<22} {n:>8} {:>10.2} {:>9.1}",
            ms(*ns),
            *ns as f64 / 1e3 / *n as f64
        );
    }
    let _ = writeln!(
        out,
        "[stats] {:<22} {:>8} {:>10} {:>9}",
        "event", "count", "ms", "us/each"
    );
    for (i, c) in EVENTS_T.iter().enumerate() {
        let (n, ns) = c.take();
        if n > 0 {
            let _ = writeln!(
                out,
                "[stats] {:<22} {n:>8} {:>10.2} {:>9.1}",
                EVENT_NAMES[i],
                ms(ns),
                ns as f64 / 1e3 / n as f64
            );
        }
    }
    for (i, b) in BYTES_T.iter().enumerate() {
        let n = b.swap(0, Relaxed);
        if n > 0 {
            let _ = writeln!(out, "[stats] bytes {:<16} {n:>12}", BYTE_NAMES[i]);
        }
    }
    eprint!("{out}");
}
