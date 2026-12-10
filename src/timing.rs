//! `NIXVM_TIMING=1`: where a run's host-side time goes, on stderr.
//!
//! Phases ([`Phase`]) print their own wall time when they end; counters
//! ([`Counter`]) add up the time of many small operations (a package file's
//! reads, say) and print with [`report`]. Off, a phase or a counter costs one
//! relaxed atomic load. Times come from [`crate::clock`], so this is safe on
//! every target (wasm32 included).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Whether `NIXVM_TIMING` is set (to anything but `0` or empty).
#[must_use]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("NIXVM_TIMING").is_ok_and(|v| !v.is_empty() && v != "0"))
}

fn now() -> Duration {
    crate::clock::now_monotonic()
}

/// The time of the first timing call, which the `at` column counts from.
fn origin() -> Duration {
    static T0: OnceLock<Duration> = OnceLock::new();
    *T0.get_or_init(now)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// A phase of a run: prints its wall time when dropped (or [`Phase::end`]ed).
#[derive(Debug)]
#[must_use = "a phase is timed until it is dropped"]
pub struct Phase {
    name: &'static str,
    start: Option<Duration>,
}

impl Phase {
    /// Start timing `name`.
    pub fn start(name: &'static str) -> Self {
        let start = enabled().then(|| {
            origin();
            now()
        });
        Self { name, start }
    }

    /// End the phase now.
    pub fn end(self) {}
}

impl Drop for Phase {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let t = now();
            // one write: stderr is unbuffered
            let line = format!(
                "nixvm: timing: {:<24} {:8.2} ms  (ends at {:.2} ms)\n",
                self.name,
                ms(t.saturating_sub(start)),
                ms(t.saturating_sub(origin())),
            );
            eprint!("{line}");
        }
    }
}

/// Print a one-line note (`nixvm: timing: <what>`) when timing is on: what a
/// run chose that bears on its time (the CPU backend, say).
pub fn note(what: &str) {
    if enabled() {
        let line = format!("nixvm: timing: {what}\n");
        eprint!("{line}");
    }
}

/// The time and count of many small operations.
#[derive(Debug)]
pub struct Counter {
    name: &'static str,
    nanos: AtomicU64,
    count: AtomicU64,
}

/// The counters [`report`] prints.
pub mod counters {
    use super::Counter;

    /// `/pkg/main` name lookups that resolved a package (index, open).
    pub static PKG_LOOKUP: Counter = Counter::new("pkg lookup");
    /// `/pkg/main` stats (memoized ones excluded).
    pub static PKG_STAT: Counter = Counter::new("pkg stat");
    /// `/pkg/main` reads through `read()`.
    pub static PKG_READ: Counter = Counter::new("pkg read");
    /// `/pkg/main` reads for the page cache (`mmap`), from the file.
    pub static PKG_PAGE_READ: Counter = Counter::new("pkg page read");
    /// `/pkg/main` reads for the page cache served by the read-ahead (or
    /// looked for there: a miss counts here and in [`PKG_PAGE_READ`]).
    pub static PKG_PAGE_AHEAD: Counter = Counter::new("pkg page read-ahead");
    /// `/pkg/main` directory listings and link reads.
    pub static PKG_OTHER: Counter = Counter::new("pkg readdir/readlink");
    /// `/pkg/main` read-ahead of mapped files, on worker threads (the time
    /// adds up across them).
    pub static PKG_AHEAD: Counter = Counter::new("pkg read-ahead (workers)");

    pub(super) static ALL: [&Counter; 7] = [
        &PKG_LOOKUP,
        &PKG_STAT,
        &PKG_READ,
        &PKG_PAGE_READ,
        &PKG_PAGE_AHEAD,
        &PKG_OTHER,
        &PKG_AHEAD,
    ];
}

impl Counter {
    const fn new(name: &'static str) -> Self {
        Self {
            name,
            nanos: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    /// Run `f`, adding its time to the counter.
    pub fn time<T>(&self, f: impl FnOnce() -> T) -> T {
        if !enabled() {
            return f();
        }
        let start = now();
        let r = f();
        let d = now().saturating_sub(start);
        self.nanos.fetch_add(
            u64::try_from(d.as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.count.fetch_add(1, Ordering::Relaxed);
        r
    }
}

/// Print the counters that counted anything.
pub fn report() {
    if !enabled() {
        return;
    }
    for c in counters::ALL {
        let n = c.count.load(Ordering::Relaxed);
        if n > 0 {
            let t = Duration::from_nanos(c.nanos.load(Ordering::Relaxed));
            let line = format!(
                "nixvm: timing: {:<24} {:8.2} ms  ({n} calls)\n",
                c.name,
                ms(t)
            );
            eprint!("{line}");
        }
    }
}
