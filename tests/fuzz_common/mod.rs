//! What the fuzzers in `tests/fuzz_*.rs` share: a seeded generator that can
//! also read its choices from a byte string (so a coverage-guided engine can
//! drive the same structure-aware generators, see `fuzz/`), the run budget
//! (`NIXVM_FUZZ_SECS`, `NIXVM_FUZZ_SEED`, `NIXVM_FUZZ_CASES`), byte mutators
//! and a minimizer, and the three things a host must not do on hostile input
//! besides panic: allocate by an untrusted number ([`CapAlloc`]), hang (the
//! watchdog behind [`arm`]), or overflow its stack on nested input (each
//! fuzzer runs on a thread with a small stack, [`on_small_stack`]).
//!
//! Every fuzzer is deterministic for a seed. A failure prints the seed of the
//! failing case and a minimized reproducer to paste into a regression test.

// Test scaffolding: not every fuzzer uses all of it, and the generators read
// better as flat tables than as what these style lints would make of them.
#![allow(
    dead_code,
    clippy::must_use_candidate,
    clippy::format_push_string,
    clippy::match_bool,
    clippy::single_match_else,
    clippy::cast_precision_loss,
    clippy::match_same_arms
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, Instant};

pub mod cbor;
pub mod devgen;
pub mod machine;
pub mod sysgen;
pub mod wlgen;

// ---- choices ----------------------------------------------------------------

/// A source of choices: a seeded generator (splitmix64), or a byte string
/// read front to back (zeros once it runs out), which is how a
/// coverage-guided engine steers a structured generator.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    tape: Option<(Arc<[u8]>, usize)>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
            tape: None,
        }
    }

    /// Choices read from `bytes`.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            state: 0,
            tape: Some((bytes.into(), 0)),
        }
    }

    /// Whether a byte-driven source has given all it had.
    pub fn exhausted(&self) -> bool {
        self.tape.as_ref().is_some_and(|(t, at)| *at >= t.len())
    }

    /// A generator of its own for a part of the input, so that what one part
    /// draws doesn't shift the others.
    pub fn split(&mut self) -> Self {
        match &mut self.tape {
            Some(_) => self.clone_advancing(),
            None => Self::new(self.next()),
        }
    }

    fn clone_advancing(&mut self) -> Self {
        // A byte-driven source stays one tape: the parts read it in turn.
        let (tape, at) = self.tape.clone().unwrap();
        let take = 16.min(tape.len().saturating_sub(at));
        self.tape = Some((tape.clone(), at + take));
        Self {
            state: 0,
            tape: Some((tape[at..at + take].into(), 0)),
        }
    }

    fn take(&mut self, n: usize) -> u64 {
        match &mut self.tape {
            Some((tape, at)) => {
                let mut v = 0u64;
                for i in 0..n {
                    let b = tape.get(*at).copied().unwrap_or(0);
                    *at = at.saturating_add(1);
                    v |= u64::from(b) << (8 * i);
                }
                v
            }
            None => {
                self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let z = z ^ (z >> 31);
                if n >= 8 { z } else { z & ((1 << (8 * n)) - 1) }
            }
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        self.take(8)
    }

    /// A number in `0..n` (0 for `n == 0`).
    pub fn below(&mut self, n: u64) -> u64 {
        if n <= 1 {
            return 0;
        }
        let bytes = if n <= 1 << 8 {
            1
        } else if n <= 1 << 16 {
            2
        } else if n <= 1 << 32 {
            4
        } else {
            8
        };
        self.take(bytes) % n
    }

    pub fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi.saturating_sub(lo).saturating_add(1))
    }

    /// True `num` times out of `den`.
    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }

    pub fn flip(&mut self) -> bool {
        self.take(1) & 1 == 1
    }

    pub fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize]
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            let w = self.next().to_le_bytes();
            let take = (n - v.len()).min(8);
            v.extend_from_slice(&w[..take]);
        }
        v
    }

    /// A number worth trying where a size, count, offset or index is read:
    /// small ones, the edges of every integer width, and now and then
    /// anything at all.
    pub fn interesting(&mut self) -> u64 {
        const EDGES: [u64; 28] = [
            0,
            1,
            2,
            3,
            4,
            7,
            8,
            15,
            16,
            63,
            64,
            127,
            128,
            255,
            256,
            4095,
            4096,
            4097,
            0x7fff,
            0x8000,
            0xffff,
            0x1_0000,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_ffff,
            0x1_0000_0000,
            0x7fff_ffff_ffff_ffff,
            0x8000_0000_0000_0000,
        ];
        match self.below(10) {
            0..=4 => self.pick(&EDGES),
            5 => self.pick(&EDGES).wrapping_neg(),
            6 => self.pick(&EDGES).wrapping_sub(1),
            7 => 1u64 << self.below(64),
            8 => self.below(1 << 16),
            _ => self.next(),
        }
    }
}

// ---- mutation -----------------------------------------------------------------

/// Change `data` a little: flip bits, overwrite a field with an interesting
/// number, cut, repeat or splice a run of bytes. One to four changes.
pub fn mutate(rng: &mut Rng, data: &mut Vec<u8>) {
    for _ in 0..=rng.below(4) {
        mutate_once(rng, data);
    }
}

fn mutate_once(rng: &mut Rng, data: &mut Vec<u8>) {
    if data.is_empty() {
        let n = rng.below(16) as usize + 1;
        *data = rng.bytes(n);
        return;
    }
    let at = rng.below(data.len() as u64) as usize;
    match rng.below(12) {
        0 => data[at] ^= 1 << rng.below(8),
        1 => data[at] = rng.next() as u8,
        2 => data[at] = rng.pick(&[0, 1, 0x7f, 0x80, 0xff]),
        // An integer field, little or big endian.
        3..=5 => {
            let width = rng.pick(&[2usize, 4, 8]).min(data.len() - at);
            let v = rng.interesting();
            let le = v.to_le_bytes();
            let be = v.to_be_bytes();
            if rng.flip() {
                data[at..at + width].copy_from_slice(&le[..width]);
            } else {
                data[at..at + width].copy_from_slice(&be[8 - width..]);
            }
        }
        // Add to an integer field: an offset or a length off by a little.
        6 => {
            let width = rng.pick(&[1usize, 2, 4]).min(data.len() - at);
            let delta = rng.range(1, 16) as i64 * if rng.flip() { 1 } else { -1 };
            let mut b = [0u8; 8];
            b[..width].copy_from_slice(&data[at..at + width]);
            let v = u64::from_le_bytes(b).wrapping_add_signed(delta);
            data[at..at + width].copy_from_slice(&v.to_le_bytes()[..width]);
        }
        7 => data.truncate(at),
        8 => {
            let n = (rng.below(32) as usize + 1).min(data.len() - at);
            data.drain(at..at + n);
        }
        9 => {
            let n = (rng.below(32) as usize + 1).min(data.len() - at);
            let run = data[at..at + n].to_vec();
            let to = rng.below(data.len() as u64 + 1) as usize;
            data.splice(to..to, run);
        }
        10 => {
            let n = rng.below(16) as usize + 1;
            let run = rng.bytes(n);
            data.splice(at..at, run);
        }
        _ => {
            let n = (rng.below(64) as usize + 1).min(data.len() - at);
            let fill = rng.pick(&[0u8, 0xff, 0x41]);
            data[at..at + n].fill(fill);
        }
    }
}

// ---- the budget -----------------------------------------------------------------

/// How long a fuzzer runs and from which seed.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// The first case's seed; case `i` runs with `seed + i`.
    pub seed: u64,
    /// Stop after this long (`NIXVM_FUZZ_SECS`), whatever `cases` says.
    pub time: Option<Duration>,
    /// Stop after this many cases (`NIXVM_FUZZ_CASES`, or the fuzzer's
    /// default when no time is given).
    pub cases: Option<u64>,
}

fn parse_u64(s: &str) -> Option<u64> {
    let s = s.trim();
    match s.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => s.parse().ok(),
    }
}

impl Budget {
    /// From the environment: by default `default_cases` cases from a fixed
    /// seed, so an ordinary `cargo test` is the same run every time.
    pub fn from_env(default_cases: u64) -> Self {
        let time = std::env::var("NIXVM_FUZZ_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .map(Duration::from_secs_f64);
        let cases = std::env::var("NIXVM_FUZZ_CASES")
            .ok()
            .and_then(|s| parse_u64(&s));
        let seed = std::env::var("NIXVM_FUZZ_SEED")
            .ok()
            .and_then(|s| parse_u64(&s));
        // A long run with no seed given explores somewhere new each time.
        let seed = seed.unwrap_or_else(|| match time {
            Some(_) => std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(1, |d| d.as_nanos() as u64),
            None => 0x6e69_7876_6d00,
        });
        Self {
            seed,
            time,
            cases: cases.or(if time.is_some() {
                None
            } else {
                Some(default_cases)
            }),
        }
    }
}

/// A case that failed: where (the panic's `file:line`, which tells one
/// failure from another) and everything to print about it.
#[derive(Clone, Debug)]
pub struct Failure {
    pub place: String,
    pub report: String,
}

static SEEN: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

/// Whether fuzzer `name` has already reported a failure at `place` in this
/// run (and notes that it now has): a second one isn't minimized again.
pub fn seen(name: &str, place: &str) -> bool {
    let mut seen = SEEN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let key = (name.to_string(), place.to_string());
    if seen.contains(&key) {
        return true;
    }
    seen.push(key);
    false
}

/// Run `case` over the budget: it is given each case's seed and says how many
/// executions (inputs parsed, system calls made) the case was. Prints the
/// line that says what ran, which a green test run must show.
///
/// The first failure ends the run, unless `NIXVM_FUZZ_KEEP_GOING` is set:
/// then each distinct failure (by place) is printed once and the run goes on
/// to the end of its budget before failing, which is how a long run finds
/// more than the shallowest bug.
pub fn drive(name: &str, default_cases: u64, mut case: impl FnMut(u64) -> Result<u64, Failure>) {
    let budget = Budget::from_env(default_cases);
    let keep_going = std::env::var_os("NIXVM_FUZZ_KEEP_GOING").is_some();
    // Cases that take this long are named (`NIXVM_FUZZ_SLOW_MS`), as are
    // those that leave much more memory held than they found.
    let slow = std::env::var("NIXVM_FUZZ_SLOW_MS")
        .ok()
        .and_then(|s| s.trim().parse::<u128>().ok());
    let t0 = Instant::now();
    let (mut cases, mut execs) = (0u64, 0u64);
    // The most a case held, and the case.
    let mut peak = (0usize, 0u64);
    let mut failed: Vec<(String, u64)> = Vec::new();
    // Said first: a run that is killed still told where it started.
    eprintln!("fuzz {name}: from seed {:#x}", budget.seed);
    loop {
        if budget.cases.is_some_and(|n| cases >= n)
            || budget.time.is_some_and(|t| t0.elapsed() >= t)
        {
            break;
        }
        let seed = budget.seed.wrapping_add(cases);
        cases += 1;
        let (c0, held) = (Instant::now(), live_bytes());
        take_peak();
        let r = case(seed);
        let most = take_peak().saturating_sub(held);
        if most > peak.0 {
            peak = (most, seed);
        }
        if slow.is_some_and(|ms| c0.elapsed().as_millis() >= ms) || live_bytes() > held + (64 << 20)
        {
            eprintln!(
                "fuzz {name}: seed {seed:#x} took {} ms and left {} MiB more held",
                c0.elapsed().as_millis(),
                live_bytes().saturating_sub(held) >> 20
            );
        }
        match r {
            Ok(n) => execs += n,
            Err(f) if keep_going => {
                if !failed.iter().any(|(p, _)| *p == f.place) {
                    eprintln!("{}\n", f.report);
                    failed.push((f.place, seed));
                }
                execs += 1;
            }
            Err(f) => panic!("{}", f.report),
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let refused = match REFUSED.load(Ordering::Relaxed) {
        0 => String::new(),
        n => format!(", {n} allocations over the cap refused"),
    };
    println!(
        "fuzz {name}: {cases} cases, {execs} execs in {secs:.2}s ({:.0}/s), first seed {:#x}, \
         {} MiB held, at most {} MiB by a case (seed {:#x}){refused}",
        execs as f64 / secs.max(1e-9),
        budget.seed,
        live_bytes() >> 20,
        peak.0 >> 20,
        peak.1
    );
    assert!(cases > 0, "fuzz {name}: nothing ran");
    assert!(
        failed.is_empty(),
        "fuzz {name}: {} distinct failures: {}",
        failed.len(),
        failed
            .iter()
            .map(|(p, s)| format!("{p} (seed {s:#x})"))
            .collect::<Vec<_>>()
            .join(", ")
    );
}

// ---- what a case must not do ---------------------------------------------------------

/// The largest single allocation a case may make while [armed](arm): one
/// sized by a number from the input is the usual way past it.
/// `NIXVM_FUZZ_ALLOC_MB` megabytes if set. With `NIXVM_FUZZ_ALLOC_REFUSE`
/// a larger one fails, as on a host that hasn't the memory, and is counted:
/// code that asks whether it got the memory goes on (a known finding that
/// would end every long run otherwise), the rest aborts in the standard
/// library.
pub const ALLOC_CAP: usize = 192 << 20;
/// How much the process may hold for each case that runs (the fuzzers of a
/// test binary run side by side, and the count is the process's):
/// `NIXVM_FUZZ_LIVE_MB` megabytes if set, to find what holds memory.
pub const LIVE_CAP: usize = 512 << 20;

static LIVE: AtomicUsize = AtomicUsize::new(0);
/// The most held at once since [`take_peak`] last asked.
static PEAK: AtomicUsize = AtomicUsize::new(0);
/// How many cases run now.
static CAP_ON: AtomicUsize = AtomicUsize::new(0);
/// [`LIVE_CAP`], or what the environment says instead.
static LIVE_LIMIT: AtomicUsize = AtomicUsize::new(LIVE_CAP);
/// [`ALLOC_CAP`], or what the environment says instead.
static ALLOC_LIMIT: AtomicUsize = AtomicUsize::new(ALLOC_CAP);
/// Whether an allocation over [`ALLOC_LIMIT`] fails rather than aborts,
/// and how many have.
static REFUSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static REFUSED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static REPORTING: Cell<bool> = const { Cell::new(false) };
}

/// The test binary's allocator: the system's, counting what is held, and
/// refusing (by aborting with the reproducer and a backtrace) an allocation
/// over [`ALLOC_CAP`] or a total over [`LIVE_CAP`] while a case runs. Install
/// it in each fuzzer with `#[global_allocator]`.
pub struct CapAlloc;

/// Say `text` on the process's standard error itself, before an `abort`:
/// what `eprintln!` says in a test the harness keeps until the test ends,
/// which that one doesn't, and without `--nocapture` the run ended with a
/// signal and not a word of why.
fn say(text: std::fmt::Arguments) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "{text}");
}

fn over_cap(size: usize, live: usize) {
    if REPORTING.with(|r| r.replace(true)) {
        return;
    }
    say(format_args!(
        "\nfuzz: an allocation of {size} bytes (with {live} held) is over the cap: \
         sized by the input?\n{}",
        std::backtrace::Backtrace::force_capture()
    ));
    report_current("allocation over the cap");
    std::process::abort();
}

/// Whether an allocation of `size` bytes is to fail (see [`ALLOC_CAP`]).
#[inline]
fn refused(size: usize) -> bool {
    let refuse = size > ALLOC_LIMIT.load(Ordering::Relaxed)
        && REFUSE.load(Ordering::Relaxed)
        && CAP_ON.load(Ordering::Relaxed) != 0;
    if refuse {
        REFUSED.fetch_add(1, Ordering::Relaxed);
    }
    refuse
}

#[inline]
fn charge(size: usize) {
    let live = LIVE.fetch_add(size, Ordering::Relaxed);
    PEAK.fetch_max(live + size, Ordering::Relaxed);
    let cases = CAP_ON.load(Ordering::Relaxed);
    if cases != 0
        && (size > ALLOC_LIMIT.load(Ordering::Relaxed)
            || live + size > LIVE_LIMIT.load(Ordering::Relaxed).saturating_mul(cases))
    {
        over_cap(size, live);
    }
}

// SAFETY: every call is passed to the system allocator unchanged; the
// counters beside it are atomics.
unsafe impl GlobalAlloc for CapAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if refused(l.size()) {
            return std::ptr::null_mut();
        }
        charge(l.size());
        // SAFETY: the caller's contract, passed on.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if refused(l.size()) {
            return std::ptr::null_mut();
        }
        charge(l.size());
        // SAFETY: the caller's contract, passed on.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        // SAFETY: the caller's contract, passed on.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        // (The block is the caller's still when this fails.)
        if refused(new) {
            return std::ptr::null_mut();
        }
        charge(new);
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        // SAFETY: the caller's contract, passed on.
        unsafe { System.realloc(p, l, new) }
    }
}

/// Bytes the process holds now, by [`CapAlloc`]'s count.
pub fn live_bytes() -> usize {
    LIVE.load(Ordering::Relaxed)
}

/// The most bytes the process held at once since this was last called (by
/// any thread: it tells one case's peak only when one fuzzer runs).
pub fn take_peak() -> usize {
    PEAK.swap(live_bytes(), Ordering::Relaxed)
}

type Repro = Box<dyn Fn() -> String + Send>;

struct Slot {
    thread: std::thread::ThreadId,
    name: String,
    progress: Arc<AtomicU64>,
    seen: u64,
    since: Instant,
    started: Instant,
    /// Where the host tells how long the case's thread has waited for a
    /// CPU (see [`waited_of`]), and what that was at `started` and at
    /// `since`.
    sched: Option<std::path::PathBuf>,
    waited_started: Duration,
    waited_since: Duration,
    repro: Repro,
}

/// The CPU time this thread has had, to count the work a test did against:
/// the clock counts the time a loaded host kept the thread off its CPUs as
/// well. (Where the host has no such clock it is the monotonic one: see
/// `nixvm::clock`.)
pub fn worked() -> Duration {
    nixvm::clock::now_cpu_thread()
}

/// How long the thread whose `schedstat` this is the text of has waited for
/// a CPU, in all: the time it was ready to run and not running, the second
/// number of Linux's `/proc/<pid>/task/<tid>/schedstat`, in nanoseconds.
fn waited_of(text: &str) -> Option<Duration> {
    let ns = text.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    Some(Duration::from_nanos(ns))
}

/// How long this thread has waited for a CPU since it started. Zero where
/// the host doesn't tell (no Linux, or one built without the count).
fn waited() -> Duration {
    use std::os::unix::fs::FileExt;
    thread_local! {
        /// (Opened once: the name is this thread's when it is opened.)
        static SCHED: Option<std::fs::File> =
            std::fs::File::open("/proc/thread-self/schedstat").ok();
    }
    let mut text = [0u8; 96];
    SCHED
        .with(|f| {
            let n = f.as_ref()?.read_at(&mut text, 0).ok()?;
            waited_of(std::str::from_utf8(&text[..n]).ok()?)
        })
        .unwrap_or_default()
}

/// The `schedstat` file of the calling thread, for another thread to read.
fn sched_of_this_thread() -> Option<std::path::PathBuf> {
    thread_local! {
        static AT: Option<std::path::PathBuf> = std::fs::read_link("/proc/thread-self")
            .ok()
            .map(|at| std::path::Path::new("/proc").join(at).join("schedstat"));
    }
    AT.with(Clone::clone)
}

/// A stopwatch for a bound on how long something takes, that leaves out
/// the time its thread waited for a CPU: on a host with more to run than
/// CPUs (a loaded machine, a shared CI runner) the clock alone measures the
/// host. The time the thread slept, or waited for a lock, counts as the
/// clock counts it: what never comes back fails the bound as it did. Where
/// the host doesn't tell how long a thread waited, this is the clock.
pub struct Awake {
    at: Instant,
    waited: Duration,
}

impl Awake {
    pub fn start() -> Self {
        Self {
            at: Instant::now(),
            waited: waited(),
        }
    }

    pub fn elapsed(&self) -> Duration {
        let waited = waited().saturating_sub(self.waited);
        self.at.elapsed().saturating_sub(waited)
    }
}

static SLOTS: Mutex<Vec<Slot>> = Mutex::new(Vec::new());
static WATCHDOG: Once = Once::new();

/// How long a case may go without [`Armed::tick`] before it is called hung
/// (`NIXVM_FUZZ_HANG_SECS`; generous by default, since the machine is shared).
///
/// Neither this nor [`case_limit`] counts the time the case's thread waited
/// for a CPU, where the host tells it (see [`Awake`]): a thread a loaded
/// host keeps off its CPUs is waiting, not hung, and one that sleeps on
/// what will not come is found as soon as it was. Ten times as long on the
/// clock is a hang whatever the host says.
fn hang_after() -> Duration {
    std::env::var("NIXVM_FUZZ_HANG_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map_or(Duration::from_secs(60), Duration::from_secs_f64)
}

/// How long a case may take in all (`NIXVM_FUZZ_CASE_SECS`): one that keeps
/// making "progress" without ever ending is a hang too.
fn case_limit() -> Duration {
    std::env::var("NIXVM_FUZZ_CASE_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map_or(Duration::from_secs(120), Duration::from_secs_f64)
}

fn report_current(why: &str) {
    let me = std::thread::current().id();
    // The lock may be this thread's own (an allocation inside `arm`).
    if let Ok(slots) = SLOTS.try_lock() {
        for s in slots.iter().filter(|s| s.thread == me) {
            say(format_args!(
                "fuzz {}: {why}; reproducer:\n{}",
                s.name,
                (s.repro)()
            ));
        }
    }
}

fn watchdog() {
    let (limit, case_limit) = (hang_after(), case_limit());
    loop {
        std::thread::sleep(Duration::from_millis(200));
        let mut slots = SLOTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for s in slots.iter_mut() {
            let now = s.progress.load(Ordering::Relaxed);
            let waited = s
                .sched
                .as_deref()
                .and_then(|at| std::fs::read_to_string(at).ok())
                .and_then(|text| waited_of(&text))
                .unwrap_or(s.waited_since);
            let awake = |from: Instant, waited_then: Duration| {
                from.elapsed()
                    .saturating_sub(waited.saturating_sub(waited_then))
            };
            let (ran, quiet) = (
                awake(s.started, s.waited_started),
                awake(s.since, s.waited_since),
            );
            if ran > case_limit || s.started.elapsed() > 10 * case_limit {
                say(format_args!(
                    "\nfuzz {}: still running after {:.0}s (a hang); reproducer:\n{}",
                    s.name,
                    case_limit.as_secs_f64(),
                    (s.repro)()
                ));
                std::process::abort();
            }
            if now != s.seen {
                s.seen = now;
                s.since = Instant::now();
                s.waited_since = waited;
            } else if quiet > limit || s.since.elapsed() > 10 * limit {
                say(format_args!(
                    "\nfuzz {}: no progress for {:.0}s (a hang); reproducer:\n{}",
                    s.name,
                    limit.as_secs_f64(),
                    (s.repro)()
                ));
                std::process::abort();
            }
        }
    }
}

/// A case in progress: dropped when it ends.
pub struct Armed {
    progress: Arc<AtomicU64>,
}

impl Armed {
    /// The case is getting somewhere.
    pub fn tick(&self) {
        self.progress.fetch_add(1, Ordering::Relaxed);
    }

    /// A handle that ticks from elsewhere (a vcpu the kernel owns).
    pub fn ticker(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.progress)
    }
}

impl Drop for Armed {
    fn drop(&mut self) {
        let me = std::thread::current().id();
        CAP_ON.fetch_sub(1, Ordering::Relaxed);
        SLOTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|s| s.thread != me);
    }
}

/// Start watching this thread's case: from here until the result is dropped,
/// an allocation over the cap or a hang aborts the test with what `repro`
/// returns (the input, or the calls made so far).
pub fn arm(name: &str, repro: impl Fn() -> String + Send + 'static) -> Armed {
    WATCHDOG.call_once(|| {
        std::thread::Builder::new()
            .name("fuzz-watchdog".into())
            .spawn(watchdog)
            .expect("the watchdog thread");
    });
    let progress = Arc::new(AtomicU64::new(1));
    let waited = waited();
    SLOTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(Slot {
            thread: std::thread::current().id(),
            name: name.to_string(),
            progress: Arc::clone(&progress),
            seen: 0,
            since: Instant::now(),
            started: Instant::now(),
            sched: sched_of_this_thread(),
            waited_started: waited,
            waited_since: waited,
            repro: Box::new(repro),
        });
    static FROM_ENV: std::sync::Once = std::sync::Once::new();
    FROM_ENV.call_once(|| {
        let megabytes = |name: &str| {
            let mb = std::env::var(name).ok()?.trim().parse::<usize>().ok()?;
            Some(mb << 20)
        };
        if let Some(bytes) = megabytes("NIXVM_FUZZ_LIVE_MB") {
            LIVE_LIMIT.store(bytes, Ordering::Relaxed);
        }
        if let Some(bytes) = megabytes("NIXVM_FUZZ_ALLOC_MB") {
            ALLOC_LIMIT.store(bytes, Ordering::Relaxed);
        }
        if std::env::var_os("NIXVM_FUZZ_ALLOC_REFUSE").is_some() {
            REFUSE.store(true, Ordering::Relaxed);
        }
    });
    CAP_ON.fetch_add(1, Ordering::Relaxed);
    Armed { progress }
}

/// Run `f` on a thread with a `kib`-KiB stack: input nested deep enough to
/// recurse through it overflows it (which aborts the test) long before it
/// would a default 8 MiB one.
pub fn on_small_stack<T: Send>(kib: usize, f: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .name("fuzz-case".into())
            .stack_size(kib << 10)
            .spawn_scoped(s, f)
            .expect("a fuzz thread")
            .join()
            .unwrap_or_else(|e| std::panic::resume_unwind(e))
    })
}

// ---- panics, quietly -----------------------------------------------------------------

static QUIET: AtomicBool = AtomicBool::new(false);
static HOOK: Once = Once::new();

thread_local! {
    static LAST_PANIC: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

fn install_hook() {
    HOOK.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let msg = info
                .payload()
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| info.payload().downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic".into());
            let at = info
                .location()
                .map(|l| format!(" at {}:{}", l.file(), l.line()))
                .unwrap_or_default();
            LAST_PANIC.with(|p| *p.borrow_mut() = format!("{msg}{at}"));
            if let Some(name) = std::thread::current().name() {
                let mut e = ELSEWHERE
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if e.len() < 64 {
                    e.push((name.to_string(), format!("{msg}{at}")));
                }
            }
            if !QUIET.load(Ordering::Relaxed) {
                default(info);
            }
        }));
    });
}

/// Panics by thread name, for those on a thread the code under test
/// started (which [`panics`], on the thread that called it, doesn't see).
static ELSEWHERE: std::sync::Mutex<Vec<(String, String)>> = std::sync::Mutex::new(Vec::new());

/// The message and place of a panic on a thread whose name starts with
/// `prefix`, if there was one since this was last asked (which forgets
/// them).
pub fn panicked_elsewhere(prefix: &str) -> Option<String> {
    let mut e = ELSEWHERE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let found = e
        .iter()
        .find(|(name, _)| name.starts_with(prefix))
        .map(|(_, m)| m.clone());
    e.clear();
    found
}

/// Panic here with `msg`, a message and place [`panicked_elsewhere`] gave:
/// [`panics`] then reports that place.
pub fn rethrow(msg: String) -> ! {
    LAST_PANIC.with(|p| p.borrow_mut().clone_from(&msg));
    std::panic::resume_unwind(Box::new(msg))
}

/// Run `f`; if it panics, the panic's message and place.
pub fn panics(f: impl FnOnce()) -> Option<String> {
    install_hook();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => None,
        Err(_) => Some(LAST_PANIC.with(|p| p.borrow().clone())),
    }
}

/// [`panics`], without the panic printed (while minimizing).
pub fn panics_quietly(f: impl FnOnce()) -> Option<String> {
    QUIET.store(true, Ordering::Relaxed);
    let r = panics(f);
    QUIET.store(false, Ordering::Relaxed);
    r
}

/// Where a panic message says it happened (`file:line`), which is what a
/// smaller input must still reach to count as the same failure.
pub fn place(msg: &str) -> &str {
    msg.rsplit(" at ").next().unwrap_or(msg)
}

/// The smallest list made of `items` for which `fails` still holds: whole
/// runs are tried out first, then single items (delta debugging).
pub fn minimize<T: Clone>(items: &[T], fails: &mut dyn FnMut(&[T]) -> bool) -> Vec<T> {
    let mut cur = items.to_vec();
    let mut chunk = cur.len().div_ceil(2).max(1);
    let mut tries = 0u32;
    loop {
        let mut at = 0;
        let mut removed = false;
        while at < cur.len() && tries < 4000 {
            let end = (at + chunk).min(cur.len());
            let mut cand = cur[..at].to_vec();
            cand.extend_from_slice(&cur[end..]);
            tries += 1;
            if fails(&cand) {
                cur = cand;
                removed = true;
            } else {
                at = end;
            }
        }
        if chunk == 1 && !removed || tries >= 4000 {
            return cur;
        }
        if !removed || chunk > cur.len() {
            chunk = (chunk / 2).max(1);
        }
    }
}

/// `bytes` as a Rust byte-string literal.
pub fn literal(bytes: &[u8]) -> String {
    let mut s = String::from("b\"");
    for &b in bytes {
        match b {
            b'"' => s.push_str("\\\""),
            b'\\' => s.push_str("\\\\"),
            0x20..=0x7e => s.push(b as char),
            _ => s.push_str(&format!("\\x{b:02x}")),
        }
    }
    s.push('"');
    s
}

/// Give `input` to `target`, which must take anything without panicking,
/// allocating by a number in it, or hanging. A panic is minimized (bytes cut
/// out, then zeroed, while it still panics at the same place) and returned
/// with the case's seed.
pub fn check_bytes(
    name: &str,
    seed: u64,
    input: &[u8],
    target: &(dyn Fn(&[u8]) + Sync),
) -> Result<(), Failure> {
    let shown = input.to_vec();
    let armed = arm(name, move || format!("input: {}", literal(&shown)));
    let failed = panics(|| target(input));
    drop(armed);
    let Some(first) = failed else {
        return Ok(());
    };
    let want = place(&first).to_string();
    if seen(name, &want) {
        return Err(Failure {
            place: want,
            report: String::new(),
        });
    }
    let mut same = |cand: &[u8]| {
        let armed = arm(name, {
            let c = cand.to_vec();
            move || format!("input (while minimizing): {}", literal(&c))
        });
        let r = panics_quietly(|| target(cand));
        drop(armed);
        r.is_some_and(|m| place(&m) == want)
    };
    let mut min = minimize(input, &mut same);
    // Then what is left, towards zeros.
    for i in 0..min.len().min(512) {
        if min[i] != 0 {
            let keep = min[i];
            min[i] = 0;
            if !same(&min) {
                min[i] = keep;
            }
        }
    }
    Err(Failure {
        place: want,
        report: format!(
            "fuzz {name}: seed {seed:#x} panicked: {first}\n  minimized input ({} bytes): {}\n  \
             rerun: NIXVM_FUZZ_SEED={seed:#x} NIXVM_FUZZ_CASES=1",
            min.len(),
            literal(&min)
        ),
    })
}

/// [`check_bytes`] for a case that is a list of steps: run `steps` through
/// `target`, which must take any list without panicking, allocating by a
/// number in it, or hanging. A panic is minimized (steps cut out while it
/// still panics at the same place) and returned with the case's seed and
/// the steps as `show` writes them, which is the body of a regression test.
pub fn check_steps<T: Clone + Send + Sync + 'static>(
    name: &str,
    seed: u64,
    steps: &[T],
    target: &(dyn Fn(&[T]) + Sync),
    show: fn(&[T]) -> String,
) -> Result<(), Failure> {
    let run = |what: &'static str, cand: &[T], quiet: bool| {
        let shown = cand.to_vec();
        let armed = arm(name, move || format!("steps{what}:\n{}", show(&shown)));
        let r = if quiet {
            panics_quietly(|| target(cand))
        } else {
            panics(|| target(cand))
        };
        drop(armed);
        r
    };
    let Some(first) = run("", steps, false) else {
        return Ok(());
    };
    let want = place(&first).to_string();
    if seen(name, &want) {
        return Err(Failure {
            place: want,
            report: String::new(),
        });
    }
    let mut same =
        |cand: &[T]| run(" (while minimizing)", cand, true).is_some_and(|m| place(&m) == want);
    let min = minimize(steps, &mut same);
    Err(Failure {
        place: want,
        report: format!(
            "fuzz {name}: seed {seed:#x} panicked: {first}\n  rerun: NIXVM_FUZZ_SEED={seed:#x} \
             NIXVM_FUZZ_CASES=1\n  reproducer ({} steps):\n{}",
            min.len(),
            show(&min)
        ),
    })
}
