//! `psynch`: the kernel half of libpthread's mutexes, condition variables
//! and read/write locks (`psynch_mutexwait`/`_mutexdrop`, `psynch_cvwait`/
//! `_cvsignal`/`_cvbroad`/`_cvclrprepost`, `psynch_rw_rdlock`/`_rw_wrlock`/
//! `_rw_unlock`).
//!
//! libpthread keeps a lock's state in user memory, in sequence words that
//! count in units of `PTHRW_INC` (0x100) with flag bits below, and comes to
//! the kernel only to block and to wake: the kernel never reads the words,
//! it is told them in the calls' arguments. What it keeps for an object is
//! here a [`Queue`], found by where the object is ([`FutexKey`]: its
//! address in a process, or its page for memory several processes share —
//! XNU goes by the `PTHREAD_PROCESS_SHARED` flag and the VM object; the
//! memory says the same). A thread that has to wait parks on that key
//! ([`super::wait`]) and makes its call again when woken: each run looks at
//! the queue again, so a wake that came first, an interrupted wait made
//! again (libpthread repeats a call that ends with `EINTR`) and the
//! schedulers' spurious re-runs are all the same case.
//!
//! **Mutexes.** A contended `pthread_mutex_lock` adds `PTHRW_INC` to the
//! mutex's `L` word and waits (`psynch_mutexwait`); an unlock that sees
//! waiters (`L` ahead of `U`) drops (`psynch_mutexdrop`). Under the default
//! *first-fit* policy a drop is a token any waiter may take — the one
//! woken, or one that comes later (XNU's "prepost") — and the taker tries
//! for the lock again in user memory. Under *fair-share* the drop names its
//! successor: the waiter whose sequence is the drop's `U` plus one, which
//! owns the mutex when its wait returns.
//!
//! **Condition variables.** `L` counts the waiters that have come (each
//! waiter's own `L` is its place in line), `U` the wake-ups handed out (a
//! signal moves it one past the waiters already gone, a broadcast up to
//! `L`), and `S` the waiters that have gone again — each returning waiter
//! adds its `PTHRW_INC` to `S` itself, from what the kernel returns (or,
//! after a timeout or an interruption, on its own). The kernel keeps the
//! highest `U` the signals and broadcasts made: a waiter whose place is at
//! or below it goes, at once if it came after its wake-up was handed out.
//! A wait that names its mutex has the kernel drop it (the caller unlocked
//! it in user memory and saw waiters), once, before it waits.
//!
//! **Read/write locks.** Three words: `L` counts lock requests (with the
//! bits `K`, kernel-mediated, `E`, held to write, `W`, writers waiting),
//! `U` unlocks, and `S` the grants made. An unlock that finds waiters is
//! told to the kernel with the count of threads that should be waiting
//! (`L` less `U`): when they all are, the kernel grants the lock to the
//! next in sequence — the lowest writer alone, or every reader before the
//! lowest writer — and each granted thread returns with what to add to `S`
//! and the bits `L` is to have; until then the unlock is kept (a prepost)
//! and the last waiter to arrive does the granting. Readers that arrive
//! while only readers hold the lock are let in on the grant already made
//! ("overlap"). The rules are XNU's `kwq_handle_unlock`, which libpthread's
//! user half is written against.

use std::collections::HashMap;
use std::sync::Arc;

use super::ipc::Charge;
use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::errno::Errno;
use crate::kernel::futex::FutexKey;
use crate::limits::Quota;
use crate::vcpu::GuestMemory;

/// `PTHRW_INC`: one waiter, in the sequence words.
const INC: u32 = 0x100;
/// `PTHRW_COUNT_MASK`: the count bits of a sequence word.
const COUNT: u32 = 0xffff_ff00;
/// Half the sequence space: what is further apart than this has wrapped.
const HALF: u32 = COUNT / 2;

/// `PTH_RWL_KBIT`, `_EBIT`, `_WBIT`: the lock is handed out by the kernel,
/// is held to write, has writers waiting.
const K: u32 = 0x01;
const E: u32 = 0x02;
const W: u32 = 0x04;
/// `PTH_RWL_MBIT`, in a value returned: a reader let in on a grant already
/// made.
const M: u32 = 0x40;
/// `PTHRW_RWL_INIT` (`PTH_RWL_IBIT`): the lock's words were set up anew.
const INIT: u32 = 0x80;
/// `PTHRW_RWS_INIT` (`PTH_RWS_SBIT`): an `S` word nothing was granted
/// through yet.
const S_INIT: u32 = 0x01;
/// `PTH_RWS_WSVBIT`: `L` had `W` when the unlocker took its bits.
const S_SAVED_W: u32 = 0x04;

/// `_PTHREAD_MTX_OPT_POLICY_MASK` of a mutex's options and its
/// `_PTHREAD_MTX_OPT_POLICY_FIRSTFIT`.
const POLICY: u32 = 0x1c0;
const FIRSTFIT: u32 = 0x80;

/// The most queues a table holds, and what one is counted as of the VM's
/// kernel-memory limit.
const QUEUES_MAX: usize = 1 << 14;
const QUEUE_COST: u64 = 256;
/// The most grants a queue keeps for threads that haven't come for them.
const GRANTS_MAX: usize = 1024;

/// `x` is before `y` in sequence order (`is_seqlower`).
fn lower(x: u32, y: u32) -> bool {
    let (x, y) = (x & COUNT, y & COUNT);
    if x < y { y - x < HALF } else { x - y > HALF }
}

/// `x` is at or before `y`.
fn lower_eq(x: u32, y: u32) -> bool {
    x & COUNT == y & COUNT || lower(x, y)
}

/// `x` is at or after `y`.
fn higher_eq(x: u32, y: u32) -> bool {
    x & COUNT == y & COUNT || lower(y, x)
}

/// How many sequence steps apart two words are (`find_diff`).
fn steps(a: u32, b: u32) -> u32 {
    if a == b {
        return 0;
    }
    let (hi, lo) = if lower(a, b) { (b, a) } else { (a, b) };
    let (hi, lo) = (hi & COUNT, lo & COUNT);
    let d = if hi >= lo {
        hi - lo
    } else {
        (COUNT - lo).wrapping_add(hi).wrapping_add(INC)
    };
    d >> 8
}

/// The later of two sequence values.
fn later(a: u32, b: u32) -> u32 {
    if lower_eq(a, b) { b } else { a }
}

/// What the kernel keeps of the psynch objects of a process (those in its
/// own memory), or of the VM (those in memory processes share).
#[derive(Debug, Default)]
pub(super) struct Queues {
    /// By where the object is: its address, or (for the VM's) its
    /// physical address.
    by_key: HashMap<u64, Queue>,
}

#[derive(Debug)]
struct Queue {
    kind: Kind,
    /// Its share of the kernel-memory limit.
    _charge: Charge,
}

#[derive(Debug)]
enum Kind {
    Cv(Cv),
    Mutex(Mutex),
    Rw(Box<Rw>),
}

impl Kind {
    /// Whether anything is waiting on what it holds (a queue that isn't
    /// can make room for another).
    fn used(&self) -> bool {
        match self {
            // (Its waiters aren't known here.)
            Self::Cv(_) => true,
            Self::Mutex(m) => m.used(),
            Self::Rw(r) => r.used(),
        }
    }
}

/// A condition variable: the highest `U` signals and broadcasts made.
/// Waiters at or below it may go.
#[derive(Debug, Default)]
struct Cv {
    u: u32,
}

/// A mutex with drops its waiters haven't taken.
#[derive(Debug, Default)]
struct Mutex {
    /// First-fit: drops any waiter may take.
    tokens: u32,
    /// Fair-share: the sequences of the waiters the mutex was handed to.
    grants: Vec<u32>,
}

impl Mutex {
    fn used(&self) -> bool {
        self.tokens != 0 || !self.grants.is_empty()
    }
}

/// A read/write lock's queue (XNU's `ksyn_wait_queue` of type `RWLOCK`).
#[derive(Debug)]
struct Rw {
    /// The sequences of the readers and of the writers waiting, in order.
    readers: Vec<u32>,
    writers: Vec<u32>,
    /// What was granted to waiters that haven't returned with it yet:
    /// whether a writer, its sequence, and what it returns.
    granted: Vec<(bool, u32, u32)>,
    /// An unlock kept until its waiters have come: how many are missing,
    /// the unlock's `L` and its `S` word ([`S_INIT`]: none kept).
    prepost: (u32, u32, u32),
    /// The sequence of the last unlock handled (`None` before any).
    last_unlock: Option<u32>,
    /// The `S` word of the last unlock handled, and the one the grant it
    /// made leads to: readers between them overlap that grant.
    last_s: u32,
    next_s: u32,
    /// The lock's reset (`INIT` in `L`) was seen.
    init_cleared: bool,
    /// Only readers hold the lock: more may overlap.
    overlap: bool,
}

impl Default for Rw {
    fn default() -> Self {
        Self {
            readers: Vec::new(),
            writers: Vec::new(),
            granted: Vec::new(),
            prepost: (0, 0, S_INIT),
            last_unlock: None,
            last_s: S_INIT,
            next_s: S_INIT,
            init_cleared: false,
            overlap: false,
        }
    }
}

/// What a lock call is to do next.
#[derive(Debug, PartialEq, Eq)]
enum Lock {
    /// Return this.
    Granted(u32),
    /// Wait (and call again).
    Wait,
}

impl Rw {
    fn used(&self) -> bool {
        !self.readers.is_empty()
            || !self.writers.is_empty()
            || !self.granted.is_empty()
            || self.prepost.0 != 0
    }

    /// The lock was set up anew in user memory (`INIT` in `lgen`): what
    /// was kept of its last life is forgotten, once.
    fn check_init(&mut self, lgen: u32) -> bool {
        if lgen & INIT == 0 {
            return false;
        }
        if !self.init_cleared {
            self.prepost = (0, 0, S_INIT);
            self.last_unlock = None;
            self.last_s = S_INIT;
            self.next_s = S_INIT;
            self.overlap = false;
            self.init_cleared = true;
        }
        true
    }

    fn waiters(&mut self, writer: bool) -> &mut Vec<u32> {
        if writer {
            &mut self.writers
        } else {
            &mut self.readers
        }
    }

    /// The lowest of `queue`'s sequences and `more`.
    fn lowest(queue: &[u32], more: Option<u32>) -> Option<u32> {
        queue
            .iter()
            .copied()
            .chain(more)
            .reduce(|a, b| if lower(b, a) { b } else { a })
    }

    /// Grant the lock to who is next (`kwq_handle_unlock`): an unlock told
    /// with `S` word `s` is handled, by the unlocker (`arriving` `None`) or
    /// by the last waiter it was kept for, which is `arriving` (whether a
    /// writer, its sequence) and not queued. Returns the grant's value and
    /// whether the arriving thread has it (`false`: it waits).
    fn grant(&mut self, s: u32, arriving: Option<(bool, u32)>) -> (u32, bool) {
        self.last_s = s;
        self.last_unlock = Some(s & COUNT);
        self.overlap = false;
        let low_reader = Self::lowest(&self.readers, arriving.filter(|a| !a.0).map(|a| a.1));
        let low_writer = Self::lowest(&self.writers, arriving.filter(|a| a.0).map(|a| a.1));
        let readers_first = match (low_reader, low_writer) {
            (Some(r), Some(w)) => !lower(w, r),
            (Some(_), None) => true,
            _ => false,
        };
        let mut mine = false;
        let value;
        if readers_first {
            // Every reader before the first writer, or every reader.
            let before = |seq: u32| low_writer.is_none_or(|w| lower(seq, w));
            let bits = if low_writer.is_some() { W | K } else { 0 };
            self.overlap = low_writer.is_none();
            let mut n = self.readers.iter().filter(|&&r| before(r)).count() as u32;
            if arriving.is_some_and(|(writer, seq)| !writer && before(seq)) {
                mine = true;
                n += 1;
            }
            value = (n << 8).wrapping_add(bits);
            let (go, stay): (Vec<u32>, Vec<u32>) = self.readers.iter().partition(|&&r| before(r));
            self.readers = stay;
            for seq in go {
                self.hand(false, seq, value);
            }
        } else if let Some(low) = low_writer {
            // One writer.
            let mut bits = INC | K | E;
            if arriving == Some((true, low)) {
                mine = true;
                if !self.writers.is_empty() {
                    bits |= W;
                }
            } else {
                if self.writers.len() > 1 || arriving.is_some_and(|a| a.0) {
                    bits |= W;
                }
                self.writers.retain(|&w| w != low);
                self.hand(true, low, bits);
            }
            value = bits;
        } else {
            return (0, false);
        }
        self.next_s = (s & COUNT).wrapping_add(value);
        (value, mine)
    }

    /// Keep `value` for the waiter of sequence `seq` to return with.
    fn hand(&mut self, writer: bool, seq: u32, value: u32) {
        if self.granted.len() >= GRANTS_MAX {
            // (Grants nobody came for: their threads are gone.)
            self.granted.remove(0);
        }
        self.granted.push((writer, seq, value));
    }

    /// `psynch_rw_rdlock`/`_wrlock` told `lgen` and the `S` word `s`.
    fn lock(&mut self, writer: bool, lgen: u32, s: u32) -> Lock {
        let seq = lgen & COUNT;
        // Granted while it waited (or while it was away, interrupted).
        if let Some(i) = self
            .granted
            .iter()
            .position(|g| g.0 == writer && g.1 == seq)
        {
            return Lock::Granted(self.granted.remove(i).2);
        }
        // Waiting already: this is its call made again.
        if self.waiters(writer).contains(&seq) {
            return Lock::Wait;
        }
        self.check_init(lgen);
        // A reader with only readers ahead overlaps their grant.
        if !writer
            && self.overlap
            && s & S_SAVED_W == 0
            && lgen & W == 0
            && (lower_eq(s, self.next_s) || higher_eq(self.last_s, s))
        {
            self.next_s = self.next_s.wrapping_add(INC);
            return Lock::Granted(INC | (self.next_s & 0xff) | M);
        }
        // An unlock was kept for it: the last one in does the granting.
        if self.prepost.0 != 0 && lower_eq(seq, self.prepost.1) {
            self.prepost.0 -= 1;
            if self.prepost.0 == 0 {
                let kept_s = self.prepost.2;
                self.prepost = (0, 0, S_INIT);
                self.init_cleared = false;
                let (value, mine) = self.grant(kept_s, Some((writer, seq)));
                if mine {
                    return Lock::Granted(value);
                }
            }
        }
        let queue = self.waiters(writer);
        let at = queue.partition_point(|&q| lower(q, seq));
        queue.insert(at, seq);
        Lock::Wait
    }

    /// `psynch_rw_unlock` told the `L` word before the unlock, the `U`
    /// word after it and the `S` word: what it returns.
    fn unlock(&mut self, lgen: u32, ugen: u32, s: u32) -> u32 {
        let reset = self.check_init(lgen);
        // An unlock older than one already handled: nothing to do.
        if self.last_unlock.is_some_and(|last| lower(ugen, last)) {
            return 0;
        }
        // The waiters the unlocker counted have to be here.
        let expected = steps(lgen, ugen);
        let here = self
            .readers
            .iter()
            .chain(&self.writers)
            .filter(|&&w| lower_eq(w, lgen))
            .count() as u32;
        if here == 0 || here < expected {
            if self.prepost.2 & S_INIT != 0 || higher_eq(s, self.prepost.2) {
                self.prepost = (expected.saturating_sub(here), lgen & COUNT, s);
                return lgen;
            }
            return 0;
        }
        if reset {
            self.init_cleared = false;
        }
        self.prepost = (0, 0, S_INIT);
        self.grant(s, None).0
    }
}

impl Queues {
    /// The queue of the object at `key`, of the kind `same` tells, made by
    /// `new` if there is none (or one of another kind nothing waits on).
    ///
    /// # Errors
    /// `EINVAL` for an object in use as another kind, `EAGAIN` with the
    /// table full or the kernel-memory limit reached.
    fn kind(
        &mut self,
        key: u64,
        quota: &Arc<Quota>,
        same: fn(&Kind) -> bool,
        new: fn() -> Kind,
    ) -> Result<&mut Kind, Errno> {
        // An object of another kind was there: its memory was made
        // something else, unless waiters of that kind are still owed
        // something (a condition variable's are not known here: it goes).
        if let Some(q) = self.by_key.get(&key)
            && !same(&q.kind)
        {
            if q.kind.used() && !matches!(q.kind, Kind::Cv(_)) {
                return Err(Errno::EINVAL);
            }
            self.by_key.remove(&key);
        }
        if !self.by_key.contains_key(&key) {
            if self.by_key.len() >= QUEUES_MAX {
                self.by_key.retain(|_, q| q.kind.used());
            }
            if self.by_key.len() >= QUEUES_MAX {
                return Err(Errno::EAGAIN);
            }
            let charge = Charge::take(quota, QUEUE_COST).ok_or(Errno::EAGAIN)?;
            self.by_key.insert(
                key,
                Queue {
                    kind: new(),
                    _charge: charge,
                },
            );
        }
        Ok(&mut self.by_key.get_mut(&key).expect("just there").kind)
    }

    fn cv(&mut self, key: u64, quota: &Arc<Quota>) -> Result<&mut Cv, Errno> {
        match self.kind(
            key,
            quota,
            |k| matches!(k, Kind::Cv(_)),
            || Kind::Cv(Cv::default()),
        )? {
            Kind::Cv(c) => Ok(c),
            _ => Err(Errno::EINVAL),
        }
    }

    fn mutex(&mut self, key: u64, quota: &Arc<Quota>) -> Result<&mut Mutex, Errno> {
        match self.kind(
            key,
            quota,
            |k| matches!(k, Kind::Mutex(_)),
            || Kind::Mutex(Mutex::default()),
        )? {
            Kind::Mutex(m) => Ok(m),
            _ => Err(Errno::EINVAL),
        }
    }

    fn rw(&mut self, key: u64, quota: &Arc<Quota>) -> Result<&mut Rw, Errno> {
        match self.kind(
            key,
            quota,
            |k| matches!(k, Kind::Rw(_)),
            || Kind::Rw(Box::default()),
        )? {
            Kind::Rw(r) => Ok(r),
            _ => Err(Errno::EINVAL),
        }
    }

    /// A waiter takes a drop of the mutex at `key`, if there is one: any
    /// (first-fit), or the one made for sequence `seq`.
    fn take_drop(&mut self, key: u64, firstfit: bool, seq: u32) -> bool {
        let Some(Kind::Mutex(m)) = self.by_key.get_mut(&key).map(|q| &mut q.kind) else {
            return false;
        };
        let took = if firstfit {
            m.tokens.checked_sub(1).map(|n| m.tokens = n).is_some()
        } else {
            m.grants
                .iter()
                .position(|&g| g == seq)
                .map(|i| m.grants.remove(i))
                .is_some()
        };
        if !m.used() {
            self.by_key.remove(&key);
        }
        took
    }
}

impl Kernel {
    /// Run `f` on the table holding the psynch object at `addr` and on what
    /// the object is found by there — the VM's table for an object in
    /// memory processes share, the caller's process's otherwise. Returns
    /// what `f` did and where the object's waiters park.
    fn darwin_psynch<R>(
        &self,
        cx: &ServiceCtx,
        mem: &GuestMemory,
        addr: u64,
        f: impl FnOnce(&mut Queues, u64) -> R,
    ) -> Result<(R, FutexKey), Errno> {
        let key = Self::futex_key(cx, mem, addr, false);
        if let FutexKey::Shared(pa) = key {
            let shared = &self.darwin_bootstrap.get_or_init(Default::default).psynch;
            return Ok((f(&mut shared.lock().unwrap(), pa), key));
        }
        let d = cx.cur.darwin.as_ref().ok_or(Errno::EINVAL)?;
        let mut st = d.state.lock().unwrap();
        Ok((f(&mut st.psynch, addr), key))
    }

    /// `psynch_mutexwait(mutex, mgen, ugen, tid, flags)`: wait for a drop
    /// of the mutex. Returns the mutex's sequence with `K` and `E`, which
    /// libpthread doesn't look at: under first-fit it tries for the lock
    /// again, under fair-share it has it.
    pub(super) fn darwin_mutexwait(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        mem: &GuestMemory,
    ) -> Call {
        let (seq, flags) = (a[1] as u32 & COUNT, a[4] as u32);
        let firstfit = flags & POLICY == FIRSTFIT;
        let took = self.darwin_psynch(cx, mem, a[0], |q, key| q.take_drop(key, firstfit, seq));
        match took {
            Err(e) => Call::fail(e),
            Ok((true, _)) => {
                Self::darwin_unpark(cx);
                Call::done(i64::from(seq | K | E), Post::Bsd)
            }
            Ok((false, key)) => {
                Self::darwin_park(cx, key);
                Call::done(0, Post::Bsd)
            }
        }
    }

    /// `psynch_mutexdrop(mutex, mgen, ugen, tid, flags)`: the mutex was
    /// unlocked with waiters. 0.
    pub(super) fn darwin_mutexdrop(&self, cx: &ServiceCtx, a: [u64; 8], mem: &GuestMemory) -> Call {
        match self.darwin_mutex_drop(cx, mem, a[0], a[2] as u32, a[4] as u32) {
            Ok(()) => Call::done(0, Post::Bsd),
            Err(e) => Call::fail(e),
        }
    }

    /// A drop of the mutex at `mutex`, unlocked with `U` word `ugen`:
    /// first-fit, one waiter is woken to take it; fair-share, the waiter
    /// after `ugen` has the mutex.
    fn darwin_mutex_drop(
        &self,
        cx: &ServiceCtx,
        mem: &GuestMemory,
        mutex: u64,
        ugen: u32,
        flags: u32,
    ) -> Result<(), Errno> {
        let firstfit = flags & POLICY == FIRSTFIT;
        let (made, key) = self.darwin_psynch(cx, mem, mutex, |q, key| {
            let m = q.mutex(key, &self.memory_quota)?;
            if firstfit {
                m.tokens = m.tokens.saturating_add(1);
            } else {
                let next = (ugen & COUNT).wrapping_add(INC);
                // (XNU keeps one: a second for the same waiter is a
                // mistake of the program's.)
                if !m.grants.contains(&next) {
                    if m.grants.len() >= GRANTS_MAX {
                        m.grants.remove(0);
                    }
                    m.grants.push(next);
                }
            }
            Ok::<(), Errno>(())
        })?;
        made?;
        self.darwin_wake(key, if firstfit { 1 } else { i64::from(i32::MAX) });
        Ok(())
    }

    /// `psynch_cvwait(cv, cvlsgen, cvugen, mutex, mugen, flags, sec, nsec)`:
    /// `PTHRW_INC` for `S` once a wake-up covers the waiter.
    pub(super) fn darwin_cvwait(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        mem: &GuestMemory,
    ) -> Call {
        let place = a[1] as u32 & COUNT;
        let call = (a[0], place);
        let Some(d) = cx.cur.darwin.as_mut() else {
            return Call::fail(Errno::EINVAL);
        };
        if d.cv_wait != Some(call) {
            // The wait's first run. (`S` at or past its place: no such
            // waiter.)
            if higher_eq((a[1] >> 32) as u32, place) {
                return Call::fail(Errno::EINVAL);
            }
            d.cv_wait = Some(call);
            // The mutex it unlocked has waiters to wake: the kernel's to
            // do, before the thread waits.
            if a[3] != 0 {
                let (ugen, flags) = ((a[4] >> 32) as u32, a[5] as u32);
                if let Err(e) = self.darwin_mutex_drop(cx, mem, a[3], ugen, flags) {
                    return Self::darwin_cv_done(cx, Call::fail(e));
                }
            }
        }
        let ns = (a[6] as i64)
            .max(0)
            .unsigned_abs()
            .saturating_mul(1_000_000_000)
            .saturating_add(a[7] & 0x3fff_ffff);
        let deadline = Self::darwin_deadline(cx, (ns != 0).then_some(ns));
        let covered = self.darwin_psynch(cx, mem, a[0], |q, key| {
            q.cv(key, &self.memory_quota)
                .map(|cv| lower_eq(place, cv.u))
        });
        let (covered, key) = match covered {
            Ok((Ok(covered), key)) => (covered, key),
            Ok((Err(e), _)) | Err(e) => return Self::darwin_cv_done(cx, Call::fail(e)),
        };
        if covered {
            return Self::darwin_cv_done(cx, Call::done(i64::from(INC), Post::Bsd));
        }
        if Self::darwin_expired(deadline) {
            return Self::darwin_cv_done(cx, Call::fail(Errno::ETIMEDOUT));
        }
        Self::darwin_park(cx, key);
        Call::done(0, Post::Bsd)
    }

    /// The caller's condition wait returns `call`.
    fn darwin_cv_done(cx: &mut ServiceCtx, call: Call) -> Call {
        Self::darwin_unpark(cx);
        if let Some(d) = cx.cur.darwin.as_mut() {
            d.cv_wait = None;
        }
        call
    }

    /// `psynch_cvsignal(cv, cvlsgen, cvugen, thread, mugen, mutex, flags)`
    /// and `psynch_cvbroad(cv, cvlsgen, cvudgen, flags, mutex, mugen,
    /// tid)`: hand out the wake-up(s), wake the waiters to look.
    pub(super) fn darwin_cvsignal(
        &self,
        cx: &ServiceCtx,
        a: [u64; 8],
        all: bool,
        mem: &GuestMemory,
    ) -> Call {
        let (l, s) = (a[1] as u32 & COUNT, (a[1] >> 32) as u32 & COUNT);
        // The U the caller started from (a broadcast's is the high word).
        let u = if all {
            (a[2] >> 32) as u32
        } else {
            a[2] as u32
        } & COUNT;
        let new_u = if all {
            l
        } else if lower(u, s) {
            // U behind S (waiters timed out): one past those gone.
            s.wrapping_add(INC)
        } else {
            u.wrapping_add(INC)
        };
        let made = self.darwin_psynch(cx, mem, a[0], |q, key| {
            q.cv(key, &self.memory_quota)
                .map(|cv| cv.u = later(cv.u, new_u))
        });
        match made {
            Ok((Ok(()), key)) => {
                self.darwin_wake(key, i64::from(i32::MAX));
                Call::done(0, Post::Bsd)
            }
            Ok((Err(e), _)) | Err(e) => Call::fail(e),
        }
    }

    /// `psynch_cvclrprepost(cv, cvgen, cvugen, cvsgen, prepocnt, preposeq,
    /// flags)`: every waiter has gone (`L` = `S`): forget the variable, so
    /// one made again at its address starts afresh.
    pub(super) fn darwin_cvclrprepost(
        &self,
        cx: &ServiceCtx,
        a: [u64; 8],
        mem: &GuestMemory,
    ) -> Call {
        let l = a[1] as u32 & COUNT;
        let _ = self.darwin_psynch(cx, mem, a[0], |q, key| {
            if let Some(Kind::Cv(cv)) = q.by_key.get(&key).map(|q| &q.kind)
                && lower_eq(l, cv.u)
            {
                q.by_key.remove(&key);
            }
        });
        Call::done(0, Post::Bsd)
    }

    /// `psynch_rw_rdlock`/`psynch_rw_wrlock(rwlock, lgenval, ugenval,
    /// rw_wc, flags)`: wait for the lock. Returns what the caller is to
    /// add to the lock's `S` word, with the bits its `L` word is to have.
    pub(super) fn darwin_rw_lock(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        writer: bool,
        mem: &GuestMemory,
    ) -> Call {
        let (lgen, s) = (a[1] as u32, a[3] as u32);
        let did = self.darwin_psynch(cx, mem, a[0], |q, key| {
            let rw = q.rw(key, &self.memory_quota)?;
            let before = rw.granted.len();
            let did = rw.lock(writer, lgen, s);
            // (It may have granted the lock to others as it came.)
            Ok::<_, Errno>((did, rw.granted.len() > before))
        });
        let (did, woke, key) = match did {
            Ok((Ok((did, woke)), key)) => (did, woke, key),
            Ok((Err(e), _)) | Err(e) => return Call::fail(e),
        };
        if woke {
            self.darwin_wake(key, i64::from(i32::MAX));
        }
        match did {
            Lock::Granted(value) => {
                Self::darwin_unpark(cx);
                Call::done(i64::from(value), Post::Bsd)
            }
            Lock::Wait => {
                Self::darwin_park(cx, key);
                Call::done(0, Post::Bsd)
            }
        }
    }

    /// `psynch_rw_unlock(rwlock, lgenval, ugenval, rw_wc, flags)`: the
    /// lock was unlocked with waiters. Returns the bits of the grant made
    /// (which libpthread doesn't look at).
    pub(super) fn darwin_rw_unlock(&self, cx: &ServiceCtx, a: [u64; 8], mem: &GuestMemory) -> Call {
        let (lgen, ugen, s) = (a[1] as u32, a[2] as u32, a[3] as u32);
        let did = self.darwin_psynch(cx, mem, a[0], |q, key| {
            q.rw(key, &self.memory_quota)
                .map(|rw| rw.unlock(lgen, ugen, s))
        });
        match did {
            Ok((Ok(value), key)) => {
                self.darwin_wake(key, i64::from(i32::MAX));
                Call::done(i64::from(value), Post::Bsd)
            }
            Ok((Err(e), _)) | Err(e) => Call::fail(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequences_compare_across_the_wrap() {
        assert!(lower_eq(0x100, 0x200));
        assert!(lower_eq(0x200, 0x200));
        assert!(!lower_eq(0x300, 0x200));
        assert!(lower_eq(0xffff_ff00, 0x100));
        assert_eq!(later(0xffff_ff00, 0x100), 0x100);
        // The bits below the count don't matter.
        assert!(lower_eq(0x101, 0x100));
        assert!(!lower(0x101, 0x100));
        assert_eq!(steps(0x500, 0x200), 3);
        assert_eq!(steps(0x200, 0x500), 3);
        assert_eq!(steps(0x100, 0xffff_ff00), 2);
        assert_eq!(steps(0x7, 0x7), 0);
    }

    fn quota() -> Arc<Quota> {
        Quota::unlimited()
    }

    #[test]
    fn a_first_fit_drop_is_a_token_and_a_fair_share_drop_names_its_waiter() {
        let key = 0x1000;
        let mut q = Queues::default();
        assert!(!q.take_drop(key, true, 0x100));
        q.mutex(key, &quota()).unwrap().tokens += 2;
        assert!(q.take_drop(key, true, 0x100));
        assert!(q.take_drop(key, true, 0x900));
        assert!(!q.take_drop(key, true, 0x100));
        // Nothing left: the queue is gone.
        assert!(q.by_key.is_empty());
        q.mutex(key, &quota()).unwrap().grants.push(0x300);
        assert!(!q.take_drop(key, false, 0x200));
        assert!(q.take_drop(key, false, 0x300));
        assert!(q.by_key.is_empty());
    }

    #[test]
    fn an_object_in_use_is_one_kind_and_tables_are_bounded() {
        let key = 0x1000;
        let mut q = Queues::default();
        q.mutex(key, &quota()).unwrap().tokens = 1;
        assert_eq!(q.rw(key, &quota()).unwrap_err(), Errno::EINVAL);
        assert!(q.take_drop(key, true, 0));
        assert!(q.rw(key, &quota()).is_ok());
        // An idle lock's queue makes room; queues with waiters don't.
        let mut q = Queues::default();
        for i in 0..QUEUES_MAX as u64 {
            let rw = q.rw(i * 64, &quota()).unwrap();
            assert_eq!(rw.lock(true, 0x100 | K | W, 0), Lock::Wait);
        }
        let more = u64::MAX;
        assert_eq!(q.rw(more, &quota()).unwrap_err(), Errno::EAGAIN);
        q.rw(0, &quota()).unwrap().writers.clear();
        assert!(q.rw(more, &quota()).is_ok());
        // And a queue is charged to the kernel-memory limit.
        let small = Quota::new(QUEUE_COST);
        let mut q = Queues::default();
        assert!(q.cv(key, &small).is_ok());
        assert_eq!(q.cv(more, &small).unwrap_err(), Errno::EAGAIN);
        drop(q);
        assert_eq!(small.used(), 0);
    }

    /// libpthread's half of a read/write lock, as its sources describe it:
    /// the three words and what a thread does to them, one compare-and-swap
    /// at a time, to drive [`Rw`] the way the library does.
    #[derive(Debug, Clone, Copy)]
    struct Words {
        l: u32,
        s: u32,
        u: u32,
    }

    const U_BIT: u32 = 0x40;
    const S_I: u32 = 0x02;

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Step {
        /// Not holding the lock.
        Idle,
        /// In the kernel to lock: the call's `lgen` and `S` word.
        Locking(bool, u32, u32),
        /// Holding it (to write?).
        Held(bool),
    }

    /// The lock path in user memory: the lock, or the kernel call to make.
    fn user_lock(w: &mut Words, writer: bool) -> Step {
        let can = if writer {
            w.l & U_BIT != 0
        } else {
            w.l & (W | K) == 0
        };
        if can {
            if writer {
                w.l = (w.l & COUNT) | INIT | K | E;
            } else {
                w.l &= !U_BIT;
            }
            w.l = w.l.wrapping_add(INC);
            w.s = w.s.wrapping_add(INC);
            return Step::Held(writer);
        }
        let old = w.l;
        if writer {
            w.l |= K | W;
        } else {
            w.l &= !U_BIT;
        }
        w.l = w.l.wrapping_add(INC);
        if w.s & S_INIT != 0 {
            w.s = (w.s & 0xff & !S_INIT) | (old & COUNT);
        }
        Step::Locking(writer, w.l, w.s)
    }

    /// What a thread does with the value its lock call returned.
    fn user_granted(w: &mut Words, value: u32) {
        if value & M == 0 && w.s & S_I == 0 {
            return;
        }
        let mut bits = ((w.l | value) & 0xff) & !M;
        if value & K == 0 && w.l & W == 0 {
            bits &= !K;
        }
        if w.s & S_SAVED_W != 0 && bits & (W | E) == 0 {
            bits |= W | K;
        }
        w.l = (w.l & COUNT) | bits;
        w.s = w.s.wrapping_add(value & COUNT);
        if value & M == 0 {
            w.s &= COUNT;
        }
        w.s &= !S_SAVED_W;
    }

    /// The unlock path: the kernel call to make, if any (`lgen`, `ugen`,
    /// `S`).
    fn user_unlock(w: &mut Words) -> Option<(u32, u32, u32)> {
        if w.l & U_BIT != 0 {
            return None;
        }
        w.u = w.u.wrapping_add(INC);
        if w.u == w.l & COUNT {
            w.l = (w.l & COUNT) | INIT | U_BIT;
            w.s = (w.l & COUNT) | S_INIT;
            return None;
        }
        if w.l & (E | W | K) == 0 || w.u != w.s & COUNT {
            return None;
        }
        let old = w.l;
        w.l = (w.l & COUNT) | K;
        w.s |= S_I;
        if old & W != 0 {
            w.s |= S_SAVED_W;
        }
        Some((old, w.u, w.s))
    }

    /// Threads locking and unlocking one lock in every order a seeded
    /// shuffle makes: a writer is never in with anyone, and nobody is left
    /// waiting when all are done.
    #[test]
    fn readers_and_writers_take_turns_through_the_kernel() {
        // What the kernel was asked: waits, readers let in on a grant
        // already made, unlocks kept for waiters still to come.
        let (mut waited, mut overlapped, mut kept) = (0, 0, 0);
        for seed in 0..400u64 {
            let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            let mut next = |n: u64| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng % n
            };
            let threads = 2 + next(5) as usize;
            let mut words = Words {
                l: INIT | U_BIT,
                s: S_INIT,
                u: 0,
            };
            let mut rw = Rw::default();
            let mut step = vec![Step::Idle; threads];
            let mut left = vec![6u32; threads];
            let mut idle_rounds = 0;
            while left.iter().any(|&n| n != 0) || step.iter().any(|s| *s != Step::Idle) {
                let t = next(threads as u64) as usize;
                let before = (step.clone(), words.l, words.s, words.u);
                match step[t] {
                    Step::Idle if left[t] != 0 => {
                        left[t] -= 1;
                        step[t] = user_lock(&mut words, next(3) == 0);
                    }
                    Step::Idle => {}
                    Step::Locking(writer, lgen, s) => match rw.lock(writer, lgen, s) {
                        Lock::Granted(value) => {
                            overlapped += u32::from(value & M != 0);
                            user_granted(&mut words, value);
                            step[t] = Step::Held(writer);
                        }
                        Lock::Wait => waited += 1,
                    },
                    Step::Held(_) => {
                        step[t] = Step::Idle;
                        if let Some((lgen, ugen, s)) = user_unlock(&mut words) {
                            rw.unlock(lgen, ugen, s);
                            kept += u32::from(rw.prepost.0 != 0);
                        }
                    }
                }
                let writers = step.iter().filter(|s| **s == Step::Held(true)).count();
                let readers = step.iter().filter(|s| **s == Step::Held(false)).count();
                assert!(
                    writers == 0 || (writers == 1 && readers == 0),
                    "seed {seed}: {step:?} {words:x?} {rw:?}"
                );
                // Everybody waiting in the kernel with nobody in: stuck.
                if before == (step.clone(), words.l, words.s, words.u) {
                    idle_rounds += 1;
                } else {
                    idle_rounds = 0;
                }
                assert!(
                    idle_rounds < 10_000,
                    "seed {seed}: stuck at {step:?} {words:x?} {rw:?}"
                );
            }
            assert!(!rw.used(), "seed {seed}: {rw:?}");
        }
        assert!(
            waited > 1000 && overlapped > 10 && kept > 100,
            "{waited} {overlapped} {kept}"
        );
    }
}
