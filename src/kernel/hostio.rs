//! Reads from host sources that can block a host thread (the guest's stdin
//! including a host terminal), done off the scheduler's thread
//! so that a guest waiting for input never holds the machine in the host
//! kernel: a snapshot request, a time limit, the other tasks all go on
//! while it waits (docs/snapshot.md § 2.1).
//!
//! A guest `read` hands the host read to a helper thread and *blocks*
//! (re-traps) as any blocking call does; the helper reads at most what the
//! guest asked for — never ahead, so a `while read` loop around `nixvm run`
//! keeps its input — and wakes the scheduler when it has an answer, which
//! the re-issued `read` takes. A snapshot taken meanwhile rewinds the
//! `read` like any other blocked call; what the helper had read and the
//! guest hadn't taken yet is saved with the machine
//! ([`HostStdin::unread`]) and read first after a restore.
//!
//! Writes to the host stdout and stderr ([`HostOut`]) likewise: a guest
//! write goes into a bounded buffer and returns, and a helper thread hands
//! it to the host, so a host stream that blocks (a full pipe) holds the
//! guest's writer — it blocks, or gets `EAGAIN`, once the buffer is full —
//! and never the scheduler. What's buffered when a snapshot is taken is
//! saved with the machine and written first after a restore.
//!
//! In the browser (no threads) reads and writes are made in place, as they
//! always were.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::sync::{Arc, Condvar, Mutex};

use super::snapshot::SnapCtl;

/// How long a new read waits for the helper's answer in place before the
/// guest's call blocks: a source with data ready (a file, a full pipe)
/// answers well within it, so piped input doesn't pay a scheduler round
/// trip per read.
#[cfg(not(target_arch = "wasm32"))]
const INLINE_WAIT: std::time::Duration = std::time::Duration::from_millis(20);

/// What a guest read of the host stdin gets now.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum HostRead {
    /// These bytes (at most what was asked for).
    Data(Vec<u8>),
    /// End of input (this time: a terminal's next read may have more).
    Eof,
    /// The host read failed.
    Error,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    /// Not yet: the guest's call blocks, and is woken when there's an
    /// answer.
    Pending,
}

enum Source {
    Reader(Box<dyn Read + Send>),
    #[cfg(any(unix, nixvm_linux))]
    Descriptor(Box<dyn oscall::AsHandle + Send>),
}

#[cfg(not(target_arch = "wasm32"))]
impl Source {
    fn read(&mut self, inner: &Inner, bytes: &mut [u8]) -> std::io::Result<usize> {
        #[cfg(not(any(unix, nixvm_linux)))]
        let _ = inner;
        match self {
            Self::Reader(reader) => reader.read(bytes),
            #[cfg(any(unix, nixvm_linux))]
            Self::Descriptor(fd) => {
                use oscall::event::{Interest, Readiness, poll, unix::poll_entry};

                // Lazily allocate one private pipe per active stdin. Dropping
                // its writer wakes poll even if the terminal never gets input.
                let wake = {
                    let mut st = inner.st.lock().unwrap();
                    if st.closed || st.want.is_none() {
                        return Err(std::io::ErrorKind::Interrupted.into());
                    }
                    if st.interrupt.is_none() {
                        let (rx, tx) = oscall::io::pipe()?;
                        st.interrupt = Some((Arc::new(rx), tx));
                    }
                    Arc::clone(&st.interrupt.as_ref().unwrap().0)
                };
                let mut entries = [
                    poll_entry(&**fd, Interest::READABLE),
                    poll_entry(&*wake, Interest::READABLE),
                ];
                poll(&mut entries, None)?;
                if entries[1].readiness() != Readiness::empty() {
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                // Bypass std::io::Stdin's shared read-ahead buffer. The
                // replacement process must get every byte we didn't request.
                Ok(oscall::io::read(&**fd, bytes)?)
            }
        }
    }
}

#[derive(Default)]
#[allow(clippy::struct_excessive_bools)] // independent one-shot flags
struct State {
    /// The host source, while the helper isn't reading it.
    source: Option<Source>,
    /// Closing the writer cancels the helper's wait for stdin.
    #[cfg(any(unix, nixvm_linux))]
    interrupt: Option<(Arc<oscall::OwnedHandle>, oscall::OwnedHandle)>,
    /// A read the helper is to make (or is making): at most this many bytes.
    want: Option<usize>,
    /// Bytes read and not taken by the guest yet.
    buf: VecDeque<u8>,
    /// The helper's last read found the end of input (once).
    eof: bool,
    /// The helper's last read failed (once).
    error: bool,
    /// The helper thread runs.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    helper: bool,
    /// The owner is gone: the helper ends.
    closed: bool,
}

struct Inner {
    st: Mutex<State>,
    cv: Condvar,
    /// The scheduler's idle sleep, woken when an answer comes.
    waker: Mutex<Option<Arc<SnapCtl>>>,
}

/// The guest's stdin, read off-thread (see the module docs).
pub(super) struct HostStdin {
    inner: Arc<Inner>,
}

impl HostStdin {
    pub(super) fn standard() -> Self {
        #[cfg(any(unix, nixvm_linux))]
        {
            let fd = oscall::io::stdin().expect("Unix stdin is descriptor 0");
            Self::from_source(Source::Descriptor(Box::new(fd)))
        }
        #[cfg(not(any(unix, nixvm_linux)))]
        Self::new(Box::new(std::io::stdin()))
    }

    pub(super) fn new(source: Box<dyn Read + Send>) -> Self {
        Self::from_source(Source::Reader(source))
    }

    fn from_source(source: Source) -> Self {
        Self {
            inner: Arc::new(Inner {
                st: Mutex::new(State {
                    source: Some(source),
                    ..State::default()
                }),
                cv: Condvar::new(),
                waker: Mutex::new(None),
            }),
        }
    }

    /// Wake `ctl`'s idle scheduler when a read completes.
    pub(super) fn set_waker(&self, ctl: Arc<SnapCtl>) {
        *self.inner.waker.lock().unwrap() = Some(ctl);
    }

    /// Bytes read from the host and not taken by the guest yet.
    pub(super) fn unread(&self) -> Vec<u8> {
        self.inner.st.lock().unwrap().buf.iter().copied().collect()
    }

    /// [`Self::unread`], taken: the guest's input comes another way from
    /// now on (the interactive terminal's buffer), these bytes first.
    pub(super) fn take_unread(&self) -> Vec<u8> {
        self.inner.st.lock().unwrap().buf.drain(..).collect()
    }

    /// Called with the guest stopped for a live handoff. Cancel any queued
    /// request and wait for the helper to publish data it already consumed.
    /// A custom reader or a read already in the OS may be uninterruptible.
    #[cfg(any(unix, nixvm_linux))]
    pub(super) fn quiesce(&self) -> std::io::Result<()> {
        let mut st = self.inner.st.lock().unwrap();
        let want = st.want.take();
        st.interrupt = None;
        let (mut st, _) = self
            .inner
            .cv
            .wait_timeout_while(st, std::time::Duration::from_secs(1), |st| {
                st.source.is_none()
            })
            .unwrap();
        if st.source.is_none() {
            // Abandon this handoff. The outstanding read still belongs to
            // the original VM and its result will wake the scheduler.
            st.want = want;
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        Ok(())
    }

    /// Put `bytes` before whatever the source has: they're read first.
    pub(super) fn preload(&self, bytes: &[u8]) {
        let mut st = self.inner.st.lock().unwrap();
        for &b in bytes.iter().rev() {
            st.buf.push_front(b);
        }
    }

    /// A host read is under way, or an answer waits to be taken: the
    /// scheduler must look again rather than call the machine stuck.
    pub(super) fn busy(&self) -> bool {
        let st = self.inner.st.lock().unwrap();
        st.want.is_some() || !st.buf.is_empty() || st.eof || st.error
    }

    /// The guest reads up to `count` bytes. `snap_pending` cuts the in-place
    /// wait short when a snapshot is asked for.
    pub(super) fn read(&self, count: usize, snap_pending: &dyn Fn() -> bool) -> HostRead {
        let count = count.clamp(1, 1 << 20);
        let mut st = self.inner.st.lock().unwrap();
        if let Some(r) = Self::answer(&mut st, count) {
            return r;
        }
        #[cfg(target_arch = "wasm32")]
        {
            // No threads: read in place.
            let _ = snap_pending;
            let Some(Source::Reader(src)) = st.source.as_mut() else {
                return HostRead::Error;
            };
            let mut tmp = vec![0u8; count];
            return match src.read(&mut tmp) {
                Ok(0) => HostRead::Eof,
                Ok(n) => {
                    tmp.truncate(n);
                    HostRead::Data(tmp)
                }
                Err(_) => HostRead::Error,
            };
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if st.want.is_some() {
                // A read is already under way (the call was issued again
                // after a snapshot rewound it, or by another thread).
                return HostRead::Pending;
            }
            st.want = Some(count);
            if !st.helper {
                st.helper = true;
                let inner = Arc::clone(&self.inner);
                let spawned = std::thread::Builder::new()
                    .name("nixvm-stdin".into())
                    .spawn(move || helper(&inner));
                if spawned.is_err() {
                    st.helper = false;
                    st.want = None;
                    return HostRead::Error;
                }
            }
            self.inner.cv.notify_all();
            // Give a source with data ready the chance to answer now.
            let deadline = std::time::Instant::now() + INLINE_WAIT;
            loop {
                if let Some(r) = Self::answer(&mut st, count) {
                    return r;
                }
                let now = std::time::Instant::now();
                if now >= deadline || snap_pending() {
                    return HostRead::Pending;
                }
                let slice = (deadline - now).min(std::time::Duration::from_millis(1));
                st = self.inner.cv.wait_timeout(st, slice).unwrap().0;
            }
        }
    }

    /// What's there for a read of `count` bytes, if anything.
    fn answer(st: &mut State, count: usize) -> Option<HostRead> {
        if !st.buf.is_empty() {
            let n = count.min(st.buf.len());
            return Some(HostRead::Data(st.buf.drain(..n).collect()));
        }
        if std::mem::take(&mut st.eof) {
            return Some(HostRead::Eof);
        }
        if std::mem::take(&mut st.error) {
            return Some(HostRead::Error);
        }
        None
    }
}

impl Drop for HostStdin {
    fn drop(&mut self) {
        let mut st = self.inner.st.lock().unwrap();
        st.closed = true;
        #[cfg(any(unix, nixvm_linux))]
        {
            st.interrupt = None;
        }
        self.inner.cv.notify_all();
    }
}

/// The helper thread: make each read asked for, and say so.
#[cfg(not(target_arch = "wasm32"))]
fn helper(inner: &Inner) {
    loop {
        let (mut src, want) = {
            let mut st = inner.st.lock().unwrap();
            loop {
                if st.closed {
                    st.helper = false;
                    return;
                }
                // Asked for, and the last answer was taken.
                if let Some(w) = st.want
                    && st.buf.is_empty()
                    && !st.eof
                    && !st.error
                    && let Some(src) = st.source.take()
                {
                    break (src, w);
                }
                st = inner.cv.wait(st).unwrap();
            }
        };
        let mut tmp = vec![0u8; want];
        let got = src.read(inner, &mut tmp);
        {
            let mut st = inner.st.lock().unwrap();
            st.source = Some(src);
            st.want = None;
            match got {
                Ok(0) => st.eof = true,
                Ok(n) => st.buf.extend(&tmp[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => st.error = true,
            }
            inner.cv.notify_all();
        }
        if let Some(w) = inner.waker.lock().unwrap().as_ref() {
            w.poke();
        }
    }
}

// ---- stdout and stderr -----------------------------------------------------

/// How many bytes written to one host stream (stdout or stderr) may wait
/// for the host: a pipe's worth, Linux's default pipe size. A guest write
/// past it blocks (or is `EAGAIN` with `O_NONBLOCK`) until the host takes
/// some.
pub(super) const OUT_CAPACITY: usize = 64 << 10;

/// What a guest write to the host stdout or stderr got.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum OutWrite {
    /// This many bytes were taken (at least 1): the host gets them in order.
    Taken(usize),
    /// None: the stream's buffer is full until the host takes some.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    Full,
    /// The host stream failed (a closed pipe): nothing more goes to it.
    Error,
}

#[derive(Default)]
#[allow(clippy::struct_excessive_bools)] // helper lifecycle and an independent wakeup
struct OutState {
    /// Each stream's sink (0 stdout, 1 stderr), while the helper isn't
    /// writing to it.
    sinks: [Option<Box<dyn Write + Send>>; 2],
    /// In-memory captures for Vm::pump must run on the pumping thread.
    inline: [bool; 2],
    /// What's written and not yet taken by the host, in the order the guest
    /// wrote it: (stream, bytes, how much of them the host has).
    queue: VecDeque<(usize, Vec<u8>, usize)>,
    /// Bytes in `queue` per stream (not yet taken by the host).
    queued: [usize; 2],
    /// A full stream became writable (or failed) since the last retry.
    writable_event: bool,
    /// A stream whose sink failed: what's left of it is dropped.
    failed: [bool; 2],
    /// `O_NONBLOCK` on each stream (all the guest's descriptors of it share
    /// it, as they share an open file description).
    nonblock: [bool; 2],
    /// The helper thread runs.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    helper: bool,
    /// The helper is writing the queue's front.
    writing: bool,
    /// The owner is gone: the helper ends once the queue is written.
    closed: bool,
    /// A restored machine's output the host hadn't taken: queued before
    /// anything else once the machine runs (by then its sinks are set).
    held: Vec<(usize, Vec<u8>)>,
}

struct OutInner {
    st: Mutex<OutState>,
    cv: Condvar,
    /// The scheduler's idle sleep, woken when the host takes some.
    waker: Mutex<Option<Arc<SnapCtl>>>,
}

/// The guest's stdout and stderr, written to the host off-thread: a write
/// the host stream can't take now (a full pipe) never holds the scheduler.
/// A guest write is taken into a bounded buffer and returns; a helper
/// thread hands the buffer to the host in order. What's in it when a
/// snapshot is taken is saved ([`HostOut::unwritten`]) and written first
/// after a restore.
pub(super) struct HostOut {
    inner: Arc<OutInner>,
}

impl HostOut {
    pub(super) fn new(stdout: Box<dyn Write + Send>, stderr: Box<dyn Write + Send>) -> Self {
        Self {
            inner: Arc::new(OutInner {
                st: Mutex::new(OutState {
                    sinks: [Some(stdout), Some(stderr)],
                    ..OutState::default()
                }),
                cv: Condvar::new(),
                waker: Mutex::new(None),
            }),
        }
    }

    /// Wake `ctl`'s idle scheduler when the host takes some.
    pub(super) fn set_waker(&self, ctl: Arc<SnapCtl>) {
        *self.inner.waker.lock().unwrap() = Some(ctl);
    }

    /// Replace stream `s`'s sink (0 stdout, 1 stderr), once what's queued
    /// for the old one is written.
    pub(super) fn set_sink(&self, s: usize, w: Box<dyn Write + Send>, inline: bool) {
        self.drain();
        let mut st = self.inner.st.lock().unwrap();
        st.sinks[s] = Some(w);
        st.inline[s] = inline;
        st.failed[s] = false;
    }

    /// Stream `s`'s `O_NONBLOCK`.
    pub(super) fn nonblock(&self, s: usize) -> bool {
        self.inner.st.lock().unwrap().nonblock[s]
    }

    pub(super) fn set_nonblock(&self, s: usize, nb: bool) {
        self.inner.st.lock().unwrap().nonblock[s] = nb;
    }

    /// Whether a write to stream `s` would take something now (or fail at
    /// once): `poll`'s `POLLOUT`.
    pub(super) fn writable(&self, s: usize) -> bool {
        let st = self.inner.st.lock().unwrap();
        st.failed[s] || st.queued[s] < OUT_CAPACITY
    }

    /// How many bytes a write to stream `s` would take now: what is left of
    /// its buffer, or any number for a sink written in place (and for a
    /// failed stream, whose write answers the failure). A writer copies no
    /// more than this out of the guest for one [`Self::write`].
    pub(super) fn room(&self, s: usize) -> usize {
        let st = self.inner.st.lock().unwrap();
        if st.failed[s] || st.inline[s] || cfg!(target_arch = "wasm32") {
            return usize::MAX;
        }
        OUT_CAPACITY.saturating_sub(st.queued[s])
    }

    /// The host is still to take some: the scheduler must look again rather
    /// than call a writer waiting for room stuck.
    pub(super) fn busy(&self) -> bool {
        !self.inner.st.lock().unwrap().queue.is_empty()
    }

    /// A writer may have parked just before the helper emptied the queue.
    /// Give it another turn even if `busy` is already false. Consume the
    /// event once so an unrelated deadlock is still detected.
    pub(super) fn take_writable_event(&self) -> bool {
        std::mem::take(&mut self.inner.st.lock().unwrap().writable_event)
    }

    /// The guest writes `data` to stream `s`: as much of it as there's room
    /// for is taken.
    pub(super) fn write(&self, s: usize, data: &[u8]) -> OutWrite {
        if !self.inner.st.lock().unwrap().held.is_empty() {
            self.release();
        }
        let mut st = self.inner.st.lock().unwrap();
        if st.failed[s] {
            return OutWrite::Error;
        }
        if data.is_empty() {
            return OutWrite::Taken(0);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if !st.inline[s] {
            let room = OUT_CAPACITY.saturating_sub(st.queued[s]);
            if room == 0 {
                return OutWrite::Full;
            }
            let n = room.min(data.len());
            Self::push(&mut st, s, &data[..n]);
            if !st.helper {
                st.helper = true;
                let inner = Arc::clone(&self.inner);
                let spawned = std::thread::Builder::new()
                    .name("nixvm-stdout".into())
                    .spawn(move || out_helper(&inner));
                if spawned.is_err() {
                    st.helper = false;
                    st.failed[s] = true;
                    return OutWrite::Error;
                }
            }
            self.inner.cv.notify_all();
            return OutWrite::Taken(n);
        }
        // wasm has no helper threads. On native targets, Vm's capture
        // also needs to set the calling vCPU's thread-local yield deadline.
        let Some(sink) = st.sinks[s].as_mut() else {
            return OutWrite::Error;
        };
        if sink.write_all(data).and_then(|()| sink.flush()).is_ok() {
            OutWrite::Taken(data.len())
        } else {
            st.failed[s] = true;
            OutWrite::Error
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    fn push(st: &mut OutState, s: usize, data: &[u8]) {
        st.queued[s] += data.len();
        // Runs of writes to one stream go out as one host write (but not
        // into the one the helper is writing: what's there is spoken for).
        let in_flight = st.writing && st.queue.len() == 1;
        if let Some(back) = st.queue.back_mut()
            && back.0 == s
            && back.1.len() < OUT_CAPACITY
            && !in_flight
        {
            back.1.extend_from_slice(data);
        } else {
            st.queue.push_back((s, data.to_vec(), 0));
        }
    }

    /// Wait until the host has taken everything written (or failed): at the
    /// end of a run, so nothing the guest wrote is left behind.
    pub(super) fn drain(&self) {
        let mut st = self.inner.st.lock().unwrap();
        while !st.queue.is_empty() && st.helper {
            st = self.inner.cv.wait(st).unwrap();
        }
    }

    /// What the guest wrote and the host hasn't taken yet, in order, as
    /// (stream, bytes). What's in a host write under way counts as taken:
    /// the host has it (and this machine's run hands it over whatever a
    /// snapshot does).
    pub(super) fn unwritten(&self) -> Vec<(usize, Vec<u8>)> {
        let st = self.inner.st.lock().unwrap();
        let skip = usize::from(st.writing);
        st.held
            .iter()
            .cloned()
            .chain(
                st.queue
                    .iter()
                    .skip(skip)
                    .map(|(s, b, done)| (*s, b[*done..].to_vec())),
            )
            .filter(|(_, b)| !b.is_empty())
            .collect()
    }

    /// Forget what the host hasn't taken (the machine moved on elsewhere,
    /// with it in its snapshot): only the part the helper is writing now
    /// still goes.
    pub(super) fn discard(&self) {
        let mut st = self.inner.st.lock().unwrap();
        let keep = usize::from(st.writing);
        while st.queue.len() > keep {
            if let Some((s, b, done)) = st.queue.pop_back() {
                st.queued[s] -= b.len() - done;
            }
        }
        self.inner.cv.notify_all();
    }

    /// Hold `chunks` (a restored machine's [`HostOut::unwritten`]): they go
    /// out first once the machine runs ([`HostOut::release`]), to the sinks
    /// it has by then.
    pub(super) fn preload(&self, chunks: Vec<(usize, Vec<u8>)>) {
        self.inner.st.lock().unwrap().held = chunks;
    }

    /// Queue what [`HostOut::preload`] held, ahead of anything written.
    pub(super) fn release(&self) {
        let held = std::mem::take(&mut self.inner.st.lock().unwrap().held);
        for (s, b) in held {
            let s = s & 1;
            let mut done = 0;
            while done < b.len() {
                match self.write(s, &b[done..]) {
                    OutWrite::Taken(n) => done += n,
                    OutWrite::Full => self.wait_for_room(s),
                    OutWrite::Error => break,
                }
            }
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    fn wait_for_room(&self, s: usize) {
        let mut st = self.inner.st.lock().unwrap();
        while st.queued[s] >= OUT_CAPACITY && !st.failed[s] && st.helper {
            st = self.inner.cv.wait(st).unwrap();
        }
    }
}

impl Drop for HostOut {
    fn drop(&mut self) {
        // The helper writes what's left, then ends.
        let mut st = self.inner.st.lock().unwrap();
        st.closed = true;
        self.inner.cv.notify_all();
    }
}

/// The stdout/stderr helper thread: hand the queue to the host in order.
#[cfg(not(target_arch = "wasm32"))]
fn out_helper(inner: &OutInner) {
    loop {
        let (s, mut sink, data) = {
            let mut st = inner.st.lock().unwrap();
            loop {
                if let Some((s, b, done)) = st.queue.front() {
                    let (s, data) = (*s, b[*done..].to_vec());
                    if let Some(sink) = st.sinks[s].take() {
                        st.writing = true;
                        break (s, sink, data);
                    }
                    // (A sink being replaced: wait for it.)
                } else if st.closed {
                    st.helper = false;
                    inner.cv.notify_all();
                    return;
                }
                st = inner.cv.wait(st).unwrap();
            }
        };
        // One host write (as much as it takes), then the bookkeeping.
        let got = match sink.write(&data) {
            Ok(0) => Err(()),
            Ok(n) => {
                if n == data.len() {
                    sink.flush().map(|()| n).map_err(|_| ())
                } else {
                    Ok(n)
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => Ok(0),
            Err(_) => Err(()),
        };
        {
            let mut st = inner.st.lock().unwrap();
            st.sinks[s] = Some(sink);
            st.writing = false;
            if st.queued[s] >= OUT_CAPACITY && got != Ok(0) {
                st.writable_event = true;
            }
            if let Ok(n) = got {
                st.queued[s] -= n;
                if let Some(front) = st.queue.front_mut() {
                    front.2 += n;
                    if front.2 >= front.1.len() {
                        st.queue.pop_front();
                    }
                }
            } else {
                // The stream is gone: drop what's left of it.
                st.failed[s] = true;
                st.queue.retain(|(q, ..)| *q != s);
                st.queued[s] = 0;
            }
            inner.cv.notify_all();
        }
        if let Some(w) = inner.waker.lock().unwrap().as_ref() {
            w.poke();
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    /// A source that answers only when told to.
    struct Gate(std::sync::mpsc::Receiver<Vec<u8>>);
    impl Read for Gate {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            match self.0.recv() {
                Ok(v) => {
                    let n = v.len().min(buf.len());
                    buf[..n].copy_from_slice(&v[..n]);
                    Ok(n)
                }
                Err(_) => Ok(0),
            }
        }
    }

    /// What `s` answers a read, issued again while the host read is out (as a
    /// blocked task's is): on a busy host the helper may take a while.
    fn answer(s: &HostStdin, max: usize) -> HostRead {
        for _ in 0..5000 {
            let got = s.read(max, &|| false);
            if got != HostRead::Pending {
                return got;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        HostRead::Pending
    }

    #[test]
    fn ready_data_is_read_in_place_and_never_ahead() {
        let s = HostStdin::new(Box::new(std::io::Cursor::new(b"hello world".to_vec())));
        assert_eq!(answer(&s, 5), HostRead::Data(b"hello".to_vec()));
        assert_eq!(s.unread(), b"");
        assert_eq!(answer(&s, 64), HostRead::Data(b" world".to_vec()));
        assert_eq!(answer(&s, 64), HostRead::Eof);
    }

    #[test]
    fn a_read_with_nothing_there_blocks_then_gets_its_answer() {
        let (tx, rx) = std::sync::mpsc::channel();
        let s = HostStdin::new(Box::new(Gate(rx)));
        let t0 = std::time::Instant::now();
        assert_eq!(s.read(8, &|| true), HostRead::Pending);
        assert!(t0.elapsed() < std::time::Duration::from_secs(1));
        assert!(s.busy());
        // Issued again while the host read is out: still pending.
        assert_eq!(s.read(8, &|| true), HostRead::Pending);
        tx.send(b"abc".to_vec()).unwrap();
        let mut got = HostRead::Pending;
        for _ in 0..500 {
            got = s.read(8, &|| true);
            if got != HostRead::Pending {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(got, HostRead::Data(b"abc".to_vec()));
        drop(tx);
        let mut got = HostRead::Pending;
        for _ in 0..500 {
            got = s.read(8, &|| true);
            if got != HostRead::Pending {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(got, HostRead::Eof);
    }

    #[test]
    fn preloaded_bytes_come_first() {
        let s = HostStdin::new(Box::new(std::io::Cursor::new(b"cd".to_vec())));
        s.preload(b"ab");
        assert_eq!(s.unread(), b"ab");
        assert_eq!(answer(&s, 8), HostRead::Data(b"ab".to_vec()));
        assert_eq!(answer(&s, 8), HostRead::Data(b"cd".to_vec()));
    }

    #[cfg(any(unix, nixvm_linux))]
    fn wait_for_helper(s: &HostStdin, ready: impl Fn(&State) -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !ready(&s.inner.st.lock().unwrap()) {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn handoff_stops_pending_pipe_input_and_retry_never_reads_ahead() {
        let (rx, tx) = oscall::io::pipe().unwrap();
        let peer = oscall::io::duplicate(&rx).unwrap();
        let s = HostStdin::from_source(Source::Descriptor(Box::new(rx)));
        for _ in 0..2 {
            assert_eq!(s.read(8, &|| true), HostRead::Pending);
            wait_for_helper(&s, |st| st.interrupt.is_some());
            s.quiesce().unwrap();
            assert!(!s.busy());
            assert_eq!(s.unread(), b"");
        }

        // A replacement can read from the same pipe. If the original VM
        // resumes instead, it must consume just the byte the guest asks for.
        assert_eq!(oscall::io::write(&tx, b"abcd").unwrap(), 4);
        drop(tx);
        let mut data = [0; 2];
        assert_eq!(oscall::io::read(&peer, &mut data[..1]).unwrap(), 1);
        assert_eq!(data[0], b'a');
        assert_eq!(s.read(1, &|| false), HostRead::Data(b"b".to_vec()));
        assert_eq!(oscall::io::read(&peer, &mut data).unwrap(), 2);
        assert_eq!(&data, b"cd");
        assert_eq!(s.read(8, &|| false), HostRead::Eof);
    }

    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn handoff_times_out_on_blocked_custom_reader_and_keeps_its_result() {
        let (tx, rx) = std::sync::mpsc::channel();
        let s = HostStdin::new(Box::new(Gate(rx)));
        assert_eq!(s.read(8, &|| true), HostRead::Pending);
        wait_for_helper(&s, |st| st.source.is_none());
        assert_eq!(
            s.quiesce().unwrap_err().kind(),
            std::io::ErrorKind::TimedOut
        );
        assert!(s.busy());
        std::thread::scope(|scope| {
            scope.spawn(|| {
                wait_for_helper(&s, |st| st.want.is_none());
                tx.send(b"xyz".to_vec()).unwrap();
            });
            s.quiesce().unwrap();
        });
        assert_eq!(s.unread(), b"xyz");
        assert_eq!(s.read(8, &|| false), HostRead::Data(b"xyz".to_vec()));
    }

    /// A sink that takes nothing until it's let go.
    type Gated = (Mutex<(bool, Vec<u8>)>, Condvar);
    #[derive(Clone, Default)]
    struct Held(Arc<Gated>);
    impl Write for Held {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            let mut st = self.0.0.lock().unwrap();
            while !st.0 {
                st = self.0.1.wait(st).unwrap();
            }
            st.1.extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    struct Broken;
    impl Write for Broken {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn output_the_host_doesnt_take_fills_a_bounded_buffer_and_is_kept() {
        let held = Held::default();
        let o = HostOut::new(Box::new(held.clone()), Box::new(held.clone()));
        assert_eq!(o.write(0, b"first"), OutWrite::Taken(5));
        // The helper is stuck writing "first": that counts as the host's.
        while !o.inner.st.lock().unwrap().writing {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(o.write(1, b"err"), OutWrite::Taken(3));
        let big = vec![b'x'; OUT_CAPACITY];
        assert_eq!(o.write(0, &big), OutWrite::Taken(OUT_CAPACITY - 5));
        assert_eq!(o.write(0, b"more"), OutWrite::Full);
        assert!(!o.writable(0));
        assert!(o.writable(1));
        assert!(o.busy());
        assert!(!o.take_writable_event());
        let un = o.unwritten();
        assert_eq!(un.len(), 2);
        assert_eq!(un[0], (1, b"err".to_vec()));
        assert_eq!(un[1].1.len(), OUT_CAPACITY - 5);
        // Let go: everything comes out, in order.
        held.0.0.lock().unwrap().0 = true;
        held.0.1.notify_all();
        o.drain();
        let got = held.0.0.lock().unwrap().1.clone();
        assert_eq!(&got[..8], b"firsterr");
        assert_eq!(got.len(), 8 + OUT_CAPACITY - 5);
        assert!(o.writable(0) && !o.busy());
        // A scheduler racing the last flush sees an empty queue and
        // still has to retry the guest's blocked write.
        assert!(o.take_writable_event());
        assert!(!o.take_writable_event());
    }

    #[test]
    fn a_failed_host_stream_fails_writes_and_restored_output_comes_first() {
        let o = HostOut::new(Box::new(Broken), Box::new(std::io::sink()));
        assert_eq!(o.write(0, b"x"), OutWrite::Taken(1));
        o.drain();
        assert_eq!(o.write(0, b"y"), OutWrite::Error);
        assert_eq!(o.write(1, b"fine"), OutWrite::Taken(4));
        let held = Held::default();
        held.0.0.lock().unwrap().0 = true;
        let o = HostOut::new(Box::new(held.clone()), Box::new(held.clone()));
        o.preload(vec![(0, b"old ".to_vec()), (1, b"err ".to_vec())]);
        assert_eq!(o.unwritten().len(), 2);
        assert_eq!(o.write(0, b"new"), OutWrite::Taken(3));
        o.drain();
        assert_eq!(held.0.0.lock().unwrap().1, b"old err new");
    }
}
