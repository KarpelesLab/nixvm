//! Reads from host sources that can block a host thread (the guest's stdin
//! when it isn't the interactive terminal), done off the scheduler's thread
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
//! In the browser (no threads) the read is made in place, as it always was.

use std::collections::VecDeque;
use std::io::Read;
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

#[derive(Default)]
#[allow(clippy::struct_excessive_bools)] // independent one-shot flags
struct State {
    /// The host source, while the helper isn't reading it.
    source: Option<Box<dyn Read + Send>>,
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
    pub(super) fn new(source: Box<dyn Read + Send>) -> Self {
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
            let Some(src) = st.source.as_mut() else {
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
        let got = src.read(&mut tmp);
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

    #[test]
    fn ready_data_is_read_in_place_and_never_ahead() {
        let s = HostStdin::new(Box::new(std::io::Cursor::new(b"hello world".to_vec())));
        assert_eq!(s.read(5, &|| false), HostRead::Data(b"hello".to_vec()));
        assert_eq!(s.unread(), b"");
        assert_eq!(s.read(64, &|| false), HostRead::Data(b" world".to_vec()));
        assert_eq!(s.read(64, &|| false), HostRead::Eof);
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
        assert_eq!(s.read(8, &|| false), HostRead::Data(b"ab".to_vec()));
        assert_eq!(s.read(8, &|| false), HostRead::Data(b"cd".to_vec()));
    }
}
