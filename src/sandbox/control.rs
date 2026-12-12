//! Controlling a running sandbox from outside its run: snapshot it (and
//! carry on, or stop — migration), stop it, change its CPUs and memory.
//!
//! * [`Controller`] is the in-process handle ([`Sandbox::controller`],
//!   [`RestoredSandbox::controller`]), usable from any thread.
//! * [`ControlSocket`] serves a [`Controller`] on a Unix-domain socket (the
//!   `nixvm run --control PATH` socket), and [`request`] is its client
//!   (`nixvm snapshot take`, `nixvm ctl`). See docs/snapshot.md § 5.
//!
//! [`Sandbox::controller`]: super::Sandbox::controller
//! [`RestoredSandbox::controller`]: super::RestoredSandbox::controller

use std::io::Write;
use std::sync::{Arc, Mutex};

use crate::kernel::{SnapshotHandle, SnapshotOptions};
use crate::resources::Resources;
use crate::snapshot::SnapshotError;

/// Where a run puts its machine's [`SnapshotHandle`] while it runs.
pub(crate) type Slot = Arc<Mutex<Option<SnapshotHandle>>>;

/// A handle on a sandbox's run, from another thread: snapshot it, stop it,
/// resize it. Clones share it; it outlives the run (its calls then fail
/// with [`SnapshotError::Busy`]: nothing runs).
#[derive(Debug, Clone)]
pub struct Controller {
    slot: Slot,
    resources: Resources,
}

impl Controller {
    pub(crate) fn new(slot: Slot, resources: Resources) -> Self {
        Self { slot, resources }
    }

    fn handle(&self) -> Result<SnapshotHandle, SnapshotError> {
        self.slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .ok_or_else(|| SnapshotError::Busy("the sandbox isn't running".into()))
    }

    /// Whether the machine runs now (a snapshot can be taken).
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.handle().is_ok_and(|h| h.is_running())
    }

    /// Wait up to `timeout` for the machine to be running; whether it is.
    #[must_use]
    pub fn wait_running(&self, timeout: std::time::Duration) -> bool {
        let end = std::time::Instant::now() + timeout;
        loop {
            if self.is_running() {
                return true;
            }
            if std::time::Instant::now() >= end {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Snapshot the running machine into `w`, and let it carry on. Blocks
    /// until it's written (the machine's CPUs come home within a scheduling
    /// quantum or so, even with a task waiting for input).
    pub fn snapshot(&self, w: impl Write + Send + 'static) -> Result<(), SnapshotError> {
        self.handle()?
            .request(Box::new(w), SnapshotOptions::default(), false)
    }

    /// Snapshot the running machine into `w`, and end its run: what moving
    /// it elsewhere does (the run returns
    /// [`VcpuError::Stopped`](crate::vcpu::VcpuError::Stopped)). If the
    /// snapshot fails, the machine carries on.
    pub fn snapshot_and_stop(&self, w: impl Write + Send + 'static) -> Result<(), SnapshotError> {
        self.handle()?
            .request(Box::new(w), SnapshotOptions::default(), true)
    }

    /// [`Controller::snapshot`] or, with `stop`,
    /// [`Controller::snapshot_and_stop`], taken as `opts` says (zstd, a
    /// digest).
    pub fn snapshot_with(
        &self,
        w: impl Write + Send + 'static,
        opts: SnapshotOptions,
        stop: bool,
    ) -> Result<(), SnapshotError> {
        self.handle()?.request(Box::new(w), opts, stop)
    }

    /// End the run with no snapshot (it returns
    /// [`VcpuError::Stopped`](crate::vcpu::VcpuError::Stopped)).
    pub fn stop(&self) -> Result<(), SnapshotError> {
        self.handle()?.stop()
    }

    /// The machine's CPUs and memory, to change while it runs.
    #[must_use]
    pub fn resources(&self) -> Resources {
        self.resources.clone()
    }
}

/// A byte size with an optional `K`/`M`/`G` suffix (powers of 1024).
#[must_use]
pub fn parse_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, shift) = match s.chars().last()? {
        'k' | 'K' => (&s[..s.len() - 1], 10),
        'm' | 'M' => (&s[..s.len() - 1], 20),
        'g' | 'G' => (&s[..s.len() - 1], 30),
        _ => (s, 0),
    };
    num.trim()
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(1 << shift))
}

#[cfg(unix)]
pub use socket::{ControlSocket, request};

#[cfg(unix)]
mod socket {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::Controller;

    /// The longest request line read.
    const MAX_LINE: u64 = 4096;

    /// A [`Controller`] served on a Unix-domain socket until dropped (the
    /// socket file is removed then).
    ///
    /// The socket is mode 0600, and a connection from another user than the
    /// socket's owner is refused (its peer credentials are checked). One
    /// request per connection, a line of text:
    ///
    /// * `snapshot` / `snapshot stop`: the snapshot streams back over the
    ///   connection, which then closes (with `stop`, the run ends once it's
    ///   written). `zstd` and `digest` after it: compressed with zstd,
    ///   ending with a SHA-256 digest. If it can't be taken, the answer is a line `error: …`
    ///   instead (a snapshot starts with a byte that isn't text).
    /// * `status`: lines `running yes|no`, `cpus N`, `max-cpus N`,
    ///   `memory BYTES`, `max-memory BYTES`, then `ok`.
    /// * `set-cpus N`, `set-memory BYTES`: resize; `ok` or `error: …`.
    /// * `stop`: end the run without a snapshot; `ok` or `error: …`.
    #[derive(Debug)]
    pub struct ControlSocket {
        path: PathBuf,
        /// The socket file's identity, so dropping removes only ours.
        ino: (u64, u64),
    }

    impl ControlSocket {
        /// Listen on `path` (which must not exist) for `ctl`'s requests, on a
        /// thread of its own.
        pub fn bind(path: impl Into<PathBuf>, ctl: Controller) -> std::io::Result<Self> {
            let path = path.into();
            let listener = UnixListener::bind(&path)?;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
            let meta = std::fs::metadata(&path)?;
            let owner = meta.uid();
            let ino = (meta.dev(), meta.ino());
            std::thread::Builder::new()
                .name("nixvm-control".into())
                .spawn(move || {
                    for conn in listener.incoming() {
                        let Ok(conn) = conn else { continue };
                        if !peer_is(&conn, owner) {
                            continue;
                        }
                        let ctl = ctl.clone();
                        // One thread per connection: a snapshot streaming out
                        // mustn't hold up a `status`.
                        let _ = std::thread::Builder::new()
                            .name("nixvm-control-conn".into())
                            .spawn(move || serve(conn, &ctl));
                    }
                })?;
            Ok(Self { path, ino })
        }

        /// The socket's path.
        #[must_use]
        pub fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for ControlSocket {
        fn drop(&mut self) {
            if std::fs::symlink_metadata(&self.path).is_ok_and(|m| (m.dev(), m.ino()) == self.ino) {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }

    /// Whether `conn`'s peer is user `uid`.
    fn peer_is(conn: &UnixStream, uid: u32) -> bool {
        use std::os::fd::AsFd;
        let sock = oscall::net::BorrowedSocket::from(conn.as_fd());
        oscall::net::unix::peer_cred(&sock).is_ok_and(|c| c.uid == uid)
    }

    /// Answer one connection's request.
    fn serve(conn: UnixStream, ctl: &Controller) {
        let mut line = String::new();
        let Ok(read) = conn.try_clone() else { return };
        if BufReader::new(read.take(MAX_LINE))
            .read_line(&mut line)
            .is_err()
        {
            return;
        }
        let mut out = conn;
        let words: Vec<&str> = line.split_whitespace().collect();
        let reply = match words.as_slice() {
            ["snapshot", opts @ ..]
                if opts
                    .iter()
                    .all(|o| matches!(*o, "stop" | "zstd" | "digest")) =>
            {
                let stop = opts.contains(&"stop");
                let mut so = crate::kernel::SnapshotOptions::default();
                if opts.contains(&"zstd") {
                    so.compression = crate::snapshot::Compression::Zstd;
                }
                so.digest = opts.contains(&"digest");
                let wrote = Arc::new(AtomicBool::new(false));
                let w = FirstByte {
                    conn: out.try_clone().ok(),
                    wrote: Arc::clone(&wrote),
                };
                let r = ctl.snapshot_with(w, so, stop);
                match r {
                    Ok(()) => return,
                    // Cut short after it started: the stream lacks its end,
                    // which the client sees.
                    Err(_) if wrote.load(Ordering::Acquire) => return,
                    Err(e) => format!("error: {e}\n"),
                }
            }
            ["status"] => {
                let r = ctl.resources();
                let u = r.memory_usage();
                format!(
                    "running {}\ncpus {}\nmax-cpus {}\nmemory {}\nmax-memory {}\n\
                     memory-free {}\nmemory-available {}\nok\n",
                    if ctl.is_running() { "yes" } else { "no" },
                    r.cpus(),
                    r.max_cpus(),
                    r.memory(),
                    r.max_memory(),
                    u.free,
                    u.available,
                )
            }
            ["set-cpus", n] => match n.parse::<usize>() {
                Ok(n) => match ctl.resources().set_cpus(n) {
                    Ok(()) => "ok\n".into(),
                    Err(e) => format!("error: {e}\n"),
                },
                Err(_) => format!("error: not a CPU count: {n}\n"),
            },
            ["set-memory", s] => match super::parse_size(s) {
                Some(b) => match ctl.resources().set_memory(b) {
                    Ok(()) => "ok\n".into(),
                    Err(e) => format!("error: {e}\n"),
                },
                None => format!("error: not a size: {s}\n"),
            },
            ["stop"] => match ctl.stop() {
                Ok(()) => "ok\n".into(),
                Err(e) => format!("error: {e}\n"),
            },
            _ => format!("error: unknown request `{}`\n", line.trim()),
        };
        let _ = out.write_all(reply.as_bytes());
    }

    /// The connection, as a snapshot's sink: notes whether anything was
    /// written yet.
    struct FirstByte {
        conn: Option<UnixStream>,
        wrote: Arc<AtomicBool>,
    }

    impl Write for FirstByte {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.wrote.store(true, Ordering::Release);
            match self.conn.as_mut() {
                Some(c) => c.write(buf),
                None => Err(std::io::ErrorKind::BrokenPipe.into()),
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.conn.as_mut().map_or(Ok(()), Write::flush)
        }
    }

    /// Send `line` (a request: `snapshot stop`, `set-cpus 4`, …) to the
    /// control socket at `path`; the connection, to read the answer from.
    pub fn request(path: impl AsRef<Path>, line: &str) -> std::io::Result<UnixStream> {
        let mut s = UnixStream::connect(path)?;
        s.write_all(line.trim_end().as_bytes())?;
        s.write_all(b"\n")?;
        Ok(s)
    }
}
