//! Unix management transport. The listener and the inherited socket share
//! one dispatcher, including compatibility with the original line protocol.

mod console;
mod streams;

use std::collections::BTreeMap;
use std::io::{self, BufReader, Write};
use std::net::Shutdown;
use std::os::fd::AsFd;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::{Controller, LiveUpdate, wire};
use crate::kernel::SnapshotOptions;

const MAX_CLIENTS: usize = 64;
const MAX_LINE: u64 = 4096;
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// A [`Controller`] served on a Unix-domain socket until dropped. The
/// socket is mode 0600, and accepts connections only from its owner's UID.
/// Send one line per connection with [`request`], or use [`wire`] to
/// multiplex commands, events and live streams. See docs/control.md.
#[derive(Debug)]
pub struct ControlSocket {
    path: PathBuf,
    ino: (u64, u64),
    listener: Option<JoinHandle<()>>,
    connections: ControlConnection,
}

impl ControlSocket {
    /// Listen on `path`, which must not exist.
    pub fn bind(path: impl Into<PathBuf>, ctl: Controller) -> io::Result<Self> {
        let path = path.into();
        let listener = UnixListener::bind(&path)?;
        Self::from_listener(listener, ctl)
    }

    /// Serve an already bound pathname listener, including a listener
    /// passed by a previous instance during a local update.
    pub fn from_listener(listener: UnixListener, ctl: Controller) -> io::Result<Self> {
        let path = listener
            .local_addr()?
            .as_pathname()
            .ok_or_else(|| io::Error::other("expected a pathname control socket"))?
            .to_owned();
        let meta = std::fs::symlink_metadata(&path)?;
        if !meta.file_type().is_socket() {
            return Err(io::Error::other("control path is no longer a socket"));
        }
        let owner = meta.uid();
        let hub = Arc::new(Hub {
            updates: ctl.updates.clone(),
            ..Hub::default()
        });
        let mut server = Self {
            path,
            ino: (meta.dev(), meta.ino()),
            listener: None,
            connections: ControlConnection(Arc::clone(&hub)),
        };
        // A replacement inherits a live listener. Leave the original
        // owner's filesystem entry untouched until the handoff commits.
        if hub.active() {
            std::fs::set_permissions(&server.path, std::fs::Permissions::from_mode(0o600))?;
        }
        listener.set_nonblocking(true)?;
        server.listener = Some(thread::Builder::new().name("nixvm-control".into()).spawn(
            move || {
                while !hub.closing.load(Ordering::Acquire) {
                    if !hub.active() {
                        thread::park_timeout(Duration::from_millis(10));
                        continue;
                    }
                    match listener.accept() {
                        Ok((conn, _)) => {
                            let sock = oscall::net::BorrowedSocket::from(conn.as_fd());
                            if oscall::net::unix::peer_cred(&sock).is_ok_and(|c| c.uid == owner) {
                                let _ = hub.accept(conn, ctl.clone(), None);
                            }
                        }
                        Err(_) => thread::park_timeout(Duration::from_millis(10)),
                    }
                }
            },
        )?);
        Ok(server)
    }

    /// The socket's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ControlSocket {
    fn drop(&mut self) {
        self.connections.0.closing.store(true, Ordering::Release);
        if let Some(listener) = self.listener.take() {
            listener.thread().unpark();
            let _ = listener.join();
        }
        if self.connections.0.active()
            && std::fs::symlink_metadata(&self.path).is_ok_and(|m| (m.dev(), m.ino()) == self.ino)
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Serves an explicitly trusted, connected Unix stream until dropped.
/// The caller grants the peer complete control of the sandbox. Unlike a
/// pathname listener there is no UID check on this capability.
#[derive(Debug)]
pub struct ControlConnection(Arc<Hub>);

impl ControlConnection {
    /// Start a server on an already connected stream (e.g. a socket pair).
    pub fn serve(conn: UnixStream, ctl: Controller) -> io::Result<Self> {
        Self::start(conn, ctl, None)
    }

    /// Continue an inherited, already negotiated v1 connection.
    #[doc(hidden)]
    pub fn resume(conn: UnixStream, ctl: Controller, last: u64) -> io::Result<Self> {
        Self::start(conn, ctl, Some(last))
    }

    fn start(conn: UnixStream, ctl: Controller, last: Option<u64>) -> io::Result<Self> {
        let hub = Arc::new(Hub {
            updates: ctl.updates.clone(),
            inherited: true,
            ..Hub::default()
        });
        hub.accept(conn, ctl, last)?;
        Ok(Self(hub))
    }
}

impl Drop for ControlConnection {
    fn drop(&mut self) {
        self.0.closing.store(true, Ordering::Release);
        let transferred = self.0.inherited && !self.0.active();
        if !transferred {
            self.0.notify("shutdown");
        }
        let clients = self.0.clients.lock().unwrap();
        if !transferred {
            for client in clients.values() {
                let _ = client.conn.shutdown(Shutdown::Read);
            }
        }
        // Allow a final "stop" or "snapshot stop" acknowledgement to reach
        // the controller even when the main thread exits immediately.
        let (clients, _) = self
            .0
            .done
            .wait_timeout_while(clients, Duration::from_millis(250), |c| !c.is_empty())
            .unwrap();
        if !transferred {
            for client in clients.values() {
                let _ = client.conn.shutdown(Shutdown::Both);
            }
        }
    }
}

#[derive(Debug, Default)]
struct Hub {
    updates: Option<Arc<dyn LiveUpdate>>,
    inherited: bool,
    closing: AtomicBool,
    serial: AtomicU64,
    clients: Mutex<BTreeMap<u64, Client>>,
    done: Condvar,
}

#[derive(Debug)]
struct Client {
    conn: UnixStream,
    events: Option<mpsc::SyncSender<String>>,
}

impl Hub {
    fn active(&self) -> bool {
        self.updates.as_ref().is_none_or(|u| u.active())
    }

    fn accept(
        self: &Arc<Self>,
        conn: UnixStream,
        ctl: Controller,
        last: Option<u64>,
    ) -> io::Result<()> {
        conn.set_nonblocking(false)?;
        conn.set_write_timeout(Some(WRITE_TIMEOUT))?;
        let id = self.serial.fetch_add(1, Ordering::Relaxed);
        let mut clients = self.clients.lock().unwrap();
        if clients.len() >= MAX_CLIENTS {
            return Err(io::Error::other("too many control clients"));
        }
        clients.insert(
            id,
            Client {
                conn: conn.try_clone()?,
                events: None,
            },
        );
        drop(clients);
        let client = Peer {
            id,
            hub: self.clone(),
            ctl,
        };
        thread::Builder::new()
            .name("nixvm-control-conn".into())
            .spawn(move || {
                if let Some(last) = last {
                    while !client.hub.active() {
                        if client.hub.closing.load(Ordering::Acquire) {
                            return;
                        }
                        thread::park_timeout(Duration::from_millis(10));
                    }
                    if let Ok(input) = conn.try_clone() {
                        let _ = client.session(
                            BufReader::new(input),
                            &Output(Arc::new(Mutex::new(conn))),
                            last,
                        );
                    }
                } else {
                    let _ = client.serve(conn);
                }
            })?;
        Ok(())
    }

    // A slow subscriber must never hold up the scheduler or other clients.
    fn notify(&self, msg: &str) {
        for client in self.clients.lock().unwrap().values_mut() {
            if let Some(tx) = &client.events
                && tx.try_send(msg.to_owned()).is_err()
            {
                client.events = None;
                let _ = client.conn.shutdown(Shutdown::Both);
            }
        }
    }
}

struct Peer {
    id: u64,
    hub: Arc<Hub>,
    ctl: Controller,
}

impl Drop for Peer {
    fn drop(&mut self) {
        self.hub.clients.lock().unwrap().remove(&self.id);
        self.hub.done.notify_all();
    }
}

impl Peer {
    fn subscribe(&self, output: Output, enable: bool) -> io::Result<()> {
        let mut clients = self.hub.clients.lock().unwrap();
        let client = clients.get_mut(&self.id).unwrap();
        if !enable {
            client.events = None;
        } else if client.events.is_none() {
            let (tx, rx) = mpsc::sync_channel::<String>(64);
            thread::Builder::new()
                .name("nixvm-control-events".into())
                .spawn(move || {
                    while let Ok(msg) = rx.recv() {
                        if output.send(0, "event", msg.as_bytes()).is_err() {
                            break;
                        }
                    }
                })?;
            client.events = Some(tx);
        }
        Ok(())
    }

    fn serve(&self, mut out: UnixStream) -> io::Result<()> {
        let mut reader = BufReader::new(out.try_clone()?);
        let line = wire::line(&mut reader, MAX_LINE)?;
        let words: Vec<_> = line.split_whitespace().collect();
        match words.as_slice() {
            ["hello", "1"] => {
                out.write_all(b"nixvm 1\n")?;
                self.session(reader, &Output(Arc::new(Mutex::new(out))), 0)
            }
            ["snapshot", args @ ..] => {
                let wrote = Arc::new(AtomicBool::new(false));
                let sink = FirstByte {
                    conn: out.try_clone()?,
                    wrote: wrote.clone(),
                };
                if let Err(e) = self.snapshot(args, sink)
                    && !wrote.load(Ordering::Acquire)
                {
                    writeln!(out, "error: {e}")?;
                }
                Ok(())
            }
            _ => match self.command(&words, &[]) {
                Ok(reply) => writeln!(out, "{reply}ok"),
                Err(e) => writeln!(out, "error: {e}"),
            },
        }
    }

    fn session(
        &self,
        mut reader: BufReader<UnixStream>,
        out: &Output,
        mut last: u64,
    ) -> io::Result<()> {
        let mut streams = streams::Streams::default();
        loop {
            let frame = wire::read(&mut reader)?;
            let id = frame.id;
            if frame.kind != "request" {
                streams.input(frame)?;
                continue;
            }
            if id <= last {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "request IDs must increase",
                ));
            }
            last = id;
            let result = (|| {
                let text =
                    std::str::from_utf8(&frame.payload).map_err(|_| "request must be UTF-8")?;
                let mut fields = text.split('\0');
                let words: Vec<_> = fields.next().unwrap().split_whitespace().collect();
                let params: Vec<_> = fields.collect();
                match words.as_slice() {
                    ["update", args @ ..] if params.is_empty() => {
                        let updater = self
                            .hub
                            .updates
                            .as_ref()
                            .ok_or("live updates unavailable")?;
                        let action = match args {
                            [] => "update",
                            ["check"] => "check",
                            ["restart"] => "restart",
                            _ => return Err("expected update [check|restart]".into()),
                        };
                        if self.hub.inherited
                            && action != "check"
                            && (!reader.buffer().is_empty()
                                || streams.active()
                                || self
                                    .hub
                                    .clients
                                    .lock()
                                    .unwrap()
                                    .values()
                                    .any(|c| c.events.is_some()))
                        {
                            return Err("finish streams and pending requests and unsubscribe before updating".into());
                        }
                        return updater.update(&self.ctl, action, id).map(Some);
                    }
                    ["exec" | "attach", ..] | ["vnc"] => {
                        return streams.open(id, &words, &params, &self.ctl, out.clone());
                    }
                    ["subscribe" | "unsubscribe"] if params.is_empty() => {
                        self.subscribe(out.clone(), words[0] == "subscribe")
                            .map_err(|e| e.to_string())?;
                    }
                    ["snapshot", args @ ..] if params.is_empty() => {
                        self.snapshot(
                            args,
                            Data {
                                id,
                                out: out.clone(),
                            },
                        )?;
                    }
                    ["console", "frame"] if params.is_empty() => {
                        console::frame(
                            &self.ctl,
                            Data {
                                id,
                                out: out.clone(),
                            },
                        )?;
                    }
                    _ => return self.command(&words, &params).map(Some),
                }
                Ok(Some(String::new()))
            })();
            match result {
                Ok(None) => {}
                Ok(Some(text)) => out.reply(id, Ok(text))?,
                Err(e) => out.reply(id, Err(e))?,
            }
            if self.hub.inherited && !self.hub.active() {
                return Ok(());
            }
        }
    }

    fn snapshot(&self, args: &[&str], sink: impl Write + Send + 'static) -> Result<(), String> {
        let mut opts = SnapshotOptions::default();
        let mut stop = false;
        for arg in args {
            match *arg {
                "stop" => stop = true,
                "zstd" => opts.compression = crate::snapshot::Compression::Zstd,
                "digest" => opts.digest = true,
                "image-digests" => opts.image_digests = true,
                _ => return Err(format!("unknown snapshot option {arg}")),
            }
        }
        self.ctl
            .snapshot_with(sink, opts, stop)
            .map_err(|e| e.to_string())?;
        self.hub
            .notify(if stop { "snapshot stop" } else { "snapshot" });
        Ok(())
    }

    /// The CLI's VNC listener, when it has one to control.
    fn vnc_listener(&self) -> Option<&Arc<dyn super::VncListener>> {
        self.ctl.vnc.as_ref().filter(|v| v.available())
    }

    fn command(&self, words: &[&str], params: &[&str]) -> Result<String, String> {
        let ctl = &self.ctl;
        if !params.is_empty()
            && !matches!(
                words,
                ["console", "clipboard", "set"] | ["vnc", "password", "set"]
            )
        {
            return Err("unexpected arguments".to_owned());
        }
        let yes = |v| if v { "yes" } else { "no" };
        match words {
            ["capabilities"] => {
                let console = ctl.console();
                let screen = console.as_ref().is_some_and(|c| c.screen.is_some());
                return Ok(format!(
                    "protocol 1\ncommands status capabilities pause resume stop set-cpus set-memory snapshot snapshot-status processes signal network console exec sessions attach subscribe unsubscribe{}{}{}{}\nnetwork-commands status none host allow dns link\nconsole {}\nvnc {}\n",
                    if self.hub.updates.is_some() {
                        " update"
                    } else {
                        ""
                    },
                    if cfg!(feature = "vnc") { " vnc" } else { "" },
                    if self.vnc_listener().is_some() {
                        " vnc-control"
                    } else {
                        ""
                    },
                    if cfg!(feature = "fstool") {
                        " disks disk-snapshot"
                    } else {
                        ""
                    },
                    yes(console.is_some()),
                    yes(screen && cfg!(feature = "vnc"))
                ));
            }
            ["status"] => {
                let r = ctl.resources();
                let u = r.memory_usage();
                return Ok(format!(
                    "running {}\npaused {}\ncpus {}\nmax-cpus {}\nmemory {}\nmax-memory {}\n\
                     memory-free {}\nmemory-available {}\nhost-pid {}\nsupervisor-pid {}\nversion {}\n",
                    yes(ctl.is_running()),
                    yes(ctl.is_paused()),
                    r.cpus(),
                    r.max_cpus(),
                    r.memory(),
                    r.max_memory(),
                    u.free,
                    u.available,
                    std::process::id(),
                    self.hub
                        .updates
                        .as_ref()
                        .map_or_else(std::process::id, |u| u.supervisor_pid()),
                    env!("CARGO_PKG_VERSION"),
                ));
            }
            #[cfg(feature = "fstool")]
            ["disks"] => return ctl.disks(),
            #[cfg(feature = "fstool")]
            ["disk-snapshot", point] => {
                let answer = ctl.disk_snapshot(point)?;
                self.hub.notify("disk-snapshot");
                return Ok(answer);
            }
            ["network", args @ ..] => {
                let answer = ctl.network_command(args)?;
                if !matches!(args, [] | ["status"]) {
                    self.hub.notify("network");
                }
                return Ok(answer);
            }
            ["console", args @ ..] => return console::command(ctl, args, params),
            ["vnc", args @ ..] if !args.is_empty() => {
                let Some(vnc) = self.vnc_listener() else {
                    return match args {
                        ["status"] => Ok("control no\n".to_owned()),
                        _ => Err("no VNC listener to control here: start nixvm run or \
                                  restore with --vnc, or with a screen (--display, --kms)"
                            .to_owned()),
                    };
                };
                let answer = vnc.command(args, params)?;
                if args != ["status"] {
                    self.hub.notify(&words.join(" "));
                }
                return Ok(answer);
            }
            ["set-cpus", n] => ctl
                .resources()
                .set_cpus(n.parse().map_err(|_| "invalid CPU count")?)
                .map_err(|e| e.to_string())?,
            ["set-memory", s] => ctl
                .resources()
                .set_memory(super::parse_size(s).ok_or("invalid memory size")?)
                .map_err(|e| e.to_string())?,
            ["snapshot-status"] => {
                return Ok(match ctl.snapshot_blocker()? {
                    Some(reason) => format!("available no\nreason {reason}\n"),
                    None => "available yes\n".to_owned(),
                });
            }
            ["processes" | "ps"] => return ctl.processes(),
            ["sessions"] => return ctl.sessions(),
            ["signal", pid, sig] => ctl.signal(
                pid.parse().map_err(|_| "invalid PID")?,
                sig.parse().map_err(|_| "invalid signal number")?,
            )?,
            ["pause" | "freeze"] => ctl.pause()?,
            ["resume" | "thaw"] => ctl.resume()?,
            ["stop"] => ctl.stop().map_err(|e| e.to_string())?,
            _ => return Err(format!("unknown request `{}`", words.join(" "))),
        }
        self.hub.notify(&words.join(" "));
        Ok(String::new())
    }
}

/// All producers on a framed connection serialize a whole message at a time.
#[derive(Clone)]
struct Output(Arc<Mutex<UnixStream>>);

impl Output {
    fn send(&self, id: u64, kind: &str, payload: &[u8]) -> io::Result<()> {
        let mut out = self.0.lock().unwrap();
        let result = wire::send(&mut *out, id, kind, payload);
        if result.is_err() {
            let _ = out.shutdown(Shutdown::Both);
        }
        result
    }

    fn reply(&self, id: u64, result: Result<String, String>) -> io::Result<()> {
        let (kind, body) = match result {
            Ok(text) => ("ok", text),
            Err(e) => ("error", e),
        };
        if body.len() > wire::MAX_PAYLOAD {
            if kind == "error" {
                return self.send(id, "error", b"error exceeds frame limit");
            }
            for chunk in body.as_bytes().chunks(wire::MAX_PAYLOAD) {
                self.send(id, "data", chunk)?;
            }
            return self.send(id, "ok", &[]);
        }
        self.send(id, kind, body.as_bytes())
    }
}

struct Data {
    id: u64,
    out: Output,
}

impl Write for Data {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let len = buf.len().min(wire::MAX_PAYLOAD);
        self.out.send(self.id, "data", &buf[..len])?;
        Ok(len)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A legacy snapshot error can only be sent before the first byte.
struct FirstByte {
    conn: UnixStream,
    wrote: Arc<AtomicBool>,
}

impl Write for FirstByte {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.conn.write(buf)?;
        if n != 0 {
            self.wrote.store(true, Ordering::Release);
        }
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.conn.flush()
    }
}

/// Send one line to a control socket and return the connection to read its
/// reply. For multiple requests on one connection see [`wire`].
pub fn request(path: impl AsRef<Path>, line: &str) -> io::Result<UnixStream> {
    let mut s = UnixStream::connect(path)?;
    writeln!(s, "{}", line.trim_end())?;
    Ok(s)
}
