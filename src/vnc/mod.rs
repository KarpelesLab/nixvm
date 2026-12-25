//! A VNC (RFB) server for the VM's [`Console`]: look at the guest's screen,
//! drive its keyboard and pointer, share its clipboard and hear its sound
//! from any VNC viewer.
//!
//! It speaks RFB 3.8 (3.3 and 3.7 viewers too), with security types None
//! and VNC Authentication. **VNC Authentication is weak** — an 8-byte
//! password and a DES challenge-response a recorded session can be
//! brute-forced from — **and nothing is encrypted**: serve on a loopback
//! address or a Unix socket and reach it from elsewhere through an SSH
//! tunnel. [`Listener::bind`] doesn't stop you; the CLI does (it refuses a
//! non-loopback address without a password and warns either way). Against
//! guessing and crowding: wrong passwords are answered one at a time, each
//! later than the last, at most [`MAX_HANDSHAKES`] viewers may be in the
//! handshake at once, and each has a minute for all of it.
//!
//! Encodings: Raw and ZRLE; pseudo-encodings DesktopSize and
//! ExtendedDesktopSize (the viewer resizes the screen through
//! [`crate::console::Screen::request_size`]), QEMU Extended Key Events (raw
//! scancodes: layout-independent keys, preferred when the viewer offers
//! them), QEMU Audio (the guest's sound, [`crate::console::AudioOut`], as
//! PCM; the extension carries sound one way only, so a console's
//! [`crate::console::AudioIn`] is left to the embedder) and Extended Clipboard (UTF-8 text) beside plain cut text
//! (Latin-1). The pointer is drawn into the picture. Updates are what
//! changed since the viewer's last, found by comparing 64×64 tiles
//! (narrowed to the device's damage when it reports any).
//!
//! Each viewer has its own threads; whatever it does, the VM is never held
//! up: the console's methods don't block, updates go out only as fast as a
//! viewer asks for them, and its sound queue is bounded (old sound is
//! dropped for a viewer that falls behind).

use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream};
#[cfg(any(unix, nixvm_linux))]
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::console::Console;

mod client;
pub mod des;
mod encode;
pub mod keys;

/// The port VNC viewers try first (display `:0`).
pub const DEFAULT_PORT: u16 = 5900;

/// How a [`serve`]d server behaves.
#[derive(Debug, Clone)]
pub struct Options {
    /// The VNC Authentication password (its first 8 bytes count); `None`
    /// serves without authentication.
    pub password: Option<String>,
    /// The desktop name viewers show.
    pub name: String,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            password: None,
            name: "nixvm".to_string(),
        }
    }
}

/// Where a VNC server listens: TCP, or a Unix socket.
#[derive(Debug)]
pub enum Listener {
    /// A TCP socket.
    Tcp(TcpListener),
    /// A Unix socket (its path is removed when the server stops, if it is
    /// still this socket). [`serve`] lets in only viewers running as the
    /// socket's owner; [`Listener::bind`] makes it mode 0600.
    #[cfg(any(unix, nixvm_linux))]
    Unix(UnixListener, std::path::PathBuf),
}

/// A served Unix socket's owner and identity (device, inode).
#[cfg(any(unix, nixvm_linux))]
struct UnixId {
    owner: u32,
    ino: (u64, u64),
}

#[cfg(any(unix, nixvm_linux))]
impl UnixId {
    fn of(path: &std::path::Path) -> io::Result<Self> {
        use std::os::unix::fs::{FileTypeExt, MetadataExt};
        let meta = std::fs::symlink_metadata(path)?;
        if !meta.file_type().is_socket() {
            return Err(io::Error::other(
                "the VNC socket path is no longer a socket",
            ));
        }
        Ok(Self {
            owner: meta.uid(),
            ino: (meta.dev(), meta.ino()),
        })
    }

    /// Whether `s`'s peer runs as the socket's owner.
    fn trusts(&self, s: &UnixStream) -> bool {
        use std::os::fd::AsFd;
        let sock = oscall::net::BorrowedSocket::from(s.as_fd());
        oscall::net::unix::peer_cred(&sock).is_ok_and(|c| c.uid == self.owner)
    }

    /// Remove `path`, if it is still the socket that was served.
    fn remove(&self, path: &std::path::Path) {
        use std::os::unix::fs::MetadataExt;
        if std::fs::symlink_metadata(path).is_ok_and(|m| (m.dev(), m.ino()) == self.ino) {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl Listener {
    /// Listen on `addr`: a path (anything with a `/`) is a Unix socket;
    /// otherwise `host:port`, `host` (port 5900) or `:port` (loopback).
    ///
    /// # Errors
    /// The address doesn't parse or can't be bound.
    pub fn bind(addr: &str) -> io::Result<Self> {
        #[cfg(any(unix, nixvm_linux))]
        if addr.contains('/') {
            use std::os::unix::fs::PermissionsExt;
            let path = std::path::PathBuf::from(addr);
            let l = UnixListener::bind(&path)?;
            if let Err(e) = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
            {
                let _ = std::fs::remove_file(&path);
                return Err(e);
            }
            return Ok(Self::Unix(l, path));
        }
        Ok(Self::Tcp(TcpListener::bind(tcp_addr(addr)?)?))
    }

    /// Where it listens, as text.
    #[must_use]
    pub fn local_addr(&self) -> String {
        match self {
            Self::Tcp(l) => l
                .local_addr()
                .map_or_else(|e| e.to_string(), |a| a.to_string()),
            #[cfg(any(unix, nixvm_linux))]
            Self::Unix(_, p) => p.display().to_string(),
        }
    }

    fn set_nonblocking(&self, on: bool) -> io::Result<()> {
        match self {
            Self::Tcp(l) => l.set_nonblocking(on),
            #[cfg(any(unix, nixvm_linux))]
            Self::Unix(l, _) => l.set_nonblocking(on),
        }
    }

    fn accept(&self) -> io::Result<Stream> {
        match self {
            Self::Tcp(l) => {
                let (s, _) = l.accept()?;
                s.set_nonblocking(false)?;
                let _ = s.set_nodelay(true);
                Ok(Stream::Tcp(s))
            }
            #[cfg(any(unix, nixvm_linux))]
            Self::Unix(l, _) => {
                let (s, _) = l.accept()?;
                s.set_nonblocking(false)?;
                Ok(Stream::Unix(s))
            }
        }
    }
}

/// `addr` as a TCP socket address (see [`Listener::bind`]).
fn tcp_addr(addr: &str) -> io::Result<SocketAddr> {
    use std::net::{IpAddr, ToSocketAddrs};
    if let Some(port) = addr.strip_prefix(':')
        && let Ok(port) = port.parse::<u16>()
    {
        return Ok(SocketAddr::from(([127, 0, 0, 1], port)));
    }
    if let Ok(a) = addr.parse::<SocketAddr>() {
        return Ok(a);
    }
    let bare = addr.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = bare.parse::<IpAddr>() {
        return Ok(SocketAddr::new(ip, DEFAULT_PORT));
    }
    let (host, port) = match addr.rsplit_once(':') {
        Some((h, p)) if !h.contains(':') => (
            h,
            p.parse::<u16>().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("bad port in {addr}"))
            })?,
        ),
        _ => (addr, DEFAULT_PORT),
    };
    (host, port).to_socket_addrs()?.next().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("no address for {addr}"),
        )
    })
}

/// Whether `addr` (as [`Listener::bind`] takes it) can only be reached from
/// this machine: a Unix socket, or a loopback IP address.
#[must_use]
pub fn is_local(addr: &str) -> bool {
    if cfg!(unix) && addr.contains('/') {
        return true;
    }
    tcp_addr(addr).is_ok_and(|a| a.ip().is_loopback())
}

/// A connection to a viewer.
pub(crate) enum Stream {
    Tcp(TcpStream),
    #[cfg(any(unix, nixvm_linux))]
    Unix(UnixStream),
}

impl Stream {
    fn try_clone(&self) -> io::Result<Self> {
        Ok(match self {
            Self::Tcp(s) => Self::Tcp(s.try_clone()?),
            #[cfg(any(unix, nixvm_linux))]
            Self::Unix(s) => Self::Unix(s.try_clone()?),
        })
    }

    fn shutdown(&self) {
        let _ = match self {
            Self::Tcp(s) => s.shutdown(std::net::Shutdown::Both),
            #[cfg(any(unix, nixvm_linux))]
            Self::Unix(s) => s.shutdown(std::net::Shutdown::Both),
        };
    }

    fn set_write_timeout(&self, t: Option<Duration>) {
        let _ = match self {
            Self::Tcp(s) => s.set_write_timeout(t),
            #[cfg(any(unix, nixvm_linux))]
            Self::Unix(s) => s.set_write_timeout(t),
        };
    }

    fn set_read_timeout(&self, t: Option<Duration>) {
        let _ = match self {
            Self::Tcp(s) => s.set_read_timeout(t),
            #[cfg(any(unix, nixvm_linux))]
            Self::Unix(s) => s.set_read_timeout(t),
        };
    }
}

impl io::Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            #[cfg(any(unix, nixvm_linux))]
            Self::Unix(s) => s.read(buf),
        }
    }
}

impl io::Write for Stream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            #[cfg(any(unix, nixvm_linux))]
            Self::Unix(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            #[cfg(any(unix, nixvm_linux))]
            Self::Unix(s) => s.flush(),
        }
    }
}

/// What the server's threads share.
pub(crate) struct Shared {
    console: Console,
    opts: Options,
    stop: AtomicBool,
    next_id: AtomicU64,
    /// Failed VNC Authentications so far: each makes the next answer slower.
    auth_failures: AtomicU64,
    /// Held while a password is checked, and through the wait after a wrong
    /// one: guesses are answered one at a time, however many connections
    /// make them.
    auth_lock: Mutex<()>,
    /// Viewers in the handshake now (see [`MAX_HANDSHAKES`]).
    handshakes: AtomicUsize,
    /// Connected viewers: id, a handle to hang up on it, its sound queue.
    clients: Mutex<Vec<(u64, Stream, Arc<client::AudioQueue>)>>,
}

impl Shared {
    fn new(console: Console, opts: Options) -> io::Result<Arc<Self>> {
        if console.screen.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a VNC server needs a console with a screen",
            ));
        }
        Ok(Arc::new(Self {
            console,
            opts,
            stop: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
            auth_failures: AtomicU64::new(0),
            auth_lock: Mutex::new(()),
            handshakes: AtomicUsize::new(0),
            clients: Mutex::new(Vec::new()),
        }))
    }

    /// Hang up on every viewer but `keep` (a viewer that wants the desktop
    /// to itself: its ClientInit's shared flag was 0).
    fn evict_others(&self, keep: u64) {
        for (id, s, _) in self.clients.lock().unwrap().iter() {
            if *id != keep {
                s.shutdown();
            }
        }
    }
}

/// A running VNC server: stops (hanging up on its viewers) when dropped or
/// [`Self::stop`]ped.
pub struct Server {
    shared: Arc<Shared>,
    addr: String,
    threads: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for Server {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Server")
            .field("addr", &self.addr)
            .field("clients", &self.clients())
            .finish_non_exhaustive()
    }
}

impl Server {
    /// Where it listens.
    #[must_use]
    pub fn addr(&self) -> &str {
        &self.addr
    }

    /// How many viewers are connected.
    #[must_use]
    pub fn clients(&self) -> usize {
        self.shared.clients.lock().unwrap().len()
    }

    /// Stop listening and hang up on every viewer.
    pub fn stop(mut self) {
        self.halt();
    }

    fn halt(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        for (_, s, _) in self.shared.clients.lock().unwrap().iter() {
            s.shutdown();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.halt();
    }
}

/// Run one RFB session on an already authorized management channel. This
/// opens no listener. Access control belongs to the caller.
#[cfg(any(unix, nixvm_linux))]
pub fn serve_stream(console: Console, stream: UnixStream) -> io::Result<()> {
    let shared = Shared::new(console, Options::default())?;
    let audio = if shared.console.audio_out.is_some() {
        let sh = Arc::clone(&shared);
        Some(
            std::thread::Builder::new()
                .name("vnc-stream-audio".into())
                .spawn(move || client::audio_pump(&sh))?,
        )
    } else {
        None
    };
    let result = client::session(&shared, Stream::Unix(stream), None);
    shared.stop.store(true, Ordering::Relaxed);
    if let Some(thread) = audio {
        let _ = thread.join();
    }
    result
}

/// Serve `console` to VNC viewers connecting to `listener`, from threads of
/// the server's own, until the returned [`Server`] is stopped or dropped.
///
/// # Errors
/// The console has no screen, or the listener can't be polled.
pub fn serve(console: Console, listener: Listener, opts: Options) -> io::Result<Server> {
    let shared = Shared::new(console, opts)?;
    listener.set_nonblocking(true)?;
    let addr = listener.local_addr();
    #[cfg(any(unix, nixvm_linux))]
    let id = match &listener {
        Listener::Unix(_, path) => Some(UnixId::of(path)?),
        Listener::Tcp(_) => None,
    };
    #[cfg(not(any(unix, nixvm_linux)))]
    let id = None;
    let mut threads = Vec::new();
    let sh = Arc::clone(&shared);
    threads.push(
        std::thread::Builder::new()
            .name("vnc-accept".into())
            .spawn(move || accept_loop(&sh, &listener, id.as_ref()))?,
    );
    if shared.console.audio_out.is_some() {
        let sh = Arc::clone(&shared);
        threads.push(
            std::thread::Builder::new()
                .name("vnc-audio".into())
                .spawn(move || client::audio_pump(&sh))?,
        );
    }
    Ok(Server {
        shared,
        addr,
        threads,
    })
}

/// How many viewers may be in the handshake (not yet authenticated) at
/// once: more are hung up on right away.
pub const MAX_HANDSHAKES: usize = 8;

/// One of the [`MAX_HANDSHAKES`] places, given back when dropped.
pub(crate) struct HandshakeSlot(Arc<Shared>);

impl HandshakeSlot {
    fn take(shared: &Arc<Shared>) -> Option<Self> {
        // Taken first, so a slot that wasn't free is given back by `Drop`.
        let slot = Self(Arc::clone(shared));
        (shared.handshakes.fetch_add(1, Ordering::AcqRel) < MAX_HANDSHAKES).then_some(slot)
    }
}

impl Drop for HandshakeSlot {
    fn drop(&mut self) {
        self.0.handshakes.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(not(any(unix, nixvm_linux)))]
struct UnixId;

fn accept_loop(shared: &Arc<Shared>, listener: &Listener, id: Option<&UnixId>) {
    while !shared.stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok(stream) => {
                #[cfg(any(unix, nixvm_linux))]
                if let Stream::Unix(s) = &stream
                    && !id.is_some_and(|id| id.trusts(s))
                {
                    continue;
                }
                let Some(slot) = HandshakeSlot::take(shared) else {
                    continue;
                };
                let sh = Arc::clone(shared);
                let _ = std::thread::Builder::new()
                    .name("vnc-client".into())
                    .spawn(move || client::run(&sh, stream, slot));
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(_) => std::thread::sleep(Duration::from_millis(100)),
        }
    }
    #[cfg(any(unix, nixvm_linux))]
    if let (Listener::Unix(_, path), Some(id)) = (listener, id) {
        id.remove(path);
    }
    #[cfg(not(any(unix, nixvm_linux)))]
    let _ = id;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses() {
        assert_eq!(tcp_addr(":5901").unwrap().to_string(), "127.0.0.1:5901");
        assert_eq!(tcp_addr("127.0.0.1").unwrap().to_string(), "127.0.0.1:5900");
        assert_eq!(tcp_addr("[::1]:5902").unwrap().to_string(), "[::1]:5902");
        assert_eq!(tcp_addr("::1").unwrap().to_string(), "[::1]:5900");
        assert!(is_local("127.0.0.1:5900"));
        assert!(is_local("[::1]:5900"));
        assert!(is_local("/tmp/vnc.sock"));
        assert!(!is_local("0.0.0.0:5900"));
        assert!(!is_local("192.0.2.1"));
    }
}
