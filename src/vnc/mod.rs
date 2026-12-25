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
    /// The password new viewers must give: [`Options::password`] at first,
    /// then whatever [`Server::set_password`] made it.
    password: Mutex<Option<String>>,
    /// Bumped (under `clients`' lock) by each password change and
    /// [`Server::disconnect`]: a viewer whose handshake began before is
    /// turned away rather than let in on what it was told then.
    epoch: AtomicU64,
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
            password: Mutex::new(opts.password.clone()),
            epoch: AtomicU64::new(0),
            opts,
            stop: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
            auth_failures: AtomicU64::new(0),
            auth_lock: Mutex::new(()),
            handshakes: AtomicUsize::new(0),
            clients: Mutex::new(Vec::new()),
        }))
    }

    /// The password a viewer starting its handshake now must give.
    pub(crate) fn password(&self) -> Option<String> {
        self.password.lock().unwrap().clone()
    }

    /// Hang up on every connected viewer, and on those still in the
    /// handshake once they are through it.
    fn disconnect(&self) {
        let clients = self.clients.lock().unwrap();
        self.epoch.fetch_add(1, Ordering::AcqRel);
        for (_, s, _) in clients.iter() {
            s.shutdown();
        }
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

    /// Whether new viewers must give a password.
    #[must_use]
    pub fn has_password(&self) -> bool {
        self.shared.password.lock().unwrap().is_some()
    }

    /// Change the password new viewers must give (its first 8 bytes
    /// count); `None` lets them in without one. Connected viewers stay;
    /// one still in the handshake is turned away (see [`Self::disconnect`]
    /// to hang up on the others too).
    pub fn set_password(&self, password: Option<String>) {
        let clients = self.shared.clients.lock().unwrap();
        *self.shared.password.lock().unwrap() = password;
        self.shared.epoch.fetch_add(1, Ordering::AcqRel);
        drop(clients);
    }

    /// Hang up on every viewer, keep listening.
    pub fn disconnect(&self) {
        self.shared.disconnect();
    }

    /// Stop listening and hang up on every viewer.
    pub fn stop(mut self) {
        self.halt();
    }

    fn halt(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        self.shared.disconnect();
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

    struct Blank;

    impl crate::console::Screen for Blank {
        fn size(&self) -> (u32, u32) {
            (16, 16)
        }
        fn generation(&self) -> u64 {
            1
        }
        fn frame(&self, _: u64, show: &mut dyn FnMut(crate::console::Frame<'_>)) -> Option<u64> {
            let data = vec![0; 16 * 16 * 4];
            show(crate::console::Frame {
                data: &data,
                width: 16,
                height: 16,
                stride: 64,
                format: crate::console::PixelFormat::Rgba8888,
                damage: &[],
            });
            Some(1)
        }
        fn request_size(&self, _: u32, _: u32) {}
    }

    fn blank_server(password: Option<&str>) -> Server {
        let console = Console {
            screen: Some(Arc::new(Blank)),
            ..Console::default()
        };
        let opts = Options {
            password: password.map(str::to_owned),
            ..Options::default()
        };
        serve(console, Listener::bind("127.0.0.1:0").unwrap(), opts).unwrap()
    }

    /// An RFB 3.8 handshake up to ServerInit: whether it got in.
    fn handshake(addr: &str, password: Option<&str>) -> Option<TcpStream> {
        use std::io::{Read, Write};
        let mut s = TcpStream::connect(addr).ok()?;
        s.set_read_timeout(Some(Duration::from_secs(20))).ok()?;
        let mut v = [0; 12];
        s.read_exact(&mut v).ok()?;
        s.write_all(b"RFB 003.008\n").ok()?;
        let mut types = [0; 2];
        s.read_exact(&mut types).ok()?;
        s.write_all(&[types[1]]).ok()?;
        if types[1] == 2 {
            let mut challenge = [0; 16];
            s.read_exact(&mut challenge).ok()?;
            let pw = password.unwrap_or("");
            s.write_all(&des::vnc_response(pw.as_bytes(), &challenge))
                .ok()?;
        }
        let mut result = [0; 4];
        s.read_exact(&mut result).ok()?;
        if result != [0; 4] {
            return None;
        }
        s.write_all(&[1]).ok()?;
        let mut init = [0; 24];
        s.read_exact(&mut init).ok()?;
        Some(s)
    }

    fn wait(what: &str, mut f: impl FnMut() -> bool) {
        for _ in 0..400 {
            if f() {
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        panic!("timed out waiting for {what}");
    }

    /// Whether the server hung up on `s` (it reads EOF or fails).
    fn hung_up(s: &mut TcpStream) -> bool {
        use std::io::Read;
        let mut b = [0; 64];
        loop {
            match s.read(&mut b) {
                Ok(0) | Err(_) => return true,
                Ok(_) => {}
            }
        }
    }

    #[test]
    fn the_password_changes_for_new_viewers() {
        let server = blank_server(Some("first"));
        assert!(server.has_password());
        let _kept = handshake(server.addr(), Some("first")).expect("the first password");
        wait("one viewer", || server.clients() == 1);
        server.set_password(Some("second".into()));
        let _second = handshake(server.addr(), Some("second")).expect("the second");
        server.set_password(None);
        assert!(!server.has_password());
        let _none = handshake(server.addr(), None).expect("no password");
        wait("three viewers", || server.clients() == 3);
        server.set_password(Some("third".into()));
        assert!(handshake(server.addr(), Some("first")).is_none());
        assert_eq!(server.clients(), 3, "connected viewers are kept");
    }

    #[test]
    fn disconnect_hangs_up_and_keeps_listening() {
        let server = blank_server(None);
        let mut a = handshake(server.addr(), None).unwrap();
        let mut b = handshake(server.addr(), None).unwrap();
        wait("two viewers", || server.clients() == 2);
        server.disconnect();
        assert!(hung_up(&mut a) && hung_up(&mut b));
        wait("no viewers", || server.clients() == 0);
        assert!(handshake(server.addr(), None).is_some(), "still listening");
        wait("one viewer", || server.clients() == 1);
    }

    #[test]
    fn a_viewer_mid_handshake_is_turned_away_by_a_change() {
        use std::io::{Read, Write};
        let server = blank_server(None);
        let mut s = TcpStream::connect(server.addr()).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let mut v = [0; 12];
        s.read_exact(&mut v).unwrap();
        s.write_all(b"RFB 003.008\n").unwrap();
        let mut types = [0; 2];
        s.read_exact(&mut types).unwrap();
        assert_eq!(types, [1, 1], "no password yet");
        // A password is set while this viewer is in the handshake.
        server.set_password(Some("now".into()));
        s.write_all(&[types[1]]).unwrap();
        let mut result = [0; 4];
        s.read_exact(&mut result).unwrap();
        s.write_all(&[1]).unwrap();
        assert!(hung_up(&mut s));
        assert_eq!(server.clients(), 0);
    }

    #[test]
    fn stop_and_listen_again() {
        let server = blank_server(None);
        let addr = server.addr().to_owned();
        let mut a = handshake(&addr, None).unwrap();
        server.stop();
        assert!(hung_up(&mut a), "a stop hangs up");
        assert!(TcpStream::connect(&addr).is_err(), "and stops listening");
        let console = Console {
            screen: Some(Arc::new(Blank)),
            ..Console::default()
        };
        let again = serve(console, Listener::bind(&addr).unwrap(), Options::default()).unwrap();
        assert!(handshake(again.addr(), None).is_some());
    }
}
