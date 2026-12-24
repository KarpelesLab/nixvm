//! Published ports: a TCP port of the host whose connections go to a port
//! the guest listens on (`nixvm run -p`, [`SandboxBuilder::publish`]).
//!
//! Nothing listens on the host unless a port is published, and a published
//! port is a way from outside to that one guest port and to nothing else:
//! each connection the host accepts is handed to the VM through
//! [`crate::kernel::Ingress`] (which says what the guest sees of it, and
//! what is bounded), with no buffer of nixvm's own in between: the guest's
//! socket reads and writes the host connection directly, so a side that
//! stops reading only fills the host's socket buffers and stalls the other.
//!
//! * **Where it listens.** On the address the port names; with none, on
//!   the host's loopback addresses, `127.0.0.1` and `::1` (the one port on
//!   both; `::1` is left out on a host without IPv6). Unlike Docker's `-p`,
//!   a port is reachable from other machines only when it names an address
//!   that is (`0.0.0.0:8080:80`).
//! * **Which port.** The one named, or one the system chooses when it is
//!   0 or left out: [`Sandbox::publish_ports`] reports them, and `nixvm
//!   run` prints them. A port that can't be bound fails the start, naming
//!   it, before anything of the guest runs.
//! * **When.** From the start of the run (or from
//!   [`Sandbox::publish_ports`], when called before it) until the run ends:
//!   then nothing is left listening. A connection made while nothing in
//!   the guest listens on the port is accepted and reset at once, as is one
//!   over the listener's backlog or the VM's limit of inbound connections:
//!   the host's port answers from the start, so "connection refused" as
//!   such is only seen once the run is over.
//! * **The guest gets nothing from it.** It can't open, see or choose a
//!   host port, can't make nixvm listen anywhere, and its way out (the
//!   egress policy) is what it was: with no network at all, a published
//!   port still works, as a way in only.
//! * **Snapshots and live updates** of a VM with published ports are
//!   refused, naming them: the ports would have to be recorded and bound
//!   again, which isn't done yet. A sandbox that publishes ports and asks
//!   for a snapshot on exit or on failure doesn't start.
//!
//! `docs/publish.md` is the user's side of this.
//!
//! [`SandboxBuilder::publish`]: super::SandboxBuilder::publish
//! [`Sandbox::publish_ports`]: super::Sandbox::publish_ports

use std::net::{IpAddr, SocketAddr};

/// A port to publish, as `-p` writes it:
/// `[host_ip:][host_port:]guest_port[/tcp]`.
///
/// ```
/// use nixvm::sandbox::Publish;
///
/// let p: Publish = "8080:80".parse().unwrap();
/// assert_eq!((p.host_ip, p.host_port, p.guest_port), (None, 8080, 80));
/// // An address, and a port for the system to choose.
/// let p: Publish = "[::1]::80/tcp".parse().unwrap();
/// assert_eq!(p.host_ip, Some("::1".parse().unwrap()));
/// assert_eq!(p.host_port, 0);
/// assert_eq!("80".parse::<Publish>().unwrap(), Publish::tcp(80));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Publish {
    /// The host address to listen on; `None`: the loopback addresses,
    /// `127.0.0.1` and `::1`.
    pub host_ip: Option<IpAddr>,
    /// The host's port; 0: one the system chooses.
    pub host_port: u16,
    /// The guest's TCP port (never 0).
    pub guest_port: u16,
}

impl Publish {
    /// Guest TCP port `guest_port`, on a port of the host's loopback the
    /// system chooses.
    #[must_use]
    pub fn tcp(guest_port: u16) -> Self {
        Self {
            host_ip: None,
            host_port: 0,
            guest_port,
        }
    }

    /// On the host's port `port` (0: one the system chooses).
    #[must_use]
    pub fn on_port(mut self, port: u16) -> Self {
        self.host_port = port;
        self
    }

    /// On host address `ip` rather than the loopback addresses. An address
    /// other machines reach (`0.0.0.0`, `::`, a LAN address) publishes the
    /// guest's port to them.
    #[must_use]
    pub fn on_address(mut self, ip: IpAddr) -> Self {
        self.host_ip = Some(ip);
        self
    }
}

impl std::fmt::Display for Publish {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.host_ip {
            Some(IpAddr::V6(ip)) => write!(f, "[{ip}]:")?,
            Some(IpAddr::V4(ip)) => write!(f, "{ip}:")?,
            None => {}
        }
        if self.host_port != 0 || self.host_ip.is_some() {
            if self.host_port != 0 {
                write!(f, "{}", self.host_port)?;
            }
            f.write_str(":")?;
        }
        write!(f, "{}/tcp", self.guest_port)
    }
}

impl std::str::FromStr for Publish {
    type Err = String;

    /// `[host_ip:][host_port:]guest_port[/tcp]`, Docker's `-p` for one TCP
    /// port: an IPv6 address goes in brackets, and an empty or zero host
    /// port is one for the system to choose.
    fn from_str(s: &str) -> Result<Self, String> {
        let bad = |why: &str| format!("`{s}`: {why} (expected [host_ip:][host_port:]guest_port)");
        let (ports, proto) = s.rsplit_once('/').unwrap_or((s, "tcp"));
        match proto {
            "tcp" => {}
            "udp" | "sctp" => return Err(bad("only TCP ports can be published")),
            _ => return Err(bad("unknown protocol")),
        }
        // The address first: bracketed, it may hold colons of its own.
        let (ip, rest) = if let Some(after) = ports.strip_prefix('[') {
            let (ip, rest) = after
                .split_once("]:")
                .ok_or_else(|| bad("an address in brackets needs `]:` after it"))?;
            let ip: std::net::Ipv6Addr = ip.parse().map_err(|_| bad("not an IPv6 address"))?;
            (Some(IpAddr::V6(ip)), rest)
        } else {
            match ports.matches(':').count() {
                0 | 1 => (None, ports),
                2 => {
                    let (ip, rest) = ports.split_once(':').unwrap_or(("", ports));
                    let ip: std::net::Ipv4Addr =
                        ip.parse().map_err(|_| bad("not an IPv4 address"))?;
                    (Some(IpAddr::V4(ip)), rest)
                }
                _ => return Err(bad("an IPv6 address goes in brackets")),
            }
        };
        let (host, guest) = match rest.split_once(':') {
            Some((host, guest)) => (host, guest),
            None if ip.is_some() => return Err(bad("an address needs a host port after it")),
            None => ("", rest),
        };
        let port = |p: &str, what: &str| -> Result<u16, String> {
            if p.contains('-') {
                return Err(bad("port ranges can't be published yet"));
            }
            // (Digits only: `parse` alone would take a sign.)
            if !p.bytes().all(|b| b.is_ascii_digit()) {
                return Err(bad(what));
            }
            p.parse().map_err(|_| bad(what))
        };
        let host_port = if host.is_empty() {
            0
        } else {
            port(host, "the host port is not a port number")?
        };
        let guest_port = port(guest, "the guest port is not a port number")?;
        if guest_port == 0 {
            return Err(bad("the guest port can't be 0"));
        }
        Ok(Self {
            host_ip: ip,
            host_port,
            guest_port,
        })
    }
}

/// A published port once bound: where the host listens for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Published {
    /// The host address and port that listens.
    pub host: SocketAddr,
    /// The guest's TCP port its connections go to.
    pub guest_port: u16,
}

impl std::fmt::Display for Published {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} -> {}/tcp", self.host, self.guest_port)
    }
}

#[cfg(any(unix, nixvm_linux))]
pub(super) use host::Bound;

/// Where there are no host sockets to publish on.
#[cfg(not(any(unix, nixvm_linux)))]
#[derive(Debug)]
pub(super) struct Bound;

#[cfg(not(any(unix, nixvm_linux)))]
impl Bound {
    pub(super) fn bind(_: &[Publish]) -> Result<Self, String> {
        Err(
            "ports can't be published on this platform (connect through kernel::Ingress instead)"
                .into(),
        )
    }

    #[allow(clippy::unused_self)]
    pub(super) fn ports(&self) -> Vec<Published> {
        Vec::new()
    }

    /// (Never reached: nothing binds.)
    #[allow(clippy::unused_self, clippy::unnecessary_wraps)]
    pub(super) fn start(self, _: crate::kernel::Ingress) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(any(unix, nixvm_linux))]
mod host {
    use std::io;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener};
    use std::time::Duration;

    use std::os::fd::AsFd;

    use oscall::BorrowedHandle;
    use oscall::event::{Interest, PollEntry, Readiness, poll, unix::poll_entry};

    use super::{Publish, Published};
    use crate::kernel::Ingress;

    /// How many times a port the system chose on `127.0.0.1` is tried on
    /// `::1` too before giving up on having one port on both.
    const SAME_PORT_TRIES: usize = 32;

    /// How many connections one listener is taken off at a time, so that a
    /// flood on one port doesn't starve the others.
    const ACCEPT_BURST: usize = 64;

    /// The host's listening sockets of a sandbox's published ports.
    pub(in crate::sandbox) struct Bound {
        listeners: Vec<(TcpListener, Published)>,
    }

    impl std::fmt::Debug for Bound {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_list().entries(self.ports()).finish()
        }
    }

    fn listen(ip: IpAddr, port: u16) -> io::Result<TcpListener> {
        let l = TcpListener::bind(SocketAddr::new(ip, port))?;
        l.set_nonblocking(true)?;
        Ok(l)
    }

    /// `EAFNOSUPPORT`, which `std` has no kind for.
    const NO_SUCH_FAMILY: i32 = if cfg!(any(target_os = "linux", target_os = "android")) {
        97
    } else {
        47
    };

    /// Whether `e` says the host has no such address at all (no IPv6), as
    /// opposed to the port being taken.
    fn no_such_address(e: &io::Error) -> bool {
        matches!(
            e.kind(),
            io::ErrorKind::AddrNotAvailable | io::ErrorKind::Unsupported
        ) || e.raw_os_error() == Some(NO_SUCH_FAMILY)
    }

    impl Bound {
        /// Listen for every port of `specs`.
        ///
        /// # Errors
        /// The first port that can't be bound, named.
        pub(in crate::sandbox) fn bind(specs: &[Publish]) -> Result<Self, String> {
            let mut listeners = Vec::new();
            for spec in specs {
                let naming = |ip: IpAddr, port: u16, e: &io::Error| {
                    format!(
                        "can't publish {} (for guest port {}): {e}",
                        SocketAddr::new(ip, port),
                        spec.guest_port
                    )
                };
                let mut add = |l: TcpListener| -> Result<u16, String> {
                    let host = l
                        .local_addr()
                        .map_err(|e| format!("a published port: {e}"))?;
                    listeners.push((
                        l,
                        Published {
                            host,
                            guest_port: spec.guest_port,
                        },
                    ));
                    Ok(host.port())
                };
                if let Some(ip) = spec.host_ip {
                    add(listen(ip, spec.host_port).map_err(|e| naming(ip, spec.host_port, &e))?)?;
                    continue;
                }
                // Both loopbacks, on one port.
                let (v4, v6) = (
                    IpAddr::V4(Ipv4Addr::LOCALHOST),
                    IpAddr::V6(Ipv6Addr::LOCALHOST),
                );
                let mut tries = 0;
                loop {
                    let first =
                        listen(v4, spec.host_port).map_err(|e| naming(v4, spec.host_port, &e))?;
                    let port = first
                        .local_addr()
                        .map_err(|e| naming(v4, spec.host_port, &e))?
                        .port();
                    match listen(v6, port) {
                        Ok(second) => {
                            add(first)?;
                            add(second)?;
                        }
                        Err(e) if no_such_address(&e) => {
                            add(first)?;
                        }
                        // The system's choice for IPv4 is taken on IPv6:
                        // have it choose again.
                        Err(e)
                            if spec.host_port == 0
                                && e.kind() == io::ErrorKind::AddrInUse
                                && tries < SAME_PORT_TRIES =>
                        {
                            tries += 1;
                            continue;
                        }
                        Err(e) => return Err(naming(v6, port, &e)),
                    }
                    break;
                }
            }
            Ok(Self { listeners })
        }

        /// What listens, in the order published (a port on both loopbacks
        /// is two).
        pub(in crate::sandbox) fn ports(&self) -> Vec<Published> {
            self.listeners.iter().map(|(_, p)| *p).collect()
        }

        /// Hand the connections these ports take to `ingress`, on a thread
        /// of their own, until the result is dropped.
        ///
        /// # Errors
        /// The thread, or the pipe that ends it, can't be made.
        pub(in crate::sandbox) fn start(self, ingress: Ingress) -> io::Result<Running> {
            let (stop_rx, stop_tx) = oscall::io::pipe()?;
            let n = self.listeners.len() as isize;
            let way_in = ingress.clone();
            let thread = std::thread::Builder::new()
                .name("nixvm-publish".into())
                .spawn(move || serve(&self.listeners, &stop_rx, &way_in))?;
            ingress.published(n);
            Ok(Running {
                stop: Some(stop_tx),
                thread: Some(thread),
                ingress,
                n,
            })
        }
    }

    /// Take connections off `listeners` and hand them in, until the other
    /// end of `stop` is closed.
    fn serve(
        listeners: &[(TcpListener, Published)],
        stop: &oscall::OwnedHandle,
        ingress: &Ingress,
    ) {
        let sockets: Vec<BorrowedHandle<'_>> = listeners
            .iter()
            .map(|(l, _)| BorrowedHandle::from(l.as_fd()))
            .collect();
        loop {
            let mut entries: Vec<PollEntry<'_>> = sockets
                .iter()
                .map(|s| poll_entry(s, Interest::READABLE))
                .collect();
            entries.push(poll_entry(stop, Interest::READABLE));
            match poll(&mut entries, None).map_err(io::Error::from) {
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return,
            }
            if entries
                .last()
                .is_some_and(|e| e.readiness() != Readiness::empty())
            {
                return;
            }
            let mut failed = false;
            for ((listener, port), entry) in listeners.iter().zip(&entries) {
                if entry.readiness() == Readiness::empty() {
                    continue;
                }
                for _ in 0..ACCEPT_BURST {
                    match listener.accept() {
                        Ok((stream, peer)) => {
                            // A refused one is reset, by whoever refused it.
                            if let Ok(conn) = crate::kernel::egress::accepted(stream) {
                                let _ = ingress.offer(port.guest_port, Some(peer), conn);
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                        // A connection that went away before it was taken.
                        Err(e)
                            if matches!(
                                e.kind(),
                                io::ErrorKind::ConnectionAborted
                                    | io::ErrorKind::ConnectionReset
                                    | io::ErrorKind::Interrupted
                            ) => {}
                        // Out of descriptors, say: the connection stays
                        // queued, and asking again at once would only spin.
                        Err(_) => {
                            failed = true;
                            break;
                        }
                    }
                }
            }
            if failed {
                let mut stop = [poll_entry(stop, Interest::READABLE)];
                if !matches!(poll(&mut stop, Some(Duration::from_millis(100))), Ok(0)) {
                    return;
                }
            }
        }
    }

    /// Published ports being served: dropping it stops taking connections
    /// and closes the host's sockets.
    pub(in crate::sandbox) struct Running {
        stop: Option<oscall::OwnedHandle>,
        thread: Option<std::thread::JoinHandle<()>>,
        ingress: Ingress,
        n: isize,
    }

    impl Drop for Running {
        fn drop(&mut self) {
            // The closed pipe ends the thread's wait; the listeners are its
            // own, and close with it.
            drop(self.stop.take());
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
            self.ingress.published(-self.n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Publish;

    #[test]
    fn dockers_syntax_for_one_tcp_port() {
        let p = |s: &str| s.parse::<Publish>();
        let ip = |s: &str| Some(s.parse::<std::net::IpAddr>().unwrap());
        for (text, host_ip, host_port, guest_port) in [
            ("80", None, 0, 80),
            ("80/tcp", None, 0, 80),
            ("8080:80", None, 8080, 80),
            ("0:80", None, 0, 80),
            (":80", None, 0, 80),
            ("127.0.0.1:8080:80", ip("127.0.0.1"), 8080, 80),
            ("0.0.0.0:8080:80/tcp", ip("0.0.0.0"), 8080, 80),
            ("127.0.0.1::80", ip("127.0.0.1"), 0, 80),
            ("[::1]:8080:80", ip("::1"), 8080, 80),
            ("[::]::65535", ip("::"), 0, 65535),
        ] {
            let got = p(text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(
                (got.host_ip, got.host_port, got.guest_port),
                (host_ip, host_port, guest_port),
                "{text}"
            );
            // What it prints parses back to itself.
            assert_eq!(p(&got.to_string()).unwrap(), got, "{text} -> {got}");
        }
        for (text, why) in [
            ("", "not a port number"),
            ("0", "can't be 0"),
            ("8080:0", "can't be 0"),
            ("65536", "not a port number"),
            ("8080:80:90", "not an IPv4 address"),
            ("::1:8080:80", "brackets"),
            ("[::1]:80", "host port"),
            ("[::1]80", "`]:`"),
            ("[1.2.3.4]:1:2", "not an IPv6 address"),
            ("localhost:8080:80", "not an IPv4 address"),
            ("1.2.3.4:80", "not a port number"),
            ("53/udp", "only TCP"),
            ("80/tls", "unknown protocol"),
            ("8000-8010:8000-8010", "ranges"),
            ("8000-8010", "ranges"),
            ("-1:80", "ranges"),
            ("80 ", "not a port number"),
            ("+80", "not a port number"),
        ] {
            let e = p(text).expect_err(text);
            assert!(e.contains(why), "{text}: {e}");
        }
    }
}
