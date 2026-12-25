//! What the kernel puts between the guest and every installed backend, on
//! top of [`Guarded`](super::Guarded): the guest's DNS offered to
//! [`Egress::resolve`] (over UDP, and over TCP in [`DnsTcp`]), each UDP
//! datagram to [`Egress::udp_allowed`], and a connection that failed staying
//! failed ([`Latch`]).

use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::dns;
use super::{ConnOption, Datagram, Egress, HostConn, HostDgram, Link, Resolution};
#[cfg(any(feature = "tunnel", unix, nixvm_linux))]
use crate::snapshot::image::{DnsStreamImage, TunnelTcpImage, TunnelUdpImage};
#[cfg(any(feature = "tunnel", unix, nixvm_linux))]
use crate::snapshot::rec::Bytes;

/// The backend, shared with the connections and sockets that consult it.
type Shared = Arc<Mutex<Box<dyn Egress>>>;

fn lock(e: &Shared) -> MutexGuard<'_, Box<dyn Egress>> {
    e.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The DNS port.
const DNS: u16 = 53;

/// The kernel's wrapper of an installed backend (see the [module docs](self)).
#[derive(Debug)]
pub(crate) struct Intercept(Shared);

impl Intercept {
    pub(crate) fn new(egress: Box<dyn Egress>) -> Self {
        Self(Arc::new(Mutex::new(egress)))
    }
}

#[cfg(any(feature = "tunnel", unix, nixvm_linux))]
impl Intercept {
    fn wrap_tcp(
        &self,
        port: u16,
        saved: &TunnelTcpImage,
        mut conn: Box<dyn HostConn>,
    ) -> io::Result<Box<dyn HostConn>> {
        if (port == DNS) != saved.dns.is_some() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        if let Some(i) = &saved.dns {
            let mut dns = DnsTcp::new(self.0.clone(), Ok(conn));
            dns.from_guest.clone_from(&i.from_guest.0);
            dns.to_up.clone_from(&i.to_up.0);
            dns.from_up.clone_from(&i.from_up.0);
            dns.to_guest = i.to_guest.0.iter().copied().collect();
            dns.raw = i.raw;
            dns.up_eof = i.up_eof;
            dns.shut = match i.shut {
                0 => Shut::Open,
                1 => Shut::Pending,
                2 => Shut::Sent,
                _ => return Err(io::ErrorKind::InvalidData.into()),
            };
            conn = Box::new(dns);
        }
        Ok(Box::new(Latch(Some(conn))))
    }
}

impl Egress for Intercept {
    #[cfg(feature = "tunnel")]
    fn tunnel(&self) -> Option<crate::tunnel::Tunnel> {
        lock(&self.0).tunnel()
    }

    #[cfg(feature = "tunnel")]
    fn restore_tcp(
        &self,
        ip: [u8; 16],
        v6: bool,
        port: u16,
        saved: &TunnelTcpImage,
    ) -> io::Result<Box<dyn HostConn>> {
        let conn = lock(&self.0).restore_tcp(ip, v6, port, saved)?;
        self.wrap_tcp(port, saved, conn)
    }
    #[cfg(any(unix, nixvm_linux))]
    fn adopt_tcp(
        &self,
        ip: [u8; 16],
        v6: bool,
        port: u16,
        saved: &TunnelTcpImage,
        stream: std::net::TcpStream,
    ) -> io::Result<Box<dyn HostConn>> {
        let conn = lock(&self.0).adopt_tcp(ip, v6, port, saved, stream)?;
        self.wrap_tcp(port, saved, conn)
    }
    #[cfg(any(unix, nixvm_linux))]
    fn adopt_udp(
        &self,
        v4: std::net::UdpSocket,
        v6: Option<std::net::UdpSocket>,
    ) -> io::Result<Box<dyn HostDgram>> {
        Ok(Box::new(DnsDgram {
            egress: self.0.clone(),
            inner: Some(lock(&self.0).adopt_udp(v4, v6)?),
            answers: VecDeque::new(),
        }))
    }

    fn connect_tcp(&self, ip: [u8; 16], v6: bool, port: u16) -> io::Result<Box<dyn HostConn>> {
        let up = lock(&self.0).connect_tcp(ip, v6, port);
        if port == DNS {
            return Ok(Box::new(Latch(Some(Box::new(DnsTcp::new(
                self.0.clone(),
                up,
            ))))));
        }
        Ok(Box::new(Latch(Some(up?))))
    }

    fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
        // A backend with no UDP still has the DNS its `resolve` answers.
        let inner = lock(&self.0).open_udp().ok();
        Ok(Box::new(DnsDgram {
            egress: self.0.clone(),
            inner,
            answers: VecDeque::new(),
        }))
    }

    fn open_icmp(&self, v6: bool) -> io::Result<Box<dyn HostDgram>> {
        lock(&self.0).open_icmp(v6)
    }

    fn link(&self) -> Option<Link> {
        lock(&self.0).link()
    }

    fn set_dns_servers(&self, servers: &[std::net::IpAddr]) {
        lock(&self.0).set_dns_servers(servers);
    }

    fn resolve(&self, name: &str, qtype: u16) -> Resolution {
        lock(&self.0).resolve(name, qtype)
    }

    fn udp_allowed(&self, ip: [u8; 16], v6: bool, port: u16) -> bool {
        lock(&self.0).udp_allowed(ip, v6, port)
    }

    fn save_state(&self) -> super::EgressState {
        lock(&self.0).save_state()
    }

    fn load_state(&self, state: &super::EgressState) {
        lock(&self.0).load_state(state);
    }
}

/// Whether `e` ends a connection (anything but "not now").
fn fatal(e: &io::Error) -> bool {
    !matches!(
        e.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
    )
}

/// A connection that, once its `send` or `recv` has failed, stays failed:
/// the guest sees `ECONNRESET` from then on, and the real connection is
/// dropped (closed).
#[derive(Debug)]
struct Latch(Option<Box<dyn HostConn>>);

impl Latch {
    fn check<T>(&mut self, r: io::Result<T>) -> io::Result<T> {
        if let Err(e) = &r
            && fatal(e)
        {
            self.0 = None;
        }
        r
    }
}

fn reset() -> io::Error {
    io::Error::new(io::ErrorKind::ConnectionReset, "connection failed")
}

impl HostConn for Latch {
    #[cfg(any(unix, nixvm_linux))]
    fn handoff_tcp(&self) -> io::Result<&std::net::TcpStream> {
        self.0
            .as_ref()
            .ok_or(io::ErrorKind::Unsupported)?
            .handoff_tcp()
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    fn snapshot_tcp(&self) -> io::Result<Option<TunnelTcpImage>> {
        self.0.as_ref().map_or(Ok(None), |c| c.snapshot_tcp())
    }
    fn recv(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let r = self.0.as_mut().ok_or_else(reset)?.recv(buf);
        self.check(r)
    }
    fn send(&mut self, buf: &[u8]) -> io::Result<usize> {
        let r = self.0.as_mut().ok_or_else(reset)?.send(buf);
        self.check(r)
    }
    fn shutdown_write(&mut self) {
        if let Some(c) = &mut self.0 {
            c.shutdown_write();
        }
    }
    fn poll_readable(&mut self) -> bool {
        self.0.as_mut().is_none_or(|c| c.poll_readable())
    }
    fn readable_len(&mut self) -> usize {
        self.0.as_mut().map_or(0, |c| c.readable_len())
    }
    fn poll_connect(&mut self) -> io::Result<bool> {
        let r = self.0.as_mut().ok_or_else(reset)?.poll_connect();
        self.check(r)
    }
    fn set_option(&mut self, opt: ConnOption) {
        if let Some(c) = &mut self.0 {
            c.set_option(opt);
        }
    }
    fn unsent(&mut self) -> Option<usize> {
        self.0.as_mut()?.unsent()
    }
}

/// A guest UDP socket's way out: DNS queries [`Egress::resolve`] answers are
/// answered here, from the address they went to; every other datagram goes
/// to the backend's socket if [`Egress::udp_allowed`] lets it.
#[derive(Debug)]
struct DnsDgram {
    egress: Shared,
    /// The backend's socket; `None` if it has no UDP.
    inner: Option<Box<dyn HostDgram>>,
    /// Answers made here, not yet received.
    answers: VecDeque<Datagram>,
}

/// How many answers made here may wait to be received.
const MAX_ANSWERS: usize = 64;

impl HostDgram for DnsDgram {
    #[cfg(any(unix, nixvm_linux))]
    fn handoff_udp(&self) -> io::Result<(&std::net::UdpSocket, Option<&std::net::UdpSocket>)> {
        self.inner
            .as_ref()
            .ok_or(io::ErrorKind::Unsupported)?
            .handoff_udp()
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    fn snapshot_udp(&self) -> Option<TunnelUdpImage> {
        let mut image = self.inner.as_ref()?.snapshot_udp()?;
        image.answers = self
            .answers
            .iter()
            .map(|(ip, v6, port, buf)| {
                (
                    crate::snapshot::image::InetImage {
                        ip: Bytes(ip.to_vec()),
                        v6: *v6,
                        port: *port,
                    },
                    Bytes(buf.clone()),
                )
            })
            .collect();
        Some(image)
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    fn restore_udp(&mut self, saved: &TunnelUdpImage) -> io::Result<()> {
        if saved.answers.len() > MAX_ANSWERS {
            return Err(io::ErrorKind::InvalidData.into());
        }
        self.answers = saved
            .answers
            .iter()
            .map(|(from, buf)| {
                let ip = from
                    .ip
                    .0
                    .as_slice()
                    .try_into()
                    .map_err(|_| io::ErrorKind::InvalidData)?;
                Ok((ip, from.v6, from.port, buf.0.clone()))
            })
            .collect::<io::Result<_>>()?;
        self.inner
            .as_mut()
            .ok_or(io::ErrorKind::Unsupported)?
            .restore_udp(saved)
    }
    fn send_to(&mut self, buf: &[u8], ip: [u8; 16], v6: bool, port: u16) -> io::Result<usize> {
        if port == DNS
            && let Some(q) = dns::parse_query(buf)
        {
            let r = lock(&self.egress).resolve(&q.name, q.qtype);
            if let Some(reply) = dns::answer(&q, r, q.udp_size) {
                // A full queue drops the answer, as a full socket buffer
                // drops a datagram.
                if self.answers.len() < MAX_ANSWERS {
                    self.answers.push_back((ip, v6, port, reply));
                }
                return Ok(buf.len());
            }
        }
        if !lock(&self.egress).udp_allowed(ip, v6, port) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the egress backend refuses this UDP destination",
            ));
        }
        match &mut self.inner {
            Some(d) => d.send_to(buf, ip, v6, port),
            None => Err(io::Error::new(
                io::ErrorKind::NetworkUnreachable,
                "the egress backend has no UDP",
            )),
        }
    }

    fn recv_from(&mut self) -> io::Result<Option<Datagram>> {
        if let Some(d) = self.answers.pop_front() {
            return Ok(Some(d));
        }
        match &mut self.inner {
            Some(d) => d.recv_from(),
            None => Ok(None),
        }
    }
}

/// How much may wait to go to the resolver before the guest is told to wait.
const TCP_BACKLOG: usize = 128 * 1024;

/// The guest's DNS over TCP (length-prefixed messages, RFC 7766): each query
/// [`Egress::resolve`] answers is answered here; the others go to the
/// address the guest connected to, over the backend's connection there (if
/// it made one), and its answers come back whole between ours. A stream that
/// isn't DNS queries goes through as it is from where it stops being one.
#[derive(Debug)]
struct DnsTcp {
    egress: Shared,
    /// The backend's connection to the resolver the guest asked.
    up: Option<Box<dyn HostConn>>,
    /// Why there is none.
    up_err: Option<io::ErrorKind>,
    /// The stream isn't (or is no longer) DNS: everything passes.
    raw: bool,
    /// The guest's part of a message not complete yet.
    from_guest: Vec<u8>,
    /// What goes to the resolver next.
    to_up: Vec<u8>,
    /// The resolver's part of a message not complete yet.
    from_up: Vec<u8>,
    /// What the guest reads next: whole answers.
    to_guest: VecDeque<u8>,
    /// The resolver closed its side.
    up_eof: bool,
    /// The guest's write side.
    shut: Shut,
    /// The connection failed; every later call says so.
    failed: Option<io::ErrorKind>,
}

/// Where the guest's `shutdown(SHUT_WR)` stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shut {
    Open,
    /// Asked; forwarded once what waits for the resolver is out.
    Pending,
    Sent,
}

impl DnsTcp {
    fn new(egress: Shared, up: io::Result<Box<dyn HostConn>>) -> Self {
        let (up, up_err) = match up {
            Ok(c) => (Some(c), None),
            Err(e) => (None, Some(e.kind())),
        };
        Self {
            egress,
            up,
            up_err,
            raw: false,
            from_guest: Vec::new(),
            to_up: Vec::new(),
            from_up: Vec::new(),
            to_guest: VecDeque::new(),
            up_eof: false,
            shut: Shut::Open,
            failed: None,
        }
    }

    fn fail(&mut self, kind: io::ErrorKind) -> io::Error {
        self.failed = Some(kind);
        self.up = None;
        io::Error::new(kind, "DNS over TCP failed")
    }

    /// Answer or forward the guest's whole messages, while the answers it
    /// hasn't read are fewer than a backlog (a guest that asks and never
    /// reads is not answered without end: its questions wait, and then
    /// its sends do).
    fn take_queries(&mut self) {
        while !self.raw && self.to_guest.len() < TCP_BACKLOG {
            let Some(frame) = dns::take_frame(&mut self.from_guest) else {
                return;
            };
            let Some(q) = dns::parse_query(&frame) else {
                // Not DNS: this and all that follows go through as they are.
                self.raw = true;
                self.to_up.extend_from_slice(&dns::framed(&frame));
                self.to_up.append(&mut self.from_guest);
                return;
            };
            let r = lock(&self.egress).resolve(&q.name, q.qtype);
            match dns::answer(&q, r, usize::from(u16::MAX)) {
                Some(reply) => self.to_guest.extend(dns::framed(&reply)),
                None => self.to_up.extend_from_slice(&dns::framed(&frame)),
            }
        }
    }

    /// Move what's waiting to the resolver and what it sent back. An error
    /// fails the connection.
    fn pump(&mut self) -> io::Result<()> {
        if let Some(kind) = self.failed {
            return Err(io::Error::new(kind, "DNS over TCP failed"));
        }
        if !self.to_up.is_empty() && self.up.is_none() {
            let kind = self.up_err.unwrap_or(io::ErrorKind::ConnectionRefused);
            return Err(self.fail(kind));
        }
        let Some(up) = &mut self.up else {
            return Ok(());
        };
        while !self.to_up.is_empty() {
            match up.send(&self.to_up) {
                Ok(0) => break,
                Ok(n) => {
                    self.to_up.drain(..n);
                }
                Err(e) if !fatal(&e) => break,
                Err(e) => return Err(self.fail(e.kind())),
            }
        }
        if self.shut == Shut::Pending && self.to_up.is_empty() {
            up.shutdown_write();
            self.shut = Shut::Sent;
        }
        let mut buf = [0u8; 16 * 1024];
        while !self.up_eof && self.to_guest.len() < TCP_BACKLOG {
            let Some(up) = &mut self.up else { break };
            match up.recv(&mut buf) {
                Ok(0) => self.up_eof = true,
                Ok(n) if self.raw => self.to_guest.extend(&buf[..n]),
                Ok(n) => {
                    self.from_up.extend_from_slice(&buf[..n]);
                    while let Some(m) = dns::take_frame(&mut self.from_up) {
                        self.to_guest.extend(dns::framed(&m));
                    }
                }
                Err(e) if !fatal(&e) => break,
                Err(e) => return Err(self.fail(e.kind())),
            }
        }
        // Switched to passing through: a partial answer goes as it is.
        if self.raw && !self.from_up.is_empty() {
            self.to_guest.extend(self.from_up.drain(..));
        }
        Ok(())
    }

    /// Whether the guest has read all it will get.
    fn at_eof(&self) -> bool {
        self.to_guest.is_empty() && (self.up_eof || (self.up.is_none() && self.shut != Shut::Open))
    }
}

impl HostConn for DnsTcp {
    #[cfg(any(unix, nixvm_linux))]
    fn handoff_tcp(&self) -> io::Result<&std::net::TcpStream> {
        self.up
            .as_ref()
            .ok_or(io::ErrorKind::Unsupported)?
            .handoff_tcp()
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    fn snapshot_tcp(&self) -> io::Result<Option<TunnelTcpImage>> {
        let Some(up) = &self.up else { return Ok(None) };
        let Some(mut image) = up.snapshot_tcp()? else {
            return Ok(None);
        };
        image.dns = Some(DnsStreamImage {
            from_guest: Bytes(self.from_guest.clone()),
            to_up: Bytes(self.to_up.clone()),
            from_up: Bytes(self.from_up.clone()),
            to_guest: Bytes(self.to_guest.iter().copied().collect()),
            raw: self.raw,
            up_eof: self.up_eof,
            shut: match self.shut {
                Shut::Open => 0,
                Shut::Pending => 1,
                Shut::Sent => 2,
            },
            pending: Vec::new(),
        });
        Ok(Some(image))
    }
    fn send(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.to_up.len() + self.from_guest.len() >= TCP_BACKLOG {
            self.pump()?;
            if self.to_up.len() + self.from_guest.len() >= TCP_BACKLOG {
                return Err(io::ErrorKind::WouldBlock.into());
            }
        }
        if self.raw {
            self.to_up.extend_from_slice(buf);
        } else {
            self.from_guest.extend_from_slice(buf);
            self.take_queries();
        }
        self.pump()?;
        Ok(buf.len())
    }

    fn recv(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.take_queries();
        self.pump()?;
        if self.to_guest.is_empty() {
            return if self.at_eof() {
                Ok(0)
            } else {
                Err(io::ErrorKind::WouldBlock.into())
            };
        }
        let n = buf.len().min(self.to_guest.len());
        for (dst, src) in buf.iter_mut().zip(self.to_guest.drain(..n)) {
            *dst = src;
        }
        Ok(n)
    }

    fn shutdown_write(&mut self) {
        if self.shut == Shut::Open {
            self.shut = Shut::Pending;
        }
        let _ = self.pump();
    }

    fn poll_readable(&mut self) -> bool {
        self.pump().is_err() || !self.to_guest.is_empty() || self.at_eof()
    }

    fn readable_len(&mut self) -> usize {
        let _ = self.pump();
        self.to_guest.len()
    }

    fn poll_connect(&mut self) -> io::Result<bool> {
        match &mut self.up {
            Some(up) => up.poll_connect(),
            None => Ok(true),
        }
    }

    fn set_option(&mut self, opt: ConnOption) {
        if let Some(up) = &mut self.up {
            up.set_option(opt);
        }
    }

    fn unsent(&mut self) -> Option<usize> {
        self.up.as_mut()?.unsent()
    }
}

#[cfg(test)]
mod tests {
    use super::super::dns::tests::{query, rcode_and_addrs};
    use super::super::qtype::A;
    use super::*;
    use std::net::IpAddr;

    /// A backend that answers `known.test` itself, passes other names,
    /// refuses UDP to port 9 and connects nowhere (or to `Echo`).
    #[derive(Debug)]
    struct Hook {
        tcp: bool,
    }

    /// A connection that echoes what it's sent.
    #[derive(Debug, Default)]
    struct Echo(VecDeque<u8>);
    impl HostConn for Echo {
        fn recv(&mut self, b: &mut [u8]) -> io::Result<usize> {
            if self.0.is_empty() {
                return Err(io::ErrorKind::WouldBlock.into());
            }
            let n = b.len().min(self.0.len());
            for (d, s) in b.iter_mut().zip(self.0.drain(..n)) {
                *d = s;
            }
            Ok(n)
        }
        fn send(&mut self, b: &[u8]) -> io::Result<usize> {
            if b.starts_with(b"\0\x03bad") {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
            self.0.extend(b);
            Ok(b.len())
        }
        fn shutdown_write(&mut self) {}
        fn poll_readable(&mut self) -> bool {
            !self.0.is_empty()
        }
    }

    /// A datagram socket that records what it's sent.
    #[derive(Debug, Default)]
    struct Sink(Arc<Mutex<Vec<u16>>>);
    impl HostDgram for Sink {
        fn send_to(&mut self, b: &[u8], _: [u8; 16], _: bool, port: u16) -> io::Result<usize> {
            self.0.lock().unwrap().push(port);
            Ok(b.len())
        }
        fn recv_from(&mut self) -> io::Result<Option<Datagram>> {
            Ok(None)
        }
    }

    impl Egress for Hook {
        fn connect_tcp(&self, _: [u8; 16], _: bool, _: u16) -> io::Result<Box<dyn HostConn>> {
            if self.tcp {
                Ok(Box::new(Echo::default()))
            } else {
                Err(io::ErrorKind::ConnectionRefused.into())
            }
        }
        fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
            Err(io::ErrorKind::Unsupported.into())
        }
        fn resolve(&self, name: &str, _: u16) -> Resolution {
            match name {
                "known.test" => Resolution::Addresses(vec![IpAddr::from([192, 0, 2, 1])]),
                "gone.test" => Resolution::NxDomain,
                _ => Resolution::Pass,
            }
        }
        fn udp_allowed(&self, _: [u8; 16], _: bool, port: u16) -> bool {
            port != 9
        }
    }

    #[derive(Debug)]
    struct WithUdp(Arc<Mutex<Vec<u16>>>);
    impl Egress for WithUdp {
        fn connect_tcp(&self, _: [u8; 16], _: bool, _: u16) -> io::Result<Box<dyn HostConn>> {
            Err(io::ErrorKind::ConnectionRefused.into())
        }
        fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
            Ok(Box::new(Sink(self.0.clone())))
        }
        fn resolve(&self, name: &str, q: u16) -> Resolution {
            Hook { tcp: false }.resolve(name, q)
        }
        fn udp_allowed(&self, ip: [u8; 16], v6: bool, port: u16) -> bool {
            Hook { tcp: false }.udp_allowed(ip, v6, port)
        }
    }

    const RESOLVER: [u8; 16] = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

    #[test]
    fn udp_dns_the_backend_answers_comes_back_from_the_resolver_asked() {
        let e = Intercept::new(Box::new(Hook { tcp: false }));
        let mut d = e.open_udp().unwrap();
        d.send_to(&query(5, "known.test", A, false), RESOLVER, false, 53)
            .unwrap();
        let (ip, v6, port, m) = d.recv_from().unwrap().unwrap();
        assert_eq!((ip, v6, port), (RESOLVER, false, 53));
        assert_eq!(rcode_and_addrs(&m), (0, vec![IpAddr::from([192, 0, 2, 1])]));
        d.send_to(&query(6, "gone.test", A, false), RESOLVER, false, 53)
            .unwrap();
        assert_eq!(rcode_and_addrs(&d.recv_from().unwrap().unwrap().3).0, 3);
        assert!(d.recv_from().unwrap().is_none());
        // A backend without UDP: what it doesn't answer can't leave.
        let r = d.send_to(&query(7, "other.test", A, false), RESOLVER, false, 53);
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::NetworkUnreachable);
    }

    #[test]
    fn udp_by_destination() {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let e = Intercept::new(Box::new(WithUdp(sent.clone())));
        let mut d = e.open_udp().unwrap();
        // Passed DNS and an allowed port go out; port 9 doesn't.
        d.send_to(&query(1, "other.test", A, false), RESOLVER, false, 53)
            .unwrap();
        d.send_to(b"quic", RESOLVER, false, 443).unwrap();
        let r = d.send_to(b"x", RESOLVER, false, 9);
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        // Not DNS to port 53 is just a datagram.
        d.send_to(b"not dns", RESOLVER, false, 53).unwrap();
        assert_eq!(*sent.lock().unwrap(), [53, 443, 53]);
    }

    fn read_all(c: &mut dyn HostConn) -> Vec<u8> {
        let mut out = Vec::new();
        let mut b = [0u8; 7];
        while let Ok(n) = c.recv(&mut b) {
            if n == 0 {
                break;
            }
            out.extend_from_slice(&b[..n]);
        }
        out
    }

    #[test]
    fn tcp_dns_answered_here_and_passed_on_in_whole_messages() {
        let e = Intercept::new(Box::new(Hook { tcp: true }));
        let mut c = e.connect_tcp(RESOLVER, false, 53).unwrap();
        assert!(c.poll_connect().unwrap());
        // A known name and a passed one (the echo "resolver" sends the query
        // back), split at odd places.
        let mut stream = dns::framed(&query(1, "known.test", A, false));
        stream.extend(dns::framed(&query(2, "other.test", A, false)));
        for chunk in stream.chunks(5) {
            assert_eq!(c.send(chunk).unwrap(), chunk.len());
        }
        let mut got = read_all(&mut *c);
        let first = dns::take_frame(&mut got).unwrap();
        assert_eq!(
            rcode_and_addrs(&first).1,
            vec![IpAddr::from([192, 0, 2, 1])]
        );
        let second = dns::take_frame(&mut got).unwrap();
        assert_eq!(second, query(2, "other.test", A, false), "forwarded");
        assert_eq!(got, Vec::<u8>::new());
    }

    /// A guest that asks for names the backend answers and reads nothing:
    /// the answers were queued without end.
    #[test]
    fn tcp_dns_answers_nobody_reads_are_not_made_without_end() {
        let e = Intercept::new(Box::new(Hook { tcp: true }));
        let mut c = e.connect_tcp(RESOLVER, false, 53).unwrap();
        let one = dns::framed(&query(7, "gone.test", A, false));
        let many = one.repeat(4096);
        let mut asked = 0usize;
        for _ in 0..64 {
            match c.send(&many) {
                Ok(n) => asked += n / one.len(),
                Err(e) => {
                    assert_eq!(e.kind(), io::ErrorKind::WouldBlock);
                    break;
                }
            }
        }
        assert!(asked < 64 * 4096, "every send was taken");
        assert!(c.readable_len() < 2 * TCP_BACKLOG, "{}", c.readable_len());
        // And every question taken is answered once the guest reads.
        let mut got = read_all(&mut *c);
        let mut answers = 0;
        while dns::take_frame(&mut got).is_some() {
            answers += 1;
        }
        assert_eq!(answers, asked);
    }

    #[test]
    fn tcp_dns_without_a_resolver_connection() {
        let e = Intercept::new(Box::new(Hook { tcp: false }));
        let mut c = e.connect_tcp(RESOLVER, false, 53).unwrap();
        assert!(c.poll_connect().unwrap(), "accepted here");
        c.send(&dns::framed(&query(1, "known.test", A, false)))
            .unwrap();
        let mut got = read_all(&mut *c);
        assert!(dns::take_frame(&mut got).is_some());
        // A query nobody here answers can't go anywhere: the connection
        // fails, and stays failed.
        let r = c.send(&dns::framed(&query(2, "other.test", A, false)));
        assert!(r.is_err());
        assert_eq!(
            c.send(b"x").unwrap_err().kind(),
            io::ErrorKind::ConnectionReset
        );
        assert!(c.poll_readable());
        let mut b = [0u8; 4];
        assert_eq!(
            c.recv(&mut b).unwrap_err().kind(),
            io::ErrorKind::ConnectionReset
        );
    }

    #[test]
    fn a_send_error_latches() {
        let e = Intercept::new(Box::new(Hook { tcp: true }));
        let mut c = e.connect_tcp(RESOLVER, false, 80).unwrap();
        assert_eq!(c.send(b"ok").unwrap(), 2);
        let r = c.send(b"\0\x03bad");
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(
            c.send(b"ok").unwrap_err().kind(),
            io::ErrorKind::ConnectionReset
        );
        let mut b = [0u8; 4];
        assert_eq!(
            c.recv(&mut b).unwrap_err().kind(),
            io::ErrorKind::ConnectionReset
        );
        assert!(c.poll_readable());
    }
}
