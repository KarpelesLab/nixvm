//! An exact host-name allowlist over any backend: [`NameAllowlist`].

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt;
use std::io;
use std::net::IpAddr;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::sniff::{self, Sniff};
use super::{ConnOption, Datagram, Egress, HostConn, HostDgram, Link, Resolution, dns};

/// The host names a guest may reach, by name: `example.com` exactly, or
/// `*.example.com` for any name under it (not `example.com` itself).
///
/// [`wrap`](Self::wrap) puts it over a backend ([`Allowlisted`]); for the
/// host's network, give [`Network::allowlist`](crate::Network::allowlist) to
/// [`SandboxBuilder::network`](crate::sandbox::SandboxBuilder::network) (or
/// run `nixvm run --allow-host NAME`). Then:
///
/// * **DNS**: only names on the list resolve (the backend's own
///   [`Egress::resolve`] first, else the guest's resolver over the
///   backend's UDP or TCP); every other name is `NXDOMAIN`. The addresses
///   each allowed name resolved to are remembered.
/// * **TCP** reaches only those addresses, and on each connection the first
///   bytes the guest sends must name an allowed host that resolved to that
///   address: a TLS ClientHello's server name (SNI), or an HTTP/1.x
///   request's `Host`. Up to 16 KiB is held back to read it, then the
///   connection passes through untouched. A connection naming another host,
///   or none (another protocol, no SNI, an encrypted ClientHello), is reset
///   — unless [`allow_by_address`](Self::allow_by_address) lets one naming
///   none through. A connection to an address none of them resolved to is
///   refused (`ECONNREFUSED`).
/// * **UDP** carries only DNS queries for allowed names; any other datagram
///   fails with `EPERM`. No ICMP.
///
/// What it can't see: what an allowed TLS connection carries (an HTTP
/// request inside it may ask the same server for another host — "domain
/// fronting" — which only the server can refuse), and later requests on a
/// reused HTTP/1.x connection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NameAllowlist {
    exact: BTreeSet<String>,
    /// `*.example.com` as `.example.com`.
    suffixes: BTreeSet<String>,
    by_address: bool,
}

/// A pattern [`NameAllowlist::allow`] can't take.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatternError(String);

impl fmt::Display for PatternError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "`{}` isn't a host name or `*.` followed by one", self.0)
    }
}

impl std::error::Error for PatternError {}

impl NameAllowlist {
    /// An empty list: no name resolves, nothing is reached.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Also allow `pattern`: a host name (`example.com`; case and a
    /// trailing dot don't matter), or `*.` and one (`*.example.com`) for
    /// every name under it.
    ///
    /// # Errors
    /// [`PatternError`] for anything else (an address, a URL, a bare `*`).
    pub fn allow(mut self, pattern: impl AsRef<str>) -> Result<Self, PatternError> {
        let p = pattern.as_ref();
        let bad = || PatternError(p.to_string());
        match p.strip_prefix("*.") {
            Some(rest) => {
                let name = sniff::host_name(rest.as_bytes()).ok_or_else(bad)?;
                self.suffixes.insert(format!(".{name}"));
            }
            None => {
                let name = sniff::host_name(p.as_bytes()).ok_or_else(bad)?;
                self.exact.insert(name);
            }
        }
        Ok(self)
    }

    /// Let through a connection to an allowed name's address whose first
    /// bytes name no host at all (another protocol than TLS or HTTP/1.x, a
    /// ClientHello without a server name). One naming a host off the list is
    /// still reset. Off by default.
    #[must_use]
    pub fn allow_by_address(mut self, yes: bool) -> Self {
        self.by_address = yes;
        self
    }

    /// Whether `name` (lower-case, no trailing dot) is on the list.
    #[must_use]
    pub fn allows(&self, name: &str) -> bool {
        if self.exact.contains(name) {
            return true;
        }
        // Every suffix of `name` starting at a dot.
        name.match_indices('.')
            .any(|(i, _)| i > 0 && self.suffixes.contains(&name[i..]))
    }

    /// Whether nothing is on the list.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.exact.is_empty() && self.suffixes.is_empty()
    }

    /// This list over `inner`, the backend that carries what it lets through.
    #[must_use]
    pub fn wrap(&self, inner: Box<dyn Egress>) -> Allowlisted {
        Allowlisted {
            list: Arc::new(self.clone()),
            inner,
            seen: Arc::new(Mutex::new(Seen::default())),
        }
    }
}

/// A backend filtered by a [`NameAllowlist`] (made by
/// [`NameAllowlist::wrap`]).
#[derive(Debug)]
pub struct Allowlisted {
    list: Arc<NameAllowlist>,
    inner: Box<dyn Egress>,
    seen: Arc<Mutex<Seen>>,
}

/// How many (address, name) pairs are remembered at most; past it, new
/// addresses aren't (and can't be reached).
const MAX_SEEN: usize = 65_536;

/// The addresses allowed names resolved to.
#[derive(Debug, Default)]
struct Seen {
    names: HashMap<IpAddr, BTreeSet<String>>,
    count: usize,
}

impl Seen {
    fn learn(&mut self, name: &str, addrs: &[IpAddr]) {
        for a in addrs {
            let a = canonical(*a);
            let set = self.names.entry(a).or_default();
            if !set.contains(name) && self.count < MAX_SEEN {
                set.insert(name.to_string());
                self.count += 1;
            }
        }
    }

    fn knows(&self, a: IpAddr) -> bool {
        self.names.get(&a).is_some_and(|s| !s.is_empty())
    }

    fn resolved_to(&self, name: &str, a: IpAddr) -> bool {
        self.names.get(&a).is_some_and(|s| s.contains(name))
    }
}

fn locked(s: &Mutex<Seen>) -> MutexGuard<'_, Seen> {
    s.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An IPv4-mapped IPv6 address as the IPv4 one.
fn canonical(a: IpAddr) -> IpAddr {
    match a {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(a, IpAddr::V4),
        v4 @ IpAddr::V4(_) => v4,
    }
}

fn ip_of(ip: [u8; 16], v6: bool) -> IpAddr {
    canonical(if v6 {
        IpAddr::from(ip)
    } else {
        IpAddr::from([ip[0], ip[1], ip[2], ip[3]])
    })
}

fn denied(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, what.to_string())
}

impl Egress for Allowlisted {
    fn connect_tcp(&self, ip: [u8; 16], v6: bool, port: u16) -> io::Result<Box<dyn HostConn>> {
        if port == 53 {
            // DNS over TCP to the guest's resolver: queries for allowed
            // names only.
            let inner = self.inner.connect_tcp(ip, v6, port)?;
            return Ok(Box::new(DnsFilter::new(self, inner)));
        }
        let addr = ip_of(ip, v6);
        if !locked(&self.seen).knows(addr) {
            return Err(io::Error::new(
                io::ErrorKind::ConnectionRefused,
                "no allowed name resolved to this address",
            ));
        }
        let inner = self.inner.connect_tcp(ip, v6, port)?;
        Ok(Box::new(NamedConn {
            inner: Some(inner),
            addr,
            list: self.list.clone(),
            seen: self.seen.clone(),
            state: State::Sniffing(Vec::new()),
        }))
    }

    fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
        Ok(Box::new(DnsOnlyDgram {
            inner: self.inner.open_udp()?,
            list: self.list.clone(),
            seen: self.seen.clone(),
            pending: VecDeque::new(),
        }))
    }

    fn link(&self) -> Option<Link> {
        self.inner.link()
    }

    fn resolve(&self, name: &str, qtype: u16) -> Resolution {
        if !self.list.allows(name) {
            return Resolution::NxDomain;
        }
        let r = self.inner.resolve(name, qtype);
        match &r {
            Resolution::Addresses(a) => locked(&self.seen).learn(name, a),
            Resolution::Response(m) => {
                if let Some(a) = dns::parse_answer(m)
                    && a.name == name
                {
                    locked(&self.seen).learn(name, &a.addrs);
                }
            }
            _ => {}
        }
        r
    }

    fn udp_allowed(&self, ip: [u8; 16], v6: bool, port: u16) -> bool {
        port == 53 && self.inner.udp_allowed(ip, v6, port)
    }
}

/// Queries in flight a resolver's answers are matched against, at most.
const MAX_PENDING: usize = 64;

/// Remember that query `id` asked for `name`.
fn expect(pending: &mut VecDeque<(u16, String)>, id: u16, name: String) {
    if pending.len() == MAX_PENDING {
        pending.pop_front();
    }
    pending.push_back((id, name));
}

/// Learn the addresses an answer to one of `pending` gives.
fn learn_from(pending: &mut VecDeque<(u16, String)>, seen: &Mutex<Seen>, msg: &[u8]) {
    let Some(a) = dns::parse_answer(msg) else {
        return;
    };
    if let Some(i) = pending
        .iter()
        .position(|(id, name)| *id == a.id && *name == a.name)
    {
        pending.remove(i);
        locked(seen).learn(&a.name, &a.addrs);
    }
}

/// UDP that carries only DNS queries for allowed names to port 53, and
/// learns the addresses their answers give.
#[derive(Debug)]
struct DnsOnlyDgram {
    inner: Box<dyn HostDgram>,
    list: Arc<NameAllowlist>,
    seen: Arc<Mutex<Seen>>,
    pending: VecDeque<(u16, String)>,
}

impl HostDgram for DnsOnlyDgram {
    fn send_to(&mut self, buf: &[u8], ip: [u8; 16], v6: bool, port: u16) -> io::Result<usize> {
        let q = (port == 53).then(|| dns::parse_query(buf)).flatten();
        let Some(q) = q.filter(|q| self.list.allows(&q.name)) else {
            return Err(denied("only DNS for allowed names leaves over UDP"));
        };
        expect(&mut self.pending, q.id, q.name);
        self.inner.send_to(buf, ip, v6, port)
    }

    fn recv_from(&mut self) -> io::Result<Option<Datagram>> {
        let d = self.inner.recv_from()?;
        if let Some((_, _, 53, msg)) = &d {
            learn_from(&mut self.pending, &self.seen, msg);
        }
        Ok(d)
    }
}

/// DNS over TCP that carries only queries for allowed names, and learns the
/// addresses their answers give.
#[derive(Debug)]
struct DnsFilter {
    inner: Box<dyn HostConn>,
    list: Arc<NameAllowlist>,
    seen: Arc<Mutex<Seen>>,
    pending: VecDeque<(u16, String)>,
    /// The guest's part of a query not complete yet.
    from_guest: Vec<u8>,
    /// Checked queries not yet sent.
    to_up: Vec<u8>,
    /// A copy of the answers' stream, to read them whole.
    from_up: Vec<u8>,
}

impl DnsFilter {
    fn new(a: &Allowlisted, inner: Box<dyn HostConn>) -> Self {
        Self {
            inner,
            list: a.list.clone(),
            seen: a.seen.clone(),
            pending: VecDeque::new(),
            from_guest: Vec::new(),
            to_up: Vec::new(),
            from_up: Vec::new(),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        while !self.to_up.is_empty() {
            match self.inner.send(&self.to_up) {
                Ok(0) => break,
                Ok(n) => {
                    self.to_up.drain(..n);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

impl HostConn for DnsFilter {
    fn send(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.flush()?;
        if self.to_up.len() + self.from_guest.len() > 2 * 65_538 {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        self.from_guest.extend_from_slice(buf);
        while let Some(frame) = dns::take_frame(&mut self.from_guest) {
            let q = dns::parse_query(&frame).filter(|q| self.list.allows(&q.name));
            let Some(q) = q else {
                return Err(denied("only DNS for allowed names"));
            };
            expect(&mut self.pending, q.id, q.name);
            self.to_up.extend_from_slice(&dns::framed(&frame));
        }
        self.flush()?;
        Ok(buf.len())
    }

    fn recv(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.flush()?;
        let n = self.inner.recv(buf)?;
        if self.from_up.len() + n <= 2 * 65_538 {
            self.from_up.extend_from_slice(&buf[..n]);
        }
        while let Some(m) = dns::take_frame(&mut self.from_up) {
            learn_from(&mut self.pending, &self.seen, &m);
        }
        Ok(n)
    }

    fn shutdown_write(&mut self) {
        let _ = self.flush();
        self.inner.shutdown_write();
    }
    fn poll_readable(&mut self) -> bool {
        self.inner.poll_readable()
    }
    fn readable_len(&mut self) -> usize {
        self.inner.readable_len()
    }
    fn poll_connect(&mut self) -> io::Result<bool> {
        self.inner.poll_connect()
    }
    fn set_option(&mut self, opt: ConnOption) {
        self.inner.set_option(opt);
    }
    fn unsent(&mut self) -> Option<usize> {
        self.inner.unsent()
    }
}

#[derive(Debug)]
enum State {
    /// Reading the first bytes for the name they ask for; nothing sent yet.
    Sniffing(Vec<u8>),
    /// Allowed: sending what was held back.
    Flushing(Vec<u8>),
    /// Allowed, all sent: a plain pass-through.
    Open,
}

/// A TCP connection to an allowed name's address, let through once its
/// first bytes name an allowed host that resolved to that address.
#[derive(Debug)]
struct NamedConn {
    /// `None` once refused.
    inner: Option<Box<dyn HostConn>>,
    addr: IpAddr,
    list: Arc<NameAllowlist>,
    seen: Arc<Mutex<Seen>>,
    state: State,
}

impl NamedConn {
    /// Whether a connection whose start says `s` may go on.
    fn allowed(&self, s: &Sniff) -> bool {
        match s {
            Sniff::Name(n) => self.list.allows(n) && locked(&self.seen).resolved_to(n, self.addr),
            Sniff::NoName | Sniff::NeedMore => self.list.by_address,
        }
    }

    fn refuse(&mut self) -> io::Error {
        self.inner = None;
        denied("the connection doesn't name an allowed host")
    }

    /// Send what was held back; whether all of it is out.
    fn flush(&mut self) -> io::Result<bool> {
        let State::Flushing(held) = &mut self.state else {
            return Ok(true);
        };
        let conn = self.inner.as_mut().ok_or_else(|| denied("refused"))?;
        while !held.is_empty() {
            match conn.send(held) {
                Ok(0) => return Ok(false),
                Ok(n) => {
                    held.drain(..n);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(false),
                Err(e) => return Err(e),
            }
        }
        self.state = State::Open;
        Ok(true)
    }

    /// Decide on what's held back now: let it through or refuse.
    fn decide(&mut self, s: &Sniff) -> io::Result<()> {
        if !self.allowed(s) {
            return Err(self.refuse());
        }
        if let State::Sniffing(held) = &mut self.state {
            self.state = State::Flushing(std::mem::take(held));
        }
        self.flush().map(|_| ())
    }
}

impl HostConn for NamedConn {
    fn send(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.inner.is_none() {
            return Err(denied("refused"));
        }
        match &mut self.state {
            State::Open => self.inner.as_mut().map_or(Ok(0), |c| c.send(buf)),
            State::Flushing(_) => {
                if !self.flush()? {
                    return Err(io::ErrorKind::WouldBlock.into());
                }
                self.inner.as_mut().map_or(Ok(0), |c| c.send(buf))
            }
            State::Sniffing(held) => {
                let take = buf.len().min(sniff::LIMIT - held.len());
                held.extend_from_slice(&buf[..take]);
                let s = sniff::sniff(held);
                if s == Sniff::NeedMore && held.len() < sniff::LIMIT {
                    return Ok(take);
                }
                self.decide(&s)?;
                Ok(take)
            }
        }
    }

    fn recv(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        // What the server says needs no checking: it was reached by address.
        match &mut self.inner {
            Some(c) => c.recv(buf),
            None => Err(denied("refused")),
        }
    }

    fn shutdown_write(&mut self) {
        // The guest has said all it will: decide on what it said.
        if let State::Sniffing(held) = &self.state {
            let s = sniff::sniff(held);
            if self.decide(&s).is_err() {
                return;
            }
        }
        let _ = self.flush();
        if let Some(c) = &mut self.inner {
            c.shutdown_write();
        }
    }

    fn poll_readable(&mut self) -> bool {
        let _ = self.flush();
        self.inner.as_mut().is_none_or(|c| c.poll_readable())
    }
    fn readable_len(&mut self) -> usize {
        self.inner.as_mut().map_or(0, |c| c.readable_len())
    }
    fn poll_connect(&mut self) -> io::Result<bool> {
        match &mut self.inner {
            Some(c) => c.poll_connect(),
            None => Err(denied("refused")),
        }
    }
    fn set_option(&mut self, opt: ConnOption) {
        if let Some(c) = &mut self.inner {
            c.set_option(opt);
        }
    }
    fn unsent(&mut self) -> Option<usize> {
        let held = match &self.state {
            State::Sniffing(h) | State::Flushing(h) => h.len(),
            State::Open => 0,
        };
        Some(self.inner.as_mut()?.unsent()? + held)
    }
}

#[cfg(test)]
mod tests {
    use super::super::dns::tests::{query, rcode_and_addrs};
    use super::super::qtype::{A, AAAA};
    use super::super::sniff::tests::client_hello_for;
    use super::*;

    #[test]
    fn patterns() {
        let l = NameAllowlist::new()
            .allow("Example.COM.")
            .unwrap()
            .allow("*.cdn.test")
            .unwrap();
        assert!(l.allows("example.com"));
        assert!(!l.allows("www.example.com"));
        assert!(!l.allows("example.com.evil"));
        assert!(l.allows("a.cdn.test") && l.allows("a.b.cdn.test"));
        assert!(!l.allows("cdn.test"), "a wildcard isn't its own name");
        assert!(!l.allows("xcdn.test"));
        for bad in [
            "",
            "*",
            "*.",
            "http://a.test/",
            "a b",
            "a..b",
            "1.2.3.4:80",
            "*.*.a",
        ] {
            assert!(NameAllowlist::new().allow(bad).is_err(), "{bad}");
        }
        assert!(NameAllowlist::new().is_empty());
    }

    /// A backend whose `resolve` maps names, and whose connections record
    /// what reaches them.
    #[derive(Debug, Default)]
    struct Fake(Arc<Mutex<Vec<u8>>>);
    #[derive(Debug)]
    struct Rec(Arc<Mutex<Vec<u8>>>);
    impl HostConn for Rec {
        fn recv(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::ErrorKind::WouldBlock.into())
        }
        fn send(&mut self, b: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn shutdown_write(&mut self) {}
        fn poll_readable(&mut self) -> bool {
            false
        }
    }
    impl Egress for Fake {
        fn connect_tcp(&self, _: [u8; 16], _: bool, _: u16) -> io::Result<Box<dyn HostConn>> {
            Ok(Box::new(Rec(self.0.clone())))
        }
        fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
            Err(io::ErrorKind::Unsupported.into())
        }
        fn resolve(&self, name: &str, _: u16) -> Resolution {
            match name {
                "a.test" | "b.test" | "off.test" => {
                    Resolution::Addresses(vec![IpAddr::from([203, 0, 113, 7])])
                }
                _ => Resolution::Pass,
            }
        }
    }

    const ADDR: [u8; 16] = [203, 0, 113, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

    fn setup(by_address: bool) -> (Allowlisted, Arc<Mutex<Vec<u8>>>) {
        let got = Arc::new(Mutex::new(Vec::new()));
        let l = NameAllowlist::new()
            .allow("a.test")
            .unwrap()
            .allow("b.test")
            .unwrap()
            .allow_by_address(by_address);
        (l.wrap(Box::new(Fake(got.clone()))), got)
    }

    #[test]
    fn only_listed_names_resolve_and_only_their_addresses_connect() {
        let (e, _) = setup(false);
        assert!(e.connect_tcp(ADDR, false, 443).is_err(), "not resolved yet");
        assert_eq!(e.resolve("off.test", A), Resolution::NxDomain);
        assert!(e.connect_tcp(ADDR, false, 443).is_err(), "still not");
        assert!(matches!(e.resolve("a.test", A), Resolution::Addresses(_)));
        assert!(e.connect_tcp(ADDR, false, 443).is_ok());
        // The same address as IPv4-mapped IPv6.
        let mut mapped = [0u8; 16];
        mapped[10..12].copy_from_slice(&[0xff, 0xff]);
        mapped[12..].copy_from_slice(&ADDR[..4]);
        assert!(e.connect_tcp(mapped, true, 443).is_ok());
        assert!(e.connect_tcp([1; 16], true, 443).is_err());
    }

    #[test]
    fn a_connection_must_name_an_allowed_host_that_resolved_there() {
        let (e, got) = setup(false);
        e.resolve("a.test", A);
        // An allowed SNI, sent in pieces: nothing goes out until it's read,
        // then all of it, then the rest as it comes.
        let mut c = e.connect_tcp(ADDR, false, 443).unwrap();
        let hello = client_hello_for("a.test");
        let chunks: Vec<&[u8]> = hello.chunks(10).collect();
        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(c.send(chunk).unwrap(), chunk.len());
            if i + 1 < chunks.len() {
                assert!(
                    got.lock().unwrap().is_empty(),
                    "sent before the name was read"
                );
            }
        }
        assert_eq!(*got.lock().unwrap(), hello);
        c.send(b"more").unwrap();
        assert!(got.lock().unwrap().ends_with(b"more"));
        got.lock().unwrap().clear();
        // b.test is allowed but never resolved to this address (it was
        // never resolved at all): refused. So is a name off the list.
        for name in ["b.test", "off.test"] {
            let mut c = e.connect_tcp(ADDR, false, 443).unwrap();
            let r = c.send(&client_hello_for(name));
            assert_eq!(r.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
            assert!(c.send(b"x").is_err());
        }
        // HTTP: the Host decides.
        let mut c = e.connect_tcp(ADDR, false, 80).unwrap();
        c.send(b"GET / HTTP/1.1\r\nHost: off.test\r\n\r\n")
            .unwrap_err();
        let mut c = e.connect_tcp(ADDR, false, 80).unwrap();
        c.send(b"GET / HTTP/1.1\r\nHost: a.test\r\n\r\n").unwrap();
        // No name: refused.
        let mut c = e.connect_tcp(ADDR, false, 22).unwrap();
        c.send(b"SSH-2.0-x\r\n").unwrap_err();
        assert_eq!(
            *got.lock().unwrap(),
            b"GET / HTTP/1.1\r\nHost: a.test\r\n\r\n"
        );
    }

    #[test]
    fn by_address_lets_nameless_connections_through() {
        let (e, got) = setup(true);
        e.resolve("a.test", A);
        let mut c = e.connect_tcp(ADDR, false, 22).unwrap();
        c.send(b"SSH-2.0-x\r\n").unwrap();
        assert_eq!(*got.lock().unwrap(), b"SSH-2.0-x\r\n");
        // A name off the list is still refused.
        let mut c = e.connect_tcp(ADDR, false, 443).unwrap();
        c.send(&client_hello_for("off.test")).unwrap_err();
        // Shutting down with too little to tell: by address, let through.
        let mut c = e.connect_tcp(ADDR, false, 80).unwrap();
        c.send(b"GE").unwrap();
        c.shutdown_write();
        assert!(got.lock().unwrap().ends_with(b"GE"));
    }

    /// A resolver over UDP: answers every query with 198.51.100.1.
    #[derive(Debug, Default)]
    struct Upstream(VecDeque<Datagram>);
    impl HostDgram for Upstream {
        fn send_to(&mut self, b: &[u8], ip: [u8; 16], v6: bool, port: u16) -> io::Result<usize> {
            let q = dns::parse_query(b).unwrap();
            let r = dns::build(&q, 0, &[IpAddr::from([198, 51, 100, 1])], 512);
            self.0.push_back((ip, v6, port, r));
            Ok(b.len())
        }
        fn recv_from(&mut self) -> io::Result<Option<Datagram>> {
            Ok(self.0.pop_front())
        }
    }
    #[derive(Debug)]
    struct Real;
    impl Egress for Real {
        fn connect_tcp(&self, _: [u8; 16], _: bool, _: u16) -> io::Result<Box<dyn HostConn>> {
            Ok(Box::new(Rec(Arc::default())))
        }
        fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
            Ok(Box::new(Upstream::default()))
        }
    }

    #[test]
    fn udp_carries_dns_for_allowed_names_only_and_learns_the_answers() {
        let e = NameAllowlist::new()
            .allow("*.up.test")
            .unwrap()
            .wrap(Box::new(Real));
        assert_eq!(e.resolve("x.up.test", AAAA), Resolution::Pass);
        assert!(e.udp_allowed(ADDR, false, 53));
        assert!(!e.udp_allowed(ADDR, false, 443));
        let mut d = e.open_udp().unwrap();
        let to = [1u8; 16];
        let bad = d.send_to(&query(1, "evil.test", A, false), to, false, 53);
        assert_eq!(bad.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert!(d.send_to(b"hi", to, false, 443).is_err());
        let mut there = [0u8; 16];
        there[..4].copy_from_slice(&[198, 51, 100, 1]);
        assert!(e.connect_tcp(there, false, 443).is_err());
        d.send_to(&query(2, "x.up.test", A, false), to, false, 53)
            .unwrap();
        let (_, _, _, m) = d.recv_from().unwrap().unwrap();
        assert_eq!(rcode_and_addrs(&m).1, vec![IpAddr::from([198, 51, 100, 1])]);
        assert!(e.connect_tcp(there, false, 443).is_ok(), "learnt");
    }

    #[test]
    fn tcp_dns_carries_allowed_names_only() {
        let e = NameAllowlist::new()
            .allow("ok.test")
            .unwrap()
            .wrap(Box::new(Real));
        let mut c = e.connect_tcp([1; 16], false, 53).unwrap();
        c.send(&dns::framed(&query(1, "ok.test", A, false)))
            .unwrap();
        let r = c.send(&dns::framed(&query(2, "no.test", A, false)));
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
    }
}
