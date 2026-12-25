//! An exact host-name allowlist over any backend: [`NameAllowlist`].

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt;
use std::io;
use std::net::IpAddr;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::http1::{self, Http1};
use super::sniff::{self, Sniff};
use super::{ConnOption, Datagram, Egress, HostConn, HostDgram, Link, Resolution, dns};
#[cfg(any(feature = "tunnel", unix, nixvm_linux))]
use crate::snapshot::image::{DnsStreamImage, NamedStreamImage, TunnelTcpImage, TunnelUdpImage};
#[cfg(any(feature = "tunnel", unix, nixvm_linux))]
use crate::snapshot::rec::Bytes;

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
///   backend's UDP or TCP); every other name is `NXDOMAIN`. A query that
///   leaves goes only to a resolver nixvm named to the guest (`1.1.1.1`
///   and `8.8.8.8`, or those the operator set with `network dns`, see
///   [`Egress::set_dns_servers`]): one to any other server fails (`EPERM`
///   over UDP, `ECONNREFUSED` over TCP), so a guest that names its own
///   server in `/etc/resolv.conf` can't have it answer for an allowed name. The addresses
///   each allowed name resolved to are remembered: its `A`/`AAAA` records,
///   and the `ipv4hint`/`ipv6hint` of its `HTTPS`/`SVCB` records in
///   ServiceMode whose target is the name itself (`.`) or another allowed
///   name (an AliasMode record carries none: its target is looked up, and
///   allowed or not, on its own). Each is remembered for its DNS TTL, but
///   at least 10 minutes from when it was last resolved or connected to and
///   at most a day; at most 65,536 (address, name) pairs, the least
///   recently used forgotten first. Expiration affects new connections only.
///   Replacing the policy at runtime resets existing external connections.
/// * **TCP** reaches only those addresses, and on each connection the first
///   bytes the guest sends must name an allowed host that resolved to that
///   address: a TLS ClientHello's server name (SNI), or an HTTP/1.x
///   request's `Host`. Up to 16 KiB is held back to read it, then a TLS
///   connection passes through untouched. A plain HTTP/1.x one is followed
///   request by request (keep-alive, pipelining; bodies by `Content-Length`
///   or chunks), and each later request's host is checked the same way
///   before any of it goes, until one asks to switch protocols (`Upgrade`):
///   then it too passes through. A connection naming another host,
///   or none (another protocol, no SNI, an encrypted ClientHello), is reset
///   — unless [`allow_by_address`](Self::allow_by_address) lets one naming
///   none through. A connection to an address none of them resolved to is
///   refused (`ECONNREFUSED`).
/// * **UDP** carries only DNS queries for allowed names; any other datagram
///   fails with `EPERM`. No ICMP. A query that goes out (over UDP or TCP) is
///   rebuilt from its header and question (and a bare EDNS `OPT`), never
///   the guest's own bytes; only answers to the queries asked come back, a
///   UDP one only from the server and port it was sent to, and anything
///   else arriving is dropped.
///
/// What it can't see: what an allowed TLS connection carries (an HTTP
/// request inside it may ask the same server for another host — "domain
/// fronting" — which only the server can refuse), and what follows an
/// HTTP/1.x `Upgrade` request (if the server declines to switch, later
/// requests on that connection aren't checked either).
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
        if let Some(rest) = p.strip_prefix("*.") {
            let name = sniff::host_name(rest.as_bytes()).ok_or_else(bad)?;
            self.suffixes.insert(format!(".{name}"));
        } else {
            let name = sniff::host_name(p.as_bytes()).ok_or_else(bad)?;
            self.exact.insert(name);
        }
        Ok(self)
    }

    /// Let through a connection to an allowed name's address whose first
    /// bytes name no host at all (another protocol than TLS or HTTP/1.x, a
    /// ClientHello without a server name). One naming a host off the list is
    /// still reset, and so is a ClientHello or HTTP request that is malformed
    /// or ambiguous (two names, say), whatever it names. Off by default.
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

    /// The patterns on the list, as [`Self::allow`] takes them (names, then
    /// `*.` ones), in order.
    #[must_use]
    pub fn patterns(&self) -> Vec<String> {
        self.exact
            .iter()
            .cloned()
            .chain(self.suffixes.iter().map(|s| format!("*{s}")))
            .collect()
    }

    /// Whether [`Self::allow_by_address`] is on.
    #[must_use]
    pub fn allows_by_address(&self) -> bool {
        self.by_address
    }

    /// This list over `inner`, the backend that carries what it lets through.
    #[must_use]
    pub fn wrap(&self, inner: Box<dyn Egress>) -> Allowlisted {
        let dns = super::default_dns_servers()
            .into_iter()
            .map(canonical)
            .collect();
        Allowlisted {
            list: Arc::new(self.clone()),
            inner,
            seen: Arc::new(Mutex::new(Seen::default())),
            dns: Arc::new(Mutex::new(dns)),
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
    /// The resolvers the guest's DNS may go to ([`Egress::set_dns_servers`];
    /// nixvm's defaults until told), IPv4-mapped ones as IPv4.
    dns: Resolvers,
}

/// The resolvers an [`Allowlisted`] backend's DNS may go to, shared with its
/// UDP sockets.
type Resolvers = Arc<Mutex<Vec<IpAddr>>>;

/// Whether `(ip, v6)` is one of `dns`.
fn a_resolver(dns: &Resolvers, ip: [u8; 16], v6: bool) -> bool {
    dns.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .contains(&ip_of(ip, v6))
}

/// The refusal of DNS to a server nixvm didn't name.
fn not_a_resolver() -> io::Error {
    io::Error::new(
        io::ErrorKind::ConnectionRefused,
        "DNS goes only to the resolvers nixvm configured",
    )
}

/// How many (address, name) pairs are remembered at most; past it, the
/// expired go first, then the least recently used.
const MAX_SEEN: usize = 65_536;
/// How long an address stays remembered at least: past its DNS TTL if
/// that's shorter, and after each connection that names it. Only new
/// connections look it up; one already let through is never affected.
const TTL_FLOOR: Duration = Duration::from_mins(10);
/// How long at most, whatever the TTL.
const TTL_CEILING: Duration = Duration::from_hours(24);

/// When a remembered (address, name) pair expires, and when it was last
/// learnt or used.
#[derive(Debug, Clone, Copy)]
struct Stamp {
    expires: Duration,
    used: Duration,
}

/// The addresses allowed names resolved to, until their DNS TTL (within
/// [`TTL_FLOOR`] and [`TTL_CEILING`]) runs out; at most [`MAX_SEEN`] pairs.
/// Times are [`crate::clock::now_monotonic`]'s.
#[derive(Debug, Default)]
struct Seen {
    names: HashMap<IpAddr, HashMap<String, Stamp>>,
    count: usize,
}

/// The time now, for [`Seen`].
fn clock_now() -> Duration {
    crate::clock::now_monotonic()
}

impl Seen {
    /// `name` resolved to `addrs`, for `ttl` seconds, at `now`.
    fn learn(&mut self, name: &str, addrs: &[IpAddr], ttl: u32, now: Duration) {
        let keep = Duration::from_secs(u64::from(ttl)).clamp(TTL_FLOOR, TTL_CEILING);
        for a in addrs {
            let names = self.names.entry(canonical(*a)).or_default();
            let stamp = names.entry(name.to_string()).or_insert_with(|| {
                self.count += 1;
                Stamp {
                    expires: now,
                    used: now,
                }
            });
            stamp.expires = stamp.expires.max(now + keep);
            stamp.used = now;
        }
        if self.count > MAX_SEEN {
            self.evict(now);
        }
    }

    /// Drop the expired pairs; if still too many, the least recently used
    /// down to 7/8 of [`MAX_SEEN`] (so this runs rarely).
    fn evict(&mut self, now: Duration) {
        self.names.retain(|_, names| {
            names.retain(|_, s| s.expires > now);
            !names.is_empty()
        });
        self.count = self.names.values().map(HashMap::len).sum();
        let keep = MAX_SEEN - MAX_SEEN / 8;
        if self.count <= keep {
            return;
        }
        let mut used: Vec<Duration> = self
            .names
            .values()
            .flat_map(|n| n.values().map(|s| s.used))
            .collect();
        let drop = self.count - keep;
        used.select_nth_unstable(drop - 1);
        let cut = used[drop - 1];
        // Everything used before `cut`, and as many used at `cut` as needed.
        let mut ties = drop - used.iter().filter(|u| **u < cut).count();
        self.names.retain(|_, names| {
            names.retain(|_, s| {
                if s.used < cut {
                    return false;
                }
                if s.used == cut && ties > 0 {
                    ties -= 1;
                    return false;
                }
                true
            });
            !names.is_empty()
        });
        self.count -= drop;
    }

    /// Whether some allowed name resolved to `a` and hasn't expired.
    fn knows(&self, a: IpAddr, now: Duration) -> bool {
        self.names
            .get(&a)
            .is_some_and(|n| n.values().any(|s| s.expires > now))
    }

    /// Whether `name` resolved to `a` and hasn't expired; if so, a use: it
    /// stays at least [`TTL_FLOOR`] from now.
    fn resolved_to(&mut self, name: &str, a: IpAddr, now: Duration) -> bool {
        let Some(s) = self.names.get_mut(&a).and_then(|n| n.get_mut(name)) else {
            return false;
        };
        if s.expires <= now {
            return false;
        }
        s.expires = s.expires.max(now + TTL_FLOOR);
        s.used = now;
        true
    }

    /// Learn what answer `a` to a query for an allowed name gives: its
    /// addresses, and the address hints of its `SVCB`/`HTTPS` records (in
    /// ServiceMode, for the name itself or for another allowed one; an
    /// AliasMode record has none, its target is looked up by itself).
    fn learn_answer(&mut self, list: &NameAllowlist, a: &dns::Answer, now: Duration) {
        self.learn(&a.name, &a.addrs, a.ttl, now);
        for s in &a.services {
            if !s.alias && (s.target.is_empty() || s.target == a.name || list.allows(&s.target)) {
                self.learn(&a.name, &s.hints, s.ttl, now);
            }
        }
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

#[cfg(any(feature = "tunnel", unix, nixvm_linux))]
impl Allowlisted {
    fn wrap_tcp(
        &self,
        ip: [u8; 16],
        v6: bool,
        port: u16,
        saved: &TunnelTcpImage,
        inner: Box<dyn HostConn>,
    ) -> io::Result<Box<dyn HostConn>> {
        if port == 53 {
            let f = saved.filter.as_ref().ok_or(io::ErrorKind::InvalidData)?;
            if f.pending.len() > MAX_PENDING
                || f.pending.iter().any(|(_, n)| !self.list.allows(n))
                || f.from_up.0.len() >= MAX_FRAME
            {
                return Err(io::ErrorKind::InvalidData.into());
            }
            let mut dns = DnsFilter::new(self, inner);
            dns.pending = f
                .pending
                .iter()
                .map(|(id, name)| Pending {
                    id: *id,
                    name: name.clone(),
                    server: None,
                })
                .collect();
            dns.from_guest.clone_from(&f.from_guest.0);
            dns.to_up.clone_from(&f.to_up.0);
            dns.from_up.clone_from(&f.from_up.0);
            dns.to_guest = f.to_guest.0.iter().copied().collect();
            dns.up_eof = f.up_eof;
            // Before `raw` marked it, `from_up` was what the guest had.
            if !f.raw {
                dns.given = dns.from_up.len();
            }
            return Ok(Box::new(dns));
        }
        let f = saved.named.as_ref().ok_or(io::ErrorKind::InvalidData)?;
        let state = match f.phase.as_str() {
            "sniffing" if f.held.0.len() <= sniff::LIMIT => State::Sniffing(f.held.0.clone()),
            "open" => State::Open,
            phase => State::Http(Http1::restore(phase, f.remaining, &f.held.0)?),
        };
        Ok(Box::new(NamedConn {
            inner: Some(inner),
            addr: ip_of(ip, v6),
            list: self.list.clone(),
            seen: self.seen.clone(),
            state,
            out: f.queued.0.clone(),
        }))
    }
}

impl Egress for Allowlisted {
    #[cfg(feature = "tunnel")]
    fn tunnel(&self) -> Option<crate::tunnel::Tunnel> {
        self.inner.tunnel()
    }

    #[cfg(feature = "tunnel")]
    fn restore_tcp(
        &self,
        ip: [u8; 16],
        v6: bool,
        port: u16,
        saved: &TunnelTcpImage,
    ) -> io::Result<Box<dyn HostConn>> {
        let inner = self.inner.restore_tcp(ip, v6, port, saved)?;
        self.wrap_tcp(ip, v6, port, saved, inner)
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
        let inner = self.inner.adopt_tcp(ip, v6, port, saved, stream)?;
        self.wrap_tcp(ip, v6, port, saved, inner)
    }
    #[cfg(any(unix, nixvm_linux))]
    fn adopt_udp(
        &self,
        v4: std::net::UdpSocket,
        v6: Option<std::net::UdpSocket>,
    ) -> io::Result<Box<dyn HostDgram>> {
        Ok(Box::new(DnsOnlyDgram {
            inner: self.inner.adopt_udp(v4, v6)?,
            list: self.list.clone(),
            seen: self.seen.clone(),
            dns: self.dns.clone(),
            pending: VecDeque::new(),
        }))
    }

    fn connect_tcp(&self, ip: [u8; 16], v6: bool, port: u16) -> io::Result<Box<dyn HostConn>> {
        if port == 53 {
            // DNS over TCP to the guest's resolver, one nixvm named:
            // queries for allowed names only.
            if !a_resolver(&self.dns, ip, v6) {
                return Err(not_a_resolver());
            }
            let inner = self.inner.connect_tcp(ip, v6, port)?;
            return Ok(Box::new(DnsFilter::new(self, inner)));
        }
        let addr = ip_of(ip, v6);
        if !locked(&self.seen).knows(addr, clock_now()) {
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
            out: Vec::new(),
        }))
    }

    fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
        Ok(Box::new(DnsOnlyDgram {
            inner: self.inner.open_udp()?,
            list: self.list.clone(),
            seen: self.seen.clone(),
            dns: self.dns.clone(),
            pending: VecDeque::new(),
        }))
    }

    fn link(&self) -> Option<Link> {
        self.inner.link()
    }

    fn set_dns_servers(&self, servers: &[IpAddr]) {
        let mut dns: Vec<IpAddr> = servers.iter().copied().map(canonical).collect();
        dns.dedup();
        *self.dns.lock().unwrap_or_else(PoisonError::into_inner) = dns;
        self.inner.set_dns_servers(servers);
    }

    fn resolve(&self, name: &str, qtype: u16) -> Resolution {
        if !self.list.allows(name) {
            return Resolution::NxDomain;
        }
        let r = self.inner.resolve(name, qtype);
        match &r {
            Resolution::Addresses(a) => locked(&self.seen).learn(name, a, dns::TTL, clock_now()),
            Resolution::Response(m) => {
                if let Some(a) = dns::parse_answer(m)
                    && a.name == name
                {
                    locked(&self.seen).learn_answer(&self.list, &a, clock_now());
                }
            }
            _ => {}
        }
        r
    }

    fn udp_allowed(&self, ip: [u8; 16], v6: bool, port: u16) -> bool {
        port == 53 && a_resolver(&self.dns, ip, v6) && self.inner.udp_allowed(ip, v6, port)
    }

    fn save_state(&self) -> super::EgressState {
        let mut s = self.inner.save_state();
        s.allowlist = Some((*self.list).clone());
        let now = clock_now();
        let seen = locked(&self.seen);
        for (addr, names) in &seen.names {
            for (name, stamp) in names {
                if stamp.expires > now {
                    let mut r = super::Remembered::new(
                        name.clone(),
                        *addr,
                        stamp.expires.saturating_sub(now),
                    );
                    r.used_ago = now.saturating_sub(stamp.used);
                    s.remembered.push(r);
                }
            }
        }
        // Stable, for snapshots that compare equal.
        s.remembered
            .sort_by(|a, b| (&a.name, a.addr).cmp(&(&b.name, b.addr)));
        s
    }

    /// Remember again what `state` says allowed names resolved to (those
    /// this list allows; a name taken off it stays forgotten), each for as
    /// long as it had left, and then hand `state` to the backend.
    fn load_state(&self, state: &super::EgressState) {
        let now = clock_now();
        let mut seen = locked(&self.seen);
        for r in &state.remembered {
            if !self.list.allows(&r.name) || r.expires_in.is_zero() {
                continue;
            }
            let names = seen.names.entry(canonical(r.addr)).or_default();
            let fresh = !names.contains_key(&r.name);
            let stamp = names.entry(r.name.clone()).or_insert(Stamp {
                expires: now,
                used: now,
            });
            stamp.expires = stamp.expires.max(now + r.expires_in.min(TTL_CEILING));
            stamp.used = now.saturating_sub(r.used_ago);
            if fresh {
                seen.count += 1;
            }
        }
        if seen.count > MAX_SEEN {
            seen.evict(now);
        }
        drop(seen);
        self.inner.load_state(state);
    }
}

/// Queries in flight a resolver's answers are matched against, at most.
const MAX_PENDING: usize = 64;

/// A query sent on the guest's behalf, awaiting its answer.
#[derive(Debug, Clone)]
struct Pending {
    id: u16,
    name: String,
    /// The server it went to, which alone may answer it: `None` over TCP
    /// (the connection is to one server), and for a query restored from a
    /// snapshot, which doesn't say.
    server: Option<(IpAddr, u16)>,
}

/// Remember that query `id` asked `server` for `name`.
fn expect(pending: &mut VecDeque<Pending>, id: u16, name: String, server: Option<(IpAddr, u16)>) {
    if pending.len() == MAX_PENDING {
        pending.pop_front();
    }
    pending.push_back(Pending { id, name, server });
}

/// Whether `msg`, from `from`, answers one of `pending`; if so it is no
/// longer pending, and the addresses it gives are learnt.
fn learn_from(
    pending: &mut VecDeque<Pending>,
    seen: &Mutex<Seen>,
    list: &NameAllowlist,
    msg: &[u8],
    from: Option<(IpAddr, u16)>,
) -> bool {
    let Some(a) = dns::parse_answer(msg) else {
        return false;
    };
    let Some(i) = pending
        .iter()
        .position(|p| p.id == a.id && p.name == a.name && (p.server.is_none() || p.server == from))
    else {
        return false;
    };
    pending.remove(i);
    locked(seen).learn_answer(list, &a, clock_now());
    true
}

/// How many datagrams one [`DnsOnlyDgram::recv_from`] discards at most
/// looking for an answer, before it says there is none for now.
const MAX_DISCARDS: usize = 256;

/// UDP that carries only DNS queries for allowed names to port 53 of the
/// resolvers nixvm configured, each rebuilt from its question ([`dns::wire`]), and lets in only their
/// answers, from the server each was sent to: every other datagram that
/// arrives is dropped. It learns the addresses those answers give.
#[derive(Debug)]
struct DnsOnlyDgram {
    inner: Box<dyn HostDgram>,
    list: Arc<NameAllowlist>,
    seen: Arc<Mutex<Seen>>,
    dns: Resolvers,
    pending: VecDeque<Pending>,
}

impl HostDgram for DnsOnlyDgram {
    #[cfg(any(unix, nixvm_linux))]
    fn handoff_udp(&self) -> io::Result<(&std::net::UdpSocket, Option<&std::net::UdpSocket>)> {
        self.inner.handoff_udp()
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    fn snapshot_udp(&self) -> Option<TunnelUdpImage> {
        let mut image = self.inner.snapshot_udp()?;
        image.pending = self
            .pending
            .iter()
            .map(|p| (p.id, p.name.clone()))
            .collect();
        Some(image)
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    fn restore_udp(&mut self, saved: &TunnelUdpImage) -> io::Result<()> {
        if saved.pending.len() > MAX_PENDING
            || saved.pending.iter().any(|(_, n)| !self.list.allows(n))
        {
            return Err(io::ErrorKind::InvalidData.into());
        }
        // The image doesn't say which server each went to: any may answer.
        self.pending = saved
            .pending
            .iter()
            .map(|(id, name)| Pending {
                id: *id,
                name: name.clone(),
                server: None,
            })
            .collect();
        self.inner.restore_udp(saved)
    }

    fn send_to(&mut self, buf: &[u8], ip: [u8; 16], v6: bool, port: u16) -> io::Result<usize> {
        let q = (port == 53).then(|| dns::parse_query(buf)).flatten();
        let Some(q) = q.filter(|q| self.list.allows(&q.name)) else {
            return Err(denied("only DNS for allowed names leaves over UDP"));
        };
        if !a_resolver(&self.dns, ip, v6) {
            return Err(denied("DNS goes only to the resolvers nixvm configured"));
        }
        let msg = dns::wire(&q);
        expect(&mut self.pending, q.id, q.name, Some((ip_of(ip, v6), port)));
        self.inner.send_to(&msg, ip, v6, port)?;
        Ok(buf.len())
    }

    fn recv_from(&mut self) -> io::Result<Option<Datagram>> {
        for _ in 0..MAX_DISCARDS {
            let Some(d) = self.inner.recv_from()? else {
                return Ok(None);
            };
            let from = Some((ip_of(d.0, d.1), d.2));
            if learn_from(&mut self.pending, &self.seen, &self.list, &d.3, from) {
                return Ok(Some(d));
            }
        }
        Ok(None)
    }
}

/// The most of the resolver's stream held while reading an answer: one
/// whole message and its length.
const MAX_FRAME: usize = 2 + 65_535;

/// DNS over TCP that carries only queries for allowed names, each rebuilt
/// from its question ([`dns::wire`]), and passes back only their answers,
/// whole (anything else the resolver sends is dropped); it learns the
/// addresses those give.
#[derive(Debug)]
struct DnsFilter {
    inner: Box<dyn HostConn>,
    list: Arc<NameAllowlist>,
    seen: Arc<Mutex<Seen>>,
    pending: VecDeque<Pending>,
    /// The guest's part of a query not complete yet.
    from_guest: Vec<u8>,
    /// Checked queries not yet sent.
    to_up: Vec<u8>,
    /// The resolver's part of a message not complete yet.
    from_up: Vec<u8>,
    /// Checked answers the guest hasn't read yet.
    to_guest: VecDeque<u8>,
    /// How much of the message in `from_up` the guest already has: restored
    /// from a snapshot made before answers were held back (then `from_up`
    /// was a copy of what had gone to the guest).
    given: usize,
    /// The resolver closed its side.
    up_eof: bool,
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
            to_guest: VecDeque::new(),
            given: 0,
            up_eof: false,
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

    /// Move the whole answers in `from_up` to the guest's side, dropping
    /// what answers no pending query.
    fn take_answers(&mut self) -> io::Result<()> {
        while let Some(m) = dns::take_frame(&mut self.from_up) {
            let ok = learn_from(&mut self.pending, &self.seen, &self.list, &m, None);
            let given = std::mem::take(&mut self.given);
            if given > 0 && !ok {
                // Part of it already went: the stream can't be mended.
                return Err(denied("the resolver's answer answers nothing asked"));
            }
            if ok {
                self.to_guest.extend(&dns::framed(&m)[given..]);
            }
        }
        Ok(())
    }
}

impl HostConn for DnsFilter {
    #[cfg(any(unix, nixvm_linux))]
    fn handoff_tcp(&self) -> io::Result<&std::net::TcpStream> {
        self.inner.handoff_tcp()
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    fn snapshot_tcp(&self) -> io::Result<Option<TunnelTcpImage>> {
        if self.given > 0 {
            // Still mid-way through an answer restored the old way.
            return Ok(None);
        }
        let Some(mut image) = self.inner.snapshot_tcp()? else {
            return Ok(None);
        };
        image.filter = Some(DnsStreamImage {
            from_guest: Bytes(self.from_guest.clone()),
            to_up: Bytes(self.to_up.clone()),
            from_up: Bytes(self.from_up.clone()),
            to_guest: Bytes(self.to_guest.iter().copied().collect()),
            // Marks `from_up` as not given to the guest yet.
            raw: true,
            up_eof: self.up_eof,
            pending: self
                .pending
                .iter()
                .map(|p| (p.id, p.name.clone()))
                .collect(),
            ..Default::default()
        });
        Ok(Some(image))
    }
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
            self.to_up.extend_from_slice(&dns::framed(&dns::wire(&q)));
            expect(&mut self.pending, q.id, q.name, None);
        }
        self.flush()?;
        Ok(buf.len())
    }

    fn recv(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.flush()?;
        self.take_answers()?;
        let mut chunk = [0u8; 16 * 1024];
        while self.to_guest.is_empty() && !self.up_eof {
            let room = (MAX_FRAME - self.from_up.len()).min(chunk.len());
            match self.inner.recv(&mut chunk[..room])? {
                0 => self.up_eof = true,
                n => {
                    self.from_up.extend_from_slice(&chunk[..n]);
                    self.take_answers()?;
                }
            }
        }
        if self.to_guest.is_empty() {
            return Ok(0); // the resolver's end, a partial answer dropped
        }
        let n = buf.len().min(self.to_guest.len());
        for (dst, src) in buf.iter_mut().zip(self.to_guest.drain(..n)) {
            *dst = src;
        }
        Ok(n)
    }

    fn shutdown_write(&mut self) {
        let _ = self.flush();
        self.inner.shutdown_write();
    }
    fn poll_readable(&mut self) -> bool {
        !self.to_guest.is_empty() || self.up_eof || self.inner.poll_readable()
    }
    fn readable_len(&mut self) -> usize {
        self.to_guest.len()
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
    /// Plain HTTP/1.x: every request's host is checked as it comes.
    Http(Http1),
    /// Allowed (TLS, or nameless by address): a plain pass-through once
    /// what's checked is out.
    Open,
}

/// A TCP connection to an allowed name's address, let through once its
/// first bytes name an allowed host that resolved to that address (and, for
/// plain HTTP, every later request's too).
#[derive(Debug)]
struct NamedConn {
    /// `None` once refused.
    inner: Option<Box<dyn HostConn>>,
    addr: IpAddr,
    list: Arc<NameAllowlist>,
    seen: Arc<Mutex<Seen>>,
    state: State,
    /// Checked bytes not sent yet.
    out: Vec<u8>,
}

/// Whether a connection (or request) to `addr` naming `s` may go on.
fn allowed(list: &NameAllowlist, seen: &Mutex<Seen>, addr: IpAddr, s: &Sniff) -> bool {
    match s {
        Sniff::Name(n) => list.allows(n) && locked(seen).resolved_to(n, addr, clock_now()),
        Sniff::NoName | Sniff::NeedMore => list.by_address,
        Sniff::Refuse => false,
    }
}

impl NamedConn {
    fn refuse(&mut self) -> io::Error {
        self.inner = None;
        denied("the connection doesn't name an allowed host")
    }

    /// Send what was checked; whether all of it is out.
    fn flush(&mut self) -> io::Result<bool> {
        let conn = self.inner.as_mut().ok_or_else(|| denied("refused"))?;
        while !self.out.is_empty() {
            match conn.send(&self.out) {
                Ok(0) => return Ok(false),
                Ok(n) => {
                    self.out.drain(..n);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(false),
                Err(e) => return Err(e),
            }
        }
        Ok(true)
    }

    /// Decide on the connection's start, `held`, which says `s`: let it
    /// through (following it request by request if it's plain HTTP) or
    /// refuse it.
    fn decide(&mut self, s: &Sniff, held: &[u8]) -> io::Result<()> {
        if !allowed(&self.list, &self.seen, self.addr, s) {
            return Err(self.refuse());
        }
        if matches!(s, Sniff::Name(_)) && held.first().is_some_and(u8::is_ascii_uppercase) {
            let mut p = Http1::new();
            if self.feed(&mut p, held).is_err() {
                return Err(self.refuse());
            }
            self.state = State::Http(p);
        } else {
            self.out.extend_from_slice(held);
            self.state = State::Open;
        }
        self.flush().map(|_| ())
    }

    /// Run `data` through the HTTP parser `p`, checking each request.
    fn feed(&mut self, p: &mut Http1, data: &[u8]) -> Result<(), http1::Refused> {
        let (list, seen, addr) = (&self.list, &self.seen, self.addr);
        p.feed(data, &mut self.out, |s| allowed(list, seen, addr, s))
    }
}

impl HostConn for NamedConn {
    #[cfg(any(unix, nixvm_linux))]
    fn handoff_tcp(&self) -> io::Result<&std::net::TcpStream> {
        self.inner
            .as_ref()
            .ok_or(io::ErrorKind::Unsupported)?
            .handoff_tcp()
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    fn snapshot_tcp(&self) -> io::Result<Option<TunnelTcpImage>> {
        let Some(inner) = &self.inner else {
            return Ok(None);
        };
        let Some(mut image) = inner.snapshot_tcp()? else {
            return Ok(None);
        };
        let (phase, remaining, held) = match &self.state {
            State::Sniffing(bytes) => ("sniffing", 0, bytes.clone()),
            State::Open => ("open", 0, Vec::new()),
            State::Http(h) => h.snapshot(),
        };
        image.named = Some(NamedStreamImage {
            phase: phase.into(),
            remaining,
            held: Bytes(held),
            queued: Bytes(self.out.clone()),
        });
        Ok(Some(image))
    }
    fn send(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.inner.is_none() {
            return Err(denied("refused"));
        }
        if !self.flush()? {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        match &mut self.state {
            State::Open => self.inner.as_mut().map_or(Ok(0), |c| c.send(buf)),
            State::Http(p) if p.through() => {
                self.state = State::Open;
                self.inner.as_mut().map_or(Ok(0), |c| c.send(buf))
            }
            State::Http(p) => {
                let mut p = std::mem::replace(p, Http1::new());
                let r = self.feed(&mut p, buf);
                self.state = State::Http(p);
                if r.is_err() {
                    return Err(self.refuse());
                }
                self.flush()?;
                Ok(buf.len())
            }
            State::Sniffing(held) => {
                let take = buf.len().min(sniff::LIMIT - held.len());
                held.extend_from_slice(&buf[..take]);
                let s = sniff::sniff(held);
                if s == Sniff::NeedMore && held.len() < sniff::LIMIT {
                    return Ok(take);
                }
                let held = std::mem::take(held);
                self.decide(&s, &held)?;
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
        // (A request head not whole yet never goes.)
        if let State::Sniffing(held) = &mut self.state {
            let held = std::mem::take(held);
            let s = sniff::sniff(&held);
            if self.decide(&s, &held).is_err() {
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
        let held = self.out.len()
            + match &self.state {
                State::Sniffing(h) => h.len(),
                State::Http(p) => p.held(),
                State::Open => 0,
            };
        Some(self.inner.as_mut()?.unsent()? + held)
    }
}

#[cfg(test)]
mod tests {
    use super::super::dns::tests::{query, rcode_and_addrs};
    use super::super::qtype::{A, AAAA, HTTPS};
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
    fn every_request_on_a_kept_alive_http_connection_is_checked() {
        let (e, got) = setup(false);
        e.resolve("a.test", A);
        e.resolve("b.test", A);
        let one = b"GET /1 HTTP/1.1\r\nHost: a.test\r\n\r\n";
        let two = b"POST /2 HTTP/1.1\r\nHost: b.test\r\nContent-Length: 3\r\n\r\nxyz";
        // Pipelined in one write, the second's head split over two.
        let mut c = e.connect_tcp(ADDR, false, 80).unwrap();
        let mut both = one.to_vec();
        both.extend_from_slice(&two[..20]);
        c.send(&both).unwrap();
        assert_eq!(*got.lock().unwrap(), one, "the second head is held");
        c.send(&two[20..]).unwrap();
        assert!(got.lock().unwrap().ends_with(two));
        got.lock().unwrap().clear();
        // A later request for a host off the list: reset, none of it sent.
        c.send(b"GET / HTTP/1.1\r\nHost: off.test\r\n\r\n")
            .unwrap_err();
        assert!(got.lock().unwrap().is_empty());
        assert!(c.send(one).is_err(), "and it stays reset");
        // TLS is still only its SNI: what follows isn't read.
        let mut c = e.connect_tcp(ADDR, false, 443).unwrap();
        c.send(&client_hello_for("a.test")).unwrap();
        c.send(b"GET / HTTP/1.1\r\nHost: off.test\r\n\r\n").unwrap();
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
        // A request or ClientHello read two ways is no nameless one: reset.
        let mut odd_hello = client_hello_for("a.test");
        odd_hello.push(0);
        let n = u16::from_be_bytes([odd_hello[3], odd_hello[4]]) + 1;
        odd_hello[3..5].copy_from_slice(&n.to_be_bytes());
        got.lock().unwrap().clear();
        for bad in [
            &b"GET / HTTP/1.1\r\nHost: a.test\r\nHost: evil.test\r\n\r\n"[..],
            b"GET http://evil.test/ HTTP/1.1\r\nHost: a.test\r\n\r\n",
            b"GET / HTTP/1.1\nHost: evil.test\r\n\r\n",
            &odd_hello,
        ] {
            let mut c = e.connect_tcp(ADDR, false, 80).unwrap();
            let r = c.send(bad);
            assert_eq!(r.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        }
        assert!(got.lock().unwrap().is_empty(), "none of it went");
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
        assert!(
            e.udp_allowed([1; 16], false, 53),
            "1.1.1.1, a default resolver"
        );
        assert!(
            !e.udp_allowed(ADDR, false, 53),
            "not a resolver nixvm named"
        );
        assert!(!e.udp_allowed([1; 16], false, 443));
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

    /// Both ends of a scripted UDP resolver: what was sent, and datagrams
    /// waiting to arrive.
    #[derive(Debug, Default)]
    struct Wire {
        sent: Vec<Datagram>,
        inbound: VecDeque<Datagram>,
    }
    #[derive(Debug)]
    struct Scripted(Arc<Mutex<Wire>>);
    impl HostDgram for Scripted {
        fn send_to(&mut self, b: &[u8], ip: [u8; 16], v6: bool, port: u16) -> io::Result<usize> {
            self.0.lock().unwrap().sent.push((ip, v6, port, b.to_vec()));
            Ok(b.len())
        }
        fn recv_from(&mut self) -> io::Result<Option<Datagram>> {
            Ok(self.0.lock().unwrap().inbound.pop_front())
        }
    }
    /// A backend whose UDP is [`Scripted`] and whose TCP is [`Script`].
    #[derive(Debug, Default)]
    struct Scripts(Arc<Mutex<Wire>>, Arc<Mutex<Wire>>);
    #[derive(Debug)]
    struct Script(Arc<Mutex<Wire>>);
    impl HostConn for Script {
        fn recv(&mut self, b: &mut [u8]) -> io::Result<usize> {
            let mut w = self.0.lock().unwrap();
            let Some(mut d) = w.inbound.pop_front() else {
                return Err(io::ErrorKind::WouldBlock.into());
            };
            let n = b.len().min(d.3.len());
            b[..n].copy_from_slice(&d.3[..n]);
            if n < d.3.len() {
                d.3.drain(..n);
                w.inbound.push_front(d);
            }
            Ok(n)
        }
        fn send(&mut self, b: &[u8]) -> io::Result<usize> {
            self.0
                .lock()
                .unwrap()
                .sent
                .push(([0; 16], false, 53, b.to_vec()));
            Ok(b.len())
        }
        fn shutdown_write(&mut self) {}
        fn poll_readable(&mut self) -> bool {
            false
        }
    }
    impl Egress for Scripts {
        fn connect_tcp(&self, _: [u8; 16], _: bool, _: u16) -> io::Result<Box<dyn HostConn>> {
            Ok(Box::new(Script(self.1.clone())))
        }
        fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
            Ok(Box::new(Scripted(self.0.clone())))
        }
    }

    fn answer_for(id: u16, name: &str, last: u8) -> Vec<u8> {
        let q = dns::parse_query(&query(id, name, A, false)).unwrap();
        dns::build(&q, 0, &[IpAddr::from([198, 51, 100, last])], 512)
    }

    fn v4_53(a: [u8; 4]) -> ([u8; 16], bool, u16) {
        let mut ip = [0u8; 16];
        ip[..4].copy_from_slice(&a);
        (ip, false, 53)
    }

    #[test]
    fn udp_dns_goes_rebuilt_and_only_its_server_answers() {
        let scripts = Scripts::default();
        let (udp, _) = (scripts.0.clone(), scripts.1.clone());
        let e = NameAllowlist::new()
            .allow("ok.test")
            .unwrap()
            .wrap(Box::new(scripts));
        e.set_dns_servers(&[IpAddr::from([9, 9, 9, 9])]);
        let mut d = e.open_udp().unwrap();
        let (server, _, _) = v4_53([9, 9, 9, 9]);
        let (other, _, _) = v4_53([8, 8, 4, 4]);
        // Trailing bytes after the question never leave.
        let mut q = query(7, "ok.test", A, false);
        let asked = q.clone();
        q.extend_from_slice(b"exfiltrated");
        assert_eq!(d.send_to(&q, server, false, 53).unwrap(), q.len());
        assert_eq!(udp.lock().unwrap().sent[0].3, asked);
        let learnt = |last: u8| {
            let mut a = [0u8; 16];
            a[..4].copy_from_slice(&[198, 51, 100, last]);
            e.connect_tcp(a, false, 443).is_ok()
        };
        {
            let mut w = udp.lock().unwrap();
            // The right ID and name, from another server or port: dropped.
            w.inbound
                .push_back((other, false, 53, answer_for(7, "ok.test", 1)));
            w.inbound
                .push_back((server, false, 5353, answer_for(7, "ok.test", 2)));
            // Not an answer, and an answer to nothing asked: dropped.
            w.inbound
                .push_back((server, false, 53, b"tunnelled data".to_vec()));
            w.inbound
                .push_back((server, false, 53, answer_for(8, "ok.test", 3)));
            // The answer.
            w.inbound
                .push_back((server, false, 53, answer_for(7, "ok.test", 4)));
            // Answered already: a second copy is dropped.
            w.inbound
                .push_back((server, false, 53, answer_for(7, "ok.test", 5)));
        }
        let (from, _, port, m) = d.recv_from().unwrap().unwrap();
        assert_eq!((from, port), (server, 53));
        assert_eq!(m, answer_for(7, "ok.test", 4));
        assert!(d.recv_from().unwrap().is_none());
        assert!(learnt(4));
        for last in [1, 2, 3, 5] {
            assert!(!learnt(last), "{last}");
        }
    }

    #[test]
    fn tcp_dns_goes_rebuilt_and_only_answers_come_back() {
        let scripts = Scripts::default();
        let tcp = scripts.1.clone();
        let e = NameAllowlist::new()
            .allow("ok.test")
            .unwrap()
            .wrap(Box::new(scripts));
        e.set_dns_servers(&[IpAddr::from([9, 9, 9, 9])]);
        let mut c = e.connect_tcp([9; 16], false, 53).unwrap();
        let mut q = query(3, "ok.test", A, true);
        let asked = q.clone();
        // An OPT option the guest added: dropped from what goes.
        let n = q.len();
        q[n - 1] = 4;
        q.extend_from_slice(&[0, 9, 0, 0]);
        c.send(&dns::framed(&q)).unwrap();
        let mut want = asked;
        let n = want.len();
        want[n - 8..n - 6].copy_from_slice(&1232u16.to_be_bytes()); // its size, capped
        assert_eq!(tcp.lock().unwrap().sent[0].3, dns::framed(&want));
        {
            let mut w = tcp.lock().unwrap();
            let mut stream = dns::framed(b"not a DNS message at all");
            stream.extend_from_slice(&dns::framed(&answer_for(4, "ok.test", 1)));
            stream.extend_from_slice(&dns::framed(&answer_for(3, "ok.test", 2)));
            stream.extend_from_slice(&dns::framed(&answer_for(3, "ok.test", 3)));
            // In pieces, as a stream may arrive.
            for piece in stream.chunks(7) {
                w.inbound.push_back(([0; 16], false, 53, piece.to_vec()));
            }
        }
        let mut got = Vec::new();
        let mut buf = [0u8; 5];
        loop {
            match c.recv(&mut buf) {
                Ok(n) => got.extend_from_slice(&buf[..n]),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) => panic!("{e}"),
            }
        }
        assert_eq!(got, dns::framed(&answer_for(3, "ok.test", 2)));
        let mut a = [0u8; 16];
        a[..4].copy_from_slice(&[198, 51, 100, 2]);
        assert!(e.connect_tcp(a, false, 443).is_ok());
        a[3] = 1;
        assert!(e.connect_tcp(a, false, 443).is_err());
    }

    #[test]
    fn dns_goes_only_to_the_resolvers_nixvm_named() {
        let e = NameAllowlist::new()
            .allow("ok.test")
            .unwrap()
            .wrap(Box::new(Scripts::default()));
        let q = query(1, "ok.test", A, false);
        let at = |a: [u8; 4]| v4_53(a).0;
        // nixvm's defaults until told otherwise.
        for (a, ok) in [
            ([1, 1, 1, 1], true),
            ([8, 8, 8, 8], true),
            ([6, 6, 6, 6], false),
        ] {
            assert_eq!(e.udp_allowed(at(a), false, 53), ok, "{a:?}");
            let mut d = e.open_udp().unwrap();
            assert_eq!(d.send_to(&q, at(a), false, 53).is_ok(), ok, "{a:?}");
            let c = e.connect_tcp(at(a), false, 53);
            assert_eq!(c.is_ok(), ok, "{a:?}");
            if !ok {
                assert_eq!(c.unwrap_err().kind(), io::ErrorKind::ConnectionRefused);
            }
        }
        // The operator's, as the guest was told; IPv4-mapped is the same.
        e.set_dns_servers(&[IpAddr::from([6, 6, 6, 6])]);
        assert!(e.udp_allowed(at([6, 6, 6, 6]), false, 53));
        assert!(!e.udp_allowed(at([1, 1, 1, 1]), false, 53));
        let mut mapped = [0u8; 16];
        mapped[10..12].copy_from_slice(&[0xff, 0xff]);
        mapped[12..].copy_from_slice(&[6, 6, 6, 6]);
        assert!(e.udp_allowed(mapped, true, 53));
        assert!(e.connect_tcp(mapped, true, 53).is_ok());
        // A UDP socket opened before follows too.
        let mut d = e.open_udp().unwrap();
        e.set_dns_servers(&[IpAddr::from([1, 1, 1, 1])]);
        assert!(d.send_to(&q, at([6, 6, 6, 6]), false, 53).is_err());
        assert!(d.send_to(&q, at([1, 1, 1, 1]), false, 53).is_ok());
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

    /// A backend answering `HTTPS` queries: each name one record.
    #[derive(Debug)]
    struct Hinted;
    impl Egress for Hinted {
        fn connect_tcp(&self, _: [u8; 16], _: bool, _: u16) -> io::Result<Box<dyn HostConn>> {
            Ok(Box::new(Rec(Arc::default())))
        }
        fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
            Err(io::ErrorKind::Unsupported.into())
        }
        fn resolve(&self, name: &str, _: u16) -> Resolution {
            let (prio, target, last) = match name {
                "h.test" => (1, "", 10),
                "t.test" => (1, "cdn.test", 11),
                "u.test" => (1, "evil.test", 12),
                "al.test" => (0, "evil.test", 13),
                _ => return Resolution::Pass,
            };
            let hints = [
                IpAddr::from([192, 0, 2, last]),
                "2001:db8::5".parse().unwrap(),
            ];
            Resolution::Response(dns::tests::https_answer(1, name, prio, target, &hints, 300))
        }
    }

    fn v4(last: u8) -> [u8; 16] {
        let mut a = [0u8; 16];
        a[..4].copy_from_slice(&[192, 0, 2, last]);
        a
    }

    #[test]
    fn https_records_teach_their_hints() {
        let mut l = NameAllowlist::new();
        for n in ["h.test", "t.test", "u.test", "al.test", "cdn.test"] {
            l = l.allow(n).unwrap();
        }
        let e = l.wrap(Box::new(Hinted));
        for n in ["h.test", "t.test", "u.test", "al.test"] {
            assert!(matches!(e.resolve(n, HTTPS), Resolution::Response(_)));
        }
        let now = clock_now();
        let mut seen = locked(&e.seen);
        // ServiceMode for the name itself: both hints, for that name.
        assert!(seen.resolved_to("h.test", ip_of(v4(10), false), now));
        assert!(seen.resolved_to("h.test", "2001:db8::5".parse().unwrap(), now));
        assert!(!seen.resolved_to("cdn.test", ip_of(v4(10), false), now));
        // For another allowed name: learnt, for the name asked about (the
        // one a client then names in its SNI).
        assert!(seen.resolved_to("t.test", ip_of(v4(11), false), now));
        // For a name off the list, or AliasMode: nothing.
        assert!(!seen.knows(ip_of(v4(12), false), now));
        assert!(!seen.knows(ip_of(v4(13), false), now));
        drop(seen);
        assert!(e.connect_tcp(v4(10), false, 443).is_ok());
        assert!(e.connect_tcp(v4(12), false, 443).is_err());
    }

    #[test]
    fn remembered_addresses_expire_by_ttl_with_a_floor() {
        let a = IpAddr::from([198, 51, 100, 9]);
        let t0 = Duration::from_secs(1000);
        let mut s = Seen::default();
        // A TTL of 5 s is kept for the floor; one of 2 h for 2 h.
        s.learn("short.test", &[a], 5, t0);
        s.learn("long.test", &[a], 7200, t0);
        let later = t0 + TTL_FLOOR.checked_sub(Duration::from_secs(1)).unwrap();
        assert!(s.knows(a, later) && s.resolved_to("short.test", a, t0 + Duration::from_secs(6)));
        // That use moved it on: a floor from then.
        assert!(s.resolved_to("short.test", a, t0 + TTL_FLOOR));
        let gone = t0 + TTL_FLOOR * 3;
        assert!(!s.resolved_to("short.test", a, gone));
        assert!(s.resolved_to("long.test", a, gone));
        assert!(!s.knows(a, t0 + Duration::from_secs(7200) + TTL_FLOOR * 3));
        // A huge TTL is capped.
        s.learn("huge.test", &[a], u32::MAX, t0);
        assert!(!s.resolved_to("huge.test", a, t0 + TTL_CEILING + Duration::from_secs(1)));
    }

    #[test]
    fn the_table_is_bounded_and_drops_the_least_recently_used() {
        let mut s = Seen::default();
        let t = |i: u64| Duration::from_secs(i);
        let addr = |i: u32| IpAddr::from(i.to_be_bytes());
        // An early address, then kept in use. (TTLs long enough that none
        // expires here.)
        let day = 86_400;
        s.learn("busy.test", &[addr(0)], day, t(0));
        for i in 1..=MAX_SEEN as u32 {
            s.learn("x.test", &[addr(i)], day, t(u64::from(i)));
            if i % 1000 == 0 {
                assert!(s.resolved_to("busy.test", addr(0), t(u64::from(i))));
            }
        }
        let keep = MAX_SEEN - MAX_SEEN / 8;
        assert_eq!(s.count, keep);
        assert_eq!(s.count, s.names.values().map(HashMap::len).sum::<usize>());
        let now = t(MAX_SEEN as u64);
        // The newest is there, and the one in use; the oldest unused went.
        assert!(s.knows(addr(MAX_SEEN as u32), now));
        assert!(s.knows(addr(0), now));
        assert!(!s.knows(addr(1), now));
        // Still learning past the cap: nothing is ever refused for room.
        s.learn("new.test", &[addr(u32::MAX)], 60, now);
        assert!(s.resolved_to("new.test", addr(u32::MAX), now));
        // All learnt at once (ties): exactly enough go.
        let mut s = Seen::default();
        s.learn("old.test", &[addr(1)], 1, t(0));
        let far = t(0) + TTL_CEILING;
        for i in 2..=MAX_SEEN as u32 + 1 {
            s.learn("x.test", &[addr(i)], day, far);
        }
        assert!(!s.names.contains_key(&addr(1)), "expired");
        assert_eq!(s.count, keep);
        assert_eq!(s.count, s.names.values().map(HashMap::len).sum::<usize>());
    }
}
