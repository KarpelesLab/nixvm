//! Connections from outside into the guest.
//!
//! By default nothing outside a VM can connect to anything in it: a guest
//! listener is reached from inside only. [`Ingress`] (from
//! [`Kernel::ingress`]) is the one way in, for whoever embeds nixvm to use
//! or not: it opens a TCP connection to a port a guest process listens on
//! and hands back a byte stream ([`GuestStream`]). Published host ports
//! (`crate::sandbox`'s `publish`, `nixvm run -p`) are built on it.
//!
//! What the guest and an opener see of one, what is bounded and what
//! stays as it was are [`Ingress`]'s documentation.
//!
//! Lock order: these take `net` alone, and never wait holding it.

use std::collections::VecDeque;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::bridge::Path;
use super::{AF_INET6, Addr, HostSock, InetAddr, Kind, Net, Sock, loopback_ip, route_key};
use crate::kernel::Kernel;
use crate::kernel::egress::{ConnOption, HostConn};
use crate::kernel::snapshot::SnapCtl;
use crate::limits::Quota;

/// The network namespace a connection from outside arrives in: the VM's
/// first, which the guest's init starts in.
const NS: u32 = 0;

/// The address an outside peer is shown as when its own can't be: the VM's
/// gateway, as QEMU's user networking numbers it next to the guest's
/// `10.0.2.15`.
const GATEWAY_V4: [u8; 4] = [10, 0, 2, 2];
/// The same for IPv6: `fd00:6e78::2`.
const GATEWAY_V6: [u8; 16] = [0xfd, 0, 0x6e, 0x78, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2];

/// How many bytes a [`GuestStream`] holds in each direction.
pub const STREAM_CAPACITY: usize = 64 * 1024;

/// What an inbound connection is charged for besides its buffers: its slot
/// in the socket table and the descriptor state around it.
const CONN_COST: u64 = 1024;

/// The most connections a listener queues for `accept`, whatever it asked
/// for: Linux's default `net.core.somaxconn`.
pub(super) const SOMAXCONN: usize = 4096;

/// Why a connection from outside wasn't made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refused {
    /// No guest socket listens on the port (in the VM's first network
    /// namespace, on the wildcard or the loopback address).
    NotListening,
    /// The listener's queue of connections waiting for `accept` is full.
    BacklogFull,
    /// The VM has as many inbound connections as it may
    /// ([`Ingress::set_limit`]).
    TooManyConnections,
    /// The VM's kernel memory limit has no room for another connection.
    NoMemory,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotListening => "connection refused: nothing in the guest listens on the port",
            Self::BacklogFull => "connection refused: the guest listener's queue is full",
            Self::TooManyConnections => {
                "connection refused: the VM is at its limit of inbound connections"
            }
            Self::NoMemory => "connection refused: the VM is at its kernel memory limit",
        })
    }
}

impl std::error::Error for Refused {}

impl From<Refused> for io::Error {
    fn from(r: Refused) -> Self {
        io::Error::new(io::ErrorKind::ConnectionRefused, r)
    }
}

/// What the socket table keeps for connections from outside.
#[derive(Debug, Default)]
pub(super) struct State {
    /// Inbound connections alive: queued on a listener, or accepted and not
    /// closed.
    conns: usize,
    /// The most there may be at once; `None`:
    /// [`crate::limits::inbound_connections`].
    limit: Option<usize>,
    /// Slots of inbound connections that are closed, for the next ones: a
    /// slot nothing else ever referred to, so the table doesn't grow with
    /// every connection a peer makes.
    free: Vec<usize>,
    /// The VM's kernel memory, which each connection is charged to.
    quota: Option<Arc<Quota>>,
    /// Host ports published to this VM (`crate::sandbox`'s): a snapshot
    /// can't hold them yet.
    published: usize,
    /// The next port to show for a peer that has none of its own.
    next_port: u16,
    /// The VM is over ([`Owner`]'s drop): nothing comes in any more.
    ended: bool,
}

impl State {
    /// What of this a snapshot can't hold yet, if anything.
    pub(super) fn snapshot_blocker(&self) -> Option<String> {
        (self.published > 0).then(|| {
            "published ports (-p): a snapshot doesn't record them, nor does a live update \
             carry them over"
                .into()
        })
    }
}

/// A peer's address as the socket table holds addresses.
fn inet_of(a: SocketAddr) -> InetAddr {
    let mut ip = [0u8; 16];
    match a.ip().to_canonical() {
        IpAddr::V4(v4) => {
            ip[..4].copy_from_slice(&v4.octets());
            InetAddr {
                v6: false,
                port: a.port(),
                ip,
            }
        }
        IpAddr::V6(v6) => InetAddr {
            v6: true,
            port: a.port(),
            ip: v6.octets(),
        },
    }
}

/// The reverse of [`inet_of`].
fn socket_addr(a: InetAddr) -> SocketAddr {
    if a.v6 {
        SocketAddr::new(IpAddr::V6(a.ip.into()), a.port)
    } else {
        let v4: [u8; 4] = [a.ip[0], a.ip[1], a.ip[2], a.ip[3]];
        SocketAddr::new(IpAddr::V4(v4.into()), a.port)
    }
}

impl Net {
    /// Charge connections from outside to `quota`, the VM's kernel memory.
    pub(in crate::kernel) fn attach_quota(&mut self, quota: &Arc<Quota>) {
        self.ingress.quota = Some(Arc::clone(quota));
    }

    /// Whether the guest could take `a` for an address of its own, or for
    /// nobody's: one it must not be shown as a peer from outside.
    fn guest_local(&self, a: InetAddr) -> bool {
        let own = self.link().is_some_and(|l| {
            if a.v6 {
                l.v6.is_some_and(|(ip, _)| ip == a.ip)
            } else {
                l.v4.is_some_and(|(ip, _)| ip[..] == a.ip[..4])
            }
        });
        own || a.is_any()
            || a.is_loopback()
            || a.is_multicast()
            || (!a.v6 && (a.ip[0] == 0 || a.ip[..4] == [255; 4]))
            // Link-local: its scope is a link of the host's.
            || (a.v6 && a.ip[0] == 0xfe && a.ip[1] & 0xc0 == 0x80)
            || !matches!(self.topology.path(NS, a), Path::External { .. })
    }

    /// The listener a connection from outside to TCP `port` goes to, and
    /// whether it arrives there as an IPv6 one.
    fn ingress_listener(&mut self, port: u16, v6_first: bool) -> Option<(usize, bool)> {
        let lo = |v6: bool| InetAddr {
            v6,
            port,
            ip: loopback_ip(v6),
        };
        let pick = |net: &mut Net, v6: bool| {
            net.pick_listener(&route_key(NS, "tcp", lo(v6)), &Addr::Inet(lo(v6)))
        };
        if v6_first {
            if let Some(l) = pick(self, true) {
                return Some((l, true));
            }
            return pick(self, false).map(|l| (l, false));
        }
        if let Some(l) = pick(self, false).or_else(|| self.pick_dual_listener(NS, lo(false))) {
            return Some((l, false));
        }
        pick(self, true).map(|l| (l, true))
    }

    /// A port for a peer that names none, from the ephemeral range.
    fn ingress_port(&mut self) -> u16 {
        let n = self.ingress.next_port;
        self.ingress.next_port = n.wrapping_add(1) % 28_232;
        32_768 + n % 28_232
    }

    /// Whether a guest socket listens on TCP `port` where a connection from
    /// outside reaches it.
    pub(super) fn ingress_listening(&self, port: u16) -> bool {
        !self.ingress.ended
            && [false, true].into_iter().any(|v6| {
                let lo = InetAddr {
                    v6,
                    port,
                    ip: loopback_ip(v6),
                };
                self.listeners
                    .get(&route_key(NS, "tcp", lo))
                    .is_some_and(|group| {
                        group.iter().any(|&i| {
                            matches!(&self.socks[i].kind,
                            Kind::Listener { addr: Some(Addr::Inet(b)), .. } if b.accepts(lo))
                        })
                    })
            })
    }

    /// Whether anything from outside could wake a guest that waits: some
    /// socket listens on a TCP port of the first namespace.
    pub(super) fn ingress_reachable(&self) -> bool {
        let prefix = format!("{NS}/tcp");
        self.listeners.keys().any(|k| k.starts_with(&prefix))
    }

    /// Queue `conn`, a connection from outside (from `peer`, if it has an
    /// address), on the guest listener of TCP `port`. A refused one is
    /// reset.
    pub(super) fn ingress_tcp(
        &mut self,
        port: u16,
        peer: Option<InetAddr>,
        mut conn: Box<dyn HostConn>,
    ) -> Result<InetAddr, Refused> {
        let refuse = |mut conn: Box<dyn HostConn>, why| {
            conn.set_option(ConnOption::ResetOnClose(true));
            Err(why)
        };
        let peer = peer.map(|p| p.unmapped().unwrap_or(p));
        if self.ingress.ended {
            return refuse(conn, Refused::NotListening);
        }
        let Some((listener, v6)) = self.ingress_listener(port, peer.is_some_and(|p| p.v6)) else {
            return refuse(conn, Refused::NotListening);
        };
        let limit = self.socks[listener].accept_limit;
        let (bound, queued) = match &self.socks[listener].kind {
            Kind::Listener {
                addr: Some(Addr::Inet(bound)),
                backlog,
                ..
            } => (*bound, backlog.len()),
            _ => return refuse(conn, Refused::NotListening),
        };
        // (A socket with a filter attached takes nothing, as for a
        // connection from inside.)
        if self.socks[listener].opts.drop_incoming() {
            return refuse(conn, Refused::NotListening);
        }
        if queued >= limit {
            return refuse(conn, Refused::BacklogFull);
        }
        let most = self
            .ingress
            .limit
            .unwrap_or_else(|| crate::limits::inbound_connections() as usize);
        if self.ingress.conns >= most {
            return refuse(conn, Refused::TooManyConnections);
        }
        if let Some(q) = &self.ingress.quota
            && !q.try_charge(CONN_COST)
        {
            return refuse(conn, Refused::NoMemory);
        }
        // The peer as this connection's family can name it.
        let gateway = |port: u16| {
            let mut ip = [0u8; 16];
            if v6 {
                ip = GATEWAY_V6;
            } else {
                ip[..4].copy_from_slice(&GATEWAY_V4);
            }
            InetAddr { v6, port, ip }
        };
        let mut shown = match peer {
            Some(p) if p.v6 == v6 && !self.guest_local(p) => p,
            Some(p) => gateway(p.port),
            None => {
                let port = self.ingress_port();
                gateway(port)
            }
        };
        // Where it arrived: the address listened on, a wildcard as the
        // guest's own address in that family.
        let mut local = InetAddr {
            v6,
            port: bound.port,
            ip: if bound.is_any() {
                let link = self.link();
                match link {
                    Some(l) if v6 && l.v6.is_some() => l.v6.map_or([0; 16], |(ip, _)| ip),
                    Some(l) if !v6 && l.v4.is_some() => {
                        let mut ip = [0u8; 16];
                        if let Some((v4, _)) = l.v4 {
                            ip[..4].copy_from_slice(&v4);
                        }
                        ip
                    }
                    _ => loopback_ip(v6),
                }
            } else if bound.v6 == v6 {
                bound.ip
            } else {
                loopback_ip(v6)
            },
        };
        let domain = self.socks[listener].domain;
        if domain == AF_INET6 && !v6 {
            // An IPv4 connection on a dual-stack socket: IPv4-mapped.
            shown = shown.mapped();
            local = local.mapped();
        }
        // Keep-alive and the like as the guest set them are its own to set
        // again on the accepted socket; nothing is inherited.
        conn.set_option(ConnOption::ResetOnClose(false));
        let sock = Sock::new(
            NS,
            domain,
            Kind::Host(HostSock {
                conn,
                peer: shown,
                wr_shut: false,
                nonblock: false,
                connecting: false,
                linger_until: None,
                peeked: Vec::new(),
                reset: false,
                inbound: Some(local),
            }),
            false,
        );
        // A slot an earlier inbound connection left, if one is still as it
        // was left.
        let slot = loop {
            match self.ingress.free.pop() {
                Some(i)
                    if matches!(self.socks[i].kind, Kind::Idle { bound: None })
                        && self.socks[i].refs == 0
                        && self.socks[i].inflight == [0, 0] =>
                {
                    self.socks[i] = sock;
                    break i;
                }
                Some(_) => {}
                None => {
                    self.socks.push(sock);
                    break self.socks.len() - 1;
                }
            }
        };
        self.ingress.conns += 1;
        if let Kind::Listener { backlog, .. } = &mut self.socks[listener].kind {
            backlog.push_back(slot);
        }
        self.note_event(listener);
        Ok(shown)
    }

    /// Inbound connection `sock` is closed (its slot already emptied):
    /// give back what it was charged and keep the slot for the next.
    pub(super) fn ingress_closed(&mut self, sock: usize) {
        self.ingress.conns = self.ingress.conns.saturating_sub(1);
        if let Some(q) = &self.ingress.quota {
            q.release(CONN_COST);
        }
        self.ingress.free.push(sock);
    }

    /// Reset inbound connection `sock`, which waited on a listener that is
    /// closed now: no `accept` will ever take it.
    pub(super) fn ingress_drop_queued(&mut self, sock: usize) {
        let Some(s) = self.socks.get_mut(sock) else {
            return;
        };
        if !matches!(&s.kind, Kind::Host(h) if h.inbound.is_some()) {
            return;
        }
        if let Kind::Host(mut h) = std::mem::replace(&mut s.kind, Kind::Idle { bound: None }) {
            h.conn.set_option(ConnOption::ResetOnClose(true));
        }
        s.refs = 0;
        self.ingress_closed(sock);
    }

    /// The VM is over: close what came in from outside and take no more.
    /// (The handles on the way in keep this table alive past its kernel:
    /// without this, the outside's end of a connection the guest never
    /// closed would wait for ever.)
    fn ingress_end(&mut self) {
        self.ingress.ended = true;
        for s in &mut self.socks {
            if matches!(&s.kind, Kind::Host(h) if h.inbound.is_some()) {
                s.kind = Kind::Idle { bound: None };
                if let Some(q) = &self.ingress.quota {
                    q.release(CONN_COST);
                }
            }
        }
        self.ingress.conns = 0;
    }
}

/// A [`Kernel`]'s own hold on what the handles on its way in share:
/// dropped with it, which ends the way in. Open connections are closed (the
/// outside reads what the guest had written, then the end of the stream),
/// and new ones are refused.
pub(in crate::kernel) struct Owner(Arc<Shared>);

impl Owner {
    pub(in crate::kernel) fn new(net: &Arc<Mutex<Net>>, snap: &Arc<SnapCtl>) -> Self {
        Self(Shared::new(net, snap))
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.0.net().ingress_end();
    }
}

/// What a [`Kernel`] and the handles on its way in share.
pub(in crate::kernel) struct Shared {
    net: Arc<Mutex<Net>>,
    /// The scheduler's idle sleep, ended when something arrives.
    snap: Arc<SnapCtl>,
    /// The socket event counter the scheduler's waiters go by.
    events: Arc<AtomicU64>,
}

impl Shared {
    fn new(net: &Arc<Mutex<Net>>, snap: &Arc<SnapCtl>) -> Arc<Self> {
        let events = net.lock().unwrap().io_events();
        Arc::new(Self {
            net: Arc::clone(net),
            snap: Arc::clone(snap),
            events,
        })
    }

    /// The socket table. (A panic elsewhere that left it poisoned is the
    /// kernel's to report: it mustn't become one of the embedder's threads'.)
    fn net(&self) -> std::sync::MutexGuard<'_, Net> {
        self.net
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Have the guest's waiting tasks look again.
    fn wake(&self) {
        self.events.fetch_add(1, Ordering::Relaxed);
        self.snap.poke();
    }
}

/// The way into a VM from outside: from [`Kernel::ingress`]. It can be
/// cloned and used from any thread while the VM runs, and between the pumps
/// of one that is pumped. Once the VM's kernel is dropped, the connections
/// it opened are closed and it opens no more ([`Refused::NotListening`]).
///
/// # What the guest sees
///
/// An ordinary incoming connection on its listening socket: `accept`
/// returns it, and it reads, writes, half-closes, lingers and resets as a
/// connection the guest made to the outside does (it is the same kind of
/// socket).
///
/// * **Which listener.** One in the VM's first network namespace, bound to
///   the port on the wildcard address or on the loopback address
///   (`127.0.0.1`, `::1`), IPv4 or IPv6: a connection that came over IPv4
///   (or says nothing of where it came from) goes to an IPv4 listener, else
///   to an IPv6 one on `::` that takes IPv4, else to any IPv6 one; one that
///   came over IPv6 to an IPv6 listener, else to an IPv4 one. A listener in
///   another namespace (a container's of the guest's own) is never reached.
/// * **`getpeername`** (and `accept`'s address): the real peer where there
///   is one the guest's socket can name and can't mistake for itself, with
///   its port; otherwise the VM's gateway address, `10.0.2.2` or
///   `fd00:6e78::2`. The gateway stands in for a peer on the host's own
///   loopback, for any address the guest holds or reaches inside the VM, for
///   an IPv6 peer of an IPv4 listener (and the reverse), and for an embedder
///   that names no peer. An outside peer is never shown as a loopback
///   address: programs trust those.
/// * **`getsockname`**: the address the guest listened on; for a wildcard
///   listener, the guest's address on its link (`tun0`) when the VM has one
///   in that family, else the loopback address.
///
/// # What an opener sees
///
/// [`Refused`] when no guest socket listens on the port, when the
/// listener's queue is full (the `backlog` it gave `listen`, as Linux
/// counts it), when the VM already has as many inbound connections as it
/// may ([`crate::limits::inbound_connections`], [`Ingress::set_limit`]) or
/// when its kernel memory limit has no room for one.
///
/// # What is bounded
///
/// Nothing here grows with what either side sends. A [`GuestStream`] holds
/// at most [`GuestStream::CAPACITY`] bytes each way: an opener that writes to a
/// guest that doesn't read gets `WouldBlock` (or waits), and a guest that
/// writes to an opener that doesn't read blocks in its `write`. A native
/// connection (a published port's) has the host's socket buffers and none
/// of nixvm's. Each connection is charged to the VM's kernel memory
/// ([`crate::limits::Limits::kernel_memory`]) for as long as it lives, and
/// its slot in the socket table is used again once it is closed.
///
/// # What it doesn't change
///
/// The guest gets nothing new: it can't open one of these, can't learn or
/// choose where a connection comes from on the host, and the egress policy
/// (none, an allowlist, the destination guard of [`crate::kernel::egress`])
/// applies to what it sends out exactly as before. A network
/// reconfiguration that resets the guest's outbound connections leaves
/// inbound ones alone.
#[derive(Clone)]
pub struct Ingress(Arc<Shared>);

impl std::fmt::Debug for Ingress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ingress").finish_non_exhaustive()
    }
}

impl Kernel {
    /// The way into this VM from outside: connections to the ports its
    /// processes listen on (see [`Ingress`]). Nothing comes in unless the
    /// embedder uses it.
    #[must_use]
    pub fn ingress(&self) -> Ingress {
        Ingress(Arc::clone(&self.ingress.0))
    }

    /// Whether something outside may still wake a guest that waits with
    /// nothing else to wait for: a handle on the way in exists, and a
    /// socket listens where it leads.
    pub(in crate::kernel) fn ingress_pending(&self) -> bool {
        Arc::strong_count(&self.ingress.0) > 1 && self.net.lock().unwrap().ingress_reachable()
    }
}

impl Ingress {
    /// Open a TCP connection to guest port `port`, as from the VM's gateway
    /// address.
    ///
    /// # Errors
    /// [`Refused`] (see [`Ingress`]).
    pub fn connect(&self, port: u16) -> Result<GuestStream, Refused> {
        self.open(port, None)
    }

    /// Open a TCP connection to guest port `port` on behalf of `peer`: the
    /// guest sees it come from there, or from the gateway if it can't (see
    /// [`Ingress`]).
    ///
    /// # Errors
    /// [`Refused`].
    pub fn connect_from(&self, port: u16, peer: SocketAddr) -> Result<GuestStream, Refused> {
        self.open(port, Some(peer))
    }

    fn open(&self, port: u16, peer: Option<SocketAddr>) -> Result<GuestStream, Refused> {
        let quota = self.0.net().ingress.quota.clone();
        let held = 2 * STREAM_CAPACITY as u64;
        if let Some(q) = &quota
            && !q.try_charge(held)
        {
            return Err(Refused::NoMemory);
        }
        let duplex = Arc::new(Duplex {
            st: Mutex::new(DuplexState::default()),
            cv: Condvar::new(),
            quota,
        });
        let conn = Box::new(PipeConn {
            duplex: Arc::clone(&duplex),
            reset_on_close: false,
        });
        let shown = self.offer(port, peer, conn)?;
        Ok(GuestStream {
            duplex,
            shared: Arc::clone(&self.0),
            peer: shown,
            nonblocking: cfg!(target_arch = "wasm32"),
        })
    }

    /// Queue `conn`, a connection to guest port `port` from `peer`, on the
    /// guest's listener: the address the guest sees it come from. A
    /// refused one is reset and dropped.
    ///
    /// `conn` must never block (see [`HostConn`]).
    ///
    /// # Errors
    /// [`Refused`].
    pub fn offer(
        &self,
        port: u16,
        peer: Option<SocketAddr>,
        conn: Box<dyn HostConn>,
    ) -> Result<SocketAddr, Refused> {
        let shown = self.0.net().ingress_tcp(port, peer.map(inet_of), conn)?;
        self.0.wake();
        Ok(socket_addr(shown.unmapped().unwrap_or(shown)))
    }

    /// Whether a guest socket listens on TCP `port` where a connection from
    /// outside reaches it.
    #[must_use]
    pub fn listening(&self, port: u16) -> bool {
        self.0.net().ingress_listening(port)
    }

    /// How many inbound connections the VM has: waiting for `accept`, or
    /// accepted and not closed by the guest.
    #[must_use]
    pub fn connections(&self) -> usize {
        self.0.net().ingress.conns
    }

    /// Let the VM have at most `most` inbound connections at once; `None`:
    /// [`crate::limits::inbound_connections`], the default.
    pub fn set_limit(&self, most: Option<usize>) {
        self.0.net().ingress.limit = most;
    }

    /// `n` more (or, negative, fewer) host ports are published to this VM.
    #[cfg_attr(not(any(unix, nixvm_linux)), allow(dead_code))]
    pub(crate) fn published(&self, n: isize) {
        let mut net = self.0.net();
        net.ingress.published = net.ingress.published.saturating_add_signed(n);
    }
}

/// The two byte queues of a [`GuestStream`], and what each side has done.
// What each side did, each once and for good: independent of one another.
#[allow(clippy::struct_excessive_bools)]
#[derive(Default)]
struct DuplexState {
    /// On their way in, for the guest to read.
    inward: VecDeque<u8>,
    /// What the guest wrote, for the outside to read.
    outward: VecDeque<u8>,
    /// The outside will send no more: the guest reads the end of the stream.
    outside_done: bool,
    /// The outside dropped the stream.
    outside_gone: bool,
    /// The guest will send no more (`shutdown(SHUT_WR)`, or a clean close).
    guest_done: bool,
    /// The guest closed its socket.
    guest_gone: bool,
    /// The guest reset the connection (a close with a zero `SO_LINGER`).
    guest_reset: bool,
}

struct Duplex {
    st: Mutex<DuplexState>,
    /// The outside's waits: for data, or for room.
    cv: Condvar,
    /// What the queues are charged to, for as long as either side lives.
    quota: Option<Arc<Quota>>,
}

impl Drop for Duplex {
    fn drop(&mut self) {
        if let Some(q) = &self.quota {
            q.release(2 * STREAM_CAPACITY as u64);
        }
    }
}

/// The guest's side of a [`GuestStream`]: the connection its socket is
/// bridged onto.
struct PipeConn {
    duplex: Arc<Duplex>,
    reset_on_close: bool,
}

impl std::fmt::Debug for PipeConn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PipeConn").finish_non_exhaustive()
    }
}

impl HostConn for PipeConn {
    fn recv(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let mut st = self.duplex.st.lock().unwrap();
        if st.inward.is_empty() {
            return if st.outside_done || st.outside_gone {
                Ok(0)
            } else {
                Err(io::ErrorKind::WouldBlock.into())
            };
        }
        let n = buf.len().min(st.inward.len());
        for (b, v) in buf.iter_mut().zip(st.inward.drain(..n)) {
            *b = v;
        }
        drop(st);
        // The outside may have waited for room.
        self.duplex.cv.notify_all();
        Ok(n)
    }

    fn send(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut st = self.duplex.st.lock().unwrap();
        if st.outside_gone {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        let n = buf
            .len()
            .min(STREAM_CAPACITY.saturating_sub(st.outward.len()));
        if n == 0 && !buf.is_empty() {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        st.outward.extend(&buf[..n]);
        drop(st);
        self.duplex.cv.notify_all();
        Ok(n)
    }

    fn shutdown_write(&mut self) {
        self.duplex.st.lock().unwrap().guest_done = true;
        self.duplex.cv.notify_all();
    }

    fn poll_readable(&mut self) -> bool {
        let st = self.duplex.st.lock().unwrap();
        !st.inward.is_empty() || st.outside_done || st.outside_gone
    }

    fn readable_len(&mut self) -> usize {
        self.duplex.st.lock().unwrap().inward.len()
    }

    fn set_option(&mut self, opt: ConnOption) {
        if let ConnOption::ResetOnClose(on) = opt {
            self.reset_on_close = on;
        }
    }

    fn unsent(&mut self) -> Option<usize> {
        Some(self.duplex.st.lock().unwrap().outward.len())
    }
}

impl Drop for PipeConn {
    fn drop(&mut self) {
        let mut st = self.duplex.st.lock().unwrap();
        st.guest_gone = true;
        if self.reset_on_close {
            // A reset: what the outside hadn't read is gone with it.
            st.guest_reset = true;
            st.outward.clear();
        }
        // What the guest never read is nobody's now.
        st.inward.clear();
        drop(st);
        self.duplex.cv.notify_all();
    }
}

/// A TCP connection into the guest, from outside: the opener's end (see
/// [`Ingress::connect`]).
///
/// It reads what the guest wrote and writes what the guest reads, at most
/// [`CAPACITY`](Self::CAPACITY) bytes waiting each way. [`try_read`](Self::try_read)
/// and [`try_write`](Self::try_write) never wait; the [`io::Read`] and
/// [`io::Write`] implementations wait for the guest unless the stream is
/// [non-blocking](Self::set_nonblocking), which it always is where there
/// are no threads to run the guest meanwhile (`wasm32`). Dropping it closes
/// the connection: the guest reads the end of the stream, and its writes
/// fail.
pub struct GuestStream {
    duplex: Arc<Duplex>,
    shared: Arc<Shared>,
    peer: SocketAddr,
    nonblocking: bool,
}

impl std::fmt::Debug for GuestStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuestStream")
            .field("peer", &self.peer)
            .finish_non_exhaustive()
    }
}

impl GuestStream {
    /// The most bytes that wait in either direction (see
    /// [`buffered`](Self::buffered)): a write beyond it waits, or says
    /// `WouldBlock`.
    pub const CAPACITY: usize = STREAM_CAPACITY;

    /// The address the guest sees this connection come from (`getpeername`).
    #[must_use]
    pub fn shown_peer(&self) -> SocketAddr {
        self.peer
    }

    /// Make reads and writes fail with `WouldBlock` instead of waiting for
    /// the guest (or wait again).
    pub fn set_nonblocking(&mut self, on: bool) {
        self.nonblocking = on || cfg!(target_arch = "wasm32");
    }

    /// Bytes waiting in each direction: for the guest to read, and for
    /// this end to read. Neither is ever more than [`CAPACITY`](Self::CAPACITY).
    #[must_use]
    pub fn buffered(&self) -> (usize, usize) {
        let st = self.duplex.st.lock().unwrap();
        (st.inward.len(), st.outward.len())
    }

    /// Read what the guest wrote, without waiting. `Ok(0)` is the end of
    /// the stream: the guest shut down its sending side or closed.
    ///
    /// # Errors
    /// `WouldBlock` when the guest has written nothing more yet;
    /// `ConnectionReset` when it reset the connection.
    pub fn try_read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let mut st = self.duplex.st.lock().unwrap();
        let r = Self::read_locked(&mut st, buf);
        drop(st);
        if matches!(r, Ok(n) if n > 0) {
            // A guest write may have waited for room.
            self.shared.wake();
        }
        r
    }

    fn read_locked(st: &mut DuplexState, buf: &mut [u8]) -> io::Result<usize> {
        if st.outward.is_empty() {
            return if st.guest_reset {
                Err(io::ErrorKind::ConnectionReset.into())
            } else if st.guest_done || st.guest_gone || buf.is_empty() {
                Ok(0)
            } else {
                Err(io::ErrorKind::WouldBlock.into())
            };
        }
        let n = buf.len().min(st.outward.len());
        for (b, v) in buf.iter_mut().zip(st.outward.drain(..n)) {
            *b = v;
        }
        Ok(n)
    }

    /// Write bytes for the guest to read, without waiting: as many as there
    /// is room for.
    ///
    /// # Errors
    /// `WouldBlock` when [`CAPACITY`](Self::CAPACITY) bytes already wait for the
    /// guest; `BrokenPipe` when the guest closed its socket or this end
    /// was shut down; `ConnectionReset` when the guest reset it.
    pub fn try_write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut st = self.duplex.st.lock().unwrap();
        let r = Self::write_locked(&mut st, buf);
        drop(st);
        if matches!(r, Ok(n) if n > 0) {
            self.shared.wake();
        }
        r
    }

    fn write_locked(st: &mut DuplexState, buf: &[u8]) -> io::Result<usize> {
        if st.guest_reset {
            return Err(io::ErrorKind::ConnectionReset.into());
        }
        if st.guest_gone || st.outside_done {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        let n = buf
            .len()
            .min(STREAM_CAPACITY.saturating_sub(st.inward.len()));
        if n == 0 && !buf.is_empty() {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        st.inward.extend(&buf[..n]);
        Ok(n)
    }

    /// Send no more: once the guest has read what was written, it reads the
    /// end of the stream. What it writes can still be read here.
    pub fn shutdown_write(&mut self) {
        self.duplex.st.lock().unwrap().outside_done = true;
        self.shared.wake();
    }

    /// Wait for the guest, then try `op` again, until it doesn't say
    /// `WouldBlock`.
    #[cfg(not(target_arch = "wasm32"))]
    fn blocking<T>(
        &mut self,
        mut op: impl FnMut(&mut DuplexState) -> io::Result<T>,
        moved: impl Fn(&T) -> bool,
    ) -> io::Result<T> {
        let mut st = self.duplex.st.lock().unwrap();
        loop {
            match op(&mut st) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock && !self.nonblocking => {
                    st = self.duplex.cv.wait(st).unwrap();
                }
                r => {
                    drop(st);
                    if r.as_ref().is_ok_and(&moved) {
                        self.shared.wake();
                    }
                    return r;
                }
            }
        }
    }
}

impl io::Read for GuestStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        #[cfg(not(target_arch = "wasm32"))]
        return self.blocking(|st| Self::read_locked(st, buf), |&n| n > 0);
        #[cfg(target_arch = "wasm32")]
        self.try_read(buf)
    }
}

impl io::Write for GuestStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        #[cfg(not(target_arch = "wasm32"))]
        return self.blocking(|st| Self::write_locked(st, buf), |&n| n > 0);
        #[cfg(target_arch = "wasm32")]
        self.try_write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for GuestStream {
    fn drop(&mut self) {
        let mut st = self.duplex.st.lock().unwrap();
        st.outside_gone = true;
        st.outside_done = true;
        st.outward.clear();
        drop(st);
        self.shared.wake();
    }
}
