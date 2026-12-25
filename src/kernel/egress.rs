//! Host network egress — the seam that lets guest sockets reach the real
//! internet, so `apk`/`curl`/`npm` work instead of only talking to endpoints
//! inside the VM.
//!
//! The in-VM loopback transport in `super::net` stays the default and the
//! only thing available with no egress backend installed. When a backend *is*
//! installed (`NIXVM_NET=host`, or [`crate::sandbox`]/[`crate::vm`] policy), a
//! guest `connect()` to a **routable** address (anything that isn't this VM's
//! own loopback/wildcard) is bridged onto a real host connection through the
//! [`Egress`] trait, and UDP datagrams to a routable address (DNS) go through a
//! host datagram socket.
//!
//! Whatever the backend, two rules hold ([`refused`], enforced by the
//! [`Guarded`] wrapper every installed backend sits behind): loopback
//! addresses are this VM's own and never leave it (the in-VM transport
//! serves them; `::ffff:127.0.0.1` and friends included), and private,
//! link-local, shared (CGNAT) and reserved addresses are refused with
//! `ENETUNREACH` — a guest reaches the internet, not the host's network,
//! its LAN or a cloud metadata service (`169.254.169.254`), whatever name
//! resolved to them. Through host sockets ([`HostEgress`]) the host's own
//! public addresses are refused the same way: its services on them are as
//! much its own as those on its loopback.
//!
//! The trait boundary is deliberately narrow and transport-agnostic: the
//! native implementation ([`HostEgress`], `std::net`) lives here behind
//! `cfg(not(wasm32))`, and the WebSocket/pktkit transport for the browser
//! (`crate::tunnel`) is another `impl Egress`.
//!
//! Non-blocking is the contract. The kernel services syscalls on one thread,
//! so a host read/write must never park it: `recv`/`send`/`recv_from` return
//! `WouldBlock` and the kernel re-traps the guest syscall later (the same
//! block-and-retry path an empty in-VM socket queue uses). Connection setup is
//! the one exception — [`Egress::connect_tcp`] may block briefly (a bounded
//! `connect_timeout`) since the guest is mid-`connect()` anyway — or, for a
//! transport that can't block at all (the browser tunnel, `crate::tunnel`),
//! return at once and report the handshake through [`HostConn::poll_connect`].
//!
//! # Filtering what the guest reaches
//!
//! A backend sees everything it needs to filter the guest's traffic by
//! more than address (see [`NameAllowlist`] for nixvm's own, built on these):
//!
//! * **Every byte of a guest TCP connection** passes through the
//!   [`HostConn`] the backend returned, in order — see that trait's
//!   guarantees. A backend can read a TLS ClientHello's server name or an
//!   HTTP `Host` header from what the guest sends, and fail the connection
//!   from inside [`HostConn::send`].
//! * **Every DNS query** the guest sends — over UDP or TCP, to port 53 of
//!   whatever address its `/etc/resolv.conf` names (where nixvm writes that
//!   file it names `1.1.1.1` and `8.8.8.8`) — is offered to
//!   [`Egress::resolve`] first; a backend answers it there or lets it go out
//!   as any other packet. The guest sees the answer come from the address it
//!   asked.
//! * **Every UDP datagram** that would leave is offered to
//!   [`Egress::udp_allowed`] with its destination; and a backend whose
//!   [`Egress::open_udp`] fails lets no UDP out at all (DNS its `resolve`
//!   answers still works).

#[cfg(any(feature = "tunnel", unix, nixvm_linux))]
use crate::snapshot::image::{TunnelTcpImage, TunnelUdpImage};
use std::fmt::Debug;
use std::io;

mod allow;
pub(crate) mod dns;
mod http1;
mod intercept;
pub(crate) mod sniff;

pub use allow::{Allowlisted, NameAllowlist, PatternError};
pub(crate) use intercept::Intercept;

/// Resolver contents for a guest without its own configuration. A live
/// policy change can recognize and update the same defaults.
pub(crate) fn default_resolver(online: bool) -> &'static str {
    if online {
        "nameserver 1.1.1.1\nnameserver 8.8.8.8\n"
    } else {
        "nameserver 127.0.0.11\n"
    }
}

/// The resolvers nixvm names to an online guest by default
/// ([`default_resolver`]): those an allowlisted guest's DNS may go to
/// unless the operator names others ([`Egress::set_dns_servers`]).
#[must_use]
pub(crate) fn default_dns_servers() -> Vec<std::net::IpAddr> {
    default_resolver(true)
        .lines()
        .filter_map(|l| l.strip_prefix("nameserver ")?.parse().ok())
        .collect()
}

/// A live host-side stream connection a guest TCP socket is bridged onto.
///
/// # Guarantees
///
/// * Every byte the guest sends on the connection goes through
///   [`send`](Self::send), in order, and every byte it receives comes from
///   [`recv`](Self::recv): whatever system call the guest uses (`write`,
///   `send`, `writev`, `sendmsg`, `sendfile`, `splice`, `vmsplice`), there
///   is no zero-copy or other path around them.
/// * An error from `send` or `recv` other than `WouldBlock` and
///   `Interrupted` fails the connection for good: that call fails with
///   `ECONNRESET` in the guest, and so does every later `send`/`recv` on it
///   (`poll` reports it readable, so a waiting guest wakes to see the
///   error); the connection is dropped, which closes it. Returning, say,
///   `PermissionDenied` from `send` is how a backend refuses a connection
///   once it has seen the start of what the guest sends.
pub trait HostConn: Send + Debug {
    /// Borrow a live native socket while the machine is stopped.
    #[cfg(any(unix, nixvm_linux))]
    #[doc(hidden)]
    fn handoff_tcp(&self) -> io::Result<&std::net::TcpStream> {
        Err(io::ErrorKind::Unsupported.into())
    }
    /// Save any bytes the wrappers hold back, and a packet tunnel's
    /// transport state. A native transport travels as a separate descriptor.
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    #[doc(hidden)]
    fn snapshot_tcp(&self) -> io::Result<Option<TunnelTcpImage>> {
        Ok(None)
    }
    /// Read into `buf`. `Ok(0)` is EOF (peer closed); `WouldBlock` means "no
    /// data yet, retry" — never a host-thread park.
    fn recv(&mut self, buf: &mut [u8]) -> io::Result<usize>;
    /// Write `buf`; may short-write. `WouldBlock` means "retry".
    fn send(&mut self, buf: &[u8]) -> io::Result<usize>;
    /// Half-close the write side (guest `shutdown(SHUT_WR)`).
    fn shutdown_write(&mut self);
    /// Whether a `recv` would return data or EOF right now (a non-blocking
    /// peek). Drives `poll`/`select` readiness so a guest that trusts `poll`
    /// (apk's http client) doesn't see a spurious "ready" then `EAGAIN`.
    fn poll_readable(&mut self) -> bool;
    /// Bytes available to read right now, for `ioctl(FIONREAD)`. The default is
    /// coarse (1 if any data, else 0); a transport that can peek the real count
    /// (native sockets) should override it so a client sizing a read buffer from
    /// `FIONREAD` doesn't under-read.
    fn readable_len(&mut self) -> usize {
        usize::from(self.poll_readable())
    }
    /// Whether the connection's handshake has completed: `Ok(true)` once it is
    /// up, `Ok(false)` while still in progress, an error if it failed. A
    /// transport whose [`Egress::connect_tcp`] returns before the handshake
    /// finishes (a userspace TCP stack that must not block, like the wasm
    /// tunnel) reports progress here; the socket layer turns it into a
    /// blocking-connect re-trap or `EINPROGRESS`/`POLLOUT`/`SO_ERROR`. The
    /// default suits transports that only return established connections.
    fn poll_connect(&mut self) -> io::Result<bool> {
        Ok(true)
    }
    /// Apply a socket option the guest set to the real connection. A transport
    /// with no such control ignores it.
    fn set_option(&mut self, opt: ConnOption) {
        let _ = opt;
    }
    /// Bytes written but not yet acknowledged by the peer, if the transport can
    /// tell: what a lingering `close` waits to see drain. `None` means unknown,
    /// and then `close` doesn't wait.
    fn unsent(&mut self) -> Option<usize> {
        None
    }
}

/// A socket option a guest sets that also has to reach the real connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnOption {
    /// `TCP_NODELAY`.
    NoDelay(bool),
    /// `SO_KEEPALIVE`: probe an idle connection, so a dead peer is noticed.
    KeepAlive(bool),
    /// `TCP_KEEPIDLE`, `TCP_KEEPINTVL`, `TCP_KEEPCNT`: seconds idle before the
    /// first probe, seconds between probes, and how many go unanswered first.
    KeepIdle(u32),
    KeepInterval(u32),
    KeepCount(u32),
    /// `SO_LINGER` with a zero timeout: closing resets the connection rather
    /// than ending it cleanly. A nonzero timeout makes the guest's `close` wait
    /// for what it sent to be acknowledged (see [`HostConn::unsent`]); the host
    /// socket itself never lingers, since that would block the VM.
    ResetOnClose(bool),
}

/// One received datagram: `(source ip, v6, source port, payload)`.
pub type Datagram = ([u8; 16], bool, u16, Vec<u8>);

/// A host-side datagram socket for UDP egress (the DNS path, chiefly).
pub trait HostDgram: Send + Debug {
    /// Borrow the native IPv4 and optional IPv6 sockets while stopped.
    #[cfg(any(unix, nixvm_linux))]
    #[doc(hidden)]
    fn handoff_udp(&self) -> io::Result<(&std::net::UdpSocket, Option<&std::net::UdpSocket>)> {
        Err(io::ErrorKind::Unsupported.into())
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    #[doc(hidden)]
    fn snapshot_udp(&self) -> Option<TunnelUdpImage> {
        None
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    #[doc(hidden)]
    fn restore_udp(&mut self, _saved: &TunnelUdpImage) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
    /// Send `buf` to `(ip, v6, port)`.
    fn send_to(&mut self, buf: &[u8], ip: [u8; 16], v6: bool, port: u16) -> io::Result<usize>;
    /// Receive the next datagram, or `None` if none is ready (non-blocking).
    fn recv_from(&mut self) -> io::Result<Option<Datagram>>;
}

/// The guest-visible network interface an [`Egress`] provides, shown to the
/// guest as `tun0` (by `ip addr`, `ip route`, `ifconfig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Link {
    /// The interface MTU.
    pub mtu: u32,
    /// The guest's IPv4 address and prefix length, if it has one.
    pub v4: Option<([u8; 4], u8)>,
    /// The guest's IPv6 address and prefix length, if it has one.
    pub v6: Option<([u8; 16], u8)>,
}

/// What [`Egress::resolve`] answers for one DNS question.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Resolution {
    /// Not handled here: the query goes out to the address the guest sent it
    /// to, as any other datagram (or TCP stream) would. The default.
    Pass,
    /// The name has these addresses: nixvm answers with the ones of the
    /// asked type (IPv4 for `A`, IPv6 for `AAAA`, both for `ANY`), with a
    /// TTL of 60 seconds. None of the asked type is an empty `NOERROR`
    /// answer ("no such record").
    Addresses(Vec<std::net::IpAddr>),
    /// The name doesn't exist (`NXDOMAIN`).
    NxDomain,
    /// The resolver declines to answer (`REFUSED`).
    Refused,
    /// A whole DNS response message of the backend's making; nixvm sets its
    /// ID to the query's. One shorter than a DNS header is answered with
    /// `SERVFAIL` instead.
    Response(Vec<u8>),
}

/// DNS record types, for [`Egress::resolve`]'s `qtype`.
pub mod qtype {
    /// An IPv4 address.
    pub const A: u16 = 1;
    /// A canonical name.
    pub const CNAME: u16 = 5;
    /// An IPv6 address.
    pub const AAAA: u16 = 28;
    /// Service binding (`SVCB`).
    pub const SVCB: u16 = 64;
    /// HTTPS service binding.
    pub const HTTPS: u16 = 65;
    /// Any record (`ANY`).
    pub const ANY: u16 = 255;
}

/// Opens host-side connections for the guest. One installed instance is shared
/// by the whole VM. The native implementation is [`HostEgress`]. With the
/// `tunnel` feature, a pktkit user-space stack provides an IP packet link.
pub trait Egress: Send + Debug {
    /// Reapply this backend's policy and buffered state to a native stream.
    #[cfg(any(unix, nixvm_linux))]
    #[doc(hidden)]
    fn adopt_tcp(
        &self,
        _ip: [u8; 16],
        _v6: bool,
        _port: u16,
        _saved: &TunnelTcpImage,
        _stream: std::net::TcpStream,
    ) -> io::Result<Box<dyn HostConn>> {
        Err(io::ErrorKind::Unsupported.into())
    }

    #[cfg(any(unix, nixvm_linux))]
    #[doc(hidden)]
    fn adopt_udp(
        &self,
        _v4: std::net::UdpSocket,
        _v6: Option<std::net::UdpSocket>,
    ) -> io::Result<Box<dyn HostDgram>> {
        Err(io::ErrorKind::Unsupported.into())
    }

    /// The packet tunnel driving this backend, also through wrappers.
    #[cfg(feature = "tunnel")]
    fn tunnel(&self) -> Option<crate::tunnel::Tunnel> {
        None
    }

    /// Rebuild a virtual connection, preserving the wrapping policy.
    #[cfg(feature = "tunnel")]
    #[doc(hidden)]
    fn restore_tcp(
        &self,
        _ip: [u8; 16],
        _v6: bool,
        _port: u16,
        _saved: &TunnelTcpImage,
    ) -> io::Result<Box<dyn HostConn>> {
        Err(io::ErrorKind::Unsupported.into())
    }
    /// Open a stream connection to `(ip, v6, port)`. May block briefly, or
    /// return with the handshake still in flight (see
    /// [`HostConn::poll_connect`]). A `NetworkUnreachable` error means there is
    /// no route (the guest sees `ENETUNREACH`), `TimedOut` is `ETIMEDOUT`, and
    /// any other error `ECONNREFUSED`.
    ///
    /// A connection to port 53 is the guest's DNS over TCP: nixvm accepts it
    /// even if this fails, answering the queries [`Self::resolve`] handles
    /// itself; one it doesn't then resets the guest's connection.
    fn connect_tcp(&self, ip: [u8; 16], v6: bool, port: u16) -> io::Result<Box<dyn HostConn>>;
    /// Open a datagram socket for UDP egress. Failing lets no UDP out at all,
    /// cheaply (the guest's sends fail with `ENETUNREACH`), but for DNS
    /// queries [`Self::resolve`] answers.
    fn open_udp(&self) -> io::Result<Box<dyn HostDgram>>;
    /// Answer the guest's DNS question for `name` (lower-case, no trailing
    /// dot, the root the empty string; a byte outside letters, digits, `-`
    /// and `_` shown as `\DDD`, a `.` inside a label as `\.`) of record
    /// type `qtype` (see [`qtype`]). Asked for every query the guest sends to
    /// port 53 of any address, over UDP or TCP, before it would leave;
    /// [`Resolution::Pass`] (the default) sends it on as before.
    fn resolve(&self, name: &str, qtype: u16) -> Resolution {
        let _ = (name, qtype);
        Resolution::Pass
    }
    /// Whether the guest may send a UDP datagram to `(ip, v6, port)`: asked
    /// for each one before it reaches the [`HostDgram`] (DNS
    /// [`Self::resolve`] answered never gets this far). A refusal fails the
    /// guest's send with `EPERM`, as a host firewall's would. The default
    /// allows everything.
    fn udp_allowed(&self, ip: [u8; 16], v6: bool, port: u16) -> bool {
        let _ = (ip, v6, port);
        true
    }
    /// Open an ICMP (`v6`: ICMPv6) endpoint, for guest raw/ping sockets.
    /// `send_to` takes one ICMP message (header + body; the port is ignored)
    /// and sends it in an IP packet from our address — for ICMPv6 the
    /// transport fills in the checksum, which needs the pseudo-header. Every
    /// ICMP packet of that family that arrives is offered to every open
    /// endpoint: `recv_from` yields `(source, v6, 0, the whole IP packet)`,
    /// and the socket layer shapes it for the guest socket type. Unsupported
    /// by default (a host needs privileges for raw ICMP).
    fn open_icmp(&self, v6: bool) -> io::Result<Box<dyn HostDgram>> {
        let _ = v6;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "ICMP egress not supported by this backend",
        ))
    }
    /// The interface this backend gives the guest, while it is up. `None` (the
    /// default) shows only `lo`.
    fn link(&self) -> Option<Link> {
        None
    }
    /// The resolvers the guest was told to use (nixvm's defaults, or what
    /// the operator set with `network dns`): told on installing the backend
    /// and on each change. A backend may keep the guest's DNS to them, as an
    /// [`Allowlisted`] one does. The default ignores it; a wrapper passes it
    /// on to its backend.
    fn set_dns_servers(&self, servers: &[std::net::IpAddr]) {
        let _ = servers;
    }
    /// What a snapshot of the machine keeps of this backend
    /// (docs/snapshot.md): which backend it is, when a restore can make it
    /// again by itself ([`EgressState::backend`]), and what it learnt that
    /// the guest relies on (an allowlist's resolved addresses). The default
    /// says it's the embedder's own, which a restore must be given
    /// ([`RestoreOptions::egress`](crate::kernel::RestoreOptions::egress())).
    /// A wrapper adds its part to its backend's.
    fn save_state(&self) -> EgressState {
        EgressState::default()
    }
    /// Take back what [`Self::save_state`] gave, in a restored machine
    /// (into a backend made afresh, or the one the restorer supplied). The
    /// default ignores it. A wrapper passes it on to its backend.
    fn load_state(&self, state: &EgressState) {
        let _ = state;
    }
}

/// What a snapshot keeps of an [`Egress`] ([`Egress::save_state`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct EgressState {
    /// The backend, when a restore can make it again by itself: `"host"`
    /// for nixvm's own host network (`HostEgress`), `"pktkit"` for
    /// its user-space packet tunnel. `None`: the
    /// embedder's own, which the restorer must supply.
    pub backend: Option<String>,
    /// The allowlist over it ([`NameAllowlist::wrap`]), if any.
    pub allowlist: Option<NameAllowlist>,
    /// What allowed names resolved to, still remembered.
    pub remembered: Vec<Remembered>,
}

/// An address an allowed name resolved to, as an [`Allowlisted`] backend
/// remembers it (see [`EgressState`]).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Remembered {
    /// The name (lower-case, no trailing dot).
    pub name: String,
    /// The address it resolved to.
    pub addr: std::net::IpAddr,
    /// How long it stays remembered from when the state was saved.
    pub expires_in: std::time::Duration,
    /// How long before the state was saved it was last resolved or used.
    pub used_ago: std::time::Duration,
}

impl Remembered {
    /// `name` resolved to `addr`, remembered for `expires_in` more.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        addr: std::net::IpAddr,
        expires_in: std::time::Duration,
    ) -> Self {
        Self {
            name: name.into(),
            addr,
            expires_in,
            used_ago: std::time::Duration::ZERO,
        }
    }
}

/// Make the backend `state` names afresh (with what it remembered), for a
/// restored machine; `None` for one only its embedder can make.
#[must_use]
pub fn from_state(state: &EgressState) -> Option<Box<dyn Egress>> {
    let base: Option<Box<dyn Egress>> = match state.backend.as_deref() {
        #[cfg(not(target_arch = "wasm32"))]
        Some("host") => Some(Box::new(HostEgress)),
        #[cfg(feature = "tunnel")]
        Some("pktkit") => Some(crate::tunnel::Tunnel::new().egress()),
        _ => None,
    };
    let base = base?;
    let e: Box<dyn Egress> = match &state.allowlist {
        Some(list) => Box::new(list.wrap(base)),
        None => base,
    };
    e.load_state(state);
    Some(e)
}

/// A connection that was bridged to the host when the machine was
/// snapshotted: it can't move with the machine, so the restored guest finds
/// it reset (`ECONNRESET` once, then end of file; every send fails).
#[derive(Debug, Default)]
pub(crate) struct ResetConn {
    reported: bool,
}

impl HostConn for ResetConn {
    fn recv(&mut self, _: &mut [u8]) -> io::Result<usize> {
        if std::mem::replace(&mut self.reported, true) {
            Ok(0)
        } else {
            Err(io::ErrorKind::ConnectionReset.into())
        }
    }
    fn send(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::ErrorKind::ConnectionReset.into())
    }
    fn shutdown_write(&mut self) {}
    fn poll_readable(&mut self) -> bool {
        true
    }
    fn poll_connect(&mut self) -> io::Result<bool> {
        Err(io::ErrorKind::ConnectionReset.into())
    }
}

/// Whether egress refuses destination `ip` (`v6`: an IPv6 address, else
/// IPv4 in the first four bytes): anything that isn't a public unicast
/// address — loopback, unspecified, private (`10/8`, `172.16/12`,
/// `192.168/16`, `fc00::/7`), link-local (`169.254/16`, `fe80::/10`),
/// shared/CGNAT (`100.64/10`), benchmarking, multicast and reserved
/// ranges. An IPv6 address carrying an IPv4 one (IPv4-mapped, -compatible,
/// NAT64, 6to4, Teredo) is judged by that IPv4 address, or refused.
#[must_use]
pub fn refused(ip: [u8; 16], v6: bool) -> bool {
    if !v6 {
        return v4_refused([ip[0], ip[1], ip[2], ip[3]]);
    }
    let v4 = |at: usize| [ip[at], ip[at + 1], ip[at + 2], ip[at + 3]];
    match ip {
        // ::/96 (unspecified, loopback, the old IPv4-compatible form),
        // 64:ff9b:1::/48 (NAT64 local use), 2001::/32 (Teredo, which tunnels
        // to whatever its embedded addresses say).
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ..]
        | [0, 0x64, 0xff, 0x9b, 0, 1, ..]
        | [0x20, 0x01, 0, 0, ..] => true,
        // ::ffff:a.b.c.d (IPv4-mapped) and 64:ff9b::/96 (NAT64's well-known
        // prefix): the IPv4 address is the last four bytes.
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, ..]
        | [0, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0, ..] => v4_refused(v4(12)),
        // 2002::/16, 6to4: the IPv4 address follows the prefix.
        [0x20, 0x02, ..] => v4_refused(v4(2)),
        // fc00::/7 unique local, ff00::/8 multicast, fe80::/10 link-local and
        // fec0::/10 site-local.
        [a, b, ..] => a & 0xfe == 0xfc || a == 0xff || (a == 0xfe && b & 0x80 == 0x80),
    }
}

/// [`refused`] for an IPv4 address.
fn v4_refused(a: [u8; 4]) -> bool {
    let [a, b, c, _] = a;
    a == 0 // 0/8, "this network"
        || a == 10 // 10/8, private
        || a == 127 // 127/8, loopback
        || (a == 100 && b & 0xc0 == 64) // 100.64/10, shared (CGNAT)
        || (a == 169 && b == 254) // 169.254/16, link-local (cloud metadata)
        || (a == 172 && b & 0xf0 == 16) // 172.16/12, private
        || (a == 192 && b == 0 && c == 0) // 192.0.0/24, protocol assignments
        || (a == 192 && b == 168) // 192.168/16, private
        || (a == 198 && b & 0xfe == 18) // 198.18/15, benchmarking
        || a >= 224 // 224/4 multicast, 240/4 reserved, broadcast
}

/// The error a refused destination fails with: the guest sees `ENETUNREACH`.
fn refusal() -> io::Error {
    io::Error::new(
        io::ErrorKind::NetworkUnreachable,
        "nixvm egress reaches public addresses only",
    )
}

/// An [`Egress`] that refuses what [`refused`] names before its backend sees
/// it: how every backend is installed (see the [module docs](self)).
#[derive(Debug)]
pub struct Guarded(pub Box<dyn Egress>);

impl Egress for Guarded {
    #[cfg(any(unix, nixvm_linux))]
    fn adopt_tcp(
        &self,
        ip: [u8; 16],
        v6: bool,
        port: u16,
        saved: &TunnelTcpImage,
        stream: std::net::TcpStream,
    ) -> io::Result<Box<dyn HostConn>> {
        if refused(ip, v6) {
            return Err(refusal());
        }
        self.0.adopt_tcp(ip, v6, port, saved, stream)
    }
    #[cfg(any(unix, nixvm_linux))]
    fn adopt_udp(
        &self,
        v4: std::net::UdpSocket,
        v6: Option<std::net::UdpSocket>,
    ) -> io::Result<Box<dyn HostDgram>> {
        Ok(Box::new(GuardedDgram(self.0.adopt_udp(v4, v6)?)))
    }
    #[cfg(feature = "tunnel")]
    fn tunnel(&self) -> Option<crate::tunnel::Tunnel> {
        self.0.tunnel()
    }
    #[cfg(feature = "tunnel")]
    fn restore_tcp(
        &self,
        ip: [u8; 16],
        v6: bool,
        port: u16,
        saved: &TunnelTcpImage,
    ) -> io::Result<Box<dyn HostConn>> {
        if refused(ip, v6) {
            return Err(refusal());
        }
        self.0.restore_tcp(ip, v6, port, saved)
    }
    fn connect_tcp(&self, ip: [u8; 16], v6: bool, port: u16) -> io::Result<Box<dyn HostConn>> {
        if refused(ip, v6) {
            return Err(refusal());
        }
        self.0.connect_tcp(ip, v6, port)
    }

    fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
        Ok(Box::new(GuardedDgram(self.0.open_udp()?)))
    }

    fn open_icmp(&self, v6: bool) -> io::Result<Box<dyn HostDgram>> {
        Ok(Box::new(GuardedDgram(self.0.open_icmp(v6)?)))
    }

    fn link(&self) -> Option<Link> {
        self.0.link()
    }

    fn set_dns_servers(&self, servers: &[std::net::IpAddr]) {
        self.0.set_dns_servers(servers);
    }

    fn resolve(&self, name: &str, qtype: u16) -> Resolution {
        self.0.resolve(name, qtype)
    }

    fn udp_allowed(&self, ip: [u8; 16], v6: bool, port: u16) -> bool {
        self.0.udp_allowed(ip, v6, port)
    }

    fn save_state(&self) -> EgressState {
        self.0.save_state()
    }

    fn load_state(&self, state: &EgressState) {
        self.0.load_state(state);
    }
}

/// A [`HostDgram`] whose sends to a [`refused`] address fail.
#[derive(Debug)]
struct GuardedDgram(Box<dyn HostDgram>);

impl HostDgram for GuardedDgram {
    #[cfg(any(unix, nixvm_linux))]
    fn handoff_udp(&self) -> io::Result<(&std::net::UdpSocket, Option<&std::net::UdpSocket>)> {
        self.0.handoff_udp()
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    fn snapshot_udp(&self) -> Option<TunnelUdpImage> {
        self.0.snapshot_udp()
    }
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    fn restore_udp(&mut self, saved: &TunnelUdpImage) -> io::Result<()> {
        self.0.restore_udp(saved)
    }
    fn send_to(&mut self, buf: &[u8], ip: [u8; 16], v6: bool, port: u16) -> io::Result<usize> {
        if refused(ip, v6) {
            return Err(refusal());
        }
        self.0.send_to(buf, ip, v6, port)
    }

    fn recv_from(&mut self) -> io::Result<Option<Datagram>> {
        self.0.recv_from()
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::HostEgress;
#[cfg(any(unix, nixvm_linux))]
pub(crate) use native::accepted;

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::{ConnOption, Egress, HostConn, HostDgram, Link};
    use std::io::{self, Read, Write};
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream, UdpSocket};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, PoisonError};
    use std::time::{Duration, Instant};

    /// Native host egress via `std::net` — the real internet, for CLI/test
    /// runs. Off by default; opt in per [`super`]'s policy.
    #[derive(Debug, Default)]
    pub struct HostEgress;

    /// Build a `SocketAddr` from the guest's 16-byte IP + family + port.
    fn sockaddr(ip: [u8; 16], v6: bool, port: u16) -> SocketAddr {
        if v6 {
            SocketAddr::new(IpAddr::V6(Ipv6Addr::from(ip)), port)
        } else {
            let v4 = Ipv4Addr::new(ip[0], ip[1], ip[2], ip[3]);
            SocketAddr::new(IpAddr::V4(v4), port)
        }
    }

    /// Decompose a host `SocketAddr` back into the guest 16-byte-IP form.
    fn from_sockaddr(a: SocketAddr) -> ([u8; 16], bool, u16) {
        match a {
            SocketAddr::V4(v4) => {
                let mut ip = [0u8; 16];
                ip[0..4].copy_from_slice(&v4.ip().octets());
                (ip, false, v4.port())
            }
            SocketAddr::V6(v6) => (v6.ip().octets(), true, v6.port()),
        }
    }

    impl Egress for HostEgress {
        #[cfg(any(unix, nixvm_linux))]
        fn adopt_tcp(
            &self,
            _: [u8; 16],
            _: bool,
            _: u16,
            _: &super::TunnelTcpImage,
            stream: TcpStream,
        ) -> io::Result<Box<dyn HostConn>> {
            Ok(Box::new(TcpConn {
                state: ConnState::Up(stream),
                options: Vec::new(),
                shut_write: false,
            }))
        }

        #[cfg(any(unix, nixvm_linux))]
        fn adopt_udp(
            &self,
            v4: UdpSocket,
            v6: Option<UdpSocket>,
        ) -> io::Result<Box<dyn HostDgram>> {
            Ok(Box::new(UdpConn { v4, v6 }))
        }

        fn connect_tcp(&self, ip: [u8; 16], v6: bool, port: u16) -> io::Result<Box<dyn HostConn>> {
            // The handshake happens on a thread of its own and the connection
            // reports it through `poll_connect`: a blocking connect here froze
            // the whole VM — every guest task, timers included — for as long
            // as an address took to answer (up to the timeout, for one that
            // never does), which a client trying several addresses (bun) turned
            // into a hang.
            //
            // A thread outlives the guest socket it was for, until its
            // connect is done: how many there are at once is capped, so a
            // guest connecting nowhere in a loop can't pile up host threads.
            let addr = sockaddr(ip, v6, port);
            if host_own(addr.ip()) {
                return Err(own_refusal());
            }
            let slot = ConnectSlot::take(&CONNECTS, MAX_CONNECTS).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::ResourceBusy,
                    "too many host connects in flight",
                )
            })?;
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::Builder::new()
                .name("nixvm-connect".into())
                .spawn(move || {
                    let _slot = slot;
                    let _ = tx.send(TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT));
                })?;
            Ok(Box::new(TcpConn {
                state: ConnState::Connecting(rx),
                options: Vec::new(),
                shut_write: false,
            }))
        }

        fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
            Ok(Box::new(UdpConn {
                v4: udp_socket(false)?,
                v6: None,
            }))
        }

        /// A `tun0` with an address in each family the host can route. The
        /// guest needs an interface besides `lo`: programs that resolve only
        /// for the families an interface has (aria2's c-ares path, anything
        /// with `AI_ADDRCONFIG` done through `getifaddrs`) otherwise find none
        /// and fail every lookup. The addresses are nominal (host-bridged
        /// sockets report a wildcard local address): QEMU user networking's
        /// `10.0.2.15/24`, and a ULA for IPv6, which a guest's source address
        /// selection ranks below IPv4 for a global destination, as on a host
        /// whose IPv6 is local only.
        fn link(&self) -> Option<Link> {
            static LINK: std::sync::OnceLock<Option<Link>> = std::sync::OnceLock::new();
            *LINK.get_or_init(|| {
                let v4 = host_routes(false).then_some((GUEST_V4, 24));
                let v6 = host_routes(true).then_some((GUEST_V6, 64));
                (v4.is_some() || v6.is_some()).then_some(Link { mtu: 1500, v4, v6 })
            })
        }

        fn save_state(&self) -> super::EgressState {
            super::EgressState {
                backend: Some("host".into()),
                ..super::EgressState::default()
            }
        }
    }

    /// A connection a host listener accepted, as the connection a guest
    /// socket is bridged onto (`crate::kernel::Ingress::offer`): the
    /// stream, non-blocking.
    #[cfg(any(unix, nixvm_linux))]
    pub(crate) fn accepted(stream: TcpStream) -> io::Result<Box<dyn HostConn>> {
        stream.set_nonblocking(true)?;
        let _ = stream.set_nodelay(true);
        Ok(Box::new(TcpConn {
            state: ConnState::Up(stream),
            options: Vec::new(),
            shut_write: false,
        }))
    }

    /// The guest's nominal IPv4 address on `tun0` (see [`HostEgress::link`]).
    const GUEST_V4: [u8; 4] = [10, 0, 2, 15];
    /// The guest's nominal IPv6 address on `tun0`: `fd00:6e78::15`.
    const GUEST_V6: [u8; 16] = [0xfd, 0, 0x6e, 0x78, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x15];

    /// Whether the host has a route to the public internet in this family: a
    /// UDP `connect` only looks the route up, it sends nothing. For IPv6 the
    /// source address the host would use must be a global one too: a host
    /// whose only IPv6 is a unique-local (`fc00::/7`) or link-local address
    /// with a default route through it rarely reaches the internet that way
    /// (its own address selection ranks that pair below IPv4 for this reason),
    /// and a guest shown IPv6 on `tun0` there tries every AAAA address first,
    /// each connect hanging until it times out.
    fn host_routes(v6: bool) -> bool {
        let (bind, probe): (SocketAddr, SocketAddr) = if v6 {
            (
                (Ipv6Addr::UNSPECIFIED, 0).into(),
                (
                    Ipv6Addr::new(0x2001, 0x4860, 0x4860, 0, 0, 0, 0, 0x8888),
                    53,
                )
                    .into(),
            )
        } else {
            (
                (Ipv4Addr::UNSPECIFIED, 0).into(),
                (Ipv4Addr::new(8, 8, 8, 8), 53).into(),
            )
        };
        let Ok(sock) = UdpSocket::bind(bind) else {
            return false;
        };
        if sock.connect(probe).is_err() {
            return false;
        }
        match sock.local_addr() {
            Ok(SocketAddr::V6(a)) => global_v6(*a.ip()),
            Ok(SocketAddr::V4(_)) => !v6,
            Err(_) => false,
        }
    }

    /// Whether `a` is a global unicast IPv6 address (`2000::/3`): one the
    /// public internet routes back to.
    fn global_v6(a: Ipv6Addr) -> bool {
        a.segments()[0] & 0xe000 == 0x2000
    }

    /// How long a host connect may take before it fails: about what Linux's
    /// SYN retries add up to.
    const CONNECT_TIMEOUT: Duration = Duration::from_secs(75);

    /// How long the host's own addresses are taken as known before they are
    /// listed again.
    const OWN_FRESH: Duration = Duration::from_secs(2);

    /// The host's own public addresses, and when they were listed.
    static OWN: Mutex<Option<(Instant, Vec<IpAddr>)>> = Mutex::new(None);

    /// Whether `a` is one of this host's own public addresses (an
    /// IPv4-mapped one as its IPv4 address): one the guest must not reach
    /// through host sockets, which would be the host's own services on it,
    /// as its loopback would ([`super::refused`] takes care of every
    /// non-public address, but a host's public address is public). The
    /// list is the host interfaces' (`getifaddrs`, netlink on Linux),
    /// refreshed every [`OWN_FRESH`]; one that can't be listed counts as
    /// none.
    pub(super) fn host_own(a: IpAddr) -> bool {
        let a = match a {
            IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(a, IpAddr::V4),
            v4 @ IpAddr::V4(_) => v4,
        };
        let mut own = OWN.lock().unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        if own
            .as_ref()
            .is_none_or(|(at, _)| now.duration_since(*at) >= OWN_FRESH)
        {
            let listed = own_addresses();
            let keep = match (listed, own.take()) {
                (Some(list), _) => list,
                (None, old) => old.map(|(_, l)| l).unwrap_or_default(),
            };
            *own = Some((now, keep));
        }
        own.as_ref().is_some_and(|(_, list)| list.contains(&a))
    }

    /// Take `list` as the host's own public addresses, freshly listed.
    #[cfg(test)]
    pub(super) fn seed_own(list: Vec<IpAddr>) {
        let mut own = OWN.lock().unwrap_or_else(PoisonError::into_inner);
        *own = if list.is_empty() {
            None
        } else {
            Some((Instant::now(), list))
        };
    }

    /// The host interfaces' public addresses; `None` if they can't be listed.
    fn own_addresses() -> Option<Vec<IpAddr>> {
        for _ in 0..3 {
            let mut list = Vec::new();
            let r = oscall::net::interface_addrs(|i| {
                let a = i.addr();
                let public = match a {
                    IpAddr::V4(v4) => {
                        let mut ip = [0u8; 16];
                        ip[..4].copy_from_slice(&v4.octets());
                        !super::refused(ip, false)
                    }
                    IpAddr::V6(v6) => !super::refused(v6.octets(), true),
                };
                if public && !list.contains(&a) {
                    list.push(a);
                }
            });
            match r {
                Ok(()) => return Some(list),
                // The configuration changed while listed: again.
                Err(e) if e.kind() == oscall::ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
        None
    }

    /// The error a destination that is the host itself fails with: no
    /// route, as for [`super::refused`]'s.
    fn own_refusal() -> io::Error {
        io::Error::new(
            io::ErrorKind::NetworkUnreachable,
            "nixvm egress doesn't reach the host's own addresses",
        )
    }

    /// How many host connects may be in flight at once, process-wide (each
    /// has a thread of its own, see [`HostEgress::connect_tcp`]).
    const MAX_CONNECTS: usize = 256;

    /// Host connects in flight.
    static CONNECTS: AtomicUsize = AtomicUsize::new(0);

    /// One of at most `max` things in flight that `count` counts (a host
    /// connect: [`CONNECTS`], [`MAX_CONNECTS`]), given back when dropped
    /// (its thread ends, or never started).
    #[derive(Debug)]
    pub(super) struct ConnectSlot(&'static AtomicUsize);

    impl ConnectSlot {
        pub(super) fn take(count: &'static AtomicUsize, max: usize) -> Option<Self> {
            if count.fetch_add(1, Ordering::AcqRel) >= max {
                count.fetch_sub(1, Ordering::AcqRel);
                return None;
            }
            Some(Self(count))
        }
    }

    impl Drop for ConnectSlot {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// A host TCP connection: its handshake, on a helper thread, then the
    /// non-blocking stream.
    #[derive(Debug)]
    struct TcpConn {
        state: ConnState,
        /// Options set while still connecting, applied once it's up.
        options: Vec<ConnOption>,
        /// `shutdown(SHUT_WR)` while still connecting.
        shut_write: bool,
    }

    #[derive(Debug)]
    enum ConnState {
        Connecting(std::sync::mpsc::Receiver<io::Result<TcpStream>>),
        Up(TcpStream),
        /// The handshake failed; its error, until reported.
        Failed(Option<io::Error>),
    }

    fn apply_option(stream: &TcpStream, opt: ConnOption) {
        match opt {
            ConnOption::NoDelay(on) => {
                let _ = stream.set_nodelay(on);
            }
            #[cfg(any(unix, nixvm_linux))]
            other => super::sockopt::apply(stream, other),
            #[cfg(not(any(unix, nixvm_linux)))]
            _ => {}
        }
    }

    impl TcpConn {
        /// The stream, once the handshake is done.
        fn stream(&mut self) -> Option<&mut TcpStream> {
            if let ConnState::Connecting(rx) = &self.state {
                match rx.try_recv() {
                    Ok(Ok(stream)) => {
                        let _ = stream.set_nonblocking(true);
                        let _ = stream.set_nodelay(true);
                        for opt in self.options.drain(..) {
                            apply_option(&stream, opt);
                        }
                        if self.shut_write {
                            let _ = stream.shutdown(std::net::Shutdown::Write);
                        }
                        self.state = ConnState::Up(stream);
                    }
                    Ok(Err(e)) => self.state = ConnState::Failed(Some(e)),
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        self.state =
                            ConnState::Failed(Some(io::Error::other("connect thread died")));
                    }
                }
            }
            match &mut self.state {
                ConnState::Up(stream) => Some(stream),
                _ => None,
            }
        }

        fn not_up(&mut self) -> io::Error {
            match &mut self.state {
                ConnState::Failed(e) => e
                    .take()
                    .unwrap_or_else(|| io::Error::from(io::ErrorKind::NotConnected)),
                _ => io::Error::from(io::ErrorKind::WouldBlock),
            }
        }
    }

    impl HostConn for TcpConn {
        #[cfg(any(unix, nixvm_linux))]
        fn handoff_tcp(&self) -> io::Result<&TcpStream> {
            match &self.state {
                ConnState::Up(stream) => Ok(stream),
                _ => Err(io::ErrorKind::Unsupported.into()),
            }
        }
        #[cfg(any(unix, nixvm_linux))]
        fn snapshot_tcp(&self) -> io::Result<Option<super::TunnelTcpImage>> {
            Ok(Some(super::TunnelTcpImage::default()))
        }
        fn recv(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            match self.stream() {
                Some(s) => s.read(buf),
                None => Err(self.not_up()),
            }
        }
        fn send(&mut self, buf: &[u8]) -> io::Result<usize> {
            match self.stream() {
                Some(s) => s.write(buf),
                None => Err(self.not_up()),
            }
        }
        fn shutdown_write(&mut self) {
            match self.stream() {
                Some(s) => {
                    let _ = s.shutdown(std::net::Shutdown::Write);
                }
                None => self.shut_write = true,
            }
        }
        fn poll_connect(&mut self) -> io::Result<bool> {
            if self.stream().is_some() {
                return Ok(true);
            }
            match &mut self.state {
                ConnState::Connecting(_) => Ok(false),
                _ => Err(self.not_up()),
            }
        }
        fn set_option(&mut self, opt: ConnOption) {
            match self.stream() {
                Some(s) => apply_option(s, opt),
                None => self.options.push(opt),
            }
        }
        #[cfg(any(unix, nixvm_linux))]
        fn unsent(&mut self) -> Option<usize> {
            super::sockopt::unsent(self.stream()?)
        }
        fn poll_readable(&mut self) -> bool {
            // A non-blocking peek: any bytes (or a clean EOF, reported as
            // `Ok(0)`) means a subsequent recv won't block. `WouldBlock` means
            // nothing yet. Any other error also counts as "ready" so the guest
            // observes the error via recv rather than spinning — a failed
            // handshake too; one still in progress has nothing to read.
            let mut b = [0u8; 1];
            match self.stream() {
                Some(s) => match s.peek(&mut b) {
                    Ok(_) => true,
                    Err(e) => e.kind() != io::ErrorKind::WouldBlock,
                },
                None => matches!(self.state, ConnState::Failed(_)),
            }
        }
        fn readable_len(&mut self) -> usize {
            // Peek into a page-sized buffer for the queued byte count. Capped at
            // the buffer — enough to size a read; a client re-checks after
            // draining. `WouldBlock`/errors report 0 (nothing to read now).
            let mut b = [0u8; 4096];
            self.stream().map_or(0, |s| s.peek(&mut b).unwrap_or(0))
        }
    }

    /// A non-blocking host UDP socket of family `v6` on an ephemeral port.
    fn udp_socket(v6: bool) -> io::Result<UdpSocket> {
        let any: IpAddr = if v6 {
            Ipv6Addr::UNSPECIFIED.into()
        } else {
            Ipv4Addr::UNSPECIFIED.into()
        };
        let sock = UdpSocket::bind((any, 0))?;
        sock.set_nonblocking(true)?;
        Ok(sock)
    }

    /// A guest UDP socket's host side: an IPv4 socket, and an IPv6 one opened
    /// on the first datagram to an IPv6 address (an IPv4 socket can't send
    /// one: they were silently lost). An IPv4-mapped destination goes out over
    /// IPv4.
    #[derive(Debug)]
    struct UdpConn {
        v4: UdpSocket,
        v6: Option<UdpSocket>,
    }

    impl HostDgram for UdpConn {
        #[cfg(any(unix, nixvm_linux))]
        fn handoff_udp(&self) -> io::Result<(&UdpSocket, Option<&UdpSocket>)> {
            Ok((&self.v4, self.v6.as_ref()))
        }
        #[cfg(any(unix, nixvm_linux))]
        fn snapshot_udp(&self) -> Option<super::TunnelUdpImage> {
            Some(super::TunnelUdpImage::default())
        }
        #[cfg(any(unix, nixvm_linux))]
        fn restore_udp(&mut self, saved: &super::TunnelUdpImage) -> io::Result<()> {
            if !saved.peers.is_empty() {
                return Err(io::ErrorKind::InvalidData.into());
            }
            Ok(())
        }
        fn send_to(&mut self, buf: &[u8], ip: [u8; 16], v6: bool, port: u16) -> io::Result<usize> {
            let dest = match sockaddr(ip, v6, port) {
                SocketAddr::V6(a) => match a.ip().to_ipv4_mapped() {
                    Some(v4) => SocketAddr::new(v4.into(), port),
                    None => SocketAddr::V6(a),
                },
                a @ SocketAddr::V4(_) => a,
            };
            if host_own(dest.ip()) {
                return Err(own_refusal());
            }
            if dest.is_ipv4() {
                return self.v4.send_to(buf, dest);
            }
            if let Some(sock) = &self.v6 {
                return sock.send_to(buf, dest);
            }
            self.v6.insert(udp_socket(true)?).send_to(buf, dest)
        }
        fn recv_from(&mut self) -> io::Result<Option<([u8; 16], bool, u16, Vec<u8>)>> {
            let mut buf = vec![0u8; 65_536];
            for sock in std::iter::once(&self.v4).chain(self.v6.as_ref()) {
                match sock.recv_from(&mut buf) {
                    Ok((n, from)) => {
                        buf.truncate(n);
                        let (ip, v6, port) = from_sockaddr(from);
                        return Ok(Some((ip, v6, port, buf)));
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                    Err(e) => return Err(e),
                }
            }
            Ok(None)
        }
    }
}

/// Setting the options `std` has no call for on a host socket.
///
/// Through [`oscall`] where it reaches (Linux and the libc-free fullrust target
/// as raw system calls, macOS through libSystem, its `SO_NWRITE` as a raw
/// option). oscall doesn't run on the BSDs other than macOS: there every option
/// is a hand-declared libc function. Every call passes a live descriptor borrowed
/// from a `TcpStream`.
#[cfg(all(any(unix, nixvm_linux), not(target_arch = "wasm32")))]
mod sockopt {
    use super::ConnOption;
    use std::os::fd::AsFd;

    /// Set `opt` on `sock`. Failure is ignored: the guest's own view of the
    /// option is already recorded, and the connection works either way.
    #[cfg(any(target_os = "linux", nixvm_linux, target_os = "macos"))]
    pub(super) fn apply(sock: &impl AsFd, opt: ConnOption) {
        use oscall::net::{self, BorrowedSocket};
        use std::time::Duration;
        let s = BorrowedSocket::from(sock.as_fd());
        let secs = |v: u32| Duration::from_secs(v.into());
        let _ = match opt {
            ConnOption::NoDelay(_) => Ok(()),
            ConnOption::KeepAlive(on) => net::set_keepalive(&s, on),
            ConnOption::KeepIdle(v) => net::set_keepalive_idle(&s, secs(v)),
            ConnOption::KeepInterval(v) => net::set_keepalive_interval(&s, secs(v)),
            ConnOption::KeepCount(n) => net::set_keepalive_count(&s, n),
            // A zero linger: closing resets the connection.
            ConnOption::ResetOnClose(on) => net::set_linger(&s, on.then_some(Duration::ZERO)),
        };
    }

    /// Bytes sent on `sock` that the peer hasn't acknowledged yet (Linux's
    /// `SIOCOUTQ`, which counts the FIN too; the BSDs' `SO_NWRITE`).
    pub(super) fn unsent(sock: &impl AsFd) -> Option<usize> {
        #[cfg(any(target_os = "linux", nixvm_linux))]
        let n = {
            const SIOCOUTQ: std::ffi::c_ulong = 0x5411;
            let mut n: std::ffi::c_int = 0;
            // SAFETY: a live descriptor, and `SIOCOUTQ` writes one int to `n`.
            unsafe {
                oscall::io::unix::ioctl(
                    oscall::BorrowedHandle::from(sock.as_fd()),
                    SIOCOUTQ,
                    (&raw mut n).cast(),
                )
            }
            .map(|_| n)
        };
        #[cfg(target_os = "macos")]
        let n = {
            let mut n = [0u8; 4];
            // SAFETY: `SO_NWRITE` only writes an int to `n`.
            unsafe {
                oscall::net::unix::getsockopt(
                    &oscall::net::BorrowedSocket::from(sock.as_fd()),
                    0xffff, // SOL_SOCKET
                    0x1024, // SO_NWRITE
                    &mut n,
                )
            }
            .map(|_| std::ffi::c_int::from_ne_bytes(n))
        };
        #[cfg(not(any(target_os = "linux", nixvm_linux, target_os = "macos")))]
        let n = {
            let mut n = [0 as std::ffi::c_int];
            bsd::getsockopt(
                std::os::fd::AsRawFd::as_raw_fd(&sock.as_fd()),
                bsd::SOL_SOCKET,
                0x1024, // SO_NWRITE
                &mut n,
            )
            .map(|_| n[0])
        };
        n.ok().and_then(|n| usize::try_from(n).ok())
    }

    /// The libc calls for the BSDs other than macOS, where oscall doesn't run.
    #[cfg(not(any(target_os = "linux", nixvm_linux, target_os = "macos")))]
    mod bsd {
        use std::io;
        use std::os::fd::RawFd;
        use std::os::raw::{c_int, c_void};

        mod c {
            use std::os::raw::{c_int, c_void};
            unsafe extern "C" {
                pub fn setsockopt(
                    fd: c_int,
                    level: c_int,
                    name: c_int,
                    val: *const c_void,
                    len: u32,
                ) -> c_int;
                pub fn getsockopt(
                    fd: c_int,
                    level: c_int,
                    name: c_int,
                    val: *mut c_void,
                    len: *mut u32,
                ) -> c_int;
            }
        }

        pub(super) const SOL_SOCKET: c_int = 0xffff;
        pub(super) const SO_KEEPALIVE: c_int = 0x8;
        pub(super) const SO_LINGER: c_int = 0x80;
        pub(super) const IPPROTO_TCP: c_int = 6;
        pub(super) const TCP_KEEPIDLE: c_int = 0x100;
        pub(super) const TCP_KEEPINTVL: c_int = 0x200;
        pub(super) const TCP_KEEPCNT: c_int = 0x400;

        fn check(r: c_int) -> io::Result<()> {
            if r == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        }

        pub(super) fn setsockopt(
            fd: RawFd,
            level: c_int,
            name: c_int,
            val: &[c_int],
        ) -> io::Result<()> {
            let len = std::mem::size_of_val(val) as u32;
            // SAFETY: `val` points at `len` readable bytes.
            check(unsafe { c::setsockopt(fd, level, name, val.as_ptr().cast(), len) })
        }

        /// Fills `val` from the front; returns how many bytes were written.
        pub(super) fn getsockopt(
            fd: RawFd,
            level: c_int,
            name: c_int,
            val: &mut [c_int],
        ) -> io::Result<usize> {
            let mut len = std::mem::size_of_val(val) as u32;
            // SAFETY: `val` is `len` writable bytes.
            check(unsafe {
                c::getsockopt(
                    fd,
                    level,
                    name,
                    val.as_mut_ptr().cast::<c_void>(),
                    &raw mut len,
                )
            })?;
            Ok(len as usize)
        }
    }

    /// Set `opt` on `sock` (the BSDs other than macOS). Failure is ignored, as
    /// above.
    #[cfg(not(any(target_os = "linux", nixvm_linux, target_os = "macos")))]
    pub(super) fn apply(sock: &impl AsFd, opt: ConnOption) {
        use bsd::{
            IPPROTO_TCP, SO_KEEPALIVE, SO_LINGER, SOL_SOCKET, TCP_KEEPCNT, TCP_KEEPIDLE,
            TCP_KEEPINTVL,
        };
        use std::os::raw::c_int;
        let int = |v: u32| c_int::try_from(v).unwrap_or(c_int::MAX);
        let set = |level, name, val: &[c_int]| {
            let fd = std::os::fd::AsRawFd::as_raw_fd(&sock.as_fd());
            let _ = bsd::setsockopt(fd, level, name, val);
        };
        match opt {
            ConnOption::NoDelay(_) => {}
            ConnOption::KeepAlive(on) => set(SOL_SOCKET, SO_KEEPALIVE, &[c_int::from(on)]),
            ConnOption::KeepIdle(s) => set(IPPROTO_TCP, TCP_KEEPIDLE, &[int(s)]),
            ConnOption::KeepInterval(s) => set(IPPROTO_TCP, TCP_KEEPINTVL, &[int(s)]),
            ConnOption::KeepCount(n) => set(IPPROTO_TCP, TCP_KEEPCNT, &[int(n)]),
            // struct linger { int l_onoff; int l_linger; }
            ConnOption::ResetOnClose(on) => set(SOL_SOCKET, SO_LINGER, &[c_int::from(on), 0]),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{ConnOption, apply};
        use std::net::{TcpListener, TcpStream};

        #[cfg(any(target_os = "linux", nixvm_linux, target_os = "macos"))]
        #[test]
        fn options_reach_the_host_socket() {
            use oscall::net::{self, BorrowedSocket};
            use std::os::fd::AsFd;
            use std::time::Duration;
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let s = TcpStream::connect(l.local_addr().unwrap()).unwrap();
            let b = BorrowedSocket::from(s.as_fd());
            apply(&s, ConnOption::KeepAlive(true));
            assert!(net::keepalive(&b).unwrap());
            apply(&s, ConnOption::KeepIdle(42));
            assert_eq!(net::keepalive_idle(&b).unwrap(), Duration::from_secs(42));
            apply(&s, ConnOption::KeepInterval(7));
            assert_eq!(net::keepalive_interval(&b).unwrap(), Duration::from_secs(7));
            apply(&s, ConnOption::KeepCount(3));
            assert_eq!(net::keepalive_count(&b).unwrap(), 3);
            apply(&s, ConnOption::ResetOnClose(true));
            assert_eq!(net::linger(&b).unwrap(), Some(Duration::ZERO));
            apply(&s, ConnOption::ResetOnClose(false));
            assert_eq!(net::linger(&b).unwrap(), None);
        }

        #[test]
        fn unsent_counts_what_the_peer_has_not_acknowledged() {
            use std::io::Write;
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut s = TcpStream::connect(l.local_addr().unwrap()).unwrap();
            let (mut peer, _) = l.accept().unwrap();
            assert_eq!(super::unsent(&s), Some(0));
            // The peer never reads: once its window is full, sent bytes stay
            // unacknowledged.
            s.set_nonblocking(true).unwrap();
            let chunk = vec![7u8; 65536];
            while s.write(&chunk).is_ok() {}
            assert!(super::unsent(&s).unwrap() > 0);
            // Reading it all lets the rest be acknowledged.
            peer.set_nonblocking(true).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let mut buf = vec![0u8; 1 << 20];
            while super::unsent(&s) != Some(0) {
                assert!(std::time::Instant::now() < deadline, "never drained");
                let _ = std::io::Read::read(&mut peer, &mut buf);
            }
        }
    }
}

#[cfg(all(test, any(unix, nixvm_linux), not(target_arch = "wasm32")))]
mod connect_tests {
    use super::native::{ConnectSlot, host_own};
    use super::{Egress, HostEgress};
    use std::net::{IpAddr, TcpListener};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// The host's own public addresses, if it has any, are never reached:
    /// they are its own services, as loopback is.
    #[test]
    fn the_hosts_own_public_addresses_are_unreachable() {
        let mut own = Vec::new();
        oscall::net::interface_addrs(|i| own.push(i.addr())).unwrap();
        for a in own {
            let public = match a {
                IpAddr::V4(v4) => {
                    let mut ip = [0u8; 16];
                    ip[..4].copy_from_slice(&v4.octets());
                    !super::refused(ip, false)
                }
                IpAddr::V6(v6) => !super::refused(v6.octets(), true),
            };
            assert_eq!(host_own(a), public, "{a}");
            if !public {
                continue;
            }
            let (ip, v6) = match a {
                IpAddr::V4(v4) => {
                    let mut ip = [0u8; 16];
                    ip[..4].copy_from_slice(&v4.octets());
                    (ip, false)
                }
                IpAddr::V6(v6) => (v6.octets(), true),
            };
            let e = HostEgress.connect_tcp(ip, v6, 80).unwrap_err();
            assert_eq!(e.kind(), std::io::ErrorKind::NetworkUnreachable);
            let mut d = HostEgress.open_udp().unwrap();
            let e = d.send_to(b"x", ip, v6, 53).unwrap_err();
            assert_eq!(e.kind(), std::io::ErrorKind::NetworkUnreachable);
        }
        // Somewhere public that no host here has.
        assert!(!host_own(IpAddr::from([192, 0, 2, 1])));
        // As if the host had a public address (TEST-NET-1's .77, which no
        // other test uses): refused, IPv4-mapped too, until listed again.
        super::native::seed_own(vec![IpAddr::from([192, 0, 2, 77])]);
        let mut ip = [0u8; 16];
        ip[..4].copy_from_slice(&[192, 0, 2, 77]);
        let e = HostEgress.connect_tcp(ip, false, 80).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::NetworkUnreachable);
        let mut mapped = [0u8; 16];
        mapped[10..12].copy_from_slice(&[0xff, 0xff]);
        mapped[12..].copy_from_slice(&[192, 0, 2, 77]);
        let e = HostEgress.connect_tcp(mapped, true, 80).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::NetworkUnreachable);
        let mut d = HostEgress.open_udp().unwrap();
        let e = d.send_to(b"x", ip, false, 53).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::NetworkUnreachable);
        super::native::seed_own(Vec::new());
    }

    /// Connects in flight are capped, and each gives its place back when
    /// its thread is done.
    #[test]
    fn host_connects_in_flight_are_capped() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let mut held: Vec<ConnectSlot> = (0..4)
            .map(|_| ConnectSlot::take(&COUNT, 4).unwrap())
            .collect();
        assert!(ConnectSlot::take(&COUNT, 4).is_none(), "full");
        assert_eq!(COUNT.load(Ordering::Acquire), 4);
        held.pop();
        let again = ConnectSlot::take(&COUNT, 4);
        assert!(again.is_some(), "a place given back is taken again");
        assert!(ConnectSlot::take(&COUNT, 4).is_none());
    }

    /// A host connect returns at once and finishes in the background: a
    /// blocking one froze the whole VM, every guest task's timers included,
    /// for as long as the address took to answer.
    #[test]
    fn a_host_connect_never_blocks_the_vm() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut ip = [0u8; 16];
        ip[..4].copy_from_slice(&[127, 0, 0, 1]);
        let port = l.local_addr().unwrap().port();
        let mut c = HostEgress.connect_tcp(ip, false, port).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !c.poll_connect().unwrap() {
            assert!(Instant::now() < deadline, "the connect never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        let (mut peer, _) = l.accept().unwrap();
        assert_eq!(c.send(b"hi").unwrap(), 2);
        let mut b = [0u8; 2];
        std::io::Read::read_exact(&mut peer, &mut b).unwrap();
        assert_eq!(&b, b"hi");

        // An address that never answers (TEST-NET-1, RFC 5737): the call
        // still comes straight back, the handshake pending (or refused by the
        // host's routing at once).
        let started = Instant::now();
        let mut ip = [0u8; 16];
        ip[..4].copy_from_slice(&[192, 0, 2, 1]);
        if let Ok(mut c) = HostEgress.connect_tcp(ip, false, 9) {
            let pending = c.poll_connect();
            assert!(!matches!(pending, Ok(true)), "connected to a black hole?");
        }
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "connect blocked"
        );
    }

    /// A connection to an IPv6 address is made over IPv6 (#29). Skipped on a
    /// host without IPv6 loopback.
    #[test]
    fn a_host_connect_reaches_ipv6() {
        let Ok(l) = TcpListener::bind("[::1]:0") else {
            eprintln!("skipping: no IPv6 loopback");
            return;
        };
        let ip = std::net::Ipv6Addr::LOCALHOST.octets();
        let port = l.local_addr().unwrap().port();
        let mut c = HostEgress.connect_tcp(ip, true, port).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !c.poll_connect().unwrap() {
            assert!(Instant::now() < deadline, "the connect never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        let (mut peer, from) = l.accept().unwrap();
        assert!(from.is_ipv6());
        assert_eq!(c.send(b"v6").unwrap(), 2);
        let mut b = [0u8; 2];
        std::io::Read::read_exact(&mut peer, &mut b).unwrap();
        assert_eq!(&b, b"v6");
    }

    /// A host UDP socket carries IPv6 datagrams as well as IPv4 ones (an IPv4
    /// socket alone dropped them), and answers from either come back. Skipped
    /// on a host without IPv6 loopback.
    #[test]
    fn host_udp_carries_both_families() {
        use std::net::UdpSocket;
        let mut d = HostEgress.open_udp().unwrap();
        let v4 = UdpSocket::bind("127.0.0.1:0").unwrap();
        let mut ip = [0u8; 16];
        ip[..4].copy_from_slice(&[127, 0, 0, 1]);
        assert_eq!(
            d.send_to(b"four", ip, false, v4.local_addr().unwrap().port())
                .unwrap(),
            4
        );
        let mut b = [0u8; 16];
        let (n, from) = v4.recv_from(&mut b).unwrap();
        assert_eq!(&b[..n], b"four");
        v4.send_to(b"back4", from).unwrap();
        let Ok(v6) = UdpSocket::bind("[::1]:0") else {
            eprintln!("skipping the IPv6 half: no IPv6 loopback");
            return;
        };
        let ip = std::net::Ipv6Addr::LOCALHOST.octets();
        assert_eq!(
            d.send_to(b"six", ip, true, v6.local_addr().unwrap().port())
                .unwrap(),
            3
        );
        let (n, from) = v6.recv_from(&mut b).unwrap();
        assert_eq!(&b[..n], b"six");
        v6.send_to(b"back6", from).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut got = Vec::new();
        while got.len() < 2 {
            assert!(Instant::now() < deadline, "replies lost: {got:?}");
            match d.recv_from().unwrap() {
                Some((_, v6, _, data)) => got.push((v6, data)),
                None => std::thread::sleep(Duration::from_millis(1)),
            }
        }
        got.sort();
        assert_eq!(got, [(false, b"back4".to_vec()), (true, b"back6".to_vec())]);
    }

    /// Two datagrams in flight to one server, in each family, leave from one
    /// host port and both replies come back, in order (#28: glibc's resolver
    /// sends a lookup's A and AAAA queries back to back). The IPv6 half is
    /// skipped on a host without IPv6 loopback.
    #[test]
    fn host_udp_keeps_two_replies_in_flight() {
        use std::net::{SocketAddr, UdpSocket};
        let mut d = HostEgress.open_udp().unwrap();
        for server in ["127.0.0.1:0", "[::1]:0"] {
            let Ok(server) = UdpSocket::bind(server) else {
                eprintln!("skipping the IPv6 half: no IPv6 loopback");
                continue;
            };
            let at = server.local_addr().unwrap();
            let (ip, v6) = match at {
                SocketAddr::V4(a) => {
                    let mut ip = [0u8; 16];
                    ip[..4].copy_from_slice(&a.ip().octets());
                    (ip, false)
                }
                SocketAddr::V6(a) => (a.ip().octets(), true),
            };
            for q in [&b"query A"[..], b"query AAAA"] {
                assert_eq!(d.send_to(q, ip, v6, at.port()).unwrap(), q.len());
            }
            let mut b = [0u8; 64];
            let mut sources = Vec::new();
            for _ in 0..2 {
                let (n, from) = server.recv_from(&mut b).unwrap();
                sources.push(from);
                server.send_to(&[b"re: ", &b[..n]].concat(), from).unwrap();
            }
            assert_eq!(sources[0], sources[1], "one host port for both");
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut got = Vec::new();
            while got.len() < 2 {
                assert!(Instant::now() < deadline, "replies lost: {got:?}");
                match d.recv_from().unwrap() {
                    Some((from, from_v6, port, data)) => {
                        assert_eq!((from, from_v6, port), (ip, v6, at.port()));
                        got.push(data);
                    }
                    None => std::thread::sleep(Duration::from_millis(1)),
                }
            }
            assert_eq!(got, [&b"re: query A"[..], b"re: query AAAA"]);
        }
    }
}

#[cfg(test)]
mod policy_tests {
    use super::refused;

    fn v4(a: [u8; 4]) -> bool {
        let mut ip = [0u8; 16];
        ip[..4].copy_from_slice(&a);
        refused(ip, false)
    }

    fn v6(s: &str) -> bool {
        refused(s.parse::<std::net::Ipv6Addr>().unwrap().octets(), true)
    }

    #[test]
    fn public_addresses_pass() {
        for a in [
            [1, 1, 1, 1],
            [8, 8, 8, 8],
            [93, 184, 216, 34],
            [100, 128, 0, 1],
        ] {
            assert!(!v4(a), "{a:?}");
        }
        for s in [
            "2606:4700:4700::1111",
            "2001:4860:4860::8888",
            "::ffff:8.8.8.8",
        ] {
            assert!(!v6(s), "{s}");
        }
    }

    #[test]
    fn loopback_private_link_local_and_reserved_are_refused() {
        for a in [
            [127, 0, 0, 1],
            [0, 0, 0, 0],
            [10, 1, 2, 3],
            [172, 16, 0, 1],
            [172, 31, 255, 255],
            [192, 168, 1, 1],
            [169, 254, 169, 254],
            [100, 64, 0, 1],
            [198, 18, 0, 1],
            [192, 0, 0, 1],
            [224, 0, 0, 251],
            [255, 255, 255, 255],
        ] {
            assert!(v4(a), "{a:?}");
        }
        for s in [
            "::",
            "::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "::ffff:169.254.169.254",
            "::127.0.0.1",
            "64:ff9b::a00:1",
            "64:ff9b:1::1",
            "2002:c0a8:101::1",
            "2001:0:4136:e378::1",
            "fd00::1",
            "fc00::1",
            "fe80::1",
            "fec0::1",
            "ff02::1",
        ] {
            assert!(v6(s), "{s}");
        }
        // Edges of the ranges stay public.
        assert!(!v4([172, 32, 0, 1]));
        assert!(!v4([100, 63, 255, 255]));
        assert!(!v4([169, 255, 0, 1]));
    }
}
