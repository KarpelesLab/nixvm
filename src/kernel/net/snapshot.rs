//! The socket table in a snapshot (docs/snapshot.md, area network): taken
//! with the machine stopped, and put into a restored machine's empty table.
//!
//! Sockets inside the machine are saved whole — listeners with the
//! connections waiting to be accepted, connections with what's queued each
//! way and how each end was shut, datagram sockets with their queues and
//! the sources, options, netlink replies not read yet. Slots keep their
//! numbers, so descriptors, backlogs and routing keys need no renumbering.
//!
//! For a local update, the handoff channel carries native socket descriptors.
//! The image stores filter state and leaves the OS queues untouched.
//!
//! A portable snapshot cannot carry those descriptors. A host TCP
//! connection is restored **reset**: what had arrived and the guest hadn't
//! read stays readable first (it is pulled off the host connection when the
//! snapshot is taken), then the guest's next call fails with `ECONNRESET`
//! and `poll` says `POLLERR|POLLHUP`: never a silent hang. A UDP or ICMP
//! socket that had a host socket gets a new one (on whatever host port the
//! host gives it; datagrams in flight are lost, as UDP allows). The egress
//! backend is saved as what it is (nixvm's host network, an allowlist over
//! it and the addresses its allowed names resolved to) and made again on
//! restore; an embedder's own backend must be handed to the restore.
//! A pktkit tunnel is different. Its TCP state, UDP peers and undelivered
//! packets belong to the VM and resume on the restored link.
//!
//! `AF_UNIX` sockets (area ipc) are in the same table, with what only they
//! have: `SCM_RIGHTS` descriptors in flight (encoded and decoded by the
//! caller, with the rest of the machine's descriptors, as they reference
//! open file descriptions like any other), credentials, seqpacket message
//! boundaries, names. A routing key that names a file is kept as the file's
//! path and made again on restore. In-flight descriptors and the processes
//! credentials name are put back once the restored machine has its
//! descriptor tables and tasks ([`Net::load_unix`]).

#[cfg(any(unix, nixvm_linux))]
mod handoff;

use std::collections::{BTreeMap, VecDeque};
use std::net::IpAddr;
use std::time::Duration;

use super::{
    Addr, Datagram, Dgram, HostSock, Icmp, InetAddr, Kind, Net, Netlink, Pair, Sock, SockOpts,
    Ucred,
};
use crate::kernel::egress::{self, Egress, EgressState, Remembered};
use crate::kernel::{Fd, GroupLife};
use crate::snapshot::SnapshotError;
use crate::snapshot::image as img;
use crate::snapshot::rec::Bytes;

/// How much a host connection's unread data a snapshot pulls off it at most
/// (the rest is lost with the reset).
const MAX_UNREAD: usize = 4 << 20;

fn inet_image(a: InetAddr) -> img::InetImage {
    img::InetImage {
        v6: a.v6,
        port: a.port,
        ip: Bytes(a.ip.to_vec()),
    }
}

fn inet_of(i: &img::InetImage) -> Result<InetAddr, String> {
    let ip: [u8; 16] =
        i.ip.0
            .as_slice()
            .try_into()
            .map_err(|_| "an address of the wrong length".to_string())?;
    Ok(InetAddr {
        v6: i.v6,
        port: i.port,
        ip,
    })
}

fn addr_image(a: &Addr) -> img::AddrImage {
    match a {
        Addr::Unix(n) => img::AddrImage {
            unix: Some(n.clone()),
            inet: None,
        },
        Addr::Inet(i) => img::AddrImage {
            unix: None,
            inet: Some(inet_image(*i)),
        },
    }
}

fn addr_of(a: &img::AddrImage) -> Result<Addr, String> {
    match (&a.unix, &a.inet) {
        (Some(n), None) => Ok(Addr::Unix(n.clone())),
        (None, Some(i)) => Ok(Addr::Inet(inet_of(i)?)),
        _ => Err("an address that's neither unix nor inet".into()),
    }
}

fn cred_image(c: &Ucred) -> img::CredImage {
    img::CredImage {
        pid: c.pid,
        uid: c.uid,
        gid: c.gid,
        has_process: c.life.is_some(),
    }
}

/// Peer credentials as they were, before the restored machine has its
/// tasks ([`Net::load_unix`] links them to the process they name).
fn cred_of(c: &img::CredImage) -> Ucred {
    Ucred {
        pid: c.pid,
        uid: c.uid,
        gid: c.gid,
        life: None,
    }
}

fn pair_of<T: Clone + Default>(v: &[T]) -> [T; 2] {
    [
        v.first().cloned().unwrap_or_default(),
        v.get(1).cloned().unwrap_or_default(),
    ]
}

fn opts_image(o: &SockOpts) -> img::SockOptsImage {
    img::SockOptsImage {
        reuseaddr: o.reuseaddr,
        reuseport: o.reuseport,
        keepalive: o.keepalive,
        broadcast: o.broadcast,
        nodelay: o.nodelay,
        v6only: o.v6only,
        linger_on: o.linger_on,
        linger_secs: o.linger_secs,
        rcvtimeo: Bytes(o.rcvtimeo.to_vec()),
        sndtimeo: Bytes(o.sndtimeo.to_vec()),
        rcvbuf: o.rcvbuf,
        sndbuf: o.sndbuf,
        tos: o.tos,
        error: o.error,
        extra: o
            .extra
            .iter()
            .map(|(&(l, n), v)| (vec![l, n], Bytes(v.clone())))
            .collect(),
    }
}

fn opts_of(o: &img::SockOptsImage) -> SockOpts {
    let timeval = |b: &Bytes| {
        let mut t = [0u8; 16];
        let n = b.0.len().min(16);
        t[..n].copy_from_slice(&b.0[..n]);
        t
    };
    SockOpts {
        reuseaddr: o.reuseaddr,
        reuseport: o.reuseport,
        keepalive: o.keepalive,
        broadcast: o.broadcast,
        nodelay: o.nodelay,
        v6only: o.v6only,
        linger_on: o.linger_on,
        linger_secs: o.linger_secs,
        rcvtimeo: timeval(&o.rcvtimeo),
        sndtimeo: timeval(&o.sndtimeo),
        rcvbuf: o.rcvbuf,
        sndbuf: o.sndbuf,
        tos: o.tos,
        error: o.error,
        extra: o
            .extra
            .iter()
            .filter_map(|(k, v)| match k[..] {
                [l, n] => Some(((l, n), v.0.clone())),
                _ => None,
            })
            .collect(),
    }
}

/// What a snapshot keeps of an egress backend.
fn egress_image(s: &EgressState) -> img::EgressImage {
    img::EgressImage {
        backend: s.backend.clone().unwrap_or_default(),
        allowlist: s
            .allowlist
            .as_ref()
            .map(|l| (l.patterns(), l.allows_by_address())),
        remembered: s
            .remembered
            .iter()
            .map(|r| img::RememberedImage {
                name: r.name.clone(),
                addr: Bytes(match r.addr {
                    IpAddr::V4(a) => a.octets().to_vec(),
                    IpAddr::V6(a) => a.octets().to_vec(),
                }),
                expires_in_ns: r.expires_in.as_nanos() as u64,
                used_ago_ns: r.used_ago.as_nanos() as u64,
            })
            .collect(),
    }
}

/// The egress backend a snapshot describes.
///
/// # Errors
/// An allowlist pattern this nixvm doesn't take.
pub(crate) fn egress_state(i: &img::EgressImage) -> Result<EgressState, String> {
    let mut s = EgressState {
        backend: (!i.backend.is_empty()).then(|| i.backend.clone()),
        ..EgressState::default()
    };
    if let Some((patterns, by_address)) = &i.allowlist {
        let mut list = egress::NameAllowlist::new();
        for p in patterns {
            list = list.allow(p).map_err(|e| e.to_string())?;
        }
        s.allowlist = Some(list.allow_by_address(*by_address));
    }
    for r in &i.remembered {
        let addr = match r.addr.0.len() {
            4 => IpAddr::from(<[u8; 4]>::try_from(&r.addr.0[..]).expect("4 bytes")),
            16 => IpAddr::from(<[u8; 16]>::try_from(&r.addr.0[..]).expect("16 bytes")),
            _ => continue,
        };
        let mut m = Remembered::new(r.name.clone(), addr, Duration::from_nanos(r.expires_in_ns));
        m.used_ago = Duration::from_nanos(r.used_ago_ns);
        s.remembered.push(m);
    }
    Ok(s)
}

/// Whether slot `s` is a socket that's gone: nothing refers to it any more.
fn is_gone(s: &Sock) -> bool {
    match &s.kind {
        Kind::Idle { bound: None } => s.refs == 0,
        Kind::Pair(p) => p.refs == [0, 0] && s.inflight == [0, 0],
        _ => false,
    }
}

impl Net {
    /// Descriptors in transit pin their namespaces until the receiving
    /// process gets the message, even if the sender has already exited.
    pub(crate) fn visit_queued_fds(&self, mut visit: impl FnMut(&Fd)) {
        for socket in &self.socks {
            match &socket.kind {
                Kind::Pair(pair) => {
                    for (_, fds) in pair.scm.iter().flatten() {
                        fds.iter().for_each(&mut visit);
                    }
                }
                Kind::Dgram(dgram) => {
                    for message in &dgram.queue {
                        message.fds.iter().for_each(&mut visit);
                    }
                }
                _ => {}
            }
        }
    }

    #[cfg(feature = "tunnel")]
    fn tunnel(&self) -> Option<crate::tunnel::Tunnel> {
        self.egress.as_ref()?.tunnel()
    }

    /// What in the socket table a snapshot can't hold yet, if anything.
    pub(in crate::kernel) fn snapshot_blocker(&self) -> Option<String> {
        if !self.pending_put.is_empty() || !self.orphans.is_empty() || self.gc_wanted {
            return Some("sockets being released".into());
        }
        self.ingress.snapshot_blocker()
    }

    /// The socket table and network state, for a snapshot (the machine is
    /// stopped). What host connections had received and the guest hadn't
    /// read is pulled off them now — the guest finds it there to read first
    /// either way, here or in a restored machine. `unix_key` says how an
    /// `AF_UNIX` routing key is found again; `enc` encodes a descriptor in
    /// flight.
    ///
    /// # Errors
    /// A descriptor in flight that can't be encoded.
    pub(in crate::kernel) fn snapshot_image(
        &mut self,
        unix_key: &mut dyn FnMut(&str, Option<&str>) -> img::UnixKeyImage,
        enc: &mut dyn FnMut(&Fd) -> Result<img::FdImage, SnapshotError>,
        handoff: bool,
    ) -> Result<img::NetImage, SnapshotError> {
        #[cfg(feature = "tunnel")]
        if let Some(tunnel) = self.tunnel() {
            return tunnel.paused(|| self.snapshot_body(unix_key, enc, handoff))?;
        }
        self.snapshot_body(unix_key, enc, handoff)
    }

    fn snapshot_body(
        &mut self,
        unix_key: &mut dyn FnMut(&str, Option<&str>) -> img::UnixKeyImage,
        enc: &mut dyn FnMut(&Fd) -> Result<img::FdImage, SnapshotError>,
        handoff: bool,
    ) -> Result<img::NetImage, SnapshotError> {
        #[cfg(feature = "tunnel")]
        let pktkit = self.tunnel().is_some();
        #[cfg(any(unix, nixvm_linux))]
        let native = handoff
            && self
                .egress
                .as_ref()
                .is_some_and(|e| e.save_state().backend.as_deref() == Some("host"));
        let mut socks = Vec::with_capacity(self.socks.len());
        let mut unix_keys = BTreeMap::new();
        for s in &mut self.socks {
            if is_gone(s) {
                socks.push(None);
                continue;
            }
            let mut i = img::SockImage {
                domain: s.domain,
                netns: s.netns,
                nonblock: s.nonblock,
                opts: opts_image(&s.opts),
                refs: s.refs as u64,
                edge_seq: s.edge_seq,
                last_event: s.last_event,
                seqpacket: s.seqpacket,
                inflight: s.inflight.iter().map(|&n| n as u64).collect(),
                unix_name: s.unix_name.clone(),
                unix_bound_key: s.unix_bound_key.clone(),
                rights_off: s.rights_off.to_vec(),
                ..img::SockImage::default()
            };
            if let Some(k) = &s.unix_bound_key {
                let file = s.unix_file.as_deref();
                let key = unix_keys.entry(k.clone());
                key.or_insert_with(|| unix_key(k, file));
            }
            let kind = match &mut s.kind {
                Kind::Idle { bound } => {
                    i.addr = bound.as_ref().map(addr_image);
                    "idle"
                }
                Kind::Listener {
                    addr,
                    backlog,
                    cred,
                } => {
                    i.addr = addr.as_ref().map(addr_image);
                    i.backlog = backlog.iter().map(|&b| b as u64).collect();
                    i.cred = Some(cred_image(cred));
                    "listener"
                }
                Kind::Pair(p) => {
                    i.pair = Some(img::PairImage {
                        to: p
                            .to
                            .iter()
                            .map(|q| Bytes(q.iter().copied().collect()))
                            .collect(),
                        refs: p.refs.iter().map(|&r| r as u64).collect(),
                        shut_wr: p.shut_wr.to_vec(),
                        shut_rd: p.shut_rd.to_vec(),
                        nonblock: p.nonblock.to_vec(),
                        addrs: p.addrs.iter().map(|a| a.map(inet_image)).collect(),
                        v6_view: p.v6_view.to_vec(),
                        accepting_netns: p.accepting_netns,
                        connect_pending: p.connect_pending.to_vec(),
                        cred: p.cred.iter().map(cred_image).collect(),
                        sender: p.sender.iter().map(cred_image).collect(),
                        scm: p
                            .scm
                            .iter()
                            .map(|q| {
                                q.iter()
                                    .map(|(pos, fds)| {
                                        let fds =
                                            fds.iter().map(&mut *enc).collect::<Result<_, _>>()?;
                                        Ok((*pos as u64, fds))
                                    })
                                    .collect::<Result<_, SnapshotError>>()
                            })
                            .collect::<Result<_, _>>()?,
                        msgs: p.msgs.as_ref().map(|m| {
                            m.iter()
                                .map(|q| q.iter().map(|&(l, f)| (l as u64, f)).collect())
                                .collect()
                        }),
                    });
                    "pair"
                }
                Kind::Dgram(d) => {
                    #[cfg(any(unix, nixvm_linux))]
                    let transfer = if native && d.host.is_some() {
                        Some(handoff::udp_image(d)?)
                    } else {
                        None
                    };
                    #[cfg(not(any(unix, nixvm_linux)))]
                    let transfer = None;
                    if transfer.is_none() {
                        drain_host_dgram(d);
                    }
                    i.dgram = Some(img::DgramImage {
                        local: d.local.map(inet_image),
                        peer: d.peer.map(inet_image),
                        queue: d
                            .queue
                            .iter()
                            .map(|q| {
                                Ok(img::DatagramImage {
                                    from: addr_image(&q.from),
                                    payload: Bytes(q.payload.clone()),
                                    fds: q.fds.iter().map(&mut *enc).collect::<Result<_, _>>()?,
                                    cred: q.cred.as_ref().map(cred_image),
                                })
                            })
                            .collect::<Result<_, SnapshotError>>()?,
                        queued_bytes: d.queued_bytes as u64,
                        host: d.host.is_some(),
                        handoff: transfer,
                        #[cfg(feature = "tunnel")]
                        tunnel: d
                            .host
                            .as_ref()
                            .filter(|_| pktkit)
                            .and_then(|h| h.snapshot_udp()),
                        #[cfg(not(feature = "tunnel"))]
                        tunnel: None,
                        icmp: d.icmp.map(|c| (c.raw, c.ident)),
                        groups: d.groups.iter().copied().map(inet_image).collect(),
                        pair_peer: d.pair_peer.map(|p| p as u64),
                        peer_cred: d.peer_cred.as_ref().map(cred_image),
                    });
                    "dgram"
                }
                Kind::Netlink(n) => {
                    i.netlink = Some(img::NetlinkImage {
                        pid: n.pid,
                        sotype: n.sotype,
                        protocol: n.protocol,
                        queue: n.queue.iter().map(|m| Bytes(m.clone())).collect(),
                    });
                    "netlink"
                }
                Kind::Host(h) => {
                    #[cfg(feature = "tunnel")]
                    let tunnel = if pktkit {
                        h.conn.snapshot_tcp().map_err(|e| {
                            if e.kind() == std::io::ErrorKind::WouldBlock {
                                SnapshotError::Busy(e.to_string())
                            } else {
                                SnapshotError::Io(e)
                            }
                        })?
                    } else {
                        None
                    };
                    #[cfg(not(feature = "tunnel"))]
                    let tunnel = None;
                    #[cfg(any(unix, nixvm_linux))]
                    let transfer = if native && !h.reset {
                        Some(handoff::tcp_image(h)?)
                    } else {
                        None
                    };
                    #[cfg(not(any(unix, nixvm_linux)))]
                    let transfer = None;
                    if transfer.is_none() && tunnel.is_none() && !h.connecting && !h.reset {
                        let mut buf = vec![0u8; 64 * 1024];
                        while h.peeked.len() < MAX_UNREAD && h.conn.poll_readable() {
                            match h.conn.recv(&mut buf) {
                                Ok(n) if n > 0 => h.peeked.extend_from_slice(&buf[..n]),
                                _ => break,
                            }
                        }
                    }
                    i.host = Some(img::HostSockImage {
                        peer: inet_image(h.peer),
                        wr_shut: h.wr_shut,
                        nonblock: h.nonblock,
                        connecting: h.connecting,
                        unread: Bytes(h.peeked.clone()),
                        handoff: transfer,
                        handoff_reset: handoff && h.reset,
                        tunnel,
                    });
                    "host"
                }
            };
            i.kind = kind.into();
            socks.push(Some(i));
        }
        let keyed = |m: &BTreeMap<String, Vec<usize>>| {
            m.iter()
                .map(|(k, v)| (k.clone(), v.iter().map(|&i| i as u64).collect()))
                .collect()
        };
        for k in self.listeners.keys().chain(self.dgram_paths.keys()) {
            unix_keys
                .entry(k.clone())
                .or_insert_with(|| unix_key(k, None));
        }
        Ok(img::NetImage {
            socks,
            dgram_paths: self
                .dgram_paths
                .iter()
                .map(|(k, &i)| (k.clone(), i as u64))
                .collect(),
            // Only the keys that name files need making again.
            unix_paths: unix_keys
                .into_iter()
                .filter(|(_, k)| !k.path.is_empty() || k.node.is_some())
                .collect(),
            listeners: keyed(&self.listeners),
            next_listener: self.next_listener as u64,
            dgram_ports: keyed(&self.dgram_ports),
            ping_ident: self.ping_ident,
            topology: self.topology.image(),
            lo_state: self.lo_state.iter().map(|(&k, &v)| (k, v)).collect(),
            event_clock: self.event_clock,
            autobind_next: self.autobind_next,
            egress: self.egress.as_ref().map(|e| egress_image(&e.save_state())),
            link_override: self.link_override.map(super::control::link_image),
            dns_servers: self
                .dns_servers
                .as_ref()
                .map(|v| v.iter().map(ToString::to_string).collect()),
            #[cfg(feature = "tunnel")]
            tunnel: self.tunnel().map(|t| t.image()),
            #[cfg(not(feature = "tunnel"))]
            tunnel: None,
        })
    }

    /// Fill this (new, empty) table from a snapshot's. Host sockets come
    /// back reset or without their host side: [`Self::reattach`] gives
    /// datagram sockets a new one once the egress backend is installed.
    ///
    /// # Errors
    /// A socket this nixvm can't restore, or an inconsistent image.
    pub(in crate::kernel) fn load_image(&mut self, m: &img::NetImage) -> Result<(), SnapshotError> {
        for s in m.socks.iter().flatten() {
            if !matches!(
                s.kind.as_str(),
                "idle" | "listener" | "pair" | "dgram" | "netlink" | "host"
            ) {
                return Err(SnapshotError::Incompatible(format!(
                    "a socket of kind `{}`",
                    s.kind
                )));
            }
        }
        self.load(m)
            .map_err(|e| SnapshotError::Corrupt(format!("its sockets: {e}")))
    }

    fn load(&mut self, m: &img::NetImage) -> Result<(), String> {
        let n = m.socks.len();
        let slot = |i: u64| -> Result<usize, String> {
            usize::try_from(i)
                .ok()
                .filter(|&i| i < n && m.socks[i].is_some())
                .ok_or_else(|| format!("a reference to no socket ({i})"))
        };
        let mut socks = Vec::with_capacity(n);
        for s in &m.socks {
            let Some(s) = s else {
                let mut gone = Sock::new(0, super::AF_INET, Kind::Idle { bound: None }, false);
                gone.refs = 0;
                socks.push(gone);
                continue;
            };
            let kind = match s.kind.as_str() {
                "idle" => Kind::Idle {
                    bound: s.addr.as_ref().map(addr_of).transpose()?,
                },
                "listener" => Kind::Listener {
                    addr: s.addr.as_ref().map(addr_of).transpose()?,
                    backlog: s
                        .backlog
                        .iter()
                        .map(|&b| slot(b))
                        .collect::<Result<VecDeque<_>, _>>()?,
                    cred: s.cred.as_ref().map(cred_of).unwrap_or_default(),
                },
                "pair" => {
                    let p = s.pair.as_ref().ok_or("a connection without its state")?;
                    let mut pair = Pair::new();
                    let to: [Bytes; 2] = pair_of(&p.to);
                    pair.to = to.map(|b| b.0.into_iter().collect());
                    pair.refs = pair_of(&p.refs).map(|r| r as usize);
                    pair.shut_wr = pair_of(&p.shut_wr);
                    pair.shut_rd = pair_of(&p.shut_rd);
                    pair.nonblock = pair_of(&p.nonblock);
                    let addrs: [Option<img::InetImage>; 2] = pair_of(&p.addrs);
                    pair.addrs = [
                        addrs[0].as_ref().map(inet_of).transpose()?,
                        addrs[1].as_ref().map(inet_of).transpose()?,
                    ];
                    pair.v6_view = pair_of(&p.v6_view);
                    pair.accepting_netns = p.accepting_netns;
                    pair.connect_pending = pair_of(&p.connect_pending);
                    pair.cred = pair_of(&p.cred).map(|c| cred_of(&c));
                    pair.sender = pair_of(&p.sender).map(|c| cred_of(&c));
                    pair.msgs = p.msgs.as_ref().map(|m| {
                        let m: [Vec<(u64, bool)>; 2] = pair_of(m);
                        m.map(|q| q.iter().map(|&(l, f)| (l as usize, f)).collect())
                    });
                    Kind::Pair(pair)
                }
                "dgram" => {
                    let d = s
                        .dgram
                        .as_ref()
                        .ok_or("a datagram socket without its state")?;
                    let mut queue = VecDeque::new();
                    for q in &d.queue {
                        queue.push_back(Datagram {
                            from: addr_of(&q.from)?,
                            payload: q.payload.0.clone(),
                            fds: Vec::new(),
                            cred: None,
                        });
                    }
                    let mut dgram = Dgram {
                        local: d.local.as_ref().map(inet_of).transpose()?,
                        peer: d.peer.as_ref().map(inet_of).transpose()?,
                        queue,
                        queued_bytes: d.queued_bytes as usize,
                        icmp: d.icmp.map(|(raw, ident)| Icmp { raw, ident }),
                        groups: d.groups.iter().map(inet_of).collect::<Result<_, _>>()?,
                        pair_peer: d.pair_peer.map(slot).transpose()?,
                        peer_cred: d.peer_cred.as_ref().map(cred_of),
                        ..Dgram::default()
                    };
                    // Marked for `reattach`: a host socket to open again.
                    dgram.host = (d.host && d.handoff.is_none()).then(|| Box::new(Detached) as _);
                    Kind::Dgram(dgram)
                }
                "netlink" => {
                    let l = s
                        .netlink
                        .as_ref()
                        .ok_or("a netlink socket without its state")?;
                    Kind::Netlink(Netlink {
                        pid: l.pid,
                        sotype: l.sotype,
                        protocol: l.protocol,
                        queue: l.queue.iter().map(|b| b.0.clone()).collect(),
                        // Device events only come with the console devices,
                        // which a machine to snapshot can't have.
                        ..Netlink::default()
                    })
                }
                "host" => {
                    let h = s
                        .host
                        .as_ref()
                        .ok_or("a host connection without its state")?;
                    Kind::Host(HostSock {
                        conn: Box::new(egress::ResetConn::default()),
                        peer: inet_of(&h.peer)?,
                        wr_shut: h.wr_shut,
                        nonblock: h.nonblock,
                        connecting: h.connecting,
                        linger_until: None,
                        peeked: h.unread.0.clone(),
                        reset: true,
                        // (Reset like any other: it counts for nothing now.)
                        inbound: None,
                    })
                }
                other => return Err(format!("a socket of kind `{other}`")),
            };
            let mut sock = Sock::new(s.netns, s.domain, kind, s.nonblock);
            sock.opts = opts_of(&s.opts);
            sock.refs = s.refs as usize;
            if s.edge_seq > u64::MAX / 2 {
                return Err("a socket whose event counter has run out".into());
            }
            sock.edge_seq = s.edge_seq;
            sock.last_event = s.last_event;
            sock.seqpacket = s.seqpacket;
            sock.inflight = pair_of(&s.inflight).map(|n| n as usize);
            sock.unix_name.clone_from(&s.unix_name);
            sock.unix_bound_key.clone_from(&s.unix_bound_key);
            sock.rights_off = pair_of(&s.rights_off);
            if let Kind::Host(h) = &sock.kind
                && !h.connecting
            {
                // `SO_ERROR` says what happened, as after a reset.
                sock.opts.error = crate::abi::errno::Errno::ECONNRESET.0;
            }
            socks.push(sock);
        }
        let keyed = |v: &[(String, Vec<u64>)]| -> Result<BTreeMap<String, Vec<usize>>, String> {
            v.iter()
                .map(|(k, ids)| {
                    Ok((
                        k.clone(),
                        ids.iter().map(|&i| slot(i)).collect::<Result<_, _>>()?,
                    ))
                })
                .collect()
        };
        self.listeners = keyed(&m.listeners)?;
        self.dgram_ports = keyed(&m.dgram_ports)?;
        self.dgram_paths = m
            .dgram_paths
            .iter()
            .map(|(k, i)| Ok((k.clone(), slot(*i)?)))
            .collect::<Result<_, String>>()?;
        self.socks = socks;
        self.next_listener = m.next_listener as usize;
        self.ping_ident = m.ping_ident;
        self.topology = super::bridge::Topology::restore(m.topology.as_ref())?;
        self.lo_state = m.lo_state.iter().copied().collect();
        self.link_override = m
            .link_override
            .as_ref()
            .map(|(mtu, addrs)| super::control::parse_link(*mtu, addrs))
            .transpose()?;
        self.dns_servers = m
            .dns_servers
            .as_ref()
            .map(|v| {
                if v.len() > 3 {
                    return Err("more than three DNS servers".to_string());
                }
                v.iter()
                    .map(|a| a.parse().map_err(|_| format!("a DNS server `{a}`")))
                    .collect()
            })
            .transpose()?;
        // (It counts events from zero: one that is about to wrap is no
        // machine's.)
        if m.event_clock > u64::MAX / 2 {
            return Err("a network event clock that has run out".into());
        }
        self.event_clock = m.event_clock;
        self.autobind_next = m.autobind_next;
        Ok(())
    }

    /// Install `egress` in a restored machine (with what the snapshot kept
    /// of the one it had), and give the datagram sockets that had a host
    /// socket a new one. A socket whose host side can't be opened again
    /// carries on without (only loopback reaches it).
    pub(in crate::kernel) fn reattach(&mut self, egress: Option<Box<dyn Egress>>) {
        if let Some(e) = egress {
            self.install_egress(e);
        }
        for n in 0..self.socks.len() {
            let domain = self.socks[n].domain;
            let netns = self.socks[n].netns;
            let Kind::Dgram(d) = &self.socks[n].kind else {
                continue;
            };
            if d.host.is_none() {
                continue;
            }
            let host = if d.icmp.is_some() {
                self.open_icmp(netns, domain)
            } else {
                self.egress
                    .as_ref()
                    .filter(|_| self.topology.has_gateway(netns))
                    .and_then(|e| e.open_udp().ok())
            };
            if let Kind::Dgram(d) = &mut self.socks[n].kind {
                d.host = host;
            }
        }
    }

    /// Leave every connection over the packet link reset, as it was
    /// loaded (`RestoreOptions::reset_connections`), keeping what the guest
    /// had been shown of each: the bytes a readiness check had taken off
    /// the link's TCP stack are read first, as data that came before a
    /// reset is. What the stack still held is lost with the connection.
    #[cfg(feature = "tunnel")]
    pub(in crate::kernel) fn reset_tunnel(&mut self, m: &img::NetImage) {
        for (sock, saved) in self.socks.iter_mut().zip(&m.socks) {
            let shown = saved
                .as_ref()
                .and_then(|s| s.host.as_ref())
                .and_then(|h| h.tunnel.as_ref());
            if let (Kind::Host(h), Some(t)) = (&mut sock.kind, shown) {
                h.peeked.extend_from_slice(&t.pending.0);
            }
        }
    }

    /// External sockets start out detached. Resume their saved flows only
    /// when both the transport and the effective policy are unchanged.
    #[cfg(feature = "tunnel")]
    pub(in crate::kernel) fn restore_tunnel(
        &mut self,
        m: &img::NetImage,
    ) -> Result<(), SnapshotError> {
        let (Some(tunnel), Some(e), Some(state)) = (self.tunnel(), &self.egress, &m.egress) else {
            return Ok(());
        };
        if state.backend != "pktkit" {
            return Ok(());
        }
        let link = m
            .tunnel
            .as_ref()
            .ok_or_else(|| SnapshotError::Corrupt("missing pktkit link".into()))?;
        let same_policy = egress_state(state)
            .map_err(SnapshotError::Corrupt)?
            .allowlist
            == e.save_state().allowlist;
        tunnel.restore(link, same_policy, || {
            for (sock, saved) in self.socks.iter_mut().zip(&m.socks) {
                let Some(saved) = saved
                    .as_ref()
                    .filter(|s| self.topology.has_gateway(s.netns))
                else {
                    continue;
                };
                match &mut sock.kind {
                    Kind::Host(h) => {
                        if let Some(i) = saved.host.as_ref().and_then(|s| s.tunnel.as_ref()) {
                            let p = h.peer;
                            h.conn = e.restore_tcp(p.ip, p.v6, p.port, i).map_err(|e| {
                                SnapshotError::Corrupt(format!("pktkit TCP stream: {e}"))
                            })?;
                            h.reset = false;
                            sock.opts.error = saved.opts.error;
                        }
                    }
                    Kind::Dgram(d) => {
                        if let Some(i) = saved.dgram.as_ref().and_then(|s| s.tunnel.as_ref()) {
                            let h = d.host.as_mut().ok_or_else(|| {
                                SnapshotError::Corrupt("missing pktkit UDP socket".into())
                            })?;
                            h.restore_udp(i).map_err(|e| {
                                SnapshotError::Corrupt(format!("pktkit UDP socket: {e}"))
                            })?;
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        })
    }
}

#[cfg(feature = "tunnel")]
impl crate::kernel::Kernel {
    /// The installed pktkit link. After restoring, resume the packet
    /// transport with this handle and the same addresses and routes.
    #[must_use]
    pub fn tunnel(&self) -> Option<crate::tunnel::Tunnel> {
        self.net.lock().unwrap().tunnel()
    }
}

impl Net {
    /// The second half of restoring the socket table ([`Self::load_image`]
    /// made it), once the new machine has its descriptor tables and tasks:
    /// the `SCM_RIGHTS` descriptors in flight (`dec` makes one), the
    /// processes credentials name (`life`: a thread group's liveness, if
    /// it's in the machine), and the routing keys that name files, made
    /// again from their paths (`file_key`).
    ///
    /// # Errors
    /// A descriptor in flight that can't be made.
    pub(in crate::kernel) fn load_unix(
        &mut self,
        m: &img::NetImage,
        file_key: &mut dyn FnMut(&img::UnixKeyImage) -> Result<UnixFile, SnapshotError>,
        dec: &mut dyn FnMut(&img::FdImage) -> Result<Fd, SnapshotError>,
        life: &dyn Fn(i32) -> Option<GroupLife>,
    ) -> Result<(), SnapshotError> {
        let link = |u: &mut Ucred, c: &img::CredImage| {
            if c.has_process {
                u.life = Some(life(c.pid).unwrap_or_else(|| {
                    // Gone since: a pidfd made for it finds it exited.
                    let l = GroupLife::default();
                    l.end();
                    l
                }));
            }
        };
        for (n, s) in m.socks.iter().enumerate() {
            let Some(s) = s else { continue };
            let Some(sock) = self.socks.get_mut(n) else {
                continue;
            };
            match &mut sock.kind {
                Kind::Listener { cred, .. } => {
                    if let Some(c) = &s.cred {
                        link(cred, c);
                    }
                }
                Kind::Pair(p) => {
                    let Some(pi) = &s.pair else { continue };
                    for e in 0..2 {
                        if let Some(c) = pi.cred.get(e) {
                            link(&mut p.cred[e], c);
                        }
                        if let Some(c) = pi.sender.get(e) {
                            link(&mut p.sender[e], c);
                        }
                        for (pos, fds) in pi.scm.get(e).map_or(&[][..], Vec::as_slice) {
                            let fds = fds.iter().map(&mut *dec).collect::<Result<_, _>>()?;
                            p.scm[e].push_back((*pos as usize, fds));
                        }
                    }
                }
                Kind::Dgram(d) => {
                    let Some(di) = &s.dgram else { continue };
                    if let (Some(u), Some(c)) = (&mut d.peer_cred, &di.peer_cred) {
                        link(u, c);
                    }
                    for (q, qi) in d.queue.iter_mut().zip(&di.queue) {
                        q.fds = qi.fds.iter().map(&mut *dec).collect::<Result<_, _>>()?;
                        if let Some(c) = &qi.cred {
                            let mut u = cred_of(c);
                            link(&mut u, c);
                            q.cred = Some(u);
                        }
                    }
                }
                _ => {}
            }
        }
        // (What the queues hold, counted again.)
        let mut queued = 0;
        self.visit_queued_fds(|_| queued += 1);
        self.in_flight = queued;
        // Keys naming files: made again as the files are now, all at once,
        // as one's new key may be another's old one.
        let mut files = BTreeMap::new();
        for (old, k) in &m.unix_paths {
            files.insert(old, file_key(k)?);
        }
        let new = |old: String| match files.get(&old) {
            Some(f) => f.key.clone(),
            // (A node of the old machine's, on no filesystem of this one.)
            None if old.starts_with('@') => format!("gone {old}"),
            None => old,
        };
        for (old, v) in std::mem::take(&mut self.listeners) {
            self.listeners.entry(new(old)).or_default().extend(v);
        }
        let dgrams = std::mem::take(&mut self.dgram_paths);
        self.dgram_paths = dgrams.into_iter().map(|(k, v)| (new(k), v)).collect();
        for s in &mut self.socks {
            if let Some(old) = s.unix_bound_key.take() {
                s.unix_file = files.get(&old).map(|f| f.place.clone());
                s.unix_bound_key = Some(new(old));
            }
        }
        Ok(())
    }
}

/// The file of an `AF_UNIX` name in the restored machine: its routing key
/// and where it was made ([`Sock::unix_file`]).
pub(in crate::kernel) struct UnixFile {
    pub(in crate::kernel) key: String,
    pub(in crate::kernel) place: String,
}

/// Pull what a datagram socket's host side has waiting into its queue.
fn drain_host_dgram(d: &mut Dgram) {
    let Some(host) = d.host.as_mut() else {
        return;
    };
    let mut arrived = Vec::new();
    for _ in 0..1024 {
        match host.recv_from() {
            Ok(Some((ip, v6, port, payload))) => {
                let payload = match d.icmp {
                    Some(i) => match super::shape_icmp(i, payload) {
                        Some(p) => p,
                        None => continue,
                    },
                    None => payload,
                };
                arrived.push((InetAddr { v6, port, ip }, payload));
            }
            _ => break,
        }
    }
    for (src, payload) in arrived {
        d.enqueue(src, payload);
    }
}

/// A host datagram socket that hasn't been opened again yet: a marker
/// between [`Net::load_image`] and [`Net::reattach`].
#[derive(Debug)]
struct Detached;

impl egress::HostDgram for Detached {
    fn send_to(&mut self, _: &[u8], _: [u8; 16], _: bool, _: u16) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::NetworkUnreachable.into())
    }
    fn recv_from(&mut self) -> std::io::Result<Option<egress::Datagram>> {
        Ok(None)
    }
}
