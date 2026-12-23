//! What the Darwin personality asks of a socket that Linux's calls have no
//! word for: how much there is to read and room to write (kqueue's
//! `EVFILT_READ`/`EVFILT_WRITE` report counts, and `EV_EOF` with data still
//! queued; `SO_NREAD`, `SO_NWRITE`), and a place for the options only Darwin
//! has (`SO_NOSIGPIPE` and the like). Nothing here changes what a Linux
//! guest sees.

use super::{AF_INET, AF_INET6, AF_UNIX, Dgram, InetAddr, Kind, Net, Pair, ServedFd, Sock, Ucred};
use super::{bridge, datagram_cost, route_key};
use crate::kernel::{Fd, Kernel, ServiceCtx};
use std::net::IpAddr;

/// The level a socket's Darwin-only values are kept under in its options:
/// no Linux call names it (a Linux level is 32 bits).
const LEVEL: u64 = 1 << 40;

/// A socket end, as Darwin's event filters and counting options see it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // independent facts about a socket
pub(in crate::kernel) struct State {
    /// `AF_UNIX`.
    pub(in crate::kernel) unix: bool,
    /// A datagram socket (else a stream).
    pub(in crate::kernel) dgram: bool,
    /// Listening: `readable` counts the connections waiting.
    pub(in crate::kernel) listening: bool,
    /// Bytes waiting to be read (a datagram socket: all its datagrams').
    pub(in crate::kernel) readable: u64,
    /// The next datagram's length (a stream: `readable`).
    pub(in crate::kernel) next: u64,
    /// Nothing more will arrive: the peer closed or shut its writing, or
    /// this end shut its reading.
    pub(in crate::kernel) read_eof: bool,
    /// It can be written to at all: connected, or a datagram socket.
    pub(in crate::kernel) can_write: bool,
    /// Room in the send buffer.
    pub(in crate::kernel) space: u64,
    /// Bytes sent that the peer hasn't read.
    pub(in crate::kernel) unsent: u64,
    /// Nothing more can be sent.
    pub(in crate::kernel) write_eof: bool,
    /// The pending error (`SO_ERROR`, a Linux errno), left in place.
    pub(in crate::kernel) error: i32,
    /// Counts what arrived, as edge-triggered waits do.
    pub(in crate::kernel) edge: u64,
}

impl Net {
    /// Darwin-only value `name` of socket `sock`'s end `end`.
    pub(in crate::kernel) fn darwin_value(
        &self,
        sock: usize,
        end: usize,
        name: u64,
    ) -> Option<&[u8]> {
        let s = self.socks.get(sock)?;
        s.opts
            .extra
            .get(&(LEVEL, name << 1 | (end.min(1) as u64)))
            .map(Vec::as_slice)
    }

    /// Set (or with `None` forget) Darwin-only value `name` of socket
    /// `sock`'s end `end`.
    pub(in crate::kernel) fn darwin_set_value(
        &mut self,
        sock: usize,
        end: usize,
        name: u64,
        value: Option<Vec<u8>>,
    ) {
        let Some(s) = self.socks.get_mut(sock) else {
            return;
        };
        let key = (LEVEL, name << 1 | (end.min(1) as u64));
        match value {
            Some(v) => {
                s.opts.extra.insert(key, v);
            }
            None => {
                s.opts.extra.remove(&key);
            }
        }
    }
}

impl Kernel {
    /// Socket `sock`'s end `end` as Darwin's filters see it (`None`: no
    /// such socket, or one a Darwin task can't have made).
    pub(in crate::kernel) fn darwin_sock_state(
        &self,
        net: &mut Net,
        sock: usize,
        end: usize,
    ) -> Option<State> {
        const POLLIN: u32 = 0x1;
        const POLLOUT: u32 = 0x4;
        const POLLHUP: u32 = 0x10;
        let e = end.min(1);
        // A bridged socket's counts are the host's: ask (this also takes in
        // what the host has for a datagram socket).
        let next = self.socket_readable_bytes(net, sock, e);
        let host = self.host_socket_readiness(net, sock);
        let s = net.socks.get(sock)?;
        let room = u64::from(s.opts.sndbuf).saturating_mul(2);
        let mut st = State {
            unix: s.domain == AF_UNIX,
            next,
            readable: next,
            error: s.opts.error,
            edge: s.edge_seq,
            ..State::default()
        };
        match &s.kind {
            Kind::Idle { .. } => {}
            Kind::Listener { backlog, .. } => {
                st.listening = true;
                st.readable = backlog.len() as u64;
                st.next = st.readable;
            }
            Kind::Pair(p) => {
                let peer_gone = p.refs[1 - e] == 0;
                st.read_eof = peer_gone || p.shut_wr[1 - e] || p.shut_rd[e];
                st.unsent = p.to[1 - e].len() as u64;
                st.write_eof = p.shut_wr[e] || peer_gone;
                st.can_write = true;
                st.space = if st.write_eof {
                    0
                } else {
                    room.saturating_sub(st.unsent)
                };
            }
            Kind::Dgram(d) => {
                st.dgram = true;
                st.readable = d.queue.iter().map(|g| g.payload.len() as u64).sum();
                st.can_write = true;
                let full = match (host, d) {
                    (Some(m), _) => m & POLLOUT == 0,
                    (
                        None,
                        Dgram {
                            pair_peer: Some(t), ..
                        },
                    ) => net.unix_dgram_full(sock, *t, 0),
                    _ => false,
                };
                st.space = if full { 0 } else { room };
            }
            Kind::Host(h) => {
                let m = host.unwrap_or(0);
                // Readable with nothing to read is the end of the stream.
                st.read_eof =
                    !h.connecting && (h.reset || (m & (POLLIN | POLLHUP) != 0 && next == 0));
                st.write_eof = h.wr_shut || h.reset;
                st.can_write = !h.connecting;
                st.space = if m & POLLOUT != 0 && !st.write_eof {
                    room
                } else {
                    0
                };
            }
            Kind::Netlink(_) => return None,
        }
        Some(st)
    }
}

/// A network interface, as Darwin's tools are shown it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::kernel) struct Interface {
    /// Its name: `lo0`, and `utun0` for the link the egress backend gives
    /// the guest (a tunnel: no hardware address, one peer).
    pub(in crate::kernel) name: String,
    pub(in crate::kernel) index: u16,
    pub(in crate::kernel) up: bool,
    pub(in crate::kernel) loopback: bool,
    pub(in crate::kernel) point_to_point: bool,
    pub(in crate::kernel) mtu: u32,
    /// Its IPv4 address and prefix length.
    pub(in crate::kernel) v4: Option<([u8; 4], u8)>,
    /// Its IPv6 address and prefix length.
    pub(in crate::kernel) v6: Option<([u8; 16], u8)>,
}

impl Net {
    /// The interfaces network namespace `ns` has, under Darwin's names.
    pub(in crate::kernel) fn darwin_interfaces(&self, ns: u32) -> Vec<Interface> {
        self.ifaces_of(ns)
            .into_iter()
            .map(|i| Interface {
                name: match i.name.as_str() {
                    "lo" => "lo0".into(),
                    "tun0" => "utun0".into(),
                    _ => i.name,
                },
                index: i.index as u16,
                up: i.flags & super::IFF_UP != 0,
                loopback: i.flags & super::IFF_LOOPBACK != 0,
                point_to_point: i.flags & super::IFF_POINTOPOINT != 0,
                mtu: i.mtu,
                v4: i.v4,
                v6: i.v6,
            })
            .collect()
    }
}

/// What nixvm does with sockets of its own for the services it stands in
/// for (Darwin's name-resolution daemon): a connection a task made to a
/// path nobody in the guest listens on, and datagram sockets no descriptor
/// names. They are sockets of the VM like any other: what they send is
/// routed, and refused, exactly as a guest's own.
impl Kernel {
    /// Connect the idle `AF_UNIX` stream socket `sock` to nixvm itself: the
    /// task holds end 0, nixvm end 1 (a handle for
    /// [`Kernel::served_recv`], [`Kernel::served_send`] and
    /// [`Kernel::served_close`]). `false` if `sock` is no such socket.
    pub(in crate::kernel) fn darwin_serve(&self, cx: &ServiceCtx, sock: usize) -> bool {
        let mut net = self.net.lock().unwrap();
        let Some(s) = net.socks.get_mut(sock) else {
            return false;
        };
        if !matches!(s.kind, Kind::Idle { .. }) || s.domain != AF_UNIX || s.seqpacket {
            return false;
        }
        let mut pair = Pair::new();
        pair.cred = [Ucred::of(cx), Ucred::default()];
        pair.nonblock[0] = s.nonblock;
        // The task's end is held by every descriptor the idle socket had.
        pair.refs[0] = s.refs;
        s.kind = Kind::Pair(pair);
        net.bump_edge(sock);
        true
    }

    /// Write `data` to the peer of the stream socket end `fd` is (a
    /// descriptor a client passed for its answer). `false` if it is no
    /// connected stream socket.
    pub(in crate::kernel) fn darwin_served_answer(&self, fd: &ServedFd, data: &[u8]) -> bool {
        let Fd::Socket { sock, end } = fd.0 else {
            return false;
        };
        let mut net = self.net.lock().unwrap();
        let Some(Kind::Pair(p)) = net.socks.get_mut(sock).map(|s| &mut s.kind) else {
            return false;
        };
        let peer = 1 - end;
        if p.refs[peer] == 0 || p.shut_rd[peer] {
            return false;
        }
        p.to[peer].extend(data);
        net.bump_edge(sock);
        true
    }

    /// How much nixvm wrote on connection `conn` that the task has yet to
    /// read. `None` once it is no connection.
    pub(in crate::kernel) fn darwin_served_unread(&self, conn: usize) -> Option<usize> {
        let net = self.net.lock().unwrap();
        match net.socks.get(conn).map(|s| &s.kind) {
            Some(Kind::Pair(p)) => Some(p.to[0].len()),
            _ => None,
        }
    }

    /// A UDP socket of nixvm's own in network namespace `netns`.
    pub(in crate::kernel) fn darwin_udp_open(&self, netns: u32, v6: bool) -> usize {
        let mut net = self.net.lock().unwrap();
        let idx = net.socks.len();
        let domain = if v6 { AF_INET6 } else { AF_INET };
        net.socks.push(Sock::new(
            netns,
            domain,
            Kind::Dgram(Dgram::default()),
            true,
        ));
        idx
    }

    /// Send `data` from [`Kernel::darwin_udp_open`]'s `sock` to `ip:port`,
    /// as a task's `sendto` would. `false` when it cannot go: no route, the
    /// network policy refuses the destination, or it is a port of the VM's
    /// own that nothing is bound to.
    pub(in crate::kernel) fn darwin_udp_send(
        &self,
        sock: usize,
        data: &[u8],
        ip: IpAddr,
        port: u16,
    ) -> bool {
        let mut dest = InetAddr {
            v6: ip.is_ipv6(),
            port,
            ip: [0; 16],
        };
        match ip {
            IpAddr::V4(a) => dest.ip[..4].copy_from_slice(&a.octets()),
            IpAddr::V6(a) => dest.ip = a.octets(),
        }
        let mut net = self.net.lock().unwrap();
        if !matches!(net.socks.get(sock).map(|s| &s.kind), Some(Kind::Dgram(_))) {
            return false;
        }
        // A port of the VM's own with nothing bound to it: the port
        // unreachable a resolver takes for "no server here".
        let netns = net.socks[sock].netns;
        if let bridge::Path::Local { ns, .. } = net.topology.path(netns, dest) {
            let src = self.ensure_dgram_bound(&mut net, sock);
            if net
                .pick_dgram_target(&route_key(ns, "udp", dest), src, dest)
                .is_none()
            {
                return false;
            }
        }
        self.send_inet_dgram(&mut net, sock, data, dest) >= 0
    }

    /// The next datagram waiting on [`Kernel::darwin_udp_open`]'s `sock`:
    /// who sent it, and what it says.
    pub(in crate::kernel) fn darwin_udp_recv(&self, sock: usize) -> Option<(IpAddr, u16, Vec<u8>)> {
        let mut net = self.net.lock().unwrap();
        if !matches!(net.socks.get(sock).map(|s| &s.kind), Some(Kind::Dgram(_))) {
            return None;
        }
        self.host_udp_drain(&mut net, sock);
        let Kind::Dgram(d) = &mut net.socks[sock].kind else {
            return None;
        };
        let dg = d.queue.pop_front()?;
        d.queued_bytes -= datagram_cost(dg.payload.len());
        let super::Addr::Inet(from) = dg.from else {
            return None;
        };
        let ip = if from.v6 {
            IpAddr::from(from.ip)
        } else {
            IpAddr::from([from.ip[0], from.ip[1], from.ip[2], from.ip[3]])
        };
        Some((ip, from.port, dg.payload))
    }

    /// Close [`Kernel::darwin_udp_open`]'s `sock`.
    pub(in crate::kernel) fn darwin_udp_close(&self, sock: usize) {
        let mut net = self.net.lock().unwrap();
        if matches!(net.socks.get(sock).map(|s| &s.kind), Some(Kind::Dgram(_))) {
            net.bump(&Fd::Socket { sock, end: 0 }, false);
            self.release_orphans(&mut net);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn darwin_values_are_kept_per_end_and_out_of_linux_reach() {
        let mut net = Net::default();
        net.socks.push(super::super::Sock::new(
            0,
            AF_UNIX,
            Kind::Idle { bound: None },
            false,
        ));
        assert_eq!(net.darwin_value(0, 0, 0x1022), None);
        net.darwin_set_value(0, 0, 0x1022, Some(vec![1]));
        assert_eq!(net.darwin_value(0, 0, 0x1022), Some(&[1u8][..]));
        // The other end of the same slot has its own.
        assert_eq!(net.darwin_value(0, 1, 0x1022), None);
        // No (level, name) a Linux call can pass reaches it.
        assert!(
            net.socks[0]
                .opts
                .extra
                .keys()
                .all(|(l, _)| *l > u64::from(u32::MAX))
        );
        net.darwin_set_value(0, 0, 0x1022, None);
        assert_eq!(net.darwin_value(0, 0, 0x1022), None);
        // No such socket: nothing, and no panic.
        net.darwin_set_value(9, 0, 1, Some(vec![1]));
        assert_eq!(net.darwin_value(9, 0, 1), None);
    }
}
