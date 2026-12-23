//! What the Darwin personality asks of a socket that Linux's calls have no
//! word for: how much there is to read and room to write (kqueue's
//! `EVFILT_READ`/`EVFILT_WRITE` report counts, and `EV_EOF` with data still
//! queued; `SO_NREAD`, `SO_NWRITE`), and a place for the options only Darwin
//! has (`SO_NOSIGPIPE` and the like). Nothing here changes what a Linux
//! guest sees.

use super::{AF_UNIX, Dgram, Kind, Net};
use crate::kernel::Kernel;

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
