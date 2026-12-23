//! Socket options and message flags, Darwin's numbers. `SOL_SOCKET` is
//! `0xffff` there and every `SO_*` differs from Linux's; the TCP and IP
//! levels are the protocol numbers on both, with different option numbers.
//! [`lookup`] says what each Darwin option is here; one it doesn't know is
//! refused (`ENOPROTOOPT`) and noted, never stored blindly: an option that
//! asks for something the socket layer doesn't do (a timestamp or a packet's
//! destination as a control message, a socket bound to an interface, TCP
//! Fast Open) must not look set.
//!
//! The numbers are XNU's `sys/socket.h`, `sys/socket_private.h`,
//! `sys/un.h`, `netinet/in.h`, `netinet/tcp.h` and `netinet6/in6.h`.

/// `SOL_SOCKET`.
pub(super) const SOL_SOCKET: u64 = 0xffff;
/// `SOL_LOCAL` (an `AF_UNIX` socket's own level) — and `IPPROTO_IP`.
pub(super) const SOL_LOCAL: u64 = 0;
const IPPROTO_IP: u64 = 0;
const IPPROTO_TCP: u64 = 6;
const IPPROTO_IPV6: u64 = 41;

/// `SO_NOSIGPIPE`, also the name its flag is kept under.
pub(super) const SO_NOSIGPIPE: u64 = 0x1022;

/// Linux's levels and the `SOL_SOCKET` options named here.
pub(super) mod linux {
    pub(in crate::kernel::darwin) const SOL_SOCKET: u64 = 1;
    pub(in crate::kernel::darwin) const SOL_IP: u64 = 0;
    pub(in crate::kernel::darwin) const SOL_TCP: u64 = 6;
    pub(in crate::kernel::darwin) const SOL_IPV6: u64 = 41;
    pub(in crate::kernel::darwin) const SO_TYPE: u64 = 3;
    pub(in crate::kernel::darwin) const SO_ERROR: u64 = 4;
    pub(in crate::kernel::darwin) const SO_SNDBUF: u64 = 7;
    pub(in crate::kernel::darwin) const SO_RCVBUF: u64 = 8;
    pub(in crate::kernel::darwin) const SO_LINGER: u64 = 13;
    pub(in crate::kernel::darwin) const SO_PEERCRED: u64 = 17;
    pub(in crate::kernel::darwin) const SO_RCVTIMEO: u64 = 20;
    pub(in crate::kernel::darwin) const SO_SNDTIMEO: u64 = 21;
}

/// What a Darwin option is here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Opt {
    /// Linux option `(level, name)`, its value laid out the same (an `int`,
    /// an `ip_mreq`).
    Same(u64, u64),
    /// As [`Opt::Same`], but only read (`SO_TYPE`).
    ReadOnly(u64, u64),
    /// Linux's on-or-off option `(level, name)`. BSD keeps these as bits of
    /// one word and reads one back as its bit (`bit`), not as 1.
    Flag(u64, u64, i32),
    /// As [`Opt::Flag`], but only read (`SO_ACCEPTCONN`).
    ReadFlag(u64, u64, i32),
    /// `SO_LINGER`: a `struct linger` whose time is in ticks of 1/100 s
    /// (`true`) or, `SO_LINGER_SEC`, in seconds as Linux's.
    Linger(bool),
    /// `SO_SNDTIMEO`/`SO_RCVTIMEO`: Linux's option, a `timeval` whose
    /// microseconds are 32 bits there.
    Timeout(u64),
    /// `SO_SNDBUF`/`SO_RCVBUF`: Linux's option, which doubles what it is
    /// given.
    Buffer(u64),
    /// `SO_SNDLOWAT`/`SO_RCVLOWAT`: one byte is the only mark there is.
    LowWater,
    /// `SO_ERROR`: the pending error, Darwin's number.
    Error,
    /// `SO_NOSIGPIPE`: no `SIGPIPE` for a write to a closed peer.
    NoSigPipe,
    /// `SO_NREAD`: bytes to read (a datagram socket: the next datagram's).
    Nread,
    /// `SO_NWRITE`: bytes sent and not yet taken.
    Nwrite,
    /// Advice with nothing to act on in a VM (a traffic class, whether the
    /// socket may be defuncted or wake the machine, which kinds of
    /// interface it may use): kept and read back.
    Hint,
    /// `SO_ISDEFUNCT`: no socket is ever defunct here.
    Never,
    /// `LOCAL_PEERCRED`: the peer's credentials as a `struct xucred`.
    PeerCred,
    /// `LOCAL_PEERPID`/`LOCAL_PEEREPID`: the peer's process ID.
    PeerPid,
}

/// Darwin option `(level, name)` of a socket (`unix`: an `AF_UNIX` one,
/// whose level 0 is `SOL_LOCAL`).
#[allow(clippy::match_same_arms)] // a table: one arm per option
pub(super) fn lookup(level: u64, name: u64, unix: bool) -> Option<Opt> {
    use linux::{SOL_IP, SOL_IPV6, SOL_TCP};
    const L: u64 = linux::SOL_SOCKET;
    Some(match (level, name) {
        (SOL_SOCKET, 0x0001) => Opt::Flag(L, 1, 0x1), // SO_DEBUG
        (SOL_SOCKET, 0x0002) => Opt::ReadFlag(L, 30, 0x2), // SO_ACCEPTCONN
        (SOL_SOCKET, 0x0004) => Opt::Flag(L, 2, 0x4), // SO_REUSEADDR
        (SOL_SOCKET, 0x0008) => Opt::Flag(L, 9, 0x8), // SO_KEEPALIVE
        (SOL_SOCKET, 0x0010) => Opt::Flag(L, 5, 0x10), // SO_DONTROUTE
        (SOL_SOCKET, 0x0020) => Opt::Flag(L, 6, 0x20), // SO_BROADCAST
        (SOL_SOCKET, 0x0080) => Opt::Linger(true),    // SO_LINGER
        (SOL_SOCKET, 0x0100) => Opt::Flag(L, 10, 0x100), // SO_OOBINLINE
        (SOL_SOCKET, 0x0200) => Opt::Flag(L, 15, 0x200), // SO_REUSEPORT
        (SOL_SOCKET, 0x1001) => Opt::Buffer(linux::SO_SNDBUF),
        (SOL_SOCKET, 0x1002) => Opt::Buffer(linux::SO_RCVBUF),
        (SOL_SOCKET, 0x1003 | 0x1004) => Opt::LowWater, // SO_SNDLOWAT, SO_RCVLOWAT
        (SOL_SOCKET, 0x1005) => Opt::Timeout(linux::SO_SNDTIMEO),
        (SOL_SOCKET, 0x1006) => Opt::Timeout(linux::SO_RCVTIMEO),
        (SOL_SOCKET, 0x1007) => Opt::Error,
        (SOL_SOCKET, 0x1008) => Opt::ReadOnly(L, linux::SO_TYPE),
        (SOL_SOCKET, 0x1020) => Opt::Nread,
        (SOL_SOCKET, SO_NOSIGPIPE) => Opt::NoSigPipe,
        (SOL_SOCKET, 0x1024) => Opt::Nwrite,
        (SOL_SOCKET, 0x1080) => Opt::Linger(false), // SO_LINGER_SEC
        // SO_UPCALLCLOSEWAIT, SO_TRAFFIC_CLASS, SO_DEFUNCTOK,
        // SO_OPPORTUNISTIC, SO_RECV_ANYIF, SO_AWDL_UNRESTRICTED,
        // SO_MARK_CELLFALLBACK, SO_NET_SERVICE_TYPE, SO_INTCOPROC_ALLOW,
        // SO_NOWAKEFROMSLEEP, SO_NOAPNFALLBK.
        (
            SOL_SOCKET,
            0x1027 | 0x1086 | 0x1100 | 0x1102 | 0x1104 | 0x1113 | 0x1115 | 0x1116 | 0x1118
            | 0x10000 | 0x20000,
        ) => Opt::Hint,
        (SOL_SOCKET, 0x1101) => Opt::Never, // SO_ISDEFUNCT
        (SOL_LOCAL, 1) if unix => Opt::PeerCred,
        (SOL_LOCAL, 2 | 3) if unix => Opt::PeerPid,
        (SOL_LOCAL, _) if unix => return None,
        (IPPROTO_IP, 3) => Opt::Same(SOL_IP, 1),   // IP_TOS
        (IPPROTO_IP, 4) => Opt::Same(SOL_IP, 2),   // IP_TTL
        (IPPROTO_IP, 9) => Opt::Same(SOL_IP, 32),  // IP_MULTICAST_IF
        (IPPROTO_IP, 10) => Opt::Same(SOL_IP, 33), // IP_MULTICAST_TTL
        (IPPROTO_IP, 11) => Opt::Same(SOL_IP, 34), // IP_MULTICAST_LOOP
        (IPPROTO_IP, 12) => Opt::Same(SOL_IP, 35), // IP_ADD_MEMBERSHIP
        (IPPROTO_IP, 13) => Opt::Same(SOL_IP, 36), // IP_DROP_MEMBERSHIP
        // TCP's two are bits of its own flags (TF_NODELAY, TF_NOPUSH).
        (IPPROTO_TCP, 0x01) => Opt::Flag(SOL_TCP, 1, 0x4), // TCP_NODELAY
        (IPPROTO_TCP, 0x02) => Opt::Same(SOL_TCP, 2),      // TCP_MAXSEG
        (IPPROTO_TCP, 0x04) => Opt::Flag(SOL_TCP, 3, 0x1000), // TCP_NOPUSH: TCP_CORK
        (IPPROTO_TCP, 0x10) => Opt::Same(SOL_TCP, 4),      // TCP_KEEPALIVE: TCP_KEEPIDLE
        (IPPROTO_TCP, 0x101) => Opt::Same(SOL_TCP, 5),     // TCP_KEEPINTVL
        (IPPROTO_TCP, 0x102) => Opt::Same(SOL_TCP, 6),     // TCP_KEEPCNT
        (IPPROTO_TCP, 0x201) => Opt::Same(SOL_TCP, 25),    // TCP_NOTSENT_LOWAT
        (IPPROTO_IPV6, 4) => Opt::Same(SOL_IPV6, 16),      // IPV6_UNICAST_HOPS
        (IPPROTO_IPV6, 9) => Opt::Same(SOL_IPV6, 17),      // IPV6_MULTICAST_IF
        (IPPROTO_IPV6, 10) => Opt::Same(SOL_IPV6, 18),     // IPV6_MULTICAST_HOPS
        (IPPROTO_IPV6, 11) => Opt::Same(SOL_IPV6, 19),     // IPV6_MULTICAST_LOOP
        (IPPROTO_IPV6, 12) => Opt::Same(SOL_IPV6, 20),     // IPV6_JOIN_GROUP
        (IPPROTO_IPV6, 13) => Opt::Same(SOL_IPV6, 21),     // IPV6_LEAVE_GROUP
        (IPPROTO_IPV6, 27) => Opt::Same(SOL_IPV6, 26),     // IPV6_V6ONLY
        (IPPROTO_IPV6, 36) => Opt::Same(SOL_IPV6, 67),     // IPV6_TCLASS
        _ => return None,
    })
}

/// Darwin's `MSG_*`.
pub(super) mod msg {
    pub(in crate::kernel::darwin) const OOB: u64 = 0x1;
    pub(in crate::kernel::darwin) const PEEK: u64 = 0x2;
    pub(in crate::kernel::darwin) const DONTROUTE: u64 = 0x4;
    pub(in crate::kernel::darwin) const EOR: u64 = 0x8;
    pub(in crate::kernel::darwin) const TRUNC: u64 = 0x10;
    pub(in crate::kernel::darwin) const CTRUNC: u64 = 0x20;
    pub(in crate::kernel::darwin) const WAITALL: u64 = 0x40;
    pub(in crate::kernel::darwin) const DONTWAIT: u64 = 0x80;
    pub(in crate::kernel::darwin) const NOSIGNAL: u64 = 0x8_0000;
}

/// Linux's `MSG_*`.
pub(super) mod lmsg {
    pub(in crate::kernel::darwin) const OOB: u64 = 0x1;
    pub(in crate::kernel::darwin) const PEEK: u64 = 0x2;
    pub(in crate::kernel::darwin) const DONTROUTE: u64 = 0x4;
    pub(in crate::kernel::darwin) const CTRUNC: u64 = 0x8;
    pub(in crate::kernel::darwin) const TRUNC: u64 = 0x20;
    pub(in crate::kernel::darwin) const DONTWAIT: u64 = 0x40;
    pub(in crate::kernel::darwin) const EOR: u64 = 0x80;
    pub(in crate::kernel::darwin) const WAITALL: u64 = 0x100;
    pub(in crate::kernel::darwin) const NOSIGNAL: u64 = 0x4000;
}

fn flags(d: u64, table: &[(u64, u64)]) -> Result<u64, u64> {
    let d = d & 0xffff_ffff;
    let mut l = 0;
    let mut left = d;
    for &(from, to) in table {
        if d & from != 0 {
            l |= to;
            left &= !from;
        }
    }
    if left == 0 { Ok(l) } else { Err(left) }
}

/// A send call's flags as Linux's, or the bits that have no meaning here
/// (`MSG_EOF` and the rest).
pub(super) fn send_flags(d: u64) -> Result<u64, u64> {
    flags(
        d,
        &[
            (msg::OOB, lmsg::OOB),
            (msg::DONTROUTE, lmsg::DONTROUTE),
            (msg::EOR, lmsg::EOR),
            (msg::DONTWAIT, lmsg::DONTWAIT),
            (msg::NOSIGNAL, lmsg::NOSIGNAL),
        ],
    )
}

/// A receive call's flags as Linux's, or the bits that have no meaning
/// here.
pub(super) fn recv_flags(d: u64) -> Result<u64, u64> {
    flags(
        d,
        &[
            (msg::OOB, lmsg::OOB),
            (msg::PEEK, lmsg::PEEK),
            (msg::WAITALL, lmsg::WAITALL),
            (msg::DONTWAIT, lmsg::DONTWAIT),
        ],
    )
}

/// A received message's flags (Linux's `msg_flags`) as Darwin's.
pub(super) fn msg_flags_from_linux(l: u64) -> u32 {
    let mut d = 0;
    for (from, to) in [
        (lmsg::OOB, msg::OOB),
        (lmsg::EOR, msg::EOR),
        (lmsg::TRUNC, msg::TRUNC),
        (lmsg::CTRUNC, msg::CTRUNC),
    ] {
        if l & from != 0 {
            d |= to;
        }
    }
    d as u32
}

/// `SCM_RIGHTS`, on both.
const SCM_RIGHTS: u32 = 1;
/// A Darwin `cmsghdr`: `cmsg_len` (32 bits), level, type; data follows,
/// each message aligned to 4 bytes.
const CMSG: usize = 12;
/// Linux's: a 64-bit `cmsg_len`, aligned to 8.
const LINUX_CMSG: usize = 16;

/// The Linux control buffer that holds what a Darwin one of `darwin`
/// bytes does: as many descriptors, in one `SCM_RIGHTS` message.
pub(super) fn control_room(darwin: usize) -> usize {
    if darwin < CMSG + 4 {
        return 0;
    }
    LINUX_CMSG + (darwin - CMSG) / 4 * 4
}

/// A message's control data as Linux's. `SCM_RIGHTS` is all a Darwin
/// socket carries (XNU refuses anything else on an `AF_UNIX` socket with
/// `EINVAL`); another message is `Err` with its `(level, type)`.
pub(super) fn control_to_linux(d: &[u8]) -> Result<Vec<u8>, Option<(u32, u32)>> {
    let word = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
    let mut l = Vec::new();
    let mut at = 0;
    while at + CMSG <= d.len() {
        let len = word(at) as usize;
        if len < CMSG || at + len > d.len() {
            return Err(None);
        }
        let (level, kind) = (word(at + 4), word(at + 8));
        if (u64::from(level), kind) != (SOL_SOCKET, SCM_RIGHTS) {
            return Err(Some((level, kind)));
        }
        let data = &d[at + CMSG..at + len];
        l.extend_from_slice(&((LINUX_CMSG + data.len()) as u64).to_le_bytes());
        l.extend_from_slice(&(linux::SOL_SOCKET as u32).to_le_bytes());
        l.extend_from_slice(&SCM_RIGHTS.to_le_bytes());
        l.extend_from_slice(data);
        l.resize(l.len().next_multiple_of(8), 0);
        at += len.next_multiple_of(4);
    }
    Ok(l)
}

/// Received control data (Linux's) as Darwin's, in at most `room` bytes:
/// the bytes, and whether a message didn't fit (`MSG_CTRUNC`).
pub(super) fn control_from_linux(l: &[u8], room: usize) -> (Vec<u8>, bool) {
    let mut d = Vec::new();
    let mut at = 0;
    while at + LINUX_CMSG <= l.len() {
        let len = u64::from_le_bytes(l[at..at + 8].try_into().unwrap()) as usize;
        if len < LINUX_CMSG || at + len > l.len() {
            break;
        }
        let level = u32::from_le_bytes(l[at + 8..at + 12].try_into().unwrap());
        let kind = u32::from_le_bytes(l[at + 12..at + 16].try_into().unwrap());
        let data = &l[at + LINUX_CMSG..at + len];
        at += len.next_multiple_of(8);
        // Descriptors are all a Darwin task's socket is ever handed (it
        // can't ask for credentials or timestamps).
        if (u64::from(level), kind) != (linux::SOL_SOCKET, SCM_RIGHTS) {
            continue;
        }
        if d.len() + CMSG + data.len() > room {
            return (d, true);
        }
        d.extend_from_slice(&((CMSG + data.len()) as u32).to_le_bytes());
        d.extend_from_slice(&(SOL_SOCKET as u32).to_le_bytes());
        d.extend_from_slice(&SCM_RIGHTS.to_le_bytes());
        d.extend_from_slice(data);
        let padded = d.len().next_multiple_of(4).min(room);
        d.resize(padded, 0);
    }
    (d, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_are_translated_by_level_and_family() {
        assert_eq!(lookup(SOL_SOCKET, 0x4, false), Some(Opt::Flag(1, 2, 4)));
        assert_eq!(lookup(SOL_SOCKET, 0x1006, false), Some(Opt::Timeout(20)));
        assert_eq!(lookup(SOL_SOCKET, 0x80, true), Some(Opt::Linger(true)));
        assert_eq!(lookup(SOL_SOCKET, 0x1080, true), Some(Opt::Linger(false)));
        assert_eq!(lookup(SOL_SOCKET, 0x1022, false), Some(Opt::NoSigPipe));
        // Level 0 is the socket's own on AF_UNIX, IP's elsewhere.
        assert_eq!(lookup(0, 1, true), Some(Opt::PeerCred));
        assert_eq!(lookup(0, 3, true), Some(Opt::PeerPid));
        assert_eq!(lookup(0, 3, false), Some(Opt::Same(0, 1)));
        assert_eq!(lookup(0, 4, true), None);
        assert_eq!(lookup(6, 1, false), Some(Opt::Flag(6, 1, 4)));
        assert_eq!(lookup(6, 0x10, false), Some(Opt::Same(6, 4)));
        assert_eq!(lookup(41, 27, false), Some(Opt::Same(41, 26)));
        // What needs a control message or an interface nobody delivers is
        // not known: SO_TIMESTAMP, IP_RECVDSTADDR, IP_BOUND_IF, IP_PKTINFO,
        // TCP_FASTOPEN, IPV6_RECVPKTINFO.
        for (level, name) in [
            (SOL_SOCKET, 0x400),
            (0, 7),
            (0, 25),
            (0, 26),
            (6, 0x105),
            (41, 61),
        ] {
            assert_eq!(lookup(level, name, false), None, "{level} {name:#x}");
        }
        // Linux's own SOL_SOCKET is nothing to a Darwin task.
        assert_eq!(lookup(1, 2, false), None);
    }

    #[test]
    fn message_flags_are_renumbered_and_unknown_ones_named() {
        assert_eq!(send_flags(0x80), Ok(0x40));
        assert_eq!(send_flags(0x8_0000 | 0x8), Ok(0x4000 | 0x80));
        assert_eq!(send_flags(0x100), Err(0x100)); // MSG_EOF
        assert_eq!(recv_flags(0x2 | 0x40 | 0x80), Ok(0x2 | 0x100 | 0x40));
        assert_eq!(recv_flags(0x8_0000), Err(0x8_0000));
        // An `int` argument's high half isn't flags.
        assert_eq!(recv_flags(0xffff_ffff_0000_0002), Ok(2));
        assert_eq!(msg_flags_from_linux(0x20 | 0x8 | 0x80), 0x10 | 0x20 | 0x8);
    }

    #[test]
    fn rights_move_between_the_two_control_layouts() {
        // CMSG_LEN(2 * sizeof(int)) = 20, in a CMSG_SPACE of 20.
        let mut d = Vec::new();
        d.extend_from_slice(&20u32.to_le_bytes());
        d.extend_from_slice(&0xffffu32.to_le_bytes());
        d.extend_from_slice(&1u32.to_le_bytes());
        d.extend_from_slice(&7u32.to_le_bytes());
        d.extend_from_slice(&9u32.to_le_bytes());
        let l = control_to_linux(&d).unwrap();
        assert_eq!(l.len(), 24);
        assert_eq!(&l[..8], &24u64.to_le_bytes());
        assert_eq!(&l[8..16], [1, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(&l[16..], &d[12..]);
        // And back, into exactly the room the sender's layout takes.
        assert_eq!(control_from_linux(&l, 20), (d.clone(), false));
        // One descriptor too few a room: nothing, and truncated.
        assert_eq!(control_from_linux(&l, 16), (Vec::new(), true));
        // Linux's room for a Darwin buffer never holds more than fits back.
        assert_eq!(control_room(20), 24);
        assert_eq!(control_room(16), 20);
        assert_eq!(control_room(15), 0);
        assert_eq!(control_room(12), 0);
        // An odd count pads to 8 for Linux, to 4 for Darwin.
        let one = [&16u32.to_le_bytes()[..], &d[4..16]].concat();
        let l1 = control_to_linux(&one).unwrap();
        assert_eq!(l1.len(), 24);
        assert_eq!(&l1[..8], &20u64.to_le_bytes());
        assert_eq!(control_from_linux(&l1, 64).0, one);
    }

    #[test]
    fn other_control_messages_are_refused() {
        let mut d = Vec::new();
        d.extend_from_slice(&16u32.to_le_bytes());
        d.extend_from_slice(&0xffffu32.to_le_bytes());
        d.extend_from_slice(&3u32.to_le_bytes()); // SCM_CREDS
        d.extend_from_slice(&[0; 4]);
        assert_eq!(control_to_linux(&d), Err(Some((0xffff, 3))));
        // A length past the buffer, or shorter than a header.
        let mut bad = d.clone();
        bad[0] = 64;
        assert_eq!(control_to_linux(&bad), Err(None));
        bad[0] = 4;
        assert_eq!(control_to_linux(&bad), Err(None));
        // Linux credentials (which a Darwin task can't turn on) are dropped.
        let mut l = Vec::new();
        l.extend_from_slice(&28u64.to_le_bytes());
        l.extend_from_slice(&1u32.to_le_bytes());
        l.extend_from_slice(&2u32.to_le_bytes());
        l.extend_from_slice(&[0; 16]);
        assert_eq!(control_from_linux(&l, 64), (Vec::new(), false));
    }
}
