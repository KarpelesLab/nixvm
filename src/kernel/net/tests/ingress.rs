//! Connections from outside ([`super::super::ingress`]) as a guest's socket
//! calls see them, and as the opener does. Nothing here touches a host
//! socket.

use std::io::{ErrorKind, Read, Write};

use super::super::ingress::{SOMAXCONN, STREAM_CAPACITY};
use super::{
    DummyVcpu, Errno, GuestMemory, Kernel, Refused, ServiceCtx, Sysno, call, err, read_port, setup,
    write_sockaddr_in, write_sockaddr_in6,
};

const SA: u64 = 0x1_1000;
const LEN: u64 = 0x1_1100;
const BUF: u64 = 0x1_2000;

struct Guest {
    k: Kernel,
    mem: GuestMemory,
    v: DummyVcpu,
    cx: ServiceCtx,
}

impl Guest {
    fn new() -> Self {
        let (k, mem, v, cx) = setup();
        Self { k, mem, v, cx }
    }

    fn sys(&mut self, n: Sysno, a: [u64; 6]) -> i64 {
        self.cx.block = false;
        call(&self.k, &mut self.cx, &mut self.mem, &mut self.v, n, a)
    }

    /// A socket listening on IPv4 `ip`:`port` with `backlog`.
    fn listen4(&mut self, ip: [u8; 4], port: u16, backlog: u64) -> u64 {
        let fd = self.sys(Sysno::Socket, [2, 1, 0, 0, 0, 0]) as u64;
        write_sockaddr_in(&mut self.mem, SA, ip, port);
        assert_eq!(self.sys(Sysno::Bind, [fd, SA, 16, 0, 0, 0]), 0);
        assert_eq!(self.sys(Sysno::Listen, [fd, backlog, 0, 0, 0, 0]), 0);
        fd
    }

    /// `accept`, and the peer address it gave as (family, port, bytes).
    fn accept(&mut self, fd: u64) -> (i64, Vec<u8>) {
        self.mem.write(LEN, &28u32.to_le_bytes()).unwrap();
        let r = self.sys(Sysno::Accept, [fd, SA, LEN, 0, 0, 0]);
        let n = self.mem.read_u32(LEN).unwrap() as usize;
        (r, self.mem.read_vec(SA, n.min(28)).unwrap())
    }

    fn name(&mut self, n: Sysno, fd: u64) -> Vec<u8> {
        self.mem.write(LEN, &28u32.to_le_bytes()).unwrap();
        assert_eq!(self.sys(n, [fd, SA, LEN, 0, 0, 0]), 0);
        let len = self.mem.read_u32(LEN).unwrap() as usize;
        self.mem.read_vec(SA, len.min(28)).unwrap()
    }

    fn write(&mut self, fd: u64, data: &[u8]) -> i64 {
        self.mem.write(BUF, data).unwrap();
        self.sys(Sysno::Write, [fd, BUF, data.len() as u64, 0, 0, 0])
    }

    fn read(&mut self, fd: u64, max: usize) -> Result<Vec<u8>, i64> {
        let r = self.sys(Sysno::Read, [fd, BUF, max as u64, 0, 0, 0]);
        if r < 0 || self.cx.block {
            return Err(if self.cx.block { 0 } else { r });
        }
        Ok(self.mem.read_vec(BUF, r as usize).unwrap())
    }
}

/// A `sockaddr_in`'s address bytes.
fn v4(sa: &[u8]) -> [u8; 4] {
    assert_eq!(u16::from_le_bytes([sa[0], sa[1]]), 2, "AF_INET");
    [sa[4], sa[5], sa[6], sa[7]]
}

fn port(sa: &[u8]) -> u16 {
    u16::from_be_bytes([sa[2], sa[3]])
}

#[test]
fn a_connection_from_outside_is_accepted_echoes_and_half_closes() {
    let mut g = Guest::new();
    let way_in = g.k.ingress();
    let srv = g.listen4([0, 0, 0, 0], 8080, 16);
    assert!(way_in.listening(8080) && !way_in.listening(8081));

    let mut out = way_in.connect(8080).unwrap();
    out.set_nonblocking(true);
    assert_eq!(way_in.connections(), 1);
    let (conn, peer) = g.accept(srv);
    assert!(conn >= 0, "accept: {conn}");
    let conn = conn as u64;
    // No peer of its own: the gateway, from an ephemeral port.
    assert_eq!(v4(&peer), [10, 0, 2, 2]);
    assert!(port(&peer) >= 32768);
    assert_eq!(out.shown_peer().port(), port(&peer));
    let name = g.name(Sysno::Getpeername, conn);
    assert_eq!((v4(&name), port(&name)), (v4(&peer), port(&peer)));
    // Where it arrived: the port listened on, at the guest's loopback (this
    // VM has no link).
    let name = g.name(Sysno::Getsockname, conn);
    assert_eq!((v4(&name), port(&name)), ([127, 0, 0, 1], 8080));

    // Nothing yet: the guest's read would wait.
    assert_eq!(g.read(conn, 16), Err(0));
    assert_eq!(out.write(b"ping").unwrap(), 4);
    assert_eq!(g.read(conn, 16).unwrap(), b"ping");
    assert_eq!(g.write(conn, b"pong"), 4);
    let mut buf = [0u8; 16];
    assert_eq!(out.read(&mut buf).unwrap(), 4);
    assert_eq!(&buf[..4], b"pong");
    assert_eq!(
        out.try_read(&mut buf).unwrap_err().kind(),
        ErrorKind::WouldBlock
    );

    // The outside half-closes: the guest reads the end, and still writes.
    out.shutdown_write();
    assert_eq!(g.read(conn, 16).unwrap(), b"");
    assert_eq!(g.write(conn, b"late"), 4);
    assert_eq!(out.read(&mut buf).unwrap(), 4);
    assert_eq!(
        out.try_write(b"x").unwrap_err().kind(),
        ErrorKind::BrokenPipe
    );
    // The guest half-closes in turn: the outside reads the end.
    assert_eq!(g.sys(Sysno::Shutdown, [conn, 1, 0, 0, 0, 0]), 0);
    assert_eq!(out.try_read(&mut buf).unwrap(), 0);
    assert_eq!(g.sys(Sysno::Close, [conn, 0, 0, 0, 0, 0]), 0);
    assert_eq!(way_in.connections(), 0);
}

#[test]
fn the_peer_is_shown_as_itself_unless_the_guest_could_take_it_for_its_own() {
    let mut g = Guest::new();
    let way_in = g.k.ingress();
    let srv = g.listen4([127, 0, 0, 1], 80, 16);
    for (from, shown) in [
        ("203.0.113.9:4242", ([203, 0, 113, 9], 4242)),
        ("192.168.1.7:5000", ([192, 168, 1, 7], 5000)),
        // The host's loopback is not the guest's.
        ("127.0.0.1:6000", ([10, 0, 2, 2], 6000)),
        ("0.0.0.0:6001", ([10, 0, 2, 2], 6001)),
        // An IPv6 peer of an IPv4 listener has no IPv4 name.
        ("[2001:db8::1]:7000", ([10, 0, 2, 2], 7000)),
        ("[::1]:7001", ([10, 0, 2, 2], 7001)),
        // An IPv4-mapped one is that IPv4 peer.
        ("[::ffff:198.51.100.3]:7002", ([198, 51, 100, 3], 7002)),
    ] {
        let out = way_in.connect_from(80, from.parse().unwrap()).unwrap();
        let (conn, peer) = g.accept(srv);
        assert!(conn >= 0);
        assert_eq!((v4(&peer), port(&peer)), shown, "{from}");
        // It arrived at the address listened on.
        let name = g.name(Sysno::Getsockname, conn as u64);
        assert_eq!((v4(&name), port(&name)), ([127, 0, 0, 1], 80));
        drop(out);
        assert_eq!(g.sys(Sysno::Close, [conn as u64, 0, 0, 0, 0, 0]), 0);
    }
}

#[test]
fn ipv6_and_dual_stack_listeners_take_connections_in_their_family() {
    let mut g = Guest::new();
    let way_in = g.k.ingress();
    // `::`, taking IPv4 too.
    let srv = g.sys(Sysno::Socket, [10, 1, 0, 0, 0, 0]) as u64;
    write_sockaddr_in6(&mut g.mem, SA, [0; 16], 443);
    assert_eq!(g.sys(Sysno::Bind, [srv, SA, 28, 0, 0, 0]), 0);
    assert_eq!(g.sys(Sysno::Listen, [srv, 8, 0, 0, 0, 0]), 0);

    let _a = way_in
        .connect_from(443, "[2001:db8::5]:1111".parse().unwrap())
        .unwrap();
    let (conn, peer) = g.accept(srv);
    assert!(conn >= 0);
    assert_eq!(u16::from_le_bytes([peer[0], peer[1]]), 10, "AF_INET6");
    let mut want = [0u8; 16];
    want[..4].copy_from_slice(&[0x20, 0x01, 0x0d, 0xb8]);
    want[15] = 5;
    assert_eq!((&peer[8..24], read_port(&g.mem, SA)), (&want[..], 1111));
    let name = g.name(Sysno::Getsockname, conn as u64);
    let mut lo = [0u8; 16];
    lo[15] = 1;
    assert_eq!((&name[8..24], port(&name)), (&lo[..], 443));

    // An IPv4 peer arrives IPv4-mapped.
    let _b = way_in
        .connect_from(443, "203.0.113.9:2222".parse().unwrap())
        .unwrap();
    let (conn, peer) = g.accept(srv);
    assert!(conn >= 0);
    let mut mapped = [0u8; 16];
    mapped[10..].copy_from_slice(&[0xff, 0xff, 203, 0, 113, 9]);
    assert_eq!((&peer[8..24], port(&peer)), (&mapped[..], 2222));
    // The host's `::1` is shown as the IPv6 gateway.
    let _c = way_in
        .connect_from(443, "[::1]:3333".parse().unwrap())
        .unwrap();
    let (conn, peer) = g.accept(srv);
    assert!(conn >= 0);
    let gw = [0xfd, 0, 0x6e, 0x78, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2];
    assert_eq!((&peer[8..24], port(&peer)), (&gw[..], 3333));
}

#[test]
fn refused_when_nobody_listens_when_the_queue_is_full_and_at_the_limit() {
    let mut g = Guest::new();
    let way_in = g.k.ingress();
    assert_eq!(way_in.connect(9000).unwrap_err(), Refused::NotListening);
    // Bound and not listening is not listening.
    let fd = g.sys(Sysno::Socket, [2, 1, 0, 0, 0, 0]) as u64;
    write_sockaddr_in(&mut g.mem, SA, [0, 0, 0, 0], 9000);
    assert_eq!(g.sys(Sysno::Bind, [fd, SA, 16, 0, 0, 0]), 0);
    assert_eq!(way_in.connect(9000).unwrap_err(), Refused::NotListening);
    // A backlog of 2 queues three, as Linux counts.
    assert_eq!(g.sys(Sysno::Listen, [fd, 2, 0, 0, 0, 0]), 0);
    let held: Vec<_> = (0..3).map(|_| way_in.connect(9000).unwrap()).collect();
    assert_eq!(way_in.connect(9000).unwrap_err(), Refused::BacklogFull);
    assert_eq!(way_in.connections(), 3);
    // One accepted leaves room for one more.
    let (conn, _) = g.accept(fd);
    assert!(conn >= 0);
    let more = way_in.connect(9000).unwrap();
    assert_eq!(way_in.connect(9000).unwrap_err(), Refused::BacklogFull);

    // The VM's own limit, counting queued and accepted ones alike.
    assert_eq!(g.sys(Sysno::Listen, [fd, 100, 0, 0, 0, 0]), 0);
    way_in.set_limit(Some(5));
    let fifth = way_in.connect(9000).unwrap();
    assert_eq!(
        way_in.connect(9000).unwrap_err(),
        Refused::TooManyConnections
    );
    // A closed one makes room: closed by the guest, that is (the outside's
    // end going away leaves the guest's socket open, at its end of stream).
    drop(fifth);
    assert_eq!(
        way_in.connect(9000).unwrap_err(),
        Refused::TooManyConnections
    );
    assert_eq!(g.sys(Sysno::Close, [conn as u64, 0, 0, 0, 0, 0]), 0);
    let _again = way_in.connect(9000).unwrap();
    drop((held, more));

    // Closing the listener resets what still waited on it.
    let mut waiting = way_in.connect(9000);
    assert_eq!(waiting.as_ref().unwrap_err(), &Refused::TooManyConnections);
    way_in.set_limit(None);
    waiting = way_in.connect(9000);
    let mut waiting = waiting.unwrap();
    assert_eq!(g.sys(Sysno::Close, [fd, 0, 0, 0, 0, 0]), 0);
    let mut b = [0u8; 1];
    assert_eq!(
        waiting.try_read(&mut b).unwrap_err().kind(),
        ErrorKind::ConnectionReset
    );
    assert_eq!(way_in.connect(9000).unwrap_err(), Refused::NotListening);
}

#[test]
fn neither_side_buffers_more_than_the_stream_holds() {
    let mut g = Guest::new();
    let way_in = g.k.ingress();
    let srv = g.listen4([0, 0, 0, 0], 7, SOMAXCONN as u64);
    let used = g.k.memory_quota.used();
    let mut out = way_in.connect(7).unwrap();
    out.set_nonblocking(true);
    // Charged for its queues and its slot from the start, whatever is sent.
    let charged = g.k.memory_quota.used() - used;
    assert!(charged >= 2 * STREAM_CAPACITY as u64, "{charged}");
    let (conn, _) = g.accept(srv);
    let conn = conn as u64;

    // A guest that never reads: the opener is told to wait, at the bound.
    let chunk = [0x5au8; 4096];
    let mut sent = 0;
    loop {
        match out.write(&chunk) {
            Ok(n) => sent += n,
            Err(e) => {
                assert_eq!(e.kind(), ErrorKind::WouldBlock);
                break;
            }
        }
        assert!(sent <= STREAM_CAPACITY, "grew past its bound: {sent}");
    }
    assert_eq!(sent, STREAM_CAPACITY);
    assert_eq!(out.buffered(), (STREAM_CAPACITY, 0));
    assert_eq!(g.k.memory_quota.used() - used, charged);
    // The guest reads some: that much room again, and no more.
    assert_eq!(g.read(conn, 1000).unwrap().len(), 1000);
    assert_eq!(out.write(&chunk).unwrap(), 1000);

    // An opener that never reads: the guest's write waits, at the bound.
    let mut wrote = 0u64;
    loop {
        g.mem.write(BUF, &chunk).unwrap();
        let r = g.sys(Sysno::Write, [conn, BUF, 4096, 0, 0, 0]);
        if g.cx.block {
            break;
        }
        assert!(r > 0, "write: {r}");
        wrote += r as u64;
        assert!(wrote <= STREAM_CAPACITY as u64);
    }
    g.cx.cur.io_progress = 0;
    assert_eq!(out.buffered().1, STREAM_CAPACITY);
    // Nonblocking, it is told so instead.
    assert_eq!(g.sys(Sysno::Fcntl, [conn, 4, 0o4000, 0, 0, 0]), 0);
    assert_eq!(g.write(conn, b"more"), err(Errno::EAGAIN));
    let mut sink = vec![0u8; STREAM_CAPACITY];
    assert_eq!(out.read(&mut sink).unwrap(), STREAM_CAPACITY);
    assert_eq!(g.write(conn, b"more"), 4);

    // Closed on both sides, nothing stays charged.
    assert_eq!(g.sys(Sysno::Close, [conn, 0, 0, 0, 0, 0]), 0);
    drop(out);
    assert_eq!(g.k.memory_quota.used(), used);
}

#[test]
fn many_short_connections_use_one_slot_and_leave_nothing_charged() {
    let mut g = Guest::new();
    let way_in = g.k.ingress();
    let srv = g.listen4([0, 0, 0, 0], 80, 16);
    let used = g.k.memory_quota.used();
    let mut slots = 0;
    for i in 0..500u32 {
        let mut out = way_in.connect(80).unwrap();
        out.set_nonblocking(true);
        let (conn, _) = g.accept(srv);
        let conn = conn as u64;
        let msg = i.to_le_bytes();
        assert_eq!(out.write(&msg).unwrap(), 4);
        assert_eq!(g.read(conn, 16).unwrap(), msg);
        assert_eq!(g.write(conn, &msg), 4);
        assert_eq!(g.sys(Sysno::Close, [conn, 0, 0, 0, 0, 0]), 0);
        let mut back = [0u8; 8];
        assert_eq!(out.read(&mut back).unwrap(), 4);
        assert_eq!(out.read(&mut back).unwrap(), 0);
        let now = g.k.net.lock().unwrap().socks.len();
        if i == 0 {
            slots = now;
        }
        assert_eq!(now, slots, "the socket table grew at connection {i}");
    }
    assert_eq!(way_in.connections(), 0);
    assert_eq!(g.k.memory_quota.used(), used);
}

#[test]
fn a_zero_linger_close_resets_and_a_closed_opener_fails_the_guests_writes() {
    let mut g = Guest::new();
    let way_in = g.k.ingress();
    let srv = g.listen4([0, 0, 0, 0], 80, 16);

    let mut out = way_in.connect(80).unwrap();
    let (conn, _) = g.accept(srv);
    let conn = conn as u64;
    assert_eq!(g.write(conn, b"unread"), 6);
    // SO_LINGER {on, 0}: close resets.
    g.mem.write(BUF, &[1, 0, 0, 0, 0, 0, 0, 0]).unwrap();
    assert_eq!(g.sys(Sysno::Setsockopt, [conn, 1, 13, BUF, 8, 0]), 0);
    assert_eq!(g.sys(Sysno::Close, [conn, 0, 0, 0, 0, 0]), 0);
    let mut b = [0u8; 8];
    assert_eq!(
        out.try_read(&mut b).unwrap_err().kind(),
        ErrorKind::ConnectionReset
    );
    assert_eq!(
        out.try_write(b"x").unwrap_err().kind(),
        ErrorKind::ConnectionReset
    );

    // The opener goes away: the guest reads what it sent, then the end, and
    // its writes fail.
    let mut out = way_in.connect(80).unwrap();
    let (conn, _) = g.accept(srv);
    let conn = conn as u64;
    assert_eq!(out.try_write(b"bye").unwrap(), 3);
    drop(out);
    assert_eq!(g.read(conn, 16).unwrap(), b"bye");
    assert_eq!(g.read(conn, 16).unwrap(), b"");
    assert_eq!(g.write(conn, b"x"), err(Errno::ECONNRESET));
}

/// The handles outlive the VM: once its kernel is gone, a connection the
/// guest never closed ends for its opener (which would wait for ever
/// otherwise: the handles keep the socket table), nothing stays charged and
/// nothing more comes in.
#[test]
fn the_end_of_the_vm_closes_what_came_in_and_refuses_the_rest() {
    let mut g = Guest::new();
    let way_in = g.k.ingress();
    let srv = g.listen4([0, 0, 0, 0], 7, 8);
    let quota = std::sync::Arc::clone(&g.k.memory_quota);
    let used = quota.used();
    let mut accepted = way_in.connect(7).unwrap();
    let mut queued = way_in.connect(7).unwrap();
    let (conn, _) = g.accept(srv);
    assert_eq!(g.write(conn as u64, b"last words"), 10);
    assert_eq!(way_in.connections(), 2);
    assert!(way_in.listening(7));

    let Guest { k, .. } = g;
    drop(k);
    assert_eq!(way_in.connections(), 0);
    assert!(!way_in.listening(7));
    assert_eq!(way_in.connect(7).unwrap_err(), Refused::NotListening);
    // What the guest wrote, then the end; these reads wait for the guest,
    // and there is none.
    let mut said = String::new();
    accepted.read_to_string(&mut said).unwrap();
    assert_eq!(said, "last words");
    assert_eq!(queued.read(&mut [0; 8]).unwrap(), 0);
    assert_eq!(
        accepted.write(b"anyone?").unwrap_err().kind(),
        ErrorKind::BrokenPipe
    );
    drop((accepted, queued));
    assert_eq!(quota.used(), used);
}

#[test]
fn a_listener_elsewhere_than_the_first_namespaces_loopback_is_not_reached() {
    let mut g = Guest::new();
    let way_in = g.k.ingress();
    // Another loopback address than the one a connection arrives at.
    let _fd = g.listen4([127, 0, 0, 2], 81, 16);
    assert_eq!(way_in.connect(81).unwrap_err(), Refused::NotListening);
    // A new network namespace's listener.
    assert_eq!(g.sys(Sysno::Unshare, [0x4000_0000, 0, 0, 0, 0, 0]), 0);
    let fd = g.sys(Sysno::Socket, [2, 1, 0, 0, 0, 0]) as u64;
    write_sockaddr_in(&mut g.mem, SA, [0, 0, 0, 0], 82);
    assert_eq!(g.sys(Sysno::Bind, [fd, SA, 16, 0, 0, 0]), 0);
    assert_eq!(g.sys(Sysno::Listen, [fd, 8, 0, 0, 0, 0]), 0);
    assert_eq!(way_in.connect(82).unwrap_err(), Refused::NotListening);
    assert!(!way_in.listening(82));
}

#[test]
fn the_egress_policy_and_its_changes_are_nothing_to_an_inbound_connection() {
    let mut g = Guest::new();
    let way_in = g.k.ingress();
    let srv = g.listen4([0, 0, 0, 0], 80, 16);
    let mut out = way_in
        .connect_from(80, "203.0.113.9:4242".parse().unwrap())
        .unwrap();
    out.set_nonblocking(true);
    let (conn, _) = g.accept(srv);
    let conn = conn as u64;
    // No backend at all, then one installed (a policy change resets what
    // the guest had open to the outside), then routes reconciled.
    {
        let mut net = g.k.net.lock().unwrap();
        net.set_egress(Box::new(crate::kernel::egress::HostEgress));
        net.reconcile_routes();
    }
    assert_eq!(out.write(b"still").unwrap(), 5);
    assert_eq!(g.read(conn, 16).unwrap(), b"still");
    assert_eq!(g.write(conn, b"here"), 4);
    let mut b = [0u8; 8];
    assert_eq!(out.read(&mut b).unwrap(), 4);
    // And it gave the guest no way out: the peer's address is as
    // unreachable as it was (no route for a guest with no backend).
    let mut g2 = Guest::new();
    let way2 = g2.k.ingress();
    let srv2 = g2.listen4([0, 0, 0, 0], 80, 16);
    let _o = way2
        .connect_from(80, "203.0.113.9:4242".parse().unwrap())
        .unwrap();
    let (c2, _) = g2.accept(srv2);
    assert!(c2 >= 0);
    let fd = g2.sys(Sysno::Socket, [2, 1, 0, 0, 0, 0]) as u64;
    write_sockaddr_in(&mut g2.mem, SA, [203, 0, 113, 9], 4242);
    assert_eq!(
        g2.sys(Sysno::Connect, [fd, SA, 16, 0, 0, 0]),
        -i64::from(Errno::ENETUNREACH.0)
    );
    write_sockaddr_in(&mut g2.mem, SA, [10, 0, 2, 2], 4242);
    assert_eq!(
        g2.sys(Sysno::Connect, [fd, SA, 16, 0, 0, 0]),
        -i64::from(Errno::ENETUNREACH.0)
    );
}

#[test]
fn published_ports_block_a_snapshot_by_name_and_inbound_ones_come_back_reset() {
    let mut g = Guest::new();
    let way_in = g.k.ingress();
    assert_eq!(g.k.net.lock().unwrap().snapshot_blocker(), None);
    way_in.published(2);
    let why = g.k.net.lock().unwrap().snapshot_blocker().unwrap();
    assert!(why.contains("published ports"), "{why}");
    way_in.published(-2);
    assert_eq!(g.k.net.lock().unwrap().snapshot_blocker(), None);

    // With none published, an inbound connection is a host connection: it
    // is saved with what it had received, and comes back reset.
    let srv = g.listen4([0, 0, 0, 0], 80, 16);
    let mut out = way_in.connect(80).unwrap();
    let (conn, _) = g.accept(srv);
    assert!(conn >= 0);
    assert_eq!(out.try_write(b"unread").unwrap(), 6);
    let image = g.k.net.lock().unwrap().test_image(false);
    let mut back = super::Net::default();
    back.load_image(&image).unwrap();
    let host = image.socks[conn_slot(&image)].as_ref().unwrap();
    assert_eq!(host.host.as_ref().unwrap().unread.0, b"unread");
    assert!(back.snapshot_blocker().is_none());
}

/// The slot of the one host connection in `image`.
fn conn_slot(image: &crate::snapshot::image::NetImage) -> usize {
    image
        .socks
        .iter()
        .position(|s| s.as_ref().is_some_and(|s| s.kind == "host"))
        .unwrap()
}
