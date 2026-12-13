//! A host-name allowlist end to end, through the guest's system calls and
//! the native backend: names map to a TEST-NET address through a resolver
//! hook, and connections to it reach a listener on this host's loopback, so
//! nothing needs the internet.

use super::{DummyVcpu, Errno, ServiceCtx, call, err, setup, write_sockaddr_in};
use crate::abi::arch::Sysno;
use crate::kernel::egress::{
    Egress, EgressState, HostConn, HostDgram, HostEgress, NameAllowlist, Resolution, qtype,
};
use crate::vcpu::mem::GuestMemory;
use std::io::Read;
use std::net::{IpAddr, TcpListener};
use std::time::{Duration, Instant};

/// TEST-NET-3: what the hook resolves names to.
const SERVER: [u8; 4] = [203, 0, 113, 7];
/// The guest's resolver.
const RESOLVER: [u8; 4] = [1, 1, 1, 1];

/// The native backend, with the test's names resolving to [`SERVER`] and
/// connections to it going to `port` on this host's loopback.
#[derive(Debug)]
struct Mapped {
    port: u16,
    native: bool,
}

impl Mapped {
    fn custom(port: u16) -> Self {
        Self {
            port,
            native: false,
        }
    }
}

impl Egress for Mapped {
    // A handoff keeps the mapped sockets themselves and resumes on the
    // native backend. Other tests exercise custom backend replacement.
    fn save_state(&self) -> EgressState {
        if self.native {
            HostEgress.save_state()
        } else {
            EgressState::default()
        }
    }

    fn connect_tcp(&self, ip: [u8; 16], v6: bool, port: u16) -> std::io::Result<Box<dyn HostConn>> {
        assert!(!v6 && ip[..4] == SERVER && port == 443, "{ip:?} {port}");
        let mut lo = [0u8; 16];
        lo[..4].copy_from_slice(&[127, 0, 0, 1]);
        HostEgress.connect_tcp(lo, false, self.port)
    }
    fn open_udp(&self) -> std::io::Result<Box<dyn HostDgram>> {
        HostEgress.open_udp()
    }
    fn resolve(&self, name: &str, ty: u16) -> Resolution {
        match name {
            "allowed.test" | "other.test" => Resolution::Addresses(vec![IpAddr::from(SERVER)]),
            // Its address only as an HTTPS record's ipv4hint.
            "hinted.test" if ty == qtype::HTTPS => {
                Resolution::Response(crate::kernel::egress::dns::tests::https_answer(
                    1,
                    name,
                    1,
                    "",
                    &[IpAddr::from(SERVER)],
                    300,
                ))
            }
            "hinted.test" => Resolution::Addresses(Vec::new()),
            _ => Resolution::Pass,
        }
    }
}

struct Guest {
    k: crate::kernel::Kernel,
    mem: GuestMemory,
    v: DummyVcpu,
    cx: ServiceCtx,
}

const SA: u64 = 0x1_2000;
const BUF: u64 = 0x1_3000;

impl Guest {
    fn sys(&mut self, n: Sysno, a: [u64; 6]) -> i64 {
        call(&self.k, &mut self.cx, &mut self.mem, &mut self.v, n, a)
    }

    fn socket(&mut self, ty: u64) -> u64 {
        let fd = self.sys(Sysno::Socket, [2, ty, 0, 0, 0, 0]);
        assert!(fd >= 0);
        fd as u64
    }

    /// Ask the guest's resolver for `name`: the rcode and addresses.
    fn lookup(&mut self, name: &str) -> (u8, Vec<IpAddr>) {
        self.lookup_type(name, qtype::A)
    }

    /// The same for a record type `ty`.
    fn lookup_type(&mut self, name: &str, ty: u16) -> (u8, Vec<IpAddr>) {
        const MSG_DONTWAIT: u64 = 0x40;
        let fd = self.socket(2);
        let q = crate::kernel::egress::dns::tests::query(0x4242, name, ty, false);
        self.mem.write(BUF, &q).unwrap();
        write_sockaddr_in(&mut self.mem, SA, RESOLVER, 53);
        let n = self.sys(Sysno::Sendto, [fd, BUF, q.len() as u64, 0, SA, 16]);
        assert_eq!(n, q.len() as i64);
        let n = self.sys(Sysno::Recvfrom, [fd, BUF, 512, MSG_DONTWAIT, 0, 0]);
        assert!(n > 0, "no answer: {n}");
        let m = self.mem.read_vec(BUF, n as usize).unwrap();
        crate::kernel::egress::dns::tests::rcode_and_addrs(&m)
    }

    /// Connect a TCP socket to [`SERVER`]:443, waiting out the handshake.
    fn connect(&mut self) -> u64 {
        let fd = self.socket(1);
        write_sockaddr_in(&mut self.mem, SA, SERVER, 443);
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            self.cx.block = false;
            let r = self.sys(Sysno::Connect, [fd, SA, 16, 0, 0, 0]);
            assert_eq!(r, 0, "connect");
            if !self.cx.block {
                return fd;
            }
            assert!(Instant::now() < deadline, "the connect never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn write(&mut self, fd: u64, data: &[u8]) -> i64 {
        self.mem.write(BUF, data).unwrap();
        self.sys(Sysno::Write, [fd, BUF, data.len() as u64, 0, 0, 0])
    }
}

#[test]
fn an_allowlist_reaches_allowed_names_only() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (mut k, mem, v, cx) = setup();
    let list = NameAllowlist::new().allow("allowed.test").unwrap();
    k.set_egress(Box::new(list.wrap(Box::new(Mapped::custom(port)))));
    let mut g = Guest { k, mem, v, cx };

    // DNS: the allowed name resolves; another is NXDOMAIN.
    assert_eq!(g.lookup("allowed.test"), (0, vec![IpAddr::from(SERVER)]));
    assert_eq!(g.lookup("other.test").0, 3);

    // TLS naming the allowed host reaches the server.
    let hello = crate::kernel::egress::sniff::tests::client_hello_for("allowed.test");
    let fd = g.connect();
    let (mut peer, _) = listener.accept().unwrap();
    assert_eq!(g.write(fd, &hello), hello.len() as i64);
    let mut got = vec![0u8; hello.len()];
    peer.read_exact(&mut got).unwrap();
    assert_eq!(got, hello);

    // The same address asked for another host, or for none: reset, on that
    // write and every later one, and the server never sees a byte.
    for start in [
        crate::kernel::egress::sniff::tests::client_hello_for("other.test"),
        b"GET / HTTP/1.1\r\nHost: other.test\r\n\r\n".to_vec(),
        b"SSH-2.0-x\r\n".to_vec(),
    ] {
        let fd = g.connect();
        let (mut peer, _) = listener.accept().unwrap();
        assert_eq!(g.write(fd, &start), err(Errno::ECONNRESET));
        assert_eq!(g.write(fd, b"more"), err(Errno::ECONNRESET));
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut b = [0u8; 16];
        assert_eq!(
            peer.read(&mut b).unwrap(),
            0,
            "the server saw nothing, then EOF"
        );
    }

    // Plain HTTP kept alive: each request's Host is checked. The allowed
    // ones reach the server; the first naming another host resets the
    // connection, and the server never sees a byte of it.
    let fd = g.connect();
    let (mut peer, _) = listener.accept().unwrap();
    let ok = b"GET /1 HTTP/1.1\r\nHost: allowed.test\r\n\r\n";
    let post = b"POST /2 HTTP/1.1\r\nHost: allowed.test\r\nContent-Length: 4\r\n\r\nbody";
    assert_eq!(g.write(fd, ok), ok.len() as i64);
    assert_eq!(g.write(fd, post), post.len() as i64);
    let mut got = vec![0u8; ok.len() + post.len()];
    peer.read_exact(&mut got).unwrap();
    assert_eq!(got, [&ok[..], &post[..]].concat());
    let bad = b"GET http://other.test/ HTTP/1.1\r\nHost: other.test\r\n\r\n";
    assert_eq!(g.write(fd, bad), err(Errno::ECONNRESET));
    peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut b = [0u8; 16];
    assert_eq!(peer.read(&mut b).unwrap(), 0, "nothing more, then EOF");

    // UDP other than DNS: refused, as by a firewall.
    let fd = g.socket(2);
    write_sockaddr_in(&mut g.mem, SA, SERVER, 443);
    let r = g.sys(Sysno::Sendto, [fd, BUF, 4, 0, SA, 16]);
    assert_eq!(r, err(Errno::EPERM));
}

#[test]
fn an_https_records_hints_are_reachable() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (mut k, mem, v, cx) = setup();
    let list = NameAllowlist::new().allow("hinted.test").unwrap();
    k.set_egress(Box::new(list.wrap(Box::new(Mapped::custom(port)))));
    let mut g = Guest { k, mem, v, cx };

    // No A record: the address is only in the HTTPS record's hint, as a
    // client supporting them (Chrome, curl) would use it.
    assert_eq!(g.lookup("hinted.test"), (0, Vec::new()));
    assert_eq!(g.lookup_type("hinted.test", qtype::HTTPS).0, 0);
    let hello = crate::kernel::egress::sniff::tests::client_hello_for("hinted.test");
    let fd = g.connect();
    let (mut peer, _) = listener.accept().unwrap();
    assert_eq!(g.write(fd, &hello), hello.len() as i64);
    let mut got = vec![0u8; hello.len()];
    peer.read_exact(&mut got).unwrap();
    assert_eq!(got, hello);
}

/// What an allowlist learnt goes into a snapshot (as the snapshot records
/// it) and back into the restored machine's backend: a connection to an
/// address an allowed name resolved to before the snapshot still goes
/// through, without asking DNS again; a backend that wasn't told is refused.
#[test]
fn an_allowlists_resolved_addresses_survive_a_snapshot() {
    use crate::kernel::egress::{EgressState, from_state};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (mut k, mem, v, cx) = setup();
    let list = NameAllowlist::new()
        .allow("allowed.test")
        .unwrap()
        .allow("*.wild.test")
        .unwrap()
        .allow_by_address(true);
    k.set_egress(Box::new(list.wrap(Box::new(Mapped::custom(port)))));
    let mut g = Guest { k, mem, v, cx };
    assert_eq!(g.lookup("allowed.test"), (0, vec![IpAddr::from(SERVER)]));

    // Through the snapshot's own form of it.
    let image = g.k.net.lock().unwrap().plain_image();
    let saved = image.egress.expect("the egress is saved");
    assert_eq!(
        saved.allowlist,
        Some((vec!["allowed.test".into(), "*.wild.test".into()], true))
    );
    let state: EgressState = crate::kernel::net::egress_state(&saved).unwrap();
    assert_eq!(state.allowlist.as_ref(), Some(&list));
    assert_eq!(state.backend, None, "the test's backend is its own");
    assert_eq!(state.remembered.len(), 1);
    assert!(
        from_state(&state).is_none(),
        "an embedder's backend isn't made"
    );

    // The restorer's backend, told what was remembered.
    let restored = list.wrap(Box::new(Mapped::custom(port)));
    restored.load_state(&state);
    let (mut k2, mem, v, cx) = setup();
    k2.set_egress(Box::new(restored));
    let mut g2 = Guest { k: k2, mem, v, cx };
    let fd = g2.connect();
    let (mut peer, _) = listener.accept().unwrap();
    let hello = crate::kernel::egress::sniff::tests::client_hello_for("allowed.test");
    assert_eq!(g2.write(fd, &hello), hello.len() as i64);
    let mut got = vec![0u8; hello.len()];
    peer.read_exact(&mut got).unwrap();
    assert_eq!(got, hello);

    // One that wasn't: nothing resolved there as far as it knows.
    let (mut k3, mem, v, cx) = setup();
    k3.set_egress(Box::new(list.wrap(Box::new(Mapped::custom(port)))));
    let mut g3 = Guest { k: k3, mem, v, cx };
    let fd = g3.socket(1);
    write_sockaddr_in(&mut g3.mem, SA, SERVER, 443);
    let r = g3.sys(Sysno::Connect, [fd, SA, 16, 0, 0, 0]);
    assert_eq!(r, err(Errno::ECONNREFUSED));

    // nixvm's own host backend is made again, list and memory included.
    let mut host = state.clone();
    host.backend = Some("host".into());
    let made = from_state(&host).expect("the host backend is made again");
    let again = made.save_state();
    assert_eq!(again.backend.as_deref(), Some("host"));
    assert_eq!(again.allowlist, host.allowlist);
    assert_eq!(again.remembered.len(), 1);
    assert_eq!(again.remembered[0].name, "allowed.test");
}

#[cfg(any(unix, nixvm_linux))]
#[test]
fn handoff_keeps_the_open_tcp_stream_and_allowlist_filters() {
    use super::handoff::{checkpoint, restore};
    use std::io::Write;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (mut k, mem, v, cx) = setup();
    let list = NameAllowlist::new().allow("allowed.test").unwrap();
    let mapped = Mapped {
        port: listener.local_addr().unwrap().port(),
        native: true,
    };
    k.set_egress(Box::new(list.wrap(Box::new(mapped))));
    let mut g = Guest { k, mem, v, cx };
    assert_eq!(g.lookup("allowed.test"), (0, vec![IpAddr::from(SERVER)]));
    let fd = g.connect();
    let (mut peer, _) = listener.accept().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();

    // Leave a synthesized DNS response unread in the interceptor.
    let dns = g.socket(2);
    let q = crate::kernel::egress::dns::tests::query(42, "other.test", qtype::A, false);
    g.mem.write(BUF, &q).unwrap();
    write_sockaddr_in(&mut g.mem, SA, RESOLVER, 53);
    assert_eq!(
        g.sys(Sysno::Sendto, [dns, BUF, q.len() as u64, 0, SA, 16]),
        q.len() as i64
    );

    // Mid-header, then mid-body. A failed attempt cannot empty the source
    // buffers or consume the data which arrived at the host.
    let head = b"POST / HTTP/1.1\r\nHost: allow";
    let rest = b"ed.test\r\nContent-Length: 4\r\n\r\nab";
    assert_eq!(g.write(fd, head), head.len() as i64);
    peer.write_all(b"before").unwrap();
    {
        let mut net = g.k.net.lock().unwrap();
        let (image, mut fds) = checkpoint(&mut net);
        assert_eq!(fds.len(), 3);
        fds.swap(0, 1);
        assert!(restore(&image, fds).is_err());
        let (image, fds) = checkpoint(&mut net);
        let stream = image
            .socks
            .iter()
            .flatten()
            .find_map(|s| s.host.as_ref())
            .unwrap();
        assert!(stream.unread.0.is_empty() && stream.tunnel.is_none());
        assert!(stream.handoff.is_some());
        *net = restore(&image, fds).unwrap();
    }
    let n = g.sys(Sysno::Recvfrom, [dns, BUF, 512, 0x40, 0, 0]);
    assert!(n > 0);
    let reply = g.mem.read_vec(BUF, n as usize).unwrap();
    assert_eq!(
        crate::kernel::egress::dns::tests::rcode_and_addrs(&reply).0,
        3
    );

    assert_eq!(g.write(fd, rest), rest.len() as i64);
    {
        let mut net = g.k.net.lock().unwrap();
        let (image, fds) = checkpoint(&mut net);
        peer.write_all(b" during").unwrap();
        *net = restore(&image, fds).unwrap();
    }
    assert_eq!(g.write(fd, b"cd"), 2);
    let expected = [&head[..], &rest[..], b"cd"].concat();
    let mut received = vec![0; expected.len()];
    peer.read_exact(&mut received).unwrap();
    assert_eq!(received, expected);

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut got = Vec::new();
    while got.len() < 13 {
        assert!(Instant::now() < deadline);
        let n = g.sys(Sysno::Recvfrom, [fd, BUF, 32, 0x40, 0, 0]);
        if n == err(Errno::EAGAIN) {
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        assert!(n > 0);
        got.extend(g.mem.read_vec(BUF, n as usize).unwrap());
    }
    assert_eq!(got, b"before during");
    assert_eq!(
        g.write(fd, b"GET / HTTP/1.1\r\nHost: other.test\r\n\r\n"),
        err(Errno::ECONNRESET)
    );
    assert_eq!(peer.read(&mut [0u8; 1]).unwrap(), 0);
}

#[test]
fn a_routed_container_uses_the_same_nat_and_allowlist() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (mut k, mem, v, mut cx) = setup();
    let list = NameAllowlist::new().allow("allowed.test").unwrap();
    let mapped = Mapped {
        port: listener.local_addr().unwrap().port(),
        native: true,
    };
    k.set_egress(Box::new(list.wrap(Box::new(mapped))));
    super::bridge::setup_bridge(&mut k.net.lock().unwrap());
    cx.cur.ns.net = 1;
    let mut g = Guest { k, mem, v, cx };
    assert_eq!(g.lookup("allowed.test"), (0, vec![IpAddr::from(SERVER)]));
    assert_eq!(g.lookup("other.test").0, 3);
    let udp = g.socket(2);
    write_sockaddr_in(&mut g.mem, SA, SERVER, 443);
    assert_eq!(
        g.sys(Sysno::Sendto, [udp, BUF, 4, 0, SA, 16]),
        err(Errno::EPERM)
    );
    let stream = g.connect();
    let (mut peer, _) = listener.accept().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();

    #[cfg(any(unix, nixvm_linux))]
    {
        let mut net = g.k.net.lock().unwrap();
        let (image, fds) = super::handoff::checkpoint(&mut net);
        *net = super::handoff::restore(&image, fds).unwrap();
    }

    let request = b"GET / HTTP/1.1\r\nHost: allowed.test\r\n\r\n";
    assert_eq!(g.write(stream, request), request.len() as i64);
    let mut got = vec![0; request.len()];
    peer.read_exact(&mut got).unwrap();
    assert_eq!(got, request);

    super::bridge::detach(&mut g.k.net.lock().unwrap());
    assert_eq!(g.write(stream, request), err(Errno::ECONNRESET));
    assert_eq!(
        g.sys(Sysno::Sendto, [udp, BUF, 4, 0, SA, 16]),
        err(Errno::ENETUNREACH)
    );
}
