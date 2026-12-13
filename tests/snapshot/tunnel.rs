//! Migrate a real guest through the scheduler, using an in-memory peer.
//! No host networking is involved. The server accepts just once.
use super::*;
use nixvm::sandbox::Sandbox;
use nixvm::tunnel::{Lease, Tunnel};
use pktkit::vclient::{Client, ClientConfig};
use pktkit::{IpPrefix, L3Device, Packet};

struct FailFlush;

impl Write for FailFlush {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        Ok(b.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
}

#[test]
fn pktkit_tunnel_keeps_tcp_streams_and_udp_endpoints() {
    let Some(elf) = program("snap_tunnel") else {
        return;
    };
    let Boot {
        mut kernel,
        vcpu,
        mem,
        out,
        _backend,
    } = boot(&elf, backend("interp").unwrap(), 2);
    let tunnel = Tunnel::new();
    let lease = Lease {
        v4: Some(("192.0.2.3".parse().unwrap(), 24)),
        v6: Some(("2001:db8::3".parse().unwrap(), 64)),
        mtu: 1400,
    };
    tunnel.up(lease);
    kernel.set_egress(tunnel.egress());
    let peer = Client::new(
        ClientConfig::default().prefix(IpPrefix::new("203.0.113.7".parse().unwrap(), 24)),
    );
    let inbound = Arc::new(Mutex::new(Vec::new()));
    let packets = inbound.clone();
    peer.set_handler(Arc::new(move |p: &Packet| {
        packets.lock().unwrap().push(p.as_bytes().to_vec());
        Ok(())
    }));
    let deliver = |t: &Tunnel| {
        for p in inbound.lock().unwrap().drain(..) {
            t.inject(&p);
        }
    };
    let listener = peer.listen_tcp(443).unwrap();
    listener.set_nonblocking(true);
    let handle = kernel.snapshot_handle();
    let snap = Out::default();
    let mut buf = [0u8; 32];
    let accepted = std::thread::scope(|s| {
        let run = s.spawn(|| kernel.run(vcpu, mem));
        let start = Instant::now();
        let mut conn = None;
        let accepted = loop {
            for p in tunnel.take_outbound() {
                peer.send(Packet::from_slice(&p)).unwrap();
            }
            deliver(&tunnel);
            if conn.is_none()
                && let Ok(c) = listener.accept()
            {
                c.set_nonblocking(true);
                conn = Some(c);
            }
            if let Some(c) = &conn
                && let Ok(n) = c.read(&mut buf)
            {
                assert_eq!(&buf[..n], b"hi");
                break conn.unwrap();
            }
            assert!(
                !run.is_finished() && start.elapsed() < Duration::from_secs(10),
                "{}",
                out.text()
            );
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(accepted.write(b"hello").unwrap(), 5);
        deliver(&tunnel);
        // From here on both the next TCP send and an unanswered UDP
        // datagram are queued on the link while the guest waits for a reply.
        wait_ready(&out);
        assert!(matches!(
            handle.request(Box::new(FailFlush), SnapshotOptions::default(), true),
            Err(SnapshotError::Io(_))
        ));
        assert_eq!(tunnel.lease(), Some(lease));
        handle
            .request(Box::new(std::io::sink()), SnapshotOptions::default(), false)
            .unwrap();
        assert_eq!(tunnel.lease(), Some(lease));
        assert!(tunnel.has_outbound());
        handle
            .request(Box::new(snap.clone()), SnapshotOptions::default(), true)
            .unwrap();
        assert!(matches!(run.join().unwrap(), Err(VcpuError::Stopped)));
        accepted
    });
    drop(kernel);
    assert_eq!(tunnel.lease(), None);
    assert!(!tunnel.has_outbound());
    let snap = snap.0.lock().unwrap().clone();
    let options = || RestoreOptions::default().backend(backend("interp").unwrap());
    let mut restored = Kernel::restore(&snap[..], options()).unwrap();
    let live = restored.kernel.tunnel().expect("saved tunnel");
    assert_eq!(live.lease(), Some(lease));
    let mut udp = None;
    for p in live.take_outbound() {
        if Packet::from_slice(&p).udp().is_some() {
            assert_eq!(&p[28..], b"echo");
            udp = Some(p);
        } else {
            assert_eq!(p[33] & 7, 0, "no second SYN, FIN or reset");
            peer.send(Packet::from_slice(&p)).unwrap();
        }
    }
    let n = accepted.read(&mut buf).unwrap();
    assert_eq!(&buf[..n], b"out");
    assert_eq!(accepted.write(b"next!").unwrap(), 5);
    deliver(&live);
    let mut reply = udp.expect("pending UDP packet");
    let port = [reply[20], reply[21]];
    reply[12..20].rotate_left(4);
    reply[20..24].rotate_left(2);
    live.inject(&reply);
    let output = Out::default();
    restored.kernel.set_stderr(Box::new(output.clone()));
    assert_eq!(restored.kernel.resume().unwrap(), 0, "{}", output.text());
    let mut new = false;
    for p in live.take_outbound() {
        if Packet::from_slice(&p).udp().is_some() {
            assert_eq!(&p[28..], b"new");
            assert_eq!(p[20..22], port);
            assert_eq!(
                Packet::from_slice(&p).verify_transport_checksum(),
                Some(true)
            );
            new = true;
        } else {
            peer.send(Packet::from_slice(&p)).unwrap();
        }
    }
    assert!(new);
    let n = accepted.read(&mut buf).unwrap();
    assert_eq!(&buf[..n], b"bye");

    // An embedder may supply a fresh link. Never replace a different lease.
    let bound = Tunnel::new();
    bound.up(Lease { mtu: 1200, ..lease });
    assert!(matches!(
        Sandbox::restore(&snap[..], options().egress(bound.egress())),
        Err(SnapshotError::Incompatible(_))
    ));
    bound.down();
    let sandbox = Sandbox::restore(&snap[..], options().egress(bound.egress())).unwrap();
    assert_eq!(bound.lease(), Some(lease));
    assert_eq!(sandbox.tunnel().unwrap().lease(), Some(lease));
    bound.retire();
}
