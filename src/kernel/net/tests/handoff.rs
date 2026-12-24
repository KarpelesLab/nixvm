//! Real native endpoints on loopback. The transport stays in the host
//! kernel while we serialize the VM's socket table and drop the old copy.

use super::{AF_INET, Dgram, HostSock, InetAddr, Kind, Net, Sock, egress_state};
use crate::kernel::egress::{self, Egress, HostConn, HostDgram, HostEgress};
use crate::snapshot::{SnapshotError, image::NetImage, rec};
use std::io;
use std::net::{Ipv6Addr, TcpListener, UdpSocket};
use std::os::fd::OwnedFd;
use std::time::{Duration, Instant};

pub(super) fn checkpoint(net: &mut Net) -> (NetImage, Vec<OwnedFd>) {
    let fds = net.handoff_fds().unwrap();
    let saved = net.test_image(true);
    (rec::from_slice(&rec::to_vec(&saved)).unwrap(), fds)
}

pub(super) fn restore(saved: &NetImage, fds: Vec<OwnedFd>) -> Result<Net, SnapshotError> {
    let mut net = Net::default();
    net.load_image(saved)?;
    let state = egress_state(saved.egress.as_ref().unwrap()).unwrap();
    net.reattach(egress::from_state(&state));
    net.restore_handoff(saved, fds)?;
    Ok(net)
}

fn add_udp(net: &mut Net, host: Box<dyn HostDgram>) {
    let d = Dgram {
        host: Some(host),
        ..Dgram::default()
    };
    net.socks.push(Sock::new(0, AF_INET, Kind::Dgram(d), false));
}

#[test]
fn handoff_preserves_udp_source_ports_and_queued_datagrams() {
    let mut net = Net::default();
    net.install_egress(Box::new(HostEgress));
    let mut host = HostEgress.open_udp().unwrap();
    let mut lo = [0; 16];
    lo[..4].copy_from_slice(&[127, 0, 0, 1]);
    let mut peers = vec![(UdpSocket::bind("127.0.0.1:0").unwrap(), lo, false)];
    if let Ok(v6) = UdpSocket::bind("[::1]:0") {
        peers.push((v6, Ipv6Addr::LOCALHOST.octets(), true));
    }
    let mut sources = Vec::new();
    for (peer, ip, v6) in &peers {
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        host.send_to(b"hello", *ip, *v6, peer.local_addr().unwrap().port())
            .unwrap();
        let (_, source) = peer.recv_from(&mut [0; 32]).unwrap();
        peer.send_to(b"before", source).unwrap();
        sources.push(source);
    }
    add_udp(&mut net, host);
    let (saved, fds) = checkpoint(&mut net);
    assert_eq!(fds.len(), peers.len());
    let d = saved.socks[0].as_ref().unwrap().dgram.as_ref().unwrap();
    assert!(d.queue.is_empty() && d.tunnel.is_none());
    drop(net);
    for ((peer, _, _), source) in peers.iter().zip(&sources) {
        peer.send_to(b"during", source).unwrap();
    }

    let mut net = restore(&saved, fds).unwrap();
    let Kind::Dgram(d) = &mut net.socks[0].kind else {
        panic!()
    };
    let host = d.host.as_mut().unwrap();
    let (v4, v6) = host.handoff_udp().unwrap();
    let ports: Vec<_> = std::iter::once(v4)
        .chain(v6)
        .map(|s| s.local_addr().unwrap().port())
        .collect();
    assert_eq!(
        ports,
        sources
            .iter()
            .map(std::net::SocketAddr::port)
            .collect::<Vec<_>>()
    );
    let mut counts = [0usize; 2];
    let deadline = Instant::now() + Duration::from_secs(5);
    while counts.iter().sum::<usize>() < 2 * peers.len() {
        assert!(Instant::now() < deadline);
        if let Some((ip, v6, port, bytes)) = host.recv_from().unwrap() {
            let index = usize::from(v6);
            let (peer, expected, _) = &peers[index];
            assert_eq!(ip, *expected);
            assert_eq!(port, peer.local_addr().unwrap().port());
            assert_eq!(
                bytes,
                if counts[index] == 0 {
                    b"before"
                } else {
                    b"during"
                }
            );
            counts[index] += 1;
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    // The reinstalled policy must still guard every send.
    assert!(host.send_to(b"blocked", lo, false, 53).is_err());
}

#[test]
fn handoff_rejects_missing_swapped_and_extra_descriptors() {
    let mut net = Net::default();
    net.install_egress(Box::new(HostEgress));
    for _ in 0..2 {
        add_udp(&mut net, HostEgress.open_udp().unwrap());
    }
    let (saved, mut fds) = checkpoint(&mut net);
    fds.swap(0, 1);
    assert!(restore(&saved, fds).is_err());
    let mut fds = net.handoff_fds().unwrap();
    fds.pop();
    assert!(restore(&saved, fds).is_err());
    let mut fds = net.handoff_fds().unwrap();
    fds.push(fds[0].try_clone().unwrap());
    assert!(restore(&saved, fds).is_err());
    let fds = net.handoff_fds().unwrap();
    let mut other = Net::default();
    other.load_image(&saved).unwrap();
    let policy = egress::NameAllowlist::new().wrap(Box::new(HostEgress));
    other.reattach(Some(Box::new(policy)));
    assert!(matches!(
        other.restore_handoff(&saved, fds),
        Err(SnapshotError::Incompatible(_))
    ));
    assert!(restore(&saved, net.handoff_fds().unwrap()).is_ok());
}

#[test]
fn handoff_refuses_custom_backends_and_pending_native_connects() {
    #[derive(Debug)]
    struct Custom;
    impl Egress for Custom {
        fn connect_tcp(&self, _: [u8; 16], _: bool, _: u16) -> io::Result<Box<dyn HostConn>> {
            Err(io::ErrorKind::Unsupported.into())
        }
        fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
            Err(io::ErrorKind::Unsupported.into())
        }
    }
    let mut net = Net::default();
    net.install_egress(Box::new(Custom));
    assert!(matches!(
        net.handoff_fds(),
        Err(SnapshotError::Unsupported(_))
    ));

    net.install_egress(Box::new(HostEgress));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let mut ip = [0; 16];
    ip[..4].copy_from_slice(&[127, 0, 0, 1]);
    let conn = HostEgress.connect_tcp(ip, false, port).unwrap();
    let h = HostSock {
        conn,
        peer: InetAddr {
            ip,
            v6: false,
            port,
        },
        nonblock: true,
        wr_shut: false,
        reset: false,
        connecting: true,
        linger_until: None,
        peeked: vec![],
        inbound: None,
    };
    net.socks.push(Sock::new(0, AF_INET, Kind::Host(h), true));
    assert!(matches!(
        net.handoff_fds(),
        Err(SnapshotError::Unsupported(_))
    ));
    let Kind::Host(h) = &mut net.socks[0].kind else {
        panic!()
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while !h.conn.poll_connect().unwrap() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    h.connecting = false;
    assert_eq!(net.handoff_fds().unwrap().len(), 1);
    let image = net.plain_image();
    let saved = image.socks[0].as_ref().unwrap().host.as_ref().unwrap();
    assert!(saved.handoff.is_none() && saved.tunnel.is_none());
    let mut ordinary = Net::default();
    ordinary.load_image(&image).unwrap();
    let Kind::Host(h) = &ordinary.socks[0].kind else {
        panic!()
    };
    assert!(h.reset);
}
