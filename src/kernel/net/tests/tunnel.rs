//! Restore with pending handshakes and partially consumed requests.
//! The peer is entirely in memory, one pktkit client on each end.
use super::{Errno, Kernel, Kind, Net, Sysno, call, egress_state, err, setup, write_sockaddr_in6};
use crate::kernel::egress::{self, Egress, NameAllowlist, Remembered};
use crate::snapshot::{SnapshotError, image::NetImage, rec};
use crate::tunnel::{Lease, Tunnel};
use pktkit::vclient::{Client, ClientConfig};
use pktkit::{IpPrefix, L3Device, Packet};
use std::net::{IpAddr, Ipv6Addr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn checkpoint(k: &Kernel) -> NetImage {
    let t = k.tunnel().unwrap();
    let link = t.checkpoint();
    let saved = k.net.lock().unwrap().plain_image();
    link.retire();
    rec::from_slice(&rec::to_vec(&saved)).unwrap()
}

fn restore(saved: &NetImage, replacement: Option<Box<dyn Egress>>) -> Result<Net, SnapshotError> {
    let mut net = Net::default();
    net.load_image(saved)?;
    let state = egress_state(saved.egress.as_ref().unwrap()).unwrap();
    net.reattach(replacement.or_else(|| egress::from_state(&state)));
    net.restore_tunnel(saved)?;
    Ok(net)
}

#[test]
fn pending_ipv6_connect_and_allowlisted_http_preserve_the_stream() {
    let (mut k, mut mem, mut v, mut cx) = setup();
    let guest = Tunnel::new();
    let lease = Lease {
        v4: None,
        v6: Some(("2001:db8::1".parse().unwrap(), 64)),
        mtu: 1400,
    };
    guest.up(lease);
    let server: Ipv6Addr = "2001:db8::2".parse().unwrap();
    let name = "allowed.test";
    let list = NameAllowlist::new().allow(name).unwrap();
    let policy = list.wrap(guest.egress());
    let mut state = policy.save_state();
    state.remembered.push(Remembered::new(
        name,
        IpAddr::from(server),
        Duration::from_secs(300),
    ));
    policy.load_state(&state);
    k.set_egress(Box::new(policy));
    let addr = 0x1_1000;
    write_sockaddr_in6(&mut mem, addr, server.octets(), 80);
    let fd = call(
        &k,
        &mut cx,
        &mut mem,
        &mut v,
        Sysno::Socket,
        [10, 2049, 0, 0, 0, 0],
    ) as u64;
    let connect = [fd, addr, 28, 0, 0, 0];
    assert_eq!(
        call(&k, &mut cx, &mut mem, &mut v, Sysno::Connect, connect),
        err(Errno::EINPROGRESS)
    );
    let saved = checkpoint(&k);
    assert!(!guest.has_outbound());
    let mut changed = restore(&saved, Some(guest.egress())).unwrap();
    assert_eq!(guest.lease(), Some(lease));
    assert!(
        !guest.has_outbound(),
        "a policy change must discard the queued SYN"
    );
    let Kind::Host(h) = &mut changed.socks[0].kind else {
        panic!()
    };
    assert!(h.reset);
    drop(changed);
    let mut damaged = saved.clone();
    let h = damaged.socks[0].as_mut().unwrap().host.as_mut().unwrap();
    h.tunnel.as_mut().unwrap().stream.0[0] ^= 1;
    assert!(matches!(
        restore(&damaged, None),
        Err(SnapshotError::Corrupt(_))
    ));
    *k.net.lock().unwrap() = restore(&saved, None).unwrap();
    let peer = Client::new(ClientConfig::default().prefix(IpPrefix::new(server.into(), 64)));
    let listener = peer.listen_tcp(80).unwrap();
    listener.set_nonblocking(true);
    let inbound = Arc::new(Mutex::new(Vec::new()));
    let packets = inbound.clone();
    peer.set_handler(Arc::new(move |p: &Packet| {
        packets.lock().unwrap().push(p.as_bytes().to_vec());
        Ok(())
    }));
    let deliver = || {
        let t = k.tunnel().unwrap();
        while t.has_outbound() {
            for p in t.take_outbound() {
                peer.send(Packet::from_slice(&p)).unwrap();
            }
            for p in inbound.lock().unwrap().drain(..) {
                t.inject(&p);
            }
        }
    };
    deliver();
    assert_eq!(
        call(&k, &mut cx, &mut mem, &mut v, Sysno::Connect, connect),
        0
    );
    let stream = listener.accept().unwrap();
    stream.set_nonblocking(true);
    let mut write = |bytes: &[u8]| {
        let buf = 0x1_2000;
        mem.write(buf, bytes).unwrap();
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Write,
            [fd, buf, bytes.len() as u64, 0, 0, 0],
        )
    };
    let head = b"POST / HTTP/1.1\r\nHost: allow";
    assert_eq!(write(head), head.len() as i64);
    let saved = checkpoint(&k);
    *k.net.lock().unwrap() = restore(&saved, None).unwrap();
    let body = b"ed.test\r\nContent-Length: 4\r\n\r\nab";
    assert_eq!(write(body), body.len() as i64);
    let saved = checkpoint(&k);
    *k.net.lock().unwrap() = restore(&saved, None).unwrap();
    deliver();
    let mut buf = [0u8; 256];
    let n = stream.read(&mut buf).unwrap();
    assert_eq!(&buf[..n], [head.as_slice(), body].concat());
    assert_eq!(write(b"cd"), 2);
    deliver();
    assert!(write(b"GET / HTTP/1.1\r\nHost: forbidden.test\r\n\r\n") < 0);
}

#[test]
fn a_link_change_discards_stale_udp_peers() {
    let t = Tunnel::new();
    let lease = Lease {
        v4: Some(("192.0.2.20".parse().unwrap(), 24)),
        v6: None,
        mtu: 1500,
    };
    t.up(lease);
    let mut sock = t.open_udp().unwrap();
    let mut ip = [0; 16];
    ip[..4].copy_from_slice(&[203, 0, 113, 60]);
    sock.send_to(b"pending", ip, false, 1200).unwrap();
    assert_eq!(t.lease(), Some(lease));
    assert_eq!(t.take_outbound().len(), 1);
    t.down();
    assert!(sock.snapshot_udp().unwrap().peers.is_empty());
    t.up(lease);
    sock.send_to(b"again", ip, false, 1200).unwrap();
    assert_eq!(t.take_outbound().len(), 1);
}
