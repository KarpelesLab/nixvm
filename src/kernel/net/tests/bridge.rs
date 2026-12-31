//! Socket dispatch over links created by the same rtnetlink requests Docker
//! uses. The tests never need a network device on the host.
use super::super::{
    IFA_ADDRESS, IFA_LOCAL, IFLA_IFNAME, LOOPBACK_IFINDEX, RTA_OIF, RTM_NEWADDR, RTM_NEWLINK,
    RTM_NEWROUTE, bridge, encode_rtattr,
};
use super::{Errno, Net, Sysno, call, err, setup, write_sockaddr_in};

const LEFT: [u8; 4] = [172, 17, 0, 2];
const RIGHT: [u8; 4] = [172, 17, 0, 3];

fn create(net: &mut Net, ns: u32, ty: u16, payload: &[u8]) {
    let mut msg = vec![0; 16];
    msg.extend(payload);
    bridge::mutate(net, ns, ty, 0x605, &msg, &|fd| Ok(fd as u32)).unwrap();
}

fn addr(net: &mut Net, ns: u32, index: i32, ip: [u8; 4]) {
    let mut a = vec![2, 16, 0, 0];
    a.extend(index.to_le_bytes());
    a.extend(encode_rtattr(IFA_LOCAL, &ip));
    create(net, ns, RTM_NEWADDR, &a);
}

#[test]
fn bubblewrap_can_prepare_loopback_before_bringing_it_up() {
    let mut net = Net::default();
    let ns = 13;
    let mut msg = vec![0; 16];
    msg.extend([2, 8, 128, 254]);
    msg.extend(LOOPBACK_IFINDEX.to_le_bytes());
    msg.extend(encode_rtattr(IFA_LOCAL, &[127, 0, 0, 1]));
    msg.extend(encode_rtattr(IFA_ADDRESS, &[127, 0, 0, 1]));
    let assign = |net: &mut Net, body: &[u8]| {
        bridge::mutate(net, ns, RTM_NEWADDR, 0x605, body, &|_| Err(Errno::EBADF))
    };
    assign(&mut net, &msg).unwrap();
    assert!(!net.lo_up(ns));
    assert!(net.lo_up(0));
    *msg.last_mut().unwrap() = 2;
    assert!(assign(&mut net, &msg).is_err());
    msg[28] = 10;
    assert!(assign(&mut net, &msg).is_err());
}

/// Two guest namespaces on a bridge, with a default route through the VM.
pub(super) fn setup_bridge(net: &mut Net) {
    let mut msg = vec![0; 16];
    msg[8] = 1;
    msg.extend(encode_rtattr(IFLA_IFNAME, b"br0\0"));
    msg.extend(encode_rtattr(18, &encode_rtattr(1, b"bridge\0")));
    create(net, 0, RTM_NEWLINK, &msg);
    let gateway = [172, 17, 0, 1];
    addr(net, 0, 3, gateway);
    for (ns, name, index, ip) in [
        (1_u32, b"left".as_slice(), 5_i32, LEFT),
        (2, b"right", 7, RIGHT),
    ] {
        let mut veth = vec![0; 16];
        veth[8] = 1;
        veth.extend(encode_rtattr(IFLA_IFNAME, name));
        veth.extend(encode_rtattr(10, &3_i32.to_le_bytes()));
        let mut peer = vec![0; 16];
        peer[8] = 1;
        peer.extend(encode_rtattr(IFLA_IFNAME, b"eth0\0"));
        peer.extend(encode_rtattr(28, &ns.to_le_bytes()));
        let mut info = encode_rtattr(1, b"veth\0");
        info.extend(encode_rtattr(2, &encode_rtattr(1, &peer)));
        veth.extend(encode_rtattr(18, &info));
        create(net, 0, RTM_NEWLINK, &veth);
        addr(net, ns, index, ip);
        let mut route = vec![0; 12];
        route[0] = 2;
        route.extend(encode_rtattr(bridge::RTA_GATEWAY, &gateway));
        route.extend(encode_rtattr(RTA_OIF, &index.to_le_bytes()));
        create(net, ns, RTM_NEWROUTE, &route);
        net.set_lo(ns, true);
    }
}

pub(super) fn detach(net: &mut Net) {
    let mut msg = vec![0; 32];
    msg[20] = 4;
    bridge::mutate(net, 0, bridge::RTM_DELLINK, 5, &msg, &|_| unreachable!()).unwrap();
    net.reconcile_routes();
}

#[test]
fn guest_bridge_sockets_survive_snapshot_and_disconnect_on_veth_removal() {
    let (k, mut mem, mut v, mut cx) = setup();
    setup_bridge(&mut k.net.lock().unwrap());
    let sa = 0x1_1000;
    let buf = 0x1_2000;
    let len = 0x1_3000;
    macro_rules! sys {
        ($ns:expr,$name:ident,$args:expr) => {{
            cx.cur.ns.net = $ns;
            call(&k, &mut cx, &mut mem, &mut v, Sysno::$name, $args)
        }};
    }
    let server = sys!(2, Socket, [2, 1, 0, 0, 0, 0]) as u64;
    let client = sys!(1, Socket, [2, 1, 0, 0, 0, 0]) as u64;
    write_sockaddr_in(&mut mem, sa, LEFT, 8080);
    assert_eq!(
        sys!(2, Bind, [server, sa, 16, 0, 0, 0]),
        err(Errno::EADDRNOTAVAIL)
    );
    write_sockaddr_in(&mut mem, sa, RIGHT, 8080);
    assert_eq!(sys!(2, Bind, [server, sa, 16, 0, 0, 0]), 0);
    assert_eq!(sys!(2, Listen, [server, 8, 0, 0, 0, 0]), 0);
    assert_eq!(sys!(1, Connect, [client, sa, 16, 0, 0, 0]), 0);
    mem.write(buf, b"data").unwrap();
    assert_eq!(sys!(1, Write, [client, buf, 4, 0, 0, 0]), 4);

    let receiver = sys!(2, Socket, [2, 2, 0, 0, 0, 0]) as u64;
    let sender = sys!(1, Socket, [2, 2, 0, 0, 0, 0]) as u64;
    assert_eq!(sys!(2, Bind, [receiver, sa, 16, 0, 0, 0]), 0);
    assert_eq!(sys!(1, Sendto, [sender, buf, 4, 0, sa, 16]), 4);
    {
        let mut net = k.net.lock().unwrap();
        let image = net.plain_image();
        let mut back = Net::default();
        back.load_image(&image).unwrap();
        // Credentials are reattached after the global socket table.
        back.load_unix(
            &image,
            &mut |_| unreachable!(),
            &mut |_| unreachable!(),
            &|_| None,
        )
        .unwrap();
        assert_eq!(back.plain_image(), image);
        *net = back;
    }
    mem.write(len, &16_u32.to_le_bytes()).unwrap();
    let accepted = sys!(2, Accept4, [server, sa, len, 0, 0, 0]);
    assert!(accepted >= 0);
    assert_eq!(mem.read_vec(sa + 4, 4).unwrap(), LEFT);
    assert_eq!(sys!(2, Read, [accepted as u64, buf, 4, 0, 0, 0]), 4);
    assert_eq!(mem.read_vec(buf, 4).unwrap(), b"data");
    assert_eq!(sys!(2, Recvfrom, [receiver, buf, 4, 0, sa, len]), 4);
    assert_eq!(mem.read_vec(sa + 4, 4).unwrap(), LEFT);
    assert_eq!(sys!(2, Sendto, [receiver, buf, 4, 0, sa, 16]), 4);
    assert_eq!(sys!(1, Recvfrom, [sender, buf, 4, 0, sa, len]), 4);
    assert_eq!(mem.read_vec(sa + 4, 4).unwrap(), RIGHT);

    detach(&mut k.net.lock().unwrap());
    assert_eq!(
        sys!(1, Sendto, [sender, buf, 4, 0, sa, 16]),
        err(Errno::ENETUNREACH)
    );
    assert_eq!(sys!(1, Write, [client, buf, 4, 0, 0, 0]), err(Errno::EPIPE));
}

#[test]
fn snapshot_rejects_broken_peers_or_cross_namespace_masters() {
    let mut net = Net::default();
    setup_bridge(&mut net);
    for field in ["peer", "master"] {
        let mut image = net.plain_image();
        let d = &mut image.topology.as_mut().unwrap().links[2];
        assert_eq!(d.netns, 1);
        match field {
            "peer" => d.peer = 99,
            _ => d.master = 3,
        }
        assert!(Net::default().load_image(&image).is_err());
    }
}
