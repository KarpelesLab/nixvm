//! The socket table in a snapshot (`net::snapshot`): what it refuses, and
//! that an image read back into an empty table gives the same image.

use super::{Net, Sysno, call, setup, write_sockaddr_in};

#[test]
fn an_af_unix_socket_is_refused_until_it_is_closed() {
    let (k, mut mem, mut v, mut cx) = setup();
    let sv = 0x1_0000;
    let r = call(
        &k,
        &mut cx,
        &mut mem,
        &mut v,
        Sysno::Socketpair,
        [1, 1, 0, sv, 0, 0],
    );
    assert_eq!(r, 0);
    assert_eq!(
        k.net.lock().unwrap().snapshot_blocker().as_deref(),
        Some("an AF_UNIX socket")
    );
    for fd in [mem.read_u32(sv).unwrap(), mem.read_u32(sv + 4).unwrap()] {
        let r = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Close,
            [u64::from(fd), 0, 0, 0, 0, 0],
        );
        assert_eq!(r, 0);
    }
    assert_eq!(k.net.lock().unwrap().snapshot_blocker(), None);
}

#[test]
fn a_socket_table_reads_back_as_it_was() {
    let (k, mut mem, mut v, mut cx) = setup();
    let mut sys = |n: Sysno, a: [u64; 6], mem: &mut crate::vcpu::GuestMemory| {
        call(&k, &mut cx, mem, &mut v, n, a)
    };
    let sa = 0x1_1000;
    let buf = 0x1_2000;
    write_sockaddr_in(&mut mem, sa, [127, 0, 0, 1], 8080);
    let l = sys(Sysno::Socket, [2, 1, 0, 0, 0, 0], &mut mem) as u64;
    assert_eq!(sys(Sysno::Bind, [l, sa, 16, 0, 0, 0], &mut mem), 0);
    assert_eq!(sys(Sysno::Listen, [l, 4, 0, 0, 0, 0], &mut mem), 0);
    let c = sys(Sysno::Socket, [2, 1, 0, 0, 0, 0], &mut mem) as u64;
    assert_eq!(sys(Sysno::Connect, [c, sa, 16, 0, 0, 0], &mut mem), 0);
    mem.write(buf, b"queued").unwrap();
    assert_eq!(sys(Sysno::Write, [c, buf, 6, 0, 0, 0], &mut mem), 6);
    let u = sys(Sysno::Socket, [2, 2, 0, 0, 0, 0], &mut mem) as u64;
    write_sockaddr_in(&mut mem, sa, [127, 0, 0, 1], 5353);
    assert_eq!(sys(Sysno::Bind, [u, sa, 16, 0, 0, 0], &mut mem), 0);
    assert_eq!(sys(Sysno::Sendto, [u, buf, 6, 0, sa, 16], &mut mem), 6);
    let nl = sys(Sysno::Socket, [16, 3, 0, 0, 0, 0], &mut mem);
    assert!(nl >= 0);

    let mut net = k.net.lock().unwrap();
    assert_eq!(net.snapshot_blocker(), None);
    let image = net.snapshot_image();
    let kinds: Vec<_> = image
        .socks
        .iter()
        .flatten()
        .map(|s| s.kind.as_str())
        .collect();
    assert_eq!(kinds, ["listener", "pair", "dgram", "netlink"]);
    let mut back = Net::default();
    back.load_image(&image).unwrap();
    assert_eq!(back.snapshot_image(), image);
    assert!(back.listeners.keys().any(|k| k.ends_with("tcp4:8080")));
}
