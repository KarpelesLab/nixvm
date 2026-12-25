//! Live network changes as seen by guest descriptors opened beforehand.
//! Witness records traffic locally. No test sends data over the internet.

use super::{Errno, Net, Sysno, Witness, call, err, setup, write_sockaddr_in};
use crate::kernel::egress::{self, default_resolver};
use crate::snapshot::rec;

#[test]
fn unprivileged_ping_uses_datagram_sockets() {
    let (k, mut mem, mut v, mut cx) = setup();
    cx.cur.caps.effective = 0;
    let (sa, buf) = (0x1_1000, 0x1_2000);
    write_sockaddr_in(&mut mem, sa, [127, 0, 0, 1], 0);
    mem.write(buf, &[8, 0, 0, 0, 0, 0, 0, 1]).unwrap();
    let mut sys = |n, a| call(&k, &mut cx, &mut mem, &mut v, n, a);
    assert_eq!(sys(Sysno::Socket, [2, 3, 1, 0, 0, 0]), err(Errno::EPERM));
    assert_eq!(sys(Sysno::Socket, [10, 3, 58, 0, 0, 0]), err(Errno::EPERM));
    let fd = sys(Sysno::Socket, [2, 2, 1, 0, 0, 0]) as u64;
    assert_eq!(sys(Sysno::Sendto, [fd, buf, 8, 0, sa, 16]), 8);
    assert_eq!(sys(Sysno::Recvfrom, [fd, buf, 32, 0x40, 0, 0]), 8);
    assert_eq!(mem.read_vec(buf, 1).unwrap(), [0]); // echo reply
}

#[test]
fn changing_the_backend_revokes_live_tcp_and_udp_but_leaves_local_fds_alone() {
    let (mut k, mut mem, mut v, mut cx) = setup();
    let witness = Witness::default();
    let sent = witness.0.clone();
    k.set_egress(Box::new(witness));
    let (sa, buf, sv) = (0x1_1000, 0x1_2000, 0x1_3000);
    write_sockaddr_in(&mut mem, sa, [1, 1, 1, 1], 443);
    mem.write(buf, b"hi").unwrap();
    let mut sys = |n, a, m: &mut crate::vcpu::GuestMemory| call(&k, &mut cx, m, &mut v, n, a);
    let tcp = sys(Sysno::Socket, [2, 1, 0, 0, 0, 0], &mut mem) as u64;
    let udp = sys(Sysno::Socket, [2, 2, 0, 0, 0, 0], &mut mem) as u64;
    assert_eq!(sys(Sysno::Connect, [tcp, sa, 16, 0, 0, 0], &mut mem), 0);
    assert_eq!(sys(Sysno::Connect, [udp, sa, 16, 0, 0, 0], &mut mem), 0);
    assert_eq!(sys(Sysno::Socketpair, [1, 1, 0, sv, 0, 0], &mut mem), 0);
    let local = u64::from(mem.read_u32(sv).unwrap());
    assert!(
        k.network_command(&[])
            .unwrap()
            .starts_with("network custom\n")
    );
    assert!(k.network_command(&["allow", "example.org", "*"]).is_err());
    for fd in [tcp, udp] {
        assert_eq!(sys(Sysno::Write, [fd, buf, 2, 0, 0, 0], &mut mem), 2);
    }
    assert_eq!(sent.lock().unwrap().len(), 2);
    k.network_command(&["none"]).unwrap();
    assert!(!k.net.lock().unwrap().has_pending_host_io());

    // The old TCP descriptor sees a reset even if host access returns.
    assert_eq!(
        sys(Sysno::Write, [tcp, buf, 2, 0, 0, 0], &mut mem),
        err(Errno::ECONNRESET)
    );
    // Receive and poll wake on the lost datagram endpoint.
    assert_eq!(
        sys(Sysno::Read, [udp, buf, 2, 0, 0, 0], &mut mem),
        err(Errno::ENETRESET)
    );
    assert_eq!(
        sys(Sysno::Write, [udp, buf, 2, 0, 0, 0], &mut mem),
        err(Errno::ENETUNREACH)
    );
    assert_eq!(
        sys(Sysno::Sendto, [udp, buf, 2, 0, sa, 16], &mut mem),
        err(Errno::ENETUNREACH)
    );
    assert_eq!(sys(Sysno::Write, [local, buf, 2, 0, 0, 0], &mut mem), 2);
    // An existing connected UDP socket must use the new allowlist too.
    k.network_command(&["link", "1400", "10.0.0.2/24"]).unwrap();
    k.network_command(&["allow", "example.org"]).unwrap();
    assert_eq!(
        sys(Sysno::Write, [udp, buf, 2, 0, 0, 0], &mut mem),
        err(Errno::EPERM)
    );
    assert_eq!(sent.lock().unwrap().len(), 2);
}

#[test]
fn connected_udp_rechecks_the_current_link() {
    let (mut k, mut mem, mut v, mut cx) = setup();
    let witness = Witness::default();
    let sent = witness.0.clone();
    k.set_egress(Box::new(witness));
    let (sa, buf) = (0x1_1000, 0x1_2000);
    write_sockaddr_in(&mut mem, sa, [1, 1, 1, 1], 443);
    let mut sys = |n, a| call(&k, &mut cx, &mut mem, &mut v, n, a);
    let fd = sys(Sysno::Socket, [2, 2, 0, 0, 0, 0]) as u64;
    assert_eq!(sys(Sysno::Connect, [fd, sa, 16, 0, 0, 0]), 0);
    assert_eq!(sys(Sysno::Write, [fd, buf, 3, 0, 0, 0]), 3);
    k.network_command(&["link", "1400", "fd12::1/64"]).unwrap();
    assert_eq!(
        sys(Sysno::Write, [fd, buf, 3, 0, 0, 0]),
        err(Errno::ENETUNREACH)
    );
    k.network_command(&["link", "default"]).unwrap();
    assert_eq!(sys(Sysno::Write, [fd, buf, 3, 0, 0, 0]), 3);
    assert_eq!(sent.lock().unwrap().len(), 2);
}

#[test]
fn icmp_endpoints_follow_the_link_even_before_sending() {
    let (mut k, mut mem, mut v, mut cx) = setup();
    k.set_egress(Box::<Witness>::default());
    let mut open = || {
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Socket,
            [2, 3, 1, 0, 0, 0],
        )
    };
    let pending = || k.net.lock().unwrap().has_pending_host_io();
    assert!(open() >= 0);
    assert!(pending());
    k.network_command(&["link", "1400", "fd12::1/64"]).unwrap();
    assert!(!pending());
    assert!(open() >= 0);
    assert!(!pending());
    k.network_command(&["link", "default"]).unwrap();
    assert!(pending());
    k.network_command(&["none"]).unwrap();
    assert!(!pending());
}

#[test]
fn hosts_and_link_round_trip_in_the_socket_table() {
    let (k, _, _, _) = setup();
    k.network_command(&["allow", "--by-address", "*.example.com", "foo.org"])
        .unwrap();
    k.network_command(&["link", "1450", "10.7.0.3/16", "fd00::2/64"])
        .unwrap();
    let status = k.network_command(&["status"]).unwrap();
    assert!(status.starts_with("network allow\nallow-host foo.org\nallow-host *.example.com\n"));
    assert!(status.contains("allow-by-address yes\n"));
    assert!(status.contains("link 1450 10.7.0.3/16 fd00::2/64\n"));

    // Malformed replacements leave all existing configuration intact.
    for args in [
        &["allow"][..],
        &["allow", "--by-address"],
        &["allow", "foo.org", "https://example.com/"],
        &["link", "1400", "10.0.0.3/33"],
        &["link", "1500", "10.0.0.2/24", "10.0.1.2/24"],
        &["link", "900", "fd00::1/64"],
        &["link", "1500", "127.0.0.1/8"],
        &["dns", "9.9.9.9", "bogus"],
    ] {
        assert!(k.network_command(args).is_err(), "{args:?}");
        assert_eq!(k.network_command(&[]).unwrap(), status);
    }
    let mut net = k.net.lock().unwrap();
    assert_eq!(net.ifaces_of(0)[1].mtu, 1450);
    assert_eq!(net.ifaces_of(1).len(), 1);
    let image = net.plain_image();
    let mut image =
        rec::from_slice::<crate::snapshot::image::NetImage>(&rec::to_vec(&image)).unwrap();
    let mut restored = Net::default();
    restored.load_image(&image).unwrap();
    let state = super::egress_state(image.egress.as_ref().unwrap()).unwrap();
    restored.reattach(egress::from_state(&state));
    assert_eq!(restored.link(), net.link());
    assert_eq!(restored.plain_image(), image);
    image.link_override = Some((1500, vec!["bad address".into()]));
    assert!(Net::default().load_image(&image).is_err());
}

#[test]
fn custom_filters_survive_link_changes_and_revocation_snapshots_offline() {
    let (mut k, _, _, _) = setup();
    let list = egress::NameAllowlist::new().allow("only.example").unwrap();
    k.set_egress(Box::new(list.wrap(Box::<Witness>::default())));
    k.network_command(&["link", "1400", "10.0.0.3/24"]).unwrap();
    let status = k.network_command(&[]).unwrap();
    assert!(status.starts_with("network custom\nallow-host only.example\n"));
    let image = k.net.lock().unwrap().plain_image();
    let state = super::egress_state(image.egress.as_ref().unwrap()).unwrap();
    assert_eq!(state.allowlist.as_ref(), Some(&list));
    assert!(
        egress::from_state(&state).is_none(),
        "custom transport required"
    );

    k.network_command(&["none"]).unwrap();
    let offline = k.net.lock().unwrap().plain_image();
    assert!(offline.egress.is_none());
    let mut restored = Net::default();
    restored.load_image(&offline).unwrap();
    restored.reattach(None);
    assert_eq!(restored.link(), None);
    assert_eq!(restored.plain_image(), offline);
}

#[test]
fn resolver_follows_connectivity_unless_configured_and_ignores_links() {
    let (k, _, _, _) = setup();
    let path = "/etc/resolv.conf";
    let contents = || k.vfs.lock().unwrap().read_file(path).unwrap();
    k.vfs.lock().unwrap().mkdir("/etc", 0o755).unwrap();
    k.network_command(&["dns", "default"]).unwrap();
    assert_eq!(contents(), default_resolver(false).as_bytes());
    k.network_command(&["allow", "example.org"]).unwrap();
    assert_eq!(contents(), default_resolver(true).as_bytes());
    k.network_command(&["dns", "9.9.9.9", "2606:4700:4700::1111"])
        .unwrap();
    k.network_command(&["host"]).unwrap();
    let status = k.network_command(&[]).unwrap();
    assert!(status.starts_with("network host\n"));
    assert!(!status.contains("allow-host"));
    assert!(status.contains("dns 9.9.9.9\ndns 2606:4700:4700::1111\n"));
    k.network_command(&["none"]).unwrap();
    assert_eq!(
        contents(),
        b"nameserver 9.9.9.9\nnameserver 2606:4700:4700::1111\n"
    );
    k.network_command(&["dns", "default"]).unwrap();
    assert_eq!(contents(), default_resolver(false).as_bytes());
    {
        let mut fs = k.vfs.lock().unwrap();
        fs.rename(path, "/etc/other").unwrap();
        fs.symlink("/etc/other", path).unwrap();
    }
    assert!(k.network_command(&["dns", "8.8.8.8"]).is_err());
    k.network_command(&["host"]).unwrap();
    assert_eq!(contents(), default_resolver(false).as_bytes());
    assert!(k.network_command(&[]).unwrap().contains("dns unavailable"));
}

#[test]
fn an_allowlisted_guests_dns_reaches_only_the_resolvers_it_was_told() {
    let (mut k, mut mem, mut v, mut cx) = setup();
    k.vfs.lock().unwrap().mkdir("/etc", 0o755).unwrap();
    let list = egress::NameAllowlist::new().allow("only.example").unwrap();
    let witness = Witness::default();
    let sent = witness.0.clone();
    k.set_egress(Box::new(list.wrap(Box::new(witness))));
    let query = crate::kernel::egress::dns::tests::query(
        1,
        "only.example",
        crate::kernel::egress::qtype::A,
        false,
    );
    let (sa, buf) = (0x1_1000, 0x1_2000);
    mem.write(buf, &query).unwrap();
    let len = query.len() as u64;
    let mut send_to = |k: &crate::kernel::Kernel, mem: &mut crate::vcpu::GuestMemory, a| {
        write_sockaddr_in(mem, sa, a, 53);
        let fd = call(k, &mut cx, mem, &mut v, Sysno::Socket, [2, 2, 0, 0, 0, 0]) as u64;
        call(
            k,
            &mut cx,
            mem,
            &mut v,
            Sysno::Sendto,
            [fd, buf, len, 0, sa, 16],
        )
    };
    // A server the guest picked itself: refused, nothing sent.
    assert_eq!(send_to(&k, &mut mem, [9, 9, 9, 9]), err(Errno::EPERM));
    assert!(sent.lock().unwrap().is_empty());
    assert_eq!(send_to(&k, &mut mem, [1, 1, 1, 1]), len as i64);
    // The operator names another: it, and only it, from then on.
    k.network_command(&["dns", "9.9.9.9"]).unwrap();
    assert_eq!(send_to(&k, &mut mem, [9, 9, 9, 9]), len as i64);
    assert_eq!(send_to(&k, &mut mem, [1, 1, 1, 1]), err(Errno::EPERM));
    // It survives a snapshot, and a new allowlist.
    let image = k.net.lock().unwrap().plain_image();
    assert_eq!(image.dns_servers, Some(vec!["9.9.9.9".to_string()]));
    let mut restored = Net::default();
    restored.load_image(&image).unwrap();
    assert_eq!(restored.dns_servers, Some(vec!["9.9.9.9".parse().unwrap()]));
    k.network_command(&["allow", "other.example"]).unwrap();
    let other = crate::kernel::egress::dns::tests::query(
        2,
        "other.example",
        crate::kernel::egress::qtype::A,
        false,
    );
    mem.write(buf, &other).unwrap();
    let len2 = other.len() as u64;
    write_sockaddr_in(&mut mem, sa, [1, 1, 1, 1], 53);
    let fd = call(
        &k,
        &mut cx,
        &mut mem,
        &mut v,
        Sysno::Socket,
        [2, 2, 0, 0, 0, 0],
    ) as u64;
    assert_eq!(
        call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Sendto,
            [fd, buf, len2, 0, sa, 16]
        ),
        err(Errno::EPERM)
    );
    // Back to the defaults.
    k.network_command(&["dns", "default"]).unwrap();
    assert!(k.net.lock().unwrap().dns_servers.is_none());
    let mut bad = image;
    bad.dns_servers = Some(vec!["not an address".into()]);
    assert!(Net::default().load_image(&bad).is_err());
}
