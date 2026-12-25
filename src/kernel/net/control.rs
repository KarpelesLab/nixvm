//! Runtime configuration of the first network namespace. Parse before
//! scheduling. Change the policy with every vCPU home so a socket can
//! never use the former policy after the caller sees success.

use std::fmt::Write;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use super::{Errno, Kernel, Kind, Link, Net, err};
use crate::fs::{MountTable, NodeKind};
use crate::kernel::SnapshotHandle;
use crate::kernel::egress::{self, Egress, EgressState, NameAllowlist, default_resolver};

enum Change {
    Status,
    Policy(Option<NameAllowlist>),
    Offline,
    /// The resolver file and its servers; `None`: nixvm's defaults.
    Dns(Option<(String, Vec<IpAddr>)>),
    Link(Option<Link>),
}

impl Change {
    fn parse(args: &[&str]) -> Result<Self, String> {
        match args {
            [] | ["status"] => Ok(Self::Status),
            ["none"] => Ok(Self::Offline),
            ["host"] => Ok(Self::Policy(None)),
            ["allow", args @ ..] => {
                let (mut list, patterns) = match args {
                    ["--by-address", rest @ ..] => (NameAllowlist::new().allow_by_address(true), rest),
                    _ => (NameAllowlist::new(), args),
                };
                if patterns.is_empty() {
                    return Err("network allow needs at least one host name".into());
                }
                for pattern in patterns {
                    list = list.allow(pattern).map_err(|e| e.to_string())?;
                }
                Ok(Self::Policy(Some(list)))
            }
            ["dns", "default"] => Ok(Self::Dns(None)),
            ["dns", addrs @ ..] if (1..=3).contains(&addrs.len()) => {
                let mut conf = String::new();
                let mut servers = Vec::new();
                for addr in addrs {
                    let ip: IpAddr = addr.parse().map_err(|_| "expected a DNS server IP")?;
                    let refused = match ip {
                        IpAddr::V4(a) => egress::refused(a.to_ipv6_mapped().octets(), true),
                        IpAddr::V6(a) => egress::refused(a.octets(), true),
                    };
                    if !ip.is_loopback() && refused {
                        return Err("a DNS server must be public or on guest loopback".into());
                    }
                    writeln!(conf, "nameserver {ip}").unwrap();
                    servers.push(ip);
                }
                Ok(Self::Dns(Some((conf, servers))))
            }
            ["link", "default"] => Ok(Self::Link(None)),
            ["link", mtu, addrs @ ..] => {
                let mtu = mtu.parse().map_err(|_| "expected an MTU")?;
                Ok(Self::Link(Some(parse_link(mtu, addrs)?)))
            }
            _ => Err("expected network [status | none | host | allow NAME... | dns IP... | dns default | link MTU CIDR... | link default]".into()),
        }
    }
}

impl SnapshotHandle {
    /// Inspect or reconfigure a running sandbox's network. Pass the words
    /// following `network` in the management protocol (see docs/network.md).
    /// A successful change returns an empty string.
    pub fn network_command(&self, args: &[&str]) -> Result<String, String> {
        let change = Change::parse(args)?;
        self.on_scheduler(move |k| k.apply_network(change))
    }
}

impl Kernel {
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(super) fn network_command(&self, args: &[&str]) -> Result<String, String> {
        self.apply_network(Change::parse(args)?)
    }

    fn apply_network(&self, change: Change) -> Result<String, String> {
        // All workers are stopped. Release the net lock before accessing
        // the filesystem, as required by the kernel lock order.
        let mut net = self.net.lock().unwrap();
        let online = net.egress.is_some();
        match change {
            Change::Status => {
                let mut status = net.network_status();
                drop(net);
                let mut vfs = self.vfs.lock().unwrap();
                match self.resolver(&mut vfs) {
                    Ok(conf) => {
                        // Only echo parsed addresses. A guest can put
                        // arbitrary strings in this file.
                        for line in String::from_utf8_lossy(&conf).lines() {
                            let mut fields = line.split_whitespace();
                            if fields.next() == Some("nameserver")
                                && let Some(ip) =
                                    fields.next().and_then(|s| s.parse::<IpAddr>().ok())
                            {
                                writeln!(status, "dns {ip}").unwrap();
                            }
                        }
                    }
                    Err(_) => status.push_str("dns unavailable\n"),
                }
                return Ok(status);
            }
            Change::Dns(conf) => {
                drop(net);
                let mut vfs = self.vfs.lock().unwrap();
                let old = self.resolver(&mut vfs)?;
                let new = conf
                    .as_ref()
                    .map_or_else(|| default_resolver(online), |(c, _)| c.as_str());
                self.write_resolver(&mut vfs, &old, new.as_bytes())?;
                drop(vfs);
                // Only once the guest was told: what an allowlisted guest's
                // DNS may reach follows.
                let mut net = self.net.lock().unwrap();
                net.dns_servers = conf.map(|(_, servers)| servers);
                let servers = net.effective_dns_servers();
                if let Some(e) = &net.egress {
                    e.set_dns_servers(&servers);
                }
                return Ok(String::new());
            }
            Change::Link(link) => {
                if net.link_override != link {
                    let old = net.link();
                    net.link_override = link;
                    if net.link() != old {
                        net.reset_external();
                    }
                }
            }
            Change::Offline => {
                if net.egress.take().is_some() {
                    net.reset_external();
                }
            }
            Change::Policy(allowlist) => {
                let old = net.egress.as_ref().map(|e| e.save_state());
                if let Some(s) = &old
                    && s.backend.as_deref() == Some("host")
                    && s.allowlist == allowlist
                {
                    return Ok(String::new());
                }
                // As on restore, carry over only DNS answers whose names
                // are still allowed. Keep the previous backend on error.
                let state = EgressState {
                    backend: Some("host".into()),
                    allowlist,
                    remembered: old.map_or_else(Vec::new, |s| s.remembered),
                };
                let backend = egress::from_state(&state).ok_or("host networking unavailable")?;
                net.set_egress(backend);
            }
        }
        let now_online = net.egress.is_some();
        drop(net);
        if online != now_online {
            // Follow a change of connectivity only for nixvm's defaults.
            // A missing, read-only or guest-managed file can't prevent
            // revocation of network access.
            let mut vfs = self.vfs.lock().unwrap();
            if let Ok(old) = self.resolver(&mut vfs)
                && old == default_resolver(online).as_bytes()
            {
                let _ =
                    self.write_resolver(&mut vfs, &old, default_resolver(now_online).as_bytes());
            }
        }
        Ok(String::new())
    }

    /// Read only a bounded, regular file in the guest root. In particular
    /// never let a guest-controlled symlink or a host bind redirect edits.
    fn resolver(&self, vfs: &mut MountTable) -> Result<Vec<u8>, String> {
        vfs.enter(0, "/");
        if vfs.follow(RESOLV).as_deref() != Some(RESOLV)
            || vfs.mount_point_of(RESOLV).as_deref() != Some("/")
            || vfs.fs_type_at(RESOLV) == Some("bind")
        {
            return Err("refusing to edit a linked or mounted /etc/resolv.conf".into());
        }
        let Some(a) = vfs.stat(RESOLV) else {
            return Ok(Vec::new());
        };
        if a.kind != NodeKind::File || a.nlink > 1 || a.size > 4096 {
            return Err(
                "expected a regular /etc/resolv.conf up to 4 KiB with a single link".into(),
            );
        }
        let mut conf = vec![0; a.size as usize];
        if self
            .vfs_read(vfs, RESOLV, 0, &mut conf, true)
            .map_err(|e| dns_err(&e))?
            != conf.len()
        {
            return Err("short read of /etc/resolv.conf".into());
        }
        Ok(conf)
    }

    fn write_resolver(&self, vfs: &mut MountTable, old: &[u8], new: &[u8]) -> Result<(), String> {
        if old == new {
            return Ok(());
        }
        let create = vfs.stat(RESOLV).is_none();
        if create {
            vfs.create(RESOLV, 0o644).map_err(|e| dns_err(&e))?;
        }
        let replace = |vfs: &mut MountTable, data: &[u8]| {
            if self.vfs_write(vfs, RESOLV, 0, data)? != data.len() {
                return Err(std::io::ErrorKind::WriteZero.into());
            }
            self.vfs_truncate(vfs, RESOLV, data.len() as u64)
        };
        if let Err(e) = replace(vfs, new) {
            if create {
                let _ = vfs.unlink(RESOLV);
            } else {
                let _ = replace(vfs, old);
            }
            return Err(dns_err(&e));
        }
        Ok(())
    }
}

const RESOLV: &str = "/etc/resolv.conf";

fn dns_err(e: &std::io::Error) -> String {
    format!("/etc/resolv.conf: {e}")
}

impl Net {
    pub(in crate::kernel) fn set_egress(&mut self, egress: Box<dyn Egress>) {
        self.install_egress(egress);
        self.reset_external();
    }

    /// The socket table owns the host connections and datagram endpoints.
    /// Dropping only the backend would leave them usable indefinitely.
    fn reset_external(&mut self) {
        self.reset_connections(true);
    }

    /// Link removal, detachment and route changes must not leave established
    /// streams as a path between disconnected networks. Keep unrelated sockets
    /// intact, including host sockets in other namespaces.
    pub(super) fn reconcile_routes(&mut self) {
        self.reset_connections(false);
    }

    fn reset_connections(&mut self, policy_change: bool) {
        for i in 0..self.socks.len() {
            let s = &self.socks[i];
            if !policy_change {
                match &s.kind {
                    // (One that came in from outside goes by no route of
                    // the guest's.)
                    Kind::Host(h)
                        if h.inbound.is_none() && self.egress_to(i, &h.peer).is_none() => {}
                    Kind::Dgram(d) if d.host.is_some() && !self.topology.has_gateway(s.netns) => {}
                    Kind::Pair(p) if p.accepting_netns.is_some() && p.shut_wr != [true; 2] => {
                        let Some(peer) = p.addrs[1] else {
                            continue;
                        };
                        if !matches!(self.topology.path(s.netns,peer),super::bridge::Path::Local{ns,..} if Some(ns)==p.accepting_netns)
                        {
                            if let Kind::Pair(p) = &mut self.socks[i].kind {
                                p.shut_wr = [true; 2];
                            }
                            self.bump_edge(i);
                        }
                        continue;
                    }
                    _ => continue,
                }
            }
            let icmp = match &s.kind {
                Kind::Dgram(d) if d.icmp.is_some() => self.open_icmp(s.netns, s.domain),
                _ => None,
            };
            let s = &mut self.socks[i];
            match &mut s.kind {
                // The egress policy is nothing to a connection from outside.
                Kind::Host(h) if !h.reset && h.inbound.is_none() => {
                    h.conn = Box::new(egress::ResetConn::default());
                    h.reset = true;
                    h.connecting = false;
                    h.linger_until = None;
                    s.opts.error = Errno::ECONNRESET.0;
                }
                Kind::Dgram(d) => {
                    // Existing UDP descriptors lazily obtain a fresh
                    // endpoint on send. ICMP listens even before sending.
                    if d.host.is_some() {
                        s.opts.error = Errno::ENETRESET.0;
                    } else if icmp.is_none() {
                        continue;
                    }
                    d.host = icmp;
                }
                _ => continue,
            }
            self.bump_edge(i);
        }
    }

    /// Wake a blocked receive whose endpoint vanished, just once. SO_ERROR
    /// may also consume this indication.
    pub(super) fn take_dgram_error(&mut self, sock: usize) -> Result<(), i64> {
        let error = std::mem::take(&mut self.socks[sock].opts.error);
        if error == 0 {
            Ok(())
        } else {
            Err(err(Errno(error)))
        }
    }

    fn network_status(&self) -> String {
        let state = self.egress.as_ref().map(|e| e.save_state());
        let mode = match &state {
            None => "none",
            Some(s) if s.backend.as_deref() == Some("pktkit") => "pktkit",
            Some(s) if s.backend.as_deref() != Some("host") => "custom",
            Some(s) if s.allowlist.is_some() => "allow",
            Some(_) => "host",
        };
        let mut text = format!("network {mode}\n");
        if let Some(list) = state.and_then(|s| s.allowlist) {
            for pattern in list.patterns() {
                writeln!(text, "allow-host {pattern}").unwrap();
            }
            writeln!(
                text,
                "allow-by-address {}",
                if list.allows_by_address() {
                    "yes"
                } else {
                    "no"
                }
            )
            .unwrap();
        }
        let source = if self.link_override.is_some() {
            "override"
        } else {
            "default"
        };
        writeln!(text, "link-source {source}").unwrap();
        if let Some(link) = self.link_override.or_else(|| self.link()) {
            let (mtu, addrs) = link_image(link);
            writeln!(text, "link {mtu} {}", addrs.join(" ")).unwrap();
        }
        text
    }
}

/// Share validation between control and snapshot decoding. Invalid prefix
/// lengths must never reach the routing and netlink code.
pub(super) fn parse_link(mtu: u32, addrs: &[impl AsRef<str>]) -> Result<Link, String> {
    if !(68..=65535).contains(&mtu) || !(1..=2).contains(&addrs.len()) {
        return Err("expected MTU 68..65535 and one or two CIDR addresses".into());
    }
    let mut link = Link {
        mtu,
        v4: None,
        v6: None,
    };
    for addr in addrs {
        let (ip, prefix) = addr.as_ref().split_once('/').ok_or("expected IP/prefix")?;
        let ip: IpAddr = ip.parse().map_err(|_| "invalid link address")?;
        let p: u8 = prefix.parse().map_err(|_| "invalid prefix length")?;
        if ip.is_multicast() || ip.is_loopback() || ip.is_unspecified() {
            return Err("expected a unicast address on tun0".into());
        }
        match ip {
            IpAddr::V4(a) if link.v4.is_none() && !a.is_broadcast() && p <= 32 => {
                link.v4 = Some((a.octets(), p));
            }
            IpAddr::V6(a) if link.v6.is_none() && a.to_ipv4_mapped().is_none() && p <= 128 => {
                if mtu < 1280 {
                    return Err("IPv6 needs MTU >= 1280".into());
                }
                link.v6 = Some((a.octets(), p));
            }
            _ => {
                return Err(
                    "expected at most one IPv4 and one IPv6 address with valid prefixes".into(),
                );
            }
        }
    }
    Ok(link)
}

pub(super) fn link_image(link: Link) -> (u32, Vec<String>) {
    let mut addrs = vec![];
    if let Some((v4, p)) = link.v4 {
        addrs.push(format!("{}/{p}", Ipv4Addr::from(v4)));
    }
    if let Some((v6, p)) = link.v6 {
        addrs.push(format!("{}/{p}", Ipv6Addr::from(v6)));
    }
    (link.mtu, addrs)
}
