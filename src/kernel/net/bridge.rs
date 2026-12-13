//! Guest-created Ethernet links. A veth pair joins two network namespaces,
//! or connects a namespace to a bridge. The kernel routes socket traffic
//! through these links without attaching devices to the host.
use super::{
    AF_INET, AF_INET6, Errno, IF_OPER_DOWN, IF_OPER_UP, IFA_ADDRESS, IFA_LOCAL, IFF_LOWER_UP,
    IFF_MULTICAST, IFF_RUNNING, IFF_UP, IFLA_ADDRESS, IFLA_IFNAME, IFLA_MTU, IFLA_TXQLEN, Iface,
    InetAddr, Net, RTA_DST, RTA_OIF, RTM_NEWADDR, RTM_NEWLINK, RTM_NEWROUTE, RTM_SETLINK,
    TUN_IFINDEX, encode_rtattr, mask_prefix, nlmsg_align, set_link,
};
use std::collections::BTreeMap;

const IFLA_LINK: u16 = 5;
const IFLA_MASTER: u16 = 10;
const IFLA_LINKINFO: u16 = 18;
const IFLA_NET_NS_PID: u16 = 19;
const IFLA_NET_NS_FD: u16 = 28;
const IFLA_INFO_KIND: u16 = 1;
const IFLA_INFO_DATA: u16 = 2;
const VETH_INFO_PEER: u16 = 1;
const IFF_BROADCAST: u32 = 2;
const NLM_F_CREATE: u16 = 0x400;
const NLM_F_EXCL: u16 = 0x200;
const NLM_F_REPLACE: u16 = 0x100;
pub(super) const RTA_GATEWAY: u16 = 5;
pub(super) const RTM_DELLINK: u16 = 17;
pub(super) const RTM_DELADDR: u16 = 21;
pub(super) const RTM_DELROUTE: u16 = 25;
const MAX_LINKS: usize = 4096;

#[derive(Default, Debug)]
pub(super) struct Topology {
    links: BTreeMap<i32, Device>,
    next: i32,
    routes: Vec<Route>,
}

#[derive(Clone, Debug)]
pub(super) struct Device {
    index: i32,
    ns: u32,
    name: String,
    /// Zero denotes a bridge. The ends of a veth point at each other.
    peer: i32,
    master: i32,
    pub(super) mac: [u8; 6],
    up: bool,
    mtu: u32,
    txqlen: u32,
    addresses: Vec<Prefix>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Prefix {
    v6: bool,
    ip: [u8; 16],
    bits: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Route {
    index: i32,
    dst: Prefix,
    gateway: Option<[u8; 16]>,
}

impl Prefix {
    fn contains(self, ip: [u8; 16], v6: bool) -> bool {
        self.v6 == v6 && mask_prefix(&self.ip, self.bits) == mask_prefix(&ip, self.bits)
    }

    fn address(self) -> InetAddr {
        InetAddr {
            v6: self.v6,
            ip: self.ip,
            port: 0,
        }
    }
}

impl Device {
    fn new(index: i32, ns: u32, name: String) -> Self {
        let [a, b, c, d] = index.to_be_bytes();
        Self {
            index,
            ns,
            name,
            peer: 0,
            master: 0,
            mac: [2, 0x42, a, b, c, d],
            mtu: 1500,
            txqlen: 1000,
            up: false,
            addresses: Vec::new(),
        }
    }

    fn iface(&self, carrier: bool) -> Iface {
        let mut flags = IFF_BROADCAST | IFF_MULTICAST;
        if self.up {
            flags |= IFF_UP;
        }
        if carrier {
            flags |= IFF_RUNNING | IFF_LOWER_UP;
        }
        let v4 = self
            .addresses
            .iter()
            .find(|a| !a.v6)
            .map(|a| (a.ip[..4].try_into().unwrap(), a.bits));
        let v6 = self.addresses.iter().find(|a| a.v6).map(|a| (a.ip, a.bits));
        Iface {
            name: self.name.clone(),
            index: self.index,
            hwtype: 1,
            flags,
            mtu: self.mtu,
            txqlen: self.txqlen,
            operstate: if carrier { IF_OPER_UP } else { IF_OPER_DOWN },
            v4,
            v6,
            device: Some(self.clone()),
        }
    }

    pub(super) fn encode(&self, payload: &mut Vec<u8>) {
        payload.extend(encode_rtattr(IFLA_ADDRESS, &self.mac));
        if self.peer != 0 {
            payload.extend(encode_rtattr(IFLA_LINK, &self.peer.to_le_bytes()));
        }
        if self.master != 0 {
            payload.extend(encode_rtattr(IFLA_MASTER, &self.master.to_le_bytes()));
        }
        let name = if self.peer == 0 {
            &b"bridge\0"[..]
        } else {
            b"veth\0"
        };
        let info = encode_rtattr(IFLA_INFO_KIND, name);
        payload.extend(encode_rtattr(IFLA_LINKINFO, &info));
    }

    fn configure(&mut self, msg: &[u8], attrs: &Attrs<'_>) -> Result<(), Errno> {
        let flags = number(msg.get(8..12).ok_or(Errno::EINVAL)?)?;
        let change = number(msg.get(12..16).ok_or(Errno::EINVAL)?)?;
        if change & IFF_UP != 0 || flags & IFF_UP != 0 {
            self.up = flags & IFF_UP != 0;
        }
        if let Some(name) = attrs.name()? {
            self.name = name;
        }
        if let Some(mtu) = attrs.num(IFLA_MTU)? {
            if !(68..=65535).contains(&mtu) {
                return Err(Errno::EINVAL);
            }
            self.mtu = mtu;
        }
        if let Some(qlen) = attrs.num(IFLA_TXQLEN)? {
            self.txqlen = qlen;
        }
        if let Some(mac) = attrs.get(IFLA_ADDRESS) {
            let addr: [u8; 6] = mac.try_into().map_err(|_| Errno::EINVAL)?;
            if addr == [0; 6] || addr[0] & 1 != 0 {
                return Err(Errno::EINVAL);
            }
            self.mac = addr;
        }
        if let Some(master) = attrs.num(IFLA_MASTER)? {
            self.master = master as i32;
        }
        Ok(())
    }
}

fn number(b: &[u8]) -> Result<u32, Errno> {
    Ok(u32::from_le_bytes(b.try_into().map_err(|_| Errno::EINVAL)?))
}

fn bytes(b: &[u8]) -> &[u8] {
    b.split(|&c| c == 0).next().unwrap_or_default()
}

fn ip_bytes(b: &[u8], v6: bool) -> Result<[u8; 16], Errno> {
    if b.len() != if v6 { 16 } else { 4 } {
        return Err(Errno::EINVAL);
    }
    let mut ip = [0; 16];
    ip[..b.len()].copy_from_slice(b);
    Ok(ip)
}

fn family(f: u8) -> Result<bool, Errno> {
    match u16::from(f) {
        AF_INET => Ok(false),
        AF_INET6 => Ok(true),
        _ => Err(Errno::EAFNOSUPPORT),
    }
}

fn valid_name(n: &str) -> bool {
    !n.is_empty()
        && n.len() < 16
        && n != "."
        && n != ".."
        && !n
            .bytes()
            .any(|b| b == 0 || b == b'/' || b == b':' || b.is_ascii_whitespace())
}

/// A netlink attribute stream. Nested flags do not change the attribute id.
struct Attrs<'a>(BTreeMap<u16, &'a [u8]>);

impl<'a> Attrs<'a> {
    fn parse(mut b: &'a [u8]) -> Result<Self, Errno> {
        let mut out = BTreeMap::new();
        while !b.is_empty() {
            if b.len() < 4 {
                return Err(Errno::EINVAL);
            }
            let len = usize::from(u16::from_le_bytes([b[0], b[1]]));
            let ty = u16::from_le_bytes([b[2], b[3]]) & 0x3fff;
            let val = b.get(4..len).ok_or(Errno::EINVAL)?;
            out.insert(ty, val);
            b = b.get(nlmsg_align(len)..).unwrap_or_default();
        }
        Ok(Self(out))
    }
    fn get(&self, ty: u16) -> Option<&'a [u8]> {
        self.0.get(&ty).copied()
    }
    fn num(&self, ty: u16) -> Result<Option<u32>, Errno> {
        self.get(ty).map(number).transpose()
    }
    fn name(&self) -> Result<Option<String>, Errno> {
        let Some(n) = self.get(IFLA_IFNAME) else {
            return Ok(None);
        };
        let name = std::str::from_utf8(bytes(n)).map_err(|_| Errno::EINVAL)?;
        if !valid_name(name) {
            return Err(Errno::EINVAL);
        }
        Ok(Some(name.to_owned()))
    }
    fn netns(&self, ns: u32, lookup: &dyn Fn(i32) -> Result<u32, Errno>) -> Result<u32, Errno> {
        if self.get(IFLA_NET_NS_PID).is_some() {
            return Err(Errno::EOPNOTSUPP);
        }
        self.num(IFLA_NET_NS_FD)?
            .map_or(Ok(ns), |fd| lookup(fd as i32))
    }
}

impl Topology {
    fn devices(&self, ns: u32) -> impl Iterator<Item = &Device> {
        self.links.values().filter(move |d| d.ns == ns)
    }
    fn live(&self, d: &Device) -> bool {
        d.up && (d.peer == 0 || self.links.get(&d.peer).is_some_and(|p| p.up))
    }
    pub(super) fn ifaces(&self, ns: u32) -> impl Iterator<Item = Iface> {
        self.devices(ns).map(|d| d.iface(self.live(d)))
    }
    pub(super) fn set_up(&mut self, index: i32, up: bool) {
        if let Some(d) = self.links.get_mut(&index) {
            d.up = up;
        }
    }
    fn check(&self, d: &Device) -> Result<(), Errno> {
        if matches!(d.name.as_str(), "lo" | "tun0")
            || self
                .devices(d.ns)
                .any(|other| other.index != d.index && other.name == d.name)
        {
            return Err(Errno::EEXIST);
        }
        if d.master != 0
            && (d.peer == 0
                || !self
                    .links
                    .get(&d.master)
                    .is_some_and(|m| m.peer == 0 && m.ns == d.ns))
        {
            return Err(Errno::EINVAL);
        }
        Ok(())
    }
    fn delete(&mut self, index: i32) {
        if let Some(d) = self.links.remove(&index) {
            self.links.remove(&d.peer);
            for slave in self.links.values_mut().filter(|p| p.master == index) {
                slave.master = 0;
            }
            self.routes
                .retain(|r| r.index != index && r.index != d.peer);
        }
    }
    fn link(
        &mut self,
        ns: u32,
        ty: u16,
        flags: u16,
        b: &[u8],
        lookup: &dyn Fn(i32) -> Result<u32, Errno>,
    ) -> Result<(), Errno> {
        let msg = b.get(..16).ok_or(Errno::EINVAL)?;
        let attrs = Attrs::parse(&b[16..])?;
        let index = number(&msg[4..8])? as i32;
        let name = attrs.name()?;
        let found = self
            .devices(ns)
            .find(|d| {
                (index != 0 && d.index == index) || (index == 0 && Some(&d.name) == name.as_ref())
            })
            .cloned();
        if let Some(mut d) = found {
            if ty == RTM_DELLINK {
                self.delete(d.index);
                return Ok(());
            }
            if ty == RTM_NEWLINK && flags & NLM_F_EXCL != 0 {
                return Err(Errno::EEXIST);
            }
            let target = attrs.netns(ns, lookup)?;
            if target != ns {
                d.ns = target;
                d.up = false;
                d.master = 0;
                d.addresses.clear();
            }
            d.configure(msg, &attrs)?;
            self.check(&d)?;
            if target != ns {
                self.routes.retain(|r| r.index != d.index);
            }
            self.links.insert(d.index, d);
            return Ok(());
        }
        if ty != RTM_NEWLINK || flags & NLM_F_CREATE == 0 {
            return Err(Errno::ENODEV);
        }
        if self.links.len() + 2 > MAX_LINKS {
            return Err(Errno::ENOSPC);
        }
        let info = Attrs::parse(attrs.get(IFLA_LINKINFO).ok_or(Errno::EINVAL)?)?;
        let index = self
            .next
            .max(TUN_IFINDEX)
            .checked_add(1)
            .filter(|&i| i < i32::MAX)
            .ok_or(Errno::ENOSPC)?;
        let mut d = Device::new(index, attrs.netns(ns, lookup)?, name.ok_or(Errno::EINVAL)?);
        d.configure(msg, &attrs)?;
        match info.get(IFLA_INFO_KIND).map(bytes) {
            Some(b"bridge") => {
                self.check(&d)?;
                self.next = index;
            }
            Some(b"veth") => {
                let data = Attrs::parse(info.get(IFLA_INFO_DATA).ok_or(Errno::EINVAL)?)?;
                let peer = data.get(VETH_INFO_PEER).ok_or(Errno::EINVAL)?;
                let pa = Attrs::parse(peer.get(16..).ok_or(Errno::EINVAL)?)?;
                let mut p = Device::new(
                    index + 1,
                    pa.netns(ns, lookup)?,
                    pa.name()?.ok_or(Errno::EINVAL)?,
                );
                p.mtu = d.mtu;
                d.peer = p.index;
                p.peer = d.index;
                p.configure(peer, &pa)?;
                self.check(&d)?;
                self.check(&p)?;
                if d.ns == p.ns && d.name == p.name {
                    return Err(Errno::EEXIST);
                }
                self.next = p.index;
                self.links.insert(p.index, p);
            }
            _ => return Err(Errno::EOPNOTSUPP),
        }
        self.links.insert(d.index, d);
        Ok(())
    }

    fn address(&mut self, ns: u32, ty: u16, flags: u16, b: &[u8]) -> Result<(), Errno> {
        let attrs = Attrs::parse(b.get(8..).ok_or(Errno::EINVAL)?)?;
        let v6 = family(b[0])?;
        let index = number(&b[4..8])? as i32;
        let ip = ip_bytes(
            attrs
                .get(IFA_LOCAL)
                .or_else(|| attrs.get(IFA_ADDRESS))
                .ok_or(Errno::EINVAL)?,
            v6,
        )?;
        // Loopback belongs to every namespace independently of the
        // bridge table. bubblewrap assigns its conventional address
        // before RTM_NEWLINK brings it up. set_lo publishes both fixed
        // addresses at that point. Never add aliases or peer routes here.
        if index == super::LOOPBACK_IFINDEX {
            let canonical = super::loopback_ip(v6);
            let peer = attrs
                .get(IFA_ADDRESS)
                .map(|p| ip_bytes(p, v6))
                .transpose()?;
            return if ty == RTM_NEWADDR
                && ip == canonical
                && b[1] == if v6 { 128 } else { 8 }
                && peer.is_none_or(|p| p == canonical)
            {
                Ok(())
            } else {
                Err(Errno::EOPNOTSUPP)
            };
        }
        let d = self
            .links
            .get_mut(&index)
            .filter(|d| d.ns == ns)
            .ok_or(Errno::ENODEV)?;
        let prefix = Prefix { ip, v6, bits: b[1] };
        let a = prefix.address();
        if b[1] > if v6 { 128 } else { 32 }
            || a.valid_bind()
            || a.is_multicast()
            || a.unmapped().is_some()
        {
            return Err(Errno::EINVAL);
        }
        if let Some(i) = d.addresses.iter().position(|a| a.ip == ip && a.v6 == v6) {
            if ty == RTM_DELADDR {
                d.addresses.remove(i);
            } else if flags & NLM_F_EXCL != 0 {
                return Err(Errno::EEXIST);
            } else {
                d.addresses[i] = prefix;
            }
        } else if ty == RTM_DELADDR {
            return Err(Errno::EADDRNOTAVAIL);
        } else if d.addresses.len() >= 64 {
            return Err(Errno::ENOSPC);
        } else {
            d.addresses.push(prefix);
        }
        Ok(())
    }

    fn route(&mut self, ns: u32, ty: u16, flags: u16, b: &[u8]) -> Result<(), Errno> {
        let attrs = Attrs::parse(b.get(12..).ok_or(Errno::EINVAL)?)?;
        let v6 = family(b[0])?;
        if b[1] > if v6 { 128 } else { 32 } {
            return Err(Errno::EINVAL);
        }
        let ip = attrs
            .get(RTA_DST)
            .map(|a| ip_bytes(a, v6))
            .transpose()?
            .unwrap_or_default();
        let dst = Prefix {
            ip: mask_prefix(&ip, b[1]),
            bits: b[1],
            v6,
        };
        let gateway = attrs
            .get(RTA_GATEWAY)
            .map(|a| ip_bytes(a, v6))
            .transpose()?;
        let oif = attrs.num(RTA_OIF)?.unwrap_or_default() as i32;
        let existing = self
            .routes
            .iter()
            .position(|r| r.dst == dst && self.links.get(&r.index).is_some_and(|d| d.ns == ns));
        if ty == RTM_DELROUTE {
            let i = existing
                .filter(|&i| oif == 0 || self.routes[i].index == oif)
                .ok_or(Errno::ESRCH)?;
            self.routes.remove(i);
            return Ok(());
        }
        let index = self
            .devices(ns)
            .find(|d| {
                (oif == 0 || d.index == oif)
                    && gateway.is_none_or(|gw| d.addresses.iter().any(|a| a.contains(gw, v6)))
            })
            .ok_or(Errno::ENETUNREACH)?
            .index;
        let r = Route {
            index,
            dst,
            gateway,
        };
        if let Some(i) = existing {
            if flags & NLM_F_REPLACE == 0 {
                return Err(Errno::EEXIST);
            }
            self.routes[i] = r;
        } else {
            if self.routes.len() >= MAX_LINKS * 4 {
                return Err(Errno::ENOSPC);
            }
            self.routes.push(r);
        }
        Ok(())
    }
}

pub(super) fn mutate(
    net: &mut Net,
    ns: u32,
    ty: u16,
    flags: u16,
    body: &[u8],
    lookup: &dyn Fn(i32) -> Result<u32, Errno>,
) -> Result<(), Errno> {
    let payload = body.get(16..).ok_or(Errno::EINVAL)?;
    match ty {
        RTM_SETLINK | RTM_NEWLINK | RTM_DELLINK => {
            let idx = number(payload.get(4..8).ok_or(Errno::EINVAL)?)? as i32;
            if ty != RTM_DELLINK
                && (matches!(idx, 1 | 2) || (idx == 0 && super::link_name(body) == Some(b"lo")))
            {
                let e = set_link(net, ns, true, body);
                return if e == 0 { Ok(()) } else { Err(Errno(e)) };
            }
            net.topology.link(ns, ty, flags, payload, lookup)
        }
        RTM_NEWADDR | RTM_DELADDR => net.topology.address(ns, ty, flags, payload),
        RTM_NEWROUTE | RTM_DELROUTE => net.topology.route(ns, ty, flags, payload),
        _ => Err(Errno::EOPNOTSUPP),
    }
}

impl Route {
    fn encode(self, seq: u32, pid: u32, source: Option<[u8; 16]>) -> Vec<u8> {
        let v6 = self.dst.v6;
        let size = if v6 { 16 } else { 4 };
        let family = if v6 { AF_INET6 } else { AF_INET };
        super::build_rtm_newroute(
            seq,
            pid,
            family,
            self.index,
            (self.dst.bits != 0).then_some((&self.dst.ip[..size], self.dst.bits)),
            source.as_ref().map(|a| &a[..size]),
            self.gateway.as_ref().map(|a| &a[..size]),
        )
    }
}

impl Topology {
    fn table(&self, ns: u32) -> impl Iterator<Item = (Route, Option<[u8; 16]>)> {
        let connected = self.devices(ns).filter(|d| d.up).flat_map(|d| {
            d.addresses.iter().map(|a| {
                (
                    Route {
                        index: d.index,
                        dst: Prefix {
                            ip: mask_prefix(&a.ip, a.bits),
                            ..*a
                        },
                        gateway: None,
                    },
                    Some(a.ip),
                )
            })
        });
        let routes = self.routes.iter().filter_map(move |r| {
            let d = self.links.get(&r.index).filter(|d| d.ns == ns && d.up)?;
            let source = d
                .addresses
                .iter()
                .find(|a| a.v6 == r.dst.v6 && r.gateway.is_none_or(|gw| a.contains(gw, a.v6)))
                .map(|a| a.ip);
            Some((*r, source))
        });
        connected.chain(routes)
    }

    fn lookup(&self, ns: u32, ip: [u8; 16], v6: bool) -> Option<(Route, Option<[u8; 16]>)> {
        self.table(ns)
            .filter(|(r, _)| r.dst.contains(ip, v6))
            .max_by_key(|(r, _)| (r.dst.bits, r.gateway.is_none()))
    }

    pub(super) fn route_dump(&self, ns: u32, seq: u32, pid: u32, family: u16) -> Vec<Vec<u8>> {
        self.table(ns)
            .filter(|(r, _)| family == 0 || family == if r.dst.v6 { AF_INET6 } else { AF_INET })
            .map(|(r, src)| r.encode(seq, pid, src))
            .collect()
    }

    pub(super) fn route_get(
        &self,
        ns: u32,
        seq: u32,
        pid: u32,
        b: &[u8],
    ) -> Result<Vec<u8>, Errno> {
        let attrs = Attrs::parse(b.get(12..).ok_or(Errno::EINVAL)?)?;
        let v6 = family(b[0])?;
        let ip = ip_bytes(attrs.get(RTA_DST).ok_or(Errno::EINVAL)?, v6)?;
        let (mut r, src) = self.lookup(ns, ip, v6).ok_or(Errno::ENETUNREACH)?;
        r.dst.ip = ip;
        r.dst.bits = if v6 { 128 } else { 32 };
        Ok(r.encode(seq, pid, src))
    }
}

impl Device {
    pub(super) fn encode_addrs(
        &self,
        seq: u32,
        pid: u32,
        iface: &Iface,
        family: u16,
    ) -> impl Iterator<Item = Vec<u8>> {
        self.addresses.iter().filter_map(move |a| {
            let af = if a.v6 { AF_INET6 } else { AF_INET };
            let bytes = if a.v6 { &a.ip[..] } else { &a.ip[..4] };
            (family == 0 || family == af)
                .then(|| super::build_rtm_newaddr(seq, pid, iface, af, bytes, a.bits))
        })
    }
}

/// The guest-facing side of a route. Only a gateway in the initial namespace
/// may masquerade guest traffic onto the VM's existing egress backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Path {
    Local { ns: u32, source: [u8; 16] },
    External { source: Option<[u8; 16]> },
    Unreachable,
}

impl Path {
    pub(super) fn source(self) -> Option<[u8; 16]> {
        match self {
            Self::Local { source, .. } => Some(source),
            Self::External { source } => source,
            Self::Unreachable => None,
        }
    }
}

impl Device {
    fn has(&self, v6: bool, ip: [u8; 16]) -> bool {
        self.addresses.iter().any(|a| a.v6 == v6 && a.ip == ip)
    }
}

impl Topology {
    pub(super) fn owns(&self, ns: u32, a: InetAddr) -> bool {
        self.devices(ns).any(|d| d.has(a.v6, a.ip))
    }

    /// A bridge joins just the remote ends of its active ports. An
    /// unattached veth reaches only its peer. Never resolve an address by
    /// globally searching other namespaces, even for overlapping subnets.
    fn neighbour(&self, index: i32, v6: bool, ip: [u8; 16]) -> Option<&Device> {
        let d = self.links.get(&index)?;
        if !self.live(d) {
            return None;
        }
        let bridge = if d.peer == 0 {
            d
        } else {
            let p = self.links.get(&d.peer)?;
            if p.master == 0 {
                return p.has(v6, ip).then_some(p);
            }
            self.links.get(&p.master)?
        };
        if !bridge.up {
            return None;
        }
        if bridge.has(v6, ip) {
            return Some(bridge);
        }
        self.devices(bridge.ns)
            .filter(|p| p.master == bridge.index && p.up)
            .filter_map(|p| self.links.get(&p.peer))
            .find(|p| p.up && p.index != index && p.has(v6, ip))
    }

    pub(super) fn path(&self, ns: u32, dest: InetAddr) -> Path {
        let a = dest.unmapped().unwrap_or(dest);
        if a.valid_bind() {
            return Path::Local {
                ns,
                source: super::loopback_ip(a.v6),
            };
        }
        if self.owns(ns, a) {
            return Path::Local { ns, source: a.ip };
        }
        let selected = self.lookup(ns, a.ip, a.v6);
        if let Some((r, Some(source))) = selected {
            if let Some(gw) = r.gateway {
                if self.neighbour(r.index, a.v6, gw).is_none_or(|d| d.ns != 0) {
                    return Path::Unreachable;
                }
            } else {
                return self
                    .neighbour(r.index, a.v6, a.ip)
                    .map_or(Path::Unreachable, |d| Path::Local { ns: d.ns, source });
            }
        } else if selected.is_some() || ns != 0 {
            return Path::Unreachable;
        }
        // Don't leak traffic for another container subnet out to the
        // underlay. This also covers links that have just been brought down.
        if self
            .devices(0)
            .any(|d| d.addresses.iter().any(|p| p.contains(a.ip, a.v6)))
        {
            return Path::Unreachable;
        }
        Path::External {
            source: selected.and_then(|(_, src)| src),
        }
    }

    pub(super) fn has_gateway(&self, ns: u32) -> bool {
        ns == 0
            || self.table(ns).any(|(r, src)| {
                src.is_some()
                    && r.gateway.is_some_and(|gw| {
                        self.neighbour(r.index, r.dst.v6, gw)
                            .is_some_and(|d| d.ns == 0)
                    })
            })
    }
}

mod snapshot;

impl Net {
    pub(in crate::kernel) fn proc_network(&self, ns: u32) -> (String, String) {
        use std::fmt::Write;
        let mut devices = String::new();
        let mut routes = String::new();
        for dev in self
            .ifaces_of(ns)
            .into_iter()
            .filter(|d| d.index != super::LOOPBACK_IFINDEX)
        {
            let _ = writeln!(devices, "{:>6}: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0", dev.name);
        }
        for (route, _) in self.topology.table(ns).filter(|(r, _)| !r.dst.v6) {
            let d = &self.topology.links[&route.index];
            let ip = |ip: [u8; 16]| u32::from_le_bytes(ip[..4].try_into().unwrap());
            let dest = ip(route.dst.ip);
            let gateway = route.gateway.map_or(0, ip);
            let flags = if route.gateway.is_some() { 3 } else { 1 };
            let mask = ip(mask_prefix(&[0xff; 16], route.dst.bits));
            let _ = writeln!(
                routes,
                "{}\t{dest:08X}\t{gateway:08X}\t{flags:04X}\t0\t0\t0\t{mask:08X}\t0\t0\t0",
                d.name
            );
        }
        (devices, routes)
    }
}
