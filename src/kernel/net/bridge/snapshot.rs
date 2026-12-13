//! Images use stable link indices. Restore the entire graph before validating
//! references so either end of a pair can precede its peer or master.
use super::{
    Device, MAX_LINKS, Prefix, Route, TUN_IFINDEX, Topology, ip_bytes, mask_prefix, valid_name,
};
use crate::snapshot::{image as img, rec::Bytes};

fn address(ip: &[u8; 16], v6: bool) -> Bytes {
    Bytes(ip[..if v6 { 16 } else { 4 }].to_vec())
}

impl Prefix {
    fn image(self) -> (Bytes, u8) {
        (address(&self.ip, self.v6), self.bits)
    }

    fn decode((ip, bits): &(Bytes, u8)) -> Result<Self, String> {
        let v6 = ip.0.len() == 16;
        if *bits > if v6 { 128 } else { 32 } {
            return Err("invalid network prefix".into());
        }
        let ip = ip_bytes(&ip.0, v6).map_err(|_| "invalid network address")?;
        Ok(Self {
            v6,
            ip,
            bits: *bits,
        })
    }
}

impl Topology {
    pub(in crate::kernel::net) fn image(&self) -> Option<img::NetworkTopologyImage> {
        (self.next != 0).then(|| img::NetworkTopologyImage {
            last_index: self.next,
            links: self
                .links
                .values()
                .map(|d| img::EthernetImage {
                    index: d.index,
                    netns: d.ns,
                    name: d.name.clone(),
                    peer: d.peer,
                    master: d.master,
                    mac: Bytes(d.mac.to_vec()),
                    up: d.up,
                    mtu: d.mtu,
                    txqlen: d.txqlen,
                    addresses: d.addresses.iter().map(|a| a.image()).collect(),
                })
                .collect(),
            routes: self
                .routes
                .iter()
                .map(|r| img::RouteImage {
                    index: r.index,
                    destination: r.dst.image(),
                    gateway: r.gateway.map(|ip| address(&ip, r.dst.v6)),
                })
                .collect(),
        })
    }

    pub(in crate::kernel::net) fn restore(
        image: Option<&img::NetworkTopologyImage>,
    ) -> Result<Self, String> {
        let Some(image) = image else {
            return Ok(Self::default());
        };
        if image.last_index <= TUN_IFINDEX
            || image.links.len() > MAX_LINKS
            || image.routes.len() > MAX_LINKS * 4
        {
            return Err("invalid guest network size".into());
        }
        let mut topology = Self {
            next: image.last_index,
            ..Self::default()
        };
        for i in &image.links {
            let mac: [u8; 6] = i.mac.0.as_slice().try_into().map_err(|_| "invalid MAC")?;
            if i.index <= TUN_IFINDEX
                || i.index > image.last_index
                || !valid_name(&i.name)
                || i.addresses.len() > 64
                || !(68..=65535).contains(&i.mtu)
                || mac == [0; 6]
                || mac[0] & 1 != 0
            {
                return Err("invalid Ethernet link".into());
            }
            let mut d = Device::new(i.index, i.netns, i.name.clone());
            d.peer = i.peer;
            d.master = i.master;
            d.mac = mac;
            d.up = i.up;
            d.mtu = i.mtu;
            d.txqlen = i.txqlen;
            for saved in &i.addresses {
                let p = Prefix::decode(saved)?;
                let a = p.address();
                if a.valid_bind() || a.is_multicast() || a.unmapped().is_some() || d.has(a.v6, a.ip)
                {
                    return Err("invalid interface address".into());
                }
                d.addresses.push(p);
            }
            if topology.links.insert(d.index, d).is_some() {
                return Err("duplicate link index".into());
            }
        }
        for d in topology.links.values() {
            topology
                .check(d)
                .map_err(|_| "invalid link name or bridge master")?;
            if d.peer != 0
                && (d.peer == d.index
                    || topology
                        .links
                        .get(&d.peer)
                        .is_none_or(|p| p.peer != d.index))
            {
                return Err("invalid veth peer".into());
            }
        }
        for i in &image.routes {
            let dst = Prefix::decode(&i.destination)?;
            if !topology.links.contains_key(&i.index) || mask_prefix(&dst.ip, dst.bits) != dst.ip {
                return Err("invalid guest route".into());
            }
            let gateway = i
                .gateway
                .as_ref()
                .map(|g| ip_bytes(&g.0, dst.v6))
                .transpose()
                .map_err(|_| "invalid gateway address")?;
            topology.routes.push(Route {
                index: i.index,
                dst,
                gateway,
            });
        }
        Ok(topology)
    }
}
