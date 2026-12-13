//! pktkit dials UDP with a fresh local port. Keep the source port seen
//! on the wire stable across restores, including replies already in flight.
//! Both directions are keyed by the remote endpoint as pktkit can reuse a
//! local port across peers. A port table belongs to a single link.

use super::{MAX_UDP_PEERS, Tunnel, TunnelDgram, UdpConn, sockaddr};
use crate::snapshot::image::{InetImage, TunnelUdpImage};
use crate::snapshot::rec::Bytes;
use pktkit::Packet;
use std::collections::HashMap;
use std::io;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub(super) struct Ports {
    to_wire: HashMap<(SocketAddr, u16), u16>,
    from_wire: HashMap<(SocketAddr, u16), u16>,
}

impl Ports {
    pub(super) fn translate(ports: &Mutex<Self>, packet: &mut Packet, inbound: bool) -> bool {
        let Some(udp) = packet.udp() else { return true };
        let (Some(src), Some(dst)) = (packet.src_addr(), packet.dst_addr()) else {
            return false;
        };
        let (local, mapped) = {
            let ports = ports.lock().unwrap();
            if inbound {
                let key = (SocketAddr::new(src, udp.src_port()), udp.dst_port());
                let Some(&port) = ports.from_wire.get(&key) else {
                    // Never deliver a packet addressed to an internal-only port.
                    return !ports.to_wire.contains_key(&key);
                };
                (key.1, port)
            } else {
                let key = (SocketAddr::new(dst, udp.dst_port()), udp.src_port());
                let Some(&port) = ports.to_wire.get(&key) else {
                    return true;
                };
                (key.1, port)
            }
        };
        if local == mapped {
            return true;
        }
        // Do not repair a damaged datagram when rewriting the port.
        if inbound && packet.verify_transport_checksum() == Some(false) {
            return false;
        }
        let udp = packet.udp_mut().unwrap();
        if inbound {
            udp.set_dst_port(mapped);
        } else {
            udp.set_src_port(mapped);
        }
        packet.recompute_transport_checksum()
    }
}

pub(super) struct Peer {
    pub(super) conn: UdpConn,
    wire: u16,
    ports: Arc<Mutex<Ports>>,
}

impl Peer {
    pub(super) fn current(&self, tunnel: &Tunnel) -> bool {
        Arc::ptr_eq(&self.ports, &tunnel.inner.lock().unwrap().ports)
    }

    pub(super) fn dial(tunnel: &Tunnel, dest: SocketAddr, saved: Option<u16>) -> io::Result<Self> {
        let (client, ports) = tunnel.client_for(dest.is_ipv6())?;
        let conn = client.dial_udp(dest)?;
        conn.set_nonblocking(true);
        let internal = conn.local_addr().port();
        let wire = {
            let mut p = ports.lock().unwrap();
            let available = |port: &u16| !p.from_wire.contains_key(&(dest, *port));
            let wire = match saved {
                Some(port) if port != 0 && available(&port) => port,
                Some(_) => return Err(io::ErrorKind::InvalidData.into()),
                None if available(&internal) => internal,
                None => (49152..=65535)
                    .find(available)
                    .ok_or(io::ErrorKind::AddrInUse)?,
            };
            p.to_wire.insert((dest, internal), wire);
            p.from_wire.insert((dest, wire), internal);
            wire
        };
        Ok(Self { conn, wire, ports })
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        let mut p = self.ports.lock().unwrap();
        let peer = self.conn.peer_addr();
        p.to_wire.remove(&(peer, self.conn.local_addr().port()));
        p.from_wire.remove(&(peer, self.wire));
    }
}

impl TunnelDgram {
    pub(super) fn save_peers(&self) -> TunnelUdpImage {
        let mut keys: Vec<_> = self
            .socks
            .iter()
            .filter_map(|(&k, p)| p.current(&self.tunnel).then_some(k))
            .collect();
        keys.sort_unstable();
        let peers = keys
            .into_iter()
            .map(|(ip, v6, port)| {
                (
                    InetImage {
                        ip: Bytes(ip.to_vec()),
                        v6,
                        port,
                    },
                    self.socks[&(ip, v6, port)].wire,
                )
            })
            .collect();
        TunnelUdpImage {
            peers,
            ..Default::default()
        }
    }

    pub(super) fn restore_peers(&mut self, saved: &TunnelUdpImage) -> io::Result<()> {
        if saved.peers.len() > MAX_UDP_PEERS {
            return Err(io::ErrorKind::InvalidData.into());
        }
        for (addr, wire) in &saved.peers {
            let ip = addr
                .ip
                .0
                .as_slice()
                .try_into()
                .map_err(|_| io::ErrorKind::InvalidData)?;
            let key = (ip, addr.v6, addr.port);
            if crate::kernel::egress::refused(ip, addr.v6) || self.socks.contains_key(&key) {
                return Err(io::ErrorKind::InvalidData.into());
            }
            let peer = Peer::dial(&self.tunnel, sockaddr(ip, addr.v6, addr.port), Some(*wire))?;
            self.socks.insert(key, peer);
        }
        Ok(())
    }
}
