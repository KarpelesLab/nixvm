//! A local update transfers the host's open file descriptions, in guest
//! socket slot order. Socket queues, options and half-closes stay in the OS.
//! Neither side reads, writes or shuts down a socket during preparation,
//! so a failed update can drop the duplicates and resume the source.

use std::net::{TcpStream, UdpSocket};
use std::os::fd::{AsFd, OwnedFd};

use super::{Dgram, HostSock, Kind, Net, SnapshotError, egress, egress_state, img};

fn unsupported(what: &str) -> SnapshotError {
    SnapshotError::Unsupported(format!("cannot hand off {what}"))
}

fn invalid(what: &str) -> SnapshotError {
    SnapshotError::Corrupt(format!("socket handoff: {what}"))
}

fn tcp(h: &HostSock) -> Result<&TcpStream, SnapshotError> {
    if h.linger_until.is_some() {
        return Err(unsupported("a lingering TCP close"));
    }
    h.conn.handoff_tcp().map_err(|_| {
        unsupported(if h.connecting {
            "a TCP connect still in progress"
        } else {
            "a TCP connection without a live native socket"
        })
    })
}

fn udp(d: &Dgram) -> Result<(&UdpSocket, Option<&UdpSocket>), SnapshotError> {
    if d.icmp.is_some() {
        return Err(unsupported("a native ICMP socket"));
    }
    d.host
        .as_ref()
        .ok_or_else(|| invalid("missing UDP socket"))?
        .handoff_udp()
        .map_err(|_| unsupported("a non-native UDP socket"))
}

pub(super) fn tcp_image(h: &HostSock) -> Result<img::NativeTcpImage, SnapshotError> {
    let stream = tcp(h)?;
    Ok(img::NativeTcpImage {
        local: stream.local_addr()?.to_string(),
        peer: stream.peer_addr()?.to_string(),
        filters: h
            .conn
            .snapshot_tcp()?
            .ok_or_else(|| unsupported("TCP filter state"))?,
    })
}

pub(super) fn udp_image(d: &Dgram) -> Result<img::NativeUdpImage, SnapshotError> {
    let (v4, v6) = udp(d)?;
    let mut local = vec![v4.local_addr()?.to_string()];
    if let Some(v6) = v6 {
        local.push(v6.local_addr()?.to_string());
    }
    let filters = d
        .host
        .as_ref()
        .and_then(|h| h.snapshot_udp())
        .ok_or_else(|| unsupported("UDP filter state"))?;
    Ok(img::NativeUdpImage { local, filters })
}

struct Descriptors(std::vec::IntoIter<OwnedFd>);

impl Descriptors {
    fn next(&mut self, tcp: bool) -> Result<OwnedFd, SnapshotError> {
        let fd = self.0.next().ok_or_else(|| invalid("missing descriptor"))?;
        #[cfg(any(nixvm_linux, target_os = "macos"))]
        {
            use oscall::net::{self, BorrowedSocket, Type};
            let expected = if tcp { Type::Stream } else { Type::Datagram };
            if net::socket_type(&BorrowedSocket::from(fd.as_fd())).ok() != Some(expected) {
                return Err(invalid("wrong socket type"));
            }
        }
        Ok(fd)
    }

    fn tcp(&mut self, image: &img::NativeTcpImage) -> Result<TcpStream, SnapshotError> {
        let stream = TcpStream::from(self.next(true)?);
        if stream.local_addr()?.to_string() != image.local
            || stream.peer_addr()?.to_string() != image.peer
        {
            return Err(invalid("TCP endpoint mismatch"));
        }
        stream.set_nonblocking(true)?;
        Ok(stream)
    }

    fn udp(&mut self, expected: &str, v6: bool) -> Result<UdpSocket, SnapshotError> {
        let sock = UdpSocket::from(self.next(false)?);
        let local = sock.local_addr()?;
        if local.is_ipv6() != v6 || local.to_string() != expected || sock.peer_addr().is_ok() {
            return Err(invalid("UDP endpoint mismatch"));
        }
        sock.set_nonblocking(true)?;
        Ok(sock)
    }
}

impl Net {
    /// Each open socket appears once, even for dup, fork and SCM_RIGHTS.
    pub(in crate::kernel) fn handoff_fds(&self) -> Result<Vec<OwnedFd>, SnapshotError> {
        let mut fds = Vec::new();
        if let Some(e) = &self.egress {
            match e.save_state().backend.as_deref() {
                #[cfg(feature = "tunnel")]
                Some("pktkit") if e.tunnel().is_some() => return Ok(fds),
                Some("host") => {}
                _ => return Err(unsupported("a custom egress backend")),
            }
        }
        for sock in &self.socks {
            match &sock.kind {
                Kind::Host(h) if !h.reset => {
                    fds.push(tcp(h)?.as_fd().try_clone_to_owned()?);
                }
                Kind::Dgram(d) if d.host.is_some() => {
                    let (v4, v6) = udp(d)?;
                    fds.push(v4.as_fd().try_clone_to_owned()?);
                    if let Some(v6) = v6 {
                        fds.push(v6.as_fd().try_clone_to_owned()?);
                    }
                }
                _ => {}
            }
        }
        Ok(fds)
    }

    /// Called after installing the saved network policy. Rebuild all the
    /// wrappers through that backend before allowing any guest I/O.
    pub(in crate::kernel) fn restore_handoff(
        &mut self,
        saved: &img::NetImage,
        fds: Vec<OwnedFd>,
    ) -> Result<(), SnapshotError> {
        let state = saved
            .egress
            .as_ref()
            .map(egress_state)
            .transpose()
            .map_err(SnapshotError::Corrupt)?;
        let current = self.egress.as_ref().map(|e| e.save_state());
        let policy = |s: &egress::EgressState| (s.backend.clone(), s.allowlist.clone());
        if state.as_ref().map(policy) != current.as_ref().map(policy) {
            return Err(SnapshotError::Incompatible(
                "egress policy changed during socket handoff".into(),
            ));
        }
        let mut fds = Descriptors(fds.into_iter());
        let egress = || {
            self.egress
                .as_ref()
                .filter(|_| state.as_ref().and_then(|s| s.backend.as_deref()) == Some("host"))
                .ok_or_else(|| invalid("missing native egress"))
        };
        for (sock, image) in self.socks.iter_mut().zip(&saved.socks) {
            let Some(image) = image else { continue };
            match &mut sock.kind {
                Kind::Host(h) => {
                    let saved = image
                        .host
                        .as_ref()
                        .ok_or_else(|| invalid("missing TCP state"))?;
                    if saved.handoff_reset || saved.tunnel.is_some() {
                        sock.opts.error = image.opts.error;
                        continue;
                    }
                    let i = saved
                        .handoff
                        .as_ref()
                        .filter(|_| self.topology.has_gateway(sock.netns))
                        .ok_or_else(|| invalid("missing native TCP state"))?;
                    let p = h.peer;
                    h.conn = egress()?.adopt_tcp(p.ip, p.v6, p.port, &i.filters, fds.tcp(i)?)?;
                    h.reset = false;
                    sock.opts.error = image.opts.error;
                }
                Kind::Dgram(d) => {
                    let saved = image
                        .dgram
                        .as_ref()
                        .ok_or_else(|| invalid("missing UDP state"))?;
                    if !saved.host || saved.tunnel.is_some() {
                        continue;
                    }
                    let i = saved
                        .handoff
                        .as_ref()
                        .filter(|_| self.topology.has_gateway(sock.netns) && d.icmp.is_none())
                        .ok_or_else(|| invalid("missing native UDP state"))?;
                    let (v4, v6) = match i.local.as_slice() {
                        [v4] => (fds.udp(v4, false)?, None),
                        [v4, v6] => (fds.udp(v4, false)?, Some(fds.udp(v6, true)?)),
                        _ => return Err(invalid("invalid UDP socket count")),
                    };
                    let mut host = egress()?.adopt_udp(v4, v6)?;
                    host.restore_udp(&i.filters)?;
                    d.host = Some(host);
                }
                _ => {}
            }
        }
        if fds.0.next().is_some() {
            return Err(invalid("extra descriptors"));
        }
        Ok(())
    }
}
