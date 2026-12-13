//! Transfer a live packet link between machines. The scheduler stops the
//! guest and transport. pktkit timers run independently, so quiesce both
//! families together while copying their streams and the output queue.

use super::{Client, Inner, Lease, MAX_OUTBOUND, Tunnel};
use crate::snapshot::SnapshotError;
use crate::snapshot::image::TunnelImage;
use crate::snapshot::rec::Bytes;
use std::io;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::{Arc, MutexGuard};

/// Dropping the guard resumes packet delivery, also on a failed write.
pub(crate) struct Checkpoint<'a> {
    tunnel: &'a Tunnel,
    _io: MutexGuard<'a, ()>,
}

impl Checkpoint<'_> {
    pub(crate) fn retire(self) {
        self.tunnel.retire_locked();
    }
}

impl Inner {
    pub(super) fn detach(&mut self) {
        for c in self.v4.take().into_iter().chain(self.v6.take()) {
            // Wait for an already dispatched timer callback to return
            // before detaching the output handler and clearing the queue.
            while let Err(e) = c.with_tcp_timers_paused(|| c.close_silently()) {
                if e.kind() != io::ErrorKind::WouldBlock {
                    break;
                }
                std::thread::yield_now();
            }
        }
        self.lease = None;
        self.used = false;
        self.ports = Arc::default();
    }
}

impl Tunnel {
    /// Relinquish the link without sending FINs or resets. Call this before
    /// dropping a machine being moved with a manual Kernel::snapshot.
    /// SnapshotHandle requests that save and stop do this automatically.
    pub fn retire(&self) {
        self.checkpoint().retire();
    }

    fn retire_locked(&self) {
        self.inner.lock().unwrap().detach();
        self.outbound.lock().unwrap().clear();
    }

    pub(crate) fn checkpoint(&self) -> Checkpoint<'_> {
        Checkpoint {
            tunnel: self,
            _io: self.io.lock().unwrap(),
        }
    }

    pub(crate) fn paused<T>(&self, f: impl FnOnce() -> T) -> Result<T, SnapshotError> {
        fn pause<T>(client: Option<&Client>, f: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
            match client {
                Some(c) => c.with_tcp_timers_paused(f),
                None => f(),
            }
        }
        let (v4, v6) = {
            let i = self.inner.lock().unwrap();
            (i.v4.clone(), i.v6.clone())
        };
        let mut f = Some(f);
        for _ in 0..1024 {
            let result = pause(v4.as_deref(), || {
                pause(v6.as_deref(), || Ok(f.take().unwrap()()))
            });
            match result {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => std::thread::yield_now(),
                result => return result.map_err(SnapshotError::Io),
            }
        }
        Err(SnapshotError::Busy("pktkit TCP timers are busy".into()))
    }

    pub(crate) fn image(&self) -> TunnelImage {
        let inner = self.inner.lock().unwrap();
        TunnelImage {
            mtu: inner.lease.map(|l| l.mtu),
            ipv4: inner
                .lease
                .and_then(|l| l.v4)
                .map(|(a, n)| (Bytes(a.octets().to_vec()), n)),
            ipv6: inner
                .lease
                .and_then(|l| l.v6)
                .map(|(a, n)| (Bytes(a.octets().to_vec()), n)),
            ip_id: inner.ip_id,
            outbound: self
                .outbound
                .lock()
                .unwrap()
                .iter()
                .cloned()
                .map(Bytes)
                .collect(),
        }
    }

    pub(crate) fn restore(
        &self,
        image: &TunnelImage,
        resume: bool,
        restore_sockets: impl FnOnce() -> Result<(), SnapshotError>,
    ) -> Result<(), SnapshotError> {
        let _io = self.io.lock().unwrap();
        let lease = decode_lease(image)?;
        {
            let i = self.inner.lock().unwrap();
            if i.used || (i.lease.is_some() && i.lease != lease) {
                return Err(SnapshotError::Incompatible(
                    "restoring pktkit needs an unused tunnel with the saved lease".into(),
                ));
            }
        }
        if let Some(lease) = lease {
            self.install(lease);
        }
        if !resume {
            // A policy change invalidates packets and existing connections.
            return Ok(());
        }
        self.inner.lock().unwrap().ip_id = image.ip_id;
        *self.outbound.lock().unwrap() = image.outbound.iter().map(|b| b.0.clone()).collect();
        let result = self.paused(restore_sockets).and_then(|r| r);
        if result.is_err() {
            self.retire_locked();
        }
        result
    }
}

fn decode_lease(image: &TunnelImage) -> Result<Option<Lease>, SnapshotError> {
    let corrupt = || SnapshotError::Corrupt("invalid pktkit link".into());
    let Some(mtu) = image.mtu else {
        if image.ipv4.is_some() || image.ipv6.is_some() || !image.outbound.is_empty() {
            return Err(corrupt());
        }
        return Ok(None);
    };
    if mtu < 576
        || image.outbound.len() > MAX_OUTBOUND
        || image.outbound.iter().any(|b| b.0.len() > 65535 + 40)
    {
        return Err(corrupt());
    }
    let v4 = match &image.ipv4 {
        None => None,
        Some((b, n)) if *n <= 32 => Some((
            Ipv4Addr::from(<[u8; 4]>::try_from(&b.0[..]).map_err(|_| corrupt())?),
            *n,
        )),
        Some(_) => return Err(corrupt()),
    };
    let v6 = match &image.ipv6 {
        None => None,
        Some((b, n)) if *n <= 128 => Some((
            Ipv6Addr::from(<[u8; 16]>::try_from(&b.0[..]).map_err(|_| corrupt())?),
            *n,
        )),
        Some(_) => return Err(corrupt()),
    };
    Ok(Some(Lease { v4, v6, mtu }))
}
