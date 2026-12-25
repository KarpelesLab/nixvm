//! The VM's bootstrap namespace. libSystem sends bootstrap_register and
//! bootstrap_look_up as XPC dictionaries, with send rights in the message's
//! port descriptors. Only the default namespace is served here. A parent
//! can also give its child an ordinary port to run its own bootstrap server.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::ipc::{Charge, Desc, Kmsg, Kobj, Port, Right, disp};
use crate::limits::Quota;

const REGISTER: i32 = 0x4000_00cc;
const LOOK_UP: i32 = 0x4000_00cf;
const NAME_IN_USE: u64 = 1101;
const UNKNOWN_SERVICE: u64 = 1102;
const NO_MEMORY: u64 = 1105;
/// The most services the namespace holds, and what each is counted as of
/// the VM's memory limit (besides its name).
const SERVICES_MAX: usize = 4096;
const SERVICE_COST: u64 = 128;

/// The bootstrap server and the send rights it holds for its clients.
/// State belongs to one Kernel, even when a host runs several VMs.
#[derive(Debug)]
pub(in crate::kernel) struct Bootstrap {
    pub(super) port: Arc<Port>,
    services: Mutex<HashMap<Vec<u8>, (Right, Charge)>>,
    /// What Darwin tasks' sockets share across the VM: sessions' login
    /// names, the name-resolution service.
    pub(super) sockets: super::socket::Shared,
    /// What is kept of the mutexes, condition variables and read/write
    /// locks in memory processes share (`psynch`).
    pub(super) psynch: Mutex<super::psynch::Queues>,
    /// The machine's own ports and counts (`host`).
    pub(super) machine: super::host::Machine,
}

impl Default for Bootstrap {
    fn default() -> Self {
        Self {
            port: Port::new(Some(Kobj::Bootstrap)),
            services: Mutex::default(),
            sockets: super::socket::Shared::default(),
            psynch: Mutex::default(),
            machine: super::host::Machine::default(),
        }
    }
}

impl Bootstrap {
    /// Serve the two name operations. The other launchd services don't
    /// exist in the VM, so clients get the usual missing-service error.
    /// A service registered is charged to `quota`.
    pub(super) fn serve(&self, req: &Kmsg, quota: &Arc<Quota>) -> Option<Kmsg> {
        if !req.data.starts_with(b"CPX@") {
            return None; // older MIG request
        }
        let missing = || answer(UNKNOWN_SERVICE, None);
        let Some((name, index)) = parse(&req.data) else {
            return Some(missing());
        };
        let mut services = self.services.lock().unwrap();
        services.retain(|_, (r, _)| !r.port.is_dead());
        Some(match req.id {
            REGISTER => {
                let Some(Desc::Port(Some(right))) = index.and_then(|i| req.descs.get(i)) else {
                    return Some(missing());
                };
                if right.kind != disp::PORT_SEND || right.port.is_dead() {
                    return Some(missing());
                }
                if services.contains_key(name) {
                    answer(NAME_IN_USE, None)
                } else if services.len() >= SERVICES_MAX {
                    answer(NO_MEMORY, None)
                } else if let Some(charge) = Charge::take(quota, SERVICE_COST + name.len() as u64) {
                    services.insert(name.to_vec(), (right.copy_send(), charge));
                    answer(0, None)
                } else {
                    answer(NO_MEMORY, None)
                }
            }
            LOOK_UP => match services.get(name) {
                Some((right, _)) => answer(0, Some((right.copy_send(), req.sender[0]))),
                None => missing(),
            },
            _ => missing(),
        })
    }
}

// The subset of the XPC wire format these requests use. A dictionary
// starts with the size in bytes (including the count), then the count,
// then NUL-terminated keys and typed values, padded to four bytes.
const HEADER: &[u8] = b"CPX@\x05\0\0\0\0\xf0\0\0";
const BOOL: u32 = 0x2000;
const INT64: u32 = 0x3000;
const UINT64: u32 = 0x4000;
const STRING: u32 = 0x9000;
const UUID: u32 = 0xa000;
const MACH_SEND: u32 = 0xd000;

fn word(data: &mut &[u8]) -> Option<u32> {
    let (bytes, rest) = data.split_first_chunk::<4>()?;
    *data = rest;
    Some(u32::from_le_bytes(*bytes))
}

/// The service name and the descriptor index of "port" (the request
/// carries the bootstrap domain's port too). Ignore unknown formats.
fn parse(data: &[u8]) -> Option<(&[u8], Option<usize>)> {
    let mut data = data.strip_prefix(HEADER)?;
    let size = word(&mut data)? as usize;
    if size != data.len() {
        return None;
    }
    let n = word(&mut data)?;
    let (mut name, mut port, mut index) = (None, None, 0);
    for _ in 0..n {
        let len = data.iter().position(|&c| c == 0)?;
        let key = &data[..len];
        data = data.get((len + 1).next_multiple_of(4)..)?;
        match word(&mut data)? {
            BOOL => data = data.get(4..)?,
            INT64 | UINT64 => data = data.get(8..)?,
            UUID => data = data.get(16..)?,
            STRING => {
                let len = word(&mut data)? as usize;
                let s = data.get(..len)?.strip_suffix(&[0])?;
                if key == b"name" && (1..128).contains(&s.len()) && !s.contains(&0) {
                    name = Some(s);
                }
                data = data.get(len.next_multiple_of(4)..)?;
            }
            MACH_SEND => {
                if key == b"port" {
                    port = Some(index);
                }
                index += 1;
            }
            _ => return None,
        }
    }
    data.is_empty().then_some((name?, port))
}

/// XPC checks the requesting PID and the receiver's exec count. The
/// latter is the pidversion used by the guest audit trailer.
fn answer(error: u64, port: Option<(Right, u32)>) -> Kmsg {
    let mut data = HEADER.to_vec();
    let (bytes, count): (u32, u32) = if port.is_some() {
        (60, 3)
    } else if error != 0 {
        (24, 1)
    } else {
        (4, 0)
    };
    data.extend_from_slice(&bytes.to_le_bytes());
    data.extend_from_slice(&count.to_le_bytes());
    if error != 0 {
        data.extend_from_slice(b"error\0\0\0");
        data.extend_from_slice(&INT64.to_le_bytes());
        data.extend_from_slice(&error.to_le_bytes());
    }
    if let Some((_, pid)) = &port {
        data.extend_from_slice(b"rec_execcnt\0");
        data.extend_from_slice(&UINT64.to_le_bytes());
        data.extend_from_slice(&1u64.to_le_bytes());
        data.extend_from_slice(b"req_pid\0");
        data.extend_from_slice(&UINT64.to_le_bytes());
        data.extend_from_slice(&u64::from(*pid).to_le_bytes());
        data.extend_from_slice(b"port\0\0\0\0");
        data.extend_from_slice(&MACH_SEND.to_le_bytes());
    }
    let mut msg = Kmsg::new(0x2000_0000, data, disp::PORT_SEND_ONCE);
    msg.sender[0] = 1; // launchd
    if let Some((right, _)) = port {
        msg.complex = true;
        msg.descs.push(Desc::Port(Some(right)));
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;

    // A name with a domain-port descriptor first and the service second.
    fn request(id: i32) -> Kmsg {
        let mut data = HEADER.to_vec();
        data.extend_from_slice(&52u32.to_le_bytes());
        data.extend_from_slice(&3u32.to_le_bytes());
        data.extend_from_slice(b"domain-port\0");
        data.extend_from_slice(&MACH_SEND.to_le_bytes());
        data.extend_from_slice(b"name\0\0\0\0");
        data.extend_from_slice(&STRING.to_le_bytes());
        data.extend_from_slice(&4u32.to_le_bytes());
        data.extend_from_slice(b"svc\0");
        data.extend_from_slice(b"port\0\0\0\0");
        data.extend_from_slice(&MACH_SEND.to_le_bytes());
        Kmsg::new(id, data, disp::PORT_SEND)
    }

    #[test]
    fn bootstrap_names_are_local_to_a_vm_and_expire_on_port_death() {
        let q = Quota::unlimited();
        let a = Bootstrap::default();
        let b = Bootstrap::default();
        let service = Port::new(None);
        let mut register = request(REGISTER);
        register.descs.push(Desc::Port(Some(a.port.send_right())));
        register.descs.push(Desc::Port(Some(service.send_right())));
        let lookup = request(LOOK_UP);
        assert_eq!(a.serve(&register, &q).unwrap().data, answer(0, None).data);
        assert_eq!(
            a.serve(&register, &q).unwrap().data,
            answer(NAME_IN_USE, None).data
        );
        let found = a.serve(&lookup, &q).unwrap();
        let Desc::Port(Some(r)) = &found.descs[0] else {
            panic!("no port")
        };
        assert!(Arc::ptr_eq(&r.port, &service));
        let missing = answer(UNKNOWN_SERVICE, None);
        assert_eq!(b.serve(&lookup, &q).unwrap().data, missing.data);
        service.destroy_receive();
        assert_eq!(a.serve(&lookup, &q).unwrap().data, missing.data);
    }

    /// A service is charged to the VM's memory limit, and past it (or
    /// past the most the namespace holds) is refused.
    #[test]
    fn services_are_charged_and_bounded() {
        let a = Bootstrap::default();
        let service = Port::new(None);
        let register = |name: &[u8]| {
            let mut m = request(REGISTER);
            let at = m.data.iter().position(|&c| c == b's').unwrap();
            m.data[at..at + 3].copy_from_slice(name);
            m.descs.push(Desc::Port(Some(a.port.send_right())));
            m.descs.push(Desc::Port(Some(service.send_right())));
            m
        };
        let q = Quota::new(SERVICE_COST + 3);
        assert_eq!(
            a.serve(&register(b"one"), &q).unwrap().data,
            answer(0, None).data
        );
        let full = answer(NO_MEMORY, None).data;
        assert_eq!(a.serve(&register(b"two"), &q).unwrap().data, full);
        let q = Quota::unlimited();
        for i in 1..SERVICES_MAX {
            let name = format!("{i:03x}");
            let ok = a.serve(&register(name.as_bytes()), &q).unwrap().data;
            assert_eq!(ok, answer(0, None).data, "{name}");
        }
        assert_eq!(a.serve(&register(b"two"), &q).unwrap().data, full);
    }

    #[test]
    fn truncated_dictionaries_are_rejected() {
        let mut m = request(REGISTER);
        assert_eq!(parse(&m.data), Some((&b"svc"[..], Some(1))));
        for len in (16..m.data.len()).rev() {
            m.data.truncate(len);
            m.data[12..16].copy_from_slice(&((len - 16) as u32).to_le_bytes());
            assert_eq!(parse(&m.data), None);
        }
    }
}
