//! `mach_msg` and `mach_msg2`: sending a message to a port, receiving one
//! from a port (see [`super::ipc`]).

use std::sync::Arc;

use super::ipc::{Charge, Desc, HEADER, Kmsg, MSGH_COMPLEX, Port, Space, desc, disp};
use super::notify;
use super::{Call, Kernel, Post, ServiceCtx};
use crate::darwin::abi::trap;
use crate::vcpu::{GuestMemory, Vcpu};

/// `mach_msg_return_t`s.
pub(super) mod mr {
    pub const SUCCESS: u64 = 0;
    pub const SEND_INVALID_DATA: u64 = 0x1000_0002;
    pub const SEND_INVALID_DEST: u64 = 0x1000_0003;
    pub const SEND_TIMED_OUT: u64 = 0x1000_0004;
    pub const SEND_INTERRUPTED: u64 = 0x1000_0007;
    pub const SEND_NO_BUFFER: u64 = 0x1000_000d;
    pub const SEND_MSG_TOO_SMALL: u64 = 0x1000_0008;
    pub const SEND_INVALID_REPLY: u64 = 0x1000_0009;
    pub const SEND_INVALID_RIGHT: u64 = 0x1000_000a;
    pub const SEND_INVALID_MEMORY: u64 = 0x1000_000c;
    pub const SEND_TOO_LARGE: u64 = 0x1000_000e;
    pub const SEND_INVALID_TYPE: u64 = 0x1000_000f;
    pub const RCV_INVALID_NAME: u64 = 0x1000_4002;
    pub const RCV_TIMED_OUT: u64 = 0x1000_4003;
    pub const RCV_TOO_LARGE: u64 = 0x1000_4004;
    pub const RCV_INTERRUPTED: u64 = 0x1000_4005;
    pub const RCV_INVALID_DATA: u64 = 0x1000_4008;
}

/// `MACH_SEND_MSG`, `MACH_RCV_MSG`, `MACH_RCV_TIMEOUT`, `MACH_RCV_LARGE`,
/// `MACH_SEND_TIMEOUT`.
const SEND_MSG: u64 = 1;
const RCV_MSG: u64 = 2;
const RCV_LARGE: u64 = 4;
const SEND_TIMEOUT: u64 = 0x10;
/// `MACH_SEND_NOTIFY`: a send that finds the queue full arms the name's
/// send-possible request.
const SEND_NOTIFY: u64 = 0x80;
const RCV_TIMEOUT: u64 = 0x100;
/// `MACH64_MSG_VECTOR`: `data` is an array of `mach_msg_vector_t`.
const MSG_VECTOR: u64 = 1 << 32;
/// What [`Kernel::darwin_msg_receive`] says when it parked the caller.
const WAITING: u64 = u64::MAX;
/// The largest message nixvm takes (XNU's `MACH_MSG_SIZE_MAX`-ish bound for
/// inline data).
const MAX_SEND: u64 = 64 << 20;
/// The largest out-of-line region a message may carry.
const MAX_OOL: u64 = 256 << 20;

/// A `mach_msg`/`mach_msg2` call, both read the same way.
struct MsgCall {
    options: u64,
    /// Where the message to send is, and its size.
    send_addr: u64,
    send_size: u64,
    /// The header, as `mach_msg2` passes it in registers (`mach_msg` reads
    /// it from the message).
    header: Option<[u32; 6]>,
    rcv_addr: u64,
    rcv_size: u64,
    rcv_name: u32,
    timeout: u64,
}

impl Kernel {
    /// `mach_msg_trap`, `mach_msg_overwrite_trap`, `mach_msg2_trap`.
    pub(super) fn darwin_mach_msg(
        &self,
        cx: &mut ServiceCtx,
        nr: u64,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let call = if nr == trap::MACH_MSG2 {
            match Self::msg2_call(a, mem) {
                Ok(c) => c,
                Err(e) => return Call::done(e as i64, Post::Mach),
            }
        } else {
            // (msg, option, send_size, rcv_size, rcv_name, timeout,
            // priority, rcv_msg)
            let rcv_addr = if nr == trap::MACH_MSG_OVERWRITE && a[7] != 0 {
                a[7]
            } else {
                a[0]
            };
            MsgCall {
                options: a[1] & 0xffff_ffff,
                send_addr: a[0],
                send_size: a[2] & 0xffff_ffff,
                header: None,
                rcv_addr,
                rcv_size: a[3] & 0xffff_ffff,
                rcv_name: a[4] as u32,
                timeout: a[5] & 0xffff_ffff,
            }
        };
        let Some(space) = cx.cur.darwin.as_ref().map(|d| Arc::clone(&d.space)) else {
            return Call::done(mr::SEND_INVALID_DEST as i64, Post::Mach);
        };
        // A receive that waited runs again: its send went the first time.
        let source = space.lock().unwrap().source(call.rcv_name);
        let waited = call.options & RCV_MSG != 0
            && source
                .as_ref()
                .is_some_and(|s| cx.cur.futex_wait == Some(s.chan()));
        if call.options & SEND_MSG != 0 && !waited {
            if let Some(d) = cx.cur.darwin.as_mut() {
                d.sending = false;
            }
            let r = self.darwin_msg_send(cx, &call, &space, vcpu, mem);
            if r == WAITING {
                return Call::done(0, Post::Mach);
            }
            if r != mr::SUCCESS {
                return Call::done(r as i64, Post::Mach);
            }
            // A port a kqueue or workloop watches may have a message now.
            self.darwin_workq_kick(cx, vcpu, mem);
        }
        if call.options & RCV_MSG != 0 {
            let r = self.darwin_msg_receive(cx, &call, &space, vcpu, mem);
            if r == WAITING {
                return Call::done(0, Post::Mach);
            }
            Self::darwin_unpark(cx);
            return Call::done(r as i64, Post::Mach);
        }
        Call::done(mr::SUCCESS as i64, Post::Mach)
    }

    /// Read a `mach_msg2_trap(data, options, msgh_bits_and_send_size,
    /// msgh_remote_and_local_port, msgh_voucher_and_id,
    /// desc_count_and_rcv_name, rcv_size_and_priority, timeout)`.
    fn msg2_call(a: [u64; 8], mem: &GuestMemory) -> Result<MsgCall, u64> {
        let lo = |v: u64| v & 0xffff_ffff;
        let hi = |v: u64| v >> 32;
        let header = [
            lo(a[2]) as u32,
            0,
            lo(a[3]) as u32,
            hi(a[3]) as u32,
            lo(a[4]) as u32,
            hi(a[4]) as u32,
        ];
        let mut c = MsgCall {
            options: a[1],
            send_addr: a[0],
            send_size: hi(a[2]),
            header: Some(header),
            rcv_addr: a[0],
            rcv_size: lo(a[6]),
            rcv_name: hi(a[5]) as u32,
            timeout: lo(a[7]),
        };
        if a[1] & MSG_VECTOR != 0 {
            // The first mach_msg_vector_t: { data, rcv_addr, send_size,
            // rcv_size }; a second (the auxiliary data) is ignored.
            let v = mem.read_vec(a[0], 24).map_err(|_| mr::SEND_INVALID_DATA)?;
            let word = |at: usize| u64::from_le_bytes(v[at..at + 8].try_into().unwrap());
            let half = |at: usize| u64::from(u32::from_le_bytes(v[at..at + 4].try_into().unwrap()));
            c.send_addr = word(0);
            c.rcv_addr = if word(8) != 0 { word(8) } else { word(0) };
            c.send_size = half(16);
            c.rcv_size = half(20);
        }
        Ok(c)
    }

    /// Send the message `call` names: to a kernel port, served now (its
    /// reply queued on the reply port); to another, queued.
    fn darwin_msg_send(
        &self,
        cx: &mut ServiceCtx,
        call: &MsgCall,
        space: &Arc<std::sync::Mutex<Space>>,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> u64 {
        if call.send_size < HEADER as u64 || !call.send_size.is_multiple_of(4) {
            return mr::SEND_MSG_TOO_SMALL;
        }
        if call.send_size > MAX_SEND {
            return mr::SEND_TOO_LARGE;
        }
        // What the message holds of the kernel-memory limit while it is in
        // transit, or a reply to it will, taken before its bytes are: none
        // to be had sends nothing.
        let Some(mut charge) = Charge::take(&self.memory_quota, 256 + call.send_size) else {
            return mr::SEND_NO_BUFFER;
        };
        let Ok(raw) = mem.read_vec(call.send_addr, call.send_size as usize) else {
            return mr::SEND_INVALID_DATA;
        };
        let h = call.header.unwrap_or_else(|| {
            std::array::from_fn(|i| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()))
        });
        let (bits, remote, local, id) = (h[0], h[2], h[3], h[5] as i32);
        let complex = bits & MSGH_COMPLEX != 0;
        let body = &raw[HEADER..];
        if crate::darwin::trace_enabled() {
            let kobj = space
                .lock()
                .unwrap()
                .send_port(remote)
                .map_or_else(|| "?".into(), |p| format!("{:?}", p.kobj));
            self.trace_line(format!(
                "[darwin] pid={} send id {id:#x} to {remote:#x} ({kobj}) bits {bits:#x} reply {local:#x} size {}",
                cx.cur.pid, call.send_size
            ));
        }
        // A request that needs another thread's registers or another
        // task's memory, which a CPU has just now, waits for them: nothing
        // is taken out of the caller yet, and the call is made again.
        let kernel = space.lock().unwrap().send_port(remote);
        if kernel.is_some_and(|p| self.darwin_mig_must_wait(cx, &p, id)) {
            cx.retry_busy();
            return WAITING;
        }
        // A message to a task's port through a send right waits for room
        // in its queue (`MACH_PORT_QLIMIT_*`) — for as long as it takes, or
        // with MACH_SEND_TIMEOUT until the timeout (milliseconds, from the
        // first run) — with nothing taken out of the caller yet. One
        // through a send-once right goes in regardless, as on XNU.
        let queue = space
            .lock()
            .unwrap()
            .port_named(remote)
            .filter(|p| p.kobj.is_none());
        let once = matches!(bits & 0x1f, disp::MOVE_SEND_ONCE | disp::MAKE_SEND_ONCE);
        if let Some(p) = queue.as_ref() {
            let rerun = cx.cur.futex_wait == Some(p.room);
            if !once && !p.is_dead() && p.full() {
                if call.options & SEND_NOTIFY != 0 {
                    space.lock().unwrap().arm_send_possible(remote);
                }
                let timeout = (call.options & SEND_TIMEOUT != 0).then(|| call.timeout * 1_000_000);
                let now = crate::kernel::poll::now_ns();
                let until = cx.cur.darwin.as_mut().and_then(|d| {
                    if !rerun {
                        d.wait_until = timeout.map(|ns| now + u128::from(ns));
                    }
                    d.wait_until
                });
                if until.is_some_and(|u| now >= u) {
                    Self::darwin_unpark(cx);
                    return mr::SEND_TIMED_OUT;
                }
                cx.cur.wake_deadline = until;
                Self::darwin_park(cx, p.room);
                if let Some(d) = cx.cur.darwin.as_mut() {
                    d.sending = true;
                }
                return WAITING;
            }
            if rerun {
                Self::darwin_unpark(cx);
            }
        }
        let mut sp = space.lock().unwrap();
        // The destination first: a bad one sends nothing.
        if !send_disposition(bits & 0x1f) {
            return mr::SEND_INVALID_DEST;
        }
        if local != 0 && !send_disposition((bits >> 8) & 0x1f) {
            return mr::SEND_INVALID_REPLY;
        }
        let Ok(Some(dest)) = sp.take(remote, bits & 0x1f) else {
            return mr::SEND_INVALID_DEST;
        };
        let Ok(reply) = sp.take(local, (bits >> 8) & 0x1f) else {
            return mr::SEND_INVALID_REPLY;
        };
        let (descs, data) = if complex {
            match Self::copyin_descs(&mut sp, body, mem, &mut charge) {
                Ok(d) => d,
                Err(e) => return e,
            }
        } else {
            (Vec::new(), body.to_vec())
        };
        drop(sp);
        let c = &cx.cur.creds;
        let kmsg = Kmsg {
            complex,
            dest_kind: dest.kind,
            dest: None,
            id,
            reply,
            descs,
            data,
            sender: [
                crate::darwin::abi::pid_from_linux(cx.cur.tgid.into()) as u32,
                c.euid,
                c.egid,
                c.ruid,
                c.rgid,
            ],
            charge,
        };
        if dest.port.kobj.is_some() {
            // A request to the kernel: its reply (if it has one) goes back
            // on the reply right — charged like any message; one the
            // kernel-memory limit has no room for is not sent (its right
            // goes, which tells the caller as much).
            let port = Arc::clone(&dest.port);
            drop(dest);
            if let Some((reply_to, mut answer)) = self.darwin_mig(cx, &port, kmsg, vcpu, mem)
                && answer.charge_to(&self.memory_quota)
            {
                notify::enqueue(reply_to, answer);
            }
            self.darwin_flush_wakes();
            return mr::SUCCESS;
        }
        if dest.port.is_dead() {
            return mr::SEND_INVALID_DEST;
        }
        // (A port dying just now drops it, as one dying after the send.)
        notify::enqueue(dest, kmsg);
        self.darwin_flush_wakes();
        mr::SUCCESS
    }

    /// The descriptors at the start of a complex message's `body`, taken
    /// out of the sender: them, and the inline data after them.
    fn copyin_descs(
        sp: &mut Space,
        body: &[u8],
        mem: &GuestMemory,
        charge: &mut Charge,
    ) -> Result<(Vec<Desc>, Vec<u8>), u64> {
        let count = u32::from_le_bytes(
            body.get(..4)
                .ok_or(mr::SEND_MSG_TOO_SMALL)?
                .try_into()
                .unwrap(),
        );
        let mut at = 4usize;
        let mut descs = Vec::new();
        for _ in 0..count {
            // The type is the last byte of the first 12 for a port
            // descriptor, of the first 16 for the others; read it from the
            // port layout's place first (both have it at byte 11).
            let t = *body.get(at + 11).ok_or(mr::SEND_MSG_TOO_SMALL)?;
            let word = |o: usize| -> Result<u64, u64> {
                Ok(u64::from_le_bytes(
                    body.get(at + o..at + o + 8)
                        .ok_or(mr::SEND_MSG_TOO_SMALL)?
                        .try_into()
                        .unwrap(),
                ))
            };
            let half = |o: usize| -> Result<u32, u64> {
                Ok(u32::from_le_bytes(
                    body.get(at + o..at + o + 4)
                        .ok_or(mr::SEND_MSG_TOO_SMALL)?
                        .try_into()
                        .unwrap(),
                ))
            };
            match t {
                desc::PORT => {
                    let name = half(0)?;
                    let disposition = u32::from(body[at + 10]);
                    let r = sp
                        .take(name, disposition)
                        .map_err(|_| mr::SEND_INVALID_RIGHT)?;
                    descs.push(Desc::Port(r));
                    at += 12;
                }
                desc::GUARDED_PORT => {
                    let disposition = u32::from(body[at + 10]);
                    let name = half(12)?;
                    let r = sp
                        .take(name, disposition)
                        .map_err(|_| mr::SEND_INVALID_RIGHT)?;
                    descs.push(Desc::Port(r));
                    at += 16;
                }
                desc::OOL | desc::OOL_VOLATILE => {
                    let addr = word(0)?;
                    let size = u64::from(half(12)?);
                    if size > MAX_OOL {
                        return Err(mr::SEND_TOO_LARGE);
                    }
                    if !charge.grow(size) {
                        return Err(mr::SEND_NO_BUFFER);
                    }
                    let data = mem
                        .read_vec(addr, size as usize)
                        .map_err(|_| mr::SEND_INVALID_MEMORY)?;
                    descs.push(Desc::Ool(data));
                    at += 16;
                }
                desc::OOL_PORTS => {
                    let addr = word(0)?;
                    let disposition = u32::from(body[at + 10]);
                    let n = half(12)? as usize;
                    if n > 1 << 16 {
                        return Err(mr::SEND_TOO_LARGE);
                    }
                    if !charge.grow(16 * n as u64) {
                        return Err(mr::SEND_NO_BUFFER);
                    }
                    let names = mem
                        .read_vec(addr, n * 4)
                        .map_err(|_| mr::SEND_INVALID_MEMORY)?;
                    let mut rights = Vec::with_capacity(n);
                    for c in names.chunks(4) {
                        let name = u32::from_le_bytes(c.try_into().unwrap());
                        rights.push(
                            sp.take(name, disposition)
                                .map_err(|_| mr::SEND_INVALID_RIGHT)?,
                        );
                    }
                    // The receiver sees the kind of right, never the
                    // sender's COPY or MAKE operation.
                    let kind = match disposition {
                        disp::COPY_SEND | disp::MAKE_SEND => disp::PORT_SEND,
                        disp::MAKE_SEND_ONCE => disp::PORT_SEND_ONCE,
                        kind => kind,
                    };
                    descs.push(Desc::OolPorts(rights, kind));
                    at += 16;
                }
                _ => return Err(mr::SEND_INVALID_TYPE),
            }
        }
        Ok((descs, body.get(at..).unwrap_or_default().to_vec()))
    }

    /// Receive a message on the port `call.rcv_name` names into its buffer.
    fn darwin_msg_receive(
        &self,
        cx: &mut ServiceCtx,
        call: &MsgCall,
        space: &Arc<std::sync::Mutex<Space>>,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> u64 {
        let Some(source) = space.lock().unwrap().source(call.rcv_name) else {
            return mr::RCV_INVALID_NAME;
        };
        // The port (a set's member) with a message, and its name.
        let ready = source.ready(call.rcv_name);
        let taken = ready
            .as_ref()
            .and_then(|(_, p)| p.queue.lock().unwrap().pop_front());
        let Some(kmsg) = taken else {
            // Wait for one: until the timeout (milliseconds, from the first
            // run) with MACH_RCV_TIMEOUT, else for as long as it takes.
            let timeout = (call.options & RCV_TIMEOUT != 0).then(|| call.timeout * 1_000_000);
            if timeout == Some(0) {
                return mr::RCV_TIMED_OUT;
            }
            let now = crate::kernel::poll::now_ns();
            let rerun = cx.cur.futex_wait == Some(source.chan());
            let until = cx.cur.darwin.as_mut().and_then(|d| {
                if !rerun {
                    d.wait_until = timeout.map(|ns| now + u128::from(ns));
                }
                d.wait_until
            });
            if until.is_some_and(|u| now >= u) {
                return mr::RCV_TIMED_OUT;
            }
            // Up at the timeout, or when a timer port in it is due.
            let timer = source.next_timer().map(|at| {
                let mono = crate::clock::now_monotonic().as_nanos() as u64;
                now + u128::from(at.saturating_sub(mono))
            });
            cx.cur.wake_deadline = match (until, timer) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            Self::darwin_park(cx, source.chan());
            return WAITING;
        };
        let (local_name, port) = ready.expect("a message came from it");
        let trailer = trailer_size(call.options);
        let mut sp = space.lock().unwrap();
        let mut body = Vec::new();
        if kmsg.complex {
            body.extend_from_slice(&(kmsg.descs.len() as u32).to_le_bytes());
        }
        let descs: usize = kmsg
            .descs
            .iter()
            .map(|d| if matches!(d, Desc::Port(_)) { 12 } else { 16 })
            .sum();
        let need = HEADER + body.len() + descs + kmsg.data.len() + trailer;
        if need as u64 > call.rcv_size {
            // Too big for the buffer: with MACH_RCV_LARGE it stays queued,
            // and the size needed is in the header's msgh_size.
            // (Without it the message is gone, and its place is free.)
            if call.options & RCV_LARGE != 0 {
                let _ = mem.write(call.rcv_addr + 4, &((need - trailer) as u32).to_le_bytes());
                port.queue.lock().unwrap().push_front(kmsg);
            } else {
                drop(sp);
                drop(kmsg);
                port.made_room();
            }
            return mr::RCV_TOO_LARGE;
        }
        // It is out of the queue: whoever waited for room to send looks
        // again.
        port.made_room();
        let mut kmsg = kmsg;
        // The right it came through is used (a send-once right) or released
        // (a send right) now that it's received.
        drop(kmsg.dest.take());
        let reply_bits = kmsg.reply.as_ref().map_or(0, |r| r.kind);
        let reply_name = kmsg.reply.take().map_or(0, |r| sp.insert(r));
        let mut fault = false;
        for d in std::mem::take(&mut kmsg.descs) {
            match d {
                Desc::Port(r) => {
                    // A null port keeps a send right's type, as XNU's
                    // replies do (MIG clients check it).
                    let kind = r.as_ref().map_or(disp::PORT_SEND, |r| r.kind);
                    let name = r.map_or(0, |r| sp.insert(r));
                    body.extend_from_slice(&name.to_le_bytes());
                    body.extend_from_slice(&[0; 6]);
                    body.push(kind as u8);
                    body.push(desc::PORT);
                }
                Desc::Ool(data) => {
                    let addr = if data.is_empty() {
                        0
                    } else {
                        drop(sp);
                        let at = self.darwin_ool_out(cx, &data, vcpu, mem);
                        sp = space.lock().unwrap();
                        at.unwrap_or_else(|| {
                            fault = true;
                            0
                        })
                    };
                    body.extend_from_slice(&addr.to_le_bytes());
                    body.extend_from_slice(&[0, 0, 0, desc::OOL]);
                    body.extend_from_slice(&(data.len() as u32).to_le_bytes());
                }
                Desc::OolPorts(rights, kind) => {
                    let n = rights.len();
                    let names: Vec<u8> = rights
                        .into_iter()
                        .flat_map(|r| r.map_or(0, |r| sp.insert(r)).to_le_bytes())
                        .collect();
                    drop(sp);
                    let addr = if n == 0 {
                        Some(0)
                    } else {
                        self.darwin_ool_out(cx, &names, vcpu, mem)
                    };
                    sp = space.lock().unwrap();
                    let addr = addr.unwrap_or_else(|| {
                        fault = true;
                        0
                    });
                    body.extend_from_slice(&addr.to_le_bytes());
                    body.extend_from_slice(&[0, 0, kind as u8, desc::OOL_PORTS]);
                    body.extend_from_slice(&(n as u32).to_le_bytes());
                }
            }
        }
        drop(sp);
        body.extend_from_slice(&kmsg.data);
        let size = (HEADER + body.len()) as u32;
        let mut out = Vec::with_capacity(size as usize + trailer);
        let bits = reply_bits | kmsg.dest_kind << 8 | if kmsg.complex { MSGH_COMPLEX } else { 0 };
        for w in [bits, size, reply_name, local_name, 0, kmsg.id as u32] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&body);
        out.extend_from_slice(&make_trailer(trailer, kmsg.sender));
        if fault || mem.write(call.rcv_addr, &out).is_err() {
            return mr::RCV_INVALID_DATA;
        }
        mr::SUCCESS
    }

    /// Copy out-of-line data into the receiver: a fresh mapping holding it.
    fn darwin_ool_out(
        &self,
        cx: &mut ServiceCtx,
        data: &[u8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<u64> {
        let at = self.darwin_reserve(cx, data.len() as u64, vcpu, mem).ok()?;
        let len =
            (data.len() as u64).div_ceil(crate::vcpu::mem::PAGE_SIZE) * crate::vcpu::mem::PAGE_SIZE;
        let r = self.dispatch(
            cx,
            crate::abi::arch::Sysno::Mmap,
            super::linux_nr(crate::abi::arch::Sysno::Mmap),
            &[at, len, 3, 0x32, u64::MAX, 0],
            vcpu,
            mem,
        );
        if super::is_err(r) {
            return None;
        }
        mem.write(at, data).ok()?;
        Some(at)
    }
}

impl Kernel {
    /// Wake the threads receiving from `port`, or from a set it's in, or
    /// watching it.
    pub(super) fn darwin_wake_port(&self, port: &Port) {
        notify::wake_port(port);
        self.darwin_flush_wakes();
    }
}

/// Header ports must convey send or send-once rights. A receive right
/// can only travel in the body.
fn send_disposition(d: u32) -> bool {
    matches!(
        d,
        disp::MOVE_SEND
            | disp::COPY_SEND
            | disp::MAKE_SEND
            | disp::MAKE_SEND_ONCE
            | disp::MOVE_SEND_ONCE
    )
}

/// The trailer a receive asks for (`MACH_RCV_TRAILER_ELEMENTS` in its
/// options): its size.
fn trailer_size(options: u64) -> usize {
    match (options >> 24) & 0xf {
        0 => 8,
        1 => 12,
        2 => 20,
        3 => 52,
        4..=6 => 60,
        _ => 68,
    }
}

/// A trailer of `size` bytes: format 0, sequence number 0, the sender's
/// security token (its effective IDs) and audit token, no context.
fn make_trailer(size: usize, sender: [u32; 5]) -> Vec<u8> {
    let [pid, euid, egid, ruid, rgid] = sender;
    let mut t = Vec::with_capacity(68);
    for w in [0u32, size as u32, 0, euid, egid] {
        t.extend_from_slice(&w.to_le_bytes());
    }
    // audit_token_t: auid, euid, egid, ruid, rgid, pid, asid, pidversion
    // (never 0: libxpc checks its own is set).
    for w in [euid, euid, egid, ruid, rgid, pid, 0, 1] {
        t.extend_from_slice(&w.to_le_bytes());
    }
    t.resize(68, 0);
    t.truncate(size);
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trailers_are_as_long_as_asked() {
        assert_eq!(make_trailer(trailer_size(0), [2, 0, 0, 0, 0]).len(), 8);
        let audit = make_trailer(trailer_size(3 << 24), [2, 501, 20, 501, 20]);
        assert_eq!(audit.len(), 52);
        // The audit token's PID (its sixth word).
        assert_eq!(
            u32::from_le_bytes(audit[20 + 20..20 + 24].try_into().unwrap()),
            2
        );
        assert_eq!(make_trailer(trailer_size(7 << 24), [0; 5]).len(), 68);
    }
}
