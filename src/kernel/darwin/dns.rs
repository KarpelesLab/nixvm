//! Name resolution for Darwin tasks.
//!
//! Darwin's `getaddrinfo` does not speak DNS: `libsystem_info` asks the
//! system's resolver daemon, `mDNSResponder`, over a stream socket at
//! [`PATH`], in the DNS Service Discovery client protocol (`dns_sd.h`'s
//! `DNSServiceQueryRecord` and `DNSServiceGetAddrInfo`). With nobody at that
//! path the lookup fails at once: there is no fallback to `/etc/resolv.conf`
//! (only `/etc/hosts` is read without the daemon).
//!
//! A VM runs no such daemon, so nixvm stands in for it, the way it stands
//! in for the kernel: a task whose `connect` to [`PATH`] finds no listener
//! in the guest is connected to this module instead. What it answers is
//! what a DNS server said: every question goes out as a DNS query from a
//! UDP socket of the VM's own socket layer, in the asking task's network
//! namespace, to the resolvers the guest's `/etc/resolv.conf` names and
//! then to the ones nixvm gives a guest without one. Those datagrams are
//! routed, intercepted and refused by the VM's network policy exactly as a
//! guest resolver's would be; with no network every resolver is refused and
//! the answer is the daemon's "no such record". No answer is made up.
//!
//! The protocol's facts (message header, operation numbers, field order,
//! the descriptor a shared connection's request carries for its error
//! code) are the published ones of the `mDNSResponder` project's
//! `dnssd_ipc.h` and client stub. Of its operations this serves the
//! connection, record-query, address-query and cancel requests; anything
//! else is recorded as unsupported and refused.
//!
//! The service has no thread: it takes its turn at the start of a Darwin
//! task's system calls ([`Kernel::darwin_dns_poll`]) while it has
//! connections, which is whenever a client could notice.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::net::IpAddr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::kernel::{Kernel, ServedFd, ServedRecv, ServiceCtx, poll};

/// Where the resolver daemon listens.
pub(super) const PATH: &[u8] = b"/var/run/mDNSResponder";

/// The size of a request's or reply's header: seven 32-bit words, in
/// network order but for the client's context.
const HEADER: usize = 28;
/// The protocol version both sides name.
const VERSION: u32 = 1;
/// The most a request's data may be.
const MAX_DATA: usize = 0x1_0000;

/// Operation numbers.
mod op {
    pub const CONNECTION: u32 = 1;
    pub const QUERY: u32 = 8;
    pub const ADDRINFO: u32 = 15;
    pub const CANCEL: u32 = 63;
    pub const QUERY_REPLY: u32 = 68;
    pub const ADDRINFO_REPLY: u32 = 72;
}

/// `DNSServiceFlags`.
mod flag {
    pub const MORE_COMING: u32 = 0x1;
    pub const ADD: u32 = 0x2;
    pub const RETURN_INTERMEDIATES: u32 = 0x1000;
    pub const SHARE_CONNECTION: u32 = 0x4000;
    pub const SUPPRESS_UNUSABLE: u32 = 0x8000;
    pub const TIMEOUT: u32 = 0x1_0000;
    /// What a query may ask that changes nothing here.
    pub const KNOWN: u32 = RETURN_INTERMEDIATES | SHARE_CONNECTION | SUPPRESS_UNUSABLE | TIMEOUT;
}

/// `DNSServiceErrorType`.
mod dnserr {
    pub const NONE: i32 = 0;
    pub const NO_MEMORY: i32 = -65539;
    pub const BAD_PARAM: i32 = -65540;
    pub const UNSUPPORTED: i32 = -65544;
    pub const NO_SUCH_RECORD: i32 = -65554;
    pub const TIMEOUT: i32 = -65568;
}

/// DNS record types.
mod rr {
    pub const A: u16 = 1;
    pub const NS: u16 = 2;
    pub const CNAME: u16 = 5;
    pub const SOA: u16 = 6;
    pub const PTR: u16 = 12;
    pub const MX: u16 = 15;
    pub const AAAA: u16 = 28;
    pub const SRV: u16 = 33;
    pub const DNAME: u16 = 39;
    pub const OPT: u16 = 41;
}

/// The interface index that asks for records of this machine only.
const LOCAL_ONLY: u32 = u32::MAX;
/// A resolver's port.
const DNS_PORT: u16 = 53;
/// How long a resolver has to answer before the next one is asked.
const RETRY_NS: u128 = 2_000_000_000;
/// When a question no resolver has answered is given up: a query that
/// asked for a timeout gets it then, and so does any other (nothing will
/// answer it any more, and it holds a socket while it waits).
const TIMEOUT_NS: u128 = 30_000_000_000;
/// The most lookups one connection may have waiting (or answered and not
/// yet read), and the VM's connections together: each holds a socket.
const MAX_LOOKUPS: usize = 64;
const MAX_LOOKUPS_VM: usize = 256;

/// One request off a connection.
#[derive(Debug, PartialEq, Eq)]
struct Request {
    op: u32,
    context: [u8; 8],
    data: Vec<u8>,
}

/// Take the request at the front of `buf`, if all of it has arrived.
/// `Err` for what is not this protocol.
fn take_request(buf: &mut Vec<u8>) -> Result<Option<Request>, ()> {
    if buf.len() < HEADER {
        return Ok(None);
    }
    let word = |at: usize| u32::from_be_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]]);
    let len = word(4) as usize;
    if word(0) != VERSION || len > MAX_DATA {
        return Err(());
    }
    if buf.len() < HEADER + len {
        return Ok(None);
    }
    let req = Request {
        op: word(12),
        context: buf[16..24].try_into().unwrap_or_default(),
        data: buf[HEADER..HEADER + len].to_vec(),
    };
    buf.drain(..HEADER + len);
    Ok(Some(req))
}

/// A reader over a request's data.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn u32(&mut self) -> Option<u32> {
        let (v, rest) = self.0.split_first_chunk::<4>()?;
        self.0 = rest;
        Some(u32::from_be_bytes(*v))
    }

    fn u16(&mut self) -> Option<u16> {
        let (v, rest) = self.0.split_first_chunk::<2>()?;
        self.0 = rest;
        Some(u16::from_be_bytes(*v))
    }

    /// A NUL-terminated string.
    fn string(&mut self) -> Option<&'a [u8]> {
        let n = self.0.iter().position(|&b| b == 0)?;
        let (s, rest) = self.0.split_at(n);
        self.0 = &rest[1..];
        Some(s)
    }
}

/// One reply: a header naming `op` and the request's `context`, then the
/// flags, interface (none), error, the record's name, type, class and
/// data, and its time to live.
#[allow(clippy::too_many_arguments)]
fn reply(
    op: u32,
    context: [u8; 8],
    flags: u32,
    error: i32,
    name: &str,
    rrtype: u16,
    rdata: &[u8],
    ttl: u32,
) -> Vec<u8> {
    let mut data = Vec::with_capacity(32 + name.len() + rdata.len());
    data.extend_from_slice(&flags.to_be_bytes());
    data.extend_from_slice(&0u32.to_be_bytes());
    data.extend_from_slice(&error.to_be_bytes());
    data.extend_from_slice(name.as_bytes());
    data.push(0);
    data.extend_from_slice(&rrtype.to_be_bytes());
    data.extend_from_slice(&1u16.to_be_bytes());
    data.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
    data.extend_from_slice(rdata);
    data.extend_from_slice(&ttl.to_be_bytes());
    let mut out = Vec::with_capacity(HEADER + data.len());
    out.extend_from_slice(&VERSION.to_be_bytes());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&op.to_be_bytes());
    out.extend_from_slice(&context);
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&data);
    out
}

/// The labels of a domain name written as text (`a.b.c`, with or without
/// the root's dot; `\.` and `\DDD` escape a byte). `None` for what is no
/// name: an empty or too long label, a name too long.
fn labels_of(text: &[u8]) -> Option<Vec<Vec<u8>>> {
    let mut labels = Vec::new();
    let mut cur = Vec::new();
    let mut i = 0;
    while i < text.len() {
        match text[i] {
            b'.' => {
                if cur.is_empty() {
                    return None;
                }
                labels.push(std::mem::take(&mut cur));
            }
            b'\\' => {
                let d = text
                    .get(i + 1..i + 4)
                    .filter(|d| d.iter().all(u8::is_ascii_digit));
                if let Some(d) = d {
                    let v = d.iter().fold(0u32, |v, c| v * 10 + u32::from(c - b'0'));
                    cur.push(u8::try_from(v).ok()?);
                    i += 3;
                } else {
                    cur.push(*text.get(i + 1)?);
                    i += 1;
                }
            }
            b => cur.push(b),
        }
        i += 1;
    }
    if !cur.is_empty() {
        labels.push(cur);
    }
    let wire: usize = labels.iter().map(|l| l.len() + 1).sum();
    if labels.is_empty() || wire > 254 || labels.iter().any(|l| l.len() > 63) {
        return None;
    }
    Some(labels)
}

/// A name's text, as the daemon writes one: escaped, ending in the root's
/// dot.
fn name_text(labels: &[Vec<u8>]) -> String {
    let mut s = String::new();
    for l in labels {
        for &b in l {
            match b {
                b'.' | b'\\' => {
                    s.push('\\');
                    s.push(b as char);
                }
                0x21..=0x7e => s.push(b as char),
                _ => {
                    let _ = write!(s, "\\{b:03}");
                }
            }
        }
        s.push('.');
    }
    if s.is_empty() {
        s.push('.');
    }
    s
}

/// A name in a message's form, uncompressed.
fn name_wire(labels: &[Vec<u8>]) -> Vec<u8> {
    let mut w = Vec::new();
    for l in labels {
        w.push(l.len() as u8);
        w.extend_from_slice(l);
    }
    w.push(0);
    w
}

/// The DNS query `id` for `labels`, type `rrtype`: recursion desired, and
/// room for a 1232-byte answer (EDNS).
fn dns_query(id: u16, labels: &[Vec<u8>], rrtype: u16) -> Vec<u8> {
    let mut m = Vec::with_capacity(64);
    m.extend_from_slice(&id.to_be_bytes());
    m.extend_from_slice(&0x0100u16.to_be_bytes());
    m.extend_from_slice(&[0, 1, 0, 0, 0, 0, 0, 1]);
    m.extend_from_slice(&name_wire(labels));
    m.extend_from_slice(&rrtype.to_be_bytes());
    m.extend_from_slice(&1u16.to_be_bytes());
    // The OPT record: root name, type, payload size, no flags, no data.
    m.push(0);
    m.extend_from_slice(&rr::OPT.to_be_bytes());
    m.extend_from_slice(&1232u16.to_be_bytes());
    m.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    m
}

/// The name at `at` in message `msg`, following compression, and where
/// what comes after it starts.
fn read_name(msg: &[u8], mut at: usize) -> Option<(Vec<Vec<u8>>, usize)> {
    let mut labels = Vec::new();
    let mut after = None;
    let mut total = 0;
    // A pointer only ever points back: each one shortens what is left.
    for _ in 0..128 {
        let len = usize::from(*msg.get(at)?);
        match len {
            0 => return Some((labels, after.unwrap_or(at + 1))),
            1..=63 => {
                total += len + 1;
                if total > 254 {
                    return None;
                }
                labels.push(msg.get(at + 1..at + 1 + len)?.to_vec());
                at += 1 + len;
            }
            _ if len & 0xc0 == 0xc0 => {
                let to = (len & 0x3f) << 8 | usize::from(*msg.get(at + 1)?);
                after.get_or_insert(at + 2);
                if to >= at {
                    return None;
                }
                at = to;
            }
            _ => return None,
        }
    }
    None
}

/// One record of an answer, its data free of compression.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Record {
    name: Vec<Vec<u8>>,
    rrtype: u16,
    ttl: u32,
    rdata: Vec<u8>,
}

/// A DNS response, as far as its answer goes.
#[derive(Debug, PartialEq, Eq)]
struct Response {
    id: u16,
    rcode: u8,
    truncated: bool,
    question: Vec<Vec<u8>>,
    qtype: u16,
    answers: Vec<Record>,
}

/// A record's data with the names in it written out whole (they may be
/// compressed against the message, which a client never sees).
fn expand_rdata(msg: &[u8], rrtype: u16, at: usize, len: usize) -> Option<Vec<u8>> {
    let end = at + len;
    let raw = msg.get(at..end)?;
    let name_at = |at: usize| {
        let (n, next) = read_name(msg, at)?;
        (next <= end).then(|| (name_wire(&n), next))
    };
    Some(match rrtype {
        rr::CNAME | rr::NS | rr::PTR | rr::DNAME => name_at(at)?.0,
        rr::MX => [raw.get(..2)?, &name_at(at + 2)?.0].concat(),
        rr::SRV => [raw.get(..6)?, &name_at(at + 6)?.0].concat(),
        rr::SOA => {
            let (m, next) = name_at(at)?;
            let (r, next) = name_at(next)?;
            [&m[..], &r[..], msg.get(next..end)?].concat()
        }
        _ => raw.to_vec(),
    })
}

/// Read `msg` as a response to one question. `None` for anything else.
fn parse_response(msg: &[u8]) -> Option<Response> {
    let word = |at: usize| Some(u16::from_be_bytes([*msg.get(at)?, *msg.get(at + 1)?]));
    let bits = word(2)?;
    if bits & 0x8000 == 0 || word(4)? != 1 {
        return None;
    }
    let (question, mut at) = read_name(msg, 12)?;
    let qtype = word(at)?;
    at += 4;
    let mut answers = Vec::new();
    for _ in 0..word(6)? {
        // A truncated message may end mid-record: what came whole counts.
        let Some((name, next)) = read_name(msg, at) else {
            break;
        };
        let (Some(rrtype), Some(class), Some(len)) = (word(next), word(next + 2), word(next + 8))
        else {
            break;
        };
        let ttl = u32::from(word(next + 4)?) << 16 | u32::from(word(next + 6)?);
        let data = next + 10;
        at = data + usize::from(len);
        if at > msg.len() {
            break;
        }
        if class != 1 {
            continue;
        }
        let Some(rdata) = expand_rdata(msg, rrtype, data, usize::from(len)) else {
            continue;
        };
        answers.push(Record {
            name,
            rrtype,
            ttl,
            rdata,
        });
    }
    Some(Response {
        id: word(0)?,
        rcode: (bits & 0xf) as u8,
        truncated: bits & 0x200 != 0,
        question,
        qtype,
        answers,
    })
}

/// Whether two names are one (DNS names compare without case).
fn same_name(a: &[Vec<u8>], b: &[Vec<u8>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.eq_ignore_ascii_case(y))
}

/// The `nameserver` addresses of a `resolv.conf`.
fn nameservers(conf: &str) -> Vec<IpAddr> {
    conf.lines()
        .filter_map(|l| {
            let mut words = l.split_whitespace();
            (words.next() == Some("nameserver")).then(|| words.next())?
        })
        // An address may name its interface (`fe80::1%en0`).
        .filter_map(|a| a.split('%').next()?.parse().ok())
        .collect()
}

/// One DNS question on its way.
#[derive(Debug)]
struct Question {
    labels: Vec<Vec<u8>>,
    rrtype: u16,
    id: u16,
    /// The socket it went out on, and whether that is an IPv6 one.
    udp: Option<(usize, bool)>,
    /// The resolver asked (an index into the connection's), and the ones
    /// that cannot be asked or failed.
    server: usize,
    dead: Vec<bool>,
    sent_at: Option<u128>,
    done: bool,
}

/// What became of a question.
enum Outcome {
    /// Still waiting.
    Pending,
    /// The records of a response (none: the name has no such record).
    Answer(Vec<Record>),
    /// No resolver can be asked.
    Nothing,
}

impl Question {
    fn new(labels: Vec<Vec<u8>>, rrtype: u16, servers: usize) -> Self {
        let mut id = [0u8; 2];
        crate::entropy::fill(&mut id);
        Self {
            labels,
            rrtype,
            id: u16::from_be_bytes(id),
            udp: None,
            server: 0,
            dead: vec![false; servers],
            sent_at: None,
            done: false,
        }
    }

    fn close(&mut self, k: &Kernel) {
        if let Some((sock, _)) = self.udp.take() {
            k.darwin_udp_close(sock);
        }
    }

    /// Read what arrived and send what is due.
    fn step(&mut self, k: &Kernel, netns: u32, servers: &[IpAddr], now: u128) -> Outcome {
        // (Only the resolvers this question was made for: one about this
        // machine alone was made for none of them.)
        let servers = &servers[..servers.len().min(self.dead.len())];
        if let Some((sock, _)) = self.udp {
            while let Some((from, port, msg)) = k.darwin_udp_recv(sock) {
                // Any of the resolvers asked may answer, a late one too.
                let Some(server) = servers.iter().position(|s| *s == from) else {
                    continue;
                };
                if port != DNS_PORT {
                    continue;
                }
                let Some(r) = parse_response(&msg) else {
                    continue;
                };
                if r.id != self.id
                    || r.qtype != self.rrtype
                    || !same_name(&r.question, &self.labels)
                {
                    continue;
                }
                let has = r.answers.iter().any(|a| a.rrtype == self.rrtype);
                // The name's records, or that it has none (NXDOMAIN too). A
                // cut-off answer without what was asked is no answer:
                // only a stream would carry it whole.
                if matches!(r.rcode, 0 | 3) && (!r.truncated || has) {
                    self.close(k);
                    return Outcome::Answer(if r.rcode == 0 { r.answers } else { Vec::new() });
                }
                if r.truncated {
                    k.note_unsupported("Darwin mDNSResponder truncated answer", u64::from(r.qtype));
                }
                // A resolver that fails: the next one.
                self.dead[server] = true;
                if server == self.server {
                    self.sent_at = None;
                }
            }
        }
        if self
            .sent_at
            .is_some_and(|at| now.saturating_sub(at) < RETRY_NS)
        {
            return Outcome::Pending;
        }
        // The next resolver that can be asked: after the one that did not
        // answer in time, around the list.
        let n = servers.len();
        let first = self.server + usize::from(self.sent_at.is_some());
        for i in (0..n).map(|i| (first + i) % n) {
            if self.dead[i] {
                continue;
            }
            let v6 = servers[i].is_ipv6();
            if self.udp.is_some_and(|(_, was)| was != v6) {
                self.close(k);
            }
            let sock = if let Some((sock, _)) = self.udp {
                sock
            } else {
                let sock = k.darwin_udp_open(netns, v6);
                self.udp = Some((sock, v6));
                sock
            };
            let query = dns_query(self.id, &self.labels, self.rrtype);
            if k.darwin_udp_send(sock, &query, servers[i], DNS_PORT) {
                self.server = i;
                self.sent_at = Some(now);
                return Outcome::Pending;
            }
            // No route to it, or the network policy says no.
            self.dead[i] = true;
        }
        self.close(k);
        Outcome::Nothing
    }
}

/// One request being answered.
#[derive(Debug)]
struct Lookup {
    context: [u8; 8],
    reply_op: u32,
    intermediates: bool,
    started: u128,
    questions: Vec<Question>,
}

impl Lookup {
    /// The replies that are ready, as one batch (the last without "more
    /// coming").
    fn step(&mut self, k: &Kernel, netns: u32, servers: &[IpAddr], now: u128) -> Vec<u8> {
        let mut replies: Vec<(u32, i32, String, u16, Vec<u8>, u32)> = Vec::new();
        let late = now.saturating_sub(self.started) >= TIMEOUT_NS;
        for q in self.questions.iter_mut().filter(|q| !q.done) {
            let (asked, rrtype) = (name_text(&q.labels), q.rrtype);
            let none = |e| (flag::ADD, e, asked.clone(), rrtype, Vec::new(), 0);
            match q.step(k, netns, servers, now) {
                Outcome::Pending if late => {
                    q.close(k);
                    q.done = true;
                    replies.push((0, dnserr::TIMEOUT, asked.clone(), rrtype, Vec::new(), 0));
                }
                Outcome::Pending => {}
                Outcome::Nothing => {
                    q.done = true;
                    replies.push(none(dnserr::NO_SUCH_RECORD));
                }
                Outcome::Answer(records) => {
                    q.done = true;
                    let mut any = false;
                    for r in records {
                        let wanted = r.rrtype == rrtype;
                        if wanted || (self.intermediates && r.rrtype == rr::CNAME) {
                            any |= wanted;
                            let name = name_text(&r.name);
                            replies.push((flag::ADD, dnserr::NONE, name, r.rrtype, r.rdata, r.ttl));
                        }
                    }
                    if !any {
                        replies.push(none(dnserr::NO_SUCH_RECORD));
                    }
                }
            }
        }
        let last = replies.len().saturating_sub(1);
        let mut out = Vec::new();
        for (i, (flags, error, name, rrtype, rdata, ttl)) in replies.into_iter().enumerate() {
            let flags = flags | if i < last { flag::MORE_COMING } else { 0 };
            out.extend(reply(
                self.reply_op,
                self.context,
                flags,
                error,
                &name,
                rrtype,
                &rdata,
                ttl,
            ));
        }
        out
    }

    fn close(&mut self, k: &Kernel) {
        for q in &mut self.questions {
            q.close(k);
        }
    }

    /// Whether every question has had its answer.
    fn finished(&self) -> bool {
        self.questions.iter().all(|q| q.done)
    }
}

/// A request's questions, read: `Err` is the error code its sender gets.
fn read_lookup(
    k: &Kernel,
    req: &Request,
    data: &[u8],
    servers: usize,
    now: u128,
) -> Result<Lookup, i32> {
    let mut f = Fields(data);
    let (Some(flags), Some(interface)) = (f.u32(), f.u32()) else {
        return Err(dnserr::BAD_PARAM);
    };
    let (types, name): (Vec<u16>, &[u8]) = if req.op == op::QUERY {
        let (Some(name), Some(rrtype), Some(class)) = (f.string(), f.u16(), f.u16()) else {
            return Err(dnserr::BAD_PARAM);
        };
        if class != 1 {
            return Err(dnserr::BAD_PARAM);
        }
        (vec![rrtype], name)
    } else {
        // The protocols asked: IPv4, IPv6, or (0) whichever there are.
        let (Some(protocol), Some(name)) = (f.u32(), f.string()) else {
            return Err(dnserr::BAD_PARAM);
        };
        let types = match protocol {
            1 => vec![rr::A],
            2 => vec![rr::AAAA],
            0 | 3 => vec![rr::A, rr::AAAA],
            _ => return Err(dnserr::BAD_PARAM),
        };
        (types, name)
    };
    if flags & !flag::KNOWN != 0 {
        k.note_unsupported(
            "Darwin mDNSResponder flags",
            u64::from(flags & !flag::KNOWN),
        );
        return Err(dnserr::UNSUPPORTED);
    }
    if interface != 0 && interface != LOCAL_ONLY {
        k.note_unsupported("Darwin mDNSResponder interface", u64::from(interface));
        return Err(dnserr::BAD_PARAM);
    }
    let labels = labels_of(name).ok_or(dnserr::BAD_PARAM)?;
    // Records of this machine alone: the daemon keeps none here, so no
    // resolver is asked.
    let servers = if interface == LOCAL_ONLY { 0 } else { servers };
    Ok(Lookup {
        context: req.context,
        reply_op: if req.op == op::QUERY {
            op::QUERY_REPLY
        } else {
            op::ADDRINFO_REPLY
        },
        intermediates: flags & flag::RETURN_INTERMEDIATES != 0,
        started: now,
        questions: types
            .into_iter()
            .map(|t| Question::new(labels.clone(), t, servers))
            .collect(),
    })
}

/// One client's connection.
#[derive(Debug)]
struct Conn {
    /// The connection's handle: nixvm holds its second end.
    sock: usize,
    netns: u32,
    /// The client made it a shared connection: each request after that
    /// passes a socket for its error code.
    shared: bool,
    buf: Vec<u8>,
    fds: VecDeque<ServedFd>,
    servers: Vec<IpAddr>,
    lookups: Vec<Lookup>,
    /// Replies not yet written: one lookup's at a time, each once the
    /// client has read the one before (it takes "more is waiting to be
    /// read" for "more of this answer is coming").
    out: VecDeque<Vec<u8>>,
}

impl Conn {
    /// Hang up. `false`, for [`Self::turn`] to return.
    fn close(&mut self, k: &Kernel) -> bool {
        for l in &mut self.lookups {
            l.close(k);
        }
        for fd in self.fds.drain(..) {
            k.served_drop_fd(fd);
        }
        k.served_close(self.sock);
        false
    }

    /// Answer `req`, `room` the lookups the VM may still start. `false`
    /// when the connection cannot go on.
    fn request(&mut self, k: &Kernel, req: &Request, now: u128, room: &mut usize) -> bool {
        match req.op {
            op::CONNECTION if !self.shared => {
                self.shared = true;
                k.served_send(self.sock, &dnserr::NONE.to_be_bytes(), Vec::new())
            }
            op::CANCEL => {
                let (gone, kept) = std::mem::take(&mut self.lookups)
                    .into_iter()
                    .partition(|l| l.context == req.context);
                self.lookups = kept;
                for mut l in gone {
                    l.close(k);
                }
                true
            }
            op::QUERY | op::ADDRINFO => {
                // On a shared connection the data starts with an (empty)
                // path, and a socket for the error code came with it.
                let (data, to) = if self.shared {
                    let mut f = Fields(&req.data);
                    let (Some(_), Some(fd)) = (f.string(), self.fds.pop_front()) else {
                        return false;
                    };
                    (f.0, Some(fd))
                } else {
                    (&req.data[..], None)
                };
                let lookup = if *room == 0 || self.lookups.len() + self.out.len() >= MAX_LOOKUPS {
                    Err(dnserr::NO_MEMORY)
                } else {
                    read_lookup(k, req, data, self.servers.len(), now)
                };
                let code = lookup.as_ref().err().copied().unwrap_or(dnserr::NONE);
                let sent = match to {
                    Some(fd) => {
                        let sent = k.darwin_served_answer(&fd, &code.to_be_bytes());
                        k.served_drop_fd(fd);
                        sent
                    }
                    None => k.served_send(self.sock, &code.to_be_bytes(), Vec::new()),
                };
                if let Ok(l) = lookup {
                    *room -= 1;
                    self.lookups.push(l);
                }
                sent
            }
            other => {
                k.note_unsupported("Darwin mDNSResponder request", u64::from(other));
                // A lone request is told so; on a shared connection where
                // its error code goes is the request's own business.
                !self.shared
                    && k.served_send(self.sock, &dnserr::UNSUPPORTED.to_be_bytes(), Vec::new())
            }
        }
    }

    /// Read what the client sent, ask and answer. `false` once the
    /// connection is over (and closed).
    fn turn(&mut self, k: &Kernel, now: u128, room: &mut usize) -> bool {
        let mut fds = Vec::new();
        let state = k.served_recv(self.sock, &mut self.buf, &mut fds);
        self.fds.extend(fds);
        loop {
            match take_request(&mut self.buf) {
                Ok(Some(req)) => {
                    if !self.request(k, &req, now, room) {
                        return self.close(k);
                    }
                }
                Ok(None) => break,
                Err(()) => return self.close(k),
            }
        }
        if state == ServedRecv::Closed {
            return self.close(k);
        }
        for l in &mut self.lookups {
            let batch = l.step(k, self.netns, &self.servers, now);
            if !batch.is_empty() {
                self.out.push_back(batch);
            }
        }
        // An answered lookup has nothing more to say.
        self.lookups.retain(|l| !l.finished());
        if !self.out.is_empty()
            && k.darwin_served_unread(self.sock) == Some(0)
            && let Some(batch) = self.out.pop_front()
            && !k.served_send(self.sock, &batch, Vec::new())
        {
            return self.close(k);
        }
        true
    }
}

/// The service: its connections.
#[derive(Debug, Default)]
pub(in crate::kernel) struct Service {
    /// Whether there are any (so a system call need not take the lock to
    /// find out).
    live: AtomicBool,
    conns: Mutex<Vec<Conn>>,
}

impl Kernel {
    /// The resolvers the service asks: the ones the guest's
    /// `/etc/resolv.conf` names, then the ones nixvm gives a guest without
    /// that file (a Darwin root's names what its own machine's network
    /// had, which this VM may not reach).
    fn darwin_dns_servers(&self) -> Vec<IpAddr> {
        let mut conf = Vec::new();
        if let Some(fd) = self.served_open_file("/etc/resolv.conf") {
            let size = self.served_file_size(&fd).unwrap_or(0).min(0x1_0000);
            conf.resize(size as usize, 0);
            let n = self.served_file_read(&fd, 0, &mut conf);
            conf.truncate(n);
            self.served_drop_fd(fd);
        }
        let mut servers = nameservers(&String::from_utf8_lossy(&conf));
        for s in nameservers(crate::kernel::egress::default_resolver(true)) {
            if !servers.contains(&s) {
                servers.push(s);
            }
        }
        servers
    }

    /// A task's `connect` to [`PATH`] found nobody listening: connect its
    /// socket `sock` to this service. `false` if it is no socket for that.
    pub(super) fn darwin_dns_connect(&self, cx: &ServiceCtx, sock: usize) -> bool {
        let svc = &self
            .darwin_bootstrap
            .get_or_init(Default::default)
            .sockets
            .dns;
        if !self.darwin_serve(cx, sock) {
            return false;
        }
        let servers = self.darwin_dns_servers();
        let mut conns = svc.conns.lock().unwrap();
        conns.push(Conn {
            sock,
            netns: cx.cur.ns.net,
            shared: false,
            buf: Vec::new(),
            fds: VecDeque::new(),
            servers,
            lookups: Vec::new(),
            out: VecDeque::new(),
        });
        svc.live.store(true, Ordering::Relaxed);
        true
    }

    /// Give the service its turn, if it has connections: at the start of a
    /// Darwin task's system call (a call that waited comes through here
    /// again each time it is woken), with no kernel lock held.
    pub(super) fn darwin_dns_poll(&self) {
        let Some(svc) = self.darwin_bootstrap.get().map(|b| &b.sockets.dns) else {
            return;
        };
        if !svc.live.load(Ordering::Relaxed) {
            return;
        }
        // Another CPU's task is at it.
        let Ok(mut conns) = svc.conns.try_lock() else {
            return;
        };
        let now = poll::now_ns();
        let held: usize = conns.iter().map(|c| c.lookups.len()).sum();
        let mut room = MAX_LOOKUPS_VM.saturating_sub(held);
        conns.retain_mut(|c| c.turn(self, now, &mut room));
        if conns.is_empty() {
            svc.live.store(false, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(s: &str) -> Vec<Vec<u8>> {
        labels_of(s.as_bytes()).unwrap()
    }

    /// A question about this machine alone (the interface a client names
    /// as "local only") is made for no resolver, and was then stepped
    /// with the machine's: the first of them was looked up in a list of
    /// none.
    #[test]
    fn a_question_for_this_machine_alone_asks_no_resolver() {
        let mut mounts = crate::fs::MountTable::new();
        mounts.mount("/", Box::new(crate::fs::TmpFs::new()));
        let k = Kernel::new(crate::abi::Arch::Aarch64, mounts);
        let servers = [IpAddr::from([192, 0, 2, 53])];
        let mut q = Question::new(labels("printer.local"), rr::A, 0);
        assert!(matches!(q.step(&k, 0, &servers, 0), Outcome::Nothing));
    }

    /// A question nobody answers is given up at the deadline, whether or
    /// not its query asked for a timeout, and its lookup is then done.
    #[test]
    fn a_lookup_nobody_answers_ends_at_its_deadline() {
        let mut mounts = crate::fs::MountTable::new();
        mounts.mount("/", Box::new(crate::fs::TmpFs::new()));
        let k = Kernel::new(crate::abi::Arch::Aarch64, mounts);
        let servers = [IpAddr::from([192, 0, 2, 53])];
        let mut q = Question::new(labels("example.com"), rr::A, 1);
        q.sent_at = Some(TIMEOUT_NS);
        let mut l = Lookup {
            context: [0; 8],
            reply_op: op::ADDRINFO_REPLY,
            intermediates: false,
            started: 0,
            questions: vec![q],
        };
        assert_eq!(l.step(&k, 0, &servers, TIMEOUT_NS - 1), Vec::<u8>::new());
        assert!(!l.finished());
        let out = l.step(&k, 0, &servers, TIMEOUT_NS);
        let error = i32::from_be_bytes(out[HEADER + 8..HEADER + 12].try_into().unwrap());
        assert_eq!(error, dnserr::TIMEOUT);
        assert!(l.finished());
    }

    #[test]
    fn requests_come_whole_or_not_at_all() {
        let mut req = Vec::new();
        req.extend_from_slice(&1u32.to_be_bytes());
        req.extend_from_slice(&3u32.to_be_bytes());
        req.extend_from_slice(&0u32.to_be_bytes());
        req.extend_from_slice(&op::QUERY.to_be_bytes());
        req.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        req.extend_from_slice(&0u32.to_be_bytes());
        req.extend_from_slice(b"abc");
        let mut buf = req[..HEADER + 2].to_vec();
        assert_eq!(take_request(&mut buf), Ok(None));
        buf.extend_from_slice(&req[HEADER + 2..]);
        buf.extend_from_slice(&req[..5]);
        let got = take_request(&mut buf).unwrap().unwrap();
        assert_eq!((got.op, &got.data[..]), (op::QUERY, &b"abc"[..]));
        assert_eq!(got.context, [1, 2, 3, 4, 5, 6, 7, 8]);
        // The start of the next one stays.
        assert_eq!(buf.len(), 5);
        // Another version, or an absurd length, is not this protocol.
        let mut bad = req.clone();
        bad[3] = 2;
        assert_eq!(take_request(&mut bad), Err(()));
        let mut big = req;
        big[4..8].copy_from_slice(&0x10_0000u32.to_be_bytes());
        assert_eq!(take_request(&mut big), Err(()));
    }

    #[test]
    fn names_read_and_write() {
        assert_eq!(labels("example.com"), labels("example.com."));
        assert_eq!(name_text(&labels("Example.COM")), "Example.COM.");
        assert_eq!(labels(r"a\.b.c"), vec![b"a.b".to_vec(), b"c".to_vec()]);
        assert_eq!(name_text(&labels(r"a\.b.c\032d")), r"a\.b.c\032d.");
        assert_eq!(labels_of(b""), None);
        assert_eq!(labels_of(b"a..b"), None);
        assert_eq!(labels_of(&[b'a'; 64]), None);
        assert!(labels_of(&[b'a'; 63]).is_some());
        let long = ["a"; 128].join(".");
        assert_eq!(labels_of(long.as_bytes()), None);
        assert!(same_name(
            &labels("WWW.example.com"),
            &labels("www.EXAMPLE.com.")
        ));
        assert!(!same_name(&labels("example.com"), &labels("example.org")));
    }

    /// A response to `query` with the answer records `records` (owner name
    /// as a pointer to the question, or its own bytes).
    fn response(query: &[u8], bits: u16, records: &[(&[u8], u16, &[u8])]) -> Vec<u8> {
        // The question, without the OPT record after it.
        let mut m = query[..query.len() - 11].to_vec();
        m[2..4].copy_from_slice(&(0x8000 | bits).to_be_bytes());
        m[6..8].copy_from_slice(&(records.len() as u16).to_be_bytes());
        m[10..12].copy_from_slice(&[0, 0]);
        for (name, rrtype, rdata) in records {
            m.extend_from_slice(name);
            m.extend_from_slice(&rrtype.to_be_bytes());
            m.extend_from_slice(&[0, 1, 0, 0, 0, 60]);
            m.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
            m.extend_from_slice(rdata);
        }
        m
    }

    #[test]
    fn a_response_gives_its_records_with_names_written_out() {
        let q = dns_query(0x1234, &labels("www.example.com"), rr::A);
        // The question is asked with recursion and names room for answers.
        assert_eq!(&q[..12], &[0x12, 0x34, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1]);
        // www.example.com CNAME host.example.com (compressed against the
        // question's "example.com" at offset 16); host.example.com A.
        let alias = [&b"\x04host"[..], &[0xc0, 16]].concat();
        let owner = [0xc0, 12];
        let at = q.len() - 11 + 2 + 10;
        let host = [0xc0, at as u8];
        let m = response(
            &q,
            0x0180,
            &[(&owner, rr::CNAME, &alias), (&host, rr::A, &[192, 0, 2, 7])],
        );
        let r = parse_response(&m).unwrap();
        assert_eq!(
            (r.id, r.rcode, r.truncated, r.qtype),
            (0x1234, 0, false, rr::A)
        );
        assert!(same_name(&r.question, &labels("www.example.com")));
        assert_eq!(r.answers.len(), 2);
        assert_eq!(r.answers[0].rdata, name_wire(&labels("host.example.com")));
        assert_eq!(name_text(&r.answers[1].name), "host.example.com.");
        assert_eq!(
            (r.answers[1].rdata.as_slice(), r.answers[1].ttl),
            (&[192, 0, 2, 7][..], 60)
        );
        // A name that has no such record, and one that does not exist.
        let none = parse_response(&response(&q, 0x0180, &[])).unwrap();
        assert!(none.answers.is_empty() && none.rcode == 0);
        assert_eq!(parse_response(&response(&q, 0x0183, &[])).unwrap().rcode, 3);
        // A query is no response; a pointer that loops ends the read.
        assert_eq!(parse_response(&q), None);
        let looped = response(&q, 0x0180, &[(&[0xc0, 60], rr::A, &[1, 2, 3, 4])]);
        assert_eq!(parse_response(&looped).unwrap().answers, []);
        // A record cut short is left out, what came before it kept.
        let whole = response(
            &q,
            0x0380,
            &[
                (&owner, rr::A, &[192, 0, 2, 7]),
                (&owner, rr::A, &[1, 2, 3, 4]),
            ],
        );
        let cut = parse_response(&whole[..whole.len() - 2]).unwrap();
        assert_eq!((cut.truncated, cut.answers.len()), (true, 1));
    }

    #[test]
    fn a_reply_is_laid_out_as_the_client_reads_it() {
        let r = reply(
            op::QUERY_REPLY,
            [9; 8],
            flag::ADD,
            dnserr::NONE,
            "a.b.",
            rr::A,
            &[1, 2, 3, 4],
            60,
        );
        assert_eq!(&r[..4], &1u32.to_be_bytes());
        assert_eq!(
            u32::from_be_bytes(r[4..8].try_into().unwrap()) as usize,
            r.len() - HEADER
        );
        assert_eq!(&r[12..16], &op::QUERY_REPLY.to_be_bytes());
        assert_eq!(&r[16..24], &[9; 8]);
        let mut f = Fields(&r[HEADER..]);
        assert_eq!(
            (f.u32(), f.u32(), f.u32()),
            (Some(flag::ADD), Some(0), Some(0))
        );
        assert_eq!(f.string(), Some(&b"a.b."[..]));
        assert_eq!((f.u16(), f.u16(), f.u16()), (Some(rr::A), Some(1), Some(4)));
        assert_eq!(f.0, &[1, 2, 3, 4, 0, 0, 0, 60]);
        let none = reply(
            op::ADDRINFO_REPLY,
            [0; 8],
            flag::ADD,
            dnserr::NO_SUCH_RECORD,
            "a.",
            rr::AAAA,
            &[],
            0,
        );
        assert_eq!(&none[HEADER + 8..HEADER + 12], &(-65554i32).to_be_bytes());
    }

    #[test]
    fn a_resolver_configuration_names_its_servers() {
        let conf = "# made by hand\nsearch example.com\nnameserver 192.0.2.1\nnameserver  2001:db8::1\nnameserver fe80::1%en0\nnameserver nonsense\noptions ndots:1\n";
        let want: Vec<IpAddr> = vec![
            "192.0.2.1".parse().unwrap(),
            "2001:db8::1".parse().unwrap(),
            "fe80::1".parse().unwrap(),
        ];
        assert_eq!(nameservers(conf), want);
        assert_eq!(nameservers(""), [] as [IpAddr; 0]);
        assert_eq!(
            nameservers(crate::kernel::egress::default_resolver(true)).len(),
            2
        );
    }
}
