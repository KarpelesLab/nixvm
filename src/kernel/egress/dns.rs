//! Just enough of the DNS wire format (RFC 1035) to answer a guest's query
//! and to read the addresses out of a resolver's answer: one question, `A`
//! and `AAAA` records, an EDNS `OPT` record (RFC 6891) carried through.
//! Everything is bounds-checked; anything unexpected is "not a query" or
//! "not an answer", never a panic.

use std::fmt::Write as _;
use std::net::IpAddr;

use super::Resolution;
use super::qtype::{A, AAAA, ANY};

/// `IN`, the Internet class.
const CLASS_IN: u16 = 1;
/// The `OPT` pseudo-record type (EDNS).
const TYPE_OPT: u16 = 41;
/// The `OPT` flag `DO`: DNSSEC records wanted.
const OPT_DO: u16 = 0x8000;
/// The TTL of the addresses a [`Resolution::Addresses`] answer carries.
pub(super) const TTL: u32 = 60;
/// A DNS header's size.
const HEADER: usize = 12;
/// What a UDP answer may hold without EDNS.
pub(super) const UDP_PLAIN: usize = 512;
/// What a UDP answer may hold at most; what an `OPT` this side adds offers.
const UDP_EDNS: u16 = 1232;
/// The largest name, in wire form.
const MAX_NAME: usize = 255;

/// `NOERROR`, `SERVFAIL`, `NXDOMAIN`, `REFUSED`.
const NOERROR: u8 = 0;
const SERVFAIL: u8 = 2;
const NXDOMAIN: u8 = 3;
const REFUSED: u8 = 5;

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*b.get(at)?, *b.get(at + 1)?]))
}

/// A guest's DNS query: one question, at most an `OPT` record besides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Query {
    pub id: u16,
    /// Recursion desired, echoed in the answer.
    pub rd: bool,
    /// The question's name in presentation form (see [`name_text`]).
    pub name: String,
    pub qtype: u16,
    pub qclass: u16,
    /// The question section, as sent: copied into the answer.
    pub question: Vec<u8>,
    /// The largest UDP answer the guest takes: its EDNS size, else 512.
    pub udp_size: usize,
    /// Whether the query carried an `OPT` record (the answer then does too).
    pub edns: bool,
    /// Checking disabled (`CD`): the guest validates DNSSEC itself.
    pub cd: bool,
    /// The flags of its `OPT` carried on: `DO` (DNSSEC records wanted), or
    /// none.
    pub opt_flags: u16,
}

/// Parse `msg` as a standard query (`QR` clear, opcode 0) of one question,
/// with no answer or authority records and at most an `OPT` record. `None`
/// for anything else.
pub(super) fn parse_query(msg: &[u8]) -> Option<Query> {
    if msg.len() < HEADER {
        return None;
    }
    let id = u16_at(msg, 0)?;
    let flags = u16_at(msg, 2)?;
    let (qd, an, ns, ar) = (
        u16_at(msg, 4)?,
        u16_at(msg, 6)?,
        u16_at(msg, 8)?,
        u16_at(msg, 10)?,
    );
    // QR clear, opcode QUERY.
    if flags & 0x8000 != 0 || (flags >> 11) & 0xf != 0 {
        return None;
    }
    if qd != 1 || an != 0 || ns != 0 || ar > 1 {
        return None;
    }
    // The question's name: plain labels (a query has nothing to point back
    // to), ending in the root.
    let mut at = HEADER;
    let mut labels: Vec<&[u8]> = Vec::new();
    loop {
        let len = usize::from(*msg.get(at)?);
        if len == 0 {
            at += 1;
            break;
        }
        if len > 63 {
            return None; // a compression pointer or a reserved form
        }
        labels.push(msg.get(at + 1..at + 1 + len)?);
        at += 1 + len;
        if at - HEADER > MAX_NAME {
            return None;
        }
    }
    let qtype = u16_at(msg, at)?;
    let qclass = u16_at(msg, at + 2)?;
    at += 4;
    let question = msg[HEADER..at].to_vec();
    let mut udp_size = UDP_PLAIN;
    let mut edns = false;
    let mut opt_flags = 0;
    if ar == 1 {
        // An `OPT`: the root name, its type, the UDP size as its class, a
        // TTL and its data.
        if *msg.get(at)? != 0 || u16_at(msg, at + 1)? != TYPE_OPT {
            return None;
        }
        let size = u16_at(msg, at + 3)?;
        let rdlen = usize::from(u16_at(msg, at + 9)?);
        msg.get(at + 11..at + 11 + rdlen)?;
        udp_size = usize::from(size.clamp(UDP_PLAIN as u16, UDP_EDNS));
        edns = true;
        opt_flags = u16_at(msg, at + 7)? & OPT_DO;
    }
    Some(Query {
        id,
        rd: flags & 0x0100 != 0,
        name: name_text(&labels),
        qtype,
        qclass,
        question,
        udp_size,
        edns,
        cd: flags & 0x0010 != 0,
        opt_flags,
    })
}

/// `q` as a query of our own making, to send in the guest's stead: its ID,
/// `RD` and `CD`, its question, and an `OPT` with its UDP size (and `DO`) if
/// it had one, nothing else. What the guest sent past those (trailing bytes,
/// `OPT` options, other flags) never leaves, so a query carries no more than
/// its question.
pub(super) fn wire(q: &Query) -> Vec<u8> {
    let mut flags: u16 = 0;
    if q.rd {
        flags |= 0x0100;
    }
    if q.cd {
        flags |= 0x0010;
    }
    let mut m = Vec::with_capacity(HEADER + q.question.len() + 11);
    m.extend_from_slice(&q.id.to_be_bytes());
    m.extend_from_slice(&flags.to_be_bytes());
    m.extend_from_slice(&[0, 1, 0, 0, 0, 0, 0, u8::from(q.edns)]);
    m.extend_from_slice(&q.question);
    if q.edns {
        let size = q.udp_size as u16;
        m.extend_from_slice(&[0, 0, TYPE_OPT as u8]);
        m.extend_from_slice(&size.to_be_bytes());
        m.extend_from_slice(&[0, 0]);
        m.extend_from_slice(&(q.opt_flags & OPT_DO).to_be_bytes());
        m.extend_from_slice(&[0, 0]);
    }
    m
}

/// A name's labels in presentation form: lower-case, dot-separated, no
/// trailing dot (the root is empty); a byte that isn't a letter, digit, `-`
/// or `_` is written `\DDD`, so no two names read the same.
pub(super) fn name_text(labels: &[&[u8]]) -> String {
    let mut s = String::new();
    for (i, label) in labels.iter().enumerate() {
        if i > 0 {
            s.push('.');
        }
        for &b in *label {
            match b {
                b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' => s.push(char::from(b)),
                b'A'..=b'Z' => s.push(char::from(b.to_ascii_lowercase())),
                _ => {
                    let _ = write!(s, "\\{b:03}");
                }
            }
        }
    }
    s
}

/// The answer to `q` that `r` makes, for a transport taking at most `limit`
/// bytes; `None` for [`Resolution::Pass`] (the query goes out).
pub(super) fn answer(q: &Query, r: Resolution, limit: usize) -> Option<Vec<u8>> {
    Some(match r {
        Resolution::Pass => return None,
        Resolution::NxDomain => build(q, NXDOMAIN, &[], limit),
        Resolution::Refused => build(q, REFUSED, &[], limit),
        Resolution::Addresses(addrs) => {
            let fits = |a: &IpAddr| match a {
                IpAddr::V4(_) => matches!(q.qtype, A | ANY),
                IpAddr::V6(_) => matches!(q.qtype, AAAA | ANY),
            };
            let addrs: Vec<IpAddr> = if q.qclass == CLASS_IN || q.qclass == ANY {
                addrs.into_iter().filter(fits).collect()
            } else {
                Vec::new()
            };
            build(q, NOERROR, &addrs, limit)
        }
        Resolution::Response(mut raw) => {
            if raw.len() < HEADER {
                build(q, SERVFAIL, &[], limit)
            } else {
                raw[..2].copy_from_slice(&q.id.to_be_bytes());
                raw
            }
        }
    })
}

/// An answer to `q` with `rcode` and `addrs` as its answer records. One that
/// wouldn't fit `limit` goes without its records and says it's truncated, so
/// the guest asks again over TCP.
pub(super) fn build(q: &Query, rcode: u8, addrs: &[IpAddr], limit: usize) -> Vec<u8> {
    let records: Vec<Vec<u8>> = addrs
        .iter()
        .map(|a| {
            let (ty, data) = match a {
                IpAddr::V4(v4) => (A, v4.octets().to_vec()),
                IpAddr::V6(v6) => (AAAA, v6.octets().to_vec()),
            };
            let mut rr = vec![0xc0, HEADER as u8]; // a pointer to the question's name
            rr.extend_from_slice(&ty.to_be_bytes());
            rr.extend_from_slice(&CLASS_IN.to_be_bytes());
            rr.extend_from_slice(&TTL.to_be_bytes());
            rr.extend_from_slice(&(data.len() as u16).to_be_bytes());
            rr.extend_from_slice(&data);
            rr
        })
        .collect();
    let opt: &[u8] = if q.edns {
        // The root, OPT, our UDP size, no extended rcode/flags, no data.
        &[
            0,
            0,
            41,
            (UDP_EDNS >> 8) as u8,
            UDP_EDNS as u8,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
    } else {
        &[]
    };
    let size = HEADER + q.question.len() + records.iter().map(Vec::len).sum::<usize>() + opt.len();
    let truncated = size > limit;
    let records: &[Vec<u8>] = if truncated { &[] } else { &records };
    let mut flags: u16 = 0x8000 | 0x0080 | u16::from(rcode & 0xf); // QR, RA
    if q.rd {
        flags |= 0x0100;
    }
    if truncated {
        flags |= 0x0200;
    }
    let mut m = Vec::with_capacity(size);
    m.extend_from_slice(&q.id.to_be_bytes());
    m.extend_from_slice(&flags.to_be_bytes());
    m.extend_from_slice(&1u16.to_be_bytes());
    m.extend_from_slice(&(records.len() as u16).to_be_bytes());
    m.extend_from_slice(&0u16.to_be_bytes());
    m.extend_from_slice(&u16::from(!opt.is_empty()).to_be_bytes());
    m.extend_from_slice(&q.question);
    for rr in records {
        m.extend_from_slice(rr);
    }
    m.extend_from_slice(opt);
    m
}

/// Skip the (possibly compressed) name at `at`; where what follows starts.
fn skip_name(msg: &[u8], mut at: usize) -> Option<usize> {
    let mut total = 0;
    loop {
        let len = *msg.get(at)?;
        match len {
            0 => return Some(at + 1),
            1..=63 => {
                total += usize::from(len) + 1;
                if total > MAX_NAME {
                    return None;
                }
                msg.get(at + 1 + usize::from(len) - 1)?;
                at += 1 + usize::from(len);
            }
            // A pointer ends the name where it stands.
            0xc0..=0xff => {
                msg.get(at + 1)?;
                return Some(at + 2);
            }
            _ => return None,
        }
    }
}

/// What a resolver's answer says: its ID, its question and the `A`/`AAAA`
/// addresses among its answer records (a `CNAME` chain's end included: they
/// are what the question's name leads to), and its `SVCB`/`HTTPS` records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Answer {
    pub id: u16,
    pub name: String,
    pub qtype: u16,
    pub addrs: Vec<IpAddr>,
    /// The smallest TTL of the address records (0 without any), seconds.
    pub ttl: u32,
    /// The `SVCB` and `HTTPS` records (RFC 9460) among its answers.
    pub services: Vec<Service>,
}

/// An `SVCB` or `HTTPS` record (RFC 9460), as far as addresses go.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Service {
    /// AliasMode (priority 0): `target` stands for the owner name, and the
    /// record carries no parameters.
    pub alias: bool,
    /// The TargetName in presentation form (see [`name_text`]); empty for
    /// `.`, which in ServiceMode means the owner name itself.
    pub target: String,
    /// Its `ipv4hint` and `ipv6hint` addresses.
    pub hints: Vec<IpAddr>,
    /// The record's TTL, seconds.
    pub ttl: u32,
}

/// `SVCB` and `HTTPS` record types; their `ipv4hint` and `ipv6hint` keys.
const TYPE_SVCB: u16 = 64;
const TYPE_HTTPS: u16 = 65;
const KEY_IPV4HINT: u16 = 4;
const KEY_IPV6HINT: u16 = 6;

/// An `SVCB`/`HTTPS` record's data; `None` if malformed.
fn service(data: &[u8], ttl: u32) -> Option<Service> {
    let priority = u16_at(data, 0)?;
    // The TargetName: uncompressed (RFC 9460 section 2.2).
    let mut at = 2;
    let mut labels: Vec<&[u8]> = Vec::new();
    loop {
        let len = usize::from(*data.get(at)?);
        if len == 0 {
            at += 1;
            break;
        }
        if len > 63 || at - 2 + len + 1 > MAX_NAME {
            return None;
        }
        labels.push(data.get(at + 1..at + 1 + len)?);
        at += 1 + len;
    }
    let mut hints = Vec::new();
    while at < data.len() {
        let key = u16_at(data, at)?;
        let len = usize::from(u16_at(data, at + 2)?);
        let value = data.get(at + 4..at + 4 + len)?;
        at += 4 + len;
        match key {
            KEY_IPV4HINT if !value.is_empty() && len % 4 == 0 => {
                hints.extend(value.as_chunks::<4>().0.iter().map(|c| IpAddr::from(*c)));
            }
            KEY_IPV6HINT if !value.is_empty() && len % 16 == 0 => {
                hints.extend(value.as_chunks::<16>().0.iter().map(|c| IpAddr::from(*c)));
            }
            KEY_IPV4HINT | KEY_IPV6HINT => return None,
            _ => {}
        }
    }
    let alias = priority == 0;
    Some(Service {
        alias,
        target: name_text(&labels),
        // AliasMode's parameters are to be ignored.
        hints: if alias { Vec::new() } else { hints },
        ttl,
    })
}

/// Parse `msg` as a response with one question. `None` for anything else.
pub(super) fn parse_answer(msg: &[u8]) -> Option<Answer> {
    if msg.len() < HEADER || u16_at(msg, 2)? & 0x8000 == 0 || u16_at(msg, 4)? != 1 {
        return None;
    }
    let id = u16_at(msg, 0)?;
    let ancount = u16_at(msg, 6)?;
    // The question, uncompressed as a resolver writes it.
    let mut at = HEADER;
    let mut labels: Vec<&[u8]> = Vec::new();
    loop {
        let len = usize::from(*msg.get(at)?);
        if len == 0 {
            at += 1;
            break;
        }
        if len > 63 {
            return None;
        }
        labels.push(msg.get(at + 1..at + 1 + len)?);
        at += 1 + len;
        if at - HEADER > MAX_NAME {
            return None;
        }
    }
    let qtype = u16_at(msg, at)?;
    at += 4;
    let mut addrs = Vec::new();
    let mut ttl = u32::MAX;
    let mut services = Vec::new();
    for _ in 0..ancount {
        at = skip_name(msg, at)?;
        let ty = u16_at(msg, at)?;
        let class = u16_at(msg, at + 2)?;
        let rr_ttl = u32::from(u16_at(msg, at + 4)?) << 16 | u32::from(u16_at(msg, at + 6)?);
        let rdlen = usize::from(u16_at(msg, at + 8)?);
        let data = msg.get(at + 10..at + 10 + rdlen)?;
        at += 10 + rdlen;
        if class != CLASS_IN {
            continue;
        }
        match (ty, data.len()) {
            (A, 4) => addrs.push(IpAddr::from(<[u8; 4]>::try_from(data).ok()?)),
            (AAAA, 16) => addrs.push(IpAddr::from(<[u8; 16]>::try_from(data).ok()?)),
            (TYPE_SVCB | TYPE_HTTPS, _) => services.extend(service(data, rr_ttl)),
            _ => continue,
        }
        if matches!(ty, A | AAAA) {
            ttl = ttl.min(rr_ttl);
        }
    }
    Some(Answer {
        id,
        name: name_text(&labels),
        qtype,
        ttl: if addrs.is_empty() { 0 } else { ttl },
        addrs,
        services,
    })
}

/// Take the next whole length-prefixed message (DNS over TCP, RFC 7766) off
/// the front of `buf`, without its prefix.
pub(super) fn take_frame(buf: &mut Vec<u8>) -> Option<Vec<u8>> {
    let len = usize::from(u16_at(buf, 0)?);
    if buf.len() < 2 + len {
        return None;
    }
    let frame = buf[2..2 + len].to_vec();
    buf.drain(..2 + len);
    Some(frame)
}

/// `msg` with its TCP length prefix.
pub(super) fn framed(msg: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(2 + msg.len());
    v.extend_from_slice(&(msg.len().min(usize::from(u16::MAX)) as u16).to_be_bytes());
    v.extend_from_slice(&msg[..msg.len().min(usize::from(u16::MAX))]);
    v
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A query for `name` of type `qtype`, as a stub resolver sends it.
    pub(crate) fn query(id: u16, name: &str, qtype: u16, edns: bool) -> Vec<u8> {
        let mut m = Vec::new();
        m.extend_from_slice(&id.to_be_bytes());
        m.extend_from_slice(&0x0100u16.to_be_bytes()); // RD
        m.extend_from_slice(&[0, 1, 0, 0, 0, 0, 0, u8::from(edns)]);
        for label in name.split('.').filter(|l| !l.is_empty()) {
            m.push(label.len() as u8);
            m.extend_from_slice(label.as_bytes());
        }
        m.push(0);
        m.extend_from_slice(&qtype.to_be_bytes());
        m.extend_from_slice(&CLASS_IN.to_be_bytes());
        if edns {
            m.extend_from_slice(&[0, 0, 41, 0x10, 0, 0, 0, 0, 0, 0, 0]);
        }
        m
    }

    /// The rcode and answer addresses of response `m`.
    pub(crate) fn rcode_and_addrs(m: &[u8]) -> (u8, Vec<IpAddr>) {
        let a = parse_answer(m).expect("an answer");
        ((m[3] & 0xf), a.addrs)
    }

    /// An answer to an `HTTPS` query `id` for `name`: one record of
    /// `priority` for `target` (`""` for `.`) with `hints` (as `ipv4hint`
    /// and `ipv6hint`), and a TTL of `ttl`.
    pub(crate) fn https_answer(
        id: u16,
        name: &str,
        priority: u16,
        target: &str,
        hints: &[IpAddr],
        ttl: u32,
    ) -> Vec<u8> {
        let q = parse_query(&query(id, name, TYPE_HTTPS, false)).unwrap();
        let mut m = build(&q, NOERROR, &[], 65535);
        m[7] = 1;
        let mut data = priority.to_be_bytes().to_vec();
        for label in target.split('.').filter(|l| !l.is_empty()) {
            data.push(label.len() as u8);
            data.extend_from_slice(label.as_bytes());
        }
        data.push(0);
        data.extend_from_slice(&[0, 1, 0, 3, 2, b'h', b'2']); // alpn=h2
        for (key, v6) in [(KEY_IPV4HINT, false), (KEY_IPV6HINT, true)] {
            let v: Vec<u8> = hints
                .iter()
                .filter(|a| a.is_ipv6() == v6)
                .flat_map(|a| match a {
                    IpAddr::V4(a) => a.octets().to_vec(),
                    IpAddr::V6(a) => a.octets().to_vec(),
                })
                .collect();
            if !v.is_empty() {
                data.extend_from_slice(&key.to_be_bytes());
                data.extend_from_slice(&(v.len() as u16).to_be_bytes());
                data.extend_from_slice(&v);
            }
        }
        m.extend_from_slice(&[0xc0, 12]);
        m.extend_from_slice(&TYPE_HTTPS.to_be_bytes());
        m.extend_from_slice(&CLASS_IN.to_be_bytes());
        m.extend_from_slice(&ttl.to_be_bytes());
        m.extend_from_slice(&(data.len() as u16).to_be_bytes());
        m.extend_from_slice(&data);
        m
    }

    #[test]
    fn https_records_give_their_hints_and_target() {
        let hints: Vec<IpAddr> = vec!["192.0.2.1".parse().unwrap(), "2001:db8::2".parse().unwrap()];
        let m = https_answer(3, "svc.test", 1, "", &hints, 300);
        let a = parse_answer(&m).unwrap();
        assert_eq!((a.name.as_str(), a.qtype), ("svc.test", TYPE_HTTPS));
        assert!(a.addrs.is_empty() && a.ttl == 0);
        assert_eq!(
            a.services,
            vec![Service {
                alias: false,
                target: String::new(),
                hints: hints.clone(),
                ttl: 300
            }]
        );
        // AliasMode: a target, no hints.
        let m = https_answer(3, "svc.test", 0, "Other.Test", &[], 60);
        let s = &parse_answer(&m).unwrap().services[0];
        assert!(s.alias && s.target == "other.test" && s.hints.is_empty());
        // A malformed hint drops the record, not the answer; a cut answer
        // doesn't parse.
        let mut m = https_answer(3, "svc.test", 1, "", &hints[..1], 60);
        let n = m.len();
        m[n - 5] = 3; // ipv4hint's length: 3
        assert_eq!(parse_answer(&m).unwrap().services, Vec::new());
        let m = https_answer(3, "svc.test", 1, "", &hints, 60);
        for cut in 0..m.len() {
            assert!(parse_answer(&m[..cut]).is_none(), "cut at {cut}");
        }
    }

    #[test]
    fn an_answer_has_its_smallest_address_ttl() {
        let q = parse_query(&query(1, "t.test", A, false)).unwrap();
        let mut m = build(
            &q,
            NOERROR,
            &["1.1.1.1".parse().unwrap(), "1.1.1.2".parse().unwrap()],
            512,
        );
        // The second record's TTL: 7.
        let n = m.len();
        m[n - 10..n - 6].copy_from_slice(&7u32.to_be_bytes());
        let a = parse_answer(&m).unwrap();
        assert_eq!((a.addrs.len(), a.ttl), (2, 7));
    }

    #[test]
    fn a_query_parses_and_its_answer_carries_the_asked_addresses() {
        let m = query(0x1234, "Example.COM", A, false);
        let q = parse_query(&m).unwrap();
        assert_eq!((q.id, q.name.as_str(), q.qtype), (0x1234, "example.com", A));
        assert!(q.rd && !q.edns);
        assert_eq!(q.udp_size, UDP_PLAIN);
        let addrs: Vec<IpAddr> = vec!["1.2.3.4".parse().unwrap(), "2001:db8::1".parse().unwrap()];
        let r = answer(&q, Resolution::Addresses(addrs.clone()), UDP_PLAIN).unwrap();
        assert_eq!(&r[..2], &[0x12, 0x34]);
        assert_eq!(r[2] & 0x80, 0x80, "QR");
        let a = parse_answer(&r).unwrap();
        assert_eq!(a.name, "example.com");
        assert_eq!(a.addrs, vec![addrs[0]], "only the A record for an A query");
        let q6 = parse_query(&query(1, "example.com", AAAA, true)).unwrap();
        assert!(q6.edns);
        assert_eq!(q6.udp_size, 1232, "clamped to what we offer");
        let r = answer(&q6, Resolution::Addresses(addrs.clone()), q6.udp_size).unwrap();
        assert_eq!(rcode_and_addrs(&r), (NOERROR, vec![addrs[1]]));
        assert_eq!(u16_at(&r, 10), Some(1), "an OPT answers an OPT");
        // Another type: an empty NOERROR.
        let qh = parse_query(&query(1, "example.com", 65, false)).unwrap();
        let r = answer(&qh, Resolution::Addresses(addrs), UDP_PLAIN).unwrap();
        assert_eq!(rcode_and_addrs(&r), (NOERROR, Vec::new()));
    }

    #[test]
    fn refusals_and_raw_answers() {
        let q = parse_query(&query(7, "x.test", A, false)).unwrap();
        assert!(answer(&q, Resolution::Pass, 512).is_none());
        let r = answer(&q, Resolution::NxDomain, 512).unwrap();
        assert_eq!(rcode_and_addrs(&r).0, NXDOMAIN);
        let r = answer(&q, Resolution::Refused, 512).unwrap();
        assert_eq!(rcode_and_addrs(&r).0, REFUSED);
        let r = answer(&q, Resolution::Response(vec![1, 2, 3]), 512).unwrap();
        assert_eq!(rcode_and_addrs(&r).0, SERVFAIL);
        let mut raw = build(&q, NOERROR, &["9.9.9.9".parse().unwrap()], 512);
        raw[0] = 0xff;
        let r = answer(&q, Resolution::Response(raw), 512).unwrap();
        assert_eq!(&r[..2], &[0, 7], "the query's ID");
    }

    #[test]
    fn an_answer_too_big_for_udp_is_truncated() {
        let q = parse_query(&query(1, "big.test", A, false)).unwrap();
        let addrs: Vec<IpAddr> = (0..40u8).map(|i| IpAddr::from([1, 1, 1, i])).collect();
        let r = answer(&q, Resolution::Addresses(addrs.clone()), UDP_PLAIN).unwrap();
        assert!(r.len() <= UDP_PLAIN);
        assert_eq!(r[2] & 0x02, 0x02, "TC");
        assert_eq!(rcode_and_addrs(&r).1, Vec::<IpAddr>::new());
        let r = answer(&q, Resolution::Addresses(addrs), 65535).unwrap();
        assert_eq!(rcode_and_addrs(&r).1.len(), 40);
    }

    #[test]
    fn odd_names_are_escaped() {
        let mut m = query(1, "a.b", A, false);
        m[13] = b'.'; // "a" becomes "."
        m[15] = 0x80;
        assert_eq!(parse_query(&m).unwrap().name, "\\046.\\128");
        assert_eq!(parse_query(&query(1, "", A, false)).unwrap().name, "");
    }

    #[test]
    fn malformed_queries_are_not_queries() {
        let good = query(1, "example.com", A, false);
        for cut in 0..good.len() {
            assert!(parse_query(&good[..cut]).is_none(), "cut at {cut}");
        }
        let mut resp = good.clone();
        resp[2] |= 0x80;
        assert!(parse_query(&resp).is_none(), "a response");
        let mut two = good.clone();
        two[5] = 2;
        assert!(parse_query(&two).is_none(), "two questions");
        let mut ptr = good.clone();
        ptr[12] = 0xc0;
        assert!(parse_query(&ptr).is_none(), "a pointer in a query");
        let mut opcode = good.clone();
        opcode[2] |= 0x28;
        assert!(parse_query(&opcode).is_none(), "not a QUERY");
        let mut long = vec![0u8; 12];
        long[5] = 1;
        for _ in 0..5 {
            long.push(63);
            long.extend_from_slice(&[b'a'; 63]);
        }
        long.extend_from_slice(&[0, 0, 1, 0, 1]);
        assert!(parse_query(&long).is_none(), "a name over 255 bytes");
        // Junk of every length never panics.
        let mut x = 0x2545_f491u32;
        for len in 0..200 {
            let junk: Vec<u8> = (0..len)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    x as u8
                })
                .collect();
            let _ = parse_query(&junk);
            let _ = parse_answer(&junk);
        }
    }

    #[test]
    fn a_resolver_answer_gives_its_addresses_through_a_cname() {
        // example.com CNAME edge.test; edge.test A 5.6.7.8 (compressed names).
        let q = parse_query(&query(9, "example.com", A, false)).unwrap();
        let mut m = build(&q, NOERROR, &[], 512);
        m[7] = 2;
        // CNAME: name -> pointer to the question, rdata "edge" + pointer
        // to "test"? keep it simple: a full name.
        let cname_at = m.len();
        m.extend_from_slice(&[0xc0, 12, 0, 5, 0, 1, 0, 0, 0, 60, 0, 11]);
        m.extend_from_slice(&[4, b'e', b'd', b'g', b'e', 4, b't', b'e', b's', b't', 0]);
        m.extend_from_slice(&[0xc0, (cname_at + 12) as u8, 0, 1, 0, 1, 0, 0, 0, 60, 0, 4]);
        m.extend_from_slice(&[5, 6, 7, 8]);
        let a = parse_answer(&m).unwrap();
        assert_eq!((a.id, a.name.as_str(), a.qtype), (9, "example.com", A));
        assert_eq!(a.addrs, vec![IpAddr::from([5, 6, 7, 8])]);
        for cut in 0..m.len() {
            if let Some(a) = parse_answer(&m[..cut]) {
                panic!("a cut answer parsed: {a:?}");
            }
        }
    }

    #[test]
    fn a_query_is_rebuilt_from_its_question_alone() {
        // Trailing bytes, an OPT carrying options and a big size, odd flags.
        let mut m = query(0x4242, "Mixed.Case.test", A, true);
        m[3] |= 0x30; // AD and CD
        let opt = m.len() - 11;
        m[opt + 3..opt + 5].copy_from_slice(&4096u16.to_be_bytes());
        m[opt + 7] = 0x80; // DO
        m[opt + 9..opt + 11].copy_from_slice(&8u16.to_be_bytes());
        m.extend_from_slice(&[0, 10, 0, 4, 1, 2, 3, 4]); // a cookie-ish option
        m.extend_from_slice(b"smuggled payload");
        let q = parse_query(&m).unwrap();
        let w = wire(&q);
        assert!(!w.windows(8).any(|x| x == b"smuggled"));
        assert_eq!(
            w.len(),
            HEADER + q.question.len() + 11,
            "header, question, a bare OPT"
        );
        let again = parse_query(&w).unwrap();
        assert_eq!(again.name, "mixed.case.test");
        assert_eq!(again.question, q.question, "the question as asked");
        assert!(again.rd && again.cd && again.edns);
        assert_eq!(again.opt_flags, OPT_DO);
        assert_eq!(again.udp_size, 1232);
        assert_eq!(u16_at(&w, 2), Some(0x0110), "RD and CD only");
        // No OPT in, none out.
        let q = parse_query(&query(1, "a.test", A, false)).unwrap();
        let w = wire(&q);
        assert_eq!(w, query(1, "a.test", A, false));
    }

    #[test]
    fn tcp_frames() {
        let mut buf = framed(b"hello");
        buf.extend_from_slice(&framed(b"wo"));
        buf.extend_from_slice(&[0, 9, 1]);
        assert_eq!(take_frame(&mut buf).unwrap(), b"hello");
        assert_eq!(take_frame(&mut buf).unwrap(), b"wo");
        assert!(take_frame(&mut buf).is_none());
        assert_eq!(buf, [0, 9, 1]);
    }
}
