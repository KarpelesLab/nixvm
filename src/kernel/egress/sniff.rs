//! The host name a TCP connection's first bytes ask for: a TLS ClientHello's
//! server name (RFC 6066), or an HTTP/1.x request's `Host`. Strict: whatever
//! a server might read differently from us (a second name, a header folded
//! over two lines) is refused outright, and an encrypted ClientHello is "no
//! name".

/// What the first bytes of a connection say about the name it's for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Sniff {
    /// Not enough yet to tell.
    NeedMore,
    /// It asks for this host name (lower-case, no trailing dot).
    Name(String),
    /// Something else: another protocol, a ClientHello without a server
    /// name (or with an encrypted one), a request without a `Host`.
    NoName,
    /// A TLS ClientHello or HTTP/1.x request, but one malformed or ambiguous
    /// (two names, a bare LF, two body lengths, ...), or too long to read:
    /// what a server makes of it can't be told, so it never goes, not even
    /// to an address let through for naming no host.
    Refuse,
}

/// How much of a connection's start [`sniff`] may need: past this, a
/// connection whose name can't be told yet has none.
pub(super) const LIMIT: usize = 16 * 1024;

/// What `buf`, the first bytes the guest sent on a connection, asks for.
pub(super) fn sniff(buf: &[u8]) -> Sniff {
    let s = match buf.first() {
        None => Sniff::NeedMore,
        Some(0x16) => tls(buf),
        Some(b'A'..=b'Z') => http(buf),
        Some(_) => Sniff::NoName,
    };
    // Only TLS or HTTP can still want more: one too long to read is refused.
    if s == Sniff::NeedMore && buf.len() >= LIMIT {
        return Sniff::Refuse;
    }
    s
}

/// A host name as a client sends it: letters, digits, `-` and `_` in
/// non-empty labels, at most 253 bytes; lower-cased, a trailing dot dropped.
pub(super) fn host_name(s: &[u8]) -> Option<String> {
    let s = s.strip_suffix(b".").unwrap_or(s);
    if s.is_empty() || s.len() > 253 {
        return None;
    }
    for label in s.split(|&b| b == b'.') {
        if label.is_empty()
            || label.len() > 63
            || !label
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_')
        {
            return None;
        }
    }
    Some(String::from_utf8_lossy(s).to_ascii_lowercase())
}

/// A TLS record header's size.
const RECORD_HEADER: usize = 5;

/// The ClientHello's server name, from handshake records at the start of
/// `buf`. The ClientHello may span records (and the records arrive in any
/// pieces). Bytes that don't start as a TLS 1.x record are another protocol:
/// no name; anything else before the ClientHello ends that isn't a handshake
/// record, or a ClientHello malformed, is refused.
fn tls(buf: &[u8]) -> Sniff {
    let mut hs: Vec<u8> = Vec::new();
    let mut at = 0;
    loop {
        let Some(header) = buf.get(at..at + RECORD_HEADER) else {
            return Sniff::NeedMore;
        };
        let len = usize::from(u16::from_be_bytes([header[3], header[4]]));
        if at == 0 && header[1] != 3 {
            return Sniff::NoName; // not TLS 1.x at all
        }
        // A handshake record, TLS 1.x, a length a record may have.
        if header[0] != 0x16 || header[1] != 3 || len == 0 || len > 16384 {
            return Sniff::Refuse;
        }
        let Some(body) = buf.get(at + RECORD_HEADER..at + RECORD_HEADER + len) else {
            return Sniff::NeedMore;
        };
        hs.extend_from_slice(body);
        at += RECORD_HEADER + len;
        if hs.len() >= 4 {
            if hs[0] != 1 {
                return Sniff::Refuse; // not a ClientHello
            }
            let hlen = usize::from(hs[1]) << 16 | usize::from(hs[2]) << 8 | usize::from(hs[3]);
            if hlen > LIMIT {
                return Sniff::Refuse;
            }
            if let Some(body) = hs.get(4..4 + hlen) {
                // Anything after the ClientHello in its records is refused.
                if hs.len() != 4 + hlen {
                    return Sniff::Refuse;
                }
                return client_hello(body).unwrap_or(Sniff::Refuse);
            }
        }
    }
}

/// A cursor over a ClientHello's fields.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<usize> {
        self.take(1).map(|b| usize::from(b[0]))
    }
    fn u16(&mut self) -> Option<usize> {
        self.take(2)
            .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
    }
    /// A field prefixed by its length in one byte or two.
    fn vec8(&mut self) -> Option<&'a [u8]> {
        let n = self.u8()?;
        self.take(n)
    }
    fn vec16(&mut self) -> Option<&'a [u8]> {
        let n = self.u16()?;
        self.take(n)
    }
}

/// The `server_name` extension's encrypted ClientHello (ECH) cousin: a hello
/// carrying one names its real server inside the encryption.
const EXT_ECH: usize = 0xfe0d;

/// The host name a ClientHello `body` names in its one `server_name`
/// extension: [`Sniff::NoName`] without one or with ECH, `None` with two or
/// anything malformed.
fn client_hello(body: &[u8]) -> Option<Sniff> {
    let mut r = Reader(body);
    r.take(2 + 32)?; // legacy version, random
    let sid = r.vec8()?;
    if sid.len() > 32 {
        return None;
    }
    let suites = r.vec16()?;
    if suites.is_empty() || suites.len() % 2 != 0 {
        return None;
    }
    r.vec8()?; // compression methods
    let mut exts = Reader(r.vec16()?);
    if !r.0.is_empty() {
        return None;
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut name = None;
    let mut ech = false;
    while !exts.0.is_empty() {
        let ty = exts.u16()?;
        let data = exts.vec16()?;
        if !seen.insert(ty) {
            return None; // a repeated extension is malformed
        }
        ech |= ty == EXT_ECH;
        if ty == 0 {
            let mut list = Reader(data);
            let mut entries = Reader(list.vec16()?);
            if !list.0.is_empty() {
                return None;
            }
            // Exactly one entry, a host name.
            if entries.u8()? != 0 {
                return None;
            }
            let host = entries.vec16()?;
            if !entries.0.is_empty() {
                return None;
            }
            name = Some(host_name(host)?);
        }
    }
    // ECH hides the real name: the one in the clear is only its front.
    Some(match name {
        Some(name) if !ech => Sniff::Name(name),
        _ => Sniff::NoName,
    })
}

/// The `Host` an HTTP/1.x request at the start of `buf` asks for: its one
/// `Host` header, which an absolute-form target's authority must agree with.
fn http(buf: &[u8]) -> Sniff {
    let Some(end) = find(buf, b"\r\n\r\n") else {
        // Not done yet: still a request, or no longer one?
        let line = buf.split(|&b| b == b' ').next().unwrap_or(buf);
        let method_ok = line.len() < 32 && line.iter().all(u8::is_ascii_uppercase);
        return if method_ok && buf.len() < LIMIT {
            Sniff::NeedMore
        } else if http_like(buf) {
            Sniff::Refuse // a request too long to read
        } else {
            Sniff::NoName
        };
    };
    match http_head(&buf[..end]) {
        Some(Head {
            host: Some(name), ..
        }) => Sniff::Name(name),
        None if http_like(buf) && !buf.starts_with(H2_PREFACE) => Sniff::Refuse,
        _ => Sniff::NoName,
    }
}

/// How HTTP/2 with prior knowledge starts (RFC 9113 section 3.4): another
/// protocol, whose host is in compressed headers.
const H2_PREFACE: &[u8] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";

/// Whether `buf` starts with what reads as an HTTP request line: an
/// `HTTP/` version on its first line, however that line ends.
pub(super) fn http_like(buf: &[u8]) -> bool {
    let line = buf
        .split(|&b| b == b'\r' || b == b'\n')
        .next()
        .unwrap_or(buf);
    find(line, b" HTTP/").is_some()
}

pub(super) fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// How a request's body is delimited (RFC 9112 section 6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Body {
    /// `Content-Length` bytes (none without either header).
    Length(u64),
    /// `Transfer-Encoding: chunked`.
    Chunked,
}

/// What an HTTP/1.x request head says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Head {
    /// The host it asks for: its `Host`, or an absolute-form target's.
    pub host: Option<String>,
    /// How its body ends.
    pub body: Body,
    /// It asks to switch protocols (`Upgrade` with `Connection: upgrade`):
    /// what follows may be anything.
    pub upgrade: bool,
}

/// A request head (`head`, without the blank line ending it), read strictly:
/// `None` for anything a server might read differently from us — a bare CR
/// or LF, a folded line, two `Host`s, a body delimited two ways or oddly,
/// `CONNECT`, a version other than 1.0 or 1.1.
pub(super) fn http_head(head: &[u8]) -> Option<Head> {
    // Lines end in CRLF; a bare CR or LF is read differently by servers.
    let mut lines = CrLf(head);
    let request = lines.next()?;
    if request.contains(&b'\r') || request.contains(&b'\n') {
        return None;
    }
    let mut parts = request.split(|&b| b == b' ');
    let (method, target, version) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some()
        || method.is_empty()
        || !method.iter().all(u8::is_ascii_uppercase)
        || method == b"CONNECT"
        || !(version == b"HTTP/1.1" || version == b"HTTP/1.0")
    {
        return None;
    }
    let mut host: Option<String> = None;
    let mut length: Option<u64> = None;
    let mut chunked = false;
    let mut upgrade = false;
    let mut connection_upgrade = false;
    for line in lines {
        let (field, value) = field_line(line)?;
        if field.eq_ignore_ascii_case(b"host") {
            if host.is_some() {
                return None; // two Hosts
            }
            host = Some(authority_host(value)?);
        } else if field.eq_ignore_ascii_case(b"content-length") {
            // One, all digits: a list or a repeat may be read either way.
            if length.is_some()
                || value.is_empty()
                || value.len() > 18
                || !value.iter().all(u8::is_ascii_digit)
            {
                return None;
            }
            length = Some(std::str::from_utf8(value).ok()?.parse().ok()?);
        } else if field.eq_ignore_ascii_case(b"transfer-encoding") {
            // Only plain `chunked`, once, and not in HTTP/1.0.
            if chunked || !value.eq_ignore_ascii_case(b"chunked") || version == b"HTTP/1.0" {
                return None;
            }
            chunked = true;
        } else if field.eq_ignore_ascii_case(b"upgrade") {
            upgrade = true;
        } else if field.eq_ignore_ascii_case(b"connection") {
            connection_upgrade |= value
                .split(|&b| b == b',')
                .any(|t| t.trim_ascii().eq_ignore_ascii_case(b"upgrade"));
        }
    }
    let body = match (length, chunked) {
        (Some(_), true) => return None, // both: a classic smuggling vector
        (Some(n), false) => Body::Length(n),
        (None, true) => Body::Chunked,
        (None, false) => Body::Length(0),
    };
    let upgrade = upgrade && connection_upgrade;
    // An absolute-form target names the host itself, before any `Host`.
    let lower = target.to_ascii_lowercase();
    let rest = lower
        .strip_prefix(b"http://")
        .or_else(|| lower.strip_prefix(b"https://"));
    let host = if let Some(rest) = rest {
        let authority = rest.split(|&b| b == b'/' || b == b'?').next()?;
        let named = authority_host(authority)?;
        if host.as_ref().is_some_and(|h| *h != named) {
            return None;
        }
        Some(named)
    } else if target.first() == Some(&b'/') || target == b"*" {
        host
    } else {
        return None;
    };
    Some(Head {
        host,
        body,
        upgrade,
    })
}

/// A header (or trailer) line as its field name and trimmed value; `None`
/// if it isn't one, or is folded onto the line before.
pub(super) fn field_line(line: &[u8]) -> Option<(&[u8], &[u8])> {
    if line.contains(&b'\r') || line.contains(&b'\n') {
        return None;
    }
    // A folded line continues a header: ambiguous.
    if line.first().is_some_and(|b| *b == b' ' || *b == b'\t') {
        return None;
    }
    let colon = line.iter().position(|&b| b == b':')?;
    let (field, value) = (&line[..colon], &line[colon + 1..]);
    if field.is_empty()
        || !field
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(b))
    {
        return None;
    }
    Some((field, value.trim_ascii()))
}

/// The lines of a request head, split at each CRLF.
struct CrLf<'a>(&'a [u8]);

impl<'a> Iterator for CrLf<'a> {
    type Item = &'a [u8];
    fn next(&mut self) -> Option<&'a [u8]> {
        if self.0.is_empty() {
            return None;
        }
        match find(self.0, b"\r\n") {
            Some(i) => {
                let line = &self.0[..i];
                self.0 = &self.0[i + 2..];
                Some(line)
            }
            None => Some(std::mem::take(&mut self.0)),
        }
    }
}

/// The host name in an authority (`host[:port]`); `None` for an address
/// literal in brackets, userinfo or a malformed one.
fn authority_host(a: &[u8]) -> Option<String> {
    if a.contains(&b'@') || a.first() == Some(&b'[') {
        return None;
    }
    let host = match a.iter().rposition(|&b| b == b':') {
        Some(i) => {
            let port = &a[i + 1..];
            if port.is_empty() || port.len() > 5 || !port.iter().all(u8::is_ascii_digit) {
                return None;
            }
            &a[..i]
        }
        None => a,
    };
    host_name(host)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A ClientHello with the given extensions, as one handshake message.
    fn hello_with(exts: &[(u16, Vec<u8>)]) -> Vec<u8> {
        let mut body = vec![3, 3];
        body.extend_from_slice(&[7u8; 32]);
        body.push(32);
        body.extend_from_slice(&[9u8; 32]);
        body.extend_from_slice(&[0, 4, 0x13, 0x01, 0x13, 0x02]);
        body.extend_from_slice(&[1, 0]);
        let mut e = Vec::new();
        for (ty, data) in exts {
            e.extend_from_slice(&ty.to_be_bytes());
            e.extend_from_slice(&(data.len() as u16).to_be_bytes());
            e.extend_from_slice(data);
        }
        body.extend_from_slice(&(e.len() as u16).to_be_bytes());
        body.extend_from_slice(&e);
        let mut hs = vec![1];
        hs.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
        hs.extend_from_slice(&body);
        hs
    }

    fn sni_ext(name: &str) -> (u16, Vec<u8>) {
        let mut entry = vec![0];
        entry.extend_from_slice(&(name.len() as u16).to_be_bytes());
        entry.extend_from_slice(name.as_bytes());
        let mut d = (entry.len() as u16).to_be_bytes().to_vec();
        d.extend_from_slice(&entry);
        (0, d)
    }

    /// `hs` in TLS records of at most `max` bytes each.
    fn records(hs: &[u8], max: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in hs.chunks(max) {
            out.extend_from_slice(&[0x16, 3, 1]);
            out.extend_from_slice(&(chunk.len() as u16).to_be_bytes());
            out.extend_from_slice(chunk);
        }
        out
    }

    /// A ClientHello for `name`, in one record, padded (as browsers do) and
    /// with a key share, as a real one would be.
    pub(crate) fn client_hello_for(name: &str) -> Vec<u8> {
        records(
            &hello_with(&[(10, vec![0, 2, 0, 29]), sni_ext(name), (21, vec![0; 300])]),
            16384,
        )
    }

    #[test]
    fn the_server_name_of_a_client_hello() {
        let m = client_hello_for("Example.COM.");
        assert_eq!(sniff(&m), Sniff::Name("example.com".into()));
        // Every prefix is "more, please"; never a wrong answer.
        for cut in 0..m.len() {
            assert_eq!(sniff(&m[..cut]), Sniff::NeedMore, "cut at {cut}");
        }
    }

    #[test]
    fn a_client_hello_across_records() {
        let hs = hello_with(&[sni_ext("split.example"), (21, vec![0; 100])]);
        for max in [1, 3, 4, 5, 17, 64] {
            let m = records(&hs, max);
            assert_eq!(sniff(&m), Sniff::Name("split.example".into()), "{max}");
            for cut in 0..m.len() {
                assert_eq!(sniff(&m[..cut]), Sniff::NeedMore, "{max} cut at {cut}");
            }
        }
        // Something other than a handshake record between them: no name.
        let m = records(&hs, 64);
        let mut odd = m[..69].to_vec();
        odd.extend_from_slice(&[0x15, 3, 3, 0, 2, 2, 40]);
        odd.extend_from_slice(&m[69..]);
        assert_eq!(sniff(&odd), Sniff::Refuse);
        // One in records so small its start fills the limit: refused.
        let big = hello_with(&[sni_ext("split.example"), (21, vec![0; 3000])]);
        let tiny = records(&big, 1);
        assert_eq!(sniff(&tiny[..LIMIT - 1]), Sniff::NeedMore);
        assert_eq!(sniff(&tiny[..LIMIT]), Sniff::Refuse);
    }

    #[test]
    fn client_hellos_without_one_clear_name() {
        let one = |exts: &[(u16, Vec<u8>)]| sniff(&records(&hello_with(exts), 16384));
        assert_eq!(one(&[]), Sniff::NoName, "no SNI");
        assert_eq!(one(&[(10, vec![0, 2, 0, 29])]), Sniff::NoName, "no SNI");
        assert_eq!(
            one(&[sni_ext("a.example"), sni_ext("b.example")]),
            Sniff::Refuse,
            "two"
        );
        assert_eq!(
            one(&[sni_ext("public.example"), (0xfe0d, vec![0; 40])]),
            Sniff::NoName,
            "ECH"
        );
        assert_eq!(one(&[sni_ext("bad name")]), Sniff::Refuse);
        assert_eq!(one(&[sni_ext("")]), Sniff::Refuse);
        // Two names in one extension.
        let (_, mut d) = sni_ext("a.example");
        let extra = [0, 0, 1, b'b'];
        d.extend_from_slice(&extra);
        let n = (d.len() - 2) as u16;
        d[..2].copy_from_slice(&n.to_be_bytes());
        assert_eq!(one(&[(0, d)]), Sniff::Refuse);
        // Not a ClientHello; a record too long or empty: refused. Not TLS
        // 1.x: another protocol.
        assert_eq!(sniff(&[0x16, 3, 1, 0, 4, 2, 0, 0, 0]), Sniff::Refuse);
        assert_eq!(sniff(&[0x16, 3, 1, 0x40, 1]), Sniff::Refuse);
        assert_eq!(sniff(&[0x16, 3, 1, 0, 0]), Sniff::Refuse);
        assert_eq!(sniff(&[0x16, 2, 0, 0, 1, 1]), Sniff::NoName);
        // Trailing bytes inside the hello's own message.
        let mut hs = hello_with(&[sni_ext("a.example")]);
        hs.push(0);
        let len = (hs.len() - 4) as u32;
        hs[1..4].copy_from_slice(&len.to_be_bytes()[1..]);
        assert_eq!(sniff(&records(&hs, 16384)), Sniff::Refuse);
        // Bytes after the hello in its record.
        let mut m = client_hello_for("a.example");
        m.push(0);
        let n = u16::from_be_bytes([m[3], m[4]]) + 1;
        m[3..5].copy_from_slice(&n.to_be_bytes());
        assert_eq!(sniff(&m), Sniff::Refuse);
        // Junk never panics.
        let mut x = 0x9e37_79b9u32;
        let base = client_hello_for("fuzz.example");
        for i in 0..2000 {
            let mut m = base.clone();
            for _ in 0..3 {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let at = (x as usize) % m.len();
                m[at] = (x >> 24) as u8;
            }
            m.truncate(m.len() - i % 7);
            let _ = sniff(&m);
        }
    }

    #[test]
    fn the_host_of_an_http_request() {
        let req = b"GET / HTTP/1.1\r\nUser-Agent: x\r\nhOsT: Example.com:8080\r\n\r\n";
        assert_eq!(sniff(req), Sniff::Name("example.com".into()));
        for cut in 0..req.len() {
            assert_eq!(sniff(&req[..cut]), Sniff::NeedMore, "cut at {cut}");
        }
        assert_eq!(
            sniff(b"POST /x HTTP/1.0\r\nHost: a.example\r\n\r\nbody"),
            Sniff::Name("a.example".into())
        );
        // Absolute form: it names the host, and a Host must agree.
        assert_eq!(
            sniff(b"GET http://a.example/x HTTP/1.1\r\n\r\n"),
            Sniff::Name("a.example".into())
        );
        assert_eq!(
            sniff(b"GET http://a.example/x HTTP/1.1\r\nHost: a.example\r\n\r\n"),
            Sniff::Name("a.example".into())
        );
        for bad in [
            &b"GET http://other.example/ HTTP/1.1\r\nHost: a.example\r\n\r\n"[..],
            b"GET / HTTP/1.1\r\nHost: a.example\r\nHost: b.example\r\n\r\n",
            b"GET / HTTP/1.1\r\nX: y\r\n Host: b.example\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost : a.example\r\n\r\n",
            b"GET / HTTP/2.0\r\nHost: a.example\r\n\r\n",
            b"CONNECT a.example:443 HTTP/1.1\r\nHost: a.example:443\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost: [::1]:80\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost: u@a.example\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost: a.example:\r\n\r\n",
            b"GET / HTTP/1.1\nHost: a.example\r\n\r\n",
            b"GET / HTTP/1.1 \r\nHost: a.example\r\n\r\n",
            // A body delimited ambiguously.
            b"POST / HTTP/1.1\r\nHost: a.example\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: a.example\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: a.example\r\nTransfer-Encoding: identity\r\n\r\n",
        ] {
            assert_eq!(
                sniff(bad),
                Sniff::Refuse,
                "{}",
                String::from_utf8_lossy(bad)
            );
        }
        // Well formed but naming no host; HTTP/2's preface: no name.
        assert_eq!(sniff(b"GET / HTTP/1.1\r\n\r\n"), Sniff::NoName);
        assert_eq!(sniff(H2_PREFACE), Sniff::NoName);
    }

    #[test]
    fn other_protocols_have_no_name() {
        assert_eq!(sniff(b"SSH-2.0-OpenSSH_9.6\r\n"), Sniff::NoName);
        assert_eq!(sniff(b"\x00\x01binary"), Sniff::NoName);
        assert_eq!(sniff(b"hello"), Sniff::NoName);
        assert_eq!(sniff(b"GET"), Sniff::NeedMore);
        assert_eq!(sniff(b"HELLO there\r\n\r\n"), Sniff::NoName);
        // A request whose head never ends: refused.
        let mut big = b"GET / HTTP/1.1\r\n".to_vec();
        big.resize(LIMIT, b'a');
        assert_eq!(sniff(&big), Sniff::Refuse);
        // Uppercase that never becomes a request line: another protocol.
        let mut big = b"GET".to_vec();
        big.resize(LIMIT, b'A');
        assert_eq!(sniff(&big), Sniff::NoName);
    }
}
