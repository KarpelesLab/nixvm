//! Following a plain HTTP/1.x connection request by request, so that each
//! request's host is checked, not just the first one's: keep-alive and
//! pipelining send many requests down one connection.
//!
//! Each request head is held back until it is whole and its host is
//! allowed; then the head and its body (by `Content-Length`, or chunk by
//! chunk) go through as they come, and the next head is held. The state is
//! bounded: a head at most [`LIMIT`] bytes, a chunk-size or trailer line at
//! most [`LINE`]. Anything read differently by a server than here (see
//! [`sniff::http_head`]) fails closed. After a request asking to switch
//! protocols (`Upgrade`, as a WebSocket's does) what follows is another
//! protocol and goes through unparsed. `Expect: 100-continue` needs nothing
//! special: the head goes as soon as it is checked, and the body, whenever
//! the client sends it, is framed as it says.

use super::sniff::{self, Body, LIMIT, Sniff};

/// The longest chunk-size or trailer line read.
pub(super) const LINE: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum St {
    /// Between requests or inside a head (held in `buf`).
    Head,
    /// This many more bytes of a `Content-Length` body.
    Body(u64),
    /// A chunk-size line (held in `buf`).
    ChunkSize,
    /// This many more bytes of a chunk's data.
    ChunkData(u64),
    /// The CRLF after a chunk's data: how much of it was seen.
    ChunkEnd(u8),
    /// The trailer section (a line held in `buf`): its bytes so far.
    Trailer(usize),
    /// No longer HTTP (an upgrade, or let through nameless): not parsed.
    Through,
}

/// The guest's side of a plain HTTP/1.x connection (see the module docs).
#[derive(Debug)]
pub(super) struct Http1 {
    st: St,
    /// A head or line not yet whole: not sent.
    buf: Vec<u8>,
    /// How far into `buf` a head's end was looked for.
    scanned: usize,
}

/// A request the connection may not carry: it must be reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Refused;

impl Http1 {
    /// Preserve request boundaries across migration, including a checked
    /// request whose body hasn't finished yet. Never restart mid-body as
    /// a fresh request or switch a partially parsed request to passthrough.
    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    pub(super) fn snapshot(&self) -> (&'static str, u64, Vec<u8>) {
        let (phase, n) = match self.st {
            St::Head => ("head", 0),
            St::Body(n) => ("body", n),
            St::ChunkSize => ("chunk-size", 0),
            St::ChunkData(n) => ("chunk-data", n),
            St::ChunkEnd(n) => ("chunk-end", u64::from(n)),
            St::Trailer(n) => ("trailer", n as u64),
            St::Through => ("through", 0),
        };
        (phase, n, self.buf.clone())
    }

    #[cfg(any(feature = "tunnel", unix, nixvm_linux))]
    pub(super) fn restore(phase: &str, n: u64, buf: &[u8]) -> std::io::Result<Self> {
        let st = match phase {
            "head" if buf.len() < LIMIT && sniff::find(buf, b"\r\n\r\n").is_none() => St::Head,
            "body" if n > 0 => St::Body(n),
            "chunk-size" if buf.len() <= LINE => St::ChunkSize,
            "chunk-data" if n > 0 => St::ChunkData(n),
            "chunk-end" if n < 2 => St::ChunkEnd(n as u8),
            "trailer" if n <= LIMIT as u64 && buf.len() <= LINE => St::Trailer(n as usize),
            "through" => St::Through,
            _ => return Err(std::io::ErrorKind::InvalidData.into()),
        };
        Ok(Self {
            st,
            buf: buf.to_vec(),
            scanned: buf.len(),
        })
    }

    pub(super) fn new() -> Self {
        Self {
            st: St::Head,
            buf: Vec::new(),
            scanned: 0,
        }
    }

    /// Whether the connection is no longer HTTP: all of it may go through.
    pub(super) fn through(&self) -> bool {
        self.st == St::Through
    }

    /// The bytes held back, not yet sent.
    pub(super) fn held(&self) -> usize {
        self.buf.len()
    }

    /// Read `data`, the next bytes the guest sent, appending to `out` those
    /// that may go now. `check` decides on each request's host
    /// ([`Sniff::Name`], or [`Sniff::NoName`] for a well-formed request
    /// naming none): `true` lets it through (one naming none ends the
    /// parsing: what follows goes through unread). Anything else where a
    /// request should be (a malformed or over-long head, bytes that aren't
    /// a request) is refused: a server reads them as HTTP all the same.
    pub(super) fn feed(
        &mut self,
        data: &[u8],
        out: &mut Vec<u8>,
        mut check: impl FnMut(&Sniff) -> bool,
    ) -> Result<(), Refused> {
        let mut i = 0;
        while i < data.len() {
            let rest = &data[i..];
            match self.st {
                St::Through => {
                    out.extend_from_slice(rest);
                    return Ok(());
                }
                St::Body(n) | St::ChunkData(n) => {
                    let k = usize::try_from(n).unwrap_or(usize::MAX).min(rest.len());
                    out.extend_from_slice(&rest[..k]);
                    i += k;
                    let left = n - k as u64;
                    self.st = match (self.st, left) {
                        (St::Body(_), 0) => St::Head,
                        (St::Body(_), l) => St::Body(l),
                        (_, 0) => St::ChunkEnd(0),
                        (_, l) => St::ChunkData(l),
                    };
                }
                St::ChunkEnd(seen) => {
                    if rest[0] != b"\r\n"[usize::from(seen)] {
                        return Err(Refused);
                    }
                    out.push(rest[0]);
                    i += 1;
                    self.st = if seen == 1 {
                        St::ChunkSize
                    } else {
                        St::ChunkEnd(1)
                    };
                }
                St::ChunkSize | St::Trailer(_) => {
                    let Some(line) = self.line(data, &mut i)? else {
                        continue;
                    };
                    self.st = match self.st {
                        St::ChunkSize => match chunk_size(&line).ok_or(Refused)? {
                            0 => St::Trailer(0),
                            n => St::ChunkData(n),
                        },
                        St::Trailer(_) if line.is_empty() => St::Head,
                        St::Trailer(total) => {
                            sniff::field_line(&line).ok_or(Refused)?;
                            let total = total + line.len() + 2;
                            if total > LIMIT {
                                return Err(Refused);
                            }
                            St::Trailer(total)
                        }
                        _ => unreachable!(),
                    };
                    out.extend_from_slice(&line);
                    out.extend_from_slice(b"\r\n");
                }
                St::Head => {
                    // Empty lines before a request are ignored by servers.
                    if self.buf.is_empty() && (rest[0] == b'\r' || rest[0] == b'\n') {
                        out.push(rest[0]);
                        i += 1;
                        continue;
                    }
                    let room = LIMIT - self.buf.len();
                    let take = rest.len().min(room);
                    let old = self.buf.len();
                    self.buf.extend_from_slice(&rest[..take]);
                    let from = self.scanned.saturating_sub(3);
                    let end = sniff::find(&self.buf[from..], b"\r\n\r\n").map(|e| from + e);
                    let Some(end) = end else {
                        i += take;
                        self.scanned = self.buf.len();
                        let line = self.buf.split(|&b| b == b' ').next().unwrap_or(&[]);
                        let method_ok = line.len() < 32 && line.iter().all(u8::is_ascii_uppercase);
                        if !method_ok || self.buf.len() >= LIMIT {
                            // Not a request, or one too long to read.
                            return Err(Refused);
                        }
                        continue;
                    };
                    // The head is whole: what of `rest` it took.
                    self.buf.truncate(end + 4);
                    i += end + 4 - old;
                    self.scanned = 0;
                    self.head(end, out, &mut check)?;
                }
            }
        }
        Ok(())
    }

    /// Decide on the whole head in `buf` (`end` bytes, then the blank line).
    fn head(
        &mut self,
        end: usize,
        out: &mut Vec<u8>,
        check: &mut impl FnMut(&Sniff) -> bool,
    ) -> Result<(), Refused> {
        let Some(head) = sniff::http_head(&self.buf[..end]) else {
            return Err(Refused);
        };
        let Some(name) = head.host else {
            return self.nameless(out, check);
        };
        if !check(&Sniff::Name(name)) {
            return Err(Refused);
        }
        out.append(&mut self.buf);
        self.st = match head.body {
            _ if head.upgrade => St::Through,
            Body::Length(0) => St::Head,
            Body::Length(n) => St::Body(n),
            Body::Chunked => St::ChunkSize,
        };
        Ok(())
    }

    /// What's held names no host: through, unread, if `check` lets it.
    fn nameless(
        &mut self,
        out: &mut Vec<u8>,
        check: &mut impl FnMut(&Sniff) -> bool,
    ) -> Result<(), Refused> {
        if !check(&Sniff::NoName) {
            return Err(Refused);
        }
        out.append(&mut self.buf);
        self.scanned = 0;
        self.st = St::Through;
        Ok(())
    }

    /// Add bytes of `data` from `*i` to the line in `buf`; the line, without
    /// its CRLF, once whole. Strict: a bare CR or LF, or a line longer than
    /// [`LINE`], is refused.
    fn line(&mut self, data: &[u8], i: &mut usize) -> Result<Option<Vec<u8>>, Refused> {
        while let Some(&b) = data.get(*i) {
            *i += 1;
            let after_cr = self.buf.last() == Some(&b'\r');
            match b {
                b'\n' if after_cr => {
                    self.buf.pop();
                    return Ok(Some(std::mem::take(&mut self.buf)));
                }
                b'\n' => return Err(Refused),
                _ if after_cr => return Err(Refused),
                _ => {}
            }
            if self.buf.len() >= LINE {
                return Err(Refused);
            }
            self.buf.push(b);
        }
        Ok(None)
    }
}

/// A chunk-size line's size: hex digits, then optionally extensions after a
/// `;` (RFC 9112 section 7.1). `None` if malformed or too large.
fn chunk_size(line: &[u8]) -> Option<u64> {
    let digits = line.iter().take_while(|b| b.is_ascii_hexdigit()).count();
    if digits == 0 || digits > 15 {
        return None;
    }
    let rest = line[digits..].trim_ascii_start();
    if !(rest.is_empty() || rest[0] == b';')
        || rest.iter().any(|b| b.is_ascii_control() && *b != b'\t')
    {
        return None;
    }
    u64::from_str_radix(std::str::from_utf8(&line[..digits]).ok()?, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `chunks` with only `allowed` hosts allowed (and nameless
    /// requests if `nameless`): what went out, and whether it was refused.
    fn run(chunks: &[&[u8]], allowed: &[&str], nameless: bool) -> (Vec<u8>, bool, Vec<String>) {
        let mut p = Http1::new();
        let mut out = Vec::new();
        let mut asked = Vec::new();
        for c in chunks {
            let r = p.feed(c, &mut out, |s| match s {
                Sniff::Name(n) => {
                    asked.push(n.clone());
                    allowed.contains(&n.as_str())
                }
                _ => nameless,
            });
            if r.is_err() {
                return (out, true, asked);
            }
        }
        (out, false, asked)
    }

    /// The same, `whole` fed in every split into two, and byte by byte.
    fn every_split(whole: &[u8], allowed: &[&str]) -> (Vec<u8>, bool) {
        let (out, refused, _) = run(&[whole], allowed, false);
        for cut in 0..whole.len() {
            let r = run(&[&whole[..cut], &whole[cut..]], allowed, false);
            assert_eq!((&r.0, r.1), (&out, refused), "cut at {cut}");
        }
        let bytes: Vec<&[u8]> = whole.chunks(1).collect();
        let r = run(&bytes, allowed, false);
        assert_eq!((&r.0, r.1), (&out, refused), "byte by byte");
        (out, refused)
    }

    const A: &str = "a.example";

    #[test]
    fn keep_alive_requests_are_each_checked() {
        let one = b"GET /1 HTTP/1.1\r\nHost: a.example\r\n\r\n".to_vec();
        let mut two = one.clone();
        two.extend_from_slice(b"GET /2 HTTP/1.1\r\nHost: a.example\r\n\r\n");
        assert_eq!(every_split(&two, &[A]), (two.clone(), false));
        let mut bad = one.clone();
        bad.extend_from_slice(b"GET /2 HTTP/1.1\r\nHost: b.example\r\n\r\n");
        // Only the first request went out, never a byte of the second.
        assert_eq!(every_split(&bad, &[A]), (one.clone(), true));
        // Absolute form names the host too.
        let mut abs = one.clone();
        abs.extend_from_slice(b"GET http://b.example/ HTTP/1.1\r\n\r\n");
        assert_eq!(every_split(&abs, &[A]), (one.clone(), true));
        let mut abs = one.clone();
        abs.extend_from_slice(b"GET http://b.example/ HTTP/1.1\r\nHost: a.example\r\n\r\n");
        assert!(every_split(&abs, &[A]).1, "disagreeing");
        let mut abs = one.clone();
        abs.extend_from_slice(b"GET http://a.example:80/x HTTP/1.1\r\n\r\n");
        assert_eq!(every_split(&abs, &[A]), (abs.clone(), false));
        // Empty lines between requests are fine.
        let mut gap = one.clone();
        gap.extend_from_slice(b"\r\n");
        gap.extend_from_slice(&one);
        assert_eq!(every_split(&gap, &[A]), (gap.clone(), false));
    }

    #[test]
    fn bodies_by_length_are_skipped_whatever_they_hold() {
        let body = b"GET / HTTP/1.1\r\nHost: b.example\r\n\r\n";
        let mut m = format!(
            "POST /x HTTP/1.1\r\nHost: a.example\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        m.extend_from_slice(body);
        assert_eq!(every_split(&m, &[A]), (m.clone(), false));
        let ok_len = m.len();
        m.extend_from_slice(body);
        assert_eq!(every_split(&m, &[A]), (m[..ok_len].to_vec(), true));
    }

    #[test]
    fn chunked_bodies_are_followed() {
        let mut m =
            b"POST / HTTP/1.1\r\nHost: a.example\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        m.extend_from_slice(b"5;ext=1\r\nhello\r\n1A\r\n");
        m.extend_from_slice(&[b'x'; 26]);
        m.extend_from_slice(b"\r\n0\r\nX-Sum: 1\r\n\r\n");
        let ok = m.clone();
        m.extend_from_slice(b"GET / HTTP/1.1\r\nHost: a.example\r\n\r\n");
        assert_eq!(every_split(&m, &[A]), (m.clone(), false));
        let mut bad = ok.clone();
        bad.extend_from_slice(b"GET / HTTP/1.1\r\nHost: b.example\r\n\r\n");
        assert_eq!(every_split(&bad, &[A]), (ok.clone(), true));
        // A chunk smuggling a request in its data is just data.
        let mut m =
            b"POST / HTTP/1.1\r\nHost: a.example\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        let inner = b"GET / HTTP/1.1\r\nHost: b.example\r\n\r\n";
        m.extend_from_slice(format!("{:x}\r\n", inner.len()).as_bytes());
        m.extend_from_slice(inner);
        m.extend_from_slice(b"\r\n0\r\n\r\n");
        assert_eq!(every_split(&m, &[A]), (m.clone(), false));
        // Malformed framing is refused before it goes out.
        let head = b"POST / HTTP/1.1\r\nHost: a.example\r\nTransfer-Encoding: chunked\r\n\r\n";
        for bad in [
            &b"5\nhello\r\n0\r\n\r\n"[..],
            b"5\r\nhelloXX0\r\n\r\n",
            b"zz\r\n",
            b"-1\r\n",
            b"1000000000000000\r\n",
            b"5 x\r\n",
            b"0\r\nbad trailer\r\n\r\n",
            b"0\r\n folded: x\r\n\r\n",
        ] {
            let mut m = head.to_vec();
            m.extend_from_slice(bad);
            let (_, refused, _) = run(&[&m], &[A], false);
            assert!(refused, "{}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn smuggling_shapes_are_refused() {
        for head in [
            &b"POST / HTTP/1.1\r\nHost: a.example\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n"[..],
            b"POST / HTTP/1.1\r\nHost: a.example\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: a.example\r\nContent-Length: 5, 5\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: a.example\r\nContent-Length: +5\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: a.example\r\nTransfer-Encoding: gzip, chunked\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: a.example\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n",
            b"POST / HTTP/1.0\r\nHost: a.example\r\nTransfer-Encoding: chunked\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: a.example\r\nTransfer-Encoding : chunked\r\n\r\n",
            b"CONNECT a.example:443 HTTP/1.1\r\nHost: a.example:443\r\n\r\n",
        ] {
            let mut m = b"GET / HTTP/1.1\r\nHost: a.example\r\n\r\n".to_vec();
            let first = m.len();
            m.extend_from_slice(head);
            let (out, refused, _) = run(&[&m], &[A], false);
            assert!(refused, "{}", String::from_utf8_lossy(head));
            assert_eq!(out.len(), first);
        }
    }

    #[test]
    fn expect_continue_sends_the_head_at_once() {
        let head =
            b"PUT /f HTTP/1.1\r\nHost: a.example\r\nExpect: 100-continue\r\nContent-Length: 4\r\n\r\n";
        let mut p = Http1::new();
        let mut out = Vec::new();
        p.feed(head, &mut out, |s| *s == Sniff::Name(A.into()))
            .unwrap();
        assert_eq!(out, head, "the head goes before any body");
        assert_eq!(p.held(), 0);
        // Later (after the server's 100), the body, then a next request.
        p.feed(
            b"dataGET / HTTP/1.1\r\nHost: b.example\r\n\r\n",
            &mut out,
            |s| *s == Sniff::Name(A.into()),
        )
        .unwrap_err();
        assert!(out.ends_with(b"data"));
    }

    #[test]
    fn after_an_upgrade_nothing_is_parsed() {
        let mut m = b"GET /ws HTTP/1.1\r\nHost: a.example\r\nUpgrade: websocket\r\nConnection: keep-alive, Upgrade\r\n\r\n".to_vec();
        m.extend_from_slice(&[0x81, 0x85, 1, 2, 3, 4, b'G', b'E', b'T', b' ', b'/']);
        m.extend_from_slice(b"GET / HTTP/1.1\r\nHost: b.example\r\n\r\n");
        assert_eq!(every_split(&m, &[A]), (m.clone(), false));
        // `Upgrade` without `Connection: upgrade` isn't one: still HTTP.
        let m = b"GET / HTTP/1.1\r\nHost: a.example\r\nUpgrade: websocket\r\n\r\nGET / HTTP/1.1\r\nHost: b.example\r\n\r\n";
        assert!(every_split(m, &[A]).1);
        // An upgrade asked of a host off the list is refused.
        let m = b"GET / HTTP/1.1\r\nHost: b.example\r\nUpgrade: websocket\r\nConnection: upgrade\r\n\r\n";
        assert_eq!(every_split(m, &[A]), (Vec::new(), true));
    }

    #[test]
    fn nameless_requests_and_other_bytes() {
        let first = b"GET / HTTP/1.1\r\nHost: a.example\r\n\r\n";
        let mut m = first.to_vec();
        m.extend_from_slice(b"GET / HTTP/1.0\r\n\r\nanything");
        let (out, refused, _) = run(&[&m], &[A], false);
        assert!(refused);
        assert_eq!(out, first);
        // Nameless let through: then nothing more is read.
        let (out, refused, _) = run(&[&m], &[A], true);
        assert!(!refused);
        assert_eq!(out, m);
        // What isn't a well-formed request is refused even so.
        for next in [
            &b"\x16\x03\x01junk"[..],
            b"get / HTTP/1.1\r\n",
            b"GET / HTTP/1.1\nHost: a.example\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost: a.example\r\nHost: b.example\r\n\r\n",
            b"GET http://b.example/ HTTP/1.1\r\nHost: a.example\r\n\r\n",
        ] {
            let mut m = first.to_vec();
            m.extend_from_slice(next);
            for nameless in [false, true] {
                let (out, refused, _) = run(&[&m], &[A], nameless);
                assert!(refused, "{}", String::from_utf8_lossy(next));
                assert_eq!(out, first);
            }
        }
        // A head that never ends is held at most LIMIT bytes.
        let mut p = Http1::new();
        let mut out = Vec::new();
        let mut big = b"GET / HTTP/1.1\r\nX: ".to_vec();
        big.resize(LIMIT - 1, b'a');
        p.feed(&big, &mut out, |_| true).unwrap();
        assert!(out.is_empty() && p.held() == LIMIT - 1);
        assert!(p.feed(b"aa", &mut out, |_| true).is_err());
    }
}
