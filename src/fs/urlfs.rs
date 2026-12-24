//! Files backed by `http(s)://` URLs: a read of the file is a read of the
//! URL, so a tool in the guest (ffprobe, ImageMagick) can open a remote video
//! or image as an ordinary file while the guest itself has no network. Built
//! with the `fetch` feature, native only.
//!
//! The host fetches exactly the URLs it was given:
//!
//! * [`UrlClient::open`] makes one request, `GET` with `Range: bytes=0-`: a
//!   `206` tells the size (`Content-Range`) and that ranges work, and its body
//!   is kept as the file's first *stream*; a `200` (a server that ignores
//!   ranges) is read whole, up to [`UrlClient::max_whole`], and served from
//!   memory. A redirect is followed by hand, at most [`MAX_REDIRECTS`] times,
//!   each hop's scheme (`http`/`https`) and addresses checked again. A
//!   `429`/`503` (a CDN rate-limiting) is tried again, up to
//!   [`MAX_RETRIES`] times, after its `Retry-After` (at most
//!   [`MAX_RETRY_WAIT`]) or a backoff.
//! * Reads are served from open-ended range requests (`Range: bytes=N-`) kept
//!   open as streams: a read that continues where a stream is (or less than
//!   [`READ_THROUGH`] ahead of it: the bytes between are read and cached)
//!   reads on from it, so reading a file front to back is one request; a
//!   read elsewhere (further ahead, or behind and not cached) opens a new
//!   stream at its offset (at most [`MAX_STREAMS`] live, the least recently
//!   used dropped, each dropped after [`IDLE`] unused — and a dropped stream
//!   isn't drained). What arrives is kept in pieces of up to [`CHUNK`] bytes
//!   in an LRU cache bounded in bytes, so reading back is free.
//! * Every new stream carries `If-Range` with the validator the first
//!   response gave (a strong `ETag`, else `Last-Modified`), and its
//!   `Content-Range` total and `ETag` are checked: a file that changed on the
//!   server mid-run is an I/O error (`EIO`) in the guest, never a mix of two
//!   versions. So are network failures and timeouts; going over the fetch
//!   budget ([`UrlClient::max_fetch`], body bytes received, every file of the
//!   client together) is `EFBIG`.
//!
//! **Address policy.** A host name is resolved by the host and the request
//! refused if *any* of its addresses is one guest egress refuses
//! ([`crate::kernel::egress::refused`]: loopback, private, link-local — the
//! cloud metadata address `169.254.169.254` among them —, CGNAT, multicast,
//! reserved, and IPv6 forms carrying such an IPv4 address); the connection is
//! then made to the addresses that were checked (the check is rsurl's
//! resolver, so there's no second lookup to rebind). Proxies aren't used, and
//! URLs with credentials (`user:pass@`) are refused. No cookies, no
//! authentication, a generic `User-Agent`. [`UrlClient::address_policy`]
//! replaces the policy (tests reach a server on loopback with it).
//!
//! ```no_run
//! use nixvm::fs::urlfs::{UrlClient, UrlFs};
//! use nixvm::sandbox::{Network, Sandbox};
//!
//! let client = UrlClient::new().max_fetch(256 << 20);
//! let video = client.open("https://example.com/clip.mp4")?;
//! let mut fs = UrlFs::new();
//! fs.add("clip.mp4", video)?;
//! let status = Sandbox::builder()
//!     .network(Network::None)
//!     .mount("/in", move || Box::new(fs.clone()))
//!     .command(["ffprobe", "/in/clip.mp4"])
//!     .run()?;
//! eprintln!("{} bytes fetched", client.fetched());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::BTreeMap;
use std::io::{self, Read};
use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use super::{Attrs, DirEntry, MountFs, NodeKind, PageSource, SetTime};

/// The cache's granularity: a stream is read, and its bytes kept, in pieces
/// of at most this.
pub const CHUNK: u64 = 64 << 10;
/// A read less than this far ahead of a stream reads on from it (caching the
/// bytes between) rather than open a new one.
pub const READ_THROUGH: u64 = 64 << 10;
/// Streams kept open per file: reading the index at the end of a video and
/// its data at the start keeps both.
pub const MAX_STREAMS: usize = 2;
/// A stream unused this long is dropped (a server may have closed it).
pub const IDLE: Duration = Duration::from_secs(15);
/// Redirects followed for one request.
pub const MAX_REDIRECTS: usize = 5;
/// Times a request answered `429`/`503` (a CDN rate-limiting) is tried
/// again, after its `Retry-After` or else 1 s, 2 s, 4 s.
pub const MAX_RETRIES: u32 = 3;
/// The longest `Retry-After` waited for; a server asking more is an error.
pub const MAX_RETRY_WAIT: Duration = Duration::from_secs(8);
/// The default fetch budget ([`UrlClient::max_fetch`]): 1 GiB.
pub const DEFAULT_MAX_FETCH: u64 = 1 << 30;
/// The default per-request timeout ([`UrlClient::timeout`]).
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
/// The default block cache size per file ([`UrlClient::cache_bytes`]).
pub const DEFAULT_CACHE: u64 = 64 << 20;
/// The default cap on a file read whole from a server that ignores ranges
/// ([`UrlClient::max_whole`]): 512 MiB.
pub const DEFAULT_MAX_WHOLE: u64 = 512 << 20;
/// How long reading a whole body (from a server that ignores ranges) may
/// take.
const WHOLE_DEADLINE: Duration = Duration::from_secs(300);

const EIO: i32 = 5;
const ENOENT: i32 = 2;
const EISDIR: i32 = 21;
const EFBIG: i32 = 27;
const EROFS: i32 = 30;

/// Whether `ip` may be fetched from: what guest egress allows.
#[must_use]
pub fn public_address(ip: IpAddr) -> bool {
    let (bytes, v6) = match ip {
        IpAddr::V4(a) => {
            let mut b = [0; 16];
            b[..4].copy_from_slice(&a.octets());
            (b, false)
        }
        IpAddr::V6(a) => (a.octets(), true),
    };
    !crate::kernel::egress::refused(bytes, v6)
}

type Policy = Arc<dyn Fn(IpAddr) -> bool + Send + Sync>;

/// Opens [`UrlFile`]s, with the settings and the fetch budget they share.
/// Cheap to clone (clones share the budget).
#[derive(Clone)]
pub struct UrlClient(Arc<Client>);

struct Client {
    max_fetch: u64,
    max_whole: u64,
    cache_bytes: u64,
    timeout: Duration,
    policy: Policy,
    fetched: AtomicU64,
    requests: AtomicU64,
    last_error: Mutex<Option<String>>,
}

impl std::fmt::Debug for UrlClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UrlClient")
            .field("max_fetch", &self.0.max_fetch)
            .field("max_whole", &self.0.max_whole)
            .field("cache_bytes", &self.0.cache_bytes)
            .field("timeout", &self.0.timeout)
            .field("fetched", &self.fetched())
            .field("requests", &self.requests())
            .finish_non_exhaustive()
    }
}

impl Default for UrlClient {
    fn default() -> Self {
        Self::new()
    }
}

impl UrlClient {
    /// A client with the defaults: a 1 GiB fetch budget, 30 s timeouts, the
    /// egress address policy.
    #[must_use]
    pub fn new() -> Self {
        Self(Arc::new(Client {
            max_fetch: DEFAULT_MAX_FETCH,
            max_whole: DEFAULT_MAX_WHOLE,
            cache_bytes: DEFAULT_CACHE,
            timeout: DEFAULT_TIMEOUT,
            policy: Arc::new(public_address),
            fetched: AtomicU64::new(0),
            requests: AtomicU64::new(0),
            last_error: Mutex::new(None),
        }))
    }

    fn with(self, f: impl FnOnce(&mut Client)) -> Self {
        let mut c = Arc::try_unwrap(self.0).unwrap_or_else(|shared| Client {
            max_fetch: shared.max_fetch,
            max_whole: shared.max_whole,
            cache_bytes: shared.cache_bytes,
            timeout: shared.timeout,
            policy: shared.policy.clone(),
            fetched: AtomicU64::new(0),
            requests: AtomicU64::new(0),
            last_error: Mutex::new(None),
        });
        f(&mut c);
        Self(Arc::new(c))
    }

    /// The most body bytes received, all files of this client together;
    /// past it reads fail with `EFBIG`.
    #[must_use]
    pub fn max_fetch(self, bytes: u64) -> Self {
        self.with(|c| c.max_fetch = bytes)
    }

    /// The largest file read whole, from a server that ignores ranges.
    #[must_use]
    pub fn max_whole(self, bytes: u64) -> Self {
        self.with(|c| c.max_whole = bytes)
    }

    /// The block cache's size, per file.
    #[must_use]
    pub fn cache_bytes(self, bytes: u64) -> Self {
        self.with(|c| c.cache_bytes = bytes.max(CHUNK))
    }

    /// The connect timeout, and the longest a read waits for data.
    #[must_use]
    pub fn timeout(self, t: Duration) -> Self {
        self.with(|c| c.timeout = t)
    }

    /// Replace the address policy: `allow(ip)` says whether an address may
    /// be connected to. The default is [`public_address`], guest egress's;
    /// tests use this to reach a server of their own on loopback.
    #[must_use]
    pub fn address_policy(self, allow: impl Fn(IpAddr) -> bool + Send + Sync + 'static) -> Self {
        self.with(|c| c.policy = Arc::new(allow))
    }

    /// Body bytes received so far.
    #[must_use]
    pub fn fetched(&self) -> u64 {
        self.0.fetched.load(Ordering::Relaxed)
    }

    /// Requests made so far (each redirect hop counts).
    #[must_use]
    pub fn requests(&self) -> u64 {
        self.0.requests.load(Ordering::Relaxed)
    }

    /// Why the last read that failed did (the guest only sees an errno).
    #[must_use]
    pub fn last_error(&self) -> Option<String> {
        self.0.last_error.lock().unwrap().clone()
    }

    /// Open `url` (`http://` or `https://`): one request, which learns its
    /// size and whether ranges work.
    ///
    /// # Errors
    /// A URL that isn't http(s) or carries credentials, a refused address, a
    /// network failure, a status other than `200`/`206`, an encoded body, or
    /// (from a server that ignores ranges) a body over
    /// [`max_whole`](Self::max_whole) or the fetch budget.
    pub fn open(&self, url: &str) -> io::Result<UrlFile> {
        let c = &self.0;
        let (mut body, final_url) = c.get(url, 0, None)?;
        let header = |n: &str| body.header(n).map(str::to_string);
        if let Some(enc) = header("content-encoding")
            && !enc.trim().eq_ignore_ascii_case("identity")
        {
            return Err(other(format!("{url}: an encoded body ({enc})")));
        }
        let etag = header("etag");
        let last_modified = header("last-modified");
        let range = header("content-range").and_then(|v| content_range(&v));
        let mtime = last_modified
            .as_deref()
            .and_then(http_date)
            .unwrap_or_default();
        let if_range = match (&etag, &last_modified) {
            (Some(e), _) if !e.starts_with("W/") => Some(e.clone()),
            (_, Some(d)) => Some(d.clone()),
            _ => None,
        };
        let (size, data) = match (body.status(), range) {
            (206, Some((Some((0, _)), Some(total)))) => {
                let mut state = State::new(final_url);
                state.streams.push(Stream {
                    body,
                    pos: 0,
                    used: Instant::now(),
                });
                (total, Data::Ranged(Mutex::new(state)))
            }
            (206, _) => {
                return Err(other(format!(
                    "{url}: a partial response with an unusable Content-Range"
                )));
            }
            (200, _) => {
                let data = c.read_whole(url, &mut body)?;
                (data.len() as u64, Data::Whole(Arc::new(data)))
            }
            (416, Some((None, Some(0)))) => (0, Data::Whole(Arc::new(Vec::new()))),
            (s, _) => return Err(other(format!("{url}: HTTP status {s}"))),
        };
        Ok(UrlFile(Arc::new(File {
            client: Arc::clone(c),
            url: url.to_string(),
            size,
            mtime,
            etag,
            last_modified,
            if_range,
            data,
        })))
    }
}

/// A response, its body read on a thread of its own (rsurl's reader can't
/// move between threads, and a file is read from whichever vCPU's): each
/// read is asked of it and answered over channels. Dropping it ends the
/// thread (after a read in progress), and the connection with it, the rest
/// of the body unread.
struct Body {
    status: u16,
    headers: Vec<(String, String)>,
    want: mpsc::Sender<usize>,
    got: mpsc::Receiver<io::Result<Vec<u8>>>,
    broken: bool,
}

impl Body {
    fn status(&self) -> u16 {
        self.status
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

impl Read for Body {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let gone = || io::Error::new(io::ErrorKind::BrokenPipe, "the connection is gone");
        if self.broken {
            return Err(gone());
        }
        let r = self
            .want
            .send(buf.len())
            .map_err(|_| gone())
            .and_then(|()| self.got.recv().map_err(|_| gone()))
            .and_then(|r| r);
        match r {
            Ok(data) => {
                let n = data.len().min(buf.len());
                buf[..n].copy_from_slice(&data[..n]);
                Ok(n)
            }
            Err(e) => {
                self.broken = true;
                Err(e)
            }
        }
    }
}

impl Client {
    /// `GET url` from `off` on (`Range: bytes=off-`), redirects followed by
    /// hand, every hop's address vetted: the response, read on a thread of
    /// its own, and the URL that answered.
    fn get(
        self: &Arc<Self>,
        url: &str,
        off: u64,
        if_range: Option<&str>,
    ) -> io::Result<(Body, String)> {
        let (head_tx, head_rx) = mpsc::channel();
        let (want_tx, want_rx) = mpsc::channel::<usize>();
        let (got_tx, got_rx) = mpsc::channel();
        let c = Arc::clone(self);
        let url = url.to_string();
        let if_range = if_range.map(str::to_string);
        std::thread::Builder::new()
            .name("nixvm-urlfs".into())
            .spawn(move || {
                let mut body = match c.request(&url, off, if_range.as_deref()) {
                    Ok((b, at)) => {
                        let head = (b.status(), b.head().headers.clone(), at);
                        if head_tx.send(Ok(head)).is_err() {
                            return;
                        }
                        b
                    }
                    Err(e) => {
                        let _ = head_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(n) = want_rx.recv() {
                    let mut buf = vec![0; n.min(1 << 20)];
                    let r = loop {
                        match body.read(&mut buf) {
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                            r => break r,
                        }
                    };
                    let failed = r.is_err();
                    let r = r.map(|k| {
                        buf.truncate(k);
                        buf
                    });
                    if got_tx.send(r).is_err() || failed {
                        break;
                    }
                }
            })?;
        let (status, headers, at) = head_rx
            .recv()
            .map_err(|_| other("the request's thread failed".into()))??;
        Ok((
            Body {
                status,
                headers,
                want: want_tx,
                got: got_rx,
                broken: false,
            },
            at,
        ))
    }

    /// The request itself, on [`Client::get`]'s thread.
    fn request(
        &self,
        url: &str,
        off: u64,
        if_range: Option<&str>,
    ) -> io::Result<(rsurl::BodyReader, String)> {
        let mut url = url.to_string();
        let mut hops = 0;
        let mut retries = 0;
        while hops <= MAX_REDIRECTS {
            let parsed = rsurl::Url::parse(&url).map_err(|e| other(format!("{url}: {e}")))?;
            if parsed.scheme != "http" && parsed.scheme != "https" {
                return Err(other(format!("{url}: only http and https URLs")));
            }
            if parsed.userinfo.is_some() {
                return Err(other(format!("{url}: a URL with credentials")));
            }
            let mut req = rsurl::Request::get(&url)
                .map_err(|e| other(format!("{url}: {e}")))?
                .follow_redirects(false)
                .decompress(false)
                .idn(false)
                .resolver(Arc::new(Vetting(self.policy.clone())))
                .connect_timeout(self.timeout)
                .read_timeout(Some(self.timeout))
                .header("User-Agent", "nixvm")
                .header("Accept-Encoding", "identity")
                .header("Range", &format!("bytes={off}-"));
            if let Some(v) = if_range {
                req = req.header("If-Range", v);
            }
            self.requests.fetch_add(1, Ordering::Relaxed);
            let body = req
                .send_reader()
                .map_err(|e| other(format!("GET {url}: {e}")))?;
            if matches!(body.status(), 301 | 302 | 303 | 307 | 308) {
                let Some(loc) = body.header("location").map(str::trim) else {
                    return Err(other(format!("{url}: a redirect with no Location")));
                };
                url = join(&parsed, loc).ok_or_else(|| other(format!("{url}: bad redirect")))?;
                hops += 1;
                continue;
            }
            if matches!(body.status(), 429 | 503) && retries < MAX_RETRIES {
                let wait = match body.header("retry-after") {
                    Some(v) => retry_after(v),
                    None => Some(Duration::from_secs(1 << retries)),
                };
                if let Some(wait) = wait.filter(|w| *w <= MAX_RETRY_WAIT) {
                    drop(body);
                    std::thread::sleep(wait);
                    retries += 1;
                    continue;
                }
            }
            return Ok((body, url));
        }
        Err(other(format!("{url}: more than {MAX_REDIRECTS} redirects")))
    }

    /// Take `n` bytes from the budget, or fail with `EFBIG`.
    fn charge(&self, n: u64) -> io::Result<()> {
        let was = self.fetched.fetch_add(n, Ordering::Relaxed);
        if was + n > self.max_fetch {
            return Err(self.fail(
                EFBIG,
                format!("over the fetch budget of {} bytes", self.max_fetch),
            ));
        }
        Ok(())
    }

    /// The bytes the budget has left.
    fn left(&self) -> u64 {
        self.max_fetch
            .saturating_sub(self.fetched.load(Ordering::Relaxed))
    }

    /// Note `why` for [`UrlClient::last_error`]; the guest's error.
    fn fail(&self, errno: i32, why: String) -> io::Error {
        *self.last_error.lock().unwrap() = Some(why);
        io::Error::from_raw_os_error(errno)
    }

    /// All of `body` (a `200`), within the caps.
    fn read_whole(&self, url: &str, body: &mut Body) -> io::Result<Vec<u8>> {
        let cap = self.max_whole.min(self.left());
        if let Some(n) = body
            .header("content-length")
            .and_then(|v| v.trim().parse::<u64>().ok())
            && n > cap
        {
            return Err(too_big(url, n, cap));
        }
        let start = Instant::now();
        let mut data = Vec::new();
        let mut buf = vec![0; 64 << 10];
        loop {
            if start.elapsed() > WHOLE_DEADLINE {
                return Err(other(format!("{url}: timed out reading the body")));
            }
            let n = match body.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(other(format!("{url}: {e}"))),
            };
            self.fetched.fetch_add(n as u64, Ordering::Relaxed);
            if (data.len() + n) as u64 > cap {
                return Err(too_big(url, (data.len() + n) as u64, cap));
            }
            data.extend_from_slice(&buf[..n]);
        }
        Ok(data)
    }
}

fn too_big(url: &str, n: u64, cap: u64) -> io::Error {
    io::Error::new(
        io::ErrorKind::FileTooLarge,
        format!(
            "{url}: the server ignores byte ranges, and the file ({n} bytes or more) is over the {cap} bytes it may be read whole"
        ),
    )
}

fn other(msg: String) -> io::Error {
    io::Error::other(msg)
}

/// rsurl's resolver for our requests: the system's, refusing a name if any
/// of its addresses is refused. rsurl connects only to what it returns.
struct Vetting(Policy);

impl std::fmt::Debug for Vetting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Vetting")
    }
}

impl rsurl::net::Resolver for Vetting {
    fn resolve(&self, host: &str, port: u16) -> rsurl::Result<Vec<SocketAddr>> {
        let host = host.trim_start_matches('[').trim_end_matches(']');
        let addrs: Vec<SocketAddr> = match host.parse::<IpAddr>() {
            Ok(ip) => vec![SocketAddr::new(ip, port)],
            Err(_) => (host, port)
                .to_socket_addrs()
                .map_err(rsurl::Error::Io)?
                .collect(),
        };
        if addrs.is_empty() {
            return Err(rsurl::Error::InvalidUrl(host.to_string()));
        }
        if let Some(bad) = addrs.iter().find(|a| !(self.0)(a.ip())) {
            let ip = bad.ip().to_string();
            let what = if ip == host {
                format!("{ip} is not a public address")
            } else {
                format!("{host} is {ip}, not a public address")
            };
            return Err(rsurl::Error::Io(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("{what}: refused"),
            )));
        }
        Ok(addrs)
    }
}

/// `loc` (a `Location`) against `base`.
/// A `Retry-After` value (seconds, or an HTTP date) as a wait from now.
fn retry_after(v: &str) -> Option<Duration> {
    let v = v.trim();
    if let Ok(s) = v.parse::<u64>() {
        return Some(Duration::from_secs(s));
    }
    let at = http_date(v)?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs();
    Some(Duration::from_secs(
        u64::try_from(at).unwrap_or(0).saturating_sub(now),
    ))
}

fn join(base: &rsurl::Url, loc: &str) -> Option<String> {
    if loc.is_empty() || loc.bytes().any(|b| b.is_ascii_control() || b == b' ') {
        return None;
    }
    if let Some(i) = loc.find("://")
        && loc[..i]
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        return Some(loc.to_string());
    }
    if let Some(rest) = loc.strip_prefix("//") {
        return Some(format!("{}://{rest}", base.scheme));
    }
    let default = if base.scheme == "https" { 443 } else { 80 };
    let origin = if base.port == default {
        format!("{}://{}", base.scheme, base.host)
    } else {
        format!("{}://{}:{}", base.scheme, base.host, base.port)
    };
    let path = base.path.split('?').next().unwrap_or("/");
    Some(if loc.starts_with('/') {
        format!("{origin}{loc}")
    } else if loc.starts_with('?') {
        format!("{origin}{path}{loc}")
    } else {
        let dir = &path[..=path.rfind('/').unwrap_or(0)];
        format!("{origin}{dir}{loc}")
    })
}

/// `Content-Range: bytes a-b/total` (or `bytes */total`): `((a, b), total)`,
/// `None` for a `*`.
type Range = (Option<(u64, u64)>, Option<u64>);

fn content_range(v: &str) -> Option<Range> {
    let v = v.trim().strip_prefix("bytes")?.trim_start();
    let (range, total) = v.split_once('/')?;
    let total = match total.trim() {
        "*" => None,
        t => Some(t.parse().ok()?),
    };
    let range = match range.trim() {
        "*" => None,
        r => {
            let (a, b) = r.split_once('-')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        }
    };
    Some((range, total))
}

/// An HTTP date (`Sun, 06 Nov 1994 08:49:37 GMT`, the IMF-fixdate form) as
/// Unix seconds.
fn http_date(s: &str) -> Option<i64> {
    let mut it = s.split_whitespace().skip(1);
    let day: i64 = it.next()?.parse().ok()?;
    let mon = it.next()?;
    let month = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    .iter()
    .position(|m| m.eq_ignore_ascii_case(mon))? as i64
        + 1;
    let year: i64 = it.next()?.parse().ok()?;
    let mut hms = it.next()?.split(':').map(|x| x.parse::<i64>().ok());
    let (h, m, sec) = (hms.next()??, hms.next()??, hms.next()??);
    // (A server's numbers: ones no date has are no date, and would
    // overflow what follows.)
    if !(1..=31).contains(&day)
        || !(0..=9999).contains(&year)
        || !(0..24).contains(&h)
        || !(0..60).contains(&m)
        || !(0..=60).contains(&sec)
    {
        return None;
    }
    // Days from the civil date (Howard Hinnant's algorithm).
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + h * 3600 + m * 60 + sec)
}

/// One URL, as a file: what [`UrlClient::open`] gives. Cheap to clone
/// (clones share the cache and streams); usable as a [`PageSource`].
#[derive(Clone)]
pub struct UrlFile(Arc<File>);

struct File {
    client: Arc<Client>,
    url: String,
    size: u64,
    mtime: i64,
    /// The first response's `ETag`, checked on every later one.
    etag: Option<String>,
    /// The first response's `Last-Modified`.
    last_modified: Option<String>,
    /// What `If-Range` carries: a strong `ETag`, else `Last-Modified`.
    if_range: Option<String>,
    data: Data,
}

enum Data {
    /// From a server that ignores ranges: all of it.
    Whole(Arc<Vec<u8>>),
    Ranged(Mutex<State>),
}

/// A ranged file's cache and streams.
struct State {
    /// Where the streams are opened: the URL the first request ended at
    /// (after redirects).
    url: String,
    cache: Cache,
    streams: Vec<Stream>,
}

impl State {
    fn new(url: String) -> Self {
        Self {
            url,
            cache: Cache::default(),
            streams: Vec::new(),
        }
    }
}

/// An open-ended range request's body, being read.
struct Stream {
    body: Body,
    /// The file offset of its next byte.
    pos: u64,
    used: Instant,
}

/// Pieces of the file by offset (they may overlap: two streams may have
/// read the same bytes), least recently used dropped first.
#[derive(Default)]
struct Cache {
    chunks: BTreeMap<u64, (Arc<[u8]>, u64)>,
    lru: BTreeMap<u64, u64>,
    tick: u64,
    bytes: u64,
}

impl Cache {
    /// A piece holding byte `at`: `(its offset, its bytes)`.
    fn get(&mut self, at: u64) -> Option<(u64, Arc<[u8]>)> {
        let lo = at.saturating_sub(CHUNK - 1);
        let start = self
            .chunks
            .range(lo..=at)
            .rev()
            .find(|(s, (d, _))| at < **s + d.len() as u64)
            .map(|(s, _)| *s)?;
        let (data, t) = self.chunks.get_mut(&start)?;
        self.lru.remove(t);
        self.tick += 1;
        *t = self.tick;
        self.lru.insert(self.tick, start);
        Some((start, Arc::clone(data)))
    }

    fn put(&mut self, start: u64, data: Arc<[u8]>, cap: u64) {
        if let Some((old, t)) = self.chunks.remove(&start) {
            self.bytes -= old.len() as u64;
            self.lru.remove(&t);
        }
        self.bytes += data.len() as u64;
        self.tick += 1;
        self.chunks.insert(start, (data, self.tick));
        self.lru.insert(self.tick, start);
        while self.bytes > cap {
            let Some((_, old)) = self.lru.pop_first() else {
                break;
            };
            if let Some((d, _)) = self.chunks.remove(&old) {
                self.bytes -= d.len() as u64;
            }
        }
    }
}

impl std::fmt::Debug for UrlFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UrlFile")
            .field("url", &self.0.url)
            .field("size", &self.0.size)
            .field("ranged", &matches!(self.0.data, Data::Ranged(_)))
            .finish_non_exhaustive()
    }
}

impl UrlFile {
    /// The URL it was opened from.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.0.url
    }

    /// Its size, as the server gave it.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.0.size
    }

    /// Its `Last-Modified`, as Unix seconds (0 without one).
    #[must_use]
    pub fn mtime(&self) -> i64 {
        self.0.mtime
    }

    /// Whether the server serves byte ranges (else the file was read whole).
    #[must_use]
    pub fn ranged(&self) -> bool {
        matches!(self.0.data, Data::Ranged(_))
    }

    /// The first response's `ETag` and `Last-Modified`, as given.
    #[must_use]
    pub fn validators(&self) -> (Option<&str>, Option<&str>) {
        (self.0.etag.as_deref(), self.0.last_modified.as_deref())
    }

    /// What a snapshot records of it as `name` (see
    /// [`crate::fs::UrlRef`]): a file read whole is known by its contents'
    /// digest too.
    #[must_use]
    pub fn snapshot_ref(&self, name: &str) -> super::UrlRef {
        super::UrlRef {
            name: name.to_string(),
            url: self.0.url.clone(),
            size: self.0.size,
            etag: self.0.etag.clone(),
            last_modified: self.0.last_modified.clone(),
            digest: match &self.0.data {
                Data::Whole(d) => {
                    let mut h = crate::image::Sha256::new();
                    h.update(d);
                    Some(crate::image::hex(&h.finalize()))
                }
                Data::Ranged(_) => None,
            },
        }
    }

    /// Whether this (opened again, on restore) is the version `r` (what a
    /// snapshot recorded) names, else what differs: its size, a validator
    /// the server gave both times, or the contents of a file read whole.
    ///
    /// # Errors
    /// What changed, in words.
    pub fn same_as(&self, r: &super::UrlRef) -> Result<(), String> {
        let now = self.snapshot_ref(&r.name);
        if now.size != r.size {
            return Err(format!("its size is {} (was {})", now.size, r.size));
        }
        if let (Some(a), Some(b)) = (&r.etag, &now.etag)
            && a != b
        {
            return Err(format!("its ETag is {b} (was {a})"));
        }
        if let (Some(a), Some(b)) = (&r.last_modified, &now.last_modified)
            && a != b
        {
            return Err(format!("its Last-Modified is {b} (was {a})"));
        }
        if let (Some(a), Some(b)) = (&r.digest, &now.digest)
            && a != b
        {
            return Err("its contents differ".into());
        }
        if r.etag.is_none() && r.last_modified.is_none() && r.digest.is_none() {
            return Err("the server gave nothing that tells its versions apart".into());
        }
        Ok(())
    }

    /// Read from `off` into `buf`: short only at the end of the file.
    ///
    /// # Errors
    /// `EIO` (a network failure, a timeout, the file changed on the server)
    /// or `EFBIG` (over the fetch budget); [`UrlClient::last_error`] says
    /// which.
    pub fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        let f = &*self.0;
        if off >= f.size || buf.is_empty() {
            return Ok(0);
        }
        let want = buf
            .len()
            .min(usize::try_from(f.size - off).unwrap_or(usize::MAX));
        let state = match &f.data {
            Data::Whole(d) => {
                let s = usize::try_from(off).unwrap_or(usize::MAX);
                buf[..want].copy_from_slice(&d[s..s + want]);
                return Ok(want);
            }
            Data::Ranged(s) => s,
        };
        let mut st = state.lock().unwrap();
        let mut done = 0;
        while done < want {
            let at = off + done as u64;
            let (start, chunk) = match f.chunk(&mut st, at) {
                Ok(c) => c,
                Err(_) if done > 0 => break,
                Err(e) => return Err(e),
            };
            let inner = usize::try_from(at - start).unwrap_or(0);
            let n = (want - done).min(chunk.len().saturating_sub(inner));
            if n == 0 {
                return Err(f.client.fail(EIO, format!("{}: short read", f.url)));
            }
            buf[done..done + n].copy_from_slice(&chunk[inner..inner + n]);
            done += n;
        }
        Ok(done)
    }
}

impl File {
    /// A piece holding byte `at` (`(its offset, its bytes)`), from the
    /// cache or the network.
    fn chunk(&self, st: &mut State, at: u64) -> io::Result<(u64, Arc<[u8]>)> {
        if let Some(c) = st.cache.get(at) {
            return Ok(c);
        }
        let now = Instant::now();
        st.streams.retain(|s| now.duration_since(s.used) < IDLE);
        // A stream at it or a little before it reads on to it.
        if let Some(i) = st
            .streams
            .iter()
            .position(|s| s.pos <= at && at - s.pos < READ_THROUGH)
        {
            match self.read_to(st, i, at) {
                Ok(c) => return Ok(c),
                // It may have gone stale: one more try, on a new stream.
                Err(e) if e.raw_os_error() != Some(EFBIG) => {
                    st.streams.remove(i);
                }
                Err(e) => return Err(e),
            }
        }
        if st.streams.len() >= MAX_STREAMS {
            let lru = (0..st.streams.len())
                .min_by_key(|&i| st.streams[i].used)
                .unwrap_or(0);
            st.streams.remove(lru);
        }
        let body = self.open_at(st, at)?;
        st.streams.push(Stream {
            body,
            pos: at,
            used: Instant::now(),
        });
        let i = st.streams.len() - 1;
        let r = self.read_to(st, i, at);
        if r.is_err() {
            st.streams.remove(i);
        }
        r
    }

    /// Read stream `i` on through byte `at` (which it's at or before),
    /// caching every piece on the way: the piece holding `at`.
    fn read_to(&self, st: &mut State, i: usize, at: u64) -> io::Result<(u64, Arc<[u8]>)> {
        loop {
            let s = &mut st.streams[i];
            let start = s.pos;
            let len = usize::try_from(CHUNK.min(self.size - start)).unwrap_or(0);
            let mut data = vec![0; len];
            let mut got = 0;
            while got < len {
                let left = usize::try_from(self.client.left()).unwrap_or(usize::MAX);
                if left == 0 {
                    self.client.charge(1)?;
                }
                let room = (len - got).min(left.max(1));
                match s.body.read(&mut data[got..got + room]) {
                    Ok(0) => {
                        let end = start + got as u64;
                        return Err(self.client.fail(
                            EIO,
                            format!("{}: the response ended early, at {end}", self.url),
                        ));
                    }
                    Ok(n) => {
                        self.client.charge(n as u64)?;
                        got += n;
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(self.client.fail(EIO, format!("{}: {e}", self.url))),
                }
            }
            s.pos += len as u64;
            s.used = Instant::now();
            let data: Arc<[u8]> = data.into();
            st.cache
                .put(start, Arc::clone(&data), self.client.cache_bytes);
            if at < start + len as u64 || len == 0 {
                return Ok((start, data));
            }
        }
    }

    /// A new stream from `start`, checked to be the same file.
    fn open_at(&self, st: &mut State, start: u64) -> io::Result<Body> {
        let r = self.try_open(&st.url, start);
        let r = match r {
            // Where the first request was redirected to may have expired (a
            // signed CDN URL): ask the original again.
            Err(_) if st.url != self.url => {
                let r = self.try_open(&self.url, start);
                if let Ok((_, u)) = &r {
                    st.url.clone_from(u);
                }
                r
            }
            r => r,
        };
        r.map(|(b, _)| b)
            .map_err(|e| self.client.fail(EIO, e.to_string()))
    }

    fn try_open(&self, url: &str, start: u64) -> io::Result<(Body, String)> {
        let (mut body, mut at) = self.client.get(url, start, self.if_range.as_deref())?;
        // A cache that doesn't take our validator for If-Range (a CDN node
        // given an unquoted ETag) answers the whole file: if that is still
        // the same file, ask for the range without If-Range, and check the
        // answer below as for a server that ignores it.
        if body.status() == 200 && self.if_range.is_some() && self.same_file(&body, true) {
            drop(body);
            (body, at) = self.client.get(url, start, None)?;
        }
        let changed = || other(format!("{}: the file changed on the server", self.url));
        match body.status() {
            206 => {}
            200 => return Err(changed()),
            s => return Err(other(format!("{}: HTTP status {s}", self.url))),
        }
        if let Some(enc) = body.header("content-encoding")
            && !enc.trim().eq_ignore_ascii_case("identity")
        {
            return Err(other(format!("{}: an encoded body ({enc})", self.url)));
        }
        if !self.same_file(&body, false) {
            return Err(changed());
        }
        match body.header("content-range").and_then(content_range) {
            Some((Some((a, _)), Some(total))) if a == start && total == self.size => {}
            Some((_, Some(total))) if total != self.size => return Err(changed()),
            _ => {
                return Err(other(format!(
                    "{}: a partial response for the wrong range",
                    self.url
                )));
            }
        }
        Ok((body, at))
    }
}

impl File {
    /// Whether `body` carries this file's validators: its `ETag` (quotes
    /// aside), else the `Last-Modified` used for If-Range; and, for a whole
    /// response (`whole`), its size.
    fn same_file(&self, body: &Body, whole: bool) -> bool {
        let unquote = |v: &str| v.trim().trim_matches('"').to_string();
        let validated = match (&self.etag, &self.if_range) {
            (Some(e), _) => body.header("etag").map(unquote) == Some(unquote(e)),
            (None, Some(lm)) => body.header("last-modified").map(str::trim) == Some(lm.trim()),
            (None, None) => true,
        };
        validated
            && (!whole
                || body
                    .header("content-length")
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    == Some(self.size))
    }
}

impl PageSource for UrlFile {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        let mut done = 0;
        while done < buf.len() {
            match UrlFile::read_at(self, off + done as u64, &mut buf[done..])? {
                0 => break,
                n => done += n,
            }
        }
        Ok(done)
    }
}

/// A read-only directory of [`UrlFile`]s, each under a plain name: mount it
/// where the guest should find them (`/in`). Cheap to clone (clones share
/// the files).
#[derive(Clone, Debug, Default)]
pub struct UrlFs {
    files: Vec<(String, UrlFile)>,
}

impl UrlFs {
    /// An empty directory.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `file` as `name` (a plain file name: no `/`, not `.` or `..`).
    ///
    /// # Errors
    /// `EINVAL` for a name that isn't plain, `EEXIST` for one taken.
    pub fn add(&mut self, name: impl Into<String>, file: UrlFile) -> io::Result<()> {
        let name = name.into();
        if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\0']) {
            return Err(io::Error::from_raw_os_error(22));
        }
        if self.files.iter().any(|(n, _)| *n == name) {
            return Err(io::Error::from_raw_os_error(17));
        }
        self.files.push((name, file));
        Ok(())
    }

    /// Its files, in the order added.
    pub fn files(&self) -> impl Iterator<Item = (&str, &UrlFile)> {
        self.files.iter().map(|(n, f)| (n.as_str(), f))
    }

    fn find(&self, rel: &str) -> Option<(usize, &UrlFile)> {
        let rel = rel.trim_matches('/');
        self.files
            .iter()
            .enumerate()
            .find(|(_, (n, _))| n == rel)
            .map(|(i, (_, f))| (i, f))
    }
}

fn attrs(kind: NodeKind, size: u64, mode: u32, mtime: i64, inode: u64) -> Attrs {
    Attrs {
        size,
        inode,
        nlink: if kind == NodeKind::Dir { 2 } else { 1 },
        // A `Last-Modified` is in whole seconds, and all a URL says of time.
        ..Attrs::at(kind, mode, super::Time::secs(mtime))
    }
}

impl MountFs for UrlFs {
    fn fs_type(&self) -> &'static str {
        "urlfs"
    }

    /// Each file by its URL and what tells its version.
    fn snapshot_ref(&self) -> Option<super::SnapRef<'_>> {
        Some(super::SnapRef::Source(super::FsSource::Urls(
            self.files.iter().map(|(n, f)| f.snapshot_ref(n)).collect(),
        )))
    }

    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        if rel.trim_matches('/').is_empty() {
            return Some(attrs(NodeKind::Dir, 0, 0o040_555, 0, 1));
        }
        let (i, f) = self.find(rel)?;
        Some(attrs(
            NodeKind::File,
            f.size(),
            0o100_444,
            f.mtime(),
            i as u64 + 2,
        ))
    }

    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        if rel.trim_matches('/').is_empty() {
            return Err(io::Error::from_raw_os_error(EISDIR));
        }
        let (_, f) = self
            .find(rel)
            .ok_or_else(|| io::Error::from_raw_os_error(ENOENT))?;
        f.read_at(off, buf)
    }

    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        if !rel.trim_matches('/').is_empty() {
            return Err(io::Error::from_raw_os_error(if self.find(rel).is_some() {
                20 // ENOTDIR
            } else {
                ENOENT
            }));
        }
        Ok(self
            .files
            .iter()
            .enumerate()
            .map(|(i, (n, _))| DirEntry {
                name: n.clone(),
                kind: NodeKind::File,
                inode: i as u64 + 2,
            })
            .collect())
    }

    fn page_source(&mut self, rel: &str) -> Option<Arc<dyn PageSource>> {
        let (_, f) = self.find(rel)?;
        Some(Arc::new(f.clone()))
    }

    fn getxattr(&mut self, rel: &str, _name: &str) -> io::Result<Vec<u8>> {
        if self.stat(rel).is_none() {
            return Err(io::Error::from_raw_os_error(ENOENT));
        }
        Err(io::Error::from_raw_os_error(61)) // ENODATA
    }

    // Nothing about it changes (the defaults let these through).
    fn check_write(&mut self, _rel: &str) -> io::Result<()> {
        Err(io::Error::from_raw_os_error(EROFS))
    }
    fn set_times(&mut self, _rel: &str, _a: SetTime, _m: SetTime) -> io::Result<()> {
        Err(io::Error::from_raw_os_error(EROFS))
    }
    fn set_owner(&mut self, _rel: &str, _uid: Option<u32>, _gid: Option<u32>) -> io::Result<()> {
        Err(io::Error::from_raw_os_error(EROFS))
    }
    fn set_mode(&mut self, _rel: &str, _mode: u32) -> io::Result<()> {
        Err(io::Error::from_raw_os_error(EROFS))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    /// A request as the test server saw it.
    #[derive(Debug, Clone)]
    struct Req {
        path: String,
        headers: Vec<(String, String)>,
    }

    impl Req {
        fn h(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
        }
    }

    type Handler = dyn Fn(&Req, usize) -> Vec<u8> + Send + Sync;

    /// An HTTP/1.1 server on 127.0.0.1: each connection one request, answered
    /// with what `handler(request, its number)` gives.
    struct Server {
        port: u16,
        log: Arc<Mutex<Vec<Req>>>,
    }

    impl Server {
        fn new(handler: impl Fn(&Req, usize) -> Vec<u8> + Send + Sync + 'static) -> Self {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            let log = Arc::new(Mutex::new(Vec::new()));
            let handler: Arc<Handler> = Arc::new(handler);
            let log2 = Arc::clone(&log);
            std::thread::spawn(move || {
                for conn in l.incoming() {
                    let Ok(mut conn) = conn else { continue };
                    let handler = Arc::clone(&handler);
                    let log = Arc::clone(&log2);
                    std::thread::spawn(move || {
                        let mut head = Vec::new();
                        let mut b = [0u8; 1];
                        while !head.ends_with(b"\r\n\r\n") {
                            match conn.read(&mut b) {
                                Ok(1) => head.push(b[0]),
                                _ => return,
                            }
                        }
                        let head = String::from_utf8_lossy(&head).into_owned();
                        let mut lines = head.split("\r\n");
                        let path = lines
                            .next()
                            .and_then(|l| l.split(' ').nth(1))
                            .unwrap_or("/")
                            .to_string();
                        let headers = lines
                            .filter_map(|l| l.split_once(':'))
                            .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                            .collect();
                        let req = Req { path, headers };
                        let n = {
                            let mut log = log.lock().unwrap();
                            log.push(req.clone());
                            log.len()
                        };
                        let _ = conn.write_all(&handler(&req, n));
                    });
                }
            });
            Self { port, log }
        }

        fn url(&self, path: &str) -> String {
            format!("http://127.0.0.1:{}{path}", self.port)
        }

        fn requests(&self) -> Vec<Req> {
            self.log.lock().unwrap().clone()
        }
    }

    fn reply(status: &str, headers: &[(&str, String)], body: &[u8]) -> Vec<u8> {
        use std::fmt::Write as _;
        let mut r = format!("HTTP/1.1 {status}\r\nConnection: close\r\n");
        for (k, v) in headers {
            let _ = write!(r, "{k}: {v}\r\n");
        }
        let _ = write!(r, "Content-Length: {}\r\n\r\n", body.len());
        let mut r = r.into_bytes();
        r.extend_from_slice(body);
        r
    }

    fn content(len: usize) -> Arc<Vec<u8>> {
        Arc::new(
            (0..len)
                .map(|i| (i.wrapping_mul(7) ^ (i >> 9)) as u8)
                .collect(),
        )
    }

    /// A file served with ranges and an `ETag` (`etag(request number)`),
    /// honoring `If-Range`.
    fn ranged(
        data: Arc<Vec<u8>>,
        etag: impl Fn(usize) -> String + Send + Sync + 'static,
    ) -> impl Fn(&Req, usize) -> Vec<u8> + Send + Sync + 'static {
        move |req, n| {
            let tag = etag(n);
            let start = req
                .h("range")
                .and_then(|r| r.strip_prefix("bytes="))
                .and_then(|r| r.strip_suffix('-'))
                .and_then(|r| r.parse::<usize>().ok());
            let stale = req.h("if-range").is_some_and(|v| v != tag);
            match start {
                Some(s) if !stale && s < data.len() => reply(
                    "206 Partial Content",
                    &[
                        ("ETag", tag),
                        (
                            "Content-Range",
                            format!("bytes {s}-{}/{}", data.len() - 1, data.len()),
                        ),
                    ],
                    &data[s..],
                ),
                _ => reply("200 OK", &[("ETag", tag)], &data),
            }
        }
    }

    /// A client that may reach 127.0.0.1 (only).
    fn client() -> UrlClient {
        UrlClient::new().address_policy(|ip| ip == IpAddr::from([127, 0, 0, 1]))
    }

    fn read_all(f: &UrlFile, step: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = vec![0; step];
        loop {
            let n = f.read_at(out.len() as u64, &mut buf).unwrap();
            if n == 0 {
                return out;
            }
            out.extend_from_slice(&buf[..n]);
        }
    }

    #[test]
    fn reading_front_to_back_is_one_request() {
        let data = content((1 << 20) + 123);
        let srv = Server::new(ranged(Arc::clone(&data), |_| "\"v1\"".into()));
        let c = client();
        let f = c.open(&srv.url("/f.bin")).unwrap();
        assert!(f.ranged());
        assert_eq!(f.size(), data.len() as u64);
        assert_eq!(read_all(&f, 4096), *data);
        assert_eq!(read_all(&f, 100_000), *data, "again, from the cache");
        let reqs = srv.requests();
        assert_eq!(reqs.len(), 1, "{reqs:?}");
        assert_eq!(reqs[0].h("range"), Some("bytes=0-"));
        assert_eq!(reqs[0].h("user-agent"), Some("nixvm"));
        assert!(reqs[0].h("cookie").is_none() && reqs[0].h("authorization").is_none());
        assert_eq!(c.fetched(), data.len() as u64);
        assert_eq!(c.requests(), 1);
    }

    #[test]
    fn a_jump_under_read_through_reads_on() {
        let data = content(1 << 20);
        let srv = Server::new(ranged(Arc::clone(&data), |_| "\"v1\"".into()));
        let f = client().open(&srv.url("/f")).unwrap();
        let mut b = [0; 16];
        f.read_at(0, &mut b).unwrap(); // the stream is now at CHUNK
        let at = CHUNK + READ_THROUGH - 1;
        assert_eq!(f.read_at(at, &mut b).unwrap(), 16);
        assert_eq!(b[..], data[at as usize..at as usize + 16]);
        assert_eq!(srv.requests().len(), 1, "read through, no new request");
    }

    #[test]
    fn a_jump_of_read_through_or_more_is_a_new_request() {
        let data = content(1 << 20);
        let srv = Server::new(ranged(Arc::clone(&data), |_| "\"v1\"".into()));
        let f = client().open(&srv.url("/f")).unwrap();
        let mut b = [0; 16];
        f.read_at(0, &mut b).unwrap();
        let at = CHUNK + READ_THROUGH;
        assert_eq!(f.read_at(at, &mut b).unwrap(), 16);
        assert_eq!(b[..], data[at as usize..at as usize + 16]);
        let reqs = srv.requests();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[1].h("range"), Some(&*format!("bytes={at}-")));
        assert_eq!(reqs[1].h("if-range"), Some("\"v1\""));
    }

    #[test]
    fn to_the_end_and_back() {
        let data = content(4 << 20);
        let size = data.len() as u64;
        let srv = Server::new(ranged(Arc::clone(&data), |_| "\"v1\"".into()));
        let c = client();
        let f = c.open(&srv.url("/v.mp4")).unwrap();
        let mut b = vec![0; 4096];
        f.read_at(0, &mut b).unwrap();
        // ffprobe's look at an index at the end: a second stream.
        assert_eq!(f.read_at(size - 100, &mut b).unwrap(), 100);
        assert_eq!(b[..100], data[data.len() - 100..]);
        assert_eq!(srv.requests().len(), 2);
        // Back at the start: the cache, then the first stream reads on.
        f.read_at(4096, &mut b).unwrap();
        f.read_at(CHUNK, &mut b).unwrap();
        assert_eq!(b[..], data[CHUNK as usize..CHUNK as usize + 4096]);
        assert_eq!(srv.requests().len(), 2);
        // Backwards, past what's cached: a new stream (the oldest dropped).
        f.read_at(size - 3 * CHUNK, &mut b).unwrap();
        f.read_at(size / 2, &mut b).unwrap();
        assert_eq!(b[..], data[data.len() / 2..data.len() / 2 + 4096]);
        let reqs = srv.requests();
        assert_eq!(reqs.len(), 4, "{reqs:?}");
        assert_eq!(reqs[3].h("range"), Some(&*format!("bytes={}-", size / 2)));
        assert!(c.fetched() < 6 * CHUNK, "{} fetched", c.fetched());
    }

    #[test]
    fn a_server_without_ranges_is_read_whole() {
        let data = content(300_000);
        let d = Arc::clone(&data);
        let srv = Server::new(move |_, _| reply("200 OK", &[], &d));
        let c = client();
        let f = c.open(&srv.url("/x.png")).unwrap();
        assert!(!f.ranged());
        assert_eq!(read_all(&f, 65_536), *data);
        assert_eq!(srv.requests().len(), 1);
        assert_eq!(c.fetched(), data.len() as u64);
        let e = client()
            .max_whole(100_000)
            .open(&srv.url("/x.png"))
            .unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::FileTooLarge);
        let e = client()
            .max_fetch(100_000)
            .open(&srv.url("/x.png"))
            .unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::FileTooLarge);
    }

    #[test]
    fn a_file_that_changes_is_an_error_not_a_mix() {
        let data = content(1 << 20);
        // A new ETag after the first request; If-Range honored.
        let srv = Server::new(ranged(Arc::clone(&data), |n| format!("\"v{}\"", n.min(2))));
        let c = client();
        let f = c.open(&srv.url("/f")).unwrap();
        let mut b = [0; 16];
        f.read_at(0, &mut b).unwrap();
        let e = f.read_at(900_000, &mut b).unwrap_err();
        assert_eq!(e.raw_os_error(), Some(EIO));
        let why = c.last_error().unwrap();
        assert!(why.contains("changed"), "{why}");

        // A server that ignores If-Range: the ETag is checked.
        let inner = ranged(Arc::clone(&data), |n| format!("\"v{}\"", n.min(2)));
        let srv = Server::new(move |req, n| {
            let mut req = req.clone();
            req.headers
                .retain(|(k, _)| !k.eq_ignore_ascii_case("if-range"));
            inner(&req, n)
        });
        let f = client().open(&srv.url("/f")).unwrap();
        f.read_at(0, &mut b).unwrap();
        let e = f.read_at(900_000, &mut b).unwrap_err();
        assert_eq!(e.raw_os_error(), Some(EIO));
    }

    #[test]
    fn a_cache_that_refuses_if_range_is_asked_again_without_it() {
        // An unquoted ETag (as Wikimedia's CDN sends), and a node that
        // answers every If-Range request with the whole file.
        let data = content(1 << 20);
        let inner = ranged(Arc::clone(&data), |_| "311f35".into());
        let srv = Server::new(move |req, n| {
            if req.h("if-range").is_some() {
                let mut whole = req.clone();
                whole
                    .headers
                    .retain(|(k, _)| !k.eq_ignore_ascii_case("range"));
                return inner(&whole, n);
            }
            inner(req, n)
        });
        let c = client();
        let f = c.open(&srv.url("/f")).unwrap();
        let mut b = [0; 16];
        f.read_at(0, &mut b).unwrap();
        assert_eq!(f.read_at(900_000, &mut b).unwrap(), 16);
        assert_eq!(b[..], data[900_000..900_016]);
        assert!(c.last_error().is_none());
        let reqs = srv.requests();
        assert_eq!(reqs.len(), 3, "{reqs:?}");
        assert!(reqs[2].h("if-range").is_none());

        // The same node, once the file did change: still an error.
        let inner = ranged(Arc::clone(&data), |n| format!("v{}", n.min(2)));
        let srv = Server::new(move |req, n| {
            let mut whole = req.clone();
            if req.h("if-range").is_some() {
                whole
                    .headers
                    .retain(|(k, _)| !k.eq_ignore_ascii_case("range"));
            }
            inner(&whole, n)
        });
        let c = client();
        let f = c.open(&srv.url("/f")).unwrap();
        f.read_at(0, &mut b).unwrap();
        assert_eq!(
            f.read_at(900_000, &mut b).unwrap_err().raw_os_error(),
            Some(EIO)
        );
        assert!(c.last_error().unwrap().contains("changed"));
    }

    #[test]
    fn last_modified_is_the_mtime_and_the_validator() {
        let data = content(1 << 20);
        let inner = ranged(data, |_| "x".into());
        let srv = Server::new(move |req, n| {
            // (The date is never stale here.)
            let mut req = req.clone();
            req.headers
                .retain(|(k, _)| !k.eq_ignore_ascii_case("if-range"));
            let r = inner(&req, n);
            let lm = "Last-Modified: Sun, 06 Nov 1994 08:49:37 GMT";
            let s = String::from_utf8_lossy(&r[..300]).into_owned();
            let at = s.find("ETag: x").unwrap();
            let mut out = r[..at].to_vec();
            out.extend_from_slice(lm.as_bytes());
            out.extend_from_slice(&r[at + 7..]);
            out
        });
        let f = client().open(&srv.url("/f")).unwrap();
        assert_eq!(f.mtime(), 784_111_777);
        let mut b = [0; 16];
        f.read_at(900_000, &mut b).unwrap();
        assert_eq!(
            srv.requests()[1].h("if-range"),
            Some("Sun, 06 Nov 1994 08:49:37 GMT")
        );
    }

    #[test]
    fn a_stream_cut_off_is_reopened() {
        let data = content(1 << 20);
        let full = ranged(Arc::clone(&data), |_| "\"v1\"".into());
        // The first response is cut off after 100 KB.
        let srv = Server::new(move |req, n| {
            let mut r = full(req, n);
            if n == 1 {
                r.truncate(100_000);
            }
            r
        });
        let f = client().open(&srv.url("/f")).unwrap();
        assert_eq!(read_all(&f, 8192), *data);
        assert_eq!(srv.requests().len(), 2);
    }

    #[test]
    fn redirects_are_followed_and_vetted() {
        let data = content(200_000);
        let file = ranged(Arc::clone(&data), |_| "\"v1\"".into());
        let srv = Server::new(move |req, n| {
            let to = |loc: &str| reply("302 Found", &[("Location", loc.to_string())], b"");
            match req.path.as_str() {
                "/a" => to("/dir/b"),
                "/dir/b" => reply("307 Temporary", &[("Location", "c?x=1".into())], b""),
                "/dir/c?x=1" => file(req, n),
                "/metadata" => to("http://169.254.169.254/latest/meta-data/"),
                "/private" => to("http://10.0.0.1/x"),
                "/v6" => to("http://[::1]/x"),
                "/file" => to("file:///etc/passwd"),
                "/ftp" => to("ftp://example.com/x"),
                "/loop" => to("/loop"),
                _ => reply("404 Not Found", &[], b""),
            }
        });
        let c = client();
        let f = c.open(&srv.url("/a")).unwrap();
        let mut b = [0; 4];
        f.read_at(199_000, &mut b).unwrap();
        assert_eq!(b[..], data[199_000..199_004]);
        assert_eq!(read_all(&f, 50_000), *data);
        // Later streams go where the redirects ended.
        let reqs = srv.requests();
        assert!(reqs.len() >= 4, "{reqs:?}");
        assert!(reqs[3..].iter().all(|r| r.path == "/dir/c?x=1"), "{reqs:?}");

        for path in [
            "/metadata",
            "/private",
            "/v6",
            "/file",
            "/ftp",
            "/loop",
            "/nope",
        ] {
            assert!(client().open(&srv.url(path)).is_err(), "{path}");
        }
        let e = client()
            .open(&srv.url("/metadata"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("169.254.169.254"), "{e}");
        let e = client().open(&srv.url("/loop")).unwrap_err().to_string();
        assert!(e.contains("redirects"), "{e}");
    }

    #[test]
    fn a_rate_limited_request_is_tried_again() {
        let data = content(300_000);
        let file = ranged(Arc::clone(&data), |_| "\"v1\"".into());
        // The open's request and the later stream's first are refused.
        let srv = Server::new(move |req, n| {
            let mid = req.h("range") != Some("bytes=0-");
            match (n, mid) {
                (1, _) => reply("429 Too Many Requests", &[("Retry-After", "0".into())], b""),
                (3, true) => reply(
                    "503 Service Unavailable",
                    &[("Retry-After", "0".into())],
                    b"",
                ),
                _ => file(req, n),
            }
        });
        let c = client();
        let f = c.open(&srv.url("/f")).unwrap();
        let mut b = [0; 4];
        f.read_at(250_000, &mut b).unwrap();
        assert_eq!(b[..], data[250_000..250_004]);
        assert_eq!(c.requests(), 4, "{:?}", srv.requests());
        assert!(c.last_error().is_none());

        // A server that keeps refusing is an error, after MAX_RETRIES.
        let srv =
            Server::new(|_, _| reply("429 Too Many Requests", &[("Retry-After", "0".into())], b""));
        let e = client().open(&srv.url("/f")).unwrap_err().to_string();
        assert!(e.contains("429"), "{e}");
        assert_eq!(srv.requests().len(), 1 + MAX_RETRIES as usize);

        // One asking to wait longer than MAX_RETRY_WAIT is one at once.
        let srv = Server::new(|_, _| {
            reply(
                "503 Service Unavailable",
                &[("Retry-After", "3600".into())],
                b"",
            )
        });
        assert!(client().open(&srv.url("/f")).is_err());
        assert_eq!(srv.requests().len(), 1);
    }

    #[test]
    fn retry_after_is_seconds_or_a_date() {
        assert_eq!(retry_after(" 7 "), Some(Duration::from_secs(7)));
        assert_eq!(
            retry_after("Wed, 21 Oct 2015 07:28:00 GMT"),
            Some(Duration::ZERO)
        );
        assert_eq!(retry_after("soon"), None);
    }

    #[test]
    fn the_default_policy_refuses_what_egress_refuses() {
        let srv = Server::new(ranged(content(1000), |_| "\"v1\"".into()));
        let p = srv.port;
        let c = UrlClient::new();
        for url in [
            format!("http://127.0.0.1:{p}/f"),
            format!("http://localhost:{p}/f"),
            format!("http://[::1]:{p}/f"),
            format!("http://[::ffff:127.0.0.1]:{p}/f"),
            format!("http://0.0.0.0:{p}/f"),
            "http://10.1.2.3/f".into(),
            "http://192.168.1.1/f".into(),
            "http://172.16.0.1/f".into(),
            "http://100.64.0.1/f".into(),
            "http://169.254.169.254/latest/meta-data/".into(),
            "http://[fe80::1]/f".into(),
            "http://[fd00::1]/f".into(),
            "http://user:pw@example.com/f".into(),
            "ftp://example.com/f".into(),
            "file:///etc/passwd".into(),
        ] {
            assert!(c.open(&url).is_err(), "{url}");
        }
        assert_eq!(srv.requests().len(), 0, "nothing reached the server");
        assert_eq!(c.fetched(), 0);
        assert!(public_address("93.184.215.14".parse().unwrap()));
        assert!(public_address(
            "2606:2800:21f:cb07:6820:80da:af6b:8b2c".parse().unwrap()
        ));
        assert!(!public_address("127.0.0.1".parse().unwrap()));
        assert!(!public_address("::ffff:10.0.0.1".parse().unwrap()));
    }

    #[test]
    fn the_budget_is_bytes_received() {
        let srv = Server::new(ranged(content(1 << 20), |_| "\"v1\"".into()));
        let c = client().max_fetch(100_000);
        let f = c.open(&srv.url("/f")).unwrap();
        let mut buf = vec![0; 8192];
        let mut off = 0;
        let e = loop {
            match f.read_at(off, &mut buf) {
                Ok(n) => off += n as u64,
                Err(e) => break e,
            }
        };
        assert_eq!(e.raw_os_error(), Some(EFBIG));
        assert!((CHUNK..=100_000).contains(&off), "{off}");
        assert!(c.fetched() <= 100_001, "{}", c.fetched());
    }

    #[test]
    fn an_empty_file() {
        let srv = Server::new(|_, _| {
            reply(
                "416 Range Not Satisfiable",
                &[("Content-Range", "bytes */0".into())],
                b"",
            )
        });
        let f = client().open(&srv.url("/empty")).unwrap();
        assert_eq!(f.size(), 0);
        assert_eq!(f.read_at(0, &mut [0; 4]).unwrap(), 0);
    }

    #[test]
    fn as_a_filesystem() {
        let data = content(150_000);
        let srv = Server::new(ranged(Arc::clone(&data), |_| "\"v1\"".into()));
        let c = client();
        let mut fs = UrlFs::new();
        fs.add("a.mp4", c.open(&srv.url("/a")).unwrap()).unwrap();
        fs.add("b.png", c.open(&srv.url("/b")).unwrap()).unwrap();
        assert!(fs.add("a.mp4", c.open(&srv.url("/a")).unwrap()).is_err());
        for bad in ["", ".", "..", "x/y"] {
            assert!(
                fs.add(bad, c.open(&srv.url("/a")).unwrap()).is_err(),
                "{bad}"
            );
        }
        let a = fs.stat("a.mp4").unwrap();
        assert_eq!(
            (a.kind, a.size, a.mode),
            (NodeKind::File, 150_000, 0o100_444)
        );
        assert_eq!(fs.stat("").unwrap().kind, NodeKind::Dir);
        assert!(fs.stat("c").is_none());
        let names: Vec<_> = fs
            .readdir("")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, ["a.mp4", "b.png"]);
        let mut b = [0; 10];
        assert_eq!(fs.read_at("/b.png", 140_000, &mut b).unwrap(), 10);
        assert_eq!(b[..], data[140_000..140_010]);
        let src = fs.page_source("a.mp4").unwrap();
        let mut page = vec![0; 4096];
        assert_eq!(src.read_at(147_456, &mut page).unwrap(), 150_000 - 147_456);
        assert_eq!(page[..2544], data[147_456..]);
        assert!(fs.write_at("a.mp4", 0, b"x").is_err());
        assert!(fs.create("new", 0o644).is_err());
        assert!(fs.check_write("a.mp4").is_err());
        assert!(fs.set_mode("a.mp4", 0o777).is_err());
    }

    #[test]
    fn parsing() {
        assert_eq!(http_date("Thu, 01 Jan 1970 00:00:00 GMT"), Some(0));
        assert_eq!(
            http_date("Sun, 06 Nov 1994 08:49:37 GMT"),
            Some(784_111_777)
        );
        assert_eq!(http_date("garbage"), None);
        // Numbers no date has, which overflowed the sums.
        for d in [
            "Sun, 9223372036854775807 Nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 9223372036854775807 08:49:37 GMT",
            "Sun, 06 Nov -9223372036854775808 08:49:37 GMT",
            "Sun, 06 Nov 1994 9223372036854775807:49:37 GMT",
            "Sun, 06 Jan 0 00:00:9223372036854775807 GMT",
            "Sun, 00 Nov 1994 08:49:37 GMT",
        ] {
            assert_eq!(http_date(d), None, "{d}");
        }
        assert!(http_date("Fri, 31 Dec 9999 23:59:60 GMT").is_some());
        assert_eq!(
            content_range("bytes 0-99/1000"),
            Some((Some((0, 99)), Some(1000)))
        );
        assert_eq!(content_range("bytes */0"), Some((None, Some(0))));
        assert_eq!(content_range("bytes 5-9/*"), Some((Some((5, 9)), None)));
        assert_eq!(content_range("items 0-1/2"), None);
        let base = rsurl::Url::parse("https://h.example:8443/a/b/c?q=1").unwrap();
        for (loc, want) in [
            ("http://o/x", "http://o/x"),
            ("//o/x", "https://o/x"),
            ("/x", "https://h.example:8443/x"),
            ("x?y", "https://h.example:8443/a/b/x?y"),
            ("?z", "https://h.example:8443/a/b/c?z"),
        ] {
            assert_eq!(join(&base, loc).as_deref(), Some(want), "{loc}");
        }
        assert_eq!(join(&base, "/x y"), None);
    }
}
