//! Guest root images: resolve a name → a local squashfs file, downloading and
//! verifying it into a content-addressed cache on first use.
//!
//! Default image is a minimal Alpine root as a squashfs. Images are identified
//! by `(distro, version, arch)` and pinned by digest so runs are reproducible
//! and the download is verified.
//!
//! Resolution order for a not-yet-cached image, see [`ImageStore::ensure`]:
//! 1. `NIXVM_IMAGE_<NAME>` environment override (a local path or URL).
//! 2. [`ImageRef::source`] (a local path, `file://` URL, or `http(s)://` URL).
//! 3. Otherwise, [`ImageError::NotCached`].
//!
//! A local path or `file://` source is always supported. An `http(s)://`
//! source needs the `fetch` cargo feature (rsurl, pure Rust), off by default
//! so the core stays dependency-free; without it, `ensure()` returns a clear
//! error explaining
//! how to enable it. SHA-256 verification (when [`ImageRef::sha256`] is
//! pinned) is purecrypto's, which every build links anyway, so it's
//! available in every build.
//!
//! ## Root images from a registry
//!
//! With the `oci` and `fetch` features (`images` is both), `pull` takes a
//! root image from any OCI registry — Docker Hub, GHCR, Quay, a mirror such
//! as `mirror.gcr.io` — for one architecture, pinned by digest: every
//! manifest and blob is checked against the digest that names it, starting
//! from the one in the reference. Blobs are cached on disk by digest, and the
//! flattened root is cached as a squashfs file keyed by the image manifest's
//! digest, so a later boot makes no request at all (for a reference by
//! digest) and mounts the root read-only straight from that file, each part
//! of it checked against the file's own table of hashes as it is first read
//! (a damaged file is made again from the layers). `ALPINE` names the
//! official Alpine image by digest. `nixvm run --image` and
//! [`SandboxBuilder::image`](crate::sandbox::SandboxBuilder::image) start
//! from the same cache, under [`ImageStore::default_location`].
//!
//! A tool the image lacks goes in a persistent writable layer
//! ([`Overlay::persistent`](crate::fs::Overlay::persistent)): install it once
//! in a guest with network (`NIXVM_NET=host`, or the embedder's), and every
//! later guest over the same upper directory has it:
//!
//! ```no_run
//! # #[cfg(all(feature = "oci", feature = "fetch"))] {
//! use nixvm::{Arch, fs::Overlay, image, vm::Vm};
//! let lower = image::pull(image::ALPINE, Arch::X86_64, "/var/cache/me/images".as_ref(),
//!     image::PullOptions::default())?;
//! let root = Overlay::persistent(Box::new(lower), "/home/me/.local/share/me/upper")?;
//! // Once, with network: `apk add git make gcc musl-dev`. Later guests have them.
//! let vm = Vm::boot_root(Box::new(root), vec!["/bin/sh".into()], 1 << 30)?;
//! # }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The pull is HTTPS in pure Rust (rsurl, TLS on purecrypto with its
//! embedded CA roots; no C, no libc of its own) over the host's TCP, or the
//! embedder's `Connector`.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::abi::Arch;

#[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
pub use crate::http::{Connector, NetStream};

#[cfg(all(feature = "oci", feature = "fetch", not(target_arch = "wasm32")))]
mod local;
#[cfg(all(feature = "oci", feature = "fetch", not(target_arch = "wasm32")))]
mod pull;
// Also serves the self-update tests (src/update.rs: `oci` + `fetch`).
#[cfg(all(test, feature = "oci", feature = "fetch"))]
pub(crate) mod test_server;
#[cfg(all(feature = "oci", feature = "fetch", not(target_arch = "wasm32")))]
mod verified;
#[cfg(feature = "oci")]
pub use crate::oci::{PullPolicy, TagRecord};
#[cfg(all(feature = "oci", feature = "fetch", not(target_arch = "wasm32")))]
pub(crate) use local::restored_root;
#[cfg(all(feature = "oci", feature = "fetch", not(target_arch = "wasm32")))]
pub use local::{LocalImage, local_image};
#[cfg(all(feature = "oci", feature = "fetch", not(target_arch = "wasm32")))]
pub use pull::{
    ALPINE, CachedRoot, CachedTag, PruneOptions, Pruned, PullOptions, PullProgress, Pulled,
    cached_image_for, cached_image_platform, cached_roots, cached_tags, prune, pull, pull_image,
    pull_image_platform, pull_platform,
};

/// A 64-digit hex SHA-256.
#[must_use]
pub fn parse_hex(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

/// A request for a guest root image.
#[derive(Debug, Clone)]
pub struct ImageRef {
    pub distro: String,
    pub version: String,
    pub arch: Arch,
    /// Pinned sha256 digest of the image file. When set, [`ImageStore::ensure`]
    /// verifies any cached-or-freshly-staged file against it and refuses to
    /// hand back (or cache) a mismatching file.
    pub sha256: Option<[u8; 32]>,
    /// Where to fetch the image from if it isn't already cached: a local
    /// filesystem path, a `file://` URL, or an `http(s)://` URL (the latter
    /// needs the `fetch` feature). `None` means "cache-only, unless the
    /// `NIXVM_IMAGE_<NAME>` environment override is set".
    pub source: Option<String>,
}

impl ImageRef {
    /// The default shipped image for `arch`: minimal Alpine.
    #[must_use]
    pub fn default_for(arch: Arch) -> Self {
        Self {
            distro: "alpine".into(),
            version: "3.20".into(),
            arch,
            sha256: None,
            source: None,
        }
    }

    /// Sets the source to fetch this image from, if it isn't already cached.
    #[must_use]
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    /// Pins the expected sha256 digest of the image file.
    #[must_use]
    pub fn with_sha256(mut self, digest: [u8; 32]) -> Self {
        self.sha256 = Some(digest);
        self
    }

    /// Cache-relative filename, e.g. `alpine-3.20-aarch64.sqfs`.
    #[must_use]
    pub fn file_name(&self) -> String {
        format!(
            "{}-{}-{}.sqfs",
            self.distro,
            self.version,
            self.arch.as_str()
        )
    }

    /// The name of the `NIXVM_IMAGE_<NAME>` environment override that points
    /// at a local source for this image, e.g. `NIXVM_IMAGE_ALPINE_3_20_AARCH64`.
    #[must_use]
    pub fn env_override_name(&self) -> String {
        let file_name = self.file_name();
        let stem = file_name.strip_suffix(".sqfs").unwrap_or(&file_name);
        let mut out = String::with_capacity(stem.len() + 12);
        out.push_str("NIXVM_IMAGE_");
        for c in stem.chars() {
            out.push(if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            });
        }
        out
    }
}

#[derive(Debug)]
pub enum ImageError {
    /// Not cached, and no source (env override or [`ImageRef::source`]) was
    /// available to resolve it from.
    NotCached(Box<ImageRef>),
    /// A staged or cached file's sha256 didn't match the pinned digest. The
    /// offending file is never left in (or moved into) the cache.
    DigestMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    /// Fetching the image failed: a network/HTTP error, or (without the
    /// `fetch` feature) an `http(s)://` source that can't be fetched at all.
    Fetch(String),
    /// A filesystem operation (read, write, rename, mkdir, …) failed.
    Io(std::io::Error),
}

impl core::fmt::Display for ImageError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotCached(r) => write!(
                f,
                "image {} not in cache and has no source (set ImageRef::source, or export {}=<path-or-url>)",
                r.file_name(),
                r.env_override_name()
            ),
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "image digest mismatch: expected {}, got {}",
                hex(expected),
                hex(actual)
            ),
            Self::Fetch(msg) => write!(f, "image fetch failed: {msg}"),
            Self::Io(e) => write!(f, "image store I/O error: {e}"),
        }
    }
}

impl std::error::Error for ImageError {}

/// A local, content-addressed image cache (default: `~/.nixvm/images`).
#[derive(Debug)]
pub struct ImageStore {
    root: PathBuf,
}

impl ImageStore {
    /// The cache directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    #[must_use]
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// The default per-user cache location: `$NIXVM_CACHE/images`, else
    /// `~/.nixvm/images` — or, without a usable home directory,
    /// `$XDG_CACHE_HOME/nixvm/images`, else a private `nixvm-<uid>/images`
    /// in the temporary directory (made mode 0700 and used only if it's this
    /// user's alone).
    #[must_use]
    pub fn default_location() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let root = crate::cachedir::root();
        #[cfg(target_arch = "wasm32")]
        let root =
            crate::env::var("NIXVM_CACHE").map_or_else(|| PathBuf::from(".nixvm"), PathBuf::from);
        Self::new(root.join("images"))
    }

    /// The path an image would live at once cached.
    #[must_use]
    pub fn path_for(&self, image: &ImageRef) -> PathBuf {
        self.root.join(image.file_name())
    }

    /// Ensure `image` is present locally, resolving and verifying it if
    /// needed; return its cached path.
    ///
    /// If a pinned digest is present and the cached file already matches it,
    /// this does no work beyond a hash of the existing file. Otherwise the
    /// image is resolved from its source (a local path, `file://` URL, or,
    /// with the `fetch` feature, an `http(s)://` URL), staged into a temp
    /// file next to the cache, digest-verified if pinned, and atomically
    /// renamed into place. A digest mismatch is refused and never cached, and
    /// so is an `http://` source without a pinned digest (nothing would check
    /// what it sent); a download stops at 64 GiB.
    pub fn ensure(&self, image: &ImageRef) -> Result<PathBuf, ImageError> {
        let path = self.path_for(image);

        if path.exists() {
            match &image.sha256 {
                None => return Ok(path),
                Some(expected) => {
                    if hash_file(&path)? == *expected {
                        return Ok(path);
                    }
                    // Cached file doesn't match a pinned digest (stale or
                    // corrupt); fall through and re-stage from source.
                }
            }
        }

        let source =
            resolve_source(image).ok_or_else(|| ImageError::NotCached(Box::new(image.clone())))?;

        std::fs::create_dir_all(&self.root).map_err(ImageError::Io)?;

        let tmp_path = temp_path(&self.root, &image.file_name());
        let _cleanup = TempGuard(&tmp_path);

        let digest = match source {
            Source::Local(src) => stage_local(&src, &tmp_path)?,
            // Nothing checks what comes over plain http unless a digest
            // does: anyone on the way could change it, and it would be kept.
            Source::Http(url) if image.sha256.is_none() && !is_https(&url) => {
                return Err(ImageError::Fetch(format!(
                    "{url}: an image over plain http needs a pinned digest to check it against"
                )));
            }
            Source::Http(url) => stage_http(&url, &tmp_path)?,
        };

        if let Some(expected) = &image.sha256
            && digest != *expected
        {
            return Err(ImageError::DigestMismatch {
                expected: *expected,
                actual: digest,
            });
        }

        std::fs::rename(&tmp_path, &path).map_err(ImageError::Io)?;

        Ok(path)
    }
}

/// How [`fetch_with`] downloads.
#[cfg(all(feature = "oci", feature = "fetch"))]
#[derive(Default)]
pub struct FetchOptions<'a> {
    /// Opens the connections: the host's TCP when `None`.
    pub connector: Option<std::sync::Arc<dyn Connector>>,
    /// A PEM file of CA certificates to trust *instead of* the embedded
    /// roots — a mirror behind a private CA.
    pub ca_bundle: Option<String>,
    /// A directory of PEM CA certificates to trust *besides* them.
    pub ca_path: Option<String>,
    /// A proxy, curl-style: `http://host:port`, `socks5h://host:port`.
    pub proxy: Option<String>,
    /// Hears (bytes so far, total when known) as the download goes.
    pub progress: Option<&'a mut dyn FnMut(u64, Option<u64>)>,
    /// Hash an already-cached image again before using it. By default the
    /// cache is trusted: a file is only ever put there once its digest checked
    /// out, under a name that carries the digest.
    pub reverify: bool,
}

#[cfg(all(feature = "oci", feature = "fetch"))]
impl core::fmt::Debug for FetchOptions<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FetchOptions")
            .field("connector", &self.connector.is_some())
            .field("ca_bundle", &self.ca_bundle)
            .field("ca_path", &self.ca_path)
            .field("proxy", &self.proxy)
            .field("progress", &self.progress.is_some())
            .field("reverify", &self.reverify)
            .finish()
    }
}

/// Download `image` into `cache_dir` unless it's already there, verify it
/// against its pinned digest, and open it to mount: a read-only squashfs
/// served straight from the cached file. For an image published as a squashfs
/// at a URL of the embedder's choosing; for one in an OCI registry, see
/// [`pull`].
///
/// The image's source is its `NIXVM_IMAGE_<NAME>` override, else
/// [`ImageRef::source`]: an `http(s)://` URL, a `file://` URL or a path.
///
/// # Errors
/// The image has no pinned digest or no source, the download fails, what
/// arrived doesn't match the digest (nothing is cached then), or the file
/// isn't a squashfs.
#[cfg(all(feature = "oci", feature = "fetch"))]
pub fn fetch(image: &ImageRef, cache_dir: &Path) -> Result<crate::fs::FsToolMount, ImageError> {
    fetch_with(image, cache_dir, FetchOptions::default())
}

/// [`fetch`], downloading as `opts` says.
///
/// # Errors
/// As [`fetch`].
#[cfg(all(feature = "oci", feature = "fetch"))]
pub fn fetch_with(
    image: &ImageRef,
    cache_dir: &Path,
    opts: FetchOptions<'_>,
) -> Result<crate::fs::FsToolMount, ImageError> {
    let path = fetch_file(image, cache_dir, opts)?;
    crate::fs::FsToolMount::open_squashfs(&path).map_err(ImageError::Io)
}

/// [`fetch_with`] without opening the image: the verified file's path in
/// `cache_dir`, `<name>-<version>-<arch>.<first 16 digits of its digest>.sqfs`.
///
/// # Errors
/// As [`fetch`], but for opening the image.
#[cfg(all(feature = "oci", feature = "fetch"))]
pub fn fetch_file(
    image: &ImageRef,
    cache_dir: &Path,
    opts: FetchOptions<'_>,
) -> Result<PathBuf, ImageError> {
    let Some(expected) = image.sha256 else {
        return Err(ImageError::Fetch(format!(
            "{} has no pinned digest to verify it against",
            image.file_name()
        )));
    };
    let stem = image.file_name();
    let stem = stem.strip_suffix(".sqfs").unwrap_or(&stem);
    let path = cache_dir.join(format!("{stem}.{}.sqfs", &hex(&expected)[..16]));
    if path.is_file() {
        if !opts.reverify || hash_file(&path)? == expected {
            return Ok(path);
        }
        std::fs::remove_file(&path).map_err(ImageError::Io)?;
    }
    let source =
        resolve_source(image).ok_or_else(|| ImageError::NotCached(Box::new(image.clone())))?;
    std::fs::create_dir_all(cache_dir).map_err(ImageError::Io)?;
    let tmp = temp_path(cache_dir, &image.file_name());
    let _cleanup = TempGuard(&tmp);
    let digest = match source {
        Source::Local(src) => stage_local(&src, &tmp)?,
        Source::Http(url) => {
            let http = crate::http::Http {
                connector: opts.connector,
                ca_bundle: opts.ca_bundle,
                ca_path: opts.ca_path,
                proxy: opts.proxy,
            };
            let mut quiet = |_: u64, _: Option<u64>| {};
            download(&http, &url, &tmp, opts.progress.unwrap_or(&mut quiet))?
        }
    };
    if digest != expected {
        return Err(ImageError::DigestMismatch {
            expected,
            actual: digest,
        });
    }
    std::fs::rename(&tmp, &path).map_err(ImageError::Io)?;
    Ok(path)
}

/// The most bytes an image download may be: a server may send for ever,
/// and what it sends is written to the disk before it is checked.
#[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
const MAX_DOWNLOAD_BYTES: u64 = 64 << 30;

/// Whether `url` is `https://…`.
fn is_https(url: &str) -> bool {
    url.get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
}

/// Download `url` into the new file `tmp`; the SHA-256 of what arrived. At
/// most [`MAX_DOWNLOAD_BYTES`].
#[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
fn download(
    http: &crate::http::Http,
    url: &str,
    tmp: &Path,
    progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<[u8; 32], ImageError> {
    let mut file = std::io::BufWriter::with_capacity(
        256 << 10,
        std::fs::File::create(tmp).map_err(ImageError::Io)?,
    );
    let mut hasher = Sha256::new();
    let mut room = MAX_DOWNLOAD_BYTES;
    let reply = http
        .get_to(
            url,
            &[],
            &mut |b| {
                room = room.checked_sub(b.len() as u64).ok_or_else(|| {
                    std::io::Error::other(format!("an image over {MAX_DOWNLOAD_BYTES} bytes"))
                })?;
                hasher.update(b);
                file.write_all(b)
            },
            progress,
        )
        .map_err(ImageError::Fetch)?;
    if reply.status != 200 {
        return Err(ImageError::Fetch(format!(
            "GET {url}: HTTP {}",
            reply.status
        )));
    }
    let file = file
        .into_inner()
        .map_err(|e| ImageError::Io(e.into_error()))?;
    file.sync_all().map_err(ImageError::Io)?;
    Ok(hasher.finalize())
}

/// A fresh name for a file being staged into `dir`.
fn temp_path(dir: &Path, name: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    dir.join(format!(
        ".{name}.{}.{}.part",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ))
}

/// A resolved, not-yet-fetched image source.
enum Source {
    Local(PathBuf),
    Http(String),
}

fn classify_source(s: &str) -> Source {
    if s.starts_with("http://") || s.starts_with("https://") {
        Source::Http(s.to_string())
    } else if let Some(rest) = s.strip_prefix("file://") {
        Source::Local(PathBuf::from(rest))
    } else {
        Source::Local(PathBuf::from(s))
    }
}

/// Resolves where to fetch `image` from: the `NIXVM_IMAGE_<NAME>` environment
/// override takes priority over [`ImageRef::source`].
fn resolve_source(image: &ImageRef) -> Option<Source> {
    if let Some(v) = crate::env::var(&image.env_override_name())
        && !v.is_empty()
    {
        return Some(classify_source(&v));
    }
    image.source.as_deref().map(classify_source)
}

/// Removes the file at the wrapped path when dropped (best-effort cleanup for
/// a temp file that either failed to stage or was already moved away by a
/// successful rename).
struct TempGuard<'a>(&'a Path);

impl Drop for TempGuard<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.0);
    }
}

/// Copies all of `src` into `dst`, hashing the bytes as they're copied so
/// callers don't need a second pass over the file to verify a digest.
fn copy_with_hash(
    src: &mut dyn Read,
    dst: &mut dyn Write,
    hasher: &mut Sha256,
) -> std::io::Result<()> {
    let mut buf = [0u8; 16384];
    loop {
        let n = src.read(&mut buf)?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
    }
    Ok(())
}

fn stage_local(src: &Path, tmp: &Path) -> Result<[u8; 32], ImageError> {
    let mut input = std::fs::File::open(src).map_err(ImageError::Io)?;
    let mut output = std::fs::File::create(tmp).map_err(ImageError::Io)?;
    let mut hasher = Sha256::new();
    copy_with_hash(&mut input, &mut output, &mut hasher).map_err(ImageError::Io)?;
    Ok(hasher.finalize())
}

#[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
fn stage_http(url: &str, tmp: &Path) -> Result<[u8; 32], ImageError> {
    download(&crate::http::Http::default(), url, tmp, &mut |_, _| {})
}

#[cfg(not(all(feature = "fetch", not(target_arch = "wasm32"))))]
fn stage_http(url: &str, _tmp: &Path) -> Result<[u8; 32], ImageError> {
    Err(ImageError::Fetch(format!(
        "cannot fetch {url}: nixvm was built without the `fetch` feature \
         (rebuild with `--features fetch`, or set a local ImageRef::source / \
         NIXVM_IMAGE_<NAME> override instead)"
    )))
}

fn hash_file(path: &Path) -> Result<[u8; 32], ImageError> {
    let mut file = std::fs::File::open(path).map_err(ImageError::Io)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 16384];
    loop {
        let n = file.read(&mut buf).map_err(ImageError::Io)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize())
}

/// The SHA-256 of `data` (also what OCI blob digests are).
#[cfg(any(test, feature = "oci"))]
pub(crate) fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub(crate) fn hex(bytes: &[u8; 32]) -> String {
    use core::fmt::Write as _;
    let mut s = String::with_capacity(64);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// SHA-256: purecrypto's, which is linked into every build (guest
/// randomness comes from it) and uses the CPU's SHA instructions where it
/// has them (x86-64 SHA-NI, the ARMv8 `sha2` extension). What a pull, a
/// cached blob and every part of a cached root read are checked with, so its
/// speed is a start's.
pub(crate) struct Sha256(purecrypto::hash::Sha256);

impl Sha256 {
    pub(crate) fn new() -> Self {
        Self(purecrypto::hash::Digest::new())
    }

    pub(crate) fn update(&mut self, data: &[u8]) {
        purecrypto::hash::Digest::update(&mut self.0, data);
    }

    pub(crate) fn finalize(self) -> [u8; 32] {
        purecrypto::hash::Digest::finalize(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{ImageError, ImageRef, ImageStore, sha256_bytes};
    use crate::abi::Arch;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// A fresh, uniquely-named directory under the system temp dir, not yet
    /// created on disk (callers/`ensure()` create it as needed).
    fn unique_temp_path(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("nixvm-image-test-{}-{tag}-{n}", std::process::id()))
    }

    struct TempFile(PathBuf);
    impl TempFile {
        fn with_contents(tag: &str, contents: &[u8]) -> Self {
            let path = unique_temp_path(tag);
            std::fs::write(&path, contents).expect("write temp source file");
            Self(path)
        }
    }
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    struct TempCache(PathBuf);
    impl TempCache {
        fn new(tag: &str) -> Self {
            Self(unique_temp_path(tag))
        }
    }
    impl Drop for TempCache {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn sha256_matches_known_vector() {
        // NIST/FIPS test vector: SHA-256("abc").
        let digest = sha256_bytes(b"abc");
        assert_eq!(
            super::hex(&digest),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        // Empty-input vector.
        let digest = sha256_bytes(b"");
        assert_eq!(
            super::hex(&digest),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        // Fed in pieces, across block boundaries: the same as whole.
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        let mut h = super::Sha256::new();
        for piece in data.chunks(37) {
            h.update(piece);
        }
        assert_eq!(h.finalize(), sha256_bytes(&data));
        assert_eq!(
            super::hex(&sha256_bytes(&data)),
            "89f4ff56a25dd1db06a4ce6033603775d705fb96f30f8693733fef602a1ca532"
        );
    }

    #[test]
    fn local_source_populates_cache() {
        let src = TempFile::with_contents("local-src", b"local squashfs bytes");
        let cache = TempCache::new("local-cache");
        let store = ImageStore::new(cache.0.clone());
        let image = ImageRef::default_for(Arch::Aarch64)
            .with_source(src.0.to_str().expect("utf8 temp path"));

        let path = store.ensure(&image).expect("ensure succeeds");
        assert_eq!(path, store.path_for(&image));
        assert_eq!(
            std::fs::read(&path).expect("read cached file"),
            b"local squashfs bytes"
        );

        // Second call hits the cache without needing the source anymore.
        std::fs::remove_file(&src.0).expect("remove source");
        let path2 = store.ensure(&image).expect("ensure hits cache");
        assert_eq!(path, path2);
    }

    #[test]
    fn an_unpinned_image_over_plain_http_is_refused() {
        let cache = TempCache::new("unpinned-http-cache");
        let store = ImageStore::new(cache.0.clone());
        let image =
            ImageRef::default_for(Arch::X86_64).with_source("http://127.0.0.1:9/never-asked.sqfs");
        let err = store.ensure(&image).expect_err("unpinned http is refused");
        assert!(err.to_string().contains("pinned digest"), "{err}");
        assert!(!store.path_for(&image).exists());
    }

    #[test]
    fn pinned_sha256_matching_succeeds() {
        let contents = b"pinned content example";
        let digest = sha256_bytes(contents);
        let src = TempFile::with_contents("pin-ok-src", contents);
        let cache = TempCache::new("pin-ok-cache");
        let store = ImageStore::new(cache.0.clone());
        let image = ImageRef::default_for(Arch::X86_64)
            .with_source(format!("file://{}", src.0.display()))
            .with_sha256(digest);

        let path = store
            .ensure(&image)
            .expect("digest matches, ensure succeeds");
        assert!(path.exists());
        assert_eq!(std::fs::read(&path).expect("read"), contents);
    }

    #[test]
    fn mismatched_sha256_rejected_and_not_cached() {
        let contents = b"some content that will not match";
        let src = TempFile::with_contents("pin-bad-src", contents);
        let cache = TempCache::new("pin-bad-cache");
        let store = ImageStore::new(cache.0.clone());
        let wrong_digest = [0u8; 32];
        let image = ImageRef::default_for(Arch::Aarch64)
            .with_source(src.0.to_str().expect("utf8 temp path"))
            .with_sha256(wrong_digest);

        let err = store
            .ensure(&image)
            .expect_err("digest mismatch must error");
        assert!(
            matches!(err, ImageError::DigestMismatch { .. }),
            "expected DigestMismatch, got {err:?}"
        );
        assert!(
            !store.path_for(&image).exists(),
            "mismatching content must not be cached"
        );
    }

    #[test]
    #[cfg(not(feature = "fetch"))]
    fn http_source_without_fetch_feature_errors() {
        let cache = TempCache::new("http-no-fetch-cache");
        let store = ImageStore::new(cache.0.clone());
        let image = ImageRef::default_for(Arch::Aarch64)
            .with_source("http://example.invalid/does-not-matter.sqfs");

        let err = store
            .ensure(&image)
            .expect_err("no fetch feature must error");
        assert!(
            matches!(err, ImageError::Fetch(_)),
            "expected Fetch error, got {err:?}"
        );
        assert!(!store.path_for(&image).exists());
    }
}

/// [`fetch`] against a fixture image: from a file, over HTTP and over HTTPS
/// from a server on loopback.
#[cfg(all(test, feature = "oci", feature = "fetch"))]
mod fetch_tests {
    use super::test_server::{Req, Resp, To, pem, self_signed, serve};
    use super::{FetchOptions, ImageError, ImageRef, fetch_with, hex};
    use crate::abi::Arch;
    use crate::fs::MountFs;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A small squashfs made by `mksquashfs -comp gzip`.
    const TINY: &[u8] = include_bytes!("../tests/data/tiny.sqfs");

    pub(super) struct TempDir(pub PathBuf);
    impl TempDir {
        pub(super) fn new(tag: &str) -> Self {
            static N: AtomicUsize = AtomicUsize::new(0);
            let p = std::env::temp_dir().join(format!(
                "nixvm-fetch-{tag}-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&p);
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn tiny_ref(source: String) -> ImageRef {
        ImageRef {
            distro: "tiny".into(),
            version: "1".into(),
            arch: Arch::X86_64,
            sha256: Some(super::sha256_bytes(TINY)),
            source: Some(source),
        }
    }

    fn check_mounts(mut fs: crate::fs::FsToolMount) {
        let mut buf = [0u8; 64];
        let n = fs.read_at("etc/alpine-release", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"3.99.0\n");
        assert_eq!(fs.readlink("bin/sh").unwrap(), "busybox");
    }

    /// Cache files (not the in-progress ones) in `dir`.
    pub(super) fn cached(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .map(|d| {
                d.filter_map(|e| e.ok()?.file_name().into_string().ok())
                    .collect()
            })
            .unwrap_or_default();
        v.sort();
        v
    }

    #[test]
    fn a_local_image_is_verified_cached_and_opened() {
        let src = TempDir::new("src");
        std::fs::create_dir_all(&src.0).unwrap();
        let file = src.0.join("tiny.sqfs");
        std::fs::write(&file, TINY).unwrap();
        let cache = TempDir::new("cache");
        let img = tiny_ref(file.display().to_string());
        check_mounts(fetch_with(&img, &cache.0, FetchOptions::default()).unwrap());
        let name = format!(
            "tiny-1-x86_64.{}.sqfs",
            &hex(&super::sha256_bytes(TINY))[..16]
        );
        assert_eq!(cached(&cache.0), vec![name]);
        // From the cache: the source can go.
        std::fs::remove_file(&file).unwrap();
        check_mounts(fetch_with(&img, &cache.0, FetchOptions::default()).unwrap());
        // A damaged cache is caught when asked to look (and then, with the
        // source gone, there's nothing to fetch it from).
        let path = cache.0.join(&cached(&cache.0)[0]);
        std::fs::write(&path, b"not a squashfs").unwrap();
        let opts = FetchOptions {
            reverify: true,
            ..FetchOptions::default()
        };
        let err = fetch_with(&img, &cache.0, opts).unwrap_err();
        assert!(matches!(err, ImageError::Io(_)), "{err:?}");
        assert_eq!(cached(&cache.0), Vec::<String>::new());
        // An unpinned image isn't fetched at all.
        let mut unpinned = img.clone();
        unpinned.sha256 = None;
        assert!(matches!(
            fetch_with(&unpinned, &cache.0, FetchOptions::default()),
            Err(ImageError::Fetch(_))
        ));
    }

    /// Serves `body` at `/dir/tiny.sqfs?sig=x`, behind a redirect from `/r`.
    fn handler(body: &'static [u8], chunked: bool) -> Arc<dyn Fn(&Req) -> Resp + Send + Sync> {
        Arc::new(move |r: &Req| match r.path.as_str() {
            "/r" => Resp::status(302).with("Location", "/dir/tiny.sqfs?sig=x"),
            "/dir/tiny.sqfs?sig=x" => Resp {
                chunked,
                ..Resp::ok(body)
            },
            _ => Resp::status(404),
        })
    }

    #[test]
    fn an_image_downloads_over_http_through_a_redirect() {
        let srv = serve(None, handler(TINY, true));
        let cache = TempDir::new("http");
        let img = tiny_ref(format!("http://{}/r", srv.addr));
        let mut seen = Vec::new();
        let mut progress = |n: u64, total: Option<u64>| seen.push((n, total));
        let opts = FetchOptions {
            progress: Some(&mut progress),
            ..FetchOptions::default()
        };
        check_mounts(fetch_with(&img, &cache.0, opts).unwrap());
        assert_eq!(srv.take_log(), ["/r", "/dir/tiny.sqfs?sig=x"]);
        assert_eq!(seen.last().map(|s| s.0), Some(TINY.len() as u64));
        // Cached: no more requests.
        check_mounts(fetch_with(&img, &cache.0, FetchOptions::default()).unwrap());
        assert_eq!(srv.take_log(), Vec::<String>::new());
    }

    #[test]
    fn a_download_that_does_not_match_its_digest_is_not_kept() {
        let srv = serve(None, handler(b"something else entirely", false));
        let cache = TempDir::new("mismatch");
        let img = tiny_ref(format!("http://{}/r", srv.addr));
        let err = fetch_with(&img, &cache.0, FetchOptions::default()).unwrap_err();
        assert!(matches!(err, ImageError::DigestMismatch { .. }), "{err:?}");
        assert_eq!(cached(&cache.0), Vec::<String>::new());
        let missing = tiny_ref(format!("http://{}/nope", srv.addr));
        let err = fetch_with(&missing, &cache.0, FetchOptions::default()).unwrap_err();
        assert!(err.to_string().contains("HTTP 404"), "{err}");
        assert_eq!(cached(&cache.0), Vec::<String>::new());
    }

    #[test]
    fn an_image_downloads_over_https() {
        let (cert, key) = self_signed(&["images.test"]);
        let srv = serve(Some((cert.clone(), key)), handler(TINY, false));
        let to = Arc::new(To(srv.addr));
        let img = tiny_ref("https://images.test/r".into());

        // Not trusted by the embedded roots alone.
        let cache = TempDir::new("https-untrusted");
        let opts = FetchOptions {
            connector: Some(to.clone()),
            ..FetchOptions::default()
        };
        let err = fetch_with(&img, &cache.0, opts).unwrap_err();
        assert!(matches!(err, ImageError::Fetch(_)), "{err}");
        assert_eq!(cached(&cache.0), Vec::<String>::new());

        // Trusted once its certificate is.
        let cache = TempDir::new("https");
        std::fs::create_dir_all(&cache.0).unwrap();
        let ca = cache.0.join("ca.pem");
        std::fs::write(&ca, pem(&cert)).unwrap();
        let opts = FetchOptions {
            connector: Some(to),
            ca_bundle: Some(ca.display().to_string()),
            ..FetchOptions::default()
        };
        check_mounts(fetch_with(&img, &cache.0, opts).unwrap());
    }
}
