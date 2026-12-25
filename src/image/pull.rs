//! Root images from OCI registries: [`pull`] an image for one architecture,
//! keep it on disk, and mount it read-only from there (see [`pull`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use super::{Connector, verified};
use crate::abi::Arch;
use crate::fs::FsToolMount;
use crate::http::Http;
use crate::oci::fetch::{Driver, Remove, blob_path, temp_next_to};
use crate::oci::{
    ImageConfig, MAX_TAG_RECORD, OciError, Platform, Pull, PullPolicy, Reference, TagRecord,
    decompress_layers, flatten,
};

/// The official Alpine Linux image, 3.22, by the digest of its multi-platform
/// index on Docker Hub (as `docker buildx imagetools inspect alpine:3.22`
/// showed it): x86-64 and arm64 among its platforms, and 32-bit ARM's
/// `linux/arm/v7` and `linux/arm/v6` ([`pull_platform`] with
/// [`Platform::ArmV7`]); the index pins each. The same content is on
/// Google's Docker Hub mirror as
/// `mirror.gcr.io/library/alpine@sha256:49340b34…`, for when Docker Hub's
/// anonymous rate limit bites.
pub const ALPINE: &str = "docker.io/library/alpine:3.22@sha256:49340b346798875b5592e5d420241f2f9cfba5f47e62ebb1446a1b34734e898f";

/// How far a [`pull`] has got.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PullProgress {
    /// Layers fetched (or found in the cache), and how many there are.
    pub layers_done: usize,
    pub layers: usize,
    /// Compressed layer bytes fetched or found, and the total the manifest
    /// gives.
    pub bytes: u64,
    pub total_bytes: u64,
}

/// How [`pull`] reaches the registry.
#[derive(Default)]
pub struct PullOptions<'a> {
    /// Opens the connections: the host's TCP when `None`.
    pub connector: Option<Arc<dyn Connector>>,
    /// A PEM file of CA certificates to trust *instead of* the embedded
    /// roots — a registry behind a private CA.
    pub ca_bundle: Option<String>,
    /// A directory of PEM CA certificates to trust *besides* them.
    pub ca_path: Option<String>,
    /// A proxy, curl-style: `http://host:port`, `socks5h://host:port`.
    pub proxy: Option<String>,
    /// `(user, password or token)`, for a private image or a higher rate
    /// limit: never sent over plain `http` but to this machine, and only to
    /// the registry `NIXVM_REGISTRY_HOST` names when that is set (else to
    /// whichever the reference says, see
    /// [`Pull::with_credentials`](crate::oci::Pull::with_credentials)).
    pub credentials: Option<(String, String)>,
    /// Talk to this registry (`https://mirror.example`) instead of the one
    /// the reference names: a mirror or a pull-through cache. The digests
    /// are checked all the same.
    pub registry_base: Option<String>,
    /// Whether the registry is asked what a tag names when the cache has an
    /// answer already ([`PullPolicy::Missing`], the default: it isn't).
    pub policy: PullPolicy,
    /// Hears how far the pull has got, as it goes.
    pub progress: Option<&'a mut dyn FnMut(PullProgress)>,
}

impl core::fmt::Debug for PullOptions<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PullOptions")
            .field("connector", &self.connector.is_some())
            .field("ca_bundle", &self.ca_bundle)
            .field("ca_path", &self.ca_path)
            .field("proxy", &self.proxy)
            .field("credentials", &self.credentials.as_ref().map(|c| &c.0))
            .field("registry_base", &self.registry_base)
            .field("policy", &self.policy)
            .field("progress", &self.progress.is_some())
            .finish()
    }
}

/// A pulled image, flattened into a root on disk.
#[derive(Debug, Clone)]
pub struct Pulled {
    /// The image as named.
    pub reference: Reference,
    /// The digest of the image manifest for the architecture pulled.
    pub manifest_digest: String,
    /// The image's config: its environment, entrypoint, user….
    pub config: ImageConfig,
    /// The root filesystem: a squashfs file in the cache, followed by the
    /// table it is checked against.
    pub path: PathBuf,
}

impl Pulled {
    /// Open the root to mount: read-only, served from its file, each 64 KiB
    /// of it checked against the file's table of hashes the first time it
    /// is read. A part that no longer matches (a damaged file) is made
    /// again from the image's layers in the cache, without the network;
    /// where it can't be, reading it fails and the file is removed, for
    /// the next [`pull`] to make it again.
    ///
    /// # Errors
    /// The file can't be opened, isn't the root of this image whole (pull
    /// it again), or isn't a squashfs.
    pub fn open(&self) -> std::io::Result<FsToolMount> {
        open_root(&self.path, &self.manifest_digest, None)
    }
}

/// Open the root at `path` (`<cache>/roots/<hex>.sqfs`), kept under `key`
/// (a manifest's digest, or what a local image's layers are keyed by:
/// [`super::local_image`]), as [`Pulled::open`] does. A part of it that no
/// longer matches its table is made again by `repair`; without one, from
/// the layers the file says it was flattened from, in the cache's blobs.
pub(super) fn open_root(
    path: &Path,
    key: &str,
    repair: Option<verified::Repair>,
) -> std::io::Result<FsToolMount> {
    let manifest = digest_bytes(key)
        .ok_or_else(|| std::io::Error::other("the manifest digest isn't a sha256"))?;
    let sealed = verified::open(path, &manifest)?;
    let repair = repair.unwrap_or_else(|| {
        let layers: Vec<String> = sealed
            .layers
            .iter()
            .map(|l| format!("sha256:{}", crate::image::hex(l)))
            .collect();
        let (path, digest) = (path.to_path_buf(), key.to_string());
        // `<cache>/roots/<hex>.sqfs`: the layers are in `<cache>/blobs`.
        let blobs = path
            .parent()
            .and_then(Path::parent)
            .map(|c| c.join("blobs"));
        Box::new(move || match &blobs {
            Some(blobs) => build_root(blobs, &layers, &digest, &path)
                .map_err(|e| std::io::Error::other(e.to_string())),
            None => Err(std::io::Error::other("no cache directory")),
        })
    });
    let dev = verified::Verified::new(sealed, path, manifest).repair_with(repair);
    FsToolMount::open_squashfs_dev(Box::new(dev))
}

/// `sha256:<hex>` as its 32 bytes.
pub(super) fn digest_bytes(digest: &str) -> Option<[u8; 32]> {
    crate::image::parse_hex(digest.strip_prefix("sha256:")?)
}

/// Where the root of manifest `digest` is kept in `cache_dir`.
pub(super) fn root_path(cache_dir: &Path, digest: &str) -> PathBuf {
    let hex = digest.strip_prefix("sha256:").unwrap_or(digest);
    cache_dir.join("roots").join(format!("{hex}.sqfs"))
}

/// Whether `path` holds the root of manifest `digest`, whole.
pub(super) fn root_is_whole(path: &Path, digest: &str) -> bool {
    digest_bytes(digest).is_some_and(|m| verified::open(path, &m).is_ok())
}

/// Flatten `layers` (digests, bottom first; their blobs in `blobs`) into the
/// root of manifest `digest` at `path`: a squashfs with its table, written
/// under another name and moved into place whole.
fn build_root(blobs: &Path, layers: &[String], digest: &str, path: &Path) -> Result<(), OciError> {
    let ids = root_ids(layers, digest)?;
    // What is read from the cache is checked like what comes off the
    // network: a layer is used only if it matches its digest.
    // (Together within what this machine can hold: `decompress_layers`.)
    let tars = decompress_layers(layers.iter().map(|d| {
        let blob = std::fs::read(blob_path(blobs, d))?;
        crate::oci::verify(d, &blob)?;
        Ok(blob)
    }))?;
    write_root(tars, &ids, path)
}

/// What a root's file says it is: the 32 bytes of what it is kept under,
/// and of each layer it was flattened from, bottom first.
pub(super) type RootIds = ([u8; 32], Vec<[u8; 32]>);

/// `key` (what a root is kept under) and `layers` (what names each layer it
/// is flattened from) as a root's file records them.
///
/// # Errors
/// [`OciError::Manifest`] for one that isn't a `sha256:` digest.
pub(super) fn root_ids(layers: &[String], key: &str) -> Result<RootIds, OciError> {
    let id = |d: &str| {
        digest_bytes(d).ok_or_else(|| OciError::Manifest(format!("unsupported digest {d}")))
    };
    Ok((
        id(key)?,
        layers.iter().map(|d| id(d)).collect::<Result<_, _>>()?,
    ))
}

/// Flatten `tars` (layers uncompressed, bottom first, each one checked
/// against what names it) into the root `ids` says, at `path`: a squashfs
/// with its table, written under another name and moved into place whole.
pub(super) fn write_root(tars: Vec<Vec<u8>>, ids: &RootIds, path: &Path) -> Result<(), OciError> {
    let (manifest, ids) = ids;
    let tar = flatten(&tars)?;
    drop(tars);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = temp_next_to(path);
    let _cleanup = Remove(&tmp);
    FsToolMount::write_squashfs(&tar, &tmp)?;
    drop(tar);
    // Not kept unless it opens.
    FsToolMount::open_squashfs(&tmp)?;
    verified::seal(&tmp, manifest, ids)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Pull `reference` (`alpine:3.22@sha256:…`, `ghcr.io/o/i@sha256:…`, see
/// [`ALPINE`]) for a guest of `arch` into `cache_dir`, unless it's there
/// already, and open its root to mount read-only — the lower layer of an
/// [`Overlay`](crate::fs::Overlay), whose upper may be a host directory that
/// outlives the guest ([`Overlay::persistent`](crate::fs::Overlay::persistent)).
///
/// The pull is [`crate::oci::Pull`] driven over rsurl (pure Rust), so every
/// manifest and blob is checked against the digest that names it — starting
/// from the one in the reference, when it has one:
/// `alpine:3.22@sha256:<index digest>`
/// pins the platform index, the index pins each platform's manifest, which
/// pins the config and layers. A reference by tag alone (`alpine:3.22`) works
/// too, but only a digest pins it: a tag can be moved to other content. What
/// the registry said a tag names is remembered ([`TagRecord`]), and
/// [`PullOptions::policy`] says whether it is asked again
/// ([`PullPolicy::Missing`], the default: not while the image it named is
/// still here, so a start by tag makes no request either).
///
/// The cache directory holds:
///
/// * `blobs/sha256/<hex>` — every manifest, config and layer, as the registry
///   sent it (layers still compressed), under the digest that names it (what
///   a tag named, under the digest it hashes to). A layer streams to
///   disk as it downloads, hashed on the way, and only takes its name once it
///   matches its digest. A blob is checked against its digest again every
///   time it is read from there.
/// * `roots/<manifest hex>.sqfs` — the layers flattened into one root, as a
///   squashfs file, keyed by the platform manifest's digest, followed by a
///   table of the SHA-256 of each 64 KiB of it. It is made from checked
///   layers only, moved into place whole, and read back only as the table
///   says ([`Pulled::open`]); one that is cut short or otherwise not whole
///   is made again.
/// * `tags/<hex>` — what a tag named for a platform when the registry was
///   last asked, and when: a few lines of text ([`TagRecord`]), which say
///   only which digest to start from. Everything is then checked against
///   that digest as if the reference had named it, so a record that was
///   tampered with or damaged leads to content that checks or to none.
/// * `names/<hex>` — what each root was asked for as, for a listing.
///
/// A pull whose root is already there stops as soon as it knows the manifest
/// (and config): for a reference by digest that's all from `blobs/`
/// ([`cached_image_platform`]), so a later boot makes no request at all,
/// re-flattens nothing, and mounts the root from its file without reading it
/// into memory. The first pull holds the uncompressed layers and the
/// flattened tar in memory while it builds that file.
///
/// # Errors
/// The reference doesn't parse, the registry or the network fails, content
/// doesn't match its digest (nothing is cached then), the image has no build
/// for `arch`, or the cache can't be written.
pub fn pull(
    reference: &str,
    arch: Arch,
    cache_dir: &Path,
    opts: PullOptions<'_>,
) -> Result<FsToolMount, OciError> {
    pull_platform(reference, arch.into(), cache_dir, opts)
}

/// [`pull`] for `platform`: one an [`Arch`] doesn't name too, such as 32-bit
/// ARM's `linux/arm/v7`, whose root boots on [`Arch::Aarch64`]
/// ([`Platform::arch`]).
///
/// # Errors
/// As [`pull`].
pub fn pull_platform(
    reference: &str,
    platform: Platform,
    cache_dir: &Path,
    opts: PullOptions<'_>,
) -> Result<FsToolMount, OciError> {
    Ok(pull_image_platform(reference, platform, cache_dir, opts)?.open()?)
}

/// [`pull`] without opening the root: where it is, and what the image is.
///
/// # Errors
/// As [`pull`], but for opening the root.
pub fn pull_image(
    reference: &str,
    arch: Arch,
    cache_dir: &Path,
    opts: PullOptions<'_>,
) -> Result<Pulled, OciError> {
    pull_image_platform(reference, arch.into(), cache_dir, opts)
}

/// What [`pull_image_platform`] gives when `cache_dir` already holds all of
/// it — every manifest from the reference's digest down, the config, and the
/// root, whole — and `None` when it would have to ask the registry: something
/// is missing or doesn't match its digest, or the reference has no digest (a
/// tag is the registry's to say). Nothing is fetched and nothing is written.
///
/// # Errors
/// The reference doesn't parse, or what the cache holds isn't an image for
/// `platform`.
pub fn cached_image_platform(
    reference: &str,
    platform: Platform,
    cache_dir: &Path,
) -> Result<Option<Pulled>, OciError> {
    let mut p = Pull::for_platform(reference, platform)?;
    let blobs = cache_dir.join("blobs");
    while p.config().is_none() {
        let Some(digest) = p.next_request().and_then(|r| r.digest) else {
            return Ok(None);
        };
        let Ok(body) = std::fs::read(blob_path(&blobs, &digest)) else {
            return Ok(None);
        };
        if crate::oci::verify(&digest, &body).is_err() {
            return Ok(None);
        }
        p.feed(crate::oci::Response {
            status: 200,
            headers: Vec::new(),
            body,
        })?;
    }
    let (Some(digest), Some(config)) = (p.manifest_digest(), p.config()) else {
        return Ok(None);
    };
    let path = root_path(cache_dir, digest);
    if !root_is_whole(&path, digest) {
        return Ok(None);
    }
    Ok(Some(Pulled {
        reference: p.reference().clone(),
        manifest_digest: digest.to_string(),
        config: config.clone(),
        path,
    }))
}

/// What [`pull_image_platform`] gives under `policy` without asking anyone,
/// and `None` when it would ask the registry (or, under
/// [`PullPolicy::Never`], fail): [`cached_image_platform`] for a reference
/// by digest; for one by tag, unless the policy is to ask every time, the
/// image the tag named when the registry was last asked, while `cache_dir`
/// still holds all of it. Nothing is fetched and nothing is written.
///
/// # Errors
/// As [`cached_image_platform`].
pub fn cached_image_for(
    reference: &str,
    platform: Platform,
    cache_dir: &Path,
    policy: PullPolicy,
) -> Result<Option<Pulled>, OciError> {
    if let Some(pulled) = cached_image_platform(reference, platform, cache_dir)? {
        return Ok(Some(pulled));
    }
    let reference = Reference::parse(reference)?;
    if policy == PullPolicy::Always || reference.is_digest() {
        return Ok(None);
    }
    Ok(cached_tag(&reference, platform, cache_dir))
}

/// What [`cached_image_platform`] gives for the image `reference`'s tag
/// named when the registry was last asked ([`TagRecord`]), if `cache_dir`
/// has a record of that and still holds all of the image. The record only
/// says which digest to look for: everything is checked against it as for a
/// reference that named it.
fn cached_tag(reference: &Reference, platform: Platform, cache_dir: &Path) -> Option<Pulled> {
    let record = read_tag(&tag_path(cache_dir, reference, platform))?;
    if !record.is_for(reference, platform) {
        return None;
    }
    let mut pulled = cached_image_platform(&record.pinned()?, platform, cache_dir).ok()??;
    pulled.reference = reference.clone();
    Some(pulled)
}

/// Where `cache_dir` keeps the record of what `reference`'s tag named for
/// `platform`.
fn tag_path(cache_dir: &Path, reference: &Reference, platform: Platform) -> PathBuf {
    cache_dir
        .join("tags")
        .join(TagRecord::file_name(reference, platform))
}

/// The record in the file at `path`, if it holds one.
fn read_tag(path: &Path) -> Option<TagRecord> {
    use std::io::Read;
    let mut data = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take(MAX_TAG_RECORD as u64 + 1)
        .read_to_end(&mut data)
        .ok()?;
    TagRecord::parse(&data)
}

/// Record that the registry said `reference`'s tag names `digest` for
/// `platform`, now. A record that can't be written is a request more at the
/// next start.
fn note_tag(cache_dir: &Path, reference: &Reference, platform: Platform, digest: &str) {
    let record = TagRecord::new(
        reference,
        platform,
        digest,
        crate::clock::now_unix().as_secs(),
    );
    // (Only what reads back: a tag is the caller's word.)
    let text = record.encode();
    if TagRecord::parse(text.as_bytes()).as_ref() != Some(&record) {
        return;
    }
    let path = tag_path(cache_dir, reference, platform);
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let tmp = temp_next_to(&path);
    if std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// [`pull_image`] for `platform` (see [`pull_platform`]).
///
/// # Errors
/// As [`pull_image`].
pub fn pull_image_platform(
    reference: &str,
    platform: Platform,
    cache_dir: &Path,
    opts: PullOptions<'_>,
) -> Result<Pulled, OciError> {
    // All here already — or a tag the registry has named before, whose
    // image is: nobody to ask.
    if let Some(pulled) = cached_image_for(reference, platform, cache_dir, opts.policy)? {
        note_use(&pulled.path, reference, platform);
        return Ok(pulled);
    }
    let mut p = Pull::for_platform(reference, platform)?;
    if opts.policy == PullPolicy::Never {
        return Err(OciError::Fetch(format!(
            "{} ({platform}) isn't in the image cache, and the pull policy `never` keeps \
             from asking the registry for it (`nixvm pull` fetches it)",
            p.reference()
        )));
    }
    if let Some((u, pw)) = &opts.credentials {
        p.set_credentials(u, pw);
        p.credentials_host_from_env();
    }
    if let Some(b) = &opts.registry_base {
        p.set_registry_base(b);
    }
    let http = Http {
        connector: opts.connector,
        ca_bundle: opts.ca_bundle,
        ca_path: opts.ca_path,
        proxy: opts.proxy,
    };
    let blobs = cache_dir.join("blobs");
    let mut quiet = |_: PullProgress| {};
    let report = opts.progress.unwrap_or(&mut quiet);
    let mut progress = |p: &Pull, now: u64| {
        let (layers_done, layers, bytes, total_bytes) = p.progress();
        report(PullProgress {
            layers_done,
            layers,
            bytes: bytes + now,
            total_bytes,
        });
    };
    // Enough once the config is in and the root is already built: looked
    // at once, when the manifest is known.
    let whole = std::cell::Cell::new(None);
    let stop = |p: &Pull| {
        p.config().is_some()
            && p.manifest_digest().is_some_and(|d| {
                whole.get().unwrap_or_else(|| {
                    let is = root_is_whole(&root_path(cache_dir, d), d);
                    whole.set(Some(is));
                    is
                })
            })
    };
    Driver {
        http: &http,
        cache: Some(&blobs),
        layers_to_disk: true,
        progress: &mut progress,
        stop: &stop,
    }
    .drive(&mut p)?;
    let (Some(digest), Some(config)) = (p.manifest_digest(), p.config()) else {
        return Err(OciError::Fetch("the pull ended before the manifest".into()));
    };
    let path = root_path(cache_dir, digest);
    if whole.get() != Some(true) {
        if !p.is_done() {
            return Err(OciError::Fetch("the pull ended before its layers".into()));
        }
        build_root(&blobs, p.layer_digests(), digest, &path)?;
    }
    note_use(&path, reference, platform);
    if let Some(named) = p.tag_digest() {
        note_tag(cache_dir, p.reference(), platform, named);
    }
    Ok(Pulled {
        reference: p.reference().clone(),
        manifest_digest: digest.to_string(),
        config: config.clone(),
        path,
    })
}

/// How long a root's record may lag behind its last use, and how long a
/// file nothing accounts for is left alone as some other process's work in
/// progress.
const USE_GRAIN: Duration = Duration::from_secs(3600);

/// The names kept of one root.
const MAX_NAMES: usize = 32;

/// The record kept of the root at `root` (`<cache>/roots/<hex>.sqfs`), in
/// `<cache>/names/<hex>`: what it was pulled as, one `reference platform` a
/// line, and (the file's modification time) when it was last used, to the
/// hour. For [`cached_roots`] and [`prune`] only: nothing is ever looked up
/// by it.
fn names_path(root: &Path) -> PathBuf {
    let cache = root.parent().and_then(Path::parent).unwrap_or(root);
    cache
        .join("names")
        .join(root.file_stem().unwrap_or_default())
}

/// Record that the root at `root` was asked for as `reference` for
/// `platform`, now. A record that can't be written is one line less in a
/// listing.
pub(super) fn note_use(root: &Path, reference: &str, platform: Platform) {
    let path = names_path(root);
    let line = format!("{} {platform}", reference.trim());
    if line.chars().any(char::is_control) {
        return;
    }
    let mut known = std::fs::read_to_string(&path).unwrap_or_default();
    let named = known.lines().any(|l| l == line);
    let fresh = std::fs::metadata(&path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .is_some_and(|age| age < USE_GRAIN);
    if named && fresh {
        return;
    }
    if !named {
        // The newest names only: a list, not a log.
        let old = known.lines().count().saturating_sub(MAX_NAMES - 1);
        known = known
            .lines()
            .skip(old)
            .fold(String::new(), |t, l| t + l + "\n");
        known.push_str(&line);
        known.push('\n');
    }
    let text = known;
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let tmp = temp_next_to(&path);
    if std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// A root in the image cache ([`cached_roots`]).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CachedRoot {
    /// The digest of the image manifest it is the root of — or, for the
    /// root of a `docker save` archive, which has no such manifest, what
    /// its layers are keyed by ([`LocalImage::root_key`](super::LocalImage)).
    pub manifest_digest: String,
    /// Its file.
    pub path: PathBuf,
    /// The file's size.
    pub size: u64,
    /// Whether the file is whole (see [`Pulled::open`]): one that isn't is
    /// made again when next asked for.
    pub whole: bool,
    /// What it was pulled as: `reference platform`, oldest first.
    pub names: Vec<String>,
    /// When it was last pulled or started from, to the hour.
    pub last_used: Option<SystemTime>,
    /// The layers it was flattened from, bottom first.
    pub layers: Vec<String>,
}

/// What a cache remembers of a tag ([`cached_tags`]).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CachedTag {
    /// The image as named, the platform, the digest the registry gave for
    /// the tag, and when.
    pub record: TagRecord,
    /// The record's file.
    pub path: PathBuf,
    /// The manifest of the image that digest leads to for the platform
    /// ([`CachedRoot::manifest_digest`] of the root a start by the tag
    /// takes), while the cache holds all of it; `None` when it doesn't any
    /// more: the next start by the tag asks the registry again.
    pub manifest_digest: Option<String>,
}

/// The tags `cache_dir` has a record of, by name. A file under `tags/` that
/// isn't the record its name says (see [`TagRecord::parse`]) is left out.
///
/// # Errors
/// Reading the cache directory (one that isn't there holds none).
pub fn cached_tags(cache_dir: &Path) -> std::io::Result<Vec<CachedTag>> {
    let mut tags = Vec::new();
    for entry in read_dir(&cache_dir.join("tags"))? {
        let path = entry.path();
        let Some(record) = tag_in(&path) else {
            continue;
        };
        let manifest_digest = record
            .pinned()
            .and_then(|pinned| {
                cached_image_platform(&pinned, record.platform, cache_dir)
                    .ok()
                    .flatten()
            })
            .map(|p| p.manifest_digest);
        tags.push(CachedTag {
            record,
            path,
            manifest_digest,
        });
    }
    tags.sort_by(|a, b| {
        (&a.record.name, a.record.platform.to_string())
            .cmp(&(&b.record.name, b.record.platform.to_string()))
    });
    Ok(tags)
}

/// The record in the file at `path` (`<cache>/tags/<name>`), if it holds the
/// one its name says.
fn tag_in(path: &Path) -> Option<TagRecord> {
    let record = read_tag(path)?;
    let reference = Reference::parse(&record.name).ok()?;
    let name = TagRecord::file_name(&reference, record.platform);
    (path.file_name()?.to_str()? == name).then_some(record)
}

/// The roots `cache_dir` holds, most recently used first.
///
/// # Errors
/// Reading the cache directory (one that isn't there holds none).
pub fn cached_roots(cache_dir: &Path) -> std::io::Result<Vec<CachedRoot>> {
    let mut roots = Vec::new();
    for entry in read_dir(&cache_dir.join("roots"))? {
        let path = entry.path();
        let name = entry.file_name();
        let Some(hex) = name.to_str().and_then(|n| n.strip_suffix(".sqfs")) else {
            continue;
        };
        let Some(manifest) = crate::image::parse_hex(hex) else {
            continue;
        };
        let sealed = verified::open(&path, &manifest).ok();
        let names = std::fs::read_to_string(names_path(&path)).unwrap_or_default();
        roots.push(CachedRoot {
            manifest_digest: format!("sha256:{hex}"),
            size: entry.metadata().map_or(0, |m| m.len()),
            whole: sealed.is_some(),
            names: names.lines().map(str::to_string).collect(),
            last_used: std::fs::metadata(names_path(&path))
                .or_else(|_| entry.metadata())
                .and_then(|m| m.modified())
                .ok(),
            layers: sealed.map_or_else(Vec::new, |s| {
                s.layers
                    .iter()
                    .map(|l| format!("sha256:{}", crate::image::hex(l)))
                    .collect()
            }),
            path,
        });
    }
    roots.sort_by(|a, b| b.last_used.cmp(&a.last_used).then(a.path.cmp(&b.path)));
    Ok(roots)
}

/// The entries of `dir`; none if it isn't there.
fn read_dir(dir: &Path) -> std::io::Result<Vec<std::fs::DirEntry>> {
    match std::fs::read_dir(dir) {
        Ok(d) => d.collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

/// What [`prune`] removes.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct PruneOptions {
    /// Remove every root and every blob: the whole image cache.
    pub all: bool,
    /// Remove the roots not used for this long (and roots that aren't
    /// whole); `None` keeps every whole root.
    pub unused_for: Option<Duration>,
    /// Remove the compressed layers of the roots that stay, too: the root
    /// has what they held. A root that is damaged later, or a snapshot
    /// restored from the image, pulls them again.
    pub layers: bool,
}

impl PruneOptions {
    /// Remove everything ([`PruneOptions::all`]).
    #[must_use]
    pub fn all(mut self, yes: bool) -> Self {
        self.all = yes;
        self
    }

    /// Remove roots not used for `age` ([`PruneOptions::unused_for`]).
    #[must_use]
    pub fn unused_for(mut self, age: Duration) -> Self {
        self.unused_for = Some(age);
        self
    }

    /// Remove the kept roots' layers too ([`PruneOptions::layers`]).
    #[must_use]
    pub fn layers(mut self, yes: bool) -> Self {
        self.layers = yes;
        self
    }
}

/// What a [`prune`] removed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Pruned {
    /// Roots.
    pub roots: usize,
    /// Other files: blobs (layers, manifests, configs) and what was left
    /// half written.
    pub blobs: usize,
    /// The bytes they held.
    pub bytes: u64,
}

/// Remove from `cache_dir` what `opts` says, and what nothing there needs:
/// blobs no remaining root was made from or is found by (a layer, the root's
/// manifest, its config, the indexes that name it), and downloads and roots
/// left half written. A root that stays keeps what starting it without the
/// network takes ([`cached_image_platform`]), the record of each tag that
/// named it included; the record of a tag whose root is gone goes too (the
/// next start by that tag asks the registry what it names).
///
/// Another process may be pulling into the same cache: unless
/// [`PruneOptions::all`], a file no root accounts for is removed only once it
/// is an hour old.
///
/// # Errors
/// Reading the cache directory, or removing from it.
pub fn prune(cache_dir: &Path, opts: PruneOptions) -> std::io::Result<Pruned> {
    let mut done = Pruned::default();
    let remove = |path: &Path, done: &mut Pruned, root: bool| -> std::io::Result<()> {
        let size = std::fs::metadata(path).map_or(0, |m| m.len());
        match std::fs::remove_file(path) {
            Ok(()) => {}
            // Somebody else's prune got there.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        }
        done.bytes += size;
        if root {
            done.roots += 1;
        } else {
            done.blobs += 1;
        }
        Ok(())
    };
    let old = |entry: &std::fs::DirEntry| {
        entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_none_or(|age| age >= USE_GRAIN)
    };
    // Roots: those asked to go, and those not whole.
    let mut kept = Vec::new();
    for root in cached_roots(cache_dir)? {
        let unused = opts.unused_for.is_some_and(|age| {
            root.last_used
                .and_then(|t| t.elapsed().ok())
                .is_none_or(|idle| idle >= age)
        });
        if opts.all || !root.whole || unused {
            remove(&root.path, &mut done, true)?;
            let _ = std::fs::remove_file(names_path(&root.path));
        } else {
            kept.push(root);
        }
    }
    let blobs = cache_dir.join("blobs").join("sha256");
    let entries = read_dir(&blobs)?;
    // What the roots that stay were made from…
    let hex_of = |d: &str| d.strip_prefix("sha256:").map(str::to_string);
    let mut needed = std::collections::BTreeSet::new();
    for root in &kept {
        needed.extend(hex_of(&root.manifest_digest));
        if !opts.layers {
            needed.extend(root.layers.iter().filter_map(|l| hex_of(l)));
        }
    }
    // … and are found by: a manifest's config, and the indexes that name a
    // manifest (or an index) that is needed. Both are small JSON files.
    let mut documents = Vec::new();
    for entry in &entries {
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if name.starts_with('.') || entry.metadata().map_or(u64::MAX, |m| m.len()) > MAX_DOCUMENT {
            continue;
        }
        let Some(doc) = read_json(&entry.path()) else {
            continue;
        };
        let named = |v: &crate::oci::json::Value| v.str_at("digest").and_then(hex_of);
        documents.push((
            name,
            doc.get("config").and_then(named),
            doc.get("manifests")
                .map(|m| m.as_array().iter().filter_map(named).collect::<Vec<_>>())
                .unwrap_or_default(),
        ));
    }
    loop {
        let before = needed.len();
        for (name, config, manifests) in &documents {
            if needed.contains(name) {
                needed.extend(config.clone());
            } else if manifests.iter().any(|m| needed.contains(m)) {
                needed.insert(name.clone());
            }
        }
        if needed.len() == before {
            break;
        }
    }
    for entry in entries {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // A download in progress has another name until it is whole.
        let partial = name.starts_with('.');
        if (partial || !needed.contains(name.as_ref())) && (old(&entry) || (opts.all && !partial)) {
            remove(&entry.path(), &mut done, false)?;
        }
    }
    for entry in read_dir(&cache_dir.join("roots"))? {
        if entry.file_name().to_string_lossy().starts_with('.') && old(&entry) {
            remove(&entry.path(), &mut done, false)?;
        }
    }
    // Records of roots that are gone.
    for entry in read_dir(&cache_dir.join("names"))? {
        let root = root_path(cache_dir, &entry.file_name().to_string_lossy());
        if !root.exists() && (opts.all || old(&entry)) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
    // Records of tags whose image isn't all here any more (its root went
    // above, or before), and files that are no record. One being written
    // has another name until it is whole, and follows its root.
    for entry in read_dir(&cache_dir.join("tags"))? {
        let path = entry.path();
        let leads = tag_in(&path).is_some_and(|record| {
            record.pinned().is_some_and(|pinned| {
                matches!(
                    cached_image_platform(&pinned, record.platform, cache_dir),
                    Ok(Some(_))
                )
            })
        });
        if opts.all || (!leads && old(&entry)) {
            let _ = std::fs::remove_file(path);
        }
    }
    Ok(done)
}

/// No manifest, index or config is larger than this.
const MAX_DOCUMENT: u64 = 16 << 20;

/// The JSON object in the file at `path`, if it holds one.
fn read_json(path: &Path) -> Option<crate::oci::json::Value> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    // A layer is told from its first byte, unread.
    let mut first = [0u8; 1];
    file.read_exact(&mut first).ok()?;
    if first != *b"{" {
        return None;
    }
    let mut body = first.to_vec();
    file.take(MAX_DOCUMENT).read_to_end(&mut body).ok()?;
    crate::oci::json::parse(&body).ok()
}

#[cfg(test)]
mod tests {
    use super::super::test_server::{Req, Resp, Server, To, pem, self_signed, serve, serve_later};
    use super::*;
    use crate::fs::MountFs;
    use crate::oci::digest_of;
    use crate::oci::fetch::blob_path;
    use crate::oci::flatten::tests::{entry, tar};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static N: AtomicUsize = AtomicUsize::new(0);
            let p = std::env::temp_dir().join(format!(
                "nixvm-pull-{tag}-{}-{}",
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

    /// A multi-platform image, as a registry holds it: amd64, arm64, and
    /// 32-bit ARM's v6 and v7.
    struct Image {
        index: Vec<u8>,
        /// Digest → content: manifests, configs, layers.
        blobs: Blobs,
        amd64_manifest: String,
        amd64_layers: Vec<String>,
    }

    /// Digest → content.
    type Blobs = Vec<(String, Vec<u8>)>;

    /// One platform's manifest (its `/etc/alpine-release` says `name`:
    /// `amd64`, `arm/v7`, …), its blobs and its layers' digests.
    fn platform(name: &str) -> (Vec<u8>, Blobs, Vec<String>) {
        platform_saying(name, name)
    }

    /// [`platform`], with `says` in its `/etc/alpine-release`.
    fn platform_saying(name: &str, says: &str) -> (Vec<u8>, Blobs, Vec<String>) {
        let arch = name.split('/').next().unwrap_or(name);
        let base = tar(&[
            entry("etc/", b'5', "", b""),
            entry(
                "etc/alpine-release",
                b'0',
                "",
                format!("{says}\n").as_bytes(),
            ),
            entry("etc/motd", b'0', "", b"hello\n"),
            entry("bin/", b'5', "", b""),
            entry("bin/busybox", b'0', "", b"\x7fELF"),
            entry("bin/sh", b'2', "busybox", b""),
        ]);
        // The top layer deletes /etc/motd and adds a file.
        let top = tar(&[
            entry("etc/", b'5', "", b""),
            entry("etc/.wh.motd", b'0', "", b""),
            entry("etc/top", b'0', "", b"top\n"),
        ]);
        let config = format!(
            r#"{{"architecture":"{arch}","os":"linux","config":{{"Cmd":["/bin/sh"],"Env":["A=1"]}}}}"#
        )
        .into_bytes();
        let manifest = format!(
            r#"{{"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json",
            "config":{{"digest":"{}","size":{}}},"layers":[{{"digest":"{}","size":{}}},{{"digest":"{}","size":{}}}]}}"#,
            digest_of(&config),
            config.len(),
            digest_of(&base),
            base.len(),
            digest_of(&top),
            top.len()
        )
        .into_bytes();
        let layers = vec![digest_of(&base), digest_of(&top)];
        let blobs = vec![
            (digest_of(&config), config),
            (digest_of(&base), base),
            (digest_of(&top), top),
        ];
        (manifest, blobs, layers)
    }

    fn image() -> Image {
        let (amd, mut blobs, amd64_layers) = platform("amd64");
        let (arm, arm_blobs, _) = platform("arm64");
        blobs.extend(arm_blobs);
        let (v6, v6_blobs, _) = platform("arm/v6");
        blobs.extend(v6_blobs);
        let (v7, v7_blobs, _) = platform("arm/v7");
        blobs.extend(v7_blobs);
        // v6 ahead of v7, as Docker Hub's alpine index lists them.
        let index = format!(
            r#"{{"schemaVersion":2,"mediaType":"application/vnd.oci.image.index.v1+json","manifests":[
            {{"digest":"{}","platform":{{"architecture":"arm64","os":"linux","variant":"v8"}}}},
            {{"digest":"sha256:{}","platform":{{"architecture":"unknown","os":"unknown"}}}},
            {{"digest":"{}","platform":{{"architecture":"arm","os":"linux","variant":"v6"}}}},
            {{"digest":"{}","platform":{{"architecture":"arm","os":"linux","variant":"v7"}}}},
            {{"digest":"{}","platform":{{"architecture":"amd64","os":"linux"}}}}]}}"#,
            digest_of(&arm),
            "0".repeat(64),
            digest_of(&v6),
            digest_of(&v7),
            digest_of(&amd)
        )
        .into_bytes();
        let amd64_manifest = digest_of(&amd);
        blobs.push((digest_of(&arm), arm));
        blobs.push((digest_of(&v6), v6));
        blobs.push((digest_of(&v7), v7));
        blobs.push((amd64_manifest.clone(), amd));
        blobs.push((digest_of(&index), index.clone()));
        Image {
            index,
            blobs,
            amd64_manifest,
            amd64_layers,
        }
    }

    /// A registry for `img` at `/v2/test/img`: token auth on everything under
    /// `/v2/`, blobs redirected to `<cdn>/cdn/<digest>` on another host (no
    /// auth there), tag `1.0`
    /// naming the index. With `tamper` set, the CDN corrupts layers.
    fn registry(
        img: Image,
        tamper: Arc<AtomicBool>,
        base: String,
        cdn: String,
    ) -> Arc<dyn Fn(&Req) -> Resp + Send + Sync> {
        Arc::new(move |r: &Req| {
            let path = r.path.split('?').next().unwrap_or("");
            if path == "/token" {
                assert!(
                    r.path.contains("scope=repository%3Atest%2Fimg%3Apull"),
                    "{}",
                    r.path
                );
                return Resp::ok(br#"{"token":"T0K3N"}"#.to_vec());
            }
            if let Some(d) = path.strip_prefix("/cdn/") {
                assert!(r.header("authorization").is_none(), "no auth to the CDN");
                let Some((_, b)) = img.blobs.iter().find(|(k, _)| k == d) else {
                    return Resp::status(404);
                };
                let mut b = b.clone();
                if tamper.load(Ordering::Relaxed) && img.amd64_layers.iter().any(|l| l == d) {
                    b[600] ^= 1;
                }
                return Resp {
                    chunked: true,
                    ..Resp::ok(b)
                };
            }
            if r.header("authorization") != Some("Bearer T0K3N") {
                return Resp::status(401)
                    .with(
                        "WWW-Authenticate",
                        &format!(r#"Bearer realm="{base}/token",service="fake""#),
                    )
                    .with("Content-Type", "application/json");
            }
            if let Some(rf) = path.strip_prefix("/v2/test/img/manifests/") {
                let body = if rf == "1.0" {
                    img.index.clone()
                } else if let Some((_, b)) = img.blobs.iter().find(|(k, _)| k == rf) {
                    b.clone()
                } else {
                    return Resp::status(404);
                };
                return Resp::ok(body)
                    .with("Content-Type", "application/vnd.oci.image.index.v1+json");
            }
            if let Some(d) = path.strip_prefix("/v2/test/img/blobs/") {
                return Resp::status(307).with("Location", &format!("{cdn}/cdn/{d}"));
            }
            Resp::status(404)
        })
    }

    fn http_registry() -> (Server, Arc<AtomicBool>, String) {
        // The handler needs the server's address.
        let tamper = Arc::new(AtomicBool::new(false));
        let (srv, slot) = serve_later(None);
        let base = format!("http://{}", srv.addr);
        let cdn = format!("http://localhost:{}", srv.addr.port());
        let _ = slot.set(registry(image(), tamper.clone(), base, cdn));
        let index = digest_of(&image().index);
        let name = srv_name(&srv);
        (srv, tamper, format!("{name}/test/img@{index}"))
    }

    fn srv_name(srv: &Server) -> String {
        format!("127.0.0.1:{}", srv.addr.port())
    }

    fn check_root(mut root: FsToolMount, arch: &str) {
        let mut buf = [0u8; 64];
        let n = root.read_at("etc/alpine-release", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], format!("{arch}\n").as_bytes());
        let n = root.read_at("etc/top", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"top\n");
        assert!(root.read_at("etc/motd", 0, &mut buf).is_err(), "whited out");
        assert_eq!(root.readlink("bin/sh").unwrap(), "busybox");
    }

    fn files(dir: &Path) -> Vec<String> {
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
    fn a_pull_by_digest_authenticates_picks_the_platform_and_is_reused() {
        let (srv, _tamper, reference) = http_registry();
        let cache = TempDir::new("http");
        let mut seen = Vec::new();
        let mut progress = |p: PullProgress| seen.push(p);
        let opts = PullOptions {
            progress: Some(&mut progress),
            ..PullOptions::default()
        };
        let pulled = pull_image(&reference, Arch::X86_64, &cache.0, opts).unwrap();
        let img = image();
        assert_eq!(pulled.manifest_digest, img.amd64_manifest);
        assert_eq!(pulled.config.cmd, vec!["/bin/sh"]);
        check_root(pulled.open().unwrap(), "amd64");
        let last = seen.last().copied().unwrap();
        assert_eq!((last.layers_done, last.layers), (2, 2));
        assert_eq!(last.bytes, last.total_bytes);
        let log = srv.take_log();
        assert!(
            log[0].starts_with("/v2/test/img/manifests/sha256:"),
            "{log:?}"
        );
        assert!(log[1].starts_with("/token?service=fake&scope="), "{log:?}");
        assert!(log.iter().any(|p| p.starts_with("/cdn/")), "{log:?}");
        assert!(!log.iter().any(|p| p.contains("unknown")), "{log:?}");
        // Cached: the root under its manifest digest, the blobs by digest.
        assert_eq!(
            files(&cache.0.join("roots")),
            [format!("{}.sqfs", &img.amd64_manifest[7..])]
        );
        let blobs = files(&cache.0.join("blobs/sha256"));
        for l in &img.amd64_layers {
            assert!(blobs.contains(&l[7..].to_string()), "{blobs:?}");
        }
        // The next pull asks nothing of the registry.
        check_root(
            pull(&reference, Arch::X86_64, &cache.0, PullOptions::default()).unwrap(),
            "amd64",
        );
        assert_eq!(srv.take_log(), Vec::<String>::new());
        // The other platform shares the index, and gets its own root.
        check_root(
            pull(&reference, Arch::Aarch64, &cache.0, PullOptions::default()).unwrap(),
            "arm64",
        );
        assert_eq!(files(&cache.0.join("roots")).len(), 2);
        assert!(
            !srv.take_log()
                .iter()
                .any(|p| p.contains("/manifests/sha256:")
                    && p.ends_with(&digest_of(&img.index)[7..]))
        );
        // A lost root is rebuilt from the cached blobs, without the network.
        std::fs::remove_dir_all(cache.0.join("roots")).unwrap();
        check_root(
            pull(&reference, Arch::X86_64, &cache.0, PullOptions::default()).unwrap(),
            "amd64",
        );
        assert_eq!(srv.take_log(), Vec::<String>::new());
    }

    /// The one root in `cache`.
    fn the_root(cache: &Path) -> PathBuf {
        let roots = cache.join("roots");
        let names = files(&roots);
        assert_eq!(names.len(), 1, "{names:?}");
        roots.join(&names[0])
    }

    #[test]
    fn a_cached_image_is_found_without_the_registry() {
        let (srv, _tamper, reference) = http_registry();
        let cache = TempDir::new("cached");
        let cached = || cached_image_platform(&reference, Platform::Amd64, &cache.0).unwrap();
        assert!(cached().is_none(), "nothing yet");
        let pulled =
            pull_image(&reference, Arch::X86_64, &cache.0, PullOptions::default()).unwrap();
        srv.take_log();
        let found = cached().expect("all of it is in the cache");
        assert_eq!(found.path, pulled.path);
        assert_eq!(found.manifest_digest, pulled.manifest_digest);
        assert_eq!(found.config, pulled.config);
        check_root(found.open().unwrap(), "amd64");
        // Another platform of the same index isn't there; a tag is the
        // registry's to say; an index that isn't in the cache is nobody's.
        assert!(
            cached_image_platform(&reference, Platform::Arm64, &cache.0)
                .unwrap()
                .is_none()
        );
        let tag = reference.split('@').next().unwrap().to_string() + ":1.0";
        assert!(
            cached_image_platform(&tag, Platform::Amd64, &cache.0)
                .unwrap()
                .is_none()
        );
        // The root gone, or a manifest that no longer matches its name.
        let root = the_root(&cache.0);
        let kept = std::fs::read(&root).unwrap();
        std::fs::remove_file(&root).unwrap();
        assert!(cached().is_none());
        std::fs::write(&root, &kept).unwrap();
        assert!(cached().is_some());
        let index = blob_path(&cache.0.join("blobs"), &digest_of(&image().index));
        std::fs::write(&index, b"{}").unwrap();
        assert!(cached().is_none());
        assert_eq!(srv.take_log(), Vec::<String>::new(), "it never asks");
    }

    #[test]
    fn a_root_that_is_not_whole_is_made_again_from_the_cached_layers() {
        let (srv, _tamper, reference) = http_registry();
        let cache = TempDir::new("whole");
        let pull_it = || pull_image(&reference, Arch::X86_64, &cache.0, PullOptions::default());
        let pulled = pull_it().unwrap();
        let root = the_root(&cache.0);
        let whole = std::fs::read(&root).unwrap();
        srv.take_log();
        // Flattening the same layers gives the same file.
        std::fs::remove_file(&root).unwrap();
        pull_it().unwrap();
        assert_eq!(std::fs::read(&root).unwrap(), whole);
        // The file is a squashfs to anything that reads one.
        check_root(FsToolMount::open_squashfs(&root).unwrap(), "amd64");
        let damaged: [(&str, Vec<u8>); 5] = [
            ("cut short", whole[..whole.len() - 7].to_vec()),
            ("cut to nothing", Vec::new()),
            // As nixvm wrote it before roots carried a table.
            ("a bare squashfs", whole[..4096].to_vec()),
            ("a table that doesn't match its sum", {
                let mut b = whole.clone();
                let at = b.len() - 100;
                b[at] ^= 1;
                b
            }),
            ("something else", b"not a root".to_vec()),
        ];
        for (what, bytes) in damaged {
            std::fs::write(&root, bytes).unwrap();
            assert!(pulled.open().is_err(), "{what}: not opened");
            check_root(pull_it().unwrap().open().unwrap(), "amd64");
            assert_eq!(std::fs::read(&root).unwrap(), whole, "{what}: made again");
        }
        assert_eq!(srv.take_log(), Vec::<String>::new(), "from the cache");
    }

    #[test]
    fn a_root_damaged_under_its_table_is_made_again_as_it_is_read() {
        let (srv, _tamper, reference) = http_registry();
        let cache = TempDir::new("damaged");
        let pull_it = || pull_image(&reference, Arch::X86_64, &cache.0, PullOptions::default());
        pull_it().unwrap();
        let root = the_root(&cache.0);
        let whole = std::fs::read(&root).unwrap();
        srv.take_log();
        // A byte of the image itself: the table still matches its sum, so
        // the entry looks whole until that part is read.
        let mut bad = whole.clone();
        bad[1000] ^= 0x10;
        std::fs::write(&root, &bad).unwrap();
        let pulled = pull_it().unwrap();
        check_root(pulled.open().unwrap(), "amd64");
        assert_eq!(std::fs::read(&root).unwrap(), whole, "made again");
        assert_eq!(srv.take_log(), Vec::<String>::new(), "from the cache");
        // Without the layers it can't be: the read fails, and the file goes
        // rather than be used again.
        std::fs::write(&root, &bad).unwrap();
        std::fs::remove_dir_all(cache.0.join("blobs")).unwrap();
        assert!(pulled.open().is_err());
        assert!(!root.exists());
        // The next pull fetches what it needs.
        check_root(pull_it().unwrap().open().unwrap(), "amd64");
        assert_eq!(std::fs::read(&root).unwrap(), whole);
        assert!(srv.take_log().iter().any(|p| p.starts_with("/cdn/")));
    }

    /// Make the file at `path` look `secs` old.
    fn age(path: &Path, secs: u64) {
        let then = SystemTime::now() - Duration::from_secs(secs);
        let file = std::fs::File::options().write(true).open(path).unwrap();
        file.set_modified(then).unwrap();
    }

    #[test]
    fn a_cache_lists_its_roots_and_prunes_what_none_needs() {
        let (srv, _tamper, reference) = http_registry();
        let cache = TempDir::new("prune");
        assert!(cached_roots(&cache.0).unwrap().is_empty(), "no cache yet");
        assert_eq!(
            prune(&cache.0, PruneOptions::default()).unwrap(),
            Pruned::default()
        );
        let pull_for = |arch| pull_image(&reference, arch, &cache.0, PullOptions::default());
        let amd = pull_for(Arch::X86_64).unwrap();
        let arm = pull_for(Arch::Aarch64).unwrap();
        // Asked for again under the tag: one more name for the same root.
        let tag = reference.split('@').next().unwrap().to_string() + ":1.0";
        pull_image(&tag, Arch::X86_64, &cache.0, PullOptions::default()).unwrap();
        pull_for(Arch::X86_64).unwrap();

        let roots = cached_roots(&cache.0).unwrap();
        assert_eq!(roots.len(), 2);
        let root_of = |roots: &[CachedRoot], p: &Pulled| {
            roots
                .iter()
                .find(|r| r.manifest_digest == p.manifest_digest)
                .cloned()
                .unwrap()
        };
        let listed = root_of(&roots, &amd);
        assert!(listed.whole);
        assert_eq!(listed.path, amd.path);
        assert_eq!(listed.size, std::fs::metadata(&amd.path).unwrap().len());
        assert_eq!(listed.layers, image().amd64_layers);
        assert_eq!(
            listed.names,
            [
                format!("{reference} linux/amd64"),
                format!("{tag} linux/amd64")
            ]
        );
        assert!(listed.last_used.is_some());
        assert_eq!(
            root_of(&roots, &arm).names,
            [format!("{reference} linux/arm64")]
        );

        // Nothing is spare: a prune removes nothing, however old it all is.
        let blobs = cache.0.join("blobs/sha256");
        let all_blobs = files(&blobs);
        for b in &all_blobs {
            age(&blobs.join(b), 7200);
        }
        assert_eq!(
            prune(&cache.0, PruneOptions::default()).unwrap(),
            Pruned::default()
        );
        assert_eq!(files(&blobs), all_blobs);

        // Spare: a blob of no root, a download and a root left half written.
        // Fresh ones may be another pull's; old ones go.
        let spare = [
            blobs.join("f".repeat(64)),
            blobs.join(".partial.1.0.part"),
            cache.0.join("roots/.half.1.0.part"),
        ];
        for f in &spare {
            std::fs::write(f, b"spare").unwrap();
        }
        assert_eq!(
            prune(&cache.0, PruneOptions::default()).unwrap(),
            Pruned::default()
        );
        for f in &spare {
            age(f, 7200);
        }
        let done = prune(&cache.0, PruneOptions::default()).unwrap();
        assert_eq!((done.roots, done.blobs, done.bytes), (0, 3, 15));
        assert_eq!(files(&blobs), all_blobs);
        assert_eq!(files(&cache.0.join("roots")).len(), 2);

        // A root not used for a day goes, with what only it needed; the
        // other still starts without the registry.
        age(&names_path(&arm.path), 2 * 86400);
        srv.take_log();
        let day = PruneOptions::default().unused_for(Duration::from_hours(24));
        let done = prune(&cache.0, day).unwrap();
        // Its manifest, config and bottom layer: the top one is the other
        // root's too.
        assert_eq!((done.roots, done.blobs), (1, 3));
        assert!(!arm.path.exists());
        assert_eq!(files(&cache.0.join("names")).len(), 1);
        let cached = || cached_image_platform(&reference, Platform::Amd64, &cache.0).unwrap();
        check_root(cached().expect("still whole").open().unwrap(), "amd64");
        assert!(
            cached_image_platform(&reference, Platform::Arm64, &cache.0)
                .unwrap()
                .is_none()
        );

        // Without its layers it still starts; damaged, it can't be made
        // again from here.
        let done = prune(&cache.0, PruneOptions::default().layers(true)).unwrap();
        assert_eq!((done.roots, done.blobs), (0, 2));
        check_root(cached().expect("still whole").open().unwrap(), "amd64");
        assert_eq!(srv.take_log(), Vec::<String>::new(), "nobody was asked");

        // A root that isn't whole goes; everything does when asked.
        std::fs::write(&arm.path, b"not a root").unwrap();
        assert!(!cached_roots(&cache.0).unwrap().iter().all(|r| r.whole));
        let done = prune(&cache.0, PruneOptions::default()).unwrap();
        assert_eq!((done.roots, done.blobs), (1, 0));
        std::fs::write(blobs.join("e".repeat(64)), b"fresh").unwrap();
        let done = prune(&cache.0, PruneOptions::default().all(true)).unwrap();
        assert_eq!(done.roots, 1);
        assert!(cached_roots(&cache.0).unwrap().is_empty());
        assert_eq!(files(&blobs), Vec::<String>::new());
        assert_eq!(files(&cache.0.join("names")), Vec::<String>::new());
        // And it can all be pulled again.
        check_root(pull_for(Arch::X86_64).unwrap().open().unwrap(), "amd64");
    }

    #[test]
    fn a_roots_names_are_a_short_list_of_plain_lines() {
        let cache = TempDir::new("names");
        let root = cache
            .0
            .join("roots")
            .join(format!("{}.sqfs", "a".repeat(64)));
        let names = || std::fs::read_to_string(names_path(&root)).unwrap_or_default();
        note_use(&root, "bad\x1b[2Jname", Platform::Amd64);
        note_use(&root, "two\nlines", Platform::Amd64);
        assert_eq!(names(), "", "nothing a terminal would act on is kept");
        for i in 0..MAX_NAMES + 3 {
            note_use(&root, &format!("img:{i}"), Platform::Amd64);
        }
        let kept = names();
        assert_eq!(kept.lines().count(), MAX_NAMES);
        assert_eq!(kept.lines().next(), Some("img:3 linux/amd64"));
        // The same name again changes nothing within the hour, and marks
        // the use after it.
        let path = names_path(&root);
        let before = std::fs::metadata(&path).unwrap().modified().unwrap();
        note_use(&root, "img:5", Platform::Amd64);
        assert_eq!(names(), kept);
        assert_eq!(
            std::fs::metadata(&path).unwrap().modified().unwrap(),
            before
        );
        age(&path, 7200);
        note_use(&root, "img:5", Platform::Amd64);
        assert_eq!(names(), kept);
        let after = std::fs::metadata(&path).unwrap().modified().unwrap();
        assert!(after.elapsed().unwrap() < Duration::from_secs(600));
    }

    #[test]
    fn a_32_bit_arm_platform_takes_its_own_build() {
        let (_srv, _tamper, reference) = http_registry();
        let cache = TempDir::new("arm32");
        let pulled = pull_image_platform(
            &reference,
            Platform::ArmV7,
            &cache.0,
            PullOptions::default(),
        )
        .unwrap();
        assert_eq!(pulled.config.architecture, "arm");
        assert_eq!(pulled.config.arch(), Some(Arch::Aarch64));
        check_root(pulled.open().unwrap(), "arm/v7");
        check_root(
            pull_platform(
                &reference,
                Platform::ArmV6,
                &cache.0,
                PullOptions::default(),
            )
            .unwrap(),
            "arm/v6",
        );
        // Each its own root, apart from the 64-bit ones.
        assert_eq!(files(&cache.0.join("roots")).len(), 2);
        check_root(
            pull(&reference, Arch::Aarch64, &cache.0, PullOptions::default()).unwrap(),
            "arm64",
        );
        assert_eq!(files(&cache.0.join("roots")).len(), 3);
    }

    /// A registry at `/v2/test/img` that asks for no login: its tag `1.0`
    /// names what `tagged` holds now (an index, or one image's manifest),
    /// and every blob of `blobs` is there under its digest. Its name, and
    /// the image by that tag.
    fn tag_registry(blobs: Blobs, tagged: Arc<Mutex<Vec<u8>>>) -> (Server, String) {
        let srv = serve(
            None,
            Arc::new(move |r: &Req| {
                let by_digest = |d: &str| {
                    blobs
                        .iter()
                        .find(|(k, _)| k == d)
                        .map_or_else(|| Resp::status(404), |(_, b)| Resp::ok(b.clone()))
                };
                if let Some(rf) = r.path.strip_prefix("/v2/test/img/manifests/") {
                    return if rf == "1.0" {
                        Resp::ok(tagged.lock().unwrap().clone())
                    } else {
                        by_digest(rf)
                    };
                }
                match r.path.strip_prefix("/v2/test/img/blobs/") {
                    Some(d) => by_digest(d),
                    None => Resp::status(404),
                }
            }),
        );
        let name = format!("{}/test/img:1.0", srv_name(&srv));
        (srv, name)
    }

    /// Two images for [`tag_registry`]: the index of [`image`], and one
    /// amd64 image whose release file says `moved`, as its manifest. What
    /// the tag names (the first, to start with), and both.
    fn two_images() -> (Blobs, Arc<Mutex<Vec<u8>>>, Image, Vec<u8>) {
        let first = image();
        let (second, more, _) = platform_saying("amd64", "moved");
        let mut blobs = first.blobs.clone();
        blobs.extend(more);
        blobs.push((digest_of(&second), second.clone()));
        let tagged = Arc::new(Mutex::new(first.index.clone()));
        (blobs, tagged, first, second)
    }

    fn with_policy<'a>(policy: PullPolicy) -> PullOptions<'a> {
        PullOptions {
            policy,
            ..PullOptions::default()
        }
    }

    /// The one record in `cache`'s `tags/`.
    fn the_tag(cache: &Path) -> (PathBuf, TagRecord) {
        let tags = cache.join("tags");
        let names = files(&tags);
        assert_eq!(names.len(), 1, "{names:?}");
        let path = tags.join(&names[0]);
        let record = TagRecord::parse(&std::fs::read(&path).unwrap()).expect("a record");
        (path, record)
    }

    #[test]
    fn a_tag_resolved_before_starts_from_the_cache_without_the_registry() {
        let (blobs, tagged, first, second) = two_images();
        let (srv, reference) = tag_registry(blobs, tagged.clone());
        let cache = TempDir::new("tag");
        let get = |policy| pull_image(&reference, Arch::X86_64, &cache.0, with_policy(policy));
        let says = |pulled: &Pulled, what: &str| check_root(pulled.open().unwrap(), what);

        // Nothing here yet: `never` says so, and asks nobody.
        let e = get(PullPolicy::Never).unwrap_err().to_string();
        assert!(e.contains("isn't in the image cache"), "{e}");
        assert!(e.contains("never"), "{e}");
        assert_eq!(srv.take_log(), Vec::<String>::new());
        assert!(!cache.0.exists(), "and writes nothing");

        // The first start asks what the tag names, and keeps the answer:
        // the digest of the index, and the index under it.
        let pulled = get(PullPolicy::Missing).unwrap();
        assert_eq!(pulled.manifest_digest, first.amd64_manifest);
        assert_eq!(pulled.reference.to_string(), reference);
        says(&pulled, "amd64");
        let log = srv.take_log();
        assert_eq!(log[0], "/v2/test/img/manifests/1.0", "{log:?}");
        let (record_path, record) = the_tag(&cache.0);
        assert_eq!(record.name, reference);
        assert_eq!(record.platform, Platform::Amd64);
        assert_eq!(record.digest, digest_of(&first.index));
        let now = crate::clock::now_unix().as_secs();
        assert!((now - 60..=now).contains(&record.resolved), "{record:?}");
        assert_eq!(
            std::fs::read(blob_path(&cache.0.join("blobs"), &record.digest)).unwrap(),
            first.index
        );

        // The next asks nobody at all, by default and when told never to.
        for policy in [PullPolicy::Missing, PullPolicy::Never] {
            let again = get(policy).unwrap();
            assert_eq!(again.manifest_digest, first.amd64_manifest);
            assert_eq!(again.path, pulled.path);
            assert_eq!(again.reference.to_string(), reference);
            says(&again, "amd64");
            assert_eq!(srv.take_log(), Vec::<String>::new(), "{policy}");
        }
        assert_eq!(
            cached_image_for(&reference, Platform::Amd64, &cache.0, PullPolicy::Always)
                .unwrap()
                .map(|p| p.manifest_digest),
            None,
            "a tag is the registry's to say, when it is to be asked"
        );
        // `always` asks what the tag names, and fetches nothing it has.
        says(&get(PullPolicy::Always).unwrap(), "amd64");
        assert_eq!(srv.take_log(), ["/v2/test/img/manifests/1.0"]);
        // Another platform of the same tag is another question.
        let arm = pull_image(&reference, Arch::Aarch64, &cache.0, PullOptions::default()).unwrap();
        says(&arm, "arm64");
        assert_eq!(srv.take_log()[0], "/v2/test/img/manifests/1.0");
        assert_eq!(files(&cache.0.join("tags")).len(), 2);
        std::fs::remove_file(tag_path(
            &cache.0,
            &Reference::parse(&reference).unwrap(),
            Platform::Arm64,
        ))
        .unwrap();

        // The tag is moved to another image. A start goes on with what it
        // has, as `docker run` does, until one asks.
        *tagged.lock().unwrap() = second.clone();
        for policy in [PullPolicy::Missing, PullPolicy::Never] {
            says(&get(policy).unwrap(), "amd64");
            assert_eq!(srv.take_log(), Vec::<String>::new());
        }
        let moved = get(PullPolicy::Always).unwrap();
        assert_eq!(moved.manifest_digest, digest_of(&second));
        says(&moved, "moved");
        let log = srv.take_log();
        assert_eq!(log[0], "/v2/test/img/manifests/1.0", "{log:?}");
        assert!(log.len() > 1, "its config and layers: {log:?}");
        // The record follows: the tag named a manifest this time.
        let (_, record) = the_tag(&cache.0);
        assert_eq!(record.digest, digest_of(&second));
        for policy in [PullPolicy::Missing, PullPolicy::Never] {
            says(&get(policy).unwrap(), "moved");
            assert_eq!(srv.take_log(), Vec::<String>::new());
        }

        // The image the tag named gone from the cache, a start asks again
        // (and `never` refuses).
        std::fs::remove_file(&moved.path).unwrap();
        let e = get(PullPolicy::Never).unwrap_err().to_string();
        assert!(e.contains("isn't in the image cache"), "{e}");
        assert_eq!(srv.take_log(), Vec::<String>::new());
        says(&get(PullPolicy::Missing).unwrap(), "moved");
        assert_eq!(srv.take_log(), ["/v2/test/img/manifests/1.0"]);
        assert!(record_path.exists());
    }

    #[test]
    fn a_tag_record_names_a_digest_and_nothing_is_taken_on_its_word() {
        let (blobs, tagged, first, second) = two_images();
        let (srv, reference) = tag_registry(blobs, tagged);
        let cache = TempDir::new("tagrecord");
        let get = |policy| pull_image(&reference, Arch::X86_64, &cache.0, with_policy(policy));
        get(PullPolicy::Missing).unwrap();
        let (path, good) = the_tag(&cache.0);
        srv.take_log();
        let asked = |srv: &Server| {
            let log = srv.take_log();
            assert!(
                log.len() <= 1 && log.iter().all(|p| p == "/v2/test/img/manifests/1.0"),
                "{log:?}"
            );
            !log.is_empty()
        };

        // A record that isn't one is no answer: the registry is asked, and
        // the record written again.
        let other = digest_of(b"something else");
        let not_records: Vec<Vec<u8>> = vec![
            Vec::new(),
            b"nixvm-tag 1\n".to_vec(),
            vec![0xff; 4096],
            vec![b'\n'; 1 << 20],
            good.encode()
                .replace("nixvm-tag 1", "nixvm-tag 9")
                .into_bytes(),
            // A digest that is a path.
            good.encode()
                .replace(&good.digest, "sha256:../../../../etc/passwd")
                .into_bytes(),
            // Another tag's record, put under this one's name.
            good.encode().replace(":1.0", ":2.0").into_bytes(),
            // Another platform's.
            good.encode()
                .replace("linux/amd64", "linux/arm64")
                .into_bytes(),
            // A digest nothing here has.
            good.encode().replace(&good.digest, &other).into_bytes(),
        ];
        for bad in &not_records {
            std::fs::write(&path, bad).unwrap();
            let e = get(PullPolicy::Never).unwrap_err().to_string();
            assert!(e.contains("isn't in the image cache"), "{e}");
            assert!(!asked(&srv), "never asks");
            check_root(get(PullPolicy::Missing).unwrap().open().unwrap(), "amd64");
            assert!(asked(&srv));
            assert_eq!(the_tag(&cache.0).1.digest, good.digest);
        }
        assert!(!cache.0.join("etc").exists());

        // What the record names is checked against it. The index it names,
        // changed in the cache to name the other image (which is there
        // too): not what its digest says, so not used.
        let index = blob_path(&cache.0.join("blobs"), &good.digest);
        let forged = String::from_utf8(first.index.clone())
            .unwrap()
            .replace(&first.amd64_manifest, &digest_of(&second));
        assert_ne!(forged.as_bytes(), first.index);
        std::fs::write(&index, &forged).unwrap();
        assert!(get(PullPolicy::Never).is_err());
        assert!(!asked(&srv));
        let pulled = get(PullPolicy::Missing).unwrap();
        assert_eq!(pulled.manifest_digest, first.amd64_manifest);
        assert!(asked(&srv));
        assert_eq!(std::fs::read(&index).unwrap(), first.index, "kept again");

        // A record may name any digest (whoever writes the cache could put
        // anything there): the start is then of that digest's image, each
        // part checked against it, as if the reference had named it.
        let manifest = blob_path(&cache.0.join("blobs"), &first.amd64_manifest);
        assert!(manifest.exists());
        let direct = TagRecord {
            digest: first.amd64_manifest.clone(),
            ..good.clone()
        };
        std::fs::write(&path, direct.encode()).unwrap();
        let pulled = get(PullPolicy::Never).unwrap();
        assert_eq!(pulled.manifest_digest, first.amd64_manifest);
        check_root(pulled.open().unwrap(), "amd64");
        assert!(!asked(&srv));
    }

    #[test]
    fn a_cache_lists_its_tags_and_prunes_the_records_of_roots_that_are_gone() {
        let (blobs, tagged, first, second) = two_images();
        let (srv, reference) = tag_registry(blobs, tagged.clone());
        let cache = TempDir::new("tagprune");
        assert!(cached_tags(&cache.0).unwrap().is_empty(), "no cache yet");
        let get = |arch, policy| pull_image(&reference, arch, &cache.0, with_policy(policy));
        let amd = get(Arch::X86_64, PullPolicy::Missing).unwrap();
        let arm = get(Arch::Aarch64, PullPolicy::Missing).unwrap();
        srv.take_log();

        // Each tag and platform, the digest it named, and the root that is.
        let tags = cached_tags(&cache.0).unwrap();
        let listed: Vec<_> = tags
            .iter()
            .map(|t| {
                (
                    t.record.name.as_str(),
                    t.record.platform,
                    t.record.digest.clone(),
                    t.manifest_digest.clone(),
                )
            })
            .collect();
        let index = digest_of(&first.index);
        assert_eq!(
            listed,
            [
                (
                    reference.as_str(),
                    Platform::Amd64,
                    index.clone(),
                    Some(amd.manifest_digest.clone())
                ),
                (
                    reference.as_str(),
                    Platform::Arm64,
                    index.clone(),
                    Some(arm.manifest_digest.clone())
                ),
            ]
        );

        // A prune keeps the records of the roots it keeps, however old, and
        // what a start by the tag reads: nobody is asked after it.
        let tag_dir = cache.0.join("tags");
        let age_all = |dir: &Path| {
            for f in files(dir) {
                age(&dir.join(f), 7200);
            }
        };
        age_all(&tag_dir);
        age_all(&cache.0.join("blobs/sha256"));
        assert_eq!(
            prune(&cache.0, PruneOptions::default().layers(true))
                .unwrap()
                .roots,
            0
        );
        assert_eq!(files(&tag_dir).len(), 2);
        check_root(
            get(Arch::X86_64, PullPolicy::Never)
                .unwrap()
                .open()
                .unwrap(),
            "amd64",
        );
        assert_eq!(srv.take_log(), Vec::<String>::new());

        // Files there that are no record go once they are old: not text, a
        // record under a name that isn't its own.
        let strays = [tag_dir.join("f".repeat(64)), tag_dir.join("note.txt")];
        std::fs::write(&strays[0], tags[0].record.encode()).unwrap();
        std::fs::write(&strays[1], [0xff; 64]).unwrap();
        assert_eq!(cached_tags(&cache.0).unwrap().len(), 2, "not listed");
        prune(&cache.0, PruneOptions::default()).unwrap();
        assert_eq!(files(&tag_dir).len(), 4, "fresh: maybe being written");
        for s in &strays {
            age(s, 7200);
        }
        prune(&cache.0, PruneOptions::default()).unwrap();
        assert_eq!(files(&tag_dir).len(), 2);

        // A root that goes takes the records that led to it; the other
        // platform's stays, and still starts with nobody to ask.
        age(&names_path(&arm.path), 2 * 86400);
        let day = PruneOptions::default().unused_for(Duration::from_hours(24));
        assert_eq!(prune(&cache.0, day).unwrap().roots, 1);
        let tags = cached_tags(&cache.0).unwrap();
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0].record.platform, Platform::Amd64);
        assert!(get(Arch::Aarch64, PullPolicy::Never).is_err());
        check_root(
            get(Arch::X86_64, PullPolicy::Never)
                .unwrap()
                .open()
                .unwrap(),
            "amd64",
        );
        assert_eq!(srv.take_log(), Vec::<String>::new());

        // A record whose root is gone some other way says so in a listing
        // while it is there (a pull may be about to finish), and goes.
        std::fs::remove_file(&amd.path).unwrap();
        let tags = cached_tags(&cache.0).unwrap();
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0].manifest_digest, None);
        let fresh = files(&tag_dir);
        std::fs::write(tag_dir.join(&fresh[0]), tags[0].record.encode()).unwrap();
        prune(&cache.0, PruneOptions::default()).unwrap();
        assert_eq!(files(&tag_dir), fresh, "fresh");
        age_all(&tag_dir);
        prune(&cache.0, PruneOptions::default()).unwrap();
        assert_eq!(files(&tag_dir), Vec::<String>::new());

        // Everything goes when asked, records included.
        *tagged.lock().unwrap() = second;
        check_root(
            get(Arch::X86_64, PullPolicy::Missing)
                .unwrap()
                .open()
                .unwrap(),
            "moved",
        );
        assert_eq!(files(&tag_dir).len(), 1);
        prune(&cache.0, PruneOptions::default().all(true)).unwrap();
        assert_eq!(files(&tag_dir), Vec::<String>::new());
        assert!(cached_tags(&cache.0).unwrap().is_empty());
    }

    #[test]
    fn content_that_does_not_match_its_digest_is_refused_and_not_cached() {
        let (srv, tamper, reference) = http_registry();
        let img = image();
        let cache = TempDir::new("tamper");
        tamper.store(true, Ordering::Relaxed);
        let err = pull(&reference, Arch::X86_64, &cache.0, PullOptions::default()).unwrap_err();
        assert!(matches!(err, OciError::Digest { .. }), "{err}");
        let blobs = files(&cache.0.join("blobs/sha256"));
        for l in &img.amd64_layers {
            assert!(!blobs.contains(&l[7..].to_string()), "{blobs:?}");
        }
        assert!(
            !blobs.iter().any(|b| b.starts_with('.')),
            "no partial file left: {blobs:?}"
        );
        assert_eq!(files(&cache.0.join("roots")), Vec::<String>::new());
        // A reference whose digest the index doesn't have.
        let wrong = format!(
            "{}@sha256:{}",
            reference.split('@').next().unwrap(),
            "1".repeat(64)
        );
        assert!(pull(&wrong, Arch::X86_64, &cache.0, PullOptions::default()).is_err());
        // The registry serving the right bytes again: the pull completes.
        tamper.store(false, Ordering::Relaxed);
        srv.take_log();
        check_root(
            pull(&reference, Arch::X86_64, &cache.0, PullOptions::default()).unwrap(),
            "amd64",
        );
    }

    #[test]
    fn a_pull_over_https_trusts_what_it_is_told_to() {
        let (cert, key) = self_signed(&["registry.test", "cdn.registry.test"]);
        let tamper = Arc::new(AtomicBool::new(false));
        let (srv, slot) = serve_later(Some((cert.clone(), key)));
        let base = format!("https://registry.test:{}", srv.addr.port());
        let cdn = format!("https://cdn.registry.test:{}", srv.addr.port());
        let _ = slot.set(registry(image(), tamper, base, cdn));
        let reference = format!(
            "registry.test:{}/test/img@{}",
            srv.addr.port(),
            digest_of(&image().index)
        );
        let to: Arc<dyn Connector> = Arc::new(To(srv.addr));
        let cache = TempDir::new("https");
        let opts = PullOptions {
            connector: Some(to.clone()),
            ..PullOptions::default()
        };
        let err = pull(&reference, Arch::X86_64, &cache.0, opts).unwrap_err();
        assert!(matches!(err, OciError::Fetch(_)), "untrusted: {err}");
        std::fs::create_dir_all(&cache.0).unwrap();
        let ca = cache.0.join("ca.pem");
        std::fs::write(&ca, pem(&cert)).unwrap();
        let opts = PullOptions {
            connector: Some(to),
            ca_bundle: Some(ca.display().to_string()),
            ..PullOptions::default()
        };
        check_root(
            pull(&reference, Arch::X86_64, &cache.0, opts).unwrap(),
            "amd64",
        );
    }

    #[test]
    fn a_digest_that_is_a_path_leaves_the_file_it_names_alone() {
        // A registry whose manifest says its config, or a layer, is
        // `sha256:<a path>`: the cache looked there for the blob, found a
        // file that didn't match, and removed it.
        let dir = TempDir::new("escape");
        let cache = dir.0.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let victim = dir.0.join("victim");
        let config = br#"{"architecture":"amd64","os":"linux","config":{"Cmd":["/bin/sh"]}}"#;
        let layer = tar(&[entry("bin/", b'5', "", b"")]);
        let abs = format!("sha256:{}", victim.display());
        let rel = "sha256:../../victim".to_string();
        let (good_config, good_layer) = (digest_of(config), digest_of(&layer));
        for (config_digest, layer_digest) in &[
            (abs.clone(), good_layer.clone()),
            (rel.clone(), good_layer.clone()),
            (good_config.clone(), abs.clone()),
            (good_config.clone(), rel.clone()),
        ] {
            std::fs::write(&victim, b"mine").unwrap();
            let manifest = format!(
                r#"{{"schemaVersion":2,"config":{{"digest":"{config_digest}"}},"layers":[{{"digest":"{layer_digest}","size":1}}]}}"#
            );
            let (config, layer, at) = (config.to_vec(), layer.clone(), layer_digest.clone());
            let srv = super::super::test_server::serve(
                None,
                Arc::new(move |r: &Req| {
                    if r.path.contains("/manifests/") {
                        Resp::ok(manifest.clone().into_bytes())
                    } else if r.path.ends_with(&at) {
                        Resp::ok(layer.clone())
                    } else {
                        Resp::ok(config.clone())
                    }
                }),
            );
            let name = format!("{}/test/img:1.0", srv_name(&srv));
            let err = pull(&name, Arch::X86_64, &cache, PullOptions::default()).unwrap_err();
            assert_eq!(
                std::fs::read(&victim).ok().as_deref(),
                Some(&b"mine"[..]),
                "{config_digest} {layer_digest}: {err}"
            );
            assert!(err.to_string().contains("unsupported digest"), "{err}");
        }
        // And whatever is asked of the cache is in it.
        for d in [&abs, &rel, "x:/etc/passwd", "/etc/passwd", "sha256:../.."] {
            let p = blob_path(&cache, d);
            assert!(p.starts_with(&cache), "{d}: {}", p.display());
            assert!(!p.components().any(|c| c.as_os_str() == ".."), "{d}");
        }
        assert_eq!(
            blob_path(&cache, &good_layer),
            cache.join("sha256").join(&good_layer[7..])
        );
    }

    #[test]
    fn a_layer_larger_than_its_manifest_says_is_cut_off() {
        // A registry can send a layer for ever: it is kept until its last
        // byte is hashed. 64 KiB where the manifest says 100 bytes.
        let dir = TempDir::new("endless");
        let config = br#"{"architecture":"amd64","os":"linux","config":{"Cmd":["/bin/sh"]}}"#;
        let layer = tar(&[entry("big", b'0', "", &vec![b'x'; 64 << 10])]);
        for (said, fine) in [(100, false), (layer.len(), true), (0, true)] {
            let (config_digest, layer_digest) = (digest_of(config), digest_of(&layer));
            let manifest = format!(
                r#"{{"schemaVersion":2,"config":{{"digest":"{config_digest}"}},"layers":[{{"digest":"{layer_digest}","size":{said}}}]}}"#
            );
            let (config, layer) = (config.to_vec(), layer.clone());
            let at = layer_digest.clone();
            let srv = super::super::test_server::serve(
                None,
                Arc::new(move |r: &Req| {
                    if r.path.contains("/manifests/") {
                        Resp::ok(manifest.clone().into_bytes())
                    } else if r.path.ends_with(&at) {
                        Resp {
                            chunked: true,
                            ..Resp::ok(layer.clone())
                        }
                    } else {
                        Resp::ok(config.clone())
                    }
                }),
            );
            let cache = dir.0.join(format!("cache-{said}"));
            let name = format!("{}/test/img:1.0", srv_name(&srv));
            let r = pull(&name, Arch::X86_64, &cache, PullOptions::default());
            assert_eq!(r.is_ok(), fine, "said {said}");
            if let Err(e) = r {
                assert!(
                    e.to_string().contains("larger than its manifest says"),
                    "{e}"
                );
                let kept = files(&cache.join("blobs/sha256"));
                assert!(!kept.contains(&layer_digest[7..].to_string()), "{kept:?}");
                assert!(!kept.iter().any(|b| b.starts_with('.')), "{kept:?}");
            }
        }
    }
}
