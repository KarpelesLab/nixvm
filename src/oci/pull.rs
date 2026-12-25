//! Pulling an image from a registry, as a state machine that does no I/O.
//!
//! [`Pull::next_request`] says what to fetch; the caller fetches it however
//! it can (following redirects) and hands the answer to [`Pull::feed`]. The
//! registry protocol is the OCI distribution API that Docker Hub, GHCR, Quay
//! and the rest speak: the manifest for the tag (an index of platforms, or one
//! image), the image manifest for the wanted platform, its config, its layers.
//! A `401` with a `Bearer` challenge sends it for a token first, anonymous or
//! with credentials. Every blob, and every manifest named by digest, is
//! checked against its digest, so a cache may answer a [`Request`] that names
//! a digest from what it has, and a tampered byte is caught either way.

use std::fmt::Write as _;

use super::json::{self, Value};
use super::{Image, ImageConfig, OciError, Platform, Reference, check_platform, verify};
use crate::abi::Arch;

/// What every manifest request accepts.
const MANIFEST_TYPES: &str = "application/vnd.oci.image.index.v1+json, \
    application/vnd.docker.distribution.manifest.list.v2+json, \
    application/vnd.oci.image.manifest.v1+json, \
    application/vnd.docker.distribution.manifest.v2+json";

/// One HTTP `GET` the pull wants made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub url: String,
    /// Header names are lowercase.
    pub headers: Vec<(String, String)>,
    /// The digest the response must have, when the request names one (a
    /// blob, or a manifest by digest): a cache keyed by digest may answer it.
    pub digest: Option<String>,
}

/// The answer to a [`Request`], after redirects.
#[derive(Debug, Clone, Default)]
pub struct Response {
    pub status: u16,
    /// Header names in any case; `www-authenticate` and `content-type` are
    /// the ones read.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Clone)]
enum Step {
    /// The manifest (or index) for a tag or digest.
    Manifest(String),
    /// A token from the registry's auth server, then back to `then`.
    Token {
        url: String,
        then: Box<Step>,
    },
    Config,
    Layer(usize),
    Done,
}

/// How many indexes a pull follows to its manifest: an image's and, in a
/// layout, one more around it.
const MAX_INDEXES: u32 = 8;

/// The most layers an image may have: far more than any real one (Docker
/// stops at 127), and a bound on what a manifest makes a pull fetch.
const MAX_LAYERS: usize = 1024;

/// A pull in progress. See the module docs.
#[derive(Debug)]
pub struct Pull {
    reference: Reference,
    platform: Platform,
    base: String,
    /// `Authorization` for registry requests, once there is one.
    auth: Option<String>,
    /// `Basic …` from the credentials given, for the token server.
    basic: Option<String>,
    /// The only registry the credentials go to, when set
    /// ([`Pull::set_credentials_host`]).
    credentials_host: Option<String>,
    step: Step,
    /// Tokens fetched, to stop a registry that keeps refusing them.
    tokens: u32,
    /// Indexes followed to the manifest so far.
    indexes: u32,
    /// The digest of what the reference's tag named.
    tag_digest: Option<String>,
    manifest_digest: Option<String>,
    config_digest: String,
    config: Option<ImageConfig>,
    layer_digests: Vec<String>,
    layer_sizes: Vec<u64>,
    layers: Vec<Vec<u8>>,
    /// Layers the caller kept itself ([`Pull::layer_kept`]).
    kept: usize,
    bytes: u64,
}

impl Pull {
    /// Start pulling `name` (`alpine:3.20`, `ghcr.io/o/i@sha256:…`) for a
    /// guest of `arch`.
    ///
    /// # Errors
    /// [`OciError::Reference`] if `name` doesn't parse.
    pub fn new(name: &str, arch: Arch) -> Result<Self, OciError> {
        Self::for_platform(name, arch.into())
    }

    /// Start pulling `name` for `platform`: [`Pull::new`] for a platform an
    /// [`Arch`] doesn't name, such as 32-bit ARM's `linux/arm/v7` (which
    /// takes a `v6` build when the index has no `v7`).
    ///
    /// # Errors
    /// [`OciError::Reference`] if `name` doesn't parse.
    pub fn for_platform(name: &str, platform: Platform) -> Result<Self, OciError> {
        let reference = Reference::parse(name)?;
        let base = reference.api_base();
        let step = Step::Manifest(reference.reference.clone());
        Ok(Self {
            reference,
            platform,
            base,
            auth: None,
            basic: None,
            credentials_host: None,
            step,
            tokens: 0,
            indexes: 0,
            tag_digest: None,
            manifest_digest: None,
            config_digest: String::new(),
            config: None,
            layer_digests: Vec::new(),
            layer_sizes: Vec::new(),
            layers: Vec::new(),
            kept: 0,
            bytes: 0,
        })
    }

    /// Log in with `user` and `password` (or a token as the password), for a
    /// private image or a higher rate limit.
    ///
    /// They are never sent over plain `http` (but to a loopback host), and
    /// to a `Bearer` challenge's token server only over `https`. Otherwise
    /// they go to whichever registry the name says and whatever token server
    /// it names — a registry the name was chosen by someone else for learns
    /// them: [`Pull::set_credentials_host`] keeps them to one registry.
    #[must_use]
    pub fn with_credentials(mut self, user: &str, password: &str) -> Self {
        self.set_credentials(user, password);
        self
    }

    /// [`Pull::with_credentials`], in place.
    pub fn set_credentials(&mut self, user: &str, password: &str) {
        self.basic = Some(format!(
            "Basic {}",
            base64(format!("{user}:{password}").as_bytes())
        ));
    }

    /// Send the credentials ([`Pull::set_credentials`]) only when pulling
    /// from `host` (`ghcr.io`, `docker.io`, `localhost:5000`: the registry as
    /// a name has it, or the host the pull talks to), and to the token server
    /// it names: a pull from any other registry is anonymous.
    pub fn set_credentials_host(&mut self, host: &str) {
        let host = host.trim().trim_end_matches('/');
        let host = host
            .strip_prefix("https://")
            .or_else(|| host.strip_prefix("http://"))
            .unwrap_or(host);
        self.credentials_host = Some(host.to_ascii_lowercase());
    }

    /// [`Pull::set_credentials_host`] from `NIXVM_REGISTRY_HOST`, when that
    /// is set: what binds `NIXVM_REGISTRY_USER`/`NIXVM_REGISTRY_PASSWORD` to
    /// one registry.
    #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
    pub(crate) fn credentials_host_from_env(&mut self) {
        if let Some(h) = crate::env::var("NIXVM_REGISTRY_HOST").filter(|h| !h.trim().is_empty()) {
            self.set_credentials_host(&h);
        }
    }

    /// Whether the credentials may go to this pull's registry at all.
    fn credentials_bound_here(&self) -> bool {
        let Some(want) = &self.credentials_host else {
            return true;
        };
        let want = match want.as_str() {
            "index.docker.io" | "registry-1.docker.io" => "docker.io",
            w => w,
        };
        let registry = self.reference.registry.to_ascii_lowercase();
        let base = url_authority(&self.base).map(str::to_ascii_lowercase);
        let base_host = base.as_deref().map(|a| host_of(a).to_string());
        want == registry || base.as_deref() == Some(want) || base_host.as_deref() == Some(want)
    }

    /// The `Basic …` header to send to `url`, if the credentials may go
    /// there: bound to this registry, and over `https` (or to a loopback
    /// host).
    fn basic_for(&self, url: &str) -> Option<&String> {
        let b = self.basic.as_ref()?;
        (self.credentials_bound_here() && (is_https(url) || url_is_loopback(url))).then_some(b)
    }

    /// Whether the registry the pull talks to is this machine.
    pub(crate) fn registry_is_loopback(&self) -> bool {
        url_is_loopback(&self.base)
    }

    /// The registry the pull talks to: `https://registry-1.docker.io`, or a
    /// mirror's.
    #[cfg_attr(
        not(any(
            all(feature = "fetch", not(target_arch = "wasm32")),
            feature = "oci-net"
        )),
        allow(dead_code)
    )]
    pub(crate) fn registry_base(&self) -> &str {
        &self.base
    }

    /// The token server's URL, when [`Pull::next_request`] asks for a token.
    #[cfg_attr(
        not(any(
            all(feature = "fetch", not(target_arch = "wasm32")),
            feature = "oci-net"
        )),
        allow(dead_code)
    )]
    pub(crate) fn token_url(&self) -> Option<&str> {
        match &self.step {
            Step::Token { url, .. } => Some(url),
            _ => None,
        }
    }

    /// Talk to `base` (`https://mirror.example`) instead of the registry the
    /// name says: a mirror or a pull-through cache.
    #[must_use]
    pub fn with_registry_base(mut self, base: &str) -> Self {
        self.set_registry_base(base);
        self
    }

    /// [`Pull::with_registry_base`], in place.
    pub fn set_registry_base(&mut self, base: &str) {
        self.base = base.trim_end_matches('/').to_string();
    }

    /// The image being pulled.
    #[must_use]
    pub fn reference(&self) -> &Reference {
        &self.reference
    }

    /// The platform being pulled.
    #[must_use]
    pub fn platform(&self) -> Platform {
        self.platform
    }

    /// The next thing to fetch; `None` once the pull is done.
    #[must_use]
    pub fn next_request(&self) -> Option<Request> {
        let repo = &self.reference.repository;
        let mut headers = Vec::new();
        let (url, digest) = match &self.step {
            Step::Done => return None,
            Step::Token { url, .. } => {
                if let Some(b) = self.basic_for(url) {
                    headers.push(("authorization".to_string(), b.clone()));
                }
                return Some(Request {
                    url: url.clone(),
                    headers,
                    digest: None,
                });
            }
            Step::Manifest(r) => {
                headers.push(("accept".to_string(), MANIFEST_TYPES.to_string()));
                let digest = r.starts_with("sha256:").then(|| r.clone());
                (format!("{}/v2/{repo}/manifests/{r}", self.base), digest)
            }
            Step::Config => (
                format!("{}/v2/{repo}/blobs/{}", self.base, self.config_digest),
                Some(self.config_digest.clone()),
            ),
            Step::Layer(i) => (
                format!("{}/v2/{repo}/blobs/{}", self.base, self.layer_digests[*i]),
                Some(self.layer_digests[*i].clone()),
            ),
        };
        if let Some(a) = &self.auth {
            headers.push(("authorization".to_string(), a.clone()));
        }
        Some(Request {
            url,
            headers,
            digest,
        })
    }

    /// Take the response to the last [`Pull::next_request`].
    ///
    /// # Errors
    /// What the registry said, or what's wrong with what it sent.
    pub fn feed(&mut self, resp: Response) -> Result<(), OciError> {
        let step = std::mem::replace(&mut self.step, Step::Done);
        match self.advance(step, resp) {
            Ok(next) => {
                self.step = next;
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    fn advance(&mut self, step: Step, resp: Response) -> Result<Step, OciError> {
        if let Step::Token { then, .. } = step {
            if resp.status != 200 {
                return Err(OciError::Registry(format!(
                    "the token server refused ({}): {}",
                    resp.status,
                    snippet(&resp.body)
                )));
            }
            let v =
                json::parse(&resp.body).map_err(|e| OciError::Registry(format!("token: {e}")))?;
            let token = v
                .str_at("token")
                .or_else(|| v.str_at("access_token"))
                .ok_or_else(|| OciError::Registry("the token server sent no token".into()))?;
            self.auth = Some(format!("Bearer {token}"));
            return Ok(*then);
        }
        if resp.status == 401 {
            let challenge = resp
                .header("www-authenticate")
                .unwrap_or_default()
                .to_string();
            self.tokens += 1;
            if self.tokens > 3 {
                return Err(OciError::Registry(format!(
                    "{} refused access: {}",
                    self.reference,
                    registry_error(&resp.body)
                )));
            }
            return self.challenge(&challenge, step);
        }
        if resp.status != 200 {
            let what = match &step {
                Step::Manifest(_) => format!("{}", self.reference),
                _ => "a blob".to_string(),
            };
            let hint = if resp.status == 404 {
                " (no such image or tag)"
            } else {
                ""
            };
            return Err(OciError::Registry(format!(
                "GET {what}: HTTP {}{hint}: {}",
                resp.status,
                registry_error(&resp.body)
            )));
        }
        match step {
            Step::Manifest(r) => {
                if r.starts_with("sha256:") {
                    verify(&r, &resp.body)?;
                }
                let v = json::parse(&resp.body)
                    .map_err(|e| OciError::Manifest(format!("{}: {e}", self.reference)))?;
                // Asked for by tag, the document is named by what it hashes
                // to: the digest the tag stands for, today.
                let by_tag = (!r.starts_with("sha256:")).then(|| super::digest_of(&resp.body));
                if by_tag.is_some() {
                    self.tag_digest.clone_from(&by_tag);
                }
                let media = v
                    .str_at("mediaType")
                    .or_else(|| resp.header("content-type"))
                    .unwrap_or_default()
                    .to_string();
                if v.get("manifests").is_some() || media.contains("index") || media.contains("list")
                {
                    // An index of an index of an index: a registry could
                    // keep that up for ever.
                    self.indexes += 1;
                    if self.indexes > MAX_INDEXES {
                        return Err(OciError::Manifest(format!(
                            "{}: an index of indexes, more than {MAX_INDEXES} deep",
                            self.reference
                        )));
                    }
                    let d = pick_manifest(&v, self.platform)?;
                    if !super::is_digest(&d) {
                        return Err(OciError::Manifest(format!("unsupported digest {d}")));
                    }
                    return Ok(Step::Manifest(d));
                }
                if v.get("schemaVersion").and_then(Value::as_u64) == Some(1) {
                    return Err(OciError::Manifest(
                        "a schema 1 manifest: too old, push the image again with a current tool"
                            .into(),
                    ));
                }
                self.manifest_digest = Some(by_tag.unwrap_or(r));
                self.config_digest = v
                    .get("config")
                    .and_then(|c| c.str_at("digest"))
                    .ok_or_else(|| OciError::Manifest("a manifest without a config".into()))?
                    .to_string();
                if !super::is_digest(&self.config_digest) {
                    return Err(OciError::Manifest(format!(
                        "unsupported digest {}",
                        self.config_digest
                    )));
                }
                let layers = v.get("layers").map(Value::as_array).unwrap_or_default();
                if layers.len() > MAX_LAYERS {
                    return Err(OciError::Manifest(format!(
                        "{}: {} layers, more than {MAX_LAYERS}",
                        self.reference,
                        layers.len()
                    )));
                }
                for l in layers {
                    let d = l
                        .str_at("digest")
                        .ok_or_else(|| OciError::Manifest("a layer without a digest".into()))?;
                    if !super::is_digest(d) {
                        return Err(OciError::Manifest(format!("unsupported digest {d}")));
                    }
                    self.layer_digests.push(d.to_string());
                    self.layer_sizes
                        .push(l.get("size").and_then(Value::as_u64).unwrap_or(0));
                }
                // The layers are kept (in memory or on the disk) until they
                // are flattened, which holds them all within the budget.
                let total = self.declared_bytes();
                if total > super::image_budget() {
                    return Err(OciError::Layer(format!(
                        "{}: its layers come to {} MiB, more than this machine can hold \
                         ({} MiB)",
                        self.reference,
                        total >> 20,
                        super::image_budget() >> 20
                    )));
                }
                Ok(Step::Config)
            }
            Step::Config => {
                verify(&self.config_digest, &resp.body)?;
                let config = ImageConfig::parse(&resp.body)?;
                check_platform(&config, self.platform)?;
                self.config = Some(config);
                Ok(if self.layer_digests.is_empty() {
                    Step::Done
                } else {
                    Step::Layer(0)
                })
            }
            Step::Layer(i) => {
                verify(&self.layer_digests[i], &resp.body)?;
                self.bytes += resp.body.len() as u64;
                self.layers.push(resp.body);
                Ok(if i + 1 < self.layer_digests.len() {
                    Step::Layer(i + 1)
                } else {
                    Step::Done
                })
            }
            Step::Token { .. } | Step::Done => Ok(Step::Done),
        }
    }

    /// Answer a `401`: fetch a `Bearer` token, or use the credentials for
    /// `Basic`, then try `step` again.
    fn challenge(&mut self, challenge: &str, step: Step) -> Result<Step, OciError> {
        let (scheme, params) = challenge.split_once(' ').unwrap_or((challenge, ""));
        if scheme.eq_ignore_ascii_case("basic") {
            return match (self.basic_for(&self.base), &self.basic) {
                (Some(b), _) => {
                    self.auth = Some(b.clone());
                    Ok(step)
                }
                (None, Some(_)) => Err(OciError::Registry(format!(
                    "{} needs a login (Basic auth), and the credentials aren't sent there: \
                     {}",
                    self.reference.registry,
                    if self.credentials_bound_here() {
                        "not over plain http"
                    } else {
                        "NIXVM_REGISTRY_HOST names another registry"
                    }
                ))),
                (None, None) => Err(OciError::Registry(format!(
                    "{} needs a login (Basic auth)",
                    self.reference.registry
                ))),
            };
        }
        if !scheme.eq_ignore_ascii_case("bearer") {
            return Err(OciError::Registry(format!(
                "unsupported auth challenge {challenge:?}"
            )));
        }
        let params = challenge_params(params);
        let get = |k: &str| {
            params
                .iter()
                .find(|(n, _)| n.eq_ignore_ascii_case(k))
                .map(|(_, v)| v.as_str())
        };
        let realm = get("realm")
            .ok_or_else(|| OciError::Registry("a Bearer challenge without a realm".into()))?;
        // The realm is the registry's word, and the login goes to it.
        let is = |scheme: &str| {
            realm
                .get(..scheme.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(scheme))
        };
        if !is("https://") && !is("http://") {
            return Err(OciError::Registry(format!(
                "a Bearer challenge whose realm isn't an http(s) URL: {realm:?}"
            )));
        }
        // A plain-http token server only for a registry on this machine
        // (where the token, and any login, never cross a network).
        if !is("https://") && !self.registry_is_loopback() {
            return Err(OciError::Registry(format!(
                "a Bearer challenge whose realm isn't https: {realm:?}"
            )));
        }
        if realm.bytes().any(|b| b.is_ascii_control() || b == b' ') {
            return Err(OciError::Registry(format!(
                "a Bearer challenge whose realm isn't a URL: {realm:?}"
            )));
        }
        let mut url = realm.to_string();
        let mut sep = if url.contains('?') { '&' } else { '?' };
        if let Some(service) = get("service") {
            let _ = write!(url, "{sep}service={}", urlencode(service));
            sep = '&';
        }
        let scope = get("scope").map_or_else(
            || format!("repository:{}:pull", self.reference.repository),
            str::to_string,
        );
        let _ = write!(url, "{sep}scope={}", urlencode(&scope));
        Ok(Step::Token {
            url,
            then: Box::new(step),
        })
    }

    /// The digest of the image manifest for the wanted platform, once it's in.
    #[must_use]
    pub fn manifest_digest(&self) -> Option<&str> {
        self.manifest_digest.as_deref()
    }

    /// The digest of what the reference's tag named — an index of platforms,
    /// or one image's manifest — once the registry has said: what the same
    /// name with `@` and this digest pulls again, whatever the tag is moved
    /// to since. `None` for a reference by digest, which asks for no tag.
    #[must_use]
    pub fn tag_digest(&self) -> Option<&str> {
        self.tag_digest.as_deref()
    }

    /// Whether [`Pull::next_request`] asks what the reference's tag names.
    #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
    pub(crate) fn wants_tag(&self) -> bool {
        matches!(&self.step, Step::Manifest(r) if !r.starts_with("sha256:"))
    }

    /// The image's config, once it's in (before the first layer is asked
    /// for).
    #[must_use]
    pub fn config(&self) -> Option<&ImageConfig> {
        self.config.as_ref()
    }

    /// The layers' digests, bottom first, once the manifest is in.
    #[must_use]
    pub fn layer_digests(&self) -> &[String] {
        &self.layer_digests
    }

    /// Which layer [`Pull::next_request`] asks for, when it asks for one.
    #[must_use]
    pub fn wanted_layer(&self) -> Option<usize> {
        match self.step {
            Step::Layer(i) => Some(i),
            _ => None,
        }
    }

    /// How large the manifest says the layer [`Pull::wanted_layer`] names
    /// is, where it says: a registry that sends more is stopped there.
    #[cfg(any(
        all(feature = "fetch", not(target_arch = "wasm32")),
        feature = "oci-net"
    ))]
    pub(crate) fn wanted_layer_size(&self) -> Option<u64> {
        match self.step {
            Step::Layer(i) => Some(self.layer_sizes[i]).filter(|&n| n != 0),
            _ => None,
        }
    }

    /// Instead of [`Pull::feed`]ing the layer [`Pull::wanted_layer`] names,
    /// say that the caller has it — fetched (or found) and checked against
    /// its digest — and keeps it itself: a driver that streams layers to disk
    /// rather than through memory. The pull moves on without the layer, and
    /// [`Pull::finish`] refuses then: the caller assembles the image.
    pub fn layer_kept(&mut self) {
        if let Step::Layer(i) = self.step {
            self.layer_kept_len(self.layer_sizes[i]);
        }
    }

    /// [`Pull::layer_kept`], the layer `len` bytes as it arrived.
    #[cfg_attr(
        not(all(feature = "fetch", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn layer_kept_len(&mut self, len: u64) {
        if let Step::Layer(i) = self.step {
            self.bytes = self.bytes.saturating_add(len);
            self.kept += 1;
            self.step = if i + 1 < self.layer_digests.len() {
                Step::Layer(i + 1)
            } else {
                Step::Done
            };
        }
    }

    /// How many more bytes the layers of the pull may come to: what's left
    /// of the budget once those fetched are counted, and those still to come
    /// as large as their manifest says.
    #[cfg_attr(
        not(any(
            all(feature = "fetch", not(target_arch = "wasm32")),
            feature = "oci-net"
        )),
        allow(dead_code)
    )]
    pub(crate) fn layer_room(&self) -> u64 {
        let later = match self.step {
            Step::Layer(i) => self.layer_sizes[i + 1..]
                .iter()
                .fold(0u64, |sum, &n| sum.saturating_add(n)),
            _ => 0,
        };
        super::image_budget()
            .saturating_sub(self.bytes)
            .saturating_sub(later)
    }

    /// The layers' sizes as the manifest gives them, added up.
    fn declared_bytes(&self) -> u64 {
        self.layer_sizes
            .iter()
            .fold(0, |sum, &n| sum.saturating_add(n))
    }

    /// Whether everything has been fetched.
    #[must_use]
    pub fn is_done(&self) -> bool {
        matches!(self.step, Step::Done) && self.config.is_some()
    }

    /// `(layers fetched, layers in all, bytes fetched, bytes in all)`: the
    /// totals are known once the manifest is in.
    #[must_use]
    pub fn progress(&self) -> (usize, usize, u64, u64) {
        (
            self.layers.len() + self.kept,
            self.layer_digests.len(),
            self.bytes,
            // (Sizes are the manifest's word: they needn't add up.)
            self.declared_bytes(),
        )
    }

    /// The pulled image, its layers uncompressed.
    ///
    /// # Errors
    /// [`OciError::Fetch`] if the pull isn't done, or the caller kept layers
    /// itself ([`Pull::layer_kept`]); [`OciError::Layer`] for a layer that
    /// doesn't uncompress.
    pub fn finish(self) -> Result<Image, OciError> {
        if !self.is_done() {
            return Err(OciError::Fetch("the pull isn't finished".into()));
        }
        if self.kept > 0 {
            return Err(OciError::Fetch(
                "the caller kept the layers: the pull has none to hand over".into(),
            ));
        }
        let layers = super::decompress_layers(self.layers.into_iter().map(Ok))?;
        Ok(Image {
            config: self.config.unwrap_or_default(),
            layers,
            digest: self.manifest_digest,
        })
    }
}

/// The digest of `platform`'s image in an index (a manifest list). A 32-bit
/// ARM platform takes the best `arm` variant it runs
/// ([`Platform::arm_variants`]).
pub(super) fn pick_manifest(index: &Value, platform: Platform) -> Result<String, OciError> {
    let want = platform.architecture();
    let entries = index
        .get("manifests")
        .map(Value::as_array)
        .unwrap_or_default();
    let mut seen = Vec::new();
    let mut fallback = None;
    // For 32-bit ARM: (rank in `arm_variants`, digest) of the best so far.
    let mut arm: Option<(usize, String)> = None;
    for m in entries {
        let Some(d) = m.str_at("digest") else {
            continue;
        };
        match m.get("platform") {
            Some(p) => {
                let (os, a, variant) = (
                    p.str_at("os").unwrap_or(""),
                    p.str_at("architecture").unwrap_or(""),
                    p.str_at("variant"),
                );
                // Build attestations are listed as unknown/unknown.
                if os == "unknown" {
                    continue;
                }
                if os == "linux" && a == want {
                    if platform.is_arm32() {
                        let rank = platform.arm_variants().iter().position(|v| *v == variant);
                        if let Some(rank) = rank
                            && arm.as_ref().is_none_or(|(best, _)| rank < *best)
                        {
                            arm = Some((rank, d.to_string()));
                        }
                    } else if platform != Platform::Arm64 || variant.is_none_or(|v| v == "v8") {
                        // arm64 images are v8 (or unmarked).
                        return Ok(d.to_string());
                    }
                }
                seen.push(match variant {
                    Some(v) if a == "arm" => format!("{os}/{a}/{v}"),
                    _ => format!("{os}/{a}"),
                });
            }
            // An entry without a platform (a plain OCI layout's): take it if
            // it's the only one.
            None => fallback = Some(d.to_string()),
        }
    }
    if let Some((_, d)) = arm {
        return Ok(d);
    }
    if seen.is_empty()
        && let Some(d) = fallback
    {
        return Ok(d);
    }
    Err(OciError::Platform(format!(
        "no {platform} image (it has {})",
        if seen.is_empty() {
            "none".to_string()
        } else {
            seen.join(", ")
        }
    )))
}

/// `realm="…",service="…"` → pairs.
fn challenge_params(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = s.trim();
    while !rest.is_empty() {
        let Some(eq) = rest.find('=') else { break };
        let key = rest[..eq].trim().trim_start_matches(',').trim().to_string();
        rest = &rest[eq + 1..];
        let value;
        if let Some(r) = rest.strip_prefix('"') {
            let end = r.find('"').unwrap_or(r.len());
            value = r[..end].to_string();
            rest = r.get(end + 1..).unwrap_or("");
        } else {
            let end = rest.find(',').unwrap_or(rest.len());
            value = rest[..end].trim().to_string();
            rest = &rest[end..];
        }
        rest = rest.trim_start_matches([',', ' ']);
        out.push((key, value));
    }
    out
}

/// Whether `url` is `https://…`.
fn is_https(url: &str) -> bool {
    url.get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
}

/// `host[:port]` of an `http(s)://` URL (without any `user@`).
pub(crate) fn url_authority(url: &str) -> Option<&str> {
    let (_, rest) = url.split_once("://")?;
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    Some(authority.rsplit('@').next().unwrap_or(authority))
}

/// The host of `host[:port]` (an IPv6 one without its brackets).
pub(crate) fn host_of(authority: &str) -> &str {
    if let Some(v6) = authority.strip_prefix('[') {
        return v6.split(']').next().unwrap_or(v6);
    }
    match authority.rsplit_once(':') {
        Some((h, p)) if p.bytes().all(|b| b.is_ascii_digit()) => h,
        _ => authority,
    }
}

/// Whether `host` is this machine: `localhost`, `127/8`, `::1`.
pub(crate) fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Whether `url`'s host is this machine.
pub(crate) fn url_is_loopback(url: &str) -> bool {
    url_authority(url).is_some_and(|a| is_loopback_host(host_of(a)))
}

fn urlencode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in data.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(T[(n >> (18 - 6 * i)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// The start of a body, for an error message.
fn snippet(body: &[u8]) -> String {
    let s = String::from_utf8_lossy(&body[..body.len().min(200)]);
    s.trim().to_string()
}

/// A registry's `{"errors":[{"code","message"}]}`, or the body's start.
fn registry_error(body: &[u8]) -> String {
    if let Ok(v) = json::parse(body)
        && let Some(e) = v.get("errors").and_then(|e| e.as_array().first().cloned())
    {
        return format!(
            "{} {}",
            e.str_at("code").unwrap_or(""),
            e.str_at("message").unwrap_or("")
        )
        .trim()
        .to_string();
    }
    snippet(body)
}

#[cfg(test)]
mod tests {
    use super::super::digest_of;
    use super::super::flatten::tests::{entry, tar};
    use super::*;

    fn ok(body: &[u8]) -> Response {
        Response {
            status: 200,
            headers: vec![],
            body: body.to_vec(),
        }
    }

    #[test]
    fn a_pull_follows_the_registry_protocol() {
        let layer = tar(&[
            entry("bin/", b'5', "", b""),
            entry("bin/sh", b'0', "", b"x"),
        ]);
        let mut gz = Vec::new();
        {
            // A stored (uncompressed) deflate stream inside gzip framing is
            // still gzip; the plain tar is fine too — use the tar as is.
            gz.extend_from_slice(&layer);
        }
        let config = br#"{"architecture":"arm64","os":"linux","config":{"Cmd":["/bin/sh"]}}"#;
        let manifest = format!(
            r#"{{"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json",
            "config":{{"digest":"{}"}},"layers":[{{"digest":"{}","size":{}}}]}}"#,
            digest_of(config),
            digest_of(&gz),
            gz.len()
        );
        let index = format!(
            r#"{{"schemaVersion":2,"mediaType":"application/vnd.oci.image.index.v1+json","manifests":[
            {{"digest":"sha256:{}","platform":{{"architecture":"unknown","os":"unknown"}}}},
            {{"digest":"{}","platform":{{"architecture":"arm64","os":"linux","variant":"v8"}}}}]}}"#,
            "0".repeat(64),
            digest_of(manifest.as_bytes())
        );
        let mut p = Pull::new("alpine:3.20", Arch::Aarch64).unwrap();
        let r = p.next_request().unwrap();
        assert_eq!(
            r.url,
            "https://registry-1.docker.io/v2/library/alpine/manifests/3.20"
        );
        assert!(
            r.headers
                .iter()
                .any(|(k, v)| k == "accept" && v.contains("oci.image.index"))
        );
        p.feed(Response {
            status: 401,
            headers: vec![(
                "WWW-Authenticate".into(),
                r#"Bearer realm="https://auth.docker.io/token",service="registry.docker.io",scope="repository:library/alpine:pull""#.into(),
            )],
            body: vec![],
        })
        .unwrap();
        let r = p.next_request().unwrap();
        assert_eq!(
            r.url,
            "https://auth.docker.io/token?service=registry.docker.io&scope=repository%3Alibrary%2Falpine%3Apull"
        );
        p.feed(ok(br#"{"token":"T"}"#)).unwrap();
        let r = p.next_request().unwrap();
        assert!(
            r.headers
                .contains(&("authorization".into(), "Bearer T".into()))
        );
        p.feed(ok(index.as_bytes())).unwrap();
        let r = p.next_request().unwrap();
        assert_eq!(
            r.digest.as_deref(),
            Some(digest_of(manifest.as_bytes()).as_str())
        );
        // A manifest that doesn't match the digest it was asked for by.
        let mut bad = Pull::new("alpine", Arch::Aarch64).unwrap();
        bad.feed(ok(index.as_bytes())).unwrap();
        assert!(matches!(bad.feed(ok(b"{}")), Err(OciError::Digest { .. })));
        p.feed(ok(manifest.as_bytes())).unwrap();
        assert_eq!(p.progress(), (0, 1, 0, gz.len() as u64));
        let r = p.next_request().unwrap();
        assert!(r.url.ends_with(&format!("/blobs/{}", digest_of(config))));
        p.feed(ok(config)).unwrap();
        p.feed(ok(&gz)).unwrap();
        assert!(p.next_request().is_none());
        let img = p.finish().unwrap();
        assert_eq!(img.config.cmd, vec!["/bin/sh"]);
        assert_eq!(
            img.digest.as_deref(),
            Some(digest_of(manifest.as_bytes()).as_str())
        );
        assert!(img.rootfs_tar().unwrap().windows(6).any(|w| w == b"bin/sh"));

        // No amd64 image in that index.
        let mut p = Pull::new("alpine", Arch::X86_64).unwrap();
        let e = p.feed(ok(index.as_bytes())).unwrap_err().to_string();
        assert!(
            e.contains("no linux/amd64 image (it has linux/arm64)"),
            "{e}"
        );
        // An error the registry explains.
        let mut p = Pull::new("nope/nope", Arch::X86_64).unwrap();
        let e = p
            .feed(Response {
                status: 404,
                headers: vec![],
                body: br#"{"errors":[{"code":"MANIFEST_UNKNOWN","message":"manifest unknown"}]}"#
                    .to_vec(),
            })
            .unwrap_err()
            .to_string();
        assert!(e.contains("MANIFEST_UNKNOWN manifest unknown"), "{e}");
    }

    /// An index listing `(architecture, variant)` builds, each's digest
    /// `sha256:<n>` (its position, padded).
    fn index(builds: &[(&str, Option<&str>)]) -> Value {
        let entries: Vec<String> = builds
            .iter()
            .enumerate()
            .map(|(n, (a, v))| {
                let variant = v.map(|v| format!(r#","variant":"{v}""#)).unwrap_or_default();
                format!(
                    r#"{{"digest":"sha256:{n:064}","platform":{{"architecture":"{a}","os":"linux"{variant}}}}}"#
                )
            })
            .collect();
        json::parse(format!(r#"{{"manifests":[{}]}}"#, entries.join(",")).as_bytes()).unwrap()
    }

    #[test]
    fn a_32_bit_arm_platform_picks_the_best_variant_it_runs() {
        type Builds<'a> = &'a [(&'a str, Option<&'a str>)];
        // The position of the build picked.
        let pick = |builds: Builds, p: Platform| {
            pick_manifest(&index(builds), p)
                .map(|d| d[7..].parse::<usize>().unwrap())
                .map_err(|e| e.to_string())
        };
        let all: Builds = &[
            ("amd64", None),
            ("arm", Some("v6")),
            ("arm", Some("v7")),
            ("arm64", Some("v8")),
        ];
        // Each its own, wherever it's listed.
        assert_eq!(pick(all, Platform::ArmV7), Ok(2));
        assert_eq!(pick(&[all[2], all[1]], Platform::ArmV7), Ok(0));
        assert_eq!(pick(all, Platform::ArmV6), Ok(1));
        assert_eq!(pick(all, Platform::Arm64), Ok(3));
        assert_eq!(pick(all, Platform::Amd64), Ok(0));
        // v7 takes an unmarked arm build before a v6 one, and a v6 one.
        assert_eq!(pick(&[all[1], ("arm", None)], Platform::ArmV7), Ok(1));
        assert_eq!(pick(&[all[1]], Platform::ArmV7), Ok(0));
        // v6 doesn't take a v7 build; arm64 and 32-bit ARM don't mix.
        let e = pick(&[all[2], all[0]], Platform::ArmV6).unwrap_err();
        assert!(
            e.contains("no linux/arm/v6 image (it has linux/arm/v7, linux/amd64)"),
            "{e}"
        );
        assert!(pick(&[all[2]], Platform::Arm64).is_err());
        assert!(pick(&[("arm64", None)], Platform::ArmV7).is_err());
    }

    #[test]
    fn credentials_and_challenges() {
        assert_eq!(base64(b"user:pass"), "dXNlcjpwYXNz");
        assert_eq!(base64(b"ab"), "YWI=");
        let p = challenge_params(
            r#"realm="https://ghcr.io/token",service="ghcr.io",scope="repository:a/b:pull""#,
        );
        assert_eq!(p[1], ("service".into(), "ghcr.io".into()));
        let mut p = Pull::new("ghcr.io/a/b", Arch::X86_64)
            .unwrap()
            .with_credentials("u", "p");
        p.feed(Response {
            status: 401,
            headers: vec![("www-authenticate".into(), r#"Basic realm="x""#.into())],
            body: vec![],
        })
        .unwrap();
        let r = p.next_request().unwrap();
        assert!(
            r.headers
                .contains(&("authorization".into(), "Basic dTpw".into()))
        );
        assert!(r.url.starts_with("https://ghcr.io/v2/a/b/manifests/latest"));
    }

    /// A `401` with `challenge`.
    fn unauthorized(challenge: &str) -> Response {
        Response {
            status: 401,
            headers: vec![("www-authenticate".into(), challenge.into())],
            body: vec![],
        }
    }

    fn authorization(r: &Request) -> Option<&str> {
        r.headers
            .iter()
            .find(|(k, _)| k == "authorization")
            .map(|(_, v)| v.as_str())
    }

    #[test]
    fn credentials_go_over_https_only_and_to_the_registry_they_are_bound_to() {
        let basic = Some("Basic dTpw");
        // A token server over https gets them; Basic over https too.
        let mut p = Pull::new("ghcr.io/a/b", Arch::X86_64)
            .unwrap()
            .with_credentials("u", "p");
        p.feed(unauthorized(r#"Bearer realm="https://ghcr.io/token""#))
            .unwrap();
        assert_eq!(authorization(&p.next_request().unwrap()), basic);

        // A plain-http registry that isn't this machine asks for Basic: no.
        let mut p = Pull::new("ghcr.io/a/b", Arch::X86_64)
            .unwrap()
            .with_credentials("u", "p")
            .with_registry_base("http://mirror.example");
        let e = p.feed(unauthorized(r#"Basic realm="x""#)).unwrap_err();
        assert!(e.to_string().contains("not over plain http"), "{e}");
        // One on this machine may.
        let mut p = Pull::new("localhost:5000/a/b", Arch::X86_64)
            .unwrap()
            .with_credentials("u", "p");
        p.feed(unauthorized(r#"Basic realm="x""#)).unwrap();
        assert_eq!(authorization(&p.next_request().unwrap()), basic);
        // A token server on this machine, for a registry on it, may too.
        let mut p = Pull::new("localhost:5000/a/b", Arch::X86_64)
            .unwrap()
            .with_credentials("u", "p");
        p.feed(unauthorized(
            r#"Bearer realm="http://127.0.0.1:5000/token""#,
        ))
        .unwrap();
        assert_eq!(authorization(&p.next_request().unwrap()), basic);

        // Bound to another registry: anonymous here, for a token and for
        // Basic.
        for bound in ["docker.io", "https://quay.io/"] {
            let mut p = Pull::new("ghcr.io/a/b", Arch::X86_64)
                .unwrap()
                .with_credentials("u", "p");
            p.set_credentials_host(bound);
            p.feed(unauthorized(r#"Bearer realm="https://ghcr.io/token""#))
                .unwrap();
            assert_eq!(authorization(&p.next_request().unwrap()), None, "{bound}");
            let mut p = Pull::new("ghcr.io/a/b", Arch::X86_64)
                .unwrap()
                .with_credentials("u", "p");
            p.set_credentials_host(bound);
            let e = p.feed(unauthorized(r#"Basic realm="x""#)).unwrap_err();
            assert!(e.to_string().contains("NIXVM_REGISTRY_HOST"), "{e}");
        }
        // Bound to this one, by its name or the host it's reached at: sent,
        // to the token server it names on another host too.
        for (name, bound) in [
            ("ghcr.io/a/b", "GHCR.io"),
            ("alpine", "docker.io"),
            ("alpine", "index.docker.io"),
            ("alpine", "registry-1.docker.io"),
        ] {
            let mut p = Pull::new(name, Arch::X86_64)
                .unwrap()
                .with_credentials("u", "p");
            p.set_credentials_host(bound);
            p.feed(unauthorized(
                r#"Bearer realm="https://auth.docker.io/token""#,
            ))
            .unwrap();
            assert_eq!(authorization(&p.next_request().unwrap()), basic, "{bound}");
        }
    }

    #[test]
    fn a_digest_that_is_a_path_is_refused_where_the_manifest_is_read() {
        // A digest names a request and a file in the cache.
        let good = digest_of(b"x");
        let manifest = |config: &str, layer: &str| {
            format!(
                r#"{{"schemaVersion":2,"config":{{"digest":"{config}"}},"layers":[{{"digest":"{layer}"}}]}}"#
            )
        };
        for bad in [
            "sha256:../../../../home/user/.ssh/id_ed25519",
            "sha256:/etc/passwd",
            "x:/etc/passwd",
            "/etc/passwd",
            "sha256:",
        ] {
            for body in [
                manifest(bad, &good),
                manifest(&good, bad),
                format!(
                    r#"{{"manifests":[{{"digest":"{bad}","platform":{{"architecture":"amd64","os":"linux"}}}}]}}"#
                ),
            ] {
                let mut p = Pull::new("alpine", Arch::X86_64).unwrap();
                let e = p.feed(ok(body.as_bytes())).unwrap_err();
                assert!(e.to_string().contains("unsupported digest"), "{bad}: {e}");
            }
        }
        let mut p = Pull::new("alpine", Arch::X86_64).unwrap();
        p.feed(ok(manifest(&good, &good).as_bytes())).unwrap();
        assert_eq!(p.next_request().unwrap().digest, Some(good));
    }

    #[test]
    fn progress_takes_layer_sizes_that_do_not_add_up() {
        let config = br#"{"architecture":"amd64","os":"linux"}"#;
        let layer = digest_of(b"x");
        let manifest = format!(
            r#"{{"schemaVersion":2,"config":{{"digest":"{}"}},"layers":[
            {{"digest":"{layer}","size":18446744073709551615}},{{"digest":"{layer}","size":2}}]}}"#,
            digest_of(config),
        );
        // Sizes past what this machine holds: refused before any is fetched.
        let mut p = Pull::new("alpine", Arch::X86_64).unwrap();
        let e = p.feed(ok(manifest.as_bytes())).unwrap_err();
        assert!(
            e.to_string().contains("more than this machine can hold"),
            "{e}"
        );
        assert_eq!(p.progress(), (0, 2, 0, u64::MAX));

        // Sizes that do add up; a layer that says none has what's left.
        let manifest = format!(
            r#"{{"schemaVersion":2,"config":{{"digest":"{}"}},"layers":[
            {{"digest":"{layer}","size":3}},{{"digest":"{layer}"}},{{"digest":"{layer}","size":2}}]}}"#,
            digest_of(config),
        );
        let mut p = Pull::new("alpine", Arch::X86_64).unwrap();
        p.feed(ok(manifest.as_bytes())).unwrap();
        assert_eq!(p.progress(), (0, 3, 0, 5));
        p.feed(ok(config)).unwrap();
        let budget = super::super::image_budget();
        assert_eq!(p.layer_room(), budget - 2);
        p.layer_kept();
        assert_eq!(p.layer_room(), budget - 5);
        p.layer_kept_len(7);
        assert_eq!(p.layer_room(), budget - 10);
        p.layer_kept();
        assert_eq!(p.progress(), (3, 3, 12, 5));
        assert!(p.is_done());
    }

    #[test]
    fn a_manifest_of_too_many_layers_is_refused() {
        let layer = format!(r#"{{"digest":"{}","size":1}}"#, digest_of(b"x"));
        let manifest = |n: usize| {
            format!(
                r#"{{"schemaVersion":2,"config":{{"digest":"{}"}},"layers":[{}]}}"#,
                digest_of(b"c"),
                vec![layer.as_str(); n].join(",")
            )
        };
        let mut p = Pull::new("alpine", Arch::X86_64).unwrap();
        p.feed(ok(manifest(MAX_LAYERS).as_bytes())).unwrap();
        let mut p = Pull::new("alpine", Arch::X86_64).unwrap();
        let e = p.feed(ok(manifest(MAX_LAYERS + 1).as_bytes())).unwrap_err();
        assert!(e.to_string().contains("layers, more than"), "{e}");
    }

    #[test]
    fn a_realm_that_is_no_http_url_is_refused() {
        for (realm, fine) in [
            ("https://auth.example.com/token", true),
            ("HTTPS://auth.example.com/token", true),
            // Plain http for a registry on this machine only.
            ("HTTP://localhost:5000/token", false),
            ("http://auth.example.com/token", false),
            ("https://x/token\r\nx: y", false),
            ("", false),
            ("ftp://x/token", false),
            ("file:///etc/passwd", false),
            ("//x/token", false),
            ("httpx://x", false),
        ] {
            let mut p = Pull::new("ghcr.io/a/b", Arch::X86_64)
                .unwrap()
                .with_credentials("u", "p");
            let r = p.feed(Response {
                status: 401,
                headers: vec![(
                    "www-authenticate".into(),
                    format!(r#"Bearer realm="{realm}",service="s""#),
                )],
                body: vec![],
            });
            assert_eq!(r.is_ok(), fine, "{realm}");
            if let Err(e) = r {
                assert!(e.to_string().contains("realm"), "{realm}: {e}");
            }
        }
        let mut p = Pull::new("localhost:5000/a/b", Arch::X86_64).unwrap();
        p.feed(unauthorized(
            r#"Bearer realm="http://localhost:5000/token""#,
        ))
        .unwrap();
        assert_eq!(
            p.token_url(),
            Some("http://localhost:5000/token?scope=repository%3Aa%2Fb%3Apull")
        );
    }

    #[test]
    fn an_index_of_indexes_ends() {
        // Each answer an index of one entry: the next index.
        let mut p = Pull::new("alpine", Arch::X86_64).unwrap();
        let mut fed = 0;
        let e = loop {
            match p.feed(ok(chain(fed).as_bytes())) {
                Ok(()) => fed += 1,
                Err(e) => break e,
            }
            assert!(fed < 40, "still following indexes");
        };
        assert!(e.to_string().contains("index of indexes"), "{e}");
        assert_eq!(fed, MAX_INDEXES);
    }

    /// The `n`th of a chain of indexes that ends 40 on: each names the next
    /// by its digest.
    fn chain(n: u32) -> String {
        let next = if n >= 40 {
            digest_of(b"the end")
        } else {
            digest_of(chain(n + 1).as_bytes())
        };
        format!(
            r#"{{"manifests":[{{"digest":"{next}","platform":{{"architecture":"amd64","os":"linux"}}}}],"n":{n}}}"#
        )
    }
}
