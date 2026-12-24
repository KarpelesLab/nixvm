//! Docker/OCI images, run without a daemon.
//!
//! An image comes from a registry ([`Pull`], or [`pull`] natively with the
//! `fetch` feature) or from an archive (`docker save` output or an OCI image
//! layout, [`Image::from_archive`]). Its layers are flattened into one root
//! filesystem ([`Image::rootfs_tar`]), which [`crate::vm::Vm::boot_image`] and
//! [`crate::Sandbox`] mount read-only under a writable layer and run the
//! image's entrypoint in, with its environment, working directory and user
//! ([`Image::launch`]).
//!
//! [`Pull`] does no I/O of its own: it says which URL to fetch next and is
//! handed the response. The same pull runs natively over a blocking HTTP
//! client and in a browser over `fetch()` — where, since registries send no
//! CORS headers, the embedder routes the requests through a proxy.

pub(crate) mod flatten;
pub mod json;
mod platform;
mod pull;
mod reference;
mod tags;

#[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
pub(crate) mod fetch;
#[cfg(feature = "oci-net")]
pub mod net;

#[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
pub use fetch::{pull, pull_platform, pull_with};
pub use flatten::flatten;
pub use platform::Platform;
pub use pull::{Pull, Request, Response};
pub use reference::Reference;
pub use tags::{MAX_TAG_RECORD, PullPolicy, TagRecord};

use crate::abi::Arch;
use crate::fs::{MountTable, NodeKind};

/// What went wrong getting or running an image.
#[derive(Debug)]
pub enum OciError {
    /// The image name doesn't parse.
    Reference(String),
    /// The registry refused or failed a request.
    Registry(String),
    /// A manifest, index or config that isn't what the format says.
    Manifest(String),
    /// No image for the wanted platform.
    Platform(String),
    /// Content didn't match its digest.
    Digest { expected: String, got: String },
    /// A layer that isn't a readable (compressed) tar.
    Layer(String),
    /// Reading a local archive or cache.
    Io(std::io::Error),
    /// The network, or a build without a way to reach it.
    Fetch(String),
    /// The image can't be started as asked.
    Launch(String),
}

impl core::fmt::Display for OciError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Reference(m) => write!(f, "bad image name {m}"),
            Self::Registry(m) => write!(f, "registry: {m}"),
            Self::Manifest(m) => write!(f, "image manifest: {m}"),
            Self::Digest { expected, got } => {
                write!(
                    f,
                    "content doesn't match its digest: expected {expected}, got {got}"
                )
            }
            Self::Layer(m) => write!(f, "image layer: {m}"),
            Self::Io(e) => write!(f, "{e}"),
            Self::Platform(m) | Self::Fetch(m) | Self::Launch(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for OciError {}

impl From<std::io::Error> for OciError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// The largest a layer may decompress to: a guard against a decompression
/// bomb, well above any real image's.
#[cfg(target_arch = "wasm32")]
const MAX_LAYER_BYTES: u64 = 2 << 30;
#[cfg(not(target_arch = "wasm32"))]
const MAX_LAYER_BYTES: u64 = 64 << 30;

/// The architecture name images use for `arch`.
#[must_use]
pub fn platform_arch(arch: Arch) -> &'static str {
    match arch {
        Arch::X86_64 => "amd64",
        Arch::Aarch64 => "arm64",
    }
}

/// `sha256:` + the hex SHA-256 of `data`.
#[must_use]
pub fn digest_of(data: &[u8]) -> String {
    format!(
        "sha256:{}",
        crate::image::hex(&crate::image::sha256_bytes(data))
    )
}

/// Check `data` against `digest` (only `sha256:` digests are accepted).
///
/// # Errors
/// [`OciError::Digest`] on a mismatch or another algorithm.
pub fn verify(digest: &str, data: &[u8]) -> Result<(), OciError> {
    let got = digest_of(data);
    if got.eq_ignore_ascii_case(digest) {
        Ok(())
    } else {
        Err(OciError::Digest {
            expected: digest.to_string(),
            got,
        })
    }
}

/// Whether `digest` is `sha256:` and 64 hex digits: the only kind taken. A
/// digest is whatever a registry or an archive says, and it names a request
/// and a file in a cache: one that is anything else (`sha256:../../x`, an
/// absolute path) is refused where it is read.
#[must_use]
pub(crate) fn is_digest(digest: &str) -> bool {
    digest
        .strip_prefix("sha256:")
        .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// The most an image's layers may uncompress to, all of them together, and
/// its flattened root may come to: what this machine may give a guest
/// ([`crate::limits::guest_memory_ceiling`]: the layers and the root are
/// held in memory), where that is known, and at most the guard above. A
/// few kilobytes of gzip or zstd are gigabytes of zeros, a manifest may
/// name one layer a thousand times, and a hard link to a large file is
/// written out as a copy of it.
pub(crate) fn image_budget() -> u64 {
    MAX_LAYER_BYTES.min(crate::limits::known_memory_ceiling().unwrap_or(u64::MAX))
}

/// What an image larger than [`image_budget`] is refused with.
pub(crate) fn too_large() -> OciError {
    OciError::Layer(format!(
        "the image is larger than this machine can hold ({} MiB)",
        image_budget() >> 20
    ))
}

/// Uncompress a layer blob: gzip and zstd by their magic, else a plain tar.
///
/// # Errors
/// [`OciError::Layer`] for a corrupt stream, or one that would uncompress past
/// a decompression-bomb guard: what this machine may give a guest, at most
/// 64 GiB (2 GiB in the browser).
pub fn decompress(blob: &[u8]) -> Result<Vec<u8>, OciError> {
    decompress_within(blob, image_budget())
}

/// [`decompress`] to at most `max` bytes.
fn decompress_within(blob: &[u8], max: u64) -> Result<Vec<u8>, OciError> {
    let bad = |how: &str, e: compcol::Error| match e {
        compcol::Error::OutputLimitExceeded => too_large(),
        e => OciError::Layer(format!("{how}: {e:?}")),
    };
    if blob.starts_with(&[0x1f, 0x8b]) {
        compcol::vec::decompress_to_vec_capped::<compcol::gzip::Gzip>(blob, max)
            .map_err(|e| bad("gzip", e))
    } else if blob.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        compcol::vec::decompress_to_vec_capped::<compcol::zstd::Zstd>(blob, max)
            .map_err(|e| bad("zstd", e))
    } else if blob.len() as u64 > max {
        Err(too_large())
    } else {
        Ok(blob.to_vec())
    }
}

/// Uncompress an image's layers, in order: together they may come to
/// [`image_budget`] bytes.
///
/// # Errors
/// What `blobs` yields, or [`OciError::Layer`] as [`decompress`].
pub(crate) fn decompress_layers(
    blobs: impl IntoIterator<Item = Result<Vec<u8>, OciError>>,
) -> Result<Vec<Vec<u8>>, OciError> {
    let mut room = image_budget();
    blobs
        .into_iter()
        .map(|blob| {
            let layer = decompress_within(&blob?, room)?;
            room = room.saturating_sub(layer.len() as u64);
            Ok(layer)
        })
        .collect()
}

/// The parts of an image's config that say how it runs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageConfig {
    /// `amd64`, `arm64`, ….
    pub architecture: String,
    pub os: String,
    pub entrypoint: Vec<String>,
    pub cmd: Vec<String>,
    /// `KEY=VALUE` entries.
    pub env: Vec<String>,
    /// Empty means `/`.
    pub working_dir: String,
    /// `user`, `uid`, `user:group` or `uid:gid`; empty means root.
    pub user: String,
    /// `80/tcp`, ….
    pub exposed_ports: Vec<String>,
}

impl ImageConfig {
    /// Read an image config blob.
    ///
    /// # Errors
    /// [`OciError::Manifest`] if it isn't JSON.
    pub fn parse(blob: &[u8]) -> Result<Self, OciError> {
        let v = json::parse(blob).map_err(|e| OciError::Manifest(format!("image config: {e}")))?;
        let c = v.get("config").cloned().unwrap_or(json::Value::Null);
        let ports = match c.get("ExposedPorts") {
            Some(json::Value::Obj(m)) => m.iter().map(|(k, _)| k.clone()).collect(),
            _ => Vec::new(),
        };
        Ok(Self {
            architecture: v.str_at("architecture").unwrap_or_default().to_string(),
            os: v.str_at("os").unwrap_or_default().to_string(),
            entrypoint: c.strings_at("Entrypoint"),
            cmd: c.strings_at("Cmd"),
            env: c.strings_at("Env"),
            working_dir: c.str_at("WorkingDir").unwrap_or_default().to_string(),
            user: c.str_at("User").unwrap_or_default().to_string(),
            exposed_ports: ports,
        })
    }

    /// The guest architecture the image is built for, if nixvm runs it: a
    /// 32-bit ARM (`arm`) image runs on [`Arch::Aarch64`].
    #[must_use]
    pub fn arch(&self) -> Option<Arch> {
        match self.architecture.as_str() {
            "amd64" | "x86_64" => Some(Arch::X86_64),
            "arm64" | "aarch64" | "arm" => Some(Arch::Aarch64),
            _ => None,
        }
    }

    /// Work out the first process of an image with this config, whose root
    /// is mounted in `root`: what [`Image::launch`] does, for a root that
    /// came without its layers (one from the image cache).
    ///
    /// # Errors
    /// As [`Image::launch`].
    pub fn launch(&self, opts: &RunOptions, root: &mut MountTable) -> Result<Launch, OciError> {
        let c = self;
        let entry = opts
            .entrypoint
            .clone()
            .unwrap_or_else(|| c.entrypoint.clone());
        let args = if !opts.cmd.is_empty() {
            opts.cmd.clone()
        } else if opts.entrypoint.is_some() {
            Vec::new()
        } else {
            c.cmd.clone()
        };
        let mut argv: Vec<String> = entry.into_iter().chain(args).collect();
        if argv.is_empty() {
            return Err(OciError::Launch(
                "the image names no command to run (no Entrypoint or Cmd): give one".into(),
            ));
        }
        let mut env = c.env.clone();
        let set = |env: &mut Vec<String>, kv: &str| {
            let key = kv.split('=').next().unwrap_or(kv);
            env.retain(|e| e.split('=').next() != Some(key));
            env.push(kv.to_string());
        };
        for kv in &opts.env {
            set(&mut env, kv);
        }
        let has = |env: &[String], key: &str| env.iter().any(|e| e.split('=').next() == Some(key));
        if !has(&env, "PATH") {
            env.insert(
                0,
                "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".into(),
            );
        }
        if !has(&env, "HOSTNAME") {
            env.push("HOSTNAME=nixvm".into());
        }
        let user = opts.user.clone().unwrap_or_else(|| c.user.clone());
        let (uid, gid, home, groups) =
            crate::sandbox::resolve_user(&user, root).map_err(OciError::Launch)?;
        if !has(&env, "HOME") {
            env.push(format!("HOME={home}"));
        }
        let cwd = opts
            .working_dir
            .clone()
            .unwrap_or_else(|| c.working_dir.clone());
        let cwd = if cwd.is_empty() { "/".to_string() } else { cwd };
        if !argv[0].contains('/') {
            let path = env
                .iter()
                .find_map(|e| e.strip_prefix("PATH="))
                .unwrap_or("")
                .to_string();
            let found = path.split(':').filter(|d| !d.is_empty()).find_map(|d| {
                let p = format!("{}/{}", d.trim_end_matches('/'), argv[0]);
                let p = if p.starts_with('/') {
                    p
                } else {
                    format!("{cwd}/{p}")
                };
                let target = root.follow(&p)?;
                root.stat(&target)
                    .filter(|a| a.kind == NodeKind::File && a.mode & 0o111 != 0)
                    .map(|_| p)
            });
            match found {
                Some(p) => argv[0] = p,
                None => {
                    return Err(OciError::Launch(format!(
                        "{}: not found on the image's PATH ({path})",
                        argv[0]
                    )));
                }
            }
        } else if !argv[0].starts_with('/') {
            argv[0] = crate::kernel::path::normalize(&format!("{cwd}/{}", argv[0]));
        }
        Ok(Launch {
            argv,
            env,
            cwd,
            uid,
            gid,
            groups,
        })
    }
}

/// How to start an image, beyond what its config says: `docker run`'s knobs.
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    /// Replaces the image's entrypoint (`--entrypoint`), and its `Cmd` too
    /// unless [`RunOptions::cmd`] is given.
    pub entrypoint: Option<Vec<String>>,
    /// Replaces the image's `Cmd` when not empty.
    pub cmd: Vec<String>,
    /// `KEY=VALUE` entries added over the image's.
    pub env: Vec<String>,
    /// Replaces the image's user (`--user`).
    pub user: Option<String>,
    /// Replaces the image's working directory (`--workdir`).
    pub working_dir: Option<String>,
}

/// What [`Image::launch`] works out: the first process, as it starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    /// `argv[0]` is the program's path in the image.
    pub argv: Vec<String>,
    pub env: Vec<String>,
    pub cwd: String,
    pub uid: u32,
    pub gid: u32,
    /// Supplementary groups: those `/etc/group` lists the user in.
    pub groups: Vec<u32>,
}

/// A pulled or loaded image: its config and its layers, uncompressed.
#[derive(Debug, Clone)]
pub struct Image {
    pub config: ImageConfig,
    /// Bottom first.
    pub layers: Vec<Vec<u8>>,
    /// The manifest's digest, when known.
    pub digest: Option<String>,
}

impl Image {
    /// The root filesystem: the layers flattened into one tar.
    ///
    /// # Errors
    /// [`OciError::Layer`] for a layer that isn't a readable tar.
    pub fn rootfs_tar(&self) -> Result<Vec<u8>, OciError> {
        flatten(&self.layers)
    }

    /// The root filesystem as a guest mounts it: the layers flattened into
    /// an in-memory squashfs, read-only. With its manifest's digest known
    /// (pulled, or loaded from a layout naming it), a snapshot records it by
    /// that digest and `name` (how it was named: a reference, or a local
    /// layout or archive), and a restore makes it again from the image.
    ///
    /// # Errors
    /// [`OciError::Layer`] for a layer that isn't a readable tar, or the
    /// squashfs can't be built.
    pub fn root_fs(&self, name: &str) -> Result<crate::fs::FsToolMount, OciError> {
        let tar = self.rootfs_tar()?;
        let fs = crate::fs::FsToolMount::from_tar(&tar)
            .map_err(|e| OciError::Layer(format!("build the image's root: {e}")))?;
        // A local layout or archive by its full path.
        #[cfg(not(target_arch = "wasm32"))]
        let name = match std::fs::canonicalize(name) {
            Ok(p) if !name.is_empty() => p.to_string_lossy().into_owned(),
            _ => name.to_string(),
        };
        #[cfg(target_arch = "wasm32")]
        let name = name.to_string();
        Ok(match &self.digest {
            Some(d) => fs.with_origin(crate::fs::FsSource::Oci {
                reference: name,
                digest: d.clone(),
                platform: self.config.architecture.clone(),
            }),
            None => fs,
        })
    }

    /// Load an image from an archive: `docker save` output (optionally
    /// gzipped) or an OCI image layout as a tar. Where it holds several
    /// platforms, `arch`'s is taken.
    ///
    /// # Errors
    /// What's missing or malformed in the archive.
    pub fn from_archive(bytes: &[u8], arch: Arch) -> Result<Self, OciError> {
        Self::from_archive_for(bytes, arch.into())
    }

    /// [`Image::from_archive`], taking `platform`'s image (`linux/arm/v7`,
    /// …) where it holds several.
    ///
    /// # Errors
    /// As [`Image::from_archive`].
    pub fn from_archive_for(bytes: &[u8], platform: Platform) -> Result<Self, OciError> {
        let tar = decompress(bytes)?;
        let files = flatten::files(&tar)?;
        load(
            &|p: &str| files.get(p.trim_start_matches("./")).map(|d| d.to_vec()),
            platform,
        )
    }

    /// Load an image from an OCI image layout directory (or an unpacked
    /// `docker save`).
    ///
    /// # Errors
    /// As [`Image::from_archive`].
    pub fn from_dir(dir: &std::path::Path, arch: Arch) -> Result<Self, OciError> {
        Self::from_dir_for(dir, arch.into())
    }

    /// [`Image::from_dir`], taking `platform`'s image where it holds several.
    ///
    /// # Errors
    /// As [`Image::from_archive`].
    pub fn from_dir_for(dir: &std::path::Path, platform: Platform) -> Result<Self, OciError> {
        // The names are the image's own word (its manifest's `Layers`, a
        // digest): one that leaves `dir` is no file of the image.
        let inside = |p: &str| !p.starts_with('/') && p.split('/').all(|c| c != "..");
        load(
            &|p: &str| inside(p).then(|| std::fs::read(dir.join(p)).ok()).flatten(),
            platform,
        )
    }

    /// Work out the first process: argv (`argv[0]` found on the image's
    /// `PATH` when it has no `/`), environment, working directory and ids,
    /// looking names up in the image's `/etc/passwd` and `/etc/group`, read
    /// from `root`.
    ///
    /// # Errors
    /// [`OciError::Launch`] when there's nothing to run, the program isn't in
    /// the image, or the user or group isn't known.
    pub fn launch(&self, opts: &RunOptions, root: &mut MountTable) -> Result<Launch, OciError> {
        self.config.launch(opts, root)
    }
}

/// Read an image through `read` (a path in the archive → its bytes).
fn load(read: &dyn Fn(&str) -> Option<Vec<u8>>, platform: Platform) -> Result<Image, OciError> {
    let need =
        |p: &str| read(p).ok_or_else(|| OciError::Manifest(format!("the archive has no {p}")));
    let blob = |digest: &str| -> Result<Vec<u8>, OciError> {
        let (algo, hex) = digest
            .split_once(':')
            .ok_or_else(|| OciError::Manifest(format!("bad digest {digest:?}")))?;
        let data = need(&format!("blobs/{algo}/{hex}"))?;
        verify(digest, &data)?;
        Ok(data)
    };
    // `docker save`'s own manifest names the files directly.
    if let Some(m) = read("manifest.json") {
        let v = json::parse(&m).map_err(|e| OciError::Manifest(format!("manifest.json: {e}")))?;
        let first = v
            .as_array()
            .first()
            .ok_or_else(|| OciError::Manifest("manifest.json lists no image".into()))?;
        let config = ImageConfig::parse(&need(first.str_at("Config").unwrap_or_default())?)?;
        check_platform(&config, platform)?;
        let layers = decompress_layers(first.strings_at("Layers").iter().map(|p| need(p)))?;
        return Ok(Image {
            config,
            layers,
            digest: None,
        });
    }
    // An OCI image layout: index.json → (index →)* manifest → blobs.
    let index = need("index.json")?;
    let mut doc =
        json::parse(&index).map_err(|e| OciError::Manifest(format!("index.json: {e}")))?;
    let mut digest = None;
    for _ in 0..8 {
        if doc.get("manifests").is_some() {
            let d = pull::pick_manifest(&doc, platform)?;
            let data = blob(&d)?;
            doc = json::parse(&data).map_err(|e| OciError::Manifest(format!("{d}: {e}")))?;
            digest = Some(d);
            continue;
        }
        let config_digest = doc
            .get("config")
            .and_then(|c| c.str_at("digest"))
            .ok_or_else(|| OciError::Manifest("a manifest without a config".into()))?;
        let config = ImageConfig::parse(&blob(config_digest)?)?;
        check_platform(&config, platform)?;
        let layers = decompress_layers(
            doc.get("layers")
                .map(|l| l.as_array().to_vec())
                .unwrap_or_default()
                .iter()
                .map(|l| blob(l.str_at("digest").unwrap_or_default())),
        )?;
        return Ok(Image {
            config,
            layers,
            digest,
        });
    }
    Err(OciError::Manifest("index.json nests too deep".into()))
}

/// An image built for another architecture can't run as `platform`. (The
/// config names no variant worth checking: the index entry it was picked by
/// did.)
fn check_platform(config: &ImageConfig, platform: Platform) -> Result<(), OciError> {
    let arch = match config.architecture.as_str() {
        "x86_64" => "amd64",
        "aarch64" => "arm64",
        a => a,
    };
    if arch.is_empty() || arch == platform.architecture() {
        Ok(())
    } else if config.arch().is_some() {
        Err(OciError::Platform(format!(
            "the image is for {}, not {}",
            config.architecture,
            platform.architecture()
        )))
    } else {
        Err(OciError::Platform(format!(
            "the image is for {}, which nixvm doesn't run",
            config.architecture
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::flatten::tests::{entry, tar};
    use super::*;
    use crate::fs::TmpFs;

    fn config(entrypoint: &str, cmd: &str, user: &str) -> Vec<u8> {
        format!(
            r#"{{"architecture":"amd64","os":"linux","config":{{"Env":["PATH=/usr/bin:/bin","A=1"],
            "Entrypoint":{entrypoint},"Cmd":{cmd},"WorkingDir":"/srv","User":"{user}",
            "ExposedPorts":{{"80/tcp":{{}}}}}}}}"#
        )
        .into_bytes()
    }

    fn rootfs() -> Vec<u8> {
        tar(&[
            entry("etc/", b'5', "", b""),
            entry(
                "etc/passwd",
                b'0',
                "",
                b"root:x:0:0:root:/root:/bin/sh\napp:x:1000:1000::/home/app:/bin/sh\n",
            ),
            entry(
                "etc/group",
                b'0',
                "",
                b"root:x:0:\napp:x:1000:\nwheel:x:10:app\n",
            ),
            entry("bin/", b'5', "", b""),
            entry("bin/sh", b'0', "", b"\x7fELF"),
            entry("usr/", b'5', "", b""),
            entry("usr/bin/", b'5', "", b""),
            entry("usr/bin/env", b'2', "/bin/sh", b""),
        ])
    }

    fn root_of(img: &Image) -> MountTable {
        let mut t = MountTable::new();
        t.mount("/", Box::new(TmpFs::new()));
        crate::fs::tar::extract_into(&mut t, &img.rootfs_tar().unwrap());
        t
    }

    #[test]
    fn a_docker_save_archive_loads_and_launches_as_docker_would() {
        let cfg = config(r#"["env"]"#, r#"["sh","-c","x"]"#, "app");
        let layer = rootfs();
        let archive = tar(&[
            entry(
                "manifest.json",
                b'0',
                "",
                br#"[{"Config":"cfg.json","RepoTags":["t:1"],"Layers":["l1/layer.tar"]}]"#,
            ),
            entry("cfg.json", b'0', "", &cfg),
            entry("l1/layer.tar", b'0', "", &layer),
        ]);
        let img = Image::from_archive(&archive, Arch::X86_64).unwrap();
        assert_eq!(img.config.exposed_ports, vec!["80/tcp"]);
        assert!(Image::from_archive(&archive, Arch::Aarch64).is_err());
        let mut root = root_of(&img);
        let l = img.launch(&RunOptions::default(), &mut root).unwrap();
        assert_eq!(l.argv, vec!["/usr/bin/env", "sh", "-c", "x"]);
        assert_eq!((l.uid, l.gid, l.cwd.as_str()), (1000, 1000, "/srv"));
        assert_eq!(l.groups, vec![1000, 10]);
        assert!(l.env.contains(&"HOME=/home/app".to_string()));
        assert!(l.env.contains(&"A=1".to_string()));
        // docker run IMAGE args: Cmd replaced, Entrypoint kept.
        let o = RunOptions {
            cmd: vec!["ls".into()],
            env: vec!["A=2".into()],
            user: Some("0:wheel".into()),
            ..RunOptions::default()
        };
        let l = img.launch(&o, &mut root).unwrap();
        assert_eq!(l.argv, vec!["/usr/bin/env", "ls"]);
        assert_eq!((l.uid, l.gid), (0, 10));
        assert!(l.env.contains(&"A=2".to_string()) && !l.env.contains(&"A=1".to_string()));
        // --entrypoint drops the image's Cmd.
        let o = RunOptions {
            entrypoint: Some(vec!["sh".into()]),
            ..RunOptions::default()
        };
        assert_eq!(img.launch(&o, &mut root).unwrap().argv, vec!["/bin/sh"]);
        let o = RunOptions {
            entrypoint: Some(vec!["nope".into()]),
            ..RunOptions::default()
        };
        assert!(img.launch(&o, &mut root).is_err());
        let o = RunOptions {
            user: Some("nobody".into()),
            ..RunOptions::default()
        };
        assert!(img.launch(&o, &mut root).is_err());
    }

    #[test]
    fn an_oci_layout_picks_the_wanted_platform_and_checks_digests() {
        let layer = rootfs();
        let arm_cfg = String::from_utf8(config("null", r#"["sh"]"#, ""))
            .unwrap()
            .replace("amd64", "arm64")
            .into_bytes();
        let amd_cfg = config("null", r#"["sh"]"#, "");
        let manifest = |cfg: &[u8]| {
            format!(
                r#"{{"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json",
                "config":{{"digest":"{}"}},"layers":[{{"digest":"{}"}}]}}"#,
                digest_of(cfg),
                digest_of(&layer)
            )
            .into_bytes()
        };
        let (m_arm, m_amd) = (manifest(&arm_cfg), manifest(&amd_cfg));
        let index = format!(
            r#"{{"schemaVersion":2,"manifests":[
              {{"digest":"{}","platform":{{"architecture":"arm64","os":"linux"}}}},
              {{"digest":"{}","platform":{{"architecture":"amd64","os":"linux"}}}}]}}"#,
            digest_of(&m_arm),
            digest_of(&m_amd)
        );
        let b = |d: &[u8]| format!("blobs/sha256/{}", &digest_of(d)[7..]);
        let mut files = vec![
            entry("oci-layout", b'0', "", br#"{"imageLayoutVersion":"1.0.0"}"#),
            entry("index.json", b'0', "", index.as_bytes()),
        ];
        for blob in [&arm_cfg, &amd_cfg, &m_arm, &m_amd, &layer] {
            files.push(entry(&b(blob), b'0', "", blob));
        }
        let archive = tar(&files);
        let img = Image::from_archive(&archive, Arch::Aarch64).unwrap();
        assert_eq!(img.config.architecture, "arm64");
        assert_eq!(img.digest.as_deref(), Some(digest_of(&m_arm).as_str()));
        let img = Image::from_archive(&archive, Arch::X86_64).unwrap();
        assert_eq!(img.config.architecture, "amd64");
        let mut root = root_of(&img);
        assert_eq!(
            img.launch(&RunOptions::default(), &mut root).unwrap().argv,
            vec!["/bin/sh"]
        );
        // A blob that doesn't match its digest is refused.
        let mut bad = files.clone();
        bad.pop();
        bad.push(entry(&b(&layer), b'0', "", b"tampered"));
        assert!(matches!(
            Image::from_archive(&tar(&bad), Arch::X86_64),
            Err(OciError::Digest { .. })
        ));
    }

    /// A zstd frame of `blocks` runs of 128 KiB of zeros: four bytes a run.
    fn zstd_runs(blocks: usize) -> Vec<u8> {
        let mut z = vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x58];
        for i in 0..blocks {
            let last = u8::from(i + 1 == blocks);
            z.extend_from_slice(&[0x02 | last, 0x00, 0x10, 0x00]);
        }
        z
    }

    #[test]
    fn a_layer_that_unpacks_to_more_than_the_budget_is_refused() {
        // 38 bytes that are a megabyte.
        let z = zstd_runs(8);
        assert_eq!(decompress_within(&z, 1 << 20).unwrap(), vec![0u8; 1 << 20]);
        // And as it is.
        let plain = vec![b'x'; 1 << 20];
        for blob in [&z[..], &plain[..]] {
            let e = decompress_within(blob, (1 << 20) - 1).unwrap_err();
            assert!(e.to_string().contains("larger than this machine"), "{e}");
        }
    }

    #[test]
    fn a_directory_whose_manifest_names_files_outside_it_is_refused() {
        let outer = std::env::temp_dir().join(format!("nixvm-oci-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&outer);
        let dir = outer.join("img");
        std::fs::create_dir_all(&dir).unwrap();
        // A tar next to the image: not the image's to read.
        let secret = outer.join("secret.tar");
        std::fs::write(&secret, tar(&[entry("secret", b'0', "", b"s3cret")])).unwrap();
        std::fs::write(
            dir.join("config.json"),
            config("null", r#"["/bin/sh"]"#, ""),
        )
        .unwrap();
        std::fs::write(dir.join("layer.tar"), rootfs()).unwrap();
        let manifest = |layer: &str| {
            let m = format!(
                r#"[{{"Config":"config.json","Layers":[{}]}}]"#,
                json::quote(layer)
            );
            std::fs::write(dir.join("manifest.json"), m).unwrap();
            Image::from_dir(&dir, Arch::X86_64)
        };
        assert_eq!(manifest("layer.tar").unwrap().layers.len(), 1);
        for name in [
            "../secret.tar",
            "x/../../secret.tar",
            secret.to_str().unwrap(),
        ] {
            let Err(e) = manifest(name) else {
                panic!("{name} was read");
            };
            assert!(e.to_string().contains("has no"), "{name}: {e}");
        }
        let _ = std::fs::remove_dir_all(&outer);
    }

    #[test]
    fn a_digest_is_sha256_and_64_hex_digits() {
        assert!(is_digest(&digest_of(b"x")));
        for d in [
            "",
            "sha256:",
            "sha256:../../../../etc/passwd",
            "sha256:/etc/passwd",
            "md5:d41d8cd98f00b204e9800998ecf8427e",
            &format!("sha256:{}/", "a".repeat(63)),
            &format!("sha256:{}", "a".repeat(65)),
            &format!("sha512:{}", "a".repeat(64)),
        ] {
            assert!(!is_digest(d), "{d}");
        }
    }
}
