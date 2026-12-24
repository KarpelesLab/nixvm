//! A local image — `docker save` output or an OCI image layout, as a
//! directory or a tar file — read a file at a time, so that saying *which*
//! image it is takes its few small documents and none of its layers.
//!
//! [`describe`] reads the manifest and the config and says what the image
//! runs as, where its layers are, and what each must hash to;
//! [`Local::layers`] then reads, checks and uncompresses them.
//! [`Local::root_key`] names the root those layers flatten into by what pins
//! their content, so a cache may keep that root and a later start open it
//! without reading a layer:
//!
//! * an OCI layout names its image manifest by digest, the manifest is
//!   checked against it, and it names every layer by digest: the root is a
//!   function of the manifest's digest, the same one a registry's copy of
//!   the image has;
//! * `docker save`'s own `manifest.json` names files, not digests, but the
//!   image's config lists the digest of each layer's uncompressed tar
//!   (`rootfs.diff_ids`): the root is a function of that list, and the key
//!   is a hash of it. A config that doesn't list one for every layer gives
//!   no key.
//!
//! Neither takes the archive's size, times or inode into account, nor a
//! hash of its bytes: the first three say nothing about content (another
//! archive can be given the same ones), and the last costs a read of
//! gigabytes at every start. An archive can lie about what it holds only
//! by naming digests its layers don't have, and the layers are checked
//! against them before a root is made.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::flatten::{clean, cstr, octal, pax};
use super::{
    ImageConfig, OciError, Platform, check_platform, decompress_layers, is_digest, json, pull,
    verify,
};

/// What a local image's files are read through: a path in the archive (as
/// its manifest writes it) to that file's bytes, `None` when it has none.
pub(crate) type ReadFile<'a> = &'a dyn Fn(&str) -> Option<Vec<u8>>;

/// One layer of a local image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LocalLayer {
    /// The file it is in.
    pub path: String,
    /// What that file must hash to (an OCI layout names its blobs by
    /// digest).
    pub digest: Option<String>,
    /// What its tar, uncompressed, must hash to: the config's
    /// `rootfs.diff_ids` entry for it, when the config has one for every
    /// layer.
    pub diff_id: Option<String>,
}

/// A local image, described: everything but its layers' bytes.
#[derive(Debug, Clone)]
pub(crate) struct Local {
    pub config: ImageConfig,
    /// The digest of its image manifest, which an OCI layout names (and
    /// `docker save`'s `manifest.json` doesn't).
    pub digest: Option<String>,
    /// Its layers, bottom first.
    pub layers: Vec<LocalLayer>,
}

/// What the key of a `docker save` image's root is a hash of, ahead of its
/// layers' digests. No JSON document starts like this, so no such key is
/// the digest of a manifest (which names a root too) unless SHA-256 is
/// broken.
#[cfg(any(test, all(feature = "fetch", not(target_arch = "wasm32"))))]
const SAVED_ROOT: &[u8] = b"nixvm root of docker save layers, v1\n";

impl Local {
    /// A name for the root these layers flatten into, as a digest
    /// (`sha256:…`), that only an image of the same layers has: see the
    /// [module docs](self). `None` when nothing the image says pins its
    /// layers' content.
    #[cfg(any(test, all(feature = "fetch", not(target_arch = "wasm32"))))]
    pub(crate) fn root_key(&self) -> Option<String> {
        if let Some(d) = &self.digest {
            // (Its layers are named by digest too, or `describe` refused.)
            return is_digest(d).then(|| d.to_ascii_lowercase());
        }
        let mut h = crate::image::Sha256::new();
        h.update(SAVED_ROOT);
        for layer in &self.layers {
            let id = layer.diff_id.as_deref().filter(|d| is_digest(d))?;
            h.update(id.to_ascii_lowercase().as_bytes());
            h.update(b"\n");
        }
        Some(format!("sha256:{}", crate::image::hex(&h.finalize())))
    }

    /// What a root made of these layers is recorded as made from, bottom
    /// first: each layer's digest, or (for `docker save`) its `diff_id`.
    #[cfg(any(test, all(feature = "fetch", not(target_arch = "wasm32"))))]
    pub(crate) fn layer_ids(&self) -> Vec<String> {
        self.layers
            .iter()
            .filter_map(|l| l.digest.clone().or_else(|| l.diff_id.clone()))
            .collect()
    }

    /// The layers, uncompressed, bottom first: each read through `read` and
    /// checked against its digest where it has one — and, with `pinned`,
    /// against its `diff_id` once uncompressed, where it has one.
    ///
    /// # Errors
    /// A layer that isn't there, doesn't match, doesn't uncompress, or with
    /// the others comes to more than this machine may hold.
    pub(crate) fn layers(
        &self,
        read: ReadFile<'_>,
        pinned: bool,
    ) -> Result<Vec<Vec<u8>>, OciError> {
        let tars = decompress_layers(self.layers.iter().map(|l| {
            let data = need(read, &l.path)?;
            if let Some(d) = &l.digest {
                verify(d, &data)?;
            }
            Ok(data)
        }))?;
        if pinned {
            for (l, tar) in self.layers.iter().zip(&tars) {
                if let Some(d) = &l.diff_id {
                    verify(d, tar)?;
                }
            }
        }
        Ok(tars)
    }
}

fn need(read: ReadFile<'_>, path: &str) -> Result<Vec<u8>, OciError> {
    read(path).ok_or_else(|| OciError::Manifest(format!("the archive has no {path}")))
}

/// The digests `rootfs.diff_ids` of the image config `config` lists, if it
/// lists exactly `layers` of them, each one a digest.
fn diff_ids(config: &[u8], layers: usize) -> Option<Vec<String>> {
    let v = json::parse(config).ok()?;
    let ids = v.get("rootfs")?.strings_at("diff_ids");
    (ids.len() == layers && ids.iter().all(|d| is_digest(d))).then_some(ids)
}

/// Describe the image `read` gives the files of, for `platform`: `docker
/// save`'s own `manifest.json` if it has one, else an OCI image layout's
/// `index.json`.
///
/// # Errors
/// What's missing or malformed, a manifest or config that doesn't match its
/// digest, or an image that isn't one for `platform`.
pub(crate) fn describe(read: ReadFile<'_>, platform: Platform) -> Result<Local, OciError> {
    let blob_path = |digest: &str| -> Result<String, OciError> {
        let (algo, hex) = digest
            .split_once(':')
            .ok_or_else(|| OciError::Manifest(format!("bad digest {digest:?}")))?;
        Ok(format!("blobs/{algo}/{hex}"))
    };
    let blob = |digest: &str| -> Result<Vec<u8>, OciError> {
        let data = need(read, &blob_path(digest)?)?;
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
        let raw = need(read, first.str_at("Config").unwrap_or_default())?;
        let config = ImageConfig::parse(&raw)?;
        check_platform(&config, platform)?;
        let paths = first.strings_at("Layers");
        let ids = diff_ids(&raw, paths.len());
        let layers = paths
            .into_iter()
            .enumerate()
            .map(|(i, path)| LocalLayer {
                path,
                digest: None,
                diff_id: ids.as_ref().map(|ids| ids[i].clone()),
            })
            .collect();
        return Ok(Local {
            config,
            digest: None,
            layers,
        });
    }
    // An OCI image layout: index.json → (index →)* manifest → blobs.
    let index = need(read, "index.json")?;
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
        let layers = doc
            .get("layers")
            .map(|l| l.as_array().to_vec())
            .unwrap_or_default()
            .iter()
            .map(|l| {
                let d = l.str_at("digest").unwrap_or_default();
                Ok(LocalLayer {
                    path: blob_path(d)?,
                    digest: Some(d.to_string()),
                    diff_id: None,
                })
            })
            .collect::<Result<Vec<_>, OciError>>()?;
        return Ok(Local {
            config,
            digest,
            layers,
        });
    }
    Err(OciError::Manifest("index.json nests too deep".into()))
}

/// The file `path` (as an image names it) of the image directory `dir`.
/// The name is the image's own word (its manifest's `Layers`, a digest):
/// one that leaves `dir` is no file of the image. Nor is one that a link in
/// `dir` leads out of it to (a layer that is a symlink to a file of the
/// host's): what a name comes to, links followed, must be under what `dir`
/// comes to. (This is about a directory as it was given, not one that
/// someone changes while it is read.)
pub(crate) fn dir_file(dir: &Path, path: &str) -> Option<Vec<u8>> {
    if path.starts_with('/') || path.split('/').any(|c| c == "..") {
        return None;
    }
    let root = dir.canonicalize().ok()?;
    let real = root.join(path).canonicalize().ok()?;
    real.starts_with(&root)
        .then(|| std::fs::read(real).ok())
        .flatten()
}

trait Source: Read + Seek + Send {}
impl<T: Read + Seek + Send> Source for T {}

/// The regular files of a tar, by path, read from where they are: found
/// from the headers alone, so that opening one costs a seek per entry and
/// nothing per byte. What [`flatten::files`](super::flatten::files) gives
/// for the same tar held in memory (a later entry for a path wins).
pub(crate) struct TarFiles {
    src: Mutex<Box<dyn Source>>,
    /// Path → where its bytes start, and how many.
    at: BTreeMap<String, (u64, u64)>,
}

impl core::fmt::Debug for TarFiles {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TarFiles")
            .field("files", &self.at.len())
            .finish_non_exhaustive()
    }
}

impl TarFiles {
    /// The tar in `src`.
    ///
    /// # Errors
    /// Reading it, or [`OciError::Layer`] if it isn't a readable tar.
    pub(crate) fn new(mut src: impl Read + Seek + Send + 'static) -> Result<Self, OciError> {
        let len = src.seek(SeekFrom::End(0))?;
        let bad = |why: &str, at: u64| OciError::Layer(format!("{why} at byte {at}"));
        let mut at = BTreeMap::new();
        let mut off = 0u64;
        let (mut long_name, mut pax_path, mut pax_size) = (None, None, None);
        let mut h = [0u8; BLOCK as usize];
        while off + BLOCK <= len {
            src.seek(SeekFrom::Start(off))?;
            src.read_exact(&mut h)?;
            if h.iter().all(|&b| b == 0) {
                break;
            }
            let size = match pax_size.take() {
                Some(s) => s,
                None => octal(&h[124..136]).ok_or_else(|| bad("bad size", off))?,
            };
            let start = off + BLOCK;
            start
                .checked_add(size)
                .filter(|&e| e <= len)
                .ok_or_else(|| bad("entry runs past the end", off))?;
            let next = start + size.div_ceil(BLOCK) * BLOCK;
            // An extended header's own bytes (they follow it): as much
            // as the archive held in memory would be, at most.
            let extended = |src: &mut dyn Source| -> Result<Vec<u8>, OciError> {
                bytes_at(src, start, size).ok_or_else(super::too_large)
            };
            match h[156] {
                b'L' => long_name = Some(cstr(&extended(&mut src)?)),
                b'x' => {
                    let (p, _, s) = pax(&extended(&mut src)?);
                    pax_path = p.or(pax_path);
                    pax_size = s;
                }
                // A long link name, or a header for the whole archive:
                // nothing here uses either.
                b'K' | b'g' => {}
                typeflag => {
                    let name = {
                        let prefix = if &h[257..262] == b"ustar" {
                            cstr(&h[345..500])
                        } else {
                            String::new()
                        };
                        let n = cstr(&h[0..100]);
                        if prefix.is_empty() {
                            n
                        } else {
                            format!("{prefix}/{n}")
                        }
                    };
                    let path = pax_path.take().or(long_name.take()).unwrap_or(name);
                    if matches!(typeflag, b'0' | 0 | b'7') {
                        at.insert(clean(&path), (start, size));
                    }
                }
            }
            off = next;
        }
        Ok(Self {
            src: Mutex::new(Box::new(src)),
            at,
        })
    }

    /// The archive in `src`: a tar read from where it is, a piece at a
    /// time, or a gzip or zstd stream of one, uncompressed whole, in memory,
    /// first.
    ///
    /// # Errors
    /// Reading it, or [`OciError::Layer`] if it isn't a readable
    /// (compressed) tar.
    pub(crate) fn open(mut src: impl Read + Seek + Send + 'static) -> Result<Self, OciError> {
        let mut magic = [0u8; 4];
        let mut n = 0;
        while n < magic.len() {
            match src.read(&mut magic[n..])? {
                0 => break,
                k => n += k,
            }
        }
        let compressed =
            magic[..n].starts_with(&[0x1f, 0x8b]) || magic[..n] == [0x28, 0xb5, 0x2f, 0xfd];
        if !compressed {
            return Self::new(src);
        }
        let len = src.seek(SeekFrom::End(0))?;
        if len > super::image_budget() {
            return Err(super::too_large());
        }
        src.seek(SeekFrom::Start(0))?;
        let mut all = Vec::new();
        src.read_to_end(&mut all)?;
        let tar = super::decompress(&all)?;
        drop(all);
        Self::new(std::io::Cursor::new(tar))
    }

    /// The file at `path`, whole; `None` if the tar has none, it can't be
    /// read, or it is larger than an image may be.
    pub(crate) fn read(&self, path: &str) -> Option<Vec<u8>> {
        let &(start, size) = self.at.get(path.trim_start_matches("./"))?;
        bytes_at(&mut **self.src.lock().ok()?, start, size)
    }
}

/// The `size` bytes of `src` from `start`; `None` if they can't be read, or
/// are more than an image may come to.
fn bytes_at(src: &mut dyn Source, start: u64, size: u64) -> Option<Vec<u8>> {
    if size > super::image_budget() {
        return None;
    }
    let mut data = Vec::new();
    data.try_reserve_exact(usize::try_from(size).ok()?).ok()?;
    src.seek(SeekFrom::Start(start)).ok()?;
    src.take(size).read_to_end(&mut data).ok()?;
    (data.len() as u64 == size).then_some(data)
}

const BLOCK: u64 = 512;

/// A local image's files: an image directory, or a tar.
#[derive(Debug)]
pub(crate) enum Files {
    Dir(PathBuf),
    Tar(TarFiles),
}

impl Files {
    /// The image at `path`: a directory, or an archive. A plain tar is
    /// read from its file, a piece at a time; a compressed one is
    /// uncompressed whole, in memory, first.
    ///
    /// # Errors
    /// Reading it, or [`OciError::Layer`] for an archive that isn't a
    /// readable (compressed) tar.
    pub(crate) fn open(path: &Path) -> Result<Self, OciError> {
        if path.is_dir() {
            return Ok(Self::Dir(path.to_path_buf()));
        }
        Ok(Self::Tar(TarFiles::open(std::fs::File::open(path)?)?))
    }

    /// The file at `path` (as the image names it).
    pub(crate) fn read(&self, path: &str) -> Option<Vec<u8>> {
        match self {
            Self::Dir(dir) => dir_file(dir, path),
            Self::Tar(tar) => tar.read(path),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::flatten::tests::{entry, tar};
    use super::super::{Image, digest_of};
    use super::*;

    /// A layer holding `/etc/release` saying `says`.
    fn layer(says: &str) -> Vec<u8> {
        tar(&[
            entry("etc/", b'5', "", b""),
            entry("etc/release", b'0', "", says.as_bytes()),
        ])
    }

    fn gzip(data: &[u8]) -> Vec<u8> {
        compcol::vec::compress_to_vec::<compcol::gzip::Gzip>(data).expect("gzip")
    }

    /// A `docker save` archive of two layers, the second gzipped; its
    /// config lists their `diff_ids` when `ids` (the second one wrong when
    /// `lie`).
    fn saved(ids: bool, lie: bool) -> Vec<u8> {
        let (a, b) = (layer("a\n"), layer("b\n"));
        let second = if lie {
            digest_of(b"else")
        } else {
            digest_of(&b)
        };
        let rootfs = if ids {
            format!(
                r#","rootfs":{{"type":"layers","diff_ids":["{}","{second}"]}}"#,
                digest_of(&a)
            )
        } else {
            String::new()
        };
        let config = format!(r#"{{"architecture":"amd64","os":"linux"{rootfs}}}"#);
        tar(&[
            entry(
                "manifest.json",
                b'0',
                "",
                br#"[{"Config":"c.json","Layers":["a/layer.tar","b/layer.tar"]}]"#,
            ),
            entry("c.json", b'0', "", config.as_bytes()),
            entry("a/layer.tar", b'0', "", &a),
            entry("b/layer.tar", b'0', "", &gzip(&b)),
        ])
    }

    /// An OCI layout of one gzipped layer, and its manifest's digest.
    fn layout(says: &str) -> (Vec<u8>, String) {
        let l = gzip(&layer(says));
        let config = br#"{"architecture":"amd64","os":"linux"}"#.to_vec();
        let manifest = format!(
            r#"{{"schemaVersion":2,"config":{{"digest":"{}"}},"layers":[{{"digest":"{}"}}]}}"#,
            digest_of(&config),
            digest_of(&l)
        )
        .into_bytes();
        let index = format!(
            r#"{{"schemaVersion":2,"manifests":[{{"digest":"{}","platform":{{"architecture":"amd64","os":"linux"}}}}]}}"#,
            digest_of(&manifest)
        );
        let name = |d: &[u8]| format!("blobs/sha256/{}", &digest_of(d)[7..]);
        let archive = tar(&[
            entry("index.json", b'0', "", index.as_bytes()),
            entry(&name(&manifest), b'0', "", &manifest),
            entry(&name(&config), b'0', "", &config),
            entry(&name(&l), b'0', "", &l),
        ]);
        (archive, digest_of(&manifest))
    }

    fn files(archive: &[u8]) -> TarFiles {
        TarFiles::new(std::io::Cursor::new(archive.to_vec())).unwrap()
    }

    #[test]
    fn a_tar_read_from_its_file_holds_what_it_holds_in_memory() {
        // Long names both ways, a file given twice, and what isn't a file.
        let long = format!("blobs/sha256/{}", "a".repeat(200));
        // (A record's length counts its own digits.)
        let pax = format!("{} path={long}\n", long.len() + 7 + 3);
        let mut archive = tar(&[
            entry("./index.json", b'0', "", b"first"),
            entry("dir/", b'5', "", b""),
            entry("link", b'2', "index.json", b""),
            entry("PaxHeader", b'x', "", pax.as_bytes()),
            entry("short", b'0', "", b"by a PAX path"),
            entry("././@LongLink", b'L', "", format!("{long}2\0").as_bytes()),
            entry("short", b'0', "", b"by a GNU long name"),
            entry("/index.json", b'0', "", b"second"),
            entry("old", 0, "", &[7u8; 1300]),
        ]);
        archive.extend_from_slice(&[0u8; 1024]);
        archive.extend_from_slice(b"what follows the end is not read");
        let want = super::super::flatten::files(&archive).unwrap();
        let got = files(&archive);
        assert_eq!(
            got.at.keys().collect::<Vec<_>>(),
            want.keys().collect::<Vec<_>>()
        );
        for (path, data) in &want {
            assert_eq!(got.read(path).as_deref(), Some(*data), "{path}");
        }
        assert_eq!(got.read("index.json").as_deref(), Some(&b"second"[..]));
        assert_eq!(got.read("./index.json").as_deref(), Some(&b"second"[..]));
        assert_eq!(got.read(&long).as_deref(), Some(&b"by a PAX path"[..]));
        assert_eq!(got.read("dir"), None);
        assert_eq!(got.read("link"), None);
        assert_eq!(got.read("nothing"), None);
        // One that says it is longer than it is, is no tar either way.
        let cut = &archive[..archive.len() - 1024 - 32 - 1536];
        assert!(super::super::flatten::files(cut).is_err());
        assert!(TarFiles::new(std::io::Cursor::new(cut.to_vec())).is_err());
    }

    #[test]
    fn a_saved_image_is_keyed_by_the_layers_its_config_pins() {
        let archive = saved(true, false);
        let t = files(&archive);
        let read = |p: &str| t.read(p);
        let local = describe(&read, Platform::Amd64).unwrap();
        assert_eq!(local.digest, None);
        assert_eq!(
            local
                .layers
                .iter()
                .map(|l| l.path.as_str())
                .collect::<Vec<_>>(),
            ["a/layer.tar", "b/layer.tar"]
        );
        let key = local.root_key().expect("pinned by its diff_ids");
        assert!(is_digest(&key), "{key}");
        assert_eq!(
            local.layer_ids(),
            [digest_of(&layer("a\n")), digest_of(&layer("b\n"))]
        );
        // The layers are what the config says, checked uncompressed.
        let layers = local.layers(&read, true).unwrap();
        assert_eq!(layers, [layer("a\n"), layer("b\n")]);
        // As the archive in memory reads.
        let image = Image::from_archive_for(&archive, Platform::Amd64).unwrap();
        assert_eq!(image.layers, layers);
        assert_eq!(image.digest, None);

        // Another order of the same layers is another root.
        let mut other = local.clone();
        other.layers.reverse();
        assert_ne!(other.root_key(), Some(key.clone()));
        // No key without a digest for every layer…
        let unpinned = saved(false, false);
        let t = files(&unpinned);
        let read = |p: &str| t.read(p);
        let local = describe(&read, Platform::Amd64).unwrap();
        assert_eq!(local.root_key(), None);
        assert_eq!(
            local.layers(&read, true).unwrap().len(),
            2,
            "nothing to check"
        );
        // … and no layers for a key they don't have.
        let lying = saved(true, true);
        let t = files(&lying);
        let read = |p: &str| t.read(p);
        let local = describe(&read, Platform::Amd64).unwrap();
        assert!(local.root_key().is_some_and(|k| k != key));
        assert!(matches!(
            local.layers(&read, true),
            Err(OciError::Digest { .. })
        ));
        // (Unchecked, it loads as it always did.)
        assert_eq!(local.layers(&read, false).unwrap().len(), 2);
        assert!(Image::from_archive_for(&lying, Platform::Amd64).is_ok());
    }

    #[test]
    fn a_layout_is_keyed_by_its_manifest_digest() {
        let (archive, manifest) = layout("one\n");
        let t = files(&archive);
        let read = |p: &str| t.read(p);
        let local = describe(&read, Platform::Amd64).unwrap();
        assert_eq!(local.digest.as_deref(), Some(manifest.as_str()));
        assert_eq!(local.root_key(), Some(manifest.clone()));
        assert_eq!(local.layers(&read, true).unwrap(), [layer("one\n")]);
        let image = Image::from_archive_for(&archive, Platform::Amd64).unwrap();
        assert_eq!(image.digest, Some(manifest.clone()));
        // Another image is another key; the key of a saved image is never
        // a manifest's.
        let (_, other) = layout("two\n");
        assert_ne!(other, manifest);
        // A manifest that isn't what the index names is refused before
        // anything is keyed by it.
        let (mut forged, _) = layout("one\n");
        let at = forged
            .windows(15)
            .position(|w| w == b"\"schemaVersion\"")
            .unwrap();
        let at = at
            + forged[at + 1..]
                .windows(15)
                .position(|w| w == b"\"schemaVersion\"")
                .unwrap()
            + 1;
        forged[at + 1] = b'S';
        let t = files(&forged);
        assert!(matches!(
            describe(&|p: &str| t.read(p), Platform::Amd64),
            Err(OciError::Digest { .. })
        ));
        // For another platform it is no image.
        let t = files(&archive);
        assert!(matches!(
            describe(&|p: &str| t.read(p), Platform::Arm64),
            Err(OciError::Platform(_))
        ));
    }

    #[test]
    fn a_directory_gives_only_the_files_in_it() {
        let dir = std::env::temp_dir().join(format!("nixvm-archive-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("image/blobs")).unwrap();
        std::fs::write(dir.join("outside"), b"not the image's").unwrap();
        std::fs::write(dir.join("image/blobs/x"), b"the image's").unwrap();
        let files = Files::open(&dir.join("image")).unwrap();
        assert_eq!(files.read("blobs/x").as_deref(), Some(&b"the image's"[..]));
        assert_eq!(files.read("../outside"), None);
        assert_eq!(files.read("blobs/../../outside"), None);
        assert_eq!(files.read(dir.join("outside").to_str().unwrap()), None);
        assert_eq!(files.read("blobs/none"), None);
        // Nor through a link in it that leads out: to the file, or to where
        // it is. One that stays inside is the image's own business.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(dir.join("outside"), dir.join("image/blobs/link")).unwrap();
            symlink("..", dir.join("image/up")).unwrap();
            symlink("x", dir.join("image/blobs/same")).unwrap();
            assert_eq!(files.read("blobs/link"), None);
            assert_eq!(files.read("up/outside"), None);
            assert_eq!(
                files.read("blobs/same").as_deref(),
                Some(&b"the image's"[..])
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
