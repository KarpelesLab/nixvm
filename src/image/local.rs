//! A local image — `docker save` output or an OCI image layout, as a tar
//! file or a directory — started from the image cache: [`local_image`].

use std::path::{Path, PathBuf};

use super::pull::{note_use, open_root, root_ids, root_is_whole, root_path, write_root};
use crate::fs::FsToolMount;
use crate::oci::archive::{self, Files, Local, ReadFile};
use crate::oci::{ImageConfig, OciError, Platform};

/// A local image whose root is in the image cache ([`local_image`]).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LocalImage {
    /// The image's config: its environment, entrypoint, user….
    pub config: ImageConfig,
    /// The digest of its image manifest, which an OCI layout names (and
    /// `docker save`'s own `manifest.json` doesn't).
    pub manifest_digest: Option<String>,
    /// What its root is kept under in the cache: the manifest's digest, or
    /// for `docker save` output a hash of the digests its config pins its
    /// layers by (see [`local_image`]).
    pub root_key: String,
    /// The root filesystem: a squashfs file in the cache, followed by the
    /// table it is checked against.
    pub path: PathBuf,
    /// The archive or directory, by its full path.
    pub source: PathBuf,
    platform: Platform,
}

/// The image at `path` — `docker save` output or an OCI image layout, as a
/// tar file or a directory — for `platform`, with its root in `cache_dir`:
/// flattened into `roots/<key>.sqfs` the first time, as a pulled image's is
/// ([`pull`](super::pull())), and found there after that, so that a later
/// start reads the image's manifest and config and none of its layers.
///
/// What a root is kept under has to say what is in it, whoever made the
/// archive, and has to be cheap to work out at every start:
///
/// * An **OCI layout** names its image manifest by digest. The manifest is
///   read and checked against it, and names every layer by digest: the key
///   is the manifest's digest. It is the one a registry's copy of the image
///   has, so the two share a root.
/// * **`docker save` output** has a `manifest.json` that names files, not
///   digests; but the image's config lists the digest of each layer's
///   uncompressed tar (`rootfs.diff_ids`). The key is a hash of that list
///   (under a prefix no manifest starts with). An archive whose config
///   doesn't list one for every layer has no key: `None`, and the caller
///   loads it in memory ([`Image::from_path_for`](crate::oci::Image::from_path_for)).
///
/// In both, every layer is checked against the digest that went into the
/// key before the root is made of it, so an archive can only be given the
/// root of the layers it really names: one that lies about them gets an
/// error, and nothing of it is kept. The archive's size, times and inode
/// are no part of the key (they say nothing of its content, and another
/// file can be given the same ones), and neither is a hash of the whole
/// file, which would cost a read of all of it at every start.
///
/// A plain tar is read from its file, a piece at a time; a gzipped or
/// zstd-compressed one has to be uncompressed whole, in memory, at every
/// start to find its manifest.
///
/// # Errors
/// What's missing or malformed in the image, a manifest, config or layer
/// that doesn't match its digest, an image that isn't one for `platform`,
/// or a cache that can't be written ([`OciError::Io`]).
pub fn local_image(
    path: &Path,
    platform: Platform,
    cache_dir: &Path,
) -> Result<Option<LocalImage>, OciError> {
    local_image_if(path, platform, cache_dir, None)
}

/// [`local_image`]; with `want`, only if that is what its root is kept
/// under (`None`, and nothing made, when it is another image's).
fn local_image_if(
    path: &Path,
    platform: Platform,
    cache_dir: &Path,
    want: Option<&str>,
) -> Result<Option<LocalImage>, OciError> {
    let files = Files::open(path)?;
    let read = |p: &str| files.read(p);
    let local = archive::describe(&read, platform)?;
    let Some(key) = local.root_key() else {
        return Ok(None);
    };
    if want.is_some_and(|w| w != key) {
        return Ok(None);
    }
    let root = root_path(cache_dir, &key);
    if !root_is_whole(&root, &key) {
        build(&local, &read, &key, &root)?;
    }
    let source = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    note_use(&root, &source.to_string_lossy(), platform);
    Ok(Some(LocalImage {
        config: local.config,
        manifest_digest: local.digest,
        root_key: key,
        path: root,
        source,
        platform,
    }))
}

/// Make the root of `local` (kept under `key`) at `root` from its layers,
/// each checked against what the key was made of.
fn build(local: &Local, read: ReadFile<'_>, key: &str, root: &Path) -> Result<(), OciError> {
    let ids = root_ids(&local.layer_ids(), key)?;
    let tars = local.layers(read, true)?;
    write_root(tars, &ids, root)
}

impl LocalImage {
    /// Open the root to mount, as [`Pulled::open`](super::Pulled::open)
    /// does: read-only, from its file, each part checked against the
    /// file's table as it is first read. A part that no longer matches is
    /// made again from the archive, if that is still the same image. An
    /// image with a manifest digest is recorded in a snapshot by it and by
    /// the archive's path, like any image loaded from a layout.
    ///
    /// # Errors
    /// The file can't be opened, isn't this image's root whole, or isn't a
    /// squashfs.
    pub fn open(&self) -> std::io::Result<FsToolMount> {
        let (source, platform) = (self.source.clone(), self.platform);
        let (key, path) = (self.root_key.clone(), self.path.clone());
        let again = move || -> std::io::Result<()> {
            let other = |e: OciError| std::io::Error::other(e.to_string());
            let files = Files::open(&source).map_err(other)?;
            let read = |p: &str| files.read(p);
            let local = archive::describe(&read, platform).map_err(other)?;
            if local.root_key().as_deref() != Some(key.as_str()) {
                return Err(std::io::Error::other("the archive is another image now"));
            }
            build(&local, &read, &key, &path).map_err(other)
        };
        let root = open_root(&self.path, &self.root_key, Some(Box::new(again)))?;
        Ok(match &self.manifest_digest {
            Some(d) => root.with_origin(crate::fs::FsSource::Oci {
                reference: self.source.to_string_lossy().into_owned(),
                digest: d.clone(),
                platform: self.config.architecture.clone(),
            }),
            None => root,
        })
    }
}

/// The root of the image a snapshot recorded — `reference` as it was named
/// (a registry's, or the full path of a local archive or layout), its
/// manifest's `digest`, for `platform` — from the default image cache: the
/// root kept there under that digest, whichever way it got there; else made
/// there from the local image, or from the registry's by that digest
/// (under the pull policy of `NIXVM_PULL`). `None` when it can't come by way
/// of the cache (the local image is another one now, the cache can't be
/// written): the caller loads the image in memory, or says why not.
///
/// # Errors
/// The image can't be had: the registry or the network fails, content
/// doesn't match its digest, or the policy keeps from asking.
pub(crate) fn restored_root(
    reference: &str,
    digest: &str,
    platform: Platform,
) -> Result<Option<FsToolMount>, OciError> {
    use crate::oci::{PullPolicy, Reference};
    // A snapshot's word, and a file name here.
    if !crate::oci::is_digest(digest) {
        return Ok(None);
    }
    let digest = digest.to_ascii_lowercase();
    let store = super::ImageStore::default_location();
    let cache = store.root();
    let path = root_path(cache, &digest);
    if root_is_whole(&path, &digest)
        && let Ok(root) = open_root(&path, &digest, None)
    {
        note_use(&path, reference, platform);
        return Ok(Some(root));
    }
    let local = Path::new(reference);
    if reference.starts_with('/') && local.exists() {
        return match local_image_if(local, platform, cache, Some(&digest)) {
            Ok(Some(image)) => Ok(image.open().ok()),
            Ok(None) | Err(OciError::Io(_)) => Ok(None),
            Err(e) => Err(e),
        };
    }
    let Ok(r) = Reference::parse(reference) else {
        return Ok(None);
    };
    let by_digest = format!("{}/{}@{digest}", r.registry, r.repository);
    let opts = super::PullOptions {
        credentials: crate::env::var("NIXVM_REGISTRY_USER")
            .zip(crate::env::var("NIXVM_REGISTRY_PASSWORD")),
        policy: PullPolicy::from_env()
            .map_err(OciError::Fetch)?
            .unwrap_or_default(),
        ..super::PullOptions::default()
    };
    match super::pull_image_platform(&by_digest, platform, cache, opts) {
        Ok(pulled) if pulled.manifest_digest.eq_ignore_ascii_case(&digest) => {
            Ok(pulled.open().ok())
        }
        Ok(_) | Err(OciError::Io(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::MountFs;
    use crate::oci::digest_of;
    use crate::oci::flatten::tests::{entry, tar};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static N: AtomicUsize = AtomicUsize::new(0);
            let p = std::env::temp_dir().join(format!(
                "nixvm-local-{tag}-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A layer holding `/etc/release` saying `says`, and enough else that
    /// its root is more than one part of its table.
    fn layer(says: &str) -> Vec<u8> {
        let filler: Vec<u8> = (0..200_000u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        tar(&[
            entry("etc/", b'5', "", b""),
            entry("etc/release", b'0', "", says.as_bytes()),
            entry(&format!("etc/filler-{says}"), b'0', "", &filler),
        ])
    }

    fn gzip(data: &[u8]) -> Vec<u8> {
        compcol::vec::compress_to_vec::<compcol::gzip::Gzip>(data).expect("gzip")
    }

    /// `docker save` output: two layers, the upper one gzipped and saying
    /// `says`, with a config that pins them (`lie`: the upper one wrongly;
    /// `ids` false: not at all).
    fn saved(says: &str, ids: bool, lie: bool) -> Vec<u8> {
        let (a, b) = (layer("base"), layer(says));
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

    /// An OCI layout of one gzipped layer saying `says`, as the files of
    /// its directory, and its manifest's digest.
    fn layout(says: &str) -> (Vec<(String, Vec<u8>)>, String) {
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
        let digest = digest_of(&manifest);
        (
            vec![
                ("index.json".to_string(), index.into_bytes()),
                (name(&manifest), manifest),
                (name(&config), config),
                (name(&l), l),
            ],
            digest,
        )
    }

    fn write_dir(dir: &Path, files: &[(String, Vec<u8>)]) {
        for (name, data) in files {
            let path = dir.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, data).unwrap();
        }
    }

    fn release(root: &mut FsToolMount) -> String {
        let mut buf = [0u8; 64];
        let n = root.read_at("etc/release", 0, &mut buf).unwrap();
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }

    fn roots(cache: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(cache.join("roots"))
            .map(|d| {
                d.filter_map(|e| e.ok()?.file_name().into_string().ok())
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names
    }

    #[test]
    fn a_saved_archive_starts_from_its_root_in_the_cache() {
        let dir = TempDir::new("saved");
        let (archive, cache) = (dir.0.join("image.tar"), dir.0.join("cache"));
        let bytes = saved("one", true, false);
        std::fs::write(&archive, &bytes).unwrap();
        let image = local_image(&archive, Platform::Amd64, &cache)
            .unwrap()
            .expect("its config pins its layers");
        assert_eq!(image.manifest_digest, None);
        assert_eq!(image.config.architecture, "amd64");
        assert_eq!(image.path, root_path(&cache, &image.root_key));
        assert_eq!(release(&mut image.open().unwrap()), "one");
        assert_eq!(roots(&cache), [format!("{}.sqfs", &image.root_key[7..])]);
        let made = std::fs::read(&image.path).unwrap();

        // Again: the root that is there, and none of the layers — which
        // may be anything by now, the config says what they were.
        let at = (0..bytes.len())
            .step_by(512)
            .find(|&at| bytes[at..].starts_with(b"a/layer.tar\0"))
            .expect("the first layer's header");
        let mut gone = bytes.clone();
        for b in &mut gone[at + 512..at + 512 + 4096] {
            *b = 0xff;
        }
        std::fs::write(&archive, &gone).unwrap();
        let again = local_image(&archive, Platform::Amd64, &cache)
            .unwrap()
            .unwrap();
        assert_eq!(again.root_key, image.root_key);
        assert_eq!(release(&mut again.open().unwrap()), "one");
        assert_eq!(std::fs::read(&image.path).unwrap(), made, "not made again");
        // (Without the root they are read, and are not what is pinned.)
        std::fs::remove_file(&image.path).unwrap();
        assert!(matches!(
            local_image(&archive, Platform::Amd64, &cache),
            Err(OciError::Digest { .. })
        ));
        assert_eq!(roots(&cache), Vec::<String>::new(), "and nothing is kept");

        // Other layers are another root; the listing names both archives.
        std::fs::write(&archive, &bytes).unwrap();
        let other = dir.0.join("other.tar");
        std::fs::write(&other, saved("two", true, false)).unwrap();
        let two = local_image(&other, Platform::Amd64, &cache)
            .unwrap()
            .unwrap();
        assert_ne!(two.root_key, image.root_key);
        assert_eq!(release(&mut two.open().unwrap()), "two");
        local_image(&archive, Platform::Amd64, &cache).unwrap();
        let listed = super::super::cached_roots(&cache).unwrap();
        assert_eq!(listed.len(), 2);
        for root in &listed {
            assert!(root.whole);
            assert_eq!(root.names.len(), 1, "{:?}", root.names);
            assert!(
                root.names[0].ends_with(".tar linux/amd64"),
                "{:?}",
                root.names
            );
            assert_eq!(root.layers.len(), 2);
        }
        // For another platform it is no image, cached or not.
        assert!(matches!(
            local_image(&archive, Platform::Arm64, &cache),
            Err(OciError::Platform(_))
        ));
    }

    #[test]
    fn an_archive_that_lies_about_its_layers_gets_no_root() {
        let dir = TempDir::new("lying");
        let (archive, cache) = (dir.0.join("image.tar"), dir.0.join("cache"));
        // The honest one's root is there, under the honest key.
        std::fs::write(&archive, saved("one", true, false)).unwrap();
        let honest = local_image(&archive, Platform::Amd64, &cache)
            .unwrap()
            .unwrap();
        // One whose config names other layers than it holds: its key is
        // not the honest one's, and its layers don't match it.
        std::fs::write(&archive, saved("one", true, true)).unwrap();
        assert!(matches!(
            local_image(&archive, Platform::Amd64, &cache),
            Err(OciError::Digest { .. })
        ));
        assert_eq!(roots(&cache), [format!("{}.sqfs", &honest.root_key[7..])]);
        // One whose config pins nothing has no key: not cached, for the
        // caller to load in memory.
        std::fs::write(&archive, saved("one", false, false)).unwrap();
        assert!(
            local_image(&archive, Platform::Amd64, &cache)
                .unwrap()
                .is_none()
        );
        let image = crate::oci::Image::from_path_for(&archive, Platform::Amd64).unwrap();
        assert_eq!(image.layers.len(), 2);
        assert_eq!(roots(&cache).len(), 1);
        // What isn't an image at all.
        std::fs::write(&archive, b"not a tar").unwrap();
        assert!(local_image(&archive, Platform::Amd64, &cache).is_err());
        assert!(local_image(&dir.0.join("none"), Platform::Amd64, &cache).is_err());
    }

    #[test]
    fn a_layout_is_kept_under_its_manifest_digest_as_a_directory_or_a_tar() {
        let dir = TempDir::new("layout");
        let cache = dir.0.join("cache");
        let (files, manifest) = layout("laid out");
        let as_dir = dir.0.join("layout");
        write_dir(&as_dir, &files);
        let image = local_image(&as_dir, Platform::Amd64, &cache)
            .unwrap()
            .unwrap();
        assert_eq!(image.manifest_digest.as_deref(), Some(manifest.as_str()));
        assert_eq!(image.root_key, manifest);
        assert_eq!(image.path, root_path(&cache, &manifest));
        let mut root = image.open().unwrap();
        assert_eq!(release(&mut root), "laid out");
        // A snapshot records it by the manifest and where it was.
        match root.snapshot_ref() {
            Some(crate::fs::SnapRef::Source(crate::fs::FsSource::Oci {
                reference,
                digest,
                platform,
            })) => {
                assert_eq!(
                    Path::new(&reference),
                    std::fs::canonicalize(&as_dir).unwrap()
                );
                assert_eq!(digest, manifest);
                assert_eq!(platform, "amd64");
            }
            _ => panic!("no origin"),
        }
        let made = std::fs::read(&image.path).unwrap();

        // The same image as a tar (gzipped too) is the same root: found,
        // with its layer gone from the tar.
        let entries: Vec<Vec<u8>> = files[..3]
            .iter()
            .map(|(name, data)| entry(name, b'0', "", data))
            .collect();
        let as_tar = dir.0.join("layout.tar");
        std::fs::write(&as_tar, tar(&entries)).unwrap();
        let again = local_image(&as_tar, Platform::Amd64, &cache)
            .unwrap()
            .unwrap();
        assert_eq!(again.path, image.path);
        assert_eq!(release(&mut again.open().unwrap()), "laid out");
        let as_gz = dir.0.join("layout.tar.gz");
        std::fs::write(&as_gz, gzip(&tar(&entries))).unwrap();
        let again = local_image(&as_gz, Platform::Amd64, &cache)
            .unwrap()
            .unwrap();
        assert_eq!(again.path, image.path);
        assert_eq!(std::fs::read(&image.path).unwrap(), made);
        assert_eq!(roots(&cache).len(), 1);

        // A manifest that isn't what the index names keys nothing; a layer
        // that isn't what the manifest names makes nothing.
        let (mut forged, _) = layout("forged");
        forged[1].1.push(b' ');
        let bad = dir.0.join("forged");
        write_dir(&bad, &forged);
        assert!(matches!(
            local_image(&bad, Platform::Amd64, &cache),
            Err(OciError::Digest { .. })
        ));
        let (mut forged, _) = layout("forged");
        forged[3].1 = gzip(&layer("something else"));
        let bad = dir.0.join("forged-layer");
        write_dir(&bad, &forged);
        assert!(matches!(
            local_image(&bad, Platform::Amd64, &cache),
            Err(OciError::Digest { .. })
        ));
        assert_eq!(roots(&cache).len(), 1);
    }

    #[test]
    fn a_damaged_root_is_made_again_from_the_archive_as_it_is_read() {
        let dir = TempDir::new("damaged");
        let (archive, cache) = (dir.0.join("image.tar"), dir.0.join("cache"));
        std::fs::write(&archive, saved("one", true, false)).unwrap();
        let image = local_image(&archive, Platform::Amd64, &cache)
            .unwrap()
            .unwrap();
        let whole = std::fs::read(&image.path).unwrap();
        // A byte of the image itself: the table still matches its sum, so
        // the entry looks whole until that part is read.
        let mut bad = whole.clone();
        bad[1000] ^= 0x10;
        std::fs::write(&image.path, &bad).unwrap();
        let image = local_image(&archive, Platform::Amd64, &cache)
            .unwrap()
            .unwrap();
        assert_eq!(release(&mut image.open().unwrap()), "one");
        assert_eq!(std::fs::read(&image.path).unwrap(), whole, "made again");
        // With another image at that path by now, it can't be: the read
        // fails, and the file goes rather than be used again.
        std::fs::write(&image.path, &bad).unwrap();
        std::fs::write(&archive, saved("two", true, false)).unwrap();
        assert!(image.open().is_err());
        assert!(!image.path.exists());
    }

    #[test]
    fn a_snapshots_word_for_a_digest_is_no_path() {
        // (Before anything is looked for anywhere.)
        for digest in [
            "",
            "sha256:../../../../etc/passwd",
            "/etc/passwd",
            "sha256:abcd",
            "sha512:0000000000000000000000000000000000000000000000000000000000000000",
        ] {
            assert!(
                restored_root("/nonexistent/image.tar", digest, Platform::Amd64)
                    .unwrap()
                    .is_none(),
                "{digest}"
            );
        }
    }
}
