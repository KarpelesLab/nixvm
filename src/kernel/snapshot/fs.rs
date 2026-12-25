//! Filesystems a snapshot records by reference (area filesystems,
//! docs/snapshot.md § 6): what's read-only and lives outside the machine —
//! an OCI image's root (by its manifest's digest), an image file (by path,
//! size, time and the digest of its ends, or of all of it), the AzusaOS
//! packages at `/pkg/main` (the names the guest looked up and the packages
//! they led to, and the index's version), files of URLs (by URL and the
//! validators the server gave) — and a persistent overlay's upper on a host
//! directory (by path and identity, as a bind). The manifest lists them all
//! ([`img::NeedSummary`]); a restore makes each again, checking it is what
//! it was, and refuses naming every one that isn't there or changed
//! (unless forced).

use std::collections::BTreeMap;

use super::{RestoreOptions, SnapshotError};

/// What of the [`RestoreOptions`] making filesystems again takes.
pub(super) struct SourceOpts {
    force: bool,
    verify: bool,
    /// The in-memory images given ([`RestoreOptions::image`]), each taken
    /// by the filesystem it is.
    images: std::cell::RefCell<Vec<Box<dyn MountFs>>>,
    #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
    url_client: Option<crate::fs::UrlClient>,
}

impl SourceOpts {
    pub(super) fn of(o: &mut RestoreOptions) -> Self {
        Self {
            force: o.force,
            verify: o.verify,
            images: std::cell::RefCell::new(std::mem::take(&mut o.images)),
            #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
            url_client: o.url_client.clone(),
        }
    }
}
use crate::fs::{FsSource, MountFs, SnapRef};
use crate::snapshot::image as img;

/// References held by tasks and descriptors. The mount table also follows
/// namespace bind mounts from these roots before enumerating filesystems.
pub(super) fn live_mounts(k: &super::Kernel) -> std::collections::BTreeSet<u32> {
    use crate::kernel::{Fd, ns::NsKind};
    let sh = k.shared.lock().unwrap();
    let mut live = std::collections::BTreeSet::from([0]);
    live.extend(sh.procs.iter().flatten().map(|p| p.info.ns.mnt));
    let mut pin = |fd: &Fd| {
        if let Fd::Namespace {
            kind: NsKind::Mnt,
            id,
        } = fd
        {
            live.insert(*id);
        }
    };
    for table in sh.file_tables.iter().flatten() {
        for (_, fd, _) in table.entries() {
            pin(fd);
        }
    }
    drop(sh);
    k.net.lock().unwrap().visit_queued_fds(pin);
    live
}

/// The kind a snapshot gives a mounted filesystem ([`img::FsTree::kind`]).
/// A tmpfs upper over a read-only host directory stays `overlay`, the form
/// every nixvm reads; over anything else by reference it is
/// `overlay+<kind>`, which an older nixvm refuses by name.
pub(super) fn kind_name(r: &SnapRef<'_>) -> String {
    match r {
        #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
        SnapRef::Qcow2 { .. } => "qcow2".into(),
        SnapRef::Tmpfs(_) => "tmpfs".into(),
        SnapRef::Synthetic(k) => (*k).to_string(),
        SnapRef::Namespace { .. } => "nsfs".into(),
        SnapRef::Cgroup { .. } => "cgroup2".into(),
        SnapRef::Host { .. } => "bind".into(),
        SnapRef::Overlay { .. } => "overlay".into(),
        SnapRef::Source(s) => s.kind().into(),
        SnapRef::OverlayOf { lower, .. } => format!("overlay+{}", lower.kind()),
        SnapRef::GuestOverlay { .. } => "guest-overlay".into(),
        SnapRef::Persistent { .. } => "persistent-overlay".into(),
        // (Kinds an older nixvm, which would drop the nodes or the
        // protection, refuses by name.)
        SnapRef::DevTmpfs { .. } => DEVTMPFS_NODES.into(),
        SnapRef::HostProtected { .. } => BIND_PROTECTED.into(),
    }
}

/// The kind of a `devtmpfs` with added device nodes
/// ([`img::FsTree::dev_nodes`]).
pub(super) const DEVTMPFS_NODES: &str = "devtmpfs-nodes";

/// The kind of a host directory with protected paths
/// ([`img::FsTree::protected`]).
pub(super) const BIND_PROTECTED: &str = "bind-protected";

/// Whether `kind` is a `devtmpfs`'s, with added nodes or not: one with a
/// `/dev/shm`, whose contents are area memory's.
pub(super) fn is_devtmpfs(kind: &str) -> bool {
    kind == "devtmpfs" || kind == DEVTMPFS_NODES
}

/// Whether a filesystem of `kind` has an in-memory tree in the snapshot
/// (its own, or an overlay's upper).
pub(super) fn in_memory(kind: &str) -> bool {
    kind == "tmpfs" || kind == "overlay" || kind.starts_with("overlay+")
}

/// `s` as a snapshot records it.
pub(super) fn source_image(s: &FsSource) -> img::FsSourceImage {
    let mut i = img::FsSourceImage {
        kind: s.kind().into(),
        ..img::FsSourceImage::default()
    };
    match s {
        FsSource::Host { root, read_only } => {
            i.path = root.to_string_lossy().into_owned();
            i.read_only = *read_only;
            i.host_id = super::host_id(root);
        }
        FsSource::Oci {
            reference,
            digest,
            platform,
        } => {
            i.reference.clone_from(reference);
            i.digest.clone_from(digest);
            i.platform.clone_from(platform);
        }
        FsSource::ImageFile {
            format,
            path,
            size,
            mtime_ns,
            head,
            digest,
        } => {
            i.reference = (*format).to_string();
            i.path = path.to_string_lossy().into_owned();
            i.size = *size;
            i.mtime_ns = *mtime_ns;
            i.head_digest.clone_from(head);
            i.digest = digest.clone().unwrap_or_default();
        }
        FsSource::Apkg(a) => {
            i.path = a.cache_dir.to_string_lossy().into_owned();
            i.host_dir = a.host_dir.to_string_lossy().into_owned();
            i.platform.clone_from(&a.platform);
            i.channel.clone_from(&a.channel);
            i.prefix.clone_from(&a.prefix);
            i.version.clone_from(&a.version);
            i.names.clone_from(&a.names);
        }
        FsSource::Memory {
            format,
            size,
            digest,
        } => {
            i.reference = (*format).to_string();
            i.size = *size;
            i.digest.clone_from(digest);
        }
        FsSource::Urls(files) => {
            i.urls = files
                .iter()
                .map(|f| img::UrlRefImage {
                    name: f.name.clone(),
                    url: f.url.clone(),
                    size: f.size,
                    etag: f.etag.clone(),
                    last_modified: f.last_modified.clone(),
                    digest: f.digest.clone(),
                })
                .collect();
        }
        _ => {}
    }
    i
}

/// [`source_image`] with the whole file's digest worked out for an image
/// file that has none recorded, when asked ([`super::SnapshotOptions`]).
pub(super) fn source_image_digested(s: &FsSource, digest: bool) -> img::FsSourceImage {
    #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
    let mut i = source_image(s);
    #[cfg(not(target_arch = "wasm32"))]
    if digest && i.kind == "image" && i.digest.is_empty() {
        i.digest = crate::fs::file_digest(std::path::Path::new(&i.path)).unwrap_or_default();
    }
    #[cfg(target_arch = "wasm32")]
    let _ = digest;
    i
}

/// What a source is, in words: for the manifest's list of needs, and the
/// errors of a restore.
pub(super) fn describe(s: &img::FsSourceImage) -> String {
    match s.kind.as_str() {
        "bind" => format!(
            "the host directory {}{}",
            s.path,
            if s.read_only { " (read-only)" } else { "" }
        ),
        "oci" => format!(
            "the OCI image {} (manifest {}, {})",
            s.reference, s.digest, s.platform
        ),
        "image" => format!(
            "the {} image file {} ({} bytes{})",
            s.reference,
            s.path,
            s.size,
            if s.digest.is_empty() {
                String::new()
            } else {
                format!(", sha256:{}", s.digest)
            }
        ),
        "apkg" => {
            let pkgs: Vec<&str> = s
                .names
                .iter()
                .filter(|(_, f)| !f.is_empty())
                .map(|(_, f)| f.as_str())
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            format!(
                "the AzusaOS packages ({}{}) {}",
                if s.host_dir.is_empty() {
                    format!("index {} of {}", short(&s.version), s.platform)
                } else {
                    format!("the host's {}", s.host_dir)
                },
                if s.host_dir.is_empty() {
                    String::new()
                } else {
                    format!(", or the index of {}", s.platform)
                },
                if pkgs.is_empty() {
                    "none looked up".into()
                } else {
                    pkgs.join(", ")
                }
            )
        }
        "urlfs" => {
            let urls: Vec<String> = s
                .urls
                .iter()
                .map(|u| {
                    format!(
                        "{} ({} bytes{})",
                        u.url,
                        u.size,
                        u.etag
                            .as_deref()
                            .map(|e| format!(", ETag {e}"))
                            .or_else(|| {
                                u.last_modified
                                    .as_deref()
                                    .map(|d| format!(", Last-Modified {d}"))
                            })
                            .unwrap_or_default()
                    )
                })
                .collect();
            format!("the URLs {}", urls.join(", "))
        }
        "memory-image" => format!(
            "the {} image held in memory ({} bytes, sha256:{})",
            s.reference, s.size, s.digest
        ),
        "empty" => "nothing".into(),
        other => format!("a {other} filesystem"),
    }
}

/// An index's version stamp, short.
fn short(v: &str) -> &str {
    v.get(..16).unwrap_or(v)
}

/// What a mount of `r` at `point` needs from outside the snapshot, if
/// anything (the manifest lists it: [`img::Manifest::needs`]).
pub(super) fn need(point: &str, r: &SnapRef<'_>) -> Option<img::NeedSummary> {
    let (kind, what) = match r {
        SnapRef::Tmpfs(_)
        | SnapRef::GuestOverlay { .. }
        | SnapRef::Synthetic(_)
        | SnapRef::DevTmpfs { .. }
        | SnapRef::Cgroup { .. }
        | SnapRef::Namespace { .. } => return None,
        #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
        SnapRef::Qcow2 { lower } => {
            let src = lower.as_ref()?;
            (src.kind().to_string(), describe(&source_image(src)))
        }
        SnapRef::Host { root, read_only }
        | SnapRef::HostProtected {
            root, read_only, ..
        } => (
            "bind".to_string(),
            describe(&source_image(&FsSource::Host {
                root: root.clone(),
                read_only: *read_only,
            })),
        ),
        SnapRef::Overlay { lower, .. } => (
            "bind".to_string(),
            describe(&source_image(&FsSource::Host {
                root: lower.clone(),
                read_only: true,
            })),
        ),
        SnapRef::Source(s) | SnapRef::OverlayOf { lower: s, .. } => {
            (s.kind().to_string(), describe(&source_image(s)))
        }
        SnapRef::Persistent { lower, upper } => (
            "persistent-overlay".to_string(),
            format!(
                "the host directory {} (its upper layer) over {}",
                upper.display(),
                describe(&source_image(lower))
            ),
        ),
    };
    Some(img::NeedSummary {
        point: point.to_string(),
        kind,
        what,
    })
}

/// The kinds of a filesystem by reference that is mounted as it is (its
/// tree's [`img::FsTree::source`], of the same kind).
const SOURCE_KINDS: &[&str] = &["empty", "oci", "image", "apkg", "urlfs", "memory-image"];

/// Whether a tree of `kind` is a host directory, or has one as a layer
/// ([`img::FsTree::host_path`]).
pub(super) fn on_host_path(kind: &str) -> bool {
    matches!(
        kind,
        "bind" | BIND_PROTECTED | "overlay" | "persistent-overlay"
    )
}

/// Whether a source of kind `lower` can be an overlay's (or a qcow2
/// volume's) lower layer.
fn lower_kind(lower: &str) -> bool {
    lower == "bind" || SOURCE_KINDS.contains(&lower)
}

/// Check, before anything is opened, that each tree holds only what its
/// kind does: a host directory only a bind's or an overlay's of one, a
/// filesystem by reference only one mounted as it is (of its own kind) or
/// an overlay's or a qcow2 volume's lower layer. A snapshot is untrusted:
/// what it names on the host is opened only as what its kind says.
pub(super) fn check_graph(trees: &[Option<img::FsTree>]) -> Result<(), SnapshotError> {
    for t in trees.iter().flatten() {
        let kind = t.kind.as_str();
        let refuse = |what: &str| {
            Err(SnapshotError::Incompatible(format!(
                "a {kind} filesystem with {what}"
            )))
        };
        if on_host_path(kind) == t.host_path.is_empty() {
            return refuse(if t.host_path.is_empty() {
                "no host directory"
            } else {
                "a host directory"
            });
        }
        if (kind == "qcow2") != t.qcow2.is_some() {
            return refuse(if t.qcow2.is_some() {
                "a qcow2 volume"
            } else {
                "no qcow2 volume"
            });
        }
        if let Some(lower) = t.qcow2.as_ref().and_then(|q| q.lower.as_ref())
            && !lower_kind(&lower.kind)
        {
            return refuse(&format!("{} under it", describe(lower)));
        }
        let fits = match (&t.source, kind) {
            (None, k) => {
                !SOURCE_KINDS.contains(&k)
                    && !k.starts_with("overlay+")
                    && k != "persistent-overlay"
            }
            (Some(s), k) if SOURCE_KINDS.contains(&k) => s.kind == k,
            (Some(s), "persistent-overlay") => lower_kind(&s.kind),
            (Some(s), k) => k
                .strip_prefix("overlay+")
                .is_some_and(|l| l == s.kind && lower_kind(l)),
        };
        if !fits {
            return refuse(&match &t.source {
                Some(s) => describe(s),
                None => "nothing it is made of".into(),
            });
        }
    }
    Ok(())
}

/// Make again, and check, every filesystem by reference the snapshot's
/// trees name (a mount's own, or an overlay's lower layer), by tree index.
/// Every one that isn't there or changed is named in the error, not only
/// the first.
pub(super) fn open_sources(
    trees: &[Option<img::FsTree>],
    opts: &SourceOpts,
) -> Result<BTreeMap<u32, Box<dyn MountFs>>, SnapshotError> {
    let mut out = BTreeMap::new();
    let mut missing = Vec::new();
    for (i, t) in trees.iter().enumerate() {
        let Some(t) = t else { continue };
        let opened = if t.kind == "qcow2" {
            #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
            {
                let disk = t
                    .qcow2
                    .as_ref()
                    .ok_or_else(|| super::corrupt("missing qcow2 checkpoint"))?;
                open_qcow2(disk, opts)
            }
            #[cfg(not(all(feature = "fstool", not(target_arch = "wasm32"))))]
            {
                Err("qcow2 requires a native build with the fstool feature".into())
            }
        } else {
            let Some(src) = &t.source else { continue };
            open_source(src, opts)
        };
        match opened {
            Ok(fs) => {
                out.insert(i as u32, fs);
            }
            Err(why) => missing.push(why),
        }
    }
    if missing.is_empty() {
        Ok(out)
    } else {
        Err(SnapshotError::Incompatible(format!(
            "it needs what this host doesn't have as it was: {}",
            missing.join("; ")
        )))
    }
}

/// Make `s` again, checked: what's wrong, in words, if it can't be.
fn open_source(s: &img::FsSourceImage, opts: &SourceOpts) -> Result<Box<dyn MountFs>, String> {
    let force = opts.force;
    match s.kind.as_str() {
        "empty" => Ok(Box::new(crate::fs::TmpFs::new())),
        #[cfg(any(unix, nixvm_linux))]
        "bind" => {
            if s.path.is_empty() {
                return Err(format!("{} names no directory", describe(s)));
            }
            let here = super::host_id(std::path::Path::new(&s.path));
            if here.is_empty() {
                return Err(format!("{} isn't here", describe(s)));
            }
            // The snapshot is untrusted: the directory must be the one it
            // was taken on, by identity (device, inode). Forcing the
            // restore (`RestoreOptions::force`) is the one thing that
            // waives it, as for a tree's own host directory
            // (`Kernel::restore`).
            if here != s.host_id && !force {
                return Err(if s.host_id.is_empty() {
                    format!(
                        "{}: the snapshot doesn't say which directory it was (restore with \
                         force to use the one there now)",
                        describe(s)
                    )
                } else {
                    format!(
                        "{} is another one than it was (restore with force)",
                        describe(s)
                    )
                });
            }
            Ok(if s.read_only {
                Box::new(crate::fs::Passthrough::read_only(&s.path))
            } else {
                Box::new(crate::fs::Passthrough::new(&s.path))
            })
        }
        #[cfg(feature = "fstool")]
        "image" => open_image(s, force, opts.verify),
        "memory-image" => given_image(s, opts),
        #[cfg(feature = "oci")]
        "oci" => open_oci(s),
        #[cfg(all(feature = "apkg", not(target_arch = "wasm32")))]
        "apkg" => open_apkg(s, force),
        #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
        "urlfs" => open_urls(s, opts),
        other => {
            // (What the kinds this build lacks would have looked at.)
            let _ = (force, opts.verify);
            Err(format!(
                "{} (this nixvm can't make a {other} filesystem: built without its feature?)",
                describe(s)
            ))
        }
    }
}

/// The image held in memory a snapshot was taken on, from those the restore
/// was given ([`RestoreOptions::image`]): the one of the same format, length
/// and SHA-256 — or, forced, the first of the same format, whatever it
/// holds (as an image file that changed is used as it is).
fn given_image(s: &img::FsSourceImage, opts: &SourceOpts) -> Result<Box<dyn MountFs>, String> {
    let mut given = opts.images.borrow_mut();
    let is_it = |fs: &dyn MountFs, exactly: bool| {
        matches!(
            fs.snapshot_ref(),
            Some(SnapRef::Source(FsSource::Memory { format, size, digest }))
                if format == s.reference && (!exactly || (size == s.size && digest == s.digest))
        )
    };
    let found = given.iter().position(|fs| is_it(&**fs, true)).or_else(|| {
        given
            .iter()
            .position(|fs| opts.force && is_it(&**fs, false))
    });
    if let Some(at) = found {
        return Ok(given.swap_remove(at));
    }
    let others: Vec<String> = given
        .iter()
        .filter_map(|fs| match fs.snapshot_ref() {
            Some(SnapRef::Source(src @ FsSource::Memory { .. })) => {
                Some(describe(&source_image(&src)))
            }
            _ => None,
        })
        .collect();
    Err(if others.is_empty() {
        format!(
            "{} wasn't given to the restore (it is its embedder's to make again: \
             RestoreOptions::image)",
            describe(s)
        )
    } else {
        format!(
            "{} isn't what the restore was given: {} (restore with force to use that as \
             it is)",
            describe(s),
            others.join(", ")
        )
    })
}

/// An image file, checked by size, time and the digest of its ends (or,
/// with `verify`, of all of it).
#[cfg(feature = "fstool")]
fn open_image(
    s: &img::FsSourceImage,
    force: bool,
    verify: bool,
) -> Result<Box<dyn MountFs>, String> {
    let path = std::path::Path::new(&s.path);
    if s.reference != "squashfs" {
        return Err(format!("{}: a format this nixvm can't mount", describe(s)));
    }
    #[cfg(not(target_arch = "wasm32"))]
    verify_image(s, force, verify)?;
    #[cfg(target_arch = "wasm32")]
    let _ = (force, verify);
    crate::fs::FsToolMount::open_squashfs(path)
        .map(|f| Box::new(f) as Box<dyn MountFs>)
        .map_err(|e| format!("{}: {e}", describe(s)))
}

#[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
fn verify_image(s: &img::FsSourceImage, force: bool, verify: bool) -> Result<(), String> {
    let path = std::path::Path::new(&s.path);
    let m = std::fs::metadata(path).map_err(|e| format!("{} isn't here ({e})", describe(s)))?;
    let mtime_ns = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX));
    let mut changed = Vec::new();
    if m.len() != s.size {
        changed.push(format!("its size is {} now", m.len()));
    }
    if mtime_ns != s.mtime_ns {
        changed.push("its modification time differs".to_string());
    }
    if changed.is_empty() {
        match crate::fs::head_digest(path) {
            Ok(h) if h == s.head_digest => {}
            Ok(_) => changed.push("its contents differ".into()),
            Err(e) => return Err(format!("{}: {e}", describe(s))),
        }
    }
    if verify && changed.is_empty() {
        if s.digest.is_empty() {
            return Err(format!(
                "{}: the snapshot holds no digest of all of it to verify it against (it \
                     was taken without one: SnapshotOptions::image_digests)",
                describe(s)
            ));
        }
        match crate::fs::file_digest(path) {
            Ok(d) if d == s.digest => {}
            Ok(d) => changed.push(format!("its contents differ (sha256:{d})")),
            Err(e) => return Err(format!("{}: {e}", describe(s))),
        }
    }
    if !changed.is_empty() && !force {
        return Err(format!(
            "{} changed: {} (restore with force to use it as it is)",
            describe(s),
            changed.join(", ")
        ));
    }
    Ok(())
}

#[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
mod qcow2;
#[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
pub(super) use qcow2::checkpoint;
#[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
use qcow2::open_qcow2;

/// An OCI image's root, by its manifest's digest: from the local layout or
/// archive it was loaded from, or pulled by digest (the blob cache answers
/// what it has, so an image pulled before needs no network).
#[cfg(feature = "oci")]
fn open_oci(s: &img::FsSourceImage) -> Result<Box<dyn MountFs>, String> {
    use crate::oci::{Image, Platform, Reference};
    let platform = Platform::from_name(&s.platform).unwrap_or(Platform::Amd64);
    // The root the image cache keeps for that manifest (made there now, if
    // it isn't): opened from its file, checked as it is read.
    #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
    match crate::image::restored_root(&s.reference, &s.digest, platform) {
        Ok(Some(root)) => {
            return Ok(Box::new(root.with_origin(crate::fs::FsSource::Oci {
                reference: s.reference.clone(),
                digest: s.digest.clone(),
                platform: s.platform.clone(),
            })));
        }
        // Not by way of the cache: in memory, as below.
        Ok(None) => {}
        Err(e) => return Err(format!("{} can't be had: {e}", describe(s))),
    }
    let local = std::path::Path::new(&s.reference);
    let image = if s.reference.starts_with('/') && local.exists() {
        if local.is_dir() {
            Image::from_dir_for(local, platform)
        } else {
            read_archive(local, crate::limits::guest_memory_ceiling())
                .map_err(crate::oci::OciError::from)
                .and_then(|b| Image::from_archive_for(&b, platform))
        }
        .map_err(|e| format!("{}: {e}", describe(s)))?
    } else {
        let r = Reference::parse(&s.reference).map_err(|e| format!("{}: {e}", describe(s)))?;
        let by_digest = format!("{}/{}@{}", r.registry, r.repository, s.digest);
        pull_oci(&by_digest, platform).map_err(|e| format!("{} can't be had: {e}", describe(s)))?
    };
    match image.digest.as_deref() {
        Some(d) if d == s.digest => {}
        other => {
            return Err(format!(
                "{} is another image now (manifest {})",
                describe(s),
                other.unwrap_or("unknown")
            ));
        }
    }
    image
        .root_fs(&s.reference)
        .map(|f| Box::new(f) as Box<dyn MountFs>)
        .map_err(|e| format!("{}: {e}", describe(s)))
}

/// An image archive the snapshot names by its path, read whole: a regular
/// file of at most `max` bytes (the snapshot is untrusted: not a device or
/// a FIFO, which would never end or never come).
#[cfg(feature = "oci")]
fn read_archive(path: &std::path::Path, max: u64) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let not = |what: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, what);
    // (Looked at before it's opened, as opening a FIFO waits for a writer;
    // and again once it is, in case it was swapped.)
    let check = |m: std::fs::Metadata| {
        if !m.is_file() {
            Err(not(format!("{} isn't a regular file", path.display())))
        } else if m.len() > max {
            Err(not(format!(
                "{} is larger than the {max} bytes an image archive may be",
                path.display()
            )))
        } else {
            Ok(())
        }
    };
    check(std::fs::metadata(path)?)?;
    let f = std::fs::File::open(path)?;
    check(f.metadata()?)?;
    let mut out = Vec::new();
    f.take(max.saturating_add(1)).read_to_end(&mut out)?;
    if out.len() as u64 > max {
        return Err(not(format!("{} grew as it was read", path.display())));
    }
    Ok(out)
}

#[cfg(all(feature = "oci", feature = "fetch", not(target_arch = "wasm32")))]
fn pull_oci(name: &str, p: crate::oci::Platform) -> Result<crate::oci::Image, String> {
    crate::oci::pull_platform(name, p).map_err(|e| e.to_string())
}

#[cfg(all(
    feature = "oci",
    not(all(feature = "fetch", not(target_arch = "wasm32")))
))]
fn pull_oci(_: &str, _: crate::oci::Platform) -> Result<crate::oci::Image, String> {
    Err("pulling it needs the `fetch` feature".into())
}

/// The AzusaOS packages: the host's own `/pkg/main` if they were served by
/// it and it's still there with every name the guest looked up leading
/// where it did (and `NIXVM_HOST_PKG` doesn't say no), else nixvm's own,
/// from the index, each name held to the package it led to.
#[cfg(all(feature = "apkg", not(target_arch = "wasm32")))]
fn open_apkg(s: &img::FsSourceImage, force: bool) -> Result<Box<dyn MountFs>, String> {
    use crate::azusa::{self, HostPkg};
    let arch = match s.platform.as_str() {
        "linux.arm64" => crate::Arch::Aarch64,
        _ => crate::Arch::X86_64,
    };
    let template = crate::fs::ApkgRef {
        cache_dir: std::path::PathBuf::from(&s.path),
        platform: s.platform.clone(),
        channel: s.channel.clone(),
        prefix: s.prefix.clone(),
        ..crate::fs::ApkgRef::default()
    };
    #[cfg(any(unix, nixvm_linux))]
    if !s.host_dir.is_empty()
        && HostPkg::from_env() != HostPkg::Off
        && azusa::host::detect(arch).is_some_and(|d| d.to_string_lossy() == s.host_dir)
    {
        let dir = std::path::Path::new(&s.host_dir);
        let same = s.names.iter().all(|(name, full)| {
            if full.is_empty() || name == full {
                full.is_empty() || dir.join(full).is_dir()
            } else {
                azusa::host::full_name(dir, name).is_ok_and(|t| t == *full)
            }
        });
        if same {
            return Ok(Box::new(azusa::host::mount(dir).snapshot_as_apkg(template)));
        }
    }
    let cache = if std::path::Path::new(&s.path).is_dir() {
        std::path::PathBuf::from(&s.path)
    } else {
        azusa::default_cache_dir()
    };
    let opts = azusa::OpenOptions {
        arch,
        channel: if s.channel.is_empty() {
            azusa::apkg::DEFAULT_CHANNEL.into()
        } else {
            s.channel.clone()
        },
        prefix: if s.prefix.is_empty() {
            azusa::apkg::DEFAULT_PREFIX.into()
        } else {
            s.prefix.clone()
        },
        // The index as it is: a newer one is fine, every name is held to
        // what it was.
        update_after: None,
        offline: false,
        #[cfg(any(unix, nixvm_linux))]
        host_pkg: HostPkg::Off,
    };
    let az = azusa::open_with(&cache, &opts)
        .map_err(|e| format!("{}: the package index can't be opened: {e}", describe(s)))?;
    let db = az
        .db()
        .ok_or_else(|| format!("{}: no package index", describe(s)))?;
    let mut fs = crate::fs::ApkgFs::new(db.clone());
    if let Err(pkg) = fs.pin(&s.names) {
        if !force {
            return Err(format!(
                "{}: the package {pkg} isn't in the index (restore with force to resolve its \
                 names afresh)",
                describe(s)
            ));
        }
        fs = crate::fs::ApkgFs::new(db.clone());
    }
    Ok(Box::new(fs))
}

/// Files of URLs, each opened again and checked to be the version it was.
#[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
fn open_urls(s: &img::FsSourceImage, opts: &SourceOpts) -> Result<Box<dyn MountFs>, String> {
    let client = opts.url_client.clone().unwrap_or_default();
    let mut fs = crate::fs::UrlFs::new();
    let mut bad = Vec::new();
    for u in &s.urls {
        let r = crate::fs::UrlRef {
            name: u.name.clone(),
            url: u.url.clone(),
            size: u.size,
            etag: u.etag.clone(),
            last_modified: u.last_modified.clone(),
            digest: u.digest.clone(),
        };
        match client.open(&u.url) {
            Ok(f) => {
                if let Err(why) = f.same_as(&r)
                    && !opts.force
                {
                    bad.push(format!("the URL {} changed: {why}", u.url));
                    continue;
                }
                let _ = fs.add(u.name.clone(), f);
            }
            Err(e) => bad.push(format!("the URL {} can't be opened: {e}", u.url)),
        }
    }
    if bad.is_empty() {
        Ok(Box::new(fs))
    } else {
        Err(format!(
            "{} (restore with force to use what they are now)",
            bad.join("; ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{FsSource, SourceOpts, check_graph, img, live_mounts, open_sources, source_image};
    use crate::abi::Arch;
    use crate::fs::{MountTable, TmpFs};
    use crate::kernel::{
        Fd, Kernel,
        fd::FdTable,
        ns::{NamespaceFile, NsKind},
    };

    fn tree(kind: &str, source: Option<img::FsSourceImage>) -> img::FsTree {
        img::FsTree {
            kind: kind.into(),
            source,
            ..img::FsTree::default()
        }
    }

    fn graph(t: img::FsTree) -> bool {
        check_graph(&[Some(t)]).is_ok()
    }

    fn host_source(path: &str, host_id: Vec<u64>) -> img::FsSourceImage {
        img::FsSourceImage {
            kind: "bind".into(),
            path: path.into(),
            host_id,
            ..img::FsSourceImage::default()
        }
    }

    #[test]
    fn a_tree_holds_only_what_its_kind_does() {
        let root = || Some(host_source("/", vec![1, 2]));
        // An unknown kind (or one made afresh) can't carry a host directory
        // in by its source, nor by its path.
        for kind in ["evil", "tmpfs", "proc", "oci"] {
            assert!(!graph(tree(kind, root())), "{kind}");
        }
        let mut t = tree("tmpfs", None);
        t.host_path = "/".into();
        assert!(!graph(t));
        // A bind with no path would be a bind of the working directory.
        assert!(!graph(tree("bind", None)));
        // An overlay's lower is of the kind its name says.
        assert!(!graph(tree("overlay+oci", root())));
        assert!(!graph(tree("overlay+bind", None)));
        assert!(graph(tree("overlay+bind", root())));
        let oci = img::FsSourceImage {
            kind: "oci".into(),
            ..img::FsSourceImage::default()
        };
        assert!(graph(tree("oci", Some(oci.clone()))));
        assert!(!graph(tree("image", Some(oci))));
        let mut p = tree("persistent-overlay", root());
        p.host_path = "/upper".into();
        assert!(graph(p));
    }

    #[cfg(all(feature = "oci", any(unix, nixvm_linux)))]
    #[test]
    fn an_image_archive_is_read_only_from_a_regular_file_of_its_bound() {
        let dir = std::env::temp_dir().join(format!("nixvm-archive-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("a.tar");
        std::fs::write(&file, [1u8; 100]).unwrap();
        assert_eq!(super::read_archive(&file, 100).unwrap().len(), 100);
        assert!(super::read_archive(&file, 99).is_err());
        assert!(super::read_archive(std::path::Path::new("/dev/zero"), u64::MAX).is_err());
        assert!(super::read_archive(&dir, u64::MAX).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn a_host_lower_layer_opens_only_as_the_directory_it_was() {
        let dir = std::env::temp_dir();
        let path = dir.to_str().unwrap();
        let here = super::super::host_id(&dir);
        let opened = |s: img::FsSourceImage, force: bool| {
            let mut o = super::RestoreOptions::default().force(force);
            open_sources(
                &[Some(tree("overlay+bind", Some(s)))],
                &SourceOpts::of(&mut o),
            )
            .is_ok()
        };
        assert!(opened(host_source(path, here.clone()), false));
        // Without the identity, or with another, only forced.
        assert!(!opened(host_source(path, Vec::new()), false));
        assert!(!opened(host_source(path, vec![u64::MAX, u64::MAX]), false));
        assert!(opened(host_source(path, Vec::new()), true));
        assert!(!opened(host_source("", Vec::new()), true));
        // What a snapshot takes records it.
        let taken = source_image(&FsSource::Host {
            root: dir.clone(),
            read_only: true,
        });
        assert_eq!(taken.host_id, here);
    }

    #[test]
    fn removed_container_mounts_expire_only_after_the_last_namespace_reference() {
        let mut vfs = MountTable::new();
        vfs.mount("/", Box::new(TmpFs::new()));
        for path in ["/lower", "/upper", "/work", "/merged"] {
            vfs.mkdir(path, 0o700).unwrap();
        }
        vfs.copy_namespace(0, 1, false);
        vfs.copy_namespace(0, 2, false);
        vfs.enter(1, "");
        let overlay = vfs
            .guest_overlay(&["/lower".into()], Some(("/upper", "/work")))
            .unwrap();
        vfs.mount_guest("/merged", Box::new(overlay));
        vfs.enter(2, "");
        vfs.mount_guest("/pin", Box::new(NamespaceFile(NsKind::Mnt, 1)));
        vfs.enter(0, "");
        let k = Kernel::new(Arch::X86_64, vfs);
        let mut table = FdTable::default();
        table.alloc(Fd::Namespace {
            kind: NsKind::Mnt,
            id: 2,
        });
        k.shared.lock().unwrap().file_tables.push(Some(table));
        let mounted = || {
            let live = live_mounts(&k);
            k.vfs
                .lock()
                .unwrap()
                .live_tables(live)
                .mounts
                .iter()
                .any(|m| m.point == "/merged")
        };
        assert!(
            mounted(),
            "namespace FD and transitive namespace bind pin the overlay"
        );
        k.shared.lock().unwrap().file_tables.pop();
        // Docker removed the first container's layers. Its parked mount
        // table may linger internally until the next collection pass.
        k.vfs.lock().unwrap().rmdir("/upper").unwrap();
        assert!(!mounted());
        assert_eq!(
            k.vfs.lock().unwrap().namespace_count(),
            3,
            "non-mutating preflight"
        );
    }
}
