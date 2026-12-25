//! Snapshots: a running (or stopped) machine's whole state, written to a byte
//! stream and restored later — in another process, on another backend or
//! another host (see `docs/snapshot.md` for the design).
//!
//! * [`container`] — the file format's framing: a magic header, checked and
//!   optionally LZ4-compressed chunks, an end marker.
//! * [`rec`] — the CBOR record encoding every chunk's payload uses, with the
//!   rules that keep old snapshots readable by newer nixvms and the reverse.
//! * [`image`] — the state model itself: tasks, address spaces, descriptors,
//!   filesystems, in architecture- and backend-neutral terms.
//! * [`report`] — what a snapshot holds, for a person or a tool, and
//!   [`core`] — an ELF core dump of one of its processes, for a debugger:
//!   both made from the records, without restoring anything.
//!
//! Taking and restoring a snapshot is the kernel's job
//! ([`crate::kernel::Kernel::snapshot`], [`crate::kernel::Kernel::restore`]);
//! this module only knows the format, so it builds everywhere, the browser
//! included.

pub mod container;
pub mod core;
pub mod image;
pub mod rec;
pub mod report;

pub use container::{Compression, kind};

use std::io::{self, Read};

/// Why a snapshot couldn't be taken, read or restored.
#[derive(Debug)]
#[non_exhaustive]
pub enum SnapshotError {
    /// Reading or writing the stream failed.
    Io(io::Error),
    /// The machine holds state snapshots don't cover yet: what it is. Nothing
    /// was written that could restore wrongly.
    Unsupported(String),
    /// The snapshot is damaged, or isn't one.
    Corrupt(String),
    /// The snapshot can't be restored here (a newer format, a CPU lacking a
    /// feature the guest saw, …): why.
    Incompatible(String),
    /// The machine couldn't be brought to a stop in time.
    Busy(String),
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "snapshot I/O: {e}"),
            Self::Unsupported(m) => write!(f, "can't snapshot this machine: {m}"),
            Self::Corrupt(m) => write!(f, "bad snapshot: {m}"),
            Self::Incompatible(m) => write!(f, "can't restore this snapshot here: {m}"),
            Self::Busy(m) => write!(f, "can't stop the machine for a snapshot: {m}"),
        }
    }
}

impl std::error::Error for SnapshotError {}

impl From<io::Error> for SnapshotError {
    fn from(e: io::Error) -> Self {
        if e.kind() == io::ErrorKind::InvalidData {
            Self::Corrupt(e.to_string())
        } else {
            Self::Io(e)
        }
    }
}

impl From<rec::DecodeError> for SnapshotError {
    fn from(e: rec::DecodeError) -> Self {
        Self::Corrupt(format!("malformed record: {e}"))
    }
}

/// Decode a top-level record and check its `compat` against the highest this
/// nixvm knows.
pub(crate) fn decode_compat<T: rec::Field>(
    bytes: &[u8],
    what: &str,
    known: u32,
    compat: impl Fn(&T) -> u32,
) -> Result<T, SnapshotError> {
    let v: T = rec::from_slice(bytes)?;
    let c = compat(&v);
    if c > known {
        return Err(SnapshotError::Incompatible(format!(
            "its {what} needs a newer nixvm (compat {c}, this one reads {known})"
        )));
    }
    Ok(v)
}

/// What [`info`] finds in a snapshot without restoring it.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Info {
    /// The manifest.
    pub manifest: image::Manifest,
    /// The container's framing version.
    pub container_version: u32,
    /// How many chunks, and their decoded bytes, by kind.
    pub chunks: std::collections::BTreeMap<u32, (u64, u64)>,
    /// The snapshot's SHA-256, checked: `None` if it has none.
    pub digest: Option<[u8; 32]>,
}

/// Read a snapshot's manifest and walk the rest of it, checking every chunk
/// (so a damaged snapshot is caught here, not at restore).
pub fn info(r: impl Read) -> Result<Info, SnapshotError> {
    let mut reader = container::Reader::new(r)?;
    let mut out = Info {
        container_version: reader.version(),
        ..Info::default()
    };
    let mut seen_manifest = false;
    while let Some(c) = reader.next_chunk()? {
        let e = out.chunks.entry(c.kind).or_default();
        e.0 += 1;
        e.1 += c.data.len() as u64;
        if c.kind == kind::MANIFEST && !seen_manifest {
            out.manifest = decode_compat(&c.data, "manifest", image::MANIFEST_COMPAT, |m| {
                let m: &image::Manifest = m;
                m.compat
            })?;
            seen_manifest = true;
        }
    }
    if !seen_manifest {
        return Err(SnapshotError::Corrupt("no manifest".into()));
    }
    out.digest = reader.verified_digest();
    Ok(out)
}

/// The most of a file [`extract_file`] fills in with zeros: the pages a
/// snapshot doesn't hold (holes) are made up in memory, and a file's size
/// is whatever the snapshot says.
const MAX_HOLES: u64 = 64 << 20;

/// A file's bytes from a snapshot's in-memory filesystems: the file at
/// `path` (a guest path, as mounted), if the snapshot holds its contents.
/// What `nixvm snapshot extract` reads a failed build's files with.
///
/// # Errors
/// A snapshot that can't be read, a file with more than 64 MiB of holes:
/// too sparse to hold in memory (restore the snapshot to read it), and one
/// larger than the most guest memory this machine gives
/// ([`crate::limits::guest_memory_ceiling`]; [`extract_file_max`] takes
/// another bound).
pub fn extract_file(r: impl Read, path: &str) -> Result<Option<Vec<u8>>, SnapshotError> {
    extract_file_max(r, path, crate::limits::guest_memory_ceiling())
}

/// [`extract_file`], refusing a file of more than `max_len` bytes (the
/// size the snapshot says it has: what it is made up to in memory).
///
/// # Errors
/// As [`extract_file`]'s, and a file larger than `max_len`.
pub fn extract_file_max(
    r: impl Read,
    path: &str,
    max_len: u64,
) -> Result<Option<Vec<u8>>, SnapshotError> {
    let mut reader = container::Reader::new(r)?;
    // The filesystem and its path in it, and then the file's inode and size.
    let mut want: Option<(u32, String)> = None;
    let mut file: Option<(u32, u64, u64)> = None;
    // The file up to the last byte given so far, and the holes in that.
    let mut data = Vec::new();
    let mut holes = 0u64;
    let mut grow = |data: &mut Vec<u8>, to: u64, given: u64| -> Result<(), SnapshotError> {
        let more = to.saturating_sub(data.len() as u64);
        holes = holes.saturating_add(more.saturating_sub(given));
        if holes > MAX_HOLES {
            return Err(SnapshotError::Io(io::Error::other(format!(
                "the file is too sparse to extract (more than {} MiB of holes)",
                MAX_HOLES >> 20
            ))));
        }
        // (What it's made up to is no more than its size, given or not.)
        if to > max_len {
            return Err(SnapshotError::Io(io::Error::other(format!(
                "the file is too large to extract (more than {max_len} bytes)"
            ))));
        }
        let to = usize::try_from(to)
            .map_err(|_| SnapshotError::Corrupt("a file larger than memory".into()))?;
        if to > data.len() {
            data.resize(to, 0);
        }
        Ok(())
    };
    while let Some(c) = reader.next_chunk()? {
        match c.kind {
            kind::MACHINE => {
                let m: image::MachineImage = rec::from_slice(&c.data)?;
                // The longest mount point the path is under.
                want = m
                    .mounts
                    .iter()
                    .filter_map(|m| {
                        let rest = under_mount(&m.point, path)?;
                        Some((m.point.len(), m.fs, rest))
                    })
                    .max_by_key(|(l, _, _)| *l)
                    .map(|(_, fs, rest)| (fs, rest));
            }
            kind::FS_TREE => {
                let t: image::FsTree = rec::from_slice(&c.data)?;
                if let Some((fs, rel)) = &want
                    && t.index == *fs
                    && let Some(n) = t.nodes.iter().find(|n| &n.path == rel)
                {
                    if n.kind != "file" {
                        return Ok(None);
                    }
                    file = Some((*fs, n.ino, n.size));
                    data.clear();
                }
            }
            kind::FILE_DATA => {
                let d: image::FileData = rec::from_slice(&c.data)?;
                if let Some((fs, ino, size)) = file
                    && d.fs == fs
                    && d.ino == ino
                    && d.offset < size
                {
                    // (What it gives past the file's end isn't the file's.)
                    let n = (d.data.0.len() as u64).min(size - d.offset);
                    let end = d.offset + n;
                    let fresh = end.saturating_sub((data.len() as u64).max(d.offset));
                    grow(&mut data, end, fresh)?;
                    let (off, n) = (d.offset as usize, n as usize);
                    data[off..off + n].copy_from_slice(&d.data.0[..n]);
                }
            }
            _ => {}
        }
    }
    let Some((_, _, size)) = file else {
        return Ok(None);
    };
    grow(&mut data, size, 0)?;
    Ok(Some(data))
}

/// `path` relative to mount point `point`, if it's under it.
fn under_mount(point: &str, path: &str) -> Option<String> {
    if point == "/" {
        return Some(path.trim_start_matches('/').to_string());
    }
    let rest = path.strip_prefix(point)?;
    if rest.is_empty() {
        return Some(String::new());
    }
    rest.strip_prefix('/').map(str::to_string)
}

/// Writes a snapshot's chunks as records ([`container::Writer`] plus the
/// encoding), counting them for the end chunk.
#[derive(Debug)]
pub struct SnapshotWriter<W: io::Write> {
    w: container::Writer<W>,
}

impl<W: io::Write> SnapshotWriter<W> {
    /// Start a snapshot on `w`.
    pub fn new(w: W, compression: Compression) -> io::Result<Self> {
        Self::with_digest(w, compression, false)
    }

    /// [`SnapshotWriter::new`], ending with a SHA-256 digest of the stream
    /// with `digest` (its manifest must say so: [`image::Manifest::digest`]).
    pub fn with_digest(w: W, compression: Compression, digest: bool) -> io::Result<Self> {
        Ok(Self {
            w: container::Writer::with_digest(w, compression, digest)?,
        })
    }

    /// Write `rec` as a chunk of `kind`, `critical` if a reader that doesn't
    /// know `kind` must refuse.
    pub fn record<T: rec::Field>(&mut self, kind: u32, critical: bool, rec: &T) -> io::Result<()> {
        self.w.chunk(kind, critical, &rec::to_vec(rec))
    }

    /// End the snapshot.
    pub fn finish(self) -> io::Result<W> {
        let end = image::End {
            chunks: self.w.chunks(),
        };
        self.w.finish(&rec::to_vec(&end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_reads_the_manifest_and_skips_what_it_doesnt_know() {
        let mut w = SnapshotWriter::new(Vec::new(), Compression::Lz4).unwrap();
        let m = image::Manifest {
            compat: image::MANIFEST_COMPAT,
            writer: "test".into(),
            arch: "x86_64".into(),
            ..Default::default()
        };
        w.record(kind::MANIFEST, true, &m).unwrap();
        // A chunk kind from the future, not critical: skipped.
        w.record(9999, false, &m).unwrap();
        let bytes = w.finish().unwrap();
        let i = info(&bytes[..]).unwrap();
        assert_eq!(i.manifest.writer, "test");
        assert_eq!(i.chunks[&9999].0, 1);
    }

    #[test]
    fn a_manifest_from_an_incompatible_future_is_refused() {
        let mut w = SnapshotWriter::new(Vec::new(), Compression::None).unwrap();
        let m = image::Manifest {
            compat: image::MANIFEST_COMPAT + 1,
            ..Default::default()
        };
        w.record(kind::MANIFEST, true, &m).unwrap();
        let bytes = w.finish().unwrap();
        assert!(matches!(
            info(&bytes[..]),
            Err(SnapshotError::Incompatible(_))
        ));
    }

    #[test]
    fn an_extracted_file_is_held_to_its_bound() {
        let mut w = SnapshotWriter::new(Vec::new(), Compression::None).unwrap();
        let m = image::MachineImage {
            mounts: vec![image::MountImage {
                point: "/".into(),
                fs: 0,
            }],
            ..Default::default()
        };
        w.record(kind::MACHINE, true, &m).unwrap();
        let t = image::FsTree {
            kind: "tmpfs".into(),
            nodes: vec![image::FsNode {
                path: "f".into(),
                kind: "file".into(),
                ino: 2,
                size: 8192,
                ..Default::default()
            }],
            ..Default::default()
        };
        w.record(kind::FS_TREE, true, &t).unwrap();
        let d = image::FileData {
            fs: 0,
            ino: 2,
            offset: 0,
            data: rec::Bytes(vec![7; 8192]),
        };
        w.record(kind::FILE_DATA, true, &d).unwrap();
        let bytes = w.finish().unwrap();
        let file = extract_file_max(&bytes[..], "/f", 8192).unwrap().unwrap();
        assert_eq!(file, vec![7; 8192]);
        let e = extract_file_max(&bytes[..], "/f", 4096).unwrap_err();
        assert!(e.to_string().contains("too large"), "{e}");
    }

    #[test]
    fn under_mount_finds_the_relative_path() {
        assert_eq!(under_mount("/", "/a/b").as_deref(), Some("a/b"));
        assert_eq!(under_mount("/tmp", "/tmp/x").as_deref(), Some("x"));
        assert_eq!(under_mount("/tmp", "/tmpx"), None);
        assert_eq!(under_mount("/tmp", "/tmp").as_deref(), Some(""));
    }
}
