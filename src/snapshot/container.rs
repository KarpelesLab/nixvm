//! The snapshot container: a magic header, then a stream of checked,
//! optionally compressed chunks, ending with an end chunk.
//!
//! ```text
//! file   = MAGIC (16 bytes) version (u32 LE) flags (u32 LE) chunk* end-chunk
//!          (flags: framing features a reader must know; none yet, so 0)
//! chunk  = header (24 bytes) payload (stored_len bytes)
//! header = kind      u32 LE   what the payload is (see `kind`)
//!          flags     u16 LE   bit 0: critical
//!          codec     u8       0 stored, 1 LZ4 block, 2 zstd frame
//!          reserved  u8       0
//!          raw_len   u32 LE   payload length once decoded
//!          stored_len u32 LE  payload length in the file
//!          crc       u32 LE   CRC-32 of the decoded payload
//!          hdr_crc   u32 LE   CRC-32 of the 20 header bytes before it
//! ```
//!
//! Every chunk stands alone: a reader holds one at a time, so neither side
//! ever needs the whole snapshot in memory, and a snapshot can be written to
//! (and read from) any byte stream — a pipe, a socket, another host.
//!
//! Compatibility rules (docs/snapshot.md):
//!
//! * A reader skips a chunk whose kind it doesn't know, unless the chunk is
//!   marked *critical*: then the snapshot holds state it can't restore, and
//!   it refuses rather than restore something else.
//! * The container `version` changes only if this framing does; a reader
//!   refuses a version newer than its own.
//! * The last chunk is [`kind::END`]: a stream that stops before it was
//!   truncated.
//!
//! A snapshot may end with a digest ([`kind::DIGEST`], just before the end
//! chunk): the SHA-256 of every byte before it, from the magic on. A writer
//! that adds one says so in the manifest (the first chunk, so a reader
//! knows before it reads on), and a [`Reader`] then hashes what it reads and
//! refuses a stream whose digest doesn't match or is missing. An older
//! reader skips the chunk (it isn't critical).

use std::io::{self, Read, Write};

use purecrypto::hash::{Digest, Sha256};

use super::image::{DigestImage, Manifest};
use super::rec::{self, Bytes};

/// What a snapshot starts with: `\x89` (not ASCII, not UTF-8), the name, and
/// a newline, so a text-mode transfer that mangles bytes is caught at once.
pub const MAGIC: &[u8; 16] = b"\x89NIXVM-SNAPSHOT\n";

/// The container framing's version (not the state's: each record carries its
/// own). Readers refuse a newer one.
pub const CONTAINER_VERSION: u32 = 1;

/// The largest decoded chunk a reader accepts: a bound on what a corrupt or
/// hostile header can make it allocate. Writers keep chunks far smaller.
pub const MAX_CHUNK: u32 = 64 << 20;

/// Chunk flag: a reader that doesn't know the chunk's kind must refuse the
/// snapshot instead of skipping it.
pub const CRITICAL: u16 = 1;

/// Chunk kinds. Numbers are never reused; new kinds get new numbers.
pub mod kind {
    /// The manifest ([`crate::snapshot::image::Manifest`]): what the snapshot
    /// is of, readable without restoring it. Always the first chunk.
    pub const MANIFEST: u32 = 1;
    /// The machine's kernel state ([`crate::snapshot::image::MachineImage`]).
    pub const MACHINE: u32 = 2;
    /// A run of an address space's pages ([`crate::snapshot::image::PageRun`]).
    pub const PAGES: u32 = 3;
    /// One filesystem's tree ([`crate::snapshot::image::FsTree`]).
    pub const FS_TREE: u32 = 4;
    /// Part of a file's contents ([`crate::snapshot::image::FileData`]).
    pub const FILE_DATA: u32 = 5;
    /// File mappings, shared memory and memory policies of the address
    /// spaces ([`crate::snapshot::image::MemoryImage`]); only when there are
    /// any. After the filesystems, before [`PAGES`].
    pub const MEMORY: u32 = 32;
    /// Pages of a shared-memory object or a mapped file
    /// ([`crate::snapshot::image::ObjPages`]), after [`MEMORY`].
    pub const OBJ_PAGES: u32 = 33;
    /// Pages with the same contents as pages written before
    /// ([`crate::snapshot::image::PageRefs`]), after the [`PAGES`].
    pub const PAGE_REFS: u32 = 34;
    /// Descriptor attributes, unlinked-but-open files, locks and seals
    /// ([`crate::snapshot::image::FilesImage`]); only when there are any.
    /// After [`MEMORY`] and its pages, before [`PAGES`].
    pub const FILES: u32 = 35;
    /// Tasks' timers, `prctl` settings, seccomp, ptrace and debug registers
    /// ([`crate::snapshot::image::TaskStateImage`]): right after the
    /// machine state, when any task has some.
    pub const TASK_STATE: u32 = 6;
    /// Pages of a System V shared-memory segment
    /// ([`crate::snapshot::image::SysvShmPages`]), after [`PAGE_REFS`];
    /// only when there are segments.
    pub const SYSV_SHM_PAGES: u32 = 36;
    /// Namespaces, mount tables beyond one plain table, cgroups
    /// ([`crate::snapshot::image::NsImage`]): after the task state, before
    /// the filesystems; only when the machine has any.
    pub const NAMESPACES: u32 = 40;
    /// Only for a live local update, immediately after the manifest.
    pub const HANDOFF: u32 = 41;
    /// Physical frame offsets for a live update using shared guest RAM.
    pub const FRAME_RUN: u32 = 42;
    /// File page offsets into a shared tmpfs pool for a live local update.
    pub const FILE_SLOTS: u32 = 43;
    /// Display, input and graphics device descriptors.
    pub const GRAPHICS: u32 = 50;
    /// The sound card ([`crate::snapshot::image::SoundImage`]): after
    /// [`GRAPHICS`]; only when the machine has one.
    pub const SOUND: u32 = 51;
    /// The SHA-256 of the stream before it
    /// ([`crate::snapshot::image::DigestImage`]): just before [`END`], when
    /// the manifest says there is one.
    pub const DIGEST: u32 = 7;
    /// The end of the snapshot ([`crate::snapshot::image::End`]).
    pub const END: u32 = 0x7fff_ffff;

    /// Every chunk kind with its name. A new kind goes here too: two kinds
    /// on one number fail to compile.
    pub const ALL: &[(u32, &str)] = &[
        (MANIFEST, "MANIFEST"),
        (MACHINE, "MACHINE"),
        (PAGES, "PAGES"),
        (FS_TREE, "FS_TREE"),
        (FILE_DATA, "FILE_DATA"),
        (TASK_STATE, "TASK_STATE"),
        (MEMORY, "MEMORY"),
        (OBJ_PAGES, "OBJ_PAGES"),
        (PAGE_REFS, "PAGE_REFS"),
        (FILES, "FILES"),
        (SYSV_SHM_PAGES, "SYSV_SHM_PAGES"),
        (NAMESPACES, "NAMESPACES"),
        (HANDOFF, "HANDOFF"),
        (FRAME_RUN, "FRAME_RUN"),
        (FILE_SLOTS, "FILE_SLOTS"),
        (GRAPHICS, "GRAPHICS"),
        (SOUND, "SOUND"),
        (DIGEST, "DIGEST"),
        (END, "END"),
    ];

    const _: () = {
        let mut nums = [0u64; ALL.len()];
        let mut i = 0;
        while i < ALL.len() {
            nums[i] = ALL[i].0 as u64;
            i += 1;
        }
        assert!(
            crate::snapshot::rec::keys_distinct(&nums),
            "two snapshot chunk kinds share a number"
        );
    };
}

/// How a chunk's payload is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Codec {
    /// As is.
    Stored,
    /// One LZ4 block (compcol's, the reference format).
    Lz4,
    /// One zstd frame (RFC 8878).
    Zstd,
}

impl Codec {
    fn id(self) -> u8 {
        match self {
            Self::Stored => 0,
            Self::Lz4 => 1,
            Self::Zstd => 2,
        }
    }
}

/// Whether a [`Writer`] compresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Compression {
    /// Store every chunk as is.
    None,
    /// LZ4 where it makes the chunk smaller: fast enough that a snapshot of a
    /// running machine is not slowed down by it, and good on page data.
    #[default]
    Lz4,
    /// zstd where it makes the chunk smaller: slower to write, smaller (an
    /// archived failure report, a checkpoint kept for long). Each chunk is
    /// one frame, decoded on its own.
    Zstd,
}

/// A running SHA-256 of a stream (its state isn't worth printing).
#[derive(Clone)]
struct Hasher(Sha256);

impl std::fmt::Debug for Hasher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Hasher(sha256)")
    }
}

impl Hasher {
    fn new() -> Self {
        Self(Sha256::new())
    }
    fn update(&mut self, b: &[u8]) {
        self.0.update(b);
    }
    fn finalize(self) -> [u8; 32] {
        self.0.finalize()
    }
}

fn crc32(parts: &[&[u8]]) -> u32 {
    let mut c = compcol::checksum::Crc32::new();
    for p in parts {
        c.update(p);
    }
    c.finalize()
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Writes a snapshot container to a byte stream.
#[derive(Debug)]
pub struct Writer<W: Write> {
    w: W,
    compression: Compression,
    chunks: u64,
    scratch: Vec<u8>,
    /// Everything written so far, hashed, when the stream ends with a
    /// digest.
    digest: Option<Hasher>,
}

impl<W: Write> Writer<W> {
    /// Start a container on `w`: writes the magic and version.
    pub fn new(w: W, compression: Compression) -> io::Result<Self> {
        Self::with_digest(w, compression, false)
    }

    /// [`Writer::new`], and with `digest` the stream's SHA-256 goes in a
    /// [`kind::DIGEST`] chunk before the end ([`Writer::finish`]).
    pub fn with_digest(w: W, compression: Compression, digest: bool) -> io::Result<Self> {
        let mut out = Self {
            w,
            compression,
            chunks: 0,
            scratch: Vec::new(),
            digest: digest.then(Hasher::new),
        };
        let mut head = [0u8; 24];
        head[..16].copy_from_slice(MAGIC);
        head[16..20].copy_from_slice(&CONTAINER_VERSION.to_le_bytes());
        out.put(&head)?;
        Ok(out)
    }

    fn put(&mut self, b: &[u8]) -> io::Result<()> {
        if let Some(h) = self.digest.as_mut() {
            h.update(b);
        }
        self.w.write_all(b)
    }

    /// Write one chunk of `kind` holding `payload` (at most [`MAX_CHUNK`]
    /// bytes), `critical` if a reader that doesn't know the kind must refuse.
    pub fn chunk(&mut self, kind: u32, critical: bool, payload: &[u8]) -> io::Result<()> {
        let raw_len = u32::try_from(payload.len())
            .ok()
            .filter(|&n| n <= MAX_CHUNK)
            .ok_or_else(|| bad("snapshot chunk too large"))?;
        let mut codec = Codec::Stored;
        if payload.len() >= 64 {
            match self.compression {
                Compression::None => {}
                Compression::Lz4 => {
                    compcol::lz4::block::encode_block(payload, &mut self.scratch);
                    if self.scratch.len() < payload.len() {
                        codec = Codec::Lz4;
                    }
                }
                Compression::Zstd => {
                    if let Ok(z) = compcol::vec::compress_to_vec::<compcol::zstd::Zstd>(payload)
                        && z.len() < payload.len()
                    {
                        self.scratch = z;
                        codec = Codec::Zstd;
                    }
                }
            }
        }
        let scratch = std::mem::take(&mut self.scratch);
        let stored: &[u8] = match codec {
            Codec::Lz4 | Codec::Zstd => &scratch,
            Codec::Stored => payload,
        };
        let mut hdr = [0u8; 24];
        hdr[0..4].copy_from_slice(&kind.to_le_bytes());
        let flags = if critical { CRITICAL } else { 0 };
        hdr[4..6].copy_from_slice(&flags.to_le_bytes());
        hdr[6] = codec.id();
        hdr[8..12].copy_from_slice(&raw_len.to_le_bytes());
        hdr[12..16].copy_from_slice(&(stored.len() as u32).to_le_bytes());
        hdr[16..20].copy_from_slice(&crc32(&[payload]).to_le_bytes());
        let hdr_crc = crc32(&[&hdr[..20]]);
        hdr[20..24].copy_from_slice(&hdr_crc.to_le_bytes());
        let r = self.put(&hdr).and_then(|()| self.put(stored));
        self.scratch = scratch;
        r?;
        self.chunks += 1;
        Ok(())
    }

    /// How many chunks have been written.
    #[must_use]
    pub fn chunks(&self) -> u64 {
        self.chunks
    }

    /// End the container with [`kind::END`] (whose payload is `end`) and hand
    /// the stream back, flushed.
    pub fn finish(mut self, end: &[u8]) -> io::Result<W> {
        if let Some(h) = self.digest.take() {
            let d = DigestImage {
                alg: "sha256".into(),
                digest: Bytes(h.finalize().to_vec()),
            };
            self.chunk(kind::DIGEST, false, &rec::to_vec(&d))?;
        }
        self.chunk(kind::END, true, end)?;
        self.w.flush()?;
        Ok(self.w)
    }
}

/// One decoded chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub kind: u32,
    pub critical: bool,
    pub data: Vec<u8>,
}

/// Reads a snapshot container from a byte stream, a chunk at a time.
#[derive(Debug)]
pub struct Reader<R: Read> {
    r: R,
    version: u32,
    ended: bool,
    /// The container's head and the first chunk's bytes, until it's known
    /// whether the stream has a digest to check.
    head: Option<Vec<u8>>,
    /// What's been read so far, hashed, when the manifest says the stream
    /// ends with a digest.
    hasher: Option<Hasher>,
    /// The digest, once checked.
    verified: Option<[u8; 32]>,
}

impl<R: Read> Reader<R> {
    /// Open a container: checks the magic and that the framing's version is
    /// one this reader knows.
    pub fn new(mut r: R) -> io::Result<Self> {
        let mut head = [0u8; 24];
        r.read_exact(&mut head)
            .map_err(|_| bad("not a nixvm snapshot (too short)"))?;
        if &head[..16] != MAGIC {
            return Err(bad("not a nixvm snapshot (bad magic)"));
        }
        let version = u32::from_le_bytes(head[16..20].try_into().unwrap());
        if version == 0 || version > CONTAINER_VERSION {
            return Err(bad(format!(
                "snapshot container version {version} is newer than this nixvm reads ({CONTAINER_VERSION})"
            )));
        }
        // Bits a reader must understand to read the rest; none are defined.
        let flags = u32::from_le_bytes(head[20..24].try_into().unwrap());
        if flags != 0 {
            return Err(bad(format!(
                "snapshot uses container features this nixvm doesn't know ({flags:#x})"
            )));
        }
        Ok(Self {
            r,
            version,
            ended: false,
            head: Some(head.to_vec()),
            hasher: None,
            verified: None,
        })
    }

    /// The stream's SHA-256, once a [`kind::DIGEST`] chunk has been read
    /// and matched what came before it.
    #[must_use]
    pub fn verified_digest(&self) -> Option<[u8; 32]> {
        self.verified
    }

    /// Whether the stream must end with a digest (its manifest says so).
    #[must_use]
    pub fn expects_digest(&self) -> bool {
        self.hasher.is_some() || self.verified.is_some()
    }

    /// The container's framing version.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// The next chunk, decoded and checked; `None` after the end chunk (which
    /// is returned first, like any other). A stream that stops before the end
    /// chunk is an error: the snapshot was truncated.
    pub fn next_chunk(&mut self) -> io::Result<Option<Chunk>> {
        if self.ended {
            return Ok(None);
        }
        let mut hdr = [0u8; 24];
        if let Err(e) = self.r.read_exact(&mut hdr) {
            return Err(if e.kind() == io::ErrorKind::UnexpectedEof {
                bad("snapshot truncated (no end chunk)")
            } else {
                e
            });
        }
        let u32_at = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
        if crc32(&[&hdr[..20]]) != u32_at(20) {
            return Err(bad("snapshot corrupt (chunk header checksum)"));
        }
        let kind = u32_at(0);
        let flags = u16::from_le_bytes([hdr[4], hdr[5]]);
        let codec = hdr[6];
        let (raw_len, stored_len, crc) = (u32_at(8), u32_at(12), u32_at(16));
        if raw_len > MAX_CHUNK || stored_len > MAX_CHUNK {
            return Err(bad("snapshot corrupt (chunk too large)"));
        }
        let mut stored = vec![0u8; stored_len as usize];
        self.r
            .read_exact(&mut stored)
            .map_err(|_| bad("snapshot truncated (in a chunk)"))?;
        // The digest covers what came before its own chunk.
        let before = (kind == kind::DIGEST)
            .then(|| self.hasher.clone().map(Hasher::finalize))
            .flatten();
        if let Some(h) = self.hasher.as_mut() {
            h.update(&hdr);
            h.update(&stored);
        }
        let first = self.head.take();
        let data = match codec {
            0 => stored.clone(),
            1 => {
                let mut out = Vec::with_capacity(raw_len as usize);
                compcol::lz4::block::decode_block(&stored, &mut out, raw_len as usize)
                    .map_err(|e| bad(format!("snapshot corrupt (LZ4: {e:?})")))?;
                out
            }
            2 => compcol::vec::decompress_to_vec_capped::<compcol::zstd::Zstd>(
                &stored,
                u64::from(raw_len),
            )
            .map_err(|e| bad(format!("snapshot corrupt (zstd: {e:?})")))?,
            other => {
                return Err(bad(format!(
                    "snapshot chunk compressed with codec {other}, which this nixvm doesn't know"
                )));
            }
        };
        if data.len() != raw_len as usize || crc32(&[&data]) != crc {
            return Err(bad("snapshot corrupt (chunk checksum)"));
        }
        // The first chunk is the manifest: whether a digest ends the
        // stream, so whether to hash it from the start.
        if let Some(mut head) = first
            && kind == kind::MANIFEST
            && rec::from_slice::<Manifest>(&data).is_ok_and(|m| m.digest)
        {
            let mut h = Hasher::new();
            head.extend_from_slice(&hdr);
            head.extend_from_slice(&stored);
            h.update(&head);
            self.hasher = Some(h);
        }
        if kind == kind::DIGEST && self.expects_digest() {
            let d: DigestImage = rec::from_slice(&data)
                .map_err(|e| bad(format!("snapshot corrupt (digest: {e})")))?;
            if d.alg != "sha256" {
                return Err(bad(format!(
                    "snapshot digest by `{}`, which this nixvm doesn't know",
                    d.alg
                )));
            }
            match before {
                Some(b) if b[..] == d.digest.0[..] => {
                    self.verified = Some(b);
                    self.hasher = None;
                }
                _ => return Err(bad("snapshot corrupt (its SHA-256 digest doesn't match)")),
            }
        }
        if kind == kind::END {
            if self.hasher.is_some() {
                return Err(bad("snapshot corrupt (its digest is missing)"));
            }
            self.ended = true;
        }
        Ok(Some(Chunk {
            kind,
            critical: flags & CRITICAL != 0,
            data,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(compression: Compression, chunks: &[(u32, bool, Vec<u8>)]) -> Vec<u8> {
        let mut w = Writer::new(Vec::new(), compression).unwrap();
        for (k, c, d) in chunks {
            w.chunk(*k, *c, d).unwrap();
        }
        w.finish(b"end").unwrap()
    }

    fn read_all(bytes: &[u8]) -> io::Result<Vec<Chunk>> {
        let mut r = Reader::new(bytes)?;
        let mut out = Vec::new();
        while let Some(c) = r.next_chunk()? {
            out.push(c);
        }
        Ok(out)
    }

    #[test]
    fn chunks_round_trip_stored_and_compressed() {
        let page = vec![7u8; 8192];
        let noise: Vec<u8> = (0..500u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        for comp in [Compression::None, Compression::Lz4, Compression::Zstd] {
            let bytes = write(
                comp,
                &[
                    (kind::MANIFEST, true, b"m".to_vec()),
                    (kind::PAGES, true, page.clone()),
                    (kind::FILE_DATA, false, noise.clone()),
                    (kind::PAGES, true, Vec::new()),
                ],
            );
            if comp != Compression::None {
                assert!(bytes.len() < 8192, "a page of one byte compresses");
            }
            let got = read_all(&bytes).unwrap();
            assert_eq!(got.len(), 5);
            assert_eq!(got[1].data, page);
            assert_eq!(got[2].data, noise);
            assert!(!got[2].critical);
            assert_eq!(got[3].data, Vec::<u8>::new());
            assert_eq!(got[4].kind, kind::END);
            assert_eq!(got[4].data, b"end");
        }
    }

    #[test]
    fn truncation_and_corruption_are_caught() {
        let bytes = write(Compression::Lz4, &[(kind::PAGES, true, vec![1u8; 4096])]);
        // Cut anywhere: an error, never a short snapshot read as whole.
        for cut in [10, 24, 30, 40, bytes.len() - 1] {
            assert!(read_all(&bytes[..cut]).is_err(), "cut at {cut}");
        }
        // Any flipped byte after the magic: an error.
        for at in 16..bytes.len() {
            let mut b = bytes.clone();
            b[at] ^= 0x10;
            assert!(read_all(&b).is_err(), "flipped byte {at}");
        }
        assert!(read_all(b"\x89NIXVM-SNAPSHOX\n\x01\0\0\0\0\0\0\0").is_err());
    }

    #[test]
    fn a_newer_container_version_is_refused() {
        let mut bytes = write(Compression::None, &[]);
        bytes[16] = 2;
        let err = Reader::new(&bytes[..]).unwrap_err();
        assert!(err.to_string().contains("newer"), "{err}");
    }
}
