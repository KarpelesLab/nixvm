//! A flattened root in the image cache: one file, read only as checked.
//!
//! A root is made from an image's layers, which are checked against their
//! digests; the root itself has no digest anyone else knows. So the file
//! that holds it carries its own, and nothing is read from it that doesn't
//! match:
//!
//! ```text
//! image     the squashfs, as long as its superblock says, padded to 4 KiB
//! table     the SHA-256 of each 64 KiB chunk of the image
//! layers    the digests of the layers it was flattened from, bottom first
//! footer    magic, the image's length, the chunk size, the layer count,
//!           the digest of the manifest the root is of, and the SHA-256 of
//!           the footer so far, the table and the layers
//! ```
//!
//! [`open`] reads the footer and the table (a few kilobytes for Alpine, 32
//! bytes per 64 KiB otherwise) and refuses a file that is cut short, is of
//! another manifest, or whose table doesn't match its sum: the cache makes
//! the root again then. [`Verified`] is the file as a block device: a chunk
//! is hashed the first time anything in it is read, so opening a root costs
//! the same whatever its size, and a guest only ever sees bytes that match
//! the table. A chunk that doesn't is made again from the layers
//! ([`Verified::repair_with`]) or fails the read; the damaged file is not
//! used again either way.
//!
//! The table is no defense against someone who can write the cache
//! directory: they can write a table too. It is there for a file damaged by
//! accident (a full disk, a crash, a bad sector, a stray `truncate`), and so
//! that such damage reaches no guest. What keeps a guest from writing one is
//! that it can't reach the cache directory: nothing a guest does is written
//! there, and a host directory shared with a guest that holds the cache
//! ([`Sandbox`](crate::sandbox::Sandbox)'s `/work` and binds) has it
//! read-only. An embedder that mounts host directories by other means keeps
//! the cache out of them itself.

use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use fstool::block::{BlockDevice, FileBackend};

use super::Sha256;

/// What the table hashes the image in.
pub(crate) const CHUNK: u64 = 64 << 10;

const MAGIC: &[u8; 8] = b"nixvmrt\x01";

/// The footer: magic, image length, chunk size, layer count, manifest
/// digest, sum.
const FOOTER: u64 = 8 + 8 + 4 + 4 + 32 + 32;

/// More layers than any image has: a footer saying so is damaged.
const MAX_LAYERS: u32 = 1 << 16;

fn damaged(what: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("the cached root is damaged: {what}"),
    )
}

fn from_fstool(e: fstool::Error) -> io::Error {
    match e {
        fstool::Error::Io(e) => e,
        e => io::Error::other(e.to_string()),
    }
}

/// The footer's first 56 bytes: everything but its sum.
fn footer_head(len: u64, layers: u32, manifest: &[u8; 32]) -> [u8; 56] {
    let mut f = [0u8; 56];
    f[..8].copy_from_slice(MAGIC);
    f[8..16].copy_from_slice(&len.to_le_bytes());
    f[16..20].copy_from_slice(&(CHUNK as u32).to_le_bytes());
    f[20..24].copy_from_slice(&layers.to_le_bytes());
    f[24..56].copy_from_slice(manifest);
    f
}

/// Turn the squashfs image at `path` into a cache entry for the root of
/// `manifest`, flattened from `layers`: append its table and footer.
pub(crate) fn seal(path: &Path, manifest: &[u8; 32], layers: &[[u8; 32]]) -> io::Result<()> {
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .open(path)?;
    let len = f.metadata()?.len();
    let count = u32::try_from(layers.len())
        .ok()
        .filter(|n| *n <= MAX_LAYERS)
        .ok_or_else(|| io::Error::other("too many layers"))?;
    let mut trailer = Vec::with_capacity(len.div_ceil(CHUNK) as usize * 32 + layers.len() * 32);
    let mut chunk = vec![0u8; CHUNK as usize];
    let mut left = len;
    while left > 0 {
        let n = left.min(CHUNK) as usize;
        f.read_exact(&mut chunk[..n])?;
        let mut h = Sha256::new();
        h.update(&chunk[..n]);
        trailer.extend_from_slice(&h.finalize());
        left -= n as u64;
    }
    for l in layers {
        trailer.extend_from_slice(l);
    }
    let head = footer_head(len, count, manifest);
    let mut h = Sha256::new();
    h.update(&head);
    h.update(&trailer);
    trailer.extend_from_slice(&head);
    trailer.extend_from_slice(&h.finalize());
    f.write_all(&trailer)?;
    f.sync_all()
}

/// A cache entry whose footer and table checked out.
pub(crate) struct Sealed {
    file: FileBackend,
    /// The image's length: the file up to the table.
    len: u64,
    /// 32 bytes per chunk.
    table: Vec<u8>,
    /// The layers the root was flattened from, bottom first.
    pub(crate) layers: Vec<[u8; 32]>,
}

/// Open the cache entry at `path` if it is whole and is the root of
/// `manifest`.
///
/// # Errors
/// The file isn't there, or isn't such an entry: cut short, of another
/// manifest, or its table doesn't match its sum.
pub(crate) fn open(path: &Path, manifest: &[u8; 32]) -> io::Result<Sealed> {
    let mut file = FileBackend::open_read_only(path).map_err(from_fstool)?;
    let size = file.total_size();
    if size < FOOTER {
        return Err(damaged("no footer"));
    }
    let mut footer = [0u8; FOOTER as usize];
    file.read_at(size - FOOTER, &mut footer)
        .map_err(from_fstool)?;
    let len = u64::from_le_bytes(footer[8..16].try_into().expect("8 bytes"));
    let chunk = u32::from_le_bytes(footer[16..20].try_into().expect("4 bytes"));
    let count = u32::from_le_bytes(footer[20..24].try_into().expect("4 bytes"));
    if &footer[..8] != MAGIC || u64::from(chunk) != CHUNK || count > MAX_LAYERS {
        return Err(damaged("no footer"));
    }
    if footer[24..56] != manifest[..] {
        return Err(damaged("it is another image's"));
    }
    let table_len = len.div_ceil(CHUNK).checked_mul(32);
    let trailer_len = table_len.and_then(|t| t.checked_add(u64::from(count) * 32));
    let whole = trailer_len
        .and_then(|t| t.checked_add(len))
        .and_then(|t| t.checked_add(FOOTER));
    let (Some(table_len), Some(trailer_len)) = (table_len, trailer_len) else {
        return Err(damaged("its length"));
    };
    if len == 0 || whole != Some(size) {
        return Err(damaged("its length"));
    }
    let mut trailer = vec![0u8; trailer_len as usize];
    file.read_at(len, &mut trailer).map_err(from_fstool)?;
    let mut h = Sha256::new();
    h.update(&footer[..56]);
    h.update(&trailer);
    if h.finalize() != footer[56..] {
        return Err(damaged("its table"));
    }
    let layers = trailer[table_len as usize..].as_chunks::<32>().0.to_vec();
    trailer.truncate(table_len as usize);
    Ok(Sealed {
        file,
        len,
        table: trailer,
        layers,
    })
}

/// Makes the cache entry again, in place (a new file under the same name).
pub(crate) type Repair = Box<dyn FnMut() -> io::Result<()> + Send>;

/// A cache entry as a read-only block device holding the squashfs image
/// alone: a chunk is checked against the table the first time anything in
/// it is read.
pub(crate) struct Verified {
    file: FileBackend,
    path: PathBuf,
    manifest: [u8; 32],
    len: u64,
    table: Vec<u8>,
    /// One bit per chunk: checked.
    seen: Vec<u64>,
    pos: u64,
    /// The chunk last checked.
    buf: Vec<u8>,
    repair: Option<Repair>,
}

impl core::fmt::Debug for Verified {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Verified")
            .field("path", &self.path)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl Verified {
    /// `sealed`, opened from `path` as the root of `manifest`.
    pub(crate) fn new(sealed: Sealed, path: &Path, manifest: [u8; 32]) -> Self {
        let chunks = sealed.table.len() / 32;
        Self {
            file: sealed.file,
            path: path.to_path_buf(),
            manifest,
            len: sealed.len,
            table: sealed.table,
            seen: vec![0; chunks.div_ceil(64)],
            pos: 0,
            buf: Vec::new(),
            repair: None,
        }
    }

    /// Have a chunk that doesn't match the table made again: `repair`
    /// writes the entry anew, and if that is the same image, byte for byte
    /// (the same table), reading carries on from it. It is tried once.
    pub(crate) fn repair_with(mut self, repair: Repair) -> Self {
        self.repair = Some(repair);
        self
    }

    fn is_seen(&self, chunk: u64) -> bool {
        self.seen[(chunk / 64) as usize] & (1 << (chunk % 64)) != 0
    }

    /// Read chunk `c` into `self.buf`; whether it matches the table (and is
    /// marked checked).
    fn load(&mut self, c: u64) -> io::Result<bool> {
        let at = c * CHUNK;
        let n = (self.len - at).min(CHUNK) as usize;
        self.buf.resize(n, 0);
        self.file.read_at(at, &mut self.buf).map_err(from_fstool)?;
        let mut h = Sha256::new();
        h.update(&self.buf);
        let want = &self.table[c as usize * 32..c as usize * 32 + 32];
        if h.finalize() != want {
            return Ok(false);
        }
        self.seen[(c / 64) as usize] |= 1 << (c % 64);
        Ok(true)
    }

    /// Chunk `c`, checked, in `self.buf`.
    fn chunk(&mut self, c: u64) -> io::Result<()> {
        if self.load(c)? {
            return Ok(());
        }
        // Not what was written. Made again from the layers, it is the same
        // image if its table is the same: carry on from the new file.
        let eio = || io::Error::from_raw_os_error(5);
        let Some(mut repair) = self.repair.take() else {
            let _ = std::fs::remove_file(&self.path);
            return Err(eio());
        };
        if repair().is_err() {
            let _ = std::fs::remove_file(&self.path);
            return Err(eio());
        }
        let fresh = open(&self.path, &self.manifest).map_err(|_| eio())?;
        if fresh.len != self.len || fresh.table != self.table {
            // Another build of it (an older nixvm made the damaged one):
            // good for the next run, not under this one's open files.
            return Err(eio());
        }
        // A new file: nothing of it has been checked yet.
        self.file = fresh.file;
        self.seen.fill(0);
        if self.load(c)? { Ok(()) } else { Err(eio()) }
    }

    /// Fill `out` from `at`, every byte from a checked chunk.
    fn read_checked(&mut self, at: u64, out: &mut [u8]) -> io::Result<()> {
        let end = at
            .checked_add(out.len() as u64)
            .filter(|e| *e <= self.len)
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        let mut done = 0;
        while done < out.len() {
            let pos = at + done as u64;
            let c = pos / CHUNK;
            if self.is_seen(c) {
                // Every checked chunk from here on, in one read.
                let mut last = c;
                while (last + 1) * CHUNK < end && self.is_seen(last + 1) {
                    last += 1;
                }
                let n = (end.min((last + 1) * CHUNK) - pos) as usize;
                self.file
                    .read_at(pos, &mut out[done..done + n])
                    .map_err(from_fstool)?;
                done += n;
            } else {
                self.chunk(c)?;
                let from = (pos % CHUNK) as usize;
                let n = (out.len() - done).min(self.buf.len() - from);
                out[done..done + n].copy_from_slice(&self.buf[from..from + n]);
                done += n;
            }
        }
        Ok(())
    }
}

impl Read for Verified {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = (self.len.saturating_sub(self.pos)).min(buf.len() as u64) as usize;
        self.read_checked(self.pos, &mut buf[..n])?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for Verified {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let pos = match to {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
            SeekFrom::End(d) => self.len.checked_add_signed(d),
        };
        self.pos = pos.ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        Ok(self.pos)
    }
}

impl Write for Verified {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::from(io::ErrorKind::PermissionDenied))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl BlockDevice for Verified {
    fn block_size(&self) -> u32 {
        self.file.block_size()
    }

    fn total_size(&self) -> u64 {
        self.len
    }

    fn sync(&mut self) -> fstool::Result<()> {
        Ok(())
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> fstool::Result<()> {
        let len = buf.len() as u64;
        if offset.checked_add(len).is_none_or(|e| e > self.len) {
            return Err(fstool::Error::OutOfBounds {
                offset,
                len,
                size: self.len,
            });
        }
        Ok(self.read_checked(offset, buf)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static N: AtomicUsize = AtomicUsize::new(0);
            let p = std::env::temp_dir().join(format!(
                "nixvm-verified-{tag}-{}-{}",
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

    /// Bytes no two chunks of which are alike.
    fn image(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i ^ (i >> 8) ^ (i >> 16)) as u8).collect()
    }

    const M: [u8; 32] = [7; 32];

    fn entry(dir: &Path, data: &[u8]) -> PathBuf {
        let path = dir.join("root.sqfs");
        std::fs::write(&path, data).unwrap();
        seal(&path, &M, &[[1; 32], [2; 32]]).unwrap();
        path
    }

    fn flip(path: &Path, at: u64) {
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        let mut b = [0u8];
        f.seek(SeekFrom::Start(at)).unwrap();
        f.read_exact(&mut b).unwrap();
        f.seek(SeekFrom::Start(at)).unwrap();
        f.write_all(&[b[0] ^ 0x40]).unwrap();
    }

    #[test]
    fn a_sealed_image_reads_back_and_hides_its_trailer() {
        let dir = TempDir::new("read");
        let data = image(3 * CHUNK as usize + 4096);
        let path = entry(&dir.0, &data);
        let sealed = open(&path, &M).unwrap();
        assert_eq!(sealed.layers, [[1; 32], [2; 32]]);
        let mut dev = Verified::new(sealed, &path, M);
        assert_eq!(dev.total_size(), data.len() as u64);
        // Across chunks, twice (checked, then not again), and to the end.
        let mut got = vec![0u8; 2 * CHUNK as usize];
        for _ in 0..2 {
            dev.read_at(CHUNK - 100, &mut got).unwrap();
            assert_eq!(got, data[CHUNK as usize - 100..][..got.len()]);
        }
        dev.seek(SeekFrom::End(-10)).unwrap();
        let mut tail = Vec::new();
        dev.read_to_end(&mut tail).unwrap();
        assert_eq!(tail, data[data.len() - 10..]);
        // Nothing past the image: not the table.
        assert!(dev.read_at(data.len() as u64 - 1, &mut [0u8; 2]).is_err());
        assert!(dev.write(b"x").is_err());
    }

    #[test]
    fn an_entry_that_is_not_whole_is_refused() {
        let dir = TempDir::new("refuse");
        let data = image(2 * CHUNK as usize + 4096);
        let path = entry(&dir.0, &data);
        let whole = std::fs::read(&path).unwrap();
        assert!(open(&path, &M).is_ok());
        // Another manifest's.
        assert!(open(&path, &[8; 32]).is_err());
        // Cut short, anywhere: in the image, in the table, in the footer.
        for cut in [1, FOOTER as usize, FOOTER as usize + 40, whole.len() - 5] {
            std::fs::write(&path, &whole[..whole.len() - cut]).unwrap();
            assert!(open(&path, &M).is_err(), "cut by {cut}");
        }
        // Longer.
        let mut longer = whole.clone();
        longer.extend_from_slice(&[0; 32]);
        std::fs::write(&path, &longer).unwrap();
        assert!(open(&path, &M).is_err());
        // A bit of the table, of the layers, of the footer.
        for back in [FOOTER + 64 + 5, FOOTER + 3, 85, 76, 70, 66, 50, 9, 1] {
            std::fs::write(&path, &whole).unwrap();
            flip(&path, whole.len() as u64 - back);
            assert!(open(&path, &M).is_err(), "{back} from the end");
        }
        // A plain squashfs, an empty file, none.
        std::fs::write(&path, &data).unwrap();
        assert!(open(&path, &M).is_err());
        std::fs::write(&path, b"").unwrap();
        assert!(open(&path, &M).is_err());
        std::fs::remove_file(&path).unwrap();
        assert!(open(&path, &M).is_err());
    }

    #[test]
    fn a_damaged_chunk_fails_the_read_and_the_entry_goes() {
        let dir = TempDir::new("damage");
        let data = image(3 * CHUNK as usize);
        let path = entry(&dir.0, &data);
        flip(&path, CHUNK + 17);
        // The table is whole: the damage shows when the chunk is read.
        let mut dev = Verified::new(open(&path, &M).unwrap(), &path, M);
        let mut b = [0u8; 16];
        dev.read_at(0, &mut b).unwrap();
        dev.read_at(2 * CHUNK, &mut b).unwrap();
        let e = dev.read_at(CHUNK + 4096, &mut b).unwrap_err();
        assert!(matches!(e, fstool::Error::Io(e) if e.raw_os_error() == Some(5)));
        assert!(!path.exists(), "not for the next run to trust");
    }

    #[test]
    fn a_damaged_chunk_is_made_again_and_read() {
        let dir = TempDir::new("repair");
        let data = image(3 * CHUNK as usize + 100);
        let path = entry(&dir.0, &data);
        flip(&path, 2 * CHUNK + 9);
        let calls = Arc::new(AtomicUsize::new(0));
        let again = {
            let (path, data, calls) = (path.clone(), data.clone(), calls.clone());
            move || {
                calls.fetch_add(1, Ordering::Relaxed);
                let tmp = path.with_extension("new");
                std::fs::write(&tmp, &data)?;
                seal(&tmp, &M, &[[1; 32], [2; 32]])?;
                std::fs::rename(&tmp, &path)
            }
        };
        let mut dev =
            Verified::new(open(&path, &M).unwrap(), &path, M).repair_with(Box::new(again));
        let mut got = vec![0u8; data.len()];
        dev.read_at(0, &mut got).unwrap();
        assert_eq!(got, data);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        // The file is whole again.
        let mut dev = Verified::new(open(&path, &M).unwrap(), &path, M);
        dev.read_at(0, &mut got).unwrap();
        assert_eq!(got, data);

        // The file made again is checked from the start: a part of it that
        // was read before (from the old one) and is damaged now isn't served.
        flip(&path, 2 * CHUNK + 9);
        let damaged_elsewhere = {
            let (path, data) = (path.clone(), data.clone());
            move || {
                let tmp = path.with_extension("new");
                std::fs::write(&tmp, &data)?;
                seal(&tmp, &M, &[[1; 32], [2; 32]])?;
                flip(&tmp, 40);
                std::fs::rename(&tmp, &path)
            }
        };
        let mut dev = Verified::new(open(&path, &M).unwrap(), &path, M)
            .repair_with(Box::new(damaged_elsewhere));
        let mut first = [0u8; 64];
        dev.read_at(0, &mut first).unwrap();
        assert_eq!(first, data[..64]);
        dev.read_at(2 * CHUNK, &mut first).unwrap();
        assert_eq!(first, data[2 * CHUNK as usize..][..64]);
        assert!(
            dev.read_at(0, &mut first).is_err(),
            "damaged in the new file"
        );
        assert!(!path.exists(), "and that one goes too");
        entry(&dir.0, &data);

        // Made again as something else, it isn't read from.
        flip(&path, 5);
        let other = {
            let path = path.clone();
            move || {
                let tmp = path.with_extension("new");
                std::fs::write(&tmp, image(3 * CHUNK as usize + 100).split_off(1))?;
                seal(&tmp, &M, &[])?;
                std::fs::rename(&tmp, &path)
            }
        };
        let mut dev =
            Verified::new(open(&path, &M).unwrap(), &path, M).repair_with(Box::new(other));
        assert!(dev.read_at(0, &mut got).is_err());
        assert!(
            open(&path, &M).is_ok(),
            "the new one stays for the next run"
        );
    }
}
