//! A real on-disk filesystem mounted into the table, backed by the `fstool`
//! crate. Built only with the `fstool` cargo feature.
//!
//! The primary use is the **read-only squashfs root**: many nixvm instances can
//! mount the same immutable image cheaply, layering a per-instance writable
//! upper (RAM tmpfs, or an ext4 image) on top via [`Overlay`](super::Overlay).
//! An in-memory ext4 constructor ([`FsToolMount::format_ram`]) backs the
//! writable-overlay option and the hermetic tests. Native builds can also
//! mount a persistent, growing ext4 volume with [`FsToolMount::open_qcow2`].
//!
//! fstool's open handles borrow the filesystem *and* the device for their
//! lifetime, so every [`MountFs`] operation opens, does the I/O, and drops the
//! handle within the call.
//!
//! ## Error mapping
//!
//! fstool's [`fstool::Error`] is coarser than POSIX errno: in particular
//! `Error::InvalidArgument` covers "no such path component", "wrong entry
//! type" (e.g. reading a directory as a file), and genuine bad arguments all
//! at once — the crate has no dedicated not-found variant. `to_io` maps it
//! to `ENOENT` (the dominant case for a path-based lookup), and the read
//! paths ([`FsToolMount::read_at`], [`FsToolMount::readdir`],
//! [`FsToolMount::readlink`]) run one extra `getattr` on failure to
//! disambiguate the POSIX-significant cases (`EISDIR`, `ENOTDIR`, `EINVAL`)
//! from a plain miss — see `FsToolMount::classify`.

use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use fstool::block::{BlockDevice, FileBackend, MemoryBackend};
use fstool::fs::{EntryKind, FileMeta, FileSource, Filesystem, OpenFlags, ext, squashfs};
use fstool::repack;

use super::{Attrs, DirEntry, MountFs, NodeKind, SetTime, Time};

#[cfg(not(target_arch = "wasm32"))]
mod qcow2;

// A file-backed ext4 needs the concrete driver to settle/restart its
// external journal at a snapshot boundary.
trait Driver: Filesystem + Send {
    #[cfg(not(target_arch = "wasm32"))]
    fn ext4(&mut self) -> Option<&mut ext::Ext> {
        None
    }
}

impl Driver for squashfs::Squashfs {}
impl Driver for ext::Ext {
    #[cfg(not(target_arch = "wasm32"))]
    fn ext4(&mut self) -> Option<&mut ext::Ext> {
        Some(self)
    }
}

/// A mounted real filesystem: an fstool [`Filesystem`] over a block device.
pub struct FsToolMount {
    fs: Box<dyn Driver>,
    dev: Box<dyn BlockDevice + Send>,
    read_only: bool,
    /// The VM's disk the image is (see [`super::blockdev`]), once mounted.
    disk: Option<u64>,
    /// What it was made from, for a snapshot to record it by
    /// ([`FsToolMount::with_origin`]); `None`: it can't be.
    origin: Option<super::FsSource>,
    #[cfg(not(target_arch = "wasm32"))]
    qcow: Option<Box<qcow2::Session>>,
    /// The file last stamped by a write, and the second it was stamped
    /// with: a run of writes to one file within a second stamps it once
    /// (the image holds whole seconds). Forgotten by anything else that
    /// changes the image.
    stamped: Option<(String, u32)>,
}

impl std::fmt::Debug for FsToolMount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FsToolMount(read_only={})", self.read_only)
    }
}

/// Map an fstool crate error to the nearest POSIX errno. `Io` passes the
/// underlying [`io::Error`] through unchanged (preserving its kind/raw errno);
/// every other variant is a fstool-level condition with no `io::Error`
/// behind it, so we pick the closest sane errno rather than propagating the
/// message as an opaque `Other` error (which previously hid corruption,
/// unsupported-feature, and not-found cases behind one undifferentiated
/// kind).
fn to_io(e: fstool::Error) -> io::Error {
    match e {
        fstool::Error::Io(e) => e,
        // The crate's catch-all for "path didn't resolve" as well as some
        // genuine bad-argument cases; ENOENT is the correct call for the
        // former and a defensible default for the latter (callers that care
        // about the EISDIR/ENOTDIR/EINVAL distinction use `classify` first).
        fstool::Error::InvalidArgument(ref msg) if no_space(msg) => enospc(),
        fstool::Error::InvalidArgument(_) => enoent(),
        // The format lacks a feature this build of fstool implements.
        fstool::Error::Unsupported(_) => enosys(),
        // Attempted mutation of a write-once (SquashFS/ISO) or streaming
        // (tar) format. `FsToolMount` already gates every mutator on
        // `self.read_only` before reaching fstool, so this is a defensive
        // fallback rather than the common path.
        fstool::Error::Streaming { .. } | fstool::Error::Immutable { .. } => erofs(),
        // `InvalidImage` (on-disk structure failed validation) and `OutOfBounds`
        // (a read/write reached past the device's logical extent) both mean the
        // image itself can't be trusted for this operation. The enum is
        // `#[non_exhaustive]`, so any failure we don't recognize lands here too.
        _ => eio(),
    }
}

/// fstool paths are absolute; the mount table hands us relative paths.
fn abs(rel: &str) -> String {
    if rel.is_empty() {
        "/".to_string()
    } else {
        format!("/{rel}")
    }
}

/// Now, as an image's inode holds a time: whole seconds (fstool stores no
/// nanosecond part).
fn now_secs() -> u32 {
    u32::try_from(crate::clock::now_unix().as_secs()).unwrap_or(u32::MAX)
}

/// A new node's metadata: its mode, and now for its three times.
fn new_meta(mode: u32) -> FileMeta {
    let now = now_secs();
    FileMeta {
        mtime: now,
        atime: now,
        ctime: now,
        ..FileMeta::with_mode(mode as u16)
    }
}

/// The directory `rel` is a name in.
fn parent_of(rel: &str) -> &str {
    rel.rsplit_once('/').map_or("", |(dir, _)| dir)
}

/// Stamp `rel` as changed now: its status-change time, and with `modified`
/// (its contents, or a directory's names) its modification time. The
/// change itself is made: a stamp the image refuses is not its failure.
fn stamp(fs: &mut dyn Driver, dev: &mut dyn BlockDevice, rel: &str, modified: bool) {
    let now = now_secs();
    let attrs = fstool::fs::SetAttrs {
        mtime: modified.then_some(now),
        ctime: Some(now),
        ..Default::default()
    };
    let _ = fs.set_attrs(dev, Path::new(&abs(rel)), attrs);
}

fn map_kind(k: EntryKind) -> NodeKind {
    match k {
        EntryKind::Dir => NodeKind::Dir,
        EntryKind::Symlink => NodeKind::Symlink,
        EntryKind::Char => NodeKind::CharDevice,
        EntryKind::Block => NodeKind::BlockDevice,
        EntryKind::Fifo => NodeKind::Fifo,
        EntryKind::Socket => NodeKind::Socket,
        // `Regular` and the catch-all `Unknown` (a type fstool couldn't
        // classify) both fold to a plain file — matching fstool's own
        // `FileAttrs::defaults_for` fallback for kinds it can't otherwise
        // describe.
        EntryKind::Regular | EntryKind::Unknown => NodeKind::File,
    }
}

// Unix `S_IFMT` type bits. fstool's `FileAttrs::mode` is permission-only —
// every backend (ext, squashfs) masks it to `0o7777` before returning it —
// so `Attrs::mode`, which per the sibling backends' convention carries both
// the type *and* permission bits, has to have the type bits OR'd in here.
const S_IFIFO: u32 = 0o010_000;
const S_IFCHR: u32 = 0o020_000;
const S_IFDIR: u32 = 0o040_000;
const S_IFBLK: u32 = 0o060_000;
const S_IFREG: u32 = 0o100_000;
const S_IFLNK: u32 = 0o120_000;
const S_IFSOCK: u32 = 0o140_000;

/// The `S_IFMT` bits for a [`NodeKind`] — see the module-level note on why
/// these have to be reattached to fstool's (permission-only) mode.
const fn type_bits(kind: NodeKind) -> u32 {
    match kind {
        NodeKind::File => S_IFREG,
        NodeKind::Dir => S_IFDIR,
        NodeKind::Symlink => S_IFLNK,
        NodeKind::CharDevice => S_IFCHR,
        NodeKind::BlockDevice => S_IFBLK,
        NodeKind::Fifo => S_IFIFO,
        NodeKind::Socket => S_IFSOCK,
    }
}

/// The node type an [`FsToolMount`] call site expects at a path, used by
/// `FsToolMount::classify` to turn an ambiguous fstool error into the
/// POSIX-correct errno.
#[derive(Clone, Copy)]
enum WantKind {
    /// The call needs a directory (`readdir`): a real entry of any other
    /// kind is `ENOTDIR`.
    Dir,
    /// The call needs a non-directory (`read_at`/`open_file_ro`): a real
    /// directory is `EISDIR`.
    NotDir,
    /// The call needs a symlink (`readlink`): a real entry of any other
    /// kind is `EINVAL`.
    Symlink,
}

impl FsToolMount {
    /// Open a **squashfs** image read-only — the shared, immutable guest root.
    ///
    /// # Errors
    /// I/O error opening the file, or an fstool error parsing the image.
    pub fn open_squashfs(path: &Path) -> io::Result<Self> {
        let mut dev = FileBackend::open_read_only(path).map_err(to_io)?;
        let fs = squashfs::Squashfs::open(&mut dev).map_err(to_io)?;
        Ok(Self {
            fs: Box::new(fs),
            dev: Box::new(dev),
            read_only: true,
            disk: None,
            #[cfg(not(target_arch = "wasm32"))]
            qcow: None,
            origin: image_file("squashfs", path, None),
            stamped: None,
        })
    }

    /// Say what this filesystem was made from, for a snapshot to record it
    /// by and a restore to make it again from ([`super::SnapRef::Source`]):
    /// an image file opened is recorded by itself already; one built in
    /// memory (from an OCI image's layers, say) is recorded only when its
    /// maker says what it is.
    #[must_use]
    pub fn with_origin(mut self, origin: super::FsSource) -> Self {
        self.origin = Some(origin);
        self
    }

    /// Have a snapshot record this read-only image held in memory
    /// ([`FsToolMount::from_tar`], [`FsToolMount::open_squashfs_bytes`]) by
    /// its content — its length and the SHA-256 of its bytes, read here —
    /// so that a machine on it can be saved, and restored on the same image
    /// made again and given to the restore
    /// ([`RestoreOptions::image`](crate::kernel::RestoreOptions::image)).
    /// Without this (or [`FsToolMount::with_origin`]) nothing says what such
    /// an image is, and a snapshot of a machine on it is refused.
    ///
    /// # Errors
    /// Reading the image; one that isn't a read-only squashfs.
    pub fn by_content(mut self) -> io::Result<Self> {
        if !self.read_only {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        // A squashfs says how long it is (`bytes_used`); the device it was
        // written to is longer.
        let mut head = [0u8; 48];
        self.dev.read_at(0, &mut head).map_err(to_io)?;
        if &head[..4] != b"hsqs" {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let size = u64::from_le_bytes(head[40..48].try_into().unwrap()).min(self.dev.total_size());
        let mut h = crate::image::Sha256::new();
        let mut buf = vec![0u8; 256 << 10];
        let mut at = 0;
        while at < size {
            let n = (size - at).min(buf.len() as u64) as usize;
            self.dev.read_at(at, &mut buf[..n]).map_err(to_io)?;
            h.update(&buf[..n]);
            at += n as u64;
        }
        self.origin = Some(super::FsSource::Memory {
            format: "squashfs",
            size,
            digest: crate::image::hex(&h.finalize()),
        });
        Ok(self)
    }

    /// [`FsToolMount::open_squashfs`], recording the digest of the whole
    /// file (`sha256` hex) as known (an image cache's file is named by it),
    /// so a restore can check all of it.
    ///
    /// # Errors
    /// As [`FsToolMount::open_squashfs`].
    pub fn open_squashfs_with_digest(path: &Path, sha256: &str) -> io::Result<Self> {
        let mut fs = Self::open_squashfs(path)?;
        fs.origin = image_file("squashfs", path, Some(sha256.to_string()));
        Ok(fs)
    }

    /// Open a **squashfs** image held entirely in memory, read-only. The image
    /// is copied into an in-memory block device — no filesystem required, so
    /// this works on wasm32.
    ///
    /// # Errors
    /// fstool error parsing the image.
    pub fn open_squashfs_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut mem = MemoryBackend::new(bytes.len() as u64);
        io::Write::write_all(&mut mem, bytes)?;
        let mut dev: Box<dyn BlockDevice + Send> = Box::new(mem);
        let fs = squashfs::Squashfs::open(&mut *dev).map_err(to_io)?;
        Ok(Self {
            fs: Box::new(fs),
            dev,
            read_only: true,
            disk: None,
            #[cfg(not(target_arch = "wasm32"))]
            qcow: None,
            origin: None,
            stamped: None,
        })
    }

    /// Open a **squashfs** read-only from a block device of the crate's own:
    /// the image cache's, which checks what it reads
    /// (`crate::image::verified`).
    ///
    /// # Errors
    /// fstool error parsing the image.
    #[cfg(all(feature = "oci", feature = "fetch", not(target_arch = "wasm32")))]
    pub(crate) fn open_squashfs_dev(mut dev: Box<dyn BlockDevice + Send>) -> io::Result<Self> {
        let fs = squashfs::Squashfs::open(&mut *dev).map_err(to_io)?;
        Ok(Self {
            fs: Box::new(fs),
            dev,
            read_only: true,
            disk: None,
            qcow: None,
            origin: None,
            stamped: None,
        })
    }

    /// Build a **squashfs** in memory from an (uncompressed) tar archive and
    /// open it read-only — the browser demo's "unpack a rootfs image on demand"
    /// path. The tar is streamed straight into a squashfs writer over an
    /// in-memory block device (no temp files, no filesystem), then re-opened
    /// for reading. Used as the read-only lower of a copy-on-write overlay.
    ///
    /// # Errors
    /// fstool error building or re-opening the squashfs.
    pub fn from_tar(tar: &[u8]) -> io::Result<Self> {
        // A squashfs of a tar is smaller than the tar's uncompressed content;
        // size the device at the tar length plus slack for metadata.
        let cap = tar.len() as u64 + (8 << 20);
        let mut dev: Box<dyn BlockDevice + Send> = Box::new(MemoryBackend::new(cap));
        let opts = squashfs::FormatOpts::default();
        let mut writer = squashfs::Squashfs::format(&mut *dev, &opts).map_err(to_io)?;
        {
            let mut sink = repack::FsSink::new(&mut writer, &mut *dev).lossy();
            let mut stream = fstool::fs::tar::stream::TarArchiveStream::new(io::Cursor::new(tar));
            repack::walk_stream(&mut stream, &mut sink).map_err(to_io)?;
        }
        Filesystem::flush(&mut writer, &mut *dev).map_err(to_io)?;
        drop(writer);
        let fs = squashfs::Squashfs::open(&mut *dev).map_err(to_io)?;
        Ok(Self {
            fs: Box::new(fs),
            dev,
            read_only: true,
            disk: None,
            #[cfg(not(target_arch = "wasm32"))]
            qcow: None,
            origin: None,
            stamped: None,
        })
    }

    /// Write a **squashfs** file at `path` from an (uncompressed) tar archive
    /// — what [`FsToolMount::from_tar`] builds in memory, on disk instead, so
    /// that [`FsToolMount::open_squashfs`] serves it from the file. The file
    /// is created sparse, written through, and cut to the image's length.
    ///
    /// # Errors
    /// I/O error on the file, or an fstool error building the squashfs.
    pub fn write_squashfs(tar: &[u8], path: &Path) -> io::Result<()> {
        let cap = tar.len() as u64 + (8 << 20);
        {
            let mut dev = FileBackend::create(path, cap).map_err(to_io)?;
            let opts = squashfs::FormatOpts::default();
            let mut writer = squashfs::Squashfs::format(&mut dev, &opts).map_err(to_io)?;
            {
                let mut sink = repack::FsSink::new(&mut writer, &mut dev).lossy();
                let mut stream =
                    fstool::fs::tar::stream::TarArchiveStream::new(io::Cursor::new(tar));
                repack::walk_stream(&mut stream, &mut sink).map_err(to_io)?;
            }
            Filesystem::flush(&mut writer, &mut dev).map_err(to_io)?;
        }
        // The superblock's `bytes_used` is the image's length; squashfs pads
        // the file to 4 KiB.
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
        let mut sb = [0u8; 48];
        io::Read::read_exact(&mut f, &mut sb)?;
        let used = u64::from_le_bytes(sb[40..48].try_into().expect("8 bytes"));
        if used == 0 || used > cap {
            return Err(io::Error::other("the squashfs writer left no image"));
        }
        f.set_len(used.div_ceil(4096) * 4096)?;
        f.sync_all()
    }

    /// Format a fresh writable **ext4** filesystem in RAM (`size` bytes, min
    /// 4 MiB) — the writable-overlay-as-ext option and the test fixture.
    ///
    /// # Errors
    /// fstool error formatting the filesystem.
    pub fn format_ram(size: u64) -> io::Result<Self> {
        let size = size.max(4 << 20);
        let mut dev = MemoryBackend::new(size);
        let block_size = 4096u32;
        let blocks_count = (size / u64::from(block_size)).max(64) as u32;
        // `FormatOpts` is `#[non_exhaustive]`, so it can't be built with a
        // struct expression, even with `..Default::default()`.
        let mut opts = ext::FormatOpts::default();
        opts.kind = ext::FsKind::Ext4;
        opts.block_size = block_size;
        opts.blocks_count = blocks_count;
        opts.inodes_count = (blocks_count / 4).max(16);
        let fs = ext::Ext::format_with(&mut dev, &opts).map_err(to_io)?;
        Ok(Self {
            fs: Box::new(fs),
            dev: Box::new(dev),
            read_only: false,
            disk: None,
            #[cfg(not(target_arch = "wasm32"))]
            qcow: None,
            origin: None,
            stamped: None,
        })
    }

    fn check_new_name(&mut self, rel: &str) -> io::Result<()> {
        if self.read_only {
            return Err(erofs());
        }
        // fstool's tree-building API accepts duplicate directory entries.
        // Reject an existing name before allocating another inode.
        if self.stat(rel).is_some() {
            return Err(io::Error::from_raw_os_error(17));
        }
        Ok(())
    }

    /// Change `rel`'s attributes, which is a change of the node: its
    /// status-change time is now.
    fn update_attrs(&mut self, rel: &str, attrs: fstool::fs::SetAttrs) -> io::Result<()> {
        if self.read_only {
            return Err(erofs());
        }
        self.stamped = None;
        let attrs = fstool::fs::SetAttrs {
            ctime: Some(now_secs()),
            ..attrs
        };
        self.fs
            .set_attrs(&mut *self.dev, Path::new(&abs(rel)), attrs)
            .map_err(to_io)
    }

    /// Disambiguate a failed operation at `abs_path` into a POSIX-correct
    /// errno: an extra `getattr` tells us whether the path actually exists
    /// and, if so, what kind of node it is, so a real directory read as a
    /// file comes back `EISDIR` (not `ENOENT`) and so on. When the extra
    /// `getattr` also fails, `path` genuinely doesn't resolve (or the image
    /// is unreadable), and the generic `to_io` mapping of the original
    /// error applies.
    fn classify(&mut self, abs_path: &str, want: WantKind, err: fstool::Error) -> io::Error {
        let Ok(a) = self.fs.getattr(&mut *self.dev, Path::new(abs_path)) else {
            return to_io(err);
        };
        match (want, a.kind == EntryKind::Dir, a.kind == EntryKind::Symlink) {
            (WantKind::Dir, true, _)
            | (WantKind::NotDir, false, _)
            | (WantKind::Symlink, _, true) => to_io(err),
            (WantKind::Dir, false, _) => enotdir(),
            (WantKind::NotDir, true, _) => eisdir(),
            (WantKind::Symlink, _, false) => einval(),
        }
    }
}

fn no_space(msg: &str) -> bool {
    msg.contains("no free data blocks") || msg.contains("out of inodes")
}

fn enospc() -> io::Error {
    io::Error::from_raw_os_error(28)
}

fn erofs() -> io::Error {
    io::Error::from_raw_os_error(30) // EROFS
}
fn enoent() -> io::Error {
    io::Error::from_raw_os_error(2) // ENOENT
}
fn eio() -> io::Error {
    io::Error::from_raw_os_error(5) // EIO
}
fn enosys() -> io::Error {
    io::Error::from_raw_os_error(38) // ENOSYS
}
fn eisdir() -> io::Error {
    io::Error::from_raw_os_error(21) // EISDIR
}
fn enotdir() -> io::Error {
    io::Error::from_raw_os_error(20) // ENOTDIR
}
fn einval() -> io::Error {
    io::Error::from_raw_os_error(22) // EINVAL
}

/// An image file at `path` as a snapshot records it: its size, time and the
/// digest of its ends, taken as it's opened (what the filesystem serves).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn image_file(
    format: &'static str,
    path: &Path,
    digest: Option<String>,
) -> Option<super::FsSource> {
    let m = std::fs::metadata(path).ok()?;
    let mtime_ns = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX));
    Some(super::FsSource::ImageFile {
        format,
        path: std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
        size: m.len(),
        mtime_ns,
        head: super::head_digest(path).ok()?,
        digest,
    })
}

#[cfg(target_arch = "wasm32")]
fn image_file(_: &'static str, _: &Path, _: Option<String>) -> Option<super::FsSource> {
    None
}

impl MountFs for FsToolMount {
    fn fs_type(&self) -> &'static str {
        if self.read_only { "squashfs" } else { "ext4" }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn as_qcow2_mut(&mut self) -> Option<&mut Self> {
        self.qcow.as_ref()?;
        Some(self)
    }

    /// By what it was made from ([`FsToolMount::with_origin`]), if it's
    /// read-only and that is known.
    fn snapshot_ref(&self) -> Option<super::SnapRef<'_>> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.qcow.is_some() {
            return Some(super::SnapRef::Qcow2 { lower: None });
        }
        self.origin
            .clone()
            .filter(|_| self.read_only)
            .map(super::SnapRef::Source)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn attach_disk_quota(&mut self, quota: &std::sync::Arc<crate::limits::Quota>) {
        if let Some(qcow) = &mut self.qcow {
            qcow.set_quota(quota);
        }
    }

    fn attach_disks(&mut self, disks: &super::blockdev::SharedDisks) {
        if self.disk.is_none() {
            let bytes = self.dev.total_size();
            let dev = disks.lock().unwrap().add(bytes, self.read_only);
            self.disk = Some(dev);
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(qcow) = &self.qcow {
                qcow.attach(disks, dev);
            }
        }
    }

    fn own_dev(&self) -> Option<u64> {
        self.disk
    }

    fn read_only(&self) -> bool {
        self.read_only
    }

    // Image filesystems (squashfs/ext4) support xattrs, but their stored
    // attributes are not surfaced through fstool's read path: report every
    // attribute as absent (ENODATA, not EOPNOTSUPP — the filesystem *has*
    // xattr support, so `getfattr`/`tar --xattrs` see "none set"), and refuse
    // updates the way the mount would (EROFS when read-only).
    fn getxattr(&mut self, rel: &str, _name: &str) -> io::Result<Vec<u8>> {
        if self.stat(rel).is_none() {
            return Err(enoent());
        }
        Err(io::Error::from_raw_os_error(61)) // ENODATA
    }

    fn setxattr(&mut self, _rel: &str, _name: &str, _value: &[u8]) -> io::Result<()> {
        Err(if self.read_only {
            erofs()
        } else {
            io::Error::from_raw_os_error(95) // EOPNOTSUPP
        })
    }

    fn removexattr(&mut self, rel: &str, name: &str) -> io::Result<()> {
        self.setxattr(rel, name, &[])
    }

    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        let a = self.fs.getattr(&mut *self.dev, Path::new(&abs(rel))).ok()?;
        let kind = map_kind(a.kind);
        Some(Attrs {
            kind,
            size: a.size,
            // fstool's `mode` is permission-only (see the module doc); OR in
            // the type bits so guest `stat()` sees a complete `st_mode`.
            mode: type_bits(kind) | (u32::from(a.mode) & 0o7_777),
            uid: a.uid,
            gid: a.gid,
            // fstool gives whole seconds for the three times, and neither a
            // birth time nor inode flags (ext4 has both on disk; squashfs
            // has only the modification time, which it gives for all three).
            atime: Time::secs(i64::from(a.atime)),
            mtime: Time::secs(i64::from(a.mtime)),
            ctime: Time::secs(i64::from(a.ctime)),
            btime: None,
            flags: 0,
            keeps_flags: false,
            bsd_flags: 0,
            inode: u64::from(a.inode),
            nlink: a.nlink,
            rdev: u64::from(a.rdev),
            dev: 0,
            blocks: Some(a.blocks),
        })
    }

    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        let path = abs(rel);
        // The `Ok` arm returns eagerly so the open handle (which borrows
        // `self.fs`/`self.dev` for its lifetime) never needs to outlive this
        // match — only an owned `fstool::Error` does, letting the `Err` arm
        // call back into `self.classify` below without a borrow conflict.
        let open_err = match self.fs.open_file_ro(&mut *self.dev, Path::new(&path)) {
            Ok(mut h) => {
                // The handle clamps an out-of-range seek to `len()` (verified
                // against both backends), so a read at/past EOF falls
                // straight through to `Ok(0)` — no separate EOF check needed.
                h.seek(SeekFrom::Start(off))?;
                return h.read(buf);
            }
            Err(e) => e,
        };
        Err(self.classify(&path, WantKind::NotDir, open_err))
    }

    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        let path = abs(rel);
        let entries = match self.fs.list(&mut *self.dev, Path::new(&path)) {
            Ok(e) => e,
            Err(e) => return Err(self.classify(&path, WantKind::Dir, e)),
        };
        // An ext directory holds its own `.` and `..`, and fstool lists what
        // the directory holds; the kernel adds the two to every listing
        // itself, and an overlay takes any name here for a child.
        Ok(entries
            .into_iter()
            .filter(|e| e.name != "." && e.name != "..")
            .map(|e| DirEntry {
                name: e.name,
                kind: map_kind(e.kind),
                inode: u64::from(e.inode),
            })
            .collect())
    }

    fn write_at(&mut self, rel: &str, off: u64, buf: &[u8]) -> io::Result<usize> {
        if self.read_only {
            return Err(erofs());
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _charge = self
            .qcow
            .as_mut()
            .map(|q| q.charge(buf.len() as u64))
            .transpose()?;
        let mut h = self
            .fs
            .open_file_rw(
                &mut *self.dev,
                Path::new(&abs(rel)),
                OpenFlags {
                    create: false,
                    truncate: false,
                    append: false,
                },
                None,
            )
            .map_err(to_io)?;
        h.seek(SeekFrom::Start(off))?;
        let written = h.write(buf).map_err(|err| {
            if no_space(&err.to_string()) {
                enospc()
            } else {
                err
            }
        })?;
        // A handle can still owe the inode its new length. Report this
        // error to the guest instead of leaving it to a best-effort Drop.
        h.flush()?;
        drop(h);
        // Modified now: once a second for a run of writes to one file.
        let now = now_secs();
        if !matches!(&self.stamped, Some((path, at)) if *at == now && path == rel) {
            stamp(&mut *self.fs, &mut *self.dev, rel, true);
            self.stamped = Some((rel.to_string(), now));
        }
        Ok(written)
    }

    fn create(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.check_new_name(rel)?;
        #[cfg(not(target_arch = "wasm32"))]
        let _charge = self.qcow.as_mut().map(|q| q.charge(4096)).transpose()?;
        self.fs
            .create_file(
                &mut *self.dev,
                Path::new(&abs(rel)),
                FileSource::Zero(0),
                new_meta(mode),
            )
            .map_err(to_io)?;
        self.stamped = None;
        stamp(&mut *self.fs, &mut *self.dev, parent_of(rel), true);
        Ok(())
    }

    fn mkdir(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.check_new_name(rel)?;
        #[cfg(not(target_arch = "wasm32"))]
        let _charge = self.qcow.as_mut().map(|q| q.charge(4096)).transpose()?;
        self.fs
            .create_dir(&mut *self.dev, Path::new(&abs(rel)), new_meta(mode))
            .map_err(to_io)?;
        self.stamped = None;
        stamp(&mut *self.fs, &mut *self.dev, parent_of(rel), true);
        Ok(())
    }

    fn unlink(&mut self, rel: &str) -> io::Result<()> {
        if self.read_only {
            return Err(erofs());
        }
        self.fs
            .remove(&mut *self.dev, Path::new(&abs(rel)))
            .map_err(to_io)?;
        self.stamped = None;
        stamp(&mut *self.fs, &mut *self.dev, parent_of(rel), true);
        Ok(())
    }

    fn rmdir(&mut self, rel: &str) -> io::Result<()> {
        self.unlink(rel)
    }

    fn truncate(&mut self, rel: &str, len: u64) -> io::Result<()> {
        if self.read_only {
            return Err(erofs());
        }
        self.fs
            .truncate(&mut *self.dev, Path::new(&abs(rel)), len)
            .map_err(to_io)?;
        self.stamped = None;
        stamp(&mut *self.fs, &mut *self.dev, rel, true);
        Ok(())
    }

    fn readlink(&mut self, rel: &str) -> io::Result<String> {
        let path = abs(rel);
        let target = match self.fs.read_symlink(&mut *self.dev, Path::new(&path)) {
            Ok(t) => t,
            Err(e) => return Err(self.classify(&path, WantKind::Symlink, e)),
        };
        Ok(target.to_string_lossy().into_owned())
    }

    fn set_mode(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.update_attrs(
            rel,
            fstool::fs::SetAttrs {
                mode: Some((mode & 0o7777) as u16),
                ..Default::default()
            },
        )
    }

    fn set_owner(&mut self, rel: &str, uid: Option<u32>, gid: Option<u32>) -> io::Result<()> {
        self.update_attrs(
            rel,
            fstool::fs::SetAttrs {
                uid,
                gid,
                ..Default::default()
            },
        )
    }

    /// The seconds are kept; an image has no room for the nanoseconds
    /// (fstool stores none), nor for a time before 1970 or past 2106.
    fn set_times(&mut self, rel: &str, atime: SetTime, mtime: SetTime) -> io::Result<()> {
        let now = now_secs();
        let secs = |t| match t {
            SetTime::Omit => None,
            SetTime::Now => Some(now),
            SetTime::Set { sec, .. } => Some(sec.clamp(0, i64::from(u32::MAX)) as u32),
        };
        self.update_attrs(
            rel,
            fstool::fs::SetAttrs {
                atime: secs(atime),
                mtime: secs(mtime),
                ..Default::default()
            },
        )
    }

    fn link(&mut self, old_rel: &str, new_rel: &str) -> io::Result<()> {
        self.check_new_name(new_rel)?;
        #[cfg(not(target_arch = "wasm32"))]
        let _charge = self.qcow.as_mut().map(|q| q.charge(4096)).transpose()?;
        self.fs
            .hardlink(
                &mut *self.dev,
                Path::new(&abs(old_rel)),
                Path::new(&abs(new_rel)),
            )
            .map_err(to_io)?;
        // One more link to the file, one more name in the directory.
        stamp(&mut *self.fs, &mut *self.dev, old_rel, false);
        self.stamped = None;
        stamp(&mut *self.fs, &mut *self.dev, parent_of(new_rel), true);
        Ok(())
    }

    fn symlink(&mut self, target: &str, linkpath: &str) -> io::Result<()> {
        self.check_new_name(linkpath)?;
        #[cfg(not(target_arch = "wasm32"))]
        let _charge = self.qcow.as_mut().map(|q| q.charge(4096)).transpose()?;
        self.fs
            .create_symlink(
                &mut *self.dev,
                Path::new(&abs(linkpath)),
                Path::new(target),
                new_meta(0o777),
            )
            .map_err(to_io)?;
        self.stamped = None;
        stamp(&mut *self.fs, &mut *self.dev, parent_of(linkpath), true);
        Ok(())
    }

    fn rename(&mut self, from: &str, to: &str) -> io::Result<()> {
        if self.read_only {
            return Err(erofs());
        }
        self.fs
            .rename(&mut *self.dev, Path::new(&abs(from)), Path::new(&abs(to)))
            .map_err(to_io)?;
        // The node moved, a name left one directory and came to another.
        stamp(&mut *self.fs, &mut *self.dev, to, false);
        self.stamped = None;
        stamp(&mut *self.fs, &mut *self.dev, parent_of(from), true);
        if parent_of(from) != parent_of(to) {
            self.stamped = None;
            stamp(&mut *self.fs, &mut *self.dev, parent_of(to), true);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    //! `FsToolMount::format_ram` builds a real in-memory ext4 filesystem
    //! through fstool's own writer, so the tests below exercise the actual
    //! `fstool` read/write/getattr/list/symlink code paths end-to-end — no
    //! fabricated image bytes.
    //!
    //! There's no squashfs-specific test here: fstool has no in-memory
    //! squashfs *writer* (it's write-once, built by `mksquashfs`-style
    //! tooling), so exercising `open_squashfs` needs a real image on disk.
    //! To test against one locally, point an image at this backend directly,
    //! e.g. in a scratch integration test:
    //! ```ignore
    //! let path = std::path::Path::new(&std::env::var("NIXVM_TEST_SQUASHFS_IMAGE").unwrap());
    //! let mut fs = FsToolMount::open_squashfs(path).unwrap();
    //! ```
    //! No such fixture is available in this checkout or CI, so it's not
    //! wired into the suite — the ext4-in-RAM tests below already cover the
    //! same `Filesystem`/`MountFs` bridge code (`stat`, `read_at`, `readdir`,
    //! `readlink`, error mapping) that `open_squashfs` would exercise.
    use super::*;

    #[test]
    fn type_bits_cover_every_kind() {
        assert_eq!(type_bits(NodeKind::File), 0o100_000);
        assert_eq!(type_bits(NodeKind::Dir), 0o040_000);
        assert_eq!(type_bits(NodeKind::Symlink), 0o120_000);
        assert_eq!(type_bits(NodeKind::CharDevice), 0o020_000);
        assert_eq!(type_bits(NodeKind::BlockDevice), 0o060_000);
        assert_eq!(type_bits(NodeKind::Fifo), 0o010_000);
        assert_eq!(type_bits(NodeKind::Socket), 0o140_000);
    }

    /// An ext4 disk keeps the three times in whole seconds (fstool stores
    /// no nanosecond part, no birth time and no inode flags), stamped by
    /// what Linux stamps them for.
    #[test]
    fn an_ext4_disk_keeps_times_in_whole_seconds_and_no_flags() {
        let now = || Time::secs(crate::clock::now_unix().as_secs() as i64);
        let start = now();
        let mut fs = FsToolMount::format_ram(8 << 20).unwrap();
        let recent = |t: Time| t >= start && t <= now();
        fs.mkdir("d", 0o755).unwrap();
        fs.create("d/f", 0o644).unwrap();
        let made = fs.stat("d/f").unwrap();
        assert!(recent(made.mtime) && recent(made.atime) && recent(made.ctime));
        assert_eq!((made.btime, made.flags, made.keeps_flags), (None, 0, false));
        assert!(recent(fs.stat("d").unwrap().mtime), "a name made in it");

        // Explicit times: the seconds are kept, the nanoseconds are not.
        let at = SetTime::at(Time::new(1_000_000_000, 123_456_789));
        let mt = SetTime::at(Time::new(1_500_000_000, 987_654_321));
        fs.set_times("d/f", at, mt).unwrap();
        fs.set_times("d", at, mt).unwrap();
        let a = fs.stat("d/f").unwrap();
        assert_eq!(a.atime, Time::secs(1_000_000_000));
        assert_eq!(a.mtime, Time::secs(1_500_000_000));
        assert!(recent(a.ctime), "the change time is when they were set");

        // A write and a truncation move the modification time; a chmod
        // only the change time; a read neither (as a `noatime` mount).
        fs.write_at("d/f", 0, b"data").unwrap();
        assert!(recent(fs.stat("d/f").unwrap().mtime));
        fs.set_times("d/f", at, mt).unwrap();
        fs.write_at("d/f", 4, b"more").unwrap();
        assert!(
            recent(fs.stat("d/f").unwrap().mtime),
            "after an older time was set"
        );
        fs.set_times("d/f", at, mt).unwrap();
        fs.truncate("d/f", 2).unwrap();
        assert!(recent(fs.stat("d/f").unwrap().mtime));
        fs.set_times("d/f", at, mt).unwrap();
        fs.set_mode("d/f", 0o600).unwrap();
        let a = fs.stat("d/f").unwrap();
        assert_eq!(a.mtime, Time::secs(1_500_000_000));
        assert!(recent(a.ctime));
        let mut buf = [0; 2];
        fs.read_at("d/f", 0, &mut buf).unwrap();
        assert_eq!(fs.stat("d/f").unwrap().atime, Time::secs(1_000_000_000));

        // Names added to and taken from a directory move its time.
        assert_eq!(fs.stat("d").unwrap().mtime, Time::secs(1_500_000_000));
        fs.symlink("f", "d/l").unwrap();
        assert!(recent(fs.stat("d").unwrap().mtime));
        assert!(recent(fs.stat("d/l").unwrap().mtime));
        fs.set_times("d", at, mt).unwrap();
        fs.rename("d/l", "d/m").unwrap();
        assert!(recent(fs.stat("d").unwrap().mtime));
        fs.set_times("d", at, mt).unwrap();
        fs.unlink("d/m").unwrap();
        assert!(recent(fs.stat("d").unwrap().mtime));

        // No inode flags: `lsattr` and `chattr` are told so.
        assert_eq!(fs.get_flags("d/f").unwrap_err().raw_os_error(), Some(25));
        assert_eq!(
            fs.set_flags("d/f", crate::fs::flags::NODUMP, None)
                .unwrap_err()
                .raw_os_error(),
            Some(25)
        );
    }

    #[test]
    fn ram_ext4_create_write_read() {
        let mut fs = FsToolMount::format_ram(8 << 20).unwrap();
        assert!(!fs.read_only());
        fs.create("hello", 0o644).unwrap();
        assert_eq!(fs.write_at("hello", 0, b"fstool!").unwrap(), 7);
        let mut buf = [0u8; 7];
        assert_eq!(fs.read_at("hello", 0, &mut buf).unwrap(), 7);
        assert_eq!(&buf, b"fstool!");
        assert_eq!(fs.stat("hello").unwrap().size, 7);

        fs.mkdir("d", 0o755).unwrap();
        let names: Vec<_> = fs
            .readdir("")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert!(names.contains(&"hello".to_string()) && names.contains(&"d".to_string()));
    }

    #[test]
    fn stat_reports_type_bits_for_file_and_dir() {
        let mut fs = FsToolMount::format_ram(8 << 20).unwrap();
        fs.create("f", 0o640).unwrap();
        fs.mkdir("d", 0o750).unwrap();

        let f = fs.stat("f").unwrap();
        assert_eq!(f.kind, NodeKind::File);
        assert_eq!(f.mode & 0o170_000, S_IFREG);
        assert_eq!(f.mode & 0o7_777, 0o640);

        let d = fs.stat("d").unwrap();
        assert_eq!(d.kind, NodeKind::Dir);
        assert_eq!(d.mode & 0o170_000, S_IFDIR);
        assert_eq!(d.mode & 0o7_777, 0o750);
    }

    #[test]
    fn symlink_readlink_and_stat_report_lnk_bits() {
        let mut fs = FsToolMount::format_ram(8 << 20).unwrap();
        fs.create("target", 0o644).unwrap();
        fs.symlink("target", "link").unwrap();

        assert_eq!(fs.readlink("link").unwrap(), "target");
        let a = fs.stat("link").unwrap();
        assert_eq!(a.kind, NodeKind::Symlink);
        assert_eq!(a.mode & 0o170_000, S_IFLNK);

        let names_and_kinds: Vec<_> = fs
            .readdir("")
            .unwrap()
            .into_iter()
            .map(|e| (e.name, e.kind))
            .collect();
        assert!(names_and_kinds.contains(&("link".to_string(), NodeKind::Symlink)));
        assert!(names_and_kinds.contains(&("target".to_string(), NodeKind::File)));
    }

    #[test]
    fn missing_path_is_enoent_not_panic() {
        let mut fs = FsToolMount::format_ram(8 << 20).unwrap();
        assert!(fs.stat("nope").is_none());

        let mut buf = [0u8; 4];
        assert_eq!(
            fs.read_at("nope", 0, &mut buf).unwrap_err().raw_os_error(),
            Some(2)
        );
        assert_eq!(fs.readdir("nope").unwrap_err().raw_os_error(), Some(2));
        assert_eq!(fs.readlink("nope").unwrap_err().raw_os_error(), Some(2));
    }

    #[test]
    fn reading_a_directory_as_a_file_is_eisdir() {
        let mut fs = FsToolMount::format_ram(8 << 20).unwrap();
        fs.mkdir("d", 0o755).unwrap();
        let mut buf = [0u8; 4];
        assert_eq!(
            fs.read_at("d", 0, &mut buf).unwrap_err().raw_os_error(),
            Some(21) // EISDIR
        );
    }

    #[test]
    fn listing_a_file_as_a_directory_is_enotdir() {
        let mut fs = FsToolMount::format_ram(8 << 20).unwrap();
        fs.create("f", 0o644).unwrap();
        assert_eq!(
            fs.readdir("f").unwrap_err().raw_os_error(),
            Some(20) // ENOTDIR
        );
    }

    /// A directory's own `.` and `..` (which ext keeps as entries) are not
    /// children: the kernel adds them to a listing, and an overlay over this
    /// mount takes every name for one (`rm -r` of a directory in an overlay
    /// over an ext4 upper answered `ENOTEMPTY`, and `ls -a` showed both
    /// twice).
    #[test]
    fn a_listing_has_no_dot_entries() {
        let mut fs = FsToolMount::format_ram(8 << 20).unwrap();
        fs.mkdir("d", 0o755).unwrap();
        assert_eq!(fs.readdir("d").unwrap().len(), 0, "an empty directory");
        fs.create("d/f", 0o644).unwrap();
        fs.mkdir("d/sub", 0o755).unwrap();
        let mut names: Vec<_> = fs
            .readdir("d")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        names.sort();
        assert_eq!(names, ["f", "sub"]);
        assert!(
            fs.readdir("")
                .unwrap()
                .iter()
                .all(|e| e.name != "." && e.name != "..")
        );
    }

    #[test]
    fn readlink_on_non_symlink_is_einval() {
        let mut fs = FsToolMount::format_ram(8 << 20).unwrap();
        fs.create("f", 0o644).unwrap();
        assert_eq!(
            fs.readlink("f").unwrap_err().raw_os_error(),
            Some(22) // EINVAL
        );
    }

    #[test]
    fn read_past_eof_returns_zero() {
        let mut fs = FsToolMount::format_ram(8 << 20).unwrap();
        fs.create("f", 0o644).unwrap();
        fs.write_at("f", 0, b"hi").unwrap();
        let mut buf = [0u8; 8];
        assert_eq!(fs.read_at("f", 100, &mut buf).unwrap(), 0);
        // Exactly at EOF is also zero, not an error.
        assert_eq!(fs.read_at("f", 2, &mut buf).unwrap(), 0);
    }
}
