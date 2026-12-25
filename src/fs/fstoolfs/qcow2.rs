//! A writable whole-volume ext4 on qcow2. Use the block and filesystem
//! APIs beneath fstool::Image so all of MountFs (including links, chmod
//! and truncate) works. The session owns the journal and the locks on the
//! frozen parents; the live image's is its `Qcow2Backend`'s.

use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use fstool::block::{BlockDevice, Qcow2Backend};
use fstool::fs::ext::{Ext, FsKind, constants::feature, extjournal};

use super::FsToolMount;
use crate::fs::blockdev::SharedDisks;

type Registration = Arc<OnceLock<(SharedDisks, u64)>>;

/// Pass the cap to ext's allocator before it promises a block. Refusing
/// grow_to alone could leave a partially allocated block past EOF.
struct Volume {
    inner: Qcow2Backend,
    cap: Option<u64>,
    registration: Registration,
}

impl Read for Volume {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}
impl Write for Volume {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
impl Seek for Volume {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl BlockDevice for Volume {
    fn block_size(&self) -> u32 {
        self.inner.block_size()
    }
    fn total_size(&self) -> u64 {
        self.inner.total_size()
    }
    fn can_grow(&self) -> bool {
        self.inner.can_grow()
    }
    fn max_size(&self) -> Option<u64> {
        self.cap.into_iter().chain(self.inner.max_size()).min()
    }
    fn grow_to(&mut self, size: u64) -> fstool::Result<()> {
        if self.cap.is_some_and(|cap| size > cap) {
            return Err(super::enospc().into());
        }
        self.inner.grow_to(size)?;
        if let Some((disks, dev)) = self.registration.get() {
            disks.lock().unwrap().resize(*dev, self.total_size());
        }
        Ok(())
    }
    fn read_at(&mut self, off: u64, buf: &mut [u8]) -> fstool::Result<()> {
        self.inner.read_at(off, buf)
    }
    fn write_at(&mut self, off: u64, buf: &[u8]) -> fstool::Result<()> {
        self.inner.write_at(off, buf)
    }
    fn zero_range(&mut self, off: u64, len: u64) -> fstool::Result<()> {
        self.inner.zero_range(off, len)
    }
    fn discard(&mut self, off: u64, len: u64) -> fstool::Result<()> {
        self.inner.discard(off, len)
    }
    fn sync(&mut self) -> fstool::Result<()> {
        self.inner.sync()
    }
}

pub(super) struct Session {
    path: PathBuf,
    cap: Option<u64>,
    registration: Registration,
    writer: Lock,
    parents: Vec<Lock>,
    quota: Option<Arc<crate::limits::Quota>>,
    accounted: u64,
    /// A fresh restore branch becomes persistent only when the whole VM
    /// has been decoded, verified and accepted.
    provisional: bool,
}

/// Reserve room before changing the filesystem. Charge actual growth
/// of the host's writable leaf, including copy-up on existing files.
/// A failed or short write can grow it too.
pub(super) struct Charge<'a> {
    session: &'a mut Session,
    reserved: u64,
}

impl Drop for Charge<'_> {
    fn drop(&mut self) {
        let s = &mut *self.session;
        let Some(quota) = &s.quota else {
            return;
        };
        if let Ok(meta) = s.writer.0.metadata() {
            let growth = meta.len().saturating_sub(s.accounted);
            s.accounted = meta.len();
            if growth > self.reserved {
                quota.force_charge(growth - self.reserved);
            } else {
                quota.release(self.reserved - growth);
            }
        }
    }
}

struct Lock(File);
impl Lock {
    /// The live image, opened to check it and to know it again. Its
    /// exclusive lock is the `Qcow2Backend`'s, which takes it on open
    /// (fstool 0.6.2) and holds it as long as the disk is open: a second
    /// one here, on another open file, would conflict with it.
    fn writer(path: &Path) -> io::Result<Self> {
        let file = File::options().read(true).write(true).open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.permissions().readonly() {
            return Err(io::Error::other("expected a writable, regular qcow2 image"));
        }
        #[cfg(any(unix, nixvm_linux))]
        {
            use std::os::unix::fs::MetadataExt;
            if meta.nlink() != 1 {
                return Err(io::Error::other(
                    "writable qcow2 image has other hard links",
                ));
            }
        }
        Ok(Self(file))
    }

    fn reader(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        #[cfg(any(unix, nixvm_linux))]
        file.try_lock_shared().map_err(io::Error::from)?;
        Ok(Self(file))
    }
}

#[cfg(any(unix, nixvm_linux))]
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

fn error(e: fstool::Error) -> io::Error {
    match e {
        fstool::Error::Io(e) => e,
        other => io::Error::other(other),
    }
}

fn sibling(path: &Path, role: &str) -> PathBuf {
    path.with_file_name(format!("nixvm-{role}-{:016x}.qcow2", crate::entropy::u64()))
}

impl Session {
    pub(super) fn set_quota(&mut self, quota: &Arc<crate::limits::Quota>) {
        self.quota = Some(quota.clone());
        self.accounted = self.writer.0.metadata().map_or(0, |m| m.len());
    }

    pub(super) fn charge(&mut self, bytes: u64) -> io::Result<Charge<'_>> {
        #[cfg(any(unix, nixvm_linux))]
        if crate::fs::passthrough::host_is_low_on_space(&self.path) {
            return Err(super::enospc());
        }
        if self.quota.as_ref().is_some_and(|q| !q.try_charge(bytes)) {
            return Err(super::enospc());
        }
        Ok(Charge {
            session: self,
            reserved: bytes,
        })
    }

    pub(super) fn attach(&self, disks: &SharedDisks, dev: u64) {
        let _ = self.registration.set((disks.clone(), dev));
    }

    fn volume(&self, inner: Qcow2Backend) -> Volume {
        Volume {
            inner,
            cap: self.cap,
            registration: self.registration.clone(),
        }
    }

    fn start(&self, ext: &mut Ext, dev: &mut dyn BlockDevice) -> io::Result<()> {
        let journaled = ext.sb.feature_compat & feature::COMPAT_HAS_JOURNAL != 0;
        if !journaled && ext.needs_recovery() {
            return Err(io::Error::other(
                "recovery required but no ext4 journal recorded",
            ));
        }
        if !journaled || ext.external_journal_uuid().is_some() {
            let journal = extjournal::journal_path_for(&self.path);
            if journal.is_symlink() {
                return Err(io::Error::other("refusing a symlinked ext4 journal"));
            }
            extjournal::begin_session(ext, dev, &journal).map_err(error)?;
        } else {
            ext.replay_pending_journal(dev).map_err(error)?;
        }
        Ok(())
    }

    fn finish(&self, ext: &mut Ext, dev: &mut dyn BlockDevice) -> io::Result<()> {
        if ext.has_external_journal() {
            extjournal::end_session(ext, dev, &extjournal::journal_path_for(&self.path))
                .map_err(error)?;
        } else {
            ext.flush(dev).map_err(error)?;
        }
        dev.sync().map_err(error)
    }

    fn check_live_path(&self) -> io::Result<()> {
        #[cfg(any(unix, nixvm_linux))]
        {
            use std::os::unix::fs::MetadataExt;
            let live = self.path.symlink_metadata()?;
            let locked = self.writer.0.metadata()?;
            if (live.dev(), live.ino(), live.nlink()) != (locked.dev(), locked.ino(), 1) {
                return Err(io::Error::other("live qcow2 path changed while mounted"));
            }
        }
        Ok(())
    }

    // The old file keeps its name until the last operation. A crash
    // before rename leaves a complete parent at the live path. Both new
    // names are created exclusively and the child references the frozen
    // name. It stays in the same directory across the atomic rename.
    fn split(&mut self, dev: &mut Box<dyn BlockDevice + Send>) -> io::Result<PathBuf> {
        let frozen = sibling(&self.path, "snapshot");
        let next = sibling(&self.path, "pending");
        self.check_live_path()?;
        // The child needs the image it stands on read shared, and the
        // writable backend holds it exclusively: hand the settled volume
        // over to a read-only one first. This open file's shared lock keeps
        // every other writer out between the two.
        *dev = Box::new(fstool::block::MemoryBackend::new(0));
        #[cfg(any(unix, nixvm_linux))]
        if let Err(e) = self.writer.0.try_lock_shared() {
            self.reopen_writable(dev)?;
            return Err(e.into());
        }
        match Qcow2Backend::open_read_only(&self.path) {
            Ok(frozen) => *dev = Box::new(self.volume(frozen)),
            Err(e) => {
                self.reopen_writable(dev)?;
                return Err(error(e));
            }
        }
        if let Err(e) = fs::hard_link(&self.path, &frozen) {
            self.reopen_writable(dev)?;
            return Err(e);
        }
        let mut created = false;
        let mut published = false;
        let result = (|| {
            let child = Qcow2Backend::create_snapshot(&frozen, &next).map_err(error)?;
            created = true;
            let writer = Lock::writer(&next)?;
            let mut perms = self.writer.0.metadata()?.permissions();
            writer.0.set_permissions(perms.clone())?;
            writer.0.sync_all()?;
            fs::rename(&next, &self.path)?;
            published = true;
            *dev = Box::new(self.volume(child));
            let parent = std::mem::replace(&mut self.writer, writer);
            self.accounted = self.writer.0.metadata()?.len();
            perms.set_readonly(true);
            parent.0.set_permissions(perms)?;
            #[cfg(any(unix, nixvm_linux))]
            parent.0.try_lock_shared().map_err(io::Error::from)?;
            self.parents.push(parent);
            #[cfg(any(unix, nixvm_linux))]
            File::open(self.path.parent().unwrap())?.sync_all()?;
            Ok(frozen.clone())
        })();
        if !published {
            if created {
                let _ = fs::remove_file(next);
            }
            let _ = fs::remove_file(frozen);
            self.reopen_writable(dev)?;
        }
        result
    }

    /// Back from the read-only volume of a split that didn't happen to the
    /// writable one at the live path, which takes its exclusive lock again.
    fn reopen_writable(&mut self, dev: &mut Box<dyn BlockDevice + Send>) -> io::Result<()> {
        *dev = Box::new(fstool::block::MemoryBackend::new(0));
        #[cfg(any(unix, nixvm_linux))]
        self.writer.0.unlock()?;
        *dev = Box::new(self.volume(Qcow2Backend::open(&self.path).map_err(error)?));
        Ok(())
    }
}

impl FsToolMount {
    /// Open an ext4 qcow2 image read-write, creating a fresh auto-growing
    /// filesystem if absent. `max_bytes` caps virtual size (metadata included).
    /// Keep it in a trusted host directory outside guest-writable mounts.
    pub fn open_qcow2(path: &Path, max_bytes: Option<u64>) -> io::Result<Self> {
        if !path.try_exists()? {
            let mut builder = fstool::Image::builder().ext4().autogrow(true).qcow2();
            if let Some(cap) = max_bytes {
                builder = builder.max_size(cap);
            }
            builder
                .create(path)
                .and_then(fstool::Image::close)
                .map_err(error)?;
        }
        Self::open_existing_qcow2(path, max_bytes)
    }

    /// Open an existing ext4 qcow2 image. Never format or truncate it.
    pub fn open_existing_qcow2(path: &Path, cap: Option<u64>) -> io::Result<Self> {
        if !path.symlink_metadata()?.is_file() {
            return Err(io::Error::other("expected a regular qcow2 file"));
        }
        let path = path.canonicalize()?;
        let writer = Lock::writer(&path)?;
        let parents = Qcow2Backend::backing_chain(&path)
            .map_err(error)?
            .iter()
            .map(|p| Lock::reader(p))
            .collect::<io::Result<Vec<_>>>()?;
        let session = Box::new(Session {
            path,
            cap,
            registration: Registration::default(),
            writer,
            parents,
            quota: None,
            accounted: 0,
            provisional: false,
        });
        let mut dev = session.volume(Qcow2Backend::open(&session.path).map_err(error)?);
        if cap.is_some_and(|max| max < dev.total_size()) {
            return Err(io::Error::other(format!(
                "disk already holds {} virtual bytes, above its cap",
                dev.total_size()
            )));
        }
        let mut ext = Ext::open(&mut dev).map_err(error)?;
        if ext.kind != FsKind::Ext4 {
            return Err(io::Error::other(
                "expected a whole ext4 filesystem in qcow2",
            ));
        }
        ext.check_writable().map_err(error)?;
        session.start(&mut ext, &mut dev)?;
        Ok(Self {
            fs: Box::new(ext),
            dev: Box::new(dev),
            read_only: false,
            disk: None,
            origin: None,
            qcow: Some(session),
            stamped: None,
        })
    }

    /// Open a new, writable branch of a settled qcow2 or raw ext4 base.
    /// The base and every ancestor must remain immutable while in use.
    pub fn branch_qcow2(base: &Path, path: &Path, cap: Option<u64>) -> io::Result<Self> {
        if extjournal::journal_path_for(path)
            .symlink_metadata()
            .is_ok()
        {
            return Err(io::Error::other(
                "a journal already exists at the destination",
            ));
        }
        let _base = Lock::reader(base)?;
        drop(Qcow2Backend::create_snapshot(base, path).map_err(error)?);
        Self::open_existing_qcow2(path, cap)
    }

    pub(crate) fn restore_qcow2(base: &Path, cap: Option<u64>) -> io::Result<Self> {
        let mut disk = Self::branch_qcow2(base, &sibling(base, "restore"), cap)?;
        disk.qcow.as_mut().unwrap().provisional = true;
        Ok(disk)
    }

    pub(crate) fn accept_restore(&mut self) {
        if let Some(session) = &mut self.qcow {
            session.provisional = false;
        }
    }

    /// Host path, current virtual size and configured ceiling of a qcow2
    /// volume. The path stays the same across live snapshots.
    #[must_use]
    pub fn qcow2_info(&self) -> Option<(&Path, u64, Option<u64>)> {
        let session = self.qcow.as_ref()?;
        Some((&session.path, self.dev.total_size(), session.cap))
    }

    /// Like fstool's FUSE mount, include room available for future growth.
    pub(crate) fn capacity(&mut self) -> io::Result<fstool::fs::StatFs> {
        let mut stats = self.fs.statfs(&mut *self.dev).map_err(error)?;
        if let Some(max) = self.fs.growth_limit() {
            let bytes = max.saturating_sub(self.dev.total_size());
            #[cfg(any(unix, nixvm_linux))]
            let bytes = crate::fs::passthrough::host_space(&self.qcow.as_ref().unwrap().path)
                .map_or(bytes, |host| host.avail.min(bytes));
            let extra = bytes / u64::from(stats.block_size);
            stats.blocks += extra;
            stats.blocks_free += extra;
            stats.blocks_avail += extra;
        }
        Ok(stats)
    }

    /// Flush the filesystem and backing storage while keeping it mounted.
    pub fn sync(&mut self) -> io::Result<()> {
        if !self.read_only {
            self.fs.flush(&mut *self.dev).map_err(error)?;
            self.dev.sync().map_err(error)?;
        }
        Ok(())
    }

    /// Freeze the current qcow2 as a sibling and continue writing through
    /// a new overlay at the original path. Returns the frozen parent's name.
    pub fn snapshot_qcow2(&mut self) -> io::Result<PathBuf> {
        let session = self
            .qcow
            .as_mut()
            .ok_or_else(|| io::Error::other("not a qcow2 mount"))?;
        if self.read_only {
            return Err(super::erofs());
        }
        let ext = self.fs.ext4().unwrap();
        self.read_only = true;
        session.finish(ext, &mut *self.dev)?;
        let snapshot = session.split(&mut self.dev);
        // Also restart the original volume after a failed pre-rename split.
        // On a journal error refuse writes until reopened and recovered.
        session.start(ext, &mut *self.dev)?;
        self.read_only = false;
        snapshot
    }

    /// Settle the write journal and close the volume, reporting any error.
    pub fn close(mut self) -> io::Result<()> {
        self.finish_qcow2()
    }

    fn finish_qcow2(&mut self) -> io::Result<()> {
        if let Some(session) = &self.qcow
            && !std::mem::replace(&mut self.read_only, true)
        {
            session.finish(self.fs.ext4().unwrap(), &mut *self.dev)?;
        }
        Ok(())
    }
}

impl Drop for FsToolMount {
    fn drop(&mut self) {
        // Only remove our own unpublished child. Preserve a journal
        // needed for recovery after a failed close or panic.
        if !std::thread::panicking()
            && self.finish_qcow2().is_ok()
            && let Some(session) = &self.qcow
            && session.provisional
            && session.check_live_path().is_ok()
        {
            let _ = fs::remove_file(&session.path);
        }
    }
}
