//! Filesystem wrappers: [`ReadOnly`] refuses every change to the filesystem
//! it wraps, [`Shared`] lets the embedder keep a handle on a filesystem the
//! guest has mounted, to look at it after (or during) the run.
//!
//! ```
//! use nixvm::fs::{MountFs, ReadOnly, Shared, TmpFs};
//!
//! let mut inputs = TmpFs::new();
//! inputs.create("a.txt", 0o644).unwrap();
//! inputs.write_at("a.txt", 0, b"hi").unwrap();
//! let mut ro = ReadOnly::new(inputs);
//! assert!(ro.read_only());
//! assert!(ro.create("b.txt", 0o644).is_err());
//!
//! let out = Shared::new(TmpFs::new());
//! let mut mounted: Box<dyn MountFs> = Box::new(out.clone()); // the guest's
//! mounted.create("x", 0o644).unwrap();
//! assert!(out.lock().stat("x").is_some()); // seen through the handle
//! ```

use std::io;
use std::sync::{Arc, Mutex, MutexGuard};

use super::{Attrs, DirEntry, MountFs, PageSource, PageStore, SetTime, blockdev};
use crate::limits::Quota;

fn erofs() -> io::Error {
    io::Error::from_raw_os_error(30) // EROFS
}

/// `F`, read-only: its contents can be read, and nothing about it changed —
/// not its files, names, modes, owners, times or attributes (all `EROFS`).
/// [`MountFs::read_only`] says so, so the mount reports `ro` too.
#[derive(Debug)]
pub struct ReadOnly<F>(F);

impl<F: MountFs> ReadOnly<F> {
    /// `fs`, read-only.
    pub fn new(fs: F) -> Self {
        Self(fs)
    }

    /// The filesystem wrapped.
    pub fn into_inner(self) -> F {
        self.0
    }
}

impl<F: MountFs> MountFs for ReadOnly<F> {
    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        self.0.stat(rel)
    }
    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read_at(rel, off, buf)
    }
    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        self.0.readdir(rel)
    }
    fn page_source(&mut self, rel: &str) -> Option<Arc<dyn PageSource>> {
        self.0.page_source(rel)
    }
    fn attach_disks(&mut self, disks: &blockdev::SharedDisks) {
        self.0.attach_disks(disks);
    }
    fn own_dev(&self) -> Option<u64> {
        self.0.own_dev()
    }
    #[cfg(any(target_os = "linux", nixvm_linux))]
    fn host_handle(&mut self, rel: &str) -> Option<std::os::fd::OwnedFd> {
        self.0.host_handle(rel)
    }
    fn data_dev(&mut self, rel: &str) -> Option<u64> {
        self.0.data_dev(rel)
    }
    fn fs_type(&self) -> &'static str {
        self.0.fs_type()
    }
    fn read_only(&self) -> bool {
        true
    }
    // Reading leaves the access time alone, as on a read-only mount.
    fn get_flags(&mut self, rel: &str) -> io::Result<u32> {
        self.0.get_flags(rel)
    }
    fn set_flags(&mut self, _rel: &str, _flags: u32, _bsd: Option<u32>) -> io::Result<()> {
        Err(erofs())
    }
    fn set_times(&mut self, _rel: &str, _atime: SetTime, _mtime: SetTime) -> io::Result<()> {
        Err(erofs())
    }
    fn set_owner(&mut self, _rel: &str, _uid: Option<u32>, _gid: Option<u32>) -> io::Result<()> {
        Err(erofs())
    }
    fn set_mode(&mut self, _rel: &str, _mode: u32) -> io::Result<()> {
        Err(erofs())
    }
    fn link(&mut self, _old_rel: &str, _new_rel: &str) -> io::Result<()> {
        Err(erofs())
    }
    fn allocate(&mut self, _rel: &str, _off: u64, _len: u64) -> io::Result<()> {
        Err(erofs())
    }
    fn punch_hole(&mut self, _rel: &str, _off: u64, _len: u64) -> io::Result<()> {
        Err(erofs())
    }
    fn seek_data(&mut self, rel: &str, off: u64, size: u64, hole: bool) -> io::Result<u64> {
        self.0.seek_data(rel, off, size, hole)
    }
    fn check_write(&mut self, _rel: &str) -> io::Result<()> {
        Err(erofs())
    }
    fn ioctl_handler(&mut self, rel: &str) -> Option<Arc<dyn super::IoctlHandler>> {
        self.0.ioctl_handler(rel)
    }
    fn getxattr(&mut self, rel: &str, name: &str) -> io::Result<Vec<u8>> {
        self.0.getxattr(rel, name)
    }
    fn setxattr(&mut self, _rel: &str, _name: &str, _value: &[u8]) -> io::Result<()> {
        Err(erofs())
    }
    fn listxattr(&mut self, rel: &str) -> io::Result<Vec<String>> {
        self.0.listxattr(rel)
    }
    fn removexattr(&mut self, _rel: &str, _name: &str) -> io::Result<()> {
        Err(erofs())
    }
    fn readlink(&mut self, rel: &str) -> io::Result<String> {
        self.0.readlink(rel)
    }
}

/// A filesystem the guest mounts while the embedder keeps a handle on it:
/// clones share the one filesystem, so a clone kept outside the sandbox sees
/// what the guest did to it ([`Shared::lock`]). Every operation is `F`'s.
#[derive(Debug)]
pub struct Shared<F>(Arc<Mutex<F>>);

impl<F> Clone for Shared<F> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<F: MountFs> Shared<F> {
    /// `fs`, shareable.
    pub fn new(fs: F) -> Self {
        Self(Arc::new(Mutex::new(fs)))
    }

    /// The filesystem, locked: the guest waits meanwhile.
    ///
    /// # Panics
    /// A thread panicked holding the lock.
    pub fn lock(&self) -> MutexGuard<'_, F> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl<F: MountFs> MountFs for Shared<F> {
    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        self.lock().stat(rel)
    }
    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        self.lock().read_at(rel, off, buf)
    }
    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        self.lock().readdir(rel)
    }
    fn attach_pages(&mut self, store: &Arc<dyn PageStore>) {
        self.lock().attach_pages(store);
    }
    fn page_id(&mut self, rel: &str) -> Option<u64> {
        self.lock().page_id(rel)
    }
    fn page_source(&mut self, rel: &str) -> Option<Arc<dyn PageSource>> {
        self.lock().page_source(rel)
    }
    fn attach_quota(&mut self, quota: &Arc<Quota>) {
        self.lock().attach_quota(quota);
    }
    fn attach_disk_quota(&mut self, quota: &Arc<Quota>) {
        self.lock().attach_disk_quota(quota);
    }
    fn attach_disks(&mut self, disks: &blockdev::SharedDisks) {
        self.lock().attach_disks(disks);
    }
    fn own_dev(&self) -> Option<u64> {
        self.lock().own_dev()
    }
    fn attach_node_moves(&mut self, dev: u64, moves: &Arc<dyn super::NodeMoves>) {
        self.lock().attach_node_moves(dev, moves);
    }
    #[cfg(any(target_os = "linux", nixvm_linux))]
    fn host_handle(&mut self, rel: &str) -> Option<std::os::fd::OwnedFd> {
        self.lock().host_handle(rel)
    }
    fn data_dev(&mut self, rel: &str) -> Option<u64> {
        self.lock().data_dev(rel)
    }
    fn fs_type(&self) -> &'static str {
        self.lock().fs_type()
    }
    fn read_only(&self) -> bool {
        self.lock().read_only()
    }
    fn write_at(&mut self, rel: &str, off: u64, buf: &[u8]) -> io::Result<usize> {
        self.lock().write_at(rel, off, buf)
    }
    fn create(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.lock().create(rel, mode)
    }
    fn mkdir(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.lock().mkdir(rel, mode)
    }
    fn mknod(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.lock().mknod(rel, mode)
    }
    fn mkdev(&mut self, rel: &str, mode: u32, rdev: u64) -> io::Result<()> {
        self.lock().mkdev(rel, mode, rdev)
    }
    fn unlink(&mut self, rel: &str) -> io::Result<()> {
        self.lock().unlink(rel)
    }
    fn rmdir(&mut self, rel: &str) -> io::Result<()> {
        self.lock().rmdir(rel)
    }
    fn truncate(&mut self, rel: &str, len: u64) -> io::Result<()> {
        self.lock().truncate(rel, len)
    }
    fn set_times(&mut self, rel: &str, atime: SetTime, mtime: SetTime) -> io::Result<()> {
        self.lock().set_times(rel, atime, mtime)
    }
    fn read_accessed(
        &mut self,
        rel: &str,
        off: u64,
        buf: &mut [u8],
        atime: super::Atime,
    ) -> io::Result<usize> {
        self.lock().read_accessed(rel, off, buf, atime)
    }
    fn accessed(&mut self, rel: &str, atime: super::Atime) {
        self.lock().accessed(rel, atime);
    }
    fn get_flags(&mut self, rel: &str) -> io::Result<u32> {
        self.lock().get_flags(rel)
    }
    fn set_flags(&mut self, rel: &str, flags: u32, bsd: Option<u32>) -> io::Result<()> {
        self.lock().set_flags(rel, flags, bsd)
    }
    fn set_owner(&mut self, rel: &str, uid: Option<u32>, gid: Option<u32>) -> io::Result<()> {
        self.lock().set_owner(rel, uid, gid)
    }
    fn set_mode(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.lock().set_mode(rel, mode)
    }
    fn symlink(&mut self, target: &str, linkpath: &str) -> io::Result<()> {
        self.lock().symlink(target, linkpath)
    }
    fn readlink(&mut self, rel: &str) -> io::Result<String> {
        self.lock().readlink(rel)
    }
    fn rename(&mut self, from: &str, to: &str) -> io::Result<()> {
        self.lock().rename(from, to)
    }
    fn link(&mut self, old_rel: &str, new_rel: &str) -> io::Result<()> {
        self.lock().link(old_rel, new_rel)
    }
    fn allocate(&mut self, rel: &str, off: u64, len: u64) -> io::Result<()> {
        self.lock().allocate(rel, off, len)
    }
    fn punch_hole(&mut self, rel: &str, off: u64, len: u64) -> io::Result<()> {
        self.lock().punch_hole(rel, off, len)
    }
    fn seek_data(&mut self, rel: &str, off: u64, size: u64, hole: bool) -> io::Result<u64> {
        self.lock().seek_data(rel, off, size, hole)
    }
    fn check_write(&mut self, rel: &str) -> io::Result<()> {
        self.lock().check_write(rel)
    }
    fn ioctl_handler(&mut self, rel: &str) -> Option<Arc<dyn super::IoctlHandler>> {
        self.lock().ioctl_handler(rel)
    }
    fn getxattr(&mut self, rel: &str, name: &str) -> io::Result<Vec<u8>> {
        self.lock().getxattr(rel, name)
    }
    fn setxattr(&mut self, rel: &str, name: &str, value: &[u8]) -> io::Result<()> {
        self.lock().setxattr(rel, name, value)
    }
    fn listxattr(&mut self, rel: &str) -> io::Result<Vec<String>> {
        self.lock().listxattr(rel)
    }
    fn removexattr(&mut self, rel: &str, name: &str) -> io::Result<()> {
        self.lock().removexattr(rel, name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::{NodeKind, TmpFs};

    fn with_file() -> TmpFs {
        let mut fs = TmpFs::new();
        fs.mkdir("d", 0o755).unwrap();
        fs.create("d/f", 0o644).unwrap();
        fs.write_at("d/f", 0, b"data").unwrap();
        fs
    }

    #[test]
    fn read_only_reads_and_refuses_every_change() {
        let mut fs = ReadOnly::new(with_file());
        assert!(fs.read_only());
        assert_eq!(fs.stat("d/f").unwrap().kind, NodeKind::File);
        let mut buf = [0; 8];
        assert_eq!(fs.read_at("d/f", 0, &mut buf).unwrap(), 4);
        assert_eq!(fs.readdir("d").unwrap().len(), 1);
        let ro = |r: io::Result<()>| assert_eq!(r.unwrap_err().raw_os_error(), Some(30));
        ro(fs.write_at("d/f", 0, b"x").map(drop));
        ro(fs.create("g", 0o644));
        ro(fs.mkdir("e", 0o755));
        ro(fs.unlink("d/f"));
        ro(fs.rename("d/f", "g"));
        ro(fs.truncate("d/f", 0));
        ro(fs.set_mode("d/f", 0o777));
        ro(fs.set_owner("d/f", Some(1), None));
        ro(fs.set_times("d/f", SetTime::Now, SetTime::Now));
        ro(fs.symlink("/etc", "l"));
        ro(fs.link("d/f", "h"));
        ro(fs.check_write("d/f"));
        ro(fs.setxattr("d/f", "user.a", b"1"));
        assert_eq!(fs.stat("d/f").unwrap().size, 4);
        assert_eq!(fs.stat("d/f").unwrap().mode & 0o777, 0o644);
    }

    #[test]
    fn shared_clones_see_one_filesystem() {
        let handle = Shared::new(TmpFs::new());
        let mut guest: Box<dyn MountFs> = Box::new(handle.clone());
        assert!(!guest.read_only());
        guest.mkdir("o", 0o755).unwrap();
        guest.create("o/x", 0o644).unwrap();
        guest.write_at("o/x", 0, b"out").unwrap();
        guest.rename("o/x", "o/y").unwrap();
        drop(guest);
        let mut fs = handle.lock();
        assert!(fs.stat("o/x").is_none());
        assert_eq!(fs.stat("o/y").unwrap().size, 3);
    }
}
