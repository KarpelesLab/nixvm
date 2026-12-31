//! Overlay layers supplied by guest mount(2). Keep the underlying mounts
//! alive across pivot_root and bind operations. A layer never re-enters
//! the mount table or resolves a host path.

use std::io;
use std::sync::Arc;

use super::{Attrs, DirEntry, MountFs, NodeKind, Overlay};
use crate::fs::mount::SharedFs;
use crate::fs::{SetTime, SnapRef, TmpFs};

#[derive(Debug)]
pub(super) struct Layers {
    pub(super) layers: Vec<(usize, String)>,
    pub(super) read_only: bool,
}

pub(crate) fn overlap(a: &str, b: &str) -> bool {
    fn contains(a: &str, b: &str) -> bool {
        a.is_empty()
            || b.strip_prefix(a)
                .is_some_and(|s| s.is_empty() || s.starts_with('/'))
    }
    contains(a, b) || contains(b, a)
}

impl Overlay {
    /// Lower directories from highest priority to lowest, followed by
    /// the writable upper when there is one.
    pub(crate) fn guest(dirs: Vec<(SharedFs, String)>, read_only: bool) -> io::Result<Self> {
        let invalid = || io::Error::from_raw_os_error(22);
        let lowers = dirs.len().saturating_sub(usize::from(!read_only));
        if !(1..=128).contains(&lowers) {
            return Err(invalid());
        }
        let mut layers = Vec::with_capacity(dirs.len());
        for (i, (fs, root)) in dirs.iter().enumerate() {
            let key = Arc::as_ptr(fs) as usize;
            if !valid(root)
                || dirs[..i]
                    .iter()
                    .any(|(other, path)| Arc::ptr_eq(fs, other) && overlap(root, path))
            {
                return Err(invalid());
            }
            let mut g = fs.lock().unwrap();
            // Exclude synthetic mounts, direct host passthrough and
            // guest overlays (including cyclic snapshot references).
            match g.snapshot_ref() {
                Some(SnapRef::Tmpfs(_) | SnapRef::Overlay { .. } | SnapRef::OverlayOf { .. }) => {}
                #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
                Some(SnapRef::Qcow2 { .. }) => {}
                _ => return Err(io::Error::from_raw_os_error(95)),
            }
            if !g.stat(root).is_some_and(|a| a.kind == NodeKind::Dir) {
                return Err(io::Error::from_raw_os_error(20));
            }
            if i == lowers && g.read_only() {
                return Err(io::Error::from_raw_os_error(30));
            }
            layers.push((key, root.clone()));
        }
        let mut dirs: Vec<_> = dirs
            .into_iter()
            .enumerate()
            .map(|(i, (fs, root))| Directory {
                fs,
                root,
                writable: i == lowers,
            })
            .collect();
        let top = if read_only {
            dirs.remove(0)
        } else {
            dirs.pop().unwrap()
        };
        let mut lower: Box<dyn MountFs> = Box::new(TmpFs::new());
        for dir in dirs.into_iter().rev() {
            lower = Box::new(Self::stack(lower, dir));
        }
        let mut result = Self::stack(lower, top);
        result.guest = Some(Layers { layers, read_only });
        Ok(result)
    }

    /// A guest manages its own upperdir's attributes. In particular
    /// building a stack must never chmod any lower directory.
    fn stack(lower: Box<dyn MountFs>, upper: Directory) -> Self {
        Self {
            upper: Box::new(upper),
            lower,
            marks: std::collections::BTreeMap::new(),
            _lock: None,
            guest: None,
            moves: None,
        }
    }
}

#[derive(Debug)]
struct Directory {
    fs: SharedFs,
    root: String,
    writable: bool,
}

// Docker's layer directories are often on nixvm's own root overlay.
// Keep the inner overlay's whiteouts distinct from the outer .wh.* files.
const PREFIX: &str = ".nixvm-overlay.";

fn valid(path: &str) -> bool {
    path.is_empty()
        || path
            .split('/')
            .all(|p| !matches!(p, "" | "." | "..") && !p.contains('\0'))
}

impl Directory {
    fn path(&self, rel: &str) -> io::Result<String> {
        if !valid(rel) || rel.split('/').any(|p| p.starts_with(PREFIX)) {
            return Err(io::Error::from_raw_os_error(1));
        }
        if rel.is_empty() {
            return Ok(self.root.clone());
        }
        let (dir, name) = super::split(rel);
        let path = if let Some(suffix) = name.strip_prefix(super::MARKER_PREFIX) {
            super::join(dir, &format!("{PREFIX}{suffix}"))
        } else {
            rel.to_owned()
        };
        Ok(super::join(&self.root, &path))
    }

    fn change<T>(
        &self,
        rel: &str,
        f: impl FnOnce(&mut dyn MountFs, &str) -> io::Result<T>,
    ) -> io::Result<T> {
        if !self.writable {
            return Err(io::Error::from_raw_os_error(30));
        }
        let path = self.path(rel)?;
        f(self.fs.lock().unwrap().as_mut(), &path)
    }
}

impl MountFs for Directory {
    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        self.fs.lock().unwrap().stat(&self.path(rel).ok()?)
    }
    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        self.fs.lock().unwrap().read_at(&self.path(rel)?, off, buf)
    }
    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        let mut entries = self.fs.lock().unwrap().readdir(&self.path(rel)?)?;
        for entry in &mut entries {
            if let Some(suffix) = entry.name.strip_prefix(PREFIX) {
                entry.name = format!("{}{suffix}", super::MARKER_PREFIX);
            }
        }
        Ok(entries)
    }
    fn read_only(&self) -> bool {
        !self.writable
    }
    fn readlink(&mut self, rel: &str) -> io::Result<String> {
        self.fs.lock().unwrap().readlink(&self.path(rel)?)
    }
    fn getxattr(&mut self, rel: &str, name: &str) -> io::Result<Vec<u8>> {
        self.fs.lock().unwrap().getxattr(&self.path(rel)?, name)
    }
    fn listxattr(&mut self, rel: &str) -> io::Result<Vec<String>> {
        self.fs.lock().unwrap().listxattr(&self.path(rel)?)
    }
    fn seek_data(&mut self, rel: &str, off: u64, size: u64, hole: bool) -> io::Result<u64> {
        self.fs
            .lock()
            .unwrap()
            .seek_data(&self.path(rel)?, off, size, hole)
    }
    fn write_at(&mut self, rel: &str, off: u64, buf: &[u8]) -> io::Result<usize> {
        self.change(rel, |f, p| f.write_at(p, off, buf))
    }
    fn create(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.change(rel, |f, p| f.create(p, mode))
    }
    fn mkdir(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.change(rel, |f, p| f.mkdir(p, mode))
    }
    fn mknod(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.change(rel, |f, p| f.mknod(p, mode))
    }
    fn mkdev(&mut self, rel: &str, mode: u32, rdev: u64) -> io::Result<()> {
        self.change(rel, |f, p| f.mkdev(p, mode, rdev))
    }
    fn unlink(&mut self, rel: &str) -> io::Result<()> {
        self.change(rel, |f, p| f.unlink(p))
    }
    fn rmdir(&mut self, rel: &str) -> io::Result<()> {
        self.change(rel, |f, p| f.rmdir(p))
    }
    fn truncate(&mut self, rel: &str, len: u64) -> io::Result<()> {
        self.change(rel, |f, p| f.truncate(p, len))
    }
    fn set_times(&mut self, rel: &str, a: SetTime, m: SetTime) -> io::Result<()> {
        self.change(rel, |f, p| f.set_times(p, a, m))
    }
    fn read_accessed(
        &mut self,
        rel: &str,
        off: u64,
        buf: &mut [u8],
        atime: crate::fs::Atime,
    ) -> io::Result<usize> {
        // A layer that can't be written keeps its access times too.
        let atime = if self.writable {
            atime
        } else {
            crate::fs::Atime::Never
        };
        self.fs
            .lock()
            .unwrap()
            .read_accessed(&self.path(rel)?, off, buf, atime)
    }
    fn accessed(&mut self, rel: &str, atime: crate::fs::Atime) {
        if self.writable
            && let Ok(path) = self.path(rel)
        {
            self.fs.lock().unwrap().accessed(&path, atime);
        }
    }
    fn get_flags(&mut self, rel: &str) -> io::Result<u32> {
        self.fs.lock().unwrap().get_flags(&self.path(rel)?)
    }
    fn set_flags(&mut self, rel: &str, flags: u32, bsd: Option<u32>) -> io::Result<()> {
        self.change(rel, |f, p| f.set_flags(p, flags, bsd))
    }
    fn set_mode(&mut self, rel: &str, mode: u32) -> io::Result<()> {
        self.change(rel, |f, p| f.set_mode(p, mode))
    }
    fn set_owner(&mut self, rel: &str, uid: Option<u32>, gid: Option<u32>) -> io::Result<()> {
        self.change(rel, |f, p| f.set_owner(p, uid, gid))
    }
    fn symlink(&mut self, target: &str, linkpath: &str) -> io::Result<()> {
        self.change(linkpath, |f, p| f.symlink(target, p))
    }
    fn link(&mut self, old_rel: &str, new_rel: &str) -> io::Result<()> {
        self.change(old_rel, |f, p| f.link(p, &self.path(new_rel)?))
    }
    fn rename(&mut self, from: &str, to: &str) -> io::Result<()> {
        self.change(from, |f, p| f.rename(p, &self.path(to)?))
    }
    fn allocate(&mut self, rel: &str, off: u64, len: u64) -> io::Result<()> {
        self.change(rel, |f, p| f.allocate(p, off, len))
    }
    fn punch_hole(&mut self, rel: &str, off: u64, len: u64) -> io::Result<()> {
        self.change(rel, |f, p| f.punch_hole(p, off, len))
    }
    fn setxattr(&mut self, rel: &str, name: &str, value: &[u8]) -> io::Result<()> {
        self.change(rel, |f, p| f.setxattr(p, name, value))
    }
    fn removexattr(&mut self, rel: &str, name: &str) -> io::Result<()> {
        self.change(rel, |f, p| f.removexattr(p, name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::MountTable;

    fn setup() -> MountTable {
        let mut table = MountTable::new();
        table.mount(
            "/",
            Box::new(Overlay::new(Box::new(TmpFs::new()), Box::new(TmpFs::new()))),
        );
        for path in ["/base", "/higher", "/upper", "/work", "/merged"] {
            table.mkdir(path, 0o755).unwrap();
        }
        for (path, text) in [
            ("/base/a", "base"),
            ("/base/b", "keep"),
            ("/higher/a", "high"),
        ] {
            table.create(path, 0o644).unwrap();
            table.write_at(path, 0, text.as_bytes()).unwrap();
        }
        table
    }

    fn mount(t: &mut MountTable) {
        let fs = t
            .guest_overlay(
                &["/higher".into(), "/base".into()],
                Some(("/upper", "/work")),
            )
            .unwrap();
        t.mount_guest("/merged", Box::new(fs));
    }

    #[test]
    fn layer_order_copy_up_and_whiteouts_survive_remount() {
        let mut t = setup();
        mount(&mut t);
        assert_eq!(t.read_file("/merged/a").unwrap(), b"high");
        assert_eq!(t.read_file("/merged/b").unwrap(), b"keep");
        assert_eq!(t.stat("/work/work").unwrap().kind, NodeKind::Dir);
        t.write_at("/merged/a", 0, b"edit").unwrap();
        t.unlink("/merged/b").unwrap();
        assert_eq!(t.read_file("/base/a").unwrap(), b"base");
        assert_eq!(t.read_file("/higher/a").unwrap(), b"high");
        assert_eq!(t.read_file("/upper/a").unwrap(), b"edit");
        assert_eq!(t.read_file("/base/b").unwrap(), b"keep");
        t.unmount("/merged", false).unwrap();
        mount(&mut t);
        assert!(t.stat("/merged/b").is_none());
        assert_eq!(t.readdir("/merged").unwrap().len(), 1);
        assert_eq!(t.read_file("/merged/a").unwrap(), b"edit");
        t.create("/merged/b", 0o600).unwrap();
        assert_eq!(t.read_file("/merged/b").unwrap(), b"");
        assert_eq!(t.read_file("/base/b").unwrap(), b"keep");
    }

    #[test]
    fn refuse_aliased_workdirs_locked_writes_and_recursive_stacks() {
        let mut t = setup();
        let lower = ["/base".into()];
        assert!(t.guest_overlay(&lower, Some(("/upper", "/upper"))).is_err());
        assert!(t.guest_overlay(&lower, Some(("/base", "/work"))).is_err());
        assert!(t.guest_overlay(&lower, Some(("/upper", "/base"))).is_err());
        mount(&mut t);
        assert!(t.guest_overlay(&["/merged".into()], None).is_err());
        t.bind("/upper", "/higher", false).unwrap();
        t.set_read_only("/higher", true).unwrap();
        assert_eq!(
            t.guest_overlay(&lower, Some(("/higher", "/work")))
                .unwrap_err()
                .raw_os_error(),
            Some(30)
        );
        let readonly = t.guest_overlay(&lower, None).unwrap();
        t.mount_guest_with_mode("/merged", Box::new(readonly), true);
        assert_eq!(
            t.write_at("/merged/a", 0, b"no")
                .unwrap_err()
                .raw_os_error(),
            Some(30)
        );
        assert_eq!(t.read_file("/base/a").unwrap(), b"base");
    }
}
