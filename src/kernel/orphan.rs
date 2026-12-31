//! Open-but-unlinked files, renames under open descriptors, and `O_TMPFILE`.
//!
//! What has a file open — a descriptor ([`Fd::File`]), a mapping
//! ([`FileMap::file`]) — holds it as an [`OpenPath`], which the mount table
//! keeps pointed at the file through every rename (see `fs::mount::open`). A
//! file needs a name to be reached by, though, so without help it was gone
//! the moment its last one was — breaking one of POSIX's most used idioms:
//! create a temp file, unlink it, keep using the fd (`tmpfile()`, Python's
//! `TemporaryFile`, `multiprocessing`'s shared-memory arenas, sqlite's temp
//! databases, every "delete on close" scheme). So:
//!
//! - unlinking a file that something still has open *moves* it to a hidden
//!   name at the root of its mount (an "orphan"); the name is gone (`ENOENT`
//!   for a new open), the data lives on, and once nothing has the orphan open
//!   it is really deleted;
//! - a rename *over* an open file orphans the replaced file first;
//! - `O_TMPFILE` creates an orphan directly, and `linkat` of that one gives
//!   it a name (moving it, so the descriptor keeps writing the named file).
//!   A file whose last name went gets no other, as on Linux.
//!
//! Orphans are hidden from directory listings and from link counts. When the
//! machine ends, whatever still had them open went with it: they are deleted
//! ([`Kernel::end_orphans`]), since a filesystem may outlive it (a host
//! directory, a disk) — unless it carries on elsewhere from a snapshot, which
//! names them.
//!
//! [`FileMap::file`]: crate::vcpu::filemap::FileMap::file

use super::fsnotify::Kept;
use super::{Fd, Kernel, ServiceCtx, err, io_errno, read_path};
use crate::abi::errno::Errno;
use crate::fs::{Attrs, MountTable, NodeKind, OpenPath};
use crate::vcpu::GuestMemory;

/// The name prefix of a hidden orphan (filtered out of `getdents`).
pub(super) const ORPHAN_PREFIX: &str = ".nixvm-orphan-";

/// A file with no name but a hidden one.
#[derive(Debug)]
pub(super) struct Orphan {
    /// The hold on it that deletes it once there is no other.
    pub(super) file: OpenPath,
    /// Its device and inode.
    node: (u64, u64),
    /// Made by `O_TMPFILE` without `O_EXCL`: `linkat` may give it a name.
    pub(super) linkable: bool,
}

impl Kernel {
    /// Keep the file at `path`, a hidden name, until nothing has it open.
    /// `linkable`: with no other name, it may still get one.
    pub(super) fn add_orphan(&self, vfs: &mut MountTable, path: &str, linkable: bool) {
        let node = vfs.stat(path).map_or((0, 0), |a| (a.dev, a.inode));
        let file = vfs.open_path(path);
        self.orphans.lock().unwrap().push(Orphan {
            file,
            node,
            linkable,
        });
    }

    /// How many of the names of the file with this device and inode are
    /// hidden ones, which aren't links to the guest.
    pub(super) fn hidden_links(&self, node: (u64, u64)) -> u32 {
        let orphans = self.orphans.lock().unwrap();
        orphans.iter().filter(|o| o.node == node).count() as u32
    }

    /// `attrs` with the links the guest knows of.
    pub(super) fn seen_links(&self, mut attrs: Attrs) -> Attrs {
        if attrs.kind != NodeKind::Dir {
            let hidden = self.hidden_links((attrs.dev, attrs.inode));
            attrs.nlink = attrs.nlink.saturating_sub(hidden);
        }
        attrs
    }

    /// A fresh hidden name in directory `dir`.
    fn orphan_in(&self, dir: &str) -> String {
        let n = self
            .orphan_seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let sep = if dir.ends_with('/') { "" } else { "/" };
        format!("{dir}{sep}{ORPHAN_PREFIX}{n}")
    }

    /// Candidate homes for an orphan of `path` (a file, or for `O_TMPFILE` the
    /// directory itself): the root of its mount first — so the directory it
    /// came from can still be removed — then the directory itself, for
    /// backends with a writable subtree only (`/dev/shm` inside `/dev`).
    fn orphan_homes(&self, vfs: &mut MountTable, dir: &str) -> [String; 2] {
        let mp = vfs.mount_point_of(dir).unwrap_or_else(|| "/".to_string());
        [self.orphan_in(&mp), self.orphan_in(dir)]
    }

    /// Move file `path` to a fresh orphan name, returning it.
    fn orphan_move(&self, vfs: &mut MountTable, path: &str) -> std::io::Result<String> {
        let parent = super::parent_of(path).to_string();
        // (Of the file, which may be a mount point's own.)
        let mp = vfs.mount_point_of(path).unwrap_or_else(|| "/".to_string());
        let (root, local) = (self.orphan_in(&mp), self.orphan_in(&parent));
        let hidden = match vfs.rename(path, &root) {
            Ok(()) => root,
            Err(_) => vfs.rename(path, &local).map(|()| local)?,
        };
        self.add_orphan(vfs, &hidden, false);
        Ok(hidden)
    }

    /// Remove file `path`, which lives on for whatever has it open.
    pub(super) fn unlink_keep_open(&self, vfs: &mut MountTable, path: &str) -> std::io::Result<()> {
        if vfs.is_open(path) {
            self.orphan_move(vfs, path).map(|_| ())
        } else {
            vfs.unlink(path)
        }
    }

    /// Give the orphan at `hidden` the name `path` back: what was to take
    /// its place didn't.
    fn orphan_return(&self, vfs: &mut MountTable, hidden: &str, path: &str) {
        if vfs.rename(hidden, path).is_ok() {
            let mut orphans = self.orphans.lock().unwrap();
            orphans.retain(|o| !vfs.is_at(&o.file, path));
        }
    }

    /// Really delete every orphan nothing has open any more.
    pub(super) fn reap_orphans(&self, vfs: &mut MountTable) {
        // (Taken out first: the notifications look at the list.)
        let mut dead = Vec::new();
        self.orphans.lock().unwrap().retain_mut(|o| {
            let open = vfs.is_open_elsewhere(&o.file);
            if !open {
                dead.push(std::mem::replace(&mut o.file, "".into()));
            }
            open
        });
        for file in dead {
            // Its last holder let go: the inode goes now.
            let gone = self.fsn_orphan_going(vfs, &file);
            if vfs.unlink_open(&file).is_ok() {
                self.fsn_removed(gone, Kept::No);
            }
        }
    }

    /// The machine is over: delete every orphan, whoever had it open.
    pub(super) fn end_orphans(&self) {
        use std::sync::PoisonError;
        // (Whatever lock a panicking CPU thread may have left poisoned: the
        // names are to go all the same.)
        let mut orphans = self.orphans.lock().unwrap_or_else(PoisonError::into_inner);
        let all = std::mem::take(&mut *orphans);
        drop(orphans);
        if all.is_empty() {
            return;
        }
        let mut vfs = self.vfs.lock().unwrap_or_else(PoisonError::into_inner);
        for o in all {
            let _ = vfs.unlink_open(&o.file);
        }
    }

    /// [`Self::reap_orphans`], taking `vfs` itself (the caller holds only
    /// `sh`, which sorts first) — and only when there is anything to reap.
    pub(super) fn reap_orphans_locked(&self, cx: &ServiceCtx) {
        if self.orphans.lock().unwrap().is_empty() {
            return;
        }
        let mut vfs = self.vfs_for(cx);
        self.reap_orphans(&mut vfs);
    }

    /// `unlinkat`/`unlink`/`rmdir` with open-file semantics: a file something
    /// still has open becomes an orphan instead of disappearing.
    pub(super) fn sys_unlink_keep_open(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dirfd: i64,
        pathptr: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const AT_REMOVEDIR: u64 = 0x200;
        if flags & AT_REMOVEDIR != 0 {
            return self.sys_unlinkat(vfs, cx, dirfd, pathptr, flags, mem);
        }
        let Some(rel) = read_path(mem, pathptr) else {
            return err(Errno::EFAULT);
        };
        // An empty path names nothing (`unlink("")` is ENOENT, as CUDA
        // expects before it binds its abstract socket).
        if rel.is_empty() {
            return err(Errno::ENOENT);
        }
        let abs = self.resolve_path(vfs, cx, dirfd, &rel);
        if let Some(e) = Self::remove_with_slash(vfs, &rel, &abs, false) {
            return e;
        }
        let is_file = vfs.stat(&abs).is_some_and(|a| a.kind != NodeKind::Dir);
        if is_file && vfs.is_open(&abs) {
            let gone = self.fsn_removing(vfs, &abs);
            return match self.orphan_move(vfs, &abs) {
                Ok(_) => {
                    // Its name is gone; the inode isn't until its last close.
                    self.fsn_removed(gone, Kept::ByName);
                    0
                }
                Err(e) => io_errno(&e),
            };
        }
        self.sys_unlinkat(vfs, cx, dirfd, pathptr, flags, mem)
    }

    /// `rename`/`renameat`/`renameat2` with open-file semantics: what has
    /// the renamed node open follows it ([`MountTable::rename`]), and an open
    /// file the rename replaces lives on as an orphan.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sys_rename_keep_open(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        olddirfd: i64,
        oldptr: u64,
        newdirfd: i64,
        newptr: u64,
        flags: u64,
        mem: &GuestMemory,
    ) -> i64 {
        const RENAME_NOREPLACE: u64 = 1;
        const RENAME_EXCHANGE: u64 = 2;
        const RENAME_WHITEOUT: u64 = 4;
        if flags & !(RENAME_NOREPLACE | RENAME_EXCHANGE | RENAME_WHITEOUT) != 0
            || (flags & RENAME_EXCHANGE != 0 && flags & (RENAME_NOREPLACE | RENAME_WHITEOUT) != 0)
        {
            return err(Errno::EINVAL);
        }
        let (Some(old), Some(new)) = (read_path(mem, oldptr), read_path(mem, newptr)) else {
            return err(Errno::EFAULT);
        };
        // `.` and `..` aren't names to move or to replace (`do_renameat2`).
        let there = if flags & RENAME_NOREPLACE != 0 {
            Errno::EEXIST
        } else {
            Errno::EBUSY
        };
        if let Some(e) = self
            .dot_name(vfs, cx, olddirfd, &old, Errno::EBUSY)
            .or_else(|| self.dot_name(vfs, cx, newdirfd, &new, there))
        {
            return e;
        }
        let from = self.resolve_path(vfs, cx, olddirfd, &old);
        let to = self.resolve_path(vfs, cx, newdirfd, &new);
        if let Some(e) = Self::rename_with_slash(vfs, (&old, &from), (&new, &to), flags) {
            return e;
        }
        // Two names of one file: nothing happens to either, open or not.
        if Self::same_file(vfs, &from, &to) {
            return if flags & RENAME_NOREPLACE != 0 {
                err(Errno::EEXIST)
            } else {
                0
            };
        }
        // What watchers are told once it's done.
        let moving = self.fsn_renaming(vfs, &from, &to);
        if from == to || flags & RENAME_EXCHANGE != 0 {
            let r = self.sys_renameat(vfs, cx, olddirfd, oldptr, newdirfd, newptr, flags, mem);
            if r == 0 && flags & RENAME_EXCHANGE != 0 {
                self.fsn_renamed(moving, Kept::No, true);
            }
            return r;
        }
        // An open, non-directory target being replaced: keep it as an orphan.
        // (Not one on another mount, which the rename is refused for.)
        let mut kept = None;
        if flags & RENAME_NOREPLACE == 0
            && vfs.stat(&to).is_some_and(|a| a.kind != NodeKind::Dir)
            && vfs.stat(&from).is_some_and(|a| a.kind != NodeKind::Dir)
            && vfs.mount_point_of(&from) == vfs.mount_point_of(&to)
            && vfs.is_open(&to)
        {
            kept = self.orphan_move(vfs, &to).ok();
        }
        let r = self.sys_renameat(vfs, cx, olddirfd, oldptr, newdirfd, newptr, flags, mem);
        if r == 0 {
            let kept = if kept.is_some() {
                Kept::ByName
            } else {
                Kept::No
            };
            self.fsn_renamed(moving, kept, false);
        } else if let Some(hidden) = kept {
            self.orphan_return(vfs, &hidden, &to);
        }
        r
    }

    /// `linkat` of an orphan (an `O_TMPFILE` or unlinked file, named through
    /// `AT_EMPTY_PATH` or `/proc/self/fd/N`): give it the new name by moving
    /// it there, so the descriptor keeps writing the now-named file. `None`
    /// when `old_abs` is not an orphan; `ENOENT` when it had its last name.
    pub(super) fn link_orphan(
        &self,
        vfs: &mut MountTable,
        old_abs: &str,
        new_abs: &str,
    ) -> Option<i64> {
        let mut orphans = self.orphans.lock().unwrap();
        let i = orphans.iter().position(|o| vfs.is_at(&o.file, old_abs))?;
        if vfs.stat(new_abs).is_some() {
            return Some(err(Errno::EEXIST));
        }
        if vfs.mount_point_of(old_abs) != vfs.mount_point_of(new_abs) {
            return Some(err(Errno::EXDEV));
        }
        // (`vfs_link`: no links, and not `I_LINKABLE`.)
        if !orphans[i].linkable {
            let node = orphans[i].node;
            let hidden = orphans.iter().filter(|o| o.node == node).count() as u32;
            if vfs.stat(old_abs).is_none_or(|a| a.nlink <= hidden) {
                return Some(err(Errno::ENOENT));
            }
        }
        Some(match vfs.rename(old_abs, new_abs) {
            Ok(()) => {
                orphans.remove(i);
                drop(orphans);
                self.fsn_linked(vfs, new_abs, new_abs);
                0
            }
            Err(e) => io_errno(&e),
        })
    }

    /// `open(dir, O_TMPFILE | …, mode)`: an unnamed regular file on `dir`'s
    /// filesystem, reachable only through the returned descriptor until
    /// `linkat` names it. Must be opened for writing (`EINVAL` otherwise).
    pub(super) fn open_tmpfile(
        &self,
        vfs: &mut MountTable,
        cx: &mut ServiceCtx,
        dir: &str,
        flags: u64,
        mode: u64,
    ) -> i64 {
        const O_ACCMODE: u64 = 0o3;
        const O_CLOEXEC: u64 = 0o2000000;
        if flags & O_ACCMODE == 0 || flags & O_ACCMODE == 3 {
            return err(Errno::EINVAL);
        }
        match vfs.stat(dir) {
            Some(a) if a.kind == NodeKind::Dir => {}
            Some(_) => return err(Errno::ENOTDIR),
            None => return err(Errno::ENOENT),
        }
        let [root, local] = self.orphan_homes(vfs, dir);
        let mode = (mode & 0o7777) as u32 & !cx.cur.umask;
        let hidden = match vfs.create(&root, mode) {
            Ok(()) => root,
            Err(_) => match vfs.create(&local, mode) {
                Ok(()) => local,
                Err(e) => return io_errno(&e),
            },
        };
        self.own_new_node(vfs, cx, &hidden);
        self.add_orphan(vfs, &hidden, flags & super::namei::O_EXCL == 0);
        let fd = cx.cur.fds.alloc(Fd::File {
            path: vfs.open_path(&hidden),
            offset: super::FileOffset::new(0),
            readable: flags & O_ACCMODE == 2,
            writable: true,
        });
        cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
        i64::from(fd)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testutil::{BASE, call, e, put_str, setup};
    use crate::abi::arch::Sysno;
    use crate::abi::errno::Errno;

    const AT_FDCWD: u64 = (-100i64) as u64;

    #[test]
    fn unlinked_open_file_keeps_working_and_is_reaped_on_close() {
        let (k, mut mem, mut v, mut cx) = setup();
        let (path, buf) = (BASE, BASE + 0x1000);
        put_str(&mut mem, path, "/t");
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, path, 0o102, 0o600, 0, 0],
        ) as u64;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Unlinkat,
                [AT_FDCWD, path, 0, 0, 0, 0]
            ),
            0
        );
        // The name is gone…
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Openat,
                [AT_FDCWD, path, 0, 0, 0, 0]
            ),
            e(Errno::ENOENT)
        );
        // …but the descriptor still works (ftruncate, write, read).
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Ftruncate,
                [fd, 4, 0, 0, 0, 0]
            ),
            0
        );
        mem.write(buf, b"data").unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Pwrite64,
                [fd, buf, 4, 0, 0, 0]
            ),
            4
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Pread64,
                [fd, buf + 8, 4, 0, 0, 0]
            ),
            4
        );
        assert_eq!(mem.read_vec(buf + 8, 4).unwrap(), b"data");
        // The orphan is invisible to getdents of the root.
        put_str(&mut mem, BASE + 0x100, "/");
        let d = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, BASE + 0x100, 0, 0, 0, 0],
        ) as u64;
        let n = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Getdents64,
            [d, buf, 4096, 0, 0, 0],
        ) as usize;
        let listing = mem.read_vec(buf, n).unwrap();
        assert!(!listing.windows(6).any(|w| w == b"nixvm-"), "orphan hidden");
        assert_eq!(k.orphans.lock().unwrap().len(), 1);
        // Closing the last descriptor deletes it.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Close,
                [fd, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert!(k.orphans.lock().unwrap().is_empty());
    }

    #[test]
    fn renames_carry_descriptors_and_tmpfile_links() {
        let (k, mut mem, mut v, mut cx) = setup();
        let (a, b, buf) = (BASE, BASE + 0x100, BASE + 0x1000);
        put_str(&mut mem, a, "/a");
        put_str(&mut mem, b, "/b");
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, a, 0o102, 0o600, 0, 0],
        ) as u64;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Renameat,
                [AT_FDCWD, a, AT_FDCWD, b, 0, 0]
            ),
            0
        );
        mem.write(buf, b"xy").unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [fd, buf, 2, 0, 0, 0]
            ),
            2
        );
        // O_TMPFILE (0o20040000 on arm64, with O_RDWR) in /, then link it as /c.
        put_str(&mut mem, a, "/");
        let t = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, a, 0o20_040_002, 0o600, 0, 0],
        );
        assert!(t >= 0, "{t}");
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [t as u64, buf, 2, 0, 0, 0]
            ),
            2
        );
        put_str(&mut mem, a, "");
        put_str(&mut mem, b, "/c");
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Linkat,
                [t as u64, a, AT_FDCWD, b, 0x1000, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [t as u64, buf, 2, 0, 0, 0]
            ),
            2
        );
        let c = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, b, 0, 0, 0, 0],
        ) as u64;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Read,
                [c, buf + 16, 8, 0, 0, 0]
            ),
            4
        );
        // O_TMPFILE read-only is EINVAL.
        put_str(&mut mem, a, "/");
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Openat,
                [AT_FDCWD, a, 0o20_040_000, 0o600, 0, 0]
            ),
            e(Errno::EINVAL)
        );
    }

    #[test]
    fn orphans_inside_a_writable_subtree_stay_in_it() {
        // /dev/shm is a writable tmpfs inside the read-only /dev mount: the
        // orphan can't go to /dev's root, so it stays in /dev/shm.
        let (k, mut mem, mut v, mut cx) = setup();
        k.vfs
            .lock()
            .unwrap()
            .mount("/dev", Box::new(crate::fs::DevFs::new()));
        let path = BASE;
        put_str(&mut mem, path, "/dev/shm/pym-1");
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, path, 0o102, 0o600, 0, 0],
        ) as u64;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Unlinkat,
                [AT_FDCWD, path, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Ftruncate,
                [fd, 4096, 0, 0, 0, 0]
            ),
            0
        );
        let o = k.orphans.lock().unwrap()[0].file.get();
        assert!(o.starts_with("/dev/shm/.nixvm-orphan-"), "{o}");
    }

    #[test]
    fn dup_and_fork_copies_share_the_file_offset() {
        let (k, mut mem, mut v, mut cx) = setup();
        let (path, buf) = (BASE, BASE + 0x1000);
        put_str(&mut mem, path, "/o");
        let fd = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, path, 0o102, 0o600, 0, 0],
        ) as u64;
        let d = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Dup,
            [fd, 0, 0, 0, 0, 0],
        ) as u64;
        mem.write(buf, b"abc").unwrap();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [fd, buf, 3, 0, 0, 0]
            ),
            3
        );
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Write,
                [d, buf, 3, 0, 0, 0]
            ),
            3
        );
        // Both wrote at the shared position: 6 bytes, and both see it.
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Lseek,
                [fd, 0, 1, 0, 0, 0]
            ),
            6
        );
        // A forked table's copy shares it too (the table is cloned).
        let child = cx.cur.fds.clone();
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Lseek,
                [d, 1, 0, 0, 0, 0]
            ),
            1
        );
        let Some(super::Fd::File { offset, .. }) = child.get(fd as i32) else {
            panic!("not a file");
        };
        assert_eq!(offset.get(), 1);
        // kcmp(KCMP_FILE) sees the dup as the same file, a fresh open as not.
        let other = call(
            &k,
            &mut cx,
            &mut mem,
            &mut v,
            Sysno::Openat,
            [AT_FDCWD, path, 2, 0, 0, 0],
        ) as u64;
        assert_eq!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Kcmp,
                [1, 1, 0, fd, d, 0]
            ),
            0
        );
        assert_ne!(
            call(
                &k,
                &mut cx,
                &mut mem,
                &mut v,
                Sysno::Kcmp,
                [1, 1, 0, fd, other, 0]
            ),
            0
        );
    }
}
