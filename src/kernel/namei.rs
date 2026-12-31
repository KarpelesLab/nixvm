//! What an `open` asks for and which node its path comes to: Linux's
//! `build_open_flags` (`fs/open.c`) and the walk of `path_openat`
//! (`fs/namei.c`), for `open`, `openat` and `openat2` alike.
//!
//! What matters is mostly the last component. A symlink there is followed
//! unless `O_NOFOLLOW` or `O_CREAT | O_EXCL` says not to, and a link that
//! isn't followed is what the open then has in hand: no directory
//! (`O_DIRECTORY` is `ENOTDIR`), and nothing to read (`ELOOP`) except by
//! `O_PATH`, which opens the link itself. A slash after it, in the path or in
//! the target of a link followed to it, asks for a directory and follows the
//! link whatever the flags say.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::perm::{MAY_EXEC, MAY_WRITE, Who, parent_of};
use super::{AT_FDCWD, Fd, Kernel, ServiceCtx, err, io_errno};
use crate::abi::Arch;
use crate::abi::errno::Errno;
use crate::fs::mount::SharedFs;
use crate::fs::{Attrs, MountFs, MountTable, NodeKind, OpenPath, ProcExtra, ProcFs};

pub(super) const O_ACCMODE: u64 = 0o3;
pub(super) const O_CREAT: u64 = 0o100;
pub(super) const O_EXCL: u64 = 0o200;
pub(super) const O_TRUNC: u64 = 0o1000;
pub(super) const O_CLOEXEC: u64 = 0o2_000_000;
pub(super) const O_PATH: u64 = 0o10_000_000;
/// The `__O_TMPFILE` bit alone (`O_TMPFILE` has `O_DIRECTORY` with it).
pub(super) const O_TMPFILE: u64 = 0o20_000_000;
/// Every `O_*` bit either arch defines (the arch-specific four —
/// `O_DIRECT`/`O_LARGEFILE`/`O_DIRECTORY`/`O_NOFOLLOW` — occupy the same four
/// bit positions on both, just permuted).
const VALID_O: u64 = O_ACCMODE | 0o37_777_700;

const RESOLVE_NO_XDEV: u64 = 0x01;
const RESOLVE_NO_MAGICLINKS: u64 = 0x02;
const RESOLVE_NO_SYMLINKS: u64 = 0x04;
const RESOLVE_BENEATH: u64 = 0x08;
const RESOLVE_IN_ROOT: u64 = 0x10;
const RESOLVE_CACHED: u64 = 0x20;
const VALID_RESOLVE: u64 = 0x3f;

/// `MAXSYMLINKS`.
const MAX_LINKS: u32 = 40;

/// An open's flags, mode and `RESOLVE_*` restrictions, found consistent.
#[derive(Clone, Copy, Debug)]
pub(super) struct OpenHow {
    pub flags: u64,
    pub mode: u64,
    resolve: u64,
    /// `O_DIRECTORY`.
    pub directory: bool,
    /// Whether a symlink as the last component is followed.
    pub follow: bool,
    /// Whether the last name may be missing, for the call to make it.
    missing_ok: bool,
}

impl OpenHow {
    /// `open` and `openat`: bits that mean nothing are dropped, and so is all
    /// that `O_PATH` has no use for (`build_open_how`).
    pub fn of_open(arch: Arch, flags: u64, mode: u64) -> Result<Self, i64> {
        let (o_directory, o_nofollow) = Self::arch_flags(arch);
        let mut flags = flags & VALID_O;
        if flags & O_PATH != 0 {
            flags &= O_PATH | o_directory | o_nofollow | O_CLOEXEC;
        }
        let creates = flags & (O_CREAT | O_TMPFILE) != 0;
        let mode = if creates { mode & 0o7777 } else { 0 };
        Self::of_openat2(arch, flags, mode, 0)
    }

    /// `openat2`, which refuses what `openat` ignores (`build_open_flags`).
    pub fn of_openat2(arch: Arch, flags: u64, mode: u64, resolve: u64) -> Result<Self, i64> {
        let (o_directory, o_nofollow) = Self::arch_flags(arch);
        let creates = flags & (O_CREAT | O_TMPFILE) != 0;
        let directory = flags & o_directory != 0;
        let bad = flags & !VALID_O != 0
            || resolve & !VALID_RESOLVE != 0
            || resolve & RESOLVE_BENEATH != 0 && resolve & RESOLVE_IN_ROOT != 0
            || mode & !0o7777 != 0
            || !creates && mode != 0
            // Neither makes a directory, though it once made a file.
            || directory && flags & O_CREAT != 0
            || flags & O_TMPFILE != 0 && (!directory || flags & O_ACCMODE == 0)
            || flags & O_PATH != 0
                && flags & !(O_PATH | o_directory | o_nofollow | O_CLOEXEC) != 0;
        if bad {
            return Err(err(Errno::EINVAL));
        }
        // RESOLVE_CACHED promises a lookup that needs no I/O; anything that
        // would modify the filesystem can't honor that.
        if resolve & RESOLVE_CACHED != 0 && flags & (O_CREAT | O_TRUNC | O_TMPFILE) != 0 {
            return Err(err(Errno::EAGAIN));
        }
        let excl = flags & O_CREAT != 0 && flags & O_EXCL != 0;
        Ok(Self {
            flags,
            mode,
            resolve,
            directory,
            follow: flags & o_nofollow == 0 && !excl,
            missing_ok: flags & O_CREAT != 0,
        })
    }

    /// A lookup for some other call: of the link a path ends in, or of what
    /// that leads to if `follow`. A missing last name is not an error.
    pub fn of_lookup(follow: bool) -> Self {
        Self {
            flags: 0,
            mode: 0,
            resolve: 0,
            directory: false,
            follow,
            missing_ok: true,
        }
    }

    /// `(O_DIRECTORY, O_NOFOLLOW)`, which each arch numbers its own way:
    /// arm64's values for them are x86-64's `O_DIRECT` and `O_LARGEFILE`.
    fn arch_flags(arch: Arch) -> (u64, u64) {
        match arch {
            Arch::X86_64 => (0o200_000, 0o400_000),
            Arch::Aarch64 => (0o40_000, 0o100_000),
        }
    }

    pub fn has(&self, flag: u64) -> bool {
        self.flags & flag != 0
    }

    /// Whether the walk is confined in some way (`RESOLVE_*`), so that what an
    /// unconfined walk of the path passes through says nothing about it.
    pub fn restricted(&self) -> bool {
        self.resolve & !RESOLVE_CACHED != 0
    }

    /// What the open says of the node its walk found, before asking anything
    /// of the node itself (`do_open`, `may_open`).
    pub fn check_found(&self, at: &Opening) -> Result<(), i64> {
        let kind = at.node.as_ref().map(|a| a.kind);
        let there = kind.is_some() || at.fd.is_some();
        let is_dir = kind == Some(NodeKind::Dir);
        if self.has(O_CREAT) && there {
            if self.has(O_EXCL) {
                return Err(err(Errno::EEXIST));
            }
            if is_dir {
                return Err(err(Errno::EISDIR));
            }
        }
        if there && at.directory && !is_dir {
            return Err(err(Errno::ENOTDIR));
        }
        if self.has(O_PATH | O_TMPFILE) {
            return Ok(());
        }
        if kind == Some(NodeKind::Symlink) {
            return Err(err(Errno::ELOOP));
        }
        if is_dir && self.has(O_ACCMODE | O_TRUNC) {
            return Err(err(Errno::EISDIR));
        }
        Ok(())
    }
}

/// What an open's path came to ([`Kernel::open_lookup`]).
#[derive(Debug)]
pub(super) struct Opening {
    /// The node's own path: no symlink among its directories, and a symlink
    /// itself only if it wasn't to be followed.
    pub path: String,
    /// The node, or `None` for a missing name that the call may make.
    pub node: Option<Attrs>,
    /// Instead of a node, a descriptor of the caller's that has no path (a
    /// pipe, a terminal), reached by its `/proc/self/fd/N`.
    pub fd: Option<i32>,
    /// It has to be a directory: by `O_DIRECTORY`, or by a slash after it.
    pub directory: bool,
    /// The node as the caller holds it, if it has been removed: `path` leads
    /// nowhere then.
    pub gone: Option<OpenPath>,
}

impl Opening {
    fn at(path: String, node: Option<Attrs>, directory: bool) -> Self {
        Self {
            path,
            node,
            fd: None,
            directory,
            gone: None,
        }
    }

    /// [`Self::at`] what the caller holds as `held`, if it's there or has been
    /// removed since.
    fn held(vfs: &mut MountTable, held: &OpenPath, directory: bool) -> Option<Self> {
        let path = held.to_string();
        let removed = held.removed();
        let gone = removed.is_some().then(|| held.clone());
        let node = removed.or_else(|| vfs.stat(&path))?;
        Some(Self {
            gone,
            ..Self::at(path, Some(node), directory)
        })
    }
}

/// `dir`, if it has been removed.
fn if_gone(dir: &OpenPath) -> Option<OpenPath> {
    dir.removed().is_some().then(|| dir.clone())
}

/// The last component of a path, for a call that acts on a name rather than
/// on what is there (Linux's `LAST_*`).
#[derive(Debug, PartialEq, Eq)]
enum Last {
    Norm(String),
    Dot,
    DotDot,
    /// None: the path is all slashes.
    Root,
}

/// A name in a directory that is there and may be searched
/// (`filename_parentat`).
struct Name {
    /// The directory's own path, and it.
    dir: String,
    node: Attrs,
    /// It has been removed, so nothing is in it, nor can be.
    gone: bool,
    last: Last,
    /// A slash follows the name.
    slash: bool,
}

/// What a lookup needs before it can say what a path comes to, or where the
/// call is answered instead. The lookup fails, the caller lets go of its locks
/// and the dispatcher ([`Kernel::dispatch_layers`]) sees to it: the task list,
/// which a `/proc` is made from, sorts before the mount table.
#[derive(Debug)]
pub(super) enum Detour {
    /// It came to `/proc`, whose view for this caller isn't prepared; or to
    /// this part of it, which the view was made without. The call runs again.
    Proc(Option<ProcExtra>),
    /// It came to the namespace this `/proc/<pid>/ns` link is, or reads it.
    Ns(String),
    /// It opens a file of a cgroup, whose counts are to be brought up to date
    /// first. The call runs again.
    Cgroup,
    /// It opens the memory of this process (`/proc/<who>/mem`).
    Mem(String),
}

/// `NAME_MAX`.
const NAME_MAX: usize = 255;

/// The names of `p`, last first, as a stack to take them from.
fn names(p: &str) -> impl Iterator<Item = String> + '_ {
    p.split('/')
        .rev()
        .filter(|c| !c.is_empty())
        .map(str::to_string)
}

fn join(dir: &str, name: &str) -> String {
    if dir == "/" {
        format!("/{name}")
    } else {
        format!("{dir}/{name}")
    }
}

/// Whether the symlink at `rel` in a procfs is a "magic" one, which leads to
/// an object a task holds rather than to a path. (`self` and `thread-self`
/// are ordinary links.)
fn is_magic_link(rel: &str) -> bool {
    let mut up = rel.rsplit('/');
    matches!(up.next(), Some("exe" | "cwd" | "root"))
        || matches!(up.next(), Some("fd" | "ns" | "map_files"))
}

fn is_dir(a: &Attrs) -> bool {
    a.kind == NodeKind::Dir
}

impl Kernel {
    /// Note that the lookup under way can't go on before `why` is seen to, and
    /// the error it is to return.
    pub(super) fn detour(cx: &ServiceCtx, why: Detour) -> i64 {
        cx.detour.set(Some(why));
        err(Errno::EAGAIN)
    }

    /// Whether what was just looked up is so: not if it was in a `/proc` that
    /// is still to be prepared for this caller, or a part of it that is.
    pub(super) fn proc_seen(&self, cx: &ServiceCtx) -> Result<(), i64> {
        if !cx.on_demand {
            return Ok(());
        }
        let wanted = match &cx.proc_view {
            Some(view) => {
                let mut view = view.lock().unwrap();
                match view.as_procfs_mut().and_then(ProcFs::take_wanted) {
                    None => return Ok(()),
                    extra => extra,
                }
            }
            None if self.unseen_proc.asked() => None,
            None => return Ok(()),
        };
        Err(Self::detour(cx, Detour::Proc(wanted)))
    }

    /// Whether a `/proc` magic link has been read since this was last asked.
    fn read_magic(cx: &ServiceCtx) -> bool {
        cx.proc_view.as_ref().is_some_and(|view| {
            let mut view = view.lock().unwrap();
            view.as_procfs_mut().is_some_and(ProcFs::take_read_magic)
        })
    }

    /// Walk `rel` from `dirfd` to what `how` is to open. Fails as the walk
    /// does: a component that is missing or no directory, or a directory the
    /// caller may not search, too many links, a step one of the `RESOLVE_*`
    /// flags forbids. What the open makes of the node found is
    /// [`OpenHow::check_found`]'s to say.
    pub(super) fn open_lookup(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        rel: &str,
        how: &OpenHow,
    ) -> Result<Opening, i64> {
        let who = self.fs_who(cx);
        self.lookup_as(vfs, cx, &who, dirfd, rel, how)
    }

    /// [`Self::open_lookup`], searching directories as `who`.
    pub(super) fn lookup_as(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        who: &Who<'_>,
        dirfd: i64,
        rel: &str,
        how: &OpenHow,
    ) -> Result<Opening, i64> {
        if cx.on_demand && cx.proc_view.is_none() {
            self.unseen_proc.asked();
        }
        let found = self.walk(vfs, cx, who, dirfd, rel, how);
        self.proc_seen(cx)?;
        found
    }

    fn walk(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        who: &Who<'_>,
        dirfd: i64,
        rel: &str,
        how: &OpenHow,
    ) -> Result<Opening, i64> {
        let task_root = vfs.join_root("/");
        // Where the walk starts, and that directory if it has been removed: a
        // path to it (`gone`, for as long as the walk is there) is then none.
        let (base, base_gone) = if rel.starts_with('/') && how.resolve & RESOLVE_IN_ROOT == 0 {
            if how.resolve & RESOLVE_BENEATH != 0 {
                return Err(err(Errno::EXDEV));
            }
            (task_root.clone(), if_gone(&cx.cur.root))
        } else if dirfd == AT_FDCWD {
            (cx.cur.cwd.to_string(), if_gone(&cx.cur.cwd))
        } else {
            match cx.cur.fds.get(dirfd as i32) {
                Some(Fd::Dir { path, .. }) => (path.to_string(), if_gone(path)),
                Some(_) => return Err(err(Errno::ENOTDIR)),
                None => return Err(err(Errno::EBADF)),
            }
        };
        let restricted = how.restricted();
        let exempt = who.exempt();
        // `/proc/self/` as the directory it leads to, which most paths into a
        // `/proc` start with, and what the caller holds there itself.
        let through;
        let rel = match self.past_proc_self(vfs, cx, rel).filter(|_| !restricted) {
            Some((pid, tail)) => {
                if how.follow
                    && !tail.ends_with('/')
                    && let Some(OwnLink::Path(path)) = self.own_link(cx, &format!("{pid}/{tail}"))
                    && let Some(at) = Opening::held(vfs, &path, how.directory)
                {
                    return Ok(at);
                }
                through = format!("/proc/{pid}/{tail}");
                through.as_str()
            }
            None => rel,
        };
        // Most opens: a plain path to something that is there and is no link,
        // by a caller that may search every directory.
        let plain = |c: &str| c != ".." && c != "." && c.len() <= NAME_MAX;
        if exempt
            && !restricted
            && base_gone.is_none()
            && !rel.ends_with('/')
            && rel.split('/').all(plain)
        {
            let abs = super::path::normalize(&format!("{base}/{rel}"));
            Self::read_magic(cx);
            match vfs.stat(&abs) {
                // (A magic link's text only tells of what it leads to.)
                _ if Self::read_magic(cx) => {}
                Some(a) if a.kind != NodeKind::Symlink || !how.follow => {
                    return Ok(Opening::at(vfs.canonical(&abs), Some(a), how.directory));
                }
                // Simply missing, as most of a search path's are.
                None if vfs.is_real_dir(parent_of(&abs)) => {
                    return if how.missing_ok {
                        Ok(Opening::at(abs, None, how.directory))
                    } else {
                        Err(err(Errno::ENOENT))
                    };
                }
                _ => {}
            }
        }

        // `..` stops at the caller's root, or at `base` if that confines the
        // walk. A `base` outside the root (a cwd from before `chroot`) keeps
        // resolving where it is.
        let scoped = how.resolve & (RESOLVE_BENEATH | RESOLVE_IN_ROOT) != 0;
        let floor = if scoped {
            base.clone()
        } else if Self::strip_root(&task_root, &base).is_some() {
            task_root.clone()
        } else {
            "/".to_string()
        };
        let mount = (how.resolve & RESOLVE_NO_XDEV != 0).then(|| vfs.mount_point_of(&base));
        let same_mount = |vfs: &mut MountTable, at: &str| match &mount {
            Some(m) if vfs.mount_point_of(at) != *m => Err(err(Errno::EXDEV)),
            _ => Ok(()),
        };

        // Where the walk has got to, a directory (and what it is, if that's
        // known), and what's left of it.
        let mut cur = base;
        let mut gone = base_gone.clone();
        let mut here: Option<Attrs> = None;
        let mut todo: Vec<String> = names(rel).collect();
        // Whether a slash follows the last name of `todo`.
        let mut slash = rel.ends_with('/');
        let mut directory = how.directory;
        let mut follow = how.follow;
        let mut links = 0;
        while let Some(name) = todo.pop() {
            if !exempt {
                let dir = match &gone {
                    Some(dir) => dir.removed(),
                    None => here.take().or_else(|| vfs.stat(&cur)),
                };
                if dir.is_some_and(|a| !who.permission(&a, MAY_EXEC)) {
                    return Err(err(Errno::EACCES));
                }
            }
            if name == "." {
                continue;
            }
            if name == ".." {
                if cur == floor {
                    if how.resolve & RESOLVE_BENEATH != 0 {
                        return Err(err(Errno::EXDEV));
                    }
                } else if let Some(dir) = gone.as_ref().and_then(OpenPath::parent) {
                    // Wherever that is now, or gone too.
                    cur = dir.to_string();
                    gone = if_gone(&dir);
                    same_mount(vfs, &cur)?;
                } else {
                    gone = None;
                    cur.truncate(cur.rfind('/').unwrap_or(0));
                    if cur.is_empty() {
                        cur.push('/');
                    }
                    same_mount(vfs, &cur)?;
                }
                continue;
            }
            // Go straight to the last name's directory if it's simply there.
            if exempt
                && !restricted
                && gone.is_none()
                && !todo.is_empty()
                && todo.iter().all(|c| c != "..")
            {
                let dirs = todo[1..].iter().rev().filter(|c| *c != ".");
                let dir = dirs.fold(join(&cur, &name), |d, c| join(&d, c));
                if vfs.is_real_dir(&dir) {
                    cur = dir;
                    todo.truncate(1);
                    continue;
                }
            }
            let last = todo.is_empty();
            if last && slash {
                // open(2) can't make the directory "name/" asks for, whether
                // or not something is there.
                if how.has(O_CREAT) {
                    return Err(err(Errno::EISDIR));
                }
                directory = true;
                follow = true;
            }
            if gone.is_some() {
                return Err(err(Errno::ENOENT));
            }
            if name.len() > NAME_MAX {
                return Err(err(Errno::ENAMETOOLONG));
            }
            let at = join(&cur, &name);
            let Some(node) = vfs.stat(&at) else {
                return if last && how.missing_ok {
                    Ok(Opening::at(at, None, directory))
                } else {
                    Err(err(Errno::ENOENT))
                };
            };
            same_mount(vfs, &at)?;
            if node.kind != NodeKind::Symlink || last && !follow {
                if last {
                    return Ok(Opening::at(at, Some(node), directory));
                }
                if !is_dir(&node) {
                    return Err(err(Errno::ENOTDIR));
                }
                cur = at;
                here = Some(node);
                continue;
            }

            links += 1;
            if links > MAX_LINKS || how.resolve & RESOLVE_NO_SYMLINKS != 0 {
                return Err(err(Errno::ELOOP));
            }
            let magic = vfs
                .proc_path(&at)
                .filter(|p| is_magic_link(p))
                .map(str::to_string);
            if let Some(rel) = magic {
                if how.resolve & RESOLVE_NO_MAGICLINKS != 0 {
                    return Err(err(Errno::ELOOP));
                }
                if scoped {
                    return Err(err(Errno::EXDEV));
                }
                if rel.rsplit('/').nth(1) == Some("ns") {
                    // A namespace, which is no directory.
                    return Err(if !last || directory {
                        err(Errno::ENOTDIR)
                    } else {
                        Self::detour(cx, Detour::Ns(rel))
                    });
                }
                // What the caller holds itself, by what that is now, and
                // what others do that has no name.
                let to = self.own_link(cx, &rel);
                if let Some(to) = to.or_else(|| Self::held_link(cx, &rel)) {
                    let path = match to {
                        OwnLink::Path(path) => path,
                        OwnLink::Fd(n) if last => {
                            return Ok(Opening {
                                fd: Some(n),
                                ..Opening::at(at, None, directory)
                            });
                        }
                        OwnLink::Fd(_) => return Err(err(Errno::ENOTDIR)),
                    };
                    let to = Opening::held(vfs, &path, directory);
                    let to = to.ok_or_else(|| err(Errno::ENOENT))?;
                    same_mount(vfs, &to.path)?;
                    if last {
                        // The very node, a link opened by `O_PATH` included:
                        // nothing more is followed.
                        return Ok(to);
                    }
                    if !to.node.as_ref().is_some_and(is_dir) {
                        return Err(err(Errno::ENOTDIR));
                    }
                    (cur, here, gone) = (to.path, to.node, to.gone);
                    continue;
                }
            }
            let target = vfs.readlink(&at).map_err(|e| io_errno(&e))?;
            if target.starts_with('/') {
                if how.resolve & RESOLVE_BENEATH != 0 {
                    return Err(err(Errno::EXDEV));
                }
                // From the caller's root, not the namespace's.
                (cur, gone) = if scoped {
                    (floor.clone(), base_gone.clone())
                } else {
                    (task_root.clone(), if_gone(&cx.cur.root))
                };
                same_mount(vfs, &cur)?;
            }
            if last {
                slash = target.ends_with('/');
            }
            todo.extend(names(&target));
        }
        // The path ended in `.`, `..` or the root: a directory, if it's
        // still there, or the caller has it still.
        if let Some(dir) = gone {
            return Opening::held(vfs, &dir, directory).ok_or_else(|| err(Errno::ENOENT));
        }
        let node = vfs.stat(&cur).ok_or_else(|| err(Errno::ENOENT))?;
        Ok(Opening::at(cur, Some(node), directory))
    }

    /// For `/proc/self/<tail>` on a procfs mounted there: the number of the
    /// caller's process in it, and the tail.
    fn past_proc_self<'a>(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        rel: &'a str,
    ) -> Option<(i32, &'a str)> {
        let tail = rel.strip_prefix("/proc/self/")?;
        cx.proc_view.as_ref()?;
        let link = vfs.join_root("/proc/self");
        let pid = self.visible_pid(cx, cx.cur.tgid);
        (pid > 0 && vfs.proc_path(&link) == Some("self")).then_some((pid, tail))
    }

    /// The file with no name that the magic link `rel` of another task leads
    /// to, once the view of `/proc` has that task.
    fn held_link(cx: &ServiceCtx, rel: &str) -> Option<OwnLink> {
        let mut view = cx.proc_view.as_ref()?.lock().unwrap();
        view.as_procfs_mut()?.held(rel).map(OwnLink::Path)
    }

    /// What the magic link `rel` of a procfs leads to, if it's the caller's
    /// own `/proc/<pid>/{exe,cwd,root,fd/N}`.
    fn own_link(&self, cx: &ServiceCtx, rel: &str) -> Option<OwnLink> {
        let (pid, tail) = rel.split_once('/')?;
        if pid.parse::<i32>().ok()? != self.visible_pid(cx, cx.cur.tgid) {
            return None;
        }
        // `thread-self` leads to `<tgid>/task/<tid>`.
        let tail = match tail.strip_prefix("task/") {
            Some(task) => {
                let (tid, tail) = task.split_once('/')?;
                if tid.parse::<i32>().ok()? != self.visible_pid(cx, cx.cur.pid) {
                    return None;
                }
                tail
            }
            None => tail,
        };
        let path = match tail {
            "exe" => cx.cur.exe_path().as_str().into(),
            "cwd" => cx.cur.cwd.clone(),
            "root" => cx.cur.root.clone(),
            _ => {
                let n = tail.strip_prefix("fd/")?.parse().ok()?;
                match cx.cur.fds.get(n)? {
                    Fd::File { path, .. } | Fd::Dir { path, .. } => path.clone(),
                    _ => return Some(OwnLink::Fd(n)),
                }
            }
        };
        (!path.get().is_empty()).then_some(OwnLink::Path(path))
    }

    /// The node a call other than an open acts on: what `rel` leads to if
    /// `follow`, else the link it ends in. A path ending in `/` names a
    /// directory, so its last link is followed whatever `follow` says
    /// (`lstat("link/")` is the directory) and what isn't one is `ENOTDIR`.
    /// It is there: a node, or a descriptor of the caller's.
    pub(super) fn node_at(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        rel: &str,
        follow: bool,
    ) -> Result<Opening, i64> {
        let who = self.fs_who(cx);
        self.node_as(vfs, cx, &who, dirfd, rel, follow)
    }

    /// [`Self::node_at`], searching directories as `who`.
    pub(super) fn node_as(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        who: &Who<'_>,
        dirfd: i64,
        rel: &str,
        follow: bool,
    ) -> Result<Opening, i64> {
        let mut how = OpenHow::of_lookup(follow);
        how.missing_ok = false;
        let at = self.lookup_as(vfs, cx, who, dirfd, rel, &how)?;
        if at.directory && !at.node.as_ref().is_some_and(is_dir) {
            return Err(err(Errno::ENOTDIR));
        }
        Ok(at)
    }

    /// The path of what [`Self::node_at`] finds; `None` for a descriptor of
    /// the caller's that has none (a pipe).
    pub(super) fn file_at(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        rel: &str,
        follow: bool,
    ) -> Result<Option<String>, i64> {
        let at = self.node_at(vfs, cx, dirfd, rel, follow)?;
        Ok(at.fd.is_none().then_some(at.path))
    }

    /// The path of what [`Self::node_at`] finds, or of a last name that is
    /// missing, which is left to the caller.
    pub(super) fn lookup_at(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        rel: &str,
        follow: bool,
    ) -> Result<String, i64> {
        let at = self.open_lookup(vfs, cx, dirfd, rel, &OpenHow::of_lookup(follow))?;
        let there = at.fd.is_some() || at.node.is_some();
        if at.directory && there && !at.node.as_ref().is_some_and(is_dir) {
            return Err(err(Errno::ENOTDIR));
        }
        Ok(at.path)
    }

    /// The program `rel` names, for `execve` or a script's `#!` line: a node
    /// that is no symlink. Whether it's a file the caller may run is for
    /// loading it to find out.
    pub(super) fn exec_lookup(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        rel: &str,
        follow: bool,
    ) -> Result<String, i64> {
        let at = self.node_at(vfs, cx, dirfd, rel, follow)?;
        match at.node {
            None => Err(err(Errno::EACCES)), // a pipe, a terminal
            Some(a) if a.kind == NodeKind::Symlink => Err(err(Errno::ELOOP)),
            Some(_) => Ok(at.path),
        }
    }

    /// Find the directory `rel` names something in, from `dirfd`
    /// (`filename_parentat`).
    fn name_at(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        rel: &str,
    ) -> Result<Name, i64> {
        if rel.is_empty() {
            return Err(err(Errno::ENOENT)); // `getname`
        }
        let name = rel.trim_end_matches('/');
        let (dir, last) = match name.rfind('/') {
            Some(i) => (name[..i].trim_end_matches('/'), &name[i + 1..]),
            None if name.is_empty() => ("/", ""),
            None => (".", name),
        };
        let last = match last {
            "" => Last::Root,
            "." => Last::Dot,
            ".." => Last::DotDot,
            _ => Last::Norm(last.to_string()),
        };
        let dir = if dir.is_empty() { "/" } else { dir };
        let who = self.fs_who(cx);
        let how = OpenHow {
            directory: true,
            missing_ok: false,
            ..OpenHow::of_lookup(true)
        };
        let at = self.lookup_as(vfs, cx, &who, dirfd, dir, &how)?;
        let Some(node) = at.node.filter(is_dir) else {
            return Err(err(Errno::ENOTDIR));
        };
        if !who.exempt() && !who.permission(&node, MAY_EXEC) {
            return Err(err(Errno::EACCES));
        }
        Ok(Name {
            dir: at.path,
            node,
            gone: at.gone.is_some(),
            last,
            slash: name.len() < rel.len(),
        })
    }

    /// What is at `name` in the directory of `at`, and its path.
    fn entry(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        at: &Name,
        name: &str,
    ) -> Result<(String, Option<Attrs>), i64> {
        if at.gone {
            return Err(err(Errno::ENOENT));
        }
        if name.len() > NAME_MAX {
            return Err(err(Errno::ENAMETOOLONG));
        }
        let path = join(&at.dir, name);
        let node = vfs.stat(&path);
        self.proc_seen(cx)?;
        Ok((path, node))
    }

    /// The path of the new name `rel` from `dirfd`, for a call that makes a
    /// node (`filename_create`, `may_create`): `EEXIST` if it's taken. A slash
    /// after it is for a directory (`mkdir`) only.
    pub(super) fn name_to_make(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        rel: &str,
        directory: bool,
    ) -> Result<String, i64> {
        let at = self.name_at(vfs, cx, dirfd, rel)?;
        let Last::Norm(name) = &at.last else {
            return Err(err(Errno::EEXIST));
        };
        let (path, node) = self.entry(vfs, cx, &at, name)?;
        if node.is_some() {
            return Err(err(Errno::EEXIST));
        }
        // (procfs finds no name that isn't there.)
        if at.slash && !directory || vfs.proc_path(&path).is_some() {
            return Err(err(Errno::ENOENT));
        }
        self.may_create_in(vfs, cx, &at.dir, &at.node)?;
        Ok(path)
    }

    /// The path of the name `rel` from `dirfd` that `unlink`, or `rmdir`, is
    /// to remove (`do_unlinkat`, `do_rmdir`, `may_delete`). A slash after it
    /// doesn't follow it.
    pub(super) fn name_to_remove(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        rel: &str,
        rmdir: bool,
    ) -> Result<String, i64> {
        let at = self.name_at(vfs, cx, dirfd, rel)?;
        let name = match (&at.last, rmdir) {
            (Last::Norm(name), _) => name,
            (_, false) => return Err(err(Errno::EISDIR)),
            (Last::Dot, _) => return Err(err(Errno::EINVAL)),
            (Last::DotDot, _) => return Err(err(Errno::ENOTEMPTY)),
            (Last::Root, _) => return Err(err(Errno::EBUSY)),
        };
        let (path, node) = self.entry(vfs, cx, &at, name)?;
        let node = node.ok_or_else(|| err(Errno::ENOENT))?;
        if at.slash && !rmdir {
            return Err(err(if is_dir(&node) {
                Errno::EISDIR
            } else {
                Errno::ENOTDIR
            }));
        }
        self.may_delete_from(vfs, cx, &at.dir, &at.node, &node)?;
        match (rmdir, is_dir(&node)) {
            (true, false) => return Err(err(Errno::ENOTDIR)),
            (false, true) => return Err(err(Errno::EISDIR)),
            _ => {}
        }
        if vfs.is_mount_point(&path) {
            return Err(err(Errno::EBUSY));
        }
        // procfs lets nothing go.
        if vfs.proc_path(&path).is_some() {
            return Err(err(Errno::EPERM));
        }
        Ok(path)
    }

    /// The paths a rename is from and to (`do_renameat2`, `vfs_rename`), or
    /// `None` if they are two names of one file, which it leaves both.
    pub(super) fn names_to_rename(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        (olddirfd, old): (i64, &str),
        (newdirfd, new): (i64, &str),
        flags: u64,
    ) -> Result<Option<(String, String)>, i64> {
        const RENAME_NOREPLACE: u64 = 1;
        const RENAME_EXCHANGE: u64 = 2;
        let exchange = flags & RENAME_EXCHANGE != 0;
        let noreplace = flags & RENAME_NOREPLACE != 0;
        let from = self.name_at(vfs, cx, olddirfd, old)?;
        let to = self.name_at(vfs, cx, newdirfd, new)?;
        if vfs.mount_point_of(&from.dir) != vfs.mount_point_of(&to.dir) {
            return Err(err(Errno::EXDEV));
        }
        let (Last::Norm(old_name), Last::Norm(new_name)) = (&from.last, &to.last) else {
            return Err(err(if noreplace && matches!(from.last, Last::Norm(_)) {
                Errno::EEXIST
            } else {
                Errno::EBUSY
            }));
        };
        let (from_path, src) = self.entry(vfs, cx, &from, old_name)?;
        let src = src.ok_or_else(|| err(Errno::ENOENT))?;
        let (to_path, dst) = self.entry(vfs, cx, &to, new_name)?;
        if noreplace && dst.is_some() {
            return Err(err(Errno::EEXIST));
        }
        if exchange && dst.is_none() {
            return Err(err(Errno::ENOENT));
        }
        // Unless the source is a directory a slash after either is wrong.
        let dst_dir = dst.as_ref().is_some_and(is_dir);
        if exchange && to.slash && !dst_dir
            || !is_dir(&src) && (from.slash || !exchange && to.slash)
        {
            return Err(err(Errno::ENOTDIR));
        }
        // Neither may be in the other.
        let within = |p: &str, dir: &str| p == dir || Self::strip_root(dir, p).is_some();
        if is_dir(&src) && within(&to.dir, &from_path) {
            return Err(err(Errno::EINVAL));
        }
        if dst_dir && within(&from.dir, &to_path) {
            return Err(err(if exchange {
                Errno::EINVAL
            } else {
                Errno::ENOTEMPTY
            }));
        }
        if let Some(dst) = &dst
            && (from_path == to_path || (dst.dev, dst.inode) == (src.dev, src.inode))
        {
            return Ok(None);
        }
        self.may_delete_from(vfs, cx, &from.dir, &from.node, &src)?;
        match &dst {
            None => self.may_create_in(vfs, cx, &to.dir, &to.node)?,
            Some(dst) => {
                self.may_delete_from(vfs, cx, &to.dir, &to.node, dst)?;
                match (is_dir(&src), dst_dir) {
                    _ if exchange => {}
                    (true, false) => return Err(err(Errno::ENOTDIR)),
                    (false, true) => return Err(err(Errno::EISDIR)),
                    _ => {}
                }
            }
        }
        // A directory's `..` changes.
        if from.dir != to.dir {
            let moving = [Some(&src), dst.as_ref().filter(|_| exchange)];
            for a in moving.into_iter().flatten().filter(|a| is_dir(a)) {
                self.may_access_file(vfs, cx, &from.dir, a, MAY_WRITE)?;
            }
        }
        if vfs.is_mount_point(&from_path) || vfs.is_mount_point(&to_path) {
            return Err(err(Errno::EBUSY));
        }
        Ok(Some((from_path, to_path)))
    }
}

/// Where a magic link of the caller's own leads ([`Kernel::own_link`]).
enum OwnLink {
    Path(OpenPath),
    /// A descriptor that has no path.
    Fd(i32),
}

/// What a call sees of `/proc` before it is known to need a view of it.
pub(super) struct UnseenProc {
    /// A procfs of no reader, which tells when it's looked at.
    pub fs: SharedFs,
    asked: Arc<AtomicBool>,
}

impl UnseenProc {
    pub fn new() -> Self {
        let asked = Arc::new(AtomicBool::new(false));
        let fs: Box<dyn MountFs> = Box::new(ProcFs::unprepared(Arc::clone(&asked)));
        Self {
            fs: Arc::new(Mutex::new(fs)),
            asked,
        }
    }

    /// Whether anything was looked up in it since this was last asked. (Only
    /// with the mount table locked, by one caller at a time.)
    fn asked(&self) -> bool {
        self.asked.swap(false, Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testutil::{BASE, DummyVcpu, call, e, put_str, setup};
    use super::super::{AT_FDCWD, Fd, Kernel, ServiceCtx};
    use crate::abi::arch::Sysno;
    use crate::abi::errno::Errno;
    use crate::fs::NodeKind;
    use crate::vcpu::GuestMemory;

    const O_CREAT: u64 = 0o100;
    const O_EXCL: u64 = 0o200;
    const O_PATH: u64 = 0o10_000_000;
    // aarch64's spellings (the test kernel's arch).
    const O_DIRECTORY: u64 = 0o40_000;
    const O_NOFOLLOW: u64 = 0o100_000;
    const NO_SYMLINKS: u64 = 0x04;
    const IN_ROOT: u64 = 0x10;
    const P: u64 = BASE;
    const HOW: u64 = BASE + 0x200;

    struct T {
        k: Kernel,
        mem: GuestMemory,
        v: DummyVcpu,
        cx: ServiceCtx,
    }

    impl T {
        /// `/d` with `in`, `/f`, and the links `/ld -> d`, `/lf -> f`,
        /// `/lfslash -> f/`, `/dangling -> missing`, `/loop -> loop`.
        fn new() -> Self {
            let (k, mem, v, cx) = setup();
            {
                let mut vfs = k.vfs.lock().unwrap();
                vfs.mkdir("/d", 0o755).unwrap();
                vfs.create("/d/in", 0o644).unwrap();
                vfs.create("/f", 0o644).unwrap();
                for (to, at) in [
                    ("d", "/ld"),
                    ("f", "/lf"),
                    ("f/", "/lfslash"),
                    ("missing", "/dangling"),
                    ("loop", "/loop"),
                ] {
                    vfs.symlink(to, at).unwrap();
                }
            }
            Self { k, mem, v, cx }
        }

        fn sys(&mut self, s: Sysno, a: [u64; 6]) -> i64 {
            call(&self.k, &mut self.cx, &mut self.mem, &mut self.v, s, a)
        }

        /// The path of what `openat(path, flags)` opened.
        fn open(&mut self, path: &str, flags: u64) -> Result<String, i64> {
            put_str(&mut self.mem, P, path);
            let fd = self.sys(Sysno::Openat, [AT_FDCWD as u64, P, flags, 0o644, 0, 0]);
            self.opened(fd)
        }

        fn open2(&mut self, dirfd: u64, path: &str, resolve: u64) -> Result<String, i64> {
            put_str(&mut self.mem, P, path);
            for (i, w) in [0, 0, resolve].into_iter().enumerate() {
                self.mem.write_u64(HOW + 8 * i as u64, w).unwrap();
            }
            let fd = self.sys(Sysno::Openat2, [dirfd, P, HOW, 24, 0, 0]);
            self.opened(fd)
        }

        fn open_dir(&mut self, path: &str) -> u64 {
            put_str(&mut self.mem, P, path);
            let fd = self.sys(Sysno::Openat, [AT_FDCWD as u64, P, O_DIRECTORY, 0, 0, 0]);
            u64::try_from(fd).unwrap()
        }

        fn opened(&self, fd: i64) -> Result<String, i64> {
            if fd < 0 {
                return Err(fd);
            }
            match self.cx.cur.fds.get(fd as i32) {
                Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => Ok(path.to_string()),
                _ => panic!("no file at {fd}"),
            }
        }
    }

    /// The flags with a symlink as the last component (issue #46).
    #[test]
    fn a_symlink_not_followed_is_no_directory() {
        let mut t = T::new();
        let err = |x| Err(e(x));
        let nofollow_dir = O_DIRECTORY | O_NOFOLLOW;
        for l in ["/ld", "/lf", "/dangling", "/loop"] {
            assert_eq!(t.open(l, O_PATH | nofollow_dir), err(Errno::ENOTDIR), "{l}");
            assert_eq!(t.open(l, nofollow_dir), err(Errno::ENOTDIR), "{l}");
            assert_eq!(t.open(l, O_NOFOLLOW), err(Errno::ELOOP), "{l}");
            assert_eq!(t.open(l, O_PATH | O_NOFOLLOW), Ok(l.into()), "{l}");
            let excl = O_CREAT | O_EXCL;
            assert_eq!(t.open(l, excl), err(Errno::EEXIST), "{l}");
            assert_eq!(t.open(l, excl | O_NOFOLLOW), err(Errno::EEXIST), "{l}");
        }
        assert_eq!(t.open("/ld/", O_PATH | nofollow_dir), Ok("/d".into()));
        assert_eq!(t.open("/ld/.", O_PATH | nofollow_dir), Ok("/d".into()));
        for path in ["/d/./in", "/./d/././in", "/ld/./in"] {
            assert_eq!(t.open(path, 0), Ok("/d/in".into()), "{path}");
        }
        assert_eq!(t.open("/lf/", O_PATH | O_NOFOLLOW), err(Errno::ENOTDIR));
        assert_eq!(t.open("/lfslash", 0), err(Errno::ENOTDIR));
        assert_eq!(t.open("/lfslash", 2 | O_CREAT), err(Errno::EISDIR));
        assert_eq!(t.open("/loop/x", 0), err(Errno::ELOOP));
        assert_eq!(t.open("/missing/.", O_CREAT), err(Errno::ENOENT));
        assert_eq!(t.open("/d", O_CREAT | O_DIRECTORY), err(Errno::EINVAL));
        assert!(t.k.vfs.lock().unwrap().stat("/missing").is_none());
        assert_eq!(t.open("/dangling", 2 | O_CREAT), Ok("/missing".into()));
    }

    /// `ln -snf d2 ld`: the link is replaced, not added to.
    #[test]
    fn ln_snf_replaces_a_link_to_a_directory() {
        let mut t = T::new();
        let cwd = AT_FDCWD as u64;
        let (new, link, tmp) = (P, P + 0x40, P + 0x80);
        for (at, s) in [(new, "d2"), (link, "/ld"), (tmp, "/tmpname")] {
            put_str(&mut t.mem, at, s);
        }
        let flags = O_PATH | O_DIRECTORY | O_NOFOLLOW;
        let dir = t.sys(Sysno::Openat, [cwd, link, flags, 0, 0, 0]);
        assert_eq!(dir, e(Errno::ENOTDIR));
        let made = t.sys(Sysno::Symlinkat, [new, cwd, link, 0, 0, 0]);
        assert_eq!(made, e(Errno::EEXIST));
        assert_eq!(t.sys(Sysno::Symlinkat, [new, cwd, tmp, 0, 0, 0]), 0);
        assert_eq!(t.sys(Sysno::Renameat, [cwd, tmp, cwd, link, 0, 0]), 0);
        let mut vfs = t.k.vfs.lock().unwrap();
        assert_eq!(vfs.readlink("/ld").unwrap(), "d2");
        assert_eq!(vfs.stat("/d").unwrap().kind, NodeKind::Dir);
        assert!(vfs.stat("/d/d2").is_none());
    }

    /// In a `chroot`, an `openat2` walk stays below the new root, by `..` and
    /// by an absolute path alike.
    #[test]
    fn a_restricted_walk_stays_in_the_callers_root() {
        let mut t = T::new();
        put_str(&mut t.mem, P, "/d");
        assert_eq!(t.sys(Sysno::Chroot, [P, 0, 0, 0, 0, 0]), 0);
        assert_eq!(t.sys(Sysno::Chdir, [P, 0, 0, 0, 0, 0]), e(Errno::ENOENT));
        let cwd = AT_FDCWD as u64;
        for path in ["/in", "/../in", "/../../in"] {
            assert_eq!(t.open2(cwd, path, NO_SYMLINKS), Ok("/d/in".into()));
        }
        assert_eq!(t.open2(cwd, "/../f", NO_SYMLINKS), Err(e(Errno::ENOENT)));
    }

    /// Permissions are those of the walk the call makes: a symlink's
    /// destination, and with `RESOLVE_IN_ROOT` the directory's own names.
    #[test]
    fn permission_follows_the_walk() {
        let mut t = T::new();
        {
            let mut vfs = t.k.vfs.lock().unwrap();
            vfs.mkdir("/shut", 0o700).unwrap();
            vfs.create("/shut/x", 0o644).unwrap();
            vfs.mkdir("/d/shut", 0o755).unwrap();
            vfs.create("/d/shut/x", 0o644).unwrap();
            vfs.symlink("shut/x", "/lx").unwrap();
            vfs.create("/secret", 0o600).unwrap();
            vfs.symlink("secret", "/ls").unwrap();
        }
        let dir = t.open_dir("/d");
        assert_eq!(t.sys(Sysno::Setresuid, [1000, 1000, 1000, 0, 0, 0]), 0);
        assert_eq!(t.open("/lx", 0), Err(e(Errno::EACCES)));
        assert_eq!(t.open("/ls", 0), Err(e(Errno::EACCES)));
        assert_eq!(t.open("/ls", O_PATH | O_NOFOLLOW), Ok("/ls".into()));
        let shut = t.open2(AT_FDCWD as u64, "/lx", NO_SYMLINKS);
        assert_eq!(shut, Err(e(Errno::ELOOP)));
        assert_eq!(t.open2(dir, "/shut/x", IN_ROOT), Ok("/d/shut/x".into()));
    }
}
