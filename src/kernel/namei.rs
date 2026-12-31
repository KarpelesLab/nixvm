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

use super::perm::parent_of;
use super::{AT_FDCWD, Fd, Kernel, ServiceCtx, err, io_errno};
use crate::abi::Arch;
use crate::abi::errno::Errno;
use crate::fs::{Attrs, MountTable, NodeKind};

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
    /// Reached from the caller's own descriptor, not by its path.
    pub jumped: bool,
    /// It has to be a directory: by `O_DIRECTORY`, or by a slash after it.
    pub directory: bool,
}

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

impl Kernel {
    /// The error of a call that acts on a name when `rel` ends in `.` or `..`,
    /// which is none: what the walk to it fails on, or `e` if it's there.
    /// `None` for any other path.
    pub(super) fn dot_name(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        rel: &str,
        e: Errno,
    ) -> Option<i64> {
        matches!(names(rel).next()?.as_str(), "." | "..").then(|| {
            self.open_lookup(vfs, cx, dirfd, rel, &OpenHow::of_lookup(true))
                .map_or_else(|failed| failed, |_| err(e))
        })
    }

    /// Walk `rel` from `dirfd` to what `how` is to open. Fails as the walk
    /// does: a component that is missing or no directory, too many links, a
    /// step one of the `RESOLVE_*` flags forbids. What the open makes of the
    /// node found is [`OpenHow::check_found`]'s to say.
    pub(super) fn open_lookup(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        dirfd: i64,
        rel: &str,
        how: &OpenHow,
    ) -> Result<Opening, i64> {
        let base = if rel.starts_with('/') && how.resolve & RESOLVE_IN_ROOT == 0 {
            if how.resolve & RESOLVE_BENEATH != 0 {
                return Err(err(Errno::EXDEV));
            }
            vfs.join_root("/")
        } else if dirfd == AT_FDCWD {
            cx.cur.cwd.to_string()
        } else {
            match cx.cur.fds.get(dirfd as i32) {
                Some(Fd::Dir { path, .. }) => path.to_string(),
                Some(_) => return Err(err(Errno::ENOTDIR)),
                None => return Err(err(Errno::EBADF)),
            }
        };
        let restricted = how.restricted();
        // Most opens: a plain path to something that is there and is no link.
        let plain = |c: &str| c != ".." && c != ".";
        if !restricted && !rel.ends_with('/') && rel.split('/').all(plain) {
            let abs = super::path::normalize(&format!("{base}/{rel}"));
            let found = |vfs: &mut MountTable, node| Opening {
                path: vfs.canonical(&abs),
                node,
                fd: None,
                jumped: false,
                directory: how.directory,
            };
            match vfs.stat(&abs) {
                Some(a) if a.kind != NodeKind::Symlink => return Ok(found(vfs, Some(a))),
                // Simply missing, as most of a search path's are.
                None if vfs.is_real_dir(parent_of(&abs)) && vfs.proc_path(&abs).is_none() => {
                    return if how.missing_ok {
                        Ok(found(vfs, None))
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
        let task_root = vfs.join_root("/");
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

        // Where the walk has got to, a directory, and what's left of it.
        let mut cur = base;
        let mut todo: Vec<String> = names(rel).collect();
        // Whether a slash follows the last name of `todo`.
        let mut slash = rel.ends_with('/');
        let mut directory = how.directory;
        let mut follow = how.follow;
        let mut links = 0;
        while let Some(name) = todo.pop() {
            if name == "." {
                continue;
            }
            if name == ".." {
                if cur == floor {
                    if how.resolve & RESOLVE_BENEATH != 0 {
                        return Err(err(Errno::EXDEV));
                    }
                } else {
                    cur.truncate(cur.rfind('/').unwrap_or(0));
                    if cur.is_empty() {
                        cur.push('/');
                    }
                    same_mount(vfs, &cur)?;
                }
                continue;
            }
            // Go straight to the last name's directory if it's simply there.
            if !restricted && !todo.is_empty() && todo.iter().all(|c| c != "..") {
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
            let at = join(&cur, &name);
            let node = vfs.stat(&at);
            // A descriptor of the caller's is there though procfs may not
            // have been told of it yet (a link outside `/proc` led to it).
            let mut proc_name = None;
            if node.as_ref().is_none_or(|a| a.kind != NodeKind::File) {
                proc_name = vfs.proc_path(&at).map(str::to_string);
            }
            let own_fd = proc_name.as_deref().and_then(|p| self.own_fd_link(cx, p));
            let kind = match (&node, own_fd) {
                (Some(a), _) => a.kind,
                (None, Some(n)) if cx.cur.fds.get(n).is_some() => NodeKind::Symlink,
                (None, _) if last && how.missing_ok => {
                    return Ok(Opening {
                        path: at,
                        node: None,
                        fd: None,
                        jumped: false,
                        directory,
                    });
                }
                (None, _) => return Err(err(Errno::ENOENT)),
            };
            same_mount(vfs, &at)?;
            // `/proc/self` is a link too, kept as the directory it leads to.
            if how.resolve & RESOLVE_NO_SYMLINKS != 0
                && proc_name.as_deref() == Some("self")
                && !(last && how.has(O_PATH) && !follow)
            {
                return Err(err(Errno::ELOOP));
            }
            if kind != NodeKind::Symlink || last && !follow {
                if last {
                    return Ok(Opening {
                        path: at,
                        node,
                        fd: None,
                        jumped: false,
                        directory,
                    });
                }
                if kind != NodeKind::Dir {
                    return Err(err(Errno::ENOTDIR));
                }
                cur = at;
                continue;
            }

            links += 1;
            if links > MAX_LINKS || how.resolve & RESOLVE_NO_SYMLINKS != 0 {
                return Err(err(Errno::ELOOP));
            }
            if proc_name.as_deref().is_some_and(is_magic_link) {
                if how.resolve & RESOLVE_NO_MAGICLINKS != 0 {
                    return Err(err(Errno::ELOOP));
                }
                if scoped {
                    return Err(err(Errno::EXDEV));
                }
            }
            // The caller's own descriptors, by what they are now.
            if let Some(n) = own_fd {
                let (path, node) = match cx.cur.fds.get(n) {
                    Some(Fd::File { path, .. } | Fd::Dir { path, .. }) => {
                        let path = path.to_string();
                        let node = vfs.stat(&path);
                        (path, node)
                    }
                    Some(_) if last => {
                        return Ok(Opening {
                            path: at,
                            node: None,
                            fd: Some(n),
                            jumped: true,
                            directory,
                        });
                    }
                    Some(_) => return Err(err(Errno::ENOTDIR)),
                    None => return Err(err(Errno::ENOENT)),
                };
                let node = node.ok_or_else(|| err(Errno::ENOENT))?;
                same_mount(vfs, &path)?;
                if last {
                    // The descriptor's own node, a link opened by `O_PATH`
                    // included: nothing more is followed.
                    return Ok(Opening {
                        path,
                        node: Some(node),
                        fd: None,
                        jumped: true,
                        directory,
                    });
                }
                if node.kind != NodeKind::Dir {
                    return Err(err(Errno::ENOTDIR));
                }
                cur = path;
                continue;
            }
            let target = vfs.readlink(&at).map_err(|e| io_errno(&e))?;
            if target.starts_with('/') {
                if how.resolve & RESOLVE_BENEATH != 0 {
                    return Err(err(Errno::EXDEV));
                }
                // From the caller's root, not the namespace's.
                cur.clone_from(if scoped { &floor } else { &task_root });
                same_mount(vfs, &cur)?;
            }
            if last {
                slash = target.ends_with('/');
            }
            todo.extend(names(&target));
        }
        // The path ended in `.`, `..` or the root: a directory, if it's
        // still there.
        let node = vfs.stat(&cur).ok_or_else(|| err(Errno::ENOENT))?;
        Ok(Opening {
            path: cur,
            node: Some(node),
            fd: None,
            jumped: false,
            directory,
        })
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
