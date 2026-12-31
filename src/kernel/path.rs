//! Absolute guest-path normalization.
//!
//! Collapses `.`/`..`/empty components and duplicate slashes into a clean
//! absolute path. This is lexical only (it does not follow symlinks — that
//! happens in the VFS lookup); `..` at the root stays at the root.
//!
//! Also which arguments of a call are path names, for the rule they all
//! share (Linux's `getname_flags`): an empty name names nothing, `ENOENT`,
//! unless the call was asked to take it as its descriptor (`AT_EMPTY_PATH`).

use crate::abi::arch::Sysno;

/// `AT_EMPTY_PATH`.
const AT_EMPTY_PATH: u64 = 0x1000;

/// A path argument of a call: its index, and whether it may be empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PathArg {
    /// The argument register it's in.
    pub arg: usize,
    /// The call's flags let it be empty (it then names the descriptor).
    pub empty_ok: bool,
}

/// The path arguments of call `sys` with arguments `args`, at most two: an
/// empty string in one is `ENOENT` unless `empty_ok`. A call that takes a
/// name some other way (`readlinkat`, which looks an empty one up as its
/// descriptor; `mount`'s source; calls that check a capability before the
/// path) isn't listed and decides for itself.
#[must_use]
pub(crate) fn path_args(sys: Sysno, args: &[u64; 6]) -> [Option<PathArg>; 2] {
    let p = |arg| {
        Some(PathArg {
            arg,
            empty_ok: false,
        })
    };
    let at = |arg, flags: u64| {
        Some(PathArg {
            arg,
            empty_ok: flags & AT_EMPTY_PATH != 0,
        })
    };
    match sys {
        Sysno::Open
        | Sysno::Creat
        | Sysno::Access
        | Sysno::Stat
        | Sysno::Lstat
        | Sysno::Readlink
        | Sysno::Chdir
        | Sysno::Chroot
        | Sysno::Mkdir
        | Sysno::Mknod
        | Sysno::Unlink
        | Sysno::Rmdir
        | Sysno::Chmod
        | Sysno::Chown
        | Sysno::Lchown
        | Sysno::Utime
        | Sysno::Utimes
        | Sysno::Execve
        | Sysno::Truncate
        | Sysno::Statfs
        | Sysno::Getxattr
        | Sysno::Lgetxattr
        | Sysno::Setxattr
        | Sysno::Lsetxattr
        | Sysno::Listxattr
        | Sysno::Llistxattr
        | Sysno::Removexattr
        | Sysno::Lremovexattr => [p(0), None],
        // (Its empty path is `dirfd`, a link opened by `O_PATH`.)
        Sysno::Readlinkat => [at(1, AT_EMPTY_PATH), None],
        Sysno::Openat
        | Sysno::Openat2
        | Sysno::Faccessat
        | Sysno::Mkdirat
        | Sysno::Mknodat
        | Sysno::Unlinkat
        | Sysno::Fchmodat
        | Sysno::Futimesat
        | Sysno::InotifyAddWatch
        | Sysno::Mount => [p(1), None],
        Sysno::Rename | Sysno::Link | Sysno::Symlink => [p(0), p(1)],
        Sysno::Renameat | Sysno::Renameat2 => [p(1), p(3)],
        Sysno::Symlinkat => [p(0), p(2)],
        Sysno::Linkat => [at(1, args[4]), p(3)],
        Sysno::Faccessat2 | Sysno::Newfstatat | Sysno::Fchmodat2 | Sysno::Utimensat => {
            [at(1, args[3]), None]
        }
        Sysno::Statx
        | Sysno::Getxattrat
        | Sysno::Setxattrat
        | Sysno::Listxattrat
        | Sysno::Removexattrat => [at(1, args[2]), None],
        Sysno::Fchownat | Sysno::Execveat | Sysno::NameToHandleAt => [at(1, args[4]), None],
        _ => [None, None],
    }
}

/// Normalize `p` (treated as absolute) into a clean `/a/b/c` path.
#[must_use]
pub fn normalize(p: &str) -> String {
    let mut stack: Vec<&str> = Vec::new();
    for comp in p.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            other => stack.push(other),
        }
    }
    if stack.is_empty() {
        "/".to_string()
    } else {
        let mut out = String::new();
        for c in stack {
            out.push('/');
            out.push_str(c);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{PathArg, Sysno, normalize, path_args};

    #[test]
    fn empty_path_flags() {
        let none = [0u64; 6];
        let no = |arg| {
            Some(PathArg {
                arg,
                empty_ok: false,
            })
        };
        let yes = |arg| {
            Some(PathArg {
                arg,
                empty_ok: true,
            })
        };
        let flags = |i: usize| {
            let mut a = [0u64; 6];
            a[i] = 0x1000;
            a
        };
        assert_eq!(path_args(Sysno::Faccessat, &flags(3)), [no(1), None]);
        assert_eq!(path_args(Sysno::Faccessat2, &flags(3)), [yes(1), None]);
        assert_eq!(path_args(Sysno::Newfstatat, &flags(3)), [yes(1), None]);
        assert_eq!(path_args(Sysno::Statx, &flags(2)), [yes(1), None]);
        assert_eq!(path_args(Sysno::Linkat, &flags(4)), [yes(1), no(3)]);
        assert_eq!(path_args(Sysno::Execveat, &none), [no(1), None]);
        assert_eq!(path_args(Sysno::Openat, &flags(3)), [no(1), None]);
        assert_eq!(path_args(Sysno::Rename, &none), [no(0), no(1)]);
        assert_eq!(path_args(Sysno::Symlinkat, &none), [no(0), no(2)]);
        assert_eq!(path_args(Sysno::Readlinkat, &none), [yes(1), None]);
        assert_eq!(path_args(Sysno::Read, &none), [None, None]);
    }

    #[test]
    fn normalizes_paths() {
        assert_eq!(normalize("/"), "/");
        assert_eq!(normalize("/a/b/c"), "/a/b/c");
        assert_eq!(normalize("/a//b/./c"), "/a/b/c");
        assert_eq!(normalize("/a/b/../c"), "/a/c");
        assert_eq!(normalize("/a/../../b"), "/b");
        assert_eq!(normalize("/work/./x/../y"), "/work/y");
        assert_eq!(normalize(""), "/");
    }
}
