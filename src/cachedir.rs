//! Where nixvm keeps its caches (images under `images/`, AzusaOS packages
//! and root snapshots under `apkg/`), when nobody said where.
//!
//! In order, the first that applies:
//!
//! 1. `$NIXVM_CACHE`, as given (from the installed [`Env`](crate::env::Env));
//! 2. `$HOME/.nixvm`, if `$HOME` is an existing directory and `.nixvm` is (or
//!    can be made) a directory in it;
//! 3. `$XDG_CACHE_HOME/nixvm`, the same way, for an absolute `$XDG_CACHE_HOME`;
//! 4. `nixvm-<uid>` in the temporary directory (`$TMPDIR`, else `/tmp`),
//!    made mode 0700 — and used only once checked to be a real directory (not
//!    a symlink) owned by this process's user and writable by no one else:
//!    the temporary directory is shared, and another user who made that
//!    directory first could otherwise plant packages or a root snapshot in it;
//! 5. else `$HOME/.nixvm` (or `./.nixvm` without a home) as before: likely
//!    not writable, so nothing is cached and a run makes what it needs again.
//!
//! An account like `nobody` (`HOME=/nonexistent`) thus still caches its root
//! snapshot, in the temporary directory, instead of making it on every run.

use std::path::{Path, PathBuf};

/// The cache root (see the [module docs](self)).
pub(crate) fn root() -> PathBuf {
    if let Some(dir) = crate::env::var("NIXVM_CACHE") {
        return PathBuf::from(dir);
    }
    let home = std::env::home_dir();
    if let Some(dir) = home.as_deref().and_then(|h| usable_in(h, ".nixvm")) {
        return dir;
    }
    #[cfg(all(any(unix, nixvm_linux), not(target_arch = "wasm32")))]
    {
        if let Some(dir) = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .and_then(|x| usable_in(&x, "nixvm"))
        {
            return dir;
        }
        if let Some(dir) = private::in_tmp(&std::env::temp_dir()) {
            return dir;
        }
    }
    home.map_or_else(|| PathBuf::from(".nixvm"), |h| h.join(".nixvm"))
}

/// What nixvm keeps under a cache root: all that a later run starts from.
pub(crate) const KEPT: [&str; 2] = ["images", "apkg"];

/// Every directory [`root`] may name, in this run or a later one, as it is
/// written (`$HOME/.nixvm`, …): what a guest given a host directory to write
/// in ([`crate::sandbox`]'s shares) must not reach. Unlike [`root`] this
/// makes nothing — but the temporary directory's `nixvm-<uid>` is named
/// after this user, found by making a file there (and removing it), so that
/// one is only looked for when `in_tmp` says the temporary directory matters.
pub(crate) fn places(in_tmp: &dyn Fn(&Path) -> bool) -> Vec<PathBuf> {
    if let Some(dir) = crate::env::var("NIXVM_CACHE") {
        return vec![PathBuf::from(dir)];
    }
    let home = std::env::home_dir();
    // Without a home, `./.nixvm`.
    let mut places = vec![home.map_or_else(|| PathBuf::from(".nixvm"), |h| h.join(".nixvm"))];
    #[cfg(all(any(unix, nixvm_linux), not(target_arch = "wasm32")))]
    {
        places.extend(
            std::env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .filter(|p| p.is_absolute())
                .map(|x| x.join("nixvm")),
        );
        let tmp = std::env::temp_dir();
        if in_tmp(&tmp) {
            places.extend(private::uid_in(&tmp).map(|uid| tmp.join(format!("nixvm-{uid}"))));
        }
    }
    #[cfg(not(all(any(unix, nixvm_linux), not(target_arch = "wasm32"))))]
    let _ = in_tmp;
    places
}

/// `parent/name`, if `parent` is an existing directory and `name` is (or
/// could be made now) a directory in it.
fn usable_in(parent: &Path, name: &str) -> Option<PathBuf> {
    if !parent.is_absolute() || !parent.is_dir() {
        return None;
    }
    let dir = parent.join(name);
    match std::fs::create_dir(&dir) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(_) => return None,
    }
    dir.is_dir().then_some(dir)
}

#[cfg(all(any(unix, nixvm_linux), not(target_arch = "wasm32")))]
mod private {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    /// `tmp/nixvm-<uid>`, made mode 0700 if it isn't there, if it passes
    /// [`trusted`]; `None` if it doesn't or can't be made.
    pub(super) fn in_tmp(tmp: &Path) -> Option<PathBuf> {
        // A temporary directory anyone may write to must be sticky, or
        // someone else could swap our directory for theirs after the check.
        let t = std::fs::metadata(tmp).ok()?;
        if !t.is_dir() || (t.mode() & 0o002 != 0 && t.mode() & 0o1000 == 0) {
            return None;
        }
        let uid = uid_in(tmp)?;
        let dir = tmp.join(format!("nixvm-{uid}"));
        match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(_) => return None,
        }
        trusted(&dir, uid).then_some(dir)
    }

    /// Whether `dir` is a directory itself (not a symlink to one), owned by
    /// `uid`, that neither its group nor others may write to.
    pub(super) fn trusted(dir: &Path, uid: u32) -> bool {
        std::fs::symlink_metadata(dir)
            .is_ok_and(|m| m.file_type().is_dir() && m.uid() == uid && m.mode() & 0o022 == 0)
    }

    /// This process's (effective) user id: the owner of a file it makes in
    /// `dir` (and removes). Without libc there is no `geteuid` to ask.
    pub(super) fn uid_in(dir: &Path) -> Option<u32> {
        static N: AtomicU32 = AtomicU32::new(0);
        for _ in 0..4 {
            let probe = dir.join(format!(
                ".nixvm-uid.{}.{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&probe)
            {
                Ok(f) => {
                    let uid = f.metadata().ok().map(|m| m.uid());
                    drop(f);
                    let _ = std::fs::remove_file(&probe);
                    return uid;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(_) => return None,
            }
        }
        None
    }
}

#[cfg(all(test, any(unix, nixvm_linux), not(target_arch = "wasm32")))]
mod tests {
    use super::private::{in_tmp, trusted, uid_in};
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::path::PathBuf;

    /// A fresh directory standing in for `/tmp`.
    fn scratch(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("nixvm-cachedir-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn the_tmp_fallback_is_private_and_reused() {
        let tmp = scratch("ok");
        let uid = uid_in(&tmp).expect("our uid");
        let dir = in_tmp(&tmp).expect("a private cache dir");
        assert_eq!(dir, tmp.join(format!("nixvm-{uid}")));
        let m = std::fs::symlink_metadata(&dir).unwrap();
        assert!(m.is_dir());
        assert_eq!(m.uid(), uid);
        assert_eq!(m.mode() & 0o777, 0o700);
        assert_eq!(in_tmp(&tmp), Some(dir), "found again");
        // The uid probe leaves nothing behind.
        let left: Vec<_> = std::fs::read_dir(&tmp).unwrap().collect();
        assert_eq!(left.len(), 1, "{left:?}");
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn a_world_writable_dir_is_refused() {
        let tmp = scratch("0777");
        let uid = uid_in(&tmp).unwrap();
        let dir = tmp.join(format!("nixvm-{uid}"));
        std::fs::create_dir(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert_eq!(in_tmp(&tmp), None);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o770)).unwrap();
        assert_eq!(in_tmp(&tmp), None, "group-writable too");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(in_tmp(&tmp), Some(dir), "readable is fine");
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn a_symlink_is_refused() {
        let tmp = scratch("symlink");
        let uid = uid_in(&tmp).unwrap();
        let target = tmp.join("elsewhere");
        std::fs::create_dir(&target).unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::os::unix::fs::symlink(&target, tmp.join(format!("nixvm-{uid}"))).unwrap();
        assert_eq!(in_tmp(&tmp), None);
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn another_users_dir_is_refused() {
        // No root here to chown: the same check, asked for another uid.
        let tmp = scratch("owner");
        let dir = in_tmp(&tmp).unwrap();
        let uid = uid_in(&tmp).unwrap();
        assert!(trusted(&dir, uid));
        assert!(!trusted(&dir, uid.wrapping_add(1)));
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn a_shared_non_sticky_tmp_is_refused() {
        let tmp = scratch("nonsticky");
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert_eq!(in_tmp(&tmp), None);
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o1777)).unwrap();
        assert!(in_tmp(&tmp).is_some(), "sticky is fine");
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn a_missing_home_is_not_usable() {
        assert_eq!(
            super::usable_in("/nonexistent-nixvm-home".as_ref(), ".nixvm"),
            None
        );
        let tmp = scratch("home");
        assert_eq!(super::usable_in(&tmp, ".nixvm"), Some(tmp.join(".nixvm")));
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
