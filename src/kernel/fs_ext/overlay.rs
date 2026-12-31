//! Guest overlay mounts, including Docker's overlay2 graph driver.

use super::{Errno, GuestMemory, Kernel, MountTable, ServiceCtx, err, io_errno};

impl Kernel {
    pub(super) fn mount_overlay(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        mem: &GuestMemory,
        target: &str,
        read_only: bool,
        data: u64,
    ) -> i64 {
        if cx.cur.ns.user != 0 {
            return err(Errno::EPERM);
        }
        let Ok(data) = mem.read_cstr(data, 4096) else {
            return err(Errno::EFAULT);
        };
        let Ok(options) = std::str::from_utf8(&data) else {
            return err(Errno::EINVAL);
        };
        let mut lower = Vec::new();
        let mut upper = None;
        let mut work = None;
        let mut resolve = |path: &str| {
            if path.is_empty() || path.contains('\\') {
                return Err(err(Errno::EINVAL));
            }
            self.lookup_at(vfs, cx, super::AT_FDCWD, path, true)
        };
        for opt in options.split(',') {
            let result = match opt.split_once('=') {
                Some(("lowerdir", dirs)) if lower.is_empty() => dirs
                    .split(':')
                    .try_for_each(|p| resolve(p).map(|p| lower.push(p))),
                Some(("upperdir", path)) if upper.is_none() => {
                    resolve(path).map(|p| upper = Some(p))
                }
                Some(("workdir", path)) if work.is_none() => resolve(path).map(|p| work = Some(p)),
                Some(("index" | "redirect_dir" | "metacopy" | "xino", "off")) => Ok(()),
                None if matches!(opt, "userxattr" | "") => Ok(()),
                _ => Err(err(Errno::EINVAL)),
            };
            if let Err(e) = result {
                return e;
            }
        }
        let upper_work = match (upper.as_deref(), work.as_deref()) {
            (Some(u), Some(w)) => Some((u, w)),
            (None, None) => None,
            _ => return err(Errno::EINVAL),
        };
        match vfs.guest_overlay(&lower, upper_work) {
            Ok(overlay) => {
                vfs.mount_guest_with_mode(
                    target,
                    Box::new(overlay),
                    read_only || upper_work.is_none(),
                );
                0
            }
            Err(e) => io_errno(&e),
        }
    }
}
