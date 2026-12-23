//! `statfs64`, `fstatfs64` and `getfsstat64`: a mounted filesystem the way
//! Darwin describes one — `struct statfs`, which unlike Linux's says where
//! it is mounted (`f_mntonname`), from what (`f_mntfromname`) and what kind
//! it is by name (`f_fstypename`). `df`, `mount`, `getmntinfo` and the
//! volume attributes of `getattrlist` read these.
//!
//! The numbers come from the Linux `statfs` of the mount; the names from
//! the mount table. The filesystems a Darwin root lives on (an overlay, a
//! bind of a host directory, a disk image) read `apfs`, as programs expect
//! of a Mac's volumes; nixvm's own ones keep their Linux names (`proc`,
//! `sysfs`, `cgroup2`) but for `/dev` (`devfs`) and `tmpfs`.

use super::files::{CWD, LinuxStat, SCRATCH_AUX, SCRATCH_NAME, darwin_dev};
use super::{Call, Kernel, Post, ServiceCtx, is_err};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::vcpu::{GuestMemory, Vcpu};

/// `sizeof(struct statfs)` (the 64-bit-inode one: the only one arm64 has).
pub(super) const STATFS_LEN: usize = 2168;
/// `MNT_RDONLY`, `MNT_NOEXEC`, `MNT_NOSUID`, `MNT_NODEV`, `MNT_LOCAL`,
/// `MNT_ROOTFS`, `MNT_DONTBROWSE`.
const MNT_RDONLY: u32 = 0x1;
const MNT_NOEXEC: u32 = 0x4;
const MNT_NOSUID: u32 = 0x8;
const MNT_NODEV: u32 = 0x10;
const MNT_LOCAL: u32 = 0x1000;
const MNT_ROOTFS: u32 = 0x4000;
const MNT_DONTBROWSE: u32 = 0x10_0000;
/// The size of a Linux `struct statfs` (64-bit).
const LINUX_STATFS_LEN: usize = 120;

/// A mounted filesystem, as Darwin describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Volume {
    pub(super) bsize: u32,
    pub(super) blocks: u64,
    pub(super) bfree: u64,
    pub(super) bavail: u64,
    pub(super) files: u64,
    pub(super) ffree: u64,
    /// Its device, Darwin's way: `f_fsid.val[0]`, and its files' `st_dev`.
    pub(super) dev: u32,
    /// `f_fstypename` and `f_type`.
    pub(super) kind: (&'static str, u32),
    /// `MNT_*`.
    pub(super) flags: u32,
    /// Where it is mounted, as the task names it, and from what.
    pub(super) on: String,
    pub(super) from: String,
}

/// Darwin's name and type number for Linux filesystem type `linux`.
pub(super) fn kind_of(linux: &str) -> (&'static str, u32) {
    match linux {
        "tmpfs" => ("tmpfs", 0x1b),
        "devtmpfs" | "devpts" => ("devfs", 0x13),
        "proc" => ("proc", 0x40),
        "sysfs" => ("sysfs", 0x41),
        "cgroup2" => ("cgroup2", 0x42),
        "mqueue" => ("mqueue", 0x43),
        _ => ("apfs", 0x1a),
    }
}

/// The name of the volume mounted on `on`: its mount point's last
/// component, and `nixvm` for the root's.
pub(super) fn volume_name(on: &str) -> String {
    match on.rsplit('/').next() {
        Some(name) if !name.is_empty() => name.to_string(),
        _ => "nixvm".to_string(),
    }
}

impl Volume {
    /// Its name (see [`volume_name`]).
    pub(super) fn name(&self) -> String {
        volume_name(&self.on)
    }

    /// From the mount's Linux `statfs` (type, bsize, blocks, bfree, bavail,
    /// files, ffree, fsid, namelen, frsize, flags — 8 bytes each).
    fn new(linux: &[u8], fs_type: &str, dev: u64, on: String, from: String) -> Self {
        let at = |o: usize| u64::from_le_bytes(linux[o..o + 8].try_into().unwrap());
        let kind = kind_of(fs_type);
        // ST_RDONLY 1, ST_NOSUID 2, ST_NODEV 4, ST_NOEXEC 8.
        let lf = at(80);
        let mut flags = MNT_LOCAL;
        for (st, mnt) in [
            (1, MNT_RDONLY),
            (2, MNT_NOSUID),
            (4, MNT_NODEV),
            (8, MNT_NOEXEC),
        ] {
            if lf & st != 0 {
                flags |= mnt;
            }
        }
        if on == "/" {
            flags |= MNT_ROOTFS;
        }
        if kind.0 != "apfs" {
            flags |= MNT_DONTBROWSE;
        }
        Self {
            bsize: at(8) as u32,
            blocks: at(16),
            bfree: at(24),
            bavail: at(32),
            files: at(40),
            ffree: at(48),
            dev: darwin_dev(dev),
            kind,
            flags,
            on,
            from,
        }
    }

    /// `f_fsid`: the device, then the type.
    pub(super) fn fsid(&self) -> [u8; 8] {
        let mut f = [0u8; 8];
        f[..4].copy_from_slice(&self.dev.to_le_bytes());
        f[4..].copy_from_slice(&self.kind.1.to_le_bytes());
        f
    }

    /// As a `struct statfs`:
    ///
    /// ```text
    ///  0 bsize u32 | 4 iosize i32 | 8 blocks | 16 bfree | 24 bavail
    /// 32 files | 40 ffree | 48 fsid | 56 owner | 60 type | 64 flags
    /// 68 fssubtype | 72 fstypename[16] | 88 mntonname[1024]
    /// 1112 mntfromname[1024] | 2136 flags_ext | reserved[7]
    /// ```
    pub(super) fn encode(&self) -> Vec<u8> {
        let mut d = vec![0u8; STATFS_LEN];
        d[0..4].copy_from_slice(&self.bsize.to_le_bytes());
        // The best transfer size: a megabyte, as APFS says.
        d[4..8].copy_from_slice(&0x10_0000u32.to_le_bytes());
        for (i, v) in [self.blocks, self.bfree, self.bavail, self.files, self.ffree]
            .into_iter()
            .enumerate()
        {
            d[8 + i * 8..16 + i * 8].copy_from_slice(&v.to_le_bytes());
        }
        d[48..56].copy_from_slice(&self.fsid());
        d[60..64].copy_from_slice(&self.kind.1.to_le_bytes());
        d[64..68].copy_from_slice(&self.flags.to_le_bytes());
        let put = |d: &mut [u8], at: usize, room: usize, s: &[u8]| {
            let n = s.len().min(room - 1);
            d[at..at + n].copy_from_slice(&s[..n]);
        };
        put(&mut d, 72, 16, self.kind.0.as_bytes());
        put(&mut d, 88, 1024, self.on.as_bytes());
        put(&mut d, 1112, 1024, self.from.as_bytes());
        d
    }
}

impl Kernel {
    /// The filesystem the node at `abs` (in the task's mount namespace) is
    /// on. Makes Linux calls: the scratch area's name and auxiliary slots
    /// are overwritten.
    pub(super) fn darwin_volume_of(
        &self,
        cx: &mut ServiceCtx,
        abs: &str,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<Volume, i64> {
        let (point, entries) = {
            let mut vfs = self.vfs_for(cx);
            let point = vfs.mount_point_of(abs);
            (point, vfs.listing())
        };
        let point = point.map_or_else(|| "/".to_string(), |p| Self::as_seen_from_root(cx, &p));
        let entry = entries.iter().rev().find(|e| e.point == point);
        let (fs_type, dev, from) = entry.map_or(("", 0, "nixvm".to_string()), |e| {
            (e.fs_type.as_str(), e.dev, e.source.clone())
        });
        let linux = self.darwin_linux_statfs(cx, &point, vcpu, mem)?;
        Ok(Volume::new(&linux, fs_type, dev, point, from))
    }

    /// Linux's `statfs` of guest path `path`.
    fn darwin_linux_statfs(
        &self,
        cx: &mut ServiceCtx,
        path: &str,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<Vec<u8>, i64> {
        let efault = -i64::from(Errno::EFAULT.0);
        let s = self
            .darwin_scratch(cx, vcpu, mem)
            .ok_or(-i64::from(Errno::ENOMEM.0))?;
        let name = Self::darwin_put_cstr(mem, s + SCRATCH_NAME, path.as_bytes())
            .map_err(|e| -i64::from(e.0))?;
        let buf = s + SCRATCH_AUX;
        let r = self.darwin_sys(cx, Sysno::Statfs, [name, buf, 0, 0, 0, 0], vcpu, mem);
        if is_err(r) {
            return Err(r);
        }
        mem.read_vec(buf, LINUX_STATFS_LEN).map_err(|_| efault)
    }

    /// `statfs64(path, buf)` and `fstatfs64(fd, buf)` (`by_fd`).
    pub(super) fn darwin_statfs(
        &self,
        cx: &mut ServiceCtx,
        by_fd: bool,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let sys = if by_fd { Sysno::Fstatfs } else { Sysno::Statfs };
        if let Some(denied) = self.darwin_denied(cx, sys, mem) {
            return denied;
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let abs = if by_fd {
            match Self::darwin_fd_abs(cx, a[0]) {
                Ok(p) => p,
                Err(e) => return Call::done(e, Post::Bsd),
            }
        } else {
            // The node must be there (and the path readable).
            let at = s + SCRATCH_AUX;
            if let Err(e) = self.darwin_lstat(cx, CWD, a[0], 0, at, vcpu, mem) {
                return Call::done(e, Post::Bsd);
            }
            match self.darwin_abs_at(cx, CWD, a[0], true, mem) {
                Ok(p) => Some(p),
                Err(e) => return Call::done(e, Post::Bsd),
            }
        };
        let vol = match abs {
            Some(abs) => match self.darwin_volume_of(cx, &abs, vcpu, mem) {
                Ok(v) => v,
                Err(e) => return Call::done(e, Post::Bsd),
            },
            // A pipe, a socket, a terminal: what Linux says of it, on a
            // filesystem with no mount point of its own.
            None => {
                let buf = s + SCRATCH_AUX;
                let fd = a[0] as i32 as i64 as u64;
                let r = self.darwin_sys(cx, Sysno::Fstatfs, [fd, buf, 0, 0, 0, 0], vcpu, mem);
                if is_err(r) {
                    return Call::done(r, Post::Bsd);
                }
                let Ok(linux) = mem.read_vec(buf, LINUX_STATFS_LEN) else {
                    return Call::fail(Errno::EFAULT);
                };
                let st = self.darwin_lstat(cx, fd, 0, 0, buf, vcpu, mem);
                let dev = st.as_ref().map_or(0, LinuxStat::dev);
                Volume::new(&linux, "devtmpfs", dev, "/dev".into(), "devfs".into())
            }
        };
        if mem.write(a[1], &vol.encode()).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(0, Post::Bsd)
    }

    /// `getfsstat64(buf, bufsize, mode)`: the mounted filesystems that fit
    /// `buf`, and how many — how many there are, for no buffer.
    pub(super) fn darwin_getfsstat(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        if let Some(denied) = self.darwin_denied(cx, Sysno::Statfs, mem) {
            return denied;
        }
        // The mounts the task can name, each once (a later mount on the
        // same point hides the earlier).
        let mut entries = self.vfs_for(cx).listing();
        let mut seen = std::collections::HashSet::new();
        entries.reverse();
        entries.retain(|e| seen.insert(e.point.clone()));
        entries.reverse();
        if a[0] == 0 {
            return Call::done(entries.len() as i64, Post::Bsd);
        }
        let room = (a[1] & 0xffff_ffff) as usize / STATFS_LEN;
        let mut n = 0u64;
        for e in entries.iter().take(room) {
            let Ok(linux) = self.darwin_linux_statfs(cx, &e.point, vcpu, mem) else {
                // Hidden under another mount, or gone since listed.
                continue;
            };
            let vol = Volume::new(&linux, &e.fs_type, e.dev, e.point.clone(), e.source.clone());
            if mem
                .write(a[0] + n * STATFS_LEN as u64, &vol.encode())
                .is_err()
            {
                return Call::fail(Errno::EFAULT);
            }
            n += 1;
        }
        Call::done(n as i64, Post::Bsd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linux(bsize: u64, blocks: u64, flags: u64) -> Vec<u8> {
        let mut l = vec![0u8; LINUX_STATFS_LEN];
        l[8..16].copy_from_slice(&bsize.to_le_bytes());
        l[16..24].copy_from_slice(&blocks.to_le_bytes());
        l[24..32].copy_from_slice(&(blocks / 2).to_le_bytes());
        l[80..88].copy_from_slice(&flags.to_le_bytes());
        l
    }

    #[test]
    fn a_volume_is_laid_out_as_struct_statfs() {
        let v = Volume::new(
            &linux(4096, 1000, 1),
            "overlay",
            0x801,
            "/".into(),
            "overlay".into(),
        );
        let d = v.encode();
        assert_eq!(d.len(), 2168);
        assert_eq!(u32::from_le_bytes(d[0..4].try_into().unwrap()), 4096);
        assert_eq!(u64::from_le_bytes(d[8..16].try_into().unwrap()), 1000);
        assert_eq!(u64::from_le_bytes(d[16..24].try_into().unwrap()), 500);
        // fsid: the device Darwin's way, then the type.
        assert_eq!(
            u32::from_le_bytes(d[48..52].try_into().unwrap()),
            (8 << 24) | 1
        );
        let flags = u32::from_le_bytes(d[64..68].try_into().unwrap());
        assert_eq!(flags, MNT_RDONLY | MNT_LOCAL | MNT_ROOTFS);
        assert_eq!(&d[72..77], b"apfs\0");
        assert_eq!(&d[88..90], b"/\0");
        assert_eq!(&d[1112..1120], b"overlay\0");
    }

    #[test]
    fn nixvms_own_filesystems_keep_their_names() {
        assert_eq!(kind_of("devtmpfs").0, "devfs");
        assert_eq!(kind_of("proc").0, "proc");
        assert_eq!(kind_of("bind").0, "apfs");
        let v = Volume::new(
            &linux(4096, 0, 2 | 8),
            "proc",
            5,
            "/proc".into(),
            "proc".into(),
        );
        assert_eq!(
            v.flags,
            MNT_LOCAL | MNT_NOSUID | MNT_NOEXEC | MNT_DONTBROWSE
        );
    }
}
