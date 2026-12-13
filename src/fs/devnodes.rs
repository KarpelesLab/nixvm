//! The nodes devices add to `/dev` and `/sys` as they attach: the virtual
//! GPU's render node, the KMS display's `card0`, the input devices'
//! `eventN`, and the sysfs entries libdrm, libudev and libinput read to find
//! them (`/sys/dev/char/M:m`, `/sys/class/<subsystem>/…`, the device
//! directories under `/sys/devices`).
//!
//! Each mount point (`/dev/dri`, `/sys/class/drm`, …) is one small tree of
//! nodes by mount-relative path, mounted the first time a device puts
//! something there; a device attached later adds to the same tree, so a
//! machine with both a GPU and a KMS display lists both in `/dev/dri` and
//! `/sys/class/drm`. A guest without devices sees exactly what it did
//! before: nothing is mounted until something attaches.

use std::io;
use std::sync::{Arc, Mutex};

use super::{Attrs, DirEntry, MountFs, NodeKind};

/// Contents computed when read (a connector's `status` and `modes`).
pub type Dynamic = Arc<dyn Fn() -> Vec<u8> + Send + Sync>;

/// One node of a device tree.
#[derive(Clone)]
pub enum DevNode {
    /// A directory (parents are made as needed: listing one is enough).
    Dir,
    /// A read-only file.
    File(Vec<u8>),
    /// A read-only file whose contents are worked out at each read.
    Dynamic(Dynamic),
    /// A symbolic link.
    Link(String),
    /// A character device: its `st_rdev`.
    Char(u64),
}

impl std::fmt::Debug for DevNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dir => f.write_str("Dir"),
            Self::File(d) => write!(f, "File({} bytes)", d.len()),
            Self::Dynamic(_) => f.write_str("Dynamic"),
            Self::Link(t) => write!(f, "Link({t:?})"),
            Self::Char(r) => write!(f, "Char({r:#x})"),
        }
    }
}

impl DevNode {
    /// A file holding `s`.
    #[must_use]
    pub fn text(s: &str) -> Self {
        Self::File(s.as_bytes().to_vec())
    }

    /// A link to `target`.
    #[must_use]
    pub fn link(target: impl Into<String>) -> Self {
        Self::Link(target.into())
    }

    fn kind(&self) -> NodeKind {
        match self {
            Self::Dir => NodeKind::Dir,
            Self::File(_) | Self::Dynamic(_) => NodeKind::File,
            Self::Link(_) => NodeKind::Symlink,
            Self::Char(_) => NodeKind::CharDevice,
        }
    }
}

type Nodes = Arc<Mutex<Vec<(String, DevNode)>>>;

/// One mount point's tree, as mounted: shares its nodes with the registry
/// ([`DevNodes`]), so nodes added later show at once.
#[derive(Debug)]
pub struct DevTree {
    nodes: Nodes,
    base_inode: u64,
    devtmpfs: bool,
}

impl DevTree {
    fn find(&self, rel: &str) -> Option<(usize, DevNode)> {
        if rel.is_empty() {
            return Some((0, DevNode::Dir));
        }
        let nodes = self.nodes.lock().unwrap();
        nodes
            .iter()
            .position(|(p, _)| p == rel)
            .map(|i| (i + 1, nodes[i].1.clone()))
    }
}

fn enoent() -> io::Error {
    io::Error::from_raw_os_error(2)
}

impl MountFs for DevTree {
    fn snapshot_ref(&self) -> Option<super::SnapRef<'_>> {
        Some(super::SnapRef::Synthetic("console-nodes"))
    }

    fn fs_type(&self) -> &'static str {
        if self.devtmpfs { "devtmpfs" } else { "sysfs" }
    }

    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        let (i, n) = self.find(rel)?;
        let (mode, size, rdev) = match &n {
            DevNode::Dir => (0o040_755, 0, 0),
            DevNode::File(d) => (0o100_444, d.len() as u64, 0),
            // sysfs reports 4096 for attributes whatever they hold.
            DevNode::Dynamic(_) => (0o100_444, 4096, 0),
            DevNode::Link(t) => (0o120_777, t.len() as u64, 0),
            DevNode::Char(r) => (0o020_666, 0, *r),
        };
        Some(Attrs {
            kind: n.kind(),
            size,
            mode,
            uid: 0,
            gid: 0,
            atime: 0,
            mtime: 0,
            inode: self.base_inode + i as u64,
            nlink: 1,
            rdev,
            dev: 0,
            blocks: None,
        })
    }

    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        let data = match self.find(rel) {
            Some((_, DevNode::File(d))) => d,
            Some((_, DevNode::Dynamic(f))) => f(),
            Some((_, DevNode::Dir)) => return Err(io::Error::from_raw_os_error(21)),
            Some((_, DevNode::Char(_))) => return Ok(0),
            Some((_, DevNode::Link(_))) => return Err(io::Error::from_raw_os_error(22)),
            None => return Err(enoent()),
        };
        let off = usize::try_from(off).unwrap_or(usize::MAX).min(data.len());
        let n = buf.len().min(data.len() - off);
        buf[..n].copy_from_slice(&data[off..off + n]);
        Ok(n)
    }

    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        match self.find(rel) {
            Some((_, DevNode::Dir)) => {}
            Some(_) => return Err(io::Error::from_raw_os_error(20)),
            None => return Err(enoent()),
        }
        let prefix = if rel.is_empty() {
            String::new()
        } else {
            format!("{rel}/")
        };
        let nodes = self.nodes.lock().unwrap();
        Ok(nodes
            .iter()
            .enumerate()
            .filter_map(|(i, (p, n))| {
                let name = p.strip_prefix(&prefix)?;
                if name.is_empty() || name.contains('/') {
                    return None;
                }
                Some(DirEntry {
                    name: name.to_string(),
                    kind: n.kind(),
                    inode: self.base_inode + i as u64 + 1,
                })
            })
            .collect())
    }

    fn readlink(&mut self, rel: &str) -> io::Result<String> {
        match self.find(rel) {
            Some((_, DevNode::Link(t))) => Ok(t),
            Some(_) => Err(io::Error::from_raw_os_error(22)),
            None => Err(enoent()),
        }
    }

    // A device node is opened for writing; the kernel never writes to it
    // through the filesystem (its own descriptor carries everything), so
    // accept and drop. sysfs attributes here are read-only.
    fn write_at(&mut self, rel: &str, _off: u64, buf: &[u8]) -> io::Result<usize> {
        match self.find(rel) {
            Some((_, DevNode::Char(_))) => Ok(buf.len()),
            Some(_) => Err(io::Error::from_raw_os_error(30)),
            None => Err(enoent()),
        }
    }

    fn read_only(&self) -> bool {
        false
    }
}

/// Every device tree of a machine, by mount point.
#[derive(Debug, Default)]
pub struct DevNodes {
    trees: Vec<(String, Nodes)>,
}

/// Where the trees' inodes start: one block of 4096 per tree.
const BASE_INODE: u64 = 0x4456_0000;

impl DevNodes {
    /// Add `nodes` (mount-relative path, node) under mount point `point`,
    /// with the directories leading to each. A path already there is
    /// replaced. Returns the tree to mount at `point` if it is new.
    pub fn add(&mut self, point: &str, nodes: Vec<(String, DevNode)>) -> Option<DevTree> {
        let (tree, fresh) = if let Some((_, t)) = self.trees.iter().find(|(p, _)| p == point) {
            (Arc::clone(t), false)
        } else {
            let t: Nodes = Arc::new(Mutex::new(Vec::new()));
            self.trees.push((point.to_string(), Arc::clone(&t)));
            (t, true)
        };
        {
            let mut have = tree.lock().unwrap();
            for (path, node) in nodes {
                // The directories on the way.
                let mut at = 0;
                while let Some(i) = path[at..].find('/') {
                    let dir = &path[..at + i];
                    if !have.iter().any(|(p, _)| p == dir) {
                        have.push((dir.to_string(), DevNode::Dir));
                    }
                    at += i + 1;
                }
                if let Some(slot) = have.iter_mut().find(|(p, _)| *p == path) {
                    slot.1 = node;
                } else {
                    have.push((path, node));
                }
            }
        }
        fresh.then(|| DevTree {
            nodes: tree,
            base_inode: BASE_INODE + (self.trees.len() as u64 - 1) * 0x1000,
            devtmpfs: point.starts_with("/dev"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trees_grow_and_list_what_was_added() {
        let mut reg = DevNodes::default();
        let mut dri = reg
            .add(
                "/dev/dri",
                vec![("renderD128".into(), DevNode::Char(0xe280))],
            )
            .expect("a new tree");
        assert!(
            reg.add(
                "/dev/dri",
                vec![
                    ("card0".into(), DevNode::Char(0xe200)),
                    ("by-path/platform-card".into(), DevNode::link("../card0")),
                ]
            )
            .is_none()
        );
        let names: Vec<String> = dri
            .readdir("")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, ["renderD128", "card0", "by-path"]);
        assert_eq!(dri.stat("card0").unwrap().rdev, 0xe200);
        assert_eq!(dri.stat("by-path").unwrap().kind, NodeKind::Dir);
        assert_eq!(dri.readlink("by-path/platform-card").unwrap(), "../card0");
        assert_eq!(dri.fs_type(), "devtmpfs");
        let n = Arc::new(std::sync::atomic::AtomicU32::new(1));
        let n2 = Arc::clone(&n);
        let mut sys = reg
            .add(
                "/sys/class/drm",
                vec![(
                    "card0-Virtual-1/modes".into(),
                    DevNode::Dynamic(Arc::new(move || {
                        format!("{}\n", n2.load(std::sync::atomic::Ordering::Relaxed)).into_bytes()
                    })),
                )],
            )
            .unwrap();
        let mut b = [0u8; 8];
        let k = sys.read_at("card0-Virtual-1/modes", 0, &mut b).unwrap();
        assert_eq!(&b[..k], b"1\n");
        n.store(7, std::sync::atomic::Ordering::Relaxed);
        let k = sys.read_at("card0-Virtual-1/modes", 0, &mut b).unwrap();
        assert_eq!(&b[..k], b"7\n");
        assert_ne!(
            sys.stat("").unwrap().inode,
            dri.stat("").unwrap().inode,
            "trees have inodes of their own"
        );
    }
}
