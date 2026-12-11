//! What the guest sees of the driver on its filesystem besides the device
//! nodes (which are `/dev`'s own entries, `DevFs::with_nvidia`, opened
//! through [`super::Kernel::open_nvidia`]): `/proc/driver/nvidia` (the
//! loaded module's version, its parameters, each GPU's information) and
//! `/sys/module` — copies of the host's, taken when the run started.

use std::io;

use crate::fs::{Attrs, DirEntry, MountFs, NodeKind};
use crate::nvidia::NvidiaHost;

/// The guest path of the control node.
pub const CTL: &str = "/dev/nvidiactl";
/// The guest path of the UVM node.
pub const UVM: &str = "/dev/nvidia-uvm";
/// Where the capabilities' nodes are (`nvidia-cap<minor>`).
pub const CAPS: &str = "/dev/nvidia-caps";

#[derive(Debug, Clone)]
enum Node {
    Dir,
    File(Vec<u8>),
}

/// A fixed tree of nodes by mount-relative path ("" is the root).
#[derive(Debug)]
pub struct Tree {
    nodes: Vec<(String, Node)>,
    base_inode: u64,
}

impl Tree {
    fn find(&self, rel: &str) -> Option<(usize, &Node)> {
        self.nodes
            .iter()
            .enumerate()
            .find(|(_, (p, _))| p == rel)
            .map(|(i, (_, n))| (i, n))
    }
}

fn errno(n: i32) -> io::Error {
    io::Error::from_raw_os_error(n)
}

impl MountFs for Tree {
    fn fs_type(&self) -> &'static str {
        "proc"
    }

    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        let (i, n) = self.find(rel)?;
        let (kind, mode, size) = match n {
            Node::Dir => (NodeKind::Dir, 0o040_555, 0),
            Node::File(d) => (NodeKind::File, 0o100_444, d.len() as u64),
        };
        Some(Attrs {
            kind,
            size,
            mode,
            uid: 0,
            gid: 0,
            atime: 0,
            mtime: 0,
            inode: self.base_inode + i as u64,
            nlink: 1,
            rdev: 0,
            dev: 0,
            blocks: None,
        })
    }

    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        match self.find(rel) {
            Some((_, Node::File(d))) => {
                let off = usize::try_from(off).unwrap_or(usize::MAX).min(d.len());
                let n = buf.len().min(d.len() - off);
                buf[..n].copy_from_slice(&d[off..off + n]);
                Ok(n)
            }
            Some((_, Node::Dir)) => Err(errno(21)),
            None => Err(errno(2)),
        }
    }

    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        match self.find(rel) {
            Some((_, Node::Dir)) => {}
            Some(_) => return Err(errno(20)),
            None => return Err(errno(2)),
        }
        let prefix = if rel.is_empty() {
            String::new()
        } else {
            format!("{rel}/")
        };
        Ok(self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, (p, n))| {
                let name = p.strip_prefix(&prefix)?;
                if name.is_empty() || name.contains('/') || p.is_empty() {
                    return None;
                }
                Some(DirEntry {
                    name: name.to_string(),
                    kind: match n {
                        Node::Dir => NodeKind::Dir,
                        Node::File(_) => NodeKind::File,
                    },
                    inode: self.base_inode + i as u64,
                })
            })
            .collect())
    }

    fn read_only(&self) -> bool {
        true
    }
}

/// Inodes of the nodes' trees: distinct from every other filesystem's.
const INODES: u64 = 0x4e56_0000;

/// The guest path of GPU `minor`'s node.
#[must_use]
pub fn gpu(minor: u32) -> String {
    format!("/dev/nvidia{minor}")
}

/// The trees to mount for `host`, with their guest mount points.
#[must_use]
pub fn mounts(host: &NvidiaHost) -> Vec<(String, Box<dyn MountFs>)> {
    let mut out: Vec<(String, Box<dyn MountFs>)> = Vec::new();
    let mut proc = vec![
        (String::new(), Node::Dir),
        (
            "version".to_string(),
            Node::File(host.proc_version().as_bytes().to_vec()),
        ),
        (
            "params".to_string(),
            Node::File(host.proc_params().as_bytes().to_vec()),
        ),
        ("registry".to_string(), Node::File(Vec::new())),
        ("gpus".to_string(), Node::Dir),
    ];
    for g in host.gpus() {
        proc.push((format!("gpus/{}", g.bus), Node::Dir));
        proc.push((
            format!("gpus/{}/information", g.bus),
            Node::File(g.information.as_bytes().to_vec()),
        ));
    }
    // The capabilities, their directories first.
    if !host.caps().is_empty() {
        proc.push(("capabilities".to_string(), Node::Dir));
        for c in host.caps() {
            let mut dir = String::from("capabilities");
            if let Some((parents, _)) = c.path.rsplit_once('/') {
                for part in parents.split('/') {
                    dir = format!("{dir}/{part}");
                    if !proc.iter().any(|(p, _)| *p == dir) {
                        proc.push((dir.clone(), Node::Dir));
                    }
                }
            }
            proc.push((
                format!("capabilities/{}", c.path),
                Node::File(c.text.as_bytes().to_vec()),
            ));
        }
    }
    // What the loaded module says of itself, as `/sys/module/nvidia` does
    // (AzusaOS's `nvidia-smi` wrapper picks its package by it).
    out.push((
        "/sys/module/nvidia".to_string(),
        Box::new(Tree {
            nodes: vec![
                (String::new(), Node::Dir),
                (
                    "version".to_string(),
                    Node::File(format!("{}\n", host.version()).into_bytes()),
                ),
                // Loaded and running: else NVML tries `modprobe nvidia`.
                ("initstate".to_string(), Node::File(b"live\n".to_vec())),
            ],
            base_inode: INODES + 0x80,
        }),
    ));
    // UVM's module, loaded too (else libcuda tries `modprobe nvidia-uvm`).
    if host.has_uvm() {
        out.push((
            "/sys/module/nvidia_uvm".to_string(),
            Box::new(Tree {
                nodes: vec![
                    (String::new(), Node::Dir),
                    ("initstate".to_string(), Node::File(b"live\n".to_vec())),
                ],
                base_inode: INODES + 0x90,
            }),
        ));
    }
    out.push((
        "/proc/driver/nvidia".to_string(),
        Box::new(Tree {
            nodes: proc,
            base_inode: INODES + 0x100,
        }),
    ));
    out
}
