//! Synthesized `/sys` (sysfs) filesystem.
//!
//! Presents the skeleton of a Linux `sysfs` tree — the top-level directories a
//! userland expects (`kernel`, `devices`, `class`, `fs`, `block`, `bus`,
//! `module`, `firmware`, `power`) plus a handful of fixed-content attribute
//! files (`kernel/ostype`, `devices/system/cpu/online`, …). Nothing here
//! reflects real hardware; the tree is entirely static and read-only, so every
//! mutating method falls through to the `EROFS` default.
//!
//! The CPU topology (`devices/system/cpu/cpu0`, `cpu1`, …) is sized from
//! [`std::thread::available_parallelism`] at first access, so it matches the
//! host's reported core count (the guest's "nproc"); each per-cpu directory
//! also gets a `cpufreq/` and `cache/index0/` subtree of plausible
//! placeholder values. Everything else — including `class/net/lo` (the
//! loopback network interface) — is a fixed, plausible placeholder.
//!
//! The tree is a `BTreeMap` keyed by mount-relative path (`""` is the `/sys`
//! root, then `"kernel"`, `"kernel/ostype"`, …); this keeps `readdir`
//! (children of a directory) a simple parent-path scan, mirroring `tmpfs`.

use std::collections::BTreeMap;
use std::io;
use std::sync::OnceLock;

use super::{Attrs, DirEntry, MountFs, NodeKind};

/// Unix mode type bit for a directory.
const S_IFDIR: u32 = 0o040_000;
/// Unix mode type bit for a regular file.
const S_IFREG: u32 = 0o100_000;

/// One node in the static `/sys` tree.
#[derive(Debug)]
enum Node {
    Dir { inode: u64 },
    File { inode: u64, data: Vec<u8> },
}

impl Node {
    fn inode(&self) -> u64 {
        match self {
            Node::Dir { inode } | Node::File { inode, .. } => *inode,
        }
    }
}

/// A disk's `queue/` attributes: what Linux shows for a virtio disk with no
/// I/O scheduler.
const QUEUE_ATTRS: &[(&str, &str)] = &[
    ("rotational", "0\n"),
    ("logical_block_size", "512\n"),
    ("physical_block_size", "512\n"),
    ("hw_sector_size", "512\n"),
    ("minimum_io_size", "512\n"),
    ("optimal_io_size", "0\n"),
    ("read_ahead_kb", "128\n"),
    ("nr_requests", "256\n"),
    ("max_sectors_kb", "1280\n"),
    ("scheduler", "[none] mq-deadline\n"),
];

/// Render a CPU index set the way `sysfs` bitmap-list files do: `"0\n"` for a
/// single CPU, `"0-N\n"` for a contiguous range starting at 0.
fn cpu_range(ncpu: usize) -> String {
    crate::resources::cpu_list(ncpu)
}

/// Incrementally builds the static tree, handing out distinct small inodes in
/// insertion order.
struct Builder {
    map: BTreeMap<String, Node>,
    next_inode: u64,
}

impl Builder {
    fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            next_inode: 0,
        }
    }

    fn dir(&mut self, path: impl Into<String>) {
        self.next_inode += 1;
        self.map.insert(
            path.into(),
            Node::Dir {
                inode: self.next_inode,
            },
        );
    }

    fn file(&mut self, path: impl Into<String>, data: impl Into<Vec<u8>>) {
        self.next_inode += 1;
        self.map.insert(
            path.into(),
            Node::File {
                inode: self.next_inode,
                data: data.into(),
            },
        );
    }

    fn build(self) -> BTreeMap<String, Node> {
        self.map
    }
}

/// The synthesized `/sys` backend. The tree it serves is fixed at construction,
/// but for the VM's disks (`block`, `dev/block`, `devices/virtual/block`).
#[derive(Debug)]
pub struct SysFs {
    disks: Option<super::blockdev::SharedDisks>,
    /// The tree for this VM's logical-CPU count (see [`SysFs::new`]).
    tree: &'static BTreeMap<String, Node>,
    /// The VM's CPUs and memory as they are now (see
    /// [`SysFs::with_resources`]).
    res: Option<crate::resources::Resources>,
}

/// A node of the part of the tree made from the VM's disks.
enum DiskNode {
    Dir(Vec<(String, NodeKind)>),
    File(Vec<u8>),
    Link(String),
}

/// Unix mode type bit for a symlink.
const S_IFLNK: u32 = 0o120_000;
/// Where the disks' inodes are numbered from.
const DISK_INODES: u64 = 0x5d00_0000;

impl Default for SysFs {
    fn default() -> Self {
        Self::new(1)
    }
}

impl SysFs {
    /// Build a sysfs reporting `ncpu` logical CPUs (the VM's own count), so
    /// `devices/system/cpu/*` matches `sched_getaffinity` and `/proc/cpuinfo`:
    /// glibc's `sysconf(_SC_NPROCESSORS_ONLN)` reads `cpu/online`, and the
    /// host's count there would oversubscribe the guest's thread pools. Each
    /// VM sees its own count, however many VMs of other sizes the process runs.
    #[must_use]
    pub fn new(ncpu: usize) -> Self {
        Self {
            disks: None,
            tree: Self::tree(ncpu.max(1)),
            res: None,
        }
    }

    /// Build a sysfs for `res`'s CPUs and memory as they change while the
    /// VM runs ([`crate::resources`]): `possible` and `present` (and the
    /// `cpuN` directories) are the CPUs the VM can have, `online` (and each
    /// `cpuN/online`) those it has now.
    #[must_use]
    pub fn with_resources(res: crate::resources::Resources) -> Self {
        Self {
            disks: None,
            tree: Self::tree(res.max_cpus()),
            res: Some(res),
        }
    }

    /// The bytes of `rel` if they change as the VM runs.
    fn live(&self, rel: &str) -> Option<Vec<u8>> {
        let res = self.res.as_ref()?;
        let online = res.cpus();
        let text = match rel {
            "devices/system/cpu/online" | "devices/system/node/node0/cpulist" => {
                crate::resources::cpu_list(online)
            }
            "devices/system/node/node0/meminfo" => {
                let ram = res.memory_usage();
                if ram.total == 0 {
                    return None;
                }
                let kb = |b: u64| b / 1024;
                format!(
                    "Node 0 MemTotal:       {:8} kB\n\
                     Node 0 MemFree:        {:8} kB\n\
                     Node 0 MemUsed:        {:8} kB\n",
                    kb(ram.total),
                    kb(ram.free),
                    kb(ram.total - ram.free)
                )
            }
            _ => {
                let n: usize = rel
                    .strip_prefix("devices/system/cpu/cpu")?
                    .strip_suffix("/online")?
                    .parse()
                    .ok()?;
                format!("{}\n", u8::from(n < online))
            }
        };
        Some(text.into_bytes())
    }

    /// `rel` in the part of the tree made from the VM's disks, if it's there:
    /// `devices/virtual/block/<disk>` with its attributes, and the links to it
    /// from `block`, `class/block` and `dev/block/<major>:<minor>`.
    fn disk_node(&self, rel: &str) -> Option<DiskNode> {
        use super::blockdev::{major, minor};
        let disks = self.disks.as_ref()?.lock().unwrap();
        let list = disks.list();
        let by_name = |n: &str| list.iter().find(|d| d.name == n);
        let to = |up: &str, name: &str| DiskNode::Link(format!("{up}devices/virtual/block/{name}"));
        let parts: Vec<&str> = rel.split('/').collect();
        Some(match parts.as_slice() {
            ["block"] | ["class", "block"] => DiskNode::Dir(
                list.iter()
                    .map(|d| (d.name.clone(), NodeKind::Symlink))
                    .collect(),
            ),
            ["devices", "virtual", "block"] => DiskNode::Dir(
                list.iter()
                    .map(|d| (d.name.clone(), NodeKind::Dir))
                    .collect(),
            ),
            ["dev", "block"] => DiskNode::Dir(
                list.iter()
                    .map(|d| {
                        (
                            format!("{}:{}", major(d.dev), minor(d.dev)),
                            NodeKind::Symlink,
                        )
                    })
                    .collect(),
            ),
            ["block", name] if by_name(name).is_some() => to("../", name),
            ["class", "block", name] if by_name(name).is_some() => to("../../", name),
            ["dev", "block", mm] => {
                let d = list
                    .iter()
                    .find(|d| format!("{}:{}", major(d.dev), minor(d.dev)) == *mm)?;
                to("../../", &d.name)
            }
            ["devices", "virtual", "block", name, rest @ ..] => {
                let d = by_name(name)?;
                let (ma, mi) = (major(d.dev), minor(d.dev));
                match rest {
                    [] => DiskNode::Dir(
                        ["dev", "size", "ro", "removable", "uevent", "stat"]
                            .iter()
                            .map(|f| ((*f).to_string(), NodeKind::File))
                            .chain([("queue".to_string(), NodeKind::Dir)])
                            .collect(),
                    ),
                    ["queue"] => DiskNode::Dir(
                        QUEUE_ATTRS
                            .iter()
                            .map(|(f, _)| ((*f).to_string(), NodeKind::File))
                            .collect(),
                    ),
                    ["queue", attr] => DiskNode::File(
                        QUEUE_ATTRS
                            .iter()
                            .find(|(f, _)| f == attr)?
                            .1
                            .as_bytes()
                            .to_vec(),
                    ),
                    [attr] => DiskNode::File(
                        match *attr {
                            "dev" => format!("{ma}:{mi}\n"),
                            "size" => format!("{}\n", d.bytes / 512),
                            "ro" => format!("{}\n", u8::from(d.read_only)),
                            "removable" => "0\n".to_string(),
                            "uevent" => format!(
                                "MAJOR={ma}\nMINOR={mi}\nDEVNAME={}\nDEVTYPE=disk\n",
                                d.name
                            ),
                            "stat" => format!(
                                "{:8} 0 {:8} 0 {:8} 0 {:8} 0 0 0 0 0 0 0 0 0 0\n",
                                d.reads,
                                d.read_bytes / 512,
                                d.writes,
                                d.write_bytes / 512
                            ),
                            _ => return None,
                        }
                        .into_bytes(),
                    ),
                    _ => return None,
                }
            }
            _ => return None,
        })
    }

    /// The inode of `rel` in the disks' part of the tree.
    fn disk_inode(rel: &str) -> u64 {
        // FNV-1a: stable, and far from the static tree's small numbers.
        let h = rel.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
        DISK_INODES + (h & 0xff_ffff)
    }

    /// The static tree for `ncpu` logical CPUs, built once per count and
    /// shared by every VM of that size (a VM has at most a few hundred CPUs,
    /// so there are few). Directories carry distinct small inodes; files
    /// carry their fixed contents.
    fn tree(ncpu: usize) -> &'static BTreeMap<String, Node> {
        type Trees = std::sync::Mutex<BTreeMap<usize, &'static BTreeMap<String, Node>>>;
        static TREES: OnceLock<Trees> = OnceLock::new();
        let mut trees = TREES.get_or_init(Trees::default).lock().unwrap();
        trees
            .entry(ncpu)
            .or_insert_with(|| Box::leak(Box::new(Self::build_tree(ncpu))))
    }

    fn build_tree(ncpu: usize) -> BTreeMap<String, Node> {
        let online = cpu_range(ncpu);
        let mut b = Builder::new();

        // ---- top level ----
        b.dir("");
        b.dir("kernel");
        b.dir("devices");
        b.dir("class");
        b.dir("fs");
        b.dir("block");
        b.dir("bus");
        b.dir("module");
        b.dir("firmware");
        b.dir("power");

        // ---- kernel/ ----
        b.file("kernel/ostype", *b"Linux\n");
        b.file("kernel/osrelease", *b"6.1.0-nixvm\n");
        b.file("kernel/hostname", *b"nixvm\n");
        // Optional-but-present attribute files userland occasionally probes.
        b.file("kernel/profiling", *b"0\n");
        b.file("kernel/vmcoreinfo", *b"0x0 0x0\n");
        b.dir("kernel/security");
        b.dir("kernel/mm");
        b.dir("kernel/mm/transparent_hugepage");
        b.file(
            "kernel/mm/transparent_hugepage/enabled",
            *b"always [madvise] never\n",
        );

        // ---- devices/system/cpu ----
        b.dir("devices/system");
        b.dir("devices/system/cpu");
        b.file("devices/system/cpu/online", online.clone());
        b.file("devices/system/cpu/possible", online.clone());
        b.file("devices/system/cpu/present", online.clone());
        // The compile-time max CPU index the (synthetic) kernel was built
        // for; real kernels report a value well above the online count.
        b.file("devices/system/cpu/kernel_max", *b"255\n");
        // No CPUs are isolated or fully-nohz in this synthetic topology.
        b.file("devices/system/cpu/isolated", *b"\n");
        b.file("devices/system/cpu/nohz_full", *b"(null)\n");
        for i in 0..ncpu {
            let dir = format!("devices/system/cpu/cpu{i}");
            b.dir(dir.clone());
            b.file(format!("{dir}/online"), *b"1\n");

            // Plausible cpufreq scaling attributes.
            let cpufreq = format!("{dir}/cpufreq");
            b.dir(cpufreq.clone());
            b.file(format!("{cpufreq}/scaling_cur_freq"), *b"2000000\n");
            b.file(format!("{cpufreq}/cpuinfo_max_freq"), *b"3000000\n");

            // A single L1 data cache entry, enough for tools that just check
            // the directory exists and has plausible-looking attributes.
            let cache = format!("{dir}/cache");
            b.dir(cache.clone());
            let index0 = format!("{cache}/index0");
            b.dir(index0.clone());
            b.file(format!("{index0}/level"), *b"1\n");
            b.file(format!("{index0}/size"), *b"32K\n");
            b.file(format!("{index0}/type"), *b"Data\n");
        }

        // ---- devices/system/node (single-node NUMA topology) ----
        b.dir("devices/virtual");
        b.dir("devices/virtual/block");
        b.dir("dev");
        b.dir("dev/block");
        b.dir("dev/char");
        b.dir("devices/system/node");
        b.dir("devices/system/node/node0");
        b.file("devices/system/node/node0/cpulist", online);
        b.file(
            "devices/system/node/node0/meminfo",
            *b"Node 0 MemTotal:        2048000 kB\n\
               Node 0 MemFree:         1024000 kB\n\
               Node 0 MemUsed:         1024000 kB\n",
        );

        // ---- class/ (sparse — just enough dirs to exist and be listable) ----
        b.dir("class/net");
        b.dir("class/tty");
        b.dir("class/mem");
        b.dir("class/block");
        // Where attached devices go (`crate::fs::devnodes` mounts over
        // them): listed, so libudev's enumeration of `class` and `bus`
        // finds them.
        b.dir("class/drm");
        b.dir("class/input");
        b.dir("class/sound");
        b.dir("bus/platform");
        b.dir("bus/pci");
        b.dir("devices/platform");
        b.dir("devices/virtual/input");

        // ---- class/net/lo (the loopback interface) ----
        b.dir("class/net/lo");
        b.file("class/net/lo/address", *b"00:00:00:00:00:00\n");
        b.file("class/net/lo/mtu", *b"65536\n");
        // IFF_UP | IFF_LOOPBACK | IFF_RUNNING, the flags a `lo` interface
        // reports once brought up.
        b.file("class/net/lo/flags", *b"0x9\n");
        b.file("class/net/lo/operstate", *b"unknown\n");
        // ARPHRD_LOOPBACK.
        b.file("class/net/lo/type", *b"772\n");
        b.file("class/net/lo/carrier", *b"1\n");
        b.dir("class/net/lo/statistics");
        b.file("class/net/lo/statistics/rx_bytes", *b"0\n");
        b.file("class/net/lo/statistics/tx_bytes", *b"0\n");
        b.file("class/net/lo/statistics/rx_packets", *b"0\n");
        b.file("class/net/lo/statistics/tx_packets", *b"0\n");

        // ---- fs/cgroup: where cgroup2 is mounted (see `fs::cgroupfs`) ----
        b.dir("fs/cgroup");

        // ---- power/ (present but minimal: no real suspend support) ----
        b.file("power/state", *b"freeze mem disk\n");

        b.build()
    }

    /// The mount-relative parent path of `rel` (`""` for a top-level entry).
    fn parent_of(rel: &str) -> &str {
        match rel.rfind('/') {
            Some(i) => &rel[..i],
            None => "",
        }
    }

    fn base_name(rel: &str) -> &str {
        match rel.rfind('/') {
            Some(i) => &rel[i + 1..],
            None => rel,
        }
    }
}

fn enoent() -> io::Error {
    io::Error::from_raw_os_error(2) // ENOENT
}
fn enotdir() -> io::Error {
    io::Error::from_raw_os_error(20) // ENOTDIR
}

impl MountFs for SysFs {
    fn fs_type(&self) -> &'static str {
        "sysfs"
    }

    fn snapshot_ref(&self) -> Option<super::SnapRef<'_>> {
        Some(super::SnapRef::Synthetic("sysfs"))
    }

    fn attach_disks(&mut self, disks: &super::blockdev::SharedDisks) {
        self.disks = Some(disks.clone());
    }

    fn readlink(&mut self, rel: &str) -> io::Result<String> {
        match self.disk_node(rel) {
            Some(DiskNode::Link(target)) => Ok(target),
            Some(_) => Err(io::Error::from_raw_os_error(22)), // EINVAL
            None if self.tree.contains_key(rel) => Err(io::Error::from_raw_os_error(22)),
            None => Err(enoent()),
        }
    }

    fn stat(&mut self, rel: &str) -> Option<Attrs> {
        if !self.tree.contains_key(rel)
            && let Some(node) = self.disk_node(rel)
        {
            let (kind, mode, size) = match node {
                DiskNode::Dir(_) => (NodeKind::Dir, S_IFDIR | 0o755, 0),
                DiskNode::File(data) => (NodeKind::File, S_IFREG | 0o444, data.len() as u64),
                DiskNode::Link(t) => (NodeKind::Symlink, S_IFLNK | 0o777, t.len() as u64),
            };
            return Some(Attrs {
                kind,
                size,
                mode,
                uid: 0,
                gid: 0,
                atime: 0,
                mtime: 0,
                inode: Self::disk_inode(rel),
                nlink: 1,
                rdev: 0,
                dev: 0,
                blocks: None,
            });
        }
        let node = self.tree.get(rel)?;
        let (kind, mode, size) = match node {
            Node::Dir { .. } => (NodeKind::Dir, S_IFDIR | 0o755, 0),
            Node::File { data, .. } => {
                let len = self.live(rel).map_or(data.len(), |d| d.len());
                (NodeKind::File, S_IFREG | 0o444, len as u64)
            }
        };
        Some(Attrs {
            kind,
            size,
            mode,
            uid: 0,
            gid: 0,
            atime: 0,
            mtime: 0,
            inode: node.inode(),
            nlink: 1,
            rdev: 0,
            dev: 0,
            blocks: None,
        })
    }

    fn read_at(&mut self, rel: &str, off: u64, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(DiskNode::File(data)) = self.disk_node(rel) {
            let off = (off as usize).min(data.len());
            let n = buf.len().min(data.len() - off);
            buf[..n].copy_from_slice(&data[off..off + n]);
            return Ok(n);
        }
        let live = self.live(rel);
        match self.tree.get(rel) {
            Some(Node::File { data, .. }) => {
                let data = live.as_deref().unwrap_or(data.as_slice());
                let off = off as usize;
                if off >= data.len() {
                    return Ok(0);
                }
                let n = buf.len().min(data.len() - off);
                buf[..n].copy_from_slice(&data[off..off + n]);
                Ok(n)
            }
            Some(Node::Dir { .. }) => Err(io::Error::from_raw_os_error(21)), // EISDIR
            None => Err(enoent()),
        }
    }

    fn readdir(&mut self, rel: &str) -> io::Result<Vec<DirEntry>> {
        let tree = self.tree;
        let mut out = Vec::new();
        if let Some(DiskNode::Dir(entries)) = self.disk_node(rel) {
            for (name, kind) in entries {
                let inode = Self::disk_inode(&format!("{rel}/{name}"));
                out.push(DirEntry { name, kind, inode });
            }
        }
        match tree.get(rel) {
            Some(Node::Dir { .. }) => {}
            _ if !out.is_empty() => return Ok(out),
            Some(_) => return Err(enotdir()),
            None => return Err(enoent()),
        }
        for (path, node) in tree {
            if path.is_empty() || Self::parent_of(path) != rel {
                continue;
            }
            let kind = match node {
                Node::Dir { .. } => NodeKind::Dir,
                Node::File { .. } => NodeKind::File,
            };
            out.push(DirEntry {
                name: Self::base_name(path).to_string(),
                kind,
                inode: node.inode(),
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readdir_root_lists_top_level_dirs() {
        let mut fs = SysFs::new(1);
        let mut names: Vec<_> = fs
            .readdir("")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "block", "bus", "class", "dev", "devices", "firmware", "fs", "kernel", "module",
                "power",
            ]
        );
        // Every top-level entry is a directory.
        assert!(
            fs.readdir("")
                .unwrap()
                .iter()
                .all(|e| e.kind == NodeKind::Dir)
        );
    }

    #[test]
    fn read_kernel_ostype() {
        let mut fs = SysFs::new(1);
        let mut buf = [0u8; 32];
        let n = fs.read_at("kernel/ostype", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"Linux\n");
    }

    #[test]
    fn stat_dir_is_dir() {
        let mut fs = SysFs::new(1);
        let a = fs.stat("devices/system/cpu").unwrap();
        assert_eq!(a.kind, NodeKind::Dir);
        assert_eq!(a.mode, S_IFDIR | 0o755);
        assert_eq!(a.nlink, 1);
    }

    #[test]
    fn stat_file_is_read_only_reg() {
        let mut fs = SysFs::new(1);
        let a = fs.stat("kernel/osrelease").unwrap();
        assert_eq!(a.kind, NodeKind::File);
        assert_eq!(a.mode, S_IFREG | 0o444);
        assert_eq!(a.size, "6.1.0-nixvm\n".len() as u64);
    }

    #[test]
    fn cpu_online_matches_nproc() {
        let ncpu = 3;
        let mut fs = SysFs::new(ncpu);
        let mut buf = [0u8; 64];
        for name in ["online", "possible", "present"] {
            let path = format!("devices/system/cpu/{name}");
            let n = fs.read_at(&path, 0, &mut buf).unwrap();
            let text = std::str::from_utf8(&buf[..n]).unwrap();
            assert_eq!(text, cpu_range(ncpu));
        }
    }

    /// VMs of different sizes in one process each see their own count, in
    /// whatever order they're made.
    #[test]
    fn each_vm_sees_its_own_cpu_count() {
        let mut buf = [0u8; 16];
        let mut online = |fs: &mut SysFs| {
            let n = fs
                .read_at("devices/system/cpu/online", 0, &mut buf)
                .unwrap();
            String::from_utf8_lossy(&buf[..n]).into_owned()
        };
        let (mut four, mut one) = (SysFs::new(4), SysFs::new(1));
        assert_eq!(online(&mut four), "0-3\n");
        assert_eq!(online(&mut one), "0\n");
        assert_eq!(online(&mut SysFs::new(4)), "0-3\n");
        assert!(four.stat("devices/system/cpu/cpu3").is_some());
        assert!(one.stat("devices/system/cpu/cpu1").is_none());
    }

    #[test]
    fn per_cpu_dirs_match_nproc() {
        let ncpu = 3;
        let mut fs = SysFs::new(ncpu);
        let mut names: Vec<_> = fs
            .readdir("devices/system/cpu")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        names.sort();
        let mut expected: Vec<String> = (0..ncpu).map(|i| format!("cpu{i}")).collect();
        expected.extend(
            [
                "isolated",
                "kernel_max",
                "nohz_full",
                "online",
                "possible",
                "present",
            ]
            .iter()
            .map(|s| (*s).to_string()),
        );
        expected.sort();
        assert_eq!(names, expected);

        // Every per-cpu dir has an "online" file reporting "1", plus a
        // cpufreq/ and cache/index0/ subtree.
        for i in 0..ncpu {
            let path = format!("devices/system/cpu/cpu{i}/online");
            let mut buf = [0u8; 4];
            let n = fs.read_at(&path, 0, &mut buf).unwrap();
            assert_eq!(&buf[..n], b"1\n");

            let freq_path = format!("devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq");
            assert!(fs.stat(&freq_path).is_some());
            let cache_path = format!("devices/system/cpu/cpu{i}/cache/index0/type");
            assert!(fs.stat(&cache_path).is_some());
        }
    }

    #[test]
    fn ls_sys_devices_system_cpu_lists_expected_entries() {
        let mut fs = SysFs::new(1);
        let names: Vec<_> = fs
            .readdir("devices/system")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert!(names.contains(&"cpu".to_string()));
        assert!(names.contains(&"node".to_string()));
    }

    #[test]
    fn node0_present_with_meminfo_and_cpulist() {
        let mut fs = SysFs::new(1);
        let a = fs.stat("devices/system/node/node0").unwrap();
        assert_eq!(a.kind, NodeKind::Dir);
        let mut buf = [0u8; 256];
        let n = fs
            .read_at("devices/system/node/node0/meminfo", 0, &mut buf)
            .unwrap();
        assert!(String::from_utf8_lossy(&buf[..n]).contains("Node 0 MemTotal"));
    }

    #[test]
    fn class_and_block_and_cgroup_present() {
        let mut fs = SysFs::new(1);
        for path in [
            "class",
            "class/net",
            "class/tty",
            "class/mem",
            "block",
            "fs/cgroup",
        ] {
            assert_eq!(fs.stat(path).unwrap().kind, NodeKind::Dir, "{path}");
        }
    }

    #[test]
    fn transparent_hugepage_enabled_present() {
        let mut fs = SysFs::new(1);
        let mut buf = [0u8; 64];
        let n = fs
            .read_at("kernel/mm/transparent_hugepage/enabled", 0, &mut buf)
            .unwrap();
        assert!(String::from_utf8_lossy(&buf[..n]).contains("madvise"));
    }

    #[test]
    fn unknown_path_errors() {
        let mut fs = SysFs::new(1);
        assert!(fs.stat("nope").is_none());
        let mut buf = [0u8; 4];
        assert_eq!(
            fs.read_at("nope", 0, &mut buf).unwrap_err().raw_os_error(),
            Some(2)
        );
        assert_eq!(fs.readdir("nope").unwrap_err().raw_os_error(), Some(2));
    }

    #[test]
    fn readdir_on_file_is_enotdir() {
        let mut fs = SysFs::new(1);
        assert_eq!(
            fs.readdir("kernel/ostype").unwrap_err().raw_os_error(),
            Some(20)
        );
    }

    #[test]
    fn read_only_by_default() {
        assert!(SysFs::new(1).read_only());
    }

    #[test]
    fn class_net_lo_present_with_mtu_and_statistics() {
        let mut fs = SysFs::new(1);
        let mut buf = [0u8; 32];

        let n = fs.read_at("class/net/lo/mtu", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"65536\n");

        assert!(fs.stat("class/net/lo/statistics/rx_bytes").is_some());
        let n = fs
            .read_at("class/net/lo/statistics/rx_bytes", 0, &mut buf)
            .unwrap();
        assert_eq!(&buf[..n], b"0\n");

        let n = fs.read_at("class/net/lo/address", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"00:00:00:00:00:00\n");
        let n = fs.read_at("class/net/lo/operstate", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"unknown\n");
        let n = fs.read_at("class/net/lo/type", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"772\n");
    }

    #[test]
    fn ls_sys_class_net_lists_lo() {
        let mut fs = SysFs::new(1);
        let names: Vec<_> = fs
            .readdir("class/net")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, vec!["lo"]);
        assert_eq!(fs.stat("class/net/lo").unwrap().kind, NodeKind::Dir);
    }

    #[test]
    fn class_block_and_top_level_block_present() {
        let mut fs = SysFs::new(1);
        for path in ["class/block", "block"] {
            assert_eq!(fs.stat(path).unwrap().kind, NodeKind::Dir, "{path}");
        }
    }

    #[test]
    fn cpu0_cpufreq_and_cache_present() {
        let mut fs = SysFs::new(1);
        let mut buf = [0u8; 32];
        let n = fs
            .read_at(
                "devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
                0,
                &mut buf,
            )
            .unwrap();
        assert_eq!(&buf[..n], b"2000000\n");
        let n = fs
            .read_at(
                "devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq",
                0,
                &mut buf,
            )
            .unwrap();
        assert_eq!(&buf[..n], b"3000000\n");

        assert_eq!(
            fs.stat("devices/system/cpu/cpu0/cache/index0")
                .unwrap()
                .kind,
            NodeKind::Dir
        );
        let n = fs
            .read_at("devices/system/cpu/cpu0/cache/index0/level", 0, &mut buf)
            .unwrap();
        assert_eq!(&buf[..n], b"1\n");
        let n = fs
            .read_at("devices/system/cpu/cpu0/cache/index0/size", 0, &mut buf)
            .unwrap();
        assert_eq!(&buf[..n], b"32K\n");
    }

    #[test]
    fn cpu_kernel_max_isolated_and_nohz_full_present() {
        let mut fs = SysFs::new(1);
        let mut buf = [0u8; 32];
        let n = fs
            .read_at("devices/system/cpu/kernel_max", 0, &mut buf)
            .unwrap();
        assert_eq!(&buf[..n], b"255\n");
        let n = fs
            .read_at("devices/system/cpu/isolated", 0, &mut buf)
            .unwrap();
        assert_eq!(&buf[..n], b"\n");
        let n = fs
            .read_at("devices/system/cpu/nohz_full", 0, &mut buf)
            .unwrap();
        assert_eq!(&buf[..n], b"(null)\n");
    }

    #[test]
    fn kernel_security_and_module_dirs_present() {
        let mut fs = SysFs::new(1);
        for path in ["kernel/security", "module", "firmware"] {
            assert_eq!(fs.stat(path).unwrap().kind, NodeKind::Dir, "{path}");
        }
        let mut buf = [0u8; 16];
        let n = fs.read_at("kernel/profiling", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"0\n");
    }

    #[test]
    fn power_present() {
        let mut fs = SysFs::new(1);
        assert_eq!(fs.stat("power").unwrap().kind, NodeKind::Dir);
        let mut buf = [0u8; 32];
        let n = fs.read_at("power/state", 0, &mut buf).unwrap();
        assert!(String::from_utf8_lossy(&buf[..n]).contains("mem"));
    }

    #[test]
    fn cpu_files_follow_the_cpus_online() {
        let res = crate::resources::Resources::new(2, 0).with_max_cpus(4);
        let mut fs = SysFs::with_resources(res.clone());
        let read = |fs: &mut SysFs, p: &str| {
            let mut buf = [0u8; 64];
            let n = fs.read_at(p, 0, &mut buf).unwrap();
            assert_eq!(fs.stat(p).unwrap().size, n as u64, "{p}");
            String::from_utf8_lossy(&buf[..n]).into_owned()
        };
        assert_eq!(read(&mut fs, "devices/system/cpu/possible"), "0-3\n");
        assert_eq!(read(&mut fs, "devices/system/cpu/present"), "0-3\n");
        assert_eq!(read(&mut fs, "devices/system/cpu/online"), "0-1\n");
        assert_eq!(read(&mut fs, "devices/system/cpu/cpu3/online"), "0\n");
        res.set_cpus(4).unwrap();
        assert_eq!(read(&mut fs, "devices/system/cpu/online"), "0-3\n");
        assert_eq!(read(&mut fs, "devices/system/cpu/cpu3/online"), "1\n");
        res.set_cpus(1).unwrap();
        assert_eq!(read(&mut fs, "devices/system/cpu/online"), "0\n");
        assert_eq!(read(&mut fs, "devices/system/node/node0/cpulist"), "0\n");
        assert_eq!(read(&mut fs, "devices/system/cpu/cpu1/online"), "0\n");
    }
}
