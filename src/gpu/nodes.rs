//! The filesystem nodes a guest's libdrm and Mesa look for to find a GPU:
//! `/dev/dri/renderD128`, and the sysfs entries that say it is a virtio-gpu
//! (PCI `1af4:1050`, driver `virtio_gpu`) so Mesa's loader picks `virgl`.
//!
//! libdrm (`drmGetDevices2`, `drmGetDevice2`) walks
//! `/sys/dev/char/226:128` → `/sys/devices/pci0000:00/0000:00:02.0/drm/
//! renderD128`, reads `device/subsystem` (a link ending in `pci`), the PCI
//! function's `vendor`/`device`/… files, and lists `device/drm`. These are
//! small fixed trees added at their places when a GPU is attached
//! ([`nodes`], [`crate::fs::devnodes`]), so a guest without one sees exactly
//! what it did before.

use crate::fs::devnodes::DevNode;

/// `DRM_MAJOR`.
pub const DRM_MAJOR: u64 = 226;
/// The render node's minor.
pub const RENDER_MINOR: u64 = 128;
/// The render node's guest path.
pub const RENDER_NODE: &str = "/dev/dri/renderD128";
/// The PCI function the device claims to be.
pub const PCI_SLOT: &str = "0000:00:02.0";
/// virtio's PCI vendor and the modern virtio-gpu device id.
pub const PCI_VENDOR: u16 = 0x1af4;
pub const PCI_DEVICE: u16 = 0x1050;

/// `st_rdev` of the render node (glibc's `makedev` encoding).
#[must_use]
pub const fn render_rdev() -> u64 {
    ((DRM_MAJOR & 0xfff) << 8) | (RENDER_MINOR & 0xff)
}

/// The PCI function's first 64 bytes of config space: what libdrm reads
/// when it wants the revision too.
fn pci_config() -> Vec<u8> {
    let mut c = vec![0u8; 64];
    c[0..2].copy_from_slice(&PCI_VENDOR.to_le_bytes());
    c[2..4].copy_from_slice(&PCI_DEVICE.to_le_bytes());
    c[8] = 1; // revision
    c[9..12].copy_from_slice(&[0x00, 0x00, 0x03]); // class: display controller
    c[44..46].copy_from_slice(&PCI_VENDOR.to_le_bytes());
    c[46..48].copy_from_slice(&0x1100u16.to_le_bytes());
    c
}

fn text(s: &str) -> DevNode {
    DevNode::text(s)
}

/// `(path, node)` pairs with owned paths.
fn tree(nodes: Vec<(&str, DevNode)>) -> Vec<(String, DevNode)> {
    nodes.into_iter().map(|(p, n)| (p.to_string(), n)).collect()
}

/// The nodes a GPU adds, by mount point (see [`crate::fs::devnodes`]).
#[must_use]
pub fn nodes() -> Vec<(&'static str, Vec<(String, DevNode)>)> {
    let dev = tree(vec![
        ("renderD128", DevNode::Char(render_rdev())),
        ("by-path", DevNode::Dir),
        (
            "by-path/pci-0000:00:02.0-render",
            DevNode::link("../renderD128"),
        ),
    ]);
    let dev_char = tree(vec![(
        "226:128",
        DevNode::link("../../devices/pci0000:00/0000:00:02.0/drm/renderD128"),
    )]);
    let uevent = format!(
        "DRIVER=virtio-pci\nPCI_CLASS=30000\nPCI_ID={PCI_VENDOR:04X}:{PCI_DEVICE:04X}\n\
         PCI_SUBSYS_ID={PCI_VENDOR:04X}:1100\nPCI_SLOT_NAME={PCI_SLOT}\n"
    );
    let devices = tree(vec![
        (PCI_SLOT, DevNode::Dir),
        ("0000:00:02.0/vendor", text("0x1af4\n")),
        ("0000:00:02.0/device", text("0x1050\n")),
        ("0000:00:02.0/subsystem_vendor", text("0x1af4\n")),
        ("0000:00:02.0/subsystem_device", text("0x1100\n")),
        ("0000:00:02.0/revision", text("0x01\n")),
        ("0000:00:02.0/class", text("0x030000\n")),
        ("0000:00:02.0/boot_vga", text("1\n")),
        ("0000:00:02.0/config", DevNode::File(pci_config())),
        ("0000:00:02.0/uevent", DevNode::File(uevent.into_bytes())),
        ("0000:00:02.0/subsystem", DevNode::link("../../../bus/pci")),
        ("0000:00:02.0/drm", DevNode::Dir),
        ("0000:00:02.0/drm/renderD128", DevNode::Dir),
        ("0000:00:02.0/drm/renderD128/dev", text("226:128\n")),
        (
            "0000:00:02.0/drm/renderD128/uevent",
            text("MAJOR=226\nMINOR=128\nDEVNAME=dri/renderD128\nDEVTYPE=drm_minor\n"),
        ),
        (
            "0000:00:02.0/drm/renderD128/device",
            DevNode::link("../../../0000:00:02.0"),
        ),
        (
            "0000:00:02.0/drm/renderD128/subsystem",
            DevNode::link("../../../../../class/drm"),
        ),
    ]);
    let bus = tree(vec![
        ("devices", DevNode::Dir),
        (
            "devices/0000:00:02.0",
            DevNode::link("../../../devices/pci0000:00/0000:00:02.0"),
        ),
        ("drivers", DevNode::Dir),
    ]);
    let class = tree(vec![
        (
            "renderD128",
            DevNode::link("../../devices/pci0000:00/0000:00:02.0/drm/renderD128"),
        ),
        ("version", text("drm 1.1.0 20060810\n")),
    ]);
    vec![
        ("/dev/dri", dev),
        ("/sys/dev/char", dev_char),
        ("/sys/devices/pci0000:00", devices),
        ("/sys/bus/pci", bus),
        ("/sys/class/drm", class),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::devnodes::DevNodes;
    use crate::fs::{MountFs, NodeKind};

    #[test]
    fn trees_answer_what_libdrm_reads() {
        let mut reg = DevNodes::default();
        let mut m: Vec<_> = nodes()
            .into_iter()
            .map(|(p, n)| reg.add(p, n).unwrap())
            .collect();
        let dev = &mut m[0];
        let a = dev.stat("renderD128").unwrap();
        assert_eq!(a.kind, NodeKind::CharDevice);
        assert_eq!(a.rdev, 0xe280);
        let names: Vec<String> = dev
            .readdir("")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, ["renderD128", "by-path"]);
        let devices = &mut m[2];
        let mut buf = [0u8; 16];
        let n = devices.read_at("0000:00:02.0/vendor", 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"0x1af4\n");
        assert!(
            devices
                .readlink("0000:00:02.0/subsystem")
                .unwrap()
                .ends_with("/pci")
        );
        let drm: Vec<String> = devices
            .readdir("0000:00:02.0/drm")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(drm, ["renderD128"]);
        let mut cfg = [0u8; 64];
        devices.read_at("0000:00:02.0/config", 0, &mut cfg).unwrap();
        assert_eq!(&cfg[0..4], &[0xf4, 0x1a, 0x50, 0x10]);
    }
}
