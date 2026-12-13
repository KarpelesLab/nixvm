//! A VM checkpoint references a settled qcow2 parent. The running VM and
//! each restoration have separate writable children. Validate the entire
//! backing chain, since a tiny top layer may contain almost none of the data.

use fstool::block::Qcow2Backend;
use std::fmt::Write;
use std::path::Path;

use crate::fs::{FsToolMount, MountFs, Overlay, SnapRef};
use crate::sandbox::Controller;
use crate::snapshot::{SnapshotError, image as img};

use super::{SourceOpts, open_source, source_image_digested, verify_image};

pub(in crate::kernel::snapshot) fn checkpoint(
    fs: &mut dyn MountFs,
    digest: bool,
) -> Result<img::Qcow2Image, SnapshotError> {
    let Some(SnapRef::Qcow2 { lower }) = fs.snapshot_ref() else {
        return Err(SnapshotError::Unsupported("expected a qcow2 volume".into()));
    };
    let disk = fs
        .as_qcow2_mut()
        .ok_or_else(|| SnapshotError::Unsupported("missing qcow2 volume".into()))?;
    let path = disk.snapshot_qcow2()?;
    let (_, _, max_bytes) = disk.qcow2_info().unwrap();
    let chain = Qcow2Backend::backing_chain(&path).map_err(std::io::Error::other)?;
    let mut layers = Vec::new();
    for layer in std::iter::once(path).chain(chain) {
        let reference =
            crate::fs::fstoolfs::image_file("qcow2 layer", &layer, None).ok_or_else(|| {
                SnapshotError::Unsupported(format!("can't fingerprint {}", layer.display()))
            })?;
        layers.push(source_image_digested(&reference, digest));
    }
    Ok(img::Qcow2Image {
        layers,
        max_bytes,
        lower: lower.as_ref().map(|s| source_image_digested(s, digest)),
    })
}

pub(super) fn open_qcow2(
    image: &img::Qcow2Image,
    opts: &SourceOpts,
) -> Result<Box<dyn MountFs>, String> {
    let (frozen, parents) = image.layers.split_first().ok_or("missing qcow2 parent")?;
    let base = Path::new(&frozen.path);
    verify_image(frozen, opts.force, opts.verify)?;
    let chain =
        Qcow2Backend::backing_chain(base).map_err(|e| format!("{}: {e}", base.display()))?;
    if chain.len() != parents.len() {
        return Err(format!(
            "{}: qcow2 backing chain length changed",
            base.display()
        ));
    }
    for (path, parent) in chain.iter().zip(parents) {
        if path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?
            != Path::new(&parent.path)
        {
            return Err(format!("{}: qcow2 backing chain changed", base.display()));
        }
        verify_image(parent, opts.force, opts.verify)?;
    }
    let lower = image
        .lower
        .as_ref()
        .map(|s| open_source(s, opts))
        .transpose()?;
    let disk = Box::new(
        FsToolMount::restore_qcow2(base, image.max_bytes)
            .map_err(|e| format!("can't branch from {}: {e}", base.display()))?,
    );
    Ok(match lower {
        Some(lower) => Box::new(Overlay::new(lower, disk)),
        None => disk,
    })
}

impl Controller {
    /// Mounted qcow2 volumes and overlay uppers, one per line. Paths are
    /// escaped with Rust's string debug syntax so line breaks cannot inject
    /// protocol responses.
    #[allow(clippy::unnecessary_debug_formatting)] // preserve quoting and escaping on the wire
    pub fn disks(&self) -> Result<String, String> {
        self.handle().map_err(|e| e.to_string())?.on_scheduler(|k| {
            let tables = k.vfs.lock().unwrap().snapshot_tables();
            let mut text = String::new();
            for (point, mount) in tables.filesystems {
                let mut fs = mount.lock().unwrap();
                if let Some((path, bytes, max)) = fs.as_qcow2_mut().and_then(|v| v.qcow2_info()) {
                    let _ = writeln!(
                        text,
                        "qcow2 {point:?} {path:?} {bytes} {}",
                        max.map_or_else(|| "-".to_owned(), |n| n.to_string())
                    );
                }
            }
            Ok(text)
        })
    }

    /// Take a disk-only snapshot while all vCPUs are stopped and return
    /// the frozen parent's absolute path, terminated by a newline.
    pub fn disk_snapshot(&self, point: &str) -> Result<String, String> {
        let point = point.to_owned();
        self.handle()
            .map_err(|e| e.to_string())?
            .on_scheduler(move |k| {
                let tables = k.vfs.lock().unwrap().snapshot_tables();
                let mut found = None;
                for (p, mount) in tables.filesystems {
                    if p == point
                        && mount.lock().unwrap().as_qcow2_mut().is_some()
                        && found.replace(mount).is_some()
                    {
                        return Err("more than one qcow2 volume at this mount".into());
                    }
                }
                let volume = found.ok_or("no qcow2 volume at this mount")?;
                let mut fs = volume.lock().unwrap();
                let disk = fs.as_qcow2_mut().unwrap();
                let (path, _, _) = disk.qcow2_info().unwrap();
                if path.to_str().is_none_or(|s| s.contains(['\n', '\r'])) {
                    return Err("disk path cannot be represented on one UTF-8 line".into());
                }
                let path = disk.snapshot_qcow2().map_err(|e| e.to_string())?;
                Ok(format!("{}\n", path.display()))
            })
    }
}
