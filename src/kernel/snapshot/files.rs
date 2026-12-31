//! Snapshot area **files** (docs/snapshot.md, § 6 "Descriptors and files"):
//! what the descriptor tables and open file descriptions don't say by
//! themselves — descriptors' `fcntl` attributes, open files that were
//! unlinked (their hidden names: the contents are in their filesystems'
//! trees like any other file's), record/OFD/`flock` locks and memfd seals.
//!
//! Written as one [`img::FilesImage`] in a critical [`kind::FILES`] chunk,
//! and only when there is any of it, so a nixvm that doesn't know it refuses
//! such a snapshot rather than restore it without its locks.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use super::super::fcntl::Holder;
use super::super::{FdTable, Kernel, Shared};
use super::unsupported;
use crate::fs::mount::{GLOBAL_DIR, SharedFs};
use crate::snapshot::SnapshotError;
use crate::snapshot::image as img;

impl Kernel {
    /// The files area's state, if there is any: `files_map` gives the
    /// snapshot's index of each descriptor table slot, `holder` that of each
    /// open file description (by identity).
    pub(super) fn capture_files(
        &self,
        sh: &Shared,
        files_map: &BTreeMap<usize, u32>,
        holder: impl Fn(usize) -> Option<Holder>,
        filesystems: &[(String, SharedFs)],
    ) -> Result<Option<img::FilesImage>, SnapshotError> {
        let mut out = img::FilesImage {
            compat: img::FILES_COMPAT,
            ..img::FilesImage::default()
        };
        for (&slot, &table) in files_map {
            let Some(t) = sh.file_tables[slot].as_ref() else {
                continue;
            };
            for (fd, m) in t.metas() {
                out.fd_meta.push(img::FdMetaImage {
                    table,
                    fd,
                    owner_type: m.owner.0,
                    owner: m.owner.1,
                    sig: m.sig,
                    lease: m.lease,
                    notify: m.notify,
                    rw_hint: m.rw_hint,
                });
            }
        }
        for (i, o) in self.orphans.lock().unwrap().iter().enumerate() {
            out.orphans.push(o.file.to_string());
            out.names.push(o.name.clone().unwrap_or_default());
            if !o.linkable {
                out.nameless.push(i as u64);
            }
        }
        // Each filesystem's device, its index and where it's mounted.
        let mut devs = BTreeMap::new();
        {
            let vfs = self.vfs.lock().unwrap();
            for (i, (point, fs)) in filesystems.iter().enumerate() {
                if let Some(dev) = vfs.fs_dev(fs) {
                    devs.insert(dev, (Some(i as u32), point.clone()));
                }
            }
            if let Some(dev) = vfs.dev_at(GLOBAL_DIR) {
                devs.insert(dev, (None, GLOBAL_DIR.to_string()));
            }
        }
        self.locks
            .lock()
            .unwrap()
            .snapshot_image(holder, |dev| devs.get(&dev).cloned(), &mut out)
            .map_err(unsupported)?;
        if out.fd_meta.is_empty()
            && out.orphans.is_empty()
            && out.records.is_empty()
            && out.flocks.is_empty()
            && out.dir_records.is_empty()
            && out.dir_flocks.is_empty()
            && out.seals.is_empty()
        {
            return Ok(None);
        }
        out.orphan_seq = self.orphan_seq.load(Ordering::Relaxed);
        Ok(Some(out))
    }

    /// Put the files area's state back: `holder` gives the identity of
    /// a restored open file description, `tables` the restored descriptor tables.
    pub(super) fn restore_files(
        &self,
        f: &img::FilesImage,
        holder: impl Fn(Holder) -> Option<usize>,
        tables: &mut [FdTable],
    ) -> Result<(), SnapshotError> {
        for m in &f.fd_meta {
            let t = tables
                .get_mut(m.table as usize)
                .ok_or_else(|| super::corrupt("fcntl attributes of no descriptor table"))?;
            if t.get(m.fd).is_none() {
                return Err(super::corrupt("fcntl attributes of no descriptor"));
            }
            let meta = t.meta_mut(m.fd);
            meta.owner = (m.owner_type, m.owner);
            meta.sig = m.sig;
            meta.lease = m.lease;
            meta.notify = m.notify;
            meta.rw_hint = m.rw_hint;
        }
        // (They stay the snapshot's until this machine runs.)
        self.snap.carry_on();
        let mut vfs = self.vfs.lock().unwrap();
        for (i, path) in f.orphans.iter().enumerate() {
            self.add_orphan(&mut vfs, path, !f.nameless.contains(&(i as u64)));
            if let Some(name) = f.names.get(i).filter(|n| !n.is_empty())
                && let Some(o) = self.orphans.lock().unwrap().last_mut()
            {
                o.name = Some(name.clone());
            }
        }
        let filesystems = vfs.snapshot_tables().filesystems;
        let dev = |fs: Option<u32>, point: &str| {
            fs.and_then(|i| filesystems.get(i as usize))
                .filter(|(p, _)| p == point)
                .and_then(|(_, fs)| vfs.fs_dev(fs))
                .or_else(|| vfs.dev_at(point))
        };
        self.orphan_seq
            .fetch_max(f.orphan_seq, std::sync::atomic::Ordering::Relaxed);
        self.locks
            .lock()
            .unwrap()
            .restore_image(f, holder, dev)
            .map_err(super::corrupt)
    }
}
