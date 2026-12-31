//! Snapshots of inotify instances (docs/snapshot.md): their watches, the
//! events not read yet, and the limits of `/proc/sys/fs/inotify/`.
//!
//! An instance is an open file description: its descriptors (the `dup`s and
//! fork children's, and those in flight on a socket) refer to it by index,
//! like the event descriptors of area ipc.
//!
//! A watch is on a node, which the snapshot has no number for that a
//! restore is sure to give again on every filesystem — a host directory's
//! files have the host's inode numbers, and may be another host's after a
//! migration. So a watch is recorded by a path that names the watched node,
//! in the mount namespace and under the root directory of the task that
//! added it, and the restore looks the path up again: the path it was added
//! by (kept up with renames made in that same view), or for a file
//! unlinked while open the hidden name it lives on under. A watch no such
//! path names any more (renamed through another mount namespace, or by a
//! path through a symbolic link; another name of it unlinked) is recorded
//! by its mount and inode number, which a restore gives again wherever the
//! filesystem is the same one: those a snapshot carries (tmpfs, an
//! overlay's upper layer), and a host directory checked to be the one it
//! was. A watch that can be recorded neither way, and one whose path names
//! nothing at the restore, fail the snapshot or the restore by name: a
//! restored instance never has fewer watches than it had.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::ipc::NodeNames;
use super::{SnapshotError, corrupt, unsupported};
use crate::kernel::fsnotify::{
    Event, MAX_QUEUED_EVENTS, MAX_USER_INSTANCES, MAX_USER_WATCHES, WatchPath, inm,
};
use crate::kernel::inotify::Inotify;
use crate::kernel::{Fd, Kernel};
use crate::snapshot::image::{self as img, MachineImage};

/// The instances the descriptors met so far refer to.
#[derive(Default)]
pub(super) struct Capture {
    files: Vec<Arc<Inotify>>,
    index: BTreeMap<u64, u64>,
}

impl Capture {
    /// Fill in `f` for descriptor `fd` if it's an inotify instance's:
    /// whether it was.
    pub(super) fn fd(&mut self, fd: &Fd, f: &mut img::FdImage) -> bool {
        let Fd::Inotify(file) = fd else {
            return false;
        };
        "inotify".clone_into(&mut f.kind);
        let files = &mut self.files;
        f.index = *self.index.entry(file.id()).or_insert_with(|| {
            files.push(Arc::clone(file));
            files.len() as u64 - 1
        });
        true
    }
}

/// Gather the instances the descriptors (all imaged by now, in `cap`) refer
/// to, and the limits, into `m`. The machine is stopped.
pub(super) fn capture(
    k: &Kernel,
    cap: &Capture,
    names: &NodeNames,
    m: &mut MachineImage,
) -> Result<(), SnapshotError> {
    let n = &k.fsnotify;
    let limits = [
        n.max_user_watches.load(Ordering::Relaxed),
        n.max_user_instances.load(Ordering::Relaxed),
        n.max_queued_events.load(Ordering::Relaxed),
    ];
    if limits != [MAX_USER_WATCHES, MAX_USER_INSTANCES, MAX_QUEUED_EVENTS] {
        m.inotify_limits = limits.to_vec();
    }
    for (node, dir, name) in n.unlinked_names() {
        // (Of a filesystem unmounted since: nothing hears of it.)
        if let (Ok(node), Ok(dir)) = (names.node(node), names.node(dir)) {
            m.inotify_unlinked
                .push(img::InotifyUnlinkedImage { node, dir, name });
        }
    }
    if cap.files.is_empty() {
        return Ok(());
    }
    let mut vfs = k.vfs.lock().unwrap();
    let hidden: Vec<String> = k
        .orphans
        .lock()
        .unwrap()
        .iter()
        .map(|o| o.file.to_string())
        .collect();
    for file in &cap.files {
        // (Nothing is looked up with the instance's lock held.)
        let Some((mut image, watches)) = file.with(|g| {
            let image = img::InotifyImage {
                nonblock: file.nonblock(),
                uid: g.uid,
                max_events: g.max_events as u64,
                last_wd: g.last_wd,
                queued: g.queued,
                watches: Vec::new(),
                events: g
                    .queue
                    .iter()
                    .map(|e| img::InotifyEventImage {
                        wd: e.wd,
                        mask: e.mask,
                        cookie: e.cookie,
                        name: e.name.as_deref().map(str::to_owned),
                    })
                    .collect(),
            };
            (image, g.watches.clone())
        }) else {
            return Err(corrupt("a descriptor of no inotify instance"));
        };
        for (wd, mut w) in watches {
            let (mnt_ns, root, watched) = (w.at.mnt_ns, w.at.root.clone(), w.node);
            let mut names_it = |path: &str| {
                vfs.stat_in(mnt_ns, &root, path)
                    .is_some_and(|a| (a.dev, a.inode) == watched)
            };
            let by_path = names_it(&w.at.path)
                || match hidden.iter().find(|o| names_it(o)) {
                    Some(o) => {
                        o.clone_into(&mut w.at.path);
                        true
                    }
                    None => false,
                };
            let node = if by_path {
                None
            } else {
                Some(names.node(w.node).map_err(|_| {
                    unsupported(format!(
                        "an inotify watch (descriptor {wd}, added as {:?}) on a file of a \
                         filesystem that isn't mounted any more",
                        w.at.path
                    ))
                })?)
            };
            image.watches.push(img::InotifyWatchImage {
                wd,
                mask: w.mask
                    | if w.excl_unlink { inm::EXCL_UNLINK } else { 0 }
                    | if w.oneshot { inm::ONESHOT } else { 0 }
                    | if w.dir { inm::ISDIR } else { 0 },
                path: w.at.path,
                mnt_ns: w.at.mnt_ns,
                root: w.at.root,
                node,
            });
        }
        m.inotifies.push(image);
    }
    Ok(())
}

/// The instances made from a snapshot, for the descriptors that refer to
/// them.
#[derive(Default)]
pub(super) struct Load {
    files: Vec<Arc<Inotify>>,
}

impl Load {
    /// The descriptor `f` (of kind `inotify`) names.
    pub(super) fn fd(&self, f: &img::FdImage) -> Result<Fd, SnapshotError> {
        usize::try_from(f.index)
            .ok()
            .and_then(|i| self.files.get(i))
            .map(|file| Fd::Inotify(Arc::clone(file)))
            .ok_or_else(|| corrupt("a descriptor of no inotify instance"))
    }
}

/// Make the instances `m` records again, each with every watch it had (on
/// the node its path names now, or the node recorded) and its queue, and
/// set the limits. The mounts are restored by now.
pub(super) fn load(k: &Kernel, m: &MachineImage) -> Result<Load, SnapshotError> {
    let n = Arc::clone(&k.fsnotify);
    let knobs = [
        &n.max_user_watches,
        &n.max_user_instances,
        &n.max_queued_events,
    ];
    match m.inotify_limits.as_slice() {
        [] => {}
        limits if limits.len() == knobs.len() => {
            for (knob, &v) in knobs.iter().zip(limits) {
                knob.store(v, Ordering::Relaxed);
            }
        }
        _ => return Err(corrupt("inotify limits")),
    }
    let mut load = Load::default();
    let mut vfs = k.vfs.lock().unwrap();
    for u in &m.inotify_unlinked {
        let mut key = |node: &img::NodeImage| {
            vfs.stat(&node.mount)
                .map(|a| (a.dev, node.ino))
                .ok_or_else(|| {
                    corrupt(format!(
                        "an unlinked file's name on {}, which isn't mounted",
                        node.mount
                    ))
                })
        };
        let (node, dir) = (key(&u.node)?, key(&u.dir)?);
        n.restore_unlinked(node, dir, u.name.clone());
    }
    for image in &m.inotifies {
        // What was there is there again, whatever the limits say.
        let file = k.restored_inotify(image.uid, image.nonblock);
        for w in &image.watches {
            let node = match &w.node {
                None => vfs
                    .stat_in(w.mnt_ns, &w.root, &w.path)
                    .map(|a| (a.dev, a.inode))
                    .ok_or_else(|| {
                        SnapshotError::Incompatible(format!(
                            "inotify watch {} is on {:?}, which isn't there any more",
                            w.wd, w.path
                        ))
                    })?,
                Some(node) => {
                    let dev = vfs.stat(&node.mount).map(|a| a.dev).ok_or_else(|| {
                        corrupt(format!(
                            "an inotify watch on {}, which isn't mounted",
                            node.mount
                        ))
                    })?;
                    (dev, node.ino)
                }
            };
            let at = WatchPath {
                path: w.path.clone(),
                mnt_ns: w.mnt_ns,
                root: w.root.clone(),
            };
            if w.wd < 1 || n.restore_watch(file.id(), node, w.mask, at, w.wd).is_none() {
                return Err(corrupt(format!(
                    "inotify watch {} ({:?}): two watches of one instance on one file",
                    w.wd, w.path
                )));
            }
            // A host directory's changes from outside are asked for again.
            if w.node.is_none() && vfs.stat_in(w.mnt_ns, &w.root, &w.path).is_some() {
                let (ns, root) = vfs.entered();
                vfs.enter(w.mnt_ns, &w.root);
                k.host_watch(&mut vfs, &w.path, node);
                vfs.enter(ns, &root);
            }
        }
        let events = image
            .events
            .iter()
            .map(|e| Event {
                wd: e.wd,
                mask: e.mask,
                cookie: e.cookie,
                name: e.name.as_deref().map(Into::into),
            })
            .collect();
        n.cookies_after(image.events.iter().map(|e| e.cookie).max().unwrap_or(0));
        file.with(|g| {
            g.max_events = usize::try_from(image.max_events).unwrap_or(usize::MAX);
            g.last_wd = image.last_wd.max(0);
            g.restore_queue(events, image.queued);
        });
        load.files.push(file);
    }
    Ok(load)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every key this area added to the machine state reads back as written.
    #[test]
    fn the_machine_state_keeps_every_inotify_field() {
        let m = MachineImage {
            inotify_unlinked: vec![img::InotifyUnlinkedImage {
                node: img::NodeImage {
                    mount: "/tmp".into(),
                    ino: 7,
                },
                dir: img::NodeImage {
                    mount: "/tmp".into(),
                    ino: 2,
                },
                name: "gone".into(),
            }],
            inotify_limits: vec![7, 8, 9],
            inotifies: vec![img::InotifyImage {
                nonblock: true,
                uid: 1000,
                max_events: 16,
                last_wd: 3,
                queued: 5,
                watches: vec![
                    img::InotifyWatchImage {
                        wd: 1,
                        mask: inm::MODIFY | inm::ONESHOT,
                        path: "/tmp/a".into(),
                        mnt_ns: 2,
                        root: "/r".into(),
                        node: None,
                    },
                    img::InotifyWatchImage {
                        wd: 3,
                        mask: inm::ALL_EVENTS,
                        path: "/tmp/gone".into(),
                        node: Some(img::NodeImage {
                            mount: "/tmp".into(),
                            ino: 42,
                        }),
                        ..Default::default()
                    },
                ],
                events: vec![
                    img::InotifyEventImage {
                        wd: 1,
                        mask: inm::CREATE,
                        cookie: 0,
                        name: Some("x".into()),
                    },
                    img::InotifyEventImage {
                        wd: -1,
                        mask: inm::Q_OVERFLOW,
                        ..Default::default()
                    },
                ],
            }],
            ..Default::default()
        };
        use crate::snapshot::rec;
        let back = rec::from_slice::<MachineImage>(&rec::to_vec(&m)).unwrap();
        assert_eq!(back, m);
        assert_eq!(back.inotify_limits, [7, 8, 9]);
        let i = &back.inotifies[0];
        assert!(i.nonblock);
        assert_eq!((i.uid, i.max_events, i.last_wd, i.queued), (1000, 16, 3, 5));
        assert_eq!(i.watches.len(), 2);
        let w = &i.watches[0];
        assert_eq!(
            (w.wd, w.mask, w.path.as_str(), w.mnt_ns, w.root.as_str()),
            (1, inm::MODIFY | inm::ONESHOT, "/tmp/a", 2, "/r")
        );
        assert!(w.node.is_none());
        let node = i.watches[1].node.as_ref().unwrap();
        assert_eq!((node.mount.as_str(), node.ino), ("/tmp", 42));
        assert_eq!(i.events[0].name.as_deref(), Some("x"));
        assert_eq!((i.events[1].wd, i.events[1].mask), (-1, inm::Q_OVERFLOW));
    }
}
