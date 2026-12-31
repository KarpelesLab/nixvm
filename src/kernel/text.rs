//! Running programs and the files open for writing, which keep off each other
//! (`ETXTBSY`): Linux's `i_writecount`, `get_write_access` and
//! `exe_file_deny_write_access`.
//!
//! - A regular file `open` opens for writing is being written for as long as
//!   its open file description lives: through any descriptor of it, a forked
//!   child's or one in flight in a socket included, or a mapping. It can't be
//!   executed then, neither as the program, nor as a script, nor as the
//!   dynamic linker. (What `memfd_create` returns doesn't count: it isn't
//!   opened.)
//! - A program can't be opened for writing or truncated by its name while a
//!   process runs it. Only the program itself: a script or the dynamic linker
//!   can be, once they are loaded, and so can libraries.
//!
//! A running program is held as an open file is, so `/proc/<pid>/exe` leads to
//! it wherever it is renamed to, and after it's unlinked.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use super::orphan::ORPHAN_PREFIX;
use super::{Kernel, ProcInfo, RunState, ServiceCtx, err};
use crate::abi::errno::Errno;
use crate::fs::{Attrs, MountTable, NodeKind, OpenPath};
use crate::snapshot::image::TaskImage;

/// The open file descriptions that write each file, by device and inode (a
/// file opened for writing is in an overlay's upper layer: it keeps those).
type Writers = Arc<Mutex<HashMap<(u64, u64), usize>>>;

/// What is written and what runs.
#[derive(Debug, Default)]
pub(super) struct TextFiles {
    writers: Writers,
    running: Mutex<Vec<Weak<Program>>>,
}

/// The program file a process runs (`mm->exe_file`), shared with the children
/// it forks.
#[derive(Debug)]
pub(super) struct Program(OpenPath);

/// An open file description that writes to a file.
struct Writer {
    writers: Writers,
    node: (u64, u64),
}

impl Drop for Writer {
    fn drop(&mut self) {
        let mut writers = self.writers.lock().unwrap();
        if let Some(n) = writers.get_mut(&self.node) {
            *n -= 1;
            if *n == 0 {
                writers.remove(&self.node);
            }
        }
    }
}

/// Whether `cx`'s task is one of Darwin's, which has no `ETXTBSY`.
fn is_darwin(cx: &ServiceCtx) -> bool {
    #[cfg(feature = "darwin")]
    return cx.cur.darwin.is_some();
    #[cfg(not(feature = "darwin"))]
    {
        let _ = cx;
        false
    }
}

impl Kernel {
    /// Count `file`, just opened for writing and found to be `a`, as written
    /// for as long as it stays open (`file_get_write_access`).
    pub(super) fn count_writer(&self, file: &OpenPath, a: &Attrs) {
        if a.kind != NodeKind::File {
            return;
        }
        let writers = Arc::clone(&self.text.writers);
        let node = (a.dev, a.inode);
        *writers.lock().unwrap().entry(node).or_default() += 1;
        file.keep(Arc::new(Writer { writers, node }));
    }

    /// `ETXTBSY` if the file `a` at `abs`, to be written, is a program some
    /// process runs (`get_write_access`).
    pub(super) fn deny_write(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        abs: &str,
        a: &Attrs,
    ) -> Result<(), i64> {
        // (A program is held open where it is; it may have other names.)
        if a.kind != NodeKind::File || is_darwin(cx) || !(vfs.is_open(abs) || a.nlink > 1) {
            return Ok(());
        }
        let running: Vec<Arc<Program>> = {
            let running = self.text.running.lock().unwrap();
            running.iter().filter_map(Weak::upgrade).collect()
        };
        // (By where it is first: a copy-up gives it another inode.)
        let busy = running.iter().any(|p| {
            vfs.is_at(&p.0, abs)
                || a.nlink > 1
                    && vfs
                        .stat_open(&p.0)
                        .is_some_and(|r| (r.dev, r.inode) == (a.dev, a.inode))
        });
        if busy {
            Err(err(Errno::ETXTBSY))
        } else {
            Ok(())
        }
    }

    /// Whether the caller may execute the file at `abs`, as `execve` opens it
    /// (`do_open_execat`): only a regular file it has the permission to (root
    /// needs an execute bit too), and none that is being written.
    pub(super) fn open_exec(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        abs: &str,
    ) -> Result<(), i64> {
        let a = vfs.stat(abs).ok_or_else(|| err(Errno::ENOENT))?;
        if a.kind != NodeKind::File || !self.may_exec(vfs, cx, &a, abs) {
            return Err(err(Errno::EACCES));
        }
        let writers = self.text.writers.lock().unwrap();
        if writers.contains_key(&(a.dev, a.inode)) && !is_darwin(cx) {
            return Err(err(Errno::ETXTBSY));
        }
        Ok(())
    }

    /// Hold the file at `abs` as the program a process runs.
    pub(super) fn run_program(&self, vfs: &mut MountTable, abs: &str) -> Option<Arc<Program>> {
        vfs.stat(abs).filter(|a| a.kind == NodeKind::File)?;
        let program = Arc::new(Program(vfs.open_path(abs)));
        let mut running = self.text.running.lock().unwrap();
        running.retain(|p| p.strong_count() > 0);
        running.push(Arc::downgrade(&program));
        Some(program)
    }
}

impl Kernel {
    /// Hold the programs of the tasks a snapshot restored, `images`.
    pub(super) fn hold_programs(&mut self, images: &[TaskImage]) {
        let hidden: HashMap<i32, &str> = images
            .iter()
            .filter(|t| !t.exe_at.is_empty())
            .map(|t| (t.pid, t.exe_at.as_str()))
            .collect();
        let mut sh = self.shared.lock().unwrap();
        let vfs = &mut *self.vfs.lock().unwrap();
        for p in sh.procs.iter_mut().flatten() {
            if !matches!(p.info.run, RunState::Zombie(_)) {
                vfs.enter(p.info.ns.mnt, "/");
                let at = hidden.get(&p.info.pid).copied();
                p.info.program = self.run_program(vfs, at.unwrap_or(&p.info.exe));
            }
        }
        vfs.enter(0, "/");
    }

    /// How a file open at `path` is called in `/proc`: by a hidden path it's
    /// kept at for having no other, by the name it had.
    pub(super) fn open_name(&self, path: &str) -> String {
        if let Some(name) = super::memfd_display(path) {
            name
        } else if path.contains(ORPHAN_PREFIX) {
            let name = self.orphan_name(path);
            format!("{} (deleted)", name.as_deref().unwrap_or(path))
        } else {
            path.to_string()
        }
    }

    /// The program of `p` as a snapshot has it: `exe` and `exe_at` of
    /// [`TaskImage`].
    pub(super) fn exe_saved(&self, p: &ProcInfo) -> (String, String) {
        let path = p.exe_path();
        if path.contains(ORPHAN_PREFIX) {
            (self.open_name(&path), path)
        } else {
            (path, String::new())
        }
    }
}

impl ProcInfo {
    /// The path the program it runs is at, wherever that is now.
    pub(super) fn exe_path(&self) -> String {
        match &self.program {
            Some(p) => p.0.get().to_string(),
            None => self.exe.clone(),
        }
    }
}
