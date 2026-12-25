//! Snapshots of process failures for a sandbox
//! ([`SandboxBuilder::snapshot_on_process_failure`](super::SandboxBuilder::snapshot_on_process_failure),
//! docs/snapshot.md § 8): which failures, how many, and what their files
//! are called.

use std::path::{Path, PathBuf};

use super::LazyFile;
use crate::kernel::{Kernel, ProcessFailures, SnapshotOptions};
use crate::snapshot::image::FailureImage;
use crate::snapshot::report;

/// Which process failures of a run leave a snapshot, and where.
///
/// A whole-machine snapshot is written each time (every process, the
/// in-memory filesystems), so the defaults are careful: only crashes
/// ([`ProcessFailures::Crashes`]), and the first
/// [`ProcessSnapshots::DEFAULT_LIMIT`] of the run. A shell script whose
/// commands return 1 all day writes nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProcessSnapshots {
    /// The file each goes to: a path in which `%p` is the process's pid,
    /// `%e` its command name (`comm`, a `/` in it made `!`, a control
    /// character `?`, a name `.` or `..` all `!`), `%s` the signal
    /// that kills it (0 for an exit), `%n` the snapshot's number in the run
    /// (from 1) and `%%` a `%` — the letters of Linux's `core_pattern`, and
    /// `%n`. Without `%p` or `%n` every snapshot would be the same file:
    /// the run then takes only its first.
    pub pattern: PathBuf,
    /// Which failures.
    pub which: ProcessFailures,
    /// The most the run writes; further failures are counted
    /// ([`RunOutcome::process_failures_skipped`](super::RunOutcome::process_failures_skipped)).
    pub limit: u32,
}

impl ProcessSnapshots {
    /// The most snapshots a run writes unless told otherwise.
    pub const DEFAULT_LIMIT: u32 = 4;

    /// Snapshots of crashes into `pattern` (see the field of that name), the
    /// first [`ProcessSnapshots::DEFAULT_LIMIT`] of the run.
    #[must_use]
    pub fn new(pattern: impl Into<PathBuf>) -> Self {
        Self {
            pattern: pattern.into(),
            which: ProcessFailures::default(),
            limit: Self::DEFAULT_LIMIT,
        }
    }

    /// Which failures leave one.
    #[must_use]
    pub fn which(mut self, which: ProcessFailures) -> Self {
        self.which = which;
        self
    }

    /// The most the run writes.
    #[must_use]
    pub fn limit(mut self, limit: u32) -> Self {
        self.limit = limit;
        self
    }

    /// The file the snapshot of failure `f` goes to.
    #[must_use]
    pub fn path_for(&self, f: &FailureImage) -> PathBuf {
        let pattern = self.pattern.to_string_lossy();
        let mut out = String::with_capacity(pattern.len() + 16);
        let mut chars = pattern.chars();
        while let Some(c) = chars.next() {
            if c != '%' {
                out.push(c);
                continue;
            }
            match chars.next() {
                Some('p') => out += &f.pid.to_string(),
                Some('n') => out += &f.seq.to_string(),
                Some('s') => out += &f.signal.unwrap_or(0).to_string(),
                Some('e') => out += &file_comm(&f.comm),
                // `%%`, or a `%` that ends the pattern.
                Some('%') | None => out.push('%'),
                // Not a letter of ours: as it is.
                Some(other) => {
                    out.push('%');
                    out.push(other);
                }
            }
        }
        PathBuf::from(out)
    }

    /// The limit in effect: one, if every snapshot has the same name.
    fn effective_limit(&self) -> u32 {
        let p = self.pattern.to_string_lossy().replace("%%", "");
        if p.contains("%p") || p.contains("%n") {
            self.limit
        } else {
            self.limit.min(1)
        }
    }

    /// Ask `kernel` for them.
    pub(crate) fn install(&self, kernel: &Kernel) {
        let cfg = self.clone();
        kernel.snapshot_on_process_failure(
            self.which,
            self.effective_limit(),
            // Each file is made as its snapshot's first byte is written: a
            // snapshot refused (state snapshots don't cover) leaves none.
            Box::new(move |f| Ok(Box::new(LazyFile::fresh(cfg.path_for(f))))),
            SnapshotOptions::default(),
        );
    }

    /// What came of them, once the run is over: each snapshot asked for,
    /// and how many failures left none for the limit. A snapshot that
    /// failed leaves no file.
    pub(crate) fn finish(&self, kernel: &Kernel, terminal: bool) -> (Vec<ProcessSnapshot>, u64) {
        let results = kernel.process_snapshot_results();
        // The files that hold a snapshot: one that failed must not take
        // away the file of another of the same name (a pattern with `%p`
        // and no `%n`, and a process id used again).
        let written: Vec<PathBuf> = results
            .taken
            .iter()
            .filter(|(_, r)| r.is_ok())
            .map(|(f, _)| self.path_for(f))
            .collect();
        let mut out = Vec::with_capacity(results.taken.len());
        for (failure, result) in results.taken {
            let path = self.path_for(&failure);
            let result = result.map_err(|e| e.to_string());
            match &result {
                Ok(()) if terminal => eprintln!(
                    "nixvm: snapshot of {}: {}",
                    describe(&failure),
                    path.display()
                ),
                Ok(()) => {}
                Err(e) => {
                    if !written.contains(&path) {
                        let _ = std::fs::remove_file(&path);
                    }
                    if terminal {
                        eprintln!(
                            "nixvm: no snapshot of {}: {}",
                            describe(&failure),
                            e.replace(char::is_control, "?")
                        );
                    }
                }
            }
            out.push(ProcessSnapshot {
                path,
                failure,
                result,
            });
        }
        if terminal && results.skipped != 0 {
            eprintln!(
                "nixvm: {} more process failure(s) left no snapshot (the limit is {})",
                results.skipped,
                self.effective_limit()
            );
        }
        (out, results.skipped)
    }
}

/// The guest's `comm` as `%e` puts it in a file name: a `/` made `!`, a
/// control character `?`, and `.` or `..` (a whole name that would be a
/// directory) its dots `!`.
fn file_comm(comm: &str) -> String {
    if comm == "." || comm == ".." {
        return comm.replace('.', "!");
    }
    comm.chars()
        .map(|c| match c {
            '/' => '!',
            c if c.is_control() => '?',
            c => c,
        })
        .collect()
}

/// [`report::describe_failure`] for the host's terminal: the guest's
/// `comm` in it can hold control characters (escapes, newlines).
fn describe(f: &FailureImage) -> String {
    report::describe_failure(f).replace(char::is_control, "?")
}

impl From<&str> for ProcessSnapshots {
    fn from(pattern: &str) -> Self {
        Self::new(pattern)
    }
}

impl From<String> for ProcessSnapshots {
    fn from(pattern: String) -> Self {
        Self::new(pattern)
    }
}

impl From<&String> for ProcessSnapshots {
    fn from(pattern: &String) -> Self {
        Self::new(pattern)
    }
}

impl From<PathBuf> for ProcessSnapshots {
    fn from(pattern: PathBuf) -> Self {
        Self::new(pattern)
    }
}

impl From<&Path> for ProcessSnapshots {
    fn from(pattern: &Path) -> Self {
        Self::new(pattern)
    }
}

impl From<&PathBuf> for ProcessSnapshots {
    fn from(pattern: &PathBuf) -> Self {
        Self::new(pattern)
    }
}

/// The snapshot of one process failure
/// ([`RunOutcome::process_snapshots`](super::RunOutcome::process_snapshots)).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ProcessSnapshot {
    /// The file it is in.
    pub path: PathBuf,
    /// Which process, and how it ended (what the snapshot's manifest says).
    pub failure: FailureImage,
    /// Whether it was written, or why not (the machine held state snapshots
    /// don't cover, the file couldn't be made): then there is no file.
    pub result: Result<(), String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_name_each_snapshot() {
        let f = FailureImage {
            pid: 42,
            tid: 43,
            comm: "cc1/x".into(),
            signal: Some(11),
            seq: 3,
            ..FailureImage::default()
        };
        let p = |s: &str| ProcessSnapshots::new(s).path_for(&f);
        assert_eq!(
            p("/out/%e.%p.%s-%n.nxs"),
            Path::new("/out/cc1!x.42.11-3.nxs")
        );
        assert_eq!(p("100%%-%q-%"), Path::new("100%-%q-%"));
        // The guest names its process: no escapes, no way out of the
        // directory.
        let named = |comm: &str| {
            let f = FailureImage {
                comm: comm.into(),
                ..f.clone()
            };
            ProcessSnapshots::new("/out/%e").path_for(&f)
        };
        assert_eq!(named("a\x1b[2J\n"), Path::new("/out/a?[2J?"));
        assert_eq!(named(".."), Path::new("/out/!!"));
        assert_eq!(named("."), Path::new("/out/!"));
        assert_eq!(named("../x"), Path::new("/out/..!x"));
        // One name for all of them: only the first is taken.
        assert_eq!(ProcessSnapshots::new("crash.nxs").effective_limit(), 1);
        assert_eq!(ProcessSnapshots::new("crash-%%p.nxs").effective_limit(), 1);
        assert_eq!(ProcessSnapshots::new("c-%p.nxs").effective_limit(), 4);
        assert_eq!(
            ProcessSnapshots::new("c-%n.nxs").limit(9).effective_limit(),
            9
        );
        assert_eq!(ProcessSnapshots::new("c.nxs").limit(0).effective_limit(), 0);
    }
}
