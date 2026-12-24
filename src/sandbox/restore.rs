//! A sandbox carried on from a snapshot ([`Sandbox::restore`]).
//!
//! [`Sandbox::restore`]: super::Sandbox::restore

use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::control::{Controller, Slot};
use super::embed::{Io, RunOutcome};
use super::{ProcessSnapshots, SnapSink, finish_exit_snapshot, install_io, outcome};
use crate::Error;
use crate::kernel::notice::{Notice, NoticeSink};
use crate::kernel::{RestoreOptions, Restored, SnapshotOptions};
use crate::snapshot::SnapshotError;
use crate::snapshot::image::Manifest;

/// A machine built from a snapshot, ready to carry on: give it stdio (else
/// none for [`RestoredSandbox::execute`], the host's for
/// [`RestoredSandbox::run`]), limits, a snapshot on exit or failure, as for
/// a new [`Sandbox`](super::Sandbox); its network and CPU/memory were set
/// by the [`RestoreOptions`] it was restored with.
pub struct RestoredSandbox {
    restored: Restored,
    io: Io,
    limits: Option<crate::limits::Limits>,
    policy: Option<crate::policy::SyscallPolicy>,
    on_exit: Option<SnapSink>,
    on_failure: Option<SnapSink>,
    on_process_failure: Option<ProcessSnapshots>,
    slot: Slot,
}

impl std::fmt::Debug for RestoredSandbox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RestoredSandbox")
            .field("restored", &self.restored)
            .field("io", &self.io)
            .finish_non_exhaustive()
    }
}

impl RestoredSandbox {
    pub(super) fn restore(r: impl Read, opts: RestoreOptions) -> Result<Self, SnapshotError> {
        Ok(Self {
            restored: crate::kernel::Kernel::restore(r, opts)?,
            io: Io::default(),
            limits: None,
            policy: None,
            on_exit: None,
            on_failure: None,
            on_process_failure: None,
            slot: Arc::new(Mutex::new(None)),
        })
    }

    /// The snapshot's manifest: what it is of.
    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.restored.manifest
    }

    /// The restored pktkit link. Resume the external packet transport
    /// using this handle, preserving the saved address lease and routes.
    #[cfg(feature = "tunnel")]
    #[must_use]
    pub fn tunnel(&self) -> Option<crate::tunnel::Tunnel> {
        self.restored.kernel.tunnel()
    }

    /// The backend its CPUs run on (`kvm`, `hvf`, `rsemu`, …).
    #[must_use]
    pub fn backend(&self) -> &'static str {
        self.restored.backend.name()
    }

    /// The guest's standard input from now on (what it had read is kept).
    #[must_use]
    pub fn stdin(mut self, r: impl Read + Send + 'static) -> Self {
        self.io.stdin = Some(Arc::new(Mutex::new(r)));
        self
    }

    /// The guest's standard output from now on.
    #[must_use]
    pub fn stdout(mut self, w: impl std::io::Write + Send + 'static) -> Self {
        self.io.stdout = Some(Arc::new(Mutex::new(w)));
        self
    }

    /// The guest's standard error from now on.
    #[must_use]
    pub fn stderr(mut self, w: impl std::io::Write + Send + 'static) -> Self {
        self.io.stderr = Some(Arc::new(Mutex::new(w)));
        self
    }

    /// Pass each kernel notice to `f` as well.
    #[must_use]
    pub fn on_notice<F>(mut self, f: F) -> Self
    where
        F: Fn(&Notice) + Send + Sync + 'static,
    {
        let sink: NoticeSink = Arc::new(f);
        self.io.notices = Some(sink);
        self
    }

    /// VM-wide limits for the rest of its run.
    #[must_use]
    pub fn limits(mut self, limits: crate::limits::Limits) -> Self {
        self.limits = Some(limits);
        self
    }

    /// Syscalls refused to every guest task from now on.
    #[must_use]
    pub fn syscall_policy(mut self, policy: crate::policy::SyscallPolicy) -> Self {
        self.policy = Some(policy);
        self
    }

    /// Snapshot it again as PID 1 exits
    /// ([`SandboxBuilder::snapshot_on_exit`](super::SandboxBuilder::snapshot_on_exit)).
    #[must_use]
    pub fn snapshot_on_exit(mut self, path: impl Into<PathBuf>) -> Self {
        self.on_exit = Some(SnapSink::Path(path.into()));
        self
    }

    /// Snapshot it if the run fails
    /// ([`SandboxBuilder::snapshot_on_failure`](super::SandboxBuilder::snapshot_on_failure)).
    #[must_use]
    pub fn snapshot_on_failure(mut self, path: impl Into<PathBuf>) -> Self {
        self.on_failure = Some(SnapSink::Path(path.into()));
        self
    }

    /// Snapshot it whenever a process of it crashes
    /// ([`SandboxBuilder::snapshot_on_process_failure`](super::SandboxBuilder::snapshot_on_process_failure)).
    /// A snapshot taken for a process failure holds that process on its way
    /// out: restored with this, its end is snapshotted again.
    #[must_use]
    pub fn snapshot_on_process_failure(mut self, to: impl Into<ProcessSnapshots>) -> Self {
        self.on_process_failure = Some(to.into());
        self
    }

    /// The restored graphic devices, available before the VM resumes;
    /// with a sound card, the console carries its sound both ways.
    #[must_use]
    pub fn console(&self) -> Option<crate::console::Console> {
        self.restored.kernel.snapshot_handle().console()
    }

    /// The guest's sound card, if the snapshot's machine had one
    /// ([`SandboxBuilder::sound`](super::SandboxBuilder::sound)): what it
    /// plays and what it records, carrying on from where the snapshot left
    /// the streams.
    #[must_use]
    pub fn sound(&self) -> Option<crate::kernel::sound::Sound> {
        self.restored.kernel.sound().cloned()
    }

    /// The way into the machine from outside: connections to the ports its
    /// processes listen on ([`crate::kernel::Ingress`]), for the embedder
    /// to open once it carries on. While the handle (or a clone) is held,
    /// a guest that only waits for a connection waits. The connections the
    /// snapshot's machine had from outside are not this machine's: its
    /// guest finds them reset.
    #[must_use]
    pub fn ingress(&self) -> crate::kernel::Ingress {
        self.restored.kernel.ingress()
    }

    /// A handle to snapshot, stop or resize it from another thread while it
    /// runs.
    #[must_use]
    pub fn controller(&self) -> Controller {
        Controller::new(
            Arc::clone(&self.slot),
            self.restored.kernel.resources().clone(),
        )
    }

    /// The machine's CPUs and memory, to change while it runs.
    #[must_use]
    pub fn resources(&self) -> crate::resources::Resources {
        self.restored.kernel.resources().clone()
    }

    /// Carry on with the host process's stdio (unless set), kernel notices
    /// on stderr: what `nixvm restore` does. PID 1's exit code.
    pub fn run(self) -> Result<i32, Error> {
        self.run_after(|| Ok(()))
    }

    /// Complete fallible setup before acknowledging a process handoff.
    /// Returning an error from the barrier leaves all guest CPUs stopped.
    #[doc(hidden)]
    pub fn run_after(self, ready: impl FnOnce() -> std::io::Result<()>) -> Result<i32, Error> {
        self.run_with_handoff(ready, || {})
    }

    /// Notify the sender after the receiver publishes its staged writes
    /// and immediately before the scheduler starts.
    #[doc(hidden)]
    pub fn run_with_handoff(
        self,
        ready: impl FnOnce() -> std::io::Result<()>,
        published: impl FnOnce(),
    ) -> Result<i32, Error> {
        Ok(self.carry_on(true, ready, published)?.exit_code)
    }

    /// Carry on for an embedder: nothing of the host process used that
    /// wasn't given (as [`Sandbox::execute`](super::Sandbox::execute)).
    pub fn execute(self) -> Result<RunOutcome, Error> {
        self.carry_on(false, || Ok(()), || {})
    }

    fn carry_on(
        self,
        terminal: bool,
        ready: impl FnOnce() -> std::io::Result<()>,
        published: impl FnOnce(),
    ) -> Result<RunOutcome, Error> {
        let Self {
            restored,
            io,
            limits,
            policy,
            on_exit,
            on_failure,
            on_process_failure,
            slot,
        } = self;
        let Restored {
            mut kernel,
            backend,
            ..
        } = restored;
        if let Some(l) = limits {
            kernel.set_limits(l);
        }
        if let Some(p) = &policy {
            kernel.set_syscall_policy(p);
        }
        match (&on_failure, &on_exit) {
            (_, Some(s)) => kernel.snapshot_at_exit(s.writer(false)?, SnapshotOptions::default()),
            (Some(s), None) => {
                kernel.snapshot_on_failure(s.writer(true)?, SnapshotOptions::default());
            }
            (None, None) => {}
        }
        if let Some(ps) = &on_process_failure {
            ps.install(&kernel);
        }
        let notices = install_io(&io, &mut kernel, terminal);
        ready().map_err(|e| Error::Config(format!("handoff: {e}")))?;
        *slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(kernel.snapshot_handle());
        let code = kernel.resume_ready(published);
        *slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let code = code?;
        let mut out = outcome(&io, &kernel, code, &notices, backend.name());
        out.snapshot = finish_exit_snapshot(
            &kernel,
            &out,
            on_exit.is_some(),
            on_failure.is_some(),
            terminal,
        );
        if let Some(ps) = &on_process_failure {
            (out.process_snapshots, out.process_failures_skipped) = ps.finish(&kernel, terminal);
        }
        drop(kernel);
        drop(backend);
        Ok(out)
    }
}
