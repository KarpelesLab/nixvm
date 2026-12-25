//! Controlling a running sandbox from outside its run: snapshot it (and
//! carry on, or stop — migration), stop it, change its CPUs and memory.
//!
//! * [`Controller`] is the in-process handle ([`Sandbox::controller`],
//!   [`RestoredSandbox::controller`]), usable from any thread.
//! * [`ControlSocket`] serves a [`Controller`] on a Unix-domain socket (the
//!   `nixvm run --control PATH` socket), or [`ControlConnection`] on a
//!   connected stream (`--control-fd N`). [`request`] sends a one-shot
//!   command. [`wire`] supports persistent sessions. See docs/control.md.
//!
//! [`Sandbox::controller`]: super::Sandbox::controller
//! [`RestoredSandbox::controller`]: super::RestoredSandbox::controller

use std::io::Write;
use std::sync::{Arc, Mutex};

use crate::kernel::{SnapshotHandle, SnapshotOptions};
use crate::resources::Resources;
use crate::snapshot::SnapshotError;

/// Where a run puts its machine's [`SnapshotHandle`] while it runs.
pub(crate) type Slot = Arc<Mutex<Option<SnapshotHandle>>>;

/// A handle on a sandbox's run, from another thread: snapshot it, stop it,
/// resize it. Clones share it; it outlives the run (its calls then fail
/// with [`SnapshotError::Busy`]: nothing runs).
#[derive(Debug, Clone)]
pub struct Controller {
    slot: Slot,
    resources: Resources,
    #[cfg(any(unix, nixvm_linux))]
    updates: Option<Arc<dyn LiveUpdate>>,
    #[cfg(any(unix, nixvm_linux))]
    vnc: Option<Arc<dyn VncListener>>,
}

impl Controller {
    pub(crate) fn new(slot: Slot, resources: Resources) -> Self {
        Self {
            slot,
            resources,
            #[cfg(any(unix, nixvm_linux))]
            updates: None,
            #[cfg(any(unix, nixvm_linux))]
            vnc: None,
        }
    }

    /// Enable the CLI's local process update protocol on this server only.
    #[cfg(any(unix, nixvm_linux))]
    #[doc(hidden)]
    #[must_use]
    pub fn with_updates(mut self, updates: Arc<dyn LiveUpdate>) -> Self {
        self.updates = Some(updates);
        self
    }

    /// Serve the control socket's `vnc status|enable|disable|password|
    /// disconnect` commands with the CLI's own VNC listener.
    #[cfg(any(unix, nixvm_linux))]
    #[doc(hidden)]
    #[must_use]
    pub fn with_vnc_listener(mut self, vnc: Arc<dyn VncListener>) -> Self {
        self.vnc = Some(vnc);
        self
    }

    /// Stop only once the replacement has accepted the full snapshot.
    #[cfg(any(unix, nixvm_linux))]
    #[doc(hidden)]
    pub fn handoff(
        &self,
        w: impl Write + Send + 'static,
        transfer: Arc<dyn crate::kernel::snapshot::Handoff>,
    ) -> Result<(), SnapshotError> {
        let mut opts = SnapshotOptions::default();
        "update".clone_into(&mut opts.reason);
        opts.digest = true;
        opts.handoff = Some(transfer);
        self.snapshot_with(w, opts, true)
    }

    pub(crate) fn handle(&self) -> Result<SnapshotHandle, SnapshotError> {
        self.slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .ok_or_else(|| SnapshotError::Busy("the sandbox isn't running".into()))
    }

    /// Whether the machine runs now (a snapshot can be taken).
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.handle().is_ok_and(|h| h.is_running())
    }

    /// Wait up to `timeout` for the machine to be running; whether it is.
    #[must_use]
    pub fn wait_running(&self, timeout: std::time::Duration) -> bool {
        let end = std::time::Instant::now() + timeout;
        loop {
            if self.is_running() {
                return true;
            }
            if std::time::Instant::now() >= end {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Snapshot the running machine into `w`, and let it carry on. Blocks
    /// until it's written (the machine's CPUs come home within a scheduling
    /// quantum or so, even with a task waiting for input).
    pub fn snapshot(&self, w: impl Write + Send + 'static) -> Result<(), SnapshotError> {
        self.handle()?
            .request(Box::new(w), SnapshotOptions::default(), false)
    }

    /// Snapshot the running machine into `w`, and end its run: what moving
    /// it elsewhere does (the run returns
    /// [`VcpuError::Stopped`](crate::vcpu::VcpuError::Stopped)). If the
    /// snapshot fails, the machine carries on.
    pub fn snapshot_and_stop(&self, w: impl Write + Send + 'static) -> Result<(), SnapshotError> {
        self.handle()?
            .request(Box::new(w), SnapshotOptions::default(), true)
    }

    /// [`Controller::snapshot`] or, with `stop`,
    /// [`Controller::snapshot_and_stop`], taken as `opts` says (zstd, a
    /// digest).
    pub fn snapshot_with(
        &self,
        w: impl Write + Send + 'static,
        opts: SnapshotOptions,
        stop: bool,
    ) -> Result<(), SnapshotError> {
        self.handle()?.request(Box::new(w), opts, stop)
    }

    /// End the run with no snapshot (it returns
    /// [`VcpuError::Stopped`](crate::vcpu::VcpuError::Stopped)).
    pub fn stop(&self) -> Result<(), SnapshotError> {
        self.handle()?.stop()
    }

    /// Query or change this run's network policy, DNS and link configuration.
    /// See docs/network.md for the argument forms.
    pub fn network_command(&self, args: &[&str]) -> Result<String, String> {
        self.handle()
            .map_err(|e| e.to_string())?
            .network_command(args)
    }

    /// The machine's CPUs and memory, to change while it runs.
    #[must_use]
    pub fn resources(&self) -> Resources {
        self.resources.clone()
    }
}

/// A byte size with an optional `K`/`M`/`G` suffix (powers of 1024).
#[must_use]
pub fn parse_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, shift) = match s.chars().last()? {
        'k' | 'K' => (&s[..s.len() - 1], 10),
        'm' | 'M' => (&s[..s.len() - 1], 20),
        'g' | 'G' => (&s[..s.len() - 1], 30),
        _ => (s, 0),
    };
    num.trim()
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(1 << shift))
}

mod runtime;
pub use runtime::ExecSession;

#[cfg(any(unix, nixvm_linux))]
mod socket;
#[cfg(any(unix, nixvm_linux))]
pub mod wire;
#[cfg(any(unix, nixvm_linux))]
pub use socket::{ControlConnection, ControlSocket, request};

/// The host CLI owns its executable, control endpoint and successor.
/// Embedders have no process-management commands by default.
#[cfg(any(unix, nixvm_linux))]
#[doc(hidden)]
pub trait LiveUpdate: std::fmt::Debug + Send + Sync {
    fn update(&self, ctl: &Controller, action: &str, id: u64) -> Result<String, String>;
    fn supervisor_pid(&self) -> u32 {
        std::process::id()
    }
    /// Only the current owner may accept clients or close the endpoint.
    fn active(&self) -> bool;
}

/// The host CLI keeps a VNC listener of its own (across live updates, in
/// the supervisor) and lets the control socket change it. Embedders have
/// none: `vnc status` says so and the other `vnc` subcommands fail.
#[cfg(any(unix, nixvm_linux))]
#[doc(hidden)]
pub trait VncListener: std::fmt::Debug + Send + Sync {
    /// Run `vnc ARGS...`; `params` are the request's NUL-separated
    /// parameters (the password of `vnc password set`).
    fn command(&self, args: &[&str], params: &[&str]) -> Result<String, String>;
    /// Whether there is a listener to control (a screen to serve).
    fn available(&self) -> bool;
}
