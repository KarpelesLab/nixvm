//! Operations that need the scheduler or the run's console.

use super::Controller;
pub use crate::kernel::ExecSession;

impl Controller {
    /// Wait until all virtual CPUs are parked. Host clocks and I/O continue.
    /// This is idempotent and still permits management and snapshot requests.
    pub fn pause(&self) -> Result<(), String> {
        self.handle().map_err(|e| e.to_string())?.set_paused(true)
    }

    /// Let a paused machine run again.
    pub fn resume(&self) -> Result<(), String> {
        self.handle().map_err(|e| e.to_string())?.set_paused(false)
    }

    /// Whether guest execution is suspended by a control request.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.handle().is_ok_and(|h| h.is_paused())
    }

    /// The running VM's graphical console, if configured at boot.
    #[must_use]
    pub fn console(&self) -> Option<crate::console::Console> {
        self.handle().ok()?.console()
    }

    /// Report known snapshot blockers without creating an image. A later
    /// snapshot can still fail, for example if a task opens another device.
    pub fn snapshot_blocker(&self) -> Result<Option<String>, String> {
        self.handle()
            .map_err(|e| e.to_string())?
            .on_scheduler(|k| Ok(k.check_snapshot_support()))
    }

    /// The way into the running machine from outside: connections to the
    /// ports its processes listen on ([`crate::kernel::Ingress`]). The
    /// handle is the machine's: once it stops, what it opens is refused. A
    /// machine built with
    /// [`SandboxBuilder::inbound`](crate::sandbox::SandboxBuilder::inbound)
    /// waits for these connections from its start; another, whose guest
    /// has nothing to do but wait before this is called, has ended by then
    /// (as deadlocked).
    pub fn ingress(&self) -> Result<crate::kernel::Ingress, String> {
        self.handle()
            .map_err(|e| e.to_string())?
            .on_scheduler(|k| Ok(k.ingress()))
    }

    /// The process table in the initial PID namespace (tab-separated).
    pub fn processes(&self) -> Result<String, String> {
        self.handle()
            .map_err(|e| e.to_string())?
            .on_scheduler(|k| Ok(k.process_table()))
    }

    /// List running exec sessions and whether each has a client (tab-separated).
    pub fn sessions(&self) -> Result<String, String> {
        self.handle()
            .map_err(|e| e.to_string())?
            .on_scheduler(|k| Ok(k.session_table()))
    }

    /// Claim a detached or restored session, including its pending output.
    pub fn attach(&self, pid: i32) -> Result<ExecSession, String> {
        self.handle()
            .map_err(|e| e.to_string())?
            .on_scheduler(move |k| k.reattach(pid))
    }

    /// Send one guest signal to a positive PID in the initial PID namespace.
    /// Signal zero probes for a live process.
    pub fn signal(&self, pid: i32, sig: u32) -> Result<(), String> {
        if pid <= 0 || sig > 64 {
            return Err("expected a positive PID and signal number in 0..=64".into());
        }
        self.handle()
            .map_err(|e| e.to_string())?
            .on_scheduler(move |k| k.signal_process(pid, sig))
    }

    /// Start a new guest program with its own stdin and merged stdout/stderr.
    /// Pass `Some((columns, rows))` to give it a controlling terminal.
    pub fn exec(&self, argv: Vec<String>, tty: Option<(u16, u16)>) -> Result<ExecSession, String> {
        self.handle()
            .map_err(|e| e.to_string())?
            .on_scheduler(move |k| k.exec_attached(argv, tty))
    }
}
