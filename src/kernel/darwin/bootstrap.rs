//! The bootstrap port: the VM's stand-in for launchd.
//!
//! There is no launchd in a nixvm VM. The bootstrap port every task starts
//! with (unless its parent gave it another) is a kernel port, and a request
//! to it is answered here: every lookup of a service nobody registered
//! fails with `BOOTSTRAP_UNKNOWN_SERVICE`, so programs that look for a
//! daemon (cfprefsd, notifyd, …) take their in-process fallbacks.

use super::ipc::Kmsg;
use super::mig::Reply;
use super::{Kernel, ServiceCtx};

/// `BOOTSTRAP_UNKNOWN_SERVICE`: what a lookup of a service nobody
/// registered finds.
const BOOTSTRAP_UNKNOWN_SERVICE: i32 = 1102;

impl Kernel {
    /// A request to the bootstrap port.
    pub(super) fn darwin_mig_bootstrap(&self, cx: &mut ServiceCtx, req: &mut Kmsg) -> Reply {
        let _ = cx;
        Reply::err(req.id, BOOTSTRAP_UNKNOWN_SERVICE)
    }
}
