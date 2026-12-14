//! Compatibility name for the software CPU and the x86 differential test hook.

pub use super::rsemu::RsemuBackend as X86Backend;

#[doc(hidden)]
pub mod testing;
