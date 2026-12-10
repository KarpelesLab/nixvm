//! The root a [`Job`](super::Job) runs in: the initialized AzusaOS root
//! snapshot (`crate::azusa::snapshot`), loaded into a fresh in-memory
//! tmpfs for every run.

use std::sync::Arc;

use super::Error;
use crate::azusa::Azusa;
pub(super) use crate::azusa::snapshot::in_root;
use crate::azusa::snapshot::{self, RootImage};

/// The initialized root of `az`'s packages: from this process's memory, the
/// cache, or made now (and cached).
pub(super) fn get(az: &Azusa) -> Result<Arc<RootImage>, Error> {
    snapshot::get(az).map_err(Error::Root)
}
