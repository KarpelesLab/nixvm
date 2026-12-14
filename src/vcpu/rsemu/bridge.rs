//! The memory bridge: nixvm's physical pool as an rsemu address space.
//!
//! rsemu's AArch64 core has a real VMSAv8-64 MMU (stage-1 walk, software TLB,
//! permission and access-flag checks), and nixvm already keeps every process's
//! page tables in the arm64 descriptor format inside its shared physical pool
//! ([`PhysMem`]) — the tables Hypervisor.framework's hardware walker uses. So
//! the bridge is at the *physical* level, exactly where a hypervisor's memory
//! slot is: the pool is mapped once into an rsemu [`AddressSpace`] at the
//! guest-physical address its descriptors hold ([`PhysMem::base`]), the core
//! runs at EL0 with `SCTLR_EL1.M` set and `TTBR0_EL1` naming the process's
//! root table, and every translation, protection check and fault is the
//! core's own. Nothing about a mapping is copied or mirrored: an `mmap`,
//! `mprotect`, copy-on-write break or demand-paged frame is a page-table edit
//! nixvm makes in the pool, which the core sees on its next walk (after a TLB
//! flush when the edit can leave a stale entry, see the vcpu's `sync`).
//!
//! A host-backed RAM store lets the CPU use its direct RAM access cache.
//! nixvm retains ownership of the pool and all snapshot and handoff state.

use std::sync::Arc;

use rsemu_core::space::{AddressSpace, RamStore, Region};

use crate::vcpu::VcpuError;
use crate::vcpu::phys::PhysMem;

/// Physical address bits of the space the pool is placed in: enough for any
/// pool window ([`PhysMem::base`] plus its length), and what `TCR_EL1.IPS`
/// (48 bits) tells the walker.
const PA_BITS: u32 = 48;

/// One pool, as an rsemu address space every vcpu over it attaches to.
///
/// Cheap to clone (two `Arc`s): a forked vcpu shares its parent's, since a
/// forked process shares the parent's pool (copy-on-write is per frame, in
/// the page tables).
#[derive(Clone, Debug)]
pub(super) struct Pool {
    // Drop the mapping before its backing allocation.
    space: Arc<AddressSpace>,
    phys: Arc<PhysMem>,
}

impl Pool {
    /// Map `phys` into a fresh address space at its guest-physical base.
    pub(super) fn new(phys: Arc<PhysMem>) -> Result<Self, VcpuError> {
        let space = AddressSpace::new("nixvm-pool", PA_BITS);
        let len = phys.len() as u64;
        let base = phys.base();
        // SAFETY: PhysMem owns a fixed, page-aligned raw allocation of
        // this length. Region accesses it through raw pointers and atomics,
        // never slices. Each CPU is dropped or detached before its Pool,
        // including on fork and address-space changes. No CPU runs before
        // publication of a staged handoff. See space() for the lifetime.
        let store = unsafe { RamStore::from_host(phys.as_ptr(), len) };
        let region = Region::ram("nixvm-pool", Arc::new(store));
        space
            .topology()
            .map(region, base)
            .map_err(|e| VcpuError::Backend(format!("rsemu: mapping the pool: {e}")))?;
        Ok(Self {
            phys,
            space: Arc::new(space),
        })
    }

    /// Whether this is the space of `phys`.
    pub(super) fn serves(&self, phys: &Arc<PhysMem>) -> bool {
        Arc::ptr_eq(&self.phys, phys)
    }

    /// Only attach to a core that retains this Pool. Both vCPU structs
    /// declare their core first, and replace its space (which flushes
    /// cached RAM pointers) before releasing the old Pool.
    pub(super) fn space(&self) -> Arc<AddressSpace> {
        Arc::clone(&self.space)
    }
}
