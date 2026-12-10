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
//! The pool is an rsemu I/O region ([`MemOps`]) rather than RAM, because
//! rsemu 0.0.32 has no way to place memory it did not allocate into a space:
//! [`rsemu::core::space::RamStore`] owns its bytes. The cost is a virtual call
//! and a bounds-checked copy per access instead of the core's direct-store
//! fast path (`AccessCache`), which is the speed gap the request to rsemu
//! (an externally backed RAM store) would close without changing anything
//! else here.

use std::sync::Arc;

use rsemu::core::error::BusError;
use rsemu::core::space::{AccessConstraints, AddressSpace, MemAttrs, MemOps, MemResult, Region};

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
    phys: Arc<PhysMem>,
    space: Arc<AddressSpace>,
}

impl Pool {
    /// Map `phys` into a fresh address space at its guest-physical base.
    pub(super) fn new(phys: Arc<PhysMem>) -> Result<Self, VcpuError> {
        let space = AddressSpace::new("nixvm-pool", PA_BITS);
        let len = phys.len() as u64;
        let base = phys.base();
        let region = Region::io(
            "nixvm-pool",
            len,
            Arc::new(PoolOps {
                phys: Arc::clone(&phys),
            }),
        );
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

    /// The address space a core attaches to.
    pub(super) fn space(&self) -> Arc<AddressSpace> {
        Arc::clone(&self.space)
    }
}

/// Reads and writes of the pool at a pool-relative offset (= the physical
/// address the page tables hold, less [`PhysMem::base`]).
///
/// The region's length is the pool's, so the space refuses an access past its
/// end before it reaches here; [`PhysMem`]'s own bounds assertion is the
/// backstop.
#[derive(Debug)]
struct PoolOps {
    phys: Arc<PhysMem>,
}

impl PoolOps {
    fn in_bounds(&self, offset: u64, len: usize) -> bool {
        offset
            .checked_add(len as u64)
            .is_some_and(|end| end <= self.phys.len() as u64)
    }
}

impl MemOps for PoolOps {
    fn read(&self, offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        if !self.in_bounds(offset, dst.len()) {
            return Err(BusError::Unassigned);
        }
        self.phys.read(offset, dst);
        Ok(())
    }

    fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        if !self.in_bounds(offset, src.len()) {
            return Err(BusError::Unassigned);
        }
        self.phys.write(offset, src);
        Ok(())
    }

    /// Plain memory: any width, any alignment, bursts allowed.
    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::ANY
    }

    /// A read has no side effect; its value changes only by a write.
    fn steady_read(&self, _offset: u64, _len: u64) -> bool {
        true
    }

    /// A write only stores.
    fn plain_write(&self, _offset: u64, _len: u64) -> bool {
        true
    }
}
