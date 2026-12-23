//! The KVM virtual machine: fds, the single guest-RAM memslot, and CPUID.
//!
//! One [`Vm`] per [`super::KvmBackend`] (KVM has no per-process VM quota, so —
//! unlike HVF's process-global VM — each backend owns its own, which keeps
//! parallel `cargo test` kernels from sharing one guest-physical space).
//!
//! Since the Phase-3 MMU refactor the guest-physical space is trivial: **one**
//! RAM memslot mapping the whole shared physical pool
//! ([`crate::vcpu::phys::PhysMem`]) at `guest_phys == 0`, registered once (on the
//! first run) and never re-pointed. Every process has real page tables over that
//! pool and its own `CR3`; a context switch is just a `KVM_SET_SREGS` of `cr3`,
//! not a memslot swap. The supervisor scaffold (GDT/IDT/TSS/trampolines) lives in
//! pinned pool frames mapped into every address space by [`crate::vcpu::ctrl`];
//! there is no separate control-block slot and no shadow page-table builder.
//!
//! A guest `syscall` at CPL3 vectors to the `hlt; sysretq` trampoline at CPL0;
//! `hlt` exits to the host (`KVM_EXIT_HLT`), the kernel services the syscall, and
//! the resumed `sysretq` drops back to CPL3. A `#PF` vectors (via the IDT's only
//! gate) to the `#PF` trampoline (`hlt`); the host reads the exception frame the
//! CPU pushed onto the kernel stack out of the pool.

use super::sys;
use crate::vcpu::VcpuError;
use crate::vcpu::mem::GuestMemory;
use crate::vcpu::phys::PhysMem;
use std::ffi::c_int;
use std::io;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

// Re-export the control-block virtual addresses and selectors the vcpu wires into
// its sregs/MSRs, so vcpu.rs keeps importing them from `super::vm`.
pub use crate::vcpu::ctrl::{
    FAULT_TRAMP_VA, GDT_BASE, GDT_LIMIT, IDT_BASE, LSTAR_VA, SEL_TSS, SEL_UCODE, SEL_UDATA,
    STAR_VALUE, TSS_BASE,
};

/// An owned fd (`/dev/kvm`, the VM, a vcpu) that closes on drop.
pub type Fd = oscall::OwnedHandle;

/// The result of a host call as a backend error naming the call.
pub fn check<T>(ret: io::Result<T>, what: &str) -> Result<T, VcpuError> {
    ret.map_err(|e| VcpuError::Backend(format!("{what} failed: {e}")))
}

/// Take ownership of the fd an fd-creating ioctl (`KVM_CREATE_VM`,
/// `KVM_CREATE_VCPU`) returned.
fn own_fd(ret: io::Result<c_int>, what: &str) -> Result<Fd, VcpuError> {
    let fd = check(ret, what)?;
    // SAFETY: the kernel just returned this fd, and nothing else knows of it.
    Ok(unsafe { Fd::from_raw(fd) })
}

/// One KVM virtual machine. Holds `/dev/kvm`, the VM fd, the supported-CPUID
/// snapshot, and — once the first vcpu runs — a handle on the shared pool whose
/// single memslot it registered.
#[derive(Debug)]
pub struct Vm {
    _sys_fd: Fd,
    fd: Fd,
    vcpu_mmap_size: usize,
    /// `KVM_CAP_SYNC_REGS` covers the general and special registers: they
    /// travel in the `kvm_run` page around each `KVM_RUN`, with no ioctls of
    /// their own. `NIXVM_KVM_SYNC_REGS=0` turns it off.
    sync_regs: bool,
    cpuid: Box<sys::kvm_cpuid2>,
    /// The shared physical pool, registered as the one RAM memslot on the first
    /// run. `None` until then. Kept so the fault path can read the exception frame
    /// out of the control block without a `GuestMemory` borrow (the SMP path holds
    /// none). All address spaces share this pool, so it is registered exactly once.
    pool: Mutex<Option<std::sync::Arc<PhysMem>>>,
    /// The host address of the pool registered as the memslot (0: none yet),
    /// so the check before every run takes no lock.
    slot_host: AtomicUsize,
    /// The pool's device windows ([`crate::vcpu::phys::DeviceWindow`]) this VM
    /// has memory slots for, with their slot numbers (1 on; 0 is the pool's).
    dev_slots: Mutex<Vec<(u32, std::sync::Arc<crate::vcpu::phys::DeviceWindow>)>>,
    /// The pool's [`PhysMem::device_gen`] the slots were last brought up to
    /// date with, so the check before every run takes no lock.
    dev_seen: std::sync::atomic::AtomicU64,
    next_vcpu_id: AtomicU32,
    /// Vcpus whose task has gone, ready for the next one. KVM can't destroy a
    /// vcpu or reuse its id while the VM lives, so without this a VM could only
    /// ever create a few thousand tasks, however few were alive at a time. The
    /// pointer is the `kvm_run` mapping, stored as an address so this stays `Send`.
    idle_vcpus: Mutex<Vec<(Fd, usize)>>,
    /// Which CPU slots (`ctrl::CPU_SLOTS`: a private GDT, a TSS and a kernel
    /// stack) a host thread holds: one bit each.
    cpu_slots: Mutex<Vec<u64>>,
    /// With [`set_detached_teardown`]: what lets the child holding the last
    /// copies of our fds close them. Declared last, so it drops after `fd`
    /// (fields drop in declaration order, after `Drop::drop`).
    close_gate: Option<Fd>,
}

/// Whether a dropped [`Vm`] hands its teardown to a throwaway process.
static DETACHED_TEARDOWN: AtomicBool = AtomicBool::new(false);

/// Have every VM dropped from now on leave the host kernel's teardown of
/// the VM (`rcu_barrier` in `kvm_mmu_uninit_tdp_mmu`: some 60 ms, whatever
/// the guest did) to a throwaway child process (see `sys::hand_off_close`),
/// instead of blocking the drop — or, were the drop skipped, the process's
/// exit, and whoever waits for it.
///
/// For a process that exits soon after its VMs: the `nixvm` command. The
/// child isn't waited for, so it stays a zombie until this process exits,
/// and the fork copies the process's page tables (guest RAM aside) — not
/// for a long-lived process running many VMs, such as a test harness.
pub fn set_detached_teardown(on: bool) {
    DETACHED_TEARDOWN.store(on, Ordering::Relaxed);
}

impl Drop for Vm {
    fn drop(&mut self) {
        if DETACHED_TEARDOWN.load(Ordering::Relaxed) {
            let idle = self.idle_vcpus.get_mut().unwrap();
            let fds: Vec<c_int> = std::iter::once(self.fd.as_raw())
                .chain(idle.iter().map(|(fd, _)| fd.as_raw()))
                .collect();
            let pool = self.pool.get_mut().unwrap().as_ref();
            let ram: Vec<(*const u8, usize)> = pool
                .map(|p| (p.as_ptr().cast_const(), p.len()))
                .into_iter()
                .collect();
            self.close_gate = sys::hand_off_close(&fds, &ram);
        }
        // Our copies go: the `kvm_run` mappings and vcpu fds here, the VM fd
        // as its field drops, and then `close_gate`.
        for (_fd, addr) in self.idle_vcpus.get_mut().unwrap().drain(..) {
            // SAFETY: each idle entry owns its live mapping, and nothing else
            // can reach it once the VM is being dropped.
            let _ = unsafe { sys::unmap(addr as *mut _, self.vcpu_mmap_size) };
        }
    }
}

// SAFETY: `Vm` is shared (`Arc`) across the vcpus of one kernel. The pool handle
// lives behind a `Mutex`; the fds/ids are ioctl handles the kernel serializes
// internally. `PhysMem`'s bytes are the shared physical RAM — concurrent access
// to distinct frames is the model, serialized where it matters by the kernel lock.
unsafe impl Send for Vm {}
// SAFETY: see the `Send` note above.
unsafe impl Sync for Vm {}

impl Vm {
    /// Open `/dev/kvm` and build a VM. No memslot is registered yet — the pool
    /// isn't known until the first `GuestMemory` runs.
    pub fn new() -> Result<Self, VcpuError> {
        let sys_fd = check(sys::open_kvm(), "open(/dev/kvm)")?;

        // SAFETY: `KVM_GET_API_VERSION` takes no argument; the fd is live.
        let version = unsafe { sys::ioctl(&sys_fd, sys::KVM_GET_API_VERSION, 0) }.unwrap_or(-1);
        if version != sys::KVM_API_VERSION {
            return Err(VcpuError::Backend(format!(
                "KVM API version {version} (want {})",
                sys::KVM_API_VERSION
            )));
        }

        // SAFETY: `KVM_CREATE_VM` takes the machine type (0 = default).
        let raw = unsafe { sys::ioctl(&sys_fd, sys::KVM_CREATE_VM, 0) };
        let fd = own_fd(raw, "KVM_CREATE_VM")?;

        // Intel without "unrestricted guest" needs a TSS window; harmless else.
        // SAFETY: takes a plain GPA argument; the fd is live.
        let _ = unsafe { sys::ioctl(&fd, sys::KVM_SET_TSS_ADDR, 0xFFFB_D000u64) };

        // SAFETY: `KVM_GET_VCPU_MMAP_SIZE` takes no argument.
        let raw = unsafe { sys::ioctl(&sys_fd, sys::KVM_GET_VCPU_MMAP_SIZE, 0) };
        let vcpu_mmap_size = check(raw, "KVM_GET_VCPU_MMAP_SIZE")? as usize;

        // SAFETY: `KVM_CHECK_EXTENSION` takes the capability number.
        let fields = unsafe { sys::ioctl(&fd, sys::KVM_CHECK_EXTENSION, sys::KVM_CAP_SYNC_REGS) };
        let want = sys::KVM_SYNC_X86_REGS | sys::KVM_SYNC_X86_SREGS;
        let sync_regs = fields.is_ok_and(|f| u64::try_from(f).unwrap_or(0) & want == want)
            && vcpu_mmap_size >= size_of::<sys::kvm_run>()
            && crate::env::var("NIXVM_KVM_SYNC_REGS").is_none_or(|v| v.trim() != "0");

        // Snapshot the host's supported CPUID so guest `cpuid` reports real
        // features (musl/libgcc probe SSE levels at startup).
        let mut cpuid = Box::new(sys::kvm_cpuid2 {
            nent: sys::CPUID_CAP as u32,
            ..Default::default()
        });
        // SAFETY: `cpuid` is a live, writable allocation whose `nent` bounds the
        // entry array; the kernel fills entries and shrinks `nent`.
        let raw = unsafe {
            sys::ioctl(
                &sys_fd,
                sys::KVM_GET_SUPPORTED_CPUID,
                std::ptr::from_mut(cpuid.as_mut()),
            )
        };
        check(raw, "KVM_GET_SUPPORTED_CPUID")?;
        // `NIXVM_CPU=baseline`: a CPU model every backend has (nixvm's
        // interpreter's feature words), so that a snapshot of the guest
        // restores anywhere — the guest only ever picks code paths from what
        // it's told is there.
        if crate::env::var("NIXVM_CPU").as_deref() == Some("baseline") {
            mask_cpuid(&mut cpuid, &crate::vcpu::features::X86Cpuid::BASELINE);
        }

        Ok(Self {
            _sys_fd: sys_fd,
            fd,
            vcpu_mmap_size,
            sync_regs,
            cpuid,
            pool: Mutex::new(None),
            slot_host: AtomicUsize::new(0),
            dev_slots: Mutex::new(Vec::new()),
            dev_seen: std::sync::atomic::AtomicU64::new(0),
            next_vcpu_id: AtomicU32::new(0),
            idle_vcpus: Mutex::new(Vec::new()),
            cpu_slots: Mutex::new(vec![0; crate::vcpu::ctrl::CPU_SLOTS.div_ceil(64)]),
            close_gate: None,
        })
    }

    /// Issue `KVM_SET_USER_MEMORY_REGION` for `slot`.
    fn set_slot(&self, slot: u32, gpa: u64, size: u64, host: *mut u8) -> Result<(), VcpuError> {
        self.set_slot_flags(slot, 0, gpa, size, host)
    }

    /// [`Self::set_slot`] with the slot's flags (`KVM_MEM_READONLY`).
    fn set_slot_flags(
        &self,
        slot: u32,
        flags: u32,
        gpa: u64,
        size: u64,
        host: *mut u8,
    ) -> Result<(), VcpuError> {
        let region = sys::kvm_userspace_memory_region {
            slot,
            flags,
            guest_phys_addr: gpa,
            memory_size: size,
            userspace_addr: host as u64,
        };
        // SAFETY: `region` is valid for the ioctl's duration; `host` points at a
        // live allocation of at least `size` bytes owned by the pool for its life.
        let ret = unsafe {
            sys::ioctl(
                &self.fd,
                sys::KVM_SET_USER_MEMORY_REGION,
                std::ptr::from_ref(&region),
            )
        };
        check(ret, "KVM_SET_USER_MEMORY_REGION").map(drop)
    }

    /// Whether vcpus move their registers through the `kvm_run` page
    /// (`KVM_CAP_SYNC_REGS`) rather than with ioctls.
    pub fn sync_regs(&self) -> bool {
        self.sync_regs
    }

    /// Register the shared pool as the one RAM memslot. In production this fires
    /// exactly once: every address space (fork child, execve image) shares the one
    /// pool minted for pid 1, so the memslot is never re-pointed. The pool-changed
    /// branch exists only for tests that drive one backend across several
    /// independent `GuestMemory::new` pools; a serial run makes re-pointing safe.
    pub fn ensure_memslot(&self, mem: &GuestMemory) -> Result<(), VcpuError> {
        let want = mem.phys_ptr();
        if self.slot_host.load(Ordering::Acquire) != want as usize {
            let mut pool = self.pool.lock().unwrap();
            if pool.as_ref().map(|p| p.as_ptr()) != Some(want) {
                if pool.is_some() {
                    self.slot_host.store(0, Ordering::Release);
                    self.set_slot(0, 0, 0, std::ptr::null_mut())?; // delete the stale slot
                }
                self.set_slot(0, 0, mem.phys_len(), want)?;
                *pool = Some(mem.phys_arc());
            }
            self.slot_host.store(want as usize, Ordering::Release);
        }
        if mem.device_gen() != self.dev_seen.load(Ordering::Acquire) {
            self.sync_device_slots(&mem.phys_arc())?;
        }
        Ok(())
    }

    /// Give the pool's device windows memory slots of their own, and take
    /// away those of the windows given up — before their host memory goes,
    /// which dropping them here does (see [`PhysMem::take_retired`]).
    fn sync_device_slots(&self, phys: &PhysMem) -> Result<(), VcpuError> {
        const KVM_MEM_READONLY: u32 = 1 << 1;
        let mut slots = self.dev_slots.lock().unwrap();
        let generation = phys.device_gen();
        let live = phys.device_windows();
        let retired = phys.take_retired();
        let mut kept = Vec::with_capacity(slots.len());
        for (slot, w) in slots.drain(..) {
            if live.iter().any(|l| std::sync::Arc::ptr_eq(l, &w)) {
                kept.push((slot, w));
            } else {
                self.set_slot(slot, w.pa(), 0, std::ptr::null_mut())?;
            }
        }
        *slots = kept;
        drop(retired);
        for w in live {
            if slots.iter().any(|(_, s)| std::sync::Arc::ptr_eq(s, &w)) {
                continue;
            }
            // The lowest number free (1 on: 0 is the pool's); there are at
            // most as many taken as there are slots.
            let slot = (1..=slots.len() as u32 + 1)
                .find(|n| slots.iter().all(|(s, _)| s != n))
                .unwrap_or(1);
            let flags = if w.writable() { 0 } else { KVM_MEM_READONLY };
            self.set_slot_flags(slot, flags, w.pa(), w.len(), w.host())?;
            slots.push((slot, w));
        }
        self.dev_seen.store(generation, Ordering::Release);
        Ok(())
    }

    /// Create a vcpu: its fd and the shared `kvm_run` page.
    /// A vcpu that has already been configured, if one is idle. Any exit the
    /// previous task left unfinished is completed here: with `immediate_exit`
    /// set, `KVM_RUN` wraps up pending work and returns without entering the
    /// guest, so it can't write stale data over the new task's registers.
    pub fn reuse_vcpu(&self) -> Option<(Fd, *mut sys::kvm_run)> {
        const EINTR: i32 = 4;
        loop {
            let (fd, addr) = self.idle_vcpus.lock().unwrap().pop()?;
            let run = addr as *mut sys::kvm_run;
            // SAFETY: `run` is the live mapping of `fd`, which only this thread
            // holds now that it's out of the idle list.
            let settled = unsafe {
                // No register write the last task left unconsumed may land.
                (*run).kvm_dirty_regs = 0;
                (*run).immediate_exit = 1;
                let ret = sys::ioctl(&fd, sys::KVM_RUN, 0u64);
                (*run).immediate_exit = 0;
                ret.is_err_and(|e| e.raw_os_error() == Some(EINTR))
            };
            if settled {
                return Some((fd, run));
            }
            // Something is wrong with this one: let it go and try the next.
            // SAFETY: the mapping is unused from here on, and unmapped only here.
            let _ = unsafe { sys::unmap(run, self.vcpu_mmap_size) };
        }
    }

    /// Keep a finished task's vcpu for the next one.
    pub fn recycle_vcpu(&self, fd: Fd, run: *mut sys::kvm_run) {
        self.idle_vcpus.lock().unwrap().push((fd, run as usize));
    }

    pub fn create_vcpu(&self) -> Result<(Fd, *mut sys::kvm_run), VcpuError> {
        let id = self.next_vcpu_id.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `KVM_CREATE_VCPU` takes the vcpu id; the fd is owned below.
        let raw = unsafe { sys::ioctl(&self.fd, sys::KVM_CREATE_VCPU, u64::from(id)) };
        let fd = own_fd(raw, "KVM_CREATE_VCPU")?;
        let run = check(sys::map_run(&fd, self.vcpu_mmap_size), "mmap(kvm_run)")?;
        Ok((fd, run))
    }

    /// Take a free CPU slot for a host thread, if there is one.
    pub fn alloc_cpu_slot(&self) -> Option<usize> {
        let mut bits = self.cpu_slots.lock().unwrap();
        let (word, w) = bits.iter_mut().enumerate().find(|(_, w)| **w != u64::MAX)?;
        let bit = w.trailing_ones() as usize;
        let slot = word * 64 + bit;
        if slot >= crate::vcpu::ctrl::CPU_SLOTS {
            return None;
        }
        *w |= 1 << bit;
        Some(slot)
    }

    /// Give back a slot from [`Self::alloc_cpu_slot`].
    pub fn free_cpu_slot(&self, slot: usize) {
        self.cpu_slots.lock().unwrap()[slot / 64] &= !(1 << (slot % 64));
    }

    /// The shared physical pool, once a vcpu has run.
    pub fn pool(&self) -> Option<std::sync::Arc<PhysMem>> {
        self.pool.lock().unwrap().clone()
    }

    /// Whether the guest sees an AMD (or Hygon) CPU, by its CPUID vendor:
    /// there `syscall` works from compatibility mode and `sysenter` doesn't;
    /// on Intel it's the other way round.
    pub fn vendor_amd(&self) -> bool {
        let c = &self.cpuid;
        c.entries[..(c.nent as usize).min(c.entries.len())]
            .iter()
            .find(|e| e.function == 0)
            .is_some_and(|e| {
                // "AuthenticAMD" / "HygonGenuine": EBX "Auth" / "Hygo".
                e.ebx == u32::from_le_bytes(*b"Auth") || e.ebx == u32::from_le_bytes(*b"Hygo")
            })
    }

    pub fn cpuid(&self) -> &sys::kvm_cpuid2 {
        &self.cpuid
    }

    /// Whether the guest's CPU has the FSGSBASE instructions (leaf 7 `EBX`
    /// bit 0 of [`Self::cpuid`]: the host's, unless the baseline model
    /// masks it). Its vcpus then run with `CR4.FSGSBASE`.
    pub fn fsgsbase(&self) -> bool {
        self.guest_cpuid().leaf7_ebx & 1 != 0
    }

    /// Whether `addr` is canonical on this CPU: what a segment base must be
    /// for the CPU to load it (57 bits wide on one with five-level paging,
    /// whatever the guest's page tables use; 48 otherwise).
    pub fn canonical(&self, addr: u64) -> bool {
        let c = &self.cpuid;
        let bits = c.entries[..(c.nent as usize).min(c.entries.len())]
            .iter()
            .find(|e| e.function == 0x8000_0008)
            .map_or(48, |e| e.eax >> 8 & 0xff)
            .clamp(48, 64);
        let shift = 64 - bits;
        ((addr as i64) << shift >> shift) as u64 == addr
    }

    /// The feature words of [`Self::cpuid`], as nixvm names them.
    pub fn guest_cpuid(&self) -> crate::vcpu::features::X86Cpuid {
        let mut x = crate::vcpu::features::X86Cpuid::INTERP;
        let c = &self.cpuid;
        for e in &c.entries[..(c.nent as usize).min(c.entries.len())] {
            match (e.function, e.index) {
                (1, _) => (x.leaf1_ecx, x.leaf1_edx) = (e.ecx, e.edx),
                (7, 0) => (x.leaf7_ebx, x.leaf7_ecx) = (e.ebx, e.ecx),
                (0x8000_0001, _) => (x.ext1_ecx, x.ext1_edx) = (e.ecx, e.edx),
                // The components the guest's `XCR0` enables: what the CPU
                // supports of those nixvm sets.
                (0xD, 0) => {
                    x.xcr0 = (u64::from(e.edx) << 32 | u64::from(e.eax)) & super::vcpu::XCR0_AVX;
                }
                (0xD, 1) => x.leafd1_eax = e.eax,
                _ => {}
            }
        }
        x
    }
}

/// Narrow `cpuid`'s feature words to `to`'s (leaf 7's `EDX`, which `to`
/// doesn't name, to nothing), and leaf `0xD`'s state components and
/// `XSAVE` variants (`IA32_XSS`'s with `XSAVES`; a component's own
/// subleaf with it).
fn mask_cpuid(cpuid: &mut sys::kvm_cpuid2, to: &crate::vcpu::features::X86Cpuid) {
    let n = (cpuid.nent as usize).min(cpuid.entries.len());
    for e in &mut cpuid.entries[..n] {
        match (e.function, e.index) {
            (1, _) => {
                e.ecx &= to.leaf1_ecx;
                e.edx &= to.leaf1_edx;
            }
            (7, 0) => {
                e.ebx &= to.leaf7_ebx;
                e.ecx &= to.leaf7_ecx;
                e.edx = 0;
            }
            (0x8000_0001, _) => {
                e.ecx &= to.ext1_ecx;
                e.edx &= to.ext1_edx;
            }
            (0xD, 0) => {
                e.eax &= to.xcr0 as u32;
                e.edx &= (to.xcr0 >> 32) as u32;
            }
            (0xD, 1) => {
                e.eax &= to.leafd1_eax;
                if to.leafd1_eax & 1 << 3 == 0 {
                    (e.ecx, e.edx) = (0, 0);
                }
            }
            (0xD, i @ 2..=63) if to.xcr0 >> i & 1 == 0 => {
                (e.eax, e.ebx, e.ecx, e.edx) = (0, 0, 0, 0);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcpu::features::X86Cpuid;

    /// The portable model keeps the original XSAVE component mask.
    #[test]
    fn the_baseline_model_masks_leaf_0xd() {
        let mut c = Box::new(sys::kvm_cpuid2::default());
        let leaf = |function, index, eax, ebx, ecx, edx| sys::kvm_cpuid_entry2 {
            function,
            index,
            eax,
            ebx,
            ecx,
            edx,
            ..Default::default()
        };
        c.entries[0] = leaf(0xD, 0, 0x2e7, 0xa88, 0xa88, 0);
        c.entries[1] = leaf(0xD, 1, 0xf, 0x988, 0x1900, 0);
        c.entries[2] = leaf(0xD, 2, 0x100, 0x240, 0, 0);
        c.entries[3] = leaf(0xD, 5, 0x40, 0x440, 0, 0);
        c.nent = 4;
        mask_cpuid(&mut c, &X86Cpuid::BASELINE);
        assert_eq!(c.entries[0].eax, 0b111);
        assert_eq!((c.entries[1].eax, c.entries[1].ecx), (0, 0));
        assert_eq!(c.entries[2].eax, 0x100, "AVX's subleaf stays");
        assert_eq!(c.entries[3].eax, 0, "AVX-512's goes");
    }
}
