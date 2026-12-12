//! A VM's CPUs and memory, changeable while it runs.
//!
//! [`Resources`] is a handle shared by the embedder and the VM: the embedder
//! (or a snapshot restore) calls [`Resources::set_cpus`] and
//! [`Resources::set_memory`] from any thread, and the running guest sees the
//! change as a Linux guest sees CPU and memory hot-plug.
//!
//! # CPUs
//!
//! As on Linux, the CPUs a VM *could* have are fixed when it boots
//! ([`Resources::max_cpus`]: `/sys/devices/system/cpu/possible` and
//! `present`), and how many of them are *online* changes
//! ([`Resources::cpus`]: `cpu/online`, `/proc/cpuinfo`, `/proc/stat`,
//! `sched_getaffinity`, and so `sysconf(_SC_NPROCESSORS_ONLN)` and
//! `nproc`). Online CPUs are always `0..cpus`. Taking CPUs offline sends the
//! tasks running on them back to the run queue at once, to go on on the CPUs
//! left; a task whose `sched_setaffinity` mask is left with no online CPU
//! may run on any of them again, as Linux's fallback has it. The default
//! maximum is the boot count: a VM booted with one CPU and no more possible
//! runs the single-threaded scheduler, which costs nothing for any of this.
//!
//! # Memory
//!
//! The guest's RAM ([`Resources::memory`]: `MemTotal` in `/proc/meminfo`,
//! `sysinfo`'s `totalram`) can likewise grow up to what was reserved for it
//! at boot ([`Resources::max_memory`]; the reservation is host address space
//! only, and costs no host memory until the guest is given it), and shrink.
//! Shrinking takes only memory the guest isn't using: what's free first,
//! then what the page cache gives up. If the guest's tasks use more than the
//! new size, nothing changes and [`ResizeError::MemoryInUse`] says by how
//! much it was short, as offlining memory that is in use fails with `EBUSY`
//! on Linux: no task is ever killed for a resize. Memory taken away is given
//! back to the host.
//!
//! Before the VM boots, the values set are what it boots with; after it ends,
//! the handle keeps the last ones.

use crate::vcpu::phys::{FrameAllocator, PhysMem};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

/// The most CPUs a VM may have.
pub const MAX_CPUS: usize = 256;

/// The least memory [`Resources::set_memory`] accepts: 16 MiB.
pub const MIN_MEMORY: u64 = 16 << 20;

/// The guest page size memory sizes are rounded up to.
const PAGE: u64 = 4096;

/// A VM's CPUs and memory, shared between its embedder and the running VM.
/// Cloning gives another handle to the same VM. See the [module](self)
/// documentation for what a change means to the guest.
#[derive(Clone)]
pub struct Resources {
    inner: Arc<Inner>,
}

struct Inner {
    max_cpus: AtomicUsize,
    cpus: AtomicUsize,
    /// In bytes; 0 until known (taken from the guest's pool at boot).
    max_memory: AtomicU64,
    memory: AtomicU64,
    /// Bumped by every change.
    generation: AtomicU64,
    /// A VM is running with these.
    running: AtomicBool,
    vm: Mutex<Attached>,
    /// Held across a change, and across anything that must see none half
    /// made (a snapshot: [`Resources::hold`]).
    change: Mutex<()>,
}

/// What of a running VM a change has to reach.
#[derive(Default)]
struct Attached {
    /// The guest's physical memory and its frame allocator.
    pool: Option<(Weak<Mutex<FrameAllocator>>, Weak<PhysMem>)>,
    /// Tells the scheduler the CPUs changed.
    wake: Option<Box<dyn Fn() + Send + Sync>>,
}

/// Why a [`Resources`] change was refused. Nothing changed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResizeError {
    /// A VM needs at least one CPU.
    NoCpus,
    /// More CPUs than the VM booted with room for.
    TooManyCpus { max: usize },
    /// More memory than the VM reserved at boot.
    TooMuchMemory { max: u64 },
    /// Less than [`MIN_MEMORY`].
    TooLittleMemory { min: u64 },
    /// The guest uses more than the new size: `short` more bytes would have
    /// to be freed, beyond the page cache it gave up.
    MemoryInUse { short: u64 },
}

impl std::fmt::Display for ResizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoCpus => write!(f, "a VM needs at least one CPU"),
            Self::TooManyCpus { max } => {
                write!(f, "more CPUs than the VM can have ({max}, fixed at boot)")
            }
            Self::TooMuchMemory { max } => write!(
                f,
                "more memory than the VM reserved ({max} bytes, fixed at boot)"
            ),
            Self::TooLittleMemory { min } => write!(f, "a VM needs at least {min} bytes"),
            Self::MemoryInUse { short } => write!(
                f,
                "the guest uses that memory: {short} more bytes would have to be freed"
            ),
        }
    }
}

impl std::error::Error for ResizeError {}

/// How the guest's memory is used, as `/proc/meminfo` and `sysinfo` tell it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct MemoryUsage {
    /// The guest's RAM ([`Resources::memory`]); 0 if not known yet.
    pub total: u64,
    /// Used by nothing.
    pub free: u64,
    /// Free, or held by caches that would be given up for it.
    pub available: u64,
    /// Held by the page cache.
    pub cached: u64,
}

impl std::fmt::Debug for Resources {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Resources")
            .field("cpus", &self.cpus())
            .field("max_cpus", &self.max_cpus())
            .field("memory", &self.memory())
            .field("max_memory", &self.max_memory())
            .finish_non_exhaustive()
    }
}

impl Resources {
    /// `cpus` CPUs (at least 1, at most [`MAX_CPUS`]) and `memory` bytes of
    /// RAM (0: whatever the VM's memory is built with), with no room to grow
    /// past either unless [`Self::with_max_cpus`] or [`Self::with_max_memory`]
    /// say so.
    #[must_use]
    pub fn new(cpus: usize, memory: u64) -> Self {
        let cpus = cpus.clamp(1, MAX_CPUS);
        let memory = round_page(memory);
        Self {
            inner: Arc::new(Inner {
                max_cpus: AtomicUsize::new(cpus),
                cpus: AtomicUsize::new(cpus),
                max_memory: AtomicU64::new(memory),
                memory: AtomicU64::new(memory),
                generation: AtomicU64::new(0),
                running: AtomicBool::new(false),
                vm: Mutex::new(Attached::default()),
                change: Mutex::new(()),
            }),
        }
    }

    /// Let the VM have up to `max` CPUs online (`possible`; at least
    /// [`Self::cpus`], at most [`MAX_CPUS`]). Fixed once it boots: a change
    /// while it runs is ignored. More than one possible CPU runs the SMP
    /// scheduler even while one is online.
    #[must_use]
    pub fn with_max_cpus(self, max: usize) -> Self {
        if !self.is_running() {
            let max = max.clamp(self.cpus(), MAX_CPUS);
            self.inner.max_cpus.store(max, Ordering::Relaxed);
        }
        self
    }

    /// Reserve room for the guest's RAM to grow to `max` bytes (at least
    /// [`Self::memory`]). Fixed once it boots: a change while it runs is
    /// ignored. The reservation is capped by
    /// [`guest_memory_ceiling`](crate::limits::guest_memory_ceiling).
    #[must_use]
    pub fn with_max_memory(self, max: u64) -> Self {
        if !self.is_running() {
            let max = round_page(max).max(self.memory());
            self.inner.max_memory.store(max, Ordering::Relaxed);
        }
        self
    }

    /// CPUs online now.
    #[must_use]
    pub fn cpus(&self) -> usize {
        self.inner.cpus.load(Ordering::Relaxed)
    }

    /// The most CPUs that can be online.
    #[must_use]
    pub fn max_cpus(&self) -> usize {
        self.inner.max_cpus.load(Ordering::Relaxed)
    }

    /// The guest's RAM in bytes (0 if not known yet).
    #[must_use]
    pub fn memory(&self) -> u64 {
        self.inner.memory.load(Ordering::Relaxed)
    }

    /// The most the guest's RAM can grow to, in bytes (0 if not known yet).
    #[must_use]
    pub fn max_memory(&self) -> u64 {
        self.inner.max_memory.load(Ordering::Relaxed)
    }

    /// Whether a VM is running with these resources.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.inner.running.load(Ordering::Relaxed)
    }

    /// Bumped by every change: to tell whether anything changed since.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.inner.generation.load(Ordering::Acquire)
    }

    /// Bring `n` CPUs online (`0..n`), taking the others offline. Tasks on
    /// a CPU that goes offline are moved off it at once.
    ///
    /// # Errors
    /// `n` is 0 or more than [`Self::max_cpus`].
    pub fn set_cpus(&self, n: usize) -> Result<(), ResizeError> {
        if n == 0 {
            return Err(ResizeError::NoCpus);
        }
        let max = self.max_cpus();
        if n > max {
            return Err(ResizeError::TooManyCpus { max });
        }
        let _change = self.hold();
        let vm = self.attached();
        if self.inner.cpus.swap(n, Ordering::Relaxed) != n {
            self.inner.generation.fetch_add(1, Ordering::Release);
            if let Some(wake) = &vm.wake {
                wake();
            }
        }
        Ok(())
    }

    /// Make the guest's RAM `bytes` (rounded up to a page). See the
    /// [module](self) documentation for what shrinking does.
    ///
    /// # Errors
    /// `bytes` is under [`MIN_MEMORY`] or over [`Self::max_memory`], or (when
    /// shrinking) the guest uses more than that.
    pub fn set_memory(&self, bytes: u64) -> Result<(), ResizeError> {
        let bytes = round_page(bytes);
        if bytes < MIN_MEMORY {
            return Err(ResizeError::TooLittleMemory { min: MIN_MEMORY });
        }
        let max = self.max_memory();
        if max != 0 && bytes > max {
            return Err(ResizeError::TooMuchMemory { max });
        }
        let _change = self.hold();
        let vm = self.attached();
        if let Some((fa, phys)) = Self::pool(&vm) {
            let mut fa = fa.lock().unwrap_or_else(PoisonError::into_inner);
            let frames = crate::vcpu::GuestMemory::pool_frames(bytes) as usize;
            if frames > fa.max_capacity() {
                return Err(ResizeError::TooMuchMemory { max: fa.max_ram });
            }
            fa.set_capacity(frames, &phys)
                .map_err(|short| ResizeError::MemoryInUse {
                    short: short as u64 * PAGE,
                })?;
            fa.ram = bytes;
        }
        if self.inner.memory.swap(bytes, Ordering::Relaxed) != bytes {
            self.inner.generation.fetch_add(1, Ordering::Release);
        }
        Ok(())
    }

    /// How the guest's memory is used now.
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        let total = self.memory();
        let vm = self.attached();
        let Some((fa, _)) = Self::pool(&vm) else {
            return MemoryUsage {
                total,
                free: total,
                available: total,
                cached: 0,
            };
        };
        let fa = fa.lock().unwrap_or_else(PoisonError::into_inner);
        let cached = (fa.cached_pages() + fa.kept_pages()) * PAGE;
        // Kept file pages are frames in use too; the page cache only counts.
        let used = (fa.alloc_count() as u64 + fa.cached_pages()) * PAGE;
        let free = total.saturating_sub(used);
        MemoryUsage {
            total,
            free,
            available: (free + cached).min(total),
            cached,
        }
    }

    /// Hold off changes until the guard goes: a change asked for meanwhile
    /// waits, and is then made whole. What a snapshot takes is so never half
    /// of one.
    pub(crate) fn hold(&self) -> std::sync::MutexGuard<'_, ()> {
        self.inner
            .change
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn attached(&self) -> std::sync::MutexGuard<'_, Attached> {
        self.inner.vm.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn pool(vm: &Attached) -> Option<(Arc<Mutex<FrameAllocator>>, Arc<PhysMem>)> {
        let (fa, phys) = vm.pool.as_ref()?;
        Some((fa.upgrade()?, phys.upgrade()?))
    }

    /// A VM boots with these resources and `fa`/`phys` as its memory: the
    /// memory size set before boot is applied to it (or, if none was, taken
    /// from it), and the reservation it was built with becomes the maximum.
    pub(crate) fn attach(&self, fa: &Arc<Mutex<FrameAllocator>>, phys: &Arc<PhysMem>) {
        let mut vm = self.attached();
        {
            let mut a = fa.lock().unwrap_or_else(PoisonError::into_inner);
            if a.ram != 0 {
                self.inner.max_memory.store(a.max_ram, Ordering::Relaxed);
                let want = self.memory().min(a.max_ram);
                let frames = crate::vcpu::GuestMemory::pool_frames(want) as usize;
                if want != 0
                    && want != a.ram
                    && frames <= a.max_capacity()
                    && a.set_capacity(frames, phys).is_ok()
                {
                    a.ram = want;
                }
                self.inner.memory.store(a.ram, Ordering::Relaxed);
            }
        }
        vm.pool = Some((Arc::downgrade(fa), Arc::downgrade(phys)));
        self.inner.running.store(true, Ordering::Relaxed);
    }

    /// Have `wake` called whenever the online CPUs change (`None`: no more).
    pub(crate) fn set_wake(&self, wake: Option<Box<dyn Fn() + Send + Sync>>) {
        self.attached().wake = wake;
    }

    /// The VM these were attached to ended.
    pub(crate) fn detach(&self) {
        let mut vm = self.attached();
        *vm = Attached::default();
        self.inner.running.store(false, Ordering::Relaxed);
    }
}

impl Default for Resources {
    fn default() -> Self {
        Self::new(1, 0)
    }
}

fn round_page(bytes: u64) -> u64 {
    bytes.div_ceil(PAGE).saturating_mul(PAGE)
}

/// `0-N` (or `0`) for CPUs `0..n`, as sysfs CPU lists are written.
#[must_use]
pub(crate) fn cpu_list(n: usize) -> String {
    if n <= 1 {
        "0\n".to_string()
    } else {
        format!("0-{}\n", n - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcpu::GuestMemory;

    #[test]
    fn cpus_change_up_to_the_boot_maximum() {
        let r = Resources::new(1, 0).with_max_cpus(4);
        assert_eq!((r.cpus(), r.max_cpus()), (1, 4));
        r.set_cpus(4).unwrap();
        assert_eq!(r.cpus(), 4);
        assert_eq!(r.set_cpus(5), Err(ResizeError::TooManyCpus { max: 4 }));
        assert_eq!(r.set_cpus(0), Err(ResizeError::NoCpus));
        r.set_cpus(2).unwrap();
        assert_eq!(r.cpus(), 2);
    }

    #[test]
    fn a_hold_defers_changes_until_it_goes() {
        let r = Resources::new(1, 0).with_max_cpus(4);
        let held = r.hold();
        let resizer = {
            let r = r.clone();
            std::thread::spawn(move || r.set_cpus(3))
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(r.cpus(), 1, "changed under a hold");
        drop(held);
        resizer.join().unwrap().unwrap();
        assert_eq!(r.cpus(), 3);
    }

    #[test]
    fn memory_grows_and_shrinks_in_a_running_pool() {
        const MIB: u64 = 1 << 20;
        let mem = GuestMemory::new_growable(0x1000_0000, 256 * MIB, 32 * MIB, 128 * MIB);
        let r = Resources::new(1, 0);
        r.attach(&mem.allocator(), &mem.phys_arc());
        assert_eq!((r.memory(), r.max_memory()), (32 * MIB, 128 * MIB));
        let cap0 = mem.allocator().lock().unwrap().capacity();
        r.set_memory(128 * MIB).unwrap();
        let cap1 = mem.allocator().lock().unwrap().capacity();
        assert!(cap1 > cap0 + (90 * MIB / PAGE) as usize, "{cap0} -> {cap1}");
        assert_eq!(
            r.set_memory(256 * MIB),
            Err(ResizeError::TooMuchMemory { max: 128 * MIB })
        );
        assert_eq!(r.memory_usage().total, 128 * MIB);
        // Fill 40 MiB, then try to go below it.
        let fa = mem.allocator();
        let phys = mem.phys_arc();
        let held: Vec<u64> = (0..40 * MIB / PAGE)
            .map(|_| fa.lock().unwrap().alloc(&phys).expect("a frame"))
            .collect();
        assert!(r.memory_usage().free <= 88 * MIB);
        assert!(matches!(
            r.set_memory(32 * MIB),
            Err(ResizeError::MemoryInUse { .. })
        ));
        assert_eq!(r.memory(), 128 * MIB);
        r.set_memory(64 * MIB).unwrap();
        assert_eq!(r.memory_usage().total, 64 * MIB);
        // What's left can't be allocated past the new size.
        let more = (0..64 * MIB / PAGE)
            .map_while(|_| fa.lock().unwrap().alloc(&phys))
            .count() as u64;
        assert!(
            held.len() as u64 + more <= GuestMemory::pool_frames(64 * MIB),
            "{more} frames past 64 MiB"
        );
        for pa in held {
            fa.lock().unwrap().free(pa);
        }
        r.detach();
        assert!(!r.is_running());
    }
}
