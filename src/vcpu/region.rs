//! A contiguous, host-page-aligned block of guest RAM.
//!
//! This is the single backing store for one guest address space
//! ([`crate::vcpu::mem::GuestMemory`]). It is allocated 16 KiB-aligned so a
//! hardware backend can hand the raw pointer straight to `hv_vm_map` — Apple
//! Silicon's host page size (and `hv_vm_map`'s required alignment for the host
//! pointer, guest IPA, and length) is 16 KiB. A stricter-than-needed alignment
//! is harmless on every other target.
//!
//! All guest-visible access goes through the safe copy methods below; the
//! `unsafe` required to allocate over-aligned memory and to move bytes in and
//! out of the raw allocation is confined to this module. This is one of the
//! crate's few sanctioned unsafe sites (alongside `vcpu::hvf` and the
//! `fs::passthrough` FFI): allocating page-aligned guest RAM is a primitive a
//! portable VM cannot express in safe std today.
//!
//! Concurrency: a hardware backend maps this memory into a guest and the guest
//! may mutate it directly, concurrently with host-side reads/writes. The kernel
//! serializes accesses to each frame. During a local handoff the donor is
//! stopped and the receiver edits a private overlay until it owns the VM.

use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(any(unix, nixvm_linux))]
mod shared;

/// Host page size on Apple Silicon and the alignment `hv_vm_map` requires of the
/// host pointer, guest IPA, and length. Used as the region's alignment on every
/// target.
pub const HOST_PAGE: usize = 16384;

/// A raw, zero-filled, `HOST_PAGE`-aligned allocation owning `len` bytes.
///
/// On unix and any Linux-ABI host (libc or not) the backing is a lazily-committed
/// `mmap(MAP_ANON | MAP_NORESERVE)`, so
/// a large pool (the guest's physical RAM ceiling — tens of GiB) costs almost
/// nothing until pages are actually touched: demand paging then faults in one
/// 4 KiB host page per committed guest frame. An eager `alloc_zeroed` would
/// `memset` (commit) the whole ceiling up front — gigabytes of resident RAM for
/// a process that touches a few MiB — so the mmap path is what makes a generous
/// default pool affordable. (`MADV_NOHUGEPAGE` keeps a sparsely-touched region
/// from being inflated into 2 MiB THP pages.)
pub struct Region {
    ptr: *mut u8,
    len: usize,
    /// On unix, the base and length of the whole `mmap` (which may be larger than
    /// `[ptr, ptr+len)` to carve out a `HOST_PAGE`-aligned `ptr`); `munmap`ed on
    /// drop. Unused on the `alloc_zeroed` fallback path.
    #[cfg(any(unix, nixvm_linux))]
    map: (*mut u8, usize),
    #[cfg(any(unix, nixvm_linux))]
    backing: shared::Backing,
}

/// The three host calls the mapping needs: [`oscall`] where it reaches (Linux
/// and the libc-free fullrust target as raw system calls, macOS through
/// libSystem), hand-declared libc functions on the other unixes.
#[cfg(any(unix, nixvm_linux))]
mod sys {
    /// A fresh `len`-byte private anonymous read-write mapping, lazily
    /// committed (`MAP_NORESERVE` on Linux; macOS ignores the flag anyway).
    #[cfg(any(target_os = "linux", nixvm_linux, target_os = "macos"))]
    pub fn map(len: usize) -> Option<*mut u8> {
        use oscall::mem::{MapOptions, Protection};
        let opts = MapOptions::new().protection(Protection::READ_WRITE);
        #[cfg(not(target_os = "macos"))]
        let opts = oscall::mem::linux::MapOptionsExt::no_reserve(opts, true);
        opts.map_anonymous(len).ok()
    }

    /// Best-effort `MADV_NOHUGEPAGE` (Linux only: macOS has no THP).
    #[cfg(any(target_os = "linux", nixvm_linux, target_os = "macos"))]
    pub fn no_huge_pages(ptr: *mut u8, len: usize) {
        #[cfg(not(target_os = "macos"))]
        let _ = oscall::mem::linux::huge_pages(ptr, len, false);
        #[cfg(target_os = "macos")]
        let _ = (ptr, len);
    }

    /// Best-effort: let the host take the memory of `[ptr, ptr+len)` back
    /// (`MADV_FREE`); its contents are unspecified afterwards. Only whole
    /// host pages within the range are given back.
    #[cfg(any(target_os = "linux", nixvm_linux, target_os = "macos"))]
    pub fn discard(ptr: *mut u8, len: usize) {
        let page = oscall::mem::page_size();
        let start = ptr.addr().next_multiple_of(page);
        let end = (ptr.addr() + len) / page * page;
        if end > start {
            // SAFETY: whole pages of a private anonymous mapping of ours
            // that hold nothing anyone needs (the caller's frames are free).
            let _ = unsafe {
                oscall::mem::advise(
                    ptr.wrapping_add(start - ptr.addr()),
                    end - start,
                    oscall::mem::Advice::Discard,
                )
            };
        }
    }

    #[cfg(not(any(target_os = "linux", nixvm_linux, target_os = "macos")))]
    pub fn discard(_ptr: *mut u8, _len: usize) {}

    /// # Safety
    /// `[ptr, ptr+len)` must be a whole mapping from [`map`] nothing still uses.
    #[cfg(any(target_os = "linux", nixvm_linux, target_os = "macos"))]
    pub unsafe fn unmap(ptr: *mut u8, len: usize) {
        // SAFETY: forwarded from the caller.
        let _ = unsafe { oscall::mem::unmap(ptr, len) };
    }

    #[cfg(not(any(target_os = "linux", nixvm_linux, target_os = "macos")))]
    mod c {
        use std::ffi::c_void;
        unsafe extern "C" {
            pub fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                off: i64,
            ) -> *mut c_void;
            pub fn munmap(addr: *mut c_void, len: usize) -> i32;
        }
        pub const PROT_RW: i32 = 0x1 | 0x2; // PROT_READ | PROT_WRITE
        pub const MAP_PRIVATE: i32 = 0x2;
        pub const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;
        pub const MAP_ANON_NORESERVE: i32 = 0x1000 | 0x40; // BSD MAP_ANON | MAP_NORESERVE
    }

    #[cfg(not(any(target_os = "linux", nixvm_linux, target_os = "macos")))]
    pub fn map(len: usize) -> Option<*mut u8> {
        // SAFETY: a fresh anonymous mapping; the args are a valid request.
        let raw = unsafe {
            c::mmap(
                std::ptr::null_mut(),
                len,
                c::PROT_RW,
                c::MAP_PRIVATE | c::MAP_ANON_NORESERVE,
                -1,
                0,
            )
        };
        (raw != c::MAP_FAILED).then_some(raw.cast())
    }

    #[cfg(not(any(target_os = "linux", nixvm_linux, target_os = "macos")))]
    pub fn no_huge_pages(_ptr: *mut u8, _len: usize) {}

    /// # Safety
    /// `[ptr, ptr+len)` must be a whole mapping from [`map`] nothing still uses.
    #[cfg(not(any(target_os = "linux", nixvm_linux, target_os = "macos")))]
    pub unsafe fn unmap(ptr: *mut u8, len: usize) {
        // SAFETY: forwarded from the caller.
        unsafe { c::munmap(ptr.cast(), len) };
    }
}

// SAFETY: `Region` owns its mapping. The kernel serializes guest/host access
// to each frame, including across a handoff where two processes temporarily
// map the same backing. Moving a region between threads races with nothing.
unsafe impl Send for Region {}

impl Region {
    /// Allocate `len` bytes — rounded up to a whole number of [`HOST_PAGE`]s and
    /// never zero — zero-filled and `HOST_PAGE`-aligned. On unix the backing is a
    /// lazily-committed `mmap` (see the type doc); elsewhere an eager
    /// `alloc_zeroed`.
    #[cfg(any(unix, nixvm_linux))]
    #[must_use]
    pub fn new(len: usize) -> Self {
        let len = len.next_multiple_of(HOST_PAGE).max(HOST_PAGE);
        // Over-map by one HOST_PAGE so a HOST_PAGE-aligned base can be carved out
        // regardless of the page granularity `mmap` aligns to. The slack stays
        // mapped but untouched — with MAP_NORESERVE it costs no committed memory.
        let map_len = len + HOST_PAGE;
        let Some(raw) = sys::map(map_len) else {
            panic!("mmap {map_len} bytes of guest RAM failed");
        };
        let base = raw.wrapping_add(raw.addr().next_multiple_of(HOST_PAGE) - raw.addr());
        // Best-effort: keep a sparsely-touched pool from being backed by 2 MiB THP
        // pages (which would commit far more than the guest actually touches).
        // `[base, base+len)` is within the fresh mapping.
        sys::no_huge_pages(base, len);
        Self {
            ptr: base,
            len,
            map: (raw, map_len),
            backing: shared::Backing::default(),
        }
    }

    /// Non-unix fallback: an eager, zero-filled, aligned allocation.
    #[cfg(not(any(unix, nixvm_linux)))]
    #[must_use]
    pub fn new(len: usize) -> Self {
        use std::alloc::{self, Layout};
        let len = len.next_multiple_of(HOST_PAGE).max(HOST_PAGE);
        let layout = Layout::from_size_align(len, HOST_PAGE).expect("region layout");
        // SAFETY: `layout` has non-zero size; null is routed to the allocator's
        // error handler rather than dereferenced.
        let ptr = unsafe { alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            alloc::handle_alloc_error(layout);
        }
        Self { ptr, len }
    }

    // Used by the hardware backend to size the `hv_vm_map`.
    #[must_use]
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The raw host pointer, for a hardware backend to `hv_vm_map`. Valid and
    /// `HOST_PAGE`-aligned for the region's lifetime. During staging this
    /// points to donor RAM, bypassing the private overlay. A backend can
    /// register this address but must not access it until publication.
    #[must_use]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// Copy `buf` into the region starting at byte offset `off`.
    ///
    /// Takes `&self`: like [`Region::write_u64_atomic`], the store targets the
    /// separate heap allocation `ptr` owns, not the borrowed struct fields, so it
    /// mutates nothing reachable through the shared reference. This is what lets a
    /// shared `Arc<PhysMem>` write to distinct guest frames without a `&mut` — the
    /// physical-RAM model, where concurrent writes to *different* frames race with
    /// nothing (the VMM serializes writes to the *same* frame via the kernel lock).
    ///
    /// # Panics
    /// If `[off, off + buf.len())` is out of range.
    pub fn write(&self, off: usize, buf: &[u8]) {
        assert!(
            off.checked_add(buf.len())
                .is_some_and(|end| end <= self.len),
            "region write out of bounds"
        );
        #[cfg(any(unix, nixvm_linux))]
        if let Some(mut stage) = self.staging() {
            stage.write(off, buf);
            return;
        }
        self.write_mapped(off, buf);
    }

    fn write_mapped(&self, off: usize, buf: &[u8]) {
        // SAFETY: callers check the destination is in bounds; `buf` is a
        // distinct allocation, so source and destination do not overlap.
        unsafe { ptr::copy_nonoverlapping(buf.as_ptr(), self.ptr.add(off), buf.len()) };
    }

    /// Copy `buf.len()` bytes out of the region starting at byte offset `off`.
    ///
    /// # Panics
    /// If `[off, off + buf.len())` is out of range.
    pub fn read(&self, off: usize, buf: &mut [u8]) {
        assert!(
            off.checked_add(buf.len())
                .is_some_and(|end| end <= self.len),
            "region read out of bounds"
        );
        #[cfg(any(unix, nixvm_linux))]
        if let Some(stage) = self.staging() {
            stage.read(off, buf);
            return;
        }
        self.read_mapped(off, buf);
    }

    fn read_mapped(&self, off: usize, buf: &mut [u8]) {
        // SAFETY: callers check the source is in bounds; `buf` is a
        // distinct allocation, so source and destination do not overlap.
        unsafe { ptr::copy_nonoverlapping(self.ptr.add(off), buf.as_mut_ptr(), buf.len()) };
    }

    /// Store `val` as a single atomic, aligned 64-bit write at byte offset `off`.
    ///
    /// `off` must be 8-byte aligned; since the region base is [`HOST_PAGE`]-aligned
    /// this holds for any 8-aligned offset. An aligned 64-bit store is atomic on
    /// x86-64, so a concurrent *reader* — notably a hardware page-table walker of a
    /// running sibling vcpu, when this region backs the KVM shadow page tables —
    /// observes either the whole old value or the whole new value, never a torn mix
    /// of bytes. That tear-freedom is what lets the SMP scheduler rewrite page-table
    /// leaves (an `mmap`/`mprotect`) while sibling vcpus execute `KVM_RUN` lockless.
    ///
    /// Takes `&self` deliberately: the store targets the separate heap allocation
    /// `ptr` owns, not the borrowed struct fields, so it mutates nothing reachable
    /// through the shared reference — and the atomicity guards the pointed-to bytes
    /// against the (non-Rust) hardware walker, not against another Rust thread.
    ///
    /// # Panics
    /// If `off` is not 8-aligned or `[off, off + 8)` is out of range.
    pub fn write_u64_atomic(&self, off: usize, val: u64) {
        assert!(
            off.is_multiple_of(8) && off.checked_add(8).is_some_and(|end| end <= self.len),
            "region atomic u64 store out of bounds or misaligned"
        );
        #[cfg(any(unix, nixvm_linux))]
        if let Some(mut stage) = self.staging() {
            // Only the locked overlay can observe these writes until publish.
            stage.write(off, &val.to_ne_bytes());
            return;
        }
        // SAFETY: `off` is 8-aligned and in-bounds and `ptr` is 16 KiB-aligned, so
        // `ptr + off` is a valid, naturally-aligned `*AtomicU64` into this region's
        // allocation (the cast_ptr_alignment lint can't see the runtime alignment
        // the assert enforces). The store is a single aligned mov; see the doc
        // comment for why `&self` is sound here.
        #[allow(clippy::cast_ptr_alignment)]
        unsafe {
            let p = self.ptr.add(off).cast::<AtomicU64>();
            (*p).store(val, Ordering::Release);
        }
    }

    /// Set the `len` bytes at `off` to `val`.
    ///
    /// Takes `&self` for the same reason as [`Region::write`].
    ///
    /// # Panics
    /// If `[off, off + len)` is out of range.
    pub fn fill(&self, off: usize, len: usize, val: u8) {
        assert!(
            off.checked_add(len).is_some_and(|end| end <= self.len),
            "region fill out of bounds"
        );
        #[cfg(any(unix, nixvm_linux))]
        if let Some(mut stage) = self.staging() {
            stage.fill(off, len, val);
            return;
        }
        // SAFETY: the range is checked in-bounds above.
        unsafe { ptr::write_bytes(self.ptr.add(off), val, len) };
    }

    /// Give the host memory of the `len` bytes at `off` back (best-effort;
    /// a no-op where the host can't be told): they read as zeroes or as
    /// before until next written.
    ///
    /// # Panics
    /// If `[off, off + len)` is out of range.
    pub fn discard(&self, off: usize, len: usize) {
        assert!(
            off.checked_add(len).is_some_and(|end| end <= self.len),
            "region discard out of bounds"
        );
        #[cfg(any(unix, nixvm_linux))]
        if self.shared_fd().is_some() {
            // Only Linux has a discard operation for our shared backing.
            #[cfg(nixvm_linux)]
            self.discard_shared(off, len);
        } else {
            sys::discard(self.ptr.wrapping_add(off), len);
        }
    }

    /// Copy `len` bytes at offset `off` from `src` into `self`.
    ///
    /// Takes `&self` for the same reason as [`Region::write`].
    ///
    /// # Panics
    /// If the range is out of bounds for either region.
    #[allow(dead_code)] // exercised by tests; no lib caller since GuestMemory moved to the pool
    pub fn copy_from(&self, src: &Region, off: usize, len: usize) {
        let end = off.checked_add(len);
        assert!(
            end.is_some_and(|e| e <= self.len && e <= src.len),
            "region copy out of bounds"
        );
        // Either region may have staged pages or share the same backing.
        let mut buf = [0; super::mem::PAGE_SIZE as usize];
        for pos in (off..off + len).step_by(buf.len()) {
            let n = buf.len().min(off + len - pos);
            src.read(pos, &mut buf[..n]);
            self.write(pos, &buf[..n]);
        }
    }
}

/// A range of host memory some other owner mapped — a device's pages (see
/// [`crate::vcpu::phys::DeviceWindow`]) — read and written as a [`Region`]
/// is, by byte offset. It owns nothing: whoever made it keeps the memory
/// mapped for as long as the span is used.
pub struct HostSpan {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: as for `Region`: the span is plain host memory, and access to a given
// guest frame is serialized by the kernel, so moving or sharing the handle
// between threads races with nothing.
unsafe impl Send for HostSpan {}
// SAFETY: see the `Send` note above.
unsafe impl Sync for HostSpan {}

impl HostSpan {
    /// The `len` bytes at `ptr`.
    ///
    /// # Safety
    /// `[ptr, ptr + len)` must stay mapped readable and writable for as long
    /// as the span is used, and no Rust reference may alias it.
    #[must_use]
    pub unsafe fn new(ptr: *mut u8, len: usize) -> Self {
        Self { ptr, len }
    }

    /// Where the span starts in this process.
    #[must_use]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copy `buf` in at byte offset `off`.
    ///
    /// # Panics
    /// If `[off, off + buf.len())` is out of range.
    pub fn write(&self, off: usize, buf: &[u8]) {
        assert!(
            off.checked_add(buf.len())
                .is_some_and(|end| end <= self.len),
            "host span write out of bounds"
        );
        // SAFETY: in bounds (checked above) of memory `new`'s caller keeps
        // mapped; `buf` is a distinct allocation.
        unsafe { ptr::copy_nonoverlapping(buf.as_ptr(), self.ptr.add(off), buf.len()) };
    }

    /// Copy `buf.len()` bytes out from byte offset `off`.
    ///
    /// # Panics
    /// If `[off, off + buf.len())` is out of range.
    pub fn read(&self, off: usize, buf: &mut [u8]) {
        assert!(
            off.checked_add(buf.len())
                .is_some_and(|end| end <= self.len),
            "host span read out of bounds"
        );
        // SAFETY: as in `write`.
        unsafe { ptr::copy_nonoverlapping(self.ptr.add(off), buf.as_mut_ptr(), buf.len()) };
    }
}

impl std::fmt::Debug for HostSpan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostSpan")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish()
    }
}

impl Drop for Region {
    #[cfg(any(unix, nixvm_linux))]
    fn drop(&mut self) {
        // SAFETY: `map` is the exact base/len of the owned mapping,
        // unmapped exactly once here.
        unsafe { sys::unmap(self.map.0, self.map.1) };
    }

    #[cfg(not(any(unix, nixvm_linux)))]
    fn drop(&mut self) {
        use std::alloc::{self, Layout};
        let layout = Layout::from_size_align(self.len, HOST_PAGE).expect("region layout");
        // SAFETY: `ptr` was returned by `alloc_zeroed` with exactly `layout` and
        // is freed exactly once (here, on drop).
        unsafe { alloc::dealloc(self.ptr, layout) };
    }
}

impl std::fmt::Debug for Region {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Region")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_is_aligned_zeroed_and_rounded() {
        let r = Region::new(100);
        assert_eq!(r.len(), HOST_PAGE, "rounded up to a whole host page");
        assert_eq!(r.as_ptr() as usize % HOST_PAGE, 0, "16 KiB-aligned");
        let mut buf = [0xffu8; 8];
        r.read(0, &mut buf);
        assert_eq!(buf, [0u8; 8], "zero-filled");
    }

    #[test]
    fn write_read_roundtrip_and_fill() {
        let r = Region::new(HOST_PAGE);
        r.write(16, &[1, 2, 3, 4]);
        let mut buf = [0u8; 4];
        r.read(16, &mut buf);
        assert_eq!(buf, [1, 2, 3, 4]);
        r.fill(16, 2, 0);
        r.read(16, &mut buf);
        assert_eq!(buf, [0, 0, 3, 4]);
    }

    #[test]
    fn copy_from_duplicates_bytes() {
        let a = Region::new(HOST_PAGE);
        a.write(0, &[9, 8, 7]);
        let b = Region::new(HOST_PAGE);
        b.copy_from(&a, 0, HOST_PAGE);
        let mut buf = [0u8; 3];
        b.read(0, &mut buf);
        assert_eq!(buf, [9, 8, 7]);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn write_past_end_panics() {
        let r = Region::new(HOST_PAGE);
        r.write(HOST_PAGE - 2, &[1, 2, 3, 4]);
    }
}
