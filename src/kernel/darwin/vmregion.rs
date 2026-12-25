//! A task's memory through its port: `mach_vm_region` and
//! `mach_vm_region_recurse` (what is mapped where), `mach_vm_read`,
//! `mach_vm_read_overwrite` and `mach_vm_write` (its bytes),
//! `mach_vm_protect`, and how much of it is resident.
//!
//! These work on a [`GuestMemory`] — the caller's own or another task's,
//! which [`super::task`] decides and checks — and keep to what the pages
//! allow: a read needs them readable, a write writable (a debugger makes
//! code writable with `mach_vm_protect` first, as on XNU), and what a
//! read-only file mapping forbids stays forbidden.
//!
//! A region is a run of pages with one protection, sharing and backing
//! ([`GuestMemory::regions`]). There are no submaps here: a recursing walk
//! finds every region at depth 0. `vm_region_submap_info_64` is told as far
//! as its second revision; `VM_REGION_BASIC_INFO_64`, `VM_REGION_BASIC_INFO`,
//! `VM_REGION_EXTENDED_INFO` and `VM_REGION_TOP_INFO` are the flavours of
//! `mach_vm_region`.

use std::sync::Arc;

use super::ipc::{Charge, Kmsg};
use super::mig::{Reply, arg, arg64};
use super::task::{
    KERN_INVALID_ADDRESS, KERN_INVALID_ARGUMENT, KERN_NO_SPACE, KERN_PROTECTION_FAILURE,
};
use crate::abi::errno::Errno;
use crate::limits::Quota;
use crate::vcpu::filemap::Region;
use crate::vcpu::mem::PAGE_SIZE;
use crate::vcpu::{GuestMemory, Prot};

/// The most one `mach_vm_read` hands over (as much as a message's
/// out-of-line data may be).
const MAX_READ: u64 = 256 << 20;
/// `KERN_RESOURCE_SHORTAGE`.
const KERN_RESOURCE_SHORTAGE: i32 = 6;
/// The most pages looked at to count the resident ones of a task, or of
/// one region: past that the count stops (and is short).
const RESIDENT_WALK: u64 = 1 << 20;
const REGION_WALK: u64 = 1 << 16;

/// `SM_COW`, `SM_PRIVATE`, `SM_EMPTY`, `SM_SHARED`.
const SM_COW: u32 = 1;
const SM_PRIVATE: u32 = 2;
const SM_EMPTY: u32 = 3;
const SM_SHARED: u32 = 4;

/// Why `[addr, addr + len)` can't be used: a page of it isn't mapped, or
/// its protection is in the way.
fn why(m: &GuestMemory, addr: u64, len: u64) -> i32 {
    let mut p = addr - addr % PAGE_SIZE;
    while p < addr.saturating_add(len) {
        if m.page_prot(p).is_none() {
            return KERN_INVALID_ADDRESS;
        }
        p += PAGE_SIZE;
    }
    KERN_PROTECTION_FAILURE
}

/// `mach_vm_read(address, size)`.
pub(super) fn read(m: &GuestMemory, addr: u64, size: u64) -> Result<Vec<u8>, i32> {
    if size > MAX_READ {
        return Err(KERN_NO_SPACE);
    }
    if addr.checked_add(size).is_none() {
        return Err(KERN_INVALID_ADDRESS);
    }
    m.read_vec(addr, size as usize)
        .map_err(|_| why(m, addr, size))
}

/// [`read`], the bytes held of the VM's memory limit (`quota`) before they
/// are taken: `KERN_RESOURCE_SHORTAGE` if it hasn't them. The charge is
/// the caller's to keep for as long as it holds the bytes.
pub(super) fn read_charged(
    m: &GuestMemory,
    addr: u64,
    size: u64,
    quota: &Arc<Quota>,
) -> Result<(Vec<u8>, Charge), i32> {
    if size > MAX_READ {
        return Err(KERN_NO_SPACE);
    }
    let charge = Charge::take(quota, size).ok_or(KERN_RESOURCE_SHORTAGE)?;
    Ok((read(m, addr, size)?, charge))
}

/// What every page of `[addr, addr + len)` allows (`VM_PROT_*`), if all of
/// it is mapped.
pub(super) fn protection(m: &GuestMemory, addr: u64, len: u64) -> Result<u32, i32> {
    let end = addr.checked_add(len).ok_or(KERN_INVALID_ADDRESS)?;
    let regions = m.regions();
    let (mut at, mut prot) = (addr, 7);
    while at < end {
        let r = regions
            .iter()
            .find(|r| r.start <= at && at < r.end)
            .ok_or(KERN_INVALID_ADDRESS)?;
        prot &= u32::from(r.prot.0);
        at = r.end;
    }
    Ok(prot)
}

/// `mach_vm_write(address, data)`: its `kern_return_t`.
pub(super) fn write(m: &mut GuestMemory, addr: u64, data: &[u8]) -> i32 {
    let len = data.len() as u64;
    if addr.checked_add(len).is_none() {
        return KERN_INVALID_ADDRESS;
    }
    if len != 0 && m.write_forbidden(addr - addr % PAGE_SIZE, len + addr % PAGE_SIZE) {
        return KERN_PROTECTION_FAILURE;
    }
    match m.write(addr, data) {
        Ok(()) => 0,
        Err(_) => why(m, addr, len),
    }
}

/// `madvise`'s `MADV_ZERO`.
pub(super) const MADV_ZERO: u32 = 11;

/// `madvise(addr, len, MADV_ZERO)`: the pages covering the range (the
/// task's pages, `page` bytes each) read zeros from now on. Only memory of
/// the task's own that it may write can be zeroed this way, as on XNU: a
/// hole is `EINVAL`, a page it may not write `EPERM`, a file's or shared
/// memory `ENOTSUP` (the caller clears those itself).
pub(super) fn zero(m: &mut GuestMemory, addr: u64, len: u64, page: u64) -> Result<(), Errno> {
    let start = addr - addr % page;
    let end = addr
        .checked_add(len)
        .and_then(|e| e.checked_next_multiple_of(page))
        .ok_or(Errno::EINVAL)?;
    let regions = m.regions();
    let mut at = start;
    while at < end {
        let r = regions
            .iter()
            .find(|r| r.start <= at && at < r.end)
            .ok_or(Errno::EINVAL)?;
        if r.prot.0 & 2 == 0 {
            return Err(Errno::EPERM);
        }
        if r.shared || !r.name.is_empty() || r.ino != 0 {
            return Err(Errno::EOPNOTSUPP);
        }
        at = r.end;
    }
    // (A program image's pages are the kernel's copy of a file's.)
    let mut p = start;
    while p < end {
        if m.is_file_backed(p) {
            return Err(Errno::EOPNOTSUPP);
        }
        p += PAGE_SIZE;
    }
    m.discard(start, end - start).map_err(|_| Errno::EINVAL)
}

/// `mach_vm_protect(address, size, FALSE, protection)`: its
/// `kern_return_t`.
pub(super) fn protect(m: &mut GuestMemory, addr: u64, size: u64, prot: u32) -> i32 {
    if size == 0 {
        return 0;
    }
    let Some(end) = addr.checked_add(size) else {
        return KERN_INVALID_ADDRESS;
    };
    let start = addr - addr % PAGE_SIZE;
    let len = (end - start).div_ceil(PAGE_SIZE) * PAGE_SIZE;
    let mut p = start;
    while p < start + len {
        if m.page_prot(p).is_none() {
            return KERN_INVALID_ADDRESS;
        }
        p += PAGE_SIZE;
    }
    // (VM_PROT_COPY, a debugger's "my own copy of this code", is what a
    // private mapping is already.)
    if prot & 2 != 0 && m.write_forbidden(start, len) {
        return KERN_PROTECTION_FAILURE;
    }
    match m.protect(start, len, Prot((prot & 7) as u8)) {
        Ok(()) => 0,
        Err(_) => KERN_PROTECTION_FAILURE,
    }
}

/// How many bytes of the task are resident: the pages of its accessible
/// mappings that have a frame. (Reservations nothing may touch have none.)
pub(super) fn resident_bytes(m: &GuestMemory) -> u64 {
    let mut left = RESIDENT_WALK;
    let mut pages = 0;
    for r in m.regions() {
        if r.prot.0 & 7 == 0 {
            continue;
        }
        pages += resident_pages(m, &r, &mut left);
        if left == 0 {
            break;
        }
    }
    pages * PAGE_SIZE
}

/// The resident pages of `r`, looking at no more than `left` pages.
fn resident_pages(m: &GuestMemory, r: &Region, left: &mut u64) -> u64 {
    let mut n = 0;
    let mut p = r.start;
    while p < r.end && *left > 0 {
        n += u64::from(m.is_resident(p));
        p += PAGE_SIZE;
        *left -= 1;
    }
    n
}

/// Where the task's dynamic linker keeps its `dyld_all_image_infos`, and
/// how large it is: the `__all_image_info` section of the `MH_DYLINKER`
/// image mapped in the task. XNU notes it when it loads `dyld`; here the
/// loader doesn't tell the kernel where it put `dyld`, so its header is
/// looked for where mappings begin (it is the second image, right above
/// the program). `None` for a program that runs without one.
pub(super) fn dyld_all_image_info(m: &GuestMemory) -> Option<(u64, u64)> {
    /// `MH_MAGIC_64`, `MH_DYLINKER`, `LC_SEGMENT_64`; how large a
    /// `mach_header_64`, a `segment_command_64` and a `section_64` are.
    const MAGIC: u32 = 0xfeed_facf;
    const DYLINKER: u32 = 7;
    const SEGMENT: u32 = 0x19;
    const HEADER: usize = 32;
    const SEG: usize = 72;
    const SECT: usize = 80;
    /// The most mappings looked at, and load-command bytes read.
    const WALK: usize = 4096;
    const COMMANDS: usize = 1 << 16;
    let u32_at = |b: &[u8], o: usize| {
        b.get(o..o + 4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
    };
    let u64_at = |b: &[u8], o: usize| {
        b.get(o..o + 8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
    };
    for r in m.regions().iter().take(WALK) {
        if r.prot.0 & 1 == 0 {
            continue;
        }
        let Ok(h) = m.read_vec(r.start, HEADER) else {
            continue;
        };
        if u32_at(&h, 0) != Some(MAGIC) || u32_at(&h, 12) != Some(DYLINKER) {
            continue;
        }
        let (ncmds, size) = (u32_at(&h, 16)?, u32_at(&h, 20)? as usize);
        let cmds = m
            .read_vec(r.start + HEADER as u64, size.min(COMMANDS))
            .ok()?;
        let (mut at, mut text, mut found) = (0usize, None, None);
        for _ in 0..ncmds {
            let (cmd, len) = (u32_at(&cmds, at)?, u32_at(&cmds, at + 4)? as usize);
            let lc = cmds.get(at..at.checked_add(len.max(8))?)?;
            if cmd == SEGMENT && len >= SEG {
                if lc[8..24].starts_with(b"__TEXT\0") {
                    text = u64_at(lc, 24);
                }
                for s in 0..u32_at(lc, 64)? as usize {
                    let sect = lc.get(SEG + SECT * s..SEG + SECT * (s + 1))?;
                    if sect[..16] == *b"__all_image_info" {
                        found = Some((u64_at(sect, 32)?, u64_at(sect, 40)?));
                    }
                }
            }
            at += len.max(8);
        }
        let (addr, size) = found?;
        // (Slid as its `__TEXT`, where the header is, was.)
        return Some((addr.wrapping_add(r.start.wrapping_sub(text?)), size));
    }
    None
}

/// `VM_PAGE_QUERY_PAGE_PRESENT`, `_DIRTY`.
const PAGE_PRESENT: u32 = 1;
const PAGE_DIRTY: u32 = 8;
/// The most address space one `mach_vm_page_range_query` looks at.
const PAGE_QUERY: u64 = 1 << 30;

/// `mach_vm_page_range_query(address, size)`: for each of the task's pages
/// (`page` bytes) in the range, at most `max` of them, whether it is
/// resident, and dirty: memory of the task's own that has a frame was
/// touched; a file's page is the file's. A page nothing is mapped at is 0.
pub(super) fn page_dispositions(
    m: &GuestMemory,
    addr: u64,
    size: u64,
    max: u64,
    page: u64,
) -> Result<Vec<u32>, i32> {
    let start = addr - addr % page;
    let end = addr
        .checked_add(size.min(PAGE_QUERY))
        .and_then(|e| e.checked_next_multiple_of(page))
        .ok_or(KERN_INVALID_ARGUMENT)?;
    let n = ((end - start) / page).min(max);
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n {
        let base = start + i * page;
        let mut d = 0;
        let mut p = base;
        while p < base + page {
            if m.is_resident(p) {
                d |= PAGE_PRESENT;
                if !m.is_file_backed(p) && m.file_map_at(p).is_none() {
                    d |= PAGE_DIRTY;
                }
            }
            p += PAGE_SIZE;
        }
        out.push(d);
    }
    Ok(out)
}

/// The region at `addr`, or the first after it.
fn region_at(regions: &[Region], addr: u64) -> Option<&Region> {
    regions
        .iter()
        .filter(|r| r.end > addr)
        .min_by_key(|r| r.start)
}

fn share_mode(r: &Region, resident: u64) -> u32 {
    match (r.shared, r.name.is_empty()) {
        (true, _) => SM_SHARED,
        (false, true) if resident == 0 => SM_EMPTY,
        (false, true) => SM_PRIVATE,
        (false, false) => SM_COW,
    }
}

/// `mach_vm_region(address, flavor, count)` and
/// `mach_vm_region_recurse(address, depth, count)` on `m`: the reply.
pub(super) fn region(m: &GuestMemory, recurse: bool, req: &Kmsg, arch: crate::abi::Arch) -> Reply {
    let id = req.id;
    let regions = m.regions();
    let Some(r) = region_at(&regions, arg64(req, 0)) else {
        return Reply::err(id, KERN_INVALID_ADDRESS);
    };
    let page = crate::darwin::load::page_size(arch);
    let mut left = REGION_WALK;
    let touched = if r.prot.0 & 7 == 0 {
        0
    } else {
        resident_pages(m, r, &mut left)
    };
    // (In the task's pages, which may be larger than the kernel's.)
    let resident = (touched * PAGE_SIZE).div_ceil(page) as u32;
    let prot = u32::from(r.prot.0 & 7);
    // VM_INHERIT_SHARE 0, VM_INHERIT_COPY 1.
    let inherit = u32::from(!r.shared);
    let mode = share_mode(r, touched);
    let split = |v: u64| [v as u32, (v >> 32) as u32];
    let count = arg(req, 3) as usize;
    if recurse {
        // vm_region_submap_info_64: protection, max_protection,
        // inheritance, offset, user_tag, pages_resident,
        // pages_shared_now_private, pages_swapped_out, pages_dirtied,
        // ref_count, shadow_depth (16 bits), external_pager and share_mode
        // (8 each), is_submap, behavior, object_id, user_wired_count;
        // then pages_reusable (revision 1) and object_id_full (2).
        // A caller with room for less than its first form gets
        // vm_region_submap_short_info_64: the same without the page counts.
        const V0: usize = 16;
        const SHORT: usize = 12;
        if count < SHORT {
            return Reply::err(id, KERN_INVALID_ARGUMENT);
        }
        let mut w = vec![prot, 7, inherit];
        w.extend(split(r.offset));
        w.push(0);
        if count >= V0 {
            w.extend([resident, 0, 0, 0]);
        }
        w.push(1);
        w.push(u32::from(!r.name.is_empty()) << 16 | mode << 24);
        w.extend([0, 0, 0, 0, 0, 0, 0]);
        w.truncate(
            [19, 17, V0, SHORT]
                .into_iter()
                .find(|&n| n <= count)
                .unwrap_or(SHORT),
        );
        let n = w.len() as u32;
        return Reply::ok(id)
            .u64(r.start)
            .u64(r.end - r.start)
            .u32(0)
            .ints(&w, n);
    }
    let w: Vec<u32> = match arg(req, 2) {
        // VM_REGION_BASIC_INFO_64: protection, max_protection, inheritance,
        // shared, reserved, offset, behavior, user_wired_count.
        9 if count >= 9 => {
            let mut w = vec![prot, 7, inherit, u32::from(r.shared), 0];
            w.extend(split(r.offset));
            w.extend([0, 0]);
            w
        }
        // VM_REGION_BASIC_INFO: the same with a 32-bit offset.
        10 if count >= 8 => vec![
            prot,
            7,
            inherit,
            u32::from(r.shared),
            0,
            r.offset as u32,
            0,
            0,
        ],
        // VM_REGION_EXTENDED_INFO: protection, user_tag, pages_resident,
        // pages_shared_now_private, pages_swapped_out, pages_dirtied,
        // ref_count, shadow_depth with external_pager and share_mode,
        // pages_reusable.
        13 if count >= 9 => vec![
            prot,
            0,
            resident,
            0,
            0,
            0,
            1,
            u32::from(!r.name.is_empty()) << 16 | mode << 24,
            0,
        ],
        // VM_REGION_TOP_INFO: obj_id, ref_count, private and shared pages
        // resident, share_mode.
        12 if count >= 5 => {
            let (private, shared) = if r.shared {
                (0, resident)
            } else {
                (resident, 0)
            };
            vec![0, 1, private, shared, mode]
        }
        _ => return Reply::err(id, KERN_INVALID_ARGUMENT),
    };
    let n = w.len() as u32;
    // (The object's name port: always null, as on XNU.)
    Reply {
        out: Reply::ok(id)
            .u64(r.start)
            .u64(r.end - r.start)
            .ints(&w, n)
            .out,
        ..Reply::ports(id, vec![None])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1_0000;

    fn memory() -> GuestMemory {
        let mut m = GuestMemory::new(BASE, 64 * PAGE_SIZE);
        m.map(BASE, 2 * PAGE_SIZE, Prot::rw()).unwrap();
        m.map(BASE + 4 * PAGE_SIZE, PAGE_SIZE, Prot::READ).unwrap();
        m.map(BASE + 8 * PAGE_SIZE, 4 * PAGE_SIZE, Prot::NONE)
            .unwrap();
        m
    }

    fn request(id: i32, words: &[u32]) -> Kmsg {
        let mut data = vec![0u8; 8];
        for w in words {
            data.extend_from_slice(&w.to_le_bytes());
        }
        Kmsg::new(id, data, 0)
    }

    fn u32s(b: &[u8]) -> Vec<u32> {
        let (chunks, _) = b.as_chunks::<4>();
        chunks.iter().map(|c| u32::from_le_bytes(*c)).collect()
    }

    #[test]
    fn bytes_are_read_and_written_as_far_as_the_pages_allow() {
        let mut m = memory();
        assert_eq!(write(&mut m, BASE + 8, b"hello"), 0);
        assert_eq!(read(&m, BASE + 8, 5).unwrap(), b"hello");
        // Across a hole, or past the end: no such address.
        assert_eq!(
            read(&m, BASE + PAGE_SIZE, 2 * PAGE_SIZE),
            Err(KERN_INVALID_ADDRESS)
        );
        assert_eq!(read(&m, u64::MAX - 2, 8), Err(KERN_INVALID_ADDRESS));
        // Mapped but not for that: protection.
        let ro = BASE + 4 * PAGE_SIZE;
        assert_eq!(read(&m, ro, 4).unwrap(), [0; 4]);
        assert_eq!(write(&mut m, ro, b"x"), KERN_PROTECTION_FAILURE);
        assert_eq!(
            read(&m, BASE + 8 * PAGE_SIZE, 1),
            Err(KERN_PROTECTION_FAILURE)
        );
        assert_eq!(read(&m, BASE, MAX_READ + 1), Err(KERN_NO_SPACE));
        // Charged before it is taken: past the memory limit, nothing is.
        let quota = Quota::new(4);
        let (got, charge) = read_charged(&m, BASE + 8, 4, &quota).unwrap();
        assert_eq!((&got[..], quota.used()), (&b"hell"[..], 4));
        let short = read_charged(&m, BASE + 8, 1, &quota).map(|(v, _)| v);
        assert_eq!(short, Err(KERN_RESOURCE_SHORTAGE));
        drop(charge);
        assert_eq!(quota.used(), 0);
        assert_eq!(protection(&m, BASE, 2 * PAGE_SIZE), Ok(3));
        assert_eq!(protection(&m, ro, 1), Ok(1));
        assert_eq!(
            protection(&m, BASE, 3 * PAGE_SIZE),
            Err(KERN_INVALID_ADDRESS)
        );
        // A debugger makes the page writable, writes, and puts it back.
        assert_eq!(protect(&mut m, ro, 1, 3), 0);
        assert_eq!(write(&mut m, ro + 1, b"x"), 0);
        assert_eq!(protect(&mut m, ro, 1, 1), 0);
        assert_eq!(read(&m, ro, 2).unwrap(), [0, b'x']);
        assert_eq!(write(&mut m, ro, b"y"), KERN_PROTECTION_FAILURE);
        assert_eq!(
            protect(&mut m, BASE + 2 * PAGE_SIZE, 1, 3),
            KERN_INVALID_ADDRESS
        );
    }

    #[test]
    fn zeroing_is_for_memory_of_its_own_the_task_may_write() {
        let mut m = memory();
        m.write(BASE + 8, b"dirt").unwrap();
        m.write(BASE + PAGE_SIZE, b"more").unwrap();
        // The whole of the task's page the range touches, and no more.
        assert_eq!(zero(&mut m, BASE + 16, 8, PAGE_SIZE), Ok(()));
        assert_eq!(m.read_vec(BASE + 8, 4).unwrap(), [0; 4]);
        assert_eq!(m.read_vec(BASE + PAGE_SIZE, 4).unwrap(), b"more");
        assert_eq!(zero(&mut m, BASE, 2 * PAGE_SIZE, PAGE_SIZE), Ok(()));
        assert_eq!(m.read_vec(BASE + PAGE_SIZE, 4).unwrap(), [0; 4]);
        m.write(BASE + PAGE_SIZE, b"again").unwrap();
        // A hole, a page it may not write, a length that wraps.
        assert_eq!(
            zero(&mut m, BASE, 3 * PAGE_SIZE, PAGE_SIZE),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            zero(&mut m, BASE + 4 * PAGE_SIZE, 1, PAGE_SIZE),
            Err(Errno::EPERM)
        );
        assert_eq!(zero(&mut m, BASE, u64::MAX, PAGE_SIZE), Err(Errno::EINVAL));
        assert_eq!(m.read_vec(BASE + PAGE_SIZE, 5).unwrap(), b"again");
        // Shared memory isn't the task's own to drop.
        m.map_shared_anon(BASE + 16 * PAGE_SIZE, PAGE_SIZE, Prot::rw())
            .unwrap();
        assert_eq!(
            zero(&mut m, BASE + 16 * PAGE_SIZE, PAGE_SIZE, PAGE_SIZE),
            Err(Errno::EOPNOTSUPP)
        );
    }

    #[test]
    fn only_touched_pages_of_accessible_mappings_are_resident() {
        let mut m = memory();
        assert_eq!(resident_bytes(&m), 0);
        m.write(BASE + PAGE_SIZE, b"x").unwrap();
        assert_eq!(resident_bytes(&m), PAGE_SIZE);
    }

    #[test]
    fn pages_are_told_resident_and_dirty_one_by_one() {
        let mut m = memory();
        m.write(BASE + PAGE_SIZE, b"x").unwrap();
        // Two of the kernel's pages to one of the task's: the second task
        // page of the range is a hole.
        let d = page_dispositions(&m, BASE, 4 * PAGE_SIZE, 8, 2 * PAGE_SIZE).unwrap();
        assert_eq!(d, [PAGE_PRESENT | PAGE_DIRTY, 0]);
        let d = page_dispositions(&m, BASE + 1, 2 * PAGE_SIZE, 8, PAGE_SIZE).unwrap();
        assert_eq!(d, [0, PAGE_PRESENT | PAGE_DIRTY, 0]);
        // No more than the caller has room for.
        assert_eq!(
            page_dispositions(&m, BASE, 1 << 40, 2, PAGE_SIZE)
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            page_dispositions(&m, u64::MAX - 1, 16, 8, PAGE_SIZE),
            Err(KERN_INVALID_ARGUMENT)
        );
    }

    #[test]
    fn regions_are_found_at_or_after_an_address_and_told_by_flavour() {
        let mut m = memory();
        m.write(BASE, b"x").unwrap();
        let arch = crate::abi::Arch::Aarch64;
        // mach_vm_region(BASE + 3 pages, VM_REGION_BASIC_INFO_64, 9): the
        // read-only page after the hole.
        let at = BASE + 3 * PAGE_SIZE;
        let req = request(4816, &[at as u32, (at >> 32) as u32, 9, 9]);
        let r = region(&m, false, &req, arch);
        assert_eq!(r.ret, 0);
        assert!(matches!(r.ports.as_deref(), Some([_])), "the object name");
        let w = u32s(&r.out);
        let ro = BASE + 4 * PAGE_SIZE;
        assert_eq!(&w[..5], &[ro as u32, 0, PAGE_SIZE as u32, 0, 9]);
        assert_eq!(&w[5..9], &[1, 7, 1, 0], "read-only, private");
        // A count too small for the flavour, a flavour that isn't one, an
        // address past everything.
        let short = request(4816, &[at as u32, 0, 9, 8]);
        assert_eq!(region(&m, false, &short, arch).ret, KERN_INVALID_ARGUMENT);
        let odd = request(4816, &[at as u32, 0, 77, 64]);
        assert_eq!(region(&m, false, &odd, arch).ret, KERN_INVALID_ARGUMENT);
        let past = request(4816, &[0, 1, 9, 9]);
        assert_eq!(region(&m, false, &past, arch).ret, KERN_INVALID_ADDRESS);

        // mach_vm_region_recurse(BASE, depth 5, 19): the first mapping, at
        // depth 0, one page of it resident (some of one 16K page).
        let req = request(4815, &[BASE as u32, 0, 5, 19]);
        let r = region(&m, true, &req, arch);
        assert!(r.ports.is_none());
        let w = u32s(&r.out);
        assert_eq!(&w[..6], &[BASE as u32, 0, 2 * PAGE_SIZE as u32, 0, 0, 19]);
        assert_eq!(&w[6..9], &[3, 7, 1]);
        assert_eq!(w.len(), 6 + 19);
        assert_eq!(w[6 + 11] >> 24, SM_PRIVATE, "share mode");
        // An older caller gets the revision it has room for.
        let old = request(4815, &[BASE as u32, 0, 0, 16]);
        assert_eq!(u32s(&region(&m, true, &old, arch).out)[5], 16);
        // The short form: no page counts, the share mode four words on.
        let short = request(4815, &[BASE as u32, 0, 0, 12]);
        let w = u32s(&region(&m, true, &short, arch).out);
        assert_eq!((w[5], w.len()), (12, 6 + 12));
        assert_eq!((w[6], w[6 + 7] >> 24), (3, SM_PRIVATE));
        let tiny = request(4815, &[BASE as u32, 0, 0, 11]);
        assert_eq!(region(&m, true, &tiny, arch).ret, KERN_INVALID_ARGUMENT);
        // The reservation nothing may touch: empty.
        let none = BASE + 8 * PAGE_SIZE;
        let req = request(4815, &[none as u32, 0, 0, 19]);
        let w = u32s(&region(&m, true, &req, arch).out);
        assert_eq!((w[6], w[6 + 11] >> 24), (0, SM_EMPTY));
    }
}
