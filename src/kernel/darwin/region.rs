//! The shared region: the dyld shared cache, as XNU's `vm_shared_region`.
//!
//! The first Darwin process's dyld finds no shared region
//! (`shared_region_check_np` fails), opens the cache's files and asks the
//! kernel to map them (`shared_region_map_and_slide_2_np`): their read-only
//! and executable mappings straight from the files, their data mappings
//! *slid* — every pointer chain in their pages rebased, authenticated
//! pointers signed with the shared region's keys ([`crate::darwin::cache`]).
//! nixvm keeps what that made in [`SharedRegion`], and every later Darwin
//! process of the same user maps the same thing at its first
//! `shared_region_check_np`: the read-only pages are the page cache's, the
//! slid ones one object's for all of them (each process's writes to them
//! copy-on-write). A region is its user's alone — what one user's dyld
//! maps never runs in another user's processes — holds nothing writable
//! and executable at once, no code from a process's memory, and no more
//! than [`MAX_BYTES`] of it and [`MAX_SLIDE_INFO`] of slide info, charged
//! to the VM's memory limit.
//!
//! Slid pages are made as they are first touched — by the task or by the
//! kernel reading through the mapping — not when the cache is mapped: a
//! macOS 26 cache slides over half a gigabyte, of which a program touches a
//! few hundred pages. Signing is by the algorithm of the CPU the tasks run on
//! ([`crate::vcpu::pac_sign`]); the cache is slid at 0 (nixvm gives no ASLR).

use std::sync::Arc;

use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::errno::Errno;
use crate::darwin::cache::{AuthPointer, SlideInfo};
use crate::fs::PageSource;
use crate::kernel::Fd;
use crate::vcpu::filemap::{FileMap, FileObj};
use crate::vcpu::mem::PAGE_SIZE;
use crate::vcpu::{GuestMemory, PacCpu, PacKey, PauthKeys, Prot, Vcpu};

/// The most files and mappings one `shared_region_map_and_slide_2_np` may
/// name (XNU's `SFM_MAX`-like bounds; a macOS 26 cache has 82 files).
const MAX_FILES: u64 = 256;
const MAX_MAPPINGS: u64 = 1024;
/// `VM_PROT_READ|WRITE|EXECUTE`: the protection bits of a mapping's
/// `max_prot`/`init_prot` (the others say how to map it).
const PROT_MASK: u64 = 7;

/// The most bytes of a process's own memory (dyld's dynamic config data,
/// `fd` -1) one region keeps, and of slide info read from its files: what
/// a region holds besides pages, charged to the VM's memory limit.
const MAX_BYTES: u64 = 16 << 20;
const MAX_SLIDE_INFO: u64 = 64 << 20;
/// The most users with a region of each kind.
const MAX_OWNERS: usize = 64;

/// Whose a region is: a user, by its ID as the VM sees it (a user
/// namespace's root is its creator). A region is made by its owner's first
/// process to map one and mapped by its owner's processes alone, so that
/// no process's mappings run in another user's.
type Owner = u32;

/// The regions of one kind, by owner.
#[derive(Default)]
pub(in crate::kernel) struct SharedRegion {
    owners: std::sync::Mutex<std::collections::HashMap<Owner, Arc<Region>>>,
}

/// The cache, as mapped: what each of its owner's Darwin processes maps at
/// the same place.
struct Region {
    /// Where the cache's header is: what `shared_region_check_np` answers.
    base: u64,
    maps: Vec<RegionMap>,
    /// The VM's memory limit, held for what the region keeps.
    _charge: super::ipc::Charge,
}

/// One mapping of the region.
struct RegionMap {
    addr: u64,
    len: u64,
    prot: Prot,
    backing: Backing,
}

enum Backing {
    /// Pages of an object (a cache file's page cache, or a slid mapping's).
    Pages {
        obj: Arc<FileObj>,
        pgoff: u64,
        name: Arc<str>,
        dev: u64,
        ino: u64,
    },
    /// Bytes the first process gave (dyld's dynamic config data).
    Bytes(Arc<Vec<u8>>),
}

/// A `shared_file_mapping_slide_np`.
#[derive(Debug, Clone, Copy, Default)]
struct Mapping {
    address: u64,
    size: u64,
    file_offset: u64,
    slide_size: u64,
    slide_start: u64,
    init_prot: u64,
}

/// A slid mapping's pages: the file's, rebased as they're read.
struct SlidSource {
    /// The cache file.
    file: Arc<dyn PageSource>,
    /// Where the mapping starts in it.
    file_off: u64,
    /// How long the mapping is.
    len: u64,
    info: SlideInfo,
    /// Where the mapping is in every process.
    addr: u64,
    /// The CPU and keys its authenticated pointers are signed with: those
    /// of the tasks that map it (`None`: not signed, for tasks without
    /// pointer authentication).
    keys: Option<(PacCpu, PauthKeys)>,
}

impl std::fmt::Debug for SlidSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlidSource")
            .field("addr", &format_args!("{:#x}", self.addr))
            .field("len", &self.len)
            .field("pages", &self.info.pages())
            .finish_non_exhaustive()
    }
}

impl PageSource for SlidSource {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
        if off >= self.len {
            return Ok(0);
        }
        let n = (self.len - off).min(buf.len() as u64);
        // Whole slide pages: a chain runs across its page.
        let ps = self.info.page_size();
        let start = off - off % ps;
        let end = (off + n).div_ceil(ps) * ps;
        let mut span = vec![0u8; (end - start) as usize];
        let mut got = 0;
        while got < span.len() {
            match self
                .file
                .read_at(self.file_off + start + got as u64, &mut span[got..])?
            {
                0 => break,
                k => got += k,
            }
        }
        let mut auth: Vec<(usize, AuthPointer)> = Vec::new();
        let mut page_auth = Vec::new();
        for (k, page) in span.chunks_mut(ps as usize).enumerate() {
            let index = ((start / ps) as usize) + k;
            if index >= self.info.pages() || page.len() != ps as usize {
                break;
            }
            let at = self.addr + start + k as u64 * ps;
            page_auth.clear();
            self.info
                .slide_page(index, page, at, 0, &mut page_auth)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            let base = k * ps as usize;
            auth.extend(page_auth.iter().map(|p| (base, *p)));
        }
        if let Some((cpu, keys)) = self.keys {
            for key in [PacKey::Ia, PacKey::Ib, PacKey::Da, PacKey::Db] {
                let these: Vec<_> = auth.iter().filter(|(_, p)| p.key == key).collect();
                if these.is_empty() {
                    continue;
                }
                let pairs: Vec<(u64, u64)> =
                    these.iter().map(|(_, p)| (p.value, p.modifier)).collect();
                let signed =
                    crate::vcpu::pac_sign(cpu, keys, key, &pairs).map_err(std::io::Error::other)?;
                for ((base, p), v) in these.iter().zip(signed) {
                    let at = base + p.offset;
                    span[at..at + 8].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        let from = (off - start) as usize;
        buf[..n as usize].copy_from_slice(&span[from..from + n as usize]);
        Ok(n as usize)
    }
}

/// Which of the VM's two shared regions a task uses: XNU keeps an arm64e
/// process's region (its authenticated pointers signed with the region's
/// keys) apart from an arm64 one's (the same pointers unsigned — such a
/// task's `blraa` doesn't authenticate, `EnIA` being off), by CPU subtype.
const SIGNED: usize = 1;
const PLAIN: usize = 0;

/// The region `vcpu`'s task belongs in.
fn region_kind(vcpu: &dyn Vcpu) -> usize {
    if vcpu.pauth_keys().is_some_and(|k| !k.rop_only) {
        SIGNED
    } else {
        PLAIN
    }
}

impl Kernel {
    /// `shared_region_check_np(uint64_t *start)`: where the shared region's
    /// cache is, mapping it into this process first if it isn't yet (XNU
    /// maps it at exec). `EINVAL` before any process mapped one.
    pub(super) fn darwin_shared_region_check(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        // -1 (`DYLD_VM_END_MWL`): dyld is done with `map_with_linking_np`.
        if a[0] == u64::MAX {
            return Call::done(0, Post::Bsd);
        }
        let Some(region) = self.darwin_region_of(cx, region_kind(vcpu)) else {
            return Call::fail(Errno::EINVAL);
        };
        // (NULL: dyld letting go of a region it won't use.)
        if a[0] == 0 {
            return Call::done(0, Post::Bsd);
        }
        if let Err(e) = self.darwin_region_enter(cx, &region, mem) {
            return Call::fail(e);
        }
        if mem.write_u64(a[0], region.base).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(0, Post::Bsd)
    }

    /// `shared_region_map_and_slide_2_np(files_count, files, mappings_count,
    /// mappings)`: map the cache's files as the shared region, and keep it
    /// for the processes after.
    pub(super) fn darwin_shared_region_map(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let kind = region_kind(vcpu);
        if let Some(region) = self.darwin_region_of(cx, kind) {
            // Another process was first: this one gets the same.
            return match self.darwin_region_enter(cx, &region, mem) {
                Ok(()) => Call::done(0, Post::Bsd),
                Err(e) => Call::fail(e),
            };
        }
        let (nfiles, nmaps) = (a[0] & 0xffff_ffff, a[2] & 0xffff_ffff);
        if nfiles == 0 || nfiles > MAX_FILES || nmaps == 0 || nmaps > MAX_MAPPINGS {
            return Call::fail(Errno::EINVAL);
        }
        let (Ok(files), Ok(maps)) = (
            mem.read_vec(a[1], nfiles as usize * 12),
            mem.read_vec(a[3], nmaps as usize * 48),
        ) else {
            return Call::fail(Errno::EFAULT);
        };
        let word = |b: &[u8], at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let half = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let mappings: Vec<Mapping> = maps
            .chunks(48)
            .map(|m| Mapping {
                address: word(m, 0),
                size: word(m, 8),
                file_offset: word(m, 16),
                slide_size: word(m, 24),
                slide_start: word(m, 32),
                init_prot: u64::from(half(m, 44)),
            })
            .collect();
        // The keys the slid pointers are signed with: the shared region's,
        // which an arm64e task has (`crate::darwin::process_keys`), by the
        // algorithm of the CPU the VM's tasks run on. An arm64 task, signing
        // return addresses only, takes them unsigned.
        let keys = match (kind == SIGNED, vcpu.pac_cpu()) {
            (true, Some(cpu)) => Some((cpu, crate::darwin::shared_region_keys())),
            _ => None,
        };
        let mut out = Vec::new();
        let (mut bytes, mut slide) = (0u64, 0u64);
        let mut next = 0usize;
        for f in files.chunks(12) {
            let fd = half(f, 0) as i32;
            let count = half(f, 4) as usize;
            let Some(these) = next
                .checked_add(count)
                .and_then(|end| mappings.get(next..end))
            else {
                return Call::fail(Errno::EINVAL);
            };
            next += count;
            let made = if fd < 0 {
                Self::darwin_region_bytes(these, &mut bytes, mem)
            } else {
                self.darwin_region_file(cx, fd, these, keys, &mut slide, mem)
            };
            match made {
                Ok(m) => out.extend(m),
                Err(e) => return Call::fail(e),
            }
        }
        let Some(base) = mappings.first().map(|m| m.address) else {
            return Call::fail(Errno::EINVAL);
        };
        // What the region keeps besides pages, and a word for each mapping.
        let held = bytes + slide + 64 * out.len() as u64;
        let Some(charge) = super::ipc::Charge::take(&self.memory_quota, held) else {
            return Call::fail(Errno::ENOMEM);
        };
        let made = Arc::new(Region {
            base,
            maps: out,
            _charge: charge,
        });
        let kinds = Arc::clone(
            self.darwin_region.lock().unwrap()[kind].get_or_insert_with(Default::default),
        );
        let owner = self.darwin_region_owner(cx);
        let region = {
            let mut owners = kinds.owners.lock().unwrap();
            if !owners.contains_key(&owner) && owners.len() >= MAX_OWNERS {
                return Call::fail(Errno::ENOMEM);
            }
            Arc::clone(owners.entry(owner).or_insert(made))
        };
        match self.darwin_region_enter(cx, &region, mem) {
            Ok(()) => Call::done(0, Post::Bsd),
            Err(e) => Call::fail(e),
        }
    }

    /// Whose region the caller's is.
    fn darwin_region_owner(&self, cx: &ServiceCtx) -> Owner {
        let users = self.users.lock().unwrap();
        users.kernel_id(
            cx.cur.ns.user,
            crate::kernel::userns::IdKind::Uid,
            cx.cur.creds.euid,
        )
    }

    /// The caller's region of `kind`, if its owner has one.
    fn darwin_region_of(&self, cx: &ServiceCtx, kind: usize) -> Option<Arc<Region>> {
        let kinds = self.darwin_region.lock().unwrap()[kind].clone()?;
        let owner = self.darwin_region_owner(cx);
        kinds.owners.lock().unwrap().get(&owner).cloned()
    }

    /// The region's mappings of cache file `fd` (the bytes of slide info
    /// read from it added to `held`).
    fn darwin_region_file(
        &self,
        cx: &mut ServiceCtx,
        fd: i32,
        these: &[Mapping],
        keys: Option<(PacCpu, PauthKeys)>,
        held: &mut u64,
        mem: &GuestMemory,
    ) -> Result<Vec<RegionMap>, Errno> {
        let path = match cx.cur.fds.get(fd) {
            Some(Fd::File { path, .. }) => path.clone(),
            Some(_) => return Err(Errno::EINVAL),
            None => return Err(Errno::EBADF),
        };
        let mut vfs = self.vfs_for(cx);
        let attrs = vfs.stat(&path.get()).ok_or(Errno::ENOENT)?;
        let obj = self
            .file_obj(&mut vfs, mem, &path.get())
            .map_err(|e| Errno((-e) as i32))?;
        let source = vfs.page_source(&path.get());
        drop(vfs);
        let name: Arc<str> = path.get();
        let mut out = Vec::new();
        for m in these {
            if m.size == 0 || m.address % PAGE_SIZE != 0 || m.file_offset % PAGE_SIZE != 0 {
                return Err(Errno::EINVAL);
            }
            let len = page_len(m)?;
            m.file_offset.checked_add(len).ok_or(Errno::EINVAL)?;
            let prot = region_prot(m, true)?;
            let backing = if m.slide_size == 0 {
                Backing::Pages {
                    obj: Arc::clone(&obj),
                    pgoff: m.file_offset / PAGE_SIZE,
                    name: Arc::clone(&name),
                    dev: attrs.dev,
                    ino: attrs.inode,
                }
            } else {
                // The slide info is in the file, where another of its
                // mappings (its read-only one) puts `slide_start`.
                let Some(file) = &source else {
                    self.note_unsupported("Darwin shared cache on a changing file", 0);
                    return Err(Errno::EOPNOTSUPP);
                };
                let holder = these
                    .iter()
                    .find(|h| {
                        h.slide_size == 0
                            && h.address <= m.slide_start
                            && m.slide_start - h.address < h.size
                    })
                    .ok_or(Errno::EINVAL)?;
                let at = holder
                    .file_offset
                    .checked_add(m.slide_start - holder.address)
                    .ok_or(Errno::EINVAL)?;
                let want = m.slide_size.min(16 << 20);
                *held += want;
                if *held > MAX_SLIDE_INFO {
                    return Err(Errno::ENOMEM);
                }
                let mut raw = vec![0u8; want as usize];
                read_fully(file.as_ref(), at, &mut raw).map_err(|_| Errno::EIO)?;
                let info = SlideInfo::parse(&raw).map_err(|_| Errno::EINVAL)?;
                let slid = FileObj::new(mem.phys_arc(), mem.allocator(), len, false);
                slid.set_source(Arc::new(SlidSource {
                    file: Arc::clone(file),
                    file_off: m.file_offset,
                    len: m.size,
                    info,
                    addr: m.address,
                    keys,
                }));
                Backing::Pages {
                    obj: slid,
                    pgoff: 0,
                    name: Arc::clone(&name),
                    dev: attrs.dev,
                    ino: attrs.inode,
                }
            };
            out.push(RegionMap {
                addr: m.address,
                len,
                prot,
                backing,
            });
        }
        Ok(out)
    }

    /// The region's mappings of memory the process gave (`fd` -1: its
    /// `file_offset` is the address), added to `held`: data, never code.
    fn darwin_region_bytes(
        these: &[Mapping],
        held: &mut u64,
        mem: &GuestMemory,
    ) -> Result<Vec<RegionMap>, Errno> {
        these
            .iter()
            .map(|m| {
                if m.size > MAX_BYTES || m.address % PAGE_SIZE != 0 {
                    return Err(Errno::EINVAL);
                }
                *held += m.size;
                if *held > MAX_BYTES {
                    return Err(Errno::ENOMEM);
                }
                let prot = region_prot(m, false)?;
                let bytes = mem
                    .read_vec(m.file_offset, m.size as usize)
                    .map_err(|_| Errno::EFAULT)?;
                Ok(RegionMap {
                    addr: m.address,
                    len: page_len(m)?,
                    prot,
                    backing: Backing::Bytes(Arc::new(bytes)),
                })
            })
            .collect()
    }

    /// Map `region` into the calling process, unless it is there already.
    fn darwin_region_enter(
        &self,
        cx: &mut ServiceCtx,
        region: &Region,
        mem: &mut GuestMemory,
    ) -> Result<(), Errno> {
        if !mem.range_unmapped(region.base, region.base + PAGE_SIZE) {
            return Ok(());
        }
        let mut sh = self.shared.lock().unwrap();
        for m in &region.maps {
            sh.arena(cx).claim(m.addr, m.len);
            match &m.backing {
                Backing::Pages {
                    obj,
                    pgoff,
                    name,
                    dev,
                    ino,
                } => {
                    let map = FileMap {
                        obj: Some(Arc::clone(obj)),
                        pgoff: *pgoff,
                        shared: false,
                        maywrite: true,
                        name: Arc::clone(name),
                        dev: *dev,
                        ino: *ino,
                        file: None,
                    };
                    mem.map_file(m.addr, m.len, m.prot, map)
                        .map_err(|_| Errno::ENOMEM)?;
                }
                Backing::Bytes(bytes) => {
                    mem.map(m.addr, m.len, m.prot).map_err(|_| Errno::ENOMEM)?;
                    mem.write_init(m.addr, bytes).map_err(|_| Errno::EFAULT)?;
                }
            }
        }
        Ok(())
    }
}

/// The protection mapping `m` is given: its `init_prot`, never writable
/// and executable at once, and executable only from a file (`file`).
fn region_prot(m: &Mapping, file: bool) -> Result<Prot, Errno> {
    const WRITE: u64 = 2;
    const EXECUTE: u64 = 4;
    let prot = m.init_prot & PROT_MASK;
    if prot & (WRITE | EXECUTE) == WRITE | EXECUTE || (!file && prot & EXECUTE != 0) {
        return Err(Errno::EINVAL);
    }
    Ok(Prot(prot as u8))
}

/// Mapping `m`'s length in whole pages: `EINVAL` if that, or its end,
/// overflows.
fn page_len(m: &Mapping) -> Result<u64, Errno> {
    let len = m
        .size
        .checked_next_multiple_of(PAGE_SIZE)
        .ok_or(Errno::EINVAL)?;
    m.address.checked_add(len).ok_or(Errno::EINVAL)?;
    Ok(len)
}

/// Fill `buf` from `src` at `off` (short only at its end).
fn read_fully(src: &dyn PageSource, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    let mut got = 0;
    while got < buf.len() {
        match src.read_at(off + got as u64, &mut buf[got..])? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => got += n,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_region_maps_nothing_writable_and_executable_and_no_given_code() {
        let m = |init_prot| Mapping {
            init_prot,
            ..Mapping::default()
        };
        assert_eq!(region_prot(&m(5), true), Ok(Prot(5)));
        assert_eq!(region_prot(&m(3), true), Ok(Prot(3)));
        assert_eq!(region_prot(&m(1 | 0x10), true), Ok(Prot(1)));
        assert_eq!(region_prot(&m(6), true), Err(Errno::EINVAL));
        assert_eq!(region_prot(&m(7), true), Err(Errno::EINVAL));
        assert_eq!(region_prot(&m(1), false), Ok(Prot(1)));
        assert_eq!(region_prot(&m(5), false), Err(Errno::EINVAL));
    }

    #[test]
    fn a_mapping_whose_length_or_end_overflows_is_refused() {
        let m = |address, size| Mapping {
            address,
            size,
            ..Mapping::default()
        };
        assert_eq!(page_len(&m(0x1_8000_0000, 1)), Ok(PAGE_SIZE));
        assert_eq!(page_len(&m(0, u64::MAX)), Err(Errno::EINVAL));
        assert_eq!(
            page_len(&m(u64::MAX - PAGE_SIZE + 1, PAGE_SIZE)),
            Err(Errno::EINVAL)
        );
    }
}
