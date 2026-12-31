//! `proc_info`: what `libproc` is made of — `proc_listpids`,
//! `proc_pidinfo`, `proc_pidfdinfo`, `proc_pidpath`, `proc_name`,
//! `proc_pid_rusage` — which `ps`, `top`, `lsof` and every runtime asking
//! about itself use; and naming a thread.
//!
//! The processes are the ones the task can see, by the numbers it knows
//! them by ([`super::procs`]). Answered for any of them: the flavours
//! `PROC_PIDTBSDINFO`, `PROC_PIDT_SHORTBSDINFO`,
//! `PROC_PIDUNIQIDENTIFIERINFO`, `PROC_PIDPATHINFO`; for the caller's own
//! user's (root: anyone's), `PROC_PIDTASKINFO`, `PROC_PIDTASKALLINFO`,
//! `PROC_PIDLISTFDS`, `PROC_PIDLISTFILEPORTS` (there are none),
//! `PROC_PIDVNODEPATHINFO`, `PROC_PIDREGIONINFO`, `PROC_PIDREGIONPATHINFO`
//! and `PROC_PIDREGIONPATHINFO2`, and a descriptor's `PROC_PIDFDVNODEINFO`,
//! `PROC_PIDFDVNODEPATHINFO`, `PROC_PIDFDPIPEINFO` and
//! `PROC_PIDFDKQUEUEINFO`. The rest (threads, sockets, work queues) is
//! counted as unsupported.
//!
//! The structures are the same on arm64 and x86-64 (LP64, no packing).
//! Times are in `mach_absolute_time` units, which here are nanoseconds.

use super::files::darwin_dev;
use super::procs::{Proc, State, dirs_of, fds_of};
use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::fs::{Attrs, NodeKind};
use crate::kernel::fs_ext::fd_link_target;
use crate::kernel::{Fd, ProcInfo, RunState, Shared};
use crate::vcpu::filemap::Region;
use crate::vcpu::{GuestMemory, Vcpu};

/// `PROC_INFO_CALL_*`.
const CALL_LISTPIDS: u64 = 1;
const CALL_PIDINFO: u64 = 2;
const CALL_PIDFDINFO: u64 = 3;
const CALL_SETCONTROL: u64 = 5;
const CALL_PIDRUSAGE: u64 = 9;
const CALL_SET_DYLD_IMAGES: u64 = 0xf;
/// `proc_pidinfo` flavours.
const LISTFDS: u64 = 1;
const TASKALLINFO: u64 = 2;
const TBSDINFO: u64 = 3;
const TASKINFO: u64 = 4;
const THREADINFO: u64 = 5;
const LISTTHREADS: u64 = 6;
const REGIONINFO: u64 = 7;
const REGIONPATHINFO: u64 = 8;
const VNODEPATHINFO: u64 = 9;
const PATHINFO: u64 = 11;
const SHORTBSDINFO: u64 = 13;
const LISTFILEPORTS: u64 = 14;
const THREADID64INFO: u64 = 15;
const UNIQIDENTIFIERINFO: u64 = 17;
const REGIONPATHINFO2: u64 = 22;
const LISTTHREADIDS: u64 = 28;
/// `proc_pidfdinfo` flavours.
const FDVNODEINFO: u64 = 1;
const FDVNODEPATHINFO: u64 = 2;
const FDPIPEINFO: u64 = 6;
const FDKQUEUEINFO: u64 = 7;
/// `proc_listpids` types.
const ALL_PIDS: u64 = 1;
const PGRP_ONLY: u64 = 2;
const TTY_ONLY: u64 = 3;
const UID_ONLY: u64 = 4;
const RUID_ONLY: u64 = 5;
const PPID_ONLY: u64 = 6;
/// `PROC_SELFSET_THREADNAME`.
const THREADNAME: u64 = 2;

/// `pbi_flags`: `PROC_FLAG_SYSTEM`, `_LP64`, `_SLEADER`, `_CTTY`,
/// `_CONTROLT`.
const FLAG_SYSTEM: u32 = 0x1;
const FLAG_LP64: u32 = 0x10;
const FLAG_SLEADER: u32 = 0x20;
const FLAG_CTTY: u32 = 0x40;
const FLAG_CONTROLT: u32 = 0x80;

/// `PROX_FDTYPE_*`: what a descriptor is.
const FDTYPE_VNODE: u32 = 1;
const FDTYPE_SOCKET: u32 = 2;
const FDTYPE_KQUEUE: u32 = 5;
const FDTYPE_PIPE: u32 = 6;
/// A descriptor of none of Darwin's kinds (`PROX_FDTYPE_ATALK`, long gone,
/// is the one value nothing has).
const FDTYPE_OTHER: u32 = 0;
/// `PROC_FP_CLEXEC`: a descriptor closed on `exec`.
const FP_CLEXEC: u32 = 2;

/// Sizes: `struct proc_bsdinfo`, `proc_bsdshortinfo`, `proc_taskinfo`,
/// `proc_fileinfo`, `vinfo_stat`, `vnode_info`, `vnode_info_path`,
/// `proc_regioninfo`.
const BSDINFO_LEN: usize = 136;
const SHORTINFO_LEN: usize = 64;
const TASKINFO_LEN: usize = 96;
const FILEINFO_LEN: usize = 24;
const VSTAT_LEN: usize = 136;
const VNODE_LEN: usize = 152;
const VNODE_PATH_LEN: usize = VNODE_LEN + 1024;
const REGION_LEN: usize = 96;
/// The entries a size asked for ahead leaves room for.
const SLOP: usize = 20;
/// `sizeof(struct rusage_info_vN)`, N from 0.
const RUSAGE_LEN: [usize; 7] = [96, 144, 160, 232, 296, 304, 464];
/// `SM_COW`, `SM_PRIVATE`, `SM_SHARED`: how a region's memory is shared.
const SM_COW: u32 = 1;
const SM_PRIVATE: u32 = 2;
const SM_SHARED: u32 = 4;

/// Bytes being laid out at fixed offsets.
struct Out(Vec<u8>);

impl Out {
    fn new(len: usize) -> Self {
        Self(vec![0; len])
    }
    fn put(&mut self, at: usize, v: &[u8]) {
        self.0[at..at + v.len()].copy_from_slice(v);
    }
    fn u32(&mut self, at: usize, v: u32) {
        self.put(at, &v.to_le_bytes());
    }
    fn u64(&mut self, at: usize, v: u64) {
        self.put(at, &v.to_le_bytes());
    }
}

/// `pbi_flags` of `p`.
fn flags(p: &Proc) -> u32 {
    let mut f = FLAG_LP64;
    if p.is_launchd() {
        f |= FLAG_SYSTEM;
    }
    if p.leader {
        f |= FLAG_SLEADER;
    }
    if p.tty.is_some() {
        f |= FLAG_CTTY | FLAG_CONTROLT;
    }
    f
}

/// `struct proc_bsdinfo` for `p`.
fn bsdinfo(p: &Proc) -> Vec<u8> {
    let mut o = Out::new(BSDINFO_LEN);
    for (i, w) in [
        flags(p),
        p.state as u32,
        p.xstatus,
        p.pid as u32,
        p.ppid as u32,
        p.uid,
        p.gid,
        p.ruid,
        p.rgid,
        p.svuid,
        p.svgid,
    ]
    .into_iter()
    .enumerate()
    {
        o.u32(i * 4, w);
    }
    o.put(48, &p.comm()); // pbi_comm
    let name = p.name().as_bytes();
    o.put(64, &name[..name.len().min(31)]); // pbi_name
    o.u32(96, p.nfiles);
    o.u32(100, p.pgid as u32);
    o.u32(108, p.tty.unwrap_or(u32::MAX)); // e_tdev
    o.u32(112, p.tpgid as u32);
    o.u32(116, p.nice as u32);
    o.u64(120, p.start); // pbi_start_tvsec
    o.u64(128, p.start_usec.into()); // pbi_start_tvusec
    o.0
}

/// `struct proc_bsdshortinfo` for `p`.
fn shortinfo(p: &Proc) -> Vec<u8> {
    let mut o = Out::new(SHORTINFO_LEN);
    o.u32(0, p.pid as u32);
    o.u32(4, p.ppid as u32);
    o.u32(8, p.pgid as u32);
    o.u32(12, p.state as u32);
    o.put(16, &p.comm());
    for (i, w) in [flags(p), p.uid, p.gid, p.ruid, p.rgid, p.svuid, p.svgid]
        .into_iter()
        .enumerate()
    {
        o.u32(32 + i * 4, w);
    }
    o.0
}

/// `struct proc_taskinfo` for `p`: its sizes, the CPU time it has used
/// (all told as user time: none is kept apart), its threads.
fn taskinfo(p: &Proc, resident: u64) -> Vec<u8> {
    let mut o = Out::new(TASKINFO_LEN);
    o.u64(0, p.vsize); // pti_virtual_size
    o.u64(8, resident); // pti_resident_size
    o.u64(16, p.cpu_ns); // pti_total_user
    o.u64(32, p.cpu_ns); // pti_threads_user
    o.u32(48, 1); // pti_policy: POLICY_TIMESHARE
    o.u32(84, p.threads); // pti_threadnum
    o.u32(88, u32::from(p.state == State::Run)); // pti_numrunning
    o.u32(92, 31); // pti_priority
    o.0
}

/// `struct vinfo_stat` for a file with attributes `a`: its four times as
/// seconds and nanoseconds (the birth time its change time where the
/// filesystem keeps none) and its flags as `st_flags` has them.
fn vinfo_stat(a: &Attrs) -> [u8; VSTAT_LEN] {
    let mut o = Out::new(VSTAT_LEN);
    o.u32(0, darwin_dev(a.dev));
    o.put(4, &(a.mode as u16).to_le_bytes());
    o.put(6, &(a.nlink.min(0xffff) as u16).to_le_bytes());
    o.u64(8, a.inode);
    o.u32(16, a.uid);
    o.u32(20, a.gid);
    let times = [a.atime, a.mtime, a.ctime, a.btime.unwrap_or(a.ctime)];
    for (at, t) in [24, 40, 56, 72].into_iter().zip(times) {
        o.u64(at, t.sec as u64); // vst_atime, vst_mtime, vst_ctime, vst_birthtime
        o.u64(at + 8, u64::from(t.nsec)); // vst_*timensec
    }
    o.u64(88, a.size);
    o.u64(96, a.blocks.unwrap_or_else(|| a.size.div_ceil(512)));
    o.u32(104, 4096); // vst_blksize
    o.u32(108, crate::fs::flags::to_bsd(a.flags, a.bsd_flags)); // vst_flags
    o.u32(116, darwin_dev(a.rdev));
    o.0.try_into().unwrap()
}

/// `enum vtype` of a node.
const fn vtype(kind: NodeKind) -> u32 {
    match kind {
        NodeKind::File => 1,
        NodeKind::Dir => 2,
        NodeKind::BlockDevice => 3,
        NodeKind::CharDevice => 4,
        NodeKind::Symlink => 5,
        NodeKind::Socket => 6,
        NodeKind::Fifo => 7,
    }
}

/// `struct vnode_info_path`: the file's `vnode_info` (zeros for one that
/// can't be found any more) and the `path` it goes by.
fn vnode_info_path(attrs: Option<&Attrs>, path: &str) -> Vec<u8> {
    let mut o = Out::new(VNODE_PATH_LEN);
    if let Some(a) = attrs {
        o.put(0, &vinfo_stat(a));
        o.u32(136, vtype(a.kind)); // vi_type
        o.u32(144, darwin_dev(a.dev)); // vi_fsid
    }
    let p = path.as_bytes();
    o.put(VNODE_LEN, &p[..p.len().min(1023)]);
    o.0
}

/// What kind of thing descriptor `fd` is to Darwin.
const fn fd_type(fd: &Fd) -> u32 {
    match fd {
        Fd::Stdin
        | Fd::Stdout
        | Fd::Stderr
        | Fd::Tty
        | Fd::File { .. }
        | Fd::Dir { .. }
        | Fd::PtyMaster(_)
        | Fd::PtySlave(_)
        | Fd::Device(_)
        | Fd::ProcMem { .. } => FDTYPE_VNODE,
        Fd::Socket { .. } => FDTYPE_SOCKET,
        Fd::PipeRead(..) | Fd::PipeWrite(..) => FDTYPE_PIPE,
        Fd::Epoll(_) => FDTYPE_KQUEUE,
        _ => FDTYPE_OTHER,
    }
}

/// `struct proc_fileinfo` for descriptor `fd`: how it was opened
/// (`FREAD` 1, `FWRITE` 2, `O_APPEND` 8), where it is, what it is.
fn fileinfo(fd: &Fd, cloexec: bool) -> [u8; FILEINFO_LEN] {
    let (flags, offset) = match fd {
        Fd::File {
            offset,
            readable,
            writable,
            ..
        } => (
            u32::from(*readable) | u32::from(*writable) << 1 | u32::from(offset.append()) << 3,
            offset.get(),
        ),
        Fd::Dir { pos, .. } => (1, *pos as u64),
        Fd::Stdin | Fd::PipeRead(..) => (1, 0),
        Fd::Stdout | Fd::Stderr | Fd::PipeWrite(..) => (2, 0),
        _ => (3, 0),
    };
    let mut o = Out::new(FILEINFO_LEN);
    o.u32(0, flags); // fi_openflags
    o.u32(4, if cloexec { FP_CLEXEC } else { 0 }); // fi_status
    o.u64(8, offset); // fi_offset
    o.u32(16, fd_type(fd)); // fi_type
    o.0.try_into().unwrap()
}

/// `struct proc_regioninfo` for mapping `r`, in pages of `page` bytes.
fn regioninfo(r: &Region, page: u64) -> [u8; REGION_LEN] {
    let size = r.end - r.start;
    let pages = (size / page) as u32;
    let mode = match (r.shared, r.name.is_empty()) {
        (true, _) => SM_SHARED,
        (false, true) => SM_PRIVATE,
        (false, false) => SM_COW,
    };
    let mut o = Out::new(REGION_LEN);
    o.u32(0, u32::from(r.prot.0 & 7)); // pri_protection: VM_PROT_* are the same bits
    o.u32(4, 7); // pri_max_protection
    o.u32(8, u32::from(!r.shared)); // pri_inheritance: VM_INHERIT_SHARE 0, _COPY 1
    o.u64(16, r.offset); // pri_offset
    o.u32(36, pages); // pri_pages_resident
    o.u32(52, 1); // pri_ref_count
    o.u32(60, mode); // pri_share_mode
    o.u32(
        if r.shared { 68 } else { 64 }, // pri_shared_ / pri_private_pages_resident
        pages,
    );
    o.u64(80, r.start); // pri_address
    o.u64(88, size); // pri_size
    o.0.try_into().unwrap()
}

/// The mapping at `addr`, or the first one after it.
fn region_at(regions: &[Region], addr: u64) -> Option<&Region> {
    regions
        .iter()
        .filter(|r| r.end > addr)
        .min_by_key(|r| r.start)
}

/// Hand `out` to the caller: all of it or `ENOMEM`, as the fixed-size
/// flavours go.
fn whole(mem: &mut GuestMemory, buf: u64, size: u64, out: &[u8]) -> Call {
    if (size as usize) < out.len() {
        return Call::fail(Errno::ENOMEM);
    }
    if mem.write(buf, out).is_err() {
        return Call::fail(Errno::EFAULT);
    }
    Call::done(out.len() as i64, Post::Bsd)
}

/// Hand a list of `each`-byte entries to the caller: with no buffer, the
/// room to have ready (some to spare); else the whole entries that fit.
fn list(mem: &mut GuestMemory, buf: u64, size: u64, each: usize, out: &[u8]) -> Call {
    if buf == 0 {
        return Call::done((out.len() + SLOP * each) as i64, Post::Bsd);
    }
    let n = (size as usize).min(out.len()) / each * each;
    if mem.write(buf, &out[..n]).is_err() {
        return Call::fail(Errno::EFAULT);
    }
    Call::done(n as i64, Post::Bsd)
}

impl Kernel {
    /// `proc_info(callnum, pid, flavor, arg, buffer, buffersize)`.
    pub(super) fn darwin_proc_info(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let (call, pid, flavor, arg, buf, size) = (a[0], a[1] as i32, a[2], a[3], a[4], a[5]);
        match call {
            CALL_SETCONTROL => {
                if flavor == THREADNAME {
                    return Call::linux(Sysno::Prctl, [15, buf, 0, 0, 0, 0], Post::Bsd);
                }
                Call::fail(Errno::EINVAL)
            }
            // The type is where the pid goes, what it selects by where the
            // flavour does.
            CALL_LISTPIDS => self.darwin_listpids(cx, a[1], a[2] as u32, buf, size, mem),
            CALL_PIDINFO | CALL_PIDFDINFO | CALL_PIDRUSAGE => {
                // A process asks about itself by its number, or by 0.
                let me = self.darwin_pid(cx, cx.cur.tgid);
                let pid = if pid == 0 { me } else { pid };
                let Some(p) = self.darwin_proc(cx, pid, mem) else {
                    return Call::fail(Errno::ESRCH);
                };
                match call {
                    CALL_PIDINFO => self.darwin_pidinfo(cx, &p, flavor, arg, buf, size, vcpu, mem),
                    CALL_PIDFDINFO => self.darwin_pidfdinfo(cx, &p, flavor, arg, buf, size, mem),
                    _ => self.darwin_pidrusage(cx, &p, flavor, buf, mem),
                }
            }
            // proc_set_dyld_all_image_info(buffer, size): the dynamic
            // linker moved (into the shared cache) and tells where its
            // dyld_all_image_infos is now, for TASK_DYLD_INFO to tell
            // whoever inspects the process. Its own only.
            CALL_SET_DYLD_IMAGES => {
                if pid != self.darwin_pid(cx, cx.cur.tgid) {
                    return Call::fail(Errno::EPERM);
                }
                let Some(d) = cx.cur.darwin.as_ref().filter(|_| buf != 0) else {
                    return Call::fail(Errno::EINVAL);
                };
                use std::sync::atomic::Ordering::Relaxed;
                d.dyld[1].store(size, Relaxed);
                d.dyld[0].store(buf, Relaxed);
                Call::done(0, Post::Bsd)
            }
            _ => {
                self.note_unsupported("Darwin proc_info call", call);
                Call::fail(Errno::EOPNOTSUPP)
            }
        }
    }

    /// `proc_listpids(type, typeinfo, buffer, buffersize)`: the PIDs of
    /// the processes `kind` selects, newest first.
    fn darwin_listpids(
        &self,
        cx: &ServiceCtx,
        kind: u64,
        by: u32,
        buf: u64,
        size: u64,
        mem: &mut GuestMemory,
    ) -> Call {
        let keep: &dyn Fn(&Proc) -> bool = match kind {
            ALL_PIDS => &|_| true,
            PGRP_ONLY => &|p| p.pgid as u32 == by,
            TTY_ONLY => &|p| p.tty == Some(by),
            UID_ONLY => &|p| p.uid == by,
            RUID_ONLY => &|p| p.ruid == by,
            PPID_ONLY => &|p| p.ppid as u32 == by,
            _ => return Call::fail(Errno::EINVAL),
        };
        let out: Vec<u8> = self
            .darwin_procs(cx, mem)
            .iter()
            .rev()
            .filter(|p| keep(p))
            .flat_map(|p| p.pid.to_le_bytes())
            .collect();
        list(mem, buf, size, 4, &out)
    }

    /// Whether the caller may look into `p` (its memory, its files): its
    /// own user's processes, or any as root. Not launchd, which has
    /// neither here, nor a zombie.
    pub(super) fn darwin_may_inspect(cx: &ServiceCtx, p: &Proc) -> Result<(), Errno> {
        if p.state == State::Zombie {
            return Err(Errno::ESRCH);
        }
        let me = cx.cur.creds.euid;
        if p.is_launchd() || (me != 0 && me != p.uid) {
            return Err(Errno::EPERM);
        }
        Ok(())
    }

    /// How many bytes of process `p` are resident: the pages of its
    /// mappings that have a frame, counted now (0 for a zombie, and when
    /// another CPU has its memory just now).
    pub(super) fn darwin_resident(&self, cx: &ServiceCtx, p: &Proc, mem: &GuestMemory) -> u64 {
        self.darwin_with_task(cx, p, |sh, info| {
            if info.mm == cx.cur.mm {
                return super::vmregion::resident_bytes(mem);
            }
            // (Another task's memory is only ever tried: its lock sorts
            // before the one held here.)
            sh.spaces
                .get(info.mm)
                .and_then(|s| s.try_lock().ok())
                .map_or(0, |m| super::vmregion::resident_bytes(&m))
        })
        .unwrap_or(0)
    }

    /// Run `f` on the task that is process `p` (its leader, or the caller
    /// itself for its own), with the kernel's shared state held.
    fn darwin_with_task<R>(
        &self,
        cx: &ServiceCtx,
        p: &Proc,
        f: impl FnOnce(&Shared, &ProcInfo) -> R,
    ) -> Option<R> {
        let sh = self.shared.lock().unwrap();
        let info = if cx.cur.tgid == p.tgid {
            &cx.cur
        } else {
            sh.procs
                .iter()
                .flatten()
                .map(|t| &t.info)
                .find(|i| i.tgid == p.tgid && !i.is_thread)?
        };
        if matches!(info.run, RunState::Zombie(_)) {
            return None;
        }
        Some(f(&sh, info))
    }

    /// `struct vnode_info_path` for the file at `abs` (a path in the
    /// caller's mount namespace).
    fn darwin_vnode_info_path(&self, cx: &ServiceCtx, abs: &str) -> Vec<u8> {
        let attrs = abs
            .starts_with('/')
            .then(|| self.vfs_for(cx).stat(abs))
            .flatten();
        vnode_info_path(attrs.as_ref(), &Self::as_seen_from_root(cx, abs))
    }

    /// `proc_pidinfo(pid, flavor, arg, buffer, buffersize)` for `p`.
    #[allow(clippy::too_many_arguments)]
    fn darwin_pidinfo(
        &self,
        cx: &ServiceCtx,
        p: &Proc,
        flavor: u64,
        arg: u64,
        buf: u64,
        size: u64,
        vcpu: &dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        // What anyone may know of any process, zombies too.
        match flavor {
            TBSDINFO => return whole(mem, buf, size, &bsdinfo(p)),
            SHORTBSDINFO => return whole(mem, buf, size, &shortinfo(p)),
            UNIQIDENTIFIERINFO => {
                // p_uuid (the program's: none known), p_uniqueid,
                // p_puniqueid, p_idversion, p_orig_ppidversion, reserved.
                let mut o = Out::new(56);
                o.u64(16, p.serial);
                o.u64(24, p.ppid as u64);
                o.u32(32, p.pid as u32);
                o.u32(36, p.ppid as u32);
                return whole(mem, buf, size, &o.0);
            }
            PATHINFO => {
                if p.state == State::Zombie {
                    return Call::fail(Errno::ESRCH);
                }
                let mut b = p.exe.clone().into_bytes();
                b.push(0);
                let n = b.len().min(size as usize);
                if mem.write(buf, &b[..n]).is_err() {
                    return Call::fail(Errno::EFAULT);
                }
                return Call::done(n as i64, Post::Bsd);
            }
            LISTFDS | TASKALLINFO | TASKINFO | REGIONINFO | REGIONPATHINFO | REGIONPATHINFO2
            | VNODEPATHINFO | LISTFILEPORTS | THREADINFO | LISTTHREADS | THREADID64INFO
            | LISTTHREADIDS => {}
            other => {
                self.note_unsupported("Darwin proc_info flavor", other);
                return Call::fail(Errno::EOPNOTSUPP);
            }
        }
        if let Err(e) = Self::darwin_may_inspect(cx, p) {
            return Call::fail(e);
        }
        match flavor {
            // Its threads: by the handle libpthread gave each (where its
            // thread-specific data is), or by ID; and what one is doing. A
            // thread a CPU has just now has no handle to tell.
            LISTTHREADS | LISTTHREADIDS | THREADINFO | THREADID64INFO => {
                let Some(threads) = self.darwin_thread_facts(cx, p.tgid, vcpu) else {
                    return Call::fail(Errno::ESRCH);
                };
                match flavor {
                    LISTTHREADS | LISTTHREADIDS => {
                        let out: Vec<u8> = threads
                            .iter()
                            .map(|t| {
                                if flavor == LISTTHREADS {
                                    t.handle
                                } else {
                                    t.tid as u64
                                }
                            })
                            .filter(|&v| v != 0)
                            .flat_map(u64::to_le_bytes)
                            .collect();
                        list(mem, buf, size, 8, &out)
                    }
                    _ => {
                        let found = threads.iter().find(|t| {
                            arg != 0
                                && arg
                                    == if flavor == THREADINFO {
                                        t.handle
                                    } else {
                                        t.tid as u64
                                    }
                        });
                        match found {
                            Some(t) => whole(mem, buf, size, &t.extended()),
                            None => Call::fail(Errno::ESRCH),
                        }
                    }
                }
            }
            TASKINFO => {
                let resident = self.darwin_resident(cx, p, mem);
                whole(mem, buf, size, &taskinfo(p, resident))
            }
            TASKALLINFO => {
                let mut out = bsdinfo(p);
                out.extend_from_slice(&taskinfo(p, self.darwin_resident(cx, p, mem)));
                whole(mem, buf, size, &out)
            }
            LISTFDS => {
                let fds = self.darwin_with_task(cx, p, |sh, info| {
                    fds_of(sh, cx, info).map(|t| {
                        let mut fds: Vec<(i32, u32)> =
                            t.iter().map(|(n, fd)| (n, fd_type(fd))).collect();
                        fds.sort_unstable();
                        fds
                    })
                });
                let Some(fds) = fds else {
                    return Call::fail(Errno::ESRCH);
                };
                // Its table is in use on another CPU just now.
                let Some(fds) = fds else {
                    return Call::fail(Errno::EBUSY);
                };
                let out: Vec<u8> = fds
                    .iter()
                    .flat_map(|&(n, t)| [n.to_le_bytes(), t.to_le_bytes()].concat())
                    .collect();
                list(mem, buf, size, 8, &out)
            }
            // Descriptors sent as Mach ports: there are none here.
            LISTFILEPORTS => list(mem, buf, size, 8, &[]),
            VNODEPATHINFO => {
                let Some((cwd, root)) =
                    self.darwin_with_task(cx, p, |sh, info| dirs_of(sh, cx, info))
                else {
                    return Call::fail(Errno::ESRCH);
                };
                // pvi_cdir, pvi_rdir.
                let mut out = self.darwin_vnode_info_path(cx, &cwd);
                out.extend_from_slice(&self.darwin_vnode_info_path(cx, &root));
                whole(mem, buf, size, &out)
            }
            _ => {
                let mine = cx.cur.tgid == p.tgid;
                let regions = if mine {
                    Some(Some(mem.regions()))
                } else {
                    // Another task's memory is only ever tried: its lock
                    // sorts before the one held here.
                    self.darwin_with_task(cx, p, |sh, info| {
                        let space = sh.spaces.get(info.mm)?;
                        space.try_lock().ok().map(|m| m.regions())
                    })
                };
                let Some(regions) = regions else {
                    return Call::fail(Errno::ESRCH);
                };
                let Some(regions) = regions else {
                    return Call::fail(Errno::EBUSY);
                };
                // PROC_PIDREGIONPATHINFO2 tells of mapped files alone.
                let regions: Vec<Region> = regions
                    .into_iter()
                    .filter(|r| flavor != REGIONPATHINFO2 || r.name.starts_with('/'))
                    .collect();
                // Past the last mapping there is nothing to tell.
                let Some(r) = region_at(&regions, arg) else {
                    return Call::fail(Errno::EINVAL);
                };
                let mut out = regioninfo(r, crate::darwin::load::DARWIN_PAGE).to_vec();
                if flavor != REGIONINFO {
                    // prp_vip: the file mapped there, if one is.
                    if r.name.starts_with('/') {
                        out.extend_from_slice(&self.darwin_vnode_info_path(cx, &r.name));
                    } else {
                        out.extend_from_slice(&vnode_info_path(None, ""));
                    }
                }
                whole(mem, buf, size, &out)
            }
        }
    }

    /// `proc_pidfdinfo(pid, fd, flavor, buffer, buffersize)` for `p`.
    #[allow(clippy::too_many_arguments)]
    fn darwin_pidfdinfo(
        &self,
        cx: &ServiceCtx,
        p: &Proc,
        flavor: u64,
        fd: u64,
        buf: u64,
        size: u64,
        mem: &mut GuestMemory,
    ) -> Call {
        if !matches!(
            flavor,
            FDVNODEINFO | FDVNODEPATHINFO | FDPIPEINFO | FDKQUEUEINFO
        ) {
            self.note_unsupported("Darwin proc_info fd flavor", flavor);
            return Call::fail(Errno::EOPNOTSUPP);
        }
        if let Err(e) = Self::darwin_may_inspect(cx, p) {
            return Call::fail(e);
        }
        // The descriptor: what it is, how it is open, the file it names.
        let found = self.darwin_with_task(cx, p, |sh, info| {
            fds_of(sh, cx, info).map(|t| {
                t.get(fd as i32).map(|f| {
                    let path = match f {
                        Fd::File { path, .. } | Fd::Dir { path, .. } => path.to_string(),
                        other => fd_link_target(other),
                    };
                    let pipe = match f {
                        Fd::PipeRead(i, _) | Fd::PipeWrite(i, _) => *i as u64 + 1,
                        _ => 0,
                    };
                    (fd_type(f), fileinfo(f, t.is_cloexec(fd as i32)), path, pipe)
                })
            })
        });
        let Some(found) = found else {
            return Call::fail(Errno::ESRCH);
        };
        let Some(found) = found else {
            return Call::fail(Errno::EBUSY);
        };
        let Some((kind, info, path, pipe)) = found else {
            return Call::fail(Errno::EBADF);
        };
        let want = match flavor {
            FDPIPEINFO => FDTYPE_PIPE,
            FDKQUEUEINFO => FDTYPE_KQUEUE,
            _ => FDTYPE_VNODE,
        };
        // Asked of a descriptor of another kind.
        if kind != want {
            return Call::fail(Errno::EOPNOTSUPP);
        }
        let mut out = info.to_vec();
        match flavor {
            FDVNODEINFO => {
                let with_path = self.darwin_vnode_info_path(cx, &path);
                out.extend_from_slice(&with_path[..VNODE_LEN]);
            }
            FDVNODEPATHINFO => out.extend_from_slice(&self.darwin_vnode_info_path(cx, &path)),
            FDPIPEINFO => {
                // struct pipe_info: its stat (a FIFO), its handle, its
                // peer's, its status.
                let mut o = Out::new(160);
                o.put(4, &0o010_600u16.to_le_bytes()); // vst_mode
                o.u32(104, 16384); // vst_blksize
                o.u64(136, pipe); // pipe_handle
                out.extend_from_slice(&o.0);
            }
            // struct kqueue_info: nothing of a queue's is told.
            _ => out.extend_from_slice(&[0; 144]),
        }
        whole(mem, buf, size, &out)
    }

    /// `proc_pid_rusage(pid, flavor, buffer)`: `struct rusage_info_vN` for
    /// `p` — its CPU time and its size; the rest (wakeups, I/O, energy) is
    /// not counted and reads 0.
    fn darwin_pidrusage(
        &self,
        cx: &ServiceCtx,
        p: &Proc,
        flavor: u64,
        buf: u64,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(&len) = RUSAGE_LEN.get(flavor as usize) else {
            return Call::fail(Errno::EINVAL);
        };
        if let Err(e) = Self::darwin_may_inspect(cx, p) {
            return Call::fail(e);
        }
        let mut o = Out::new(len);
        o.u64(16, p.cpu_ns); // ri_user_time
        let resident = self.darwin_resident(cx, p, mem);
        o.u64(64, resident); // ri_resident_size
        o.u64(72, resident); // ri_phys_footprint
        if mem.write(buf, &o.0).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(0, Post::Bsd)
    }
}

/// The Darwin PID of the kernel's `pid`, with no namespace between: what
/// the tests number processes by.
#[cfg(test)]
const fn shifted(pid: i32) -> i32 {
    crate::darwin::abi::pid_from_linux(pid as i64) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn u32_at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }
    fn u64_at(b: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
    }

    fn proc() -> Proc {
        Proc {
            pid: shifted(4),
            ppid: shifted(1),
            pgid: shifted(4),
            sid: shifted(1),
            uid: 501,
            ruid: 502,
            svuid: 503,
            gid: 20,
            rgid: 21,
            svgid: 22,
            groups: vec![20],
            nice: 3,
            exe: "/usr/bin/some-long-program-name".into(),
            args: b"x\0".to_vec(),
            state: State::Run,
            xstatus: 0,
            tty: Some((136 << 24) | 1),
            tpgid: shifted(4),
            leader: false,
            start: 1_700_000_000,
            start_usec: 0,
            cpu_ns: 5_000_000,
            nfiles: 4,
            threads: 2,
            vsize: 0x40_0000,
            serial: 77,
            tgid: 4,
        }
    }

    #[test]
    fn bsdinfo_fields_sit_where_the_sdk_puts_them() {
        let b = bsdinfo(&proc());
        assert_eq!(b.len(), 136);
        assert_eq!(u32_at(&b, 0), FLAG_LP64 | FLAG_CTTY | FLAG_CONTROLT);
        assert_eq!(u32_at(&b, 4), 2); // SRUN
        assert_eq!(u32_at(&b, 12), 5); // pbi_pid
        assert_eq!(u32_at(&b, 16), 2); // pbi_ppid
        assert_eq!(
            [20, 24, 28, 32, 36, 40].map(|at| u32_at(&b, at)),
            [501, 20, 502, 21, 503, 22]
        );
        assert_eq!(&b[48..64], b"some-long-progr\0");
        assert_eq!(&b[64..88], b"some-long-program-name\0\0");
        assert_eq!(u32_at(&b, 96), 4); // pbi_nfiles
        assert_eq!(u32_at(&b, 100), 5); // pbi_pgid
        assert_eq!(u32_at(&b, 108), (136 << 24) | 1); // e_tdev
        assert_eq!(u32_at(&b, 112), 5); // e_tpgid
        assert_eq!(u32_at(&b, 116), 3); // pbi_nice
        assert_eq!(u64_at(&b, 120), 1_700_000_000);

        let s = shortinfo(&proc());
        assert_eq!(s.len(), 64);
        assert_eq!([0, 4, 8, 12].map(|at| u32_at(&s, at)), [5, 2, 5, 2]);
        assert_eq!(&s[16..32], b"some-long-progr\0");
        assert_eq!(u32_at(&s, 36), 501);
        assert_eq!(u32_at(&s, 56), 22);

        let t = taskinfo(&proc(), 0x1_0000);
        assert_eq!(t.len(), 96);
        assert_eq!(u64_at(&t, 0), 0x40_0000);
        assert_eq!(u64_at(&t, 16), 5_000_000);
        assert_eq!(u32_at(&t, 84), 2); // pti_threadnum
        assert_eq!(u32_at(&t, 88), 1); // pti_numrunning
    }

    #[test]
    fn a_file_is_told_as_a_vnode() {
        let a = Attrs {
            kind: NodeKind::CharDevice,
            size: 12,
            mode: 0o020_620,
            uid: 501,
            gid: 4,
            atime: crate::fs::Time::new(100, 1),
            mtime: crate::fs::Time::new(200, 2),
            ctime: crate::fs::Time::new(300, 3),
            btime: Some(crate::fs::Time::new(50, 4)),
            // Append-only, as `chflags uappnd` left it, and hidden.
            flags: crate::fs::flags::APPEND,
            keeps_flags: true,
            bsd_flags: 0x8004,
            inode: 42,
            nlink: 1,
            rdev: (136 << 8) | 2,
            dev: (8 << 8) | 1,
            blocks: Some(8),
        };
        let v = vnode_info_path(Some(&a), "/dev/pts/2");
        assert_eq!(v.len(), 1176);
        assert_eq!(u32_at(&v, 0), (8 << 24) | 1); // vst_dev
        assert_eq!(&v[4..6], &0o020_620u16.to_le_bytes());
        assert_eq!(u64_at(&v, 8), 42); // vst_ino
        assert_eq!(u32_at(&v, 16), 501);
        assert_eq!((u64_at(&v, 24), u64_at(&v, 32)), (100, 1)); // vst_atime
        assert_eq!((u64_at(&v, 40), u64_at(&v, 48)), (200, 2)); // vst_mtime
        assert_eq!((u64_at(&v, 56), u64_at(&v, 64)), (300, 3)); // vst_ctime
        assert_eq!((u64_at(&v, 72), u64_at(&v, 80)), (50, 4)); // vst_birthtime
        assert_eq!(u64_at(&v, 88), 12); // vst_size
        assert_eq!(u32_at(&v, 108), 0x8004); // vst_flags: UF_HIDDEN | UF_APPEND
        assert_eq!(u32_at(&v, 116), (136 << 24) | 2); // vst_rdev
        assert_eq!(u32_at(&v, 136), 4); // vi_type: VCHR
        assert_eq!(&v[152..163], b"/dev/pts/2\0");
        // A file that is gone: its name, nothing else.
        let gone = vnode_info_path(None, "/tmp/x");
        assert!(gone[..152].iter().all(|&b| b == 0));
        assert_eq!(&gone[152..159], b"/tmp/x\0");
    }

    #[test]
    fn descriptors_are_told_by_kind() {
        let file = Fd::File {
            path: "/etc/hosts".into(),
            offset: crate::kernel::FileOffset::new(7),
            readable: true,
            writable: false,
        };
        let i = fileinfo(&file, true);
        assert_eq!(u32_at(&i, 0), 1); // FREAD
        assert_eq!(u32_at(&i, 4), FP_CLEXEC);
        assert_eq!(u64_at(&i, 8), 7);
        assert_eq!(u32_at(&i, 16), FDTYPE_VNODE);
        assert_eq!(fd_type(&Fd::PipeWrite(0, None)), FDTYPE_PIPE);
        assert_eq!(u32_at(&fileinfo(&Fd::PipeWrite(0, None), false), 0), 2);
        assert_eq!(fd_type(&Fd::Socket { sock: 0, end: 0 }), FDTYPE_SOCKET);
        assert_eq!(fd_type(&Fd::PtySlave(1)), FDTYPE_VNODE);
        assert_eq!(fd_type(&Fd::Epoll(0)), FDTYPE_KQUEUE);
        assert_eq!(fd_type(&Fd::Eventfd(0)), FDTYPE_OTHER);
    }

    #[test]
    fn regions_are_found_at_or_after_an_address() {
        let region = |start: u64, end: u64, shared: bool, name: &str| Region {
            start,
            end,
            prot: crate::vcpu::Prot(5),
            shared,
            offset: 0x4000,
            dev: 0,
            ino: 0,
            name: Arc::from(name),
        };
        let all = [
            region(0x1_0000, 0x1_8000, false, "/bin/ls"),
            region(0x4_0000, 0x5_0000, true, ""),
        ];
        assert_eq!(region_at(&all, 0).map(|r| r.start), Some(0x1_0000));
        assert_eq!(region_at(&all, 0x1_7fff).map(|r| r.start), Some(0x1_0000));
        assert_eq!(region_at(&all, 0x1_8000).map(|r| r.start), Some(0x4_0000));
        assert!(region_at(&all, 0x5_0000).is_none());

        let i = regioninfo(&all[0], 0x4000);
        assert_eq!(u32_at(&i, 0), 5); // r-x
        assert_eq!(u32_at(&i, 8), 1); // VM_INHERIT_COPY
        assert_eq!(u64_at(&i, 16), 0x4000);
        assert_eq!(u32_at(&i, 36), 2); // two 16 KiB pages
        assert_eq!(u32_at(&i, 60), SM_COW);
        assert_eq!(u32_at(&i, 64), 2);
        assert_eq!(u64_at(&i, 80), 0x1_0000);
        assert_eq!(u64_at(&i, 88), 0x8000);
        let i = regioninfo(&all[1], 0x4000);
        assert_eq!(u32_at(&i, 8), 0); // VM_INHERIT_SHARE
        assert_eq!(u32_at(&i, 60), SM_SHARED);
        assert_eq!(u32_at(&i, 68), 4);
    }

    #[test]
    fn lists_are_sized_before_they_are_read() {
        let mut mem = GuestMemory::new(0x1_0000, 0x10_0000);
        let out: Vec<u8> = [5i32, 4, 3].iter().flat_map(|p| p.to_le_bytes()).collect();
        // No buffer: the room to have ready, some to spare.
        assert_eq!(list(&mut mem, 0, 0, 4, &out).done, Some(12 + 20 * 4));
        // A fixed-size answer doesn't come in part.
        let short = whole(&mut mem, 0x2_0000, 8, &out);
        assert_eq!(short.done, Some(-i64::from(Errno::ENOMEM.0)));
    }
}
