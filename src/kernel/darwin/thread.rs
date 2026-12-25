//! Threads: libpthread's registration (`bsdthread_register`), new threads
//! (`bsdthread_create`) and their end (`bsdthread_terminate`), signalling
//! one (`__pthread_kill`), naming one (`proc_info`'s `setcontrol`).
//!
//! A Darwin thread is a Linux thread of the same process — a `clone` with
//! the thread flags — so the schedulers, SMP, signals and exit work on it
//! as on any other; what differs is how it starts. XNU's libpthread
//! allocates the stack and the `pthread_t` itself (`PTHREAD_START_CUSTOM`)
//! and the kernel starts the thread at the entry registered for it
//! (`thread_start`) with the registers its contract says
//! (`pthread/kern/kern_support.c`, `_bsdthread_create`): `x0` the
//! `pthread_t`, `x1` the thread's port name, `x2`/`x3` the function and its
//! argument, `x4` the stack, `x5` the flags, `sp` the stack, and the
//! thread's TSD base (`TPIDRRO_EL0`) already set to the `pthread_t`'s TSD
//! (`PTHREAD_START_TSD_BASE_SET`), its port in the TSD's thread-self slot.

use super::ipc::{self, Kobj};
use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::kernel::{CLONE_FILES, CLONE_FS, CLONE_SIGHAND, CLONE_SYSVSEM, CLONE_THREAD, CLONE_VM};
use crate::kernel::{CloneArgs, Shared, err};
use crate::vcpu::{GuestMemory, Vcpu};

/// `PTHREAD_START_CUSTOM`: libpthread made the stack and `pthread_t`.
const START_CUSTOM: u64 = 0x0100_0000;
/// `PTHREAD_START_TSD_BASE_SET`: the kernel set the thread's TSD base.
const START_TSD_BASE_SET: u64 = 0x1000_0000;
/// `PTHREAD_START_SUSPENDED`: stripped, so libpthread sees it understood.
const START_SUSPENDED: u64 = 0x2000_0000;

/// The pthread features nixvm's kernel has (`PTHREAD_FEATURE_*`, the same
/// bits as `WORKQ_FEATURE_*`): the dispatch function (`DISPATCHFUNC`),
/// fine priorities, `bsdthread_ctl` and its `SET_SELF`, the maintenance QoS
/// class, kevent delivery to workqueue threads (`KEVENT`), workloops
/// (`WORKLOOP`: libdispatch only hands libpthread its workloop function when
/// the kernel says so, and runs its serial queues on workloops either way),
/// and the default QoS class.
pub(super) const FEATURES: u64 = 0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x40 | 0x80 | 0x4000_0000;

/// What libpthread registered (`bsdthread_register`): where threads start,
/// and where its structures keep what the kernel writes.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Pthread {
    /// `thread_start`: where `bsdthread_create`'s threads start.
    pub(super) start: u64,
    /// `start_wqthread`: where workqueue threads start.
    pub(super) wqthread: u64,
    /// `sizeof(struct _pthread)`, rounded as libpthread allocates it.
    pub(super) size: u64,
    /// Where a `pthread_t`'s TSD is in it.
    pub(super) tsd_offset: u64,
    /// The TSD slot holding the thread's own port (`mach_thread_self`), from
    /// the TSD.
    pub(super) thread_self_offset: u64,
    /// Where a `dispatch_queue_t` keeps its serial number.
    pub(super) dispatch_queue_offset: u64,
}

/// The most of `struct _pthread_registration_data` read (packed:
/// `version`, `dispatch_queue_offset`, `main_qos`, `tsd_offset`,
/// `return_to_kernel_offset`, `mach_thread_self_offset`,
/// `stack_addr_hint`, `mutex_default_policy`, `joinable_offset_bits`, and
/// on macOS 26 eight bytes more, left as libpthread gave them).
const REGISTRATION_LEN: u64 = 64;

/// A code pointer with its pointer-authentication code taken off (a task's
/// addresses are 48 bits): where the CPU is to start.
pub(super) const fn strip(p: u64) -> u64 {
    p & 0x0000_ffff_ffff_ffff
}

/// `_pthread_priority_make_from_thread_qos(THREAD_QOS_LEGACY, 0, 0)`: the
/// default QoS class, which the main thread runs at.
pub(super) const PRIORITY_DEFAULT: u64 = 0x8ff;

impl Kernel {
    /// `bsdthread_register(threadstart, wqthread, pthsize, data, datasize,
    /// dispatchqueue_offset)`: the features.
    #[allow(clippy::unused_self)]
    pub(super) fn darwin_bsdthread_register(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(d) = cx.cur.darwin.as_ref() else {
            return Call::fail(Errno::EINVAL);
        };
        let mut reg = Pthread {
            start: strip(a[0]),
            wqthread: strip(a[1]),
            size: a[2] & 0xffff_ffff,
            dispatch_queue_offset: a[5],
            ..Pthread::default()
        };
        let (data, len) = (a[3], a[4].min(REGISTRATION_LEN));
        if data != 0 && len >= 36 {
            let Ok(raw) = mem.read_vec(data, len as usize) else {
                return Call::fail(Errno::EFAULT);
            };
            let u32_at =
                |o: usize| u64::from(u32::from_le_bytes(raw[o..o + 4].try_into().unwrap()));
            reg.dispatch_queue_offset = u64::from_le_bytes(raw[8..16].try_into().unwrap());
            reg.tsd_offset = u32_at(24);
            reg.thread_self_offset = u32_at(32);
            // What goes back: the version understood, the main thread's
            // priority, no stack address hint, the default mutex policy.
            let mut out = raw.clone();
            out[0..8].copy_from_slice(&len.to_le_bytes());
            out[16..24].copy_from_slice(&PRIORITY_DEFAULT.to_le_bytes());
            if len >= 44 {
                out[36..44].fill(0);
            }
            if len >= 48 {
                out[44..48].fill(0);
            }
            if mem.write(data, &out).is_err() {
                return Call::fail(Errno::EFAULT);
            }
        }
        let mut st = d.state.lock().unwrap();
        if st.pthread.is_some() {
            return Call::fail(Errno::EINVAL);
        }
        st.pthread = Some(reg);
        Call::done(FEATURES as i64, Post::Bsd)
    }

    /// `bsdthread_create(func, func_arg, stack, pthread, flags)`: the
    /// `pthread_t`.
    pub(super) fn darwin_bsdthread_create(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let (func, arg, stack, pthread, flags) = (a[0], a[1], a[2], a[3], a[4] & 0xffff_ffff);
        let Some(reg) = cx
            .cur
            .darwin
            .as_ref()
            .and_then(|d| d.state.lock().unwrap().pthread)
        else {
            return Call::fail(Errno::EINVAL);
        };
        // The kernel no longer allocates threads' stacks.
        if flags & START_CUSTOM == 0 {
            return Call::fail(Errno::EINVAL);
        }
        let flags = (flags & !START_SUSPENDED) | START_TSD_BASE_SET;
        let start = Start {
            arch: self.arch,
            pc: reg.start,
            sp: stack,
            regs: [pthread, 0, func, arg, stack, flags],
            tsd: pthread + reg.tsd_offset,
            thread_self: reg.thread_self_offset,
        };
        // The `clone` a new thread is, the embedder's policy's to refuse
        // (before the process table is locked: a denial may end the caller).
        if let Err(e) = self.darwin_policy(cx, &[Sysno::Clone], mem) {
            return Call::done(e, Post::Bsd);
        }
        let mut sh = self.shared.lock().unwrap();
        match self.darwin_new_thread(&mut sh, cx, &start, vcpu, mem) {
            Ok(_) => Call::done(pthread as i64, Post::Bsd),
            Err(e) => Call::done(e, Post::Bsd),
        }
    }

    /// A new thread of the caller's process starting at `start` (the port
    /// name it gets goes in `x1`): its thread ID and port name, or an error
    /// (a Linux `-errno`).
    pub(super) fn darwin_new_thread(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        start: &Start,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<(i32, u32), i64> {
        let Some(space) = self.darwin_space(cx) else {
            return Err(err(Errno::EINVAL));
        };
        let ca = CloneArgs {
            flags: CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SYSVSEM,
            stack_ptr: start.sp,
            parent_tid: 0,
            child_tid: 0,
            tls: 0,
            exit_signal: 0,
            pidfd_ptr: 0,
            cgroup: None,
        };
        let tid = self.do_clone(sh, cx, &ca, vcpu, mem);
        if super::is_err(tid) {
            return Err(tid);
        }
        let tid = tid as i32;
        let port = ipc::Port::new(Some(Kobj::Thread(tid)));
        let name = space.lock().unwrap().insert(port.send_right());
        if start.thread_self != 0 {
            let _ = mem.write_u64(start.tsd + start.thread_self, u64::from(name));
        }
        let Some(child) = sh
            .procs
            .iter_mut()
            .flatten()
            .find(|p| p.info.pid == tid && p.info.tgid == cx.cur.tgid)
        else {
            return Err(err(Errno::EAGAIN));
        };
        if let Some(d) = child.info.darwin.as_mut() {
            d.scratch = 0;
            d.thread_kport = port;
            d.thread_port = name;
            d.special_reply = 0;
            d.wq = None;
            d.fresh_thread();
        }
        if let Some(v) = child.vcpu.as_mut() {
            start.apply(v.as_mut(), name);
        }
        Ok((tid, name))
    }

    /// `bsdthread_terminate(stackaddr, freesize, port, joinsem)`: signal the
    /// joiner's semaphore, free the stack (the one the thread runs on: it
    /// never returns to it), drop the thread's port name, and end the
    /// thread.
    pub(super) fn darwin_bsdthread_terminate(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let (stack, size, port, sem) = (a[0], a[1], a[2] as u32, a[3] as u32);
        if sem != 0 {
            let _ = self.darwin_semaphore(cx, crate::darwin::abi::trap::SEMAPHORE_SIGNAL, sem);
        }
        if size != 0 {
            let _ = self.dispatch(
                cx,
                crate::abi::arch::Sysno::Munmap,
                super::linux_nr(crate::abi::arch::Sysno::Munmap),
                &[stack, size, 0, 0, 0, 0],
                vcpu,
                mem,
            );
        }
        if port != 0
            && let Some(space) = self.darwin_space(cx)
        {
            space.lock().unwrap().deallocate(port);
        }
        Call::linux(crate::abi::arch::Sysno::Exit, [0; 6], Post::Bsd)
    }

    /// The thread ID the thread port `name` names in the caller's task.
    pub(super) fn darwin_thread_of(&self, cx: &ServiceCtx, name: u32) -> Option<i32> {
        let space = self.darwin_space(cx)?;
        let sp = space.lock().unwrap();
        match sp.send_port(name)?.kobj.clone()? {
            Kobj::Thread(tid) => Some(tid),
            _ => None,
        }
    }
}

/// How a new thread starts: its registers, and its TSD base.
#[derive(Debug, Clone)]
pub(super) struct Start {
    /// The CPU it starts on: which registers these are.
    pub(super) arch: crate::abi::Arch,
    pub(super) pc: u64,
    pub(super) sp: u64,
    /// `x0`–`x5` (`x1`, the thread's port, is filled in); on x86-64 `rdi`,
    /// `rsi`, `rdx`, `rcx`, `r8`, `r9`.
    pub(super) regs: [u64; 6],
    /// `TPIDRRO_EL0`; on x86-64 `gs` base.
    pub(super) tsd: u64,
    /// Where in the TSD the thread's port goes (0: nowhere).
    pub(super) thread_self: u64,
}

impl Start {
    /// Point `v` at the entry with these registers, `port` in `x1`.
    pub(super) fn apply(&self, v: &mut dyn Vcpu, port: u32) {
        if self.arch == crate::abi::Arch::X86_64 {
            return super::x86::start_thread(self, v, port);
        }
        for (i, r) in self.regs.iter().enumerate() {
            v.set_reg(i, if i == 1 { u64::from(port) } else { *r });
        }
        v.set_sp(self.sp);
        // No frame above the entry.
        v.set_reg(29, 0);
        v.set_reg(30, 0);
        v.set_tls_ro(self.tsd);
        v.set_pc(self.pc);
    }
}
