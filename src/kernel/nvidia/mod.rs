//! The NVIDIA device files, proxied to the host's driver (opt-in: see
//! [`crate::nvidia`], which also says what this costs the sandbox).
//!
//! The design follows gVisor's nvproxy (`pkg/sentry/devices/nvproxy`,
//! Apache-2.0), written anew for nixvm:
//!
//! * **Opening** `/dev/nvidiactl`, `/dev/nvidia<N>` or `/dev/nvidia-uvm`
//!   opens the host's node; the guest's descriptor ([`NvFile`]) holds the
//!   host one, closed with the last guest copy.
//! * **`ioctl`**: the argument struct is copied in from guest memory into a
//!   host buffer, and the host `ioctl` is made on that. Each pointer in it
//!   (control parameters, allocation parameters, the rights mask, an event
//!   buffer, a transfer's inner struct) is copied the same way and replaced
//!   by the host buffer's address; each descriptor (the `fd` of a mapping
//!   context or an OS event, `ctl_fd`, UVM's `rmCtrlFd` and `uvmFd`) is
//!   replaced by the host descriptor of the guest's — only ever an NVIDIA
//!   descriptor of the same guest process, else `-1`. Results are copied
//!   back, with the guest's own pointers and descriptors put back. Nothing
//!   the guest passes is ever handed to the host as an address or a
//!   descriptor number of nixvm's own.
//! * **Allowlists** ([`abi`]): only the escapes, control commands, object
//!   classes and UVM ioctls listed there pass; others fail (a control or an
//!   allocation with `NV_ERR_NOT_SUPPORTED` / `NV_ERR_INVALID_CLASS`, as the
//!   driver answers what it doesn't know; anything else `EINVAL`/`ENOTTY`)
//!   and are logged with `NIXVM_LOG_DENIALS=1`. Guest memory the driver
//!   would pin by address (`NV01_MEMORY_SYSTEM_OS_DESCRIPTOR`, UVM's tools
//!   and HMM paths) is refused: a guest address isn't a host one, and a
//!   guest range needn't be contiguous in host memory.
//! * **UVM** runs every VA space in multi-process sharing mode
//!   (`UVM_INIT_FLAGS_MULTI_PROCESS_SHARING_MODE`, as gVisor does): the
//!   driver then never ties it to the calling process's memory — nixvm's —
//!   so no HMM or pageable-memory access reaches it (CUDA reports
//!   `PAGEABLE_MEMORY_ACCESS` 0). Managed memory (`cuMemAllocManaged`)
//!   still works, host and GPU alike: it lives in UVM's own mappings, which
//!   the guest maps as device windows (see `mmap` below), the CPU's faults
//!   on them served by UVM in nixvm's address space.
//! * **`mmap`** of a device: the host file is mapped in nixvm (a frontend
//!   one wherever the host puts it; a UVM one exactly at the guest address,
//!   which UVM requires to equal the offset, and only where nixvm has
//!   nothing — `MAP_FIXED_NOREPLACE`); that host memory becomes a device
//!   window of guest-physical memory past the frame pool
//!   ([`crate::vcpu::phys::DeviceWindow`]), which KVM maps through a memory
//!   slot of its own; and the guest's mapping maps the window's pages like a
//!   shared-memory file ([`crate::vcpu::filemap::FileObj::device`]). The
//!   last mapping gone, the window goes: its memory slot first, then the
//!   host mapping.
//! * **Waiting** on a descriptor (`poll`, `select`, `epoll_wait`: how CUDA
//!   waits for the GPU with `CU_CTX_SCHED_BLOCKING_SYNC`, on the OS events
//!   of `NV_ESC_ALLOC_OS_EVENT`/`NV01_EVENT_OS_EVENT`): the readiness is the
//!   host descriptor's ([`Kernel::nvidia_ready`]); one found not ready is
//!   remembered, and once every task waits, the scheduler waits on the
//!   remembered host descriptors ([`Kernel::nvidia_idle`]) instead of
//!   sleeping, the GPU's interrupt waking it. The driver has no `read`.

pub(super) mod abi;
mod host;
pub(super) mod nodes;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{Errno, Fd, Kernel, ServiceCtx, err};
use crate::vcpu::GuestMemory;
use crate::vcpu::mem::{PAGE_SIZE, Prot};
use abi::UvmFd;

/// Which device node a descriptor is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Node {
    /// `/dev/nvidiactl`.
    Ctl,
    /// `/dev/nvidia<minor>`.
    Gpu(u32),
    /// `/dev/nvidia-uvm`.
    Uvm,
    /// `/dev/nvidia-caps/nvidia-cap<minor>`: a capability, only ever opened
    /// (holding it open is what it grants).
    Cap(u32),
}

impl Node {
    /// A frontend node: `nvidiactl` or a GPU's (not UVM).
    fn frontend(self) -> bool {
        matches!(self, Self::Ctl | Self::Gpu(_))
    }

    /// Its guest (and host) path.
    #[must_use]
    pub fn path(self) -> String {
        match self {
            Self::Ctl => nodes::CTL.into(),
            Self::Gpu(m) => nodes::gpu(m),
            Self::Uvm => nodes::UVM.into(),
            Self::Cap(m) => format!("{}/nvidia-cap{m}", nodes::CAPS),
        }
    }
}

/// An open NVIDIA device: shared by `dup`s and `fork` copies, closing the
/// host descriptor with the last.
#[derive(Debug, Clone)]
pub struct NvFile(Arc<NvInner>);

#[derive(Debug)]
struct NvInner {
    node: Node,
    rdev: u64,
    host: oscall::OwnedHandle,
    /// A UVM VA space nixvm put in sharing mode though the guest didn't ask
    /// (see [`Kernel::nvidia_uvm_ioctl`]).
    sharing_added: AtomicBool,
    /// A host `poll` of nixvm's own ([`Kernel::nvidia_idle`]) saw an event
    /// the guest hasn't been told of yet. The driver reports a dataless
    /// event to one `poll` only (`nvidia_poll` clears
    /// `dataless_event_pending`), so it's kept here for the guest's.
    pending: AtomicBool,
}

impl NvFile {
    #[must_use]
    pub fn node(&self) -> Node {
        self.0.node
    }

    /// The node's device number (`fstat`).
    #[must_use]
    pub fn rdev(&self) -> u64 {
        self.0.rdev
    }

    /// The inode `fstat` reports: one per node.
    #[must_use]
    pub fn inode(&self) -> u64 {
        0x4e56_f000
            + match self.0.node {
                Node::Ctl => 0,
                Node::Uvm => 1,
                Node::Gpu(m) => 2 + u64::from(m),
                Node::Cap(m) => 0x800 + u64::from(m),
            }
    }

    fn raw(&self) -> i32 {
        self.0.host.as_raw()
    }
}

/// The driver as attached to a kernel ([`Kernel::attach_nvidia`]).
#[derive(Debug)]
pub(super) struct NvState {
    host: Arc<crate::nvidia::NvidiaHost>,
    /// `NIXVM_LOG_DENIALS`: say what's refused.
    log: bool,
    /// Bytes of guest memory moved to host memory for the driver to pin
    /// ([`Kernel::nv_os_descriptor`]), at most the guest's RAM.
    pinned: Arc<std::sync::atomic::AtomicU64>,
    /// The descriptors found not ready since the scheduler last waited on
    /// them ([`Kernel::nvidia_idle`]). A leaf lock: nothing is taken under
    /// it.
    watch: std::sync::Mutex<Vec<std::sync::Weak<NvInner>>>,
    /// The RM objects pinning moved memory ([`Kernel::nv_os_descriptor`]),
    /// each holding its memory's charge, and every charge yet live (to find
    /// that of a window registered again). A leaf lock.
    pins: std::sync::Mutex<Pins>,
}

/// See [`NvState::pins`].
#[derive(Debug, Default)]
struct Pins {
    holds: Vec<PinHold>,
    charges: Vec<std::sync::Weak<PinCharge>>,
}

/// An RM object (`object`, child of `parent`, of client `client`) the
/// driver keeps memory pinned for, allocated through `owner`: the driver
/// frees it on `NV_ESC_RM_FREE` of it, its parent or its client, or with
/// its descriptor.
#[derive(Debug)]
struct PinHold {
    owner: std::sync::Weak<NvInner>,
    client: u32,
    parent: u32,
    object: u32,
    charge: Arc<PinCharge>,
}

impl Pins {
    /// Drop the holds whose descriptor is gone (the driver freed their
    /// objects with it) and the charges no longer live.
    fn prune(&mut self) {
        self.holds.retain(|h| h.owner.strong_count() > 0);
        self.charges.retain(|c| c.strong_count() > 0);
    }

    /// The live charge of moved memory holding host address `at`.
    fn charge_at(&self, at: usize) -> Option<Arc<PinCharge>> {
        self.charges
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .find(|c| (c.base..c.base + c.len as usize).contains(&at))
    }

    /// `NV_ESC_RM_FREE` of `object` of `client` succeeded: what it pinned,
    /// its children's or its client's, is unpinned.
    fn freed(&mut self, client: u32, object: u32) {
        self.holds.retain(|h| {
            h.client != client || (object != client && h.object != object && h.parent != object)
        });
    }

    /// `NV_ESC_RM_DUP_OBJECT` made `dst` (`(client, parent, object)`)
    /// through `owner` a duplicate of `src` (`(client, object)`): it pins
    /// what that does.
    fn duped(&mut self, owner: &Arc<NvInner>, dst: (u32, u32, u32), src: (u32, u32)) {
        let charge = self
            .holds
            .iter()
            .find(|h| h.client == src.0 && h.object == src.1)
            .map(|h| Arc::clone(&h.charge));
        if let Some(charge) = charge {
            self.holds.push(PinHold {
                owner: Arc::downgrade(owner),
                client: dst.0,
                parent: dst.1,
                object: dst.2,
                charge,
            });
        }
    }
}

/// Guest memory moved to host memory for the driver to pin, accounted in
/// [`NvState::pinned`] for as long as anything holds it: its device window
/// (while the guest maps it) and each RM object pinning it (while the
/// driver keeps it pinned, whatever the guest unmapped).
#[derive(Debug)]
struct PinCharge {
    base: usize,
    len: u64,
    total: Arc<std::sync::atomic::AtomicU64>,
}

impl Drop for PinCharge {
    fn drop(&mut self) {
        self.total.fetch_sub(self.len, Ordering::AcqRel);
    }
}

/// What the device window of moved memory owns: the host memory, and a
/// hold on its charge.
struct Pinned {
    _map: host::HostMap,
    _charge: Arc<PinCharge>,
}

/// What `/proc/<pid>/maps` calls guest memory moved for the driver to pin
/// ([`Kernel::nv_os_descriptor`]).
const PINNED: &str = "/dev/nvidiactl (pinned)";

/// The host memory behind guest `[start, end)` if one device window holds
/// it all, in order (see [`Kernel::nv_os_descriptor`]).
fn window_host(mem: &GuestMemory, start: u64, end: u64) -> Option<*mut u8> {
    let (m, first) = mem.file_map_at(start)?;
    let obj = m.obj?;
    let pa = obj.device_pa()? + first * PAGE_SIZE;
    let mut page = start + PAGE_SIZE;
    while page < end {
        let (m, idx) = mem.file_map_at(page)?;
        if !m.obj.is_some_and(|o| Arc::ptr_eq(&o, &obj))
            || idx != first + (page - start) / PAGE_SIZE
        {
            return None;
        }
        mem.page_prot(page)?;
        page += PAGE_SIZE;
    }
    mem.page_prot(start)?;
    let (host, left) = mem.phys_arc().device_host(pa)?;
    (left >= end - start).then_some(host)
}

/// A host descriptor in place of a guest one: the guest's descriptor
/// `guest` if it is an NVIDIA one `want` accepts, else `-1` (which the
/// driver refuses) — never a number of nixvm's own.
fn host_fd(cx: &ServiceCtx, guest: i64, want: impl Fn(Node) -> bool) -> i32 {
    let Ok(n) = i32::try_from(guest) else {
        return -1;
    };
    match cx.cur.fds.get(n) {
        Some(Fd::Nvidia(f)) if want(f.node()) => f.raw(),
        _ => -1,
    }
}

fn get32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
fn get64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}
fn put32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// Guest memory to a fresh host buffer.
fn read_in(mem: &GuestMemory, addr: u64, len: usize) -> Result<Vec<u8>, i64> {
    let mut b = vec![0u8; len];
    mem.read(addr, &mut b).map_err(|_| err(Errno::EFAULT))?;
    Ok(b)
}

fn write_out(mem: &mut GuestMemory, addr: u64, b: &[u8]) -> Result<(), i64> {
    mem.write(addr, b).map_err(|_| err(Errno::EFAULT))
}

/// A host buffer's address, as the driver's `NvP64` fields take it.
fn addr_of(b: &mut [u8]) -> u64 {
    if b.is_empty() {
        0
    } else {
        b.as_mut_ptr() as u64
    }
}

impl Kernel {
    /// Give the guest the host's NVIDIA driver (see [`crate::nvidia`]): from
    /// now on its device nodes open to the host's, through the proxy.
    ///
    /// # Errors
    /// `EBUSY` if it was given already.
    pub fn attach_nvidia(&self, host: crate::nvidia::NvidiaHost) -> Result<(), i64> {
        let log = crate::env::var("NIXVM_LOG_DENIALS").is_some_and(|v| !v.is_empty() && v != "0");
        let host = Arc::new(host);
        self.nvidia
            .set(NvState {
                host: Arc::clone(&host),
                log,
                pinned: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                watch: std::sync::Mutex::new(Vec::new()),
                pins: std::sync::Mutex::new(Pins::default()),
            })
            .map_err(|_| err(Errno::EBUSY))?;
        let mut vfs = self.vfs.lock().unwrap();
        vfs.enter(0, "/");
        // The device nodes themselves are `/dev`'s own entries
        // (`DevFs::with_nvidia`), so `ls /dev` lists them.
        for (point, fs) in nodes::mounts(&host) {
            vfs.mount(point, fs);
        }
        Ok(())
    }

    /// `poll` readiness of `file`: the host descriptor's, or an event a
    /// host `poll` of nixvm's saw for it. One with no event waiting is
    /// remembered for [`Kernel::nvidia_idle`] to wait on, should
    /// its caller block.
    pub(super) fn nvidia_ready(&self, file: &NvFile) -> u32 {
        let mut r = host::ready(&file.0.host);
        if file.0.pending.swap(false, Ordering::AcqRel) {
            r |= host::POLL_EVENT;
        }
        if r == 0
            && let Some(st) = self.nvidia.get()
        {
            let mut w = st.watch.lock().unwrap();
            if !w
                .iter()
                .any(|x| std::ptr::eq(x.as_ptr(), Arc::as_ptr(&file.0)))
            {
                w.push(Arc::downgrade(&file.0));
            }
        }
        r
    }

    /// Whether some task may be waiting on an NVIDIA descriptor: the GPU can
    /// wake it with no event the scheduler sees.
    pub(super) fn nvidia_waiting(&self) -> bool {
        self.nvidia.get().is_some_and(|st| {
            st.watch
                .lock()
                .unwrap()
                .iter()
                .any(|w| w.strong_count() > 0)
        })
    }

    /// The scheduler has nothing to run: wait up to `ns` on the host
    /// descriptors found not ready ([`Kernel::nvidia_ready`]) rather than
    /// sleep. `false` if there are none (the caller sleeps); else `true`,
    /// having waited — and, if one became ready, ticked the I/O event clock
    /// so that the blocked tasks look again. The list is taken: the tasks
    /// still waiting put their descriptors back when they look again.
    pub(super) fn nvidia_idle(&self, ns: u64) -> bool {
        let Some(st) = self.nvidia.get() else {
            return false;
        };
        let files: Vec<Arc<NvInner>> = std::mem::take(&mut *st.watch.lock().unwrap())
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        if files.is_empty() {
            return false;
        }
        let fds: Vec<&oscall::OwnedHandle> = files.iter().map(|f| &f.host).collect();
        let ready = host::wait_any(&fds, std::time::Duration::from_nanos(ns));
        for &i in &ready {
            files[i].pending.store(true, Ordering::Release);
        }
        if !ready.is_empty() {
            self.io_events.fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    /// Say that something was refused, with `NIXVM_LOG_DENIALS`.
    fn nv_deny(&self, cx: &ServiceCtx, what: &str) {
        if self.nvidia.get().is_some_and(|s| s.log) {
            self.trace_line(format!(
                "nixvm: nvidia: refused {what} (pid {})",
                cx.cur.pid
            ));
        }
    }

    /// Open `abs` if it is one of the driver's nodes: `None` when it isn't
    /// (or no driver is attached), else the descriptor or the error.
    pub(super) fn open_nvidia(&self, cx: &mut ServiceCtx, abs: &str, flags: u64) -> Option<i64> {
        const O_CLOEXEC: u64 = 0o2_000_000;
        let st = self.nvidia.get()?;
        let (node, rdev) = if abs == nodes::CTL {
            (Node::Ctl, st.host.ctl_rdev())
        } else if abs == nodes::UVM {
            (Node::Uvm, st.host.uvm_rdev()?)
        } else if let Some(cap) = abs
            .strip_prefix(nodes::CAPS)
            .and_then(|r| r.strip_prefix("/nvidia-cap"))
        {
            let minor = cap.parse::<u32>().ok()?;
            let c = st.host.caps().iter().find(|c| c.minor == minor)?;
            (Node::Cap(minor), c.rdev)
        } else {
            let minor = abs.strip_prefix("/dev/nvidia")?.parse::<u32>().ok()?;
            let g = st.host.gpus().iter().find(|g| g.minor == minor)?;
            (Node::Gpu(minor), g.rdev)
        };
        let host = match host::open(&node.path()) {
            Ok(h) => h,
            Err(e) => return Some(super::io_errno(&e)),
        };
        let file = NvFile(Arc::new(NvInner {
            node,
            rdev,
            host,
            sharing_added: AtomicBool::new(false),
            pending: AtomicBool::new(false),
        }));
        let fd = cx.cur.fds.alloc(Fd::Nvidia(file));
        cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
        Some(i64::from(fd))
    }

    /// An `ioctl` on an NVIDIA descriptor.
    pub(super) fn nvidia_ioctl(
        &self,
        cx: &mut ServiceCtx,
        file: &NvFile,
        req: u32,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        match file.node() {
            Node::Uvm => return self.nvidia_uvm_ioctl(cx, file, req, arg, mem),
            Node::Cap(_) => return err(Errno::ENOTTY),
            Node::Ctl | Node::Gpu(_) => {}
        }
        if abi::ioc_type(req) != abi::NV_IOCTL_MAGIC || req >> 30 != 3 {
            self.nv_deny(cx, &format!("ioctl {req:#x}"));
            return err(Errno::ENOTTY);
        }
        let (nr, size) = (abi::ioc_nr(req), abi::ioc_size(req));
        if nr == abi::NV_ESC_IOCTL_XFER_CMD {
            // A request too big for the ioctl number: `{cmd, size, ptr}`,
            // made here as the direct request it stands for.
            if size != abi::XFER_SIZE {
                return err(Errno::EINVAL);
            }
            let x = match read_in(mem, arg, abi::XFER_SIZE) {
                Ok(x) => x,
                Err(e) => return e,
            };
            let (inner, isize) = (get32(&x, 0), get32(&x, 4) as usize);
            if inner == abi::NV_ESC_IOCTL_XFER_CMD || inner > 0xff || isize >= 1 << 14 {
                return err(Errno::EINVAL);
            }
            return self.nv_escape(cx, file, inner, isize, get64(&x, abi::XFER_PTR), mem);
        }
        self.nv_escape(cx, file, nr, size, arg, mem)
    }

    /// Escape `nr` with its `size`-byte argument at guest `arg`.
    #[allow(clippy::too_many_lines)]
    fn nv_escape(
        &self,
        cx: &mut ServiceCtx,
        file: &NvFile,
        nr: u32,
        size: usize,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let mut a = match read_in(mem, arg, size) {
            Ok(a) => a,
            Err(e) => return e,
        };
        let frontend = |n: Node| n.frontend();
        let r = match nr {
            _ if abi::SIMPLE_ESCAPES.contains(&(nr, size)) => {
                let r = self.nv_call(file, nr, &mut a);
                if r == 0 {
                    self.nv_track_free_dup(file, nr, &a);
                }
                r
            }
            abi::NV_ESC_CARD_INFO if size.is_multiple_of(abi::CARD_INFO_SIZE) => {
                self.nv_call(file, nr, &mut a)
            }
            abi::NV_ESC_ATTACH_GPUS_TO_FD if size.is_multiple_of(4) => {
                self.nv_call(file, nr, &mut a)
            }
            abi::NV_ESC_REGISTER_FD if size == abi::REGISTER_FD_SIZE => {
                let guest = get32(&a, 0);
                let fd = host_fd(cx, i64::from(guest as i32), |n| n == Node::Ctl);
                put32(&mut a, 0, fd as u32);
                let r = self.nv_call(file, nr, &mut a);
                put32(&mut a, 0, guest);
                r
            }
            abi::NV_ESC_ALLOC_OS_EVENT | abi::NV_ESC_FREE_OS_EVENT
                if size == abi::OS_EVENT_SIZE =>
            {
                let guest = get32(&a, abi::OS_EVENT_FD);
                let fd = host_fd(cx, i64::from(guest as i32), frontend);
                put32(&mut a, abi::OS_EVENT_FD, fd as u32);
                let r = self.nv_call(file, nr, &mut a);
                put32(&mut a, abi::OS_EVENT_FD, guest);
                r
            }
            abi::NV_ESC_RM_ALLOC_MEMORY if size == abi::NVOS02_FD_SIZE => {
                let class = get32(&a, abi::NVOS02_CLASS);
                if class == abi::NV01_MEMORY_SYSTEM_OS_DESCRIPTOR {
                    match self.nv_os_descriptor(cx, file, &mut a, mem) {
                        Ok(r) => r,
                        Err(e) => return e,
                    }
                } else if class != abi::NV01_MEMORY_SYSTEM {
                    self.nv_deny(cx, &format!("NV_ESC_RM_ALLOC_MEMORY class {class:#x}"));
                    put32(&mut a, abi::NVOS02_STATUS, abi::NV_ERR_NOT_SUPPORTED);
                    0
                } else {
                    let guest = get32(&a, abi::NVOS02_FD);
                    let fd = host_fd(cx, i64::from(guest as i32), frontend);
                    put32(&mut a, abi::NVOS02_FD, fd as u32);
                    let r = self.nv_call(file, nr, &mut a);
                    put32(&mut a, abi::NVOS02_FD, guest);
                    r
                }
            }
            abi::NV_ESC_RM_MAP_MEMORY if size == abi::NVOS33_FD_SIZE => {
                let guest = get32(&a, abi::NVOS33_FD);
                let fd = host_fd(cx, i64::from(guest as i32), frontend);
                put32(&mut a, abi::NVOS33_FD, fd as u32);
                let r = self.nv_call(file, nr, &mut a);
                put32(&mut a, abi::NVOS33_FD, guest);
                r
            }
            abi::NV_ESC_RM_GET_EVENT_DATA if size == abi::NVOS41_SIZE => {
                let ptr = get64(&a, abi::NVOS41_EVENT);
                // The driver dequeues the event before it copies it out, so
                // the buffer is the host's whatever the guest's is.
                let mut ev = vec![0u8; abi::NV_UNIX_EVENT_SIZE];
                put64(&mut a, abi::NVOS41_EVENT, addr_of(&mut ev));
                let r = self.nv_call(file, nr, &mut a);
                put64(&mut a, abi::NVOS41_EVENT, ptr);
                if r == 0 && write_out(mem, ptr, &ev).is_err() {
                    return err(Errno::EFAULT);
                }
                r
            }
            abi::NV_ESC_RM_CONTROL if size == abi::NVOS54_SIZE => {
                match self.nv_control(cx, file, &mut a, mem) {
                    Ok(r) => r,
                    Err(e) => return e,
                }
            }
            abi::NV_ESC_RM_ALLOC if size == abi::NVOS21_SIZE || size == abi::NVOS64_SIZE => {
                match self.nv_alloc(cx, file, &mut a, mem) {
                    Ok(r) => r,
                    Err(e) => return e,
                }
            }
            abi::NV_ESC_NUMA_INFO => {
                // The host's NUMA layout isn't the guest's; refusing is what
                // the driver does for a GPU without NUMA memory (gVisor too).
                return err(Errno::EINVAL);
            }
            _ => {
                self.nv_deny(cx, &format!("escape {nr:#x} (size {size})"));
                return err(Errno::EINVAL);
            }
        };
        if r < 0 {
            return r;
        }
        match write_out(mem, arg, &a) {
            Ok(()) => r,
            Err(e) => e,
        }
    }

    /// After a successful simple escape `nr` (argument `a`): an
    /// `NV_ESC_RM_FREE` unpins what it freed, an `NV_ESC_RM_DUP_OBJECT` of
    /// an object pinning memory pins it too (see [`NvState::pins`]).
    fn nv_track_free_dup(&self, file: &NvFile, nr: u32, a: &[u8]) {
        let Some(st) = self.nvidia.get() else {
            return;
        };
        match nr {
            // NVOS00_PARAMETERS: {hRoot, hObjectParent, hObjectOld, status}.
            abi::NV_ESC_RM_FREE if get32(a, 12) == abi::NV_OK => {
                st.pins.lock().unwrap().freed(get32(a, 0), get32(a, 8));
            }
            // NVOS55_PARAMETERS: {hClient, hParent, hObject, hClientSrc,
            // hObjectSrc, flags, status}.
            abi::NV_ESC_RM_DUP_OBJECT if get32(a, 24) == abi::NV_OK => {
                st.pins.lock().unwrap().duped(
                    &file.0,
                    (get32(a, 0), get32(a, 4), get32(a, 8)),
                    (get32(a, 12), get32(a, 16)),
                );
            }
            _ => {}
        }
    }

    /// The host `ioctl` for escape `nr` with argument `a` (patched to hold
    /// host addresses and descriptors only).
    #[allow(clippy::unused_self)]
    fn nv_call(&self, file: &NvFile, nr: u32, a: &mut [u8]) -> i64 {
        let req = abi::iowr(nr, a.len());
        // SAFETY: `a` is the whole argument struct of the request (its size
        // is the request's), and every pointer in it was replaced by one to a
        // live host buffer of the size the driver reads through it.
        match unsafe { host::ioctl(&file.0.host, req, a.as_mut_ptr()) } {
            Ok(r) => i64::from(r),
            Err(e) => super::io_errno(&e),
        }
    }

    /// `NV_ESC_RM_CONTROL`: `NVOS54_PARAMETERS` in `a`.
    fn nv_control(
        &self,
        cx: &ServiceCtx,
        file: &NvFile,
        a: &mut [u8],
        mem: &mut GuestMemory,
    ) -> Result<i64, i64> {
        let cmd = get32(a, abi::NVOS54_CMD);
        let ptr = get64(a, abi::NVOS54_PARAMS);
        let len = get32(a, abi::NVOS54_PARAMS_SIZE) as usize;
        if cmd == abi::GPU_GET_PIDS {
            // No process (see `abi::GPU_GET_PIDS`): the host's aren't the
            // guest's to see.
            if ptr == 0 || !(abi::GET_PIDS_NUM + 4..=abi::MAX_CONTROL_PARAMS).contains(&len) {
                put32(a, abi::NVOS54_STATUS, abi::NV_ERR_INVALID_ARGUMENT);
                return Ok(0);
            }
            let mut params = read_in(mem, ptr, len)?;
            put32(&mut params, abi::GET_PIDS_NUM, 0);
            write_out(mem, ptr, &params)?;
            put32(a, abi::NVOS54_STATUS, abi::NV_OK);
            return Ok(0);
        }
        if cmd == abi::GPU_GET_PID_INFO {
            self.nv_deny(cx, "control GPU_GET_PID_INFO (host processes)");
            put32(a, abi::NVOS54_STATUS, abi::NV_ERR_NOT_SUPPORTED);
            return Ok(0);
        }
        let embedded = abi::embedded(cmd);
        if embedded.is_none() && !abi::control_allowed(cmd, len) {
            self.nv_deny(cx, &format!("control {cmd:#010x} (paramsSize {len})"));
            put32(a, abi::NVOS54_STATUS, abi::NV_ERR_NOT_SUPPORTED);
            return Ok(0);
        }
        let bad = match embedded {
            Some((size, _)) => len != size || ptr == 0,
            None => len > abi::MAX_CONTROL_PARAMS || (ptr == 0) != (len == 0),
        };
        if bad {
            put32(a, abi::NVOS54_STATUS, abi::NV_ERR_INVALID_ARGUMENT);
            return Ok(0);
        }
        let mut params = read_in(mem, ptr, len)?;
        // The buffers the parameters point at: copied to host ones, their
        // pointers (and a size lowered to what the driver uses) patched,
        // and put back after the call. `(offset, guest pointer, buffer,
        // size field and its guest value)`.
        let mut bufs = Vec::new();
        for &(off, l) in embedded.map_or(&[][..], |(_, b)| b) {
            let gp = get64(&params, off);
            let (bytes, size_field) = match l {
                abi::Len::Unused => (0, None),
                abi::Len::Count(c, elem) => (get32(&params, c) as usize * elem, None),
                abi::Len::Bytes(s, max) => {
                    let n = get32(&params, s);
                    let low = n.min(max as u32);
                    put32(&mut params, s, low);
                    (low as usize, Some((s, n)))
                }
            };
            if bytes > abi::MAX_CONTROL_PARAMS {
                put32(a, abi::NVOS54_STATUS, abi::NV_ERR_INVALID_ARGUMENT);
                return Ok(0);
            }
            let mut buf = if gp == 0 || bytes == 0 {
                Vec::new()
            } else {
                read_in(mem, gp, bytes)?
            };
            put64(&mut params, off, addr_of(&mut buf));
            bufs.push((off, gp, buf, size_field));
        }
        put64(a, abi::NVOS54_PARAMS, addr_of(&mut params));
        let r = self.nv_call(file, abi::NV_ESC_RM_CONTROL, a);
        put64(a, abi::NVOS54_PARAMS, ptr);
        for (off, gp, buf, size_field) in &bufs {
            put64(&mut params, *off, *gp);
            if let Some((s, n)) = size_field {
                put32(&mut params, *s, *n);
            }
            if r == 0 && !buf.is_empty() {
                write_out(mem, *gp, buf)?;
            }
        }
        if r == 0 {
            write_out(mem, ptr, &params)?;
        }
        Ok(r)
    }

    /// `NV_ESC_RM_ALLOC_MEMORY` of an `NV01_MEMORY_SYSTEM_OS_DESCRIPTOR`
    /// (`a`: `nv_ioctl_nvos02_parameters_with_fd`): the driver pins the
    /// caller's memory at `pMemory` (`cuMemHostRegister`, CUDA's own staging
    /// buffers). A guest address isn't one of nixvm's, and the guest's pages
    /// aren't contiguous in host memory. So:
    ///
    /// * a range wholly in one device window — memory moved here by an
    ///   earlier registration (registered again after
    ///   `cuMemHostUnregister`), or a device's own memory — is given to the
    ///   driver as the window's host memory, as it is;
    /// * else the range moves to shared host memory mapped contiguously in
    ///   nixvm — its bytes copied, the guest's mapping of it replaced by one
    ///   of that memory (a device window, shared from then on) — and the
    ///   driver pins that. Only memory whose pages are the caller's own
    ///   moves, as Linux's pinning makes them (breaking copy-on-write):
    ///   anonymous memory, private or shared (`MAP_SHARED|MAP_ANONYMOUS`), a
    ///   file's private mapping, memory moved by an earlier registration;
    ///   all of one protection, read-write; at most the guest's RAM in all.
    ///   A file's shared mapping (a memfd's, `/dev/shm`'s, a regular
    ///   file's) can't move — its pages are the file's, which other mappers
    ///   and `read`/`write` see — and is refused with
    ///   `NV_ERR_INVALID_ARGUMENT` (`CUDA_ERROR_INVALID_VALUE`, what a
    ///   regular file's shared mapping gets on Linux).
    ///
    /// The moved memory stays shared after `fork` (Linux gives the child a
    /// copy of pinned pages instead).
    fn nv_os_descriptor(
        &self,
        cx: &ServiceCtx,
        file: &NvFile,
        a: &mut [u8],
        mem: &mut GuestMemory,
    ) -> Result<i64, i64> {
        let refuse = |a: &mut [u8], why: &str| {
            self.nv_deny(cx, &format!("OS descriptor: {why}"));
            put32(a, abi::NVOS02_STATUS, abi::NV_ERR_INVALID_ARGUMENT);
            Ok(0)
        };
        let Some(st) = self.nvidia.get() else {
            return Err(err(Errno::ENODEV));
        };
        let va = get64(a, abi::NVOS02_MEMORY);
        let limit = get64(a, abi::NVOS02_LIMIT);
        let start = va - va % PAGE_SIZE;
        let Some(end) = va
            .checked_add(limit)
            .and_then(|e| e.checked_add(1))
            .and_then(|e| e.checked_next_multiple_of(PAGE_SIZE))
        else {
            return refuse(a, "bad range");
        };
        let n = end - start;
        if let Some(host) = window_host(mem, start, end) {
            let at = host as u64 + (va - start);
            // Memory moved by an earlier registration: pinned again, its
            // charge held by this object too.
            let charge = st.pins.lock().unwrap().charge_at(at as usize);
            return Ok(self.nv_pin(file, a, at, charge));
        }
        let phys = mem.phys_arc();
        let Some(prot) = mem.page_prot(start) else {
            return refuse(a, "unmapped memory");
        };
        let mut page = start;
        while page < end {
            let own = mem.file_map_at(page).is_none_or(|(m, _)| {
                // A shared anonymous mapping is a shared-memory object of its
                // own (a fork child sharing it keeps the old pages).
                let shared_anon = m.dev == 1 && m.obj.as_ref().is_some_and(|o| o.is_shmem());
                !m.shared || shared_anon || &*m.name == PINNED
            });
            if mem.page_prot(page) != Some(prot) || !own {
                let what = format!(
                    "{va:#x}+{n:#x}: not the caller's own memory of one protection at {page:#x} \
                     ({:?} {:?})",
                    mem.page_prot(page),
                    mem.file_map_at(page).map(|(m, _)| m.name),
                );
                return refuse(a, &what);
            }
            page += PAGE_SIZE;
        }
        if !prot.contains(Prot::READ) || !prot.contains(Prot::WRITE) {
            return refuse(a, "not read-write memory");
        }
        let Ok(hlen) = usize::try_from(n) else {
            return refuse(a, "bad range");
        };
        st.pins.lock().unwrap().prune();
        let total = st.pinned.fetch_add(n, Ordering::AcqRel) + n;
        if total > phys.len() as u64 {
            st.pinned.fetch_sub(n, Ordering::AcqRel);
            return refuse(a, "more than the guest's RAM");
        }
        let mut charge = PinCharge {
            base: 0,
            len: n,
            total: Arc::clone(&st.pinned),
        };
        let bytes = mem.read_vec(start, hlen).map_err(|_| err(Errno::EFAULT))?;
        let map = host::map_shared(hlen).map_err(|e| super::io_errno(&e))?;
        let host = map.ptr();
        charge.base = host as usize;
        let charge = Arc::new(charge);
        st.pins
            .lock()
            .unwrap()
            .charges
            .push(Arc::downgrade(&charge));
        let pinned = Pinned {
            _map: map,
            _charge: Arc::clone(&charge),
        };
        // SAFETY: `map` is the live read-write mapping of `n` bytes at
        // `host`, owned by the window from here on.
        let Some(pa) = (unsafe { phys.map_device(host, n, true, Box::new(pinned)) }) else {
            return Err(err(Errno::ENOMEM));
        };
        phys.write(pa, &bytes);
        let obj = crate::vcpu::filemap::FileObj::device(Arc::clone(&phys), mem.allocator(), pa, n);
        let map = crate::vcpu::filemap::FileMap {
            obj: Some(obj),
            pgoff: 0,
            shared: true,
            maywrite: true,
            name: PINNED.into(),
            dev: 6,
            ino: file.inode(),
            file: None,
        };
        if mem.map_file(start, n, prot, map).is_err() {
            return Err(err(Errno::ENOMEM));
        }
        Ok(self.nv_pin(file, a, host as u64 + (va - start), Some(charge)))
    }

    /// The OS descriptor allocation `a` made on host memory at `host` in
    /// place of the guest's address (and no mapping descriptor). The object
    /// made holds `charge` (that memory's) for as long as the driver keeps
    /// it.
    fn nv_pin(
        &self,
        file: &NvFile,
        a: &mut [u8],
        host: u64,
        charge: Option<Arc<PinCharge>>,
    ) -> i64 {
        let va = get64(a, abi::NVOS02_MEMORY);
        let guest_fd = get32(a, abi::NVOS02_FD);
        put64(a, abi::NVOS02_MEMORY, host);
        put32(a, abi::NVOS02_FD, u32::MAX);
        let r = self.nv_call(file, abi::NV_ESC_RM_ALLOC_MEMORY, a);
        put64(a, abi::NVOS02_MEMORY, va);
        put32(a, abi::NVOS02_FD, guest_fd);
        if r == 0
            && get32(a, abi::NVOS02_STATUS) == abi::NV_OK
            && let (Some(charge), Some(st)) = (charge, self.nvidia.get())
        {
            // NVOS02_PARAMETERS: {hRoot, hObjectParent, hObjectNew, ...}.
            st.pins.lock().unwrap().holds.push(PinHold {
                owner: Arc::downgrade(&file.0),
                client: get32(a, 0),
                parent: get32(a, 4),
                object: get32(a, 8),
                charge,
            });
        }
        r
    }

    /// `NV_ESC_RM_ALLOC`: `NVOS21_PARAMETERS` or `NVOS64_PARAMETERS` in `a`.
    fn nv_alloc(
        &self,
        cx: &ServiceCtx,
        file: &NvFile,
        a: &mut [u8],
        mem: &mut GuestMemory,
    ) -> Result<i64, i64> {
        let os64 = a.len() == abi::NVOS64_SIZE;
        let status = if os64 {
            abi::NVOS64_STATUS
        } else {
            abi::NVOS21_STATUS
        };
        let guest_class = get32(a, abi::NVOS21_CLASS);
        let mut class = guest_class;
        let ptr = get64(a, abi::NVOS21_ALLOC_PARAMS);
        // `NV01_EVENT` stands for the event class its parameters name (the
        // driver's `_fixupAllocParams`). Those parameters are copied once,
        // the class taken from the copy, and the host call made for that
        // class itself (as gVisor does): the driver then reads exactly the
        // buffer copied here, translated, whatever the guest changes
        // meanwhile.
        let mut early = None;
        if class == abi::NV01_EVENT {
            if ptr == 0 {
                put32(a, status, abi::NV_ERR_INVALID_ARGUMENT);
                return Ok(0);
            }
            let p = read_in(mem, ptr, abi::NV0005_SIZE)?;
            class = get32(&p, abi::NV0005_CLASS);
            if !abi::EVENT_CLASSES.contains(&class) {
                self.nv_deny(cx, &format!("allocation of event class {class:#x}"));
                put32(a, status, abi::NV_ERR_INVALID_CLASS);
                return Ok(0);
            }
            put32(a, abi::NVOS21_CLASS, class);
            early = Some(p);
        }
        let Some(psize) = abi::class_params(class) else {
            self.nv_deny(cx, &format!("allocation of class {class:#x}"));
            put32(a, status, abi::NV_ERR_INVALID_CLASS);
            return Ok(0);
        };
        // The driver copies the class's parameter size, whatever the caller
        // says (`serverAllocApiCopyIn`): so does this.
        let mut params = match early {
            Some(p) => {
                debug_assert_eq!(p.len(), psize);
                p
            }
            None if ptr != 0 && psize > 0 => read_in(mem, ptr, psize)?,
            None => Vec::new(),
        };
        // A descriptor in the parameters: an OS event's (a frontend
        // descriptor, where its events are signalled), a MIG monitor
        // session's capability.
        let fd_field = match class {
            abi::NV01_EVENT_OS_EVENT => {
                Some((abi::NV0005_DATA, Node::frontend as fn(Node) -> bool))
            }
            abi::AMPERE_SMC_MONITOR_SESSION => {
                Some((0, (|n| matches!(n, Node::Cap(_))) as fn(Node) -> bool))
            }
            _ => None,
        };
        let mut event_fd = None;
        if let Some((off, want)) = fd_field
            && !params.is_empty()
        {
            let guest = get64(&params, off);
            let fd = host_fd(cx, guest as i64, want);
            put64(&mut params, off, i64::from(fd) as u64);
            event_fd = Some((off, guest));
        }
        let rights_ptr = if os64 {
            get64(a, abi::NVOS64_RIGHTS)
        } else {
            0
        };
        let mut rights = if rights_ptr != 0 {
            read_in(mem, rights_ptr, abi::RS_ACCESS_MASK_SIZE)?
        } else {
            Vec::new()
        };
        put64(a, abi::NVOS21_ALLOC_PARAMS, addr_of(&mut params));
        if os64 {
            put64(a, abi::NVOS64_RIGHTS, addr_of(&mut rights));
        }
        let r = self.nv_call(file, abi::NV_ESC_RM_ALLOC, a);
        put64(a, abi::NVOS21_ALLOC_PARAMS, ptr);
        put32(a, abi::NVOS21_CLASS, guest_class);
        if os64 {
            put64(a, abi::NVOS64_RIGHTS, rights_ptr);
        }
        if let Some((off, guest)) = event_fd {
            put64(&mut params, off, guest);
        }
        if r == 0 && !params.is_empty() {
            write_out(mem, ptr, &params)?;
        }
        Ok(r)
    }

    /// An `ioctl` on `/dev/nvidia-uvm`.
    fn nvidia_uvm_ioctl(
        &self,
        cx: &mut ServiceCtx,
        file: &NvFile,
        req: u32,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if req == abi::UVM_DEINITIALIZE {
            // SAFETY: the request takes no argument.
            return match unsafe { host::ioctl(&file.0.host, req, std::ptr::null_mut()) } {
                Ok(r) => i64::from(r),
                Err(e) => super::io_errno(&e),
            };
        }
        let Some((size, status, fdf)) = abi::uvm_ioctl(req) else {
            self.nv_deny(cx, &format!("UVM ioctl {req}"));
            return err(Errno::EINVAL);
        };
        let mut a = match read_in(mem, arg, size) {
            Ok(a) => a,
            Err(e) => return e,
        };
        let mut restore = None;
        let mut mm_of = None;
        match fdf {
            UvmFd::None => {}
            UvmFd::Frontend(off) => {
                let guest = get32(&a, off);
                put32(
                    &mut a,
                    off,
                    host_fd(cx, i64::from(guest as i32), Node::frontend) as u32,
                );
                restore = Some((off, guest));
            }
            UvmFd::Uvm(off) => {
                let guest = get32(&a, off);
                let target = match cx.cur.fds.get(guest as i32) {
                    Some(Fd::Nvidia(f)) if f.node() == Node::Uvm => Some(f.clone()),
                    _ => None,
                };
                put32(&mut a, off, target.as_ref().map_or(-1, NvFile::raw) as u32);
                restore = Some((off, guest));
                mm_of = target;
            }
        }
        let flags = (req == abi::UVM_INITIALIZE).then(|| get64(&a, 0));
        if let Some(f) = flags {
            put64(
                &mut a,
                0,
                f | abi::UVM_INIT_FLAGS_MULTI_PROCESS_SHARING_MODE,
            );
        }
        // SAFETY: `a` is the request's whole struct; none of the requests
        // passed holds a pointer, and descriptors were translated above.
        let r = match unsafe { host::ioctl(&file.0.host, req, a.as_mut_ptr()) } {
            Ok(r) => i64::from(r),
            Err(e) => return super::io_errno(&e),
        };
        if let Some(f) = flags {
            put64(&mut a, 0, f);
            let ok = get32(&a, status) == abi::NV_OK;
            let added = f & abi::UVM_INIT_FLAGS_MULTI_PROCESS_SHARING_MODE == 0;
            file.0.sharing_added.store(ok && added, Ordering::Relaxed);
        }
        if let Some((off, guest)) = restore {
            put32(&mut a, off, guest);
        }
        // In sharing mode there's no mm to tie the VA space to, and the
        // driver says so; a guest that didn't ask for the mode expects the
        // plain success of a first UVM_MM_INITIALIZE (gVisor does the same).
        if let Some(t) = mm_of
            && get32(&a, status) == abi::NV_WARN_NOTHING_TO_DO
            && t.0.sharing_added.load(Ordering::Relaxed)
        {
            put32(&mut a, status, abi::NV_OK);
        }
        match write_out(mem, arg, &a) {
            Ok(()) => r,
            Err(e) => e,
        }
    }

    /// `mmap` of an NVIDIA descriptor at guest `base` (already placed): the
    /// host device's memory, mapped as a device window (see the module
    /// docs). The mapping is shared and the length page-aligned.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nvidia_mmap(
        &self,
        cx: &ServiceCtx,
        file: &NvFile,
        base: u64,
        len: u64,
        prot: Prot,
        offset: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if let Node::Cap(_) = file.node() {
            return err(Errno::ENODEV);
        }
        let uvm = file.node() == Node::Uvm;
        // UVM wants its mappings at their offset, read-write.
        if uvm && (offset != base || !prot.contains(Prot::READ) || !prot.contains(Prot::WRITE)) {
            self.nv_deny(cx, &format!("UVM mmap at {base:#x} of offset {offset:#x}"));
            return err(Errno::EINVAL);
        }
        let writable = prot.contains(Prot::WRITE);
        let Ok(hlen) = usize::try_from(len) else {
            return err(Errno::ENOMEM);
        };
        let map = match host::map(&file.0.host, offset, hlen, writable, uvm.then_some(base)) {
            Ok(m) => m,
            Err(e) => {
                if uvm && e.kind() == std::io::ErrorKind::AlreadyExists {
                    // nixvm has memory of its own there.
                    self.nv_deny(cx, &format!("UVM mmap at {base:#x}: taken in nixvm"));
                    return err(Errno::ENOMEM);
                }
                return super::io_errno(&e);
            }
        };
        let host = map.ptr();
        let phys = mem.phys_arc();
        // SAFETY: `map` is the live host mapping of `len` bytes at `host`
        // (writable if `writable`), and the window owns it from here on.
        let Some(pa) = (unsafe { phys.map_device(host, len, writable, Box::new(map)) }) else {
            return err(Errno::ENOMEM);
        };
        let obj = crate::vcpu::filemap::FileObj::device(phys, mem.allocator(), pa, len);
        let map = crate::vcpu::filemap::FileMap {
            obj: Some(obj),
            pgoff: 0,
            shared: true,
            maywrite: writable,
            name: file.node().path().into(),
            dev: 6,
            ino: file.inode(),
            file: None,
        };
        if mem.map_file(base, len, prot, map).is_err() {
            return err(Errno::ENOMEM);
        }
        debug_assert!(len.is_multiple_of(PAGE_SIZE));
        base as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hold(total: &Arc<std::sync::atomic::AtomicU64>, c: u32, p: u32, o: u32) -> PinHold {
        total.fetch_add(4096, Ordering::AcqRel);
        PinHold {
            owner: std::sync::Weak::new(),
            client: c,
            parent: p,
            object: o,
            charge: Arc::new(PinCharge {
                base: 0,
                len: 4096,
                total: Arc::clone(total),
            }),
        }
    }

    #[test]
    fn pinned_memory_stays_charged_until_its_object_is_freed() {
        let total = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let mut pins = Pins::default();
        pins.holds.push(hold(&total, 1, 10, 100));
        pins.holds.push(hold(&total, 1, 10, 101));
        pins.holds.push(hold(&total, 1, 11, 102));
        pins.holds.push(hold(&total, 2, 10, 100));
        assert_eq!(total.load(Ordering::Acquire), 4 * 4096);
        // The object itself.
        pins.freed(1, 100);
        assert_eq!(total.load(Ordering::Acquire), 3 * 4096);
        // Its parent: its children go with it, another client's don't.
        pins.freed(1, 10);
        assert_eq!(total.load(Ordering::Acquire), 2 * 4096);
        // Its client: all of the client's.
        pins.freed(1, 1);
        assert_eq!(total.load(Ordering::Acquire), 4096);
        // Its descriptor closed: the driver freed it with it.
        pins.prune();
        assert_eq!(total.load(Ordering::Acquire), 0);
    }
}
