//! An ARM task's calls driven through the kernel's real syscall path
//! ([`Kernel::service`]) by a mock AArch32 vcpu.

use std::sync::{Arc, Mutex};

use super::*;
use crate::abi::Arch;
use crate::fs::{MountTable, TmpFs};
use crate::kernel::signal::Vfp32;
use crate::kernel::testutil::{BASE, MAPPED_PAGES, e, put_str, setup};
use crate::kernel::{Arena, ExitCause, RunState, SIGSEGV};
use crate::vcpu::{Exit, VcpuError};

/// A vcpu in AArch32 state, as the contract on [`Vcpu::set_aarch32`]
/// describes it: `r0`-`r14`, `pc`, `CPSR`, the VFP state; a syscall stops
/// with `pc` on the `svc`, which `set_syscall_ret` steps past.
#[derive(Clone)]
struct Arm32 {
    r: [u64; 16],
    cpsr: u64,
    aarch32: bool,
    can: bool,
    simd: Vec<u8>,
    /// Every `set_tls`, by this vcpu or a copy of it.
    tls: Arc<Mutex<Vec<u64>>>,
    flushed: Arc<Mutex<Vec<(u64, u64)>>>,
}

impl Arm32 {
    fn new() -> Self {
        Self {
            r: [0; 16],
            cpsr: u64::from(s::CPSR_MODE_USR),
            aarch32: true,
            can: true,
            simd: Vfp32::default().to_simd(),
            tls: Arc::default(),
            flushed: Arc::default(),
        }
    }
    fn svc_size(&self) -> u64 {
        if self.cpsr as u32 & s::CPSR_T != 0 {
            2
        } else {
            4
        }
    }
}

impl Vcpu for Arm32 {
    fn run(&mut self, _m: &mut GuestMemory) -> Result<Exit, VcpuError> {
        Ok(Exit::Halt)
    }
    fn syscall_nr(&self) -> u64 {
        self.r[7]
    }
    fn syscall_args(&self) -> [u64; 6] {
        [0, 1, 2, 3, 4, 5].map(|i| self.r[i])
    }
    fn set_syscall_ret(&mut self, v: u64) {
        self.r[0] = v & 0xffff_ffff;
        self.r[15] += self.svc_size();
    }
    fn reg(&self, i: usize) -> u64 {
        assert!(i <= 14, "AArch32 has r0-r14");
        self.r[i]
    }
    fn set_reg(&mut self, i: usize, v: u64) {
        assert!(i <= 14, "AArch32 has r0-r14");
        self.r[i] = v & 0xffff_ffff;
    }
    fn pc(&self) -> u64 {
        self.r[15]
    }
    fn set_pc(&mut self, v: u64) {
        self.r[15] = v;
    }
    fn syscall_ip(&self) -> u64 {
        self.r[15] + self.svc_size()
    }
    fn sp(&self) -> u64 {
        self.r[13]
    }
    fn set_sp(&mut self, v: u64) {
        self.r[13] = v;
    }
    fn rflags(&self) -> u64 {
        self.cpsr
    }
    fn set_rflags(&mut self, v: u64) {
        self.cpsr = v;
    }
    fn simd_state(&self) -> Vec<u8> {
        self.simd.clone()
    }
    fn set_simd_state(&mut self, b: &[u8]) {
        self.simd = b.to_vec();
    }
    fn set_tls(&mut self, v: u64) {
        self.tls.lock().unwrap().push(v);
    }
    fn fork(&self) -> Result<Box<dyn Vcpu>, VcpuError> {
        Ok(Box::new(self.clone()))
    }
    fn reset(&mut self, entry: u64, sp: u64) {
        self.r = [0; 16];
        self.r[15] = entry;
        self.r[13] = sp;
        self.cpsr = 0;
        self.simd = Vfp32::default().to_simd();
    }
    fn set_aarch32(&mut self, on: bool) -> bool {
        if on && !self.can {
            return false;
        }
        self.aarch32 = on;
        true
    }
    fn aarch32(&self) -> bool {
        self.aarch32
    }
    fn syscall_aarch32(&self) -> bool {
        self.aarch32
    }
    fn flush_icache(&mut self, start: u64, end: u64) {
        self.flushed.lock().unwrap().push((start, end));
    }
}

/// Where calls put their buffers (the mapped pages) and the stack.
const DATA: u64 = BASE;
const SP: u64 = BASE + MAPPED_PAGES * PAGE_SIZE - 0x100;
const SVC: u64 = 0x2_0000;
const AT_FDCWD: u64 = -100i64 as u64;

/// Make ARM EABI call `nr` with `args` (an `svc` at the vcpu's `pc`): what
/// `r0` holds after, as an `int`.
fn svc(
    k: &Kernel,
    cx: &mut ServiceCtx,
    v: &mut Arm32,
    mem: &mut GuestMemory,
    nr: u64,
    args: &[u64],
) -> i64 {
    v.r[7] = nr;
    for (i, a) in args.iter().enumerate() {
        v.r[i] = a & 0xffff_ffff;
    }
    if v.r[13] == 0 {
        v.r[13] = SP;
    }
    k.service(cx, Exit::Syscall, v, mem);
    i64::from(v.r[0] as u32 as i32)
}

fn arm_setup() -> (Kernel, GuestMemory, Arm32, ServiceCtx) {
    let (k, mem, _, cx) = setup();
    let mut v = Arm32::new();
    v.r[15] = SVC;
    (k, mem, v, cx)
}

/// `openat(AT_FDCWD, path, O_RDWR | O_CREAT, mode)` through the ARM table,
/// then `write` `data`: the descriptor.
fn create(
    k: &Kernel,
    cx: &mut ServiceCtx,
    v: &mut Arm32,
    mem: &mut GuestMemory,
    path: &str,
    data: &[u8],
    mode: u64,
) -> u64 {
    put_str(mem, DATA, path);
    let fd = svc(k, cx, v, mem, 322, &[AT_FDCWD, DATA, 0o102, mode]);
    assert!(fd >= 0, "openat: {fd}");
    mem.write(DATA + 0x1000, data).unwrap();
    let n = svc(
        k,
        cx,
        v,
        mem,
        4,
        &[fd as u64, DATA + 0x1000, data.len() as u64],
    );
    assert_eq!(
        n,
        data.len() as i64,
        "write (r7 = 4) reaches aarch64's write"
    );
    fd as u64
}

#[test]
fn write_pread64_and_stat64_go_through_the_arm_table() {
    let (k, mut mem, mut v, mut cx) = arm_setup();
    let fd = create(&k, &mut cx, &mut v, &mut mem, "/f", b"hello", 0o644);
    assert_eq!(v.r[15], SVC + 8, "each call returned past its svc");
    // pread64(fd, buf, count, pad, pos_lo, pos_hi): the EABI pair r4:r5.
    let buf = DATA + 0x200;
    let n = svc(
        &k,
        &mut cx,
        &mut v,
        &mut mem,
        180,
        &[fd, buf, 10, 0xdead, 2, 0],
    );
    assert_eq!(n, 3);
    assert_eq!(mem.read_vec(buf, 3).unwrap(), b"llo");
    let n = svc(&k, &mut cx, &mut v, &mut mem, 180, &[fd, buf, 10, 0, 0, 1]);
    assert_eq!(n, 0, "the high half counts: 4 GiB is past the end");
    // stat64(path, buf): ARM's 104-byte layout, from aarch64's stat.
    let st = DATA + 0x400;
    mem.write(st, &[0xaa; 112]).unwrap();
    put_str(&mut mem, DATA, "/f");
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 195, &[DATA, st]), 0);
    let b = mem.read_vec(st, 112).unwrap();
    let w = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    assert_eq!(w(16) & 0o170_777, 0o100_644, "st_mode");
    assert_eq!(
        u64::from_le_bytes(b[48..56].try_into().unwrap()),
        5,
        "st_size"
    );
    assert_eq!(
        u64::from(w(12)),
        u64::from_le_bytes(b[96..104].try_into().unwrap())
    );
    assert_eq!(&b[104..], &[0xaa; 8], "nothing past the 104 bytes");
    // fstat64(fd, buf) agrees.
    assert_eq!(
        svc(&k, &mut cx, &mut v, &mut mem, 197, &[fd, st + 0x100]),
        0
    );
    let c = mem.read_vec(st + 0x100, 104).unwrap();
    assert_eq!(&c[..], &b[..104]);
    // `int`s are sign-extended: write(-1) is EBADF.
    let r = svc(
        &k,
        &mut cx,
        &mut v,
        &mut mem,
        4,
        &[u64::from(u32::MAX), buf, 1],
    );
    assert_eq!(r, e(Errno::EBADF));
    // An OABI-only number isn't in the table.
    assert_eq!(
        svc(&k, &mut cx, &mut v, &mut mem, 13, &[]),
        e(Errno::ENOSYS)
    );
}

#[test]
fn the_arm_private_calls() {
    let (k, mut mem, mut v, mut cx) = arm_setup();
    // set_tls: TPIDRURO.
    let r = svc(
        &k,
        &mut cx,
        &mut v,
        &mut mem,
        abi_arm::NR_SET_TLS,
        &[0x7654_3210],
    );
    assert_eq!(r, 0);
    assert_eq!(*v.tls.lock().unwrap(), [0x7654_3210]);
    // cacheflush(start, end, flags).
    let flush = abi_arm::NR_CACHEFLUSH;
    let r = svc(&k, &mut cx, &mut v, &mut mem, flush, &[DATA + 8, DATA, 0]);
    assert_eq!(r, e(Errno::EINVAL));
    let r = svc(&k, &mut cx, &mut v, &mut mem, flush, &[DATA, DATA + 8, 1]);
    assert_eq!(r, e(Errno::EINVAL));
    let past = BASE + MAPPED_PAGES * PAGE_SIZE;
    let r = svc(
        &k,
        &mut cx,
        &mut v,
        &mut mem,
        flush,
        &[past - 8, past + 8, 0],
    );
    assert_eq!(r, e(Errno::EFAULT));
    let r = svc(
        &k,
        &mut cx,
        &mut v,
        &mut mem,
        flush,
        &[DATA, DATA + 0x1234, 0],
    );
    assert_eq!(r, 0);
    assert_eq!(*v.flushed.lock().unwrap(), [(DATA, DATA + 0x1234)]);
    // get_tls is ENOSYS under arm64; from __ARM_NR_COMPAT_END up, SIGILL.
    let r = svc(&k, &mut cx, &mut v, &mut mem, abi_arm::NR_GET_TLS, &[]);
    assert_eq!(r, e(Errno::ENOSYS));
    assert_eq!(cx.cur.pending, 0);
    // A SIGILL handler (SA_SIGINFO | SA_RESTORER) sees it.
    sigaction(
        &k,
        &mut cx,
        &mut v,
        &mut mem,
        SIGILL,
        [0x3_0000, 0x0400_0004, 0x5_0000],
    );
    v.cpsr |= u64::from(s::CPSR_T);
    let pc = v.r[15];
    let r = svc(
        &k,
        &mut cx,
        &mut v,
        &mut mem,
        abi_arm::ARM_NR_COMPAT_END,
        &[],
    );
    assert_eq!(r, SIGILL as i64, "in the handler, r0 the signal");
    assert_eq!(v.r[15], 0x3_0000);
    let info = v.r[1];
    assert_eq!(mem.read_u32(info).unwrap(), SIGILL as u32);
    assert_eq!(
        mem.read_u32(info + 8).unwrap(),
        ILL_ILLTRP as u32,
        "si_code"
    );
    assert_eq!(
        u64::from(mem.read_u32(info + 12).unwrap()),
        pc,
        "si_addr: the svc"
    );
    let mc = v.r[2] + s::UC_MCONTEXT as u64;
    assert_eq!(
        u64::from(mem.read_u32(mc + s::SC_PC as u64).unwrap()),
        pc + 2
    );
    assert_eq!(
        mem.read_u32(mc + s::SC_R0 as u64).unwrap(),
        0,
        "the call returned 0"
    );
}

#[test]
fn clone_sets_the_childs_tpidruro() {
    let (k, mut mem, mut v, mut cx) = arm_setup();
    // clone(flags, stack, ptid, tls, ctid): SIGCHLD | CLONE_SETTLS.
    let flags = 0x11 | 0x0008_0000;
    let pid = svc(
        &k,
        &mut cx,
        &mut v,
        &mut mem,
        120,
        &[flags, 0, 0, 0xb000_1000, 0],
    );
    assert!(pid > 1, "{pid}");
    assert_eq!(*v.tls.lock().unwrap(), [0xb000_1000]);
    let sh = k.shared.lock().unwrap();
    let child = sh.procs.iter().flatten().find(|p| p.info.pid == pid as i32);
    assert_eq!(child.unwrap().info.fs_base, 0xb000_1000);
}

#[test]
fn uname_says_armv8l_under_per_linux32() {
    let (k, mut mem, mut v, mut cx) = arm_setup();
    let buf = DATA + 0x400;
    let machine = |mem: &GuestMemory| {
        let m = mem.read_vec(buf + 65 * 4, 65).unwrap();
        String::from_utf8(m[..m.iter().position(|&b| b == 0).unwrap()].to_vec()).unwrap()
    };
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 122, &[buf]), 0);
    assert_eq!(
        machine(&mem),
        "aarch64",
        "as arm64: by the personality only"
    );
    // personality(PER_LINUX32), as `linux32` (and Docker for linux/arm).
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 136, &[8]), 0);
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 122, &[buf]), 0);
    assert_eq!(machine(&mem), "armv8l");
}

/// `rt_sigaction(sig, act)` with a compat `struct sigaction`: handler,
/// flags, restorer, then an empty mask.
fn sigaction(
    k: &Kernel,
    cx: &mut ServiceCtx,
    v: &mut Arm32,
    mem: &mut GuestMemory,
    sig: u64,
    act: [u32; 3],
) {
    let at = DATA + 0x800;
    let mut b = Vec::new();
    for w in act {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b.extend_from_slice(&[0; 8]);
    mem.write(at, &b).unwrap();
    assert_eq!(svc(k, cx, v, mem, 174, &[sig, at, 0, 8]), 0);
}

#[test]
fn an_rt_signal_frame_round_trips() {
    let (k, mut mem, mut v, mut cx) = arm_setup();
    const SIGUSR1: u64 = 10;
    // A Thumb handler with SA_SIGINFO, no restorer.
    sigaction(&k, &mut cx, &mut v, &mut mem, SIGUSR1, [0x3_0001, 4, 0]);
    // The interrupted context.
    for (i, r) in v.r[..13].iter_mut().enumerate() {
        *r = 100 + i as u64;
    }
    v.r[13] = SP - 4;
    v.r[14] = 0x1234;
    v.r[15] = 0x4_0000;
    let cpsr = u64::from(s::CPSR_MODE_USR | s::CPSR_NZCV | s::CPSR_GE_MASK);
    v.cpsr = cpsr;
    let mut vfp = Vfp32 {
        fpscr: 0x0300_0000,
        ..Vfp32::default()
    };
    vfp.d[5] = 0x5555;
    vfp.d[31] = 0x3131;
    v.simd = vfp.to_simd();
    cx.cur.blocked = 1 << 1;
    cx.cur.pending |= 1 << (SIGUSR1 - 1);
    assert!(k.deliver_pending_signals(&mut cx, &mut v, &mut mem));
    // The frame, 8-byte aligned below sp.
    let frame = (SP - 4 - s::RT_SIGFRAME_SIZE as u64) & !7;
    assert_eq!(v.r[13], frame);
    assert_eq!(v.r[0], SIGUSR1);
    assert_eq!(v.r[1], frame);
    assert_eq!(v.r[2], frame + 128);
    let page = mem.sigpage().expect("a [sigpage]");
    assert_eq!(v.r[14], kuser32::sigreturn_trampoline(page, true, true));
    assert_eq!(v.r[14], page + 20 + 1, "rt_sigreturn, Thumb");
    assert_eq!(mem.read_vec(page, 4096).unwrap(), kuser32::sigpage());
    assert_eq!(v.r[15], 0x3_0000);
    assert_eq!(
        v.cpsr as u32,
        s::CPSR_MODE_USR | s::CPSR_T | s::CPSR_GE_MASK,
        "Thumb, flags cleared"
    );
    assert_eq!(cx.cur.blocked, 1 << 1 | 1 << (SIGUSR1 - 1));
    // What the frame holds.
    let rd = |o: u64| mem.read_u32(frame + o).unwrap();
    assert_eq!(rd(0), SIGUSR1 as u32, "si_signo");
    let mc = (s::RT_SIGFRAME_SIG + s::UC_MCONTEXT) as u64;
    assert_eq!(rd(mc + s::SC_R0 as u64 + 4 * 5), 105);
    assert_eq!(u64::from(rd(mc + s::SC_SP as u64)), SP - 4);
    assert_eq!(rd(mc + s::SC_LR as u64), 0x1234);
    assert_eq!(rd(mc + s::SC_PC as u64), 0x4_0000);
    assert_eq!(u64::from(rd(mc + s::SC_CPSR as u64)), cpsr);
    let rs = (s::RT_SIGFRAME_SIG + s::UC_REGSPACE) as u64;
    assert_eq!(rd(rs), s::VFP_MAGIC);
    assert_eq!(rd(rs + 4) as usize, s::VFP_STORAGE_SIZE);
    assert_eq!(mem.read_u64(frame + rs + 8 + 5 * 8).unwrap(), 0x5555);
    assert_eq!(rd(rs + s::VFP_OFF_FPSCR as u64), 0x0300_0000);
    let sigmask = (s::RT_SIGFRAME_SIG + s::UC_SIGMASK) as u64;
    assert_eq!(mem.read_u64(frame + sigmask).unwrap(), 1 << 1);
    // The handler runs, clobbering everything, and returns through the
    // sigpage: `movs r7, #173; svc #173` with sp at the frame.
    v.r[..13].fill(0xdead);
    v.r[14] = 0;
    v.simd = Vfp32::default().to_simd();
    v.r[15] = page + 22;
    assert_eq!(
        svc(&k, &mut cx, &mut v, &mut mem, 173, &[]),
        100,
        "r0 restored"
    );
    for (i, r) in v.r[..13].iter().enumerate() {
        assert_eq!(*r, 100 + i as u64);
    }
    assert_eq!(v.r[13], SP - 4);
    assert_eq!(v.r[14], 0x1234);
    assert_eq!(v.r[15], 0x4_0000, "resumes where the signal came");
    assert_eq!(v.cpsr, cpsr);
    assert_eq!(Vfp32::from_simd(&v.simd), Some(vfp));
    assert_eq!(cx.cur.blocked, 1 << 1);
    assert_eq!(cx.cur.pending, 0);
}

#[test]
fn a_sigframe_with_a_restorer_and_bad_frames() {
    let (k, mut mem, mut v, mut cx) = arm_setup();
    const SIGUSR2: u64 = 12;
    // An ARM handler with a restorer, no SA_SIGINFO: a `struct sigframe`.
    let act = [0x3_0000, 0x0400_0000, 0x5_0000];
    sigaction(&k, &mut cx, &mut v, &mut mem, SIGUSR2, act);
    v.r[13] = SP;
    v.r[15] = 0x4_0000;
    cx.cur.pending |= 1 << (SIGUSR2 - 1);
    assert!(k.deliver_pending_signals(&mut cx, &mut v, &mut mem));
    let frame = (SP - s::SIGFRAME_SIZE as u64) & !7;
    assert_eq!((v.r[13], v.r[14], v.r[15]), (frame, 0x5_0000, 0x3_0000));
    assert_eq!(v.cpsr as u32 & s::CPSR_T, 0, "an ARM handler");
    assert_eq!(mem.read_u32(frame).unwrap(), s::UC_FLAGS_SIGFRAME);
    // sigreturn with a mode that isn't user's: restored in user mode, 0
    // returned, SIGSEGV forced.
    let at = (s::SIGFRAME_UC + s::UC_MCONTEXT + s::SC_CPSR) as u64;
    mem.write(frame + at, &(0x13u32 | s::CPSR_Q).to_le_bytes())
        .unwrap();
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 119, &[]), 0);
    assert_eq!(v.r[15], 0x4_0000);
    assert_eq!(v.cpsr as u32, s::CPSR_MODE_USR | s::CPSR_Q);
    assert_eq!(
        cx.cur.run,
        RunState::Zombie(ExitCause::Signaled(SIGSEGV as i32))
    );
    // A misaligned sp: nothing restored, SIGSEGV.
    let (k, mut mem, mut v, mut cx) = arm_setup();
    v.r[13] = SP - 2;
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 173, &[]), 0);
    assert_eq!(v.r[15], SVC + 4);
    assert_eq!(
        cx.cur.run,
        RunState::Zombie(ExitCause::Signaled(SIGSEGV as i32))
    );
}

/// An `EM_ARM` executable: one `PT_LOAD` of `code` at `vaddr`, its entry the
/// code (plus `thumb`).
fn arm_elf(vaddr: u32, code: &[u8], thumb: u32) -> Vec<u8> {
    let (eh, ph) = (52usize, 32usize);
    let off = (eh + ph) as u32;
    let total = off + code.len() as u32;
    let mut f = vec![0u8; eh + ph];
    f[0..4].copy_from_slice(b"\x7fELF");
    f[4] = 1; // ELFCLASS32
    f[5] = 1; // little-endian
    f[6] = 1;
    f[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    f[18..20].copy_from_slice(&40u16.to_le_bytes()); // EM_ARM
    f[20..24].copy_from_slice(&1u32.to_le_bytes());
    f[24..28].copy_from_slice(&(vaddr + off + thumb).to_le_bytes());
    f[28..32].copy_from_slice(&(eh as u32).to_le_bytes());
    f[36..40].copy_from_slice(&0x0500_0400u32.to_le_bytes()); // EABI5, hard float
    f[40..42].copy_from_slice(&(eh as u16).to_le_bytes());
    f[42..44].copy_from_slice(&(ph as u16).to_le_bytes());
    f[44..46].copy_from_slice(&1u16.to_le_bytes());
    let p = eh;
    f[p..p + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    f[p + 8..p + 12].copy_from_slice(&vaddr.to_le_bytes());
    f[p + 12..p + 16].copy_from_slice(&vaddr.to_le_bytes());
    f[p + 16..p + 20].copy_from_slice(&total.to_le_bytes());
    f[p + 20..p + 24].copy_from_slice(&total.to_le_bytes());
    f[p + 24..p + 28].copy_from_slice(&5u32.to_le_bytes()); // R X
    f[p + 28..p + 32].copy_from_slice(&0x1000u32.to_le_bytes());
    f.extend_from_slice(code);
    f
}

/// A kernel and a full-size (default layout) address space.
fn big_setup() -> (Kernel, GuestMemory, Arm32, ServiceCtx) {
    let mut mounts = MountTable::new();
    mounts.mount("/", Box::new(TmpFs::new()));
    let mut k = Kernel::new(Arch::Aarch64, mounts);
    let mut cx = ServiceCtx::for_test();
    (cx.cur.pid, cx.cur.tgid, cx.cur.mm) = (1, 1, 0);
    let mut mem = GuestMemory::with_default_layout(64 << 20);
    mem.map(BASE, MAPPED_PAGES * PAGE_SIZE, Prot::rw()).unwrap();
    let sh = k.shared.get_mut().unwrap();
    sh.mmap_areas.push(Arena::new(0x4000_0000, 0x2000_0000));
    let mut v = Arm32::new();
    v.r[15] = SVC;
    (k, mem, v, cx)
}

/// Write an ARM program to `/p` and `execve` it from the ARM task: the
/// call's result.
fn exec_arm(k: &Kernel, cx: &mut ServiceCtx, v: &mut Arm32, mem: &mut GuestMemory) -> i64 {
    // `svc #0` in Thumb.
    let elf = arm_elf(0x1_0000, &[0x00, 0xdf], 1);
    let fd = create(k, cx, v, mem, "/p", &elf, 0o755);
    assert_eq!(svc(k, cx, v, mem, 6, &[fd]), 0);
    // execve(path, argv, envp), argv 32-bit pointers.
    put_str(mem, DATA, "/p");
    put_str(mem, DATA + 0x40, "p");
    put_str(mem, DATA + 0x48, "arg1");
    let argv = DATA + 0x80;
    for (i, p) in [DATA + 0x40, DATA + 0x48, 0, 0].iter().enumerate() {
        mem.write(argv + 4 * i as u64, &(*p as u32).to_le_bytes())
            .unwrap();
    }
    svc(k, cx, v, mem, 11, &[DATA, argv, argv + 8])
}

#[test]
fn exec_starts_an_arm_program_with_its_pages() {
    let (k, mut mem, mut v, mut cx) = big_setup();
    let r = exec_arm(&k, &mut cx, &mut v, &mut mem);
    assert_eq!(r, 0, "exec");
    assert!(cx.exec_ok);
    assert!(v.aarch32, "AArch32 state");
    assert_eq!(
        v.r[15],
        0x1_0000 + 52 + 32,
        "the entry, without its Thumb bit"
    );
    assert_eq!(
        v.cpsr as u32,
        s::CPSR_MODE_USR | s::CPSR_T,
        "Thumb user mode"
    );
    assert!(v.r[13] < crate::loader::ARM_STACK_TOP && v.r[13] > 0xf000_0000);
    assert!(mem.arm32() && !mem.ia32());
    assert_eq!(mem.stack_top(), 0xffff_0000);
    assert_eq!(mem.task_size(), 0xffff_f000);
    assert_eq!(cx.cur.cmdline, b"p\0arg1\0", "argv read as 32-bit pointers");
    // [vectors]: read and execute, never writable, the kuser helpers.
    let vec = kuser32::VECTORS_BASE;
    assert_eq!(mem.page_prot(vec), Some(Prot::rx()));
    assert_eq!(mem.read_vec(vec, 4096).unwrap(), kuser32::vectors_page());
    assert!(mem.write_forbidden(vec, PAGE_SIZE));
    assert!(!mem.write_forbidden(vec - PAGE_SIZE, PAGE_SIZE));
    // [sigpage]: top-down in the new arena, below the stack.
    let page = mem.sigpage().unwrap();
    assert!(page > 0x1_0000 && page < cx.cur.stack_limit, "{page:#x}");
    assert_eq!(mem.page_prot(page), Some(Prot::rx()));
    assert_eq!(mem.read_vec(page, 4096).unwrap(), kuser32::sigpage());
    // /proc/self/maps names them.
    let maps = Kernel::render_maps(&cx, &mem);
    let line = |name: &str| maps.lines().find(|l| l.ends_with(name)).map(str::to_string);
    assert!(
        line("[vectors]")
            .unwrap()
            .starts_with("ffff0000-ffff1000 r-xp"),
        "{maps}"
    );
    let sp_line = line("[sigpage]").unwrap();
    assert!(sp_line.starts_with(&format!("{page:08x}-")), "{maps}");
    assert!(
        line("[stack]").unwrap().contains("-ffff0000 rw-p"),
        "{maps}"
    );
    assert!(line("[vdso]").is_none(), "{maps}");
    // /proc/self/auxv: 32-bit pairs.
    let aux: Vec<(u32, u32)> = cx
        .cur
        .auxv
        .chunks(8)
        .map(|p| {
            let w = |o: usize| u32::from_le_bytes(p[o..o + 4].try_into().unwrap());
            (w(0), w(4))
        })
        .collect();
    assert!(aux.contains(&(6, 4096)), "AT_PAGESZ: {aux:?}");
    assert_eq!(aux.last(), Some(&(0, 0)));
    // The new program's calls: mmap2 stays below TASK_SIZE_32.
    v.r[15] = 0x1_0000 + 52 + 32;
    v.r[13] = 0xf800_0000;
    mem.map(0xf7ff_0000, 0x1_0000, Prot::rw()).unwrap();
    let fixed = [0xffff_e000, 0x4000, 3, 0x32, u64::from(u32::MAX), 0];
    let r = svc(&k, &mut cx, &mut v, &mut mem, 192, &fixed);
    assert_eq!(r, e(Errno::ENOMEM), "MAP_FIXED past 0xfffff000");
    let anon = [0, 0x4000, 3, 0x22, u64::from(u32::MAX), 0];
    let r = svc(&k, &mut cx, &mut v, &mut mem, 192, &anon);
    let at = u64::from(r as u32);
    assert!(at > 0x1_0000 && at < page, "{at:#x}: below the sigpage");
    // mprotect can't make [vectors] writable.
    let r = svc(&k, &mut cx, &mut v, &mut mem, 125, &[vec, PAGE_SIZE, 3]);
    assert_eq!(r, e(Errno::EACCES));
}

#[test]
fn exec_of_an_arm_program_needs_a_cpu_that_runs_aarch32() {
    let (k, mut mem, mut v, mut cx) = big_setup();
    // A 64-bit task on a vcpu that can't switch.
    v.aarch32 = false;
    v.can = false;
    // Its calls are aarch64's.
    let mut call = |v: &mut Arm32, mem: &mut GuestMemory, nr: u64, args: [u64; 6]| {
        v.r[7] = nr;
        v.r[..6].copy_from_slice(&args);
        v.r[13] = SP;
        k.service(&mut cx, Exit::Syscall, v, mem);
        i64::from(v.r[0] as u32 as i32)
    };
    put_str(&mut mem, DATA, "/p");
    let elf = arm_elf(0x1_0000, &[0x00, 0xdf], 1);
    mem.write(DATA + 0x1000, &elf).unwrap();
    let fd = call(&mut v, &mut mem, 56, [AT_FDCWD, DATA, 0o102, 0o755, 0, 0]);
    assert!(fd >= 0);
    let len = elf.len() as u64;
    assert_eq!(
        call(
            &mut v,
            &mut mem,
            64,
            [fd as u64, DATA + 0x1000, len, 0, 0, 0]
        ),
        len as i64
    );
    assert_eq!(call(&mut v, &mut mem, 57, [fd as u64, 0, 0, 0, 0, 0]), 0);
    // execve(path, argv, envp), 64-bit arrays.
    mem.write(DATA + 0x80, &[0; 16]).unwrap();
    let r = call(
        &mut v,
        &mut mem,
        221,
        [DATA, DATA + 0x80, DATA + 0x88, 0, 0, 0],
    );
    assert_eq!(r, e(Errno::ENOEXEC));
    assert!(!mem.arm32() && !v.aarch32, "the old image stays");
}

#[test]
fn the_policy_sees_a_translation_by_its_aarch64_number() {
    assert_eq!(aarch64_number(Sysno::Lseek), Some(62));
    assert_eq!(aarch64_number(Sysno::RtSigsuspend), Some(133));
    assert_eq!(aarch64_number(Sysno::Dup2), None, "aarch64 has none");
}

#[test]
fn seccomp_filters_see_audit_arch_arm_and_the_eabi_number() {
    let (k, mut mem, mut v, mut cx) = arm_setup();
    // if (arch == AUDIT_ARCH_ARM && nr == 20 /* getpid */) ERRNO(1); else ALLOW.
    let prog: [(u16, u8, u8, u32); 6] = [
        (0x20, 0, 0, 4),
        (0x15, 0, 3, 0x4000_0028),
        (0x20, 0, 0, 0),
        (0x15, 0, 1, 20),
        (0x06, 0, 0, 0x0005_0001),
        (0x06, 0, 0, 0x7fff_0000),
    ];
    let mut raw = Vec::new();
    for (code, jt, jf, kk) in prog {
        raw.extend_from_slice(&code.to_le_bytes());
        raw.extend_from_slice(&[jt, jf]);
        raw.extend_from_slice(&kk.to_le_bytes());
    }
    mem.write(DATA + 0x100, &raw).unwrap();
    // A compat `struct sock_fprog`: len, then a 32-bit pointer.
    let mut f = [0u8; 8];
    f[0..2].copy_from_slice(&6u16.to_le_bytes());
    f[4..8].copy_from_slice(&((DATA + 0x100) as u32).to_le_bytes());
    mem.write(DATA, &f).unwrap();
    cx.cur.no_new_privs = true;
    // seccomp(SECCOMP_SET_MODE_FILTER, 0, prog)
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 383, &[1, 0, DATA]), 0);
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 20, &[]), e(Errno::EPERM));
    assert!(
        svc(&k, &mut cx, &mut v, &mut mem, 224, &[]) > 0,
        "gettid allowed"
    );
}

#[test]
fn per_linux32_needs_a_cpu_that_runs_aarch32() {
    let (k, mut mem, mut v, mut cx) = arm_setup();
    // A 64-bit task (the aarch64 table: personality is 92).
    v.aarch32 = false;
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 92, &[8]), 0);
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 92, &[0xffff_ffff]), 8);
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 92, &[0]), 8);
    // On a CPU without AArch32: EINVAL, for PER_LINUX32 only (any flags).
    v.can = false;
    let r = svc(&k, &mut cx, &mut v, &mut mem, 92, &[0x0040_0008]);
    assert_eq!(r, e(Errno::EINVAL));
    assert_eq!(svc(&k, &mut cx, &mut v, &mut mem, 92, &[0x0040_0000]), 0);
    assert_eq!(cx.cur.personality, 0x0040_0000);
    assert_eq!(
        svc(&k, &mut cx, &mut v, &mut mem, 92, &[0xffff_ffff]),
        0x0040_0000
    );
}
