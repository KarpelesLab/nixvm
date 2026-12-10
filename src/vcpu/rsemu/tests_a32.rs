//! AArch32 state on the rsemu vcpu: hand-assembled ARM and Thumb programs
//! run over nixvm's own page tables.
//!
//! [`PROG`] is `armv7a-linux-gnueabihf` code (clang 22, `-mfpu=vfpv3`,
//! `llvm-objcopy -O binary`); each test enters it at one label.

use std::sync::Arc;

use super::exclusive::{Exclusives, Port};
use super::*;
use crate::vcpu::kuser32;
use crate::vcpu::mem::{PAGE_SIZE, Prot};

const CODE: u64 = 0x1_0000;
const DATA: u64 = 0x2_0000;
const STACK: u64 = 0x3_0000;
const KUSER: u64 = 0x5_0000;

/// The program, one word per line, at [`CODE`]:
///
/// ```text
/// 00 write:       mov r0,#1; movw r1,#0; movt r1,#2; mov r2,#5; mov r7,#4
/// 14              svc #0; mov r7,#1; svc #0
/// 20 thumb_write: movs r0,#1; movs r1,#2; lsls r1,r1,#16; movs r2,#5
/// 28              movs r7,#4; svc #0; movs r7,#1; svc #0
/// 30 fault:       movw r1,#0; movt r1,#0x5000; ldr r0,[r1]; svc #0
/// 40 tls:         mrc p15,0,r3,c13,c0,3; svc #0
/// 48 vfp:         vmov.f64 d0,#1.5; vmov.f64 d1,#2.0; vmul.f64 d2,d0,d1
/// 54              vadd.f64 d31,d2,d0; vcvt.s32.f64 s0,d31; vmov r0,s0
/// 60              vmrs r1,fpscr; svc #0
/// 68 excl:        movw r1,#0; movt r1,#2; mov r2,#7
/// 74           1: ldrex r0,[r1]; add r0,r0,r2; strex r3,r0,[r1]; cmp r3,#0
/// 84              bne 1b; strex r4,r0,[r1]; svc #0
/// 90 inter:       add r0,pc,#1; bx r0
/// 98 (Thumb)      movs r5,#42; adr r0,back; bx r0; nop
/// a0 back:        mov r6,#9; svc #0
/// ```
const PROG: [u32; 42] = [
    0xe3a0_0001,
    0xe300_1000,
    0xe340_1002,
    0xe3a0_2005,
    0xe3a0_7004,
    0xef00_0000,
    0xe3a0_7001,
    0xef00_0000,
    0x2102_2001,
    0x2205_0409,
    0xdf00_2704,
    0xdf00_2701,
    0xe300_1000,
    0xe345_1000,
    0xe591_0000,
    0xef00_0000,
    0xee1d_3f70,
    0xef00_0000,
    0xeeb7_0b08,
    0xeeb0_1b00,
    0xee20_2b01,
    0xee72_fb00,
    0xeebd_0bef,
    0xee10_0a10,
    0xeef1_1a10,
    0xef00_0000,
    0xe300_1000,
    0xe340_1002,
    0xe3a0_2007,
    0xe191_0f9f,
    0xe080_0002,
    0xe181_3f90,
    0xe353_0000,
    0x1aff_fffa,
    0xe181_4f90,
    0xef00_0000,
    0xe28f_0001,
    0xe12f_ff10,
    0xa001_252a,
    0xbf00_4700,
    0xe3a0_6009,
    0xef00_0000,
];

/// An aarch64 address space with [`PROG`] at [`CODE`] (read/execute),
/// (and [`CALLER_PROG`] at [`CALLERS`]), "hello" at [`DATA`] (read/write),
/// the kuser helpers' page at [`KUSER`]
/// and a stack below [`STACK`], and a vcpu switched to AArch32 at
/// `CODE + entry` (bit 0: Thumb).
fn guest(entry: u64) -> (GuestMemory, Box<dyn Vcpu>) {
    let mut mem = GuestMemory::new(0, 0x40_0000);
    mem.set_guest_arch(Arch::Aarch64).unwrap();
    mem.map(CODE, PAGE_SIZE, Prot::rx()).unwrap();
    let bytes: Vec<u8> = PROG.iter().flat_map(|w| w.to_le_bytes()).collect();
    mem.write_init(CODE, &bytes).unwrap();
    let callers: Vec<u8> = CALLER_PROG.iter().flat_map(|w| w.to_le_bytes()).collect();
    mem.write_init(CALLERS, &callers).unwrap();
    mem.map(DATA, PAGE_SIZE, Prot::rw()).unwrap();
    mem.write_init(DATA, b"hello").unwrap();
    mem.map(KUSER, PAGE_SIZE, Prot::rx()).unwrap();
    mem.write_init(KUSER, &kuser32::vectors_page()).unwrap();
    mem.map(STACK - PAGE_SIZE, PAGE_SIZE, Prot::rw()).unwrap();
    let mut vcpu = RsemuBackend::new(Arch::Aarch64)
        .unwrap()
        .new_vcpu(0, 0)
        .unwrap();
    vcpu.reset(CODE + entry, STACK);
    assert!(vcpu.set_aarch32(true));
    assert!(vcpu.aarch32());
    (mem, vcpu)
}

/// Run until something other than a resolvable fault or a preemption.
fn run(vcpu: &mut dyn Vcpu, mem: &mut GuestMemory) -> Exit {
    loop {
        match vcpu.run(mem).unwrap() {
            Exit::MemFault { addr, write }
                if mem.demand_fault(addr) || mem.cow_fault(addr, write) =>
            {
                vcpu.flush_tlb();
            }
            Exit::Interrupted => {}
            exit => return exit,
        }
    }
}

const T: u64 = 1 << 5;
const C: u64 = 1 << 29;

#[test]
fn an_arm_program_writes_and_exits() {
    let (mut mem, mut vcpu) = guest(0);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert!(vcpu.syscall_aarch32());
    assert_eq!(vcpu.syscall_nr(), 4);
    assert_eq!(vcpu.syscall_args()[..3], [1, DATA, 5]);
    let mut buf = [0u8; 5];
    mem.read(DATA, &mut buf).unwrap();
    assert_eq!(&buf, b"hello");
    assert_eq!(vcpu.pc(), CODE + 0x14, "on the svc");
    assert_eq!(vcpu.syscall_ip(), CODE + 0x18);
    assert_eq!(vcpu.rflags() & 0x1f, 0x10, "User mode");
    assert_eq!(vcpu.rflags() & T, 0);
    assert_eq!(vcpu.sp(), STACK);
    assert_eq!(vcpu.reg(13), STACK);
    // Pending: reported again without running.
    assert_eq!(vcpu.run(&mut mem).unwrap(), Exit::Syscall);
    assert!(!vcpu.async_signal_boundary());
    vcpu.set_syscall_ret(5);
    assert_eq!(vcpu.reg(0), 5);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(vcpu.syscall_nr(), 1);
    assert_eq!(vcpu.pc(), CODE + 0x1c);
}

#[test]
fn a_thumb_program_writes_and_exits() {
    let (mut mem, mut vcpu) = guest(0x20 | 1);
    assert_eq!(vcpu.pc(), CODE + 0x20, "pc without the Thumb bit");
    assert_ne!(vcpu.rflags() & T, 0);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(vcpu.syscall_nr(), 4);
    assert_eq!(vcpu.syscall_args()[..3], [1, DATA, 5]);
    assert_eq!(vcpu.pc(), CODE + 0x2a);
    assert_eq!(vcpu.syscall_ip(), CODE + 0x2c, "a 16-bit svc");
    vcpu.set_syscall_ret(5);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(vcpu.syscall_nr(), 1);
    assert_eq!(vcpu.pc(), CODE + 0x2e);
}

#[test]
fn a_load_from_an_unmapped_page_faults_on_the_instruction() {
    let (mut mem, mut vcpu) = guest(0x30);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::MemFault {
            addr: 0x5000_0000,
            write: false
        }
    );
    assert_eq!(vcpu.pc(), CODE + 0x38, "left on the load");
}

#[test]
fn a_fetch_from_unmapped_memory_faults_at_its_address() {
    let (mut mem, mut vcpu) = guest(0);
    vcpu.set_pc(0x6000_0000);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::MemFault {
            addr: 0x6000_0000,
            write: false
        }
    );
}

#[test]
fn a_store_to_a_read_only_page_is_a_write_fault_and_reruns() {
    let (mut mem, mut vcpu) = guest(0x68);
    mem.protect(DATA, PAGE_SIZE, Prot::READ).unwrap();
    vcpu.flush_tlb();
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::MemFault {
            addr: DATA,
            write: true
        }
    );
    assert_eq!(vcpu.pc(), CODE + 0x7c, "left on the strex");
    mem.protect(DATA, PAGE_SIZE, Prot::rw()).unwrap();
    vcpu.flush_tlb();
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(
        mem.read_u32(DATA).unwrap(),
        u32::from_le_bytes(*b"hell") + 7
    );
}

#[test]
fn set_tls_is_tpidruro() {
    let (mut mem, mut vcpu) = guest(0x40);
    vcpu.set_tls(0x1234_5678);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(vcpu.reg(3), 0x1234_5678);
}

#[test]
fn vfp_arithmetic_and_its_signal_frame_state() {
    let (mut mem, mut vcpu) = guest(0x48);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(vcpu.reg(0), 4, "vcvt rounds toward zero");
    let fp = vcpu.simd_state();
    assert_eq!(fp.len(), 32 * 8 + 4);
    let d = |i: usize| f64::from_le_bytes(fp[i * 8..i * 8 + 8].try_into().unwrap());
    assert_eq!((d(1), d(2), d(31)), (2.0, 3.0, 4.5));
    // s0 is d0's low half, and holds the conversion.
    assert_eq!(d(0).to_bits(), 1.5f64.to_bits() | 4);
    let fpscr = u32::from_le_bytes(fp[256..].try_into().unwrap());
    assert_eq!(u64::from(fpscr), vcpu.reg(1), "vmrs reads FPSCR");
    // A signal frame's state comes back.
    let mut frame = fp.clone();
    frame[8 * 7..8 * 8].copy_from_slice(&(-0.25f64).to_le_bytes());
    frame[256..].copy_from_slice(&(1u32 << 24).to_le_bytes()); // FZ
    vcpu.set_simd_state(&frame);
    assert_eq!(vcpu.simd_state(), frame);
}

#[test]
fn ldrex_strex_update_and_a_bare_strex_fails() {
    let (mut mem, mut vcpu) = guest(0x68);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    let hell = u32::from_le_bytes(*b"hell");
    assert_eq!(mem.read_u32(DATA).unwrap(), hell + 7);
    assert_eq!(vcpu.reg(3), 0, "the strex after the ldrex passed");
    assert_eq!(vcpu.reg(4), 1, "the second strex had no reservation");
}

#[test]
fn a_syscall_between_ldrex_and_strex_clears_the_reservation() {
    // Step to just past the ldrex, then leave to the kernel (a step's
    // trap): the strex fails and the loop goes round again.
    let (mut mem, mut vcpu) = guest(0x68);
    for _ in 0..4 {
        vcpu.set_single_step(true);
        assert!(matches!(
            vcpu.run(&mut mem).unwrap(),
            Exit::DebugTrap { .. }
        ));
    }
    assert_eq!(vcpu.pc(), CODE + 0x78, "past the ldrex");
    for _ in 0..3 {
        vcpu.set_single_step(true);
        assert!(matches!(
            vcpu.run(&mut mem).unwrap(),
            Exit::DebugTrap { .. }
        ));
    }
    assert_eq!(vcpu.reg(3), 1, "the reservation went with the exit");
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(
        mem.read_u32(DATA).unwrap(),
        u32::from_le_bytes(*b"hell") + 7,
        "added once"
    );
}

#[test]
fn arm_and_thumb_interwork() {
    let (mut mem, mut vcpu) = guest(0x90);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(vcpu.reg(5), 42, "ran the Thumb part");
    assert_eq!(vcpu.reg(6), 9, "and came back");
    assert_eq!(vcpu.pc(), CODE + 0xa4);
    assert_eq!(vcpu.rflags() & T, 0, "in ARM state");
}

#[test]
fn set_rflags_switches_state_and_keeps_user_mode() {
    let (mut mem, mut vcpu) = guest(0);
    // A signal handler in Thumb: the kernel sets the pc and CPSR.T.
    vcpu.set_rflags(T | 0x1f | C);
    vcpu.set_pc(CODE + 0x20);
    assert_eq!(vcpu.rflags() & (0x1f | T | C), 0x10 | T | C);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(vcpu.pc(), CODE + 0x2a);
}

#[test]
fn a_fork_runs_on_from_the_same_point_in_aarch32_state() {
    let (mut mem, mut vcpu) = guest(0x40);
    vcpu.set_tls(0xabcd);
    // Stopped before the mrc ran: fork there.
    let mut child = vcpu.fork().unwrap();
    let mut child_mem = mem.fork();
    vcpu.flush_tlb();
    assert!(child.aarch32());
    assert_eq!(child.pc(), CODE + 0x40);
    assert_eq!(run(&mut *child, &mut child_mem), Exit::Syscall);
    assert_eq!(child.reg(3), 0xabcd, "TPIDRURO came along");
    assert_eq!(child.pc(), CODE + 0x44);
    // And at a syscall, as `fork` itself is.
    let (mut mem, mut vcpu) = guest(0);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    let mut child = vcpu.fork().unwrap();
    let mut child_mem = mem.fork();
    child.set_syscall_ret(0);
    assert_eq!(child.reg(0), 0);
    assert_eq!(run(&mut *child, &mut child_mem), Exit::Syscall);
    assert_eq!(child.syscall_nr(), 1);
    assert_eq!(child.pc(), CODE + 0x1c);
    vcpu.set_syscall_ret(1234);
    assert_eq!(vcpu.reg(0), 1234);
}

#[test]
fn reset_returns_to_aarch64() {
    let (mut mem, mut vcpu) = guest(0);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    // movz x8, #93; svc #0 (AArch64).
    mem.protect(CODE, PAGE_SIZE, Prot::rw()).unwrap();
    mem.write(CODE + 0x200, &0xD280_0BA8u32.to_le_bytes())
        .unwrap();
    mem.write(CODE + 0x204, &0xD400_0001u32.to_le_bytes())
        .unwrap();
    mem.protect(CODE, PAGE_SIZE, Prot::rx()).unwrap();
    vcpu.reset(CODE + 0x200, STACK);
    assert!(!vcpu.aarch32());
    assert!(vcpu.set_aarch32(false));
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert!(!vcpu.syscall_aarch32());
    assert_eq!(vcpu.syscall_nr(), 93);
    assert_eq!(vcpu.pc(), CODE + 0x204);
}

#[test]
fn breakpoints_and_undefined_instructions() {
    let (mut mem, mut vcpu) = guest(0);
    mem.protect(CODE, PAGE_SIZE, Prot::rw()).unwrap();
    // bkpt #7; udf #16 (Linux's ARM breakpoint); udf #0; Thumb udf #1.
    for (at, word) in [
        (0x100, 0xe120_0077u32),
        (0x104, 0xe7f0_01f0),
        (0x108, 0xe7f0_00f0),
    ] {
        mem.write(CODE + at, &word.to_le_bytes()).unwrap();
    }
    mem.write(CODE + 0x10c, &0xde01u16.to_le_bytes()).unwrap();
    mem.protect(CODE, PAGE_SIZE, Prot::rx()).unwrap();
    vcpu.flush_tlb();
    vcpu.set_pc(CODE + 0x100);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::Breakpoint {
            pc: CODE + 0x100,
            code: 7
        }
    );
    vcpu.set_pc(CODE + 0x104);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::Breakpoint {
            pc: CODE + 0x104,
            code: 0
        }
    );
    vcpu.set_pc(CODE + 0x108);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::IllegalInstruction { pc: CODE + 0x108 }
    );
    vcpu.set_pc((CODE + 0x10c) | 1);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::Breakpoint {
            pc: CODE + 0x10c,
            code: 0
        }
    );
}

/// Callers of the kuser helpers, at [`CALLERS`]: each calls the helper whose
/// address is in `r4` the way a program does (`blx r4`, from ARM or from
/// Thumb; the helpers are ARM code and return with `bx lr`), then saves the
/// flags it returned with in `r5`.
///
/// ```text
/// 00 arm_call:        blx r4; mrs r5,apsr; svc #0
/// 0c thumb_call:      blx r4; mrs r5,apsr; svc #0         (Thumb)
/// 14 add_loop:     1: ldr r0,[r6]; add r1,r0,#1; mov r2,r6; blx r4
/// 24                  addcc r9,r9,#1; bcc 1b              (lost: retry)
/// 2c                  subs r8,r8,#1; bne 1b; svc #0
/// ```
///
/// `add_loop` is `__kuser_cmpxchg`'s documented `atomic_add`: add 1 to
/// `*r6`, `r8` times, counting the retries in `r9`.
const CALLER_PROG: [u32; 14] = [
    0xe12f_ff34,
    0xe10f_5000,
    0xef00_0000,
    0xf3ef_47a0,
    0xdf00_8500,
    0xe596_0000,
    0xe280_1001,
    0xe1a0_2006,
    0xe12f_ff34,
    0x3289_9001,
    0x3aff_fff9,
    0xe258_8001,
    0x1aff_fff7,
    0xef00_0000,
];

/// Where [`CALLER_PROG`] sits, in [`CODE`]'s page.
const CALLERS: u64 = CODE + 0x800;
const ARM_CALL: u64 = CALLERS;
const THUMB_CALL: u64 = CALLERS + 0x0c;
const ADD_LOOP: u64 = CALLERS + 0x14;

/// `N`, `Z`, `C`, `V`.
const NZCV: u64 = 0xf << 28;

/// What a helper call left behind.
struct Called {
    r: [u64; 15],
    /// The flags right after the helper returned.
    flags: u64,
}

/// Call the kuser helper at `helper` (its 0xffff0xxx address, here in the
/// page at [`KUSER`]) with `r0`–`r2` from ARM or Thumb code, with `flags`
/// as the caller's NZCV and every other register a marker.
fn call_kuser(
    vcpu: &mut dyn Vcpu,
    mem: &mut GuestMemory,
    thumb: bool,
    helper: u64,
    args: [u64; 3],
    flags: u64,
) -> Called {
    for i in 0..13 {
        vcpu.set_reg(i, 0x1000_0000 + i as u64);
    }
    for (i, a) in args.into_iter().enumerate() {
        vcpu.set_reg(i, a);
    }
    vcpu.set_reg(4, KUSER + (helper & 0xfff));
    vcpu.set_reg(13, STACK);
    vcpu.set_rflags(0x10 | (flags & NZCV));
    vcpu.set_pc(if thumb { THUMB_CALL | 1 } else { ARM_CALL });
    assert_eq!(run(vcpu, mem), Exit::Syscall);
    let back = if thumb { THUMB_CALL + 6 } else { ARM_CALL + 8 };
    assert_eq!(vcpu.pc(), back, "returned to the caller (thumb: {thumb})");
    assert_eq!(vcpu.rflags() & T != 0, thumb, "in the caller's state");
    Called {
        r: std::array::from_fn(|i| vcpu.reg(i)),
        flags: vcpu.reg(5) & NZCV,
    }
}

/// Registers a helper's documented clobbers leave alone are as the caller
/// set them: every one but `r0`, `r3`, `r5` (the caller's), `ip` and `lr`.
fn assert_preserved(c: &Called, args: [u64; 3], helper: u64) {
    assert_eq!(c.r[1], args[1], "r1");
    assert_eq!(c.r[2], args[2], "r2");
    assert_eq!(c.r[4], KUSER + (helper & 0xfff), "r4");
    for (i, &r) in c.r.iter().enumerate().take(12).skip(6) {
        assert_eq!(r, 0x1000_0000 + i as u64, "r{i}");
    }
    assert_eq!(c.r[13], STACK, "sp");
}

#[test]
fn kuser_cmpxchg_swaps_or_reports_failure_from_arm_and_thumb() {
    let (mut mem, mut vcpu) = guest(0);
    let ptr = DATA + 0x40;
    for thumb in [false, true] {
        mem.write(ptr, &7u32.to_le_bytes()).unwrap();
        // *ptr == 7: stored, 0 and C set (whatever C was).
        let args = [7, 0xdead_beef, ptr];
        let c = call_kuser(&mut *vcpu, &mut mem, thumb, kuser32::KUSER_CMPXCHG, args, 0);
        assert_eq!(c.r[0], 0, "success (thumb: {thumb})");
        assert_ne!(c.flags & C, 0, "C set on success");
        assert_eq!(mem.read_u32(ptr).unwrap(), 0xdead_beef);
        assert_preserved(&c, args, kuser32::KUSER_CMPXCHG);
        // *ptr != 7 now: nothing stored, nonzero and C clear.
        let args = [7, 5, ptr];
        let c = call_kuser(
            &mut *vcpu,
            &mut mem,
            thumb,
            kuser32::KUSER_CMPXCHG,
            args,
            NZCV,
        );
        assert_ne!(c.r[0], 0, "failure (thumb: {thumb})");
        assert_eq!(c.flags & C, 0, "C clear on failure");
        assert_eq!(mem.read_u32(ptr).unwrap(), 0xdead_beef);
        assert_preserved(&c, args, kuser32::KUSER_CMPXCHG);
    }
}

#[test]
fn kuser_cmpxchg64_swaps_or_reports_failure_from_arm_and_thumb() {
    let (mut mem, mut vcpu) = guest(0);
    let (old, new, ptr) = (DATA + 0x40, DATA + 0x48, DATA + 0x50);
    let put = |mem: &mut GuestMemory, at: u64, v: u64| mem.write(at, &v.to_le_bytes()).unwrap();
    let get = |mem: &GuestMemory, at: u64| {
        let mut b = [0u8; 8];
        mem.read(at, &mut b).unwrap();
        u64::from_le_bytes(b)
    };
    let args = [old, new, ptr];
    for thumb in [false, true] {
        put(&mut mem, ptr, 0x0123_4567_89ab_cdef);
        put(&mut mem, old, 0x0123_4567_89ab_cdef);
        put(&mut mem, new, 0x1122_3344_5566_7788);
        let c = call_kuser(
            &mut *vcpu,
            &mut mem,
            thumb,
            kuser32::KUSER_CMPXCHG64,
            args,
            0,
        );
        assert_eq!(c.r[0], 0, "success (thumb: {thumb})");
        assert_ne!(c.flags & C, 0, "C set on success");
        assert_eq!(get(&mem, ptr), 0x1122_3344_5566_7788);
        assert_eq!(get(&mem, old), 0x0123_4567_89ab_cdef, "*oldval untouched");
        assert_preserved(&c, args, kuser32::KUSER_CMPXCHG64);
        // Low words equal, high words not: no swap.
        put(&mut mem, old, 0x0123_4567_5566_7788);
        put(&mut mem, new, 0x0bad);
        let c = call_kuser(
            &mut *vcpu,
            &mut mem,
            thumb,
            kuser32::KUSER_CMPXCHG64,
            args,
            NZCV,
        );
        assert_ne!(c.r[0], 0, "failure on the high word (thumb: {thumb})");
        assert_eq!(c.flags & C, 0, "C clear on failure");
        assert_eq!(get(&mem, ptr), 0x1122_3344_5566_7788);
        assert_preserved(&c, args, kuser32::KUSER_CMPXCHG64);
        // High words equal, low words not: no swap either.
        put(&mut mem, old, 0x1122_3344_0000_0000);
        let c = call_kuser(
            &mut *vcpu,
            &mut mem,
            thumb,
            kuser32::KUSER_CMPXCHG64,
            args,
            NZCV,
        );
        assert_ne!(c.r[0], 0, "failure on the low word (thumb: {thumb})");
        assert_eq!(c.flags & C, 0);
        assert_eq!(get(&mem, ptr), 0x1122_3344_5566_7788);
    }
}

#[test]
fn kuser_memory_barrier_and_get_tls_clobber_nothing() {
    let (mut mem, mut vcpu) = guest(0);
    vcpu.set_tls(0x7700_0000);
    for thumb in [false, true] {
        for flags in [0, NZCV, C] {
            let args = [0x1000_0000, 0x1000_0001, 0x1000_0002];
            let c = call_kuser(
                &mut *vcpu,
                &mut mem,
                thumb,
                kuser32::KUSER_MEMORY_BARRIER,
                args,
                flags,
            );
            assert_eq!(c.r[0], args[0], "r0 (thumb: {thumb})");
            assert_eq!(c.r[3], 0x1000_0003, "r3");
            assert_eq!(c.r[12], 0x1000_000c, "ip");
            assert_eq!(c.flags, flags, "flags");
            assert_preserved(&c, args, kuser32::KUSER_MEMORY_BARRIER);
            let c = call_kuser(
                &mut *vcpu,
                &mut mem,
                thumb,
                kuser32::KUSER_GET_TLS,
                args,
                flags,
            );
            assert_eq!(c.r[0], 0x7700_0000, "TPIDRURO (thumb: {thumb})");
            assert_eq!(c.r[3], 0x1000_0003, "r3");
            assert_eq!(c.r[12], 0x1000_000c, "ip");
            assert_eq!(c.flags, flags, "flags");
            assert_preserved(&c, args, kuser32::KUSER_GET_TLS);
        }
    }
}

/// Two tasks in two address spaces sharing a page (`MAP_SHARED`, across
/// `fork`), on two host threads at once, each adding 1 to the same counter
/// with `__kuser_cmpxchg` many times: no increment is lost.
#[test]
fn kuser_cmpxchg_is_atomic_across_host_threads() {
    const SHARED: u64 = 0x6_0000;
    const ADDS: u64 = 20_000;
    let (mut mem, mut vcpu) = guest(0);
    mem.map_shared_anon(SHARED, PAGE_SIZE, Prot::rw()).unwrap();
    mem.write(SHARED, &0u32.to_le_bytes()).unwrap();
    let child = vcpu.fork().unwrap();
    let child_mem = mem.fork();
    vcpu.flush_tlb();
    let start = Arc::new(std::sync::Barrier::new(2));
    let task = |mut vcpu: Box<dyn Vcpu>, mut mem: GuestMemory| {
        let start = Arc::clone(&start);
        std::thread::spawn(move || {
            vcpu.set_reg(4, KUSER + (kuser32::KUSER_CMPXCHG & 0xfff));
            vcpu.set_reg(6, SHARED);
            vcpu.set_reg(8, ADDS);
            vcpu.set_reg(9, 0);
            vcpu.set_rflags(0x10);
            vcpu.set_pc(ADD_LOOP);
            start.wait();
            assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
            assert_eq!(vcpu.pc(), ADD_LOOP + 0x20);
            assert_eq!(vcpu.reg(8), 0, "all adds done");
            (vcpu.reg(9), mem)
        })
    };
    let a = task(vcpu, mem);
    let b = task(child, child_mem);
    let (retries_a, mem) = a.join().unwrap();
    let (retries_b, _) = b.join().unwrap();
    eprintln!("kuser_cmpxchg contention: {retries_a} + {retries_b} retries");
    assert_eq!(u64::from(mem.read_u32(SHARED).unwrap()), 2 * ADDS);
}

/// The monitor serializes store-exclusives across host threads: of two
/// threads that both marked a granule, only the first to check passes, and
/// a second checking while the first's store is still in flight waits for
/// it and fails.
#[test]
fn concurrent_store_exclusives_cannot_both_pass() {
    use rsemu::core::space::RequesterId;
    use rsemu::cpu::arm::aprofile::monitor::GlobalMonitor;
    let ex = Exclusives::new();
    let mem = {
        let mut mem = GuestMemory::new(0, 0x40_0000);
        mem.set_guest_arch(Arch::Aarch64).unwrap();
        mem.map(DATA, PAGE_SIZE, Prot::rw()).unwrap();
        mem.write_init(DATA, &[0; 8]).unwrap();
        mem
    };
    let port = |ex: &Arc<Exclusives>| {
        let tables = super::aarch32::Tables::for_test(mem.phys_arc(), mem.cr3());
        Arc::new(Port::new(Arc::clone(ex), tables))
    };
    let (a, b) = (port(&ex), port(&ex));
    let me = RequesterId::ANONYMOUS;
    a.mark(me, DATA, 4);
    b.mark(me, DATA + 4, 4);
    assert!(a.store_exclusive(me, DATA, 4), "a's reservation holds");
    // a holds the lock until its store lands; b's check waits for it.
    let waiter = {
        let b = Arc::clone(&b);
        std::thread::spawn(move || b.store_exclusive(me, DATA + 4, 4))
    };
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(!waiter.is_finished(), "b waits for a's store");
    a.observe_store(me, DATA, 4);
    assert!(!waiter.join().unwrap(), "a's store took b's reservation");
    // Nothing is held now: a fresh pair goes through.
    b.mark(me, DATA, 4);
    assert!(b.store_exclusive(me, DATA, 4));
    b.observe_store(me, DATA, 4);
    // b's store landed after a's last hook (its store-exclusive above), so
    // a's load may predate it: a mark taken now is dropped.
    a.mark(me, DATA, 4);
    assert!(!a.store_exclusive(me, DATA, 4), "a stale mark fails");
    // The retry marks after that store and holds. A store-exclusive whose
    // store never lands (it faulted) is let go when the run leaves the core.
    a.mark(me, DATA, 4);
    assert!(a.store_exclusive(me, DATA, 4));
    a.settle();
    b.mark(me, DATA, 4);
    assert!(b.store_exclusive(me, DATA, 4));
    b.observe_store(me, DATA, 4);
}
