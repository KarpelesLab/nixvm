//! The x86 vcpu's exits, its bridge to nixvm's x86-64 page tables, its
//! segments and its advertised CPU.

use super::*;
use crate::vcpu::Backend;
use crate::vcpu::features::tests::cpuid_on;
use crate::vcpu::mem::{PAGE_SIZE, Prot};

const CODE: u64 = 0x1_0000;
const DATA: u64 = 0x2_0000;
const STACK: u64 = 0x3_0000;

const SYSCALL: [u8; 2] = [0x0F, 0x05];

/// Every feature of the baseline CPU model (`NIXVM_CPU=baseline`), which a
/// snapshot taken on KVM with it may have used, runs on this core.
#[test]
fn the_baseline_cpu_model_is_within_this_core() {
    let have = features().x86;
    let base = crate::vcpu::features::X86Cpuid::BASELINE;
    for (name, want, got) in [
        ("leaf 1 ECX", base.leaf1_ecx, have.leaf1_ecx),
        ("leaf 7 EBX", base.leaf7_ebx, have.leaf7_ebx),
        ("leaf 7 ECX", base.leaf7_ecx, have.leaf7_ecx),
        ("0x80000001 ECX", base.ext1_ecx, have.ext1_ecx),
        ("0x80000001 EDX", base.ext1_edx, have.ext1_edx),
        ("0xD.1 EAX", base.leafd1_eax, have.leafd1_eax),
    ] {
        assert_eq!(want & !got, 0, "{name}: {:#x} missing", want & !got);
    }
    assert_eq!(base.xcr0 & !have.xcr0, 0, "XCR0 components");
}

/// An x86-64 address space with `code` at [`CODE`] (read/execute), an
/// untouched read/write page at [`DATA`] and a stack page below [`STACK`],
/// and a vcpu at its first instruction.
fn guest(code: &[u8]) -> (GuestMemory, Box<dyn Vcpu>) {
    let mut mem = GuestMemory::new(0, 0x40_0000);
    mem.map(CODE, PAGE_SIZE, Prot::rx()).unwrap();
    mem.write_init(CODE, code).unwrap();
    mem.map(DATA, PAGE_SIZE, Prot::rw()).unwrap();
    mem.map(STACK - PAGE_SIZE, PAGE_SIZE, Prot::rw()).unwrap();
    let vcpu = super::super::RsemuBackend::new(Arch::X86_64)
        .unwrap()
        .new_vcpu(CODE, STACK)
        .unwrap();
    (mem, vcpu)
}

/// Run until something other than a resolvable fault.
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

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// `mov eax, imm32`.
fn mov_eax(v: u32) -> Vec<u8> {
    cat(&[&[0xB8], &v.to_le_bytes()])
}

#[test]
fn a_syscall_exits_on_the_instruction_and_returns_past_it() {
    // mov eax, 60; mov edi, 7; syscall; syscall
    let code = cat(&[&mov_eax(60), &[0xBF, 7, 0, 0, 0], &SYSCALL, &SYSCALL]);
    let (mut mem, mut vcpu) = guest(&code);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(vcpu.syscall_nr(), 60);
    assert_eq!(vcpu.syscall_args()[0], 7);
    // `syscall`'s own writes: the return address and the flags.
    assert_eq!(vcpu.reg(1), CODE + 12);
    assert_eq!(vcpu.reg(11), vcpu.rflags());
    assert!(!vcpu.syscall_ia32());
    assert_eq!(vcpu.pc(), CODE + 10);
    assert_eq!(vcpu.syscall_ip(), CODE + 12);
    // Pending: reported again without running.
    assert_eq!(vcpu.run(&mut mem).unwrap(), Exit::Syscall);
    assert!(!vcpu.async_signal_boundary());
    vcpu.set_syscall_ret(42);
    assert_eq!(vcpu.reg(0), 42);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(vcpu.pc(), CODE + 12);
    assert_eq!(vcpu.user_segments(), (USER_CS, USER_DS));
}

#[test]
fn a_store_demand_pages_through_the_tables() {
    // mov ebx, DATA; mov qword [rbx], 0x55; syscall
    let code = cat(&[
        &[0xBB],
        &(DATA as u32).to_le_bytes(),
        &[0x48, 0xC7, 0x03, 0x55, 0, 0, 0],
        &SYSCALL,
    ]);
    let (mut mem, mut vcpu) = guest(&code);
    assert!(!mem.is_resident(DATA));
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(mem.read_u64(DATA).unwrap(), 0x55);
}

#[test]
fn a_store_to_a_read_only_page_is_a_write_fault() {
    let code = cat(&[
        &[0xBB],
        &(DATA as u32).to_le_bytes(),
        &[0x48, 0xC7, 0x03, 0x55, 0, 0, 0],
        &SYSCALL,
    ]);
    let (mut mem, mut vcpu) = guest(&code);
    mem.protect(DATA, PAGE_SIZE, Prot::READ).unwrap();
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::MemFault {
            addr: DATA,
            write: true
        }
    );
    assert_eq!(vcpu.pc(), CODE + 5, "left on the store");
    mem.protect(DATA, PAGE_SIZE, Prot::rw()).unwrap();
    vcpu.flush_tlb();
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(mem.read_u64(DATA).unwrap(), 0x55);
}

#[test]
fn a_fetch_from_unmapped_or_data_memory_faults_at_the_pc() {
    // mov eax, 0x5000_0000; jmp rax
    let code = cat(&[&mov_eax(0x5000_0000), &[0xFF, 0xE0]]);
    let (mut mem, mut vcpu) = guest(&code);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::MemFault {
            addr: 0x5000_0000,
            write: false
        }
    );
    assert_eq!(vcpu.pc(), 0x5000_0000);
    // NX: the data page isn't executable.
    vcpu.set_pc(DATA);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::MemFault {
            addr: DATA,
            write: false
        }
    );
}

#[test]
fn traps_and_undefined_instructions() {
    // int3; ud2; xor ecx, ecx; div ecx; hlt
    let (mut mem, mut vcpu) = guest(&[0xCC, 0x0F, 0x0B, 0x31, 0xC9, 0xF7, 0xF1, 0xF4]);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::Breakpoint {
            pc: CODE + 1,
            code: 3
        }
    );
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::IllegalInstruction { pc: CODE + 1 }
    );
    vcpu.set_pc(CODE + 3);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::ArithmeticFault {
            pc: CODE + 5,
            code: 1,
            vector: 0
        }
    );
    // A privileged instruction at CPL 3.
    vcpu.set_pc(CODE + 7);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::ProtectionFault { pc: CODE + 7 }
    );
}

/// The CPU the guest is told about is the one whose `CPUID` it reads.
#[test]
fn the_advertised_cpu_is_the_cores() {
    let backend = super::super::RsemuBackend::new(Arch::X86_64).unwrap();
    let c = backend.cpu_features().x86;
    let (_, _, ecx, edx) = cpuid_on(&backend, 1, 0);
    assert_eq!((ecx, edx), (c.leaf1_ecx, c.leaf1_edx));
    let (_, ebx, ecx, _) = cpuid_on(&backend, 7, 0);
    assert_eq!((ebx, ecx), (c.leaf7_ebx, c.leaf7_ecx));
    let (_, _, ecx, edx) = cpuid_on(&backend, 0x8000_0001, 0);
    assert_eq!((ecx, edx), (c.ext1_ecx, c.ext1_edx));
    let (eax, _, _, edx) = cpuid_on(&backend, 0xD, 0);
    assert_eq!(u64::from(edx) << 32 | u64::from(eax), c.xcr0);
    assert_eq!(cpuid_on(&backend, 0xD, 1).0, c.leafd1_eax);
    // x86-64-v3, OSXSAVE included; RDRAND and RDTSCP, no AES-NI or PCLMULQDQ.
    assert_eq!(c.leaf1_ecx >> 27 & 1, 1, "OSXSAVE");
    assert_eq!(c.leaf7_ebx >> 5 & 1, 1, "AVX2");
    for (bit, name) in [(1, "pclmulqdq"), (25, "aes")] {
        assert_eq!(c.leaf1_ecx >> bit & 1, 0, "{name}");
    }
    assert_eq!(c.leaf1_ecx >> 30 & 1, 1, "rdrand");
    assert_eq!(c.ext1_edx >> 27 & 1, 1, "rdtscp");
    let (hwcap, hwcap2) = backend.cpu_features().x86_hwcaps();
    assert_eq!(hwcap, u64::from(c.leaf1_edx));
    // FSGSBASE: in `CPUID`, in `AT_HWCAP2` and in the `flags` line alike.
    assert_eq!(c.leaf7_ebx & 1, 1, "fsgsbase");
    assert_eq!(hwcap2, 2, "HWCAP2_FSGSBASE");
    assert!(
        backend
            .cpu_features()
            .x86_flags()
            .contains(" fsgsbase bmi1 ")
    );
}

#[test]
fn fs_base_addresses_tls() {
    // mov rax, fs:[8]; syscall
    let code = cat(&[&[0x64, 0x48, 0x8B, 0x04, 0x25, 8, 0, 0, 0], &SYSCALL]);
    let (mut mem, mut vcpu) = guest(&code);
    mem.write_init(DATA + 8, &0x1234_5678_9abc_def0u64.to_le_bytes())
        .unwrap();
    vcpu.set_tls(DATA);
    assert!(vcpu.set_gs_base(0x77));
    assert_eq!(vcpu.gs_base(), 0x77);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!(vcpu.reg(0), 0x1234_5678_9abc_def0);
}

/// User code reads and writes its `FS` and `GS` bases itself
/// (`CR4.FSGSBASE`), and the kernel reads back what it wrote: there is no
/// other record of them. A fork has the same; writing a base leaves the
/// selector; an address that isn't canonical is `#GP`.
#[test]
fn user_code_reads_and_writes_its_segment_bases() {
    const FS2: u64 = 0x7000_1234_5000;
    const GS2: u64 = 0x7000_4321_6000;
    // rdfsbase rax; rdgsbase rbx; movabs rcx, FS2; wrfsbase rcx;
    // movabs rdx, GS2; wrgsbase rdx; syscall
    let code = cat(&[
        &[0xF3, 0x48, 0x0F, 0xAE, 0xC0],
        &[0xF3, 0x48, 0x0F, 0xAE, 0xCB],
        &[0x48, 0xB9],
        &FS2.to_le_bytes(),
        &[0xF3, 0x48, 0x0F, 0xAE, 0xD1],
        &[0x48, 0xBA],
        &GS2.to_le_bytes(),
        &[0xF3, 0x48, 0x0F, 0xAE, 0xDA],
        &SYSCALL,
        // movabs rcx, 2^63; wrfsbase rcx
        &[0x48, 0xB9],
        &(1u64 << 63).to_le_bytes(),
        &[0xF3, 0x48, 0x0F, 0xAE, 0xD1],
    ]);
    let (mut mem, mut vcpu) = guest(&code);
    vcpu.set_tls(DATA);
    assert!(vcpu.set_gs_base(0x77));
    assert_eq!(vcpu.fs_base(), Some(DATA));
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert_eq!((vcpu.reg(0), vcpu.reg(3)), (DATA, 0x77), "what it read");
    assert_eq!((vcpu.fs_base(), vcpu.gs_base()), (Some(FS2), GS2));
    let child = vcpu.fork().unwrap();
    assert_eq!((child.fs_base(), child.gs_base()), (Some(FS2), GS2));
    // The bases alone: a selector stays what it was.
    assert!(vcpu.load_data_segment(usize::from(seg::GS), 0x2b));
    assert!(vcpu.set_segment_bases(Some(DATA), None));
    assert!(vcpu.set_segment_bases(None, Some(0x99)));
    assert_eq!((vcpu.fs_base(), vcpu.gs_base()), (Some(DATA), 0x99));
    assert_eq!(vcpu.segment_selector(usize::from(seg::GS)), 0x2b);
    vcpu.set_syscall_ret(0);
    let at = vcpu.pc() + 10;
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::ProtectionFault { pc: at });
    assert_eq!(vcpu.fs_base(), Some(DATA), "the write didn't happen");
}

/// A far return into `__USER32_CS` runs 32-bit code, whose `int $0x80` is
/// an i386 syscall; a TLS entry loaded into `%gs` addresses through its base.
#[test]
fn compatibility_mode_and_int80() {
    // push 0x23; lea rax, [rip + 4]; push rax; retfq
    // 32-bit: mov eax, [gs:0]; mov ebx, eax; mov eax, 20; int 0x80
    let mut code = cat(&[
        &[0x6A, 0x23],
        &[0x48, 0x8D, 0x05, 3, 0, 0, 0],
        &[0x50],
        &[0x48, 0xCB],
    ]);
    code.extend_from_slice(&[0x65, 0xA1, 0, 0, 0, 0, 0x89, 0xC3]);
    code.extend_from_slice(&mov_eax(20));
    code.extend_from_slice(&[0xCD, 0x80]);
    let (mut mem, mut vcpu) = guest(&code);
    mem.write_init(DATA, &0xfeed_beefu32.to_le_bytes()).unwrap();
    // A flat-ish 32-bit data segment based at DATA, in TLS entry 0 (0x63).
    let base = DATA;
    let desc = 0x00CF_F200_0000_FFFFu64 | (base & 0xFF_FFFF) << 16 | (base >> 24) << 56;
    assert!(vcpu.set_tls_desc(0, desc));
    assert_eq!(vcpu.tls_desc(0), desc);
    assert!(vcpu.load_data_segment(5, 0x63));
    assert_eq!(vcpu.segment_selector(5), 0x63);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    assert!(vcpu.syscall_ia32());
    assert_eq!(vcpu.syscall_nr(), 20);
    assert_eq!(vcpu.syscall_args()[0], 0xfeed_beef);
    assert_eq!(vcpu.user_segments(), (USER32_CS, USER_DS));
    let at = vcpu.pc();
    vcpu.set_syscall_ret(5);
    assert_eq!(vcpu.pc(), at + 2);
    // Back to 64-bit mode, as a signal handler would be entered.
    assert!(vcpu.set_user_segments(USER_CS, USER_DS));
    assert!(!vcpu.set_user_segments(0x10, USER_DS), "a kernel segment");
    assert_eq!(vcpu.user_segments(), (USER_CS, USER_DS));
}

#[test]
fn the_xsave_image_round_trips() {
    // mov rax, imm64; movq xmm3, rax; fld1; syscall
    let code = cat(&[
        &[0x48, 0xB8],
        &0x0123_4567_89ab_cdefu64.to_le_bytes(),
        &[0x66, 0x48, 0x0F, 0x6E, 0xD8],
        &[0xD9, 0xE8],
        &SYSCALL,
    ]);
    let (mut mem, mut vcpu) = guest(&code);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    let img = vcpu.simd_state();
    assert_eq!(img.len(), crate::vcpu::X86_XSAVE_SIZE);
    assert_eq!(
        &img[160 + 48..168 + 48],
        &0x0123_4567_89ab_cdefu64.to_le_bytes()
    );
    assert_eq!(u32::from_le_bytes(img[24..28].try_into().unwrap()), 0x1f80);
    // ST(0) = 1.0, its tag valid.
    assert_eq!(&img[32..42], &[0, 0, 0, 0, 0, 0, 0, 0x80, 0xff, 0x3f]);
    assert_ne!(img[4], 0);
    let mut child = vcpu.fork().unwrap();
    assert_eq!(child.simd_state(), img);
    child.set_simd_state(&vec![0; 512]);
    assert_ne!(child.simd_state(), img);
    child.set_simd_state(&img);
    assert_eq!(child.simd_state(), img);
}

#[test]
fn a_fork_runs_on_from_the_same_point() {
    // mov eax, 1; syscall; mov eax, 2; syscall
    let code = cat(&[&mov_eax(1), &SYSCALL, &mov_eax(2), &SYSCALL]);
    let (mut mem, mut vcpu) = guest(&code);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
    vcpu.set_tls(0x1234);
    let mut child = vcpu.fork().unwrap();
    child.set_syscall_ret(0);
    let mut child_mem = mem.fork();
    assert_eq!(run(&mut *child, &mut child_mem), Exit::Syscall);
    assert_eq!(child.syscall_nr(), 2);
    assert_eq!(child.pc(), CODE + 12);
}

#[test]
fn single_step_traps_after_one_instruction() {
    let code = cat(&[&mov_eax(1), &mov_eax(2), &SYSCALL]);
    let (mut mem, mut vcpu) = guest(&code);
    vcpu.set_single_step(true);
    assert_eq!(
        vcpu.run(&mut mem).unwrap(),
        Exit::DebugTrap {
            pc: CODE + 5,
            dr6: 1 << 14
        }
    );
    assert_eq!(vcpu.reg(0), 1);
}

/// `TF` set by the guest itself (`popf`) traps after each instruction: the
/// `#DB` isn't an exit of rsemu's, so it is delivered through nixvm's IDT and
/// taken back from the kernel stack.
#[test]
fn the_trap_flag_steps() {
    // pushfq; or dword [rsp], 0x100; popfq; nop; nop; syscall
    let code = cat(&[
        &[0x9C, 0x81, 0x0C, 0x24, 0x00, 0x01, 0, 0, 0x9D, 0x90, 0x90],
        &SYSCALL,
    ]);
    let (mut mem, mut vcpu) = guest(&code);
    // The trap comes after the instruction after the `popf`.
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::DebugTrap {
            pc: CODE + 10,
            dr6: 1 << 14
        }
    );
    assert_eq!(vcpu.rflags() & 0x100, 0x100);
    assert_eq!(vcpu.user_segments(), (USER_CS, USER_DS));
    assert_eq!(vcpu.sp(), STACK);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::DebugTrap {
            pc: CODE + 11,
            dr6: 1 << 14
        }
    );
    vcpu.set_rflags(vcpu.rflags() & !0x100);
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
}

#[test]
fn an_initial_signal_frame_accepts_edits_to_xmm_and_ymm() {
    let (_, mut vcpu) = guest(&SYSCALL);
    let mut image = vcpu.simd_state();
    image[160] = 42;
    image[576] = 66;
    vcpu.set_simd_state(&image);
    assert_eq!(vcpu.simd_state(), image);
}

#[test]
fn an_execute_breakpoint_resumes_once_and_does_not_follow_fork() {
    let (mut mem, mut vcpu) = guest(&[0x90, 0x0f, 0x05]); // nop; syscall
    let mut dr = [0; 8];
    dr[0] = CODE;
    dr[7] = 1;
    assert!(vcpu.set_debug_regs(&dr));
    let mut child = vcpu.fork().unwrap();
    assert_eq!(run(&mut *child, &mut mem), Exit::Syscall);
    assert_eq!(
        run(&mut *vcpu, &mut mem),
        Exit::DebugTrap { pc: CODE, dr6: 1 }
    );
    assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
}
