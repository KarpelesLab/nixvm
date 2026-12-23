//! Software CPU extension smoke tests and optional throughput benchmarks.
//! Run the benchmarks with `cargo test --release --lib rsemu::parity -- --ignored --nocapture`.

use std::time::{Duration, Instant};

use crate::abi::Arch;
use crate::vcpu::mem::{PAGE_SIZE, Prot};
use crate::vcpu::{Backend, Exit, GuestMemory, Vcpu};

const CODE: u64 = 0x1_0000;
const DATA: u64 = 0x2_0000;
const STACK: u64 = 0x3_0000;

/// A space with `code` at [`CODE`], a data page and a stack, and a vcpu.
fn guest(backend: &dyn Backend, code: &[u8]) -> (GuestMemory, Box<dyn Vcpu>) {
    let mut mem = GuestMemory::new(0, 0x40_0000);
    mem.set_guest_arch(backend.guest_arch()).unwrap();
    mem.map(CODE, 4 * PAGE_SIZE, Prot::rx()).unwrap();
    mem.write_init(CODE, code).unwrap();
    mem.map(DATA, PAGE_SIZE, Prot::rw()).unwrap();
    mem.map(STACK - 4 * PAGE_SIZE, 4 * PAGE_SIZE, Prot::rw())
        .unwrap();
    let vcpu = backend.new_vcpu(CODE, STACK - 64).unwrap();
    (mem, vcpu)
}

/// Run to the first exit that isn't demand paging or preemption.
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

/// Seed the registers with a pattern both CPUs start from: general
/// registers (but the stack pointer) and the vector registers.
fn seed(vcpu: &mut dyn Vcpu, arch: Arch) {
    let pattern = |i: usize| 0x0123_4567_89ab_cdefu64.rotate_left(8 * i as u32) ^ i as u64;
    let gprs = if arch == Arch::X86_64 { 16 } else { 31 };
    for i in (0..gprs).filter(|&i| !(arch == Arch::X86_64 && i == 4)) {
        vcpu.set_reg(i, pattern(i));
    }
    let mut simd = vcpu.simd_state();
    let (lo, hi) = if arch == Arch::X86_64 {
        (160, 416)
    } else {
        (8, simd.len())
    };
    for (i, b) in simd[lo..hi].iter_mut().enumerate() {
        *b = (i * 37 + 11) as u8;
    }
    if arch == Arch::X86_64 {
        for (i, b) in simd[576..].iter_mut().enumerate() {
            *b = (i * 53 + 7) as u8;
        }
    }
    vcpu.set_simd_state(&simd);
}

/// A representative instruction from each supported extension, followed
/// by a system call. No CPU exception should intervene.
fn probe(arch: Arch, prologue: &[u8], cases: &[(&str, Vec<u8>)], end: &[u8]) {
    let backend = crate::vcpu::interpreter(arch).unwrap();
    for (name, body) in cases {
        let code = [prologue, body, end].concat();
        let (mut mem, mut vcpu) = guest(&*backend, &code);
        seed(&mut *vcpu, arch);
        assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall, "{name}");
    }
}

fn hex(s: &str) -> Vec<u8> {
    s.split_whitespace()
        .map(|b| u8::from_str_radix(b, 16).unwrap())
        .collect()
}

#[test]
fn instructions_x86() {
    let cases: Vec<(&str, Vec<u8>)> = [
        ("SSE3 haddps", "F2 0F 7C C1"),
        ("SSSE3 pshufb", "66 0F 38 00 C1"),
        ("SSE4.1 ptest", "66 0F 38 17 C1"),
        ("SSE4.2 pcmpestri", "66 0F 3A 61 C1 00"),
        ("SSE4.2 crc32", "F2 0F 38 F1 C1"),
        ("POPCNT", "F3 0F B8 C1"),
        ("LZCNT", "F3 0F BD C1"),
        ("TZCNT (BMI1)", "F3 0F BC C1"),
        ("MOVBE", "0F 38 F0 04 24"),
        ("CMPXCHG16B", "F0 48 0F C7 0C 24"),
        ("LAHF (64-bit)", "9F"),
        ("AVX vaddps ymm", "C5 F4 58 C2"),
        ("AVX2 vpaddd ymm", "C5 F5 FE C2"),
        ("FMA vfmadd231ps ymm", "C4 E2 75 B8 C2"),
        ("F16C vcvtph2ps", "C4 E2 7D 13 C1"),
        ("BMI1 andn", "C4 E2 70 F2 C2"),
        ("BMI2 pdep", "C4 E2 73 F5 C2"),
        ("XGETBV", "31 C9 0F 01 D0"),
        ("x87 fsin", "D9 E8 D9 FE"),
        ("RDTSC", "0F 31"),
        ("RDTSCP", "0F 01 F9"),
        ("RDRAND", "0F C7 F0"),
        ("CLFLUSH", "0F AE 3C 24"),
        ("PREFETCHW", "0F 0D 0C 24"),
        ("ENDBR64 (CET hint nop)", "F3 0F 1E FA"),
        ("PAUSE", "F3 90"),
        ("MFENCE", "0F AE F0"),
    ]
    .iter()
    .map(|&(n, h)| (n, hex(h)))
    .collect();
    // xor eax, eax; xor ecx, ecx; xor edx, edx (cpuid/xgetbv/cmpxchg16b
    // inputs), and a syscall to end on.
    probe(
        Arch::X86_64,
        &hex("31 C0 31 C9 31 D2"),
        &cases,
        &hex("0F 05"),
    );
}

#[test]
fn instructions_aarch64() {
    let cases: Vec<(&str, Vec<u8>)> = [
        ("CRC32 crc32b", 0x1AC2_4020u32),
        ("LSE casal", 0x88E0_FC22),
        ("UMLAL (vector)", 0x2E62_8020),
        ("UMLAL (by element)", 0x2F42_2020),
        ("UMLSL (by element)", 0x2F42_6020),
        ("SMLAL (by element)", 0x0F42_2020),
        ("SMLSL (by element)", 0x0F42_6020),
        ("UMULL (by element)", 0x2F42_A020),
        ("SMULL (by element)", 0x0F42_A020),
        ("SQDMLAL (by element)", 0x0F42_3020),
        ("SQDMULL (by element)", 0x0F42_B020),
        ("MUL (by element)", 0x4F82_8020),
        ("MLA (by element)", 0x6F82_0020),
        ("SQDMULH (by element)", 0x4F82_C020),
        ("SQRDMULH (by element)", 0x4F82_D020),
        ("FMLA (by element)", 0x4F82_1020),
        ("AES aese", 0x4E28_4820),
        ("PMULL (64-bit)", 0x0EE2_E020),
        ("SHA1 sha1h", 0x5E28_0820),
        ("SHA2 sha256h", 0x5E02_4020),
        ("SHA512 sha512h", 0xCE62_8020),
        ("SHA3 eor3", 0xCE02_0C20),
        ("RDM sqrdmlah", 0x6E82_8420),
        ("DotProd sdot", 0x4E82_9420),
        ("FHM fmlal", 0x0E22_EC20),
        ("FP16 fadd h", 0x1EE2_2820),
        ("ASIMDHP fadd .8h", 0x4E42_1420),
        ("JSCVT fjcvtzs", 0x1E7E_0020),
        ("FCMA fcmla", 0x6E82_C420),
        ("LRCPC ldapr", 0xF8BF_C020),
        ("LRCPC2 ldapur", 0xD940_0020),
        ("FRINTTS frint32z", 0x1E28_4020),
        ("FlagM cfinv", 0xD500_401F),
        ("FlagM2 axflag", 0xD500_405F),
        ("SB", 0xD503_30FF),
        ("DPB dc cvap", 0xD50B_7C21),
        ("BF16 bfdot", 0x6E42_FC20),
        ("I8MM smmla", 0x4E82_A420),
    ]
    .iter()
    .map(|&(n, w)| (n, w.to_le_bytes().to_vec()))
    .collect();
    // mov x1, sp; and an svc #0 to end on.
    probe(
        Arch::Aarch64,
        &0x9100_03E1u32.to_le_bytes(),
        &cases,
        &0xD400_0001u32.to_le_bytes(),
    );
}

/// The engines this build has ([`super::Engine::built`]): the interpreter,
/// and with the `rsemu-jit` feature rsemu's translating engine on its
/// portable backend and with its host code generator.
fn engines() -> Vec<super::Engine> {
    use super::Engine;
    [Engine::Interp, Engine::Jit, Engine::JitHost]
        .into_iter()
        .filter(|e| e.built())
        .collect()
}

/// A loop of system calls that each find `value` in register 0, so that
/// the value says which bytes ran.
fn marker(arch: Arch, value: u8) -> Vec<u8> {
    match arch {
        // movz x0, #value; svc #0; b .-8
        Arch::Aarch64 => {
            let movz = 0xD280_0000u32 | u32::from(value) << 5;
            let code = [movz, 0xD400_0001, 0x17FF_FFFE];
            code.iter().flat_map(|w| w.to_le_bytes()).collect()
        }
        // mov eax, value; syscall; jmp .-9
        Arch::X86_64 => vec![0xB8, value, 0, 0, 0, 0x0F, 0x05, 0xEB, 0xF7],
    }
}

/// Run `vcpu` to its next system call and return the marker it loaded.
fn marked(vcpu: &mut dyn Vcpu, mem: &mut GuestMemory) -> u64 {
    assert_eq!(run(vcpu, mem), Exit::Syscall);
    let value = vcpu.reg(0);
    vcpu.set_syscall_ret(0);
    value
}

/// Code the kernel rewrites while the guest is stopped — a tracer's
/// breakpoint, a `read` into a page of a JIT's, the frame behind a page
/// replaced — is what runs next, on every engine: a translating one has
/// blocks made from the old bytes, and nothing of its own to tell it they
/// changed (`super::code_of`).
#[test]
fn code_the_kernel_rewrites_is_what_runs() {
    for arch in [Arch::Aarch64, Arch::X86_64] {
        for engine in engines() {
            let b = crate::vcpu::interpreter_on(arch, engine).unwrap();
            let what = format!("{} on {engine:?}", arch.as_str());
            let (mut mem, mut vcpu) = guest(&*b, &marker(arch, 1));
            // Twice, so that a translating engine has run its block.
            assert_eq!(marked(&mut *vcpu, &mut mem), 1, "{what}");
            assert_eq!(marked(&mut *vcpu, &mut mem), 1, "{what}");
            // A forced write (the page is not writable), as a tracer's.
            mem.write_init(CODE, &marker(arch, 2)).unwrap();
            assert_eq!(marked(&mut *vcpu, &mut mem), 2, "{what}: after a poke");
            assert_eq!(marked(&mut *vcpu, &mut mem), 2, "{what}");
            // Another frame behind the same address: unmapped and mapped
            // again, as a library unloaded and another loaded in its place.
            mem.unmap(CODE, 4 * PAGE_SIZE).unwrap();
            mem.map(CODE, 4 * PAGE_SIZE, Prot::rx()).unwrap();
            mem.write_init(CODE, &marker(arch, 3)).unwrap();
            vcpu.flush_tlb();
            assert_eq!(marked(&mut *vcpu, &mut mem), 3, "{what}: after a remap");
            // A thread of the same process (a forked core over the same
            // memory) that ran the old bytes too.
            let mut sibling = vcpu.fork().unwrap();
            assert_eq!(marked(&mut *sibling, &mut mem), 3, "{what}: sibling");
            mem.write_init(CODE, &marker(arch, 4)).unwrap();
            assert_eq!(marked(&mut *vcpu, &mut mem), 4, "{what}: after a poke");
            assert_eq!(marked(&mut *sibling, &mut mem), 4, "{what}: sibling");
        }
    }
}

/// Code one thread of a process writes and another runs — a JIT's compiler
/// thread, a patched call site — is what the other runs, on every engine:
/// each thread is a core of its own, and a translating engine sees only its
/// own core's stores (`super::code_of`).
#[test]
fn code_another_thread_rewrites_is_what_runs() {
    for arch in [Arch::Aarch64, Arch::X86_64] {
        for engine in engines() {
            let b = crate::vcpu::interpreter_on(arch, engine).unwrap();
            let what = format!("{} on {engine:?}", arch.as_str());
            // The marker loop at `CODE`, and at `CODE + 0x100` the writer:
            // it stores its register 1 at the address in its register 2,
            // then makes a system call (on AArch64 after the cache
            // maintenance a program owes: `ic ivau, x2; dsb ish; isb`).
            let mut code = marker(arch, 1);
            code.resize(0x100, 0);
            let (store, value): (Vec<u8>, u64) = match arch {
                Arch::Aarch64 => (
                    [
                        0xB900_0041u32,
                        0xD50B_7522,
                        0xD503_3B9F,
                        0xD503_3FDF,
                        0xD400_0001,
                    ]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect(),
                    u64::from(u32::from_le_bytes(marker(arch, 2)[..4].try_into().unwrap())),
                ),
                // mov [rdx], ecx; syscall
                Arch::X86_64 => (
                    vec![0x89, 0x0A, 0x0F, 0x05],
                    u64::from(u32::from_le_bytes(marker(arch, 2)[..4].try_into().unwrap())),
                ),
            };
            code.extend(store);
            let mut mem = GuestMemory::new(0, 0x40_0000);
            mem.set_guest_arch(arch).unwrap();
            mem.map(CODE, PAGE_SIZE, Prot::rwx()).unwrap();
            mem.write_init(CODE, &code).unwrap();
            let mut runner = b.new_vcpu(CODE, 0).unwrap();
            assert_eq!(marked(&mut *runner, &mut mem), 1, "{what}");
            assert_eq!(marked(&mut *runner, &mut mem), 1, "{what}");
            let mut writer = runner.fork().unwrap();
            writer.set_pc(CODE + 0x100);
            writer.set_reg(1, value);
            writer.set_reg(2, CODE);
            assert_eq!(run(&mut *writer, &mut mem), Exit::Syscall, "{what}");
            assert_eq!(marked(&mut *runner, &mut mem), 2, "{what}: after a store");
            assert_eq!(marked(&mut *runner, &mut mem), 2, "{what}");
        }
    }
}

/// A translating engine translates: a loop asked for on one is run from
/// blocks, not by the interpreter under another name.
#[cfg(feature = "rsemu-jit")]
#[test]
fn a_translating_engine_runs_blocks() {
    use super::Engine;
    // aarch64: L: add x0, x0, x2; subs x2, x2, #1; b.ne L; svc #0
    let a64: Vec<u8> = [0x8B02_0000u32, 0xF100_0442, 0x54FF_FFC1, 0xD400_0001]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    for engine in [Engine::Jit, Engine::JitHost] {
        let mut mem = GuestMemory::new(0, 0x40_0000);
        mem.set_guest_arch(Arch::Aarch64).unwrap();
        mem.map(CODE, PAGE_SIZE, Prot::rx()).unwrap();
        mem.write_init(CODE, &a64).unwrap();
        let mut vcpu = super::RsemuVcpu::new(CODE, 0, engine);
        vcpu.set_reg(2, 10_000);
        assert_eq!(run(&mut vcpu, &mut mem), Exit::Syscall);
        let stats = vcpu.cpu.jit_stats().expect("a translating engine");
        assert!(stats.translated > 0, "{engine:?}: {stats:?}");
        assert!(stats.retired > 20_000, "{engine:?}: {stats:?}");
    }
}

/// The median of seven timings of `f`.
fn median(mut f: impl FnMut() -> Duration) -> Duration {
    let mut t: Vec<Duration> = (0..7).map(|_| f()).collect();
    t.sort();
    t[3]
}

/// Time `code` to its first syscall on each backend, `iters` loop trips,
/// and a loop of `syscalls` round trips through the host.
fn speed(arch: Arch, loops: &[(&str, Vec<u8>)], iters: u64, counter: usize, sys: &[u8]) {
    let b = crate::vcpu::interpreter(arch).unwrap();
    let label = format!("{} {}", arch.as_str(), b.name());
    speed_on(&label, |code| guest(&*b, code), loops, iters, counter, sys);
}

/// [`speed`] over the guests `make` builds, reported as `label`.
fn speed_on(
    label: &str,
    make: impl Fn(&[u8]) -> (GuestMemory, Box<dyn Vcpu>),
    loops: &[(&str, Vec<u8>)],
    iters: u64,
    counter: usize,
    sys: &[u8],
) {
    for (what, code) in loops {
        let t = median(|| {
            let (mut mem, mut vcpu) = make(code);
            vcpu.set_reg(counter, iters);
            let start = Instant::now();
            assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
            start.elapsed()
        });
        #[allow(clippy::cast_precision_loss)] // a report
        let per = t.as_secs_f64() * 1e9 / iters as f64;
        println!(
            "{label}: {what}: {:.1} ms for {iters} trips ({per:.1} ns/trip)",
            t.as_secs_f64() * 1e3
        );
    }
    let n = 200_000u32;
    let t = median(|| {
        let (mut mem, mut vcpu) = make(sys);
        let start = Instant::now();
        for _ in 0..n {
            assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
            vcpu.set_syscall_ret(0);
        }
        start.elapsed()
    });
    println!(
        "{label}: syscall loop: {:.1} ms for {n} ({:.0} ns/syscall)",
        t.as_secs_f64() * 1e3,
        t.as_secs_f64() * 1e9 / f64::from(n)
    );
}

#[test]
#[ignore = "a report: run with --release --ignored --nocapture"]
fn speed_x86() {
    let loops = [
        // L: add rax, rcx; xor rax, 0x55; dec rcx; jnz L; syscall
        ("alu loop", hex("48 01 C8 48 83 F0 55 48 FF C9 75 F4 0F 05")),
        // L: add [rsp-8], rcx; dec rcx; jnz L; syscall
        ("memory loop", hex("48 01 4C 24 F8 48 FF C9 75 F7 0F 05")),
    ];
    // L: mov eax, 39; syscall; jmp L
    speed(
        Arch::X86_64,
        &loops,
        20_000_000,
        1,
        &hex("B8 27 00 00 00 0F 05 EB F7"),
    );
}

#[test]
#[ignore = "a report: run with --release --ignored --nocapture"]
fn speed_aarch64() {
    let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let loops = [
        // L: add x0, x0, x2; eor x0, x0, #0x55… (0x5555…); subs x2, x2, #1;
        // b.ne L; svc #0
        (
            "alu loop",
            words(&[
                0x8B02_0000,
                0xD201_F000,
                0xF100_0442,
                0x54FF_FFA1,
                0xD400_0001,
            ]),
        ),
        // L: ldr x3, [sp, #-8]… (sp-relative: ldur); add x3, x3, x2; stur
        // x3, [sp, #-8]; subs x2, x2, #1; b.ne L; svc #0
        (
            "memory loop",
            words(&[
                0xF85F_83E3,
                0x8B02_0063,
                0xF81F_83E3,
                0xF100_0442,
                0x54FF_FF81,
                0xD400_0001,
            ]),
        ),
    ];
    // L: movz x8, #172; svc #0; b L
    speed(
        Arch::Aarch64,
        &loops,
        20_000_000,
        2,
        &words(&[0xD280_1588, 0xD400_0001, 0x17FF_FFFE]),
    );
}

/// A 32-bit ARM program on the A-profile core: the path an armhf userland
/// runs on, with its own memory window and exclusive monitor.
#[test]
#[ignore = "a report: run with --release --ignored --nocapture"]
fn speed_aarch32() {
    let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let halves = |h: &[u16]| h.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>();
    let b = crate::vcpu::interpreter(Arch::Aarch64).unwrap();
    // The program at `CODE` in ARM state, or in Thumb state from `CODE + 1`.
    let make = |thumb: bool| {
        let b = &b;
        move |code: &[u8]| {
            let (mem, mut vcpu) = guest(&**b, code);
            vcpu.reset(CODE + u64::from(thumb), STACK - 64);
            assert!(vcpu.set_aarch32(true));
            (mem, vcpu)
        }
    };
    let arm = [
        // L: add r0, r0, r2; eor r0, r0, #0x55; subs r2, r2, #1; bne L; svc #0
        (
            "alu loop",
            words(&[
                0xE080_0002,
                0xE220_0055,
                0xE252_2001,
                0x1AFF_FFFB,
                0xEF00_0000,
            ]),
        ),
        // L: ldr r3, [sp, #-8]; add r3, r3, r2; str r3, [sp, #-8];
        // subs r2, r2, #1; bne L; svc #0
        (
            "memory loop",
            words(&[
                0xE51D_3008,
                0xE083_3002,
                0xE50D_3008,
                0xE252_2001,
                0x1AFF_FFFA,
                0xEF00_0000,
            ]),
        ),
    ];
    // L: mov r7, #20; svc #0; b L
    speed_on(
        "aarch32 rsemu (ARM)",
        make(false),
        &arm,
        20_000_000,
        2,
        &words(&[0xE3A0_7014, 0xEF00_0000, 0xEAFF_FFFC]),
    );
    let thumb = [
        // L: adds r0, r0, r2; eors r0, r1; subs r2, #1; bne L; svc #0
        (
            "alu loop",
            halves(&[0x1880, 0x4048, 0x3A01, 0xD1FB, 0xDF00]),
        ),
        // L: ldr r3, [sp, #0]; adds r3, r3, r2; str r3, [sp, #0];
        // subs r2, #1; bne L; svc #0
        (
            "memory loop",
            halves(&[0x9B00, 0x189B, 0x9300, 0x3A01, 0xD1FA, 0xDF00]),
        ),
    ];
    // L: movs r7, #20; svc #0; b L
    speed_on(
        "aarch32 rsemu (Thumb)",
        make(true),
        &thumb,
        20_000_000,
        2,
        &halves(&[0x2714, 0xDF00, 0xE7FC]),
    );
}
