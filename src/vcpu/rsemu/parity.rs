//! Parity probes between nixvm's own interpreters and rsemu's cores — the
//! evidence behind `docs/rsemu-parity.md`. Ignored by default (they report
//! rather than assert, and the timings want a release build):
//!
//! ```text
//! cargo test --release --lib --features rsemu rsemu::parity -- --ignored --nocapture
//! ```
//!
//! * `instructions_*`: one representative instruction of each extension,
//!   run on both CPUs of an architecture; what each makes of it.
//! * `speed_*`: a compute loop (registers only, and one through memory) and
//!   a syscall loop (each `syscall`/`svc` an exit the host answers), the
//!   median of seven runs on each CPU.

use std::time::{Duration, Instant};

use crate::abi::Arch;
use crate::vcpu::mem::{PAGE_SIZE, Prot};
use crate::vcpu::{Backend, Exit, GuestMemory, Vcpu};

const CODE: u64 = 0x1_0000;
const DATA: u64 = 0x2_0000;
const STACK: u64 = 0x3_0000;

/// The two CPUs of `arch`: nixvm's interpreter, rsemu's core.
fn backends(arch: Arch) -> [(&'static str, Box<dyn Backend>); 2] {
    let nixvm: Box<dyn Backend> = match arch {
        Arch::X86_64 => Box::new(crate::vcpu::interp_x86::X86Backend::new(arch).unwrap()),
        Arch::Aarch64 => Box::new(crate::vcpu::interp::InterpBackend::new(arch).unwrap()),
    };
    [
        ("nixvm", nixvm),
        ("rsemu", Box::new(super::RsemuBackend::new(arch).unwrap())),
    ]
}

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

/// The state an instruction left, to compare across CPUs: the general
/// registers, the condition flags and the vector/FP state.
fn state(vcpu: &dyn Vcpu, arch: Arch) -> (Vec<u64>, u64, Vec<u8>) {
    let gprs = if arch == Arch::X86_64 { 16 } else { 31 };
    // x86's arithmetic flags; arm64's NZCV.
    let flags = vcpu.rflags()
        & if arch == Arch::X86_64 {
            0x8d5
        } else {
            0xf000_0000
        };
    (
        (0..gprs).map(|i| vcpu.reg(i)).collect(),
        flags,
        vcpu.simd_state(),
    )
}

/// What `body`, followed by the syscall instruction `end`, does on each
/// backend of `arch`: "ok", "#UD", or the exit — and whether, where both
/// ran it, they left the same registers.
fn probe(arch: Arch, prologue: &[u8], cases: &[(&str, Vec<u8>)], end: &[u8]) {
    let backends = backends(arch);
    println!(
        "{:<26} {:>8} {:>8}  results",
        arch.as_str(),
        backends[0].0,
        backends[1].0
    );
    for (name, body) in cases {
        let code = [prologue, body, end].concat();
        let runs: Vec<(String, _)> = backends
            .iter()
            .map(|(_, b)| {
                let (mut mem, mut vcpu) = guest(&**b, &code);
                seed(&mut *vcpu, arch);
                let verdict = match run(&mut *vcpu, &mut mem) {
                    Exit::Syscall => "ok".into(),
                    Exit::IllegalInstruction { .. } => "#UD".into(),
                    Exit::ProtectionFault { .. } => "#GP".into(),
                    e => format!("{e:?}"),
                };
                (verdict, state(&*vcpu, arch))
            })
            .collect();
        let results = if runs[0].0 != "ok" || runs[1].0 != "ok" {
            ""
        } else if runs[0].1 == runs[1].1 {
            "same"
        } else {
            let (a, b) = (&runs[0].1, &runs[1].1);
            let regs: Vec<usize> = (0..a.0.len()).filter(|&i| a.0[i] != b.0[i]).collect();
            println!("    gprs {regs:?} flags {:#x}/{:#x}", a.1, b.1);
            if a.2 != b.2 {
                let at: Vec<usize> = (0..a.2.len().min(b.2.len()))
                    .filter(|&i| a.2[i] != b.2[i])
                    .collect();
                println!("    simd bytes differ at {:?}", &at[..at.len().min(16)]);
            }
            "DIFFER"
        };
        println!("{name:<26} {:>8} {:>8}  {results}", runs[0].0, runs[1].0);
    }
}

fn hex(s: &str) -> Vec<u8> {
    s.split_whitespace()
        .map(|b| u8::from_str_radix(b, 16).unwrap())
        .collect()
}

#[test]
#[ignore = "a report: run with --ignored --nocapture"]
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
        ("RDSEED", "0F C7 F8"),
        ("RDPID", "F3 0F C7 F8"),
        ("AES-NI aesenc", "66 0F 38 DC C1"),
        ("PCLMULQDQ", "66 0F 3A 44 C1 00"),
        ("SHA sha1rnds4", "0F 3A CC C1 00"),
        ("ADX adcx", "66 0F 38 F6 C1"),
        ("GFNI gf2p8mulb", "66 0F 38 CF C1"),
        ("VAES vaesenc ymm", "C4 E2 75 DC C2"),
        ("VPCLMULQDQ ymm", "C4 E3 75 44 C2 00"),
        ("AVX-512F vpaddd zmm", "62 F1 75 48 FE C2"),
        ("FSGSBASE rdfsbase", "F3 48 0F AE C0"),
        ("CLFLUSH", "0F AE 3C 24"),
        ("CLFLUSHOPT", "66 0F AE 3C 24"),
        ("CLWB", "66 0F AE 34 24"),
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
#[ignore = "a report: run with --ignored --nocapture"]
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
        ("RNG mrs rndr", 0xD53B_2400),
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

/// The median of seven timings of `f`.
fn median(mut f: impl FnMut() -> Duration) -> Duration {
    let mut t: Vec<Duration> = (0..7).map(|_| f()).collect();
    t.sort();
    t[3]
}

/// Time `code` to its first syscall on each backend, `iters` loop trips,
/// and a loop of `syscalls` round trips through the host.
fn speed(arch: Arch, loops: &[(&str, Vec<u8>)], iters: u64, counter: usize, sys: &[u8]) {
    for (name, b) in backends(arch) {
        for (what, code) in loops {
            let t = median(|| {
                let (mut mem, mut vcpu) = guest(&*b, code);
                vcpu.set_reg(counter, iters);
                let start = Instant::now();
                assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
                start.elapsed()
            });
            #[allow(clippy::cast_precision_loss)] // a report
            let per = t.as_secs_f64() * 1e9 / iters as f64;
            println!(
                "{} {name}: {what}: {:.1} ms for {iters} trips ({per:.1} ns/trip)",
                arch.as_str(),
                t.as_secs_f64() * 1e3
            );
        }
        let n = 200_000u32;
        let t = median(|| {
            let (mut mem, mut vcpu) = guest(&*b, sys);
            let start = Instant::now();
            for _ in 0..n {
                assert_eq!(run(&mut *vcpu, &mut mem), Exit::Syscall);
                vcpu.set_syscall_ret(0);
            }
            start.elapsed()
        });
        println!(
            "{} {name}: syscall loop: {:.1} ms for {n} ({:.0} ns/syscall)",
            arch.as_str(),
            t.as_secs_f64() * 1e3,
            t.as_secs_f64() * 1e9 / f64::from(n)
        );
    }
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
