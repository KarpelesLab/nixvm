# rsemu parity: what still keeps nixvm's own interpreters

nixvm is to stop emulating CPUs: rsemu's cores are to replace
`src/vcpu/interp*` (aarch64) and `src/vcpu/interp_x86*` (x86-64, i386).
This is where that stands with **rsemu 0.0.33**, measured on an x86-64
Linux host (December 2026). Reproduce the instruction and speed tables
with

```text
cargo test --release --lib --features rsemu rsemu::parity -- --ignored --nocapture --test-threads 1
```

(`src/vcpu/rsemu/parity.rs`: one representative encoding per extension, run
on both CPUs of an architecture from the same seeded registers, and the
loops below).

## What runs on rsemu now

| Guest | rsemu core | Selected by | Conformance (`tests/guest_conformance.rs`) |
| --- | --- | --- | --- |
| aarch64 | `a64` (Neoverse-N1 MIDR; FP, AdvSIMD, CRC32, LSE) | `NIXVM_INTERP=rsemu` | 46/46 (measured when it landed) |
| 32-bit ARM in an aarch64 task | A-profile Cortex-A9 (ARMv7-A, VFPv3-D32) | automatic for an `EM_ARM` PID 1, or `NIXVM_INTERP=rsemu` | `programs_pass_as_32_bit_arm` |
| x86-64 | x86, x86-64-v3 (`Features::X86_64_V3`) | `NIXVM_INTERP=rsemu` | 45/47 (`programs_pass_on_rsemu_x86`; 2 skipped, below) |
| i386 in an x86-64 task | the same x86 core, compatibility mode | as x86-64 | 2/3 (1 skipped, below) |

The x86 vcpu (`src/vcpu/rsemu/x86.rs`) runs the core in long mode at CPL 3
over the process's own x86-64 page tables in nixvm's pool (the bridge the
AArch64 core uses, `CR3` = the PML4), with the GDT, IDT, TSS and LDT of the
control block KVM uses, so compatibility mode, `set_thread_area` TLS
entries (per-host-thread private GDTs, as on KVM), `modify_ldt` and far
transfers are the core's own segment loads. `syscall`, `int $0x80` and
`sysenter` (the 32-bit vDSO's fast entry) exit; `#PF` is an
`Exit::MemFault`; the other exceptions are what the KVM backend reports.
Signal frames carry the standard XSAVE image (x87, SSE, AVX). `CPUID`,
`AT_HWCAP` and `/proc/cpuinfo` all describe the core's own feature set
(`CpuFeatures::x86`, now also for the interpreter, whose cpuinfo used to
claim `aes`/`pclmulqdq` it doesn't execute). Fork, `execve`, kicks and the
preemption quantum work as on the aarch64 path; SMP runs (like the
interpreter) with the address space locked for the run.

Whole userlands (release build, `NIXVM_INTERP=rsemu`):

| Run | Result |
| --- | --- |
| `nixvm run --image alpine:3.22@sha256:4934… --arch x86_64 -- sh -c 'echo hi; ls /; apk --version; sha256sum /bin/busybox'` | output byte-identical to KVM's and the interpreter's |
| `nixvm convert in.png out.jpg` (AzusaOS ImageMagick) | `out.jpg` byte-identical to KVM's |
| `nixvm ffprobe -- -version` (AzusaOS FFmpeg) | output byte-identical to KVM's |
| the Alpine command with `--arch aarch64` | output byte-identical to the interpreter's |

## (a) Instructions and features nixvm's interpreters have and rsemu's cores lack

### aarch64 (`interp` vs rsemu `a64`)

Every one of these is advertised by nixvm's interpreter (`CpuFeatures::INTERP`)
and executes there; rsemu's `a64::Features` has only `fp`, `advsimd`,
`crc32` and `lse`, and each probe below is `UNDEFINED` (`SIGILL`) on it.
The rsemu backend already narrows the guest's hwcaps/ID registers to what the
core has, so a program that asks first gets the slow path instead of a crash.

| Feature (hwcap) | Probe | nixvm | rsemu |
| --- | --- | --- | --- |
| CRC32, LSE (`atomics`) | `crc32b`, `casal` | ok | ok, same results |
| **Long/saturating multiply by element** (base ARMv8.0 AdvSIMD, no hwcap) | `umlal`, `umlsl`, `smlal`, `smlsl`, `umull`, `smull`, `sqdmlal`, `sqdmull`, `sqdmulh`, `sqrdmulh` (`.h[i]`) | ok | **UNDEFINED** |
| (same group, control) | `mul`, `mla`, `fmla` by element; `umlal` vector | ok | ok, same results |
| AES, PMULL | `aese`, `pmull .1q` | ok | UNDEFINED |
| SHA1, SHA2, SHA512, SHA3 | `sha1h`, `sha256h`, `sha512h`, `eor3` | ok | UNDEFINED |
| ASIMDRDM | `sqrdmlah` | ok | UNDEFINED |
| ASIMDDP, ASIMDFHM | `sdot`, `fmlal` | ok | UNDEFINED |
| FPHP, ASIMDHP | `fadd h`, `fadd .8h` | ok | UNDEFINED |
| JSCVT, FCMA | `fjcvtzs`, `fcmla` | ok | UNDEFINED |
| LRCPC, ILRCPC | `ldapr`, `ldapur` | ok | UNDEFINED |
| FRINT, FLAGM, FLAGM2, SB | `frint32z`, `cfinv`, `axflag`, `sb` | ok | UNDEFINED |
| DCPOP | `dc cvap` | ok | UNDEFINED |
| BF16, I8MM | `bfdot`, `smmla` | ok | UNDEFINED |
| USCAT (LSE2), DIT, DCPODP | (ID fields only) | advertised | not advertised |
| RNG | `mrs rndr` | absent | absent |

The by-element gap is the serious one: it is the baseline instruction set,
which no hwcap guards, so compiled code (codecs, `-O3` vectorised integer
loops) uses it unconditionally. The rest is Armv8.1–8.6, which a
distribution baseline doesn't assume.

### x86-64 (`interp_x86` vs rsemu `x86`, x86-64-v3)

Both are x86-64-v3 (SSE3–SSE4.2, POPCNT, CX16, LAHF, AVX, AVX2, FMA, F16C,
BMI1/2, LZCNT, MOVBE, XSAVE), and every v3 probe gave identical results
(registers, flags, vector state). Neither has AES-NI, PCLMULQDQ, SHA, ADX,
RDSEED, RDPID, GFNI, VAES, VPCLMULQDQ, AVX-512 or FSGSBASE. The differences:

| Instruction | nixvm | rsemu | Notes |
| --- | --- | --- | --- |
| `RDRAND` | ok (advertised) | `#UD` | rsemu doesn't advertise it either |
| `RDTSCP` | ok (advertised) | `#UD` | glibc/musl don't need it; some runtimes do |
| `CLFLUSH`, `CLFLUSHOPT` | ok | `#UD` | rsemu doesn't set `CPUID.1:EDX.CLFSH`, and its leaf 1 `EBX` (line size) is 0 |
| `66 0F AE /6` (`CLWB`) | `#UD` | **executes `XSAVEOPT`** (writes 512+ bytes at the operand) | rsemu ignores the `66` prefix: a decode bug |
| `LZCNT`, `TZCNT`, `ANDN` | `PF` clear | `PF` from the result | an architecturally undefined flag; nixvm's follows its hardware diff test |
| `FSIN` (x87) | — | — | same result; the saved last-instruction pointer and opcode (`FIP`/`FOP` in `FXSAVE`) differ |
| `DAA`/`DAS` with `AF` set, `AL` in `0x9a..=0x9f` | x86-64 behaviour | **8088 behaviour** (threshold `0x9f`) | `compat32_insn` fails 162 BCD vectors; rsemu applies the 8088 corpus's rule to every variant |
| `RDTSC` | a counter that ticks per read | the core's cycle count | no TSC frequency, so the vDSO can't calibrate and `clock_gettime` makes the syscall |

And mechanisms, not instructions:

| Mechanism | nixvm interpreter / KVM | rsemu 0.0.33 | Effect |
| --- | --- | --- | --- |
| Debug registers DR0–DR7 (ptrace hardware breakpoints and watchpoints) | fire | store, never fire (host *execution* breakpoints exist; no data watchpoints) | `ptrace_regs`, `ptrace_regs32` skipped; `PTRACE_POKEUSER` of DR7 refused |
| The `TF` single-step `#DB` | exits | not an exit: delivered through the guest's IDT | worked around (below) |
| `SYSCALL`'s `RCX`/`R11` writes | made | skipped by the host exit | worked around (below) |

## (b) Speed

Release build, this host, the median of seven runs: a loop on registers
(4 instructions a trip), one through memory (3–5 instructions, a stack
load/store), and 200 000 syscalls each answered by the host (the vcpu's
exit/entry cost only, no kernel work).

| | nixvm aarch64 | rsemu aarch64 | nixvm x86-64 | rsemu x86-64 |
| --- | --- | --- | --- | --- |
| ALU loop, ns/trip | 34.8 | 122.4 (3.5×) | 42.3 | 410.4 (9.7×) |
| memory loop, ns/trip | 62.6 | 169.2 (2.7×) | 72.6 | 359.6 (5.0×) |
| syscall round trip, ns | 62 | 211 (3.4×) | 89 | 459 (5.2×) |

Whole programs (release `nixvm`, wall clock, median of five; the Alpine
image above):

| | KVM | nixvm interpreter | rsemu |
| --- | --- | --- | --- |
| x86-64 `sh -c true` (boot, exec, exit) | 0.07 s | 0.09 s | 0.09 s |
| x86-64 `sha256sum /bin/busybox` ×10 | 0.20 s | 7.4 s | 67.8 s (9.2×) |
| x86-64 `nixvm convert in.png out.jpg` (one run) | 0.06 s | 0.74 s | 4.8 s (6.5×) |
| x86-64 `nixvm ffprobe -- -version` (one run) | 0.07 s | 0.80 s | 5.7 s (7.1×) |
| aarch64 `sha256sum /bin/busybox` ×10 | — | 3.3 s | 17.2 s (5.2×) |

Part of rsemu's cost is the bridge: the pool is an I/O region
(`MemOps`, a virtual call and a bounds-checked copy per access) because rsemu
can't place memory it didn't allocate in an address space; an externally
backed `RamStore` would give the cores their direct-store fast path. rsemu's
x86 lifter/JIT engines (`Engine::Jit`, `Engine::JitHost`; features
`cpu-x86-lift` + `jit`) were not tried here.

## (c) Emulation-like code nixvm carries in its rsemu backend

| Code | Where | What rsemu should offer instead |
| --- | --- | --- |
| A global exclusive monitor for AArch32 vcpus on different host threads (`LDREX`/`STREX` lost updates, stale marks, marks by PA) | `rsemu/exclusive.rs` | a `GlobalMonitor` that is atomic across host threads (check+store under one lock, a store counter) |
| A long-descriptor walk of arm64 tables for the A-profile core, and a 4 GiB PA window remapped onto the pool | `rsemu/aarch32.rs` (`Tables`) | AArch32 EL0 under an AArch64 EL1 regime (VMSAv8-64 tables, 48-bit PA) in the A-profile core, or the a64 core running AArch32 EL0 |
| EL0 `MRS` of ID registers trapped and answered | `rsemu/mod.rs` (`emulate_mrs`) | (stays: it is Linux's `HWCAP_CPUID` emulation, kernel work; the values already come from rsemu's `Config`) |
| `SYSCALL` writing `RCX` (return address) and `R11` (`RFLAGS`) | `rsemu/x86.rs` (`syscall_exit`) | an option for the `SYSCALL` host exit to keep those architectural writes |
| `TF` single-step `#DB` routed through nixvm's IDT to a `hlt`, the user state read back from the kernel stack | `rsemu/x86.rs` (`vectored`) | `#DB` traps (TF, and DR hits once they fire) as exits, like faults |
| XSAVE image (standard format) built from and parsed into `X87`/`Sse`, abridged tag word included | `rsemu/x86.rs` (`xsave_image`, `xrstor_image`) | public `xsave_area(rfbm)` / `xrstor_area(bytes)` — the core already implements `XSAVE`/`XRSTOR` |
| The guest's CPUID words recomputed from `Features` for `AT_HWCAP`/cpuinfo | `rsemu/x86.rs` (`features`) | a public `cpuid(leaf, subleaf)` query (the core's `cpuid` is private) |
| The pool as an I/O region | `rsemu/bridge.rs` | an externally backed RAM store (speed, above) |

## (d) What blocks deleting nixvm's interpreters

1. **aarch64 correctness**: the long/saturating multiply-by-element group is
   missing from base AdvSIMD (above): ordinary aarch64 binaries `SIGILL`.
2. **aarch64 features**: dropping the interpreter takes AES/PMULL/SHA*,
   dot product, FP16, RCPC, JSCVT/FCMA, BF16/I8MM … away from every aarch64
   guest without HVF (Linux hosts, the browser). Programs adapt (the hwcaps
   are honest), but crypto and codecs get much slower.
3. **x86**: debug registers that fire (ptrace hardware breakpoints and
   watchpoints; gdb's `watch`), DAA/DAS on x86-64 parts, `RDRAND`/`RDTSCP`,
   `CLFLUSH`, and the `66 0F AE /6` decode bug.
4. **Speed**: 3–10× slower per instruction than nixvm's interpreters
   (above). Where no hardware backend exists — x86-64 guests on macOS and
   Linux/arm64, aarch64 guests on Linux/x86-64, the browser — that is the
   whole guest.
5. **The seams in (c)**, which keep CPU emulation inside nixvm until rsemu
   offers them.
6. **The browser demo**: `src/wasm.rs` picks the interpreters by name
   (`select_backend`), and `src/vm.rs` goes through `vcpu::select_for`, which
   lands on them on wasm32. The `wasm,rsemu` build has the x86 core in, and
   nothing on the rsemu path reads a clock but `crate::clock` (rsemu's x86
   and ARM cores read none). With `select_backend` patched to return
   `RsemuBackend` (not committed), a `wasm-pack --target nodejs` build ran
   x86-64 conformance programs under node on rsemu (`sigshare`, `cpu_traps`,
   `async_signals`, `threads_mm` passed); the ones that sleep (`clocks`,
   `compat32`, `wine_abi`) panic in the kernel's `wait_for_timer`
   (`std::thread::sleep` is unsupported on wasm32), a limit of the kernel on
   wasm32 rather than of the CPU: `clocks` panics the same way on the
   interpreter. So the demo's boot path is a backend choice away, at the
   speed cost in (b).
7. **Tests and tools built on the interpreters**: `tests/x86_diff.rs` and
   `tests/aarch64_diff.rs` (hardware differential tests of nixvm's
   interpreters), `interp_x86::fpe_code` (used by the KVM backend and the rsemu
   one), and the default `CpuFeatures::INTERP` that KVM's guests are described
   with.
