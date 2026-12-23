# Software CPUs in nixvm

Every build uses [rsemu](https://github.com/rsemu/rsemu) for software
execution. This includes the CLI, embedded VMs, WebAssembly and builds
with `--no-default-features`.

| Guest | Software core | Native acceleration |
| --- | --- | --- |
| x86-64 and i386 compatibility mode | `rsemu-cpu-x86` | KVM on Linux x86-64 |
| AArch64 | `rsemu-cpu-arm` A64 | Hypervisor.framework on macOS arm64 |
| ARMv7 and ARMv6 programs in an AArch64 guest | `rsemu-cpu-arm` A-profile | None |

The VM picks one backend at startup. It prefers hardware when available
for the guest architecture. An initial 32-bit ARM program selects rsemu
automatically. For a mixed ARM workload that starts with a 64-bit program,
use `--interp`, `NIXVM_INTERP=1` or `SandboxBuilder::prefer_interp`.

The old `NIXVM_INTERP=nixvm` and `NIXVM_INTERP=rsemu` settings both force
software execution. The Cargo features `interp` and `rsemu` remain accepted
for existing manifests. The runtime backend name is now `rsemu` on every
software path. Existing Rust constructor names resolve to the same backend.

## Responsibilities

The CPU crates decode and execute instructions, maintain architectural
state and exit to nixvm for system calls and exceptions. nixvm supplies
the guest ABI, memory mappings, scheduling, signal delivery, debugger
interfaces and [snapshots](snapshot.md). It derives guest capabilities
from the configured cores. Snapshot compatibility depends on the features
the guest could have seen, including when migrating from older builds.

All three cores use `rsemu-core`'s host-backed RAM store over the same
physical pool used for live handoff, and their MMUs walk the guest page
tables directly. The AArch64 and x86 cores see the pool in a 48-bit
physical address space. The A-profile core's physical addresses are 32
bits wide, so every AArch32 vCPU of a VM shares one 32-bit space: pool
offsets below 3.75 GiB are RAM at the same address, and frames above that
are reached through a 256 MiB window of device pages assigned on demand
(`src/vcpu/rsemu/aarch32.rs`).

`LDREX`/`STREX` are the core's own: cores that share a space share its
exclusive monitor, and a store-exclusive to RAM is a compare-exchange made
under the same guard as other cores' plain stores. nixvm adds one flag per
core, so that entering the kernel clears the reservation as an exception
return does on Linux (the core has no host-side `CLREX`). In the high
window a store-exclusive is a device write: serialized against other
store-exclusives and broken by other cores' stores, without the
compare-exchange.

### Guest CPU models

| Guest | Model | Not offered |
| --- | --- | --- |
| x86-64, i386 | x86-64-v3 (rsemu's largest preset) | direct FS and GS base writes (`FSGSBASE`): nixvm's kernel tracks the bases through `arch_prctl` only |
| AArch64 | `Config::max()` | pointer authentication is in the core (FEAT_PAuth with QARMA5, FEAT_PAuth2, FEAT_FPAC, FEAT_FPACCOMBINE) and Darwin arm64e tasks run on it, but Linux guests are not told of it: nixvm's Linux personality gives a process no keys. The core lacks `CASP` (though it has the rest of FEAT_LSE) and, in the version nixvm builds with, `DC ZVA` (`DCZID_EL0` says so, which Linux's libc asks and Darwin's doesn't) |
| AArch32 | Cortex-A53 in AArch32 state with Advanced SIMD (`Config::CORTEX_A53_A32_SIMD`): ARMv8 A32 and T32, NEON, VFPv4, integer divide, `lda`/`stl`/`ldaex`/`stlex`, ARMv8 scalar FP | the Cryptographic Extension, CRC32, half-precision arithmetic, LPAE (rsemu has none of them) |

An rsemu AArch64 vCPU signs and authenticates pointers once a task is
given keys (`Vcpu::set_pauth`), and the backend says so
(`Backend::pauth`): Darwin arm64e programs run on it on any host
(docs/darwin.md, "Pointer authentication on rsemu"). What the kernel signs
for such a task — a shared cache's pointers — is signed with the core's
own algorithm, QARMA5, through the crate's primitive
(`vcpu::rsemu::pac_sign`, which `vcpu::pac_sign` calls for
`PacCpu::Rsemu`), never with the host's: on a Mac the hypervisor's tasks
get Apple's algorithm and the software CPU's get QARMA5, side by side. A
failed authentication is the core's PAC Fail exception (FEAT_FPAC),
`Exit::PacFail`.

What a real macOS userland still wants of the core (rsemu-cpu-arm 0.4.16),
found running a Mac's own on it:

- **`CASP`, `CASPA`, `CASPL`, `CASPAL`** (`0 sz 001000 0 L 1 Rs o0 11111 Rn
  Rt`: mask `0xBFA07C00`, value `0x08207C00`) are undefined, while
  `ID_AA64ISAR0_EL1.Atomic` says FEAT_LSE. libpthread's read/write locks
  and libdispatch use the 64-bit pair form (`casp x0, x1, x2, x3, [x27]`,
  `0x48207F62`).
- **`DC ZVA`** (`sys #3, C7, C4, #1, Xt`: `0xD50B7420 | Rt`) is undefined
  and `DCZID_EL0` reads `0x10` (prohibited). Linux's libc asks the
  register; Darwin's `bzero` doesn't (Apple's cores all zero 64-byte
  blocks). rsemu-cpu-arm 0.4.17 implements it behind `SCTLR_EL1.DZE`,
  which nixvm's `SCTLR_EL1` for EL0 would then have to set.

### Speed

rsemu interprets every instruction. `cargo test --release --lib
rsemu::parity::speed -- --ignored --nocapture` reports about 15 ns per
ARM or Thumb instruction, 25 ns per AArch64 instruction and 20 ns per x86
instruction on a 2025 desktop CPU, and 180 to 210 ns per system call
round trip. In a profile of an armv7 guest hashing a file, all of the
guest's time is inside the core (`Exec::step` and its run loop); nixvm's
adapter no longer appears.

## Validation

Run the CPU and guest tests with the default build.

```sh
cargo test --lib vcpu::
cargo test --test guest_conformance
cargo test --test snapshot --test snapshot_cli
cargo test --no-default-features --lib vcpu::
```

The x86 and AArch64 differential tests compare instructions with Rosetta
and native Apple silicon respectively. The AArch64 test has no known
differences left. The x86 test counts its known differences separately;
set `NIXVM_DIFF_STRICT=1` to fail on those too. On Linux x86-64,
`NIXVM_X86_DIFF_ORACLE=native` selects native execution: what the host's
CPU has beyond the x86-64-v3 model (SSE4a, an `XCR0` with AVX-512) is
skipped, and implementation-defined results can differ.

```sh
NIXVM_DIFF_STRICT=1 cargo test --test aarch64_diff --test x86_diff --no-fail-fast -- --nocapture
NIXVM_X86_DIFF_ORACLE=native cargo test --test x86_diff -- --nocapture
cargo test --release --lib rsemu::parity::speed -- --ignored --nocapture
```

### Upstream reports

| Area | Status |
| --- | --- |
| 32-bit AAA and AAS carry and borrow | [#260](https://github.com/rsemu/rsemu/issues/260) fixed in x86 0.4.5. The full compatibility guest runs in CI. |
| Invalid x86 LOCK and SIMD prefixes | [#261](https://github.com/rsemu/rsemu/issues/261) fixed in x86 0.4.7 |
| ARM SIMD and FP16 instructions that trap | [#262](https://github.com/rsemu/rsemu/issues/262) fixed in arm 0.4.16 |
| ARM input denormal flag | [#263](https://github.com/rsemu/rsemu/issues/263) fixed in arm 0.4.16 |
| x87 rounding flag | [#266](https://github.com/rsemu/rsemu/issues/266): `C1` fixed in x86 0.4.7. `FRSTOR` still keeps the control word's reserved bits (`40 DD 23` loads `39F5`, a CPU `1975`). |

### Known gaps (x86 0.4.7, arm 0.4.16, core 0.2.10)

| Area | What differs |
| --- | --- |
| Misaligned SSE operands | A legacy SSE instruction with a misaligned 16-byte memory operand raises `#GP` on a CPU; rsemu only checks the aligned moves (`0F 54 95 69 00 00 00`, `ANDPS xmm2, [rbp+0x69]`, runs). Rosetta doesn't check either, so only the native oracle shows it. |
| Undefined x86 results | 16-bit `BSWAP` (`66 0F C8+r`: CPUs and Rosetta clear the low word, rsemu swaps the low 32 bits) and `SHRD` with a count above the operand width. |
| AArch32 extensions | No Cryptographic Extension (`aese`, `sha256h`, `vmull.p64`...), CRC32 (`crc32b`...) or half-precision arithmetic in the A-profile core; `AT_HWCAP2` is zero for 32-bit ARM programs. |
| AArch32 physical addresses | 32 bits, no LPAE: a pool above 4 GiB needs the high window, where a store-exclusive is not a compare-exchange. |
| Host-side `CLREX` | Neither ARM core lets the embedder clear the exclusive reservation; nixvm vetoes through the global-monitor seam instead. |
| A-profile translation | The optional translating engine covers ARM and Thumb-1 integer blocks; armhf userlands are Thumb-2 and run on the interpreter. |
