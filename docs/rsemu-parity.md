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
| x86-64, i386 | x86-64-v3 (rsemu's largest preset), with `RDTSCP`, `RDRAND` and FSGSBASE: a program reads and writes its FS and GS bases itself (below) | a time-stamp counter the cores share: each core's `RDTSC` counts its own work, so no vDSO or commpage clock reads it |
| AArch64 | `Config::max()`, pointer authentication included (FEAT_PAuth with QARMA5, FEAT_PAuth2, FEAT_FPAC, FEAT_FPACCOMBINE): a Linux program is told of `paca` and `pacg` and has keys, a Darwin arm64e task its own. `DC ZVA` zeroes 64-byte blocks, as `DCZID_EL0` says | FEAT_LSE: the core has all of it but the `CASP` family, so a Linux guest is told of none (below) |
| AArch32 | Cortex-A53 in AArch32 state with Advanced SIMD (`Config::CORTEX_A53_A32_SIMD`): ARMv8 A32 and T32, NEON, VFPv4, integer divide, `lda`/`stl`/`ldaex`/`stlex`, ARMv8 scalar FP | the Cryptographic Extension, CRC32, half-precision arithmetic, LPAE (rsemu has none of them) |

**FEAT_LSE is not told** to Linux guests on the AArch64 core. Its
`ID_AA64ISAR0_EL1.Atomic` says 2, and `LDADD`, `SWP`, `CAS` and the rest
run, but `CASP`, `CASPA`, `CASPL` and `CASPAL` are undefined (rsemu-cpu-arm
0.4.17): libatomic's 16-byte compare-and-swap picks `caspal` when
`AT_HWCAP` says `atomics`, and took `SIGILL`. So the backend asks the
core's own decoder for `CASP` (`lse_is_whole`, `src/vcpu/rsemu/mod.rs`)
and, while it has none, clears `Atomic` in what a guest is told: no
`atomics` in `AT_HWCAP` or `/proc/cpuinfo`, 0 in the `ID_AA64ISAR0_EL1` an
EL0 `mrs` reads. Programs then use load-exclusive loops, which the core
has; the other LSE instructions still run for one that uses them without
asking. The portable CPU model (`NIXVM_CPU=baseline`) has no LSE either,
for the same reason: a snapshot of a guest told of it (an HVF guest's, or
one from a nixvm that said so) is refused on rsemu by name
(`ID_AA64ISAR0_EL1.Atomic = 2 (have 0)`) and restores on HVF. The day the
core decodes `CASP` the backend tells of LSE again by itself, and a test
says so (`a_core_without_casp_is_not_told_of_as_one_with_lse`). Darwin is
another matter: `hw.optional.arm.FEAT_LSE` stays 1, since Apple's
libraries use `casp` without asking and no arm64 Mac lacks it
(docs/darwin.md).

**`DC ZVA`** is the core's since rsemu-cpu-arm 0.4.17, allowed at EL0 by
`SCTLR_EL1.DZE` as Linux and XNU allow it. `DCZID_EL0` reads 4: 64-byte
blocks, the size Darwin's `hw.cachelinesize` and commpage say and Apple's
`bzero` assumes without asking. A block on a page that can't be written
faults at the block's address, like any store
(`dc_zva_zeroes_the_block_dczid_names`).

**x86-64 segment bases** are the program's own where it is told of
FSGSBASE, as on Linux since 5.9 (`arch/x86/kernel/process_64.c`,
`Documentation/arch/x86/x86_64/fsgs.rst`): `rdfsbase`, `rdgsbase`,
`wrfsbase` and `wrgsbase` run at user level with `CR4.FSGSBASE` set, on
rsemu's core always and on KVM where the host's CPU has them (not on the
portable model, whose `CPUID` lacks the bit: there they are `SIGILL`). A
program is told by `HWCAP2_FSGSBASE` in `AT_HWCAP2` and `fsgsbase` in
`/proc/cpuinfo`, both from the same `CPUID` bit the backend reports
(`CpuFeatures::x86_hwcaps`). The kernel keeps no copy of the bases: what
`arch_prctl(ARCH_GET_FS)` and `ARCH_GET_GS` answer, what a tracer reads as
`fs_base` and `gs_base`, what a snapshot and a core file record, is what
the CPU has (`Vcpu::fs_base`, `Vcpu::gs_base`; KVM returns the special
registers at every exit). A task's vCPU is its own, so a context switch
saves nothing; `fork` and `clone` copy the vCPU, bases included
(`CLONE_SETTLS` then sets the child's FS); a signal handler runs with them
and leaves what it wrote; `execve` zeroes them. A base the kernel is asked
to set must be a user address (`EPERM` from `arch_prctl` and from `clone`,
`EIO` from a tracer's write), and one the program writes only canonical. A
tracer's `fs_base` or `gs_base` stands with the selector the register
has, as after Linux's `x86_fsgsbase_load`. A snapshot records the FS base
next to the GS base (`CpuImage::fs_base`) and a restore loads the selectors
first, then the bases; an older snapshot, which has no such field, restores
as before (64-bit code's FS base with a null selector). An older nixvm
reads the same base from the task record, but on KVM runs the guest
without `CR4.FSGSBASE`: restore a guest that was told of the instructions
with this version or later. `tests/guest/fsgsbase.c` checks all of it in
the x86-64 conformance set on both backends and on the portable model
(and passes on x86-64 Linux, with the feature or without),
`tests/guest/snap_fsgs.c` the snapshot.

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

**Linux guests** have it as on an arm64 kernel
(`arch/arm64/kernel/pointer_auth.c`; `src/kernel/pauth.rs`). A 64-bit
program told of it (`HWCAP_PACA`, `HWCAP_PACG` in `AT_HWCAP`; `paca pacg`
in `/proc/cpuinfo`; `APA` and `GPA` in the `ID_AA64ISAR1_EL1` it reads)
starts with five random keys, all four address keys enabled; `fork` and
`clone` copy them, `execve` makes new ones. The top byte of every user
address is a tag (`TBI0`), so a pointer's code is bits 54 to 48
(`PauthKeys::code_tags`; a Darwin task's instruction pointers use the top
byte too). `prctl` has `PR_PAC_RESET_KEYS`, `PR_PAC_SET_ENABLED_KEYS` and
`PR_PAC_GET_ENABLED_KEYS`; ptrace the regsets `NT_ARM_PAC_MASK`,
`NT_ARM_PAC_ENABLED_KEYS`, `NT_ARM_PACA_KEYS` and `NT_ARM_PACG_KEYS`; a
failed authentication is `SIGILL` with `ILL_ILLOPN` at the instruction. A
snapshot carries a task's keys and the ones it turned off
(`CpuImage::pauth`), and a core file says where a pointer's code is
(`NT_ARM_PAC_MASK`), which a debugger unwinds signed return addresses
with. A program not told of it has no keys and its `PAC*`/`AUT*`
instructions leave pointers alone: a 32-bit one, one on the portable CPU
(`NIXVM_CPU=baseline`), and every Linux guest on HVF, whose CPU signs with
Apple's algorithm and whose guests nixvm tells of none. A snapshot of a
guest told of it restores only where the CPU has the same
(`ID_AA64ISAR1_EL1.APA`, `GPA`), and a task with keys only on a backend
that takes them, forced or not. `tests/guest/pauth.c` checks all of it in
the aarch64 conformance set (and passes on arm64 Linux, with the feature or
without), `tests/guest/snap_pauth.c` the snapshot.

Signing costs: each `PACIASP`/`AUTIASP` pair is two QARMA5 computations
in the core, about half a microsecond together on the machine this was
measured on. A program that does nothing but call (a recursive Fibonacci
built with `-mbranch-protection=pac-ret`) runs 2.3 times slower with keys
than without. A userland whose packages are all built so pays some part
of that on every call: Debian 13's (`perl`, `dpkg`, `apt-get`, `ls -lR`
from the arm64 image) took about a quarter longer with keys than told of
the portable CPU. `NIXVM_CPU=baseline` runs a guest without; Alpine's
programs sign nothing and run as before.

What a real macOS userland still wants of the core (rsemu-cpu-arm 0.4.17),
found running a Mac's own on it:

- **`CASP`, `CASPA`, `CASPL`, `CASPAL`** (`0 sz 001000 0 L 1 Rs o0 11111 Rn
  Rt`: mask `0xBFA07C00`, value `0x08207C00`) are undefined, while
  `ID_AA64ISAR0_EL1.Atomic` says FEAT_LSE. libpthread's read/write locks
  and libdispatch use the 64-bit pair form (`casp x0, x1, x2, x3, [x27]`,
  `0x48207F62`; `casp x24, x25, x0, x1, [x22]`, `0x48387EC0`): `sw_vers`,
  `plutil`, `mount`, `tar` and the `xcrun` shims stop at the first, `date`,
  `ls -l` and `zsh` at the second.

`DC ZVA`, which stopped `perl`, `gzip`, `du` and `unzip` in libplatform's
`bzero`, is there since 0.4.17: they run.

### Speed

rsemu interprets every instruction. `cargo test --release --lib
rsemu::parity::speed -- --ignored --nocapture` reports about 15 ns per
ARM or Thumb instruction, 25 ns per AArch64 instruction and 20 ns per x86
instruction on a 2025 desktop CPU, and 180 to 210 ns per system call
round trip. In a profile of an armv7 guest hashing a file, all of the
guest's time is inside the core (`Exec::step` and its run loop); nixvm's
adapter no longer appears.

rsemu-core 0.2.11, rsemu-cpu-arm 0.4.17 and rsemu-cpu-x86 0.4.8 measure the
same as the releases before them, run back to back on one (busy) machine:
64 ns a trip of the ARM loop, 59 of the Thumb one, 102 of the AArch64 one
and 98 of the x86 one (four instructions each), 85 to 130 ns a trip of the
loops that load and store, 170 to 210 ns a system call. An Alpine
`linux/arm/v7` guest takes 10.5 to 11.5 s to `sha256sum` a 9.3 MB file and
13.5 to 14.5 s to `gzip -dc` it, with either set of releases (nixvm issue
#39).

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
| A64 `DC ZVA` | in arm 0.4.17 (`SCTLR_EL1.DZE`, `DCZID_EL0` = 4) |

### Known gaps (x86 0.4.8, arm 0.4.17, core 0.2.11)

| Area | What differs |
| --- | --- |
| A64 `CASP` | `CASP`, `CASPA`, `CASPL`, `CASPAL` (value `0x08207C00` under mask `0xBFA07C00`; `0x48207F62`, `casp x0, x1, x2, x3, [x27]`; `0x4868FC02`, `caspal x8, x9, x2, x3, [x0]`) are undefined though `Features::lse` and `Config::id_aa64isar0()` say `Atomic` = 2. nixvm tells Linux guests of no LSE meanwhile; a Mac's own libraries need the instruction. |
| x86 time-stamp counter | `RDTSC`, `RDTSCP` and `IA32_TSC` read the core's own count of the work it has done (`X86::set_cycles` is the only handle): the cores of one VM disagree and none follows the guest's clock, so the Linux vDSO's and Darwin's commpage clocks can't read it (the commpage's is `clock=coarse` on rsemu, `clock=tsc` on KVM). A counter the embedder supplies, or one base shared by a VM's cores with a rate, would lift it. |
| Misaligned SSE operands | A legacy SSE instruction with a misaligned 16-byte memory operand raises `#GP` on a CPU; rsemu only checks the aligned moves (`0F 54 95 69 00 00 00`, `ANDPS xmm2, [rbp+0x69]`, runs). Rosetta doesn't check either, so only the native oracle shows it. |
| Undefined x86 results | 16-bit `BSWAP` (`66 0F C8+r`: CPUs and Rosetta clear the low word, rsemu swaps the low 32 bits) and `SHRD` with a count above the operand width. |
| AArch32 extensions | No Cryptographic Extension (`aese`, `sha256h`, `vmull.p64`...), CRC32 (`crc32b`...) or half-precision arithmetic in the A-profile core; `AT_HWCAP2` is zero for 32-bit ARM programs. |
| AArch32 physical addresses | 32 bits, no LPAE: a pool above 4 GiB needs the high window, where a store-exclusive is not a compare-exchange. |
| Host-side `CLREX` | Neither ARM core lets the embedder clear the exclusive reservation; nixvm vetoes through the global-monitor seam instead. |
| A-profile translation | The optional translating engine covers ARM and Thumb-1 integer blocks; armhf userlands are Thumb-2 and run on the interpreter. |
