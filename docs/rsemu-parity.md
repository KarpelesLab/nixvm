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
loops that load and store, 170 to 210 ns a system call.

#### 32-bit ARM userlands (nixvm issue #39)

An armhf userland (Debian's, Alpine's) is Thumb-2 code, and all of it runs
on the A-profile interpreter: at 53 million instructions a second for a
loop of loads, stores and adds, about 45 for OpenSSL's integer SHA-256 and
about 30 for its NEON one, on this host when it is quiet (instructions
counted by stepping, times from the guest runs).

What CPU-bound work takes an armv7 guest, in seconds: each case three
times on each build, the builds taking turns. The host was shared, at load
27 to 60 (at load 50 to 105 the same rows took about twice as long).
"Before" is nixvm at b28a180, "after" has what is nixvm's own fixed
(below), `NIXVM_JIT=1` is the `rsemu-jit` build on the translating engine,
and the last column is the x86-64 build of the same image on KVM.

| armv7 guest | before | after | `NIXVM_JIT=1` | amd64 on KVM |
| --- | --- | --- | --- | --- |
| Alpine: `true` | 0.06 to 0.08 | 0.06 to 0.09 | 0.07 to 0.08 | 0.10 to 0.12 |
| busybox `sha256sum`, 9.25 MB | 11.2 to 11.9 | 11.1 to 12.7 | 12.2 to 14.1 | 0.14 to 0.16 |
| busybox `gzip -dc`, to 40 MB of text | 30.4 to 32.2 | 31.2 to 32.6 | 34.9 to 37.2 | 0.35 to 0.36 |
| busybox `unxz -c`, to the same 40 MB | 58.5 to 75.9 | 68.7 to 70.1 | 71.8 to 85.4 | 1.32 to 1.37 |
| `wget -O /dev/null`, 9.25 MB over HTTP | 0.23 to 0.24 | 0.23 to 0.25 | 0.25 to 0.27 | 0.23 to 0.44 |
| C loop of 20 million trips with two loads and a store, Thumb-2 | 11.3 to 14.7 | 11.0 to 13.6 | 12.9 to 15.6 | 0.13 |
| C loop of 20 million trips, registers only, Thumb-2 | 4.7 to 5.9 | 5.5 to 7.1 | 6.0 to 6.8 | 0.12 to 0.15 |
| the first loop built for ARM state (`-marm`) | 7.1 to 8.4 | 6.9 to 7.6 | 6.1 to 6.6 | |
| the second loop built for ARM state | 3.7 to 5.0 | 4.1 to 4.4 | 2.3 to 2.7 | |
| Debian: `true` | 0.41 to 0.69 | 0.44 to 0.45 | 0.46 to 0.59 | 0.74 to 0.80 |
| Debian: `sha256sum` (OpenSSL, NEON), 9.25 MB | 9.3 to 9.8 | 9.3 to 11.2 | 10.3 to 11.4 | 0.63 to 0.70 |
| Debian: `OPENSSL_armcap=0 sha256sum` (integer path) | 7.9 to 9.9 | 7.9 to 10.0 | 8.8 to 11.5 | |
| Debian: `gzip -dc`, to 40 MB of text | 25.1 to 26.9 | 24.6 to 30.4 | 28.9 to 36.1 | 0.84 to 0.88 |

Nothing on these rows' path changed, and they read the same before and
after: all of it is the interpreter's. The first Thumb-2 loop alone, the
two builds turn by turn on the quiet host: 8.3, 8.0, 7.5, 7.7 s before and
7.5, 7.7, 7.6, 7.5 s after.

The issue's own case, Debian trixie-slim's `linux/arm/v7` image over an
ext4 upper (`--overlay-qcow2`) with one CPU:

| Step | before | after | amd64 on KVM |
| --- | --- | --- | --- |
| `apt-get update` | 325.0 s | 319.2 s, the two side by side at load 26 (694.0 s at load 90 to 100) | 2.8 to 3.1 s |
| `apt-get install --no-install-recommends build-essential autoconf` | stops at `dpkg`'s first package after 565.9 s: `rm: cannot remove '/var/lib/dpkg/tmp.ci': Directory not empty` | completes, 49 packages, in 1640.1 s, run once at load 50 to 100 | stopped the same way after 6.3 s; 98.8 s with the first fix alone; its `dpkg` phase 202 to 259 s with the first and 46 to 72 s with both, back to back on the loaded host |

The 1640 s of the install are 418 s of reading the package lists and
solving, 134 s of fetching and verifying 61.6 MB, 337 s in the image's
pre-install hook, 746 s of `dpkg` unpacking (`xz` in the guest) and 5 s of
configuring. `apt` parses its package lists **four times** in the case:
at the end of `update`, at the start of `install`, and twice more in
`apt-extracttemplates`, which Debian's `dpkg-preconfigure` hook runs on the
downloaded packages in two batches. The Docker image turns apt's binary
cache off (`docker-clean`: `Dir::Cache::pkgcache ""`), so each is a parse
of 53 MB of text: a second on amd64, 125 s here on a quiet host, 155 to
280 s on the loaded one. Keeping the cache is the image's choice to
undo, not nixvm's, and it is the one thing that shortens the case today:
with

```
Dir::Cache::pkgcache "/var/cache/apt/pkg.cache";
Dir::Cache::srcpkgcache "/var/cache/apt/srcpkg.cache";
```

in `/etc/apt/apt.conf.d/zz-keep-cache` (names `docker-clean`'s hooks don't
delete), `apt-extracttemplates` on that guest takes 8 s instead of 155 s
and a simulated `apt-get install` 202 s instead of 336 to 392 s, so three
of the four parses go. The whole case was not run again that way. More
virtual CPUs don't shorten it, `apt` working one process at a time:
`apt-get update` took 637.8 s with one and 647.7 s with four (`--cpus 4`),
side by side.

Where the host's time goes, for that guest:

- **The interpreter, 97 to 99 %.** `NIXVM_SYSCALL_STATS=1` on Alpine's
  `sha256sum` of a 9.25 MB file: 11.27 s of 11.35 s inside the core's run,
  13 ms in 187 system calls. On the issue's `apt-get update`: 684.6 s of
  694.0 s inside the core's run (98.7 %), 4.8 s in 173 729 system calls
  (0.7 %), 0.2 s in 25 000 page faults. On its `apt-get install`: 1593.9 s
  of 1640.1 s (97.2 %), 37.5 s in 685 307 system calls (2.3 %: 16.7 s in
  978 `fsync`, 10.3 s in 38 272 `write` to the ext4 upper), 0.65 s in
  135 000 page faults. What is left, under 1 %, is starting the image and
  waiting for the network.
- **nixvm's run loop, nothing measurable.** The same static C loop on the
  bare `rsemu-cpu-arm` core, with an identity `Mmu` attached and no nixvm,
  takes what it takes in a guest: 7.2 to 7.6 s against 7.6 to 7.8 s on the quiet host,
  and 13.2, 16.6, 14.1 s against 14.2, 15.3, 13.1 s turn by turn on the
  loaded one, for the 380 million instructions of the Thumb-2 loop that
  loads and stores. The budget (`CHUNK`), the kick and clock checks between
  budgets, the page-table walker and the TLB flushes at kernel entries are
  not where the time is: the bare core takes 7.3 to 7.6 s whether it is run
  in budgets of 1 024, 32 768 or 1 048 576 ticks, and `apt-get update`
  enters the kernel 290 times a second. Nor is the build: fat LTO in place
  of thin gains 3 to 4 % on the bare core and nothing measurable in a guest
  (17.2, 17.8, 18.0 s against 17.5, 16.8, 18.1 s, turn by turn), for twice
  the build time (7 min 10 s against 3 min 28 s), so the profile stays.
- **Inside the interpreter**, a callgrind profile of that loop (19 million
  guest instructions, 10.2 billion host ones): about **540 host
  instructions for each guest instruction**; 58 % in `Exec::step`, 15 % in
  `Arm::step_runner`, 7 % in `Arm::run_to_exit_ticks`, 6 % in the
  data-processing arm, 6 % in load and store, 3 % in the Thumb-2 decoder.
  By source file: the executor 45 %, the per-instruction run loop 13 %, the
  address space's stores 6 %, the TLB 5 %, atomics 5 %, the timer 3 %.

What the hot paths are made of (Debian trixie armhf; every instruction
of the hashes of 1 MB counted, 4096 instructions sampled after every seven
budgets of `gzip` and every fifteen of `apt-get`, a budget being 32 768
bus accesses):

| Workload | Thumb, 32-bit encodings | Thumb, 16-bit | ARM | Loads | Stores | Branches | In an IT block | NEON and VFP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `apt-get update` | 46.2 % | 47.3 % | 6.5 % | 17.9 % | 7.4 % | 8.8 % | 9.9 % | 6.1 % |
| `sha256sum` (OpenSSL, NEON) | 72.9 % | 27.1 % | 0.0 % | 8.5 % | 2.2 % | 2.2 % | 1.0 % | 21.9 % |
| `sha256sum`, `OPENSSL_armcap=0` | 58.0 % | 41.9 % | 0.0 % | 15.8 % | 3.9 % | 1.8 % | 0.8 % | 0.0 % |
| `gzip -dc` | 33.9 % | 60.3 % | 5.9 % | 31.6 % | 4.6 % | 15.2 % | 0.9 % | 0.6 % |

OpenSSL's NEON SHA-256, which `apt` verifies every file with (the
compressed index, the index it unpacks, every package), is 15 % of the
instructions `apt-get update` runs: its commonest instruction words turn up
there in that proportion. The NEON path is not faster than the integer one
on the interpreter (7.3 to 9.1 s against 7.0 to 7.3 s for 9.25 MB); it is
told of all the same, as the core has it.

What is nixvm's, and was fixed on the way: an ext4 (`--overlay-qcow2`)
upper listed each directory's own `.` and `..` as children, so `rm -r`
failed with `ENOTEMPTY` and `dpkg` stopped at its first package; and every
`sync_file_range` (one for each file `dpkg` unpacks) committed the whole
volume. With both, the issue's `apt-get install` completes; what it takes
is in the table. An ext4 upper still pays for each `fsync` (1107 of them,
10 to 45 ms each on a busy host: a journal commit of eight host
`fdatasync`s), which the in-memory upper doesn't.

`cargo test --release --features images --test arm32 armv7_speed --
--ignored --nocapture` times a hash, a `gzip` round trip and an `awk` loop
in Alpine's armv7 root three times each and checks their results. On the
loaded host it took five minutes: 25 to 38 s for the hash of 8 MiB, 39 to
58 s for the round trip of 2.9 MB, 5.3 to 5.6 s for 20 000 trips of
busybox's `awk` (which takes KVM 0.2 s for 100 000: `awk` is slow
everywhere).

### Translating engines

rsemu has a second engine for each core: guest code lifted to blocks of an
intermediate form, run by a portable evaluator or compiled to host code.
nixvm builds them with the **`rsemu-jit`** feature (off by default: the
default build is the interpreters alone and depends on nothing more), and a
build with it still runs the interpreters unless asked:

| Ask | For |
| --- | --- |
| `NIXVM_JIT=1` (or `host`), `nixvm run --jit`, `SandboxBuilder::engine(Engine::JitHost)` | blocks compiled to host code where rsemu has a generator (x86-64 Linux, arm64), evaluated elsewhere |
| `NIXVM_JIT=ir`, `nixvm run --jit=ir`, `Engine::Jit` | blocks evaluated, no host code |
| `vcpu::interpreter_on`, `vcpu::select_on`, `RsemuBackend::with_engine` | the same from the `vcpu` API |

It is the software CPU's engine: a guest on KVM or Hypervisor.framework
is not affected. A build without the feature refuses the ask instead of
running another engine.

**It writes executable host code made from guest code into the nixvm
process.** rsemu-jit 0.2.5 maps each core's code buffer (256 MiB of
address space for an AArch64 or x86 core, 32 MiB for an A-profile one,
resident as it fills) read and execute, never write and execute at once:
on Linux a page-aligned window is switched to read-write with `mprotect`
while a block is written and back afterwards (two calls a block); on macOS
arm64 the mapping is `MAP_JIT` and writing is switched for the thread
(`pthread_jit_write_protect_np`), with the `mprotect` window as the
fallback. A hardened or sandboxed host that forbids executable anonymous
memory can't run it. This is why it stays opt-in.

What it does for each guest (static C loops of 20 million trips, and real
programs; seconds, three runs each on one busy host, the armv7 rows with
the builds taking turns):

| Guest and workload | interpreter | `NIXVM_JIT=1` |
| --- | --- | --- |
| aarch64: C loop of 20 million trips with two loads and a store | 13.1 to 15.9 | 1.9 to 2.1 |
| aarch64: C loop of 20 million trips, registers only | 9.6 to 10.1 | 0.71 to 0.77 |
| aarch64: busybox `sha256sum`, 9.25 MB | 17.0 to 19.8 | 2.0 to 2.2 |
| aarch64: busybox `gzip -dc`, to 40 MB of text | 58.2 to 70.4 | 21.3 to 22.4 |
| aarch64: busybox `unxz -c`, to the same 40 MB | 107.9 to 113.6 | 22.2 to 24.1 |
| aarch64: `true` | 0.09 to 0.10 | 0.12 to 0.15 |
| x86-64 on rsemu: the loop with two loads and a store | 19.1 to 27.5 | 4.0 to 5.2 |
| x86-64 on rsemu: the loop on registers | 12.9 to 19.2 | 2.3 to 2.7 |
| x86-64 on rsemu: busybox `sha256sum`, 9.25 MB | 26.0 to 29.2 | 5.0 to 6.8 |
| x86-64 on rsemu: busybox `gzip -dc`, to 40 MB of text | 53.7 to 63.7 | 35.5 to 50.2 |
| x86-64 on rsemu: `true` | 0.11 to 0.13 | 0.16 to 0.18 |
| armv7, ARM state (`-marm`): the loop with two loads and a store | 6.9 to 7.6 | 6.1 to 6.6 |
| armv7, ARM state: the loop on registers | 4.1 to 4.4 | 2.3 to 2.7 |
| armv7, Thumb-2: the loop with two loads and a store | 11.0 to 13.6 | 12.9 to 15.6 |
| armv7, Thumb-2: the loop on registers | 5.5 to 7.1 | 6.0 to 6.8 |
| armv7: busybox `sha256sum`, `gzip -dc`, `unxz -c` (Thumb-2) | 11.1 to 12.7, 31.2 to 32.6, 68.7 to 70.1 | 12.2 to 14.1, 34.9 to 37.2, 71.8 to 85.4 |

- **AArch32 gains nothing for an armhf userland.** rsemu-cpu-arm 0.4.17's
  A-profile engine translates no Thumb code on a part with Thumb-2 (the
  Cortex-A53 preset; on the bare core its counters read `translated: 0,
  interpreted: 380000075` after the Thumb-2 loop), and ARM-state blocks
  hold registers only, so every load and store ends one (for the
  ARM-state loop of 20 million trips: 12 blocks, entered 40 million times,
  200 million instructions run in them and 160 million interpreted): the
  ARM-state loops gain 1.1 to 1.8 times. Thumb-2 code takes up to 15 %
  longer with the engine than without.
- **AArch64 and x86-64 gain on code that runs for long** (three to
  thirteen times on aarch64, one and a half to seven on x86-64), **and
  lose on processes that don't**: a core starts with an empty cache, a
  forked or cloned one too, and translating code that runs once costs more
  than interpreting it (300 `fork` and `exec` of `/bin/true`: 6 to 7 s
  interpreted, 16 s translated, on aarch64, 7 s and 20 s on x86-64; the
  conformance suite's x86 programs, 98 s against 190 s).
- **The portable backend (`ir`) is slower than the interpreter** on all
  three (the loops took 1.2 to 3.3 times as long); it is there to tell a
  generator's fault from a lifter's.

What nixvm does so that an engine runs what the interpreter would: the
AArch64 and x86 engines drop a block only when *their own core* stores into
its source, and nixvm's kernel writes guest memory itself and runs each
thread on a core of its own. So a core drops its blocks before a run when
the kernel changed code under its address space since its last one (a
tracer's breakpoint, `read` into a page of code, a page mapped, unmapped or
replaced under an executable mapping: `GuestMemory::code_generation`), and
when another thread of the process ran in between (the threads of an
address space never run at the same time). `vcpu::rsemu::parity` has both
as tests, which fail without it: a block survives another core's store to
its source even after the program's own `ic ivau`. The A-profile engine
compares a block's source on every dispatch and needs none of this.

Not covered, and why the engines are not a default: a process that writes
code which **another process** runs from memory they share is not seen
(nothing tells nixvm of the store); with several virtual CPUs a core that
is already running picks a kernel-side change up at its next run, not at
once; and a multi-threaded guest whose threads take turns translates again
at every turn (little for a small loop: two threads of 20 million trips
each took an aarch64 guest 5.7 to 7.2 s on the engine against 2.5 to 3.3 s
for one, and 21.8 to 25.8 s against 12.1 to 13.2 s on the interpreter; a
program with much code would pay more).

With `NIXVM_JIT=1` the unit tests of `vcpu::`, the guest conformance
suite, the 32-bit ARM image tests, the x86 differential test (3000
instructions, each stepped alone and compared with the host's CPU) and the
snapshot suites pass (a
snapshot is engine agnostic: it is the core's architectural state,
restored on any engine). The conformance suite takes longer (393 s against
305 s on a quiet host, 629 s against 320 s on a loaded one: its programs
are short, and `cargo test` builds the translator unoptimised).

On a host at load 75 and more, two snapshot tests that measure a wait
against a margin, with several threads on two CPUs, fail on the engine:
`futex_waits_of_every_kind_restore` (two clock reads more than 10 ms
apart, 2 runs of 3) and `quiescing_over_and_over_changes_nothing` (a
signal later than a second, 1 run of 3). On the interpreter they passed
every run on the same host, and so they did on the engine in a release
build (3 runs of 3 each, load 75 to 91): it is the unoptimised
translator's latency, at every turn of a thread. `cpu_timers` of the
conformance suite failed once in the same way (a forked child's CPU-time
timer) and passed in the three runs after it.

## Validation

Run the CPU and guest tests with the default build.

```sh
cargo test --lib vcpu::
cargo test --test guest_conformance
cargo test --test snapshot --test snapshot_cli
cargo test --no-default-features --lib vcpu::
```

The same on the translating engines, which `rsemu::parity` also runs side
by side with the interpreter in a build that has them:

```sh
NIXVM_JIT=1 cargo test --features rsemu-jit --lib vcpu::
NIXVM_JIT=1 cargo test --features rsemu-jit --test guest_conformance
NIXVM_JIT=1 cargo test --features rsemu-jit --test snapshot --test snapshot_cli
NIXVM_JIT=1 cargo test --features images,rsemu-jit --test arm32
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
| A64 `CASP` family undefined | [#329](https://github.com/rsemu/rsemu/issues/329) open (arm 0.4.17). nixvm tells Linux guests of no LSE meanwhile. |
| AArch32 CRC32 and Cryptographic Extension undefined | [#330](https://github.com/rsemu/rsemu/issues/330) open (arm 0.4.17). `AT_HWCAP2` stays zero for 32-bit ARM programs. |
| x86 time-stamp counter shared by a VM's cores, or supplied by the embedder | [#331](https://github.com/rsemu/rsemu/issues/331) open (x86 0.4.8) |
| x86 differences from a CPU: misaligned SSE operands, `FRSTOR`'s reserved bits, 16-bit `BSWAP`, over-wide `SHRD` | [#332](https://github.com/rsemu/rsemu/issues/332) open (x86 0.4.8) |
| armhf userlands are Thumb-2 and run on the interpreter | [#333](https://github.com/rsemu/rsemu/issues/333) open (arm 0.4.17): nixvm issue #39's. The measurements are under "Speed" and "Translating engines" above. |

### Known gaps (x86 0.4.8, arm 0.4.17, core 0.2.11)

| Area | What differs |
| --- | --- |
| A64 `CASP` | `CASP`, `CASPA`, `CASPL`, `CASPAL` (value `0x08207C00` under mask `0xBFA07C00`; `0x48207F62`, `casp x0, x1, x2, x3, [x27]`; `0x4868FC02`, `caspal x8, x9, x2, x3, [x0]`) are undefined though `Features::lse` and `Config::id_aa64isar0()` say `Atomic` = 2. nixvm tells Linux guests of no LSE meanwhile; a Mac's own libraries need the instruction. [#329](https://github.com/rsemu/rsemu/issues/329). |
| x86 time-stamp counter | `RDTSC`, `RDTSCP` and `IA32_TSC` read the core's own count of the work it has done (`X86::set_cycles` is the only handle): the cores of one VM disagree and none follows the guest's clock, so the Linux vDSO's and Darwin's commpage clocks can't read it (the commpage's is `clock=coarse` on rsemu, `clock=tsc` on KVM). A counter the embedder supplies, or one base shared by a VM's cores with a rate, would lift it. [#331](https://github.com/rsemu/rsemu/issues/331). |
| Misaligned SSE operands | A legacy SSE instruction with a misaligned 16-byte memory operand raises `#GP` on a CPU; rsemu only checks the aligned moves (`0F 54 95 69 00 00 00`, `ANDPS xmm2, [rbp+0x69]`, runs). Rosetta doesn't check either, so only the native oracle shows it. [#332](https://github.com/rsemu/rsemu/issues/332). |
| Undefined x86 results | 16-bit `BSWAP` (`66 0F C8+r`: CPUs and Rosetta clear the low word, rsemu swaps the low 32 bits) and `SHRD` with a count above the operand width. [#332](https://github.com/rsemu/rsemu/issues/332), with `FRSTOR`'s reserved bits. |
| AArch32 extensions | No Cryptographic Extension (`aese`, `sha256h`, `vmull.p64`...), CRC32 (`crc32b`...) or half-precision arithmetic in the A-profile core; `AT_HWCAP2` is zero for 32-bit ARM programs. [#330](https://github.com/rsemu/rsemu/issues/330). |
| AArch32 physical addresses | 32 bits, no LPAE: a pool above 4 GiB needs the high window, where a store-exclusive is not a compare-exchange. A 32-bit ARM program is not told of `lpae` either (arm64 tells every one): the bit promises an `ldrd` and `strd` that are one access, and the core's are two word accesses. |
| Host-side `CLREX` | Neither ARM core lets the embedder clear the exclusive reservation; nixvm vetoes through the global-monitor seam instead. |
| A-profile translation | The optional translating engine covers ARM and Thumb-1 integer blocks, ended by every load and store; on a part with Thumb-2 (the Cortex-A53 preset) it translates no Thumb code at all. armhf userlands are Thumb-2 and run on the interpreter, with or without it ("Translating engines" above). [#333](https://github.com/rsemu/rsemu/issues/333). |
| Code another writer changes | The AArch64 and x86 translating engines keep a block until the core itself stores into its source (the A64 engine compares the guest-physical page of each store): a store by another core or by the embedder is not seen, and neither is `IC IVAU`. nixvm drops a core's blocks when its kernel changed code and when another thread of the process ran; a process that writes code another process runs from shared memory is not covered. A write notification from the address space, or an invalidation an embedder can ask of a core by physical page, would lift it. |
