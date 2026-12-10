# nixvm — Roadmap

nixvm is a portable, VM-style sandbox that runs a **real Linux userland by
emulating Linux syscalls directly** — no guest kernel, no device/interrupt
emulation. This document is the plan: the architecture, the phased milestones,
and the exit criteria that tell us a phase is done.

> Reference: an adjacent project, `univdreams`, already emulates the Linux
> syscall surface (for reverse engineering) with a proven **engine/adapter**
> split and a **mount-table VFS**. nixvm reuses those patterns but targets a
> *portable sandbox/jail*, and fills the gaps univdreams left open: a
> **Hypervisor.framework backend**, **squashfs**, **host passthrough**, and a
> **copy-on-write overlay**.

---

## 1. Architecture

### 1.1 The core idea

A traditional VM boots a guest kernel and emulates hardware. nixvm does neither.
It runs guest *user* code (Alpine's busybox, apk, node, …) directly on the CPU
at the lowest privilege level, and the instant that code executes a syscall
(`svc #0` on arm64, `syscall` on x86-64) the CPU **traps out to the host**.
nixvm's Rust "kernel" services the syscall — files, memory, processes, signals,
sockets — entirely in userspace, then resumes the guest. This is the
[gVisor](https://gvisor.dev/) model, implemented in Rust.

```
        guest process (Alpine userland, ring3/EL0)
                   │  svc #0 / syscall  →  TRAP (VM exit)
                   ▼
     ┌───────────────────────────────┐
     │  nixvm kernel  (crate: nixvm) │
     │  ── syscall dispatch ──────────│   services the call against:
     │  fd table · mm · signals · …   │     · fs::MountTable  (files)
     └───────────────────────────────┘     · vcpu::GuestMemory (mem)
                   ▲  set return reg, resume
                   │
        run again via vcpu backend (HVF / KVM / interp)
```

### 1.2 Module seams (single crate, `nixvm`)

| Module          | Responsibility                                                        |
| --------------- | --------------------------------------------------------------------- |
| `abi`           | The Linux ABI as *data*: `Errno`, per-arch syscall tables → `Sysno`.  |
| `vcpu`          | Execution backends (`hvf`, `kvm`, `interp`) behind the `Vcpu` trait.  |
| `vcpu::mem`     | `GuestMemory` — the guest address space (mapping, protections).       |
| `loader`        | ELF64 loading, stack + auxv, dynamic-linker (`PT_INTERP`) handoff.     |
| `fs`            | `MountTable` + `MountFs` backends (squashfs/overlay/passthrough/…).    |
| `kernel`        | Arch-agnostic syscall engine, fd table, process/thread state.         |
| `image`         | Resolve/download/verify/cache guest root images (Alpine squashfs).    |
| `sandbox`       | Public `Sandbox` builder wiring the pipeline together.                |

Design rules carried from univdreams:

- **Engine/adapter split.** Handlers are written once against the normalized
  `Sysno` enum and the `Vcpu`/`GuestMemory`/`MountFs` trait seams. The guest
  arch and the concrete backend are invisible to handler code.
- **`unsafe` is quarantined** to the hardware backends (`vcpu::hvf`, later
  `vcpu::kvm`). Everything else is safe Rust; the interpreter path has no
  `unsafe` and no heavy deps.
- **Heavy/platform deps are feature-gated**, not split into crates: `hvf`,
  `kvm`, `interp`, `cli`.
- **Read-only-by-default filesystems.** `MountFs` requires only `stat`,
  `read_at`, `readdir`; every mutation defaults to `EROFS`.

### 1.3 Default sandbox layout

```
/           overlay:  read-only squashfs (Alpine)  +  writable tmpfs upper (ephemeral, COW)
/work       passthrough to the host's current working directory (read-write)
/tmp        tmpfs
/proc,/sys  synthesized procfs / sysfs
/dev        devtmpfs (null, zero, full, random, urandom, tty, pts)
```

### 1.4 Backend & arch matrix

| Host              | Backend | Guest arch     | Phase |
| ----------------- | ------- | -------------- | ----- |
| macOS / arm64     | HVF     | arm64          | 1     |
| Linux / arm64     | KVM     | arm64          | 10    |
| Linux / x86-64    | KVM     | x86-64         | 10    |
| anywhere          | interp  | arm64 / x86-64 | 10    |
| anywhere          | rsemu   | arm64 + 32-bit ARM (armv7/armv6) | 10 |

The primary development target is **macOS/arm64 + HVF + arm64 Alpine**.

---

## 2. Phases

Each phase is a vertical slice that ends in something runnable and testable.
"Syscalls" lists the *new* surface introduced. Numbers are guidance, not
contracts.

> **Build order note.** The **interpreter path was built first**, ahead of the
> hardware backends: the interpreter makes the entire syscall engine testable on
> any machine and in CI (and is exactly what the wasm demo needs), whereas HVF
> needs a macOS entitlement + codesign to run. So Phases 1-8 and Phase 10's
> aarch64/x86-64 ISA all work end-to-end on the interpreter (~505 tests). Both
> hardware backends are now real: **HVF** runs a real Alpine userland on
> Apple Silicon (Phase 1), and **KVM (Linux/x86-64)** runs a real static glibc
> binary end-to-end on the same `Vcpu`/`Backend` seam — `vcpu::select` prefers
> hardware and falls back to the interpreter (unentitled HVF, missing
> `/dev/kvm`, or `NIXVM_INTERP=1`) so CI stays green everywhere. Every step
> ships with tests. Status is marked per-phase below.

### Phase 0 — Scaffold ✅ (this commit)

Workspace-free single crate; module seams (`abi`, `vcpu`, `loader`, `fs`,
`kernel`, `image`, `sandbox`); normalized `Sysno` + per-arch decode tables;
`Vcpu`/`Backend`/`MountFs` traits; `Sandbox` builder wiring the full pipeline to
its first unimplemented frontier; `nixvm` CLI (`run`/`shell`/`version`).

- **Exit criteria:** `cargo build`, `cargo test`, `cargo clippy` all clean;
  `nixvm run -- <cmd>` walks the pipeline and reports the current frontier.

### Phase 1 — HVF backend  ✅ real Alpine userland runs on hardware

Bring up Hypervisor.framework on macOS/arm64: run aarch64 guest code at EL0 on a
real core and hand every exception to the kernel.

- **New:** `vcpu::hvf` (`hvf/{sys,vm,vcpu,mod}.rs`) — hand-rolled
  `hv_vm_*`/`hv_vcpu_*` FFI (the register constants are the ARM `MRS`/`MSR`
  encodings), one process-global VM (`OnceLock`; Apple Silicon's small VM
  quota) created with the host's largest IPA size. The crate's
  hardware-virtualization `unsafe`.
- **Memory:** the guest runs **MMU-on at EL0** over the same per-process page
  tables the kernel and interpreter use: an aarch64 guest's tables are built in
  the arm64 VMSAv8-64 descriptor format (`GuestMemory::set_guest_arch`; the
  tree geometry is shared with x86-64, only the entry bits differ, and the
  software walker reads both). Each physical pool owns a window of the one IPA
  space, mapped once (stage 2 RWX; stage 1 carries every protection), so
  several guests share the VM. `TTBR0_EL1` is the process's root: a context
  switch is a register write, `fork` is copy-on-write in the guest tables.
- **Trap model:** `VBAR_EL1` points at a vector page of `hvc #slot`s in the
  upper (`TTBR1`) half, mapped by pinned tables every process shares; the host
  decodes `ESR_EL1`/`FAR_EL1` into `Exit::Syscall`, `MemFault`, `Misaligned`,
  `Breakpoint`, … and emulates the `eret`. EL0 `mrs` of the ID registers is
  emulated as Linux does (`HWCAP_CPUID`). After the host edits a process's tables
  or writes code into its memory, the vcpu re-enters through a flush stub
  (`tlbi vmalle1is; ic ialluis; eret`).
- **Threads:** `hv_vcpu`s are thread-bound, so an `HvfVcpu` is a register cache
  and each host thread keeps one `hv_vcpu` that runs whichever task it is handed
  — the SMP scheduler and `fork` work unchanged.
- **Preemption and signals:** the guest's virtual timer, armed for the quantum
  before each entry, ends a compute-bound run with `Exit::Interrupted` at an EL0
  instruction boundary, where pending signals are delivered — so `SIGALRM`
  reaches a loop that makes no syscalls, and `kill -9` stops one.
- **Status:** Alpine's dynamically linked busybox runs (fork/exec-heavy shell
  loops, pipes, signals), and `tests/guest` programs built for aarch64 pass as on
  the interpreter, on 1 and several vcpus. Running HVF needs a codesigned binary:
  `scripts/hvf-test.sh` builds, ad-hoc signs with `tests/hvf.entitlements`
  (`com.apple.security.hypervisor`) and runs the `#[ignore]`d, `NIXVM_HVF=1`-gated
  tests. `vcpu::select` falls back to the interpreter when the process isn't
  entitled, so default `cargo test`/CI stay green; CI builds and lints the
  backend on macOS but can't run it.
- **vDSO:** aarch64 guests get Linux's arm64 vDSO symbols
  (`__kernel_clock_gettime`, …) reading `cntvct_el0` — the host's
  `mach_absolute_time` — against the vvar calibration: ~20 ns per
  `clock_gettime` instead of a ~1.3 µs exit. Uncalibrated (the interpreter) it
  takes the syscall.
- **Distribution:** the backend is built on every macOS/arm64 target (the `hvf`
  feature is a no-op); `scripts/sign-macos.sh` signs a local build, and the
  released macOS binaries are signed with the entitlement.
- **Kick:** a signal posted to a task running on another SMP worker stops its
  vcpu at once (`Vcpu::kicker` → `hv_vcpus_exit`), so it is delivered in ~0.1 ms
  rather than at the end of the quantum (KVM still waits for the quantum).
- **Performance:** each address space has its own ASID (switching processes
  is a `TTBR0` write, no TLB flush); registers are read back lazily after an
  exit (only `PC`/`PSTATE` up front, the rest when the kernel asks, all of it
  at `Vcpu::detach` as a slice ends); sequential first touches fault in up to
  16 pages at a time. A syscall round trip is ~1.06 µs, ~80% of it the
  hypervisor's own entry and exit.

### Phase 2 — Memory manager + static ELF loader  ✅ (interpreter path)

Replace the flat stub with a page-granular `GuestMemory` (region tree,
protections, host-backed pages mapped into HVF). Implement `loader::load_static`
for ELF64: map `PT_LOAD`, build the initial stack (`argc`/`argv`/`envp`/auxv),
report entry + SP. Wire `brk`/`mmap`(anon)/`munmap`/`mprotect`.

- **New:** hand-rolled ELF64 parsing (no external dep — `object` was not
  needed); `GuestMemory::{read,write,map,protect}` (flat, bounds- and
  permission-checked, 4 KiB pages).
- **Syscalls:** `brk`, `mmap`(anon), `mremap`, `madvise`, `mincore`, `munmap`,
  `mprotect`, `set_tid_address`, `set_robust_list`, `rt_sigprocmask`,
  `getrandom` (for `AT_RANDOM`).
- **Exit criteria:** a **statically-linked musl** `busybox echo`/`true` runs from
  a real ELF and exits correctly. Met (`tests/hello_elf.rs`, `tests/mm_brk.rs`,
  `tests/mm_mmap.rs`, `tests/sandbox_exec.rs`).
- **Beyond plan:** `loader::load_static` also loads **static-PIE** (`ET_DYN`
  with no `PT_INTERP`) by picking a load bias and applying its `R_*_RELATIVE`
  fixups from `PT_DYNAMIC` — musl's default static-executable output — on both
  aarch64 and x86-64.

### Phase 3 — Syscall breadth for static binaries  ✅ (broad coverage; unvalidated against real busybox)

Enough of the syscall surface to run non-trivial static programs against an
in-memory VFS. Reads/writes of guest pointers go through `GuestMemory`; file ops
go through `MountTable`.

- **Syscalls implemented:** `read`, `readv`, `write`, `writev`, `openat`,
  `close`, `lseek`, `fstat`/`newfstatat`, `getdents64`, `getcwd`/`chdir`,
  `statfs`/`fstatfs`, `readlinkat`, `symlinkat`, `mkdirat`, `unlinkat`,
  `renameat`/`renameat2`, `faccessat`/`faccessat2`/`access`, `umask`, `fcntl`
  (`F_DUPFD`/`F_GETFL` subset), `uname`, `getpid`/`gettid`/`getppid`,
  `clock_gettime`/`gettimeofday`/`clock_getres`/`nanosleep`/
  `clock_nanosleep`/`time`, `sched_getaffinity`/`sched_setaffinity` (honored by the SMP
  scheduler: a task runs only on the CPUs its mask allows)/`sched_getparam`,
  `getrusage`/`sysinfo`/`times`/`getcpu`/`capget`/`prlimit64`/`getrlimit`,
  `prctl`. `ioctl` returns `ENOTTY` (no terminal-control modeling yet).
- **Exit criteria:** static `busybox` multi-applet (`ls`, `cat`, `sha256sum`)
  runs against a seeded in-memory fs; `strace`-level parity on the covered set.
  The syscall surface above now covers this in principle; running a real
  Alpine busybox against it (via `NIXVM_ROOT`) has not yet been recorded as a
  passing test.

### Phase 4 — Real filesystem: squashfs + overlay + passthrough  🟡 in progress

The actual root. Implement the `MountFs` backends and compose them:

- `squashfs` — read-only reader for the Alpine root image (own reader or
  `backhand`).
- `tmpfs` — in-memory read-write (overlay upper, `/tmp`).
- `overlay` — copy-up semantics over `(lower=squashfs, upper=tmpfs)`.
- `passthrough` — host directory ↔ `/work`, read-write, with path sandboxing
  (no escaping the mapped root; symlink containment).

- **New:** squashfs dep; `rustix`/`libc` for passthrough host I/O.
- **Syscalls:** write side — `write`(files), `mkdirat`, `unlinkat`, `renameat2`,
  `symlinkat`, `linkat`, `ftruncate`, `fchmodat`, `fchownat`, `utimensat`,
  `statfs`, `getcwd`, `chdir`, `fchdir`, `faccessat2`, `umask`.
- **Exit criteria:** `nixvm run -- sh -c 'ls -l / && echo hi > /work/out && cat /work/out'`
  reads the real Alpine root and writes a file visible on the host.
- **Status:**
  - `fs::TmpFs`, `fs::Overlay` (copy-up + whiteouts over any two `MountFs`
    backends), and `fs::Passthrough` are implemented and unit-tested.
    `Passthrough` write-side syscalls (`mkdirat`, `unlinkat`, `renameat2`,
    `symlinkat`, `statfs`, `getcwd`/`chdir`, `faccessat2`, `umask`) are wired.
  - `Passthrough` resolution is **symlink/TOCTOU-safe**, closing the gap this
    phase originally flagged: every lookup walks the host path one component
    at a time from a dirfd on the mount root with `O_NOFOLLOW`, so neither a
    pre-existing symlink nor one swapped in mid-race can resolve outside the
    mapped directory (see README's `unsafe` policy note, and
    `src/fs/passthrough.rs`'s tests).
  - A real squashfs/ext reader exists (`fs::fstoolfs::FsToolMount`, via the
    optional `fstool` cargo feature) but is **not yet wired into
    `Sandbox::build_mounts`** — `/` there is still a bare `tmpfs`, and the
    `run-elf`/`run-elf-x86` dev harnesses mount a real rootfs via
    `Passthrough::read_only` + `Overlay` (`NIXVM_ROOT`) rather than squashfs.
    `image::ImageStore::ensure` (download/cache) is still the Phase 11 stub,
    so the `nixvm run -- <cmd>` CLI path isn't runnable end-to-end yet.

### Phase 5 — Dynamic linking  ✅ working (real `ld-musl` boots stock Alpine; large C++ programs load)

Load `PT_INTERP` (`ld-musl-*.so.1`) from the guest rootfs, map file-backed
segments, TLS setup (`TPIDR_EL0` / `arch_prctl` on x86).

- **Syscalls:** `mmap`(file-backed) ✅ (incl. writable `MAP_SHARED` flush-back),
  `mremap` ✅, `madvise` ✅, `arch_prctl`(x86) ✅ (`ARCH_SET_FS`), `rseq` ✅
  (stub), `membarrier` ✅ (no-op).
- **Exit criteria:** dynamically-linked `/bin/sh` and `/bin/ls` from stock
  Alpine run to completion. **Met** — `busybox sh` (the whole Alpine shell) and
  `apk` run dynamically-linked.
- **Status:** `loader::load_dynamic` reads `PT_INTERP`, loads `ld-musl`, and
  hands off; `ld-musl` maps the executable's and every shared library's
  segments via file-backed `mmap` and resolves relocations itself. TLS works on
  both arches (`CLONE_SETTLS`/`TPIDR_EL0`; `arch_prctl(ARCH_SET_FS)` +
  interpreter `fs:`-segment addressing on x86-64). Two subtle bugs that blocked
  *large* dynamically-linked programs are fixed: **(1)** writable `MAP_SHARED`
  file mappings are now flushed back to their file on munmap/msync/exit — apk
  extracts big files (e.g. node, 43 MiB) via `mmap(MAP_SHARED)` and they were
  landing zero-filled; **(2)** overlay upper/lower inodes are now disjoint, so
  musl's `(st_dev, st_ino)` library dedup no longer conflates an apk-installed
  library with a base-image one (this was resolving node's `libbrotli*` symbols
  to "not found"). With both, node's full ~15-library dependency graph loads and
  node executes. No **vDSO** yet (`clock_gettime` et al. always trap to a real
  syscall rather than a fast userspace path — a perf item, not a correctness
  one); `dlopen` of additional `.so`s at runtime is not exercised beyond what
  `ld-musl` does at load time.

### Phase 6 — Processes, threads, signals  🟡 mostly done; real signal-handler invocation still missing

The hard core. A process/thread table; `clone`/`clone3` for both threads
(shared address space) and processes (`fork` via COW); a scheduler mapping guest
threads onto host vcpus/threads; futexes; signal delivery and return.

**State partitioning (drives a `Kernel` refactor).** Today `Kernel` holds the
fd table, `GuestMemory`, brk/mmap arena, and `cwd` as one flat process. That
splits into three layers:

- **Task (per thread):** its own **vcpu** (registers/pc/sp — *one vcpu per
  thread*), its own **cwd**, `clear_child_tid`, signal mask. The scheduler owns
  the task table and runs each task's vcpu.
- **Process (shared by a thread group):** address space (`GuestMemory`), fd
  table, brk/mmap arena, signal handlers, exit state. `clone(CLONE_VM|CLONE_FILES
  |CLONE_THREAD)` shares these; `fork` copies them (COW `GuestMemory`).
- **Kernel-global:** the mount table and the scheduler.

The **scheduler** (`kernel::sched`) replaces the single-vcpu `Kernel::run` loop.
The model mirrors a real SMP kernel: spin up **one host thread per vcpu, sized to
the physical CPU count** — each host thread *is* a CPU. The scheduler hands a
runnable task to a free vcpu-thread, which owns and runs it until it blocks
(futex/`wait4`), yields (`Exit::Interrupted` / step-budget), or exits; then the
thread picks up the next runnable task. This is exactly how the hardware
backends must work — an HVF/KVM vcpu *is* a host thread running guest code — so
the same scheduler drives the interpreter and the hardware backends uniformly;
only the "run this task's registers until the next exit" primitive differs per
backend. Guest threads/processes migrate across vcpu-threads like tasks across
CPUs, rather than pinning one host thread per guest thread.

- **New:** scheduler (`kernel::sched`), `Task`/`Process` split, per-task cwd,
  per-thread vcpu ownership, COW fork of `GuestMemory`.
- **Syscalls:** `clone`/`clone3`, `fork`/`vfork`, `execve`/`execveat`, `wait4`,
  `exit` (thread), `futex`(WAIT/WAKE/REQUEUE/PI subset), `tgkill`/`kill`,
  `rt_sigaction`, `rt_sigprocmask`, `rt_sigreturn`, `rt_sigpending`,
  `rt_sigtimedwait`, `sigaltstack`, `getpgid`/`setpgid`/`setsid`.
- **Exit criteria:** a shell script that spawns subprocesses and pipelines runs;
  `busybox sh` job control basics; `apk` reaches network (fails cleanly until
  Phase 8).
- **Status:** the `ProcInfo`/`Process` split and the address-space table
  (`Kernel::spaces: Vec<Arc<Mutex<GuestMemory>>>`, one slot per distinct `mm`,
  shared across `CLONE_VM` threads) are implemented, exactly as planned above.
  `sys_clone` implements both `fork` (fresh `mm`, COW-by-clone of
  `GuestMemory`) and `CLONE_VM|CLONE_THREAD` threads (shared `mm`, shared
  `tgid`, distinct `pid`/tid, not reaped by `wait4`), including
  `CLONE_SETTLS`/`CLONE_PARENT_SETTID`/`CLONE_CHILD_SETTID`/
  `CLONE_CHILD_CLEARTID`. `CLONE_FILES` (every pthread) **shares one fd table**
  across the thread group — a checked-out/checked-in table keyed by a per-task
  `files` id — so an eventfd one thread creates is the same fd another writes;
  without this libuv's cross-thread `uv_async_send` wakeups landed on the wrong
  descriptor. `futex` implements `FUTEX_WAIT`/`FUTEX_WAKE`(`_BITSET`) and
  `FUTEX_REQUEUE`/`FUTEX_CMP_REQUEUE` (musl's `pthread_cond_signal` hands a
  woken waiter to the mutex via requeue) as a real park/wake; a task blocked on
  its slice *parks* (no busy-spin) and a lone waiter gets a spurious wake
  instead of deadlocking. `poll`/`ppoll`/`epoll_pwait` with a finite timeout
  honor a wall-clock deadline, so `setTimeout`/`setInterval` fire and libuv
  drives the loop to "no work → exit".
  **node runs (on hardware):** under the KVM/HVF backend `node -e …` executes
  real JavaScript to completion — the event loop, timers, intervals,
  promises/microtasks, JSON, and stdio all work and the process exits 0. A hot
  loop that tiers up to V8's TurboFan JIT — with its background compile threads —
  runs and exits 0 too.
  **node also runs on the software interpreter** — the wasm path, where V8's
  baked-in native x86 builtins mean even trivial JS exercises a wide instruction
  mix. Getting there took a chain of instruction fixes: the `0x66`-prefixed
  `mov r/m16,imm16` immediate length (a general bug that desynced *any* 16-bit
  immediate move), `ANDNPD`/`ORPD`, `CMPPS`/`CMPSS`/`CMPPD`/`CMPSD`, the
  `PACKSSWB`/`PACKUSWB`/`PACKSSDW` saturating packs, `RET imm16`, `PALIGNR`,
  `PTEST`, `syscall` writing `RCX`←RIP / `R11`←RFLAGS (trampolines read `RCX`
  after the call), the undefined-but-relied-on `IMUL`/`MUL` and multi-bit
  shift flags, and finally **`POP r/m` with an RSP-relative destination**, which
  must use the post-increment RSP — writing it one slot too low corrupted a
  saved return address so a later `ret` jumped into a heap pointer. The last few
  were pinned down with a purpose-built lockstep single-stepper (`KVM_GUESTDBG`
  drives KVM one instruction at a time; the two backends are made deterministic
  by masking KVM's CPUID down to the interpreter's feature set and freezing the
  clock/RNG; their per-instruction register + XMM + stack-hash traces are then
  diffed to the first divergence). `node -e …` now executes to completion on the
  interpreter too, and **its TurboFan JIT runs to a clean exit**: a hot loop
  tiers up, JIT-emits optimized native code, computes the correct result, and the
  process exits 0 — with V8's *concurrent-compilation* worker threads left on
  (the default). Getting the JIT itself to codegen took the SIMD/control
  instructions it emits (the packed word shifts `PSLLW`/`PSRLW`/`PSRAW`,
  `LDMXCSR`/`STMXCSR`, …). Getting the *concurrent* path to tear down cleanly
  took fixing the anonymous-`mmap` arena: it was tracked **per task** even though
  `CLONE_VM` threads share one address space, so a background compile thread and
  the main thread each carved downward from their own copy of the same cursor and
  handed back **overlapping** regions — benign until the JIT dropped code onto a
  page a sibling still believed was free, which surfaced as a null dereference in
  shared cleanup state at exit (identically on both backends — a kernel
  bookkeeping bug, not an instruction gap). The arena now lives **per-mm**
  (`Kernel::mmap_areas`, checked out into the running task's slice like the fd
  table), so every thread in an address space allocates from one shared cursor.
  **Floating point is a dependency-free soft-float** (`vcpu::softfloat`) rather
  than the host FPU, so it is bit-identical across native and wasm and models
  what `f64` hardware can't: the x87 register stack is **true 80-bit extended
  precision** (64-bit significand, not an `f64` approximation), and SSE honors
  the **`MXCSR` rounding-control field** (round toward −∞/+∞/zero, not just
  nearest) with the IEEE **exception flags** (`invalid`/`overflow`/`inexact`/…)
  reported back through `MXCSR`/`FNSTSW`. One `round` routine serves f32/f64/f80,
  so directed rounding is a single correct rounding of the exact result — never a
  double-rounded `f64`. Correctness is pinned two ways: in round-to-nearest the
  soft f32/f64 results are bit-identical to the host's native arithmetic over
  tens of millions of random inputs, and directed rounding + 80-bit + flags are
  diffed against real x87/SSE hardware via KVM (`tests/float_diff.rs`).
  `execve` replaces the image in place. The
  scheduler exists in **two modes**
  rather than a dedicated `kernel::sched` module: `Kernel::schedule_serial`
  (cooperative single-thread round-robin, default) and `Kernel::schedule_smp`
  (`Kernel::set_ncpus`/`NIXVM_CPUS`> 1 — a pool of host worker threads run
  `vcpu.run()` in parallel while syscalls are serviced serially on the main
  thread, matching the big-kernel-lock model this section calls for). Signals:
  `rt_sigaction`/`rt_sigprocmask`/`rt_sigpending`/`kill`/`tkill`/`tgkill` are
  implemented and default dispositions (terminate/ignore) are applied after
  every syscall — but **a registered custom handler is never actually invoked**
  (no signal-frame push, no PC redirect, no `rt_sigreturn` trampoline); a
  pending signal with a real handler address is silently dropped rather than
  delivered, specifically to avoid deadlocking the scheduler. `getpgid`/
  `setpgid`/`getpgrp`/`setsid`/`getsid` **are now implemented** (per-process
  `pgid`/`sid` state), along with `waitid` and `clone3`.
- ✅ `ptrace` between guest tasks (`src/kernel/ptrace.rs`), enough for `strace -f`:
  `TRACEME`/`ATTACH`/`SEIZE`/`INTERRUPT`, syscall-entry/exit stops whose number,
  arguments and result the tracer can rewrite (or skip the call), signal-delivery
  stops, fork/vfork/clone/exec/exit events with auto-attach, `EXITKILL`, peek/poke,
  `GETREGS`/`GETREGSET`/`GET_SYSCALL_INFO`, and seccomp's `RET_TRACE`. A tracee
  stops itself and re-traps the syscall it was in when let go. Not there: single
  stepping, hardware breakpoints and FPU registers — what a debugger needs.

### Phase 7 — /proc, /sys, /dev, and IO multiplexing  🟡 mostly done; no real pty

Synthesized pseudo-filesystems and the fd machinery real programs assume.

- **New:** `fs::procfs`, `fs::sysfs`, `fs::devfs` backends.
- **Content:** `/proc/self/{maps,exe,fd,cmdline,status,stat}`, `/proc/cpuinfo`,
  `/proc/meminfo`, `/proc/mounts`, `/sys` minimal; `/dev/{null,zero,full,random,
  urandom,tty}`, `/dev/pts` + a pty.
- **Syscalls:** `pipe2`, `dup`/`dup2`/`dup3`, `poll`/`ppoll`, `pselect6`,
  `epoll_create1`/`epoll_ctl`/`epoll_pwait`, `eventfd2`, `signalfd4`,
  `timerfd_*`, `inotify_*` (stub), `memfd_create`, `close_range`.
- **Named FIFOs:** a `mkfifo` node opens as a pipe shared by every open of it,
  found by device and inode (so a FIFO renamed or moved while open, even while
  an `open` waits on it, is the same pipe), with Linux's `fifo_open` rules: a
  reader waits for a writer and a writer for a reader, `O_NONBLOCK` lets a
  reader go and makes a lone writer `ENXIO`, `O_RDWR` never waits, each open
  has its own `O_NONBLOCK`, and the contents go with the last close. GNU make's
  `-j` jobserver runs on one. Only guest processes meet there: a host process
  opening the same host FIFO doesn't. (`tests/guest/fifo.c`)
- **Exit criteria:** programs using epoll and ptys work (`bash -i`, a
  select/poll-based server loop locally).
- **Status:** `fs::ProcFs` serves a real, rendered `/proc/self/*` (`maps`,
  `exe`/`cwd` symlinks, `cmdline`, `status`, `stat`, `fd/<n>` sized to the
  actual fd table via `ProcFs::set_self`) plus static `version`/`filesystems`/
  `mounts`/`cpuinfo`/`meminfo`; `/proc/<pid>` aliases `/proc/self`. `fs::SysFs`
  serves a static `/sys` skeleton with CPU topology sized from
  `available_parallelism`. `fs::DevFs` covers `null`/`zero`/`full`/`random`/
  `urandom`/`tty`/`console`/`ptmx`/`kmsg` plus `/dev/fd`, `/dev/std{in,out,err}`
  symlinks and empty `/dev/pts`, `/dev/shm` directories — there is no real pty
  allocation yet (`ptmx` reads as EOF, doesn't hand back a pty pair). `poll`/
  `ppoll`/`select`/`pselect6`, `epoll_create1`/`ctl`/`wait`/`pwait`/`pwait2`,
  `eventfd2`, and `timerfd_create`/`settime`/`gettime` are implemented
  (readiness computed synchronously; in-VM loopback socket fds are best-effort
  always-ready, but **host-egress sockets get a precise peek-based readiness**).
  `memfd_create` (root-backed anonymous file) and `close_range` **are now
  implemented**; `signalfd4` and `inotify_init1`/`add_watch`/`rm_watch` are
  **stubbed** (a valid fd that never delivers events/signals — safe for
  optional watching). A real pty is still the main gap here.

### Phase 8 — Networking  🟡 loopback + host-passthrough egress done (native); smoltcp/browser transport next

A socket layer. Start with loopback + Unix sockets in-process; then egress via a
userspace TCP/IP stack (`smoltcp`) NAT'd to the host, or host-socket passthrough
under policy. DNS.

- **New:** `kernel::net`, address translation, per-sandbox network policy
  (off / loopback-only / NAT).
- **Syscalls:** `socket`, `socketpair`, `bind`, `listen`, `accept4`, `connect`,
  `send*`/`recv*`, `getsockopt`/`setsockopt`, `getsockname`/`getpeername`,
  `shutdown`, `getaddrinfo` path (`/etc/resolv.conf` + UDP:53).
- **Exit criteria:** `apk update && apk add <pkg>` and `npm install <small pkg>`
  complete over the network inside the sandbox. **`apk update && apk add jq`
  now works end-to-end on x86-64** (over host-passthrough egress — see below).
- **Status:** `kernel::net::Net` implements AF_UNIX stream sockets and an
  AF_INET/AF_INET6 loopback (TCP stream via a connected `Pair` of byte
  buffers, UDP datagram via per-port queues), entirely in-process — `socket`,
  `socketpair`, `bind`, `listen`, `accept4`, `connect`, `sendto`/`recvfrom`,
  `sendmsg`/`recvmsg` (iovec scatter/gather), `getsockname`/`getpeername`,
  `setsockopt`/`getsockopt`, `shutdown`.
  - **Host-passthrough egress is live (native).** A guest `connect` to a
    *routable* (non-loopback) address, plus routable UDP (DNS), is bridged
    onto real host sockets through the `kernel::egress::Egress` trait
    (`connect_tcp`/`open_udp` → `HostConn`/`HostDgram`). The native impl is
    `std::net`, behind `cfg(not(wasm32))` and the `NIXVM_NET=host` policy
    (off by default = loopback-only, ENETUNREACH). `poll`/`select` readiness
    is a precise non-blocking peek for host sockets (apk's http client trusts
    poll). Keepalive and linger options reach the host socket; a nonzero
    `SO_LINGER` makes the guest's last `close` wait until the peer has
    acknowledged everything, or the timeout passes, without the host socket
    ever blocking. `Vm`/`run-elf-x86` inject `/etc/resolv.conf` (the minirootfs ships
    none). **Verified: `apk update` (24171 pkgs) and `apk add jq` download +
    install from the real Alpine mirror and `jq` runs**, on x86-64
    (`tests/alpine_boot.rs::apk_update_over_host_egress`, gated on
    `NIXVM_NET=host` + `NIXVM_ALPINE_TAR` + internet).
  - **Still to do:** the browser transport (a WebSocket relay + a
    `pktkit`-based `Egress` impl — the trait seam is ready for both; a wasm
    tab has no raw sockets); a `smoltcp` userspace stack + NAT as the
    "proper VM" alternative to raw host passthrough; and `apk` on the
    **aarch64** interpreter, which still crashes on NEON instructions the
    decoder lacks (LD2/3/4 de-interleave, LDR-SIMD register offset) before it
    even reaches the network — egress itself is arch-agnostic.

### Phase 9 — Resource limits & isolation  ✅ limits, namespaces and the syscall policy done

Turn it into a real *jail*: a guest must not be able to take the host down, and
must get the isolation it asks for.

- **VM-wide limits (`limits::Limits`):** what's in place, with the environment variable
  that overrides each default:
  - Host memory the kernel holds for the guest (tmpfs, overlay upper, message queues):
    a quarter of host RAM, 256 MiB to 8 GiB, `ENOSPC`/`ENOMEM` past it
    (`NIXVM_LIMIT_KERNEL_MEMORY`).
  - Guest RAM: capped at three quarters of host RAM (`NIXVM_LIMIT_GUEST_MEMORY`).
  - Tasks: 4096, `EAGAIN` past it (`NIXVM_LIMIT_TASKS`).
  - Open files across the VM: 262144, `ENFILE` past it (`NIXVM_LIMIT_OPEN_FILES`).
  - Disk growth in host directories: a quarter of what's free on the filesystem the
    VM starts in, at least 1 GiB, `ENOSPC` past it (`NIXVM_LIMIT_DISK_BYTES`), and a
    guest can never take a host filesystem below its last 5% of space or inodes.
  - CPU and run time: kill the guest when reached (`NIXVM_LIMIT_CPU_SECONDS`,
    `NIXVM_LIMIT_WALL_SECONDS`). Neither has a default: a guest can't use more CPUs
    than it's given, and how long a job may run is the embedder's to say.
  - Pipes, socket queues, ptys and queued signals hold fixed amounts, as on Linux.
- **Per-process `rlimit`s:** `NOFILE`, `AS`, `DATA`, `STACK`, `FSIZE`, `CPU`, `NPROC`,
  `MEMLOCK` (`mlock`, `mlockall`, `MAP_LOCKED`), `NICE` and `RTPRIO` (`setpriority`,
  `sched_setscheduler`/`setparam`/`setattr`), `SIGPENDING` (per user, as Linux counts it)
  and `MSGQUEUE` (per user; a queue unlinked and closed by everyone is freed) are
  enforced, with Linux's defaults, and `/proc/<pid>/limits` shows them. `CORE` is moot,
  since no core files are written; `RSS` and `LOCKS` do nothing on Linux either. `RTTIME`
  is enforced as Linux's real-time watchdog does it (CPU time a `SCHED_FIFO`/`SCHED_RR`
  task runs without blocking).
- **Scheduling classes:** `SCHED_FIFO` and `SCHED_RR` tasks run ahead of fair ones and
  of lower priorities, on both schedulers: among one priority a FIFO task keeps the CPU
  until it blocks or yields and then goes to the back, an RR one also after each 100 ms
  slice, a raised priority takes the CPU at once (a lowered one goes to the front of its
  new queue), and a woken real-time task preempts a fair one at its next syscall or
  10 ms quantum. Fair tasks a real-time hog starves get the last 50 ms of each second,
  as Linux's fair server gives them. `SCHED_IDLE` weighs 3, as on Linux; a
  `SCHED_DEADLINE` task runs ahead of the real-time ones, with no bandwidth of its own
  enforced. `getcpu` reports the CPU a task runs on.
- **Namespaces (`kernel/ns.rs`, `pidns.rs`, `userns.rs`):** UTS, IPC, network, mount, PID,
  user and time, with `setns` and `/proc/<pid>/ns`, plus real `chroot`, `pivot_root` and
  bind mounts. Bubblewrap and util-linux's `unshare` run inside the VM.
  A new network namespace's `lo` starts down, and files kept open across `setns`
  into another mount namespace stay the files they were opened on, as on Linux.
  Mount propagation works: shared, slave, private and unbindable mounts, peer groups
  across namespaces and bind mounts, and `shared:`/`master:` in `mountinfo`.
  A pid recorded for a process that has since exited (`msg_lspid`, say) keeps its number
  inside a nested PID namespace, as Linux's `struct pid` does.
- **cgroups (`fs/cgroupfs.rs`, `kernel/cgroup.rs`):** one cgroup v2 hierarchy, mounted at
  `/sys/fs/cgroup` and mountable as `cgroup2`: `mkdir`/`rmdir` of cgroups, moving
  processes through `cgroup.procs` (with v2's delegation and no-internal-process rules),
  `cgroup.events`, `cgroup.kill`, `cgroup.freeze`, `cgroup.max.depth`/`max.descendants`,
  `cgroup.stat`, `cpu.stat`, `clone3`'s `CLONE_INTO_CGROUP`, cgroup namespaces rooted where
  they're made, and `/proc/<pid>/cgroup`. Three controllers are offered:
  - `pids`: `pids.max` stops `fork`.
  - `cpu`: `cpu.max` (with `cpu.max.burst`) is Linux's bandwidth control, holding a
    cgroup's tasks off the CPU once its quota for the period is used, with the throttling
    counts in `cpu.stat`; `cpu.weight` (`cpu.weight.nice`, `cpu.idle`) shares the CPU out
    as Linux's group scheduling does: a cgroup gets its weight's part beside what else is
    runnable at its level, and splits that among what's runnable in it. The share is
    worked out afresh before each pick, from the tasks runnable then, and applied as a
    task's virtual-runtime rate in the one flat run queue (no per-group queues).
  - `memory`: each page a process allocates (its own memory and page tables) is
    charged to its cgroup in the frame allocator, as Linux charges a page to the cgroup
    that faulted it in, and so is the page cache: each page of a file on a disk that a
    task reads or writes counts as `file`, charged to its cgroup (the data stays in the
    host's cache; what's kept is which pages are "in memory"). `memory.current`,
    `memory.peak` and `memory.stat` show it. Past `memory.max` the page cache is
    reclaimed first, then a page is refused and a task of the cgroup is killed, counted
    in `memory.events` (the whole cgroup with `memory.oom.group`). Lowering `memory.max`
    under what's in use reclaims, then kills the cgroup's biggest task, one at a time,
    until it fits, and the write returns once it does. Past `memory.high`, the overage is
    reclaimed, and what's left a task that allocates sleeps off on its way back to user
    space, as Linux's `calculate_high_delay` reckons (quadratic in the overage, at most
    2 s per 64 pages). Reclaim goes oldest first, as Linux's `shrink_node_memcgs` does:
    each cgroup scanned in proportion to what it holds beyond its effective
    `memory.min`/`memory.low` (worked out down the tree as Linux does), one under
    `memory.low` only when nothing else is left (a `low` event), one under `memory.min`
    never; the pool's size bounds the cache the same way. `memory.reclaim` reclaims on
    request (`EAGAIN` if there wasn't that much). There's no swap, so a process's own
    memory is never reclaimed. As a domain controller it follows v2's
    no-internal-process rule.
  - `io`: `io.max` (`rbps`, `wbps`, `riops`, `wiops`) holds a cgroup's I/O to a disk to
    those rates as Linux's `blk-throttle` does (an allowance reaching back 100 ms), the
    task waiting it out once the I/O is done; `io.stat` counts what was read from and
    written to each disk, here and below. A read the page cache answers isn't I/O, and a
    write is counted as it's made (Linux counts it at writeback). `io.weight` is kept and
    shown but, as on Linux without `io.cost.qos` set up, changes nothing.
- **Disks:** each host directory and filesystem image mounted is one of the VM's disks
  (`vda`, `vdb`, …, major 254) the size of what holds it, listed in `/proc/partitions`,
  `/proc/diskstats` (with its I/O), `/sys/block` and `/sys/dev/block`, and its files'
  `st_dev`; every other filesystem has an anonymous `0:N` device of its own, as on Linux,
  which `mountinfo` shows.

  Threaded subtrees work as on Linux:
  writing "threaded" to `cgroup.type` makes a cgroup join its parent's resource domain
  (the thread root, "domain threaded"), where a process's threads can be spread with
  `cgroup.threads` and only the threaded controllers (`cpu`, `pids`) can be enabled; a
  domain cgroup under a thread root is "domain invalid" and takes no processes, a thread
  moves only within its domain, and `cgroup.procs` of a threaded cgroup can't be read
  and its `cgroup.kill` isn't there to use (`EOPNOTSUPP`). `statfs` reports each
  filesystem's own magic, which is how tools find cgroup v2.
- **Signals:** a signal sent to a task that ignores it (and doesn't block it) is discarded
  as it's sent, and making a signal ignored drops it if pending, as on Linux.
- **Multicast:** UDP multicast between the VM's sockets in a network namespace (joining and
  leaving groups, `IP_MULTICAST_LOOP`/`ALL`, binding a group's address). It never leaves
  the VM.
- **Syscall policy (`policy::SyscallPolicy`):** the embedder's list of syscalls no guest
  task may make, by name or group (`@mount`, `@namespaces`, `@network`, `@debug`, `@clock`,
  `@keyring`), each failing with an errno or killing the process. It's checked before the
  guest's own seccomp filters and applies to every task, thread, child and exec. Denials
  are counted, the latest 1024 kept (`Kernel::denials`), and printed with
  `NIXVM_LOG_DENIALS=1`. Set with `SandboxBuilder::syscall_policy`, `Vm::set_syscall_policy`
  or `NIXVM_DENY_SYSCALLS` (`mount,@network:EACCES,ptrace:kill`); a rule that doesn't parse
  makes every syscall fail rather than none.
- **Environment:** a guest starts with a fixed environment plus what the embedder passes;
  nothing from the host's leaks in.
- **Tests:** `tests/guest_conformance.rs` runs the C programs in `tests/guest`, written to
  pass on real Linux too, on x86-64 (KVM, interpreter, SMP) and aarch64 guests, and
  contains the attacks; `tests/namespace_tools.rs` runs the
  real tools.

### Phase 10 — Portability backends (KVM + interpreter) & x86-64 guests  🟡 interpreters live; KVM/x86-64 runs real programs; KVM/arm64 not started

Second and third backends, and the second guest arch.

- `vcpu::kvm` — Linux. ✅ **x86-64 done for static programs** — a real
  statically-linked glibc binary (stock gcc output) runs end-to-end on
  hardware, TLS and all. Implemented exactly as planned, on the seam HVF
  proved: `kvm/{sys,vm,vcpu,mod}.rs`, gated
  `#[cfg(all(target_os = "linux", target_arch = "x86_64"))]`, hand-rolled
  `/dev/kvm` ioctl FFI (struct layouts pinned by a size test against the
  kernel ABI), one VM per backend. The guest runs at **CPL3 in long mode**
  over a control block of fixed identity page tables (guest VA == GPA over
  the low 4 GiB, 2 MiB pages) — x86-64 can't run paging-off like HVF's
  MMU-off EL0 trick, so the flat model is reproduced with tables instead.
  The `syscall`-trap is the univdreams-proven trampoline: `LSTAR` →
  `hlt; sysretq`, where the `hlt` exits to the host (`KVM_EXIT_HLT`, straight
  to userspace since no in-kernel irqchip exists) and the resumed `sysretq`
  drops back to CPL3 at the `rcx`/`r11` context `syscall` saved.
  `GuestMemory` maps in as one `KVM_SET_USER_MEMORY_REGION` slot from
  `host_base()`, re-issued on `backing_generation()` change (fork/execve) —
  the same reconcile the HVF vcpu does; `fork` clones regs+sregs+FPU into a
  sibling vcpu. `vcpu::select` probes and falls back to the interpreter
  (`NIXVM_INTERP=1` forces it), and unlike HVF the tests need no entitlement:
  they run under plain `cargo test` wherever `/dev/kvm` is accessible and
  skip themselves elsewhere, so `tests/x86_smoke.rs` now exercises real
  hardware on a KVM host. Follow-ups mirror HVF's: dynamic linking,
  multi-process slot multiplexing, EPT-driven COW via the `cow_fault` seam,
  and vcpu-id reuse (KVM never frees a vcpu until the VM dies, so a fork
  storm eventually hits the max-vcpu cap). **arm64 KVM is not started** —
  mirror the HVF EL0 + `svc`-trap setup (`KVM_ARM_VCPU_INIT`,
  exception/`HVC` exits) behind the same probe.
- `vcpu::interp` — software CPU (arm64 + x86-64 decode/execute), the
  no-acceleration fallback; the syscall gate is just another trap. **Live on
  both guest architectures.** The aarch64 interpreter (`src/vcpu/interp.rs`,
  ~3900 lines) covers move-wide/PC-relative addressing, add/sub/logical
  (immediate, shifted, extended, with flags), bitfield move + aliases,
  conditional compare/select, bit manipulation, compares, branches/`BL`/`BLR`/
  `RET`, load/store (immediate, unscaled/pre/post-index, register-offset,
  pair, exclusive/acquire-release), ARMv8.1 LSE atomics (`CAS`/`CASP`, `SWP`,
  `LD<op>`/`ST<op>`), and a growing slice of NEON/SIMD (`DUP`/`INS`/`UMOV`/
  `SMOV`, `LD1`/`ST1`, vector ALU/compare/shift, `ADDV`/`UADDLV`, vector FP)
  plus scalar FP (`FMADD`/`FMSUB`, `FSQRT`, `FRINT*`, `FCVT*` incl. half
  precision, `FMAX(NM)`/`FMIN(NM)`, `FCMP`/`FCCMP`/`FCSEL`, `SCVTF`/`UCVTF`,
  `FMOV`). The x86-64 interpreter (`src/vcpu/interp_x86.rs`, ~3300 lines)
  covers `MOV`/`MOVZX`/`MOVSX`/`MOVSXD`/`LEA`, the ALU group with full flags,
  `MUL`/`IMUL`/`DIV`/`IDIV`, `CMOVcc`/`SETcc`, `PUSH`/`POP`/`CALL`/`JMP`/`RET`/
  `LEAVE`, `Jcc`, `INC`/`DEC`, shifts, `XCHG`, `REP`-prefixed string ops,
  `SYSCALL`, and SSE/SSE2 (xmm regs, scalar+packed FP arithmetic/compare,
  int↔float conversions, packed-integer logic/compare). Both surface anything
  unimplemented as `Exit::IllegalInstruction` rather than silently
  misbehaving.
- **32-bit ARM guests (armv7/armv6)** ✅ **Alpine's `linux/arm/v7` build
  boots and runs** (busybox, `apk`, `sha256sum`, `awk`), in CI on every push
  (`tests/arm32.rs` through `Vm` and `Sandbox`, and `nixvm run --arch armv7`
  and `armv6`). Programs run as Linux/arm64 runs them: AArch32 EL0 tasks of
  an aarch64 guest (`EM_ARM` loading, the ARM EABI syscall table, ARM signal
  frames, `[vectors]` kuser helpers, `PER_LINUX32`'s `armv8l`). The CPU is
  the A-profile core of the `rsemu` crate (`vcpu::rsemu`, feature `rsemu`,
  in the release binaries): ARMv7-A, ARM and Thumb-2, VFPv3-D32.
  `vcpu::select_for` starts a guest whose PID 1 is `EM_ARM` (or whose image
  is `linux/arm`) on it without being asked; `NIXVM_INTERP=nixvm` opts out.
  Not done: NEON (not advertised in `AT_HWCAP`), the ARMv8 AArch32
  instructions (`lda`/`stl` and friends, crypto, CRC32), speed (rsemu
  interprets; no AArch32 on HVF/KVM, which would need an arm64 host whose
  CPU has EL0 AArch32), and mixed guests: the backend is picked once per
  VM, so a 64-bit PID 1 on HVF/KVM/nixvm's interpreter that `execve`s an
  ARM program gets `ENOEXEC` (`NIXVM_INTERP=rsemu` starts it on rsemu,
  which runs both).
- x86-64 guest ABI adapter: the syscall table is fully populated
  (`e1b1d6b feat(abi,bin): complete x86-64 syscall table`).
- **Exit criteria:** the Phase 4 and Phase 6 test suites pass on Linux/KVM and,
  more slowly, on the interpreter; an x86-64 Alpine root runs. Met for the
  interpreter (`tests/x86_smoke.rs` and the shared kernel test suite run on
  both `interp`/`interp_x86`), and `x86_smoke` now runs on real KVM wherever
  `/dev/kvm` is accessible (plus the backend's own trap/kernel-e2e tests).
  Outstanding: the multi-process suites on KVM, and an x86-64 Alpine root
  end-to-end (dynamic linking from Phase 5 blocks that — x86-64 TLS is done).

### Phase 11 — Image management & developer experience  ⬜ not started (API shape exists, fetch is a stub)

- `image` fetch: download Alpine squashfs from a mirror, verify by sha256 /
  minisign, cache under `~/.nixvm`, pin versions.
- Config file (`nixvm.toml`): mounts, env, limits, network policy, image.
- CLI polish (`cli` feature): `clap`, `--mount`, `--env`, `--net`, `--ro`,
  `--mem`, `--cpus`, `--timeout`; `tracing` logs; `nixvm pull`, `nixvm images`.
- Library API: stabilize `Sandbox`/`Config`; `stdin`/`stdout` wiring, exit codes
  and signals surfaced to the caller.
- **Exit criteria:** `nixvm run -- npm install` works from a clean machine with
  one command (auto-downloads the image); documented embeddable API.
- **Status:** `image::ImageRef`/`ImageStore` exist (naming convention, cache
  location via `NIXVM_CACHE`/`~/.nixvm`) but `ImageStore::ensure` only checks
  whether the file is already present locally — no download, no digest
  verification. There is no `nixvm.toml`. The `nixvm` binary is a small
  std-only arg handler (`run [--mem] [--workdir] -- <cmd>`, `shell`,
  `version`) — no `clap`, no `--net`/`--ro`/`--cpus`/`--timeout`, no `tracing`.
  `Sandbox`/`SandboxBuilder` (`command`, `work_dir`, `mem_bytes`,
  `prefer_interp`, `bind`/`bind_ro`) and `Sandbox::exec_elf` are the stable,
  working embeddable surface today; `Sandbox::run()` (the image-based path) is
  blocked on the fetch stub above.
- **Docker/OCI images (`oci` feature):** done. `oci::Pull` speaks the OCI
  distribution API (Bearer token and Basic auth, manifest lists picked by
  platform, attestation entries skipped, every blob and digest-named manifest
  verified) as a state machine that does no I/O, so the same code pulls
  natively (`oci::pull`, over `ureq` with the `fetch` feature, blobs cached by
  digest under the image cache) and in the browser (`wasm::ImagePull`, the page
  fetching). `docker save` output and OCI layouts load too. Layers (gzip, zstd
  or plain) are flattened by the OCI rules — whiteouts, opaque directories, a
  directory re-declared by a later layer keeping its place — into one tar that
  becomes an in-memory squashfs under a writable tmpfs. `Image::launch` works
  out `docker run`'s first process: entrypoint and Cmd with overrides, `argv[0]`
  on the image's `PATH`, environment, working directory, and the user from the
  image's `/etc/passwd`/`/etc/group` (`Kernel::set_creds`). PID 1 may be a `#!`
  script. Wired into `Vm::boot_image`, `Sandbox` (`RootSource::Oci`), the CLI
  (`run --image`, `--entrypoint`, `--user`, `pull`) and `wasm::Terminal`.
  Checked with alpine, debian, ubuntu, python, node, nginx (serving), bitnami
  (non-root), distroless and GHCR images, natively and on the wasm build.
  Ubuntu's root needed fstool's squashfs fixpoint fix (fstool 0.5.4); it runs,
  apt included, and CI pulls and runs it.
  In the browser (`oci-net` feature) the pull goes over the guest's network
  link instead of `fetch()`: `oci::net::NetPull` drives the same `Pull` over
  any `Egress` (the packet tunnel), doing DNS over its UDP, TLS with
  purecrypto (no `std` on wasm, so it never reads `SystemTime`; time from
  `crate::clock`) and HTTP/1.1 with redirects, never blocking — so no CORS
  and no proxy. The live demo pulls `?image=<name>` that way and boots it on
  the same link (checked in Chrome: alpine on arm64, python:3.12-alpine on
  x86-64).
- **Guest randomness:** `getrandom`, `/dev/random`/`/dev/urandom`,
  `AT_RANDOM` and the interpreter's `RDRAND` (and TLS) all come from
  purecrypto's `OsRng` (`crate::entropy`): the host OS natively, and in the
  browser its `purecrypto.random_get` import, which the page's shim
  (`web/public/purecrypto.js`) fills from `crypto.getRandomValues` into the
  memory nixvm hands it at start-up. Before, they were xorshift/LCG streams
  seeded from the clock (and `AT_RANDOM` was derived from argv), so guest
  keys and stack canaries were predictable.
  Left: hard links are written as copies (fstool's squashfs writer can't take
  one from a stream), and `docker run` niceties with no place here yet
  (volumes, published ports, healthchecks).

### Phase 12 — Hardening, performance, 1.0

- Fuzz the syscall surface (guest-pointer handling, path resolution, ELF/auxv).
- Differential testing vs a real Linux kernel for covered syscalls.
- Perf: reduce VM-exit cost, batch small syscalls, fast-path `read`/`write`, mmap
  copy-avoidance; benchmark `npm install`/`cargo build` vs Docker.
- Security review of the passthrough boundary and the syscall filter.
- Docs, examples, semver-stable `0.1`/`1.0`.
- **Exit criteria:** sustained real-world workloads (a full `npm ci`, a
  `pip install` with native builds) run correctly and within a target overhead
  of a native run.

---

## 3. Cross-cutting workstreams

Run continuously alongside the phases:

- **Testing:** golden static blobs (Phase 1+), an `strace`-style trace harness
  for parity, a corpus of real Alpine binaries, per-phase integration tests
  gated on the backend feature.
- **Observability:** an env-gated syscall trace (`NIXVM_TRACE`), and the
  `Kernel::unsupported()` ledger so "what's missing to run program X" is always
  answerable.
- **CI:** the interpreter backend makes syscall tests host-independent, so
  `cargo test` (253 unit + 8 integration tests + 1 doctest) needs no
  hypervisor and runs anywhere. The only GitHub Actions workflow today
  (`.github/workflows/pages.yml`) builds and deploys the wasm demo on push to
  `main`; a build+clippy+test matrix across macOS/arm64 and Linux/x86-64, and
  an MSRV (1.95) job, have not been set up yet.

### Browser demo (wasm)  ✅ shipped (in a smaller shape than first planned)

A zero-install *try-before-you-install* page running entirely client-side on
the software interpreter — nothing touches the visitor's machine. It doubles
as (a) a **host-independent correctness oracle** — the same syscall engine as
the native build — and (b) a **compile-time check** that the portable path
leaked no host dependencies (if it builds for wasm, the `cfg`/feature
discipline held).

- **Target:** `wasm32-unknown-unknown`, `interp` backend only (no HVF/KVM in a
  browser); `TmpFs`/`DevFs`/`ProcFs`/`SysFs` only — no `Passthrough` (`cfg`-ed
  out on wasm32) and no squashfs-backed Alpine root yet (the demo takes a
  user-picked static ELF, not a full rootfs).
- **What it actually is today:** `src/wasm.rs` exposes one `#[wasm_bindgen]`
  function, `run_elf(bytes: &[u8]) -> String`, that loads a static ELF the
  visitor picks, runs it to completion on the aarch64 interpreter, and returns
  its captured stdout/stderr/exit-code as JSON; `web/index.html` is a single
  static page (file picker + `<pre>` output, no xterm.js, no interactive
  shell) that calls it. Not yet the "real Alpine shell in a browser tab"
  originally envisioned — that needs the squashfs-into-wasm and a real pty,
  neither of which exist yet.
- **Delivery:** built (`wasm-pack build --target web --no-default-features
  --features wasm -- --lib`) and deployed by **GitHub Actions → GitHub
  Pages** (`.github/workflows/pages.yml`) on every push to `main` that touches
  `src/`, `web/`, or the manifest.
- **Depends on:** the interpreter + `TmpFs`/`DevFs`/`ProcFs`/`SysFs` — *not* on
  HVF. The sequencing question in §4 is resolved: the demo shipped ahead of
  the full Phase 10 backend, as a static-ELF-runner rather than a full shell.

### GPU acceleration (virgl → GLES 3.0 / WebGL2)  🟡 phases 1–2 done: the guest's Mesa renders on the host GPU natively and with WebGL2 in the browser demo — OpenGL ES 3.0 and desktop OpenGL 3.3 core/compat (3.2 on WebGL2 without dual-source blending)

Optional (`--features gpu`, off by default) and opt-in at run time
(`NIXVM_GPU=egl|log|null`, or `Terminal::attach_webgl2(gl)` in the browser);
without both, no node appears and nothing changes.

**Route.** The guest runs stock Mesa; nixvm is the virtio-gpu "host". Mesa's
`virgl` Gallium driver talks to `/dev/dri/renderD128` with the virtgpu ioctls,
nixvm decodes the virgl command stream (virglrenderer's protocol) and replays
it on GLES 3.0. This was chosen over the alternatives because it needs nothing
in the guest but distro packages, and GLES 3.0 is exactly what WebGL2 offers:

- *Venus (Vulkan) / gfxstream* — a Vulkan host API the browser lacks
  (WebGPU differs enough that it would be a second translator).
- *Translating the guest's GL directly (an LD_PRELOAD'd libGL forwarding
  calls)* — needs a custom guest library and an RPC per call; virgl batches.
- *Zink-on-Venus* — two translation layers for no gain at this level.

**Guest view.** `src/gpu/nodes.rs` mounts (only when attached) `/dev/dri/
renderD128` (char 226:128) and the sysfs pieces libdrm walks: `/sys/dev/char/
226:128` → `/sys/devices/pci0000:00/0000:00:02.0/drm/renderD128`, the PCI
function's `vendor`/`device` (`0x1af4`/`0x1050`), `config`, `subsystem` →
`…/bus/pci`, `/sys/class/drm`. Mesa's loader then maps the PCI id to
`virtio_gpu` with no environment overrides.

**Kernel side** (`src/kernel/drm.rs`, an `Fd::Drm` open file):
`DRM_IOCTL_VERSION` (`virtio_gpu` 0.1 — minor 1 tells Mesa execbuffers
return fence fds), `GET_CAP` (PRIME import+export), `GEM_CLOSE`, `GET_UNIQUE`,
`PRIME_HANDLE_TO_FD`/`FD_TO_HANDLE`; virtgpu
`GETPARAM` (3D features, capset-query fix, capsets 1+2; no blobs, no context
init), `GET_CAPS`, `CONTEXT_INIT`, `RESOURCE_CREATE`, `RESOURCE_INFO`, `MAP`,
`EXECBUFFER`, `TRANSFER_TO_HOST`/`FROM_HOST`, `WAIT`. A GEM object is a
shared-memory `FileObj` of guest frames (the resource's backing); `MAP` hands
out `handle << 32` and `mmap` of the node at that offset maps the object like
a memfd. The device answers synchronously, so `WAIT` never waits, and the
fence an execbuffer returns (`VIRTGPU_EXECBUF_FENCE_FD_OUT`) is an
`Fd::SyncFile` signalled from the start: `poll` readable,
`SYNC_IOC_FILE_INFO` signalled with its timestamp, `SYNC_IOC_MERGE` a new
one; an in-fence has nothing to wait for. They exist for what they make
Mesa do: offer `EGL_ANDROID_native_fence_sync` (below, Chromium).
PRIME exports an object as an `Fd::DmaBuf` — a real descriptor (SCM_RIGHTS,
fork, `mmap` of the object's pages, `fstat` size and one inode per buffer,
`lseek(SEEK_END)`, `DMA_BUF_IOCTL_SYNC`) holding its own resource
reference, so the object outlives `GEM_CLOSE` until its last descriptor
goes; exporting twice gives the same buffer, importing gives the file's
existing handle. `Kernel::served_gpu_resource` maps a descriptor a
compositor received back to its resource.

**Display** (`src/display/dmabuf.rs`): with a GPU attached the built-in
compositor offers `zwp_linux_dmabuf_v1` v4 — feedback naming renderD128 as
the main device, AR24/XR24/AB24/XB24 × LINEAR/INVALID from a format table
next to the socket (v3 format/modifier events for older binds), params
validated as the protocol says, `create`/`create_immed`. The GPU sits
behind a narrow `GpuFrames` trait, so without `gpu` the compositor builds
and offers no dmabuf. Mesa's Wayland EGL platform needs nothing more: `es2gears_wayland`,
`weston-simple-egl` and GTK3's GL area (desktop GL 3.2 core since the GL
3.3 work; `GDK_GL=gles` before) render on the virtual GPU and show, matching llvmpipe
(two renderer bugs that only window-system buffers hit were fixed on the
way: culling under the flipped viewport, and `gl_FragCoord.y`).
`tests/gpu_display.rs` (skips without host EGL) has a raw-wire client
clear a texture with virgl, export it with PRIME and share it; the frame's
pixels are checked.

**Compositing on the GPU** (`src/display/compose.rs`, `src/display/gl.rs`).
How a frame is made sits behind `display::compose::Compositor`: the
protocol side hands it each surface's new pixels at commit (`write` for
`wl_shm` damage, `write_gpu` for a dma-buf) and a frame's draw list
(`render`: surfaces bottom to top, then the cursor); the embedder reads the
frame (`read`) or has it shown (`present`). `Software` is the CPU
compositor as before. With a GPU attached the display switches to
`GlCompositor` (`NIXVM_DISPLAY_GL=0` keeps the CPU one), which draws in the
host GL context the guest renders in, reached through
`GpuDevice::with_gl` (backend + a resource → host texture lookup; the
renderer re-applies its own state afterwards). Each surface is an RGBA8
texture: `wl_shm` damage is uploaded, a dma-buf's damaged box is copied in
with `glBlitFramebuffer` — GPU to GPU, so the client still gets its buffer
back at once, as with shared memory, but nothing is read back per commit.
A frame is drawn into a framebuffer texture (row 0 at the top) by a
texelFetch shader using the CPU compositor's integer nearest-neighbour
mapping, blended `ONE, ONE_MINUS_SRC_ALPHA`; the CPU `over` now rounds
exactly (`round(c·(255−a)/255)`, what a GPU blender does), so the two give
identical pixels — a unit test (`display::gl`) composites translucent,
scaled, clipped and partially rewritten surfaces both ways on the host's
EGL and compares every byte. Natively the frame is read back only when the
embedder takes one (`Display::frame`/`png`), and only the region that
changed since its last read (damage from the draw lists and content
versions); in the browser it is never read back (below). At 1024×768
fullscreen, unthrottled (`vblank_mode=0`, RTX 5080 host): es2gears ~2500
FPS (was ~580 with a 3 MB `glReadPixels` per commit; ~340 on
llvmpipe/`wl_shm`), weston-simple-egl `-b` ~2250 (was ~690; ~530);
peglgears offscreen does ~25k. Chromium's spinning-box page also stopped
tearing (the read-back raced the next frame).
Chromium (`--ozone-platform=wayland`, Alpine 3.22's 14x): with GPU
compositing it allocates its window buffers on the render node (GBM,
`R8G8B8A8` resources with scanout|shared binds, 1280×1024 with a
`wp_viewport` source, later 1024×768), imports them with
`create_immed` and commits them with damage: everything shows — tab
strip and toolbar (rounded CSD frame), web content rasterized on the GPU,
WebGL, CSS `filter: blur()`, `backdrop-filter`, opacity and rounded-clip
layers, static pages and animations alike. It didn't until the render node
returned fences: the browser's own frame came out transparent black and a
static page (one with a filter looked like the culprit) blank. The cause
was not render passes at all: Mesa's virgl keeps commands in the guest
until a flush, and Chromium flushes a frame only by asking for an
`EGL_ANDROID_native_fence_sync` fence — which Mesa offers only when
execbuffers can return fence fds. Without it the GPU process committed
each buffer to Wayland with its commands still in the guest (a trace:
dozens of commits of the window buffers, one execbuffer every few frames,
and after the window settled at 1024×768 a fresh buffer committed that no
command ever drew into); the compositor copied what the buffer held then.
Animated content was redrawn, and so caught up, a frame late; anything
drawn once (the toolbar, a static page) stayed as the buffer had been.
`tests/guest/gpu_fence.c` checks the mechanism: two contexts (separate
command streams, as the GPU process and a compositor), one renders into a
GBM dma-buf and takes a native fence without flushing, the fence polls
signalled, and the other reads the finished frame; then it waits on the
fence as an in-fence (merged). With `--disable-gpu-compositing`, **WebGL 2**
renders on the virtual GPU (`WebGL 2.0 (OpenGL ES 3.0 Chromium)` / `ANGLE
(Mesa, virgl (nixvm GLES 3.0), OpenGL ES 3.0)`, MAX_SAMPLES 8, antialiased
canvas): it was WebGL 1 only until real multisampling — ANGLE wants 4
samples on every ES 3.0 renderbuffer format — and 64 vertex output
components came.

**Capset** (`src/gpu/caps.rs`), per backend: `virgl_caps_v2` starting from
what virglrenderer reports for a GLES 3.0 host (`VIRGL_CAP_HOST_IS_GLES`,
`host_feature_check_version` 15, the formats of `src/gpu/format.rs` — BGRA
stored as RGBA and swapped on transfer —, 13 constant buffers, 4 render
targets, 4 stream-out buffers, GLES 3.0 minimum limits) and going past it:
virglrenderer stops at GLSL 130 on GLES 3.0 (desktop GL 2.1 for the guest);
nixvm offers **GLSL 330** plus independent blend enables, conditional
rendering, timer queries, multisampled textures, depth-clip disable, texel
buffers (up to 1 M elements) and the host's sample count (≤ 8), and
emulates each where GLES 3.0 lacks it (below). Mesa then offers **OpenGL ES
3.0** and **desktop OpenGL 3.3 core and compatibility**. What can't be
emulated follows the backend's `HostCaps` (`GpuBackend::host_caps`: the EGL
extension string, WebGL `getExtension`): dual-source blending
(`EXT_blend_func_extended`; GL 3.3 needs it, without it Mesa stops at 3.2),
per-buffer blend functions (`draw_buffers_indexed`, GL 4.0's), 16 varyings
(GLES promises 15; Chromium wants 16 for WebGL 2). `NIXVM_GPU_GLES30=1`
ignores the host's extensions, to run every fallback. How Mesa's version
checks map onto caps (and why `max_samples == 1` "fake MSAA" would have
sufficed for GL 3.3 but not for ANGLE) is in the commit that did it.

**Emulated on GLES 3.0** (`src/gpu/renderer.rs`, `glsl.rs`):
- *Texel buffers*: a buffer's sampler view is a 2D texture 4096 texels wide,
  refilled from the buffer's shadow when it changed; `TXF`/`TXQ` on
  `BUFFER` fetch from it.
- *Sampler-view swizzles* in the shader (WebGL2 has no `TEXTURE_SWIZZLE`;
  luminance/alpha formats, `GL_TEXTURE_SWIZZLE_*`), `X8` views read alpha 1.
- *Multisampling*: a resource with samples is drawn in a multisampled
  renderbuffer and resolved into its texture before being sampled
  (`2D_MSAA` fetches read the resolve), blitted or read back.
- *Transform feedback* runs: the vertex shader is run again over the
  draw's vertices as points, rasterizer off, capturing every stream output
  bit-exactly; primitives are assembled on the CPU (strips, fans, loops,
  indices, restarts, instances) and each output scattered into its target
  at its offset — what GLES 3.0's own capture can't express. Feeds
  `PRIMITIVES_GENERATED/EMITTED`.
- *Per-buffer blend* (indexed calls when the host has them, else buffer 0's
  for all), *dual-source* factors and `layout(index = 1)`, *depth clamp*
  (`EXT_depth_clamp`, else z clamped in the vertex shader), *user clip
  planes / `gl_ClipDistance`* (varyings + discard), point size from the
  rasterizer, BGRA and 10/10/10/2 vertex formats (Mesa sends any plain
  format), timer queries from the host clock, conditional rendering as
  "always draw" (occlusion queries report passing, as virglrenderer's GLES
  path does).

**Protocol subset** (`src/gpu/virgl.rs`): object create/bind/destroy for
blend, rasterizer, DSA, shader (incl. split across commands), vertex
elements, sampler views/states, surfaces, queries; viewport, framebuffer,
vertex/index/constant/uniform buffers, sampler views/states, stencil ref,
blend colour, scissor, clear, `DRAW_VBO`, `RESOURCE_COPY_REGION`, `BLIT`,
`RESOURCE_INLINE_WRITE`, sub-contexts, queries, stream-output targets and
shaders' stream-output info, clip state, render conditions. Unknown
commands are logged and skipped. Indexed draws start where the index
buffer's offset points (Mesa folds `start` into it; adding it again broke
every display-list / vertex-array app drawing from a nonzero first index
until the GL 3.3 work found it with eglgears).

**Shaders** (`src/gpu/tgsi.rs`, `src/gpu/glsl.rs`): TGSI text (what virgl
sends) → GLSL ES 3.00, translated per vertex+fragment pair at first draw
(GLSL ES needs matching interpolation qualifiers, and integer vertex inputs,
flat shading and colour-buffer types are draw-time state, so they key the
program cache). Registers are `vec4` words with integer ops through bit
casts, as in TGSI; constants are `uvec4` uniforms / std140 blocks. Covers
float/int/uint ALU, comparisons, control flow, `TEX/TXP/TXB/TXL/TXD/TXF/TXQ`
on 1D/2D/3D/cube/array/shadow/buffer/multisample targets, `KILL`,
derivatives — what es2gears, fixed function, GLSL 330 core and typical
GLES 2/3 shaders compile to. Geometry and tessellation shaders are refused
(draw skipped, logged): GLES 3.0 / WebGL2 have none.

**Backend trait** (`src/gpu/backend.rs`): one push-back on the brief —
`GpuBackend` is the *GLES 3.0 call surface* (create buffer/texture/program,
attrib pointers, blend/depth state, draw, read pixels …), not a Gallium-level
"create context/resource/shader/draw" API. Both real backends are GLES 3, so
translating Gallium state to GL (`src/gpu/renderer.rs`: viewport y-flip via
`nx_flip_y`, winding, base-vertex via attribute offsets, index buffers via a
host-only element buffer because WebGL forbids sharing them, BGRA, …) is
written once and every backend stays a thin 1:1 map:

- `egl` (native): `dlopen`s `libEGL.so.1` + `libGLESv2.so.2`, surfaceless
  (`EGL_PLATFORM_SURFACELESS_MESA`, else the first `EGL_EXT_platform_device`
  device), context made current around each batch since guest ioctls arrive
  on any CPU thread. Nothing is linked; a host without GL simply has no `egl`.
- `webgl` (wasm): `webgl.js`, shipped as a wasm-bindgen snippet, holds a
  `WebGL2RenderingContext` and object tables; Rust passes integers. No
  `web-sys`.
- `Recorder`: records calls (tests; `NIXVM_GPU=log` prints them).

A state cache (`src/gpu/cache.rs`) sits in front of whichever backend:
the renderer still applies the full Gallium state per draw, and calls that
would set what is already set never reach the host (global state, bindings,
per-texture parameters, per-framebuffer attachments, per-VAO attributes,
per-program uniforms; deleting an object forgets whatever named it). The
display's GL compositor goes through it too. peglgears: 53 host calls a
draw → 5.

**Evidence.** On an Alpine 3.22 root with `mesa-dri-gallium` (Mesa 25.1.9),
`eglinfo -p surfaceless` reports `virgl (nixvm GLES 3.0)`, OpenGL ES 3.0;
`tests/guest/gpu_triangle.c` passes; `tests/guest/gpu_scene.c` (es2gears'
own lighting shader, indexed + depth-tested, a textured blended quad with a
uniform block, a scissored clear) matches llvmpipe within 1 on every pixel;
`tests/guest/gpu_gl33.c` — a desktop GL 3.3 core context, one tile per
emulated feature (texel buffer, swizzles, BGRA/2_10_10_10 vertices,
dual-source blend, clip distances, depth clamp, instancing, glPointSize,
per-buffer blend/colour mask, 4× MSAA resolved by a blit, a multisampled
texture fetched, transform feedback from a strip drawn back, conditional
render) — matches llvmpipe within 1 on every pixel and prints the same
captured values and query results (with `NIXVM_GPU_GLES30=1` / GL 3.2 only
the per-buffer blend tile differs, as expected). `eglgears_wayland`
(compat-profile fixed function, display lists) is identical to llvmpipe.
`peglgears` runs at ~34k FPS (it was ~27k before the state cache and
cheaper hashing) against llvmpipe's ~1.1k (RTX 5080 host). Unit
tests cover the ioctls (through real syscalls: open, ioctl, mmap,
transfer round trip), capset (per host), TGSI parsing, GLSL generation
(texel buffers, swizzles, MSAA fetches, dual-source outputs, clip planes,
stream outputs, depth clamp), primitive assembly, the state cache, the
decoder on a recorder (MSAA resolve, indexed blend, capture pass, index
offsets), and a draw on the host's GL when present.

**In the browser** (`?gpu=1` or the demo's gpu toggle; `web/README.md`).
With the display on, the page gives `attach_webgl2` a context on the
display pane's own canvas, so nixvm composites the guest's windows there
on the GPU and `display_present` blits each frame onto it: no read-back,
no pixels crossing into JS (es2gears at 640×400 on SwiftShader: showing a
frame costs ~0.02 ms, against ~0.5 ms for read-back + `putImageData`,
~54 frames/s shown; `web/scripts/display-check.mjs` measures it). Without
the display the context is on a hidden 1×1 canvas. `es2gears_wayland`
*without* the GPU used to die on the page ("Segmentation fault", or an
EGL error): llvmpipe ran the browser's 256 MiB of guest RAM dry, and a
store the frame allocator couldn't back came out as a fault at address 0;
the browser's guest now has 1 GiB (committed by the browser only as it is
touched). Such an exhaustion is now what Linux makes of it, an
out-of-memory kill: the task gets `SIGKILL` and stderr says
`nixvm: out of memory: killed pid N (comm): no guest RAM left for its page
at …` (the interpreter used to blame address 0: its frame-allocation
error carried no address). In headless
Chromium (WebGL2 on SwiftShader, no GPU), on the interpreter: the stock
demo's Alpine 3.20 takes `apk add mesa-dri-gallium mesa-utils` over the
tunnel in ~5½ min and `eglinfo` shows virgl / GLES 3.0 (Mesa 24.0.9);
`gpu_triangle` is within 1/255 of the native egl render, `gpu_scene`
identical but for 4 edge/depth-tie pixels of 12288, and
`tests/guest/gpu_formats.c` (every renderable colour format read back)
matches llvmpipe byte for byte. `peglgears` (300×300, pbuffer): ~305 FPS on
WebGL2 vs ~10.5 FPS on llvmpipe in the same tab (shader cache warm; the
first llvmpipe run spends ~29 s JIT-compiling: 0.07 FPS). `es2gears_wayland`
on the display (928×480) shows ~35 frames/s. What WebGL2 rejected, fixed:
toggling `PRIMITIVE_RESTART_FIXED_INDEX` (always on: indices at the type's
maximum are widened when a draw has restart off), `glReadPixels` outside the
few guaranteed format/type pairs (read canonically, then packed:
`Format::read_as`/`pack_read`), float render targets
(`EXT_color_buffer_float` enabled). `web/scripts/gpu-check.mjs` repeats the
picture comparison headlessly, `gpu_gl33` included: SwiftShader's WebGL2
has `OES_draw_buffers_indexed` but no `WEBGL_blend_func_extended`, so the
guest gets **desktop GL 3.2** core/compat there and the test runs its GL
3.2 variant, matching the native render within 1. peglgears stays ~310 FPS
in the tab: the interpreter running Mesa is the bound, not WebGL calls.

**Not yet / phase 2.**
1. *WebGL2 left:* context loss is only reported; GL errors aren't checked
   per call; everything runs on the page's thread.
2. *Display:* the GL compositor copies a dma-buf into the surface's texture
   (cheap, but a copy): sampling the client's buffer in place needs holding
   it until it's replaced, as real compositors do. Only frame-level damage
   is tracked (a changed surface damages its whole area). No explicit sync
   (`wp_linux_drm_syncobj_v1`, `zwp_linux_explicit_synchronization_v1`) nor
   dma-buf sync-file export/import: implicit sync is trivially right on a
   synchronous device — once the client has flushed (render-node fences,
   above).
3. *Coverage:* geometry/tessellation shaders and GLES 3.1 (compute, SSBOs,
   images) — possible natively on a GLES 3.1+ host (the capset is per
   backend already), never on WebGL2; real occlusion counts (GLES has
   `ANY_SAMPLES_PASSED` only) and so real conditional rendering;
   per-buffer blend without indexed blend state (a draw per state group
   would do it); first-vertex provoking (`WEBGL_provoking_vertex` /
   none on GLES); a vertex shader using all 16 varyings plus emulated clip
   planes overflows GLES's 15/16; `TXQ` level counts; compressed formats
   beyond what Mesa decodes.
4. *Performance:* buffers keep CPU shadows (index uploads, texel buffers and
   stream output read them); upload index ranges once, and consider
   `VIRGL_CAP_TRANSFER`/blob resources to cut ioctls.
5. *Robustness:* the guest controls command contents; sizes are checked, but
   GL resource exhaustion and per-guest accounting against memory limits
   (host textures aren't charged to the guest yet) need limits.

---

## 4. Key risks & open questions

| Risk / question                                                                 | Approach |
| ------------------------------------------------------------------------------- | -------- |
| **HVF syscall-trap ergonomics** — cleanest way to trap `svc` at low overhead.   | ✅ **Resolved (Phase 1).** Guest at **EL0 + a minimal EL1 stub** (`hvc #0` in every vector slot) — `svc` traps to the stub, which `hvc`s out to the host; `set_syscall_ret` emulates the `eret`. Chosen because an EL0 `svc` traps to EL1 (`VBAR_EL1`), never straight to the host. Exit-cost measurement is a later optimization. |
| **Address-space model** — one flat guest AS per process; how to isolate procs.  | ⏳ **Partially resolved; guest paging is the endgame.** `GuestMemory` is **one contiguous host allocation per process** (`vcpu::region`), and today the hardware backends multiplex a **single guest-physical window** by re-issuing the mapping when `backing_generation()` changes (remap-on-context-switch). That is correct but serial-only: two processes can never be resident at once (both want the same guest-physical addresses), every switch pays a full slot/stage-2 invalidation, and cross-process SMP is impossible. The fix is what a real kernel does — **per-process guest page tables**: each process's flat VA range translates to its own disjoint guest-physical window, all processes stay mapped simultaneously, and a context switch is just a `CR3` write (x86-64) / `TTBR0` write (arm64 stage 1). x86-64 KVM is already positioned for it — the guest runs with paging *on* over fixed identity tables, so this is "N sets of tables instead of one", and it also unlocks per-page W^X and lazy fault-driven COW via PTE permissions (with EPT/stage-2 driving the existing `cow_fault` seam). On HVF the equivalent is either stage-1 tables (guest MMU on) or per-process IPA windows with MMU off. The interpreter needs none of this — it isolates by holding a distinct `GuestMemory` per process. |
| **Signals on a trap-only model** — delivering async signals to guest threads.   | Interrupt the vcpu (`Exit::Interrupted`), push a signal frame, redirect PC — mirrors univdreams' `deliver_signal`. |
| **Networking fidelity** — userspace TCP/IP vs host passthrough.                  | `smoltcp` NAT by default for isolation; opt-in host passthrough under policy. |
| **Passthrough/hole escape** — a host symlink inside a shared path, or a TOCTOU swap of a component for a symlink by a concurrent thread, redirecting a lookup *outside* the mapped directory. | ✅ **Resolved.** `fs::passthrough` resolves every lookup component-by-component from a dirfd on the mount root with `O_NOFOLLOW`; a symlink's target is read and re-spliced into the walk (re-anchored so absolute targets and `..` chains can't climb above the root); the final syscall is always issued directly against `(parent_dirfd, name)` so a last-instant swap fails safely instead of redirecting. See README's `unsafe` policy note and `src/fs/passthrough.rs`'s tests. |
| **Read-only paths inside a writable mount** — keeping `.git/hooks` or a config file out of the guest's reach in a project mounted read-write, which a read-only mount on top can't do (`mv .git g`, write, `mv g .git`). | ✅ **Resolved.** `Passthrough::protect(paths)` (`src/fs/protect.rs`): checked on the path the confined walk actually resolved, so symlinks and case variants can't get around it; protected paths and their ancestors can't be renamed or removed, nothing can be renamed or linked onto them, a missing one can't be made, protected files can't be hard-linked. `EROFS` in a protected path, `EPERM` around one. |
| **Performance of the trap-per-syscall model.**                                  | Benchmark continuously from Phase 1; fast-path hot syscalls; the point of comparison is Docker/gVisor, not a bare VM. Not yet benchmarked. |
| **Demo-vs-native sequencing** — the interpreter sits at Phase 10, but the browser demo needs only it + a minimal fs (not HVF). | ✅ **Resolved as planned.** The interpreter and `TmpFs`/`DevFs`/`ProcFs`/`SysFs` were pulled forward as an early, standalone milestone (`src/wasm.rs` + `web/` + CI Pages deploy), decoupled from HVF/KVM and from the full Phase 4 squashfs pipeline — see the Browser demo section above. |

---

## 5. Definition of done (v1.0)

From a clean machine, one command — `nixvm run -- npm install` — downloads a
minimal Alpine image on first use, runs the install inside an isolated Linux
userland with the current directory at `/work`, enforces memory/CPU/network
limits, writes results back to the host cwd, and exits with the guest's status —
on macOS/arm64 (HVF) and Linux (KVM), with a software fallback everywhere else.
