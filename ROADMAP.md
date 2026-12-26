# nixvm — Roadmap

nixvm is a portable, VM-style sandbox that runs a **real Linux userland by
emulating Linux syscalls directly**: no guest kernel, no device or interrupt
emulation. This document is the plan and its status: the architecture, the
phases with their exit criteria, the cross-cutting work, the risks, and the
definition of done.

Each area says in a few lines what works, then lists what is still open. How a
feature works and how to use it is in the [README](README.md) and in `docs/`:
[snapshots](docs/snapshot.md), [managing a running guest](docs/control.md),
[network](docs/network.md), [disks](docs/qcow2.md), [Docker](docs/docker.md),
[GitHub Actions workflows](docs/actions.md),
[graphics](docs/graphics.md), [software CPUs](docs/rsemu-parity.md),
[Darwin guests](docs/darwin.md) and the
[update benchmark](docs/update-benchmark.md).

Status marks: ✅ done (what remains is listed under *Open*), 🟡 partly done,
⬜ not started.

---

## 1. Architecture

### 1.1 The core idea

A traditional VM boots a guest kernel and emulates hardware. nixvm does neither.
It runs guest *user* code (busybox, apk, node, dockerd, …) at the lowest
privilege level, on the host CPU through KVM or Hypervisor.framework or on a
software CPU, and when that code makes a system call (`svc #0` on arm64,
`syscall` on x86-64, `int $0x80` or the vDSO's fast entry for i386 programs)
control **traps out to the host**. nixvm's Rust "kernel" services the call
(files, memory, processes, signals, sockets) in userspace, then resumes the
guest. This is the [gVisor](https://gvisor.dev/) model, implemented in Rust.

```
        guest process (Linux userland, ring 3 / EL0)
                   │  svc #0 / syscall  →  TRAP (VM exit)
                   ▼
     ┌───────────────────────────────┐
     │  nixvm kernel  (crate: nixvm) │
     │  ── syscall dispatch ──────────│   services the call against:
     │  tasks · fds · mm · signals · …│     · fs::MountTable  (files)
     └───────────────────────────────┘     · vcpu::GuestMemory (mem)
                   ▲  set return reg, resume
                   │
        run again via vcpu backend (KVM / HVF / rsemu)
```

### 1.2 Modules (single crate, `nixvm`)

| Module | Responsibility |
| ------ | -------------- |
| `abi` | The Linux ABI as data: `Errno`, per-arch syscall tables (x86-64, i386, aarch64, ARM EABI) decoded to `Sysno`. |
| `vcpu` | The `Vcpu`/`Backend` traits and the backends (`kvm`, `hvf`, `rsemu`); `GuestMemory` (per-process page tables over one physical pool); the vDSOs. |
| `loader` | ELF loading (static, static-PIE, `PT_INTERP`; 64-bit, i386, 32-bit ARM), initial stack and auxv. |
| `fs` | `MountTable` and the `MountFs` backends: tmpfs, overlay, host passthrough, squashfs/ext4/qcow2 through `fstool`, procfs, sysfs, devfs, cgroupfs, AzusaOS packages, URL files. |
| `kernel` | The syscall engine: tasks and the scheduler, signals, descriptors, IPC, sockets and egress, namespaces, cgroups, ptrace, seccomp, device nodes (KMS, evdev, ALSA, DRM render node, NVIDIA), snapshot capture and restore. |
| `snapshot` | The snapshot container, its records, and reports read without restoring. |
| `image`, `oci` | Root images: OCI registry pulls, `docker save` and OCI layout archives, layer flattening, the on-disk cache. |
| `actions` | `nixvm actions`: GitHub Actions workflow files read (YAML, `${{ }}` expressions, matrices) and their jobs run, each in a VM from an OCI image, steps as processes of it through the control interface. |
| `sandbox`, `vm` | `Sandbox` (run one command), `Vm` (a guest the embedder drives), the control socket, restore. |
| `display`, `console`, `vnc`, `gpu` | The built-in Wayland compositor, the console interface (screen, input, clipboard, sound), the VNC server, the virgl renderer. |
| `tunnel` | Guest sockets over a packet tunnel (pktkit's userspace TCP/IP). |
| `azusa`, `oneshot`, `nvidia` | AzusaOS roots, the one-shot tools, the NVIDIA host probe. |
| `darwin` | Mach-O loading and the Darwin ABI (feature `darwin`). |
| `limits`, `policy`, `resources`, `env` | VM-wide limits, the embedder's syscall policy, live CPU and memory changes, the `NIXVM_*` settings. |
| `update` | Self-update of the binary and live update of a running VM. |
| `wasm` | The browser entry point. |

Design rules:

- **Engine/adapter split.** Handlers are written once against the normalized
  `Sysno` and the `Vcpu`/`GuestMemory`/`MountFs` traits. The guest architecture
  and the backend are invisible to handler code; a Darwin task's calls are
  translated to the same handlers at the boundary.
- **`unsafe` stays at the host boundary**: the hypervisor FFI, guest RAM
  mapping, raw host calls (the `oscall` crate on Linux and macOS), the EGL
  loader and the NVIDIA proxy.
- **One crate, optional parts behind features**: `fstool`, `targz`, `oci`,
  `fetch`, `images`, `tunnel`, `oci-net`, `apkg`, `gpu`, `vnc`, `darwin`,
  `wasm`. `hvf`, `kvm`, `interp` and `rsemu` are kept as no-ops: the hardware
  backends are compiled by target and the software CPUs are in every build.
- **Read-only-by-default filesystems.** `MountFs` requires only `stat`,
  `read_at` and `readdir`.
- **The library reads no environment variables.** The `NIXVM_*` switches belong
  to the binaries (`nixvm::env`).
- **No images of nixvm's own.** A root is an official OCI image pinned by
  digest, a host directory or image file, or AzusaOS packages.

### 1.3 Default sandbox layout

```
/               overlay: the read-only root (host directory, squashfs or OCI
                image) under a writable tmpfs. With no root given: the CLI's
                `run` and `shell` take the official Alpine image, the library
                (and `--empty-root`) a bare tmpfs
/work           the host's current directory, read-write (--workdir-ro:
                read-only; not with --no-workdir)
/tmp            tmpfs
/proc, /sys     synthesized; cgroup v2 at /sys/fs/cgroup
/dev            devtmpfs (null, zero, random, tty, ptmx, /dev/pts, /dev/shm, …)
```

Binds (`-v host:guest[:ro]`), qcow2 disks, URL files and the embedder's own
filesystems mount on top (`Sandbox::build_mounts`). In `/work` and in a
writable bind, nixvm's own cache directory is read-only.

### 1.4 Backend and guest matrix

| Host | Backend | Guests | Status |
| ---- | ------- | ------ | ------ |
| Linux x86-64 | KVM | x86-64 Linux, including i386 programs | ✅ |
| macOS arm64 (codesigned binary) | Hypervisor.framework | AArch64 Linux; Darwin arm64 and arm64e (feature `darwin`) | ✅ |
| Linux arm64 | KVM | AArch64 | ⬜ not started |
| any host, and the browser (wasm32) | rsemu | x86-64 and i386; AArch64; ARMv7/ARMv6 programs in an AArch64 guest; Darwin arm64 | ✅ |

A VM picks one backend at start: hardware when it matches the guest and is
usable, else rsemu. `NIXVM_INTERP=1` forces rsemu.

---

## 2. Phases

Phases 0–12 are the original plan; 13–20 are areas added since. Each has a
status mark, its exit criteria and whether they are met, and its open items.

### Phase 0 — Scaffold ✅

One crate with the module seams above, the `Sysno` tables, the
`Vcpu`/`Backend`/`MountFs` traits, the `Sandbox` builder and the `nixvm` CLI.

- **Exit criteria:** build, tests and clippy clean. Met: CI runs `cargo fmt
  --check`, `cargo clippy -D warnings` and `cargo test` on Linux and macOS.

### Phase 1 — HVF backend ✅

AArch64 guests run at EL0 on Apple Silicon with the MMU on, over the per-process
page tables every backend uses. Exceptions leave through a vector page of
`hvc`s, the virtual timer preempts a compute-bound task, and a vcpu on another
host thread can be kicked (`src/vcpu/hvf/`). Guests get the arm64 vDSO. Darwin
arm64e programs run with pointer authentication (Phase 20). The binary must be
codesigned with the hypervisor entitlement (`scripts/sign-macos.sh`; release
binaries are); without it the guest runs on rsemu.

- **Exit criteria:** a real Alpine userland runs on HVF. Met. The tests are
  `#[ignore]`d and run by `scripts/hvf-test.sh` and `scripts/hvf-itest.sh`,
  which codesign the test binaries.
- **Open:**
  - CI builds and lints the backend on macOS but cannot run it; HVF runs are
    manual.
  - 32-bit ARM programs do not run on HVF: a 64-bit guest that `execve`s one
    gets `ENOEXEC` unless the VM was started on rsemu.

### Phase 2 — Memory manager and ELF loader ✅

`GuestMemory` is one process's address space: a four-level page table in the
guest architecture's format over a physical pool all backends share, with
demand paging, copy-on-write `fork`, file mappings through a page cache, and a
1 TiB virtual extent decoupled from RAM. The loader handles static, static-PIE
and dynamically linked ELF files, 64-bit and 32-bit.

- **Exit criteria:** a statically linked musl program runs from a real ELF.
  Met (`tests/hello_elf.rs`, `tests/mm_brk.rs`, `tests/mm_mmap.rs`,
  `tests/sandbox_exec.rs`).
- **Open:** the virtual extent is 1 TiB (Linux on x86-64 gives 128 TiB); a
  program that reserves more fails its `mmap`.

### Phase 3 — Syscall breadth ✅

Every number in the x86-64 and aarch64 tables decodes to a `Sysno`
(`src/kernel/unavailable.rs` tests it); i386 and ARM EABI have their own tables.
A call nobody considered returns `ENOSYS` and lands in the
`Kernel::unsupported()` ledger.

- **Exit criteria:** busybox applets run against a real root, with parity on
  the covered set. Met: CI boots Alpine on KVM and on rsemu for x86-64 and
  aarch64 (`tests/alpine_boot.rs`), and runs a set of the C programs in
  `tests/guest/` as root on the runner's own Linux kernel too.
- **Open** (refused on purpose, with the errno Linux gives without the feature
  or the privilege, so programs fall back): AIO and `io_uring`,
  `perf_event_open`, `userfaultfd`, fanotify, the new mount API (`fsopen`,
  `open_tree`, `move_mount`, `statmount`, `listmount`), Landlock, the kernel
  keyring, `memfd_secret`, `name_to_handle_at`/`open_by_handle_at`, quotas,
  process accounting, swap, kernel modules. Which of these become real is
  undecided.

### Phase 4 — Filesystems ✅

tmpfs; overlay with an in-memory or a persistent upper; host passthrough with a
confined, symlink- and race-safe walk and protected paths; squashfs and ext4
images through `fstool`; guest-made overlay, bind and tmpfs mounts with mount
propagation; URL files. `Sandbox::build_mounts` puts a squashfs, directory or
OCI root under a tmpfs upper. Files carry nanosecond access, modification and
status-change times, a birth time and inode flags (`chattr`'s immutable and
append-only, enforced), as far as each filesystem can hold them (README,
*File times, birth times and inode flags*).

- **Exit criteria:** `nixvm run --root DIR -- sh -c 'ls -l / && echo hi >
  /work/out'` reads a real root and writes a file visible on the host. Met
  (`tests/alpine_boot.rs`, `tests/embed.rs`).
- **Open:**
  - Guest overlay mounts take no nested overlays, no host passthrough layers
    and no advanced overlayfs options ([docs/docker.md](docs/docker.md)).
  - `mount_setattr` changes only read-only and propagation.
  - An OCI layer's hard links are written as copies in the flattened root.
  - Run as a host user who is not root, a persistent upper cannot take a
    guest's `chown` to root (`apk add` reports those as errors).
  - An ext4 disk keeps whole-second times, no birth time and no inode flags,
    and a squashfs image only a modification time: what fstool stores
    (ext4 itself has room for all of it).
  - Every mount behaves as `relatime`: `noatime`, `nodiratime`,
    `strictatime` and `lazytime` are accepted and not modelled.
  - A host directory's inode flags are read by `lsattr` but not shown in
    `statx`'s attributes, and are not available on a macOS host. The
    overlay does not show the flags of a lower host file.
  - No reflinks: `FICLONE` and `FIDEDUPERANGE` answer as tmpfs does, a
    Darwin `clonefileat` copies.

### Phase 5 — Dynamic linking ✅

`PT_INTERP` is loaded from the guest root and takes over: musl and glibc roots
both run (CI runs Alpine, Python and Ubuntu images). File-backed `mmap`,
`MAP_SHARED` write-back, TLS on every architecture, and a vDSO for x86-64,
aarch64 and i386.

- **Exit criteria:** dynamically linked `/bin/sh` and `/bin/ls` from stock
  Alpine run. Met.
- **Open:** nothing recorded.

### Phase 6 — Processes, threads, signals ✅

`clone`/`clone3`/`fork`/`vfork`/`execve`/`wait4`/`waitid`; threads sharing an
address space and a descriptor table; futexes; sessions, process groups and job
control; signals delivered to handlers with frames for x86-64, i386, aarch64
and ARM, alternate stacks and `SA_RESTART`; capabilities; seccomp filters and
user notification; `ptrace` with syscall, signal and event stops, single
stepping, hardware breakpoints and FP registers. A serial scheduler runs one
CPU; with more, a pool of host threads runs guests in parallel and services
their syscalls in place. node runs, JIT included (`tests/nodejit.rs`).

- **Exit criteria:** a shell script with subprocesses and pipelines runs;
  busybox job control works. Met.
- **Open:**
  - The guest kernel writes no core files (`RLIMIT_CORE` has no effect); a
    failed process's core dump comes from a snapshot instead (`nixvm snapshot
    core`, Phase 13).
  - `vfork` copies the address space for the child instead of lending it
    (deliberate).

### Phase 7 — /proc, /sys, /dev and I/O multiplexing ✅

Per-process procfs, sysfs with CPU and block-device topology, devtmpfs with
real ptys; `poll`/`select`/`epoll` (edge-triggered and nested), eventfd,
timerfd, signalfd, pidfd, inotify, `memfd_create`, named FIFOs, POSIX message
queues and System V IPC.

- **Exit criteria:** programs using epoll and ptys work. Met
  (`tests/guest/pty.c`, `tests/guest/epoll_*.c`, the control socket's
  `exec -t`).
- **Open:**
  - inotify tells what the guest does to files as Linux tells it
    (`tests/guest/inotify.c`, which passes on Linux too), on the notification
    core kqueue's `EVFILT_VNODE` uses (`src/kernel/fsnotify.rs`, which lists
    the differences left: device opens, a mapping's hold on its file, the
    per-user-namespace limits). What changes from outside the VM in a host
    directory reaches a guest watcher on a Linux host only (forwarded from
    the host's inotify); on macOS and in the browser a watcher hears of the
    guest's own changes.
  - fanotify is not provided.

### Phase 8 — Networking ✅

`AF_UNIX` (stream, datagram, seqpacket, `SCM_RIGHTS`), `AF_INET`/`AF_INET6` TCP,
UDP and ICMP echo inside the VM, netlink, and guest bridges and veth pairs
across network namespaces. Egress is a policy: none (the default), the host's
sockets (`NIXVM_NET=host`), an allowlist of host names (`--allow-host`), or a
packet tunnel whose TCP/IP state the VM owns (feature `tunnel`, used by the
browser demo). The policy, DNS servers, link addresses and MTU can change while
the guest runs ([docs/network.md](docs/network.md)). Private, link-local and
reserved destinations are always refused. Nothing outside connects in unless a
TCP port is published (`nixvm run -p`, on the host's loopback by default) or
the embedder opens a connection itself (`kernel::Ingress`;
[docs/publish.md](docs/publish.md)).

- **Exit criteria:** `apk update && apk add <pkg>` and `npm install <small
  pkg>` complete over the network. `apk` is met
  (`tests/alpine_boot.rs::apk_update_over_host_egress`); no test records an
  `npm install`.
- **Open:**
  - Published ports are TCP only, one port at a time (no UDP, no ranges),
    and fixed for the run: none can be added or removed on a running VM. A
    connection that arrives before the guest listens is reset, not held.
  - A VM with published ports cannot be snapshotted or updated in place
    (refused by name): the ports are not recorded or re-bound, and their
    sockets are not handed to a successor.
  - `poll` reports a connection to or from the outside writable even while
    its peer isn't reading: a blocked `write` waits, but a non-blocking guest
    that waits for `POLLOUT` to send more spins until the peer reads.
  - The guest network is routed per socket: no raw Ethernet frames, ARP,
    spanning tree, VLANs, packet filters or iptables rules.
  - UDP multicast stays inside its network namespace.
  - Under an allowlist, UDP carries only DNS and there is no ICMP; inside TLS
    only the server name is seen, and nothing is checked after an HTTP
    `Upgrade` (limits of not decrypting, see the README).
  - The destination guard has no exception list, so a guest cannot be given
    one chosen private address.
  - With host egress the guest's link addresses are nominal: outgoing sockets
    use the host's routes.
  - The planned `smoltcp` NAT stack was not built; pktkit's stack over a
    tunnel fills that role.

### Phase 9 — Resource limits and isolation ✅

**VM-wide limits** (`limits::Limits`); reaching one is an ordinary error in the
guest:

| Limit | Default | Override |
| ----- | ------- | -------- |
| Host memory the kernel holds for the guest (tmpfs, overlay upper, queues) | a quarter of host RAM, 256 MiB to 8 GiB | `NIXVM_LIMIT_KERNEL_MEMORY` |
| Guest RAM | at most three quarters of host RAM | `NIXVM_LIMIT_GUEST_MEMORY` |
| Tasks | 4096 | `NIXVM_LIMIT_TASKS` |
| Open files across the VM | 262144 | `NIXVM_LIMIT_OPEN_FILES` |
| Connections from outside at once (published ports, `kernel::Ingress`) | 1024 | `NIXVM_LIMIT_INBOUND_CONNECTIONS` |
| Disk growth in host directories | a quarter of what is free where the VM starts, at least 1 GiB; never into a host filesystem's last 5% | `NIXVM_LIMIT_DISK_BYTES` |
| CPU time, run time | none | `NIXVM_LIMIT_CPU_SECONDS`, `NIXVM_LIMIT_WALL_SECONDS` |

Also in place: per-process rlimits with Linux's defaults; `SCHED_FIFO`/`RR`/
`IDLE`/`DEADLINE` classes and CPU affinity; UTS, IPC, network, mount, PID,
user, time and cgroup namespaces with `setns`, `chroot`, `pivot_root` and mount
propagation (bubblewrap and util-linux's `unshare` run in the VM); one cgroup
v2 hierarchy with the `cpu`, `memory`, `io` and `pids` controllers, threaded
subtrees and device policies; the embedder's syscall policy
(`policy::SyscallPolicy`, `NIXVM_DENY_SYSCALLS`, denials logged with
`NIXVM_LOG_DENIALS=1`); a fixed guest environment with nothing leaked from the
host.

- **Exit criteria:** a guest cannot take the host down and gets the isolation
  it asks for. Met for the limits above; `tests/guest_conformance.rs` runs the
  attacks and `tests/namespace_tools.rs` the real tools.
- **Open:**
  - CPU and run time have no default limit; the embedder sets them.
  - No `cpuset`, `hugetlb`, `rdma` or `misc` cgroup controllers. `io.weight`
    is stored and shown but changes nothing, and a `SCHED_DEADLINE` task has
    no bandwidth enforced.
  - No swap, so a process's own memory is never reclaimed.
  - Host GPU memory behind virgl resources has fixed caps but is not charged
    to the guest's limits.
  - Isolation between mutually hostile workloads inside one VM is not
    established: use one VM per trust domain.

### Phase 10 — Backends and guest architectures 🟡

**KVM** (Linux x86-64) runs x86-64 guests in long mode at ring 3 over the
per-process page tables, with i386 programs in compatibility mode. **rsemu**
supplies every software CPU (`rsemu-cpu-x86`, `rsemu-cpu-arm`), natively and in
the browser; the in-tree interpreters are gone and `src/vcpu/interp.rs` and
`interp_x86.rs` remain only as compatibility names and the hooks of the
differential tests. **32-bit ARM** programs (armv7, armv6) run as AArch32 tasks
of an aarch64 guest on rsemu's A-profile core; `--arch armv7` takes an image's
`linux/arm/v7` build.

- **Exit criteria:** the test suites pass on KVM and, more slowly, on the
  software CPU, and an x86-64 Alpine root runs. Met: CI runs the conformance
  programs on KVM, on rsemu and as 32-bit ARM, and boots Alpine for x86-64,
  aarch64 and armv7.
- **Open:**
  - **KVM on Linux/arm64** is not started (`TODO` in `vcpu::select_for`); an
    arm64 Linux host runs every guest on rsemu.
  - rsemu interprets: an x86-64 guest without KVM is 10–30× slower (the CLI
    warns when `/dev/kvm` is there but not accessible). No JIT.
  - 32-bit ARM: no NEON (not advertised), none of the ARMv8 AArch32
    instructions (`lda`/`stl`, crypto, CRC32), and no hardware acceleration on
    any host.
  - The backend is chosen once per VM, so a mixed 64-bit and 32-bit ARM
    workload must start on rsemu.
  - rsemu runs x86 without FSGSBASE and ARM without pointer authentication.
  - Open reports against rsemu, tracked in
    [docs/rsemu-parity.md](docs/rsemu-parity.md): invalid x86 `LOCK` and SIMD
    prefixes, ARM SIMD and FP16 instructions that trap, the ARM input-denormal
    flag, the x87 rounding flag. The rsemu crate versions are being moved
    forward.
  - There is no `linux/386` image platform: i386 programs run from an x86-64
    root.

### Phase 11 — Images, CLI and embedding 🟡

Roots come from any OCI registry, verified by digest and cached under
`~/.nixvm` (`NIXVM_CACHE`), or from a `docker save` or OCI layout archive;
`nixvm run --image` runs the entrypoint as `docker run` would, with
`--entrypoint`, `--user`, `--env` and `--arch`. A pulled image is flattened
once into the cache and started from that file afterwards (`nixvm run
--image`, `nixvm pull`, `SandboxBuilder::image`, `image::pull`): keyed by the
manifest digest, each 64 KiB checked against the file's table of hashes as it
is read, a damaged or truncated one made again from the cached layers, and
read-only for a guest whose share holds the cache directory. What a tag
named is remembered, so a start by tag asks the registry once and then goes
by the cache, offline too, until `--pull always` or `nixvm pull` asks again
(`--pull missing|always|never`, `NIXVM_PULL`, as `docker run --pull`).
A `docker save` or OCI layout archive or directory goes through the same
cache, kept under what pins its layers (the layout's manifest digest; for
`docker save`, a hash of the config's `diff_ids`), each layer checked against
that before a root is made of it, so a later start reads its manifest and
config only; and a snapshot of a machine on an image root is restored on
the root the cache keeps under the digest the snapshot names. `nixvm run --
<cmd>` and `nixvm shell` with no root named start in `/work` on the official
Alpine image, pinned by digest and pulled on first use (`--empty-root` for
none; a build without `oci` and `fetch` says it can't pull). `run` takes
bind mounts (`-v host:guest[:ro]`), a read-only `/work` (`--workdir-ro`), a
wall-clock limit (`--timeout`, which also ends a guest whose every process
sleeps with nothing to wake it, where without a limit that is reported as a
deadlock at once) and the software CPU (`--interp`); `nixvm images` lists the
cached roots and `nixvm images prune` removes what none of them needs. A word
written as an option that a command doesn't have is an error that names it
and the option it looks like (`run`, `shell`, `pull`, `images`, `restore`,
`snapshot`, `ctl`, `update`, the one-shot tools), never the command to run,
an image or a file. The CLI also has `snapshot`, `restore`, `ctl`, `update`, the
one-shot tools, and flags for CPUs, memory, network policy, disks, displays
and sound. `Sandbox::execute()` is the embedding entry point: the guest gets
the stdio, binds, network and limits it is given, and the result says how the
run went.

- **Exit criteria:** `nixvm run -- npm install` works from a clean machine with
  one command, and the embeddable API is documented. Not met as written: the
  default root is there, but Alpine's image has no `npm` and the guest has no
  network unless asked (`NIXVM_NET=host nixvm run --image node:22-alpine --
  npm install`, or `NIXVM_DEFAULT_IMAGE` naming such an image).
- **Open:**
  - The default image is plain Alpine: no Node.js, no Python. Which image (or
    which packages on top of Alpine) the v1.0 command gets is undecided.
  - A source build with the default features has neither `oci` nor `fetch`,
    so no default root (the released binaries have both).
  - No `docker run` named volumes or healthchecks; of published ports,
    `-p` for single TCP ports only, on the loopback unless an address is
    named, and not `-P` (Phase 8).
  - A program from an image root is unpacked before it runs, not as it is
    touched: the cached root's files have no page source
    (`MountFs::page_source`), so `execve` reads every loaded byte of the
    executable out of the squashfs (about 270 of the 390 ms of `node -e 1`,
    a 125 MB binary) and `mmap` reads a library whole when it is mapped
    (65 of the 95 ms of `python3 -c pass`); PID 1 is read whole by the
    sandbox. Wanted: a page source over a second handle on the checked
    device (fstool's reader is `Sync` and opens a file by inode reference),
    and `execve` mapping a segment's whole pages from it.
  - No config file (`nixvm.toml`), no structured logging: the parser is
    hand-written and diagnostics are `NIXVM_*` switches.
  - The library is at 0.0.x with no API stability promise.

### Phase 12 — Hardening, performance, 1.0 🟡

- **Done:** the guest conformance programs run against a real Linux kernel in
  CI; instruction-level differential tests compare rsemu with native execution
  (`tests/x86_diff.rs`, `tests/aarch64_diff.rs`); the passthrough boundary is
  confined and tested. Four sustained workloads in official images are
  recorded as a test (`tests/workloads.rs`, run with
  `NIXVM_WORKLOAD_TESTS=1`), each on KVM with one CPU and with four, over
  host egress: `npm install` and `npm ci` with `node` running the result
  (`node:22-alpine`); a `pip install` that compiles C extensions from source
  (`python:3.13`); a .NET `restore`, `build` and `run` with NuGet packages
  (`dotnet/sdk:9.0`); and a Bun program with workers, `bun install` and
  `bun build` (`oven/bun`). On KVM the threads of one process run on their
  CPUs at once (a mapping taken away is called out of the other CPUs' TLBs
  first; `tests/guest/smp_threads.c`).
- **Exit criteria:** sustained real workloads (a full `npm ci`, a `pip install`
  with native builds) run correctly and within a target overhead of a native
  run. Half met: the workloads are recorded and pass, but they are not part
  of CI (they download from npm, PyPI and NuGet) and no overhead target is
  set.
- **Open:**
  - The recorded workloads in CI, or a nightly job, with the packages they
    download served from a cache.
  - The same workloads on Hypervisor.framework and on rsemu, where a
    process's threads still run one at a time.
  - Fuzzing covers system calls and, since the file fuzzers below, most of
    what nixvm reads from a file or a registry. `tests/fuzz_syscalls.rs` drives
    the real kernel with generated calls and faults (hostile pointers, lengths
    and structures, several tasks) on the x86-64, aarch64, i386 and ARM32
    tables, a fixed budget in `cargo test` and as long as asked with
    `NIXVM_FUZZ_SECS`. Each run of some minutes still found arithmetic
    overflows in calls it hadn't reached before, so it isn't done. What it
    found of host memory and time is closed: a write or send is copied out
    of guest memory as its destination takes it, and the calls over a
    reservation far larger than the machine (which the generator now makes)
    cost what is mapped. Open there: the kernel's per-page tables of an
    address space (20 KiB for each 16 MiB a guest maps a page of, about
    1.3 GiB for a 1 TiB address space) are charged to no limit (the ignored
    `a_page_in_every_chunk_of_the_address_space_stops_at_the_kernel_memory_limit`),
    there is no `vm.max_map_count`, and the scheduler on several CPUs is
    not fuzzed.
    `tests/fuzz_snapshot.rs` changes snapshot files as bytes, chunks and
    records and gives them to the inspection commands and the restore (a
    machine that restores is run and snapshotted again);
    `tests/fuzz_loaders.rs` makes ELF programs and `#!` scripts for the
    loader and `execve`, and with `darwin` Mach-O programs, dyld and the
    shared cache's slide info; `tests/fuzz_images.rs` (feature `oci`) is a
    registry that says anything, `docker save` archives and OCI layouts,
    layer tars through the flattener and into a mounted root, and
    decompression bombs. Minutes of each found host panics, memory sized by
    the input, and a registry's digest that was a path, which the pull then
    removed from the host; all fixed, with their tests. `fuzz/` has the same
    targets for cargo-fuzz (coverage-guided, a nightly toolchain), run by
    hand only. A third round fuzzes the devices and the peers:
    `tests/fuzz_gpu.rs` (feature `gpu`) the shader translator and the virgl
    command stream on a backend that draws nowhere; `tests/fuzz_devices.rs`
    the device nodes with their ioctl structures shaped and the host's side
    acting between the calls; `tests/fuzz_display.rs` the Wayland compositor
    and the X window manager with clients and an X server a scripted guest
    plays; `tests/fuzz_net.rs` a VNC viewer, a control-socket peer, the
    network policy's parsers, packets from a tunnel's other end, HTTP
    responses for files of URLs and a release's text, none of it on a real
    network. They found host panics a guest or a peer could cause (shader
    text, command buffers, sound pointers, a flip's damage, a scroll, window
    coordinates, an X server's id mask, a viewer's colour map, a server's
    Last-Modified, a Darwin guest's local-only name question) and memory a
    guest could make the host keep (a Wayland client's pixels, events,
    descriptors and offers, the display card's objects, DNS answers over TCP
    nobody reads); all fixed, with their tests. Open: a qcow2's backing file
    is followed wherever it names (the ignored
    `a_qcow2_that_continues_a_file_outside_its_directory_is_refused`), which
    needs a decision, since nixvm's own branches name their base the same
    way. Not started: the control socket's commands on a running machine,
    the apkg index, ext4 and qcow2 disks a user mounts, the image cache's
    sealed entries, the live-update handoff, a GPU that draws; CI runs only
    the fixed budget.
  - Benchmarks against Docker and gVisor: none recorded. What exists measures
    nixvm alone (`NIXVM_SYSCALL_STATS`, `NIXVM_TIMING`, the update benchmark).
  - A security review of the passthrough boundary, the syscall policy, the
    control socket and the NVIDIA proxy.
  - A semver audit. `0.1.0` is released without one, and release-plz's semver
    check is off (`release-plz.toml`).

### Phase 13 — Snapshots, restore, migration and live update 🟡

A snapshot is the machine's guest-visible state as a stream of checksummed CBOR
records. It restores in another process, on another backend of the same
architecture, on another host or OS, with other CPU and memory sizes, and in a
later nixvm (two fixtures in `tests/fixtures/` must keep restoring). Snapshots
are taken on request (control socket, `Controller`), at PID 1's exit or
failure, or with `--stop` for migration over any byte stream. `nixvm update
--control` replaces the running binary: the VM moves to the new process with
its RAM, tmpfs pages and live TCP and UDP sockets passed as descriptors, and
VNC viewers stay connected. Details: [docs/snapshot.md](docs/snapshot.md),
[docs/control.md](docs/control.md), [docs/graphics.md](docs/graphics.md).

- **Exit criteria:** any machine nixvm can run can be snapshotted and restored,
  and what is not covered is refused by name before a byte is written. The
  refusal half is met; coverage is not complete.
- **Open, refused today:**
  - a seccomp user-notification listener;
  - a futex wait requeued onto a word of an address space that is gone, or on
    shared memory no process maps any more;
  - a GPU (virgl) and its device mappings, NVIDIA devices, and the larger
    address-space layout NVIDIA uses;
  - the sound card, the Xwayland integration (`--x11`), a second display;
  - the interactive terminal of a `Vm` (the browser demo's) and its buffered
    input;
  - a Darwin task;
  - a bind mount with protected paths, a devtmpfs with extra device nodes, an
    embedder's filesystem that gives no snapshot reference, an image root whose
    digest is not known;
  - any descriptor kind the snapshot code does not list. A clipboard or
    Wayland descriptor transfer in flight refuses too; retrying succeeds.
- **Open, other:**
  - A snapshot as any process fails (`--snapshot-on-process-failure`) and an
    ELF core dump of a process from a snapshot (`nixvm snapshot core`) are
    there. Not held, so leaving no process snapshot: a single step or a
    hardware watchpoint with no debugger, an embedder's system-call policy's
    kill and a tracer's kill.
  - Pre-copy migration (memory sent while the guest runs): it needs dirty-page
    tracking on every backend. Today a migration is stop-and-copy.
  - A file restore resets host TCP connections; they survive only a same-host
    update or a pktkit tunnel.
  - A live update fails, leaving the old VM running, when a native connect is
    still in flight, a close is lingering, or the egress backend is the
    embedder's own.
  - A signed trailer for snapshot files.
  - Two decisions in [docs/snapshot.md](docs/snapshot.md) § 10 are unconfirmed:
    how strict the CPU-feature check is, and reset versus refusal for host TCP
    connections.

### Phase 14 — Managing a running guest ✅

`--control PATH` or `--control-fd N` on `run` and `restore` serves the
management protocol: status, pause and resume, CPU and memory changes within
the maxima given at boot, processes and signals, `exec` and shells with their
own ptys that can be detached and reattached, network policy, disks, the
console and VNC, events, snapshots and updates
([docs/control.md](docs/control.md)).

- **Exit criteria:** a supervisor can inspect, change and move a guest without
  restarting it. Met (`tests/control.rs`, `tests/attached.rs`,
  `tests/resize.rs`, `tests/snapshot_cli.rs`).
- **Open:**
  - CPUs and RAM grow only up to `--max-cpus`/`--max-mem`, and a shrink below
    what the guest uses is refused: there is no balloon.
  - The control connection is full administrative access with no finer
    permissions.
  - A detached command blocks when its output buffer fills, and a session has
    at most one attached client.
  - Live update needs a Unix host.

### Phase 15 — Persistent disks ✅

With `fstool`, `--qcow2`, `--overlay-qcow2` and `--root-qcow2` put a whole ext4
filesystem in a qcow2 file that grows on demand, with no host mount or root
privileges. `disk-snapshot` freezes a layer while the guest runs, and a machine
snapshot records the frozen chain by reference ([docs/qcow2.md](docs/qcow2.md)).

- **Exit criteria:** data survives the guest and a checkpoint can be branched.
  Met (`tests/qcow2.rs`).
- **Open:**
  - Whole filesystems only: no partition tables. A fixed-size volume stays
    fixed.
  - A long backing chain is flattened offline with `fstool convert`; nothing
    merges layers under a running guest.
  - One writer per image is enforced by advisory locks on Unix and fullrust
    only.
  - A restored snapshot needs every frozen parent at its original path.

### Phase 16 — Docker Engine in the guest 🟡

dockerd, containerd, runc and the Docker CLI run inside a guest with
`overlay2`, cgroups, namespaces, seccomp, device policies, bridge networks and
`docker-proxy` port publishing, and survive a snapshot or a live update with
containers running ([docs/docker.md](docs/docker.md)).

- **Exit criteria:** an unmodified Docker Engine runs containers in the guest
  under test in CI. Not met: the checks are `scripts/docker-in-nixvm.sh`, run
  by hand; CI runs only the update benchmark without Docker.
- **Open:**
  - Tested on x86-64 only (KVM and rsemu) with one set of Docker, containerd
    and runc versions. Other architectures, rootless Docker, image builds and
    privileged containers are untested.
  - dockerd must run with its iptables, forwarding and masquerading off:
    nixvm routes and has no packet filter (Phase 8).
  - A port Docker publishes reaches the VM's loopback and bridge addresses;
    it reaches a host socket only when `nixvm run -p` publishes that port of
    the VM too, which is untested with Docker's proxy.
  - The test disables the containerd image store; swap limits are unavailable.

### Phase 17 — Display, input and sound ✅

Two ways to show a GUI. `--display WxH` is a built-in Wayland
compositor (xdg-shell, a seat with keyboard and pointer, a clipboard,
`wp_viewporter`); X11 apps reach it through the root's own Xwayland (`--x11`).
`--kms WxH` gives the guest a KMS card, evdev keyboard and pointer and virtual
terminals for its own weston, wlroots compositor or Xorg. `--sound` is an ALSA
card with the kernel's ioctl ABI. `--vnc` serves the screen, input, clipboard
and sound to VNC viewers. The README has the usage; snapshots of both display
modes are in [docs/graphics.md](docs/graphics.md).

- **Exit criteria:** stock GUI programs and display servers run unmodified and
  can be seen and driven from outside. Met (`tests/display.rs`,
  `tests/x11_display.rs`, `tests/kms.rs`, `tests/sound.rs`, `tests/vnc*.rs`;
  the ones that install packages need `NIXVM_OCI_TESTS=1`).
- **Open:**
  - Built-in compositor: a kiosk window policy (toplevels fill the display), a
    US keyboard layout only, no drag and drop.
  - KMS: one CRTC and one connector; no logind or seatd in the guest
    (`LIBSEAT_BACKEND=noop`); the documented and tested setups render in
    software.
  - Sound: one card with one playback and one capture device; capture input
    comes only from the library, since VNC's audio extension has no way back.
  - VNC: password authentication is weak and nothing is encrypted; nixvm
    refuses a non-loopback address without a password.
  - Sound, `--x11` and using both display modes in one VM block snapshots
    (Phase 13).

### Phase 18 — AzusaOS userlands and one-shot tools ✅

With `apkg`, `nixvm run --azusa` runs an AzusaOS root from signed packages
served at `/pkg/main`, downloaded block by block as they are read and cached,
or from the host's own apkg mount when there is one. `nixvm convert`/`magick`
and `nixvm ffprobe` run ImageMagick or `ffprobe` once on input that may be
hostile, in a throwaway root with no host files and no network; a URL input is
read by the host in byte ranges.

- **Exit criteria:** one command runs the tool on an untrusted file and nothing
  it did survives its exit. Met (`tests/azusa.rs`, `tests/oneshot.rs`, in CI).
- **Open:**
  - The one-shot tools are ImageMagick and `ffprobe` only; another tool is a
    code change in `src/oneshot/`.
  - No 32-bit ARM AzusaOS root (AzusaOS ships none), and an arm64 root is made
    with the x86-64 package's `makeroot.sh`, edited, until the arm64 package is
    updated.
  - Not in the browser: `apkg` does its own file and network I/O and is a
    no-op on wasm32.

### Phase 19 — NVIDIA passthrough ✅ (opt-in)

`--nvidia` proxies the host's NVIDIA device files to an x86-64 guest on KVM
with an allowlist of reviewed ioctls, for CUDA, NVENC and NVDEC; the userspace
driver comes from the AzusaOS package matching the loaded kernel module
(`src/kernel/nvidia/`, README).

- **Exit criteria:** `nvidia-smi`, a CUDA program and NVENC/NVDEC run in a
  guest. Met on a host with the driver (`tests/nvidia.rs`, `NIXVM_NVIDIA=1`,
  not in CI).
- **Open:**
  - It exposes the host's kernel driver, so the sandbox is weaker with it; it
    stays off unless asked for.
  - KVM on x86-64 Linux only. The libraries are glibc's: a musl image needs a
    compatibility layer.
  - The run fails when apkg has no package of exactly the loaded module's
    version.
  - A machine with NVIDIA devices cannot be snapshotted or live-updated.

### Phase 20 — Darwin guests 🟡

Behind the `darwin` feature (off by default, not in releases), a task whose
program is a Mach-O file gets the Darwin system-call surface over the same
kernel objects. On a Mac with HVF, the host's own macOS root runs through the
real `dyld` and shared cache: shells and pipelines, Foundation and Swift tools,
threads and libdispatch, signals, `fork` and `posix_spawn`, Mach messages
between processes, kqueue file and process events. arm64 programs also run on
rsemu on any host. State and design: [docs/darwin.md](docs/darwin.md).

- **Exit criteria:** the milestones left in [docs/darwin.md](docs/darwin.md):
  x86-64 Darwin on KVM running `/bin/echo`, `/bin/ls` and `uname` through the
  real `dyld`, and arm64e off a Mac. Not met.
- **Open:**
  - **x86-64 Darwin** on KVM and rsemu (the `syscall` entry, commpage and
    `gs`-based TSD): in progress. It is the shortest way to a macOS userland
    off a Mac, since the x86-64 slices need no pointer authentication.
  - arm64e off a Mac: pointer authentication on rsemu is not wired (per-task
    keys, signing in the loader).
  - **Files and sysctl** (in progress): `getattrlist` and its family,
    `statfs64`/`getfsstat64`, `fsgetpath`, `pathconf`, extended attributes,
    `chflags`, `utimes`, `clonefileat`, `renameatx_np`, `fcntl` locks, a real
    `termios` translation; `kern.proc`, `kern.procargs2`, other processes'
    `proc_info`.
  - Sockets: none yet for Darwin tasks.
  - Mach: queue limits, vouchers, `mach_vm_region`. No launchd: a bootstrap
    registry only, nothing starts daemons on demand.
  - Threads: psynch mutexes and read/write locks, workqueue narrowing and idle
    timeouts, cooperative workqueues, QoS overrides.
  - kqueue: `EVFILT_READ`/`WRITE` poll every 10 ms; `EVFILT_VNODE` does not see
    host-side writes or stores through shared mappings.
  - Signals and processes: `SIGEMT`/`SIGINFO`, `POSIX_SPAWN_RESETIDS`,
    fileports, `setpriority`, `process_policy`.
  - Loader: no ASLR, and segments are copied rather than mapped from the file.
  - Two real-root VMs in one host process sometimes fail to load the shared
    cache; the cause is not understood and the tests run one at a time.
  - No public test image (the darwin-jail image is not pullable), so real-root
    tests need a Mac; nothing Darwin runs in CI.
  - Snapshots refuse a Darwin task (Phase 13). BSD guests are much later.

---

## 3. Cross-cutting workstreams

- **Testing.** `cargo test` runs the unit tests and the integration tests in
  `tests/`. The C programs in `tests/guest/` are written to pass on real Linux
  and run on KVM, on rsemu for x86-64 and aarch64, as i386 and as 32-bit ARM.
  Suites that need a root image, a GPU, a Mac or the network skip themselves
  without their inputs (`NIXVM_ALPINE_TAR`, `NIXVM_OCI_TESTS`, `NIXVM_NVIDIA`,
  `NIXVM_DARWIN_ROOT`, …); CI fails a job whose log says a suite skipped.
  *Open:* HVF, NVIDIA, the native GPU, Docker and Darwin are checked by hand
  only.
- **Observability.** `NIXVM_TRACE` logs every syscall, `NIXVM_SYSCALL_STATS`
  counts and times them, `NIXVM_TIMING` says where a run's time went and which
  backend ran it, the `Kernel::unsupported()` ledger and `RunOutcome` list what
  the guest asked for that nixvm lacks, and notices report faults, limits and
  policy denials.
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)), on pushes
  to `master` and on pull requests: format, clippy and tests on Linux and
  macOS across the feature sets; Alpine boots on x86-64 (KVM and rsemu) and
  aarch64 (rsemu, on Linux and macOS); the KVM job also runs the conformance
  programs, 100 live updates under TCP load, Docker Hub image pulls,
  bubblewrap, AzusaOS and the one-shot tools; an armv7 boot; a wasm build
  guard; the libc-free fullrust build; docs with warnings denied. *Open:* no
  MSRV job (`Cargo.toml` says 1.95, CI builds with stable); no build of the
  `darwin` feature or of `gpu` outside wasm; no fuzzing beyond the fixed
  budget of the fuzzers in `cargo test`.
- **Releases.** release-plz cuts the releases;
  [`release-binaries.yml`](.github/workflows/release-binaries.yml) builds static
  Linux binaries for x86-64 and arm64 (fullrust, no libc) and a codesigned
  macOS universal binary, with `oci,fetch,apkg,vnc`. `nixvm update` replaces a
  release binary after checking `SHA256SUMS`. *Open:* `gpu`, `tunnel` and
  `darwin` are source-build features; there is no Windows build.
- **Documentation.** *Open:* the README's Status section and parts of its
  tables predate signal handlers, ptys, the squashfs root, image pulls and
  rsemu, and need the same pass this document got.

### Browser demo (wasm) ✅

The [live demo](https://karpeleslab.github.io/nixvm/) boots a stock Alpine
minirootfs, arm64 or x86-64, to an interactive `busybox sh` in the page, on
rsemu compiled to `wasm32-unknown-unknown`. The guest has a network through a
packet tunnel the page relays over a WebSocket, `?image=<name>` pulls and boots
an OCI image over that link, and the display and GPU can be shown on a canvas.
The Pages workflow rebuilds it on pushes to `master`
([web/README.md](web/README.md), `src/wasm.rs`).

- **Open:**
  - The terminal is not a pty: the page does the line editing and sends whole
    lines, so a program that reads single keys (an editor, a pager) cannot be
    driven.
  - The guest runs on the page's only thread in short slices; there is no
    worker.
  - The network depends on the relay service the page connects to.
  - No snapshots of the interactive terminal, and no AzusaOS roots.

### GPU acceleration (virgl → GLES 3.0 / WebGL2) 🟡

Optional (`--features gpu`) and opt-in at run time (`NIXVM_GPU=egl`, or
`Terminal::attach_webgl2` in the browser). The guest runs stock Mesa with its
`virgl` driver on `/dev/dri/renderD128`; nixvm decodes the virgl command stream
and replays it on the host's GLES 3.0 through EGL, or on WebGL2 (`src/gpu/`,
`src/kernel/drm.rs`). Mesa then offers OpenGL ES 3.0 and desktop OpenGL 3.3
core and compatibility (3.2 where the host lacks dual-source blending), with
texel buffers, multisampling, transform feedback, clip distances and depth
clamp emulated where GLES 3.0 lacks them. With a GPU the built-in compositor
offers `zwp_linux_dmabuf_v1` and composites on the GPU; Chromium, GTK and GLX
apps through Xwayland render on it.

- **Exit criteria:** the guest's Mesa renders on the host GPU natively and in
  the browser. Met; the checks (`tests/gpu_display.rs`, the guest programs
  `tests/guest/gpu_*.c`, `web/scripts/gpu-check.mjs`) are run by hand, not in
  CI.
- **Open:**
  - Geometry and tessellation shaders are refused, and nothing of GLES 3.1
    (compute, SSBOs, images) is offered; neither can exist on WebGL2.
  - Occlusion queries report "passed" and conditional rendering always draws
    (GLES cannot count samples).
  - No blob resources; no explicit sync (`wp_linux_drm_syncobj_v1`, dma-buf
    sync-file export and import).
  - The GL compositor copies a client's dma-buf into its surface texture
    instead of sampling it in place.
  - WebGL2 context loss is only reported; the guest must be rebooted.
  - Host GPU memory is bounded by fixed caps, not charged to the guest
    (Phase 9).
  - A machine with a GPU cannot be snapshotted (Phase 13); the feature is not
    in release binaries and not built natively in CI.

---

## 4. Key risks and open questions

| Risk / question | Where it stands |
| --------------- | --------------- |
| **Trapping syscalls at low overhead on HVF.** | ✅ Resolved. The guest runs at EL0 and every exception leaves through a vector page of `hvc`s; the arm64 vDSO answers clock calls without an exit. |
| **Address-space model**: isolating processes, and running several at once. | ✅ Resolved. Every process has its own page tables over one shared physical pool on all three backends; a context switch is a `CR3` or `TTBR0` write, `fork` is copy-on-write in the tables, and processes run in parallel on several CPUs. Left: the 1 TiB virtual extent (Phase 2). |
| **Signals on a trap-only model.** | ✅ Resolved. Handlers are invoked with real signal frames at syscall boundaries and when a running vcpu is interrupted; a vcpu on another host thread is kicked (a signal for KVM, `hv_vcpus_exit` for HVF, a flag for rsemu). |
| **Networking fidelity**: a userspace TCP/IP stack or host passthrough. | ✅ Decided. Sockets are the kernel's own; egress goes to host sockets under a policy, or through pktkit's stack over a packet tunnel. The cost is no raw layer 2; inbound is published TCP ports only, each an accepted host connection handed to the guest's listener (Phase 8). |
| **Escape through a passthrough mount** (a symlink or a raced component swap). | ✅ Resolved. `fs::passthrough` walks one component at a time from a dirfd on the mount root with `O_NOFOLLOW` and issues the final call against `(parent, name)`. |
| **Read-only paths inside a writable mount** (`.git/hooks`). | ✅ Resolved. `Passthrough::protect` (`src/fs/protect.rs`) checks the path the walk resolved; protected paths and their ancestors cannot be renamed, removed or replaced. |
| **Performance of the trap-per-syscall model.** | 🟡 Open. No comparison with Docker or gVisor is recorded, and no overhead target is set. Without KVM or HVF everything runs on an interpreter (Phase 10, Phase 12). |
| **Snapshot coverage drifting behind the kernel.** | 🟡 Managed. State the snapshot code does not cover is refused by name, and fixtures pin the format; each new kind of kernel state must add its capture or its refusal (Phase 13). |
| **All software CPUs come from rsemu.** | 🟡 Open. Missing instructions and flag differences are upstream work ([docs/rsemu-parity.md](docs/rsemu-parity.md)); nixvm adds no instruction emulation of its own. |
| **Opt-in features that widen the trust boundary**: `--nvidia`, the control socket, host egress, published ports (`-p`). | 🟡 Documented, each off by default (a published port is on the host's loopback unless an address is named). None has had an outside review (Phase 12). |
| **Hostile workloads sharing one VM.** | ⬜ Not established. The supported isolation boundary is the VM: one VM per trust domain ([docs/docker.md](docs/docker.md)). |

---

## 5. Definition of done (v1.0)

From a clean machine, one command — `nixvm run -- npm install` — downloads a
minimal Alpine image on first use, runs the install inside an isolated Linux
userland with the current directory at `/work`, enforces memory, CPU and network
limits, writes results back to the host directory, and exits with the guest's
status, on macOS/arm64 (HVF) and Linux (KVM), with a software fallback
everywhere else.

Where it stands:

- **Works:** the isolated userland, `/work`, the limits, the exit status, HVF
  on macOS/arm64, KVM on Linux/x86-64, and rsemu elsewhere, including the
  browser; and the default image: with no root named, `nixvm run` pulls the
  official Alpine image by digest on first use and starts from its cached,
  checked root afterwards (Phase 11).
- **Missing for the sentence above:**
  - `npm` in that default root: Alpine's image has none, so the command needs
    an image that does (`--image`, `NIXVM_DEFAULT_IMAGE`) until the default
    is decided (Phase 11);
  - the recorded `npm install` and `pip install` runs (`tests/workloads.rs`)
    as part of CI: they are gated on `NIXVM_WORKLOAD_TESTS=1` and take an
    image, not the default one (Phases 8 and 12);
  - a decision on the default network policy for that command: egress is off
    unless `NIXVM_NET=host` or `--allow-host` asks for it (Phase 8);
  - KVM on Linux/arm64 (Phase 10);
  - an overhead target and the benchmark that checks it (Phase 12).
