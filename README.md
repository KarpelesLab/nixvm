# nixvm

[![CI](https://github.com/KarpelesLab/nixvm/actions/workflows/ci.yml/badge.svg)](https://github.com/KarpelesLab/nixvm/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/nixvm.svg)](https://crates.io/crates/nixvm)
[![docs.rs](https://img.shields.io/docsrs/nixvm)](https://docs.rs/nixvm)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Browser demo](https://img.shields.io/badge/demo-live-brightgreen.svg)](https://karpeleslab.github.io/nixvm/)

**A portable, VM-style sandbox that runs a real Linux userland by emulating
Linux syscalls directly — not by emulating hardware.**

nixvm lets you run normally-dangerous tasks (`npm install`, `pip install`,
untrusted build scripts, `apk add`, …) inside an isolated Linux environment,
with or without hardware virtualization.

## How it's different

A traditional VM (QEMU, Firecracker) boots a full guest Linux kernel and
emulates hardware: a CPU, interrupt controller, virtio devices, block devices.
That's heavy and slow to start.

nixvm takes the [gVisor](https://gvisor.dev/)-style approach instead: **there
is no guest kernel.** A real Linux *userland* (Alpine) runs directly on the
host CPU or a software interpreter. When a guest process executes a
`syscall`/`svc` instruction, control traps out and **nixvm's own "kernel" —
written in Rust — services the syscall.** Files, memory, processes, threads,
signals, and networking are all implemented in userspace, under our control.

## Try it in your browser

**▶ [karpeleslab.github.io/nixvm](https://karpeleslab.github.io/nixvm/)**

Because the whole thing — the CPU interpreters *and* the syscall kernel — is
portable Rust with no OS dependencies, it compiles to WebAssembly and runs
entirely in the page. There's no server: a real Alpine Linux userland boots
locally, in a sandbox, inside your browser's sandbox.

- **Pick a guest architecture** — arm64 or x86-64 — and press Start: the
  matching stock Alpine minirootfs boots to an interactive `busybox sh`
  (dynamic linking, real `ld-musl`, fork/exec — the same kernel the native
  build runs).
- Everything is client-side: the rootfs is repacked into an in-memory
  squashfs under a copy-on-write tmpfs upper, and the guest runs on the
  software CPU interpreter for whichever arch you picked.

CI rebuilds and redeploys it to GitHub Pages on every push to `master` (see
[`.github/workflows/pages.yml`](.github/workflows/pages.yml)); the frontend
is the Vue app in `web/` and the wasm entry point is `src/wasm.rs` (which
also still exposes the original static-ELF runner, `run_elf`).

## Status

nixvm runs real Linux userlands today: stock Alpine, Ubuntu and Python images
and other Docker/OCI roots, with dynamically linked musl and glibc programs,
threads, signals and job control, an in-VM network stack and several
filesystems. Node.js runs, V8's JIT included. It is pre-1.0: the library API
and the command line can still change.

- **Hardware backends.** KVM on Linux/x86-64 and Hypervisor.framework on
  macOS/arm64 run a matching guest on the host's CPU.
- **Software CPUs.** [rsemu](docs/rsemu-parity.md) supplies every software CPU
  (x86-64 and i386, AArch64, 32-bit ARM), on any host and in the browser as
  WebAssembly. A VM picks hardware when it matches the guest and is usable,
  else rsemu; `NIXVM_INTERP=1` forces rsemu.
- **What is checked.** CI runs the unit tests, the guest conformance programs
  on KVM, on rsemu and as 32-bit ARM, Alpine boots for x86-64, aarch64 and
  armv7, and the fuzzers from a fixed seed.
- **In progress.** Snapshots, restore and live update (what is not yet covered
  is refused by name), Darwin guests (feature `darwin`), Docker Engine in the
  guest, and the hardening that 1.0 needs.

See [ROADMAP.md](ROADMAP.md) for each phase, what is open in it and what's
next.

## What works today

| Area | Status |
| --- | --- |
| **Guest architectures** | AArch64 and x86-64, including [32-bit ARM](#32-bit-arm-armv7-armv6) and i386 programs |
| **Execution backends** | KVM on Linux/x86-64 and Hypervisor.framework on entitled macOS/arm64 hosts accelerate matching guests. [rsemu](docs/rsemu-parity.md) supplies every software CPU, including WebAssembly. Set `NIXVM_INTERP=1` to force software execution. |
| **ELF loading** | static (`ET_EXEC`), static-PIE (`ET_DYN` with `R_*_RELATIVE`/`R_*_IRELATIVE` fixups), and **dynamic linking** (`PT_INTERP` → the root's `ld-musl` or glibc `ld.so`, file-backed `mmap` of `.so`s); musl and glibc roots both run |
| **Processes & threads** | `clone`/`fork`/`execve`/`wait4`/`exit(_group)`; `CLONE_VM`+`CLONE_THREAD` shared-address-space threads, which on KVM run on their own CPUs at once (TLB shootdowns, `membarrier`, `rseq` with aborts); real `futex` WAIT/WAKE parking |
| **SMP scheduler** | with more than one CPU (`NIXVM_CPUS`, `Kernel::set_ncpus`) a pool of host threads runs guest tasks in parallel and services their system calls in place, under per-subsystem locks; one CPU runs a serial scheduler. The CPU count and the memory limit can change under a running guest |
| **Signals** | `rt_sigaction`/`rt_sigprocmask`/`kill`/`tgkill`; handlers run on signal frames for x86-64, i386, aarch64 and ARM, with alternate stacks and `SA_RESTART`; default dispositions, job-control stops and `ptrace` signal stops |
| **Filesystem** | `tmpfs` (rw in-memory), `overlay` (COW upper/lower), `passthrough` (host dir, **symlink/TOCTOU-safe** — see below), `devfs`, `procfs`, `sysfs`; squashfs and ext4 images (feature `fstool`), as a root under a writable upper; guest-made overlay, bind and tmpfs mounts |
| **File times and flags** | access, modification and status-change times to the nanosecond, and a birth time (`statx` `STATX_BTIME`), moved by what Linux moves them for (`relatime` access times, `O_NOATIME`, `utimensat` with `UTIME_NOW`/`UTIME_OMIT`); inode flags as `chattr`/`lsattr` set and read them, immutable and append-only enforced — so `make`, `ninja`, `rsync -a`, `cp -p`, `tar` and `find -newer` decide as on Linux ([what each filesystem holds](#file-times-birth-times-and-inode-flags)) |
| **Networking** | in-VM AF_UNIX + AF_INET/AF_INET6 loopback (TCP stream + UDP datagram), plus **host-passthrough egress** (opt-in `NIXVM_NET=host`, native only): guest TCP/UDP to routable addresses is bridged to real host sockets, so **`apk update && apk add` work over the real internet on x86-64**. DNS via a host UDP socket + injected `/etc/resolv.conf`. `--allow-host NAME` narrows it to host names (DNS, TLS SNI, HTTP `Host`; see below). Nothing outside connects in unless a port is **published** (opt-in `-p 8080:80`, TCP, on the host's loopback unless an address is named; see below). A packet tunnel whose TCP/IP state the VM owns (feature `tunnel`) carries the browser demo's network. |
| **I/O multiplexing** | `poll`/`ppoll`/`select`/`pselect6`, `epoll_create1`/`ctl`/`wait`/`pwait2`, `eventfd2`, `timerfd_*` |
| **File change notifications** | inotify as Linux has it: `inotifywait`, `tail -f` and file watchers see what the guest does to files on every mount (tmpfs, an image's overlay, host directories), with watch flags, queue limits and the `/proc/sys/fs/inotify` knobs. On a Linux host a watcher of a host directory such as `/work` also sees edits made outside the VM; on macOS and in the browser, the guest's own changes only. fanotify is not provided. |
| **Recorded workloads** | `npm install` + `npm ci` and `node` running the result (`node:22-alpine`); a `pip install` that compiles C extensions (`python:3.13`); .NET `restore`/`build`/`run` with NuGet packages (`dotnet/sdk:9.0`); a Bun program with workers, `bun install` and `bun build` (`oven/bun`). Each on KVM with one CPU and with four, over host egress: `NIXVM_WORKLOAD_TESTS=1 cargo test --release --features oci,fetch,oci-net --test workloads` (not part of CI) |
| **Docker/OCI images** | pull from any registry (Docker Hub, GHCR, Quay, GCR, a mirror; anonymous or with credentials) or load a `docker save` / OCI layout archive, flatten the layers (whiteouts, opaque dirs) and run the entrypoint as `docker run` would — no daemon. CLI, library and wasm ([details](#run-docker-images)) |
| **GitHub Actions workflows** | `nixvm actions` (feature `actions`) runs a repository's workflows locally, each job in a disposable VM from an OCI image: `needs:`, matrices, `${{ }}` expressions, `run:` steps, JavaScript and composite actions, `actions/checkout` from the working tree. No `services:`, Docker actions or reusable workflows ([details](#run-github-actions-workflows-locally)) |
| **GUI apps** | a built-in Wayland compositor (`--display WxH`): foot, GTK 3, weston clients and Chromium run with no compositor in the guest, and X11 apps through the root's Xwayland (`--x11`) ([details](#gui-apps-the-built-in-wayland-display)); or KMS and evdev devices (`--kms WxH`) for the guest's own weston or Xorg ([details](#gui-the-guests-own-display-server-kms-and-evdev)) |
| **Sound** | an ALSA card (`--sound`): `/dev/snd` control, PCM and timer devices with the kernel ioctl ABI; aplay, amixer, arecord and PulseAudio play and record, heard over VNC ([details](#sound-an-alsa-card)) |
| **Browser demo (wasm)** | working — [**live demo**](https://karpeleslab.github.io/nixvm/): `wasm32-unknown-unknown` + rsemu's software CPU, built and deployed to GitHub Pages by CI on every push to `master` ([details](#try-it-in-your-browser)) |

The syscall dispatch table in `src/kernel/mod.rs` is broad: process/thread
lifecycle (incl. `waitid`/`clone3`/`execveat`), sessions & process groups
(`setsid`/`setpgid`/…), fd/file I/O including positioned/vectored
(`pread`/`pwrite`/`preadv`/`pwritev`) and copy (`sendfile`/`copy_file_range`),
`truncate`/`ftruncate`/`fallocate`, `statx`, `mmap`/`brk`/`mprotect`/`mremap`,
signals, networking (loopback + host egress, incl. `sendmsg`/`recvmsg`/
`sendmmsg`/`recvmmsg`), poll/epoll/eventfd/timerfd/`memfd_create`, and a set of
always-succeed/no-op syscalls (the `uid`/`gid` credential family, `sync`
family, `sched_*` setters, `Mlock*`, …) real programs probe at startup. A
busybox command battery, `apk`, and a dynamically-linked binary's startup all
dispatch with **zero** unsupported syscalls on x86-64. Anything not in the
table returns `ENOSYS` and is recorded in an `unsupported()` ledger you can
inspect after a run.

## Quickstart

```sh
cargo build --release
cargo test
```

Each GitHub release also carries prebuilt binaries. The Linux ones (x86-64
and arm64) are built with [fullrust](https://github.com/KarpelesLab/fullrust):
fully static, with no libc at all, so they run on any Linux kernel. They
include the `oci` and `fetch` features (`nixvm run --image`, `nixvm pull`).

A release binary says which one it is (`nixvm --version` →
`nixvm 0.0.11 (linux-x86_64)`; a build from source says `(built from
source)`) and updates itself when asked: `nixvm update` fetches the latest
release's archive for its platform, checks it against the release's
`SHA256SUMS`, test-runs the new `nixvm --version`, and atomically replaces
the executable (only `nixvm`: `run-elf` / `run-elf-x86` aren't touched).
`nixvm update --check` only reports. nixvm never checks for updates on its
own, and builds from source don't update themselves.

On Unix, a guest started with `--control` or `--control-fd` can
[update in place](docs/control.md#update-a-running-vm). The running nixvm
downloads and starts the replacement before pausing the guest. On Linux
and macOS it can pass the guest RAM mapping and live TCP and UDP sockets
as file descriptors. Look for `ram-transfer shared` in the update reply.
The original PID supervises successive workers. Managed guests can also
retain [VNC viewers](docs/graphics.md) and pass tmpfs and writable overlay
pages by descriptor. See the [update benchmark](docs/update-benchmark.md)
for pause measurements and the 100-update test.

```sh
nixvm update --control "$HOME/vm.sock" --check
nixvm update --control "$HOME/vm.sock"
nixvm ctl --control "$HOME/vm.sock" status
```

Use `nixvm update --control "$HOME/vm.sock" --restart` to exercise the
same transfer offline with the current executable, including a source build.

On macOS/arm64, aarch64 guests run on Hypervisor.framework once the binary is
codesigned with the `com.apple.security.hypervisor` entitlement (the released
macOS binaries are); an unsigned one quietly uses the interpreter:

```sh
cargo build --release
scripts/sign-macos.sh        # ad-hoc signs target/release/{nixvm,run-elf} (again after any rebuild)
target/release/nixvm run --root ./alpine-rootfs -- /bin/sh
```

The HVF backend's own tests are `#[ignore]`d for the same reason
(`cargo test` can't sign its test binary):

```sh
scripts/hvf-test.sh          # builds, ad-hoc codesigns, runs the HVF tests
```

### Run a command

```sh
cargo build --release --features oci,fetch     # the released binaries have both
nixvm run -- cat /etc/alpine-release           # the first run pulls Alpine (3.5 MiB)
nixvm run -- sh -c 'echo hi > made-in-the-guest; ls'
nixvm shell                                    # a shell in the same place
```

`nixvm run -- <cmd>` runs the command in a Linux userland of its own, with
the current directory at `/work` (and as its working directory) and nothing
else of the host. When no root is named, the root is the **official Alpine
Linux image**, pinned by digest in the source (`image::ALPINE`:
`docker.io/library/alpine:3.22@sha256:49340b34…`, the multi-platform index,
so each guest architecture gets its own build). nixvm pulls it itself the
first time, says so in one line on stderr, and keeps it in the image cache
(`~/.nixvm/images`, see `NIXVM_CACHE` below); every later run starts from
that file and asks nobody. The pull is the host's: the guest still has no
network unless `NIXVM_NET=host` or `--allow-host` gives it one. What the
guest writes outside `/work` (and other shares) is gone when it exits.
A file the guest removed while it was still open there is kept under a hidden
name (`.nixvm-orphan-N`) in the share until its last user closes it, or the run
ends: also by `SIGINT`, `SIGTERM` or `SIGHUP` to nixvm, which stops the machine
first. Only `SIGKILL`, a crash or a power cut leaves that name behind; it can be
deleted.

| | |
|---|---|
| `--image NAME`, `--root DIR`, `--azusa`, `--root-qcow2 FILE` | another root (see below) |
| `--empty-root` | no root at all: an empty tmpfs, for a static binary in `/work` |
| `NIXVM_DEFAULT_IMAGE=NAME@sha256:…` | another default image (a mirror, an image of your own) |
| `--pull missing\|always\|never` (`NIXVM_PULL`) | whether the registry is asked what an image's tag names: only when the cache has no answer (the default), at every start, or never (start only what the cache has) |
| `--workdir DIR`, `--workdir-ro`, `--no-workdir` | which host directory is `/work`; read-only; none |
| `-v HOST:GUEST[:ro]` (`--volume`) | share one more host directory, as `docker run -v` writes it; repeatable |
| `--timeout DUR` | end the run after `30`, `30s`, `2m`, `1h` of wall-clock time: its processes are killed, a line on stderr says so, the exit status is 137. A guest whose every process sleeps with nothing to wake it (`pause()`) ends then too, as under `timeout DUR`; without a limit such a run is ended at once and reported as a deadlock |
| `--mem SIZE`, `--cpus N` | guest memory and virtual CPUs |
| `--interp` | the software CPU (rsemu), even where KVM or HVF would run it |
| `--jit`, `--jit=ir` | a software CPU on rsemu's translating engine (a build with the `rsemu-jit` feature only; `NIXVM_JIT` below) |
| `--env KEY=VAL`, `--user USER`, `--arch ARCH` | as for `--image` below |

The exit status is the command's (128 + the signal that killed it). A build
without the `oci` and `fetch` features can't pull, so there `run` without a
root is an error that says so, not a silent empty root.

Options come first, then `--` and the command (the `--` may be left out when
the command doesn't start with `-`). A word written as an option that isn't
one is an error that names it and the option it looks like — `nixvm run
--netwrok none -- sh` says ``unknown option `--netwrok` (did you mean
`--no-network`?)`` and starts nothing — and so it is for every other
command: `pull`, `images`, `restore`, `snapshot`, `ctl`, `update`, and
nixvm's own options of `convert`, `magick` and `ffprobe` (the tool's own
start with one `-`, or go after `--`). A value is the next word, not
`--option=value`.

A static ELF also runs directly, via the dev harnesses or the embeddable
`Sandbox::exec_elf()`:

```sh
# Run a statically-linked aarch64 ELF on the interpreter:
cargo run --bin run-elf -- ./some-static-aarch64-binary

# Same, for a statically-linked x86-64 ELF:
cargo run --bin run-elf-x86 -- ./some-static-x86_64-binary
```

Useful environment variables (both harnesses):

- `NIXVM_ROOT=/path/to/alpine-rootfs` — mount `/` as
  `overlay(passthrough(NIXVM_ROOT) read-only, tmpfs)` instead of a bare tmpfs,
  so the guest sees a real Alpine tree with a copy-on-write upper.
- `NIXVM_CPUS=N` — run guest compute on `N` host worker threads (the SMP
  scheduler); default is `1` (single-threaded cooperative scheduling). The
  `nixvm` CLI's `--cpus N` (on `run` and the one-shot commands) and
  `SandboxBuilder::ncpus` override it. The guest sees `N` CPUs everywhere it
  looks: `nproc`, `sched_getaffinity`, `/proc/cpuinfo`,
  `/sys/devices/system/cpu/online`. An embedder can change the CPUs and
  memory of a running VM with `Sandbox::resources()` (`set_cpus`,
  `set_memory`), up to the maxima given at boot
  (`SandboxBuilder::max_cpus`, `max_mem_bytes`); see `nixvm::resources`.
- `NIXVM_TRACE=1` — log every dispatched syscall (`pid`, `pc`, name, raw
  number, args) to stderr.
- `NIXVM_TIMING=1` — print where a run's time went to stderr: the package
  index open (or, with the host's own `/pkg/main`, its probe and the
  resolution of the root's packages), root and mounts, VM setup, guest run
  and teardown, and `/pkg/main` lookup and read counters — and the CPU
  backend the run got (`backend: kvm`, or e.g. `backend: rsemu (kvm:
  /dev/kvm: permission denied)`).
- `NIXVM_DEFAULT_IMAGE=NAME` — the image `nixvm run` and `nixvm shell` use
  when no root is named, instead of the official Alpine one. Name it by
  digest (`name@sha256:…`) so that it is pinned; e.g.
  `mirror.gcr.io/library/alpine@sha256:49340b34…` is the same Alpine from
  Google's mirror when Docker Hub rate-limits.
- `NIXVM_PULL=missing|always|never` — `--pull`'s default (see
  [images from a registry](#root-images-from-a-registry-and-a-persistent-root)):
  whether a start asks the registry what an image's tag names.
- `NIXVM_CACHE=DIR` — where images (`DIR/images`) and AzusaOS packages and
  root snapshots (`DIR/apkg`) are cached. By default `~/.nixvm`; when the
  home directory is missing or unwritable (`nobody`, `HOME=/nonexistent`),
  `$XDG_CACHE_HOME/nixvm`, else `nixvm-<uid>` in `$TMPDIR` (or `/tmp`), made
  mode 0700 and used only if it is a real directory (not a symlink) owned
  by this user and writable by no one else — so another user can't plant a
  cache there. If none is usable, nothing is cached: the AzusaOS root is made
  again on every run (slower, but it works).
- `NIXVM_SYSCALL_STATS=1` — at exit, print each syscall's count and host
  time, page faults by kind (file, anonymous, copy-on-write) and file blocks
  read in, sorted by time. Costs one atomic load per hook when off.
- `NIXVM_INTERP=1` forces rsemu and skips the hardware probes. The values
  `rsemu` and `nixvm` remain aliases. The CLI warns if KVM is present but
  inaccessible unless software execution was requested. Use
  `NIXVM_TIMING=1` to see which backend ran the guest.
- `NIXVM_JIT=1` (`nixvm run --jit`), in a build with the `rsemu-jit` feature
  only — runs a software CPU on rsemu's translating engine, which compiles
  guest code to host code inside the nixvm process (`NIXVM_JIT=ir`: the same
  blocks without generated code). Off by default and experimental: long
  computations run three to thirteen times faster on an AArch64 guest and
  one and a half to seven on an x86-64 one, short-lived processes slower,
  32-bit ARM userlands the same. See
  [docs/rsemu-parity.md](docs/rsemu-parity.md#translating-engines).
- `NIXVM_NET=host` — enable host-passthrough network egress: guest sockets to
  routable addresses reach the real internet via host sockets (native only;
  off by default = loopback-only). Lets `apk`/`wget`/`curl` fetch from the
  network. With any egress, loopback addresses (`127/8`, `::1`,
  `::ffff:127.0.0.1`) are the VM's own and never reach the host, and
  private, link-local, CGNAT and reserved addresses (`10/8`, `172.16/12`,
  `192.168/16`, `169.254/16`, `fc00::/7`, `fe80::/10`, …) are refused with
  `ENETUNREACH`: a guest gets the internet, not the host's LAN or a cloud
  metadata service.

## Control a running guest

Use a private socket directory outside the guest's mounts. Start a
long-running program in a populated Linux root.

```sh
nixvm run --root ./alpine --control "$HOME/vm.sock" --no-network \
    --cpus 1 --max-cpus 4 --mem 256M --max-mem 1G -- /bin/sleep 3600
```

From a second terminal, open a shell in the same guest or run an individual
command. The shell has its own terminal. Press **Ctrl-]** to detach and
use `sessions` and `attach PID` to reconnect.

```sh
nixvm ctl --control "$HOME/vm.sock" shell
nixvm ctl --control "$HOME/vm.sock" exec -- /bin/sh -c 'pwd && id'
nixvm ctl --control "$HOME/vm.sock" pause
nixvm ctl --control "$HOME/vm.sock" network allow example.org
nixvm ctl --control "$HOME/vm.sock" set-cpus 2
nixvm ctl --control "$HOME/vm.sock" set-memory 512M
nixvm ctl --control "$HOME/vm.sock" resume
```

A supervisor can pass a connected Unix stream using `--control-fd N` to
`run` or `restore`. Treat the connection as full administrative access to
the guest. The [management protocol](docs/control.md) covers persistent
connections, notifications, command I/O, console and VNC streams, and
snapshots. See [network changes](docs/network.md) and
[auto-growing ext4 on qcow2](docs/qcow2.md) for the runtime options.

## The network, by host name: `--allow-host`

`--allow-host NAME` (repeatable; `*.example.com` allows every name under
`example.com`, not the name itself) gives the guest the host's network for
those names only, on `nixvm run` and the one-shot commands:

```sh
nixvm run --image alpine:3.20 --allow-host dl-cdn.alpinelinux.org -- apk update
```

For a running guest, `nixvm ctl --control PATH network allow example.org`
replaces the allowlist. Use `network none` to disconnect the guest or
`network host` to lift the allowlist. Changing policy resets external
connections. See [live network control](docs/network.md) for DNS, link
addresses, MTU and the behavior of existing sockets.

- **DNS**: only allowed names resolve; any other is `NXDOMAIN`. nixvm sees
  every query the guest sends (UDP or TCP, to port 53 of any address) and
  remembers the addresses each allowed name resolved to: `A`/`AAAA`
  records, and the `ipv4hint`/`ipv6hint` of `HTTPS`/`SVCB` records (those
  whose target is the name itself or another allowed name; an alias to
  another name teaches nothing, the client looks that name up, allowed or
  not, itself). An address is remembered for its DNS TTL, at least 10
  minutes from when it was last resolved or connected to, at most a day;
  65,536 (address, name) pairs at most, the least recently used forgotten
  first. Expiration affects new connections only.
- **TCP** reaches only those addresses, and each connection's first bytes
  must name an allowed host that resolved to the address it went to: the
  TLS ClientHello's server name (SNI) or the HTTP/1.x `Host` header. Up to
  16 KiB is held back to read it; after that a TLS connection passes
  through untouched. A plain HTTP/1.x connection is followed request by
  request (keep-alive and pipelining, bodies by `Content-Length` or
  chunks), and every request's `Host` (or absolute-form URL) is checked
  before any of it goes; one asking to switch protocols (`Upgrade`, as a
  WebSocket does) ends the checking. Another name, or none (another
  protocol, a ClientHello without SNI or with ECH, ambiguous HTTP framing),
  resets the connection; an address no allowed name resolved to is
  `ECONNREFUSED`.
- **UDP** carries DNS for allowed names only (`EPERM` for anything else); no
  ICMP.

What this can't check: **inside TLS, only the server name is seen.** An
allowed TLS connection can carry HTTP requests for any host the same
server answers for: a CDN or shared host serving several sites may honour
an inner `Host` that differs from the SNI ("domain fronting"), and nixvm
can't see or stop that, since it doesn't decrypt anything. So allowing a
name served by a large CDN effectively allows whatever else that CDN
fronts and is willing to route. Likewise, after an HTTP `Upgrade` request
nothing more on that connection is checked, even if the server declines
to switch. In the library it is
`Network::allowlist(NameAllowlist::new().allow("example.com")?)`, and
`NameAllowlist::wrap` puts it over any `Egress`. An `Egress` of your own gets
the same hooks: `Egress::resolve` answers the guest's DNS,
`Egress::udp_allowed` decides each UDP datagram, and every byte of a TCP
connection goes through its `HostConn::send`, where an error resets the
guest's connection for good.

## Connections from outside: `-p`

Nothing outside a VM can connect to anything in it, and nixvm listens on
nothing, unless a port is published:

```sh
# The guest's port 8000 on the host's loopback, port 8080.
nixvm run -p 8080:8000 -- sh -c 'echo hello from the guest | nc -l -p 8000'
nc 127.0.0.1 8080                             # from another terminal

nixvm run -p 8000 -- nc -l -p 8000            # a port the system chooses:
# nixvm: published 127.0.0.1:41873 -> 8000/tcp
# nixvm: published [::1]:41873 -> 8000/tcp
```

`-p [host_ip:][host_port:]guest_port` (`--publish`, repeatable) is `docker
run -p` for one TCP port, with one difference that matters: **without an
address the port is published on the host's loopback only** (`127.0.0.1`
and `::1`), not to the network. Other machines reach it only when the port
names an address they can reach, as in `-p 0.0.0.0:8080:80`. A port that
can't be bound fails the start, naming it; when the run ends nothing is
left listening.

A published port is a way in to that one guest port and gives the guest
nothing: it can't open or see a host port, and what it can reach is
unchanged. With `--no-network` the port still works, as a way in only. The
guest sees an ordinary connection, from the peer's address where it can
name it and from the gateway `10.0.2.2` otherwise (always, for a port on
the loopback). A connection made before the guest listens is reset, the
VM takes at most 1024 inbound connections at once
(`NIXVM_LIMIT_INBOUND_CONNECTIONS`), and nixvm buffers nothing between
the host's socket and the guest. A VM with published ports can't be
snapshotted or updated in place yet (both are refused, saying so); UDP
and port ranges aren't published. In the library it is
`SandboxBuilder::publish(Publish::tcp(80).on_port(8080))`, and an embedder
can connect to a guest port with no host socket at all through
`kernel::Ingress`. See [docs/publish.md](docs/publish.md).

## Root images from a registry, and a persistent root

nixvm ships no images of its own: a guest root is an image from any OCI
registry, pinned by digest. With the `oci` and `fetch` features (`images`
names both), `image::pull` takes one for an architecture — over HTTPS in pure
Rust (rsurl, TLS on purecrypto; no C, no libc of its own, so it builds for
the libc-free fullrust target too), every manifest and blob checked against
its digest — caches its blobs and the flattened root (a squashfs file keyed
by the manifest digest) on disk, and mounts the root read-only straight from
that file. A later boot of a reference by digest makes no request at all.
`image::ALPINE` names the official Alpine image
(`docker.io/library/alpine:3.22@sha256:49340b34…`; the same digest works on
`mirror.gcr.io/library/alpine` when Docker Hub rate-limits). A tag-only
reference (`alpine:3.22`) works too, but only a digest pins what you get.

**A tag is asked for once.** Which image a tag names is the registry's to
say, so the first start by a tag asks it; the cache then remembers the
answer (the digest the tag named, and when), and later starts go by that
with no request at all, online or not, for as long as that image is in the
cache. That is `docker run`'s behaviour, and `--pull` (or `NIXVM_PULL`,
`SandboxBuilder::pull_policy`, `image::PullOptions::policy`) changes it the
same way:

| | |
|---|---|
| `--pull missing` (the default) | ask the registry only for what the cache doesn't have: a tag resolved before starts from the cache, even after the tag was moved |
| `--pull always` | ask what the tag names at every start (one request when nothing changed), and pull what it names now |
| `--pull never` | never touch the network: what isn't in the cache is an error |

`nixvm pull NAME` always asks, so it is also how a moved tag is followed. A
reference by digest names its content itself and starts from the cache under
every policy. The record of a tag is a few lines of text under
`images/tags/`; it only says which digest to start from, and everything read
after it is checked against that digest exactly as if the reference had
named it, so a record that was damaged or tampered with leads to content
that checks or to a new request, never to something unchecked.

`nixvm run --image`, the default root of `nixvm run`, `nixvm pull` and
`SandboxBuilder::image` all use this cache: the first start of an image
flattens it once, every later one opens the file (about 15 ms for Alpine and
40 ms for a 1.1 GiB Node.js image on KVM, where flattening them at each
start took 65 ms and 5 s). So does a restore of a snapshot whose root is an
image: it opens the root the cache keeps under the digest the snapshot
names, and makes it there first if it is gone.

**A local image is kept by what pins its layers.** `--image ./saved.tar`
and `--image ./layout-dir` (`image::local_image`) go through the same
`roots/`: the first start flattens the archive's layers into a root there,
and every later one reads the archive's manifest and config (a few
kilobytes, found by the tar's headers) and none of its layers. What the root
is kept under must say what is in it, whoever made the archive, and be cheap
to work out at each start:

- an **OCI layout** names its image manifest by digest; the manifest is
  checked against it and names each layer by digest, so the key is the
  manifest's digest — the one a registry's copy has, and the two share a
  root;
- **`docker save` output** names files, not digests, in its `manifest.json`,
  but the image's config lists the digest of each layer's uncompressed tar
  (`rootfs.diff_ids`): the key is a hash of that list. An archive whose
  config lists none is flattened in memory at each start, as before.

Each layer is checked against the digest that went into the key before a
root is made of it, so an archive can only be given the root of the layers
it really names; one that lies gets an error and nothing of it is kept. The
archive's size, modification time and inode are no part of the key — they
say nothing about its content, and another file can be given the same — and
neither is a hash of the whole file, which would read all of it at every
start. A gzipped or zstd-compressed archive has to be uncompressed at each
start to find its manifest: keep archives as plain tars (what `docker save`
writes) for a fast start.

**What is read from the cache is checked, never trusted.** The cache is
keyed by content: a blob by its SHA-256, a root by the digest of the manifest
it was made from, and nothing a guest does is written there. A root file ends
with a table of the SHA-256 of each 64 KiB of it and of the layers it was
made from, under a checksum. Opening it checks the table, the size and the
manifest (a file cut short, appended to or left by another image is made
again from the cached layers); each part is then checked against the table
the first time it is read, so a start reads and hashes only what the guest
uses. A part that doesn't match is made again from the layers, which are
themselves checked against their digests whenever they are read from the
cache; if that can't be done the read fails, the file is removed and the next
start pulls the image again. The table catches damage — a bad disk, a crash,
a partial copy. It is not a defence against someone who can write the cache
directory, who can rewrite file and table together; so a guest can't: where
a directory shared with a guest (`/work`, a `-v` or `SandboxBuilder::bind`
share) holds nixvm's cache — `nixvm run` in your home directory shares
`~/.nixvm` — the cache's `images` and `apkg` directories are read-only for
the guest, whatever name or link it reaches them by (`fs::Passthrough::protect`).
An embedder that mounts host directories of its own keeps the cache out of
them itself.

```sh
nixvm pull alpine:3.22@sha256:49340b34…   # fetch and flatten ahead of time
nixvm pull python:3.13                    # … or ask what a tag names now, and fetch that
nixvm images                              # the cached roots, their names, sizes and last use, and what each tag named
nixvm images prune                        # remove what no cached root needs
nixvm images prune --unused 30d           # … and roots not used for 30 days
nixvm images prune --layers               # … and the downloaded layers of the roots that stay
nixvm images prune --all                  # everything
```

`image::cached_roots`, `image::cached_tags` and `image::prune` are the same
for an embedder, and `image::cached_image_for` says whether an image can
start without a request. A prune keeps the record of each tag that leads to
a root it keeps, and removes the others.

32-bit ARM images are pulled by platform: `image::pull_platform` with
`oci::Platform::ArmV7` (`linux/arm/v7`, falling back to an unmarked `arm`
build, then `v6`) or `Platform::ArmV6`; `image::ALPINE`'s index has both. Such
a root boots on an aarch64 guest whose `EM_ARM` programs run as 32-bit tasks
on rsemu's AArch32 core (see [32-bit ARM](#32-bit-arm-armv7-armv6)),
chosen automatically when PID 1 is one.

`fs::Overlay::persistent` puts a host directory under the image as its
writable layer, so a development image is the official one plus a layer of
your own: install the tools once, in a guest with the network, and every later
guest over the same directory has them.

```rust
use nixvm::{Arch, fs::Overlay, image, vm::Vm};
let lower = image::pull(image::ALPINE, Arch::X86_64, cache_dir, image::PullOptions::default())?;
let root = Overlay::persistent(Box::new(lower), upper_dir)?;
// Once, with NIXVM_NET=host (or the embedder's network):
//     apk add git make gcc musl-dev
// From then on, guests booted over `upper_dir` have them.
let vm = Vm::boot_root(Box::new(root), vec!["/bin/sh".into()], 1 << 30)?;
```

`PullOptions` takes credentials, a mirror (`registry_base`), a proxy, extra
CA certificates and a custom connector (rsurl's `Connector`, re-exported as
`image::Connector`) for an embedder that routes connections itself.

The upper directory holds changed files at their paths, and deletions as
`.wh.<name>` marker files (the OCI-layer convention; see `src/fs/overlay.rs`).
Run as a host user who isn't root, the upper can't take a guest's `chown` to
root: `apk add` installs everything but reports those as errors (and exits 1).
A file's times in the upper are its host file's, to the nanosecond, there for
the next guest ([below](#file-times-birth-times-and-inode-flags)).

## File times, birth times and inode flags

Every file has its access, modification and status-change times to the
nanosecond and, where the filesystem records one, the time it was made.
`stat`, `fstatat`, `statx` and the 32-bit structures carry them;
`utimensat`, `futimens`, `utimes` and `utime` set them, with Linux's rules for
who may. They move when Linux moves them: a write or a truncation, a name
added to or taken from a directory, `chmod`/`chown`/an extended attribute/a
link for the status-change time, a read for the access time as `relatime`
has it (when it is not after the modification or change time, or is a day
old) unless the file was opened with `O_NOATIME`, has the no-atime flag, or
the mount is read-only. Mounts all behave as `relatime`: the `noatime`,
`strictatime` and `lazytime` mount options are accepted and change nothing.

Inode flags are what `chattr` and `lsattr` (and `FS_IOC_GETFLAGS`,
`FS_IOC_SETFLAGS`, `FS_IOC_FSGETXATTR`, `FS_IOC_FSSETXATTR`, `statx`'s
`stx_attributes`) work on. An immutable file refuses every change with
`EPERM` — writing, truncating, renaming, removing, linking, `chmod`, `touch`
— and an append-only one everything but appending, for root too, until the
flag is cleared; changing either takes `CAP_LINUX_IMMUTABLE`. A Darwin task's
`chflags` sets the same flags ([docs/darwin.md](docs/darwin.md)).

What each filesystem holds:

| Filesystem | Times | Birth time | Inode flags |
|---|---|---|---|
| tmpfs (`/tmp`, `/dev/shm`, an image's writable layer) | nanoseconds | yes | immutable, append-only, no-dump, no-atime: kept, and the first two enforced; any other is `EOPNOTSUPP`, as on Linux's tmpfs. New files inherit a directory's no-dump and no-atime |
| overlay (a root over an image or `--root DIR`) | a changed file's are its upper's; a file not yet changed shows the image's. Copying a file up keeps its times | the upper's: a file copied up was made then, as on overlayfs | in the upper: setting one on a file of the image copies it up first. A file of the image has none |
| host directory (`/work`, `--root DIR`, a persistent upper) | the host file's, both ways, to what the host's filesystem keeps | the host's, where it reports one (a macOS host moves it back to a modification time set before it) | on a Linux host, the host file's own, for files and directories: the host decides, so immutable and append-only need `CAP_LINUX_IMMUTABLE` *on the host* (`EPERM` without, as for any user there) and a guest can set nothing nixvm's user couldn't clear. Read by `lsattr`, not shown in `statx`. Never on a read-only mapping or a protected path. On macOS: none (`ENOTTY`) |
| ext4 disk (`--qcow2`, `--overlay-qcow2`, `--root-qcow2`) | whole seconds, kept across runs; a read doesn't move the access time | none | none (`ENOTTY`): fstool, which writes the disk, stores neither these nor the nanoseconds ext4 has room for |
| squashfs image (`--image`, a cached root) | the image's modification time, in seconds, for all three | none | none |
| `/proc`, `/sys`, `/dev`, cgroup2 | when the VM started (a cgroup's: when it was made) | none | none (`ENOTTY`) |

No filesystem here shares data between files. `FICLONE`, `FICLONERANGE` and
`FIDEDUPERANGE` answer what Linux's tmpfs answers (`EOPNOTSUPP`; `EXDEV`
between two mounts), so `cp --reflink=auto` copies and `cp --reflink=always`
fails; `copy_file_range` copies within one filesystem and is `EXDEV` across
two, and `sendfile` to a file opened with `O_APPEND` is `EINVAL`, as on Linux.
A snapshot keeps all of it for the in-memory filesystems
([docs/snapshot.md](docs/snapshot.md)).

## AzusaOS userlands

With the `apkg` feature, nixvm runs [AzusaOS](https://github.com/AzusaOS)
fully virtualized, from its signed packages — no FUSE, no host mounts:

```console
$ cargo build --release --features apkg
$ nixvm run --azusa -- sh -c '/pkg/main/dev-lang.python.core/bin/python3 --version; ls --version | head -1'
Python 3.12.8
ls (GNU coreutils) 9.3
```

`/pkg/main` is the package tree the apkg daemon gives AzusaOS, served inside
nixvm through the [`apkg`](https://crates.io/crates/apkg) crate: a full
package name (`sys-libs.glibc.libs.2.41.linux.amd64`) is the package's
directory, a shorter one (`sys-libs.glibc.libs`, `….2.38`) a symlink to the
version it resolves to (the newest, or the `stable` channel's pin;
`--azusa-channel latest` ignores pins). The signed index and each package's
SquashFS image — downloaded block by block as the guest reads it, every block
checked against the package's signed hashes — are cached in `~/.nixvm/apkg`
(`$NIXVM_CACHE/apkg`; see `NIXVM_CACHE` above for a user without a home), so a second run fetches nothing and works offline; the
index is refreshed when it's over an hour old.

The root is a tmpfs (or, with `--azusa-root DIR`, a host directory that keeps
what the guest writes), initialized by AzusaOS's own
`azusa.symlinks.core/azusa/makeroot.sh`, which PID 1 — the busybox of
`sys-apps.busybox.core` — runs inside the guest before the command: `/bin`,
`/lib64`, `/usr/…` link into `/pkg/main`, `/etc` comes from
`azusa.baselayout.core`. A persistent root is initialized once. The command
then runs from the root's `PATH` (`sh` is AzusaOS's bash). Set
`NIXVM_APKG_LOG=1` to see apkg's downloads.

apkg's queries work inside the guest as on an AzusaOS host: `apkg-ctl`
(`apkg-ctl provides bin/bash`, `apkg-ctl ls -d man/`) and any program
speaking apkg's ioctl protocol (`docs/ioctl.md` of the `apkg` crate) on a
descriptor of `/pkg/main` — the root opens, though it still can't be listed
— from 64-bit and 32-bit programs alike. They ask the guest's platform's
database by default; one naming another platform loads it. With the host's
own `/pkg/main` (below), they are passed to the host's daemon, which answers
them from apkg 0.0.12 on.

32-bit programs run on an x86-64 root by path
(`/pkg/main/dev-lang.python.core.linux.386/bin/python3`): their loader is
in the `linux.386` glibc package, and finds their libraries through the
cache compiled into it, `azusa.ldso.data.linux.386`'s, as on an AzusaOS
host. `/pkg/main/ld.so.cache`, the merged cache no AzusaOS loader reads
today, gets the i386 libraries too once the guest uses i386 packages, as
the apkg daemon's has them on a machine that runs i386 programs: not
before, so a run that uses none doesn't load (or download) their index.
The host's own `/pkg/main` (below) has the host daemon's: with the i386
libraries if it found the host runs i386 programs.

The packages are the host's architecture unless `--arch` picks the other:
`nixvm run --azusa --arch aarch64` boots an arm64 AzusaOS root (on the
interpreter on an x86-64 host). Its root is made by the x86-64 package's
`makeroot.sh` with `amd64` replaced by `arm64`, because the arm64
`azusa.symlinks.core` still carries an older script written for bash.
(`OpenOptions::arch` does the same from Rust.) AzusaOS's 32-bit ARM
(`linux.arm`) packages are only apkg itself, static: no root can be made
of them, so `--azusa` refuses `--arch armv7`/`armv6`. Its `apkg-ctl`
(`/pkg/main/azusa.apkg.core.linux.arm/bin/apkg-ctl`) runs in an arm64
guest started with it (a 32-bit ARM PID 1 starts on rsemu, which runs both;
see [32-bit ARM](#32-bit-arm-armv7-armv6)).

### The host's own `/pkg/main`

On a host that runs the apkg daemon itself (an AzusaOS host, or any Linux
host with the daemon: `/pkg/main` is its `fuse.apkg` mount), `--azusa` and
the one-shot tools use that mount instead: the guest gets it, read-only, at
its `/pkg/main`, and nixvm opens no package index at all — the packages are
already verified, unpacked and in the host's page cache. The guest sees the
same thing (the packages, read-only, nothing else of the host's): the mount
is walked one path component at a time, so no symlink in it reaches past it.
Files inside a package's directory (named by its full version) never change,
so their pages are kept across the guest's processes as `apkg`'s are.

It's used when the guest is the host's architecture (no `--arch`, or the
host's), the channel is the default, and the mount answers: a `stat` of its
`ld.so.cache` must come back within half a second (a dead daemon's mount
fails with `ENOTCONN`, a wedged one hangs), and the packages the root is
made of must resolve. Otherwise nixvm serves the packages itself, as above
(`NIXVM_TIMING=1` or `NIXVM_HOST_PKG_DEBUG=1` say why). `--no-host-pkg` or
`NIXVM_HOST_PKG=0` never uses it; `NIXVM_HOST_PKG=1` makes a host mount that
can't be used an error. The initialized root's snapshot is keyed on the
versions the host's links name, kept as `roots/<platform>.host.root` (a
`<platform>.root` of the same versions is used if there's one), so the
host upgrading one of those packages makes it again. A daemon that dies
mid-run makes the guest's next package reads fail (`EIO`/`ENOTCONN`).

From Rust, `azusa::open` opens the database and `Azusa::sandbox` sets a
`SandboxBuilder` up (`Vm::boot_azusa` for an interactive guest):

```rust
use nixvm::{Sandbox, azusa};
let az = azusa::open(&azusa::default_cache_dir())?;
let code = az
    .sandbox(Sandbox::builder(), &azusa::Root::Tmpfs, vec!["python3".into(), "--version".into()])?
    .build()
    .run()?;
```

Packages are x86-64 (`linux.amd64`), as `makeroot.sh` is; they run on KVM, or
on the interpreter elsewhere.

### The host's NVIDIA GPU (CUDA, NVENC, NVDEC) — opt-in

> **Security warning.** `--nvidia` exposes the host's NVIDIA kernel driver
> to the guest. That's a large body of privileged code, and the GPU's memory
> and engines are shared with the host. nixvm proxies the device files with
> an allowlist (below), but a driver bug stays reachable from a hostile
> guest: with `--nvidia`, the sandbox is weaker. Don't use it for input you
> wouldn't run on the host's GPU directly. It is never on unless asked for.

```console
$ nixvm run --azusa --nvidia -- nvidia-smi
$ nixvm run --azusa --nvidia -- ffmpeg -hwaccel cuda -i in.mp4 -c:v h264_nvenc out.mp4
$ nixvm run --image ubuntu@sha256:<digest> --nvidia -- ./my-cuda-program
```

`--nvidia` (or `NIXVM_NVIDIA=1`) needs KVM, an x86-64 guest on an x86-64
Linux host with the NVIDIA driver loaded, and this user able to open
`/dev/nvidia*` (usually the `video` group). The guest gets
`/dev/nvidiactl`, `/dev/nvidia<N>`, `/dev/nvidia-uvm` and the MIG monitor
capability (`/dev/nvidia-caps/`) as entries of its `/dev` (listed, with the
host's device numbers), plus copies of `/proc/driver/nvidia` and
`/sys/module/nvidia{,_uvm}`. Without the opt-in none of these exist.

Any root works: `--azusa`, `--image`, `--root`. For a root that isn't
AzusaOS's, the AzusaOS packages are mounted read-only at `/pkg/main` (the
host's own `/pkg/main` on an AzusaOS host, else apkg's cache) and the
driver's library directory is appended to the guest's `LD_LIBRARY_PATH`
— a read-only image layer's `ld.so.cache` isn't edited. Those libraries
are glibc's: a glibc image (Ubuntu, Debian, Fedora) loads them, a musl one
(Alpine) only through a glibc compatibility layer, though `nvidia-smi`
(linked against AzusaOS's own glibc under `/pkg/main`) runs in either.
A program that drops `LD_LIBRARY_PATH` won't find `libcuda`.

The guest's userspace driver (`libcuda`, `libnvidia-encode`, `libnvcuvid`,
`nvidia-smi`, …) must be exactly the version of the kernel module the host
has **loaded**. nixvm reads that version from the running module only
(`/sys/module/nvidia/version`, `/proc/driver/nvidia/version`), never from
the host's libraries or the module file on disk. So a host whose NVIDIA
packages were upgraded but not rebooted yet (an unattended upgrade) still
works: the guest gets the old, loaded version. The libraries come from the
AzusaOS package of that exact version,
`x11-drivers.nvidia-drivers.libs.<version>.linux.amd64` (on the guest's
`LD_LIBRARY_PATH`), and `nvidia-smi` from
`x11-drivers.nvidia-drivers.core.<version>.linux.amd64` (on its `PATH`).
Nothing is taken from the host. If apkg has no package of that version, the
run fails and says which version it needs. This works on any Linux host
with the driver, not just AzusaOS hosts.

How it works (`src/kernel/nvidia/`, after gVisor's nvproxy):

- each `ioctl` is copied into host memory, and every pointer in it is
  replaced by one to a host copy (control and allocation parameters,
  event buffers, the lists some commands point at). Every descriptor in it
  is replaced by the host one behind the guest's, and only ever an NVIDIA
  one. Only the escapes, control commands, object classes and UVM `ioctl`s
  that were reviewed get through (`src/kernel/nvidia/abi.rs`). Anything
  else fails as the driver fails what it doesn't know, and
  `NIXVM_LOG_DENIALS=1` logs it. UVM runs in multi-process sharing mode, so
  the driver never reaches nixvm's own memory through it;
- an `mmap` of a device maps it in nixvm and gives that host memory to the
  guest as guest-physical pages past its RAM, with a KVM memory slot of its
  own;
- memory the driver pins by address (`cuMemHostRegister`, CUDA's staging
  buffers) is first moved into shared host memory, which the guest then
  maps. That is capped at the guest's RAM.

From Rust: `nvidia::probe()`, then `Azusa::nvidia(builder, host)` for a
sandbox of any root (or `SandboxBuilder::nvidia` for your own userspace
driver); for an interactive `Vm`, `Azusa::nvidia_driver(host)` into
`BootOptions::nvidia`, then `Vm::boot_{root,azusa,image}_with_options`.
`tests/nvidia.rs` runs `nvidia-smi`, a CUDA program, NVENC and NVDEC in an
AzusaOS guest, `nvidia-smi` and the CUDA program in an Ubuntu image, and
`nvidia-smi` in a `Vm`, with `NIXVM_NVIDIA=1`.

## One-shot conversions

`nixvm convert` (or `nixvm magick`) and `nixvm ffprobe` run ImageMagick or
FFmpeg's `ffprobe` once on a file that may be hostile. If the input exploits
the tool, the exploit finds only the input and an empty output directory, and
it all goes away when the command ends:

```console
$ nixvm convert photo.png -resize 50% small.jpg
$ nixvm magick -size 64x48 xc:red red.png
$ nixvm ffprobe -v error -show_entries format=duration -of csv=p=0 clip.mp4
$ nixvm ffprobe -show_format https://example.com/video.mp4
$ nixvm magick identify https://example.com/photo.webp
$ nixvm convert 'https://example.com/anim.gif[0]' -resize 50% first.png
$ cat photo.png | nixvm convert png:- -write big.jpg -resize 10% thumb.jpg
$ curl -s https://example.com/clip.mp4 | nixvm ffprobe -show_streams -
```

Arguments naming host files are inputs: their bytes are copied into memory
and given to the guest read-only, at `/in`; so is standard input, read whole,
when an input is `-` (ImageMagick's `png:-` too): it becomes the file
`/in/stdin`, which the tool can seek in. For convert/magick the last argument
is the output, and so is the file of each `-write <file>`: the tool writes
them to an empty in-memory `/out`, and once it exits 0, those files (plus
ImageMagick's numbered `small-0.jpg`, … frames, which never replace an
existing file) are written to their host paths. Nothing else comes back:
other names, symlinks, directories are left behind, a failed or killed run
writes nothing, and two outputs of the same file name are refused up front.
`-write mpr:name`, `info:`, `null:` and `fd:N` aren't files and pass through.
`nixvm convert` runs IM7's `magick` with the same arguments (its `convert` is
deprecated and says so on every run). The guest has no `/work`, no host
directory, and no network (an `ffprobe` stream URL — rtsp, rtmp, mms — gets
it internet access, the host's loopback and private networks excepted);
stdout, stderr and the exit code are the tool's. `--timeout` (60 s by
default), `--mem` (2G), `--cpus` (1, or `NIXVM_CPUS`), `--max-input`,
`--max-output` and `--max-fetch` (1G each) come before the tool's arguments.

An `http://` or `https://` URL argument (for ImageMagick also `FMT:url` and
`url[0]`) is a file too, `/in/<last path segment>`, but its bytes aren't
copied in: the *host* reads the URL as the tool reads the file, and the
guest still has no network. The first request (`Range: bytes=0-`) learns
the size and is kept open as a stream; reads that go on from where a stream
is (or less than 64 KiB ahead of it) read on from it, a read elsewhere opens
another open-ended range there (two streams kept), and what arrives is cached,
so reading back is free. The one-shot tests serve generated media on
loopback. For a 2.9 GB MP4 with its index at the end, they verify that
`ffprobe` seeks to the index and fetches less than 8 MiB.
A server that ignores ranges has the file read whole (up to 512 MiB). Each
request carries `If-Range` with the first response's `ETag` (or
`Last-Modified`), so a file that changes on the server mid-run is an I/O
error to the tool, never a mix of two versions; going over `--max-fetch`
(body bytes received) is `EFBIG`. Only public addresses are fetched from —
the policy guest egress applies: a host name is refused if any address it
resolves to is loopback, private, link-local (`169.254.169.254`), CGNAT or
reserved, and the connection goes to the very addresses checked; redirects
(at most 5) are re-checked hop by hop, http(s) only. No proxy, cookies or
credentials are used. A URL that can't be opened fails before anything runs. Warm, a convert takes about 0.25 s and an
`ffprobe -version` 0.4 s: the root `makeroot.sh` makes is kept as a snapshot
in the package cache (`roots/`) and loaded into a fresh tmpfs each run, and
the libraries the tools map are read from their packages only where they're
touched (ffprobe maps ~470 MB of them, CUDA's among them, and uses little).

From Rust, `nixvm::oneshot::Job` does the same with bytes in and bytes out:

```rust
use nixvm::{azusa, oneshot::Job};
let az = azusa::open(&azusa::default_cache_dir())?;
let out = Job::new(["magick", "/in/a.png", "/out/a.jpg"])
    .input("a.png", std::fs::read("photo.png")?)
    .output("a.jpg")
    .run(&az)?;
if out.success() {
    std::fs::write("photo.jpg", &out.files[0].data)?;
}
```

`Job::input_url(name, url)` gives it a URL input (`Job::max_fetch` caps the
fetching, `Outcome::fetched` says how much there was), and
`Job::stdin(bytes)` gives the tool those bytes as its standard input (a pipe),
`Job::also_output(name)` brings back another file of `/out` under the same
rules, and `oneshot::write_outputs_to` writes each output to its host path.

For any run, `nixvm run --url-file /in/clip.mp4=https://example.com/clip.mp4
[--max-fetch 256M] -- ffprobe /in/clip.mp4` does the same (the file's directory
becomes a read-only directory of the URL files given in it), and from Rust:

```rust
use nixvm::{Sandbox, fs::UrlClient};
let client = UrlClient::new().max_fetch(256 << 20);
let clip = client.open("https://example.com/clip.mp4")?; // one request
Sandbox::builder()
    .url_file("/in/clip.mp4", clip)
    .command(["ffprobe", "/in/clip.mp4"])
    .run()?;
eprintln!("{} bytes fetched", client.fetched());
```

## Run Docker images

To run **Docker Engine inside a guest**, see [Docker inside nixvm](docs/docker.md).
The example starts a disposable, offline daemon. Use `--shell` to try a
local BusyBox image or [`--snapshot`](docs/docker.md#save-and-resume-a-live-docker-daemon)
to save and resume the VM with two containers, one paused.
The daemon uses `overlay2`. Try [guest bridge networking](docs/network.md#guest-bridges-and-containers)
or keep [named volumes on qcow2](docs/docker.md#keep-named-docker-volumes-across-boots).

Docker without dockerd: nixvm pulls an image (or reads a `docker save` /
OCI layout archive), flattens its layers into a read-only root under a
writable layer, and runs its entrypoint with its environment, working
directory and user, as `docker run` would. Build with the `oci` feature (and
`fetch` to pull natively). A pulled image's blobs and its flattened root are
[cached and checked](#root-images-from-a-registry-and-a-persistent-root):
the second run of an image starts from the root's file and asks the registry
nothing, whether it is named by digest (`name@sha256:…`) or by a tag the
registry has resolved before (`--pull always` asks again). A `docker save`
or OCI layout archive or directory is flattened into the same cache the
first time it is started, [keyed by what pins its
layers](#root-images-from-a-registry-and-a-persistent-root), and started
from there afterwards without reading its layers.

```sh
cargo build --release --features oci,fetch
target/release/nixvm run --image hello-world
NIXVM_NET=host target/release/nixvm run --image python:3.12-slim -- python3 -c 'print(1)'
target/release/nixvm run --image nginx:alpine --entrypoint sh -- -c 'nginx -t'
target/release/nixvm run --image ./saved.tar --user 1000:1000 -- id   # docker save output
target/release/nixvm pull ghcr.io/owner/image:tag
```

Arguments after `--` replace the image's `Cmd`; `--entrypoint`, `--user` and
`--env` work as in `docker run`. An image without a build for the host's
architecture runs as the other one on the interpreter (`--arch` picks).
`NIXVM_REGISTRY_USER`/`NIXVM_REGISTRY_PASSWORD` log in. They go only over
https (or to a registry on this machine), and `NIXVM_REGISTRY_HOST` binds them
to one registry: without it, any registry an image name points at receives
them.

`--arch armv7` (or `armhf`, `arm`) and `--arch armv6` take an image's 32-bit
ARM build (`linux/arm/v7`, `linux/arm/v6`), for `run --image` and `pull`
alike: its programs run as 32-bit tasks of an aarch64 guest, on rsemu's
AArch32 core ([below](#32-bit-arm-armv7-armv6)). `--azusa` refuses them:
AzusaOS's `linux.arm` database has only apkg itself (`apkg-ctl`), no
root to boot.

```sh
cargo build --release --features oci,fetch
target/release/nixvm run --image alpine:3.22 --arch armv7 -- uname -m   # armv8l
```

### 32-bit ARM (armv7, armv6)

32-bit ARM programs (`EM_ARM`: armhf/armv7, armv6) run the way Linux/arm64
runs them: as AArch32 tasks of an aarch64 guest, with the ARM EABI system
calls, signal frames, `[vectors]` kuser helpers and `uname -m` of `armv8l`.
The A-profile core of [rsemu-cpu-arm](https://crates.io/crates/rsemu-cpu-arm)
models a Cortex-A53 in AArch32 state: ARMv8-A's ARM and Thumb-2 instruction
sets with NEON (Advanced SIMD), VFPv4-D32, integer divide, the load-acquire /
store-release forms (`lda`, `stl`, `ldaex`, `stlex`), ARMv8's scalar
floating-point additions, the CRC32 instructions and the Cryptographic
Extension (AES, SHA-1, SHA-256, `vmull.p64`). `/proc/cpuinfo`, `AT_HWCAP`
and `AT_HWCAP2` say so (`neon`, `vfpv4`, `idiva`, `idivt`, `aes`, `pmull`,
`sha1`, `sha2`, `crc32`; `CPU architecture: 8`). Every build includes this
core.

- A 32-bit ARM PID 1 or a `linux/arm` image automatically selects rsemu
  through the CLI, `Sandbox` and `Vm`.
- The VM chooses its backend once. If an AArch64 program will launch
  32-bit ARM programs later, start it with `NIXVM_INTERP=1` on HVF hosts.
  HVF returns `ENOEXEC` for these programs.
- **Not supported**: half-precision arithmetic, which `AT_HWCAP` doesn't
  offer (`fphp`, `asimdhp`).
- rsemu interprets every instruction, so a 32-bit ARM guest runs at
  interpreter speed (30 to 50 million instructions a second: about 1 MB/s
  of SHA-256, 1 to 2 MB/s out of `gzip -d`), without hardware acceleration
  even on an arm64 host. Its translating engine (`NIXVM_JIT`, above)
  covers Thumb-2, which is what an armhf userland is made of: busybox's
  `sha256sum` and `gzip` take a third to a quarter of the time with it,
  and code that runs only a few times takes longer.
  [docs/rsemu-parity.md](docs/rsemu-parity.md#speed) has the measurements,
  Debian's `apt` among them: `apt-get install build-essential` completes,
  in tens of minutes.
- A 32-bit ARM program is not told of `lpae` (`/proc/cpuinfo`, `AT_HWCAP`),
  which arm64 tells every one of: the core has no LPAE, and its `ldrd` and
  `strd` are not the single accesses the bit promises.

CI boots the official Alpine image's `linux/arm/v7` build (by digest) this
way on every push (`tests/arm32.rs` and `nixvm run --arch armv7`).

As a library, `nixvm::oci::pull` (or `oci::Image::from_archive`) gives an
image and `vm::Vm::boot_image` boots it as a guest you drive — write its stdin,
pump its output, interrupt it, read its exit code — or
`Sandbox::builder().image("alpine:3.20")` runs it like the CLI does
(`oci::pull_platform` and `.platform(oci::Platform::ArmV7)` for 32-bit ARM).

In the browser the pull goes over the guest's own network link: the page
brings up a `Network` on its packet tunnel (the live demo's grouterd
WebSocket), `ImagePull.pull_over(net)` fetches the image over it with nixvm
doing the DNS, TLS (purecrypto, pure Rust) and HTTP itself — so CORS never
applies and no proxy is needed — and `Terminal.from_image_on(pull, net, args,
env)` boots it on that same link. The live demo does this with
[`?image=<name>`](https://karpeleslab.github.io/nixvm/?image=alpine:3.20)
(and `&cmd=` to replace the image's command). A page without a tunnel can
instead fetch each request `ImagePull` names itself (through a CORS proxy)
and feed the responses back, or hand `Terminal.from_image_archive` a
`docker save` file the user picked.

## Run GitHub Actions workflows locally

`nixvm actions` runs a repository's workflows on your machine: each job in a
disposable VM started from an OCI image, with no Docker daemon. nixvm reads
the workflow files itself (jobs and `needs:`, matrices, `${{ }}` expressions,
`run:` steps, JavaScript and composite actions, `actions/checkout` from your
working tree), and a job never changes your working tree. Build with the
`actions` feature; [docs/actions.md](docs/actions.md) says what is covered and
what is not (services, Docker actions, reusable workflows).

```sh
cargo build --release --features actions
target/release/nixvm actions --list          # the workflows and their jobs
target/release/nixvm actions                 # every workflow that runs on push
target/release/nixvm actions ci -j test      # one job, and the jobs it needs
```

## GUI apps: the built-in Wayland display

nixvm runs a Wayland compositor of its own for the guest — no compositor (and
no X server) inside it. Guest apps connect to `/tmp/wayland-0` as to any
compositor and draw into shared memory; nixvm composites their windows into
one frame and feeds keyboard and pointer input back.

```sh
target/release/nixvm run --root ./alpine-with-foot --display 1024x768 \
    --display-png shot.png -- foot
```

`--display WxH` gives the guest the display, with `WAYLAND_DISPLAY` and an
`XDG_RUNTIME_DIR` set; `--display-png` saves the frame whenever it changes.
foot, GTK 3 apps, weston's clients and Chromium
(`--ozone-platform=wayland`) run on it. The window policy is a kiosk's:
toplevels fill the display, the newest on top with the keyboard; dialogs are
centered; menus and other popups go where their positioner puts them. It
speaks `wl_compositor`, `wl_subcompositor`, `wl_shm`, `wl_seat` (pointer and a
US keyboard), `wl_output` + `xdg-output`, `xdg-shell`, `xdg-decoration`,
`wp_viewporter` and a data device (a clipboard shared by the guest's apps).
Apps render in software unless nixvm is built with `--features gpu` and run
with `NIXVM_GPU=egl`: then it also offers `zwp_linux_dmabuf_v1`, and GL apps
(Mesa's Wayland EGL: es2gears, weston-simple-egl, GTK's GL area; Chromium
with GPU rasterization and compositing) render on the virtual GPU and show
up. With a GPU the compositor itself draws on it
too: windows are textures in the GPU's context, a GPU buffer is copied in
GPU-to-GPU and the frame is read back only when it is taken (and only what
changed) — es2gears at 1024×768 runs at ~2500 frames/s instead of ~580
when every commit was read back (`NIXVM_DISPLAY_GL=0` keeps the CPU
compositor). See the GPU section of ROADMAP.md.

### X11 apps

`--x11` runs X11 apps on the same display, through the root's own Xwayland
(Alpine: `apk add xwayland`), rootless, with nixvm as its window manager —
the way wlroots and weston host Xwayland:

```sh
target/release/nixvm run --root ./alpine-with-xwayland --display 1024x768 \
    --vnc --x11 -- xterm
```

nixvm makes the X socket (`/tmp/.X11-unix/X0`) and sets `DISPLAY=:0`, then
runs the command under `/bin/sh`, which starts Xwayland in the background
first (`ps` shows it); it lives as long as the guest. Each X window is a
surface of its own on the compositor, under the same policy as Wayland
windows: a toplevel fills the display, newest on top with the keyboard
(X input focus follows); a dialog — a transient window, a dialog type, or a
fixed size — is centered at its size; menus, tooltips and override-redirect
windows stay where X puts them, above the rest. The X `CLIPBOARD` and the
compositor's selection are one (large texts go INCR), so copy and paste
work between X apps, Wayland apps and a VNC viewer. With a GPU
(`--features gpu`, `NIXVM_GPU=egl`) Xwayland renders with glamor on it and
GLX apps (glxgears) use virgl. xeyes, xterm, xclock and glxgears run; a
root for them: `apk add xwayland xterm xeyes font-misc-misc mesa-dri-gallium
mesa-demos` (run `mkfontdir` on the font directories if the packages'
scripts didn't). `NIXVM_X11_LOG=1` shows Xwayland's own messages,
`NIXVM_XWM_DEBUG=1` the window manager's.

As a library, `Sandbox::builder().display(w, h)` and `Sandbox::display()`
give a [`display::Display`](src/display/mod.rs) handle: `frame()` hands over
the RGBA frame when it changed (each call is a presentation: the apps' frame
callbacks fire), `input()` sends pointer, keyboard, scroll and resize events,
`png()` encodes it. The compositor is pure Rust with no threads, so it builds
for the browser (wasm) too, where the embedder draws the frames on a
`<canvas>` — or, with the GPU on, `present()` blits them onto the WebGL2
canvas the GPU renders with, and no pixels leave the GPU.

### Over VNC

A build with `--features vnc` serves the display to any VNC viewer — the
picture, keyboard and pointer, the clipboard both ways (the guest apps'
`wl_data_device` selection), and the viewer's window size (a viewer that
resizes resizes the display):

```sh
target/release/nixvm run --root ./alpine-with-foot --display 1024x768 \
    --vnc 127.0.0.1:5900 -- foot
vncviewer 127.0.0.1:5900
```

`--vnc` takes `host:port`, `:port` or a Unix socket path (default
`127.0.0.1:5900`). It speaks RFB 3.8 (and 3.3/3.7) with Raw and ZRLE,
DesktopSize/ExtendedDesktopSize, QEMU extended key events (layout-independent
keys) and audio, and the extended clipboard (UTF-8). **VNC's security is
weak**: its password authentication (`--vnc-password`, `--vnc-password-file`)
is an 8-byte DES challenge a recorded session can be brute-forced from, and
nothing is encrypted. nixvm refuses an address other machines can reach
without a password; every local user can reach a loopback one, so a TCP
address given no password gets a random one for the run, printed on stderr.
`--vnc-no-password` opts out of that on a loopback address (security type
None: **any local user can then connect** and drive the VM; it is an error
beside a password option or with an address other machines can reach).
A Unix socket path is mode 0600 and lets in only its owner's UID, so it needs
no password. Reach a loopback address from elsewhere through an SSH tunnel
(`ssh -L 5900:127.0.0.1:5900 host`). With `--control`, the listener can be
started, stopped and given a new password while the VM runs, across live
updates too, even on a VM started without `--vnc`: `nixvm ctl --control PATH
vnc status|enable [ADDR]|disable|disconnect|password set|none|generate`
([details](docs/control.md#the-vnc-listener)). As a library,
`Sandbox::console()` gives the VM's [`console::Console`](src/console.rs)
(screen, controls, clipboard, sound) and `nixvm::vnc::serve` serves any
console.

## GUI: the guest's own display server (KMS and evdev)

`--kms WxH` (`SandboxBuilder::kms`) gives the guest emulated devices for an
X server or Wayland compositor of its own instead: a KMS display,
`/dev/dri/card0` (one CRTC, a `Virtual-1` connector preferring `WxH` and
offering the standard modes, an EDID naming them, primary and cursor
planes; legacy and atomic modesetting, dumb buffers, PRIME, flip and vblank
events at a virtual 60 Hz), a keyboard `/dev/input/event0` (with autorepeat:
`EVIOCGREP`/`EVIOCSREP`) and an absolute pointer `/dev/input/event1`
(evdev, as libinput and libevdev read them), the sysfs entries and udev
database libudev looks for, and `/dev/tty0`..`tty7` for an X server to take
a VT. Its frames go to the same frontends as the built-in display's
(`--vnc`, `Sandbox::console()`; `--kms-png PATH` saves them), and a viewer
that resizes changes the connector's preferred mode, as a monitor swap
(disconnected, then connected with the new modes, each a hotplug event):
weston and wlroots compositors take the new size, and Xorg's RandR offers
it as the preferred mode (`xrandr --auto`).

There is no logind or seatd in the guest, so tell the compositor to open
the devices itself: `LIBSEAT_BACKEND=noop` for weston and wlroots (sway,
cage); Xorg as root needs nothing. With software rendering:

```sh
NIXVM_NET=host nixvm run --image alpine:3.22 --kms 1024x768 --vnc -- sh -c '
  apk add weston weston-backend-drm weston-shell-desktop weston-terminal font-dejavu xkeyboard-config
  LIBSEAT_BACKEND=noop weston --backend=drm --renderer=pixman'
NIXVM_NET=host nixvm run --image alpine:3.22 --kms 1024x768 --vnc -- sh -c '
  apk add xorg-server xf86-input-libinput xterm font-misc-misc xkeyboard-config xkbcomp
  Xorg :0 vt1 -sharevts -novtswitch & sleep 3; DISPLAY=:0 xterm'
```

wlroots compositors need software rendering too: `LIBSEAT_BACKEND=noop
WLR_RENDERER=pixman WLR_NO_HARDWARE_CURSORS=1 cage -- foot` (or `sway`).
All of these run in `tests/kms.rs` (`NIXVM_OCI_TESTS=1`: weston, its panel
launcher and a resize; Xorg with xterm and `xrandr`; cage and sway), with
a raw-ioctl client (`tests/guest/kms_dumb.c`) that needs no network. A machine with these
devices can't be snapshotted yet.

## Sound: an ALSA card

`--sound` (`SandboxBuilder::sound`) gives the guest a sound card, `nixvm`,
with either display or none: ALSA's control device `/dev/snd/controlC0`
(a Master playback volume and switch, a Capture volume and switch), one PCM
device to play to (`pcmC0D0p`) and record from (`pcmC0D0c`), and the PCM
streams' period timers (`/dev/snd/timer`), with the kernel's own ioctl ABI
(64-bit, and i386 and armhf tasks with either `time_t`), found through
`/proc/asound`, sysfs and the udev database. It takes 8-bit, 16-bit,
24-bit, 32-bit and float samples, one to eight channels, any rate from
8 kHz to 192 kHz, read/write or mmap access, as alsa-lib and PulseAudio
use it; a stream plays in real time whether or not anyone
listens, underruns as hardware does, and records silence when nothing is
sent.

What plays goes to the console at the stream's own rate as 16-bit mono or
stereo (more channels folded into two; the card doesn't resample — the
VNC server converts to what each viewer asked for), the latest half
second kept: `--vnc` viewers that speak the QEMU audio extension hear it,
and `Sandbox::console()`'s `audio_out` (or `Sandbox::sound()`) reads it.
The extension has no way back, so what a stream records comes from the
library: `audio_in`'s `write`, in the format `format()` says (the capture
stream's rate, one or two channels).

```sh
NIXVM_NET=host nixvm run --image alpine:3.22 --sound --kms 1024x768 --vnc -- sh -c '
  apk add alsa-utils; aplay -l; speaker-test -c 2 -t wav -l 1'
```

`tests/sound.rs` runs a raw-ioctl client (`tests/guest/alsa_tone.c`: tones
played with `WRITEI` and through the mapped buffer, an underrun, capture)
as an x86-64 and two i386 programs and checks the samples bit-exact through
`AudioOut` and a VNC viewer; with `NIXVM_OCI_TESTS=1`, Alpine's `aplay`,
`amixer` and `arecord`, and PulseAudio's `paplay`. A machine with a sound
card can't be snapshotted yet.

## Embedding: run one command

`Sandbox::execute()` runs a command for a program embedding nixvm: the guest
gets the stdio, working directory, binds, network and limits it is given and
nothing else, nothing is printed, and the result says how the run went.

```rust
use nixvm::sandbox::{Capture, Network, Sandbox};

let out = Capture::new();
let outcome = Sandbox::builder()
    .root_dir("/srv/alpine")                  // an extracted rootfs, read-only under a tmpfs
    .no_work_dir()                            // no implicit /work
    .bind("/home/me/project", "/home/me/project")
    .cwd("/home/me/project")
    .network(Network::None)                   // or Network::Host, or an Egress of your own
    .wall_time(std::time::Duration::from_secs(60))
    .stdout(out.writer())                     // any Write; stdin/stderr likewise
    .shell("echo hi; pwd")
    .execute()?;
// outcome.exit_code, .signal, .limit (wall/CPU time, memory), .unsupported
// (syscalls nixvm lacks), .notices (faults, limits, policy denials), .backend
```

`SandboxBuilder::mount` puts a filesystem of your own at a guest path,
`on_notice` sees the kernel's notices as they happen, and
`GuestMemory::with_default_layout`, `GuestMemory::calibrate_vdso` and
`vcpu::select_or_interpreter` are there for assembling a guest by hand.

The library reads no environment variables: the `NIXVM_*` switches below are
honoured by the `nixvm` binaries, which install them with
`nixvm::env::Env::from_process().install()`. An embedder gets the defaults
unless it installs settings of its own (`Env::new().with("NIXVM_TRACE", "1")`).

## Default sandbox layout

```
/           a tmpfs layer over a read-only root: for `nixvm run` and `nixvm shell`
            the official Alpine image unless --image, --root, --azusa or a qcow2
            root names another (--empty-root: the tmpfs alone, which is also the
            library's `Sandbox::builder()` default)
/work       the host's current working directory, passed through read-write
            (--workdir DIR: another; --workdir-ro: read-only; --no-workdir: absent)
<guest dir> each `-v HOST:GUEST[:ro]` (`SandboxBuilder::bind`, `bind_ro`)
            (in /work and these, nixvm's own cache directory is read-only)
/tmp,/dev,  synthesized in-sandbox (tmpfs / devfs / procfs / sysfs)
/proc,/sys
```

## Design notes

- **Single crate, feature-gated deps.** Everything lives under one `nixvm`
  crate (`abi`, `vcpu`, `loader`, `fs`, `kernel`, `image`, `sandbox`) instead
  of a workspace; heavy or platform-specific dependencies are opt-in cargo
  features (`hvf`, `kvm`, `interp`, `fstool`, `wasm`, `cli`) rather than
  separate crates. The core builds fully offline with zero third-party
  dependencies.
- **`unsafe` policy.** `unsafe` is confined to five documented sites; the
  interpreter and kernel paths have none. (1) `vcpu::hvf` — the
  Hypervisor.framework FFI (`hv_vm_*`/`hv_vcpu_*`) — and `vcpu::kvm`, its
  Linux equivalent (hand-rolled `/dev/kvm` ioctls, structs verified against
  the kernel headers, plus the mmap'd per-vcpu `kvm_run` page).
  (2) `vcpu::region` — one 16 KiB-aligned `alloc_zeroed`
  allocation of guest RAM (a hardware backend maps its raw pointer into the
  guest; safe `std` can't express over-aligned allocation), with all raw
  pointer access wrapped in checked copy methods. (3) `fs::passthrough` —
  hand-declares a handful of dirfd-relative `*at(2)` FFI calls (`openat`/
  `unlinkat`/`mkdirat`/`symlinkat`/`renameat`/`readlinkat`/`fdopendir`/
  `readdir`) because safe, TOCTOU-free path confinement genuinely requires them
  and `std` exposes none of it. Resolution walks the host path one component at a time
  from a dirfd opened on the mount root, with `O_NOFOLLOW` on every
  component; a symlink is never handed to the kernel to auto-follow — its
  target is read and re-spliced into the walk, re-anchored so an absolute
  target or a `..` chain can never resolve above the mount root. The final,
  actual I/O syscall is always issued directly against `(parent_dirfd, name)`
  with `O_NOFOLLOW`, so even a symlink swapped in mid-race fails safely
  instead of redirecting the I/O.
  (4) `kernel::egress` — `setsockopt(2)` on a host socket, for the keepalive
  and linger options a guest sets that `std` has no call for, and `ioctl(2)`
  (`SIOCOUTQ`; `getsockopt(SO_NWRITE)` on macOS) to see what the peer hasn't
  acknowledged yet, which a guest's lingering `close` waits for.

## Fuzzing

The guest is the adversary, so the syscall engine is fuzzed.
[`tests/fuzz_syscalls.rs`](tests/fuzz_syscalls.rs) boots the real kernel under a
scripted vCPU that executes no instructions: it issues generated system calls and
faults for several tasks, with hostile pointers, lengths and structures, on the
x86-64, aarch64, i386 and ARM32 tables and with the console devices attached. The
host must not panic (a debug build checks arithmetic overflow), size an allocation
by a number from the guest, or hang. `cargo test` runs 400 cases of each from a
fixed seed, in a few seconds. A long run takes a seed from the clock and prints it:

```sh
NIXVM_FUZZ_SECS=300 cargo test --test fuzz_syscalls -- --nocapture
```

A failure prints its seed and the calls that reproduce it, minimized, as the body
of a regression test; the other knobs (`NIXVM_FUZZ_SEED`, `NIXVM_FUZZ_CASES`,
`NIXVM_FUZZ_KEEP_GOING`, ...) are listed at the top of the file.
`NIXVM_FUZZ_ALLOC_REFUSE` fails an allocation over the fuzzers' cap instead of
stopping the run at it, to go on past a finding that is known; none is at the
moment. A release build makes about five times the calls a second and finds
panics, but not the overflows a debug build checks for.

What nixvm reads from a file or from a registry is whatever its author says, and
is fuzzed the same way, by more test files on the same harness (the same knobs,
a seed and a minimized reproducer, the allocation cap and the time bound):

- [`tests/fuzz_snapshot.rs`](tests/fuzz_snapshot.rs): snapshot files, changed as
  bytes (with the framing's checksums made right again, so that lengths that lie
  get past them), as chunks, and as records (fields of the CBOR changed and
  written back under a valid digest). Each goes to `snapshot info`, `ls`,
  `extract` and `core` and to the restore; one that restores is run for a while
  and snapshotted again. A snapshot is refused with what is wrong with it, or it
  is a machine that runs.
- [`tests/fuzz_loaders.rs`](tests/fuzz_loaders.rs): ELF programs (64- and 32-bit,
  static, PIE, with an interpreter; program headers, dynamic sections and
  relocations that lie) through the loader and through `execve`, with `#!`
  scripts; with `--features darwin`, Mach-O programs thin and fat, dyld, and the
  shared cache's slide info.
- [`tests/fuzz_images.rs`](tests/fuzz_images.rs) (`--features oci`): a pull
  answered by a registry that says anything (the pull is a state machine that
  does no I/O, so no network is used), `docker save` archives and OCI layouts,
  layer tars with every kind of entry through the flattener, whose result is
  unpacked and mounted, gzip and zstd bombs, and the text on the way (JSON,
  references, `--user` against the image's `/etc/passwd`), with
  `NIXVM_DENY_SYSCALLS` and the control socket's frames; and a squashfs image
  a user mounts, changed as bytes.

The devices a guest drives and the peers nixvm talks to are fuzzed too:

- [`tests/fuzz_gpu.rs`](tests/fuzz_gpu.rs) (`--features gpu`): the virtual GPU
  on a backend that draws nowhere: shaders (TGSI text made by a grammar, through
  the parser and the translation to GLSL), and resources, transfers and virgl
  command buffers of every command with fields of the right kind or anything.
- [`tests/fuzz_devices.rs`](tests/fuzz_devices.rs): the device nodes, by a
  scripted guest whose ioctls carry the structures each device reads (the
  display card's modes, framebuffers, properties and atomic commits, sound
  streams' parameters and pointers, input devices, terminals, the render node),
  while the host's side acts between the calls as a frontend does (frames read,
  resizes, keys, scrolls, sound played and recorded). The syscall fuzzer's
  machine with devices makes such calls too.
- [`tests/fuzz_display.rs`](tests/fuzz_display.rs): the Wayland compositor, by
  a scripted guest that plays one to four clients (windows, popups, subsurfaces,
  buffers in pools of its memory, cursors, selections, requests with their
  arguments shaped and now and then no message at all), on the software
  compositor and, with `gpu`, on the GPU's; and the X window manager, by a
  guest that is also its X server (replies and events about windows there are
  and aren't) and Xwayland.
- [`tests/fuzz_net.rs`](tests/fuzz_net.rs) (`--features vnc,tunnel,fetch,oci`):
  a viewer of the VNC server and a controller on the control socket, each over
  a socket pair; what a guest sends through the network policy (TLS hellos,
  HTTP requests, DNS) and the answers that come back; IP packets from a
  tunnel's other end into the TCP/IP stack a guest's connections end in; HTTP
  responses to the reader of files of URLs, from a listener on loopback; and
  the text a release is described by. No network is used.

```sh
cargo test --features oci,darwin,gpu,vnc,tunnel,fetch --test 'fuzz_*' --no-fail-fast -- --nocapture
NIXVM_FUZZ_SECS=300 cargo test --features oci --test fuzz_images image_pull -- --nocapture
NIXVM_FUZZ_SECS=300 cargo test --features gpu --test fuzz_display -- --nocapture
```

[`fuzz/`](fuzz) has the same targets for
[cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) (a nightly toolchain),
where libFuzzer chooses the bytes by the coverage they reach; the snapshot target
wants the committed snapshots to start from:

```sh
cargo +nightly fuzz list
cargo +nightly fuzz run snapshot fuzz/corpus/snapshot tests/fixtures -- -max_total_time=600
```

Not fuzzed yet: the control socket's commands on a machine that runs (they are
on one that doesn't), the apkg index and its package files, ext4 and qcow2 disks
a user mounts (a qcow2's backing file is followed wherever it names: keep such
disks to ones you made), the image cache's sealed entries, the live-update
handoff between two nixvm processes, a Darwin guest's resolver against a
resolver that lies, and a GPU that draws (the EGL and WebGL2 backends).

## Limits and isolation

A guest can't exhaust the host: file data in guest memory, tasks, open files, guest RAM
and disk growth in host directories all have ceilings, and hitting one is an ordinary
error in the guest. A write or send is copied out of guest memory a piece at a time, as
the pipe, socket or host stream takes it, and a call over a range of the address space
costs what is mapped there, not what the guest says its length is. Defaults come from `Limits::for_this_host()`, and can be set with
`SandboxBuilder::limits`, `Vm::set_limits` or the `NIXVM_LIMIT_*` environment variables
listed under Phase 9 in [ROADMAP.md](ROADMAP.md). CPU and run time have no default limit,
since nothing can guess what a job needs: set them for untrusted work.

The guest kernel implements Linux namespaces, including unprivileged user
namespaces. Tools like bubblewrap and [Docker Engine](docs/docker.md) can run
inside the VM. Use a separate VM for each trust domain. For an offline guest,
use `--no-workdir --no-network` to omit the default writable host share at
`/work` and disable network egress.

What widens that boundary is opt-in, each off unless asked for: the host's
network (`NIXVM_NET=host`, `--allow-host`), more host directories (`-v`), the
[control socket](docs/control.md) (`--control`: full administrative access to
the guest for whoever can open it), the host's NVIDIA GPU (`--nvidia`), a VNC
listener (`--vnc`), and [published ports](docs/publish.md) (`-p`: anyone who
can reach the host address reaches that guest port, so the default address
is the loopback).

On top of that, the embedder can refuse syscalls to the whole guest, whatever it does
inside: `SandboxBuilder::syscall_policy`, or `NIXVM_DENY_SYSCALLS=@mount,ptrace:kill`
(see `src/policy.rs`). Refusals are logged with `NIXVM_LOG_DENIALS=1`.

## License

MIT — see [LICENSE](LICENSE).
