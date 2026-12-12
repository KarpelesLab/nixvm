# Darwin guests: a second personality

nixvm runs Linux programs by being their kernel. This is the plan, and the
state, for running **Darwin (XNU) programs** the same way: a macOS userland
— Mach-O binaries, `dyld`, libSystem — on nixvm's kernel objects, with no
macOS kernel and no Apple hardware. BSD guests may follow much later on the
same seams.

Everything here is behind the `darwin` cargo feature (off by default; not in
the release set yet). A build without it compiles none of it, and the Linux
syscall path costs nothing extra.

ABI facts come from public documentation and Apple's open-source XNU, dyld
and libSystem trees (apple-oss-distributions); nixvm's implementation is its
own. Nothing from a macOS image is committed to this repository.

## Where it stands (round 1, December 2026)

| | |
| --- | --- |
| Mach-O | thin and fat (`FAT_MAGIC`, `FAT_MAGIC_64`) files; arm64, arm64e and x86-64 slices told apart; `LC_SEGMENT_64`, `LC_MAIN`, `LC_UNIXTHREAD`, `LC_LOAD_DYLINKER` (`src/darwin/macho.rs`) |
| Loader | program at its own addresses (no ASLR), `dyld` slid just above it, 16 KiB-page commpage at `0xFFFFFC000`, dyld's startup stack (`src/darwin/load.rs`) |
| Entry | arm64 `svc #0x80`, `x16` the call, `PSTATE.C` errors, two-register returns; on rsemu's AArch64 core (`src/kernel/darwin/`) |
| BSD calls | ~120 numbers: files (`open`/`openat`/`read`/`write`/`pread`/`stat64`/`fstat64`/`lstat64`/`fstatat64`/`getdirentries64`/`readlink`/…), descriptors (`dup`/`dup2`/`pipe`/`fcntl` incl. `F_GETPATH`/`ioctl` tty basics), memory (`mmap` 16 KiB-aligned, `munmap`, `mprotect`, `msync`), identity, `kill`, `wait4`, `sigprocmask`, `sigaction` (`SIG_DFL`/`SIG_IGN`), `getrlimit`, `gettimeofday`, `getentropy`, `ulock_wait`/`ulock_wake`, `sysctl`/`sysctlbyname`, `csops`, `issetugid`, `thread_selfid` |
| Mach traps | `task_self`, `thread_self`, `host_self`, `mach_reply_port`, `thread_get_special_reply_port`, port allocate/construct/deallocate (names only), `mach_vm_allocate`/`_map`/`_deallocate`/`_protect`, `mach_absolute_time`, `mach_timebase_info`, `mach_wait_until`, `swtch_pri`/`thread_switch`, `pid_for_task`; `mach_msg` fails (`MACH_SEND_INVALID_DEST`) |
| Platform calls | `thread_set_tsd_base` (`TPIDRRO_EL0`), cache maintenance |
| Tested by | `tests/darwin.rs`: a static `LC_UNIXTHREAD` program and an `LC_MAIN` program run through a stand-in dyld (`tests/darwin/dyld.S`), built at test time with `clang -target arm64-apple-macos13` + `ld64.lld`, checking ~35 calls' results; `NIXVM_DARWIN_ROOT=<extracted root>` runs a real `/bin/echo` |
| Not yet | a real macOS userland (below: the image, PAuth, the shared cache), threads, signals with handlers, `fork`/`exec`/`posix_spawn`, Mach IPC, kqueue, x86-64 Darwin, HVF |

Run one:

```text
cargo build --features darwin,rsemu
nixvm run --root DIR -- /bin/prog        # DIR: a Darwin root (dyld at /usr/lib/dyld)
NIXVM_DARWIN_TRACE=1 nixvm run --root DIR -- /bin/prog   # every call and its result
cargo test --features darwin,rsemu --test darwin -- --nocapture
```

A call nixvm doesn't know fails with `ENOSYS` (XNU would send `SIGSYS`; a
failure lets the program carry on and shows up in the trace), a trap with
`KERN_FAILURE`, and both are counted in the unsupported-call summary
(`Darwin BSD syscall N`, `Darwin Mach trap N`, `Darwin fcntl N`, …).

### The test image

The image named for this work, `ghcr.io/darwin-containers/darwin-jail/ventura:latest`,
**is not publicly pullable**: ghcr.io's anonymous token endpoint answers
`403 DENIED` for it (and for `…/ventura-arm64`, `…/ventura-i386` and
`…/sonoma-arm64`, the names the repository's publish workflow uses), while
it hands out anonymous tokens for public packages (`homebrew/core/*`) from
the same machine. The `darwin-containers` organization lists no public
packages, its publish workflow has never run in the repository, and its
README says to `docker login ghcr.io` first. So it needs credentials with
access to a private package (or a re-publish as public); nixvm doesn't work
around that. (The image is pushed with `crane append --oci-empty-base`: one
manifest, no platform index, so `nixvm run --image` would take it as it
is and boot its Mach-O entry through the same path — untested for want of
access.) With an extracted root (`python3 -m darwinjail DIR` on a Mac
builds one), `--root DIR` and `NIXVM_DARWIN_ROOT=DIR` run it.

What a Ventura arm64 root is known to contain, to confirm on the image:
`/usr/lib/dyld`, system binaries as universal `x86_64` + `arm64e` files (no
plain `arm64` slice), and no on-disk `libSystem.B.dylib` — the libraries
live only in the **dyld shared cache**, on Ventura under the OS cryptex
(`/System/Volumes/Preboot/Cryptexes/OS/System/Library/dyld/dyld_shared_cache_arm64e`,
reached through `/System/Cryptexes/OS`), which darwin-jail copies into the
jail. Hence the two blockers below.

## Design

### A personality per task

A task is Linux or Darwin by the program it runs: an ELF or a Mach-O file.
The kernel keeps one set of objects — processes and threads, address
spaces, descriptor tables, the VFS and its mounts, sockets, pipes, futexes,
credentials, limits — and a Darwin task reaches them through a different
system-call surface:

- **`ProcInfo::darwin`** (`Option<Box<darwin::Task>>`): `None` for a Linux
  task. It carries what only a Darwin task has: its Mach port names, its
  thread port, a per-thread scratch area. A `fork`/`clone` copies it with
  the rest of `ProcInfo`.
- **Entry.** The backend reports an `svc` (any immediate) as for Linux. In
  `Kernel::service_exit` a Darwin task's call goes to
  `Kernel::darwin_enter`, which reads `x16`/`x0`–`x7` and returns either the
  Linux call it amounts to — its number on the VM's architecture and
  translated arguments — or a result it decided itself. A Linux call then
  runs exactly the path a Linux task's does: the embedder's syscall policy
  (on the Linux number), the handler and its locks, blocking and waking,
  restarts. `Kernel::darwin_leave` writes the result Darwin's way and
  converts what needs converting (a `stat`, directory entries, two
  descriptors in `x0`/`x1`).
- **Translation, not duplication.** Darwin numbers, flags (`O_*`, `MAP_*`,
  `AT_*`, `F_*`, `MS_*`, `SEEK_HOLE`/`DATA`), error numbers (35 is
  `EAGAIN`), signal numbers (30 is `SIGUSR1`), `RLIMIT_*`, `struct stat64`,
  `struct dirent`, `sigset_t` (32 bits), `struct sigaction`, `termios` are
  mapped at the boundary (`src/darwin/abi.rs`). Where a layout differs the
  Linux handler writes into the thread's scratch area (64 KiB, mapped on
  first use) and the result is converted into the caller's buffer.
- **Darwin-only calls** — Mach traps, `sysctl`, the platform calls,
  `csops`, `getentropy`'s limits — are answered in `src/kernel/darwin/`.
- **Exec between personalities** is refused for now: `execve` of a Mach-O
  file from a Linux task fails with `ENOEXEC` (the ELF checks reject it),
  and a Darwin task's `execve` isn't translated yet. Later: exec switches
  `ProcInfo::darwin` with the image, so a Darwin shell can run Linux tools
  and back.
- **Snapshots** of a Darwin task are not supported yet (the snapshot format
  doesn't record the personality).

### Which CPUs run which Darwin programs

| Program | Backend | Status |
| --- | --- | --- |
| arm64 | rsemu's AArch64 core (any host) | runs; `TPIDRRO_EL0` set by the kernel (`Vcpu::set_tls_ro`) |
| arm64 | nixvm's aarch64 interpreter | not used: it reads `TPIDRRO_EL0` as 0, and new CPU work belongs in rsemu |
| arm64 | HVF (macOS arm64 host) | next: `hv_vcpu_set_sys_reg(TPIDRRO_EL0)`; real PAuth on Apple silicon |
| arm64e | rsemu | needs FEAT_PAuth from rsemu (below) |
| x86-64 | KVM (Linux x86-64 host), rsemu x86 / nixvm x86 interpreter | later: `syscall` with the class in `rax` (`0x2000000` BSD, `0x1000000` Mach, `0x3000000` machdep, `CF` errors), `gs`-based TSD (`thread_fast_set_cthread_self`), the x86-64 commpage at `0x7FFFFFE00000` |

The x86-64 slice of the system binaries has no pointer authentication, so
**x86-64 Darwin on KVM is the shortest way to a real macOS userland on a
Linux x86-64 host** (the `ventura-i386` image of darwin-jail is that
userland); it needs the x86-64 entry, commpage and TSD, but no new CPU
features.

### Pointer authentication (arm64e)

Apple's own arm64 binaries and the arm64 shared cache are **arm64e**: they
sign return addresses and function pointers (`pacibsp`/`retab`,
`blraa`/`braa`, `ldraa`, `autda`, `pacda`…). The `HINT`-space forms
(`paciasp`, `autiasp`, `pacibsp`, `autibsp`, `xpaclri`) are NOPs on a CPU
without FEAT_PAuth, but `retab`, `braa`/`brab`/`blraa`/`blrab`/`braaz`,
`eretaa`, `ldraa`/`ldrab`, `pacia`/`pacda`/`autia`/`autda` (register forms),
`pacga` and `xpaci`/`xpacd` are UNDEFINED there. arm64e code can't run on a
CPU without PAuth, and nixvm doesn't add instructions to CPUs: **the ask is
for rsemu** (below). On HVF, Apple silicon has it; macOS runs guests with
the arm64e ABI enabled per process (`arm64e_abi=os` in `apple[]`, and the
keys the kernel programs).

The loader prefers an `arm64` slice and takes `arm64e` only where the CPU
authenticates pointers (`load::accepted`); an arm64e-only file on rsemu is
refused with a message naming PAuth.

**rsemu ask (FEAT_PAuth, and FEAT_PAuth2/FPAC as Apple implements them):**
the A64 core to implement, behind a feature bit reported in
`ID_AA64ISAR1_EL1` (`APA`/`API`/`GPA`/`GPI`):
- the key registers `APIAKey{Lo,Hi}_EL1`, `APIBKey*`, `APDAKey*`,
  `APDBKey*`, `APGAKey*`, writable from EL1 (and settable by the embedder:
  nixvm sets them as XNU would, per process), and `SCTLR_EL1.EnIA/EnIB/EnDA/EnDB`;
- `PAC*`/`AUT*`/`XPAC*` (HINT and register forms), `PACGA`, the combined
  branches (`BRAA`, `BRAAZ`, `BRAB`, `BRABZ`, `BLRAA*`, `BLRAB*`, `RETAA`,
  `RETAB`, `ERETAA`, `ERETAB`), `LDRAA`/`LDRAB` (with writeback);
- a PAC computation — QARMA5 or the `IMPLEMENTATION DEFINED` algorithm
  option (`APA`=0, `API`≠0) — with the authentication failure behaviour of
  FEAT_FPAC (a fault on failed `AUT*`, `ESR` EC `0x1C`), which is what
  Apple's cores do; and TBI-aware placement of the PAC in bits
  `[54:48]`/`[63:56]` for a 48-bit VA.
The exact algorithm doesn't matter to nixvm (only signing and
authenticating agree), so the cheapest correct one is fine.

### The Mach-O loader

`src/darwin/load.rs`, what XNU's `exec_mach_imgact`/`load_machfile` do:

1. Pick the slice (`select`): arm64 first; arm64e when the CPU has PAuth.
2. Map each `LC_SEGMENT_64` at `vmaddr` (+ slide) with `initprot`, file
   bytes for `filesize`, zeros to `vmsize`. `__PAGEZERO` (no protection, no
   file bytes) is left unmapped. No ASLR: the program runs at its link
   address (`_POSIX_SPAWN_DISABLE_ASLR`). (Later: file-backed mappings
   through the page cache, as ELF segments are, and a slide.)
3. `LC_LOAD_DYLINKER` names `dyld`: an `MH_DYLINKER` image, always slid —
   here to just above the program, clear of the shared region
   (`0x180000000`, 4 GiB). The thread starts at dyld's `LC_UNIXTHREAD` pc.
   A static program (`LC_UNIXTHREAD`, no dyld) starts at its own.
   `LC_MAIN` without a dynamic linker is refused, as XNU refuses it.
4. The **commpage** (`0xFFFFFC000`, read-only): capabilities (`kHasNeon`,
   the CPU count in bits 16–23), format version 3, page shifts 14 (16 KiB
   pages), cache line, CPU counts, memory size; `_COMM_PAGE_USER_TIMEBASE`
   0 so `mach_absolute_time` traps (`-3`), answered in nanoseconds with a
   1/1 timebase. The time-of-day block stays zero, so `gettimeofday` takes
   the system call.
5. The **stack** (top of the address space, 8 MiB reserved, 256 KiB
   mapped, the rest grown on demand): `mach_header *` of the program (only
   when dyld runs), `argc`, `argv[]`, `envp[]`, `apple[]` — 
   `executable_path=`, `ptr_munge=`, `main_stack=top,size,guard,guardsize`,
   `stack_guard=`, `malloc_entropy=`, `th_port=` (and `arm64e_abi=os` for
   arm64e) — then the strings. dyld's `__dyld_start` reads exactly this.

Darwin's arm64 page is 16 KiB; nixvm's is 4 KiB. Segments are 16 KiB
aligned, so they map; the commpage and `hw.pagesize` say 16 KiB, and the
kernel places `mmap`/`mach_vm_allocate` mappings on 16 KiB boundaries
(`darwin_reserve`: an inaccessible over-sized reservation, trimmed).
Partial-page `munmap`/`mprotect` at 4 KiB granularity is more permissive
than XNU, which nothing correct depends on.

### dyld and the shared cache

dyld 4 (Ventura) maps the shared cache before anything else:
`shared_region_check_np` (294) asks whether the process's shared region
already holds one; if not, dyld opens the cache files itself and maps them
with `shared_region_map_and_slide_2_np` (536): an array of
`shared_file_np { fd, mappings_count, slide }` and
`shared_file_mapping_slide_np { address, size, file_offset, slide_info_addr,
slide_info_size, max_prot, init_prot }`. The kernel maps each mapping
(copy-on-write from the file) and applies the **slide info** to the data
pages — v2 (arm64: delta-chained pointers whose high bits must be stripped
*even at slide 0*), v3 (arm64e: authenticated pointers, signed by the
kernel with the process's keys), v5 (newer arm64e). So the plan is:

- a per-VM shared-region object per architecture (like XNU's, shared by
  every process of that arch), mapped into each Darwin task's address space
  at `0x180000000`;
- `shared_region_map_and_slide_2_np` mapping from the cache files through
  nixvm's page cache, with the slide applied page by page on first touch
  (or eagerly, as a first cut); v2 first (arm64 caches, and x86-64's), v3
  with PAuth;
- `shared_region_check_np` answering the region's base once mapped, so
  later processes (and `posix_spawn`) reuse it.

Until then both answer `ENOSYS`, and a real dyld stops there.

### System calls: the plan by area

Done in round 1 is listed above. What libSystem and simple tools need next,
by area — each a separable piece of work under `src/kernel/darwin/`:

1. **Shared region** (`shared_region_check_np`, `shared_region_map_and_slide_2_np`,
   slide info v2/v3/v5) — the gate to any real binary.
2. **Mach IPC**: a per-task port name space in shared kernel state
   (rights, send-once, dead names, port sets), `mach_msg`/`mach_msg2` with
   inline and out-of-line data and port descriptors, and an in-kernel MIG
   server for the routines libSystem calls at startup: `task_info`,
   `task_get_special_port` (the bootstrap port: `MACH_PORT_NULL` or a dead
   port, so launchd lookups fail gracefully), `host_info`/`host_page_size`,
   `host_get_clock_service`, `thread_info`, `mach_port_*` via messages,
   `task_set_special_port`, `vm_region`; semaphores (`semaphore_*`), voucher
   stubs, `mk_timer`.
3. **Threads and dispatch**: `bsdthread_register` (the pthread feature
   reply), `bsdthread_create`/`terminate` onto `clone` (thread port, TSD,
   stack from `pthread_t`), `thread_selfid`, `__pthread_kill`, psynch
   (`psynch_mutexwait`/`mutexdrop`/`cvwait`/`cvbroad`/`cvsignal`/`rw_*`
   onto futex-like waits), `ulock_*` variants, `workq_open`/`workq_kernreturn`
   (libdispatch's thread pool), `kevent_qos`/`kevent_id` workloops.
4. **kqueue/kevent/kevent64**: onto the poll/epoll machinery (`EVFILT_READ`,
   `WRITE`, `PROC`, `SIGNAL`, `TIMER`, `USER`, `VNODE` basics, `MACHPORT`
   with Mach IPC).
5. **Signals**: Darwin signal frames (`ucontext`/`mcontext` with
   `__darwin_arm_thread_state64`, the trampoline from `sigaction`'s
   `sa_tramp`), `sigreturn` (184) with its token, `sigaltstack`, signal
   numbers in `siginfo`, `wait4` statuses (done).
6. **Files and structs**: `getattrlist`/`getattrlistbulk`/`fgetattrlist`,
   `statfs64`/`getfsstat64` (`struct statfs` with `f_mntonname`), `fsgetpath`,
   `pathconf`, `xattr` calls (Darwin's `position`/`options`), `chflags`,
   `utimes`/`futimes`, `clonefileat`, `renameatx_np`, `open_dprotected_np`,
   `guarded_open_np`/`guarded_close_np`, `fcntl` locks (`struct flock`
   reordered, `F_RDLCK`=1/`F_UNLCK`=2/`F_WRLCK`=3), `F_ADDFILESIGS_RETURN`,
   `F_PREALLOCATE`, a real `termios` translation.
7. **sysctl/proc_info**: `kern.proc` (`struct kinfo_proc`),
   `kern.procargs2`, `proc_info` (`PROC_PIDTBSDINFO`, `PROC_PIDPATHINFO`,
   `PROC_PIDREGIONINFO`…), `proc_pidpath`; the version strings from the
   image's `SystemVersion.plist`.
8. **Processes**: `fork` (child sees `x1` = 1), `vfork`, `execve` (Mach-O,
   and across personalities), `posix_spawn` with its attributes and file
   actions, `waitid`, `getrusage` (done), `setpriority`, `process_policy`.
9. **Networking**: sockets with `sockaddr` `sa_len` bytes, Darwin socket
   options and `MSG_*`/`SOCK_*` values, `connectx`, `recvmsg_x`, `necp`
   stubs, and `mDNSResponder` absence (DNS through `/etc/resolv.conf`).
10. **x86-64 Darwin** on KVM (and rsemu x86): the `syscall` entry with
    class bits and `CF`, `thread_fast_set_cthread_self` (machdep 3) setting
    `gs`, the x86-64 commpage, x86 `LC_UNIXTHREAD` (`x86_THREAD_STATE64`).
11. **HVF** on macOS arm64 hosts: `TPIDRRO_EL0`, PAuth keys, arm64e.
12. **Filesystem layout**: the image root as `/`, `/private/{tmp,var,etc}`
    with `/tmp`, `/var`, `/etc` the symlinks into it (the image has them),
    `/System/Volumes/…` and `/System/Cryptexes/OS` paths dyld looks at, a
    Darwin devfs (`/dev/null`, `zero`, `random`, `urandom`, `tty`, `fd/`;
    `/dev/dtracehelper` absent → `ENOENT` is fine), no `/proc` for Darwin
    tasks.
13. BSD guests (FreeBSD's ELF ABI), much later, on the same personality
    seam.

### Testing

- Unit tests next to the code: Mach-O parsing (thin, fat, arm64e, errors),
  the loader's layout (stack words, dyld placement, commpage), the ABI
  translations (errno, flags, signals, stat, dirent), sysctl's name table,
  the reverse syscall-number table.
- `tests/darwin.rs`: synthetic programs built at test time (skipping
  without `clang`/`ld64.lld`): `static.S` (the carry convention), and
  `probe.c` behind the stand-in `dyld.S` (the dyld contract, then each
  call's result, one line each). New calls get a line there.
- Real userland: `NIXVM_DARWIN_ROOT=<root> cargo test --features
  darwin,rsemu --test darwin` runs `/bin/echo hello`; the milestones below
  add `ls /` and `uname -a`.

### Milestones

1. *(done)* Mach-O + loader + arm64 entry on rsemu; synthetic programs.
2. Shared region (v2 slide info) + the Mach IPC startup subset: a real
   `dyld` reaches `main` of an arm64 (non-e) program — needs a root with an
   arm64 cache, or PAuth.
3. x86-64 Darwin on KVM: `/bin/echo hello`, `/bin/ls /`, `/usr/bin/uname -a`
   from the Intel image, through the real dyld.
4. PAuth in rsemu (or HVF): the same on arm64e.
5. Threads, signals, kqueue, `posix_spawn`: `sh -c`, `find`, `python3`.
