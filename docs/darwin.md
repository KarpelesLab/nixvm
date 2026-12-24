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

## Where it stands (round 5, December 2026)

**On a Mac, a real macOS userland runs**: with the host's own macOS 27.2
(Darwin 27.2) install as a read-only root, on Hypervisor.framework, through
the real `dyld`, the real arm64e shared cache (slid by nixvm, its
authenticated pointers signed on the CPU) and libSystem's initialization —
with threads, libdispatch, Foundation and Swift concurrency (round 3),
signal handlers, `fork`, `posix_spawn` and shell pipelines (round 4).
In round 5 processes exchange Mach messages and port rights, receive
port notifications and watch files and directories through kqueue.

```text
nixvm run --root / -- /bin/echo hello          # hello, exit 0
nixvm run --root / -- /bin/ls -la /            # the listing, owners by name
nixvm run --root / -- /usr/bin/uname -a        # Darwin nixvm 27.2.0 … arm64, exit 0
nixvm run --root / -- /bin/sh -c 'ls /bin | wc -l'          # 37
nixvm run --root / -- /bin/sh -c 'echo hi | tr a-z A-Z'     # HI
nixvm run --root / -- /bin/bash -c 'for i in 1 2 3; do echo $i; done | sort -r'
nixvm run --root / -- /bin/bash -c 'sleep 0.2 & (exit 3) & wait %2; echo $?; wait'
nixvm run --root / -- /usr/bin/env             # the environment
nixvm run --root / -- /usr/bin/sw_vers         # ProductName: macOS … (Foundation, XPC in-process)
nixvm run --root / -- /bin/date                # the date, exit 0
nixvm run --root / -- /usr/bin/find /bin -name ls          # /bin/ls
nixvm run --root / -- /usr/bin/plutil -p /System/Library/CoreServices/SystemVersion.plist
                                               # the dictionary (Swift async main on a CFRunLoop)
nixvm run --root / -- /usr/bin/perl -e 'print 2'           # 2
nixvm run --root / -- /usr/bin/make --version  # GNU Make 3.81 (an xcrun shim: the CLT's arm64 make)
nixvm run --root / -- /usr/bin/python3 -c 'print(1)'       # 1 (the shim, then the CLT's Python)
nixvm run --root / -- /usr/bin/git --version   # git version 2.39.5 (Apple Git-154)
nixvm run --root / -- ./threads                # tests/darwin/threads.c: pthreads + libdispatch
nixvm run --root / -- ./signals                # tests/darwin/signals.c
nixvm run --root / -- ./procs                  # tests/darwin/procs.c
nixvm run --root / -- ./ports                  # tests/darwin/ports.c
nixvm run --root / -- ./events                 # tests/darwin/events.c
```

(A build with `--features darwin`, codesigned with
`tests/hvf.entitlements`; `NIXVM_DARWIN_ROOT=/ scripts/hvf-itest.sh
--features darwin darwin` runs these as tests: `a_macos_root_runs_echo`,
`a_macos_root_runs_dispatch_tools`, `a_macos_root_runs_pipelines`,
`a_macos_root_runs_the_command_line_tools`,
`a_macos_root_runs_file_tools`, `a_macos_root_lists_processes`,
`threads_and_dispatch_run_on_a_macos_root` and
`signals_and_processes_run_on_a_macos_root`, the last two building
`tests/darwin/*.c` with the Mac's clang as arm64e and as arm64.)

What doesn't run yet, and why:

- The VM has a bootstrap registry for guest services. It has no launchd to
  start system daemons on demand.

| | |
| --- | --- |
| Mach-O | thin and fat (`FAT_MAGIC`, `FAT_MAGIC_64`) files; arm64, arm64e and x86-64 slices told apart; `LC_SEGMENT_64`, `LC_MAIN`, `LC_UNIXTHREAD`, `LC_LOAD_DYLINKER` (`src/darwin/macho.rs`) |
| Loader | program at its own addresses (no ASLR), `dyld` slid just above it, 16 KiB-page commpage at `0xFFFFFC000`, dyld's startup stack (`src/darwin/load.rs`) |
| Entry | arm64 `svc #0x80`, `x16` the call, `PSTATE.C` errors, two-register returns; on HVF (a Mac) or rsemu's AArch64 core (`src/kernel/darwin/`) |
| CPU | HVF: `TPIDRRO_EL0`, pointer authentication with per-process keys (`EnIA`/`EnIB`/`EnDA`/`EnDB`, `TBI0`/`TBID0` as XNU), arm64e slices preferred; an arm64 program runs with the arm64e `dyld` and only the B key on (return addresses), as XNU; rsemu's AArch64 core: the same, with the core's own pointer authentication (the architected QARMA5, FEAT_FPAC), so arm64e runs off a Mac too; `hw.optional.arm.FEAT_PAuth`/`FEAT_PAuth2`/`FEAT_FPAC`/`FEAT_FPACCOMBINE`, `hw.optional.ptrauth` and the commpage's `kHasFeatPAuth` say what the CPU the task runs on does |
| Shared region | `shared_region_check_np`, `shared_region_map_and_slide_2_np`: two regions per VM (arm64e tasks': authenticated pointers signed by the CPU; arm64 tasks': the same pointers unsigned), slide info v2/v3/v5 applied page by page as pages are first touched (`src/darwin/cache.rs`, `src/kernel/darwin/region.rs`) |
| Mach IPC | per-task port name spaces (receive, send, send-once, dead names), `mach_msg`/`mach_msg2` with inline data, port, OOL and OOL-port descriptors, reply ports, audit trailers, cross-process rights transfer, notifications, registered ports, bootstrap registration and lookup, kernel MIG servers (`ipc.rs`, `msg.rs`, `mig.rs`, `notify.rs`, `bootstrap.rs`) |
| Processes | `fork`, `vfork` (the child told by `x1` = 1), `posix_spawn`/`posix_spawnp` of a new process (file actions `open`/`close`/`dup2`/`inherit`/`chdir`/`fchdir`; `SETPGROUP`, `SETSID`, `RESETIDS`, `SETSIGMASK`, `SETSIGDEF`, `CLOEXEC_DEFAULT`, `SETEXEC`; `START_SUSPENDED` is refused, `EOPNOTSUPP`; exec errors returned to the caller), `execve` of Mach-O programs from any task (and from Darwin to ELF), `wait4`/`waitid` with Darwin statuses, process groups and sessions, `getpriority`/`setpriority` (the nice value of a process, a group or a user's processes as it is, and the background state of the calling thread or of a process, which is kept and told back and throttles nothing); a forked process gets its own port name space (its task and thread ports under the names the parent knew), the parent's special and registered ports, libpthread's registration, no kqueues; PIDs shown one up (PID 1 is launchd's) (`kernel/darwin/process.rs`) |
| Signals | `sigaction` with libSystem's trampoline (`sa_tramp`), XNU's arm64 frame (`siginfo`, `ucontext`, `mcontext64`: exception, thread and NEON state) and the trampoline's call (`handler`, `infostyle`, `sig`, `siginfo`, `ucontext`, token), `__sigreturn` with its token, `SA_SIGINFO`/`SA_RESTART`/`SA_ONSTACK`/`SA_NODEFER`/`SA_RESETHAND`, `sigaltstack`, `sigsuspend`, `sigwait`, `sigpending`, `kill`/`__pthread_kill`/`raise`, `setitimer`/`getitimer`, `__semwait_signal` (`nanosleep`), fault signals; delivery, masks and default actions are the kernel's (`kernel/darwin/signal.rs`) |
| Threads | `bsdthread_register` (libpthread's entry points, `pthread_t` size, TSD and thread-self offsets; the features: dispatch function, fine priorities, `bsdthread_ctl`, maintenance/default QoS, kevent and workloop workqueues), `bsdthread_create` (a clone at `thread_start` with the registers and TSD libpthread's contract says), `bsdthread_terminate`, `__pthread_kill` (the thread a port names), `proc_info` thread names (`kernel/darwin/thread.rs`) |
| Waits | real blocking on nixvm's futex machinery: `ulock_wait`/`ulock_wait2`/`ulock_wake` (compare-and-wait, unfair locks with their waiters count, 64-bit and shared words, `ULF_NO_ERRNO`), `psynch_*` (libpthread's condition variables, contended mutexes and read/write locks, in one process and in memory two share), Mach semaphores (`semaphore_wait`/`timedwait`/`signal`/`signal_all`/`wait_signal`), `mach_msg` receives (with `MACH_RCV_TIMEOUT`), `kevent`, `mach_wait_until`, `clock_sleep_trap` (`wait.rs`, `psynch.rs`) |
| Workqueue | `workq_open`, `workq_kernreturn` (`REQTHREADS`, `THREAD_RETURN`, `THREAD_KEVENT_RETURN`, `THREAD_WORKLOOP_RETURN`, `SETUP_DISPATCH`, …): threads at `start_wqthread`, parked when idle and handed the next request (`workq.rs`) |
| kqueue | `kqueue`, `kevent`, `kevent64`, `kevent_qos` with `EVFILT_USER`, `EVFILT_TIMER`, `EVFILT_READ`/`WRITE` (a socket's with its counts: bytes to read or room to write, a listener's waiting connections, `EV_EOF` with the pending error, `NOTE_LOWAT`, `EV_CLEAR` firing once per change), `EVFILT_MACHPORT` (ports and port sets), `EVFILT_PROC` (`NOTE_FORK`, `NOTE_EXEC`, `NOTE_EXIT`, `NOTE_EXITSTATUS`), `EVFILT_SIGNAL`, `EVFILT_VNODE`; the workqueue kqueue's events go to workqueue threads (one event manager at a time); `kevent_id` workloops: thread requests, sync wait/wake, debounce (`ESTALE`), ownership (`kqueue.rs`, `workloop.rs`) |
| BSD calls | ~150 numbers: files (`open`/`openat`/`read`/`write`/`pread`/`stat64`/`fstat64`/`lstat64`/`fstatat64`/`getdirentries64`/`readlink`/…), descriptors (`dup`/`dup2`/`pipe`/`fcntl`/`ioctl`, `select`/`poll`), memory (`mmap` 16 KiB-aligned, `munmap`, `mprotect`, `msync`), identity, the process and signal calls above, `getrlimit`, `gettimeofday`, `getentropy`, `sysctl`/`sysctlbyname` (the release from the root's `SystemVersion.plist`), `csops`, `issetugid`, `thread_selfid`, `__mac_syscall("AMFI")` (dyld's policy), `abort_with_payload` |
| Files | `statfs64`/`fstatfs64`/`getfsstat64` (the sandbox's mounts), `getattrlist`/`fgetattrlist`/`getattrlistat`/`getattrlistbulk` (common, volume, directory, file and extended-common attributes in XNU's order; `ATTR_CMN_RETURNED_ATTRS`; volume capabilities), `setattrlist`/`fsetattrlist`/`setattrlistat` (times, owner, mode), `utimes`/`futimes`, the eight extended-attribute calls, `pathconf`/`fpathconf`, `chflags`/`fchflags`, `clonefileat`/`fclonefileat`, `renameatx_np` (`RENAME_SWAP`, `RENAME_EXCL`), `open_dprotected_np`, `guarded_open_np`/`guarded_close_np`/`guarded_write_np`/`guarded_pwrite_np`/`guarded_writev_np`, `fsgetpath`, `stat64_extended` and its kin, `mkfifo`/`mknod`; `fcntl` record locks (`F_GETLK`/`F_SETLK`/`F_SETLKW`, `F_OFD_*`), `F_PREALLOCATE`, `F_PUNCHHOLE`, `F_GETPATH`, `F_FULLFSYNC`, `F_ADDFILESIGS_RETURN`, the cache hints (`files.rs`, `statfs.rs`, `attrlist.rs`, `setattr.rs`, `xattr.rs`, `flock.rs`, `select.rs`; see *Files, terminals and the process table*) |
| Terminals | Darwin's `struct termios` both ways (flag bits, `c_cc` slots, speeds: `TIOCGETA`, `TIOCSETA`/`TIOCSETAW`/`TIOCSETAF`), the window size, `TIOCSCTTY`/`TIOCNOTTY`, `TIOCGPGRP`/`TIOCSPGRP`, `TIOCOUTQ`, `TIOCDRAIN`, `TIOCFLUSH`, `TIOCSTOP`/`TIOCSTART`, `TIOCGETD`, `FIODTYPE`, the pty requests behind `grantpt`/`unlockpt`/`ptsname`; a pty's slave is `/dev/ttysNNN`, listed in `/dev` where `ttyname(3)` looks (`termios.rs`, `ttyname.rs`) |
| Sockets | `socket`, `socketpair`, `bind`, `listen`, `accept`, `connect`, `connectx`, `disconnectx`, `getsockname`/`getpeername`, `sendto`/`sendmsg`/`sendmsg_x`, `recvfrom`/`recvmsg`/`recvmsg_x`, `shutdown`, `getsockopt`/`setsockopt` and the `_nocancel` forms, on the VM's own socket layer (`AF_UNIX`, `AF_INET`, `AF_INET6`; stream and datagram), under the network the embedder granted; BSD addresses, Darwin's option, flag and control-message numbers and layouts, `SO_NOSIGPIPE`, `LOCAL_PEERCRED`; `SIOCGIF*` and `sysctl`'s `NET_RT_IFLIST`/`IFLIST2` (`getifaddrs`, `ifconfig`); `getaddrinfo` answered where `mDNSResponder` would listen; `getlogin`/`setlogin` (`socket.rs`, `sockaddr.rs`, `sockopt.rs`, `netif.rs`, `dns.rs`; see *Sockets and name resolution*) |
| Process table | `sysctl` `kern.proc.{all,pid,pgrp,session,tty,uid,ruid}` (`struct kinfo_proc`), `kern.procargs`/`kern.procargs2`, the tree's own `name`/`next`/`name2oid`/`oidfmt` nodes (what `sysctl(8)` and `sysctl -a` walk), `vm.loadavg`, `vm.swapusage`; `proc_info`: `proc_listpids` (all, by group, terminal, user, real user, parent), `proc_pidinfo` of any process the task can see (`PROC_PIDTBSDINFO`, `PROC_PIDT_SHORTBSDINFO`, `PROC_PIDUNIQIDENTIFIERINFO`, `PROC_PIDPATHINFO`; of its own user's: `PROC_PIDTASKINFO`, `PROC_PIDTASKALLINFO`, `PROC_PIDLISTFDS`, `PROC_PIDLISTFILEPORTS`, `PROC_PIDVNODEPATHINFO`, `PROC_PIDREGIONINFO`, `PROC_PIDREGIONPATHINFO`, `PROC_PIDREGIONPATHINFO2`), `proc_pidfdinfo` (`PROC_PIDFDVNODEINFO`, `PROC_PIDFDVNODEPATHINFO`, `PROC_PIDFDPIPEINFO`, `PROC_PIDFDKQUEUEINFO`), `proc_pid_rusage` (`procs.rs`, `kinfo.rs`, `procinfo.rs`, `sysctl.rs`) |
| Mach traps | `task_self`, `thread_self`, `host_self`, `mach_reply_port`, `thread_get_special_reply_port`, port allocate/construct/deallocate, port set members (insert/move/extract), `mach_msg`/`mach_msg2`, `mk_timer_*` (timer ports), semaphores, `mach_vm_allocate`/`_map`/`_deallocate`/`_protect`, `mach_absolute_time`, `mach_timebase_info`, `mach_wait_until`, `clock_sleep_trap`, `swtch_pri`/`thread_switch`, `pid_for_task`, `task_for_pid`, `task_name_for_pid` (and the `task_read_for_pid`/`task_inspect_for_pid` system calls) for a process the caller could `ptrace`, `mach_port_request_notification`, `mach_port_get_attributes`/`_set_attributes` (queue limits, charged to the kernel-memory limit: see *Mach IPC*), `mach_port_guard`/`_unguard` |
| Tasks and threads | through a task's or thread's port, its own or another's (see *Tasks and threads through their ports*): `task_info` (basic, VM, thread times, dyld, audit token), `task_threads`, `task_suspend`/`task_resume`, `task_suspend2`/`task_resume2`, `thread_info` (basic, identifier, extended), `thread_suspend`/`thread_resume`/`thread_abort`, `thread_get_state`/`thread_set_state` (arm64 general, NEON and exception state; x86-64 general, float and exception state), `mach_vm_read`/`_read_overwrite`/`_write`/`_protect`/`_region`/`_region_recurse`/`_page_range_query`, `mach_vm_remap`/`_remap_new` (the pages themselves or a copy), `mach_task_is_self`, `task_create_identity_token`/`task_identity_token_get_task_port` (`task.rs`, `thread_state.rs`, `vmregion.rs`) |
| Exceptions | a fault told to a port before it is a signal (see *Exceptions as Mach messages*): `task_set_exception_ports`/`_get_`/`_swap_`, the same of a thread, `task_register_hardened_exception_handler`, `thread_adopt_exception_handler`; `EXC_BAD_ACCESS`, `EXC_BAD_INSTRUCTION`, `EXC_ARITHMETIC` and `EXC_BREAKPOINT` as `exception_raise`, `_state`, `_state_identity` (`exc`, and `mach_exc` with 64-bit codes) and `mach_exc`'s two identity-protected messages, to the thread's handler, then the task's, then as the signal (`exception.rs`) |
| Platform calls | `thread_set_tsd_base` (`TPIDRRO_EL0`), cache maintenance |
| Tested by | `tests/darwin.rs`: a static `LC_UNIXTHREAD` program and an `LC_MAIN` program run through a stand-in dyld (`tests/darwin/dyld.S`), built at test time with `clang -target arm64-apple-macos13` + `ld64.lld`, checking each call's result, one line each (over 200); `NIXVM_DARWIN_ROOT=<root>` runs real tools (file tools, `ps`, `lsof`, `sysctl`, `stty` and an interactive `zsh` on a pty among them) and shell pipelines, and on a Mac (`/`) `tests/darwin/threads.c`, `signals.c`, `procs.c`, `ports.c`, `events.c` and `netsrc.c` (libdispatch's sources on sockets, `getifaddrs`, `getaddrinfo`); `tests/darwin/sockets.c` makes each socket call on arm64 and x86-64 (over 100 lines); on a real root `nc`, `rsync`, `ifconfig`, `curl` and `tests/darwin/sockets.py` run on loopback with no network, and with `NIXVM_NET=host` `getaddrinfo`, `curl` and `git ls-remote` reach the internet |
| Not yet | vouchers, `SIGEMT`/`SIGINFO` (no Linux signal to carry them), fileports (`PSFA_FILEPORT_DUP2`), a CPU usage limit (`process_policy`), `__semwait_signal` on a mutex, `psynch_rw_unlock2` and the long-read, yielding-write, upgrade and downgrade calls XNU keeps as stubs, workqueue narrowing and idle-thread timeouts, cooperative workqueues, setting a creation time, cloning a directory's tree, `F_SETLKWTIMEOUT`, `proc_info`'s socket flavours, the Mach exceptions nothing raises (`EXC_CRASH` and corpses, `EXC_GUARD`, `EXC_RESOURCE`, `EXC_SOFTWARE`, `EXC_SYSCALL`; a failed pointer authentication, a misaligned access and floating-point traps are signals only), host exception ports, signal frames' thread state signed (told plain, which libSystem's accessors take), `thread_convert_thread_state`, raw, routing, `AF_SYSTEM` and `PF_NDRV` sockets, `necp_*` and `network.framework`'s paths, the trust daemon (`trustd`: `curl` verifies against `/etc/ssl/cert.pem` alone), x86-64 Darwin, `mach_vm_remap` into another task than the caller, `mach_vm_allocate` in another task, debug registers through `thread_set_state` |

Run one:

```text
cargo build --features darwin
nixvm run --root DIR -- /bin/prog        # DIR: a Darwin root (dyld at /usr/lib/dyld)
NIXVM_DARWIN_TRACE=1 nixvm run --root DIR -- /bin/prog   # every call and its result
cargo test --features darwin --test darwin -- --nocapture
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
  thread port, a per-thread scratch area. A new thread shares its
  process's port names and state; a forked process gets its own
  (Processes, below).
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
- **`madvise`** is advice, and ignored (Darwin's values aren't Linux's) —
  but for `MADV_ZERO`, which is an order: libmalloc hands the pages out as
  zeroed memory afterwards. The pages of the range are dropped and read
  zeros (`EINVAL` for a hole, `EPERM` where the task may not write,
  `ENOTSUP` for a file's or shared memory, as XNU).
- **Darwin-only calls** — Mach traps, `sysctl`, the platform calls,
  `csops`, `getentropy`'s limits — are answered in `src/kernel/darwin/`.
- **Exec switches personality with the image**: `execve` of a Mach-O file
  (from either kind of task) is checked and loaded the Darwin way on the
  kernel's exec path and gives the task a new `ProcInfo::darwin` (a new
  port name space, and an arm64e program a new process's keys); a Darwin
  task's `execve` of an ELF file drops it. So a Darwin shell can run Linux
  tools and back (`kernel/darwin/exec.rs`).
- **Snapshots** of a Darwin task are not supported yet (the snapshot format
  doesn't record the personality).

### Which CPUs run which Darwin programs

| Program | Backend | Status |
| --- | --- | --- |
| arm64, arm64e | HVF (macOS arm64 host) | runs: preferred whenever the binary is codesigned for the hypervisor (`darwin::backend`); `NIXVM_INTERP` picks rsemu instead |
| arm64, arm64e | rsemu's AArch64 core (any host; `NIXVM_INTERP`, `prefer_interp`) | runs; `TPIDRRO_EL0` set by the kernel (`Vcpu::set_tls_ro`), pointer authentication the core's own (below). A real macOS userland runs as far as the core's instructions go: it has no `CASP` yet, which libpthread's read/write locks and libdispatch use |
| x86-64 | KVM (Linux x86-64 host) | runs synthetic programs (round 6): the `syscall` entry, `gs`-based TSD, the commpage with the time-stamp counter's rate, threads, signals, `fork`, `posix_spawn`, `execve`. A real userland needs the shared region's address (item 10) |
| x86-64 | rsemu's x86 core (any host; `NIXVM_INTERP`, `prefer_interp`) | runs the same programs; its commpage clock is as fine as the task's time slices (item 10) |

A universal program runs as arm64 unless x86-64 is asked for (`--arch
x86_64`, `SandboxBuilder::arch`); a thin one as what it is.

The x86-64 slice of the system binaries has no pointer authentication, so
**x86-64 Darwin on KVM is the shortest way to a real macOS userland on a
Linux x86-64 host** (the `ventura-i386` image of darwin-jail is that
userland). The entry, commpage, TSD, threads and signals it needs are
there; what is missing is an address space that reaches the x86-64 shared
region, and an image to run (both in item 10).

### HVF

A Darwin task runs on the same `HvfVcpu` a Linux one does (its EL0 code on
the host's cores, every exception out through the vector page), with:

- `TPIDRRO_EL0` in the vcpu's registers (`thread_set_tsd_base`);
- **pointer authentication**: `Vcpu::set_pauth(keys)` sets
  `SCTLR_EL1.EnIA/EnIB/EnDA/EnDB`, `TCR_EL1.TBI0/TBID0` (XNU's user
  settings) and the five keys through `hv_vcpu_set_sys_reg`. The keys are
  XNU's policy (`ml_task_set_rop_pid`/`jop_pid`): the A keys and the data
  B key belong to the shared region — the same in every process, so the
  pointers signed in the shared cache authenticate everywhere — and the
  instruction B key (return addresses) is the process's own, fresh at each
  exec, kept across `fork` and by threads (`darwin::process_keys`). An arm64
  (non-e) program runs with authentication off, as XNU runs it.
- **16 KiB pages where the ABI shows them**: the commpage's page shifts,
  `hw.pagesize`, `host_page_size`, `vm_page_size`, and 16 KiB-aligned
  `mmap`/`mach_vm_*` placement. The stage-1 tables stay 4 KiB-granule
  (nixvm's own, as for Linux guests): segments, the cache's mappings and
  every Darwin mapping are 16 KiB-aligned anyway, and finer `mprotect`
  is only more permissive.
- the commpage at `0xFFFFFC000` and its read-only twin at `0xFFFFF4000`
  (page shifts, CPU counts, one CPU cluster — libmalloc sizes per-cluster
  arrays by it).

Signing pointers for a task — the shared cache's, at slide time — needs
the PAC algorithm, which on Apple silicon is Apple's own: nixvm never
computes it in software. `vcpu::pac_sign` (for `PacCpu::Hvf`) runs
`PACIA`/`PACIB`/`PACDA`/`PACDB`/`PACGA` over a batch on a small guest of
its own (one code page, one buffer, its own `hv_vcpu` on a thread of its
own) with the keys asked for; the HVF test
`pointer_authentication_signs_with_the_keys_given` checks that what it
computes is what a task's own `PACIA` computes.

### Pointer authentication on rsemu

rsemu's AArch64 core authenticates pointers itself (FEAT_PAuth with the
architected QARMA5, FEAT_PAuth2, FEAT_FPAC, FEAT_FPACCOMBINE), so an arm64e
program runs on it as on HVF, on any host. `RsemuBackend::pauth` says so,
the loader takes arm64e slices there too, and `Vcpu::set_pauth` gives the
core the keys of the same policy (the shared region's A keys and data B
key, the process's own instruction B key; `EnIB` alone for an arm64
program behind an arm64e `dyld`) and the same `TBI0`/`TBID0`.

**The signing algorithm is the CPU's: per backend, never per host.** A
QARMA5 code is not the code an Apple core computes from the same key, so
what the kernel signs for a task is signed with the algorithm of the CPU
the task runs on. `Vcpu::pac_cpu` names it (`PacCpu::Hvf`,
`PacCpu::Rsemu`), a shared region keeps it beside its keys, and
`vcpu::pac_sign(cpu, …)` signs on the HVF helper guest or through rsemu's
own primitive (`vcpu::rsemu::pac_sign`: nixvm has no cipher of its own).
On a Mac both CPUs are there at once: `NIXVM_INTERP`/`--interp`/
`prefer_interp` runs the host's own arm64e userland on the software CPU,
its shared cache signed with QARMA5, while another VM's runs on HVF with
Apple's. The unit test `the_kernels_signer_and_the_cores_instructions_agree`
signs in one and authenticates in the other, both ways, for the four
address keys with a modifier and without, and for `PACGA`; signed pointers
go through `BLRAAZ`, `LDRAA` and `RETAB`.

**What a task is told follows the CPU too** (`PacCpu::level`, the CPU's
`ID_AA64ISAR1_EL1.APA`/`API`): `hw.optional.arm.FEAT_PAuth`, `FEAT_PAuth2`,
`FEAT_FPAC` and `FEAT_FPACCOMBINE` (levels 1, 3, 4 and 5, as XNU derives
them), `hw.optional.ptrauth`, and `kHasFeatPAuth` in the commpage's
capabilities. On an M3 the same program reads `FEAT_FPACCOMBINE` 0 on HVF
and 1 on rsemu.

**A failed authentication** is an exception at the instruction on a CPU
with FEAT_FPAC (class 0x1C; rsemu's core and the Apple cores that have it)
and comes out of either backend as `Exit::PacFail`. XNU raises
`EXC_BAD_ACCESS` with `EXC_ARM_PAC_FAIL` for it, which as a BSD signal is
`SIGBUS` with `BUS_ADRALN`, and kills a platform binary outright. nixvm
delivers the signal to every task (the address is the instruction's, the
frame's exception state carries the syndrome with the key); uncaught, the
process dies of `SIGBUS`. A Linux task gets `SIGILL`/`ILL_ILLOPN`, as
Linux's `do_el0_fpac` sends (Linux programs have keys on rsemu's core too:
docs/rsemu-parity.md, "Guest CPU models").

**How far a real userland gets on it.** On a Mac with `NIXVM_INTERP=1`,
macOS 27.2's own `/bin/echo`, `ls`, `uname`, `sh`, `bash` pipelines and
background jobs, `find`, `ps`, `sysctl`, `awk`, `bc`, `sqlite3`, `openssl`
(SHA-1/256/512, AES), `bzip2`, `ksh`, `csh`, `dash` and the like run on
rsemu's core and say what they say on HVF, as do `tests/darwin/signals.c`,
`procs.c` and `events.c`, in about three times the time (`/bin/echo`:
0.4 s against 0.2 s; the `echo` test 2.5 s against 0.8 s, the pipelines
test 5.7 s against 1.9 s, on an M3 Ultra in a debug build). `perl`,
`gzip`, `du` and `unzip` run too since rsemu-cpu-arm 0.4.17, which has
`DC ZVA`: libplatform's `bzero` of large blocks uses it without asking
`DCZID_EL0` first (Apple's cores all allow it, with 64-byte blocks, which
is what the core's register says and `hw.cachelinesize` with it). One
instruction the system libraries use stops the rest with `SIGILL`, rsemu's
to add (rsemu-cpu-arm 0.4.17 lacks it):

- `CASP` (FEAT_LSE's compare-and-swap of a pair, which the core says it
  has): libpthread's read/write locks and libdispatch use it, so `sw_vers`,
  `date`, `plutil`, `mount`, `ls -l`, `zsh`, `tar`, `curl`, the `xcrun`
  shims and `tests/darwin/threads.c` stop there.

A Darwin task is still told of FEAT_LSE (`hw.optional.arm.FEAT_LSE`,
`hw.optional.armv8_1_atomics`), on rsemu's core too, where a Linux guest
no longer is (docs/rsemu-parity.md, "Guest CPU models"): Apple's libraries
use `casp` whatever the sysctl says, and every arm64 Mac has it, so saying
0 would describe no Mac and spare no program.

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

dyld 4 maps the shared cache before anything else: `shared_region_check_np`
(294) asks whether the process's shared region already holds one; if not,
dyld opens the cache files itself (macOS 26: 82 files under the OS
cryptex, `dyld_shared_cache_arm64e` and `.01`…`.81`) and maps them with
`shared_region_map_and_slide_2_np` (536): `shared_file_np { fd,
mappings_count, slide }` and `shared_file_mapping_slide_np { address, size,
file_offset, slide_size, slide_start, max_prot, init_prot }`, the slide
info's address being where the same file's read-only mapping puts it. The
last "file" (fd -1) is dyld's dynamic config data, from its own memory.

What nixvm does (`src/kernel/darwin/region.rs`):

- **Two regions per VM** (`Kernel::darwin_region`), each made by the
  first process of its kind that maps it; every later Darwin process of
  that kind gets the same mappings at its first `shared_region_check_np`,
  as XNU maps the region at exec. The kinds are XNU's (it keys regions by
  CPU subtype): an arm64e task's region has its authenticated pointers
  signed; an arm64 task's has them unsigned — such a task runs with `EnIA`
  off, so its `blraa` (in the shared cache's code, which is arm64e) branches
  to the pointer as it is. (The Command Line Tools' tools are arm64: an
  arm64e `xcrun` shim exec'ing one needs both.) The cache sits at its link
  address, slid by 0 (nixvm gives no ASLR).
- Read-only and executable mappings map the file's own page cache.
- Each **slid** mapping is an object of its own whose pages come from a
  `PageSource` that reads the file and applies the slide info to each
  16 KiB page as it is first touched — by the task or by the kernel
  reading through the mapping — never all at once: a macOS 26 cache slides
  570 MB, of which `/bin/echo` touches a few hundred pages. The object is
  the VM's; each process's writes are copy-on-write over it.
- Slide info **v2** (arm64, x86-64 caches), **v3** (arm64e, macOS 11–13) and
  **v5** (arm64e, macOS 14+) are applied as XNU's
  `vm_shared_region_slide_page_v2/3/5` do (`src/darwin/cache.rs`). An
  authenticated pointer's target, diversity and address blend are worked
  out there; the signing is the CPU's (`pac_sign`, the shared region's keys
  — those of every arm64e process). For tasks without authentication the
  targets go in unsigned, as XNU does for arm64 processes.

**Why the kernel slides and not dyld.** dyld can map a cache privately and
rebase it itself (`DYLD_SHARED_REGION=private`), which would sign with the
process's own keys in-process; but only when the process's environment
says so (a visible `DYLD_*` variable, allowed by AMFI flags), and it
rebases all 570 MB eagerly in every process. Sliding in the kernel, lazily,
once per VM, with the signing done by the CPU, is what XNU does and costs
a process only the pages it touches.

The host root's cache files are read as pages are touched: a read-only
`--root`'s passthrough marks `dyld_shared_cache_*` files unchanging
(`darwin::cache::is_cache_file`), and the root overlay hands its lower
layer's page source through. Such a file stays open on the host for as
long as a VM maps it, and a cache is 82 files: the VMs of one host process
read each through one descriptor (`fs::passthrough`'s `HostFile::shared`,
by the host's device and inode), so any number of them boot the same root
under a Mac's default limit of 256 open files. (Each VM used to open its
own, and the third VM's `dyld` — or the second's, in a process with other
files open — was refused a cache file and reported `dyld cache '(null)'
not loaded`: the host's `EMFILE` reaches a guest as `ENOENT`.)

`map_with_linking_np` (dyld's kernel-side fixups for the main program)
answers `ENOSYS`; dyld then fixes the program up itself.

### Mach IPC

`src/kernel/darwin/ipc.rs`, `msg.rs`, `mig.rs`:

- A **port** is a queue, or a kernel object (`Kobj`: a task, a thread, the
  host, a semaphore, a clock, the bootstrap port, the processor set, the
  I/O Kit registry's port, an inert voucher). A
  task's **name space** (`Space`, shared by its threads) maps names to
  rights: receive, counted send references (one name per port), send-once
  (a name each), dead names, port sets.
- `mach_msg` (31), `mach_msg_overwrite` (32) and `mach_msg2` (47, scalar
  and vector forms) send and receive: the header's rights are taken out of
  the sender (`MOVE`/`COPY`/`MAKE_SEND(_ONCE)`), complex bodies carry port,
  guarded-port, OOL and OOL-port descriptors (OOL memory copied into a
  fresh mapping of the receiver), the received header names the reply
  right, and the trailer is the one asked for (up to the audit token).
- A message to a kernel port is a **MIG request**, served at once; its
  reply goes to the request's reply right and is received in the same
  call. Served now: `host_info` (basic, sched, priority, preferred arch…),
  `host_kernel_version`, `_host_page_size`, the host's statistics,
  processors and clocks (*The machine as the host port tells it*, below),
  `task_info` (dyld info, audit and security
  tokens, flags, basic info), `task_get/set_special_port`,
  `semaphore_create/destroy`, `mach_ports_register/lookup`, `task_threads`,
  `mach_vm_allocate`/`mach_vm_map` (anonymous), `thread_info`, policy
  calls, the `mach_port_*` routines libSystem sends as messages,
  `clock_get_time`. What a task may ask of another task's port is below
  (*Tasks and threads through their ports*); the rest it can ask only of
  its own.
- Traps: the port traps act on the space, `task_self`/`thread_self`/
  `host_self` hand out a send reference each, semaphores count (and, since
  round 3, a wait on zero blocks until a signal).

Since round 3: a receive with nothing queued **waits** (for
`MACH_RCV_TIMEOUT`'s milliseconds, or until a send wakes it); **port sets**
hold their members, a receive from a set takes the first member with a
message and names it in `msgh_local_port`; **timer ports**
(`mk_timer_create`/`arm`/`cancel`/`destroy`) queue their expiry message
when due (looked at by whoever receives from them, who wakes for the next
deadline). A null port in a MIG reply keeps its send type (MIG clients
check it); `host_get_special_port(HOST_PORT)` is the host port.

**Passing rights between processes.** A child gets copies of the parent's
special and registered send rights at fork or spawn. A Darwin exec keeps
these rights and replaces the ordinary port names. A parent can set
`TASK_BOOTSTRAP_PORT` or register up to three ports with
`mach_ports_register`. The child can then send a reply right or a port
descriptor back. Each task sees its own local name for a given port.

**Bootstrap services.** The default bootstrap port handles the XPC
dictionaries that macOS 27.2 sends for `bootstrap_register` and
`bootstrap_look_up`. Each VM has its own registry. Lookups return a copy
of the service's send right while its receive right lives. Missing names
return `BOOTSTRAP_UNKNOWN_SERVICE`. This covers a single namespace and
doesn't implement launchd's job management or start daemons on demand.

**Notifications.** A send right counts once for each name that holds it,
regardless of the number of user references. Rights in transit and those
held by the kernel count too. `mach_port_request_notification` supports
`MACH_NOTIFY_NO_SENDERS`, `DEAD_NAME` and `PORT_DESTROYED`. The last returns
the receive right with its queue intact. Deleting a watched name first
produces `PORT_DELETED`. Dropping an unused send-once right produces
`SEND_ONCE`. A request on a name that is dead already is answered with its
`DEAD_NAME` message at once when a dead-name request says `sync`, and
always for a send-possible request (how libdispatch watches a port it
sends to: its owner may be gone before the request is made). These are
Mach messages, so port sets, kqueues and libdispatch sources can receive
them.

**Queue limits.** A port's queue holds as many messages as its limit says
(`MACH_PORT_QLIMIT_DEFAULT`, 5; set by `mach_port_set_attributes` with
`MACH_PORT_LIMITS_INFO` or `mach_port_construct` with `MPO_QLIMIT`, up to
`MACH_PORT_QLIMIT_LARGE`, 1024, more being `KERN_INVALID_VALUE`; told by
`mach_port_get_attributes`, in `MACH_PORT_RECEIVE_STATUS` with the count
queued). Past it a sender through a send right waits for a receiver to
make room — with nothing taken out of it yet — or, with
`MACH_SEND_TIMEOUT`, gives up after the timeout (`MACH_SEND_TIMED_OUT`);
the port dying ends the wait. A limit of 0 is one too: such a port takes
nothing through a send right until its limit is raised. A message through a send-once right (a
reply, a notification) and the kernel's own messages go in regardless, as
on XNU. A send with `MACH_SEND_NOTIFY` that finds the queue full arms the
name's send-possible request, which is told
(`MACH_NOTIFY_SEND_POSSIBLE`, once) when a message leaves the queue or the
limit is raised. A limit of 0 still lets one message wait for its
receiver (XNU hands such a message over to a waiting receiver; here there
is only the queue).

**What a guest can make grow is charged** to the VM's kernel-memory limit
(`Limits::kernel_memory`, `src/limits.rs`): each port, each name in a
task's space (and no more than 2^18 of them), and each message in transit
with its inline and out-of-line data, from the send until it is received
or destroyed. A send the limit has no room for fails with
`MACH_SEND_NO_BUFFER` and takes nothing out of the sender; a port or a
name that can't be had is `KERN_RESOURCE_SHORTAGE` or `KERN_NO_SPACE`; a
right received into a space with no room for its name is gone, and named
`MACH_PORT_NULL`; a kernel reply or notification the limit has no room
for is dropped, its right with it (which the receiver is told as any
dropped right). So a queue of megabyte messages nobody receives stops at
the limit, and is given back with its port.

**Guards.** A guarded port's guard is its context (`mach_port_guard`,
`mach_port_construct` with `MPO_CONTEXT_AS_GUARD`, read back by
`mach_port_get_context`: libxpc keeps a connection's object there). While
it is guarded its receive right goes only by `mach_port_destruct` with the
guard: `mach_port_destroy` and `mach_port_mod_refs` are refused
(`KERN_INVALID_RIGHT`), a wrong guard is `KERN_INVALID_ARGUMENT`, and so is
setting its context. XNU also raises `EXC_GUARD` in the offender, which
kills it by default; here the call only fails.

### Tasks and threads through their ports

`src/kernel/darwin/task.rs`, `thread_state.rs`, `vmregion.rs`: what `ps`, a
profiler and a debugger ask of a task that may not be their own.

- **Three ports to a task.** Its *control* port (`mach_task_self`,
  `task_for_pid`) lets the holder suspend it, read and write its memory and
  its threads' registers; a *read* port (`task_read_for_pid`,
  `task_inspect_for_pid`) only lets it look, and suspend; a *name* port
  (`task_name_for_pid`) tells the basic `task_info` and the PID.
  `task_threads` hands out thread ports of the same kind. A read or name
  port is a new port each time it is asked for (XNU keeps one per task).
- **Who may.** `task_for_pid` and its kin give a port for a process the
  caller could `ptrace` (the kernel's `may_ptrace`: the same user with no
  more privilege, or `CAP_SYS_PTRACE` over its user namespace), that is a
  Darwin task, and that its PID namespace shows; a name port also for
  another process of the same user. Anything else is `KERN_FAILURE`, as
  XNU answers every refusal: launchd (no process here), a Linux process, a
  PID of another namespace. Holding a port is not enough either: each use
  of another task's port is checked again, so a port that outlives a
  `setuid` stops working. There is nothing outside the VM to name.
- **Memory.** `mach_vm_read`, `mach_vm_read_overwrite` and `mach_vm_write`
  go by the pages' protection (a debugger makes code writable with
  `mach_vm_protect` first, as on XNU): a hole is `KERN_INVALID_ADDRESS`, a
  page that forbids it `KERN_PROTECTION_FAILURE`. `mach_vm_region` (basic,
  extended and top info) and `mach_vm_region_recurse` (the short form and
  the full one through its second revision) walk the task's mappings; there
  are no submaps, so every region is at depth 0, and the program's and
  `dyld`'s own regions are private memory (the loader copies them in).
  `mach_vm_page_range_query` says which pages have a frame.
  `mach_vm_remap` and `mach_vm_remap_new` map a task's pages (the caller's
  own or another's) in the caller: a copy of them (`copy = TRUE`), or the
  pages themselves (`remap.rs`), so that a store through either mapping is
  read through the other. To share them, the source's private memory in the
  range becomes shared memory in place — the kernel's shared-memory object,
  the one `MAP_SHARED|MAP_ANON` maps, holding what the pages held — and the
  caller maps the same object; memory that is shared already is mapped as
  it is, and a mapping its source may not write (a file opened to read) can
  not be written through the new one either. The older call maps with the
  source's protections and says the strictest of them; the newer one gives
  the mapping the protection it is told, which the source has to allow
  (`KERN_PROTECTION_FAILURE`), keeps a mapping whose maximum is reading
  read-only for good, and answers with the data's address; both give a
  read-only mapping under `VM_FLAGS_RESILIENT_CODESIGN`, whatever was asked
  (the tools that inspect a task ask for no protection at all and read).
  The older call wants the source's control port; the newer one takes a
  read port for a copy and for a mapping that can never be written, as XNU
  does. Inheritance is XNU's: `VM_INHERIT_SHARE` leaves a forked child the
  same pages, `VM_INHERIT_COPY` its own copy of them (made when it forks,
  for the new mapping and for the source's, which keeps the inheritance it
  had: anonymous memory's default), `VM_INHERIT_NONE` nothing there. What a
  task keeps to know this is a few words a stretch, bounded
  (`KERN_RESOURCE_SHORTAGE` beyond 4096 stretches); the pages are charged
  to the caller's memory control group. A hole in the range is
  `KERN_INVALID_ADDRESS` and changes nothing; a System V segment's pages
  are not shared this way (`KERN_NOT_SUPPORTED`: what counts the segment's
  attachments would not know of the mapping), and another target than the
  caller's own task is refused. What was a private mapping of a file keeps
  the file's name to whoever asks what is mapped there; a forked child's
  copy of it is anonymous memory. The `_kernelrpc_*` traps are short cuts
  for the caller's own task only: for any other port they answer
  `MACH_SEND_INVALID_DEST` and libsystem sends the routine as a message, as
  on XNU.
- **Thread state.** `thread_get_state`/`thread_set_state` read and write
  the thread's vCPU through the `Vcpu` trait: arm64 `ARM_THREAD_STATE64`
  (and the unified `ARM_THREAD_STATE`), `ARM_NEON_STATE64`,
  `ARM_EXCEPTION_STATE64` (the last fault), `ARM_DEBUG_STATE64` (reads as
  zeros; setting a breakpoint or watchpoint register is
  `KERN_NOT_SUPPORTED`); x86-64 `x86_THREAD_STATE64` (and `x86_THREAD_STATE`),
  `x86_FLOAT_STATE64`, `x86_EXCEPTION_STATE64`. Only the user's flags of
  `cpsr`/`rflags` can be set.
- **Signed state** (`thread_state.rs`). The state of a thread that
  authenticates every pointer (an arm64e task's) is told as XNU's
  `machine_thread_state_convert_to_user` tells it: `pc` and `lr` signed
  with the A instruction key and `sp` and `fp` with the A data key, each
  against its name's discriminator (`ptrauth_string_discriminator("pc")`:
  0x7481, `"lr"` 0x77d3, `"sp"` 0xcbed, `"fp"` 0x4517), null left null,
  the flags `KERNEL_SIGNED_PC | KERNEL_SIGNED_LR`; an `lr` that already
  holds a return address signed with the thread's own B key goes as it
  is, with `IB_SIGNED_LR`. That is the form libSystem's accessors
  (`arm_thread_state64_get_pc`, `…_set_pc_fptr`) authenticate and sign.
  A state set is authenticated the same way
  (`machine_thread_state_convert_from_user`): a pointer whose code isn't
  the key's is poisoned as `AUT*` poisons one (XNU's `ml_poison_ptr`), so
  the thread faults when it uses it, and `NO_PTRAUTH` in the flags is not
  believed. The codes are the CPU's own (`vcpu::pac_sign`: rsemu's QARMA5,
  or the Mac's cores computing theirs), made with the thread's keys. A
  caller that authenticates nothing itself (an arm64 program) is told the
  state plain with `NO_PTRAUTH`, as XNU tells it, and may not set it
  (`KERN_PROTECTION_FAILURE`). A thread without the keys (an arm64 task's)
  has its state told plain; set with `NO_PTRAUTH` it is taken as it is,
  without it the codes are stripped, not checked.
  `thread_convert_thread_state` is not there.
- **Suspending.** A suspended thread (`thread_suspend`, or its task's
  `task_suspend`) is passed over by the schedulers, as a frozen cgroup's
  task is, until it is resumed; `SIGKILL` still reaches it. A task
  suspension is a port: `task_suspend2` hands it to the caller,
  `task_suspend` keeps it in the caller's name space for `task_resume` to
  find, so a debugger that dies lets go of the task (a thread's count is
  only a count, as on XNU). Setting the state of a thread that waits in a
  system call takes it out of the call: it goes on from its new registers.
  `thread_abort` makes the call return interrupted (`EINTR`,
  `KERN_ABORTED`, `MACH_RCV_INTERRUPTED`). A thread that another CPU is
  running just now (SMP) can't be read: the caller's `mach_msg` is made
  again until it is off the CPU.
- **What is told.** `task_info`: `TASK_BASIC_INFO_64`,
  `MACH_TASK_BASIC_INFO` (virtual and resident size — the pages that have a
  frame, counted when asked — CPU time, suspend count), `TASK_VM_INFO`
  (through its second revision; the footprint is the resident size),
  `TASK_THREAD_TIMES_INFO`, `TASK_DYLD_INFO`, `TASK_AUDIT_TOKEN`,
  `TASK_SECURITY_TOKEN`, `TASK_FLAGS_INFO`; the counters nothing keeps
  (events, power, wait states) read as zeros. `thread_info`:
  `THREAD_BASIC_INFO`, `THREAD_IDENTIFIER_INFO` (the thread ID, its
  `pthread_t`'s TSD and where its dispatch queue is kept),
  `THREAD_EXTENDED_INFO`; CPU usage is 0 (no decaying average is kept) and
  all CPU time is user time.
- **Where `dyld` keeps its image list** (`TASK_DYLD_INFO`): the `dyld` in
  the shared cache takes over from the one the kernel loaded and tells the
  kernel where its `dyld_all_image_infos` is now (`proc_info`'s
  `PROC_INFO_CALL_SET_DYLD_IMAGES`, kept per process). Until it does — or
  where no cache is used — it is the `__all_image_info` section of the
  `MH_DYLINKER` image mapped in the task, found by its header where a
  mapping begins (the loader doesn't tell the kernel where it put `dyld`).
- **Real tools** (a Mac's own root, on HVF): `ps aux` shows state, sizes
  and CPU time; `ps -M` a process's threads; `vmmap <pid>` suspends the
  process and prints its regions with the libraries' names from the shared
  cache, resident and dirty sizes and the summary; `sample <pid>` stops a
  process's threads a few times a second, reads their registers, walks
  their stacks and prints the call graph with each frame's image and
  symbol. `vmmap` also prints the process's malloc zones, with their
  blocks counted and their regions named: the zone walkers read the
  target's memory through pages of it mapped into the tool
  (`mach_vm_remap_new`, the pages themselves). `heap <pid>` lists the
  blocks by size and kind (Objective-C and libdispatch objects by class),
  and `leaks <pid>` scans the process's memory and its threads' registers
  for pointers to them and names the blocks nothing points to — the same
  eight lost blocks, of a program that loses eight, as the Mac's own
  `leaks` finds running it there. They ask for the task's *ledger*
  (`ledger`, `src/kernel/darwin/ledger.rs`): XNU's table of named counters
  per task, of which six are kept here (`cpu_time`, `phys_mem`,
  `wired_mem`, `internal`, `phys_footprint`, `internal_compressed`, found
  by name in the template) with the numbers `proc_info` tells; nothing is
  purgeable (`mach_vm_purgable_control` fails). What these tools take
  their time over: each `mach_vm_region` on another task works out the
  task's whole region list again, some tens of milliseconds with the
  shared cache mapped, so a `vmmap`, `heap` or `leaks` runs for 15 to 30
  seconds on a debug build.

### The machine as the host port tells it

`src/kernel/darwin/host.rs`. The machine a Darwin task asks about is the
VM, never the host under it:

- **`host_statistics`/`host_statistics64`**: `HOST_VM_INFO(64)` is the
  guest's RAM as the Linux side's `/proc/meminfo` has it, in pages of the
  task's size: free, *active* (in use and not the page cache's, which is
  also the *anonymous* count), *inactive* (the page cache, also the
  *file-backed* count); nothing is wired, speculative, purgeable or
  compressed, and the fault, copy-on-write, page-in and swap counters stay
  zero, since nothing counts them and there is no pager. A caller built
  for an older revision of the structure gets that one, one with room for
  none `KERN_FAILURE`. `HOST_CPU_LOAD_INFO` is CPU ticks of a hundredth of
  a second: *user* is what the VM's tasks have used since it started,
  *idle* the rest of its CPUs' time since then; no time is told apart as
  system time, as in `task_info`. `HOST_LOAD_INFO` has no load average
  (the `vm.loadavg` sysctl has none either) and a Mach factor of one per
  CPU. Another flavour is `KERN_INVALID_ARGUMENT`.
- **`host_processor_info`**: `PROCESSOR_BASIC_INFO` and
  `PROCESSOR_CPU_LOAD_INFO` for each of the VM's CPUs, the VM's ticks
  spread evenly over them (time is not kept per CPU).
- **The processor set** (`host_processor_sets`,
  `host_processor_set_priv`, `processor_set_tasks(_with_flavor)`): how
  `top` lists every task. Root's alone, as XNU hands only a superuser's
  task the privileged host port; and the list has a port only for the
  tasks the caller's PID namespace shows and it may reach by the rule of
  `task_for_pid`, at the access the flavour names.
- **The I/O Kit registry is empty**: `host_get_io_main` gives its port,
  `io_server_version` XNU's, a matching request
  (`io_service_get_matching_services_bin`, `_ool`) succeeds with no
  iterator, as XNU answers when nothing matches, and a matching
  notification (`io_service_add_notification_bin_64`) gives an iterator
  with nothing in it that never has more to tell. Anything else of the
  registry is refused. So `iostat` finds no disk and prints the CPU
  columns, and `top` no disk or network counters.
- **Clocks**: `host_get_clock_service` for `SYSTEM_CLOCK` (time since
  boot) and `CALENDAR_CLOCK` (the date, as `gettimeofday` has it);
  `clock_get_time`, `clock_get_attributes` (XNU's resolution, a hundredth
  of a second); `clock_sleep_trap` sleeps on the system clock for a while
  or until a time and tells the time at its end, with XNU's refusals (not
  a clock: `KERN_INVALID_ARGUMENT`; the calendar clock: `KERN_FAILURE`; a
  kind of time or nanoseconds there can't be: `KERN_INVALID_VALUE`).
  `clock_alarm` is not served.
- With `sysctl.proc_cputype` (the name, then a PID), a read task port's
  `mach_port_space_basic_info` (how many port names a task has) and
  `TASK_VM_INFO_PURGEABLE`, `top -l 1` prints its header and a row per
  process: `vm_stat`, `iostat`, `uptime` and `top` all print the VM's
  state. Left: `top`'s `#WQ` column (`PROC_PIDWORKQUEUEINFO`), its kernel
  memory columns (`TASK_KERNELMEMORY_INFO`) and `TASK_POLICY_STATE` are
  refused, and a task's resident size is counted over at most the first
  4 GiB of its mappings looked at (`vmregion.rs`: a count by walking the
  page tables' own structure wants a call the memory layer doesn't have),
  so two processes of one program can show different sizes.

### Exceptions as Mach messages

`src/kernel/darwin/exception.rs`: a thread's fault told to a port before it
becomes a signal — what a debugger, a crash reporter and a language runtime
that mends its own faults register for.

- **Handlers.** A thread and a task each have one per exception type: a
  send right, a behaviour and a thread-state flavour
  (`thread_set_exception_ports`, `task_set_exception_ports`, and their
  `get` and `swap`, which tell the types that share a handler once, as XNU
  does). A forked child has its parent's task handlers, and a new program
  keeps its task's (how a parent watches what it spawns); a thread's are
  its own. XNU's checks of what is registered are made: the type mask, the
  behaviour, the flavour (one of XNU's that isn't told here is refused,
  and noted), 64-bit codes for the behaviours that have no 32-bit message.
- **What is raised.** `EXC_BAD_ACCESS` (`KERN_INVALID_ADDRESS` for a page
  nothing maps, `KERN_PROTECTION_FAILURE` for one that forbids the access,
  and the address; x86-64's general protection fault as
  `EXC_I386_GPFLT`), `EXC_BAD_INSTRUCTION` (arm64: with the instruction),
  `EXC_ARITHMETIC` (x86-64's divide error) and `EXC_BREAKPOINT` (`brk`,
  `int3`). A failed pointer authentication, a misaligned access, a touch
  past the end of a mapped file, a floating-point trap and a single step
  stay signals only; nothing raises `EXC_CRASH`, `EXC_GUARD`,
  `EXC_RESOURCE` or `EXC_SOFTWARE`, and there are no corpses.
- **The order.** The thread's handler for the type, then its task's
  (`exception_triage`'s order; there are no host handlers), then the
  signal. The message is `exception_raise` (`EXCEPTION_DEFAULT`: the
  thread's and the task's ports), `exception_raise_state`
  (`EXCEPTION_STATE`: the thread's state in the handler's flavour) or
  `exception_raise_state_identity` (both), from the `mach_exc` subsystem
  with 64-bit codes under `MACH_EXCEPTION_CODES`; and `mach_exc`'s
  `mach_exception_raise_identity_protected` and
  `_state_identity_protected`, which carry the thread's ID (what
  `thread_selfid` tells it) and a task identity token in place of the
  ports. The token names the task and gives nothing of it:
  `task_identity_token_get_task_port` turns it into the task's control,
  read or name port for a caller who may have that port, and
  `task_create_identity_token` makes one. The ports sent are the control
  ports (as on a Mac in developer mode); each use of them is checked like
  any other.
- **The wait.** The thread is held until the message is answered — passed
  over by the schedulers as a suspended thread is, its registers readable
  and settable through its port meanwhile. `SIGKILL` ends the wait, and
  so does any signal the thread doesn't block whose action is the default
  and whose default is to end the process (XNU's `psignal` aborts the
  thread it gives such a signal to: "needs to act like SIGKILL"); the
  process dies of that signal. A signal with a handler, an ignored or a
  blocked one waits for the answer as the thread does. (XNU spares a
  thread-directed signal, `pthread_kill`'s, the same way; here it ends
  the wait like one sent to the process.)
  `KERN_SUCCESS` lets it go on, from the state the reply carries for the
  behaviours with state. Any other answer — or the reply right going away
  unanswered: the message destroyed, its receiver dead — passes the
  exception to the next handler, and past the last the fault is the signal
  it always was. (The thread runs the faulting instruction again, faults
  again, and finds where its exception had got to.)
- **Hardened handlers.** A task registers one port, made for it
  (`mach_port_construct` with `MPO_EXCEPTION_PORT`), with a key and the
  exceptions, behaviour and flavour it may be used with
  (`task_register_hardened_exception_handler`: once, a key with a zero top
  byte refused, as macOS 27 does); its threads then take it as their
  handler for no more than that (`thread_adopt_exception_handler`:
  `KERN_DENIED` for another port, more types, or before anything is
  registered). Of such a handler's answer only where the thread goes on is
  taken, as on XNU.
- **Signed state.** A thread that authenticates its pointers has the
  state in the message signed (see *Signed state* under *Tasks and
  threads through their ports*), with a random diversifier in its flags'
  top byte (XNU's `pac_replace_ptrs_user`, on by default). Of the answer,
  a `pc` or `lr` still marked as the kernel's is not taken — the thread's
  own stays — so a handler moves the thread by signing the address
  itself: with the A instruction key against the diversifier blended with
  the name's discriminator, the mark cleared, which is what
  `arm_thread_state64_set_pc_fptr` does. A hardened handler told the
  task's identity (`EXCEPTION_STATE_IDENTITY_PROTECTED`) signs against
  the key it registered instead, as on XNU. An address signed otherwise
  is poisoned, and the thread faults there.
- **Who is told.** A handler may outlast its right to look into the task
  (it is inherited, and kept by a new program), so each records who
  registered it, and is passed over unless that process is the task
  itself or could `ptrace` it now — the same user, user namespace,
  capabilities and dumpability the task ports ask for. A reply's state is
  taken only from a process that may reach the thread.
- **Real programs.** JavaScriptCore registers a hardened handler when it
  starts and has every thread adopt it; refused, it ends at once — so
  `jsc` (and what embeds it) runs. Its WebAssembly bounds checks by fault
  work too: a load past the end of a module's memory faults, the handler
  reads the signed state, answers with a pc signed against its key, and
  the script catches `WebAssembly.RuntimeError`.

### Threads, waits and libdispatch

`src/kernel/darwin/thread.rs`, `wait.rs`, `psynch.rs`, `workq.rs`,
`kqueue.rs`, `workloop.rs`:

- **A thread is a clone.** `bsdthread_create` makes a Linux thread of the
  process (`do_clone` with the thread flags), then points it at
  libpthread's registered `thread_start` with `x0` the `pthread_t`, `x1` a
  new thread port's name (also stored in the TSD's thread-self slot), `x2`/
  `x3` the function and argument, `x4` the stack, `x5` the flags
  (`PTHREAD_START_TSD_BASE_SET` added), and `TPIDRRO_EL0` at the
  `pthread_t`'s TSD. It gets its own Darwin state (thread port, scratch
  area); the port names, libpthread's registration, the workqueue and the
  kqueues are the process's (`ProcState`). `bsdthread_terminate` signals
  the joiner's semaphore, frees the stack it runs on, drops its port and
  exits the thread.
- **Waits are futex waits.** A call that has to wait parks on a
  `FutexKey` — the word's own for a `ulock`, a *channel* (a key no guest
  word has) for a kernel object — exactly as a Linux `FUTEX_WAIT` does:
  the call runs again when woken, at its deadline (`wake_deadline`), or
  when the scheduler has parked tasks look again, and each run looks at
  its condition first. So the serial and SMP schedulers, signals, exit and
  timeouts treat a Darwin wait as any other.
- **psynch** (`psynch.rs`) is the kernel half of libpthread's condition
  variables, mutexes and read/write locks. The library keeps a lock's
  state in user memory, in sequence words counting in `PTHRW_INC` (0x100),
  and comes to the kernel only to block and to wake; the kernel never
  reads the words, it is told them in the calls. What it keeps for an
  object is a queue found by where the object is — its address in the
  process, or its page for memory processes share, so a
  `PTHREAD_PROCESS_SHARED` lock works between a process and its child —
  and a thread that waits parks on that key and makes its call again when
  woken. Each table of queues (a process's, the VM's for shared memory)
  holds 16384 at most, each charged to the VM's kernel-memory limit; past
  that a call fails with `EAGAIN`.
  - *Condition variables* (`psynch_cvwait`/`_cvsignal`/`_cvbroad`/
    `_cvclrprepost`): the kernel keeps the highest wake-up sequence (`U`)
    signals and broadcasts made, and lets a waiter go once its place in
    line (`L`) is covered — so a signal that comes before its waiter's
    `psynch_cvwait` isn't lost — returning `PTHRW_INC` for it to add to
    `S`. A wait that names its mutex has the kernel drop it first, once.
  - *Mutexes* (`psynch_mutexwait`/`_mutexdrop`) come to the kernel when
    contended: `kern.pthread_mutex_default_policy` is first-fit on macOS,
    where an unlock that sees waiters drops, the drop is a token any
    waiter takes (the one woken or one that comes later), and its taker
    tries for the lock again in user memory. A fair-share mutex's drop
    names its successor, the waiter one past the drop's `U`, which owns
    the mutex when its wait returns.
  - *Read/write locks* (`psynch_rw_rdlock`/`_rw_wrlock`/`_rw_unlock`)
    follow XNU's rules, which the library's user half is written against:
    an unlock tells how many threads should be waiting, and when they all
    are the lock goes to the next in sequence — the lowest writer alone,
    or every reader before it — each returning what to add to `S` and the
    bits `L` is to have; until then the unlock is kept, and the last
    waiter to come does the granting. Readers that come while only
    readers hold the lock are let in on the grant already made. The
    grant rules are checked by a model of the library's user half run
    against them (two to six threads, 400 schedules). `psynch_rw_longrdlock`
    and `_rw_yieldwrlock` fail with `ESRCH` and `_rw_upgrade`/`_downgrade`
    return 0, as XNU's stubs do; `_rw_unlock2` is `ENOTSUP`.
- **The workqueue.** `WQOPS_QUEUE_REQTHREADS` hands each request to an
  idle workqueue thread (woken) or a new one (a stack, guard page and
  `pthread_t` mapped in the process, started at `start_wqthread` with
  `WQ_FLAG_THREAD_NEWSPI|PRIO_QOS|`*qos*), up to 64 threads; a thread back
  in `WQOPS_THREAD_RETURN` takes the next request at once (`REUSE`: its
  registers set for a fresh upcall) or parks idle.
- **kqueues** are kept per process; a `kqueue()` descriptor is an eventfd
  standing in for it. The *workqueue kqueue* (`kevent_qos(-1, …,
  KEVENT_FLAG_WORKQ)`, libdispatch's) hands what fires to workqueue
  threads, the events on the thread's stack below its `pthread_t`
  (`WQ_FLAG_THREAD_KEVENT`), those at the event manager's priority to one
  manager thread at a time (`EVENT_MANAGER`); an idle thread parks until
  the next timer, and a timer armed with no thread to see it gets one.
- **An event asks for its thread.** What a knote watches may happen with
  no workqueue thread idle to take it: a message from another process, a
  child's exit, a signal, a file written by someone else, while the
  process has started no workqueue thread yet or all of them are at work.
  XNU makes the thread request from wherever the event came. Here a new
  thread is a clone of a thread of its own process, with a stack that
  process maps, so the event leaves the request *owed* on the process
  (`workq::Bell`) and sends one of its threads asleep in the kernel back
  through its call's entry, where the request is made
  (`Kernel::darwin_enter`); a thread that is awake makes it at its next
  call. One limit follows: a process whose threads all compute without a
  system call gets the thread for such an event at its next call, not
  before.
- **Workloops** (`kevent_id`): libdispatch runs every serial queue as one,
  whether or not the kernel advertises them (and only hands libpthread its
  workloop entry when it does, so nixvm does). A thread request goes to a
  workqueue thread (`WQ_FLAG_THREAD_WORKLOOP`, the workloop's id just
  before its events), which serves the workloop until
  `WQOPS_THREAD_WORKLOOP_RETURN` with the changes it leaves; a workloop
  with an owner (a `dispatch_sync` holding it) or a servicer isn't served
  again meanwhile; `NOTE_WL_SYNC_WAIT` blocks until the matching
  `SYNC_WAKE` (which may come first); debounce words fail changes with
  `ESTALE` as XNU's `filt_wlupdate` does.
- **`EVFILT_MACHPORT`** (dispatch's mach channels, XPC connections) fires
  when the port (or a member of the port set) has a message; the event says
  `MACH_RCV_TOO_LARGE` with the message's size and the port, and
  libdispatch receives it itself — so messages are never copied into event
  buffers.
- **`EVFILT_VNODE`** watches a file or directory by device and inode.
  `kernel/fsnotify.rs` records the nodes a guest syscall touches and
  posts events if the operation succeeds. Watches combine `NOTE_WRITE`,
  `NOTE_EXTEND`, `NOTE_ATTRIB`, `NOTE_LINK`, `NOTE_RENAME` and `NOTE_DELETE`
  according to their masks. Closing the watched descriptor removes its
  knotes. The hooks cover ordinary guest file operations. They do not
  monitor external host writes or stores through shared mappings.

### Signals

`src/kernel/darwin/signal.rs`. Which signals are pending, blocked, caught
or ignored, and when one is delivered (at a system call's end, or a fault),
is the kernel's own machinery's, in Linux numbers; Darwin's numbers,
`sigset_t`s and `sigaction` flags are translated at the boundary
(`abi::signal_to_linux`, `sa_flags_to_linux`, `si_code_from_linux`).

- **`sigaction`**: libSystem passes `struct __sigaction` with `sa_tramp`,
  its `_sigtramp` (signed: its code is stripped). The handler is recorded
  as a Linux one whose restorer is the trampoline. The old action reads
  back Darwin's way, flags included.
- **The frame** is XNU's `sendsig` for arm64 (`bsd/dev/arm/unix_signal.c`):
  below a 128-byte red zone (or at the top of the alternate stack, for an
  `SA_ONSTACK` handler not already on it), 16-aligned, `struct
  user_sigframe64` — a 104-byte `siginfo` (Darwin signal number, `si_code`
  — 0 for a signal a process sent, as XNU leaves it — the sender's PID,
  `si_addr` the fault address or the pc), the 56-byte `ucontext`
  (`uc_onstack`, the mask to restore, the stack, `uc_mcsize` 816,
  `uc_mcontext`), and the 816-byte `mcontext64` (exception state with the
  fault's address and syndrome; the thread state `x0`–`x28`, `fp`, `lr`,
  `sp`, `pc`, `cpsr`; the NEON state). The trampoline starts with `x0` the
  handler, `x1` `UC_TRAD` or `UC_FLAVOR` (`SA_SIGINFO`), `x2` the signal,
  `x3`/`x4` the `siginfo` and `ucontext`, `x5` the token.
- **Pointer authentication**: XNU signs the thread state it writes with the
  process's keys (`machine_thread_state_convert_to_user`), unless the thread
  has no JOP, when it says `__DARWIN_ARM_THREAD_STATE64_FLAGS_NO_PTRAUTH`
  and writes plain values. nixvm writes every frame that second way:
  libSystem's accessors (`__darwin_arm_thread_state64_get_pc`/`set_pc_fptr`
  and the rest) honour the flag, so a handler that reads or moves the pc
  works either way, and nothing has to sign with the process's keys in the
  kernel. `sigreturn` takes a state with the flag as it is and strips the
  codes from one a program signed (an IB-signed `lr` kept). A failed
  authentication is `SIGBUS` (above), which a handler may catch and step
  over through the frame's `pc`.
- **`__sigreturn(uctx, infostyle, token)`** restores the registers, NEON
  state and mask from the `ucontext` the trampoline hands back.
  `UC_SET_ALT_STACK`/`UC_RESET_ALT_STACK` (`siglongjmp` leaving a handler on
  the alternate stack) need nothing: whether a thread is on its alternate
  stack is where its stack pointer is. **The token**: each thread has a
  random value; the frame's token is the `ucontext` address XORed with it,
  and once a process's first `sigaction` with a handler asked for it
  (`SA_VALIDATE_SIGRETURN_FROM_SIGTRAMP`, which libSystem sets), a
  `sigreturn` with a different one fails (`EINVAL`), as XNU's
  `ps_sigreturn_validation` decides.
- `sigaltstack` (Darwin's `stack_t`: `ss_sp`, `ss_size`, `ss_flags`;
  `MINSIGSTKSZ` 32 KiB), `sigsuspend` (the mask by value), `__sigwait`,
  `sigpending`, `setitimer`/`getitimer` (Darwin's `timeval` has an `int`
  `tv_usec`), `__semwait_signal` as libSystem's `nanosleep` uses it (a
  sleep that ends `ETIMEDOUT`, or `EINTR`), `kill`, `__pthread_kill`
  (`raise`); `SA_RESTART` restarts a call by its `svc` again, as on Linux.

### Processes

`src/kernel/darwin/process.rs`.

- **`fork`** is the kernel's (`do_clone`: memory copy-on-write — the shared
  region's mappings with it — descriptors copied), then a Darwin state of
  the child's own: a fresh port name space with its task and thread ports
  under the names the parent's thread knew them by (libSystem's cached
  `mach_task_self_` and the TSD's thread port stay right until its `atfork`
  handlers look again), the parent's special and registered ports, libpthread's
  registration, and none of the parent's workqueue, kqueues or workloops
  (XNU's child has no kqueues). libSystem's wrapper tells the child by
  `x1` = 1 (`x0` 0); the parent gets 0 there and the child's PID. `vfork`
  is `fork` (the kernel gives a vfork child a copy, as QEMU does).
- **`posix_spawn` of a new process** forks the same way, but the child
  starts back at the caller's `svc` with `x16` a number only a spawn child
  answers (`SPAWN_CONTINUE`), which does in the child what XNU does before
  the new image runs: `SETSID`, `SETPGROUP`, the file actions in order
  (`open` at its descriptor, `close`, `dup2` — onto itself clearing
  close-on-exec — `inherit`, `chdir`, `fchdir`), `CLOEXEC_DEFAULT` (all but
  the actions' descriptors closed at exec), `SETSIGMASK`, `SETSIGDEF`; then
  the `execve`, through the embedder's policy as any other. The caller
  waits until the child has exec'd (its PID then goes to `*pid`) or
  failed: then the error is the caller's, and the child ends at once with
  no `SIGCHLD` and is reaped, so the caller sees no child — what XNU's
  `posix_spawn` reports. libSystem's `posix_spawnp` walks `PATH` itself.
  (`SETEXEC` is an `execve`.)
- `wait4` statuses and `waitid`'s `siginfo` carry Darwin's signal numbers;
  `waitid`'s options are translated (`WEXITED` 4, `WSTOPPED` 8,
  `WCONTINUED` 0x10, `WNOWAIT` 0x20). Process groups and sessions
  (`setpgid`, `getpgid`, `setsid`, `getsid`, `kill(-pgrp)`) are the
  kernel's, PIDs shifted.
- **Process and signal events.** `EVFILT_PROC` reports `NOTE_FORK` for
  `fork` and `vfork`, `NOTE_EXEC` on exec, and `NOTE_EXIT` with `EV_EOF`
  on exit. Requesting `NOTE_EXITSTATUS` adds the wait status.
  `EVFILT_SIGNAL` counts signals even if ignored or blocked. Both filters
  wake kqueue and libdispatch waiters directly.
- **The user database**: a guest running as root reads `/etc/master.passwd`
  (`getpwuid`), which a Mac keeps from the user nixvm runs as. On such a
  root (unreadable `master.passwd`, readable `passwd`) nixvm puts a stand-in
  in the root's writable layer, made from `/etc/passwd` with no password
  hashes, `0600` and root's as the guest sees it, so `ls -l` and `id` show
  names (`darwin::stand_in_master_passwd`).

### Process IDs

dyld and libSystem take a process whose `getpid()` is 1 for launchd (dyld
then points standard I/O at `/dev/null` and logs to `/dev/console`). A
Darwin task sees every process ID one up (`abi::PID_SHIFT`): the sandbox's
first process is 2, its parent a launchd at 1 that `kill` and `wait4`
don't reach.

### Files, terminals and the process table

Darwin's file calls are answered from the kernel's own objects — the VFS
(`crate::fs`), the pty layer, the process table — translated per call in
`src/kernel/darwin/`. A call that can block is the Linux call it amounts to
(`Call::linux`), so blocking, restart and the embedder's policy are the
ordinary ones; the composite ones (several Linux calls for one Darwin one)
ask the policy first. The layouts are the SDK's (`struct statfs`, `attrlist`
buffers, `flock`, `termios`, `kinfo_proc`, the `proc_*info` structures: the
same on arm64 and x86-64, both LP64), each with a unit test built from the
documented offsets; the behaviour where the documentation is silent
(`getattrlist`'s packing order, lengths and error cases, `fpathconf` by kind
of node) was observed on a Mac and is what the unit tests in `attrlist.rs`
and `files.rs` encode.

What a Darwin program is told, where the kernel has no such thing:

- **Volumes** (`statfs64`, `getfsstat64`, the volume attributes): one per
  mount of the sandbox. `tmpfs` is `tmpfs`, devtmpfs and devpts are `devfs`,
  the Linux virtual filesystems keep their names, everything else is `apfs`
  (what tools expect of `/`). A volume's name is its mount point's last
  component (`nixvm` for `/`). Every volume says it can clone
  (`VOL_CAP_INT_CLONE`) and keeps immutable files (see *Clones* and *File
  flags* below).
- **Extended attributes**: Darwin's names have no namespace, Linux's do.
  A Darwin name `N` is kept as `user.N`; a listing shows the `user.` ones,
  stripped. A nonzero `position` is `EINVAL` (it is the resource fork's);
  `XATTR_CREATE`/`XATTR_REPLACE`/`XATTR_NOFOLLOW` are Linux's
  `XATTR_CREATE`/`XATTR_REPLACE` and the `l*` calls. A passthrough mount has
  no extended attributes (`ENOTSUP`); the overlay and tmpfs do.
- **Times**: the access, modification and change times are the VFS's, to
  the nanosecond (`st_atimespec` and its kin, `ATTR_CMN_MODTIME`,
  `ATTR_CMN_ACCTIME`, `ATTR_CMN_CHGTIME`). `st_birthtimespec` and
  `ATTR_CMN_CRTIME` are when the file was made, on the filesystems that
  record it (tmpfs, the overlay's upper layer, a host directory whose host
  says); elsewhere (an image) the change time stands in. Setting a
  creation time (`setattrlist` with `ATTR_CMN_CRTIME`) is `ENOTSUP`: it is
  the filesystem's to keep.
- **File flags** (`chflags`, `fchflags`, `st_flags`, `ATTR_CMN_FLAGS`,
  `proc_info`'s `vst_flags`): kept with the file on tmpfs and the overlay. The ones Linux has too are the
  file's inode flags, so they bind Linux and Darwin tasks alike and
  `chattr`/`lsattr` and `chflags`/`ls -lO` show each other's: `UF_IMMUTABLE`
  and `SF_IMMUTABLE` are the immutable flag (nothing about the file
  changes: `EPERM`), `UF_APPEND` and `SF_APPEND` the append-only one,
  `UF_NODUMP` no-dump. An immutable or append-only file a Linux task made
  so reads as the system's (`SF_*`). The others (`UF_HIDDEN`,
  `SF_ARCHIVED`, …) are stored and read back, and mean nothing to the VM.
  Who may set them is XNU's rule: the file's owner or root, and root alone
  for the `SF_*` ones. A filesystem that keeps no flags (an image, `/dev`,
  a host directory on a Mac) answers `ENOTSUP`, counted (`Darwin file
  flags`); setting what a file already has succeeds anywhere. A host
  directory on a Linux host keeps only the ones an inode flag stands for,
  as that host file's own flags and by that host's rules (immutable and
  append-only need its `CAP_LINUX_IMMUTABLE`: `EPERM` without); the others
  are `ENOTSUP` there. A file of the lower layer (the macOS root itself)
  reads as having none, whatever it has on the host.
- **Clones**: `clonefileat`/`fclonefileat` make a copy with a clone's
  semantics. No filesystem here shares blocks between files, so the new
  file is a new inode holding the same bytes, with the source's mode (less
  its set-id bits), access and modification times, flags and extended
  attributes, and its owner when root asks without `CLONE_NOOWNERCOPY` —
  everything a program can see of a clone except the disk space it saves
  and the time it doesn't take. A regular file or, with `CLONE_NOFOLLOW`,
  a symbolic link: a directory's tree is not cloned (`ENOTSUP`, counted).
  `EEXIST` if the name is taken, `EXDEV` across volumes. `cp -c` and
  `copyfile(3)`'s `COPYFILE_CLONE` clone this way instead of falling back.
- **Guarded descriptors**: opened, written and closed as asked, with XNU's
  argument checks; the guard itself is not enforced (a plain `close` works).
- **`fsgetpath`**: there is no inode index, so the file is looked for among
  what the task has at hand — its program, its directories, its open
  descriptors, the mount roots.
- **Terminals** are Linux's (`kernel::pty`, the console). A `termios` is
  translated both ways, flag by flag and control character by control
  character; what only Darwin has (`ALTWERASE`, `NOKERNINFO`, the status and
  delayed-suspend characters, the DTR/DSR/DCD flow controls) reads as off
  and is dropped when set; a speed Linux has no code for is `EINVAL`.
  A pty's slave is `/dev/pts/N`; Darwin's `ttyname(3)` only looks in `/dev`
  itself, so a Darwin task sees it as `/dev/ttysNNN`: listed there by
  `getdirentries64`, named so by `ptsname` and `F_GETPATH`, and taken for
  `/dev/pts/N` by `open`, `stat`, `access`, `chmod`, `chown` and
  `getattrlist`.
- **Processes** (`kern.proc`, `proc_info`): the ones in the task's PID
  namespace, numbered as it numbers them (one up, see *Process IDs*), with
  the launchd at 1 listed as their ancestor — a name and nothing to look
  into (`EPERM`). `struct kinfo_proc` carries identity, credentials, state,
  terminal and groups; kernel addresses and signal masks are zero.
  `kern.procargs2` is the program's path and arguments; the environment is
  not kept after `exec`. A Darwin process's start time is when it was
  forked (a new program in it doesn't change that); its resident size
  (`PROC_PIDTASKINFO`, `proc_pid_rusage`) is the pages of its mappings that
  have a frame, counted when asked, up to 4 GiB of mappings; its CPU time
  is all told as user time. Its threads (`PROC_PIDLISTTHREADS`,
  `PROC_PIDLISTTHREADIDS`, `PROC_PIDTHREADINFO`, `PROC_PIDTHREADID64INFO`)
  are listed by the handle libpthread gave each, or by ID. Another user's process shows its
  `PROC_PIDTBSDINFO` but not its task, files or memory (`EPERM`), as XNU.
- **Mapped files** (`PROC_PIDREGIONPATHINFO`): mappings made with `mmap`
  name their file. The program and `dyld` are copied in by the loader, so
  their regions name none; the shared cache's do.

### Sockets and name resolution

A Darwin task's sockets are the VM's (`kernel::net`): the same objects a
Linux task gets, in the same network namespace, behind the same policy.
With no network granted there is loopback and nothing else; `connect` to
anywhere else is `ENETUNREACH`, and nothing here opens a host socket on its
own. The personality translates at the call:

- **Addresses** are BSD's: a length byte, a one-byte family (`AF_INET6` is
  30), `sockaddr_un` with 104 bytes of path. A call that returns one writes
  what fits and stores the length it wrote, as XNU does; a stream's
  `recvfrom` names no sender. A connected `AF_UNIX` socket knows the path
  it was connected to at both ends (the pair itself keeps none: the
  personality remembers it).
- **Options**: `SOL_SOCKET` is `0xffff`; each option Darwin and Linux share
  is renumbered, and a flag option reads back as its bit, not as 1
  (`SO_REUSEADDR` is 4, `TCP_NODELAY` 4). `SO_LINGER` counts in ticks and
  `SO_LINGER_SEC` in seconds; a timeout is a 16-byte `timeval`; `SO_NREAD`
  and `SO_NWRITE` count; `SO_NOSIGPIPE` is kept by the personality (a write
  to such a socket is sent with `MSG_NOSIGNAL`, which Darwin has no flag
  for) and inherited by `accept`, with `O_NONBLOCK`. `LOCAL_PEERCRED` is a
  `struct xucred`. A handful of hints with nothing to act on here are
  accepted and read back (`SO_NOADDRERR`, `SO_DEFUNCTOK`, …); every other
  option is `ENOPROTOOPT`, recorded as unsupported, rather than stored and
  ignored.
- **Messages**: `msghdr` is 48 bytes and `cmsghdr` 12, aligned to 4;
  `SCM_RIGHTS` both ways, cut with `MSG_CTRUNC` when the room is short;
  any other control message on a send is `EINVAL`. `sendmsg_x` and
  `recvmsg_x` move several datagrams a call. A flag with no meaning here
  is `EINVAL`, recorded.
- **Events**: a socket's `EVFILT_READ` and `EVFILT_WRITE` carry what XNU's
  do — the bytes waiting or the room left, a listener's queue length,
  `EV_EOF` (with the error in `fflags`) while data is still to be read,
  `NOTE_LOWAT` — on a kqueue, the workqueue's and a workloop's, which is
  how libdispatch's sources see sockets.
- **Interfaces** are the socket layer's under Darwin's names: `lo0`, and
  `utun0` for the link a granted network shows the guest. `getifaddrs`
  reads them from `sysctl` (`NET_RT_IFLIST`), `ifconfig` from that and the
  `SIOCGIF*` ioctls.
- **Refused, loudly**: `AF_ROUTE`, `AF_SYSTEM`, `PF_NDRV` and unknown
  families (`EAFNOSUPPORT`), raw sockets (`EPERM` without privilege, else
  `EPROTONOSUPPORT`), `necp_*`, `peeloff`, `socket_delegate`,
  `pid_shutdown_sockets` (`ENOSYS`); each shows in the run's unsupported
  list.

**Name resolution.** Darwin's `getaddrinfo` does not speak DNS. It asks the
resolver daemon, `mDNSResponder`, over a stream socket at
`/var/run/mDNSResponder` (the DNS-SD client protocol: a shared connection,
one `DNSServiceQueryRecord` each for `A` and `AAAA`, the request's last
byte carrying a socket for its error code), and with nobody there it fails
at once: only `/etc/hosts` is read without the daemon. A VM runs no daemon,
so nixvm stands in for this one the way it stands in for the kernel
(`kernel/darwin/dns.rs`): a `connect` to that path that finds no listener
in the guest is connected to the stand-in. (A guest that runs a daemon of
its own at the path gets its own.)

The stand-in answers nothing by itself. Each question goes out as a DNS
query from a UDP socket of the VM's socket layer, in the asking task's
network namespace, to the resolvers the guest's `/etc/resolv.conf` names
and then to the ones nixvm gives a guest that has no such file (a Darwin
root's `resolv.conf` describes the machine it came from, whose resolvers
this VM may not be allowed to reach). Those datagrams are a guest's
datagrams: routed, intercepted (`Egress::resolve`, name allowlists) and
refused like any other. The records of the answer are passed on as they
came, `CNAME`s included when asked for; a name without the record, a name
that does not exist, and no resolver that can be asked (no network) are
all the daemon's "no such record", which `getaddrinfo` reports as
`EAI_NONAME` without waiting. A resolver that does not answer in two
seconds is followed by the next; a query that asked for a timeout gets it
after thirty. The service has no thread: it takes its turn at the start of
Darwin tasks' system calls while it has connections.

Certificate trust is another daemon's (`trustd`), which is not stood in
for: a TLS client that verifies against a file (`curl` with
`/etc/ssl/cert.pem`, `git`) works for the chains that file covers, and
fails verification where the Mac itself would have fallen back to the
system trust store.

### System calls: the plan by area

Done in round 1 is listed above. What libSystem and simple tools need next,
by area — each a separable piece of work under `src/kernel/darwin/`:

1. *(done, round 2)* **Shared region**.
2. *(rounds 2, 3, 5 and 7)* **Mach IPC** now includes messages between
   tasks, port notifications, guards, and tasks and threads through their
   ports (state, suspension, another task's memory), and exceptions as
   messages to a thread's or task's handler, hardened handlers included.
   Queues have limits, and ports, names and messages in transit are
   charged to the VM's kernel-memory limit. Thread state is signed for
   arm64e threads, and the host port tells the VM's statistics. Remaining
   work includes vouchers and fileports.
3. *(done, round 3)* **Threads and dispatch**: `bsdthread_*`, ulocks,
   psynch condition variables, semaphores, the workqueue, `kevent_qos`,
   `kevent_id` workloops; psynch mutexes and read/write locks since.
   Left: workqueue narrowing, idle-thread timeouts, cooperative
   workqueues, QoS overrides.
4. *(rounds 3–5)* **kqueue/kevent/kevent64** supports `EVFILT_USER`,
   `TIMER`, `READ`/`WRITE`, `MACHPORT`, `PROC`, `SIGNAL` and `VNODE`.
   `READ` and `WRITE` still poll for readiness every 10 ms.
5. *(done, round 4)* **Signals**: above. Left: `SIGEMT`/`SIGINFO` (no Linux
   signal carries them: `sigaction` reports the default, `kill` refuses
   them), signing the frame's thread state with the process's keys.
6. *(done, round 6)* **Files and structs**: see *Files, terminals and the
   process table* below. File flags, creation times, nanosecond
   timestamps and clones (copies with a clone's attributes) came with the
   VFS keeping them. Left: setting a creation time, cloning a directory,
   guard enforcement, `F_SETLKWTIMEOUT`, `F_LOG2PHYS`, `searchfs`, `exchangedata`,
   ACLs, the terminal requests Linux's ptys lack (`TIOCSTI`, `TIOCEXCL`,
   `TIOCPKT`).
7. *(done, round 6)* **sysctl/proc_info**: `kern.proc.*`, `kern.procargs2`
   and `proc_info` for the processes a task can see, below; since
   round 7 the thread flavours, a start time of its own for each process
   and its resident size. Left: socket and shared-memory descriptors
   (`PROC_PIDFDSOCKETINFO`, …), work queue and coalition calls, a
   process's environment in `kern.procargs2`, and a thread's recent CPU
   share (`ps`'s `%CPU` is 0).
8. *(rounds 4 and 5)* **Processes** still need fileports.
   `process_policy` has XNU's argument checks and every answer that needs
   no machinery behind it (`policy.rs`): the policies XNU no longer serves
   are `ENOTSUP`, a CPU usage limit reads as none and can be cleared, and
   the marks that change nothing in a VM are taken (importance donated,
   no two threads to a core, CPU security mitigations); setting a CPU
   usage limit and holding an importance assertion are refused
   (`ENOTSUP`, recorded as unsupported). (`setpriority` takes a nice value up to Darwin's 20,
   which runs as the kernel's last, 19, and is told as 20 while it is
   that.)
9. *(done, round 7)* **Networking**: see *Sockets and name resolution*
   below. Left: raw, routing (`AF_ROUTE`), `AF_SYSTEM`/`kern_control` and
   `PF_NDRV` sockets and `necp_*` (refused: `EAFNOSUPPORT`, `EPERM` or
   `EPROTONOSUPPORT`, `ENOSYS`, each recorded as unsupported), the
   connection-less `connectx` forms (a source address, TFO data), `SCM_CREDS`
   and the timestamp control messages, `SO_TIMESTAMP` and the options with
   no Linux counterpart, `ifconfig`'s IPv6 ioctls (`SIOCGIFAFLAG_IN6`, …),
   route dumps (`NET_RT_DUMP`), multicast DNS, DNS over TCP for a truncated
   answer, the daemon's other operations (browse, register, …), and
   `proc_info`'s socket flavours.
10. **x86-64 Darwin** on KVM and rsemu's x86 core. *Done, round 6, for
    synthetic programs* (`src/kernel/darwin/x86.rs`, `signal_x86.rs`,
    `src/darwin/commpage_x86.rs`; `tests/darwin/x86.rs` runs
    `static_x86.S` and `probe_x86.c` behind `dyld_x86.S` on both backends,
    the KVM run skipping without `/dev/kvm`):
    - **The call**: `syscall` with the class in the top byte of `eax`
      (`0x2000000` BSD, `0x1000000` Mach traps, `0x3000000`
      machine-dependent), arguments in `rdi`, `rsi`, `rdx`, `r10`, `r8`,
      `r9` and the seventh on at `rsp + 8`; `syscall(2)` (number 0) takes
      the number in `rdi`. A BSD call answers in `rax` and `rdx` with carry
      clear, or the `errno` with carry set (`Vcpu::set_syscall_carry`: on
      KVM the flags the pending `sysretq` loads); a trap in `rax` alone. An
      unknown class, a 32-bit entry (`int $0x80`) and the other
      machine-dependent calls (LDT, hypervisor traps) fail and are counted.
    - **TSD**: machine-dependent call 3 (`thread_fast_set_cthread_self`)
      sets `gs` base; a thread the kernel starts gets it set.
    - **The loader**: x86-64 slices (thin and fat), `LC_UNIXTHREAD` with
      `x86_THREAD_STATE64`, 4 KiB pages (`hw.pagesize`, `host_page_size`,
      `mmap` and `mach_vm_allocate` placement, the stack guard `main_stack=`
      names), the same startup stack as arm64.
    - **The commpage** at `0x7FFFFFE00000` (one page above the address
      space nixvm manages: `GuestMemory::map_high_page`, read-only,
      shared by `fork`, renewed by `execve`): signature, version 14,
      capabilities from the CPU's `CPUID`, CPU counts, memory size, page
      shifts. **`mach_absolute_time` has no trap on x86-64**: libsyscall
      scales `rdtsc` with the page's `NT_*` fields. On KVM nixvm publishes
      the counter's rate (the calibration the Linux vDSO uses), once per
      VM: the guest's clock is exact and costs no exit. rsemu's x86 core
      counts the cycles it charged, each thread's core its own, so there
      the scale is 0 and the kernel stores the time in `NT_NS_BASE` each
      time the task is back in the kernel (a call, a fault, the end of a
      time slice): monotonic, the same for every thread, as fine as a
      time slice. `gettimeofday` uses its system call (the page's
      `NEWTIMEOFDAY` data stays zero).
    - **Threads**: `bsdthread_create` and workqueue upcalls start as a
      function call would (`rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`), the
      stack 16-aligned. **Processes**: a `fork` child sees `rdx` = 1; a
      `posix_spawn` child re-issues the call at the same `syscall`.
    - **Signals**: XNU's x86-64 frame (red zone, `ucontext`, `siginfo`,
      then `mcontext64` — 712 bytes — or `mcontext_avx64` — 1032 — as the
      CPU has AVX, with the trap number, error code and fault address),
      the trampoline entered as a function (`rdi` handler, `rsi`
      infostyle, `rdx` signal, `rcx` siginfo, `r8` ucontext, `r9` token),
      `sigreturn` restoring the general registers, flags, x87/SSE and the
      `ymm` upper halves.
    - `sysctl` (`hw.machine` `x86_64`, `hw.cputype`, `hw.cpufamily`,
      page sizes), `host_info` and `kern.version` say x86-64.

    *Left*, all for a real userland:
    - **The shared region** is at `0x7FF800000000` (`SHARED_REGION_BASE_X86_64`),
      above the 1 TiB a guest's address space spans (`DEFAULT_GUEST_VSIZE`;
      nixvm's control block sits between the region's end, `0x7FFFFE000000`,
      and the commpage, so they don't collide). The address space has to
      reach it before the real `dyld` can map an x86-64 shared cache, and
      `shared_region_check_np`/`map_and_slide` have to use that base.
    - **An image**: `…/ventura-i386` (and `…/ventura`) still answer `403
      DENIED` to an anonymous pull (December 2026), so nothing real was run.
    - The commpage's second page (`pfz=`, the preemption-free zone behind
      `OSAtomicFifoEnqueue`), the x86-64 `sysctl` names (`hw.optional.sse4_2`
      and the like, `machdep.cpu.*`), x86 thread-state flavors in
      `thread_get_state`/`thread_set_state`, the LDT calls, 32-bit (i386)
      programs.
    - A snapshot doesn't carry the commpage page yet.
    - A clock in rsemu's x86 core that every core of a machine shares and
      that follows the host's: until then a program that only spins on
      `mach_absolute_time` sees it move once per time slice.
11. *(done, round 2)* **HVF** on macOS arm64 hosts: `TPIDRRO_EL0`, PAuth
    keys, arm64e.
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
  translations (errno, flags, signals, stat, dirent), sysctl's name table
  and version strings, the reverse syscall-number table, the kevent
  layouts and filters, workqueue request flags, psynch sequence order,
  mutex drops and the read/write lock's grants (a model of libpthread's
  user half run against them).
- `tests/darwin.rs`: synthetic programs built at test time (skipping
  without `clang`/`ld64.lld`): `static.S` (the carry convention), and
  `probe.c` behind the stand-in `dyld.S` (the dyld contract, then each
  call's result, one line each). New calls get a line there.
  `taskport.c` and `excport.c` say Mach's own way, with no libSystem, what
  one task does to another through its ports — a child's memory and
  registers read and changed; a child's fault told to its parent's port
  and answered with new registers, refused, stepped over through the
  thread's port, or left to the signal; the identity-protected message and
  its token; what a hardened handler may be registered and adopted with —
  on arm64 here and on x86-64 in `tests/darwin/x86.rs`. `qport.c` fills a
  queue to its limit (a sender timing out, the limit told and set, the
  send-possible notification), and floods one with megabyte messages in a
  VM with a 32 MB kernel-memory limit until `MACH_SEND_NO_BUFFER`.
  `host.c` asks the host port for the machine's memory and CPU ticks
  (which go up as it runs), its processors, the processor set's tasks (as
  root and not), the I/O Kit registry (no match, an empty iterator) and
  the clocks, and sleeps on them, on both architectures.
  `excport.c` also leaves a fault unanswered and sends the child
  `SIGTERM`: it dies of it, unless it blocks the signal, when it waits for
  the answer.
- `tests/darwin/arm64e.rs` (in the same test binary), always on rsemu's
  core: `pauth.c` three ways — an arm64e program (every key), an arm64 one
  behind an arm64e `dyld` (the B instruction key alone) and behind an arm64
  one (no key) — checking each `PAC*`/`AUT*`/`XPAC*` instruction and
  `PACGA`, tagged data pointers, `BLRAA`/`LDRAA`, the compiler's signed
  returns, signed function pointers and `ptrauth` intrinsics, a synthetic
  shared cache's authenticated pointers (slide info v3, signed by the
  kernel or left plain), the keys across `fork`, a thread, a signal
  handler and `sigreturn`, `posix_spawn` and `execve` (a new B instruction
  key, the others kept), the feature sysctls and the commpage, and a
  failed authentication caught as `SIGBUS` and uncaught; and `probe.c`
  built as arm64e, which must say line for line what it says as arm64.
  `tstate.c` (`thread_state_is_signed_for_arm64e_on_rsemu`), as arm64e
  and as arm64: the thread's own state through its port, each pointer
  checked against what the `PAC*` instructions sign (or plain, with
  `NO_PTRAUTH`); a forked child stopped and sent elsewhere by a state
  whose pc the program signed; one sent by a pc nothing signed, which the
  arm64e child dies of and the arm64 one follows; then `excport.c`, whose
  handler answers the signed state it was told with a pc signed against
  the diversifier in its flags.
  `ld64.lld` links arm64e code but writes a plain arm64 CPU subtype and
  refuses authenticated pointers in data
  (`ARM64_RELOC_AUTHENTICATED_POINTER`), so the test sets the subtype and
  the programs keep no signed pointer in static data.
  With `NIXVM_DARWIN_ROOT` it runs the real userland on the software CPU
  too: the `echo` and pipelines tests as they are
  (`rsemu_runs_echo_on_a_macos_root`,
  `rsemu_runs_pipelines_on_a_macos_root`), some thirty tools on both CPUs
  with their outputs compared
  (`rsemu_and_the_host_cpu_agree_on_a_macos_root`), and on a Mac
  `signals.c`, `procs.c`, `ports.c`, `tasks.c`, `exc.c`, `cold.c` and
  `events.c` as arm64e and arm64 the same way
  (`rsemu_and_the_host_cpu_agree_on_signals_and_processes`). The other
  real-root tests are there on the software CPU as ignored tests, each
  saying which instruction of rsemu's it waits for (`-- --ignored
  arm64e::rsemu`).
- Real userland: `NIXVM_DARWIN_ROOT=<root> cargo test --features
  darwin --test darwin` (on a Mac: `NIXVM_DARWIN_ROOT=/
  scripts/hvf-itest.sh --features darwin darwin`) runs `echo`, `ls /`,
  `uname -a`, `sh -c`, then `sw_vers`, `date`, `find`, `plutil` and `perl`,
  shell pipelines and background jobs (`sh`, `bash`, `ls | wc`, `tr`,
  `sort`, `env`, `wait`), the Command Line Tools' shims (`make`, `python3`,
  `git`) when installed, and on a Mac builds `tests/darwin/threads.c`
  (pthreads, `os_unfair_lock`, condition variables with a timeout, a
  read/write lock, libdispatch groups, `dispatch_after`, semaphores, a
  serial queue, `dispatch_apply`), `signals.c` (handlers with `siginfo` and
  the interrupted pc, `setitimer` and `sigsuspend`, a read restarted by
  `SA_RESTART` and one interrupted without, `sigaltstack`, `siglongjmp`, a
  `SIGSEGV` caught with its address,
  `sigpending`/`sigwait`, `usleep`, children killed by signals, `SIGCHLD`)
  and `procs.c` (`fork`, `posix_spawn` with file actions and attributes,
  `posix_spawnp`, a failing spawn, `CLOEXEC_DEFAULT`, a child spawned with
  `SETSID` and `RESETIDS` under another user's effective IDs, nice values
  and background states, `waitid`, a process group killed, `EVFILT_PROC`/`EVFILT_SIGNAL` directly and as dispatch
  sources) as arm64e and arm64 and runs them. It also builds and runs
  `ports.c` (bootstrap services, inherited rights, Mach messages and
  notifications, a Mach receive source whose message comes at once and
  one whose message comes 300 ms later, a guarded port, a queue at its
  limit with a sender that times out and one that waits for room),
  `tasks.c` (a
  task's and a thread's ports: `task_info`, `thread_info`, a thread of its
  own suspended, read and sent elsewhere by `thread_set_state`; a forked
  child's memory read, copied, found by region, protected and written
  through the port `task_for_pid` gives, its registers set while it
  sleeps in a call; who is refused), `exc.c` (a thread's bad access
  caught by a handler thread of its own process, which mends the register
  through the thread's port; the thread's handler asked before the task's
  and the signal after both; a forked child's exception answered by its
  parent with new registers; a handler that dies unanswered; a hardened
  handler adopted by a thread, whose answer only moves the thread — each
  line the same on macOS itself), `cold.c` (each kind of
  libdispatch source — Mach port, process, signal, descriptor, file,
  timer, `dispatch_after` — on a serial and on a global queue, in a
  process whose first use of libdispatch it is and which sleeps in the
  kernel when the event comes from elsewhere) and `events.c` (file,
  directory, fork, exec and exit events) for both architectures. `a_macos_root_runs_file_tools` runs
  `df`, `mount`, `ls -l@O`, `touch -t`, `stat`, `cp -p`, `cp -c`, `mv`,
  `tar`, `find -newer` and `xattr` in the sandbox's `/tmp`;
  `a_macos_root_lists_processes` runs `ps` (launchd, the shell, a child and
  its arguments), `sysctl`, `lsof` on another process, and on a pty made by
  `script`: `tty`, `stty`, `ps`'s terminal column and `zsh -i`;
  `a_macos_root_inspects_processes` runs `ps` on a sleeping and a spinning
  process (state, sizes, CPU time), `vmmap` on a sleeping one (its
  regions and its malloc zones), `sample` on a spinning one, and `heap`
  and `leaks` on `tests/darwin/leak.c`, built there, whose eight lost
  blocks `leaks` names; `a_macos_root_tells_the_machines_state` runs
  `vm_stat`, `uptime`, `iostat` and `top -l 1` and checks they print the
  VM's memory, CPU shares and processes;
  `libpthread_locks_contend_on_a_macos_root` runs
  `tests/darwin/pthreads.c` (first-fit, fair-share and recursive mutexes,
  condition variables, read/write locks, contended by six threads and,
  in shared memory, by two processes) as arm64e and as arm64;
  `a_macos_root_runs_javascriptcore` runs a script in
  `jsc`, which needs its hardened exception handler registered and
  adopted, and a WebAssembly module whose load out of bounds is a fault
  that handler turns into an error the script catches (the thread's state
  told signed, the answer's pc signed against the handler's key). `macos_roots_boot_at_the_same_time` boots four VMs on the root
  at once, several times over; the real-root tests run in parallel like
  any others.

### Milestones

1. *(done)* Mach-O + loader + arm64 entry on rsemu; synthetic programs.
2. *(done, round 2, on HVF)* Shared region + the Mach IPC startup subset:
   the real `dyld` runs `/bin/echo`, `ls /`, `uname -a` and `sh -c` from a
   Mac's own macOS root.
3. x86-64 Darwin on KVM: `/bin/echo hello`, `/bin/ls /`, `/usr/bin/uname -a`
   from the Intel image, through the real dyld. *(Round 6: the CPU's side
   is done and synthetic programs run on KVM and on rsemu's x86 core; the
   real userland waits for the shared region's address and an image, item
   10.)*
4. *(done, round 6, as far as rsemu's instructions go)* PAuth in rsemu:
   arm64e programs on the software CPU, on any host. Synthetic arm64e
   programs run everywhere; of a Mac's own userland, what doesn't need
   `CASP` (above).
5. *(done, round 3, on HVF)* Threads, waits, libdispatch, kqueues,
   workloops, port sets, timer ports: `sw_vers`, `date`, `find`, `plutil`,
   `perl`, the CLT's `python3.9`, and `tests/darwin/threads.c`.
6. *(done, round 4, on HVF)* Signals with handlers, `fork`/`posix_spawn`:
   shells running pipelines of Darwin tools and background jobs, the
   `xcrun` shims (`make`, `python3`, `git`), `tests/darwin/signals.c` and
   `procs.c`.
7. *(done, round 5, on HVF)* Messages and port rights between processes,
   port notifications, bootstrap services, file and directory watches,
   fork and exec events. Covered by `ports.c` and `events.c`.
