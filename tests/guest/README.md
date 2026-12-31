# Guest conformance programs

Small C programs that exercise kernel behaviour from inside a guest, each printing
`PASS` at the end. `tests/guest_conformance.rs` builds them with `gcc -static` and
runs them on the VM: on x86-64 on each backend, and on an aarch64 guest when an
aarch64 cross compiler is installed (`aarch64-linux-gnu-gcc`, or set
`NIXVM_AARCH64_CC`). They also run as
32-bit ARM programs (armv7, hard-float, Thumb-2, no NEON) on rsemu's
A-profile core, built by `arm-linux-gnueabihf-gcc` (or `NIXVM_ARM_CC`), or
else by clang with lld over a musl sysroot that
`scripts/alpine-arm-sysroot.py` fetches from Alpine's armv7 packages and
checks against Alpine's signed index; the x86-only ones are skipped there
(`SKIP_ARM`, each with its reason). On musl they mind its differences from
glibc: no `sbrk` increments, `sched_setscheduler` stubs, the time64 names
of the raw clock calls on 32-bit, and a `select` that doesn't write back
the time left.

They're written to pass on real Linux too, which is how to check an expectation:

```text
gcc -static -pthread -o /tmp/ns_pid tests/guest/ns_pid.c
unshare -Urm /tmp/ns_pid                  # the ns_* programs want root in a user namespace
```

`ns_user` starts as an ordinary user, so run that one with no `unshare` at all, and
`ns_mount` with `unshare -Urmp --fork --mount-proc`, and `ns_net` with
`unshare -Urn sh -c 'ip link set lo up && ./ns_net'` (a new namespace's `lo` starts down). `cgroups` wants root and cgroup v2 (`sudo ./cgroups`; it makes a subtree of its own under
the root cgroup and removes it again). `rlimits` wants root too (`sudo ./rlimits`: it
raises hard limits and runs `SCHED_FIFO` tasks), and so does `sched` (`sudo ./sched`:
it runs real-time tasks on CPU 0 for a few seconds). `exec` needs nothing: it writes
tiny ELF images of its own to exec, and neither do `fifo`, `devfd`, `threads_mm`, `dualstack`, `madvise`, `execthread`, `execargs`, `memfd`, `sysv_shm`, `threadwait`, `connect_again`, `epoll_nested`, `pty`, `ctty`, `exit_race`, `chld_reap`, `sigmap`, `smp_threads` (worth running on more than one CPU: it is about threads that run at once), `dir_remove`, `unix_scm`, `uio`, `ranges`, `clocks`, `cpu_timers`, `mmap_place`, `trailing_slash`, `empty_path`, `dotdot`, `open_flags`, `script_name`, `compat32` (x86-64: 32-bit code and `int $0x80`; build it non-PIE, as `-static` does) and `compat32_insn` (x86-64: the instructions only 32-bit code has — BCD, `BOUND`, `ARPL`, `LES`/`LDS`, segment bases and limits, 16-bit addressing, 16-bit code and stack segments; non-PIE too); `ia32` is an i386 program (`gcc -m32 -static -pthread -o ia32 ia32.c`; the VM runs it as an ELFCLASS32 process, and `compat32` execs it from 64-bit code when it is next to it), skipped where there is no 32-bit libc; `ptrace32` is another (`-m32`: ptrace and seccomp of i386 calls from an i386 tracer), and `ptrace_ia32` (x86-64, non-PIE) traces `int $0x80` from 64-bit code and, when it is next to it, `ptrace32` run as an i386 tracee; `ptrace_regs` (x86-64) checks what a debugger sees beyond the general registers and when — `si_errno`, a `SIGCONT` after a stop, FP state and `rip` at syscall stops, the debug registers and their traps (per thread, and not for the kernel's own accesses), how an interrupted call restarts after its tracer moved it, the stops on the way back from a call — and `ptrace_regs32` (`-m32`) the same through the i386 paths; `creation` checks who owns what it makes only as root (`sudo ./creation`), and `mmap_place` maps below `vm.mmap_min_addr` only as root (`sudo ./mmap_place` lowers that sysctl for a moment and puts it back); `dac` checks file permissions as uid 1000 after making its files as root, so it wants root and a range of ids to switch to: `unshare --map-users=0:$(id -u):1 --map-users=1:100000:65535 --map-groups=0:$(id -g):1 --map-groups=1:100000:65535 ./dac` (with `/etc/subuid` and `/etc/subgid` granting the range), or `sudo ./dac`. CI runs those
on the runner as well as in the VM.
`inotify` runs as anyone too: which events each file operation raises and in what
order, the watch flags, the descriptor's `read`, `poll` and queue limit. With
`unshare -Urm ./inotify` it also checks mounts (a mount's root, a bind mount, an
unmount, a watch kept across an overlay's copy-up), and as root (`sudo ./inotify`)
the limits of `/proc/sys/fs/inotify`, which it lowers for a moment and puts back.
`filetimes` and `fileflags` run as anyone, in the directories named on the
command line (`./filetimes /dev/shm "$HOME"`; with none, `/tmp` and `/mnt`,
which in the VM are a tmpfs and the overlay over the root): the first checks
file times to the nanosecond and which operation updates which, under the
mount's own atime policy (read from `/proc/self/mountinfo`); the second the
inode flags `chattr` sets, `copy_file_range`, `sendfile` and the reflink
ioctls. What an immutable or an append-only file refuses is checked only where
they can be set, which takes `CAP_LINUX_IMMUTABLE` (`sudo ./fileflags /tmp`;
root in a user namespace doesn't hold it). Both also run in a `/work` of their
own, a host directory (`dir:relatime` and `dir:host` say what to expect there).
`open_files` (what is done through a descriptor or a shared mapping is done to
the open file, whatever becomes of its names) runs the same way, in the
directories named or `/tmp` and `/mnt`; with `unshare -Urm ./open_files` it also
checks bind mounts, unmounts and mounts over an open file. So does `same_file`
(a file is one, however it's reached).
`path_errors` makes every path call on every shape of path (through symlinks,
loops and files, with a slash or a dot after it, `/proc`'s links) and compares
the errors with the ones Linux 6.18 gave, which are in `path_errors.h`. After a
change of its shapes or calls, write those anew:
`unshare -Urmpf --mount-proc ./path_errors print`, below the header's first line.
`oom_busy` wants root and a cgroup2 it can mount: a process past its `memory.max` is killed, however busy the other CPUs are.

`busy_text` runs as anyone: when a program can't be written and a file that is
written can't be run (`ETXTBSY`), which 6.11 and 6.12 did otherwise.
`userns_caps` and `sandbox_fs` run as anyone, making their own user namespaces;
as root `userns_caps` also checks how dropping uid 0 drops capabilities, so CI
runs both as root on the runner, and they're worth running as an ordinary user too.
`pauth` checks arm64 pointer authentication (a process's keys across `fork`,
threads and `execve`, `prctl`'s `PR_PAC_*`, the ptrace regsets, a failed
authentication's `SIGILL`, a return address changed under a function built
with `pac-ret`): on a CPU without it, or one the process isn't told of, it
checks that the kernel says so instead, and `./pauth told` prints which; on
other architectures it only prints `PASS`. `snap_pauth` is the snapshot
tests' program with keys (tests/snapshot_arm).
`fsgsbase` checks x86-64's `FS` and `GS` bases where a process is told of
FSGSBASE (`rdfsbase`, `wrgsbase` and the other two against `arch_prctl`, a
tracer's `fs_base` and `gs_base`, `fork`, threads, a signal handler and
`execve`), and where it isn't that the instructions are `SIGILL`;
`./fsgsbase told` prints which, and on other architectures it only prints
`PASS`. `snap_fsgs` is the snapshot tests' program with bases it wrote.
`attacks.c` isn't a pass/fail
program: the Rust test checks that each thing it tries is contained.
`protect.c` isn't a Linux program either: it checks `Passthrough::protect` in a
`/work` the Rust test lays out and protects (`NIXVM_PROTECT`), and the test then
checks the host directory is unchanged. `any_mode.c` runs in a `/work` of its
own too, a host directory: it reads and writes files through the descriptors
that made them whatever their modes, and the test checks the modes on the
host (it passes on Linux as any user).

`ingress.c` is not one of them: it is the server `tests/publish.rs` connects to
from outside the VM, through a published host port and through
`kernel::Ingress` (docs/publish.md). It runs on real Linux as any TCP server
does (`./ingress 7000 4`, then `nc 127.0.0.1 7000`): the first byte sent picks
what it does with the connection, as its header says.
