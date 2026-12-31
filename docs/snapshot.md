# Snapshots, restore and migration

A snapshot is a machine's whole guest-visible state — every task's registers
and kernel state, its memory, its descriptors, the in-memory filesystems —
written to a byte stream. Restoring it builds a machine that carries on
exactly where the first one was: in the same process, in another one, on
another backend (KVM, rsemu or HVF), on another host or
OS, with another number of CPUs or amount of RAM, and with a later nixvm.

Uses:

* **Migration**: stop a machine, stream it to another nixvm, carry on there.
* **Failure reports** (apkg-build): snapshot a build as it fails, inspect it
  offline (processes, cwd, command lines, open files, files in `/tmp`), or
  restore it to poke at it.
* **Checkpoints**: save a warmed-up machine once, start many from it.

This document is the design. Round 1 implemented the format, the quiesce
machinery, and a narrow slice of state end to end (x86-64 static guests,
threads, tmpfs/overlay/bind filesystems, pipes); everything else is refused,
by name, until an area below covers it. [§ 9](#9-the-plan-areas-and-ownership)
is the plan for the rest.

## 1. Principles

1. **Guest-visible state only.** A snapshot holds what the guest can observe
   and nothing of how nixvm happened to implement it: architectural registers
   (never a backend's internal state), page contents and protections (never
   frame numbers or page-table layout), descriptors and open file
   descriptions (never table slot numbers), what a blocked system call needs
   to carry on (never the syscall engine's scratch state). That is what makes
   a snapshot universal across backends, hosts and nixvm versions.
2. **Never restore wrongly.** State the snapshot code doesn't cover is refused
   up front, with an error naming it (`can't snapshot this machine: a futex
   wait on shared memory no process maps any more (task 2)`), before a byte
   is written. A
   restore that can't honour something (a CPU feature the guest saw, a host
   directory that changed, a record kind it doesn't know) refuses too, unless
   explicitly forced.
3. **Readable forever.** The format is self-describing CBOR records with
   integer keys in a chunked container; old snapshots are read by new nixvms
   and new snapshots by old ones as far as they can be (§ 4). A fixture
   committed in `tests/fixtures/` must restore in every later version.
4. **Streaming.** Neither side holds the whole snapshot: chunks of at most a
   few hundred KiB are written as the state is walked and applied as read, so
   a snapshot goes straight to a file, a pipe or a socket.

## 2. Quiesce: stopping at a clean point

A snapshot is only ever taken with **no CPU running guest code and every task
at a restartable point**: in user mode between two instructions, with no
system call half-done inside nixvm.

### 2.1 Where the machine stops

nixvm's schedulers already have such points: between two slices every task is
*home* — its vcpu back in the task table, its descriptor table checked in.

* **Not running** (before `Kernel::run`, after it returned, between two
  `Kernel::pump` calls): `Kernel::snapshot(writer, opts)` takes it directly.
* **Running** on the scheduler's thread: another thread calls
  `kernel.snapshot_handle().request(sink, opts, stop)`. That sets a flag the
  schedulers look at between slices:
  * the serial scheduler and the interactive pump take the snapshot at the
    top of their loop (every task is home there);
  * the SMP scheduler stops dispatching, **kicks** every vcpu that is out
    (`Vcpu::kicker`: a signal at the KVM thread, `hv_vcpus_exit` for HVF, a
    flag checked by rsemu between execution budgets), waits for every slice to come home, then takes it;
  * an idle scheduler sleeping toward a guest timer is woken by the request
    (`SnapCtl::idle_wait`), so a request is served within about one
    scheduling quantum (10 ms) of a running guest.
  The caller blocks until the snapshot is written, then the machine carries
  on — or, with `stop`, the run ends with `VcpuError::Stopped` (migration).
* **At PID 1's exit** (`Kernel::snapshot_at_exit`, `Sandbox::snapshot_on_exit`,
  `nixvm run --snapshot-on-exit`): PID 1's `exit`/`exit_group` is held (the
  call "blocks"), the request is taken at the next stop, and the exit then
  goes on. The snapshot therefore holds PID 1 on its way out with everything
  still alive; restored, it exits again with the same status. The same for
  PID 1 about to die of a signal it doesn't handle (the signal is left
  pending and the task off the CPU until it's taken; restored, it takes it
  again), and for a VM-wide time limit (the kill waits for the snapshot).
  `Kernel::snapshot_on_failure` (`--snapshot-on-failure`) takes it only for
  a failure: an exit status other than 0, a signal, a time limit.
  **PID 1 dying of a fault** (`SIGSEGV`, `SIGBUS`, `SIGILL`, `SIGFPE`, or its
  own out-of-memory kill, `SIGKILL`) with no handler for it is held the same
  way: left on the faulting instruction, its registers those of the fault
  (what a core dump holds), off the CPU until the snapshot is taken; then it
  runs the instruction again, faults again and dies. The manifest's
  `fault_addr` and `fault_pc` (keys 19, 20) say where; restored, it faults
  again (`a_fault_that_kills_pid_1_leaves_a_failure_snapshot`,
  `pid_1_killed_for_memory_leaves_a_failure_snapshot`: every backend, serial
  and SMP).
  **Any process failing** is held the same three ways when the embedder asks
  for snapshots of process failures (`Kernel::snapshot_on_process_failure`,
  `--snapshot-on-process-failure`; § 8.2): its exit call blocks, its fatal
  signal stays pending, its fault is left on the faulting instruction —
  where it dies, not where its parent reaps it, because by then nothing of
  it is left to look at. Every other process carries on meanwhile only as
  far as the next stop, and the manifest's `failure` (key 30) says which
  process it was taken for, and why.
* **From outside** the process: the control socket (§ 5).

A request is *new syscalls blocked* by construction: no task runs user code
between the stop and the end of the snapshot.

**Host input never holds a request up** (area **io**): a guest `read` of
its stdin (when that is the host's, not the interactive terminal) is made
by a helper thread (`kernel::hostio`), and with nothing there yet the call
*blocks* (re-traps) like any blocking call, so the scheduler, the other
tasks, a time limit and a snapshot request go on; the helper wakes the
scheduler (`SnapCtl::poke`) when the host answers. It reads at most what the
guest asked for, never ahead (a `while read; do nixvm run …; done` loop
keeps its input), and a source with data ready answers in place (a new read
waits up to 20 ms for it, cut short by a snapshot request), so piped input
costs no scheduler round trip. What it had read and the guest hadn't taken
yet is saved (`MachineImage::stdin_unread`, key 50) and read first after a
restore. Host sockets (egress) were already non-blocking.

**Host output never holds it up either**: a guest write to the host's
stdout or stderr goes into a bounded buffer (`hostio::HostOut`, 64 KiB per
stream, a pipe's worth) and returns; a helper thread hands the buffer to
the host in the order written (stdout and stderr interleaved as written).
A host stream that blocks (a full pipe nobody reads) blocks only its
writers: once the buffer is full a write blocks (re-traps, carrying on
from what was taken, like a pipe write: `io_progress`), or with
`O_NONBLOCK` takes what fits and then gets `EAGAIN`, and `poll` says
`POLLOUT` only while there's room. The run's end waits for the host to
take everything. What the guest wrote and the host hadn't taken when a
snapshot is taken is saved (`MachineImage::out_unwritten`, key 60, and the
streams' `O_NONBLOCK`, key 61) and written first after a restore, to the
restorer's stdout and stderr; a host write already under way counts as the
host's (a run stopped for migration still finishes it, the snapshot
doesn't repeat it), so the two runs' output together is the guest's, each
byte once (`a_blocked_host_stdout_holds_neither_the_machine_nor_its_bytes`,
every backend, serial and SMP). Two snapshots save none of it, the run
handing all of it to the host itself: the one taken as PID 1 exits, which
waits for the host to take it, and one of a process's failure (§ 8.2),
after which the machine goes on
(`a_process_failure_snapshot_leaves_what_was_written_to_the_run_that_goes_on`).
In the browser (no threads) writes are made in place.

### 2.2 Bringing each task to a restartable point

nixvm's kernel models a blocking system call as a *re-trap*: the handler
sets `block`, the guest pc stays on the `syscall` instruction (the hardware
backends remember the trap and re-deliver it), and the call is serviced again
when something might have changed. So a blocked task is already almost
restartable. Quiescing (`Kernel::quiesce_tasks`) finishes the job, per task:

1. **The vcpu** (`Vcpu::quiesce`, implemented per backend): out of the
   backend, at a user-mode instruction boundary, its registers its whole
   state.
   * A trapped call that was never answered (it blocked) is **rewound** —
     pc back on the 2-byte `syscall` (the `svc`: 4 bytes, 2 in Thumb), `rax`
     (`x8`, AArch32 `r7`) still the number — exactly Linux's `-ERESTARTSYS`
     rewind. Re-executing it issues the call again. (KVM: from its `hlt;
     sysretq` trampoline, with the user flags from `r11`; rsemu and HVF clear the pending trap with the PC still on the instruction.)
   * An answered call whose `sysretq` hasn't run (KVM) is completed.
   * A KVM vcpu stopped inside an exception trampoline, or with an event
     being injected, is `Busy`: the request is retried at the next stop.
2. **Pending futex wakeups survive repeated stops.** If a sibling wakes a
   waiter between two snapshots, the wait returns zero the next time it
   runs, even if the word has changed. The syscall number stays intact.
3. **Temporary kernel state is undone**: `sigsuspend`'s temporary mask is put
   back (re-issuing the call installs it again and saves the real one).
4. What re-issuing the call can't know is kept beside the registers, as
   Linux's `restart_block` keeps it — the **restart record**
   (`image::RestartImage`), in guest terms only:
   * `timeout_left_ns`: a timed wait's time left (`nanosleep`, `poll`,
     `epoll_wait`, `futex` with a timeout, `select`…). Restored, the wait
     carries on to the same remaining time — not the full time again, and no
     `EINTR` the guest didn't ask for.
   * `io_progress`: how much of a blocked pipe write was already delivered.
   * `futex`: the word (and bitset) a `FUTEX_WAIT` is parked on — the
     requeue target if it was requeued.
   * `futex_woken` records whether a wake has already selected this task.
     A futex wait that isn't a `FUTEX_WAIT` on a word of the task's own
     address space — a word in shared memory, a wait requeued there or into
     another process, a `futex_waitv` (every word, and the one a wake
     picked), a PI lock wait — is in the task's `FutexStateImage` instead:
     each word as an address in an address space (a shared page is keyed
     again by the frame the restored machine has there), and the task is
     parked on it again before anything runs, so a wake that comes before
     its call is issued again still finds it.
   * `fifo_wait`: a named FIFO's `open` waiting for the other end — the
     FIFO's pipe (which already counts it as an end) and the other end's
     open count it waits to see move; re-issued, the `open` carries on from
     there rather than opening anew.

   Each blocking call either fits this model or is refused until its area
   adds a field (see the checklist, § 6).

The machine is left working: a snapshot taken while running doesn't change
what the guest sees (the test `quiescing_over_and_over_changes_nothing`
quiesces a guest with threads blocked in `read`, a futex, `nanosleep`,
`poll`, an `SA_RESTART` read and a handler-interrupted `nanosleep` over and
over, and checks every call ends as with no snapshot).

### 2.3 Signals and restarts

Rewinding is the same operation Linux does for a signal with no handler, so
signal semantics need nothing new: a signal arriving after the restore
interrupts the re-issued call as it would have the original (`SA_RESTART`
restarts it, otherwise `EINTR` with `nanosleep`'s `rem` from the kept
deadline). Pending and queued signals, masks and handlers are plain task
state.

## 3. Universality

### 3.1 CPU state

Registers are saved in architectural terms (`image::CpuImage`), read and
written only through the `Vcpu` trait's accessors, never a backend's
structures:

* **x86-64**: `rax..r15`, `rip`, user `RFLAGS` (CF PF AF ZF SF TF DF OF NT AC
  ID), `FS.base` and `GS.base` as the CPU has them (a program told of
  FSGSBASE writes them itself: `Vcpu::fs_base`, `Vcpu::gs_base`), segment
  selectors, the standard-format `XSAVE` area cut to the components the
  guest has (x87, SSE, AVX; `XSTATE_BV & 7`, never compacted), the three GDT
  TLS descriptors. A restore loads the selectors, then the two bases, as
  Linux's context switch does. `CpuImage.fs_base` is absent in a snapshot
  from before the bases were the program's: its 64-bit code's `FS.base` is
  the kernel's record (the task's `fs_base`, which a newer snapshot fills
  with the same live value for an older reader) with a null `%fs`. A guest
  told of FSGSBASE restores only where the CPU has it (§ 3.2, `fsgsbase`).
  i386 tasks (compatibility mode) are the same image (§ 3.5).
* **aarch64**: `x0..x30`, `SP_EL0`, `pc`, `PSTATE`'s user bits (NZCV,
  DIT), the `fpsimd_context` payload (FPSR, FPCR, V0–V31), `TPIDR_EL0` (read
  with `Vcpu::tpidr`: the guest writes it itself). `TPIDRRO_EL0` is 0 for a
  64-bit task, as under Linux, and isn't recorded. A task with
  pointer-authentication keys (a Linux program told of `paca`: on rsemu's
  core) has them in `CpuImage.pauth` with the address keys it turned off
  (a tracer's view of them in `PtraceImage.pauth`); absent, as in every
  snapshot from before they were kept, the task runs without. Such a guest
  restores only on a CPU with the same authentication (§ 3.2), and a task
  with keys only on a backend that takes them, forced or not: without them
  it would fail at its first return through a frame it signed.
  (`src/kernel/snapshot/arm.rs`.)
* **AArch32** (a 32-bit ARM task of an aarch64 machine; `CpuImage.arch` =
  `arm`, in the aarch64 fields): `r0..r14`, `r15`, the `CPSR` (flags, Q, GE,
  the IT state of an `IT` block it stopped in, E, T), the `vfp_sigframe`
  payload (D0–D31, FPSCR), `TPIDRURW`; `TPIDRURO` is the task's `set_tls`
  value (`fs_base`). The exclusive monitor isn't saved: quiescing clears it,
  as any return from the kernel does, so a `strex` paired with a `ldrex`
  from before the snapshot fails once and its loop retries. Only a backend
  that runs AArch32 code (rsemu) restores such a task; another refuses it
  by name, and a restore that names no backend picks rsemu.

Restoring creates each vcpu with `Backend::new_vcpu` and sets the registers
through the same accessors, so any backend that implements the trait restores
any snapshot of its architecture.

### 3.2 CPU features

A guest picks code paths from what the CPU says it has (glibc's `ifunc`s read
`CPUID`; arm64 code reads `AT_HWCAP` and the ID registers). The manifest
records **what the guest could find out** (`Backend::guest_cpu`: for KVM the
`CPUID` it passes through, not only what nixvm advertises in `AT_HWCAP`):
for x86-64 the feature words of leaves 1, 7 and `0x8000_0001`, and leaf
`0xD`'s — the `XSAVE` variants of subleaf 1 (`XSAVEOPT`, `XSAVEC`, which
glibc's loader saves registers with, `XGETBV1`, `XSAVES`) and the `XCR0`
state components.
A restore onto a backend lacking any of it is refused (naming the bits) unless
forced. To make machines migratable everywhere, `NIXVM_CPU=baseline` gives a
KVM guest the **baseline CPU model** (`X86Cpuid::BASELINE`: what every nixvm
x86-64 backend runs — x86-64-v3 without RDRAND/RDTSCP, plain `XSAVE`, x87,
SSE and AVX state), the same idea as
QEMU's `-cpu` models for migration pools. For aarch64 the manifest holds
the ID registers the guest reads (`MIDR`, `ID_AA64PFR0/ISAR0/ISAR1/MMFR2`),
compared field by field (the signed `FP`/`AdvSIMD` as signed; the exception
level fields and `MIDR` don't count), and a refusal names the fields
(`ID_AA64ISAR0_EL1.AES = 2 (have 0)`). `NIXVM_CPU=baseline` limits AArch64 guests on
both rsemu and HVF to FP, Advanced SIMD, CRC32 and LSE for migration.
On x86, rsemu reports its own CPUID, including RDRAND, RDTSCP and
XSAVE variants. A KVM destination using the narrower baseline can
therefore refuse a snapshot taken on rsemu.

Private anonymous zero pages left out of the snapshot share read-only
backing when a CPU first reads them. The first store gets a private page.

### 3.3 The vDSO and the vvar page

The 64-bit vDSO lives in nixvm's control block, not in guest memory, and the
guest holds pointers into it (glibc resolves `__vdso_clock_gettime` once). So
each address space's image (`SpaceImage::vdso`, one page) is in the snapshot,
and a restore whose own vDSO differs maps the carried image for the restored
processes in place of its own (`GuestMemory::carry_vdso`): their children
keep it across `fork`, and a program `execve`d after the restore gets the
current one. Only the vvar page's layout (`vdso::vvar`) must stay stable
across nixvm versions for this. An older snapshot without the images restores
only where the manifest's `vdso_digest` matches. The i386 vDSO32 is an
ordinary page of its process, saved with its memory (§ 3.5).

The vvar page (clock calibration) is never saved: the restoring backend
calibrates it afresh (KVM, HVF: their counters; interpreters: zero, so the
vDSO falls back to the system call), with the restored machine's monotonic
offset (§ 3.4) in its `base_mono_ns`.

The vDSO counts the CPU's counter at its nominal rate from that
calibration, while the kernel's clock — the one every wait is timed on — is
the host's, which NTP runs some parts per million off the counter (42 on
the machine this was measured on). Left alone the two drift apart without
end, and a program timing a 2 s wait with `clock_gettime` saw it end 84 µs
early by its own clock. So the kernel brings the vDSO's clocks up to its
own (`GuestMemory::resync_vdso`: one 8-byte store of each base, forward
only) each time a task comes back from a call that waited, and each time
one asks for the time by system call; the calibration reads the host's
clocks before the counter, so the vDSO's start behind the kernel's by the
time between the two readings rather than ahead. A wait therefore never
reads shorter on the vDSO's clock than the kernel timed it, before or
after a restore. On a host whose clock runs *slower* than the counter the
vDSO's clocks run ahead instead, as they always did: a wait then reads
longer, and bringing them back would make the time go backwards, which a
seqlock in the vvar page (its first field is reserved for one) and a rate
kept up with the host's would avoid.

### 3.4 Clocks

* `CLOCK_REALTIME` (and `TAI`, `gettimeofday`, `time`) is the restoring
  host's: wall time jumps across a restore, like a laptop resumed from
  suspend. `/proc/stat`'s `btime` moves with it (boot time is the wall clock
  less the uptime).
* `CLOCK_MONOTONIC`, `MONOTONIC_RAW`, `MONOTONIC_COARSE`, `BOOTTIME` are the
  machine's clock (`time::GuestClock`): the host's monotonic clock plus an
  offset, 0 for a booted machine. The snapshot records the machine's reading
  (`ClockImage::monotonic_ns`) and a restore sets the offset so the guest's
  clock carries on from it — on any host, including one whose own monotonic
  clock is behind (no refusal, nothing to force). The time a machine spends
  stopped doesn't count, as for a paused VM (so `BOOTTIME` doesn't jump
  either). Every guest-visible reading goes through `Kernel::guest_monotonic`:
  `clock_gettime`, the absolute deadlines (`clock_nanosleep TIMER_ABSTIME`,
  `futex` absolute timeouts, `timerfd_settime TFD_TIMER_ABSTIME`,
  `timer_settime TIMER_ABSTIME`), `times`, `sysinfo`'s and `/proc/uptime`'s
  uptime, and the vvar page's `base_mono_ns` on every backend. Time-namespace
  offsets apply on top (time namespaces themselves are area **namespaces**).
* Timed waits and timers are kept inside the kernel as deadlines and saved as
  time *left* (§ 2.2), re-armed relative to the restore.
  With the monotonic offset in place this is the same instant on the guest's
  clock: a POSIX timer, `ITIMER_REAL` or `restart_syscall` sleep with `L` ns
  left when the clock read `M` fires when the restored clock reads `M + L`,
  as it would have without the stop — so `CLOCK_MONOTONIC`/`BOOTTIME`
  timers (absolute or relative) need nothing more. `M` and every `L` are
  as of **one instant** (`HostInstant` in `src/kernel/snapshot.rs`): the
  host's two clocks are read once, back to back, when the machine has
  stopped, and once when a restore has read all its state, and each area
  counts from that reading (`Kernel::snapshot_wall_ns`) instead of the
  clock. Read where each was used, the time the host took between two
  readings — walking the tasks, planning the pages, loading the machine —
  was the machine's clock's and no wait's: every restored wait ran longer
  by it, 4 ms on an idle host and 30 ms on a busy one. What is left
  between the two readings of one instant falls on the side that makes a
  wait longer, never shorter. A restored machine's clock and its timers
  both run from the restore, not from its first `resume`: an embedder that
  keeps a restored machine for later finds the time in between gone by for
  it, consistently. A timer armed with
  `TIMER_ABSTIME` on a wall clock (`CLOCK_REALTIME`, `_ALARM`, `CLOCK_TAI`;
  a timerfd's `TFD_TIMER_ABSTIME` on `CLOCK_REALTIME`) keeps its wall time
  instead (`PtimerImage::wall_ns`, `TimerFdImage::wall_ns`), as Linux keeps
  it on the wall clock's base: restored, it fires at that time, at once if
  it passed while the machine was stopped. A timerfd with
  `TFD_TIMER_CANCEL_ON_SET` is cancelled by a restore (a jump of the wall
  clock, as a resume from suspend is: `timerfd_resume`): it reads
  `ECANCELED` until set again
  (`wall_clock_timers_fire_at_their_wall_time_after_a_restore`). A relative
  `CLOCK_REALTIME` timer is a monotonic one on Linux too.
  CPU-clock timers keep their expiry on their clock, whose time is saved.
* CPU-time clocks (`CLOCK_PROCESS_CPUTIME_ID`, `CLOCK_THREAD_CPUTIME_ID`,
  `clock_getcpuclockid` ids, `times`) read the per-task and per-group counters
  (`cpu_ns`, the group's in its limits set), which are saved.
* Tests: `clocks_carry_on_across_a_snapshot` (absolute `CLOCK_MONOTONIC`
  sleep, relative sleep, `ITIMER_REAL`, vDSO against syscall,
  `/proc/uptime`, `sysinfo`, CPU clocks; restored after 3 s, every backend to
  every backend, serial and SMP), `a_snapshot_from_a_host_up_for_longer_restores`
  (the snapshot's clock a month ahead of this host's, via
  `Kernel::advance_monotonic_for_test`), `clocks_carry_on_in_another_process`.

### 3.5 i386 tasks (x86-64 compatibility mode)

A 32-bit x86 process is an x86-64 task in compatibility mode, so its state
is the x86-64 `CpuImage` (the 32-bit registers are the low halves; `cs` is
`__USER32_CS`, `0x23`, or an LDT code segment) plus its address space's:

* **Segments**: the three GDT TLS descriptors (`set_thread_area`, per
  thread) and the LDT (`modify_ldt`, `SpaceImage::ldt`, per process) are
  restored before the selectors (`Vcpu::load_ldt` hands the LDT to a fresh
  vcpu), then `cs`/`ss` (`set_user_segments`) and `es`, `ds`, `fs`, `gs`
  are loaded, each taking its base from its descriptor.
* **vDSO32**: an ordinary page of the process (carried with its memory, so a
  restored process keeps its image); `SpaceImage::vdso32` says where, and its
  `[vvar]` page under it is mapped to the restoring machine's clock page. Its
  `__kernel_vsyscall` fast entry is made the restoring CPU's
  (`vdso32::repatch_fast_entry`): an AMD CPU has `syscall` in compatibility
  mode and no `sysenter`, an Intel one the other way round, and rsemu uses the Intel convention. A thread stopped between the entry's
  two instructions is put back on the first.
* **System calls** quiesce like 64-bit ones: a blocked `int $0x80` is rewound
  onto it; a fast entry (which every backend turns into the vDSO's `int
  $0x80`, returning to its landing pad) is rewound onto the vDSO's `int
  $0x80`, with the sixth argument read from the user stack into `ebp` (KVM:
  the kernel does it in `quiesce_tasks`) — Linux's `do_fast_syscall_32`
  restart.
* x87/SSE/AVX state is the same `XSAVE` image; 32-bit signal frames are in
  the guest's memory and the kernel keeps nothing of them beside it.

KVM and rsemu both run i386 tasks and
restore each other's (`an_i386_program_restores_on_each_x86_backend`,
`an_i386_program_quiesced_over_and_over_changes_nothing`: threads with GDT
TLS, an LDT segment in `%fs`, x87/SSE across `int $0x80`, a handler asleep
on its signal frame through the fast entry, a futex wait; serial and SMP).
Tested on an AMD host (KVM's fast entry `syscall`); an Intel host's
`sysenter` goes the same way.

*KVM SMP*: two threads of one process taking an exception or an `int $0x80`
at once on two host threads pushed their frames onto the same spot of their
shared kernel-stack page, one overwriting the other's before the host read
it (a restored i386 program, its threads all re-issuing their `int $0x80`,
crashed nearly every time; a restored 64-bit one whose threads page-fault
at once crashed every time). Every KVM vcpu now runs with the TSS of its
host thread's CPU slot (`ctrl::CPU_SLOTS`), whose `RSP0` is that slot's own
kernel stack, as Linux has a TSS and a stack per CPU; nothing of it is
guest state, and a restoring machine's host threads take their slots on
their first run (`threads_restored_on_several_kvm_cpus_trap_at_once`).

## 4. The format

```text
file   = MAGIC version flags chunk* end-chunk
MAGIC  = "\x89NIXVM-SNAPSHOT\n"            (16 bytes; catches text-mode mangling)
version, flags = u32 LE each               (container framing; flags must be 0)
chunk  = header payload
header = kind u32 | flags u16 (bit 0 critical) | codec u8 (0 stored, 1 LZ4 block, 2 zstd frame)
         | 0 u8 | raw_len u32 | stored_len u32 | crc32(raw payload) u32
         | crc32(first 20 header bytes) u32                       (24 bytes)
```

Chunk kinds (`snapshot::container::kind`), each payload one CBOR record:

| kind | record | what |
|---|---|---|
| 1 `MANIFEST` | `Manifest` | first; what the snapshot is of, readable without restoring (`snapshot info`) |
| 2 `MACHINE` | `MachineImage` | tasks, address-space layouts, descriptor tables, open file descriptions, pipes, mounts, … |
| 4 `FS_TREE` | `FsTree` | one filesystem: its kind, and an in-memory one's nodes (may span chunks) |
| 5 `FILE_DATA` | `FileData` | ≤ 64 pages of one file, after its tree |
| 6 `TASK_STATE` | `TaskStateImage` | after the machine state, only when some task has any: timers, prctl, seccomp (or a seccomp listener exists at all), ptrace, debug registers, a futex wait the restart record can't hold (and present whenever a task has fewer than all capabilities), so an older nixvm refuses it rather than drop them |
| 40 `NAMESPACES` | `NsImage` | after the task state, only when the machine has namespaces beyond the initial ones, a mount table that isn't one plain list, or cgroups: each task's namespaces, the PID/user/time/UTS namespaces' state, every mount namespace's mounts, the cgroup hierarchy |
| 41 `HANDOFF` | `HandoffImage` | critical, only during a same-host update. Records pause state, CPU and wall time consumed and disk quota usage. Requires a digest and a separate channel for descriptors. |
| 42 `FRAME_RUN` | `FrameRun` | critical, immediately after a shared-RAM `HANDOFF`. Maps consecutive private, object or System V pages to physical frame offsets in the supplied descriptor. |
| 43 `FILE_SLOTS` | `FileSlots` | critical, local handoff only. Maps a run of pages from one tmpfs inode to slots in the shared file pool. |
| 50 `GRAPHICS` | `GraphicsImage` | critical when present. Display devices, client and input state. See [graphics snapshots](graphics.md). |
| 51 `SOUND` | `SoundImage` | critical, after `GRAPHICS`, only when the machine has a sound card: its streams, mixer, open files and the sound in transit to and from a frontend. The streams' buffers are memory objects (`MEMORY`). An older nixvm, which would restore the machine without its card, refuses it. |
| 32 `MEMORY` | `MemoryImage` | file mappings, shared memory objects, the shared-memory filesystems (memfds, `/dev/shm`), memory policies; only when there are any |
| 33 `OBJ_PAGES` | `ObjPages` | ≤ 64 pages of a shared-memory object (or a mapped file's pages newer than the file), after `MEMORY` |
| 35 `FILES` | `FilesImage` | fcntl attributes, unlinked-but-open files, locks, memfd seals; only when there are any |
| 3 `PAGES` | `PageRun` | ≤ 64 consecutive private pages of one address space, each content once, zero pages never |
| 34 `PAGE_REFS` | `PageRefs` | pages whose contents are those of a page written before (a fork's copy-on-write sharing, identical pages): restored sharing its frame copy-on-write |
| 36 `SYSV_SHM_PAGES` | `SysvShmPages` | ≤ 64 non-zero pages of a System V shared-memory segment, after `PAGE_REFS`; only when there are segments |
| 7 `DIGEST` | `DigestImage` | just before `END`, when the manifest says so (`Manifest::digest`, key 21): the SHA-256 of every byte before it; not critical |
| `0x7fffffff` `END` | `End` | last; the chunk count. A stream without it was truncated |

**Records** (`snapshot::rec`, declared with the `record!` macro) are CBOR maps
from small integer keys to values. The rules that make the format forward
and backward compatible:

* A reader **skips keys it doesn't know** (added by a newer writer) and
  **defaults keys that are missing** (an older writer's snapshot). So a new
  field's default must mean "what an older nixvm did".
* A key keeps its meaning and type **forever**; a field whose meaning changes
  gets a new key.
* Each top-level record has `compat` at key 0, bumped only by a change an
  older reader **can't skip safely**; a reader refuses a record with a
  `compat` above what it knows (most changes never bump it).
* A reader skips a chunk kind it doesn't know **unless the chunk is
  critical** — then the snapshot holds state it can't restore, and it
  refuses. New kinds of state go in new critical chunks (or new keys in
  existing records that, missing, mean "none of it").
* Strings name enumerations (`"file"`, `"pipe-r"`, `"running"`) so a reader
  can name what it doesn't know in its error, and `snapshot info` reads
  naturally.

**Integrity**: every chunk's header and payload are CRC-32 checked (a flipped
bit anywhere is caught — see `truncation_and_corruption_are_caught`); chunk
sizes are bounded (64 MiB) before anything is allocated. A snapshot taken
with `SnapshotOptions::digest` (`nixvm snapshot take --digest`) also ends
with a `DIGEST` chunk: the SHA-256 (purecrypto's) of the whole stream before
it, from the magic on. Its manifest says so (`Manifest::digest`), so a
reader knows from the first chunk to hash what it reads; it then refuses a
stream whose digest doesn't match (a payload changed with its CRCs redone)
or is missing, whether it restores it, reads its `info`/report, or
extracts a file. `snapshot info` prints the digest it checked
(`sha256: … (checked)`, `"sha256"` in `--json`), which a recipient can
compare with one sent apart from the snapshot. An older nixvm skips the
chunk (not critical) and restores the snapshot unchecked. A signature can
go in a later chunk the same way.

**Compression**: LZ4 per chunk where it helps (pages compress well; zero
pages are never written at all), by default; or zstd (codec 2,
`Compression::Zstd`, `nixvm snapshot take --zstd`), slower to write and
smaller, for snapshots that are kept (each chunk one frame, decoded on its
own, at most its declared size: a decompression bomb stops there). Readers
refuse codecs they don't know.

**Crates** (pure Rust, `no_std`+alloc, wasm32-clean, no transitive deps):

* **minicbor** for CBOR: small, fast, has `Decoder::skip` for unknown values
  (any shape, definite or indefinite), and its encoder/decoder are explicit
  (no serde), which keeps every key visible in one place. ciborium was the
  alternative: serde-based, heavier, and its derive model hides keys.
* **compcol** (already a dependency, unconditional with `lz4`, `zstd` and
  `checksum`) for the LZ4 block codec, zstd and CRC-32: our own compression
  collection, so nothing new to audit; lz4_flex would have been the external
  choice. Its zstd has both halves in pure Rust (`no_std` + alloc, built for
  wasm32 like the rest), so codec 2 needs no new crate: ruzstd would have
  given only the decoder, and the C zstd isn't an option (wasm32, no C).
* **purecrypto** (already a dependency) for the digest's SHA-256.

**The fixtures** `tests/fixtures/snapshot-v1.nxs` (3 KiB: a libc-free program
asleep, see `tests/guest/snap_tiny.c`) is restored by
`the_v1_fixture_still_restores` on every backend; `snapshot-v2.nxs` (the
same program, zstd chunks, a digest: `make_fixture_v2`) by
`the_v2_fixture_still_restores`, which also checks that it's refused with
its digest removed or a chunk altered. It must keep passing: if a
change breaks it, make the reader read the old form again rather than
regenerate the fixture. New fixtures (v2, …) are added beside it when the
format grows, never replacing it.

## 5. API

Library (`nixvm::kernel`):

```rust
// A machine that isn't running:
kernel.snapshot(&mut writer, &SnapshotOptions::default())?;
// A running one (from any thread); `stop` ends its run after:
kernel.snapshot_handle().request(Box::new(writer), SnapshotOptions::default(), stop)?;
// At PID 1's exit:
kernel.snapshot_at_exit(Box::new(writer), SnapshotOptions::default());
// Restore and run:
let mut r = Kernel::restore(reader, RestoreOptions::default()
    .backend(nixvm::vcpu::interpreter(Arch::X86_64)?)   // or None: the best there is
    .ncpus(4)                                           // or as it was
    .force(false)
    .egress(backend))?;                                 // or None: the one it had, made again
r.kernel.set_stdout(...);                               // stdio, limits: as for a new one
let code = r.kernel.resume()?;
```

Kernel-level controls for a run:

* `SnapshotHandle::stop()` ends a run with no snapshot (it returns
  `VcpuError::Stopped`), `is_running()` says whether a request can be served.
* `Kernel::snapshot_at_exit(sink, opts)`: as PID 1 exits by `exit`/
  `exit_group` **or dies of a signal it doesn't handle**, or before a VM-wide
  time limit's kill (the kill waits for it). `Kernel::snapshot_on_failure`:
  the same, only if the run fails (status ≠ 0, a signal, a time limit).
  The manifest's `reason` says which: `exit 3`, `signal 6`,
  `wall-time limit`, `cpu-time limit`.
* `Kernel::snapshot_on_process_failure(which, limit, open, opts)`: a
  snapshot as any process fails (§ 8.2), each into the writer `open` makes
  for it from its `FailureImage`; `Kernel::process_snapshot_results()` says
  how each went and how many failures were past the limit. Its `reason` is
  `process 7: signal 11` or `process 7: exit 2`.
* `RestoreOptions::loopback_only(true)` drops the snapshot's network unless
  a replacement backend is supplied. An explicit `RestoreOptions::egress`
  replaces the saved policy, including any allowlist. See
  [snapshots and custom backends](network.md#snapshots-and-custom-backends).

Sandbox level (`nixvm::sandbox`):

```rust
let sandbox = Sandbox::builder()/* … */.build();
let ctl = sandbox.controller();                 // Clone + Send: from any thread
std::thread::spawn(move || sandbox.execute());
ctl.wait_running(Duration::from_secs(5));
ctl.snapshot(file)?;                            // it carries on
ctl.snapshot_and_stop(socket)?;                 // migration: its run ends
ctl.resources().set_cpus(4)?;                   // live resize (§ 7)
ctl.stop()?;

// A failure report: nothing written if the run succeeds.
Sandbox::builder().snapshot_on_failure("build.nxs")    // or _to(writer)
    .snapshot_on_process_failure("crash-%p-%e.nxs")     // any process that crashes (§ 8.2)
    /* … */.execute()?;                         // RunOutcome::snapshot, ::process_snapshots

// Carry on a snapshot, in this process or another:
let outcome = Sandbox::restore(reader, RestoreOptions::default().ncpus(2))?
    .stdin(input).stdout(out)                   // stdio, limits, policy, notices
    .snapshot_on_failure("again.nxs")
    .execute()?;                                // or .run() on the host's stdio
```

A machine driven a pump at a time (`nixvm::vm::Vm`, the browser
terminal's engine) is saved to bytes between two pumps and carried on
from them, with no file, thread or clock of the host's assumed:

```rust
let bytes = vm.snapshot()?;                     // or snapshot_to(writer); it goes on
let vm = Vm::restore(&bytes[..], VmRestore::new()
    .root_tar(&tar)?                            // the root it was booted from (boot_squashfs)
    .tunnel(link))?;                            // or none: a link of its own, down
vm.write_stdin(b"...");                         // then pump, as a booted one
```

and in the browser (`src/wasm.rs`):

```js
const bytes = term.save_snapshot();             // Uint8Array: keep it, download it
const term2 = Terminal.restore(bytes, rootfsTarGz);   // or restore_on(bytes, rootfsTarGz, network)
term2.net_up(ipv4, prefix, ipv6, mtu);          // its link is down until then
```

A `Vm`'s snapshot is an ordinary one: `nixvm snapshot info` reads the
browser's, a native `Vm` carries it on and the browser a native one's
(the software CPU restores any backend's; KVM a software CPU's when
forced past the features only that one shows). What a `Vm` leaves out
or refuses:

* **The root image**, when it is a squashfs made in memory from a tar
  (`Vm::boot_squashfs`, `new Terminal(rootfs)`): the snapshot holds what
  the guest wrote over it and names the image by its length and SHA-256
  (§ 6, filesystems); the restore is given the same tar, makes the image
  again and refuses another. A root that is an image's (`Vm::boot_image`,
  `Terminal.from_image`) has no name yet and is refused, naming the mount.
* **The network link.** A restored `Vm`'s transport is not the one it was
  saved on, so nothing of the link is carried on
  (`RestoreOptions::reset_connections`; § 6, network): connections to the
  outside are reset, and the link is the tunnel given, as it is, or a new
  one that is down.
* **A display** (`Vm::attach_display`, `enable_display`) is refused by
  name: the kernel can save one, but a restored `Vm` has no way yet to
  hand the page its frames back. **A GPU** (`attach_webgl2`) is refused
  as everywhere (§ 6, devices). A snapshot holding a display is refused
  by `Vm::restore`.
* **Output a pump already returned** is its caller's, as are the limits,
  policy and notice sink: a restored machine starts with none printed.

`a_vm_session_is_saved_to_bytes_and_carries_on` (KVM and the software
CPU, each to each, and a restored machine saved again),
`an_aarch64_vm_session_is_saved_to_bytes_and_carries_on`,
`a_vm_on_a_squashfs_root_restores_given_the_same_root`,
`a_restored_vm_has_its_outside_connections_reset_and_its_link_down`,
`a_vm_refuses_what_it_cant_save_or_restore`,
`a_vm_with_a_gpu_is_refused_by_name` and, with an Alpine root
(`NIXVM_ALPINE_TAR`), `an_alpine_shell_session_is_saved_to_bytes_and_carries_on`
in `tests/snapshot/vm.rs`; the wasm module itself in node,
`web/scripts/snapshot-check.mjs`, which also crosses a session to a
native nixvm and back (`a_vm_session_crosses_to_and_from_the_browser`).

`Sandbox::run`/`execute` return `Err(Error::Vcpu(VcpuError::Stopped))` for
a run stopped from its controller. `nixvm::snapshot::info(reader)`,
`extract_file(reader, path)`, `report::report(reader)` (processes, threads,
syscalls, exit statuses, memory, mounts, the failure it was taken for;
`Report::to_json`) and `report::ls(reader, dir)` read a snapshot without
restoring it, and `core::write_core(file, &CoreOptions, out)` writes an ELF
core dump of one of its processes (§ 8.3).

CLI:

```text
nixvm run [--snapshot-on-exit FILE] [--snapshot-on-failure FILE]
          [--snapshot-on-process-failure PATTERN [--snapshot-process-failures crashes|signals|exits]
           [--snapshot-process-limit N]]
          [--control SOCKET | --control-fd FD] [--cpus N --max-cpus N] [--mem SIZE --max-mem SIZE] ... -- CMD
nixvm snapshot info [--json] FILE|-             manifest, the process it was taken for and why,
                                                mounts, process tree (state, syscall each waits
                                                in, exit status, cwd, cmdline, fds, memory,
                                                threads)
nixvm snapshot core FILE [--pid N] -o CORE [--json]
                                                an ELF core dump of a process, for gdb (§ 8.3)
nixvm snapshot ls FILE|- GUEST_DIR              a directory of an in-memory fs (tmpfs,
                                                an overlay's upper)
nixvm snapshot extract FILE|- GUEST_PATH [OUT]  a file from an in-memory fs
nixvm snapshot take --control SOCKET [--stop] [--zstd] [--digest] FILE|-
nixvm ctl --control SOCKET status | snapshot-status | pause | resume | stop | set-cpus N | set-memory SIZE
nixvm restore [--interp] [--cpus N] [--mem SIZE] [--force] [--verify] [--allow-host NAME]...
              [--no-network] [--control SOCKET | --control-fd FD] [--snapshot-on-exit FILE]
              [--snapshot-on-failure FILE] [--snapshot-on-process-failure PATTERN ...] FILE|-
```

**The control socket** is available on both `run` and `restore`.
`--control PATH` serves a Unix socket in mode 0600, checks the peer UID
and removes the socket on exit. `--control-fd N` takes an inherited,
connected Unix stream. See [management protocol v1](control.md) for
persistent sessions, event subscriptions, guest terminals, graphics,
network access and disk management. The original one-shot commands use
one line per connection.

Live `exec` sessions keep their guest PIDs, terminal or pipe state and
queued bytes in the snapshot. Host connections close independently. On
the restored VM use `nixvm ctl --control PATH sessions` and then
`nixvm ctl --control PATH attach PID`. Snapshots with live sessions
require machine-state compatibility level 2. Without sessions the writer
continues to use level 1.

| request | answer |
|---|---|
| `snapshot` / `snapshot stop` (then `zstd`, `digest` if wanted) | the snapshot's bytes, then the connection closes (with `stop` the run ends once it's written); or a line `error: …` (a snapshot's first byte, `0x89`, isn't text). A snapshot cut short lacks its end chunk: `snapshot take` checks every chunk as it copies, and removes a file it couldn't finish |
| `status` | `running yes\|no`, `paused yes\|no`, `cpus`, `max-cpus`, `memory`, `max-memory`, `memory-free`, `memory-available`, then `ok` |
| `set-cpus N`, `set-memory SIZE` | `ok` or `error: …` (through `Resources`, § 7) |
| `stop` | `ok` once the run has ended |

**Migration** is a snapshot with `stop` over any byte stream:

```text
nixvm snapshot take --control /run/x.sock --stop - | ssh host nixvm restore -
```

The receiving `nixvm restore -` reads the snapshot from its stdin, and the
guest then reads what follows it there (nothing, through `ssh`: end of
file). The source `nixvm run` exits 0 saying the machine was stopped. Host
TCP connections are reset on the way (§ 6, network); the restore takes
`--allow-host`/`--no-network` for the network it carries on with (else the
one it had, made again), and `--control` to be moved on again.
Embedders using the [pktkit tunnel](network.md#migrating-a-pktkit-tunnel)
can carry live streams across the move by routing the saved lease to the
restored machine.

For a [live update on the same host](control.md#update-a-running-vm),
use `nixvm update --control /run/x.sock`. The two processes transfer
the original host sockets together with the VM state. This also lets the
source resume with those sockets if the receiver rejects the transfer.

Stop-and-copy only. **Pre-copy** (future work): send memory while the
guest runs, then stop it for a short final round of the pages dirtied
meanwhile. It needs dirty-page tracking (write-protect and fault on the
hardware backends — KVM's dirty log, HVF's protections — and a dirty bitmap
in rsemu's store paths), a `PAGES` stream sent in
rounds (the format already lets a later chunk overwrite an earlier page;
a reader applies them in order), and the non-memory state (tasks,
descriptors, filesystems) in the final round only. The memory resize hooks
(`Resources`) and the snapshot's page plan (each content once,
`PAGE_REFS`) are where the rounds would plug in.

## 6. What state exists, and how each kind is saved

Status: **done** (saved and restored, tested), **refused** (snapshot
fails naming it), **todo** (not covered; refused until done). Owner: the
area in § 9.

### Processes and threads (area: core)

| State | How | Status |
|---|---|---|
| pid, tgid, ppid, thread flag, exit signal, `clear_child_tid` | plain | done |
| credentials, groups | plain | done |
| capabilities (effective, permitted, inheritable, bounding, ambient, securebits) | `TaskImage::caps` | done |
| signal handlers (shared tables by identity), mask, pending, queued siginfo (std + RT queues), altstack | `SigHandImage`, task fields | done |
| `sigsuspend` in progress | rewound (§ 2.2) | done |
| rlimits (shared sets by identity), group CPU time (so `RLIMIT_CPU` and the CPU clocks carry on from what was used) | `RLimitsImage` | done |
| `ITIMER_REAL` (`alarm`/`setitimer`) | time left + interval | done |
| POSIX timers (`SIGEV_SIGNAL`/`THREAD_ID`/`NONE`, overruns, an orphaned `THREAD_ID` one), on wall/monotonic clocks | `PtimerImage`: time left (an absolute wall-clock one: its wall time), interval, clock, sigevent | done |
| POSIX timers on CPU clocks, `ITIMER_VIRTUAL/PROF` | expiry on the clock's CPU time (saved too), expirations not signalled yet; itimers per limit set | done |
| pgid, sid, sched policy/priority/nice, affinity | plain; a mask left with no CPU online at the restore may run anywhere (as after a resize) | done |
| comm, exe, cmdline, auxv, `rseq`, robust list, personality, dumpable, pdeathsig, no_new_privs | plain | done |
| run state: running, stopped (+ continued/reported latches), zombie (exit cause) | `RunImage` | done |
| ptrace: tracer, options, `SEIZE`/`INTERRUPT`/`LISTEN` latches, the stop (signal, syscall entry/exit, seccomp, event, group) and how far the call it stopped in got, registers the tracer changed, event message, siginfo, injected signal; a pending single step (armed from a user-mode stop, or from a syscall's entry stop: it traps as the call returns, after a restore too — `an_armed_single_step_traps_after_a_restore`) | `PtraceImage`; run state `traced`; the call is issued again on resume and picks up where it was (as any blocked call) | done |
| x86 debug registers (`DR0`–`DR3`, virtual `DR6`, `DR7`) | `DebugRegsImage`, restored on both KVM and rsemu | done |
| seccomp: strict mode, filters (stacked, inherited, `TSYNC`'d: shared by identity), `actions_logged` | `SeccompImage`, programs verbatim (checked again on restore) | done |
| seccomp user-notification listeners (`NEW_LISTENER` filters): each listener's queue — notifications in flight (the task, its `seccomp_data`, received or not, the answer once given), `ADDFD` requests queued on one (with the descriptor to install, any kind a snapshot holds) and results left to collect, the next id, `NOTIF_SET_FLAGS`, detached or not; the listener descriptors (in a table, in flight on a socket, queued by an `ADDFD`); a task waiting for its supervisor's answer (`WAIT_KILLABLE_RECV` and whether it was received), a call let through by `CONTINUE` that blocked, a supervisor waiting in `ADDFD` | `TaskStateImage::seccomp_listeners` (`SeccompListenerImage`), named by index by `SeccompFilterImage::listener`, `FdImage` kind `seccomp-notify` and `SeccompImage::wait`/`addfd`/`continued`; a waiting task's call is issued again and finds its wait, a supervisor blocked in `NOTIF_RECV` or `poll` just issues its call again | done (`seccomp_user_notification_listeners_restore`, x86-64 on KVM and rsemu and across, aarch64 on rsemu; serial and SMP). Task-state compatibility level 2: older readers refuse a snapshot holding a listener |
| namespaces (pid, user, mount, uts, ipc, net, time, cgroup): each task's (and `pid_for_children`, `time_for_children`), the last id given | `NsImage::tasks`, `next_ns_id` | done |
| open namespace descriptors and namespace bind mounts | `FdImage` kind `namespace` stores the proc name and namespace ID. `FsTree` kind `nsfs` keeps the same pair in key 11. Both pin the original target across PID reuse and `setns`. | done |
| PID namespaces: each task's number in each, the numbers gone tasks had, the next number, init, a dead one | `PidNsImage` | done |
| user namespaces: `uid_map`/`gid_map`, `setgroups`, creator; which user namespace owns each other namespace | `UserNsImage`, `NsImage::owners` | done |
| UTS namespaces (hostname, domain name) | `MachineImage::uts` (the initial one), `NsImage::uts` | done |
| Active cgroup v2 device policies, including those installed by [Docker](docker.md), and open policy descriptors | `CgNodeImage::devices`, `FdImage::device_filter`. The snapshot stores bounded rule lists and a final default verdict. Restore validates each comparison and preserves ancestor restrictions. | done. Attached policies require namespace compatibility level 2. Older readers refuse them. |
| time namespaces' offsets (and whether entered); the vDSO's clocks then off, as `timens_offsets` turns them off | `TimeNsImage` | done |
| chroot | `FsCtxImage::root` | done |
| working directory | `FsCtxImage::cwd`, the path it is at now, held as an open directory after a restore too; one removed with what `stat` says of it (key 4), one mounted over with the name `getcwd` gives (key 5) | done |
| cgroups: the hierarchy, each cgroup's controllers and settings (`pids.max`, `cpu.weight`/`idle`/`max`/`max.burst`, `memory.max/high/low/min/oom.group`, `io.max`/`io.weight`, `cgroup.max.depth/descendants`, `cgroup.freeze`, `cgroup.type`), their counters (`pids.events`, `cpu.stat`, `io.stat`, `memory.events`' OOM counts, CPU time of exited tasks), which task is where, the cgroup namespaces' roots and their `cgroup2` mounts | `CgroupImage` | done; a `cpu.max` period in progress starts afresh, and `memory.current` counts what's charged after the restore (restored pages are the root's) |
| prctl state (timer slack, child subreaper, THP, MCE, IO flusher, MDWE, KSM, TSC), mempolicy, ioprio | `PrctlImage`, plain | done |
| private futex waits and pending wakeups | restart record | done |
| `futex_waitv` waits (private and shared words, the word a wake picked), PI lock waits (`FUTEX_LOCK_PI`/`LOCK_PI2`; the owner and the waiters bit are the lock word, in memory), waits requeued onto another word | `TaskExtraImage::futex` (`FutexStateImage`): the words, parked on again before any task runs | done (`futex_waits_of_every_kind_restore`, x86-64 on KVM and rsemu and across, aarch64 on rsemu; serial and SMP). Task-state compatibility level 2: older readers refuse them |
| nanosleep/poll/epoll/select timeouts | restart record | done |
| CPU-time `clock_nanosleep` | its target on the clock | done |
| `restart_syscall` blocks (a sleep a handler cut short), a stop in signal delivery | time left + the call; plain | done |
| FIFO open waits, SysV semaphore waits | restart record / re-issued (area ipc) | done |
| vfork | nixvm's vfork copies; nothing to do | done |
| registers: x86-64, aarch64, AArch32 (§ 3.1) | `CpuImage` | done (tested on rsemu for AArch64 and ARMv7 and across KVM and rsemu for x86) |
| AArch32 exclusive monitor | cleared at quiesce (§ 3.1) | done |

### Memory (area: memory)

During a [same-host update](control.md#update-a-running-vm), a VM with
descriptor-backed RAM can transfer the pool itself. The receiver maps
the same object at offset zero. Its local address can differ. Handoff
compatibility level 2 includes a pool ID held in the reserved null frame.
The receiver checks the ID, size and frame ownership before takeover.
The stream digest covers the frame map and other serialized state. It
does not hash the shared pool.

Each resident data frame appears once in `FRAME_RUN`. A fork's other
references use `PAGE_REFS` to preserve copy-on-write. The allocator
reserves these offsets before rebuilding page tables. During setup,
the receiver writes to a private overlay and reads unchanged frames
directly from the pool. After the donor authorizes execution, the
receiver applies the changed frames and resumes. Dropping a rejected
receiver discards its overlay. Both processes must trust one another
and keep the backing size fixed.

At compatibility level 3 a managed VM can pass a second anonymous
mapping for ordinary tmpfs and writable in-memory overlay files. Its
descriptor follows the network sockets and precedes any RAM descriptor.
The receiver checks the pool header and identity, then claims each
`FILE_SLOTS` entry once. Hard links refer to the same inode. Holes stay
sparse. Writes during restore stay private until takeover. A file with
any pages outside this pool travels in `FILE_DATA` instead. The pool
reserves 8 GiB of sparse virtual address space on 64-bit hosts.

Ordinary snapshot files remain self-contained with respect to guest
RAM and tmpfs. The table below describes their page encoding.

| State | How | Status |
|---|---|---|
| private anonymous mappings, ELF segments | runs (start, end, prot, file-backed marker) + non-zero resident pages | done |
| heap (brk window), mmap arena allocator | plain | done |
| copy-on-write sharing between processes, identical pages | each content written once (`PAGES`), the rest `PAGE_REFS`, restored shared copy-on-write: a restore takes no more memory than the machine did | done |
| zero pages | never written (read as zero restored) | done |
| `MAP_SHARED|MAP_ANONYMOUS` across fork | its object (`MemObjImage` `anon`) once, every mapping of it by index | done |
| file mappings (`mmap` of a file, private or shared), page cache dirtiness | by the file's path; a private mapping's written pages as its own; a dirty object's pages (`OBJ_PAGES`), newer than the file's; the write-back list | done |
| memfd, POSIX shm (`/dev/shm`) | the shared-memory filesystems' nodes (`ShmFsImage`), each file's contents an object | done |
| futex waits on shared memory (`MAP_SHARED`, a System V segment), a waiter requeued there included | `FutexStateImage`: one place the page is mapped (address space, address), keyed again by the frame there | done. A word on a page no process maps any more (a waiter requeued there, then every mapping gone) is refused by name: nothing could wake it but a process mapping the same file again |
| SysV shm: segments (id, key, permissions, size, `IPC_RMID` pending, `SHM_LOCK`, times, pids), their pages, and every attachment (address space, address, `SHM_RDONLY`, `mprotect`s): restored with one set of frames mapped into each attacher, so sharing stays sharing | `SysvShmImage` (in `SysvImage`), pages in `SYSV_SHM_PAGES` chunks | done (area ipc) |
| mlock/`mlockall(MCL_FUTURE)`, `MADV_DONTFORK/WIPEONFORK`, `mseal`, membarrier registrations, `PROT_NONE` guard pages | `SpaceMemImage`; protections in the runs | done |
| device memory mappings (GPU, NVIDIA) | — | refused (area: devices) |
| guest RAM needed | `Manifest::resident_bytes` (the pages written, each once): a restore into less is refused up front, naming the size | done |
| AArch32 tasks' `[vectors]` (kuser helpers) and `[sigpage]` | pages of the space as they were; `SpaceImage.arm32` / `sigpage` | done |
| LDT, i386 tasks, vDSO32 | `SpaceImage::{ia32, vdso32, ldt}`, the task's `CpuImage` (§ 3.5) | done |
| address-space size/layout (NVIDIA's larger one) | layout recorded | refused unless default |

### Descriptors and files (area: files)

| State | How | Status |
|---|---|---|
| fd table (shared by identity), `FD_CLOEXEC` | `FdTableImage` | done |
| stdio (`stdin/stdout/stderr`) | re-attached to the restorer's stdio | done |
| host stdin nixvm read for the guest that it hadn't taken yet | `MachineImage::stdin_unread` (key 50), read first after the restore | done |
| guest output the host hadn't taken yet (a blocked host stdout/stderr), their `O_NONBLOCK` | `MachineImage::out_unwritten`, `out_nonblock` (keys 60, 61), written first after the restore | done |
| open file descriptions: path, offset, append, access mode (shared by identity across dup/fork) | `OfdImage`, re-pinned open | done |
| directory streams (`getdents` position) | `FdImage` path + pos, which descriptors are one open (key 23) and which `O_PATH` (24) | done. The position is a number the next entry's name gives (`stat::dir_position`), which holds across a restore whatever the directory gained or lost; one saved by an older build, which counted entries, names no place in the listing any more, and such a stream reads its directory again from the start (without `.` and `..`) after a restore |
| status flags | `O_APPEND` and `O_NOATIME` (`OfdImage` key 6) with the description; `O_NONBLOCK` with the pipe/socket/… it's on (a regular file's has no effect and isn't kept by nixvm) | done |
| fcntl owner (`F_SETOWN[_EX]`), `F_SETSIG`, lease, `F_NOTIFY`, write hint | `FdMetaImage` | done |
| unlinked-but-open files (orphans), `O_TMPFILE` | the hidden name (its contents are in its filesystem's tree, as any file's), which of them `linkat` can't give a name and what each was called (`FilesImage` keys 7 and 8), and which one a task runs (`TaskImage` key 46): `/proc/self/exe` leads to it, and can be run again. A machine stopped by its snapshot (`--stop`, an update) leaves such files of a host directory there for the restored one, which deletes them when it ends. A machine that goes on after a snapshot, or ends after one taken on its way out (`--snapshot-on-exit`, `--snapshot-on-failure`), deletes its own: restored after that, a descriptor of one finds no file, and a mapping of one refuses the restore | done |
| record locks, OFD locks (by description), `flock`, memfd seals; a waiter (`F_SETLKW`, `flock`) | `FilesImage` lock tables: a file by its filesystem (its index, `RecLockImage` key 9 and `FlockImage` key 5, and where it's mounted, all an older snapshot has) and inode; the waiter re-issues its call. Those held by an open of a directory are apart (`FilesImage` keys 9 and 10): an older nixvm, where a directory's locks met no other, leaves them out | done |
| inotify | `InotifyImage` (`MachineImage::inotifies`, key 47; `src/kernel/snapshot/inotify.rs`): each instance (shared by identity across `dup`/`fork`/`SCM_RIGHTS`) with its `O_NONBLOCK`, its user, the queue limit it was made with, the last watch descriptor given out and the events not read yet. Each watch by a path that names the watched node in the mount namespace and root of the task that added it — the one it was added by, kept up with renames, or the hidden name of a file unlinked while open — looked up again on restore; by mount and inode number when no path names it any more. Also the names files unlinked while open had (`inotify_unlinked`, key 45) and the `/proc/sys/fs/inotify` limits when changed (`inotify_limits`, key 46). Watches on host directories ask the host for its changes again. A descriptor of the stub older versions had restores as that stub (`EventFdImage::inotify`) | done; a watch on a filesystem no longer mounted fails the snapshot, one whose path names nothing at the restore fails the restore, each by name |

### Filesystems (area: filesystems)

| Kind | How | Status |
|---|---|---|
| tmpfs (incl. `/tmp`, an overlay's upper) | every node (inode numbers kept, hard links, xattrs, modes, owners), file pages; its access, modification and status-change times to the nanosecond, its birth time and its inode flags (an overlay's copy of a device node of its lower layer with its number, key 18, which an older nixvm refuses by its kind) (`FsNode` keys 12–17: the nanoseconds, `ctime`, `btime`, `flags`, and the Darwin flags `chflags` kept). A snapshot from before those keys restores with what it has: whole seconds, the modification time as the status-change time, no birth time (`statx` then reports none for that file), no flags | done |
| overlay (tmpfs upper over a read-only host directory) | upper in full, lower by reference | done |
| bind (host directory, `Passthrough`) | by path + identity (device, inode) checked on restore, `force` to override. Its files' times and flags are the host's, before and after | done |
| bind with protected paths (`Passthrough::protect`) | kind `bind-protected`: as a bind, with the protected paths (`FsTree::protected`), protected again on restore; an older nixvm, which would leave them writable, refuses the kind by name (`protected_binds_unchanging_binds_and_added_device_nodes_restore`) | done. Under an overlay (as its lower or a persistent upper): refused, naming the overlay |
| bind declared unchanging (`Passthrough::unchanging`) | as a plain bind: the declaration is a function, which a snapshot can't hold, and only lets nixvm remember what it read. The restored mapping shows the same files (they never changed, as the embedder vouched) and reads them from the host again | done (the embedder's optimisation isn't carried over) |
| proc, sysfs, devtmpfs, cgroup2 | made afresh (sized to the new CPU count); `/dev/shm`'s contents are area memory's (`MemoryImage::shm_fs`) | done |
| devtmpfs with added device nodes (`DevFs::with_char_device`, `with_dir`) | kind `devtmpfs-nodes`: made afresh with the nodes (`FsTree::dev_nodes`: path, inode, device number), which an older nixvm refuses by name rather than make the devtmpfs without them | done (the NVIDIA nodes come with the NVIDIA devices, refused while attached) |
| squashfs images (`FsToolMount::open_squashfs`), alone or under an overlay | `FsSourceImage` `image`: path, size, modification time and the SHA-256 of its length, first and last 64 KiB (taken as it's opened); with `SnapshotOptions::image_digests` the SHA-256 of all of it too, which `RestoreOptions::verify` (`nixvm restore --verify`) checks, reading it whole. A file that isn't there or changed is refused, unless forced | done |
| an image held in memory that nothing outside names: a squashfs made from a tar (`FsToolMount::from_tar(..)?.by_content()`; `Vm::boot_squashfs`, the browser's root), alone or under an overlay | `FsSourceImage` `memory-image`: its format, its length and the SHA-256 of its bytes, taken as it's made; none of it is in the snapshot. The restore is given the image again (`RestoreOptions::image`, `VmRestore::root_tar`) and takes, of those given, the one that matches; without one, or with another (unless forced), it refuses naming it. The image is the packer's output, so a nixvm that packs the same tar differently refuses it rather than show the guest other inode numbers. An older nixvm refuses the kind by name. One whose maker doesn't say what it is (`from_tar` alone) is refused when the snapshot is taken (`a_vm_on_a_squashfs_root_restores_given_the_same_root`) | done |
| OCI image roots (`SandboxBuilder::image`, `oci::Image::root_fs`) | `oci`: the platform manifest's digest and the name it was pulled by (or the local layout or archive's path); restored on the root the image cache keeps under that digest (`<cache>/images/roots/<digest>.sqfs`, each part checked as it is read), which is made there first if it is gone — from the local layout or archive, if it is still that image, or by pulling `registry/repository@digest` (the blob cache answers what it has: no network for an image pulled before) — and, where the cache can't be used, in memory from the same, checking the digest; an image whose digest isn't known (an in-memory root of nobody's) is refused | done |
| AzusaOS packages (`/pkg/main`: nixvm's `ApkgFs`, or the host's `/pkg/main`) | `apkg`: the index's cache directory, platform, channel, repository and version stamp, whether it was the host's mount, and every top-level name the guest looked up with the package (full name) it resolved to. Restored on the host's mount when it was, the host has it, `NIXVM_HOST_PKG` doesn't say no and every name still leads where it did; else on nixvm's own, from the index, each name held to its package (`ApkgFs::pin`) whatever the index says now; a package the index doesn't have is refused, unless forced. Inode numbers of packages may differ in another process (apkg hands them out as packages are first looked up) | done |
| urlfs | `urlfs`: each file's URL, size, `ETag`, `Last-Modified` (and a file read whole: its SHA-256); opened again on restore (`RestoreOptions::url_client` for the client) and refused, naming the URL, if any of them changed or nothing tells versions apart, unless forced | done |
| [ext4 on qcow2](qcow2.md) as a mount, root or overlay upper | The VM continues on a new child. A `qcow2` tree records the frozen image and its backing chain by reference with the same checks as squashfs. Every restore creates a separate writable child with the original growth cap. Use `snapshot take --image-digests` for full-file verification at restore. | done |
| persistent overlay (`Overlay::persistent`: upper on a host directory) | `persistent-overlay`: the upper directory by path and identity (as a bind), the lower by reference (or empty); its lock taken again | done |
| mount namespaces, guest mounts, bind mounts, mount flags (`MS_RDONLY`, locked), propagation (shared, slave, unbindable), `pivot_root`, detached mounts still referenced | `NsImage::mounts`: every mount of every namespace (namespace, point, filesystem by index, source subdirectory, flags, peer group, master); a filesystem mounted several times is written once | done |
| the host side changed under a bind | policy: refuse by default; `force` restores on whatever is there now | done (identity: device, inode) |

What a restore needs from outside the snapshot — host directories, image
files, images, packages, URLs — is listed in the manifest
(`Manifest::needs`, `nixvm snapshot info`'s `needs` and the JSON's), so a
restore on another host can be prepared; a restore that can't have one
names every one missing or changed, not only the first:

```text
can't restore this snapshot here: it needs what this host doesn't have as it was: the squashfs
image file /srv/root.sqfs (52465664 bytes) changed: its modification time differs (restore with
force to use it as it is); the URL https://example.com/in.mp4 changed: its ETag is "b" (was "a")
```

### IPC and events (area: ipc)

| State | How | Status |
|---|---|---|
| pipes (buffer, capacity, nonblock, reader/writer counts) | `PipeImage` | done |
| named FIFOs: the pipe (by its node, as mount point + inode), each `open` of it (nonblock, `O_RDWR`, shared by `dup`s), open counts | `PipeImage::fifo`, `FifoOpenImage` | done |
| a FIFO `open` waiting for its other end | restart record (`FifoWaitImage`): the pipe and the count it waits to see move | done |
| `AF_UNIX` sockets: stream, dgram, seqpacket (message boundaries), `socketpair`s, path and abstract names (path keys re-made from the path on restore, or from the node where the path the socket was bound by names another by now: `UnixKeyImage` key 3), autobind counter, listeners with pending connections, queued data, `SCM_RIGHTS` in flight (as descriptor images, so they reference the same open file descriptions, pipes, sockets…), `SCM_CREDENTIALS` / `SO_PASSCRED`, peer credentials, shutdown state, socket options, `SO_PASSRIGHTS` | the socket table (`NetImage`, area network's), with `AF_UNIX` keys 20-29: in-flight descriptors, names, credentials linked to the restored processes |  done |
| eventfd (count, semaphore mode), timerfd (clock, time left re-armed relative to the restore, interval, unread expirations), signalfd (mask), pidfd (pid, exited), epoll (interest lists: events, data, `EPOLLET` level, `EPOLLONESHOT` disarmed, nested epolls — readable while their ready list isn't empty, as on Linux; loops and chains past `EP_MAX_NESTS` refused with `ELOOP`) | `EventFdImage`, `TimerFdImage`, … | done (epoll's ready order is the socket event clock, kept) |
| ptys: every slot (`/dev/pts/N` unchanged), termios, window size, lock, input / canonical line / output buffers, open counts, nonblock, foreground group, the session it is the controlling terminal of; the console's termios and size (`/dev/tty`) | `PtysImage` | done |
| control connection's live `exec` sessions, including queued input and output | `SessionImage` | restored detached and available for reattachment |
| POSIX message queues (at their slots: name, messages by priority, attributes, `mq_notify`, owner, `RLIMIT_MSGQUEUE` charge) | `MqueueImage` | done |
| SysV message queues and semaphore sets (ids, keys, permissions, times, last pids), `SEM_UNDO` adjustments, id counter; a task blocked in `semop` | `SysvImage`; the blocked `semop` is re-issued; each object's IPC namespace (`SysvPermImage::ns`) | done |

### Network (area: network)

A **same-host update** can keep native TCP streams and UDP sockets open.
The stopped sender passes one descriptor per TCP stream and one per open
UDP address family over the local update channel. These refer to the same
host sockets, so the peer, source ports, half-closes, socket options and
kernel queues survive the process change. While the receiver prepares,
neither process reads or writes them. If the update fails, the sender can
resume with its original sockets. Peers can still time out while the VM
is stopped.

For this transfer only, `HostSockImage` key 7 and `DgramImage` key 9 carry
endpoint identities and the DNS, TLS and HTTP filter state, including
pending answers and partial requests. TCP key 8 marks a connection already
reset before the update. The receiver checks descriptor count, endpoints
and the saved egress policy before resuming. A native connect still on a
helper thread, a lingering close, a custom backend or a socket without
transferable state causes the update to fail. A pktkit tunnel uses its
usual saved state.

Ordinary snapshot files carry no host descriptors. Their restore behavior
is listed below.

| State | How | Status |
|---|---|---|
| in-VM `AF_INET`/`AF_INET6` sockets: bound/idle, listening (backlog with the connections not yet accepted), connections inside the machine (what's queued each way, half-closes, per-end `O_NONBLOCK`, addresses, IPv4-mapped views, a pending nonblocking connect), UDP (queued datagrams with their sources, connected peer, multicast groups), ping/raw ICMP, socket options (`SO_REUSEADDR/PORT`, `TCP_NODELAY`, buffers, timeouts, linger, keepalive, `SO_ERROR`, every other option stored), the port tables and `SO_REUSEPORT` rotation | `NetImage` (`MachineImage::net`), slots keep their numbers; descriptors are `FdImage` kind `socket` (slot, end) | done |
| `AF_NETLINK` sockets (replies not read yet), `lo` up/down per namespace | `NetImage` | done |
| [Live link configuration](network.md) | `NetImage` key 10 stores the MTU and CIDR addresses. Without an override the restored backend supplies its default link. The resolver file travels with the guest filesystem. | done |
| [pktkit tunnel](network.md#migrating-a-pktkit-tunnel) | `NetImage` key 11 holds the link and outbound packets. `HostSockImage` key 6 holds each TCP checkpoint, buffered bytes and filter state. `DgramImage` key 8 tracks UDP endpoints and pending DNS. The embedder resumes packet delivery on the same lease. | done |
| a pktkit tunnel restored where its transport isn't the one it was saved on (`RestoreOptions::reset_connections`; `Vm::restore`, the browser's `Terminal.restore`) | nothing of the link is carried on: the saved lease and the packets waiting on it are dropped, and the tunnel is the one given, as it is, or a new one that is down (connects fail with `ENETUNREACH` until `Tunnel::up`). Each TCP connection over it comes back **reset**, as a host-backed one below: what the guest had been shown of its unread data (peeked, or found by a readiness check) reads first, then `ECONNRESET`; what the link's TCP stack still held is lost with the connection, and the peer is told nothing. UDP sockets keep their guest address and carry on over the new link. `a_restored_vm_has_its_outside_connections_reset_and_its_link_down` | done |
| a timed socket call (`SO_RCVTIMEO`/`SO_SNDTIMEO`) | restart record (time left; `socket_timeouts_keep_their_time_left_across_a_snapshot`: 2 s by the program's own clock, never less, and the vDSO's clock in step with the kernel's after it) | done |
| host-backed TCP connections (egress) | can't move with the machine: what had arrived and the guest hadn't read is pulled off the host connection when the snapshot is taken and reads first; then **reset**, as Linux shows a connection its peer reset: `poll` says `POLLIN|POLLOUT|POLLERR|POLLHUP`, `SO_ERROR` is `ECONNRESET`, and the next read or send fails with `ECONNRESET`, which reports the error (as `sock_error` does: `SO_ERROR` reads 0 after, `poll` drops `POLLERR`); then reads see end of file and sends fail with `EPIPE` (`SIGPIPE`); one still connecting fails its `connect` | done |
| UDP / ICMP sockets with a host socket | a new host socket is opened on restore (its **host** port is not the old one; the guest's own address and port are kept); datagrams waiting on the host socket are moved into the guest's queue when the snapshot is taken, ones still in flight are lost (UDP allows it) | done |
| listening sockets bound on the host ([published ports](publish.md), `nixvm run -p`) | not recorded: a snapshot of a machine with published ports is **refused**, naming them (`Net::snapshot_blocker`), and so is a live update, whose successor would have to be handed the sockets. To do: record the ports, re-bind on restore and refuse (forceable) if the host port is taken; pass the sockets to the successor | refused (`a_snapshot_is_refused_with_published_ports_and_resets_a_connection_without`, `a_snapshot_and_a_live_update_are_refused_by_name_with_published_ports` in `tests/publish.rs`) |
| connections from outside (`kernel::Ingress`, with nothing published) | as host-backed TCP connections: what the guest hadn't read reads first, then **reset**; the listener they came in on is restored, and `RestoredSandbox::ingress` leads to it | done (the same tests) |
| the egress backend, allowlist and remembered addresses with remaining TTL | `EgressImage` stores `Egress::save_state`. A default restore recreates host and pktkit backends through `egress::from_state`. An explicit `RestoreOptions::egress` replacement receives the saved state through `Egress::load_state`, without the remembered addresses: its policy is the restorer's, and a snapshot is untrusted. Other custom backends need a replacement or an offline restore. | done |
| `AF_UNIX` sockets | in the same table (area ipc; see IPC above) | done |
| sockets in another network namespace | `SockImage::netns`, `lo` per namespace; the tasks' network namespaces (area namespaces) | done |

### Devices (area: devices)

| State | Status |
|---|---|
| NVIDIA passthrough, GPU (virgl), Xwayland integration | refused while attached |
| KMS display, evdev input devices, virtual consoles (`SandboxBuilder::kms`), their descriptors and software-backed dma-bufs | [saved](graphics.md) in `GRAPHICS` and memory objects, including modes, planes, pending flips, input and event queues |
| Built-in Wayland software display (`SandboxBuilder::display`) | [saved](graphics.md) in `GRAPHICS`, including connected clients, committed pixels and pending input. The record must fit in 64 MiB. Active clipboard pipe transfers prevent capture. |
| sound card (`SandboxBuilder::sound`): `/dev/snd` descriptors, stream state and buffers, mixer, timers | done: the `SOUND` chunk (`SoundImage`). Each stream's owner, state, hardware and software parameters and pointers; its buffer is a memory object, so a task's mapping of it and the card still share it; a running stream's clock and the timestamps are kept as the guest's `CLOCK_MONOTONIC` has them, so it plays on from where it was and time spent stored doesn't play; the mixer's values; what played and no frontend took yet, and what one sent to record. The open files of the control, PCM and timer devices (`snd-ctl`, `snd-pcm`, `snd-timer` descriptors, shared ones staying one): event subscription and unread events, the timer's stream, period count and unread ticks. A call blocked on one (a transfer, a drain, a read, `poll`) is re-issued. The restored machine gets a new card (`RestoredSandbox::sound`; a restored console carries its sound). A stream whose descriptor is in no descriptor table or socket queue is refused by name. `a_sound_card_in_use_restores`, `an_aarch64_sound_card_in_use_restores`; `a_playing_sandbox_is_snapshotted_and_restored` in tests/sound.rs |
| `/dev/null`, `/dev/zero`, `/dev/urandom`, … | done (made afresh) |
| interactive terminal (the browser's: `Kernel::set_interactive`, `feed_stdin`, `pump`): buffered input, size and modes | done. What was typed and not read is the machine's unread standard input (`MachineImage::stdin_unread`, with `stdin_closed`): read first after a restore, whichever way the restored machine is given its input — a terminal again (`set_interactive`, then `Kernel::boot_restored` and `pump`) or a host stdin (`resume`), which is also how an older nixvm reads such a snapshot. A read waiting on the terminal is made again; the terminal's size and modes are the console's, saved with the ptys (`PtysImage::console`). Taken between two pumps (`Kernel::snapshot`): `an_interactive_terminal_restores_with_its_typed_input` (KVM, rsemu) and its aarch64 twin. `Vm::snapshot`/`Vm::restore` and the browser's `Terminal.save_snapshot`/`Terminal.restore` are this (§ 5) |

### Machine (area: core)

| State | Status |
|---|---|
| next pid, pid wrap | done |
| CPU count, RAM size | recorded; changed at restore (§ 7) |
| limits (memory, disk, tasks, time ceilings), syscall policy, notice sink | the embedder's, re-supplied at restore |
| CPU/wall time used against limits | done (`MachineImage::time_used`: carried as consumed, against the limits the restorer sets) |

## 7. Changing CPUs and memory

Both go through `nixvm::Resources` (`src/resources.rs`): `set_cpus(n)` and
`set_memory(bytes)`, from any thread, on a running machine or before it
boots. As on Linux, the most CPUs (`possible`/`present`) and the RAM the pool
is reserved for are fixed at boot (`SandboxBuilder::max_cpus`,
`max_mem_bytes`; by default what it boots with, so a one-CPU machine keeps
the serial scheduler); within them:

* CPUs: `cpu/online`, `cpuN/online`, `/proc/cpuinfo`, `/proc/stat`,
  `sched_getaffinity` (so `_SC_NPROCESSORS_ONLN`) follow the online count;
  the SMP scheduler starts a CPU's worker the first time it's online and
  kicks the tasks on CPUs taken offline back to the run queue; an affinity
  mask left with no CPU online becomes all CPUs.
* Memory: growing hands out frames of the reservation (host address space
  until used; KVM maps it once). Shrinking takes free frames only, dropping
  the page cache first, and gives their host memory back; if the guest uses
  more than the new size it is refused (`ResizeError::MemoryInUse`) and
  nothing changes — no task is killed for a resize. `/proc/meminfo`,
  `sysinfo` and `node0/meminfo` report the real size and use.

**Against a snapshot**: a snapshot holds off resizes while it's taken
(`Resources::hold`), so it never sees half of one; a resize asked for
meanwhile is made once it's done.

**At restore**: the manifest saves `ncpus`, `max_cpus`, `memory` and
`max_memory` (keys 5, 14–16; an older snapshot without the new keys
restores as before: `max_cpus` = `ncpus`, RAM = its pool size).
`RestoreOptions::ncpus`/`mem_bytes` (`nixvm restore --cpus N --mem SIZE`)
replace the online count and RAM; the maximum is what the snapshot had room
for, or the new value if larger. The restored kernel's
`Kernel::resources()` resizes it further while it runs. The snapshot's
resident pages must fit the RAM asked for: the manifest says how much they
take (`resident_bytes`, key 17), and a restore with less is refused up front
naming what it needs.

## 8. Failure reports (apkg-build)

### 8.1 When the run fails

`SandboxBuilder::snapshot_on_failure(path)` (CLI `--snapshot-on-failure`)
snapshots the machine when the run fails — PID 1 exits with a status other
than 0, dies of a signal it doesn't handle, or a wall/CPU time limit ends
the run — before anything is torn down: every process still alive, their
memory, cwd, command lines and open files, and the in-memory filesystems
(the build tree on an overlay's upper, `/tmp`). A run that succeeds writes
nothing (no file is made). `snapshot_on_exit` takes it in every case.

The recipe for a build service:

```rust
let outcome = Sandbox::builder()
    .root_dir(&root)                       // the build root (an overlay over it)
    .shell("cd /build && ./configure && make")
    .wall_time(Duration::from_secs(3600))
    .snapshot_on_failure(&report_path)     // only failures leave one
    .snapshot_on_process_failure(dir.join("crash-%n-%e-%s.nxs"))   // § 8.2
    .stdout(log.writer()).stderr(log.writer())
    .execute()?;
if !outcome.success() {
    // outcome.snapshot: Some(Ok(())) once written, Some(Err(why)) if the
    // machine held state snapshots don't cover yet.
    upload(&report_path);
}
for crash in &outcome.process_snapshots {  // a compiler that segfaulted, a test that aborted
    upload(&crash.path);                   // crash.failure: which process, and why
}
```

Then, offline, on any host:

```text
nixvm snapshot info build.nxs            # why (exit 2, signal 11, wall-time limit), which process
                                         # failed and how, the process tree: each one's state and
                                         # the syscall it waits in, exit status, cmdline, cwd, fds,
                                         # memory; mounts
nixvm snapshot info --json build.nxs     # the same for tools ("failure": {pid, tid, comm, exe,
                                         # kind, exit_code, signal, signal_name, si_code,
                                         # fault_addr, fault_pc, seq, summary}, or null)
nixvm snapshot ls build.nxs /build/src   # what the build left in a directory
nixvm snapshot extract build.nxs /build/config.log -
nixvm snapshot core build.nxs -o core    # the failed process as a core dump, for gdb (§ 8.3)
nixvm restore build.nxs                  # PID 1 exits again (or takes its signal again)
```

PID 1 dying of a fault (`SIGSEGV`, `SIGBUS`, `SIGILL`, `SIGFPE`, its own
out-of-memory kill) is snapshotted on the faulting instruction. `snapshot
info` prints the failure in one line —
`failed:  PID 1 (cc1) killed by signal 11 (SIGSEGV) at 0x401136, address 0x10`
— from the manifest's `failure` record (`FailureImage`: the process and
thread, its command and executable, `exit`/`signal`/`fault`/`oom`, the
status or signal, `si_code`, the faulting address and pc); a snapshot from
before that record says the same of PID 1 from its `reason`, `exit_code`
and `fault_addr`/`fault_pc`.

### 8.2 When any process fails

A build's failure is rarely PID 1's: `make` exits 2 because a compiler it
ran died three levels down, and by the time PID 1 fails that compiler is
long gone. `SandboxBuilder::snapshot_on_process_failure(pattern)` (CLI
`--snapshot-on-process-failure PATTERN`, on `nixvm restore` and
`RestoredSandbox` too) snapshots the whole machine **as any process
fails**, with the process still there:

* **Where it is taken.** At the death, not at the parent's `wait`: once a
  process is a zombie its memory and threads are gone, and the point is to
  look at them. The dying process is held the way PID 1 is (§ 2.1) — its
  `exit`/`exit_group` blocks, its fatal signal stays pending, a fault stays
  on the faulting instruction with the registers of the fault — the
  machine is quiesced, the snapshot written, and the process then goes on
  to die exactly as it was going to. Its parent sees the same status as
  without, only later; the run's output and exit status don't change. A
  thread's `exit` counts only when it is the last thread (the process's
  exit); one snapshot is taken per process.

  Three deaths have no such place of their own, and are held like this:
  * **A breakpoint instruction with no debugger and no handler** (x86
    `int3`, `int $3` and `int1`; arm64 `brk`; `SIGTRAP`) is held as a
    fault: on the instruction, to run it and die of it again, there and
    restored. arm64 leaves the pc on a `brk`, so that is the state Linux's
    own core dump has. x86 leaves it *past* the `int3`: the snapshot has it
    put back on the instruction — one or two bytes before where Linux's
    core has it — because a process left past its breakpoint would, when
    the snapshot is restored, run on as if it had never trapped. The
    failure record's `pc` is the instruction's address; a core made from
    the snapshot shows `int3` as the next instruction, the frame the same.
    The process itself dies as on Linux, past it. A **single step or a
    hardware watchpoint** (`SIGTRAP` after the instruction ran) has nothing
    to be put back on and is not held: no process snapshot.
  * **A seccomp filter's kill** (`RET_KILL_PROCESS`; `RET_KILL_THREAD` or
    strict mode in a process's last thread) is held as an `exit` is: the
    call waits and is issued again once the snapshot is taken — to the
    same verdict, a filter being installed for good. The snapshot has the
    thread on the call it is killed for, with the registers it made it
    with: what Linux's core dump shows (`syscall_rollback`), but for the
    pc, which is on the instruction and not after it. The failure is a
    `signal` one, `SIGSYS` (`SIGKILL` in strict mode, taken only with
    `signals`). A thread killed alone (`RET_KILL_THREAD` with others
    alive) is no failure of its process.
  * **A memory cgroup's out-of-memory kill** is an `oom` failure whoever
    asked for the memory: the task itself on a page it touched (held on
    that instruction, the failure's `addr` and `pc` saying which), in a
    call of its own, or not at all — another task of a cgroup killed as a
    group (`memory.oom.group`), a `memory.max` lowered on what it holds
    (held wherever it was, no `addr` and no `pc`). In each case the kill
    is decided, and counted in `memory.events`, before the snapshot: the
    task has its `SIGKILL` pending in it and dies of it before it runs
    anything more, there and restored — it isn't asked a second time
    whether memory is still short. (A `SIGKILL` somebody sent, by
    `cgroup.kill` too, is a `signal` failure, taken only with `signals`.)

  A process held for its snapshot runs nothing more of its program,
  however it is held: a signal it handles that is pending as its `exit`
  (or the call its filter kills it for) waits doesn't have the call return
  to it, and a fatal signal left pending is acted on before its next
  instruction (`a_held_exit_neither_returns_to_the_program_nor_stalls_the_machine`).
* **Which failures** (`ProcessSnapshots::which`,
  `--snapshot-process-failures`), least to most:
  * `crashes` (the default): a fault of its own (`SIGSEGV`, `SIGBUS`,
    `SIGILL`, `SIGFPE`, a breakpoint instruction's `SIGTRAP`), its
    out-of-memory kill (the machine's or a memory cgroup's), its seccomp
    filter's kill, or a signal Linux would dump core for that it doesn't
    handle (`SIGABRT` from `abort()`, `SIGQUIT`, `SIGSYS`, `SIGXCPU`,
    `SIGXFSZ`, `SIGTRAP`, and the fault signals sent with `kill`). A script whose commands return 1 all day —
    `grep`, `test`, every failed `configure` probe — writes nothing.
  * `signals`: any signal death as well (`SIGTERM`, `SIGKILL`, `SIGPIPE`,
    …).
  * `exits`: any exit with a status other than 0 as well. Only with a
    limit that fits: a `configure` run fails hundreds of probes.
* **How many** (`ProcessSnapshots::limit`, `--snapshot-process-limit N`,
  default 4): each one is a snapshot of the whole machine, so a run writes
  at most that many — the first ones, which are the cause more often than
  the last. The failures past the limit are counted
  (`RunOutcome::process_failures_skipped`, a line on stderr from the CLI).
* **How they are named.** The pattern is a path with `%p` the process id,
  `%e` its command name (a `/` in it becomes `!`, a control character
  `?`, a name `.` or `..` all `!`), `%s` the signal (0 for an exit), `%n`
  the snapshot's number in the run (from 1), `%%` a `%`. A pattern with
  neither `%p` nor `%n` names one file, and gets one snapshot. The file is
  made only when a snapshot is taken (as Linux makes a core file: what is
  at the path is removed, and a new file made that follows no symbolic
  link), and removed if it couldn't be completed. `RunOutcome::process_snapshots` lists each
  with its path, its `FailureImage` and how the write went; the CLI prints
  `nixvm: snapshot of PID 7 (cc1, thread 9) killed by signal 11 (SIGSEGV)
  at 0x401136, address 0x10: crash-1-cc1-11.nxs`.
* **PID 1** failing is the run failing: with `snapshot_on_failure` or
  `snapshot_on_exit` set it leaves that snapshot and no second one;
  without, it leaves a process snapshot like any other process.

The manifest's `reason` is `process 7: signal 11` or `process 7: exit 2`,
and its `failure` record says the rest. Restored, the process fails the
same way again (and is snapshotted again if the restore asks for it:
`a_crashing_process_leaves_a_snapshot_and_a_core_a_debugger_reads`, on KVM,
on rsemu's x86-64, as an i386 program and on rsemu's aarch64;
`process_failure_snapshots_are_filtered_and_limited`). The three deaths
above each have a guest program and a test, run on KVM with one CPU and
with three, on rsemu's x86-64, as an i386 program (but the cgroup one) and
on rsemu's aarch64: `a_breakpoint_with_no_debugger_leaves_a_snapshot_on_the_instruction`
(`tests/guest/snap_fail_trap.c`), `a_seccomp_kill_leaves_a_snapshot_on_the_forbidden_call`
(`snap_fail_seccomp.c`), `a_memory_cgroup_kill_leaves_a_snapshot_whoever_asked_for_the_memory`
(`snap_fail_memcg.c`).

Limits: a single step or a hardware watchpoint of the process's own
(`SIGTRAP` with no debugger), an embedder's system-call policy's kill and a
tracer's kill take their own way out and leave no process snapshot (PID 1's
failure snapshot, if the run then fails, still has what is left). The
machine's own out-of-memory kill is held on the instruction that needed
the page and asked again once the snapshot is taken: if memory has come
free by then, the process lives on, its snapshot taken. While one snapshot
is being written, another process that fails waits its turn, held the same
way.

The limit is the run's, through a [live update](control.md#update-a-running-vm)
too: the handoff carries how many snapshots the run has asked for, how many
failures left none, and which processes had theirs and are still to end, so
the process that takes the run over counts on from there, numbers its
snapshots after the last one (`%n`: it doesn't write over the earlier
files) and takes no second snapshot of a failure the first process already
has (`a_live_update_carries_the_count_of_process_snapshots`,
`process_snapshots_go_on_from_where_a_handed_over_run_was`). A source from
before this carries nothing, and the count starts again as it did. What
isn't carried is the list of snapshots already written: each process
prints the lines of the ones it took as its run ends, and the first
process of an updated run ends with the handoff, saying nothing — its
files are there, unlisted.

A process is held for its snapshot, not against everything: until the
machine stops, another of its threads can still end it some other way (a
system-call policy's kill, an `execve`). A snapshot already taken stands;
one still to be taken is not taken at all (it would show a process that is
gone, or another program, under the failure it was asked for), and
`ProcessSnapshot::result` says the process ended another way first. Either
way nothing is remembered of it: the next process to get its id, or the
program it became, fails with a snapshot of its own
(`a_process_ended_another_way_leaves_its_id_free_for_the_next_failure`).

### 8.3 Core dumps

`nixvm snapshot core FILE [--pid N] -o CORE [--json]` (library:
`nixvm::snapshot::core::write_core(snapshot, &CoreOptions, out)`) writes an
ELF core dump of one process of a snapshot — by default the one the
snapshot was taken for (the manifest's `failure`), else PID 1; `--pid`
takes any process, or one of its threads — without restoring anything:

```text
$ nixvm snapshot core crash-1-prog-11.nxs -o core
core of PID 2 (prog), 4 threads, killed by signal 11 (SIGSEGV): core
  x86_64, 27 segments, 356 KiB of memory (the file is 368 KiB long, less on disk)
  executable: /work/prog
  1912 KiB of file mappings are left to their files (give the debugger the guest's root: `set sysroot`):
    /usr/lib64/libc.so.6
$ gdb -ex 'set sysroot /path/to/the/guest/root' prog core
```

`--json` prints the same for a tool: `pid`, `comm`, `exe`, `machine`,
`threads` (the first is the one that failed), `signal`, `signal_name`,
`summary`, `segments`, `memory_bytes`, `file_bytes`, `files`, `size`.

It is the file Linux writes (`fs/binfmt_elf.c`), built from the
snapshot's records:

* **Notes**, in Linux's order: the first thread's `NT_PRSTATUS` — the
  thread that failed, on the faulting instruction for a fault —
  `NT_PRPSINFO`, `NT_SIGINFO` (the signal, `si_code`, the faulting address
  or the sender; none when the process wasn't dying of a signal),
  `NT_AUXV`, `NT_FILE`, that thread's floating-point and TLS notes, then
  each other thread's `NT_PRSTATUS` and its own. Per architecture:
  x86-64 `NT_PRFPREG` (the `FXSAVE` image) and `NT_X86_XSTATE` (the
  standard-format `XSAVE` area with `XCR0` where debuggers look for it,
  when the guest has AVX; the core then ends with `NT_X86_XSAVE_LAYOUT`);
  i386 the 32-bit `NT_PRSTATUS`, `NT_PRFPREG` (the i387 image),
  `NT_PRXFPREG`, `NT_X86_XSTATE` and `NT_386_TLS`; aarch64 `NT_PRFPREG`
  (`user_fpsimd_state`) and `NT_ARM_TLS`, and for a task with
  pointer-authentication keys `NT_ARM_PAC_MASK` (which a debugger strips
  signed return addresses with) and `NT_ARM_PAC_ENABLED_KEYS`, not the keys;
  32-bit ARM what Linux/arm64
  writes for a 32-bit task (its `user_aarch32_view`, which is `arch/arm`'s
  layout): an `EM_ARM` file, a 148-byte `NT_PRSTATUS` with `struct pt_regs`
  (`r0`–`r15`, the `CPSR` in User mode with its `T` bit for Thumb code,
  `orig_r0`), and `NT_ARM_VFP` (`d0`–`d31`, `FPSCR`: 260 bytes), with no
  `NT_PRFPREG` (that note is the FPA's on ARM, and `pr_fpvalid` is 0).
  Linux puts an ARM thread's pointer in no note of a core; nixvm adds, for
  each thread, the `NT_ARM_TLS` note ptrace reads it by (4 bytes:
  `TPIDRURO`, what `set_tls` set), which a reader that doesn't know it in
  an ARM core skips.
* **Memory**: a `PT_LOAD` for each mapping, or each part of one, with the
  pages the snapshot holds — every private page (the program and its
  interpreter, which nixvm loads by copy; heap, stacks, pages the process
  changed in a file it mapped, pages it shares copy-on-write with another
  process), the pages of shared memory it maps (anonymous, memfd,
  `/dev/shm`, System V; changed pages of a file's), and the vDSO.
* **Pages the snapshot doesn't hold are not in the core** (`p_filesz` <
  `p_memsz`), and there are two kinds. In anonymous memory they are zeros
  (a snapshot never stores a zero page), which is what a debugger reads
  there; a run of up to 1 MiB of them between pages the snapshot holds is
  kept inside the segment's contents as a hole, so a stack or a structure
  with a zero page in it stays in one piece for tools that read a core by
  file offset. In a **mapping of a file** they are the file's own pages,
  which a snapshot keeps by reference (§ 6 Memory): the core leaves them to
  the file with no contents — what Linux's default `coredump_filter` does
  with file-backed pages — and names each mapping in `NT_FILE`, so gdb
  reads them from the file. Give it the guest's root (`set sysroot`, or
  `set solib-search-path`): it needs the libraries there for their symbols
  and unwind tables anyway. `nixvm snapshot extract` gets a library or the
  executable out of the snapshot when it lives on an in-memory filesystem.
* **A thread waiting in a system call** is shown about to make it: a
  snapshot keeps it with its pc back on the `syscall` instruction and the
  call's number and arguments in its registers (§ 2.2), so its backtrace
  starts in libc's syscall stub like any other.
* More segments than a program header count holds (65535) use Linux's
  extended numbering (`PN_XNUM`).

**Refused, by name** (a core that reads wrongly is worse than none; the
output file is removed): a process that has exited (a zombie: nothing of
it is left), a process the snapshot doesn't have, CPU state beyond AVX, a
live-update handoff stream (its pages are in shared RAM, not the stream),
a snapshot with state from a newer nixvm, and a snapshot whose pages don't
add up for the process.

Checked with the debuggers themselves (`tests/snapshot_cli.rs`): gdb reads
the x86-64 and i386 cores of a multi-threaded program that faulted — the
failing thread first, on the faulting instruction, its backtrace through
the program's frames, the other threads in their waits, globals, heap and
`xmm7` as the program left them — and a dynamically linked one through
libc's frames with `set sysroot`; elfutils' `eu-stack` unwinds every thread
of the aarch64 core (gdb needs an aarch64 target for that one), and of the
32-bit ARM core of the same program built as armv7 Thumb-2 code — the
failing thread first, `crash_here` under `middle`, `middle` and `outer`,
the others in their waits — while `eu-readelf -n` decodes its notes: each
thread's registers, the failing one's pc on the faulting instruction, the
fault's address, and `d7` as the program left it. **No gdb with an ARM
target has read an ARM core of nixvm's** (the one here is built for x86
alone), so what gdb makes of it — its unwinding through `.ARM.exidx`, and
whether it takes the thread pointer from the added `NT_ARM_TLS` note — is
unchecked; the layout is Linux's, field for field
(`a_32_bit_arm_process_gets_arms_notes`).

## 9. The plan: areas and ownership

Round 1 owns the shared pieces; each later area adds coverage for its kind
of state in files it owns, and only appends to the shared ones (new record
fields with new keys, new chunk kinds, new arms in the refusal checks).
Shared files: `src/snapshot/{mod,container,rec}.rs` (format: avoid changes;
coordinate), `src/snapshot/image.rs` (append fields only), and
`src/kernel/snapshot.rs` (each area adds its own `fn` for capture and
restore, in a new `src/kernel/snapshot/<area>.rs` submodule when it grows
past a screen).

| Area | Covers | Files |
|---|---|---|
| **core** | caps, prctl, timers (POSIX, CPU-time, itimers), CPU-time limits carried, affinity narrowing, refusal → support for remaining task fields | `src/kernel/snapshot.rs` (task image), `src/kernel/{ptimer,cputimer,caps,prctl}.rs` |
| **memory** | shared anon, file mappings (private/shared, by reference + dirty pages), memfd/shm/SysV shm, mlock, madvise policies, page dedupe, mem_bytes checks | `src/vcpu/mem.rs`, `src/vcpu/filemap.rs`, `src/kernel/pagecache.rs`, `src/kernel/mem_syscalls.rs` |
| **files** | fd status flags, fcntl attributes, orphans, locks/seals, inotify | `src/kernel/{fd,fcntl,orphan}.rs` |
| **filesystems** | squashfs images, OCI roots by digest, apkg, urlfs, persistent overlays, what a restore needs listed — done (round 2) | `src/fs/*.rs`, `src/image*`, `src/oci/`, `src/kernel/snapshot/fs.rs`, `tests/snapshot_fs.rs` |
| **ipc** | FIFOs, AF_UNIX, eventfd/timerfd/signalfd/pidfd/epoll, ptys, mqueues, SysV IPC | `src/kernel/{poll,pty,mqueue,ipc}.rs`, unix parts of `src/kernel/net.rs` |
| **network** | in-VM sockets, host connections reset, listeners re-bound | `src/kernel/net.rs`, `src/kernel/net/`, `src/kernel/egress*` |
| **namespaces** | pid/user/mount/uts/ipc/net/time/cgroup namespaces, mount tables, cgroups — done (round 2) | `src/kernel/{ns,pidns,userns,cgroup}.rs`, `src/fs/{mount,cgroupfs}.rs`, `src/kernel/snapshot/ns.rs` |
| **clocks** | monotonic offset everywhere, vDSO image carried in the snapshot (done) | `src/kernel/time.rs`, `src/clock.rs`, `src/vcpu/{vdso,ctrl}.rs` |
| **arm** | aarch64 `CpuImage` (HVF, rsemu), AArch32 tasks, aarch64 CPU models — done (round 2) | `src/vcpu/{hvf,rsemu}/`, `src/vcpu/features.rs`, `src/kernel/snapshot/arm.rs`, `tests/snapshot_arm/` |
| **x86-compat** | i386 tasks, LDT, vDSO32 (done) | `src/vcpu/{kvm,interp_x86}`, `src/vcpu/vdso32*` |
| **debug** | ptrace, debug registers | `src/kernel/{ptrace,hwbp}.rs` |
| **security** | seccomp | `src/kernel/seccomp.rs` |
| **api** | control socket, `snapshot take`, `restore -` from stdin, Sandbox-level restore, snapshot-on-signal-death/limit, live CPU/memory changes, `snapshot info --json`/`ls` — done (round 2); snapshots of process failures and ELF core dumps (§ 8.2, § 8.3: `src/sandbox/process_snapshots.rs`, `src/snapshot/core.rs`) — done; pre-copy migration: future | `src/bin/nixvm.rs`, `src/sandbox.rs`, `src/sandbox/{control,restore}.rs`, `src/snapshot/report.rs`, `src/kernel/snapshot.rs` (request side), `tests/snapshot_cli.rs` |
| **io** | host-blocking reads and writes made re-trapping so a request never waits on the host — stdin done (round 2), stdout/stderr done; egress was non-blocking already | `src/kernel/hostio.rs`, `src/kernel/mod.rs` (stdin) |
| **format** | zstd codec, digest trailer, fixture v2 (done); a signed trailer, new fixtures as the format grows | `src/snapshot/` |

Every area: add its state to `image.rs` (new keys), capture it with the
machine stopped, restore it in `load_machine`, remove its refusal, and extend
`tests/snapshot.rs` with a guest that holds the state across a snapshot,
restored on every backend.

## 10. Decisions to confirm

* **Strictness of the CPU check**: today any feature bit the guest *could*
  see and the target lacks refuses the restore (forceable). An alternative is
  a curated list of bits that matter; stricter is safer.
* **Monotonic clock across hosts**: decided — an offset, the guest's clock
  carries on from the snapshot's reading (§ 3.4).
* **Host directory changed under a bind**: decided — refuse by default, by
  device/inode identity (content checks of a tree cost time on big trees);
  image files by size, time and the digest of their ends, or whole with
  `--verify`.
* **Host TCP connections on restore**: reset (proposed) vs. failing the
  restore when any is open.
* **Control interface**: decided — a Unix socket (§ 5); no signal.
