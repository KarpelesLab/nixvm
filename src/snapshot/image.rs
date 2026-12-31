//! The snapshot's state model: plain records, one per kind of state, in
//! architecture- and backend-neutral terms (docs/snapshot.md).
//!
//! Keys are forever: a key keeps its meaning and type in every later nixvm,
//! and a field added later gets the next free key and a default that means
//! "what an older nixvm did". See [`super::rec`] for the encoding rules.

use super::rec::{Bytes, record};

/// The [`Manifest`]'s `compat`: what this nixvm writes and the highest it
/// reads (see [`super::rec`]).
pub const MANIFEST_COMPAT: u32 = 1;
/// The [`MachineImage`]'s `compat`.
pub const MACHINE_COMPAT: u32 = 2;
/// The [`FsTree`]'s `compat`.
pub const FS_COMPAT: u32 = 1;

record! {
    /// State carried only by a same-host process update. The host socket
    /// descriptors accompany the image on the private control channel.
    pub struct HandoffImage {
        0 => compat: u32,
        1 => paused: bool,
        2 => cpu_ns: u64,
        3 => elapsed_ns: Option<u64>,
        4 => disk_bytes: u64,
        /// Last descriptor after the sockets and optional tmpfs pool.
        5 => ram_id: Option<u128>,
        6 => tmpfs_id: Option<u128>,
        /// How many snapshots of process failures the run has asked for
        /// so far (`Kernel::snapshot_on_process_failure`): its successor
        /// counts on from it — the limit is the run's, and `%n` goes on.
        7 => process_snapshots: u32,
        /// How many process failures left none for that limit.
        8 => process_failures_skipped: u64,
        /// Processes whose snapshot is taken and that are still to end
        /// (held as they failed): they end with no second one.
        9 => process_snapshots_taken_of: Vec<i32>,
    }
}

record! {
    /// Consecutive virtual pages backed by existing frames in a local
    /// RAM descriptor. Physical frame addresses are byte offsets.
    pub struct FrameRun {
        /// 0 for private pages, 1 for objects, 2 for System V segments.
        1 => kind: u32,
        /// Address space index, object index or System V ID.
        2 => target: u32,
        /// Virtual address or byte offset in the object or segment.
        3 => addr: u64,
        4 => frames: Vec<u64>,
    }
}

record! {
    /// What a snapshot is of: enough to list and inspect it without
    /// restoring it (`nixvm snapshot info`). Chunk [`super::kind::MANIFEST`].
    pub struct Manifest {
        0 => compat: u32,
        /// The nixvm that wrote it (`nixvm 0.0.16`).
        1 => writer: String,
        /// When it was taken, in ns since the UNIX epoch (host clock).
        2 => created_ns: u64,
        /// The guest architecture (`x86_64`, `aarch64`).
        3 => arch: String,
        /// The backend it ran on (`kvm`, `rsemu`, …): informational
        /// only, a snapshot restores on any backend.
        4 => backend: String,
        /// Virtual CPUs.
        5 => ncpus: u32,
        /// Guest RAM (the physical pool), in bytes.
        6 => mem_bytes: u64,
        /// The CPU the guest was told it runs on: a restore onto one lacking
        /// any of it is refused unless forced.
        7 => cpu: CpuIdImage,
        /// The guest's clocks when it was taken.
        8 => clock: ClockImage,
        /// Every task, for inspection.
        9 => tasks: Vec<TaskSummary>,
        /// Every mount, for inspection.
        10 => mounts: Vec<MountSummary>,
        /// What this nixvm's vDSO was (a CRC-32 of its image). The guest keeps
        /// pointers into its vDSO: a snapshot carries each address space's
        /// image ([`SpaceImage::vdso`]); an older one without them restores
        /// only where this matches.
        11 => vdso_digest: u32,
        /// Why it was taken (`request`, `exit`, …).
        12 => reason: String,
        /// For a snapshot taken as PID 1 exited: its exit status.
        13 => exit_code: Option<i32>,
        /// The most CPUs it could have had online ([`crate::resources`]);
        /// 0 (older snapshots): [`Self::ncpus`].
        14 => max_cpus: u32,
        /// Guest RAM as the guest was told it (`MemTotal`), in bytes; 0
        /// (older snapshots): [`Self::mem_bytes`].
        15 => memory: u64,
        /// The most its RAM could have grown to, in bytes; 0 (older
        /// snapshots): no more than it had.
        16 => max_memory: u64,
        /// Guest RAM the restored machine needs at least: the pages the
        /// snapshot holds, each once (0: not recorded).
        17 => resident_bytes: u64,
        /// What a restore needs from outside the snapshot (host directories,
        /// images, packages, URLs), for `snapshot info` (area filesystems).
        18 => needs: Vec<NeedSummary>,
        /// For a snapshot taken as PID 1 died of a fault (`reason` names the
        /// signal): the faulting address (`si_addr`).
        19 => fault_addr: Option<u64>,
        /// … and the faulting instruction, where PID 1's pc is.
        20 => fault_pc: Option<u64>,
        /// The snapshot ends with a [`DigestImage`] of all it holds: a
        /// reader checks it, and refuses the snapshot without it.
        21 => digest: bool,
        /// The process whose failure it was taken for (PID 1's, or any
        /// process's with snapshots of process failures): which, and why.
        /// `None`: none (a request, a time limit, a snapshot from before
        /// this was kept: `reason`, `exit_code`, `fault_addr` then say
        /// what there is to say of PID 1).
        30 => failure: Option<FailureImage>,
    }
}

record! {
    /// A process on its way out as the snapshot was taken, held there for
    /// it ([`Manifest::failure`]): restored, it ends the same way again.
    pub struct FailureImage {
        /// The process (its thread-group id).
        1 => pid: i32,
        /// The thread that exited, took the signal or faulted.
        2 => tid: i32,
        3 => comm: String,
        4 => exe: String,
        /// `exit` (a status other than 0: `code`), `signal` (one it doesn't
        /// handle, or its seccomp filter's kill, about to make the call
        /// again: `signal`), `fault` (the signal of a fault of its own, on
        /// the faulting instruction — a breakpoint instruction too, x86's
        /// `int3` included: `signal`, `si_code`, `addr`, `pc`), `oom` (its
        /// out-of-memory kill: `signal` 9, and, on the instruction that
        /// needed the page, `addr` and `pc` — neither when a memory cgroup
        /// killed it for memory it wasn't asking for just then).
        5 => kind: String,
        6 => code: Option<i32>,
        7 => signal: Option<i32>,
        /// The fault's `si_code` (`SEGV_MAPERR`, …).
        8 => si_code: i32,
        /// The fault's address (`si_addr`).
        9 => addr: Option<u64>,
        /// The faulting instruction, where the thread's pc is.
        10 => pc: Option<u64>,
        /// Which of the run's snapshots of process failures this is, from
        /// 1; 0: PID 1's own (at its exit, or on failure).
        11 => seq: u32,
    }
}

record! {
    /// The SHA-256 of a snapshot's every byte before this chunk
    /// ([`crate::snapshot::kind::DIGEST`]).
    pub struct DigestImage {
        /// `sha256`.
        1 => alg: String,
        2 => digest: Bytes,
    }
}

record! {
    /// The guest-visible CPU identification
    /// ([`crate::vcpu::CpuFeatures`]): aarch64 ID registers and x86 `CPUID`
    /// feature words.
    pub struct CpuIdImage {
        1 => midr: u64,
        2 => id_aa64pfr0: u64,
        3 => id_aa64isar0: u64,
        4 => id_aa64isar1: u64,
        5 => id_aa64mmfr2: u64,
        6 => x86_leaf1_ecx: u32,
        7 => x86_leaf1_edx: u32,
        8 => x86_leaf7_ebx: u32,
        9 => x86_leaf7_ecx: u32,
        10 => x86_ext1_ecx: u32,
        11 => x86_ext1_edx: u32,
        /// Leaf `0xD` subleaf 1 `EAX` (`XSAVEOPT`, `XSAVEC`, …) and the
        /// `XCR0` components (0 in a snapshot from before they were kept).
        12 => x86_leafd1_eax: u32,
        13 => x86_xcr0: u64,
    }
}

record! {
    /// The guest's clocks at the snapshot.
    pub struct ClockImage {
        /// Guest `CLOCK_MONOTONIC` (outside any time namespace), ns: a
        /// restore carries the guest's clock on from it, on any host.
        1 => monotonic_ns: u64,
        /// `CLOCK_REALTIME`, ns since the epoch.
        2 => realtime_ns: u64,
    }
}

record! {
    /// One task as `snapshot info` lists it.
    pub struct TaskSummary {
        1 => pid: i32,
        2 => tgid: i32,
        3 => ppid: i32,
        4 => comm: String,
        5 => cmdline: Vec<String>,
        6 => exe: String,
        7 => cwd: String,
        /// What it's doing: `running`, `in read(2)`, `stopped`, `zombie`…
        8 => state: String,
        /// Its open descriptors: number and what it is.
        9 => fds: Vec<(i32, String)>,
    }
}

record! {
    /// One mount as `snapshot info` lists it.
    pub struct MountSummary {
        1 => point: String,
        2 => fs_type: String,
    }
}

record! {
    /// The kernel's state: every task and what they share. Chunk
    /// [`super::kind::MACHINE`].
    pub struct MachineImage {
        0 => compat: u32,
        1 => tasks: Vec<TaskImage>,
        /// Address spaces, by slot (`TaskImage::mm`); `None` for a free slot.
        2 => spaces: Vec<Option<SpaceImage>>,
        /// Descriptor tables, by slot (`TaskImage::files`).
        3 => fd_tables: Vec<Option<FdTableImage>>,
        /// Filesystem contexts, by slot (`TaskImage::fs`).
        4 => fs_contexts: Vec<Option<FsCtxImage>>,
        /// Open file descriptions, referred to by index from descriptors.
        5 => ofds: Vec<OfdImage>,
        /// Pipes, by index (descriptors refer to them).
        6 => pipes: Vec<Option<PipeImage>>,
        /// The mount table, in mount order.
        7 => mounts: Vec<MountImage>,
        /// The next task id to try.
        8 => next_pid: i32,
        /// Signal-handler tables, referred to by index from tasks (threads
        /// share one).
        9 => sighands: Vec<SigHandImage>,
        /// Resource-limit sets, referred to by index from tasks.
        10 => rlimits: Vec<RLimitsImage>,
        /// `memfd_create`'s counter.
        11 => memfd_seq: u64,
        /// Interactive stdin closed (EOF).
        12 => stdin_closed: bool,
        /// Filesystems ([`FsTree`]s follow), by index (mounts refer to them).
        13 => filesystems: u32,
        /// The task ids handed out have wrapped.
        14 => pids_wrapped: bool,
        /// The host and domain names (`sethostname`), once looked at.
        15 => uts: Option<(String, String)>,
        /// The sockets and network state; `None` (an older snapshot): none.
        16 => net: Option<NetImage>,
        // Keys 40-49, 51-59: IPC and event descriptors (area ipc; 50 is
        // area api's `stdin_unread`).
        /// `eventfd`s, by index (descriptors refer to them).
        40 => eventfds: Vec<EventFdImage>,
        /// `timerfd`s, by index.
        41 => timerfds: Vec<TimerFdImage>,
        /// `signalfd`s, by index.
        42 => signalfds: Vec<SignalFdImage>,
        /// pidfds, by index.
        43 => pidfds: Vec<PidfdImage>,
        /// `epoll` instances, by index.
        44 => epolls: Vec<EpollImage>,
        /// Files unlinked while open that the directory they were in still
        /// hears of, by the name they had there (area files, inotify).
        45 => inotify_unlinked: Vec<InotifyUnlinkedImage>,
        /// `/proc/sys/fs/inotify/`'s `max_user_watches`,
        /// `max_user_instances` and `max_queued_events`, in that order, if
        /// the guest changed any; empty: the defaults.
        46 => inotify_limits: Vec<u64>,
        /// inotify instances, by index (descriptors of kind `inotify` refer
        /// to them).
        47 => inotifies: Vec<InotifyImage>,
        /// Named-FIFO opens (open file descriptions), by index (descriptors
        /// refer to them).
        48 => fifo_opens: Vec<FifoOpenImage>,
        /// Every pseudo-terminal slot, in `/dev/pts` order, and the console's
        /// terminal state; `None` when neither was ever used.
        49 => ptys: Option<PtysImage>,
        /// System V message queues, semaphore sets, shared-memory segments
        /// and `SEM_UNDO`s.
        51 => sysv: Option<SysvImage>,
        /// POSIX message queues (each at its slot).
        52 => mqueues: Vec<MqueueImage>,
        /// What it has used against the embedder's time limits: CPU time
        /// (ns), and wall time since it started (ns) once a limit was
        /// looked at; an older snapshot's: none.
        17 => time_used: (u64, Option<u64>),
        /// What nixvm had read of the host's stdin for the guest and the
        /// guest hadn't taken yet: read first after a restore. For a
        /// machine with an interactive terminal (`Kernel::set_interactive`),
        /// what was fed to it and not read: the same thing, and whoever
        /// restores it gives it its input either way.
        50 => stdin_unread: Bytes,
        /// What the guest wrote to the host's stdout (stream 1) and stderr
        /// (2) that the host hadn't taken yet, in the order written: written
        /// first after a restore.
        60 => out_unwritten: Vec<(u32, Bytes)>,
        /// `O_NONBLOCK` on the host stdout (bit 0) and stderr (bit 1).
        61 => out_nonblock: u32,
        /// Launch environment for new attached processes.
        62 => exec_env: Vec<String>,
        /// Host ends of pipe and terminal sessions, available for reattachment.
        63 => sessions: Vec<SessionImage>,
        /// Cgroups with attached device policies, in ID order. Cross-check
        /// against the namespace record so omission of that chunk is fatal.
        64 => device_cgroups: Vec<u32>,
    }
}

record! {
    /// A command created by the control interface. Its guest descriptors
    /// are in the normal fd tables. The management connection stays behind.
    pub struct SessionImage {
        1 => pid: i32,
        2 => pty: Option<u64>,
        3 => pipes: Option<(u64, u64)>,
        4 => input: Bytes,
        5 => output: Bytes,
        6 => closed: bool,
        7 => sent_eof: bool,
        8 => resize: Option<(u16, u16)>,
    }
}

record! {
    /// One task (thread or process).
    pub struct TaskImage {
        1 => pid: i32,
        2 => tgid: i32,
        3 => ppid: i32,
        4 => is_thread: bool,
        5 => exit_signal: u32,
        /// Its address space's slot.
        6 => mm: u32,
        /// Its descriptor table's slot.
        7 => files: u32,
        /// Its filesystem context's slot.
        8 => fs: u32,
        9 => clear_child_tid: u64,
        10 => run: RunImage,
        /// `[ruid, euid, suid, fsuid, rgid, egid, sgid, fsgid]`.
        11 => creds: Vec<u32>,
        12 => groups: Vec<u32>,
        /// Its signal-handler table (index into `MachineImage::sighands`).
        13 => sighand: u32,
        14 => blocked: u64,
        15 => pending: u64,
        16 => queued: Vec<QueuedSigImage>,
        /// `sigaltstack`: base, size, flags.
        17 => altstack: Vec<u64>,
        /// Its resource limits (index into `MachineImage::rlimits`).
        18 => rlimits: u32,
        19 => pgid: i32,
        20 => sid: i32,
        /// `[policy, priority, nice]`.
        21 => sched: Vec<i32>,
        22 => affinity: u64,
        23 => comm: String,
        24 => exe: String,
        25 => cmdline: Bytes,
        26 => auxv: Bytes,
        27 => fs_base: u64,
        28 => robust_list: u64,
        /// `rseq` registration: address, length, signature.
        29 => rseq: Option<Vec<u64>>,
        /// How to carry on the system call it was in, if any.
        30 => restart: RestartImage,
        /// Its CPU registers.
        31 => cpu: CpuImage,
        32 => cpu_ns: u128,
        33 => child_cpu_ns: u128,
        /// `ITIMER_REAL`: ns left, and the reload interval.
        34 => alarm: Option<(u64, u64)>,
        35 => personality: u32,
        36 => dumpable: u64,
        37 => pdeathsig: u64,
        38 => no_new_privs: bool,
        /// Capability sets: `[effective, permitted, inheritable, bounding,
        /// ambient, securebits]`.
        39 => caps: Vec<u64>,
        40 => sigtramp: u64,
        41 => stack_limit: u64,
        42 => mmap_floor: u64,
        43 => umask: u32,
        44 => last_syscall: Vec<u64>,
        45 => oom_score_adj: i32,
        /// Where its program is, if that lost its last name: the hidden name
        /// it's kept at ([`FilesImage::orphans`]), `exe` being what `/proc`
        /// calls it. Empty: at `exe`, as all an older snapshot says.
        46 => exe_at: String,
    }
}

record! {
    /// A task's run state.
    pub struct RunImage {
        /// `running`, `stopped`, `zombie`.
        1 => state: String,
        /// The stop signal, or for a zombie the exit code / fatal signal.
        2 => code: i32,
        /// A zombie killed by a signal (`code` is the signal).
        3 => signaled: bool,
        4 => continued: bool,
        5 => stop_reported: bool,
    }
}

record! {
    /// What a task in a system call that hasn't finished needs to carry on
    /// with it — Linux's `restart_block`, in guest terms. Its registers
    /// already re-issue the call (the pc is back on the `syscall`), so this is
    /// only what re-issuing it can't know.
    pub struct RestartImage {
        /// A timed wait's time left, in ns (it carries on with what remained).
        1 => timeout_left_ns: Option<u64>,
        /// Bytes of a blocked pipe write already delivered.
        2 => io_progress: u64,
        /// A `FUTEX_WAIT` it's parked in: the word's address (in its own
        /// address space) and the wait's bitset. A requeued waiter's word is
        /// the one it was requeued to.
        3 => futex: Option<(u64, u32)>,
        /// A wake already selected this task. Its reissued wait succeeds
        /// even if the futex word has changed in the meantime.
        4 => futex_woken: bool,
        /// User PC where a blocked call must re-enter the kernel before
        /// delivering a pending signal to its handler.
        5 => retry_pc: Option<u64>,
        /// An `open` of a named FIFO waiting for its other end (area ipc).
        10 => fifo_wait: Option<FifoWaitImage>,
    }
}

record! {
    /// One queued signal's siginfo.
    pub struct QueuedSigImage {
        1 => sig: u32,
        2 => code: i32,
        3 => errno: i32,
        4 => pid: i32,
        5 => uid: u32,
        6 => value: u64,
    }
}

record! {
    /// A table of signal dispositions (only those not `SIG_DFL` with no
    /// flags).
    pub struct SigHandImage {
        1 => actions: Vec<SigActionImage>,
    }
}

record! {
    /// One signal's disposition.
    pub struct SigActionImage {
        1 => sig: u32,
        2 => handler: u64,
        3 => flags: u64,
        4 => restorer: u64,
        5 => mask: u64,
    }
}

record! {
    /// A set of resource limits: `(soft, hard)` by `RLIMIT_*` number.
    pub struct RLimitsImage {
        1 => limits: Vec<(u64, u64)>,
        /// The thread group's CPU time, ns.
        2 => cpu_ns: u64,
    }
}

record! {
    /// A task's registers, in architectural terms (never a backend's): any
    /// backend restores them.
    pub struct CpuImage {
        /// `x86_64`, `aarch64`, or `arm` for a 32-bit ARM (AArch32) task of an
        /// aarch64 machine, whose registers are in the aarch64 fields (see
        /// each).
        1 => arch: String,
        /// x86-64: `rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8..r15`.
        2 => gpr: Vec<u64>,
        3 => rip: u64,
        4 => rflags: u64,
        5 => gs_base: u64,
        /// x86-64: selectors `es, cs, ss, ds, fs, gs`.
        6 => segs: Vec<u32>,
        /// x86-64: the standard-format `XSAVE` area (x87, SSE, AVX).
        7 => xsave: Bytes,
        /// x86-64: the GDT TLS descriptors (`set_thread_area`).
        8 => tls_desc: Vec<u64>,
        /// x86-64: the `FS` base as the CPU had it, like `gs_base`: a
        /// program told of FSGSBASE writes both itself, whatever selectors
        /// go with them, so a restore loads the selectors and then these.
        /// Absent (an older snapshot, of a CPU without the instructions
        /// enabled): 64-bit code's is [`TaskImage::fs_base`] with a null
        /// `%fs`, and a selector's base its descriptor's.
        9 => fs_base: Option<u64>,
        /// aarch64: `x0..x30`; arm: `r0..r14`.
        20 => x: Vec<u64>,
        /// aarch64: `SP_EL0`; arm: `r13` (also `x[13]`).
        21 => sp: u64,
        /// arm: `r15`, without the Thumb bit (that is `CPSR.T`).
        22 => pc: u64,
        /// aarch64: `PSTATE`'s user bits (`NZCV`, `DIT`); arm: the `CPSR`
        /// (`NZCVQ`, `IT`, `GE`, `E`, `T`; mode User).
        23 => pstate: u64,
        /// aarch64: the `fpsimd_context` payload (FPSR, FPCR, V0-V31); arm:
        /// the `vfp_sigframe` payload (D0-D31, FPSCR).
        24 => fpsimd: Bytes,
        /// aarch64: `TPIDR_EL0`; arm: `TPIDRURW`. (`TPIDRRO_EL0` is 0 for an
        /// aarch64 task, as under Linux; an arm task's `TPIDRURO` is its
        /// `set_tls` value, [`TaskImage::fs_base`].)
        25 => tpidr: u64,
        /// aarch64: the pointer-authentication keys of a Linux task that
        /// has some (one told of `paca` on a CPU with it): the low then the
        /// high half of `APIAKey`, `APIBKey`, `APDAKey`, `APDBKey` and
        /// `APGAKey`, then the address keys turned off (a bit each, in that
        /// order: `PR_PAC_SET_ENABLED_KEYS`). Absent: a task without keys,
        /// whose `PAC*`/`AUT*` instructions leave pointers as they are.
        30 => pauth: Option<Vec<u64>>,
    }
}

record! {
    /// An address space.
    pub struct SpaceImage {
        /// Mapped runs, in address order.
        1 => regions: Vec<RegionImage>,
        /// The heap: start, break, limit.
        2 => heap: Vec<u64>,
        /// The anonymous-`mmap` arena.
        3 => arena: ArenaImage,
        /// A 32-bit ARM program's (an AArch32 task's): its `[vectors]` page
        /// (the kuser helpers) is in `regions` and its pages as it was.
        20 => arm32: bool,
        /// Where its `[sigpage]` is (0: none).
        21 => sigpage: u64,
        /// The 64-bit vDSO image its processes see (one page), which a
        /// restore maps for them in place of its own when they differ (they
        /// hold pointers into it). Empty (an older snapshot): the image the
        /// manifest's `vdso_digest` names, which must then be the restorer's.
        30 => vdso: Bytes,
        /// An i386 program's (x86-64 compatibility mode): its stack top and
        /// `TASK_SIZE` are under 4 GiB.
        31 => ia32: bool,
        /// Where its 32-bit vDSO is (an ordinary page of its, saved with its
        /// memory; a restore repatches its fast entry for the restoring
        /// CPU), with the `[vvar]` page under it, which a restore maps to its
        /// own; 0: none.
        32 => vdso32: u64,
        /// Its local descriptor table (`modify_ldt`), in the CPU's 8-byte
        /// descriptor format; empty: none.
        33 => ldt: Vec<u64>,
    }
}

record! {
    /// A run of mapped pages with one protection.
    pub struct RegionImage {
        1 => start: u64,
        2 => end: u64,
        /// `PROT_*` bits.
        3 => prot: u32,
        /// Loaded from a file (an ELF segment): `MADV_DONTNEED` keeps it.
        4 => file_backed: bool,
    }
}

record! {
    /// The anonymous-`mmap` arena's allocator.
    pub struct ArenaImage {
        1 => cursor: u64,
        2 => floor: u64,
        3 => free: Vec<(u64, u64)>,
        4 => top: u64,
    }
}

record! {
    /// Pages of an address space: a run starting at `addr` (whole pages).
    /// Pages not in any run read as zeros. Chunk [`super::kind::PAGES`].
    pub struct PageRun {
        1 => space: u32,
        2 => addr: u64,
        3 => data: Bytes,
    }
}

record! {
    /// A descriptor table.
    pub struct FdTableImage {
        1 => fds: Vec<FdImage>,
    }
}

record! {
    /// One descriptor.
    pub struct FdImage {
        1 => fd: i32,
        2 => cloexec: bool,
        /// What it is: `stdin`, `stdout`, `stderr`, `file`, `dir`, `pipe-r`,
        /// `pipe-w`.
        3 => kind: String,
        /// `file`: its open file description; `pipe-*`: its pipe.
        /// `namespace`: the guest namespace ID, with its kind in `path`.
        /// `seccomp-notify`: its listener
        /// (`TaskStateImage::seccomp_listeners`).
        4 => index: u64,
        /// `dir`: its path and `getdents` position.
        5 => path: String,
        6 => pos: u64,
        // Keys 20-29: area ipc. More `kind`s: `eventfd`, `timerfd`,
        // `signalfd`, `pidfd`, `epoll`, `inotify` (`index` into their lists),
        // `pty-master`/`pty-slave` (`index` the pty), `tty`, `mqueue`
        // (`index` the queue's slot); `pipe-*` of a named FIFO have a
        // `fifo_open`.
        /// A named FIFO's `pipe-*`: its open (index into
        /// `MachineImage::fifo_opens`).
        21 => fifo_open: Option<u64>,
        /// `mqueue`: the descriptor's `O_ACCMODE | O_NONBLOCK`.
        22 => flags: u64,
        /// `dir`: which open it is of, alike for its `dup`s and forks (an
        /// index that only says which are one). `None`: an `O_PATH`
        /// descriptor, if `path_only`, or an older snapshot's.
        23 => dir_open: Option<u64>,
        24 => path_only: bool,
        /// `cgroup-device`: the immutable policy this descriptor holds.
        30 => device_filter: Option<crate::fs::cgroupfs::DeviceFilter>,
    }
}

record! {
    /// An open file description (shared by `dup`s and fork children).
    pub struct OfdImage {
        1 => path: String,
        2 => pos: u64,
        3 => append: bool,
        4 => readable: bool,
        5 => writable: bool,
        /// `O_NOATIME`.
        6 => noatime: bool,
    }
}

record! {
    /// A pipe.
    pub struct PipeImage {
        1 => buf: Bytes,
        2 => read_nonblock: bool,
        3 => write_nonblock: bool,
        4 => capacity: u64,
        5 => writes: u64,
        /// Open read and write ends (descriptors).
        6 => readers: u64,
        7 => writers: u64,
        /// The named FIFO this pipe is (area ipc); `None` for `pipe2`'s.
        10 => fifo: Option<NodeImage>,
        /// How many times its read and write ends were opened.
        11 => read_opens: u64,
        12 => write_opens: u64,
    }
}

record! {
    /// A filesystem context (`CLONE_FS`).
    pub struct FsCtxImage {
        1 => cwd: String,
        2 => umask: u32,
        3 => root: String,
        /// The working directory has been removed: its device, inode, mode,
        /// owner and group. Empty for one that is there.
        4 => gone: Vec<u64>,
        /// The path the working directory was at before something was mounted
        /// over it (then `cwd` is through a hidden mount), else empty.
        5 => covered: String,
    }
}

record! {
    /// One mount.
    pub struct MountImage {
        1 => point: String,
        /// The filesystem mounted (an [`FsTree::index`]).
        2 => fs: u32,
    }
}

record! {
    /// A filesystem: what it is and, for one whose contents the snapshot
    /// holds, its nodes (their data follows in [`FileData`] chunks). A big
    /// tree may span several chunks with the same `index`, whose nodes add
    /// up. Chunk [`super::kind::FS_TREE`].
    pub struct FsTree {
        0 => compat: u32,
        1 => index: u32,
        /// `tmpfs` (contents here), or a filesystem made afresh on restore
        /// (`proc`, `sysfs`, `devtmpfs`, `cgroup2`), or one restored by
        /// reference (`bind`: a host directory).
        2 => kind: String,
        3 => nodes: Vec<FsNode>,
        4 => next_inode: u64,
        /// `bind`: the host directory, and whether it was read-only;
        /// `overlay`: its lower layer's (its upper is `nodes`).
        5 => host_path: String,
        6 => read_only: bool,
        /// The host directory's identity when taken (device, inode): a
        /// restore onto another directory at that path is refused unless
        /// forced.
        7 => host_id: Vec<u64>,
        /// A filesystem by reference (area filesystems): for kinds `oci`,
        /// `image`, `apkg`, `urlfs` the filesystem itself, for
        /// `overlay+<kind>` and `persistent-overlay` its lower layer (a
        /// persistent overlay's upper is `host_path`, checked by
        /// `host_id`).
        8 => source: Option<FsSourceImage>,
        /// `cgroup2`: the cgroup its root is (a cgroup namespace's mount);
        /// `None`: the hierarchy's root.
        9 => cgroup_root: Option<u32>,
        /// A qcow2 disk is reopened as a fresh writable child of the
        /// frozen checkpoint. Older readers refuse the unknown tree kind.
        10 => qcow2: Option<Qcow2Image>,
        /// `nsfs`: the pinned namespace's proc name and guest ID.
        11 => namespace: Option<(String, u32)>,
        /// For guest-overlay, lower directories in priority order, then
        /// the upper directory when read_only is false.
        12 => guest_layers: Vec<(u32, String)>,
        /// `devtmpfs-nodes`: a devtmpfs's nodes beyond the fixed set, in
        /// the order they were added (a directory before what is in it).
        /// An older nixvm, which would make the devtmpfs without them,
        /// refuses the kind.
        13 => dev_nodes: Vec<DevNodeImage>,
        /// `bind-protected`: a host directory (`host_path`, `read_only`,
        /// `host_id`, as `bind`) with these paths, relative to it, kept
        /// read-only inside it (the empty path: all of it). An older nixvm,
        /// which would leave them writable, refuses the kind.
        14 => protected: Vec<String>,
    }
}

record! {
    /// A device node added to a devtmpfs ([`FsTree::dev_nodes`]).
    pub struct DevNodeImage {
        /// Its path under the mount (`name`, or `dir/name`).
        1 => path: String,
        2 => inode: u64,
        /// A character device's number (glibc's `makedev` encoding);
        /// `None`: a directory.
        3 => rdev: Option<u64>,
    }
}

record! {
    pub struct Qcow2Image {
        /// Frozen image followed by its backing files, nearest first.
        1 => layers: Vec<FsSourceImage>,
        2 => max_bytes: Option<u64>,
        /// A persistent overlay's read-only lower, if any.
        3 => lower: Option<FsSourceImage>,
    }
}

record! {
    /// A read-only filesystem by reference ([`FsTree::source`]), with what
    /// a restore checks it by.
    pub struct FsSourceImage {
        /// `empty`, `bind`, `oci`, `image`, `apkg`, `urlfs`.
        1 => kind: String,
        /// `bind`: the directory; `image`: the file; `apkg`: the index's
        /// cache directory.
        2 => path: String,
        3 => read_only: bool,
        /// `oci`: the name it was pulled by (or a local layout or archive);
        /// `image`: the format (`squashfs`).
        4 => reference: String,
        /// `oci`: the platform manifest's digest; `image`: the SHA-256 of
        /// the whole file, when known.
        5 => digest: String,
        /// `oci`: the image's architecture; `apkg`: the packages' platform.
        6 => platform: String,
        /// `image`: size, modification time, the digest of its ends.
        7 => size: u64,
        8 => mtime_ns: i64,
        9 => head_digest: String,
        /// `apkg`: the host's `/pkg/main` it was served by (empty: nixvm's
        /// own, from the index), the index's version stamp, release
        /// channel and repository.
        10 => host_dir: String,
        11 => version: String,
        12 => channel: String,
        13 => prefix: String,
        /// `apkg`: the top-level names the guest looked up and the full
        /// package name each resolved to, in the order they first did.
        14 => names: Vec<(String, String)>,
        /// `urlfs`: its files.
        15 => urls: Vec<UrlRefImage>,
        /// `bind`: the host directory's identity when taken (device,
        /// inode), as [`FsTree::host_id`]: a restore onto another
        /// directory at that path, or of one recorded without it (by an
        /// older nixvm), is refused unless forced.
        16 => host_id: Vec<u64>,
    }
}

record! {
    /// One file of a `urlfs`.
    pub struct UrlRefImage {
        1 => name: String,
        2 => url: String,
        3 => size: u64,
        4 => etag: Option<String>,
        5 => last_modified: Option<String>,
        /// A file read whole (the server ignores ranges): its SHA-256.
        6 => digest: Option<String>,
    }
}

record! {
    /// Something outside the snapshot a restore needs ([`Manifest::needs`]):
    /// `snapshot info` lists them, so a restore elsewhere can be prepared.
    pub struct NeedSummary {
        /// Where it's mounted.
        1 => point: String,
        /// `bind`, `oci`, `image`, `apkg`, `urlfs`, `persistent-overlay`.
        2 => kind: String,
        /// What: a path, an image by digest, packages, URLs.
        3 => what: String,
    }
}

record! {
    /// A node of an in-memory filesystem.
    pub struct FsNode {
        /// Its path in the filesystem (`""` is the root).
        1 => path: String,
        /// `dir`, `file`, `symlink`, `fifo`, `socket`, `chardev`, `blockdev`
        /// (these two only as an overlay's copies of its lower layer's; an
        /// older nixvm refuses the kind).
        2 => kind: String,
        3 => ino: u64,
        /// Permission bits (and set-id / sticky).
        4 => mode: u32,
        5 => uid: u32,
        6 => gid: u32,
        7 => atime: i64,
        8 => mtime: i64,
        /// A symlink's target.
        9 => target: String,
        10 => xattrs: Vec<(String, Bytes)>,
        /// A file's size (its data comes in [`FileData`] chunks).
        11 => size: u64,
        /// The nanoseconds of `atime` and `mtime` (zero in a snapshot
        /// written before they were kept).
        12 => atime_nsec: u32,
        13 => mtime_nsec: u32,
        /// When the node last changed, seconds and nanoseconds; `None` in
        /// a snapshot from before it was kept (it is then `mtime`).
        14 => ctime: Option<(i64, u32)>,
        /// When it was made; `None` if unknown (an older snapshot).
        15 => btime: Option<(i64, u32)>,
        /// Its inode flags (`FS_*_FL`).
        16 => flags: u32,
        /// The Darwin `st_flags` set on it.
        17 => bsd_flags: u32,
        /// A device node's number.
        18 => rdev: u64,
    }
}

record! {
    /// Part of a file's contents (whole pages; a page not given is a hole).
    /// Chunk [`super::kind::FILE_DATA`].
    pub struct FileData {
        1 => fs: u32,
        2 => ino: u64,
        3 => offset: u64,
        4 => data: Bytes,
    }
}

record! {
    /// A run of logical pages in a file backed by the local shared pool.
    pub struct FileSlots {
        1 => fs: u32,
        2 => ino: u64,
        3 => offset: u64,
        4 => slots: Vec<u64>,
    }
}

record! {
    /// The end chunk: how many chunks came before it.
    pub struct End {
        1 => chunks: u64,
    }
}

record! {
    /// The socket table and the network's own state (area network). A
    /// descriptor on a socket is an [`FdImage`] of kind `socket` whose
    /// `index` is the socket's slot here and `pos` the end (`0`, or `1` for
    /// a connection's accepting side).
    pub struct NetImage {
        /// Sockets by slot (slots keep their numbers: `socket:[N]`, and
        /// what refers to one by slot); `None` for one that's gone.
        1 => socks: Vec<Option<SockImage>>,
        /// Listening sockets by routing key (`"0/tcp4:80"`), in the order a
        /// `SO_REUSEPORT` group hands out connections.
        2 => listeners: Vec<(String, Vec<u64>)>,
        3 => next_listener: u64,
        /// Bound datagram sockets by routing key (`"0/udp4:53"`).
        4 => dgram_ports: Vec<(String, Vec<u64>)>,
        5 => ping_ident: u16,
        /// Network namespaces whose `lo` was set up or down.
        6 => lo_state: Vec<(u32, bool)>,
        7 => event_clock: u64,
        8 => autobind_next: u32,
        /// The egress backend the machine had, if any.
        9 => egress: Option<EgressImage>,
        /// Controller override of the guest's tun0 MTU and CIDR addresses.
        /// Absent in older snapshots, which use the backend's default.
        10 => link_override: Option<(u32, Vec<String>)>,
        /// A virtual packet link. Its sockets carry their own stream images.
        11 => tunnel: Option<TunnelImage>,
        /// Bridges, virtual Ethernet pairs, interface addresses and static routes.
        12 => topology: Option<NetworkTopologyImage>,
        /// The resolvers the controller named (`network dns`), which an
        /// allowlist keeps the guest's DNS to. Absent: nixvm's defaults.
        13 => dns_servers: Option<Vec<String>>,
        // Keys 20-29: `AF_UNIX` (area ipc).
        /// Bound `AF_UNIX` datagram sockets by routing key.
        20 => dgram_paths: Vec<(String, u64)>,
        /// The routing keys above (and in `listeners` and
        /// `SockImage::unix_bound_key`) that name a file, by the file's
        /// path: such a key is made again from the path on restore.
        21 => unix_paths: Vec<(String, UnixKeyImage)>,
    }
}

record! {
    pub struct NetworkTopologyImage {
        1 => last_index: i32,
        2 => links: Vec<EthernetImage>,
        3 => routes: Vec<RouteImage>,
    }
}

record! {
    pub struct EthernetImage {
        1 => index: i32,
        2 => netns: u32,
        3 => name: String,
        /// Peer index for a veth, zero for a bridge.
        4 => peer: i32,
        /// Bridge index for a member port, zero otherwise.
        5 => master: i32,
        6 => mac: Bytes,
        7 => up: bool,
        8 => mtu: u32,
        9 => txqlen: u32,
        /// Four or sixteen address bytes and prefix length.
        10 => addresses: Vec<(Bytes, u8)>,
    }
}

record! {
    pub struct RouteImage {
        1 => index: i32,
        2 => destination: (Bytes, u8),
        3 => gateway: Option<Bytes>,
    }
}

record! {
    /// One socket.
    pub struct SockImage {
        /// `AF_*`.
        1 => domain: u16,
        /// `idle`, `listener`, `pair` (a connection, both ends), `dgram`,
        /// `netlink`, or `host` (a connection bridged to the host: restored
        /// reset).
        2 => kind: String,
        3 => netns: u32,
        4 => nonblock: bool,
        5 => opts: SockOptsImage,
        /// Open references (descriptors) while it isn't a connection.
        6 => refs: u64,
        7 => edge_seq: u64,
        8 => last_event: u64,
        9 => seqpacket: bool,
        /// `idle`: the address it's bound to; `listener`: the one it listens on.
        10 => addr: Option<AddrImage>,
        /// `listener`: the connections waiting for `accept` (slots).
        11 => backlog: Vec<u64>,
        /// `listener`: who called `listen`.
        12 => cred: Option<CredImage>,
        13 => pair: Option<PairImage>,
        14 => dgram: Option<DgramImage>,
        15 => netlink: Option<NetlinkImage>,
        16 => host: Option<HostSockImage>,
        // Keys 20-29: `AF_UNIX` (area ipc).
        /// References of each end that are `SCM_RIGHTS` descriptors in
        /// flight.
        20 => inflight: Vec<u64>,
        /// The `AF_UNIX` name it's bound to, as given (an abstract one with
        /// its leading NUL), and the routing key it's bound under.
        21 => unix_name: Option<String>,
        22 => unix_bound_key: Option<String>,
        /// `SO_PASSRIGHTS` turned off, per end.
        23 => rights_off: Vec<bool>,
    }
}

record! {
    /// A socket's options (`setsockopt`) and pending error.
    pub struct SockOptsImage {
        1 => reuseaddr: bool,
        2 => reuseport: bool,
        3 => keepalive: bool,
        4 => broadcast: bool,
        5 => nodelay: bool,
        6 => v6only: bool,
        7 => linger_on: bool,
        8 => linger_secs: i32,
        /// `SO_RCVTIMEO`/`SO_SNDTIMEO`: `struct timeval`, as set.
        9 => rcvtimeo: Bytes,
        10 => sndtimeo: Bytes,
        11 => rcvbuf: u32,
        12 => sndbuf: u32,
        13 => tos: u32,
        /// `SO_ERROR`.
        14 => error: i32,
        /// Every other option set, by `[level, optname]`, as set.
        15 => extra: Vec<(Vec<u64>, Bytes)>,
    }
}

record! {
    /// A socket address: an `AF_UNIX` name, or an inet one.
    pub struct AddrImage {
        1 => unix: Option<String>,
        2 => inet: Option<InetImage>,
    }
}

record! {
    /// An `AF_INET`/`AF_INET6` address and port.
    pub struct InetImage {
        1 => v6: bool,
        2 => port: u16,
        /// 16 bytes (an IPv4 address in the first 4).
        3 => ip: Bytes,
    }
}

record! {
    /// The process a socket's peer credentials name.
    pub struct CredImage {
        1 => pid: i32,
        2 => uid: u32,
        3 => gid: u32,
        /// It names a process (a pidfd can be made for it: `SO_PEERPIDFD`,
        /// `SCM_PIDFD`); older snapshots: no.
        20 => has_process: bool,
    }
}

record! {
    /// A connection inside the machine: both ends, each field a pair
    /// `[end 0, end 1]` (end 0 connected, end 1 accepted).
    pub struct PairImage {
        /// What's queued toward each end.
        1 => to: Vec<Bytes>,
        2 => refs: Vec<u64>,
        3 => shut_wr: Vec<bool>,
        4 => shut_rd: Vec<bool>,
        5 => nonblock: Vec<bool>,
        6 => addrs: Vec<Option<InetImage>>,
        7 => v6_view: Vec<bool>,
        8 => connect_pending: Vec<bool>,
        9 => cred: Vec<CredImage>,
        10 => sender: Vec<CredImage>,
        /// For a connection across veth peers. Otherwise both ends are
        /// in the socket's namespace.
        11 => accepting_netns: Option<u32>,
        // Keys 20-29: `AF_UNIX` (area ipc).
        /// `SCM_RIGHTS` groups riding each end's data: bytes queued ahead
        /// of each group, and its descriptors.
        20 => scm: Vec<Vec<(u64, Vec<FdImage>)>>,
        /// `SOCK_SEQPACKET`: each end's queued messages (length, carries
        /// the next `scm` group); `None` for a byte stream.
        21 => msgs: Option<Vec<Vec<(u64, bool)>>>,
    }
}

record! {
    /// A datagram socket (UDP, ICMP).
    pub struct DgramImage {
        1 => local: Option<InetImage>,
        2 => peer: Option<InetImage>,
        3 => queue: Vec<DatagramImage>,
        4 => queued_bytes: u64,
        /// It had a host socket (egress): one is opened afresh on restore
        /// (on another host port; what was in flight is lost, as UDP allows).
        5 => host: bool,
        /// An ICMP socket: raw, and its echo identifier.
        6 => icmp: Option<(bool, u16)>,
        /// Multicast groups joined.
        7 => groups: Vec<InetImage>,
        /// Connected UDP endpoints, preserving each peer's wire port.
        8 => tunnel: Option<TunnelUdpImage>,
        /// Local update only. The UDP socket(s) arrive out of band.
        9 => handoff: Option<NativeUdpImage>,
        // Keys 20-29: `AF_UNIX` (area ipc).
        /// The socket an `AF_UNIX` one is connected to (its slot).
        20 => pair_peer: Option<u64>,
        /// A `socketpair`'s maker, for `SO_PEERCRED`.
        21 => peer_cred: Option<CredImage>,
    }
}

record! {
    /// A queued datagram.
    pub struct DatagramImage {
        1 => from: AddrImage,
        2 => payload: Bytes,
        // Keys 20-29: `AF_UNIX` (area ipc).
        /// `SCM_RIGHTS` descriptors in flight with it.
        20 => fds: Vec<FdImage>,
        /// `SCM_CREDENTIALS` it carries.
        21 => cred: Option<CredImage>,
    }
}

record! {
    /// An `AF_NETLINK` socket.
    pub struct NetlinkImage {
        1 => pid: u32,
        2 => sotype: u64,
        3 => protocol: u64,
        /// Replies not read yet.
        4 => queue: Vec<Bytes>,
    }
}

record! {
    /// An external connection. Native host sockets reset on restore.
    /// A packet tunnel can carry its TCP state with the guest.
    pub struct HostSockImage {
        1 => peer: InetImage,
        2 => wr_shut: bool,
        3 => nonblock: bool,
        4 => connecting: bool,
        /// Received, not read yet by the guest.
        5 => unread: Bytes,
        6 => tunnel: Option<TunnelTcpImage>,
        /// Local update only. The TCP socket arrives out of band.
        7 => handoff: Option<NativeTcpImage>,
        /// A connection already reset before a local update has no socket.
        8 => handoff_reset: bool,
    }
}

record! {
    pub struct NativeTcpImage {
        1 => local: String,
        2 => peer: String,
        /// The same DNS, HTTP and TLS wrappers as for packet tunnels.
        3 => filters: TunnelTcpImage,
    }
}

record! {
    pub struct NativeUdpImage {
        /// Addresses in descriptor order (IPv4, then IPv6 if opened).
        1 => local: Vec<String>,
        2 => filters: TunnelUdpImage,
    }
}

record! {
    /// State outside pktkit's TCP streams, including packets awaiting delivery.
    pub struct TunnelImage {
        /// No MTU means the link was down.
        1 => mtu: Option<u16>,
        2 => ipv4: Option<(Bytes, u8)>,
        3 => ipv6: Option<(Bytes, u8)>,
        4 => ip_id: u16,
        5 => outbound: Vec<Bytes>,
    }
}

record! {
    pub struct TunnelTcpImage {
        /// Opaque pktkit TcpConn checkpoint with its own version and checksum.
        1 => stream: Bytes,
        /// What a readiness probe had already consumed.
        2 => pending: Bytes,
        3 => eof: bool,
        /// The outer DNS interceptor, then any inner allowlist filter.
        4 => dns: Option<DnsStreamImage>,
        5 => filter: Option<DnsStreamImage>,
        6 => named: Option<NamedStreamImage>,
    }
}

record! {
    pub struct DnsStreamImage {
        1 => from_guest: Bytes,
        2 => to_up: Bytes,
        3 => from_up: Bytes,
        4 => to_guest: Bytes,
        5 => raw: bool,
        6 => up_eof: bool,
        7 => shut: u8,
        8 => pending: Vec<(u16, String)>,
    }
}

record! {
    pub struct NamedStreamImage {
        /// Sniffing, allowed, or a state of HTTP/1 request framing.
        1 => phase: String,
        2 => remaining: u64,
        3 => held: Bytes,
        4 => queued: Bytes,
    }
}

record! {
    pub struct TunnelUdpImage {
        /// Remote endpoint in the guest's family and our local wire port.
        1 => peers: Vec<(InetImage, u16)>,
        /// DNS queries awaiting answers on an allowlisted connection.
        2 => pending: Vec<(u16, String)>,
        /// Synthetic answers held in the DNS interceptor.
        3 => answers: Vec<(InetImage, Bytes)>,
    }
}

record! {
    /// The egress backend ([`crate::kernel::egress::EgressState`]).
    pub struct EgressImage {
        /// `host` or `pktkit` for nixvm's own, empty for an embedder's backend.
        1 => backend: String,
        /// The allowlist over it: its patterns, and whether it lets through
        /// connections that name no host.
        2 => allowlist: Option<(Vec<String>, bool)>,
        /// What allowed names resolved to.
        3 => remembered: Vec<RememberedImage>,
    }
}

record! {
    /// An address an allowed name resolved to.
    pub struct RememberedImage {
        1 => name: String,
        /// 4 or 16 bytes.
        2 => addr: Bytes,
        3 => expires_in_ns: u64,
        4 => used_ago_ns: u64,
    }
}

// ---- Area memory (docs/snapshot.md, § 6 Memory) ----------------------------

/// The [`MemoryImage`]'s `compat`.
pub const MEMORY_COMPAT: u32 = 1;

record! {
    /// What the address spaces map besides private anonymous memory — file
    /// mappings, shared memory — the shared-memory filesystems (memfds,
    /// `/dev/shm`), and the address spaces' memory policies. Chunk
    /// [`super::kind::MEMORY`], written only when any of it is there; its
    /// objects' pages follow in [`ObjPages`] chunks.
    pub struct MemoryImage {
        0 => compat: u32,
        /// The objects mappings map, referred to by index.
        1 => objs: Vec<MemObjImage>,
        /// Per address space (by its index in `MachineImage::spaces`).
        2 => spaces: Vec<SpaceMemImage>,
        /// Shared-memory filesystems, whose files' contents are objects.
        3 => shm_fs: Vec<ShmFsImage>,
    }
}

record! {
    /// One object pages are mapped from.
    pub struct MemObjImage {
        /// `anon`: shared anonymous memory (`MAP_SHARED|MAP_ANONYMOUS`), its
        /// pages all there is; `shm`: a file of a shared-memory filesystem
        /// (`fs`, `ino`), its pages its contents; `file`: the page cache of
        /// the file at `path`.
        1 => kind: String,
        2 => path: String,
        /// Its size in bytes.
        3 => size: u64,
        /// `shm`: the filesystem (index into `MemoryImage::shm_fs`) and the
        /// file's inode there.
        4 => fs: u32,
        5 => ino: u64,
        /// `file`: a mapping may have stored into the pages, so those held
        /// follow (they are newer than the file's own).
        6 => dirty: bool,
    }
}

record! {
    /// An address space's file mappings and memory policies.
    pub struct SpaceMemImage {
        /// Its index in `MachineImage::spaces`.
        1 => space: u32,
        2 => vmas: Vec<VmaImage>,
        /// Writable shared mappings of files kept elsewhere, written back on
        /// `munmap`/`msync`/exit.
        3 => shared_maps: Vec<SharedMapImage>,
        /// `MADV_DONTFORK` (1) / `MADV_WIPEONFORK` (2) pages: address, policy.
        /// What older versions wrote, a page at a time; read still.
        4 => fork_policy: Vec<(u64, u32)>,
        /// `mlock`ed ranges `[start, end)`.
        5 => locked: Vec<(u64, u64)>,
        /// `mlockall(MCL_FUTURE)`.
        6 => lock_future: bool,
        /// `membarrier` registrations (`MEMBARRIER_CMD_REGISTER_*` bits).
        7 => membarrier: u64,
        /// `mseal`ed ranges `[start, end)`.
        8 => sealed: Vec<(u64, u64)>,
        /// `MADV_DONTFORK` (1) / `MADV_WIPEONFORK` (2) ranges: `[start, end)`,
        /// policy. A range each, so advice over a reservation is one entry.
        9 => fork_ranges: Vec<((u64, u64), u32)>,
    }
}

record! {
    /// One file mapping.
    pub struct VmaImage {
        1 => start: u64,
        2 => pages: u64,
        /// The object (index into `MemoryImage::objs`).
        3 => obj: u32,
        /// The object's page it starts at.
        4 => pgoff: u64,
        5 => shared: bool,
        /// Could be made writable (`VM_MAYWRITE`).
        6 => maywrite: bool,
        /// What `/proc/<pid>/maps` calls it, with its device and inode.
        7 => name: String,
        8 => dev: u64,
        9 => ino: u64,
    }
}

record! {
    /// A writable shared file mapping's write-back.
    pub struct SharedMapImage {
        1 => base: u64,
        2 => len: u64,
        3 => path: String,
        4 => offset: u64,
    }
}

record! {
    /// A shared-memory filesystem: its nodes (as an [`FsTree`]'s), each
    /// file's contents an object (a [`MemObjImage`] of kind `shm`).
    pub struct ShmFsImage {
        /// `global` (where memfds live) or `devshm` (`/dev/shm` of the
        /// devtmpfs mounted at `point`).
        1 => which: String,
        2 => point: String,
        3 => nodes: Vec<FsNode>,
        4 => next_inode: u64,
    }
}

record! {
    /// Pages of an object, from byte `offset` (whole pages; a page not given
    /// is a hole, or for a `file` object the file's own). Chunk
    /// [`super::kind::OBJ_PAGES`].
    pub struct ObjPages {
        1 => obj: u32,
        2 => offset: u64,
        3 => data: Bytes,
    }
}

record! {
    /// Private pages whose contents are those of pages written before:
    /// restored sharing them copy-on-write, as a fork leaves them. Chunk
    /// [`super::kind::PAGE_REFS`].
    pub struct PageRefs {
        1 => refs: Vec<PageRefImage>,
    }
}

record! {
    /// `pages` pages at `addr` of address space `space` hold what those at
    /// `src_addr` of `src_space` do.
    pub struct PageRefImage {
        1 => space: u32,
        2 => addr: u64,
        3 => src_space: u32,
        4 => src_addr: u64,
        5 => pages: u64,
    }
}

// ---- Area files (docs/snapshot.md, § 6 Descriptors and files) --------------

/// The [`FilesImage`]'s `compat`.
pub const FILES_COMPAT: u32 = 1;

record! {
    /// Descriptor attributes, unlinked-but-open files, locks and seals.
    /// Chunk [`super::kind::FILES`], written only when any is there.
    pub struct FilesImage {
        0 => compat: u32,
        1 => fd_meta: Vec<FdMetaImage>,
        /// The hidden names of open files that were unlinked (their contents
        /// are in their filesystems' trees).
        2 => orphans: Vec<String>,
        /// The counter hidden names and shared-memory inodes are made from.
        3 => orphan_seq: u64,
        4 => records: Vec<RecLockImage>,
        5 => flocks: Vec<FlockImage>,
        /// memfd seals by the memfd's path.
        6 => seals: Vec<(String, u32)>,
        /// The `orphans` (by index) `linkat` can't give a name: all but those
        /// `O_TMPFILE` made. A snapshot from before this key says it of none.
        7 => nameless: Vec<u64>,
        /// What each of the `orphans` was called last (empty: never anything,
        /// or a snapshot from before this key), for `/proc` to say.
        8 => names: Vec<String>,
        /// The OFD locks and `flock`s opens of directories hold, their `ofd`
        /// a [`FdImage::dir_open`]. (An older nixvm, which let every one be
        /// taken, restores without them.)
        9 => dir_records: Vec<RecLockImage>,
        10 => dir_flocks: Vec<FlockImage>,
    }
}

record! {
    /// A descriptor's `fcntl` attributes.
    pub struct FdMetaImage {
        /// Its table (index into `MachineImage::fd_tables`) and number.
        1 => table: u32,
        2 => fd: i32,
        /// `F_SETOWN_EX`: type and id.
        3 => owner_type: i32,
        4 => owner: i32,
        5 => sig: i32,
        6 => lease: i32,
        7 => notify: u64,
        8 => rw_hint: u64,
    }
}

record! {
    /// A POSIX record lock or an OFD lock, on the file with inode `ino` of
    /// the filesystem mounted at `point`.
    pub struct RecLockImage {
        1 => point: String,
        2 => ino: u64,
        /// A POSIX lock's thread group.
        3 => process: i32,
        /// An OFD lock's open file description (index into
        /// `MachineImage::ofds`).
        4 => ofd: Option<u64>,
        5 => write: bool,
        6 => start: u64,
        7 => end: u64,
        /// The pid `F_GETLK` reports.
        8 => pid: i32,
        /// The filesystem (an [`FsTree::index`]), which `point` alone
        /// doesn't tell where another is mounted over it or in another mount
        /// namespace; `None`: the one memfds live in, or an older snapshot's.
        9 => fs: Option<u32>,
    }
}

record! {
    /// A `flock` lock, held by an open file description.
    pub struct FlockImage {
        1 => point: String,
        2 => ino: u64,
        3 => ofd: u64,
        4 => exclusive: bool,
        /// As [`RecLockImage`]'s.
        5 => fs: Option<u32>,
    }
}

/// The highest [`TaskStateImage`] `compat` understood. Level 2 holds what
/// an older nixvm would restore wrongly: a task parked in `futex_waitv`, on
/// a PI futex, or requeued onto a word it didn't name
/// ([`FutexStateImage`]); a seccomp user-notification listener
/// ([`SeccompListenerImage`]) and what tasks wait on there. A snapshot
/// with none of that is written at level 1.
pub const TASK_STATE_COMPAT: u32 = 2;

record! {
    /// What tasks hold beyond [`TaskImage`]: timers, `prctl` settings,
    /// seccomp, ptrace and debug registers (areas core, debug, security).
    /// Its own critical chunk ([`super::container::kind::TASK_STATE`]),
    /// right after the machine state and written only when some task has any
    /// of it: an older nixvm, which would drop it (a seccomp filter, a
    /// tracer's stop), refuses such a snapshot instead.
    pub struct TaskStateImage {
        0 => compat: u32,
        /// By task, for the tasks with any of it.
        1 => tasks: Vec<TaskExtraImage>,
        /// Seccomp filters, by index (tasks list theirs, oldest first): one
        /// entry per filter, however many tasks it applies to.
        2 => seccomp_filters: Vec<SeccompFilterImage>,
        /// `ITIMER_VIRTUAL` and `ITIMER_PROF` of the limit sets that have
        /// one armed (by index into `MachineImage::rlimits`).
        3 => itimers: Vec<ItimersImage>,
        /// `/proc/sys/kernel/seccomp/actions_logged` (`SECCOMP_LOG_*`
        /// bits), if changed.
        4 => seccomp_logged: Option<u32>,
        /// Seccomp user-notification listeners, by index: what filters,
        /// `seccomp-notify` descriptors ([`FdImage::index`]) and waiting
        /// tasks name.
        5 => seccomp_listeners: Vec<SeccompListenerImage>,
    }
}

record! {
    /// One task's state in a [`TaskStateImage`].
    pub struct TaskExtraImage {
        1 => pid: i32,
        /// `prctl` settings; `None`: the defaults.
        2 => prctl: Option<PrctlImage>,
        /// `set_mempolicy`: mode and node mask.
        3 => mempolicy: (u32, u64),
        /// `ioprio_set`.
        4 => ioprio: u32,
        /// POSIX timers it holds.
        5 => ptimers: Vec<PtimerImage>,
        /// A `clock_nanosleep` on a CPU clock in progress: the CPU time
        /// (ns, on the clock it sleeps on) it waits for.
        6 => cpu_sleep: Option<u128>,
        /// What `restart_syscall` resumes: a sleep a signal cut short.
        7 => restart_block: Option<RestartBlockImage>,
        /// Stopped in signal delivery on its way back to user mode: delivery
        /// carries on once it's continued.
        8 => signal_resume: bool,
        9 => seccomp: Option<SeccompImage>,
        /// Traced: its tracer, options and the stop it's in.
        10 => ptrace: Option<PtraceImage>,
        /// The x86 debug registers a debugger set for it.
        11 => debugregs: Option<DebugRegsImage>,
        /// A futex wait the restart record's `futex` (a `FUTEX_WAIT` on a
        /// word of its own address space) can't hold.
        12 => futex: Option<FutexStateImage>,
        /// A memory cgroup's out-of-memory kill picked it: the `SIGKILL`
        /// pending for it is that kill.
        13 => oom_victim: bool,
    }
}

record! {
    /// A futex word a task is parked on, as the guest could name it.
    pub struct FutexWordImage {
        /// On a page shared between address spaces (keyed by the page, as a
        /// process-shared futex is): `space` and `addr` are one place it's
        /// mapped. Otherwise it's private to the waiter's address space
        /// (keyed by `addr` there), and `space` is that one.
        1 => shared: bool,
        /// An address space (index into `MachineImage::spaces`).
        2 => space: u32,
        3 => addr: u64,
    }
}

record! {
    /// What a task blocked in a futex call is parked on, beyond
    /// [`RestartImage::futex`]. Whether a wake already picked it is
    /// [`RestartImage::futex_woken`], its timeout
    /// [`RestartImage::timeout_left_ns`].
    pub struct FutexStateImage {
        /// A `FUTEX_WAIT` parked on a word of shared memory, where its call
        /// put it or a requeue moved it: the word and the wait's bitset.
        1 => wait: Option<(FutexWordImage, u32)>,
        /// … and that word isn't the one its call names (it was requeued):
        /// issued again, the call stays parked there.
        2 => requeued: bool,
        /// `futex_waitv`: every word it's parked on, in the call's order.
        3 => waitv: Vec<FutexWordImage>,
        /// … and the index of the one a wake picked, which the call returns.
        4 => waitv_woken: u32,
        /// A `FUTEX_LOCK_PI` wait: the lock word (its owner and waiters bit
        /// are in the word itself, in the guest's memory).
        5 => pi: Option<FutexWordImage>,
    }
}

record! {
    /// A task's `prctl` settings.
    pub struct PrctlImage {
        1 => timerslack: u64,
        2 => child_subreaper: bool,
        3 => thp_disable: bool,
        4 => mce_kill: u64,
        5 => io_flusher: bool,
        6 => mdwe: u64,
        7 => memory_merge: bool,
        8 => tsc: u64,
    }
}

record! {
    /// One POSIX timer (`timer_create`).
    pub struct PtimerImage {
        1 => id: i32,
        2 => tgid: i32,
        3 => clock: i64,
        /// `SIGEV_SIGNAL`, `SIGEV_NONE` or `SIGEV_THREAD_ID`.
        4 => notify: i32,
        5 => signo: u32,
        6 => value: u64,
        /// Armed on a wall or monotonic clock: ns left to its expiry.
        7 => left_ns: Option<u64>,
        8 => interval_ns: u64,
        9 => overrun_last: i32,
        10 => overrun_pending: i32,
        /// A `SIGEV_THREAD_ID` timer whose thread has exited.
        11 => orphaned: bool,
        /// On a CPU clock.
        12 => cpu: Option<CpuTimerImage>,
        /// Armed with `TIMER_ABSTIME` on a wall clock: its expiry, in ns
        /// since the epoch, kept as a wall time across a restore (an older
        /// snapshot's, or a relative timer's: none, `left_ns` counts).
        13 => wall_ns: Option<u64>,
    }
}

record! {
    /// A POSIX timer's place on a CPU clock.
    pub struct CpuTimerImage {
        /// A thread's clock (else its process's).
        1 => thread: bool,
        /// That thread's or process's id.
        2 => of: i32,
        /// The clock's process's limit set (`MachineImage::rlimits`).
        3 => rlimits: u32,
        /// Expirations not turned into a signal yet.
        4 => fired: u32,
        /// It has been set: queued on the clock with the fields below.
        5 => queued: bool,
        /// Its expiry, absolute on the clock's CPU time (0: none).
        6 => expires: u64,
        7 => interval: u64,
        8 => armed: bool,
        9 => sigev_none: bool,
    }
}

record! {
    /// A limit set's CPU itimers.
    pub struct ItimersImage {
        /// Index into `MachineImage::rlimits`.
        1 => rlimits: u32,
        /// `ITIMER_VIRTUAL`, `ITIMER_PROF`: expiry on the process's CPU
        /// time (0: none), and interval.
        2 => timers: Vec<(u64, u64)>,
    }
}

record! {
    /// What `restart_syscall` resumes.
    pub struct RestartBlockImage {
        /// ns left of the sleep.
        1 => left_ns: u64,
        /// The call: number, whether AArch32's table (0 or 1), then its six
        /// arguments.
        2 => call: Option<Vec<u64>>,
    }
}

record! {
    /// A task's seccomp state.
    pub struct SeccompImage {
        /// 0 none, 1 strict, 2 filter.
        1 => mode: u32,
        /// Its filters, oldest first (indexes into
        /// `TaskStateImage::seccomp_filters`).
        2 => filters: Vec<u32>,
        /// Filters ever attached (`Seccomp_filters:`).
        3 => count: u32,
        4 => synced: u64,
        /// The notification its blocked call waits on an answer to.
        5 => wait: Option<SeccompWaitImage>,
        /// The `SECCOMP_IOCTL_NOTIF_ADDFD` its blocked call waits on:
        /// the listener and the request's key there.
        6 => addfd: Option<(u32, u64)>,
        /// Its blocked call was let through by a supervisor's
        /// `SECCOMP_USER_NOTIF_FLAG_CONTINUE`: issued again, it isn't
        /// filtered again.
        7 => continued: bool,
    }
}

record! {
    /// The notification a task's blocked call waits on.
    pub struct SeccompWaitImage {
        /// Index into `TaskStateImage::seccomp_listeners`.
        1 => listener: u32,
        /// The notification's id there.
        2 => id: u64,
        /// Its filter is `WAIT_KILLABLE_RECV`...
        3 => killable: bool,
        /// ... and the supervisor has received it: only a fatal signal
        /// interrupts the wait.
        4 => killable_now: bool,
    }
}

record! {
    /// A filter's user-notification listener
    /// (`SECCOMP_FILTER_FLAG_NEW_LISTENER`): its queue.
    pub struct SeccompListenerImage {
        /// The id its next notification gets.
        1 => next_id: u64,
        /// The key its next `ADDFD` request gets.
        2 => next_key: u64,
        /// `SECCOMP_IOCTL_NOTIF_SET_FLAGS`.
        3 => flags: u64,
        /// Its last descriptor was closed.
        4 => detached: bool,
        /// Notifications in flight, oldest first.
        5 => notifs: Vec<SeccompNotifImage>,
        /// What the `ADDFD`s of notifications that are gone came to, by
        /// key, for their supervisors to collect.
        6 => done: Vec<(u64, i64)>,
    }
}

record! {
    /// One notification in flight (`struct seccomp_knotif`).
    pub struct SeccompNotifImage {
        1 => id: u64,
        /// The waiting task.
        2 => tid: i32,
        /// Its `struct seccomp_data` (64 bytes).
        3 => data: Bytes,
        /// 0: no supervisor has received it; 1: one has; 2: answered.
        4 => state: u32,
        /// The answer: `val`, `error`, `flags`.
        5 => val: i64,
        6 => error: i32,
        7 => flags: u32,
        /// `ADDFD` requests queued for the task, oldest first.
        8 => addfd: Vec<SeccompAddfdImage>,
    }
}

record! {
    /// One `SECCOMP_IOCTL_NOTIF_ADDFD` request.
    pub struct SeccompAddfdImage {
        1 => key: u64,
        /// The descriptor to install, until the task has taken it (its
        /// `fd` and `cloexec` unused).
        2 => file: Option<FdImage>,
        /// `SECCOMP_ADDFD_FLAG_SETFD`, at `newfd`.
        3 => setfd: bool,
        4 => newfd: u32,
        5 => cloexec: bool,
        /// `SECCOMP_ADDFD_FLAG_SEND`.
        6 => send: bool,
        /// What the ioctl returns, once the task has handled it.
        7 => ret: Option<i64>,
    }
}

record! {
    /// One seccomp filter.
    pub struct SeccompFilterImage {
        /// The classic-BPF program, as `struct sock_filter`s (8 bytes each,
        /// little-endian).
        1 => prog: Bytes,
        /// `SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV`.
        2 => wait_killable: bool,
        /// Its user-notification listener (index into
        /// `TaskStateImage::seccomp_listeners`), if it was installed with
        /// `SECCOMP_FILTER_FLAG_NEW_LISTENER`.
        3 => listener: Option<u32>,
    }
}

record! {
    /// A ptrace stop.
    pub struct PtraceStopImage {
        /// `signal`, `entry`, `exit`, `seccomp`, `event`, `group`.
        1 => kind: String,
        2 => sig: u32,
        3 => event: u32,
        /// `before` (in a call that hasn't run), `done` (its result not
        /// written back yet), `user`.
        4 => phase: String,
        5 => reported: bool,
    }
}

record! {
    /// A task's ptrace state: who traces it, the stop it's in, and how far
    /// the system call it stopped in got (the call itself is issued again,
    /// as any blocked call is, and picks up there).
    pub struct PtraceImage {
        1 => tracer: i32,
        2 => options: u32,
        3 => seized: bool,
        4 => syscall_trace: bool,
        5 => stop: Option<PtraceStopImage>,
        6 => queued: Option<PtraceStopImage>,
        /// The registers at the stop, in the ptrace user layout.
        7 => regs: Vec<u64>,
        8 => a64_nr: u64,
        /// `[regs_dirty, apply_gprs, apply_user, apply_fp, apply_tls,
        /// compat, aarch32, step, step_at_return, interrupt, notify,
        /// listening, stop_dequeued, sc_entered, sc_seccomp_done,
        /// sc_exit_done, exit_event_done, exit_reported, step_at_exit,
        /// apply_pauth]`.
        9 => flags: Vec<bool>,
        10 => ret_regs: Option<Vec<u64>>,
        11 => event_msg: u64,
        12 => siginfo: Bytes,
        /// The FP/SIMD registers at the stop (the standard `XSAVE` layout).
        13 => fp: Bytes,
        14 => tls: Vec<u64>,
        15 => orig_x0: u64,
        16 => set_tls: Option<u64>,
        /// aarch64: where the call restarts, where it returns to, and the
        /// `-ERESTART*` it returned.
        17 => restart: Option<Vec<u64>>,
        18 => group_stop: u32,
        /// A signal passed on to deliver: its number and siginfo.
        19 => inject: Option<(u64, QueuedSigImage)>,
        20 => sc_nr: Option<u64>,
        21 => skip_ret: u64,
        22 => sc_result: Option<i64>,
        23 => pending_event: Option<(u32, u64)>,
        24 => seccomp_trace: Option<u32>,
        25 => execed: Option<i32>,
        26 => ret_nr: Option<(u64, bool)>,
        /// aarch64: the task's pointer-authentication keys at the stop, as
        /// its tracer sees and edits them ([`CpuImage::pauth`]'s layout;
        /// the task runs with them once resumed if `apply_pauth` is set).
        30 => pauth: Option<Vec<u64>>,
    }
}

record! {
    /// x86 debug registers (`u_debugreg`).
    pub struct DebugRegsImage {
        /// `DR0..DR3`: `[addr, len, type, disabled]`, once written.
        1 => bps: Vec<Option<Vec<u64>>>,
        2 => virtual_dr6: u64,
        3 => dr7: u64,
    }
}

// ---- Area ipc: IPC and event descriptors ----

record! {
    /// A filesystem node, as a mount point and an inode number there: its
    /// device-and-inode identity in terms that survive a restore.
    pub struct NodeImage {
        1 => mount: String,
        2 => ino: u64,
    }
}

record! {
    /// One `open` of a named FIFO (shared by its `dup`s).
    pub struct FifoOpenImage {
        1 => node: NodeImage,
        2 => nonblock: bool,
        3 => rdwr: bool,
    }
}

record! {
    /// A named-FIFO `open` waiting for its other end: the FIFO's pipe (index
    /// into `MachineImage::pipes`), whether it opens the write end, and the
    /// other end's open count when it began waiting.
    pub struct FifoWaitImage {
        1 => pipe: u64,
        2 => write: bool,
        3 => seen: u64,
    }
}

record! {
    /// An `eventfd`.
    pub struct EventFdImage {
        1 => count: u64,
        2 => semaphore: bool,
        3 => nonblock: bool,
        /// nixvm's `inotify` descriptor (a stub that never reports an
        /// event), not an eventfd.
        4 => inotify: bool,
    }
}

record! {
    /// A `timerfd`: its clock and, while armed, the time to its next
    /// expiration (re-armed relative to the restore, as timed waits are).
    pub struct TimerFdImage {
        /// The `clockid_t` it was made on (-1: none recorded).
        1 => clock: i32,
        2 => left_ns: Option<u64>,
        3 => interval_ns: u64,
        /// Expirations not read yet.
        4 => expirations: u64,
        5 => nonblock: bool,
        /// Armed with `TFD_TIMER_ABSTIME` on a wall clock: its expiry, in
        /// ns since the epoch, kept as a wall time across a restore.
        6 => wall_ns: Option<u64>,
        /// `TFD_TIMER_CANCEL_ON_SET` (with an absolute wall-clock time): a
        /// restore is a jump of the wall clock, which cancels it.
        7 => cancel_on_set: bool,
        /// Cancelled by a jump of the wall clock: reads fail with
        /// `ECANCELED` until it's set again.
        8 => canceled: bool,
        /// … and the cancel not reported by a read yet (it makes the timer
        /// readable).
        9 => cancel_pending: bool,
    }
}

record! {
    /// A `signalfd`.
    pub struct SignalFdImage {
        1 => mask: u64,
        2 => nonblock: bool,
    }
}

record! {
    /// A pidfd.
    pub struct PidfdImage {
        1 => pid: i32,
        2 => exited: bool,
        3 => nonblock: bool,
    }
}

record! {
    /// An `epoll` instance: its interest list.
    pub struct EpollImage {
        1 => watches: Vec<EpollWatchImage>,
    }
}

record! {
    /// One `epoll_ctl` registration.
    pub struct EpollWatchImage {
        /// The descriptor number watched, in the fd table of `owner`.
        1 => fd: i32,
        2 => events: u32,
        3 => data: u64,
        /// `EPOLLET`: the level the last scan saw.
        4 => last_level: u64,
        /// `EPOLLONESHOT` fired: off until re-armed.
        5 => disarmed: bool,
        6 => reported: u64,
        /// The thread group the descriptor number belongs to.
        7 => owner: i32,
    }
}

record! {
    /// Where an `AF_UNIX` name routes: an abstract name (kept as is) or a
    /// file's, found again by its path.
    pub struct UnixKeyImage {
        1 => raw: String,
        /// A name that's a file: its absolute path (the key is made again
        /// from it on restore).
        2 => path: String,
        /// The file itself, where that path no longer names it (it was
        /// renamed, or removed); an older nixvm goes by the path.
        3 => node: Option<NodeImage>,
    }
}

record! {
    /// The pseudo-terminals, and the console's terminal state.
    pub struct PtysImage {
        1 => ptys: Vec<PtyImage>,
        /// The console's `termios` and `winsize`, once looked at.
        2 => console: Option<(Bytes, Bytes)>,
    }
}

record! {
    /// One pseudo-terminal.
    pub struct PtyImage {
        /// `struct termios` (36 bytes) and `struct winsize` (8 bytes).
        1 => termios: Bytes,
        2 => winsize: Bytes,
        3 => locked: bool,
        /// Input ready for the slave, and the canonical line in progress.
        4 => input: Bytes,
        5 => canon: Bytes,
        /// Output ready for the master.
        6 => output: Bytes,
        7 => master_open: bool,
        8 => master_refs: u64,
        9 => slave_refs: u64,
        10 => master_nonblock: bool,
        11 => slave_nonblock: bool,
        12 => fg_pgrp: i32,
        /// The session it is the controlling terminal of (0: none).
        13 => session: i32,
        /// Length of each complete canonical line, including empty EOF records.
        14 => lines: Vec<u32>,
    }
}

record! {
    /// A POSIX message queue.
    pub struct MqueueImage {
        1 => slot: u64,
        /// Its name, while it has one.
        2 => name: Option<String>,
        /// Messages, highest priority first: `(priority, data)`.
        3 => msgs: Vec<(u32, Bytes)>,
        4 => maxmsg: u64,
        5 => msgsize: u64,
        6 => mode: u32,
        /// `mq_notify`: `[pid, signal, value]`.
        7 => notify: Option<Vec<u64>>,
        8 => uid: u32,
        9 => charge: u64,
    }
}

record! {
    /// The System V IPC namespace (shared memory is the memory area's).
    pub struct SysvImage {
        1 => msqs: Vec<SysvMsqImage>,
        2 => sems: Vec<SysvSemImage>,
        3 => next: u32,
        4 => removed: Vec<i32>,
        /// `SEM_UNDO` adjustments: `[tgid, semid, semnum, adj]`.
        5 => semadj: Vec<Vec<i64>>,
        /// Shared-memory segments (their pages follow in
        /// [`SysvShmPages`] chunks).
        6 => shms: Vec<SysvShmImage>,
    }
}

record! {
    /// A System V shared-memory segment.
    pub struct SysvShmImage {
        1 => id: i32,
        2 => perm: SysvPermImage,
        /// `shm_segsz`, and the pages it has.
        3 => size: u64,
        4 => pages: u64,
        /// `IPC_RMID` asked for: it goes with its last attachment.
        5 => removed: bool,
        /// `SHM_LOCK`ed.
        6 => locked: bool,
        /// `[atime, dtime, ctime]`.
        7 => times: Vec<i64>,
        8 => cpid: i32,
        9 => lpid: i32,
        10 => attaches: Vec<SysvAttachImage>,
    }
}

record! {
    /// Where a System V segment is attached.
    pub struct SysvAttachImage {
        /// The address space (index into `MachineImage::spaces`).
        1 => space: u32,
        2 => addr: u64,
        /// Not attached `SHM_RDONLY`.
        3 => maywrite: bool,
    }
}

record! {
    /// Pages of a System V shared-memory segment (a page not given is
    /// zeros). Chunk [`super::kind::SYSV_SHM_PAGES`].
    pub struct SysvShmPages {
        1 => id: i32,
        2 => offset: u64,
        3 => data: Bytes,
    }
}

record! {
    /// `struct ipc64_perm`.
    pub struct SysvPermImage {
        1 => key: i32,
        /// `[uid, gid, cuid, cgid, mode]`.
        2 => ids: Vec<u32>,
        3 => seq: u32,
        /// The IPC namespace it's in (area namespaces; a machine with
        /// another one than the initial has a `NAMESPACES` chunk, which an
        /// older nixvm refuses).
        4 => ns: u32,
    }
}

record! {
    /// A System V message queue.
    pub struct SysvMsqImage {
        1 => id: i32,
        2 => perm: SysvPermImage,
        /// `(type, data)`, oldest first.
        3 => msgs: Vec<(i64, Bytes)>,
        4 => qbytes: u64,
        /// `[stime, rtime, ctime]`.
        5 => times: Vec<i64>,
        6 => lspid: i32,
        7 => lrpid: i32,
    }
}

record! {
    /// A System V semaphore set.
    pub struct SysvSemImage {
        1 => id: i32,
        2 => perm: SysvPermImage,
        3 => vals: Vec<i32>,
        4 => pids: Vec<i32>,
        5 => otime: i64,
        6 => ctime: i64,
    }
}

/// The highest [`NsImage`] compatibility level understood. Level 2
/// requires restoring the cgroup hierarchy's device restrictions.
pub const NS_COMPAT: u32 = 2;

record! {
    /// Namespaces and cgroups (area namespaces), chunk
    /// [`super::kind::NAMESPACES`]: only when the machine has any beyond
    /// the initial ones, a mount table that isn't one plain list, or
    /// cgroups.
    pub struct NsImage {
        0 => compat: u32,
        /// The id the last new namespace got.
        1 => next_ns_id: u32,
        /// Each task's namespaces, by pid: cgroup, ipc, mnt, net, pid,
        /// pid_for_children, time, time_for_children, user, uts.
        2 => tasks: Vec<(i32, Vec<u32>)>,
        /// Hostname and domain name of every UTS namespace but the initial
        /// one ([`MachineImage::uts`]).
        3 => uts: Vec<(u32, (String, String))>,
        4 => pid_ns: Vec<PidNsImage>,
        5 => user_ns: Vec<UserNsImage>,
        /// The user namespace owning each namespace of another kind.
        6 => owners: Vec<(u32, u32)>,
        7 => time_ns: Vec<TimeNsImage>,
        /// Every mount of every mount namespace; empty: the one list of
        /// [`MachineImage::mounts`].
        8 => mounts: Vec<NsMountImage>,
        /// `pivot_root`s so far, the last peer group number, mounts
        /// detached so far.
        9 => mount_counters: Vec<u32>,
        10 => cgroups: Option<CgroupImage>,
    }
}

record! {
    /// A PID namespace below the initial one.
    pub struct PidNsImage {
        1 => id: u32,
        2 => parent: u32,
        /// Global id to the number it has here.
        3 => local: Vec<(i32, i32)>,
        /// The numbers gone tasks had here, by global id.
        4 => gone: Vec<(i32, i32)>,
        5 => next: i32,
        6 => init: Option<i32>,
        7 => dead: bool,
    }
}

record! {
    /// A user namespace below the initial one.
    pub struct UserNsImage {
        1 => id: u32,
        2 => parent: u32,
        /// `uid_map`, `gid_map` lines (inside, outside, count); `None`: not
        /// written yet.
        3 => uids: Option<Vec<Vec<u32>>>,
        4 => gids: Option<Vec<Vec<u32>>>,
        5 => setgroups_denied: bool,
        6 => creator: (u32, u32),
    }
}

record! {
    /// A time namespace's offsets (ns).
    pub struct TimeNsImage {
        1 => id: u32,
        2 => monotonic: i64,
        3 => boottime: i64,
        4 => entered: bool,
    }
}

record! {
    /// One mount of a mount namespace.
    pub struct NsMountImage {
        1 => ns: u32,
        2 => point: String,
        /// The filesystem (an [`FsTree::index`]): mounts of one share it.
        3 => fs: u32,
        /// Where in it the mount starts (a bind mount's source).
        4 => subdir: String,
        5 => guest: bool,
        6 => read_only: bool,
        7 => locked: bool,
        8 => pivot_side: u32,
        9 => peer: u32,
        10 => master: u32,
        11 => unbindable: bool,
        12 => lock_read_only: bool,
        13 => lock_from_master: bool,
    }
}

record! {
    /// The cgroup hierarchy.
    pub struct CgroupImage {
        1 => nodes: Vec<CgNodeImage>,
        2 => next_id: u32,
        /// Every task outside the root cgroup: its cgroup, and whether it
        /// hasn't exited.
        3 => members: Vec<(i32, (u32, bool))>,
        /// Each cgroup namespace's root.
        4 => ns_roots: Vec<(u32, u32)>,
    }
}

record! {
    /// One cgroup: its settings and counters. (Bandwidth periods start
    /// afresh on restore; memory use is what's charged from then on.)
    pub struct CgNodeImage {
        1 => id: u32,
        2 => name: String,
        3 => parent: Option<u32>,
        4 => subtree: u32,
        5 => threaded: bool,
        6 => pids_max: Option<u64>,
        7 => pids_events: u64,
        8 => shares: u64,
        9 => idle: bool,
        /// `cpu.max` quota and period, `cpu.max.burst` (µs).
        10 => cpu_max: (Option<u64>, (u64, u64)),
        /// `nr_periods`, `nr_throttled`, `throttled_ns`, `nr_bursts`,
        /// `burst_ns`.
        11 => cpu_stats: Vec<u64>,
        /// `memory.max`, `.high`, `.low`, `.min`.
        12 => memory: Vec<Option<u64>>,
        13 => oom_group: bool,
        14 => io_max: Vec<(u64, Vec<Option<u64>>)>,
        15 => io_weight: u64,
        16 => io_weight_dev: Vec<(u64, u64)>,
        17 => io_stat: Vec<(u64, Vec<u64>)>,
        18 => oom_events: Vec<u64>,
        19 => max_depth: Option<u64>,
        20 => max_descendants: Option<u64>,
        21 => freeze: bool,
        22 => tasks: u64,
        23 => live: u64,
        24 => dead_cpu_ns: u64,
        25 => owner: (u32, u32),
        26 => mtime: i64,
        /// First matching comparison wins, including the final default.
        27 => devices: Option<crate::fs::cgroupfs::DeviceFilter>,
    }
}

/// The highest [`SoundImage`] `compat` understood.
pub const SOUND_COMPAT: u32 = 1;

record! {
    /// The sound card (area sound): its streams, mixer and open files. Its
    /// own critical chunk ([`super::container::kind::SOUND`]), written only
    /// when the machine has a card: an older nixvm, which would restore the
    /// machine without one, refuses such a snapshot instead.
    pub struct SoundImage {
        0 => compat: u32,
        /// The substreams: playback, then capture.
        1 => streams: Vec<SndStreamImage>,
        /// The mixer's volumes (0 to 100): playback left and right, then
        /// capture left and right.
        2 => volume: Vec<u32>,
        /// Its switches, in the same order.
        3 => on: Vec<bool>,
        /// The open files of the control device, by index: what `snd-ctl`
        /// descriptors ([`FdImage::index`]) name.
        4 => ctls: Vec<SndCtlImage>,
        /// Those of the PCM devices (`snd-pcm` descriptors).
        5 => pcms: Vec<SndPcmFileImage>,
        /// Those of the timer device (`snd-timer` descriptors).
        6 => timers: Vec<SndTimerImage>,
        /// The id the next open file gets.
        7 => next_id: u64,
        /// What played and no frontend has taken yet.
        8 => played: Option<SndRingImage>,
        /// What a frontend sent to record and the capture stream hasn't
        /// taken yet.
        9 => recording: Option<SndRingImage>,
    }
}

record! {
    /// One substream of the PCM device.
    pub struct SndStreamImage {
        /// The id of the open file that has it.
        1 => owner: Option<u64>,
        /// `SNDRV_PCM_STATE_*`.
        2 => state: u32,
        /// The clock of its timestamps (`SNDRV_PCM_TSTAMP_TYPE_*`).
        3 => tstamp_type: u32,
        /// Once `HW_PARAMS` set it up.
        4 => rt: Option<SndRuntimeImage>,
    }
}

record! {
    /// A configured stream: its hardware and software parameters, its
    /// buffer and its pointers.
    pub struct SndRuntimeImage {
        /// `SNDRV_PCM_ACCESS_*`, `SNDRV_PCM_FORMAT_*`.
        1 => access: u32,
        2 => format: u32,
        3 => channels: u32,
        4 => rate: u32,
        /// In frames.
        5 => period_size: u64,
        6 => buffer_size: u64,
        /// The buffer (what an `mmap` of the device maps): index into
        /// `MemoryImage::objs`, its pages there.
        7 => buf: u32,
        /// Where the pointers wrap, as the task sees them.
        8 => boundary: u64,
        // Software parameters.
        9 => tstamp_mode: u32,
        10 => avail_min: u64,
        11 => start_threshold: u64,
        12 => stop_threshold: u64,
        13 => silence_threshold: u64,
        14 => silence_size: u64,
        15 => period_step: u32,
        /// The pointers, in frames since the stream was set up (not
        /// wrapped).
        16 => hw_ptr: u64,
        17 => appl_ptr: u64,
        /// The clock of a running stream: its hardware pointer was
        /// `base_pos` at `base_ns` and runs on from there at the stream's
        /// rate. Times here are the guest's `CLOCK_MONOTONIC`, in
        /// nanoseconds (which carries on over a snapshot, so the stream
        /// does).
        18 => base_ns: u64,
        19 => base_pos: u64,
        /// When the pointers were last updated, and when the stream last
        /// started, stopped or paused (`None`: never).
        20 => tstamp_ns: u64,
        21 => trigger_ns: Option<u64>,
        22 => avail_max: u64,
    }
}

record! {
    /// An open file of the control device.
    pub struct SndCtlImage {
        /// `SNDRV_CTL_IOCTL_SUBSCRIBE_EVENTS`.
        1 => subscribed: bool,
        2 => nonblock: bool,
        /// The mixer elements whose change it hasn't read yet, oldest
        /// first.
        3 => events: Vec<u32>,
    }
}

record! {
    /// An open file of a PCM device.
    pub struct SndPcmFileImage {
        /// The capture device's (else the playback one's).
        1 => capture: bool,
        /// Its id (its stream's `owner`).
        2 => id: u64,
        3 => nonblock: bool,
    }
}

record! {
    /// An open file of the timer device.
    pub struct SndTimerImage {
        /// The stream whose period timer it selected (0 playback, 1
        /// capture).
        1 => stream: Option<u32>,
        2 => running: bool,
        /// How reads come: 0 `snd_timer_read`, 1 `snd_timer_tread` with a
        /// 32-bit `time_t`, 2 with a 64-bit one.
        3 => format: u32,
        /// Periods to a tick, and periods since the last one.
        4 => ticks: u32,
        5 => pending: u32,
        /// `snd_timer_params.filter`.
        6 => filter: u32,
        /// Ticks not read yet: the guest's monotonic time, how many.
        7 => queue: Vec<(u64, u32)>,
        /// A tick's length in nanoseconds.
        8 => resolution: u32,
        9 => lost: u32,
        10 => nonblock: bool,
    }
}

record! {
    /// Sound on its way between the card and a frontend: 16-bit samples.
    pub struct SndRingImage {
        1 => rate: u32,
        2 => channels: u32,
        3 => data: Bytes,
        /// Played sound only: a stream is playing.
        4 => playing: bool,
    }
}

// ---- inotify ----

record! {
    /// One watch of an inotify instance.
    pub struct InotifyWatchImage {
        /// Its watch descriptor.
        1 => wd: i32,
        /// The events it asks for (`IN_*`), with `IN_EXCL_UNLINK` and
        /// `IN_ONESHOT` if it was added with them, and `IN_ISDIR` if what
        /// it watches is a directory.
        2 => mask: u32,
        /// The path it was added by, as a task of mount namespace `mnt_ns`
        /// with root directory `root` names it: the node it watches, as
        /// long as `node` is `None`.
        3 => path: String,
        4 => mnt_ns: u32,
        6 => root: String,
        /// The node it watches, when `path` doesn't name it any more (it
        /// was renamed, or unlinked while open).
        5 => node: Option<NodeImage>,
    }
}

record! {
    /// A file unlinked while open: the directory it was in and its name
    /// there, which that directory's watches are still told its events by.
    pub struct InotifyUnlinkedImage {
        1 => node: NodeImage,
        2 => dir: NodeImage,
        3 => name: String,
    }
}

record! {
    /// One event queued in an inotify instance, as a `read` returns it.
    pub struct InotifyEventImage {
        1 => wd: i32,
        2 => mask: u32,
        3 => cookie: u32,
        4 => name: Option<String>,
    }
}

record! {
    /// An inotify instance (shared by the `dup`s of its descriptor): its
    /// watches and the events not read yet.
    pub struct InotifyImage {
        1 => nonblock: bool,
        /// The user its instance and watches count against.
        2 => uid: u32,
        /// Its queue's limit (`max_queued_events` when it was made).
        3 => max_events: u64,
        /// The last watch descriptor given out (the next is the first free
        /// one after it).
        4 => last_wd: i32,
        /// Events ever queued: what an edge-triggered poller compares.
        5 => queued: u64,
        6 => watches: Vec<InotifyWatchImage>,
        7 => events: Vec<InotifyEventImage>,
    }
}

#[cfg(test)]
mod key_tests {
    use super::*;
    use crate::snapshot::container::kind;

    /// Every key of the records chunks carry, as `Record key name` lines.
    fn top_level_keys() -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let records: &[(&str, &[(u64, &str)])] = &[
            ("Manifest", Manifest::KEYS),
            ("MachineImage", MachineImage::KEYS),
            ("TaskStateImage", TaskStateImage::KEYS),
            ("MemoryImage", MemoryImage::KEYS),
            ("FilesImage", FilesImage::KEYS),
            ("FsTree", FsTree::KEYS),
            ("FileData", FileData::KEYS),
            ("PageRun", PageRun::KEYS),
            ("PageRefs", PageRefs::KEYS),
            ("ObjPages", ObjPages::KEYS),
            ("SysvShmPages", SysvShmPages::KEYS),
            ("NsImage", NsImage::KEYS),
            ("HandoffImage", HandoffImage::KEYS),
            ("FrameRun", FrameRun::KEYS),
            ("FileSlots", FileSlots::KEYS),
            (
                "GraphicsImage",
                crate::kernel::snapshot::graphics::Image::KEYS,
            ),
            ("SoundImage", SoundImage::KEYS),
            ("End", End::KEYS),
        ];
        for (name, keys) in records {
            let mut keys = keys.to_vec();
            keys.sort_unstable();
            for (k, f) in keys {
                let _ = writeln!(out, "{name} {k} {f}");
            }
        }
        for (n, name) in kind::ALL {
            let _ = writeln!(out, "chunk {n} {name}");
        }
        out
    }

    /// The keys in use, pinned: a new key (or chunk kind) is added to
    /// `keys.txt` in the same change, so two changes taking the same key
    /// conflict there instead of merging silently. (Two fields of one
    /// record on one key, or two kinds on one number, don't compile.)
    #[test]
    fn every_top_level_key_in_use_is_pinned() {
        let have = top_level_keys();
        let want = include_str!("keys.txt");
        assert!(
            have == want,
            "snapshot keys changed: if this is a new key, put it in \
             src/snapshot/keys.txt (never change an existing one). Now:\n{have}"
        );
    }

    /// Every chunk kind declared in `container::kind` is in its `ALL`
    /// list, so the compile-time uniqueness check sees it.
    #[test]
    fn every_chunk_kind_is_listed() {
        let src = include_str!("container.rs");
        let body = &src[src.find("pub mod kind {").unwrap()..];
        let body = &body[..body.find("pub const ALL").unwrap()];
        let declared: Vec<&str> = body
            .lines()
            .filter_map(|l| l.trim().strip_prefix("pub const "))
            .filter_map(|l| l.split(':').next())
            .collect();
        let listed: Vec<&str> = kind::ALL.iter().map(|(_, n)| *n).collect();
        for d in &declared {
            assert!(listed.contains(d), "chunk kind {d} isn't in kind::ALL");
        }
        assert_eq!(declared.len(), listed.len());
    }

    #[test]
    fn duplicate_keys_are_caught() {
        assert!(crate::snapshot::rec::keys_distinct(&[0, 1, 2, 50]));
        assert!(!crate::snapshot::rec::keys_distinct(&[0, 50, 1, 50]));
        assert!(crate::snapshot::rec::keys_distinct(&[]));
    }
}
