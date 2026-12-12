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
pub const MACHINE_COMPAT: u32 = 1;
/// The [`FsTree`]'s `compat`.
pub const FS_COMPAT: u32 = 1;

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
        /// The backend it ran on (`kvm`, `interp-x86`, …): informational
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
        /// What the vDSO the guest has mapped was (a CRC-32 of its image): the
        /// guest keeps pointers into it, so a restore needs the same one.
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
    }
}

record! {
    /// The guest's clocks at the snapshot.
    pub struct ClockImage {
        /// Guest `CLOCK_MONOTONIC`, ns.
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
        /// `x86_64` or `aarch64`.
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
        /// aarch64: `x0..x30`.
        20 => x: Vec<u64>,
        21 => sp: u64,
        22 => pc: u64,
        23 => pstate: u64,
        /// aarch64: the `fpsimd_context` payload (FPSR, FPCR, V0-V31).
        24 => fpsimd: Bytes,
        25 => tpidr: u64,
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
        4 => index: u64,
        /// `dir`: its path and `getdents` position.
        5 => path: String,
        6 => pos: u64,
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
    }
}

record! {
    /// A filesystem context (`CLONE_FS`).
    pub struct FsCtxImage {
        1 => cwd: String,
        2 => umask: u32,
        3 => root: String,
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
    }
}

record! {
    /// A node of an in-memory filesystem.
    pub struct FsNode {
        /// Its path in the filesystem (`""` is the root).
        1 => path: String,
        /// `dir`, `file`, `symlink`, `fifo`, `socket`.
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
    /// The end chunk: how many chunks came before it.
    pub struct End {
        1 => chunks: u64,
    }
}
