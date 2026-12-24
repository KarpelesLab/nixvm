//! The Darwin system-call ABI as user space sees it: how a call enters the
//! kernel and returns, its numbers, error numbers, flag values, signal
//! numbers and structure layouts — the facts the translation onto nixvm's
//! (Linux-shaped) kernel needs.
//!
//! Numbers follow XNU's public `bsd/kern/syscalls.master`,
//! `osfmk/mach/syscall_sw.h` (Mach traps), `bsd/sys/errno.h`,
//! `bsd/sys/fcntl.h`, `bsd/sys/mman.h`, `bsd/sys/signal.h` and
//! `bsd/sys/stat.h` (apple-oss-distributions/xnu).
//!
//! # Entering the kernel
//!
//! arm64: `svc #0x80`, the call in `x16`: positive for a BSD system call
//! (0 is the indirect `syscall(2)`, its number in `x0`), negative for a Mach
//! trap, and [`ARM64_PLATFORM_CALL`] for the platform calls (thread pointer,
//! cache maintenance), whose code is in `x3`. Arguments in `x0`–`x7`. A BSD
//! call returns its value in `x0` (and `x1`) with `PSTATE.C` clear, or its
//! error number in `x0` with `C` set; a Mach trap returns a `kern_return_t`
//! in `x0`.
//!
//! x86-64: `syscall`, the class in `rax`'s bits 24 and up ([`X86_CLASS_MACH`],
//! [`X86_CLASS_BSD`], [`X86_CLASS_MDEP`]), errors flagged by `CF`.

/// `x16` of an arm64 platform call (`PLATFORM_SYSCALL_TRAP_NO`).
pub const ARM64_PLATFORM_CALL: u64 = 0x8000_0000;
/// Platform call 2: set the thread's TSD base (`TPIDRRO_EL0`).
pub const PLATFORM_SET_TSD: u64 = 2;
/// Platform call 3: read it back.
pub const PLATFORM_GET_TSD: u64 = 3;
/// Platform calls 0 and 1: instruction/data cache maintenance by range.
pub const PLATFORM_ICACHE: u64 = 0;
/// See [`PLATFORM_ICACHE`].
pub const PLATFORM_DCACHE: u64 = 1;

/// x86-64 `rax` class of a Mach trap.
pub const X86_CLASS_MACH: u64 = 0x100_0000;
/// x86-64 `rax` class of a BSD system call.
pub const X86_CLASS_BSD: u64 = 0x200_0000;
/// x86-64 `rax` class of a machine-dependent call (`thread_fast_set_cthread_self`).
pub const X86_CLASS_MDEP: u64 = 0x300_0000;

/// The BSD system calls nixvm knows by number, for tracing and the
/// unsupported-call summary.
pub mod sys {
    macro_rules! calls {
        ($($name:ident = $nr:expr),+ $(,)?) => {
            $(#[allow(missing_docs)] pub const $name: u64 = $nr;)+
            /// The name of BSD call `nr`, if nixvm knows it.
            #[must_use]
            pub fn name(nr: u64) -> Option<&'static str> {
                match nr {
                    $($nr => Some(stringify!($name)),)+
                    _ => None,
                }
            }
        };
    }
    calls! {
        SYSCALL = 0,
        EXIT = 1,
        FORK = 2,
        READ = 3,
        WRITE = 4,
        OPEN = 5,
        CLOSE = 6,
        WAIT4 = 7,
        LINK = 9,
        UNLINK = 10,
        CHDIR = 12,
        FCHDIR = 13,
        MKNOD = 14,
        CHMOD = 15,
        CHOWN = 16,
        GETFSSTAT = 18,
        GETPID = 20,
        SETUID = 23,
        GETUID = 24,
        GETEUID = 25,
        RECVMSG = 27,
        SENDMSG = 28,
        RECVFROM = 29,
        ACCEPT = 30,
        GETPEERNAME = 31,
        GETSOCKNAME = 32,
        ACCESS = 33,
        CHFLAGS = 34,
        FCHFLAGS = 35,
        SYNC = 36,
        KILL = 37,
        GETPPID = 39,
        DUP = 41,
        PIPE = 42,
        GETEGID = 43,
        SIGACTION = 46,
        GETGID = 47,
        SIGPROCMASK = 48,
        GETLOGIN = 49,
        SIGPENDING = 52,
        SIGALTSTACK = 53,
        IOCTL = 54,
        SYMLINK = 57,
        READLINK = 58,
        EXECVE = 59,
        UMASK = 60,
        CHROOT = 61,
        MSYNC = 65,
        VFORK = 66,
        MUNMAP = 73,
        MPROTECT = 74,
        MADVISE = 75,
        MINCORE = 78,
        GETGROUPS = 79,
        SETGROUPS = 80,
        GETPGRP = 81,
        SETPGID = 82,
        SETITIMER = 83,
        GETITIMER = 86,
        GETDTABLESIZE = 89,
        DUP2 = 90,
        FCNTL = 92,
        SELECT = 93,
        FSYNC = 95,
        SETPRIORITY = 96,
        SOCKET = 97,
        CONNECT = 98,
        GETPRIORITY = 100,
        BIND = 104,
        SETSOCKOPT = 105,
        LISTEN = 106,
        SIGSUSPEND = 111,
        GETTIMEOFDAY = 116,
        GETRUSAGE = 117,
        GETSOCKOPT = 118,
        READV = 120,
        WRITEV = 121,
        SETTIMEOFDAY = 122,
        FCHOWN = 123,
        FCHMOD = 124,
        SETREUID = 126,
        SETREGID = 127,
        RENAME = 128,
        FLOCK = 131,
        MKFIFO = 132,
        SENDTO = 133,
        SHUTDOWN = 134,
        SOCKETPAIR = 135,
        MKDIR = 136,
        RMDIR = 137,
        UTIMES = 138,
        FUTIMES = 139,
        GETHOSTUUID = 142,
        SETSID = 147,
        GETPGID = 151,
        PREAD = 153,
        PWRITE = 154,
        STATFS = 157,
        FSTATFS = 158,
        CSOPS = 169,
        CSOPS_AUDITTOKEN = 170,
        WAITID = 173,
        KDEBUG_TYPEFILTER = 177,
        KDEBUG_TRACE_STRING = 178,
        KDEBUG_TRACE64 = 179,
        KDEBUG_TRACE = 180,
        SETGID = 181,
        SETEGID = 182,
        SETEUID = 183,
        SIGRETURN = 184,
        FDATASYNC = 187,
        STAT = 188,
        FSTAT = 189,
        LSTAT = 190,
        PATHCONF = 191,
        FPATHCONF = 192,
        GETRLIMIT = 194,
        SETRLIMIT = 195,
        GETDIRENTRIES = 196,
        MMAP = 197,
        LSEEK = 199,
        TRUNCATE = 200,
        FTRUNCATE = 201,
        SYSCTL = 202,
        MLOCK = 203,
        MUNLOCK = 204,
        GETATTRLIST = 220,
        SETATTRLIST = 221,
        FGETATTRLIST = 228,
        POLL = 230,
        GETXATTR = 234,
        FGETXATTR = 235,
        SETXATTR = 236,
        FSETXATTR = 237,
        REMOVEXATTR = 238,
        FREMOVEXATTR = 239,
        LISTXATTR = 240,
        FLISTXATTR = 241,
        FSCTL = 242,
        INITGROUPS = 243,
        POSIX_SPAWN = 244,
        FFSCTL = 245,
        MINHERIT = 250,
        SHM_OPEN = 266,
        SHM_UNLINK = 267,
        SEM_OPEN = 268,
        SYSCTLBYNAME = 274,
        GETTID = 286,
        SHARED_REGION_CHECK_NP = 294,
        PSYNCH_RW_LONGRDLOCK = 297,
        PSYNCH_RW_YIELDWRLOCK = 298,
        PSYNCH_RW_DOWNGRADE = 299,
        PSYNCH_RW_UPGRADE = 300,
        PSYNCH_MUTEXWAIT = 301,
        PSYNCH_MUTEXDROP = 302,
        PSYNCH_CVBROAD = 303,
        PSYNCH_CVSIGNAL = 304,
        PSYNCH_CVWAIT = 305,
        PSYNCH_RW_RDLOCK = 306,
        PSYNCH_RW_WRLOCK = 307,
        PSYNCH_RW_UNLOCK = 308,
        PSYNCH_RW_UNLOCK2 = 309,
        GETSID = 310,
        PSYNCH_CVCLRPREPOST = 312,
        IOPOLICYSYS = 322,
        PROCESS_POLICY = 323,
        MLOCKALL = 324,
        MUNLOCKALL = 325,
        ISSETUGID = 327,
        PTHREAD_KILL = 328,
        PTHREAD_SIGMASK = 329,
        SIGWAIT = 330,
        DISABLE_THREADSIGNAL = 331,
        PTHREAD_MARKCANCEL = 332,
        PTHREAD_CANCELED = 333,
        SEMWAIT_SIGNAL = 334,
        PROC_INFO = 336,
        SENDFILE = 337,
        STAT64 = 338,
        FSTAT64 = 339,
        LSTAT64 = 340,
        GETDIRENTRIES64 = 344,
        STATFS64 = 345,
        FSTATFS64 = 346,
        GETFSSTAT64 = 347,
        PTHREAD_CHDIR = 348,
        PTHREAD_FCHDIR = 349,
        AUDIT = 350,
        GETAUID = 353,
        GETAUDIT_ADDR = 357,
        BSDTHREAD_CREATE = 360,
        BSDTHREAD_TERMINATE = 361,
        KQUEUE = 362,
        KEVENT = 363,
        LCHOWN = 364,
        BSDTHREAD_REGISTER = 366,
        WORKQ_OPEN = 367,
        WORKQ_KERNRETURN = 368,
        KEVENT64 = 369,
        THREAD_SELFID = 372,
        LEDGER = 373,
        KEVENT_QOS = 374,
        KEVENT_ID = 375,
        MAC_SYSCALL = 381,
        READ_NOCANCEL = 396,
        WRITE_NOCANCEL = 397,
        OPEN_NOCANCEL = 398,
        CLOSE_NOCANCEL = 399,
        WAIT4_NOCANCEL = 400,
        RECVMSG_NOCANCEL = 401,
        SENDMSG_NOCANCEL = 402,
        RECVFROM_NOCANCEL = 403,
        ACCEPT_NOCANCEL = 404,
        MSYNC_NOCANCEL = 405,
        FCNTL_NOCANCEL = 406,
        SELECT_NOCANCEL = 407,
        FSYNC_NOCANCEL = 408,
        CONNECT_NOCANCEL = 409,
        SIGSUSPEND_NOCANCEL = 410,
        READV_NOCANCEL = 411,
        WRITEV_NOCANCEL = 412,
        SENDTO_NOCANCEL = 413,
        PREAD_NOCANCEL = 414,
        PWRITE_NOCANCEL = 415,
        WAITID_NOCANCEL = 416,
        POLL_NOCANCEL = 417,
        SEMWAIT_SIGNAL_NOCANCEL = 423,
        FSGETPATH = 427,
        AUDIT_SESSION_SELF = 428,
        SHARED_REGION_MAP_AND_SLIDE_NP = 438,
        MEMORYSTATUS_CONTROL = 440,
        GUARDED_OPEN_NP = 441,
        GUARDED_CLOSE_NP = 442,
        GUARDED_KQUEUE_NP = 443,
        CHANGE_FDGUARD_NP = 444,
        PROC_RLIMIT_CONTROL = 446,
        GETATTRLISTBULK = 461,
        CLONEFILEAT = 462,
        OPENAT = 463,
        OPENAT_NOCANCEL = 464,
        RENAMEAT = 465,
        FACCESSAT = 466,
        FCHMODAT = 467,
        FCHOWNAT = 468,
        FSTATAT = 469,
        FSTATAT64 = 470,
        LINKAT = 471,
        UNLINKAT = 472,
        READLINKAT = 473,
        SYMLINKAT = 474,
        MKDIRAT = 475,
        GETATTRLISTAT = 476,
        BSDTHREAD_CTL = 478,
        CSRCTL = 483,
        GUARDED_OPEN_DPROTECTED_NP = 484,
        GUARDED_WRITE_NP = 485,
        RENAMEATX_NP = 488,
        PERSONA = 494,
        WORK_INTERVAL_CTL = 499,
        GETENTROPY = 500,
        NECP_OPEN = 501,
        ULOCK_WAIT = 515,
        ULOCK_WAKE = 516,
        FCLONEFILEAT = 517,
        TERMINATE_WITH_PAYLOAD = 520,
        ABORT_WITH_PAYLOAD = 521,
        OS_FAULT_WITH_PAYLOAD = 529,
        KQUEUE_WORKLOOP_CTL = 530,
        MACH_BRIDGE_REMOTE_TIME = 531,
        LOG_DATA = 533,
        MEMORYSTATUS_AVAILABLE_MEMORY = 534,
        SHARED_REGION_MAP_AND_SLIDE_2_NP = 536,
        PIVOT_ROOT = 537,
        TASK_INSPECT_FOR_PID = 538,
        TASK_READ_FOR_PID = 539,
        PREADV = 540,
        PWRITEV = 541,
        ULOCK_WAIT2 = 544,
        PROC_INFO_EXTENDED_ID = 545,
        MAP_WITH_LINKING_NP = 550,
    }
}

/// The Mach traps nixvm knows by number (`x16 = -n` on arm64).
pub mod trap {
    macro_rules! traps {
        ($($name:ident = $nr:expr),+ $(,)?) => {
            $(#[allow(missing_docs)] pub const $name: u64 = $nr;)+
            /// The name of Mach trap `nr` (positive), if nixvm knows it.
            #[must_use]
            pub fn name(nr: u64) -> Option<&'static str> {
                match nr {
                    $($nr => Some(stringify!($name)),)+
                    _ => None,
                }
            }
        };
    }
    traps! {
        MACH_ABSOLUTE_TIME = 3,
        MACH_CONTINUOUS_TIME = 4,
        MACH_VM_ALLOCATE = 10,
        MACH_VM_PURGABLE_CONTROL = 11,
        MACH_VM_DEALLOCATE = 12,
        TASK_DYLD_PROCESS_INFO_NOTIFY_GET = 13,
        MACH_VM_PROTECT = 14,
        MACH_VM_MAP = 15,
        MACH_PORT_ALLOCATE = 16,
        MACH_PORT_DEALLOCATE = 18,
        MACH_PORT_MOD_REFS = 19,
        MACH_PORT_MOVE_MEMBER = 20,
        MACH_PORT_INSERT_RIGHT = 21,
        MACH_PORT_INSERT_MEMBER = 22,
        MACH_PORT_EXTRACT_MEMBER = 23,
        MACH_PORT_CONSTRUCT = 24,
        MACH_PORT_DESTRUCT = 25,
        MACH_REPLY_PORT = 26,
        THREAD_SELF = 27,
        TASK_SELF = 28,
        HOST_SELF = 29,
        MACH_MSG = 31,
        MACH_MSG_OVERWRITE = 32,
        SEMAPHORE_SIGNAL = 33,
        SEMAPHORE_SIGNAL_ALL = 34,
        SEMAPHORE_SIGNAL_THREAD = 35,
        SEMAPHORE_WAIT = 36,
        SEMAPHORE_WAIT_SIGNAL = 37,
        SEMAPHORE_TIMEDWAIT = 38,
        SEMAPHORE_TIMEDWAIT_SIGNAL = 39,
        MACH_PORT_GET_ATTRIBUTES = 40,
        MACH_PORT_GUARD = 41,
        MACH_PORT_UNGUARD = 42,
        MACH_GENERATE_ACTIVITY_ID = 43,
        TASK_NAME_FOR_PID = 44,
        TASK_FOR_PID = 45,
        PID_FOR_TASK = 46,
        MACH_MSG2 = 47,
        THREAD_GET_SPECIAL_REPLY_PORT = 50,
        SWTCH_PRI = 59,
        SWTCH = 60,
        THREAD_SWITCH = 61,
        CLOCK_SLEEP = 62,
        HOST_CREATE_MACH_VOUCHER = 70,
        MACH_VOUCHER_EXTRACT_ATTR_RECIPE = 72,
        MACH_PORT_TYPE = 76,
        MACH_PORT_REQUEST_NOTIFICATION = 77,
        MACH_TIMEBASE_INFO = 89,
        MACH_WAIT_UNTIL = 90,
        MK_TIMER_CREATE = 91,
        MK_TIMER_DESTROY = 92,
        MK_TIMER_ARM = 93,
        MK_TIMER_CANCEL = 94,
        MK_TIMER_ARM_LEEWAY = 95,
        DEBUG_CONTROL_PORT_FOR_PID = 96,
        IOKIT_USER_CLIENT = 100,
    }
}

/// `kern_return_t` values (`osfmk/mach/kern_return.h`, `message.h`).
pub mod kern {
    /// `KERN_SUCCESS`.
    pub const SUCCESS: u64 = 0;
    /// `KERN_INVALID_ADDRESS`.
    pub const INVALID_ADDRESS: u64 = 1;
    /// `KERN_PROTECTION_FAILURE`.
    pub const PROTECTION_FAILURE: u64 = 2;
    /// `KERN_NO_SPACE`.
    pub const NO_SPACE: u64 = 3;
    /// `KERN_INVALID_ARGUMENT`.
    pub const INVALID_ARGUMENT: u64 = 4;
    /// `KERN_FAILURE`.
    pub const FAILURE: u64 = 5;
    /// `KERN_RESOURCE_SHORTAGE`.
    pub const RESOURCE_SHORTAGE: u64 = 6;
    /// `KERN_INVALID_NAME`.
    pub const INVALID_NAME: u64 = 15;
    /// `KERN_INVALID_TASK`.
    pub const INVALID_TASK: u64 = 16;
    /// `KERN_INVALID_RIGHT`.
    pub const INVALID_RIGHT: u64 = 17;
    /// `KERN_NOT_SUPPORTED`.
    pub const NOT_SUPPORTED: u64 = 46;
    /// `KERN_ABORTED`.
    pub const ABORTED: u64 = 14;
    /// `KERN_OPERATION_TIMED_OUT`.
    pub const OPERATION_TIMED_OUT: u64 = 49;
    /// `MACH_SEND_INVALID_DEST`: the destination port is dead or null.
    pub const MACH_SEND_INVALID_DEST: u64 = 0x1000_0003;
    /// `MACH_RCV_TIMED_OUT`.
    pub const MACH_RCV_TIMED_OUT: u64 = 0x1000_4003;
}

/// Darwin's error number for a Linux one (both positive). Numbers 1–34 are
/// the same in both; the rest are renumbered (`EAGAIN` is 35 on Darwin, 11
/// on Linux). A Linux error with no Darwin counterpart becomes the closest
/// (`EIO` when nothing is).
#[must_use]
pub const fn errno_from_linux(e: u64) -> u64 {
    match e {
        1..=10 | 12..=34 => e,
        11 => 35,   // EAGAIN
        35 => 11,   // EDEADLK
        36 => 63,   // ENAMETOOLONG
        37 => 77,   // ENOLCK
        38 => 78,   // ENOSYS
        39 => 66,   // ENOTEMPTY
        40 => 62,   // ELOOP
        42 => 91,   // ENOMSG
        43 => 90,   // EIDRM
        60 => 99,   // ENOSTR
        61 => 93,   // ENODATA -> ENOATTR (what xattr calls answer)
        62 => 101,  // ETIME
        63 => 98,   // ENOSR
        66 => 71,   // EREMOTE
        67 => 97,   // ENOLINK
        71 => 100,  // EPROTO
        72 => 95,   // EMULTIHOP
        74 => 94,   // EBADMSG
        75 => 84,   // EOVERFLOW
        84 => 92,   // EILSEQ
        87 => 68,   // EUSERS
        88 => 38,   // ENOTSOCK
        89 => 39,   // EDESTADDRREQ
        90 => 40,   // EMSGSIZE
        91 => 41,   // EPROTOTYPE
        92 => 42,   // ENOPROTOOPT
        93 => 43,   // EPROTONOSUPPORT
        94 => 44,   // ESOCKTNOSUPPORT
        95 => 45,   // EOPNOTSUPP -> ENOTSUP (one value on Linux)
        96 => 46,   // EPFNOSUPPORT
        97 => 47,   // EAFNOSUPPORT
        98 => 48,   // EADDRINUSE
        99 => 49,   // EADDRNOTAVAIL
        100 => 50,  // ENETDOWN
        101 => 51,  // ENETUNREACH
        102 => 52,  // ENETRESET
        103 => 53,  // ECONNABORTED
        104 => 54,  // ECONNRESET
        105 => 55,  // ENOBUFS
        106 => 56,  // EISCONN
        107 => 57,  // ENOTCONN
        108 => 58,  // ESHUTDOWN
        109 => 59,  // ETOOMANYREFS
        110 => 60,  // ETIMEDOUT
        111 => 61,  // ECONNREFUSED
        112 => 64,  // EHOSTDOWN
        113 => 65,  // EHOSTUNREACH
        114 => 37,  // EALREADY
        115 => 36,  // EINPROGRESS
        116 => 70,  // ESTALE
        122 => 69,  // EDQUOT
        125 => 89,  // ECANCELED
        130 => 105, // EOWNERDEAD
        131 => 104, // ENOTRECOVERABLE
        _ => 5,     // EIO
    }
}

/// Darwin error numbers nixvm returns itself.
pub mod errno {
    #![allow(missing_docs)]
    pub const EPERM: u64 = 1;
    pub const ENOENT: u64 = 2;
    pub const ESRCH: u64 = 3;
    pub const EBADF: u64 = 9;
    pub const ENOMEM: u64 = 12;
    pub const EFAULT: u64 = 14;
    pub const EINVAL: u64 = 22;
    pub const ENOTTY: u64 = 25;
    pub const ERANGE: u64 = 34;
    pub const ENOTSUP: u64 = 45;
    pub const ETIMEDOUT: u64 = 60;
    pub const ENOSYS: u64 = 78;
    pub const ENOATTR: u64 = 93;
}

/// `AT_FDCWD` on Darwin.
pub const AT_FDCWD: i64 = -2;
/// Linux's `AT_FDCWD`.
pub const LINUX_AT_FDCWD: i64 = -100;

/// A Darwin `*at` directory descriptor as Linux's.
#[must_use]
pub const fn dirfd(fd: u64) -> u64 {
    if fd as i32 as i64 == AT_FDCWD {
        LINUX_AT_FDCWD as u64
    } else {
        fd as i32 as i64 as u64
    }
}

/// Darwin `AT_*` flags as Linux's: `AT_EACCESS` (0x10), `AT_SYMLINK_NOFOLLOW`
/// (0x20), `AT_SYMLINK_FOLLOW` (0x40), `AT_REMOVEDIR` (0x80).
#[must_use]
pub const fn at_flags(f: u64) -> u64 {
    let mut out = 0;
    if f & 0x10 != 0 {
        out |= 0x200; // AT_EACCESS
    }
    if f & 0x20 != 0 {
        out |= 0x100; // AT_SYMLINK_NOFOLLOW
    }
    if f & 0x40 != 0 {
        out |= 0x400; // AT_SYMLINK_FOLLOW
    }
    if f & 0x80 != 0 {
        out |= 0x200; // AT_REMOVEDIR
    }
    out
}

/// The Linux `open` flags of `arch` that a Darwin `O_*` set means. Darwin:
/// `O_NONBLOCK` 0x4, `O_APPEND` 0x8, `O_SYNC` 0x80, `O_NOFOLLOW` 0x100,
/// `O_CREAT` 0x200, `O_TRUNC` 0x400, `O_EXCL` 0x800, `O_NOCTTY` 0x20000,
/// `O_DIRECTORY` 0x100000, `O_DSYNC` 0x400000, `O_CLOEXEC` 0x1000000.
/// `O_SHLOCK`/`O_EXLOCK`/`O_EVTONLY`/`O_SYMLINK` have no Linux flag and are
/// dropped (see `docs/darwin.md`).
#[must_use]
pub const fn open_flags(arch: crate::abi::Arch, f: u64) -> u64 {
    let (directory, nofollow) = match arch {
        crate::abi::Arch::Aarch64 => (0x4000, 0x8000),
        crate::abi::Arch::X86_64 => (0x1_0000, 0x2_0000),
    };
    let mut out = f & 3; // O_ACCMODE
    let map: [(u64, u64); 10] = [
        (0x4, 0x800),           // O_NONBLOCK
        (0x8, 0x400),           // O_APPEND
        (0x80, 0x10_1000),      // O_SYNC
        (0x100, nofollow),      // O_NOFOLLOW
        (0x200, 0x40),          // O_CREAT
        (0x400, 0x200),         // O_TRUNC
        (0x800, 0x80),          // O_EXCL
        (0x2_0000, 0x100),      // O_NOCTTY
        (0x10_0000, directory), // O_DIRECTORY
        (0x100_0000, 0x8_0000), // O_CLOEXEC
    ];
    let mut i = 0;
    while i < map.len() {
        if f & map[i].0 != 0 {
            out |= map[i].1;
        }
        i += 1;
    }
    if f & 0x40_0000 != 0 {
        out |= 0x1000; // O_DSYNC
    }
    out
}

/// The Darwin `O_*` flags a Linux set (as `F_GETFL` reports it) means: the
/// inverse of [`open_flags`] for the status flags `fcntl` reports.
#[must_use]
pub const fn open_flags_from_linux(arch: crate::abi::Arch, f: u64) -> u64 {
    let _ = arch;
    let mut out = f & 3;
    if f & 0x800 != 0 {
        out |= 0x4;
    }
    if f & 0x400 != 0 {
        out |= 0x8;
    }
    if f & 0x1000 != 0 {
        out |= 0x40_0000;
    }
    out
}

/// Darwin `mmap` flags as Linux's: `MAP_SHARED` 1 and `MAP_PRIVATE` 2 as
/// they are, `MAP_FIXED` 0x10 too, `MAP_ANON` 0x1000 → 0x20, `MAP_NORESERVE`
/// 0x40 → 0x4000. The Darwin-only ones (`MAP_JIT`, `MAP_NOCACHE`,
/// `MAP_RESILIENT_*`, `MAP_32BIT`, `MAP_TPRO`) are dropped.
#[must_use]
pub const fn mmap_flags(f: u64) -> u64 {
    let mut out = f & 0x13;
    if f & 0x1000 != 0 {
        out |= 0x20;
    }
    if f & 0x40 != 0 {
        out |= 0x4000;
    }
    out
}

/// `MAP_ANON`.
pub const MAP_ANON: u64 = 0x1000;

/// How far a Darwin task's process IDs are from the kernel's: Darwin's PID 1
/// is launchd, and dyld and libSystem take a process whose `getpid()` is 1
/// for it (dyld then points standard I/O at `/dev/null` and logs to
/// `/dev/console`). So a Darwin task sees every process one up — the
/// sandbox's first process as PID 2, its parent as a launchd at 1 that
/// signals and waits don't reach.
pub const PID_SHIFT: i64 = 1;

/// A process ID as a Darwin task sees it, from the kernel's (`0`, and
/// errors, stay).
#[must_use]
pub const fn pid_from_linux(pid: i64) -> i64 {
    if pid > 0 { pid + PID_SHIFT } else { pid }
}

/// A Darwin task's process (or `-`group) ID argument as the kernel's: `0`,
/// `-1` and the like stay; `None` for launchd's (or a group of it), which
/// no process here is.
#[must_use]
pub const fn pid_to_linux(pid: u64) -> Option<u64> {
    let p = pid as i32 as i64;
    if p > PID_SHIFT {
        Some((p - PID_SHIFT) as u64)
    } else if p < -PID_SHIFT {
        Some((p + PID_SHIFT) as u64)
    } else if p > 0 || p < -1 {
        None
    } else {
        Some(p as u64)
    }
}

/// Linux's signal number for a Darwin one (0 for none: `SIGEMT`, `SIGINFO`).
#[must_use]
#[allow(clippy::match_same_arms)] // a table: one arm per signal, named
pub const fn signal_to_linux(sig: u64) -> u64 {
    match sig {
        0..=6 | 8 | 9 | 11 | 13..=15 => sig,
        7 => 0,         // SIGEMT
        10 => 7,        // SIGBUS
        12 => 31,       // SIGSYS
        16 => 23,       // SIGURG
        17 => 19,       // SIGSTOP
        18 => 20,       // SIGTSTP
        19 => 18,       // SIGCONT
        20 => 17,       // SIGCHLD
        21 => 21,       // SIGTTIN
        22 => 22,       // SIGTTOU
        23 => 29,       // SIGIO
        24..=28 => sig, // SIGXCPU SIGXFSZ SIGVTALRM SIGPROF SIGWINCH
        29 => 0,        // SIGINFO
        30 => 10,       // SIGUSR1
        31 => 12,       // SIGUSR2
        _ => 0,
    }
}

/// Darwin's signal number for a Linux one (0 for none: `SIGSTKFLT`,
/// `SIGPWR`, the real-time signals).
#[must_use]
pub const fn signal_from_linux(sig: u64) -> u64 {
    let mut d = 1;
    while d < 32 {
        if signal_to_linux(d) == sig {
            return d;
        }
        d += 1;
    }
    0
}

/// A Darwin `sigset_t` (32 bits, bit `n - 1` for signal `n`) as a Linux one.
#[must_use]
pub const fn sigset_to_linux(set: u32) -> u64 {
    let mut out = 0u64;
    let mut d = 1;
    while d < 32 {
        if set & (1 << (d - 1)) != 0 {
            let l = signal_to_linux(d);
            if l != 0 {
                out |= 1 << (l - 1);
            }
        }
        d += 1;
    }
    out
}

/// A Linux signal set as a Darwin `sigset_t`.
#[must_use]
pub const fn sigset_from_linux(set: u64) -> u32 {
    let mut out = 0u32;
    let mut d = 1;
    while d < 32 {
        let l = signal_to_linux(d);
        if l != 0 && set & (1 << (l - 1)) != 0 {
            out |= 1 << (d - 1);
        }
        d += 1;
    }
    out
}

/// The `sigaction` flags both kernels have, Darwin's bit then Linux's:
/// `SA_ONSTACK`, `SA_RESTART`, `SA_RESETHAND`, `SA_NOCLDSTOP`, `SA_NODEFER`,
/// `SA_NOCLDWAIT`, `SA_SIGINFO`.
const SA_FLAGS: [(u64, u64); 7] = [
    (0x01, 0x0800_0000),
    (0x02, 0x1000_0000),
    (0x04, 0x8000_0000),
    (0x08, 0x1),
    (0x10, 0x4000_0000),
    (0x20, 0x2),
    (0x40, 0x4),
];

/// `SA_VALIDATE_SIGRETURN_FROM_SIGTRAMP`: `sigreturn` checks its token.
pub const SA_VALIDATE_SIGRETURN: u64 = 0x400;

/// Darwin `sigaction` flags as Linux's (the rest dropped).
#[must_use]
pub const fn sa_flags_to_linux(f: u64) -> u64 {
    let mut out = 0;
    let mut i = 0;
    while i < SA_FLAGS.len() {
        if f & SA_FLAGS[i].0 != 0 {
            out |= SA_FLAGS[i].1;
        }
        i += 1;
    }
    out
}

/// Linux `sigaction` flags as Darwin's (the rest dropped).
#[must_use]
pub const fn sa_flags_from_linux(f: u64) -> u64 {
    let mut out = 0;
    let mut i = 0;
    while i < SA_FLAGS.len() {
        if f & SA_FLAGS[i].1 != 0 {
            out |= SA_FLAGS[i].0;
        }
        i += 1;
    }
    out
}

/// A Linux `si_code` as XNU gives it: the kernel's own (`SEGV_MAPERR`,
/// `CLD_EXITED`, …) are the same numbers; a signal a process sent (`kill`,
/// `tkill`, `sigqueue`: `SI_USER` and its kin, 0 or below) carries 0 — XNU
/// sets no code for those, whatever `SI_USER` (`0x10001`) says.
#[must_use]
pub const fn si_code_from_linux(code: i32) -> i32 {
    if code > 0 { code } else { 0 }
}

/// Darwin's `waitid`/`wait4` options as Linux's: `WNOHANG` (1), `WUNTRACED`
/// (2, Linux's `WSTOPPED` too), `WEXITED` (4), `WSTOPPED` (8), `WCONTINUED`
/// (0x10), `WNOWAIT` (0x20).
#[must_use]
pub const fn wait_options_to_linux(o: u64) -> u64 {
    let mut out = o & 1;
    if o & (2 | 8) != 0 {
        out |= 2;
    }
    if o & 4 != 0 {
        out |= 4;
    }
    if o & 0x10 != 0 {
        out |= 8;
    }
    if o & 0x20 != 0 {
        out |= 0x0100_0000;
    }
    out
}

/// Darwin's `RLIMIT_*` as Linux's: `CPU`, `FSIZE`, `DATA`, `STACK`, `CORE`
/// are the same; Darwin 5 `AS`/`RSS`, 6 `MEMLOCK`, 7 `NPROC`, 8 `NOFILE`.
#[must_use]
pub const fn rlimit_to_linux(r: u64) -> Option<u64> {
    match r & 0xff {
        0..=4 => Some(r & 0xff),
        5 => Some(9), // RLIMIT_AS
        6 => Some(8), // RLIMIT_MEMLOCK
        7 => Some(6), // RLIMIT_NPROC
        8 => Some(7), // RLIMIT_NOFILE
        _ => None,
    }
}

/// `sizeof(struct stat64)` on arm64 and x86-64 Darwin.
pub const STAT64_SIZE: usize = 144;

/// `sizeof(struct statfs64)` (`struct statfs` with 64-bit inodes).
pub const STATFS64_SIZE: usize = 2168;

/// A Linux `struct statfs` (64-bit: type, bsize, blocks, bfree, bavail,
/// files, ffree, fsid, namelen, frsize, flags) as a Darwin `struct
/// statfs64`:
///
/// ```text
///  0 bsize u32 | 4 iosize | 8 blocks | 16 bfree | 24 bavail | 32 files
/// 40 ffree | 48 fsid[2] | 56 owner | 60 type | 64 flags | 68 fssubtype
/// 72 fstypename[16] | 88 mntonname[1024] | 1112 mntfromname[1024]
/// 2136 flags_ext | reserved[7]
/// ```
///
/// The mount point isn't in a `statfs`: it reads `/`.
#[must_use]
pub fn statfs64_from_linux(l: &[u8]) -> Vec<u8> {
    let at = |o: usize| u64::from_le_bytes(l[o..o + 8].try_into().unwrap());
    let mut d = vec![0u8; STATFS64_SIZE];
    let bsize = at(8) as u32;
    d[0..4].copy_from_slice(&bsize.to_le_bytes());
    d[4..8].copy_from_slice(&bsize.to_le_bytes());
    for (i, o) in [16, 24, 32, 40, 48].into_iter().enumerate() {
        d[8 + i * 8..16 + i * 8].copy_from_slice(&at(o).to_le_bytes());
    }
    d[48..56].copy_from_slice(&l[56..64]);
    let (name, kind): (&[u8], u32) = match at(0) {
        0x0102_1994 => (b"tmpfs", 0x1b),
        0x1373 => (b"devfs", 0x13),
        _ => (b"apfs", 0x1a),
    };
    d[60..64].copy_from_slice(&kind.to_le_bytes());
    // MNT_LOCAL, and ST_RDONLY/ST_NOSUID as MNT_RDONLY/MNT_NOSUID.
    let lf = at(80);
    let flags = 0x1000 | u32::from(lf & 1 != 0) | if lf & 2 != 0 { 8 } else { 0 };
    d[64..68].copy_from_slice(&flags.to_le_bytes());
    d[72..72 + name.len()].copy_from_slice(name);
    d[88] = b'/';
    d[1112..1117].copy_from_slice(b"nixvm");
    d
}

/// A Linux `struct stat` of `arch` (as `fstat`/`newfstatat` write it) as a
/// Darwin `struct stat64`:
///
/// ```text
///  0 dev u32 | 4 mode u16 | 6 nlink u16 | 8 ino u64 | 16 uid | 20 gid
/// 24 rdev u32 | 32 atime{s,ns} | 48 mtime | 64 ctime | 80 birthtime
/// 96 size | 104 blocks | 112 blksize u32 | 116 flags | 120 gen
/// ```
#[must_use]
pub fn stat64_from_linux(arch: crate::abi::Arch, l: &[u8]) -> [u8; STAT64_SIZE] {
    let u64_at = |o: usize| u64::from_le_bytes(l[o..o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(l[o..o + 4].try_into().unwrap());
    // (dev, ino, mode, nlink, uid, gid, rdev, size, blksize, blocks, times@)
    let (dev, ino, mode, nlink, uid, gid, rdev, size, blksize, blocks, times) = match arch {
        crate::abi::Arch::Aarch64 => (
            u64_at(0),
            u64_at(8),
            u32_at(16),
            u64::from(u32_at(20)),
            u32_at(24),
            u32_at(28),
            u64_at(32),
            u64_at(48),
            u64::from(u32_at(56)),
            u64_at(64),
            72,
        ),
        crate::abi::Arch::X86_64 => (
            u64_at(0),
            u64_at(8),
            u32_at(24),
            u64_at(16),
            u32_at(28),
            u32_at(32),
            u64_at(40),
            u64_at(48),
            u64_at(56),
            u64_at(64),
            72,
        ),
    };
    let mut d = [0u8; STAT64_SIZE];
    // A Darwin dev_t is 8 bits of major over 24 of minor.
    let darwin_dev = |linux: u64| -> u32 {
        let major = ((linux >> 8) & 0xfff) as u32;
        let minor = ((linux & 0xff) | ((linux >> 12) & 0xfff00)) as u32;
        (major << 24) | (minor & 0xff_ffff)
    };
    d[0..4].copy_from_slice(&darwin_dev(dev).to_le_bytes());
    d[4..6].copy_from_slice(&(mode as u16).to_le_bytes());
    d[6..8].copy_from_slice(&(nlink.min(u64::from(u16::MAX)) as u16).to_le_bytes());
    d[8..16].copy_from_slice(&ino.to_le_bytes());
    d[16..20].copy_from_slice(&uid.to_le_bytes());
    d[20..24].copy_from_slice(&gid.to_le_bytes());
    d[24..28].copy_from_slice(&darwin_dev(rdev).to_le_bytes());
    // atime, mtime, ctime: (sec, nsec) pairs, then birthtime = ctime.
    for i in 0..3 {
        let sec = u64_at(times + i * 16);
        let nsec = u64_at(times + i * 16 + 8);
        d[32 + i * 16..40 + i * 16].copy_from_slice(&sec.to_le_bytes());
        d[40 + i * 16..48 + i * 16].copy_from_slice(&nsec.to_le_bytes());
    }
    d.copy_within(64..80, 80);
    d[96..104].copy_from_slice(&size.to_le_bytes());
    d[104..112].copy_from_slice(&blocks.to_le_bytes());
    d[112..116].copy_from_slice(&(blksize as u32).to_le_bytes());
    d
}

/// One Darwin `struct dirent` (64-bit inodes, `getdirentries64`): `d_ino`,
/// `d_seekoff`, `d_reclen` u16, `d_namlen` u16, `d_type`, the name and its
/// NUL, the record padded to 8 bytes.
#[must_use]
pub fn dirent64(ino: u64, seekoff: u64, kind: u8, name: &[u8]) -> Vec<u8> {
    let reclen = (21 + name.len() + 1).div_ceil(8) * 8;
    let mut r = Vec::with_capacity(reclen);
    r.extend_from_slice(&ino.to_le_bytes());
    r.extend_from_slice(&seekoff.to_le_bytes());
    r.extend_from_slice(&(reclen as u16).to_le_bytes());
    r.extend_from_slice(&(name.len() as u16).to_le_bytes());
    r.push(kind);
    r.extend_from_slice(name);
    r.resize(reclen, 0);
    r
}

/// The `TIOCGETA` ioctl: read a terminal's `struct termios`.
pub const TIOCGETA: u64 = 0x4048_7413;
/// `TIOCSETA`, `TIOCSETAW`, `TIOCSETAF`: set it.
pub const TIOCSETA: u64 = 0x8048_7414;
/// See [`TIOCSETA`].
pub const TIOCSETAW: u64 = 0x8048_7415;
/// See [`TIOCSETA`].
pub const TIOCSETAF: u64 = 0x8048_7416;
/// `TIOCGWINSZ`: a terminal's size (`struct winsize`, as on Linux).
pub const TIOCGWINSZ: u64 = 0x4008_7468;
/// `TIOCSWINSZ`.
pub const TIOCSWINSZ: u64 = 0x8008_7467;
/// `FIOCLEX`/`FIONCLEX`: set/clear close-on-exec.
pub const FIOCLEX: u64 = 0x2000_6601;
/// See [`FIOCLEX`].
pub const FIONCLEX: u64 = 0x2000_6602;
/// `FIONBIO`: set/clear non-blocking mode.
pub const FIONBIO: u64 = 0x8004_667e;
/// `FIONREAD`: bytes ready to read.
pub const FIONREAD: u64 = 0x4004_667f;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::Arch;

    #[test]
    fn errnos_translate() {
        assert_eq!(errno_from_linux(2), 2); // ENOENT
        assert_eq!(errno_from_linux(11), 35); // EAGAIN
        assert_eq!(errno_from_linux(38), 78); // ENOSYS
        assert_eq!(errno_from_linux(39), 66); // ENOTEMPTY
        assert_eq!(errno_from_linux(110), 60); // ETIMEDOUT
        assert_eq!(errno_from_linux(115), 36); // EINPROGRESS
    }

    #[test]
    fn open_flags_translate() {
        // O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC
        assert_eq!(
            open_flags(Arch::Aarch64, 0x1 | 0x200 | 0x400 | 0x100_0000),
            0x1 | 0x40 | 0x200 | 0x8_0000
        );
        assert_eq!(open_flags(Arch::Aarch64, 0x10_0000), 0x4000);
        assert_eq!(open_flags(Arch::X86_64, 0x10_0000), 0x1_0000);
        assert_eq!(open_flags_from_linux(Arch::Aarch64, 0x802), 0x6);
    }

    #[test]
    fn signals_translate_both_ways() {
        assert_eq!(signal_to_linux(30), 10); // SIGUSR1
        assert_eq!(signal_to_linux(20), 17); // SIGCHLD
        assert_eq!(signal_from_linux(17), 20);
        assert_eq!(signal_from_linux(9), 9);
        assert_eq!(signal_from_linux(16), 0); // SIGSTKFLT
        for d in 1..32 {
            let l = signal_to_linux(d);
            if l != 0 {
                assert_eq!(signal_from_linux(l), d);
            }
        }
        // SIGINT | SIGUSR1
        let set = (1 << 1) | (1 << 29);
        assert_eq!(sigset_to_linux(set), (1 << 1) | (1 << 9));
        assert_eq!(sigset_from_linux(sigset_to_linux(set)), set);
    }

    #[test]
    fn a_linux_stat_becomes_a_darwin_one() {
        let mut l = [0u8; 128];
        l[8..16].copy_from_slice(&42u64.to_le_bytes()); // ino
        l[16..20].copy_from_slice(&0o100_644u32.to_le_bytes()); // mode
        l[20..24].copy_from_slice(&1u32.to_le_bytes()); // nlink
        l[48..56].copy_from_slice(&6u64.to_le_bytes()); // size
        l[88..96].copy_from_slice(&1_700_000_000u64.to_le_bytes()); // mtime
        let d = stat64_from_linux(Arch::Aarch64, &l);
        assert_eq!(u16::from_le_bytes([d[4], d[5]]), 0o100_644);
        assert_eq!(u16::from_le_bytes([d[6], d[7]]), 1);
        assert_eq!(u64::from_le_bytes(d[8..16].try_into().unwrap()), 42);
        assert_eq!(u64::from_le_bytes(d[96..104].try_into().unwrap()), 6);
        assert_eq!(
            u64::from_le_bytes(d[48..56].try_into().unwrap()),
            1_700_000_000
        );
    }

    #[test]
    fn dirents_are_padded_to_eight() {
        let r = dirent64(7, 1, 4, b"bin");
        assert_eq!(r.len(), 32); // 21 + 3 + 1 -> 32
        assert_eq!(u16::from_le_bytes([r[16], r[17]]), 32);
        assert_eq!(u16::from_le_bytes([r[18], r[19]]), 3);
        assert_eq!(&r[21..25], b"bin\0");
    }
}
