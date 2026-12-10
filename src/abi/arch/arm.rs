//! The ARM EABI system-call table, for a 32-bit ARM (AArch32: armv7/armhf,
//! armv6) program, run the way Linux/arm64 runs one: an AArch32 EL0 task under
//! the aarch64 kernel (`CONFIG_COMPAT`).
//!
//! An EABI call has its number in `r7` and its arguments in `r0`-`r5` (`svc
//! #0`; the immediate is ignored). The table is arm64's AArch32 one,
//! `arch/arm64/tools/syscall_32.tbl` (the EABI entries of
//! `arch/arm/tools/syscall.tbl`, with arm64's compat entry points): the OABI
//! calls (`time`, `stime`, `alarm`, `utime`, `umount`, `getrlimit`, `select`,
//! `readdir`, `mmap`, `socketcall`, `ipc`, `syscall`) are not in it, and the
//! socket and SysV IPC calls are direct ones (281-312).
//!
//! Each call is an [`Entry`] mapping it onto its aarch64 counterpart, the same
//! data i386's table is ([`super::compat`]):
//!
//! - most are the aarch64 call `nr` once their arguments are widened
//!   ([`Entry::Call`]): an `int` sign-extended, everything else
//!   zero-extended, a 64-bit value split across two registers joined
//!   ([`Arg::Pair`]) — and under EABI such a value starts on an even register,
//!   so `pread64(fd, buf, count, pad, lo, hi)`, `truncate64(path, pad, lo,
//!   hi)`, `arm_fadvise64_64(fd, advice, off, len)`, `sync_file_range2(fd,
//!   flags, off, n)`, `fallocate(fd, mode, off, len)` and `readahead(fd, pad,
//!   off, count)` skip a register (`arch/arm64/kernel/sys32.c`); the
//!   structures the ARM EABI lays out differently are converted through a
//!   scratch copy ([`Ptr`], [`layouts`]: `stat64` and `stat`, the `time32`
//!   `timespec`/`timeval`s, `rlimit`, `rusage`, `stack_t`, `sigaction`,
//!   `statfs`, `semid64_ds`, `ustat`, ...). A call aarch64 has only in its
//!   `*at`, `2`, or `p` form (`open`, `stat`, `mkdir`, `pipe`, `fork`,
//!   `epoll_wait`, `send`, ...) is that form with constant arguments
//!   ([`Arg::K`]: `AT_FDCWD`, the flags, ...).
//! - the rest have a translation of their own ([`Compat`]): the signal calls
//!   and frames, `mmap2`, `_llseek`, `fcntl64`, `msghdr`s and `iovec` arrays,
//!   `fd_set`s, `getdents`, the SysV `*ctl`s, `statfs64`, `sysinfo`, ...;
//!   the legacy calls aarch64 has no number for at all (`dup2`, `poll`,
//!   `pause`, `utimes`, `ustat`, ...) name the kernel's handler
//!   ([`Compat::Legacy`]); and the ARM private calls (`__ARM_NR_BASE`,
//!   0x0f0000): `cacheflush` and `set_tls` are arm64's
//!   (`arch/arm64/kernel/sys_compat.c`).
//!
//! What arm64 runs as `sys_ni_syscall` (`bdflush`, `_sysctl`,
//! `nfsservctl`, `pciconfig_*`, `vserver`, `lookup_dcookie`, the private
//! `breakpoint`, `usr26`, `usr32` and `get_tls`, numbers past the table)
//! is [`Entry::Absent`], `ENOSYS`; a private number from 0x0f0800 up is
//! `SIGILL` ([`Compat::Undef`]).
//!
//! Three things differ from i386: ARM's `stat64` is 104 bytes (its 64-bit
//! fields 8-byte aligned), `struct flock64` is aarch64's `struct flock`, and
//! `epoll_event` is 16 bytes in both ABIs (only x86 packs it), so it is not
//! converted at all. Open flags need no translation either: arm64's `O_*`
//! values are ARM's (`arch/arm64/include/uapi/asm/fcntl.h`).

use super::Sysno;
pub use super::compat::{Arg, Dir, Field, Kind, Layout, Overflow, Ptr, Ret, widen};
use super::compat::{a, ap, c, f, n, p, ptr, ptrn};

/// `__ARM_NR_BASE`: the first of the ARM private calls.
pub const ARM_NR_BASE: u64 = 0x0f_0000;
/// `__ARM_NR_breakpoint`: `ENOSYS` under arm64.
pub const NR_BREAKPOINT: u64 = ARM_NR_BASE + 1;
/// `__ARM_NR_cacheflush(start, end, flags)`.
pub const NR_CACHEFLUSH: u64 = ARM_NR_BASE + 2;
/// `__ARM_NR_usr26`: `ENOSYS` under arm64.
pub const NR_USR26: u64 = ARM_NR_BASE + 3;
/// `__ARM_NR_usr32`: `ENOSYS` under arm64.
pub const NR_USR32: u64 = ARM_NR_BASE + 4;
/// `__ARM_NR_set_tls(tp)`: the user read-only thread register, `TPIDRURO`.
pub const NR_SET_TLS: u64 = ARM_NR_BASE + 5;
/// `__ARM_NR_get_tls`: `ENOSYS` under arm64 (programs read `TPIDRURO`, or
/// call the `__kuser_get_tls` helper).
pub const NR_GET_TLS: u64 = ARM_NR_BASE + 6;
/// `__ARM_NR_COMPAT_END`: a private number from here up raises `SIGILL`
/// (`compat_arm_syscall`).
pub const ARM_NR_COMPAT_END: u64 = ARM_NR_BASE + 0x800;
/// `sigreturn`, what the `[sigpage]` trampolines call.
pub const NR_SIGRETURN: u64 = 119;
/// `rt_sigreturn`.
pub const NR_RT_SIGRETURN: u64 = 173;
/// `restart_syscall`, what `r7` is set to when a call restarts that way
/// (`compat_setup_restart_syscall`).
pub const NR_RESTART_SYSCALL: u64 = 0;

/// `AT_FDCWD`, as the `*at` calls take it.
const AT_FDCWD: u64 = -100i64 as u64;
/// `AT_SYMLINK_NOFOLLOW`.
const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
/// `AT_REMOVEDIR`.
const AT_REMOVEDIR: u64 = 0x200;
/// `SIGCHLD`.
const SIGCHLD: u64 = 17;
/// `CLONE_VM | CLONE_VFORK | SIGCHLD`: `vfork`.
const VFORK_FLAGS: u64 = 0x100 | 0x4000 | SIGCHLD;
/// `O_WRONLY | O_CREAT | O_TRUNC`: `creat`.
const CREAT_FLAGS: u64 = 0o1 | 0o100 | 0o1000;

/// The calls with a translation of their own (the kernel's compat layer).
/// Where a variant shares a name with one of [`super::i386::Compat`]'s, the
/// translation is the same, with the ARM layouts ([`layouts`]) and aarch64
/// call numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compat {
    /// `nice(inc)`: `setpriority` from the current priority.
    Nice,
    /// `sigsuspend(restart, oldmask, mask)`: the first 32 signals.
    Sigsuspend,
    /// `sigprocmask(how, set, oset)` on an `old_sigset_t`.
    Sigprocmask,
    /// `sigreturn`: restore from the ARM `struct sigframe` at `sp`
    /// ([`signal`]).
    Sigreturn,
    /// `rt_sigreturn`: restore from the `struct rt_sigframe` at `sp`.
    RtSigreturn,
    RtSigtimedwait {
        time64: bool,
    },
    RtSigqueueinfo,
    RtTgsigqueueinfo,
    Getgroups16,
    Setgroups16,
    /// `_newselect(n, in, out, ex, timeval32 *)`.
    Select,
    Pselect6 {
        time64: bool,
    },
    /// `getdents`: the old `linux_dirent` with 32-bit `d_ino` and `d_off`.
    Getdents,
    /// `mmap2(addr, len, prot, flags, fd, off_4k)`: the offset in 4096-byte
    /// units (`aarch32_mmap2`).
    Mmap2,
    /// `statfs64(path, sz, buf)` / `fstatfs64(fd, sz, buf)`: `struct
    /// compat_statfs64` (84 bytes, packed), and a size of 88 is taken for
    /// 84, as ARM always has (`aarch32_statfs64`).
    Statfs64 {
        fd: bool,
    },
    Sysinfo,
    /// `_llseek(fd, high, low, loff_t *result, whence)`.
    Llseek,
    /// `fcntl` / `fcntl64`: the lock commands. `struct flock` is converted;
    /// `F_GETLK64` (12), `F_SETLK64`, `F_SETLKW64` take a `struct flock64`,
    /// which under EABI is aarch64's `struct flock` as it is
    /// ([`layouts::FLOCK64`]).
    Fcntl {
        is64: bool,
    },
    Futex,
    SchedSetaffinity,
    SchedGetaffinity,
    IoSubmit,
    Waitid,
    SetRobustList,
    GetRobustList,
    Rwv {
        write: bool,
    },
    /// `preadv(fd, vec, vlen, pos_lo, pos_hi)` (not register-pair aligned),
    /// and `preadv2` with `flags` after.
    Prwv {
        write: bool,
        flags: bool,
    },
    Vmsplice,
    ProcessVm {
        write: bool,
    },
    Sendmsg,
    Recvmsg,
    Sendmmsg,
    Recvmmsg {
        time64: bool,
    },
    Getsockopt,
    Setsockopt,
    /// `semctl`, `shmctl` and `msgctl` are the `old_` forms
    /// (`compat_sys_old_semctl`): `IPC_64` in the command picks the
    /// `*64_ds` layouts, else the old ones.
    Semctl,
    Shmctl,
    Shmat,
    Msgsnd,
    Msgrcv,
    Msgctl,
    Prctl,
    Seccomp,
    /// A legacy call aarch64 has no number for: the kernel's handler for
    /// `sys` (an x86-64-only [`Sysno`]), with the arguments widened as an
    /// [`Entry::Call`]'s are.
    Legacy {
        sys: Sysno,
        signed: u8,
        ptrs: &'static [Ptr],
    },
    /// `cacheflush(start, end, flags)`: `EINVAL` if `end < start` or
    /// `flags`, `EFAULT` if the range isn't mapped, else the instruction
    /// cache is made coherent with the range, and 0.
    Cacheflush,
    /// `set_tls(tp)`: `TPIDRURO` (what `mrc p15, 0, rX, c13, c0, 3` reads)
    /// becomes `tp`; returns 0.
    SetTls,
    /// A private number from [`ARM_NR_COMPAT_END`] up: `SIGILL`
    /// (`ILL_ILLTRP`) at the `svc`, the call returning nothing.
    Undef,
}

/// An ARM EABI system call.
pub type Entry = super::compat::Entry<Compat>;

pub mod layouts {
    //! The structures the ARM EABI lays out differently from aarch64. The
    //! generic ones (`long`s and pointers) are i386's: a 32-bit ARM `long` is
    //! an i386 one, and aarch64's structures are x86-64's (checked against
    //! both compilers' layouts of the kernel's definitions).
    use super::Kind::{C, Hi, Id16, Lfs, S, U};
    use super::{Layout, f};

    pub use super::super::i386::layouts::{
        AIO_CONTEXT, FLOCK, ID16, IOVEC, ITIMERSPEC, MQ_ATTR, MSQID64, OFF, OLD_SIGACTION,
        OLD_SIGSET, PTR_SIZE, RLIMIT, ROBUST_LIST_HEAD, RUSAGE, SHM_INFO, SHMID64, SHMINFO64,
        SIGACTION, SIGEVENT, SOCK_FPROG, STACK, STATFS, STATFS64, TIMESPEC, TIMEX, TMS,
    };

    /// ARM's `struct stat64` (`arch/arm/include/uapi/asm/stat.h`, arm64's
    /// compat one in `arch/arm64/include/asm/stat.h`): 104 bytes under EABI,
    /// `st_size`, `st_blocks` and `st_ino` 8-byte aligned, from aarch64's
    /// `struct stat` (`include/uapi/asm-generic/stat.h`, 128 bytes) as
    /// `cp_new_stat64` fills it.
    pub const STAT64: Layout = Layout {
        size32: 104,
        size64: 128,
        fields: &[
            f(0, 8, 0, 8, U),    // st_dev
            f(12, 4, 8, 8, U),   // __st_ino
            f(16, 4, 16, 4, U),  // st_mode
            f(20, 4, 20, 4, U),  // st_nlink
            f(24, 4, 24, 4, U),  // st_uid
            f(28, 4, 28, 4, U),  // st_gid
            f(32, 8, 32, 8, U),  // st_rdev
            f(48, 8, 48, 8, S),  // st_size
            f(56, 4, 56, 4, U),  // st_blksize
            f(64, 8, 64, 8, U),  // st_blocks
            f(72, 4, 72, 8, U),  // st_atime
            f(76, 4, 80, 8, U),  // st_atime_nsec
            f(80, 4, 88, 8, U),  // st_mtime
            f(84, 4, 96, 8, U),  // st_mtime_nsec
            f(88, 4, 104, 8, U), // st_ctime
            f(92, 4, 112, 8, U), // st_ctime_nsec
            f(96, 8, 8, 8, U),   // st_ino
        ],
    };
    /// arm64's `struct compat_stat` (ARM's `struct stat`: `stat`, `lstat`,
    /// `fstat`, 64 bytes), with `cp_compat_stat`'s checks: the 32-bit device
    /// numbers are new-encoded (no check), the inode, link count and size
    /// must fit.
    pub const STAT: Layout = Layout {
        size32: 64,
        size64: 128,
        fields: &[
            f(0, 4, 0, 8, U),      // st_dev
            f(4, 4, 8, 8, C),      // st_ino
            f(8, 2, 16, 4, U),     // st_mode
            f(10, 2, 20, 4, C),    // st_nlink
            f(12, 2, 24, 4, Id16), // st_uid
            f(14, 2, 28, 4, Id16), // st_gid
            f(16, 4, 32, 8, U),    // st_rdev
            f(20, 4, 48, 8, Lfs),  // st_size
            f(24, 4, 56, 4, U),    // st_blksize
            f(28, 4, 64, 8, U),    // st_blocks
            f(32, 4, 72, 8, U),    // st_atime
            f(36, 4, 80, 8, U),
            f(40, 4, 88, 8, U), // st_mtime
            f(44, 4, 96, 8, U),
            f(48, 4, 104, 8, U), // st_ctime
            f(52, 4, 112, 8, U),
        ],
    };
    /// `struct flock64` under EABI (`include/uapi/asm-generic/fcntl.h`:
    /// `l_start` 8-byte aligned, 32 bytes) is aarch64's `struct flock`.
    pub const FLOCK64: Layout = Layout {
        size32: 32,
        size64: 32,
        fields: &[
            f(0, 2, 0, 2, S),   // l_type
            f(2, 2, 2, 2, S),   // l_whence
            f(8, 8, 8, 8, S),   // l_start
            f(16, 8, 16, 8, S), // l_len
            f(24, 4, 24, 4, S), // l_pid
        ],
    };
    /// `struct compat_semid64_ds` (`include/uapi/asm-generic/sembuf.h`,
    /// 64 bytes) from aarch64's `struct semid64_ds` (88 bytes: no
    /// `__unused1`/`__unused2` as x86-64 has).
    pub const SEMID64: Layout = Layout {
        size32: 64,
        size64: 88,
        fields: &[
            f(0, 4, 0, 4, S),   // key
            f(4, 4, 4, 4, U),   // uid
            f(8, 4, 8, 4, U),   // gid
            f(12, 4, 12, 4, U), // cuid
            f(16, 4, 16, 4, U), // cgid
            f(20, 2, 20, 4, U), // mode
            f(24, 2, 24, 2, U), // seq
            f(36, 4, 48, 8, U), // sem_otime
            f(40, 4, 48, 8, Hi),
            f(44, 4, 56, 8, U), // sem_ctime
            f(48, 4, 56, 8, Hi),
            f(52, 4, 64, 8, U), // sem_nsems
        ],
    };
    /// `struct compat_ustat` (`include/linux/compat.h`, 20 bytes) from
    /// `struct ustat` (32 bytes); `f_tinode` truncated, as
    /// `compat_sys_ustat` does.
    pub const USTAT: Layout = Layout {
        size32: 20,
        size64: 32,
        fields: &[
            f(0, 4, 0, 4, S),   // f_tfree
            f(4, 4, 8, 8, U),   // f_tinode
            f(8, 6, 16, 6, U),  // f_fname
            f(14, 6, 22, 6, U), // f_fpack
        ],
    };
}

use Arg::{Id16 as I16, K, Pair, S, U};
use Compat as X;
use Dir::{In, InOut, Out, Rem};
use layouts as l;

/// Pointer arguments, shared by several calls.
const TS_IN1: &[Ptr] = &[ptr(1, In, &l::TIMESPEC)];
const TS_OUT1: &[Ptr] = &[ptr(1, Out, &l::TIMESPEC)];
const TS_IN_REM: &[Ptr] = &[ptr(0, In, &l::TIMESPEC), ptr(1, Rem, &l::TIMESPEC)];
const CLOCK_NANOSLEEP: &[Ptr] = &[ptr(2, In, &l::TIMESPEC), ptr(3, Rem, &l::TIMESPEC)];
const ITS_SET: &[Ptr] = &[ptr(2, In, &l::ITIMERSPEC), ptr(3, Out, &l::ITIMERSPEC)];
const ITS_GET: &[Ptr] = &[ptr(1, Out, &l::ITIMERSPEC)];
const ITV_SET: &[Ptr] = &[ptr(1, In, &l::ITIMERSPEC), ptr(2, Out, &l::ITIMERSPEC)];
const TV2_1: &[Ptr] = &[ptrn(1, In, &l::TIMESPEC, 2)];
const TV2_2: &[Ptr] = &[ptrn(2, In, &l::TIMESPEC, 2)];
const STAT64_1: &[Ptr] = &[ptr(1, Out, &l::STAT64)];
const STAT64_2: &[Ptr] = &[ptr(2, Out, &l::STAT64)];
const STAT_1: &[Ptr] = &[ptr(1, Out, &l::STAT)];
const STAT_2: &[Ptr] = &[ptr(2, Out, &l::STAT)];
const RLIMIT_IN: &[Ptr] = &[ptr(1, In, &l::RLIMIT)];
const RLIMIT_OUT: &[Ptr] = &[ptr(1, Out, &l::RLIMIT)];
const ID16_3: &[Ptr] = &[
    ptr(0, Out, &l::ID16),
    ptr(1, Out, &l::ID16),
    ptr(2, Out, &l::ID16),
];
const MQ_TS: &[Ptr] = &[ptr(4, In, &l::TIMESPEC)];

const fn legacy(nr: u64, sys: Sysno, signed: u8, ptrs: &'static [Ptr]) -> Entry {
    c(nr, X::Legacy { sys, signed, ptrs })
}

const fn id16(nr: u64) -> Entry {
    Entry::Call {
        nr,
        signed: 0,
        args: None,
        ptrs: &[],
        ret: Ret::Id16,
    }
}

/// The aarch64 call (or translation) for ARM EABI system call `nr` (`r7`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub const fn entry(nr: u64) -> Entry {
    match nr {
        // ---- arguments only -------------------------------------------------
        // A 64-bit value starts on an even register (`sys32.c`).
        180 => a(67, &[U(0), U(1), U(2), Pair(4, 5)]), // pread64
        181 => a(68, &[U(0), U(1), U(2), Pair(4, 5)]), // pwrite64
        193 => a(45, &[U(0), Pair(2, 3)]),             // truncate64
        194 => a(46, &[U(0), Pair(2, 3)]),             // ftruncate64
        225 => a(213, &[S(0), Pair(2, 3), U(4)]),      // readahead
        // arm_fadvise64_64(fd, advice, offset, len): fadvise64(fd, offset,
        // len, advice).
        270 => a(223, &[S(0), Pair(2, 3), Pair(4, 5), S(1)]),
        // arm_sync_file_range (sync_file_range2(fd, flags, offset, nbytes)):
        // sync_file_range(fd, offset, nbytes, flags).
        341 => a(84, &[S(0), Pair(2, 3), Pair(4, 5), U(1)]),
        352 => a(47, &[S(0), S(1), Pair(2, 3), Pair(4, 5)]), // fallocate
        368 => a(263, &[S(0), U(1), Pair(2, 3), S(4), U(5)]), // fanotify_mark
        // `compat_off_t`s.
        19 => n(62, 0b111), // lseek
        92 => n(45, 0b10),  // truncate
        93 => n(46, 0b10),  // ftruncate
        // What aarch64 has only in its `*at` (or `2`, `p`) form.
        5 => a(56, &[K(AT_FDCWD), U(0), S(1), U(2)]), // open
        8 => a(56, &[K(AT_FDCWD), U(0), K(CREAT_FLAGS), U(1)]), // creat
        9 => a(37, &[K(AT_FDCWD), U(0), K(AT_FDCWD), U(1), K(0)]), // link
        10 => a(35, &[K(AT_FDCWD), U(0), K(0)]),      // unlink
        14 => a(33, &[K(AT_FDCWD), U(0), U(1), U(2)]), // mknod
        15 => a(53, &[K(AT_FDCWD), U(0), U(1)]),      // chmod
        33 => a(48, &[K(AT_FDCWD), U(0), S(1)]),      // access
        38 => a(38, &[K(AT_FDCWD), U(0), K(AT_FDCWD), U(1)]), // rename
        39 => a(34, &[K(AT_FDCWD), U(0), U(1)]),      // mkdir
        40 => a(35, &[K(AT_FDCWD), U(0), K(AT_REMOVEDIR)]), // rmdir
        83 => a(36, &[U(0), K(AT_FDCWD), U(1)]),      // symlink
        85 => a(78, &[K(AT_FDCWD), U(0), U(1), S(2)]), // readlink
        212 => a(54, &[K(AT_FDCWD), U(0), U(1), U(2), K(0)]), // chown32
        198 => a(54, &[K(AT_FDCWD), U(0), U(1), U(2), K(AT_SYMLINK_NOFOLLOW)]), // lchown32
        42 => a(59, &[U(0), K(0)]),                   // pipe: pipe2(fds, 0)
        65 => a(155, &[K(0)]),                        // getpgrp: getpgid(0)
        316 => a(26, &[K(0)]),                        // inotify_init
        351 => a(19, &[U(0), K(0)]),                  // eventfd: eventfd2(n, 0)
        349 => a(74, &[S(0), U(1), U(2), K(0)]),      // signalfd: signalfd4
        // epoll_wait: epoll_pwait with no signal mask.
        252 => a(22, &[S(0), U(1), S(2), S(3), K(0), K(8)]),
        289 => a(206, &[S(0), U(1), U(2), U(3), K(0), K(0)]), // send: sendto
        291 => a(207, &[S(0), U(1), U(2), U(3), K(0), K(0)]), // recv: recvfrom
        // fork and vfork are clone(flags, 0, ...), arm64 having only `clone`.
        2 => a(220, &[K(SIGCHLD), K(0), K(0), K(0), K(0)]),
        190 => a(220, &[K(VFORK_FLAGS), K(0), K(0), K(0), K(0)]),
        // 16-bit user and group IDs.
        16 => a(
            54,
            &[K(AT_FDCWD), U(0), I16(1), I16(2), K(AT_SYMLINK_NOFOLLOW)],
        ), // lchown16
        182 => a(54, &[K(AT_FDCWD), U(0), I16(1), I16(2), K(0)]), // chown16
        95 => a(55, &[U(0), I16(1), I16(2)]),                     // fchown16
        23 => a(146, &[I16(0)]),                                  // setuid16
        46 => a(144, &[I16(0)]),                                  // setgid16
        70 => a(145, &[I16(0), I16(1)]),                          // setreuid16
        71 => a(143, &[I16(0), I16(1)]),                          // setregid16
        138 => a(151, &[I16(0)]),                                 // setfsuid16
        139 => a(152, &[I16(0)]),                                 // setfsgid16
        164 => a(147, &[I16(0), I16(1), I16(2)]),                 // setresuid16
        170 => a(149, &[I16(0), I16(1), I16(2)]),                 // setresgid16
        24 => id16(174),                                          // getuid16
        47 => id16(176),                                          // getgid16
        49 => id16(175),                                          // geteuid16
        50 => id16(177),                                          // getegid16
        165 => p(148, 0, ID16_3),                                 // getresuid16
        171 => p(150, 0, ID16_3),                                 // getresgid16
        // The 32-bit ID calls are the native ones.
        199 => n(174, 0),   // getuid32
        200 => n(176, 0),   // getgid32
        201 => n(175, 0),   // geteuid32
        202 => n(177, 0),   // getegid32
        203 => n(145, 0),   // setreuid32
        204 => n(143, 0),   // setregid32
        205 => n(158, 0b1), // getgroups32
        206 => n(159, 0b1), // setgroups32
        207 => n(55, 0),    // fchown32
        208 => n(147, 0),   // setresuid32
        209 => n(148, 0),   // getresuid32
        210 => n(149, 0),   // setresgid32
        211 => n(150, 0),   // getresgid32
        213 => n(146, 0),   // setuid32
        214 => n(144, 0),   // setgid32
        215 => n(151, 0),   // setfsuid32
        216 => n(152, 0),   // setfsgid32
        // The 64-bit time calls (`*_time64`) have aarch64's layouts.
        403 => n(113, 0b1),   // clock_gettime64
        404 => n(112, 0b1),   // clock_settime64
        405 => n(266, 0b1),   // clock_adjtime64
        406 => n(114, 0b1),   // clock_getres_time64
        407 => n(115, 0b11),  // clock_nanosleep_time64
        408 => n(108, 0b1),   // timer_gettime64
        409 => n(110, 0b11),  // timer_settime64
        410 => n(87, 0b1),    // timerfd_gettime64
        411 => n(86, 0b11),   // timerfd_settime64
        412 => n(88, 0b1001), // utimensat_time64
        414 => n(73, 0),      // ppoll_time64
        416 => p(292, 0b110, const { &[ptr(5, In, &l::PTR_SIZE)] }), // io_pgetevents_time64
        418 => n(182, 0b1),   // mq_timedsend_time64
        419 => n(183, 0b1),   // mq_timedreceive_time64
        420 => n(192, 0b1),   // semtimedop_time64
        422 => n(98, 0b10_0000), // futex_time64
        423 => n(127, 0b1),   // sched_rr_get_interval_time64
        // ---- structures -----------------------------------------------------
        106 => ap(79, &[K(AT_FDCWD), U(0), U(1), K(0)], STAT_2), // stat
        107 => ap(
            79,
            &[K(AT_FDCWD), U(0), U(1), K(AT_SYMLINK_NOFOLLOW)],
            STAT_2,
        ), // lstat
        108 => p(80, 0, STAT_1),                                 // fstat
        195 => ap(79, &[K(AT_FDCWD), U(0), U(1), K(0)], STAT64_2), // stat64
        196 => ap(
            79,
            &[K(AT_FDCWD), U(0), U(1), K(AT_SYMLINK_NOFOLLOW)],
            STAT64_2,
        ), // lstat64
        197 => p(80, 0, STAT64_1),                               // fstat64
        327 => p(79, 0b1001, STAT64_2),                          // fstatat64
        99 => p(43, 0, const { &[ptr(1, Out, &l::STATFS)] }),    // statfs
        100 => p(44, 0, const { &[ptr(1, Out, &l::STATFS)] }),   // fstatfs
        43 => p(153, 0, const { &[ptr(0, Out, &l::TMS)] }),      // times
        73 => ap(136, &[U(0), K(8)], const { &[ptr(0, Out, &l::OLD_SIGSET)] }), // sigpending
        75 => p(164, 0, RLIMIT_IN),                              // setrlimit
        191 => p(163, 0, RLIMIT_OUT),                            // ugetrlimit
        77 => p(165, 0b1, const { &[ptr(1, Out, &l::RUSAGE)] }), // getrusage
        114 => p(260, 0b101, const { &[ptr(3, Out, &l::RUSAGE)] }), // wait4
        78 => p(169, 0, const { &[ptr(0, Out, &l::TIMESPEC)] }), // gettimeofday
        79 => p(170, 0, const { &[ptr(0, In, &l::TIMESPEC)] }),  // settimeofday
        104 => p(103, 0b1, ITV_SET),                             // setitimer
        105 => p(102, 0b1, const { &[ptr(1, Out, &l::ITIMERSPEC)] }), // getitimer
        124 => p(171, 0, const { &[ptr(0, InOut, &l::TIMEX)] }), // adjtimex
        372 => p(266, 0b1, const { &[ptr(1, InOut, &l::TIMEX)] }), // clock_adjtime
        161 => p(127, 0b1, TS_OUT1),                             // sched_rr_get_interval
        162 => p(101, 0, TS_IN_REM),                             // nanosleep
        186 => p(
            132,
            0,
            const { &[ptr(0, In, &l::STACK), ptr(1, Out, &l::STACK)] },
        ), // sigaltstack
        187 => p(71, 0b11, const { &[ptr(2, InOut, &l::OFF)] }), // sendfile
        243 => p(0, 0, const { &[ptr(1, InOut, &l::AIO_CONTEXT)] }), // io_setup
        245 => p(4, 0b110, const { &[ptr(4, In, &l::TIMESPEC)] }), // io_getevents
        399 => p(
            292,
            0b110,
            const { &[ptr(4, In, &l::TIMESPEC), ptr(5, In, &l::PTR_SIZE)] },
        ), // io_pgetevents
        257 => p(107, 0b1, const { &[ptr(1, In, &l::SIGEVENT)] }), // timer_create
        258 => p(110, 0b11, ITS_SET),                            // timer_settime
        259 => p(108, 0b1, ITS_GET),                             // timer_gettime
        262 => p(112, 0b1, TS_IN1),                              // clock_settime
        263 => p(113, 0b1, TS_OUT1),                             // clock_gettime
        264 => p(114, 0b1, TS_OUT1),                             // clock_getres
        265 => p(115, 0b11, CLOCK_NANOSLEEP),                    // clock_nanosleep
        348 => p(88, 0b1001, TV2_2),                             // utimensat
        274 => p(180, 0b10, const { &[ptr(3, In, &l::MQ_ATTR)] }), // mq_open
        276 => p(182, 0b1, MQ_TS),                               // mq_timedsend
        277 => p(183, 0b1, MQ_TS),                               // mq_timedreceive
        278 => p(184, 0b1, const { &[ptr(1, In, &l::SIGEVENT)] }), // mq_notify
        279 => p(
            185,
            0b1,
            const { &[ptr(1, In, &l::MQ_ATTR), ptr(2, Out, &l::MQ_ATTR)] },
        ), // mq_getsetattr
        312 => p(192, 0b1, const { &[ptr(3, In, &l::TIMESPEC)] }), // semtimedop
        336 => p(73, 0, const { &[ptr(2, Rem, &l::TIMESPEC)] }), // ppoll
        353 => p(86, 0b11, ITS_SET),                             // timerfd_settime
        354 => p(87, 0b1, ITS_GET),                              // timerfd_gettime
        // The handler gets an ARM signal frame (the task is an AArch32 one).
        67 => ap(
            134,
            &[S(0), U(1), U(2), K(8)],
            const {
                &[
                    ptr(1, In, &l::OLD_SIGACTION),
                    ptr(2, Out, &l::OLD_SIGACTION),
                ]
            },
        ), // sigaction
        174 => p(
            134,
            0b1,
            const { &[ptr(1, In, &l::SIGACTION), ptr(2, Out, &l::SIGACTION)] },
        ), // rt_sigaction
        // Same layouts in both ABIs (`compat_sigset_t` is aarch64's
        // `sigset_t`, `epoll_event` 16 bytes in both, `loff_t *`s).
        175 => n(135, 0b1),   // rt_sigprocmask
        176 => n(136, 0),     // rt_sigpending
        179 => n(133, 0),     // rt_sigsuspend
        355 => n(74, 0b101),  // signalfd4
        346 => n(22, 0b1101), // epoll_pwait
        441 => n(441, 0b111), // epoll_pwait2
        292 => n(207, 0b1),   // recvfrom
        322 => n(56, 0b101),  // openat
        371 => n(265, 0b101), // open_by_handle_at
        54 => n(29, 0),       // ioctl
        239 => n(71, 0b11),   // sendfile64
        285 => n(202, 0b1),   // accept
        298 => n(193, 0b1),   // semop
        311 => n(219, 0b1),   // keyctl
        347 => n(104, 0),     // kexec_load
        401 => n(294, 0),     // kexec_file_load
        26 => n(117, 0b11),   // ptrace: compat_sys_ptrace
        // ---- translations of their own --------------------------------------
        // `execve` reads its pointer arrays at the caller's width; `clone`
        // has arm64's argument order (`CLONE_BACKWARDS`: flags, stack,
        // parent_tid, tls, child_tid), and its `CLONE_SETTLS` value is the
        // child's `TPIDRURO`, as `set_tls`'s.
        11 => n(221, 0),
        387 => n(281, 0b1_0001),
        120 => n(220, 0),
        435 => n(435, 0),
        34 => c(140, X::Nice),
        72 => c(133, X::Sigsuspend),
        126 => c(135, X::Sigprocmask),
        119 => c(139, X::Sigreturn),
        173 => c(139, X::RtSigreturn),
        177 => c(137, X::RtSigtimedwait { time64: false }),
        421 => c(137, X::RtSigtimedwait { time64: true }),
        178 => c(138, X::RtSigqueueinfo),
        363 => c(240, X::RtTgsigqueueinfo),
        80 => c(158, X::Getgroups16),
        81 => c(159, X::Setgroups16),
        142 => c(72, X::Select),
        335 => c(72, X::Pselect6 { time64: false }),
        413 => c(72, X::Pselect6 { time64: true }),
        141 => c(61, X::Getdents),
        192 => c(222, X::Mmap2),
        266 => c(43, X::Statfs64 { fd: false }),
        267 => c(44, X::Statfs64 { fd: true }),
        116 => c(179, X::Sysinfo),
        140 => c(62, X::Llseek),
        55 => c(25, X::Fcntl { is64: false }),
        221 => c(25, X::Fcntl { is64: true }),
        240 => c(98, X::Futex),
        241 => c(122, X::SchedSetaffinity),
        242 => c(123, X::SchedGetaffinity),
        246 => c(2, X::IoSubmit),
        280 => c(95, X::Waitid),
        338 => c(99, X::SetRobustList),
        339 => c(100, X::GetRobustList),
        145 => c(65, X::Rwv { write: false }),
        146 => c(66, X::Rwv { write: true }),
        361 => c(
            69,
            X::Prwv {
                write: false,
                flags: false,
            },
        ),
        362 => c(
            70,
            X::Prwv {
                write: true,
                flags: false,
            },
        ),
        392 => c(
            286,
            X::Prwv {
                write: false,
                flags: true,
            },
        ),
        393 => c(
            287,
            X::Prwv {
                write: true,
                flags: true,
            },
        ),
        343 => c(75, X::Vmsplice),
        376 => c(270, X::ProcessVm { write: false }),
        377 => c(271, X::ProcessVm { write: true }),
        296 => c(211, X::Sendmsg),
        297 => c(212, X::Recvmsg),
        374 => c(269, X::Sendmmsg),
        365 => c(243, X::Recvmmsg { time64: false }),
        417 => c(243, X::Recvmmsg { time64: true }),
        295 => c(209, X::Getsockopt),
        294 => c(208, X::Setsockopt),
        300 => c(191, X::Semctl),
        308 => c(195, X::Shmctl),
        305 => c(196, X::Shmat),
        301 => c(189, X::Msgsnd),
        302 => c(188, X::Msgrcv),
        304 => c(187, X::Msgctl),
        172 => c(167, X::Prctl),
        383 => c(277, X::Seccomp),
        // What aarch64 has no number for: the kernel's handlers.
        63 => legacy(24, Sysno::Dup2, 0, &[]),      // dup2
        168 => legacy(73, Sysno::Poll, 0b100, &[]), // poll
        250 => legacy(20, Sysno::EpollCreate, 0b1, &[]), // epoll_create
        29 => legacy(u64::MAX, Sysno::Pause, 0, &[]), // pause
        269 => legacy(88, Sysno::Utimes, 0, TV2_1), // utimes
        326 => legacy(88, Sysno::Futimesat, 0b1, TV2_2), // futimesat
        62 => legacy(
            u64::MAX,
            Sysno::Ustat,
            0,
            const { &[ptr(1, Out, &l::USTAT)] },
        ), // ustat
        135 => legacy(u64::MAX, Sysno::Sysfs, 0b1, &[]), // sysfs
        86 => legacy(u64::MAX, Sysno::Uselib, 0, &[]), // uselib
        // The ARM private calls arm64 has (`compat_arm_syscall`).
        NR_CACHEFLUSH => c(u64::MAX, X::Cacheflush),
        NR_SET_TLS => c(u64::MAX, X::SetTls),
        // `scno` is an `int` there: a number with bit 31 set is below
        // `__ARM_NR_COMPAT_END`, `ENOSYS`.
        ARM_NR_COMPAT_END..=0x7fff_ffff => c(u64::MAX, X::Undef),
        // ---- the rest are the native calls, with their `int`s sign-extended
        // (as in i386's table, from the kernel's SYSCALL_DEFINE prototypes) --
        0 => n(128, 0b0),         // restart_syscall
        1 => n(93, 0b1),          // exit
        3 => n(63, 0b0),          // read
        4 => n(64, 0b0),          // write
        6 => n(57, 0b0),          // close
        12 => n(49, 0b0),         // chdir
        20 => n(172, 0b0),        // getpid
        21 => n(40, 0b0),         // mount
        36 => n(81, 0b0),         // sync
        37 => n(129, 0b11),       // kill
        41 => n(23, 0b0),         // dup
        45 => n(214, 0b0),        // brk
        51 => n(89, 0b0),         // acct
        52 => n(39, 0b10),        // umount2
        57 => n(154, 0b11),       // setpgid
        60 => n(166, 0b1),        // umask
        61 => n(51, 0b0),         // chroot
        64 => n(173, 0b0),        // getppid
        66 => n(157, 0b0),        // setsid
        74 => n(161, 0b10),       // sethostname
        87 => n(224, 0b10),       // swapon
        88 => n(142, 0b11),       // reboot
        91 => n(215, 0b0),        // munmap
        94 => n(52, 0b0),         // fchmod
        96 => n(141, 0b11),       // getpriority
        97 => n(140, 0b111),      // setpriority
        103 => n(116, 0b101),     // syslog
        111 => n(58, 0b0),        // vhangup
        115 => n(225, 0b0),       // swapoff
        118 => n(82, 0b0),        // fsync
        121 => n(162, 0b10),      // setdomainname
        122 => n(160, 0b0),       // uname
        125 => n(226, 0b0),       // mprotect
        128 => n(105, 0b0),       // init_module
        129 => n(106, 0b0),       // delete_module
        131 => n(60, 0b0),        // quotactl
        132 => n(155, 0b1),       // getpgid
        133 => n(50, 0b0),        // fchdir
        136 => n(92, 0b0),        // personality
        143 => n(32, 0b0),        // flock
        144 => n(227, 0b100),     // msync
        147 => n(156, 0b1),       // getsid
        148 => n(83, 0b0),        // fdatasync
        150 => n(228, 0b0),       // mlock
        151 => n(229, 0b0),       // munlock
        152 => n(230, 0b1),       // mlockall
        153 => n(231, 0b0),       // munlockall
        154 => n(118, 0b1),       // sched_setparam
        155 => n(121, 0b1),       // sched_getparam
        156 => n(119, 0b11),      // sched_setscheduler
        157 => n(120, 0b1),       // sched_getscheduler
        158 => n(124, 0b0),       // sched_yield
        159 => n(125, 0b1),       // sched_get_priority_max
        160 => n(126, 0b1),       // sched_get_priority_min
        163 => n(216, 0b0),       // mremap
        183 => n(17, 0b0),        // getcwd
        184 => n(90, 0b0),        // capget
        185 => n(91, 0b0),        // capset
        217 => n(61, 0b0),        // getdents64
        218 => n(41, 0b0),        // pivot_root
        219 => n(232, 0b0),       // mincore
        220 => n(233, 0b100),     // madvise
        224 => n(178, 0b0),       // gettid
        226 => n(5, 0b1_0000),    // setxattr
        227 => n(6, 0b1_0000),    // lsetxattr
        228 => n(7, 0b1_0001),    // fsetxattr
        229 => n(8, 0b0),         // getxattr
        230 => n(9, 0b0),         // lgetxattr
        231 => n(10, 0b1),        // fgetxattr
        232 => n(11, 0b0),        // listxattr
        233 => n(12, 0b0),        // llistxattr
        234 => n(13, 0b1),        // flistxattr
        235 => n(14, 0b0),        // removexattr
        236 => n(15, 0b0),        // lremovexattr
        237 => n(16, 0b1),        // fremovexattr
        238 => n(130, 0b11),      // tkill
        244 => n(1, 0b0),         // io_destroy
        247 => n(3, 0b0),         // io_cancel
        248 => n(94, 0b1),        // exit_group
        251 => n(21, 0b111),      // epoll_ctl
        253 => n(234, 0b0),       // remap_file_pages
        256 => n(96, 0b0),        // set_tid_address
        260 => n(109, 0b1),       // timer_getoverrun
        261 => n(111, 0b1),       // timer_delete
        268 => n(131, 0b111),     // tgkill
        275 => n(181, 0b0),       // mq_unlink
        281 => n(198, 0b111),     // socket
        282 => n(200, 0b101),     // bind
        283 => n(203, 0b101),     // connect
        284 => n(201, 0b11),      // listen
        286 => n(204, 0b1),       // getsockname
        287 => n(205, 0b1),       // getpeername
        288 => n(199, 0b111),     // socketpair
        290 => n(206, 0b10_0001), // sendto
        293 => n(210, 0b11),      // shutdown
        299 => n(190, 0b111),     // semget
        303 => n(186, 0b11),      // msgget
        306 => n(197, 0b0),       // shmdt
        307 => n(194, 0b101),     // shmget
        309 => n(217, 0b0),       // add_key
        310 => n(218, 0b0),       // request_key
        314 => n(30, 0b111),      // ioprio_set
        315 => n(31, 0b11),       // ioprio_get
        317 => n(27, 0b1),        // inotify_add_watch
        318 => n(28, 0b11),       // inotify_rm_watch
        319 => n(235, 0b0),       // mbind
        320 => n(236, 0b0),       // get_mempolicy
        321 => n(237, 0b1),       // set_mempolicy
        323 => n(34, 0b1),        // mkdirat
        324 => n(33, 0b1),        // mknodat
        325 => n(54, 0b1_0001),   // fchownat
        328 => n(35, 0b101),      // unlinkat
        329 => n(38, 0b101),      // renameat
        330 => n(37, 0b1_0101),   // linkat
        331 => n(36, 0b10),       // symlinkat
        332 => n(78, 0b1001),     // readlinkat
        333 => n(53, 0b1),        // fchmodat
        334 => n(48, 0b101),      // faccessat
        337 => n(97, 0b0),        // unshare
        340 => n(76, 0b101),      // splice
        342 => n(77, 0b11),       // tee
        344 => n(239, 0b10_0001), // move_pages
        345 => n(168, 0b0),       // getcpu
        350 => n(85, 0b11),       // timerfd_create
        356 => n(19, 0b10),       // eventfd2
        357 => n(20, 0b1),        // epoll_create1
        358 => n(24, 0b100),      // dup3
        359 => n(59, 0b10),       // pipe2
        360 => n(26, 0b1),        // inotify_init1
        364 => n(241, 0b1110),    // perf_event_open
        366 => n(242, 0b1001),    // accept4
        367 => n(262, 0b0),       // fanotify_init
        369 => n(261, 0b1),       // prlimit64
        370 => n(264, 0b1_0001),  // name_to_handle_at
        373 => n(267, 0b1),       // syncfs
        375 => n(268, 0b11),      // setns
        378 => n(272, 0b111),     // kcmp
        379 => n(273, 0b101),     // finit_module
        380 => n(274, 0b1),       // sched_setattr
        381 => n(275, 0b1),       // sched_getattr
        382 => n(276, 0b101),     // renameat2
        384 => n(278, 0b0),       // getrandom
        385 => n(279, 0b0),       // memfd_create
        386 => n(280, 0b1),       // bpf
        388 => n(282, 0b1),       // userfaultfd
        389 => n(283, 0b101),     // membarrier
        390 => n(284, 0b100),     // mlock2
        391 => n(285, 0b101),     // copy_file_range
        394 => n(288, 0b1000),    // pkey_mprotect
        395 => n(289, 0b0),       // pkey_alloc
        396 => n(290, 0b1),       // pkey_free
        397 => n(291, 0b1),       // statx
        398 => n(293, 0b100),     // rseq
        400 => n(238, 0b1),       // migrate_pages
        424 => n(424, 0b11),      // pidfd_send_signal
        425 => n(425, 0b0),       // io_uring_setup
        426 => n(426, 0b0),       // io_uring_enter
        427 => n(427, 0b0),       // io_uring_register
        428 => n(428, 0b1),       // open_tree
        429 => n(429, 0b101),     // move_mount
        430 => n(430, 0b0),       // fsopen
        431 => n(431, 0b1_0001),  // fsconfig
        432 => n(432, 0b1),       // fsmount
        433 => n(433, 0b1),       // fspick
        434 => n(434, 0b1),       // pidfd_open
        436 => n(436, 0b0),       // close_range
        437 => n(437, 0b1),       // openat2
        438 => n(438, 0b11),      // pidfd_getfd
        439 => n(439, 0b1101),    // faccessat2
        440 => n(440, 0b1001),    // process_madvise
        442 => n(442, 0b1),       // mount_setattr
        443 => n(443, 0b0),       // quotactl_fd
        444 => n(444, 0b0),       // landlock_create_ruleset
        445 => n(445, 0b1),       // landlock_add_rule
        446 => n(446, 0b1),       // landlock_restrict_self
        448 => n(448, 0b1),       // process_mrelease
        449 => n(449, 0b1_0000),  // futex_waitv
        450 => n(450, 0b0),       // set_mempolicy_home_node
        451 => n(451, 0b0),       // cachestat
        452 => n(452, 0b1),       // fchmodat2
        453 => n(453, 0b0),       // map_shadow_stack
        454 => n(454, 0b100),     // futex_wake
        455 => n(455, 0b10_0000), // futex_wait
        456 => n(456, 0b1100),    // futex_requeue
        457 => n(457, 0b0),       // statmount
        458 => n(458, 0b0),       // listmount
        459 => n(459, 0b0),       // lsm_get_self_attr
        460 => n(460, 0b0),       // lsm_set_self_attr
        461 => n(461, 0b0),       // lsm_list_modules
        462 => n(462, 0b0),       // mseal
        463 => n(463, 0b1),       // setxattrat
        464 => n(464, 0b1),       // getxattrat
        465 => n(465, 0b1),       // listxattrat
        466 => n(466, 0b1),       // removexattrat
        467 => n(467, 0b1),       // open_tree_attr
        468 => n(468, 0b1),       // file_getattr
        469 => n(469, 0b1),       // file_setattr
        470 => n(470, 0b0),       // listns
        471 => n(471, 0b0),       // rseq_slice_yield
        // The OABI-only calls (`time`, `stime`, `alarm`, `utime`, `umount`,
        // `getrlimit`, `select`, `readdir`, `mmap`, `socketcall`, `syscall`,
        // `ipc`), arm64's `sys_ni_syscall`s (`bdflush`, `_sysctl`,
        // `nfsservctl`, `lookup_dcookie`, `vserver`, `pciconfig_*`), the
        // private `breakpoint`, `usr26`, `usr32` and `get_tls`, and numbers
        // past the table.
        _ => Entry::Absent,
    }
}

pub mod signal {
    //! The ARM signal frames arm64 builds for an AArch32 task
    //! (`arch/arm64/kernel/signal32.c`, `arch/arm64/include/asm/signal32.h`),
    //! the layouts of arm's `arch/arm/kernel/signal.h` and
    //! `arch/arm/include/asm/ucontext.h` but for `retcode[2]` (arm64 never
    //! writes code in the frame: the handler returns through the
    //! `[sigpage]`, `crate::vcpu::kuser32`). Offsets in bytes.
    //!
    //! Delivery: the frame goes at `(sp - size) & !7` (`sp` the alternate
    //! stack's top when it applies); `r0` is the signal (`r1` the
    //! `siginfo`'s address and `r2` the `ucontext`'s for an `rt` frame),
    //! `sp` the frame, `lr` the `sa_restorer` with `SA_RESTORER` or the
    //! `[sigpage]` trampoline, `pc` the handler with `CPSR.T` its bit 0, the
    //! IT bits and `E` cleared. `sigreturn`/`rt_sigreturn` find the frame
    //! at `sp` (`SIGSEGV` unless 8-byte aligned), restore `r0`-`pc` and
    //! `cpsr` (keeping [`CPSR_SIGRETURN_KEEP`] and forcing user mode when
    //! it isn't a valid user one, which is a bad frame), the mask, and the
    //! VFP block (a bad magic or size is a bad frame), and return `r0`.

    /// `struct sigcontext` (21 words).
    pub const SIGCONTEXT_SIZE: usize = 84;
    pub const SC_TRAP_NO: usize = 0;
    pub const SC_ERROR_CODE: usize = 4;
    pub const SC_OLDMASK: usize = 8;
    /// `arm_r0`; `r`n is at `SC_R0 + 4 * n` through `arm_pc` (`r15`).
    pub const SC_R0: usize = 12;
    pub const SC_FP: usize = SC_R0 + 4 * 11;
    pub const SC_IP: usize = SC_R0 + 4 * 12;
    pub const SC_SP: usize = SC_R0 + 4 * 13;
    pub const SC_LR: usize = SC_R0 + 4 * 14;
    pub const SC_PC: usize = SC_R0 + 4 * 15;
    pub const SC_CPSR: usize = 76;
    pub const SC_FAULT_ADDRESS: usize = 80;

    /// `struct ucontext` (`compat_ucontext`).
    pub const UC_FLAGS: usize = 0;
    pub const UC_LINK: usize = 4;
    /// A `compat_stack_t` (12 bytes).
    pub const UC_STACK: usize = 8;
    pub const UC_MCONTEXT: usize = 20;
    /// A `compat_sigset_t` (8 bytes), then room up to 128 bytes.
    pub const UC_SIGMASK: usize = 104;
    /// `uc_regspace[128]`, 8-byte aligned: the coprocessor blocks.
    pub const UC_REGSPACE: usize = 232;
    pub const UCONTEXT_SIZE: usize = 744;
    /// `uc_flags` of a non-`rt` frame (`compat_setup_frame`); 0 for `rt`.
    pub const UC_FLAGS_SIGFRAME: u32 = 0x5ac3_c35a;

    /// `struct sigframe`: the `ucontext`, then `retcode[2]`.
    pub const SIGFRAME_UC: usize = 0;
    pub const SIGFRAME_RETCODE: usize = UCONTEXT_SIZE;
    pub const SIGFRAME_SIZE: usize = 752;
    /// `struct rt_sigframe`: the `compat_siginfo` (128 bytes), then a
    /// `struct sigframe`.
    pub const RT_SIGFRAME_INFO: usize = 0;
    pub const RT_SIGFRAME_SIG: usize = 128;
    pub const RT_SIGFRAME_SIZE: usize = RT_SIGFRAME_SIG + SIGFRAME_SIZE;

    /// The VFP block at the start of `uc_regspace` (`struct
    /// compat_vfp_sigframe`, 8-byte aligned): no iWMMXt block before it.
    pub const VFP_MAGIC: u32 = 0x5646_5001;
    /// `VFP_STORAGE_SIZE`: the block's size, stored after the magic.
    pub const VFP_STORAGE_SIZE: usize = 0x120;
    pub const VFP_OFF_MAGIC: usize = 0;
    pub const VFP_OFF_SIZE: usize = 4;
    /// `d0`-`d31` (`fpregs[32]`, 64 bits each): `d2n`/`d2n+1` are the low and
    /// high halves of the 128-bit `qn`.
    pub const VFP_OFF_FPREGS: usize = 8;
    /// `fpscr`: `FPSR & VFP_FPSCR_STAT_MASK | FPCR & VFP_FPSCR_CTRL_MASK`.
    pub const VFP_OFF_FPSCR: usize = 264;
    /// `fpexc` (arm64 writes [`VFP_FPEXC`]), `fpinst`, `fpinst2` (0).
    pub const VFP_OFF_FPEXC: usize = 272;
    pub const VFP_OFF_FPINST: usize = 276;
    pub const VFP_OFF_FPINST2: usize = 280;
    /// `FPEXC.EN`: what arm64 saves as `fpexc`.
    pub const VFP_FPEXC: u32 = 1 << 30;
    /// `VFP_FPSCR_STAT_MASK` (`arch/arm64/include/asm/fpsimd.h`): the
    /// `FPSCR` bits that are `FPSR`'s.
    pub const VFP_FPSCR_STAT_MASK: u32 = 0xf800_009f;
    /// `VFP_FPSCR_CTRL_MASK`: the `FPSCR` bits that are `FPCR`'s.
    pub const VFP_FPSCR_CTRL_MASK: u32 = 0x07f7_9f00;
    /// The `aux_sigframe`'s `end_magic`, after the VFP block: 0.
    pub const AUX_END_MAGIC: usize = UC_REGSPACE + VFP_STORAGE_SIZE;

    /// The ARM `CPSR` bits (`arch/arm64/include/asm/ptrace.h`).
    pub const CPSR_MODE_MASK: u32 = 0x1f;
    pub const CPSR_MODE_USR: u32 = 0x10;
    pub const CPSR_T: u32 = 1 << 5;
    pub const CPSR_F: u32 = 1 << 6;
    pub const CPSR_I: u32 = 1 << 7;
    pub const CPSR_A: u32 = 1 << 8;
    pub const CPSR_E: u32 = 1 << 9;
    pub const CPSR_GE_MASK: u32 = 0x000f_0000;
    pub const CPSR_IT_MASK: u32 = 0x0600_fc00;
    pub const CPSR_Q: u32 = 1 << 27;
    pub const CPSR_NZCV: u32 = 0xf000_0000;
    /// What `sigreturn` keeps of a saved `cpsr` that isn't a valid user one
    /// (`valid_compat_regs`), with the mode then forced to user.
    pub const CPSR_SIGRETURN_KEEP: u32 =
        CPSR_NZCV | CPSR_Q | CPSR_IT_MASK | CPSR_GE_MASK | CPSR_E | CPSR_T;
}

#[cfg(test)]
mod tests {
    use super::super::compat::{get, put};
    use super::*;

    #[test]
    fn eabi_numbers_map_to_their_aarch64_calls() {
        assert_eq!(entry(4), n(64, 0)); // write
        assert_eq!(entry(3), n(63, 0)); // read
        assert_eq!(entry(248), n(94, 1)); // exit_group
        assert_eq!(entry(322), n(56, 0b101)); // openat
        assert_eq!(entry(120), n(220, 0)); // clone, CLONE_BACKWARDS order
        assert_eq!(entry(192), c(222, Compat::Mmap2));
        assert_eq!(entry(119).nr64(), Some(139));
        assert_eq!(entry(NR_SET_TLS), c(u64::MAX, Compat::SetTls));
        assert_eq!(entry(NR_CACHEFLUSH), c(u64::MAX, Compat::Cacheflush));
    }

    #[test]
    fn oabi_and_unimplemented_calls_are_absent() {
        // OABI-only: time, stime, alarm, utime, umount, getrlimit, select,
        // readdir, mmap, socketcall, syscall, ipc.
        for nr in [13, 22, 25, 27, 30, 76, 82, 89, 90, 102, 113, 117] {
            assert_eq!(entry(nr), Entry::Absent, "{nr}");
        }
        // Holes and arm64's ni_syscalls.
        for nr in [
            7, 17, 18, 31, 134, 149, 169, 249, 271, 272, 273, 313, 402, 415, 447,
        ] {
            assert_eq!(entry(nr), Entry::Absent, "{nr}");
        }
        for nr in [
            NR_BREAKPOINT,
            NR_USR26,
            NR_USR32,
            NR_GET_TLS,
            0xf_07ff,
            472,
            1000,
        ] {
            assert_eq!(entry(nr), Entry::Absent, "{nr:#x}");
        }
        assert_eq!(entry(ARM_NR_COMPAT_END), c(u64::MAX, Compat::Undef));
        assert_eq!(entry(0x7fff_ffff), c(u64::MAX, Compat::Undef));
        assert_eq!(entry(0x8000_0000), Entry::Absent);
    }

    /// Every number arm64's AArch32 table (`syscall_32.tbl`, Linux 7.2) has
    /// an entry point for is mapped; the rest are absent.
    #[test]
    fn the_table_covers_arm64s_compat_table() {
        const NI: &[u64] = &[134, 149, 169, 249, 271, 272, 273, 313];
        let mut mapped = 0;
        for nr in 0..472 {
            if entry(nr) != Entry::Absent {
                mapped += 1;
            }
        }
        // 424 numbers in the table, 8 of them `sys_ni_syscall`.
        assert_eq!(mapped, 424 - NI.len());
    }

    #[test]
    fn eabi_64_bit_arguments_are_in_aligned_pairs() {
        let regs = |r: [u64; 6]| r;
        let Entry::Call { nr, args, .. } = entry(180) else {
            panic!()
        };
        assert_eq!(nr, 67);
        // pread64(fd, buf, count, pad, lo, hi)
        let w = widen(0, args, regs([3, 0x1000, 10, 0xdead, 0x2345_6789, 1]));
        assert_eq!(w, [3, 0x1000, 10, 0x1_2345_6789, 0, 0]);
        // arm_fadvise64_64(fd, advice, off_lo, off_hi, len_lo, len_hi):
        // fadvise64(fd, off, len, advice)
        let Entry::Call { nr, args, .. } = entry(270) else {
            panic!()
        };
        assert_eq!(nr, 223);
        let w = widen(0, args, regs([5, 4, 0x10, 0x2, 0x20, 0x3]));
        assert_eq!(w, [5, 0x2_0000_0010, 0x3_0000_0020, 4, 0, 0]);
        // sync_file_range2(fd, flags, off, nbytes): sync_file_range(fd, off,
        // nbytes, flags)
        let Entry::Call { nr, args, .. } = entry(341) else {
            panic!()
        };
        assert_eq!(nr, 84);
        let w = widen(0, args, regs([5, 7, 1, 0, 2, 0]));
        assert_eq!(w, [5, 1, 2, 7, 0, 0]);
        // ftruncate64(fd, pad, lo, hi)
        let Entry::Call { nr, args, .. } = entry(194) else {
            panic!()
        };
        assert_eq!(nr, 46);
        let w = widen(0, args, regs([5, 0, 0, 1, 0, 0]));
        assert_eq!(w, [5, 1 << 32, 0, 0, 0, 0]);
        // fallocate(fd, mode, off, len)
        let Entry::Call { args, .. } = entry(352) else {
            panic!()
        };
        let w = widen(0, args, regs([5, 0xffff_ffff, 0, 1, 0x10, 0]));
        assert_eq!(w, [5, u64::MAX, 1 << 32, 0x10, 0, 0]);
        // readahead(fd, pad, lo, hi, count)
        let Entry::Call { args, .. } = entry(225) else {
            panic!()
        };
        let w = widen(0, args, regs([5, 0, 0x1000, 0, 4096, 0]));
        assert_eq!(w, [5, 0x1000, 4096, 0, 0, 0]);
    }

    #[test]
    fn legacy_paths_become_their_at_forms() {
        let at = AT_FDCWD;
        let Entry::Call { nr, args, .. } = entry(5) else {
            panic!()
        };
        assert_eq!(nr, 56);
        let w = widen(0, args, [0x8000, 0o2_00000, 0o644, 0, 0, 0]);
        assert_eq!(w, [at, 0x8000, 0o2_00000, 0o644, 0, 0]);
        let Entry::Call { nr, args, ptrs, .. } = entry(107) else {
            panic!()
        };
        assert_eq!((nr, ptrs), (79, STAT_2));
        let w = widen(0, args, [0x8000, 0x9000, 0, 0, 0, 0]);
        assert_eq!(w, [at, 0x8000, 0x9000, AT_SYMLINK_NOFOLLOW, 0, 0]);
        let Entry::Call { nr, args, .. } = entry(190) else {
            panic!()
        };
        assert_eq!(nr, 220);
        assert_eq!(widen(0, args, [9; 6]), [0x4111, 0, 0, 0, 0, 0]);
        assert_eq!(
            entry(63),
            c(
                24,
                Compat::Legacy {
                    sys: Sysno::Dup2,
                    signed: 0,
                    ptrs: &[]
                }
            )
        );
    }

    #[test]
    fn sixteen_bit_ids() {
        assert_eq!(entry(24), id16(174));
        let Entry::Call { nr, args, .. } = entry(164) else {
            panic!()
        };
        assert_eq!(nr, 147);
        let w = widen(0, args, [0xffff, 5, 0x1_ffff, 0, 0, 0]);
        assert_eq!(w, [0xffff_ffff, 5, 0xffff_ffff, 0, 0, 0]);
    }

    /// `struct stat64`'s EABI offsets (`arch/arm/include/uapi/asm/stat.h`,
    /// as `clang --target=armv7a-linux-gnueabihf` lays it out) and aarch64's
    /// `struct stat`'s.
    #[test]
    fn stat64_is_104_bytes_with_aligned_64_bit_fields() {
        let mut st = vec![0u8; 128];
        put(&mut st, 0, 8, 0x803); // st_dev
        put(&mut st, 8, 8, 0x1_0000_0002); // st_ino
        put(&mut st, 16, 4, 0o100_644); // st_mode
        put(&mut st, 20, 4, 3); // st_nlink
        put(&mut st, 24, 4, 1000); // st_uid
        put(&mut st, 48, 8, 0x1_0000_0000); // st_size
        put(&mut st, 56, 4, 4096); // st_blksize
        put(&mut st, 64, 8, 8); // st_blocks
        put(&mut st, 88, 8, 1234); // st_mtime
        put(&mut st, 96, 8, 56); // st_mtime_nsec
        let out = layouts::STAT64.narrow(&st).unwrap();
        assert_eq!(out.len(), 104);
        assert_eq!(get(&out, 0, 8), 0x803);
        assert_eq!(get(&out, 8, 4), 0); // __pad0
        assert_eq!(get(&out, 12, 4), 2); // __st_ino, truncated
        assert_eq!(get(&out, 16, 4), 0o100_644);
        assert_eq!(get(&out, 20, 4), 3);
        assert_eq!(get(&out, 24, 4), 1000);
        assert_eq!(get(&out, 48, 8), 0x1_0000_0000);
        assert_eq!(get(&out, 56, 4), 4096);
        assert_eq!(get(&out, 64, 8), 8);
        assert_eq!(get(&out, 80, 4), 1234);
        assert_eq!(get(&out, 84, 4), 56);
        assert_eq!(get(&out, 96, 8), 0x1_0000_0002); // st_ino
        // The old `stat` can't hold that inode, nor that size.
        assert_eq!(layouts::STAT.narrow(&st), Err(Overflow));
        put(&mut st, 8, 8, 2);
        put(&mut st, 48, 8, 10);
        put(&mut st, 24, 4, 70000); // a uid above 65535
        let old = layouts::STAT.narrow(&st).unwrap();
        assert_eq!(old.len(), 64);
        assert_eq!(get(&old, 4, 4), 2);
        assert_eq!(get(&old, 8, 2), 0o100_644);
        assert_eq!(get(&old, 12, 2), 65534);
        assert_eq!(get(&old, 20, 4), 10);
        assert_eq!(get(&old, 40, 4), 1234);
    }

    /// Sizes and offsets of the ARM EABI structures and their aarch64
    /// counterparts, from `clang` for both targets over the kernel's
    /// definitions (Linux 7.2 uapi headers).
    #[test]
    fn layouts_match_the_kernel_headers() {
        use layouts::*;
        let size = |l: &Layout| (l.size32, l.size64);
        assert_eq!(size(&STAT64), (104, 128));
        assert_eq!(size(&STAT), (64, 128));
        assert_eq!(size(&STATFS), (64, 120));
        assert_eq!(size(&STATFS64), (84, 120));
        assert_eq!(size(&FLOCK), (16, 32));
        assert_eq!(size(&FLOCK64), (32, 32));
        assert_eq!(size(&SEMID64), (64, 88));
        assert_eq!(size(&SHMID64), (84, 112));
        assert_eq!(size(&MSQID64), (88, 120));
        assert_eq!(size(&RUSAGE), (72, 144));
        assert_eq!(size(&TIMEX), (128, 208));
        assert_eq!(size(&SIGEVENT), (64, 64));
        assert_eq!(size(&SIGACTION), (20, 32));
        assert_eq!(size(&OLD_SIGACTION), (16, 32));
        assert_eq!(size(&STACK), (12, 24));
        assert_eq!(size(&USTAT), (20, 32));
        assert_eq!(size(&ROBUST_LIST_HEAD), (12, 24));
        // FLOCK64 is the identity: EABI aligns `l_start` as aarch64 does.
        for fl in FLOCK64.fields {
            assert_eq!((fl.o32, fl.s32), (fl.o64, fl.s64));
        }
        let at = |l: &Layout, o32: u16| l.fields.iter().find(|f| f.o32 == o32).unwrap().o64;
        assert_eq!(at(&SEMID64, 36), 48); // sem_otime
        assert_eq!(at(&SEMID64, 44), 56); // sem_ctime
        assert_eq!(at(&SEMID64, 52), 64); // sem_nsems
        assert_eq!(at(&STAT, 20), 48); // st_size
        assert_eq!(at(&STAT, 52), 112); // st_ctime_nsec
        assert_eq!(at(&USTAT, 8), 16); // f_fname
    }

    #[test]
    fn signal_frame_offsets() {
        use signal::*;
        assert_eq!(SC_PC, 72);
        assert_eq!(SC_FP, 56);
        assert_eq!(SC_SP, 64);
        assert_eq!(SC_CPSR, SC_R0 + 4 * 16);
        assert_eq!(SIGCONTEXT_SIZE, SC_FAULT_ADDRESS + 4);
        assert_eq!(UC_MCONTEXT + SIGCONTEXT_SIZE, UC_SIGMASK);
        assert_eq!(UC_SIGMASK + 128, UC_REGSPACE);
        assert_eq!(UC_REGSPACE % 8, 0);
        assert_eq!(UC_REGSPACE + 128 * 4, UCONTEXT_SIZE);
        assert_eq!(SIGFRAME_SIZE, UCONTEXT_SIZE + 8);
        assert_eq!(RT_SIGFRAME_SIZE, 880);
        assert_eq!(VFP_OFF_FPREGS + 32 * 8, VFP_OFF_FPSCR);
        assert_eq!(VFP_OFF_FPINST2 + 4 + 4, VFP_STORAGE_SIZE); // aligned(8)
        const { assert!(AUX_END_MAGIC + 8 <= UCONTEXT_SIZE) };
        assert_eq!(VFP_FPSCR_STAT_MASK & VFP_FPSCR_CTRL_MASK, 0);
    }

    /// Every aarch64 call the table names is one the aarch64 decoder knows
    /// (but two).
    #[test]
    fn every_target_is_a_known_aarch64_call() {
        let unknown: Vec<u64> = (0..472)
            .filter_map(|nr| entry(nr).nr64().map(|n64| (nr, n64)))
            .filter(|&(_, n64)| {
                n64 != u64::MAX && matches!(super::super::aarch64::decode(n64), Sysno::Unknown(_))
            })
            .map(|(nr, _)| nr)
            .collect();
        // `listns` and `rseq_slice_yield` are newer than the decoder: an
        // aarch64 program gets the same answer.
        assert_eq!(unknown, [470, 471]);
    }

    #[test]
    fn every_layout_stays_in_bounds() {
        use layouts::*;
        for l in [STAT64, STAT, FLOCK64, SEMID64, USTAT] {
            for fl in l.fields {
                assert!(usize::from(fl.o32) + usize::from(fl.s32) <= l.size32);
                assert!(usize::from(fl.o64) + usize::from(fl.s64) <= l.size64);
            }
            let _ = l.narrow(&vec![0; l.size64]);
            let _ = l.widen(&vec![0; l.size32]);
        }
    }
}
