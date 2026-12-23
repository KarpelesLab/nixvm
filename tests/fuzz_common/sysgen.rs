//! A hostile guest, as a [`Script`]: system calls with arguments of the right
//! kinds often enough to get past the first `EINVAL` (descriptors of every
//! kind that earlier calls returned, pointers to argument blocks it writes in
//! the scratch area, lengths that match) and wrong in every other way the
//! rest of the time (wild, read-only, unmapped and straddling pointers, huge
//! lengths and counts, structures with bad sizes and inner pointers), plus
//! faults and traps, for several tasks at once.
//!
//! What each call takes is the table in [`spec`]; a call missing from it
//! gets arguments of any kind. Numbers are per-ABI and come from the
//! library's own tables, so the same generator drives x86-64, aarch64 and
//! both 32-bit tables.

use std::collections::{BTreeMap, VecDeque};

use nixvm::abi::Arch;
use nixvm::abi::arch::{self, Sysno};
use nixvm::vcpu::{Exit, GuestMemory};

use super::Rng;
use super::machine::{CODE, HOLE, Op, RO, SCRATCH, SCRATCH_LEN, Script, What};

/// Replaced, in a planned call's arguments, by what the task's previous call
/// returned (the descriptor a planned `open` just made, say).
const LAST: u64 = 0x1a57_ca11_1a57_ca11;

/// What a descriptor is, by the call that made it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum K {
    File,
    Dir,
    Pipe,
    Sock,
    Epoll,
    Event,
    Timer,
    Signal,
    Inotify,
    Memfd,
    Pidfd,
    Mq,
    Any,
}

/// A kind of argument.
#[derive(Clone, Copy, Debug)]
enum A {
    /// Unused: zero, or now and then anything.
    N,
    /// Already set by the argument it goes with (a buffer's length).
    Set,
    /// Anything worth trying.
    Any,
    /// A descriptor, preferably of this kind.
    Fd(K),
    /// `AT_FDCWD` or a directory.
    Dfd,
    /// A pointer to a path.
    Path,
    /// A pointer to a short name (an xattr, a filesystem type, a hostname).
    Str,
    /// A pointer to a buffer; its length goes in argument `.0`.
    Buf(u8),
    /// A pointer to at least this many writable bytes.
    Out(u16),
    /// A pointer to a `socklen_t`/`int` holding a size, for an out buffer.
    LenPtr,
    /// A size.
    Len,
    /// Bits of a mask, and rarely others.
    Flags(u64),
    /// One of a few values, and rarely another.
    One(&'static [u64]),
    /// A small number.
    Small,
    /// A file offset.
    Off,
    /// File permission bits.
    Mode,
    /// A user or group id.
    Id,
    /// A process or thread.
    Pid,
    /// A signal number.
    Sig,
    /// The address of a mapping (or of none).
    Addr,
    /// The length of a mapping.
    MapLen,
    /// A pointer to a structure the generator writes.
    S(St),
    /// A pointer to an array of structures; the count goes in argument `.1`.
    Arr(St, u8),
    /// A pointer to a `sockaddr`; its length goes in argument `.0`.
    Sockaddr(u8),
    /// An `ioctl` request.
    IoctlCmd,
    /// A clock id.
    Clock,
}

/// A structure an argument points to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum St {
    Timespec,
    Timeval,
    Itimerspec,
    Itimerval,
    Sigaction,
    Sigset,
    Siginfo,
    Stack,
    Rlimit,
    Pollfd,
    EpollEvent,
    CloneArgs,
    OpenHow,
    SchedAttr,
    SchedParam,
    FutexWaitv,
    Bpf,
    Rseq,
    CapHeader,
    CapData,
    MqAttr,
    Sigevent,
    Flock,
    FdSet,
    Timex,
    Robust,
    Msgbuf,
    Sembuf,
    Iovec,
    Msghdr,
    Mmsghdr,
    Argv,
    Word,
    Futex,
    Blob,
    UserDesc,
    MountAttr,
    XattrArgs,
}

use A::{
    Addr, Any, Arr, Buf, Clock, Dfd, Fd, Flags, Id, IoctlCmd, Len, LenPtr, MapLen, Mode, N, Off,
    One, Out, Path, Pid, S, Set, Sig, Small, Sockaddr, Str,
};

const O_FLAGS: u64 = 0o3
    | 0o100
    | 0o200
    | 0o1000
    | 0o2000
    | 0o4000
    | 0o200000
    | 0o400000
    | 0o2000000
    | 0o10000000
    | 0o20200000
    | 0o40000
    | 0o4010000;
const AT_FLAGS: u64 = 0x100 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x4000 | 0x6000;
const PROTS: u64 = 0x7 | 0x0100_0000 | 0x0200_0000;
const MAP_FLAGS: u64 = 0x1
    | 0x2
    | 0x10
    | 0x20
    | 0x40
    | 0x100
    | 0x800
    | 0x2000
    | 0x4000
    | 0x8000
    | 0x1_0000
    | 0x2_0000
    | 0x4_0000
    | 0x8_0000
    | 0x10_0000;
const CLONE_FLAGS: u64 = 0xffff_ff00;
const MSG_FLAGS: u64 = 0x1
    | 0x2
    | 0x4
    | 0x8
    | 0x20
    | 0x40
    | 0x80
    | 0x100
    | 0x2000
    | 0x4000
    | 0x8000
    | 0x1_0000
    | 0x4000_0000;
const WAIT_FLAGS: u64 = 1 | 2 | 4 | 8 | 0x0100_0000 | 0x2000_0000 | 0x4000_0000 | 0x8000_0000;
const MS_FLAGS: u64 = 1
    | 2
    | 4
    | 8
    | 16
    | 32
    | 64
    | 1024
    | 2048
    | 4096
    | 8192
    | 16384
    | (1 << 17)
    | (1 << 18)
    | (1 << 19)
    | (1 << 20)
    | (1 << 21)
    | (1 << 25);

/// What each argument of `sys` is.
#[allow(clippy::match_same_arms)]
fn spec(sys: Sysno) -> [A; 6] {
    use Sysno as Y;
    let f = Fd(K::Any);
    match sys {
        Y::Read | Y::Write => [f, Buf(2), Set, N, N, N],
        Y::Pread64 | Y::Pwrite64 => [f, Buf(2), Set, Off, N, N],
        Y::Readv | Y::Writev => [f, Arr(St::Iovec, 2), Set, N, N, N],
        Y::Preadv | Y::Pwritev => [f, Arr(St::Iovec, 2), Set, Off, Off, N],
        Y::Preadv2 | Y::Pwritev2 => [f, Arr(St::Iovec, 2), Set, Off, Off, Flags(0x3f)],
        Y::Openat => [Dfd, Path, Flags(O_FLAGS), Mode, N, N],
        Y::Open => [Path, Flags(O_FLAGS), Mode, N, N, N],
        Y::Creat => [Path, Mode, N, N, N, N],
        Y::Openat2 => [
            Dfd,
            Path,
            S(St::OpenHow),
            One(&[24, 0, 8, 16, 32, 4096]),
            N,
            N,
        ],
        Y::Close => [f, N, N, N, N, N],
        Y::CloseRange => [f, f, Flags(6), N, N, N],
        Y::Brk => [Addr, N, N, N, N, N],
        Y::Mmap => [Addr, MapLen, Flags(PROTS), Flags(MAP_FLAGS), f, Off],
        Y::Munmap => [Addr, MapLen, N, N, N, N],
        Y::Mprotect | Y::PkeyMprotect => [Addr, MapLen, Flags(PROTS), Small, N, N],
        Y::Mremap => [Addr, MapLen, MapLen, Flags(7), Addr, N],
        Y::Madvise => [
            Addr,
            MapLen,
            One(&[
                0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
                25, 100, 101,
            ]),
            N,
            N,
            N,
        ],
        Y::ProcessMadvise => [Fd(K::Pidfd), Arr(St::Iovec, 2), Set, Small, Flags(0), N],
        Y::Mlock | Y::Munlock | Y::Msync | Y::Mseal => [Addr, MapLen, Flags(7), N, N, N],
        Y::Mlock2 => [Addr, MapLen, Flags(1), N, N, N],
        Y::Mlockall => [Flags(7), N, N, N, N, N],
        Y::Mincore => [Addr, MapLen, Out(64), N, N, N],
        Y::RemapFilePages => [Addr, MapLen, Flags(7), Off, Flags(0x10000), N],
        Y::Mbind => [Addr, MapLen, Small, Out(16), Small, Flags(7)],
        Y::GetMempolicy => [Out(8), Out(16), Small, Addr, Flags(7), N],
        Y::SetMempolicy => [Small, Out(16), Small, N, N, N],
        Y::MovePages => [Pid, Small, Out(64), Out(64), Out(64), Flags(6)],
        Y::MigratePages => [Pid, Small, Out(16), Out(16), N, N],
        Y::ExitGroup | Y::Exit => [Small, N, N, N, N, N],
        Y::SetTidAddress => [Out(4), N, N, N, N, N],
        Y::Ioctl => [f, IoctlCmd, S(St::Blob), N, N, N],
        Y::Setitimer => [One(&[0, 1, 2]), S(St::Itimerval), Out(32), N, N, N],
        Y::Getitimer => [One(&[0, 1, 2]), Out(32), N, N, N, N],
        Y::Alarm => [Small, N, N, N, N, N],
        Y::Uname | Y::Sysinfo | Y::Times => [Out(400), N, N, N, N, N],
        Y::ClockGettime | Y::ClockGetres => [Clock, Out(16), N, N, N, N],
        Y::ClockSettime => [Clock, S(St::Timespec), N, N, N, N],
        Y::ClockNanosleep => [Clock, Flags(1), S(St::Timespec), Out(16), N, N],
        Y::Nanosleep => [S(St::Timespec), Out(16), N, N, N, N],
        Y::Gettimeofday => [Out(16), Out(8), N, N, N, N],
        Y::Settimeofday => [S(St::Timeval), Out(8), N, N, N, N],
        Y::Adjtimex => [S(St::Timex), N, N, N, N, N],
        Y::ClockAdjtime => [Clock, S(St::Timex), N, N, N, N],
        Y::Time => [Out(8), N, N, N, N, N],
        Y::Lseek => [f, Off, One(&[0, 1, 2, 3, 4]), N, N, N],
        Y::Fstat | Y::Fstatfs => [f, Out(160), N, N, N, N],
        Y::Newfstatat => [Dfd, Path, Out(160), Flags(AT_FLAGS), N, N],
        Y::Statx => [Dfd, Path, Flags(AT_FLAGS), Flags(0x3fff), Out(256), N],
        Y::Stat | Y::Lstat | Y::Statfs => [Path, Out(160), N, N, N, N],
        Y::Getdents64 | Y::Getdents => [Fd(K::Dir), Buf(2), Set, N, N, N],
        Y::Getcwd => [Buf(1), Set, N, N, N, N],
        Y::Chdir | Y::Chroot | Y::Rmdir | Y::Unlink | Y::Swapoff | Y::Acct => [Path, N, N, N, N, N],
        Y::Fchdir | Y::Fsync | Y::Fdatasync | Y::Syncfs | Y::Dup => [f, N, N, N, N, N],
        Y::Getrandom => [Buf(1), Set, Flags(7), N, N, N],
        Y::RtSigaction => [Sig, S(St::Sigaction), Out(32), One(&[8, 0, 16, 4]), N, N],
        Y::RtSigprocmask => [
            One(&[0, 1, 2, 3]),
            S(St::Sigset),
            Out(8),
            One(&[8, 0, 16, 4]),
            N,
            N,
        ],
        Y::RtSigpending => [Out(8), One(&[8, 0, 16]), N, N, N, N],
        Y::RtSigsuspend => [S(St::Sigset), One(&[8, 0, 16]), N, N, N, N],
        Y::RtSigtimedwait => [
            S(St::Sigset),
            Out(128),
            S(St::Timespec),
            One(&[8, 0, 16]),
            N,
            N,
        ],
        Y::RtSigqueueinfo => [Pid, Sig, S(St::Siginfo), N, N, N],
        Y::RtTgsigqueueinfo => [Pid, Pid, Sig, S(St::Siginfo), N, N],
        Y::RtSigreturn
        | Y::RestartSyscall
        | Y::Pause
        | Y::SchedYield
        | Y::Sync
        | Y::Vhangup
        | Y::Munlockall
        | Y::Getpid
        | Y::Getppid
        | Y::Gettid
        | Y::Getuid
        | Y::Geteuid
        | Y::Getgid
        | Y::Getegid
        | Y::Getpgrp
        | Y::Setsid
        | Y::Fork
        | Y::Vfork
        | Y::InotifyInit => [N, N, N, N, N, N],
        Y::Sigaltstack => [S(St::Stack), Out(24), N, N, N, N],
        Y::Kill => [Pid, Sig, N, N, N, N],
        Y::Tkill => [Pid, Sig, N, N, N, N],
        Y::Tgkill => [Pid, Pid, Sig, N, N, N],
        Y::Futex => [
            S(St::Futex),
            One(&[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 128, 129, 137, 265, 393,
            ]),
            Small,
            S(St::Timespec),
            S(St::Futex),
            Small,
        ],
        Y::FutexWaitv => [
            Arr(St::FutexWaitv, 1),
            Set,
            Flags(0),
            S(St::Timespec),
            Clock,
            N,
        ],
        Y::FutexWake => [S(St::Futex), Any, Small, Flags(0x8f), N, N],
        Y::FutexWait => [
            S(St::Futex),
            Small,
            Any,
            Flags(0x8f),
            S(St::Timespec),
            Clock,
        ],
        Y::FutexRequeue => [Arr(St::FutexWaitv, 5), Flags(0), Small, Small, N, N],
        Y::Fcntl => [
            f,
            One(&[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 36, 37, 38, 1024, 1025,
                1026, 1030, 1031, 1032, 1033, 1034, 1035, 1036, 1037, 1038,
            ]),
            S(St::Flock),
            N,
            N,
            N,
        ],
        Y::Flock => [f, Flags(15), N, N, N, N],
        Y::Sendmsg | Y::Recvmsg => [Fd(K::Sock), S(St::Msghdr), Flags(MSG_FLAGS), N, N, N],
        Y::Sendmmsg => [
            Fd(K::Sock),
            Arr(St::Mmsghdr, 2),
            Set,
            Flags(MSG_FLAGS),
            N,
            N,
        ],
        Y::Recvmmsg => [
            Fd(K::Sock),
            Arr(St::Mmsghdr, 2),
            Set,
            Flags(MSG_FLAGS),
            S(St::Timespec),
            N,
        ],
        Y::Pipe2 => [
            Out(8),
            Flags(0o4000 | 0o2000000 | 0o40000 | 0o200),
            N,
            N,
            N,
            N,
        ],
        Y::Pipe => [Out(8), N, N, N, N, N],
        Y::Dup2 => [f, Small, N, N, N, N],
        Y::Dup3 => [f, Small, Flags(0o2000000), N, N, N],
        Y::Clone => [Flags(CLONE_FLAGS), Addr, Out(8), Out(8), Out(8), N],
        Y::Clone3 => [
            S(St::CloneArgs),
            One(&[88, 64, 80, 0, 96, 4096, 8]),
            N,
            N,
            N,
            N,
        ],
        Y::Mkdir | Y::Chmod => [Path, Mode, N, N, N, N],
        Y::Rename | Y::Symlink | Y::Link | Y::PivotRoot => [Path, Path, N, N, N, N],
        Y::Readlink => [Path, Buf(2), Set, N, N, N],
        Y::Readlinkat => [Dfd, Path, Buf(3), Set, N, N],
        Y::Execve => [Path, S(St::Argv), S(St::Argv), N, N, N],
        Y::Execveat => [Dfd, Path, S(St::Argv), S(St::Argv), Flags(AT_FLAGS), N],
        Y::Wait4 => [Pid, Out(4), Flags(WAIT_FLAGS), Out(144), N, N],
        Y::Waitid => [
            One(&[0, 1, 2, 3]),
            Pid,
            Out(128),
            Flags(WAIT_FLAGS),
            Out(144),
            N,
        ],
        Y::SetRobustList => [S(St::Robust), One(&[24, 0, 12, 48]), N, N, N, N],
        Y::GetRobustList => [Pid, Out(8), Out(8), N, N, N],
        Y::Symlinkat => [Path, Dfd, Path, N, N, N],
        Y::Mkdirat => [Dfd, Path, Mode, N, N, N],
        Y::Unlinkat => [Dfd, Path, Flags(0x200), N, N, N],
        Y::Renameat => [Dfd, Path, Dfd, Path, N, N],
        Y::Renameat2 => [Dfd, Path, Dfd, Path, Flags(7), N],
        Y::Linkat => [Dfd, Path, Dfd, Path, Flags(AT_FLAGS), N],
        Y::Faccessat => [Dfd, Path, Flags(7), N, N, N],
        Y::Faccessat2 => [Dfd, Path, Flags(7), Flags(AT_FLAGS), N, N],
        Y::Access => [Path, Flags(7), N, N, N, N],
        Y::Fchmodat | Y::Fchmodat2 => [Dfd, Path, Mode, Flags(AT_FLAGS), N, N],
        Y::Fchmod => [f, Mode, N, N, N, N],
        Y::Fchownat => [Dfd, Path, Id, Id, Flags(AT_FLAGS), N],
        Y::Fchown => [f, Id, Id, N, N, N],
        Y::Chown | Y::Lchown => [Path, Id, Id, N, N, N],
        Y::Mknod => [Path, Mode, Any, N, N, N],
        Y::Mknodat => [Dfd, Path, Mode, Any, N, N],
        Y::Utimensat => [Dfd, Path, Arr(St::Timespec, 5), Flags(AT_FLAGS), N, N],
        Y::Utime => [Path, Arr(St::Timeval, 5), N, N, N, N],
        Y::Utimes => [Path, Arr(St::Timeval, 5), N, N, N, N],
        Y::Futimesat => [Dfd, Path, Arr(St::Timeval, 5), N, N, N],
        Y::Umask => [Mode, N, N, N, N, N],
        Y::Getxattr | Y::Lgetxattr => [Path, Str, Buf(3), Set, N, N],
        Y::Fgetxattr => [f, Str, Buf(3), Set, N, N],
        Y::Setxattr | Y::Lsetxattr => [Path, Str, Buf(3), Set, Flags(3), N],
        Y::Fsetxattr => [f, Str, Buf(3), Set, Flags(3), N],
        Y::Listxattr | Y::Llistxattr => [Path, Buf(2), Set, N, N, N],
        Y::Flistxattr => [f, Buf(2), Set, N, N, N],
        Y::Removexattr | Y::Lremovexattr => [Path, Str, N, N, N, N],
        Y::Fremovexattr => [f, Str, N, N, N, N],
        Y::Setxattrat | Y::Getxattrat => [
            Dfd,
            Path,
            Flags(AT_FLAGS),
            Str,
            S(St::XattrArgs),
            One(&[16, 0, 8, 24]),
        ],
        Y::Listxattrat => [Dfd, Path, Flags(AT_FLAGS), Buf(4), Set, N],
        Y::Removexattrat => [Dfd, Path, Flags(AT_FLAGS), Str, N, N],
        Y::Socket => [
            One(&[1, 2, 10, 16, 17, 0, 38, 40]),
            Flags(0x80807),
            One(&[0, 6, 17, 1, 58, 2, 15, 9, 255]),
            N,
            N,
            N,
        ],
        Y::Socketpair => [
            One(&[1, 2, 10, 16]),
            Flags(0x80807),
            One(&[0, 6, 17]),
            Out(8),
            N,
            N,
        ],
        Y::Bind | Y::Connect => [Fd(K::Sock), Sockaddr(2), Set, N, N, N],
        Y::Listen => [Fd(K::Sock), Small, N, N, N, N],
        Y::Accept => [Fd(K::Sock), Out(128), LenPtr, N, N, N],
        Y::Accept4 => [Fd(K::Sock), Out(128), LenPtr, Flags(0x80800), N, N],
        Y::Getsockname | Y::Getpeername => [Fd(K::Sock), Out(128), LenPtr, N, N, N],
        Y::Sendto => [Fd(K::Sock), Buf(2), Set, Flags(MSG_FLAGS), Sockaddr(5), Set],
        Y::Recvfrom => [Fd(K::Sock), Buf(2), Set, Flags(MSG_FLAGS), Out(128), LenPtr],
        Y::Setsockopt => [
            Fd(K::Sock),
            One(&[1, 0, 6, 17, 41, 270, 263, 58, 255]),
            Small,
            Buf(4),
            Set,
            N,
        ],
        Y::Getsockopt => [
            Fd(K::Sock),
            One(&[1, 0, 6, 17, 41, 270, 263, 58, 255]),
            Small,
            Out(128),
            LenPtr,
            N,
        ],
        Y::Shutdown => [Fd(K::Sock), One(&[0, 1, 2]), N, N, N, N],
        Y::SchedGetaffinity | Y::SchedSetaffinity => [Pid, Len, Out(128), N, N, N],
        Y::SchedGetscheduler
        | Y::Getpgid
        | Y::Getsid
        | Y::SchedGetPriorityMax
        | Y::SchedGetPriorityMin => [Pid, N, N, N, N, N],
        Y::SchedSetscheduler => [Pid, Flags(0x4000_0007), S(St::SchedParam), N, N, N],
        Y::SchedGetparam | Y::SchedSetparam => [Pid, S(St::SchedParam), N, N, N, N],
        Y::SchedRrGetInterval => [Pid, Out(16), N, N, N, N],
        Y::SchedSetattr => [Pid, S(St::SchedAttr), Flags(7), N, N, N],
        Y::SchedGetattr => [Pid, Out(64), One(&[56, 48, 0, 4096, 64]), Flags(1), N, N],
        Y::Getrusage => [One(&[0, 1, 0xffff_ffff_ffff_ffff, 2]), Out(144), N, N, N, N],
        Y::Prlimit64 => [Pid, Small, S(St::Rlimit), Out(16), N, N],
        Y::Getrlimit => [Small, Out(16), N, N, N, N],
        Y::Setrlimit => [Small, S(St::Rlimit), N, N, N, N],
        Y::Getpriority => [One(&[0, 1, 2]), Pid, N, N, N, N],
        Y::Setpriority => [One(&[0, 1, 2]), Pid, Small, N, N, N],
        Y::Getcpu => [Out(4), Out(4), Out(8), N, N, N],
        Y::Prctl => [
            One(&[
                1,
                2,
                3,
                4,
                7,
                8,
                9,
                10,
                15,
                16,
                19,
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                27,
                28,
                29,
                30,
                31,
                32,
                33,
                34,
                35,
                36,
                37,
                38,
                39,
                40,
                41,
                42,
                43,
                44,
                45,
                47,
                53,
                54,
                55,
                56,
                57,
                58,
                59,
                60,
                61,
                62,
                63,
                64,
                65,
                67,
                68,
                0x5356_4d41,
                0x5961_6d61,
            ]),
            Any,
            S(St::Blob),
            Any,
            Any,
            N,
        ],
        Y::ArchPrctl => [
            One(&[
                0x1001, 0x1002, 0x1003, 0x1004, 0x1011, 0x1012, 0x1021, 0x1022, 0x1023, 0x2001,
                0x2002, 0x2003, 0x3001, 0x4001, 0x4002, 0x5001,
            ]),
            S(St::Word),
            N,
            N,
            N,
            N,
        ],
        Y::Personality => [
            One(&[0xffff_ffff, 0, 8, 0x0040_0000, 0x0800_0000, 0x0020_0000]),
            N,
            N,
            N,
            N,
            N,
        ],
        Y::Sethostname | Y::Setdomainname => [Buf(1), Set, N, N, N, N],
        Y::Capget => [S(St::CapHeader), Out(24), N, N, N, N],
        Y::Capset => [S(St::CapHeader), S(St::CapData), N, N, N, N],
        Y::Membarrier => [
            One(&[0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]),
            Flags(3),
            Small,
            N,
            N,
            N,
        ],
        Y::Poll => [Arr(St::Pollfd, 1), Set, Small, N, N, N],
        Y::Ppoll => [
            Arr(St::Pollfd, 1),
            Set,
            S(St::Timespec),
            S(St::Sigset),
            One(&[8, 0, 16]),
            N,
        ],
        Y::Select => [
            Small,
            S(St::FdSet),
            S(St::FdSet),
            S(St::FdSet),
            S(St::Timeval),
            N,
        ],
        Y::Pselect6 => [
            Small,
            S(St::FdSet),
            S(St::FdSet),
            S(St::FdSet),
            S(St::Timespec),
            S(St::Blob),
        ],
        Y::EpollCreate => [Small, N, N, N, N, N],
        Y::EpollCreate1 => [Flags(0o2000000), N, N, N, N, N],
        Y::EpollCtl => [Fd(K::Epoll), One(&[1, 2, 3]), f, S(St::EpollEvent), N, N],
        Y::EpollWait => [Fd(K::Epoll), Out(192), Small, Small, N, N],
        Y::EpollPwait => [
            Fd(K::Epoll),
            Out(192),
            Small,
            Small,
            S(St::Sigset),
            One(&[8, 0, 16]),
        ],
        Y::EpollPwait2 => [
            Fd(K::Epoll),
            Out(192),
            Small,
            S(St::Timespec),
            S(St::Sigset),
            One(&[8, 0, 16]),
        ],
        Y::Eventfd => [Small, N, N, N, N, N],
        Y::Eventfd2 => [Small, Flags(0o2004001), N, N, N, N],
        Y::TimerfdCreate => [Clock, Flags(0o2004000), N, N, N, N],
        Y::TimerfdSettime => [Fd(K::Timer), Flags(3), S(St::Itimerspec), Out(32), N, N],
        Y::TimerfdGettime => [Fd(K::Timer), Out(32), N, N, N, N],
        Y::Ftruncate => [f, Off, N, N, N, N],
        Y::Truncate => [Path, Off, N, N, N, N],
        Y::Fallocate => [f, Flags(0x7f), Off, Off, N, N],
        Y::Readahead => [f, Off, Len, N, N, N],
        Y::Fadvise64 => [f, Off, Off, Small, N, N],
        Y::SyncFileRange => [f, Off, Off, Flags(7), N, N],
        Y::Sendfile => [f, f, S(St::Word), Len, N, N],
        Y::CopyFileRange => [f, S(St::Word), f, S(St::Word), Len, Flags(0)],
        Y::Splice => [f, S(St::Word), f, S(St::Word), Len, Flags(15)],
        Y::Tee => [Fd(K::Pipe), Fd(K::Pipe), Len, Flags(15), N, N],
        Y::Vmsplice => [Fd(K::Pipe), Arr(St::Iovec, 2), Set, Flags(15), N, N],
        Y::Setuid | Y::Setgid | Y::Setfsuid | Y::Setfsgid => [Id, N, N, N, N, N],
        Y::Setreuid | Y::Setregid => [Id, Id, N, N, N, N],
        Y::Setresuid | Y::Setresgid => [Id, Id, Id, N, N, N],
        Y::Getresuid | Y::Getresgid => [Out(4), Out(4), Out(4), N, N, N],
        Y::Getgroups | Y::Setgroups => [Small, Out(64), N, N, N, N],
        Y::Setpgid => [Pid, Pid, N, N, N, N],
        Y::Syslog => [Small, Buf(2), Set, N, N, N],
        Y::Mount => [Str, Path, Str, Flags(MS_FLAGS), Str, N],
        Y::Umount2 => [Path, Flags(15), N, N, N, N],
        Y::Ptrace => [
            One(&[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 24, 30, 31, 32, 0x4200,
                0x4201, 0x4202, 0x4203, 0x4204, 0x4205, 0x4206, 0x4207, 0x4208, 0x4209, 0x420a,
                0x420b, 0x420c, 0x420d, 0x420e, 0x420f, 0x4210, 0x4211,
            ]),
            Pid,
            Any,
            S(St::Blob),
            N,
            N,
        ],
        Y::Rseq => [
            S(St::Rseq),
            One(&[32, 0, 20, 28, 4096]),
            Flags(1),
            Any,
            N,
            N,
        ],
        Y::MemfdCreate => [Str, Flags(0x3f), N, N, N, N],
        Y::MemfdSecret => [Flags(0o2000000), N, N, N, N, N],
        Y::InotifyInit1 => [Flags(0o2004000), N, N, N, N, N],
        Y::InotifyAddWatch => [Fd(K::Inotify), Path, Flags(0xffff_ffff), N, N, N],
        Y::InotifyRmWatch => [Fd(K::Inotify), Small, N, N, N, N],
        Y::Signalfd => [Fd(K::Signal), S(St::Sigset), One(&[8, 0, 16]), N, N, N],
        Y::Signalfd4 => [
            Fd(K::Signal),
            S(St::Sigset),
            One(&[8, 0, 16]),
            Flags(0o2004000),
            N,
            N,
        ],
        Y::IoprioSet => [One(&[1, 2, 3]), Pid, Any, N, N, N],
        Y::IoprioGet => [One(&[1, 2, 3]), Pid, N, N, N, N],
        Y::Cachestat => [f, S(St::Blob), Out(40), Flags(0), N, N],
        Y::TimerCreate => [Clock, S(St::Sigevent), Out(4), N, N, N],
        Y::TimerSettime => [Small, Flags(1), S(St::Itimerspec), Out(32), N, N],
        Y::TimerGettime => [Small, Out(32), N, N, N, N],
        Y::TimerGetoverrun | Y::TimerDelete => [Small, N, N, N, N, N],
        Y::MqOpen => [Str, Flags(O_FLAGS), Mode, S(St::MqAttr), N, N],
        Y::MqUnlink => [Str, N, N, N, N, N],
        Y::MqTimedsend => [Fd(K::Mq), Buf(2), Set, Small, S(St::Timespec), N],
        Y::MqTimedreceive => [Fd(K::Mq), Buf(2), Set, Out(4), S(St::Timespec), N],
        Y::MqNotify => [Fd(K::Mq), S(St::Sigevent), N, N, N, N],
        Y::MqGetsetattr => [Fd(K::Mq), S(St::MqAttr), Out(64), N, N, N],
        Y::Msgget | Y::Semget => [Small, Small, Flags(0o3777), N, N, N],
        Y::Msgsnd => [Small, S(St::Msgbuf), Len, Flags(0o4000), N, N],
        Y::Msgrcv => [Small, Out(256), Len, Any, Flags(0o34000), N],
        Y::Msgctl | Y::Shmctl => [
            Small,
            One(&[0, 1, 2, 3, 11, 12, 13, 14, 15]),
            S(St::Blob),
            N,
            N,
            N,
        ],
        Y::Semop => [Small, Arr(St::Sembuf, 2), Set, N, N, N],
        Y::Semtimedop => [Small, Arr(St::Sembuf, 2), Set, S(St::Timespec), N, N],
        Y::Semctl => [
            Small,
            Small,
            One(&[0, 1, 2, 3, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]),
            S(St::Blob),
            N,
            N,
        ],
        Y::Shmget => [Small, MapLen, Flags(0o7777), N, N, N],
        Y::Shmat => [Small, Addr, Flags(0o70000), N, N, N],
        Y::Shmdt => [Addr, N, N, N, N, N],
        Y::ProcessVmReadv | Y::ProcessVmWritev => [
            Pid,
            Arr(St::Iovec, 2),
            Set,
            Arr(St::Iovec, 4),
            Set,
            Flags(0),
        ],
        Y::ProcessMrelease => [Fd(K::Pidfd), Flags(0), N, N, N, N],
        Y::Kcmp => [Pid, Pid, One(&[0, 1, 2, 3, 4, 5, 6, 7, 8]), f, f, N],
        Y::PidfdOpen => [Pid, Flags(0o4000 | 0o200), N, N, N, N],
        Y::PidfdSendSignal => [Fd(K::Pidfd), Sig, S(St::Siginfo), Flags(7), N, N],
        Y::PidfdGetfd => [Fd(K::Pidfd), f, Flags(0), N, N, N],
        Y::PkeyAlloc => [Flags(0), Flags(3), N, N, N, N],
        Y::PkeyFree => [Small, N, N, N, N, N],
        Y::Seccomp => [One(&[0, 1, 2, 3]), Flags(0x3f), S(St::Bpf), N, N, N],
        Y::Unshare => [Flags(CLONE_FLAGS), N, N, N, N, N],
        Y::Setns => [f, Flags(CLONE_FLAGS), N, N, N, N],
        Y::Ustat => [Any, Out(32), N, N, N, N],
        Y::Sysfs => [One(&[1, 2, 3]), Str, Out(64), N, N, N],
        Y::Iopl | Y::Ioperm => [Small, Small, Small, N, N, N],
        Y::Reboot => [
            One(&[0xfee1_dead]),
            One(&[0x2812_1969, 0x0512_1996]),
            One(&[
                0,
                0x89ab_cdef,
                0x0123_4567,
                0xa1b2_c3d4,
                0x4321_fedc,
                0xcdef_0123,
            ]),
            Str,
            N,
            N,
        ],
        Y::ModifyLdt => [
            One(&[0, 1, 2, 0x11]),
            S(St::UserDesc),
            One(&[16, 0, 8, 32, 0x1_0000]),
            N,
            N,
            N,
        ],
        Y::SetThreadArea | Y::GetThreadArea => [S(St::UserDesc), N, N, N, N, N],
        Y::MountSetattr => [
            Dfd,
            Path,
            Flags(AT_FLAGS | 0x8000),
            S(St::MountAttr),
            One(&[32, 0, 8, 40]),
            N,
        ],
        Y::OpenTree => [Dfd, Path, Flags(AT_FLAGS | 1 | 0o2000000), N, N, N],
        Y::MoveMount => [Dfd, Path, Dfd, Path, Flags(0x377), N],
        Y::Fsopen => [Str, Flags(1), N, N, N, N],
        Y::Fsconfig => [f, Small, Str, Str, Small, N],
        Y::Fsmount => [f, Flags(1), Flags(0xff), N, N, N],
        Y::Fspick => [Dfd, Path, Flags(0xf), N, N, N],
        Y::Statmount | Y::Listmount => [S(St::Blob), Buf(2), Set, Flags(1), N, N],
        Y::NameToHandleAt => [Dfd, Path, Out(128), Out(4), Flags(AT_FLAGS), N],
        Y::OpenByHandleAt => [f, S(St::Blob), Flags(O_FLAGS), N, N, N],
        Y::Bpf => [
            Small,
            S(St::Blob),
            One(&[0, 8, 64, 120, 144, 4096]),
            N,
            N,
            N,
        ],
        Y::PerfEventOpen => [S(St::Blob), Pid, Small, f, Flags(15), N],
        Y::Userfaultfd => [Flags(0o2004001), N, N, N, N, N],
        Y::IoUringSetup => [Small, S(St::Blob), N, N, N, N],
        Y::IoUringEnter => [f, Small, Small, Flags(0x1f), S(St::Sigset), Len],
        Y::IoUringRegister => [f, Small, S(St::Blob), Small, N, N],
        Y::IoSetup => [Small, Out(8), N, N, N, N],
        Y::IoSubmit => [Any, Small, S(St::Blob), N, N, N],
        Y::LandlockCreateRuleset => [S(St::Blob), One(&[0, 8, 16, 24]), Flags(1), N, N, N],
        Y::LandlockAddRule => [f, Small, S(St::Blob), Flags(0), N, N],
        Y::LandlockRestrictSelf => [f, Flags(0), N, N, N, N],
        Y::AddKey | Y::RequestKey => [Str, Str, Buf(3), Set, Any, N],
        Y::Keyctl => [Small, Any, S(St::Blob), Any, Any, N],
        Y::FanotifyInit => [Flags(0x3ff), Flags(O_FLAGS), N, N, N, N],
        Y::FanotifyMark => [f, Flags(0x3ff), Any, Dfd, Path, N],
        Y::Quotactl => [Any, Str, Id, S(St::Blob), N, N],
        Y::LsmGetSelfAttr | Y::LsmSetSelfAttr => [Small, S(St::Blob), Out(4), Flags(1), N, N],
        Y::LsmListModules => [Out(64), Out(4), Flags(0), N, N, N],
        Y::FileGetattr | Y::FileSetattr => [
            Dfd,
            Path,
            S(St::Blob),
            One(&[24, 0, 8, 4096]),
            Flags(AT_FLAGS),
            N,
        ],
        Y::MapShadowStack => [Addr, MapLen, Flags(3), N, N, N],
        Y::SetMempolicyHomeNode => [Addr, MapLen, Small, Flags(0), N, N],
        _ => [Any, Any, Any, Any, Any, Any],
    }
}

/// How often `sys` is picked, against 10 for most: less for what ends a
/// task or the machine, more for what the other calls feed on.
fn weight(sys: Sysno) -> u64 {
    use Sysno as Y;
    match sys {
        Y::Exit | Y::ExitGroup | Y::Pause | Y::Reboot | Y::Vhangup | Y::RtSigsuspend => 1,
        Y::Vfork | Y::Kill | Y::Tkill | Y::Tgkill | Y::RtSigreturn | Y::Seccomp => 3,
        Y::Read
        | Y::Write
        | Y::Openat
        | Y::Mmap
        | Y::Ioctl
        | Y::Sendmsg
        | Y::Recvmsg
        | Y::Fcntl
        | Y::Close
        | Y::Futex
        | Y::EpollCtl
        | Y::Ptrace
        | Y::Clone
        | Y::Mremap => 30,
        Y::Socket
        | Y::Pipe2
        | Y::Dup
        | Y::Mprotect
        | Y::Munmap
        | Y::Prctl
        | Y::Sendto
        | Y::Recvfrom
        | Y::Writev
        | Y::Readv
        | Y::Splice
        | Y::Sendfile
        | Y::Mount
        | Y::Unshare
        | Y::Clone3
        | Y::Execve
        | Y::Poll
        | Y::Ppoll
        | Y::EpollPwait
        | Y::Setsockopt
        | Y::Getsockopt
        | Y::Wait4
        | Y::Madvise
        | Y::InotifyAddWatch
        | Y::RtSigaction => 20,
        _ => 10,
    }
}

const PATHS: &[&str] = &[
    "/",
    ".",
    "..",
    "/tmp",
    "/tmp/a",
    "/tmp/b",
    "/tmp/a/b",
    "/tmp/s",
    "/tmp/e",
    "/tmp/wayland-0",
    "/d",
    "/d/f",
    "/d/l",
    "/d/l1",
    "/d/root",
    "/d/up",
    "/d/fifo",
    "/d/e",
    "/d/e/x",
    "/d/f/x",
    "/d/root/d/root/tmp",
    "/d/up/tmp/a",
    "/ovl",
    "/ovl/a",
    "/ovl/a/x",
    "/ovl/y",
    "/ovl/n",
    "/mnt",
    "/bin/elf",
    "/bin/elf32",
    "/bin/script",
    "/bin/loop",
    "/etc/passwd",
    "/dev",
    "/dev/null",
    "/dev/zero",
    "/dev/full",
    "/dev/urandom",
    "/dev/tty",
    "/dev/console",
    "/dev/ptmx",
    "/dev/pts/0",
    "/dev/pts/ptmx",
    "/dev/pts",
    "/dev/shm",
    "/dev/shm/x",
    "/dev/fd/0",
    "/dev/fd/3",
    "/dev/stdin",
    "/dev/kmsg",
    "/dev/rtc0",
    "/dev/fuse",
    "/dev/net/tun",
    "/dev/loop0",
    "/dev/loop-control",
    "/dev/ram0",
    "/dev/hpet",
    "/dev/mqueue",
    "/dev/tty0",
    "/dev/tty1",
    "/dev/dri/card0",
    "/dev/dri/renderD128",
    "/dev/input/event0",
    "/dev/input/event1",
    "/dev/snd/controlC0",
    "/dev/snd/pcmC0D0p",
    "/dev/snd/pcmC0D0c",
    "/dev/snd/timer",
    "/dev/snd/seq",
    "/dev/fb0",
    "/dev/kvm",
    "/dev/mem",
    "/proc",
    "/proc/self",
    "/proc/self/fd",
    "/proc/self/fd/0",
    "/proc/self/fd/3",
    "/proc/self/fdinfo/3",
    "/proc/self/maps",
    "/proc/self/smaps",
    "/proc/self/mem",
    "/proc/self/pagemap",
    "/proc/self/status",
    "/proc/self/stat",
    "/proc/self/exe",
    "/proc/self/cwd",
    "/proc/self/root",
    "/proc/self/environ",
    "/proc/self/cmdline",
    "/proc/self/auxv",
    "/proc/self/comm",
    "/proc/self/uid_map",
    "/proc/self/gid_map",
    "/proc/self/setgroups",
    "/proc/self/oom_score_adj",
    "/proc/self/ns/pid",
    "/proc/self/ns/user",
    "/proc/self/ns/mnt",
    "/proc/self/ns/net",
    "/proc/self/ns/uts",
    "/proc/self/ns/ipc",
    "/proc/self/ns/cgroup",
    "/proc/self/ns/time",
    "/proc/self/task",
    "/proc/self/task/1/stat",
    "/proc/self/mountinfo",
    "/proc/self/cgroup",
    "/proc/self/limits",
    "/proc/self/io",
    "/proc/self/clear_refs",
    "/proc/self/timerslack_ns",
    "/proc/self/attr/current",
    "/proc/self/coredump_filter",
    "/proc/self/syscall",
    "/proc/self/stack",
    "/proc/self/wchan",
    "/proc/thread-self/stat",
    "/proc/1",
    "/proc/1/status",
    "/proc/1/mem",
    "/proc/2/stat",
    "/proc/2/fd/0",
    "/proc/2/root",
    "/proc/meminfo",
    "/proc/cpuinfo",
    "/proc/mounts",
    "/proc/stat",
    "/proc/uptime",
    "/proc/loadavg",
    "/proc/version",
    "/proc/filesystems",
    "/proc/kmsg",
    "/proc/kcore",
    "/proc/sysrq-trigger",
    "/proc/pressure/memory",
    "/proc/sys/kernel/hostname",
    "/proc/sys/kernel/pid_max",
    "/proc/sys/kernel/ns_last_pid",
    "/proc/sys/kernel/core_pattern",
    "/proc/sys/kernel/random/uuid",
    "/proc/sys/kernel/threads-max",
    "/proc/sys/kernel/shmmax",
    "/proc/sys/kernel/sem",
    "/proc/sys/kernel/msgmax",
    "/proc/sys/vm/overcommit_memory",
    "/proc/sys/vm/drop_caches",
    "/proc/sys/vm/max_map_count",
    "/proc/sys/vm/mmap_min_addr",
    "/proc/sys/fs/file-max",
    "/proc/sys/fs/pipe-max-size",
    "/proc/sys/fs/nr_open",
    "/proc/sys/fs/mqueue/msg_max",
    "/proc/sys/fs/inotify/max_user_watches",
    "/proc/sys/net/core/somaxconn",
    "/proc/sys/net/ipv4/ip_local_port_range",
    "/proc/sys/user/max_user_namespaces",
    "/proc/net/dev",
    "/proc/sysvipc/shm",
    "/sys",
    "/sys/fs/cgroup",
    "/sys/fs/cgroup/cgroup.procs",
    "/sys/fs/cgroup/cgroup.controllers",
    "/sys/fs/cgroup/cgroup.subtree_control",
    "/sys/fs/cgroup/cgroup.threads",
    "/sys/fs/cgroup/cgroup.stat",
    "/sys/fs/cgroup/cpu.stat",
    "/sys/fs/cgroup/memory.stat",
    "/sys/fs/cgroup/a",
    "/sys/fs/cgroup/a/b",
    "/sys/fs/cgroup/a/cgroup.procs",
    "/sys/fs/cgroup/a/cgroup.subtree_control",
    "/sys/fs/cgroup/a/cgroup.type",
    "/sys/fs/cgroup/a/cgroup.freeze",
    "/sys/fs/cgroup/a/cgroup.kill",
    "/sys/fs/cgroup/a/cgroup.events",
    "/sys/fs/cgroup/a/cgroup.max.depth",
    "/sys/fs/cgroup/a/memory.max",
    "/sys/fs/cgroup/a/memory.high",
    "/sys/fs/cgroup/a/memory.min",
    "/sys/fs/cgroup/a/memory.current",
    "/sys/fs/cgroup/a/memory.events",
    "/sys/fs/cgroup/a/memory.swap.max",
    "/sys/fs/cgroup/a/memory.oom.group",
    "/sys/fs/cgroup/a/memory.reclaim",
    "/sys/fs/cgroup/a/pids.max",
    "/sys/fs/cgroup/a/cpu.max",
    "/sys/fs/cgroup/a/cpu.weight",
    "/sys/fs/cgroup/a/cpu.weight.nice",
    "/sys/fs/cgroup/a/cpu.idle",
    "/sys/fs/cgroup/a/cpuset.cpus",
    "/sys/fs/cgroup/a/io.max",
    "/sys/fs/cgroup/a/io.weight",
    "/sys/fs/cgroup/a/b/cgroup.procs",
    "/sys/fs/cgroup/a/b/memory.max",
    "/sys/devices/system/cpu/online",
    "/sys/devices/system/cpu/cpu0/topology/core_id",
    "/sys/class",
    "/sys/class/drm",
    "/sys/class/input",
    "/sys/class/sound",
    "/sys/class/net/lo",
    "/sys/kernel/mm/transparent_hugepage/enabled",
    "/sys/dev/char",
    "/sys/block",
    "a",
    "b",
    "a/b",
    "./a",
    "../a",
    "f",
    "x",
    "tmp",
    "tmp/a",
    "d/l",
    "self",
    "fd/0",
    "",
    "/tmp/a/",
    "/tmp/a//",
    "/d/f/",
    "/tmp/./a/../a",
    "//",
    "/.",
    "/..",
    "/../..",
];

const NAMES: &[&str] = &[
    "tmpfs",
    "proc",
    "sysfs",
    "devpts",
    "devtmpfs",
    "cgroup2",
    "overlay",
    "mqueue",
    "ramfs",
    "bind",
    "ext4",
    "squashfs",
    "nfs",
    "none",
    "/dev/loop0",
    "/d",
    "/tmp",
    "",
    "size=1m,mode=755",
    "size=0",
    "size=18446744073709551615",
    "nr_inodes=1,mode=1777,uid=1",
    "lowerdir=/d,upperdir=/tmp/a,workdir=/tmp/b",
    "lowerdir=/d:/ovl:/tmp",
    "newinstance,ptmxmode=666",
    "hidepid=2,subset=pid",
    "nsdelegate,memory_recursiveprot",
    "ro",
    "remount",
    "user.a",
    "user.",
    "trusted.overlay.opaque",
    "security.capability",
    "system.posix_acl_access",
    "security.selinux",
    "user.very.long.name.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "/q",
    "/q/r",
    "q",
    "/",
    "host",
    "a.b",
    "x",
    "user",
    "keyring",
    "logon",
    "y",
];

const TEXTS: &[&str] = &[
    "0",
    "1",
    "-1",
    "max",
    "100000 1000000",
    "max 100000",
    "+cpu +memory +pids +io",
    "-cpu",
    "+nope",
    "0 0 1",
    "0 1000 1\n",
    "0 0 4294967295",
    "1 0 1\n0 0 1\n",
    "deny",
    "allow",
    "1048576",
    "18446744073709551615",
    "9223372036854775808",
    "100",
    "threaded",
    "domain",
    "1 2 3",
    "0-3",
    "some 10000 1000000",
    "8:0 rbps=1048576",
    "high=1 max=2",
    "default 100",
    "c *:* rwm",
    "populate",
    "2",
    "3",
    "4096",
    "65536",
    "-1000",
    "1000",
    "+17",
    " 1 ",
    "1\n1\n",
    "0x10",
    "1e3",
    "1048576K",
    "1G",
    "frozen",
    "a",
    "x",
    "hostname",
    "\n",
    "",
    "4194304",
    "32768 60999",
    "|/bin/elf %p",
    "always",
    "never",
    "7",
    "self",
    "1 1",
    "max max",
];

/// What to do with a result once the call has returned.
#[derive(Clone, Copy, Debug)]
enum After {
    /// Two descriptors were written at this address.
    FdPair(u64, K),
    /// One id (a timer's) was written there.
    Nothing,
}

/// The generator.
pub struct Gen {
    arch: Arch,
    rng: Rng,
    /// The 64-bit table: call and raw number, with the weights' running sum.
    table: Vec<(Sysno, u64, u64)>,
    total: u64,
    /// The 32-bit table (i386 or ARM): raw number and the call it amounts to.
    table32: Vec<(u64, Sysno)>,
    nr: BTreeMap<String, u64>,
    fds: Vec<(u64, K)>,
    pids: Vec<u64>,
    maps: Vec<(u64, u64)>,
    /// Calls a task is to make next, before any random one.
    plans: BTreeMap<u32, VecDeque<Op>>,
    last: BTreeMap<u32, u64>,
    after: BTreeMap<u32, After>,
    /// Where the next argument block goes in the scratch area.
    bump: u64,
    pokes: Vec<(u64, Vec<u8>)>,
    futex_word: u32,
    started: bool,
    /// Console devices are attached: their nodes are worth more tries.
    devices: bool,
}

impl Gen {
    pub fn new(arch: Arch, seed: u64, devices: bool) -> Self {
        Self::with_rng(arch, Rng::new(seed), devices)
    }

    pub fn with_rng(arch: Arch, rng: Rng, devices: bool) -> Self {
        let mut table = Vec::new();
        let mut nr = BTreeMap::new();
        let mut total = 0;
        for raw in 0..1100u64 {
            let s = arch::decode(arch, raw);
            if matches!(s, Sysno::Unknown(_) | Sysno::NiSyscall) {
                continue;
            }
            nr.entry(format!("{s:?}")).or_insert(raw);
            total += weight(s);
            table.push((s, raw, total));
        }
        let mut table32 = Vec::new();
        for raw in 0..512u64 {
            let nr64 = match arch {
                Arch::X86_64 => arch::i386::entry(raw).nr64(),
                Arch::Aarch64 => arch::arm::entry(raw).nr64(),
            };
            match nr64 {
                Some(u64::MAX) => table32.push((raw, Sysno::Unknown(raw))),
                Some(n) => table32.push((raw, arch::decode(arch, n))),
                None => {}
            }
        }
        Self {
            arch,
            rng,
            table,
            total,
            table32,
            nr,
            fds: vec![(0, K::File), (1, K::File), (2, K::File)],
            pids: vec![1],
            maps: Vec::new(),
            plans: BTreeMap::new(),
            last: BTreeMap::new(),
            after: BTreeMap::new(),
            bump: 0,
            pokes: Vec::new(),
            futex_word: 0,
            started: false,
            devices,
        }
    }

    fn n(&self, name: &str) -> Option<u64> {
        self.nr.get(name).copied()
    }

    // ---- argument blocks ----------------------------------------------------------

    /// Room for `len` bytes in the scratch area (the whole area again once
    /// it is used up: blocks of one call may then overlap, which a guest
    /// may do too).
    fn alloc(&mut self, len: u64) -> u64 {
        let len = len.min(SCRATCH_LEN / 2);
        let align = if len >= 8 { 8 } else { 1 };
        let mut at = self.bump.next_multiple_of(align);
        // Now and then right against the end of the mapping, so that a read
        // one byte too long faults.
        if self.rng.chance(1, 24) {
            at = SCRATCH_LEN - len;
        } else if at + len > SCRATCH_LEN - 0x1000 {
            at = 0;
        }
        self.bump = at + len;
        SCRATCH + at
    }

    fn put(&mut self, bytes: &[u8]) -> u64 {
        let at = self.alloc(bytes.len() as u64);
        self.pokes.push((at, bytes.to_vec()));
        at
    }

    /// `good` most of the time; otherwise a pointer that is null, wild,
    /// read-only, unmapped, in the kernel's half, or ends mid-structure.
    fn ptr(&mut self, good: u64) -> u64 {
        if !self.rng.chance(1, 12) {
            return good;
        }
        match self.rng.below(14) {
            0 | 1 => 0,
            2 => 1,
            3 => RO,
            4 => RO + 0xff8,
            5 => HOLE,
            6 => CODE,
            7 => SCRATCH + SCRATCH_LEN - self.rng.below(16),
            8 => 0xffff_8000_0000_0000,
            9 => 0x0000_8000_0000_0000 - self.rng.below(0x2000),
            10 => u64::MAX - self.rng.below(16),
            11 => (1 << 40) - self.rng.below(0x3000),
            12 => good.wrapping_add(self.rng.below(8)),
            _ => self.rng.interesting(),
        }
    }

    fn cstr(&mut self, s: &[u8]) -> u64 {
        let mut b = s.to_vec();
        // Rarely unterminated, against the end of the mapping.
        if self.rng.chance(1, 60) {
            let at = SCRATCH + SCRATCH_LEN - b.len() as u64;
            self.pokes.push((at, b));
            return at;
        }
        b.push(0);
        let at = self.put(&b);
        self.ptr(at)
    }

    fn path(&mut self) -> u64 {
        let mut p: Vec<u8> = match self.rng.below(40) {
            0 => vec![b'a'; self.rng.pick(&[255usize, 256, 4094, 4095, 4096, 5000])],
            1 => b"/tmp/".iter().copied().chain(vec![b'x'; 255]).collect(),
            2 => "/d/root"
                .repeat(self.rng.range(2, 60) as usize)
                .into_bytes(),
            3 => "a/".repeat(self.rng.range(2, 2100) as usize).into_bytes(),
            4 => "../".repeat(self.rng.range(1, 50) as usize).into_bytes(),
            5 => b"/tmp/\xff\xfe\x80".to_vec(),
            6 => format!(
                "/proc/{}/stat",
                self.rng.pick(&[1u64, 2, 3, 4, 99, 0, u64::MAX])
            )
            .into_bytes(),
            7 => format!("/proc/self/fd/{}", self.rng.below(12)).into_bytes(),
            8 => format!("/proc/self/task/{}/comm", self.rng.below(6)).into_bytes(),
            9 => format!("/dev/pts/{}", self.rng.below(4)).into_bytes(),
            _ => {
                let dev = self.devices && self.rng.chance(1, 4);
                let pool: Vec<&&str> = if dev {
                    PATHS
                        .iter()
                        .filter(|p| {
                            p.starts_with("/dev/dri")
                                || p.starts_with("/dev/snd")
                                || p.starts_with("/dev/input")
                                || p.starts_with("/dev/tty")
                                || p.starts_with("/sys/class")
                        })
                        .collect()
                } else {
                    PATHS.iter().collect()
                };
                pool[self.rng.below(pool.len() as u64) as usize]
                    .as_bytes()
                    .to_vec()
            }
        };
        if self.rng.chance(1, 30) {
            p.push(b'/');
        }
        self.cstr(&p)
    }

    /// Something to write: bytes, or what a file that parses its input
    /// expects, or a protocol's message.
    fn content(&mut self, len: usize) -> Vec<u8> {
        match self.rng.below(12) {
            0..=2 => self.rng.pick(TEXTS).as_bytes().to_vec(),
            3 => format!("{}", self.rng.interesting()).into_bytes(),
            4 => self.wayland(),
            5 => self.netlink(),
            6 => {
                let pid = self.pid();
                format!("{}\n", pid as i64).into_bytes()
            }
            7 => super::machine::elf(self.arch, self.rng.flip()),
            8 => {
                let mut e = super::machine::elf(self.arch, self.rng.flip());
                super::mutate(&mut self.rng, &mut e);
                e
            }
            9 => {
                let mut s = b"#!".to_vec();
                s.extend_from_slice(
                    self.rng
                        .pick(&[
                            "/bin/elf",
                            "/bin/script",
                            "/bin/loop",
                            " /bin/elf  a b",
                            "/tmp/e",
                            "",
                            "/",
                        ])
                        .as_bytes(),
                );
                s.extend(vec![b' '; self.rng.below(3) as usize]);
                s.extend(vec![b'x'; self.rng.pick(&[0usize, 1, 120, 250, 300])]);
                if self.rng.flip() {
                    s.push(b'\n');
                }
                s
            }
            _ => self.rng.bytes(len),
        }
    }

    /// A few Wayland requests: mostly well-formed headers (object, opcode,
    /// size) for the objects a new client can name.
    fn wayland(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        for _ in 0..self.rng.range(1, 6) {
            let obj = self
                .rng
                .pick(&[1u32, 2, 3, 4, 5, 6, 7, 8, 0, 0xff00_0000, 99]);
            let op = self.rng.below(12) as u32;
            let mut body = Vec::new();
            for _ in 0..self.rng.below(6) {
                match self.rng.below(6) {
                    0 => body.extend_from_slice(&(self.rng.below(12) as u32).to_le_bytes()),
                    1 => body.extend_from_slice(&(self.rng.interesting() as u32).to_le_bytes()),
                    2 => {
                        // A string: length with the NUL, bytes, padding.
                        let s = self.rng.pick(&[
                            "wl_compositor",
                            "wl_shm",
                            "xdg_wm_base",
                            "wl_seat",
                            "wl_output",
                            "wl_data_device_manager",
                            "wl_subcompositor",
                            "zwp_linux_dmabuf_v1",
                            "wp_viewporter",
                            "x",
                            "",
                        ]);
                        let n = s.len() as u32 + 1;
                        let n = if self.rng.chance(1, 8) {
                            self.rng.interesting() as u32
                        } else {
                            n
                        };
                        body.extend_from_slice(&n.to_le_bytes());
                        body.extend_from_slice(s.as_bytes());
                        body.push(0);
                        while body.len() % 4 != 0 {
                            body.push(0);
                        }
                    }
                    3 => body.extend_from_slice(&(self.rng.range(2, 40) as u32).to_le_bytes()),
                    _ => body.extend_from_slice(&(self.rng.below(700) as u32).to_le_bytes()),
                }
            }
            let size = 8 + body.len() as u32;
            let size = if self.rng.chance(1, 10) {
                self.rng.interesting() as u32 & 0xffff
            } else {
                size
            };
            out.extend_from_slice(&obj.to_le_bytes());
            out.extend_from_slice(&((size << 16) | op).to_le_bytes());
            out.extend_from_slice(&body);
        }
        out
    }

    /// A netlink request.
    fn netlink(&mut self) -> Vec<u8> {
        let ty = self
            .rng
            .pick(&[16u16, 18, 20, 22, 24, 26, 28, 30, 66, 3, 2, 1, 4]);
        let flags = self.rng.pick(&[0x301u16, 0x5, 0x1, 0x305, 0x401, 0]);
        let n = self.rng.pick(&[0usize, 4, 16, 20, 32, 60]);
        let body = self.rng.bytes(n);
        let len = 16 + body.len() as u32;
        let len = if self.rng.chance(1, 8) {
            self.rng.interesting() as u32
        } else {
            len
        };
        let mut m = Vec::new();
        m.extend_from_slice(&len.to_le_bytes());
        m.extend_from_slice(&ty.to_le_bytes());
        m.extend_from_slice(&flags.to_le_bytes());
        m.extend_from_slice(&(self.rng.below(4) as u32).to_le_bytes());
        m.extend_from_slice(&0u32.to_le_bytes());
        m.extend_from_slice(&body);
        m
    }

    /// A buffer and the length to say it has.
    fn buf(&mut self) -> (u64, u64) {
        let len = match self.rng.below(16) {
            0 => 0,
            1 => 1,
            2..=7 => self.rng.range(1, 256),
            8..=10 => self.rng.range(256, 8192),
            11 => SCRATCH_LEN / 2,
            _ => self.rng.pick(&[8u64, 16, 64, 4096, 4097, 0x1_0000]),
        };
        let data = self.content(len.min(2048) as usize);
        let len = if self.rng.chance(2, 3) && !data.is_empty() {
            data.len() as u64
        } else {
            len
        };
        let at = self.put(&data);
        let at = if self.rng.chance(1, 20) && !self.maps.is_empty() {
            self.rng.pick(&self.maps.clone()).0
        } else {
            at
        };
        // The length it really has, or one that isn't there.
        let said = match self.rng.below(24) {
            0 => self.rng.interesting(),
            1 => 0x7fff_f000,
            2 => len + self.rng.range(1, 0x2_0000),
            _ => len,
        };
        (self.ptr(at), said)
    }

    fn fd(&mut self, want: K) -> u64 {
        match self.rng.below(24) {
            0 => return u64::MAX,
            1 => {
                return self.rng.pick(&[
                    0xffff_ff9c,
                    0xffff_ffff_ffff_ff9c,
                    1023,
                    1024,
                    0x7fff_ffff,
                    100,
                ]);
            }
            2 => return self.rng.below(16),
            _ => {}
        }
        let of: Vec<u64> = self
            .fds
            .iter()
            .filter(|(_, k)| want == K::Any || *k == want)
            .map(|(f, _)| *f)
            .collect();
        if !of.is_empty() && self.rng.chance(5, 6) {
            return self.rng.pick(&of);
        }
        match self.fds.is_empty() {
            true => self.rng.below(8),
            false => {
                let i = self.rng.below(self.fds.len() as u64) as usize;
                self.fds[i].0
            }
        }
    }

    fn pid(&mut self) -> u64 {
        match self.rng.below(12) {
            0 => 0,
            1 => u64::MAX,
            2 => self.rng.pick(&[1u64, 2, 3, 4, 5]),
            3 => self.rng.interesting(),
            4 => (self.rng.pick(&self.pids.clone()) as i64).wrapping_neg() as u64,
            _ => self.rng.pick(&self.pids.clone()),
        }
    }

    fn sig(&mut self) -> u64 {
        match self.rng.below(40) {
            0 => 9,
            1 => 19,
            2 => self
                .rng
                .pick(&[11u64, 15, 20, 21, 22, 5, 6, 7, 8, 4, 2, 3, 1, 13]),
            3 => self
                .rng
                .pick(&[65u64, 64, 0x7fff_ffff, u64::MAX, 128, 33, 32]),
            4..=8 => 0,
            _ => self
                .rng
                .pick(&[10u64, 12, 14, 17, 18, 23, 28, 34, 35, 40, 64, 29, 26, 27]),
        }
    }

    /// A page address: one of the guest's mappings (the scratch area and the
    /// code rarely: a guest that unmaps those just stops making sense), a
    /// hint in free space, or a wild one.
    fn addr(&mut self) -> u64 {
        match self.rng.below(24) {
            0 | 1 => 0,
            2 => SCRATCH + 0x1000 * self.rng.below(SCRATCH_LEN / 0x1000),
            3 => self.rng.pick(&[
                CODE,
                RO,
                HOLE,
                0x1000,
                0x1_0000,
                0xffff_e000,
                0x7fff_ffff_f000,
            ]),
            4 => (1u64 << 40) - 0x1000 * self.rng.range(0, 600),
            5 => self.rng.interesting(),
            6 => self.rng.interesting() & !0xfff,
            7 | 8 => 0x1000_0000 + 0x1000 * self.rng.below(0x1_0000),
            9 => HOLE + 0x1000 * self.rng.below(64),
            _ => match self.maps.is_empty() {
                true => HOLE,
                false => {
                    let (a, l) = self.rng.pick(&self.maps.clone());
                    let pages = (l / 0x1000).max(1);
                    let a = a + 0x1000 * self.rng.below(pages);
                    if self.rng.chance(1, 20) {
                        a + self.rng.below(0x1000)
                    } else {
                        a
                    }
                }
            },
        }
    }

    fn map_len(&mut self) -> u64 {
        match self.rng.below(20) {
            0 => 0,
            1 => self.rng.interesting(),
            2 => self.rng.pick(&[
                1u64 << 30,
                1 << 34,
                1 << 39,
                1 << 40,
                1 << 46,
                1 << 47,
                !0xfff,
                0x7fff_ffff_f000,
            ]),
            3 => self.rng.range(1, 0x4000),
            _ => {
                0x1000
                    * self
                        .rng
                        .pick(&[1u64, 1, 1, 2, 2, 3, 4, 8, 16, 17, 64, 256, 513])
            }
        }
    }

    fn timespec(&mut self) -> Vec<u8> {
        let sec: u64 = match self.rng.below(10) {
            0 => u64::MAX,
            1 => self.rng.interesting(),
            2 => 1,
            3 => 0x7fff_ffff_ffff_ffff,
            _ => 0,
        };
        let nsec: u64 = match self.rng.below(10) {
            0 => 1_000_000_000,
            1 => u64::MAX,
            2 => 0x3fff_ffff,
            3 => 0x3fff_fffe,
            4 => self.rng.interesting(),
            5 => 999_999_999,
            _ => self.rng.below(2_000_000),
        };
        [sec.to_le_bytes(), nsec.to_le_bytes()].concat()
    }

    fn sigset(&mut self) -> Vec<u8> {
        let m: u64 = match self.rng.below(6) {
            0 => 0,
            1 => u64::MAX,
            2 => 1 << (self.sig().wrapping_sub(1) & 63),
            _ => self.rng.next() & !((1 << 8) | (1 << 18)),
        };
        m.to_le_bytes().to_vec()
    }

    fn iovecs(&mut self, n: usize) -> Vec<u8> {
        let mut v = Vec::new();
        for _ in 0..n {
            let (p, l) = self.buf();
            v.extend_from_slice(&p.to_le_bytes());
            v.extend_from_slice(&l.to_le_bytes());
        }
        v
    }

    fn sockaddr(&mut self) -> (Vec<u8>, u64) {
        let mut a = Vec::new();
        match self.rng.below(12) {
            0..=3 => {
                a.extend_from_slice(&1u16.to_le_bytes());
                let name: &[u8] = self.rng.pick(&[
                    b"/tmp/s" as &[u8],
                    b"/tmp/wayland-0",
                    b"\0abstract",
                    b"/tmp/a",
                    b"s",
                    b"",
                    b"/d/fifo",
                    b"/dev/null",
                    b"/tmp/.X11-unix/X0",
                    b"\0",
                    b"/tmp/s2",
                ]);
                a.extend_from_slice(name);
                if self.rng.chance(3, 4) {
                    a.push(0);
                }
                if self.rng.chance(1, 20) {
                    a.resize(110, b'p');
                }
            }
            4..=6 => {
                a.extend_from_slice(&2u16.to_le_bytes());
                a.extend_from_slice(
                    &(self.rng.pick(&[0u16, 80, 53, 1024, 4000, 4001, 65535])).to_be_bytes(),
                );
                let ip: [u8; 4] = self.rng.pick(&[
                    [127, 0, 0, 1],
                    [0, 0, 0, 0],
                    [127, 1, 2, 3],
                    [10, 0, 2, 15],
                    [10, 0, 2, 2],
                    [255, 255, 255, 255],
                    [224, 0, 0, 1],
                    [169, 254, 169, 254],
                    [8, 8, 8, 8],
                    [192, 168, 0, 1],
                ]);
                a.extend_from_slice(&ip);
                a.extend_from_slice(&[0; 8]);
            }
            7 | 8 => {
                a.extend_from_slice(&10u16.to_le_bytes());
                a.extend_from_slice(&(self.rng.pick(&[0u16, 80, 4000, 4001])).to_be_bytes());
                a.extend_from_slice(&0u32.to_le_bytes());
                let mut ip = [0u8; 16];
                match self.rng.below(4) {
                    0 => ip[15] = 1,
                    1 => {}
                    2 => {
                        ip[10] = 0xff;
                        ip[11] = 0xff;
                        ip[12] = 127;
                        ip[15] = 1;
                    }
                    _ => ip.copy_from_slice(&self.rng.bytes(16)),
                }
                a.extend_from_slice(&ip);
                a.extend_from_slice(&(self.rng.below(3) as u32).to_le_bytes());
            }
            9 => {
                a.extend_from_slice(&16u16.to_le_bytes());
                a.extend_from_slice(&0u16.to_le_bytes());
                a.extend_from_slice(&(self.rng.below(3) as u32).to_le_bytes());
                a.extend_from_slice(&(self.rng.interesting() as u32).to_le_bytes());
            }
            10 => {
                a.extend_from_slice(&(self.rng.pick(&[0u16, 17, 38, 40, 3, 0xffff])).to_le_bytes());
                a.extend_from_slice(&self.rng.bytes(18));
            }
            _ => {
                let n = self.rng.below(130) as usize;
                a = self.rng.bytes(n);
            }
        }
        let len = match self.rng.below(12) {
            0 => self.rng.interesting(),
            1 => self.rng.below(4),
            2 => 128,
            3 => a.len() as u64 + 1,
            _ => a.len() as u64,
        };
        (a, len)
    }

    fn cmsgs(&mut self) -> Vec<u8> {
        let mut c = Vec::new();
        for _ in 0..self.rng.below(4) {
            let (level, ty): (u32, u32) = self.rng.pick(&[
                (1, 1),
                (1, 1),
                (1, 2),
                (1, 29),
                (0, 8),
                (41, 50),
                (1, 0),
                (99, 99),
                (17, 103),
                (6, 1),
            ]);
            let body: Vec<u8> = match (level, ty) {
                (1, 1) => {
                    let mut b = Vec::new();
                    for _ in 0..self.rng.pick(&[1u64, 1, 2, 3, 0, 253, 254]) {
                        let fd = self.fd(K::Any) as u32;
                        b.extend_from_slice(&fd.to_le_bytes());
                    }
                    b
                }
                (1, 2) => {
                    let mut b = Vec::new();
                    b.extend_from_slice(&(self.pid() as u32).to_le_bytes());
                    b.extend_from_slice(
                        &(self.rng.pick(&[0u32, 1000, 65534, u32::MAX])).to_le_bytes(),
                    );
                    b.extend_from_slice(
                        &(self.rng.pick(&[0u32, 1000, 65534, u32::MAX])).to_le_bytes(),
                    );
                    b
                }
                _ => {
                    let n = self.rng.below(24) as usize;
                    self.rng.bytes(n)
                }
            };
            let len = 16 + body.len() as u64;
            let len = match self.rng.below(16) {
                0 => self.rng.interesting(),
                1 => len - self.rng.range(1, 16).min(len),
                2 => len + 8,
                _ => len,
            };
            c.extend_from_slice(&len.to_le_bytes());
            c.extend_from_slice(&level.to_le_bytes());
            c.extend_from_slice(&ty.to_le_bytes());
            c.extend_from_slice(&body);
            while c.len() % 8 != 0 {
                c.push(0);
            }
        }
        c
    }

    fn msghdr(&mut self) -> Vec<u8> {
        let (name, namelen) = if self.rng.chance(1, 3) {
            let (a, l) = self.sockaddr();
            let p = self.put(&a);
            (self.ptr(p), l)
        } else {
            (0, 0)
        };
        let n = self.count(8);
        let iov = self.iovecs(n.min(40) as usize);
        let iovp = self.put(&iov);
        let iovp = self.ptr(iovp);
        let (ctl, ctllen) = if self.rng.chance(1, 2) {
            let c = self.cmsgs();
            let said = match self.rng.below(10) {
                0 => self.rng.interesting(),
                1 => c.len() as u64 + 64,
                _ => c.len() as u64,
            };
            let room = c.len().max(64);
            let mut padded = c;
            padded.resize(room, 0);
            let p = self.put(&padded);
            (self.ptr(p), said)
        } else {
            (0, 0)
        };
        let mut m = Vec::new();
        m.extend_from_slice(&name.to_le_bytes());
        m.extend_from_slice(&namelen.to_le_bytes());
        m.extend_from_slice(&iovp.to_le_bytes());
        m.extend_from_slice(&n.to_le_bytes());
        m.extend_from_slice(&ctl.to_le_bytes());
        m.extend_from_slice(&ctllen.to_le_bytes());
        m.extend_from_slice(&(self.rng.below(2) * self.rng.interesting()).to_le_bytes());
        m
    }

    /// A count for an array of `usual` or fewer: sometimes far more than
    /// are there.
    fn count(&mut self, usual: u64) -> u64 {
        match self.rng.below(20) {
            0 => self.rng.interesting(),
            1 => self.rng.pick(&[
                1024u64,
                1025,
                0xffff,
                0x1_0000,
                0x7fff_ffff,
                0xffff_ffff,
                u64::MAX,
            ]),
            2 => 0,
            _ => self.rng.range(1, usual),
        }
    }

    fn bpf(&mut self) -> Vec<u8> {
        let n = match self.rng.below(12) {
            0 => 0,
            1 => self.rng.pick(&[4096u64, 4097, 0xffff]),
            _ => self.rng.range(1, 12),
        };
        let mut prog = Vec::new();
        let insn = |code: u16, jt: u8, jf: u8, k: u32| {
            let mut b = Vec::new();
            b.extend_from_slice(&code.to_le_bytes());
            b.push(jt);
            b.push(jf);
            b.extend_from_slice(&k.to_le_bytes());
            b
        };
        let rets = [
            0x7fff_0000u32,
            0x7fff_0000,
            0x7fff_0000,
            0x0005_0001,
            0x0005_0fff,
            0x0003_0000,
            0x7ffc_0000,
            0x7ff0_0000,
            0x7fc0_0000,
            0,
            0x8000_0000,
            0x1234_5678,
        ];
        let real = n.min(64);
        for i in 0..real {
            let last = i + 1 == real;
            let b = if last {
                insn(0x06, 0, 0, self.rng.pick(&rets))
            } else {
                match self.rng.below(10) {
                    0 | 1 => insn(
                        0x20,
                        0,
                        0,
                        self.rng
                            .pick(&[0u32, 4, 8, 16, 24, 32, 56, 60, 64, 3, 0xffff_ffff]),
                    ),
                    2 | 3 => insn(
                        0x15,
                        self.rng.below(4) as u8,
                        self.rng.below(4) as u8,
                        self.rng.below(400) as u32,
                    ),
                    4 => insn(0x06, 0, 0, self.rng.pick(&rets)),
                    5 => insn(
                        self.rng.pick(&[
                            0x00u16, 0x01, 0x02, 0x03, 0x04, 0x07, 0x14, 0x24, 0x34, 0x35, 0x3c,
                            0x45, 0x54, 0x60, 0x61, 0x80, 0x87, 0x94, 0xa4, 0x1c, 0x05, 0x16, 0x25,
                        ]),
                        self.rng.below(3) as u8,
                        self.rng.below(3) as u8,
                        self.rng.interesting() as u32,
                    ),
                    6 => insn(0x05, 0, 0, self.rng.below(8) as u32),
                    7 => insn(0x34, 0, 0, 0),
                    _ => self.rng.bytes(8),
                }
            };
            prog.extend_from_slice(&b);
        }
        let at = self.put(&prog);
        let at = self.ptr(at);
        let mut f = Vec::new();
        f.extend_from_slice(&(n as u16).to_le_bytes());
        f.extend_from_slice(&[0; 6]);
        f.extend_from_slice(&at.to_le_bytes());
        f
    }

    fn structure(&mut self, st: St) -> Vec<u8> {
        match st {
            St::Timespec => self.timespec(),
            St::Timeval => {
                let mut t = self.timespec();
                let usec = self.rng.pick(&[0u64, 1, 999_999, 1_000_000, u64::MAX, 500]);
                t[8..].copy_from_slice(&usec.to_le_bytes());
                t
            }
            St::Itimerspec | St::Itimerval => [self.timespec(), self.timespec()].concat(),
            St::Sigaction => {
                let handler = self.rng.pick(&[
                    0u64,
                    1,
                    CODE + 0x800,
                    CODE + 0x800,
                    CODE + 0x900,
                    HOLE,
                    u64::MAX,
                    2,
                ]);
                let flags = self.rng.next()
                    & (1 | 2
                        | 4
                        | 0x0400_0000
                        | 0x0800_0000
                        | 0x1000_0000
                        | 0x4000_0000
                        | 0x8000_0000);
                let restorer = self.rng.pick(&[CODE + 0xa00, 0, HOLE]);
                let mask = self.sigset();
                let mut v = Vec::new();
                v.extend_from_slice(&handler.to_le_bytes());
                v.extend_from_slice(&flags.to_le_bytes());
                if self.arch == Arch::X86_64 {
                    v.extend_from_slice(&restorer.to_le_bytes());
                }
                v.extend_from_slice(&mask);
                v.resize(32, 0);
                v
            }
            St::Sigset => self.sigset(),
            St::Siginfo => {
                let mut v = self.rng.bytes(128);
                let sig = self.sig() as u32;
                v[0..4].copy_from_slice(&sig.to_le_bytes());
                let code = self.rng.pick(&[
                    0xffff_ffffu32,
                    0xffff_fffa,
                    0,
                    1,
                    2,
                    0x80,
                    0xffff_fffe,
                    0xffff_fff9,
                ]);
                v[8..12].copy_from_slice(&code.to_le_bytes());
                v
            }
            St::Stack => {
                let sp = self.rng.pick(&[
                    SCRATCH + 0x8000,
                    SCRATCH + SCRATCH_LEN - 0x1000,
                    HOLE,
                    0,
                    RO,
                ]);
                let flags = self.rng.pick(&[0u32, 0, 2, 1, 0x8000_0000, 4]);
                let size = self
                    .rng
                    .pick(&[0x4000u64, 0x2000, 2047, 2048, 0, u64::MAX, 0x1_0000]);
                let mut v = Vec::new();
                v.extend_from_slice(&sp.to_le_bytes());
                v.extend_from_slice(&u64::from(flags).to_le_bytes());
                v.extend_from_slice(&size.to_le_bytes());
                v
            }
            St::Rlimit => {
                let a = self
                    .rng
                    .pick(&[0u64, 1, 64, 1024, 4096, 1 << 20, u64::MAX, 0x7fff_ffff]);
                let b = self
                    .rng
                    .pick(&[0u64, 1, 64, 1024, 4096, 1 << 20, u64::MAX, u64::MAX]);
                [a.to_le_bytes(), b.to_le_bytes()].concat()
            }
            St::Pollfd => {
                let fd = self.fd(K::Any) as u32;
                let ev = self.rng.next() as u16 & 0x27ff;
                let mut v = fd.to_le_bytes().to_vec();
                v.extend_from_slice(&ev.to_le_bytes());
                v.extend_from_slice(&0u16.to_le_bytes());
                v
            }
            St::EpollEvent => {
                let ev = self.rng.next() as u32
                    & (0x1f | 0x2000 | 0x4000_0000 | 0x8000_0000 | 0x1000_0000 | 0x2000_0000);
                let mut v = ev.to_le_bytes().to_vec();
                if self.arch == Arch::Aarch64 {
                    v.extend_from_slice(&[0; 4]);
                }
                v.extend_from_slice(&self.rng.next().to_le_bytes());
                v
            }
            St::CloneArgs => {
                let mut v = Vec::new();
                let flags = self.rng.next() & self.rng.next() & 0x1_ffff_ff00;
                let words = [
                    flags,
                    self.alloc(8),
                    self.alloc(8),
                    self.alloc(8),
                    self.sig(),
                    self.rng.pick(&[0u64, SCRATCH + 0x4000, HOLE]),
                    self.rng.pick(&[0u64, 0x4000, u64::MAX, 16]),
                    self.rng.pick(&[0u64, SCRATCH, u64::MAX]),
                    self.rng.pick(&[0u64, 0, 0, SCRATCH + 0x100, HOLE]),
                    self.rng.pick(&[0u64, 0, 0, 1, 2, 33, u64::MAX]),
                    self.fd(K::Dir),
                ];
                for w in words {
                    v.extend_from_slice(&w.to_le_bytes());
                }
                v
            }
            St::OpenHow => {
                let flags = self.rng.next() & self.rng.next() & O_FLAGS;
                let mode = self.rng.pick(&[0u64, 0o644, 0o7777, 0o10000, u64::MAX]);
                let resolve = self.rng.next() & self.rng.pick(&[0u64, 0x3f, 0x3f, 0xff]);
                [
                    flags.to_le_bytes(),
                    mode.to_le_bytes(),
                    resolve.to_le_bytes(),
                ]
                .concat()
            }
            St::SchedAttr => {
                let mut v = Vec::new();
                v.extend_from_slice(&(self.rng.pick(&[56u32, 48, 0, 4096, 57, 8])).to_le_bytes());
                v.extend_from_slice(
                    &(self.rng.pick(&[0u32, 1, 2, 3, 5, 6, 7, 0x4000_0001])).to_le_bytes(),
                );
                v.extend_from_slice(
                    &(self.rng.next() & self.rng.pick(&[0u64, 0x7f])).to_le_bytes(),
                );
                v.extend_from_slice(
                    &(self.rng.pick(&[0u32, 19, 0xffff_ffec, 20, 100])).to_le_bytes(),
                );
                v.extend_from_slice(&(self.rng.pick(&[0u32, 1, 99, 100])).to_le_bytes());
                for _ in 0..3 {
                    v.extend_from_slice(&self.rng.interesting().to_le_bytes());
                }
                v.extend_from_slice(&self.rng.bytes(8));
                v
            }
            St::SchedParam => self
                .rng
                .pick(&[0u32, 1, 50, 99, 100, u32::MAX])
                .to_le_bytes()
                .to_vec(),
            St::FutexWaitv => {
                let val = u64::from(self.futex_word) + self.rng.below(2);
                let uaddr = self.futex_addr();
                let flags = self.rng.pick(&[2u32, 2, 0x82, 0, 1, 3, 0x100]);
                let mut v = Vec::new();
                v.extend_from_slice(&val.to_le_bytes());
                v.extend_from_slice(&uaddr.to_le_bytes());
                v.extend_from_slice(&flags.to_le_bytes());
                v.extend_from_slice(&(self.rng.below(8) / 7).to_le_bytes()[..4]);
                v
            }
            St::Bpf => self.bpf(),
            St::Rseq => {
                let mut v = vec![0u8; 32];
                v[4..8].copy_from_slice(&(self.rng.interesting() as u32).to_le_bytes());
                v[8..16].copy_from_slice(
                    &self
                        .rng
                        .pick(&[0u64, SCRATCH + 0x200, HOLE, u64::MAX])
                        .to_le_bytes(),
                );
                v
            }
            St::CapHeader => {
                let ver =
                    self.rng
                        .pick(&[0x2008_0522u32, 0x2008_0522, 0x2007_1026, 0x1998_0330, 0]);
                let mut v = ver.to_le_bytes().to_vec();
                v.extend_from_slice(&(self.pid() as u32).to_le_bytes());
                v
            }
            St::CapData => self.rng.bytes(24),
            St::MqAttr => {
                let mut v = Vec::new();
                for w in [
                    self.rng.pick(&[0u64, 0o4000]),
                    self.rng.pick(&[1u64, 10, 0, 11, 65536, u64::MAX]),
                    self.rng.pick(&[1u64, 64, 8192, 0, 8193, 1 << 30, u64::MAX]),
                    0,
                ] {
                    v.extend_from_slice(&w.to_le_bytes());
                }
                v.resize(64, 0);
                v
            }
            St::Sigevent => {
                let mut v = vec![0u8; 64];
                v[0..8].copy_from_slice(&self.rng.next().to_le_bytes());
                let sig = self.sig() as u32;
                v[8..12].copy_from_slice(&sig.to_le_bytes());
                let notify = self.rng.pick(&[0u32, 1, 2, 4, 3, 99]);
                v[12..16].copy_from_slice(&notify.to_le_bytes());
                let tid = self.pid() as u32;
                v[16..20].copy_from_slice(&tid.to_le_bytes());
                v
            }
            St::Flock => {
                let mut v = Vec::new();
                v.extend_from_slice(&(self.rng.pick(&[0u16, 1, 2, 3, 0xffff])).to_le_bytes());
                v.extend_from_slice(&(self.rng.pick(&[0u16, 1, 2, 3])).to_le_bytes());
                v.extend_from_slice(&[0; 4]);
                v.extend_from_slice(&self.rng.interesting().to_le_bytes());
                v.extend_from_slice(&self.rng.interesting().to_le_bytes());
                v.extend_from_slice(&(self.rng.below(4) as u32).to_le_bytes());
                v.extend_from_slice(&[0; 4]);
                v
            }
            St::FdSet => {
                let mut v = vec![0u8; 128];
                v[0] = self.rng.next() as u8;
                v[1] = (self.rng.next() & self.rng.next()) as u8;
                v
            }
            St::Timex => {
                let mut v = vec![0u8; 208];
                v[0..4].copy_from_slice(
                    &(self
                        .rng
                        .pick(&[0u32, 0, 1, 2, 4, 0x10, 0x20, 0x4000, 0x8000, 0x2000, 0xffff]))
                    .to_le_bytes(),
                );
                let fill = self.rng.bytes(40);
                v[8..48].copy_from_slice(&fill);
                v
            }
            St::Robust => {
                // A list head: empty, a cycle, a chain, or off into nowhere.
                let at = SCRATCH + 0x7000;
                let next = self.rng.pick(&[at, at, at + 64, HOLE, 0, u64::MAX, at + 1]);
                let off = self
                    .rng
                    .pick(&[0u64, 16, u64::MAX, 0x7fff_ffff_ffff_ffff, 4]);
                let pending = self.rng.pick(&[0u64, at + 64, HOLE, 1]);
                let mut second = Vec::new();
                second.extend_from_slice(&self.rng.pick(&[at, at + 64, at + 128, 0]).to_le_bytes());
                second.extend_from_slice(&self.rng.next().to_le_bytes());
                second.extend_from_slice(
                    &(self.rng.pick(&[0u32, 1, 0x4000_0001, 0x8000_0000])).to_le_bytes(),
                );
                self.pokes.push((at + 64, second));
                [next.to_le_bytes(), off.to_le_bytes(), pending.to_le_bytes()].concat()
            }
            St::Msgbuf => {
                let mut v = self
                    .rng
                    .pick(&[1u64, 2, 0, u64::MAX, 0x7fff_ffff])
                    .to_le_bytes()
                    .to_vec();
                v.extend_from_slice(&self.rng.bytes(64));
                v
            }
            St::Sembuf => {
                let mut v = (self.rng.below(4) as u16).to_le_bytes().to_vec();
                v.extend_from_slice(
                    &(self.rng.pick(&[1u16, 0xffff, 0, 2, 0x7fff, 0x8000])).to_le_bytes(),
                );
                v.extend_from_slice(
                    &(self.rng.pick(&[0u16, 0o4000, 0o10000, 0o14000])).to_le_bytes(),
                );
                v
            }
            St::Iovec => self.iovecs(1),
            St::Msghdr => self.msghdr(),
            St::Mmsghdr => {
                let mut v = self.msghdr();
                v.extend_from_slice(&[0; 8]);
                v
            }
            St::Argv => {
                let n = match self.rng.below(12) {
                    0 => 0,
                    1 => 200,
                    _ => self.rng.range(1, 4),
                };
                let mut v = Vec::new();
                for _ in 0..n {
                    let s: &[u8] = self.rng.pick(&[
                        b"a" as &[u8],
                        b"/bin/elf",
                        b"-x",
                        b"",
                        b"A=b",
                        b"PATH=/bin",
                        b"LD_PRELOAD=/tmp/a",
                    ]);
                    let p = if self.rng.chance(1, 30) {
                        let long = vec![b'v'; self.rng.pick(&[4096usize, 131_072 / 4])];
                        self.cstr(&long)
                    } else {
                        self.cstr(s)
                    };
                    v.extend_from_slice(&p.to_le_bytes());
                }
                // Now and then no terminator: the kernel walks into what follows.
                if !self.rng.chance(1, 16) {
                    v.extend_from_slice(&0u64.to_le_bytes());
                }
                v
            }
            St::Word => self.rng.interesting().to_le_bytes().to_vec(),
            St::Futex => self.futex_addr().to_le_bytes().to_vec(),
            St::Blob => {
                let n = self.rng.pick(&[8usize, 16, 32, 64, 128, 256, 512]);
                let mut v = self.rng.bytes(n);
                // Fields that are probably small numbers, sizes or pointers.
                for i in (0..n).step_by(8) {
                    match self.rng.below(6) {
                        0 => v[i..i + 8].copy_from_slice(&self.rng.below(16).to_le_bytes()),
                        1 => v[i..i + 8].copy_from_slice(
                            &(SCRATCH + 0x9000 + self.rng.below(0x1000)).to_le_bytes(),
                        ),
                        2 => v[i..i + 8].copy_from_slice(&self.rng.interesting().to_le_bytes()),
                        3 => v[i..i + 8].fill(0),
                        _ => {}
                    }
                }
                v
            }
            St::UserDesc => {
                let mut v = (self.rng.pick(&[u32::MAX, 0, 12, 13, 14, 1, 8191, 8192]))
                    .to_le_bytes()
                    .to_vec();
                v.extend_from_slice(&(self.rng.interesting() as u32).to_le_bytes());
                v.extend_from_slice(&(self.rng.interesting() as u32).to_le_bytes());
                v.extend_from_slice(&(self.rng.next() as u32 & 0xff).to_le_bytes());
                v
            }
            St::MountAttr => {
                let mut v = Vec::new();
                v.extend_from_slice(
                    &(self.rng.next() & self.rng.pick(&[0x7fu64, 0x1f_ffff])).to_le_bytes(),
                );
                v.extend_from_slice(
                    &(self.rng.next() & self.rng.pick(&[0x7fu64, 0x1f_ffff])).to_le_bytes(),
                );
                v.extend_from_slice(
                    &(self
                        .rng
                        .pick(&[0u64, 1 << 18, 1 << 19, 1 << 20, 1 << 17, 3 << 18]))
                    .to_le_bytes(),
                );
                v.extend_from_slice(&(self.fd(K::Any)).to_le_bytes());
                v
            }
            St::XattrArgs => {
                let (p, l) = self.buf();
                let mut v = p.to_le_bytes().to_vec();
                v.extend_from_slice(&(l as u32).to_le_bytes());
                v.extend_from_slice(&(self.rng.below(4) as u32).to_le_bytes());
                v
            }
        }
    }

    /// A futex word in the scratch area (holding `futex_word`), or not one.
    fn futex_addr(&mut self) -> u64 {
        let at = SCRATCH + 0x6000 + 4 * self.rng.below(4);
        self.pokes
            .push((SCRATCH + 0x6000, self.futex_word.to_le_bytes().to_vec()));
        match self.rng.below(16) {
            0 => at + 1,
            1 => HOLE,
            2 => RO,
            3 => 0,
            _ => at,
        }
    }

    fn ioctl_cmd(&mut self) -> u64 {
        const KNOWN: &[u64] = &[
            0x5401,
            0x5402,
            0x5403,
            0x5404,
            0x5405,
            0x5406,
            0x5407,
            0x5408,
            0x5409,
            0x540a,
            0x540b,
            0x540c,
            0x540d,
            0x540e,
            0x540f,
            0x5410,
            0x5411,
            0x5412,
            0x5413,
            0x5414,
            0x5415,
            0x5416,
            0x5417,
            0x5418,
            0x541b,
            0x541c,
            0x541d,
            0x541e,
            0x5420,
            0x5421,
            0x5422,
            0x5423,
            0x5424,
            0x5425,
            0x5427,
            0x5428,
            0x5429,
            0x542a,
            0x542d,
            0x542e,
            0x542f,
            0x5450,
            0x5451,
            0x5452,
            0x5460,
            0x8004_5430,
            0x4004_5431,
            0x5441,
            0x8004_5432,
            0x8004_5438,
            0x4004_5436,
            0x802c_542a,
            0x402c_542b,
            0x4b3a,
            0x4b3b,
            0x4b44,
            0x4b45,
            0x4b46,
            0x4b47,
            0x5600,
            0x5601,
            0x5602,
            0x5603,
            0x5605,
            0x5606,
            0x5607,
            0x560a,
            0x8912,
            0x8913,
            0x8914,
            0x8915,
            0x8916,
            0x8917,
            0x891b,
            0x8921,
            0x8922,
            0x8927,
            0x8933,
            0x8910,
            0x8946,
            0x8906,
            0x8907,
            0x8901,
            0x8902,
            0x8903,
            0x8904,
            0x8905,
            0x890b,
            0x890c,
            0x8970,
            0x89a0,
            0x8940,
            0x8008_1272,
            0x1260,
            0x125d,
            0x1268,
            0x8008_1270,
            0x1261,
            0x1264,
            0x127b,
            0x1277,
            0x4c00,
            0x4c01,
            0x4c02,
            0x4c03,
            0x4c04,
            0x4c05,
            0x4c80,
            0x4c81,
            0x4c82,
            0x8008_6601,
            0x4008_6602,
            0x8004_6601,
            0x4004_6602,
            0x8004_7601,
            0x4004_9409,
            0x4020_940d,
            0xc018_9436,
            0xc020_9436,
            0xc020_660b,
            0x4030_582a,
            0x801c_581f,
            0x401c_5820,
            0x5829,
            0xc0c0_5825,
            0x8004_5200,
            0x4004_5203,
            0x8040_5208,
            0xb701,
            0xb702,
            0xb703,
            0xb704,
            0x8004_b705,
            0x8008_b706,
            0xb707,
            0xb708,
            0xc050_2100,
            0xc050_2101,
            0x4040_2102,
            0x4018_2103,
            0xc018_2105,
            0xc058_ff0b,
            0xff01,
            0xff02,
            0xff03,
            0xff04,
            0xff05,
            0xff06,
            0xff07,
            0xff08,
            0x8018_aa3f,
            0xae01,
            0xae03,
            0xae41,
            0x4004_54ca,
            0x8004_54d2,
            0x4004_54d8,
            0x7001,
            0x7002,
            0x8024_7009,
            0x4024_700a,
            0x4008_700f,
        ];
        if !self.rng.chance(1, 3) {
            return self.rng.pick(KNOWN);
        }
        // Built from its parts: direction, size, type and number. DRM, ALSA
        // and evdev requests are of this form, sizes checked against it.
        let ty = self.rng.pick(&[
            b'd', b'd', b'd', b'A', b'A', b'U', b'E', b'E', b'T', b'f', b'F', b'X', b'a', b'W',
            b'H', b'V', b'N', b'R', b'P', b'L', 0x12, 0x89, 0xae, 0xb7, b'!', 0xff, 0xaa, b'p',
            b'v', b'S', b'I',
        ]);
        let nr = match self.rng.below(4) {
            0 => self.rng.below(256),
            _ => self.rng.below(0x40),
        };
        let nr = if ty == b'd' && self.rng.flip() {
            self.rng.pick(&[
                0x00u64, 0x01, 0x02, 0x0c, 0x0d, 0x09, 0x0a, 0x1e, 0x1f, 0x2d, 0x2e, 0x40, 0x41,
                0x42, 0x43, 0x44, 0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xaa, 0xab, 0xac,
                0xad, 0xae, 0xaf, 0xb0, 0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba,
                0xbb, 0xbc, 0xbd, 0xbe, 0xbf, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8,
                0xc9, 0xca, 0xcb, 0xcc, 0xcd, 0xce,
            ])
        } else {
            nr
        };
        let size = match self.rng.below(6) {
            0 => self.rng.below(0x4000),
            1 => self.rng.pick(&[0u64, 0x3fff, 1, 2]),
            _ => self.rng.pick(&[
                4u64, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80,
                88, 96, 104, 112, 120, 128, 136, 200, 248, 256, 280, 288, 304, 608,
            ]),
        };
        let dir = self.rng.pick(&[3u64, 3, 2, 1, 0]);
        (dir << 30) | (size << 16) | (u64::from(ty) << 8) | nr
    }

    // ---- one call ----------------------------------------------------------

    fn args(&mut self, sys: Sysno, how: [A; 6]) -> [u64; 6] {
        let mut out = [0u64; 6];
        for i in 0..6 {
            let v = match how[i] {
                Set => continue,
                N => {
                    if self.rng.chance(1, 20) {
                        self.rng.interesting()
                    } else {
                        0
                    }
                }
                Any => match self.rng.below(8) {
                    0 => self.fd(K::Any),
                    1 => {
                        let a = self.alloc(64);
                        self.ptr(a)
                    }
                    2 => self.pid(),
                    3 => self.rng.below(16),
                    4 => self.addr(),
                    _ => self.rng.interesting(),
                },
                Fd(k) => self.fd(k),
                Dfd => match self.rng.below(6) {
                    0..=2 => 0xffff_ffff_ffff_ff9c,
                    3 => 0xffff_ff9c,
                    _ => self.fd(K::Dir),
                },
                Path => self.path(),
                Str => {
                    let s = self.rng.pick(NAMES);
                    self.cstr(s.as_bytes())
                }
                Buf(len) => {
                    let (p, l) = self.buf();
                    out[len as usize] = l;
                    p
                }
                Out(n) => {
                    let a = self.alloc(u64::from(n));
                    self.ptr(a)
                }
                LenPtr => {
                    let v =
                        self.rng
                            .pick(&[128u32, 128, 16, 4, 0, 1, 110, 0xffff_ffff, 0x8000_0000]);
                    let a = self.put(&v.to_le_bytes());
                    self.ptr(a)
                }
                Len => match self.rng.below(8) {
                    0 => self.rng.interesting(),
                    1 => 0,
                    _ => self
                        .rng
                        .pick(&[1u64, 8, 64, 128, 4096, 0x1_0000, 0x10_0000]),
                },
                Flags(mask) => match self.rng.below(12) {
                    0 => self.rng.interesting(),
                    1 => self.rng.next(),
                    2 => 0,
                    3 | 4 => mask & (1u64 << self.rng.below(64)),
                    _ => self.rng.next() & self.rng.next() & mask,
                },
                One(of) => {
                    if self.rng.chance(1, 16) {
                        self.rng.interesting()
                    } else {
                        self.rng.pick(of)
                    }
                }
                Small => match self.rng.below(10) {
                    0 => self.rng.interesting(),
                    1 => u64::MAX,
                    _ => self.rng.below(12),
                },
                Off => match self.rng.below(8) {
                    0 => self.rng.interesting(),
                    1 => 0x7fff_ffff_ffff_f000,
                    2 => 0x1000 * self.rng.below(8),
                    _ => self.rng.below(6000),
                },
                Mode => self.rng.pick(&[
                    0o644u64,
                    0o755,
                    0o777,
                    0,
                    0o4755,
                    0o1777,
                    0o10644,
                    0o20666,
                    0o60600,
                    0o140777,
                    0o170000,
                    0o7777,
                    u64::MAX,
                ]),
                Id => self.rng.pick(&[
                    0u64,
                    0,
                    1,
                    1000,
                    65534,
                    65535,
                    0xffff_ffff,
                    u64::MAX,
                    0x1_0000,
                ]),
                Pid => self.pid(),
                Sig => self.sig(),
                Addr => self.addr(),
                MapLen => self.map_len(),
                S(st) => {
                    if st == St::Futex {
                        self.futex_addr()
                    } else {
                        let b = self.structure(st);
                        let b = self.spoil(b);
                        let a = self.put(&b);
                        match self.rng.chance(1, 10) && st != St::Blob {
                            true => self.ptr(0),
                            false => self.ptr(a),
                        }
                    }
                }
                Arr(st, count) => {
                    let n = self.count(6);
                    let real = n.min(match st {
                        St::Iovec => 1100,
                        _ => 40,
                    });
                    let mut b = Vec::new();
                    for _ in 0..real {
                        b.extend(self.structure(st));
                        if b.len() > 0x6000 {
                            break;
                        }
                    }
                    let b = self.spoil(b);
                    let a = self.put(&b);
                    if (count as usize) < 6 && !matches!(how[count as usize], Small | N | Flags(_))
                    {
                        out[count as usize] = n;
                    }
                    self.ptr(a)
                }
                Sockaddr(len) => {
                    let (a, l) = self.sockaddr();
                    out[len as usize] = l;
                    let p = self.put(&a);
                    self.ptr(p)
                }
                IoctlCmd => self.ioctl_cmd(),
                Clock => match self.rng.below(10) {
                    0 => self.rng.interesting(),
                    1 => !(self.pid() << 3) | self.rng.below(8),
                    _ => self.rng.below(12),
                },
            };
            out[i] = v;
        }
        self.tune(sys, &mut out);
        out
    }

    /// A structure as written, or with a field or two changed.
    fn spoil(&mut self, mut b: Vec<u8>) -> Vec<u8> {
        if self.rng.chance(1, 12) {
            super::mutate(&mut self.rng, &mut b);
        }
        b
    }

    /// What the table can't say: arguments that depend on each other.
    fn tune(&mut self, sys: Sysno, a: &mut [u64; 6]) {
        use Sysno as Y;
        match sys {
            // An anonymous mapping, most of the time, where there is room.
            Y::Mmap => {
                if self.rng.chance(2, 3) {
                    a[3] = (a[3] & !0x13) | 0x22;
                    if self.rng.chance(1, 4) {
                        a[3] |= 0x10;
                    }
                    if self.rng.chance(1, 3) {
                        a[3] = (a[3] & !0x3) | 1;
                    }
                }
                if self.rng.chance(1, 2) {
                    a[5] &= !0xfff;
                }
                if a[3] & 0x20 != 0 && self.rng.chance(3, 4) {
                    a[4] = u64::MAX;
                }
            }
            // A new thread or process, with a signal a parent can wait for.
            Y::Clone => {
                a[0] = match self.rng.below(8) {
                    0 => 0x11,
                    1 => 0x100 | 0x200 | 0x400 | 0x800 | 0x1_0000 | 0x4_0000,
                    2 => 0x4000 | 0x100 | 0x11,
                    3 => 0x1000 | 0x11,
                    4 => (a[0] & 0x7e02_0000) | 0x11,
                    5 => 0x2000 | 0x11,
                    _ => a[0],
                };
            }
            // Signals whose default action ends or stops the task are
            // mostly sent to others.
            Y::Futex => {
                if self.rng.chance(1, 2) {
                    a[2] = u64::from(self.futex_word);
                }
            }
            // The requests that set inode flags (`FS_IOC_SETFLAGS` of both
            // widths, `FS_IOC_FSSETXATTR`) take a word of `FS_*_FL` or a
            // `struct fsxattr`: mostly ones a filesystem keeps (immutable,
            // append-only, no-dump, no-atime), so that the calls after it
            // meet a file that refuses them; now and then one it doesn't.
            Y::Ioctl
                if matches!(a[1], 0x4008_6602 | 0x4004_6602 | 0x401c_5820)
                    && self.rng.chance(3, 4) =>
            {
                let block = if a[1] == 0x401c_5820 {
                    let xflags = self.rng.pick(&[
                        0u32,
                        0x8,
                        0x10,
                        0x40,
                        0x80,
                        0x18,
                        0xc0,
                        0x200,
                        0x8000_0000,
                        u32::MAX,
                    ]);
                    let mut v = vec![0u8; 28];
                    v[..4].copy_from_slice(&xflags.to_le_bytes());
                    // An extent size, a project or padding that isn't zero.
                    if self.rng.chance(1, 4) {
                        let at = self.rng.pick(&[4usize, 12, 16, 20, 24]);
                        v[at..at + 4]
                            .copy_from_slice(&(self.rng.interesting() as u32).to_le_bytes());
                    }
                    v
                } else {
                    let flags = self.rng.pick(&[
                        0u64,
                        0x10,
                        0x20,
                        0x40,
                        0x80,
                        0x30,
                        0xc0,
                        0x50,
                        0xa0,
                        0x8_0000,
                        0x2000_0000,
                        0x4000_0000,
                        0xffff_ffff,
                        u64::MAX,
                    ]);
                    flags.to_le_bytes().to_vec()
                };
                let at = self.put(&block);
                a[2] = self.ptr(at);
            }
            // The pointer-authentication options take key bits and zeroes.
            Y::Prctl if matches!(a[0], 54 | 60 | 61) && self.rng.chance(3, 4) => {
                let keys = self.rng.below(0x20);
                a[1..5].fill(0);
                match a[0] {
                    54 => a[1] = keys,
                    60 => {
                        a[1] = keys & 0xf;
                        a[2] = a[1] & self.rng.below(0x10);
                    }
                    _ => {}
                }
            }
            Y::Ptrace => {
                if matches!(a[0], 0x4204 | 0x4205) {
                    a[2] = self.rng.pick(&[
                        1u64, 2, 0x202, 0x400, 0x401, 0x402, 0x404, 0x405, 0x200, 0x201, 0x406,
                        0x407, 0x408, 0x409, 0x40a, 3, 0,
                    ]);
                    let (p, l) = self.buf();
                    let iov = [p.to_le_bytes(), l.to_le_bytes()].concat();
                    a[3] = self.put(&iov);
                }
            }
            Y::Setsockopt | Y::Getsockopt => {
                a[2] = match (a[1], self.rng.below(8)) {
                    (_, 0) => self.rng.interesting(),
                    (1, _) => self.rng.below(80),
                    (6, _) => self.rng.below(40),
                    (41, _) => self.rng.below(80),
                    (270, _) => self.rng.below(16),
                    _ => self.rng.below(52),
                };
            }
            Y::Prlimit64 | Y::Getrlimit | Y::Setrlimit => {
                let i = usize::from(sys == Y::Prlimit64);
                a[i] = self.rng.pick(&[
                    0u64, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99,
                ]);
            }
            Y::Kill | Y::Tkill => {
                // Not every task at once, often.
                if a[0] == u64::MAX && self.rng.chance(3, 4) {
                    a[0] = 0;
                }
            }
            _ => {}
        }
    }

    /// A random call of `task`.
    fn call(&mut self, task: u32, mode32: bool) -> Op {
        self.bump = 0;
        self.pokes.clear();
        // A raw number nobody has, or known ones with arguments of any kind.
        let (sys, raw, compat) = if mode32 || (self.arch == Arch::X86_64 && self.rng.chance(1, 40))
        {
            let (raw, sys) = self.rng.pick(&self.table32.clone());
            (sys, raw, !mode32)
        } else {
            let at = self.rng.below(self.total);
            let i = self.table.partition_point(|&(_, _, sum)| sum <= at);
            let (sys, raw, _) = self.table[i.min(self.table.len() - 1)];
            (sys, raw, false)
        };
        let (raw, how) = match self.rng.below(40) {
            0 => {
                let odd = [
                    self.rng.below(600),
                    self.rng.interesting(),
                    0xf_0001,
                    0xf_0002,
                    0xf_0005,
                    0x4000_0000 | raw,
                ];
                (self.rng.pick(&odd), [Any; 6])
            }
            1 | 2 => (raw, [Any; 6]),
            _ => (raw, spec(sys)),
        };
        let args = self.args(sys, how);
        let after = match sys {
            Sysno::Pipe | Sysno::Pipe2 => After::FdPair(args[0], K::Pipe),
            Sysno::Socketpair => After::FdPair(args[3], K::Sock),
            _ => After::Nothing,
        };
        self.after.insert(task, after);
        let mut op = Op::sys(task, raw, args);
        op.pokes = std::mem::take(&mut self.pokes);
        if compat {
            op = op.compat();
        }
        if self.rng.chance(1, 300) {
            op.sp = Some(self.rng.pick(&[
                0u64,
                8,
                HOLE + 0x100,
                RO + 0x800,
                SCRATCH + 0x100,
                u64::MAX,
                SCRATCH + SCRATCH_LEN,
                0xffff_8000_0000_0000,
            ]));
        }
        op
    }

    /// A fault, trap or interrupt instead of a call.
    fn leave(&mut self, task: u32) -> Op {
        let addr = match self.rng.below(6) {
            0 => 0,
            1 => HOLE + self.rng.below(0x100),
            2 => RO,
            3 => SCRATCH,
            4 => self.addr(),
            _ => self.rng.interesting(),
        };
        let pc = self.rng.pick(&[CODE + 0x200, HOLE, 0, u64::MAX]);
        let exit = match self.rng.below(12) {
            0..=2 => Exit::Interrupted,
            3 | 4 => Exit::MemFault {
                addr,
                write: self.rng.flip(),
            },
            5 => Exit::IllegalInstruction { pc },
            6 => Exit::Breakpoint {
                pc,
                code: self.rng.interesting(),
            },
            7 => Exit::Misaligned {
                addr,
                write: self.rng.flip(),
            },
            8 => Exit::ArithmeticFault {
                pc,
                code: self.rng.interesting(),
                vector: self.rng.pick(&[0, 16, 19, 4, 255]),
            },
            9 => Exit::ProtectionFault { pc },
            10 => Exit::DebugTrap {
                pc,
                dr6: self.rng.interesting(),
            },
            _ => Exit::MemFault {
                addr: self.rng.next(),
                write: true,
            },
        };
        let mut op = Op::leave(task, exit);
        if self.rng.chance(1, 8) {
            op.sp = Some(self.rng.pick(&[
                0u64,
                HOLE + 0x100,
                RO + 0x800,
                SCRATCH + 0x100,
                u64::MAX,
                0xffff_8000_0000_0000,
            ]));
        }
        op
    }

    // ---- sequences worth making on purpose ----------------------------------------

    fn planned(&mut self, task: u32, name: &str, args: [u64; 6], pokes: Vec<(u64, Vec<u8>)>) {
        let Some(nr) = self.n(name) else {
            return;
        };
        let mut op = Op::sys(task, nr, args);
        op.pokes = pokes;
        self.plans.entry(task).or_default().push_back(op);
    }

    /// Open one of everything a later call may want a descriptor of.
    fn prelude(&mut self, task: u32) {
        const CWD: u64 = 0xffff_ffff_ffff_ff9c;
        let s = SCRATCH + 0xe000;
        let str_at = |i: u64| s + 0x100 * i;
        let mut opens: Vec<(&str, u64)> = vec![
            ("/tmp/a", 0o102 | 0o1000),
            ("/", 0o200000),
            ("/tmp", 0o200000),
            ("/d/f", 2),
            ("/dev/null", 2),
            ("/dev/zero", 2),
            ("/dev/ptmx", 2),
            ("/proc/self/maps", 0),
            ("/proc/self/mem", 2),
            ("/proc/self/status", 0),
            ("/sys/fs/cgroup", 0o200000),
            ("/sys/fs/cgroup/cgroup.procs", 2),
            ("/proc/self/ns/pid", 0),
            ("/dev/urandom", 0),
            ("/ovl/a/x", 2),
            ("/dev/shm/x", 0o102),
            ("/proc/self/fd", 0o200000),
            ("/proc", 0o200000),
            ("/d/fifo", 0o4002),
            ("/proc/self/uid_map", 2),
            ("/dev/tty", 2),
            ("/dev/pts/0", 2),
            ("/proc/self/pagemap", 0),
            ("/sys/fs/cgroup/cgroup.subtree_control", 2),
            ("/tmp/b", 0o102 | 0o2000),
        ];
        if self.devices {
            opens.extend([
                ("/dev/dri/card0", 2),
                ("/dev/input/event0", 2),
                ("/dev/input/event1", 2),
                ("/dev/snd/controlC0", 2),
                ("/dev/snd/pcmC0D0p", 2),
                ("/dev/snd/pcmC0D0c", 2),
                ("/dev/tty0", 2),
                ("/dev/snd/timer", 2),
                ("/dev/dri/card0", 2),
            ]);
        }
        let keep = if self.devices { 3 } else { 2 };
        for (i, (path, flags)) in opens.into_iter().enumerate() {
            if self.rng.chance(keep, 4) {
                let mut p = path.as_bytes().to_vec();
                p.push(0);
                self.planned(
                    task,
                    "Openat",
                    [CWD, str_at(i as u64 % 16), flags, 0o644, 0, 0],
                    vec![(str_at(i as u64 % 16), p)],
                );
            }
        }
        let fds = s + 0x1800;
        if self.rng.chance(3, 4) {
            self.planned(task, "Pipe2", [fds, 0, 0, 0, 0, 0], Vec::new());
            self.after.remove(&task);
        }
        for (domain, ty) in [
            (1u64, 1u64),
            (1, 2),
            (1, 5),
            (2, 1),
            (2, 2),
            (10, 1),
            (16, 3),
            (1, 0x801),
        ] {
            if self.rng.chance(1, 2) {
                self.planned(task, "Socket", [domain, ty, 0, 0, 0, 0], Vec::new());
            }
        }
        if self.rng.chance(3, 4) {
            let ty = self.rng.pick(&[1u64, 2, 5]);
            self.planned(task, "Socketpair", [1, ty, 0, fds + 16, 0, 0], Vec::new());
        }
        for (name, args) in [
            ("EpollCreate1", [0u64; 6]),
            ("Eventfd2", [0, 0, 0, 0, 0, 0]),
            ("TimerfdCreate", [1, 0, 0, 0, 0, 0]),
            ("InotifyInit1", [0; 6]),
            ("MemfdCreate", [str_at(0), 2, 0, 0, 0, 0]),
            ("PidfdOpen", [1, 0, 0, 0, 0, 0]),
            ("Signalfd4", [u64::MAX, fds + 32, 8, 0, 0, 0]),
            ("Userfaultfd", [0; 6]),
            ("MqOpen", [str_at(15), 0o102, 0o644, 0, 0, 0]),
            ("Mmap", [0, 0x4000, 3, 0x22, u64::MAX, 0]),
            ("Mmap", [0, 0x2000, 3, 0x21, u64::MAX, 0]),
            ("Shmget", [0, 0x2000, 0o1666, 0, 0, 0]),
        ] {
            if self.rng.chance(2, 3) {
                let pokes = if name == "MqOpen" {
                    vec![(str_at(15), b"/q\0".to_vec())]
                } else {
                    Vec::new()
                };
                self.planned(task, name, args, pokes);
            }
        }
        if self.devices && self.rng.chance(3, 4) {
            // A client of the compositor, saying hello.
            let mut addr = 1u16.to_le_bytes().to_vec();
            addr.extend_from_slice(b"/tmp/wayland-0\0");
            self.planned(task, "Socket", [1, 1, 0, 0, 0, 0], Vec::new());
            self.planned(
                task,
                "Connect",
                [LAST, s + 0x1900, addr.len() as u64, 0, 0, 0],
                vec![(s + 0x1900, addr)],
            );
        }
    }

    /// A few calls that only mean something one after the other.
    fn idiom(&mut self, task: u32) {
        const CWD: u64 = 0xffff_ffff_ffff_ff9c;
        let s = SCRATCH + 0xd000;
        match self.rng.below(14) {
            // A program written to a file and run: the loader's input is
            // the guest's own.
            0 | 1 => {
                let mut image = super::machine::elf(self.arch, self.rng.chance(1, 4));
                if self.rng.chance(3, 4) {
                    super::mutate(&mut self.rng, &mut image);
                }
                if self.rng.chance(1, 6) {
                    image = self.content(256);
                }
                image.truncate(0x800);
                let len = image.len() as u64;
                let fd_at = s + 0xf00;
                self.planned(
                    task,
                    "Openat",
                    [CWD, s, 0o1101, 0o755, 0, 0],
                    vec![(s, b"/tmp/e\0".to_vec())],
                );
                self.planned(task, "Dup3", [LAST, 200, 0, 0, 0, 0], Vec::new());
                self.planned(
                    task,
                    "Write",
                    [200, s + 0x100, len, 0, 0, 0],
                    vec![(s + 0x100, image)],
                );
                self.planned(task, "Close", [200, 0, 0, 0, 0, 0], Vec::new());
                self.planned(
                    task,
                    "Execve",
                    [s, fd_at, fd_at, 0, 0, 0],
                    vec![(fd_at, vec![0; 8])],
                );
            }
            // A listening socket and a connection to it.
            2 | 3 => {
                let unix = self.rng.flip();
                let (domain, addr) = if unix {
                    let mut a = 1u16.to_le_bytes().to_vec();
                    a.extend_from_slice(b"/tmp/s\0");
                    (1u64, a)
                } else {
                    let mut a = 2u16.to_le_bytes().to_vec();
                    a.extend_from_slice(&4000u16.to_be_bytes());
                    a.extend_from_slice(&[127, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
                    (2u64, a)
                };
                let len = addr.len() as u64;
                self.planned(task, "Socket", [domain, 1, 0, 0, 0, 0], Vec::new());
                self.planned(task, "Dup3", [LAST, 201, 0, 0, 0, 0], Vec::new());
                self.planned(
                    task,
                    "Bind",
                    [201, s, len, 0, 0, 0],
                    vec![(s, addr.clone())],
                );
                self.planned(task, "Listen", [201, 4, 0, 0, 0, 0], Vec::new());
                self.planned(task, "Socket", [domain, 0x801, 0, 0, 0, 0], Vec::new());
                self.planned(task, "Connect", [LAST, s, len, 0, 0, 0], vec![(s, addr)]);
                self.planned(task, "Accept4", [201, 0, 0, 0o4000, 0, 0], Vec::new());
            }
            // A child that asks to be traced and stops, for the ptrace calls.
            4 => {
                self.planned(task, "Clone", [17, 0, 0, 0, 0, 0], Vec::new());
            }
            5 => {
                self.planned(task, "Ptrace", [0, 0, 0, 0, 0, 0], Vec::new());
                self.planned(task, "Getpid", [0; 6], Vec::new());
                self.planned(task, "Kill", [LAST, 19, 0, 0, 0, 0], Vec::new());
            }
            // An epoll set watching what is open, another one watching it.
            6 => {
                let fd = self.fd(K::Any);
                let ev = [1u32.to_le_bytes().to_vec(), vec![0; 12]].concat();
                self.planned(task, "EpollCreate1", [0; 6], Vec::new());
                self.planned(task, "Dup3", [LAST, 202, 0, 0, 0, 0], Vec::new());
                self.planned(
                    task,
                    "EpollCtl",
                    [202, 1, fd, s, 0, 0],
                    vec![(s, ev.clone())],
                );
                self.planned(task, "EpollCreate1", [0; 6], Vec::new());
                self.planned(
                    task,
                    "EpollCtl",
                    [LAST, 1, 202, s, 0, 0],
                    vec![(s, ev.clone())],
                );
                self.planned(task, "EpollCtl", [202, 1, LAST, s, 0, 0], vec![(s, ev)]);
            }
            // A user namespace, then its maps.
            7 => {
                let ns = self
                    .rng
                    .pick(&[0x1000_0000u64, 0x1002_0000, 0x3002_0000, 0x7e02_0000]);
                self.planned(task, "Unshare", [ns, 0, 0, 0, 0, 0], Vec::new());
                self.planned(
                    task,
                    "Openat",
                    [CWD, s, 2, 0, 0, 0],
                    vec![(s, b"/proc/self/uid_map\0".to_vec())],
                );
                let map = self.rng.pick(TEXTS).as_bytes().to_vec();
                let len = map.len() as u64;
                self.planned(
                    task,
                    "Write",
                    [LAST, s + 0x100, len, 0, 0, 0],
                    vec![(s + 0x100, map)],
                );
            }
            // A cgroup with a limit, and the task in it.
            8 => {
                self.planned(
                    task,
                    "Mkdirat",
                    [CWD, s, 0o755, 0, 0, 0],
                    vec![(s, b"/sys/fs/cgroup/a\0".to_vec())],
                );
                let file = self.rng.pick(&[
                    "memory.max",
                    "pids.max",
                    "cpu.max",
                    "cgroup.procs",
                    "memory.high",
                    "cgroup.freeze",
                    "cgroup.type",
                    "cgroup.subtree_control",
                    "io.max",
                ]);
                let mut p = format!("/sys/fs/cgroup/a/{file}").into_bytes();
                p.push(0);
                self.planned(
                    task,
                    "Openat",
                    [CWD, s + 0x100, 2, 0, 0, 0],
                    vec![(s + 0x100, p)],
                );
                let val = self.rng.pick(TEXTS).as_bytes().to_vec();
                let len = val.len() as u64;
                self.planned(
                    task,
                    "Write",
                    [LAST, s + 0x200, len, 0, 0, 0],
                    vec![(s + 0x200, val)],
                );
            }
            // A signal handler, and the signal.
            9 => {
                let sig = self.rng.pick(&[10u64, 12, 14, 11, 7, 5, 4, 8]);
                let mut act = Vec::new();
                act.extend_from_slice(&(CODE + 0x800).to_le_bytes());
                act.extend_from_slice(
                    &self
                        .rng
                        .pick(&[0x0400_0004u64, 0x0400_0000, 0x1400_0004, 0x0c00_0004, 4])
                        .to_le_bytes(),
                );
                act.extend_from_slice(&(CODE + 0xa00).to_le_bytes());
                act.extend_from_slice(&0u64.to_le_bytes());
                self.planned(task, "RtSigaction", [sig, s, 0, 8, 0, 0], vec![(s, act)]);
                if self.rng.flip() {
                    self.planned(task, "Kill", [0, sig, 0, 0, 0, 0], Vec::new());
                } else if let Some(op) = self.plans.get_mut(&task) {
                    op.push_back(Op::leave(
                        task,
                        Exit::MemFault {
                            addr: HOLE,
                            write: true,
                        },
                    ));
                }
                if self.rng.chance(2, 3) {
                    self.planned(task, "RtSigreturn", [0; 6], Vec::new());
                }
            }
            // A mapping of a file, then the file cut short under it.
            10 => {
                self.planned(
                    task,
                    "Openat",
                    [CWD, s, 0o102, 0o644, 0, 0],
                    vec![(s, b"/tmp/m\0".to_vec())],
                );
                self.planned(task, "Dup3", [LAST, 203, 0, 0, 0, 0], Vec::new());
                self.planned(task, "Ftruncate", [203, 0x3000, 0, 0, 0, 0], Vec::new());
                let (share, cut) = (
                    self.rng.pick(&[1u64, 2]),
                    self.rng.pick(&[0u64, 0x800, 0x1000]),
                );
                self.planned(task, "Mmap", [0, 0x3000, 3, share, 203, 0], Vec::new());
                self.planned(task, "Ftruncate", [203, cut, 0, 0, 0, 0], Vec::new());
            }
            // A reservation far larger than the machine, and calls that
            // take all of it: as a buffer to write, send and read with, as
            // a range to protect, advise, lock, sync, look at and move.
            // What the host does for one is to cost what is there, not
            // what the guest says.
            11 | 12 => self.reservation(task),
            // A pty pair.
            _ => {
                self.planned(
                    task,
                    "Openat",
                    [CWD, s, 2, 0, 0, 0],
                    vec![(s, b"/dev/ptmx\0".to_vec())],
                );
                self.planned(task, "Dup3", [LAST, 204, 0, 0, 0, 0], Vec::new());
                self.planned(
                    task,
                    "Ioctl",
                    [204, 0x4004_5431, s + 0x100, 0, 0, 0],
                    vec![(s + 0x100, vec![0; 4])],
                );
                self.planned(
                    task,
                    "Openat",
                    [CWD, s + 0x200, 2, 0, 0, 0],
                    vec![(s + 0x200, b"/dev/pts/0\0".to_vec())],
                );
            }
        }
    }
}

/// What a planned call writes into guest memory first.
type Pokes = Vec<(u64, Vec<u8>)>;

impl Gen {
    /// See [`Gen::idiom`]: a reservation, and calls over the whole of it.
    fn reservation(&mut self, task: u32) {
        let s = SCRATCH + 0xc000;
        let at = 0x2_0000_0000 + 0x10_0000_0000 * self.rng.below(4);
        let len = self.rng.pick(&[1u64 << 30, 1 << 32, 1 << 34, 1 << 36]);
        // MAP_FIXED | MAP_NORESERVE | MAP_ANONYMOUS, private or shared.
        let how = 0x4030 | self.rng.pick(&[1u64, 2, 2]);
        let prot = self.rng.pick(&[3u64, 3, 3, 1, 0]);
        self.planned(task, "Mmap", [at, len, prot, how, u64::MAX, 0], Vec::new());
        self.maps.push((at, len));
        // A page of it touched now and then, and a hole made in it.
        if self.rng.chance(1, 2) {
            let page = at + 0x1000 * self.rng.below(len / 0x1000);
            self.planned(task, "Getrandom", [page, 64, 0, 0, 0, 0], Vec::new());
        }
        if self.rng.chance(1, 4) {
            let page = at + 0x1000 * self.rng.below(len / 0x1000);
            self.planned(task, "Munmap", [page, 0x1000, 0, 0, 0, 0], Vec::new());
        }
        let vec = [at, len, at, len].map(u64::to_le_bytes).concat();
        let msg = {
            // msghdr: no name, the two segments, no control.
            let mut m = vec![0u8; 56];
            m[16..24].copy_from_slice(&(s + 0x100).to_le_bytes());
            m[24..32].copy_from_slice(&2u64.to_le_bytes());
            m
        };
        for _ in 0..self.rng.range(2, 6) {
            let fd = self.fd(K::Any);
            let part = self.rng.pick(&[len, len, len / 2, 0x7fff_f000, 1 << 20]);
            let dontwait = self.rng.pick(&[0x40u64, 0x40, 0x4040, 0]);
            let (either, a, b) = (self.rng.chance(1, 2), self.rng.below(4), self.rng.below(24));
            let none = Vec::new();
            let (name, args, pokes): (&str, [u64; 6], Pokes) = match self.rng.below(20) {
                0 => ("Write", [fd, at, part, 0, 0, 0], none),
                1 => ("Read", [fd, at, part, 0, 0, 0], none),
                2 => ("Sendto", [fd, at, part, dontwait, 0, 0], none),
                3 => ("Recvfrom", [fd, at, part, dontwait, 0, 0], none),
                4 => (
                    if either { "Writev" } else { "Readv" },
                    [fd, s + 0x100, 2, 0, 0, 0],
                    vec![(s + 0x100, vec.clone())],
                ),
                5 => (
                    if either { "Sendmsg" } else { "Recvmsg" },
                    [fd, s, dontwait, 0, 0, 0],
                    vec![(s, msg.clone()), (s + 0x100, vec.clone())],
                ),
                6 => (
                    if either { "Pwrite64" } else { "Pread64" },
                    [fd, at, part, [0, at, 1 << 40, 4096][a as usize], 0, 0],
                    none,
                ),
                7 => ("Getrandom", [at, part, 0, 0, 0, 0], none),
                8 => (
                    "Mprotect",
                    [at, part, [0, 1, 3, 7][a as usize], 0, 0, 0],
                    none,
                ),
                // (Every advice Linux has a number for, and one it hasn't.)
                9 | 10 => ("Madvise", [at, part, b + u64::from(b > 22), 0, 0, 0], none),
                11 => (
                    if either { "Mlock" } else { "Munlock" },
                    [at, part, 0, 0, 0, 0],
                    none,
                ),
                12 => ("Msync", [at, part, [1, 2, 4, 6][a as usize], 0, 0, 0], none),
                13 => (
                    "Mincore",
                    [at, part, [s, at, HOLE, 0][a as usize], 0, 0, 0],
                    none,
                ),
                14 => {
                    // MREMAP_MAYMOVE, with FIXED or DONTUNMAP now and then.
                    let flags = [1u64, 1, 3, 5][a as usize];
                    let new = if either { part } else { 2 * part };
                    (
                        "Mremap",
                        [at, part, new, flags, at + 0x8_0000_0000, 0],
                        none,
                    )
                }
                15 => (
                    if either {
                        "ProcessVmReadv"
                    } else {
                        "ProcessVmWritev"
                    },
                    [1, s + 0x100, 1, s + 0x110, 1, 0],
                    vec![(s + 0x100, vec.clone())],
                ),
                16 => (
                    "Mbind",
                    [at, part, a, s, 2, 0],
                    vec![(s, vec![1, 0, 0, 0, 0, 0, 0, 0])],
                ),
                17 => ("Mseal", [at, part, 0, 0, 0, 0], none),
                18 => ("Clone", [0x11, 0, 0, 0, 0, 0], none),
                _ => ("Munmap", [at, part, 0, 0, 0, 0], none),
            };
            self.planned(task, name, args, pokes);
        }
    }
}

impl Script for Gen {
    fn next(&mut self, task: u32, mode32: bool, mem: &mut GuestMemory) -> Option<Op> {
        if self.rng.exhausted() {
            return None;
        }
        // What the last call wrote, once it has returned.
        if let Some(After::FdPair(at, k)) = self.after.remove(&task)
            && self.last.get(&task) == Some(&0)
            && let Ok(b) = mem.read_vec(at, 8)
        {
            for half in [&b[..4], &b[4..]] {
                let fd = u64::from(u32::from_le_bytes(half.try_into().unwrap()));
                if fd < 4096 {
                    self.fds.push((fd, k));
                }
            }
        }
        if !self.started {
            self.started = true;
            if !mode32 {
                self.prelude(task);
            }
        }
        if let Some(mut op) = self.plans.get_mut(&task).and_then(VecDeque::pop_front) {
            op.task = task;
            if let What::Sys { args, .. } = &mut op.what {
                let last = self.last.get(&task).copied().unwrap_or(u64::MAX);
                for a in args.iter_mut().filter(|a| **a == LAST) {
                    *a = last;
                }
            }
            return Some(op);
        }
        if !mode32 && self.rng.chance(1, 24) {
            self.idiom(task);
        }
        // On a machine with devices, a call on one of them with its
        // arguments shaped now and then (see `devgen.rs`).
        if self.devices && !mode32 && self.rng.chance(1, 12) {
            self.device(task);
        }
        if self.rng.chance(1, 100) {
            return Some(self.leave(task));
        }
        Some(self.call(task, mode32))
    }

    fn result(&mut self, task: u32, op: &Op, ret: u64) {
        self.last.insert(task, ret);
        let What::Sys { nr, compat, .. } = op.what else {
            return;
        };
        if compat || (ret as i64) < 0 {
            return;
        }
        use Sysno as Y;
        let kind = match arch::decode(self.arch, nr) {
            Y::Openat
            | Y::Open
            | Y::Creat
            | Y::Openat2
            | Y::Dup
            | Y::Dup2
            | Y::Dup3
            | Y::Fcntl
            | Y::OpenTree
            | Y::Fsopen
            | Y::Fsmount
            | Y::Fspick => Some(K::File),
            Y::Socket | Y::Accept | Y::Accept4 => Some(K::Sock),
            Y::EpollCreate | Y::EpollCreate1 => Some(K::Epoll),
            Y::Eventfd | Y::Eventfd2 => Some(K::Event),
            Y::TimerfdCreate => Some(K::Timer),
            Y::Signalfd | Y::Signalfd4 => Some(K::Signal),
            Y::InotifyInit | Y::InotifyInit1 => Some(K::Inotify),
            Y::MemfdCreate | Y::MemfdSecret | Y::Userfaultfd => Some(K::Memfd),
            Y::PidfdOpen | Y::PidfdGetfd => Some(K::Pidfd),
            Y::MqOpen => Some(K::Mq),
            Y::Mmap | Y::Mremap | Y::Shmat | Y::Brk => {
                if ret >= 0x1000 && ret & 0xfff == 0 {
                    if self.maps.len() >= 12 {
                        self.maps.remove(0);
                    }
                    self.maps.push((ret, 0x4000));
                }
                None
            }
            Y::Clone | Y::Clone3 | Y::Fork | Y::Vfork | Y::Getpid | Y::Gettid | Y::Getppid => {
                if ret != 0 && !self.pids.contains(&ret) {
                    self.pids.push(ret);
                }
                None
            }
            _ => None,
        };
        if let Some(mut k) = kind
            && ret < 4096
        {
            // A directory, if it was opened as one.
            if let What::Sys { args, .. } = &op.what
                && matches!(arch::decode(self.arch, nr), Y::Openat)
                && args[2] & 0o200000 != 0
            {
                k = K::Dir;
            }
            if self.fds.len() >= 48 {
                self.fds.remove(3);
            }
            self.fds.push((ret, k));
        }
        self.futex_word = self
            .futex_word
            .wrapping_add(u32::from(self.rng.chance(1, 50)));
    }

    fn forked(&mut self, parent: u32, child: u32) {
        // A new process often has something to do first.
        if self.rng.chance(1, 3) {
            self.idiom(child);
        }
        let _ = parent;
    }
}

// ---- calls on the devices, shaped -----------------------------------------------------

impl Gen {
    /// Plan a call on a device node with its `ioctl` structure shaped, the
    /// node opened at its own descriptor first one time in four (and set
    /// up as a program would have it half of those).
    fn device(&mut self, task: u32) {
        use super::devgen;
        // (An area of the scratch page nothing else is planned in.)
        let base = SCRATCH + 0x1_8000;
        let dev = self.rng.below(devgen::DEVS.len() as u64) as usize;
        let mut calls = Vec::new();
        if self.rng.chance(1, 4) {
            calls.extend(devgen::open(&mut self.rng, dev, base));
            if self.rng.flip() {
                calls.extend(devgen::setup(&mut self.rng, dev, base));
            }
        }
        for _ in 0..self.rng.range(1, 4) {
            calls.push(devgen::call(&mut self.rng, dev, base));
        }
        for (name, args, pokes) in calls {
            self.planned(task, name, args, pokes);
        }
    }
}
