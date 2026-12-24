//! Darwin's BSD system calls, as the Linux calls they amount to.

use super::kqueue::Layout;
use super::process;
use super::{Call, Kernel, Post, SCRATCH_BIG, ServiceCtx, is_err, linux_nr};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::darwin::abi::{self, sys};
use crate::vcpu::{GuestMemory, Vcpu};

/// Linux `AT_FDCWD`, as a register.
const CWD: u64 = abi::LINUX_AT_FDCWD as u64;
/// Linux `AT_SYMLINK_NOFOLLOW`.
const NOFOLLOW: u64 = 0x100;
/// Linux `AT_REMOVEDIR`.
const REMOVEDIR: u64 = 0x200;
/// Darwin's `MAXPATHLEN`: what `F_GETPATH`'s buffer holds.
const MAXPATHLEN: u64 = 1024;

/// `ULF_WAKE_ALL`, `ULF_NO_ERRNO`: `ulock` flags.
const ULF_WAKE_ALL: u64 = 0x100;
const ULF_NO_ERRNO: u64 = 0x0100_0000;

/// Whether `ulock` operation `op` is on a word shared between processes
/// (`UL_COMPARE_AND_WAIT_SHARED`, `UL_UNFAIR_LOCK64_SHARED`,
/// `UL_COMPARE_AND_WAIT64_SHARED`).
const fn ulock_shared(op: u64) -> bool {
    matches!(op & 0xff, 3 | 4 | 6)
}

/// Whether `ulock` operation `op` compares 64 bits (`UL_UNFAIR_LOCK64_SHARED`,
/// `UL_COMPARE_AND_WAIT64`, `UL_COMPARE_AND_WAIT64_SHARED`).
const fn ulock_wide(op: u64) -> bool {
    matches!(op & 0xff, 4..=6)
}

/// `fd` as the `int` it is (sign-extended), the way Linux handlers read it.
pub(super) const fn int(fd: u64) -> u64 {
    fd as i32 as i64 as u64
}

impl Kernel {
    /// BSD call `nr` with arguments `a`.
    #[allow(clippy::too_many_lines, clippy::match_same_arms)] // a flat syscall table
    pub(super) fn darwin_bsd(
        &self,
        cx: &mut ServiceCtx,
        nr: u64,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let arch = self.arch;
        let l = |s: Sysno, args: [u64; 6]| Call::linux(s, args, Post::Bsd);
        // The name-resolution service's turn, if it has clients.
        self.darwin_dns_poll();
        // A terminal named Darwin's way (`/dev/ttysNNN`).
        let a = self.darwin_tty_path(cx, nr, a, vcpu, mem);
        match nr {
            sys::EXIT => l(Sysno::ExitGroup, [a[0], 0, 0, 0, 0, 0]),
            sys::READ | sys::READ_NOCANCEL => l(Sysno::Read, [int(a[0]), a[1], a[2], 0, 0, 0]),
            // A socket with SO_NOSIGPIPE is written to without the signal.
            sys::WRITE | sys::WRITE_NOCANCEL => self
                .darwin_quiet_write(cx, a, false, vcpu, mem)
                .unwrap_or_else(|| l(Sysno::Write, [int(a[0]), a[1], a[2], 0, 0, 0])),
            sys::READV | sys::READV_NOCANCEL => l(Sysno::Readv, [int(a[0]), a[1], a[2], 0, 0, 0]),
            sys::WRITEV | sys::WRITEV_NOCANCEL => self
                .darwin_quiet_write(cx, a, true, vcpu, mem)
                .unwrap_or_else(|| l(Sysno::Writev, [int(a[0]), a[1], a[2], 0, 0, 0])),
            sys::PREAD | sys::PREAD_NOCANCEL => {
                l(Sysno::Pread64, [int(a[0]), a[1], a[2], a[3], 0, 0])
            }
            sys::PWRITE | sys::PWRITE_NOCANCEL => {
                l(Sysno::Pwrite64, [int(a[0]), a[1], a[2], a[3], 0, 0])
            }
            sys::OPEN | sys::OPEN_NOCANCEL => l(
                Sysno::Openat,
                [CWD, a[0], abi::open_flags(arch, a[1]), a[2] & 0o7777, 0, 0],
            ),
            sys::OPENAT | sys::OPENAT_NOCANCEL => l(
                Sysno::Openat,
                [
                    abi::dirfd(a[0]),
                    a[1],
                    abi::open_flags(arch, a[2]),
                    a[3] & 0o7777,
                    0,
                    0,
                ],
            ),
            sys::CLOSE | sys::CLOSE_NOCANCEL => l(Sysno::Close, [int(a[0]), 0, 0, 0, 0, 0]),
            sys::GETPID => Call::linux(Sysno::Getpid, [0; 6], Post::Pid),
            // The first process's parent is launchd.
            sys::GETPPID => Call::linux(Sysno::Getppid, [0; 6], Post::Ppid),
            sys::GETUID => l(Sysno::Getuid, [0; 6]),
            sys::GETEUID => l(Sysno::Geteuid, [0; 6]),
            sys::GETGID => l(Sysno::Getgid, [0; 6]),
            sys::GETEGID => l(Sysno::Getegid, [0; 6]),
            sys::SETUID => l(Sysno::Setuid, [a[0], 0, 0, 0, 0, 0]),
            sys::SETGID => l(Sysno::Setgid, [a[0], 0, 0, 0, 0, 0]),
            sys::SETEUID => l(Sysno::Setresuid, [u64::MAX, a[0], u64::MAX, 0, 0, 0]),
            sys::SETEGID => l(Sysno::Setresgid, [u64::MAX, a[0], u64::MAX, 0, 0, 0]),
            sys::SETREUID => l(Sysno::Setreuid, [a[0], a[1], 0, 0, 0, 0]),
            sys::SETREGID => l(Sysno::Setregid, [a[0], a[1], 0, 0, 0, 0]),
            sys::GETGROUPS => l(Sysno::Getgroups, [a[0], a[1], 0, 0, 0, 0]),
            sys::SETGROUPS => l(Sysno::Setgroups, [a[0], a[1], 0, 0, 0, 0]),
            sys::GETPGRP => Call::linux(Sysno::Getpgid, [0; 6], Post::Pid),
            sys::GETPGID => match abi::pid_to_linux(a[0]) {
                Some(p) => Call::linux(Sysno::Getpgid, [p, 0, 0, 0, 0, 0], Post::Pid),
                None => Call::fail(Errno::ESRCH),
            },
            sys::SETPGID => match (abi::pid_to_linux(a[0]), abi::pid_to_linux(a[1])) {
                (Some(p), Some(g)) => l(Sysno::Setpgid, [p, g, 0, 0, 0, 0]),
                _ => Call::fail(Errno::EPERM),
            },
            // The new session keeps its login name (`socket`).
            sys::SETSID => self.darwin_setsid(cx, vcpu, mem),
            sys::GETSID => match abi::pid_to_linux(a[0]) {
                Some(p) => Call::linux(Sysno::Getsid, [p, 0, 0, 0, 0, 0], Post::Pid),
                None => Call::fail(Errno::ESRCH),
            },
            sys::GETPRIORITY => self.darwin_priority(cx, None, a[0], a[1], vcpu, mem),
            sys::SETPRIORITY => self.darwin_priority(cx, Some(a[2]), a[0], a[1], vcpu, mem),
            sys::THREAD_SELFID => l(Sysno::Gettid, [0; 6]),
            sys::ISSETUGID => Call::done(0, Post::Bsd),
            sys::UMASK => l(Sysno::Umask, [a[0], 0, 0, 0, 0, 0]),
            sys::DUP => l(Sysno::Dup, [int(a[0]), 0, 0, 0, 0, 0]),
            sys::DUP2 if a[0] == a[1] => {
                // dup2(fd, fd) is fd, if it is open.
                let r = self.dispatch(
                    cx,
                    Sysno::Fcntl,
                    linux_nr(Sysno::Fcntl),
                    &[int(a[0]), 1, 0, 0, 0, 0],
                    vcpu,
                    mem,
                );
                Call::done(if is_err(r) { r } else { a[0] as i64 }, Post::Bsd)
            }
            sys::DUP2 => l(Sysno::Dup3, [int(a[0]), int(a[1]), 0, 0, 0, 0]),
            sys::PIPE => match self.darwin_scratch(cx, vcpu, mem) {
                Some(s) => Call::linux(Sysno::Pipe2, [s, 0, 0, 0, 0, 0], Post::Pipe { scratch: s }),
                None => Call::fail(Errno::ENOMEM),
            },
            sys::CHDIR => l(Sysno::Chdir, [a[0], 0, 0, 0, 0, 0]),
            sys::FCHDIR => l(Sysno::Fchdir, [int(a[0]), 0, 0, 0, 0, 0]),
            sys::ACCESS => l(Sysno::Faccessat, [CWD, a[0], a[1], 0, 0, 0]),
            sys::FACCESSAT => l(
                Sysno::Faccessat2,
                [abi::dirfd(a[0]), a[1], a[2], abi::at_flags(a[3]), 0, 0],
            ),
            sys::MKDIR => l(Sysno::Mkdirat, [CWD, a[0], a[1], 0, 0, 0]),
            sys::MKDIRAT => l(Sysno::Mkdirat, [abi::dirfd(a[0]), a[1], a[2], 0, 0, 0]),
            sys::RMDIR => l(Sysno::Unlinkat, [CWD, a[0], REMOVEDIR, 0, 0, 0]),
            sys::UNLINK => l(Sysno::Unlinkat, [CWD, a[0], 0, 0, 0, 0]),
            sys::UNLINKAT => l(
                Sysno::Unlinkat,
                [
                    abi::dirfd(a[0]),
                    a[1],
                    abi::at_flags(a[2]) & REMOVEDIR,
                    0,
                    0,
                    0,
                ],
            ),
            sys::RENAME => l(Sysno::Renameat, [CWD, a[0], CWD, a[1], 0, 0]),
            sys::RENAMEAT => l(
                Sysno::Renameat,
                [abi::dirfd(a[0]), a[1], abi::dirfd(a[2]), a[3], 0, 0],
            ),
            sys::SYMLINK => l(Sysno::Symlinkat, [a[0], CWD, a[1], 0, 0, 0]),
            sys::SYMLINKAT => l(Sysno::Symlinkat, [a[0], abi::dirfd(a[1]), a[2], 0, 0, 0]),
            sys::LINK => l(Sysno::Linkat, [CWD, a[0], CWD, a[1], 0, 0]),
            sys::LINKAT => l(
                Sysno::Linkat,
                [
                    abi::dirfd(a[0]),
                    a[1],
                    abi::dirfd(a[2]),
                    a[3],
                    abi::at_flags(a[4]),
                    0,
                ],
            ),
            sys::READLINK => l(Sysno::Readlinkat, [CWD, a[0], a[1], a[2], 0, 0]),
            sys::READLINKAT => l(
                Sysno::Readlinkat,
                [abi::dirfd(a[0]), a[1], a[2], a[3], 0, 0],
            ),
            sys::CHMOD => l(Sysno::Fchmodat, [CWD, a[0], a[1], 0, 0, 0]),
            sys::FCHMOD => l(Sysno::Fchmod, [int(a[0]), a[1], 0, 0, 0, 0]),
            sys::FCHMODAT => l(Sysno::Fchmodat, [abi::dirfd(a[0]), a[1], a[2], 0, 0, 0]),
            sys::CHOWN => l(Sysno::Fchownat, [CWD, a[0], a[1], a[2], 0, 0]),
            sys::LCHOWN => l(Sysno::Fchownat, [CWD, a[0], a[1], a[2], NOFOLLOW, 0]),
            sys::FCHOWN => l(Sysno::Fchown, [int(a[0]), a[1], a[2], 0, 0, 0]),
            sys::FCHOWNAT => l(
                Sysno::Fchownat,
                [abi::dirfd(a[0]), a[1], a[2], a[3], abi::at_flags(a[4]), 0],
            ),
            sys::TRUNCATE => l(Sysno::Truncate, [a[0], a[1], 0, 0, 0, 0]),
            sys::FTRUNCATE => l(Sysno::Ftruncate, [int(a[0]), a[1], 0, 0, 0, 0]),
            sys::FSYNC | sys::FSYNC_NOCANCEL => l(Sysno::Fsync, [int(a[0]), 0, 0, 0, 0, 0]),
            sys::FDATASYNC => l(Sysno::Fdatasync, [int(a[0]), 0, 0, 0, 0, 0]),
            sys::SYNC => l(Sysno::Sync, [0; 6]),
            sys::FLOCK => l(Sysno::Flock, [int(a[0]), a[1], 0, 0, 0, 0]),
            sys::LSEEK => {
                // SEEK_HOLE and SEEK_DATA are 3 and 4 on Darwin, 4 and 3 on Linux.
                let whence = match a[2] {
                    3 => 4,
                    4 => 3,
                    w => w,
                };
                l(Sysno::Lseek, [int(a[0]), a[1], whence, 0, 0, 0])
            }
            sys::MUNMAP => l(Sysno::Munmap, [a[0], a[1], 0, 0, 0, 0]),
            sys::MPROTECT => l(Sysno::Mprotect, [a[0], a[1], a[2] & 7, 0, 0, 0]),
            sys::MSYNC | sys::MSYNC_NOCANCEL => {
                // MS_SYNC is 0x10 on Darwin, 4 on Linux.
                let f = (a[2] & 3) | if a[2] & 0x10 != 0 { 4 } else { 0 };
                l(Sysno::Msync, [a[0], a[1], f, 0, 0, 0])
            }
            // MADV_ZERO isn't advice: the allocator hands the pages out as
            // zeroed memory after it.
            sys::MADVISE if a[2] as u32 == super::vmregion::MADV_ZERO => {
                let page = crate::darwin::load::page_size(self.arch);
                match super::vmregion::zero(mem, a[0], a[1], page) {
                    Ok(()) => Call::done(0, Post::Bsd),
                    Err(e) => Call::fail(e),
                }
            }
            // The rest is only advice (and Darwin's values aren't Linux's).
            sys::MADVISE => Call::done(0, Post::Bsd),
            sys::MINCORE => l(Sysno::Mincore, [a[0], a[1], a[2], 0, 0, 0]),
            sys::MLOCK => l(Sysno::Mlock, [a[0], a[1], 0, 0, 0, 0]),
            sys::MUNLOCK => l(Sysno::Munlock, [a[0], a[1], 0, 0, 0, 0]),
            sys::MMAP => self.darwin_mmap(cx, a, vcpu, mem),
            sys::KILL => match (abi::signal_to_linux(a[1]), abi::pid_to_linux(a[0])) {
                (0, _) if a[1] != 0 => Call::fail(Errno::EINVAL),
                // launchd: there, but not to be signalled.
                (_, None) => Call::fail(Errno::EPERM),
                (sig, Some(p)) => l(Sysno::Kill, [int(p), sig, 0, 0, 0, 0]),
            },
            sys::GETRUSAGE => l(Sysno::Getrusage, [int(a[0]), a[1], 0, 0, 0, 0]),
            sys::WAIT4 | sys::WAIT4_NOCANCEL => match abi::pid_to_linux(a[0]) {
                Some(p) => Call::linux(
                    Sysno::Wait4,
                    [
                        int(p),
                        a[1],
                        abi::wait_options_to_linux(a[2] & 0x13),
                        a[3],
                        0,
                        0,
                    ],
                    Post::Wait { user: a[1] },
                ),
                None => Call::fail(Errno::ECHILD),
            },
            sys::GETTIMEOFDAY => Call::linux(
                Sysno::Gettimeofday,
                [a[0], a[1], 0, 0, 0, 0],
                Post::TimeOfDay { user: a[2] },
            ),
            sys::GETRLIMIT => match abi::rlimit_to_linux(a[0]) {
                Some(r) => Call::linux(
                    Sysno::Getrlimit,
                    [r, a[1], 0, 0, 0, 0],
                    Post::Rlimit { user: a[1] },
                ),
                None => Call::fail(Errno::EINVAL),
            },
            sys::SETRLIMIT => match abi::rlimit_to_linux(a[0]) {
                Some(r) => l(Sysno::Setrlimit, [r, a[1], 0, 0, 0, 0]),
                None => Call::fail(Errno::EINVAL),
            },
            sys::GETDTABLESIZE => Call::done(
                cx.cur
                    .rlimits
                    .soft(super::super::sys_misc::RLIMIT_NOFILE)
                    .min(i32::MAX as u64) as i64,
                Post::Bsd,
            ),
            sys::GETENTROPY if a[1] > 256 => Call::fail(Errno::EINVAL),
            sys::GETENTROPY => Call::linux(Sysno::Getrandom, [a[0], a[1], 0, 0, 0, 0], Post::Zero),
            sys::STAT | sys::STAT64 => {
                self.darwin_stat(cx, Sysno::Newfstatat, [CWD, a[0], 0, 0], a[1], vcpu, mem)
            }
            sys::LSTAT | sys::LSTAT64 => self.darwin_stat(
                cx,
                Sysno::Newfstatat,
                [CWD, a[0], 0, NOFOLLOW],
                a[1],
                vcpu,
                mem,
            ),
            sys::FSTAT | sys::FSTAT64 => {
                self.darwin_stat(cx, Sysno::Fstat, [int(a[0]), 0, 0, 0], a[1], vcpu, mem)
            }
            sys::FSTATAT | sys::FSTATAT64 => self.darwin_stat(
                cx,
                Sysno::Newfstatat,
                [abi::dirfd(a[0]), a[1], 0, abi::at_flags(a[3]) & NOFOLLOW],
                a[2],
                vcpu,
                mem,
            ),
            sys::GETDIRENTRIES64 => self.darwin_getdirentries(cx, a, vcpu, mem),
            sys::FCNTL | sys::FCNTL_NOCANCEL => self.darwin_fcntl(cx, a, vcpu, mem),
            sys::IOCTL => self.darwin_ioctl(cx, a, vcpu, mem),
            sys::SELECT | sys::SELECT_NOCANCEL => self.darwin_select(cx, a, vcpu, mem),
            sys::POLL | sys::POLL_NOCANCEL => self.darwin_poll(cx, a, vcpu, mem),
            sys::SIGPROCMASK | sys::PTHREAD_SIGMASK => self.darwin_sigprocmask(cx, a, vcpu, mem),
            sys::SIGACTION => self.darwin_sigaction(cx, a, vcpu, mem),
            sys::SIGALTSTACK => self.darwin_sigaltstack(cx, a, vcpu, mem),
            sys::SIGRETURN => self.darwin_sigreturn(cx, a, vcpu, mem),
            sys::SIGSUSPEND | sys::SIGSUSPEND_NOCANCEL => self.darwin_sigsuspend(cx, a, vcpu, mem),
            sys::SIGWAIT => self.darwin_sigwait(cx, a, vcpu, mem),
            sys::SIGPENDING => self.darwin_sigpending(cx, a, vcpu, mem),
            sys::SETITIMER => self.darwin_itimer(cx, true, a, vcpu, mem),
            sys::GETITIMER => self.darwin_itimer(cx, false, a, vcpu, mem),
            sys::SEMWAIT_SIGNAL | sys::SEMWAIT_SIGNAL_NOCANCEL => {
                self.darwin_semwait_signal(cx, a, vcpu, mem)
            }
            sys::FORK | sys::VFORK => self.darwin_fork(cx, vcpu, mem),
            sys::WAITID | sys::WAITID_NOCANCEL => self.darwin_waitid(cx, a, vcpu, mem),
            sys::ULOCK_WAIT | sys::ULOCK_WAIT2 => self.darwin_ulock_wait(cx, nr, a, vcpu, mem),
            sys::ULOCK_WAKE => {
                // ULF_WAKE_ALL, else one (ULF_WAKE_THREAD's thread: any
                // one); FUTEX_WAKE, private unless the operation is a
                // shared one.
                let n = if a[0] & ULF_WAKE_ALL != 0 {
                    i32::MAX as u64
                } else {
                    1
                };
                let op = 1 | if ulock_shared(a[0]) { 0 } else { 128 };
                let post = Post::UlockWake {
                    no_errno: a[0] & ULF_NO_ERRNO != 0,
                };
                Call::linux(Sysno::Futex, [a[1], op, n, 0, 0, 0], post)
            }
            sys::EXECVE => l(Sysno::Execve, [a[0], a[1], a[2], 0, 0, 0]),
            sys::POSIX_SPAWN => self.darwin_posix_spawn(cx, a, vcpu, mem),
            process::SPAWN_CONTINUE
                if cx.cur.darwin.as_ref().is_some_and(|d| d.spawn.is_some()) =>
            {
                self.darwin_spawn_continue(cx, vcpu, mem)
            }
            sys::BSDTHREAD_REGISTER => self.darwin_bsdthread_register(cx, a, mem),
            sys::BSDTHREAD_CREATE => self.darwin_bsdthread_create(cx, a, vcpu, mem),
            sys::BSDTHREAD_TERMINATE => self.darwin_bsdthread_terminate(cx, a, vcpu, mem),
            sys::WORKQ_OPEN => Call::done(0, Post::Bsd),
            sys::WORKQ_KERNRETURN => self.darwin_workq(cx, a, vcpu, mem),
            // Signals aren't sent to threads that ask not to get them, nixvm
            // keeping no such state: taken.
            sys::DISABLE_THREADSIGNAL => Call::done(0, Post::Bsd),
            sys::LEDGER => self.darwin_ledger(cx, a, mem),
            sys::PROCESS_POLICY => self.darwin_process_policy(cx, a, mem),
            sys::PSYNCH_CVWAIT => self.darwin_cvwait(cx, a, mem),
            sys::PSYNCH_MUTEXWAIT => self.darwin_mutexwait(cx, a, mem),
            sys::PSYNCH_MUTEXDROP => self.darwin_mutexdrop(cx, a, mem),
            sys::PSYNCH_RW_RDLOCK => self.darwin_rw_lock(cx, a, false, mem),
            sys::PSYNCH_RW_WRLOCK => self.darwin_rw_lock(cx, a, true, mem),
            sys::PSYNCH_RW_UNLOCK => self.darwin_rw_unlock(cx, a, mem),
            // The read/write lock calls XNU keeps only as stubs (libpthread
            // makes none of them): what its stubs answer.
            sys::PSYNCH_RW_LONGRDLOCK | sys::PSYNCH_RW_YIELDWRLOCK => Call::fail(Errno::ESRCH),
            sys::PSYNCH_RW_DOWNGRADE | sys::PSYNCH_RW_UPGRADE => Call::done(0, Post::Bsd),
            sys::PSYNCH_RW_UNLOCK2 => Call::fail(Errno::EOPNOTSUPP),
            sys::KQUEUE => self.darwin_kqueue(cx, vcpu, mem),
            sys::KEVENT => {
                let t = self.darwin_timespec(a[5], mem);
                self.darwin_kevent(cx, Layout::Kevent, a, 0, t, vcpu, mem)
            }
            sys::KEVENT64 => {
                let t = self.darwin_timespec(a[6], mem);
                self.darwin_kevent(cx, Layout::Kevent64, a, a[5], t, vcpu, mem)
            }
            sys::KEVENT_QOS => self.darwin_kevent(cx, Layout::Qos, a, a[7], None, vcpu, mem),
            sys::KEVENT_ID => self.darwin_kevent_id(cx, a, vcpu, mem),
            sys::PSYNCH_CVSIGNAL => self.darwin_cvsignal(cx, a, false, mem),
            sys::PSYNCH_CVBROAD => self.darwin_cvsignal(cx, a, true, mem),
            sys::PSYNCH_CVCLRPREPOST => self.darwin_cvclrprepost(cx, a, mem),
            sys::PROC_INFO => self.darwin_proc_info(cx, a, vcpu, mem),
            // task_read_for_pid, task_inspect_for_pid(target, pid, task *):
            // a port to look through (an inspect port, which shows less on
            // XNU, is a read port here). Their result is a kern_return_t.
            sys::TASK_READ_FOR_PID | sys::TASK_INSPECT_FOR_PID => {
                let mut c =
                    self.darwin_task_for_pid(cx, a[1], super::task::Access::Read, a[2], mem);
                c.post = Post::Bsd;
                c
            }
            // __mac_syscall("AMFI", AMFI_SYSCALL_CHECK_DYLD_POLICY_SELF,
            // {input_flags, *output_flags}): what dyld may do for this
            // process. Not code-signing-restricted here: @-paths, DYLD_*
            // path variables, fallback paths, printing, insertion failures,
            // interposing, embedded variables (`AMFI_DYLD_OUTPUT_ALLOW_*`,
            // bits 0-7); none for a program with a __RESTRICT segment or
            // encrypted text (input bits).
            sys::MAC_SYSCALL
                if a[1] == 90 && mem.read_cstr(a[0], 16).is_ok_and(|p| p == b"AMFI") =>
            {
                let (Ok(input), Ok(out)) = (mem.read_u64(a[2]), mem.read_u64(a[2] + 8)) else {
                    return Call::fail(Errno::EFAULT);
                };
                let allow: u64 = if input & 0x3 != 0 { 0 } else { 0xff };
                if mem.write_u64(out, allow).is_err() {
                    return Call::fail(Errno::EFAULT);
                }
                Call::done(0, Post::Bsd)
            }
            // abort_with_payload(namespace, code, payload, size, reason,
            // flags): the reason in the trace (dyld's "Library not loaded"),
            // then SIGABRT, as XNU ends the process.
            sys::ABORT_WITH_PAYLOAD | sys::TERMINATE_WITH_PAYLOAD => {
                let (reason, sig) = if nr == sys::ABORT_WITH_PAYLOAD {
                    (a[4], 6)
                } else {
                    // terminate_with_payload(pid, …): only the caller's own.
                    if abi::pid_to_linux(a[0]) != Some(cx.cur.tgid as u64) {
                        return Call::fail(Errno::EPERM);
                    }
                    (a[5], 9)
                };
                if crate::darwin::trace_enabled()
                    && let Ok(r) = mem.read_cstr(reason, 1024)
                {
                    self.trace_line(format!(
                        "[darwin] pid={} ends: {}",
                        cx.cur.pid,
                        String::from_utf8_lossy(&r)
                    ));
                }
                l(
                    Sysno::Tgkill,
                    [cx.cur.tgid as u64, cx.cur.pid as u64, sig, 0, 0, 0],
                )
            }
            // QoS overrides and the like: taken.
            sys::BSDTHREAD_CTL => Call::done(0, Post::Bsd),
            sys::PTHREAD_KILL => {
                // (thread port, signal): the thread the port names.
                match (
                    abi::signal_to_linux(a[1]),
                    self.darwin_thread_of(cx, a[0] as u32),
                ) {
                    (0, _) if a[1] != 0 => Call::fail(Errno::EINVAL),
                    (_, None) => Call::fail(Errno::ESRCH),
                    (sig, Some(tid)) => l(
                        Sysno::Tgkill,
                        [cx.cur.tgid as u64, tid as u64, sig, 0, 0, 0],
                    ),
                }
            }
            sys::SHARED_REGION_CHECK_NP => self.darwin_shared_region_check(cx, a, vcpu, mem),
            sys::SHARED_REGION_MAP_AND_SLIDE_2_NP => {
                self.darwin_shared_region_map(cx, a, vcpu, mem)
            }
            sys::SYSCTL => self.darwin_sysctl(cx, a, vcpu, mem),
            sys::SYSCTLBYNAME => self.darwin_sysctlbyname(cx, a, vcpu, mem),
            sys::CSOPS | sys::CSOPS_AUDITTOKEN => {
                // CS_OPS_STATUS: valid and ad hoc signed, nothing enforced.
                if a[1] == 0 && a[3] >= 4 {
                    if mem.write(a[2], &0x0000_0003u32.to_le_bytes()).is_err() {
                        return Call::fail(Errno::EFAULT);
                    }
                    return Call::done(0, Post::Bsd);
                }
                Call::fail(Errno::EINVAL)
            }
            sys::GETHOSTUUID => {
                let id = *b"nixvm-darwin-uid";
                if mem.write(a[0], &id).is_err() {
                    return Call::fail(Errno::EFAULT);
                }
                Call::done(0, Post::Bsd)
            }
            // Tracing points; nothing listens.
            sys::KDEBUG_TRACE | sys::KDEBUG_TRACE64 | sys::KDEBUG_TRACE_STRING => {
                Call::done(0, Post::Bsd)
            }
            // The file calls: statfs, attribute lists, extended
            // attributes and the rest of `files`; then the socket calls.
            _ => self
                .darwin_file_call(cx, nr, a, vcpu, mem)
                .or_else(|| self.darwin_socket_call(cx, nr, a, vcpu, mem))
                .unwrap_or_else(|| {
                    self.note_unsupported("Darwin BSD syscall", nr);
                    Call::fail(Errno::ENOSYS)
                }),
        }
    }

    /// `stat` and its kin: the Linux call writes its `struct stat` to the
    /// scratch area, converted for `user` afterwards. `a` are the Linux
    /// call's first four arguments, the buffer (index 2, or 1 for `fstat`)
    /// filled in here.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn darwin_stat(
        &self,
        cx: &mut ServiceCtx,
        sys: Sysno,
        a: [u64; 4],
        user: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let (args, target) = if sys == Sysno::Fstat {
            ([a[0], s, 0, 0, 0, 0], (a[0], 0, 0))
        } else {
            ([a[0], a[1], s, a[3], 0, 0], (a[0], a[1], a[3]))
        };
        let post = Post::Stat {
            user,
            scratch: s,
            target,
        };
        Call::linux(sys, args, post)
    }

    /// `getdirentries64(fd, buf, size, basep)`: Linux's `getdents64` into
    /// the scratch area (no more than Darwin's entries could hold — theirs
    /// are larger), converted afterwards.
    fn darwin_getdirentries(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let fd = int(a[0]);
        let start = self.dispatch(
            cx,
            Sysno::Lseek,
            linux_nr(Sysno::Lseek),
            &[fd, 0, 1, 0, 0, 0],
            vcpu,
            mem,
        );
        if is_err(start) {
            return Call::done(start, Post::Bsd);
        }
        // `/dev` lists the pseudo-terminals too.
        if Self::darwin_is_dev_dir(cx, fd) {
            return self.darwin_dev_dirents(cx, a, start as u64, vcpu, mem);
        }
        let room = a[2].min(super::SCRATCH_LEN - SCRATCH_BIG);
        Call::linux(
            Sysno::Getdents64,
            [fd, s + SCRATCH_BIG, room, 0, 0, 0],
            Post::Dirents {
                fd,
                user: a[1],
                size: a[2],
                scratch: s + SCRATCH_BIG,
                basep: a[3],
                start: start as u64,
            },
        )
    }

    /// `mmap`, Darwin's flags made Linux's. A mapping the kernel places is
    /// placed on a 16 KiB boundary, Darwin's page.
    fn darwin_mmap(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let flags = abi::mmap_flags(a[3]);
        let fd = if a[3] & abi::MAP_ANON != 0 {
            u64::MAX
        } else {
            int(a[4])
        };
        let fixed = flags & 0x10 != 0;
        let mut args = [a[0], a[1], a[2] & 7, flags, fd, a[5]];
        if !fixed && a[1] != 0 {
            match self.darwin_reserve(cx, a[1], vcpu, mem) {
                Ok(at) => {
                    args[0] = at;
                    args[3] |= 0x10; // MAP_FIXED, over the reservation
                }
                Err(e) => return Call::done(e, Post::Bsd),
            }
        }
        Call::linux(Sysno::Mmap, args, Post::Bsd)
    }

    /// Reserve `len` bytes (inaccessible) at a 16 KiB-aligned address the
    /// kernel picks, for a mapping to go over.
    pub(super) fn darwin_reserve(
        &self,
        cx: &mut ServiceCtx,
        len: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<u64, i64> {
        let page = crate::darwin::load::page_size(self.arch);
        self.darwin_reserve_aligned(cx, len, page, vcpu, mem)
    }

    /// [`Kernel::darwin_reserve`] aligned to `align` (a power of two).
    pub(super) fn darwin_reserve_aligned(
        &self,
        cx: &mut ServiceCtx,
        len: u64,
        align: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<u64, i64> {
        let page = crate::vcpu::mem::PAGE_SIZE;
        let len = len.div_ceil(page) * page;
        let total = len.checked_add(align).ok_or(-12i64)?;
        let mmap = linux_nr(Sysno::Mmap);
        let unmap = linux_nr(Sysno::Munmap);
        // PROT_NONE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE.
        let r = self.dispatch(
            cx,
            Sysno::Mmap,
            mmap,
            &[0, total, 0, 0x4022, u64::MAX, 0],
            vcpu,
            mem,
        );
        if is_err(r) {
            return Err(r);
        }
        let base = r as u64;
        let at = base.div_ceil(align) * align;
        if at > base {
            self.dispatch(
                cx,
                Sysno::Munmap,
                unmap,
                &[base, at - base, 0, 0, 0, 0],
                vcpu,
                mem,
            );
        }
        let end = base + total;
        if at + len < end {
            self.dispatch(
                cx,
                Sysno::Munmap,
                unmap,
                &[at + len, end - at - len, 0, 0, 0, 0],
                vcpu,
                mem,
            );
        }
        Ok(at)
    }

    /// `fcntl`: the commands that differ, translated; `F_GETPATH` through
    /// `/proc/self/fd`.
    fn darwin_fcntl(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = int(a[0]);
        let l = |cmd: u64, arg: u64| Call::linux(Sysno::Fcntl, [fd, cmd, arg, 0, 0, 0], Post::Bsd);
        match a[1] {
            // F_DUPFD, F_GETFD, F_SETFD, F_GETOWN, F_SETOWN: as on Linux.
            0..=2 | 5 | 6 => l(a[1], a[2]),
            3 => Call::linux(Sysno::Fcntl, [fd, 3, 0, 0, 0, 0], Post::OpenFlags),
            4 => l(4, abi::open_flags(self.arch, a[2])),
            67 => l(1030, a[2]), // F_DUPFD_CLOEXEC
            // F_GETPATH, F_GETPATH_NOFIRMLINK (there are no firmlinks
            // here): a file's path, a terminal's — not a pipe's or a
            // socket's, which have none.
            50 | 102 => {
                match cx.cur.fds.get(a[0] as i32) {
                    None
                    | Some(
                        crate::kernel::Fd::PipeRead(..)
                        | crate::kernel::Fd::PipeWrite(..)
                        | crate::kernel::Fd::Socket { .. },
                    ) => return Call::fail(Errno::EBADF),
                    Some(_) => {}
                }
                if let Some(named) = Self::darwin_tty_getpath(cx, a[0], a[2], mem) {
                    return named;
                }
                let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
                    return Call::fail(Errno::ENOMEM);
                };
                let path = format!("/proc/self/fd/{}\0", a[0] as i32);
                if mem.write(s, path.as_bytes()).is_err() {
                    return Call::fail(Errno::EFAULT);
                }
                Call::linux(
                    Sysno::Readlinkat,
                    [CWD, s, a[2], MAXPATHLEN - 1, 0, 0],
                    Post::GetPath { user: a[2] },
                )
            }
            // F_FULLFSYNC, F_BARRIERFSYNC.
            51 | 85 => Call::linux(Sysno::Fsync, [fd, 0, 0, 0, 0, 0], Post::Bsd),
            // F_RDADVISE, F_RDAHEAD, F_NOCACHE, F_NODIRECT, F_SETNOSIGPIPE,
            // F_GETNOSIGPIPE, F_CHECK_LV: hints, or nothing to check — but
            // only for an open descriptor.
            // F_ADDSIGS, F_ADDFILESIGS, F_ADDFILESIGS_FOR_DYLD_SIM: a code
            // signature registered — nixvm checks none.
            44 | 45 | 48 | 62 | 73 | 74 | 98 | 59 | 61 | 83 => {
                // On a socket the two SIGPIPE ones are SO_NOSIGPIPE.
                if let (73 | 74, Some(call)) =
                    (a[1], self.darwin_fcntl_nosigpipe(cx, fd, a[1], a[2]))
                {
                    return call;
                }
                Call::linux(Sysno::Fcntl, [fd, 1, 0, 0, 0, 0], Post::Zero)
            }
            97 => {
                // F_ADDFILESIGS_RETURN: also says how far the signature
                // covers the file, in `fs_file_start` (dyld wants all of
                // it): everything.
                if mem.write_u64(a[2], i64::MAX as u64).is_err() {
                    return Call::fail(Errno::EFAULT);
                }
                Call::linux(Sysno::Fcntl, [fd, 1, 0, 0, 0, 0], Post::Zero)
            }
            // The record locks, F_PREALLOCATE, F_PUNCHHOLE.
            cmd => self
                .darwin_fcntl_struct(cx, fd, cmd, a[2], vcpu, mem)
                .unwrap_or_else(|| {
                    self.note_unsupported("Darwin fcntl", cmd);
                    Call::fail(Errno::EINVAL)
                }),
        }
    }

    /// `ioctl`: the terminal and descriptor requests libSystem makes.
    fn darwin_ioctl(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = int(a[0]);
        let l = |req: u64, arg: u64, post| Call::linux(Sysno::Ioctl, [fd, req, arg, 0, 0, 0], post);
        match a[1] {
            abi::TIOCGWINSZ => l(0x5413, a[2], Post::Bsd),
            abi::TIOCSWINSZ => l(0x5414, a[2], Post::Bsd),
            abi::FIONBIO => l(0x5421, a[2], Post::Bsd),
            abi::FIONREAD => l(0x541b, a[2], Post::Bsd),
            abi::FIOCLEX => Call::linux(Sysno::Fcntl, [fd, 2, 1, 0, 0, 0], Post::Bsd),
            abi::FIONCLEX => Call::linux(Sysno::Fcntl, [fd, 2, 0, 0, 0, 0], Post::Bsd),
            req => self
                .darwin_if_ioctl(cx, fd, req, a[2], mem)
                .or_else(|| self.darwin_tty_ioctl(cx, fd, req, a[2], vcpu, mem))
                .unwrap_or_else(|| {
                    self.note_unsupported("Darwin ioctl", req);
                    Call::fail(Errno::ENOTTY)
                }),
        }
    }

    /// `sigprocmask(how, set, oset)`: Darwin's 32-bit sets and `SIG_*`
    /// numbering (1-based) as Linux's.
    fn darwin_sigprocmask(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let set = if a[1] == 0 {
            0
        } else {
            let Ok(d) = mem.read_u32(a[1]) else {
                return Call::fail(Errno::EFAULT);
            };
            if mem.write_u64(s, abi::sigset_to_linux(d)).is_err() {
                return Call::fail(Errno::EFAULT);
            }
            s
        };
        let how = match a[0] {
            1..=3 => a[0] - 1,
            _ if a[1] == 0 => 0,
            _ => return Call::fail(Errno::EINVAL),
        };
        Call::linux(
            Sysno::RtSigprocmask,
            [how, set, s + 8, 8, 0, 0],
            Post::SigMask {
                user: a[2],
                scratch: s + 8,
            },
        )
    }

    /// A `struct timespec *` timeout in nanoseconds (`None`: NULL, wait
    /// forever).
    #[allow(clippy::unused_self)]
    fn darwin_timespec(&self, at: u64, mem: &GuestMemory) -> Option<u64> {
        if at == 0 {
            return None;
        }
        let (s, n) = (
            mem.read_u64(at).unwrap_or(0),
            mem.read_u64(at + 8).unwrap_or(0),
        );
        Some(s.saturating_mul(1_000_000_000).saturating_add(n))
    }

    /// `ulock_wait(op, addr, value, timeout_us)` (and `ulock_wait2`, whose
    /// timeout is in nanoseconds): a private futex wait on the 32-bit value
    /// at `addr`.
    fn darwin_ulock_wait(
        &self,
        cx: &mut ServiceCtx,
        nr: u64,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        if crate::darwin::trace_enabled() {
            // The word as it is, and the thread's own name in its TSD
            // (`_PTHREAD_TSD_SLOT_MACH_THREAD_SELF`), what lock owners are.
            let now = mem.read_u32(a[1]).unwrap_or(0);
            let me = mem.read_u64(vcpu.tls_ro() + 24).unwrap_or(0);
            // The frame-pointer chain's return addresses (their pointer
            // authentication codes stripped).
            let mut frames = Vec::new();
            let mut fp = vcpu.reg(29);
            for _ in 0..12 {
                let (Ok(next), Ok(lr)) = (mem.read_u64(fp), mem.read_u64(fp + 8)) else {
                    break;
                };
                frames.push(format!("{:#x}", lr & 0x0000_00ff_ffff_ffff));
                if next <= fp {
                    break;
                }
                fp = next;
            }
            self.trace_line(format!(
                "[darwin] ulock word {:#x} = {now:#x}, waiting for {:#x}; this thread is {me:#x} \
                 (pc {:#x}, lr {:#x}, then {})",
                a[1],
                a[2],
                vcpu.pc(),
                vcpu.reg(30) & 0x0000_00ff_ffff_ffff,
                frames.join(" ")
            ));
        }
        let (shared, wide) = (ulock_shared(a[0]), ulock_wide(a[0]));
        let post = Post::UlockWait {
            addr: a[1],
            private: !shared,
            no_errno: a[0] & ULF_NO_ERRNO != 0,
        };
        // UL_COMPARE_AND_WAIT64 and its kin compare 64 bits, which futexes
        // don't: the high word is compared here, the wait is on the low
        // one (little-endian: at the address).
        if wide
            && mem
                .read_u32(a[1] + 4)
                .is_ok_and(|hi| u64::from(hi) != a[2] >> 32)
        {
            return Call::done(-11, post);
        }
        let ns = if nr == sys::ULOCK_WAIT2 {
            a[3]
        } else {
            a[3].saturating_mul(1000)
        };
        let timeout = if ns == 0 {
            0
        } else {
            let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
                return Call::fail(Errno::ENOMEM);
            };
            let ts = [ns / 1_000_000_000, ns % 1_000_000_000];
            if mem.write_u64(s, ts[0]).is_err() || mem.write_u64(s + 8, ts[1]).is_err() {
                return Call::fail(Errno::EFAULT);
            }
            s
        };
        // FUTEX_WAIT (| FUTEX_PRIVATE_FLAG).
        let op = if shared { 0 } else { 128 };
        Call::linux(
            Sysno::Futex,
            [a[1], op, a[2] & 0xffff_ffff, timeout, 0, 0],
            post,
        )
    }
}
