// New processes on nixvm's Darwin personality (docs/darwin.md, round 4):
// fork, posix_spawn with file actions and attributes, waitid, process
// groups; one line per check, built with the Mac's own clang and run
// against the host's macOS root.
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/event.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

// Read all of `fd` into `buf`.
static int slurp(int fd, char *buf, int cap) {
    int n = 0, r;
    while (n < cap - 1 && (r = (int)read(fd, buf + n, cap - 1 - n)) > 0) n += r;
    buf[n] = 0;
    return n;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "child") == 0) {
        // Spawned: report what it inherited.
        printf("spawned pgrp_own=%d ppid_ok=%d fd5=%d\n", getpgrp() == getpid(),
               getppid() > 1, fcntl(5, F_GETFD) != -1);
        return 4;
    }
    if (argc > 1 && strcmp(argv[1], "ids") == 0) {
        // Spawned with flags: its session, its IDs, its nice value.
        printf("spawned session_own=%d euid_real=%d egid_real=%d nice=%d\n", getsid(0) == getpid(),
               geteuid() == getuid(), getegid() == getgid(), getpriority(PRIO_PROCESS, 0));
        return 6;
    }

    // fork: the child sees 0 and its parent; the parent its child.
    int p[2];
    pipe(p);
    pid_t parent = getpid();
    pid_t pid = fork();
    if (pid == 0) {
        close(p[0]);
        char msg[64];
        int n = snprintf(msg, sizeof msg, "ppid_ok=%d pid_new=%d", getppid() == parent,
                         getpid() != parent);
        write(p[1], msg, n);
        _exit(3);
    }
    close(p[1]);
    char buf[256];
    slurp(p[0], buf, sizeof buf);
    close(p[0]);
    int st = 0;
    printf("fork %s wait=%d code=%d\n", buf, waitpid(pid, &st, 0) == pid, WEXITSTATUS(st));

    // posix_spawn: stdout into a pipe (dup2), a file opened at 5, a close.
    pipe(p);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, p[1], 1);
    posix_spawn_file_actions_addclose(&fa, p[0]);
    posix_spawn_file_actions_addopen(&fa, 5, "/dev/null", O_RDONLY, 0);
    posix_spawnattr_t at;
    posix_spawnattr_init(&at);
    posix_spawnattr_setflags(&at, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&at, 0);
    char *cargv[] = {argv[0], "child", NULL};
    int r = posix_spawn(&pid, argv[0], &fa, &at, cargv, environ);
    close(p[1]);
    slurp(p[0], buf, sizeof buf);
    close(p[0]);
    waitpid(pid, &st, 0);
    printf("spawn r=%d code=%d out=%s", r, WEXITSTATUS(st), buf);

    // A session of its own (SETSID), and its effective IDs the real ones
    // (RESETIDS: the parent's effective IDs are another user's for the
    // spawn, where it may take them); the nice value is inherited.
    pipe(p);
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, p[1], 1);
    posix_spawn_file_actions_addclose(&fa, p[0]);
    posix_spawnattr_init(&at);
    posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSID | POSIX_SPAWN_RESETIDS);
    char *iargv[] = {argv[0], "ids", NULL};
    int nice_set = setpriority(PRIO_PROCESS, 0, 7) == 0;
    int other = getuid() == 0 && setegid(20) == 0 && seteuid(501) == 0;
    r = posix_spawn(&pid, argv[0], &fa, &at, iargv, environ);
    if (other)
        other = seteuid(0) == 0 && setegid(0) == 0;
    close(p[1]);
    slurp(p[0], buf, sizeof buf);
    close(p[0]);
    waitpid(pid, &st, 0);
    printf("spawn_ids r=%d code=%d nice_set=%d root=%d %s", r, WEXITSTATUS(st), nice_set,
           getuid() != 0 || other, buf);

    // Priorities: the nice value as it is, below zero only for who may;
    // a process group's; the background state of a thread and a process.
    errno = 0;
    int nice_now = getpriority(PRIO_PROCESS, 0);
    int nice_pid = getpriority(PRIO_PROCESS, getpid());
    // (A group's is the lowest of its processes'.)
    int nice_group = getpriority(PRIO_PGRP, 0) <= nice_now;
    int lowered = setpriority(PRIO_PROCESS, 0, 0) == 0 || errno == EACCES;
    int nobody = getpriority(PRIO_PROCESS, 99999) == -1 && errno == ESRCH;
    errno = 0;
    int negative = getpriority(PRIO_PROCESS, -1) == -1 && errno == EINVAL;
    errno = 0;
    int other_thread = setpriority(PRIO_DARWIN_THREAD, 5, 0) == -1 && errno == EINVAL;
    int bg = getpriority(PRIO_DARWIN_THREAD, 0) == 0 &&
             setpriority(PRIO_DARWIN_THREAD, 0, PRIO_DARWIN_BG) == 0 &&
             getpriority(PRIO_DARWIN_THREAD, 0) == 1 &&
             setpriority(PRIO_DARWIN_THREAD, 0, 7) == 0 &&
             getpriority(PRIO_DARWIN_THREAD, 0) == 0;
    int bg_process = setpriority(PRIO_DARWIN_PROCESS, 0, PRIO_DARWIN_BG) == 0 &&
                     getpriority(PRIO_DARWIN_PROCESS, 0) == 1 &&
                     setpriority(PRIO_DARWIN_PROCESS, 0, 0) == 0 &&
                     getpriority(PRIO_DARWIN_PROCESS, 0) == 0;
    errno = 0;
    int launchd = getpriority(PRIO_DARWIN_PROCESS, 1) == -1 && errno == EPERM;
    errno = 0;
    int no_process = getpriority(PRIO_DARWIN_PROCESS, 99999) == -1 && errno == ESRCH;
    printf("priority now=%d pid=%d group=%d lowered=%d nobody=%d negative=%d other_thread=%d "
           "bg=%d bg_process=%d launchd=%d no_process=%d\n",
           nice_now, nice_pid, nice_group, lowered, nobody, negative, other_thread, bg, bg_process,
           launchd, no_process);

    // posix_spawnp through PATH, its output in a pipe.
    pipe(p);
    posix_spawn_file_actions_t fb;
    posix_spawn_file_actions_init(&fb);
    posix_spawn_file_actions_adddup2(&fb, p[1], 1);
    char *eargv[] = {"echo", "via", "path", NULL};
    r = posix_spawnp(&pid, "echo", &fb, NULL, eargv, environ);
    close(p[1]);
    slurp(p[0], buf, sizeof buf);
    close(p[0]);
    waitpid(pid, &st, 0);
    printf("spawnp r=%d out=%s", r, buf);

    // A spawn that can't exec: the error, and no child left.
    pid = 0;
    r = posix_spawn(&pid, "/nonexistent/prog", NULL, NULL, cargv, environ);
    printf("spawn_enoent=%d nochild=%d\n", r == ENOENT, waitpid(-1, &st, WNOHANG) == -1);

    // CLOEXEC_DEFAULT: only what the actions name stays open.
    int keep = open("/dev/null", O_RDONLY);
    posix_spawnattr_t ac;
    posix_spawnattr_init(&ac);
    posix_spawnattr_setflags(&ac, POSIX_SPAWN_CLOEXEC_DEFAULT);
    posix_spawn_file_actions_t fc;
    posix_spawn_file_actions_init(&fc);
    posix_spawn_file_actions_addinherit_np(&fc, 1);
    posix_spawn_file_actions_addinherit_np(&fc, 2);
    char cmd[64];
    snprintf(cmd, sizeof cmd, "test -e /dev/fd/%d && echo open || echo closed", keep);
    char *sargv[] = {"/bin/sh", "-c", cmd, NULL};
    r = posix_spawn(&pid, "/bin/sh", &fc, &ac, sargv, environ);
    waitpid(pid, &st, 0);
    fflush(stdout);
    printf("cloexec_default r=%d\n", r);

    // waitid with siginfo.
    pid = fork();
    if (pid == 0) _exit(9);
    siginfo_t si;
    memset(&si, 0, sizeof si);
    r = waitid(P_PID, pid, &si, WEXITED);
    printf("waitid r=%d pid_ok=%d code=%d status=%d\n", r, si.si_pid == pid,
           si.si_code == CLD_EXITED, si.si_status);

    // A process group of its own, signalled as a group.
    pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        pause();
        _exit(0);
    }
    setpgid(pid, pid);
    usleep(20000);
    kill(-pid, SIGTERM);
    waitpid(pid, &st, 0);
    printf("pgrp_kill signaled=%d sig=%d getpgid_ok=%d\n", WIFSIGNALED(st), WTERMSIG(st),
           getpgid(0) == getpgrp());

    // kqueue: a child's exit (EVFILT_PROC) and signals sent (EVFILT_SIGNAL).
    int kq = kqueue();
    pid = fork();
    if (pid == 0) {
        usleep(30000);
        _exit(5);
    }
    struct kevent kev[2];
    EV_SET(&kev[0], pid, EVFILT_PROC, EV_ADD, NOTE_EXIT | NOTE_EXITSTATUS, 0, NULL);
    signal(SIGUSR1, SIG_IGN);
    EV_SET(&kev[1], SIGUSR1, EVFILT_SIGNAL, EV_ADD, 0, 0, NULL);
    kevent(kq, kev, 2, NULL, 0, NULL);
    kill(getpid(), SIGUSR1);
    kill(getpid(), SIGUSR1);
    int seen_proc = 0, seen_sig = 0, status = -1;
    long count = 0;
    struct timespec ts = {2, 0};
    while (!(seen_proc && seen_sig)) {
        struct kevent out;
        if (kevent(kq, NULL, 0, &out, 1, &ts) <= 0) break;
        if (out.filter == EVFILT_PROC) {
            seen_proc = (out.fflags & NOTE_EXIT) != 0;
            status = (int)out.data;
        } else if (out.filter == EVFILT_SIGNAL) {
            seen_sig = 1;
            count = out.data;
        }
    }
    waitpid(pid, &st, 0);
    printf("kq proc=%d code=%d signal=%d count=%ld\n", seen_proc, WEXITSTATUS(status), seen_sig,
           count);

    // The same through libdispatch's sources (the workqueue kqueue).
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block int dsig = 0, dproc = 0;
    dispatch_queue_t q = dispatch_queue_create("procs", NULL);
    dispatch_source_t ss = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, SIGUSR2, 0, q);
    signal(SIGUSR2, SIG_IGN);
    dispatch_source_set_event_handler(ss, ^{
      dsig += (int)dispatch_source_get_data(ss);
      dispatch_semaphore_signal(done);
    });
    dispatch_resume(ss);
    pid = fork();
    if (pid == 0) {
        usleep(30000);
        _exit(6);
    }
    dispatch_source_t ps = dispatch_source_create(DISPATCH_SOURCE_TYPE_PROC, pid, DISPATCH_PROC_EXIT, q);
    dispatch_source_set_event_handler(ps, ^{
      dproc = 1;
      dispatch_semaphore_signal(done);
    });
    dispatch_resume(ps);
    usleep(10000);
    kill(getpid(), SIGUSR2);
    long t1 = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC));
    long t2 = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC));
    waitpid(pid, &st, 0);
    printf("dispatch signal=%d proc=%d timeouts=%d\n", dsig, dproc, (t1 != 0) + (t2 != 0));

    printf("done\n");
    return 0;
}
