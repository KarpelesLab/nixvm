// Processes killed by their own seccomp filter (tests/snapshot_cli.rs).
// Each child installs a filter that answers `getppid` with a kill, and
// calls it; the parent says how each ended:
//
//   process: signal 31    SECCOMP_RET_KILL_PROCESS
//   thread: signal 31     SECCOMP_RET_KILL_THREAD in a process's only thread
//                         (Linux ends the process, with a core dump)
//   threads: signal 31    KILL_PROCESS from a second thread
//   pending: signal 31    KILL_PROCESS with a handled signal pending as the
//                         call is made: the call must not come back
//   sibling: exit 0       KILL_THREAD in a second thread: that thread alone
//                         ends, the process goes on
//
// A child whose forbidden call returned would exit 7. The same on Linux.
#include <errno.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <pthread.h>
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef SECCOMP_RET_KILL_PROCESS
#define SECCOMP_RET_KILL_PROCESS 0x80000000U
#endif
#ifndef SECCOMP_RET_KILL_THREAD
#define SECCOMP_RET_KILL_THREAD 0x00000000U
#endif

static int filter(unsigned action) {
    struct sock_filter prog[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_getppid, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, action),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog fprog = {sizeof prog / sizeof prog[0], prog};
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
        return -1;
    return syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &fprog);
}

static volatile int started, go, handled;

static void *forbidden(void *arg) {
    (void)arg;
    started = 1;
    syscall(SYS_getppid);
    return 0;
}

static void on_usr1(int sig) {
    (void)sig;
    handled = 1;
}

// Sends the main thread a signal, then lets it make its call.
static void *signaller(void *arg) {
    syscall(SYS_tgkill, getpid(), *(pid_t *)arg, SIGUSR1);
    go = 1;
    for (;;)
        pause();
    return 0;
}

static void report(const char *what, pid_t child) {
    int st = 0;
    waitpid(child, &st, 0);
    if (WIFSIGNALED(st))
        printf("%s: signal %d\n", what, WTERMSIG(st));
    else
        printf("%s: exit %d\n", what, WEXITSTATUS(st));
    fflush(stdout);
}

int main(void) {
    pthread_t t;
    pid_t child = fork();
    if (child == 0) {
        if (filter(SECCOMP_RET_KILL_PROCESS))
            _exit(20);
        syscall(SYS_getppid);
        _exit(7);
    }
    report("process", child);

    child = fork();
    if (child == 0) {
        if (filter(SECCOMP_RET_KILL_THREAD))
            _exit(20);
        syscall(SYS_getppid);
        _exit(7);
    }
    report("thread", child);

    child = fork();
    if (child == 0) {
        if (filter(SECCOMP_RET_KILL_PROCESS))
            _exit(20);
        pthread_create(&t, 0, forbidden, 0);
        for (;;)
            pause();
    }
    report("threads", child);

    child = fork();
    if (child == 0) {
        static pid_t me;
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_handler = on_usr1;
        sigaction(SIGUSR1, &sa, 0);
        if (filter(SECCOMP_RET_KILL_PROCESS))
            _exit(20);
        me = syscall(SYS_gettid);
        pthread_create(&t, 0, signaller, &me);
        // In user mode until the signal is on its way: the call below may
        // be the first time the kernel sees this thread since.
        while (!go)
            ;
        syscall(SYS_getppid);
        _exit(7);
    }
    report("pending", child);

    child = fork();
    if (child == 0) {
        if (filter(SECCOMP_RET_KILL_THREAD))
            _exit(20);
        pthread_create(&t, 0, forbidden, 0);
        while (!started)
            sched_yield();
        struct timespec ts = {0, 50 * 1000 * 1000};
        nanosleep(&ts, 0);
        _exit(0);
    }
    report("sibling", child);
    return 0;
}
