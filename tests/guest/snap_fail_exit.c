// Processes that end by `exit_group` with a status other than 0, at moments
// that were awkward for a kernel holding the call for a snapshot
// (tests/snapshot_cli.rs). The parent says how each child ended:
//
//   first: exit 3      the call is the first the kernel sees of the child in
//                      a while (it was computing), every other task asleep
//   pending: exit 3    a signal the child handles is pending as it makes the
//                      call: the call must not come back to it
//
// A child whose `exit_group` returned would exit 7. The same on Linux.
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static volatile int go, handled;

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
    volatile int *flag = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (flag == MAP_FAILED)
        return 1;

    pid_t child = fork();
    if (child == 0) {
        // No call until the parent, back from its sleep, says so and waits.
        while (!*flag)
            ;
        syscall(SYS_exit_group, 3);
        syscall(SYS_exit_group, 7);
    }
    struct timespec ts = {0, 30 * 1000 * 1000};
    nanosleep(&ts, 0);
    *flag = 1;
    report("first", child);

    child = fork();
    if (child == 0) {
        static pid_t me;
        pthread_t t;
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_handler = on_usr1;
        sigaction(SIGUSR1, &sa, 0);
        me = syscall(SYS_gettid);
        pthread_create(&t, 0, signaller, &me);
        while (!go)
            ;
        syscall(SYS_exit_group, 3);
        syscall(SYS_exit_group, 7);
    }
    report("pending", child);
    return 0;
}
