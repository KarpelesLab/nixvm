// A process that ends badly in a chosen way, with threads beside the one
// that does, for the snapshots of process failures and the core dumps made
// from them (tests/snapshot_cli.rs):
//
//   crash segv | abort | term | exit N    end this process that way: from a
//                                         thread four calls deep, two more
//                                         threads asleep beside it (`exit`
//                                         and `term` from the main thread)
//   crash child MODE [N]                  fork a child that does, say how it
//                                         ended, exit 0
//   crash script                          twenty children that exit 1, then
//                                         one killed by SIGTERM, one that
//                                         aborts, one that segfaults; exit 0
//
// What a debugger finds in a core of it: `marker` (a global set at run
// time), `note` on the heap, the local `depth` in each `middle` frame, a
// known pattern in a vector register of the faulting thread, and the call
// chain `crash_here` < `middle` < `middle` < `outer`.
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

volatile uint64_t marker;
char *volatile note;

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cond = PTHREAD_COND_INITIALIZER;
static volatile int asleep;

static void *waiter(void *arg) {
    (void)arg;
    pthread_mutex_lock(&lock);
    __sync_fetch_and_add(&asleep, 1);
    for (;;)
        pthread_cond_wait(&cond, &lock);
    return 0;
}

static void *sleeper(void *arg) {
    (void)arg;
    __sync_fetch_and_add(&asleep, 1);
    for (;;) {
        struct timespec ts = {3600, 0};
        nanosleep(&ts, 0);
    }
    return 0;
}

__attribute__((noinline)) int crash_here(volatile int *where, const char *mode) {
    if (!strcmp(mode, "abort"))
        abort();
    // A pattern a debugger reads back from the floating-point state.
#if defined(__x86_64__) || defined(__i386__)
    static const uint64_t pattern[2] = {0x4142434445464748ULL, 0x5152535455565758ULL};
    __asm__ volatile("movdqu %0, %%xmm7" : : "m"(pattern) : "xmm7");
#elif defined(__aarch64__)
    __asm__ volatile("fmov d7, %0" : : "r"(0x4142434445464748ULL) : "v7");
#elif defined(__arm__)
    static const uint64_t pattern = 0x4142434445464748ULL;
    __asm__ volatile("vldr d7, [%0]" : : "r"(&pattern) : "d7");
#endif
    *where = 42;
    return *where;
}

__attribute__((noinline)) int middle(int depth, const char *mode) {
    volatile int local = depth * 1000 + 7;
    int r;
    if (depth > 1)
        r = middle(depth - 1, mode);
    else
        r = crash_here((volatile int *)0x1234, mode);
    return r + local;
}

__attribute__((noinline)) void *outer(void *arg) {
    // The others are in their waits by now, or about to be.
    while (asleep < 2)
        usleep(1000);
    usleep(50 * 1000);
    return (void *)(intptr_t)middle(2, arg);
}

// End this process the way `mode` says.
static int fail(const char *mode, int code) {
    pthread_t t[3];
    marker = 0x5eed0123456789abULL;
    note = strdup("a note on the heap");
    pthread_create(&t[0], 0, waiter, 0);
    pthread_create(&t[1], 0, sleeper, 0);
    if (!strcmp(mode, "exit")) {
        while (asleep < 2)
            usleep(1000);
        exit(code);
    }
    if (!strcmp(mode, "term")) {
        while (asleep < 2)
            usleep(1000);
        kill(getpid(), SIGTERM);
        pause();
    }
    pthread_create(&t[2], 0, outer, (void *)mode);
    pthread_join(t[2], 0);
    return 99;
}

// A child that does, and how it ended.
static void child(const char *mode, int code) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0)
        _exit(fail(mode, code));
    int st = 0;
    waitpid(pid, &st, 0);
    if (WIFSIGNALED(st))
        printf("%s: signal %d\n", mode, WTERMSIG(st));
    else
        printf("%s: exit %d\n", mode, WEXITSTATUS(st));
    fflush(stdout);
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "segv";
    if (!strcmp(mode, "child")) {
        child(argc > 2 ? argv[2] : "segv", argc > 3 ? atoi(argv[3]) : 3);
        return 0;
    }
    if (!strcmp(mode, "script")) {
        // What a build's commands do all day.
        for (int i = 0; i < 20; i++) {
            pid_t pid = fork();
            if (pid == 0)
                _exit(1);
            waitpid(pid, 0, 0);
        }
        child("term", 0);
        child("abort", 0);
        child("segv", 0);
        return 0;
    }
    return fail(mode, argc > 2 ? atoi(argv[2]) : 3);
}
