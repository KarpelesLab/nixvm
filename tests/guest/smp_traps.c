// Many threads of one process trapping into the kernel at once, as they do
// on several CPUs: each touches fresh pages (a page fault apiece), makes
// system calls (`syscall`, and on x86-64 `int $0x80` too) and takes signals
// the main thread sends it, checking that everything it sees is its own.
//
// A thread's trap leaves a frame on a kernel stack that the host reads back;
// on KVM, threads of one process once shared that stack, so two trapping at
// once overwrote one another's frame (the thread went on at its sibling's
// instruction, on its sibling's stack, or the guest deadlocked). Prints
// `ready` once every thread has made a round and waits for the others
// (tests/snapshot.rs takes a snapshot there and restores it on several
// CPUs), lets them all go a moment later, then prints PASS, or what went
// wrong.
//
// Usage: smp_traps [rounds per thread]
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define THREADS 8
#define PAGES 16
#define PAGE 4096

static int rounds = 400;
static pid_t pid;
static pid_t tids[THREADS];
static atomic_int progress[THREADS];
static atomic_int done[THREADS];
static atomic_long bad_tid, bad_pid, bad_int80, bad_page, bad_signal, signals;
static __thread pid_t my_tid;

static pid_t gettid_raw(void) { return (pid_t)syscall(SYS_gettid); }

#ifdef __x86_64__
// The i386 `getpid` (20) through `int $0x80`, which a 64-bit task may make.
static long int80_getpid(void) {
    long r;
    __asm__ volatile("int $0x80" : "=a"(r) : "a"(20L) : "memory", "r8", "r9", "r10", "r11");
    return r;
}
#endif

static void on_usr1(int s) {
    (void)s;
    if (gettid_raw() != my_tid)
        atomic_fetch_add(&bad_signal, 1);
    // A fault from the handler too, on its signal frame's stack.
    volatile char buf[2 * PAGE];
    buf[0] = 1;
    buf[PAGE] = 2;
    if (buf[0] + buf[PAGE] != 3)
        atomic_fetch_add(&bad_signal, 1);
    atomic_fetch_add(&signals, 1);
}

static unsigned long tag(long t, long r, long k) { return (unsigned long)t << 28 | r << 8 | k; }

static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t c = PTHREAD_COND_INITIALIZER;
static int waiting, go;

static void *worker(void *arg) {
    long t = (long)arg;
    my_tid = gettid_raw();
    tids[t] = my_tid;
    for (long r = 0; r < rounds; r++) {
        if (r == 1) {
            // One round done: wait for the others, and for the go.
            pthread_mutex_lock(&m);
            waiting++;
            pthread_cond_broadcast(&c);
            while (!go)
                pthread_cond_wait(&c, &m);
            pthread_mutex_unlock(&m);
        }
        char *p = mmap(0, PAGES * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            atomic_fetch_add(&bad_page, 1);
            break;
        }
        for (long k = 0; k < PAGES; k++) {
            unsigned long *w = (unsigned long *)(p + k * PAGE);
            w[0] = tag(t, r, k);
            w[PAGE / 8 - 1] = ~tag(t, r, k);
        }
        if (gettid_raw() != my_tid)
            atomic_fetch_add(&bad_tid, 1);
        if (syscall(SYS_getpid) != pid)
            atomic_fetch_add(&bad_pid, 1);
#ifdef __x86_64__
        if (int80_getpid() != pid)
            atomic_fetch_add(&bad_int80, 1);
#endif
        for (long k = 0; k < PAGES; k++) {
            unsigned long *w = (unsigned long *)(p + k * PAGE);
            if (w[0] != tag(t, r, k) || w[PAGE / 8 - 1] != ~tag(t, r, k))
                atomic_fetch_add(&bad_page, 1);
        }
        munmap(p, PAGES * PAGE);
        atomic_store(&progress[t], (int)r + 1);
    }
    pthread_mutex_lock(&m);
    atomic_store(&done[t], 1);
    pthread_cond_broadcast(&c);
    pthread_mutex_unlock(&m);
    return 0;
}

int main(int argc, char **argv) {
    setvbuf(stdout, 0, _IONBF, 0);
    if (argc > 1)
        rounds = atoi(argv[1]);
    pid = getpid();
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_usr1;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGUSR1, &sa, 0);

    pthread_t th[THREADS];
    for (long t = 0; t < THREADS; t++)
        if (pthread_create(&th[t], 0, worker, (void *)t) != 0) {
            printf("FAIL: pthread_create\n");
            return 1;
        }
    // Every thread has made a round (or finished, on a one-round run) and
    // waits: `ready` (a snapshot may be taken now), and off they all go.
    pthread_mutex_lock(&m);
    for (;;) {
        int finished = 0;
        for (int t = 0; t < THREADS; t++)
            finished += atomic_load(&done[t]);
        if (waiting + finished == THREADS)
            break;
        pthread_cond_wait(&c, &m);
    }
    pthread_mutex_unlock(&m);
    printf("ready\n");
    struct timespec pause = {0, 100 * 1000 * 1000};
    nanosleep(&pause, 0);
    pthread_mutex_lock(&m);
    go = 1;
    pthread_cond_broadcast(&c);
    pthread_mutex_unlock(&m);

    // Signals at the threads while they work.
    for (int n = 0;; n++) {
        int left = 0;
        for (int t = 0; t < THREADS; t++)
            if (!atomic_load(&done[t])) {
                left++;
                syscall(SYS_tgkill, pid, tids[t], SIGUSR1);
            }
        if (!left)
            break;
        struct timespec ts = {0, 200 * 1000};
        nanosleep(&ts, 0);
    }
    for (int t = 0; t < THREADS; t++)
        pthread_join(th[t], 0);

    int ok = 1;
#define CHECK(c)                                                                                   \
    if (atomic_load(&c)) {                                                                         \
        printf("FAIL: %s %ld\n", #c, (long)atomic_load(&c));                                       \
        ok = 0;                                                                                    \
    }
    CHECK(bad_tid);
    CHECK(bad_pid);
    CHECK(bad_int80);
    CHECK(bad_page);
    CHECK(bad_signal);
    for (int t = 0; t < THREADS; t++)
        if (atomic_load(&progress[t]) != rounds) {
            printf("FAIL: thread %d did %d rounds of %d\n", t, atomic_load(&progress[t]), rounds);
            ok = 0;
        }
    if (ok)
        printf("PASS\n");
    return !ok;
}
