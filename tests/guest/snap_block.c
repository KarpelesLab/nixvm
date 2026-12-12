// Blocking system calls across quiesces (tests/snapshot.rs): threads blocked
// in read, a futex (condition variable), nanosleep, poll, a read restarted by
// an SA_RESTART handler, and a nanosleep cut short by a handler without it.
// The test stops the machine for snapshots over and over while this runs;
// each call must behave as Linux's does with no snapshot at all.
#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int pa[2], pb[2], pc[2];
static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t c = PTHREAD_COND_INITIALIZER;
static int go = 0;
static volatile int usr1, usr2;
static pid_t tid_restart, tid_eintr;
static char out[6][96];

static long ms_since(struct timespec *t0) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0->tv_sec) * 1000 + (t1.tv_nsec - t0->tv_nsec) / 1000000;
}

static void on_usr1(int s) { (void)s; usr1++; }
static void on_usr2(int s) { (void)s; usr2++; }

static void *t_read(void *a) {
    (void)a;
    char b[16] = {0};
    ssize_t n = read(pa[0], b, sizeof b - 1);
    snprintf(out[0], sizeof out[0], "read: n=%zd %s", n, b);
    return 0;
}

static void *t_cond(void *a) {
    (void)a;
    pthread_mutex_lock(&m);
    while (!go)
        pthread_cond_wait(&c, &m);
    pthread_mutex_unlock(&m);
    snprintf(out[1], sizeof out[1], "cond: woken");
    return 0;
}

static void *t_sleep(void *a) {
    (void)a;
    struct timespec t0, req = {0, 500 * 1000 * 1000};
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int r = nanosleep(&req, 0);
    snprintf(out[2], sizeof out[2], "sleep: r=%d enough=%d", r, ms_since(&t0) >= 500);
    return 0;
}

static void *t_poll(void *a) {
    (void)a;
    struct pollfd p = {pb[0], POLLIN, 0};
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int r = poll(&p, 1, 3000);
    snprintf(out[3], sizeof out[3], "poll: r=%d revents=%d early=%d", r, p.revents,
             ms_since(&t0) < 2500);
    return 0;
}

static void *t_restart(void *a) {
    (void)a;
    tid_restart = syscall(SYS_gettid);
    char b[16] = {0};
    ssize_t n = read(pc[0], b, sizeof b - 1);
    snprintf(out[4], sizeof out[4], "restart: n=%zd %s handled=%d", n, b, usr1);
    return 0;
}

static void *t_eintr(void *a) {
    (void)a;
    tid_eintr = syscall(SYS_gettid);
    struct timespec req = {2, 0}, rem = {0, 0};
    int r = nanosleep(&req, &rem);
    int e = errno;
    long left = rem.tv_sec * 1000 + rem.tv_nsec / 1000000;
    snprintf(out[5], sizeof out[5], "eintr: r=%d %s rem_ok=%d handled=%d", r,
             e == EINTR ? "EINTR" : strerror(e), left > 1000 && left < 1950, usr2);
    return 0;
}

static void sleep_ms(long ms) {
    struct timespec t = {ms / 1000, (ms % 1000) * 1000000};
    while (nanosleep(&t, &t) != 0)
        ;
}

int main(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_usr1;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGUSR1, &sa, 0);
    sa.sa_handler = on_usr2;
    sa.sa_flags = 0;
    sigaction(SIGUSR2, &sa, 0);
    if (pipe(pa) || pipe(pb) || pipe(pc))
        return 90;
    void *(*fns[6])(void *) = {t_read, t_cond, t_sleep, t_poll, t_restart, t_eintr};
    pthread_t t[6];
    for (int i = 0; i < 6; i++)
        pthread_create(&t[i], 0, fns[i], 0);
    sleep_ms(50);
    printf("ready\n");
    fflush(stdout);
    pid_t pid = getpid();
    sleep_ms(100);
    syscall(SYS_tgkill, pid, tid_restart, SIGUSR1);
    sleep_ms(50);
    syscall(SYS_tgkill, pid, tid_eintr, SIGUSR2);
    sleep_ms(100);
    write(pa[1], "data", 4);
    pthread_mutex_lock(&m);
    go = 1;
    pthread_cond_broadcast(&c);
    pthread_mutex_unlock(&m);
    write(pb[1], "x", 1);
    sleep_ms(50);
    write(pc[1], "later", 5);
    for (int i = 0; i < 6; i++)
        pthread_join(t[i], 0);
    for (int i = 0; i < 6; i++)
        printf("%s\n", out[i]);
    return 0;
}
