// The guest's clocks across a snapshot (tests/snapshot.rs). The test stops
// the machine right after `ready`, keeps it stopped a while (or carries it
// to another process), and restores it: CLOCK_MONOTONIC must carry on from
// where it stopped — never backwards, and without the stopped time — so an
// absolute CLOCK_MONOTONIC deadline is met on time by the guest's clock,
// interval timers fire as they would have, the vDSO and the system call
// agree, and /proc/uptime, sysinfo and the CPU-time clocks follow along.
// Every line it prints is the same with or without a snapshot.
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static long long ns(clockid_t c) {
    struct timespec t;
    clock_gettime(c, &t); // the vDSO where there is one
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

static long long ns_sys(clockid_t c) {
    struct timespec t;
    syscall(SYS_clock_gettime, c, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

static volatile int alarms;
static void on_alrm(int s) { (void)s; alarms++; }

static char out[2][128];

// An absolute CLOCK_MONOTONIC deadline, 600 ms on.
static void *t_abs(void *a) {
    (void)a;
    long long dl = ns(CLOCK_MONOTONIC) + 600000000LL;
    struct timespec t = {dl / 1000000000LL, dl % 1000000000LL};
    int r;
    while ((r = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, 0)) == EINTR)
        ;
    long long now = ns(CLOCK_MONOTONIC);
    // On time by the guest's own clock: not early, and not late by the time
    // the machine spent stopped.
    snprintf(out[0], sizeof out[0], "abs: r=%d met=%d prompt=%d", r, now >= dl,
             now - dl < 1500000000LL);
    return 0;
}

// A relative sleep that straddles the snapshot.
static void *t_rel(void *a) {
    (void)a;
    long long t0 = ns(CLOCK_MONOTONIC);
    struct timespec req = {0, 600 * 1000 * 1000};
    int r = nanosleep(&req, 0);
    long long d = ns(CLOCK_MONOTONIC) - t0;
    snprintf(out[1], sizeof out[1], "rel: r=%d enough=%d prompt=%d", r, d >= 600000000LL,
             d < 2100000000LL);
    return 0;
}

static double proc_uptime(void) {
    FILE *f = fopen("/proc/uptime", "r");
    double up = -1, idle;
    if (f) {
        if (fscanf(f, "%lf %lf", &up, &idle) != 2)
            up = -1;
        fclose(f);
    }
    return up;
}

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    signal(SIGALRM, on_alrm);
    long long cpu0 = ns(CLOCK_PROCESS_CPUTIME_ID);
    long long th0 = ns(CLOCK_THREAD_CPUTIME_ID);
    // Burn a little CPU, so the CPU clocks have something to carry.
    volatile unsigned x = 0;
    for (unsigned i = 0; i < 2000000; i++)
        x += i;
    long long cpu1 = ns(CLOCK_PROCESS_CPUTIME_ID);
    struct itimerval it = {{0, 0}, {0, 250 * 1000}};
    setitimer(ITIMER_REAL, &it, 0);
    pthread_t a, b;
    pthread_create(&a, 0, t_abs, 0);
    pthread_create(&b, 0, t_rel, 0);
    usleep(20 * 1000); // both asleep
    long long before = ns(CLOCK_MONOTONIC);
    printf("ready\n");
    // The snapshot is taken about here.

    // Monotonic, vDSO against system call, over half a second.
    long long last = before, closest = 1000000000LL;
    int backwards = 0;
    while (last - before < 500000000LL) {
        long long v = ns(CLOCK_MONOTONIC);
        long long s = ns_sys(CLOCK_MONOTONIC);
        long long v2 = ns(CLOCK_MONOTONIC);
        // (The vDSO's TSC scaling and the host's clock may differ by a hair.)
        if (v < last || s < v - 5000000LL || v2 < s - 5000000LL)
            backwards++;
        // (Any one round is as long as the host lets something else run.)
        if (v2 - v < closest)
            closest = v2 - v;
        last = v2;
        long long bt = ns_sys(CLOCK_BOOTTIME);
        if (bt < v - 5000000LL)
            backwards++;
    }
    printf("mono: backwards=%d agree=%d\n", backwards, closest < 50000000LL);
    // The time it saw go by is the time it ran, not the time it spent
    // stopped.
    printf("mono: gap_ok=%d\n", ns(CLOCK_MONOTONIC) - before < 1500000000LL);

    pthread_join(a, 0);
    pthread_join(b, 0);
    printf("%s\n%s\n", out[0], out[1]);
    while (alarms == 0)
        pause();
    printf("itimer: alarms=%d\n", alarms);

    double up = proc_uptime();
    double bt = ns(CLOCK_BOOTTIME) / 1e9;
    printf("uptime: proc=%d", up >= 0 && up <= bt + 0.02 && bt - up < 1.0);
    struct sysinfo si;
    sysinfo(&si);
    printf(" sysinfo=%d\n", si.uptime >= (long)bt && si.uptime <= (long)bt + 2);

    long long cpu2 = ns(CLOCK_PROCESS_CPUTIME_ID);
    long long th2 = ns(CLOCK_THREAD_CPUTIME_ID);
    printf("cpu: carried=%d thread=%d\n", cpu1 > cpu0 && cpu2 >= cpu1, th2 >= th0);
    return x == 1 ? 1 : 0;
}
