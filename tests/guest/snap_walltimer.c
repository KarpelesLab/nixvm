// Timers on the wall clock across a snapshot (tests/snapshot.rs): a POSIX
// timer and a timerfd armed with an absolute CLOCK_REALTIME time 3 s ahead,
// a relative CLOCK_REALTIME POSIX timer of 3 s, and a timerfd with
// TFD_TIMER_ABSTIME|TFD_TIMER_CANCEL_ON_SET. Restored after its wall time
// has passed, the absolute ones fire at once (as Linux would after the
// clock jumped, or a resume from suspend), the relative one keeps its time
// left on the machine's clock, and the cancel-on-set timerfd reads
// ECANCELED. Prints "ready" when armed (the snapshot is taken then).
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/timerfd.h>
#include <time.h>
#include <unistd.h>

static long long ns(clockid_t c) {
    struct timespec t;
    clock_gettime(c, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

static int expired(timer_t t) {
    struct itimerspec v;
    timer_gettime(t, &v);
    return v.it_value.tv_sec == 0 && v.it_value.tv_nsec == 0;
}

int main(void) {
    long long m0 = ns(CLOCK_MONOTONIC);
    long long target = ns(CLOCK_REALTIME) + 3000000000LL;
    struct itimerspec at = {{0, 0}, {target / 1000000000, target % 1000000000}};
    struct itimerspec in3 = {{0, 0}, {3, 0}};
    struct sigevent none = {.sigev_notify = SIGEV_NONE};
    timer_t abs, rel;
    timer_create(CLOCK_REALTIME, &none, &abs);
    timer_create(CLOCK_REALTIME, &none, &rel);
    timer_settime(abs, TIMER_ABSTIME, &at, 0);
    timer_settime(rel, 0, &in3, 0);
    int tfd = timerfd_create(CLOCK_REALTIME, TFD_NONBLOCK);
    timerfd_settime(tfd, TFD_TIMER_ABSTIME, &at, 0);
    int cfd = timerfd_create(CLOCK_REALTIME, TFD_NONBLOCK);
    struct itimerspec far = {{0, 0}, {target / 1000000000 + 100, 0}};
    timerfd_settime(cfd, TFD_TIMER_ABSTIME | TFD_TIMER_CANCEL_ON_SET, &far, 0);

    printf("ready\n");
    fflush(stdout);
    long long abs_ms = -1, rel_ms = -1, tfd_ms = -1, abs_wall = 0, tfd_wall = 0;
    for (int i = 0; i < 1000 && (abs_ms < 0 || rel_ms < 0 || tfd_ms < 0); i++) {
        long long m = (ns(CLOCK_MONOTONIC) - m0) / 1000000;
        if (abs_ms < 0 && expired(abs)) {
            abs_ms = m;
            abs_wall = ns(CLOCK_REALTIME) >= target;
        }
        if (rel_ms < 0 && expired(rel))
            rel_ms = m;
        uint64_t n;
        if (tfd_ms < 0 && read(tfd, &n, 8) == 8) {
            tfd_ms = m;
            tfd_wall = ns(CLOCK_REALTIME) >= target;
        }
        struct timespec t = {0, 10 * 1000 * 1000};
        nanosleep(&t, 0);
    }
    uint64_t n;
    ssize_t r = read(cfd, &n, 8);
    const char *c = r < 0 && errno == ECANCELED ? "ECANCELED" : r < 0 && errno == EAGAIN ? "EAGAIN" : "?";
    // Read again: still cancelled until set again.
    r = read(cfd, &n, 8);
    const char *c2 = r < 0 && errno == ECANCELED ? "ECANCELED" : r < 0 && errno == EAGAIN ? "EAGAIN" : "?";
    timerfd_settime(cfd, TFD_TIMER_ABSTIME | TFD_TIMER_CANCEL_ON_SET, &far, 0);
    r = read(cfd, &n, 8);
    const char *c3 = r < 0 && errno == ECANCELED ? "ECANCELED" : r < 0 && errno == EAGAIN ? "EAGAIN" : "?";
    printf("abs: at its wall time %lld, early on the machine's clock %d\n", abs_wall, abs_ms < 2500);
    printf("timerfd abs: at its wall time %lld, early %d\n", tfd_wall, tfd_ms < 2500);
    printf("rel: on the machine's clock %d\n", rel_ms >= 2990 && rel_ms < 3700);
    printf("cancel-on-set: %s %s, set again: %s\n", c, c2, c3);
    return 0;
}
