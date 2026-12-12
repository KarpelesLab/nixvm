// Event descriptors across a snapshot (tests/snapshot.rs): an epoll loop
// over an eventfd (edge-triggered, a count waiting), a periodic timerfd not
// yet fired, a signalfd with a signal pending, a pidfd of a child still
// asleep, and a second epoll instance whose oneshot watch on a
// semaphore-mode eventfd has fired, and epolls inside an epoll (one with
// an event inside, one whose only watch is that spent oneshot). Prints
// "ready" once set up, then sleeps (the snapshot is taken then); what it
// prints after must be the same restored as not.
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <errno.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <sys/signalfd.h>
#include <sys/syscall.h>
#include <sys/timerfd.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static long ms_since(const struct timespec *t0) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (t.tv_sec - t0->tv_sec) * 1000 + (t.tv_nsec - t0->tv_nsec) / 1000000;
}

static void add(int ep, int fd, uint32_t events, uint64_t data) {
    struct epoll_event e = {.events = events, .data.u64 = data};
    epoll_ctl(ep, EPOLL_CTL_ADD, fd, &e);
}

int main(void) {
    sigset_t m;
    sigemptyset(&m);
    sigaddset(&m, SIGUSR1);
    sigprocmask(SIG_BLOCK, &m, 0);

    pid_t child = fork();
    if (child == 0) {
        struct timespec req = {0, 250 * 1000 * 1000};
        nanosleep(&req, 0);
        _exit(4);
    }
    int pidfd = syscall(SYS_pidfd_open, child, 0);

    int ep = epoll_create1(0);
    int ev = eventfd(0, EFD_NONBLOCK);
    int sem = eventfd(3, EFD_SEMAPHORE | EFD_NONBLOCK);
    int tf = timerfd_create(CLOCK_MONOTONIC, 0);
    int sf = signalfd(-1, &m, 0);
    int inner = epoll_create1(0);
    int in = inotify_init1(IN_NONBLOCK);
    mkdir("/tmp/inw", 0700);
    inotify_add_watch(in, "/tmp/inw", IN_CREATE);

    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    struct itimerspec its = {{0, 100 * 1000 * 1000}, {0, 300 * 1000 * 1000}};
    timerfd_settime(tf, 0, &its, 0);
    raise(SIGUSR1);
    uint64_t seven = 7;
    write(ev, &seven, 8);

    add(ep, ev, EPOLLIN | EPOLLET, 1);
    add(ep, tf, EPOLLIN, 2);
    add(ep, sf, EPOLLIN, 3);
    add(ep, pidfd, EPOLLIN, 4);
    add(inner, sem, EPOLLIN | EPOLLONESHOT, 5);
    // The oneshot watch is reported once now, and is off after.
    struct epoll_event e2;
    int first = epoll_wait(inner, &e2, 1, 0);
    // Nested: `outer` watches `inner` (nothing to report now) and `nest`,
    // which watches an eventfd with a count.
    int outer = epoll_create1(0), nest = epoll_create1(0);
    int ev2 = eventfd(2, EFD_NONBLOCK);
    add(nest, ev2, EPOLLIN, 7);
    add(outer, inner, EPOLLIN, 8);
    add(outer, nest, EPOLLIN, 9);

    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 150 * 1000 * 1000};
    nanosleep(&req, 0);

    int seen = 0;
    uint64_t evval = 0, sems = 0;
    long fired_ms = -1;
    int signo = 0, status = -1;
    for (int round = 0; round < 50 && seen != 0x1e; round++) {
        struct epoll_event got[8];
        int n = epoll_wait(ep, got, 8, 2000);
        for (int i = 0; i < n; i++) {
            uint64_t d = got[i].data.u64, v;
            seen |= 1 << d;
            if (d == 1) {
                read(ev, &evval, 8);
            } else if (d == 2) {
                read(tf, &v, 8);
                if (fired_ms < 0)
                    fired_ms = ms_since(&t0);
            } else if (d == 3) {
                struct signalfd_siginfo si;
                read(sf, &si, sizeof si);
                signo = si.ssi_signo;
            } else if (d == 4) {
                siginfo_t info;
                memset(&info, 0, sizeof info);
                waitid(P_PIDFD, pidfd, &info, WEXITED);
                status = info.si_status;
                epoll_ctl(ep, EPOLL_CTL_DEL, pidfd, 0);
            }
        }
    }
    // The second instance's oneshot watch is still off, its eventfd still
    // counting in semaphore mode.
    int second = epoll_wait(inner, &e2, 1, 0);
    uint64_t v;
    while (read(sem, &v, 8) == 8)
        sems += v;
    printf("seen %#x eventfd %llu sem %llu oneshot %d %d timer_not_early %d signal %d child %d\n",
           seen, (unsigned long long)evval, (unsigned long long)sems, first, second, fired_ms >= 300,
           signo, status);
    // The oneshot stays off; the edge-triggered eventfd fires again on a new
    // post (with the timer stopped, nothing else is ready).
    struct itimerspec off = {{0, 0}, {0, 0}};
    timerfd_settime(tf, 0, &off, 0);
    write(ev, &seven, 8);
    struct epoll_event e;
    int n = epoll_wait(ep, &e, 1, 100);
    printf("again %d data %llu\n", n, n == 1 ? (unsigned long long)e.data.u64 : 0ULL);
    struct epoll_event ne[4];
    int nn = epoll_wait(outer, ne, 4, 0);
    struct pollfd pn = {.fd = nest, .events = POLLIN};
    poll(&pn, 1, 0);
    read(ev2, &v, 8);
    int nn2 = epoll_wait(outer, ne + 1, 3, 0);
    struct epoll_event le = {.events = EPOLLIN};
    int loop = epoll_ctl(nest, EPOLL_CTL_ADD, outer, &le);
    printf("nested %d data %llu poll %#x drained %d loop %d %d\n", nn,
           nn == 1 ? (unsigned long long)ne[0].data.u64 : 0ULL, pn.revents, nn2, loop,
           loop < 0 && errno == ELOOP);
    char ib[64];
    int ir = read(in, ib, sizeof ib);
    printf("inotify %d %d\n", ir, ir < 0 && errno == EAGAIN);
    return 6;
}
