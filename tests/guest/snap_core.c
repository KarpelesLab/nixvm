// Per-task state across a snapshot (tests/snapshot.rs): capabilities
// dropped from each set, prctl settings, personality, umask, affinity, nice,
// ioprio; a POSIX timer on CLOCK_MONOTONIC that fires after the restore, a
// SIGEV_NONE one read with timer_gettime, a POSIX timer on the process's CPU
// clock and ITIMER_PROF that expire on CPU time used after it, and the CPU
// time already used carried over. Everything is set before `ready` (where
// the snapshot is taken) and checked after; the output is the same with or
// without a snapshot in between.
#define _GNU_SOURCE
#include <errno.h>
#include <linux/capability.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/personality.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t usr1, usr2, prof;
static siginfo_t usr1_info;

static void on_sig(int sig, siginfo_t *si, void *uc) {
    (void)uc;
    if (sig == SIGUSR1) {
        usr1_info = *si;
        usr1++;
    } else if (sig == SIGUSR2) {
        usr2++;
    } else if (sig == SIGPROF) {
        prof++;
    }
}

static long long ns(struct timespec t) { return t.tv_sec * 1000000000LL + t.tv_nsec; }

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_sig;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigaction(SIGUSR1, &sa, 0);
    sigaction(SIGUSR2, &sa, 0);
    sigaction(SIGPROF, &sa, 0);

    // Capabilities: CAP_NET_RAW out of effective and permitted, CAP_CHOWN
    // inheritable, CAP_SYS_TIME out of the bounding set, KEEP_CAPS.
    struct __user_cap_header_struct hdr = {_LINUX_CAPABILITY_VERSION_3, 0};
    struct __user_cap_data_struct d[2];
    syscall(SYS_capget, &hdr, d);
    d[0].effective &= ~(1u << CAP_NET_RAW);
    d[0].permitted &= ~(1u << CAP_NET_RAW);
    d[0].inheritable |= 1u << CAP_CHOWN;
    if (syscall(SYS_capset, &hdr, d) != 0)
        printf("capset: %s\n", strerror(errno));
    prctl(PR_CAPBSET_DROP, CAP_SYS_TIME, 0, 0, 0);
    prctl(PR_SET_KEEPCAPS, 1, 0, 0, 0);

    prctl(PR_SET_TIMERSLACK, 123456, 0, 0, 0);
    prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0);
    prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0);
    prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
    prctl(PR_SET_PDEATHSIG, SIGUSR2, 0, 0, 0);
    personality(ADDR_NO_RANDOMIZE);
    umask(027);
    cpu_set_t set;
    CPU_ZERO(&set);
    // Pinned to the last CPU online (the test restores a snapshot of two
    // onto one: the mask is left with none, so it may run anywhere).
    CPU_SET(sysconf(_SC_NPROCESSORS_ONLN) - 1, &set);
    sched_setaffinity(0, sizeof set, &set);
    setpriority(PRIO_PROCESS, 0, 5);
    syscall(SYS_ioprio_set, 1, 0, (2 << 13) | 4);

    // POSIX timers: SIGUSR1 in 600 ms; a SIGEV_NONE one with an interval;
    // SIGUSR2 after 300 ms of the process's CPU time; ITIMER_PROF at 200 ms.
    timer_t t1, t2, t3;
    struct sigevent ev;
    memset(&ev, 0, sizeof ev);
    ev.sigev_notify = SIGEV_SIGNAL;
    ev.sigev_signo = SIGUSR1;
    ev.sigev_value.sival_int = 77;
    timer_create(CLOCK_MONOTONIC, &ev, &t1);
    struct itimerspec its = {{0, 0}, {0, 600 * 1000 * 1000}};
    timer_settime(t1, 0, &its, 0);
    ev.sigev_notify = SIGEV_NONE;
    timer_create(CLOCK_REALTIME, &ev, &t2);
    struct itimerspec its2 = {{7, 0}, {100, 0}};
    timer_settime(t2, 0, &its2, 0);
    ev.sigev_notify = SIGEV_SIGNAL;
    ev.sigev_signo = SIGUSR2;
    ev.sigev_value.sival_int = 88;
    timer_create(CLOCK_PROCESS_CPUTIME_ID, &ev, &t3);
    struct itimerspec its3 = {{0, 0}, {0, 300 * 1000 * 1000}};
    timer_settime(t3, 0, &its3, 0);
    struct itimerval prof_it = {{0, 0}, {0, 200 * 1000}};
    setitimer(ITIMER_PROF, &prof_it, 0);

    struct timespec c0;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &c0);
    printf("ready\n");

    sigset_t none;
    sigemptyset(&none);
    while (!usr1)
        sigsuspend(&none);
    printf("monotonic timer: code=%d value=%d id_ok=%d overrun=%d\n", usr1_info.si_code,
           usr1_info.si_value.sival_int, usr1_info.si_timerid == (int)(long)t1,
           usr1_info.si_overrun);
    struct itimerspec cur;
    timer_gettime(t2, &cur);
    printf("sigev_none: interval=%ld left_ok=%d\n", (long)cur.it_interval.tv_sec,
           cur.it_value.tv_sec >= 90 && cur.it_value.tv_sec <= 100);
    timer_gettime(t1, &cur);
    printf("monotonic timer disarmed=%d\n", cur.it_value.tv_sec == 0 && cur.it_value.tv_nsec == 0);

    // Burn CPU until both CPU-time timers have fired.
    volatile unsigned long spin = 0;
    while (!usr2 || !prof)
        spin++;
    struct timespec c1;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &c1);
    printf("cpu timer fired=%d prof=%d cputime_ok=%d\n", usr2 > 0, prof > 0,
           ns(c1) >= 300 * 1000 * 1000LL && ns(c1) > ns(c0));

    syscall(SYS_capget, &hdr, d);
    printf("caps: eff_raw=%d perm_raw=%d inh_chown=%d bset_time=%d bset_chown=%d keep=%d\n",
           !!(d[0].effective & (1u << CAP_NET_RAW)), !!(d[0].permitted & (1u << CAP_NET_RAW)),
           !!(d[0].inheritable & (1u << CAP_CHOWN)), (int)prctl(PR_CAPBSET_READ, CAP_SYS_TIME),
           (int)prctl(PR_CAPBSET_READ, CAP_CHOWN), (int)prctl(PR_GET_KEEPCAPS));
    char name[17] = {0};
    prctl(PR_GET_NAME, name);
    int pdeath = 0;
    prctl(PR_GET_PDEATHSIG, &pdeath);
    printf("prctl: slack=%d reaper=%d thp=%d nnp=%d dumpable=%d pdeath=%d name=%s\n",
           (int)prctl(PR_GET_TIMERSLACK), (int)({
               int r = 0;
               prctl(PR_GET_CHILD_SUBREAPER, &r);
               r;
           }),
           (int)prctl(PR_GET_THP_DISABLE), (int)prctl(PR_GET_NO_NEW_PRIVS),
           (int)prctl(PR_GET_DUMPABLE), pdeath, name);
    CPU_ZERO(&set);
    sched_getaffinity(0, sizeof set, &set);
    printf("misc: personality=%#x umask=%03o nice=%d ioprio=%#lx\n", personality(0xffffffff),
           umask(0), getpriority(PRIO_PROCESS, 0), syscall(SYS_ioprio_get, 1, 0));
    printf("affinity: cpu0=%d count=%d\n", CPU_ISSET(0, &set), CPU_COUNT(&set));
    return 0;
}
