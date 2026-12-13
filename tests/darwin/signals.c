// Signals on nixvm's Darwin personality (docs/darwin.md, round 4): one line
// per check, built with the Mac's own clang and run against the host's
// macOS root.
#include <errno.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <sys/ucontext.h>
#include <unistd.h>

static volatile sig_atomic_t got, got_sig, got_code, got_pid, pc_seen;
static volatile int fd_w = -1;
static char *alt_lo, *alt_hi;
static volatile int on_alt;
static sigjmp_buf jb;

static void info_handler(int sig, siginfo_t *si, void *uc_) {
    ucontext_t *uc = uc_;
    got++;
    got_sig = si->si_signo;
    got_code = si->si_code;
    got_pid = si->si_pid;
    pc_seen = uc && uc->uc_mcontext && __darwin_arm_thread_state64_get_pc(uc->uc_mcontext->__ss) != 0;
}

static void plain_handler(int sig) { got++; got_sig = sig; }

static void alarm_writes(int sig) {
    (void)sig;
    got++;
    if (fd_w >= 0) write(fd_w, "x", 1);
}

static void alt_handler(int sig) {
    char here;
    (void)sig;
    on_alt = &here >= alt_lo && &here < alt_hi;
}

static void jump_handler(int sig) { siglongjmp(jb, sig); }

static volatile uintptr_t fault_addr;
static volatile int fault_code;
static void segv_handler(int sig, siginfo_t *si, void *uc) {
    (void)uc;
    fault_addr = (uintptr_t)si->si_addr;
    fault_code = si->si_code;
    siglongjmp(jb, sig);
}

static void arm(long usec) {
    struct itimerval it = {{0, 0}, {usec / 1000000, (int)(usec % 1000000)}};
    setitimer(ITIMER_REAL, &it, NULL);
}

int main(void) {
    struct sigaction sa;

    // A handler with siginfo, for raise() (pthread_kill) and kill().
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = info_handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGUSR1, &sa, NULL);
    raise(SIGUSR1);
    printf("raise got=%d sig=%d pc=%d\n", (int)got, (int)got_sig, (int)pc_seen);
    kill(getpid(), SIGUSR1);
    // (XNU sets no si_code for kill: 0.)
    printf("kill got=%d code=%d pid_ok=%d\n", (int)got, (int)got_code,
           got_pid == getpid());

    // sigaction reads back what was set.
    struct sigaction old;
    sigaction(SIGUSR1, NULL, &old);
    printf("oact siginfo=%d same=%d\n", (old.sa_flags & SA_SIGINFO) != 0,
           old.sa_sigaction == info_handler);

    // SIGALRM from setitimer, waited for with sigsuspend.
    got = 0;
    signal(SIGALRM, plain_handler);
    sigset_t block, none;
    sigemptyset(&block);
    sigaddset(&block, SIGALRM);
    sigprocmask(SIG_BLOCK, &block, NULL);
    arm(20000);
    sigemptyset(&none);
    int r = sigsuspend(&none);
    printf("alarm got=%d sig=%d suspend=%d eintr=%d\n", (int)got, (int)got_sig, r,
           errno == EINTR);
    sigprocmask(SIG_UNBLOCK, &block, NULL);

    // A read the alarm interrupts: restarted with SA_RESTART (and the
    // handler's byte read), EINTR without.
    int p[2];
    pipe(p);
    fd_w = p[1];
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = alarm_writes;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGALRM, &sa, NULL);
    arm(20000);
    char c = 0;
    ssize_t n = read(p[0], &c, 1);
    printf("restart read=%zd c=%c\n", n, c ? c : '-');
    fd_w = -1;
    sa.sa_flags = 0;
    sigaction(SIGALRM, &sa, NULL);
    arm(20000);
    n = read(p[0], &c, 1);
    printf("norestart read=%zd eintr=%d\n", n, errno == EINTR);

    // A handler on the alternate stack.
    stack_t ss = {0};
    ss.ss_size = SIGSTKSZ;
    ss.ss_sp = alt_lo = malloc(ss.ss_size);
    alt_hi = alt_lo + ss.ss_size;
    printf("sigaltstack=%d\n", sigaltstack(&ss, NULL));
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = alt_handler;
    sa.sa_flags = SA_ONSTACK;
    sigaction(SIGUSR2, &sa, NULL);
    raise(SIGUSR2);
    stack_t cur;
    sigaltstack(NULL, &cur);
    printf("onstack=%d after=%d\n", on_alt, (cur.ss_flags & SS_ONSTACK) != 0);

    // siglongjmp out of a handler: the mask comes back.
    signal(SIGUSR2, jump_handler);
    int j = sigsetjmp(jb, 1);
    if (j == 0) {
        raise(SIGUSR2);
        printf("longjmp missed\n");
    }
    sigset_t now;
    sigprocmask(SIG_BLOCK, NULL, &now);
    printf("longjmp=%d unblocked=%d\n", j, !sigismember(&now, SIGUSR2));

    // A fault caught: its address, then out by siglongjmp.
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = segv_handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    j = sigsetjmp(jb, 1);
    if (j == 0) {
        *(volatile int *)(uintptr_t)0x10 = 1;
        printf("fault missed\n");
    }
    printf("fault sig=%d addr=%#lx maperr=%d\n", j == SIGSEGV || j == SIGBUS,
           (unsigned long)fault_addr, fault_code == SEGV_MAPERR || fault_code == BUS_ADRERR);

    // sigpending and sigwait.
    sigset_t w;
    sigemptyset(&w);
    sigaddset(&w, SIGUSR2);
    sigprocmask(SIG_BLOCK, &w, NULL);
    raise(SIGUSR2);
    sigset_t pend;
    sigpending(&pend);
    int sig = 0;
    int wr = sigwait(&w, &sig);
    printf("pending=%d sigwait=%d sig=%d\n", sigismember(&pend, SIGUSR2), wr, sig);
    sigprocmask(SIG_UNBLOCK, &w, NULL);

    // A sleep (nanosleep: __semwait_signal).
    struct timeval t0, t1;
    gettimeofday(&t0, NULL);
    usleep(30000);
    gettimeofday(&t1, NULL);
    long us = (t1.tv_sec - t0.tv_sec) * 1000000L + (t1.tv_usec - t0.tv_usec);
    printf("usleep ok=%d\n", us >= 25000 && us < 2000000);

    // Children killed by signals, and one that exits.
    int sigs[] = {SIGTERM, SIGUSR1, SIGKILL};
    for (int i = 0; i < 3; i++) {
        pid_t pid = fork();
        if (pid == 0) {
            signal(SIGUSR1, SIG_DFL);
            kill(getpid(), sigs[i]);
            pause();
            _exit(99);
        }
        int st = 0;
        pid_t wp = waitpid(pid, &st, 0);
        printf("child %d signaled=%d sig=%d\n", wp == pid, WIFSIGNALED(st), WTERMSIG(st));
    }
    pid_t pid = fork();
    if (pid == 0) _exit(7);
    int st = 0;
    waitpid(pid, &st, 0);
    printf("child exited=%d code=%d\n", WIFEXITED(st), WEXITSTATUS(st));

    // SIGCHLD reaches a handler.
    got = 0;
    signal(SIGCHLD, plain_handler);
    pid = fork();
    if (pid == 0) _exit(0);
    waitpid(pid, &st, 0);
    printf("sigchld got=%d sig=%d\n", got > 0, (int)got_sig);

    printf("done\n");
    return 0;
}
