// A single step armed but not yet trapped across a snapshot
// (tests/snapshot.rs): the tracer single-steps its tracee out of the entry
// stop of a 600 ms nanosleep, so the step trap is due once the call
// returns; `ready` (where the snapshot is taken) comes while the call
// sleeps. Restored, the sleep carries on to its end and the step traps
// right after it: a SIGTRAP stop (not a syscall stop) with the call's
// result in rax and rip past the syscall instruction, as on Linux.
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    pid_t c = fork();
    if (c == 0) {
        ptrace(PTRACE_TRACEME, 0, 0, 0);
        raise(SIGSTOP);
        struct timespec t = {0, 600 * 1000 * 1000};
        syscall(SYS_nanosleep, &t, 0);
        _exit(3);
    }
    int st;
    waitpid(c, &st, 0);
    ptrace(PTRACE_SETOPTIONS, c, 0, PTRACE_O_TRACESYSGOOD | PTRACE_O_EXITKILL);
    struct user_regs_struct regs;
    for (;;) {
        ptrace(PTRACE_SYSCALL, c, 0, 0);
        waitpid(c, &st, 0);
        if (!WIFSTOPPED(st))
            return 9;
        ptrace(PTRACE_GETREGS, c, 0, &regs);
        if (regs.orig_rax == SYS_nanosleep)
            break;
    }
    unsigned long long entry_rip = regs.rip;
    long t0 = now_ms();
    ptrace(PTRACE_SINGLESTEP, c, 0, 0);
    // (Into its sleep.)
    struct timespec t = {0, 100 * 1000 * 1000};
    nanosleep(&t, 0);
    printf("ready\n");
    waitpid(c, &st, 0);
    long slept = now_ms() - t0;
    ptrace(PTRACE_GETREGS, c, 0, &regs);
    printf("step trap: stopped=%d sig=%d ret=%lld same_rip=%d slept_enough=%d\n", WIFSTOPPED(st),
           WIFSTOPPED(st) ? WSTOPSIG(st) : -1, (long long)regs.rax, regs.rip == entry_rip,
           slept >= 550);
    ptrace(PTRACE_CONT, c, 0, 0);
    waitpid(c, &st, 0);
    printf("tracee exit=%d\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    return 0;
}
