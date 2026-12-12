// ptrace across a snapshot (tests/snapshot.rs): a tracer stops its tracee
// at a syscall-entry stop (getpid), changes the call's result at its exit
// stop, single-steps it, and lets it go. `ready` (where the snapshot is
// taken) comes with the tracee in the entry stop, or with READY_MID_STEP
// halfway through the steps. With WATCH, a debug-register watchpoint set
// before `ready` traps the tracee's write after it instead of the steps.
#define _GNU_SOURCE
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static volatile long watched;

static void msleep(int ms) {
    struct timespec t = {0, ms * 1000000L};
    nanosleep(&t, 0);
}

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    pid_t c = fork();
    if (c == 0) {
        ptrace(PTRACE_TRACEME, 0, 0, 0);
        raise(SIGSTOP);
        long r = syscall(SYS_getpid);
        watched = 5;
        _exit(r == 4242 ? 10 : 11);
    }
    int st;
    waitpid(c, &st, 0);
    printf("stopped: sig=%d\n", WIFSTOPPED(st) ? WSTOPSIG(st) : -1);
    ptrace(PTRACE_SETOPTIONS, c, 0, PTRACE_O_TRACESYSGOOD | PTRACE_O_EXITKILL);
#ifdef WATCH
    // DR0 = &watched; DR7: L0, R/W0 = write, LEN0 = 8 bytes.
    long e0 = ptrace(PTRACE_POKEUSER, c, offsetof(struct user, u_debugreg[0]), &watched);
    long e7 = ptrace(PTRACE_POKEUSER, c, offsetof(struct user, u_debugreg[7]),
                     1 | (1 << 16) | (2 << 18));
    printf("watch set: %ld %ld\n", e0, e7);
#endif
    struct user_regs_struct regs;
    for (;;) {
        ptrace(PTRACE_SYSCALL, c, 0, 0);
        waitpid(c, &st, 0);
        if (!WIFSTOPPED(st)) {
            printf("tracee gone\n");
            return 1;
        }
        if (WSTOPSIG(st) != (SIGTRAP | 0x80))
            continue;
        ptrace(PTRACE_GETREGS, c, 0, &regs);
        if (regs.orig_rax == SYS_getpid)
            break;
    }
#if !defined(READY_MID_STEP)
    printf("ready\n");
    msleep(300);
#endif
    printf("entry stop: rax=%lld\n", (long long)regs.rax);
    ptrace(PTRACE_SYSCALL, c, 0, 0);
    waitpid(c, &st, 0);
    ptrace(PTRACE_GETREGS, c, 0, &regs);
    printf("exit stop: sysgood=%d result_is_pid=%d\n", WSTOPSIG(st) == (SIGTRAP | 0x80),
           (pid_t)regs.rax == c);
    regs.rax = 4242;
    ptrace(PTRACE_SETREGS, c, 0, &regs);
#ifdef WATCH
    ptrace(PTRACE_CONT, c, 0, 0);
    waitpid(c, &st, 0);
    long dr6 = ptrace(PTRACE_PEEKUSER, c, offsetof(struct user, u_debugreg[6]), 0);
    printf("watch: stop sig=%d dr6_b0=%ld watched=%ld\n", WIFSTOPPED(st) ? WSTOPSIG(st) : -1,
           dr6 & 1, ptrace(PTRACE_PEEKDATA, c, &watched, 0));
#else
    int steps = 0;
    unsigned long long first = 0, last = 0;
    for (int i = 0; i < 20; i++) {
#ifdef READY_MID_STEP
        if (i == 10) {
            printf("ready\n");
            msleep(300);
        }
#endif
        ptrace(PTRACE_SINGLESTEP, c, 0, 0);
        waitpid(c, &st, 0);
        if (!WIFSTOPPED(st) || WSTOPSIG(st) != SIGTRAP)
            break;
        ptrace(PTRACE_GETREGS, c, 0, &regs);
        if (!steps)
            first = regs.rip;
        last = regs.rip;
        steps++;
        msleep(5);
    }
    printf("stepped: %d moved=%d status=%#x\n", steps, first != last, st);
#endif
    ptrace(PTRACE_CONT, c, 0, 0);
    waitpid(c, &st, 0);
    printf("tracee exit=%d\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    return 0;
}
