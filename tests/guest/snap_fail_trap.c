// Processes that hit a breakpoint instruction with no debugger
// (tests/snapshot_cli.rs): each child runs one and dies of SIGTRAP, unless
// it handles the signal. The parent says where the instruction is and how
// each child ended:
//
//   at 0x...            the address of the first breakpoint instruction
//   int3: signal 5      x86's one-byte `int3` (arm64: `brk`)
//   int $3: signal 5    x86 only: the two-byte form of the same trap
//   handled: exit 0     a SIGTRAP handler ran, and the program went on
//
// A child that got past its breakpoint without a handler would exit 7.
// The same on Linux.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

extern char trap_at[];
static volatile int handled;

// Changed just before the trap, for whoever reads the process's memory.
volatile unsigned long marker = 0x1111;

__attribute__((noinline)) static void first_trap(void) {
    marker = 0x5eed0123;
#if defined(__x86_64__) || defined(__i386__)
    __asm__ volatile(".globl trap_at\ntrap_at:\n int3");
#elif defined(__aarch64__)
    __asm__ volatile(".globl trap_at\ntrap_at:\n brk #0x3e8");
#else
#error "no breakpoint instruction for this machine"
#endif
}

__attribute__((noinline)) static void second_trap(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ volatile(".byte 0xcd, 0x03"); // int $3
#else
    __asm__ volatile("brk #0x3e9");
#endif
}

static void on_trap(int sig, siginfo_t *si, void *ctx) {
    (void)sig;
    (void)si;
    handled = 1;
#if defined(__aarch64__)
    // arm64 leaves the pc on the `brk`.
    ((ucontext_t *)ctx)->uc_mcontext.pc += 4;
#else
    (void)ctx;
#endif
}

static void report(const char *what, pid_t child) {
    int st = 0;
    waitpid(child, &st, 0);
    if (WIFSIGNALED(st))
        printf("%s: signal %d\n", what, WTERMSIG(st));
    else
        printf("%s: exit %d\n", what, WEXITSTATUS(st));
    fflush(stdout);
}

int main(void) {
    printf("at %p\n", (void *)trap_at);
    fflush(stdout);

    pid_t child = fork();
    if (child == 0) {
        first_trap();
        _exit(7);
    }
    report("int3", child);

#if defined(__x86_64__) || defined(__i386__)
    child = fork();
    if (child == 0) {
        second_trap();
        _exit(7);
    }
    report("int $3", child);
#endif

    child = fork();
    if (child == 0) {
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_sigaction = on_trap;
        sa.sa_flags = SA_SIGINFO;
        sigaction(SIGTRAP, &sa, 0);
        first_trap();
        _exit(handled ? 0 : 8);
    }
    report("handled", child);
    return 0;
}
