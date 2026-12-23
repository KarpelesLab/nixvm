// The FS and GS bases as an x86-64 Linux process has them
// (arch/x86/kernel/process_64.c, Documentation/arch/x86/x86_64/fsgs.rst):
// a process told of FSGSBASE (HWCAP2_FSGSBASE in AT_HWCAP2, which
// /proc/cpuinfo's `fsgsbase` agrees with) reads and writes them itself with
// rdfsbase, rdgsbase, wrfsbase and wrgsbase, and the kernel keeps no other
// copy: arch_prctl, a tracer, fork, a new thread and a context switch all
// see what the program last wrote, a signal handler runs with them and
// leaves what it wrote, and execve starts over at zero. One not told of it
// takes SIGILL at the instructions and still has arch_prctl.
//
// Passes on real x86-64 Linux with the feature or without; `fsgsbase told`
// prints which. On other architectures it only prints `PASS`.
#define _GNU_SOURCE
#include <stdio.h>

#ifndef __x86_64__
int main(void) {
    puts("PASS");
    return 0;
}
#else
#include <cpuid.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef HWCAP2_FSGSBASE
#define HWCAP2_FSGSBASE (1UL << 1)
#endif
#define ARCH_SET_GS 0x1001
#define ARCH_SET_FS 0x1002
#define ARCH_GET_FS 0x1003
#define ARCH_GET_GS 0x1004
// No user address, with four levels of page tables or five (TASK_SIZE_MAX
// is 2^47 or 2^56, less a page), and canonical with either.
#define KERNEL_HALF 0xffff800000000000UL

static int failed;

static void expect(int ok, const char *what) {
    if (!ok) {
        printf("FAIL %s\n", what);
        failed = 1;
    }
}

static void expect_eq(uint64_t got, uint64_t want, const char *what) {
    if (got != want) {
        printf("FAIL %s: %#llx, not %#llx\n", what, (unsigned long long)got,
               (unsigned long long)want);
        failed = 1;
    }
}

// The instructions, spelled out so that no -mfsgsbase is needed.
static inline uint64_t rdfsbase(void) {
    uint64_t v;
    __asm__ volatile(".byte 0xf3,0x48,0x0f,0xae,0xc0" : "=a"(v)); // rdfsbase %rax
    return v;
}
static inline uint64_t rdgsbase(void) {
    uint64_t v;
    __asm__ volatile(".byte 0xf3,0x48,0x0f,0xae,0xc8" : "=a"(v)); // rdgsbase %rax
    return v;
}
static inline void wrgsbase(uint64_t v) {
    __asm__ volatile(".byte 0xf3,0x48,0x0f,0xae,0xd8" : : "a"(v)); // wrgsbase %rax
}

static long get_base(int code) {
    uint64_t v = 0xdead;
    if (syscall(SYS_arch_prctl, code, &v) != 0)
        return -1;
    return (long)v;
}

static int cpuinfo_has(const char *flag) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    static char line[16384];
    int found = -1;
    if (!f)
        return -1;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "flags", 5) != 0)
            continue;
        found = 0;
        for (char *w = strtok(strchr(line, ':') + 1, " \n"); w; w = strtok(NULL, " \n"))
            if (strcmp(w, flag) == 0)
                found = 1;
        break;
    }
    fclose(f);
    return found;
}

static sigjmp_buf jump;
static volatile int got_sig, got_code;
static void *volatile got_addr;

static void on_fault(int sig, siginfo_t *si, void *uc) {
    got_sig = sig;
    got_code = si->si_code;
    got_addr = si->si_addr;
    siglongjmp(jump, 1);
}

static void catch_faults(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGSEGV, &sa, NULL);
}

// A process not told of FSGSBASE: the instructions are undefined, and
// arch_prctl is how the bases are set and read.
static void without(void) {
    uint64_t word = 0x1122334455667788, seen = 0;

    catch_faults();
    got_sig = 0;
    if (sigsetjmp(jump, 1) == 0) {
        (void)rdfsbase();
        expect(0, "rdfsbase ran in a process not told of FSGSBASE");
    }
    expect_eq(got_sig, SIGILL, "rdfsbase's signal without FSGSBASE");
    expect_eq(got_code, ILL_ILLOPN, "its si_code");
    got_sig = 0;
    if (sigsetjmp(jump, 1) == 0) {
        wrgsbase(0);
        expect(0, "wrgsbase ran in a process not told of FSGSBASE");
    }
    expect_eq(got_sig, SIGILL, "wrgsbase's signal without FSGSBASE");

    expect(syscall(SYS_arch_prctl, ARCH_SET_GS, &word) == 0, "ARCH_SET_GS");
    expect_eq(get_base(ARCH_GET_GS), (uint64_t)&word, "ARCH_GET_GS after ARCH_SET_GS");
    __asm__ volatile("mov %%gs:0, %0" : "=r"(seen));
    expect_eq(seen, word, "the word at %gs:0");
    expect_eq(*(uint64_t *)get_base(ARCH_GET_FS), get_base(ARCH_GET_FS),
              "ARCH_GET_FS is the thread pointer");
}

// What a system call made with the FS base somewhere else sees: `nr(a, b)`
// with FS at `alt`, and the FS base read back after it into `*after`. All in
// one piece: nothing of libc runs while the thread pointer is away.
static long syscall_with_fs(uint64_t alt, long nr, long a, long b, uint64_t *after) {
    register uint64_t to __asm__("r13") = alt;
    register uint64_t seen __asm__("r14");
    long ret;
    __asm__ volatile(
        ".byte 0xf3,0x49,0x0f,0xae,0xc4\n" // rdfsbase %r12
        ".byte 0xf3,0x49,0x0f,0xae,0xd5\n" // wrfsbase %r13
        "syscall\n"
        ".byte 0xf3,0x49,0x0f,0xae,0xc6\n" // rdfsbase %r14
        ".byte 0xf3,0x49,0x0f,0xae,0xd4\n" // wrfsbase %r12
        : "=a"(ret), "=r"(seen)
        : "a"(nr), "D"(a), "S"(b), "r"(to)
        : "rcx", "r11", "r12", "memory");
    *after = seen;
    return ret;
}

static volatile uint64_t in_handler, handler_sets;

static void on_usr1(int sig) {
    in_handler = rdgsbase();
    wrgsbase(handler_sets);
}

static pthread_barrier_t barrier;
static volatile int stop;

struct mine {
    uint64_t word;
    uint64_t inherited;
    int moved;
};

// Each thread keeps a GS base of its own while the others run and are
// switched in and out around it.
static void *spin(void *p) {
    struct mine *m = p;
    m->inherited = rdgsbase();
    wrgsbase((uint64_t)&m->word);
    pthread_barrier_wait(&barrier);
    for (int i = 0; i < 20000 && !stop; i++) {
        uint64_t seen;
        if (rdgsbase() != (uint64_t)&m->word)
            m->moved = 1;
        __asm__ volatile("mov %%gs:0, %0" : "=r"(seen));
        if (seen != m->word)
            m->moved = 1;
        if (i % 64 == 0)
            sched_yield();
    }
    return NULL;
}

// The traced child: its bases set, it stops for its tracer, and leaves
// saying whether GS is where the tracer then put it.
static void tracee(uint64_t gs, uint64_t want) {
    ptrace(PTRACE_TRACEME, 0, 0, 0);
    wrgsbase(gs);
    raise(SIGSTOP);
    _exit(rdgsbase() == want ? 0 : 1);
}

static void traced(void) {
    static uint64_t a, b;
    struct user_regs_struct regs;
    int st;
    pid_t pid = fork();

    if (pid == 0)
        tracee((uint64_t)&a, (uint64_t)&b);
    waitpid(pid, &st, 0);
    expect(WIFSTOPPED(st) && WSTOPSIG(st) == SIGSTOP, "the tracee stopped");
    memset(&regs, 0, sizeof regs);
    expect(ptrace(PTRACE_GETREGS, pid, 0, &regs) == 0, "PTRACE_GETREGS");
    expect_eq(regs.gs_base, (uint64_t)&a, "a tracer's gs_base after wrgsbase");
    // A fork child's thread pointer is its parent's.
    expect_eq(regs.fs_base, rdfsbase(), "a tracer's fs_base");
    errno = 0;
    expect_eq(ptrace(PTRACE_PEEKUSER, pid, offsetof(struct user_regs_struct, gs_base), 0),
              (uint64_t)&a, "PTRACE_PEEKUSER of gs_base");
    // A base past the user addresses is refused, and the rest stands.
    errno = 0;
    expect(ptrace(PTRACE_POKEUSER, pid, offsetof(struct user_regs_struct, gs_base),
                  KERNEL_HALF) == -1 &&
               errno == EIO,
           "PTRACE_POKEUSER of a gs_base that is no user address is EIO");
    regs.gs_base = (uint64_t)&b;
    expect(ptrace(PTRACE_SETREGS, pid, 0, &regs) == 0, "PTRACE_SETREGS");
    memset(&regs, 0, sizeof regs);
    ptrace(PTRACE_GETREGS, pid, 0, &regs);
    expect_eq(regs.gs_base, (uint64_t)&b, "gs_base read back");
    ptrace(PTRACE_CONT, pid, 0, 0);
    waitpid(pid, &st, 0);
    expect(WIFEXITED(st) && WEXITSTATUS(st) == 0, "the tracee ran on with the gs_base it was given");
}

static void with(char **argv) {
    static uint64_t area[2] = {0x1122334455667788, 0x99aabbccddeeff00};
    // A stand-in for the thread block: its first word names it, as glibc's does.
    static uint64_t block[64];
    uint64_t fs = rdfsbase(), seen = 0, after = 0, out = 0;
    struct sigaction sa;
    int st;
    pid_t pid;

    expect_eq(fs, get_base(ARCH_GET_FS), "rdfsbase is ARCH_GET_FS");
    expect_eq(*(uint64_t *)fs, fs, "rdfsbase is the thread pointer");
    expect_eq(rdgsbase(), get_base(ARCH_GET_GS), "rdgsbase is ARCH_GET_GS");

    // GS: what the program writes, the kernel reads; and the other way.
    wrgsbase((uint64_t)&area[0]);
    expect_eq(rdgsbase(), (uint64_t)&area[0], "rdgsbase after wrgsbase");
    expect_eq(get_base(ARCH_GET_GS), (uint64_t)&area[0], "ARCH_GET_GS after wrgsbase");
    __asm__ volatile("mov %%gs:0, %0" : "=r"(seen));
    expect_eq(seen, area[0], "the word at %gs:0");
    expect(syscall(SYS_arch_prctl, ARCH_SET_GS, &area[1]) == 0, "ARCH_SET_GS");
    expect_eq(rdgsbase(), (uint64_t)&area[1], "rdgsbase after ARCH_SET_GS");
    __asm__ volatile("mov %%gs:0, %0" : "=r"(seen));
    expect_eq(seen, area[1], "the word at %gs:0 after ARCH_SET_GS");

    // FS: the kernel sees the base the program wrote, and leaves it.
    block[0] = (uint64_t)block;
    expect(syscall_with_fs((uint64_t)block, SYS_arch_prctl, ARCH_GET_FS, (long)&out, &after) == 0,
           "arch_prctl with FS elsewhere");
    expect_eq(out, (uint64_t)block, "ARCH_GET_FS after wrfsbase");
    expect_eq(after, (uint64_t)block, "the FS base after a system call");
    expect_eq(rdfsbase(), fs, "the FS base put back");

    // The kernel sets only user addresses; the program any canonical one.
    errno = 0;
    expect(syscall(SYS_arch_prctl, ARCH_SET_GS, KERNEL_HALF) == -1 && errno == EPERM,
           "ARCH_SET_GS past the user addresses is EPERM");
    errno = 0;
    expect(syscall(SYS_arch_prctl, ARCH_SET_FS, 1UL << 63) == -1 && errno == EPERM,
           "ARCH_SET_FS past the user addresses is EPERM");
    expect_eq(rdfsbase(), fs, "the FS base after a refused ARCH_SET_FS");
    wrgsbase(KERNEL_HALF + 4096);
    expect_eq(get_base(ARCH_GET_GS), KERNEL_HALF + 4096, "a GS base in the upper half");
    catch_faults();
    got_sig = 0;
    if (sigsetjmp(jump, 1) == 0) {
        wrgsbase(1UL << 62);
        expect(0, "wrgsbase took an address that isn't canonical");
    }
    expect_eq(got_sig, SIGSEGV, "the signal of a wrgsbase that isn't canonical");
    expect_eq(rdgsbase(), KERNEL_HALF + 4096, "the GS base after it");

    // fork: the child has both as they were, the FS base the program's own.
    wrgsbase((uint64_t)&area[0]);
    pid = syscall_with_fs((uint64_t)block, SYS_fork, 0, 0, &after);
    if (pid == 0)
        _exit(after == (uint64_t)block && rdgsbase() == (uint64_t)&area[0] ? 0 : 1);
    expect(pid > 0, "fork with FS elsewhere");
    expect_eq(after, (uint64_t)block, "the parent's FS base after fork");
    waitpid(pid, &st, 0);
    expect(WIFEXITED(st) && WEXITSTATUS(st) == 0, "a fork child has its parent's bases");

    // A thread pointer that is no user address is refused (set_new_tls).
    errno = 0;
    pid = syscall(SYS_clone, CLONE_SETTLS | SIGCHLD, 0, 0, 0, 1UL << 63);
    if (pid == 0)
        syscall(SYS_exit, 0);
    expect(pid == -1 && errno == EPERM, "clone with a TLS past the user addresses is EPERM");
    if (pid > 0)
        waitpid(pid, &st, 0);

    // A signal handler runs with them, and what it writes stays.
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_usr1;
    sigaction(SIGUSR1, &sa, NULL);
    handler_sets = (uint64_t)&area[1];
    raise(SIGUSR1);
    expect_eq(in_handler, (uint64_t)&area[0], "the GS base in a signal handler");
    expect_eq(rdgsbase(), (uint64_t)&area[1], "the GS base a handler wrote, after it");
    expect_eq(rdfsbase(), fs, "the FS base after a handler");

    // Threads: a new one starts with its creator's GS base and a thread
    // pointer of its own, and each keeps what it writes.
    {
        enum { N = 4 };
        pthread_t t[N];
        struct mine m[N];
        pthread_barrier_init(&barrier, NULL, N);
        for (int i = 0; i < N; i++) {
            m[i].word = 0x5000 + i;
            m[i].moved = 0;
            pthread_create(&t[i], NULL, spin, &m[i]);
        }
        for (int i = 0; i < N; i++) {
            pthread_join(t[i], NULL);
            expect_eq(m[i].inherited, (uint64_t)&area[1], "a new thread's GS base");
            expect(!m[i].moved, "a thread's GS base stayed its own");
        }
        expect_eq(rdgsbase(), (uint64_t)&area[1], "the first thread's GS base after the others");
    }

    traced();

    // execve: both start over (start_thread).
    pid = fork();
    if (pid == 0) {
        char *args[] = {argv[0], "fresh", NULL};
        execv("/proc/self/exe", args);
        _exit(127);
    }
    waitpid(pid, &st, 0);
    expect(WIFEXITED(st) && WEXITSTATUS(st) == 0, "a new program starts with a GS base of 0");
}

int main(int argc, char **argv) {
    unsigned a, b = 0, c, d;
    int told = (getauxval(AT_HWCAP2) & HWCAP2_FSGSBASE) != 0;
    int listed = cpuinfo_has("fsgsbase");

    setvbuf(stdout, NULL, _IONBF, 0);
    __cpuid_count(7, 0, a, b, c, d);
    if (argc > 1 && strcmp(argv[1], "told") == 0) {
        printf("fsgsbase: %s\n", told ? "told" : "not told");
        return 0;
    }
    // The program execve made: no GS base yet.
    if (argc > 1 && strcmp(argv[1], "fresh") == 0)
        return get_base(ARCH_GET_GS) == 0 && rdgsbase() == 0 ? 0 : 1;

    // AT_HWCAP2 and /proc/cpuinfo say the same, and only of a CPU with it.
    expect(listed >= 0, "/proc/cpuinfo has a flags line");
    expect_eq(listed, told, "/proc/cpuinfo's fsgsbase and HWCAP2_FSGSBASE agree");
    expect(!told || (b & 1), "HWCAP2_FSGSBASE on a CPU whose CPUID has it");
    if (told)
        with(argv);
    else
        without();
    if (!failed)
        puts("PASS");
    return failed;
}
#endif
