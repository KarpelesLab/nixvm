// A Darwin (x86-64) program for tests/darwin/x86.rs, built freestanding
// with `clang -target x86_64-apple-macos13` and linked by ld64.lld with an
// LC_MAIN entry: tests/darwin/dyld_x86.S stands in for dyld and calls
// main(argc, argv, envp, apple). It makes Darwin's system calls, Mach traps
// and machine-dependent calls itself (no libSystem) the way libSystem
// would, and prints one `key=value` line per check for the test to compare.
//
// What is x86-64's own is checked here: the `syscall` classes, `rax`/`rdx`
// and the carry flag, arguments on the stack, the TSD at `gs` base, the
// commpage and the clock `mach_absolute_time` reads from it, the thread
// start convention, the signal frame and `sigreturn`, `fork`'s `rdx`,
// `posix_spawn` and `execve` (of tests/darwin/static_x86.S).

typedef unsigned long u64;
typedef long i64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

// What the last raw() left in rdx, and whether it set the carry flag.
i64 ret_rdx;
u8 ret_carry;

// A thread's start, as its entry found it.
u64 t_self, t_port, t_func, t_arg, t_stack, t_flags, t_sp, t_tsd_port, t_gs0;
volatile u32 t_done;

// A signal, as the trampoline and the handler found it.
u64 tramp_sp, tramp_style;

// raw(nr, a0..a7): `syscall` with nr in rax, the arguments in rdi, rsi,
// rdx, r10, r8, r9 and the seventh and eighth on the stack above a return
// address, as a libsyscall stub's caller leaves them.
i64 raw(i64 nr, i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5, i64 a6, i64 a7);
// Where a new thread starts, the signal trampoline, and a store to an
// unmapped address with the instruction after it.
void thread_entry(void);
void sig_tramp(void);
void fault_here(void);
extern char fault_after[];

__asm__(
    ".text\n"
    ".globl _raw\n"
    "_raw:\n"
    "    movq %rdi, %rax\n"
    "    movq %rsi, %rdi\n"
    "    movq %rdx, %rsi\n"
    "    movq %rcx, %rdx\n"
    "    movq %r8, %r10\n"
    "    movq %r9, %r8\n"
    "    movq 8(%rsp), %r9\n"
    "    pushq 24(%rsp)\n"          // a7
    "    pushq 24(%rsp)\n"          // a6
    "    pushq $0\n"                // where a stub's return address is
    "    syscall\n"
    "    leaq 24(%rsp), %rsp\n"     // (keeps the flags)
    "    movq %rdx, _ret_rdx(%rip)\n"
    "    setc _ret_carry(%rip)\n"
    "    ret\n"

    // rdi pthread, rsi port, rdx func, rcx arg, r8 stack, r9 flags.
    ".globl _thread_entry\n"
    "_thread_entry:\n"
    "    movq %rdi, _t_self(%rip)\n"
    "    movq %rsi, _t_port(%rip)\n"
    "    movq %rdx, _t_func(%rip)\n"
    "    movq %rcx, _t_arg(%rip)\n"
    "    movq %r8, _t_stack(%rip)\n"
    "    movq %r9, _t_flags(%rip)\n"
    "    movq %rsp, _t_sp(%rip)\n"
    "    movq %gs:0, %rax\n"
    "    movq %rax, _t_gs0(%rip)\n"
    "    movq %gs:24, %rax\n"
    "    movq %rax, _t_tsd_port(%rip)\n"
    "    movl $1, _t_done(%rip)\n"
    "    xorl %edi, %edi\n"         // bsdthread_terminate(0, 0, 0, 0)
    "    xorl %esi, %esi\n"
    "    xorl %edx, %edx\n"
    "    xorl %r10d, %r10d\n"
    "    movl $0x2000169, %eax\n"
    "    syscall\n"
    "    ud2\n"

    // rdi handler, rsi infostyle, rdx signal, rcx &siginfo, r8 &ucontext,
    // r9 token: call the handler, then sigreturn(uctx, infostyle, token).
    ".globl _sig_tramp\n"
    "_sig_tramp:\n"
    "    movq %rsp, _tramp_sp(%rip)\n"
    "    movq %rsi, _tramp_style(%rip)\n"
    "    movq %rdi, %rax\n"
    "    movq %rsi, %r12\n"
    "    movq %r8, %r13\n"
    "    movq %r9, %r14\n"
    "    movq %rdx, %rdi\n"
    "    movq %rcx, %rsi\n"
    "    movq %r8, %rdx\n"
    "    subq $8, %rsp\n"
    "    callq *%rax\n"
    "    movq %r13, %rdi\n"
    "    movq %r12, %rsi\n"
    "    movq %r14, %rdx\n"
    "    movl $0x20000b8, %eax\n"
    "    syscall\n"
    "    ud2\n"

    ".globl _fault_here\n"
    ".globl _fault_after\n"
    "_fault_here:\n"
    "    movl $0x10, %eax\n"
    "    movl $7, (%rax)\n"
    "_fault_after:\n"
    "    ret\n");

struct ret {
    i64 x0, x1;
    int carry;
};

enum { BSD = 0x2000000, MACH = 0x1000000, MDEP = 0x3000000 };

static struct ret sys6(i64 n, i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5) {
    struct ret r;
    r.x0 = raw(BSD | n, a0, a1, a2, a3, a4, a5, 0, 0);
    r.x1 = ret_rdx;
    r.carry = ret_carry;
    return r;
}

static i64 sys(i64 n, i64 a0, i64 a1, i64 a2) { return sys6(n, a0, a1, a2, 0, 0, 0).x0; }

// A Mach trap: class 1, the kern_return_t (or value) in rax.
static i64 trap(i64 n, i64 a0, i64 a1, i64 a2, i64 a3) {
    return raw(MACH | n, a0, a1, a2, a3, 0, 0, 0, 0);
}

static u64 slen(const char *s) {
    u64 n = 0;
    while (s[n])
        n++;
    return n;
}

static void out(const char *s) { sys(4, 1, (i64)s, (i64)slen(s)); }

static void num(u64 v) {
    char b[24];
    int i = 23;
    b[i] = 0;
    do {
        b[--i] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    out(b + i);
}

static void kv(const char *k, u64 v) {
    out(k);
    out("=");
    num(v);
    out("\n");
}

static void ks(const char *k, const char *v) {
    out(k);
    out("=");
    out(v);
    out("\n");
}

static int prefix(const char *s, const char *p) {
    while (*p)
        if (*s++ != *p++)
            return 0;
    return 1;
}

static int same(const char *a, const char *b) {
    while (*a && *a == *b)
        a++, b++;
    return *a == *b;
}

#include "psynch.h"

enum {
    SYS_exit = 1, SYS_fork = 2, SYS_read = 3, SYS_write = 4, SYS_open = 5,
    SYS_close = 6, SYS_wait4 = 7, SYS_getpid = 20, SYS_kill = 37, SYS_pipe = 42,
    SYS_execve = 59, SYS_posix_spawn = 244,
    SYS_sigaction = 46, SYS_sigprocmask = 48, SYS_munmap = 73,
    SYS_getrlimit = 194, SYS_mmap = 197, SYS_sysctl = 202,
    SYS_sysctlbyname = 274, SYS_semwait_signal = 334, SYS_stat64 = 338,
    SYS_fstat64 = 339, SYS_getdirentries64 = 344, SYS_bsdthread_create = 360,
    SYS_bsdthread_register = 366, SYS_ulock_wake = 516,
};

// The commpage: `_COMM_PAGE64_BASE_ADDRESS` and the fields read here.
#define COMMPAGE ((volatile u8 *)0x00007fffffe00000UL)

// mach_absolute_time, as libsyscall computes it: the time-stamp counter
// scaled by what the commpage says.
static u64 nanotime(void) {
    volatile u8 *cp = COMMPAGE;
    for (;;) {
        u32 gen = *(volatile u32 *)(cp + 0x68);
        if (!gen)
            continue;
        u32 lo, hi;
        __asm__ volatile("lfence\n\trdtsc\n\tlfence" : "=a"(lo), "=d"(hi));
        u64 ticks = (((u64)hi << 32) | lo) - *(volatile u64 *)(cp + 0x50);
        ticks <<= *(volatile u32 *)(cp + 0x5c) & 63;
        u64 scale = *(volatile u32 *)(cp + 0x58);
        u64 ns = (u64)(((unsigned __int128)ticks * scale) >> 32) + *(volatile u64 *)(cp + 0x60);
        if (gen == *(volatile u32 *)(cp + 0x68))
            return ns;
    }
}

// 1 ms, the way usleep sleeps.
static void nap(void) { sys6(SYS_semwait_signal, 0, 0, 1, 1, 0, 1000000); }

static volatile int sig_seen, sig_signo;
static volatile u64 sig_mcsize, sig_addr, sig_trapno, sig_vaddr, sig_code;

static void on_signal(int sig, u8 *info, u8 *uctx) {
    u8 *mc = *(u8 **)(uctx + 48);
    sig_seen = sig;
    sig_signo = *(int *)info;
    sig_mcsize = *(u64 *)(uctx + 40);
    if (sig == 11) {
        sig_code = (u64) * (int *)(info + 8);
        sig_addr = *(u64 *)(info + 24);
        sig_trapno = *(u16 *)mc;
        sig_vaddr = *(u64 *)(mc + 8);
        // Past the store: rip is the seventeenth word of the thread state.
        *(u64 *)(mc + 16 + 16 * 8) = (u64)fault_after;
    }
    // A register the interrupted code doesn't expect to change.
    __asm__ volatile("pxor %%xmm6, %%xmm6" : : : "xmm6");
}

int main(int argc, char **argv, char **envp, char **apple) {
    (void)envp;
    int fails = 0;
    char buf[1024];

    kv("argc", (u64)argc);
    ks("argv1", argc > 1 ? argv[1] : "");
    ks("apple0", apple[0]);
    int munge = 0, pagesz = 0;
    for (char **a = apple; *a; a++) {
        if (prefix(*a, "ptr_munge="))
            munge = 1;
        // main_stack=<top>,<size>,<guard>,<guard size>: 4 KiB pages.
        if (prefix(*a, "main_stack=")) {
            u64 n = slen(*a);
            pagesz = n > 7 && same(*a + n - 7, ",0x1000");
        }
    }
    kv("ptr_munge", (u64)munge);
    kv("stack_guard_page", (u64)pagesz);

    // sysctl {CTL_KERN, KERN_OSTYPE}, {CTL_HW, HW_MACHINE}: what uname reads.
    int mib[2] = {1, 1};
    u64 len = sizeof buf;
    struct ret r = sys6(SYS_sysctl, (i64)mib, 2, (i64)buf, (i64)&len, 0, 0);
    ks("ostype", r.carry ? "?" : buf);
    mib[0] = 6;
    len = sizeof buf;
    r = sys6(SYS_sysctl, (i64)mib, 2, (i64)buf, (i64)&len, 0, 0);
    ks("machine", r.carry ? "?" : buf);
    u64 page = 0;
    len = sizeof page;
    r = sys6(SYS_sysctlbyname, (i64)"hw.pagesize", 11, (i64)&page, (i64)&len, 0, 0);
    kv("pagesize", r.carry ? 0 : page);
    int ncpu = 0;
    len = sizeof ncpu;
    r = sys6(SYS_sysctlbyname, (i64)"hw.ncpu", 7, (i64)&ncpu, (i64)&len, 0, 0);
    r = sys6(SYS_sysctlbyname, (i64)"no.such.name", 12, (i64)&page, (i64)&len, 0, 0);
    kv("sysctl_unknown_errno", r.carry ? (u64)r.x0 : 0);

    kv("pid", (u64)sys(SYS_getpid, 0, 0, 0));

    // The commpage: its signature, version, page shift and CPU count.
    volatile u8 *cp = COMMPAGE;
    kv("commpage", (u64)(prefix((const char *)cp, "commpage 64-bit") &&
                         *(volatile u16 *)(cp + 0x1e) >= 13 && cp[0x4e] == 12));
    kv("commpage_ncpus", (u64)(cp[0x22] >= 1 && cp[0x22] == (u8)ncpu));
    // SSE2 and 64-bit, at least.
    kv("commpage_caps", (u64)((*(volatile u64 *)(cp + 0x10) & 0x204) == 0x204));

    // A file: open, read, fstat64, close; stat64 by path.
    r = sys6(SYS_open, (i64)"/etc/darwin-probe", 0, 0, 0, 0, 0);
    if (r.carry) {
        fails++;
    } else {
        int fd = (int)r.x0;
        i64 n = sys(SYS_read, fd, (i64)buf, 64);
        if (n > 0 && buf[n - 1] == '\n')
            n--;
        buf[n > 0 ? n : 0] = 0;
        ks("read", buf);
        u8 st[144];
        r = sys6(SYS_fstat64, fd, (i64)st, 0, 0, 0, 0);
        kv("fstat_size", r.carry ? 0 : *(u64 *)(st + 96));
        kv("fstat_mode", r.carry ? 0 : *(u16 *)(st + 4));
        sys(SYS_close, fd, 0, 0);
    }
    u8 st[144];
    r = sys6(SYS_stat64, (i64)"/etc/darwin-probe", (i64)st, 0, 0, 0, 0);
    kv("stat_size", r.carry ? 0 : *(u64 *)(st + 96));
    r = sys6(SYS_open, (i64)"/no/such/file", 0, 0, 0, 0, 0);
    kv("enoent", r.carry ? (u64)r.x0 : 0);

    // A directory, read the way libc's readdir does.
    r = sys6(SYS_open, (i64)"/probe-dir", 0x100000 /* O_DIRECTORY */, 0, 0, 0, 0);
    if (!r.carry) {
        int fd = (int)r.x0;
        int seen = 0;
        u64 base = 0;
        for (;;) {
            i64 n = sys6(SYS_getdirentries64, fd, (i64)buf, sizeof buf, (i64)&base, 0, 0).x0;
            if (n <= 0)
                break;
            for (i64 at = 0; at < n;) {
                u16 reclen = *(u16 *)(buf + at + 16);
                const char *name = buf + at + 21;
                if (same(name, "alpha"))
                    seen |= 1;
                if (same(name, "beta"))
                    seen |= 2;
                if (same(name, "."))
                    seen |= 4;
                at += reclen;
            }
        }
        kv("dirents", (u64)seen);
        sys(SYS_close, fd, 0, 0);
    }

    // syscall(2), the indirect call: the number in rdi, and mmap's sixth
    // argument (the file offset) on the stack.
    r = sys6(SYS_open, (i64)"/etc/darwin-pages", 0, 0, 0, 0, 0);
    if (!r.carry) {
        int fd = (int)r.x0;
        i64 at = raw(BSD, SYS_mmap, 0, 0x1000, 1 /* PROT_READ */, 2 /* MAP_PRIVATE */, fd,
                     0x1000, 0);
        kv("indirect_stack_arg", (u64)(!ret_carry && *(char *)at == 's'));
        sys(SYS_close, fd, 0, 0);
    }

    // Mach: the task's own port, a fresh one, the clock's units.
    i64 task = trap(28, 0, 0, 0, 0);
    kv("task_self", (u64)task);
    kv("reply_port_ok", (u64)(trap(26, 0, 0, 0, 0) != 0));
    u32 tb[2] = {0, 0};
    kv("timebase_kr", (u64)trap(89, (i64)tb, 0, 0, 0));
    kv("timebase", (u64)tb[0] * 1000 + tb[1]);

    // The clock, read from the commpage: it agrees with the kernel's, and
    // it moves while the program only computes.
    u64 t0 = nanotime();
    u64 kt = (u64)trap(3, 0, 0, 0, 0);
    u64 t1 = nanotime();
    u64 apart = kt > t0 ? kt - t0 : t0 - kt;
    kv("abstime_monotonic", (u64)(t1 >= t0 && t0 > 0));
    kv("abstime_agrees", (u64)(apart < 2000000000UL));
    u64 spins = 0;
    while (nanotime() < t1 + 2000000 && spins < 400000000UL)
        spins++;
    kv("abstime_advances", (u64)(nanotime() >= t1 + 2000000));
    ks("clock", *(volatile u32 *)(cp + 0x58) ? "tsc" : "coarse");

    // The TSD base: machine-dependent call 3 sets gs base.
    u64 *tsd = (u64 *)((u64)(buf + 64) & ~(u64)7);
    tsd[0] = 0x1122334455667788UL;
    i64 sel = raw(MDEP | 3, (i64)tsd, 0, 0, 0, 0, 0, 0, 0);
    u64 gs0;
    __asm__ volatile("movq %%gs:0, %0" : "=r"(gs0));
    kv("tsd", (u64)(sel == 0x0f && gs0 == tsd[0]));
    // An empty slot of the table: KERN_INVALID_ARGUMENT.
    kv("machdep_unknown", (u64)raw(MDEP | 2, 0, 0, 0, 0, 0, 0, 0, 0));

    // Memory: 4 KiB pages; mach_vm_allocate too.
    r = sys6(SYS_mmap, 0, 0x3000, 3, 0x1002 /* MAP_ANON|MAP_PRIVATE */, -1, 0);
    if (r.carry) {
        kv("mmap", 0);
    } else {
        char *p = (char *)r.x0;
        p[0] = 'x';
        p[0x2fff] = 'y';
        kv("mmap_aligned", (u64)((r.x0 & 0xfff) == 0 && p[0] == 'x'));
        // The middle page alone goes: its neighbours stay.
        int ok = !sys6(SYS_munmap, r.x0 + 0x1000, 0x1000, 0, 0, 0, 0).carry;
        kv("munmap_page", (u64)(ok && p[0] == 'x' && p[0x2fff] == 'y'));
    }
    u64 va = 0;
    i64 kr = trap(10, task, (i64)&va, 0x3000, 1 /* ANYWHERE */);
    kv("vm_allocate_kr", (u64)kr);
    if (kr == 0) {
        *(volatile char *)(va + 0x2fff) = 1;
        kv("vm_aligned", (u64)((va & 0xfff) == 0));
        kv("vm_deallocate_kr", (u64)trap(12, task, (i64)va, 0x3000, 0));
    }

    // Two descriptors back in rax and rdx.
    r = sys6(SYS_pipe, 0, 0, 0, 0, 0, 0);
    int rd = (int)r.x0, wr = (int)r.x1;
    if (!r.carry) {
        sys(SYS_write, wr, (i64)"abc", 3);
        i64 n = sys(SYS_read, rd, (i64)buf, sizeof buf);
        kv("pipe", (u64)(n == 3 && buf[0] == 'a' && buf[2] == 'c' && rd != wr));
    }

    // fork: the child is told by rdx, the parent gets the child's ID.
    r = sys6(SYS_fork, 0, 0, 0, 0, 0, 0);
    if (!r.carry && r.x1 == 1) {
        sys(SYS_write, wr, (i64)"c", 1);
        sys(SYS_exit, 7, 0, 0);
    }
    if (!r.carry) {
        int status = 0;
        i64 child = r.x0, second = r.x1;
        i64 got = sys6(SYS_wait4, child, (i64)&status, 0, 0, 0, 0).x0;
        i64 n = sys(SYS_read, rd, (i64)buf, 1);
        kv("fork", (u64)(child > 0 && second == 0 && got == child && (status >> 8) == 7 &&
                         n == 1 && buf[0] == 'c'));
    }

    // A thread, started the way libpthread's are: registered entries, a
    // stack and a pthread_t of the program's making.
    u32 reg[16] = {0};
    reg[6] = 64; // tsd_offset
    reg[8] = 24; // mach_thread_self_offset, in the TSD
    r = sys6(SYS_bsdthread_register, (i64)thread_entry, (i64)thread_entry, 256, (i64)reg, 64, 0);
    kv("bsdthread_register", (u64)(!r.carry && r.x0 != 0));
    r = sys6(SYS_mmap, 0, 0x10000, 3, 0x1002, -1, 0);
    if (!r.carry) {
        u64 pthread = (u64)r.x0 + 0x10000 - 256;
        ((u64 *)(pthread + 64))[0] = 0xfeedf00dUL;
        r = sys6(SYS_bsdthread_create, 0x1111, 0x2222, (i64)pthread, (i64)pthread,
                 0x01000000 /* PTHREAD_START_CUSTOM */, 0);
        for (int i = 0; i < 5000 && !t_done; i++)
            nap();
        kv("thread", (u64)(!r.carry && (u64)r.x0 == pthread && t_done && t_self == pthread &&
                           t_func == 0x1111 && t_arg == 0x2222 && t_stack == pthread &&
                           t_sp == pthread && (t_flags & 0x10000000) && t_port != 0 &&
                           t_tsd_port == t_port && t_gs0 == 0xfeedf00dUL));
        // The main thread's own TSD is as it was.
        __asm__ volatile("movq %%gs:0, %0" : "=r"(gs0));
        kv("tsd_kept", (u64)(gs0 == tsd[0]));
    }

    // Signals: a handler through the program's trampoline, and back by
    // sigreturn with every register as it was.
    // (Stored field by field: a constant initializer would hold pointers
    // for a dynamic linker to fix up, and the stand-in fixes up nothing.)
    volatile struct {
        u64 handler, tramp;
        u32 mask;
        int flags;
    } act;
    act.handler = (u64)on_signal;
    act.tramp = (u64)sig_tramp;
    act.mask = 0;
    act.flags = 0x40 | 0x400; // SA_SIGINFO | SA_VALIDATE_SIGRETURN_FROM_SIGTRAMP
    r = sys6(SYS_sigaction, 30, (i64)&act, 0, 0, 0, 0);
    int ok = !r.carry;
    r = sys6(SYS_sigaction, 11, (i64)&act, 0, 0, 0, 0);
    kv("sigaction", (u64)(ok && !r.carry));
    u64 x6 = 0x0123456789abcdefUL, x6after = 0;
    __asm__ volatile("movq %0, %%xmm6" : : "r"(x6) : "xmm6");
    r = sys6(SYS_kill, sys(SYS_getpid, 0, 0, 0), 30, 1, 0, 0, 0);
    __asm__ volatile("movq %%xmm6, %0" : "=r"(x6after) : : "xmm6");
    kv("signal", (u64)(!r.carry && sig_seen == 30 && sig_signo == 30));
    kv("signal_frame", (u64)((sig_mcsize == 712 || sig_mcsize == 1032) &&
                             (tramp_sp & 15) == 8 && tramp_style == 30));
    kv("sigreturn_fpu", (u64)(x6after == x6));
    sig_seen = 0;
    fault_here();
    kv("segv", (u64)(sig_seen == 11 && sig_addr == 0x10 && sig_trapno == 14 &&
                     sig_vaddr == 0x10));
    kv("segv_code", sig_code);

    // SIGUSR1 is 30 on Darwin: bit 29 of the 32-bit set.
    u32 set = 1u << 29, cur = 0;
    sys6(SYS_sigprocmask, 1 /* SIG_BLOCK */, (i64)&set, 0, 0, 0, 0);
    sys6(SYS_sigprocmask, 1, 0, (i64)&cur, 0, 0, 0);
    kv("sigmask", (u64)cur);

    u64 rl[2] = {0, 0};
    r = sys6(SYS_getrlimit, 8 /* RLIMIT_NOFILE */, (i64)rl, 0, 0, 0, 0);
    kv("rlimit_nofile_ok", (u64)(!r.carry && rl[0] > 0));

    // Nobody waits there: ENOENT.
    u32 word = 0;
    r = sys6(SYS_ulock_wake, 1, (i64)&word, 0, 0, 0, 0);
    kv("ulock_wake", r.carry ? (u64)r.x0 : 0);
    psynch();

    // posix_spawn: the child is another image (it prints its own line),
    // the caller goes on once it runs.
    char *child_argv[2];
    child_argv[0] = "/bin/static";
    child_argv[1] = 0;
    char *no_env[1];
    no_env[0] = 0;
    int spawned = 0;
    r = sys6(SYS_posix_spawn, (i64)&spawned, (i64)child_argv[0], 0, (i64)child_argv,
             (i64)no_env, 0);
    if (!r.carry) {
        int status = -1;
        i64 got = sys6(SYS_wait4, spawned, (i64)&status, 0, 0, 0, 0).x0;
        kv("spawn", (u64)(spawned > 0 && got == spawned && status == 0));
    }

    // A program that isn't there: the caller is told, and no child stays.
    r = sys6(SYS_posix_spawn, (i64)&spawned, (i64)"/no/such/file", 0, (i64)child_argv,
             (i64)no_env, 0);
    kv("spawn_enoent", r.carry ? (u64)r.x0 : 0);
    r = sys6(SYS_wait4, -1, 0, 1 /* WNOHANG */, 0, 0, 0);
    kv("no_child_errno", r.carry ? (u64)r.x0 : 0);

    out("hello from darwin\n");
    if (fails)
        return fails;
    // execve: this process becomes that image, whose exit code is the
    // test's.
    sys6(SYS_execve, (i64)child_argv[0], (i64)child_argv, (i64)no_env, 0, 0, 0);
    return 98;
}
