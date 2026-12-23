// Pointer authentication as an arm64 Linux process has it
// (arch/arm64/kernel/pointer_auth.c): a process told of it (HWCAP_PACA)
// has keys of its own, new at each execve, kept by fork and by threads;
// prctl makes new ones and turns address keys off and on; a tracer reads
// the mask of a pointer's code, the keys and which are enabled; a pointer
// that fails its authentication is SIGILL on a CPU with FEAT_FPAC, and a
// function built with -mbranch-protection=pac-ret doesn't return through a
// return address somebody changed.
//
// On a CPU without it (and on any other architecture) there is nothing to
// check but that the kernel says so. Passes on real arm64 Linux, with the
// feature or without; `pauth told` says which (what the kernel told the
// process, and its enabled keys).
#define _GNU_SOURCE
#include <stdio.h>

#ifndef __aarch64__
int main(void) {
    puts("PASS");
    return 0;
}
#else
#include <elf.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef HWCAP_CPUID
#define HWCAP_CPUID (1UL << 11)
#endif
#ifndef HWCAP_PACA
#define HWCAP_PACA (1UL << 30)
#endif
#ifndef HWCAP_PACG
#define HWCAP_PACG (1UL << 31)
#endif
#ifndef PR_PAC_RESET_KEYS
#define PR_PAC_RESET_KEYS 54
#endif
#ifndef PR_PAC_APIAKEY
#define PR_PAC_APIAKEY (1UL << 0)
#define PR_PAC_APIBKEY (1UL << 1)
#define PR_PAC_APDAKEY (1UL << 2)
#define PR_PAC_APDBKEY (1UL << 3)
#define PR_PAC_APGAKEY (1UL << 4)
#endif
#ifndef PR_PAC_SET_ENABLED_KEYS
#define PR_PAC_SET_ENABLED_KEYS 60
#define PR_PAC_GET_ENABLED_KEYS 61
#endif
#ifndef NT_ARM_PAC_MASK
#define NT_ARM_PAC_MASK 0x406
#endif
#ifndef NT_ARM_PACA_KEYS
#define NT_ARM_PACA_KEYS 0x407
#define NT_ARM_PACG_KEYS 0x408
#endif
#ifndef NT_ARM_PAC_ENABLED_KEYS
#define NT_ARM_PAC_ENABLED_KEYS 0x40a
#endif
#ifndef ILL_ILLOPN
#define ILL_ILLOPN 2
#endif

typedef uint64_t u64;

static int fails;
#define CHECK(c)                                                  \
    do {                                                          \
        if (!(c)) {                                               \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            fails++;                                              \
        }                                                         \
    } while (0)

// The instructions, one a function each (by their encodings: the assembler
// needn't know them), after a landing pad for where indirect branches are
// checked (BTI; nothing elsewhere). x0 the pointer, x1 the modifier.
u64 pac_ia(u64 p, u64 m);
u64 pac_ib(u64 p, u64 m);
u64 pac_da(u64 p, u64 m);
u64 pac_db(u64 p, u64 m);
u64 aut_ia(u64 p, u64 m);
u64 aut_ib(u64 p, u64 m);
u64 aut_da(u64 p, u64 m);
u64 aut_db(u64 p, u64 m);
u64 xpac_i(u64 p);
u64 xpac_d(u64 p);
u64 pac_ga(u64 v, u64 m);
u64 isar1(void);
u64 isar2(void);
__asm__(".text\n"
        ".macro fn name, word\n"
        ".globl \\name\n"
        ".type \\name, %function\n"
        "\\name:\n"
        "    .inst 0xd503245f\n" // bti c
        "    .inst \\word\n"
        "    ret\n"
        ".endm\n"
        "fn pac_ia, 0xdac10020\n"
        "fn pac_ib, 0xdac10420\n"
        "fn pac_da, 0xdac10820\n"
        "fn pac_db, 0xdac10c20\n"
        "fn aut_ia, 0xdac11020\n"
        "fn aut_ib, 0xdac11420\n"
        "fn aut_da, 0xdac11820\n"
        "fn aut_db, 0xdac11c20\n"
        "fn xpac_i, 0xdac143e0\n"
        "fn xpac_d, 0xdac147e0\n"
        "fn pac_ga, 0x9ac13000\n"
        // mrs x0, id_aa64isar1_el1; mrs x0, id_aa64isar2_el1 (the kernel
        // answers them for a process).
        "fn isar1, 0xd5380620\n"
        "fn isar2, 0xd5380640\n");

typedef u64 (*op)(u64, u64);
static const op PAC[4] = {pac_ia, pac_ib, pac_da, pac_db};
static const op AUT[4] = {aut_ia, aut_ib, aut_da, aut_db};

// Addresses to sign (a code is few bits: no one pointer's is relied on to
// differ from another's, eight are) and a modifier for each.
#define N 8
static u64 sample(int i) { return 0x0000123456780000UL + (u64)i * 0x1010; }
static u64 modifier(int i) { return 0x9e3779b97f4a7c15UL * (u64)(i + 1); }

// What key `k` makes of the samples.
static void sign_all(int k, u64 out[N]) {
    for (int i = 0; i < N; i++)
        out[i] = PAC[k](sample(i), modifier(i));
}

static int same(const u64 a[N], const u64 b[N]) { return memcmp(a, b, N * sizeof(u64)) == 0; }

// Whether key `k` signs at all (some sample's pointer changes).
static int signs(int k) {
    u64 s[N];
    sign_all(k, s);
    for (int i = 0; i < N; i++)
        if (s[i] != sample(i))
            return 1;
    return 0;
}

// prctl's pointer-authentication options, every argument a long (the
// library's takes them through `...`, where a bare 0 is an int).
static long pac(long option, unsigned long a, unsigned long b, unsigned long c, unsigned long d) {
    return prctl(option, a, b, c, d);
}

// A system call with no library around it.
static long raw(long nr, long a, long b, long c) {
    register long x8 __asm__("x8") = nr;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    register long x3 __asm__("x3") = 0;
    register long x4 __asm__("x4") = 0;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2), "r"(x3), "r"(x4) : "memory");
    return x0;
}

// Functions that sign their return addresses.
#define PAC_RET __attribute__((target("branch-protection=pac-ret"), noinline))

PAC_RET static u64 fib(u64 n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

static volatile u64 sink;
__attribute__((noinline)) static void touch(u64 v) { sink = v; }

// Whether the return addresses such functions keep on the stack are signed
// (a code in bits 54 to 48, which a user address has clear): of `depth`
// frames, each signed for another stack pointer, so that no one code's
// being zero by chance counts.
PAC_RET static int returns_signed(int depth) {
    volatile u64 *frame = __builtin_frame_address(0);
    touch(depth);
    int here = (frame[1] & 0x007f000000000000UL) != 0;
    return depth ? returns_signed(depth - 1) | here : here;
}

// Returns through a return address somebody changed: a bit of its code
// (the highest, bit 54, which is one however wide addresses are), so that
// it is no chance whether the authentication fails.
PAC_RET static void smash(void) {
    volatile u64 *frame = __builtin_frame_address(0);
    touch(frame[1]);
    frame[1] ^= 1UL << 54;
}

static int wait_for(pid_t pid) {
    int st = -1;
    if (waitpid(pid, &st, 0) != pid)
        return -1;
    return st;
}

static u64 thread_ia[N], thread_ga;
static void *thread_main(void *arg) {
    (void)arg;
    sign_all(0, thread_ia);
    thread_ga = pac_ga(sample(1), modifier(1));
    return NULL;
}

static void on_fault(int sig, siginfo_t *info, void *uc) {
    (void)uc;
    // An authentication that failed, at the instruction (the function's
    // second).
    int right = sig == SIGILL && info->si_code == ILL_ILLOPN && info->si_addr == (char *)aut_ia + 4;
    raw(SYS_exit_group, right ? 42 : 43, 0, 0);
}

// A program this one became (execve): its keys are new, all enabled.
static int after_exec(int argc, char **argv) {
    if (argc != 2 + N)
        return 50;
    u64 before[N], now[N];
    for (int i = 0; i < N; i++)
        before[i] = strtoull(argv[2 + i], NULL, 16);
    sign_all(0, now);
    if (same(before, now))
        return 51;
    if (pac(PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0) != 0xf)
        return 52;
    if (!signs(0) || !signs(1) || !signs(2) || !signs(3))
        return 53;
    return fib(12) == 144 ? 0 : 54;
}

// PTRACE_GETREGSET or PTRACE_SETREGSET of regset `note`.
static long regset(int request, pid_t pid, long note, struct iovec *iov) {
    return ptrace(request, pid, (void *)note, iov);
}

// What a tracer finds of a stopped child of ours, and changes.
static void trace(void) {
    u64 ia[N], ib[N];
    sign_all(0, ia);
    sign_all(1, ib);
    pid_t pid = fork();
    if (pid == 0) {
        // DB off, for the tracer to see and turn back on.
        if (pac(PR_PAC_SET_ENABLED_KEYS, PR_PAC_APDBKEY, 0, 0, 0) != 0)
            _exit(100);
        ptrace(PTRACE_TRACEME, 0, NULL, NULL);
        raise(SIGSTOP);
        // What the tracer left: bit 0, every key enabled; bit 1, the A
        // key as it was; bit 2, the B key as it was.
        u64 a[N], b[N];
        sign_all(0, a);
        sign_all(1, b);
        int on = pac(PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0) == 0xf;
        _exit(on | same(a, ia) << 1 | same(b, ib) << 2);
    }
    int st = wait_for(pid);
    CHECK(WIFSTOPPED(st) && WSTOPSIG(st) == SIGSTOP);

    // The mask of a code: the same for data and instruction pointers
    // (every user address has a tag byte), and all a signature changes.
    u64 mask[2] = {0, 0};
    struct iovec iov = {mask, sizeof mask};
    CHECK(regset(PTRACE_GETREGSET, pid, NT_ARM_PAC_MASK, &iov) == 0);
    CHECK(iov.iov_len == sizeof mask);
    CHECK(mask[0] != 0 && mask[0] == mask[1]);
    CHECK((mask[0] & 0xff80ffffffffffffUL) == 0);
    for (int k = 0; k < 4; k++)
        for (int i = 0; i < N; i++)
            CHECK(((PAC[k](sample(i), modifier(i)) ^ sample(i)) & ~mask[0]) == 0);
    // Read-only.
    iov.iov_len = sizeof mask;
    CHECK(regset(PTRACE_SETREGSET, pid, NT_ARM_PAC_MASK, &iov) == -1);

    // Which keys are enabled: the child's, then all of them again.
    u64 enabled = ~0UL;
    iov.iov_base = &enabled;
    iov.iov_len = sizeof enabled;
    CHECK(regset(PTRACE_GETREGSET, pid, NT_ARM_PAC_ENABLED_KEYS, &iov) == 0);
    CHECK(iov.iov_len == sizeof enabled);
    CHECK(enabled == (PR_PAC_APIAKEY | PR_PAC_APIBKEY | PR_PAC_APDAKEY));
    enabled = 1UL << 9;
    iov.iov_len = sizeof enabled;
    CHECK(regset(PTRACE_SETREGSET, pid, NT_ARM_PAC_ENABLED_KEYS, &iov) == -1 && errno == EINVAL);
    enabled = 0xf;
    iov.iov_len = sizeof enabled;
    CHECK(regset(PTRACE_SETREGSET, pid, NT_ARM_PAC_ENABLED_KEYS, &iov) == 0);

    // The keys themselves (a kernel built for checkpoint and restore has
    // them; another says EINVAL): the B instruction key replaced.
    unsigned __int128 keys[4], generic = 0;
    int want = 1 | 2 | 4;
    iov.iov_base = keys;
    iov.iov_len = sizeof keys;
    if (regset(PTRACE_GETREGSET, pid, NT_ARM_PACA_KEYS, &iov) == 0) {
        CHECK(iov.iov_len == sizeof keys);
        CHECK(keys[0] != keys[1] && keys[2] != keys[3]);
        keys[1] ^= 0x5a5a;
        iov.iov_len = sizeof keys;
        CHECK(regset(PTRACE_SETREGSET, pid, NT_ARM_PACA_KEYS, &iov) == 0);
        want = 1 | 2;
        iov.iov_base = &generic;
        iov.iov_len = sizeof generic;
        CHECK(regset(PTRACE_GETREGSET, pid, NT_ARM_PACG_KEYS, &iov) == 0);
        CHECK(iov.iov_len == sizeof generic && generic != 0);
        iov.iov_len = sizeof generic;
        CHECK(regset(PTRACE_SETREGSET, pid, NT_ARM_PACG_KEYS, &iov) == 0);
    } else {
        CHECK(errno == EINVAL);
    }
    CHECK(ptrace(PTRACE_CONT, pid, NULL, NULL) == 0);
    st = wait_for(pid);
    CHECK(WIFEXITED(st));
    if (WEXITSTATUS(st) != want) {
        printf("FAIL the traced child left with %d, not %d\n", WEXITSTATUS(st), want);
        fails++;
    }
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "exec"))
        return after_exec(argc, argv);
    setvbuf(stdout, NULL, _IONBF, 0);
    // `pauth told`: what the kernel told this process, and no check (for
    // whoever runs it to know which of the two it checks).
    if (argc > 1 && !strcmp(argv[1], "told")) {
        unsigned long cap = getauxval(AT_HWCAP);
        printf("paca=%d pacg=%d enabled=%#x\n", (cap & HWCAP_PACA) != 0, (cap & HWCAP_PACG) != 0,
               pac(PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0));
        return 0;
    }

    if (!(getauxval(AT_HWCAP) & HWCAP_PACA)) {
        // Not told of it: the kernel says so, and nothing signs.
        CHECK(pac(PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0) == -1 && errno == EINVAL);
        CHECK(pac(PR_PAC_RESET_KEYS, 0, 0, 0, 0) == -1 && errno == EINVAL);
        CHECK(fib(12) == 144);
        if (!fails)
            puts("PASS");
        return fails != 0;
    }

    // /proc/cpuinfo says what the auxiliary vector does.
    char info[8192];
    FILE *f = fopen("/proc/cpuinfo", "r");
    size_t got = f ? fread(info, 1, sizeof info - 1, f) : 0;
    info[got] = 0;
    if (f)
        fclose(f);
    CHECK(strstr(info, " paca") != NULL);
    int generic = (getauxval(AT_HWCAP) & HWCAP_PACG) != 0;
    CHECK((strstr(info, " pacg") != NULL) == generic);

    // Every key signs, and what it signed is authentic. A signature is in
    // the bits between the address and the tag byte: the tag stays.
    u64 sig[4][N];
    for (int k = 0; k < 4; k++) {
        CHECK(signs(k));
        sign_all(k, sig[k]);
        for (int i = 0; i < N; i++) {
            u64 p = sample(i), m = modifier(i), s = sig[k][i];
            CHECK(((s ^ p) & 0xff80000000000000UL) == 0);
            CHECK(AUT[k](s, m) == p);
            CHECK((k < 2 ? xpac_i(s) : xpac_d(s)) == p);
            u64 tagged = p | 0x5aUL << 56;
            u64 t = PAC[k](tagged, m);
            CHECK(t >> 56 == 0x5a && AUT[k](t, m) == tagged);
        }
    }
    CHECK(!same(sig[0], sig[1]) && !same(sig[2], sig[3]));
    u64 code = pac_ga(sample(1), modifier(1));
    if (generic) {
        CHECK((code & 0xffffffff) == 0 && code != 0);
        CHECK(code == pac_ga(sample(1), modifier(1)));
        CHECK(code != pac_ga(sample(1), modifier(2)));
    }

    // Signed return addresses: the compiler's, with the A key.
    CHECK(returns_signed(8));
    CHECK(fib(20) == 6765);

    // The keys are the process's: a fork's child signs as its parent, and
    // so does another thread.
    pid_t pid = fork();
    if (pid == 0) {
        u64 s[N];
        for (int k = 0; k < 4; k++) {
            sign_all(k, s);
            if (!same(s, sig[k]))
                _exit(1);
        }
        _exit(pac_ga(sample(1), modifier(1)) == code ? 0 : 2);
    }
    CHECK(wait_for(pid) == 0);
    pthread_t th;
    CHECK(pthread_create(&th, NULL, thread_main, NULL) == 0);
    pthread_join(th, NULL);
    CHECK(same(thread_ia, sig[0]) && thread_ga == code);

    // prctl: which address keys are enabled. One turned off leaves
    // pointers as they are; a fork keeps the setting.
    CHECK(pac(PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0) == 0xf);
    CHECK(pac(PR_PAC_SET_ENABLED_KEYS, PR_PAC_APDAKEY | PR_PAC_APDBKEY, PR_PAC_APDAKEY, 0, 0) == 0);
    CHECK(pac(PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0) == 0x7);
    CHECK(!signs(3) && signs(2) && signs(0) && signs(1));
    CHECK(aut_db(sample(0), 1) == sample(0));
    pid = fork();
    if (pid == 0)
        _exit(pac(PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0) == 0x7 && !signs(3) ? 0 : 1);
    CHECK(wait_for(pid) == 0);
    CHECK(pac(PR_PAC_SET_ENABLED_KEYS, PR_PAC_APDBKEY, PR_PAC_APDBKEY, 0, 0) == 0);
    CHECK(pac(PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0) == 0xf);
    u64 again[N];
    sign_all(3, again);
    CHECK(same(again, sig[3]));
    // A key enabled that isn't named, the generic key, arguments past the
    // last.
    CHECK(pac(PR_PAC_SET_ENABLED_KEYS, PR_PAC_APIAKEY, PR_PAC_APIAKEY | PR_PAC_APIBKEY, 0, 0) == -1 &&
          errno == EINVAL);
    CHECK(pac(PR_PAC_SET_ENABLED_KEYS, PR_PAC_APGAKEY, 0, 0, 0) == -1 && errno == EINVAL);
    CHECK(pac(PR_PAC_SET_ENABLED_KEYS, PR_PAC_APDBKEY, 0, 1, 0) == -1 && errno == EINVAL);
    CHECK(pac(PR_PAC_GET_ENABLED_KEYS, 1, 0, 0, 0) == -1 && errno == EINVAL);
    CHECK(pac(PR_PAC_RESET_KEYS, 1UL << 5, 0, 0, 0) == -1 && errno == EINVAL);
    CHECK(pac(PR_PAC_RESET_KEYS, PR_PAC_APDAKEY, 1, 0, 0) == -1 && errno == EINVAL);

    // prctl: new keys. Those named change and the others don't (the A key
    // signs this process's return addresses: the children that replace it
    // leave without returning).
    pid = fork();
    if (pid == 0) {
        u64 s[N];
        int ok = pac(PR_PAC_RESET_KEYS, PR_PAC_APIBKEY | PR_PAC_APDAKEY, 0, 0, 0) == 0;
        sign_all(0, s);
        ok &= same(s, sig[0]);
        sign_all(1, s);
        ok &= !same(s, sig[1]);
        sign_all(2, s);
        ok &= !same(s, sig[2]);
        sign_all(3, s);
        ok &= same(s, sig[3]);
        ok &= pac_ga(sample(1), modifier(1)) == code;
        ok &= fib(10) == 55;
        _exit(ok ? 0 : 1);
    }
    CHECK(wait_for(pid) == 0);
    pid = fork();
    if (pid == 0) {
        // No key named: all five.
        long r = raw(SYS_prctl, PR_PAC_RESET_KEYS, 0, 0);
        int changed = r == 0;
        for (int k = 0; k < 4; k++) {
            u64 s[N];
            sign_all(k, s);
            changed &= !same(s, sig[k]);
        }
        if (generic)
            changed &= pac_ga(sample(1), modifier(1)) != code;
        raw(SYS_exit_group, changed ? 0 : 1, 0, 0);
    }
    CHECK(wait_for(pid) == 0);
    // This process's are as they were.
    sign_all(0, again);
    CHECK(same(again, sig[0]));

    // execve: new keys, all enabled, whatever the old image had.
    pid = fork();
    if (pid == 0) {
        char hex[N][20], *args[3 + N];
        pac(PR_PAC_SET_ENABLED_KEYS, PR_PAC_APDBKEY, 0, 0, 0);
        args[0] = argv[0];
        args[1] = "exec";
        for (int i = 0; i < N; i++) {
            snprintf(hex[i], sizeof hex[i], "%llx", (unsigned long long)sig[0][i]);
            args[2 + i] = hex[i];
        }
        args[2 + N] = NULL;
        execv("/proc/self/exe", args);
        _exit(60);
    }
    int st = wait_for(pid);
    if (st != 0) {
        printf("FAIL the program after execve left with %#x\n", st);
        fails++;
    }

    // A pointer whose code isn't the one it was signed with (a bit of it
    // changed): on a CPU with FEAT_FPAC the instruction traps (SIGILL,
    // ILL_ILLOPN, at the instruction); on one without, the pointer comes
    // back unusable and nothing more happens until it is used. Which CPU
    // this is, the kernel tells (HWCAP_CPUID: it answers the ID registers).
    int fpac = -1;
    if (getauxval(AT_HWCAP) & HWCAP_CPUID) {
        // APA or API (or APA3: QARMA3), whichever algorithm the CPU has;
        // GPA, GPI or GPA3 for the generic key.
        u64 id = isar1(), id2 = isar2();
        unsigned apa = id >> 4 & 0xf, api = id >> 8 & 0xf, apa3 = id2 >> 12 & 0xf;
        fpac = apa >= 4 || api >= 4 || apa3 >= 4;
        // The registers say what the auxiliary vector does.
        CHECK(apa || api || apa3);
        CHECK(((id >> 24 & 0xf) || (id >> 28 & 0xf) || (id2 >> 8 & 0xf)) == generic);
    }
    pid = fork();
    if (pid == 0) {
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_sigaction = on_fault;
        sa.sa_flags = SA_SIGINFO;
        sigaction(SIGILL, &sa, NULL);
        sigaction(SIGSEGV, &sa, NULL);
        u64 bad = aut_ia(sig[0][0] ^ 1UL << 54, modifier(0));
        _exit(bad != sample(0) && bad != sig[0][0] ? 44 : 45);
    }
    st = wait_for(pid);
    CHECK(WIFEXITED(st));
    CHECK(fpac != 1 || WEXITSTATUS(st) == 42);
    CHECK(fpac != 0 || WEXITSTATUS(st) == 44);
    CHECK(WEXITSTATUS(st) == 42 || WEXITSTATUS(st) == 44);

    // A return address changed under a function that signed it: the
    // process dies there (of the authentication with FEAT_FPAC, of the
    // jump without).
    pid = fork();
    if (pid == 0) {
        smash();
        _exit(0);
    }
    st = wait_for(pid);
    CHECK(WIFSIGNALED(st));
    CHECK(fpac != 1 || WTERMSIG(st) == SIGILL);
    CHECK(fpac != 0 || WTERMSIG(st) == SIGSEGV);
    CHECK(WTERMSIG(st) == SIGILL || WTERMSIG(st) == SIGSEGV);

    trace();

    if (!fails)
        puts("PASS");
    return fails != 0;
}
#endif
