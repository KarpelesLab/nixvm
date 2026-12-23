// Pointer authentication as a Darwin task sees it, for tests/darwin/arm64e.rs.
// Built freestanding and started by the stand-in dyld (tests/darwin/dyld.S),
// like probe.c, three ways; argv[1] says which:
//
//   full   arm64e, behind an arm64e dyld: every key signs, as XNU runs an
//          arm64e process;
//   rop    arm64, behind an arm64e dyld: the B instruction key alone
//          (return addresses), as XNU runs an arm64 process on arm64e
//          hardware;
//   none   arm64, behind an arm64 dyld: no key, the instructions leave
//          pointers as they are.
//
// It checks the PAC instructions themselves (each key, with a modifier and
// without, the generic key, stripping, tagged data pointers), what the
// compiler makes of them on arm64e (signed returns, signed function
// pointers, the ptrauth intrinsics), the pointers the kernel signs (a
// shared cache's, slid by shared_region_map_and_slide_2_np), and that the
// keys are a process's: kept by fork and by threads, through a signal
// handler and sigreturn, the B instruction key new at posix_spawn and
// execve. A failed authentication arrives as Darwin's signal. One
// `key=value` line per check.
//
// No global pointers (nothing for a dynamic linker to fix up), no library.

typedef unsigned long u64;
typedef long i64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

#if __has_feature(ptrauth_calls)
#define ARM64E 1
// A call through a C function pointer: signed, IA, no discriminator.
#define CALL_X8 "    blraaz x8\n"
#else
#define ARM64E 0
#define CALL_X8 "    blr x8\n"
#endif

// The instructions, one a function (`m` the modifier).
u64 pac_ia(u64 p, u64 m);
u64 pac_ib(u64 p, u64 m);
u64 pac_da(u64 p, u64 m);
u64 pac_db(u64 p, u64 m);
u64 aut_ia(u64 p, u64 m);
u64 aut_ib(u64 p, u64 m);
u64 aut_da(u64 p, u64 m);
u64 aut_db(u64 p, u64 m);
u64 pacz_ia(u64 p);
u64 pacz_ib(u64 p);
u64 pacz_da(u64 p);
u64 pacz_db(u64 p);
u64 pac_ga(u64 v, u64 m);
u64 xpac_i(u64 p);
u64 xpac_d(u64 p);
// A call and a jump through pointers signed with IA and a modifier, a load
// through one signed with DA and none.
u64 call_aa(u64 fn, u64 arg, u64 m);
u64 load_da(u64 p);
// `autib` of a pointer signed for another modifier, and where the handler
// sends the thread on.
u64 bad_auth(u64 p, u64 m);
// A return whose address was meddled with.
u64 bad_return(void);
// Code addresses, as data (a function's address taken in C would be a
// signed pointer in a table the stand-in dyld doesn't fill).
extern char thread_entry[] __attribute__((visibility("hidden")));
extern char sig_tramp[] __attribute__((visibility("hidden")));
extern char bad_auth_at[] __attribute__((visibility("hidden")));
extern char bad_auth_after[] __attribute__((visibility("hidden")));
extern char plain_double[] __attribute__((visibility("hidden")));

__asm__(
    ".text\n"
    ".p2align 2\n"
    ".globl _pac_ia, _pac_ib, _pac_da, _pac_db\n"
    ".globl _aut_ia, _aut_ib, _aut_da, _aut_db\n"
    ".globl _pacz_ia, _pacz_ib, _pacz_da, _pacz_db\n"
    ".globl _pac_ga, _xpac_i, _xpac_d, _call_aa, _load_da\n"
    ".globl _bad_auth, _bad_auth_at, _bad_auth_after, _bad_return\n"
    ".globl _thread_entry, _sig_tramp, _plain_double\n"
    "_pac_ia: pacia x0, x1\n    ret\n"
    "_pac_ib: pacib x0, x1\n    ret\n"
    "_pac_da: pacda x0, x1\n    ret\n"
    "_pac_db: pacdb x0, x1\n    ret\n"
    "_aut_ia: autia x0, x1\n    ret\n"
    "_aut_ib: autib x0, x1\n    ret\n"
    "_aut_da: autda x0, x1\n    ret\n"
    "_aut_db: autdb x0, x1\n    ret\n"
    "_pacz_ia: paciza x0\n    ret\n"
    "_pacz_ib: pacizb x0\n    ret\n"
    "_pacz_da: pacdza x0\n    ret\n"
    "_pacz_db: pacdzb x0\n    ret\n"
    "_pac_ga: pacga x0, x0, x1\n    ret\n"
    "_xpac_i: xpaci x0\n    ret\n"
    "_xpac_d: xpacd x0\n    ret\n"

    // x0 the function, x1 its argument, x2 the modifier.
    "_call_aa:\n"
    "    pacibsp\n"
    "    stp x29, x30, [sp, #-16]!\n"
    "    mov x8, x0\n"
    "    mov x0, x1\n"
    "    blraa x8, x2\n"
    "    ldp x29, x30, [sp], #16\n"
    "    retab\n"
    "_load_da:\n"
    "    ldraa x0, [x0]\n"
    "    ret\n"
    "_plain_double:\n"
    "    lsl x0, x0, #1\n"
    "    ret\n"

    "_bad_auth:\n"
    "_bad_auth_at:\n"
    "    autib x0, x1\n"
    "    ret\n"
    "_bad_auth_after:\n"
    "    ret\n"

    "_bad_return:\n"
    "    pacibsp\n"
    "    stp x29, x30, [sp, #-16]!\n"
    "    ldp x29, x30, [sp], #16\n"
    "    eor x30, x30, #0x0004000000000000\n"
    "    retab\n"

    // x0 pthread, x1 port, x2 function, x3 argument, x4 stack, x5 flags,
    // as libpthread's thread_start finds them: function(argument, port,
    // pthread), then bsdthread_terminate.
    "_thread_entry:\n"
    "    mov x8, x2\n"
    "    mov x2, x0\n"
    "    mov x0, x3\n"
    CALL_X8
    "    mov x0, #0\n"
    "    mov x1, #0\n"
    "    mov x2, #0\n"
    "    mov x3, #0\n"
    "    mov x16, #361\n"
    "    svc #0x80\n"
    "    brk #1\n"

    // x0 handler, x1 infostyle, x2 signal, x3 &siginfo, x4 &ucontext,
    // x5 token, as libplatform's _sigtramp finds them: handler(signal,
    // siginfo, ucontext), then sigreturn(ucontext, infostyle, token).
    "_sig_tramp:\n"
    "    mov x19, x4\n"
    "    mov x20, x1\n"
    "    mov x21, x5\n"
    "    mov x8, x0\n"
    "    mov x0, x2\n"
    "    mov x1, x3\n"
    "    mov x2, x4\n"
    CALL_X8
    "    mov x0, x19\n"
    "    mov x1, x20\n"
    "    mov x2, x21\n"
    "    mov x16, #184\n"
    "    svc #0x80\n"
    "    brk #1\n");

struct ret {
    i64 x0, x1;
    int carry;
};

static struct ret sys6(i64 n, i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5) {
    register i64 x16 __asm__("x16") = n;
    register i64 x0 __asm__("x0") = a0;
    register i64 x1 __asm__("x1") = a1;
    register i64 x2 __asm__("x2") = a2;
    register i64 x3 __asm__("x3") = a3;
    register i64 x4 __asm__("x4") = a4;
    register i64 x5 __asm__("x5") = a5;
    i64 c;
    __asm__ volatile("svc #0x80\n\tcset %[c], cs"
                     : "+r"(x0), "+r"(x1), [c] "=r"(c)
                     : "r"(x16), "r"(x2), "r"(x3), "r"(x4), "r"(x5)
                     : "memory", "cc");
    struct ret r = {x0, x1, (int)c};
    return r;
}

static i64 sys(i64 n, i64 a0, i64 a1, i64 a2) { return sys6(n, a0, a1, a2, 0, 0, 0).x0; }

// (The compiler may still ask for these.)
void *memset(void *p, int c, u64 n) {
    volatile u8 *b = p;
    while (n--)
        *b++ = (u8)c;
    return p;
}

void *memcpy(void *d, const void *s, u64 n) {
    volatile u8 *a = d;
    const volatile u8 *b = s;
    while (n--)
        *a++ = *b++;
    return d;
}

static u64 slen(const char *s) {
    u64 n = 0;
    while (s[n])
        n++;
    return n;
}

static void out(const char *s) { sys(4, 1, (i64)s, (i64)slen(s)); }

static char *fmt_num(char *end, u64 v) {
    *--end = 0;
    do {
        *--end = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    return end;
}

static char *fmt_hex(char *end, u64 v) {
    *--end = 0;
    do {
        *--end = "0123456789abcdef"[v & 15];
        v >>= 4;
    } while (v);
    return end;
}

static u64 parse_hex(const char *s) {
    u64 v = 0;
    for (; *s; s++)
        v = v << 4 | (u64)(*s <= '9' ? *s - '0' : *s - 'a' + 10);
    return v;
}

static void kv(const char *k, u64 v) {
    char b[24];
    out(k);
    out("=");
    out(fmt_num(b + sizeof b, v));
    out("\n");
}

static int same(const char *a, const char *b) {
    while (*a && *a == *b)
        a++, b++;
    return *a == *b;
}

enum {
    SYS_exit = 1, SYS_fork = 2, SYS_open = 5, SYS_close = 6, SYS_wait4 = 7,
    SYS_getpid = 20, SYS_kill = 37, SYS_sigaction = 46, SYS_execve = 59,
    SYS_mmap = 197, SYS_posix_spawn = 244, SYS_sysctlbyname = 274,
    SYS_shared_region_check_np = 294, SYS_semwait_signal = 334,
    SYS_bsdthread_create = 360, SYS_bsdthread_register = 366,
    SYS_shared_region_map_and_slide_2_np = 536,
};

enum { IA, IB, DA, DB };

static u64 pac(int key, u64 p, u64 m) {
    switch (key) {
    case IA: return pac_ia(p, m);
    case IB: return pac_ib(p, m);
    case DA: return pac_da(p, m);
    default: return pac_db(p, m);
    }
}

static u64 pacz(int key, u64 p) {
    switch (key) {
    case IA: return pacz_ia(p);
    case IB: return pacz_ib(p);
    case DA: return pacz_da(p);
    default: return pacz_db(p);
    }
}

static u64 aut(int key, u64 p, u64 m) {
    switch (key) {
    case IA: return aut_ia(p, m);
    case IB: return aut_ib(p, m);
    case DA: return aut_da(p, m);
    default: return aut_db(p, m);
    }
}

// A pointer's address bits (a task's addresses are 47 bits).
#define LOW 0x0000ffffffffffffUL

// Four addresses to sign and a modifier for each.
static u64 sample(int i) {
    switch (i) {
    case 0: return 0x0000000100004000UL;
    case 1: return 0x00007fff12345678UL;
    case 2: return 0x0000000180000010UL;
    default: return 0x000000016fdff000UL;
    }
}

static u64 modifier(int i) {
    switch (i) {
    case 0: return 1;
    case 1: return 0xdeadbeef0badf00dUL;
    case 2: return 0xc47b000180000010UL;
    default: return ~0UL;
    }
}

// Whether `key` signs at all here, and whether everything it signed is
// authentic: its own instructions give the pointer back, with the same
// modifier and with none, and stripping does. (A data pointer's code is
// seven bits here, so no one pointer's is relied on to differ from
// another's, or from none: four are.)
static void check_key(int key, int *signs, int *sound) {
    int modified = 0;
    *signs = 0;
    *sound = 1;
    for (int i = 0; i < 4; i++) {
        u64 p = sample(i), m = modifier(i);
        u64 s = pac(key, p, m), z = pacz(key, p);
        *signs |= s != p;
        // Another modifier, another code.
        modified |= s != z;
        *sound &= (s & LOW) == p && (z & LOW) == p;
        *sound &= aut(key, s, m) == p && aut(key, z, 0) == p;
        *sound &= pac(key, p, 0) == z;
        *sound &= (key < DA ? xpac_i(s) : xpac_d(s)) == p;
    }
    *sound &= modified == *signs;
}

static i64 sysctl_int(const char *name) {
    int v = 0;
    u64 len = sizeof v;
    struct ret r = sys6(SYS_sysctlbyname, (i64)name, (i64)slen(name), (i64)&v, (i64)&len, 0, 0);
    return r.carry ? 1000 + r.x0 : v;
}

// 1 ms, the way usleep sleeps.
static void nap(void) { sys6(SYS_semwait_signal, 0, 0, 1, 1, 0, 1000000); }

// What the main thread signed for the others to authenticate, key by key
// (with modifier(1)), and a generic code.
static u64 shared_signed[4], shared_ga;

static void sign_shared(void) {
    for (int k = 0; k < 4; k++)
        shared_signed[k] = pac(k, sample(1), modifier(1));
    shared_ga = pac_ga(sample(1), modifier(1));
}

// Whether this thread's keys are the ones sign_shared() signed with.
static int keys_agree(void) {
    int ok = 1;
    for (int k = 0; k < 4; k++) {
        ok &= pac(k, sample(1), modifier(1)) == shared_signed[k];
        ok &= aut(k, shared_signed[k], modifier(1)) == sample(1);
    }
    return ok && pac_ga(sample(1), modifier(1)) == shared_ga;
}

#if ARM64E
// Signed returns and signed function pointers, as the compiler makes them.
__attribute__((noinline)) static u64 fib(u64 n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
__attribute__((noinline)) static u64 twice(u64 x) { return 2 * x; }
__attribute__((noinline)) static u64 thrice(u64 x) { return 3 * x; }
typedef u64 (*fn)(u64);
__attribute__((noinline)) static fn pick(u64 i) { return i & 1 ? thrice : twice; }
__attribute__((noinline)) static u64 apply(fn f, u64 x) { return f(x) + 1; }
#endif

// A thread: its keys are the process's.
static volatile u32 t_done;
static volatile u64 t_agree, t_port, t_signed;

static void thread_main(u64 arg, u64 port, u64 pthread) {
    (void)pthread;
    t_agree = (u64)keys_agree() && arg == 0x2222;
    t_port = port;
    t_signed = pac_ib(sample(2), modifier(2));
    t_done = 1;
}

// A signal, as the handler found it.
static volatile u64 sig_seen, sig_code, sig_addr, sig_flags, sig_pc, sig_esr, sig_agree;

static void on_signal(int sig, u8 *info, u8 *uctx) {
    u8 *mc = *(u8 **)(uctx + 48);
    // The thread state: x0-x28, fp, lr, sp, pc, cpsr, flags.
    u64 *ss = (u64 *)(mc + 16);
    sig_seen = (u64)sig;
    sig_code = (u64) * (int *)(info + 8);
    sig_addr = *(u64 *)(info + 24);
    sig_esr = *(u32 *)(mc + 8);
    sig_flags = *(u32 *)(mc + 16 + 268);
    sig_pc = ss[32];
    sig_agree = (u64)keys_agree();
    if (sig == 10) {
        // The failed authentication: go on after it, with a mark.
        ss[32] = (u64)bad_auth_after;
        ss[0] = 0x5afe;
    }
}

// The synthetic shared cache tests/darwin/arm64e.rs made: one read-only
// 16 KiB mapping with its slide info (version 3) at 0x100, one data mapping
// whose first page chains a plain pointer and authenticated ones.
#define CACHE_FILE "/System/Library/dyld/dyld_shared_cache_arm64e"
#define CACHE_BASE 0x180000000UL
#define CACHE_DATA (CACHE_BASE + 0x4000)
// The target of the cache's pointers (offsets from its base).
#define CACHE_TARGET (CACHE_BASE + 0x4abc0)

// Whether the cache's pointers are as the kernel must have left them:
// rebased, and the authenticated ones signed with this process's keys
// (`with`) or left plain.
static int cache_sound(int with) {
    volatile u64 *d = (volatile u64 *)CACHE_DATA;
    int ok = d[2] == CACHE_BASE + 0x1234;
    // IA with diversity 0x1111; IA with the address blended in; DA with
    // diversity 0x2222; DB with the address blended in.
    u64 at3 = (u64)&d[9], at5 = (u64)&d[20];
    u64 m3 = (at3 & LOW) | 0x3333UL << 48, m5 = (at5 & LOW) | 0x4444UL << 48;
    if (with) {
        // Signed: not all four codes are nothing.
        ok &= d[3] != CACHE_TARGET || d[9] != CACHE_TARGET || d[10] != CACHE_TARGET + 8 ||
              d[20] != CACHE_TARGET + 16;
        ok &= aut_ia(d[3], 0x1111) == CACHE_TARGET;
        ok &= aut_ia(d[9], m3) == CACHE_TARGET;
        ok &= aut_da(d[10], 0x2222) == CACHE_TARGET + 8;
        ok &= aut_db(d[20], m5) == CACHE_TARGET + 16;
        ok &= d[3] == pac_ia(CACHE_TARGET, 0x1111);
    } else {
        ok &= d[3] == CACHE_TARGET && d[9] == CACHE_TARGET;
        ok &= d[10] == CACHE_TARGET + 8 && d[20] == CACHE_TARGET + 16;
    }
    // The second page has no pointers: its bytes are the file's.
    ok &= d[0x4000 / 8] == 0x6567617020646e32UL;
    return ok;
}

// Map the cache as dyld does. 0, or the error.
static u64 map_cache(void) {
    i64 fd = sys(SYS_open, (i64)CACHE_FILE, 0, 0);
    if (fd < 0)
        return 999;
    // struct shared_file_np: fd, mappings_count, slide.
    u32 files[3];
    files[0] = (u32)fd;
    files[1] = 2;
    files[2] = 0;
    // struct shared_file_mapping_slide_np: address, size, file_offset,
    // slide_size, slide_start, max_prot, init_prot.
    u64 maps[12];
    maps[0] = CACHE_BASE;
    maps[1] = 0x4000;
    maps[2] = 0;
    maps[3] = 0;
    maps[4] = 0;
    maps[5] = 1UL << 32 | 1;
    maps[6] = CACHE_DATA;
    maps[7] = 0x8000;
    maps[8] = 0x4000;
    maps[9] = 0x100;
    maps[10] = CACHE_BASE + 0x100;
    maps[11] = 3UL << 32 | 3;
    struct ret r = sys6(SYS_shared_region_map_and_slide_2_np, 1, (i64)files, 2, (i64)maps, 0, 0);
    sys(SYS_close, fd, 0, 0);
    return r.carry ? (u64)r.x0 : 0;
}

// A new image of this program (`posix_spawn` or `execve` made it): whether
// its keys are the ones that signed argv[3..], key by key.
static int other_image(const char *how, int argc, char **argv) {
    if (argc < 8)
        return 90;
    int full = same(argv[2], "full");
    u64 ia = parse_hex(argv[3]), da = parse_hex(argv[4]), db = parse_hex(argv[5]);
    int ib_same = 1;
    for (int i = 0; i < 2; i++)
        ib_same &= pac_ib(sample(i), modifier(i)) == parse_hex(argv[6 + i]);
    out(how);
    out(" ia_same=");
    out(pac_ia(sample(0), modifier(0)) == ia ? "1" : "0");
    out(" da_same=");
    out(pac_da(sample(0), modifier(0)) == da ? "1" : "0");
    out(" db_same=");
    out(pac_db(sample(0), modifier(0)) == db ? "1" : "0");
    out(" ib_same=");
    out(ib_same ? "1" : "0");
    // The shared region is this process's too, mapped when it asks.
    u64 start = 0;
    struct ret r = sys6(SYS_shared_region_check_np, (i64)&start, 0, 0, 0, 0, 0);
    out(" region=");
    out(!r.carry && start == CACHE_BASE && cache_sound(full) ? "1" : "0");
    int signs, sound;
    check_key(IB, &signs, &sound);
    out(" sound=");
    out(sound ? "1" : "0");
#if ARM64E
    out(" calls=");
    out(apply(pick(1), 5) == 16 && fib(10) == 55 ? "1" : "0");
#endif
    out("\n");
    return 0;
}

int main(int argc, char **argv, char **envp, char **apple) {
    (void)envp;
    const char *mode = argc > 1 ? argv[1] : "full";
    if (same(mode, "spawned"))
        return other_image("spawned", argc, argv);
    if (same(mode, "execed"))
        return other_image("execed", argc, argv);
    int full = same(mode, "full"), none = same(mode, "none");
    struct ret r;

    // What the task is told.
    kv("arm64e", ARM64E);
    int abi = 0;
    for (char **a = apple; *a; a++)
        abi |= same(*a, "arm64e_abi=os");
    kv("arm64e_abi", (u64)abi);
    kv("feat_pauth", (u64)sysctl_int("hw.optional.arm.FEAT_PAuth"));
    kv("feat_pauth2", (u64)sysctl_int("hw.optional.arm.FEAT_PAuth2"));
    kv("feat_fpac", (u64)sysctl_int("hw.optional.arm.FEAT_FPAC"));
    kv("feat_fpaccombine", (u64)sysctl_int("hw.optional.arm.FEAT_FPACCOMBINE"));
    kv("ptrauth", (u64)sysctl_int("hw.optional.ptrauth"));
    // _COMM_PAGE_CPU_CAPABILITIES64's kHasFeatPAuth.
    kv("commpage_pauth", *(volatile u64 *)0xFFFFFC010UL >> 51 & 1);

    // The instructions, key by key.
    int signs, sound;
    check_key(IA, &signs, &sound);
    kv("sign_ia", (u64)signs);
    kv("sound_ia", (u64)sound);
    check_key(IB, &signs, &sound);
    kv("sign_ib", (u64)signs);
    kv("sound_ib", (u64)sound);
    check_key(DA, &signs, &sound);
    kv("sign_da", (u64)signs);
    kv("sound_da", (u64)sound);
    check_key(DB, &signs, &sound);
    kv("sign_db", (u64)signs);
    kv("sound_db", (u64)sound);
    // The keys differ: one's signatures are not another's.
    if (full) {
        int i_differ = 0, d_differ = 0;
        for (int i = 0; i < 4; i++) {
            i_differ |= pac_ia(sample(i), 7) != pac_ib(sample(i), 7);
            d_differ |= pac_da(sample(i), 7) != pac_db(sample(i), 7);
        }
        kv("keys_differ", (u64)(i_differ && d_differ));
    }
    u64 ga = pac_ga(sample(1), 7);
    kv("pacga", (u64)((ga & 0xffffffff) == 0 && ga != 0 && ga == pac_ga(sample(1), 7) &&
                      ga != pac_ga(sample(1), 8) && ga != pac_ga(sample(0), 7)));

    // A data pointer's top byte is a tag the CPU ignores, and signing
    // keeps; a code pointer's is part of its signature.
    if (!none) {
        u64 word = 0x1234;
        u64 tagged = (u64)&word | 0xab00000000000000UL;
        kv("tbi", (u64)(*(volatile u64 *)tagged == 0x1234));
        u64 s = pac_db(tagged, 5);
        if (full)
            kv("tag_kept", (u64)(s >> 56 == 0xab && (s & LOW) == (u64)&word &&
                                 aut_db(s, 5) == tagged &&
                                 *(volatile u64 *)aut_db(s, 5) == 0x1234));
    }
    if (full) {
        // Combined forms: a call through a pointer signed with a modifier,
        // a load through a signed data pointer.
        u64 f = pac_ia((u64)plain_double, 0x77);
        kv("blraa", (u64)(call_aa(f, 21, 0x77) == 42));
        u64 word = 0x5678;
        kv("ldraa", (u64)(load_da(pacz_da((u64)&word)) == 0x5678));
    }

#if ARM64E
    // What the compiler does with them.
    kv("returns", (u64)(fib(15) == 610));
    volatile u64 which = 0;
    u64 sum = 0;
    for (; which < 4; which++)
        sum += apply(pick(which), which + 1);
    kv("fnptr", (u64)(sum == (2 + 1) + (6 + 1) + (6 + 1) + (12 + 1)));
    // A function pointer is its address signed with IA and no modifier.
    int fn_ok = 1, fn_signed = 0;
    for (u64 i = 0; i < 2; i++) {
        u64 fp = (u64)pick(i);
        u64 raw = (u64)__builtin_ptrauth_strip((void *)pick(i), 0);
        fn_signed |= fp != raw;
        fn_ok &= fp == pacz_ia(raw) && xpac_i(fp) == raw && raw >> 48 == 0;
    }
    kv("fnptr_signed", (u64)(fn_ok && fn_signed));
    // The intrinsics are the instructions.
    void *p = (void *)sample(1);
    u64 m = modifier(1);
    int ok = (u64)__builtin_ptrauth_sign_unauthenticated(p, 0, m) == pac_ia((u64)p, m);
    ok &= (u64)__builtin_ptrauth_sign_unauthenticated(p, 1, m) == pac_ib((u64)p, m);
    ok &= (u64)__builtin_ptrauth_sign_unauthenticated(p, 2, m) == pac_da((u64)p, m);
    ok &= (u64)__builtin_ptrauth_sign_unauthenticated(p, 3, m) == pac_db((u64)p, m);
    ok &= __builtin_ptrauth_auth((void *)pac_da((u64)p, m), 2, m) == p;
    ok &= (u64)__builtin_ptrauth_auth_and_resign((void *)pac_ia((u64)p, m), 0, m, 3, 9) ==
          pac_db((u64)p, 9);
    ok &= __builtin_ptrauth_blend_discriminator(p, 0x1234) == (((u64)p & LOW) | 0x1234UL << 48);
    ok &= __builtin_ptrauth_sign_generic_data(sample(1), 7) == ga;
    kv("intrinsics", (u64)ok);
#endif

    // The pointers the kernel signs: a shared cache's.
    kv("map_cache", map_cache());
    u64 start = 0;
    r = sys6(SYS_shared_region_check_np, (i64)&start, 0, 0, 0, 0, 0);
    kv("region_base", (u64)(!r.carry && start == CACHE_BASE));
    kv("cache", (u64)cache_sound(full));

    // fork: the child's keys are the parent's.
    sign_shared();
    r = sys6(SYS_fork, 0, 0, 0, 0, 0, 0);
    if (!r.carry && r.x1 == 1)
        sys(SYS_exit, keys_agree() && cache_sound(full) ? 7 : 8, 0, 0);
    if (!r.carry) {
        int status = 0;
        i64 child = r.x0;
        i64 got = sys6(SYS_wait4, child, (i64)&status, 0, 0, 0, 0).x0;
        kv("fork", (u64)(got == child && status >> 8 == 7 && keys_agree()));
    }

    // A thread's are too.
    u32 reg[16];
    memset(reg, 0, sizeof reg);
    reg[6] = 64; // tsd_offset
    reg[8] = 24; // mach_thread_self_offset, in the TSD
    u64 entry = pacz_ia((u64)thread_entry);
    r = sys6(SYS_bsdthread_register, (i64)entry, (i64)entry, 256, (i64)reg, 64, 0);
    kv("bsdthread_register", (u64)(!r.carry && r.x0 != 0));
    r = sys6(SYS_mmap, 0, 0x10000, 3, 0x1002, -1, 0);
    if (!r.carry) {
        u64 pthread = (u64)r.x0 + 0x10000 - 256;
        r = sys6(SYS_bsdthread_create, (i64)thread_main, 0x2222, (i64)pthread, (i64)pthread,
                 0x01000000 /* PTHREAD_START_CUSTOM */, 0);
        for (int i = 0; i < 5000 && !t_done; i++)
            nap();
        kv("thread", (u64)(!r.carry && t_done && t_agree && t_port != 0));
        kv("thread_signed", (u64)(aut_ib(t_signed, modifier(2)) == sample(2)));
    }

    // A signal: the handler through the trampoline, as libplatform's calls
    // it; the frame's thread state unsigned and said so; back by sigreturn.
    volatile struct {
        u64 handler, tramp;
        u32 mask;
        int flags;
    } act;
    act.handler = (u64)on_signal;
    act.tramp = pacz_ia((u64)sig_tramp);
    act.mask = 0;
    act.flags = 0x40 | 0x400; // SA_SIGINFO | SA_VALIDATE_SIGRETURN_FROM_SIGTRAMP
    r = sys6(SYS_sigaction, 30, (i64)&act, 0, 0, 0, 0);
    int acted = !r.carry;
    r = sys6(SYS_sigaction, 10, (i64)&act, 0, 0, 0, 0);
    kv("sigaction", (u64)(acted && !r.carry));
    u64 before = pac_ib(sample(3), modifier(3));
    r = sys6(SYS_kill, sys(SYS_getpid, 0, 0, 0), 30, 1, 0, 0, 0);
    kv("signal", (u64)(!r.carry && sig_seen == 30 && sig_agree));
    // __DARWIN_ARM_THREAD_STATE64_FLAGS_NO_PTRAUTH: the saved pc is plain.
    kv("signal_state", (u64)((sig_flags & 1) && sig_pc >> 48 == 0));
    kv("signal_kept", (u64)(aut_ib(before, modifier(3)) == sample(3)));

    if (!none) {
        // A pointer signed for one modifier, authenticated with another.
        sig_seen = 0;
        u64 signed_ptr = pac_ib(sample(0), modifier(0));
        u64 got = bad_auth(signed_ptr, modifier(0) ^ 0xff00);
        if (sig_seen == 0)
            got = bad_auth(signed_ptr, modifier(0) ^ 0xff0000);
        kv("fault_signal", sig_seen);
        kv("fault_code", sig_code);
        kv("fault_at", (u64)(sig_addr == (u64)bad_auth_at && sig_pc == (u64)bad_auth_at));
        kv("fault_class", sig_esr >> 26);
        kv("fault_key", sig_esr & 3);
        kv("fault_resumed", (u64)(got == 0x5afe));

        // Nobody catching it: the process dies of the signal.
        r = sys6(SYS_fork, 0, 0, 0, 0, 0, 0);
        if (!r.carry && r.x1 == 1) {
            act.handler = 0;
            sys6(SYS_sigaction, 10, (i64)&act, 0, 0, 0, 0);
            bad_return();
            sys(SYS_exit, 9, 0, 0);
        }
        if (!r.carry) {
            int status = 0;
            sys6(SYS_wait4, r.x0, (i64)&status, 0, 0, 0, 0);
            kv("bad_return", (u64)(status & 0x7f));
        }
    }

    // posix_spawn and execve: a new image has a B instruction key of its
    // own; the others are the shared region's, the same in every process.
    char hex[5][20];
    char *args[9];
    args[0] = argv[0];
    args[2] = (char *)mode;
    args[3] = fmt_hex(hex[0] + 20, pac_ia(sample(0), modifier(0)));
    args[4] = fmt_hex(hex[1] + 20, pac_da(sample(0), modifier(0)));
    args[5] = fmt_hex(hex[2] + 20, pac_db(sample(0), modifier(0)));
    args[6] = fmt_hex(hex[3] + 20, pac_ib(sample(0), modifier(0)));
    args[7] = fmt_hex(hex[4] + 20, pac_ib(sample(1), modifier(1)));
    args[8] = 0;
    char *no_env[1];
    no_env[0] = 0;
    args[1] = "spawned";
    int spawned = 0;
    r = sys6(SYS_posix_spawn, (i64)&spawned, (i64)argv[0], 0, (i64)args, (i64)no_env, 0);
    if (!r.carry) {
        int status = -1;
        i64 got = sys6(SYS_wait4, spawned, (i64)&status, 0, 0, 0, 0).x0;
        kv("spawn", (u64)(got == spawned && status == 0));
    }
    // The spawning process's own keys are as they were.
    kv("keys_kept", (u64)keys_agree());
    out("pauth done\n");
    args[1] = "execed";
    sys6(SYS_execve, (i64)argv[0], (i64)args, (i64)no_env, 0, 0, 0);
    return 98;
}
