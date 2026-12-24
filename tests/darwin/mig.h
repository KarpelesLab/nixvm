// What the freestanding Mach test programs share (no libSystem): a system
// call by its number, `fork`, `key=value` lines, and a MIG request sent the
// way libsystem's stubs send one. The same on arm64 and x86-64.

typedef unsigned long u64;
typedef long i64;
typedef unsigned int u32;
typedef int i32;
typedef unsigned char u8;

// Whether the last BSD call failed (its result is the errno then).
int failed;

// A system call: a BSD one by its number, a Mach trap by its negative.
#if defined(__aarch64__)
static i64 call(i64 n, i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5, i64 a6) {
    register i64 x16 __asm__("x16") = n;
    register i64 x0 __asm__("x0") = a0;
    register i64 x1 __asm__("x1") = a1;
    register i64 x2 __asm__("x2") = a2;
    register i64 x3 __asm__("x3") = a3;
    register i64 x4 __asm__("x4") = a4;
    register i64 x5 __asm__("x5") = a5;
    register i64 x6 __asm__("x6") = a6;
    i64 c;
    __asm__ volatile("svc #0x80\n\tcset %[c], cs"
                     : "+r"(x0), "+r"(x1), [c] "=r"(c)
                     : "r"(x16), "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x6)
                     : "memory", "cc");
    failed = (int)c;
    return x0;
}

// fork(): the child's PID, or 0 in the child (which the kernel tells by x1).
i64 do_fork(void);
__asm__(".text\n"
        ".globl _do_fork\n"
        ".p2align 2\n"
        "_do_fork:\n"
        "    mov x16, #2\n"
        "    svc #0x80\n"
        "    cbz x1, 1f\n"
        "    mov x0, #0\n"
        "1:  ret\n");

enum { PAGE = 0x4000 };
#else
// The class in the number's top byte, the arguments in rdi, rsi, rdx, r10,
// r8, r9 and the seventh on the stack above a return address.
i64 raw7(i64 nr, i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5, i64 a6);
__asm__(".text\n"
        ".globl _raw7\n"
        "_raw7:\n"
        "    movq %rdi, %rax\n"
        "    movq %rsi, %rdi\n"
        "    movq %rdx, %rsi\n"
        "    movq %rcx, %rdx\n"
        "    movq %r8, %r10\n"
        "    movq %r9, %r8\n"
        "    movq 8(%rsp), %r9\n"
        "    pushq 16(%rsp)\n"
        "    pushq $0\n"
        "    syscall\n"
        "    setc _failed(%rip)\n"
        "    leaq 16(%rsp), %rsp\n"
        "    ret\n");
static i64 call(i64 n, i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5, i64 a6) {
    return raw7(n < 0 ? 0x1000000 | -n : 0x2000000 | n, a0, a1, a2, a3, a4, a5, a6);
}

// fork(): the child's PID, or 0 in the child (which the kernel tells by
// rdx).
i64 do_fork(void);
__asm__(".text\n"
        ".globl _do_fork\n"
        "_do_fork:\n"
        "    movl $0x2000002, %eax\n"
        "    syscall\n"
        "    testl %edx, %edx\n"
        "    jz 1f\n"
        "    xorl %eax, %eax\n"
        "1:  ret\n");

enum { PAGE = 0x1000 };
#endif

enum {
    SYS_exit = 1, SYS_read = 3, SYS_write = 4, SYS_close = 6, SYS_wait4 = 7, SYS_setuid = 23,
    SYS_select = 93,
};
enum {
    TRAP_reply_port = -26, TRAP_task_self = -28, TRAP_host_self = -29, TRAP_mach_msg = -31,
};

static u64 slen(const char *s) {
    u64 n = 0;
    while (s[n])
        n++;
    return n;
}
static void out(const char *s) { call(SYS_write, 1, (i64)s, (i64)slen(s), 0, 0, 0, 0); }
static void kv(const char *k, u64 v) {
    char b[24];
    int i = 23;
    b[i] = 0;
    do {
        b[--i] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    out(k);
    out("=");
    out(b + i);
    out("\n");
}
static int same(const char *a, const char *b) {
    while (*a && *a == *b)
        a++, b++;
    return *a == *b;
}

// A message: its header is words 0 to 5, a simple request's NDR record
// words 6 and 7, its arguments from word 8; a reply's return code word 8.
static union {
    u32 w[256];
    struct {
        u32 bits, size, remote, local, voucher;
        i32 id;
    } h;
} m;
static u32 reply_port;

static void put64(int at, u64 v) {
    m.w[at] = (u32)v;
    m.w[at + 1] = (u32)(v >> 32);
}
static u64 get64(int at) { return m.w[at] | (u64)m.w[at + 1] << 32; }

// Send the request in `m` (`words` words after the header) to `port` as
// routine `id` and receive its reply there: the routine's return code (a
// complex reply is a success), or the trap's own if it failed.
static i64 rpc(u32 port, i32 id, u32 words, int complex) {
    if (!complex) {
        m.w[6] = 0; // NDR
        m.w[7] = 1;
    }
    m.h.bits = 0x1513 | (complex ? 0x80000000u : 0); // COPY_SEND, MAKE_SEND_ONCE
    m.h.size = 24 + 4 * words;
    m.h.remote = port;
    m.h.local = reply_port;
    m.h.voucher = 0;
    m.h.id = id;
    i64 r = call(TRAP_mach_msg, (i64)&m, 3 /* SEND | RCV */, m.h.size, sizeof m, reply_port, 0, 0);
    if (r)
        return r;
    return m.h.bits & 0x80000000u ? 0 : (i32)m.w[8];
}

// What a BSD call returned, or 10000 and its errno.
static u64 told(i64 r) { return failed ? 10000 + (u64)r : (u64)r; }
static void leave(u64 code) {
    for (;;)
        call(SYS_exit, (i64)code, 0, 0, 0, 0, 0, 0);
}
// A child's exit code, or 1000 and the signal that ended it.
static u64 exit_code(i64 pid) {
    int st = -1;
    call(SYS_wait4, pid, (i64)&st, 0, 0, 0, 0, 0);
    return st & 0x7f ? 1000 + (u64)(st & 0x7f) : (u64)(st >> 8) & 0xff;
}
