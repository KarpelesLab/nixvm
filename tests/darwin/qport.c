// A port's queue has a limit (MACH_PORT_QLIMIT_*): what a sender finds at
// it, said Mach's own way (no libSystem): one `key=value` line per check
// for tests/darwin.rs (arm64, on rsemu) and tests/darwin/x86.rs (x86-64,
// on KVM and rsemu) to compare. Built freestanding like probe.c.
//
// Five messages go into a new port's queue; the sixth through a send
// right times out, one through a send-once right goes in. The limit is
// told and set (`mach_port_get_attributes`, `mach_port_set_attributes`,
// `mach_port_construct` with MPO_QLIMIT). A send that finds the queue
// full arms the name's send-possible request, which is told when a
// message leaves the queue.
//
// With an argument it floods instead: a queue of the largest limit filled
// with megabyte messages nobody receives, until the VM's kernel-memory
// limit has no room for one more (MACH_SEND_NO_BUFFER) — and a new port
// can still be made once the queue is gone.

typedef unsigned long u64;
typedef long i64;
typedef unsigned int u32;
typedef int i32;
typedef unsigned char u8;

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
    __asm__ volatile("svc #0x80"
                     : "+r"(x0), "+r"(x1)
                     : "r"(x16), "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x6)
                     : "memory", "cc");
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

// ARM_THREAD_STATE64: x0 to x28, fp, lr, sp, pc, cpsr and flags.
enum { THREAD_STATE = 6, STATE_WORDS = 68, REG_ARG = 0, REG_SP = 31, REG_PC = 32, PAGE = 0x4000 };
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

// x86_THREAD_STATE64: rax, rbx, rcx, rdx, rdi, rsi, rbp, rsp, r8 to r15,
// rip, rflags, cs, fs, gs.
enum { THREAD_STATE = 4, STATE_WORDS = 42, REG_ARG = 4, REG_SP = 7, REG_PC = 16, PAGE = 0x1000 };
#endif

enum { SYS_exit = 1, SYS_write = 4, SYS_wait4 = 7, SYS_select = 93 };
enum {
    TRAP_mod_refs = -19, TRAP_port_construct = -24, TRAP_reply_port = -26, TRAP_thread_self = -27,
    TRAP_task_self = -28, TRAP_mach_msg = -31, TRAP_pid_for_task = -46,
};
// Routines of the mach_port subsystem, and the notification a full queue
// that has room again sends.
enum {
    mach_port_request_notification = 3213, mach_port_get_attributes = 3217,
    mach_port_set_attributes = 3218, MACH_NOTIFY_SEND_POSSIBLE = 66,
};
enum { MAKE_SEND = 20, MAKE_SEND_ONCE = 21 };
enum { SEND = 1, RCV = 2, SEND_TIMEOUT = 0x10, SEND_NOTIFY = 0x80, RCV_TIMEOUT = 0x100 };
#define SEND_TIMED_OUT 0x10000004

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
    u32 w[512];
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



// Send a small message to `to` through a right made as `type` says, giving
// up after `timeout` milliseconds: mach_msg's result.
static u64 send(u32 to, u32 type, u32 options, u32 timeout) {
    m.h.bits = type;
    m.h.size = 28;
    m.h.remote = to;
    m.h.local = 0;
    m.h.voucher = 0;
    m.h.id = 500;
    m.w[6] = 7;
    return (u64)call(TRAP_mach_msg, (i64)&m, SEND | SEND_TIMEOUT | options, 28, 0, 0, timeout, 0);
}
// Receive from `from` without waiting: the message's id, or 0 if none.
static i32 receive(u32 from) {
    m.h.id = 0;
    return call(TRAP_mach_msg, (i64)&m, RCV | RCV_TIMEOUT, 0, sizeof m, from, 0, 0) ? 0 : m.h.id;
}
// mach_port_get_attributes(name, flavor): word `at` of what it tells, or
// its failure negated.
static i64 attribute(u32 task, u32 name, u32 flavor, u32 count, u32 at) {
    m.w[8] = name;
    m.w[9] = flavor;
    m.w[10] = count;
    i64 r = rpc(task, mach_port_get_attributes, 5, 0);
    return r ? -r : m.w[10 + at];
}
static i64 set_limit(u32 task, u32 name, u32 limit) {
    m.w[8] = name;
    m.w[9] = 1; // MACH_PORT_LIMITS_INFO
    m.w[10] = 1;
    m.w[11] = limit;
    return rpc(task, mach_port_set_attributes, 6, 0);
}

// A megabyte message, and how many of them a queue takes before the
// kernel has no memory to hold one more.
static struct {
    u32 bits, size, remote, local, voucher;
    i32 id;
    char body[1 << 20];
} big;
static void flood(u32 self) {
    u32 port = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);
    kv("raise_limit", (u64)set_limit(self, port, 1024));
    u64 sent = 0, r = 0;
    while (sent < 1024) {
        big.bits = MAKE_SEND;
        big.size = sizeof big;
        big.remote = port;
        big.id = 600;
        r = (u64)call(TRAP_mach_msg, (i64)&big, SEND | SEND_TIMEOUT, sizeof big, 0, 0, 0, 0);
        if (r)
            break;
        sent++;
    }
    kv("flood_stopped", r == 0x1000000d /* MACH_SEND_NO_BUFFER */);
    kv("flood_some", sent >= 4 && sent < 1024);
    // The queue goes with its port, and what it held with it.
    kv("destroy", (u64)call(TRAP_mod_refs, self, port, 1 /* RECEIVE */, -1, 0, 0, 0));
    u32 again = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);
    big.bits = MAKE_SEND;
    big.size = sizeof big;
    big.remote = again;
    kv("after", again != 0 &&
                    call(TRAP_mach_msg, (i64)&big, SEND | SEND_TIMEOUT, sizeof big, 0, 0, 0, 0) == 0);
    out("done\n");
}

int main(int argc, char **argv) {
    (void)argv;
    reply_port = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);
    u32 self = (u32)call(TRAP_task_self, 0, 0, 0, 0, 0, 0, 0);
    if (argc > 1) {
        flood(self);
        return 0;
    }
    u32 port = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);

    u64 r = 0;
    for (int i = 0; i < 5; i++)
        r |= send(port, MAKE_SEND, 0, 0);
    kv("fill", r);
    kv("sixth", send(port, MAKE_SEND, 0, 0) == SEND_TIMED_OUT);
    kv("waited", send(port, MAKE_SEND, 0, 30) == SEND_TIMED_OUT);
    kv("once", send(port, MAKE_SEND_ONCE, 0, 0));
    kv("limit", (u64)attribute(self, port, 1, 1, 0));
    // MACH_PORT_RECEIVE_STATUS: the limit and the count are words 3 and 4.
    kv("status_limit", (u64)attribute(self, port, 2, 10, 3));
    kv("queued", (u64)attribute(self, port, 2, 10, 4));
    kv("set_too_big", (u64)set_limit(self, port, 2000));
    kv("set_not_receive", (u64)set_limit(self, self, 8));
    kv("set", (u64)set_limit(self, port, 8));
    kv("more", send(port, MAKE_SEND, 0, 0) | send(port, MAKE_SEND, 0, 0));
    kv("full_again", send(port, MAKE_SEND, 0, 0) == SEND_TIMED_OUT);

    // A send-possible request on the name: armed by a send that finds the
    // queue full, told once a message has left it.
    u32 notify = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);
    m.w[6] = 1; // one descriptor: where the notification goes
    m.w[7] = notify;
    m.w[8] = 0;
    m.w[9] = (u32)MAKE_SEND_ONCE << 16;
    m.w[10] = 0; // NDR
    m.w[11] = 1;
    m.w[12] = port;
    m.w[13] = MACH_NOTIFY_SEND_POSSIBLE;
    m.w[14] = 0;
    kv("request", (u64)rpc(self, mach_port_request_notification, 9, 1));
    kv("armed", send(port, MAKE_SEND, SEND_NOTIFY, 0) == SEND_TIMED_OUT);
    kv("early", (u64)receive(notify));
    kv("took", (u64)receive(port));
    i32 id = receive(notify);
    kv("possible", id == MACH_NOTIFY_SEND_POSSIBLE && m.w[8] == port);
    kv("once_only", (u64)receive(notify));
    u64 drained = 0;
    while (receive(port))
        drained++;
    kv("drained", drained);

    // A port made with its limit.
    struct {
        u32 flags, qlimit;
        u64 more[2];
    } options = {2 /* MPO_QLIMIT */, 1, {0, 0}};
    u32 small = 0, bad = 0;
    kv("construct", (u64)call(TRAP_port_construct, self, (i64)&options, 0, (i64)&small, 0, 0, 0));
    kv("one", send(small, MAKE_SEND, 0, 0));
    kv("two", send(small, MAKE_SEND, 0, 0) == SEND_TIMED_OUT);
    // A limit of none: nothing comes in through a send right, even with
    // the queue empty; a send-once right's message does; and the limit
    // raised lets the next one in.
    kv("took_one", (u64)receive(small));
    kv("set_none", (u64)set_limit(self, small, 0));
    kv("none", send(small, MAKE_SEND, 0, 0) == SEND_TIMED_OUT);
    kv("none_waited", send(small, MAKE_SEND, 0, 20) == SEND_TIMED_OUT);
    kv("none_once", send(small, MAKE_SEND_ONCE, 0, 0));
    kv("none_limit", (u64)attribute(self, small, 1, 1, 0));
    kv("none_raised", (u64)set_limit(self, small, 2) | send(small, MAKE_SEND, 0, 0));
    options.qlimit = 0;
    u32 none = 0;
    kv("construct_none",
       (u64)call(TRAP_port_construct, self, (i64)&options, 0, (i64)&none, 0, 0, 0));
    kv("construct_none_full", send(none, MAKE_SEND, 0, 0) == SEND_TIMED_OUT);
    options.qlimit = 5000;
    kv("construct_too_big",
       (u64)call(TRAP_port_construct, self, (i64)&options, 0, (i64)&bad, 0, 0, 0));
    out("done\n");
    return 0;
}
