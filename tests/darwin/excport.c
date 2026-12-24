// A task's exception told to a port before it is a signal, the way
// libsystem's MIG stubs and a handler's server loop say it (no libSystem):
// one `key=value` line per check for tests/darwin.rs (arm64, on rsemu) and
// tests/darwin/x86.rs (x86-64, on KVM and rsemu) to compare. Built
// freestanding like probe.c; the messages are the same on both.
//
// The parent registers a port for its task's bad accesses; a forked child
// inherits the handler, writes where nothing is mapped, and waits while
// its parent reads the message — the exception, its codes, the child's
// ports and registers — and answers with new registers (the child goes on
// from them; told signed, as an arm64e thread's are, they are answered
// signed), or refuses (the child dies of the signal). A breakpoint is
// answered through the thread's port instead. A handler that is taken
// away, or whose port is dead, is none. Then the identity-protected
// behaviour (the thread's ID and a token for the task in place of their
// ports), and the rules of a hardened handler.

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

// A code address without its authentication code, and one signed with the
// A instruction key against `mod` (instructions that do nothing on a CPU,
// or in a task, without the keys).
u64 plain_code(u64 p);
u64 sign_code(u64 p, u64 mod);
__asm__(".text\n"
        ".p2align 2\n"
        ".globl _plain_code, _sign_code\n"
        "_plain_code:\n"
        "    mov x9, x30\n"
        "    mov x30, x0\n"
        "    xpaclri\n"
        "    mov x0, x30\n"
        "    ret x9\n"
        "_sign_code:\n"
        "    mov x17, x0\n"
        "    mov x16, x1\n"
        "    pacia1716\n"
        "    mov x0, x17\n"
        "    ret\n");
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
// Routines of the task and thread_act subsystems; the exception messages
// (mach_exc's, with 64-bit codes) and their replies.
enum {
    task_set_exception_ports = 3413, task_get_exception_ports = 3414,
    task_swap_exception_ports = 3415, task_identity_token_get_task_port = 3458,
    task_register_hardened_exception_handler = 3465, thread_get_state = 3603,
    thread_set_state = 3604, thread_get_exception_ports = 3614,
    thread_adopt_exception_handler = 3631, mach_exception_raise = 2405,
    mach_exception_raise_state_identity = 2407,
    mach_exception_raise_state_identity_protected = 2410,
};
enum {
    EXC_BAD_ACCESS = 1, EXC_BREAKPOINT = 6, EXC_MASK_ALL = 0x3ffe,
    EXCEPTION_DEFAULT = 1, EXCEPTION_STATE_IDENTITY = 3, EXCEPTION_IDENTITY_PROTECTED = 4,
    EXCEPTION_STATE_IDENTITY_PROTECTED = 5,
};
#define MACH_EXCEPTION_CODES 0x80000000u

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


static volatile u64 nowhere = 0x10;

// Where the thread goes on, in the state at `m.w[at]`. A state told signed
// (an arm64e thread's) takes an address signed as libsystem's
// `arm_thread_state64_set_pc_fptr` signs one: with the A instruction key,
// against "pc" blended with the diversifier in the state's flags, and
// marked as no longer the kernel's.
static void set_pc(int at, u64 where) {
#if defined(__aarch64__)
    u32 *flags = &m.w[at + 67];
    where = plain_code(where);
    if (!(*flags & 1 /* NO_PTRAUTH */)) {
        u64 diversifier = *flags & 0xff000000u, pc = 0x7481;
        where = sign_code(where, diversifier ? diversifier | pc << 48 : pc);
        *flags &= ~4u; // KERNEL_SIGNED_PC
    }
#endif
    put64(at + 2 * REG_PC, where);
}
// The same, read.
static u64 pc_of(int at) {
#if defined(__aarch64__)
    return plain_code(get64(at + 2 * REG_PC));
#else
    return get64(at + 2 * REG_PC);
#endif
}

static void leave(u64 code) {
    for (;;)
        call(SYS_exit, (i64)code, 0, 0, 0, 0, 0, 0);
}
static u64 exit_code(i64 pid) {
    int st = -1;
    call(SYS_wait4, pid, (i64)&st, 0, 0, 0, 0, 0);
    return st & 0x7f ? 1000 + (u64)(st & 0x7f) : (u64)(st >> 8) & 0xff;
}
// A child that writes where nothing is mapped (and exits with 1 if that
// is let pass).
static i64 faulting_child(void) {
    i64 pid = do_fork();
    if (pid == 0) {
        *(volatile int *)nowhere = 1;
        leave(1);
    }
    return pid;
}
// The same, with SIGTERM blocked first.
static i64 deaf_faulting_child(void) {
    i64 pid = do_fork();
    if (pid == 0) {
        u32 term = 1u << (15 - 1);
        call(48 /* sigprocmask */, 1 /* SIG_BLOCK */, (i64)&term, 0, 0, 0, 0, 0);
        *(volatile int *)nowhere = 1;
        leave(1);
    }
    return pid;
}
// A child that hits a breakpoint and, let past it, exits with 66.
static i64 trapping_child(void) {
    i64 pid = do_fork();
    if (pid == 0) {
#if defined(__aarch64__)
        __asm__ volatile("brk #1");
#else
        __asm__ volatile("int3");
#endif
        leave(66);
    }
    return pid;
}

// Routine `id` of `target` with `port` (made a send right of, or none) and
// the `n` words at `a`.
static i64 with_port(u32 target, i32 id, u32 port, const u32 *a, u32 n) {
    m.w[6] = 1; // one descriptor: the port
    m.w[7] = port;
    m.w[8] = 0;
    m.w[9] = (port ? 20u /* MAKE_SEND */ : 19u /* COPY_SEND */) << 16;
    m.w[10] = 0; // NDR
    m.w[11] = 1;
    for (u32 i = 0; i < n; i++)
        m.w[12 + i] = a[i];
    return rpc(target, id, 6 + n, 1);
}
// task_set_exception_ports (or, `swap`, task_swap_exception_ports) of
// `task`: `port` for the types in `mask`.
static i64 set_ports(u32 task, int swap, u32 mask, u32 port, u32 behavior, u32 flavor) {
    u32 a[3] = {mask, behavior, flavor};
    return with_port(task, swap ? task_swap_exception_ports : task_set_exception_ports, port, a, 3);
}
// task_register_hardened_exception_handler, thread_adopt_exception_handler.
static i64 harden(u32 task, u32 key, u32 mask, u32 behavior, u32 flavor, u32 port) {
    u32 a[4] = {key, mask, behavior, flavor};
    return with_port(task, task_register_hardened_exception_handler, port, a, 4);
}
static i64 adopt(u32 thread, u32 port, u32 mask, u32 behavior, u32 flavor) {
    u32 a[3] = {mask, behavior, flavor};
    return with_port(thread, thread_adopt_exception_handler, port, a, 3);
}
// What a get or a swap answered: 32 port descriptors, the NDR record, the
// count, then the masks, behaviours and flavours, that many of each.
enum { TOLD = 7 + 3 * 32 + 2 };
static int told(u32 mask, u32 port, u32 behavior, u32 flavor) {
    if (!(m.h.bits & 0x80000000u) || m.w[6] != 32)
        return 0;
    u32 n = m.w[TOLD];
    for (u32 i = 0; i < n && i < 32; i++)
        if (m.w[TOLD + 1 + i] == mask)
            return m.w[7 + 3 * i] == port && m.w[TOLD + 1 + n + i] == behavior &&
                   m.w[TOLD + 1 + 2 * n + i] == flavor;
    return 0;
}

// Receive the exception message sent to `port`.
static i64 receive(u32 port) {
    return call(TRAP_mach_msg, (i64)&m, 2 /* RCV */, 0, sizeof m, port, 0, 0);
}
// Answer the message in `m` with `ret` and, if `words`, the state at
// `m.w[11]` (its flavour and count before it).
static i64 answer(i32 ret, u32 words) {
    u32 to = m.h.remote;
    m.h.bits = 18; // MOVE_SEND_ONCE
    m.h.size = 24 + 12 + (words ? 8 + 4 * words : 0);
    m.h.remote = to;
    m.h.local = 0;
    m.h.voucher = 0;
    m.h.id += 100;
    m.w[6] = 0; // NDR
    m.w[7] = 1;
    m.w[8] = (u32)ret;
    return call(TRAP_mach_msg, (i64)&m, 1 /* SEND */, m.h.size, 0, 0, 0, 0);
}

int main(void) {
    reply_port = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);
    u32 self = (u32)call(TRAP_task_self, 0, 0, 0, 0, 0, 0, 0);
    u32 port = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);
    u32 with_state = EXCEPTION_STATE_IDENTITY | MACH_EXCEPTION_CODES;
    u32 bad_access = 1u << EXC_BAD_ACCESS;

    // What can't be registered: the illegal type 0, a behaviour that is
    // none, a flavour that is no state.
    kv("bad_mask", (u64)set_ports(self, 0, 1, port, with_state, THREAD_STATE));
    kv("bad_behavior", (u64)set_ports(self, 0, bad_access, port, 9, THREAD_STATE));
    kv("bad_flavor", (u64)set_ports(self, 0, bad_access, port, with_state, 999));
    kv("set", (u64)set_ports(self, 0, bad_access, port, with_state, THREAD_STATE));
    m.w[8] = EXC_MASK_ALL;
    i64 r = rpc(self, task_get_exception_ports, 3, 0);
    kv("get", r == 0 && told(bad_access, port, with_state, THREAD_STATE) &&
                  told(EXC_MASK_ALL & ~bad_access, 0, 0, 0));

    // A child's fault: the message, and an answer with new registers.
    i64 pid = faulting_child();
    r = receive(port);
    kv("raise", r == 0 && m.h.id == mach_exception_raise_state_identity && m.h.local == port &&
                    (m.h.bits & 0x80000000u) && m.w[6] == 2);
    kv("codes", m.w[15] == EXC_BAD_ACCESS && m.w[16] == 2 && get64(17) == 1 /* INVALID_ADDRESS */ &&
                    get64(19) == 0x10);
    kv("state", m.w[21] == THREAD_STATE && m.w[22] == STATE_WORDS && get64(23 + 2 * REG_PC) != 0);
    int whose = -1;
    call(TRAP_pid_for_task, m.w[10], (i64)&whose, 0, 0, 0, 0, 0);
    kv("identity", m.w[7] != 0 && whose == pid);
    u64 sp = get64(23 + 2 * REG_SP);
    for (u32 i = 0; i < STATE_WORDS; i++)
        m.w[11 + i] = m.w[23 + i];
    m.w[9] = THREAD_STATE;
    m.w[10] = STATE_WORDS;
    put64(11 + 2 * REG_ARG, 55);
    set_pc(11, (u64)&leave);
#if !defined(__aarch64__)
    // (A function is entered with a return address on an aligned stack.)
    put64(11 + 2 * REG_SP, (sp & ~15UL) - 8);
#else
    (void)sp;
#endif
    kv("answer", (u64)answer(0, STATE_WORDS));
    kv("handled_exit", exit_code(pid));

    // Refused: the fault is the signal it would have been.
    pid = faulting_child();
    r = receive(port);
    kv("refuse", (u64)(r | answer(5 /* KERN_FAILURE */, 0)));
    kv("refused_exit", exit_code(pid));

    // Taken away (the old handler told), nobody is asked.
    r = set_ports(self, 1, bad_access, 0, 0, 0);
    kv("swap", r == 0 && told(bad_access, port, with_state, THREAD_STATE));
    m.w[8] = bad_access;
    r = rpc(self, task_get_exception_ports, 3, 0);
    kv("cleared", r == 0 && told(bad_access, 0, 0, 0));
    pid = faulting_child();
    kv("unhandled_exit", exit_code(pid));

    // A breakpoint, told with the thread's port alone: the handler moves
    // the thread past it through the port and says it is handled.
    u32 breakpoint = 1u << EXC_BREAKPOINT;
    kv("set_default",
       (u64)set_ports(self, 0, breakpoint, port, EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES, 0));
    pid = trapping_child();
    r = receive(port);
    u32 thread = m.w[7], reply_to = m.h.remote;
    i32 id = m.h.id;
    kv("breakpoint", r == 0 && id == mach_exception_raise && m.w[15] == EXC_BREAKPOINT &&
                         m.w[16] == 2);
    m.w[8] = THREAD_STATE;
    m.w[9] = STATE_WORDS;
    r = rpc(thread, thread_get_state, 4, 0);
#if defined(__aarch64__)
    // (The pc is at the brk; x86-64's is past the int3 already.)
    set_pc(10, pc_of(10) + 4);
#endif
    m.w[8] = THREAD_STATE;
    m.w[9] = STATE_WORDS;
    kv("step_over", (u64)(r | rpc(thread, thread_set_state, 4 + STATE_WORDS, 0)));
    m.h.remote = reply_to;
    m.h.id = id;
    kv("answer_default", (u64)answer(0, 0));
    kv("breakpoint_exit", exit_code(pid));

    // A handler whose port is dead is none.
    u32 dead = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);
    r = set_ports(self, 0, bad_access, dead, with_state, THREAD_STATE);
    r |= call(TRAP_mod_refs, self, dead, 1 /* RECEIVE */, -1, 0, 0, 0);
    kv("dead_handler", (u64)r);
    pid = faulting_child();
    kv("dead_handler_exit", exit_code(pid));

    // The identity-protected behaviour: the thread's ID and a token for
    // its task in place of their ports (with 64-bit codes only).
    u32 protected = EXCEPTION_STATE_IDENTITY_PROTECTED | MACH_EXCEPTION_CODES;
    kv("protected_narrow",
       (u64)set_ports(self, 0, bad_access, port, EXCEPTION_IDENTITY_PROTECTED, THREAD_STATE));
    kv("set_protected", (u64)set_ports(self, 0, bad_access, port, protected, THREAD_STATE));
    pid = faulting_child();
    r = receive(port);
    kv("protected", r == 0 && m.h.id == mach_exception_raise_state_identity_protected &&
                        m.w[6] == 1 && get64(12) != 0 && m.w[14] == EXC_BAD_ACCESS && m.w[15] == 2 &&
                        get64(18) == 0x10 && m.w[20] == THREAD_STATE && m.w[21] == STATE_WORDS);
    static u32 state[STATE_WORDS];
    for (u32 i = 0; i < STATE_WORDS; i++)
        state[i] = m.w[22 + i];
    u32 token = m.w[7];
    reply_to = m.h.remote;
    id = m.h.id;
    // The token names the task: its port, for who may have it.
    m.w[8] = 0; // TASK_FLAVOR_CONTROL
    r = rpc(token, task_identity_token_get_task_port, 3, 0);
    whose = -1;
    call(TRAP_pid_for_task, m.w[7], (i64)&whose, 0, 0, 0, 0, 0);
    kv("token", r == 0 && whose == pid);
    m.w[8] = 9;
    kv("token_flavor", (u64)rpc(token, task_identity_token_get_task_port, 3, 0));
    m.h.remote = reply_to;
    m.h.id = id;
    m.w[9] = THREAD_STATE;
    m.w[10] = STATE_WORDS;
    for (u32 i = 0; i < STATE_WORDS; i++)
        m.w[11 + i] = state[i];
    sp = get64(11 + 2 * REG_SP);
    put64(11 + 2 * REG_ARG, 56);
    set_pc(11, (u64)&leave);
#if !defined(__aarch64__)
    put64(11 + 2 * REG_SP, (sp & ~15UL) - 8);
#endif
    kv("answer_protected", (u64)answer(0, STATE_WORDS));
    kv("protected_exit", exit_code(pid));

    // A handler that doesn't answer: a signal that is to kill the process
    // ends the thread's wait, and the process dies of it (the message's
    // reply right is still held here).
    pid = faulting_child();
    r = receive(port);
    kv("unanswered", (u64)(r | call(37 /* kill */, pid, 15 /* SIGTERM */, 1, 0, 0, 0, 0)));
    kv("unanswered_exit", exit_code(pid));
    // One the thread blocks doesn't: the wait goes on until the answer,
    // which sends the thread to exit.
    pid = deaf_faulting_child();
    r = receive(port);
    for (u32 i = 0; i < STATE_WORDS; i++)
        state[i] = m.w[22 + i];
    reply_to = m.h.remote;
    id = m.h.id;
    r |= call(37 /* kill */, pid, 15 /* SIGTERM */, 1, 0, 0, 0, 0);
    m.h.remote = reply_to;
    m.h.id = id;
    m.w[9] = THREAD_STATE;
    m.w[10] = STATE_WORDS;
    for (u32 i = 0; i < STATE_WORDS; i++)
        m.w[11 + i] = state[i];
    sp = get64(11 + 2 * REG_SP);
    put64(11 + 2 * REG_ARG, 57);
    set_pc(11, (u64)&leave);
#if !defined(__aarch64__)
    put64(11 + 2 * REG_SP, (sp & ~15UL) - 8);
#endif
    kv("blocked_signal", (u64)(r | answer(0, STATE_WORDS)));
    kv("blocked_signal_exit", exit_code(pid));
    set_ports(self, 0, bad_access, 0, 0, 0);

    // A hardened handler: one port, made for it, registered once with a
    // key; a thread adopts it, for no more than was registered.
    struct {
        u32 flags, qlimit;
        u64 more[2];
    } options = {0x8000 /* MPO_EXCEPTION_PORT */, 0, {0, 0}};
    u32 hard = 0, key = 0xa7000000;
    r = call(TRAP_port_construct, self, (i64)&options, 0, (i64)&hard, 0, 0, 0);
    u32 me = (u32)call(TRAP_thread_self, 0, 0, 0, 0, 0, 0, 0);
    kv("construct", (u64)r);
    kv("harden_plain", (u64)harden(self, key, bad_access, protected, THREAD_STATE, port));
    kv("adopt_early", (u64)adopt(me, hard, bad_access, protected, THREAD_STATE));
    kv("harden_unkeyed", (u64)harden(self, 1, bad_access, protected, THREAD_STATE, hard));
    kv("harden", (u64)harden(self, key, bad_access, protected, THREAD_STATE, hard));
    kv("harden_twice", (u64)harden(self, key, bad_access, protected, THREAD_STATE, hard));
    kv("adopt_other", (u64)adopt(me, port, bad_access, protected, THREAD_STATE));
    kv("adopt_more", (u64)adopt(me, hard, bad_access | breakpoint, protected, THREAD_STATE));
    kv("adopt", (u64)adopt(me, hard, bad_access, protected, THREAD_STATE));
    m.w[8] = bad_access;
    r = rpc(me, thread_get_exception_ports, 3, 0);
    kv("adopted", r == 0 && told(bad_access, hard, protected, THREAD_STATE));
    kv("adopt_none", (u64)adopt(me, 0, bad_access, protected, THREAD_STATE));
    m.w[8] = bad_access;
    r = rpc(me, thread_get_exception_ports, 3, 0);
    kv("unadopted", r == 0 && told(bad_access, 0, 0, 0));
    out("done\n");
    return 0;
}
