// One task reading and changing another's memory and registers through
// its task port, asked the way libsystem's MIG stubs ask (no libSystem):
// one `key=value` line per check for tests/darwin.rs (arm64, on rsemu) and
// tests/darwin/x86.rs (x86-64, on KVM and rsemu) to compare. Built
// freestanding like probe.c; the messages are the same on both.
//
// A forked child waits to be told to go and exits with `answer`. Its
// parent gets its port (`task_for_pid`), reads its memory, finds the
// region, takes its write permission away and gives it back, writes the
// answer and the word to go. A second child is stopped where it sleeps and
// sent to `leave` with an argument by `thread_set_state`.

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
    TRAP_reply_port = -26, TRAP_task_self = -28, TRAP_mach_msg = -31,
    TRAP_task_for_pid = -45, TRAP_pid_for_task = -46,
};
// Routines of the task, thread_act and mach_vm subsystems.
enum {
    task_threads = 3402, task_info = 3405, thread_get_state = 3603, thread_set_state = 3604,
    thread_suspend = 3605, thread_resume = 3606, mach_vm_protect = 4802, mach_vm_write = 4806,
    mach_vm_read_overwrite = 4808, mach_vm_remap = 4813, mach_vm_region_recurse = 4815,
    mach_vm_remap_new = 4821,
};
enum { MACH_TASK_BASIC_INFO = 20 };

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

static volatile int go;
static volatile int answer = 7;
static char secret[24] = "the child's own words";

static void nap(void) {
    i64 tv[2] = {0, 2000};
    call(SYS_select, 0, 0, 0, 0, (i64)tv, 0, 0);
}
static void leave(u64 code) {
    for (;;)
        call(SYS_exit, (i64)code, 0, 0, 0, 0, 0, 0);
}
static i64 waiting_child(void) {
    i64 pid = do_fork();
    if (pid == 0) {
        while (!go)
            nap();
        leave((u64)answer);
    }
    return pid;
}
static u64 exit_code(i64 pid) {
    int st = -1;
    call(SYS_wait4, pid, (i64)&st, 0, 0, 0, 0, 0);
    return st & 0x7f ? 1000 + (u64)(st & 0x7f) : (u64)(st >> 8) & 0xff;
}

static i64 read_from(u32 task, u64 at, void *to, u64 len) {
    put64(8, at);
    put64(10, len);
    put64(12, (u64)to);
    i64 r = rpc(task, mach_vm_read_overwrite, 8, 0);
    return r ? r : (get64(9) == len ? 0 : -1);
}
static i64 write_to(u32 task, u64 at, const void *from, u32 len) {
    m.w[6] = 1; // one descriptor: the bytes, out of line
    put64(7, (u64)from);
    m.w[9] = 0x01000100; // MACH_MSG_OOL_DESCRIPTOR, a virtual copy
    m.w[10] = len;
    m.w[11] = 0; // NDR
    m.w[12] = 1;
    put64(13, at);
    m.w[15] = len;
    return rpc(task, mach_vm_write, 10, 1);
}
static i64 protect(u32 task, u64 at, u64 len, u32 prot) {
    put64(8, at);
    put64(10, len);
    m.w[12] = 0;
    m.w[13] = prot;
    return rpc(task, mach_vm_protect, 8, 0);
}
static u32 port_of(u32 self, i64 pid) {
    u32 task = 0;
    return call(TRAP_task_for_pid, self, pid, (i64)&task, 0, 0, 0, 0) ? 0 : task;
}

// mach_vm_remap of `len` bytes at `src` in task `from` into this one,
// anywhere: the pages themselves (`copy` 0) or a copy of them, a forked
// child's share of the mapping as `inherit` says (VM_INHERIT_SHARE 0,
// _COPY 1, _NONE 2). The mapping's address at `*at`.
static i64 remap(u32 self, u32 from, u64 src, u64 len, u32 copy, u32 inherit, u64 *at) {
    m.w[6] = 1; // one descriptor: the source task's port
    m.w[7] = from;
    m.w[8] = 0;
    m.w[9] = 19 << 16; // MACH_MSG_PORT_DESCRIPTOR, COPY_SEND
    m.w[10] = 0; // NDR
    m.w[11] = 1;
    put64(12, 0);
    put64(14, len);
    put64(16, 0);
    m.w[18] = 1; // VM_FLAGS_ANYWHERE
    put64(19, src);
    m.w[21] = copy;
    m.w[22] = inherit;
    i64 r = rpc(self, mach_vm_remap, 17, 1);
    if (r == 0)
        *at = get64(9);
    return r;
}
// VM_FLAGS_ANYWHERE, and what a call adds to it.
static u32 remap_flags = 1;
// What the last mach_vm_remap_new said the mapping allows.
static u32 remap_cur;
// mach_vm_remap_new: the same, the mapping protected as `cur` within `max`.
static i64 remap_new(u32 self, u32 from, u64 src, u64 len, u32 copy, u32 cur, u32 max,
                     u32 inherit, u64 *at) {
    m.w[6] = 1;
    m.w[7] = from;
    m.w[8] = 0;
    m.w[9] = 19 << 16;
    m.w[10] = 0;
    m.w[11] = 1;
    put64(12, 0);
    put64(14, len);
    put64(16, 0);
    m.w[18] = remap_flags;
    put64(19, src);
    m.w[21] = copy;
    m.w[22] = cur;
    m.w[23] = max;
    m.w[24] = inherit;
    i64 r = rpc(self, mach_vm_remap_new, 19, 1);
    if (r == 0) {
        *at = get64(9);
        remap_cur = m.w[11];
    }
    return r;
}

// Pages of their own (zero until written), for mach_vm_remap.
static volatile char twice[4][PAGE] __attribute__((aligned(PAGE)));

int main(void) {
    reply_port = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);
    u32 self = (u32)call(TRAP_task_self, 0, 0, 0, 0, 0, 0, 0);

    // Its own task: sizes that make sense.
    m.w[8] = MACH_TASK_BASIC_INFO;
    m.w[9] = 12;
    i64 r = rpc(self, task_info, 4, 0);
    kv("own_info", r == 0 && m.w[9] == 12 && get64(12) > 0 && get64(10) >= get64(12));
    m.w[8] = 99;
    m.w[9] = 12;
    kv("bad_flavor", (u64)rpc(self, task_info, 4, 0));

    i64 pid = waiting_child();
    u32 task = port_of(self, pid);
    kv("task_for_pid", task != 0 && task != self);
    int found = -1;
    call(TRAP_pid_for_task, task, (i64)&found, 0, 0, 0, 0, 0);
    kv("pid_for_task", found == pid);
    kv("launchd_refused", port_of(self, 1) == 0);
    kv("nobody_refused", port_of(self, 4242) == 0);

    // The child's memory, not the parent's copy of it.
    secret[4] = 'P';
    char buf[sizeof secret];
    r = read_from(task, (u64)secret, buf, sizeof secret);
    kv("read", r == 0 && same(buf, "the child's own words"));
    kv("read_hole", (u64)read_from(task, 8, buf, 8));
    put64(8, (u64)secret);
    m.w[10] = 4;
    m.w[11] = 19;
    r = rpc(task, mach_vm_region_recurse, 6, 0);
    kv("region", r == 0 && get64(9) <= (u64)secret && get64(9) + get64(11) > (u64)secret &&
                     m.w[13] == 0 && m.w[14] == 19 && m.w[15] == 3);
    // Write permission taken away, a write is refused; given back, it
    // lands: the child exits with what was written.
    u64 page = (u64)&answer & ~(u64)(PAGE - 1);
    int forty_two = 42, one = 1;
    kv("protect", (u64)protect(task, page, PAGE, 1));
    kv("write_refused", (u64)write_to(task, (u64)&answer, &forty_two, 4));
    kv("unprotect", (u64)protect(task, page, PAGE, 3));
    kv("write", (u64)(write_to(task, (u64)&answer, &forty_two, 4) |
                      write_to(task, (u64)&go, &one, 4)));
    kv("child_exit", exit_code(pid));
    kv("own_untouched", answer == 7 && go == 0);

    // A second child, stopped where it sleeps and sent elsewhere.
    pid = waiting_child();
    task = port_of(self, pid);
    for (int i = 0; i < 4; i++)
        nap();
    r = rpc(task, task_threads, 0, 0);
    u32 thread = 0;
    if (r == 0 && (m.h.bits & 0x80000000u) && m.w[10] == 1)
        thread = *(u32 *)get64(7);
    kv("threads", thread != 0);
    kv("suspend", (u64)rpc(thread, thread_suspend, 0, 0));
    m.w[8] = THREAD_STATE;
    m.w[9] = STATE_WORDS;
    r = rpc(thread, thread_get_state, 4, 0);
    // (The child's stack is the parent's: it was forked.)
    u64 sp = get64(10 + 2 * REG_SP), here = (u64)&sp;
    kv("get_state", r == 0 && m.w[9] == STATE_WORDS && sp > here - (1 << 20) &&
                        sp < here + (1 << 20));
    m.w[8] = THREAD_STATE;
    m.w[9] = 3;
    kv("small_state", rpc(thread, thread_get_state, 4, 0) != 0);
    m.w[8] = THREAD_STATE;
    m.w[9] = STATE_WORDS;
    rpc(thread, thread_get_state, 4, 0);
    put64(10 + 2 * REG_ARG, 77);
    put64(10 + 2 * REG_PC, (u64)&leave);
#if !defined(__aarch64__)
    // (A function is entered with a return address on an aligned stack.)
    put64(10 + 2 * REG_SP, (sp & ~15UL) - 8);
#endif
    m.w[8] = THREAD_STATE;
    m.w[9] = STATE_WORDS;
    kv("set_state", (u64)rpc(thread, thread_set_state, 4 + STATE_WORDS, 0));
    kv("resume", (u64)rpc(thread, thread_resume, 0, 0));
    kv("resume_again", (u64)rpc(thread, thread_resume, 0, 0));
    kv("sent_exit", exit_code(pid));

    // A page of its own mapped a second time: one memory, both ways. A copy
    // is another memory.
    u64 at = 0;
    r = remap(self, self, (u64)twice[0], PAGE, 0, 1, &at);
    volatile char *alias = (volatile char *)at;
    kv("remap", (u64)r);
    if (r == 0) {
        twice[0][0] = 5;
        alias[1] = 6;
        kv("remap_same", alias[0] == 5 && twice[0][1] == 6 && at != (u64)twice[0]);
    }
    u64 copy_at = 0;
    r = remap(self, self, (u64)twice[0], PAGE, 1, 1, &copy_at);
    twice[0][2] = 7;
    kv("remap_copy", r == 0 && ((volatile char *)copy_at)[0] == 5 &&
                         ((volatile char *)copy_at)[2] == 0 && alias[2] == 7);
    // A forked child has copies of both mappings (VM_INHERIT_COPY): what it
    // stores stays its own, in each.
    pid = do_fork();
    if (pid == 0) {
        twice[0][3] = 9;
        leave((u64)(alias[3] + 10 * alias[0] + 100 * twice[0][3]));
    }
    u64 code = exit_code(pid);
    kv("remap_fork_copy", code == 950 % 256 && twice[0][3] == 0 && alias[3] == 0);
    // A mapping made to be shared with a child (VM_INHERIT_SHARE) is: the
    // child's store through it is read here, through both.
    u64 share_at = 0;
    r = remap(self, self, (u64)twice[1], PAGE, 0, 0, &share_at);
    volatile char *shared = (volatile char *)share_at;
    pid = do_fork();
    if (pid == 0) {
        shared[0] = 33;
        twice[1][1] = 44; // the child's own copy of the source
        leave(0);
    }
    code = exit_code(pid);
    kv("remap_fork_share", r == 0 && code == 0 && shared[0] == 33 && twice[1][0] == 33 &&
                               twice[1][1] == 0);
    kv("remap_bad_inherit", (u64)remap(self, self, (u64)twice[0], PAGE, 0, 7, &at));
    kv("remap_hole", (u64)remap(self, self, 8 * PAGE, PAGE, 0, 1, &at));

    // The newer call: a mapping that only reads stays that way, and none
    // may be given what its source doesn't allow.
    u64 ro_at = 0;
    r = remap_new(self, self, (u64)twice[2], PAGE, 0, 1, 1, 2, &ro_at);
    twice[2][0] = 4;
    kv("remap_new_ro", r == 0 && ((volatile char *)ro_at)[0] == 4);
    kv("remap_new_ro_stays", (u64)protect(self, ro_at, PAGE, 3));
    protect(self, (u64)twice[3], PAGE, 1);
    kv("remap_new_refused", (u64)remap_new(self, self, (u64)twice[3], PAGE, 0, 3, 3, 1, &at));
    kv("remap_new_inside", (u64)remap_new(self, self, (u64)twice[2], PAGE, 0, 3, 1, 1, &at));
    // VM_FLAGS_RESILIENT_CODESIGN: a mapping to read, asked for with no
    // protection at all (as the tools that inspect a task ask).
    remap_flags = 1 | 0x20;
    r = remap_new(self, self, (u64)twice[2], PAGE, 0, 0, 1, 1, &at);
    remap_flags = 1;
    kv("remap_resilient", r == 0 && remap_cur == 1 && ((volatile char *)at)[0] == 4);

    // A child's page shared into its parent: the parent's stores are the
    // child's memory, which exits with what was stored.
    pid = waiting_child();
    task = port_of(self, pid);
    u64 theirs = 0;
    page = (u64)&answer & ~(u64)(PAGE - 1);
    r = remap(self, task, page, PAGE, 0, 1, &theirs);
    kv("remap_child", (u64)r);
    if (r == 0) {
        *(volatile int *)(theirs + ((u64)&answer - page)) = 61;
        u64 gp = (u64)&go & ~(u64)(PAGE - 1);
        if (gp == page)
            *(volatile int *)(theirs + ((u64)&go - page)) = 1;
        else
            write_to(task, (u64)&go, &one, 4);
    }
    kv("remap_child_exit", exit_code(pid));
    kv("remap_own_untouched", answer == 7 && go == 0);
    out("done\n");
    return 0;
}
