// A thread's registers as Mach tells them to a program that authenticates
// its pointers, and takes them back (no libSystem): one `key=value` line
// per check for tests/darwin/arm64e.rs, which runs it as arm64e (every
// key: the state is signed) and as arm64 (it is plain).
//
// The thread's own state through its port, each pointer checked against
// what the instructions themselves sign; a forked child stopped where it
// sleeps and sent elsewhere by a state whose pc is signed the way
// libsystem's `arm_thread_state64_set_pc_fptr` signs one; and one sent by
// a pc nothing signed, which a thread with keys does not survive.

#include "mig.h"

enum { TRAP_thread_self = -27, TRAP_task_for_pid = -45 };
enum {
    task_threads = 3402, thread_get_state = 3603, thread_set_state = 3604, thread_suspend = 3605,
    thread_resume = 3606,
};
// ARM_THREAD_STATE64: x0 to x28, fp, lr, sp, pc, cpsr and flags; where
// they are in a reply (after the return code and the count).
enum { FLAVOR = 6, WORDS = 68, STATE = 10, FP = 29, LR = 30, SP = 31, PC = 32, FLAGS = 67 };
// The flags, and the names' discriminators
// (`ptrauth_string_discriminator`).
enum { NO_PTRAUTH = 1, IB_SIGNED_LR = 2, KERNEL_SIGNED_PC = 4, KERNEL_SIGNED_LR = 8 };
enum { DISC_PC = 0x7481, DISC_LR = 0x77d3, DISC_SP = 0xcbed, DISC_FP = 0x4517 };

// The instructions: a code or data pointer without its authentication
// code, and signed with the A instruction or A data key against `mod`.
u64 plain_code(u64 p);
u64 plain_data(u64 p);
u64 sign_code(u64 p, u64 mod);
u64 sign_data(u64 p, u64 mod);
__asm__(".text\n"
        ".p2align 2\n"
        ".globl _plain_code, _plain_data, _sign_code, _sign_data\n"
        "_plain_code: xpaci x0\n    ret\n"
        "_plain_data: xpacd x0\n    ret\n"
        "_sign_code: pacia x0, x1\n    ret\n"
        "_sign_data: pacda x0, x1\n    ret\n");

static void nap(void) {
    i64 tv[2] = {0, 2000};
    call(SYS_select, 0, 0, 0, 0, (i64)tv, 0, 0);
}
static i64 napping_child(void) {
    i64 pid = do_fork();
    if (pid == 0) {
        for (;;)
            nap();
    }
    return pid;
}

// thread_get_state of `thread` into `m`: its return code.
static i64 get_state(u32 thread) {
    m.w[8] = FLAVOR;
    m.w[9] = WORDS;
    i64 r = rpc(thread, thread_get_state, 4, 0);
    return r ? r : m.w[9] != WORDS;
}
// The state in `m` (as a reply has it) set on `thread`.
static i64 set_state(u32 thread) {
    m.w[8] = FLAVOR;
    m.w[9] = WORDS;
    return rpc(thread, thread_set_state, 4 + WORDS, 0);
}
// Whether the state in `m` has each pointer as its flags say: plain, or
// signed against its name (a return address the thread signed with its
// own key is let be).
static int sealed(void) {
    u32 flags = m.w[STATE + FLAGS];
    u64 fp = get64(STATE + 2 * FP), lr = get64(STATE + 2 * LR);
    u64 sp = get64(STATE + 2 * SP), pc = get64(STATE + 2 * PC);
    if (flags & NO_PTRAUTH)
        return pc == plain_code(pc) && lr == plain_code(lr) && sp == plain_data(sp) &&
               fp == plain_data(fp);
    return pc == sign_code(plain_code(pc), DISC_PC) &&
           ((flags & IB_SIGNED_LR) || lr == sign_code(plain_code(lr), DISC_LR)) &&
           sp == sign_data(plain_data(sp), DISC_SP) && (!fp || fp == sign_data(plain_data(fp), DISC_FP));
}
// The one thread of the child `pid`, suspended, its state in `m`: its
// port, or 0.
static u32 stopped(u32 self, i64 pid) {
    u32 task = 0;
    if (call(TRAP_task_for_pid, self, pid, (i64)&task, 0, 0, 0, 0))
        return 0;
    for (int i = 0; i < 4; i++)
        nap();
    i64 r = rpc(task, task_threads, 0, 0);
    if (r || !(m.h.bits & 0x80000000u) || m.w[10] != 1)
        return 0;
    u32 thread = *(u32 *)get64(7);
    if (rpc(thread, thread_suspend, 0, 0) || get_state(thread))
        return 0;
    return thread;
}

int main(void) {
    reply_port = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);
    u32 self = (u32)call(TRAP_task_self, 0, 0, 0, 0, 0, 0, 0);
    u32 me = (u32)call(TRAP_thread_self, 0, 0, 0, 0, 0, 0, 0);
    // (A function's address, taken, is a signed pointer in arm64e code.)
    u64 to = plain_code((u64)&leave);

    // The thread's own: where it is, and each pointer as the flags say.
    u64 here = (u64)&self;
    i64 r = get_state(me);
    u32 flags = m.w[STATE + FLAGS];
    u64 sp = plain_data(get64(STATE + 2 * SP)), pc = plain_code(get64(STATE + 2 * PC));
    kv("own", r == 0 && sp > here - (1 << 20) && sp < here + (1 << 20) && pc > to - (1 << 20) &&
                  pc < to + (1 << 20));
    // What says how: the kernel signed pc and lr, or nothing is signed.
    kv("own_flags", flags & ~(u32)IB_SIGNED_LR);
    kv("own_sealed", (u64)sealed());

    // A child stopped where it sleeps: its state, told the same way, and
    // set with x0 and a pc signed for it — it goes there.
    i64 pid = napping_child();
    u32 thread = stopped(self, pid);
    kv("other", thread != 0);
    kv("other_flags", m.w[STATE + FLAGS] & ~(u32)IB_SIGNED_LR);
    kv("other_sealed", (u64)sealed());
    int keyed = !(m.w[STATE + FLAGS] & NO_PTRAUTH);
    put64(STATE, 77);
    put64(STATE + 2 * PC, keyed ? sign_code(to, DISC_PC) : to);
    m.w[STATE + FLAGS] &= ~(u32)KERNEL_SIGNED_PC;
    kv("set", (u64)(set_state(thread) | rpc(thread, thread_resume, 0, 0)));
    kv("sent_exit", exit_code(pid));

    // One whose pc nothing signed, said to be plain: a thread with keys
    // has it authenticated all the same, and faults where it is sent.
    pid = napping_child();
    thread = stopped(self, pid);
    put64(STATE, 78);
    put64(STATE + 2 * PC, to);
    m.w[STATE + FLAGS] = NO_PTRAUTH;
    kv("set_unsigned", (u64)(set_state(thread) | rpc(thread, thread_resume, 0, 0)));
    // (78, or 1000 for whichever signal the fault is.)
    u64 code = exit_code(pid);
    kv("unsigned_exit", code > 1000 ? 1000 : code);
    out("done\n");
    return 0;
}
