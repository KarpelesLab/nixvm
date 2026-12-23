// Exceptions as Mach messages, through libSystem (built on a Mac against
// its SDK; arm64 and arm64e): a thread's bad access caught by a handler
// thread of its own process, which mends the register and lets it go on;
// the thread's handler asked before the task's, and the signal after
// both; a forked child's exception answered by its parent through the
// port it inherited, with new registers in the answer; a handler that
// dies without answering; a hardened handler, which a thread adopts and
// whose answer only sends the thread elsewhere. One line per part
// for tests/darwin.rs to compare; it prints the same on macOS itself.
//
// The messages are mach_exc's (64-bit codes), laid out here as its
// interface definition says (the SDK has no header for them).

#include <mach/mach.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

// (Not in the SDK's headers; its interface definition has it.)
extern kern_return_t task_identity_token_get_task_port(task_id_token_t, task_flavor_t,
                                                       mach_port_t *);

#pragma pack(push, 4)
// mach_exception_raise (2405) and, with the state, _state_identity (2407).
typedef struct {
    mach_msg_header_t head;
    mach_msg_body_t body;
    mach_msg_port_descriptor_t thread;
    mach_msg_port_descriptor_t task;
    NDR_record_t ndr;
    exception_type_t exception;
    mach_msg_type_number_t code_count;
    int64_t code[2];
    int flavor;
    mach_msg_type_number_t state_count;
    natural_t state[ARM_THREAD_STATE64_COUNT];
    char trailer[64];
} raise_t;
// mach_exception_raise_state_identity_protected (2410): the thread's ID
// and a token for its task in place of their ports.
typedef struct {
    mach_msg_header_t head;
    mach_msg_body_t body;
    mach_msg_port_descriptor_t token;
    NDR_record_t ndr;
    uint64_t thread_id;
    exception_type_t exception;
    mach_msg_type_number_t code_count;
    int64_t code[2];
    int flavor;
    mach_msg_type_number_t state_count;
    natural_t state[ARM_THREAD_STATE64_COUNT];
    char trailer[64];
} protected_t;
typedef struct {
    mach_msg_header_t head;
    NDR_record_t ndr;
    kern_return_t ret;
    int flavor;
    mach_msg_type_number_t state_count;
    natural_t state[ARM_THREAD_STATE64_COUNT];
} reply_t;
#pragma pack(pop)

static int good = 4242;
#define NOWHERE ((int *)0x10)

// Read through a pointer kept in x9: what a handler finds there, and
// mends.
static int __attribute__((noinline)) peek(int *from) {
    register int *p __asm__("x9") = from;
    int v;
    __asm__ volatile("ldr %w[v], [x9]" : [v] "=r"(v) : "r"(p) : "memory");
    return v;
}

static mach_port_t new_port(void) {
    mach_port_t p = MACH_PORT_NULL;
    mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &p);
    mach_port_insert_right(mach_task_self(), p, p, MACH_MSG_TYPE_MAKE_SEND);
    return p;
}

static int receive_as(mach_port_t port, mach_msg_header_t *m, mach_msg_size_t size) {
    memset(m, 0, size);
    return mach_msg(m, MACH_RCV_MSG, 0, size, port, MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) ==
           KERN_SUCCESS;
}
static int receive(mach_port_t port, raise_t *m) { return receive_as(port, &m->head, sizeof *m); }

// Answer the message `m` is the header of with `ret` (and `state`, if any).
static int answer_to(const mach_msg_header_t *m, kern_return_t ret,
                     const arm_thread_state64_t *state) {
    reply_t r;
    memset(&r, 0, sizeof r);
    r.head.msgh_bits = MACH_MSGH_BITS(MACH_MSGH_BITS_REMOTE(m->msgh_bits), 0);
    r.head.msgh_remote_port = m->msgh_remote_port;
    r.head.msgh_id = m->msgh_id + 100;
    r.ndr = NDR_record;
    r.ret = ret;
    r.head.msgh_size = sizeof r.head + sizeof r.ndr + sizeof r.ret;
    if (state) {
        r.flavor = ARM_THREAD_STATE64;
        r.state_count = ARM_THREAD_STATE64_COUNT;
        memcpy(r.state, state, sizeof *state);
        r.head.msgh_size = sizeof r;
    }
    return mach_msg(&r.head, MACH_SEND_MSG, r.head.msgh_size, 0, MACH_PORT_NULL,
                    MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) == KERN_SUCCESS;
}
static int answer(const raise_t *m, kern_return_t ret, const arm_thread_state64_t *state) {
    return answer_to(&m->head, ret, state);
}

// Point the faulting thread's x9 at something readable, through its port.
static int mend(mach_port_t thread, int *was_nowhere) {
    arm_thread_state64_t s;
    mach_msg_type_number_t n = ARM_THREAD_STATE64_COUNT;
    if (thread_get_state(thread, ARM_THREAD_STATE64, (thread_state_t)&s, &n) != KERN_SUCCESS)
        return 0;
    *was_nowhere = s.__x[9] == (uint64_t)NOWHERE;
    s.__x[9] = (uint64_t)&good;
    return thread_set_state(thread, ARM_THREAD_STATE64, (thread_state_t)&s, n) == KERN_SUCCESS;
}

struct work {
    mach_port_t handler; // its thread's handler, if any
    int registered, value;
    uint64_t tid;
};

// Where a hardened handler sends the thread: it says what x9 still held,
// and ends the thread.
static volatile uint64_t landed, landed_x9;
void landing_c(uint64_t x9) {
    landed_x9 = x9;
    landed = 1;
    pthread_exit(NULL);
}
extern void landing(void);
__asm__(".text\n.p2align 2\n.globl _landing\n_landing:\n\tmov x0, x9\n\tb _landing_c\n");

#define PROTECTED (EXCEPTION_STATE_IDENTITY_PROTECTED | MACH_EXCEPTION_CODES)
// The key a hardened handler's answers are signed with: the top byte of a
// thread state's flags.
#define KEY 0xa7000000u

// A thread that takes the task's hardened handler as its own, and faults.
static void *adopter(void *arg) {
    struct work *w = arg;
    pthread_threadid_np(NULL, &w->tid);
    w->registered = thread_adopt_exception_handler(mach_thread_self(), w->handler,
                                                   EXC_MASK_BAD_ACCESS, PROTECTED,
                                                   ARM_THREAD_STATE64) == KERN_SUCCESS;
    if (w->registered)
        w->value = peek(NOWHERE);
    return NULL;
}

static void *worker(void *arg) {
    struct work *w = arg;
    if (w->handler)
        w->registered =
            thread_set_exception_ports(mach_thread_self(), EXC_MASK_BAD_ACCESS, w->handler,
                                       EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES,
                                       ARM_THREAD_STATE64) == KERN_SUCCESS;
    w->value = peek(NOWHERE);
    return NULL;
}

// Refuse the next exception at each of two ports, in order.
static mach_port_t refuse_ports[2];
static int refused;
static void *refuser(void *arg) {
    (void)arg;
    raise_t r;
    refused = receive(refuse_ports[0], &r) && answer(&r, KERN_FAILURE, NULL) &&
              receive(refuse_ports[1], &r) && answer(&r, KERN_FAILURE, NULL);
    return NULL;
}

static sigjmp_buf out;
static volatile sig_atomic_t signalled;
static void on_segv(int sig) {
    signalled = sig;
    siglongjmp(out, 1);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    mach_port_t self = mach_task_self();
    raise_t m;

    // A thread's own handler, served by another thread of the process.
    mach_port_t mine = new_port();
    struct work w = {mine, 0, 0, 0};
    pthread_t th;
    pthread_create(&th, NULL, worker, &w);
    int caught = receive(mine, &m) && m.head.msgh_id == 2405 &&
                 (m.head.msgh_bits & MACH_MSGH_BITS_COMPLEX) && m.body.msgh_descriptor_count == 2 &&
                 m.exception == EXC_BAD_ACCESS && m.code_count == 2 &&
                 m.code[0] == KERN_INVALID_ADDRESS && m.code[1] == (int64_t)NOWHERE;
    int whose = m.thread.name == pthread_mach_thread_np(th) && m.task.name == self;
    arm_exception_state64_t es;
    mach_msg_type_number_t n = ARM_EXCEPTION_STATE64_COUNT;
    int far = thread_get_state(m.thread.name, ARM_EXCEPTION_STATE64, (thread_state_t)&es, &n) ==
                  KERN_SUCCESS &&
              es.__far == (uint64_t)NOWHERE;
    int was = 0;
    int fixed = mend(m.thread.name, &was) && was && answer(&m, KERN_SUCCESS, NULL);
    pthread_join(th, NULL);
    printf("own registered=%d caught=%d whose=%d far=%d fixed=%d value=%d\n", w.registered, caught,
           whose, far, fixed, w.value);

    // The thread's handler first; refused there, the task's; refused
    // there too, the signal.
    mach_port_t tasks = new_port();
    exception_mask_t masks[EXC_TYPES_COUNT];
    mach_port_t handlers[EXC_TYPES_COUNT];
    exception_behavior_t behaviors[EXC_TYPES_COUNT];
    thread_state_flavor_t flavors[EXC_TYPES_COUNT];
    mach_msg_type_number_t count = EXC_TYPES_COUNT;
    int set = task_set_exception_ports(self, EXC_MASK_BAD_ACCESS | EXC_MASK_BAD_INSTRUCTION, tasks,
                                       EXCEPTION_STATE_IDENTITY | MACH_EXCEPTION_CODES,
                                       ARM_THREAD_STATE64) == KERN_SUCCESS;
    int told = task_get_exception_ports(self, EXC_MASK_BAD_ACCESS | EXC_MASK_BAD_INSTRUCTION, masks,
                                        &count, handlers, behaviors, flavors) == KERN_SUCCESS &&
               count == 1 && masks[0] == (EXC_MASK_BAD_ACCESS | EXC_MASK_BAD_INSTRUCTION) &&
               handlers[0] == tasks &&
               behaviors[0] == (exception_behavior_t)(EXCEPTION_STATE_IDENTITY | MACH_EXCEPTION_CODES) &&
               flavors[0] == ARM_THREAD_STATE64;
    w = (struct work){mine, 0, 0, 0};
    pthread_create(&th, NULL, worker, &w);
    int thread_first = receive(mine, &m) && m.head.msgh_id == 2405 && answer(&m, KERN_FAILURE, NULL);
    int then_task = receive(tasks, &m) && m.head.msgh_id == 2407 && m.exception == EXC_BAD_ACCESS &&
                    m.flavor == ARM_THREAD_STATE64 && m.state_count == ARM_THREAD_STATE64_COUNT;
    arm_thread_state64_t s;
    memcpy(&s, m.state, sizeof s);
    int state = s.__x[9] == (uint64_t)NOWHERE;
    s.__x[9] = (uint64_t)&good;
    int answered = answer(&m, KERN_SUCCESS, &s);
    pthread_join(th, NULL);
    printf("order set=%d told=%d thread_first=%d then_task=%d state=%d answered=%d value=%d\n", set,
           told, thread_first, then_task, state, answered, w.value);

    // Refused by both: the signal, to the thread that faulted.
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_segv;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    mach_port_t main_thread = mach_thread_self();
    thread_set_exception_ports(main_thread, EXC_MASK_BAD_ACCESS, mine,
                               EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES, ARM_THREAD_STATE64);
    // (The main thread faults; a helper thread refuses for both handlers.)
    refuse_ports[0] = mine, refuse_ports[1] = tasks;
    pthread_create(&th, NULL, refuser, NULL);
    volatile int both = 0;
    if (sigsetjmp(out, 1) == 0) {
        peek(NOWHERE);
        printf("signal: the fault was let pass\n");
    } else {
        both = 1;
    }
    pthread_join(th, NULL);
    printf("signal after_both=%d refused=%d sig=%d\n", both, refused,
           signalled == SIGSEGV || signalled == SIGBUS);
    thread_set_exception_ports(main_thread, EXC_MASK_BAD_ACCESS, MACH_PORT_NULL, EXCEPTION_DEFAULT,
                               0);

    // A forked child has its parent's task handler: the parent answers
    // its fault with the register mended.
    pid_t pid = fork();
    if (pid == 0)
        _exit(peek(NOWHERE) == 4242 ? 42 : 1);
    int raised = receive(tasks, &m) && m.head.msgh_id == 2407 && m.exception == EXC_BAD_ACCESS &&
                 m.code[1] == (int64_t)NOWHERE;
    int child_pid = -1;
    pid_for_task(m.task.name, &child_pid);
    memcpy(&s, m.state, sizeof s);
    state = s.__x[9] == (uint64_t)NOWHERE;
    s.__x[9] = (uint64_t)&good;
    answered = answer(&m, KERN_SUCCESS, &s);
    int st = 0;
    waitpid(pid, &st, 0);
    printf("child raised=%d its=%d state=%d answered=%d exit=%d\n", raised, child_pid == pid, state,
           answered, WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st));

    // Taken away (the old one told): a child's fault is its signal.
    count = EXC_TYPES_COUNT;
    int swapped = task_swap_exception_ports(self, EXC_MASK_BAD_ACCESS, MACH_PORT_NULL,
                                            EXCEPTION_DEFAULT, 0, masks, &count, handlers,
                                            behaviors, flavors) == KERN_SUCCESS &&
                  count == 1 && masks[0] == EXC_MASK_BAD_ACCESS && handlers[0] == tasks;
    pid = fork();
    if (pid == 0) {
        signal(SIGSEGV, SIG_DFL);
        signal(SIGBUS, SIG_DFL);
        _exit(peek(NOWHERE) == 4242 ? 42 : 1);
    }
    waitpid(pid, &st, 0);
    printf("gone swapped=%d signaled=%d\n", swapped,
           WIFSIGNALED(st) && (WTERMSIG(st) == SIGSEGV || WTERMSIG(st) == SIGBUS));

    // A handler that dies with the exception unanswered is none: the
    // fault of its child (which would say so if it were let pass) is the
    // signal.
    int fds[2];
    if (pipe(fds))
        return 1;
    pid = fork();
    if (pid == 0) {
        close(fds[0]);
        mach_port_t own = new_port();
        task_set_exception_ports(mach_task_self(), EXC_MASK_BAD_ACCESS, own,
                                 EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES, 0);
        if (fork() == 0) {
            signal(SIGSEGV, SIG_DFL);
            signal(SIGBUS, SIG_DFL);
            if (peek(NOWHERE) == 4242)
                write(fds[1], "x", 1);
            _exit(0);
        }
        close(fds[1]);
        _exit(receive(own, &m) && m.exception == EXC_BAD_ACCESS ? 7 : 1);
    }
    close(fds[1]);
    waitpid(pid, &st, 0);
    char c;
    ssize_t got = read(fds[0], &c, 1);
    printf("died handler=%d child_gone=%d\n", WIFEXITED(st) && WEXITSTATUS(st) == 7, got == 0);

    // A hardened handler: one port, made for it, registered once with a
    // key; a thread adopts it for no more than was registered.
    mach_port_options_t options = {.flags = MPO_EXCEPTION_PORT | MPO_INSERT_SEND_RIGHT};
    mach_port_t hard = MACH_PORT_NULL;
    int made = mach_port_construct(self, &options, 0, &hard) == KERN_SUCCESS;
    int plain = task_register_hardened_exception_handler(self, KEY, EXC_MASK_BAD_ACCESS, PROTECTED,
                                                         ARM_THREAD_STATE64,
                                                         mine) == KERN_INVALID_ARGUMENT;
    int early = thread_adopt_exception_handler(main_thread, hard, EXC_MASK_BAD_ACCESS, PROTECTED,
                                               ARM_THREAD_STATE64) == KERN_DENIED;
    int unkeyed = task_register_hardened_exception_handler(self, 1, EXC_MASK_BAD_ACCESS, PROTECTED,
                                                           ARM_THREAD_STATE64,
                                                           hard) == KERN_INVALID_ARGUMENT;
    int registered = task_register_hardened_exception_handler(self, KEY, EXC_MASK_BAD_ACCESS,
                                                              PROTECTED, ARM_THREAD_STATE64,
                                                              hard) == KERN_SUCCESS;
    int twice = task_register_hardened_exception_handler(self, KEY, EXC_MASK_BAD_ACCESS, PROTECTED,
                                                         ARM_THREAD_STATE64,
                                                         hard) == KERN_INVALID_ARGUMENT;
    int other = thread_adopt_exception_handler(main_thread, mine, EXC_MASK_BAD_ACCESS, PROTECTED,
                                               ARM_THREAD_STATE64) == KERN_DENIED;
    int more = thread_adopt_exception_handler(main_thread, hard,
                                              EXC_MASK_BAD_ACCESS | EXC_MASK_BREAKPOINT, PROTECTED,
                                              ARM_THREAD_STATE64) == KERN_DENIED;
    printf("hardened made=%d plain=%d early=%d unkeyed=%d registered=%d twice=%d other=%d more=%d\n",
           made, plain, early, unkeyed, registered, twice, other, more);

    // Its message has the thread's ID and a token for the task; of its
    // answer's state only where the thread goes on is taken.
    w = (struct work){hard, 0, 0, 0};
    pthread_create(&th, NULL, adopter, &w);
    protected_t pm;
    raised = receive_as(hard, &pm.head, sizeof pm) && pm.head.msgh_id == 2410 &&
             pm.body.msgh_descriptor_count == 1 && pm.exception == EXC_BAD_ACCESS &&
             pm.code[1] == (int64_t)NOWHERE && pm.flavor == ARM_THREAD_STATE64 &&
             pm.state_count == ARM_THREAD_STATE64_COUNT;
    int thread = pm.thread_id == w.tid;
    mach_port_t named = MACH_PORT_NULL;
    child_pid = -1;
    int token = task_identity_token_get_task_port(pm.token.name, TASK_FLAVOR_NAME, &named) ==
                    KERN_SUCCESS &&
                pid_for_task(named, &child_pid) == KERN_SUCCESS && child_pid == getpid();
    // (The new address is signed, where addresses are, with the key.)
    pm.state[ARM_THREAD_STATE64_COUNT - 1] =
        (pm.state[ARM_THREAD_STATE64_COUNT - 1] & 0x00ffffff) | KEY;
    memcpy(&s, pm.state, sizeof s);
    s.__x[9] = (uint64_t)&good;
    void (*to)(void) = landing;
    arm_thread_state64_set_pc_fptr(s, to);
    answered = answer_to(&pm.head, KERN_SUCCESS, &s);
    pthread_join(th, NULL);
    printf("adopted=%d raised=%d thread=%d token=%d answered=%d landed=%d only_pc=%d\n",
           w.registered, raised, thread, token, answered, (int)landed,
           landed_x9 == (uint64_t)NOWHERE);
    printf("done\n");
    return 0;
}
