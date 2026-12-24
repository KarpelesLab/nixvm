// The threads of a process run at once on several CPUs and share one address
// space, so what one of them does to a mapping holds for all of them by the
// time its call returns: nothing is written to a page after `mprotect` made
// it read-only, nothing read from one after `munmap` or after `mprotect`
// made it `PROT_NONE` (it keeps its frame then, and what the frame held),
// and a page copied on
// write after a `fork` is the copy for every thread. A write that waits
// for room in a pipe ends where another thread unmapped its buffer
// meanwhile, with the count of what went in. `membarrier` takes its
// commands in the order Linux wants them and reaches threads that are
// running (that it orders their stores can't be seen to fail from here: on
// x86 the call alone takes longer than a store stays unseen). A restartable
// sequence (`rseq`) a thread is interrupted in is aborted, and its area
// names the CPU the thread runs on.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static void fail(const char *what) {
    printf("FAIL: %s\n", what);
    exit(1);
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static void spin(int n) {
    for (volatile int i = 0; i < n; i++) {
    }
}

// What a thread's SIGSEGV means to it.
enum { WAIT_WRITABLE = 1, JUMP_BACK = 2 };
static __thread int on_fault;
static __thread sigjmp_buf jump;
static atomic_int writable, stop;
static atomic_ulong faults;

static void segv(int sig) {
    (void)sig;
    atomic_fetch_add(&faults, 1);
    if (on_fault == JUMP_BACK)
        siglongjmp(jump, 1);
    if (on_fault != WAIT_WRITABLE)
        _exit(3);
    // The store is tried again once the page takes it.
    while (!atomic_load(&writable))
        sched_yield();
}

// --- mprotect ---

static volatile uint64_t *counter;

static void *writer(void *arg) {
    (void)arg;
    on_fault = WAIT_WRITABLE;
    while (!atomic_load(&stop))
        (*counter)++;
    return NULL;
}

static void mprotect_stops_writers(void) {
    counter = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (counter == MAP_FAILED)
        fail("mmap");
    *counter = 1;
    atomic_store(&writable, 1);
    atomic_store(&stop, 0);
    pthread_t t;
    pthread_create(&t, NULL, writer, NULL);
    double until = now() + 0.3;
    for (int round = 0; round < 2000 && (round < 5 || now() < until); round++) {
        atomic_store(&writable, 0);
        if (mprotect((void *)counter, 4096, PROT_READ))
            fail("mprotect");
        uint64_t before = *counter;
        spin(2000);
        sched_yield();
        if (*counter != before)
            fail("a thread wrote to a page after mprotect made it read-only");
        if (mprotect((void *)counter, 4096, PROT_READ | PROT_WRITE))
            fail("mprotect back");
        atomic_store(&writable, 1);
        spin(2000);
        sched_yield();
    }
    atomic_store(&stop, 1);
    pthread_join(t, NULL);
    if (*counter < 2)
        fail("the writer never ran");
    munmap((void *)counter, 4096);
}

// --- munmap ---

static volatile uint64_t *gone;
// Odd while the page is unmapped.
static atomic_ulong unmapped;
static atomic_int stale;
static atomic_ulong reads;

static void *reader(void *arg) {
    (void)arg;
    on_fault = JUMP_BACK;
    while (!atomic_load(&stop)) {
        // (No system call on the way round: the handler's signal isn't
        // blocked while it runs, so there's no mask to put back.)
        if (sigsetjmp(jump, 0)) {
            sched_yield();
            continue;
        }
        unsigned long a = atomic_load(&unmapped);
        uint64_t v = *gone;
        unsigned long b = atomic_load(&unmapped);
        (void)v;
        if (a == b && (a & 1))
            atomic_store(&stale, 1);
        atomic_fetch_add(&reads, 1);
    }
    return NULL;
}

static void munmap_stops_readers(void) {
    gone = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (gone == MAP_FAILED)
        fail("mmap");
    *gone = 1;
    atomic_store(&stop, 0);
    atomic_store(&unmapped, 0);
    pthread_t t;
    pthread_create(&t, NULL, reader, NULL);
    double until = now() + 0.3;
    for (int round = 0; round < 2000 && (round < 5 || now() < until); round++) {
        spin(2000);
        sched_yield();
        if (munmap((void *)gone, 4096))
            fail("munmap");
        atomic_fetch_add(&unmapped, 1);
        spin(2000);
        sched_yield();
        atomic_fetch_add(&unmapped, 1);
        void *p = mmap((void *)gone, 4096, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
        if (p != (void *)gone)
            fail("mmap again");
        *gone = round;
        if (atomic_load(&stale))
            fail("a thread read a page after munmap returned");
    }
    atomic_store(&stop, 1);
    pthread_join(t, NULL);
    if (!atomic_load(&reads))
        fail("the reader never ran");
    munmap((void *)gone, 4096);
}

// --- mprotect to PROT_NONE ---

// A page that was touched keeps its frame while nothing may be done with
// it: a thread that reads it in a loop on another CPU faults from the
// moment `mprotect` returned, and finds what was there once it may again.
static void mprotect_none_stops_readers(void) {
    gone = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (gone == MAP_FAILED)
        fail("mmap");
    *gone = 1;
    atomic_store(&stop, 0);
    atomic_store(&unmapped, 0);
    atomic_store(&stale, 0);
    atomic_store(&reads, 0);
    pthread_t t;
    pthread_create(&t, NULL, reader, NULL);
    double until = now() + 0.3;
    for (int round = 0; round < 2000 && (round < 5 || now() < until); round++) {
        spin(2000);
        sched_yield();
        if (mprotect((void *)gone, 4096, PROT_NONE))
            fail("mprotect to PROT_NONE");
        atomic_fetch_add(&unmapped, 1);
        spin(2000);
        sched_yield();
        atomic_fetch_add(&unmapped, 1);
        if (mprotect((void *)gone, 4096, PROT_READ | PROT_WRITE))
            fail("mprotect back from PROT_NONE");
        if (*gone != (uint64_t)round + 1)
            fail("a page lost what it held while it was PROT_NONE");
        *gone = round + 2;
        if (atomic_load(&stale))
            fail("a thread read a page after mprotect made it PROT_NONE");
    }
    atomic_store(&stop, 1);
    pthread_join(t, NULL);
    if (!atomic_load(&reads))
        fail("the reader never ran");
    munmap((void *)gone, 4096);
}

// --- a write whose buffer another thread unmaps ---

static unsigned char *wbuf;
static size_t wlen;
static int wpipe[2];
static atomic_long wrote;
static atomic_int written;

static unsigned char pattern(size_t i) {
    return (unsigned char)(i * 7 + i / 4096);
}

static void *pipe_writer(void *arg) {
    (void)arg;
    long n = write(wpipe[1], wbuf, wlen);
    atomic_store(&wrote, n < 0 ? -(long)errno : n);
    atomic_store(&written, 1);
    return NULL;
}

// A write that waits for room in a pipe takes its buffer as the pipe takes
// it: the part another thread unmapped while it waited is where it ends,
// with the count of what went in before (no signal, no error), and what
// went in is what the buffer held.
static void a_waiting_write_ends_where_its_buffer_was_unmapped(void) {
    if (pipe(wpipe))
        fail("pipe");
    long cap = fcntl(wpipe[1], F_GETPIPE_SZ);
    if (cap < 4096)
        fail("F_GETPIPE_SZ");
    // The pipe's fill, eight pages more, and then what is taken away.
    size_t hole = (size_t)cap + 8 * 4096;
    wlen = hole + 24 * 4096;
    wbuf = mmap(NULL, wlen, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (wbuf == MAP_FAILED)
        fail("mmap");
    for (size_t i = 0; i < wlen; i++)
        wbuf[i] = pattern(i);
    atomic_store(&written, 0);
    pthread_t t;
    pthread_create(&t, NULL, pipe_writer, NULL);
    // The pipe is full: the writer waits (or is about to) with the rest.
    double until = now() + 10;
    for (;;) {
        int queued = 0;
        if (ioctl(wpipe[0], FIONREAD, &queued))
            fail("FIONREAD");
        if (queued == cap)
            break;
        if (now() > until)
            fail("the pipe never filled");
        sched_yield();
    }
    if (munmap(wbuf + hole, wlen - hole))
        fail("munmap of a buffer's end");
    static unsigned char got[4096];
    size_t total = 0;
    until = now() + 20;
    for (;;) {
        // (Asked before the pipe is looked at: nothing comes after an
        // empty pipe then.)
        int done = atomic_load(&written);
        struct pollfd pfd = {.fd = wpipe[0], .events = POLLIN};
        if (poll(&pfd, 1, done ? 0 : 20) > 0) {
            long n = read(wpipe[0], got, sizeof got);
            if (n <= 0)
                fail("read of the pipe");
            for (long i = 0; i < n; i++)
                if (got[i] != pattern(total + i))
                    fail("a pipe holds other bytes than the buffer written to it");
            total += n;
        } else if (done) {
            break;
        } else if (now() > until) {
            fail("a write into a pipe that is read never returned");
        }
    }
    pthread_join(t, NULL);
    // Linux fills a pipe a page at a time and keeps no page it couldn't
    // fill (`anon_pipe_write`): all the pages before the hole.
    if (atomic_load(&wrote) != (long)hole) {
        printf("write returned %ld, read %zu, hole at %zu\n", atomic_load(&wrote), total, hole);
        fail("a write whose buffer lost its end did not end there");
    }
    if (total != hole)
        fail("a pipe holds more or less than the write said it wrote");
    close(wpipe[0]);
    close(wpipe[1]);
    munmap(wbuf, hole);
}

// --- copy-on-write after fork ---

// Read and written in one order for both threads (`seq_cst`): a plain
// store waits in its CPU's store buffer, and on real hardware the watcher
// looks at the page more than twice in that time.
static atomic_ulong *copied;
// What the watcher last read and how often it has, in a page the fork
// shares rather than copies: storing there takes no fault.
struct watch {
    atomic_ulong seen, looks;
    atomic_int stop;
};
static struct watch *watch;

static void *watcher(void *arg) {
    (void)arg;
    while (!atomic_load(&watch->stop)) {
        atomic_store(&watch->seen, atomic_load(copied));
        atomic_fetch_add(&watch->looks, 1);
    }
    return NULL;
}

// The watcher has read the page anew, start to end, since this was called.
static void wait_looks(void) {
    unsigned long from = atomic_load(&watch->looks);
    double until = now() + 10;
    while (atomic_load(&watch->looks) < from + 2) {
        if (now() > until)
            fail("the watcher stopped");
    }
}

static void a_copied_page_is_the_copy_for_every_thread(void) {
    copied = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (copied == MAP_FAILED)
        fail("mmap");
    atomic_store(copied, 1);
    watch = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (watch == MAP_FAILED)
        fail("mmap shared");
    pthread_t t;
    pthread_create(&t, NULL, watcher, NULL);
    for (unsigned long round = 0; round < 20; round++) {
        int hold[2];
        if (pipe(hold))
            fail("pipe");
        pid_t pid = fork();
        if (pid < 0)
            fail("fork");
        if (pid == 0) {
            // Keeps the page's frame shared until the parent is done.
            char c;
            close(hold[1]);
            read(hold[0], &c, 1);
            _exit(0);
        }
        close(hold[0]);
        // The watcher reads the page, of which the child has a copy now;
        // this store gives this process a frame of its own for it, and the
        // watcher's next look is at that one.
        wait_looks();
        atomic_store(copied, 100 + round);
        wait_looks();
        if (atomic_load(&watch->seen) != 100 + round)
            fail("a thread kept reading a page's old frame after it was copied on write");
        close(hold[1]);
        int status;
        if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status))
            fail("the child");
    }
    atomic_store(&watch->stop, 1);
    pthread_join(t, NULL);
    munmap((void *)copied, 4096);
    munmap(watch, 4096);
}

// --- membarrier ---

#ifdef SYS_membarrier
enum {
    MB_QUERY = 0,
    MB_PRIVATE_EXPEDITED = 8,
    MB_REGISTER_PRIVATE_EXPEDITED = 16,
};
static volatile int flag_a, flag_b, saw_a;
static atomic_ulong go, went;

// The side that pays nothing: a plain store, then a plain load.
static void *fast_side(void *arg) {
    (void)arg;
    for (unsigned long round = 1;; round++) {
        while (atomic_load(&go) < round) {
            if (atomic_load(&stop))
                return NULL;
        }
        flag_b = 1;
        __asm__ volatile("" ::: "memory");
        saw_a = flag_a;
        atomic_store(&went, round);
    }
}

static void membarrier_orders_stores(void) {
    long cmds = syscall(SYS_membarrier, MB_QUERY, 0, 0);
    if (cmds < 0 || !(cmds & MB_PRIVATE_EXPEDITED)) {
        printf("no membarrier(PRIVATE_EXPEDITED) here\n");
        return;
    }
    if (syscall(SYS_membarrier, MB_PRIVATE_EXPEDITED, 0, 0) != -1 || errno != EPERM)
        fail("membarrier before registering isn't EPERM");
    if (syscall(SYS_membarrier, MB_REGISTER_PRIVATE_EXPEDITED, 0, 0))
        fail("membarrier register");
    atomic_store(&stop, 0);
    atomic_store(&go, 0);
    atomic_store(&went, 0);
    pthread_t t;
    pthread_create(&t, NULL, fast_side, NULL);
    double until = now() + 0.3;
    for (unsigned long round = 1; round <= 20000 && (round < 5 || now() < until); round++) {
        flag_a = flag_b = 0;
        atomic_store(&go, round);
        flag_a = 1;
        // The other thread's store is in memory, or it hasn't loaded yet.
        if (syscall(SYS_membarrier, MB_PRIVATE_EXPEDITED, 0, 0))
            fail("membarrier");
        int saw_b = flag_b;
        double patience = now() + 10;
        while (atomic_load(&went) < round) {
            if (now() > patience)
                fail("the other side of the barrier stopped");
            sched_yield();
        }
        if (!saw_b && !saw_a)
            fail("neither thread saw the other's store across a membarrier");
    }
    atomic_store(&stop, 1);
    pthread_join(t, NULL);
}
#else
static void membarrier_orders_stores(void) {}
#endif

// --- rseq ---

#if defined(__x86_64__) && defined(SYS_rseq)
#if defined(__GLIBC__) && defined(__has_include)
#if __has_include(<sys/rseq.h>)
#include <sys/rseq.h>
#define LIBC_RSEQ 1
#endif
#endif

#define SIGNATURE 0x53053053u

// struct rseq: { u32 cpu_id_start, cpu_id; u64 rseq_cs; u32 flags; ... }
struct area {
    uint32_t cpu_id_start, cpu_id;
    uint64_t rseq_cs;
    uint32_t flags, node_id, mm_cid, pad;
} __attribute__((aligned(32)));
static __thread struct area own_area;

// Sets `*rseq_cs` to a sequence that never ends by itself, and runs it: 0 if
// it got to its end, 1 from its abort handler.
int never_ending_sequence(uint64_t *rseq_cs);
__asm__(".text\n"
        ".globl never_ending_sequence\n"
        ".type never_ending_sequence,@function\n"
        "never_ending_sequence:\n"
        "  leaq never_ending_cs(%rip), %rax\n"
        "  movq %rax, (%rdi)\n"
        "1:\n"
        "  pause\n"
        "  jmp 1b\n"
        "2:\n"
        "  xorl %eax, %eax\n"
        "  ret\n"
        "  .long 0x53053053\n"
        "4:\n"
        "  movl $1, %eax\n"
        "  ret\n"
        ".size never_ending_sequence, .-never_ending_sequence\n"
        ".pushsection .data\n"
        ".balign 32\n"
        "never_ending_cs:\n"
        "  .long 0, 0\n"
        "  .quad 1b, 2b - 1b, 4b\n"
        ".popsection\n");

static atomic_int alarms;
static void alarmed(int sig) {
    (void)sig;
    atomic_fetch_add(&alarms, 1);
}

static void a_sequence_is_aborted_and_names_its_cpu(void) {
    struct area *area = &own_area;
    if (syscall(SYS_rseq, area, 32, 0, SIGNATURE)) {
        if (errno == ENOSYS) {
            printf("no rseq here\n");
            return;
        }
#ifdef LIBC_RSEQ
        // The C library registered its own.
        if (__rseq_size == 0)
            fail("rseq: neither ours nor the C library's");
        area = (struct area *)((char *)__builtin_thread_pointer() + __rseq_offset);
#else
        fail("rseq");
#endif
    }
    // On the one CPU it may run on, the area and getcpu agree.
    unsigned cpu;
    if (syscall(SYS_getcpu, &cpu, NULL, NULL))
        fail("getcpu");
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof set, &set))
        fail("sched_setaffinity");
    sched_yield();
    if (syscall(SYS_getcpu, &cpu, NULL, NULL))
        fail("getcpu again");
    if (area->cpu_id != cpu || area->cpu_id_start != cpu) {
        printf("rseq says CPU %u, getcpu %u\n", area->cpu_id, cpu);
        fail("the rseq area doesn't name the CPU the thread runs on");
    }
    // A signal's handler runs in the middle of the sequence: it's aborted
    // (as it is when the thread loses its CPU for a while, which may come
    // first). Not aborted, it never ends.
    struct sigaction sa = {.sa_handler = alarmed};
    sigaction(SIGALRM, &sa, NULL);
    for (int round = 0; round < 3; round++) {
        struct itimerval once = {.it_value = {.tv_usec = 5000}};
        setitimer(ITIMER_REAL, &once, NULL);
        while (atomic_load(&alarms) == round) {
            if (never_ending_sequence(&area->rseq_cs) != 1)
                fail("an interrupted rseq sequence ran to its end");
            if (area->rseq_cs != 0)
                fail("rseq_cs is still set after the abort");
        }
    }
}
#else
static void a_sequence_is_aborted_and_names_its_cpu(void) {}
#endif

// With an argument, only the check it names.
int main(int argc, char **argv) {
    const char *only = argc > 1 ? argv[1] : NULL;
#define WANTED(name) (!only || !strcmp(only, name))
    setvbuf(stdout, NULL, _IONBF, 0);
    cpu_set_t all;
    if (sched_getaffinity(0, sizeof all, &all))
        fail("sched_getaffinity");
    printf("guest cpus=%d\n", CPU_COUNT(&all));
    struct sigaction sa = {.sa_handler = segv, .sa_flags = SA_NODEFER};
    sigaction(SIGSEGV, &sa, NULL);
    if (WANTED("mprotect"))
        mprotect_stops_writers();
    if (WANTED("munmap"))
        munmap_stops_readers();
    if (WANTED("protnone"))
        mprotect_none_stops_readers();
    if (WANTED("write"))
        a_waiting_write_ends_where_its_buffer_was_unmapped();
    if (WANTED("cow"))
        a_copied_page_is_the_copy_for_every_thread();
    if (WANTED("membarrier"))
        membarrier_orders_stores();
    if (WANTED("rseq"))
        a_sequence_is_aborted_and_names_its_cpu();
    printf("faults=%lu\n", atomic_load(&faults));
    printf("PASS\n");
    return 0;
}
