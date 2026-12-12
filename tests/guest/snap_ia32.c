// An i386 program across a snapshot (tests/snapshot.rs): built with
// `gcc -m32 -static`, it runs in compatibility mode. The test stops the
// machine right after `ready`, with
//
// - threads, each with its GDT TLS entry (set_thread_area, through clone's
//   user_desc) and its own `__thread` value, one parked on a futex, one
//   asleep in `int $0x80`,
// - an LDT (modify_ldt) entry loaded into %fs, read through it after,
// - x87 and SSE registers holding values across a raw `int $0x80` sleep,
// - the main thread's signal handler asleep on its 32-bit signal frame,
//   through the vDSO's __kernel_vsyscall (the fast entry),
//
// and restores it, on each x86 backend: everything must carry on as if
// nothing happened. Every line it prints is the same with or without one.
#define _GNU_SOURCE
#include <asm/ldt.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static __thread int tls_value;
static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t c = PTHREAD_COND_INITIALIZER;
static int go;
static char out[2][96];
static volatile int in_handler, handled;
static char ldt_buf[64] = "through the LDT";

static void *t_cond(void *a) {
    tls_value = 1000 + (int)(intptr_t)a;
    pthread_mutex_lock(&m);
    while (!go)
        pthread_cond_wait(&c, &m);
    pthread_mutex_unlock(&m);
    snprintf(out[0], sizeof out[0], "cond: woken tls=%d", tls_value);
    return 0;
}

// A sleep through `int $0x80` itself, with x87 and SSE values held across it.
static int fpu_sleep(void) {
    struct timespec req = {0, 300 * 1000 * 1000};
    double x87_in = 3.25, x87_out = 0;
    uint32_t sse_in[4] = {0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00}, sse_out[4];
    long r;
    __asm__ volatile("fldl %[in]\n\t"
                     "movdqu %[s], %%xmm5\n\t"
                     "int $0x80\n\t"
                     "movdqu %%xmm5, %[so]\n\t"
                     "fstpl %[out]"
                     : "=a"(r), [out] "=m"(x87_out), [so] "=m"(sse_out)
                     : "a"(SYS_nanosleep), "b"(&req), "c"(0), [in] "m"(x87_in), [s] "m"(sse_in)
                     : "memory", "xmm5");
    return r == 0 && x87_out == 3.25 && memcmp(sse_in, sse_out, sizeof sse_in) == 0;
}

static void *t_sleep(void *a) {
    tls_value = 2000 + (int)(intptr_t)a;
    int kept = fpu_sleep();
    snprintf(out[1], sizeof out[1], "sleep: fpu=%d tls=%d", kept, tls_value);
    return 0;
}

// The snapshot is taken while this sleeps on its 32-bit signal frame,
// through __kernel_vsyscall (the fast entry: sysenter or syscall).
static void on_usr1(int s) {
    (void)s;
    in_handler = 1;
    printf("ready\n");
    struct timespec req = {0, 300 * 1000 * 1000};
    int r = nanosleep(&req, 0);
    handled += r == 0;
}

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    tls_value = 7;
    // An LDT data segment over `ldt_buf`, in %fs.
    struct user_desc d = {0};
    d.entry_number = 0;
    d.base_addr = (unsigned)(uintptr_t)ldt_buf;
    d.limit = sizeof ldt_buf - 1;
    d.seg_32bit = 1;
    d.contents = 0;
    d.useable = 1;
    if (syscall(SYS_modify_ldt, 1, &d, sizeof d) != 0) {
        printf("modify_ldt failed\n");
        return 1;
    }
    unsigned short sel = (0 << 3) | 4 | 3; // LDT entry 0, RPL 3
    __asm__ volatile("movw %0, %%fs" ::"r"(sel));

    pthread_t a, b;
    pthread_create(&a, 0, t_cond, (void *)1);
    pthread_create(&b, 0, t_sleep, (void *)2);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_usr1;
    sigaction(SIGUSR1, &sa, 0);
    usleep(20 * 1000); // the threads asleep
    kill(getpid(), SIGUSR1); // the handler runs now: the snapshot is taken in it

    pthread_mutex_lock(&m);
    go = 1;
    pthread_cond_signal(&c);
    pthread_mutex_unlock(&m);
    pthread_join(a, 0);
    pthread_join(b, 0);
    printf("%s\n%s\n", out[0], out[1]);

    char got[sizeof ldt_buf];
    for (unsigned i = 0; i < sizeof got; i++) {
        unsigned char ch;
        __asm__ volatile("movb %%fs:(%1), %0" : "=q"(ch) : "r"(i));
        got[i] = (char)ch;
    }
    unsigned short fs;
    __asm__ volatile("movw %%fs, %0" : "=r"(fs));
    printf("ldt: fs=%#x read=%s\n", fs, got);
    printf("signal: handled=%d main tls=%d\n", handled, tls_value);
    return 0;
}
