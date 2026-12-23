// Futex waits across a snapshot (tests/snapshot.rs). Threads park in:
//   * futex_waitv on two private words and one in shared memory, woken
//     through the shared one by another process;
//   * futex_waitv with a timeout that expires;
//   * FUTEX_LOCK_PI on a lock the main thread holds, handed over by its
//     FUTEX_UNLOCK_PI;
//   * FUTEX_LOCK_PI on a lock in shared memory another process holds;
//   * FUTEX_LOCK_PI with a timeout that expires;
//   * FUTEX_WAIT on a word in shared memory, woken by another process;
//   * FUTEX_WAIT requeued (FUTEX_CMP_REQUEUE) from a private word onto one
//     in shared memory, woken there by another process;
//   * FUTEX_WAIT requeued from one private word onto another.
// The snapshot is taken at `ready`, with all of them parked. The wakers
// never change a word: a waiter that wasn't put back on the word it was
// parked on would sleep on (and its waker would count no waiter), so each
// line below says the wake found its waiter and the waiter its wake, as on
// Linux with no snapshot at all.
#define _GNU_SOURCE
#include <errno.h>
#include <linux/futex.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef SYS_futex_waitv
#define SYS_futex_waitv 449
#endif
#ifndef FUTEX_32
#define FUTEX_32 2
#endif

struct waitv {
    uint64_t val;
    uint64_t uaddr;
    uint32_t flags;
    uint32_t reserved;
};

#define TID_MASK 0x3fffffffu
#define WAITERS 0x80000000u
#define TIMEOUT_MS 1200

// Words in the shared mapping.
enum { S_WAITV, S_REQUEUE, S_WAIT, S_PI, S_CHILD_UP };

static uint32_t *shm;
static uint32_t wv_a, wv_b, wv_c, pi_a, pi_b, rq_from, rq_p1, rq_p2;
static volatile int entered[8];
static char out[8][96];

static long futex(uint32_t *uaddr, int op, uint32_t val, void *timeout, uint32_t *uaddr2,
                  uint32_t val3) {
    return syscall(SYS_futex, uaddr, op, val, timeout, uaddr2, val3);
}

static long ms_since(const struct timespec *t0) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0->tv_sec) * 1000 + (t1.tv_nsec - t0->tv_nsec) / 1000000;
}

static void sleep_ms(long ms) {
    struct timespec t = {ms / 1000, (ms % 1000) * 1000000};
    while (nanosleep(&t, &t) != 0)
        ;
}

static struct timespec deadline(clockid_t clock, long ms) {
    struct timespec t;
    clock_gettime(clock, &t);
    t.tv_nsec += (ms % 1000) * 1000000;
    t.tv_sec += ms / 1000 + t.tv_nsec / 1000000000;
    t.tv_nsec %= 1000000000;
    return t;
}

static const char *err_name(long r) {
    if (r >= 0)
        return "ok";
    return errno == ETIMEDOUT ? "ETIMEDOUT" : errno == EAGAIN ? "EAGAIN" : strerror(errno);
}

static void *t_waitv(void *a) {
    (void)a;
    struct waitv w[3] = {
        {0, (uintptr_t)&wv_a, FUTEX_32 | FUTEX_PRIVATE_FLAG, 0},
        {0, (uintptr_t)&wv_b, FUTEX_32 | FUTEX_PRIVATE_FLAG, 0},
        {0, (uintptr_t)&shm[S_WAITV], FUTEX_32, 0},
    };
    entered[0] = 1;
    long r = syscall(SYS_futex_waitv, w, 3, 0, 0, 0);
    snprintf(out[0], sizeof out[0], "waitv: index %ld %s", r, err_name(r));
    return 0;
}

static void *t_waitv_timed(void *a) {
    (void)a;
    struct waitv w[1] = {{0, (uintptr_t)&wv_c, FUTEX_32 | FUTEX_PRIVATE_FLAG, 0}};
    struct timespec t0, to = deadline(CLOCK_MONOTONIC, TIMEOUT_MS);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    entered[1] = 1;
    long r = syscall(SYS_futex_waitv, w, 1, 0, &to, CLOCK_MONOTONIC);
    snprintf(out[1], sizeof out[1], "waitv timed: %ld %s waited=%d", r, err_name(r),
             ms_since(&t0) >= TIMEOUT_MS - 10);
    return 0;
}

static void *t_pi(void *a) {
    uint32_t *lock = a;
    int n = lock == &pi_a ? 2 : 3;
    uint32_t tid = syscall(SYS_gettid);
    entered[n] = 1;
    long r = futex(lock, lock == &pi_a ? FUTEX_LOCK_PI_PRIVATE : FUTEX_LOCK_PI, 0, 0, 0, 0);
    int mine = (*lock & TID_MASK) == tid;
    // Whether it still shows waiters is the kernel's business: unlock
    // through it either way.
    long u = futex(lock, lock == &pi_a ? FUTEX_UNLOCK_PI_PRIVATE : FUTEX_UNLOCK_PI, 0, 0, 0, 0);
    snprintf(out[n], sizeof out[n], "pi%s: lock %ld %s mine=%d unlock %ld word=%u",
             lock == &pi_a ? "" : " shared", r, err_name(r), mine, u, *lock);
    return 0;
}

static void *t_pi_timed(void *a) {
    (void)a;
    struct timespec t0, to = deadline(CLOCK_REALTIME, TIMEOUT_MS);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    entered[4] = 1;
    long r = futex(&pi_b, FUTEX_LOCK_PI_PRIVATE, 0, &to, 0, 0);
    snprintf(out[4], sizeof out[4], "pi timed: %ld %s waited=%d", r, err_name(r),
             ms_since(&t0) >= TIMEOUT_MS - 10);
    return 0;
}

static void *t_wait(void *a) {
    (void)a;
    entered[5] = 1;
    long r = futex(&shm[S_WAIT], FUTEX_WAIT, 0, 0, 0, 0);
    snprintf(out[5], sizeof out[5], "shared wait: %ld %s", r, err_name(r));
    return 0;
}

static void *t_requeue(void *a) {
    (void)a;
    entered[6] = 1;
    long r = futex(&rq_from, FUTEX_WAIT, 0, 0, 0, 0);
    snprintf(out[6], sizeof out[6], "requeued to shared: %ld %s", r, err_name(r));
    return 0;
}

static void *t_requeue_private(void *a) {
    (void)a;
    entered[7] = 1;
    long r = futex(&rq_p1, FUTEX_WAIT_PRIVATE, 0, 0, 0, 0);
    snprintf(out[7], sizeof out[7], "requeued to private: %ld %s", r, err_name(r));
    return 0;
}

// The other process: it holds the PI lock in shared memory, and once told
// to go wakes each word in shared memory and unlocks.
static int child(int go) {
    shm[S_PI] = syscall(SYS_gettid);
    shm[S_CHILD_UP] = 1;
    char c;
    if (read(go, &c, 1) != 1)
        return 64;
    int bad = 0;
    if (futex(&shm[S_WAITV], FUTEX_WAKE, 1, 0, 0, 0) != 1)
        bad |= 1;
    if (futex(&shm[S_REQUEUE], FUTEX_WAKE, 1, 0, 0, 0) != 1)
        bad |= 2;
    if (futex(&shm[S_WAIT], FUTEX_WAKE, 1, 0, 0, 0) != 1)
        bad |= 4;
    if (futex(&shm[S_PI], FUTEX_UNLOCK_PI, 0, 0, 0, 0) != 0)
        bad |= 8;
    return bad;
}

int main(void) {
    shm = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    int go[2];
    if (shm == MAP_FAILED || pipe(go))
        return 90;
    pid_t kid = fork();
    if (kid == 0) {
        close(go[1]);
        _exit(child(go[0]));
    }
    close(go[0]);
    while (!shm[S_CHILD_UP])
        sleep_ms(1);
    // The main thread holds both private PI locks (taken in user space, as
    // an uncontended one is).
    pi_a = pi_b = syscall(SYS_gettid);

    void *(*fns[8])(void *) = {t_waitv, t_waitv_timed, t_pi,      t_pi,
                               t_pi_timed, t_wait,     t_requeue, t_requeue_private};
    void *args[8] = {0, 0, &pi_a, &shm[S_PI], 0, 0, 0, 0};
    pthread_t t[8];
    for (int i = 0; i < 8; i++)
        pthread_create(&t[i], 0, fns[i], args[i]);
    for (int i = 0; i < 8; i++)
        while (!entered[i])
            sleep_ms(1);
    // A PI lock shows its waiters; a requeue counts the waiter it moved.
    while (!(pi_a & WAITERS) || !(pi_b & WAITERS) || !(shm[S_PI] & WAITERS))
        sleep_ms(1);
    while (futex(&rq_from, FUTEX_CMP_REQUEUE, 0, (void *)1, &shm[S_REQUEUE], 0) != 1)
        sleep_ms(1);
    while (futex(&rq_p1, FUTEX_CMP_REQUEUE_PRIVATE, 0, (void *)1, &rq_p2, 0) != 1)
        sleep_ms(1);
    sleep_ms(150);
    printf("ready\n");
    fflush(stdout);
    // (Time for the snapshot to be taken with every one of them parked.)
    sleep_ms(300);

    // Wake them: the other process its share, then ours.
    write(go[1], "g", 1);
    long woke = futex(&rq_p2, FUTEX_WAKE_PRIVATE, 1, 0, 0, 0);
    long stray = futex(&rq_p1, FUTEX_WAKE_PRIVATE, 1, 0, 0, 0) +
                 futex(&rq_from, FUTEX_WAKE, 1, 0, 0, 0);
    long unlock = futex(&pi_a, FUTEX_UNLOCK_PI_PRIVATE, 0, 0, 0, 0);
    int status = 0;
    waitpid(kid, &status, 0);
    for (int i = 0; i < 8; i++)
        pthread_join(t[i], 0);
    // The timed-out waiter is gone: the lock is ours to release.
    long unlock_b = futex(&pi_b, FUTEX_UNLOCK_PI_PRIVATE, 0, 0, 0, 0);
    for (int i = 0; i < 8; i++)
        printf("%s\n", out[i]);
    printf("main: woke %ld stray %ld unlock %ld %ld word %u; other process %d\n", woke, stray,
           unlock, unlock_b, pi_b, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
