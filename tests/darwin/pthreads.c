// A program of the real libpthread's, for a macOS root: its mutexes,
// condition variables and read/write locks contended, so that they come to
// the kernel (psynch_mutexwait/_mutexdrop, psynch_cvwait/_cvsignal/_cvbroad,
// psynch_rw_rdlock/_rw_wrlock/_rw_unlock), in one process and between two.
// Built by the test with the host's compiler (tests/darwin.rs); one line a
// check, `name=1` when it holds.
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#define THREADS 6
#define ROUNDS 3000

static void kv(const char *k, long v) {
    printf("%s=%ld\n", k, v);
    fflush(stdout);
}

// --- A mutex many threads want: every increment under it counts.
struct counted {
    pthread_mutex_t m;
    volatile long n;
    volatile int in;
    volatile int bad;
};

static void *count(void *p) {
    struct counted *c = p;
    for (int i = 0; i < ROUNDS; i++) {
        pthread_mutex_lock(&c->m);
        if (c->in++)
            c->bad = 1;
        c->n++;
        // (Held a little, so that the others queue up behind it.)
        if (i % 64 == 0)
            usleep(50);
        c->in--;
        pthread_mutex_unlock(&c->m);
    }
    return 0;
}

static long contend(int policy, int type) {
    static struct counted c;
    memset(&c, 0, sizeof c);
    pthread_mutexattr_t a;
    pthread_mutexattr_init(&a);
    if (policy)
        pthread_mutexattr_setpolicy_np(&a, policy);
    if (type)
        pthread_mutexattr_settype(&a, type);
    pthread_mutex_init(&c.m, &a);
    pthread_t t[THREADS];
    for (int i = 0; i < THREADS; i++)
        pthread_create(&t[i], 0, count, &c);
    for (int i = 0; i < THREADS; i++)
        pthread_join(t[i], 0);
    pthread_mutex_destroy(&c.m);
    return c.n == (long)THREADS * ROUNDS && !c.bad;
}

// --- A queue of one slot: a condition variable either way, the mutex
// contended while its waiters wait (so that a wait has the kernel drop it).
struct slot {
    pthread_mutex_t m;
    pthread_cond_t full, empty;
    int has, value, done;
    long sum;
};

static void *produce(void *p) {
    struct slot *s = p;
    for (int i = 1; i <= ROUNDS; i++) {
        pthread_mutex_lock(&s->m);
        while (s->has)
            pthread_cond_wait(&s->empty, &s->m);
        s->has = 1;
        s->value = i;
        pthread_cond_signal(&s->full);
        pthread_mutex_unlock(&s->m);
    }
    return 0;
}

static void *consume(void *p) {
    struct slot *s = p;
    for (;;) {
        pthread_mutex_lock(&s->m);
        while (!s->has && !s->done)
            pthread_cond_wait(&s->full, &s->m);
        if (!s->has) {
            pthread_mutex_unlock(&s->m);
            return 0;
        }
        s->sum += s->value;
        s->has = 0;
        pthread_cond_broadcast(&s->empty);
        pthread_mutex_unlock(&s->m);
    }
}

static long handoff(void) {
    static struct slot s;
    memset(&s, 0, sizeof s);
    pthread_mutex_init(&s.m, 0);
    pthread_cond_init(&s.full, 0);
    pthread_cond_init(&s.empty, 0);
    pthread_t in[3], out[3];
    for (int i = 0; i < 3; i++) {
        pthread_create(&out[i], 0, consume, &s);
        pthread_create(&in[i], 0, produce, &s);
    }
    for (int i = 0; i < 3; i++)
        pthread_join(in[i], 0);
    pthread_mutex_lock(&s.m);
    while (s.has)
        pthread_cond_wait(&s.empty, &s.m);
    s.done = 1;
    pthread_cond_broadcast(&s.full);
    pthread_mutex_unlock(&s.m);
    for (int i = 0; i < 3; i++)
        pthread_join(out[i], 0);
    return s.sum == 3L * ROUNDS * (ROUNDS + 1) / 2;
}

// A wait nobody signals ends at its time, with the mutex held again.
static long timed(void) {
    pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t c = PTHREAD_COND_INITIALIZER;
    struct timeval now;
    gettimeofday(&now, 0);
    struct timespec until = {now.tv_sec, now.tv_usec * 1000 + 50 * 1000 * 1000};
    if (until.tv_nsec >= 1000000000) {
        until.tv_sec++;
        until.tv_nsec -= 1000000000;
    }
    pthread_mutex_lock(&m);
    int r = pthread_cond_timedwait(&c, &m, &until);
    int held = pthread_mutex_trylock(&m) == EBUSY;
    pthread_mutex_unlock(&m);
    return r == ETIMEDOUT && held;
}

// --- A read/write lock: a writer is alone in it, readers are together.
struct shared {
    pthread_rwlock_t rw;
    volatile int readers, writers, bad, together;
    volatile long written;
};

static void *read_write(void *p) {
    struct shared *s = p;
    unsigned seed = (unsigned)(unsigned long)pthread_self();
    for (int i = 0; i < ROUNDS; i++) {
        if (rand_r(&seed) % 4 == 0) {
            pthread_rwlock_wrlock(&s->rw);
            if (__sync_add_and_fetch(&s->writers, 1) != 1 || s->readers)
                s->bad = 1;
            s->written++;
            if (i % 128 == 0)
                usleep(50);
            __sync_sub_and_fetch(&s->writers, 1);
        } else {
            pthread_rwlock_rdlock(&s->rw);
            if (__sync_add_and_fetch(&s->readers, 1) > 1)
                s->together = 1;
            if (s->writers)
                s->bad = 1;
            if (i % 32 == 0)
                usleep(50);
            __sync_sub_and_fetch(&s->readers, 1);
        }
        pthread_rwlock_unlock(&s->rw);
    }
    return 0;
}

static long rwlock(void) {
    static struct shared s;
    memset(&s, 0, sizeof s);
    pthread_rwlock_init(&s.rw, 0);
    pthread_t t[THREADS];
    for (int i = 0; i < THREADS; i++)
        pthread_create(&t[i], 0, read_write, &s);
    for (int i = 0; i < THREADS; i++)
        pthread_join(t[i], 0);
    int idle = pthread_rwlock_trywrlock(&s.rw) == 0;
    pthread_rwlock_unlock(&s.rw);
    pthread_rwlock_destroy(&s.rw);
    return !s.bad && s.together && s.written > 0 && idle;
}

// --- The same between two processes, in memory they share.
struct between {
    pthread_mutex_t m;
    pthread_cond_t c;
    pthread_rwlock_t rw;
    // What the mutex guards, and what the read/write lock does.
    volatile long n, w;
    volatile int in, writing, bad, turn;
};

static void take_turns(struct between *b, int me) {
    for (int i = 0; i < 200; i++) {
        pthread_mutex_lock(&b->m);
        while (b->turn != me)
            pthread_cond_wait(&b->c, &b->m);
        b->turn = !me;
        b->n++;
        pthread_cond_signal(&b->c);
        pthread_mutex_unlock(&b->m);
    }
    for (int i = 0; i < ROUNDS; i++) {
        pthread_mutex_lock(&b->m);
        if (b->in++)
            b->bad = 1;
        b->n++;
        b->in--;
        pthread_mutex_unlock(&b->m);
        if (i % 3 == 0) {
            pthread_rwlock_wrlock(&b->rw);
            if (b->writing++)
                b->bad = 1;
            b->w++;
            b->writing--;
        } else {
            pthread_rwlock_rdlock(&b->rw);
            if (b->writing)
                b->bad = 1;
        }
        pthread_rwlock_unlock(&b->rw);
    }
}

static long processes(void) {
    struct between *b =
        mmap(0, sizeof *b, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
    if (b == MAP_FAILED)
        return 0;
    pthread_mutexattr_t ma;
    pthread_mutexattr_init(&ma);
    pthread_mutexattr_setpshared(&ma, PTHREAD_PROCESS_SHARED);
    pthread_mutex_init(&b->m, &ma);
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
    pthread_condattr_setpshared(&ca, PTHREAD_PROCESS_SHARED);
    pthread_cond_init(&b->c, &ca);
    pthread_rwlockattr_t ra;
    pthread_rwlockattr_init(&ra);
    pthread_rwlockattr_setpshared(&ra, PTHREAD_PROCESS_SHARED);
    pthread_rwlock_init(&b->rw, &ra);
    pid_t pid = fork();
    if (pid == 0) {
        take_turns(b, 1);
        _exit(0);
    }
    take_turns(b, 0);
    int st = -1;
    waitpid(pid, &st, 0);
    return st == 0 && !b->bad && b->n == 2 * 200 + 2 * ROUNDS && b->w == 2 * ((ROUNDS + 2) / 3);
}

int main(void) {
    // (A check that hangs is a failure the test can read.)
    alarm(240);
    kv("mutex", contend(0, 0));
    kv("mutex_fair", contend(PTHREAD_MUTEX_POLICY_FAIRSHARE_NP, 0));
    kv("mutex_recursive", contend(0, PTHREAD_MUTEX_RECURSIVE));
    kv("cond", handoff());
    kv("cond_timed", timed());
    kv("rwlock", rwlock());
    kv("shared", processes());
    puts("done");
    return 0;
}
