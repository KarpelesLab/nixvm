// Threads, blocking waits and libdispatch on nixvm's Darwin personality
// (docs/darwin.md, round 3): one line per check, built with the Mac's own
// clang and run against the host's macOS root.
#include <dispatch/dispatch.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define N 4
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static int counter, ready;
static os_unfair_lock ul = OS_UNFAIR_LOCK_INIT;
static long unfair_count;

static void *worker(void *arg) {
    long id = (long)arg;
    char name[16];
    snprintf(name, sizeof name, "worker-%ld", id);
    pthread_setname_np(name);
    for (int i = 0; i < 1000; i++) {
        pthread_mutex_lock(&mu);
        counter++;
        pthread_mutex_unlock(&mu);
        os_unfair_lock_lock(&ul);
        unfair_count++;
        os_unfair_lock_unlock(&ul);
    }
    pthread_mutex_lock(&mu);
    ready++;
    pthread_cond_broadcast(&cv);
    pthread_mutex_unlock(&mu);
    return (void *)(id * 10);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pthread_t t[N];
    for (long i = 0; i < N; i++) {
        if (pthread_create(&t[i], NULL, worker, (void *)i)) {
            printf("create failed\n");
            return 1;
        }
    }
    pthread_mutex_lock(&mu);
    while (ready < N)
        pthread_cond_wait(&cv, &mu);
    pthread_mutex_unlock(&mu);
    long sum = 0;
    for (int i = 0; i < N; i++) {
        void *r;
        pthread_join(t[i], &r);
        sum += (long)r;
    }
    printf("threads counter=%d unfair=%ld joined=%ld\n", counter, unfair_count, sum);

    pthread_mutex_lock(&mu);
    struct timespec rel = {0, 20 * 1000 * 1000};
    int rc = pthread_cond_timedwait_relative_np(&cv, &mu, &rel);
    pthread_mutex_unlock(&mu);
    printf("timedwait=%d\n", rc);

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    dispatch_group_t g = dispatch_group_create();
    __block int64_t total = 0;
    for (int i = 1; i <= 100; i++)
        dispatch_group_async(g, q, ^{
          __atomic_fetch_add(&total, i, __ATOMIC_SEQ_CST);
        });
    long w = dispatch_group_wait(g, dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC));
    printf("group wait=%ld total=%lld\n", w, (long long)total);

    dispatch_semaphore_t s = dispatch_semaphore_create(0);
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 50 * NSEC_PER_MSEC), q, ^{
      dispatch_semaphore_signal(s);
    });
    long sw = dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC));
    printf("after+semaphore=%ld\n", sw);

    dispatch_queue_t serial = dispatch_queue_create("nixvm.serial", NULL);
    __block int order = 0;
    for (int i = 0; i < 10; i++)
        dispatch_async(serial, ^{
          if (order == i)
              order++;
        });
    dispatch_sync(serial, ^{
    });
    printf("serial order=%d\n", order);

    // A read/write lock under contention.
    static pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
    static long shared_value;
    dispatch_apply(8, q, ^(size_t i) {
      for (int k = 0; k < 200; k++) {
          if ((i + k) % 4 == 0) {
              pthread_rwlock_wrlock(&rw);
              shared_value++;
              pthread_rwlock_unlock(&rw);
          } else {
              pthread_rwlock_rdlock(&rw);
              long v = shared_value;
              (void)v;
              pthread_rwlock_unlock(&rw);
          }
      }
    });
    printf("rwlock writes=%ld\n", shared_value);

    // A Mach semaphore handed between threads.
    dispatch_semaphore_t ping = dispatch_semaphore_create(0), pong = dispatch_semaphore_create(0);
    __block int rounds = 0;
    dispatch_async(q, ^{
      for (int k = 0; k < 50; k++) {
          dispatch_semaphore_wait(ping, DISPATCH_TIME_FOREVER);
          rounds++;
          dispatch_semaphore_signal(pong);
      }
    });
    for (int k = 0; k < 50; k++) {
        dispatch_semaphore_signal(ping);
        dispatch_semaphore_wait(pong, DISPATCH_TIME_FOREVER);
    }
    printf("ping-pong rounds=%d\n", rounds);

    __block int64_t applied = 0;
    dispatch_apply(8, q, ^(size_t i) {
      __atomic_fetch_add(&applied, (int64_t)i, __ATOMIC_SEQ_CST);
    });
    printf("apply total=%lld\n", (long long)applied);
    printf("done\n");
    return 0;
}
