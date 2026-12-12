// Snapshot of a multi-threaded guest (tests/snapshot.rs): four threads parked
// in a condition variable (futex waits) and the main thread asleep when the
// snapshot is taken; restored, the broadcast must wake them all.
#include <pthread.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t c = PTHREAD_COND_INITIALIZER;
static int go = 0, waiting = 0;
static long results[4];

static void *worker(void *arg) {
    long id = (long)arg;
    pthread_mutex_lock(&m);
    waiting++;
    while (!go)
        pthread_cond_wait(&c, &m);
    pthread_mutex_unlock(&m);
    long s = 0;
    for (long i = 0; i < 2000000; i++)
        s += i * (id + 1) % 7;
    results[id] = s;
    return 0;
}

int main(void) {
    pthread_t t[4];
    for (long i = 0; i < 4; i++)
        pthread_create(&t[i], 0, worker, (void *)i);
    for (;;) {
        pthread_mutex_lock(&m);
        int w = waiting;
        pthread_mutex_unlock(&m);
        if (w == 4)
            break;
        usleep(1000);
    }
    // Let them get into the wait proper.
    usleep(20000);
    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 300 * 1000 * 1000};
    nanosleep(&req, 0);
    pthread_mutex_lock(&m);
    go = 1;
    pthread_cond_broadcast(&c);
    pthread_mutex_unlock(&m);
    for (int i = 0; i < 4; i++)
        pthread_join(t[i], 0);
    for (int i = 0; i < 4; i++)
        printf("thread %d: %ld\n", i, results[i]);
    return 0;
}
