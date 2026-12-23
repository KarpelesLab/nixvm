// State no snapshot can hold (tests/snapshot.rs): a thread parked on a
// futex word of a shared page nothing maps any more. It waited on a word of
// its own, was requeued (FUTEX_CMP_REQUEUE) onto a word of a MAP_SHARED
// mapping, and the mapping was unmapped: nothing can name the word, to wake
// it or to save where it waits. The snapshot asked for at `ready` must be
// refused, naming that, and the guest must carry on undisturbed (its exit
// takes the parked thread along, as on Linux).
#define _GNU_SOURCE
#include <linux/futex.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static uint32_t word;

static void *waiter(void *a) {
    (void)a;
    syscall(SYS_futex, &word, FUTEX_WAIT, 0, 0, 0, 0);
    return 0;
}

int main(void) {
    uint32_t *shared = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shared == MAP_FAILED)
        return 90;
    shared[0] = 0;
    pthread_t t;
    pthread_create(&t, 0, waiter, 0);
    struct timespec ms = {0, 1000 * 1000};
    // Wake nobody, requeue the one waiter (once it waits).
    while (syscall(SYS_futex, &word, FUTEX_CMP_REQUEUE, 0, (void *)1, shared, 0) != 1)
        nanosleep(&ms, 0);
    munmap(shared, 4096);
    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 300 * 1000 * 1000};
    nanosleep(&req, 0);
    printf("still here 5\n");
    return 3;
}
