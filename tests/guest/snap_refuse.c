// State snapshots don't cover yet (tests/snapshot.rs): an eventfd held open
// while the snapshot is asked for. It must be refused, naming it, and the
// guest must carry on undisturbed.
#include <stdio.h>
#include <sys/eventfd.h>
#include <time.h>
#include <unistd.h>

int main(void) {
    int e = eventfd(0, 0);
    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 300 * 1000 * 1000};
    nanosleep(&req, 0);
    unsigned long long v = 5;
    write(e, &v, sizeof v);
    read(e, &v, sizeof v);
    printf("still here %llu\n", v);
    return 3;
}
