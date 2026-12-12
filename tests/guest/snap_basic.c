// Snapshot of a single-process guest (tests/snapshot.rs): heap, a tmpfs file
// open at an offset, a pipe holding data, and a nanosleep in progress when
// the snapshot is taken. Prints "ready" once all of that is set up, then
// sleeps; the test snapshots it during the sleep and restores it, and what
// it prints after must be what an uninterrupted run prints.
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

int main(void) {
    size_t n = 1 << 20;
    unsigned char *buf = malloc(n);
    for (size_t i = 0; i < n; i++)
        buf[i] = (unsigned char)(i * 31 + 7);

    int fd = open("/tmp/data.txt", O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0 || write(fd, "hello tmpfs\n", 12) != 12)
        return 90;
    int p[2];
    if (pipe(p) != 0 || write(p[1], "through the pipe", 16) != 16)
        return 91;

    printf("ready\n");
    fflush(stdout);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    struct timespec req = {0, 400 * 1000 * 1000}, rem = {0, 0};
    int r = nanosleep(&req, &rem);
    int e = r ? errno : 0;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    long ms = (t1.tv_sec - t0.tv_sec) * 1000 + (t1.tv_nsec - t0.tv_nsec) / 1000000;
    printf("nanosleep=%d errno=%d slept_enough=%d\n", r, e, ms >= 400);

    char got[32] = {0};
    read(p[0], got, 16);
    printf("pipe: %s\n", got);

    write(fd, "more\n", 5);
    lseek(fd, 0, SEEK_SET);
    char f[64] = {0};
    read(fd, f, sizeof f - 1);
    printf("file: %s", f);

    unsigned sum = 0;
    for (size_t i = 0; i < n; i++)
        sum = sum * 33 + buf[i];
    printf("heap sum %08x\n", sum);
    printf("pid %d ppid %d\n", getpid(), getppid());
    return 7;
}
