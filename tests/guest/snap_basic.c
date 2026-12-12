// Snapshot of a process and its child (tests/snapshot.rs): heap, a tmpfs file
// open at an offset (shared with the child), a pipe holding data, a child
// blocked reading another pipe, and a nanosleep in progress when the
// snapshot is taken. Prints "ready" once all of that is set up, then sleeps;
// the test snapshots it during the sleep and restores it, and what it prints
// after must be what an uninterrupted run prints. After the restore it forks
// again, so new tasks come from restored ones.
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/wait.h>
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
    int to_child[2];
    if (pipe(to_child) != 0)
        return 92;
    pid_t child = fork();
    if (child == 0) {
        close(to_child[1]);
        char b[16] = {0};
        ssize_t n = read(to_child[0], b, sizeof b - 1);
        // Through the descriptor it shares with its parent.
        write(fd, "child\n", 6);
        printf("child got %zd: %s (heap byte %u)\n", n, b, buf[12345]);
        fflush(stdout);
        _exit(5);
    }
    close(to_child[0]);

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
    fflush(stdout);

    write(to_child[1], "wake", 4);
    int status = 0;
    waitpid(child, &status, 0);
    printf("child exited %d\n", WEXITSTATUS(status));

    pid_t again = fork();
    if (again == 0)
        _exit(9);
    waitpid(again, &status, 0);
    printf("new child exited %d\n", WEXITSTATUS(status));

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
