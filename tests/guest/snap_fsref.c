// Filesystems by reference across a snapshot (tests/snapshot.rs,
// tests/snapshot_fs.rs): each path given is read before the snapshot (one
// kept open), then, restored, read again through the open descriptor and by
// path, and what each holds is printed: its size and a checksum.
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static unsigned long sum(int fd, long *len) {
    unsigned long s = 5381;
    char buf[4096];
    long n, total = 0;
    while ((n = read(fd, buf, sizeof buf)) > 0) {
        for (long i = 0; i < n; i++)
            s = s * 33 + (unsigned char)buf[i];
        total += n;
    }
    *len = total;
    return s;
}

int main(int argc, char **argv) {
    int fds[16];
    int n = argc - 1 > 16 ? 16 : argc - 1;
    for (int i = 0; i < n; i++) {
        fds[i] = open(argv[i + 1], O_RDONLY);
        if (fds[i] < 0) {
            printf("open %s failed\n", argv[i + 1]);
            return 1;
        }
        char c;
        if (read(fds[i], &c, 1) < 0) {
            printf("read %s failed\n", argv[i + 1]);
            return 1;
        }
        lseek(fds[i], 0, SEEK_SET);
    }
    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 300 * 1000 * 1000};
    nanosleep(&req, 0);
    for (int i = 0; i < n; i++) {
        long a, b;
        unsigned long s1 = sum(fds[i], &a);
        int fd = open(argv[i + 1], O_RDONLY);
        if (fd < 0) {
            printf("%s: gone\n", argv[i + 1]);
            continue;
        }
        unsigned long s2 = sum(fd, &b);
        printf("%s: %ld %lx %s\n", argv[i + 1], a, s1, a == b && s1 == s2 ? "same" : "DIFFERENT");
    }
    return 0;
}
