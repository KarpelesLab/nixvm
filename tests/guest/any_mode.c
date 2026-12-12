/* Linux checks file permissions at open: a descriptor opened for reading and
 * writing stays so whatever the file's mode, the mode it was created with or
 * one it was given after (issues #30 and #34). Run in the current directory,
 * which the Rust test makes a host directory (a passthrough mount); passes
 * on Linux as any user too. Leaves its files (f<mode>, sed) for the test to
 * check on the host. */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int failed;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                        \
            printf(__VA_ARGS__);                                               \
            printf(" (errno %d)\n", errno);                                    \
            failed = 1;                                                        \
        }                                                                      \
    } while (0)

static char big[9000];
static char back[sizeof big];

static unsigned mode_of(int fd) {
    struct stat st;
    if (fstat(fd, &st) < 0)
        return 07777 + 1;
    return st.st_mode & 07777;
}

/* Create `mode` (umask 0) with `access`, then write, read back, truncate,
 * map shared, chmod 0000 and write again, all through the one descriptor. */
static void one(unsigned mode, int access) {
    char name[32];
    snprintf(name, sizeof name, "f%o%s", mode, access == O_WRONLY ? "w" : "");
    int fd = open(name, O_CREAT | O_EXCL | access, mode);
    CHECK(fd >= 0, "create %s", name);
    if (fd < 0)
        return;
    CHECK(mode_of(fd) == mode, "%s: mode %o", name, mode_of(fd));
    CHECK(write(fd, big, sizeof big) == (ssize_t)sizeof big, "%s: write", name);
    if (access == O_RDWR) {
        memset(back, 0, sizeof back);
        CHECK(pread(fd, back, sizeof back, 0) == (ssize_t)sizeof back, "%s: pread", name);
        CHECK(memcmp(back, big, sizeof big) == 0, "%s: read back", name);
    }
    CHECK(ftruncate(fd, 8192) == 0, "%s: ftruncate", name);
    struct stat st;
    CHECK(fstat(fd, &st) == 0 && st.st_size == 8192, "%s: size", name);
    if (access == O_RDWR) {
        char *p = mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        CHECK(p != MAP_FAILED, "%s: mmap", name);
        if (p != MAP_FAILED) {
            CHECK(memcmp(p, big, 8192) == 0, "%s: mapped contents", name);
            memcpy(p + 4096, "mapped", 6);
            CHECK(msync(p, 8192, MS_SYNC) == 0, "%s: msync", name);
            munmap(p, 8192);
            CHECK(pread(fd, back, 6, 4096) == 6 && memcmp(back, "mapped", 6) == 0,
                  "%s: written back", name);
        }
    }
    CHECK(fchmod(fd, 0) == 0, "%s: fchmod 0", name);
    CHECK(mode_of(fd) == 0, "%s: mode after fchmod %o", name, mode_of(fd));
    CHECK(pwrite(fd, "tail", 4, 8192) == 4, "%s: write after fchmod 0", name);
    if (access == O_RDWR)
        CHECK(pread(fd, back, 4, 8192) == 4 && memcmp(back, "tail", 4) == 0,
              "%s: read after fchmod 0", name);
    CHECK(fchmod(fd, mode) == 0, "%s: fchmod back", name);
    close(fd);
    CHECK(stat(name, &st) == 0 && (st.st_mode & 07777) == mode && st.st_size == 8196,
          "%s: stat %o %lld", name, st.st_mode & 07777, (long long)st.st_size);
}

int main(void) {
    for (size_t i = 0; i < sizeof big; i++)
        big[i] = (char)(i * 7 + 1);
    umask(0);
    static const unsigned modes[] = {0000, 0200, 0400, 0444, 0600, 0100};
    for (size_t i = 0; i < sizeof modes / sizeof *modes; i++) {
        one(modes[i], O_RDWR);
        one(modes[i], O_WRONLY);
    }

    /* The issue's repro, as GNU sed -i makes its temporary file. */
    mode_t old = umask(0700);
    int fd = open("sed", O_CREAT | O_EXCL | O_RDWR, 0600);
    umask(old);
    CHECK(fd >= 0, "sed: open");
    CHECK(mode_of(fd) == 0, "sed: mode %o", mode_of(fd));
    CHECK(write(fd, big, sizeof big) == (ssize_t)sizeof big, "sed: write");
    CHECK(fchmod(fd, 0644) == 0, "sed: fchmod");
    close(fd);

    if (!failed)
        printf("PASS\n");
    return failed;
}
