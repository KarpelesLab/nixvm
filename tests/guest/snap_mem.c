// Memory across a snapshot (tests/snapshot.rs): shared anonymous memory a
// parent and its child both increment, with the child blocked in a futex
// wait on it; a memfd with seals, mapped shared; a /tmp file mapped shared
// (a dirty page not written back yet) and private (a page of its own);
// a /dev/shm file mapped shared; mlock, mseal, MADV_WIPEONFORK, a PROT_NONE
// guard page and a membarrier registration; and many pages with the same
// contents. Prints "ready" once
// it's all set up, then sleeps; what it prints after must be the same
// whether or not it was snapshotted and restored meanwhile.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static long futex(volatile int *w, int op, int v) {
    return syscall(SYS_futex, w, op, v, NULL, NULL, 0);
}

static volatile sig_atomic_t segv;
static void on_segv(int s) {
    (void)s;
    segv = 1;
    _exit(0x5e);
}

int main(void) {
    const long ps = 4096;
    volatile int *sh = mmap(0, 4 * ps, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (sh == MAP_FAILED)
        return 90;
    pid_t c = fork();
    if (c == 0) {
        for (int i = 0; i < 1000; i++)
            __sync_fetch_and_add(&sh[0], 1);
        // Blocked here (a futex wait in shared memory) when snapshotted.
        while (sh[16] == 0)
            futex(&sh[16], FUTEX_WAIT, 0);
        for (int i = 0; i < 1000; i++)
            __sync_fetch_and_add(&sh[0], 1);
        _exit(3);
    }
    for (int i = 0; i < 1000; i++)
        __sync_fetch_and_add(&sh[0], 1);
    while (sh[0] < 2000)
        usleep(1000);

    // A sealed memfd, mapped shared.
    int mfd = memfd_create("snapm", MFD_ALLOW_SEALING);
    char pat[3 * 4096];
    for (int i = 0; i < (int)sizeof pat; i++)
        pat[i] = 'a' + i % 26;
    if (mfd < 0 || write(mfd, pat, sizeof pat) != sizeof pat || ftruncate(mfd, sizeof pat + 100))
        return 91;
    if (fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW))
        return 92;
    char *mm = mmap(0, sizeof pat + 100, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    mm[5000] = 'Z';

    // A file, mapped shared (dirty) and private (a page of its own).
    int fd = open("/tmp/m.dat", O_CREAT | O_RDWR | O_TRUNC, 0644);
    memset(pat, 'f', 2 * ps);
    if (write(fd, pat, 2 * ps) != 2 * ps)
        return 93;
    char *fs = mmap(0, 2 * ps, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    char *fp = mmap(0, 2 * ps, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    fs[10] = 'S';
    fp[ps + 7] = 'P';

    // /dev/shm, as shm_open has it.
    int sfd = open("/dev/shm/snapx", O_CREAT | O_RDWR, 0600);
    if (sfd < 0 || ftruncate(sfd, ps))
        return 94;
    char *sm = mmap(0, ps, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    strcpy(sm, "in /dev/shm");

    // Policies: a locked page, a wipe-on-fork page, a guard page between.
    char *g = mmap(0, 3 * ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    g[0] = 1;
    g[2 * ps] = 2;
    if (mprotect(g + ps, ps, PROT_NONE) || mlock(g, ps) || madvise(g + 2 * ps, ps, MADV_WIPEONFORK))
        return 95;
    // mseal the locked page; register for private expedited membarriers.
    long sealed = syscall(462, g, ps, 0);
    if (syscall(SYS_membarrier, 16 /* REGISTER_PRIVATE_EXPEDITED */, 0, 0))
        return 96;

    // 4 MiB of one page's contents over and over, and 4 MiB of zeros.
    size_t big = 4 << 20;
    unsigned char *rep = mmap(0, big, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    unsigned char *zero = mmap(0, big, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    for (size_t i = 0; i < big; i++) {
        rep[i] = (unsigned char)(i % ps * 7);
        zero[i] = 0;
    }

    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 300 * 1000 * 1000};
    nanosleep(&req, NULL);

    // Wake the child; it adds its second thousand.
    sh[16] = 1;
    futex(&sh[16], FUTEX_WAKE, 1);
    int st = 0;
    waitpid(c, &st, 0);
    for (int i = 0; i < 1000; i++)
        __sync_fetch_and_add(&sh[0], 1);
    printf("shared counter %d, child %d\n", sh[0], WEXITSTATUS(st));

    char b[8] = {0};
    pread(mfd, b, 1, 5000);
    struct stat s;
    fstat(mfd, &s);
    int r = ftruncate(mfd, 10);
    printf("memfd: seals %#x byte %c size %ld shrink %d/%d mapped %c%c\n",
           fcntl(mfd, F_GET_SEALS), b[0], (long)s.st_size, r, r ? errno : 0, mm[0], mm[sizeof pat - 1]);

    char f1 = 0, f2 = 0;
    pread(fd, &f1, 1, 10);
    pread(fd, &f2, 1, ps + 7);
    printf("file: shared %c private %c%c, in the file %c %c\n", fs[10], fp[ps + 7], fp[10], f1, f2);
    munmap(fs, 2 * ps);
    pread(fd, &f1, 1, 10);
    printf("file after munmap %c\n", f1);

    char d[32] = {0};
    int s2 = open("/dev/shm/snapx", O_RDONLY);
    read(s2, d, sizeof d - 1);
    printf("devshm: %s / %s\n", sm, d);

    unsigned long sum = 0;
    for (size_t i = 0; i < big; i++)
        sum = sum * 31 + rep[i] + zero[i];
    printf("pages sum %lx\n", sum);

    pid_t w = fork();
    if (w == 0)
        _exit(g[0] * 10 + g[2 * ps]);
    waitpid(w, &st, 0);
    printf("wipe-on-fork: child saw %d\n", WEXITSTATUS(st));
    signal(SIGSEGV, on_segv);
    w = fork();
    if (w == 0) {
        g[ps] = 1;
        _exit(1);
    }
    waitpid(w, &st, 0);
    printf("guard page: %#x\n", WEXITSTATUS(st));
    r = mprotect(g, ps, PROT_READ);
    printf("mseal %ld: mprotect %d/%d\n", sealed, r, r ? errno : 0);
    printf("membarrier %ld\n", syscall(SYS_membarrier, 8 /* PRIVATE_EXPEDITED */, 0, 0));
    return 0;
}
