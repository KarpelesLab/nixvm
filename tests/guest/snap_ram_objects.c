// Build with gcc -static -O1. Restart after "ready", then send any line.
#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/shm.h>
#include <sys/wait.h>
#include <unistd.h>

enum { P = 4096, RW = PROT_READ | PROT_WRITE };

static volatile char *map(int fd, int flags) {
    void *p = mmap(NULL, 3 * P, RW, flags, fd, 0);
    assert(p != MAP_FAILED);
    return p;
}

int main(void) {
    int mfd = memfd_create("mapped", 0);
    int file = open("/tmp/mapped", O_RDWR | O_CREAT | O_TRUNC, 0600);
    assert(mfd >= 0 && file >= 0 && !ftruncate(mfd, 3 * P) && !ftruncate(file, 3 * P));
    volatile char *anon = map(-1, MAP_SHARED | MAP_ANONYMOUS);
    volatile char *obj = map(mfd, MAP_SHARED);
    volatile char *shared = map(file, MAP_SHARED), *priv = map(file, MAP_PRIVATE);
    anon[1] = 'a';
    obj[2 * P] = 'm';
    shared[0] = 's';
    priv[P] = 'p';
    shared[P] = 'f';

    int active = shmget(IPC_PRIVATE, P + 1, 0600);
    int kept = shmget(IPC_PRIVATE, P, 0600);
    char *a = shmat(active, NULL, 0), *b = shmat(kept, NULL, 0);
    assert(a != (void *)-1 && b != (void *)-1);
    a[P] = 'x';
    b[0] = 'y';
    assert(!shmctl(active, IPC_RMID, NULL) && !shmdt(b));

    // Leave a child sharing a private page with the parent. After the
    // restart the parent's store must not change the child's copy.
    int sync[2];
    assert(!pipe(sync));
    volatile char *cow = map(-1, MAP_PRIVATE | MAP_ANONYMOUS);
    cow[0] = 'c';
    pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        close(sync[1]);
        char signal;
        assert(read(sync[0], &signal, 1) == 1);
        assert(cow[0] == 'c' && anon[1] == 'z');
        _exit(0);
    }
    close(sync[0]);
    puts("ready");
    fflush(stdout);
    assert(getchar() != EOF);
    char c;
    assert(anon[1] == 'a' && obj[P] == 0 && obj[2 * P] == 'm');
    cow[0] = 'd';
    anon[1] = 'z';
    assert(write(sync[1], "!", 1) == 1);
    int status;
    assert(waitpid(child, &status, 0) == child && status == 0 && cow[0] == 'd');
    assert(pread(mfd, &c, 1, 2 * P) == 1 && c == 'm');
    assert(shared[0] == 's' && priv[0] == 's' && shared[P] == 'f' && priv[P] == 'p');
    shared[0] = 't';
    assert(priv[0] == 't' && pread(file, &c, 1, P) == 1 && c == 'f');
    b = shmat(kept, NULL, SHM_RDONLY);
    assert(b != (void *)-1 && a[P] == 'x' && b[0] == 'y');
    assert(!shmdt(a) && !shmdt(b) && !shmctl(kept, IPC_RMID, NULL));
    puts("objects ok");
    return 0;
}
