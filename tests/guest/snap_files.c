// Files across a snapshot (tests/snapshot.rs): a flock and a POSIX record
// lock the parent holds, with a child blocked waiting for both; an OFD lock;
// fcntl owner and signal; an open file that was unlinked; a shared mapping of
// a file that has another name since; a program that is unlinked while it runs
// and runs itself again through /proc/self/exe; locks taken through a bind mount that is
// mounted over since; a directory's flock,
// held by two descriptors of one open; the time of a store into a memfd; and working directories: one renamed, one removed, one
// mounted over. Prints "ready"
// once set up, then sleeps; what it prints after must be the same whether or
// not it was snapshotted and restored meanwhile.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int setlk(int fd, int cmd, short type, off_t start, off_t len) {
    struct flock fl = {.l_type = type, .l_whence = SEEK_SET, .l_start = start, .l_len = len};
    return fcntl(fd, cmd, &fl);
}

static struct flock getlk(int fd, int cmd, short type, off_t start, off_t len) {
    struct flock fl = {.l_type = type, .l_whence = SEEK_SET, .l_start = start, .l_len = len};
    fcntl(fd, cmd, &fl);
    return fl;
}

// A child in directory `dir`, which says where it is once a byte comes through
// `go`, whatever became of the directory in the meantime.
static pid_t place(const char *dir, int go[2]) {
    char c, buf[256];
    int there[2];
    pipe(there);
    pid_t pid = fork();
    if (pid) {
        close(there[1]);
        read(there[0], &c, 1);
        close(there[0]);
        return pid;
    }
    if (chdir(dir) || write(there[1], "x", 1) != 1 || read(go[0], &c, 1) != 1)
        _exit(1);
    struct stat st;
    int gone = !getcwd(buf, sizeof buf);
    printf("%s: %s, ", dir, gone ? strerror(errno) : buf);
    printf("%s, ", stat(".", &st) ? strerror(errno) : st.st_nlink ? "there" : "no links");
    printf("%s, ", access("file", F_OK) ? "empty" : "its file");
    printf("%s\n", chdir("..") || !getcwd(buf, sizeof buf) ? strerror(errno) : buf);
    fflush(stdout);
    _exit(0);
}

// A child that runs a copy of this program, unlinked since. Once a byte comes
// through `go` it runs that again by its link in /proc, this time to end.
static pid_t runs_unlinked(const char *path, int go[2]) {
    char c, buf[4096], a[16], b[16];
    ssize_t n;
    int in = open("/proc/self/exe", O_RDONLY);
    int copy = open(path, O_CREAT | O_EXCL | O_WRONLY, 0755), there[2];
    while ((n = read(in, buf, sizeof buf)) > 0)
        write(copy, buf, n);
    close(in);
    close(copy);
    pipe(there);
    pid_t pid = fork();
    if (pid == 0) {
        snprintf(a, sizeof a, "%d", there[1]);
        snprintf(b, sizeof b, "%d", go[0]);
        execl(path, path, "unlinked", a, b, NULL);
        write(there[1], "x", 1);
        _exit(1);
    }
    close(there[1]);
    read(there[0], &c, 1);
    close(there[0]);
    return pid;
}

static int unlinked(char **argv) {
    char c, buf[256];
    struct stat st;
    int there = atoi(argv[2]), go = atoi(argv[3]);
    unlink(argv[0]);
    write(there, "x", 1);
    close(there);
    if (read(go, &c, 1) != 1)
        return 1;
    ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    buf[n < 0 ? 0 : n] = 0;
    int links = stat("/proc/self/exe", &st) ? -1 : (int)st.st_nlink;
    int w = open("/proc/self/exe", O_WRONLY);
    printf("program: %s, %d links, written: %s\n", buf, links, w < 0 ? strerror(errno) : "yes");
    fflush(stdout);
    execl("/proc/self/exe", argv[0], "again", NULL);
    printf("program: not run again: %s\n", strerror(errno));
    return 1;
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "unlinked"))
        return unlinked(argv);
    if (argc > 1) {
        printf("program: run %s\n", argv[1]);
        return 0;
    }
    int fd = open("/tmp/lockf", O_CREAT | O_RDWR, 0644);
    if (fd < 0 || write(fd, "0123456789abcdefghijklmnopqrstuvwxyz", 36) != 36)
        return 90;
    if (flock(fd, LOCK_EX) || setlk(fd, F_SETLK, F_WRLCK, 0, 10))
        return 91;
    int fd2 = open("/tmp/lockf", O_RDWR);
    if (setlk(fd2, F_OFD_SETLK, F_RDLCK, 20, 5))
        return 92;
    if (fcntl(fd, F_SETOWN, 1234) || fcntl(fd, F_SETSIG, SIGUSR1))
        return 93;
    int u = open("/tmp/gone", O_CREAT | O_RDWR, 0644);
    if (u < 0 || write(u, "unlinked data", 13) != 13 || unlink("/tmp/gone"))
        return 94;
    // A mapping, its descriptor closed, of a file by another name since.
    int m = open("/tmp/mapped", O_CREAT | O_RDWR, 0644);
    ftruncate(m, 4096);
    char *map = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, m, 0);
    close(m);
    if (map == MAP_FAILED || link("/tmp/mapped", "/tmp/linked") || unlink("/tmp/mapped"))
        return 95;
    // Locks through one mount of a filesystem, to be met through the other.
    mkdir("/tmp/m", 0755);
    mkdir("/tmp/b", 0755);
    if (mount("none", "/tmp/m", "tmpfs", 0, NULL) || mount("/tmp/m", "/tmp/b", NULL, MS_BIND, NULL))
        return 96;
    int bound = open("/tmp/b/lockf", O_CREAT | O_RDWR, 0644);
    if (flock(bound, LOCK_EX) || setlk(bound, F_SETLK, F_WRLCK, 0, 0) || mount("none", "/tmp/b", "tmpfs", 0, NULL))
        return 97;
    // Stored into just before: its time isn't looked at until after.
    struct stat untouched, touched;
    struct timespec tick = {0, 20 * 1000 * 1000};
    int memfd = memfd_create("stored", 0);
    ftruncate(memfd, 4096);
    char *mem = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, memfd, 0);
    fstat(memfd, &untouched);
    nanosleep(&tick, NULL);
    mem[0] = 1;
    // Three to be in directories that are moved, removed and mounted over.
    const char *dirs[] = {"/tmp/moved", "/tmp/removed", "/tmp/over"};
    int gos[3][2];
    pid_t places[3];
    for (int i = 0; i < 3; i++) {
        char name[64];
        mkdir(dirs[i], 0755);
        snprintf(name, sizeof name, "%s/file", dirs[i]);
        if (i != 1)
            close(open(name, O_CREAT | O_RDWR, 0644));
        pipe(gos[i]);
        places[i] = place(dirs[i], gos[i]);
    }
    if (rename("/tmp/moved", "/tmp/to") || rmdir("/tmp/removed") || mount("none", "/tmp/over", "tmpfs", 0, NULL))
        return 98;
    int again[2];
    pipe(again);
    pid_t program = runs_unlinked("/tmp/program", again);

    int go[2];
    pipe(go);
    pid_t waiter = fork();
    if (waiter == 0) {
        int f = open("/tmp/lockf", O_RDWR);
        write(go[1], "x", 1);
        // Blocked here (and then in flock) when snapshotted.
        int a = setlk(f, F_SETLKW, F_WRLCK, 0, 10);
        int b = flock(f, LOCK_EX);
        printf("waiter: setlkw %d flock %d\n", a, b);
        fflush(stdout);
        _exit(4);
    }
    char x;
    read(go[0], &x, 1);
    int dir = open("/tmp/m", O_RDONLY | O_DIRECTORY), dir2 = dup(dir), dirp = open("/tmp/m", O_PATH);
    if (flock(dir, LOCK_EX))
        return 99;

    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 300 * 1000 * 1000};
    nanosleep(&req, NULL);

    fstat(memfd, &touched);
    long long took = (touched.st_mtim.tv_sec - untouched.st_mtim.tv_sec) * 1000000000LL + touched.st_mtim.tv_nsec -
                     untouched.st_mtim.tv_nsec;
    printf("memfd: stored into %s\n", took <= 0 ? "never" : took < 200 * 1000 * 1000 ? "before" : "since");
    printf("owner %d sig %d\n", fcntl(fd, F_GETOWN), fcntl(fd, F_GETSIG));
    pid_t me = getpid();
    pid_t c = fork();
    if (c == 0) {
        int f = open("/tmp/lockf", O_RDWR);
        struct flock a = getlk(f, F_GETLK, F_WRLCK, 0, 10);
        struct flock b = getlk(f, F_OFD_GETLK, F_WRLCK, 20, 5);
        int nb = flock(f, LOCK_EX | LOCK_NB);
        printf("posix lock %s by parent %d; ofd lock %s pid %d; flock %d/%s\n",
               a.l_type == F_WRLCK ? "write" : "none", a.l_pid == me,
               b.l_type == F_RDLCK ? "read" : "none", b.l_pid,
               nb, nb ? strerror(errno) : "-");
        f = open("/tmp/m/lockf", O_RDWR);
        a = getlk(f, F_GETLK, F_WRLCK, 0, 0);
        printf("bound: posix lock %s; flock %d\n", a.l_type == F_WRLCK ? "write" : "none", flock(f, LOCK_EX | LOCK_NB));
        fflush(stdout);
        _exit(0);
    }
    int st;
    waitpid(c, &st, 0);

    int f = open("/tmp/m", O_RDONLY);
    int held = flock(f, LOCK_EX | LOCK_NB);
    close(dir);
    int dup_ = flock(f, LOCK_EX | LOCK_NB);
    close(dir2);
    printf("directory: flock %d, a dup's %d, closed %d; O_PATH %d\n", held, dup_, flock(f, LOCK_EX | LOCK_NB),
           flock(dirp, LOCK_EX | LOCK_NB));

    char buf[32] = {0};
    pread(u, buf, sizeof buf - 1, 0);
    struct stat s;
    printf("unlinked: %s, name %s\n", buf, stat("/tmp/gone", &s) ? "gone" : "there");

    // (Renamed again now.)
    mkdir("/tmp/up", 0755);
    rename("/tmp/to", "/tmp/up/to");
    for (int i = 0; i < 3; i++) {
        write(gos[i][1], "x", 1);
        waitpid(places[i], NULL, 0);
    }

    write(again[1], "x", 1);
    waitpid(program, NULL, 0);

    strcpy(map, "stored");
    munmap(map, 4096);
    int l = open("/tmp/linked", O_RDONLY);
    memset(buf, 0, sizeof buf);
    read(l, buf, sizeof buf - 1);
    fstat(l, &s);
    printf("mapped: %s, links %d\n", buf, (int)s.st_nlink);

    setlk(fd, F_SETLK, F_UNLCK, 0, 10);
    flock(fd, LOCK_UN);
    waitpid(waiter, &st, 0);
    printf("waiter exited %d\n", WEXITSTATUS(st));
    return 0;
}
