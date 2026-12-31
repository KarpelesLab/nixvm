/* One file, however it is reached: another name, another mount, another open
 * of it, a mapping of it, or the directory a process is in.
 *
 * - links: a hard link to a symlink or a FIFO is the same inode, counted
 *   (fs/libfs.c simple_link), not another one like it.
 * - tmpfiles: a file without a name has no links (O_TMPFILE, memfd_create),
 *   and one once linkat gave it a name; one that lost its last name, or was
 *   opened with O_EXCL, gets none (mm/shmem.c; fs/namei.c vfs_tmpfile, vfs_link).
 * - stores: what is stored through a MAP_SHARED mapping is what every way to
 *   read the file finds at once, and what is written is what the mapping shows.
 * - times: what is stored through a mapping moves the file's times.
 * - locks: flock, POSIX and OFD locks are of the inode (fs/locks.c): they meet
 *   through hard links and bind mounts, and across an overlay's copy-up. A
 *   directory takes a flock as a file does.
 * - sockets: a bound AF_UNIX socket is its file, found by any link to it,
 *   renamed or through another mount (net/unix/af_unix.c, unix_find_bsd).
 * - places: a working directory and a root are directories, not names: they
 *   go along with a rename, and one that was removed has no name (getcwd:
 *   ENOENT) and takes nothing new (d_path.c, fs/namei.c).
 *
 * Runs in each directory named on the command line, or in /tmp, /dev/shm and
 * /mnt (in the VM a tmpfs, shared memory, and the overlay over the root). `--lower FILE` names a file
 * only an overlay's lower layer has (with 0, 1 and 2 after it, a directory with d and a FIFO with p), and
 * `--only links` (or another of the above) runs that alone.
 *
 * Passes on Linux as any user: `./same_file /dev/shm "$HOME"`, and with the
 * mounts: `unshare -Urm ./same_file /tmp`.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/sendfile.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#define PAGE 4096
#define LEN (4 * PAGE)

static int fails;
static const char *base;
#define CHECK(c, ...) do { errno = 0; int ok_ = (c); int e_ = errno; if (!ok_) { fails++; printf("FAIL: %s: ", base); printf(__VA_ARGS__); printf(" (line %d, errno %d)\n", __LINE__, e_); fflush(stdout); } } while (0)

static int make(const char *path, char fill, size_t len) {
    static char b[LEN];
    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    memset(b, fill, sizeof b);
    if (fd < 0 || write(fd, b, len) != (ssize_t)len) {
        printf("FAIL: %s: make %s (errno %d)\n", base, path, errno);
        exit(1);
    }
    return fd;
}

static int child(pid_t pid) {
    int st = -1;
    return waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

/* Run `f` in a child, with its own failures. */
static void apart(void (*f)(void), const char *what) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        fails = 0;
        f();
        fflush(stdout);
        _exit(fails != 0);
    }
    CHECK(child(pid), "%s", what);
}

/* ---- links ---- */

static void links(void) {
    struct stat a, b;
    char to[16] = {0};
    CHECK(symlink("nowhere", "s") == 0 && link("s", "t") == 0, "link a symlink");
    CHECK(lstat("s", &a) == 0 && lstat("t", &b) == 0 && S_ISLNK(b.st_mode), "lstat");
    CHECK(a.st_ino == b.st_ino && a.st_nlink == 2 && b.st_nlink == 2, "a linked symlink: inodes %s, %d and %d links",
          a.st_ino == b.st_ino ? "alike" : "differ", (int)a.st_nlink, (int)b.st_nlink);
    CHECK(rename("s", "t") == 0 && lstat("s", &a) == 0, "a rename between names of one inode does nothing");
    CHECK(unlink("s") == 0 && lstat("t", &b) == 0 && b.st_nlink == 1, "unlink one name");
    CHECK(readlink("t", to, sizeof to) == 7 && !memcmp(to, "nowhere", 7), "readlink");
    CHECK(unlink("t") == 0, "unlink");

    CHECK(mkfifo("s", 0600) == 0 && link("s", "t") == 0, "link a FIFO");
    CHECK(chmod("s", 0640) == 0 && stat("s", &a) == 0 && stat("t", &b) == 0 && S_ISFIFO(b.st_mode), "stat");
    CHECK(a.st_ino == b.st_ino && a.st_nlink == 2 && (b.st_mode & 0777) == 0640, "a linked FIFO: inodes %s, %d links, %o",
          a.st_ino == b.st_ino ? "alike" : "differ", (int)a.st_nlink, b.st_mode & 0777);
    int r = open("s", O_RDONLY | O_NONBLOCK), w = open("t", O_WRONLY | O_NONBLOCK);
    CHECK(r >= 0 && w >= 0 && write(w, "hi", 2) == 2 && read(r, to, 2) == 2 && !memcmp(to, "hi", 2), "one FIFO by both names");
    close(r); close(w);
    CHECK(unlink("s") == 0 && unlink("t") == 0, "unlink");
}

/* ---- tmpfiles ---- */

static void unnamed(int fd, const char *what) {
    struct stat st;
    struct statx sx;
    char link[64];
    CHECK(fstat(fd, &st) == 0 && st.st_nlink == 0, "%s: fstat: %d links", what, (int)st.st_nlink);
    CHECK(fstatat(fd, "", &st, AT_EMPTY_PATH) == 0 && st.st_nlink == 0, "%s: fstatat: %d links", what, (int)st.st_nlink);
    CHECK(statx(fd, "", AT_EMPTY_PATH, STATX_NLINK, &sx) == 0 && sx.stx_nlink == 0, "%s: statx: %d links", what, (int)sx.stx_nlink);
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    CHECK(stat(link, &st) == 0 && st.st_nlink == 0, "%s: stat %s: %d links", what, link, (int)st.st_nlink);
}

static int link_(const char *fd, const char *to) {
    return linkat(AT_FDCWD, fd, AT_FDCWD, to, AT_SYMLINK_FOLLOW);
}

static void tmpfiles(void) {
    struct stat st, named;
    char link[64];
    int m = memfd_create("same_file", 0);
    unnamed(m, "memfd");
    close(m);
    int fd = open(".", O_TMPFILE | O_RDWR, 0600);
    if (fd < 0 && errno == EOPNOTSUPP) {
        printf("note: %s: no O_TMPFILE\n", base);
        return;
    }
    CHECK(fd >= 0, "O_TMPFILE");
    unnamed(fd, "O_TMPFILE");
    CHECK(write(fd, "x", 1) == 1 && fchmod(fd, 0640) == 0, "write");
    unnamed(fd, "O_TMPFILE, written");
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    CHECK(linkat(AT_FDCWD, link, AT_FDCWD, "t", AT_SYMLINK_FOLLOW) == 0, "linkat");
    CHECK(fstat(fd, &st) == 0 && st.st_nlink == 1, "O_TMPFILE, linked: %d links", (int)st.st_nlink);
    CHECK(stat("t", &named) == 0 && named.st_ino == st.st_ino && named.st_nlink == 1 && named.st_size == 1, "its name");
    CHECK(unlink("t") == 0, "unlink");
    unnamed(fd, "O_TMPFILE, linked and unlinked");
    CHECK(linkat(AT_FDCWD, link, AT_FDCWD, "t", AT_SYMLINK_FOLLOW) == -1 && errno == ENOENT, "a second linkat");
    close(fd);
    /* One with a name left can have more. */
    fd = open("t", O_CREAT | O_RDWR, 0600);
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    CHECK(rename("t", "a") == 0 && link_(link, "b") == 0 && unlink("a") == 0 && link_(link, "a") == 0, "linkat of an open file");
    CHECK(fstat(fd, &st) == 0 && st.st_nlink == 2 && unlink("b") == 0 && fstat(fd, &st) == 0 && st.st_nlink == 1, "%d links", (int)st.st_nlink);
    CHECK(unlink("a") == 0 && link_(link, "a") == -1 && errno == ENOENT, "linkat of an unlinked file");
    unnamed(fd, "unlinked");
    close(fd);
    /* One that is never to have a name. */
    fd = open(".", O_TMPFILE | O_EXCL | O_RDWR, 0600);
    unnamed(fd, "O_TMPFILE|O_EXCL");
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    CHECK(linkat(AT_FDCWD, link, AT_FDCWD, "t", AT_SYMLINK_FOLLOW) == -1 && errno == ENOENT, "linkat of an O_EXCL one");
    close(fd);
}

/* ---- stores ---- */

static void stores(void) {
    static char b[LEN];
    int fd = make("a", 'x', LEN), other = open("a", O_RDONLY), out = make("b", '-', 1);
    char *p = mmap(NULL, LEN, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(p != MAP_FAILED, "mmap");
    /* Every reader, with the store still only in the mapping. */
#define SEEN(what, c) CHECK(b[PAGE] == (c) && b[0] == 'x', "%s: '%c' not '%c'", what, b[PAGE], c)
    p[PAGE] = '1';
    CHECK(pread(other, b, LEN, 0) == LEN, "pread"); SEEN("pread of another open", '1');
    p[PAGE] = '2';
    CHECK(read(other, b, LEN) == LEN, "read"); SEEN("read", '2');
    p[PAGE] = '3';
    off_t from = 0;
    CHECK(lseek(out, 0, SEEK_SET) == 0 && sendfile(out, other, &from, LEN) == LEN, "sendfile");
    CHECK(pread(out, b, LEN, 0) == LEN, "pread"); SEEN("sendfile", '3');
    p[PAGE] = '4';
    from = 0;
    off_t to = 0;
    ssize_t n = copy_file_range(other, &from, out, &to, LEN, 0);
    CHECK(n == LEN, "copy_file_range: %zd", n);
    CHECK(pread(out, b, LEN, 0) == LEN, "pread"); SEEN("copy_file_range", '4');
    p[PAGE] = '5';
    int s[2];
    CHECK(pipe(s) == 0, "pipe");
    from = PAGE;
    CHECK(splice(other, &from, s[1], NULL, 100, 0) == 100 && read(s[0], b, 100) == 100 && b[0] == '5', "splice: '%c'", b[0]);
    close(s[0]); close(s[1]);
    p[PAGE] = '6';
    char *q = mmap(NULL, LEN, PROT_READ, MAP_PRIVATE, other, 0);
    CHECK(q[PAGE] == '6', "another mapping");
    munmap(q, LEN);
    /* And of what is written into a mapped file. */
    CHECK(pwrite(fd, "7", 1, PAGE) == 1 && p[PAGE] == '7', "pwrite under a mapping");
    memset(b, '8', sizeof b);
    CHECK(pwrite(out, b, LEN, 0) == LEN, "pwrite");
    from = to = PAGE;
    CHECK(copy_file_range(out, &from, fd, &to, PAGE, 0) == PAGE && p[PAGE] == '8', "copy_file_range under a mapping: '%c'", p[PAGE]);
    CHECK(lseek(fd, PAGE, SEEK_SET) == PAGE && pwrite(out, "9", 1, 0) == 1, "lseek");
    from = 0;
    CHECK(sendfile(fd, out, &from, 10) == 10 && p[PAGE] == '9', "sendfile under a mapping: '%c'", p[PAGE]);
    /* Stored, synced by each call, and there still. */
    for (int i = 0; i < 5; i++) {
        char c = 'A' + i;
        p[2 * PAGE] = c;
        int r = i == 0 ? fsync(fd) : i == 1 ? fdatasync(other) : i == 2 ? syncfs(other)
              : i == 3 ? sync_file_range(fd, 0, 0, SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER) : (sync(), 0);
        CHECK(r == 0, "sync call %d", i);
        CHECK(pread(other, b, 1, 2 * PAGE) == 1 && b[0] == c && p[2 * PAGE] == c, "sync call %d: '%c'", i, b[0]);
    }
    /* Stores are changes of the file: its time moves, a look at it doesn't. */
    struct stat st, now;
    struct timespec old[2] = {{1000000000, 0}, {1000000000, 0}};
    msync(p, LEN, MS_SYNC);
    CHECK(futimens(fd, old) == 0 && fsync(fd) == 0 && fstat(fd, &st) == 0 && st.st_mtime == 1000000000,
          "fsync of nothing stored moved the time to %ld", (long)st.st_mtime);
    p[0] = 'T';
    CHECK(fsync(fd) == 0 && fstat(fd, &st) == 0 && st.st_mtime > 1000000000, "a store and fsync left the time");
    munmap(p, LEN);
    /* Into a hole: there is data where it was stored. */
    int hole = open("h", O_CREAT | O_RDWR | O_TRUNC, 0644);
    CHECK(ftruncate(hole, 64 * PAGE) == 0, "ftruncate");
    p = mmap(NULL, 64 * PAGE, PROT_READ | PROT_WRITE, MAP_SHARED, hole, 0);
    p[32 * PAGE] = 'H';
    off_t at = lseek(hole, 0, SEEK_DATA);
    CHECK(at >= 0 && at <= 32 * PAGE, "SEEK_DATA over a store into a hole: %ld", (long)at);
    CHECK(fsync(hole) == 0 && fstat(hole, &now) == 0 && now.st_size == 64 * PAGE && now.st_blocks > 0, "blocks: %ld", (long)now.st_blocks);
    munmap(p, 64 * PAGE);
    /* A truncated file has no more of what was stored past its end. */
    p = mmap(NULL, LEN, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    p[PAGE] = 'Z'; p[1] = 'Q';
    CHECK(ftruncate(fd, 1) == 0 && fsync(fd) == 0 && ftruncate(fd, LEN) == 0, "ftruncate");
    CHECK(pread(other, b, LEN, 0) == LEN && b[0] == 'T' && b[1] == 0 && b[PAGE] == 0 && p[PAGE] == 0, "stores past the end came back");
    munmap(p, LEN);
    /* The arguments. */
    CHECK(pipe(s) == 0, "pipe");
    CHECK(sync_file_range(fd, 0, 0, 8) == -1 && errno == EINVAL, "sync_file_range: unknown flags");
    CHECK(sync_file_range(fd, -1, 0, 0) == -1 && errno == EINVAL, "sync_file_range: negative offset");
    CHECK(sync_file_range(fd, 0, -1, 0) == -1 && errno == EINVAL, "sync_file_range: negative length");
    CHECK(sync_file_range(s[0], 0, 0, 0) == -1 && errno == ESPIPE, "sync_file_range: a pipe");
    CHECK(fsync(s[0]) == -1 && errno == EINVAL, "fsync: a pipe");
    CHECK(syncfs(-1) == -1 && errno == EBADF && fsync(-1) == -1 && errno == EBADF, "no descriptor");
    close(s[0]); close(s[1]);
    close(fd); close(other); close(out); close(hole);
    unlink("a"); unlink("b"); unlink("h");
}

/* ---- times ---- */

static int moved(int fd, struct stat *was) {
    struct stat st;
    CHECK(fstat(fd, &st) == 0, "fstat");
    int m = memcmp(&st.st_mtim, &was->st_mtim, sizeof st.st_mtim) != 0, c = memcmp(&st.st_ctim, &was->st_ctim, sizeof st.st_ctim) != 0;
    *was = st;
    usleep(12000); /* (past a tick, the clock of file times) */
    return m && c ? 1 : m || c ? -1 : 0;
}

/* A store through a mapping is a change of the file, at the latest once it's
 * synced or unmapped (each to a page not touched before: a tmpfs notices the
 * first). */
static void times_of(int fd, const char *what) {
    struct stat st;
    struct timespec old[2] = {{1000000000, 0}, {1000000000, 0}};
    volatile char c;
    CHECK(ftruncate(fd, 8 * PAGE) == 0 && pwrite(fd, "x", 1, 0) == 1, "ftruncate");
    moved(fd, &st);
    char *p = mmap(NULL, 8 * PAGE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(p != MAP_FAILED, "mmap");
    c = p[0];
    CHECK(msync(p, 8 * PAGE, MS_SYNC) == 0 && fsync(fd) == 0 && moved(fd, &st) == 0, "%s: mapped and read", what);
    p[PAGE] = 1;
    CHECK(msync(p, 8 * PAGE, MS_SYNC) == 0 && moved(fd, &st) == 1, "%s: a store and msync", what);
    CHECK(msync(p, 8 * PAGE, MS_SYNC) == 0 && moved(fd, &st) == 0, "%s: msync alone", what);
    CHECK(futimens(fd, old) == 0, "futimens");
    moved(fd, &st);
    p[2 * PAGE] = 1;
    CHECK(fsync(fd) == 0 && moved(fd, &st) == 1 && st.st_mtime > 1000000000, "%s: a store and fsync", what);
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        p[3 * PAGE] = 1;
        _exit(msync(p, 8 * PAGE, MS_SYNC) != 0);
    }
    CHECK(child(pid) && moved(fd, &st) == 1, "%s: a child's store", what);
    CHECK(futimens(fd, old) == 0, "futimens");
    moved(fd, &st);
    int s[2];
    CHECK(pipe(s) == 0 && write(s[1], "contents", 8) == 8, "pipe");
    CHECK(read(s[0], p + 4 * PAGE, 8) == 8 && fsync(fd) == 0 && moved(fd, &st) == 1, "%s: a read into the mapping", what);
    close(s[0]); close(s[1]);
    CHECK(futimens(fd, old) == 0, "futimens");
    moved(fd, &st);
    p[5 * PAGE] = 1;
    CHECK(munmap(p, 8 * PAGE) == 0 && moved(fd, &st) == 1, "%s: a store and munmap", what);
    /* Writable only later; and a private mapping's stores aren't the file's. */
    p = mmap(NULL, 8 * PAGE, PROT_READ, MAP_SHARED, fd, 0);
    c = p[6 * PAGE];
    CHECK(mprotect(p, 8 * PAGE, PROT_READ | PROT_WRITE) == 0 && fsync(fd) == 0 && moved(fd, &st) == 0, "%s: mprotect", what);
    p[7 * PAGE] = 1;
    CHECK(munmap(p, 8 * PAGE) == 0 && moved(fd, &st) == 1, "%s: a store after mprotect", what);
    p = mmap(NULL, 8 * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    p[PAGE] = 2;
    CHECK(munmap(p, 8 * PAGE) == 0 && fsync(fd) == 0 && moved(fd, &st) == 0, "%s: a private store", what);
    (void)c;
}

static void times(void) {
    int fd = make("a", 'x', 1), m = memfd_create("same_file", 0);
    times_of(fd, "a file");
    times_of(m, "a memfd");
    close(m);
    close(fd);
    unlink("a");
}

/* ---- locks ---- */

enum { FLOCK, POSIX, OFD, KINDS };
static const char *const kinds[] = {"flock", "POSIX", "OFD"};

/* Take (or drop) a lock on all of the file: 0, or the errno. */
static int lock(int fd, int kind, int type) {
    int r;
    if (kind == FLOCK) {
        r = flock(fd, (type == F_WRLCK ? LOCK_EX : type == F_RDLCK ? LOCK_SH : LOCK_UN) | LOCK_NB);
    } else {
        struct flock l = {.l_type = type, .l_whence = SEEK_SET};
        r = fcntl(fd, kind == POSIX ? F_SETLK : F_OFD_SETLK, &l);
    }
    return r == 0 ? 0 : errno;
}

/* In another process: whether the lock is refused on `path`. */
static int refused(const char *path, int flags, int kind, int type) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        int fd = open(path, flags);
        if (fd < 0) _exit(100);
        _exit(lock(fd, kind, type));
    }
    int st;
    waitpid(pid, &st, 0);
    int e = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    if (e == EAGAIN || e == EACCES) return 1;
    if (e) printf("FAIL: %s: %s on %s: errno %d\n", base, kinds[kind], path, e), fails++;
    return 0;
}

/* A lock taken through `a` holds against `b`, the other way about, and is
 * gone from both when it's dropped. */
static void meet(const char *a, const char *b, const char *how) {
    for (int k = 0; k < KINDS; k++) {
        for (int turn = 0; turn < 2; turn++) {
            const char *here = turn ? b : a, *there = turn ? a : b;
            int fd = open(here, O_RDWR);
            CHECK(fd >= 0 && lock(fd, k, F_WRLCK) == 0, "%s: %s", how, kinds[k]);
            CHECK(refused(there, O_RDWR, k, F_WRLCK), "%s: two %s locks at once", how, kinds[k]);
            CHECK(lock(fd, k, F_RDLCK) == 0 && !refused(there, O_RDWR, k, F_RDLCK) && refused(there, O_RDWR, k, F_WRLCK),
                  "%s: a shared %s lock", how, kinds[k]);
            CHECK(lock(fd, k, F_UNLCK) == 0 && !refused(there, O_RDWR, k, F_WRLCK), "%s: %s dropped", how, kinds[k]);
            close(fd);
        }
    }
}

static void locks_bound(void) {
    if (unshare(CLONE_NEWNS) || mount(NULL, "/", NULL, MS_REC | MS_PRIVATE, NULL)) return;
    mkdir("m", 0755);
    mkdir("bound", 0755);
    close(make("m/a", 'x', 1));
    CHECK(mount("m", "bound", NULL, MS_BIND, NULL) == 0, "bind mount");
    meet("m/a", "bound/a", "a bind mount");
    /* Held while the mount it was taken through goes. */
    for (int k = 0; k < KINDS; k++) {
        CHECK(k == 0 || mount("m", "bound", NULL, MS_BIND, NULL) == 0, "bind mount");
        int fd = open("bound/a", O_RDWR);
        CHECK(lock(fd, k, F_WRLCK) == 0, "lock");
        CHECK(umount2("bound", MNT_DETACH) == 0, "umount");
        CHECK(refused("m/a", O_RDWR, k, F_WRLCK), "%s: the mount it was taken through gone", kinds[k]);
        CHECK(rename("m/a", "m/b") == 0, "rename");
        CHECK(refused("m/b", O_RDWR, k, F_WRLCK), "%s: renamed", kinds[k]);
        CHECK(rename("m/b", "m/a") == 0, "rename");
        close(fd);
        CHECK(!refused("m/a", O_RDWR, k, F_WRLCK), "%s: closed", kinds[k]);
    }
    unlink("m/a");
    CHECK(rmdir("m") == 0 && rmdir("bound") == 0, "rmdir");
}

/* A directory is locked as a file is (`up` a name to make in it, or NULL):
 * by the open file description, which its dups share, until that's closed. */
static void lock_dir(const char *dir, const char *up) {
    int fd = open(dir, O_RDONLY | O_DIRECTORY), dup_ = dup(fd), other = open(dir, O_RDONLY);
    CHECK(fd >= 0 && flock(fd, LOCK_EX) == 0, "flock on a directory");
    if (up) CHECK(mkdir(up, 0700) == 0, "mkdir");
    CHECK(flock(other, LOCK_EX | LOCK_NB) == -1 && errno == EWOULDBLOCK, "two flocks on a directory in one process");
    CHECK(refused(dir, O_RDONLY, FLOCK, F_WRLCK) && refused(dir, O_RDONLY, FLOCK, F_RDLCK), "two flocks on a directory");
    CHECK(flock(dup_, LOCK_SH | LOCK_NB) == 0 && !refused(dir, O_RDONLY, FLOCK, F_RDLCK), "made shared through a dup");
    CHECK(refused(dir, O_RDONLY, FLOCK, F_WRLCK), "a shared flock on a directory");
    close(fd);
    CHECK(refused(dir, O_RDONLY, FLOCK, F_WRLCK), "a dup closed");
    close(dup_);
    CHECK(!refused(dir, O_RDONLY, FLOCK, F_WRLCK), "the last descriptor closed");
    /* Waited for. */
    int go[2];
    char c;
    CHECK(flock(other, LOCK_EX | LOCK_NB) == 0 && pipe(go) == 0, "taken by the other");
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        close(other);
        int own = open(dir, O_RDONLY);
        write(go[1], "x", 1);
        _exit(flock(own, LOCK_EX) != 0);
    }
    read(go[0], &c, 1);
    usleep(20000);
    CHECK(waitpid(pid, NULL, WNOHANG) == 0, "a second flock on a directory didn't wait");
    close(other);
    CHECK(child(pid), "the waiter");
    close(go[0]); close(go[1]);
    /* Only what's open for writing takes a write lock, only what's open any. */
    fd = open(dir, O_RDONLY);
    for (int k = POSIX; k < KINDS; k++)
        CHECK(lock(fd, k, F_WRLCK) == EBADF && lock(fd, k, F_RDLCK) == 0 && lock(fd, k, F_UNLCK) == 0, "%s locks on a directory", kinds[k]);
    close(fd);
    fd = open(dir, O_PATH);
    for (int k = 0; k < KINDS; k++)
        CHECK(lock(fd, k, F_RDLCK) == EBADF, "%s through O_PATH", kinds[k]);
    close(fd);
}

static void locks(void) {
    close(make("a", 'x', 1));
    int path = open("a", O_PATH);
    CHECK(lock(path, FLOCK, F_RDLCK) == EBADF, "flock through O_PATH");
    close(path);
    CHECK(mkdir("d", 0700) == 0, "mkdir");
    lock_dir("d", NULL);
    rmdir("d");
    CHECK(link("a", "b") == 0, "link");
    meet("a", "b", "a hard link");
    unlink("a"); unlink("b");
    apart(locks_bound, "locks through a bind mount");
}

/* A lock on a file of an overlay's lower layer goes on holding once a write
 * has copied it up, and so for the directory `name`d. `name`s are used up:
 * one copy-up each. */
static void lower(const char *name) {
    char dir[256], up[256], fifo[256], c = 0;
    struct stat st, open_;
    base = name;
    /* A FIFO open before is the one opened after. */
    snprintf(fifo, sizeof fifo, "%sp", name);
    int r = open(fifo, O_RDONLY | O_NONBLOCK);
    CHECK(r >= 0 && chmod(fifo, 0640) == 0, "chmod of a FIFO");
    CHECK(stat(fifo, &st) == 0 && S_ISFIFO(st.st_mode) && (st.st_mode & 0777) == 0640, "a FIFO became %o", st.st_mode);
    CHECK(fstat(r, &open_) == 0 && open_.st_ino == st.st_ino && open_.st_dev == st.st_dev, "an open FIFO's inode");
    int w = open(fifo, O_WRONLY | O_NONBLOCK);
    CHECK(w >= 0 && write(w, "x", 1) == 1 && read(r, &c, 1) == 1 && c == 'x', "a FIFO open before its copy-up");
    close(r); close(w);
    snprintf(dir, sizeof dir, "%sd", name);
    snprintf(up, sizeof up, "%sd/up", name);
    lock_dir(dir, up);
    for (int k = 0; k < KINDS; k++) {
        char path[256];
        snprintf(path, sizeof path, "%s%d", name, k);
        int fd = open(path, O_RDONLY);
        CHECK(fd >= 0 && lock(fd, k, F_RDLCK) == 0, "%s before the copy-up", kinds[k]);
        int up = open(path, O_RDWR);
        CHECK(up >= 0 && pwrite(up, "u", 1, 0) == 1, "copy up");
        /* (Closing any descriptor of it drops a process's POSIX locks.) */
        CHECK(refused(path, O_RDWR, k, F_WRLCK), "%s: lost in the copy-up", kinds[k]);
        CHECK(!refused(path, O_RDWR, k, F_RDLCK), "%s: shared after the copy-up", kinds[k]);
        CHECK(lock(fd, k, F_UNLCK) == 0 && !refused(path, O_RDWR, k, F_WRLCK), "%s: dropped after the copy-up", kinds[k]);
        close(up); close(fd);
    }
}

/* ---- sockets ---- */

static int named(int type, const char *path, int listen_) {
    struct sockaddr_un a = {.sun_family = AF_UNIX};
    int s = socket(AF_UNIX, type, 0);
    strcpy(a.sun_path, path);
    CHECK(bind(s, (struct sockaddr *)&a, sizeof a) == 0, "bind %s", path);
    if (listen_) CHECK(listen(s, 8) == 0, "listen");
    return s;
}

/* Reach a socket by `path`: 0 if it's `s` (NULL for none), else the errno. */
static int reach(int type, const char *path, int s) {
    struct sockaddr_un a = {.sun_family = AF_UNIX};
    char c = 0;
    int e = 0, got = -1, me = socket(AF_UNIX, type, 0);
    strcpy(a.sun_path, path);
    if (type == SOCK_DGRAM) {
        if (sendto(me, "d", 1, 0, (struct sockaddr *)&a, sizeof a) != 1) e = errno;
        else if (recv(s, &c, 1, MSG_DONTWAIT) != 1 || c != 'd') e = -1;
    } else {
        if (connect(me, (struct sockaddr *)&a, sizeof a)) e = errno;
        else if ((got = accept4(s, NULL, NULL, SOCK_NONBLOCK)) < 0) e = -1;
        close(got);
    }
    close(me);
    return e;
}

static void sockets_bound(void) {
    if (unshare(CLONE_NEWNS) || mount(NULL, "/", NULL, MS_REC | MS_PRIVATE, NULL)) return;
    mkdir("m", 0755);
    mkdir("bound", 0755);
    CHECK(mount("m", "bound", NULL, MS_BIND, NULL) == 0, "bind mount");
    for (int i = 0; i < 2; i++) {
        int type = i ? SOCK_DGRAM : SOCK_STREAM, s = named(type, "m/s", !i);
        CHECK(link("m/s", "m/t") == 0 && unlink("m/s") == 0, "link");
        CHECK(reach(type, "bound/t", s) == 0, "a link through a bind mount");
        close(s);
        unlink("m/t");
    }
    CHECK(umount("bound") == 0 && rmdir("m") == 0 && rmdir("bound") == 0, "rmdir");
}

/* A socket is its file, by whichever name (af_unix.c, unix_find_bsd). */
static void sockets(void) {
    for (int i = 0; i < 2; i++) {
        int type = i ? SOCK_DGRAM : SOCK_STREAM, s = named(type, "s", !i);
        CHECK(reach(type, "s", s) == 0, "by its name");
        CHECK(link("s", "t") == 0 && reach(type, "t", s) == 0, "by a hard link");
        CHECK(rename("s", "u") == 0 && reach(type, "u", s) == 0 && reach(type, "s", s) == ENOENT, "renamed");
        /* Another by the first name: each its own. */
        int s2 = named(type, "s", !i);
        CHECK(reach(type, "s", s2) == 0 && reach(type, "t", s) == 0 && reach(type, "u", s) == 0, "two sockets, three names");
        CHECK(rename("u", "s") == 0 && reach(type, "s", s) == 0, "renamed over the other");
        close(s2);
        close(s);
        CHECK(reach(type, "s", -1) == ECONNREFUSED && reach(type, "t", -1) == ECONNREFUSED, "closed");
        CHECK(unlink("s") == 0 && unlink("t") == 0, "unlink");
        /* Bound again where the open socket of a removed name was. */
        s = named(type, "s", !i);
        CHECK(unlink("s") == 0, "unlink");
        s2 = named(type, "s", !i);
        CHECK(reach(type, "s", s2) == 0, "the name of a socket that is still open, taken again");
        close(s2); close(s);
        CHECK(unlink("s") == 0, "unlink");
    }
    apart(sockets_bound, "sockets through a bind mount");
}

/* ---- places ---- */

/* getcwd is this directory of the test's, `top`/`rel`. */
static char top[PATH_MAX];
static int in(const char *rel) {
    char now[PATH_MAX], want[2 * PATH_MAX], link[PATH_MAX];
    snprintf(want, sizeof want, "%s%s%s", top, *rel ? "/" : "", rel);
    if (!getcwd(now, sizeof now)) { printf("getcwd: errno %d\n", errno); return 0; }
    ssize_t n = readlink("/proc/self/cwd", link, sizeof link - 1);
    link[n < 0 ? 0 : n] = 0;
    if (strcmp(now, want) || strcmp(link, want)) { printf("in %s, %s, not %s\n", now, link, want); return 0; }
    return 1;
}

static int abs_rename(const char *a, const char *b) {
    char x[2 * PATH_MAX], y[2 * PATH_MAX];
    snprintf(x, sizeof x, "%s/%s", top, a);
    snprintf(y, sizeof y, "%s/%s", top, b);
    return rename(x, y);
}

static int abs_call(int (*f)(const char *), const char *a) {
    char x[2 * PATH_MAX];
    snprintf(x, sizeof x, "%s/%s", top, a);
    return f(x);
}

static int touch(const char *p) {
    int fd = open(p, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd >= 0) close(fd);
    return fd < 0 ? -1 : 0;
}

/* The directory it is in has gone: `ino` it is still. */
static void nowhere(ino_t ino, const char *how) {
    char now[PATH_MAX], link[PATH_MAX];
    struct stat st;
    CHECK(getcwd(now, sizeof now) == NULL && errno == ENOENT, "%s: getcwd", how);
    CHECK(syscall(SYS_getcwd, now, sizeof now) == -1 && errno == ENOENT, "%s: getcwd", how);
    ssize_t n = readlink("/proc/self/cwd", link, sizeof link - 1);
    link[n < 0 ? 0 : n] = 0;
    CHECK(n > 10 && !strcmp(link + n - 10, " (deleted)"), "%s: /proc/self/cwd: %s", how, link);
    CHECK(stat(".", &st) == 0 && st.st_ino == ino && S_ISDIR(st.st_mode) && st.st_nlink == 0, "%s: stat .: %d links", how, (int)st.st_nlink);
    CHECK(fstatat(AT_FDCWD, "", &st, AT_EMPTY_PATH) == 0 && st.st_ino == ino, "%s: fstatat", how);
    CHECK(touch("x") == -1 && errno == ENOENT, "%s: make a file", how);
    CHECK(mkdir("x", 0700) == -1 && errno == ENOENT, "%s: make a directory", how);
    CHECK(open("x", O_RDONLY) == -1 && errno == ENOENT, "%s: open", how);
    int fd = open(".", O_RDONLY | O_DIRECTORY);
    CHECK(fd >= 0 && fstat(fd, &st) == 0 && st.st_ino == ino, "%s: open .", how);
    char path[64];
    snprintf(path, sizeof path, "/proc/self/fd/%d", fd);
    CHECK(stat(path, &st) == 0 && st.st_ino == ino, "%s: stat %s", how, path);
    snprintf(path, sizeof path, "/proc/self/fd/%d/x", fd);
    CHECK(stat(path, &st) == -1 && errno == ENOENT, "%s: stat %s", how, path);
    CHECK(fstatat(fd, "./.", &st, 0) == 0 && st.st_ino == ino, "%s: fstatat ./.", how);
    CHECK(openat(fd, "x", O_CREAT | O_RDWR, 0600) == -1 && errno == ENOENT, "%s: openat", how);
    CHECK(open(".", O_RDWR) == -1 && errno == EISDIR, "%s: write .", how);
    close(fd);
    CHECK(stat("/proc/self/cwd", &st) == 0 && st.st_ino == ino, "%s: stat /proc/self/cwd", how);
    CHECK(stat("/proc/self/cwd/.", &st) == 0 && st.st_ino == ino, "%s: stat /proc/self/cwd/.", how);
    CHECK(access(".", X_OK) == 0 && chdir("./") == 0 && chdir("/proc/self/cwd") == 0, "%s: chdir .", how);
    CHECK(mkdir(".", 0700) == -1 && errno == EEXIST, "%s: mkdir .", how);
    CHECK(unlink("x") == -1 && errno == ENOENT, "%s: unlink", how);
    CHECK(rename("x", "y") == -1 && errno == ENOENT, "%s: rename", how);
    CHECK(stat("..", &st) == 0 && st.st_ino != ino, "%s: stat ..", how);
}

static void *other_thread(void *arg) {
    (void)arg;
    return (void *)(long)(chdir("q") == 0);
}

static void place_moves(void) {
    struct stat st;
    /* Renamed: itself, a directory above it, through a symlink. */
    CHECK(mkdir("p", 0755) == 0 && mkdir("p/q", 0755) == 0 && chdir("p/q") == 0 && in("p/q"), "chdir");
    CHECK(abs_rename("p/q", "p/r") == 0 && in("p/r"), "renamed");
    CHECK(rename("../r", "../q") == 0 && in("p/q"), "renamed from inside");
    CHECK(abs_rename("p", "o") == 0 && in("o/q"), "the directory above renamed");
    CHECK(touch("x") == 0 && access("../q/x", F_OK) == 0 && unlink("x") == 0, "a file made in it");
    /* Another directory of the old name isn't it. */
    CHECK(abs_call(touch, "o/y") == 0, "touch");
    char x[2 * PATH_MAX];
    snprintf(x, sizeof x, "%s/p", top);
    CHECK(mkdir(x, 0755) == 0, "mkdir");
    CHECK(access("../y", F_OK) == 0 && in("o/q"), "another of the old name");
    CHECK(rmdir(x) == 0 && abs_call(unlink, "o/y") == 0, "rmdir");
    snprintf(x, sizeof x, "%s/l", top);
    CHECK(symlink("o", x) == 0 && chdir(x) == 0 && in("o"), "through a symlink");
    CHECK(abs_rename("o", "p") == 0 && in("p") && abs_call(unlink, "l") == 0, "through a symlink, renamed");
    /* fork copies it, threads share it. */
    fflush(stdout);
    int s[2], t[2];
    char c;
    CHECK(pipe(s) == 0 && pipe(t) == 0, "pipe");
    pid_t pid = fork();
    if (pid == 0) {
        fails = 0;
        CHECK(chdir("q") == 0 && write(s[1], "x", 1) == 1 && read(t[0], &c, 1) == 1 && in("n/q"), "a child's renamed");
        _exit(fails != 0);
    }
    CHECK(read(s[0], &c, 1) == 1 && in("p") && abs_rename("p", "n") == 0 && in("n") && write(t[1], "x", 1) == 1, "the parent's");
    CHECK(child(pid) && in("n"), "a child's");
    pthread_t th;
    void *r;
    CHECK(pthread_create(&th, NULL, other_thread, NULL) == 0 && pthread_join(th, &r) == 0 && r && in("n/q"), "a thread's");
    /* fchdir, to a directory renamed since it was opened. */
    int fd = open("..", O_RDONLY | O_DIRECTORY);
    CHECK(abs_rename("n", "p") == 0 && chdir("/") == 0 && fchdir(fd) == 0 && in("p"), "fchdir after a rename");
    CHECK(abs_rename("p", "n") == 0 && in("n"), "fchdir before a rename");
    close(fd);
    /* Exchanged. */
    snprintf(x, sizeof x, "%s/n", top);
    char y[2 * PATH_MAX];
    snprintf(y, sizeof y, "%s/e", top);
    CHECK(mkdir(y, 0755) == 0, "mkdir");
    if (syscall(SYS_renameat2, AT_FDCWD, x, AT_FDCWD, y, 2) == 0) {
        CHECK(in("e") && access("q", F_OK) == 0, "exchanged");
        CHECK(syscall(SYS_renameat2, AT_FDCWD, x, AT_FDCWD, y, 2) == 0 && in("n"), "exchanged back");
    }
    CHECK(rmdir(y) == 0, "rmdir");
    /* Removed, by itself, and another of the name made. */
    CHECK(chdir("q") == 0 && stat(".", &st) == 0, "chdir");
    CHECK(rmdir("../q") == 0, "rmdir");
    nowhere(st.st_ino, "removed");
    CHECK(abs_rename("n", "p") == 0, "rename");
    nowhere(st.st_ino, "removed, its parent renamed");
    snprintf(x, sizeof x, "%s/p/q", top);
    CHECK(mkdir(x, 0755) == 0, "mkdir");
    nowhere(st.st_ino, "removed, another made");
    fflush(stdout);
    pid = fork();
    if (pid == 0) {
        fails = 0;
        nowhere(st.st_ino, "removed, in a child");
        _exit(fails != 0);
    }
    CHECK(child(pid), "removed, in a child");
    CHECK(chdir("..") == 0 && in("p"), "out of a removed directory");
    /* Replaced by a rename onto it. */
    snprintf(y, sizeof y, "%s/r", top);
    CHECK(chdir("q") == 0 && stat(".", &st) == 0 && mkdir(y, 0755) == 0 && rename(y, x) == 0, "a rename onto it");
    nowhere(st.st_ino, "replaced");
    /* Another process's. */
    snprintf(y, sizeof y, "/proc/%d/cwd", getpid());
    ino_t ino = st.st_ino;
    fflush(stdout);
    pid = fork();
    if (pid == 0) {
        fails = 0;
        CHECK(chdir("/") == 0 && stat(y, &st) == 0 && st.st_ino == ino && chdir(y) == 0, "another's %s", y);
        nowhere(ino, "another's");
        _exit(fails != 0);
    }
    CHECK(child(pid), "another process's");
    /* And the one it was in. */
    CHECK(rmdir(x) == 0 && stat("..", &st) == 0 && st.st_nlink > 0, "a rename onto it, removed");
    ino = st.st_ino;
    snprintf(x, sizeof x, "%s/p", top);
    CHECK(rmdir(x) == 0 && stat("..", &st) == 0 && st.st_ino == ino && st.st_nlink == 0, "the one it was in removed");
    CHECK(chdir("..") == 0, "out of a removed directory into one");
    nowhere(ino, "the one it was in");
    CHECK(stat("../..", &st) == 0 && chdir("..") == 0 && in(""), "out of both");
}

/* A root directory (chroot) goes along too, as does what is mounted. */
static void place_roots(void) {
    char now[PATH_MAX], c;
    if (unshare(CLONE_NEWNS) || mount(NULL, "/", NULL, MS_REC | MS_PRIVATE, NULL)) return;
    CHECK(mkdir("p", 0755) == 0 && mkdir("p/jail", 0755) == 0 && mkdir("p/jail/sub", 0755) == 0, "mkdir");
    int s[2], t[2];
    CHECK(pipe(s) == 0 && pipe(t) == 0, "pipe");
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        fails = 0;
        CHECK(chroot("p/jail") == 0 && chdir("/sub") == 0, "chroot");
        CHECK(write(s[1], "x", 1) == 1 && read(t[0], &c, 1) == 1, "pipe");
        CHECK(getcwd(now, sizeof now) && !strcmp(now, "/sub"), "getcwd in a renamed root");
        CHECK(touch("/made") == 0 && access("../made", F_OK) == 0 && access("/sub", F_OK) == 0, "a file made in a renamed root");
        CHECK(access("/old", F_OK) == -1 && errno == ENOENT, "another directory of the root's old name");
        CHECK(chdir("/../..") == 0 && getcwd(now, sizeof now) && !strcmp(now, "/"), "out of a renamed root");
        _exit(fails != 0);
    }
    CHECK(read(s[0], &c, 1) == 1, "pipe");
    CHECK(rename("p/jail", "p/cell") == 0 && rename("p", "o") == 0, "rename");
    CHECK(mkdir("p", 0755) == 0 && mkdir("p/jail", 0755) == 0 && touch("p/jail/old") == 0, "another");
    CHECK(write(t[1], "x", 1) == 1 && child(pid), "a root renamed");
    CHECK(unlink("o/cell/made") == 0 && rmdir("o/cell/sub") == 0 && rmdir("o/cell") == 0 && rmdir("o") == 0, "clean");
    CHECK(unlink("p/jail/old") == 0 && rmdir("p/jail") == 0, "clean");
    /* In a mount whose directory is renamed; and one that is taken off. */
    mkdir("m", 0755);
    CHECK(mount("none", "p", "tmpfs", 0, NULL) == 0 && mkdir("p/in", 0755) == 0 && chdir("p/in") == 0 && in("p/in"), "a mount");
    char x[2 * PATH_MAX];
    snprintf(x, sizeof x, "%s/p", top);
    CHECK(umount2(x, MNT_DETACH) == 0, "umount");
    CHECK(touch("x") == 0 && access("x", F_OK) == 0, "in a mount taken off");
    snprintf(x, sizeof x, "%s/p/in", top);
    CHECK(access(x, F_OK) == -1, "the mount is gone");
    /* Mounted over: still in the directory below, by its name. */
    CHECK(chdir(top) == 0 && mkdir("p/o", 0755) == 0 && chdir("p/o") == 0 && touch("under") == 0, "chdir");
    CHECK(mount("none", ".", "tmpfs", 0, NULL) == 0 && in("p/o") && access("under", F_OK) == 0 && access("/proc/self/cwd/under", F_OK) == 0, "mounted over");
    snprintf(x, sizeof x, "%s/p/o", top);
    CHECK(chdir("..") == 0 && in("p") && chdir(x) == 0 && access("under", F_OK) == -1, "out of it, and into the mount");
    CHECK(chdir(top) == 0 && umount2(x, MNT_DETACH) == 0 && unlink("p/o/under") == 0 && rmdir(x) == 0, "clean");
    /* By another name of the directory. */
    CHECK(chdir(top) == 0 && mkdir("p/sub", 0755) == 0 && mount("p", "m", NULL, MS_BIND, NULL) == 0, "bind mount");
    CHECK(chdir("m/sub") == 0 && in("m/sub") && abs_rename("p/sub", "p/new") == 0 && in("m/new"), "renamed by the other mount");
    struct stat st;
    snprintf(x, sizeof x, "%s/p/new", top);
    CHECK(stat(".", &st) == 0 && rmdir(x) == 0, "removed by the other mount");
    nowhere(st.st_ino, "removed by the other mount");
    CHECK(chdir(top) == 0 && umount2("m", MNT_DETACH) == 0 && rmdir("m") == 0 && rmdir("p") == 0, "clean");
}

static void places(void) {
    place_moves();
    apart(place_roots, "places as root");
}

static const char *only;
static int wanted(const char *what) {
    return !only || !strcmp(only, what);
}

static void check_dir(const char *dir) {
    char path[256];
    base = dir;
    snprintf(path, sizeof path, "%s/same_fileXXXXXX", dir);
    if (!mkdtemp(path) || chdir(path) || !getcwd(top, sizeof top)) {
        printf("FAIL: %s: can't be written (errno %d)\n", dir, errno);
        fails++;
        return;
    }
    printf("== %s\n", path);
    if (wanted("links")) links();
    if (wanted("tmpfiles")) tmpfiles();
    if (wanted("stores")) stores();
    if (wanted("times")) times();
    if (wanted("locks")) locks();
    if (wanted("sockets")) sockets();
    if (wanted("places")) places();
    CHECK(chdir("/") == 0 && rmdir(path) == 0, "something is left in %s", path);
}

int main(int argc, char **argv) {
    setvbuf(stdout, 0, _IOLBF, 0);
    int named = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--lower") && i + 1 < argc) {
            lower(argv[++i]);
            printf("== lower\n");
        } else if (!strcmp(argv[i], "--only") && i + 1 < argc) {
            only = argv[++i];
            continue;
        } else {
            check_dir(argv[i]);
        }
        named = 1;
    }
    if (!named) {
        check_dir("/tmp");
        check_dir("/dev/shm");
        if (access("/mnt", W_OK) == 0) check_dir("/mnt");
        else printf("note: /mnt can't be written, not checked\n");
    }
    if (fails) {
        printf("%d failed\n", fails);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
