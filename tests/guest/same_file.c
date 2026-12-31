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
 * - locks: flock, POSIX and OFD locks are of the inode (fs/locks.c): they meet
 *   through hard links and bind mounts, and across an overlay's copy-up.
 *
 * Runs in each directory named on the command line, or in /tmp and /mnt (in
 * the VM a tmpfs, and the overlay over the root). `--lower FILE` names a file
 * only an overlay's lower layer has (with 0, 1 and 2 after it), and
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
#include <sys/stat.h>
#include <sys/syscall.h>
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

static void locks(void) {
    close(make("a", 'x', 1));
    CHECK(link("a", "b") == 0, "link");
    meet("a", "b", "a hard link");
    unlink("a"); unlink("b");
    apart(locks_bound, "locks through a bind mount");
}

/* A lock on a file of an overlay's lower layer goes on holding once a write
 * has copied it up. `name`s are used up: one copy-up each. */
static void lower(const char *name) {
    base = name;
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

static const char *only;
static int wanted(const char *what) {
    return !only || !strcmp(only, what);
}

static void check_dir(const char *dir) {
    char path[256];
    base = dir;
    snprintf(path, sizeof path, "%s/same_fileXXXXXX", dir);
    if (!mkdtemp(path) || chdir(path)) {
        printf("FAIL: %s: can't be written (errno %d)\n", dir, errno);
        fails++;
        return;
    }
    printf("== %s\n", path);
    if (wanted("links")) links();
    if (wanted("tmpfiles")) tmpfiles();
    if (wanted("stores")) stores();
    if (wanted("locks")) locks();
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
