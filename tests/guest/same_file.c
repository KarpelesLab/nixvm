/* One file, however it is reached: another name, another mount, another open
 * of it, a mapping of it, or the directory a process is in.
 *
 * - links: a hard link to a symlink or a FIFO is the same inode, counted
 *   (fs/libfs.c simple_link), not another one like it.
 * - tmpfiles: a file without a name has no links (O_TMPFILE, memfd_create),
 *   and one once linkat gave it a name; one that lost its last name, or was
 *   opened with O_EXCL, gets none (mm/shmem.c; fs/namei.c vfs_tmpfile, vfs_link).
 *
 * Runs in each directory named on the command line, or in /tmp and /mnt (in
 * the VM a tmpfs, and the overlay over the root). `--only links`
 * (or another of the above) runs that alone.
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
    CHECK(chdir("/") == 0 && rmdir(path) == 0, "something is left in %s", path);
}

int main(int argc, char **argv) {
    setvbuf(stdout, 0, _IOLBF, 0);
    int named = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--only") && i + 1 < argc) {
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
