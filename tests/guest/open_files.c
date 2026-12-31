/* What is done through a descriptor or a mapping is done to the open file,
 * whatever has become of the name it was opened by (fs/open.c, mm/filemap.c:
 * both hold the inode). glibc's `localedef --add-to-archive` makes the locale
 * archive that way: it maps a temporary file, links it to its place, unlinks
 * the temporary name, then changes its mode and fills it through the mapping.
 *
 * - Stores through a MAP_SHARED mapping reach the file when they are made
 *   before or after its name goes (link and unlink, a rename, a rename of the
 *   directory it is in), whether the mapping ends by munmap (of part of it
 *   too), another mapping over it, mremap, exec or exit, in the process that
 *   made it or a fork child, with the descriptor open or closed, readable
 *   then or not.
 * - fstat, fchmod, fchown, futimens, ftruncate, fallocate, fsync, fstatfs,
 *   the extended attribute calls, reads and writes, and a reopen through
 *   /proc/self/fd act on the file, when it was opened through a symlinked
 *   directory and removed through the real one or the other way round, and
 *   when the symlink leads elsewhere by then.
 * - A file replaced by a rename goes on being what its descriptors and
 *   mappings write; a rename that fails replaces nothing.
 * - The same through a bind mount, and under a new mount, and in another
 *   mount namespace (as root).
 *
 * Runs in each directory named on the command line, or in /tmp and /mnt (in
 * the VM a tmpfs, and the overlay over the root). Passes on Linux as any user:
 * `./open_files /dev/shm "$HOME"`, and with the mounts:
 * `unshare -Urm ./open_files /tmp`.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <sys/xattr.h>
#include <unistd.h>

#ifndef RENAME_EXCHANGE
#define RENAME_EXCHANGE 2
#endif

#define PAGE 4096
#define LEN (4 * PAGE)

static int fails;
static const char *base;
#define CHECK(c, ...) do { errno = 0; int ok_ = (c); int e_ = errno; if (!ok_) { fails++; printf("FAIL: %s: ", base); printf(__VA_ARGS__); printf(" (line %d, errno %d)\n", __LINE__, e_); fflush(stdout); } } while (0)

static int make(const char *path, char fill) {
    char b[LEN];
    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    memset(b, fill, sizeof b);
    if (fd < 0 || write(fd, b, sizeof b) != sizeof b) {
        printf("FAIL: %s: make %s (errno %d)\n", base, path, errno);
        exit(1);
    }
    return fd;
}

static char *map(int fd) {
    char *p = mmap(NULL, LEN, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        printf("FAIL: %s: mmap (errno %d)\n", base, errno);
        exit(1);
    }
    return p;
}

/* The byte at `off` of the file `path` names, 0 if there is none. */
static char at(const char *path, off_t off) {
    char c = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    if (pread(fd, &c, 1, off) != 1) c = 0;
    close(fd);
    return c;
}

/* Each page of `path` starts with the character `want` has for it. */
static int pages(const char *path, const char *want) {
    for (int i = 0; want[i]; i++)
        if (at(path, i * PAGE) != want[i]) return 0;
    return 1;
}

static void store(char *p, char c) {
    for (int i = 0; i < 4; i++) p[i * PAGE] = c;
}

static int child(pid_t pid) {
    int st = -1;
    return waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

/* How a file loses the name it was opened by: afterwards it is at "b". */
static const char *const ways[] = {"link+unlink", "rename", "directory rename"};
static const char *lose(int way) {
    switch (way) {
    case 0: CHECK(link("a", "b") == 0 && unlink("a") == 0, "link+unlink"); return "b";
    case 1: CHECK(rename("a", "b") == 0, "rename"); return "b";
    default: CHECK(rename("d", "e") == 0, "rename a directory"); return "e/a";
    }
}

static void clean(void) {
    unlink("a"); unlink("b"); unlink("c"); unlink("d/a"); unlink("e/a");
    rmdir("d"); rmdir("e");
}

/* The table of the report: stores before or after the name goes. */
static void mappings(void) {
    static const char *const when[] = {"map write after", "map write before", "map write+msync before", "pwrite after"};
    for (int way = 0; way < 3; way++) {
        for (int w = 0; w < 4; w++) {
            clean();
            mkdir("d", 0755);
            int fd = make(way == 2 ? "d/a" : "a", 'x');
            char *p = map(fd);
            if (w == 1 || w == 2) store(p, 'Y');
            if (w == 2) CHECK(msync(p, LEN, MS_SYNC) == 0, "msync");
            const char *now = lose(way);
            if (w == 0) store(p, 'Y');
            if (w == 3)
                for (int i = 0; i < 4; i++) CHECK(pwrite(fd, "Y", 1, i * PAGE) == 1, "pwrite");
            CHECK(pages(now, "YYYY"), "%s, %s: seen while mapped", ways[way], when[w]);
            munmap(p, LEN);
            close(fd);
            CHECK(pages(now, "YYYY"), "%s, %s", ways[way], when[w]);
        }
        /* msync by itself, once the name is gone. */
        clean();
        mkdir("d", 0755);
        int fd = make(way == 2 ? "d/a" : "a", 'x');
        char *p = map(fd);
        close(fd);
        const char *now = lose(way);
        store(p, 'Z');
        CHECK(msync(p, LEN, MS_SYNC) == 0, "msync after %s", ways[way]);
        munmap(p, LEN);
        CHECK(pages(now, "ZZZZ"), "%s, closed first, map write after", ways[way]);
    }
}

/* Every way a mapping ends. */
static void endings(const char *self) {
    enum { MUNMAP, PART, OVER, SHRINK, MOVE, MOVE_ONTO, UNREADABLE, EXIT, EXEC, KILLED, CHILD, ENDINGS };
    static const char *const names[] = {"munmap", "munmap in parts", "a mapping over it", "mremap smaller",
        "mremap elsewhere", "mremap of another onto it", "munmap unreadable", "exit", "exec", "a signal", "a child's exit"};
    for (int e = 0; e < ENDINGS; e++) {
        clean();
        int fd = make("a", 'x');
        char *p = map(fd);
        close(fd);
        CHECK(rename("a", "b") == 0, "rename");
        fflush(stdout);
        if (e >= EXIT) {
            pid_t pid = fork();
            if (pid == 0) {
                store(p, 'Y');
                if (e == EXEC) execl(self, self, "--nothing", (char *)0);
                if (e == KILLED) raise(SIGKILL);
                _exit(0);
            }
            if (e == KILLED) {
                int st;
                CHECK(waitpid(pid, &st, 0) == pid && WIFSIGNALED(st), "killed");
            } else {
                CHECK(child(pid), "%s: child", names[e]);
            }
            CHECK(p[0] == 'Y' && pages("b", "YYYY"), "%s: seen by the parent", names[e]);
            munmap(p, LEN);
            CHECK(pages("b", "YYYY"), "%s", names[e]);
            continue;
        }
        store(p, 'Y');
        switch (e) {
        case MUNMAP: munmap(p, LEN); break;
        case PART:
            munmap(p + PAGE, PAGE);
            p[0] = '1'; p[2 * PAGE] = '3';
            munmap(p, PAGE);
            p[3 * PAGE] = '4';
            munmap(p + 2 * PAGE, 2 * PAGE);
            CHECK(pages("b", "1Y34"), "%s", names[e]);
            continue;
        case OVER:
            CHECK(mmap(p, LEN, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == p, "mmap");
            CHECK(p[0] == 0, "fresh");
            store(p, 'N');
            munmap(p, LEN);
            break;
        case SHRINK:
            CHECK(mremap(p, LEN, PAGE, 0) == p, "mremap");
            p[0] = '1';
            munmap(p, PAGE);
            CHECK(pages("b", "1YYY"), "%s", names[e]);
            continue;
        case MOVE: {
            char *to = mmap(NULL, 2 * LEN, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            char *q = mremap(p, LEN, LEN, MREMAP_MAYMOVE | MREMAP_FIXED, to);
            CHECK(q == to, "mremap");
            store(q, 'M');
            munmap(q, LEN);
            munmap(to + LEN, LEN);
            CHECK(pages("b", "MMMM"), "%s", names[e]);
            continue;
        }
        case MOVE_ONTO: {
            char *q = mmap(NULL, LEN, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            store(q, 'N');
            CHECK(mremap(q, LEN, LEN, MREMAP_MAYMOVE | MREMAP_FIXED, p) == p, "mremap");
            munmap(p, LEN);
            break;
        }
        case UNREADABLE:
            CHECK(mprotect(p, LEN, PROT_NONE) == 0, "mprotect");
            munmap(p, LEN);
            break;
        }
        CHECK(pages("b", "YYYY"), "%s", names[e]);
    }
    /* A mapping that grows over the rest of the renamed file. */
    clean();
    int fd = make("a", 'x');
    char *p = mmap(NULL, PAGE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    CHECK(rename("a", "b") == 0, "rename");
    fd = make("a", 'o');
    close(fd);
    p = mremap(p, PAGE, LEN, MREMAP_MAYMOVE);
    CHECK(p != MAP_FAILED, "mremap larger");
    if (p != MAP_FAILED) {
        CHECK(p[PAGE] == 'x', "mremap larger reads the file: %c", p[PAGE]);
        store(p, 'G');
        munmap(p, LEN);
        CHECK(pages("b", "GGGG"), "mremap larger");
        CHECK(pages("a", "oooo"), "mremap larger wrote another file");
    }
}

/* Every call that takes a descriptor, on a file that is at `now` (NULL: that
 * has no name left). */
static void calls(int fd, const char *how, const char *now, ino_t ino) {
    struct stat st, named;
    struct statfs fs;
    char buf[8] = {0}, link[64];
    struct timespec ts[2] = {{1000000000, 0}, {1500000000, 0}};
    CHECK(fstat(fd, &st) == 0 && st.st_ino == ino, "%s: fstat", how);
    CHECK(st.st_nlink == (now ? 1u : 0u), "%s: %d links", how, (int)st.st_nlink);
    CHECK(fchmod(fd, 0640) == 0 && fstat(fd, &st) == 0 && (st.st_mode & 07777) == 0640, "%s: fchmod", how);
    CHECK(fchown(fd, st.st_uid, st.st_gid) == 0, "%s: fchown", how);
    CHECK(ftruncate(fd, 5000) == 0 && fstat(fd, &st) == 0 && st.st_size == 5000, "%s: ftruncate", how);
    CHECK(fallocate(fd, 0, 0, 6000) == 0 || errno == EOPNOTSUPP, "%s: fallocate", how);
    CHECK(pwrite(fd, "hello", 5, 0) == 5 && pread(fd, buf, 5, 0) == 5 && !memcmp(buf, "hello", 5), "%s: pwrite, pread", how);
    CHECK(fsync(fd) == 0 && fdatasync(fd) == 0, "%s: fsync", how);
    CHECK(fstatfs(fd, &fs) == 0, "%s: fstatfs", how);
    int set = fsetxattr(fd, "user.nixvm", "v", 1, 0) == 0;
    CHECK(set || (fsetxattr(fd, "user.nixvm", "v", 1, 0) == -1 && errno == EOPNOTSUPP), "%s: fsetxattr", how);
    if (set) CHECK(fgetxattr(fd, "user.nixvm", buf, 8) == 1 && buf[0] == 'v' && fremovexattr(fd, "user.nixvm") == 0, "%s: fgetxattr", how);
    CHECK(futimens(fd, ts) == 0 && fstat(fd, &st) == 0 && st.st_mtime == 1500000000, "%s: futimens", how);
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    int again = open(link, O_RDWR);
    CHECK(again >= 0 && fstat(again, &named) == 0 && named.st_ino == ino, "%s: reopen", how);
    CHECK(pwrite(again, "J", 1, 0) == 1 && pread(fd, buf, 1, 0) == 1 && buf[0] == 'J', "%s: write reopened", how);
    close(again);
    if (now) {
        CHECK(stat(now, &named) == 0 && named.st_ino == ino && (named.st_mode & 07777) == 0640
              && named.st_mtime >= 1500000000 && at(now, 0) == 'J', "%s: at its name", how);
    }
    CHECK(fcntl(fd, F_GETFL) >= 0 && close(fd) == 0, "%s: close", how);
}

static ino_t ino_of(int fd) {
    struct stat st;
    return fstat(fd, &st) == 0 ? st.st_ino : 0;
}

/* Opened through `via`, renamed or removed through `by`: each "real" or
 * "link", which leads to it. */
static void descriptors(const char *via, const char *by) {
    char open_as[64], a[64], b[64], how[96];
    unlink("link");
    unlink("real/a"); unlink("real/b");
    mkdir("real", 0755);
    mkdir("other", 0755);
    CHECK(symlink("real", "link") == 0, "symlink");
    snprintf(open_as, sizeof open_as, "%s/a", via);
    snprintf(a, sizeof a, "%s/a", by);
    snprintf(b, sizeof b, "%s/b", by);
#define HOW(what) snprintf(how, sizeof how, "through %s, %s through %s", via, what, by)
    int fd = make(open_as, 'x');
    ino_t ino = ino_of(fd);
    HOW("link+unlink");
    CHECK(link(a, b) == 0 && unlink(a) == 0, "%s", how);
    calls(fd, how, "real/b", ino);
    unlink(b);

    fd = make(open_as, 'x');
    ino = ino_of(fd);
    HOW("unlinked");
    CHECK(unlink(a) == 0, "%s", how);
    calls(fd, how, NULL, ino);

    fd = make(open_as, 'x');
    ino = ino_of(fd);
    HOW("renamed");
    CHECK(rename(a, b) == 0, "%s", how);
    calls(fd, how, "real/b", ino);
    unlink(b);

    fd = make(open_as, 'x');
    ino = ino_of(fd);
    HOW("moved with its directory, renamed");
    CHECK(rename("real", "moved") == 0, "%s", how);
    calls(fd, how, "moved/a", ino);
    CHECK(rename("moved", "real") == 0, "rename back");

    /* The symlink leads to another file of that name by then. */
    fd = make(open_as, 'x');
    ino = ino_of(fd);
    int o = make("other/a", 'o');
    close(o);
    CHECK(unlink("link") == 0 && symlink("other", "link") == 0, "symlink");
    HOW("the symlink moved, looked at");
    calls(fd, how, "real/a", ino);
    CHECK(pages("other/a", "oooo"), "%s: another file was written", how);
    unlink("other/a");
    unlink("real/a");
    unlink("link");
    CHECK(rmdir("real") == 0 && rmdir("other") == 0, "rmdir");
}

/* A file a rename replaces is still its descriptors' and mappings'. */
static void replaced(void) {
    clean();
    int old = make("b", 'o');
    ino_t ino = ino_of(old);
    char *p = map(old);
    int fd = make("a", 'n');
    CHECK(rename("a", "b") == 0, "rename over");
    store(p, 'P');
    CHECK(pages("b", "nnnn"), "a store reached the replacement");
    CHECK(msync(p, LEN, MS_SYNC) == 0, "msync");
    CHECK(pwrite(old, "W", 1, PAGE) == 1 && p[PAGE] == 'W', "pwrite to the replaced");
    CHECK(pwrite(fd, "F", 1, PAGE) == 1, "pwrite to the replacement");
    munmap(p, LEN);
    CHECK(pages("b", "nFnn"), "the replacement was written");
    char c;
    CHECK(pread(old, &c, 1, 0) == 1 && c == 'P', "the replaced file's store");
    calls(old, "replaced", NULL, ino);
    CHECK(pages("b", "nFnn"), "the replacement was written");
    close(fd);

    /* One that is refused replaces nothing. */
    fd = open("b", O_RDWR);
    ino = ino_of(fd);
    mkdir("d", 0755);
    CHECK(rename("d", "b") == -1 && errno == ENOTDIR, "a directory over a file");
    const char *away = strncmp(base, "/tmp", 4) ? "/tmp" : "/dev/shm";
    char other[64];
    struct stat st, here;
    snprintf(other, sizeof other, "%s/open_files.%d", away, (int)getpid());
    int o = make(other, 'q');
    close(o);
    if (stat(other, &st) == 0 && stat(".", &here) == 0 && st.st_dev != here.st_dev)
        CHECK(rename(other, "b") == -1 && errno == EXDEV, "a rename across filesystems");
    CHECK(stat("b", &st) == 0 && st.st_ino == ino && fstat(fd, &st) == 0 && st.st_nlink == 1, "a refused rename took the target");
    unlink(other);
    close(fd);
    clean();

    /* RENAME_EXCHANGE swaps the names, not the files. */
    fd = make("a", 'a');
    o = make("b", 'b');
    p = map(fd);
    if (syscall(SYS_renameat2, AT_FDCWD, "a", AT_FDCWD, "b", RENAME_EXCHANGE) == 0) {
        p[0] = '1';
        CHECK(pwrite(o, "2", 1, 0) == 1, "pwrite");
        munmap(p, LEN);
        CHECK(at("b", 0) == '1' && at("a", 0) == '2', "exchanged");
    } else {
        munmap(p, LEN);
    }
    close(fd);
    close(o);
    clean();
}

/* Another name of an open file going leaves the file alone. */
static void other_names(void) {
    clean();
    int fd = make("a", 'x');
    struct stat st;
    CHECK(link("a", "b") == 0 && link("a", "c") == 0 && unlink("b") == 0, "link");
    CHECK(fstat(fd, &st) == 0 && st.st_nlink == 2, "%d links", (int)st.st_nlink);
    CHECK(unlink("a") == 0 && fstat(fd, &st) == 0 && st.st_nlink == 1, "%d links", (int)st.st_nlink);
    CHECK(stat("c", &st) == 0 && st.st_nlink == 1, "%d links by name", (int)st.st_nlink);
    CHECK(pwrite(fd, "Y", 1, 0) == 1 && at("c", 0) == 'Y', "the name left");
    CHECK(unlink("c") == 0 && fstat(fd, &st) == 0 && st.st_nlink == 0, "%d links", (int)st.st_nlink);
    CHECK(pwrite(fd, "Z", 1, 0) == 1, "pwrite with no name");
    close(fd);
}

/* A removed directory is still its descriptor's, and not a new one's. */
static void directories(void) {
    clean();
    struct stat st;
    mkdir("d", 0700);
    int dir = open("d", O_RDONLY | O_DIRECTORY);
    ino_t ino = ino_of(dir);
    CHECK(rename("d", "e") == 0 && fstat(dir, &st) == 0 && st.st_ino == ino, "fstat of a renamed directory");
    int fd = openat(dir, "a", O_CREAT | O_RDWR, 0600);
    CHECK(fd >= 0 && access("e/a", F_OK) == 0, "openat in a renamed directory");
    close(fd);
    CHECK(unlinkat(dir, "a", 0) == 0 && rmdir("e") == 0, "rmdir");
    CHECK(fstat(dir, &st) == 0 && st.st_ino == ino && S_ISDIR(st.st_mode), "fstat of a removed directory");
    mkdir("d", 0755);
    mkdir("e", 0755);
    CHECK(openat(dir, "a", O_CREAT | O_RDWR, 0600) == -1 && errno == ENOENT, "openat in a removed directory");
    CHECK(fstat(dir, &st) == 0 && st.st_ino == ino, "fstat of a removed directory, another made");
    close(dir);
    clean();
}

/* A process writes through a descriptor while another moves the file about. */
static void at_once(void) {
    clean();
    int fd = make("a", 'x');
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        for (int i = 0; i < 3000; i++) {
            int v;
            if (pwrite(fd, &i, sizeof i, 64) != sizeof i || pread(fd, &v, sizeof v, 64) != sizeof v || v != i) _exit(1);
        }
        _exit(0);
    }
    int st, n = 0;
    while (waitpid(pid, &st, WNOHANG) == 0) {
        const char *from = n % 2 ? "b" : "a", *to = n % 2 ? "a" : "b";
        CHECK(rename(from, to) == 0, "rename back and forth");
        n++;
    }
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0, "a write failed while the file was renamed");
    int last = 0;
    CHECK(pread(fd, &last, sizeof last, 64) == sizeof last && last == 2999, "the last write: %d", last);
    close(fd);
    fd = open(n % 2 ? "b" : "a", O_RDONLY);
    CHECK(pread(fd, &last, sizeof last, 64) == sizeof last && last == 2999, "the last write by name: %d", last);
    close(fd);
    clean();
}

/* A file on a filesystem only the sender's mount namespace has mounted. */
static void passed(void) {
    int s[2], fd = -1;
    char c = 0, room[CMSG_SPACE(sizeof(int))];
    struct iovec v = {&c, 1};
    struct msghdr h = {.msg_iov = &v, .msg_iovlen = 1, .msg_control = room, .msg_controllen = sizeof room};
    memset(room, 0, sizeof room);
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, s)) return;
    mkdir("n", 0755);
    int here = make("n/a", 'h');
    pid_t pid = fork();
    if (pid == 0) {
        if (unshare(CLONE_NEWNS) || mount("none", "n", "tmpfs", 0, NULL)) _exit(1);
        fd = make("n/a", 't');
        /* The one it had open is still the one under the new mount. */
        if (pwrite(here, "H", 1, 0) != 1 || !pages("n/a", "tttt")) _exit(1);
        struct cmsghdr *m = CMSG_FIRSTHDR(&h);
        m->cmsg_level = SOL_SOCKET;
        m->cmsg_type = SCM_RIGHTS;
        m->cmsg_len = CMSG_LEN(sizeof fd);
        memcpy(CMSG_DATA(m), &fd, sizeof fd);
        _exit(sendmsg(s[1], &h, 0) != 1);
    }
    CHECK(child(pid), "a descriptor sent from another mount namespace");
    close(s[1]);
    CHECK(recvmsg(s[0], &h, 0) == 1 && CMSG_FIRSTHDR(&h), "recvmsg");
    if (CMSG_FIRSTHDR(&h)) memcpy(&fd, CMSG_DATA(CMSG_FIRSTHDR(&h)), sizeof fd);
    close(s[0]);
    CHECK(pwrite(fd, "T", 1, 0) == 1 && pread(fd, &c, 1, PAGE) == 1 && c == 't', "a file of another mount namespace");
    close(fd);
    CHECK(pages("n/a", "Hhhh"), "the file of that name here");
    close(here);
    unlink("n/a");
    rmdir("n");
}

/* Through a bind mount, and with another filesystem mounted over the name. */
static void mounts(void) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid) {
        CHECK(child(pid), "mounts");
        return;
    }
    fails = 0;
    if (unshare(CLONE_NEWNS) || mount(NULL, "/", NULL, MS_REC | MS_PRIVATE, NULL)) _exit(0);
    mkdir("m", 0755);
    mkdir("m/sub", 0755);
    mkdir("bound", 0755);
    if (mount("m/sub", "bound", NULL, MS_BIND, NULL)) {
        CHECK(0, "bind mount");
        _exit(1);
    }
    static const char *const dirs[] = {"bound", "m/sub"};
    for (int i = 0; i < 2; i++) {
        char a[32], b[32];
        const char *via = dirs[i], *by = dirs[1 - i];
        snprintf(a, sizeof a, "%s/a", via);
        int fd = make(a, 'x');
        ino_t ino = ino_of(fd);
        snprintf(a, sizeof a, "%s/a", by);
        CHECK(unlink(a) == 0, "unlink by the other mount");
        calls(fd, "unlinked by another mount", NULL, ino);

        snprintf(a, sizeof a, "%s/a", via);
        fd = make(a, 'x');
        ino = ino_of(fd);
        char *p = map(fd);
        snprintf(a, sizeof a, "%s/a", by);
        snprintf(b, sizeof b, "%s/b", by);
        CHECK(rename(a, b) == 0, "rename by the other mount");
        store(p, 'Y');
        munmap(p, LEN);
        CHECK(pages(b, "YYYY"), "a store after a rename by the other mount");
        calls(fd, "renamed by another mount", b, ino);
        unlink(b);
    }
    /* Out of what the bind mount shows. */
    int fd = make("bound/a", 'x');
    ino_t ino = ino_of(fd);
    CHECK(rename("m/sub/a", "m/a") == 0, "rename out of the bound directory");
    calls(fd, "moved out of the mount", "m/a", ino);
    /* Its mount gone. */
    fd = make("bound/a", 'x');
    ino = ino_of(fd);
    CHECK(umount2("bound", MNT_DETACH) == 0, "umount");
    calls(fd, "unmounted", "m/sub/a", ino);
    unlink("m/sub/a");
    /* And covered by another. */
    fd = make("m/sub/a", 'x');
    ino = ino_of(fd);
    char *p = map(fd);
    if (mount("none", "m", "tmpfs", 0, NULL) == 0) {
        mkdir("m/sub", 0755);
        int o = make("m/sub/a", 'o');
        close(o);
        store(p, 'C');
        munmap(p, LEN);
        char c = 0;
        CHECK(pread(fd, &c, 1, PAGE) == 1 && c == 'C', "a store under a new mount");
        CHECK(ino_of(fd) == ino, "fstat under a new mount");
        CHECK(pwrite(fd, "D", 1, 0) == 1 && pages("m/sub/a", "oooo"), "the file mounted over it was written");
        umount2("m", MNT_DETACH);
        CHECK(pages("m/sub/a", "DCCC"), "the covered file");
        calls(fd, "uncovered", "m/sub/a", ino);
    } else {
        munmap(p, LEN);
        close(fd);
    }
    passed();
    unlink("m/a"); unlink("m/sub/a");
    rmdir("m/sub"); rmdir("m"); rmdir("bound");
    fflush(stdout);
    _exit(fails != 0);
}

static void check_dir(const char *dir, const char *self) {
    char path[256];
    base = dir;
    snprintf(path, sizeof path, "%s/open_filesXXXXXX", dir);
    if (!mkdtemp(path) || chdir(path)) {
        printf("FAIL: %s: can't be written (errno %d)\n", dir, errno);
        fails++;
        return;
    }
    printf("== %s\n", path);
    mappings();
    endings(self);
    descriptors("real", "real");
    descriptors("link", "link");
    descriptors("link", "real");
    descriptors("real", "link");
    replaced();
    other_names();
    directories();
    at_once();
    mounts();
    clean();
    CHECK(chdir("/") == 0 && rmdir(path) == 0, "something is left in %s", path);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--nothing")) return 0;
    setvbuf(stdout, 0, _IOLBF, 0);
    if (argc > 1) {
        for (int i = 1; i < argc; i++) check_dir(argv[i], "/proc/self/exe");
    } else {
        check_dir("/tmp", "/proc/self/exe");
        if (access("/mnt", W_OK) == 0) check_dir("/mnt", "/proc/self/exe");
        else printf("note: /mnt can't be written, not checked\n");
    }
    if (fails) {
        printf("%d failed\n", fails);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
