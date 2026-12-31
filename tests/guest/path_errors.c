// What each path call makes of each shape of path: through symlinks, loops
// and files, with a slash or a dot after it, `/proc`'s magic links and the
// descriptors behind them. Every call is made on every shape and its error
// compared with Linux's, in the tables of path_errors.h, which this program
// wrote itself on Linux 6.18 (`print`).
//
// Wants root and a PID namespace of its own to mount a tmpfs and a `/proc`
// in: `unshare -Urmpf --mount-proc ./path_errors`, or `sudo ./path_errors`.
// `print` writes the tables, `list` a line per result.
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/inotify.h>
#include <sys/mount.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <sys/xattr.h>
#include <unistd.h>

#ifndef SYS_execveat
#ifdef __arm__
#define SYS_execveat 387
#else
#define SYS_execveat 281
#endif
#endif
#ifndef SYS_renameat2
#define SYS_renameat2 382
#endif
#ifndef SYS_faccessat2
#define SYS_faccessat2 439
#endif
#ifndef SYS_fchmodat2
#define SYS_fchmodat2 452
#endif

static int in; // the inotify descriptor
static int wfd; // the directory the calls are made in, /w

static void die(const char *what) {
    printf("FAIL %s: %s\n", what, strerror(errno));
    exit(1);
}
#define must(e) do { if ((e) < 0) die(#e); } while (0)

static void file(const char *path, mode_t mode) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0 || write(fd, "junk\n", 5) != 5) die(path);
    close(fd);
    must(chmod(path, mode));
}

static void fd_at(int n, const char *path, int flags) {
    int fd = open(path, flags);
    if (fd < 0 || dup2(fd, n) < 0) die(path);
    close(fd);
}

static void empty(int dir) {
    DIR *d = fdopendir(dir);
    if (!d) die("fdopendir");
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        if (unlinkat(dir, e->d_name, 0) == 0) continue;
        fchmodat(dir, e->d_name, 0700, 0);
        int sub = openat(dir, e->d_name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
        if (sub < 0) die(e->d_name);
        empty(sub);
        must(unlinkat(dir, e->d_name, AT_REMOVEDIR));
    }
    closedir(d);
}

// Make everything in /w anew.
static void fresh(void) {
    must(chdir("/"));
    int w = open("/w", O_RDONLY | O_DIRECTORY);
    if (w >= 0) empty(w);
    else must(mkdir("/w", 0755));
    must(chdir("/w"));
    file("f", 0755);
    must(mkdir("d", 0755));
    file("d/in", 0755);
    must(mkdir("d/e", 0755));
    must(mkfifo("p", 0644));
    must(mkdir("shut", 0700));
    file("shut/in", 0755);
    must(chmod("shut", 0));
    must(mkdir("nw", 0700));
    file("nw/in", 0755);
    must(mkdir("nw/e", 0700));
    must(chmod("nw", 0500));
    file("secret", 0);
    static const char *const links[][2] = {
        {"f", "lf"}, {"d", "ld"}, {"f/", "lfs"}, {"d/", "lds"},
        {"no", "dang"}, {"no/x", "dangd"}, {"no/", "dangs"}, {"loop", "loop"},
        {"b", "a"}, {"a", "b"}, {"/w/d", "la"}, {"ld/in", "ldin"},
        {"ld/..", "lup"}, {"shut/in", "lshut"}, {"secret", "lsec"},
        {"/proc/self", "lself"}, {"/proc/self/exe", "lexe"},
        {"/proc/self/fd/50", "lfd"}, {"/proc/self/fd/51", "lfdd"},
        {"/proc/self/fd/53", "lpipe"}, {"/proc/self/fd/52", "lfdl"},
    };
    for (unsigned i = 0; i < sizeof links / sizeof *links; i++)
        must(symlink(links[i][0], links[i][1]));
    struct sockaddr_un a = {AF_UNIX, "s"};
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    must(bind(s, (void *)&a, sizeof a));
    close(s);
    fd_at(50, "f", O_RDONLY);
    fd_at(51, "d", O_RDONLY | O_DIRECTORY);
    fd_at(52, "lf", O_PATH | O_NOFOLLOW);
    fd_at(54, "f", O_PATH);
}

static const char *const shapes[] = {
    "f", "f/", "f/.", "f/..", "f/x", "f/x/", "f/../f",
    "d", "d/", "d//", "d/.", "d/..", "d/../f", "d/in", "d/in/", "d/in/x", "d/e", "d/e/",
    "d/e/.", "d/e/..", "d/no", "d/no/", "d/no/x",
    "no", "no/", "no/.", "no/..", "no/x", "no/../f",
    "lf", "lf/", "lf/.", "lf/x", "lf/..", "ld", "ld/", "ld/.", "ld/..", "ld/../f", "ld/in",
    "ld/in/", "ld/e", "ld/e/", "ld/no", "ld/no/", "ld/no/x",
    "lfs", "lfs/x", "lds", "lds/", "lds/in", "la", "la/", "la/in", "ldin", "ldin/", "lup", "lup/f",
    "dang", "dang/", "dang/.", "dang/x", "dangd", "dangd/", "dangs", "dangs/",
    "loop", "loop/", "loop/.", "loop/..", "loop/x", "a", "a/x", "p", "p/", "p/x", "s", "s/",
    ".", "./", "..", "../", "/", "//", "/.", "/..", "./f", ".//d//in", "../w/f",
    "/proc", "/proc/", "/proc/no", "/proc/no/x",
    "/proc/self", "/proc/self/", "/proc/self/.", "/proc/self/no", "/proc/self/no/", "/proc/self/status",
    "/proc/self/status/", "/proc/self/status/x", "/proc/self/fd", "/proc/self/fd/",
    "/proc/thread-self", "/proc/thread-self/", "/proc/thread-self/no", "/proc/thread-self/exe",
    "/proc/self/exe", "/proc/self/exe/", "/proc/self/exe/x", "/proc/self/exe/..",
    "/proc/self/cwd", "/proc/self/cwd/", "/proc/self/cwd/.", "/proc/self/cwd/..", "/proc/self/cwd/f",
    "/proc/self/cwd/no", "/proc/self/cwd/ld", "/proc/self/cwd/ld/", "/proc/self/cwd/ld/in",
    "/proc/self/root", "/proc/self/root/", "/proc/self/root/w/f", "/proc/self/root/w/d/no",
    "/proc/self/fd/50", "/proc/self/fd/50/", "/proc/self/fd/50/x",
    "/proc/self/fd/51", "/proc/self/fd/51/", "/proc/self/fd/51/in", "/proc/self/fd/51/no",
    "/proc/self/fd/51/e", "/proc/self/fd/51/..", "/proc/self/fd/51/../f",
    "/proc/self/fd/52", "/proc/self/fd/52/", "/proc/self/fd/52/x",
    "/proc/self/fd/53", "/proc/self/fd/53/", "/proc/self/fd/53/x", "/proc/self/fd/54",
    "/proc/self/fd/99", "/proc/self/fd/99/", "/proc/self/fd/99/x", "/proc/self/fd/x",
    "/proc/self/ns/uts", "/proc/self/ns/uts/", "/proc/self/ns/uts/x",
    "lself", "lself/", "lself/no", "lself/cwd/f", "lexe", "lexe/", "lexe/x", "lfd", "lfd/", "lfd/x",
    "lfdd", "lfdd/", "lfdd/in", "lfdd/no", "lpipe", "lpipe/", "lfdl", "lfdl/",
    "/dev/no", "@255", "@256", "@256/x", "d/@256", "f/@256", "@4094", "@4097",
};
// Those made without the capabilities that pass permission checks.
static const char *const denied[] = {
    "f", "lf", "d/in", "d/no", "secret", "secret/", "secret/x", "lsec", "lsec/x",
    "shut", "shut/", "shut/.", "shut/..", "shut/in", "shut/in/", "shut/in/x", "shut/no", "shut/no/x",
    "shut/../f", "lshut", "lshut/", "lshut/x", "f/../shut/in", "no/../shut/in", "shut/../no/x",
    "nw", "nw/in", "nw/in/", "nw/in/x", "nw/no", "nw/no/", "nw/no/x", "nw/e", "nw/e/", "nw/.", "nw/..",
    "/proc/self", "/proc/self/exe", "/proc/self/cwd/shut/in", "/proc/self/cwd/nw/no", "/proc/self/no",
    "/proc/self/fd/50", "/proc/self/fd/51", "/proc/self/fd/51/in", "lfd", "lfdd/no",
};

static struct stat found;
static int changed; // the last call may have left /w otherwise

static int times(const char *p, int flags) {
    struct timespec t[2] = {{1000, 0}, {2000, 0}};
    return utimensat(AT_FDCWD, p, t, flags);
}
static int opened(const char *p, int flags) {
    int fd = open(p, flags | O_NONBLOCK, 0644);
    return fd < 0 ? -1 : close(fd);
}
static int watch(const char *p, unsigned mask) {
    int wd = inotify_add_watch(in, p, IN_DELETE_SELF | mask);
    return wd < 0 ? -1 : (inotify_rm_watch(in, wd), 0);
}
// The call in a child, whose status says what it gave.
static int child(int (*call)(const char *), const char *p) {
    pid_t pid = fork();
    if (pid == 0) _exit(call(p) == 0 ? 0 : errno);
    int st;
    if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st)) die("child");
    errno = WEXITSTATUS(st);
    if (errno == 77) errno = 0; // it ran this program
    return errno ? -1 : 0;
}
static int run_at(const char *p, int flags) {
    char *argv[] = {"x", "ran", 0}, *env[] = {0};
    return syscall(SYS_execveat, AT_FDCWD, p, argv, env, flags);
}
static int run(const char *p) { return run_at(p, 0); }
static int run_nofollow(const char *p) { return run_at(p, AT_SYMLINK_NOFOLLOW); }
static int sock(const char *p, int (*call)(int, const struct sockaddr *, socklen_t)) {
    struct sockaddr_un a = {AF_UNIX};
    if (strlen(p) >= sizeof a.sun_path) return errno = ENOSYS, -1;
    strcpy(a.sun_path, p);
    int s = socket(AF_UNIX, SOCK_STREAM, 0), r = call(s, (void *)&a, sizeof a), e = errno;
    close(s);
    errno = e;
    return r;
}
static int rename2(const char *a, const char *b, unsigned flags) {
    return syscall(SYS_renameat2, AT_FDCWD, a, AT_FDCWD, b, flags);
}

// (In a guest whose filesystems keep no xattrs these fail as unsupported,
// but they fail on the lookup first.)
#define ATTR "user.t"
static char buf[8192];

#define CALLS(C) \
    C(stat, stat(p, &found)) C(lstat, lstat(p, &found)) \
    C(access, access(p, R_OK)) C(access_x, access(p, X_OK)) \
    C(access_nofollow, syscall(SYS_faccessat2, AT_FDCWD, p, F_OK, AT_SYMLINK_NOFOLLOW)) \
    C(chmod, chmod(p, 0755)) \
    C(chmod_nofollow, syscall(SYS_fchmodat2, AT_FDCWD, p, 0755, AT_SYMLINK_NOFOLLOW)) \
    C(chown, chown(p, 0, 0)) C(lchown, lchown(p, 0, 0)) \
    C(utimes, times(p, 0)) C(utimes_nofollow, times(p, AT_SYMLINK_NOFOLLOW)) \
    C(truncate, truncate(p, 5)) \
    C(open, opened(p, O_RDONLY)) C(open_w, opened(p, O_WRONLY)) \
    C(open_trunc, opened(p, O_RDONLY | O_TRUNC)) \
    C(open_dir, opened(p, O_RDONLY | O_DIRECTORY)) \
    C(open_path, opened(p, O_PATH | O_NOFOLLOW)) \
    C(open_creat, (changed = 1, opened(p, O_WRONLY | O_CREAT))) \
    C(open_excl, (changed = 1, opened(p, O_WRONLY | O_CREAT | O_EXCL))) \
    C(mkdir, (changed = 1, mkdir(p, 0755))) C(rmdir, (changed = 1, rmdir(p))) \
    C(unlink, (changed = 1, unlink(p))) \
    C(mkfifo, (changed = 1, mkfifo(p, 0644))) \
    C(symlink, (changed = 1, symlink("to", p))) \
    C(link_from, (changed = 1, link(p, "new"))) \
    C(link_from_follow, (changed = 1, linkat(AT_FDCWD, p, AT_FDCWD, "new", AT_SYMLINK_FOLLOW))) \
    C(link_to, (changed = 1, link("f", p))) C(link_dir_to, (changed = 1, link("d", p))) \
    C(link_no_to, (changed = 1, link("none", p))) \
    C(rename_from, (changed = 1, rename(p, "new"))) \
    C(rename_from_onto_file, (changed = 1, rename(p, "secret"))) \
    C(rename_from_onto_dir, (changed = 1, rename(p, "d/e"))) \
    C(rename_file_to, (changed = 1, rename("secret", p))) \
    C(rename_dir_to, (changed = 1, rename("nw/e", p))) \
    C(rename_no_to, (changed = 1, rename("none", p))) \
    C(rename_noreplace, (changed = 1, rename2("secret", p, 1))) \
    C(exchange_file, (changed = 1, rename2("secret", p, 2))) \
    C(exchange_dir, (changed = 1, rename2("nw/e", p, 2))) \
    C(readlink, readlink(p, buf, sizeof buf) < 0 ? -1 : 0) \
    C(getxattr, getxattr(p, ATTR, buf, sizeof buf)) C(lgetxattr, lgetxattr(p, ATTR, buf, sizeof buf)) \
    C(setxattr, setxattr(p, ATTR, "v", 1, XATTR_REPLACE)) \
    C(lsetxattr, lsetxattr(p, ATTR, "v", 1, XATTR_REPLACE)) \
    C(listxattr, listxattr(p, buf, sizeof buf) < 0 ? -1 : 0) \
    C(llistxattr, llistxattr(p, buf, sizeof buf) < 0 ? -1 : 0) \
    C(removexattr, removexattr(p, ATTR)) C(lremovexattr, lremovexattr(p, ATTR)) \
    C(inotify, watch(p, 0)) C(inotify_nofollow, watch(p, IN_DONT_FOLLOW)) \
    C(inotify_dir, watch(p, IN_ONLYDIR)) \
    C(chdir, chdir(p)) C(chroot, child(chroot, p)) C(statfs, statfs(p, (void *)buf)) \
    C(execve, child(run, p)) C(execve_nofollow, child(run_nofollow, p)) \
    C(bind, (changed = 1, sock(p, bind))) C(connect, sock(p, connect))

enum {
#define C(name, call) CALL_##name,
    CALLS(C)
#undef C
    CALLS_N
};
static const char *const names[] = {
#define C(name, call) #name,
    CALLS(C)
#undef C
};

// Which node a stat found, as a letter of its own.
static char node(const struct stat *st) {
    static const char *const known[] = {"/", "/w", "/w/f", "/w/d", "/w/d/in", "/w/d/e", "/me", "/proc"};
    struct stat k;
    if (S_ISLNK(st->st_mode)) return 'l';
    for (int i = 0; i < 8; i++)
        if (stat(known[i], &k) == 0 && k.st_ino == st->st_ino && k.st_dev == st->st_dev) return '0' + i;
    return S_ISDIR(st->st_mode) ? 'd' : S_ISREG(st->st_mode) ? 'r' : S_ISFIFO(st->st_mode) ? 'p' : 's';
}

static char call(int c, const char *p) {
    int r = -1;
    errno = 0;
    switch (c) {
#define C(name, call) case CALL_##name: r = call; break;
        CALLS(C)
#undef C
    }
    if (r == 0) return c <= CALL_lstat ? node(&found) : '.';
    static const struct { int e; char c; } of[] = {
        {ENOENT, 'N'}, {ENOTDIR, 'T'}, {EISDIR, 'D'}, {ELOOP, 'L'}, {EACCES, 'A'}, {EPERM, 'P'},
        {EEXIST, 'E'}, {EINVAL, 'I'}, {EBUSY, 'B'}, {EXDEV, 'X'}, {EROFS, 'R'}, {ENOTEMPTY, 'Y'},
        {ENOEXEC, 'F'}, {ETXTBSY, 'W'}, {ENODATA, 'O'}, {EOPNOTSUPP, 'U'}, {ENXIO, 'C'},
        {ENAMETOOLONG, 'G'}, {ECONNREFUSED, 'S'}, {EADDRINUSE, 'V'}, {ENOSYS, '-'},
    };
    for (unsigned i = 0; i < sizeof of / sizeof *of; i++)
        if (of[i].e == errno) return of[i].c;
    return '*';
}

// CAP_DAC_OVERRIDE, CAP_DAC_READ_SEARCH and CAP_FOWNER, on or off.
static void privileged(int on) {
    struct { unsigned version; int pid; } h = {0x20080522, 0};
    struct { unsigned e, p, i; } d[2];
    must(syscall(SYS_capget, &h, d));
    d[0].e = on ? d[0].p : d[0].e & ~(1u << 1 | 1u << 2 | 1u << 3);
    must(syscall(SYS_capset, &h, d));
}

static const char *spell(const char *shape) {
    static char p[5000];
    const char *at = strchr(shape, '@');
    if (!at) return shape;
    char *rest;
    int n = strtol(at + 1, &rest, 10), k = at - shape;
    memcpy(p, shape, k);
    memset(p + k, 'n', n);
    if (n > 256)
        for (int i = 100; i < n - 1; i += 100) p[k + i] = '/';
    strcpy(p + k + n, rest);
    return p;
}

struct row { const char *shape, *got; };
#include "path_errors.h"

static int total, wrong;
static int inner; // in a user namespace

// In a user namespace, where the tables may be made, `/proc` and its links
// are nobody's; what the root who owns them gets, `got` being what this one.
static char of_owner(const char *shape, int c, int root, char got) {
    int links = !strncmp(shape, "/proc/self", 10) ? 10 : !strncmp(shape, "/proc/thread-self", 17) ? 17 : 0;
    if (!inner || got != 'P' && got != 'A') return got;
    if (links && !shape[links] && (c == CALL_lchown || c == CALL_utimes_nofollow)) return '.';
    if (!root) return got;
    if (links && (!shape[links] || !strcmp(shape + links, "/")))
        return got != 'A' ? got : c == CALL_rmdir ? 'T' : c == CALL_unlink ? 'P' : got;
    if (strcmp(shape, "/proc") && strcmp(shape, "/proc/")) return got;
    switch (c) {
    case CALL_chmod: case CALL_chmod_nofollow: case CALL_chown: case CALL_lchown:
    case CALL_utimes: case CALL_utimes_nofollow: return '.';
    case CALL_setxattr: case CALL_lsetxattr: case CALL_removexattr: case CALL_lremovexattr: return 'U';
    case CALL_connect: return 'S';
    }
    return got;
}

static void table(const char *name, const char *const *of, int n, const struct row *want, int nwant,
                  int root, const char *mode) {
    int print = !strcmp(mode, "print"), list = !strcmp(mode, "list");
    if (print) printf("static const struct row %s[] = {\n", name);
    for (int i = 0; i < n; i++) {
        const char *p = spell(of[i]);
        char got[CALLS_N + 1] = "";
        must(fchmod(53, 0600));
        for (int c = 0; c < CALLS_N; c++) {
            changed = 0;
            if (!root) privileged(0);
            got[c] = call(c, p);
            if (!root) privileged(1);
            got[c] = of_owner(of[i], c, root, got[c]);
            if (changed && got[c] == '.') fresh();
            must(fchdir(wfd = wfd < 0 ? open("/w", O_PATH) : wfd));
            if (list) printf("%s %s %s %c\n", name, names[c], of[i], got[c]);
        }
        if (print) printf("    {\"%s\", \"%s\"},\n", of[i], got);
        if (print || list) continue;
        const char *w = 0;
        for (int k = 0; k < nwant; k++)
            if (!strcmp(want[k].shape, of[i])) w = want[k].got;
        for (int c = 0; c < CALLS_N; c++) {
            total++;
            if (w && (got[c] == w[c] || got[c] == '-')) continue;
            if (wrong++ < 400)
                printf("FAIL %s %s(%s): %c, not %c\n", name, names[c], of[i], got[c], w ? w[c] : '?');
        }
    }
    if (print) printf("};\n");
}

// `/proc`'s own links, listed as such.
static void check_proc_links(void) {
    struct { const char *name; int len; } links[] = {{"self", 0}, {"thread-self", 0}};
    DIR *d = opendir("/proc");
    struct dirent *e;
    int seen = 0;
    while (d && (e = readdir(d)))
        for (int i = 0; i < 2; i++)
            if (!strcmp(e->d_name, links[i].name)) {
                seen |= 1 << i;
                if (e->d_type != DT_LNK) wrong++, printf("FAIL d_type of %s: %d\n", e->d_name, e->d_type);
            }
    closedir(d);
    if (seen != 3) wrong++, printf("FAIL /proc lists %d of its links\n", seen);
    char want[64], got[64] = "";
    sprintf(want, "%d", getpid());
    readlink("/proc/self", got, 63);
    if (strcmp(want, got)) wrong++, printf("FAIL /proc/self -> %s, not %s\n", got, want);
    sprintf(want, "%d/task/%d", getpid(), (int)syscall(SYS_gettid));
    memset(got, 0, sizeof got);
    readlink("/proc/thread-self", got, 63);
    if (strcmp(want, got)) wrong++, printf("FAIL /proc/thread-self -> %s, not %s\n", got, want);
    // Where one is reached by it, it isn't in the name.
    must(chdir("/proc/self"));
    sprintf(want, "/proc/%d", getpid());
    if (!getcwd(got, sizeof got) || strcmp(want, got)) wrong++, printf("FAIL cwd %s, not %s\n", got, want);
    must(fchdir(wfd));
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "ran")) return 77;
    const char *mode = argc > 1 ? argv[1] : "check";
    if (strcmp(argv[0], "/me")) {
        // On a tmpfs of its own, with this program and a `/proc` in it.
        char dir[4096];
        const char *tmp = getenv("TMPDIR");
        snprintf(dir, sizeof dir, "%s/path_errors.XXXXXX", tmp ? tmp : "/tmp");
        if (!mkdtemp(dir)) die(dir);
        pid_t pid = fork();
        int st;
        if (pid) {
            must(waitpid(pid, &st, 0));
            must(rmdir(dir));
            return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
        }
        must(unshare(CLONE_NEWNS));
        mount(0, "/", 0, MS_REC | MS_PRIVATE, 0);
        must(mount("t", dir, "tmpfs", 0, 0));
        int from = open("/proc/self/exe", O_RDONLY), n;
        must(from);
        must(chdir(dir));
        int to = open("me", O_WRONLY | O_CREAT, 0755);
        must(to);
        while ((n = read(from, buf, sizeof buf)) > 0) must(write(to, buf, n));
        close(from);
        close(to);
        must(mkdir("proc", 0755));
        must(mount("p", "proc", "proc", 0, 0));
        must(chroot("."));
        execl("/me", "/me", mode, (char *)0);
        die("exec /me");
    }
    umask(0);
    char map[64] = "";
    int maps = open("/proc/self/uid_map", O_RDONLY);
    must(read(maps, map, sizeof map - 1));
    close(maps);
    inner = !strstr(map, "4294967295");
    wfd = -1;
    int pipes[2];
    must(pipe(pipes));
    must(dup2(pipes[0], 53));
    in = inotify_init();
    must(in);
    setvbuf(stdout, 0, _IOFBF, 1 << 16);
    fresh();
    must(fchdir(wfd = open("/w", O_PATH)));
#define N(a) (int)(sizeof a / sizeof *a)
    table("as_root", shapes, N(shapes), as_root, N(as_root), 1, mode);
    table("without_caps", denied, N(denied), without_caps, N(without_caps), 0, mode);
    if (strcmp(mode, "check")) return 0;
    check_proc_links();
    printf("%d of %d differ\n", wrong, total);
    printf(wrong ? "FAIL\n" : "PASS\n");
    return wrong != 0;
}
