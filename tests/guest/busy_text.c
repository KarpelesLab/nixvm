// A program that runs isn't written, and a file open for writing isn't run
// (ETXTBSY): which descriptors, mappings and processes count, and from when to
// when. And that `/proc/self/exe` leads to the program wherever it goes.
// As Linux has it from 6.13 on, and had it up to 6.10. In `$TMPDIR`, or in
// /tmp, and in /mnt; or in the directory named.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static int bad;
static void is(const char *what, long got, long want) {
    if (got == want) return;
    bad++;
    printf("FAIL %s: %ld, not %ld\n", what, got, want);
}
#define E(e) (errno = 0, (e) < 0 ? -errno : 0)

static int copy(const char *from, const char *to, int flags) {
    static char buf[1 << 16];
    int in = open(from, O_RDONLY), out = open(to, O_CREAT | O_TRUNC | flags, 0755), n;
    if (in < 0 || out < 0) { printf("FAIL copy to %s: %s\n", to, strerror(errno)); exit(1); }
    while ((n = read(in, buf, sizeof buf)) > 0)
        if (write(out, buf, n) != n) { printf("FAIL write %s\n", to); exit(1); }
    close(in);
    return out;
}

// Opens at `path`, with an error as itself.
static int opens(const char *path, int flags) {
    int fd = open(path, flags, 0755);
    return fd < 0 ? -errno : close(fd);
}

// Run `path` (or descriptor `fd` if that is null): 0 if it ran.
static int run(const char *path, int fd) {
    pid_t pid = fork();
    if (!pid) {
        char *argv[] = {"x", "ran", 0}, *env[] = {0};
        syscall(SYS_execveat, path ? AT_FDCWD : fd, path ? path : "", argv, env, path ? 0 : AT_EMPTY_PATH);
        _exit(errno);
    }
    int st;
    waitpid(pid, &st, 0);
    return WEXITSTATUS(st) == 77 ? 0 : -WEXITSTATUS(st);
}

static void script(const char *path, const char *interp, int *keep) {
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0755);
    dprintf(fd, "#!%s ran\n", interp);
    if (keep) *keep = fd;
    else close(fd);
}

static void running(void) {
    int up[2], down[2], st;
    char c;
    close(copy("/proc/self/exe", "prog", O_WRONLY));
    link("prog", "prog2");
    pipe(up);
    pipe(down);
    pid_t pid = fork();
    if (!pid) {
        dup2(up[1], 11);
        dup2(down[0], 10);
        close(up[0]), close(up[1]), close(down[0]), close(down[1]);
        execl("./prog", "prog", "wait", (char *)0);
        _exit(1);
    }
    close(up[1]), close(down[0]);
    is("it runs", read(up[0], &c, 1), 1);
    is("open to write", opens("prog", O_WRONLY), -ETXTBSY);
    is("open to read and write", opens("prog", O_RDWR), -ETXTBSY);
    is("open to append", opens("prog", O_WRONLY | O_APPEND), -ETXTBSY);
    is("open to create", opens("prog", O_WRONLY | O_CREAT), -ETXTBSY);
    is("open to create exclusively", opens("prog", O_WRONLY | O_CREAT | O_EXCL), -EEXIST);
    is("O_TRUNC", opens("prog", O_RDONLY | O_TRUNC), -ETXTBSY);
    is("O_PATH", opens("prog", O_PATH), 0);
    is("open to read", opens("prog", O_RDONLY), 0);
    is("truncate", E(truncate("prog", 5)), -ETXTBSY);
    is("another link", opens("prog2", O_WRONLY), -ETXTBSY);
    is("chmod", E(chmod("prog", 0711)), 0);
    is("write after chmod", opens("prog", O_WRONLY), -ETXTBSY);
    is("it can be run again", run("prog", 0), 0);
    char link[64], got[4096] = "", want[4200], cwd[4096];
    sprintf(link, "/proc/%d/exe", pid);
    is("write by /proc/PID/exe", opens(link, O_WRONLY), -ETXTBSY);
    getcwd(cwd, sizeof cwd);
    is("rename", E(rename("prog", "moved")), 0);
    is("write the renamed", opens("moved", O_WRONLY), -ETXTBSY);
    readlink(link, got, sizeof got - 1);
    sprintf(want, "%s/moved", cwd);
    if (strcmp(got, want)) is(got, 0, 1);
    // What takes its name is another file.
    close(copy("/proc/self/exe", "prog", O_WRONLY));
    is("write the new one", opens("prog", O_WRONLY), 0);
    is("unlink", E(unlink("moved")), 0);
    memset(got, 0, sizeof got);
    readlink(link, got, sizeof got - 1);
    strcat(want, " (deleted)");
    if (strcmp(got, want)) is(got, 0, 1);
    is("the unlinked one is still run", run(link, 0), 0);
    is("write its last link", opens("prog2", O_WRONLY), -ETXTBSY);
    // It re-executes itself, renamed and unlinked.
    write(down[1], "x", 1);
    is("it runs again", read(up[0], &c, 1), 1);
    is("write as it runs again", opens("prog2", O_WRONLY), -ETXTBSY);
    // A zombie runs nothing.
    write(down[1], "q", 1);
    siginfo_t si;
    waitid(P_PID, pid, &si, WEXITED | WNOWAIT);
    is("write once it exited", opens("prog2", O_WRONLY), 0);
    waitpid(pid, &st, 0);
    is("exit", st, 0);
    close(up[0]), close(down[1]);
    unlink("prog2");
    unlink("prog");
}

static void written(void) {
    // Write, close, run: what every build does.
    int fd = copy("/proc/self/exe", "made", O_WRONLY);
    is("run while written", run("made", 0), -ETXTBSY);
    close(fd);
    is("run when written", run("made", 0), 0);
    fd = open("made", O_RDWR | O_CLOEXEC);
    is("run by the descriptor that writes", run(0, fd), -ETXTBSY);
    int dup1 = dup(fd);
    close(fd);
    is("run with a duplicate open", run("made", 0), -ETXTBSY);
    close(dup1);
    is("run with it closed", run("made", 0), 0);
    fd = open("made", O_RDONLY);
    is("run by a descriptor that reads", run(0, fd), 0);
    close(fd);

    // A child forked while it was open has the descriptor too.
    fd = open("made", O_WRONLY | O_CLOEXEC);
    int go[2];
    pipe(go);
    pid_t pid = fork();
    if (!pid) {
        char c;
        close(go[1]);
        read(go[0], &c, 1);
        _exit(0);
    }
    close(go[0]);
    close(fd);
    is("run with a child's descriptor open", run("made", 0), -ETXTBSY);
    close(go[1]);
    waitpid(pid, 0, 0);
    is("run once the child is gone", run("made", 0), 0);

    // So has a mapping, of either kind.
    for (int i = 0; i < 2; i++) {
        fd = open("made", O_RDWR);
        char *m = mmap(0, 4096, PROT_READ, i ? MAP_PRIVATE : MAP_SHARED, fd, 0);
        close(fd);
        is(i ? "run while mapped" : "run while mapped shared", run("made", 0), -ETXTBSY);
        munmap(m, 4096);
        is("run once unmapped", run("made", 0), 0);
    }

    // And one on its way through a socket.
    int s[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, s);
    fd = open("made", O_WRONLY);
    union { char b[CMSG_SPACE(sizeof(int))]; struct cmsghdr h; } c = {0};
    struct iovec v = {"x", 1};
    struct msghdr h = {.msg_iov = &v, .msg_iovlen = 1, .msg_control = &c, .msg_controllen = sizeof c};
    c.h.cmsg_level = SOL_SOCKET;
    c.h.cmsg_type = SCM_RIGHTS;
    c.h.cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(&c.h), &fd, sizeof fd);
    is("send", sendmsg(s[0], &h, 0), 1);
    close(fd);
    is("run while its descriptor is sent", run("made", 0), -ETXTBSY);
    close(s[0]), close(s[1]);
    is("run once it's gone", run("made", 0), 0);

    // An unnamed file, by the descriptor that made it and by another.
    fd = open(".", O_TMPFILE | O_RDWR, 0755);
    if (fd >= 0) {
        close(fd);
        fd = open(".", O_TMPFILE | O_WRONLY, 0755);
        int in = open("made", O_RDONLY), n;
        static char buf[1 << 16];
        while ((n = read(in, buf, sizeof buf)) > 0) write(fd, buf, n);
        close(in);
        char path[64];
        sprintf(path, "/proc/self/fd/%d", fd);
        int again = open(path, O_RDONLY);
        is("run an unnamed file", run(0, again), -ETXTBSY);
        close(fd);
        is("run it, written", run(0, again), 0);
        close(again);
    }

    // memfd_create's own descriptor doesn't count; one opened from it does.
    fd = syscall(SYS_memfd_create, "m", 0);
    int in = open("made", O_RDONLY), n;
    static char buf[1 << 16];
    while ((n = read(in, buf, sizeof buf)) > 0) write(fd, buf, n);
    close(in);
    is("run a memfd", run(0, fd), 0);
    char path[64];
    sprintf(path, "/proc/self/fd/%d", fd);
    is("run it by its path", run(path, 0), 0);
    symlink(path, "ln");
    is("run it by a link to that", run("ln", 0), 0);
    unlink("ln");
    int again = open(path, O_RDWR);
    is("run it opened again", run(0, fd), -ETXTBSY);
    close(again);
    is("run it closed again", run(0, fd), 0);
    close(fd);

    // A script, and what runs it.
    char me[4096], interp[4200];
    getcwd(me, sizeof me);
    sprintf(interp, "%s/made", me);
    script("script", interp, 0);
    is("run a script", run("script", 0), 0);
    script("script", interp, &fd);
    is("run a script being written", run("script", 0), -ETXTBSY);
    close(fd);
    fd = open("made", O_WRONLY);
    is("run a script of a program being written", run("script", 0), -ETXTBSY);
    close(fd);
    unlink("script");
    unlink("made");
}

// What `/proc/PID/fd` calls a file that was unlinked, and leads to.
static void unlinked(void) {
    char cwd[4096], want[4200], got[4200] = "", link[64];
    int fd = open("gone", O_CREAT | O_RDWR, 0644), st;
    write(fd, "abc", 3);
    unlink("gone");
    getcwd(cwd, sizeof cwd);
    sprintf(want, "%s/gone (deleted)", cwd);
    sprintf(link, "/proc/%d/fd/%d", getpid(), fd);
    readlink(link, got, sizeof got - 1);
    if (strcmp(got, want)) is(got, 0, 1);
    is("truncate by the link", E(truncate(link, 2)), 0);
    pid_t pid = fork();
    if (!pid) {
        close(fd);
        struct stat s;
        is("stat by the parent's link", E(stat(link, &s)), 0);
        is("its size", s.st_size, 2);
        is("open by the parent's link", opens(link, O_RDONLY), 0);
        fflush(stdout);
        _exit(bad != 0);
    }
    waitpid(pid, &st, 0);
    bad += st != 0;
    close(fd);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "ran")) return 77;
    if (argc > 1 && !strcmp(argv[1], "wait")) { // told to wait
        char c;
        write(11, "r", 1);
        if (read(10, &c, 1) == 1 && c == 'x') execl("/proc/self/exe", "prog", "wait", (char *)0);
        return c == 'q' ? 0 : 1;
    }
    setvbuf(stdout, 0, _IONBF, 0);
    is("write itself", opens("/proc/self/exe", O_WRONLY), -ETXTBSY);
    const char *in[] = {getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", "/mnt", 0};
    if (argc > 1) in[0] = argv[1], in[1] = 0;
    for (int i = 0; in[i]; i++) {
        char dir[4096];
        snprintf(dir, sizeof dir, "%s/busy_text.XXXXXX", in[i]);
        if (!mkdtemp(dir)) {
            if (i && errno == EACCES) continue; // not root's to run it
            return perror(dir), 1;
        }
        int was = bad;
        chdir(dir);
        running();
        written();
        unlinked();
        chdir("/");
        is("everything is gone", E(rmdir(dir)), 0);
        if (bad != was) printf("(in %s)\n", dir);
    }
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad != 0;
}
