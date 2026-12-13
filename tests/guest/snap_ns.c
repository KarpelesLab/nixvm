// Namespaces and cgroups across a snapshot (tests/snapshot.rs): a process
// in new user, mount, UTS, network, IPC, PID, cgroup and time namespaces,
// in a cgroup with a pids.max, with mounts of its own (a tmpfs, a bind
// mount of it); after the snapshot it checks each is still what it was.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/msg.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef CLONE_NEWTIME
#define CLONE_NEWTIME 0x80
#endif

static void put(const char *path, const char *text) {
    int fd = open(path, O_WRONLY);
    if (fd < 0 || write(fd, text, strlen(text)) != (ssize_t)strlen(text)) {
        printf("write %s: %s\n", path, strerror(errno));
        exit(1);
    }
    close(fd);
}

static void get(const char *path, char *buf, size_t n) {
    int fd = open(path, O_RDONLY);
    ssize_t r = fd < 0 ? -1 : read(fd, buf, n - 1);
    buf[r < 0 ? 0 : r] = 0;
    char *nl = strrchr(buf, '\n');
    if (nl && nl[1] == 0)
        *nl = 0;
    if (fd >= 0)
        close(fd);
}

static double secs(clockid_t c) {
    struct timespec t;
    clock_gettime(c, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

// The innermost process: PID 1 of its PID namespace.
static int inner(void) {
    sethostname("inner", 5);
    mkdir("/mnt", 0755);
    mkdir("/mnt/a", 0755);
    mkdir("/mnt/b", 0755);
    if (mount("none", "/mnt/a", "tmpfs", 0, 0) < 0) {
        printf("mount tmpfs: %s\n", strerror(errno));
        return 1;
    }
    int fd = open("/mnt/a/f", O_CREAT | O_WRONLY, 0644);
    write(fd, "hello", 5);
    close(fd);
    if (mount("/mnt/a", "/mnt/b", 0, MS_BIND, 0) < 0) {
        printf("bind: %s\n", strerror(errno));
        return 1;
    }
    int s = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(4242)};
    if (bind(s, (struct sockaddr *)&a, sizeof a) < 0) {
        printf("bind socket: %s\n", strerror(errno));
        return 1;
    }
    // A System V message queue of this IPC namespace, a message in it.
    struct {
        long type;
        char text[8];
    } m = {7, "queued"};
    int q = msgget(0x1234, IPC_CREAT | 0600);
    msgsnd(q, &m, sizeof m.text, 0);

    // Leave the original network namespace pinned by a descriptor and
    // an nsfs mount while /proc/self/ns/net names a different one.
    const char *pin = "/mnt/a/network";
    close(open(pin, O_CREAT | O_WRONLY, 0600));
    int saved = open("/proc/self/ns/net", O_RDONLY | O_CLOEXEC);
    struct stat original;
    if (saved < 0 || fstat(saved, &original) ||
        mount("/proc/self/ns/net", pin, NULL, MS_BIND, NULL) || unshare(CLONE_NEWNET))
        return 2;
    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 300 * 1000 * 1000};
    nanosleep(&req, 0);

    struct stat current, joined;
    int pinned = open(pin, O_RDONLY);
    if (pinned < 0 || fcntl(saved, F_GETFD) != FD_CLOEXEC ||
        stat("/proc/self/ns/net", &current) || current.st_ino == original.st_ino ||
        umount2(pin, MNT_DETACH) || setns(pinned, CLONE_NEWNET) ||
        stat("/proc/self/ns/net", &joined) || joined.st_ino != original.st_ino ||
        unshare(CLONE_NEWNET) || setns(saved, CLONE_NEWNET) ||
        stat("/proc/self/ns/net", &joined) || joined.st_ino != original.st_ino)
        return 3;
    close(saved);
    close(pinned);

    char buf[256], buf2[256];
    printf("pid=%d ppid=%d uid=%d gid=%d\n", getpid(), getppid(), getuid(), getgid());
    get("/proc/self/uid_map", buf, sizeof buf);
    printf("uid_map=[%s]\n", buf);
    gethostname(buf, sizeof buf);
    printf("hostname=%s\n", buf);
    get("/mnt/a/f", buf, sizeof buf);
    get("/mnt/b/f", buf2, sizeof buf2);
    printf("mnt=%s bind=%s\n", buf, buf2);
    get("/proc/self/cgroup", buf, sizeof buf);
    printf("cgroup=%s\n", buf);
    printf("mono-boot=%.0f\n", secs(CLOCK_MONOTONIC) - secs(CLOCK_BOOTTIME));
    socklen_t len = sizeof a;
    getsockname(s, (struct sockaddr *)&a, &len);
    printf("sock port=%d\n", ntohs(a.sin_port));
    memset(&m, 0, sizeof m);
    int q2 = msgget(0x1234, 0);
    long got = msgrcv(q2, &m, sizeof m.text, 0, IPC_NOWAIT);
    printf("msq same=%d got=%ld type=%ld text=%s\n", q2 == q, got, m.type, m.text);
    // pids.max 4: this process and its parent are 2 of them.
    int forks = 0;
    pid_t kids[8];
    for (int i = 0; i < 8; i++) {
        pid_t p = fork();
        if (p == 0) {
            pause();
            _exit(0);
        }
        if (p < 0)
            break;
        kids[forks++] = p;
    }
    printf("forks=%d (pid %d)\n", forks, forks ? kids[0] : 0);
    for (int i = 0; i < forks; i++) {
        kill(kids[i], SIGKILL);
        waitpid(kids[i], 0, 0);
    }
    fflush(stdout);
    return 0;
}

int main(void) {
    mkdir("/tmp/cg", 0755);
    if (mount("none", "/tmp/cg", "cgroup2", 0, 0) < 0) {
        printf("mount cgroup2: %s\n", strerror(errno));
        return 1;
    }
    mkdir("/tmp/cg/box", 0755);
    put("/tmp/cg/cgroup.subtree_control", "+pids +cpu +memory");
    put("/tmp/cg/box/pids.max", "4");
    put("/tmp/cg/box/cpu.max", "50000 100000");
    put("/tmp/cg/box/memory.max", "67108864");

    int go[2], back[2];
    pipe(go);
    pipe(back);
    pid_t child = fork();
    if (child == 0) {
        char c;
        read(go[0], &c, 1);
        if (unshare(CLONE_NEWUSER | CLONE_NEWNS | CLONE_NEWUTS | CLONE_NEWNET | CLONE_NEWIPC |
                    CLONE_NEWPID | CLONE_NEWCGROUP | CLONE_NEWTIME) < 0) {
            printf("unshare: %s\n", strerror(errno));
            _exit(1);
        }
        put("/proc/self/timens_offsets", "monotonic 1000 0");
        write(back[1], "u", 1);
        read(go[0], &c, 1);
        pid_t p = fork();
        if (p == 0)
            _exit(inner());
        int st;
        waitpid(p, &st, 0);
        _exit(WIFEXITED(st) ? WEXITSTATUS(st) : 100);
    }
    char buf[64];
    snprintf(buf, sizeof buf, "%d", child);
    put("/tmp/cg/box/cgroup.procs", buf);
    write(go[1], "g", 1);
    char c;
    read(back[0], &c, 1);
    snprintf(buf, sizeof buf, "/proc/%d/setgroups", child);
    put(buf, "deny");
    snprintf(buf, sizeof buf, "/proc/%d/uid_map", child);
    put(buf, "0 1000 1");
    snprintf(buf, sizeof buf, "/proc/%d/gid_map", child);
    put(buf, "0 1000 1");
    write(go[1], "g", 1);
    int st;
    waitpid(child, &st, 0);
    char pm[64];
    get("/tmp/cg/box/pids.max", pm, sizeof pm);
    get("/tmp/cg/box/cpu.max", buf, sizeof buf);
    printf("outer: child=%d status=%d pids.max=%s cpu.max=%s\n", child,
           WIFEXITED(st) ? WEXITSTATUS(st) : -1, pm, buf);
    return st != 0;
}
