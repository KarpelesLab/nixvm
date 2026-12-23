// Processes killed by a memory cgroup's out-of-memory killer
// (tests/snapshot_cli.rs), each way it picks one. Needs root and a cgroup2
// it can mount (so it runs in the sandbox, or as root on Linux). The parent
// says how each child ended, and how many kills the cgroup counted:
//
//   self: signal 9             over its cgroup's memory.max by its own
//                              allocation: killed on the page it touched
//   self: oom_kill 1
//   eater: signal 9            the same, in a cgroup with memory.oom.group:
//   sleeper: signal 9          its neighbour, asleep, is killed with it
//   lowered: signal 9          asleep under no limit, until its parent
//                              lowers the cgroup's memory.max below what it
//                              holds
//   lowered: oom_kill 1
//
// A child that outlived its kill would exit 7.
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define CG "/tmp/snap_fail_cg"
#define MB (1024UL * 1024)

static int put(const char *dir, const char *file, const char *text) {
    char path[256];
    snprintf(path, sizeof path, "%s/%s", dir, file);
    int fd = open(path, O_WRONLY);
    if (fd < 0)
        return -1;
    ssize_t n = write(fd, text, strlen(text));
    close(fd);
    return n < 0 ? -1 : 0;
}

// The `oom_kill` count of the cgroup's memory.events.
static long oom_kills(const char *dir) {
    char path[256], line[128];
    long n = -1;
    snprintf(path, sizeof path, "%s/memory.events", dir);
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    while (fgets(line, sizeof line, f))
        sscanf(line, "oom_kill %ld", &n);
    fclose(f);
    return n;
}

// Map and touch `mb` megabytes; the bytes of the first page of each say so.
static char *eat(unsigned long mb) {
    char *p = mmap(0, mb * MB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
        _exit(21);
    for (unsigned long off = 0; off < mb * MB; off += 4096)
        p[off] = 1;
    return p;
}

static void report(const char *what, pid_t child) {
    int st = 0;
    waitpid(child, &st, 0);
    if (WIFSIGNALED(st))
        printf("%s: signal %d\n", what, WTERMSIG(st));
    else
        printf("%s: exit %d\n", what, WEXITSTATUS(st));
    fflush(stdout);
}

int main(void) {
    mkdir(CG, 0755);
    if (mount("none", CG, "cgroup2", 0, 0) < 0) {
        printf("mount cgroup2: %s\n", strerror(errno));
        return 1;
    }
    if (put(CG, "cgroup.subtree_control", "+memory")) {
        printf("no memory controller: %s\n", strerror(errno));
        return 1;
    }
    mkdir(CG "/self", 0755);
    mkdir(CG "/group", 0755);
    mkdir(CG "/lowered", 0755);
    put(CG "/self", "memory.max", "8388608");
    put(CG "/self", "memory.swap.max", "0");
    put(CG "/group", "memory.max", "8388608");
    put(CG "/group", "memory.swap.max", "0");
    put(CG "/group", "memory.oom.group", "1");
    put(CG "/lowered", "memory.swap.max", "0");

    // Its own allocation.
    pid_t child = fork();
    if (child == 0) {
        if (put(CG "/self", "cgroup.procs", "0"))
            _exit(22);
        eat(64);
        _exit(7);
    }
    report("self", child);
    printf("self: oom_kill %ld\n", oom_kills(CG "/self"));

    // Another process's: the whole group goes with the one that asked.
    int ready[2];
    pipe(ready);
    pid_t sleeper = fork();
    if (sleeper == 0) {
        if (put(CG "/group", "cgroup.procs", "0"))
            _exit(22);
        eat(1);
        write(ready[1], "r", 1);
        for (;;)
            pause();
    }
    char c;
    read(ready[0], &c, 1);
    pid_t eater = fork();
    if (eater == 0) {
        if (put(CG "/group", "cgroup.procs", "0"))
            _exit(22);
        eat(64);
        _exit(7);
    }
    report("eater", eater);
    report("sleeper", sleeper);

    // Its parent's doing: the limit comes down on what it holds.
    child = fork();
    if (child == 0) {
        if (put(CG "/lowered", "cgroup.procs", "0"))
            _exit(22);
        eat(16);
        write(ready[1], "r", 1);
        for (;;)
            pause();
    }
    read(ready[0], &c, 1);
    put(CG "/lowered", "memory.max", "4194304");
    report("lowered", child);
    printf("lowered: oom_kill %ld\n", oom_kills(CG "/lowered"));
    fflush(stdout);
    return 0;
}
