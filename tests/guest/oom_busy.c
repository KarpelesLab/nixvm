// A process that passes its memory cgroup's `memory.max` is killed (SIGKILL),
// whatever tasks on other CPUs do meanwhile: with several CPUs, one that
// finished a system call right then took note of the refused page in its stead,
// and the process died of a segmentation fault instead.
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#define CG "/tmp/oom_busy_cg"
#define ROUNDS 30

static int put(const char *path, const char *text) {
    int fd = open(path, O_WRONLY);
    if (fd < 0)
        return -1;
    ssize_t n = write(fd, text, strlen(text));
    close(fd);
    return n < 0 ? -1 : 0;
}

int main(void) {
    mkdir("/tmp", 01777);
    mkdir(CG, 0755);
    if (mount("none", CG, "cgroup2", 0, 0) || put(CG "/cgroup.subtree_control", "+memory") ||
        mkdir(CG "/a", 0755) || put(CG "/a/memory.max", "2097152")) {
        printf("FAIL set up: %s\n", strerror(errno));
        return 1;
    }
    put(CG "/a/memory.swap.max", "0"); // (Not there without swap.)
    pid_t busy[2];
    for (int i = 0; i < 2; i++) {
        busy[i] = fork();
        if (!busy[i])
            for (;;)
                syscall(SYS_getppid);
    }
    int bad = 0;
    for (int n = 0; n < ROUNDS; n++) {
        pid_t c = fork();
        if (!c) {
            if (put(CG "/a/cgroup.procs", "0"))
                _exit(2);
            char *m = mmap(0, 16 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            for (long i = 0; i < 16 << 20; i += 4096)
                m[i] = 1;
            _exit(3);
        }
        int st;
        if (waitpid(c, &st, 0) != c || !WIFSIGNALED(st) || WTERMSIG(st) != SIGKILL) {
            printf("FAIL round %d: status %#x\n", n, st);
            bad = 1;
        }
    }
    for (int i = 0; i < 2; i++) {
        kill(busy[i], SIGKILL);
        waitpid(busy[i], 0, 0);
    }
    if (bad)
        return 1;
    printf("PASS\n");
    return 0;
}
