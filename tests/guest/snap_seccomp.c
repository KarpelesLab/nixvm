// Seccomp across a snapshot (tests/snapshot.rs): a child in strict mode, a
// filter on the parent and a second one stacked on a child that inherited
// it, all installed before `ready` (where the snapshot is taken) and still
// enforced after: denied calls fail with their errno, the strict child is
// killed by its first call outside the four it may make.
#define _GNU_SOURCE
#include <errno.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int deny(int nr, int err) {
    struct sock_filter f[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, nr, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | err),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog p = {4, f};
    return syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &p);
}

static void seccomp_status(const char *who) {
    char buf[4096];
    FILE *f = fopen("/proc/self/status", "r");
    if (!f)
        return;
    while (fgets(buf, sizeof buf, f))
        if (!strncmp(buf, "Seccomp", 7)) {
            buf[strcspn(buf, "\n")] = 0;
            for (char *c = buf; *c; c++)
                if (*c == '\t')
                    *c = ' ';
            printf("%s: %s\n", who, buf);
        }
    fclose(f);
}

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    int pa[2], pb[2];
    pipe(pa);
    pipe(pb);
    prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);

    pid_t strict = fork();
    if (strict == 0) {
        char c;
        prctl(PR_SET_SECCOMP, SECCOMP_MODE_STRICT);
        read(pb[0], &c, 1);
        write(1, "strict: still here\n", 19);
        syscall(SYS_getpid);
        write(1, "strict: not killed\n", 19);
        syscall(SYS_exit, 0);
    }

    if (deny(SYS_getppid, 11))
        printf("filter: %s\n", strerror(errno));
    pid_t child = fork();
    if (child == 0) {
        char c;
        deny(SYS_getuid, 22);
        read(pa[0], &c, 1);
        errno = 0;
        long r = syscall(SYS_getppid);
        int e1 = errno;
        errno = 0;
        long u = syscall(SYS_getuid);
        int e2 = errno;
        printf("child: getppid=%ld/%d getuid=%ld/%d getgid=%ld mode=%d\n", r, e1, u, e2,
               syscall(SYS_getgid), (int)prctl(PR_GET_SECCOMP));
        seccomp_status("child");
        _exit(0);
    }
    printf("ready\n");
    struct timespec t = {0, 200 * 1000 * 1000};
    nanosleep(&t, 0);

    errno = 0;
    long r = syscall(SYS_getppid);
    int e = errno;
    printf("parent: getppid=%ld/%d getuid_ok=%d mode=%d\n", r, e, syscall(SYS_getuid) == 0,
           (int)prctl(PR_GET_SECCOMP));
    seccomp_status("parent");
    int st;
    write(pa[1], "x", 1);
    waitpid(child, &st, 0);
    printf("child exit=%d\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    write(pb[1], "x", 1);
    waitpid(strict, &st, 0);
    printf("strict child: signaled=%d sig=%d\n", WIFSIGNALED(st), WIFSIGNALED(st) ? WTERMSIG(st) : 0);
    return 0;
}
