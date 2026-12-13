// New processes on nixvm's Darwin personality (docs/darwin.md, round 4):
// fork, posix_spawn with file actions and attributes, waitid, process
// groups; one line per check, built with the Mac's own clang and run
// against the host's macOS root.
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

// Read all of `fd` into `buf`.
static int slurp(int fd, char *buf, int cap) {
    int n = 0, r;
    while (n < cap - 1 && (r = (int)read(fd, buf + n, cap - 1 - n)) > 0) n += r;
    buf[n] = 0;
    return n;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "child") == 0) {
        // Spawned: report what it inherited.
        printf("spawned pgrp_own=%d ppid_ok=%d fd5=%d\n", getpgrp() == getpid(),
               getppid() > 1, fcntl(5, F_GETFD) != -1);
        return 4;
    }

    // fork: the child sees 0 and its parent; the parent its child.
    int p[2];
    pipe(p);
    pid_t parent = getpid();
    pid_t pid = fork();
    if (pid == 0) {
        close(p[0]);
        char msg[64];
        int n = snprintf(msg, sizeof msg, "ppid_ok=%d pid_new=%d", getppid() == parent,
                         getpid() != parent);
        write(p[1], msg, n);
        _exit(3);
    }
    close(p[1]);
    char buf[256];
    slurp(p[0], buf, sizeof buf);
    close(p[0]);
    int st = 0;
    printf("fork %s wait=%d code=%d\n", buf, waitpid(pid, &st, 0) == pid, WEXITSTATUS(st));

    // posix_spawn: stdout into a pipe (dup2), a file opened at 5, a close.
    pipe(p);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, p[1], 1);
    posix_spawn_file_actions_addclose(&fa, p[0]);
    posix_spawn_file_actions_addopen(&fa, 5, "/dev/null", O_RDONLY, 0);
    posix_spawnattr_t at;
    posix_spawnattr_init(&at);
    posix_spawnattr_setflags(&at, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&at, 0);
    char *cargv[] = {argv[0], "child", NULL};
    int r = posix_spawn(&pid, argv[0], &fa, &at, cargv, environ);
    close(p[1]);
    slurp(p[0], buf, sizeof buf);
    close(p[0]);
    waitpid(pid, &st, 0);
    printf("spawn r=%d code=%d out=%s", r, WEXITSTATUS(st), buf);

    // posix_spawnp through PATH, its output in a pipe.
    pipe(p);
    posix_spawn_file_actions_t fb;
    posix_spawn_file_actions_init(&fb);
    posix_spawn_file_actions_adddup2(&fb, p[1], 1);
    char *eargv[] = {"echo", "via", "path", NULL};
    r = posix_spawnp(&pid, "echo", &fb, NULL, eargv, environ);
    close(p[1]);
    slurp(p[0], buf, sizeof buf);
    close(p[0]);
    waitpid(pid, &st, 0);
    printf("spawnp r=%d out=%s", r, buf);

    // A spawn that can't exec: the error, and no child left.
    pid = 0;
    r = posix_spawn(&pid, "/nonexistent/prog", NULL, NULL, cargv, environ);
    printf("spawn_enoent=%d nochild=%d\n", r == ENOENT, waitpid(-1, &st, WNOHANG) == -1);

    // CLOEXEC_DEFAULT: only what the actions name stays open.
    int keep = open("/dev/null", O_RDONLY);
    posix_spawnattr_t ac;
    posix_spawnattr_init(&ac);
    posix_spawnattr_setflags(&ac, POSIX_SPAWN_CLOEXEC_DEFAULT);
    posix_spawn_file_actions_t fc;
    posix_spawn_file_actions_init(&fc);
    posix_spawn_file_actions_addinherit_np(&fc, 1);
    posix_spawn_file_actions_addinherit_np(&fc, 2);
    char cmd[64];
    snprintf(cmd, sizeof cmd, "test -e /dev/fd/%d && echo open || echo closed", keep);
    char *sargv[] = {"/bin/sh", "-c", cmd, NULL};
    r = posix_spawn(&pid, "/bin/sh", &fc, &ac, sargv, environ);
    waitpid(pid, &st, 0);
    fflush(stdout);
    printf("cloexec_default r=%d\n", r);

    // waitid with siginfo.
    pid = fork();
    if (pid == 0) _exit(9);
    siginfo_t si;
    memset(&si, 0, sizeof si);
    r = waitid(P_PID, pid, &si, WEXITED);
    printf("waitid r=%d pid_ok=%d code=%d status=%d\n", r, si.si_pid == pid,
           si.si_code == CLD_EXITED, si.si_status);

    // A process group of its own, signalled as a group.
    pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        pause();
        _exit(0);
    }
    setpgid(pid, pid);
    usleep(20000);
    kill(-pid, SIGTERM);
    waitpid(pid, &st, 0);
    printf("pgrp_kill signaled=%d sig=%d getpgid_ok=%d\n", WIFSIGNALED(st), WTERMSIG(st),
           getpgid(0) == getpgrp());

    printf("done\n");
    return 0;
}
