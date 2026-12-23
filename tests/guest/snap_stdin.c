// A guest that waits on its stdin (tests/snapshot_cli.rs): it leaves a
// build-like tree in /tmp, a child asleep in wait4's other end, prints
// "ready", then echoes the lines it reads ("got: ...") until end of input
// ("eof", exit 0). A line "fail" makes it exit 3 at once, "abort" kill
// itself with SIGABRT, "spin" loop forever (for time limits): a failed run
// to snapshot. A line "crash" has a child of its own abort and says how it
// ended ("crashed: signal 6"): a process failure, as often as asked.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    mkdir("/tmp/build", 0755);
    FILE *f = fopen("/tmp/build/config.log", "w");
    if (!f)
        return 90;
    fprintf(f, "checking for a working compiler... no\n");
    fclose(f);
    symlink("config.log", "/tmp/build/latest");
    chdir("/tmp/build");
    pid_t child = fork();
    if (child == 0) {
        // Sleeps until the parent goes (a long nanosleep).
        sleep(1000);
        _exit(0);
    }
    printf("ready\n");
    fflush(stdout);
    char line[256];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\n")] = 0;
        if (strcmp(line, "fail") == 0) {
            printf("failing\n");
            fflush(stdout);
            kill(child, SIGKILL);
            waitpid(child, 0, 0);
            return 3;
        }
        if (strcmp(line, "abort") == 0) {
            printf("aborting\n");
            fflush(stdout);
            abort();
        }
        if (strcmp(line, "crash") == 0) {
            pid_t c = fork();
            if (c == 0)
                abort();
            int st = 0;
            waitpid(c, &st, 0);
            printf("crashed: signal %d\n", WIFSIGNALED(st) ? WTERMSIG(st) : 0);
            fflush(stdout);
            continue;
        }
        if (strcmp(line, "spin") == 0) {
            printf("spinning\n");
            fflush(stdout);
            for (volatile unsigned long i = 0;; i++)
                ;
        }
        printf("got: %s\n", line);
        fflush(stdout);
    }
    printf("eof\n");
    fflush(stdout);
    kill(child, SIGKILL);
    waitpid(child, 0, 0);
    return 0;
}
