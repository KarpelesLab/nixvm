// PID 1 and independently invoked processes for tests/attached.rs.
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char buf[16384];
    setbuf(stdout, NULL);
    if (getpid() == 1) {
        if (chdir("/tmp") || creat("from-init", 0644) < 0) return 90;
        puts("ready");
        while (fgets(buf, sizeof buf, stdin)) printf("init:%s", buf);
        return 0;
    }
    if (getppid() != 0 || argc != 2 || access("from-init", F_OK)) return 91;
    if (!strcmp(argv[1], "pipe")) {
        if (isatty(0) || isatty(1)) return 92;
        printf("%s\n", getenv("LAUNCH_ENV"));
        ssize_t n;
        while ((n = read(0, buf, sizeof buf)) > 0) {
            for (ssize_t i = 0; i < n;) {
                ssize_t w = write(1, buf + i, n - i);
                if (w <= 0) return 93;
                i += w;
            }
        }
        fprintf(stderr, "stderr\n");
        return 37;
    }
    if (!strcmp(argv[1], "tty")) {
        if (!isatty(0) || !isatty(1) || !isatty(2) || getpid() != tcgetpgrp(0)
            || getsid(0) != getpid() || open("/dev/tty", O_RDWR) < 0) return 94;
        do {
            struct winsize ws;
            if (ioctl(0, TIOCGWINSZ, &ws)) return 95;
            printf("window %d %d\n", ws.ws_col, ws.ws_row);
        } while (fgets(buf, sizeof buf, stdin));
        return 42;
    }
    if (!strcmp(argv[1], "spin")) for (;;) {}
    puts(argv[1]);
    return 0;
}
