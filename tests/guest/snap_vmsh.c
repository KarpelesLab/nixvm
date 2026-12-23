// A shell small enough to be the whole root of a machine, for the snapshots
// of a `Vm` and of the browser's terminal (tests/snapshot/vm.rs,
// web/scripts/snapshot-check.mjs). It prints `$ ` and reads a line, as a
// shell does; what it understands is sh's own where sh has it:
//
//   echo TEXT              print TEXT
//   echo TEXT > PATH       write it to a file
//   cat PATH               print a file
//   sleep SECONDS          sleep (a fraction too), in the foreground
//   job PATH               a background job: a child that counts ten times
//                          a second into PATH, for as long as it lives
//   jobs                   how many background jobs are running
//   connect IP PORT        a TCP connection, kept open: `connected`, or
//                          `connect: errno N`
//   ready                  wait up to 5 s for it to be readable: `ready: 1`
//   recv                   read from it: `recv: TEXT`, `recv: eof`, or
//                          `recv: errno N`
//   exit N                 kill the jobs and exit
//
// A line it doesn't know gets `?: LINE`; the end of input ends it as `exit 0`.
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static pid_t jobs[8];
static int njobs;
static int conn = -1;

static void say(const char *s) {
    size_t n = strlen(s);
    while (n) {
        ssize_t w = write(1, s, n);
        if (w <= 0)
            return;
        s += w;
        n -= w;
    }
}

// The next line of input, without its newline; 0 at the end of input.
static int read_line(char *line, size_t cap) {
    size_t n = 0;
    for (;;) {
        char c;
        ssize_t r = read(0, &c, 1);
        if (r < 0 && errno == EINTR)
            continue;
        if (r <= 0)
            return n != 0;
        if (c == '\n')
            break;
        if (c != '\r' && n + 1 < cap)
            line[n++] = c;
    }
    line[n] = 0;
    return 1;
}

static void nap(double seconds) {
    struct timespec ts = {(time_t)seconds, (long)((seconds - (time_t)seconds) * 1e9)};
    while (nanosleep(&ts, &ts) < 0 && errno == EINTR)
        ;
}

// Count into `path`, ten times a second, until killed.
static void count_into(const char *path) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0)
        _exit(1);
    for (unsigned long n = 1;; n++) {
        char b[32];
        int len = snprintf(b, sizeof b, "%010lu\n", n);
        pwrite(fd, b, len, 0);
        nap(0.1);
    }
}

static int running(void) {
    int n = 0;
    for (int i = 0; i < njobs; i++)
        if (jobs[i] > 0 && waitpid(jobs[i], 0, WNOHANG) == 0)
            n++;
        else
            jobs[i] = 0;
    return n;
}

static void leave(int code) {
    for (int i = 0; i < njobs; i++)
        if (jobs[i] > 0) {
            kill(jobs[i], SIGKILL);
            waitpid(jobs[i], 0, 0);
        }
    _exit(code);
}

int main(void) {
    char line[512], out[600];
    signal(SIGPIPE, SIG_IGN);
    for (;;) {
        say("$ ");
        if (!read_line(line, sizeof line))
            leave(0);
        if (!strncmp(line, "echo ", 5)) {
            char *to = strstr(line + 5, " > ");
            if (to) {
                *to = 0;
                FILE *f = fopen(to + 3, "w");
                if (!f) {
                    snprintf(out, sizeof out, "%s: errno %d\n", to + 3, errno);
                    say(out);
                    continue;
                }
                fprintf(f, "%s\n", line + 5);
                fclose(f);
            } else {
                snprintf(out, sizeof out, "%s\n", line + 5);
                say(out);
            }
        } else if (!strncmp(line, "cat ", 4)) {
            int fd = open(line + 4, O_RDONLY);
            ssize_t n = fd < 0 ? -1 : read(fd, out, sizeof out - 1);
            if (n < 0) {
                snprintf(out, sizeof out, "%s: errno %d\n", line + 4, errno);
                n = strlen(out);
            }
            out[n] = 0;
            say(out);
            if (fd >= 0)
                close(fd);
        } else if (!strncmp(line, "sleep ", 6)) {
            nap(atof(line + 6));
        } else if (!strncmp(line, "job ", 4) && njobs < 8) {
            pid_t pid = fork();
            if (pid == 0)
                count_into(line + 4);
            jobs[njobs++] = pid;
        } else if (!strcmp(line, "jobs")) {
            snprintf(out, sizeof out, "jobs: %d\n", running());
            say(out);
        } else if (!strncmp(line, "connect ", 8)) {
            char ip[64];
            int port = 0;
            struct sockaddr_in a = {.sin_family = AF_INET};
            if (sscanf(line + 8, "%63s %d", ip, &port) != 2 || inet_pton(AF_INET, ip, &a.sin_addr) != 1) {
                say("connect: what?\n");
                continue;
            }
            a.sin_port = htons(port);
            if (conn >= 0)
                close(conn);
            conn = socket(AF_INET, SOCK_STREAM, 0);
            if (connect(conn, (struct sockaddr *)&a, sizeof a) < 0) {
                snprintf(out, sizeof out, "connect: errno %d\n", errno);
                say(out);
            } else {
                say("connected\n");
            }
        } else if (!strcmp(line, "ready")) {
            struct pollfd p = {.fd = conn, .events = POLLIN};
            snprintf(out, sizeof out, "ready: %d\n", poll(&p, 1, 5000));
            say(out);
        } else if (!strcmp(line, "recv")) {
            char b[256];
            ssize_t n = read(conn, b, sizeof b - 1);
            if (n < 0) {
                snprintf(out, sizeof out, "recv: errno %d\n", errno);
            } else if (n == 0) {
                snprintf(out, sizeof out, "recv: eof\n");
            } else {
                b[n] = 0;
                snprintf(out, sizeof out, "recv: %s\n", b);
            }
            say(out);
        } else if (!strncmp(line, "exit", 4)) {
            leave(atoi(line + 4));
        } else if (line[0]) {
            snprintf(out, sizeof out, "?: %s\n", line);
            say(out);
        }
    }
}
