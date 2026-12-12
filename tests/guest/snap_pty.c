// Pseudo-terminals across a snapshot (tests/snapshot.rs): one in raw mode
// with a window size, input waiting for the slave and output waiting for the
// master; another cooked, with half a line typed. Prints "ready" once set
// up, then sleeps (the snapshot is taken then); what it prints after must be
// the same restored as not.
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

static int open_pty(int *slave) {
    int m = posix_openpt(O_RDWR | O_NOCTTY);
    grantpt(m);
    unlockpt(m);
    *slave = open(ptsname(m), O_RDWR | O_NOCTTY);
    return m;
}

int main(void) {
    int s1, s2;
    int m1 = open_pty(&s1), m2 = open_pty(&s2);
    char name1[32];
    snprintf(name1, sizeof name1, "%s", ptsname(m1));

    struct termios t;
    tcgetattr(s1, &t);
    cfmakeraw(&t);
    tcsetattr(s1, TCSANOW, &t);
    struct winsize ws = {.ws_row = 33, .ws_col = 77};
    ioctl(s1, TIOCSWINSZ, &ws);
    write(m1, "abc\r", 4);
    write(s1, "out\n", 4);
    write(m2, "par", 3);

    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 200 * 1000 * 1000};
    nanosleep(&req, 0);

    char in[16] = {0}, out[16] = {0};
    ssize_t ni = read(s1, in, sizeof in - 1);
    ssize_t no = read(m1, out, sizeof out - 1);
    struct termios now;
    tcgetattr(s1, &now);
    struct winsize w2;
    ioctl(s1, TIOCGWINSZ, &w2);
    printf("raw: in %zd '%.3s' cr %d, out %zd lf_only %d, icanon %d echo %d, %dx%d, same name %d\n",
           ni, in, in[3] == '\r', no, no == 4 && out[3] == '\n', !!(now.c_lflag & ICANON),
           !!(now.c_lflag & ECHO), w2.ws_row, w2.ws_col, strcmp(name1, ptsname(m1)) == 0);

    // The cooked one: the rest of the line, then the whole line arrives.
    write(m2, "tial\n", 5);
    char line[16] = {0};
    ssize_t nl = read(s2, line, sizeof line - 1);
    char echo[32] = {0};
    ssize_t ne = read(m2, echo, sizeof echo - 1);
    printf("cooked: %zd '%.*s' echo %zd\n", nl, (int)(nl > 0 ? nl - 1 : 0), line, ne);
    return 9;
}
