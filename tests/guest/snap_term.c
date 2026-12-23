// A program at an interactive terminal, across a snapshot (tests/snapshot.rs
// types at it): it gives its controlling terminal (/dev/tty) a size and
// modes of its own, reads "hello" from its standard input, prints "ready"
// and sleeps a moment — while more is typed, which it hasn't read when the
// snapshot is taken. It then echoes the lines it is given until the end of
// input, and says what the terminal's size and modes are: as it left them.
//
// On Linux: under a terminal, its input a file or a pipe, e.g.
//   printf 'hello\ntyped ahead\nand more\nlast line\n' >in
//   script -qec './snap_term <in' /dev/null
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#define CHECK(c)                                                 \
    do {                                                         \
        if (!(c)) {                                              \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            exit(1);                                             \
        }                                                        \
    } while (0)

// A line of standard input, a byte at a time (nothing is read ahead):
// whether there was one.
static int get_line(char *line, size_t room) {
    size_t n = 0;
    char c;
    while (read(0, &c, 1) == 1) {
        if (c == '\n') {
            line[n] = 0;
            return 1;
        }
        if (n + 1 < room)
            line[n++] = c;
    }
    line[n] = 0;
    return n > 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    int tty = open("/dev/tty", O_RDWR);
    CHECK(tty >= 0);
    struct winsize ws = {.ws_row = 43, .ws_col = 132, .ws_xpixel = 1056, .ws_ypixel = 688};
    CHECK(ioctl(tty, TIOCSWINSZ, &ws) == 0);
    struct termios t;
    CHECK(tcgetattr(tty, &t) == 0);
    t.c_lflag &= ~(ECHO | ICANON);
    t.c_lflag |= ISIG;
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    CHECK(tcsetattr(tty, TCSANOW, &t) == 0);

    char line[128];
    CHECK(get_line(line, sizeof line) && !strcmp(line, "hello"));
    printf("ready\n");
    struct timespec req = {0, 300 * 1000 * 1000};
    nanosleep(&req, 0);

    while (get_line(line, sizeof line))
        printf("line: %s\n", line);
    printf("eof\n");

    // The terminal, through the descriptor held all along.
    struct winsize got;
    struct termios now;
    CHECK(ioctl(tty, TIOCGWINSZ, &got) == 0 && tcgetattr(tty, &now) == 0);
    printf("size: %u x %u (%u x %u)\n", got.ws_col, got.ws_row, got.ws_xpixel, got.ws_ypixel);
    printf("modes: echo %d icanon %d isig %d vmin %d\n", !!(now.c_lflag & ECHO),
           !!(now.c_lflag & ICANON), !!(now.c_lflag & ISIG), now.c_cc[VMIN]);
    // And opened again: the same terminal, while the session has it.
    int again = open("/dev/tty", O_RDWR);
    if (again < 0) {
        printf("tty: reopened 0\n");
        return 0;
    }
    memset(&got, 0, sizeof got);
    CHECK(ioctl(again, TIOCGWINSZ, &got) == 0);
    printf("tty: reopened 1, %u x %u\n", got.ws_col, got.ws_row);
    return 0;
}
