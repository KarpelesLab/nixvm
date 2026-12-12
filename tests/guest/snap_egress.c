// A connection to the host across a snapshot (tests/snapshot.rs): the guest
// connects out (the test's egress maps 203.0.113.7:443 to a listener on the
// host), says "hi", waits until the host's greeting has arrived without
// reading it, prints "ready" and sleeps; the test snapshots it there. A
// restored machine finds the connection reset: the greeting still reads
// first, then poll says POLLERR|POLLHUP and the next call fails with
// ECONNRESET; that reports the error (SO_ERROR reads 0 after, poll drops
// POLLERR), and then reads see end of file and writes fail with EPIPE, as
// after a reset on Linux.
// A loopback pair made beside it carries on untouched.
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static const char *err(ssize_t n) {
    if (n >= 0)
        return "ok";
    return errno == ECONNRESET ? "ECONNRESET" : errno == EPIPE ? "EPIPE" : strerror(errno);
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons(443);
    inet_pton(AF_INET, "203.0.113.7", &a.sin_addr);
    if (connect(fd, (struct sockaddr *)&a, sizeof a) != 0) {
        printf("connect: %s\n", strerror(errno));
        return 90;
    }
    write(fd, "hi", 2);
    struct pollfd p = {fd, POLLIN, 0};
    if (poll(&p, 1, 10000) != 1)
        return 91;
    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    close(sv[0]);
    close(sv[1]);
    int lo = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in la;
    memset(&la, 0, sizeof la);
    la.sin_family = AF_INET;
    la.sin_port = htons(5000);
    la.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(lo, (struct sockaddr *)&la, sizeof la);
    sendto(lo, "self", 4, 0, (struct sockaddr *)&la, sizeof la);

    printf("ready\n");
    fflush(stdout);
    struct timespec t = {0, 300 * 1000 * 1000};
    nanosleep(&t, NULL);

    char b[64];
    ssize_t n = read(fd, b, sizeof b);
    printf("read: %zd %.*s\n", n, (int)(n > 0 ? n : 0), b);
    p.events = POLLIN | POLLOUT;
    p.revents = 0;
    int r = poll(&p, 1, 1000);
    printf("poll: %d err=%d hup=%d\n", r, !!(p.revents & POLLERR), !!(p.revents & POLLHUP));
    n = read(fd, b, sizeof b);
    printf("read again: %zd %s\n", n, err(n));
    int soerr = -1;
    socklen_t sl = sizeof soerr;
    getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl);
    p.revents = 0;
    r = poll(&p, 1, 1000);
    printf("so_error: %d, poll: err=%d hup=%d\n", soerr, !!(p.revents & POLLERR),
           !!(p.revents & POLLHUP));
    n = read(fd, b, sizeof b);
    printf("read at eof: %zd %s\n", n, err(n));
    n = write(fd, "more", 4);
    printf("write: %zd %s\n", n, err(n));
    n = recv(lo, b, sizeof b, MSG_DONTWAIT);
    printf("loopback: %zd %.*s\n", n, (int)(n > 0 ? n : 0), b);
    return 0;
}
