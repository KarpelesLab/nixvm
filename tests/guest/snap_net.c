// Snapshot of in-VM sockets (tests/snapshot.rs): a loopback TCP server and
// client mid-conversation (data queued both ways, unread), a connection
// waiting in the listener's backlog that sent something and half-closed, an
// IPv6 connection, UDP sockets with datagrams queued from a bound source,
// socket options and a nonblocking socket. Prints "ready" once that is set
// up, then waits for a child that sleeps and then writes to the client; the
// test snapshots it meanwhile and restores it, and what it prints after must
// be what an uninterrupted run prints.
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static struct sockaddr_in lo4(int port) {
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return a;
}

static int port_of(int fd, int peer) {
    struct sockaddr_storage a;
    socklen_t len = sizeof a;
    if ((peer ? getpeername : getsockname)(fd, (struct sockaddr *)&a, &len) != 0)
        return -1;
    if (a.ss_family == AF_INET6)
        return ntohs(((struct sockaddr_in6 *)&a)->sin6_port);
    return ntohs(((struct sockaddr_in *)&a)->sin_port);
}

static int intopt(int fd, int level, int name) {
    int v = -1;
    socklen_t len = sizeof v;
    getsockopt(fd, level, name, &v, &len);
    return v;
}

/// Read until `want` bytes or end of file.
static int read_all(int fd, char *b, int want) {
    int got = 0;
    while (got < want) {
        ssize_t n = read(fd, b + got, want - got);
        if (n <= 0)
            break;
        got += n;
    }
    b[got] = 0;
    return got;
}

int main(void) {
    int one = 1;
    int l = socket(AF_INET, SOCK_STREAM, 0);
    setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in la = lo4(7777);
    if (bind(l, (struct sockaddr *)&la, sizeof la) || listen(l, 8))
        return 90;

    int c1 = socket(AF_INET, SOCK_STREAM, 0);
    setsockopt(c1, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    int rcvbuf = 65536;
    setsockopt(c1, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof rcvbuf);
    struct timeval tv = {7, 250000};
    setsockopt(c1, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    if (connect(c1, (struct sockaddr *)&la, sizeof la))
        return 91;
    int s1 = accept(l, NULL, NULL);
    if (s1 < 0)
        return 92;
    write(c1, "hello", 5);
    write(s1, "world", 5);

    // Waits in the backlog, having sent something and shut its writing side.
    int c2 = socket(AF_INET, SOCK_STREAM, 0);
    if (connect(c2, (struct sockaddr *)&la, sizeof la))
        return 93;
    write(c2, "pending", 7);
    shutdown(c2, SHUT_WR);

    // IPv6, the server end nonblocking.
    int l6 = socket(AF_INET6, SOCK_STREAM, 0);
    struct sockaddr_in6 a6;
    memset(&a6, 0, sizeof a6);
    a6.sin6_family = AF_INET6;
    a6.sin6_port = htons(7780);
    a6.sin6_addr = in6addr_loopback;
    if (bind(l6, (struct sockaddr *)&a6, sizeof a6) || listen(l6, 1))
        return 94;
    int c6 = socket(AF_INET6, SOCK_STREAM, 0);
    if (connect(c6, (struct sockaddr *)&a6, sizeof a6))
        return 95;
    int s6 = accept4(l6, NULL, NULL, SOCK_NONBLOCK);
    write(c6, "six", 3);

    // UDP: three datagrams queued from a bound source.
    int u1 = socket(AF_INET, SOCK_DGRAM, 0);
    int u2 = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in ua = lo4(7778), ub = lo4(7779);
    if (bind(u1, (struct sockaddr *)&ua, sizeof ua) || bind(u2, (struct sockaddr *)&ub, sizeof ub))
        return 96;
    sendto(u2, "d1", 2, 0, (struct sockaddr *)&ua, sizeof ua);
    sendto(u2, "dg2", 3, 0, (struct sockaddr *)&ua, sizeof ua);
    sendto(u2, "", 0, 0, (struct sockaddr *)&ua, sizeof ua);
    int c2port = port_of(c2, 0);

    printf("ready\n");
    fflush(stdout);

    pid_t child = fork();
    if (child == 0) {
        struct timespec t = {0, 300 * 1000 * 1000};
        nanosleep(&t, NULL);
        write(c1, "late", 4);
        _exit(0);
    }
    int st = 0;
    waitpid(child, &st, 0);

    char b[64];
    ssize_t n = recv(s1, b, sizeof b - 1, MSG_PEEK);
    b[n > 0 ? n : 0] = 0;
    printf("s1 peek: %zd %s\n", n, b);
    read_all(s1, b, 9);
    printf("s1: %s\n", b);
    read_all(c1, b, 5);
    printf("c1: %s\n", b);
    printf("c1 opts: nodelay=%d rcvbuf=%d\n", intopt(c1, IPPROTO_TCP, TCP_NODELAY),
           intopt(c1, SOL_SOCKET, SO_RCVBUF));
    struct timeval tv2;
    socklen_t tl = sizeof tv2;
    getsockopt(c1, SOL_SOCKET, SO_RCVTIMEO, &tv2, &tl);
    printf("c1 rcvtimeo: %ld.%06ld\n", (long)tv2.tv_sec, (long)tv2.tv_usec);
    printf("l: reuseaddr=%d acceptconn=%d port=%d\n", intopt(l, SOL_SOCKET, SO_REUSEADDR),
           intopt(l, SOL_SOCKET, SO_ACCEPTCONN), port_of(l, 0));

    int s2 = accept(l, NULL, NULL);
    printf("s2: peer is c2: %d\n", port_of(s2, 1) == c2port);
    n = read_all(s2, b, sizeof b - 1);
    printf("s2: %zd %s\n", n, b);
    printf("s2 eof: %zd\n", read(s2, b, sizeof b));
    write(s2, "bye", 3);
    close(s2);
    n = read_all(c2, b, sizeof b - 1);
    printf("c2: %zd %s\n", n, b);

    n = read(s6, b, sizeof b);
    printf("s6: %zd %.*s\n", n, (int)(n > 0 ? n : 0), b);
    n = read(s6, b, sizeof b);
    printf("s6 again: %zd %s\n", n, n < 0 && errno == EAGAIN ? "EAGAIN" : "?");
    printf("s6 nonblock: %d\n", (fcntl(s6, F_GETFL) & O_NONBLOCK) != 0);

    for (int i = 0; i < 4; i++) {
        struct sockaddr_in from;
        socklen_t fl = sizeof from;
        n = recvfrom(u1, b, sizeof b, MSG_DONTWAIT, (struct sockaddr *)&from, &fl);
        printf("u1: %zd %.*s from %d\n", n, (int)(n > 0 ? n : 0), b,
               n >= 0 ? ntohs(from.sin_port) : -errno);
    }

    // New connections after it all: the listener still listens.
    int c3 = socket(AF_INET, SOCK_STREAM, 0);
    printf("c3 connect: %d\n", connect(c3, (struct sockaddr *)&la, sizeof la));
    int s3 = accept(l, NULL, NULL);
    write(c3, "again", 5);
    n = read(s3, b, sizeof b);
    printf("s3: %zd %.*s\n", n, (int)(n > 0 ? n : 0), b);
    return 0;
}
