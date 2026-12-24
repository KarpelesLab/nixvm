// A server for connections from outside the VM (tests/publish.rs): it
// listens on a TCP port, and for each connection says what addresses it
// sees, then does what the connection's first byte asks.
//
//   ingress <port> 4|6|d [hold <backlog>]
//
// `4` listens on 0.0.0.0, `6` on [::] for IPv6 only, `d` on [::] for both.
// With `hold`, the port is listened on with that backlog and nothing is
// accepted from it until a connection arrives on <port>+1.
//
// Each connection is greeted with one line,
//   hello peer=<address> <port> local=<address> <port>
// (or `FAIL ...` when accept, getpeername and getsockname disagree), and
// its first byte is then one of:
//   e  echo until the peer's end of stream, then `bye`, and close
//   s  stall: the connection is kept and never read (until `r`)
//   r  read the stalled connection to its end; answer `drained <n> <sum>`
//   f  flood: write to it without blocking until it would block (the
//      count is kept), and keep it
//   n  answer `flooded <count>`, then write another FLOOD_MORE bytes to
//      the flooded connection, blocking, and close it
//   l  close with a reset (SO_LINGER of zero)
//   q  answer `PASS` and exit
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define FLOOD_MORE (1 << 20)
// Never reached unless writes to a peer that doesn't read never stall.
#define FLOOD_CAP (256L << 20)

static int die(const char *what) {
    printf("FAIL %s: %s\n", what, strerror(errno));
    fflush(stdout);
    exit(1);
}

// The byte at position `i` of the flood.
static unsigned char pattern(long i) { return (unsigned char)(i * 31 + (i >> 8)); }

static int listen_on(int port, char family, int backlog) {
    int one = 1, zero = 0;
    int fd = socket(family == '4' ? AF_INET : AF_INET6, SOCK_STREAM, 0);
    if (fd < 0) die("socket");
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (family == '4') {
        struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(port)};
        if (bind(fd, (struct sockaddr *)&a, sizeof a)) die("bind");
    } else {
        struct sockaddr_in6 a = {.sin6_family = AF_INET6, .sin6_port = htons(port)};
        if (setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, family == '6' ? &one : &zero, sizeof one))
            die("IPV6_V6ONLY");
        if (bind(fd, (struct sockaddr *)&a, sizeof a)) die("bind");
    }
    if (listen(fd, backlog)) die("listen");
    return fd;
}

// `a` as "<address> <port>".
static void show(const struct sockaddr_storage *a, char *out, size_t len) {
    char ip[INET6_ADDRSTRLEN] = "?";
    int port = 0;
    if (a->ss_family == AF_INET) {
        const struct sockaddr_in *v4 = (const void *)a;
        inet_ntop(AF_INET, &v4->sin_addr, ip, sizeof ip);
        port = ntohs(v4->sin_port);
    } else if (a->ss_family == AF_INET6) {
        const struct sockaddr_in6 *v6 = (const void *)a;
        inet_ntop(AF_INET6, &v6->sin6_addr, ip, sizeof ip);
        port = ntohs(v6->sin6_port);
    }
    snprintf(out, len, "%s %d", ip, port);
}

static void say(int fd, const char *line) {
    size_t n = strlen(line), done = 0;
    while (done < n) {
        ssize_t w = write(fd, line + done, n - done);
        if (w <= 0) return;
        done += w;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    int port = atoi(argv[1]);
    char family = argv[2][0];
    int hold = argc >= 5 && !strcmp(argv[3], "hold");
    int lfd = listen_on(port, family, hold ? atoi(argv[4]) : 16);
    if (hold) {
        int gate = listen_on(port + 1, family, 4);
        int c = accept(gate, 0, 0);
        if (c < 0) die("accept (gate)");
        close(c);
        close(gate);
    }
    int stalled = -1, flooded = -1;
    long flood = 0;
    static char buf[65536];
    for (;;) {
        struct pollfd p = {.fd = lfd, .events = POLLIN};
        if (poll(&p, 1, -1) < 0) {
            if (errno == EINTR) continue;
            die("poll");
        }
        struct sockaddr_storage from = {0}, peer = {0}, local = {0};
        socklen_t fl = sizeof from, pl = sizeof peer, ll = sizeof local;
        int c = accept(lfd, (struct sockaddr *)&from, &fl);
        if (c < 0) die("accept");
        if (getpeername(c, (struct sockaddr *)&peer, &pl)) die("getpeername");
        if (getsockname(c, (struct sockaddr *)&local, &ll)) die("getsockname");
        char a[80], b[80], l[80], line[300];
        show(&from, a, sizeof a);
        show(&peer, b, sizeof b);
        show(&local, l, sizeof l);
        int lport = local.ss_family == AF_INET
                        ? ntohs(((struct sockaddr_in *)&local)->sin_port)
                        : ntohs(((struct sockaddr_in6 *)&local)->sin6_port);
        if (strcmp(a, b) || fl != pl || lport != port ||
            from.ss_family != local.ss_family)
            snprintf(line, sizeof line, "FAIL accept=%s getpeername=%s local=%s\n", a, b, l);
        else
            snprintf(line, sizeof line, "hello peer=%s local=%s\n", b, l);
        say(c, line);

        char cmd = 0;
        if (read(c, &cmd, 1) != 1) {
            close(c);
            continue;
        }
        switch (cmd) {
        case 'e': {
            ssize_t n;
            while ((n = read(c, buf, sizeof buf)) > 0) {
                ssize_t done = 0;
                while (done < n) {
                    ssize_t w = write(c, buf + done, n - done);
                    if (w <= 0) break;
                    done += w;
                }
            }
            // The peer has finished sending; this side still can.
            say(c, n == 0 ? "bye\n" : "FAIL read\n");
            close(c);
            break;
        }
        case 's':
            stalled = c;
            say(c, "stalled\n");
            break;
        case 'r': {
            long total = 0;
            unsigned long sum = 0;
            ssize_t n = -1;
            while (stalled >= 0 && (n = read(stalled, buf, sizeof buf)) > 0) {
                for (ssize_t i = 0; i < n; i++) sum = sum * 31 + (unsigned char)buf[i];
                total += n;
            }
            if (stalled >= 0) close(stalled);
            stalled = -1;
            snprintf(line, sizeof line, n == 0 ? "drained %ld %lu\n" : "FAIL drain %ld %lu\n",
                     total, sum & 0xffffffffUL);
            say(c, line);
            close(c);
            break;
        }
        case 'f': {
            fcntl(c, F_SETFL, fcntl(c, F_GETFL) | O_NONBLOCK);
            flood = 0;
            for (;;) {
                size_t want = sizeof buf;
                for (size_t i = 0; i < want; i++) buf[i] = pattern(flood + i);
                ssize_t w = write(c, buf, want);
                if (w < 0 && errno == EINTR) continue;
                if (w < 0) {
                    if (errno != EAGAIN) flood = -errno;
                    break;
                }
                flood += w;
                if (flood >= FLOOD_CAP) {
                    flood = -1;
                    break;
                }
            }
            flooded = c;
            break;
        }
        case 'n': {
            snprintf(line, sizeof line, "flooded %ld\n", flood);
            say(c, line);
            close(c);
            if (flooded < 0) break;
            fcntl(flooded, F_SETFL, fcntl(flooded, F_GETFL) & ~O_NONBLOCK);
            long end = flood + FLOOD_MORE;
            while (flood >= 0 && flood < end) {
                size_t want = sizeof buf;
                if ((long)want > end - flood) want = end - flood;
                for (size_t i = 0; i < want; i++) buf[i] = pattern(flood + i);
                ssize_t w = write(flooded, buf, want);
                if (w < 0 && errno == EINTR) continue;
                if (w <= 0) break;
                flood += w;
            }
            close(flooded);
            flooded = -1;
            break;
        }
        case 'l': {
            struct linger lg = {.l_onoff = 1, .l_linger = 0};
            setsockopt(c, SOL_SOCKET, SO_LINGER, &lg, sizeof lg);
            close(c);
            break;
        }
        case 'q':
            say(c, "PASS\n");
            close(c);
            return 0;
        default:
            say(c, "FAIL command\n");
            close(c);
        }
    }
}
