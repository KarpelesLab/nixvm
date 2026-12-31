// AF_UNIX sockets across a snapshot (tests/snapshot.rs): a stream pair
// between a parent and its child with descriptors in flight (a pipe holding
// data and a tmpfs file, SCM_RIGHTS), a datagram pair with queued datagrams
// and credentials (SO_PASSCRED), a seqpacket pair with queued messages, a
// listener bound to a path with a connection not yet accepted, and
// abstract-named datagram sockets, and one listener whose name was linked and
// renamed, with another where it was. Prints "ready" once set up, then sleeps
// (the snapshot is taken then); what it prints after must be the same
// restored as not.
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static socklen_t unix_addr(struct sockaddr_un *a, const char *name, int abstract) {
    memset(a, 0, sizeof *a);
    a->sun_family = AF_UNIX;
    size_t n = strlen(name);
    memcpy(a->sun_path + (abstract ? 1 : 0), name, n);
    // A path counts its NUL; an abstract name its leading one.
    return offsetof(struct sockaddr_un, sun_path) + n + 1;
}

int main(void) {
    int sv[2], gop[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    pipe(gop);
    pid_t parent = getpid();
    pid_t child = fork();
    if (child == 0) {
        close(sv[0]);
        close(gop[1]);
        char go[3] = {0};
        read(gop[0], go, 2);
        char buf[16] = {0}, cbuf[CMSG_SPACE(2 * sizeof(int))];
        struct iovec iov = {buf, sizeof buf - 1};
        struct msghdr mh = {0};
        mh.msg_iov = &iov;
        mh.msg_iovlen = 1;
        mh.msg_control = cbuf;
        mh.msg_controllen = sizeof cbuf;
        ssize_t n = recvmsg(sv[1], &mh, 0);
        struct cmsghdr *c = CMSG_FIRSTHDR(&mh);
        int fds[2] = {-1, -1};
        if (c && c->cmsg_type == SCM_RIGHTS)
            memcpy(fds, CMSG_DATA(c), sizeof fds);
        char piped[16] = {0}, file[16] = {0};
        read(fds[0], piped, sizeof piped - 1);
        pread(fds[1], file, sizeof file - 1, 0);
        struct ucred peer;
        socklen_t len = sizeof peer;
        getsockopt(sv[1], SOL_SOCKET, SO_PEERCRED, &peer, &len);
        char reply[128];
        int r = snprintf(reply, sizeof reply, "child %s: got %zd '%s' pipe '%s' file '%s' peer_is_parent %d",
                         go, n, buf, piped, file, peer.pid == parent);
        write(sv[1], reply, r);
        _exit(0);
    }
    close(sv[1]);
    close(gop[0]);

    // Descriptors in flight: a pipe's read end (data in it) and a file.
    int p[2];
    pipe(p);
    write(p[1], "piped", 5);
    int f = open("/tmp/f", O_CREAT | O_RDWR | O_TRUNC, 0600);
    write(f, "file data", 9);
    {
        char cbuf[CMSG_SPACE(2 * sizeof(int))];
        memset(cbuf, 0, sizeof cbuf);
        struct iovec iov = {"fds", 3};
        struct msghdr mh = {0};
        mh.msg_iov = &iov;
        mh.msg_iovlen = 1;
        mh.msg_control = cbuf;
        mh.msg_controllen = sizeof cbuf;
        struct cmsghdr *c = CMSG_FIRSTHDR(&mh);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type = SCM_RIGHTS;
        c->cmsg_len = CMSG_LEN(2 * sizeof(int));
        int fds[2] = {p[0], f};
        memcpy(CMSG_DATA(c), fds, sizeof fds);
        sendmsg(sv[0], &mh, 0);
    }
    close(p[0]);
    close(f);

    // Datagrams, with credentials.
    int dv[2];
    socketpair(AF_UNIX, SOCK_DGRAM, 0, dv);
    int on = 1;
    setsockopt(dv[1], SOL_SOCKET, SO_PASSCRED, &on, sizeof on);
    send(dv[0], "d1", 2, 0);
    send(dv[0], "dgram2", 6, 0);

    // Seqpacket messages.
    int qv[2];
    socketpair(AF_UNIX, SOCK_SEQPACKET, 0, qv);
    send(qv[0], "m1", 2, 0);
    send(qv[0], "msg2", 4, 0);

    // A listener with a connection waiting, data sent on it.
    struct sockaddr_un a;
    socklen_t alen = unix_addr(&a, "/tmp/sock", 0);
    int ls = socket(AF_UNIX, SOCK_STREAM, 0);
    bind(ls, (struct sockaddr *)&a, alen);
    listen(ls, 4);
    int cl = socket(AF_UNIX, SOCK_STREAM, 0);
    connect(cl, (struct sockaddr *)&a, alen);
    write(cl, "hello listener", 14);

    // Abstract names.
    struct sockaddr_un aa, ab;
    socklen_t aalen = unix_addr(&aa, "snapabs", 1), ablen = unix_addr(&ab, "snapb", 1);
    int sa = socket(AF_UNIX, SOCK_DGRAM, 0), sb = socket(AF_UNIX, SOCK_DGRAM, 0);
    bind(sa, (struct sockaddr *)&aa, aalen);
    bind(sb, (struct sockaddr *)&ab, ablen);
    sendto(sb, "abs dgram", 9, 0, (struct sockaddr *)&aa, aalen);

    struct sockaddr_un moved, linked;
    socklen_t mlen = unix_addr(&moved, "/tmp/moved", 0), llen = unix_addr(&linked, "/tmp/linked", 0);
    int ms = socket(AF_UNIX, SOCK_STREAM, 0), other = socket(AF_UNIX, SOCK_STREAM, 0);
    bind(ms, (struct sockaddr *)&moved, mlen);
    listen(ms, 4);
    link("/tmp/moved", "/tmp/linked");
    rename("/tmp/moved", "/tmp/away");
    bind(other, (struct sockaddr *)&moved, mlen);
    listen(other, 4);

    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 200 * 1000 * 1000};
    nanosleep(&req, 0);

    // The datagrams, the first with its sender's credentials.
    {
        char buf[16] = {0}, cbuf[CMSG_SPACE(sizeof(struct ucred))];
        struct iovec iov = {buf, sizeof buf - 1};
        struct msghdr mh = {0};
        mh.msg_iov = &iov;
        mh.msg_iovlen = 1;
        mh.msg_control = cbuf;
        mh.msg_controllen = sizeof cbuf;
        ssize_t n = recvmsg(dv[1], &mh, 0);
        struct cmsghdr *c = CMSG_FIRSTHDR(&mh);
        int cred_ok = 0;
        if (c && c->cmsg_type == SCM_CREDENTIALS) {
            struct ucred u;
            memcpy(&u, CMSG_DATA(c), sizeof u);
            cred_ok = u.pid == getpid();
        }
        char b2[16] = {0};
        ssize_t n2 = recv(dv[1], b2, sizeof b2 - 1, 0);
        printf("dgram: %zd '%s' cred %d, %zd '%s'\n", n, buf, cred_ok, n2, b2);
    }
    // Seqpacket: the first message cut short, the second whole.
    {
        char b1[2] = {0}, b2[16] = {0};
        struct iovec iov = {b1, 1};
        struct msghdr mh = {0};
        mh.msg_iov = &iov;
        mh.msg_iovlen = 1;
        ssize_t n1 = recvmsg(qv[1], &mh, 0);
        ssize_t n2 = recv(qv[1], b2, sizeof b2 - 1, 0);
        printf("seqpacket: %zd '%s' trunc %d, %zd '%s'\n", n1, b1, !!(mh.msg_flags & MSG_TRUNC), n2,
               b2);
    }
    // The waiting connection, then a new one to the same path.
    {
        int s1 = accept(ls, 0, 0);
        char b[32] = {0};
        read(s1, b, sizeof b - 1);
        int c2 = socket(AF_UNIX, SOCK_STREAM, 0);
        int rc = connect(c2, (struct sockaddr *)&a, alen);
        write(c2, "again", 5);
        int s2 = accept(ls, 0, 0);
        char b2[8] = {0};
        read(s2, b2, sizeof b2 - 1);
        printf("listener: '%s', new connect %d '%s'\n", b, rc, b2);
    }
    // Each by its file.
    {
        int c1 = socket(AF_UNIX, SOCK_STREAM, 0), c2 = socket(AF_UNIX, SOCK_STREAM, 0);
        int r1 = connect(c1, (struct sockaddr *)&linked, llen), r2 = connect(c2, (struct sockaddr *)&moved, mlen);
        write(c1, "link", 4);
        write(c2, "moved", 5);
        char b1[8] = {0}, b2[8] = {0};
        fcntl(ms, F_SETFL, O_NONBLOCK);
        fcntl(other, F_SETFL, O_NONBLOCK);
        read(accept(ms, 0, 0), b1, sizeof b1 - 1);
        read(accept(other, 0, 0), b2, sizeof b2 - 1);
        printf("files: %d '%s', %d '%s'\n", r1, b1, r2, b2);
    }
    // Abstract names still route.
    {
        char b[16] = {0};
        struct sockaddr_un from;
        socklen_t flen = sizeof from;
        ssize_t n = recvfrom(sa, b, sizeof b - 1, 0, (struct sockaddr *)&from, &flen);
        sendto(sb, "more", 4, 0, (struct sockaddr *)&aa, aalen);
        char b2[8] = {0};
        recv(sa, b2, sizeof b2 - 1, 0);
        printf("abstract: %zd '%s' from '%.*s', then '%s'\n", n, b,
               (int)(flen - offsetof(struct sockaddr_un, sun_path) - 1), from.sun_path + 1, b2);
    }
    // The child gets its descriptors.
    write(gop[1], "go", 2);
    char reply[160] = {0};
    ssize_t n = 0, r;
    while ((r = read(sv[0], reply + n, sizeof reply - 1 - n)) > 0)
        n += r;
    int status;
    waitpid(child, &status, 0);
    printf("%s; exit %d\n", reply, WEXITSTATUS(status));
    return 8;
}
