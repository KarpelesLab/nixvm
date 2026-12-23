// Darwin's socket calls, made the way libSystem makes them (no libSystem):
// one `key=value` line per check for tests/darwin.rs (arm64, on rsemu) and
// tests/darwin/x86.rs (x86-64, on KVM and rsemu) to compare. Built
// freestanding like probe.c; the structures are the same on both.

typedef unsigned long u64;
typedef long i64;
typedef unsigned int u32;
typedef int i32;
typedef unsigned short u16;
typedef short i16;
typedef unsigned char u8;

// Whether the last call() failed (the carry flag).
static int failed;

#if defined(__aarch64__)
static i64 call(i64 n, i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5, i64 a6, i64 a7) {
    register i64 x16 __asm__("x16") = n;
    register i64 x0 __asm__("x0") = a0;
    register i64 x1 __asm__("x1") = a1;
    register i64 x2 __asm__("x2") = a2;
    register i64 x3 __asm__("x3") = a3;
    register i64 x4 __asm__("x4") = a4;
    register i64 x5 __asm__("x5") = a5;
    register i64 x6 __asm__("x6") = a6;
    register i64 x7 __asm__("x7") = a7;
    i64 c;
    __asm__ volatile("svc #0x80\n\tcset %[c], cs"
                     : "+r"(x0), "+r"(x1), [c] "=r"(c)
                     : "r"(x16), "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x6), "r"(x7)
                     : "memory", "cc");
    failed = (int)c;
    return x0;
}
#else
// The BSD class, the arguments in rdi, rsi, rdx, r10, r8, r9 and the
// seventh and eighth on the stack above a return address.
i64 raw8(i64 nr, i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5, i64 a6, i64 a7);
u8 raw_carry;
__asm__(".text\n"
        ".globl _raw8\n"
        "_raw8:\n"
        "    movq %rdi, %rax\n"
        "    movq %rsi, %rdi\n"
        "    movq %rdx, %rsi\n"
        "    movq %rcx, %rdx\n"
        "    movq %r8, %r10\n"
        "    movq %r9, %r8\n"
        "    movq 8(%rsp), %r9\n"
        "    pushq 24(%rsp)\n"
        "    pushq 24(%rsp)\n"
        "    pushq $0\n"
        "    syscall\n"
        "    leaq 24(%rsp), %rsp\n"
        "    setc _raw_carry(%rip)\n"
        "    ret\n");
static i64 call(i64 n, i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5, i64 a6, i64 a7) {
    i64 r = raw8(n | 0x2000000, a0, a1, a2, a3, a4, a5, a6, a7);
    failed = raw_carry;
    return r;
}
#endif

static i64 c3(i64 n, i64 a, i64 b, i64 c) { return call(n, a, b, c, 0, 0, 0, 0, 0); }
static i64 c6(i64 n, i64 a, i64 b, i64 c, i64 d, i64 e, i64 f) {
    return call(n, a, b, c, d, e, f, 0, 0);
}
// The errno of a call (0: it worked).
static u64 e3(i64 n, i64 a, i64 b, i64 c) {
    i64 r = c3(n, a, b, c);
    return failed ? (u64)r : 0;
}
static u64 e6(i64 n, i64 a, i64 b, i64 c, i64 d, i64 e, i64 f) {
    i64 r = c6(n, a, b, c, d, e, f);
    return failed ? (u64)r : 0;
}

enum {
    SYS_read = 3, SYS_write = 4, SYS_close = 6, SYS_unlink = 10, SYS_getpid = 20,
    SYS_recvmsg = 27, SYS_sendmsg = 28, SYS_recvfrom = 29, SYS_accept = 30,
    SYS_getpeername = 31, SYS_getsockname = 32, SYS_getlogin = 49, SYS_setlogin = 50,
    SYS_ioctl = 54, SYS_fcntl = 92, SYS_select = 93, SYS_socket = 97, SYS_connect = 98,
    SYS_bind = 104, SYS_setsockopt = 105, SYS_listen = 106, SYS_getsockopt = 118,
    SYS_writev = 121, SYS_sendto = 133, SYS_shutdown = 134, SYS_socketpair = 135,
    SYS_sysctl = 202, SYS_poll = 230, SYS_kqueue = 362, SYS_kevent = 363, SYS_connectx = 447,
    SYS_disconnectx = 448, SYS_recvmsg_x = 480, SYS_sendmsg_x = 481, SYS_necp_open = 501,
};

enum {
    AF_UNIX = 1, AF_INET = 2, AF_ROUTE = 17, AF_INET6 = 30, AF_SYSTEM = 32,
    SOCK_STREAM = 1, SOCK_DGRAM = 2, SOCK_RAW = 3, SOCK_SEQPACKET = 5,
    SOL_SOCKET = 0xffff, SO_REUSEADDR = 0x4, SO_LINGER = 0x80, SO_RCVTIMEO = 0x1006,
    SO_ERROR = 0x1007, SO_TYPE = 0x1008, SO_NREAD = 0x1020, SO_NOSIGPIPE = 0x1022,
    SO_LINGER_SEC = 0x1080, SO_TIMESTAMP = 0x400, SO_ACCEPTCONN = 0x2,
    MSG_PEEK = 0x2, MSG_CTRUNC = 0x20, MSG_DONTWAIT = 0x80,
    EVFILT_READ = -1, EVFILT_WRITE = -2,
    EV_ADD = 0x1, EV_CLEAR = 0x20, EV_EOF = 0x8000, NOTE_LOWAT = 0x1,
};

static u64 slen(const char *s) {
    u64 n = 0;
    while (s[n])
        n++;
    return n;
}

static void out(const char *s) { c3(SYS_write, 1, (i64)s, (i64)slen(s)); }

static void kv(const char *k, u64 v) {
    char b[24];
    int i = 23;
    b[i] = 0;
    do {
        b[--i] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    out(k);
    out("=");
    out(b + i);
    out("\n");
}

static void ks(const char *k, const char *v) {
    out(k);
    out("=");
    out(v);
    out("\n");
}

static void zero(void *p, u64 n) {
    volatile u8 *b = p;
    while (n--)
        *b++ = 0;
}

static int same(const char *a, const char *b, u64 n) {
    while (n--)
        if (*a++ != *b++)
            return 0;
    return 1;
}

struct sockaddr_in {
    u8 len, family;
    u16 port;
    u8 addr[4];
    u8 pad[8];
};

struct sockaddr_in6 {
    u8 len, family;
    u16 port;
    u32 flow;
    u8 addr[16];
    u32 scope;
};

struct sockaddr_un {
    u8 len, family;
    char path[104];
};

struct iovec {
    void *base;
    u64 len;
};

struct msghdr {
    void *name;
    u32 namelen;
    struct iovec *iov;
    i32 iovlen;
    void *control;
    u32 controllen;
    i32 flags;
};

struct msghdr_x {
    struct msghdr m;
    u64 datalen;
};

struct kevent {
    u64 ident;
    i16 filter;
    u16 flags;
    u32 fflags;
    i64 data;
    u64 udata;
};

struct timespec {
    i64 sec, nsec;
};

// 127.0.0.1, any port.
static void loopback(struct sockaddr_in *a) {
    zero(a, sizeof *a);
    a->len = sizeof *a;
    a->family = AF_INET;
    a->addr[0] = 127;
    a->addr[3] = 1;
}

// What kqueue `q` reports now for one registration (0: nothing).
static int poll_kq(i64 q, struct kevent *ev) {
    struct timespec now = {0, 0};
    zero(ev, sizeof *ev);
    i64 n = c6(SYS_kevent, q, 0, 0, (i64)ev, 1, (i64)&now);
    return failed ? -1 : (int)n;
}

static void watch(i64 q, i64 fd, int filter, int flags, u32 fflags, i64 data) {
    struct kevent ch = {(u64)fd, (i16)filter, (u16)flags, fflags, data, 0};
    c6(SYS_kevent, q, (i64)&ch, 1, 0, 0, 0);
}

static void refusals(void) {
    // Families a VM doesn't have, and types Darwin doesn't.
    kv("sock_af_system", e3(SYS_socket, AF_SYSTEM, SOCK_DGRAM, 2));
    kv("sock_af_route", e3(SYS_socket, AF_ROUTE, SOCK_RAW, 0));
    kv("sock_af_none", e3(SYS_socket, 99, SOCK_STREAM, 0));
    kv("sock_raw", e3(SYS_socket, AF_INET, SOCK_RAW, 1));
    kv("sock_seqpacket", e3(SYS_socket, AF_UNIX, SOCK_SEQPACKET, 0));
    kv("sock_stream_udp", e3(SYS_socket, AF_INET, SOCK_STREAM, 17));
    i32 sv[2];
    kv("pair_inet", e6(SYS_socketpair, AF_INET, SOCK_STREAM, 0, (i64)sv, 0, 0));
    kv("necp_open", e3(SYS_necp_open, 0, 0, 0));
    kv("not_a_socket", e6(SYS_getsockopt, 1, SOL_SOCKET, SO_TYPE, (i64)sv, (i64)sv, 0));
}

static void tcp(void) {
    char buf[64];
    struct sockaddr_in a, b;
    u32 len;
    i32 v;

    i64 l = c3(SYS_socket, AF_INET, SOCK_STREAM, 6);
    v = 1;
    kv("reuseaddr_set", e6(SYS_setsockopt, l, SOL_SOCKET, SO_REUSEADDR, (i64)&v, 4, 0));
    v = 0;
    len = 4;
    c6(SYS_getsockopt, l, SOL_SOCKET, SO_REUSEADDR, (i64)&v, (i64)&len, 0);
    kv("reuseaddr", (u64)v); // the option's own bit, as BSD reads flags back
    loopback(&a);
    kv("tcp_bind", e3(SYS_bind, l, (i64)&a, sizeof a));
    kv("tcp_listen", e3(SYS_listen, l, 5, 0));
    v = 0;
    len = 4;
    c6(SYS_getsockopt, l, SOL_SOCKET, SO_ACCEPTCONN, (i64)&v, (i64)&len, 0);
    kv("acceptconn", (u64)v);
    zero(&a, sizeof a);
    len = sizeof a;
    c3(SYS_getsockname, l, (i64)&a, (i64)&len);
    kv("tcp_name_len", len);
    kv("tcp_name_sa_len", a.len);
    kv("tcp_name_family", a.family);
    kv("tcp_port_set", a.port != 0);
    // A short buffer takes what fits, and the length says so.
    u8 small[4] = {0, 0, 0, 0};
    len = sizeof small;
    c3(SYS_getsockname, l, (i64)small, (i64)&len);
    kv("name_cut", len * 100 + small[0]);

    // Nothing to accept yet on a non-blocking listener.
    c3(SYS_fcntl, l, 4 /* F_SETFL */, 4 /* O_NONBLOCK */);
    len = sizeof b;
    kv("accept_empty", e3(SYS_accept, l, (i64)&b, (i64)&len));

    i64 q = c3(SYS_kqueue, 0, 0, 0);
    struct kevent ev;
    watch(q, l, EVFILT_READ, EV_ADD, 0, 0);
    kv("kq_listen_idle", (u64)poll_kq(q, &ev));

    i64 c = c3(SYS_socket, AF_INET, SOCK_STREAM, 0);
    kv("tcp_connect", e3(SYS_connect, c, (i64)&a, sizeof a));
    // One connection waits: the listener's read filter counts it.
    kv("kq_listen", (u64)poll_kq(q, &ev) * 10 + (u64)ev.data);
    zero(&b, sizeof b);
    len = sizeof b;
    i64 s = c3(SYS_accept, l, (i64)&b, (i64)&len);
    kv("tcp_accept", !failed && s > 2);
    kv("accept_len", len);
    kv("accept_family", b.family);
    // BSD: the accepted socket is non-blocking as its listener is.
    kv("accept_nonblock", (u64)(c3(SYS_fcntl, s, 3 /* F_GETFL */, 0) & 4) != 0);
    c3(SYS_fcntl, s, 4, 0);
    zero(&b, sizeof b);
    len = sizeof b;
    c3(SYS_getpeername, c, (i64)&b, (i64)&len);
    kv("tcp_peer", len == 16 && b.family == AF_INET && b.port == a.port);
    v = 0;
    len = 4;
    c6(SYS_getsockopt, c, SOL_SOCKET, SO_TYPE, (i64)&v, (i64)&len, 0);
    kv("so_type", (u64)v);
    v = 9;
    len = 4;
    c6(SYS_getsockopt, c, SOL_SOCKET, SO_ERROR, (i64)&v, (i64)&len, 0);
    kv("so_error", (u64)v);
    // TCP_NODELAY reads back as TCP's own flag bit.
    v = 1;
    c6(SYS_setsockopt, c, 6, 1, (i64)&v, 4, 0);
    v = 0;
    len = 4;
    c6(SYS_getsockopt, c, 6, 1, (i64)&v, (i64)&len, 0);
    kv("nodelay", (u64)v);
    // An option nothing here does is refused, not kept.
    v = 1;
    kv("so_timestamp", e6(SYS_setsockopt, c, SOL_SOCKET, SO_TIMESTAMP, (i64)&v, 4, 0));
    kv("ip_bound_if", e6(SYS_setsockopt, c, 0, 25, (i64)&v, 4, 0));

    // Data: sendto/recvfrom, MSG_PEEK, MSG_DONTWAIT, the counts.
    kv("dontwait", e6(SYS_recvfrom, s, (i64)buf, sizeof buf, MSG_DONTWAIT, 0, 0));
    kv("tcp_send", (u64)c6(SYS_sendto, c, (i64) "hello", 5, 0, 0, 0));
    watch(q, s, EVFILT_READ, EV_ADD, 0, 0);
    kv("kq_read", (u64)poll_kq(q, &ev) * 10 + (u64)ev.data);
    v = 0;
    len = 4;
    c6(SYS_getsockopt, s, SOL_SOCKET, SO_NREAD, (i64)&v, (i64)&len, 0);
    kv("so_nread", (u64)v);
    v = 0;
    c3(SYS_ioctl, s, 0x4004667f /* FIONREAD */, (i64)&v);
    kv("fionread", (u64)v);
    zero(buf, sizeof buf);
    i64 n = c6(SYS_recvfrom, s, (i64)buf, sizeof buf, MSG_PEEK, 0, 0);
    kv("peek", n == 5 && same(buf, "hello", 5));
    // A stream has no sender to name: the length reads 0.
    len = sizeof b;
    n = c6(SYS_recvfrom, s, (i64)buf, 3, 0, (i64)&b, (i64)&len);
    kv("tcp_recv", (u64)n * 100 + len);
    // A low-water mark above what is there holds the event back.
    watch(q, s, EVFILT_READ, EV_ADD, NOTE_LOWAT, 4);
    kv("kq_lowat_under", (u64)poll_kq(q, &ev));
    c6(SYS_sendto, c, (i64) "!!", 2, 0, 0, 0);
    kv("kq_lowat", (u64)poll_kq(q, &ev) * 10 + (u64)ev.data);
    // EV_CLEAR: once per change, not while the data sits there.
    watch(q, s, EVFILT_READ, EV_ADD | EV_CLEAR, 0, 0);
    int first = poll_kq(q, &ev), again = poll_kq(q, &ev);
    c6(SYS_sendto, c, (i64) "?", 1, 0, 0, 0);
    kv("kq_clear", (u64)(first * 100 + again * 10 + poll_kq(q, &ev)));
    // Room to write, counted.
    watch(q, c, EVFILT_WRITE, EV_ADD, 0, 0);
    struct kevent two[2];
    struct timespec now = {0, 0};
    zero(two, sizeof two);
    n = c6(SYS_kevent, q, 0, 0, (i64)two, 2, (i64)&now);
    int wr = two[0].filter == EVFILT_WRITE ? 0 : 1;
    kv("kq_write", n >= 1 && two[wr].filter == EVFILT_WRITE && two[wr].data > 0);

    // select and poll see it too.
    u32 rd[32];
    zero(rd, sizeof rd);
    rd[s / 32] |= 1u << (s % 32);
    struct {
        i64 sec;
        i32 usec;
    } tv = {0, 0};
    kv("select", (u64)c6(SYS_select, s + 1, (i64)rd, 0, 0, (i64)&tv, 0));
    struct {
        i32 fd;
        i16 events, revents;
    } pfd = {(i32)s, 1, 0};
    c3(SYS_poll, (i64)&pfd, 1, 0);
    kv("poll", (u64)pfd.revents & 1);

    // A receive timeout: a 16-byte timeval with 32-bit microseconds.
    struct {
        i64 sec;
        i32 usec, pad;
    } to = {0, 20000, 0}, got = {9, 9, 9};
    c6(SYS_recvfrom, s, (i64)buf, sizeof buf, 0, 0, 0);
    kv("rcvtimeo_set", e6(SYS_setsockopt, s, SOL_SOCKET, SO_RCVTIMEO, (i64)&to, sizeof to, 0));
    len = sizeof got;
    c6(SYS_getsockopt, s, SOL_SOCKET, SO_RCVTIMEO, (i64)&got, (i64)&len, 0);
    kv("rcvtimeo", len == 16 && got.sec == 0 && got.usec == 20000);
    kv("rcvtimeo_expires", e6(SYS_recvfrom, s, (i64)buf, sizeof buf, 0, 0, 0));
    to.usec = 1000000;
    kv("rcvtimeo_bad", e6(SYS_setsockopt, s, SOL_SOCKET, SO_RCVTIMEO, (i64)&to, sizeof to, 0));
    // SO_LINGER counts ticks, SO_LINGER_SEC seconds.
    i32 lg[2] = {1, 250};
    c6(SYS_setsockopt, s, SOL_SOCKET, SO_LINGER, (i64)lg, 8, 0);
    lg[1] = 0;
    len = 8;
    c6(SYS_getsockopt, s, SOL_SOCKET, SO_LINGER, (i64)lg, (i64)&len, 0);
    kv("linger_ticks", (u64)lg[1]);
    len = 8;
    c6(SYS_getsockopt, s, SOL_SOCKET, SO_LINGER_SEC, (i64)lg, (i64)&len, 0);
    kv("linger_secs", (u64)lg[1]);
    lg[0] = 0;
    c6(SYS_setsockopt, s, SOL_SOCKET, SO_LINGER, (i64)lg, 8, 0);

    // The peer shuts its writing: end of file, with the event saying so.
    kv("shutdown", e3(SYS_shutdown, c, 1 /* SHUT_WR */, 0));
    watch(q, s, EVFILT_READ, EV_ADD, 0, 0);
    kv("kq_eof", poll_kq(q, &ev) == 1 && (ev.flags & EV_EOF) != 0);
    to.usec = 0;
    c6(SYS_setsockopt, s, SOL_SOCKET, SO_RCVTIMEO, (i64)&to, sizeof to, 0);
    kv("read_eof", (u64)c3(SYS_read, s, (i64)buf, sizeof buf));
    c3(SYS_close, q, 0, 0);

    // SO_NOSIGPIPE: writing to a closed peer is EPIPE and no signal, by
    // write, writev and send alike.
    v = 1;
    kv("nosigpipe_set", e6(SYS_setsockopt, s, SOL_SOCKET, SO_NOSIGPIPE, (i64)&v, 4, 0));
    v = 0;
    len = 4;
    c6(SYS_getsockopt, s, SOL_SOCKET, SO_NOSIGPIPE, (i64)&v, (i64)&len, 0);
    kv("nosigpipe", (u64)v);
    c3(SYS_close, c, 0, 0);
    kv("epipe_write", e3(SYS_write, s, (i64) "x", 1));
    // (Filled in here, not by an initializer: the compiler makes that one a
    // copy of a constant whose pointer is the linker's chained fixup, which
    // dyld applies and the stand-in dyld of these programs doesn't. Such a
    // pointer has bits set above the address space, and a segment that
    // starts there is EFAULT.)
    struct iovec iv;
    iv.base = "x";
    iv.len = 1;
    kv("epipe_writev", e3(SYS_writev, s, (i64)&iv, 1));
    kv("epipe_send", e6(SYS_sendto, s, (i64) "x", 1, 0, 0, 0));
    c3(SYS_close, s, 0, 0);

    // connectx is connect; disconnectx ends the one connection.
    struct {
        u32 srcif;
        void *src;
        u32 srclen;
        void *dst;
        u32 dstlen;
    } ep = {0, 0, 0, &a, sizeof a};
    u32 cid = 0;
    u64 sent = 9;
    c = c3(SYS_socket, AF_INET, SOCK_STREAM, 0);
    i64 r = call(SYS_connectx, c, (i64)&ep, 0, 0, 0, 0, (i64)&sent, (i64)&cid);
    kv("connectx", failed ? (u64)r : 0);
    kv("connectx_cid", cid * 10 + sent);
    c3(SYS_fcntl, l, 4, 0);
    s = c3(SYS_accept, l, 0, 0);
    kv("connectx_accepted", !failed);
    kv("disconnectx", e3(SYS_disconnectx, c, 0, 0));
    kv("disconnected", (u64)c3(SYS_read, s, (i64)buf, sizeof buf));
    // Fast Open's flags have nothing behind them.
    kv("connectx_tfo", (u64)call(SYS_connectx, c, (i64)&ep, 0, 3, 0, 0, 0, 0));
    c3(SYS_close, c, 0, 0);
    c3(SYS_close, s, 0, 0);
    c3(SYS_close, l, 0, 0);
}

static void udp(void) {
    char buf[64];
    struct sockaddr_in a, from;
    u32 len;
    i64 r = c3(SYS_socket, AF_INET, SOCK_DGRAM, 17);
    i64 w = c3(SYS_socket, AF_INET, SOCK_DGRAM, 0);
    loopback(&a);
    c3(SYS_bind, r, (i64)&a, sizeof a);
    len = sizeof a;
    c3(SYS_getsockname, r, (i64)&a, (i64)&len);
    kv("udp_send", (u64)c6(SYS_sendto, w, (i64) "dgram", 5, 0, (i64)&a, sizeof a));
    zero(&from, sizeof from);
    len = sizeof from;
    i64 n = c6(SYS_recvfrom, r, (i64)buf, sizeof buf, 0, (i64)&from, (i64)&len);
    kv("udp_recv", n == 5 && same(buf, "dgram", 5));
    kv("udp_from", len * 1000 + from.len * 10u + from.family);

    // Two datagrams in one call each way.
    // (No initializer: see `tcp`.)
    struct iovec iv[2];
    iv[0].base = "one";
    iv[0].len = 3;
    iv[1].base = "three";
    iv[1].len = 5;
    struct msghdr_x mx[2];
    zero(mx, sizeof mx);
    for (int i = 0; i < 2; i++) {
        mx[i].m.name = &a;
        mx[i].m.namelen = sizeof a;
        mx[i].m.iov = &iv[i];
        mx[i].m.iovlen = 1;
    }
    kv("sendmsg_x", (u64)c6(SYS_sendmsg_x, w, (i64)mx, 2, 0, 0, 0));
    char b0[16], b1[16];
    struct iovec rv[2] = {{b0, sizeof b0}, {b1, sizeof b1}};
    zero(mx, sizeof mx);
    for (int i = 0; i < 2; i++) {
        mx[i].m.iov = &rv[i];
        mx[i].m.iovlen = 1;
    }
    kv("recvmsg_x", (u64)c6(SYS_recvmsg_x, r, (i64)mx, 2, 0, 0, 0));
    kv("recvmsg_x_len", mx[0].datalen * 10 + mx[1].datalen);
    c3(SYS_close, r, 0, 0);
    c3(SYS_close, w, 0, 0);

    // IPv6: family 30, 28 bytes.
    struct sockaddr_in6 a6, f6;
    zero(&a6, sizeof a6);
    a6.len = sizeof a6;
    a6.family = AF_INET6;
    a6.addr[15] = 1;
    r = c3(SYS_socket, AF_INET6, SOCK_DGRAM, 0);
    w = c3(SYS_socket, AF_INET6, SOCK_DGRAM, 0);
    kv("udp6_bind", e3(SYS_bind, r, (i64)&a6, sizeof a6));
    len = sizeof a6;
    c3(SYS_getsockname, r, (i64)&a6, (i64)&len);
    kv("udp6_name", len * 1000 + a6.len * 10u + a6.family / 10);
    c6(SYS_sendto, w, (i64) "six", 3, 0, (i64)&a6, sizeof a6);
    zero(&f6, sizeof f6);
    len = sizeof f6;
    n = c6(SYS_recvfrom, r, (i64)buf, sizeof buf, 0, (i64)&f6, (i64)&len);
    kv("udp6_recv", n == 3 && len == 28 && f6.family == AF_INET6 && f6.addr[15] == 1);
    c3(SYS_close, r, 0, 0);
    c3(SYS_close, w, 0, 0);
}

static void local(void) {
    char buf[64];
    i32 sv[2] = {-1, -1}, other[2] = {-1, -1};
    kv("socketpair", e6(SYS_socketpair, AF_UNIX, SOCK_STREAM, 0, (i64)sv, 0, 0));
    c3(SYS_write, sv[0], (i64) "ping", 4);
    kv("pair_read", c3(SYS_read, sv[1], (i64)buf, sizeof buf) == 4 && same(buf, "ping", 4));

    // A descriptor in a control message: 12 bytes of header, then the int.
    c6(SYS_socketpair, AF_UNIX, SOCK_STREAM, 0, (i64)other, 0, 0);
    struct {
        u32 len;
        i32 level, type;
        i32 fd;
    } cm = {16, SOL_SOCKET, 1 /* SCM_RIGHTS */, other[0]};
    // (No initializer: see `tcp`.)
    struct iovec iv;
    iv.base = "f";
    iv.len = 1;
    struct msghdr m;
    zero(&m, sizeof m);
    m.iov = &iv;
    m.iovlen = 1;
    m.control = &cm;
    m.controllen = 16;
    kv("rights_send", (u64)c3(SYS_sendmsg, sv[0], (i64)&m, 0));
    // First with no room for it: the data arrives, the message says cut.
    c3(SYS_sendmsg, sv[0], (i64)&m, 0);
    struct iovec rv = {buf, sizeof buf};
    zero(&m, sizeof m);
    zero(&cm, sizeof cm);
    m.iov = &rv;
    m.iovlen = 1;
    m.control = &cm;
    m.controllen = sizeof cm;
    i64 n = c3(SYS_recvmsg, sv[1], (i64)&m, 0);
    kv("rights_recv", (u64)n * 100 + m.controllen);
    kv("rights_cmsg", cm.len == 16 && cm.level == SOL_SOCKET && cm.type == 1 && cm.fd > 2);
    c3(SYS_write, cm.fd, (i64) "via", 3);
    kv("rights_use", c3(SYS_read, other[1], (i64)buf, sizeof buf) == 3 && same(buf, "via", 3));
    zero(&m, sizeof m);
    m.iov = &rv;
    m.iovlen = 1;
    n = c3(SYS_recvmsg, sv[1], (i64)&m, 0);
    kv("rights_cut", n == 1 && (m.flags & MSG_CTRUNC) != 0);
    // Anything but rights is refused.
    cm.len = 16;
    cm.level = SOL_SOCKET;
    cm.type = 3; // SCM_CREDS
    zero(&m, sizeof m);
    m.iov = &iv;
    m.iovlen = 1;
    m.control = &cm;
    m.controllen = 16;
    n = c3(SYS_sendmsg, sv[0], (i64)&m, 0);
    kv("creds_refused", failed ? (u64)n : 0);
    // The peer, as getpeereid and LOCAL_PEERPID read it.
    struct {
        u32 version, uid;
        i16 ngroups;
        u32 groups[16];
    } xu;
    zero(&xu, sizeof xu);
    u32 len = sizeof xu;
    kv("peercred", e6(SYS_getsockopt, sv[0], 0, 1 /* LOCAL_PEERCRED */, (i64)&xu, (i64)&len, 0));
    kv("peercred_shape", len * 1000 + xu.version * 100 + (u64)xu.ngroups * 10 + xu.uid);
    i32 pid = 0;
    len = 4;
    c6(SYS_getsockopt, sv[0], 0, 2 /* LOCAL_PEERPID */, (i64)&pid, (i64)&len, 0);
    kv("peerpid", pid == c3(SYS_getpid, 0, 0, 0));
    for (int i = 0; i < 2; i++) {
        c3(SYS_close, sv[i], 0, 0);
        c3(SYS_close, other[i], 0, 0);
    }
    c3(SYS_close, cm.fd, 0, 0);

    // A named socket: the path comes back with its length byte.
    struct sockaddr_un un, got;
    zero(&un, sizeof un);
    un.family = AF_UNIX;
    const char *path = "/tmp/darwin.sock";
    for (u64 i = 0; i <= slen(path); i++)
        un.path[i] = path[i];
    un.len = (u8)(2 + slen(path));
    c3(SYS_unlink, (i64)path, 0, 0);
    i64 l = c3(SYS_socket, AF_UNIX, SOCK_STREAM, 0);
    kv("unix_bind", e3(SYS_bind, l, (i64)&un, sizeof un));
    kv("unix_bind_again", e3(SYS_bind, l, (i64)&un, sizeof un) != 0);
    c3(SYS_listen, l, 5, 0);
    i64 c = c3(SYS_socket, AF_UNIX, SOCK_STREAM, 0);
    // SUN_LEN, without the terminator.
    kv("unix_connect", e3(SYS_connect, c, (i64)&un, (i64)(2 + slen(path))));
    len = sizeof got;
    zero(&got, sizeof got);
    i64 s = c3(SYS_accept, l, (i64)&got, (i64)&len);
    // The client never bound: an unnamed address, 16 bytes.
    kv("unix_accept", !failed && len == 16 && got.len == 16 && got.family == AF_UNIX);
    len = sizeof got;
    zero(&got, sizeof got);
    c3(SYS_getsockname, l, (i64)&got, (i64)&len);
    kv("unix_name", len == 2 + slen(path) + 1 && got.len == len && same(got.path, path, slen(path) + 1));
    // Both ends of the connection know the path it was made to.
    len = sizeof got;
    zero(&got, sizeof got);
    c3(SYS_getpeername, c, (i64)&got, (i64)&len);
    kv("unix_peer", len == 2 + slen(path) + 1 && same(got.path, path, slen(path) + 1));
    len = sizeof got;
    zero(&got, sizeof got);
    c3(SYS_getsockname, s, (i64)&got, (i64)&len);
    kv("unix_accepted_name", len == 2 + slen(path) + 1 && same(got.path, path, slen(path) + 1));
    // No path at all is no node (not a name of Linux's own kind).
    i64 e = c3(SYS_socket, AF_UNIX, SOCK_STREAM, 0);
    zero(&un, sizeof un);
    un.family = AF_UNIX;
    kv("unix_no_path", e3(SYS_bind, e, (i64)&un, sizeof un));
    kv("unix_absent", e3(SYS_connect, e, (i64) "\x10\x01/tmp/absent.sock", 18));
    c3(SYS_close, e, 0, 0);
    c3(SYS_close, s, 0, 0);
    c3(SYS_close, c, 0, 0);
    c3(SYS_close, l, 0, 0);
    c3(SYS_unlink, (i64)path, 0, 0);
}

// The interfaces: sysctl's list (what getifaddrs reads) and the ioctls.
static void interfaces(void) {
    static u8 list[2048];
    i32 mib[6] = {4 /* CTL_NET */, 17 /* PF_ROUTE */, 0, 0, 3 /* NET_RT_IFLIST */, 0};
    u64 need = 0, len = sizeof list;
    c6(SYS_sysctl, (i64)mib, 6, 0, (i64)&need, 0, 0);
    kv("iflist_err", e6(SYS_sysctl, (i64)mib, 6, (i64)list, (i64)&len, 0, 0));
    // One RTM_IFINFO for lo0, and an RTM_NEWADDR for each of its addresses.
    u64 infos = 0, addrs = 0, at = 0;
    while (at + 16 <= len) {
        u16 n = (u16)(list[at] | list[at + 1] << 8);
        if (list[at + 3] == 0xe)
            infos++;
        if (list[at + 3] == 0xc)
            addrs++;
        if (n == 0)
            break;
        at += n;
    }
    kv("iflist", (need == len) * 1000 + infos * 100 + addrs);
    // if_msghdr is 112 bytes; the link address after it names the interface.
    kv("iflist_lo0", list[2] == 5 && list[112 + 1] == 18 && list[112 + 5] == 3 && same((char *)list + 120, "lo0", 3));
    struct {
        char name[16];
        u8 value[16];
    } req;
    i64 s = c3(SYS_socket, AF_INET, SOCK_DGRAM, 0);
    zero(&req, sizeof req);
    req.name[0] = 'l', req.name[1] = 'o', req.name[2] = '0';
    c3(SYS_ioctl, s, 0xc0206911 /* SIOCGIFFLAGS */, (i64)&req);
    kv("ifflags", (u64)(req.value[0] | req.value[1] << 8));
    c3(SYS_ioctl, s, 0xc0206921 /* SIOCGIFADDR */, (i64)&req);
    kv("ifaddr", req.value[0] == 16 && req.value[1] == AF_INET && req.value[4] == 127 && req.value[7] == 1);
    req.name[2] = '7';
    kv("if_unknown", e3(SYS_ioctl, s, 0xc0206911, (i64)&req));
    c3(SYS_close, s, 0, 0);
}

static void be32(u8 *p, u32 v) {
    p[0] = (u8)(v >> 24), p[1] = (u8)(v >> 16), p[2] = (u8)(v >> 8), p[3] = (u8)v;
}

static u32 rd32(const u8 *p) { return (u32)p[0] << 24 | (u32)p[1] << 16 | (u32)p[2] << 8 | p[3]; }

static int readn(i64 fd, u8 *p, u64 n) {
    while (n) {
        i64 r = c3(SYS_read, fd, (i64)p, (i64)n);
        if (failed || r <= 0)
            return 0;
        p += r, n -= (u64)r;
    }
    return 1;
}

// Name resolution: the daemon libSystem asks at /var/run/mDNSResponder,
// spoken to as its client library does (a shared connection; the request's
// last byte carries a socket for its error code). This VM has no network,
// so the answer is that there is no such record.
static void resolver(void) {
    struct sockaddr_un un;
    const char *path = "/var/run/mDNSResponder";
    zero(&un, sizeof un);
    un.len = sizeof un;
    un.family = AF_UNIX;
    for (u64 i = 0; i < slen(path); i++)
        un.path[i] = path[i];
    i64 c = c3(SYS_socket, AF_UNIX, SOCK_STREAM, 0);
    kv("resolver_connect", e3(SYS_connect, c, (i64)&un, sizeof un));
    // connection_request: a bare header, answered by an error code.
    u8 h[28], code[4] = {9, 9, 9, 9};
    zero(h, sizeof h);
    be32(h, 1), be32(h + 12, 1);
    c3(SYS_write, c, (i64)h, sizeof h);
    kv("resolver_shared", readn(c, code, 4) && rd32(code) == 0);
    // query_request for an A record: the (empty) path of the error socket,
    // flags (intermediates, timeout), interface, name, type, class.
    const char *name = "nowhere.invalid";
    u8 q[96];
    zero(q, sizeof q);
    u64 n = 28;
    q[n++] = 0;
    be32(q + n, 0x11000), n += 8;
    for (u64 i = 0; i <= slen(name); i++)
        q[n++] = (u8)name[i];
    q[n + 1] = 1, q[n + 3] = 1, n += 4;
    be32(q, 1), be32(q + 4, (u32)(n - 28)), be32(q + 12, 8);
    q[16] = 0x5a, q[23] = 0xa5;
    i32 sv[2] = {-1, -1};
    c6(SYS_socketpair, AF_UNIX, SOCK_STREAM, 0, (i64)sv, 0, 0);
    c6(SYS_sendto, c, (i64)q, (i64)(n - 1), 0, 0, 0);
    struct {
        u32 len;
        i32 level, type;
        i32 fd;
    } cm = {16, SOL_SOCKET, 1 /* SCM_RIGHTS */, sv[1]};
    struct iovec iv = {(char *)q + n - 1, 1};
    struct msghdr m;
    zero(&m, sizeof m);
    m.iov = &iv;
    m.iovlen = 1;
    m.control = &cm;
    m.controllen = 16;
    c3(SYS_sendmsg, c, (i64)&m, 0);
    c3(SYS_close, sv[1], 0, 0);
    code[0] = 9;
    kv("resolver_asked", readn(sv[0], code, 4) && rd32(code) == 0);
    c3(SYS_close, sv[0], 0, 0);
    // The reply: the header (the request's context), then flags, interface,
    // error, the name, type, class, data length, time to live.
    u8 r[96];
    zero(r, sizeof r);
    int got = readn(c, r, 28) && rd32(r + 4) <= sizeof r - 28 && readn(c, r + 28, rd32(r + 4));
    kv("resolver_reply", got ? rd32(r + 12) * 1000 + (r[16] == 0x5a && r[23] == 0xa5) : 0);
    kv("resolver_error", (u64)(-(i64)(i32)rd32(r + 36)));
    kv("resolver_name", same((char *)r + 40, "nowhere.invalid.", 17) && r[58] == 1);
    c3(SYS_close, c, 0, 0);
}

int main(void) {
    char name[64];
    refusals();
    tcp();
    udp();
    local();
    interfaces();
    resolver();
    // The session's login name: launchd's until someone says otherwise.
    zero(name, sizeof name);
    c3(SYS_getlogin, (i64)name, sizeof name, 0);
    ks("getlogin", name);
    kv("setlogin", e3(SYS_setlogin, (i64) "tester", 0, 0));
    zero(name, sizeof name);
    c3(SYS_getlogin, (i64)name, sizeof name, 0);
    ks("getlogin_after", name);
    out("sockets done\n");
    return 0;
}
