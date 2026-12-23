// Sockets through libSystem on a real macOS userland: libdispatch's read
// and write sources on them (the counts a source reports are the kernel's
// event data), a listener's source, end of file, `getifaddrs` and
// `getaddrinfo` of a name `/etc/hosts` has. One line per part, compared by
// tests/darwin.rs (signals_and_processes_run_on_a_macos_root). Built by
// the Mac's own clang; the VM has no network.

#include <arpa/inet.h>
#include <dispatch/dispatch.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static long wait_for(dispatch_semaphore_t s) {
    return dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 120 * NSEC_PER_SEC)) != 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    dispatch_queue_t q = dispatch_queue_create("net", DISPATCH_QUEUE_SERIAL);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    // (A block cannot capture an array.)
    int near = sv[0], far = sv[1];

    // A read source: fires with the bytes there are, and again, with none,
    // once the peer has closed (and would keep firing there: it is
    // cancelled at the end of the stream, as its users do).
    __block unsigned long avail = 99;
    __block long got = -1;
    __block int fired = 0;
    dispatch_source_t rs = dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, (uintptr_t)far, 0, q);
    dispatch_source_set_event_handler(rs, ^{
        char b[16];
        avail = dispatch_source_get_data(rs);
        got = read(far, b, sizeof b);
        fired++;
        if (got == 0)
            dispatch_source_cancel(rs);
        dispatch_semaphore_signal(done);
    });
    dispatch_resume(rs);
    write(near, "hello", 5);
    long late = wait_for(done);
    printf("read source fired=%d data=%lu read=%ld timeout=%ld\n", fired, avail, got, late);

    // A write source: there is room at once.
    __block unsigned long room = 0;
    dispatch_source_t ws = dispatch_source_create(DISPATCH_SOURCE_TYPE_WRITE, (uintptr_t)near, 0, q);
    dispatch_source_set_event_handler(ws, ^{
        room = dispatch_source_get_data(ws);
        dispatch_source_cancel(ws);
        dispatch_semaphore_signal(done);
    });
    dispatch_resume(ws);
    late = wait_for(done);
    printf("write source room=%d timeout=%ld\n", room > 0, late);

    close(near);
    late = wait_for(done);
    printf("eof source fired=%d read=%ld timeout=%ld\n", fired, got, late);

    // A listener's source: fires with the connections waiting.
    int l = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_len = sizeof a;
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(l, (struct sockaddr *)&a, sizeof a);
    listen(l, 5);
    socklen_t n = sizeof a;
    getsockname(l, (struct sockaddr *)&a, &n);
    __block unsigned long pending = 0;
    __block int accepted = -1;
    dispatch_source_t ls = dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, (uintptr_t)l, 0, q);
    dispatch_source_set_event_handler(ls, ^{
        pending = dispatch_source_get_data(ls);
        accepted = accept(l, NULL, NULL);
        dispatch_source_cancel(ls);
        dispatch_semaphore_signal(done);
    });
    dispatch_resume(ls);
    int c = socket(AF_INET, SOCK_STREAM, 0);
    int r = connect(c, (struct sockaddr *)&a, sizeof a);
    late = wait_for(done);
    printf("accept source connect=%d pending=%lu accepted=%d timeout=%ld\n", r, pending, accepted >= 0, late);

    // The interfaces, as getifaddrs reads them from the kernel.
    struct ifaddrs *ifs = NULL;
    int lo = 0, inet = 0, inet6 = 0;
    if (getifaddrs(&ifs) == 0) {
        for (struct ifaddrs *i = ifs; i; i = i->ifa_next) {
            if (strcmp(i->ifa_name, "lo0") || !i->ifa_addr)
                continue;
            if (i->ifa_addr->sa_family == AF_LINK)
                lo++;
            if (i->ifa_addr->sa_family == AF_INET)
                inet += ((struct sockaddr_in *)i->ifa_addr)->sin_addr.s_addr == htonl(INADDR_LOOPBACK) &&
                        ((struct sockaddr_in *)i->ifa_netmask)->sin_addr.s_addr == htonl(0xff000000);
            if (i->ifa_addr->sa_family == AF_INET6)
                inet6 += IN6_IS_ADDR_LOOPBACK(&((struct sockaddr_in6 *)i->ifa_addr)->sin6_addr);
        }
        freeifaddrs(ifs);
    }
    printf("getifaddrs lo0=%d inet=%d inet6=%d\n", lo, inet, inet6);

    // A name of /etc/hosts needs no resolver; one only a resolver has gets
    // the answer that there is none (nothing is reachable from this VM).
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    int e = getaddrinfo("localhost", "80", &hints, &res);
    int loop = e == 0 && res && ((struct sockaddr_in *)res->ai_addr)->sin_addr.s_addr == htonl(INADDR_LOOPBACK);
    printf("getaddrinfo localhost=%d loopback=%d\n", e, loop);
    if (res)
        freeaddrinfo(res);
    res = NULL;
    e = getaddrinfo("example.com", "80", &hints, &res);
    printf("getaddrinfo unreachable=%d none=%d\n", e == EAI_NONAME, res == NULL);
    puts("done");
    return 0;
}
