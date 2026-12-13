#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdio.h>
#include <stddef.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/vfs.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
static int fails;
#define CHECK(c, ...) do { int ok_ = (c); printf("%s: ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); puts(""); fflush(stdout); if (!ok_) fails++; } while (0)
static struct sockaddr_in in4(int port) { struct sockaddr_in a = {0}; a.sin_family = AF_INET; a.sin_port = htons(port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); return a; }
static int unix_addr(struct sockaddr_un *u, const char *name, int abs) { memset(u, 0, sizeof *u); u->sun_family = AF_UNIX; int n = strlen(name); if (abs) { memcpy(u->sun_path + 1, name, n); return offsetof(struct sockaddr_un, sun_path) + 1 + n; } strcpy(u->sun_path, name); return sizeof *u; }
#include <stddef.h>
static void lo_up(void) {} /* on real Linux see below */
#include <net/if.h>
#include <sys/ioctl.h>
#include <linux/netlink.h>
#include <linux/rtnetlink.h>
static void bring_lo_up(void) { int s = socket(AF_INET, SOCK_DGRAM, 0); struct ifreq r = {0}; strcpy(r.ifr_name, "lo"); ioctl(s, SIOCGIFFLAGS, &r); r.ifr_flags |= IFF_UP; ioctl(s, SIOCSIFFLAGS, &r); close(s); }

/* Return the kernel's acknowledgement for a route socket's own lo. */
static int route_lo(int fd, int up) {
  struct { struct nlmsghdr h; struct ifinfomsg i; } req = {
    .h = {sizeof req, RTM_NEWLINK, NLM_F_REQUEST | NLM_F_ACK, 1, 0},
    .i = {.ifi_index = 1, .ifi_flags = up ? IFF_UP : 0, .ifi_change = IFF_UP}
  };
  struct { struct nlmsghdr h; struct nlmsgerr e; char rest[128]; } reply;
  if (send(fd, &req, sizeof req, 0) != sizeof req ||
      recv(fd, &reply, sizeof reply, MSG_DONTWAIT) < NLMSG_LENGTH(sizeof(struct nlmsgerr)) ||
      reply.h.nlmsg_type != NLMSG_ERROR) return -1;
  return -reply.e.error;
}

static void network_permissions(void) {
  int parent = socket(AF_NETLINK, SOCK_RAW, NETLINK_ROUTE);
  CHECK(parent >= 0, "route socket in original network namespace");
  CHECK(!setresuid(65534, 65534, 65534), "drop privileges");
  CHECK(socket(AF_INET, SOCK_RAW, IPPROTO_ICMP) < 0 && errno == EPERM,
        "raw ICMP requires CAP_NET_RAW");
  CHECK(!unshare(CLONE_NEWUSER), "new user namespace");
  CHECK(socket(AF_INET6, SOCK_RAW, IPPROTO_ICMPV6) < 0 && errno == EPERM,
        "new user namespace cannot open raw sockets on its parent's network");
  CHECK(!unshare(CLONE_NEWNET), "new network owned by new user namespace");
  int raw = socket(AF_INET, SOCK_RAW, IPPROTO_ICMP);
  CHECK(raw >= 0, "raw ICMP allowed in owned network namespace");
  close(raw);
  int local = socket(AF_NETLINK, SOCK_RAW, NETLINK_ROUTE);
  CHECK(!route_lo(local, 1), "bring up the new network's loopback");
  CHECK(route_lo(parent, 1) == EPERM, "inherited route socket checks its own namespace");
  int udp = socket(AF_INET, SOCK_DGRAM, 0);
  struct sockaddr_in peer = in4(7231);
  CHECK(!connect(udp, (void *)&peer, sizeof peer), "connect UDP on loopback");
  CHECK(!route_lo(local, 0), "lower the owned loopback");
  CHECK(write(udp, "x", 1) < 0 && errno == ENETUNREACH, "connected UDP observes lo down");
  CHECK(!route_lo(local, 1) && write(udp, "x", 1) == 1, "same UDP socket observes lo up again");
}

int main(void) {
  pid_t test = fork();
  if (!test) { network_permissions(); _exit(fails); }
  int status;
  CHECK(test > 0 && waitpid(test, &status, 0) == test && !status, "network capability scope");
  int proc = open("/proc", O_PATH | O_DIRECTORY);
  struct statfs fs;
  CHECK(proc >= 0 && !fstatfs(proc, &fs) && fs.f_type == 0x9fa0, "proc directory fd reports PROC_SUPER_MAGIC");
  close(proc);
  char name[96];
  snprintf(name, sizeof name, "/proc/self/task/%ld/ns/net", syscall(SYS_gettid));
  int thread = open(name, O_RDONLY | O_CLOEXEC);
  CHECK(thread >= 0 && fcntl(thread, F_GETFD) == FD_CLOEXEC && !setns(thread, CLONE_NEWNET), "thread namespace handle");
  close(thread);
  snprintf(name, sizeof name, "/proc/99999/task/%ld/ns/net", syscall(SYS_gettid));
  CHECK(open(name, O_RDONLY) == -1 && errno == ENOENT, "reject incorrect thread group");
  int srv = socket(AF_INET, SOCK_STREAM, 0), one = 1; struct sockaddr_in a = in4(7200); CHECK(!bind(srv, (void *)&a, sizeof a) && !listen(srv, 8), "listener in the first namespace");
  int u = socket(AF_INET, SOCK_DGRAM, 0); struct sockaddr_in ua = in4(7201); bind(u, (void *)&ua, sizeof ua);
  struct sockaddr_un au; int alen = unix_addr(&au, "abs-sock", 1); int us = socket(AF_UNIX, SOCK_STREAM, 0); CHECK(!bind(us, (void *)&au, alen) && !listen(us, 8), "abstract unix listener");
  unlink("/tmp/nsp"); struct sockaddr_un pu; int plen = unix_addr(&pu, "/tmp/nsp", 0); int ps = socket(AF_UNIX, SOCK_STREAM, 0); CHECK(!bind(ps, (void *)&pu, plen) && !listen(ps, 8), "path unix listener");
  int sp[2]; socketpair(AF_UNIX, SOCK_STREAM, 0, sp);
  int keep = open("/proc/self/ns/net", O_RDONLY); CHECK(keep >= 0, "keep a handle on the first namespace");
  /* Pin a different network namespace, then reopen it after its creator exits. */
  const char *pin = "/tmp/ns-net-pin";
  close(open(pin, O_CREAT | O_WRONLY, 0600));
  pid_t maker = fork();
  if (!maker) {
    if (unshare(CLONE_NEWNET)) _exit(1);
    _exit(mount("/proc/self/ns/net", pin, NULL, MS_BIND, NULL) != 0);
  }
  int result;
  CHECK(maker > 0 && waitpid(maker, &result, 0) == maker && result == 0, "bind a network namespace");
  int pinned = open(pin, O_RDONLY | O_CLOEXEC);
  struct stat initial, other, joined;
  CHECK(pinned >= 0 && !fstatfs(pinned, &fs) && fs.f_type == 0x6e736673, "nsfs identity");
  CHECK(!fstat(keep, &initial) && !fstat(pinned, &other) && other.st_ino != initial.st_ino, "pinned namespace survives creator exit");
  CHECK(!umount2(pin, MNT_DETACH) && !unlink(pin), "release namespace mount");
  CHECK(!setns(pinned, CLONE_NEWNET) && !stat("/proc/self/ns/net", &joined) && joined.st_ino == other.st_ino, "join by descriptor after unmount");
  CHECK(!setns(keep, CLONE_NEWNET), "return to the original network namespace");
  close(pinned);
  int p[2]; pipe(p); fflush(stdout); pid_t c = fork();
  if (!c) {
    CHECK(!unshare(CLONE_NEWNET), "unshare net");
    { /* A new namespace's lo starts down, as on Linux. */
      int q = socket(AF_INET, SOCK_DGRAM, 0); struct ifreq r = {0}; strcpy(r.ifr_name, "lo"); CHECK(!ioctl(q, SIOCGIFFLAGS, &r) && !(r.ifr_flags & IFF_UP) && (r.ifr_flags & IFF_LOOPBACK), "lo starts down (%#x)", r.ifr_flags);
      int s = socket(AF_INET, SOCK_STREAM, 0); errno = 0; CHECK(connect(s, (void *)&a, sizeof a) < 0 && errno == ENETUNREACH, "connect to 127.0.0.1 with lo down: ENETUNREACH (%d)", errno);
      errno = 0; CHECK(sendto(q, "x", 1, 0, (void *)&ua, sizeof ua) < 0 && errno == ENETUNREACH, "UDP to 127.0.0.1: ENETUNREACH (%d)", errno);
      struct sockaddr_in6 l6 = {0}; l6.sin6_family = AF_INET6; l6.sin6_port = htons(7200); l6.sin6_addr = in6addr_loopback; int s6 = socket(AF_INET6, SOCK_STREAM, 0); errno = 0;
      CHECK(connect(s6, (void *)&l6, sizeof l6) < 0 && errno == EADDRNOTAVAIL, "connect to ::1: EADDRNOTAVAIL (%d)", errno);
      struct ifconf ic = {0}; char buf[400]; ic.ifc_len = sizeof buf; ic.ifc_buf = buf; ioctl(q, SIOCGIFCONF, &ic); CHECK(ic.ifc_len == 0, "and has no address yet (%d)", ic.ifc_len);
      bring_lo_up(); CHECK(!ioctl(q, SIOCGIFFLAGS, &r) && (r.ifr_flags & IFF_UP), "SIOCSIFFLAGS brings it up (%#x)", r.ifr_flags);
      close(q); close(s); close(s6); }
    int s = socket(AF_INET, SOCK_STREAM, 0); errno = 0; CHECK(connect(s, (void *)&a, sizeof a) < 0 && errno == ECONNREFUSED, "the listener isn't here: ECONNREFUSED (%d)", errno);
    int s2 = socket(AF_INET, SOCK_STREAM, 0); CHECK(!bind(s2, (void *)&a, sizeof a) && !listen(s2, 8), "the same port is free here");
    int c2 = socket(AF_INET, SOCK_STREAM, 0); CHECK(!connect(c2, (void *)&a, sizeof a), "and loopback works inside"); int acc = accept(s2, 0, 0); write(c2, "hi", 2); char b[3] = {0}; read(acc, b, 2); CHECK(!strcmp(b, "hi"), "data flows inside");
    int ud = socket(AF_INET, SOCK_DGRAM, 0); CHECK(!bind(ud, (void *)&ua, sizeof ua), "UDP port free here"); int uc = socket(AF_INET, SOCK_DGRAM, 0); sendto(uc, "in", 2, 0, (void *)&ua, sizeof ua); char ub[3] = {0}; CHECK(recv(ud, ub, 2, MSG_DONTWAIT) == 2 && !strcmp(ub, "in"), "UDP stays inside");
    int cu = socket(AF_UNIX, SOCK_STREAM, 0); errno = 0; CHECK(connect(cu, (void *)&au, alen) < 0 && errno == ECONNREFUSED, "abstract name isn't here (%d)", errno);
    int bu = socket(AF_UNIX, SOCK_STREAM, 0); CHECK(!bind(bu, (void *)&au, alen), "the abstract name is free here");
    int cp = socket(AF_UNIX, SOCK_STREAM, 0); CHECK(!connect(cp, (void *)&pu, plen), "a path name is a file: it still connects");
    CHECK(write(sp[0], "x", 1) == 1, "an old socket keeps working across namespaces");
    /* Unroutable from here. */
    struct sockaddr_in far = {0}; far.sin_family = AF_INET; far.sin_port = htons(80); inet_pton(AF_INET, "192.0.2.1", &far.sin_addr); int fs = socket(AF_INET, SOCK_STREAM, 0); errno = 0; CHECK(connect(fs, (void *)&far, sizeof far) < 0 && errno == ENETUNREACH, "no route out (%d)", errno);
    /* And back. */
    CHECK(!setns(keep, CLONE_NEWNET), "setns back"); int b1 = socket(AF_INET, SOCK_STREAM, 0); CHECK(!connect(b1, (void *)&a, sizeof a), "a new socket now reaches the first namespace"); CHECK(listen(s2, 8) == 0, "the inner one is still inner");
    _exit(fails);
  }
  int st; waitpid(c, &st, 0); fails += WIFEXITED(st) ? WEXITSTATUS(st) : 1;
  char x; CHECK(read(sp[1], &x, 1) == 1 && x == 'x', "socketpair crossed the namespace boundary");
  /* First namespace's ports are untouched. */
  int t = socket(AF_INET, SOCK_STREAM, 0); CHECK(bind(t, (void *)&a, sizeof a) < 0 && errno == EADDRINUSE, "first namespace still holds its port");
  puts(fails ? "SOME FAILED" : "PASS"); return fails != 0;
}
