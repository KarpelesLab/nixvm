/* Writes and sends larger than what takes them, vectors, and buffers that
 * are not all there, as Linux's pipe.c, af_unix.c, udp.c, socket.c and
 * iov_iter.c have them:
 *
 * - a blocking write, writev or sendmsg of more than a megabyte to a pipe, a
 *   unix stream pair and a loopback TCP connection arrives whole and in
 *   order, each byte once, and answers its whole length;
 * - readv takes what is there and doesn't wait to fill a later buffer;
 * - a vector is refused as import_iovec refuses it (a length below zero and
 *   more than 1024 entries are EINVAL, EMSGSIZE for sendmsg's count), before
 *   any of it is written, and sendmsg and recvmsg look at the descriptor
 *   before the header (ENOTSOCK, EBADF);
 * - a datagram longer than its socket takes is EMSGSIZE, on unix datagram
 *   and seqpacket sockets (the send buffer) and on UDP (65507 bytes), and one
 *   that can't all be read is EFAULT and not queued;
 * - a pipe write from a buffer whose tail is unmapped answers what came
 *   before it, EFAULT when that is nothing;
 * - a writer that blocked partway when the last reader goes gets what it
 *   wrote, with SIGPIPE for a pipe and without for a unix stream socket,
 *   and the next write is EPIPE with the signal;
 * - a write interrupted partway by a handler with SA_RESTART answers what it
 *   wrote instead of starting again;
 * - a stream send of no bytes carries no descriptors;
 * - received descriptors stop at RLIMIT_NOFILE: the rest are dropped and
 *   the message is marked MSG_CTRUNC. */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)

static volatile sig_atomic_t sigpipes, alarms;
static void on_pipe(int s) { (void)s; sigpipes++; }
static void on_alarm(int s) { (void)s; alarms++; }

/* The stream's byte at offset `i`: no repeat or loss of a run keeps it. */
static unsigned char at(size_t i) { return (unsigned char)(i * 131 + (i >> 8) * 7 + (i >> 16)); }

enum { PIPE, UNIX, TCP, KINDS };

/* A connected pair: `p[0]` reads what `p[1]` writes. */
static void pair(int kind, int p[2])
{
  if (kind == PIPE) {
    CHECK(pipe(p) == 0);
  } else if (kind == UNIX) {
    int s[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, s) == 0);
    p[0] = s[0];
    p[1] = s[1];
  } else {
    int l = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t al = sizeof a;
    CHECK(l >= 0 && bind(l, (void *)&a, sizeof a) == 0 && listen(l, 1) == 0);
    CHECK(getsockname(l, (void *)&a, &al) == 0);
    p[1] = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(p[1] >= 0 && connect(p[1], (void *)&a, sizeof a) == 0);
    p[0] = accept(l, 0, 0);
    CHECK(p[0] >= 0);
    close(l);
  }
}

/* A child that reads `rfd` to its end and exits 0 if that was the stream's
 * first `total` bytes. */
static pid_t reader(int rfd, int wfd, size_t total)
{
  pid_t pid = fork();
  CHECK(pid >= 0);
  if (pid)
    return pid;
  close(wfd);
  static unsigned char in[70001];
  size_t got = 0;
  for (;;) {
    ssize_t n = read(rfd, in, sizeof in);
    if (n < 0)
      _exit(2);
    if (n == 0)
      break;
    for (ssize_t i = 0; i < n; i++)
      if (in[i] != at(got + i))
        _exit(3);
    got += n;
  }
  _exit(got == total ? 0 : 4);
}

static void reaped_ok(pid_t pid)
{
  int st;
  CHECK(waitpid(pid, &st, 0) == pid);
  if (!WIFEXITED(st) || WEXITSTATUS(st)) {
    printf("FAIL: the reader saw a wrong stream (status %#x)\n", st);
    exit(1);
  }
}

#define BIG (1200001)

static void large_writes_arrive_whole(void)
{
  unsigned char *buf = malloc(BIG);
  for (size_t i = 0; i < BIG; i++)
    buf[i] = at(i);
  for (int kind = 0; kind < KINDS; kind++) {
    for (int how = 0; how < 3; how++) {
      if (how == 2 && kind == PIPE)
        continue;
      int p[2];
      pair(kind, p);
      pid_t pid = reader(p[0], p[1], BIG);
      close(p[0]);
      /* Three buffers, the middle one a byte: more than a pipe or a socket
       * buffer holds, so the call waits partway, more than once. */
      struct iovec v[3] = {{buf, 300000}, {buf + 300000, 1}, {buf + 300001, BIG - 300001}};
      struct msghdr m = {.msg_iov = v, .msg_iovlen = 3};
      ssize_t n = how == 0 ? write(p[1], buf, BIG)
                : how == 1 ? writev(p[1], v, 3)
                           : sendmsg(p[1], &m, 0);
      if (n != BIG) {
        printf("FAIL: kind %d how %d wrote %ld of %d (errno %d)\n", kind, how, (long)n, BIG, errno);
        exit(1);
      }
      close(p[1]);
      reaped_ok(pid);
    }
  }
  free(buf);
}

static void readv_takes_what_is_there(void)
{
  for (int kind = 0; kind < KINDS; kind++) {
    int p[2];
    char a[10], b[10];
    struct iovec v[2] = {{a, 10}, {b, 10}};
    pair(kind, p);
    CHECK(write(p[1], "0123456789", 10) == 10);
    /* The first buffer's worth is there: nothing waits for the second. */
    CHECK(readv(p[0], v, 2) == 10);
    CHECK(!memcmp(a, "0123456789", 10));
    CHECK(write(p[1], "abcdefghijklmno", 15) == 15);
    CHECK(readv(p[0], v, 2) == 15);
    CHECK(!memcmp(a, "abcdefghij", 10) && !memcmp(b, "klmno", 5));
    struct pollfd pf = {p[0], POLLIN, 0};
    CHECK(poll(&pf, 1, 0) == 0);
    close(p[0]);
    close(p[1]);
  }
}

static int readable(int fd)
{
  struct pollfd pf = {fd, POLLIN, 0};
  return poll(&pf, 1, 0) == 1 && (pf.revents & POLLIN);
}

static void vectors_are_refused_whole(void)
{
  int p[2], s[2];
  char buf[16] = "abcdefghijklmnop";
  static struct iovec many[1025];
  CHECK(pipe(p) == 0 && socketpair(AF_UNIX, SOCK_STREAM, 0, s) == 0);
  /* A length below zero, after one that is fine: nothing is written. */
  struct iovec v[2] = {{buf, 4}, {buf, (size_t)-1}};
  struct msghdr m = {.msg_iov = v, .msg_iovlen = 2};
  errno = 0;
  CHECK(writev(p[1], v, 2) == -1 && errno == EINVAL);
  CHECK(readv(p[0], v, 2) == -1 && errno == EINVAL);
  CHECK(writev(s[1], v, 2) == -1 && errno == EINVAL);
  CHECK(sendmsg(s[1], &m, 0) == -1 && errno == EINVAL);
  CHECK(recvmsg(s[0], &m, MSG_DONTWAIT) == -1 && errno == EINVAL);
  CHECK(!readable(p[0]) && !readable(s[0]));
  /* More entries than UIO_MAXIOV. */
  for (int i = 0; i < 1025; i++)
    many[i] = (struct iovec){buf, 1};
  CHECK(writev(p[1], many, 1025) == -1 && errno == EINVAL);
  CHECK(readv(p[0], many, 1025) == -1 && errno == EINVAL);
  m.msg_iov = many;
  m.msg_iovlen = 1025;
  CHECK(sendmsg(s[1], &m, 0) == -1 && errno == EMSGSIZE);
  CHECK(recvmsg(s[0], &m, MSG_DONTWAIT) == -1 && errno == EMSGSIZE);
  CHECK(writev(p[1], many, 1024) == 1024);
  CHECK(readable(p[0]) && !readable(s[0]));
  /* A buffer that isn't there, after one that is: EFAULT, nothing written
   * (a socket queues none of a piece it couldn't copy whole, a pipe no
   * page it couldn't fill). */
  struct iovec bad[2] = {{buf, 4}, {(void *)8, 4}};
  CHECK(writev(s[1], bad, 2) == -1 && errno == EFAULT);
  CHECK(!readable(s[0]));
  int q[2];
  CHECK(pipe(q) == 0);
  CHECK(writev(q[1], bad, 2) == -1 && errno == EFAULT);
  CHECK(!readable(q[0]));
  close(q[0]);
  close(q[1]);
  /* The descriptor before the header (the raw calls: a C library may read
   * the header itself). */
#ifdef SYS_sendmsg
  CHECK(syscall(SYS_sendmsg, p[1], 8L, 0) == -1 && errno == ENOTSOCK);
  CHECK(syscall(SYS_recvmsg, p[0], 8L, 0) == -1 && errno == ENOTSOCK);
  CHECK(syscall(SYS_sendmsg, 1000, 8L, 0) == -1 && errno == EBADF);
  CHECK(syscall(SYS_recvmsg, 1000, 8L, 0) == -1 && errno == EBADF);
  CHECK(syscall(SYS_sendmsg, s[1], 8L, 0) == -1 && errno == EFAULT);
  CHECK(syscall(SYS_recvmsg, s[0], 8L, MSG_DONTWAIT) == -1 && errno == EFAULT);
#endif
  close(p[0]);
  close(p[1]);
  close(s[0]);
  close(s[1]);
}

/* Two pages and one after them that isn't mapped. */
static char *two_pages(void)
{
  long page = sysconf(_SC_PAGESIZE);
  char *m = mmap(0, 3 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  CHECK(m != MAP_FAILED);
  CHECK(munmap(m + 2 * page, page) == 0);
  memset(m, 'q', 2 * page);
  return m;
}

static void datagrams_are_whole_or_not_sent(void)
{
  long page = sysconf(_SC_PAGESIZE);
  char *edge = two_pages();
  static char big[300000];
  int s[2], sndbuf;
  socklen_t sl = sizeof sndbuf;
  /* A unix datagram: no longer than the send buffer takes. */
  CHECK(socketpair(AF_UNIX, SOCK_DGRAM, 0, s) == 0);
  CHECK(getsockopt(s[1], SOL_SOCKET, SO_SNDBUF, &sndbuf, &sl) == 0 && sndbuf >= 4608);
  CHECK(sndbuf < (int)sizeof big);
  CHECK(send(s[1], big, sndbuf, MSG_DONTWAIT) == -1 && errno == EMSGSIZE);
  CHECK(send(s[1], big, sizeof big, MSG_DONTWAIT) == -1 && errno == EMSGSIZE);
  /* One whose end can't be read: EFAULT, and nothing of it is queued. */
  CHECK(send(s[1], edge + page, 2 * page, MSG_DONTWAIT) == -1 && errno == EFAULT);
  CHECK(!readable(s[0]));
  CHECK(send(s[1], edge + page, page, MSG_DONTWAIT) == page);
  CHECK(recv(s[0], big, sizeof big, MSG_DONTWAIT) == page);
  close(s[0]);
  close(s[1]);
  /* A seqpacket message: the same. */
  CHECK(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, s) == 0);
  CHECK(send(s[1], big, sizeof big, MSG_DONTWAIT) == -1 && errno == EMSGSIZE);
  CHECK(send(s[1], edge + page, 2 * page, MSG_DONTWAIT) == -1 && errno == EFAULT);
  CHECK(!readable(s[0]));
  CHECK(send(s[1], big, 3000, MSG_DONTWAIT) == 3000);
  CHECK(recv(s[0], big, sizeof big, MSG_DONTWAIT) == 3000);
  /* Empty messages are messages, and fill the queue like any other: a
   * sender that doesn't wait is told so before long. */
  int sent = 0;
  while (sent < 100000 && send(s[1], big, 0, MSG_DONTWAIT) == 0)
    sent++;
  CHECK(sent > 0 && sent < 100000 && errno == EAGAIN);
  CHECK(recv(s[0], big, sizeof big, MSG_DONTWAIT) == 0);
  close(s[0]);
  close(s[1]);
  /* UDP: 65507 bytes fit an IPv4 datagram, one more doesn't. */
  int u = socket(AF_INET, SOCK_DGRAM, 0), r = socket(AF_INET, SOCK_DGRAM, 0);
  struct sockaddr_in a = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
  socklen_t al = sizeof a;
  CHECK(u >= 0 && r >= 0 && bind(r, (void *)&a, sizeof a) == 0);
  CHECK(getsockname(r, (void *)&a, &al) == 0);
  /* (With nowhere to send to, that is said after the length is looked at.) */
  CHECK(send(u, big, 70000, 0) == -1 && errno == EMSGSIZE);
  CHECK(send(u, big, 10, 0) == -1 && errno == EDESTADDRREQ);
  CHECK(sendto(u, big, 65508, 0, (void *)&a, sizeof a) == -1 && errno == EMSGSIZE);
  CHECK(sendto(u, big, sizeof big, 0, (void *)&a, sizeof a) == -1 && errno == EMSGSIZE);
  CHECK(connect(u, (void *)&a, sizeof a) == 0);
  CHECK(send(u, big, 65508, 0) == -1 && errno == EMSGSIZE);
  CHECK(write(u, big, 70000) == -1 && errno == EMSGSIZE);
  CHECK(!readable(r));
  CHECK(send(u, big, 1200, 0) == 1200);
  CHECK(recv(r, big, sizeof big, 0) == 1200);
  close(u);
  close(r);
  munmap(edge, 2 * page);
}

static void a_pipe_write_stops_at_a_buffer_that_ends(void)
{
  long page = sysconf(_SC_PAGESIZE);
  char *edge = two_pages();
  static char in[65536];
  int p[2];
  CHECK(pipe(p) == 0);
  /* What can be read is written, a short count. */
  CHECK(write(p[1], edge, 3 * page) == 2 * page);
  CHECK(read(p[0], in, sizeof in) == 2 * page);
  /* A vector whose second buffer isn't all there. */
  struct iovec v[2] = {{edge, page}, {edge + page, 2 * page}};
  CHECK(writev(p[1], v, 2) == 2 * page);
  CHECK(read(p[0], in, sizeof in) == 2 * page);
  /* A pipe is filled a page at a time, and a page that can't be filled
   * isn't written: from 100 bytes into the buffer, the second page's worth
   * runs into the end. */
  CHECK(write(p[1], edge + 100, 3 * page - 100) == page);
  CHECK(read(p[0], in, sizeof in) == page);
  /* None of it: EFAULT, and nothing in the pipe. */
  CHECK(write(p[1], edge + 2 * page, page) == -1 && errno == EFAULT);
  CHECK(!readable(p[0]));
  close(p[0]);
  close(p[1]);
  munmap(edge, 2 * page);
}

struct closer {
  int fd;
  int ms;
};

static void *close_later(void *arg)
{
  struct closer *c = arg;
  usleep(c->ms * 1000);
  close(c->fd);
  return 0;
}

static void a_reader_gone_partway(void)
{
  static char buf[600000];
  struct sigaction sa = {.sa_handler = on_pipe};
  CHECK(sigaction(SIGPIPE, &sa, 0) == 0);
  for (int kind = PIPE; kind <= UNIX; kind++) {
    int p[2];
    pthread_t t;
    pair(kind, p);
    struct closer c = {p[0], 150};
    sigpipes = 0;
    CHECK(pthread_create(&t, 0, close_later, &c) == 0);
    /* More than is taken with nobody reading: the writer waits, and the
     * read end closes under it. */
    ssize_t n = write(p[1], buf, sizeof buf);
    pthread_join(t, 0);
    if (n <= 0 || n >= (ssize_t)sizeof buf) {
      printf("FAIL: kind %d: a write cut off by the reader's close answered %ld (errno %d)\n",
             kind, (long)n, errno);
      exit(1);
    }
    /* What it wrote, and for a pipe the signal too; a unix stream socket
     * keeps the signal for a send that moved nothing. */
    CHECK(sigpipes == (kind == PIPE ? 1 : 0));
    sigpipes = 0;
    CHECK(write(p[1], buf, 1) == -1 && errno == EPIPE);
    CHECK(sigpipes == 1);
    if (kind == UNIX) {
      CHECK(send(p[1], buf, 1, MSG_NOSIGNAL) == -1 && errno == EPIPE);
      CHECK(sigpipes == 1);
    }
    close(p[1]);
  }
  signal(SIGPIPE, SIG_DFL);
}

static void a_write_interrupted_partway(void)
{
  static char buf[600000];
  struct sigaction sa = {.sa_handler = on_alarm, .sa_flags = SA_RESTART};
  CHECK(sigaction(SIGALRM, &sa, 0) == 0);
  for (int kind = PIPE; kind <= UNIX; kind++) {
    int p[2];
    pair(kind, p);
    alarms = 0;
    struct itimerval it = {.it_value = {0, 150000}};
    CHECK(setitimer(ITIMER_REAL, &it, 0) == 0);
    /* Restarting is for a call that did nothing yet: this one wrote what
     * fit before it waited, and says so. */
    ssize_t n = write(p[1], buf, sizeof buf);
    if (n <= 0 || n >= (ssize_t)sizeof buf || alarms != 1) {
      printf("FAIL: kind %d: an interrupted write answered %ld (errno %d, %d alarms)\n", kind,
             (long)n, errno, (int)alarms);
      exit(1);
    }
    /* And the handler's own writes are theirs: nothing of what the
     * interrupted one had counted is taken off them. */
    int q[2];
    CHECK(pipe(q) == 0);
    CHECK(write(q[1], "abc", 3) == 3);
    char in[8];
    CHECK(read(q[0], in, sizeof in) == 3 && !memcmp(in, "abc", 3));
    close(q[0]);
    close(q[1]);
    close(p[0]);
    close(p[1]);
  }
  signal(SIGALRM, SIG_DFL);
}

/* Send `len` bytes with `n` descriptors on `s`. */
static ssize_t send_fds(int s, const void *data, size_t len, const int *fds, int n)
{
  static char cbuf[CMSG_SPACE(16 * sizeof(int))];
  struct iovec io = {(void *)data, len};
  struct msghdr m = {.msg_iov = &io, .msg_iovlen = 1};
  memset(cbuf, 0, sizeof cbuf);
  m.msg_control = cbuf;
  m.msg_controllen = CMSG_SPACE(n * sizeof(int));
  struct cmsghdr *c = CMSG_FIRSTHDR(&m);
  c->cmsg_level = SOL_SOCKET;
  c->cmsg_type = SCM_RIGHTS;
  c->cmsg_len = CMSG_LEN(n * sizeof(int));
  memcpy(CMSG_DATA(c), fds, n * sizeof(int));
  return sendmsg(s, &m, 0);
}

/* Receive on `s`: the bytes' count, the descriptors into `fds` (their
 * number into `*n`) and the message's flags. */
static ssize_t recv_fds(int s, int *fds, int *n, int *flags)
{
  static char cbuf[CMSG_SPACE(16 * sizeof(int))];
  char data[16];
  struct iovec io = {data, sizeof data};
  struct msghdr m = {.msg_iov = &io, .msg_iovlen = 1, .msg_control = cbuf,
                     .msg_controllen = sizeof cbuf};
  ssize_t r = recvmsg(s, &m, MSG_DONTWAIT);
  *n = 0;
  *flags = m.msg_flags;
  for (struct cmsghdr *c = CMSG_FIRSTHDR(&m); r >= 0 && c; c = CMSG_NXTHDR(&m, c))
    if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
      *n = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
      memcpy(fds, CMSG_DATA(c), *n * sizeof(int));
    }
  return r;
}

static void descriptors_in_flight(void)
{
  int s[2], got[16], n, flags;
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, s) == 0);
  /* A stream send of no bytes queues nothing, its descriptors included. */
  int one[1] = {s[0]};
  CHECK(send_fds(s[1], "", 0, one, 1) == 0);
  CHECK(!readable(s[0]));
  CHECK(send(s[1], "x", 1, 0) == 1);
  CHECK(recv_fds(s[0], got, &n, &flags) == 1 && n == 0 && !(flags & MSG_CTRUNC));
  /* Four descriptors for a receiver with room for two more: it gets two,
   * the others are closed, and the message says it was cut short. */
  int four[4] = {s[0], s[0], s[0], s[0]};
  CHECK(send_fds(s[1], "y", 1, four, 4) == 1);
  int top = dup(s[0]);
  CHECK(top >= 0);
  close(top);
  struct rlimit old, lim;
  CHECK(getrlimit(RLIMIT_NOFILE, &old) == 0);
  lim = old;
  lim.rlim_cur = top + 2;
  CHECK(setrlimit(RLIMIT_NOFILE, &lim) == 0);
  CHECK(recv_fds(s[0], got, &n, &flags) == 1);
  CHECK(setrlimit(RLIMIT_NOFILE, &old) == 0);
  CHECK(n == 2 && (flags & MSG_CTRUNC));
  CHECK(got[0] == top && got[1] == top + 1);
  close(got[0]);
  close(got[1]);
  /* Nothing is left of the message. */
  CHECK(recv_fds(s[0], got, &n, &flags) == -1 && errno == EAGAIN);
  close(s[0]);
  close(s[1]);
}

int main(void)
{
  large_writes_arrive_whole();
  readv_takes_what_is_there();
  vectors_are_refused_whole();
  datagrams_are_whole_or_not_sent();
  a_pipe_write_stops_at_a_buffer_that_ends();
  a_reader_gone_partway();
  a_write_interrupted_partway();
  descriptors_in_flight();
  printf("PASS\n");
  return 0;
}
