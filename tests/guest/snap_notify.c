// Seccomp user notification across a snapshot (tests/snapshot.rs). The
// main process supervises three children, each under its own
// SECCOMP_FILTER_FLAG_NEW_LISTENER filter (it notifies `setpriority`, and
// a `read` of descriptor 100). At `ready`, where the snapshot is taken:
//   * child 1 (a WAIT_KILLABLE_RECV filter) has a thread whose `read` the
//     supervisor let through (SECCOMP_USER_NOTIF_FLAG_CONTINUE), blocked on
//     an empty pipe; a thread whose notification the supervisor has
//     received and not answered; a thread whose notification nobody has
//     received;
//   * a supervisor thread is blocked in SECCOMP_IOCTL_NOTIF_RECV on child
//     2's listener, which has nothing to say yet;
//   * child 3's listener descriptor is in flight on a socket (SCM_RIGHTS),
//     not received yet.
// Afterwards a signal sent to the thread whose notification was received
// must wait for the answer; the answer goes through; the notification
// nobody had received is received and answered with an error; the pipe is
// written, which ends the `read` (with no second notification for it); the
// blocked RECV gets child 2's call, gives it a descriptor
// (SECCOMP_IOCTL_NOTIF_ADDFD) and answers; child 3's listener is taken off
// the socket and answers its call; and once child 1 is gone its listener
// says so. Every line printed is what Linux prints with no snapshot.
#define _GNU_SOURCE
#include <errno.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV
#define SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV (1UL << 5)
#endif
#ifndef SECCOMP_USER_NOTIF_FLAG_CONTINUE
#define SECCOMP_USER_NOTIF_FLAG_CONTINUE 1
#endif

// (The ioctls by number and the structs by hand: older headers lack ADDFD.)
struct notif {
    unsigned long long id;
    unsigned pid, flags;
    struct seccomp_data data;
};
struct notif_resp {
    unsigned long long id;
    long long val;
    int error;
    unsigned flags;
};
struct notif_addfd {
    unsigned long long id;
    unsigned flags, srcfd, newfd, newfd_flags;
};
#define NOTIF_RECV _IOWR('!', 0, struct notif)
#define NOTIF_SEND _IOWR('!', 1, struct notif_resp)
#define NOTIF_ID_VALID _IOW('!', 2, unsigned long long)
#define NOTIF_ADDFD _IOW('!', 3, struct notif_addfd)

struct shared {
    volatile int step, c3_sent, usr1;
    volatile long a_ret, b_ret, c_read, c2_ret, c2_write, c3_ret;
    volatile int a_errno, b_errno;
    volatile char c_byte;
};
static struct shared *shm;
static int rp[2];  // The pipe child 1's notified `read` blocks on.
static int wp2[2]; // The pipe whose write end child 2 is given.
static int l2;
static volatile int s2_entered;
static char s2_line[96];

static void sleep_ms(long ms) {
    struct timespec t = {ms / 1000, (ms % 1000) * 1000000};
    while (nanosleep(&t, &t) != 0)
        ;
}

static void wait_step(int n) {
    while (shm->step < n)
        sleep_ms(1);
}

static void send_fd(int sock, int fd) {
    char c = 'f', buf[CMSG_SPACE(sizeof(int))];
    struct iovec iov = {&c, 1};
    struct msghdr m = {0};
    m.msg_iov = &iov;
    m.msg_iovlen = 1;
    m.msg_control = buf;
    m.msg_controllen = sizeof buf;
    struct cmsghdr *h = CMSG_FIRSTHDR(&m);
    h->cmsg_level = SOL_SOCKET;
    h->cmsg_type = SCM_RIGHTS;
    h->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(h), &fd, sizeof(int));
    if (sendmsg(sock, &m, 0) != 1)
        _exit(70);
}

static int recv_fd(int sock) {
    char c, buf[CMSG_SPACE(sizeof(int))];
    struct iovec iov = {&c, 1};
    struct msghdr m = {0};
    m.msg_iov = &iov;
    m.msg_iovlen = 1;
    m.msg_control = buf;
    m.msg_controllen = sizeof buf;
    if (recvmsg(sock, &m, 0) != 1)
        return -1;
    struct cmsghdr *h = CMSG_FIRSTHDR(&m);
    int fd = -1;
    if (h && h->cmsg_type == SCM_RIGHTS)
        memcpy(&fd, CMSG_DATA(h), sizeof(int));
    return fd;
}

// Install the filter and hand its listener to the supervisor over `sock`.
static void install(int sock, unsigned long flags) {
    struct sock_filter f[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_setpriority, 3, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_read, 0, 3),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[0])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, 100, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_USER_NOTIF),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog prog = {sizeof f / sizeof f[0], f};
    prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    int l = syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER,
                    SECCOMP_FILTER_FLAG_NEW_LISTENER | flags, &prog);
    if (l < 0)
        _exit(71);
    send_fd(sock, l);
    close(l);
}

static void on_usr1(int sig) {
    (void)sig;
    shm->usr1 = 1;
}

static void *c1_read(void *a) {
    (void)a;
    char c = 0;
    shm->c_read = read(100, &c, 1);
    shm->c_byte = c;
    return 0;
}

static void *c1_a(void *a) {
    (void)a;
    wait_step(1);
    errno = 0;
    shm->a_ret = syscall(SYS_setpriority, 0x1111, 1, 0);
    shm->a_errno = errno;
    return 0;
}

static void *c1_b(void *a) {
    (void)a;
    wait_step(2);
    errno = 0;
    shm->b_ret = syscall(SYS_setpriority, 0x2222, 2, 0);
    shm->b_errno = errno;
    return 0;
}

static int child1(int sock) {
    install(sock, SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV);
    if (dup2(rp[0], 100) != 100)
        return 72;
    struct sigaction sa = {0};
    sa.sa_handler = on_usr1;
    sigaction(SIGUSR1, &sa, 0);
    pthread_t t[3];
    pthread_create(&t[0], 0, c1_read, 0);
    pthread_create(&t[1], 0, c1_a, 0);
    pthread_create(&t[2], 0, c1_b, 0);
    for (int i = 0; i < 3; i++)
        pthread_join(t[i], 0);
    return 0;
}

static int child2(int sock) {
    install(sock, 0);
    wait_step(3);
    // The answer is the number of the descriptor the supervisor added.
    long fd = syscall(SYS_setpriority, 0x3333, 3, 0);
    shm->c2_ret = fd;
    shm->c2_write = write(fd, "c2 hi", 5);
    return 0;
}

static int child3(int sock) {
    install(sock, 0);
    shm->c3_sent = 1;
    wait_step(4);
    shm->c3_ret = syscall(SYS_setpriority, 0x4444, 4, 0);
    return 0;
}

static int notif_recv(int l, struct notif *n) {
    memset(n, 0, sizeof *n);
    return ioctl(l, NOTIF_RECV, n);
}

static int notif_send(int l, unsigned long long id, long long val, int error, unsigned flags) {
    struct notif_resp r = {id, val, error, flags};
    return ioctl(l, NOTIF_SEND, &r);
}

static int wait_in(int l, int ms) {
    struct pollfd p = {l, POLLIN, 0};
    int r = poll(&p, 1, ms);
    return r > 0 && (p.revents & POLLIN);
}

// The supervisor's second thread: blocked in RECV on child 2's listener
// until the child makes its call, which it gives a descriptor and answers.
static void *s2(void *a) {
    (void)a;
    struct notif n;
    s2_entered = 1;
    int r = notif_recv(l2, &n);
    struct notif_addfd add = {n.id, 0, wp2[1], 0, 0};
    int fd = ioctl(l2, NOTIF_ADDFD, &add);
    int s = notif_send(l2, n.id, fd, 0, 0);
    snprintf(s2_line, sizeof s2_line, "S2: recv=%d arg=%#llx addfd_ok=%d send=%d", r,
             (unsigned long long)n.data.args[0], fd >= 0, s);
    return 0;
}

static int exit_of(pid_t pid) {
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

int main(void) {
    shm = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    int sp[3][2];
    if (shm == MAP_FAILED || pipe(rp) || pipe(wp2))
        return 90;
    pid_t kid[3];
    int (*fns[3])(int) = {child1, child2, child3};
    for (int i = 0; i < 3; i++) {
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sp[i]))
            return 91;
        kid[i] = fork();
        if (kid[i] == 0) {
            close(sp[i][0]);
            _exit(fns[i](sp[i][1]));
        }
        close(sp[i][1]);
    }
    int l1 = recv_fd(sp[0][0]);
    l2 = recv_fd(sp[1][0]);
    if (l1 < 0 || l2 < 0)
        return 92;
    pthread_t t2;
    pthread_create(&t2, 0, s2, 0);

    // Child 1's `read`: let through, to block on the pipe.
    struct notif n;
    if (!wait_in(l1, -1) || notif_recv(l1, &n) != 0)
        return 93;
    if (n.data.nr != __NR_read || n.data.args[0] != 100)
        return 94;
    if (notif_send(l1, n.id, 0, 0, SECCOMP_USER_NOTIF_FLAG_CONTINUE) != 0)
        return 95;
    unsigned long long id_read = n.id;
    // Its first `setpriority`: received, not answered.
    shm->step = 1;
    struct notif a;
    if (!wait_in(l1, -1) || notif_recv(l1, &a) != 0 || a.data.args[0] != 0x1111)
        return 96;
    // Its second: not even received.
    shm->step = 2;
    if (!wait_in(l1, -1))
        return 97;
    while (!shm->c3_sent || !s2_entered)
        sleep_ms(1);
    sleep_ms(150);
    printf("ready\n");
    fflush(stdout);
    // (Time for the snapshot to be taken with all of that in flight.)
    sleep_ms(300);

    // A signal for the thread whose notification was received waits for
    // the answer (WAIT_KILLABLE_RECV): the notification stays valid.
    syscall(SYS_tgkill, kid[0], a.pid, SIGUSR1);
    sleep_ms(50);
    int valid = ioctl(l1, NOTIF_ID_VALID, &a.id);
    printf("A: valid=%d send=%d\n", valid, notif_send(l1, a.id, 111, 0, 0));

    struct notif b;
    int r = notif_recv(l1, &b);
    printf("B: recv=%d nr_ok=%d arg=%#llx distinct=%d send=%d\n", r, b.data.nr == __NR_setpriority,
           (unsigned long long)b.data.args[0], b.id != a.id && b.id != id_read,
           notif_send(l1, b.id, 0, -77, 0));

    // The `read` let through ends with the byte, and isn't notified again.
    write(rp[1], "x", 1);
    printf("C: extra=%d\n", wait_in(l1, 300));

    shm->step = 3;
    pthread_join(t2, 0);
    char buf[16] = {0};
    long got = read(wp2[0], buf, 5);
    printf("%s\nADDFD: %ld %s\n", s2_line, got, buf);

    // Child 3's listener comes off the socket.
    int l3 = recv_fd(sp[2][0]);
    shm->step = 4;
    struct notif c;
    r = l3 < 0 ? -2 : notif_recv(l3, &c);
    printf("L3: recv=%d arg=%#llx send=%d\n", r, (unsigned long long)c.data.args[0],
           notif_send(l3, c.id, 333, 0, 0));

    int e1 = exit_of(kid[0]), e2 = exit_of(kid[1]), e3 = exit_of(kid[2]);
    printf("c1: a=%ld/%d b=%ld/%d read=%ld %c usr1=%d exit=%d\n", shm->a_ret, shm->a_errno,
           shm->b_ret, shm->b_errno, shm->c_read, shm->c_byte, shm->usr1, e1);
    printf("c2: ret_is_fd=%d write=%ld exit=%d\n", shm->c2_ret >= 0, shm->c2_write, e2);
    printf("c3: ret=%ld exit=%d\n", shm->c3_ret, e3);
    // With child 1 gone nobody is under its filter: the listener hangs up.
    struct pollfd p = {l1, POLLIN, 0};
    poll(&p, 1, 0);
    r = notif_recv(l1, &n);
    printf("hup=%d recv=%s\n", (p.revents & POLLHUP) != 0,
           r < 0 && errno == ENOENT ? "ENOENT" : "other");
    return 0;
}
