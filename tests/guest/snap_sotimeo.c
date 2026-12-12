// Socket calls blocked with a timeout (SO_RCVTIMEO, SO_SNDTIMEO) across a
// snapshot (tests/snapshot.rs): a recv on an idle UDP socket and a send on
// a full stream socket, each with 2 s, are 1 s into their wait when the
// snapshot is taken. Restored, each carries on to the same time left: they
// time out (EAGAIN) 2 s after they started on the machine's clock, not
// sooner and not 2 s after the restore.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static int udp, sv[2];
static long recv_ms, send_ms;
static int recv_eagain, send_eagain;

static long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static void *receiver(void *arg) {
    (void)arg;
    char b[16];
    long t0 = now_ms();
    ssize_t n = recv(udp, b, sizeof b, 0);
    recv_ms = now_ms() - t0;
    recv_eagain = n < 0 && errno == EAGAIN;
    return NULL;
}

static void *sender(void *arg) {
    (void)arg;
    static char b[4096];
    long t0 = now_ms();
    ssize_t n = send(sv[0], b, sizeof b, 0);
    send_ms = now_ms() - t0;
    send_eagain = n < 0 && errno == EAGAIN;
    return NULL;
}

int main(void) {
    struct timeval tv = {2, 0};
    udp = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(udp, (struct sockaddr *)&a, sizeof a);
    setsockopt(udp, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);

    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    int fl = fcntl(sv[0], F_GETFL);
    fcntl(sv[0], F_SETFL, fl | O_NONBLOCK);
    static char fill[4096];
    while (send(sv[0], fill, sizeof fill, 0) > 0)
        ;
    fcntl(sv[0], F_SETFL, fl);
    setsockopt(sv[0], SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);

    pthread_t r, s;
    pthread_create(&r, NULL, receiver, NULL);
    pthread_create(&s, NULL, sender, NULL);
    struct timespec t = {1, 0};
    nanosleep(&t, NULL);
    printf("ready\n");
    fflush(stdout);
    pthread_join(r, NULL);
    pthread_join(s, NULL);
    // On time: 2 s, give or take a slow backend; a wait started over at the
    // restore would take about 3 s.
    printf("recv: eagain %d on time %d\nsend: eagain %d on time %d\n", recv_eagain,
           recv_ms >= 2000 && recv_ms < 2600, send_eagain, send_ms >= 2000 && send_ms < 2600);
    return 0;
}
