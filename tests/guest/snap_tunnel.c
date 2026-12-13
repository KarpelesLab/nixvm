// Two sockets that stay open while their pktkit link migrates. The test
// withholds the UDP reply until the restored guest has the same address.
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { perror(#x); return __LINE__; } } while (0)

int main(void) {
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_port = htons(443)};
    inet_pton(AF_INET, "203.0.113.7", &addr.sin_addr);
    int tcp = socket(AF_INET, SOCK_STREAM, 0), udp = socket(AF_INET, SOCK_DGRAM, 0);
    int one = 1;
    struct timeval timeout = {.tv_sec = 5};
    CHECK(setsockopt(tcp, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout) == 0);
    CHECK(setsockopt(udp, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout) == 0);
    CHECK(setsockopt(tcp, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one) == 0);
    CHECK(connect(tcp, (struct sockaddr *)&addr, sizeof addr) == 0);
    CHECK(connect(udp, (struct sockaddr *)&addr, sizeof addr) == 0);
    CHECK(write(tcp, "hi", 2) == 2);
    char b[10];
    CHECK(recv(tcp, b, 2, MSG_PEEK) == 2 && !memcmp(b, "he", 2));
    CHECK(write(tcp, "out", 3) == 3);
    CHECK(write(udp, "echo", 4) == 4);
    puts("ready");
    fflush(stdout);
    CHECK(read(udp, b, sizeof b) == 4 && !memcmp(b, "echo", 4));
    for (size_t total = 0; total < sizeof b;) {
        ssize_t n = read(tcp, b + total, sizeof b - total);
        CHECK(n > 0);
        total += n;
    }
    CHECK(!memcmp(b, "hellonext!", sizeof b));
    CHECK(write(udp, "new", 3) == 3);
    CHECK(write(tcp, "bye", 3) == 3);
    return 0;
}
