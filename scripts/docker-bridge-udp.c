/* Offline guest UDP echo check for docker-in-nixvm.sh --bridge.
 * The server runs in the container. The client checks the payload and
 * the source address of the response after Docker's reverse translation. */
#include <arpa/inet.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>

static int serve(int fd) {
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_port = htons(18081)};
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0)
        return -1;
    for (;;) {
        char data[256];
        socklen_t len = sizeof(addr);
        ssize_t n = recvfrom(fd, data, sizeof(data), 0, (struct sockaddr *)&addr, &len);
        if (n < 0 || sendto(fd, data, n, 0, (struct sockaddr *)&addr, len) != n)
            return -1;
    }
}

static int verify(int fd) {
    const char data[] = "published";
    struct sockaddr_in target = {.sin_family = AF_INET, .sin_port = htons(19001)};
    target.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (sendto(fd, data, sizeof(data), 0, (struct sockaddr *)&target, sizeof(target)) != sizeof(data))
        return -1;
    struct pollfd p = {.fd = fd, .events = POLLIN};
    if (poll(&p, 1, 5000) <= 0) {
        fputs("No reply on published UDP port\n", stderr);
        return 1;
    }
    char reply[256];
    struct sockaddr_in peer;
    socklen_t len = sizeof(peer);
    ssize_t n = recvfrom(fd, reply, sizeof(reply), 0, (struct sockaddr *)&peer, &len);
    if (n != sizeof(data) || memcmp(data, reply, sizeof(data)) ||
        peer.sin_addr.s_addr != target.sin_addr.s_addr || peer.sin_port != target.sin_port) {
        fputs("Wrong UDP payload or reply address\n", stderr);
        return 1;
    }
    puts("UDP echo from 127.0.0.1:19001");
    return 0;
}

int main(int argc, char **argv) {
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    int result = fd < 0 ? -1 : (argc == 2 && !strcmp(argv[1], "serve") ? serve(fd) : verify(fd));
    if (result < 0)
        perror("UDP echo");
    return result != 0;
}
