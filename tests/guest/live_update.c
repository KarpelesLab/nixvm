// Test egress maps this address to one loopback TCP listener. Each round
// trips on the same connection, including after a failed handoff.
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

int main(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in dest = {.sin_family = AF_INET, .sin_port = htons(443)};
    inet_pton(AF_INET, "203.0.113.7", &dest.sin_addr);
    if (connect(fd, (struct sockaddr *)&dest, sizeof dest))
        return 1;
    if (write(fd, "!", 1) != 1)
        return 2;
    for (char c = 'a'; c <= 'c'; ++c) {
        char input;
        if (read(fd, &input, 1) != 1 || input != c)
            return 3;
        ++input;
        if (write(fd, &input, 1) != 1)
            return 4;
    }
    return 0;
}
