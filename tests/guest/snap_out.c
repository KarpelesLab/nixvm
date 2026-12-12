// Writes to a host stdout that isn't being read (tests/snapshot.rs): with
// O_NONBLOCK, as much as the buffer takes and then EAGAIN, with poll not
// saying POLLOUT; then a blocking write that waits for the host. A
// snapshot taken meanwhile holds what the host hadn't taken; restored, it
// all comes out, in order, once.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static char chunk[1000];

int main(void) {
    write(1, "start\n", 6);
    int fl = fcntl(1, F_GETFL);
    fcntl(1, F_SETFL, fl | O_NONBLOCK);
    long total = 0;
    int i = 0;
    // (Byte j of what's taken is 'a' + j / 1000 % 26: a short write takes
    // the start of its chunk, and the next one fails.)
    for (; i < 1000; i++) {
        memset(chunk, 'a' + i % 26, sizeof chunk);
        ssize_t n = write(1, chunk, sizeof chunk);
        if (n < 0)
            break;
        total += n;
        if (n < (ssize_t)sizeof chunk) {
            errno = 0;
            if (write(1, chunk, 1) < 0)
                break;
            total = -1; // (it took more after a short write)
            break;
        }
    }
    int eagain = errno == EAGAIN;
    struct pollfd p = {.fd = 1, .events = POLLOUT};
    int ready = poll(&p, 1, 0);
    int nb = (fcntl(1, F_GETFL) & O_NONBLOCK) != 0;
    fcntl(1, F_SETFL, fl);
    // A blocking write bigger than the whole buffer: it waits for the host.
    static char big[100000];
    for (int k = 0; k < (int)sizeof big; k++)
        big[k] = '0' + k % 10;
    ssize_t w = write(1, big, sizeof big);
    char line[160];
    int len = snprintf(line, sizeof line, "\nnonblocking: took %ld eagain %d poll %d nb %d; blocking: %zd\n",
                       total, eagain, ready, nb, w);
    write(1, line, len);
    return 0;
}
