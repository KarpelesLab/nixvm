// Used by scripts/benchmark-updates.py. Neither end of the TCP connection
// can reconnect. Check guest RAM and a sparse file after every takeover.
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <assert.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

static void send_number(int fd, uint64_t n) {
    assert(send(fd, &n, sizeof n, 0) == sizeof n);
}

static uint64_t receive_number(int fd) {
    uint64_t n;
    assert(recv(fd, &n, sizeof n, MSG_WAITALL) == sizeof n);
    return n;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    size_t pages = strtoull(argv[1], NULL, 10) * 256;
    assert(pages);
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr = { .sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK) };
    socklen_t len = sizeof addr;
    assert(!bind(listener, (struct sockaddr *)&addr, len));
    assert(!getsockname(listener, (struct sockaddr *)&addr, &len));
    assert(!listen(listener, 1));
    pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        close(listener);
        int client = socket(AF_INET, SOCK_STREAM, 0);
        assert(!connect(client, (struct sockaddr *)&addr, len));
        for (uint64_t i = 1;; i++) {
            uint64_t n = receive_number(client);
            if (!n) _exit(0);
            assert(i == n);
            send_number(client, ~n);
        }
    }
    // A separate reader keeps host stdin off the busy TCP path. The VM
    // may conservatively report a host stream readable before input arrives.
    int commands[2];
    assert(!pipe(commands));
    pid_t reader = fork();
    assert(reader >= 0);
    if (!reader) {
        close(listener);
        close(commands[0]);
        char cmd;
        do {
            assert(read(0, &cmd, 1) == 1);
            assert(write(commands[1], &cmd, 1) == 1);
        } while (cmd != 'q');
        _exit(0);
    }
    close(commands[1]);
    int fd = accept(listener, NULL, NULL);
    assert(fd >= 0);
    close(listener);
    uint64_t *mem = mmap(NULL, 4096 * pages, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(mem != MAP_FAILED);
    for (size_t i = 0; i < pages; i++) mem[i * 512] = ~i;
    int file = open("/tmp/update-counter", O_RDWR | O_EXCL | O_CREAT, 0600);
    assert(file >= 0);
    uint64_t last = 0;
    const off_t offset = 8 << 20;
    assert(pwrite(file, &last, sizeof last, offset) == sizeof last);
    puts("Ready for updates");
    fflush(stdout);
    for (uint64_t i = 1;; i++) {
        send_number(fd, i);
        assert(receive_number(fd) == ~i);
        size_t page = i % pages;
        assert(mem[page * 512] == ~page);
        mem[page * 512 + 1] = i;
        if (i % 16) continue;
        struct pollfd p = { .fd = commands[0], .events = POLLIN };
        int ready = poll(&p, 1, 0);
        assert(ready >= 0);
        if (!ready) continue;
        char cmd;
        assert(read(commands[0], &cmd, 1) == 1);
        uint64_t stored;
        assert(pread(file, &stored, sizeof stored, offset) == sizeof stored && stored == last);
        last = i;
        assert(pwrite(file, &last, sizeof last, offset) == sizeof last);
        if (cmd == 'q') {
            for (size_t j = 0; j < pages; j++) {
                assert(mem[j * 512] == ~j);
                uint64_t expected = j > i ? 0 : j + pages * ((i - j) / pages);
                assert(mem[j * 512 + 1] == expected);
            }
            break;
        }
        assert(cmd == 'p');
        printf("round %lu\n", (unsigned long)i);
        fflush(stdout);
    }
    send_number(fd, 0);
    int status;
    assert(waitpid(child, &status, 0) == child && status == 0);
    assert(waitpid(reader, &status, 0) == reader && status == 0);
    puts("load verified");
    return 0;
}
