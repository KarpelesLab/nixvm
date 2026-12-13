// A guest with ZERO_MB MiB of memory it touched but left (mostly) zero — one
// page in 64 holds a byte — and RANDOM_MB MiB of random bytes
// (tests/snapshot.rs: snapshot sizes and times, and a restore into too
// little memory). Prints "ready", sleeps, then checks it all.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <time.h>

#ifndef ZERO_MB
#define ZERO_MB 1024
#endif
#ifndef RANDOM_MB
#define RANDOM_MB 256
#endif

int main(void) {
    size_t zn = (size_t)ZERO_MB << 20, rn = (size_t)RANDOM_MB << 20;
    unsigned char *z = mmap(0, zn ? zn : 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    unsigned long *r = mmap(0, rn, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (z == MAP_FAILED || r == MAP_FAILED)
        return 90;
    memset(z, 0, zn);
    for (size_t i = 0; i < zn; i += 64 * 4096)
        z[i] = (unsigned char)(i >> 18);
    // Fill the same number of incompressible pages without interpreting
    // millions of rounds of a PRNG before the host can take its snapshot.
    for (size_t i = 0; i < rn;) {
        size_t n = rn - i < (1UL << 20) ? rn - i : (1UL << 20);
        ssize_t got = getrandom((unsigned char *)r + i, n, 0);
        if (got <= 0)
            return 91;
        i += (size_t)got;
    }
    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 200 * 1000 * 1000};
    nanosleep(&req, NULL);
    unsigned long sum = 0;
    for (size_t i = 0; i < zn; i += 4096)
        sum = sum * 31 + z[i];
    for (size_t i = 0; i < rn / 8; i++)
        sum ^= r[i] + i;
    printf("sum %lx\n", sum);
    return 0;
}
