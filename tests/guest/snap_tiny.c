// The program in tests/fixtures/snapshot-v1.nxs: no libc, a few system calls.
// It says "start", sleeps 300 ms (the fixture was taken during the sleep),
// says "resumed" and exits 42. Built with
//   gcc -nostdlib -static -O1 -fno-stack-protector -o snap_tiny snap_tiny.c
// (see `make_fixture` in tests/snapshot.rs).
static long sys(long n, long a, long b, long c) {
    long r;
    __asm__ volatile("syscall"
                     : "=a"(r)
                     : "a"(n), "D"(a), "S"(b), "d"(c)
                     : "rcx", "r11", "memory");
    return r;
}

void _start(void) {
    static const char start[] = "start\n", resumed[] = "resumed\n";
    sys(1, 1, (long)start, sizeof start - 1);
    long ts[2] = {0, 300 * 1000 * 1000};
    while (sys(35, (long)ts, (long)ts, 0) != 0)
        ;
    sys(1, 1, (long)resumed, sizeof resumed - 1);
    sys(231, 42, 0, 0);
    for (;;)
        ;
}
