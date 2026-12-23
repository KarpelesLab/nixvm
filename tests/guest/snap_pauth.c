// Snapshot of a process with pointer-authentication keys (tests/snapshot_arm):
// an arm64 process told of them (HWCAP_PACA) signs return addresses and
// pointers with keys of its own, which its snapshot has to carry, with the
// address keys it turned off: the frames it is in when the snapshot is taken
// were signed with them, and it returns through them after the restore.
//
// Prints "ready" from the bottom of a chain of functions that sign their
// return addresses, then sleeps there; the test snapshots it during the
// sleep and restores it, and what it prints after must be what an
// uninterrupted run prints: the chain returned, the keys sign as before, a
// child that was blocked with them does too. A process not told of them
// says so (it has none to keep).
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef HWCAP_PACA
#define HWCAP_PACA (1UL << 30)
#endif
#ifndef PR_PAC_SET_ENABLED_KEYS
#define PR_PAC_SET_ENABLED_KEYS 60
#define PR_PAC_GET_ENABLED_KEYS 61
#endif

typedef uint64_t u64;

// pacia/pacib/pacda/pacdb x0, x1 and pacga x0, x0, x1, by their encodings,
// each after a landing pad for where indirect branches are checked (BTI).
u64 pac_ia(u64 p, u64 m);
u64 pac_ib(u64 p, u64 m);
u64 pac_da(u64 p, u64 m);
u64 pac_db(u64 p, u64 m);
u64 pac_ga(u64 v, u64 m);
__asm__(".text\n"
        ".macro fn name, word\n"
        ".globl \\name\n"
        ".type \\name, %function\n"
        "\\name:\n"
        "    .inst 0xd503245f\n" // bti c
        "    .inst \\word\n"
        "    ret\n"
        ".endm\n"
        "fn pac_ia, 0xdac10020\n"
        "fn pac_ib, 0xdac10420\n"
        "fn pac_da, 0xdac10820\n"
        "fn pac_db, 0xdac10c20\n"
        "fn pac_ga, 0x9ac13000\n");

typedef u64 (*op)(u64, u64);
static const op PAC[4] = {pac_ia, pac_ib, pac_da, pac_db};

// What the four address keys and the generic one make of a few pointers.
#define N 8
static void sign_all(u64 out[4 * N + 1]) {
    for (int k = 0; k < 4; k++)
        for (int i = 0; i < N; i++)
            out[k * N + i] = PAC[k](0x0000123456780000UL + (u64)i * 0x1010, 0x9e3779b97f4a7c15UL * (u64)(i + 1));
    out[4 * N] = pac_ga(0x1234, 0x5678);
}

// How many of the address keys sign at all.
static int signing(const u64 s[4 * N + 1]) {
    int n = 0;
    for (int k = 0; k < 4; k++) {
        int any = 0;
        for (int i = 0; i < N; i++)
            any |= s[k * N + i] != 0x0000123456780000UL + (u64)i * 0x1010;
        n += any;
    }
    return n;
}

static void nap(void) {
    struct timespec req = {0, 400 * 1000 * 1000};
    while (nanosleep(&req, &req) != 0)
        ;
}

// A chain of frames with signed return addresses, asleep at its bottom.
__attribute__((target("branch-protection=pac-ret"), noinline)) static u64 deep(u64 n) {
    if (n == 0) {
        printf("ready\n");
        fflush(stdout);
        nap();
        return 1;
    }
    return deep(n - 1) + n;
}

int main(void) {
    if (!(getauxval(AT_HWCAP) & HWCAP_PACA)) {
        printf("ready\n");
        fflush(stdout);
        nap();
        printf("no keys\n");
        return 7;
    }
    // One key off, for the snapshot to keep off.
    prctl(PR_PAC_SET_ENABLED_KEYS, 1UL << 2, 0UL, 0UL, 0UL);
    u64 before[4 * N + 1], after[4 * N + 1];
    sign_all(before);

    int to_child[2];
    if (pipe(to_child) != 0)
        return 90;
    pid_t child = fork();
    if (child == 0) {
        close(to_child[1]);
        char b;
        read(to_child[0], &b, 1);
        u64 mine[4 * N + 1];
        sign_all(mine);
        printf("child: same=%d signing=%d enabled=%#x\n", !memcmp(mine, before, sizeof mine), signing(mine),
               prctl(PR_PAC_GET_ENABLED_KEYS, 0UL, 0UL, 0UL, 0UL));
        fflush(stdout);
        _exit(5);
    }
    close(to_child[0]);

    u64 sum = deep(40);
    sign_all(after);
    printf("returned=%d same=%d signing=%d enabled=%#x\n", sum == 821, !memcmp(after, before, sizeof after),
           signing(after), prctl(PR_PAC_GET_ENABLED_KEYS, 0UL, 0UL, 0UL, 0UL));
    fflush(stdout);
    write(to_child[1], "x", 1);
    int st = 0;
    waitpid(child, &st, 0);
    printf("child exited %d\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    return 7;
}
