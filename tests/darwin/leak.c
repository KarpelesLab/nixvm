// A program for `leaks` and `heap` to look into (tests/darwin.rs, on a Mac's
// own root): it keeps one block of 3000 bytes and loses eight of 5000, says
// so, and sleeps.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// (Kept where a scan of the process's memory finds it.)
static char *kept;

// Not inlined, and its blocks' addresses nowhere when it returns.
__attribute__((noinline)) static void lose(int n) {
    for (int i = 0; i < n; i++) {
        char *volatile p = malloc(5000);
        memset(p, 'a' + i, 5000);
        p = 0;
    }
}

// Whatever `lose` left on the stack and in the registers is written over.
__attribute__((noinline)) static long scrub(void) {
    volatile long words[512];
    long sum = 0;
    for (int i = 0; i < 512; i++)
        words[i] = i;
    for (int i = 0; i < 512; i++)
        sum += words[i];
    return sum;
}

int main(void) {
    kept = malloc(3000);
    memset(kept, 'k', 3000);
    lose(8);
    long sum = scrub();
    printf("ready %ld\n", sum);
    fflush(stdout);
    for (;;)
        pause();
}
