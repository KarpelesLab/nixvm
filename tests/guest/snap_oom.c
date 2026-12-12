// PID 1 runs the machine out of memory (tests/snapshot.rs): it touches
// page after page of an anonymous mapping bigger than the guest's RAM
// until the out-of-memory killer takes it, so a failure snapshot holds it
// on the store that wanted one page too many.
#define _GNU_SOURCE
#include <stdio.h>
#include <sys/mman.h>

int main(void) {
    size_t len = (size_t)1 << 34;
    char *p = mmap(0, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                   -1, 0);
    if (p == MAP_FAILED) {
        printf("mmap failed\n");
        return 1;
    }
    printf("ready\n");
    fflush(stdout);
    for (size_t i = 0; i < len; i += 4096)
        p[i] = 1;
    printf("survived\n");
    return 0;
}
