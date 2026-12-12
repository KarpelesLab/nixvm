// PID 1 dies of a fault (tests/snapshot.rs): a child asleep, a file in
// /tmp, then a store to an unmapped address (0x1234), so a failure
// snapshot holds PID 1 on the faulting instruction. Restored, it faults
// again and dies of SIGSEGV.
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

int main(void) {
    if (fork() == 0) {
        pause();
        _exit(0);
    }
    int fd = open("/tmp/fault.txt", O_CREAT | O_WRONLY | O_TRUNC, 0644);
    write(fd, "before the fault\n", 17);
    close(fd);
    printf("ready\n");
    fflush(stdout);
    *(volatile int *)0x1234 = 7;
    printf("survived\n");
    return 0;
}
