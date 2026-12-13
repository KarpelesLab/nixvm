// Open descriptors on both the data disk and the root's persistent upper.
// Read each back after restore, then advance both to this branch's value.
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/statfs.h>
#include <unistd.h>

int main(void) {
    int data = open("/data/value", O_RDWR | O_CREAT | O_TRUNC, 0600);
    int upper = open("/value", O_RDWR | O_CREAT | O_TRUNC, 0600);
    struct statfs sb;
    if (data < 0 || upper < 0 || fstatfs(data, &sb) || sb.f_type != 0xef53
        || sb.f_bsize * sb.f_blocks != 16 * 1024 * 1024)
        return 1;
    if (write(data, "a", 1) != 1 || write(upper, "a", 1) != 1 || fsync(data))
        return 2;
    puts("ready");
    fflush(stdout);
    char in, old;
    if (read(0, &in, 1) != 1) return 3;
    if (pread(data, &old, 1, 0) != 1 || old != 'a'
        || pread(upper, &old, 1, 0) != 1 || old != 'a')
        return 4;
    if (pwrite(data, &in, 1, 0) != 1 || pwrite(upper, &in, 1, 0) != 1)
        return 5;
    sync();
    return 0;
}
