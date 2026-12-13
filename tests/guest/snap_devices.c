// A cgroup device policy whose loader closed its program fd, plus one
// still held in a descriptor for attachment after restore.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/bpf.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#define CHECK(test) do { if (!(test)) { perror(#test); exit(1); } } while (0)

static int policy(const uint64_t *code, unsigned int count) {
    union bpf_attr attr = {.prog_type = BPF_PROG_TYPE_CGROUP_DEVICE, .insn_cnt = count,
                           .insns = (uintptr_t)code, .license = (uintptr_t)"GPL"};
    int fd = syscall(SYS_bpf, BPF_PROG_LOAD, &attr, sizeof attr);
    CHECK(fd >= 0);
    return fd;
}

static void attach(int dir, int fd) {
    union bpf_attr attr = {.target_fd = dir, .attach_bpf_fd = fd,
                           .attach_type = BPF_CGROUP_DEVICE, .attach_flags = BPF_F_ALLOW_MULTI};
    CHECK(!syscall(SYS_bpf, BPF_PROG_ATTACH, &attr, sizeof attr));
}

static void check_access(void) {
    int fd = open("/dev/null", O_RDONLY);
    CHECK(fd >= 0);
    close(fd);
    CHECK(open("/dev/null", O_WRONLY) < 0 && errno == EPERM);
    CHECK(open("/dev/zero", O_RDONLY) < 0 && errno == EPERM);
}

int main(int argc, char **argv) {
    // runc's device policy format. Allow reading character device 1:3,
    // then deny everything else. An explicit child rule can only narrow it.
    static const uint64_t read_null[] = {
        0x1261, 0x0000ffff00000254, 0x1361, 0x0000001000000374, 0x41461, 0x81561,
        0x0000000200070255, 0x31bc, 0x0000000200000154, 0x4315d,
        0x0000000100030455, 0x0000000300020555, 0x00000001000000b4, 0x95, 0xb4, 0x95,
    };
    static const uint64_t deny[] = {0xb4, 0x95};
    int root_only = argc > 1;
    CHECK(!mkdir("/tmp/cg", 0755));
    CHECK(!mount("none", "/tmp/cg", "cgroup2", 0, 0));
    if (!root_only) {
        CHECK(!mkdir("/tmp/cg/box", 0755));
        CHECK(!mkdir("/tmp/cg/box/leaf", 0755));
        int procs = open("/tmp/cg/box/leaf/cgroup.procs", O_WRONLY);
        CHECK(procs >= 0 && write(procs, "0", 1) == 1);
        close(procs);
    }
    int dir = open(root_only ? "/tmp/cg" : "/tmp/cg/box", O_DIRECTORY | O_RDONLY);
    int fd = policy(read_null, sizeof read_null / sizeof *read_null);
    attach(dir, fd);
    close(fd);
    close(dir);
    int pending = root_only ? -1 : policy(deny, 2);
    check_access();
    puts("ready");
    fflush(stdout);
    usleep(300000);
    check_access();
    if (!root_only) {
        CHECK(fcntl(pending, F_GETFD) == FD_CLOEXEC);
        int leaf = open("/tmp/cg/box/leaf", O_DIRECTORY | O_RDONLY);
        attach(leaf, pending);
        close(pending);
        CHECK(open("/dev/null", O_RDONLY) < 0 && errno == EPERM);
    }
    puts("device policy preserved");
    return 0;
}
