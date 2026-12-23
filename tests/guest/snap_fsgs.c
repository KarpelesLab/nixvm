// The FS and GS bases across a snapshot (tests/snapshot.rs). A process told
// of FSGSBASE writes both itself, and the snapshot is taken while it sleeps
// in a system call it made with FS somewhere the kernel never put it: a
// restore that gave it back the kernel's record of the thread pointer, or a
// GS base of 0, shows in what it reads afterwards. One not told of it (the
// portable CPU model) sets GS with arch_prctl and sleeps the same way. The
// output is the same either way, so a restore on another backend compares.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <sys/auxv.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define HWCAP2_FSGSBASE_BIT (1UL << 1)
#define ARCH_SET_GS 0x1001
#define ARCH_GET_FS 0x1003
#define ARCH_GET_GS 0x1004

static uint64_t area[2] = {0x1122334455667788, 0x99aabbccddeeff00};
// A stand-in for the thread block.
static uint64_t block[64];

static uint64_t get_base(int code) {
    uint64_t v = 0xdead;
    syscall(SYS_arch_prctl, code, &v);
    return v;
}

// `nanosleep(req)` with FS at `alt`, and the FS base afterwards; nothing of
// libc runs while the thread pointer is away.
static uint64_t sleep_with_fs(uint64_t alt, const struct timespec *req) {
    register uint64_t to __asm__("r13") = alt;
    register uint64_t seen __asm__("r14");
    long ret;
    __asm__ volatile(
        ".byte 0xf3,0x49,0x0f,0xae,0xc4\n" // rdfsbase %r12
        ".byte 0xf3,0x49,0x0f,0xae,0xd5\n" // wrfsbase %r13
        "syscall\n"
        ".byte 0xf3,0x49,0x0f,0xae,0xc6\n" // rdfsbase %r14
        ".byte 0xf3,0x49,0x0f,0xae,0xd4\n" // wrfsbase %r12
        : "=a"(ret), "=r"(seen)
        : "a"((long)SYS_nanosleep), "D"(req), "S"(0L), "r"(to)
        : "rcx", "r11", "r12", "memory");
    return seen;
}

int main(void) {
    int told = (getauxval(AT_HWCAP2) & HWCAP2_FSGSBASE_BIT) != 0;
    struct timespec req = {0, 300 * 1000 * 1000};
    uint64_t fs = get_base(ARCH_GET_FS), word = 0;
    int fs_kept, gs_kept;

    setvbuf(stdout, NULL, _IONBF, 0);
    if (told) {
        __asm__ volatile(".byte 0xf3,0x48,0x0f,0xae,0xd8" : : "a"(&area[1])); // wrgsbase %rax
        printf("ready\n");
        fs_kept = sleep_with_fs((uint64_t)block, &req) == (uint64_t)block;
    } else {
        syscall(SYS_arch_prctl, ARCH_SET_GS, &area[1]);
        printf("ready\n");
        nanosleep(&req, NULL);
        fs_kept = 1;
    }
    fs_kept = fs_kept && get_base(ARCH_GET_FS) == fs && *(uint64_t *)fs == fs;
    gs_kept = get_base(ARCH_GET_GS) == (uint64_t)&area[1];
    __asm__ volatile("mov %%gs:0, %0" : "=r"(word));
    printf("fs kept: %d, gs kept: %d, at gs: %llx\n", fs_kept, gs_kept, (unsigned long long)word);
    return 0;
}
