// CPUs and memory changing under a running guest, as its embedder changes
// them (`nixvm::resources`): what the guest sees of them, and that a
// multithreaded workload keeps computing right through it.
//
// Not a stand-alone Linux program: `tests/resize.rs` runs it in a VM booted
// with 1 of 4 possible CPUs and 256 MiB of up to 1 GiB, and changes them at
// each phase. The guest writes `/work/ready-N` when it's at phase N, the host
// changes the VM and writes `/work/go-N`, and the guest checks what it sees.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#include <time.h>
#include <unistd.h>

#define WORKERS 4
#define MAX_CPUS 4
#define MIB (1024ull * 1024)

// What the host sets at each phase (see `tests/resize.rs`).
static const struct {
    int cpus;
    unsigned long long mem;
} PLAN[] = {
    {1, 256 * MIB}, {4, 512 * MIB}, {2, 384 * MIB}, {3, 256 * MIB}, {1, 256 * MIB},
};
#define PHASES (int)(sizeof PLAN / sizeof PLAN[0])

static int failures;
#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            printf("FAIL phase %d: ", phase);                                   \
            printf(__VA_ARGS__);                                                \
            printf("\n");                                                       \
            fflush(stdout);                                                     \
            failures++;                                                         \
        }                                                                       \
    } while (0)

static atomic_ulong progress[WORKERS];
static atomic_int last_cpu[WORKERS];
static atomic_int tids[WORKERS];
static atomic_int wrong;
static atomic_int stop;
static uint64_t expect[WORKERS];

static uint64_t work(uint64_t x) {
    for (int i = 0; i < 20000; i++) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
    }
    return x;
}

static int getcpu_now(void) {
    unsigned cpu = 0;
    if (syscall(SYS_getcpu, &cpu, NULL, NULL) != 0)
        return -1;
    return (int)cpu;
}

static void *worker(void *arg) {
    int id = (int)(intptr_t)arg;
    tids[id] = (int)syscall(SYS_gettid);
    while (!stop) {
        if (work(id + 1) != expect[id])
            wrong++;
        last_cpu[id] = getcpu_now();
        progress[id]++;
    }
    return NULL;
}

static char *slurp(const char *path) {
    static char buf[65536];
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return NULL;
    ssize_t n, len = 0;
    while ((n = read(fd, buf + len, sizeof buf - 1 - len)) > 0)
        len += n;
    close(fd);
    buf[len] = 0;
    return buf;
}

static int count_lines(const char *text, const char *prefix, int digit) {
    int n = 0;
    size_t len = strlen(prefix);
    for (const char *l = text; l && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL) {
        if (strncmp(l, prefix, len) == 0 && (!digit || (l[len] >= '0' && l[len] <= '9')))
            n++;
    }
    return n;
}

static void cpu_list(int n, char *out) {
    if (n <= 1)
        strcpy(out, "0\n");
    else
        sprintf(out, "0-%d\n", n - 1);
}

static void touch(const char *path) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0)
        close(fd);
}

static int wait_for(const char *path) {
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        if (access(path, F_OK) == 0)
            return 0;
        usleep(1000);
        clock_gettime(CLOCK_MONOTONIC, &t);
        if (t.tv_sec - t0.tv_sec > 900)
            return -1;
    }
}

// Wait for every worker to make some progress after now.
static void let_workers_run(int phase) {
    unsigned long seen[WORKERS];
    for (int i = 0; i < WORKERS; i++)
        seen[i] = progress[i];
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        clock_gettime(CLOCK_MONOTONIC, &t);
        if (t.tv_sec - t0.tv_sec > 300)
            break;
        int all = 1;
        for (int i = 0; i < WORKERS; i++)
            all &= progress[i] >= seen[i] + 3;
        if (all)
            return;
        usleep(1000);
    }
    CHECK(0, "the workers stopped making progress");
}

static void check(int phase) {
    int cpus = PLAN[phase].cpus;
    unsigned long long mem = PLAN[phase].mem;
    char want[32], all[32];
    cpu_list(cpus, want);
    cpu_list(MAX_CPUS, all);

    long onln = sysconf(_SC_NPROCESSORS_ONLN);
    CHECK(onln == cpus, "_SC_NPROCESSORS_ONLN %ld, want %d", onln, cpus);
#ifdef __GLIBC__
    // glibc reads cpu/possible; musl counts the affinity mask, as for ONLN.
    long conf = sysconf(_SC_NPROCESSORS_CONF);
    CHECK(conf == MAX_CPUS, "_SC_NPROCESSORS_CONF %ld, want %d", conf, MAX_CPUS);
#endif
    cpu_set_t set;
    CHECK(sched_getaffinity(0, sizeof set, &set) == 0, "sched_getaffinity: %s", strerror(errno));
    CHECK(CPU_COUNT(&set) == cpus, "affinity has %d CPUs, want %d", CPU_COUNT(&set), cpus);
    char *s = slurp("/sys/devices/system/cpu/online");
    CHECK(s && strcmp(s, want) == 0, "cpu/online %s, want %s", s ? s : "?", want);
    s = slurp("/sys/devices/system/cpu/possible");
    CHECK(s && strcmp(s, all) == 0, "cpu/possible %s, want %s", s ? s : "?", all);
    s = slurp("/sys/devices/system/cpu/present");
    CHECK(s && strcmp(s, all) == 0, "cpu/present %s, want %s", s ? s : "?", all);
    for (int c = 0; c < MAX_CPUS; c++) {
        char path[64];
        sprintf(path, "/sys/devices/system/cpu/cpu%d/online", c);
        s = slurp(path);
        CHECK(s && atoi(s) == (c < cpus), "cpu%d/online %s", c, s ? s : "?");
    }
    s = slurp("/proc/cpuinfo");
    int procs = count_lines(s, "processor", 0);
    CHECK(procs == cpus, "/proc/cpuinfo has %d CPUs, want %d", procs, cpus);
    s = slurp("/proc/stat");
    int stats = count_lines(s, "cpu", 1);
    CHECK(stats == cpus, "/proc/stat has %d CPUs, want %d", stats, cpus);

    struct sysinfo si;
    CHECK(sysinfo(&si) == 0, "sysinfo: %s", strerror(errno));
    unsigned long long total = (unsigned long long)si.totalram * si.mem_unit;
    CHECK(total == mem, "sysinfo totalram %llu, want %llu", total, mem);
    unsigned long long freeram = (unsigned long long)si.freeram * si.mem_unit;
    CHECK(freeram > 0 && freeram < mem, "sysinfo freeram %llu of %llu", freeram, mem);
    s = slurp("/proc/meminfo");
    unsigned long long kb = 0;
    if (s && strstr(s, "MemTotal:"))
        kb = strtoull(strstr(s, "MemTotal:") + 9, NULL, 10);
    CHECK(kb * 1024 == mem, "MemTotal %llu kB, want %llu", kb, mem / 1024);

    // The tasks on a CPU gone offline went on on the others.
    let_workers_run(phase);
    let_workers_run(phase);
    for (int i = 0; i < WORKERS; i++)
        CHECK(last_cpu[i] >= 0 && last_cpu[i] < cpus, "worker %d on CPU %d of %d", i,
              (int)last_cpu[i], cpus);
    int me = getcpu_now();
    CHECK(me >= 0 && me < cpus, "main thread on CPU %d of %d", me, cpus);
}

// Touch `bytes` of fresh memory and check it holds what was written.
static char *fill(size_t bytes) {
    char *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
        return NULL;
    for (size_t i = 0; i < bytes; i += 4096)
        p[i] = (char)(i >> 12);
    for (size_t i = 0; i < bytes; i += 4096)
        if (p[i] != (char)(i >> 12))
            return NULL;
    return p;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int i = 0; i < WORKERS; i++)
        expect[i] = work(i + 1);
    pthread_t th[WORKERS];
    for (int i = 0; i < WORKERS; i++)
        pthread_create(&th[i], NULL, worker, (void *)(intptr_t)i);
    for (int i = 0; i < WORKERS; i++)
        while (!tids[i])
            usleep(1000);

    char *held = NULL;
    const size_t HOLD = 300 * MIB;
    for (int phase = 0; phase < PHASES; phase++) {
        char path[64];
        sprintf(path, "/work/ready-%d", phase);
        touch(path);
        sprintf(path, "/work/go-%d", phase);
        if (wait_for(path) != 0) {
            CHECK(0, "the host never said go");
            break;
        }
        check(phase);
        printf("phase %d checked\n", phase);
        if (phase == 1) {
            // 300 MiB fits now, as it wouldn't have in 256 MiB: keep it
            // through the host's try to shrink below it (refused), and the
            // next phase's 384 MiB.
            held = fill(HOLD);
            CHECK(held != NULL, "no 300 MiB in %llu MiB", PLAN[phase].mem / MIB);
            // A worker held to CPU 3, which is to go offline.
            cpu_set_t three;
            CPU_ZERO(&three);
            CPU_SET(3, &three);
            CHECK(sched_setaffinity(tids[3], sizeof three, &three) == 0,
                  "sched_setaffinity: %s", strerror(errno));
            let_workers_run(phase);
            CHECK(last_cpu[3] == 3, "the worker held to CPU 3 ran on %d", (int)last_cpu[3]);
        }
        if (phase == 2) {
            // Its CPU went: it may run anywhere again.
            cpu_set_t set;
            CHECK(sched_getaffinity(tids[3], sizeof set, &set) == 0, "sched_getaffinity: %s",
                  strerror(errno));
            CHECK(CPU_COUNT(&set) == 2, "the offlined worker's affinity has %d CPUs",
                  CPU_COUNT(&set));
            for (size_t i = 0; held && i < HOLD; i += 4096)
                if (held[i] != (char)(i >> 12)) {
                    CHECK(0, "the memory held changed at %zu", i);
                    break;
                }
            if (held)
                munmap(held, HOLD);
            held = NULL;
        }
    }
    stop = 1;
    for (int i = 0; i < WORKERS; i++)
        pthread_join(th[i], NULL);
    int phase = PHASES;
    CHECK(wrong == 0, "%d wrong results", (int)wrong);
    if (failures == 0)
        printf("PASS\n");
    return failures != 0;
}
