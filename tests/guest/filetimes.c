/* File times, to the nanosecond: that stat, fstat, lstat and statx report what
 * utimensat, futimens, utimes and utime set (UTIME_NOW and UTIME_OMIT too),
 * that each operation updates the times Linux updates for it and no others
 * (a write, a read under the mount's atime policy and O_NOATIME, truncate
 * against ftruncate and O_TRUNC, chmod, link and unlink, rename, a name made
 * in or removed from a directory, a listing, an extended attribute), that a
 * later change never has an earlier time, and that the birth time statx
 * reports is the file's creation and stays put.
 *
 * Runs in each directory named on the command line, or in /tmp and, where it
 * can be written, /mnt (in the VM: a tmpfs, and the overlay over the root).
 * A directory can be followed by the atime policy to expect instead of the
 * one /proc/self/mountinfo gives for it: `dir:relatime`, `dir:strictatime`,
 * `dir:noatime` (the VM says relatime for a host directory, whose times are
 * the host's to keep).
 *
 * `--stamp file` instead makes `file` with an access time of
 * 1000000000.123456789 and a modification time of 1500000000.987654321 and
 * leaves it, for whoever started the VM to look at on the host.
 *
 * Passes on Linux as any user: `./filetimes /dev/shm "$HOME"`.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/utsname.h>
#include <sys/vfs.h>
#include <sys/xattr.h>
#include <time.h>
#include <unistd.h>
#include <utime.h>

#ifndef SYS_statx
#if defined(__x86_64__)
#define SYS_statx 332
#elif defined(__aarch64__)
#define SYS_statx 291
#elif defined(__arm__)
#define SYS_statx 397
#elif defined(__i386__)
#define SYS_statx 383
#endif
#endif
#ifndef O_NOATIME
#define O_NOATIME 01000000
#endif

static int fails;
#define CHECK(c, ...) do { int ok_ = (c); int e_ = errno; printf("%s: ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf(" (errno %d)\n", e_); fflush(stdout); if (!ok_) fails++; } while (0)

/* struct statx, spelled out: older C libraries have no wrapper for it. */
struct xts { int64_t sec; uint32_t nsec; int32_t pad; };
struct xstat {
    uint32_t mask, blksize;
    uint64_t attributes;
    uint32_t nlink, uid, gid;
    uint16_t mode, pad1;
    uint64_t ino, size, blocks, attributes_mask;
    struct xts atime, btime, ctime, mtime;
    uint32_t rdev_major, rdev_minor, dev_major, dev_minor;
    uint64_t spare[14];
};
#define XSTATX_BASIC 0x7ffu
#define XSTATX_BTIME 0x800u

static int xstatx(const char *path, int flags, unsigned mask, struct xstat *x) {
    memset(x, 0, sizeof *x);
    return syscall(SYS_statx, AT_FDCWD, path, flags, mask, x);
}

typedef long long ns_t;
#define SEC 1000000000LL
static ns_t ns(struct timespec t) { return (ns_t)t.tv_sec * SEC + t.tv_nsec; }
static ns_t xns(struct xts t) { return (ns_t)t.sec * SEC + t.nsec; }
static ns_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return ns(t);
}
/* Longer than a tick of any kernel's coarse clock (HZ=100: 10 ms), which
 * is what a filesystem stamps with unless it must do better. */
static void nap(void) {
    struct timespec t = {0, 12 * 1000 * 1000};
    nanosleep(&t, 0);
}
/* How far a stamp may lag the clock the program reads: a tick, and slack. */
#define LAG (50 * 1000 * 1000LL)
static ns_t started;
static int recent(ns_t t) { return t >= started - LAG && t <= now() + LAG; }

/* A time long gone, to tell an update from none: 2000-01-01. */
#define OLD 946684800
static struct stat st_of(const char *path) {
    struct stat st;
    memset(&st, 0, sizeof st);
    if (lstat(path, &st)) {
        printf("FAIL: lstat %s: errno %d\n", path, errno);
        fails++;
    }
    return st;
}
/* Give `path` old access and modification times, let the clock move on, and
 * say what it has then. */
static struct stat aged(const char *path) {
    struct timespec ts[2] = {{OLD, 0}, {OLD, 0}};
    if (utimensat(AT_FDCWD, path, ts, AT_SYMLINK_NOFOLLOW)) {
        printf("FAIL: utimensat %s: errno %d\n", path, errno);
        fails++;
    }
    nap();
    return st_of(path);
}
static int is_old(struct timespec t) { return t.tv_sec == OLD && t.tv_nsec == 0; }

static char dir[4096];
/* `name` in the directory under test (a string of its own, never freed:
 * the names are few). */
static const char *in(const char *name) {
    size_t n = strlen(dir) + strlen(name) + 2;
    char *path = malloc(n);
    snprintf(path, n, "%s/%s", dir, name);
    return path;
}
static void put(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0 || write(fd, text, strlen(text)) < 0) {
        printf("FAIL: write %s: errno %d\n", path, errno);
        fails++;
    }
    close(fd);
}

/* The atime policy of the mount `path` is on: 0 noatime, 1 relatime,
 * 2 strictatime (neither word among the options), -1 unknown. */
static int mount_atime(const char *path) {
    char real[4096], line[8192], best[4096] = "";
    int policy = -1;
    if (!realpath(path, real)) return -1;
    FILE *f = fopen("/proc/self/mountinfo", "r");
    if (!f) return -1;
    while (fgets(line, sizeof line, f)) {
        char point[4096], opts[4096];
        if (sscanf(line, "%*d %*d %*s %*s %4095s %4095s", point, opts) != 2) continue;
        size_t n = strlen(point);
        int under = !strcmp(point, "/") || (!strncmp(real, point, n) && (real[n] == '/' || !real[n]));
        /* The last mount at the longest mount point is the one on top. */
        if (under && n >= strlen(best)) {
            strcpy(best, point);
            policy = strstr(opts, "noatime") ? 0 : strstr(opts, "relatime") ? 1 : 2;
        }
    }
    fclose(f);
    return policy;
}

/* Whether a change made right after a look is stamped later than what the
 * look saw, without waiting for the coarse clock: multigrain timestamps
 * (Linux 6.13), which the VM's filesystems always had. */
static int fine_after_a_look(void) {
    struct utsname u;
    int major = 0, minor = 0;
    if (uname(&u)) return 0;
    if (strstr(u.release, "nixvm")) return 1;
    sscanf(u.release, "%d.%d", &major, &minor);
    return major > 6 || (major == 6 && minor >= 13);
}

static void exact(void) {
    const char *f = in("exact");
    put(f, "x");
    struct stat st;
    struct xstat x;

    /* What is set is what is read back, by every call that reads it. */
    struct timespec ts[2] = {{1000000000, 123456789}, {1500000000, 987654321}};
    ns_t before = now();
    CHECK(utimensat(AT_FDCWD, f, ts, 0) == 0, "utimensat sets both times");
    st = st_of(f);
    CHECK(ns(st.st_atim) == ns(ts[0]) && ns(st.st_mtim) == ns(ts[1]),
          "stat has them to the nanosecond: %lld %lld", ns(st.st_atim), ns(st.st_mtim));
    CHECK(ns(st.st_ctim) >= before - LAG && ns(st.st_ctim) <= now() + LAG,
          "and the change time is now, not what was set: %lld", ns(st.st_ctim));
    CHECK(xstatx(f, 0, XSTATX_BASIC | XSTATX_BTIME, &x) == 0, "statx");
    CHECK((x.mask & XSTATX_BASIC) == XSTATX_BASIC, "statx fills the basic stats: mask %#x", x.mask);
    CHECK(xns(x.atime) == ns(ts[0]) && xns(x.mtime) == ns(ts[1]) && xns(x.ctime) == ns(st.st_ctim),
          "statx has the same three times");
    int fd = open(f, O_RDWR);
    struct stat fst;
    CHECK(fstat(fd, &fst) == 0 && ns(fst.st_atim) == ns(ts[0]) && ns(fst.st_mtim) == ns(ts[1])
          && ns(fst.st_ctim) == ns(st.st_ctim), "fstat too");
    CHECK(fstatat(AT_FDCWD, f, &fst, AT_SYMLINK_NOFOLLOW) == 0 && ns(fst.st_mtim) == ns(ts[1]),
          "and fstatat");

    /* The birth time, where the filesystem has one: when the file was made,
     * whatever was done to it since. */
    ns_t born = 0;
    if (x.mask & XSTATX_BTIME) {
        born = xns(x.btime);
        CHECK(recent(born) && born <= xns(x.ctime), "statx has a birth time: %lld", born);
    } else {
        printf("note: no birth time on this filesystem\n");
    }
    struct xstat plain;
    CHECK(xstatx(f, 0, XSTATX_BASIC, &plain) == 0 && xns(plain.mtime) == ns(ts[1]),
          "statx without STATX_BTIME asked");

    /* One field left alone, the other set; then the other way, to now. */
    struct timespec omit_a[2] = {{0, UTIME_OMIT}, {1600000000, 5}};
    CHECK(futimens(fd, omit_a) == 0, "futimens with UTIME_OMIT");
    st = st_of(f);
    CHECK(ns(st.st_atim) == ns(ts[0]) && st.st_mtim.tv_sec == 1600000000 && st.st_mtim.tv_nsec == 5,
          "leaves the access time and sets the other");
    struct timespec now_a[2] = {{0, UTIME_NOW}, {0, UTIME_OMIT}};
    CHECK(utimensat(AT_FDCWD, f, now_a, 0) == 0, "utimensat with UTIME_NOW");
    st = st_of(f);
    CHECK(recent(ns(st.st_atim)) && st.st_mtim.tv_sec == 1600000000 && st.st_mtim.tv_nsec == 5,
          "sets the access time to now and leaves the other: %lld", ns(st.st_atim));
    CHECK(utimensat(AT_FDCWD, f, 0, 0) == 0, "utimensat with no times");
    st = st_of(f);
    CHECK(recent(ns(st.st_atim)) && recent(ns(st.st_mtim)), "sets both to now");
    CHECK(ns(st.st_ctim) >= ns(st.st_mtim), "and the change time with them");

    /* Nothing to do is nothing done: the path isn't even looked up. */
    struct timespec omit[2] = {{0, UTIME_OMIT}, {0, UTIME_OMIT}};
    CHECK(utimensat(AT_FDCWD, in("missing"), omit, 0) == 0, "both UTIME_OMIT on a missing file");
    CHECK(utimensat(AT_FDCWD, in("missing"), ts, 0) < 0 && errno == ENOENT, "a time on a missing file");
    struct timespec bad[2] = {{1, 1000000000}, {1, 0}};
    CHECK(utimensat(AT_FDCWD, f, bad, 0) < 0 && errno == EINVAL, "a billion nanoseconds is EINVAL");
    bad[0].tv_nsec = -1;
    CHECK(utimensat(AT_FDCWD, f, bad, 0) < 0 && errno == EINVAL, "so is a negative count");
    CHECK(utimensat(AT_FDCWD, f, ts, 0x8000) < 0 && errno == EINVAL, "and an unknown flag");

    /* The older calls: microseconds, and whole seconds. */
    struct timeval tv[2] = {{1, 999999}, {2, 5}};
    CHECK(utimes(f, tv) == 0, "utimes");
    st = st_of(f);
    CHECK(st.st_atim.tv_sec == 1 && st.st_atim.tv_nsec == 999999000
          && st.st_mtim.tv_sec == 2 && st.st_mtim.tv_nsec == 5000, "sets microseconds");
    struct utimbuf ub = {3, 4};
    CHECK(utime(f, &ub) == 0, "utime");
    st = st_of(f);
    CHECK(st.st_atim.tv_sec == 3 && st.st_atim.tv_nsec == 0 && st.st_mtim.tv_sec == 4
          && st.st_mtim.tv_nsec == 0, "sets whole seconds");

    /* Past 2038 (the calls carry 64-bit seconds on 32-bit machines too). */
    struct timespec far[2] = {{8589934592LL, 1}, {8589934593LL, 999999999}};
    CHECK(utimensat(AT_FDCWD, f, far, 0) == 0, "a time past 2038");
    st = st_of(f);
    CHECK((long long)st.st_atim.tv_sec == 8589934592LL && st.st_atim.tv_nsec == 1
          && (long long)st.st_mtim.tv_sec == 8589934593LL && st.st_mtim.tv_nsec == 999999999,
          "is kept: %lld", (long long)st.st_mtim.tv_sec);

    /* A symbolic link has times of its own. */
    const char *l = in("link");
    CHECK(symlink("exact", l) == 0, "symlink");
    CHECK(utimensat(AT_FDCWD, l, ts, AT_SYMLINK_NOFOLLOW) == 0, "utimensat on the link itself");
    struct stat lst = st_of(l);
    st = st_of(f);
    CHECK(S_ISLNK(lst.st_mode) && ns(lst.st_atim) == ns(ts[0]) && ns(lst.st_mtim) == ns(ts[1]),
          "sets the link's times");
    CHECK((long long)st.st_mtim.tv_sec == 8589934593LL, "and not its target's");
    CHECK(utimensat(AT_FDCWD, l, ts, 0) == 0 && ns(st_of(f).st_mtim) == ns(ts[1]),
          "which utimensat through the link sets");

    if (born) {
        CHECK(xstatx(f, 0, XSTATX_BASIC | XSTATX_BTIME, &x) == 0 && xns(x.btime) == born,
              "the birth time is still the same: %lld", xns(x.btime));
    }
    close(fd);
}

static void updates(int atime, int tmpfs) {
    const char *f = in("f");
    struct stat a, b;
    put(f, "0123456789");

    /* A new file's three times are one stamp. */
    a = st_of(f);
    CHECK(recent(ns(a.st_mtim)) && ns(a.st_mtim) == ns(a.st_ctim), "a written file's mtime and ctime are one");
    const char *fresh = in("fresh");
    close(open(fresh, O_WRONLY | O_CREAT | O_EXCL, 0644));
    a = st_of(fresh);
    CHECK(ns(a.st_atim) == ns(a.st_mtim) && ns(a.st_mtim) == ns(a.st_ctim) && recent(ns(a.st_mtim)),
          "a new file's three times are one: %lld %lld %lld", ns(a.st_atim), ns(a.st_mtim), ns(a.st_ctim));

    /* write: modification and change, not access. */
    a = aged(f);
    int fd = open(f, O_WRONLY);
    CHECK(write(fd, "X", 1) == 1, "write");
    b = st_of(f);
    CHECK(recent(ns(b.st_mtim)) && ns(b.st_ctim) > ns(a.st_ctim) && ns(b.st_mtim) == ns(b.st_ctim),
          "write updates mtime and ctime together");
    CHECK(is_old(b.st_atim), "and not atime");
    close(fd);

    /* read: access, as the mount says. */
    char buf[4];
    if (atime >= 0) {
        a = aged(f);
        fd = open(f, O_RDONLY);
        CHECK(read(fd, buf, 1) == 1, "read");
        b = st_of(f);
        if (atime == 0) {
            CHECK(is_old(b.st_atim), "a noatime mount keeps atime");
        } else {
            CHECK(recent(ns(b.st_atim)), "read updates an atime not later than mtime: %lld", ns(b.st_atim));
        }
        CHECK(is_old(b.st_mtim) && ns(b.st_ctim) == ns(a.st_ctim), "and neither mtime nor ctime");
        nap();
        CHECK(pread(fd, buf, 1, 0) == 1, "read again");
        a = st_of(f);
        if (atime == 1)
            CHECK(ns(a.st_atim) == ns(b.st_atim), "relatime leaves an atime later than mtime");
        if (atime == 2)
            CHECK(ns(a.st_atim) > ns(b.st_atim), "strictatime updates it every time");
        close(fd);
        /* O_NOATIME: never. */
        a = aged(f);
        fd = open(f, O_RDONLY | O_NOATIME);
        CHECK(fd >= 0 && read(fd, buf, 1) == 1, "open O_NOATIME and read");
        CHECK(is_old(st_of(f).st_atim), "O_NOATIME keeps atime");
        CHECK(fcntl(fd, F_GETFL) & O_NOATIME, "F_GETFL has O_NOATIME");
        close(fd);
    } else {
        printf("note: no mount found for %s, atime not checked\n", dir);
    }

    /* truncate: a change of size by path; ftruncate and O_TRUNC always. */
    a = aged(f);
    CHECK(truncate(f, 20) == 0, "truncate to another size");
    b = st_of(f);
    CHECK(b.st_size == 20 && recent(ns(b.st_mtim)) && ns(b.st_ctim) > ns(a.st_ctim),
          "updates mtime and ctime");
    fd = open(f, O_WRONLY);
    CHECK(pwrite(fd, "data", 4, 0) == 4, "write");
    a = aged(f);
    CHECK(truncate(f, 20) == 0, "truncate to the same size");
    b = st_of(f);
    /* Not a modification, but that tmpfs goes over the pages of a file that
     * has any and stamps it (shmem_truncate_range): what says it is tmpfs
     * may be either (the VM says so of a host directory). */
    if (!tmpfs)
        CHECK(is_old(b.st_mtim) && ns(b.st_ctim) == ns(a.st_ctim), "leaves both");
    a = aged(f);
    CHECK(ftruncate(fd, 20) == 0, "ftruncate to the same size");
    b = st_of(f);
    CHECK(recent(ns(b.st_mtim)) && ns(b.st_ctim) > ns(a.st_ctim), "updates both");
    close(fd);
    const char *empty = in("empty");
    close(open(empty, O_WRONLY | O_CREAT, 0644));
    a = aged(empty);
    CHECK(truncate(empty, 0) == 0, "truncate of an empty file to nothing");
    b = st_of(empty);
    CHECK(is_old(b.st_mtim) && ns(b.st_ctim) == ns(a.st_ctim), "leaves both");
    a = aged(f);
    fd = open(f, O_WRONLY | O_TRUNC);
    b = st_of(f);
    CHECK(fd >= 0 && b.st_size == 0 && recent(ns(b.st_mtim)) && ns(b.st_ctim) > ns(a.st_ctim),
          "O_TRUNC updates both");
    close(fd);
    a = aged(f);
    fd = open(f, O_WRONLY | O_TRUNC);
    b = st_of(f);
    CHECK(fd >= 0 && recent(ns(b.st_mtim)) && ns(b.st_ctim) > ns(a.st_ctim),
          "O_TRUNC of an empty file too");
    close(fd);

    /* chmod: change only. */
    a = aged(f);
    CHECK(chmod(f, 0600) == 0, "chmod");
    b = st_of(f);
    CHECK(ns(b.st_ctim) > ns(a.st_ctim) && is_old(b.st_mtim) && is_old(b.st_atim),
          "chmod updates ctime alone");

    /* An extended attribute: change only. */
    a = aged(f);
    if (setxattr(f, "user.filetimes", "v", 1, 0) == 0) {
        b = st_of(f);
        CHECK(ns(b.st_ctim) > ns(a.st_ctim) && is_old(b.st_mtim), "setxattr updates ctime alone");
    } else {
        printf("note: no user extended attributes here (errno %d)\n", errno);
    }

    /* link and unlink: the file's change time, the directory's mtime. */
    const char *g = in("g");
    struct stat d0 = aged(dir), d1;
    a = st_of(f);
    nap();
    CHECK(link(f, g) == 0, "link");
    b = st_of(f);
    d1 = st_of(dir);
    CHECK(b.st_nlink == 2 && ns(b.st_ctim) > ns(a.st_ctim) && is_old(b.st_mtim),
          "link updates the file's ctime alone");
    CHECK(recent(ns(d1.st_mtim)) && ns(d1.st_ctim) > ns(d0.st_ctim) && ns(d1.st_mtim) == ns(d1.st_ctim),
          "and the directory's mtime and ctime");
    CHECK(is_old(d1.st_atim), "not the directory's atime");
    d0 = aged(dir);
    a = st_of(f);
    nap();
    CHECK(unlink(g) == 0, "unlink");
    b = st_of(f);
    d1 = st_of(dir);
    CHECK(b.st_nlink == 1 && ns(b.st_ctim) > ns(a.st_ctim), "unlink updates the file's ctime");
    CHECK(recent(ns(d1.st_mtim)) && ns(d1.st_ctim) > ns(d0.st_ctim), "and the directory's times");

    /* rename: both, and the file moved. */
    d0 = aged(dir);
    a = st_of(f);
    nap();
    CHECK(rename(f, g) == 0, "rename");
    b = st_of(g);
    d1 = st_of(dir);
    CHECK(ns(b.st_ctim) > ns(a.st_ctim) && is_old(b.st_mtim), "rename updates the file's ctime alone");
    CHECK(recent(ns(d1.st_mtim)) && ns(d1.st_ctim) > ns(d0.st_ctim), "and the directory's times");
    CHECK(rename(g, f) == 0, "rename back");

    /* Names made and removed: the directory's. */
    const char *sub = in("sub");
    d0 = aged(dir);
    CHECK(mkdir(sub, 0755) == 0, "mkdir");
    d1 = st_of(dir);
    CHECK(recent(ns(d1.st_mtim)) && ns(d1.st_ctim) > ns(d0.st_ctim), "mkdir updates the parent's times");
    b = st_of(sub);
    CHECK(ns(b.st_mtim) == ns(b.st_ctim) && recent(ns(b.st_mtim)), "the new directory's are now");
    d0 = aged(dir);
    close(open(in("sub/inner"), O_WRONLY | O_CREAT, 0644));
    CHECK(is_old(st_of(dir).st_mtim), "a file made in a subdirectory leaves its parent's");
    CHECK(unlink(in("sub/inner")) == 0 && rmdir(sub) == 0, "rmdir");
    d1 = st_of(dir);
    CHECK(recent(ns(d1.st_mtim)) && ns(d1.st_ctim) > ns(d0.st_ctim), "rmdir updates the parent's times");
    d0 = aged(dir);
    CHECK(symlink("f", in("sym")) == 0, "symlink");
    CHECK(recent(ns(st_of(dir).st_mtim)), "symlink updates the directory's mtime");
    d0 = aged(dir);
    close(open(in("created"), O_WRONLY | O_CREAT | O_EXCL, 0644));
    d1 = st_of(dir);
    CHECK(recent(ns(d1.st_mtim)) && ns(d1.st_ctim) > ns(d0.st_ctim) && is_old(d1.st_atim),
          "creating a file updates the directory's mtime and ctime");
    d0 = aged(dir);
    close(open(in("created"), O_WRONLY | O_CREAT, 0644));
    CHECK(is_old(st_of(dir).st_mtim), "opening one that exists doesn't");

    /* Listing a directory reads it. */
    if (atime >= 1) {
        d0 = aged(dir);
        DIR *dp = opendir(dir);
        while (dp && readdir(dp)) {}
        if (dp) closedir(dp);
        d1 = st_of(dir);
        CHECK(recent(ns(d1.st_atim)) && is_old(d1.st_mtim), "listing a directory updates its atime: %lld",
              ns(d1.st_atim));
    }

    /* Later is later: what make and find -newer rely on. */
    const char *first = in("first"), *second = in("second");
    put(first, "1");
    nap();
    put(second, "2");
    a = st_of(first);
    b = st_of(second);
    CHECK(ns(b.st_mtim) > ns(a.st_mtim), "a file written later is newer: %lld > %lld",
          ns(b.st_mtim), ns(a.st_mtim));
    CHECK(ns(b.st_mtim) - ns(a.st_mtim) < SEC, "by less than a second: %lld ns", ns(b.st_mtim) - ns(a.st_mtim));
    int later = 1, strict = 1;
    for (int i = 0; i < 200; i++) {
        a = st_of(first);
        put(first, "again");
        b = st_of(first);
        if (ns(b.st_mtim) < ns(a.st_mtim) || ns(b.st_ctim) < ns(a.st_ctim)) later = 0;
        if (ns(b.st_mtim) == ns(a.st_mtim) || ns(b.st_ctim) == ns(a.st_ctim)) strict = 0;
    }
    CHECK(later, "times never go back");
    if (fine_after_a_look())
        CHECK(strict, "a change right after a look is later than what the look saw");
    else
        printf("note: a kernel before multigrain timestamps (%s)\n", strict ? "distinct anyway" : "same tick");
}

static int rm(const char *path, const struct stat *st, int type, struct FTW *ftw) {
    (void)st; (void)type; (void)ftw;
    return remove(path);
}

static void check_dir(const char *arg) {
    char base[4096];
    snprintf(base, sizeof base, "%s", arg);
    int atime = -2;
    char *colon = strrchr(base, ':');
    if (colon) {
        *colon++ = 0;
        atime = !strcmp(colon, "noatime") ? 0 : !strcmp(colon, "relatime") ? 1
              : !strcmp(colon, "strictatime") ? 2 : -1;
    }
    snprintf(dir, sizeof dir, "%s/filetimes.%d", base, (int)getpid());
    if (mkdir(dir, 0755)) {
        printf("FAIL: mkdir %s: errno %d\n", dir, errno);
        fails++;
        return;
    }
    if (atime == -2) atime = mount_atime(dir);
    struct statfs sf;
    memset(&sf, 0, sizeof sf);
    statfs(dir, &sf);
    static const char *const policy[] = {"unknown", "noatime", "relatime", "strictatime"};
    printf("== %s (filesystem %#lx, %s)\n", dir, (unsigned long)sf.f_type, policy[atime + 1]);
    exact();
    updates(atime, sf.f_type == 0x01021994);
    nftw(dir, rm, 16, FTW_DEPTH | FTW_PHYS);
}

int main(int argc, char **argv) {
    setvbuf(stdout, 0, _IOLBF, 0);
    started = now();
    if (argc == 3 && !strcmp(argv[1], "--stamp")) {
        struct timespec ts[2] = {{1000000000, 123456789}, {1500000000, 987654321}};
        int fd = open(argv[2], O_WRONLY | O_CREAT, 0644);
        CHECK(fd >= 0 && futimens(fd, ts) == 0, "stamp %s", argv[2]);
        close(fd);
        printf(fails ? "failed\n" : "PASS\n");
        return fails != 0;
    }
    if (argc > 1) {
        for (int i = 1; i < argc; i++) check_dir(argv[i]);
    } else {
        check_dir("/tmp");
        if (access("/mnt", W_OK) == 0) check_dir("/mnt");
        else printf("note: /mnt can't be written, not checked\n");
    }
    /* The synthetic filesystems' nodes have real times, not the epoch. */
    static const char *const synthetic[] = {"/proc/self/status", "/proc", "/sys", "/dev/null"};
    for (unsigned i = 0; i < sizeof synthetic / sizeof *synthetic; i++) {
        struct stat st;
        if (stat(synthetic[i], &st)) continue;
        CHECK(st.st_mtim.tv_sec > 1000000000 && st.st_atim.tv_sec > 1000000000
              && st.st_ctim.tv_sec > 1000000000, "%s has times: %lld", synthetic[i],
              (long long)st.st_mtim.tv_sec);
    }
    if (fails) {
        printf("%d failed\n", fails);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
