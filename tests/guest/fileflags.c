/* Inode flags, and the calls that would share one file's data with another.
 *
 * Flags: what chattr and lsattr do (FS_IOC_GETFLAGS and FS_IOC_SETFLAGS, the
 * FS_IOC_FSGETXATTR form of the same), statx's stx_attributes, who may set
 * which (the owner; CAP_LINUX_IMMUTABLE for immutable and append-only), and
 * what each then refuses, all with EPERM as Linux's may_open, may_delete,
 * may_setattr, vfs_link, vfs_truncate and vfs_fallocate do: an immutable
 * file is not written, truncated, renamed, removed, linked, chmod'ed or
 * touched, and nothing is made in or taken out of an immutable directory; an
 * append-only file opens for writing only with O_APPEND, grows and is not
 * cut, and nothing is taken out of an append-only directory. The noatime
 * flag keeps a file's access time.
 *
 * Copies: copy_file_range's checks and its copy, sendfile into a file, and
 * FICLONE, FICLONERANGE and FIDEDUPERANGE, which tmpfs refuses (it has no
 * reflinks) and a filesystem that has them performs.
 *
 * Runs in each directory named on the command line, or in /tmp and, where it
 * can be written, /mnt (in the VM: a tmpfs, and the overlay over the root).
 * `dir:host` says the directory is a host's in the VM, whose flags are the
 * host's to grant.
 *
 * Passes on Linux as any user (`./fileflags /dev/shm "$HOME"`); what needs
 * CAP_LINUX_IMMUTABLE is checked only as root outside a user namespace.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/sendfile.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <sys/vfs.h>
#include <sys/wait.h>
#include <sys/xattr.h>
#include <time.h>
#include <unistd.h>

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
#ifndef SYS_copy_file_range
#if defined(__x86_64__)
#define SYS_copy_file_range 326
#elif defined(__aarch64__)
#define SYS_copy_file_range 285
#elif defined(__arm__)
#define SYS_copy_file_range 391
#elif defined(__i386__)
#define SYS_copy_file_range 377
#endif
#endif

/* The ioctls, spelled out: <linux/fs.h> isn't everywhere the same. */
#define GETFLAGS _IOR('f', 1, long)
#define SETFLAGS _IOW('f', 2, long)
struct xfsx { uint32_t xflags, extsize, nextents, projid, cowextsize; unsigned char pad[8]; };
#define FSGETXATTR _IOR('X', 31, struct xfsx)
#define FSSETXATTR _IOW('X', 32, struct xfsx)
#define XFICLONE _IOW(0x94, 9, int)
struct xclone { int64_t src_fd; uint64_t src_offset, src_length, dest_offset; };
#define XFICLONERANGE _IOW(0x94, 13, struct xclone)
struct xdedupe {
    uint64_t src_offset, src_length;
    uint16_t dest_count, reserved1;
    uint32_t reserved2;
    struct { int64_t dest_fd; uint64_t dest_offset, bytes_deduped; int32_t status; uint32_t reserved; } info[1];
};
struct xdedupe_head { uint64_t src_offset, src_length; uint16_t dest_count, reserved1; uint32_t reserved2; };
#define XFIDEDUPERANGE _IOWR(0x94, 54, struct xdedupe_head)

#define FL_COMPR 0x4
#define FL_IMMUTABLE 0x10
#define FL_APPEND 0x20
#define FL_NODUMP 0x40
#define FL_NOATIME 0x80
#define XFL_IMMUTABLE 0x8
#define XFL_APPEND 0x10
#define XFL_NOATIME 0x40
#define XFL_NODUMP 0x80
#define ATTR_IMMUTABLE 0x10
#define ATTR_APPEND 0x20
#define ATTR_NODUMP 0x40

static int fails;
#define CHECK(c, ...) do { int ok_ = (c); int e_ = errno; printf("%s: ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf(" (errno %d)\n", e_); fflush(stdout); if (!ok_) fails++; } while (0)
/* `r` failed with `want`. */
#define FAILS(r, want) ((r) < 0 && errno == (want))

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
static int xstatx(const char *path, struct xstat *x) {
    memset(x, 0, sizeof *x);
    return syscall(SYS_statx, AT_FDCWD, path, AT_SYMLINK_NOFOLLOW, 0x7ffu, x);
}
static long copy_range(int in, int64_t *off_in, int out, int64_t *off_out, size_t len, unsigned flags) {
    return syscall(SYS_copy_file_range, in, off_in, out, off_out, len, flags);
}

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
static int same(const char *path, const char *text) {
    char buf[256] = "";
    int fd = open(path, O_RDONLY);
    long n = fd < 0 ? -1 : read(fd, buf, sizeof buf - 1);
    close(fd);
    return n == (long)strlen(text) && !memcmp(buf, text, n);
}

/* A file's or directory's flags: through a descriptor open for reading, as
 * lsattr and chattr do it. -1 with errno where there are none. */
static long get_flags(const char *path) {
    long fl = 0;
    int fd = open(path, O_RDONLY | O_NONBLOCK);
    if (fd < 0) return -1;
    int r = ioctl(fd, GETFLAGS, &fl), e = errno;
    close(fd);
    errno = e;
    return r < 0 ? -1 : (long)(unsigned)fl;
}
static int set_flags(const char *path, long fl) {
    int fd = open(path, O_RDONLY | O_NONBLOCK);
    if (fd < 0) return -1;
    int r = ioctl(fd, SETFLAGS, &fl), e = errno;
    close(fd);
    errno = e;
    return r;
}

/* Whether this is a user namespace other than the first: its id map isn't
 * the whole range onto itself. */
static int in_userns(void) {
    unsigned long inside = 0, outside = 0, count = 0;
    FILE *f = fopen("/proc/self/uid_map", "r");
    if (!f) return 0;
    int n = fscanf(f, "%lu %lu %lu", &inside, &outside, &count);
    fclose(f);
    return n == 3 && !(inside == 0 && outside == 0 && count == 4294967295ul);
}

static int in_vm(void) {
    struct utsname u;
    return !uname(&u) && strstr(u.release, "nixvm") != 0;
}

static void plain_flags(int tmpfs, int host) {
    const char *f = in("flagged");
    put(f, "data");
    long base = get_flags(f);
    if (base < 0) {
        /* No flags at all here: ENOTTY, and nothing more to check. */
        CHECK(errno == ENOTTY && !tmpfs, "a filesystem without flags says ENOTTY");
        return;
    }
    CHECK(!(base & (FL_IMMUTABLE | FL_APPEND | FL_NODUMP)), "a new file has no flags: %#lx", base);

    /* The owner sets the harmless ones. */
    CHECK(set_flags(f, base | FL_NODUMP | FL_NOATIME) == 0, "FS_IOC_SETFLAGS nodump and noatime");
    CHECK(get_flags(f) == (base | FL_NODUMP | FL_NOATIME), "FS_IOC_GETFLAGS has them: %#lx", get_flags(f));
    struct xstat x;
    CHECK(xstatx(f, &x) == 0, "statx");
    if (x.attributes_mask & ATTR_NODUMP)
        CHECK(x.attributes & ATTR_NODUMP, "statx has STATX_ATTR_NODUMP: %#llx",
              (unsigned long long)x.attributes);
    else
        CHECK(host || !tmpfs, "statx says which attributes it knows: %#llx",
              (unsigned long long)x.attributes_mask);
    CHECK(!(x.attributes & (ATTR_IMMUTABLE | ATTR_APPEND)), "and no other");

    /* The same flags, as struct fsxattr has them. */
    struct xfsx fsx;
    memset(&fsx, 0xff, sizeof fsx);
    int fd = open(f, O_RDONLY);
    CHECK(ioctl(fd, FSGETXATTR, &fsx) == 0, "FS_IOC_FSGETXATTR");
    CHECK((fsx.xflags & (XFL_NODUMP | XFL_NOATIME | XFL_IMMUTABLE | XFL_APPEND)) == (XFL_NODUMP | XFL_NOATIME),
          "has them as FS_XFLAG_NODUMP and FS_XFLAG_NOATIME: %#x", fsx.xflags);
    struct xfsx set = fsx;
    set.xflags &= ~XFL_NOATIME;
    CHECK(ioctl(fd, FSSETXATTR, &set) == 0, "FS_IOC_FSSETXATTR without noatime");
    CHECK(get_flags(f) == (base | FL_NODUMP), "leaves nodump alone: %#lx", get_flags(f));
    if (tmpfs && !host) {
        /* tmpfs keeps four flags and no project (which a user namespace
         * may not change anywhere: EINVAL before the filesystem is asked). */
        set.projid = 7;
        int want = in_userns() ? EINVAL : EOPNOTSUPP;
        CHECK(FAILS(ioctl(fd, FSSETXATTR, &set), want), "a project id is refused on tmpfs: want %d", want);
        CHECK(FAILS(set_flags(f, base | FL_COMPR), EOPNOTSUPP), "and so is a flag tmpfs doesn't keep");
        CHECK(get_flags(f) == (base | FL_NODUMP), "which changes nothing");
    }
    close(fd);

    /* The noatime flag keeps the access time whatever the mount says. */
    CHECK(set_flags(f, base | FL_NOATIME) == 0, "set noatime alone");
    struct timespec old[2] = {{946684800, 0}, {946684800, 0}};
    CHECK(utimensat(AT_FDCWD, f, old, 0) == 0, "an old access time");
    char c;
    fd = open(f, O_RDONLY);
    CHECK(read(fd, &c, 1) == 1, "read");
    close(fd);
    struct stat st;
    CHECK(stat(f, &st) == 0 && st.st_atim.tv_sec == 946684800, "a noatime file keeps its access time");

    /* A change of flags is a change of the inode: its change time. */
    struct stat before;
    stat(f, &before);
    struct timespec nap = {0, 12 * 1000 * 1000};
    nanosleep(&nap, 0);
    CHECK(set_flags(f, base) == 0, "clear the flags");
    CHECK(stat(f, &st) == 0 && (st.st_ctim.tv_sec > before.st_ctim.tv_sec
          || (st.st_ctim.tv_sec == before.st_ctim.tv_sec && st.st_ctim.tv_nsec > before.st_ctim.tv_nsec)),
          "setting flags updates ctime");
    CHECK(st.st_mtim.tv_sec == 946684800, "and not mtime");

    /* A directory has flags too; on tmpfs its new files take the ones that
     * are inherited. */
    const char *d = in("flagdir");
    CHECK(mkdir(d, 0755) == 0, "mkdir");
    long dbase = get_flags(d);
    CHECK(dbase >= 0 && set_flags(d, dbase | FL_NODUMP) == 0, "set nodump on a directory");
    CHECK(get_flags(d) == (dbase | FL_NODUMP), "which has it: %#lx", get_flags(d));
    if (tmpfs && !host) {
        put(in("flagdir/child"), "c");
        CHECK(get_flags(in("flagdir/child")) & FL_NODUMP, "a file made in it inherits nodump");
    }
    CHECK(set_flags(d, dbase) == 0, "clear it");

    /* Nothing but a file or a directory has flags to read this way. */
    int fds[2];
    long fl = 0;
    CHECK(pipe(fds) == 0 && FAILS(ioctl(fds[0], GETFLAGS, &fl), ENOTTY), "a pipe has none: ENOTTY");
    close(fds[0]);
    close(fds[1]);

    /* Somebody else's file: not theirs to flag (as root: give it away, become
     * another user in a child). */
    if (geteuid() == 0 && !host && chown(f, 1000, 1000) == 0) {
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            if (setgid(1001) || setuid(1001)) _exit(77);
            int r = set_flags(f, base | FL_NODUMP);
            _exit(r < 0 && errno == EPERM ? 0 : 1);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFEXITED(status) && WEXITSTATUS(status) == 77)
            printf("note: can't become another user here\n");
        else
            CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "another user's file: EPERM");
        CHECK(chown(f, 0, 0) == 0, "chown back");
    }
}

/* What immutable and append-only refuse. Returns 0 where the caller may not
 * set them. */
static int enforced(int tmpfs) {
    const char *f = in("imm");
    put(f, "data");
    long base = get_flags(f);
    if (base < 0) return 0;
    int early = open(f, O_RDWR);
    if (set_flags(f, base | FL_IMMUTABLE) < 0) {
        CHECK(errno == EPERM, "without CAP_LINUX_IMMUTABLE, immutable is EPERM");
        CHECK(FAILS(set_flags(f, base | FL_APPEND), EPERM), "and so is append-only");
        CHECK(get_flags(f) == base, "and nothing changed");
        close(early);
        return 0;
    }

    /* An immutable file. */
    struct xstat x;
    CHECK(get_flags(f) == (base | FL_IMMUTABLE), "the file is immutable");
    CHECK(xstatx(f, &x) == 0 && (x.attributes & ATTR_IMMUTABLE) && (x.attributes_mask & ATTR_IMMUTABLE),
          "statx has STATX_ATTR_IMMUTABLE");
    CHECK(FAILS(open(f, O_WRONLY), EPERM), "open for writing: EPERM");
    CHECK(FAILS(open(f, O_RDWR | O_APPEND), EPERM), "even to append");
    CHECK(FAILS(open(f, O_RDONLY | O_TRUNC), EPERM), "or to truncate");
    int fd = open(f, O_RDONLY);
    CHECK(fd >= 0, "open for reading");
    close(fd);
    CHECK(same(f, "data"), "reads");
    CHECK(FAILS(truncate(f, 0), EPERM), "truncate: EPERM");
    CHECK(FAILS(unlink(f), EPERM), "unlink: EPERM");
    CHECK(FAILS(rename(f, in("imm2")), EPERM), "rename: EPERM");
    put(in("other"), "other");
    CHECK(FAILS(rename(in("other"), f), EPERM), "rename over it: EPERM");
    CHECK(FAILS(link(f, in("imm2")), EPERM), "link: EPERM");
    CHECK(FAILS(chmod(f, 0600), EPERM), "chmod: EPERM");
    CHECK(FAILS(chown(f, 1, 1), EPERM), "chown: EPERM");
    struct timespec ts[2] = {{1, 0}, {2, 0}};
    CHECK(FAILS(utimensat(AT_FDCWD, f, ts, 0), EPERM), "utimensat: EPERM");
    CHECK(FAILS(utimensat(AT_FDCWD, f, 0, 0), EPERM), "even to now");
    CHECK(FAILS(setxattr(f, "user.x", "v", 1, 0), EPERM), "setxattr: EPERM");
    CHECK(FAILS(access(f, W_OK), EPERM), "access(W_OK): EPERM");
    CHECK(access(f, R_OK) == 0, "access(R_OK) is granted");
    /* A descriptor open for writing from before still writes, where the
     * filesystem doesn't look again (tmpfs; ext4 does, and refuses). */
    long w = pwrite(early, "D", 1, 0);
    if (tmpfs)
        CHECK(w == 1, "a descriptor opened earlier still writes");
    else if (w != 1)
        CHECK(errno == EPERM && pwrite(early, "D", 1, 0) < 0, "a descriptor opened earlier: EPERM here");
    int src = open(in("other"), O_RDONLY);
    int64_t zero = 0, at = 0;
    CHECK(FAILS(copy_range(src, &zero, early, &at, 5, 0), EPERM), "copy_file_range into it: EPERM");
    close(src);
    close(early);
    CHECK(set_flags(f, base) == 0, "clear immutable");
    CHECK(same(f, w == 1 ? "Data" : "data") && chmod(f, 0600) == 0 && truncate(f, 2) == 0,
          "and it changes again");

    /* An immutable directory: its names are fixed. */
    const char *d = in("immdir");
    CHECK(mkdir(d, 0755) == 0, "mkdir");
    put(in("immdir/kept"), "k");
    long dbase = get_flags(d);
    CHECK(set_flags(d, dbase | FL_IMMUTABLE) == 0, "make the directory immutable");
    CHECK(FAILS(open(in("immdir/new"), O_WRONLY | O_CREAT, 0644), EPERM), "create in it: EPERM");
    CHECK(FAILS(mkdir(in("immdir/sub"), 0755), EPERM), "mkdir in it: EPERM");
    CHECK(FAILS(symlink("x", in("immdir/sym")), EPERM), "symlink in it: EPERM");
    CHECK(FAILS(unlink(in("immdir/kept")), EPERM), "unlink from it: EPERM");
    CHECK(FAILS(rename(in("immdir/kept"), in("immdir/moved")), EPERM), "rename within it: EPERM");
    CHECK(FAILS(rename(in("other"), in("immdir/other")), EPERM), "rename into it: EPERM");
    CHECK(FAILS(rmdir(d), EPERM), "rmdir of it: EPERM, before it is found not empty");
    /* The files in it are not immutable themselves. */
    put(in("immdir/kept"), "changed");
    CHECK(same(in("immdir/kept"), "changed"), "a file in it is still written");
    CHECK(set_flags(d, dbase) == 0, "clear it");
    CHECK(unlink(in("immdir/kept")) == 0 && rmdir(d) == 0, "and it empties");

    /* An append-only file. */
    const char *a = in("app");
    put(a, "one\n");
    fd = open(a, O_WRONLY);
    CHECK(set_flags(a, base | FL_APPEND) == 0, "make a file append-only");
    CHECK(xstatx(a, &x) == 0 && (x.attributes & ATTR_APPEND), "statx has STATX_ATTR_APPEND");
    CHECK(FAILS(open(a, O_WRONLY), EPERM), "open for writing without O_APPEND: EPERM");
    CHECK(FAILS(open(a, O_RDWR), EPERM), "or for both");
    CHECK(FAILS(open(a, O_WRONLY | O_APPEND | O_TRUNC), EPERM), "O_TRUNC: EPERM");
    int ap = open(a, O_WRONLY | O_APPEND);
    CHECK(ap >= 0 && write(ap, "two\n", 4) == 4, "open with O_APPEND and write");
    CHECK(same(a, "one\ntwo\n"), "appends");
    CHECK(FAILS(fcntl(ap, F_SETFL, 0), EPERM), "F_SETFL can't drop O_APPEND");
    CHECK(fcntl(ap, F_SETFL, O_APPEND | O_NONBLOCK) == 0, "but sets another flag");
    CHECK(FAILS(ftruncate(ap, 0), EPERM), "ftruncate: EPERM");
    CHECK(FAILS(truncate(a, 0), EPERM), "truncate: EPERM");
    CHECK(FAILS(fallocate(ap, 2 /* PUNCH_HOLE */ | 1 /* KEEP_SIZE */, 0, 2), EPERM),
          "punching a hole: EPERM");
    CHECK(FAILS(unlink(a), EPERM), "unlink: EPERM");
    CHECK(FAILS(rename(a, in("app2")), EPERM), "rename: EPERM");
    CHECK(FAILS(link(a, in("app2")), EPERM), "link: EPERM");
    CHECK(FAILS(chmod(a, 0600), EPERM), "chmod: EPERM");
    CHECK(FAILS(utimensat(AT_FDCWD, a, ts, 0), EPERM), "utimensat with times: EPERM");
    CHECK(utimensat(AT_FDCWD, a, 0, 0) == 0, "but touching it is allowed");
    CHECK(FAILS(ftruncate(fd, 0), EPERM), "ftruncate through an earlier descriptor: EPERM");
    close(fd);
    close(ap);
    CHECK(set_flags(a, base) == 0, "clear append-only");
    CHECK(truncate(a, 0) == 0 && unlink(a) == 0, "and it goes");

    /* An append-only directory takes names and gives none back. */
    d = in("appdir");
    CHECK(mkdir(d, 0755) == 0, "mkdir");
    CHECK(set_flags(d, dbase | FL_APPEND) == 0, "make the directory append-only");
    put(in("appdir/new"), "n");
    CHECK(same(in("appdir/new"), "n"), "a file is made in it");
    CHECK(FAILS(unlink(in("appdir/new")), EPERM), "unlink from it: EPERM");
    CHECK(FAILS(rename(in("appdir/new"), in("appdir/renamed")), EPERM), "rename within it: EPERM");
    CHECK(FAILS(rename(in("appdir/new"), in("out")), EPERM), "rename out of it: EPERM");
    CHECK(set_flags(d, dbase) == 0, "clear it");
    CHECK(unlink(in("appdir/new")) == 0 && rmdir(d) == 0, "and it empties");
    return 1;
}

static void copies(int tmpfs, int host, const char *elsewhere) {
    const char *s = in("src"), *d = in("dst");
    put(s, "0123456789");
    int in_fd = open(s, O_RDONLY), out = open(d, O_RDWR | O_CREAT | O_TRUNC, 0644);

    /* copy_file_range: the copy, and where it leaves the offsets. */
    CHECK(copy_range(in_fd, 0, out, 0, 4, 0) == 4, "copy_file_range of 4 bytes");
    CHECK(lseek(in_fd, 0, SEEK_CUR) == 4 && lseek(out, 0, SEEK_CUR) == 4, "moves both positions");
    int64_t from = 8, to = 6;
    CHECK(copy_range(in_fd, &from, out, &to, 100, 0) == 2, "with offsets, up to the end of the source");
    CHECK(from == 10 && to == 8, "moves the offsets given: %lld %lld", (long long)from, (long long)to);
    CHECK(lseek(in_fd, 0, SEEK_CUR) == 4 && lseek(out, 0, SEEK_CUR) == 4, "and not the positions");
    char buf[16] = "";
    CHECK(pread(out, buf, 16, 0) == 8 && !memcmp(buf, "0123\0\00089", 8), "the bytes are there");
    from = 10;
    CHECK(copy_range(in_fd, &from, out, 0, 5, 0) == 0, "nothing past the end of the source");
    CHECK(copy_range(in_fd, 0, out, 0, 0, 0) == 0, "and nothing for a length of 0");
    CHECK(FAILS(copy_range(in_fd, 0, out, 0, 4, 1), EINVAL), "a flag is EINVAL");
    CHECK(FAILS(copy_range(out, 0, in_fd, 0, 4, 0), EBADF), "a destination not open for writing: EBADF");
    int wr = open(s, O_WRONLY);
    CHECK(FAILS(copy_range(wr, 0, out, 0, 4, 0), EBADF), "a source not open for reading: EBADF");
    close(wr);
    int ap = open(d, O_WRONLY | O_APPEND);
    CHECK(FAILS(copy_range(in_fd, 0, ap, 0, 4, 0), EBADF), "an O_APPEND destination: EBADF");
    int dfd = open(dir, O_RDONLY);
    CHECK(FAILS(copy_range(dfd, 0, out, 0, 4, 0), EISDIR), "a directory: EISDIR");
    int fds[2];
    CHECK(pipe(fds) == 0 && FAILS(copy_range(fds[0], 0, out, 0, 4, 0), EINVAL), "a pipe: EINVAL");
    close(fds[0]);
    close(fds[1]);
    from = 0;
    to = 2;
    int rw = open(s, O_RDWR);
    CHECK(FAILS(copy_range(rw, &from, rw, &to, 4, 0), EINVAL), "overlapping ranges of one file: EINVAL");
    to = 20;
    CHECK(copy_range(rw, &from, rw, &to, 4, 0) == 4, "ranges of one file apart are copied");
    CHECK(pread(rw, buf, 4, 20) == 4 && !memcmp(buf, "0123", 4), "in place");
    CHECK(ftruncate(rw, 10) == 0, "cut it back");
    close(rw);
    /* The end of the range is worked out unsigned, and wraps. */
    from = -1;
    CHECK(FAILS(copy_range(in_fd, &from, out, 0, 4, 0), EOVERFLOW), "a negative offset: EOVERFLOW");
    CHECK(FAILS(copy_range(in_fd, (int64_t *)1, out, 0, 4, 0), EFAULT), "a bad offset pointer: EFAULT");
    if (elsewhere) {
        int far = open(elsewhere, O_RDWR | O_CREAT | O_TRUNC, 0644);
        struct stat here, there;
        if (far >= 0 && !fstat(out, &here) && !fstat(far, &there) && here.st_dev != there.st_dev) {
            from = 0;
            CHECK(FAILS(copy_range(in_fd, &from, far, 0, 4, 0), EXDEV), "to another filesystem: EXDEV");
        }
        close(far);
        unlink(elsewhere);
    }

    /* sendfile into a file copies; into one open O_APPEND it is EINVAL. */
    off_t off = 2;
    CHECK(ftruncate(out, 0) == 0 && lseek(out, 0, SEEK_SET) == 0, "empty the destination");
    CHECK(sendfile(out, in_fd, &off, 3) == 3 && off == 5, "sendfile into a file");
    CHECK(same(d, "234"), "copies");
    off = 0;
    CHECK(FAILS(sendfile(ap, in_fd, &off, 3), EINVAL), "sendfile into an O_APPEND file: EINVAL");
    close(ap);

    /* Sharing data: tmpfs has no reflinks, and says so. */
    CHECK(ftruncate(out, 0) == 0, "empty the destination");
    int r = ioctl(out, XFICLONE, in_fd);
    if (tmpfs && !host)
        CHECK(FAILS(r, EOPNOTSUPP), "FICLONE on tmpfs: EOPNOTSUPP");
    else
        CHECK(FAILS(r, EOPNOTSUPP) || (r == 0 && same(d, "0123456789")),
              "FICLONE clones or says EOPNOTSUPP: %d", r);
    struct xclone range = {in_fd, 0, 0, 0};
    CHECK(ftruncate(out, 0) == 0, "empty the destination");
    r = ioctl(out, XFICLONERANGE, &range);
    if (tmpfs && !host)
        CHECK(FAILS(r, EOPNOTSUPP), "FICLONERANGE on tmpfs: EOPNOTSUPP");
    else
        CHECK(FAILS(r, EOPNOTSUPP) || (r == 0 && same(d, "0123456789")),
              "FICLONERANGE clones or says EOPNOTSUPP: %d", r);
    CHECK(FAILS(ioctl(out, XFICLONE, -1), EBADF), "FICLONE from no descriptor: EBADF");
    CHECK(FAILS(ioctl(in_fd, XFICLONE, in_fd), EBADF), "FICLONE into a file not open for writing: EBADF");
    int proc = open("/proc/self/status", O_RDONLY);
    if (proc >= 0) CHECK(FAILS(ioctl(out, XFICLONE, proc), EXDEV), "FICLONE across filesystems: EXDEV");
    close(proc);
    CHECK(FAILS(ioctl(out, XFICLONE, dfd), EISDIR), "FICLONE from a directory: EISDIR");
    struct xdedupe dd;
    memset(&dd, 0, sizeof dd);
    dd.src_length = 4;
    dd.dest_count = 1;
    dd.info[0].dest_fd = out;
    put(d, "0123456789");
    r = ioctl(in_fd, XFIDEDUPERANGE, &dd);
    if (tmpfs && !host)
        CHECK(FAILS(r, EOPNOTSUPP), "FIDEDUPERANGE on tmpfs: EOPNOTSUPP");
    else
        CHECK(FAILS(r, EOPNOTSUPP) || r == 0, "FIDEDUPERANGE works or says EOPNOTSUPP: %d", r);
    dd.reserved1 = 1;
    CHECK(FAILS(ioctl(in_fd, XFIDEDUPERANGE, &dd), EINVAL), "its reserved fields must be zero: EINVAL");
    close(dfd);
    close(in_fd);
    close(out);
}

static int rm(const char *path, const struct stat *st, int type, struct FTW *ftw) {
    (void)st; (void)type; (void)ftw;
    /* Whatever a failed check left flagged. */
    if (remove(path) && errno == EPERM) {
        set_flags(path, 0);
        char parent[4200];
        snprintf(parent, sizeof parent, "%s", path);
        char *slash = strrchr(parent, '/');
        if (slash) {
            *slash = 0;
            set_flags(parent, 0);
        }
        remove(path);
    }
    return 0;
}

static char first[4200];

static void check_dir(const char *arg) {
    char base[4096];
    snprintf(base, sizeof base, "%s", arg);
    int host = 0;
    char *colon = strrchr(base, ':');
    if (colon) {
        *colon++ = 0;
        host = !strcmp(colon, "host");
    }
    snprintf(dir, sizeof dir, "%s/fileflags.%d", base, (int)getpid());
    if (mkdir(dir, 0755)) {
        printf("FAIL: mkdir %s: errno %d\n", dir, errno);
        fails++;
        return;
    }
    struct statfs sf;
    memset(&sf, 0, sizeof sf);
    statfs(dir, &sf);
    int tmpfs = sf.f_type == 0x01021994;
    printf("== %s (filesystem %#lx%s)\n", dir, (unsigned long)sf.f_type, host ? ", a host's" : "");
    plain_flags(tmpfs, host);
    int may = enforced(tmpfs && !host);
    if (!may) printf("note: immutable and append-only can't be set here, not checked\n");
    /* In the VM the guest's root holds the capability over its own files. */
    if (in_vm() && !host && geteuid() == 0)
        CHECK(may, "root sets immutable and append-only in the VM");
    copies(tmpfs, host, first[0] ? first : 0);
    if (!first[0]) snprintf(first, sizeof first, "%s/fileflags.%d.far", base, (int)getpid());
    nftw(dir, rm, 16, FTW_DEPTH | FTW_PHYS);
}

int main(int argc, char **argv) {
    setvbuf(stdout, 0, _IOLBF, 0);
    if (argc > 1) {
        for (int i = 1; i < argc; i++) check_dir(argv[i]);
    } else {
        check_dir("/tmp");
        if (access("/mnt", W_OK) == 0) check_dir("/mnt");
        else printf("note: /mnt can't be written, not checked\n");
    }
    /* A synthetic filesystem has no flags. */
    int fd = open("/proc/self/status", O_RDONLY);
    long fl = 0;
    if (fd >= 0) CHECK(FAILS(ioctl(fd, GETFLAGS, &fl), ENOTTY), "a /proc file has no flags: ENOTTY");
    close(fd);
    if (fails) {
        printf("%d failed\n", fails);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
