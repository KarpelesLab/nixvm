// Host directories and a devtmpfs as an embedder sets them up, across a
// snapshot (tests/snapshot.rs mounts them; this isn't a program for a
// plain Linux machine):
//
// * /work: a writable host directory with protected paths (`keep`, a
//   directory, and the file `sub/locked.txt`): what is protected can't be
//   written, made, removed, renamed or linked, before the snapshot and
//   after the restore, and the rest still can.
// * /ro: a read-only host directory declared unchanging: a file mapped and
//   another held open read the same after, as do names looked up before
//   (there, and not there) and names never looked up.
// * /gadgets: a devtmpfs with added device nodes (a character device, a
//   directory holding another) and a file in its `shm`, mapped shared:
//   the nodes stat and list as before, the file and its mapping are still
//   one.
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            printf("FAIL %s:%d: %s (errno %d)\n", __FILE__, __LINE__, #c, errno); \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

static const char *err(int failed) {
    if (!failed)
        return "ok";
    switch (errno) {
    case EROFS: return "EROFS";
    case EPERM: return "EPERM";
    case EACCES: return "EACCES";
    case ENOENT: return "ENOENT";
    case EEXIST: return "EEXIST";
    default: return "other";
    }
}

// Whether nothing can be written to `path`: opening it for that, or the
// write, fails.
static int unwritable(const char *path) {
    int fd = open(path, O_WRONLY);
    return fd < 0 || write(fd, "x", 1) < 0;
}

static unsigned long sum(const unsigned char *p, long n) {
    unsigned long s = 5381;
    for (long i = 0; i < n; i++)
        s = s * 33 + p[i];
    return s;
}

static unsigned long sum_fd(int fd, long *len) {
    unsigned long s = 5381;
    unsigned char buf[4096];
    long n;
    *len = 0;
    CHECK(lseek(fd, 0, SEEK_SET) == 0);
    while ((n = read(fd, buf, sizeof buf)) > 0) {
        for (long i = 0; i < n; i++)
            s = s * 33 + buf[i];
        *len += n;
    }
    return s;
}

// What the protection lets through, in a line.
static void protection(const char *when) {
    printf("%s: write %s", when, err(open("/work/keep/a.txt", O_WRONLY) < 0));
    printf(" create %s", err(open("/work/keep/new.txt", O_CREAT | O_WRONLY, 0644) < 0));
    printf(" unlink %s", err(unlink("/work/sub/locked.txt") < 0));
    printf(" truncate %s", err(truncate("/work/sub/locked.txt", 0) < 0));
    printf(" rename %s", err(rename("/work/keep", "/work/kept") < 0));
    printf(" rename-over %s", err(rename("/work/plain.txt", "/work/sub/locked.txt") < 0));
    printf(" link %s", err(link("/work/sub/locked.txt", "/work/alias") < 0));
    printf(" chmod %s", err(chmod("/work/keep/a.txt", 0600) < 0));
    // Beside what is protected, all of it works.
    int fd = open("/work/sub/free.txt", O_CREAT | O_RDWR | O_TRUNC, 0644);
    CHECK(fd >= 0 && write(fd, when, strlen(when)) == (ssize_t)strlen(when));
    close(fd);
    CHECK(rename("/work/sub/free.txt", "/work/sub/moved.txt") == 0);
    CHECK(unlink("/work/sub/moved.txt") == 0);
    char buf[64] = "";
    fd = open("/work/keep/a.txt", O_RDONLY);
    CHECK(fd >= 0 && read(fd, buf, sizeof(buf) - 1) > 0);
    close(fd);
    printf(", free ok, reads '%s'\n", strtok(buf, "\n"));
}

// The added device nodes, in a line.
static void gadgets(const char *when) {
    struct stat w, b, g;
    CHECK(stat("/gadgets/widget", &w) == 0 && stat("/gadgets/box", &b) == 0);
    CHECK(stat("/gadgets/box/g0", &g) == 0);
    int in_root = 0, in_box = 0, null_there = 0;
    DIR *d = opendir("/gadgets");
    CHECK(d);
    for (struct dirent *e; (e = readdir(d));) {
        in_root += !strcmp(e->d_name, "widget") || !strcmp(e->d_name, "box");
        null_there += !strcmp(e->d_name, "null");
    }
    closedir(d);
    d = opendir("/gadgets/box");
    CHECK(d);
    for (struct dirent *e; (e = readdir(d));)
        in_box += !strcmp(e->d_name, "g0");
    closedir(d);
    printf("%s: widget chr %d %u:%u ino %lu, box dir %d ino %lu, g0 chr %d %u:%u ino %lu, "
           "listed %d %d, null %d\n",
           when, S_ISCHR(w.st_mode), major(w.st_rdev), minor(w.st_rdev), (unsigned long)w.st_ino,
           S_ISDIR(b.st_mode), (unsigned long)b.st_ino, S_ISCHR(g.st_mode), major(g.st_rdev),
           minor(g.st_rdev), (unsigned long)g.st_ino, in_root, in_box, null_there);
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);

    // /work: a descriptor held on a file beside the protected ones.
    int plain = open("/work/plain.txt", O_RDWR);
    CHECK(plain >= 0);
    protection("before");

    // /ro: a file mapped, one held open, a name that isn't there.
    int lib = open("/ro/lib.bin", O_RDONLY);
    CHECK(lib >= 0);
    struct stat ls;
    CHECK(fstat(lib, &ls) == 0 && ls.st_size > 100000);
    unsigned char *map = mmap(NULL, ls.st_size, PROT_READ, MAP_PRIVATE, lib, 0);
    CHECK(map != MAP_FAILED);
    unsigned long lib_sum = sum(map, ls.st_size);
    int note = open("/ro/note.txt", O_RDONLY);
    CHECK(note >= 0);
    long note_len;
    unsigned long note_sum = sum_fd(note, &note_len);
    CHECK(open("/ro/missing", O_RDONLY) < 0 && errno == ENOENT);
    CHECK(unwritable("/ro/note.txt"));

    // /gadgets: the nodes, and a shared file in its shm.
    gadgets("before");
    int shm = open("/gadgets/shm/x", O_CREAT | O_RDWR, 0600);
    CHECK(shm >= 0 && ftruncate(shm, 8192) == 0);
    char *sm = mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, shm, 0);
    CHECK(sm != MAP_FAILED);
    strcpy(sm + 5000, "in the devtmpfs's shm");

    printf("ready\n");
    struct timespec req = {0, 300 * 1000 * 1000};
    nanosleep(&req, 0);

    protection("after");
    // The held descriptor still writes its file.
    CHECK(pwrite(plain, "rewritten\n", 10, 0) == 10 && ftruncate(plain, 10) == 0);
    char buf[64] = "";
    int fd = open("/work/plain.txt", O_RDONLY);
    CHECK(fd >= 0 && read(fd, buf, sizeof(buf) - 1) == 10);
    close(fd);
    printf("plain: '%s'\n", strtok(buf, "\n"));

    long len, len2;
    unsigned long s_fd = sum_fd(lib, &len);
    unsigned long s_note = sum_fd(note, &len2);
    fd = open("/ro/other.txt", O_RDONLY);
    CHECK(fd >= 0);
    long other_len;
    sum_fd(fd, &other_len);
    close(fd);
    printf("ro: mapped %d read %d note %d other %ld missing %s write %s\n",
           sum(map, ls.st_size) == lib_sum, s_fd == lib_sum && len == ls.st_size,
           s_note == note_sum && len2 == note_len, other_len,
           err(open("/ro/missing", O_RDONLY) < 0), err(unwritable("/ro/note.txt")));

    gadgets("after");
    strcpy(sm, "written through the mapping");
    char back[32] = "";
    CHECK(pread(shm, back, 27, 0) == 27);
    char far[32] = "";
    fd = open("/gadgets/shm/x", O_RDONLY);
    CHECK(fd >= 0 && pread(fd, far, 21, 5000) == 21);
    printf("shm: '%s' '%s'\n", back, far);
    return 0;
}
