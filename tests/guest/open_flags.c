/* What an open makes of the last component of its path when that is a symlink
 * (fs/open.c's build_open_flags, fs/namei.c's open_last_lookups and do_open):
 * O_NOFOLLOW, or O_CREAT|O_EXCL, leaves the open with the link itself, which
 * is no directory (O_DIRECTORY: ENOTDIR), and nothing to open (ELOOP) but by
 * O_PATH. A slash after the link follows it whatever the flags say. The first
 * test is what coreutils' `ln -snf NEW LINK` relies on to replace a link to a
 * directory rather than make a new one inside it. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef SYS_openat2
#define SYS_openat2 437
#endif
#define NO_XDEV 0x01
#define NO_MAGICLINKS 0x02
#define NO_SYMLINKS 0x04
#define BENEATH 0x08
#define IN_ROOT 0x10
#define TMPFILE (O_TMPFILE & ~O_DIRECTORY)

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)
#define FAILS(call, e) do { errno = 0; CHECK((call) == -1 && errno == (e)); } while (0)

/* `ln -snf new link`, as coreutils 9 does it. */
static void ln_snf(const char *new, const char *link) {
  int dir = openat(AT_FDCWD, link, O_PATH | O_DIRECTORY | O_NOFOLLOW);
  if (dir >= 0) {
    CHECK(symlinkat(new, dir, new) == 0);
    close(dir);
    return;
  }
  CHECK(errno == ENOTDIR);
  if (symlinkat(new, AT_FDCWD, link) == 0) return;
  CHECK(errno == EEXIST);
  CHECK(symlinkat(new, AT_FDCWD, "tmpname") == 0);
  CHECK(renameat(AT_FDCWD, "tmpname", AT_FDCWD, link) == 0);
}

static int dirfd_ = AT_FDCWD;

static int open2(const char *path, uint64_t flags, uint64_t resolve) {
  struct { uint64_t flags, mode, resolve; } how = {flags, flags & (O_CREAT | TMPFILE) ? 0644 : 0, resolve};
  return syscall(SYS_openat2, dirfd_, path, &how, sizeof how);
}

/* The one open three ways: openat, openat2, and openat2 with a restriction
 * that a path of ordinary links under the starting directory meets. */
static int have_openat2 = 1;
static void opens(int line, const char *path, int flags, int want_errno, const char *want) {
  for (int way = 0; way < (have_openat2 ? 3 : 1); way++) {
    errno = 0;
    int fd = way == 0 ? openat(dirfd_, path, flags, 0644) : open2(path, flags, way == 1 ? 0 : BENEATH);
    if (want_errno) {
      if (fd != -1 || errno != want_errno) {
        printf("FAIL: line %d: open %s way %d: %d, errno %d not %d\n", line, path, way, fd, errno, want_errno);
        exit(1);
      }
      continue;
    }
    struct stat got, st;
    if (fd < 0 || fstat(fd, &got) || lstat(want, &st) || got.st_ino != st.st_ino || got.st_mode != st.st_mode) {
      printf("FAIL: line %d: open %s way %d: %d (errno %d), not %s\n", line, path, way, fd, errno, want);
      exit(1);
    }
    close(fd);
  }
}
#define OPEN_FAILS(path, flags, e) opens(__LINE__, path, flags, e, NULL)
#define OPENS(path, flags, what) opens(__LINE__, path, flags, 0, what)

int main(void) {
  char dir[] = "/tmp/oflagsXXXXXX";
  char buf[256];
  struct stat st;
  CHECK(mkdtemp(dir) != NULL && chdir(dir) == 0);
  CHECK(mkdir("d", 0755) == 0 && mkdir("d2", 0755) == 0);
  CHECK(close(open("f", O_CREAT | O_WRONLY, 0644)) == 0);
  CHECK(close(open("d/in", O_CREAT | O_WRONLY, 0644)) == 0);
  CHECK(symlink("d", "ld") == 0 && symlink("ld", "lld") == 0);
  CHECK(symlink("f", "lf") == 0 && symlink("missing", "dangling") == 0);
  CHECK(symlink("loopb", "loopa") == 0 && symlink("loopa", "loopb") == 0);
  CHECK(symlink("d/", "ldslash") == 0 && symlink("f/", "lfslash") == 0);
  CHECK(symlink("missing/", "newslash") == 0);

  /* ln -snf d2 ld */
  ln_snf("d2", "ld");
  CHECK(readlink("ld", buf, sizeof buf) == 2 && memcmp(buf, "d2", 2) == 0);
  FAILS(lstat("d/d2", &st), ENOENT);
  ln_snf("d", "ld");
  CHECK(readlink("ld", buf, sizeof buf) == 1 && buf[0] == 'd');
  FAILS(lstat("d2/d", &st), ENOENT);

  if (open2(".", O_RDONLY, 0) == -1 && errno == ENOSYS) have_openat2 = 0;

  /* A link to a directory. */
  OPENS("ld", O_RDONLY, "d");
  OPENS("ld", O_RDONLY | O_DIRECTORY, "d");
  OPENS("ld", O_PATH, "d");
  OPENS("ld", O_PATH | O_NOFOLLOW, "ld");
  OPEN_FAILS("ld", O_RDONLY | O_NOFOLLOW, ELOOP);
  OPEN_FAILS("ld", O_RDWR | O_NOFOLLOW, ELOOP);
  OPEN_FAILS("ld", O_RDONLY | O_NOFOLLOW | O_CREAT, ELOOP);
  OPEN_FAILS("ld", O_RDONLY | O_DIRECTORY | O_NOFOLLOW, ENOTDIR);
  OPEN_FAILS("ld", O_PATH | O_DIRECTORY | O_NOFOLLOW, ENOTDIR);
  OPEN_FAILS("lld", O_PATH | O_DIRECTORY | O_NOFOLLOW, ENOTDIR);
  OPEN_FAILS("ldslash", O_PATH | O_DIRECTORY | O_NOFOLLOW, ENOTDIR);
  OPEN_FAILS("ld", O_RDWR, EISDIR);
  OPEN_FAILS("ld", O_RDONLY | O_TRUNC, EISDIR);
  OPEN_FAILS("ld", O_RDONLY | O_CREAT, EISDIR);
  OPEN_FAILS("ld", O_RDONLY | O_CREAT | O_EXCL, EEXIST);

  /* To a file. */
  OPENS("lf", O_RDWR | O_CREAT, "f");
  OPENS("lf", O_PATH | O_NOFOLLOW, "lf");
  OPEN_FAILS("lf", O_RDONLY | O_NOFOLLOW, ELOOP);
  OPEN_FAILS("lf", O_RDONLY | O_DIRECTORY, ENOTDIR);
  OPEN_FAILS("lf", O_PATH | O_DIRECTORY, ENOTDIR);
  OPEN_FAILS("lf", O_PATH | O_DIRECTORY | O_NOFOLLOW, ENOTDIR);
  OPEN_FAILS("lf", O_RDWR | O_CREAT | O_EXCL, EEXIST);
  OPEN_FAILS("lfslash", O_RDONLY, ENOTDIR);
  OPEN_FAILS("lfslash", O_PATH, ENOTDIR);
  OPEN_FAILS("lfslash", O_RDWR | O_CREAT, EISDIR);

  /* To nothing, and to itself. */
  OPEN_FAILS("dangling", O_RDONLY, ENOENT);
  OPEN_FAILS("dangling", O_RDONLY | O_NOFOLLOW, ELOOP);
  OPENS("dangling", O_PATH | O_NOFOLLOW, "dangling");
  OPEN_FAILS("dangling", O_RDWR | O_CREAT | O_EXCL, EEXIST);
  OPEN_FAILS("dangling", O_RDWR | O_CREAT | O_NOFOLLOW, ELOOP);
  OPEN_FAILS("newslash", O_RDWR | O_CREAT, EISDIR);
  FAILS(lstat("missing", &st), ENOENT);
  int fd = open("dangling", O_RDWR | O_CREAT, 0644);
  CHECK(fd >= 0 && close(fd) == 0 && unlink("missing") == 0);
  OPEN_FAILS("loopa", O_RDONLY, ELOOP);
  OPEN_FAILS("loopa", O_PATH, ELOOP);
  OPEN_FAILS("loopa/x", O_RDONLY, ELOOP);
  OPEN_FAILS("loopa", O_RDWR | O_CREAT, ELOOP);
  OPEN_FAILS("loopa", O_RDWR | O_CREAT | O_EXCL, EEXIST);
  OPENS("loopa", O_PATH | O_NOFOLLOW, "loopa");

  /* A slash, or `/.`, follows the link and wants a directory. */
  OPENS("ld/", O_PATH | O_DIRECTORY | O_NOFOLLOW, "d");
  OPENS("ld/.", O_PATH | O_DIRECTORY | O_NOFOLLOW, "d");
  OPENS("ld/.", O_RDONLY | O_NOFOLLOW, "d");
  OPENS("d/./in", O_RDONLY, "d/in");
  OPEN_FAILS("lf/", O_PATH | O_NOFOLLOW, ENOTDIR);
  OPEN_FAILS("f/.", O_RDONLY, ENOTDIR);
  OPEN_FAILS("lf/x", O_RDONLY, ENOTDIR);
  OPEN_FAILS("missing/.", O_RDWR | O_CREAT, ENOENT);
  OPEN_FAILS("dangling/.", O_RDWR | O_CREAT, ENOENT);
  OPEN_FAILS("ld/.", O_RDONLY | O_CREAT, EISDIR);
  OPEN_FAILS("ld/.", O_RDONLY | O_CREAT | O_EXCL, EEXIST);
  OPEN_FAILS("missing/", O_RDWR | O_CREAT, EISDIR);
  OPEN_FAILS("missing/x/", O_RDWR | O_CREAT, ENOENT);
  FAILS(lstat("missing", &st), ENOENT);

  /* O_TMPFILE needs a directory, found as by O_DIRECTORY. */
  OPEN_FAILS("ld", O_TMPFILE | O_RDWR | O_NOFOLLOW, ENOTDIR);
  OPEN_FAILS("lf", O_TMPFILE | O_RDWR, ENOTDIR);
  OPEN_FAILS("ld", O_TMPFILE | O_RDONLY, EINVAL);
  OPEN_FAILS("ld", TMPFILE | O_RDWR, EINVAL);
  fd = open("ld", O_TMPFILE | O_RDWR, 0600);
  CHECK(fd >= 0 ? close(fd) == 0 : errno == EOPNOTSUPP);
  /* O_PATH has no use for it, or for O_CREAT, which openat2 says. */
  fd = open("missing", O_PATH | O_CREAT | O_TRUNC, 0644);
  CHECK(fd == -1 && errno == ENOENT);
  if (have_openat2) FAILS(open2("ld", O_PATH | O_CREAT, 0), EINVAL);

  /* Magic links: to where the descriptor is, link or not. */
  int pd = open("d", O_RDONLY), pf = open("f", O_RDWR), pl = open("ld", O_PATH | O_NOFOLLOW);
  int pipes[2];
  CHECK(pd >= 0 && pf >= 0 && pl >= 0 && pipe(pipes) == 0);
  char vd[64], vf[64], vl[64], vp[64];
  snprintf(vd, sizeof vd, "/proc/self/fd/%d", pd);
  snprintf(vf, sizeof vf, "/proc/self/fd/%d", pf);
  snprintf(vl, sizeof vl, "/proc/self/fd/%d", pl);
  snprintf(vp, sizeof vp, "/proc/self/fd/%d", pipes[0]);
  int save = have_openat2;
  have_openat2 = 0; /* (they are never beneath) */
  OPENS(vd, O_RDONLY | O_DIRECTORY, "d");
  OPENS(vf, O_RDWR, "f");
  OPENS(vl, O_PATH, "ld");
  OPEN_FAILS(vl, O_RDONLY, ELOOP);
  OPEN_FAILS(vl, O_PATH | O_DIRECTORY, ENOTDIR);
  OPEN_FAILS(vd, O_RDONLY | O_NOFOLLOW, ELOOP);
  OPEN_FAILS(vd, O_PATH | O_DIRECTORY | O_NOFOLLOW, ENOTDIR);
  OPEN_FAILS(vf, O_RDONLY | O_DIRECTORY, ENOTDIR);
  OPEN_FAILS(vf, O_RDWR | O_CREAT | O_EXCL, EEXIST);
  OPEN_FAILS(vp, O_RDONLY | O_DIRECTORY, ENOTDIR);
  CHECK(symlink(vd, "magic") == 0);
  OPENS("magic", O_RDONLY, "d");
  OPENS("magic/in", O_RDONLY, "d/in");
  have_openat2 = save;

  /* Of openat2's restrictions. */
  if (have_openat2) {
    CHECK(symlink("../f", "d/up") == 0 && symlink("/in", "d/abs") == 0 && symlink("in", "d/l") == 0);
    FAILS(open2("ld", O_RDONLY, NO_SYMLINKS), ELOOP);
    FAILS(open2("ld/in", O_RDONLY, NO_SYMLINKS), ELOOP);
    FAILS(open2("ld", O_RDONLY | O_NOFOLLOW, NO_SYMLINKS), ELOOP);
    FAILS(open2("ld", O_PATH | O_DIRECTORY | O_NOFOLLOW, NO_SYMLINKS), ENOTDIR);
    CHECK((fd = open2("ld", O_PATH | O_NOFOLLOW, NO_SYMLINKS)) >= 0 && close(fd) == 0);
    CHECK((fd = open2("d/../d/in", O_RDONLY, NO_SYMLINKS)) >= 0 && close(fd) == 0);
    FAILS(open2("magic", O_RDONLY, NO_MAGICLINKS), ELOOP);
    FAILS(open2("magic", O_RDONLY, IN_ROOT), ENOENT);
    FAILS(open2(vd, O_RDONLY, NO_MAGICLINKS), ELOOP);
    FAILS(open2(vd, O_RDONLY, BENEATH), EXDEV);
    CHECK((fd = open2("ld", O_RDONLY, NO_MAGICLINKS)) >= 0 && close(fd) == 0);
    dirfd_ = pd;
    FAILS(open2("up", O_RDONLY, BENEATH), EXDEV);
    FAILS(open2("abs", O_RDONLY, BENEATH), EXDEV);
    FAILS(open2("..", O_RDONLY, BENEATH), EXDEV);
    FAILS(open2("up", O_RDONLY, IN_ROOT), ENOENT);
    CHECK((fd = open2("up", O_PATH | O_NOFOLLOW, BENEATH)) >= 0 && close(fd) == 0);
    FAILS(open2("up", O_RDONLY | O_NOFOLLOW, BENEATH), ELOOP);
    CHECK((fd = open2("abs", O_RDONLY, IN_ROOT)) >= 0 && close(fd) == 0);
    CHECK((fd = open2("/../../l", O_RDONLY, IN_ROOT)) >= 0);
    CHECK(fstat(fd, &st) == 0 && close(fd) == 0);
    struct stat in;
    CHECK(stat("d/in", &in) == 0 && in.st_ino == st.st_ino);
    dirfd_ = pf;
    FAILS(open2("in", O_RDONLY, 0), ENOTDIR);
    dirfd_ = 999;
    FAILS(open2("in", O_RDONLY, 0), EBADF);
    dirfd_ = AT_FDCWD;
    CHECK(unlink("d/up") == 0 && unlink("d/abs") == 0 && unlink("d/l") == 0);
  }
  FAILS(openat(pf, "in", O_RDONLY), ENOTDIR);
  FAILS(openat(999, "f", O_RDONLY), EBADF);

  /* O_CREAT with O_DIRECTORY: EINVAL since Linux 6.3, before which it made
   * a file (or failed otherwise on one that's there). */
  fd = open("d", O_RDONLY | O_CREAT | O_DIRECTORY, 0644);
  CHECK(fd == -1 && (errno == EINVAL || errno == EISDIR));

  /* The other calls: a link whose target ends in a slash, a descriptor that
   * is a link, `.` as a name to make or remove. */
  FAILS(stat("lfslash", &st), ENOTDIR);
  CHECK(lstat("lfslash", &st) == 0 && S_ISLNK(st.st_mode));
  FAILS(access("lfslash", F_OK), ENOTDIR);
  FAILS(fstatat(AT_FDCWD, "f/.", &st, AT_SYMLINK_NOFOLLOW), ENOTDIR);
  CHECK(stat(vl, &st) == 0 && S_ISLNK(st.st_mode));
  CHECK(fstatat(pl, "", &st, AT_EMPTY_PATH) == 0 && S_ISLNK(st.st_mode));
  CHECK(readlinkat(pl, "", buf, sizeof buf) == 1 && buf[0] == 'd');
  FAILS(linkat(AT_FDCWD, "lfslash", AT_FDCWD, "h", AT_SYMLINK_FOLLOW), ENOTDIR);
  FAILS(mkdir("missing/.", 0755), ENOENT);
  FAILS(mkdir("d/.", 0755), EEXIST);
  FAILS(symlink("x", "f/."), ENOTDIR);
  FAILS(rmdir("d2/."), EINVAL);
  FAILS(rmdir("d/.."), ENOTEMPTY);
  FAILS(rename("d2/.", "d3"), EBUSY);
  FAILS(rename("d2", "d/."), EBUSY);
  CHECK(stat("d2", &st) == 0 && lstat("missing", &st) == -1 && lstat("d3", &st) == -1);
  char *none[] = {NULL};
  FAILS(execve("f/", none, none), ENOTDIR);
  FAILS(execve("loopa", none, none), ELOOP);
  FAILS(syscall(SYS_execveat, AT_FDCWD, "lf", none, none, AT_SYMLINK_NOFOLLOW), ELOOP);

  close(pd), close(pf), close(pl);
  const char *files[] = {"d/in", "f", "ld", "lld", "lf", "dangling", "loopa", "loopb",
                         "ldslash", "lfslash", "newslash", "magic"};
  for (unsigned i = 0; i < sizeof files / sizeof *files; i++) CHECK(unlink(files[i]) == 0);
  CHECK(rmdir("d") == 0 && rmdir("d2") == 0 && chdir("/") == 0 && rmdir(dir) == 0);
  printf("PASS\n");
  return 0;
}
