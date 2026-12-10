/* A trailing slash makes the last component a directory to look up (Linux's
 * LOOKUP_FOLLOW | LOOKUP_DIRECTORY in path_lookupat): a symlink there is
 * followed even by lstat, O_NOFOLLOW, AT_SYMLINK_NOFOLLOW and readlink, and
 * anything that isn't a directory is ENOTDIR. The calls that act on a name
 * itself (unlink, rmdir, rename, and creating a non-directory) have rules of
 * their own for it, from fs/namei.c. `find dir-link/` opens its start with
 * O_NOFOLLOW|O_DIRECTORY, which must work. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/xattr.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)
#define FAILS(call, e) do { errno = 0; CHECK((call) == -1 && errno == (e)); } while (0)

int main(void) {
  char dir[] = "/tmp/slashXXXXXX";
  CHECK(mkdtemp(dir) != NULL);
  CHECK(chdir(dir) == 0);
  CHECK(mkdir("d", 0755) == 0);
  int fd = open("d/inside", O_CREAT | O_WRONLY, 0644);
  CHECK(fd >= 0);
  close(fd);
  fd = open("f", O_CREAT | O_WRONLY, 0644);
  CHECK(fd >= 0);
  close(fd);
  CHECK(symlink("d", "ld") == 0);
  CHECK(symlink("f", "lf") == 0);
  CHECK(symlink("ld", "lld") == 0);
  CHECK(symlink("missing", "dangling") == 0);

  struct stat d, st;
  CHECK(stat("d", &d) == 0);

  /* lstat / fstatat(AT_SYMLINK_NOFOLLOW) / statx follow through the slash. */
  CHECK(lstat("ld", &st) == 0 && S_ISLNK(st.st_mode));
  CHECK(lstat("ld/", &st) == 0 && S_ISDIR(st.st_mode) && st.st_ino == d.st_ino);
  CHECK(lstat("lld/", &st) == 0 && st.st_ino == d.st_ino);
  CHECK(fstatat(AT_FDCWD, "ld/", &st, AT_SYMLINK_NOFOLLOW) == 0 && st.st_ino == d.st_ino);
  CHECK(lstat("ld/.", &st) == 0 && st.st_ino == d.st_ino);
  struct statx sx;
  CHECK(statx(AT_FDCWD, "ld/", AT_SYMLINK_NOFOLLOW, STATX_INO, &sx) == 0 && sx.stx_ino == d.st_ino);
  FAILS(lstat("lf/", &st), ENOTDIR);
  FAILS(lstat("f/", &st), ENOTDIR);
  FAILS(stat("lf/", &st), ENOTDIR);
  FAILS(lstat("dangling/", &st), ENOENT);
  FAILS(lstat("nothing/", &st), ENOENT);

  /* open: O_NOFOLLOW doesn't apply to a final component the slash follows. */
  FAILS(open("ld", O_RDONLY | O_NOFOLLOW), ELOOP);
  fd = open("ld/", O_RDONLY | O_NOFOLLOW | O_DIRECTORY);
  CHECK(fd >= 0);
  CHECK(fstat(fd, &st) == 0 && st.st_ino == d.st_ino);
  close(fd);
  fd = openat(AT_FDCWD, "lld/", O_RDONLY | O_NOFOLLOW);
  CHECK(fd >= 0);
  close(fd);
  FAILS(open("lf/", O_RDONLY | O_NOFOLLOW), ENOTDIR);
  FAILS(open("f/", O_RDONLY), ENOTDIR);
  /* O_CREAT with a trailing slash: open(2) can't make a directory. */
  FAILS(open("newfile/", O_CREAT | O_WRONLY, 0644), EISDIR);
  FAILS(open("f/", O_CREAT | O_WRONLY, 0644), EISDIR);
  FAILS(access("newfile", F_OK), ENOENT);

  /* readlink of "link/" names the directory, which isn't a link. */
  char buf[64];
  CHECK(readlink("ld", buf, sizeof buf) == 1);
  FAILS(readlink("ld/", buf, sizeof buf), EINVAL);
  FAILS(readlink("lf/", buf, sizeof buf), ENOTDIR);

  /* The *at calls that take AT_SYMLINK_NOFOLLOW act on the directory. */
  CHECK(fchownat(AT_FDCWD, "ld/", (uid_t)-1, (gid_t)-1, AT_SYMLINK_NOFOLLOW) == 0);
  FAILS(fchownat(AT_FDCWD, "lf/", (uid_t)-1, (gid_t)-1, AT_SYMLINK_NOFOLLOW), ENOTDIR);
  struct timespec ts[2] = {{1000000, 0}, {2000000, 0}};
  CHECK(utimensat(AT_FDCWD, "ld/", ts, AT_SYMLINK_NOFOLLOW) == 0);
  CHECK(stat("d", &st) == 0 && st.st_mtime == 2000000);
  CHECK(lstat("ld", &st) == 0 && st.st_mtime != 2000000);
  FAILS(utimensat(AT_FDCWD, "lf/", ts, AT_SYMLINK_NOFOLLOW), ENOTDIR);
  FAILS(chmod("f/", 0600), ENOTDIR);
  FAILS(truncate("f/", 0), ENOTDIR);
  FAILS(access("f/", F_OK), ENOTDIR);
  CHECK(access("ld/", F_OK) == 0);
  errno = 0;
  CHECK(lgetxattr("lf/", "user.x", buf, sizeof buf) == -1 && errno == ENOTDIR);

  /* unlink: a directory is EISDIR, anything else ENOTDIR — the link too. */
  FAILS(unlink("f/"), ENOTDIR);
  FAILS(unlink("lf/"), ENOTDIR);
  FAILS(unlink("ld/"), ENOTDIR);
  FAILS(unlink("d/"), EISDIR);
  FAILS(unlink("nothing/"), ENOENT);
  CHECK(access("f", F_OK) == 0 && lstat("ld", &st) == 0 && lstat("lf", &st) == 0);

  /* rmdir: the slash doesn't follow the link it removes. */
  FAILS(rmdir("ld/"), ENOTDIR);
  FAILS(rmdir("f/"), ENOTDIR);
  CHECK(lstat("ld", &st) == 0 && S_ISLNK(st.st_mode) && stat("d", &st) == 0);
  CHECK(mkdir("new/", 0755) == 0);
  CHECK(stat("new", &st) == 0 && S_ISDIR(st.st_mode));
  CHECK(rmdir("new/") == 0);
  FAILS(mkdir("f/", 0755), EEXIST);

  /* rename: unless the source is a directory, a slash on either is ENOTDIR. */
  FAILS(rename("f/", "g"), ENOTDIR);
  FAILS(rename("f", "g/"), ENOTDIR);
  FAILS(rename("ld/", "g"), ENOTDIR);
  FAILS(rename("lf", "g/"), ENOTDIR);
  CHECK(access("f", F_OK) == 0 && access("g", F_OK) == -1);
  CHECK(rename("d/", "e/") == 0);
  CHECK(rename("e", "d/") == 0);
  CHECK(stat("d", &st) == 0 && S_ISDIR(st.st_mode));

  /* Making a non-directory "name/": EEXIST if it's there, else ENOENT. */
  FAILS(symlink("d", "s/"), ENOENT);
  FAILS(symlink("d", "f/"), EEXIST);
  FAILS(mknod("n/", S_IFIFO | 0644, 0), ENOENT);
  FAILS(mkfifo("f/", 0644), EEXIST);
  FAILS(link("f", "h/"), ENOENT);
  FAILS(link("f", "d/"), EEXIST);
  FAILS(link("ld/", "h"), EPERM);
  FAILS(access("s", F_OK), ENOENT);
  FAILS(access("n", F_OK), ENOENT);
  FAILS(access("h", F_OK), ENOENT);

  /* Clean up. */
  CHECK(unlink("dangling") == 0 && unlink("lld") == 0 && unlink("lf") == 0);
  CHECK(unlink("ld") == 0 && unlink("f") == 0 && unlink("d/inside") == 0);
  CHECK(rmdir("d/") == 0);
  CHECK(chdir("/") == 0 && rmdir(dir) == 0);
  printf("PASS\n");
  return 0;
}
