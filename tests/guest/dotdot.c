/* `..` is the parent of the directory a lookup has reached, not of the name
 * written before it (fs/namei.c walks a component at a time): a name before
 * `..` that is missing is ENOENT and one that isn't a directory ENOTDIR,
 * though what the rest of the path names is there, and a symlink before `..`
 * is followed first. gcc looks an `#include <sysdeps/../math/w_exp.c>` up in
 * each include directory in turn and relies on the ones with no `sysdeps`
 * failing: glibc's build takes the wrong file otherwise. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)
#define FAILS(call, e) do { errno = 0; CHECK((call) == -1 && errno == (e)); } while (0)

static void touch(const char *path) {
  int fd = open(path, O_CREAT | O_WRONLY, 0644);
  CHECK(fd >= 0);
  close(fd);
}

int main(void) {
  char dir[] = "/tmp/dotdotXXXXXX";
  char path[256];
  struct stat st, want;
  CHECK(mkdtemp(dir) != NULL);
  CHECK(chdir(dir) == 0);
  CHECK(mkdir("d", 0755) == 0);
  CHECK(mkdir("d/sub", 0755) == 0);
  CHECK(mkdir("other", 0755) == 0);
  CHECK(mkdir("other/deep", 0755) == 0);
  touch("f");
  touch("d/f");
  touch("other/f");
  CHECK(symlink("other/deep", "link") == 0);
  CHECK(symlink("missing", "dangling") == 0);
  CHECK(symlink("f", "lf") == 0);

  /* A directory that is there. */
  CHECK(stat("f", &want) == 0);
  CHECK(stat("d/../f", &st) == 0 && st.st_ino == want.st_ino);
  CHECK(stat("d/sub/../../f", &st) == 0 && st.st_ino == want.st_ino);
  CHECK(stat("./d/./sub/.././../f", &st) == 0 && st.st_ino == want.st_ino);
  CHECK(stat("d//sub//..//..//f", &st) == 0 && st.st_ino == want.st_ino);

  /* One that isn't: relative, absolute, and through a descriptor. */
  FAILS(stat("nonexist/../f", &st), ENOENT);
  FAILS(lstat("nonexist/../f", &st), ENOENT);
  FAILS(access("nonexist/../f", F_OK), ENOENT);
  FAILS(open("nonexist/../f", O_RDONLY), ENOENT);
  FAILS(open("d/nonexist/../f", O_RDONLY), ENOENT);
  FAILS(open("nonexist/sub/../../f", O_RDONLY), ENOENT);
  FAILS(stat("nonexist/..", &st), ENOENT);
  FAILS(stat("nonexist/../", &st), ENOENT);
  FAILS(chdir("nonexist/.."), ENOENT);
  snprintf(path, sizeof path, "%s/nonexist/../f", dir);
  FAILS(open(path, O_RDONLY), ENOENT);
  FAILS(stat(path, &st), ENOENT);
  int dfd = open(".", O_RDONLY | O_DIRECTORY);
  CHECK(dfd >= 0);
  FAILS(openat(dfd, "nonexist/../f", O_RDONLY), ENOENT);
  FAILS(fstatat(dfd, "nonexist/../f", &st, 0), ENOENT);
  int fd = openat(dfd, "d/../f", O_RDONLY);
  CHECK(fd >= 0);
  close(fd);
  close(dfd);
  FAILS(stat("dangling/../f", &st), ENOENT);

  /* Nothing is made or removed through one either. */
  FAILS(open("nonexist/../new", O_CREAT | O_WRONLY, 0644), ENOENT);
  FAILS(mkdir("nonexist/../newdir", 0755), ENOENT);
  FAILS(mkdir("nonexist/..", 0755), ENOENT);
  FAILS(symlink("f", "nonexist/../newlink"), ENOENT);
  FAILS(link("f", "nonexist/../newhard"), ENOENT);
  FAILS(link("nonexist/../f", "newhard"), ENOENT);
  FAILS(rename("f", "nonexist/../moved"), ENOENT);
  FAILS(rename("nonexist/../f", "moved"), ENOENT);
  FAILS(unlink("nonexist/../f"), ENOENT);
  FAILS(rmdir("nonexist/../d/sub"), ENOENT);
  FAILS(chmod("nonexist/../f", 0600), ENOENT);
  FAILS(truncate("nonexist/../f", 0), ENOENT);
  FAILS(readlink("nonexist/../link", path, sizeof path), ENOENT);
  FAILS(access("nonexist", F_OK), ENOENT);
  FAILS(access("new", F_OK), ENOENT);
  FAILS(access("newdir", F_OK), ENOENT);
  FAILS(access("moved", F_OK), ENOENT);
  CHECK(access("f", F_OK) == 0);

  /* A file has no parent to go up to. */
  FAILS(stat("f/../f", &st), ENOTDIR);
  FAILS(open("f/../f", O_RDONLY), ENOTDIR);
  FAILS(stat("f/..", &st), ENOTDIR);
  FAILS(stat("lf/../f", &st), ENOTDIR);
  FAILS(open("d/f/../f", O_RDONLY), ENOTDIR);
  FAILS(mkdir("f/../newdir", 0755), ENOTDIR);
  FAILS(access("newdir", F_OK), ENOENT);

  /* A symlink's `..` is its destination's parent. */
  CHECK(stat("other/f", &want) == 0);
  CHECK(stat("link/../f", &st) == 0 && st.st_ino == want.st_ino);
  CHECK(lstat("link/../f", &st) == 0 && st.st_ino == want.st_ino);
  fd = open("link/../f", O_RDONLY);
  CHECK(fd >= 0);
  CHECK(fstat(fd, &st) == 0 && st.st_ino == want.st_ino);
  close(fd);
  CHECK(stat("other", &want) == 0);
  CHECK(stat("link/..", &st) == 0 && st.st_ino == want.st_ino);
  CHECK(stat(".", &want) == 0);
  CHECK(stat("link/../..", &st) == 0 && st.st_ino == want.st_ino);
  touch("link/../made");
  CHECK(access("other/made", F_OK) == 0);
  FAILS(access("made", F_OK), ENOENT);
  CHECK(chdir("link/..") == 0);
  CHECK(getcwd(path, sizeof path) != NULL);
  CHECK(strlen(path) > 6 && strcmp(path + strlen(path) - 6, "/other") == 0);
  CHECK(chdir("..") == 0);

  /* `..` at the root stays there. */
  CHECK(stat("/", &want) == 0);
  CHECK(stat("/..", &st) == 0 && st.st_ino == want.st_ino);
  CHECK(stat("/../../tmp/..", &st) == 0 && st.st_ino == want.st_ino);

  printf("PASS\n");
  return 0;
}
