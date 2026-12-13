/* An empty path names nothing: every call that takes a path fails ENOENT for
 * "" (Linux's getname_flags), unless it was given AT_EMPTY_PATH (or a kin)
 * where it takes one, which makes "" its descriptor (or, for AT_FDCWD, the
 * cwd). dash's `[ -x "" ]` is faccessat(AT_FDCWD, "", X_OK, AT_EACCESS);
 * Debian's maintainer scripts run what it says is there. readlinkat("")
 * looks up its descriptor, which is ENOENT for anything but a symlink
 * opened O_PATH|O_NOFOLLOW; utimensat(fd, NULL) is futimens. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <sys/xattr.h>
#include <unistd.h>
#include <utime.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)
#define FAILS(call, e) do { errno = 0; CHECK((call) == -1 && errno == (e)); } while (0)

#ifndef AT_EMPTY_PATH
#define AT_EMPTY_PATH 0x1000
#endif

int main(void) {
  char dir[] = "/tmp/emptyXXXXXX";
  CHECK(mkdtemp(dir) != NULL);
  CHECK(chdir(dir) == 0);
  int fd = open("f", O_CREAT | O_RDWR, 0755);
  CHECK(fd >= 0);
  CHECK(write(fd, "data", 4) == 4);
  CHECK(symlink("f", "lf") == 0);
  int dfd = open(".", O_RDONLY | O_DIRECTORY);
  CHECK(dfd >= 0);
  struct stat st, fst;
  CHECK(fstat(fd, &fst) == 0);

  /* Opening. */
  FAILS(open("", O_RDONLY), ENOENT);
  FAILS(open("", O_CREAT | O_WRONLY, 0644), ENOENT);
  FAILS(openat(AT_FDCWD, "", O_RDONLY), ENOENT);
  FAILS(openat(dfd, "", O_RDONLY), ENOENT);
  FAILS(openat(dfd, "", O_PATH), ENOENT);
  FAILS(creat("", 0644), ENOENT);
#ifdef SYS_openat2
  {
    unsigned long long how[3] = {O_RDONLY, 0, 0};
    FAILS(syscall(SYS_openat2, AT_FDCWD, "", how, sizeof how), ENOENT);
    how[0] = O_PATH;
    how[2] = 2; /* RESOLVE_NO_MAGICLINKS */
    int dir = syscall(SYS_openat2, AT_FDCWD, "/proc/thread-self/fd/", how, sizeof how);
    CHECK(dir >= 0);
    char n[32];
    snprintf(n, sizeof n, "%d", fd);
    FAILS(syscall(SYS_openat2, dir, n, how, sizeof how), ELOOP);
    FAILS(syscall(SYS_openat2, AT_FDCWD, "/proc/self/exe", how, sizeof how), ELOOP);
    close(dir);
  }
#endif

  /* access: `[ -x "" ]` and `[ -e "" ]` are false. */
  FAILS(access("", F_OK), ENOENT);
  FAILS(access("", X_OK), ENOENT);
  FAILS(faccessat(AT_FDCWD, "", X_OK, AT_EACCESS), ENOENT);
  FAILS(syscall(SYS_faccessat, AT_FDCWD, "", X_OK), ENOENT);
  FAILS(syscall(SYS_faccessat, dfd, "", F_OK), ENOENT);
#ifdef SYS_faccessat2
  FAILS(syscall(SYS_faccessat2, AT_FDCWD, "", X_OK, 0), ENOENT);
  CHECK(syscall(SYS_faccessat2, fd, "", X_OK, AT_EMPTY_PATH) == 0);
  CHECK(syscall(SYS_faccessat2, AT_FDCWD, "", F_OK, AT_EMPTY_PATH) == 0);
  FAILS(syscall(SYS_faccessat2, 1000, "", F_OK, AT_EMPTY_PATH), EBADF);
#endif

  /* The stat family: AT_EMPTY_PATH stats the descriptor (or the cwd). */
  FAILS(stat("", &st), ENOENT);
  FAILS(lstat("", &st), ENOENT);
  FAILS(fstatat(AT_FDCWD, "", &st, 0), ENOENT);
  FAILS(fstatat(dfd, "", &st, AT_SYMLINK_NOFOLLOW), ENOENT);
  CHECK(fstatat(fd, "", &st, AT_EMPTY_PATH) == 0 && st.st_ino == fst.st_ino);
  CHECK(fstatat(AT_FDCWD, "", &st, AT_EMPTY_PATH) == 0 && S_ISDIR(st.st_mode));
  struct statx sx;
  FAILS(statx(AT_FDCWD, "", 0, STATX_INO, &sx), ENOENT);
  CHECK(statx(fd, "", AT_EMPTY_PATH, STATX_INO, &sx) == 0 && sx.stx_ino == fst.st_ino);
  struct statfs sf;
  FAILS(statfs("", &sf), ENOENT);

  /* readlink: the descriptor itself, which isn't a link here. */
  char buf[64];
  FAILS(readlink("", buf, sizeof buf), ENOENT);
  FAILS(readlinkat(AT_FDCWD, "", buf, sizeof buf), ENOENT);
  FAILS(readlinkat(dfd, "", buf, sizeof buf), ENOENT);
  FAILS(readlinkat(fd, "", buf, sizeof buf), ENOENT);
  FAILS(readlinkat(1000, "", buf, sizeof buf), EBADF);
  /* A symlink opened O_PATH|O_NOFOLLOW is the link itself (without O_PATH,
   * O_NOFOLLOW refuses it): readlinkat(fd, "") reads it, fstat sees a
   * link, and it's not for reading. */
  FAILS(open("lf", O_RDONLY | O_NOFOLLOW), ELOOP);
  int lfd = open("lf", O_PATH | O_NOFOLLOW);
  CHECK(lfd >= 0);
  memset(buf, 0, sizeof buf);
  CHECK(readlinkat(lfd, "", buf, sizeof buf) == 1 && strcmp(buf, "f") == 0);
  CHECK(fstat(lfd, &st) == 0 && S_ISLNK(st.st_mode));
  CHECK(fstatat(lfd, "", &st, AT_EMPTY_PATH) == 0 && S_ISLNK(st.st_mode));
  FAILS(read(lfd, buf, sizeof buf), EBADF);
  close(lfd);

  /* Directories and names. */
  FAILS(chdir(""), ENOENT);
  FAILS(mkdir("", 0755), ENOENT);
  FAILS(mkdirat(dfd, "", 0755), ENOENT);
  FAILS(mknod("", S_IFIFO | 0644, 0), ENOENT);
  FAILS(mknodat(dfd, "", S_IFIFO | 0644, 0), ENOENT);
  FAILS(mkfifo("", 0644), ENOENT);
  FAILS(unlink(""), ENOENT);
  FAILS(unlinkat(dfd, "", 0), ENOENT);
  FAILS(unlinkat(dfd, "", AT_REMOVEDIR), ENOENT);
  FAILS(rmdir(""), ENOENT);
  FAILS(rename("", "g"), ENOENT);
  FAILS(rename("f", ""), ENOENT);
  FAILS(renameat(dfd, "", dfd, "g"), ENOENT);
  FAILS(renameat(dfd, "f", dfd, ""), ENOENT);
  FAILS(link("", "g"), ENOENT);
  FAILS(link("f", ""), ENOENT);
  FAILS(linkat(dfd, "", dfd, "g", 0), ENOENT);
  FAILS(linkat(dfd, "f", dfd, "", 0), ENOENT);
  FAILS(linkat(dfd, "f", dfd, "", AT_EMPTY_PATH), ENOENT);
  FAILS(symlink("", "g"), ENOENT);
  FAILS(symlink("f", ""), ENOENT);
  FAILS(symlinkat("f", dfd, ""), ENOENT);
  CHECK(access("g", F_OK) == -1); /* none of those made it */
  CHECK(access("f", F_OK) == 0);

  /* Attributes. */
  FAILS(chmod("", 0644), ENOENT);
  FAILS(fchmodat(AT_FDCWD, "", 0644, 0), ENOENT);
  FAILS(chown("", -1, -1), ENOENT);
  FAILS(lchown("", -1, -1), ENOENT);
  FAILS(fchownat(AT_FDCWD, "", -1, -1, 0), ENOENT);
  FAILS(fchownat(dfd, "", -1, -1, AT_SYMLINK_NOFOLLOW), ENOENT);
  CHECK(fchownat(fd, "", -1, -1, AT_EMPTY_PATH) == 0);
  FAILS(truncate("", 0), ENOENT);
  FAILS(utime("", NULL), ENOENT);
  FAILS(utimes("", NULL), ENOENT);
  FAILS(utimensat(AT_FDCWD, "", NULL, 0), ENOENT);
  FAILS(utimensat(dfd, "", NULL, 0), ENOENT);
  CHECK(utimensat(fd, "", NULL, AT_EMPTY_PATH) == 0);
  /* A NULL path (not an empty one) is the descriptor: futimens. */
  CHECK(syscall(SYS_utimensat, fd, NULL, NULL, 0) == 0);
  FAILS(getxattr("", "user.x", buf, sizeof buf), ENOENT);
  FAILS(lgetxattr("", "user.x", buf, sizeof buf), ENOENT);
  FAILS(setxattr("", "user.x", "v", 1, 0), ENOENT);
  FAILS(listxattr("", buf, sizeof buf), ENOENT);
  FAILS(removexattr("", "user.x"), ENOENT);

  /* exec: "" is ENOENT, before any argument is looked at. */
  char *argv[] = {"x", NULL};
  FAILS(execve("", argv, NULL), ENOENT);
  FAILS(syscall(SYS_execveat, AT_FDCWD, "", argv, NULL, 0), ENOENT);
  FAILS(syscall(SYS_execveat, dfd, "", argv, NULL, 0), ENOENT);
  /* With AT_EMPTY_PATH, a directory's descriptor is no program. */
  FAILS(syscall(SYS_execveat, dfd, "", argv, NULL, AT_EMPTY_PATH), EACCES);

  /* What a shell's `[ -x "" ]` runs, from a child, as dash does it. */
  pid_t pid = fork();
  CHECK(pid >= 0);
  if (pid == 0) _exit(faccessat(AT_FDCWD, "", X_OK, AT_EACCESS) == 0 ? 1 : errno == ENOENT ? 0 : 2);
  int status;
  CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);

  close(fd);
  close(dfd);
  CHECK(unlink("lf") == 0 && unlink("f") == 0);
  CHECK(chdir("/") == 0 && rmdir(dir) == 0);
  printf("PASS\n");
  return 0;
}
