/* A directory read while its entries are removed returns every entry once:
 * what was neither added nor removed since the directory was opened is not
 * skipped, whatever went before it. `rm -r` relies on it — it unlinks the
 * entries one `getdents` returned and asks for more — and a directory of
 * more entries than fit one buffer was left half full ("Directory not
 * empty") when the place a reader had got to was a count of entries.
 *
 * Also: every entry once when nothing changes, however small the buffer,
 * and a position from telldir() names the same next entry when the reader
 * comes back to it. */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)

#define FILES 1500

struct linux_dirent64 {
  unsigned long long d_ino;
  long long d_off;
  unsigned short d_reclen;
  unsigned char d_type;
  char d_name[];
};

static char dir[64];

static void fill(void) {
  char path[128];
  for (int i = 0; i < FILES; i++) {
    /* Names of several lengths, as a real tree has. */
    snprintf(path, sizeof path, "%s/%s%d", dir, i % 3 ? "f" : "a-longer-name-", i);
    int fd = open(path, O_CREAT | O_WRONLY, 0600);
    CHECK(fd >= 0);
    close(fd);
  }
}

static int dots(const char *n) { return !strcmp(n, ".") || !strcmp(n, ".."); }

/* The number at the end of one of fill()'s names. */
static int number(const char *n) {
  const char *p = n + strlen(n);
  while (p > n && p[-1] >= '0' && p[-1] <= '9') p--;
  CHECK(*p);
  return atoi(p);
}

static int count(void) {
  DIR *d = opendir(dir);
  struct dirent *e;
  int n = 0;
  CHECK(d);
  while ((e = readdir(d)))
    if (!dots(e->d_name)) n++;
  closedir(d);
  return n;
}

/* All of it in a new directory made from `template`; 0 if none can be made
 * there. */
static int check_in(const char *template) {
  char path[128], next[64], buf[512];
  static unsigned char seen[FILES];
  struct dirent *e;
  DIR *d;
  int n, fd;

  snprintf(dir, sizeof dir, "%s", template);
  if (!mkdtemp(dir)) return 0;
  memset(seen, 0, sizeof seen);

  /* rm -r, as libc reads a directory. */
  fill();
  CHECK(count() == FILES);
  CHECK((d = opendir(dir)));
  n = 0;
  while ((e = readdir(d))) {
    if (dots(e->d_name)) continue;
    snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
    CHECK(unlink(path) == 0);
    n++;
  }
  closedir(d);
  printf("%s: removed=%d left=%d\n", template, n, count());
  CHECK(n == FILES);
  CHECK(count() == 0);

  /* The same a few entries at a time, the buffer a small one. */
  fill();
  CHECK((fd = open(dir, O_RDONLY | O_DIRECTORY)) >= 0);
  n = 0;
  for (;;) {
    long got = syscall(SYS_getdents64, fd, buf, sizeof buf);
    CHECK(got >= 0);
    if (got == 0) break;
    for (long at = 0; at < got;) {
      struct linux_dirent64 *r = (void *)(buf + at);
      at += r->d_reclen;
      if (dots(r->d_name)) continue;
      snprintf(path, sizeof path, "%s/%s", dir, r->d_name);
      CHECK(unlink(path) == 0);
      n++;
    }
  }
  /* At the end it stays there. */
  CHECK(syscall(SYS_getdents64, fd, buf, sizeof buf) == 0);
  close(fd);
  printf("%s: removed=%d left=%d\n", template, n, count());
  CHECK(n == FILES);
  CHECK(count() == 0);

  /* Nothing changing: each entry once, and `.` and `..` with them. */
  fill();
  CHECK((fd = open(dir, O_RDONLY | O_DIRECTORY)) >= 0);
  n = 0;
  int dot = 0;
  for (;;) {
    long got = syscall(SYS_getdents64, fd, buf, sizeof buf);
    CHECK(got >= 0);
    if (got == 0) break;
    for (long at = 0; at < got;) {
      struct linux_dirent64 *r = (void *)(buf + at);
      at += r->d_reclen;
      if (dots(r->d_name)) {
        dot++;
        continue;
      }
      int i = number(r->d_name);
      CHECK(i >= 0 && i < FILES && !seen[i]);
      seen[i] = 1;
      n++;
    }
  }
  CHECK(n == FILES && dot == 2);
  /* Back at the start, all of them again. */
  CHECK(lseek(fd, 0, SEEK_SET) == 0);
  n = 0;
  for (long got; (got = syscall(SYS_getdents64, fd, buf, sizeof buf)) > 0;)
    for (long at = 0; at < got; n++) at += ((struct linux_dirent64 *)(buf + at))->d_reclen;
  CHECK(n == FILES + 2);
  /* A buffer too small for one entry is an error, not the end. */
  CHECK(lseek(fd, 0, SEEK_SET) == 0);
  CHECK(syscall(SYS_getdents64, fd, buf, 8) == -1 && errno == EINVAL);
  close(fd);

  /* A position names the entry that comes next, when the reader comes
   * back to it after reading on. */
  CHECK((d = opendir(dir)));
  for (int i = 0; i < 100; i++) CHECK(readdir(d));
  long pos = telldir(d);
  CHECK(pos >= 0);
  CHECK((e = readdir(d)));
  snprintf(next, sizeof next, "%s", e->d_name);
  for (int i = 0; i < 300; i++) CHECK(readdir(d));
  seekdir(d, pos);
  CHECK((e = readdir(d)) && !strcmp(e->d_name, next));
  rewinddir(d);
  n = 0;
  while ((e = readdir(d))) n++;
  CHECK(n == FILES + 2);
  closedir(d);

  /* Gone with what it holds. */
  CHECK((d = opendir(dir)));
  while ((e = readdir(d))) {
    if (dots(e->d_name)) continue;
    snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
    CHECK(unlink(path) == 0);
  }
  closedir(d);
  CHECK(rmdir(dir) == 0);
  return 1;
}

int main(void) {
  CHECK(check_in("/tmp/dir_remove.XXXXXX"));
  /* And in the root, which the test's guest has a file system of another
   * kind for (one over another); a host's is not ours to write to. */
  if (!check_in("/dir_remove.XXXXXX")) printf("nothing made in /: errno %d\n", errno);
  printf("PASS\n");
  return 0;
}
