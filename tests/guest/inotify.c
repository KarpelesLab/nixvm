/* inotify, as Linux has it (fs/notify/inotify, include/linux/fsnotify.h):
 * which events each file operation raises, on the watched inode and for the
 * entries of a watched directory, in which order; the watch flags; watch
 * descriptors; the descriptor's read, poll and limits. Passes on Linux as
 * any user; the mount part wants CAP_SYS_ADMIN (`unshare -Urm ./inotify`),
 * the limits part a writable /proc/sys/fs/inotify (root), and both are
 * skipped without. */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <grp.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/inotify.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/select.h>
#include <sys/sendfile.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <sys/xattr.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)

#ifndef IN_MASK_CREATE
#define IN_MASK_CREATE 0x10000000
#endif
#ifndef RENAME_EXCHANGE
#define RENAME_EXCHANGE 2
#endif

static char base[200];

static const char *at(const char *name) {
  static char bufs[8][400];
  static int i;
  char *b = bufs[i++ & 7];
  snprintf(b, 400, "%s/%s", base, name);
  return b;
}

/* ---- reading events ---- */

struct ev {
  int wd;
  uint32_t mask, cookie;
  char name[300];
  int has_name;
};

static char rbuf[1 << 16];
static size_t rlen, rpos;

/* The next queued event of `fd` (non-blocking): 0 if there is none. */
static int next_ev(int fd, struct ev *e) {
  if (rpos == rlen) {
    ssize_t n = read(fd, rbuf, sizeof rbuf);
    if (n < 0) {
      CHECK(errno == EAGAIN);
      return 0;
    }
    CHECK(n >= (ssize_t)sizeof(struct inotify_event));
    rlen = n;
    rpos = 0;
  }
  struct inotify_event *ie = (struct inotify_event *)(rbuf + rpos);
  CHECK(rpos + sizeof *ie + ie->len <= rlen);
  e->wd = ie->wd;
  e->mask = ie->mask;
  e->cookie = ie->cookie;
  e->has_name = ie->len != 0;
  e->name[0] = 0;
  if (ie->len) {
    /* Padded with NULs to a multiple of the header's size, one at least. */
    CHECK(ie->len % 16 == 0 && ie->name[ie->len - 1] == 0);
    CHECK(ie->len == (strlen(ie->name) + 1 + 15) / 16 * 16);
    snprintf(e->name, sizeof e->name, "%s", ie->name);
  }
  rpos += sizeof *ie + ie->len;
  return 1;
}

static int failed_line;

/* The next event is exactly this one (`name` NULL: it has none). */
static uint32_t expect_at(int line, int fd, int wd, uint32_t mask, const char *name) {
  struct ev e;
  if (!next_ev(fd, &e)) {
    printf("FAIL: line %d: no event, wanted wd %d mask %#x name %s\n", line, wd, mask, name ? name : "-");
    exit(1);
  }
  if (e.wd != wd || e.mask != mask || e.has_name != (name != NULL) || (name && strcmp(name, e.name))) {
    printf("FAIL: line %d: got wd %d mask %#x name %s, wanted wd %d mask %#x name %s\n", line, e.wd, e.mask,
           e.has_name ? e.name : "-", wd, mask, name ? name : "-");
    exit(1);
  }
  (void)failed_line;
  return e.cookie;
}
#define EXPECT(fd, wd, mask, name) expect_at(__LINE__, fd, wd, mask, name)

static void none_at(int line, int fd) {
  struct ev e;
  if (next_ev(fd, &e)) {
    printf("FAIL: line %d: unexpected event wd %d mask %#x name %s\n", line, e.wd, e.mask, e.has_name ? e.name : "-");
    exit(1);
  }
}
#define NONE(fd) none_at(__LINE__, fd)

static void drain(int fd) {
  struct ev e;
  while (next_ev(fd, &e)) {
  }
}

static void put(const char *path, const char *text) {
  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  CHECK(fd >= 0 && write(fd, text, strlen(text)) == (ssize_t)strlen(text));
  close(fd);
}

static int instance(void) {
  int fd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
  CHECK(fd >= 0);
  return fd;
}

/* ---- the calls and their errors ---- */

static void test_calls(void) {
  CHECK(inotify_init1(0x1234) < 0 && errno == EINVAL);
  int plain = inotify_init();
  CHECK(plain >= 0 && !(fcntl(plain, F_GETFL) & O_NONBLOCK) && !(fcntl(plain, F_GETFD) & FD_CLOEXEC));
  close(plain);
  int fd = instance();
  int fl = fcntl(fd, F_GETFL);
  CHECK((fl & O_NONBLOCK) && (fl & O_ACCMODE) == O_RDONLY && (fcntl(fd, F_GETFD) & FD_CLOEXEC));
  char proc[64], target[64] = {0};
  snprintf(proc, sizeof proc, "/proc/self/fd/%d", fd);
  CHECK(readlink(proc, target, sizeof target - 1) > 0 && !strcmp(target, "anon_inode:inotify"));
  char buf[64];
  CHECK(read(fd, buf, sizeof buf) < 0 && errno == EAGAIN);
  CHECK(write(fd, "x", 1) < 0 && errno == EBADF);

  CHECK(mkdir(at("calls"), 0755) == 0);
  put(at("calls/f"), "x");
  CHECK(link(at("calls/f"), at("calls/hard")) == 0);
  CHECK(symlink("f", at("calls/sym")) == 0);
  int file = open(at("calls/f"), O_RDONLY);
  CHECK(file >= 0);

  CHECK(inotify_add_watch(fd, at("calls/f"), 0) < 0 && errno == EINVAL);
  /* (A flag alone is a mask: it gets as far as the lookup.) */
  CHECK(inotify_add_watch(fd, at("calls/f"), IN_ONLYDIR) < 0 && errno == ENOTDIR);
  CHECK(inotify_add_watch(fd, at("calls/f"), 0x00100000) < 0 && errno == EINVAL);
  CHECK(inotify_add_watch(-1, at("calls/f"), IN_MODIFY) < 0 && errno == EBADF);
  CHECK(inotify_add_watch(file, at("calls/f"), IN_MODIFY) < 0 && errno == EINVAL);
  CHECK(inotify_add_watch(fd, at("calls/f"), IN_MODIFY | IN_MASK_ADD | IN_MASK_CREATE) < 0 && errno == EINVAL);
  CHECK(inotify_add_watch(fd, at("calls/none"), IN_MODIFY) < 0 && errno == ENOENT);
  CHECK(inotify_add_watch(fd, at("calls/f/x"), IN_MODIFY) < 0 && errno == ENOTDIR);
  CHECK(inotify_add_watch(fd, at("calls/f"), IN_MODIFY | IN_ONLYDIR) < 0 && errno == ENOTDIR);
  CHECK(inotify_add_watch(fd, NULL, IN_MODIFY) < 0 && errno == EFAULT);

  /* Watch descriptors count from 1; a watch is on the inode, whichever name
   * reaches it. */
  int w1 = inotify_add_watch(fd, at("calls/f"), IN_MODIFY);
  CHECK(w1 == 1);
  CHECK(inotify_add_watch(fd, at("calls/f"), IN_MODIFY | IN_MASK_CREATE) < 0 && errno == EEXIST);
  CHECK(inotify_add_watch(fd, at("calls/hard"), IN_OPEN) == w1);
  CHECK(inotify_add_watch(fd, at("calls/sym"), IN_OPEN) == w1);
  CHECK(inotify_add_watch(fd, at("calls/hard"), IN_OPEN | IN_MASK_CREATE) < 0 && errno == EEXIST);
  int w2 = inotify_add_watch(fd, at("calls/sym"), IN_ATTRIB | IN_DONT_FOLLOW);
  CHECK(w2 == 2);
  int w3 = inotify_add_watch(fd, at("calls"), IN_CREATE | IN_ONLYDIR);
  CHECK(w3 == 3);
  int w3b = inotify_add_watch(fd, at("calls"), IN_CREATE | IN_MASK_CREATE);
  CHECK(w3b < 0 && errno == EEXIST);

  CHECK(inotify_rm_watch(fd, 77) < 0 && errno == EINVAL);
  CHECK(inotify_rm_watch(fd, -1) < 0 && errno == EINVAL);
  CHECK(inotify_rm_watch(-1, w1) < 0 && errno == EBADF);
  CHECK(inotify_rm_watch(file, w1) < 0 && errno == EINVAL);
  CHECK(inotify_rm_watch(fd, w2) == 0);
  EXPECT(fd, w2, IN_IGNORED, NULL);
  CHECK(inotify_rm_watch(fd, w2) < 0 && errno == EINVAL);
  /* A removed descriptor isn't given out again. */
  CHECK(inotify_add_watch(fd, at("calls/sym"), IN_ATTRIB | IN_DONT_FOLLOW) == 4);
  NONE(fd);

  /* The descriptor's own lines in fdinfo. */
  struct stat st;
  CHECK(stat(at("calls/f"), &st) == 0);
  snprintf(proc, sizeof proc, "/proc/self/fdinfo/%d", fd);
  FILE *info = fopen(proc, "r");
  CHECK(info != NULL);
  char line[512], want[64];
  snprintf(want, sizeof want, "inotify wd:%x ino:%lx sdev:", w1, (unsigned long)st.st_ino);
  int found = 0, lines = 0;
  while (fgets(line, sizeof line, info)) {
    if (!strncmp(line, "inotify wd:", 11))
      lines++;
    if (!strncmp(line, want, strlen(want)) && strstr(line, " mask:20 ignored_mask:0 "))
      found = 1;
  }
  fclose(info);
  CHECK(found && lines == 3);

  /* Reading needs permission to read the file. */
  pid_t p = fork();
  if (!p) {
    put(at("calls/secret"), "x");
    CHECK(chmod(at("calls/secret"), 0) == 0);
    if (geteuid() == 0 && (setgroups(0, NULL) || setresgid(1000, 1000, 1000) || setresuid(1000, 1000, 1000)))
      _exit(0); /* no other user to be (a user namespace of one id) */
    CHECK(chmod(at("calls"), 0777) == 0 || geteuid() != 0);
    int own = instance();
    int r = inotify_add_watch(own, at("calls/secret"), IN_MODIFY);
    _exit(r < 0 && errno == EACCES ? 0 : 1);
  }
  int status;
  CHECK(waitpid(p, &status, 0) == p && WIFEXITED(status) && WEXITSTATUS(status) == 0);

  close(file);
  close(fd);
}

/* ---- what a directory's watch is told of its entries ---- */

static void test_dir(void) {
  int fd = instance();
  CHECK(mkdir(at("d"), 0755) == 0);
  int wd = inotify_add_watch(fd, at("d"), IN_ALL_EVENTS);
  CHECK(wd > 0);

  int f = open(at("d/f"), O_CREAT | O_WRONLY, 0644);
  CHECK(f >= 0);
  EXPECT(fd, wd, IN_CREATE, "f");
  EXPECT(fd, wd, IN_OPEN, "f");
  CHECK(write(f, "abc", 3) == 3);
  EXPECT(fd, wd, IN_MODIFY, "f");
  CHECK(pwrite(f, "d", 1, 3) == 1);
  EXPECT(fd, wd, IN_MODIFY, "f");
  struct iovec iov[2] = {{"12", 2}, {"34", 2}};
  CHECK(writev(f, iov, 2) == 4);
  EXPECT(fd, wd, IN_MODIFY, "f");
  CHECK(ftruncate(f, 2) == 0);
  EXPECT(fd, wd, IN_MODIFY, "f");
  if (posix_fallocate(f, 0, 64) == 0)
    EXPECT(fd, wd, IN_MODIFY, "f");
  CHECK(fchmod(f, 0600) == 0);
  EXPECT(fd, wd, IN_ATTRIB, "f");
  /* A second descriptor of the same open: one close. */
  int f2 = dup(f);
  CHECK(f2 >= 0 && close(f) == 0);
  NONE(fd);
  CHECK(close(f2) == 0);
  EXPECT(fd, wd, IN_CLOSE_WRITE, "f");
  /* A descriptor replaced by another is closed (a shell's redirection put
   * back). */
  f = open(at("d/f"), O_WRONLY);
  int spare = open("/dev/null", O_RDONLY), saved = fcntl(spare, F_DUPFD_CLOEXEC, 10);
  CHECK(f >= 0 && spare >= 0 && saved >= 10 && dup2(f, spare) == spare && close(f) == 0);
  EXPECT(fd, wd, IN_OPEN, "f");
  CHECK(write(spare, "r", 1) == 1);
  EXPECT(fd, wd, IN_MODIFY, "f");
  CHECK(dup2(saved, spare) == spare);
  EXPECT(fd, wd, IN_CLOSE_WRITE, "f");
  CHECK(dup3(spare, saved, O_CLOEXEC) == saved && close(spare) == 0 && close(saved) == 0);
  NONE(fd);

  f = open(at("d/f"), O_RDONLY);
  CHECK(f >= 0);
  EXPECT(fd, wd, IN_OPEN, "f");
  char buf[64];
  CHECK(read(f, buf, sizeof buf) > 0);
  EXPECT(fd, wd, IN_ACCESS, "f");
  CHECK(read(f, buf, sizeof buf) == 0); /* nothing read at the end: no event */
  NONE(fd);
  CHECK(pread(f, buf, 1, 0) == 1);
  EXPECT(fd, wd, IN_ACCESS, "f");
  struct iovec riov[2] = {{buf, 1}, {buf + 1, 1}};
  CHECK(lseek(f, 0, SEEK_SET) == 0 && readv(f, riov, 2) == 2);
  EXPECT(fd, wd, IN_ACCESS, "f");
  CHECK(close(f) == 0);
  EXPECT(fd, wd, IN_CLOSE_NOWRITE, "f");

  /* An O_PATH descriptor opens nothing. */
  f = open(at("d/f"), O_PATH);
  CHECK(f >= 0 && close(f) == 0);
  NONE(fd);

  /* Truncating at open: an open and a modification (which first changed
   * between kernel versions). */
  f = open(at("d/f"), O_WRONLY | O_TRUNC);
  CHECK(f >= 0);
  struct ev a, b;
  CHECK(next_ev(fd, &a) && next_ev(fd, &b));
  CHECK(a.wd == wd && b.wd == wd && !strcmp(a.name, "f") && !strcmp(b.name, "f"));
  CHECK((a.mask | b.mask) == (IN_OPEN | IN_MODIFY) && a.mask != b.mask);
  CHECK(close(f) == 0);
  EXPECT(fd, wd, IN_CLOSE_WRITE, "f");

  /* Attributes. */
  CHECK(truncate(at("d/f"), 5) == 0);
  EXPECT(fd, wd, IN_MODIFY, "f");
  CHECK(chmod(at("d/f"), 0644) == 0);
  EXPECT(fd, wd, IN_ATTRIB, "f");
  /* (A host directory shared into a VM may not let its files be given to
   * the VM's users.) */
  if (chown(at("d/f"), getuid(), getgid()) == 0)
    EXPECT(fd, wd, IN_ATTRIB, "f");
  CHECK(chown(at("d/f"), -1, -1) == 0); /* nothing asked, nothing said */
  NONE(fd);
  struct timespec both[2] = {{1000, 0}, {2000, 0}};
  CHECK(utimensat(AT_FDCWD, at("d/f"), both, 0) == 0);
  EXPECT(fd, wd, IN_ATTRIB, "f");
  CHECK(utimensat(AT_FDCWD, at("d/f"), NULL, 0) == 0);
  EXPECT(fd, wd, IN_ATTRIB, "f");
  struct timespec atime[2] = {{1000, 0}, {0, UTIME_OMIT}};
  CHECK(utimensat(AT_FDCWD, at("d/f"), atime, 0) == 0);
  EXPECT(fd, wd, IN_ACCESS, "f");
  struct timespec mtime[2] = {{0, UTIME_OMIT}, {2000, 0}};
  CHECK(utimensat(AT_FDCWD, at("d/f"), mtime, 0) == 0);
  EXPECT(fd, wd, IN_MODIFY, "f");
  struct timespec neither[2] = {{0, UTIME_OMIT}, {0, UTIME_OMIT}};
  CHECK(utimensat(AT_FDCWD, at("d/f"), neither, 0) == 0);
  NONE(fd);
  if (setxattr(at("d/f"), "user.note", "v", 1, 0) == 0) {
    EXPECT(fd, wd, IN_ATTRIB, "f");
    CHECK(removexattr(at("d/f"), "user.note") == 0);
    EXPECT(fd, wd, IN_ATTRIB, "f");
  }

  /* Names: the directory hears of the entry, not of the file's link count. */
  CHECK(link(at("d/f"), at("d/g")) == 0);
  EXPECT(fd, wd, IN_CREATE, "g");
  CHECK(rename(at("d/g"), at("d/h")) == 0);
  uint32_t c1 = EXPECT(fd, wd, IN_MOVED_FROM, "g");
  uint32_t c2 = EXPECT(fd, wd, IN_MOVED_TO, "h");
  CHECK(c1 != 0 && c1 == c2);
  /* Renaming one name of a file onto another does nothing. */
  CHECK(rename(at("d/h"), at("d/f")) == 0);
  NONE(fd);
  CHECK(unlink(at("d/h")) == 0);
  EXPECT(fd, wd, IN_DELETE, "h");
  CHECK(symlink("f", at("d/s")) == 0);
  EXPECT(fd, wd, IN_CREATE, "s");
  CHECK(mkfifo(at("d/p"), 0600) == 0);
  EXPECT(fd, wd, IN_CREATE, "p");
  CHECK(unlink(at("d/s")) == 0 && unlink(at("d/p")) == 0);
  EXPECT(fd, wd, IN_DELETE, "s");
  EXPECT(fd, wd, IN_DELETE, "p");

  /* A directory in it. */
  CHECK(mkdir(at("d/sub"), 0755) == 0);
  EXPECT(fd, wd, IN_CREATE | IN_ISDIR, "sub");
  DIR *dir = opendir(at("d/sub"));
  CHECK(dir != NULL);
  EXPECT(fd, wd, IN_OPEN | IN_ISDIR, "sub");
  while (readdir(dir)) {
  }
  /* (Listing it is one access per call; alike, they're told once.) */
  EXPECT(fd, wd, IN_ACCESS | IN_ISDIR, "sub");
  NONE(fd);
  closedir(dir);
  EXPECT(fd, wd, IN_CLOSE_NOWRITE | IN_ISDIR, "sub");
  CHECK(rename(at("d/sub"), at("d/sub2")) == 0);
  c1 = EXPECT(fd, wd, IN_MOVED_FROM | IN_ISDIR, "sub");
  c2 = EXPECT(fd, wd, IN_MOVED_TO | IN_ISDIR, "sub2");
  CHECK(c1 != 0 && c1 == c2);
  CHECK(chmod(at("d/sub2"), 0700) == 0);
  EXPECT(fd, wd, IN_ATTRIB | IN_ISDIR, "sub2");
  CHECK(rmdir(at("d/sub2")) == 0);
  EXPECT(fd, wd, IN_DELETE | IN_ISDIR, "sub2");

  /* The directory itself. */
  int dfd = open(at("d"), O_RDONLY | O_DIRECTORY);
  CHECK(dfd >= 0);
  EXPECT(fd, wd, IN_OPEN | IN_ISDIR, NULL);
  CHECK(close(dfd) == 0);
  EXPECT(fd, wd, IN_CLOSE_NOWRITE | IN_ISDIR, NULL);
  CHECK(chmod(at("d"), 0755) == 0);
  EXPECT(fd, wd, IN_ATTRIB | IN_ISDIR, NULL);

  /* Between two files. */
  put(at("d/src"), "0123456789");
  drain(fd);
  int in = open(at("d/src"), O_RDONLY), out = open(at("d/f"), O_WRONLY);
  CHECK(in >= 0 && out >= 0);
  drain(fd);
  CHECK(sendfile(out, in, NULL, 4) == 4);
  EXPECT(fd, wd, IN_ACCESS, "src");
  EXPECT(fd, wd, IN_MODIFY, "f");
  long copied = syscall(SYS_copy_file_range, in, NULL, out, NULL, 4, 0);
  if (copied == 4) {
    EXPECT(fd, wd, IN_ACCESS, "src");
    EXPECT(fd, wd, IN_MODIFY, "f");
  }
  drain(fd);
  int pipefd[2];
  CHECK(pipe(pipefd) == 0);
  CHECK(lseek(in, 0, SEEK_SET) == 0);
  if (splice(in, NULL, pipefd[1], NULL, 4, 0) == 4) {
    EXPECT(fd, wd, IN_ACCESS, "src");
    CHECK(splice(pipefd[0], NULL, out, NULL, 4, 0) == 4);
    EXPECT(fd, wd, IN_MODIFY, "f");
  }
  close(pipefd[0]);
  close(pipefd[1]);
  close(in);
  close(out);
  EXPECT(fd, wd, IN_CLOSE_NOWRITE, "src");
  EXPECT(fd, wd, IN_CLOSE_WRITE, "f");

  /* Stores through a mapping say nothing; the file's closes do. */
  f = open(at("d/f"), O_RDWR);
  CHECK(f >= 0 && ftruncate(f, 4096) == 0);
  drain(fd);
  char *m = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
  CHECK(m != MAP_FAILED);
  memcpy(m, "mapped", 6);
  CHECK(msync(m, 4096, MS_SYNC) == 0);
  NONE(fd);
  CHECK(munmap(m, 4096) == 0);
  NONE(fd);
  CHECK(close(f) == 0);
  EXPECT(fd, wd, IN_CLOSE_WRITE, "f");

  /* A descriptor a child holds: closed when the child is done with it. */
  f = open(at("d/f"), O_WRONLY);
  CHECK(f >= 0);
  EXPECT(fd, wd, IN_OPEN, "f");
  pid_t p = fork();
  if (!p)
    _exit(0);
  int status;
  CHECK(waitpid(p, &status, 0) == p);
  NONE(fd);
  p = fork();
  if (!p) {
    usleep(100 * 1000);
    _exit(0);
  }
  CHECK(close(f) == 0);
  NONE(fd);
  CHECK(waitpid(p, &status, 0) == p);
  EXPECT(fd, wd, IN_CLOSE_WRITE, "f");

  /* A close-on-exec descriptor is closed by the exec. */
  p = fork();
  if (!p) {
    int c = open(at("d/src"), O_RDONLY | O_CLOEXEC);
    if (c < 0)
      _exit(1);
    execl("/proc/self/exe", "inotify", "nothing", (char *)NULL);
    _exit(2);
  }
  CHECK(waitpid(p, &status, 0) == p && WIFEXITED(status) && WEXITSTATUS(status) == 0);
  EXPECT(fd, wd, IN_OPEN, "src");
  EXPECT(fd, wd, IN_CLOSE_NOWRITE, "src");
  NONE(fd);

  /* Only what was asked for is told. */
  CHECK(inotify_add_watch(fd, at("d"), IN_DELETE) == wd);
  put(at("d/quiet"), "x");
  NONE(fd);
  CHECK(unlink(at("d/quiet")) == 0);
  EXPECT(fd, wd, IN_DELETE, "quiet");
  close(fd);
}

/* ---- what a file's own watch is told ---- */

static void test_file(void) {
  int fd = instance();
  CHECK(mkdir(at("f"), 0755) == 0);
  put(at("f/a"), "x");
  int wa = inotify_add_watch(fd, at("f/a"), IN_ALL_EVENTS);
  CHECK(wa > 0);

  int f = open(at("f/a"), O_RDWR);
  CHECK(f >= 0 && write(f, "y", 1) == 1 && close(f) == 0);
  EXPECT(fd, wa, IN_OPEN, NULL);
  EXPECT(fd, wa, IN_MODIFY, NULL);
  EXPECT(fd, wa, IN_CLOSE_WRITE, NULL);

  /* Its link count is an attribute; its names are its directories'. */
  CHECK(link(at("f/a"), at("f/b")) == 0);
  EXPECT(fd, wa, IN_ATTRIB, NULL);
  CHECK(rename(at("f/a"), at("f/c")) == 0);
  EXPECT(fd, wa, IN_MOVE_SELF, NULL);
  CHECK(unlink(at("f/b")) == 0);
  EXPECT(fd, wa, IN_ATTRIB, NULL);
  /* Through the name it has now. */
  CHECK(chmod(at("f/c"), 0600) == 0);
  EXPECT(fd, wa, IN_ATTRIB, NULL);
  /* Its last name: the inode goes, and the watch with it. */
  CHECK(unlink(at("f/c")) == 0);
  EXPECT(fd, wa, IN_ATTRIB, NULL);
  EXPECT(fd, wa, IN_DELETE_SELF, NULL);
  EXPECT(fd, wa, IN_IGNORED, NULL);
  NONE(fd);
  CHECK(inotify_rm_watch(fd, wa) < 0 && errno == EINVAL);

  /* Unlinked while open: gone at its last close. */
  put(at("f/open"), "x");
  int wo = inotify_add_watch(fd, at("f/open"), IN_ALL_EVENTS);
  CHECK(wo > wa);
  f = open(at("f/open"), O_WRONLY);
  CHECK(f >= 0);
  EXPECT(fd, wo, IN_OPEN, NULL);
  CHECK(unlink(at("f/open")) == 0);
  EXPECT(fd, wo, IN_ATTRIB, NULL);
  NONE(fd);
  CHECK(write(f, "z", 1) == 1);
  EXPECT(fd, wo, IN_MODIFY, NULL);
  CHECK(close(f) == 0);
  EXPECT(fd, wo, IN_CLOSE_WRITE, NULL);
  EXPECT(fd, wo, IN_DELETE_SELF, NULL);
  EXPECT(fd, wo, IN_IGNORED, NULL);
  NONE(fd);

  /* A directory and a file in it, watched by one instance: the directory
   * is told first, by name; one write is one event each. */
  put(at("f/both"), "x");
  int wdir = inotify_add_watch(fd, at("f"), IN_ALL_EVENTS);
  int wb = inotify_add_watch(fd, at("f/both"), IN_ALL_EVENTS);
  CHECK(wdir > wo && wb > wdir);
  f = open(at("f/both"), O_WRONLY);
  CHECK(f >= 0);
  EXPECT(fd, wdir, IN_OPEN, "both");
  EXPECT(fd, wb, IN_OPEN, NULL);
  struct iovec iov[3] = {{"1", 1}, {"2", 1}, {"3", 1}};
  CHECK(writev(f, iov, 3) == 3);
  EXPECT(fd, wdir, IN_MODIFY, "both");
  EXPECT(fd, wb, IN_MODIFY, NULL);
  NONE(fd);
  CHECK(close(f) == 0);
  EXPECT(fd, wdir, IN_CLOSE_WRITE, "both");
  EXPECT(fd, wb, IN_CLOSE_WRITE, NULL);
  CHECK(link(at("f/both"), at("f/both2")) == 0);
  EXPECT(fd, wb, IN_ATTRIB, NULL);
  EXPECT(fd, wdir, IN_CREATE, "both2");
  CHECK(unlink(at("f/both2")) == 0);
  EXPECT(fd, wb, IN_ATTRIB, NULL);
  EXPECT(fd, wdir, IN_DELETE, "both2");
  CHECK(unlink(at("f/both")) == 0);
  EXPECT(fd, wb, IN_ATTRIB, NULL);
  EXPECT(fd, wb, IN_DELETE_SELF, NULL);
  EXPECT(fd, wb, IN_IGNORED, NULL);
  EXPECT(fd, wdir, IN_DELETE, "both");

  /* A file unlinked while open is still its directory's by name... */
  put(at("f/late"), "x");
  drain(fd);
  f = open(at("f/late"), O_WRONLY);
  CHECK(f >= 0);
  EXPECT(fd, wdir, IN_OPEN, "late");
  CHECK(unlink(at("f/late")) == 0);
  EXPECT(fd, wdir, IN_DELETE, "late");
  CHECK(write(f, "z", 1) == 1);
  EXPECT(fd, wdir, IN_MODIFY, "late");
  CHECK(close(f) == 0);
  EXPECT(fd, wdir, IN_CLOSE_WRITE, "late");
  NONE(fd);
  /* A file ends with its last name — at once if nothing was opened by
   * that name, though it is still open by another, gone before. */
  put(at("f/one"), "x");
  CHECK(link(at("f/one"), at("f/two")) == 0);
  drain(fd);
  int w1 = inotify_add_watch(fd, at("f/one"), IN_ALL_EVENTS);
  CHECK(w1 > wb);
  f = open(at("f/one"), O_WRONLY);
  CHECK(f >= 0);
  EXPECT(fd, wdir, IN_OPEN, "one");
  EXPECT(fd, w1, IN_OPEN, NULL);
  CHECK(unlink(at("f/one")) == 0);
  EXPECT(fd, w1, IN_ATTRIB, NULL);
  EXPECT(fd, wdir, IN_DELETE, "one");
  CHECK(unlink(at("f/two")) == 0);
  EXPECT(fd, w1, IN_ATTRIB, NULL);
  EXPECT(fd, w1, IN_DELETE_SELF, NULL);
  EXPECT(fd, w1, IN_IGNORED, NULL);
  EXPECT(fd, wdir, IN_DELETE, "two");
  CHECK(write(f, "z", 1) == 1);
  EXPECT(fd, wdir, IN_MODIFY, "one");
  CHECK(close(f) == 0);
  EXPECT(fd, wdir, IN_CLOSE_WRITE, "one");
  NONE(fd);
  /* ...unless the watch excludes the unlinked (attributes are still told). */
  CHECK(inotify_add_watch(fd, at("f"), IN_ALL_EVENTS | IN_EXCL_UNLINK) == wdir);
  put(at("f/late"), "x");
  drain(fd);
  f = open(at("f/late"), O_WRONLY);
  CHECK(f >= 0);
  EXPECT(fd, wdir, IN_OPEN, "late");
  CHECK(unlink(at("f/late")) == 0);
  EXPECT(fd, wdir, IN_DELETE, "late");
  CHECK(write(f, "z", 1) == 1);
  NONE(fd);
  CHECK(fchmod(f, 0600) == 0);
  EXPECT(fd, wdir, IN_ATTRIB, "late");
  CHECK(close(f) == 0);
  NONE(fd);

  /* A watched directory removed. */
  CHECK(mkdir(at("f/dir"), 0755) == 0);
  drain(fd);
  int wsub = inotify_add_watch(fd, at("f/dir"), IN_ALL_EVENTS);
  CHECK(wsub > w1);
  CHECK(rename(at("f/dir"), at("f/dir2")) == 0);
  uint32_t c = EXPECT(fd, wdir, IN_MOVED_FROM | IN_ISDIR, "dir");
  CHECK(EXPECT(fd, wdir, IN_MOVED_TO | IN_ISDIR, "dir2") == c);
  EXPECT(fd, wsub, IN_MOVE_SELF, NULL);
  CHECK(rmdir(at("f/dir2")) == 0);
  EXPECT(fd, wsub, IN_DELETE_SELF, NULL);
  EXPECT(fd, wsub, IN_IGNORED, NULL);
  EXPECT(fd, wdir, IN_DELETE | IN_ISDIR, "dir2");
  NONE(fd);
  close(fd);
}

/* ---- renames ---- */

static void test_rename(void) {
  int fd = instance();
  CHECK(mkdir(at("r"), 0755) == 0 && mkdir(at("r/a"), 0755) == 0 && mkdir(at("r/b"), 0755) == 0);
  put(at("r/a/x"), "x");
  put(at("r/b/z"), "z");
  int wa = inotify_add_watch(fd, at("r/a"), IN_ALL_EVENTS);
  int wb = inotify_add_watch(fd, at("r/b"), IN_ALL_EVENTS);
  int wx = inotify_add_watch(fd, at("r/a/x"), IN_ALL_EVENTS);
  int wz = inotify_add_watch(fd, at("r/b/z"), IN_ALL_EVENTS);
  CHECK(wa > 0 && wb > wa && wx > wb && wz > wx);

  /* To another directory. */
  CHECK(rename(at("r/a/x"), at("r/b/y")) == 0);
  uint32_t c1 = EXPECT(fd, wa, IN_MOVED_FROM, "x");
  CHECK(c1 != 0 && EXPECT(fd, wb, IN_MOVED_TO, "y") == c1);
  EXPECT(fd, wx, IN_MOVE_SELF, NULL);
  /* The watch went with the file. */
  CHECK(inotify_add_watch(fd, at("r/b/y"), IN_ALL_EVENTS) == wx);

  /* Onto another file, which is gone then. */
  CHECK(rename(at("r/b/y"), at("r/b/z")) == 0);
  uint32_t c2 = EXPECT(fd, wb, IN_MOVED_FROM, "y");
  CHECK(c2 != 0 && c2 != c1 && EXPECT(fd, wb, IN_MOVED_TO, "z") == c2);
  EXPECT(fd, wz, IN_ATTRIB, NULL);
  EXPECT(fd, wx, IN_MOVE_SELF, NULL);
  EXPECT(fd, wz, IN_DELETE_SELF, NULL);
  EXPECT(fd, wz, IN_IGNORED, NULL);
  NONE(fd);

  /* Two names exchanged: two moves. */
  put(at("r/b/w"), "w");
  drain(fd);
  int ww = inotify_add_watch(fd, at("r/b/w"), IN_MOVE_SELF);
  CHECK(ww > wz);
  if (syscall(SYS_renameat2, AT_FDCWD, at("r/b/z"), AT_FDCWD, at("r/b/w"), RENAME_EXCHANGE) == 0) {
    c1 = EXPECT(fd, wb, IN_MOVED_FROM, "z");
    CHECK(EXPECT(fd, wb, IN_MOVED_TO, "w") == c1);
    EXPECT(fd, wx, IN_MOVE_SELF, NULL);
    c2 = EXPECT(fd, wb, IN_MOVED_FROM, "w");
    CHECK(c2 != c1 && EXPECT(fd, wb, IN_MOVED_TO, "z") == c2);
    EXPECT(fd, ww, IN_MOVE_SELF, NULL);
    NONE(fd);
  }
  close(fd);
}

/* ---- watch flags ---- */

static void test_flags(void) {
  int fd = instance();
  CHECK(mkdir(at("fl"), 0755) == 0);
  put(at("fl/a"), "x");
  put(at("fl/b"), "x");

  /* One event, then the watch is gone. */
  int w = inotify_add_watch(fd, at("fl/a"), IN_MODIFY | IN_ONESHOT);
  CHECK(w > 0);
  int f = open(at("fl/a"), O_WRONLY);
  CHECK(f >= 0 && write(f, "1", 1) == 1);
  EXPECT(fd, w, IN_MODIFY, NULL);
  EXPECT(fd, w, IN_IGNORED, NULL);
  CHECK(write(f, "2", 1) == 1 && close(f) == 0);
  NONE(fd);
  CHECK(inotify_rm_watch(fd, w) < 0 && errno == EINVAL);

  /* A mask is replaced, or added to. */
  int wb = inotify_add_watch(fd, at("fl/b"), IN_OPEN);
  CHECK(wb == w + 1);
  CHECK(inotify_add_watch(fd, at("fl/b"), IN_CLOSE_NOWRITE | IN_MASK_ADD) == wb);
  f = open(at("fl/b"), O_RDONLY);
  CHECK(f >= 0 && close(f) == 0);
  EXPECT(fd, wb, IN_OPEN, NULL);
  EXPECT(fd, wb, IN_CLOSE_NOWRITE, NULL);
  CHECK(inotify_add_watch(fd, at("fl/b"), IN_MODIFY) == wb);
  f = open(at("fl/b"), O_RDONLY);
  CHECK(f >= 0 && close(f) == 0);
  NONE(fd);

  /* A link itself, not what it names. */
  CHECK(symlink("b", at("fl/link")) == 0);
  int wl = inotify_add_watch(fd, at("fl/link"), IN_ALL_EVENTS | IN_DONT_FOLLOW);
  CHECK(wl == wb + 1);
  f = open(at("fl/link"), O_WRONLY);
  CHECK(f >= 0 && write(f, "1", 1) == 1 && close(f) == 0);
  EXPECT(fd, wb, IN_MODIFY, NULL);
  NONE(fd);
  CHECK(unlink(at("fl/link")) == 0);
  EXPECT(fd, wl, IN_ATTRIB, NULL);
  EXPECT(fd, wl, IN_DELETE_SELF, NULL);
  EXPECT(fd, wl, IN_IGNORED, NULL);
  close(fd);
}

/* ---- the descriptor ---- */

static void on_alarm(int s) { (void)s; }

static void test_descriptor(void) {
  int fd = instance();
  CHECK(mkdir(at("q"), 0755) == 0);
  int wd = inotify_add_watch(fd, at("q"), IN_CREATE | IN_DELETE);
  CHECK(wd > 0);
  struct pollfd pfd = {fd, POLLIN, 0};
  CHECK(poll(&pfd, 1, 0) == 0);
  int avail = -1;
  CHECK(ioctl(fd, FIONREAD, &avail) == 0 && avail == 0);

  /* A name is padded to a multiple of 16 bytes, its NUL included. */
  put(at("q/a"), "");
  put(at("q/0123456789abcdef"), "");
  CHECK(ioctl(fd, FIONREAD, &avail) == 0 && avail == 16 + 16 + 16 + 32);
  CHECK(poll(&pfd, 1, 0) == 1 && (pfd.revents & POLLIN));
  fd_set rd;
  FD_ZERO(&rd);
  FD_SET(fd, &rd);
  struct timeval zero = {0, 0};
  CHECK(select(fd + 1, &rd, NULL, NULL, &zero) == 1 && FD_ISSET(fd, &rd));
  /* A buffer too small for the next event is refused, and loses nothing. */
  char buf[256];
  CHECK(read(fd, buf, 0) < 0 && errno == EINVAL);
  CHECK(read(fd, buf, 15) < 0 && errno == EINVAL);
  CHECK(read(fd, buf, 31) < 0 && errno == EINVAL);
  /* One that holds the first only gives the first. */
  CHECK(read(fd, buf, 32 + 47) == 32);
  struct inotify_event *ie = (struct inotify_event *)buf;
  CHECK(ie->wd == wd && ie->mask == IN_CREATE && ie->len == 16 && !strcmp(ie->name, "a"));
  CHECK(read(fd, buf, 47) < 0 && errno == EINVAL);
  CHECK(read(fd, buf, 48) == 48);
  CHECK(ie->len == 32 && !strcmp(ie->name, "0123456789abcdef"));
  CHECK(read(fd, buf, sizeof buf) < 0 && errno == EAGAIN);

  /* An event that says what the last one queued says isn't queued. */
  CHECK(unlink(at("q/a")) == 0);
  put(at("q/a"), "");
  put(at("q/a"), ""); /* (exists: no IN_CREATE) */
  CHECK(unlink(at("q/a")) == 0);
  EXPECT(fd, wd, IN_DELETE, "a");
  EXPECT(fd, wd, IN_CREATE, "a");
  EXPECT(fd, wd, IN_DELETE, "a");
  NONE(fd);
  int two = instance();
  CHECK(mkdir(at("q/m"), 0755) == 0);
  EXPECT(fd, wd, IN_CREATE | IN_ISDIR, "m");
  put(at("q/m/f"), "");
  int wm = inotify_add_watch(two, at("q/m/f"), IN_MODIFY | IN_ATTRIB);
  CHECK(wm > 0);
  int f = open(at("q/m/f"), O_WRONLY);
  CHECK(f >= 0 && write(f, "1", 1) == 1 && write(f, "2", 1) == 1 && write(f, "3", 1) == 1);
  CHECK(fchmod(f, 0600) == 0 && write(f, "4", 1) == 1);
  close(f);
  EXPECT(two, wm, IN_MODIFY, NULL);
  EXPECT(two, wm, IN_ATTRIB, NULL);
  EXPECT(two, wm, IN_MODIFY, NULL);
  NONE(two);
  close(two);

  /* epoll: level-triggered while events are queued; edge-triggered once
   * per arrival, read or not. */
  int ep = epoll_create1(0);
  struct epoll_event want = {EPOLLIN, {.u32 = 7}}, got[2];
  CHECK(ep >= 0 && epoll_ctl(ep, EPOLL_CTL_ADD, fd, &want) == 0);
  CHECK(epoll_wait(ep, got, 2, 0) == 0);
  put(at("q/e1"), "");
  CHECK(epoll_wait(ep, got, 2, 0) == 1 && got[0].data.u32 == 7 && (got[0].events & EPOLLIN));
  CHECK(epoll_wait(ep, got, 2, 0) == 1);
  want.events = EPOLLIN | EPOLLET;
  CHECK(epoll_ctl(ep, EPOLL_CTL_MOD, fd, &want) == 0);
  CHECK(epoll_wait(ep, got, 2, 0) == 1);
  CHECK(epoll_wait(ep, got, 2, 0) == 0);
  put(at("q/e2"), "");
  CHECK(epoll_wait(ep, got, 2, 0) == 1);
  CHECK(epoll_wait(ep, got, 2, 0) == 0);
  drain(fd);
  CHECK(epoll_wait(ep, got, 2, 0) == 0);
  put(at("q/e3"), "");
  CHECK(epoll_wait(ep, got, 2, 0) == 1);
  drain(fd);
  close(ep);

  /* Shared like any open file: a duplicate and a child read the one queue,
   * and the watches last as long as any of them. */
  int copy = dup(fd);
  CHECK(copy >= 0);
  put(at("q/s1"), "");
  put(at("q/s2"), "");
  pid_t p = fork();
  if (!p) {
    char cb[64];
    ssize_t n = read(copy, cb, 32);
    _exit(n == 32 && !strcmp(((struct inotify_event *)cb)->name, "s1") ? 0 : 1);
  }
  int status;
  CHECK(waitpid(p, &status, 0) == p && WIFEXITED(status) && WEXITSTATUS(status) == 0);
  EXPECT(fd, wd, IN_CREATE, "s2");
  NONE(fd);
  CHECK(close(fd) == 0);
  put(at("q/s3"), "");
  EXPECT(copy, wd, IN_CREATE, "s3");
  CHECK(fcntl(copy, F_GETFL) & O_NONBLOCK);
  fd = copy;

  /* Passed over a socket. */
  int sv[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  p = fork();
  if (!p) {
    close(fd);
    char data, control[CMSG_SPACE(sizeof(int))];
    struct iovec io = {&data, 1};
    struct msghdr msg = {.msg_iov = &io, .msg_iovlen = 1, .msg_control = control, .msg_controllen = sizeof control};
    if (recvmsg(sv[1], &msg, 0) != 1)
      _exit(1);
    int passed;
    memcpy(&passed, CMSG_DATA(CMSG_FIRSTHDR(&msg)), sizeof passed);
    struct pollfd cp = {passed, POLLIN, 0};
    if (poll(&cp, 1, 5000) != 1)
      _exit(2);
    char cb[64];
    ssize_t n = read(passed, cb, sizeof cb);
    _exit(n == 32 && !strcmp(((struct inotify_event *)cb)->name, "s4") ? 0 : 3);
  }
  {
    char data = 'x', control[CMSG_SPACE(sizeof(int))] = {0};
    struct iovec io = {&data, 1};
    struct msghdr msg = {.msg_iov = &io, .msg_iovlen = 1, .msg_control = control, .msg_controllen = sizeof control};
    struct cmsghdr *c = CMSG_FIRSTHDR(&msg);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(c), &fd, sizeof fd);
    CHECK(sendmsg(sv[0], &msg, 0) == 1);
  }
  usleep(50 * 1000);
  put(at("q/s4"), "");
  CHECK(waitpid(p, &status, 0) == p && WIFEXITED(status) && WEXITSTATUS(status) == 0);
  close(sv[0]);
  close(sv[1]);
  close(fd);

  /* A blocking read waits for an event; a signal interrupts it. */
  int blocking = inotify_init1(0);
  CHECK(blocking >= 0 && inotify_add_watch(blocking, at("q"), IN_CREATE) == 1);
  p = fork();
  if (!p) {
    usleep(150 * 1000);
    put(at("q/late"), "");
    _exit(0);
  }
  CHECK(read(blocking, buf, sizeof buf) == 32 && !strcmp(ie->name, "late") && ie->mask == IN_CREATE);
  CHECK(waitpid(p, &status, 0) == p);
  struct sigaction sa = {.sa_handler = on_alarm};
  CHECK(sigaction(SIGALRM, &sa, NULL) == 0);
  struct itimerval it = {{0, 0}, {0, 100 * 1000}};
  CHECK(setitimer(ITIMER_REAL, &it, NULL) == 0);
  CHECK(read(blocking, buf, sizeof buf) < 0 && errno == EINTR);
  /* O_NONBLOCK can be set later. */
  CHECK(fcntl(blocking, F_SETFL, O_NONBLOCK) == 0);
  CHECK(read(blocking, buf, sizeof buf) < 0 && errno == EAGAIN);
  close(blocking);
}

static long sysctl_get(const char *name) {
  char path[128], text[64] = {0};
  snprintf(path, sizeof path, "/proc/sys/fs/inotify/%s", name);
  int fd = open(path, O_RDONLY);
  CHECK(fd >= 0 && read(fd, text, sizeof text - 1) > 0);
  close(fd);
  return atol(text);
}

static int sysctl_set(const char *name, long v) {
  char path[128], text[64];
  snprintf(path, sizeof path, "/proc/sys/fs/inotify/%s", name);
  int fd = open(path, O_WRONLY);
  if (fd < 0)
    return -1;
  int n = snprintf(text, sizeof text, "%ld\n", v);
  int ok = write(fd, text, n) == n;
  close(fd);
  return ok ? 0 : -1;
}

/* ---- the queue's limit, and the users' ---- */

static void test_limits(void) {
  long max_events = sysctl_get("max_queued_events");
  long max_instances = sysctl_get("max_user_instances");
  long max_watches = sysctl_get("max_user_watches");
  CHECK(max_events > 0 && max_instances > 0 && max_watches > 0);
  CHECK(mkdir(at("l"), 0755) == 0);

  /* A full queue ends with one overflow event, and drops what follows. */
  if (max_events <= 65536) {
    int fd = instance();
    int wd = inotify_add_watch(fd, at("l"), IN_CREATE | IN_DELETE);
    CHECK(wd == 1);
    for (long i = 0; i < max_events / 2 + 8; i++)
      CHECK(mkdir(at("l/x"), 0755) == 0 && rmdir(at("l/x")) == 0);
    struct ev e;
    long n = 0;
    while (next_ev(fd, &e)) {
      if (n < max_events)
        CHECK(e.wd == wd && e.mask == ((n & 1 ? IN_DELETE : IN_CREATE) | IN_ISDIR) && !strcmp(e.name, "x"));
      else
        CHECK(e.wd == -1 && e.mask == IN_Q_OVERFLOW && !e.has_name && e.cookie == 0);
      n++;
    }
    CHECK(n == max_events + 1);
    /* There is room again. */
    CHECK(mkdir(at("l/x"), 0755) == 0 && rmdir(at("l/x")) == 0);
    EXPECT(fd, wd, IN_CREATE | IN_ISDIR, "x");
    EXPECT(fd, wd, IN_DELETE | IN_ISDIR, "x");
    close(fd);
  }

  /* Instances are counted per user, and given back when closed. */
  if (max_instances <= 512) {
    int fds[513], n = 0;
    for (;;) {
      int fd = inotify_init1(IN_CLOEXEC);
      if (fd < 0)
        break;
      fds[n++] = fd;
      CHECK(n <= max_instances);
    }
    CHECK(errno == EMFILE && n > 0);
    CHECK(close(fds[--n]) == 0);
    fds[n] = inotify_init1(IN_CLOEXEC);
    CHECK(fds[n] >= 0);
    n++;
    CHECK(inotify_init1(IN_CLOEXEC) < 0 && errno == EMFILE);
    /* A duplicate isn't another instance. */
    int copy = dup(fds[0]);
    CHECK(copy >= 0 && close(fds[0]) == 0);
    CHECK(inotify_init1(IN_CLOEXEC) < 0 && errno == EMFILE);
    close(copy);
    while (--n > 0)
      close(fds[n]);
  }

  /* The limits can be changed by root. */
  if (sysctl_set("max_queued_events", max_events) == 0) {
    int old = instance();
    CHECK(inotify_add_watch(old, at("l"), IN_CREATE) == 1);
    CHECK(sysctl_set("max_queued_events", 4) == 0 && sysctl_get("max_queued_events") == 4);
    int fd = instance();
    CHECK(inotify_add_watch(fd, at("l"), IN_CREATE) == 1);
    char name[32];
    for (int i = 0; i < 8; i++) {
      snprintf(name, sizeof name, "l/n%d", i);
      put(at(name), "");
    }
    for (int i = 0; i < 4; i++) {
      snprintf(name, sizeof name, "n%d", i);
      EXPECT(fd, 1, IN_CREATE, name);
    }
    EXPECT(fd, -1, IN_Q_OVERFLOW, NULL);
    NONE(fd);
    /* An instance keeps the limit it was made with. */
    for (int i = 0; i < 8; i++) {
      snprintf(name, sizeof name, "n%d", i);
      EXPECT(old, 1, IN_CREATE, name);
    }
    NONE(old);
    CHECK(sysctl_set("max_queued_events", max_events) == 0);
    close(fd);
    close(old);

    /* Past a limit of none there is no new watch and no new instance; a
     * watch that exists can still be changed. (The limits are put back
     * before anything is checked.) */
    int probe = instance();
    CHECK(inotify_add_watch(probe, at("l"), IN_CREATE) == 1);
    CHECK(sysctl_set("max_user_watches", 0) == 0 && sysctl_get("max_user_watches") == 0);
    int r = inotify_add_watch(probe, at("l/n0"), IN_MODIFY);
    int e = errno;
    int again = inotify_add_watch(probe, at("l"), IN_DELETE);
    CHECK(sysctl_set("max_user_watches", max_watches) == 0);
    CHECK(sysctl_set("max_user_instances", 0) == 0);
    int none = inotify_init1(IN_CLOEXEC);
    int e2 = errno;
    CHECK(sysctl_set("max_user_instances", max_instances) == 0);
    CHECK(r < 0 && e == ENOSPC && again == 1 && none < 0 && e2 == EMFILE);
    CHECK(sysctl_set("max_user_watches", -1) < 0 && sysctl_get("max_user_watches") == max_watches);
    CHECK(inotify_add_watch(probe, at("l/n0"), IN_MODIFY) == 2);

    /* Instances and watches are counted per user: one who has none yet
     * gets as many as the limit says, whatever root holds. */
    CHECK(sysctl_set("max_user_instances", 2) == 0 && sysctl_set("max_user_watches", 2) == 0);
    pid_t p = fork();
    if (!p) {
      if (setgroups(0, NULL) || setresgid(54321, 54321, 54321) || setresuid(54321, 54321, 54321))
        _exit(0); /* no other user to be */
      int a = inotify_init1(IN_CLOEXEC), b = inotify_init1(IN_CLOEXEC);
      if (a < 0 || b < 0)
        _exit(10);
      if (inotify_init1(IN_CLOEXEC) >= 0 || errno != EMFILE)
        _exit(11);
      if (inotify_add_watch(a, at("l"), IN_CREATE) != 1 || inotify_add_watch(a, at("l/n0"), IN_MODIFY) != 2)
        _exit(12);
      if (inotify_add_watch(a, at("l/n1"), IN_MODIFY) >= 0 || errno != ENOSPC)
        _exit(13);
      /* (Of the user, not of the instance.) */
      if (inotify_add_watch(b, at("l"), IN_CREATE) >= 0 || errno != ENOSPC)
        _exit(14);
      if (inotify_rm_watch(a, 2) || inotify_add_watch(b, at("l"), IN_CREATE) != 1)
        _exit(15);
      /* Closing an instance gives it and its watches back. */
      if (close(a) || (a = inotify_init1(IN_CLOEXEC)) < 0)
        _exit(16);
      if (inotify_add_watch(a, at("l/n0"), IN_MODIFY) != 1)
        _exit(17);
      _exit(0);
    }
    int status;
    pid_t done = waitpid(p, &status, 0);
    CHECK(sysctl_set("max_user_instances", max_instances) == 0);
    CHECK(sysctl_set("max_user_watches", max_watches) == 0);
    if (done != p || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      printf("FAIL: per-user limits, step %d\n", WIFEXITED(status) ? WEXITSTATUS(status) : -1);
      exit(1);
    }
    close(probe);
  } else {
    printf("# limits: /proc/sys/fs/inotify isn't writable here, skipped\n");
  }
}

/* ---- mounts (with CAP_SYS_ADMIN) ---- */

static void test_mounts(void) {
  CHECK(mkdir(at("m"), 0755) == 0 && mkdir(at("m/t"), 0755) == 0);
  if (mount("none", at("m/t"), "tmpfs", 0, NULL) != 0) {
    printf("# mounts: no CAP_SYS_ADMIN here, skipped\n");
    return;
  }
  int fd = instance();
  put(at("m/t/f"), "x");
  int wparent = inotify_add_watch(fd, at("m"), IN_ALL_EVENTS);
  int wroot = inotify_add_watch(fd, at("m/t"), IN_ALL_EVENTS);
  int wfile = inotify_add_watch(fd, at("m/t/f"), IN_ALL_EVENTS);
  CHECK(wparent == 1 && wroot == 2 && wfile == 3);

  /* A mount's root is not an entry of the directory it is mounted in. */
  CHECK(chmod(at("m/t"), 0700) == 0);
  EXPECT(fd, wroot, IN_ATTRIB | IN_ISDIR, NULL);
  NONE(fd);
  CHECK(chmod(at("m/t/f"), 0600) == 0);
  EXPECT(fd, wroot, IN_ATTRIB, "f");
  EXPECT(fd, wfile, IN_ATTRIB, NULL);

  /* The same directory at another place is the same inode. */
  CHECK(mkdir(at("m/bind"), 0755) == 0);
  EXPECT(fd, wparent, IN_CREATE | IN_ISDIR, "bind");
  CHECK(mount(at("m/t"), at("m/bind"), NULL, MS_BIND, NULL) == 0);
  CHECK(inotify_add_watch(fd, at("m/bind"), IN_ALL_EVENTS) == wroot);
  CHECK(inotify_add_watch(fd, at("m/bind/f"), IN_ALL_EVENTS) == wfile);
  put(at("m/bind/new"), "");
  EXPECT(fd, wroot, IN_CREATE, "new");
  drain(fd);
  /* One of its mounts going isn't the filesystem going. */
  CHECK(umount(at("m/bind")) == 0);
  NONE(fd);

  /* Unmounted: every watch on it is told, and ends. */
  CHECK(umount(at("m/t")) == 0);
  struct ev e;
  int seen[4] = {0};
  for (int i = 0; i < 4; i++) {
    CHECK(next_ev(fd, &e) && (e.wd == wroot || e.wd == wfile) && !e.has_name);
    /* (Of a directory, the unmount says so.) */
    uint32_t unmount = IN_UNMOUNT | (e.wd == wroot ? IN_ISDIR : 0);
    CHECK(e.mask == (seen[e.wd] ? IN_IGNORED : unmount));
    seen[e.wd]++;
  }
  CHECK(seen[wroot] == 2 && seen[wfile] == 2);
  NONE(fd);
  CHECK(inotify_rm_watch(fd, wfile) < 0 && errno == EINVAL);
  /* The directory under it is its parent's entry again. */
  CHECK(chmod(at("m/t"), 0755) == 0);
  EXPECT(fd, wparent, IN_ATTRIB | IN_ISDIR, "t");
  close(fd);

  /* An overlay: a watch on a lower layer's file (and its directory) stays
   * on it when a write copies it up. */
  CHECK(mount("none", at("m/t"), "tmpfs", 0, NULL) == 0);
  CHECK(mkdir(at("m/t/lower"), 0755) == 0 && mkdir(at("m/t/upper"), 0755) == 0);
  CHECK(mkdir(at("m/t/work"), 0755) == 0 && mkdir(at("m/t/merged"), 0755) == 0);
  CHECK(mkdir(at("m/t/lower/dir"), 0755) == 0);
  put(at("m/t/lower/dir/file"), "lower");
  char opts[1400];
  snprintf(opts, sizeof opts, "lowerdir=%s,upperdir=%s,workdir=%s", at("m/t/lower"), at("m/t/upper"), at("m/t/work"));
  if (mount("overlay", at("m/t/merged"), "overlay", 0, opts) != 0) {
    printf("# mounts: no overlay here (errno %d), skipped\n", errno);
    CHECK(umount(at("m/t")) == 0);
    return;
  }
  fd = instance();
  int wdir = inotify_add_watch(fd, at("m/t/merged/dir"), IN_ALL_EVENTS);
  wfile = inotify_add_watch(fd, at("m/t/merged/dir/file"), IN_ALL_EVENTS);
  CHECK(wdir == 1 && wfile == 2);
  int f = open(at("m/t/merged/dir/file"), O_WRONLY | O_APPEND);
  CHECK(f >= 0);
  EXPECT(fd, wdir, IN_OPEN, "file");
  EXPECT(fd, wfile, IN_OPEN, NULL);
  CHECK(write(f, "+upper", 6) == 6);
  EXPECT(fd, wdir, IN_MODIFY, "file");
  EXPECT(fd, wfile, IN_MODIFY, NULL);
  CHECK(close(f) == 0);
  EXPECT(fd, wdir, IN_CLOSE_WRITE, "file");
  EXPECT(fd, wfile, IN_CLOSE_WRITE, NULL);
  struct stat st;
  CHECK(stat(at("m/t/upper/dir/file"), &st) == 0 && st.st_size == 11);
  /* Still the same watches, by either's name. */
  CHECK(inotify_add_watch(fd, at("m/t/merged/dir/file"), IN_ALL_EVENTS) == wfile);
  CHECK(inotify_add_watch(fd, at("m/t/merged/dir"), IN_ALL_EVENTS) == wdir);
  put(at("m/t/merged/dir/new"), "");
  EXPECT(fd, wdir, IN_CREATE, "new");
  drain(fd);
  CHECK(unlink(at("m/t/merged/dir/file")) == 0);
  EXPECT(fd, wfile, IN_ATTRIB, NULL);
  EXPECT(fd, wfile, IN_DELETE_SELF, NULL);
  EXPECT(fd, wfile, IN_IGNORED, NULL);
  EXPECT(fd, wdir, IN_DELETE, "file");
  NONE(fd);
  close(fd);
  CHECK(umount(at("m/t/merged")) == 0);
  CHECK(umount(at("m/t")) == 0);
}

/* ---- other filesystems ---- */

static void test_elsewhere(const char *self) {
  int fd = instance();
  /* The program's own file, wherever it is from (a lower layer, a host
   * directory): its attributes can be watched. */
  struct stat st;
  if (stat(self, &st) == 0 && st.st_uid == geteuid()) {
    int w = inotify_add_watch(fd, self, IN_ATTRIB);
    CHECK(w == 1);
    if (chmod(self, st.st_mode & 07777) == 0)
      EXPECT(fd, w, IN_ATTRIB, NULL);
    CHECK(inotify_add_watch(fd, self, IN_ATTRIB) == w);
    CHECK(inotify_rm_watch(fd, w) == 0);
    EXPECT(fd, w, IN_IGNORED, NULL);
  }
  /* procfs can be watched: it tells of what is done through descriptors
   * (and nothing of its files changing by themselves). Others may read
   * these files too, so only this process's own events are looked for. */
  int wproc = inotify_add_watch(fd, "/proc/self/status", IN_OPEN | IN_ACCESS | IN_CLOSE);
  CHECK(wproc > 0);
  char buf[256];
  int f = open("/proc/self/status", O_RDONLY);
  CHECK(f >= 0 && read(f, buf, sizeof buf) > 0 && close(f) == 0);
  uint32_t want[3] = {IN_OPEN, IN_ACCESS, IN_CLOSE_NOWRITE};
  int found = 0;
  struct ev e;
  while (found < 3 && next_ev(fd, &e))
    if (e.wd == wproc && e.mask == want[found] && !e.has_name)
      found++;
  CHECK(found == 3);
  CHECK(inotify_add_watch(fd, "/proc", IN_ALL_EVENTS) > wproc);
  CHECK(inotify_add_watch(fd, "/dev/null", IN_MODIFY) > wproc);
  close(fd);
}

static int rm_one(const char *path, const struct stat *st, int type, struct FTW *ftw) {
  (void)st, (void)type, (void)ftw;
  chmod(path, 0700);
  remove(path);
  return 0;
}

int main(int argc, char **argv) {
  if (argc > 1)
    return 0; /* the exec of test_dir */
  const char *root = getenv("INOTIFY_DIR");
  snprintf(base, sizeof base, "%s/inotify-%d", root ? root : "/tmp", getpid());
  CHECK(mkdir(base, 0755) == 0);
  test_calls();
  test_dir();
  test_file();
  test_rename();
  test_flags();
  test_descriptor();
  test_limits();
  test_mounts();
  test_elsewhere(argv[0]);
  nftw(base, rm_one, 16, FTW_DEPTH | FTW_PHYS);
  printf("PASS\n");
  return 0;
}
