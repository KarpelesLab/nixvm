/* A `#!` script's interpreter gets the script by the name it was run by
 * (Linux's bprm->filename, then bprm->interp): the path given to execve,
 * a symlink's own and relative ones as they were written, not where they
 * lead. Multi-call scripts (Debian's update-updmap -> update-tl-stacked-
 * conffile) pick what to do from `basename "$0"`. execveat from a directory
 * descriptor runs "/dev/fd/N/path", and of a descriptor's own file
 * "/dev/fd/N"; neither can run a script if the descriptor is close-on-exec
 * (it would be gone: ENOENT). A script's interpreter that is a script runs
 * by the name the #! line gave it. `comm` is the basename of the name run
 * by; /proc/self/exe is the interpreter binary that actually runs.
 *
 * The program is its own interpreter: run as `self --interp script args`
 * it writes what it got to stdout. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)

#ifndef AT_EMPTY_PATH
#define AT_EMPTY_PATH 0x1000
#endif

static char self[PATH_MAX];
static char dir[] = "/tmp/scriptXXXXXX";
static char out[4096];

/* The interpreter: argv joined by '|', then comm and /proc/self/exe. */
static int interp(int argc, char **argv) {
  char comm[32] = "", exe[PATH_MAX] = "";
  int c = open("/proc/self/comm", O_RDONLY);
  if (c >= 0) {
    ssize_t n = read(c, comm, sizeof comm - 1);
    if (n > 0 && comm[n - 1] == '\n') n--;
    comm[n > 0 ? n : 0] = 0;
    close(c);
  }
  ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
  exe[n > 0 ? n : 0] = 0;
  for (int i = 1; i < argc; i++) printf("%s|", argv[i]);
  printf("comm=%s|exe=%s\n", comm, exe);
  return 0;
}

/* Run `fn(arg)` in a child with stdout to a pipe: what it wrote, in `out`,
 * and its exit status (100 + errno if the exec failed). */
static int capture(int (*fn)(void *), void *arg) {
  int p[2];
  CHECK(pipe(p) == 0);
  fflush(stdout);
  pid_t pid = fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    dup2(p[1], 1);
    close(p[0]);
    close(p[1]);
    fn(arg);
    _exit(100 + errno);
  }
  close(p[1]);
  size_t len = 0;
  ssize_t r;
  while ((r = read(p[0], out + len, sizeof out - 1 - len)) > 0) len += r;
  out[len] = 0;
  if (len && out[len - 1] == '\n') out[len - 1] = 0;
  close(p[0]);
  int st;
  CHECK(waitpid(pid, &st, 0) == pid);
  return WIFEXITED(st) ? WEXITSTATUS(st) : 200;
}

static char *args[] = {"argv0", "one", NULL};

static int run_execve(void *path) { return execve(path, args, environ); }
static int run_execvp(void *name) { return execvp(name, args); }

struct at {
  int fd;
  const char *path;
  int flags;
};
static int run_execveat(void *a) {
  struct at *x = a;
  return syscall(SYS_execveat, x->fd, x->path, args, environ, x->flags);
}

static void expect(const char *what, int status, const char *want) {
  if (status != 0 || strcmp(out, want) != 0) {
    printf("FAIL: %s: status %d, got \"%s\", want \"%s\"\n", what, status, out, want);
    exit(1);
  }
}

static void write_file(const char *name, const char *text, mode_t mode) {
  int fd = open(name, O_CREAT | O_WRONLY | O_TRUNC, mode);
  CHECK(fd >= 0);
  CHECK(write(fd, text, strlen(text)) == (ssize_t)strlen(text));
  close(fd);
}

int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "--interp")) return interp(argc, argv);
  ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  CHECK(n > 0);
  self[n] = 0;
  CHECK(mkdtemp(dir) != NULL);
  CHECK(chdir(dir) == 0);

  char text[PATH_MAX + 64], want[4096], path[PATH_MAX];
  snprintf(text, sizeof text, "#!%s --interp\n", self);
  write_file("real", text, 0755);
  CHECK(symlink("real", "rel") == 0);
  snprintf(path, sizeof path, "%s/real", dir);
  CHECK(symlink(path, "abs") == 0);
  CHECK(symlink("rel", "relrel") == 0);

  /* By its own name, and through symlinks: the name given. */
  const char *names[] = {"real", "rel", "abs", "relrel"};
  for (int i = 0; i < 4; i++) {
    snprintf(path, sizeof path, "%s/%s", dir, names[i]);
    snprintf(want, sizeof want, "--interp|%s|one|comm=%s|exe=%s", path, names[i], self);
    expect(path, capture(run_execve, path), want);
  }
  /* Relative names stay relative. */
  snprintf(want, sizeof want, "--interp|rel|one|comm=rel|exe=%s", self);
  expect("rel", capture(run_execve, "rel"), want);
  snprintf(want, sizeof want, "--interp|./abs|one|comm=abs|exe=%s", self);
  expect("./abs", capture(run_execve, "./abs"), want);
  snprintf(want, sizeof want, "--interp|../%s/rel|one|comm=rel|exe=%s", strrchr(dir, '/') + 1, self);
  snprintf(path, sizeof path, "../%s/rel", strrchr(dir, '/') + 1);
  expect("../dir/rel", capture(run_execve, path), want);
  /* Found on $PATH: the shell's (libc's) dir/name. */
  CHECK(setenv("PATH", dir, 1) == 0);
  snprintf(want, sizeof want, "--interp|%s/abs|one|comm=abs|exe=%s", dir, self);
  expect("PATH abs", capture(run_execvp, "abs"), want);
  snprintf(want, sizeof want, "--interp|%s/rel|one|comm=rel|exe=%s", dir, self);
  expect("PATH rel", capture(run_execvp, "rel"), want);

  /* execveat from a directory descriptor: /dev/fd/N/path. */
  int dfd = open(".", O_RDONLY | O_DIRECTORY);
  CHECK(dfd >= 0);
  struct at at = {dfd, "rel", 0};
  snprintf(want, sizeof want, "--interp|/dev/fd/%d/rel|one|comm=rel|exe=%s", dfd, self);
  expect("execveat dirfd", capture(run_execveat, &at), want);
  /* An absolute path ignores the descriptor. */
  snprintf(path, sizeof path, "%s/abs", dir);
  at.path = path;
  snprintf(want, sizeof want, "--interp|%s|one|comm=abs|exe=%s", path, self);
  expect("execveat dirfd abs", capture(run_execveat, &at), want);
  /* Of the descriptor's own file: /dev/fd/N, comm from what runs. */
  int sfd = open("rel", O_RDONLY);
  CHECK(sfd >= 0);
  struct at empty = {sfd, "", AT_EMPTY_PATH};
  const char *base = strrchr(self, '/') + 1;
  char comm[16];
  snprintf(comm, sizeof comm, "%.15s", base);
  snprintf(want, sizeof want, "--interp|/dev/fd/%d|one|comm=%s|exe=%s", sfd, comm, self);
  expect("execveat AT_EMPTY_PATH", capture(run_execveat, &empty), want);
  /* Close-on-exec descriptors: the script would be gone. */
  CHECK(fcntl(sfd, F_SETFD, FD_CLOEXEC) == 0);
  CHECK(capture(run_execveat, &empty) == 100 + ENOENT);
  CHECK(fcntl(dfd, F_SETFD, FD_CLOEXEC) == 0);
  at.path = "rel";
  CHECK(capture(run_execveat, &at) == 100 + ENOENT);
  close(sfd);
  close(dfd);

  /* An interpreter that is itself a script, through a symlink. */
  snprintf(text, sizeof text, "#!%s/rel\n", dir);
  write_file("outer", text, 0755);
  CHECK(symlink("outer", "louter") == 0);
  snprintf(want, sizeof want, "--interp|%s/rel|louter|one|comm=louter|exe=%s", dir, self);
  expect("nested", capture(run_execve, "louter"), want);

  const char *made[] = {"louter", "outer", "relrel", "abs", "rel", "real"};
  for (int i = 0; i < 6; i++) CHECK(unlink(made[i]) == 0);
  CHECK(chdir("/") == 0 && rmdir(dir) == 0);
  printf("PASS\n");
  return 0;
}
