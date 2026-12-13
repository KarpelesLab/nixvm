/* Controlling terminals and job control, as a terminal emulator's shell
 * meets them (xterm: setsid, then open the slave by name; forkpty: the
 * parent opened the slave first, the child takes it with TIOCSCTTY).
 *
 * - A session leader without a controlling terminal that opens a pty slave
 *   without O_NOCTTY acquires it: /dev/tty opens, TIOCGSID is its session,
 *   and the foreground group is its own, whoever opened the slave before.
 * - With O_NOCTTY it doesn't (/dev/tty is ENXIO) until TIOCSCTTY.
 * - TIOCSCTTY is EPERM for a non-leader, for a leader that already has a
 *   terminal, and for a terminal that is another session's.
 * - TIOCNOTTY gives it up.
 * - Job control: a background read stops with SIGTTIN (EIO when SIGTTIN is
 *   ignored), a background write with TOSTOP stops with SIGTTOU, and so
 *   does a background tcsetpgrp unless SIGTTOU is ignored (as shells do).
 *   Once moved to the foreground, the reader gets its line.
 * - An interactive shell's start (busybox ash's setjobctl: loop until the
 *   terminal's foreground group is ours, then take it) reaches its prompt.
 * - When the session leader exits, the foreground group gets SIGHUP and
 *   the terminal is free to be another session's. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); fflush(stdout); _exit(1); } } while (0)

static int new_pty(char *name) {
  int m = posix_openpt(O_RDWR | O_NOCTTY);
  CHECK(m >= 0);
  CHECK(grantpt(m) == 0 && unlockpt(m) == 0);
  strcpy(name, ptsname(m));
  return m;
}

/* Run `f` in a child; check it exits 0. */
static void in_child(void (*f)(int, const char *), int m, const char *name) {
  pid_t pid = fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    alarm(20);
    f(m, name);
    _exit(0);
  }
  int st;
  CHECK(waitpid(pid, &st, 0) == pid);
  if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
    printf("FAIL: child status %#x\n", st);
    exit(1);
  }
}

/* xterm's child: setsid, open the slave by name. */
static void acquire_on_open(int m, const char *name) {
  CHECK(setsid() == getpid());
  int t = open(name, O_RDWR);
  CHECK(t >= 0);
  CHECK(tcgetpgrp(t) == getpid());
  pid_t sid = -1;
  CHECK(ioctl(t, TIOCGSID, &sid) == 0 && sid == getpid());
  int tty = open("/dev/tty", O_RDWR);
  CHECK(tty >= 0);
  CHECK(tcgetpgrp(tty) == getpid());
  /* A second leader-less open doesn't change anything. */
  int again = open(name, O_RDWR);
  CHECK(again >= 0 && tcgetpgrp(again) == getpid());
  /* ash's setjobctl, then a prompt and a line. */
  int fd = tty;
  pid_t pg;
  while ((pg = tcgetpgrp(fd)) != getpgrp()) {
    CHECK(pg >= 0);
    killpg(0, SIGTTIN);
  }
  CHECK(tcsetpgrp(fd, getpgrp()) == 0);
  CHECK(write(fd, "$ ", 2) == 2);
  char buf[64];
  CHECK(read(m, buf, 2) == 2 && memcmp(buf, "$ ", 2) == 0);
  CHECK(write(m, "hi\n", 3) == 3);
  ssize_t n = read(fd, buf, sizeof buf);
  CHECK(n == 3 && memcmp(buf, "hi\n", 3) == 0);
}

/* O_NOCTTY, then TIOCSCTTY (and TIOCNOTTY). */
static void acquire_by_ioctl(int m, const char *name) {
  (void)m;
  CHECK(setsid() == getpid());
  int t = open(name, O_RDWR | O_NOCTTY);
  CHECK(t >= 0);
  errno = 0;
  CHECK(open("/dev/tty", O_RDWR) < 0 && errno == ENXIO);
  pid_t sid;
  CHECK(ioctl(t, TIOCGSID, &sid) < 0 && errno == ENOTTY);
  CHECK(tcgetpgrp(t) < 0 && errno == ENOTTY);
  CHECK(ioctl(t, TIOCSCTTY, 0) == 0);
  CHECK(tcgetpgrp(t) == getpid());
  CHECK(ioctl(t, TIOCGSID, &sid) == 0 && sid == getpid());
  int tty = open("/dev/tty", O_RDWR);
  CHECK(tty >= 0);
  /* Already ours: again is fine. */
  CHECK(ioctl(t, TIOCSCTTY, 0) == 0);
  /* Another terminal while we have one: EPERM. */
  char other[64];
  int m2 = new_pty(other);
  int t2 = open(other, O_RDWR | O_NOCTTY);
  CHECK(t2 >= 0);
  CHECK(ioctl(t2, TIOCSCTTY, 0) < 0 && errno == EPERM);
  /* Opening it without O_NOCTTY doesn't take it either. */
  int t3 = open(other, O_RDWR);
  CHECK(t3 >= 0);
  CHECK(tcgetpgrp(t3) < 0 && errno == ENOTTY);
  close(m2);
  /* A child (not a leader) can't take a terminal. */
  pid_t c = fork();
  if (c == 0) {
    char o[64];
    int mm = new_pty(o);
    int tt = open(o, O_RDWR | O_NOCTTY);
    _exit(ioctl(tt, TIOCSCTTY, 0) < 0 && errno == EPERM && mm >= 0 ? 0 : 1);
  }
  int st;
  CHECK(waitpid(c, &st, 0) == c && WIFEXITED(st) && WEXITSTATUS(st) == 0);
  /* Nor can another session take ours. */
  c = fork();
  if (c == 0) {
    setsid();
    _exit(ioctl(t, TIOCSCTTY, 0) < 0 && errno == EPERM ? 0 : 1);
  }
  CHECK(waitpid(c, &st, 0) == c && WIFEXITED(st) && WEXITSTATUS(st) == 0);
  /* TIOCNOTTY: no controlling terminal any more. */
  signal(SIGHUP, SIG_IGN);
  CHECK(ioctl(tty, TIOCNOTTY) == 0);
  CHECK(open("/dev/tty", O_RDWR) < 0 && errno == ENXIO);
  CHECK(ioctl(t, TIOCSCTTY, 0) == 0);
}

/* fork a child into a group of its own that runs `f`; return its pid. */
static pid_t job(void (*f)(int), int fd) {
  pid_t c = fork();
  CHECK(c >= 0);
  if (c == 0) {
    setpgid(0, 0);
    f(fd);
    _exit(0);
  }
  setpgid(c, c);
  return c;
}

static void bg_read(int fd) {
  char buf[64];
  ssize_t n = read(fd, buf, sizeof buf);
  _exit(n == 6 && memcmp(buf, "hello\n", 6) == 0 ? 0 : 3);
}

static void bg_read_ignored(int fd) {
  signal(SIGTTIN, SIG_IGN);
  char buf[8];
  _exit(read(fd, buf, sizeof buf) < 0 && errno == EIO ? 0 : 3);
}

static void bg_write(int fd) { _exit(write(fd, "x", 1) == 1 ? 0 : 3); }

static void bg_tcsetpgrp(int fd) { _exit(tcsetpgrp(fd, getpgrp()) == 0 ? 0 : 3); }

static void bg_tcsetpgrp_ignored(int fd) {
  signal(SIGTTOU, SIG_IGN);
  _exit(tcsetpgrp(fd, getpgrp()) == 0 ? 0 : 3);
}

static void stops_with(pid_t c, int sig) {
  int st;
  CHECK(waitpid(c, &st, WUNTRACED) == c);
  if (!WIFSTOPPED(st) || WSTOPSIG(st) != sig) {
    printf("FAIL: job %d: status %#x, wanted a stop by %d\n", c, st, sig);
    _exit(1);
  }
}

static void exits_ok(pid_t c) {
  int st;
  CHECK(waitpid(c, &st, 0) == c);
  if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
    printf("FAIL: job %d: status %#x\n", c, st);
    _exit(1);
  }
}

static void job_control(int m, const char *name) {
  CHECK(setsid() == getpid());
  int t = open(name, O_RDWR);
  CHECK(t >= 0 && tcgetpgrp(t) == getpid());
  /* A background read stops; in the foreground it reads. */
  pid_t c = job(bg_read, t);
  stops_with(c, SIGTTIN);
  signal(SIGTTOU, SIG_IGN);
  CHECK(tcsetpgrp(t, c) == 0);
  CHECK(tcgetpgrp(t) == c);
  CHECK(write(m, "hello\n", 6) == 6);
  CHECK(kill(c, SIGCONT) == 0);
  exits_ok(c);
  CHECK(tcsetpgrp(t, getpgrp()) == 0);
  signal(SIGTTOU, SIG_DFL);
  /* SIGTTIN ignored: EIO. */
  exits_ok(job(bg_read_ignored, t));
  /* Background writes are fine without TOSTOP, stop with it. */
  exits_ok(job(bg_write, t));
  struct termios tio;
  CHECK(tcgetattr(t, &tio) == 0);
  tio.c_lflag |= TOSTOP;
  CHECK(tcsetattr(t, TCSANOW, &tio) == 0);
  c = job(bg_write, t);
  stops_with(c, SIGTTOU);
  kill(c, SIGKILL);
  waitpid(c, NULL, 0);
  tio.c_lflag &= ~TOSTOP;
  CHECK(tcsetattr(t, TCSANOW, &tio) == 0);
  /* A background tcsetpgrp stops, unless SIGTTOU is ignored. */
  c = job(bg_tcsetpgrp, t);
  stops_with(c, SIGTTOU);
  kill(c, SIGKILL);
  waitpid(c, NULL, 0);
  CHECK(tcgetpgrp(t) == getpgrp());
  exits_ok(job(bg_tcsetpgrp_ignored, t));
  CHECK(tcgetpgrp(t) != getpgrp());
  /* A group of another session: EPERM. */
  signal(SIGTTOU, SIG_IGN);
  CHECK(tcsetpgrp(t, getppid()) < 0 && errno == EPERM);
  CHECK(tcsetpgrp(t, getpgrp()) == 0);
  /* The master isn't subject to any of it. */
  CHECK(tcgetpgrp(m) == getpgrp());
}

/* The leader exits: its foreground group gets SIGHUP. */
static void hangup(int m, const char *name) {
  int ready[2], res[2];
  CHECK(pipe(ready) == 0 && pipe(res) == 0);
  pid_t leader = fork();
  CHECK(leader >= 0);
  if (leader == 0) {
    setsid();
    int t = open(name, O_RDWR);
    CHECK(t >= 0);
    pid_t c = fork();
    if (c == 0) {
      /* Same group as the leader: the foreground. */
      sigset_t s;
      sigemptyset(&s);
      sigaddset(&s, SIGHUP);
      sigprocmask(SIG_BLOCK, &s, NULL);
      CHECK(write(ready[1], "r", 1) == 1);
      int sig = 0;
      sigwait(&s, &sig);
      CHECK(write(res[1], sig == SIGHUP ? "h" : "?", 1) == 1);
      /* No controlling terminal any more. */
      errno = 0;
      int gone = open("/dev/tty", O_RDWR) < 0 && errno == ENXIO;
      CHECK(write(res[1], gone ? "n" : "?", 1) == 1);
      _exit(0);
    }
    char b;
    CHECK(read(ready[0], &b, 1) == 1);
    _exit(0);
  }
  close(ready[1]);
  close(res[1]);
  CHECK(waitpid(leader, NULL, 0) == leader);
  char got[4] = {0};
  CHECK(read(res[0], got, 1) == 1 && read(res[0], got + 1, 1) == 1);
  if (strcmp(got, "hn") != 0) {
    printf("FAIL: hangup: %s\n", got);
    exit(1);
  }
  close(ready[0]);
  close(res[0]);
  /* The terminal is free: a new session takes it. */
  in_child(acquire_on_open, m, name);
}

int main(void) {
  char name[64];
  /* The parent opens the slave first (O_NOCTTY, as openpty does), then
   * the child takes it. */
  int m = new_pty(name);
  int s = open(name, O_RDWR | O_NOCTTY);
  CHECK(s >= 0);
  in_child(acquire_on_open, m, name);
  close(s);
  close(m);
  m = new_pty(name);
  in_child(acquire_by_ioctl, m, name);
  close(m);
  m = new_pty(name);
  in_child(job_control, m, name);
  close(m);
  m = new_pty(name);
  hangup(m, name);
  close(m);
  printf("PASS\n");
  return 0;
}
