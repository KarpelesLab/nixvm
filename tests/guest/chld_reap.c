/* A parent told of its child's death finds the child there to reap. Linux
 * sends SIGCHLD (and ends a blocked wait) as the child becomes waitable, so
 * the waitpid(WNOHANG) that follows the signal returns the child, never 0:
 * coreutils' timeout sleeps in sigsuspend and asks that way once per
 * SIGCHLD, .NET's and libuv's child watchers do from their SIGCHLD handling,
 * and all of them wait for ever for a child that "hasn't exited" then.
 *
 * The child dies each of the ways that leave some of its threads busy on
 * other CPUs at that moment: its only thread exits, a thread that isn't the
 * leader calls exit_group while the others compute and make syscalls, or
 * its parent kills it — which the parent hears of before it has left its
 * own kill(). */
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)

#define ROUNDS 150

static volatile int started;
static volatile int handled;

static void on_chld(int sig) {
  (void)sig;
  handled = 1;
}

static void *computes(void *a) {
  (void)a;
  __sync_fetch_and_add(&started, 1);
  for (volatile unsigned long n = 0;; n++) {
  }
  return 0;
}

static void *syscalls(void *a) {
  (void)a;
  __sync_fetch_and_add(&started, 1);
  for (;;) syscall(SYS_getppid);
  return 0;
}

static void *leaves(void *a) {
  while (started < 2) {
  }
  syscall(SYS_exit_group, (int)(long)a);
  return 0;
}

/* The child of round `r`: how it dies is `r % 3`. */
static void child(int r, int ready) {
  pthread_t t;
  int code = r & 0x3f;
  if (r % 3 == 0) _exit(code);
  CHECK(pthread_create(&t, 0, computes, 0) == 0);
  CHECK(pthread_create(&t, 0, syscalls, 0) == 0);
  if (r % 3 == 1) {
    CHECK(pthread_create(&t, 0, leaves, (void *)(long)code) == 0);
  } else {
    while (started < 2) {
    }
    CHECK(write(ready, "k", 1) == 1);
  }
  for (volatile unsigned long n = 0;; n++) {
  }
}

int main(void) {
  sigset_t chld, none, old;
  struct sigaction sa;
  int misses = 0, early = 0;

  memset(&sa, 0, sizeof sa);
  sa.sa_handler = on_chld;
  CHECK(sigaction(SIGCHLD, &sa, 0) == 0);
  sigemptyset(&chld);
  sigaddset(&chld, SIGCHLD);
  CHECK(sigprocmask(SIG_BLOCK, &chld, &old) == 0);
  none = old;
  sigdelset(&none, SIGCHLD);

  for (int r = 0; r < ROUNDS; r++) {
    int ready[2], status = 0, code = r & 0x3f;
    siginfo_t si;
    char c;
    CHECK(pipe(ready) == 0);
    pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
      close(ready[0]);
      child(r, ready[1]);
    }
    close(ready[1]);
    if (r % 3 == 2) {
      CHECK(read(ready[0], &c, 1) == 1);
      /* Alive, so not to be found yet. */
      if (waitpid(pid, &status, WNOHANG) != 0) early++;
      CHECK(kill(pid, SIGKILL) == 0);
    }
    close(ready[0]);

    /* Told of it by a handler that ends sigsuspend, or by sigtimedwait. */
    memset(&si, 0, sizeof si);
    if (r & 1) {
      handled = 0;
      while (!handled) {
        CHECK(sigsuspend(&none) == -1 && errno == EINTR);
      }
    } else {
      struct timespec limit = {20, 0};
      CHECK(sigtimedwait(&chld, &si, &limit) == SIGCHLD);
      CHECK(si.si_pid == pid);
      CHECK(si.si_code == (r % 3 == 2 ? CLD_KILLED : CLD_EXITED));
      CHECK(si.si_status == (r % 3 == 2 ? SIGKILL : code));
    }

    /* It is there: to look at, and then to reap. */
    memset(&si, 0, sizeof si);
    CHECK(waitid(P_PID, pid, &si, WEXITED | WNOHANG | WNOWAIT) == 0);
    pid_t got = si.si_pid == pid ? waitpid(pid, &status, WNOHANG) : 0;
    if (got != pid) {
      CHECK(got == 0);
      misses++;
      CHECK(waitpid(pid, &status, 0) == pid);
    }
    if (r % 3 == 2) {
      CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);
    } else {
      CHECK(WIFEXITED(status) && WEXITSTATUS(status) == code);
    }
    CHECK(waitpid(pid, &status, WNOHANG) == -1 && errno == ECHILD);
  }
  printf("rounds=%d misses=%d early=%d\n", ROUNDS, misses, early);
  if (misses || early) {
    printf("FAIL: a child its parent was told had died was not there to reap\n");
    return 1;
  }
  printf("PASS\n");
  return 0;
}
