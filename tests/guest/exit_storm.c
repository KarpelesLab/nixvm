/* A process goes the way a Go program does, while every one of its many
 * threads is busy on its own CPU: a thread that isn't the leader calls
 * exit_group, a thread faults, or another process SIGKILLs it, while the
 * leader and its siblings make syscalls, compute, wait on futexes, sleep in
 * nanosleep and block reading a pipe. Its parent waits for it at once, so it
 * reaps the dead leader while the leader's thread may still be finishing on
 * another CPU: the leader's slot must not be freed (and taken by the next
 * fork) before its CPU has let go of it. */
#define _GNU_SOURCE
#include <errno.h>
#include <linux/futex.h>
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

#define THREADS 14
#define ROUNDS 30

static volatile int word;
static volatile int started;
static int pipefd[2];

static void *syscalls(void *a) {
  (void)a;
  __sync_fetch_and_add(&started, 1);
  for (;;) {
    syscall(SYS_getpid);
    syscall(SYS_gettid);
  }
  return 0;
}

static void *compute(void *a) {
  volatile unsigned long x = (unsigned long)a;
  __sync_fetch_and_add(&started, 1);
  for (;;) x = x * 6364136223846793005UL + 1;
  return 0;
}

static void *futex_wait(void *a) {
  (void)a;
  __sync_fetch_and_add(&started, 1);
  for (;;) syscall(SYS_futex, &word, FUTEX_WAIT_PRIVATE, 0, 0, 0, 0);
  return 0;
}

static void *sleeper(void *a) {
  (void)a;
  struct timespec ts = {0, 100000};
  __sync_fetch_and_add(&started, 1);
  for (;;) nanosleep(&ts, 0);
  return 0;
}

static void *reader(void *a) {
  (void)a;
  char c;
  __sync_fetch_and_add(&started, 1);
  for (;;) read(pipefd[0], &c, 1);
  return 0;
}

static void *(*const kinds[])(void *) = {syscalls, compute, futex_wait, sleeper, reader};

/* How a round's process ends. */
enum { EXIT_GROUP, FAULT, KILLED, MODES };

static void *ender(void *a) {
  long mode = (long)a;
  while (started < THREADS) sched_yield();
  for (int i = 0; i < 50; i++) {
    syscall(SYS_futex, &word, FUTEX_WAKE_PRIVATE, THREADS, 0, 0, 0);
    syscall(SYS_getpid);
  }
  if (mode == FAULT) *(volatile int *)8 = 1;
  syscall(SYS_exit_group, 3);
  return 0;
}

static void child(int round) {
  int mode = round % MODES;
  pthread_t t;
  CHECK(pipe(pipefd) == 0);
  for (long i = 0; i < THREADS; i++) CHECK(pthread_create(&t, 0, kinds[i % 5], (void *)i) == 0);
  if (mode != KILLED) CHECK(pthread_create(&t, 0, ender, (void *)(long)mode) == 0);
  /* The leader itself stays busy: in syscalls, and in user code between. */
  for (unsigned i = 0;; i++) {
    syscall(SYS_getppid);
    if (i % 8 == 0) syscall(SYS_futex, &word, FUTEX_WAKE_PRIVATE, 1, 0, 0, 0);
  }
}

int main(int argc, char **argv) {
  int rounds = argc > 1 ? atoi(argv[1]) : ROUNDS;
  for (int r = 0; r < rounds; r++) {
    started = 0;
    pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) child(r);
    int mode = r % MODES;
    if (mode == KILLED) {
      struct timespec ts = {0, 2000000 + (r % 7) * 300000};
      nanosleep(&ts, 0);
      CHECK(kill(pid, SIGKILL) == 0);
    }
    int status;
    CHECK(waitpid(pid, &status, 0) == pid);
    int ok = mode == EXIT_GROUP ? WIFEXITED(status) && WEXITSTATUS(status) == 3
             : mode == FAULT    ? WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV
                                : WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL;
    if (!ok) {
      printf("FAIL: round %d (mode %d): status %#x\n", r, mode, status);
      exit(1);
    }
  }
  printf("PASS\n");
  return 0;
}
