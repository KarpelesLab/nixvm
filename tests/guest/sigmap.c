/* Delivering a signal maps nothing into the process: the code a handler
 * returns through is in the address space from the start (a restorer of the
 * C library's own, or the vDSO's `__kernel_rt_sigreturn`, which is what an
 * arm64 handler gets). nixvm mapped a page for it at a task's first signal
 * on arm64, wherever the next mmap() would have gone: a hole the program
 * had just made with munmap() was a mapping again, with code in it, and
 * each thread whose creator had taken no signal yet got another such page.
 *
 * So: a hole made before a task's first signal is still a hole after it,
 * for the first thread and for one made later, and /proc/self/maps has no
 * more lines than before. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)

#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

static volatile sig_atomic_t handled;

static void handler(int sig) {
  (void)sig;
  handled++;
}

/* How many mappings the process has, read with nothing that allocates. */
static int mappings(void) {
  static char buf[1 << 16];
  int fd = open("/proc/self/maps", O_RDONLY), lines = 0;
  ssize_t n;
  if (fd < 0) return -1;
  while ((n = read(fd, buf, sizeof buf)) > 0)
    for (ssize_t i = 0; i < n; i++) lines += buf[i] == '\n';
  close(fd);
  return lines;
}

/* The calling thread's first signals: nothing is mapped for them. */
static void *first_signals(void *who) {
  /* Holes of a few sizes, as an allocator that takes the first place that
   * fits would be given: each is free again, with mappings on both sides. */
  char *holes[3];
  size_t sizes[3] = {4096, 2 * 4096, 16 * 4096};
  for (int i = 0; i < 3; i++) {
    char *p = mmap(NULL, sizes[i] + 2 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(p != MAP_FAILED);
    holes[i] = p + 4096;
    CHECK(munmap(holes[i], sizes[i]) == 0);
  }
  int before = mappings();
  int had = handled;
  CHECK(pthread_kill(pthread_self(), SIGUSR1) == 0);
  CHECK(raise(SIGUSR2) == 0);
  CHECK(handled == had + 2);
  int after = mappings();
  for (int i = 0; i < 3; i++) {
    /* Still nothing there: the whole of it can be mapped, not over
     * anything. (A kernel without MAP_FIXED_NOREPLACE takes the address as
     * a hint, and gives another one if something is there.) */
    char *p = mmap(holes[i], sizes[i], PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p != holes[i]) {
      printf("FAIL: the first signals of %s left a mapping in a hole of %zu bytes (errno %d)\n",
             (char *)who, sizes[i], p == MAP_FAILED ? errno : 0);
      exit(1);
    }
    CHECK(munmap(holes[i] - 4096, sizes[i] + 2 * 4096) == 0);
  }
  if (before >= 0 && after > before) {
    printf("FAIL: the first signals of %s mapped something: %d mappings, then %d\n", (char *)who,
           before, after);
    exit(1);
  }
  return NULL;
}

static int gate[2];

static void *waits_then_signals(void *who) {
  char c;
  CHECK(read(gate[0], &c, 1) == 1);
  return first_signals(who);
}

int main(void) {
  setvbuf(stdout, NULL, _IONBF, 0);
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = handler;
  CHECK(sigaction(SIGUSR1, &sa, NULL) == 0);
  CHECK(sigaction(SIGUSR2, &sa, NULL) == 0);
  CHECK(pipe(gate) == 0);

  /* A thread made before any signal was taken: its first signals come
   * after the first thread's. */
  pthread_t early, late;
  CHECK(pthread_create(&early, NULL, waits_then_signals, "a thread made before any signal") == 0);
  first_signals("the first thread");
  CHECK(write(gate[1], "x", 1) == 1);
  CHECK(pthread_join(early, NULL) == 0);
  /* And one made after them. */
  CHECK(pthread_create(&late, NULL, first_signals, "a thread made after the first signals") == 0);
  CHECK(pthread_join(late, NULL) == 0);
  CHECK(handled == 6);
  printf("PASS\n");
  return 0;
}
