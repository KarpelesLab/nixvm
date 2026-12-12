/* execve's arguments and environment, as Linux takes them: each string up to
 * MAX_ARG_STRLEN (32 pages, its NUL included), else E2BIG; any number of them
 * within the total ARG_MAX allows (a quarter of the stack rlimit, at most
 * 6 MiB), else E2BIG; an unreadable pointer is EFAULT; and the bytes arrive as
 * they were sent, UTF-8 or not. The program execs itself to see what arrived. */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)

#define LONG 131000
#define MANY 10000
static const char RAW[] = "caf\xe9 \xff\xfe\x80";
static const char RAW_ENV[] = "RAW=\xc3\x28";

static const char *self;

static char *filled(size_t n, char c) {
  char *s = malloc(n + 1);
  CHECK(s);
  memset(s, c, n);
  s[n] = 0;
  return s;
}

/* Run self with `argv` and `envp`: its exit status. */
static int spawn(char **argv, char **envp) {
  fflush(stdout);
  pid_t pid = fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    execve(self, argv, envp);
    _exit(100 + errno);
  }
  int st;
  CHECK(waitpid(pid, &st, 0) == pid);
  return WIFEXITED(st) ? WEXITSTATUS(st) : 200;
}

static int all(const char *s, size_t n, char c) {
  if (strlen(s) != n) return 0;
  for (size_t i = 0; i < n; i++)
    if (s[i] != c) return 0;
  return 1;
}

/* The exec'd side: say what's wrong through the exit status. */
static int child(int argc, char **argv) {
  if (!strcmp(argv[1], "long")) {
    if (argc != 4) return 1;
    if (!all(argv[2], LONG, 'a')) return 2;
    if (strcmp(argv[3], RAW)) return 3;
    const char *e = getenv("BIG");
    if (!e || !all(e, LONG, 'b')) return 4;
    e = getenv("RAW");
    if (!e || strcmp(e, RAW_ENV + 4)) return 5;
    return 0;
  }
  if (!strcmp(argv[1], "pad")) return 0;
  if (!strcmp(argv[1], "many")) {
    if (argc != MANY + 2) return 1;
    for (int i = 0; i < MANY; i++) {
      char want[16];
      snprintf(want, sizeof want, "%d", i);
      if (strcmp(argv[i + 2], want)) return 2;
    }
    return 0;
  }
  return 99;
}

int main(int argc, char **argv) {
  if (argc > 1) return child(argc, argv);
  self = access("/execargs", X_OK) == 0 ? "/execargs" : "/proc/self/exe";

  /* A 131000-byte argument and environment string, and bytes that aren't
   * UTF-8, arrive whole. */
  char *a = filled(LONG, 'a');
  char *b = filled(LONG + 4, 'b');
  memcpy(b, "BIG=", 4);
  char *argv1[] = {"execargs", "long", a, (char *)RAW, NULL};
  char *envp1[] = {b, (char *)RAW_ENV, NULL};
  int st = spawn(argv1, envp1);
  CHECK(st == 0);

  /* Far more than 4096 arguments. */
  char **many = calloc(MANY + 3, sizeof *many);
  CHECK(many);
  many[0] = "execargs";
  many[1] = "many";
  for (int i = 0; i < MANY; i++) {
    many[i + 2] = malloc(16);
    snprintf(many[i + 2], 16, "%d", i);
  }
  st = spawn(many, envp1);
  CHECK(st == 0);

  /* 129 KiB is past MAX_ARG_STRLEN, as an argument or in the environment;
   * so is 32 pages exactly (with the NUL). These fail without a fork. */
  char *over = filled(129 * 1024, 'c');
  char *at_max = filled(32 * 4096, 'c');
  char *argv2[] = {"execargs", over, NULL};
  errno = 0;
  CHECK(execve(self, argv2, envp1) == -1 && errno == E2BIG);
  argv2[1] = at_max;
  errno = 0;
  CHECK(execve(self, argv2, envp1) == -1 && errno == E2BIG);
  char *envp2[] = {over, NULL};
  errno = 0;
  CHECK(execve(self, argv1, envp2) == -1 && errno == E2BIG);

  /* 64 strings of 120 KiB are 7.5 MiB, past any ARG_MAX. */
  char *big = filled(120 * 1024, 'd');
  char *argv3[66] = {"execargs"};
  for (int i = 1; i < 65; i++) argv3[i] = big;
  errno = 0;
  CHECK(execve(self, argv3, envp1) == -1 && errno == E2BIG);

  /* An unreadable string, or array, is EFAULT. */
  char *argv4[] = {"execargs", (char *)8, NULL};
  errno = 0;
  CHECK(execve(self, argv4, envp1) == -1 && errno == EFAULT);
  errno = 0;
  CHECK(execve(self, argv1, argv4) == -1 && errno == EFAULT);
  errno = 0;
  CHECK(execve(self, (char **)8, envp1) == -1 && errno == EFAULT);

  /* execveat from a directory descriptor: the name the program gets is
   * /dev/fd/N/<path>, and it counts. With the stack rlimit at 512 KiB the
   * limit is ARG_MAX (128 KiB) exactly; an argument that fills it to the
   * byte with that name fits, one byte more doesn't. */
  const char *slash = strrchr(self, '/');
  char dir[64], name[64];
  snprintf(dir, sizeof dir, "%.*s", (int)(slash - self), self);
  snprintf(name, sizeof name, "%s", slash + 1);
  if (!dir[0]) strcpy(dir, "/");
  int dfd = open(dir, O_RDONLY | O_DIRECTORY);
  CHECK(dfd >= 0);
  char shown[96];
  int shown_len = snprintf(shown, sizeof shown, "/dev/fd/%d/%s", dfd, name);
  /* Three pointers; "execargs", "pad" and the pad, each with its NUL; the name. */
  size_t pad_len = 128 * 1024 - 3 * 8 - 9 - 4 - 1 - (shown_len + 1);
  char *pad = filled(pad_len + 1, 'p');
  for (int extra = 0; extra < 2; extra++) {
    pad[pad_len + extra] = 0;
    char *argv5[] = {"execargs", "pad", pad, NULL};
    fflush(stdout);
    pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
      struct rlimit r = {512 * 1024, 512 * 1024};
      if (setrlimit(RLIMIT_STACK, &r)) _exit(98);
      syscall(SYS_execveat, dfd, name, argv5, (char *[]){NULL}, 0);
      _exit(100 + errno);
    }
    int st5;
    CHECK(waitpid(pid, &st5, 0) == pid);
    printf("execveat with a %zu-byte argument: %d\n", pad_len + extra, WEXITSTATUS(st5));
    CHECK(WIFEXITED(st5) && WEXITSTATUS(st5) == (extra ? 100 + E2BIG : 0));
    pad[pad_len + extra] = 'p';
  }

  printf("PASS\n");
  return 0;
}
