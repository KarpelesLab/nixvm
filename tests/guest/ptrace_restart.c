/* A traced call a signal interrupts, as arm64 restarts it (aarch64, and a
 * 32-bit ARM program on arm64, whose r0, r7 and Thumb svc stand for x0, x8
 * and the 4-byte svc below; gcc -static; the x86-64 counterpart is in
 * ptrace_regs.c):
 *  - The exit stop shows -ERESTARTSYS in x0 (-ERESTARTNOHAND for pause,
 *    -ERESTART_RESTARTBLOCK for a relative clock_nanosleep), pc after the
 *    svc and the call's number.
 *  - Before the signal-delivery stop the restart is readied: x0 back to the
 *    call's first argument, pc back on the svc (4 bytes back from wherever
 *    the tracer left it at the exit stop), the call forgotten
 *    (NT_ARM_SYSTEM_CALL -1). A tracer's x0 that isn't -ERESTART* there
 *    readies nothing.
 *  - A plain handler (or -ERESTARTNOHAND's, -ERESTART_RESTARTBLOCK's) turns
 *    it into -EINTR after the svc; an SA_RESTART one, or none, leaves the
 *    restart, from the svc it was readied at.
 *  - With no handler, -ERESTART_RESTARTBLOCK restarts as restart_syscall
 *    (x8 = 128), which sleeps on to the same deadline.
 */
#define _GNU_SOURCE
#include <elf.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int failures;
#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("FAIL line %d: ", __LINE__);                                      \
      printf(__VA_ARGS__);                                                     \
      printf("\n");                                                            \
      failures++;                                                              \
    }                                                                          \
  } while (0)

#if defined(__aarch64__) || defined(__arm__)

#ifndef NT_ARM_SYSTEM_CALL
#define NT_ARM_SYSTEM_CALL 0x404
#endif
#define GET_SYSCALL_INFO 0x420e

#if defined(__aarch64__)
typedef struct {
  unsigned long x[31], sp, pc, pstate;
} regs_t;
#define R0(r) ((r).x[0])
#define NRREG(r) ((r).x[8])
#define PC(r) ((r).pc)
#define SVC_LEN(r) 4UL
#else
/* ARM's struct pt_regs: r0-r15, cpsr, orig_r0. */
typedef struct {
  unsigned long uregs[18];
} regs_t;
#define R0(r) ((r).uregs[0])
#define NRREG(r) ((r).uregs[7])
#define PC(r) ((r).uregs[15])
#define SVC_LEN(r) ((r).uregs[16] & 0x20 ? 2UL : 4UL) /* Thumb's is 2 bytes */
/* musl names the call with a 64-bit timespec so. */
#ifndef SYS_clock_nanosleep
#define SYS_clock_nanosleep SYS_clock_nanosleep_time64
#define __NR_clock_nanosleep __NR_clock_nanosleep_time64
#endif
#endif

static int wait_for(pid_t c) {
  int st = 0;
  CHECK(waitpid(c, &st, __WALL) == c, "waitpid: %m");
  return st;
}

static void get_regs(pid_t c, regs_t *r) {
  struct iovec iov = {r, sizeof *r};
  CHECK(ptrace(PTRACE_GETREGSET, c, NT_PRSTATUS, &iov) == 0, "GETREGSET: %m");
}

static void set_regs(pid_t c, regs_t *r) {
  struct iovec iov = {r, sizeof *r};
  CHECK(ptrace(PTRACE_SETREGSET, c, NT_PRSTATUS, &iov) == 0, "SETREGSET: %m");
}

static int syscall_info(pid_t c, long *val);

#if defined(__aarch64__)
static int sys_nr(pid_t c) {
  int nr = 0;
  struct iovec iov = {&nr, sizeof nr};
  CHECK(ptrace(PTRACE_GETREGSET, c, NT_ARM_SYSTEM_CALL, &iov) == 0,
        "NT_ARM_SYSTEM_CALL: %m");
  return nr;
}
#else
/* A 32-bit tracer has no NT_ARM_SYSTEM_CALL (Linux/arm64 gives it arm's
 * own regsets): the number is the entry stop's, r7 at an exit stop, and
 * none (-1) at a signal stop. */
static int sys_nr(pid_t c) {
  long v = 0;
  int op = syscall_info(c, &v);
  if (op == 1)
    return v;
  if (op != 2)
    return -1;
  regs_t r;
  get_regs(c, &r);
  return NRREG(r);
}
#endif

/* PTRACE_GET_SYSCALL_INFO: its op (1 entry, 2 exit), and the number (at an
 * entry) or the result (at an exit). */
static int syscall_info(pid_t c, long *val) {
  unsigned char info[88] = {0};
  ptrace(GET_SYSCALL_INFO, c, sizeof info, info);
  memcpy(val, info + 24, sizeof *val);
  return info[0];
}

/* A child that stops for its tracer (PTRACE_TRACEME, SIGSTOP), then runs
 * `body` and exits with what it returns. */
static pid_t traced(int (*body)(void)) {
  pid_t c = fork();
  if (c == 0) {
    ptrace(PTRACE_TRACEME, 0, 0, 0);
    raise(SIGSTOP);
    _exit(body());
  }
  int st = wait_for(c);
  CHECK(WIFSTOPPED(st) && WSTOPSIG(st) == SIGSTOP, "first stop %#x", st);
  ptrace(PTRACE_SETOPTIONS, c, 0, PTRACE_O_TRACESYSGOOD | PTRACE_O_EXITKILL);
  return c;
}

/* Let it go from its stop, passing `sig`, and run to its end: its exit
 * status, or -1 for anything else. */
static int finish_with(pid_t c, int sig0) {
  ptrace(PTRACE_CONT, c, 0, sig0);
  for (;;) {
    int st = wait_for(c);
    if (WIFEXITED(st))
      return WEXITSTATUS(st);
    if (!WIFSTOPPED(st))
      return -1;
    int sig = WSTOPSIG(st);
    ptrace(PTRACE_CONT, c, 0,
           sig == SIGTRAP || sig == (SIGTRAP | 0x80) ? 0 : sig);
  }
}

/* Resume with PTRACE_SYSCALL until a syscall-entry stop of `nr`. */
static int to_entry(pid_t c, long nr) {
  for (int i = 0; i < 1000; i++) {
    ptrace(PTRACE_SYSCALL, c, 0, 0);
    int st = wait_for(c);
    if (!WIFSTOPPED(st))
      return 0;
    long v;
    if (WSTOPSIG(st) == (SIGTRAP | 0x80) && syscall_info(c, &v) == 1 &&
        v == nr)
      return 1;
  }
  return 0;
}

/* ---- read: -ERESTARTSYS --------------------------------------------------- */

/* read(fd, buf, n) by the svc at rs_site; rs_alt is another svc, which notes
 * it ran. */
long rs_read(long fd, void *buf, long n);
extern char rs_site[], rs_alt[];
volatile long rs_via_alt;
#if defined(__aarch64__)
__asm__(".text\n"
        ".globl rs_read\n"
        "rs_read:\n"
        "  mov x8, #63\n"
        ".globl rs_site\n"
        "rs_site:\n"
        "  svc #0\n"
        "  ret\n"
        ".globl rs_alt\n"
        "rs_alt:\n"
        "  svc #0\n"
        "  adrp x9, rs_via_alt\n"
        "  mov x10, #1\n"
        "  str x10, [x9, :lo12:rs_via_alt]\n"
        "  ret\n");
#else
__asm__(".text\n"
        ".syntax unified\n"
        ".thumb\n"
        ".globl rs_read\n"
        ".type rs_read, %function\n"
        ".thumb_func\n"
        "rs_read:\n"
        "  push {r7}\n"
        "  movs r7, #3\n"
        ".globl rs_site\n"
        "rs_site:\n"
        "  svc #0\n"
        "  pop {r7}\n"
        "  bx lr\n"
        ".globl rs_alt\n"
        "rs_alt:\n"
        "  svc #0\n"
        "  movw r2, #:lower16:rs_via_alt\n"
        "  movt r2, #:upper16:rs_via_alt\n"
        "  movs r3, #1\n"
        "  str r3, [r2]\n"
        "  pop {r7}\n"
        "  bx lr\n");
#endif

#define RS_PASS 1  /* the tracer passes the signal on (else drops it) */
#define RS_MOVE 2  /* it moves pc at the exit stop, to after rs_alt */
#define RS_EINTR 4 /* it makes the result -EINTR there */
#define RS_PLAIN 8 /* the handler is without SA_RESTART */

static int rs_pipe[2], rs_mode;
static volatile int rs_handled;
static void rs_on_usr1(int sig) {
  (void)sig;
  rs_handled++;
}

static int restart_body(void) {
  struct sigaction sa = {.sa_handler = rs_on_usr1};
  sa.sa_flags = rs_mode & RS_PLAIN ? 0 : SA_RESTART;
  sigaction(SIGUSR1, &sa, 0);
  char b[8];
  long r = rs_read(rs_pipe[0], b, 8);
  int pass = rs_mode & RS_PASS;
  int intr = rs_mode & RS_EINTR || (pass && rs_mode & RS_PLAIN);
  int bad = 0;
  if (r != (intr ? -EINTR : 8))
    bad |= 1;
  if (rs_via_alt != !!(rs_mode & RS_MOVE))
    bad |= 2;
  if (rs_handled != !!pass)
    bad |= 4;
  return bad;
}

static void restart_case(int mode) {
  rs_mode = mode;
  CHECK(pipe(rs_pipe) == 0, "pipe: %m");
  pid_t c = traced(restart_body);
  CHECK(to_entry(c, __NR_read), "mode %d: no read entry stop", mode);
  ptrace(PTRACE_SYSCALL, c, 0, 0);
  usleep(20000);
  kill(c, SIGUSR1);
  int st = wait_for(c);
  regs_t r;
  get_regs(c, &r);
  /* The exit stop: -ERESTARTSYS. */
  unsigned long fd = rs_pipe[0];
  CHECK(st >> 8 == (SIGTRAP | 0x80) && sys_nr(c) == __NR_read &&
            (long)R0(r) == -512 && PC(r) == (unsigned long)rs_site + SVC_LEN(r),
        "mode %d: interrupted read's exit stop %#x nr %d x0 %ld pc %#lx",
        mode, st, sys_nr(c), (long)R0(r), PC(r));
  unsigned long site = (unsigned long)rs_site;
  if (mode & RS_MOVE) {
    site = (unsigned long)rs_alt;
    PC(r) = site + SVC_LEN(r);
  }
  if (mode & RS_EINTR)
    R0(r) = -EINTR;
  set_regs(c, &r);
  /* The signal-delivery stop: the restart readied (or, after -EINTR,
   * nothing to ready), the call forgotten. */
  ptrace(PTRACE_SYSCALL, c, 0, 0);
  st = wait_for(c);
  get_regs(c, &r);
  unsigned long want_pc = mode & RS_EINTR ? site + SVC_LEN(r) : site;
  unsigned long want_x0 = mode & RS_EINTR ? (unsigned long)-EINTR : fd;
  CHECK(st >> 8 == SIGUSR1 && sys_nr(c) == -1 && R0(r) == want_x0 &&
            PC(r) == want_pc,
        "mode %d: signal stop %#x nr %d x0 %ld pc %#lx, want x0 %ld pc %#lx",
        mode, st, sys_nr(c), (long)R0(r), PC(r), (long)want_x0, want_pc);
  /* A restart runs the read again from the svc it was readied at. */
  int restarts = !(mode & RS_EINTR) && !(mode & RS_PASS && mode & RS_PLAIN);
  int sig = mode & RS_PASS ? SIGUSR1 : 0;
  int again = 0;
  for (int i = 0; restarts && i < 100; i++) {
    ptrace(PTRACE_SYSCALL, c, 0, sig);
    sig = 0;
    st = wait_for(c);
    if (!WIFSTOPPED(st))
      break;
    long nr;
    if (st >> 8 == (SIGTRAP | 0x80) && syscall_info(c, &nr) == 1 &&
        nr == __NR_read) {
      get_regs(c, &r);
      CHECK(PC(r) == site + SVC_LEN(r) && R0(r) == fd,
            "mode %d: restarted at %#lx x0 %ld, want %#lx", mode, PC(r),
            (long)R0(r), site + SVC_LEN(r));
      again = 1;
      break;
    }
  }
  CHECK(again || !restarts, "mode %d: the read didn't start again", mode);
  CHECK(write(rs_pipe[1], "12345678", 8) == 8, "write: %m");
  int bad = finish_with(c, sig);
  CHECK(bad == 0, "mode %d: the read: %d", mode, bad);
  close(rs_pipe[0]);
  close(rs_pipe[1]);
}

/* ---- pause: -ERESTARTNOHAND ----------------------------------------------- */

static int pause_body(void) {
  signal(SIGUSR1, rs_on_usr1);
  long r = syscall(SYS_ppoll, 0, 0, 0, 0, 8);
  return r == -1 && errno == EINTR && rs_handled == 1 ? 0 : 1;
}

static void pause_case(void) {
  rs_handled = 0;
  pid_t c = traced(pause_body);
  CHECK(to_entry(c, __NR_ppoll), "no ppoll entry stop");
  ptrace(PTRACE_SYSCALL, c, 0, 0);
  usleep(20000);
  kill(c, SIGUSR1);
  int st = wait_for(c);
  regs_t r;
  get_regs(c, &r);
  CHECK(st >> 8 == (SIGTRAP | 0x80) && (long)R0(r) == -514,
        "ppoll exit stop %#x x0 %ld", st, (long)R0(r));
  unsigned long pc = PC(r);
  ptrace(PTRACE_SYSCALL, c, 0, 0);
  st = wait_for(c);
  get_regs(c, &r);
  CHECK(st >> 8 == SIGUSR1 && PC(r) == pc - SVC_LEN(r) && R0(r) == 0,
        "ppoll signal stop %#x pc %#lx x0 %ld", st, PC(r), (long)R0(r));
  /* Its handler makes it -EINTR, after the svc. */
  CHECK(finish_with(c, SIGUSR1) == 0, "ppoll run");
}

/* ---- clock_nanosleep: -ERESTART_RESTARTBLOCK ------------------------------ */

#define NS_PASS 1 /* the signal goes to a handler (SA_RESTART: no matter) */

static int ns_mode;
static long elapsed_ms(struct timespec *a, struct timespec *b) {
  return (b->tv_sec - a->tv_sec) * 1000 + (b->tv_nsec - a->tv_nsec) / 1000000;
}

static int sleep_body(void) {
  struct sigaction sa = {.sa_handler = rs_on_usr1, .sa_flags = SA_RESTART};
  sigaction(SIGUSR1, &sa, 0);
  struct timespec req = {0, 400000000}, rem = {-1, -1}, t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  long r = syscall(SYS_clock_nanosleep, CLOCK_MONOTONIC, 0, &req, &rem);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  long ms = elapsed_ms(&t0, &t1);
  if (ns_mode & NS_PASS)
    /* Cut short, with the time left. */
    return r == -1 && errno == EINTR && rs_handled == 1 && rem.tv_sec == 0 &&
                   rem.tv_nsec > 0 && rem.tv_nsec < 400000000
               ? 0
               : 1;
  /* Slept on through restart_syscall, to the deadline it had. */
  return r == 0 && rs_handled == 0 && ms >= 390 && ms < 5000 ? 0 : 2;
}

static void sleep_case(int mode) {
  ns_mode = mode;
  rs_handled = 0;
  pid_t c = traced(sleep_body);
  CHECK(to_entry(c, __NR_clock_nanosleep), "no clock_nanosleep entry stop");
  ptrace(PTRACE_SYSCALL, c, 0, 0);
  usleep(50000);
  kill(c, SIGUSR1);
  int st = wait_for(c);
  regs_t r;
  get_regs(c, &r);
  long v = 0;
  int op = syscall_info(c, &v);
  CHECK(st >> 8 == (SIGTRAP | 0x80) && (long)R0(r) == -516 && op == 2 &&
            v == -516 && sys_nr(c) == __NR_clock_nanosleep,
        "mode %d: sleep's exit stop %#x x0 %ld op %d", mode, st, (long)R0(r),
        op);
  unsigned long pc = PC(r);
  ptrace(PTRACE_SYSCALL, c, 0, 0);
  st = wait_for(c);
  get_regs(c, &r);
  CHECK(st >> 8 == SIGUSR1 && PC(r) == pc - SVC_LEN(r) && R0(r) == CLOCK_MONOTONIC &&
            sys_nr(c) == -1,
        "mode %d: sleep's signal stop %#x pc %#lx x0 %ld nr %d", mode, st, PC(r),
        (long)R0(r), sys_nr(c));
  if (!(mode & NS_PASS)) {
    /* Dropped: it goes on as restart_syscall, from the same svc. */
    ptrace(PTRACE_SYSCALL, c, 0, 0);
    st = wait_for(c);
    get_regs(c, &r);
    op = syscall_info(c, &v);
    CHECK(st >> 8 == (SIGTRAP | 0x80) && op == 1 && v == __NR_restart_syscall &&
              NRREG(r) == __NR_restart_syscall && PC(r) == pc,
          "mode %d: restart_syscall entry stop %#x op %d nr %ld x8 %ld pc "
          "%#lx",
          mode, st, op, v, (long)NRREG(r), PC(r));
  }
  int bad = finish_with(c, mode & NS_PASS ? SIGUSR1 : 0);
  CHECK(bad == 0, "mode %d: the sleep: %d", mode, bad);
}

int main(void) {
  setvbuf(stdout, 0, _IONBF, 0);
  restart_case(RS_PASS);
  restart_case(RS_PASS | RS_MOVE);
  restart_case(RS_MOVE);
  restart_case(RS_PASS | RS_MOVE | RS_EINTR);
  restart_case(RS_PASS | RS_PLAIN);
  restart_case(RS_MOVE | RS_PLAIN);
  pause_case();
  sleep_case(0);
  sleep_case(NS_PASS);
  if (failures == 0)
    printf("PASS\n");
  return failures != 0;
}

#else
int main(void) {
  /* arm64's restarts only; x86-64's are checked in ptrace_regs. */
  printf("PASS\n");
  return 0;
}
#endif
