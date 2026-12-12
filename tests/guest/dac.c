/* File permissions for a user who isn't root (Linux's generic_permission and
 * the path calls' checks): owner, group (supplementary groups too) and other
 * bits; search permission on every directory of a path; write permission on
 * the directory to make, remove or rename a name there, and a sticky
 * directory's rule; protected hardlinks; execute permission for execve, a
 * script's interpreter and a program's dynamic linker; access() by the real
 * ids, faccessat2(AT_EACCESS) by the effective ones; setfsuid. And what root
 * may do: anything but execute a file with no execute bit.
 *
 * Starts as root, makes the files in a directory of its own under /tmp (and
 * under /, where that can be written), then checks them as uid 1000 (group
 * 1000, supplementary group 2000) in a child. Not root, it has nothing to
 * check; on Linux, run it as root in a user namespace mapping a range of ids:
 *   unshare --map-users=0:$(id -u):1 --map-users=1:100000:65535 \
 *           --map-groups=0:$(id -g):1 --map-groups=1:100000:65535 ./dac
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <grp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/fsuid.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef SYS_faccessat2
#define SYS_faccessat2 439
#endif

static int fails;
#define CHECK(c, ...) do { int ok_ = (c); int e_ = errno; printf("%s: ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf(" (errno %d)\n", e_); fflush(stdout); if (!ok_) fails++; } while (0)
/* `r` failed with `want`. */
#define FAILS(r, want) ((r) < 0 && errno == (want))

#define U 1000
#define G 1000
#define SUPP 2000
#define OTHER 1001

#if defined(__aarch64__) || defined(__arm__)
#define MACHINE 183
/* mov x0, #42; mov x8, #93 (exit); svc #0 */
static const uint8_t EXIT42[] = {0x40, 0x05, 0x80, 0xd2, 0xa8, 0x0b, 0x80, 0xd2, 0x01, 0x00, 0x00, 0xd4};
#else
#define MACHINE 62
/* mov edi, 42; mov eax, 60 (exit); syscall */
static const uint8_t EXIT42[] = {0xbf, 0x2a, 0, 0, 0, 0xb8, 0x3c, 0, 0, 0, 0x0f, 0x05};
#endif

static void put16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static void put32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void put64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

/* A static ELF64 program that exits 42, naming `interp` as its dynamic linker
 * when that's not NULL; with `mode`. */
static void write_elf(const char *path, const char *interp, mode_t mode) {
  uint8_t f[512] = {0};
  uint64_t vaddr = 0x400000;
  int nph = interp ? 2 : 1;
  size_t ph = 64, str = ph + 56 * nph, code = str + (interp ? strlen(interp) + 1 : 0);
  code = (code + 15) & ~(size_t)15;
  size_t size = code + sizeof EXIT42;
  memcpy(f, "\177ELF\2\1\1", 7);
  put16(f + 16, 2);
  put16(f + 18, MACHINE);
  put32(f + 20, 1);
  put64(f + 24, vaddr + code);
  put64(f + 32, ph);
  put16(f + 52, 64);
  put16(f + 54, 56);
  put16(f + 56, nph);
  uint8_t *p = f + ph;
  if (interp) {
    put32(p, 3);
    put32(p + 4, 4);
    put64(p + 8, str);
    put64(p + 16, vaddr + str);
    put64(p + 32, strlen(interp) + 1);
    put64(p + 40, strlen(interp) + 1);
    put64(p + 48, 1);
    strcpy((char *)f + str, interp);
    p += 56;
  }
  put32(p, 1);
  put32(p + 4, 5);
  put64(p + 16, vaddr);
  put64(p + 24, vaddr);
  put64(p + 32, size);
  put64(p + 40, size);
  put64(p + 48, 0x1000);
  memcpy(f + code, EXIT42, sizeof EXIT42);
  int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
  if (fd < 0 || write(fd, f, size) != (ssize_t)size || close(fd) < 0 || chmod(path, mode) < 0) {
    printf("FAIL: writing %s (errno %d)\n", path, errno);
    exit(1);
  }
}

static char base[128];
static char pbuf[8][256];
static int pnext;
/* `base/name`, in one of a few rotating buffers. */
static const char *at(const char *name) {
  char *p = pbuf[pnext++ % 8];
  snprintf(p, 256, "%s/%s", base, name);
  return p;
}

static void must(int ok, const char *what) {
  if (!ok) {
    printf("FAIL: setting up: %s (errno %d)\n", what, errno);
    exit(1);
  }
}

/* A file `name` with `mode`, owned by `uid`:`gid`, holding "data". */
static void file(const char *name, mode_t mode, uid_t uid, gid_t gid) {
  int fd = open(at(name), O_CREAT | O_WRONLY | O_TRUNC, 0600);
  must(fd >= 0 && write(fd, "data", 4) == 4 && close(fd) == 0, name);
  must(chown(at(name), uid, gid) == 0 && chmod(at(name), mode) == 0, name);
}

static void dir(const char *name, mode_t mode, uid_t uid, gid_t gid) {
  must(mkdir(at(name), 0700) == 0, name);
  must(chown(at(name), uid, gid) == 0 && chmod(at(name), mode) == 0, name);
}

/* What `path` exits with, exec'd (by `execveat(dirfd, ...)` when dirfd >= 0)
 * in a child: 42 for the programs here, 100 + errno when the exec fails. */
static int run(int dirfd, const char *path) {
  fflush(stdout);
  pid_t p = fork();
  if (!p) {
    char *argv[] = {(char *)path, 0};
    if (dirfd >= 0)
      syscall(SYS_execveat, dirfd, path, argv, (char *[]){0}, 0);
    else
      execve(path, argv, (char *[]){0});
    _exit(100 + errno);
  }
  int st;
  waitpid(p, &st, 0);
  return WIFEXITED(st) ? WEXITSTATUS(st) : 200 + WTERMSIG(st);
}

static int try_open(const char *path, int flags) {
  int fd = open(path, flags, 0644);
  if (fd >= 0) close(fd);
  return fd < 0 ? -1 : 0;
}

static void setup(void) {
  must(chmod(base, 0755) == 0, "base");
  file("f600", 0600, 0, 0);
  file("f644", 0644, 0, 0);
  file("f666", 0666, 0, 0);
  file("grp640", 0640, 0, SUPP);
  file("own444", 0444, U, G);
  file("own000", 0000, U, G);
  file("own_g", 0044, U, 0); /* the owner's bits apply, not the others' */
  dir("nox", 0754, 0, 0);
  file("nox/inner", 0644, 0, 0);
  dir("nor", 0711, 0, 0);
  file("nor/inner", 0644, 0, 0);
  dir("ro", 0755, 0, 0);
  file("ro/victim", 0666, 0, 0);
  dir("ro/sub", 0755, 0, 0);
  dir("mine", 0755, U, G);
  file("mine/rootfile", 0600, 0, 0);
  dir("mine/rootdir", 0755, 0, 0);
  dir("mine/owndir", 0755, U, G);
  dir("grp", 0770, 0, SUPP);
  dir("sticky", 01777, 0, 0);
  file("sticky/s_root", 0666, 0, 0);
  file("sticky/s_u", 0600, U, G);
  file("sticky/s_other", 0666, OTHER, OTHER);
  dir("sticky_mine", 01777, U, G);
  file("sticky_mine/s_other", 0666, OTHER, OTHER);
  write_elf(at("x755"), 0, 0755);
  write_elf(at("x644"), 0, 0644);
  write_elf(at("x700"), 0, 0700);
  write_elf(at("x001"), 0, 0001);
  write_elf(at("xu700"), 0, 0700);
  must(chown(at("xu700"), U, G) == 0, "xu700");
  write_elf(at("interp644"), 0, 0644);
  write_elf(at("uses_interp644"), at("interp644"), 0755);
  write_elf(at("interp755"), 0, 0755);
  write_elf(at("uses_interp755"), at("interp755"), 0755);
  char script[300];
  snprintf(script, sizeof script, "#!%s\n", at("x644"));
  int fd = open(at("script_x644"), O_CREAT | O_WRONLY | O_TRUNC, 0755);
  must(fd >= 0 && write(fd, script, strlen(script)) > 0 && close(fd) == 0, "script");
}

static void as_root(void) {
  CHECK(run(-1, at("x755")) == 42, "root runs a 0755 program");
  CHECK(run(-1, at("x001")) == 42, "root runs a 0001 program");
  CHECK(run(-1, at("x644")) == 100 + EACCES, "root can't run a file with no execute bit");
  CHECK(run(-1, at("uses_interp644")) == 100 + EACCES, "nor one whose dynamic linker has none");
  CHECK(run(-1, at("uses_interp755")) == 42, "one whose dynamic linker has one runs");
  CHECK(run(-1, at("script_x644")) == 100 + EACCES, "nor a script whose interpreter has none");
  CHECK(FAILS(access(at("x644"), X_OK), EACCES), "root: access(X_OK) of a 0644 file");
  CHECK(access(at("x001"), X_OK) == 0, "root: access(X_OK) of a 0001 file");
  CHECK(access(at("nox"), X_OK | R_OK | W_OK) == 0, "root: access(rwx) of a 0754 directory");
  CHECK(access(at("own000"), R_OK | W_OK) == 0, "root: access(rw) of someone's 0000 file");
  CHECK(try_open(at("own444"), O_WRONLY) == 0, "root writes someone's 0444 file");
  CHECK(try_open(at("own000"), O_RDWR) == 0, "root opens someone's 0000 file read-write");
  CHECK(try_open(at("nox/inner"), O_RDONLY) == 0, "root searches any directory");

  /* setfsuid: the filesystem id is what counts, and leaving 0 drops the
   * filesystem capabilities. */
  fflush(stdout);
  pid_t c = fork();
  if (!c) {
    setfsuid(U);
    CHECK(FAILS(try_open(at("f600"), O_RDONLY), EACCES), "fsuid %d can't read root's 0600 file", U);
    CHECK(try_open(at("own444"), O_RDONLY) == 0, "but reads its own 0444 file");
    setfsuid(0);
    CHECK(try_open(at("f600"), O_RDONLY) == 0, "fsuid 0 again: it can");
    _exit(fails);
  }
  int st;
  waitpid(c, &st, 0);
  fails += WIFEXITED(st) ? WEXITSTATUS(st) : 1;

  /* access() asks as the real ids; AT_EACCESS as the effective ones. */
  fflush(stdout);
  c = fork();
  if (!c) {
    if (setresuid(U, 0, 0) < 0) _exit(1);
    CHECK(FAILS(access(at("f600"), R_OK), EACCES), "real uid %d: access(R_OK) of root's 0600 file", U);
    CHECK(syscall(SYS_faccessat2, AT_FDCWD, at("f600"), R_OK, AT_EACCESS) == 0, "faccessat2(AT_EACCESS) as euid 0");
    CHECK(try_open(at("f600"), O_RDONLY) == 0, "and open, as euid 0");
    CHECK(access(at("own444"), R_OK) == 0, "access(R_OK) of the real uid's own file");
    _exit(fails);
  }
  waitpid(c, &st, 0);
  fails += WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}

static void as_user(void) {
  gid_t groups[] = {SUPP};
  if (setgroups(1, groups) < 0 || setresgid(G, G, G) < 0 || setresuid(U, U, U) < 0) {
    printf("FAIL: dropping to %d (errno %d)\n", U, errno);
    exit(1);
  }
  /* Opening files. */
  CHECK(FAILS(try_open(at("f600"), O_RDONLY), EACCES), "root's 0600 file isn't readable");
  CHECK(try_open(at("f644"), O_RDONLY) == 0, "root's 0644 file is");
  CHECK(FAILS(try_open(at("f644"), O_WRONLY), EACCES), "but not writable");
  CHECK(FAILS(try_open(at("f644"), O_RDWR), EACCES), "nor read-write");
  CHECK(FAILS(try_open(at("f644"), O_RDONLY | O_TRUNC), EACCES), "O_TRUNC asks for write");
  CHECK(try_open(at("f666"), O_RDWR) == 0, "a 0666 file is read-write");
  CHECK(try_open(at("grp640"), O_RDONLY) == 0, "a supplementary group's 0640 file is readable");
  CHECK(FAILS(try_open(at("grp640"), O_WRONLY), EACCES), "not writable");
  CHECK(FAILS(try_open(at("own444"), O_WRONLY), EACCES), "its own 0444 file isn't writable");
  CHECK(try_open(at("own444"), O_RDONLY) == 0, "but readable");
  CHECK(FAILS(try_open(at("own000"), O_RDONLY), EACCES), "its own 0000 file isn't readable");
  CHECK(FAILS(try_open(at("own_g"), O_RDONLY), EACCES), "the owner gets the owner's bits (0044)");
  CHECK(try_open(at("f600"), O_PATH) == 0, "O_PATH needs nothing of the file");
  CHECK(FAILS(try_open(at("own444"), O_CREAT | O_WRONLY), EACCES), "O_CREAT of a file that's there opens it as it is");
  /* access(). */
  CHECK(FAILS(access(at("f600"), R_OK), EACCES), "access(R_OK) of root's 0600 file");
  CHECK(access(at("f600"), F_OK) == 0, "access(F_OK) of it");
  CHECK(access(at("f644"), R_OK) == 0, "access(R_OK) of root's 0644 file");
  CHECK(FAILS(access(at("f644"), W_OK), EACCES), "access(W_OK) of it");
  CHECK(access(at("x755"), X_OK | R_OK) == 0, "access(R_OK|X_OK) of a 0755 file");
  CHECK(FAILS(access(at("x644"), X_OK), EACCES), "access(X_OK) of a 0644 file");
  CHECK(FAILS(access(at("own444"), W_OK), EACCES), "access(W_OK) of its own 0444 file");
  CHECK(syscall(SYS_faccessat2, AT_FDCWD, at("grp640"), R_OK, AT_EACCESS) == 0, "faccessat2(AT_EACCESS, R_OK) by a supplementary group");
  /* Search permission. */
  CHECK(FAILS(try_open(at("nox/inner"), O_RDONLY), EACCES), "no search permission on the directory: no open");
  struct stat st;
  CHECK(FAILS(stat(at("nox/inner"), &st), EACCES), "nor stat");
  CHECK(FAILS(access(at("nox/inner"), F_OK), EACCES), "nor access(F_OK)");
  CHECK(FAILS(stat(at("nox/missing/deeper"), &st), EACCES), "EACCES before ENOENT");
  CHECK(FAILS(chdir(at("nox")), EACCES), "nor chdir to it");
  CHECK(try_open(at("nox"), O_RDONLY | O_DIRECTORY) == 0, "it can be listed (r--)");
  int d = open(at("nox"), O_RDONLY | O_DIRECTORY);
  CHECK(FAILS(openat(d, "inner", O_RDONLY), EACCES), "not searched from a descriptor either");
  close(d);
  CHECK(try_open(at("nor/inner"), O_RDONLY) == 0, "a --x directory can be searched");
  CHECK(FAILS(try_open(at("nor"), O_RDONLY | O_DIRECTORY), EACCES), "but not listed");
  d = open(at("nor"), O_PATH | O_DIRECTORY);
  CHECK(d >= 0 && openat(d, "inner", O_RDONLY) >= 0, "searched from an O_PATH descriptor");
  close(d);
  /* Making and removing names. */
  CHECK(FAILS(try_open(at("ro/new"), O_CREAT | O_WRONLY), EACCES), "no file made in root's 0755 directory");
  CHECK(FAILS(mkdir(at("ro/new"), 0755), EACCES), "no directory");
  CHECK(FAILS(mkfifo(at("ro/new"), 0644), EACCES), "no FIFO");
  CHECK(FAILS(symlink("x", at("ro/new")), EACCES), "no symlink");
  CHECK(FAILS(unlink(at("ro/victim")), EACCES), "no file removed");
  CHECK(FAILS(rmdir(at("ro/sub")), EACCES), "no directory removed");
  CHECK(FAILS(rename(at("ro/victim"), at("mine/victim")), EACCES), "no file renamed away");
  CHECK(FAILS(open(at("ro/victim"), O_CREAT | O_EXCL | O_WRONLY, 0644), EEXIST), "O_EXCL of a file that's there: EEXIST");
  CHECK(FAILS(mkdir(at("ro/sub"), 0755), EEXIST), "mkdir of one: EEXIST");
  CHECK(try_open(at("ro/victim"), O_CREAT | O_RDWR) == 0, "its 0666 file opens with O_CREAT");
  CHECK(FAILS(truncate(at("f644"), 0), EACCES), "truncate wants write permission");
  CHECK(truncate(at("f666"), 0) == 0, "and has it on a 0666 file");
  /* Issue #30: a file made 0444 is open for writing all the same. */
  int fd = open(at("mine/new444"), O_CREAT | O_EXCL | O_WRONLY, 0444);
  CHECK(fd >= 0 && write(fd, "hello", 5) == 5, "a new 0444 file is written through the descriptor that made it");
  close(fd);
  CHECK(FAILS(try_open(at("mine/new444"), O_WRONLY), EACCES), "but not opened for writing again");
  CHECK(unlink(at("mine/rootfile")) == 0, "root's file goes from its own directory");
  CHECK(rename(at("mine/rootdir"), at("mine/rootdir2")) == 0, "root's directory is renamed in it");
  CHECK(FAILS(rename(at("mine/rootdir2"), at("grp/rootdir")), EACCES), "but not moved out (its .. would change)");
  CHECK(rename(at("mine/owndir"), at("grp/owndir")) == 0, "its own directory moves");
  CHECK(try_open(at("grp/new"), O_CREAT | O_WRONLY) == 0, "a file is made in a supplementary group's 0770 directory");
  CHECK(FAILS(link(at("f644"), at("mine/link644")), EPERM), "root's 0644 file isn't hard-linked (protected_hardlinks)");
  CHECK(link(at("f666"), at("mine/link666")) == 0, "a 0666 one is");
  CHECK(link(at("mine/new444"), at("mine/link444")) == 0, "and its own");
  CHECK(FAILS(link(at("f666"), at("ro/link")), EACCES), "but not into root's directory");
  /* A sticky directory. */
  CHECK(FAILS(unlink(at("sticky/s_root")), EPERM), "root's file stays in a sticky directory");
  CHECK(FAILS(unlink(at("sticky/s_other")), EPERM), "another user's too");
  CHECK(FAILS(rename(at("sticky/s_other"), at("sticky/renamed")), EPERM), "nor renamed");
  CHECK(FAILS(rename(at("mine/new444"), at("sticky/s_root")), EPERM), "nor replaced");
  CHECK(unlink(at("sticky/s_u")) == 0, "its own goes");
  CHECK(try_open(at("sticky/made"), O_CREAT | O_WRONLY) == 0 && unlink(at("sticky/made")) == 0, "one made there goes");
  CHECK(unlink(at("sticky_mine/s_other")) == 0, "anything goes from a sticky directory it owns");
  /* Executing. */
  CHECK(run(-1, at("x755")) == 42, "a 0755 program runs");
  CHECK(run(-1, at("x001")) == 42, "a 0001 one too (no read needed)");
  CHECK(run(-1, at("x644")) == 100 + EACCES, "a 0644 file doesn't");
  CHECK(run(-1, at("x700")) == 100 + EACCES, "nor root's 0700 one");
  CHECK(run(-1, at("xu700")) == 42, "its own 0700 one does");
  CHECK(run(-1, at("uses_interp644")) == 100 + EACCES, "a program whose dynamic linker can't be run doesn't");
  CHECK(run(-1, at("script_x644")) == 100 + EACCES, "nor a script whose interpreter can't");
  CHECK(run(-1, at("nox/inner")) == 100 + EACCES, "nor one in a directory it can't search");
  d = open(base, O_PATH | O_DIRECTORY);
  CHECK(run(d, "x755") == 42 && run(d, "x644") == 100 + EACCES, "execveat from a descriptor");
  close(d);
}

static int rm(const char *p, const struct stat *s, int type, struct FTW *f) {
  (void)s, (void)type, (void)f;
  return remove(p);
}

/* The checks in a directory made under `parent`, if one can be. */
static void in(const char *parent) {
  snprintf(base, sizeof base, "%s/dacXXXXXX", parent);
  if (!mkdtemp(base)) {
    printf("not checking in %s: can't make a directory there (errno %d)\n", parent, errno);
    return;
  }
  printf("--- in %s\n", base);
  setup();
  as_root();
  fflush(stdout);
  pid_t c = fork();
  if (!c) {
    as_user();
    _exit(fails);
  }
  int st;
  waitpid(c, &st, 0);
  fails += WIFEXITED(st) ? WEXITSTATUS(st) : 1;
  nftw(base, rm, 16, FTW_DEPTH | FTW_PHYS);
}

int main(void) {
  setvbuf(stdout, 0, _IONBF, 0);
  if (geteuid() != 0) {
    printf("not root: nothing to check (see the comment at the top)\nPASS\n");
    return 0;
  }
  in("/tmp");
  in("");
  if (fails) {
    printf("%d failed\n", fails);
    return 1;
  }
  printf("PASS\n");
  return 0;
}
