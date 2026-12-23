// Calls that take a range of the address space, given a large reservation
// with little in it and ranges with holes: what each does to the pages that
// are there, and what it answers.
//
//  - mprotect over a range with a hole changes the pages before the hole and
//    answers ENOMEM;
//  - mincore answers for the pages before a hole and fails with ENOMEM, a
//    vector that isn't there is EFAULT, and only the pages touched are
//    resident;
//  - MADV_DONTNEED over a reservation zeroes what was touched; over a range
//    with a hole it zeroes what is mapped either side and answers ENOMEM;
//  - MADV_WIPEONFORK and MADV_DONTFORK over a reservation: a fork child
//    reads zeros, or has no mapping there, and the parent keeps its pages;
//  - mremap moves a reservation with its pages, and MREMAP_DONTUNMAP leaves
//    the old range mapped and empty;
//  - mlock and munlock refuse a range with a hole (ENOMEM);
//  - a shared file mapping of several megabytes is written back by msync
//    and by munmap, whatever part of it changed.
//
// Prints PASS, or what failed.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef MADV_WIPEONFORK
#define MADV_WIPEONFORK 18
#endif
#ifndef MREMAP_DONTUNMAP
#define MREMAP_DONTUNMAP 4
#endif

#define CHECK(c)                                                               \
  do {                                                                         \
    if (!(c)) {                                                                \
      printf("FAIL %s:%d: %s (errno %d)\n", __FILE__, __LINE__, #c, errno);    \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define PAGE 4096UL
#define GIB (1UL << 30)

// Whether a child that reads `at` is killed by SIGSEGV; else what it read.
static int child_reads(volatile unsigned char *at) {
  pid_t pid = fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    signal(SIGSEGV, SIG_DFL);
    _exit(*at & 0x7f);
  }
  int st;
  CHECK(waitpid(pid, &st, 0) == pid);
  if (WIFSIGNALED(st))
    return WTERMSIG(st) == SIGSEGV ? -1 : -2;
  return WEXITSTATUS(st);
}

int main(void) {
  // A reservation: 16 GiB on a 64-bit machine, 256 MiB on a 32-bit one
  // (three of them are mapped at once below, in 3 GiB of address space at
  // the most).
  size_t len = sizeof(void *) == 8 ? 16 * GIB : GIB / 4;
  unsigned char *r = mmap(NULL, len + PAGE, PROT_NONE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  CHECK(r != MAP_FAILED);
  // (Nothing is mapped right after it.)
  CHECK(munmap(r + len, PAGE) == 0);
  // (Whole pages only: a huge page would make its neighbours resident.)
  madvise(r, len, MADV_NOHUGEPAGE);
  CHECK(mprotect(r, len, PROT_READ | PROT_WRITE) == 0);
  size_t at[3] = {0, len / 2 + 5 * PAGE, len - PAGE};
  for (int i = 0; i < 3; i++)
    r[at[i]] = 0x11 * (i + 1);

  // mincore: the touched pages, and no other.
  unsigned char *vec = malloc(3 * 4096);
  CHECK(vec);
  memset(vec, 0xff, 3 * 4096);
  CHECK(mincore(r + len / 2, 8 * PAGE, vec) == 0);
  for (int i = 0; i < 8; i++)
    CHECK((vec[i] & 1) == (i == 5));
  CHECK(vec[8] == 0xff);
  // A vector that isn't there; an address off a page; a range off the end.
  CHECK(mincore(r, len, (unsigned char *)8) == -1 && errno == EFAULT);
  CHECK(mincore(r + 1, PAGE, vec) == -1 && errno == EINVAL);
  CHECK(mincore(r + len - PAGE, 2 * PAGE, vec) == -1 && errno == ENOMEM);

  // A hole 8201 pages in: the pages before it are answered.
  size_t span = 3 * 4096 * PAGE;
  unsigned char *h = mmap(NULL, span, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  CHECK(h != MAP_FAILED);
  madvise(h, span, MADV_NOHUGEPAGE);
  h[0] = 1;
  h[4096 * PAGE] = 1;
  CHECK(munmap(h + (2 * 4096 + 9) * PAGE, PAGE) == 0);
  memset(vec, 0xff, 3 * 4096);
  CHECK(mincore(h, span, vec) == -1 && errno == ENOMEM);
  CHECK(vec[0] == 1 && vec[1] == 0 && vec[4096] == 1 && vec[4097] == 0);
  CHECK(vec[2 * 4096] == 0 && vec[2 * 4096 + 8] == 0);
  CHECK(vec[2 * 4096 + 9] == 0xff && vec[3 * 4096 - 1] == 0xff);

  // madvise gives its advice to what is mapped either side of the hole,
  // and answers ENOMEM for the hole.
  h[span - PAGE] = 7;
  CHECK(madvise(h, span, MADV_DONTNEED) == -1 && errno == ENOMEM);
  CHECK(h[0] == 0 && h[4096 * PAGE] == 0 && h[span - PAGE] == 0);
  h[0] = 1;
  h[4096 * PAGE] = 1;
  CHECK(mlock(h + 2 * 4096 * PAGE, 16 * PAGE) == -1 && errno == ENOMEM);
  CHECK(munlock(h + 2 * 4096 * PAGE, 16 * PAGE) == -1 && errno == ENOMEM);
  // mprotect changes what comes before it: read-only, then writable again.
  CHECK(mprotect(h, span, PROT_NONE) == -1 && errno == ENOMEM);
  CHECK(child_reads(h) == -1);
  CHECK(child_reads(h + span - PAGE) == 0);
  CHECK(mprotect(h, span, PROT_READ | PROT_WRITE) == -1 && errno == ENOMEM);
  CHECK(h[0] == 1 && h[4096 * PAGE] == 1);
  h[0] = 2;
  CHECK(munmap(h, span) == 0);

  // MADV_DONTNEED over all of the reservation: zeros where it was touched.
  CHECK(madvise(r, len, MADV_DONTNEED) == 0);
  for (int i = 0; i < 3; i++) {
    CHECK(r[at[i]] == 0);
    r[at[i]] = 0x11 * (i + 1);
  }

  // Fork policies over all of it, and over a part.
  CHECK(child_reads(r + at[1]) == 0x22);
  CHECK(madvise(r, len, MADV_WIPEONFORK) == 0);
  CHECK(child_reads(r + at[1]) == 0);
  CHECK(child_reads(r + at[2]) == 0);
  CHECK(madvise(r, len / 4, MADV_DONTFORK) == 0);
  CHECK(child_reads(r + at[0]) == -1);
  CHECK(child_reads(r + len / 4 - PAGE) == -1);
  CHECK(child_reads(r + len / 4) == 0);
  CHECK(madvise(r, len / 4, MADV_DOFORK) == 0);
  CHECK(madvise(r, len, MADV_KEEPONFORK) == 0);
  CHECK(child_reads(r + at[0]) == 0x11);
  CHECK(child_reads(r + at[2]) == 0x33);
  // (The parent's pages were never anything else.)
  for (int i = 0; i < 3; i++)
    CHECK(r[at[i]] == 0x11 * (i + 1));

  // mremap: the pages move with the range; DONTUNMAP leaves it, empty.
  unsigned char *to = mmap(NULL, len, PROT_NONE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  CHECK(to != MAP_FAILED);
  unsigned char *m =
      mremap(r, len, len, MREMAP_MAYMOVE | MREMAP_FIXED, to);
  CHECK(m == to);
  for (int i = 0; i < 3; i++)
    CHECK(m[at[i]] == 0x11 * (i + 1));
  CHECK(child_reads(r + at[1]) == -1);
  unsigned char *back = mremap(m, len, len, MREMAP_MAYMOVE | MREMAP_DONTUNMAP);
  if (back == MAP_FAILED && errno == EINVAL) {
    // (Before Linux 5.7.)
    back = m;
  } else {
    CHECK(back != MAP_FAILED && back != m);
    for (int i = 0; i < 3; i++)
      CHECK(back[at[i]] == 0x11 * (i + 1) && m[at[i]] == 0);
    CHECK(munmap(m, len) == 0);
  }
  CHECK(munmap(back, len) == 0);
  CHECK(child_reads(back + at[1]) == -1);

  // A shared file mapping, written back whole.
  char path[] = "/tmp/ranges-XXXXXX";
  int fd = mkstemp(path);
  CHECK(fd >= 0);
  size_t flen = 3 * (1UL << 20) + 12345;
  CHECK(ftruncate(fd, flen) == 0);
  unsigned char *f = mmap(NULL, flen, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  CHECK(f != MAP_FAILED);
  for (size_t i = 0; i < flen; i += 251)
    f[i] = (unsigned char)(i / 251 + 1);
  size_t edges[] = {0, (1UL << 20) - 1, 1UL << 20, 2 * (1UL << 20) + 7, flen - 1};
  for (int i = 0; i < 5; i++)
    f[edges[i]] = 0xa0 + i;
  CHECK(msync(f, flen, MS_SYNC) == 0);
  unsigned char *copy = malloc(flen);
  CHECK(copy && pread(fd, copy, flen, 0) == (ssize_t)flen);
  CHECK(memcmp(copy, f, flen) == 0);
  for (int i = 0; i < 5; i++)
    f[edges[i]] = 0xb0 + i;
  memcpy(copy, f, flen);
  CHECK(munmap(f, flen) == 0);
  unsigned char *again = malloc(flen);
  CHECK(again && pread(fd, again, flen, 0) == (ssize_t)flen);
  CHECK(memcmp(copy, again, flen) == 0);
  CHECK(again[edges[3]] == 0xb3);
  close(fd);
  unlink(path);

  printf("PASS\n");
  return 0;
}
