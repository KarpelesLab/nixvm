/* An epoll instance inside another: the inner one is readable (to poll,
 * select and the outer epoll) while its ready list isn't empty, a wakeup
 * of the inner one wakes a waiter on the outer one, and EPOLL_CTL_ADD
 * refuses loops (ELOOP), an epoll in itself (EINVAL) and chains longer
 * than Linux's EP_MAX_NESTS. */
#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/select.h>
#include <time.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d, errno %d)\n", #c, __LINE__, errno); exit(1); } } while (0)

static int add(int ep, int fd, unsigned events) {
  struct epoll_event ev = {.events = events, .data.fd = fd};
  return epoll_ctl(ep, EPOLL_CTL_ADD, fd, &ev);
}

static int pfd[2];

static void *late_writer(void *arg) {
  (void)arg;
  struct timespec ts = {0, 100 * 1000 * 1000};
  nanosleep(&ts, NULL);
  CHECK(write(pfd[1], "w", 1) == 1);
  return NULL;
}

static int readable(int fd) {
  struct pollfd p = {.fd = fd, .events = POLLIN | POLLOUT};
  CHECK(poll(&p, 1, 0) >= 0);
  return p.revents;
}

int main(void) {
  CHECK(pipe(pfd) == 0);
  int inner = epoll_create1(0), outer = epoll_create1(0);
  CHECK(inner >= 0 && outer >= 0);
  CHECK(add(inner, pfd[0], EPOLLIN) == 0);
  CHECK(add(outer, inner, EPOLLIN | EPOLLOUT) == 0);
  struct epoll_event out[4];

  /* Nothing ready inside: nothing outside, and the inner fd isn't readable. */
  CHECK(epoll_wait(outer, out, 4, 0) == 0);
  CHECK(readable(inner) == 0);
  printf("an idle inner epoll is not ready\n");

  /* Data in the pipe: the inner epoll is readable, never writable. */
  CHECK(write(pfd[1], "x", 1) == 1);
  CHECK(epoll_wait(outer, out, 4, 0) == 1);
  CHECK(out[0].data.fd == inner && out[0].events == EPOLLIN);
  CHECK(readable(inner) == POLLIN);
  fd_set rs;
  FD_ZERO(&rs);
  FD_SET(inner, &rs);
  struct timeval tv = {0, 0};
  CHECK(select(inner + 1, &rs, NULL, NULL, &tv) == 1 && FD_ISSET(inner, &rs));
  /* Level-triggered: still there until the pipe is drained. */
  CHECK(epoll_wait(outer, out, 4, 0) == 1);
  CHECK(epoll_wait(inner, out, 4, 0) == 1 && out[0].data.fd == pfd[0]);
  char c;
  CHECK(read(pfd[0], &c, 1) == 1);
  CHECK(epoll_wait(outer, out, 4, 0) == 0);
  CHECK(readable(inner) == 0);
  printf("a ready inner epoll is readable, until drained\n");

  /* A waiter on the outer epoll wakes when the inner one gets an event. */
  pthread_t t;
  CHECK(pthread_create(&t, NULL, late_writer, NULL) == 0);
  CHECK(epoll_wait(outer, out, 4, 5000) == 1 && out[0].data.fd == inner);
  CHECK(pthread_join(t, NULL) == 0);
  CHECK(read(pfd[0], &c, 1) == 1);
  /* And a poll on the inner fd itself. */
  CHECK(pthread_create(&t, NULL, late_writer, NULL) == 0);
  struct pollfd p = {.fd = inner, .events = POLLIN};
  CHECK(poll(&p, 1, 5000) == 1 && p.revents == POLLIN);
  CHECK(pthread_join(t, NULL) == 0);
  CHECK(read(pfd[0], &c, 1) == 1);
  printf("an event inside wakes a waiter outside\n");

  /* An inner watch that is edge-triggered and already reported leaves the
   * inner epoll with nothing to report: not readable. */
  int ev = eventfd(0, 0), et = epoll_create1(0);
  CHECK(add(et, ev, EPOLLIN | EPOLLET) == 0);
  CHECK(eventfd_write(ev, 1) == 0);
  CHECK(readable(et) == POLLIN);
  CHECK(epoll_wait(et, out, 4, 0) == 1);
  CHECK(readable(et) == 0);
  CHECK(eventfd_write(ev, 1) == 0);
  CHECK(readable(et) == POLLIN);
  /* EPOLLONESHOT: disarmed once reported, readable again once re-armed. */
  int os = epoll_create1(0);
  CHECK(add(os, ev, EPOLLIN | EPOLLONESHOT) == 0);
  CHECK(readable(os) == POLLIN);
  CHECK(epoll_wait(os, out, 4, 0) == 1);
  CHECK(readable(os) == 0);
  struct epoll_event mod = {.events = EPOLLIN | EPOLLONESHOT, .data.fd = ev};
  CHECK(epoll_ctl(os, EPOLL_CTL_MOD, ev, &mod) == 0);
  CHECK(readable(os) == POLLIN);
  printf("edge-triggered and one-shot watches inside count as Linux counts them\n");

  /* No epoll in itself, no loops. */
  CHECK(add(inner, inner, EPOLLIN) == -1 && errno == EINVAL);
  CHECK(add(inner, outer, EPOLLIN) == -1 && errno == ELOOP);
  int third = epoll_create1(0);
  CHECK(add(third, outer, EPOLLIN) == 0);
  CHECK(add(inner, third, EPOLLIN) == -1 && errno == ELOOP);
  printf("loops are refused\n");

  /* Chains: at most 4 links (5 instances), whichever end grows. */
  int e[7];
  for (int i = 0; i < 7; i++)
    CHECK((e[i] = epoll_create1(0)) >= 0);
  for (int i = 0; i < 4; i++)
    CHECK(add(e[i], e[i + 1], EPOLLIN) == 0);
  CHECK(add(e[4], e[5], EPOLLIN) == -1 && errno == ELOOP);  /* at the bottom */
  CHECK(add(e[5], e[0], EPOLLIN) == -1 && errno == ELOOP);  /* at the top */
  CHECK(add(e[5], e[6], EPOLLIN) == 0);
  CHECK(add(e[4], e[6], EPOLLIN) == -1 && errno == ELOOP);  /* a sibling too deep */
  CHECK(add(e[3], e[6], EPOLLIN) == 0);                     /* one level up: fits */
  /* Readiness goes up the whole chain. */
  CHECK(add(e[4], pfd[0], EPOLLIN) == 0);
  CHECK(readable(e[0]) == 0);
  CHECK(write(pfd[1], "y", 1) == 1);
  CHECK(epoll_wait(e[0], out, 4, 0) == 1 && out[0].data.fd == e[1]);
  CHECK(read(pfd[0], &c, 1) == 1);
  CHECK(readable(e[0]) == 0);
  printf("nesting is limited to Linux's depth, and readiness climbs it\n");

  printf("PASS\n");
  return 0;
}
