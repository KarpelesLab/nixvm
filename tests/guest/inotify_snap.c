// inotify across a snapshot (tests/snapshot.rs): an instance with events
// not read yet and watches of every kind a snapshot has to find again — a
// directory, a file, a file renamed since, one unlinked while open, one
// whose watched name is gone while another remains, a oneshot one, a
// removed one (its number isn't given out again) — shared with a duplicate
// and an edge-triggered epoll; and a second instance a child waits on in a
// blocking read. Prints "ready" once set up, then sleeps (the snapshot is
// taken then); what it prints after must be the same restored as not.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/inotify.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static uint32_t first_cookie;

// Print every event queued in `fd`.
static void show(const char *what, int fd) {
    char buf[8192];
    ssize_t n;
    printf("%s:", what);
    while ((n = read(fd, buf, sizeof buf)) > 0) {
        for (char *p = buf; p < buf + n;) {
            struct inotify_event *e = (struct inotify_event *)p;
            if (e->cookie && !first_cookie)
                first_cookie = e->cookie;
            printf(" %d/%x", e->wd, e->mask);
            if (e->cookie)
                printf("/c%u", e->cookie - first_cookie + 1);
            if (e->len)
                printf("/%s", e->name);
            p += sizeof *e + e->len;
        }
    }
    printf(" (%s)\n", errno == EAGAIN ? "empty" : "error");
}

static void put(const char *path, const char *text, int flags) {
    int fd = open(path, O_WRONLY | O_CREAT | flags, 0644);
    write(fd, text, strlen(text));
    close(fd);
}

int main(void) {
    mkdir("/tmp/in", 0755);
    mkdir("/tmp/in/d", 0755);
    chdir("/tmp/in");
    put("d/f", "f", 0);
    put("d/gone", "g", 0);
    put("d/r", "r", 0);
    put("d/u", "u", 0);
    put("d/h", "h", 0);
    link("d/h", "d/h2");
    put("d/o", "o", 0);

    // A reader asleep on an instance of its own.
    int b = inotify_init1(0);
    inotify_add_watch(b, "/tmp/in", IN_CREATE);
    pid_t child = fork();
    if (child == 0) {
        char buf[256];
        ssize_t n = read(b, buf, sizeof buf);
        struct inotify_event *e = (struct inotify_event *)buf;
        _exit(n > 0 && e->mask == IN_CREATE && !strcmp(e->name, "wake") ? 5 : 1);
    }

    int a = inotify_init1(IN_NONBLOCK);
    int wdir = inotify_add_watch(a, "d", IN_ALL_EVENTS);
    int wf = inotify_add_watch(a, "d/f", IN_MODIFY | IN_ATTRIB | IN_CLOSE | IN_DELETE_SELF);
    int wgone = inotify_add_watch(a, "d/gone", IN_MODIFY);
    inotify_rm_watch(a, wgone);
    int wr = inotify_add_watch(a, "d/r", IN_MODIFY | IN_MOVE_SELF);
    rename("d/r", "d/r2");
    int wu = inotify_add_watch(a, "d/u", IN_MODIFY | IN_CLOSE_WRITE | IN_DELETE_SELF);
    int fu = open("d/u", O_WRONLY | O_APPEND);
    unlink("d/u");
    int wh = inotify_add_watch(a, "d/h2", IN_MODIFY | IN_ATTRIB);
    unlink("d/h2");
    int wo = inotify_add_watch(a, "d/o", IN_MODIFY | IN_ONESHOT);
    printf("watches %d %d %d %d %d %d %d\n", wdir, wf, wgone, wr, wu, wh, wo);

    int copy = dup(a);
    int ep = epoll_create1(0);
    struct epoll_event want = {.events = EPOLLIN | EPOLLET}, got;
    epoll_ctl(ep, EPOLL_CTL_ADD, a, &want);
    int edge = epoll_wait(ep, &got, 1, 0);

    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 150 * 1000 * 1000};
    nanosleep(&req, 0);

    // What was queued is still there, and the edge isn't reported again.
    int avail = -1;
    ioctl(copy, FIONREAD, &avail);
    printf("queued %d bytes, edge %d then %d\n", avail, edge, epoll_wait(ep, &got, 1, 0));
    show("before", copy);

    // Every watch still hears of its file, and the edge of a new event.
    put("d/f", "+", O_APPEND);
    int again = epoll_wait(ep, &got, 1, 0);
    printf("edge again %d then %d\n", again, epoll_wait(ep, &got, 1, 0));
    show("file", a);
    put("d/r2", "+", O_APPEND);
    show("renamed", a);
    write(fu, "+", 1);
    close(fu);
    show("unlinked", a);
    put("d/h", "+", O_APPEND);
    show("other name", a);
    put("d/o", "+", O_APPEND);
    put("d/o", "+", O_APPEND);
    show("oneshot", a);

    // Watch descriptors carry on from where they were.
    put("d/new", "n", 0);
    int wnew = inotify_add_watch(a, "d/new", IN_DELETE_SELF);
    int same = inotify_add_watch(a, "d/f", IN_DELETE_SELF | IN_MASK_ADD);
    int moved = inotify_add_watch(a, "d/r2", IN_MODIFY | IN_MASK_ADD);
    rename("d/new", "d/f");
    show("replaced", a);
    printf("numbers %d %d %d, gone %d\n", wnew, same, moved, inotify_rm_watch(a, wu));

    // The watches listed in fdinfo.
    char path[64], line[512];
    snprintf(path, sizeof path, "/proc/self/fdinfo/%d", a);
    FILE *info = fopen(path, "r");
    int lines = 0;
    while (info && fgets(line, sizeof line, info))
        lines += !strncmp(line, "inotify wd:", 11);
    printf("fdinfo %d\n", lines);

    // The sleeping reader wakes for its event.
    put("wake", "", 0);
    int status = 0;
    waitpid(child, &status, 0);
    printf("child %d\n", WEXITSTATUS(status));
    return 7;
}
