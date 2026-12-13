// Changes to files, directories and processes through kevent. Run inside
// nixvm against a Mac's root (the writes stay in the guest overlay).
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/event.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int watch(int q, int ident, int filter, unsigned flags) {
    struct kevent k;
    EV_SET(&k, ident, filter, EV_ADD | EV_CLEAR, flags, 0, NULL);
    return kevent(q, &k, 1, NULL, 0, NULL);
}

static unsigned events(int q, int ident, int filter, int wait) {
    struct kevent k;
    struct timespec ts = {wait, 0};
    int n = kevent(q, NULL, 0, &k, 1, &ts);
    if (n == 0) return 0;
    if (n != 1 || k.ident != ident || k.filter != filter || (k.flags & EV_ERROR)) {
        fprintf(stderr, "unexpected kevent result %d on %d\n", n, ident);
        exit(2);
    }
    return k.fflags;
}

int main(int argc, char **argv) {
    if (argc > 1) return 7;
    int q = kqueue(), dq = kqueue();
    char dir[] = "/private/tmp/nixvm-events-XXXXXX";
    if (!mkdtemp(dir) || chdir(dir) < 0) return 3;
    int d = open(".", O_RDONLY);
    if (watch(dq, d, EVFILT_VNODE, NOTE_WRITE | NOTE_LINK)) return 4;
    int fd = open("file", O_CREAT | O_RDWR | O_EXCL, 0600);
    int created = (events(dq, d, EVFILT_VNODE, 0) & NOTE_WRITE) != 0;
    if (watch(q, fd, EVFILT_VNODE, NOTE_WRITE | NOTE_EXTEND | NOTE_ATTRIB |
                                  NOTE_RENAME | NOTE_LINK | NOTE_DELETE)) return 5;
    // A failed operation and a zero-byte write leave the watch quiet.
    int failed = open("file", O_CREAT | O_TRUNC | O_RDWR | O_EXCL, 0600);
    write(fd, "", 0);
    int quiet = failed < 0 && events(q, fd, EVFILT_VNODE, 0) == 0;
    write(fd, "abc", 3);
    fchmod(fd, 0644);
    unsigned flags = events(q, fd, EVFILT_VNODE, 0);
    unsigned want = NOTE_WRITE | NOTE_EXTEND | NOTE_ATTRIB;
    int clear = events(q, fd, EVFILT_VNODE, 0) == 0;
    pwrite(fd, "z", 1, 0);
    unsigned overwrite = events(q, fd, EVFILT_VNODE, 0);
    link("file", "alias");
    int linked = (events(q, fd, EVFILT_VNODE, 0) & NOTE_LINK) != 0;
    unlink("alias");
    events(q, fd, EVFILT_VNODE, 0);
    rename("file", "moved");
    int renamed = (events(q, fd, EVFILT_VNODE, 0) & NOTE_RENAME) != 0;
    printf("vnode create=%d quiet=%d combined=%d clear=%d overwrite=%d link=%d rename=%d\n",
           created, quiet, (flags & want) == want, clear,
           (overwrite & (NOTE_WRITE | NOTE_EXTEND)) == NOTE_WRITE, linked, renamed);

    // Keep the child behind a pipe until its exec watch is installed.
    int gate[2];
    if (pipe(gate) || watch(q, getpid(), EVFILT_PROC, NOTE_FORK)) return 6;
    pid_t child = fork();
    if (child < 0) return 7;
    if (child == 0) {
        char go;
        close(gate[1]);
        if (read(gate[0], &go, 1) != 1 || ftruncate(fd, 20) != 0) _exit(10);
        execl(argv[0], argv[0], "exec", NULL);
        _exit(11);
    }
    int forked = (events(q, getpid(), EVFILT_PROC, 2) & NOTE_FORK) != 0;
    if (watch(q, child, EVFILT_PROC, NOTE_EXEC | NOTE_EXIT)) return 8;
    write(gate[1], "!", 1);
    int execed = 0, exited = 0, extended = 0;
    for (int i = 0; i < 3 && !(extended && exited); i++) {
        struct kevent k;
        struct timespec ts = {2, 0};
        if (kevent(q, NULL, 0, &k, 1, &ts) != 1) break;
        if (k.ident == child && k.filter == EVFILT_PROC) {
            execed |= (k.fflags & NOTE_EXEC) != 0;
            exited |= (k.fflags & NOTE_EXIT) != 0 && (k.flags & EV_EOF) != 0;
        } else if (k.ident == fd && k.filter == EVFILT_VNODE) {
            extended |= (k.fflags & NOTE_EXTEND) != 0;
        }
    }
    int st;
    waitpid(child, &st, 0);
    printf("proc fork=%d exec=%d exit=%d code=%d child_write=%d\n",
           forked, execed, exited, WEXITSTATUS(st), extended);
    events(dq, d, EVFILT_VNODE, 0);
    unlink("moved");
    int deleted = (events(q, fd, EVFILT_VNODE, 0) & NOTE_DELETE) != 0;
    int removed = (events(dq, d, EVFILT_VNODE, 0) & NOTE_WRITE) != 0;
    // Closing the watched descriptor removes its knote even though a
    // duplicate still refers to the same file.
    int keep = dup(fd);
    close(fd);
    write(keep, "x", 1);
    printf("vnode deleted=%d directory=%d closed=%d\n", deleted, removed,
           events(q, fd, EVFILT_VNODE, 0) == 0);
    close(keep);
    close(d);
    close(dq);
    close(q);
    // libdispatch uses the workqueue kqueue for a vnode source.
    fd = open("dispatch", O_CREAT | O_RDWR | O_EXCL, 0600);
    dispatch_semaphore_t ready = dispatch_semaphore_create(0);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    dispatch_queue_t queue = dispatch_queue_create("changes", NULL);
    dispatch_source_t source =
        dispatch_source_create(DISPATCH_SOURCE_TYPE_VNODE, fd, DISPATCH_VNODE_WRITE, queue);
    dispatch_source_set_registration_handler(source, ^{ dispatch_semaphore_signal(ready); });
    dispatch_source_set_event_handler(source, ^{
      if (dispatch_source_get_data(source) & DISPATCH_VNODE_WRITE) dispatch_semaphore_signal(done);
    });
    dispatch_resume(source);
    long start = dispatch_semaphore_wait(ready, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC));
    write(fd, "x", 1);
    long end = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC));
    printf("dispatch vnode=%d\n", start == 0 && end == 0);
    dispatch_source_cancel(source);
    close(fd);
    unlink("dispatch");
    chdir("/");
    rmdir(dir);
    return 0;
}
