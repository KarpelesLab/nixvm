// libdispatch sources that fire while every thread of their process sleeps
// in the kernel, on nixvm's Darwin personality (docs/darwin.md).
//
// Each case runs in a process of its own whose first use of libdispatch is
// the source: there is no workqueue thread yet, the main thread waits on a
// semaphore, and what the source watches happens 300 ms later — in another
// process (a Mach message, a write to a pipe or a file, a signal, an exit)
// or by itself (a timer). The kernel has to start a workqueue thread for
// the event with nobody in the process awake to ask for one. Each case runs
// with the source on a serial queue (a workloop of its own) and on a global
// queue (the workqueue's kqueue). Last, two sources on two serial queues
// fire together with one workqueue thread idle, and each handler waits for
// the other: each has to get a thread of its own. One line per case; built
// with the Mac's own clang and run against the host's macOS root.
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

// How long what a source watches waits before it happens, and how long a
// case waits for its source.
#define LATE_US 300000
#define PATIENCE_S 20

typedef struct {
    mach_msg_header_t h;
    char text[32];
} text_msg_t;

static mach_port_t new_port(void) {
    mach_port_t port = MACH_PORT_NULL;
    mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &port);
    mach_port_insert_right(mach_task_self(), port, port, MACH_MSG_TYPE_MAKE_SEND);
    return port;
}

static kern_return_t send_to(mach_port_t port) {
    text_msg_t m;
    memset(&m, 0, sizeof m);
    m.h.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, 0);
    m.h.msgh_size = sizeof m;
    m.h.msgh_remote_port = port;
    m.h.msgh_id = 300;
    return mach_msg(&m.h, MACH_SEND_MSG, sizeof m, 0, 0, 0, 0);
}

static void *send_to_both(void *arg) {
    mach_port_t *ports = arg;
    usleep(LATE_US);
    send_to(ports[0]);
    send_to(ports[1]);
    return NULL;
}

// Two Mach receive sources on two serial queues get their messages
// together, from a thread that then leaves, while the process has one idle
// workqueue thread. Each handler waits for the other to have run: 0 if
// both did, each on a thread of its own.
static int pair(void) {
    dispatch_semaphore_t warm = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
      dispatch_semaphore_signal(warm);
    });
    dispatch_semaphore_wait(warm, DISPATCH_TIME_FOREVER);
    usleep(50000); // (that thread goes idle)

    static mach_port_t ports[2];
    dispatch_semaphore_t ran[2], over = dispatch_semaphore_create(0);
    __block int met = 0;
    for (int i = 0; i < 2; i++) {
        ports[i] = new_port();
        ran[i] = dispatch_semaphore_create(0);
    }
    for (int i = 0; i < 2; i++) {
        dispatch_semaphore_t mine = ran[i], other = ran[1 - i];
        mach_port_t port = ports[i];
        dispatch_source_t s = dispatch_source_create(DISPATCH_SOURCE_TYPE_MACH_RECV, port, 0,
                                                     dispatch_queue_create("pair", NULL));
        dispatch_source_set_event_handler(s, ^{
          struct {
              text_msg_t m;
              mach_msg_trailer_t t;
          } in;
          if (mach_msg(&in.m.h, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof in, port, 0, 0)) return;
          dispatch_semaphore_signal(mine);
          if (!dispatch_semaphore_wait(
                  other, dispatch_time(DISPATCH_TIME_NOW, PATIENCE_S * (int64_t)NSEC_PER_SEC)))
              __sync_fetch_and_add(&met, 1);
          dispatch_semaphore_signal(over);
        });
        dispatch_resume(s);
    }
    pthread_t sender;
    if (pthread_create(&sender, NULL, send_to_both, ports)) return 15;
    for (int i = 0; i < 2; i++)
        if (dispatch_semaphore_wait(
                over, dispatch_time(DISPATCH_TIME_NOW, 3 * PATIENCE_S * (int64_t)NSEC_PER_SEC)))
            return 1;
    pthread_join(sender, NULL);
    return met == 2 ? 0 : 3;
}

// One case, in a fresh process: 0 if its source fired.
static int one(const char *what, int serial) {
    dispatch_queue_t q = NULL; // made after the fork: the child has no libdispatch state to trip on
    dispatch_source_t s = NULL;
    int fds[2] = {-1, -1};
    mach_port_t port = MACH_PORT_NULL, bootstrap = MACH_PORT_NULL;
    char path[64];
    int file = -1;

    // What the child will act on is made first, and the child with it.
    if (!strcmp(what, "read")) {
        if (pipe(fds)) return 10;
    } else if (!strcmp(what, "machport")) {
        // The child finds the port as its bootstrap port (libSystem's
        // fork() uses the registered ports itself).
        port = new_port();
        task_get_special_port(mach_task_self(), TASK_BOOTSTRAP_PORT, &bootstrap);
        task_set_special_port(mach_task_self(), TASK_BOOTSTRAP_PORT, port);
    } else if (!strcmp(what, "vnode")) {
        snprintf(path, sizeof path, "/tmp/nixvm-cold-%d", getpid());
        file = open(path, O_CREAT | O_RDWR, 0600);
        if (file < 0) return 11;
    } else if (!strcmp(what, "signal")) {
        signal(SIGUSR1, SIG_IGN);
    }
    pid_t child = -1;
    if (strcmp(what, "timer") && strcmp(what, "after")) {
        child = fork();
        if (child < 0) return 12;
        if (child == 0) {
            usleep(LATE_US);
            if (!strcmp(what, "read")) {
                _exit(write(fds[1], "x", 1) != 1);
            } else if (!strcmp(what, "machport")) {
                mach_port_t parent = MACH_PORT_NULL;
                if (task_get_special_port(mach_task_self(), TASK_BOOTSTRAP_PORT, &parent)) _exit(2);
                _exit(send_to(parent) != KERN_SUCCESS);
            } else if (!strcmp(what, "vnode")) {
                int w = open(path, O_WRONLY);
                _exit(w < 0 || write(w, "x", 1) != 1);
            } else if (!strcmp(what, "signal")) {
                _exit(kill(getppid(), SIGUSR1) != 0);
            }
            _exit(0); // "proc": its exit is the event
        }
    }
    if (bootstrap) task_set_special_port(mach_task_self(), TASK_BOOTSTRAP_PORT, bootstrap);

    // Now the process's first use of libdispatch.
    q = serial ? dispatch_queue_create("cold", NULL)
               : dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    dispatch_semaphore_t fired = dispatch_semaphore_create(0);
    dispatch_block_t hit = ^{
      dispatch_semaphore_signal(fired);
    };
    if (!strcmp(what, "after")) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, LATE_US * NSEC_PER_USEC), q, hit);
    } else {
        if (!strcmp(what, "read"))
            s = dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, fds[0], 0, q);
        else if (!strcmp(what, "machport"))
            s = dispatch_source_create(DISPATCH_SOURCE_TYPE_MACH_RECV, port, 0, q);
        else if (!strcmp(what, "vnode"))
            s = dispatch_source_create(DISPATCH_SOURCE_TYPE_VNODE, file, DISPATCH_VNODE_WRITE, q);
        else if (!strcmp(what, "signal"))
            s = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, SIGUSR1, 0, q);
        else if (!strcmp(what, "proc"))
            s = dispatch_source_create(DISPATCH_SOURCE_TYPE_PROC, child, DISPATCH_PROC_EXIT, q);
        else if (!strcmp(what, "timer")) {
            s = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, q);
            dispatch_source_set_timer(s, dispatch_time(DISPATCH_TIME_NOW, LATE_US * NSEC_PER_USEC),
                                      DISPATCH_TIME_FOREVER, 0);
        } else
            return 13;
        if (!s) return 14;
        dispatch_source_set_event_handler(s, hit);
        dispatch_resume(s);
    }
    long late = dispatch_semaphore_wait(
        fired, dispatch_time(DISPATCH_TIME_NOW, PATIENCE_S * (int64_t)NSEC_PER_SEC));
    int st = 0;
    if (child > 0) waitpid(child, &st, 0);
    if (file >= 0) unlink(path);
    if (late) return 1;
    return child > 0 && !(WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 2 : 0;
}

int main(int argc, char **argv) {
    if (argc > 2) return strcmp(argv[1], "pair") ? one(argv[1], !strcmp(argv[2], "serial")) : pair();
    const char *cases[] = {"machport", "proc", "signal", "read", "vnode", "timer", "after"};
    const char *queues[] = {"serial", "global"};
    for (unsigned i = 0; i < sizeof cases / sizeof *cases; i++) {
        for (unsigned j = 0; j < 2; j++) {
            pid_t pid;
            char *cargv[] = {argv[0], (char *)cases[i], (char *)queues[j], NULL};
            int st = -1;
            if (posix_spawn(&pid, argv[0], NULL, NULL, cargv, environ) == 0) waitpid(pid, &st, 0);
            printf("cold %s %s=%d\n", cases[i], queues[j], WIFEXITED(st) ? WEXITSTATUS(st) : -1);
            fflush(stdout);
        }
    }
    {
        pid_t pid;
        char *cargv[] = {argv[0], "pair", "serial", NULL};
        int st = -1;
        if (posix_spawn(&pid, argv[0], NULL, NULL, cargv, environ) == 0) waitpid(pid, &st, 0);
        printf("cold pair serial=%d\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    }
    printf("done\n");
    return 0;
}
