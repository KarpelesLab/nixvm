// Mach messages between processes on nixvm's Darwin personality
// (docs/darwin.md, round 5): rights handed to a child through registered
// ports (posix_spawn) and the bootstrap port (fork), messages both ways,
// port notifications (dead name, no senders, port destroyed, send-once,
// port deleted), task_for_pid, right counts, and libdispatch's
// MACH_RECV/MACH_SEND sources. One line per check; built with the Mac's own
// clang and run against the host's macOS root.
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach/notify.h>
#include <pthread.h>
#include <servers/bootstrap.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

// A message carrying one port right and a little text.
typedef struct {
    mach_msg_header_t h;
    mach_msg_body_t body;
    mach_msg_port_descriptor_t port;
    char text[32];
} port_msg_t;

// A message of text only.
typedef struct {
    mach_msg_header_t h;
    char text[32];
} text_msg_t;

// Room for any of them, and the largest trailer.
typedef union {
    mach_msg_header_t h;
    port_msg_t p;
    text_msg_t t;
    mach_dead_name_notification_t dead;
    mach_no_senders_notification_t nosenders;
    mach_port_destroyed_notification_t destroyed;
    char room[1024];
} rcv_t;

// A small message to `to` (a send right made of it, or copied), giving up
// after `timeout` milliseconds if `options` say MACH_SEND_TIMEOUT.
static kern_return_t send_small(mach_port_t to, int type, mach_msg_option_t options,
                                mach_msg_timeout_t timeout) {
    struct {
        mach_msg_header_t h;
        int v;
    } m = {{0}, 7};
    m.h.msgh_bits = MACH_MSGH_BITS(type, 0);
    m.h.msgh_size = sizeof m;
    m.h.msgh_remote_port = to;
    m.h.msgh_id = 500;
    return mach_msg(&m.h, MACH_SEND_MSG | options, sizeof m, 0, MACH_PORT_NULL, timeout,
                    MACH_PORT_NULL);
}
// Take a message from `from` if one is there: its id, or 0.
static int take_small(mach_port_t from) {
    struct {
        mach_msg_header_t h;
        char rest[128];
    } m;
    return mach_msg(&m.h, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof m, from, 0, MACH_PORT_NULL)
               ? 0
               : m.h.msgh_id;
}
// A sender with no timeout: it waits for room in the queue.
static mach_port_t full_port;
static volatile int waiter_sent = -1;
static void *waiting_sender(void *arg) {
    (void)arg;
    waiter_sent = send_small(full_port, MACH_MSG_TYPE_COPY_SEND, 0, 0);
    return NULL;
}

static mach_port_t new_port(void) {
    mach_port_t p = MACH_PORT_NULL;
    mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &p);
    return p;
}

// Send `right` (with `disp`) and `text` to `dest`.
static kern_return_t send_port(mach_port_t dest, mach_port_t right, int disp, const char *text) {
    port_msg_t m;
    memset(&m, 0, sizeof m);
    m.h.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, 0) | MACH_MSGH_BITS_COMPLEX;
    m.h.msgh_size = sizeof m;
    m.h.msgh_remote_port = dest;
    m.h.msgh_id = 100;
    m.body.msgh_descriptor_count = 1;
    m.port.name = right;
    m.port.disposition = disp;
    m.port.type = MACH_MSG_PORT_DESCRIPTOR;
    strlcpy(m.text, text, sizeof m.text);
    return mach_msg(&m.h, MACH_SEND_MSG, sizeof m, 0, MACH_PORT_NULL, 0, MACH_PORT_NULL);
}

// Send `text` to `dest` (with `dest_disp`), a send-once reply right to
// `reply` if it's given.
static kern_return_t send_text(mach_port_t dest, int dest_disp, mach_port_t reply,
                               const char *text) {
    text_msg_t m;
    memset(&m, 0, sizeof m);
    m.h.msgh_bits = MACH_MSGH_BITS(dest_disp, reply ? MACH_MSG_TYPE_MAKE_SEND_ONCE : 0);
    m.h.msgh_size = sizeof m;
    m.h.msgh_remote_port = dest;
    m.h.msgh_local_port = reply;
    m.h.msgh_id = 200;
    strlcpy(m.text, text, sizeof m.text);
    return mach_msg(&m.h, MACH_SEND_MSG, sizeof m, 0, MACH_PORT_NULL, 0, MACH_PORT_NULL);
}

// Receive on `port` within `ms` milliseconds.
static kern_return_t recv(mach_port_t port, rcv_t *r, int ms) {
    memset(r, 0, sizeof *r);
    return mach_msg(&r->h, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof *r, port, ms,
                    MACH_PORT_NULL);
}

// A child: its own port to `parent` (with "hello", after `wait_ms`), then
// answers each message: a "ping" with "pong" on its reply right, "take" by
// keeping the right it carries, "bye" by leaving.
static int child(mach_port_t parent, int wait_ms) {
    mach_port_t mine = new_port();
    if (wait_ms) usleep(wait_ms * 1000);
    if (send_port(parent, mine, MACH_MSG_TYPE_MAKE_SEND, "hello") != KERN_SUCCESS) return 20;
    for (;;) {
        rcv_t r;
        if (recv(mine, &r, 20000) != KERN_SUCCESS) return 21;
        const char *text = (r.h.msgh_bits & MACH_MSGH_BITS_COMPLEX) ? r.p.text : r.t.text;
        if (strcmp(text, "ping") == 0)
            send_text(r.h.msgh_remote_port, MACH_MSG_TYPE_MOVE_SEND_ONCE, MACH_PORT_NULL, "pong");
        else if (strcmp(text, "bye") == 0)
            return 0;
    }
}

// Ask for `msgid` about `name`, sent to `notify` (a send-once right made).
static kern_return_t request(mach_port_t name, mach_msg_id_t msgid, mach_port_mscount_t sync,
                             mach_port_t notify) {
    mach_port_t previous = MACH_PORT_NULL;
    return mach_port_request_notification(mach_task_self(), name, msgid, sync, notify,
                                          MACH_MSG_TYPE_MAKE_SEND_ONCE, &previous);
}

int main(int argc, char **argv) {
    mach_port_t task = mach_task_self();
    if (argc > 1 && (strcmp(argv[1], "registered") == 0 || strcmp(argv[1], "late") == 0)) {
        // Spawned: the parent's port is the first registered one. A "late"
        // child sends its first message long after its parent went to wait
        // for it.
        mach_port_array_t ports = NULL;
        mach_msg_type_number_t n = 0;
        if (mach_ports_lookup(task, &ports, &n) != KERN_SUCCESS || n < 1 || !ports[0]) return 10;
        return child(ports[0], argv[1][0] == 'l' ? 300 : 0);
    }

    // The VM's bootstrap server. The child looks up a service by name
    // without a registered port or a custom bootstrap port.
    name_t service = "local.nixvm.test";
    mach_port_t server = new_port(), found = MACH_PORT_NULL;
    mach_port_insert_right(task, server, server, MACH_MSG_TYPE_MAKE_SEND);
    int missing = bootstrap_look_up(bootstrap_port, service, &found) == BOOTSTRAP_UNKNOWN_SERVICE;
    kern_return_t registered = bootstrap_register(bootstrap_port, service, server);
    pid_t client = fork();
    if (client == 0) {
        if (bootstrap_look_up(bootstrap_port, service, &found)) _exit(30);
        _exit(send_text(found, MACH_MSG_TYPE_COPY_SEND, MACH_PORT_NULL, "service") != KERN_SUCCESS);
    }
    if (client < 0) return 31;
    rcv_t in;
    int reached = recv(server, &in, 20000) == KERN_SUCCESS && !strcmp(in.t.text, "service");
    int status_client = -1;
    waitpid(client, &status_client, 0);
    mach_port_destroy(task, server);
    int gone = bootstrap_look_up(bootstrap_port, service, &found) == BOOTSTRAP_UNKNOWN_SERVICE;
    printf("service missing=%d register=%d reached=%d code=%d gone=%d\n", missing, registered,
           reached, WIFEXITED(status_client) ? WEXITSTATUS(status_client) : -1, gone);

    // A guarded port: the guard is its context, and its receive right goes
    // only for the guard.
    mach_port_t gp = new_port();
    mach_port_context_t ctx = 1;
    int guard_set = mach_port_guard(task, gp, 0x6a7d, 0) == KERN_SUCCESS &&
                    mach_port_get_context(task, gp, &ctx) == KERN_SUCCESS && ctx == 0x6a7d;
    int guard_holds = mach_port_guard(task, gp, 1, 0) != KERN_SUCCESS &&
                      mach_port_unguard(task, gp, 1) != KERN_SUCCESS &&
                      mach_port_destruct(task, gp, 0, 1) != KERN_SUCCESS;
    mach_port_type_t gt = 0;
    guard_holds = guard_holds && mach_port_type(task, gp, &gt) == KERN_SUCCESS &&
                  (gt & MACH_PORT_TYPE_RECEIVE);
    int guard_off = mach_port_destruct(task, gp, 0, 0x6a7d) == KERN_SUCCESS &&
                    mach_port_type(task, gp, &gt) != KERN_SUCCESS;
    printf("guard set=%d holds=%d destruct=%d\n", guard_set, guard_holds, guard_off);

    // A queue's limit: five messages by default; past it a sender through
    // a send right times out, or waits for a receiver to make room; one
    // through a send-once right goes in; the limit is told and set.
    full_port = new_port();
    mach_port_insert_right(task, full_port, full_port, MACH_MSG_TYPE_MAKE_SEND);
    int filled = 0;
    for (int i = 0; i < 5; i++)
        filled += send_small(full_port, MACH_MSG_TYPE_COPY_SEND, MACH_SEND_TIMEOUT, 0) ==
                  KERN_SUCCESS;
    int timed_out = send_small(full_port, MACH_MSG_TYPE_COPY_SEND, MACH_SEND_TIMEOUT, 20) ==
                    MACH_SEND_TIMED_OUT;
    mach_port_limits_t limits = {0};
    mach_msg_type_number_t limits_count = MACH_PORT_LIMITS_INFO_COUNT;
    int limit_told = mach_port_get_attributes(task, full_port, MACH_PORT_LIMITS_INFO,
                                              (mach_port_info_t)&limits,
                                              &limits_count) == KERN_SUCCESS &&
                     limits.mpl_qlimit == MACH_PORT_QLIMIT_DEFAULT;
    pthread_t waiter;
    pthread_create(&waiter, NULL, waiting_sender, NULL);
    usleep(150000);
    int waits = waiter_sent == -1;
    int made_room = take_small(full_port) == 500;
    pthread_join(waiter, NULL);
    int once_in = send_small(full_port, MACH_MSG_TYPE_MAKE_SEND_ONCE, MACH_SEND_TIMEOUT, 0) ==
                  KERN_SUCCESS;
    limits.mpl_qlimit = 2000;
    int too_big = mach_port_set_attributes(task, full_port, MACH_PORT_LIMITS_INFO,
                                           (mach_port_info_t)&limits,
                                           MACH_PORT_LIMITS_INFO_COUNT) == KERN_INVALID_VALUE;
    limits.mpl_qlimit = 8;
    int raised = mach_port_set_attributes(task, full_port, MACH_PORT_LIMITS_INFO,
                                          (mach_port_info_t)&limits,
                                          MACH_PORT_LIMITS_INFO_COUNT) == KERN_SUCCESS &&
                 send_small(full_port, MACH_MSG_TYPE_COPY_SEND, MACH_SEND_TIMEOUT, 0) ==
                     KERN_SUCCESS;
    printf("qlimit filled=%d timed_out=%d once=%d told=%d waits=%d room=%d sent=%d too_big=%d "
           "raised=%d\n",
           filled, timed_out, once_in, limit_told, waits, made_room, waiter_sent, too_big, raised);
    mach_port_destruct(task, full_port, -1, 0);

    // task_for_pid: the caller's own task; launchd's is nobody's to have
    // (another process's: tasks.c).
    mach_port_t t = MACH_PORT_NULL;
    kern_return_t kr = task_for_pid(task, getpid(), &t);
    int self_ok = kr == KERN_SUCCESS && t == task;
    t = MACH_PORT_NULL;
    printf("task_for_pid self=%d other_fails=%d\n", self_ok,
           task_for_pid(task, getppid(), &t) != KERN_SUCCESS);

    // posix_spawn, the parent's port registered (mach_ports_register):
    // the child sends its own port back, answers a ping, and the parent
    // hears of its death.
    mach_port_t rp = new_port();
    mach_port_insert_right(task, rp, rp, MACH_MSG_TYPE_MAKE_SEND);
    mach_ports_register(task, &rp, 1);
    pid_t pid;
    char *cargv[] = {argv[0], "registered", NULL};
    int r = posix_spawn(&pid, argv[0], NULL, NULL, cargv, environ);
    mach_ports_register(task, NULL, 0);
    rcv_t m;
    kr = recv(rp, &m, 20000);
    int hello = kr == KERN_SUCCESS && (m.h.msgh_bits & MACH_MSGH_BITS_COMPLEX) &&
                strcmp(m.p.text, "hello") == 0 && m.p.port.disposition == MACH_MSG_TYPE_PORT_SEND;
    mach_port_t cs = hello ? m.p.port.name : MACH_PORT_NULL;
    mach_port_t np = new_port();
    kern_return_t req = request(cs, MACH_NOTIFY_DEAD_NAME, 0, np);
    mach_port_t reply = new_port();
    send_text(cs, MACH_MSG_TYPE_COPY_SEND, reply, "ping");
    kr = recv(reply, &m, 20000);
    int pong = kr == KERN_SUCCESS && strcmp(m.t.text, "pong") == 0;
    mach_port_urefs_t refs = 0;
    mach_port_get_refs(task, cs, MACH_PORT_RIGHT_SEND, &refs);
    send_text(cs, MACH_MSG_TYPE_COPY_SEND, MACH_PORT_NULL, "bye");
    int st = -1;
    waitpid(pid, &st, 0);
    kr = recv(np, &m, 20000);
    int dead = kr == KERN_SUCCESS && m.h.msgh_id == MACH_NOTIFY_DEAD_NAME;
    int name_ok = dead && m.dead.not_port == cs;
    mach_port_type_t type = 0;
    mach_port_type(task, cs, &type);
    mach_port_urefs_t dead_refs = 0;
    mach_port_get_refs(task, cs, MACH_PORT_RIGHT_DEAD_NAME, &dead_refs);
    printf("spawn_registered r=%d hello=%d req=%d pong=%d refs=%u code=%d\n", r, hello, req, pong,
           refs, WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    printf("dead_name got=%d name_ok=%d type_dead=%d refs=%u\n", dead, name_ok,
           type == MACH_PORT_TYPE_DEAD_NAME, dead_refs);
    mach_port_mod_refs(task, cs, MACH_PORT_RIGHT_DEAD_NAME, -(int)dead_refs);

    // fork, the parent's port as the child's bootstrap port: a send right
    // handed to the child, and no more senders once it's gone.
    mach_port_t bs = MACH_PORT_NULL;
    task_get_special_port(task, TASK_BOOTSTRAP_PORT, &bs);
    mach_port_t rp2 = new_port();
    mach_port_insert_right(task, rp2, rp2, MACH_MSG_TYPE_MAKE_SEND);
    task_set_special_port(task, TASK_BOOTSTRAP_PORT, rp2);
    pid = fork();
    if (pid == 0) {
        mach_port_t parent = MACH_PORT_NULL;
        task_get_special_port(mach_task_self(), TASK_BOOTSTRAP_PORT, &parent);
        _exit(child(parent, 0));
    }
    task_set_special_port(task, TASK_BOOTSTRAP_PORT, bs);
    mach_port_t back = MACH_PORT_NULL;
    task_get_special_port(task, TASK_BOOTSTRAP_PORT, &back);
    kr = recv(rp2, &m, 20000);
    int forked = kr == KERN_SUCCESS && strcmp(m.p.text, "hello") == 0;
    mach_port_t cs2 = forked ? m.p.port.name : MACH_PORT_NULL;
    // A port only the child will hold a send right to.
    mach_port_t ns = new_port();
    mach_port_t np2 = new_port();
    send_port(cs2, ns, MACH_MSG_TYPE_MAKE_SEND, "take");
    mach_port_status_t status;
    mach_msg_type_number_t count = MACH_PORT_RECEIVE_STATUS_COUNT;
    memset(&status, 0, sizeof status);
    mach_port_get_attributes(task, ns, MACH_PORT_RECEIVE_STATUS, (mach_port_info_t)&status,
                             &count);
    kern_return_t req2 = request(ns, MACH_NOTIFY_NO_SENDERS, 1, np2);
    // Nothing yet: the child holds it.
    kr = recv(np2, &m, 50);
    int early = kr == KERN_SUCCESS;
    send_text(cs2, MACH_MSG_TYPE_COPY_SEND, MACH_PORT_NULL, "bye");
    waitpid(pid, &st, 0);
    kr = recv(np2, &m, 20000);
    int nosenders = kr == KERN_SUCCESS && m.h.msgh_id == MACH_NOTIFY_NO_SENDERS;
    printf("fork_bootstrap forked=%d restored=%d req=%d early=%d nosenders=%d mscount=%u "
           "srights=%d code=%d\n",
           forked, back == bs, req2, early, nosenders, nosenders ? m.nosenders.not_count : 0,
           status.mps_srights, WIFEXITED(st) ? WEXITSTATUS(st) : -1);

    // Port destroyed: the receive right comes back in the notification.
    mach_port_t pd = new_port();
    mach_port_t np3 = new_port();
    kern_return_t req3 = request(pd, MACH_NOTIFY_PORT_DESTROYED, 0, np3);
    mach_port_mod_refs(task, pd, MACH_PORT_RIGHT_RECEIVE, -1);
    kr = recv(np3, &m, 1000);
    int destroyed = kr == KERN_SUCCESS && m.h.msgh_id == MACH_NOTIFY_PORT_DESTROYED;
    type = 0;
    if (destroyed) mach_port_type(task, m.destroyed.not_port.name, &type);
    printf("port_destroyed req=%d got=%d receive=%d\n", req3, destroyed,
           (type & MACH_PORT_TYPE_RECEIVE) != 0);

    // A send-once right dropped unused: a send-once notification on its
    // port; a dead-name request on it: port-deleted.
    mach_port_t so_port = new_port();
    send_text(so_port, MACH_MSG_TYPE_MAKE_SEND, so_port, "once");
    kr = recv(so_port, &m, 1000);
    mach_port_t so = m.h.msgh_remote_port;
    mach_port_t np4 = new_port();
    kern_return_t req4 = request(so, MACH_NOTIFY_DEAD_NAME, 0, np4);
    mach_port_deallocate(task, so);
    kr = recv(so_port, &m, 1000);
    int once = kr == KERN_SUCCESS && m.h.msgh_id == MACH_NOTIFY_SEND_ONCE;
    kr = recv(np4, &m, 1000);
    int deleted = kr == KERN_SUCCESS && m.h.msgh_id == MACH_NOTIFY_PORT_DELETED &&
                  m.dead.not_port == so;
    printf("send_once req=%d got=%d deleted=%d\n", req4, once, deleted);

    // libdispatch: a MACH_RECV source on the port a spawned child sends to
    // (through the registered ports), and a MACH_SEND source's DEAD event on
    // the child's port when it exits. Three times: with a child that sends
    // 300 ms after it started, when libdispatch has no thread yet and the
    // parent sleeps in the kernel (the message itself has to get the process
    // a thread); with one that sends at once (its message may be there
    // before the parent waits); and late again, now that libdispatch has
    // idle threads to wake.
    static const char *const rounds[] = {"dispatch_cold", "dispatch", "dispatch_late"};
    for (int round = 0; round < 3; round++) {
        mach_port_t rp3 = new_port();
        mach_port_insert_right(task, rp3, rp3, MACH_MSG_TYPE_MAKE_SEND);
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        dispatch_queue_t q = dispatch_queue_create("ports", NULL);
        __block int got_recv = 0, got_dead = 0;
        __block mach_port_t cs3 = MACH_PORT_NULL;
        dispatch_source_t rs = dispatch_source_create(DISPATCH_SOURCE_TYPE_MACH_RECV, rp3, 0, q);
        dispatch_source_set_event_handler(rs, ^{
          rcv_t in;
          if (recv(rp3, &in, 0) != KERN_SUCCESS) return;
          got_recv++;
          cs3 = in.p.port.name;
          dispatch_source_t ds = dispatch_source_create(DISPATCH_SOURCE_TYPE_MACH_SEND, cs3,
                                                        DISPATCH_MACH_SEND_DEAD, q);
          dispatch_source_set_event_handler(ds, ^{
            got_dead = 1;
            dispatch_source_cancel(ds);
            dispatch_semaphore_signal(done);
          });
          dispatch_resume(ds);
          send_text(cs3, MACH_MSG_TYPE_COPY_SEND, MACH_PORT_NULL, "bye");
        });
        dispatch_resume(rs);
        // (Spawned: libSystem's fork() uses the registered ports itself.)
        char *dargv[] = {argv[0], round == 1 ? "registered" : "late", NULL};
        mach_ports_register(task, &rp3, 1);
        r = posix_spawn(&pid, argv[0], NULL, NULL, dargv, environ);
        mach_ports_register(task, NULL, 0);
        long timeout =
            dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC));
        // A child nobody told to leave gives up by itself (its receive
        // times out), so this wait ends either way.
        waitpid(pid, &st, 0);
        printf("%s recv=%d dead=%d timeout=%d code=%d\n", rounds[round], got_recv, got_dead,
               timeout != 0, WIFEXITED(st) ? WEXITSTATUS(st) : -1);
        dispatch_source_cancel(rs);
    }

    printf("done\n");
    return 0;
}
