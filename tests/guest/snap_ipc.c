// Named FIFOs, POSIX message queues and System V IPC across a snapshot
// (tests/snapshot.rs): a FIFO open read-write holding data, a child blocked
// opening another FIFO for its writer, a message queue with messages of two
// priorities, a System V message queue with two types queued, and a
// semaphore set with a child blocked in semop and a SEM_UNDO held. Prints
// "ready" once set up, then sleeps (the snapshot is taken then); what it
// prints after must be the same restored as not.
#define _GNU_SOURCE
#include <fcntl.h>
#include <mqueue.h>
#include <stdio.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/msg.h>
#include <sys/sem.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

struct msg {
    long type;
    char text[16];
};

int main(void) {
    mkfifo("/tmp/fifo", 0600);
    mkfifo("/tmp/fifo2", 0600);
    int fr = open("/tmp/fifo", O_RDWR);
    write(fr, "fifo data", 9);

    pid_t reader = fork();
    if (reader == 0) {
        int fd = open("/tmp/fifo2", O_RDONLY); // waits for a writer
        char b[16] = {0};
        read(fd, b, sizeof b - 1);
        printf("reader: '%s'\n", b);
        fflush(stdout);
        _exit(0);
    }

    struct mq_attr attr = {.mq_maxmsg = 4, .mq_msgsize = 64};
    mqd_t q = mq_open("/snapq", O_CREAT | O_RDWR, 0600, &attr);
    mq_send(q, "low", 3, 1);
    mq_send(q, "high", 4, 5);

    int msq = msgget(IPC_PRIVATE, 0600);
    struct msg m2 = {2, "two"}, m1 = {1, "one"};
    msgsnd(msq, &m2, 4, 0);
    msgsnd(msq, &m1, 4, 0);

    int sem = semget(IPC_PRIVATE, 2, 0600);
    semctl(sem, 0, SETVAL, 0);
    struct sembuf up1 = {1, 5, SEM_UNDO};
    semop(sem, &up1, 1);
    pid_t waiter = fork();
    if (waiter == 0) {
        struct sembuf down = {0, -1, 0};
        int r = semop(sem, &down, 1);
        printf("waiter: semop %d\n", r);
        fflush(stdout);
        _exit(0);
    }

    // Let both children get to their waits.
    struct timespec settle = {0, 50 * 1000 * 1000};
    nanosleep(&settle, 0);
    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 200 * 1000 * 1000};
    nanosleep(&req, 0);

    int fw = open("/tmp/fifo2", O_WRONLY);
    write(fw, "via fifo2", 9);
    close(fw);
    int st;
    waitpid(reader, &st, 0);

    char b[16] = {0};
    read(fr, b, sizeof b - 1);
    printf("fifo: '%s'\n", b);

    char mb[64];
    unsigned prio;
    ssize_t n1 = mq_receive(q, mb, sizeof mb, &prio);
    printf("mq: '%.*s' prio %u", (int)n1, mb, prio);
    ssize_t n2 = mq_receive(q, mb, sizeof mb, &prio);
    printf(", '%.*s' prio %u\n", (int)n2, mb, prio);
    mqd_t again = mq_open("/snapq", O_RDONLY);
    printf("mq: reopened by name %d\n", again >= 0);
    mq_unlink("/snapq");

    struct msg got;
    msgrcv(msq, &got, sizeof got.text, 1, 0);
    printf("msg: '%s'", got.text);
    msgrcv(msq, &got, sizeof got.text, 0, 0);
    printf(", '%s'\n", got.text);
    msgctl(msq, IPC_RMID, 0);

    struct sembuf up0 = {0, 1, 0};
    semop(sem, &up0, 1);
    waitpid(waiter, &st, 0);
    printf("sem: %d %d\n", semctl(sem, 0, GETVAL), semctl(sem, 1, GETVAL));
    semctl(sem, 0, IPC_RMID);
    return 10;
}
