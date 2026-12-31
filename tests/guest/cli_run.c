// What tests/cli_run.rs asks of a guest, one word at a time:
//   cwd                 print the working directory
//   cat PATH            print the file
//   write PATH TEXT     make the file, saying how that went
//   removed PATH        make the file, open it and remove it
//   fork                go on in a child, the parent (PID 1) waiting for a
//                       line of stdin, then exiting with the child alive
//   sleep               sleep until killed
//   pause               wait for a signal nobody will send
//   wait                read a line from stdin, then go on
//   exit N              exit with N
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char buf[4096];
    setbuf(stdout, NULL);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "cwd")) {
            puts(getcwd(buf, sizeof buf) ? buf : "?");
        } else if (!strcmp(argv[i], "cat") && i + 1 < argc) {
            int fd = open(argv[++i], O_RDONLY);
            ssize_t n = fd < 0 ? -1 : read(fd, buf, sizeof buf);
            if (n < 0) {
                printf("cat %s: %s\n", argv[i], strerror(errno));
            } else {
                fwrite(buf, 1, n, stdout);
            }
            if (fd >= 0) close(fd);
        } else if (!strcmp(argv[i], "write") && i + 2 < argc) {
            const char *path = argv[++i], *text = argv[++i];
            int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd < 0 || write(fd, text, strlen(text)) < 0) {
                printf("write %s: %s\n", path, strerror(errno));
            } else {
                printf("write %s: ok\n", path);
            }
            if (fd >= 0) close(fd);
        } else if (!strcmp(argv[i], "removed") && i + 1 < argc) {
            const char *path = argv[++i];
            int fd = open(path, O_RDWR | O_CREAT, 0644);
            printf("removed %s: %s\n", path, fd >= 0 && write(fd, "x", 1) == 1 && unlink(path) == 0 ? "ok" : strerror(errno));
        } else if (!strcmp(argv[i], "fork")) {
            if (fork()) {
                char c;
                while (read(0, &c, 1) == 1 && c != '\n') {
                }
                return 0;
            }
        } else if (!strcmp(argv[i], "sleep")) {
            puts("sleeping");
            for (;;) sleep(1000);
        } else if (!strcmp(argv[i], "pause")) {
            puts("pausing");
            pause();
        } else if (!strcmp(argv[i], "wait")) {
            char c;
            while (read(0, &c, 1) == 1 && c != '\n') {
            }
        } else if (!strcmp(argv[i], "exit") && i + 1 < argc) {
            return atoi(argv[++i]);
        } else {
            printf("what is %s\n", argv[i]);
            return 99;
        }
    }
    return 0;
}
