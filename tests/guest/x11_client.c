// An X11 client speaking the wire protocol by hand (no Xlib, no xcb): it
// maps a window filled with one color, and on key presses opens a dialog,
// copies text to the CLIPBOARD and pastes it back, INCR for large texts.
// tests/x11_display.rs runs it on Xwayland on nixvm's built-in display,
// with nixvm as the window manager, and drives it over VNC.
//
//   x11_client RRGGBB DIALOG_RRGGBB COPY PASTE_LEN PASTE_SEED
//
// On the D key it maps a 120x80 dialog (transient for the window, of type
// _NET_WM_WINDOW_TYPE_DIALOG) in DIALOG_RRGGBB; on the O key a 50x40
// override-redirect window (a menu, say) at 10,20 in that color too; on
// the C key it takes the
// CLIPBOARD, offering COPY (the text "big:N" stands for N bytes of
// pattern, sent INCR when large); on the V key it pastes the CLIPBOARD
// and passes if it reads PASTE_LEN bytes of the pattern starting at
// PASTE_SEED (see `pattern`), however it comes (whole or INCR).
//
// Prints MAPPED, KEY <keycode>, DIALOG, POPUP, OWNER, SENT <n>, then PASS (exit 0)
// or FAIL <why> (exit 1).
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

static int sock;
static uint32_t id_base, id_mask, root, next_id;
static uint16_t seq;

static void die(const char *why) {
    printf("FAIL %s\n", why);
    fflush(stdout);
    exit(1);
}

static void put(const void *b, size_t n) {
    const uint8_t *p = b;
    while (n) {
        ssize_t k = write(sock, p, n);
        if (k <= 0)
            die("write");
        p += k;
        n -= (size_t)k;
    }
}

static void get(void *b, size_t n) {
    uint8_t *p = b;
    while (n) {
        ssize_t k = read(sock, p, n);
        if (k <= 0)
            die("read");
        p += k;
        n -= (size_t)k;
    }
}

static uint32_t u32(const uint8_t *b) { return b[0] | b[1] << 8 | b[2] << 16 | (uint32_t)b[3] << 24; }
static uint16_t u16(const uint8_t *b) { return b[0] | b[1] << 8; }

// A request being built.
static uint8_t req[1 << 18];
static size_t rlen;

static void begin(uint8_t op, uint8_t data) {
    req[0] = op;
    req[1] = data;
    rlen = 4;
}
static void w8(uint8_t v) { req[rlen++] = v; }
static void w16(uint16_t v) { memcpy(req + rlen, &v, 2); rlen += 2; }
static void w32(uint32_t v) { memcpy(req + rlen, &v, 4); rlen += 4; }
static void wbytes(const void *b, size_t n) {
    memcpy(req + rlen, b, n);
    rlen += n;
    while (rlen % 4)
        req[rlen++] = 0;
}
static uint16_t end(void) {
    while (rlen % 4)
        req[rlen++] = 0;
    uint16_t words = (uint16_t)(rlen / 4);
    memcpy(req + 2, &words, 2);
    put(req, rlen);
    return ++seq;
}

static uint32_t new_id(void) { return id_base | (++next_id & id_mask); }

// Messages that came while waiting for a reply, for later.
static uint8_t queued[64][32];
static int nqueued;

// The next event or reply (whole, in `msg`, `len` bytes).
static uint8_t msg[1 << 22];
static size_t msg_len;

static void read_msg(void) {
    get(msg, 32);
    msg_len = 32;
    if (msg[0] == 1 || (msg[0] & 0x7f) == 35) {
        size_t extra = (size_t)u32(msg + 4) * 4;
        if (32 + extra > sizeof msg)
            die("message too large");
        get(msg + 32, extra);
        msg_len += extra;
    }
}

// Wait for the reply to request `s`, queueing events.
static void reply(uint16_t s) {
    for (;;) {
        read_msg();
        if (msg[0] == 0 && u16(msg + 2) == s)
            die("error reply");
        if (msg[0] == 1 && u16(msg + 2) == s)
            return;
        if (msg[0] > 1 && nqueued < 64)
            memcpy(queued[nqueued++], msg, 32);
    }
}

static void next_event(void) {
    if (nqueued) {
        memcpy(msg, queued[0], 32);
        memmove(queued, queued + 1, (size_t)--nqueued * 32);
        msg_len = 32;
        return;
    }
    for (;;) {
        read_msg();
        if (msg[0] == 0) {
            fprintf(stderr, "x11_client: X error %d on request %d\n", msg[1], msg[10]);
            continue;
        }
        if (msg[0] != 1)
            return;
    }
}

static uint32_t intern(const char *name) {
    begin(16, 0);
    w16((uint16_t)strlen(name));
    w16(0);
    wbytes(name, strlen(name));
    reply(end());
    return u32(msg + 8);
}

static void change_property(uint32_t win, uint32_t prop, uint32_t type, uint8_t format,
                            const void *data, uint32_t n) {
    begin(18, 0);
    w32(win);
    w32(prop);
    w32(type);
    w8(format);
    w8(0); w8(0); w8(0);
    w32(n);
    wbytes(data, n * (format / 8));
    end();
}

static uint32_t window(uint32_t color, int x, int y, int w, int h, int override) {
    uint32_t win = new_id();
    begin(1, 0);
    w32(win);
    w32(root);
    w16((uint16_t)x); w16((uint16_t)y);
    w16((uint16_t)w); w16((uint16_t)h);
    w16(0);
    w16(1);       // InputOutput
    w32(0);       // CopyFromParent visual
    w32(2 | (override ? 0x200 : 0) | 0x800); // background pixel, override-redirect, event mask
    w32(color);
    if (override)
        w32(1);
    w32(1 | 0x400000); // KeyPress, PropertyChange
    end();
    return win;
}

static void map(uint32_t win) {
    begin(8, 0);
    w32(win);
    end();
}

static void send_event(uint32_t dest, const uint8_t ev[32]) {
    begin(25, 0);
    w32(dest);
    w32(0);
    wbytes(ev, 32);
    end();
}

// The test text: "big:N" (or a pattern from `seed`).
static char pattern(size_t i, unsigned seed) { return "abcdefghijklmnopqrstuvwxyz0123456789\n"[(i + seed) % 37]; }

static uint32_t CLIPBOARD, UTF8_STRING, TARGETS, INCR, PASTE_PROP, WM_STATE;
static uint32_t main_win;

// An INCR send in progress.
static uint32_t incr_win, incr_prop;
static size_t incr_off;
static int incr_on;
static char *copy_text;
static size_t copy_len;

static void selection_request(void) {
    uint32_t time = u32(msg + 4), requestor = u32(msg + 12), selection = u32(msg + 16);
    uint32_t target = u32(msg + 20), prop = u32(msg + 24);
    if (!prop)
        prop = target;
    uint8_t ev[32] = {31};
    memcpy(ev + 4, &time, 4);
    memcpy(ev + 8, &requestor, 4);
    memcpy(ev + 12, &selection, 4);
    memcpy(ev + 16, &target, 4);
    if (target == TARGETS) {
        uint32_t t[2] = {TARGETS, UTF8_STRING};
        change_property(requestor, prop, 4, 32, t, 2);
    } else if (target == UTF8_STRING && copy_len > 60000) {
        // INCR: the size, then a piece each time the property is deleted.
        uint32_t attrs = 0x400000;
        begin(2, 0);
        w32(requestor);
        w32(0x800);
        w32(attrs);
        end();
        uint32_t n = (uint32_t)copy_len;
        change_property(requestor, prop, INCR, 32, &n, 1);
        incr_win = requestor;
        incr_prop = prop;
        incr_off = 0;
        incr_on = 1;
    } else if (target == UTF8_STRING) {
        change_property(requestor, prop, UTF8_STRING, 8, copy_text, (uint32_t)copy_len);
        printf("SENT %zu\n", copy_len);
    } else {
        prop = 0;
    }
    memcpy(ev + 20, &prop, 4);
    send_event(requestor, ev);
}

static void incr_next(void) {
    size_t n = copy_len - incr_off;
    if (n > 50000)
        n = 50000;
    change_property(incr_win, incr_prop, UTF8_STRING, 8, copy_text + incr_off, (uint32_t)n);
    incr_off += n;
    if (n == 0) {
        incr_on = 0;
        printf("SENT %zu\n", copy_len);
    }
}

static uint8_t *paste;
static size_t paste_len;

// GetProperty (deleting it) of PASTE_PROP on the main window.
static void get_paste_prop(uint32_t *type) {
    begin(20, 1);
    w32(main_win);
    w32(PASTE_PROP);
    w32(0);
    w32(0);
    w32(1 << 20);
    reply(end());
    *type = u32(msg + 8);
    size_t n = u32(msg + 16) * (msg[1] / 8);
    paste = realloc(paste, paste_len + n + 1);
    memcpy(paste + paste_len, msg + 32, n);
    paste_len += n;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: x11_client RRGGBB DIALOG_RRGGBB COPY PASTE_LEN PASTE_SEED\n");
        return 2;
    }
    uint32_t color = (uint32_t)strtoul(argv[1], 0, 16);
    uint32_t dialog_color = (uint32_t)strtoul(argv[2], 0, 16);
    if (!strncmp(argv[3], "big:", 4)) {
        copy_len = strtoul(argv[3] + 4, 0, 10);
        copy_text = malloc(copy_len);
        for (size_t i = 0; i < copy_len; i++)
            copy_text[i] = pattern(i, 0);
    } else {
        copy_text = argv[3];
        copy_len = strlen(argv[3]);
    }
    size_t want_len = strtoul(argv[4], 0, 10);
    unsigned want_seed = (unsigned)strtoul(argv[5], 0, 10);

    sock = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un a = {.sun_family = AF_UNIX};
    strcpy(a.sun_path, "/tmp/.X11-unix/X0");
    if (connect(sock, (struct sockaddr *)&a, sizeof a))
        die("connect");
    uint8_t setup[12] = {'l', 0, 11, 0};
    put(setup, 12);
    uint8_t head[8];
    get(head, 8);
    size_t len = (size_t)u16(head + 6) * 4;
    uint8_t *s = malloc(len);
    get(s, len);
    if (head[0] != 1)
        die("setup refused");
    id_base = u32(s + 4);
    id_mask = u32(s + 8);
    size_t vendor = u16(s + 16), formats = s[21];
    root = u32(s + 32 + ((vendor + 3) & ~3u) + formats * 8);

    CLIPBOARD = intern("CLIPBOARD");
    UTF8_STRING = intern("UTF8_STRING");
    TARGETS = intern("TARGETS");
    INCR = intern("INCR");
    PASTE_PROP = intern("X11_CLIENT_PASTE");
    WM_STATE = intern("WM_STATE");
    uint32_t type = intern("_NET_WM_WINDOW_TYPE"), dialog_type = intern("_NET_WM_WINDOW_TYPE_DIALOG");

    main_win = window(color, 0, 0, 200, 150, 0);
    change_property(main_win, 39, 31, 8, "x11_client", 10); // WM_NAME
    map(main_win);
    printf("MAPPED\n");
    fflush(stdout);

    int pasting = 0, incr_in = 0;
    for (;;) {
        next_event();
        int code = msg[0] & 0x7f;
        if (code == 2) { // KeyPress
            int key = msg[1];
            printf("KEY %d\n", key);
            fflush(stdout);
            if (key == 40) { // d
                uint32_t d = window(dialog_color, 0, 0, 120, 80, 0);
                change_property(d, 68, 33, 32, &main_win, 1); // WM_TRANSIENT_FOR
                change_property(d, type, 4, 32, &dialog_type, 1);
                change_property(d, 39, 31, 8, "dialog", 6);
                map(d);
                printf("DIALOG\n");
            } else if (key == 32) { // o
                map(window(dialog_color, 10, 20, 50, 40, 1));
                printf("POPUP\n");
            } else if (key == 54) { // c
                begin(22, 0);
                w32(main_win);
                w32(CLIPBOARD);
                w32(0);
                end();
                printf("OWNER\n");
            } else if (key == 55) { // v
                begin(24, 0);
                w32(main_win);
                w32(CLIPBOARD);
                w32(UTF8_STRING);
                w32(PASTE_PROP);
                w32(0);
                end();
                pasting = 1;
            }
            fflush(stdout);
        } else if (code == 30) {
            selection_request();
        } else if (code == 28) { // PropertyNotify
            uint32_t win = u32(msg + 4), prop = u32(msg + 8);
            int deleted = msg[16] == 1;
            if (incr_on && deleted && win == incr_win && prop == incr_prop)
                incr_next();
            else if (incr_in && !deleted && win == main_win && prop == PASTE_PROP) {
                size_t before = paste_len;
                uint32_t t;
                get_paste_prop(&t);
                if (paste_len == before)
                    break; // the empty piece: done
            }
        } else if (code == 31 && pasting) { // SelectionNotify
            if (u32(msg + 20) == 0)
                die("the paste was refused");
            uint32_t t;
            get_paste_prop(&t);
            if (t == INCR) {
                paste_len = 0;
                incr_in = 1;
            } else {
                break;
            }
        }
        fflush(stdout);
    }
    if (paste_len != want_len) {
        printf("FAIL pasted %zu bytes, wanted %zu\n", paste_len, want_len);
        return 1;
    }
    for (size_t i = 0; i < want_len; i++) {
        if (paste[i] != (uint8_t)pattern(i, want_seed)) {
            printf("FAIL byte %zu\n", i);
            return 1;
        }
    }
    printf("PASS\n");
    return 0;
}
