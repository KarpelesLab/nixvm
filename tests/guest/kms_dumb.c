// A KMS client with no libdrm: raw ioctls on /dev/dri/card0, as a
// compositor makes them. Modesets the connector's preferred mode on a dumb
// buffer, page-flips between two of them reading the flip events (their
// timestamps a vblank apart), checks WAIT_VBLANK and an atomic TEST_ONLY,
// then leaves a picture up (top half green, bottom half white) and prints
// READY. It then waits on /dev/input/event0 for KEY_A, paints the screen
// blue (DIRTYFB) and prints PASS.
//
// nixvm's tests/kms.rs runs it with a KMS display, checks the frames it
// shows through the display's Screen, and presses the key through its
// Controls. It runs on a Linux machine with a free KMS device too (from a
// text console, as root).
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

struct drm_mode_modeinfo {
    uint32_t clock;
    uint16_t hdisplay, hsync_start, hsync_end, htotal, hskew;
    uint16_t vdisplay, vsync_start, vsync_end, vtotal, vscan;
    uint32_t vrefresh, flags, type;
    char name[32];
};
struct drm_mode_card_res {
    uint64_t fb_id_ptr, crtc_id_ptr, connector_id_ptr, encoder_id_ptr;
    uint32_t count_fbs, count_crtcs, count_connectors, count_encoders;
    uint32_t min_width, max_width, min_height, max_height;
};
struct drm_mode_get_connector {
    uint64_t encoders_ptr, modes_ptr, props_ptr, prop_values_ptr;
    uint32_t count_modes, count_props, count_encoders;
    uint32_t encoder_id, connector_id, connector_type, connector_type_id;
    uint32_t connection, mm_width, mm_height, subpixel, pad;
};
struct drm_mode_crtc {
    uint64_t set_connectors_ptr;
    uint32_t count_connectors, crtc_id, fb_id, x, y, gamma_size, mode_valid;
    struct drm_mode_modeinfo mode;
};
struct drm_mode_create_dumb {
    uint32_t height, width, bpp, flags, handle, pitch;
    uint64_t size;
};
struct drm_mode_map_dumb {
    uint32_t handle, pad;
    uint64_t offset;
};
struct drm_mode_fb_cmd {
    uint32_t fb_id, width, height, pitch, bpp, depth, handle;
};
struct drm_mode_crtc_page_flip {
    uint32_t crtc_id, fb_id, flags, reserved;
    uint64_t user_data;
};
struct drm_clip_rect {
    unsigned short x1, y1, x2, y2;
};
struct drm_mode_fb_dirty_cmd {
    uint32_t fb_id, flags, color, num_clips;
    uint64_t clips_ptr;
};
struct drm_get_cap {
    uint64_t capability, value;
};
struct drm_set_client_cap {
    uint64_t capability, value;
};
struct drm_mode_atomic {
    uint32_t flags, count_objs;
    uint64_t objs_ptr, count_props_ptr, props_ptr, prop_values_ptr, reserved, user_data;
};
struct drm_mode_obj_get_properties {
    uint64_t props_ptr, prop_values_ptr;
    uint32_t count_props, obj_id, obj_type;
};
struct drm_mode_get_property {
    uint64_t values_ptr, enum_blob_ptr;
    uint32_t prop_id, flags;
    char name[32];
    uint32_t count_values, count_enum_blobs;
};
struct drm_wait_vblank_request {
    uint32_t type, sequence;
    unsigned long signal;
};
struct drm_wait_vblank_reply {
    uint32_t type, sequence;
    long tval_sec, tval_usec;
};
union drm_wait_vblank {
    struct drm_wait_vblank_request request;
    struct drm_wait_vblank_reply reply;
};
struct drm_event_vblank {
    uint32_t type, length;
    uint64_t user_data;
    uint32_t tv_sec, tv_usec, sequence, crtc_id;
};
struct input_event {
    long sec, usec;
    uint16_t type, code;
    int32_t value;
};

#define IOWR(nr, t) _IOWR('d', nr, t)
#define DRM_IOCTL_GET_CAP IOWR(0x0c, struct drm_get_cap)
#define DRM_IOCTL_SET_CLIENT_CAP _IOW('d', 0x0d, struct drm_set_client_cap)
#define DRM_IOCTL_WAIT_VBLANK IOWR(0x3a, union drm_wait_vblank)
#define DRM_IOCTL_MODE_GETRESOURCES IOWR(0xA0, struct drm_mode_card_res)
#define DRM_IOCTL_MODE_SETCRTC IOWR(0xA2, struct drm_mode_crtc)
#define DRM_IOCTL_MODE_GETCONNECTOR IOWR(0xA7, struct drm_mode_get_connector)
#define DRM_IOCTL_MODE_GETPROPERTY IOWR(0xAA, struct drm_mode_get_property)
#define DRM_IOCTL_MODE_ADDFB IOWR(0xAE, struct drm_mode_fb_cmd)
#define DRM_IOCTL_MODE_PAGE_FLIP IOWR(0xB0, struct drm_mode_crtc_page_flip)
#define DRM_IOCTL_MODE_DIRTYFB IOWR(0xB1, struct drm_mode_fb_dirty_cmd)
#define DRM_IOCTL_MODE_CREATE_DUMB IOWR(0xB2, struct drm_mode_create_dumb)
#define DRM_IOCTL_MODE_MAP_DUMB IOWR(0xB3, struct drm_mode_map_dumb)
#define DRM_IOCTL_MODE_OBJ_GETPROPERTIES IOWR(0xB9, struct drm_mode_obj_get_properties)
#define DRM_IOCTL_MODE_ATOMIC IOWR(0xBC, struct drm_mode_atomic)

static void die(const char *what) {
    printf("FAIL: %s: %s\n", what, strerror(errno));
    exit(1);
}

#define CHECK(cond, ...)              \
    do {                              \
        if (!(cond)) {                \
            printf("FAIL: ");         \
            printf(__VA_ARGS__);      \
            printf("\n");             \
            exit(1);                  \
        }                             \
    } while (0)

struct buf {
    uint32_t handle, pitch, fb;
    uint32_t *px;
};

static struct buf dumb(int fd, uint32_t w, uint32_t h) {
    struct buf b;
    struct drm_mode_create_dumb c = {.height = h, .width = w, .bpp = 32};
    if (ioctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &c)) die("CREATE_DUMB");
    struct drm_mode_map_dumb m = {.handle = c.handle};
    if (ioctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &m)) die("MAP_DUMB");
    b.px = mmap(0, c.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, m.offset);
    if (b.px == MAP_FAILED) die("mmap");
    b.handle = c.handle;
    b.pitch = c.pitch;
    struct drm_mode_fb_cmd f = {.width = w, .height = h, .pitch = c.pitch, .bpp = 32, .depth = 24, .handle = c.handle};
    if (ioctl(fd, DRM_IOCTL_MODE_ADDFB, &f)) die("ADDFB");
    b.fb = f.fb_id;
    return b;
}

static void fill(struct buf *b, uint32_t w, uint32_t y0, uint32_t y1, uint32_t color) {
    for (uint32_t y = y0; y < y1; y++)
        for (uint32_t x = 0; x < w; x++) b->px[y * (b->pitch / 4) + x] = color;
}

/// Wait for one event; returns it.
static struct drm_event_vblank event(int fd) {
    struct pollfd p = {.fd = fd, .events = POLLIN};
    CHECK(poll(&p, 1, 5000) == 1, "no event within 5s");
    struct drm_event_vblank e;
    ssize_t n = read(fd, &e, sizeof e);
    CHECK(n == (ssize_t)sizeof e, "read an event: %zd", n);
    return e;
}

static uint32_t prop_id(int fd, uint32_t obj, uint32_t type, const char *name) {
    uint32_t ids[32];
    uint64_t vals[32];
    struct drm_mode_obj_get_properties op = {
        .props_ptr = (uintptr_t)ids, .prop_values_ptr = (uintptr_t)vals, .count_props = 32, .obj_id = obj, .obj_type = type};
    if (ioctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &op)) die("OBJ_GETPROPERTIES");
    for (uint32_t i = 0; i < op.count_props; i++) {
        struct drm_mode_get_property gp = {.prop_id = ids[i]};
        if (ioctl(fd, DRM_IOCTL_MODE_GETPROPERTY, &gp)) die("GETPROPERTY");
        if (!strcmp(gp.name, name)) return ids[i];
    }
    CHECK(0, "no property %s", name);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int fd = open("/dev/dri/card0", O_RDWR | O_CLOEXEC);
    if (fd < 0) die("open /dev/dri/card0");
    struct drm_get_cap cap = {.capability = 1}; // DRM_CAP_DUMB_BUFFER
    if (ioctl(fd, DRM_IOCTL_GET_CAP, &cap) || !cap.value) die("DUMB_BUFFER");

    uint32_t crtc, conn, enc;
    struct drm_mode_card_res res = {0};
    if (ioctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res)) die("GETRESOURCES");
    CHECK(res.count_crtcs >= 1 && res.count_connectors >= 1, "no crtc/connector");
    res.crtc_id_ptr = (uintptr_t)&crtc;
    res.connector_id_ptr = (uintptr_t)&conn;
    res.encoder_id_ptr = (uintptr_t)&enc;
    res.count_crtcs = res.count_connectors = res.count_encoders = 1;
    res.count_fbs = 0;
    if (ioctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res)) die("GETRESOURCES 2");

    struct drm_mode_get_connector gc = {.connector_id = conn};
    if (ioctl(fd, DRM_IOCTL_MODE_GETCONNECTOR, &gc)) die("GETCONNECTOR");
    CHECK(gc.connection == 1 && gc.count_modes > 0, "connector not connected");
    struct drm_mode_modeinfo *modes = calloc(gc.count_modes, sizeof *modes);
    gc.modes_ptr = (uintptr_t)modes;
    gc.count_props = gc.count_encoders = 0;
    if (ioctl(fd, DRM_IOCTL_MODE_GETCONNECTOR, &gc)) die("GETCONNECTOR 2");
    struct drm_mode_modeinfo mode = modes[0];
    for (uint32_t i = 0; i < gc.count_modes; i++)
        if (modes[i].type & 8) mode = modes[i]; // DRM_MODE_TYPE_PREFERRED
    uint32_t w = mode.hdisplay, h = mode.vdisplay;
    printf("mode %ux%u@%u (%s)\n", w, h, mode.vrefresh, mode.name);

    struct buf a = dumb(fd, w, h), b = dumb(fd, w, h);
    fill(&a, w, 0, h, 0x00336699);
    fill(&b, w, 0, h, 0x00996633);
    struct drm_mode_crtc sc = {
        .set_connectors_ptr = (uintptr_t)&conn, .count_connectors = 1, .crtc_id = crtc, .fb_id = a.fb, .mode_valid = 1, .mode = mode};
    if (ioctl(fd, DRM_IOCTL_MODE_SETCRTC, &sc)) die("SETCRTC");

    // Flip back and forth, an event each time, a vblank apart.
    double last = 0;
    uint32_t last_seq = 0;
    for (int i = 0; i < 8; i++) {
        struct buf *next = i % 2 ? &a : &b;
        struct drm_mode_crtc_page_flip pf = {.crtc_id = crtc, .fb_id = next->fb, .flags = 1, .user_data = 100 + i};
        if (ioctl(fd, DRM_IOCTL_MODE_PAGE_FLIP, &pf)) die("PAGE_FLIP");
        struct drm_event_vblank e = event(fd);
        CHECK(e.type == 2 && e.user_data == (uint64_t)(100 + i) && e.crtc_id == crtc, "flip event %u %llu", e.type,
              (unsigned long long)e.user_data);
        double t = e.tv_sec + e.tv_usec / 1e6;
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        double tn = now.tv_sec + now.tv_nsec / 1e9;
        CHECK(t <= tn + 0.001 && t > tn - 1.0, "event time %f vs CLOCK_MONOTONIC %f", t, tn);
        if (i) {
            CHECK(t - last >= 0.015 && e.sequence > last_seq, "flips %f s apart, seq %u after %u", t - last, e.sequence, last_seq);
        }
        last = t;
        last_seq = e.sequence;
    }
    printf("8 flips, events a vblank apart\n");

    // WAIT_VBLANK: two vblanks from now, blocking; then one as an event.
    union drm_wait_vblank vb = {.request = {.type = 1, .sequence = 2}}; // RELATIVE
    if (ioctl(fd, DRM_IOCTL_WAIT_VBLANK, &vb)) die("WAIT_VBLANK");
    CHECK(vb.reply.sequence >= last_seq + 2, "vblank %u after %u", vb.reply.sequence, last_seq);
    union drm_wait_vblank ve = {.request = {.type = 1 | 0x4000000, .sequence = 1, .signal = 77}};
    if (ioctl(fd, DRM_IOCTL_WAIT_VBLANK, &ve)) die("WAIT_VBLANK event");
    struct drm_event_vblank e = event(fd);
    CHECK(e.type == 1 && e.user_data == 77, "vblank event %u", e.type);
    printf("vblanks ok\n");

    // Atomic: the planes' properties, and a TEST_ONLY flip.
    struct drm_set_client_cap cc = {.capability = 3, .value = 1}; // DRM_CLIENT_CAP_ATOMIC
    if (ioctl(fd, DRM_IOCTL_SET_CLIENT_CAP, &cc)) die("CLIENT_CAP_ATOMIC");
    // Plane ids follow the CRTC, connector and encoder here; find the
    // primary as the plane whose FB_ID shows the current framebuffer.
    uint32_t plane = 0;
    for (uint32_t id = 1; id < 64 && !plane; id++) {
        uint32_t ids[32];
        uint64_t vals[32];
        struct drm_mode_obj_get_properties op = {
            .props_ptr = (uintptr_t)ids, .prop_values_ptr = (uintptr_t)vals, .count_props = 32, .obj_id = id, .obj_type = 0xeeeeeeee};
        if (ioctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &op) == 0) plane = id;
    }
    CHECK(plane, "no plane");
    uint32_t fb_prop = prop_id(fd, plane, 0xeeeeeeee, "FB_ID");
    uint32_t objs[] = {plane}, counts[] = {1}, props[] = {fb_prop};
    uint64_t values[] = {b.fb};
    struct drm_mode_atomic at = {.flags = 0x100, .count_objs = 1, .objs_ptr = (uintptr_t)objs, .count_props_ptr = (uintptr_t)counts,
                                 .props_ptr = (uintptr_t)props, .prop_values_ptr = (uintptr_t)values};
    if (ioctl(fd, DRM_IOCTL_MODE_ATOMIC, &at)) die("ATOMIC TEST_ONLY");
    printf("atomic ok\n");

    // The picture to look at: top half green, bottom half white.
    struct buf *shown = &a; // the eighth flip went back to `a`
    fill(shown, w, 0, h / 2, 0x0000ff00);
    fill(shown, w, h / 2, h, 0x00ffffff);
    struct drm_mode_fb_dirty_cmd d = {.fb_id = shown->fb};
    if (ioctl(fd, DRM_IOCTL_MODE_DIRTYFB, &d)) die("DIRTYFB");
    printf("READY\n");

    int kbd = open("/dev/input/event0", O_RDONLY | O_CLOEXEC);
    if (kbd < 0) die("open /dev/input/event0");
    for (;;) {
        struct input_event ev;
        ssize_t n = read(kbd, &ev, sizeof ev);
        CHECK(n == (ssize_t)sizeof ev, "read an input event: %zd", n);
        if (ev.type == 1 && ev.code == 30 && ev.value == 1) break; // KEY_A down
    }
    fill(shown, w, 0, h, 0x000000ff);
    struct drm_clip_rect clip = {0, 0, w, h};
    d.num_clips = 1;
    d.clips_ptr = (uintptr_t)&clip;
    if (ioctl(fd, DRM_IOCTL_MODE_DIRTYFB, &d)) die("DIRTYFB 2");
    printf("PASS\n");
    // Stay up long enough for the picture to be seen.
    sleep(1);
    return 0;
}
