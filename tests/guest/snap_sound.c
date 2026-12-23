// A sound card in use across a snapshot: raw ALSA ioctls on /dev/snd (no
// alsa-lib), as alsa-lib's hw plugin makes them.
//
// Held when it prints `ready`:
// * the mixer: playback volume 100/50, the capture switch off on the left,
//   capture volume 30/80;
// * a control descriptor subscribed to events, three of them not read yet;
//   another one a thread is blocked reading;
// * the playback stream, S16 stereo 48 kHz with a one-second buffer of 20
//   periods, mapped and running, 0.2 s of a 2 s tone played, a second of
//   it queued in the buffer, the descriptor held twice (`dup`);
// * that stream's period timer, started, its ticks not read;
// * the capture stream, S16 mono 16 kHz, set up and prepared.
//
// It goes on writing the tone into the mapped buffer (waiting in `poll`)
// while the snapshot is taken wherever that falls, drains, and checks:
// nothing underran, the start time never moved, the pointers and their
// timestamps never went back, the tone took its two seconds, the timer
// ticked once for each of the 40 periods, the events and the mixer values
// are the ones left, the waiting reader gets the next event, the capture
// stream is as it was set up and records in real time, and the streams
// are busy until every descriptor on them is closed.
//
// tests/snapshot.rs listens to the card before the snapshot and to the
// restored one after: every frame of the tone, once, in order, the right
// channel at half volume.
//
// On Linux it needs a card 0 with those four mixer elements and limits
// (nixvm's): run it on nixvm.
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <sound/asound.h>

#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            printf("FAIL %s:%d: %s (errno %d)\n", __FILE__, __LINE__, #c, errno); \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

enum { RATE = 48000, PERIOD = 2400, PERIODS = 20, BUFFER = PERIOD * PERIODS, TOTAL = 96000 };

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static struct snd_mask *mask(struct snd_pcm_hw_params *p, int k) {
    return &p->masks[k - SNDRV_PCM_HW_PARAM_FIRST_MASK];
}
static struct snd_interval *ival(struct snd_pcm_hw_params *p, int k) {
    return &p->intervals[k - SNDRV_PCM_HW_PARAM_FIRST_INTERVAL];
}

static void any(struct snd_pcm_hw_params *p) {
    memset(p, 0, sizeof(*p));
    for (int k = 0; k < 3; k++)
        memset(p->masks[k].bits, 0xff, sizeof(p->masks[k].bits));
    for (int k = 0; k < 12; k++)
        p->intervals[k].max = ~0u;
    p->rmask = ~0u;
}

static void only_mask(struct snd_pcm_hw_params *p, int k, unsigned b) {
    struct snd_mask *m = mask(p, k);
    memset(m->bits, 0, sizeof(m->bits));
    m->bits[b / 32] = 1u << (b % 32);
}

static void only(struct snd_pcm_hw_params *p, int k, unsigned v) {
    struct snd_interval *i = ival(p, k);
    i->min = i->max = v;
    i->openmin = i->openmax = 0;
    i->integer = 1;
}

static void hw(int fd, int access, unsigned channels, unsigned rate, unsigned period,
               unsigned periods) {
    struct snd_pcm_hw_params p;
    any(&p);
    only_mask(&p, SNDRV_PCM_HW_PARAM_ACCESS, access);
    only_mask(&p, SNDRV_PCM_HW_PARAM_FORMAT, SNDRV_PCM_FORMAT_S16_LE);
    only(&p, SNDRV_PCM_HW_PARAM_CHANNELS, channels);
    only(&p, SNDRV_PCM_HW_PARAM_RATE, rate);
    only(&p, SNDRV_PCM_HW_PARAM_PERIOD_SIZE, period);
    only(&p, SNDRV_PCM_HW_PARAM_PERIODS, periods);
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_HW_PARAMS, &p) == 0);
}

static snd_pcm_uframes_t sw(int fd, unsigned avail_min, unsigned start, unsigned stop) {
    struct snd_pcm_sw_params s;
    memset(&s, 0, sizeof(s));
    s.tstamp_mode = SNDRV_PCM_TSTAMP_ENABLE;
    s.period_step = 1;
    s.avail_min = avail_min;
    s.start_threshold = start;
    s.stop_threshold = stop;
    s.proto = SNDRV_PCM_VERSION;
    s.tstamp_type = SNDRV_PCM_TSTAMP_TYPE_MONOTONIC;
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_SW_PARAMS, &s) == 0);
    return s.boundary;
}

// The tone: frame i, every sample non-zero, the right channel even (so
// half volume is exact).
static int16_t tone(int i, int ch) {
    if (ch)
        return (int16_t)(((i % 500) - 250) * 100 + 2);
    return (int16_t)(((i % 1000) - 500) * 50 + 1);
}

static void set(int ctl, unsigned numid, long l, long r) {
    struct snd_ctl_elem_value v;
    memset(&v, 0, sizeof(v));
    v.id.numid = numid;
    v.value.integer.value[0] = l;
    v.value.integer.value[1] = r;
    CHECK(ioctl(ctl, SNDRV_CTL_IOCTL_ELEM_WRITE, &v) >= 0);
}

static void get(int ctl, unsigned numid, long *l, long *r) {
    struct snd_ctl_elem_value v;
    memset(&v, 0, sizeof(v));
    v.id.numid = numid;
    CHECK(ioctl(ctl, SNDRV_CTL_IOCTL_ELEM_READ, &v) == 0);
    *l = v.value.integer.value[0];
    *r = v.value.integer.value[1];
}

static int waiter_fd;
static unsigned waiter_got;

static void *waiter(void *arg) {
    struct snd_ctl_event ev;
    (void)arg;
    CHECK(read(waiter_fd, &ev, sizeof(ev)) == sizeof(ev));
    CHECK(ev.type == SNDRV_CTL_EVENT_ELEM);
    waiter_got = ev.data.elem.id.numid;
    return NULL;
}

static int later(const struct timespec *a, const struct timespec *b) {
    return a->tv_sec > b->tv_sec || (a->tv_sec == b->tv_sec && a->tv_nsec >= b->tv_nsec);
}

// What the write loop watches.
static int pcm;
static int16_t *ring;
static snd_pcm_uframes_t boundary, appl;
static int started, moved, back;
static struct timespec trigger, last_stamp;
static snd_pcm_uframes_t last_hw;

// Write the tone into the mapped buffer until `upto` frames are in (as
// alsa-lib's mmap writes go: the pointers through SYNC_PTR, waiting in
// poll for room).
static void pump(snd_pcm_uframes_t upto) {
    while (appl < upto) {
        struct snd_pcm_sync_ptr sp;
        memset(&sp, 0, sizeof(sp));
        sp.flags = SNDRV_PCM_SYNC_PTR_HWSYNC | SNDRV_PCM_SYNC_PTR_APPL |
                   SNDRV_PCM_SYNC_PTR_AVAIL_MIN;
        CHECK(ioctl(pcm, SNDRV_PCM_IOCTL_SYNC_PTR, &sp) == 0);
        CHECK(sp.s.status.state == (started ? SNDRV_PCM_STATE_RUNNING : SNDRV_PCM_STATE_PREPARED));
        CHECK(sp.c.control.appl_ptr == appl % boundary && sp.c.control.avail_min == PERIOD);
        snd_pcm_uframes_t hwp = sp.s.status.hw_ptr;
        CHECK(hwp <= appl);
        struct snd_pcm_status st;
        CHECK(ioctl(pcm, SNDRV_PCM_IOCTL_STATUS, &st) == 0);
        back += hwp < last_hw || st.hw_ptr < hwp || !later(&st.tstamp, &last_stamp);
        last_hw = st.hw_ptr;
        last_stamp = st.tstamp;
        if (started)
            moved += st.trigger_tstamp.tv_sec != trigger.tv_sec ||
                     st.trigger_tstamp.tv_nsec != trigger.tv_nsec;
        // A period's room at a time (the stream's avail_min), but for
        // the tone's end.
        snd_pcm_uframes_t room = hwp + BUFFER - appl;
        if (room < PERIOD && room < upto - appl) {
            struct pollfd p = {.fd = pcm, .events = POLLOUT};
            CHECK(poll(&p, 1, 5000) == 1 && (p.revents & POLLOUT));
            continue;
        }
        if (room > upto - appl)
            room = upto - appl;
        for (snd_pcm_uframes_t i = 0; i < room; i++) {
            int f = (int)(appl + i);
            ring[(f % BUFFER) * 2] = tone(f, 0);
            ring[(f % BUFFER) * 2 + 1] = tone(f, 1);
        }
        appl += room;
        memset(&sp, 0, sizeof(sp));
        sp.flags = SNDRV_PCM_SYNC_PTR_AVAIL_MIN;
        sp.c.control.appl_ptr = appl % boundary;
        CHECK(ioctl(pcm, SNDRV_PCM_IOCTL_SYNC_PTR, &sp) == 0);
        if (!started && appl >= BUFFER) {
            CHECK(ioctl(pcm, SNDRV_PCM_IOCTL_START) == 0);
            struct snd_pcm_status st;
            CHECK(ioctl(pcm, SNDRV_PCM_IOCTL_STATUS, &st) == 0);
            CHECK(st.state == SNDRV_PCM_STATE_RUNNING);
            trigger = st.trigger_tstamp;
            CHECK(trigger.tv_sec || trigger.tv_nsec);
            started = 1;
        }
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);

    // The mixer, with a subscriber that doesn't read yet.
    int ctl = open("/dev/snd/controlC0", O_RDWR | O_NONBLOCK);
    CHECK(ctl >= 0);
    int on = 1;
    CHECK(ioctl(ctl, SNDRV_CTL_IOCTL_SUBSCRIBE_EVENTS, &on) == 0);
    set(ctl, 1, 100, 50); // Master Playback Volume
    set(ctl, 4, 0, 1);    // Capture Switch
    set(ctl, 3, 30, 80);  // Capture Volume
    // And one a thread waits on, subscribed from here on.
    waiter_fd = open("/dev/snd/controlC0", O_RDWR);
    CHECK(waiter_fd >= 0);
    CHECK(ioctl(waiter_fd, SNDRV_CTL_IOCTL_SUBSCRIBE_EVENTS, &on) == 0);
    pthread_t th;
    CHECK(pthread_create(&th, NULL, waiter, NULL) == 0);

    // Playback through the mapped buffer.
    pcm = open("/dev/snd/pcmC0D0p", O_RDWR);
    CHECK(pcm >= 0);
    int tt = SNDRV_PCM_TSTAMP_TYPE_MONOTONIC;
    CHECK(ioctl(pcm, SNDRV_PCM_IOCTL_TTSTAMP, &tt) == 0);
    hw(pcm, SNDRV_PCM_ACCESS_MMAP_INTERLEAVED, 2, RATE, PERIOD, PERIODS);
    boundary = sw(pcm, PERIOD, ~0u, BUFFER);
    CHECK(boundary >= BUFFER && boundary % BUFFER == 0);
    CHECK(ioctl(pcm, SNDRV_PCM_IOCTL_PREPARE) == 0);
    ring = mmap(NULL, BUFFER * 4, PROT_READ | PROT_WRITE, MAP_SHARED, pcm, 0);
    CHECK(ring != MAP_FAILED);
    int pcm2 = dup(pcm);
    CHECK(pcm2 >= 0);

    // Its period timer.
    int timer = open("/dev/snd/timer", O_RDONLY | O_NONBLOCK);
    CHECK(timer >= 0);
    int tread = 1;
    CHECK(ioctl(timer, SNDRV_TIMER_IOCTL_TREAD, &tread) == 0);
    struct snd_timer_select sel;
    memset(&sel, 0, sizeof(sel));
    sel.id.dev_class = SNDRV_TIMER_CLASS_PCM;
    sel.id.subdevice = SNDRV_PCM_STREAM_PLAYBACK;
    CHECK(ioctl(timer, SNDRV_TIMER_IOCTL_SELECT, &sel) == 0);
    struct snd_timer_params tp;
    memset(&tp, 0, sizeof(tp));
    tp.flags = SNDRV_TIMER_PSFLG_AUTO;
    tp.ticks = 1;
    tp.filter = 1 << SNDRV_TIMER_EVENT_TICK;
    CHECK(ioctl(timer, SNDRV_TIMER_IOCTL_PARAMS, &tp) == 0);
    CHECK(ioctl(timer, SNDRV_TIMER_IOCTL_START) == 0);

    // Capture, set up and left prepared.
    int cap = open("/dev/snd/pcmC0D0c", O_RDWR);
    CHECK(cap >= 0);
    CHECK(ioctl(cap, SNDRV_PCM_IOCTL_TTSTAMP, &tt) == 0);
    hw(cap, SNDRV_PCM_ACCESS_RW_INTERLEAVED, 1, 16000, 160, 100);
    sw(cap, 320, 1, 16000);
    CHECK(ioctl(cap, SNDRV_PCM_IOCTL_PREPARE) == 0);

    // A buffer's worth in, started, and 0.2 s of it played.
    double t0 = now();
    pump(BUFFER + 4 * PERIOD);
    printf("ready\n");

    pump(TOTAL);
    CHECK(close(pcm) == 0);
    CHECK(munmap(ring, BUFFER * 4) == 0);
    CHECK(ioctl(pcm2, SNDRV_PCM_IOCTL_DRAIN) == 0);
    double took = now() - t0;
    struct snd_pcm_status st;
    CHECK(ioctl(pcm2, SNDRV_PCM_IOCTL_STATUS, &st) == 0);
    printf("tone: state %d hw %lu appl %lu, start moved %d, went back %d, in time %d\n",
           (int)st.state, (unsigned long)st.hw_ptr, (unsigned long)st.appl_ptr, moved, back,
           took > 1.9 && took < 10.0);

    // A tick for each period, their times in order.
    unsigned ticks = 0, order = 1;
    struct snd_timer_tread ev;
    struct timespec prev = {0, 0};
    while (read(timer, &ev, sizeof(ev)) == sizeof(ev)) {
        CHECK(ev.event == SNDRV_TIMER_EVENT_TICK);
        order &= later(&ev.tstamp, &prev);
        prev = ev.tstamp;
        ticks += ev.val;
    }
    CHECK(errno == EAGAIN);
    printf("timer: %u ticks, in order %u\n", ticks, order);

    // The events left unread, and the values.
    struct snd_ctl_event evs[4];
    ssize_t n = read(ctl, evs, sizeof(evs));
    CHECK(n == 3 * (ssize_t)sizeof(evs[0]));
    CHECK(read(ctl, evs + 3, sizeof(evs[0])) < 0 && errno == EAGAIN);
    long v[6];
    get(ctl, 1, &v[0], &v[1]);
    get(ctl, 4, &v[2], &v[3]);
    get(ctl, 3, &v[4], &v[5]);
    printf("mixer: events %u %u %u, playback %ld/%ld, capture switch %ld/%ld volume %ld/%ld\n",
           evs[0].data.elem.id.numid, evs[1].data.elem.id.numid, evs[2].data.elem.id.numid, v[0],
           v[1], v[2], v[3], v[4], v[5]);
    set(ctl, 2, 1, 0); // Master Playback Switch
    CHECK(pthread_join(th, NULL) == 0);
    printf("waiter: event %u\n", waiter_got);

    // The capture stream: as set up, then 0.2 s in 0.2 s.
    struct snd_pcm_sync_ptr sp;
    memset(&sp, 0, sizeof(sp));
    sp.flags = SNDRV_PCM_SYNC_PTR_APPL | SNDRV_PCM_SYNC_PTR_AVAIL_MIN;
    CHECK(ioctl(cap, SNDRV_PCM_IOCTL_SYNC_PTR, &sp) == 0);
    char proc[512] = "";
    int pf = open("/proc/asound/card0/pcm0c/sub0/hw_params", O_RDONLY);
    CHECK(pf >= 0 && read(pf, proc, sizeof(proc) - 1) > 0);
    close(pf);
    printf("capture: state %d avail_min %lu, proc %d\n", (int)sp.s.status.state,
           (unsigned long)sp.c.control.avail_min,
           strstr(proc, "rate: 16000 ") != NULL && strstr(proc, "buffer_size: 16000\n"));
    static int16_t in[1600];
    int got = 0, quiet = 1;
    t0 = now();
    while (got < 3200) {
        struct snd_xferi x = {.buf = in, .frames = 3200 - got > 1600 ? 1600 : 3200 - got};
        CHECK(ioctl(cap, SNDRV_PCM_IOCTL_READI_FRAMES, &x) == 0 && x.result > 0);
        for (int i = 0; i < x.result; i++)
            quiet &= in[i] == 0;
        got += x.result;
    }
    took = now() - t0;
    printf("capture: %d frames, quiet %d, in time %d\n", got, quiet, took > 0.15 && took < 5.0);

    // Each stream is its descriptor's until that is closed.
    int busy = open("/dev/snd/pcmC0D0p", O_RDWR | O_NONBLOCK) < 0 && errno == EBUSY;
    busy += open("/dev/snd/pcmC0D0c", O_RDWR | O_NONBLOCK) < 0 && errno == EBUSY;
    CHECK(close(pcm2) == 0 && close(cap) == 0);
    int p2 = open("/dev/snd/pcmC0D0p", O_RDWR | O_NONBLOCK);
    int c2 = open("/dev/snd/pcmC0D0c", O_RDWR | O_NONBLOCK);
    printf("streams: busy %d, free again %d\n", busy, p2 >= 0 && c2 >= 0);
    return 0;
}
