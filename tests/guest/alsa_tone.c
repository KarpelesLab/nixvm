// An ALSA client with no alsa-lib: raw ioctls on /dev/snd, as alsa-lib's
// hw plugin makes them, through the kernel's own <sound/asound.h> (so a
// 32-bit build, with either time_t, checks the compat layouts).
//
// * The control device: its version, the card's info, the mixer's four
//   elements (read, written, read back, an event for the change) and the
//   PCM device.
// * Playback, read/write access: refines the whole configuration space
//   and checks what the device offers, sets S16_LE stereo 48 kHz (480-frame
//   periods, 4 of them), writes tone A (one second, every frame non-zero)
//   with blocking WRITEI, checking STATUS (running, timestamps moving,
//   the trigger time) and SYNC_PTR on the way, drains, and checks the
//   second took a second, and that the stream's period timer
//   (/dev/snd/timer) ticked for each of its 100 periods.
// * An underrun: one period with start threshold 1, then nothing: XRUN
//   and EPIPE.
// * Playback, mmap access: the status and control records don't map, the
//   buffer does; tone B (half a second) written into it, committed with
//   SYNC_PTR, started and drained.
// * Capture: S16_LE mono 16 kHz; 0.2 s of silence with nothing sent, then
//   prints CAPTURE and reads until it has seen what the host sends (every
//   sample a multiple of 7, non-zero).
//
// nixvm's tests/sound.rs runs it with a sound card and checks tones A and
// B arrive bit-exact through the card's AudioOut, in order, and feeds the
// capture through its AudioIn. It runs on Linux with snd-dummy too
// (modprobe snd-dummy; it is card 0 there only without other cards), but
// that card's names and limits differ: run it on nixvm.
#include <errno.h>
#include <fcntl.h>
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

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static void sleep_ms(int ms) {
    struct timespec t = {ms / 1000, (ms % 1000) * 1000000L};
    nanosleep(&t, NULL);
}

static struct snd_mask *mask(struct snd_pcm_hw_params *p, int k) {
    return &p->masks[k - SNDRV_PCM_HW_PARAM_FIRST_MASK];
}
static struct snd_interval *ival(struct snd_pcm_hw_params *p, int k) {
    return &p->intervals[k - SNDRV_PCM_HW_PARAM_FIRST_INTERVAL];
}
static int mask_test(struct snd_mask *m, unsigned b) {
    return (m->bits[b / 32] >> (b % 32)) & 1;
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

// Tone A: frame i of a second at 48 kHz, every sample odd (never 0).
static int16_t tone_a(int i, int ch) {
    int16_t v = (int16_t)(((i % 1000) - 500) * 50 + 1);
    return ch ? (int16_t)-v : v;
}
// Tone B: half a second.
static int16_t tone_b(int i, int ch) {
    int16_t v = (int16_t)(((i % 500) - 250) * 100 + 3);
    return ch ? (int16_t)(v / 2 | 1) : v;
}

// S16 stereo 48 kHz, `access`, 480-frame periods, 4 of them.
static void setup(int fd, int access, snd_pcm_uframes_t *boundary, unsigned start) {
    struct snd_pcm_hw_params p;
    any(&p);
    only_mask(&p, SNDRV_PCM_HW_PARAM_ACCESS, access);
    only_mask(&p, SNDRV_PCM_HW_PARAM_FORMAT, SNDRV_PCM_FORMAT_S16_LE);
    only(&p, SNDRV_PCM_HW_PARAM_CHANNELS, 2);
    only(&p, SNDRV_PCM_HW_PARAM_RATE, 48000);
    only(&p, SNDRV_PCM_HW_PARAM_PERIOD_SIZE, 480);
    only(&p, SNDRV_PCM_HW_PARAM_PERIODS, 4);
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_HW_REFINE, &p) == 0);
    CHECK(ival(&p, SNDRV_PCM_HW_PARAM_BUFFER_SIZE)->min == 1920);
    CHECK(ival(&p, SNDRV_PCM_HW_PARAM_PERIOD_TIME)->min == 10000);
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_HW_PARAMS, &p) == 0);
    CHECK(ival(&p, SNDRV_PCM_HW_PARAM_BUFFER_SIZE)->min == 1920 &&
          ival(&p, SNDRV_PCM_HW_PARAM_BUFFER_SIZE)->max == 1920);
    CHECK(ival(&p, SNDRV_PCM_HW_PARAM_BUFFER_BYTES)->min == 7680);
    CHECK(p.msbits == 16 && p.rate_num == 48000 && p.rate_den == 1);
    CHECK(p.info & SNDRV_PCM_INFO_MMAP);

    struct snd_pcm_sw_params sw;
    memset(&sw, 0, sizeof(sw));
    sw.tstamp_mode = SNDRV_PCM_TSTAMP_ENABLE;
    sw.period_step = 1;
    sw.avail_min = 480;
    sw.start_threshold = start;
    sw.stop_threshold = 1920;
    sw.proto = SNDRV_PCM_VERSION;
    sw.tstamp_type = SNDRV_PCM_TSTAMP_TYPE_MONOTONIC;
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_SW_PARAMS, &sw) == 0);
    CHECK(sw.boundary >= 1920 && sw.boundary % 1920 == 0);
    *boundary = sw.boundary;
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) == 0);
}

static void control(void) {
    int fd = open("/dev/snd/controlC0", O_RDWR);
    CHECK(fd >= 0);
    int ver = 0;
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_PVERSION, &ver) == 0);
    CHECK(SNDRV_PROTOCOL_MAJOR(ver) == 2);
    struct snd_ctl_card_info info;
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_CARD_INFO, &info) == 0);
    CHECK(info.card == 0 && !strcmp((char *)info.driver, "nixvm"));

    struct snd_ctl_elem_id ids[8];
    struct snd_ctl_elem_list list;
    memset(&list, 0, sizeof(list));
    list.space = 8;
    list.pids = ids;
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_ELEM_LIST, &list) == 0);
    CHECK(list.count == 4 && list.used == 4);
    CHECK(!strcmp((char *)ids[0].name, "Master Playback Volume"));

    struct snd_ctl_elem_info ei;
    memset(&ei, 0, sizeof(ei));
    ei.id.iface = SNDRV_CTL_ELEM_IFACE_MIXER;
    strcpy((char *)ei.id.name, "Master Playback Volume");
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_ELEM_INFO, &ei) == 0);
    CHECK(ei.id.numid == 1 && ei.type == SNDRV_CTL_ELEM_TYPE_INTEGER && ei.count == 2);
    CHECK(ei.value.integer.min == 0 && ei.value.integer.max == 100);

    int on = 1;
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_SUBSCRIBE_EVENTS, &on) == 0);
    struct snd_ctl_elem_value v;
    memset(&v, 0, sizeof(v));
    v.id.numid = 3; // Capture Volume
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_ELEM_READ, &v) == 0);
    CHECK(v.value.integer.value[0] == 100 && v.value.integer.value[1] == 100);
    CHECK(!strcmp((char *)v.id.name, "Capture Volume"));
    v.value.integer.value[1] = 40;
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_ELEM_WRITE, &v) == 0);
    v.value.integer.value[1] = 0;
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_ELEM_READ, &v) == 0);
    CHECK(v.value.integer.value[1] == 40);
    struct snd_ctl_event ev;
    CHECK(read(fd, &ev, sizeof(ev)) == sizeof(ev));
    CHECK(ev.type == SNDRV_CTL_EVENT_ELEM && ev.data.elem.id.numid == 3);
    v.value.integer.value[1] = 100;
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_ELEM_WRITE, &v) == 0);

    int dev = -1;
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_PCM_NEXT_DEVICE, &dev) == 0 && dev == 0);
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_PCM_NEXT_DEVICE, &dev) == 0 && dev == -1);
    struct snd_pcm_info pi;
    memset(&pi, 0, sizeof(pi));
    pi.stream = SNDRV_PCM_STREAM_CAPTURE;
    CHECK(ioctl(fd, SNDRV_CTL_IOCTL_PCM_INFO, &pi) == 0);
    CHECK(pi.subdevices_count == 1 && !strcmp((char *)pi.name, "nixvm PCM"));
    close(fd);
    printf("control ok\n");
}

static int16_t buf[1920 * 2];

static void rw_playback(int fd) {
    snd_pcm_uframes_t boundary;
    // Everything the device can do.
    struct snd_pcm_hw_params p;
    any(&p);
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_HW_REFINE, &p) == 0);
    CHECK(mask_test(mask(&p, SNDRV_PCM_HW_PARAM_FORMAT), SNDRV_PCM_FORMAT_S16_LE));
    CHECK(mask_test(mask(&p, SNDRV_PCM_HW_PARAM_FORMAT), SNDRV_PCM_FORMAT_FLOAT_LE));
    CHECK(mask_test(mask(&p, SNDRV_PCM_HW_PARAM_FORMAT), SNDRV_PCM_FORMAT_U8));
    CHECK(mask_test(mask(&p, SNDRV_PCM_HW_PARAM_ACCESS), SNDRV_PCM_ACCESS_MMAP_INTERLEAVED));
    CHECK(ival(&p, SNDRV_PCM_HW_PARAM_RATE)->min == 8000 &&
          ival(&p, SNDRV_PCM_HW_PARAM_RATE)->max == 192000);
    CHECK(ival(&p, SNDRV_PCM_HW_PARAM_CHANNELS)->min == 1 &&
          ival(&p, SNDRV_PCM_HW_PARAM_CHANNELS)->max == 8);

    setup(fd, SNDRV_PCM_ACCESS_RW_INTERLEAVED, &boundary, 1920);
    struct snd_pcm_status st;
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_STATUS, &st) == 0);
    CHECK(st.state == SNDRV_PCM_STATE_PREPARED && st.avail == 1920);
    // The stream's period timer, as alsa-lib opens it for period events.
    int timer = open("/dev/snd/timer", O_RDONLY | O_NONBLOCK);
    CHECK(timer >= 0);
    int tread = 1;
    CHECK(ioctl(timer, SNDRV_TIMER_IOCTL_TREAD, &tread) == 0);
    struct snd_timer_select sel;
    memset(&sel, 0, sizeof(sel));
    sel.id.dev_class = SNDRV_TIMER_CLASS_GLOBAL;
    CHECK(ioctl(timer, SNDRV_TIMER_IOCTL_SELECT, &sel) < 0 && errno == ENODEV);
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
    struct snd_timer_info ti;
    CHECK(ioctl(timer, SNDRV_TIMER_IOCTL_INFO, &ti) == 0);
    CHECK(ti.resolution == 10000000);

    double t0 = now();
    int done = 0, statuses = 0;
    struct timespec last = {0, 0};
    while (done < 48000) {
        int n = 48000 - done < 960 ? 48000 - done : 960;
        for (int i = 0; i < n; i++) {
            buf[2 * i] = tone_a(done + i, 0);
            buf[2 * i + 1] = tone_a(done + i, 1);
        }
        struct snd_xferi x = {.buf = buf, .frames = n};
        int r = ioctl(fd, SNDRV_PCM_IOCTL_WRITEI_FRAMES, &x);
        CHECK(r == 0 && x.result > 0 && x.result <= n);
        done += x.result;
        if (done > 4800 && statuses < 5) {
            CHECK(ioctl(fd, SNDRV_PCM_IOCTL_STATUS, &st) == 0);
            CHECK(st.state == SNDRV_PCM_STATE_RUNNING);
            CHECK(st.trigger_tstamp.tv_sec || st.trigger_tstamp.tv_nsec);
            CHECK(st.tstamp.tv_sec > last.tv_sec ||
                  (st.tstamp.tv_sec == last.tv_sec && st.tstamp.tv_nsec > last.tv_nsec));
            last = st.tstamp;
            CHECK(st.appl_ptr == (snd_pcm_uframes_t)done % boundary);
            CHECK(st.delay > 0 && st.delay <= 1920 && st.avail <= 1920);
            struct snd_pcm_sync_ptr sp;
            memset(&sp, 0, sizeof(sp));
            sp.flags = SNDRV_PCM_SYNC_PTR_HWSYNC | SNDRV_PCM_SYNC_PTR_APPL |
                       SNDRV_PCM_SYNC_PTR_AVAIL_MIN;
            CHECK(ioctl(fd, SNDRV_PCM_IOCTL_SYNC_PTR, &sp) == 0);
            CHECK(sp.s.status.state == SNDRV_PCM_STATE_RUNNING);
            CHECK(sp.c.control.appl_ptr == (snd_pcm_uframes_t)done);
            CHECK(sp.c.control.avail_min == 480);
            CHECK(sp.s.status.hw_ptr <= (snd_pcm_uframes_t)done);
            statuses++;
        }
    }
    CHECK(statuses == 5);
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_DRAIN) == 0);
    double took = now() - t0;
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_STATUS, &st) == 0);
    CHECK(st.state == SNDRV_PCM_STATE_SETUP);
    CHECK(st.hw_ptr == 48000 && st.appl_ptr == 48000);
    printf("tone A took %.3f s\n", took);
    CHECK(took > 0.95 && took < 3.0);
    // A tick for each of the second's 100 periods.
    unsigned ticks = 0;
    struct snd_timer_tread ev;
    while (read(timer, &ev, sizeof(ev)) == sizeof(ev)) {
        CHECK(ev.event == SNDRV_TIMER_EVENT_TICK);
        ticks += ev.val;
    }
    CHECK(errno == EAGAIN);
    printf("%u period ticks\n", ticks);
    CHECK(ticks == 100);
    close(timer);
}

static void underrun(int fd) {
    snd_pcm_uframes_t boundary;
    setup(fd, SNDRV_PCM_ACCESS_RW_INTERLEAVED, &boundary, 1);
    memset(buf, 0, sizeof(buf));
    struct snd_xferi x = {.buf = buf, .frames = 480};
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_WRITEI_FRAMES, &x) == 0 && x.result == 480);
    sleep_ms(100);
    struct snd_pcm_status st;
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_STATUS, &st) == 0);
    CHECK(st.state == SNDRV_PCM_STATE_XRUN);
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_WRITEI_FRAMES, &x) < 0 && errno == EPIPE);
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_HWSYNC) < 0 && errno == EPIPE);
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_DROP) == 0);
    printf("underrun ok\n");
}

static void mmap_playback(int fd) {
    snd_pcm_uframes_t boundary;
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_HW_FREE) == 0);
    setup(fd, SNDRV_PCM_ACCESS_MMAP_INTERLEAVED, &boundary, ~0u);
    long page = sysconf(_SC_PAGESIZE);
    CHECK(mmap(NULL, page, PROT_READ, MAP_SHARED, fd, SNDRV_PCM_MMAP_OFFSET_STATUS) ==
          MAP_FAILED);
    struct snd_pcm_channel_info ci = {.channel = 1};
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_CHANNEL_INFO, &ci) == 0);
    CHECK(ci.offset == 0 && ci.first == 16 && ci.step == 32);
    int16_t *ring = mmap(NULL, 7680, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(ring != MAP_FAILED);
    snd_pcm_uframes_t appl = 0;
    int started = 0;
    while (appl < 24000) {
        struct snd_pcm_sync_ptr sp;
        memset(&sp, 0, sizeof(sp));
        sp.flags = SNDRV_PCM_SYNC_PTR_HWSYNC | SNDRV_PCM_SYNC_PTR_APPL |
                   SNDRV_PCM_SYNC_PTR_AVAIL_MIN;
        CHECK(ioctl(fd, SNDRV_PCM_IOCTL_SYNC_PTR, &sp) == 0);
        snd_pcm_uframes_t hw = sp.s.status.hw_ptr;
        snd_pcm_uframes_t avail = hw + 1920 - appl;
        if (avail > 24000 - appl)
            avail = 24000 - appl;
        if (avail < 240 && appl + avail < 24000) {
            sleep_ms(2);
            continue;
        }
        for (snd_pcm_uframes_t i = 0; i < avail; i++) {
            int f = (int)(appl + i);
            ring[(f % 1920) * 2] = tone_b(f, 0);
            ring[(f % 1920) * 2 + 1] = tone_b(f, 1);
        }
        appl += avail;
        memset(&sp, 0, sizeof(sp));
        sp.flags = SNDRV_PCM_SYNC_PTR_AVAIL_MIN;
        sp.c.control.appl_ptr = appl % boundary;
        CHECK(ioctl(fd, SNDRV_PCM_IOCTL_SYNC_PTR, &sp) == 0);
        CHECK(sp.c.control.appl_ptr == appl % boundary);
        if (!started) {
            CHECK(ioctl(fd, SNDRV_PCM_IOCTL_START) == 0);
            started = 1;
        }
    }
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_DRAIN) == 0);
    munmap(ring, 7680);
    printf("tone B ok\n");
}

static void capture(void) {
    int fd = open("/dev/snd/pcmC0D0c", O_RDWR);
    CHECK(fd >= 0);
    struct snd_pcm_hw_params p;
    any(&p);
    only_mask(&p, SNDRV_PCM_HW_PARAM_ACCESS, SNDRV_PCM_ACCESS_RW_INTERLEAVED);
    only_mask(&p, SNDRV_PCM_HW_PARAM_FORMAT, SNDRV_PCM_FORMAT_S16_LE);
    only(&p, SNDRV_PCM_HW_PARAM_CHANNELS, 1);
    only(&p, SNDRV_PCM_HW_PARAM_RATE, 16000);
    only(&p, SNDRV_PCM_HW_PARAM_PERIOD_SIZE, 160);
    only(&p, SNDRV_PCM_HW_PARAM_PERIODS, 16);
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_HW_PARAMS, &p) == 0);
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) == 0);
    // Nothing sent: silence, in real time.
    double t0 = now();
    int got = 0;
    while (got < 3200) {
        struct snd_xferi x = {.buf = buf, .frames = 3200 - got > 1600 ? 1600 : 3200 - got};
        CHECK(ioctl(fd, SNDRV_PCM_IOCTL_READI_FRAMES, &x) == 0 && x.result > 0);
        for (int i = 0; i < x.result; i++)
            CHECK(buf[i] == 0);
        got += x.result;
    }
    double took = now() - t0;
    printf("0.2 s of silence took %.3f s\n", took);
    CHECK(took > 0.15);
    // Now the host's.
    printf("CAPTURE\n");
    fflush(stdout);
    int seen = 0;
    t0 = now();
    while (seen < 1000) {
        CHECK(now() - t0 < 30);
        struct snd_xferi x = {.buf = buf, .frames = 800};
        int r = ioctl(fd, SNDRV_PCM_IOCTL_READI_FRAMES, &x);
        if (r < 0 && errno == EPIPE) {
            CHECK(ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) == 0);
            continue;
        }
        CHECK(r == 0);
        for (int i = 0; i < x.result; i++) {
            CHECK(buf[i] % 7 == 0);
            seen += buf[i] != 0;
        }
    }
    close(fd);
    printf("capture ok\n");
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    control();
    int fd = open("/dev/snd/pcmC0D0p", O_RDWR);
    CHECK(fd >= 0);
    CHECK(open("/dev/snd/pcmC0D0p", O_RDWR | O_NONBLOCK) < 0 && errno == EBUSY);
    int ver = 0;
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_PVERSION, &ver) == 0 && SNDRV_PROTOCOL_MAJOR(ver) == 2);
    struct snd_pcm_info info;
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_INFO, &info) == 0);
    CHECK(info.stream == SNDRV_PCM_STREAM_PLAYBACK && info.card == 0);
    int tt = SNDRV_PCM_TSTAMP_TYPE_MONOTONIC;
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_TTSTAMP, &tt) == 0);
    int user = SNDRV_PCM_VERSION;
    CHECK(ioctl(fd, SNDRV_PCM_IOCTL_USER_PVERSION, &user) == 0);
    rw_playback(fd);
    underrun(fd);
    mmap_playback(fd);
    close(fd);
    capture();
    printf("PASS\n");
    return 0;
}
