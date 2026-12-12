// Registers across a snapshot (tests/snapshot.rs): a thread computes with
// its integer, flag, floating-point and vector registers live, rounding
// upward, and re-reading its thread-local variables, while the snapshot is
// taken. It repeats one fixed computation until told to stop and counts the
// rounds whose result differs from the first's: restored on any backend, a
// register, the rounding mode or the thread pointer not carried over shows
// as a mismatch (or a crash). The output doesn't depend on how many rounds
// ran.
#include <fenv.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>

typedef double v2d __attribute__((vector_size(16)));

static __thread unsigned long tls_word = 0x5eed;
static volatile int started, stop;
static double ref_f;
static unsigned long ref_i;
static long mismatches;

__attribute__((noinline)) static unsigned long tls_read(void) {
    __asm__ volatile("" ::: "memory");
    return tls_word;
}

__attribute__((noinline)) static void round_of(double *f, unsigned long *h) {
    v2d a = {1.0, 0.5}, b = {0.25, 3.0};
    const v2d k = {1.0000001, 0.9999999}, e = {1e-9, 1e-12};
    double s = 1.0;
    unsigned long x = tls_read();
    for (long i = 0; i < 200000; i++) {
        a = a * k + b / (a + 3.0);
        b = b + e * a;
        s = s / 3.0 + a[0] * 1e-3;
        x = x * 2862933555777941757UL + (unsigned long)i;
        if (x & 1)
            x ^= tls_read();
        else
            x += (unsigned long)(s * 1000.0);
    }
    *f = a[0] + a[1] + b[0] + b[1] + s;
    *h = x;
}

static void *spin(void *arg) {
    (void)arg;
    fesetround(FE_UPWARD);
    tls_word += 17;
    round_of(&ref_f, &ref_i);
    started = 1;
    while (!stop) {
        double f;
        unsigned long h;
        round_of(&f, &h);
        if (f != ref_f || h != ref_i || tls_read() != 0x5eed + 17 || fegetround() != FE_UPWARD)
            mismatches++;
    }
    return 0;
}

int main(void) {
    pthread_t t;
    pthread_create(&t, 0, spin, 0);
    while (!started) {
        struct timespec w = {0, 1000 * 1000};
        nanosleep(&w, 0);
    }
    printf("ready\n");
    fflush(stdout);
    struct timespec req = {0, 300 * 1000 * 1000};
    nanosleep(&req, 0);
    stop = 1;
    pthread_join(t, 0);
    printf("mismatches: %ld, tls: %lx\n", mismatches, tls_read());
    printf("f=%.17g h=%lx\n", ref_f, ref_i);
    return 0;
}
