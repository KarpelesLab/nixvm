// libpthread's kernel half (psynch), told what the library's user half
// would tell it: the kernel never reads a lock's words, only the calls'
// arguments. For probe.c and probe_x86.c (their `sys6` and `kv`). What a
// call that would wait is given here is there before it asks, so that one
// thread is enough; threads contending for real locks are pthreads.c's.

#ifdef __aarch64__
// A call of eight arguments (psynch_cvwait's last two are its timeout).
static struct ret sys8(i64 n, i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5, i64 a6, i64 a7) {
    register i64 x16 __asm__("x16") = n;
    register i64 x0 __asm__("x0") = a0;
    register i64 x1 __asm__("x1") = a1;
    register i64 x2 __asm__("x2") = a2;
    register i64 x3 __asm__("x3") = a3;
    register i64 x4 __asm__("x4") = a4;
    register i64 x5 __asm__("x5") = a5;
    register i64 x6 __asm__("x6") = a6;
    register i64 x7 __asm__("x7") = a7;
    i64 c;
    __asm__ volatile("svc #0x80\n\tcset %[c], cs"
                     : "+r"(x0), "+r"(x1), [c] "=r"(c)
                     : "r"(x16), "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x6), "r"(x7)
                     : "memory", "cc");
    struct ret r = {x0, x1, (int)c};
    return r;
}
#endif

// What a psynch call returned, or 10000 and its errno.
static u64 told(struct ret r) { return r.carry ? 10000 + (u64)r.x0 : (u64)(u32)r.x0; }

static void psynch(void) {
    enum {
        rw_longrdlock = 297, rw_downgrade = 299, mutexwait = 301, mutexdrop = 302,
        cvsignal = 304, cvwait = 305, rw_rdlock = 306, rw_wrlock = 307, rw_unlock = 308,
        rw_unlock2 = 309, cvclrprepost = 312,
        // A mutex's options: its policy, and private to the process.
        FIRSTFIT = 0x80 | 0x20, FAIR = 0x40 | 0x20, PRIVATE = 0x20,
    };
    // Where the objects are (the kernel goes by their addresses).
    static u64 obj[16];
    i64 m = (i64)&obj[0];
    // First-fit, the default policy: a drop is kept for whoever waits
    // next, which returns its sequence with K and E.
    kv("mutexdrop", told(sys6(mutexdrop, m, 0x200, 0x100, 0, FIRSTFIT, 0)));
    kv("mutexwait", told(sys6(mutexwait, m, 0x303, 0x100, 0, FIRSTFIT, 0)));
    // Fair-share: the drop is the waiter's that comes after its U.
    m = (i64)&obj[1];
    sys6(mutexdrop, m, 0x503, 0x200, 0, FAIR, 0);
    kv("mutexwait_fair", told(sys6(mutexwait, m, 0x303, 0x200, 0, FAIR, 0)));

    // A read/write lock. An unlock that counted a waiter not here yet is
    // kept (it returns its L); the writer that comes has the lock: one
    // grant, with K and E.
    i64 rw = (i64)&obj[2];
    kv("rw_unlock_kept", told(sys6(rw_unlock, rw, 0x205, 0x100, 0x102, PRIVATE, 0)));
    kv("rw_wrlock", told(sys6(rw_wrlock, rw, 0x205, 0x100, 0x102, PRIVATE, 0)));
    // The same for a reader, and a second reader is let in on its grant
    // (M in what it returns).
    rw = (i64)&obj[3];
    sys6(rw_unlock, rw, 0x201, 0x100, 0x102, PRIVATE, 0);
    kv("rw_rdlock", told(sys6(rw_rdlock, rw, 0x201, 0x100, 0x102, PRIVATE, 0)));
    kv("rw_overlap", told(sys6(rw_rdlock, rw, 0x301, 0x100, 0x200, PRIVATE, 0)));
    // A lock is one kind of object while something of it is kept.
    sys6(rw_unlock, rw, 0x501, 0x300, 0x302, PRIVATE, 0);
    kv("rw_as_mutex", told(sys6(mutexdrop, rw, 0x200, 0x100, 0, FIRSTFIT, 0)));
    // The calls XNU keeps as stubs.
    kv("rw_longrdlock", told(sys6(rw_longrdlock, rw, 0, 0, 0, 0, 0)));
    kv("rw_downgrade", told(sys6(rw_downgrade, rw, 0, 0, 0, 0, 0)));
    kv("rw_unlock2", told(sys6(rw_unlock2, rw, 0, 0, 0, 0, 0)));

    // A condition variable: a signal before the waiter comes is its wake-up
    // (PTHRW_INC for its S word); with S at its place there is no waiter.
    i64 cv = (i64)&obj[4];
    sys6(cvsignal, cv, 0x100, 0, 0, 0, 0);
    kv("cvwait_signaled", told(sys6(cvwait, cv, 0x100, 0x100, 0, 0, 0)));
    kv("cvwait_no_place", told(sys6(cvwait, cv, 0x100ull << 32 | 0x100, 0, 0, 0, 0)));
    kv("cvclrprepost", told(sys6(cvclrprepost, cv, 0x100, 0x100, 0x100, 0, 0)));
#ifdef __aarch64__
    // A wait nobody signals ends at its time; the mutex it named was
    // dropped by the kernel first: its next waiter goes at once.
    cv = (i64)&obj[5];
    m = (i64)&obj[6];
    kv("cvwait_timed", told(sys8(cvwait, cv, 0x100, 0, m, 0x100ull << 32 | 0x200, FIRSTFIT, 0,
                                 5000000)));
    kv("cvwait_dropped", told(sys6(mutexwait, m, 0x303, 0x100, 0, FIRSTFIT, 0)));
#endif
}
