// A Darwin (arm64) program for tests/darwin.rs, built freestanding with
// `clang -target arm64-apple-macos13` and linked by ld64.lld with an LC_MAIN
// entry: tests/darwin/dyld.S stands in for dyld and calls main(argc, argv,
// envp, apple). It makes Darwin's system calls and Mach traps itself (no
// libSystem) the way libSystem would, and prints one `key=value` line per
// check for the test to compare.
//
// No global pointers (nothing for a dynamic linker to fix up), no library.

typedef unsigned long u64;
typedef long i64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

struct ret {
    i64 x0, x1;
    int carry;
};

static struct ret sys6(i64 n, i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5) {
    register i64 x16 __asm__("x16") = n;
    register i64 x0 __asm__("x0") = a0;
    register i64 x1 __asm__("x1") = a1;
    register i64 x2 __asm__("x2") = a2;
    register i64 x3 __asm__("x3") = a3;
    register i64 x4 __asm__("x4") = a4;
    register i64 x5 __asm__("x5") = a5;
    i64 c;
    __asm__ volatile("svc #0x80\n\tcset %[c], cs"
                     : "+r"(x0), "+r"(x1), [c] "=r"(c)
                     : "r"(x16), "r"(x2), "r"(x3), "r"(x4), "r"(x5)
                     : "memory", "cc");
    struct ret r = {x0, x1, (int)c};
    return r;
}

static i64 sys(i64 n, i64 a0, i64 a1, i64 a2) { return sys6(n, a0, a1, a2, 0, 0, 0).x0; }

// A Mach trap: -n in x16, the kern_return_t (or value) in x0.
static i64 trap(i64 n, i64 a0, i64 a1, i64 a2, i64 a3) {
    return sys6(-n, a0, a1, a2, a3, 0, 0).x0;
}

static u64 slen(const char *s) {
    u64 n = 0;
    while (s[n])
        n++;
    return n;
}

static void out(const char *s) { sys(4, 1, (i64)s, (i64)slen(s)); }

static void outn(const char *s, u64 n) { sys(4, 1, (i64)s, (i64)n); }

static void num(u64 v) {
    char b[24];
    int i = 23;
    b[i] = 0;
    do {
        b[--i] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    out(b + i);
}

static void hex(u64 v) {
    char b[20];
    int i = 19;
    b[i] = 0;
    do {
        b[--i] = "0123456789abcdef"[v & 15];
        v >>= 4;
    } while (v);
    b[--i] = 'x';
    b[--i] = '0';
    out(b + i);
}

static void kv(const char *k, u64 v) {
    out(k);
    out("=");
    num(v);
    out("\n");
}

static void ks(const char *k, const char *v) {
    out(k);
    out("=");
    out(v);
    out("\n");
}

static int prefix(const char *s, const char *p) {
    while (*p)
        if (*s++ != *p++)
            return 0;
    return 1;
}

static int same(const char *a, const char *b) {
    while (*a && *a == *b)
        a++, b++;
    return *a == *b;
}

#include "psynch.h"

enum {
    SYS_exit = 1, SYS_read = 3, SYS_write = 4, SYS_open = 5, SYS_close = 6,
    SYS_getpid = 20, SYS_pipe = 42, SYS_sigprocmask = 48, SYS_munmap = 73,
    SYS_fcntl = 92, SYS_getrlimit = 194, SYS_mmap = 197, SYS_sysctl = 202,
    SYS_sysctlbyname = 274, SYS_stat64 = 338, SYS_fstat64 = 339,
    SYS_getdirentries64 = 344, SYS_getentropy = 500, SYS_ulock_wake = 516,
    SYS_kqueue = 362, SYS_kevent = 363,
};

// Zero `n` bytes (no memset to call here).
static void zero(void *p, u64 n) {
    volatile u8 *b = p;
    while (n--)
        *b++ = 0;
}

static int has(const char *list, u64 n, const char *name) {
    for (u64 at = 0; at < n; at += slen(list + at) + 1)
        if (same(list + at, name))
            return 1;
    return 0;
}

// The errno a call failed with (0: it didn't).
static u64 err(struct ret r) { return r.carry ? (u64)r.x0 : 0; }

// A new file holding `data`.
static void put(const char *path, const char *data) {
    i64 fd = sys(SYS_open, (i64)path, 0x601 /* O_WRONLY|O_CREAT|O_TRUNC */, 0644);
    sys(SYS_write, fd, (i64)data, (i64)slen(data));
    sys(SYS_close, fd, 0, 0);
}

struct attrlist {
    u16 count, reserved;
    u32 common, vol, dir, file, fork;
};

// The file calls of docs/darwin.md's "Files and structs".
static void files(void) {
    static u8 big[8 * 2168];
    char buf[1024];
    u8 st[144];
    struct ret r;

    // statfs64: where the file's volume is mounted, and its type by name.
    zero(big, 2168);
    r = sys6(345, (i64)"/etc/darwin-probe", (i64)big, 0, 0, 0, 0);
    ks("statfs_on", r.carry ? "?" : (char *)big + 88);
    ks("statfs_type", r.carry ? "?" : (char *)big + 72);
    kv("statfs_bsize_ok", (u64)(*(u32 *)big >= 512));
    // getfsstat64: how many mounts, then each.
    i64 mounts = sys6(347, 0, 0, 2 /* MNT_NOWAIT */, 0, 0, 0).x0;
    zero(big, sizeof big);
    r = sys6(347, (i64)big, sizeof big, 2, 0, 0, 0);
    int root = 0, dev = 0;
    for (i64 i = 0; !r.carry && i < r.x0; i++) {
        char *m = (char *)big + i * 2168;
        if (same(m + 88, "/"))
            root++;
        if (same(m + 88, "/dev") && same(m + 72, "devfs"))
            dev++;
    }
    kv("getfsstat", (u64)(!r.carry && mounts >= r.x0 && r.x0 >= 2 && root == 1 && dev == 1));

    // Extended attributes: Darwin's names, position and options.
    put("/xattr-file", "x");
    const char *xf = "/xattr-file", *xn = "com.example.note";
    kv("setxattr", err(sys6(236, (i64)xf, (i64)xn, (i64)"hello", 5, 0, 0)));
    kv("getxattr_size", (u64)sys6(234, (i64)xf, (i64)xn, 0, 0, 0, 0).x0);
    zero(buf, 16);
    r = sys6(234, (i64)xf, (i64)xn, (i64)buf, 16, 0, 0);
    ks("getxattr", r.carry ? "?" : buf);
    r = sys6(240, (i64)xf, (i64)buf, sizeof buf, 0, 0, 0);
    kv("listxattr", (u64)(!r.carry && r.x0 == 17 && has(buf, 17, xn)));
    // XATTR_CREATE (2) on one that is there, XATTR_REPLACE (4) on one
    // that isn't, a position on what isn't a resource fork.
    kv("setxattr_create", err(sys6(236, (i64)xf, (i64)xn, (i64)"a", 1, 0, 2)));
    kv("setxattr_replace", err(sys6(236, (i64)xf, (i64)"none", (i64)"a", 1, 0, 4)));
    kv("setxattr_position", err(sys6(236, (i64)xf, (i64)xn, (i64)"a", 1, 3, 0)));
    i64 xfd = sys(SYS_open, (i64)xf, 0, 0);
    kv("fsetxattr", err(sys6(237, xfd, (i64)"second", (i64)"two", 3, 0, 0)));
    kv("fgetxattr", (u64)sys6(235, xfd, (i64)"second", (i64)buf, 16, 0, 0).x0);
    kv("flistxattr_size", (u64)sys6(241, xfd, 0, 0, 0, 0, 0).x0);
    sys(SYS_close, xfd, 0, 0);
    kv("removexattr", err(sys6(238, (i64)xf, (i64)xn, 0, 0, 0, 0)));
    kv("getxattr_gone", err(sys6(234, (i64)xf, (i64)xn, (i64)buf, 16, 0, 0)));

    // pathconf: _PC_NAME_MAX (4) of a directory, _PC_PIPE_BUF (6) and
    // _PC_NAME_MAX of a pipe, _PC_VDISABLE (9) of a file.
    kv("pathconf_name_max", (u64)sys6(191, (i64)"/", 4, 0, 0, 0, 0).x0);
    r = sys6(SYS_pipe, 0, 0, 0, 0, 0, 0);
    kv("fpathconf_pipe_buf", (u64)sys6(192, r.x0, 6, 0, 0, 0, 0).x0);
    kv("fpathconf_pipe_name", err(sys6(192, r.x0, 4, 0, 0, 0, 0)));
    sys(SYS_close, r.x0, 0, 0);
    sys(SYS_close, r.x1, 0, 0);
    kv("pathconf_vdisable", err(sys6(191, (i64)xf, 9, 0, 0, 0, 0)));

    // utimes: timevals (seconds, 32 bits of microseconds).
    struct {
        i64 sec;
        int usec, pad;
    } tv[2] = {{1000000000, 0, 0}, {1234567890, 500000, 0}};
    kv("utimes", err(sys6(138, (i64)xf, (i64)tv, 0, 0, 0, 0)));
    sys6(SYS_stat64, (i64)xf, (i64)st, 0, 0, 0, 0);
    kv("utimes_atime", *(u64 *)(st + 32));
    kv("utimes_mtime", *(u64 *)(st + 48));
    // setattrlistat, as utimensat makes it: ATTR_CMN_MODTIME (0x400) then
    // ATTR_CMN_ACCTIME (0x1000), a timespec each.
    struct attrlist al = {5, 0, 0x1400, 0, 0, 0, 0};
    i64 ts[4] = {1111111111, 7, 1222222222, 9};
    kv("setattrlistat", err(sys6(524, -2, (i64)xf, (i64)&al, (i64)ts, sizeof ts, 0)));
    sys6(SYS_stat64, (i64)xf, (i64)st, 0, 0, 0, 0);
    kv("setattrlist_mtime", *(u64 *)(st + 48));
    kv("setattrlist_atime", *(u64 *)(st + 32));
    // To the nanosecond.
    kv("setattrlist_mtime_nsec", *(u64 *)(st + 56));
    kv("setattrlist_atime_nsec", *(u64 *)(st + 40));
    // A creation time (0x200) is the filesystem's to keep, not a
    // program's to set: ENOTSUP, nothing set.
    al.common = 0x200;
    kv("setattrlist_crtime", err(sys6(221, (i64)xf, (i64)&al, (i64)ts, 16, 0, 0)));
    // st_birthtimespec: when the file was made, which is not long ago, no
    // later than its last change, and stays when that moves (the times
    // set above moved it).
    u64 born = *(u64 *)(st + 80), born_ns = *(u64 *)(st + 88);
    u64 changed = *(u64 *)(st + 64), changed_ns = *(u64 *)(st + 72);
    kv("birthtime_real", (u64)(born > 1700000000 && born_ns < 1000000000));
    kv("birthtime_before_change", (u64)(born < changed || (born == changed && born_ns < changed_ns)));
    sys6(15 /* chmod */, (i64)xf, 0600, 0, 0, 0, 0);
    sys6(SYS_stat64, (i64)xf, (i64)st, 0, 0, 0, 0);
    kv("birthtime_kept", (u64)(*(u64 *)(st + 80) == born && *(u64 *)(st + 88) == born_ns));
    // getattrlist's ATTR_CMN_CRTIME (0x200) is the same time.
    al.common = 0x200;
    zero(buf, 64);
    r = sys6(220, (i64)xf, (i64)&al, (i64)buf, 64, 0, 0);
    kv("getattrlist_crtime", (u64)(!r.carry && *(u32 *)buf == 20 && *(u64 *)(buf + 4) == born
                                   && *(u64 *)(buf + 12) == born_ns));

    // getattrlist: RETURNED_ATTRS | NAME | OBJTYPE | FULLPATH of a file
    // reached through a symlinked directory.
    sys6(57 /* symlink */, (i64)"/etc", (i64)"/etc-link", 0, 0, 0, 0);
    al.common = 0x88000009;
    zero(buf, 256);
    r = sys6(220, (i64)"/etc-link/darwin-probe", (i64)&al, (i64)buf, 256, 0, 0);
    u32 *w = (u32 *)buf;
    kv("getattrlist", err(r));
    kv("getattrlist_len", w[0]);
    kv("getattrlist_returned", (u64)(w[1] == 0x88000009));
    ks("getattrlist_name", buf + 24 + w[6]);
    kv("getattrlist_objtype", w[8]);
    ks("getattrlist_fullpath", buf + 36 + w[9]);
    // Too small a buffer holds what fits; the length is the whole answer's.
    zero(buf, 64);
    r = sys6(220, (i64)"/etc/darwin-probe", (i64)&al, (i64)buf, 28, 0, 0);
    kv("getattrlist_short", (u64)(!r.carry && w[0] == 80 && w[7] == 0));
    // A directory by descriptor: its type; a private attribute: EINVAL.
    i64 dfd = sys(SYS_open, (i64)"/probe-dir", 0x100000, 0);
    al.common = 0x8;
    r = sys6(228, dfd, (i64)&al, (i64)buf, 256, 0, 0);
    kv("fgetattrlist_objtype", r.carry ? 0 : w[1]);
    sys(SYS_close, dfd, 0, 0);
    al.common = 0x80000;
    kv("getattrlist_private", err(sys6(220, (i64)"/", (i64)&al, (i64)buf, 256, 0, 0)));
    // The volume a file is on: ATTR_VOL_INFO | MOUNTPOINT | FSTYPENAME.
    al.common = 0;
    al.vol = 0x80101000;
    zero(buf, 256);
    r = sys6(220, (i64)"/etc/darwin-probe", (i64)&al, (i64)buf, 256, 0, 0);
    ks("getattrlist_mountpoint", r.carry ? "?" : buf + 4 + w[1]);
    ks("getattrlist_fstypename", r.carry ? "?" : buf + 12 + w[3]);

    // renameatx_np: RENAME_EXCL (4) won't replace, RENAME_SWAP (2) trades.
    put("/ren-a", "a");
    put("/ren-b", "bbb");
    kv("rename_excl", err(sys6(488, -2, (i64)"/ren-a", -2, (i64)"/ren-b", 4, 0)));
    kv("rename_swap", err(sys6(488, -2, (i64)"/ren-a", -2, (i64)"/ren-b", 2, 0)));
    sys6(SYS_stat64, (i64)"/ren-a", (i64)st, 0, 0, 0, 0);
    kv("rename_swap_size", *(u64 *)(st + 96));
    kv("rename_both", err(sys6(488, -2, (i64)"/ren-a", -2, (i64)"/ren-b", 6, 0)));

    // clonefileat: a new file with the source's contents, mode and times
    // (no filesystem here shares blocks: the clone is a copy), never over
    // a name that is there.
    sys6(15 /* chmod */, (i64)"/ren-a", 0640, 0, 0, 0, 0);
    sys6(138 /* utimes */, (i64)"/ren-a", (i64)tv, 0, 0, 0, 0);
    sys6(236 /* setxattr */, (i64)"/ren-a", (i64)xn, (i64)"kept", 4, 0, 0);
    kv("clonefile", err(sys6(462, -2, (i64)"/ren-a", -2, (i64)"/clone-new", 0, 0)));
    kv("clonefile_exists", err(sys6(462, -2, (i64)"/ren-a", -2, (i64)"/ren-b", 0, 0)));
    u8 st2[144];
    sys6(SYS_stat64, (i64)"/ren-a", (i64)st, 0, 0, 0, 0);
    r = sys6(SYS_stat64, (i64)"/clone-new", (i64)st2, 0, 0, 0, 0);
    kv("clonefile_inode", (u64)(!r.carry && *(u64 *)(st + 8) != *(u64 *)(st2 + 8)));
    kv("clonefile_size", *(u64 *)(st2 + 96));
    kv("clonefile_mode", *(u16 *)(st2 + 4) & 07777);
    kv("clonefile_mtime", *(u64 *)(st2 + 48));
    kv("clonefile_mtime_usec", *(u64 *)(st2 + 56) / 1000);
    zero(buf, 16);
    r = sys6(234, (i64)"/clone-new", (i64)xn, (i64)buf, 16, 0, 0);
    ks("clonefile_xattr", r.carry ? "?" : buf);
    i64 cfd = sys(SYS_open, (i64)"/clone-new", 0, 0);
    zero(buf, 16);
    sys(SYS_read, cfd, (i64)buf, 15);
    ks("clonefile_data", buf);
    // fclonefileat (517) from the descriptor, whose position stays.
    kv("fclonefile", err(sys6(517, cfd, -2, (i64)"/clone-fd", 0, 0, 0)));
    r = sys6(SYS_stat64, (i64)"/clone-fd", (i64)st2, 0, 0, 0, 0);
    kv("fclonefile_size", r.carry ? 99 : *(u64 *)(st2 + 96));
    kv("fclonefile_position", (u64)sys6(199 /* lseek */, cfd, 0, 1, 0, 0, 0).x0);
    sys(SYS_close, cfd, 0, 0);
    // A directory's tree isn't cloned; an unknown flag is EINVAL.
    kv("clonefile_dir", err(sys6(462, -2, (i64)"/probe-dir", -2, (i64)"/clone-dir", 0, 0)));
    kv("clonefile_flags", err(sys6(462, -2, (i64)"/ren-a", -2, (i64)"/clone-x", 8, 0)));

    // fsgetpath of an open file's (device, inode).
    i64 pfd = sys(SYS_open, (i64)"/etc/darwin-probe", 0, 0);
    sys6(SYS_fstat64, pfd, (i64)st, 0, 0, 0, 0);
    u32 fsid[2] = {*(u32 *)st, 0};
    zero(buf, 64);
    r = sys6(427, (i64)buf, sizeof buf, (i64)fsid, *(i64 *)(st + 8), 0, 0);
    ks("fsgetpath", r.carry ? "?" : buf);
    kv("fsgetpath_len", r.carry ? 0 : (u64)r.x0);
    sys(SYS_close, pfd, 0, 0);

    // chflags: a flag is kept and read back (UF_HIDDEN, 0x8000), by stat
    // and by getattrlist's ATTR_CMN_FLAGS (0x40000); UF_IMMUTABLE (2) is
    // enforced until it is cleared, UF_APPEND (4) lets a file only grow.
    kv("chflags_none", err(sys6(34, (i64)xf, 0, 0, 0, 0, 0)));
    kv("chflags_hidden", err(sys6(34, (i64)xf, 0x8000, 0, 0, 0, 0)));
    sys6(SYS_stat64, (i64)xf, (i64)st, 0, 0, 0, 0);
    kv("st_flags", *(u32 *)(st + 116));
    al.common = 0x40000;
    al.vol = 0;
    zero(buf, 16);
    r = sys6(220, (i64)xf, (i64)&al, (i64)buf, 16, 0, 0);
    kv("getattrlist_flags", r.carry ? 99 : *(u32 *)(buf + 4));
    kv("chflags_uchg", err(sys6(34, (i64)xf, 0x8002, 0, 0, 0, 0)));
    sys6(SYS_stat64, (i64)xf, (i64)st, 0, 0, 0, 0);
    kv("st_flags_uchg", *(u32 *)(st + 116));
    kv("uchg_open_write", err(sys6(SYS_open, (i64)xf, 1, 0, 0, 0, 0)));
    kv("uchg_unlink", err(sys6(10 /* unlink */, (i64)xf, 0, 0, 0, 0, 0)));
    kv("uchg_chmod", err(sys6(15 /* chmod */, (i64)xf, 0644, 0, 0, 0, 0)));
    i64 ffd = sys(SYS_open, (i64)xf, 0, 0);
    kv("fchflags_uappnd", err(sys6(35, ffd, 0x4, 0, 0, 0, 0)));
    sys(SYS_close, ffd, 0, 0);
    kv("uappnd_open_write", err(sys6(SYS_open, (i64)xf, 1, 0, 0, 0, 0)));
    r = sys6(SYS_open, (i64)xf, 1 | 8 /* O_APPEND */, 0, 0, 0, 0);
    kv("uappnd_open_append", err(r));
    if (!r.carry)
        sys(SYS_close, r.x0, 0, 0);
    kv("chflags_clear", err(sys6(34, (i64)xf, 0, 0, 0, 0, 0)));
    r = sys6(SYS_open, (i64)xf, 1, 0, 0, 0, 0);
    kv("cleared_open_write", err(r));
    if (!r.carry)
        sys(SYS_close, r.x0, 0, 0);
    // A flag on a file of a filesystem that keeps none (/dev): ENOTSUP.
    kv("chflags_dev", err(sys6(34, (i64)"/dev/null", 0x8000, 0, 0, 0, 0)));

    // A guarded descriptor: opened O_CLOEXEC with its guard, closed with it.
    u64 guard = 0x1234;
    r = sys6(441, (i64)xf, (i64)&guard, 3, 0x1000000, 0, 0);
    kv("guarded_open", err(r));
    kv("guarded_close", err(sys6(442, r.x0, (i64)&guard, 0, 0, 0, 0)));
    kv("guarded_open_no_cloexec", err(sys6(441, (i64)xf, (i64)&guard, 3, 0, 0, 0)));

    // lstat64_extended: the stat, and no ACL.
    u64 acl = 99;
    r = sys6(342, (i64)"/etc/darwin-probe", (i64)st, 0, (i64)&acl, 0, 0);
    kv("lstat_extended", (u64)(!r.carry && *(u64 *)(st + 96) == 11 && acl == 0));

    kv("mkfifo", err(sys6(132, (i64)"/fifo", 0644, 0, 0, 0, 0)));
    // chmod_extended / fchmod_extended (chmodx_np, copyfile): a mode with
    // no owner (KAUTH_UID_NONE) and no ACL; both at once; a real ACL.
    {
        char sb[144];
        struct {
            u32 magic;
            u8 owner[16], group[16];
            u32 entries, flags;
        } sec = {0x012cc16d, {0}, {0}, 0xffffffff, 0};
        put("/tmp/xmode", "x");
        u32 none = 0xffffffff - 100;
        r = sys6(282, (i64)"/tmp/xmode", none, none, 0640, -1, 0);
        sys6(SYS_stat64, (i64)"/tmp/xmode", (i64)sb, 0, 0, 0, 0);
        kv("chmod_extended", err(r) * 100000 + (*(u16 *)(sb + 4) & 07777));
        i64 xf = sys(SYS_open, (i64)"/tmp/xmode", 2, 0);
        r = sys6(283, xf, 7, 8, 0600, (i64)&sec, 0);
        sys(SYS_fstat64, xf, (i64)sb, 0);
        kv("fchmod_extended", err(r) * 100000 + (*(u16 *)(sb + 4) & 07777));
        kv("fchmod_extended_owner", *(u32 *)(sb + 16) * 10 + *(u32 *)(sb + 20));
        sec.entries = 1;
        kv("fchmod_extended_acl", err(sys6(283, xf, none, none, 0600, (i64)&sec, 0)));
        sys(SYS_close, xf, 0, 0);
    }
    sys6(SYS_stat64, (i64)"/fifo", (i64)st, 0, 0, 0, 0);
    kv("mkfifo_mode", *(u16 *)(st + 4));
    // gettid: no thread has assumed an identity (ESRCH).
    kv("gettid", err(sys6(286, (i64)buf, (i64)buf, 0, 0, 0, 0)));
}

struct flock {
    i64 start, len;
    int pid;
    short type, whence;
};

// fcntl's structures, and a terminal: a pseudo-terminal pair.
static void locks_and_ttys(void) {
    char buf[256];
    u8 st[144];
    struct ret r;

    // Open-file-description locks: two opens of one file exclude each
    // other. F_OFD_SETLK 90, F_OFD_GETLK 92; F_WRLCK 3, F_UNLCK 2.
    i64 a = sys(SYS_open, (i64)"/xattr-file", 2, 0);
    i64 b = sys(SYS_open, (i64)"/xattr-file", 2, 0);
    struct flock fl = {0, 10, 0, 3, 0};
    kv("ofd_setlk", err(sys6(SYS_fcntl, a, 90, (i64)&fl, 0, 0, 0)));
    struct flock other = {5, 5, 0, 3, 0};
    kv("ofd_setlk_conflict", err(sys6(SYS_fcntl, b, 90, (i64)&other, 0, 0, 0)));
    r = sys6(SYS_fcntl, b, 92, (i64)&other, 0, 0, 0);
    kv("ofd_getlk", (u64)(!r.carry && other.type == 3 && other.start == 0 && other.len == 10 &&
                          other.pid == -1));
    fl.type = 2;
    kv("ofd_unlock", err(sys6(SYS_fcntl, a, 90, (i64)&fl, 0, 0, 0)));
    other = (struct flock){5, 5, 0, 1 /* F_RDLCK */, 0};
    kv("ofd_setlk_free", err(sys6(SYS_fcntl, b, 90, (i64)&other, 0, 0, 0)));
    // A process's own locks (F_SETLK 8, F_GETLK 7): nothing in its way.
    fl = (struct flock){20, 4, 0, 3, 0};
    kv("setlk", err(sys6(SYS_fcntl, a, 8, (i64)&fl, 0, 0, 0)));
    r = sys6(SYS_fcntl, a, 7, (i64)&fl, 0, 0, 0);
    kv("getlk_free", (u64)(!r.carry && fl.type == 2));
    fl.type = 0;
    kv("setlk_bad_type", err(sys6(SYS_fcntl, a, 8, (i64)&fl, 0, 0, 0)));
    // F_PREALLOCATE (42): room past the end; the size stays.
    struct {
        u32 flags;
        int posmode;
        i64 offset, length, bytesalloc;
    } fs = {4 /* F_ALLOCATEALL */, 3 /* F_PEOFPOSMODE */, 0, 8192, 0};
    r = sys6(SYS_fcntl, a, 42, (i64)&fs, 0, 0, 0);
    sys6(SYS_fstat64, a, (i64)st, 0, 0, 0, 0);
    kv("preallocate", (u64)(!r.carry && fs.bytesalloc == 8192 && *(u64 *)(st + 96) == 1));
    fs.posmode = 0;
    kv("preallocate_bad_mode", err(sys6(SYS_fcntl, a, 42, (i64)&fs, 0, 0, 0)));
    sys(SYS_close, a, 0, 0);
    sys(SYS_close, b, 0, 0);
    // A pipe has no path (F_GETPATH 50).
    r = sys6(SYS_pipe, 0, 0, 0, 0, 0, 0);
    kv("getpath_pipe", err(sys6(SYS_fcntl, r.x0, 50, (i64)buf, 0, 0, 0)));
    sys(SYS_close, r.x0, 0, 0);
    sys(SYS_close, r.x1, 0, 0);

    // posix_openpt, grantpt, unlockpt, ptsname, and the slave.
    i64 m = sys(SYS_open, (i64)"/dev/ptmx", 0x20002 /* O_RDWR|O_NOCTTY */, 0);
    kv("ptmx", (u64)(m >= 0));
    kv("ptygrant", err(sys6(54, m, 0x20007454, 0, 0, 0, 0)));
    kv("ptyunlk", err(sys6(54, m, 0x20007452, 0, 0, 0, 0)));
    zero(buf, 128);
    r = sys6(54, m, 0x40807453, (i64)buf, 0, 0, 0);
    ks("ptygname", r.carry ? "?" : buf);
    i64 s = sys(SYS_open, (i64)buf, 0x20002, 0);
    kv("pty_slave", (u64)(s >= 0));
    // ttyname(3)'s way to a terminal's name: the entry of /dev that is the
    // character device with the slave's number. And F_GETPATH's.
    {
        static char ents[4096];
        char sb[144], named[144], path[1024];
        sys(SYS_fstat64, s, (i64)sb, 0);
        kv("tty_lstat", err(sys6(340 /* lstat64 */, (i64)buf, (i64)named, 0, 0, 0, 0)));
        kv("tty_same_device", (u64)(*(u32 *)(sb + 24) == *(u32 *)(named + 24)
                                    && (*(u16 *)(named + 4) & 0xf000) == 0x2000));
        i64 d = sys(SYS_open, (i64)"/dev", 0x100000 /* O_DIRECTORY */, 0);
        int listed = 0, rounds = 0;
        for (;;) {
            i64 base = 0;
            r = sys6(SYS_getdirentries64, d, (i64)ents, sizeof ents, (i64)&base, 0, 0);
            if (r.carry || r.x0 <= 0 || ++rounds > 64)
                break;
            for (i64 at = 0; at < r.x0; at += *(u16 *)(ents + at + 16))
                listed += same(ents + at + 21, buf + 5) && ents[at + 20] == 2 /* DT_CHR */;
        }
        kv("tty_listed", (u64)listed);
        kv("tty_list_end", err(r) * 1000 + (u64)r.x0);
        sys(SYS_close, d, 0, 0);
        zero(path, sizeof path);
        r = sys6(SYS_fcntl, s, 50 /* F_GETPATH */, (i64)path, 0, 0, 0);
        kv("tty_getpath", (u64)(!r.carry && same(path, buf)));
        kv("tty_access", err(sys6(33 /* access */, (i64)buf, 6, 0, 0, 0, 0)));
        kv("tty_no_such", err(sys6(340, (i64)"/dev/ttys00x", (i64)named, 0, 0, 0, 0)));
    }
    // struct termios: four 64-bit flag words, c_cc[20], two speeds.
    struct {
        u64 iflag, oflag, cflag, lflag;
        u8 cc[20];
        u64 ispeed, ospeed;
    } t;
    zero(&t, sizeof t);
    r = sys6(54, s, 0x40487413 /* TIOCGETA */, (i64)&t, 0, 0, 0);
    kv("tiocgeta", err(r));
    // ICANON 0x100, ECHO 8, ISIG 0x80; OPOST 1; CS8 0x300; VINTR is
    // c_cc[8], VEOF c_cc[0]; an unset VEOL (c_cc[1]) reads 0xff.
    kv("termios_cooked", (u64)((t.lflag & 0x188) == 0x188 && (t.oflag & 1) && (t.cflag & 0x300) == 0x300));
    kv("termios_cc", (u64)(t.cc[8] == 3 && t.cc[0] == 4 && t.cc[1] == 0xff));
    kv("termios_speed", (u64)(t.ospeed >= 9600 && t.ispeed == t.ospeed));
    // Raw: no ICANON, ECHO or ISIG, VMIN (c_cc[16]) 1, VTIME (c_cc[17]) 0.
    t.lflag &= ~(u64)0x188;
    t.iflag &= ~(u64)0x100; // ICRNL
    t.oflag &= ~(u64)1;
    t.cc[16] = 1;
    t.cc[17] = 0;
    kv("tiocseta", err(sys6(54, s, 0x80487414, (i64)&t, 0, 0, 0)));
    zero(&t, sizeof t);
    sys6(54, s, 0x40487413, (i64)&t, 0, 0, 0);
    kv("termios_raw", (u64)((t.lflag & 0x188) == 0 && (t.iflag & 0x100) == 0 && t.cc[16] == 1));
    // In raw mode two bytes cross as they are, with no newline.
    sys(SYS_write, m, (i64)"hi", 2);
    i64 n = sys(SYS_read, s, (i64)buf, 16);
    kv("pty_raw_read", (u64)(n == 2 && buf[0] == 'h' && buf[1] == 'i'));
    // The window: set on the master (TIOCSWINSZ), read on the slave.
    u16 ws[4] = {24, 80, 0, 0};
    kv("tiocswinsz", err(sys6(54, m, 0x80087467, (i64)ws, 0, 0, 0)));
    zero(ws, sizeof ws);
    sys6(54, s, 0x40087468, (i64)ws, 0, 0, 0);
    kv("tiocgwinsz", (u64)ws[0] * 1000 + ws[1]);
    int kind = 0;
    r = sys6(54, s, 0x4004667a /* FIODTYPE */, (i64)&kind, 0, 0, 0);
    kv("fiodtype", r.carry ? 0 : (u64)kind);
    // tcdrain, tcflush (TIOCFLUSH with FREAD), and a speed there isn't.
    kv("tiocdrain", err(sys6(54, s, 0x2000745e, 0, 0, 0, 0)));
    int what = 1;
    kv("tiocflush", err(sys6(54, s, 0x80047410, (i64)&what, 0, 0, 0)));
    t.ospeed = 12345;
    kv("tiocseta_bad_speed", err(sys6(54, s, 0x80487414, (i64)&t, 0, 0, 0)));
    // A file is no terminal.
    i64 f = sys(SYS_open, (i64)"/etc/darwin-probe", 0, 0);
    kv("tiocgeta_file", err(sys6(54, f, 0x40487413, (i64)&t, 0, 0, 0)));
    kv("ptygname_file", err(sys6(54, f, 0x40807453, (i64)buf, 0, 0, 0)));
    sys(SYS_close, f, 0, 0);
    sys(SYS_close, s, 0, 0);
    sys(SYS_close, m, 0, 0);
}

// select and poll on a pipe: Darwin's 32-bit set words, its timeval.
static void waits(void) {
    char buf[8];
    struct ret r = sys6(SYS_pipe, 0, 0, 0, 0, 0, 0);
    int rd = (int)r.x0, wr = (int)r.x1;
    // One set word, with what follows it: Linux's 64-bit words mustn't
    // reach past a set sized for `nd`.
    u32 set[2] = {1u << rd, 0xdeadbeef};
    struct {
        i64 sec;
        int usec, pad;
    } tv = {0, 0, 0};
    r = sys6(93, rd + 1, (i64)set, 0, 0, (i64)&tv, 0);
    kv("select_empty", (u64)(!r.carry && r.x0 == 0 && set[0] == 0 && set[1] == 0xdeadbeef));
    sys(SYS_write, wr, (i64)"x", 1);
    set[0] = 1u << rd;
    u32 wset[2] = {1u << wr, 0};
    tv.usec = 100000;
    r = sys6(93, wr + 1, (i64)set, (i64)wset, 0, (i64)&tv, 0);
    kv("select_ready", (u64)(!r.carry && r.x0 == 2 && set[0] == 1u << rd && wset[0] == 1u << wr));
    tv.usec = 1000000;
    kv("select_bad_time", err(sys6(93, rd + 1, (i64)set, 0, 0, (i64)&tv, 0)));
    struct {
        int fd;
        short events, revents;
    } pfd[2] = {{rd, 1 /* POLLIN */, 0}, {wr, 4 /* POLLOUT */, 0}};
    r = sys6(230, (i64)pfd, 2, 0, 0, 0, 0);
    kv("poll", (u64)(!r.carry && r.x0 == 2 && pfd[0].revents == 1 && pfd[1].revents == 4));
    sys(SYS_read, rd, (i64)buf, 1);
    pfd[0].revents = 0;
    r = sys6(230, (i64)pfd, 1, 10, 0, 0, 0);
    kv("poll_timeout", (u64)(!r.carry && r.x0 == 0 && pfd[0].revents == 0));
    sys(SYS_close, rd, 0, 0);
    sys(SYS_close, wr, 0, 0);
}

// The process table: `kern.proc`, `kern.procargs2` and `proc_info`, as
// `ps` and `lsof` read them. This process and the launchd above it are all
// there is.
static u32 w32(const char *p) { return *(const u32 *)p; }
static u64 w64(const char *p) { return *(const u64 *)p; }

static void procs(void) {
    enum { KINFO = 648, PROC_INFO = 336 };
    static char big[KINFO * 8];
    int pid = (int)sys(SYS_getpid, 0, 0, 0);
    // kern.proc.all: sized, then read; launchd first.
    int mib[4] = {1, 14, 0, 0};
    u64 len = 0;
    struct ret r = sys6(SYS_sysctl, (i64)mib, 3, 0, (i64)&len, 0, 0);
    kv("kproc_all_size", (u64)(!r.carry && len >= 2 * KINFO && len % KINFO == 0));
    len = sizeof big;
    r = sys6(SYS_sysctl, (i64)mib, 3, (i64)big, (i64)&len, 0, 0);
    kv("kproc_all", err(r) ? err(r) : len / KINFO);
    kv("kproc_all_first", w32(big + 40));
    ks("kproc_all_first_comm", big + 243);
    // A buffer for one of the two: that one, and ENOMEM.
    len = KINFO + 8;
    r = sys6(SYS_sysctl, (i64)mib, 3, (i64)big, (i64)&len, 0, 0);
    kv("kproc_short", err(r) * 1000 + len / KINFO);
    // kern.proc.pid: this process.
    mib[2] = 1;
    mib[3] = pid;
    zero(big, KINFO);
    len = sizeof big;
    r = sys6(SYS_sysctl, (i64)mib, 4, (i64)big, (i64)&len, 0, 0);
    kv("kproc_pid_len", err(r) ? err(r) : len);
    kv("kproc_pid", (u64)(w32(big + 40) == (u32)pid));
    ks("kproc_comm", big + 243);
    kv("kproc_stat", (u8)big[36]);
    kv("kproc_lp64", (w32(big + 32) >> 2) & 1);
    kv("kproc_ppid", w32(big + 296 + 264));
    kv("kproc_pgid", (u64)(w32(big + 296 + 268) == (u32)pid));
    kv("kproc_ngroups", (u64)(*(short *)(big + 296 + 128) >= 1));
    // No such process is no entries; a selector with nothing to select by
    // is no name.
    mib[3] = 4242;
    len = sizeof big;
    r = sys6(SYS_sysctl, (i64)mib, 4, (i64)big, (i64)&len, 0, 0);
    kv("kproc_absent", err(r) ? err(r) : len);
    kv("kproc_no_arg", err(sys6(SYS_sysctl, (i64)mib, 3, (i64)big, (i64)&len, 0, 0)));
    // kern.proc.uid, by the uid this runs as.
    mib[2] = 5;
    mib[3] = (int)sys(24 /* getuid */, 0, 0, 0);
    len = sizeof big;
    r = sys6(SYS_sysctl, (i64)mib, 4, (i64)big, (i64)&len, 0, 0);
    kv("kproc_uid", (u64)(!r.carry && len >= KINFO));

    // kern.procargs2: argc, the program, NULs to a word, the arguments.
    int amib[3] = {1, 49, pid};
    len = sizeof big;
    zero(big, 64);
    r = sys6(SYS_sysctl, (i64)amib, 3, (i64)big, (i64)&len, 0, 0);
    kv("procargs2_argc", err(r) ? err(r) : w32(big));
    ks("procargs2_exe", big + 4);
    ks("procargs2_argv0", big + 20);
    ks("procargs2_argv1", big + 31);
    kv("procargs2_len", len);
    amib[2] = 1;
    kv("procargs2_launchd", err(sys6(SYS_sysctl, (i64)amib, 3, (i64)big, (i64)&len, 0, 0)));

    // proc_listpids: newest first.
    int pids[16];
    r = sys6(PROC_INFO, 1, 1 /* PROC_ALL_PIDS */, 0, 0, (i64)pids, sizeof pids);
    kv("listpids", err(r) ? err(r) : (u64)r.x0 / 4);
    kv("listpids_order", (u64)(pids[0] == pid && pids[1] == 1));
    r = sys6(PROC_INFO, 1, 1, 0, 0, 0, 0);
    kv("listpids_size", (u64)(!r.carry && r.x0 >= 8));
    r = sys6(PROC_INFO, 1, 6 /* PROC_PPID_ONLY */, 1, 0, (i64)pids, sizeof pids);
    kv("listpids_ppid", err(r) ? err(r) : (u64)r.x0 / 4);
    kv("listpids_bad_type", err(sys6(PROC_INFO, 1, 99, 0, 0, (i64)pids, sizeof pids)));

    // proc_pidinfo. Anyone may read launchd's PROC_PIDTBSDINFO; its task
    // is not for looking into.
    r = sys6(PROC_INFO, 2, 1, 3, 0, (i64)big, 136);
    kv("bsdinfo_launchd", err(r) ? err(r) : (u64)r.x0);
    ks("bsdinfo_launchd_name", big + 64);
    kv("taskinfo_launchd", err(sys6(PROC_INFO, 2, 1, 4, 0, (i64)big, 96)));
    kv("pidinfo_absent", err(sys6(PROC_INFO, 2, 4242, 3, 0, (i64)big, 136)));
    kv("bsdinfo_short", err(sys6(PROC_INFO, 2, pid, 3, 0, (i64)big, 100)));
    // PROC_PIDTASKALLINFO: proc_bsdinfo, then proc_taskinfo.
    r = sys6(PROC_INFO, 2, pid, 2, 0, (i64)big, 232);
    kv("taskallinfo", err(r) ? err(r) : (u64)r.x0);
    kv("taskallinfo_pid", (u64)(w32(big + 12) == (u32)pid));
    ks("taskallinfo_name", big + 64);
    kv("taskallinfo_ppid", w32(big + 16));
    kv("taskallinfo_threads", w32(big + 136 + 84));
    kv("taskallinfo_size", (u64)(w64(big + 136) > 0));

    // PROC_PIDLISTFDS, and a file's and a pipe's proc_pidfdinfo.
    int f = (int)sys(SYS_open, (i64)"/etc/darwin-probe", 0, 0);
    sys(SYS_read, f, (i64)big, 6);
    r = sys6(SYS_pipe, 0, 0, 0, 0, 0, 0);
    int rd = (int)r.x0, wr = (int)r.x1;
    r = sys6(PROC_INFO, 2, pid, 1, 0, (i64)big, 8 * 64);
    int file_seen = 0, pipe_seen = 0;
    for (u64 i = 0; !r.carry && i < (u64)r.x0 / 8; i++) {
        u32 n = w32(big + i * 8), t = w32(big + i * 8 + 4);
        file_seen |= n == (u32)f && t == 1;
        pipe_seen |= n == (u32)wr && t == 6;
    }
    kv("listfds_file", (u64)file_seen);
    kv("listfds_pipe", (u64)pipe_seen);
    r = sys6(PROC_INFO, 2, pid, 1, 0, 0, 0);
    kv("listfds_size", (u64)(!r.carry && r.x0 >= 5 * 8));
    r = sys6(PROC_INFO, 3, pid, 2 /* PROC_PIDFDVNODEPATHINFO */, f, (i64)big, 1200);
    kv("fdvnodepath", err(r) ? err(r) : (u64)r.x0);
    kv("fdvnodepath_flags", w32(big));
    kv("fdvnodepath_offset", w64(big + 8));
    kv("fdvnodepath_size", w64(big + 24 + 88));
    kv("fdvnodepath_type", w32(big + 24 + 136));
    ks("fdvnodepath_path", big + 24 + 152);
    r = sys6(PROC_INFO, 3, pid, 1 /* PROC_PIDFDVNODEINFO */, f, (i64)big, 176);
    kv("fdvnode", err(r) ? err(r) : (u64)r.x0);
    r = sys6(PROC_INFO, 3, pid, 6 /* PROC_PIDFDPIPEINFO */, wr, (i64)big, 184);
    kv("fdpipe", err(r) ? err(r) : (u64)r.x0);
    kv("fdpipe_flags", w32(big));
    kv("fdvnode_on_pipe", err(sys6(PROC_INFO, 3, pid, 1, rd, (i64)big, 176)));
    kv("fdinfo_bad_fd", err(sys6(PROC_INFO, 3, pid, 1, 999, (i64)big, 176)));
    sys(SYS_close, f, 0, 0);
    sys(SYS_close, rd, 0, 0);
    sys(SYS_close, wr, 0, 0);

    // PROC_PIDVNODEPATHINFO: the working directory, the root.
    r = sys6(PROC_INFO, 2, pid, 9, 0, (i64)big, 2352);
    kv("vnodepathinfo", err(r) ? err(r) : (u64)r.x0);
    ks("vnodepathinfo_cwd", big + 152);
    kv("vnodepathinfo_cwd_type", w32(big + 136));
    ks("vnodepathinfo_root", big + 1176 + 152);

    // PROC_PIDREGIONPATHINFO, one mapping after another as lsof walks
    // them: this code's is read and execute (the loader copies a program
    // in, so no file is named for it); past the last there is none.
    // (A function's address: as arm64e, its pointer with the signature off.)
#if __has_feature(ptrauth_calls)
    u64 at = 0, here = (u64)__builtin_ptrauth_strip((void *)&procs, 0);
#else
    u64 at = 0, here = (u64)&procs;
#endif
    int regions = 0, text = 0;
    for (;;) {
        r = sys6(PROC_INFO, 2, pid, 8, (i64)at, (i64)big, 1272);
        if (r.carry || regions > 4096)
            break;
        regions++;
        u64 start = w64(big + 80), size = w64(big + 88);
        if (start <= here && here < start + size)
            text = (int)w32(big);
        at = start + size;
    }
    kv("regions", (u64)(regions > 2));
    kv("regions_end", err(r));
    kv("region_text_prot", (u64)text);
    r = sys6(PROC_INFO, 2, pid, 7 /* PROC_PIDREGIONINFO */, (i64)here, (i64)big, 96);
    kv("regioninfo", err(r) ? err(r) : (u64)r.x0);
    kv("regioninfo_holds", (u64)(w64(big + 80) <= here && here < w64(big + 80) + w64(big + 88)));

    // PROC_PIDREGIONPATHINFO2 tells of mapped files alone: one is mapped
    // here, and found by its name.
    f = (int)sys(SYS_open, (i64)"/etc/darwin-probe", 0, 0);
    u64 map = (u64)sys6(SYS_mmap, 0, 0x4000, 1, 2 /* MAP_PRIVATE */, f, 0).x0;
    sys(SYS_close, f, 0, 0);
    int mapped = 0;
    for (at = 0, regions = 0; regions < 4096; regions++) {
        r = sys6(PROC_INFO, 2, pid, 22, (i64)at, (i64)big, 1272);
        if (r.carry)
            break;
        if (w64(big + 80) == map)
            mapped = same(big + 96 + 152, "/etc/darwin-probe") && w32(big + 60) == 1 /* SM_COW */
                     && w32(big + 96 + 136) == 1 /* VREG */;
        at = w64(big + 80) + w64(big + 88);
    }
    kv("regionpath2_file", (u64)mapped);
    kv("regionpath2_end", err(r));
    sys(SYS_munmap, (i64)map, 0x4000, 0);
    // PROC_PIDLISTFILEPORTS: no descriptor is out as a Mach port.
    r = sys6(PROC_INFO, 2, pid, 14, 0, (i64)big, 64);
    kv("listfileports", err(r) * 1000 + (u64)r.x0);

    // proc_pid_rusage(RUSAGE_INFO_V4).
    zero(big, 296);
    r = sys6(PROC_INFO, 9, pid, 4, 0, (i64)big, 0);
    kv("pid_rusage", err(r) * 1000 + (u64)(w64(big + 64) > 0));
    kv("pid_rusage_bad_flavor", err(sys6(PROC_INFO, 9, pid, 99, 0, (i64)big, 0)));

    // ledger (373): the task's named counters, found by their names in the
    // template (LEDGER_TEMPLATE_INFO, 2: name, group and unit, 32 bytes
    // each); the entries (LEDGER_ENTRY_INFO, 1: 48 bytes each) in the same
    // order. The footprint is what proc_pid_rusage told (offset 72).
    u64 footprint = w64(big + 72);
    int count = 64, at_footprint = -1, at_cpu = -1;
    zero(big, 64 * 96);
    r = sys6(373, 2, (i64)big, (i64)&count, 0, 0, 0);
    for (int i = 0; !r.carry && i < count && i < 64; i++) {
        if (same(big + i * 96, "phys_footprint") && same(big + i * 96 + 32, "physmem") &&
            same(big + i * 96 + 64, "bytes"))
            at_footprint = i;
        if (same(big + i * 96, "cpu_time") && same(big + i * 96 + 64, "ns"))
            at_cpu = i;
    }
    kv("ledger_template", err(r) * 1000 + (u64)(count > 0 && count < 64 && at_footprint >= 0 &&
                                                at_cpu >= 0));
    int entries = 64;
    zero(big, 64 * 48);
    r = sys6(373, 1, pid, (i64)big, (i64)&entries, 0, 0);
    // (This process maps nothing between the two: the same pages.)
    kv("ledger_entries", err(r) * 1000 +
                             (u64)(entries == count && w64(big + at_footprint * 48) == footprint &&
                                   footprint > 0 && w64(big + at_footprint * 48 + 24) == ~0ull >> 1 &&
                                   w64(big + at_cpu * 48) > 0));
    // Room for one entry is one entry; LEDGER_INFO (0) counts them all.
    entries = 1;
    r = sys6(373, 1, pid, (i64)big, (i64)&entries, 0, 0);
    kv("ledger_one", err(r) * 1000 + (u64)entries);
    zero(big, 48);
    r = sys6(373, 0, pid, (i64)big, 0, 0, 0);
    kv("ledger_info", err(r) * 1000 + (u64)(prefix(big, "Per-task ledger") &&
                                            w64(big + 40) == (u64)count));
    entries = -1;
    kv("ledger_bad_count", err(sys6(373, 1, pid, (i64)big, (i64)&entries, 0, 0)));
    entries = 1;
    kv("ledger_nobody", err(sys6(373, 1, 99999, (i64)big, (i64)&entries, 0, 0)));
    kv("ledger_bad_cmd", err(sys6(373, 9, pid, (i64)big, (i64)&entries, 0, 0)));

    // getpriority (100) and setpriority (96): the nice value as it is,
    // below zero too; who is nobody; the background state of the thread
    // (PRIO_DARWIN_THREAD, 3) and of the process (PRIO_DARWIN_PROCESS, 4).
    kv("nice", (u64)sys(100, 0, 0, 0));
    kv("nice_set", err(sys6(96, 0, 0, 5, 0, 0, 0)));
    kv("nice_now", (u64)sys(100, 0, pid, 0));
    r = sys6(96, 0, 0, -3, 0, 0, 0);
    kv("nice_below", err(r) * 1000 + (u64)(sys6(100, 0, 0, 0, 0, 0, 0).x0 == -3));
    kv("nice_group", (u64)(sys(100, 1, 0, 0) == -3));
    kv("nice_nobody", err(sys6(100, 0, 9999, 0, 0, 0, 0)));
    kv("nice_which", err(sys6(100, 9, 0, 0, 0, 0, 0)));
    // Darwin's last nice value, 20, and more than there is; then 19, which
    // is no longer 20.
    sys(96, 0, 0, 20);
    kv("nice_last", (u64)sys(100, 0, 0, 0) * 100 + (u64)sys(100, 1, 0, 0));
    sys(96, 0, 0, 55);
    kv("nice_past_last", (u64)sys(100, 0, 0, 0));
    sys(96, 0, 0, 19);
    kv("nice_19", (u64)sys(100, 0, 0, 0));
    sys(96, 0, 0, 0);
    kv("bg_thread", (u64)sys(100, 3, 0, 0) * 100 + err(sys6(96, 3, 0, 0x1000, 0, 0, 0)) * 10 +
                        (u64)sys(100, 3, 0, 0));
    // (Another thread's can't be named; another process's is its user's.)
    kv("bg_thread_other", err(sys6(96, 3, 5, 0, 0, 0, 0)));
    kv("nice_negative_pid", err(sys6(100, 0, -1, 0, 0, 0, 0)));
    kv("bg_launchd", err(sys6(100, 4, 1, 0, 0, 0, 0)));
    kv("bg_process", err(sys6(96, 4, pid, 0x1000, 0, 0, 0)) * 10 + (u64)sys(100, 4, 0, 0));
    sys(96, 3, 0, 0);
    sys(96, 4, 0, 0);

    // process_policy (323: scope, action, policy, subtype, attr, pid): the
    // process's CPU usage limit read (none) and cleared; one set, which
    // nothing here would enforce; what XNU no longer serves; and its
    // argument checks.
    u64 limit[3] = {1, 1, 1};
    r = sys6(323, 1, 11, 4, 3, (i64)limit, 0);
    kv("policy_cpu_get", err(r) == 0 && (limit[0] | limit[1] | limit[2]) == 0);
    kv("policy_cpu_set", err(sys6(323, 1, 10, 4, 3, (i64)limit, 0)));
    kv("policy_cpu_restore", err(sys6(323, 1, 2, 4, 3, 0, 0)));
    kv("policy_background", err(sys6(323, 1, 1, 1, 0, 0, 0)));
    kv("policy_scope", err(sys6(323, 9, 11, 4, 3, (i64)limit, 0)));
    kv("policy_nobody", err(sys6(323, 1, 11, 4, 3, (i64)limit, 99999)));
    kv("policy_unknown", err(sys6(323, 1, 1, 12, 0, 0, 0)));
    kv("policy_donate", err(sys6(323, 1, 10, 7, 3, 0, 0)));
}

int main(int argc, char **argv, char **envp, char **apple) {
    (void)envp;
    int fails = 0;
    char buf[1024];

    kv("argc", (u64)argc);
    ks("argv1", argc > 1 ? argv[1] : "");
    ks("apple0", apple[0]);
    int munge = 0;
    for (char **a = apple; *a; a++)
        if (prefix(*a, "ptr_munge="))
            munge = 1;
    kv("ptr_munge", (u64)munge);

    // sysctl {CTL_KERN, KERN_OSTYPE}, {CTL_HW, HW_MACHINE}: what uname reads.
    int mib[2] = {1, 1};
    u64 len = sizeof buf;
    struct ret r = sys6(SYS_sysctl, (i64)mib, 2, (i64)buf, (i64)&len, 0, 0);
    ks("ostype", r.carry ? "?" : buf);
    mib[0] = 6;
    len = sizeof buf;
    r = sys6(SYS_sysctl, (i64)mib, 2, (i64)buf, (i64)&len, 0, 0);
    ks("machine", r.carry ? "?" : buf);
    int ncpu = 0;
    len = sizeof ncpu;
    r = sys6(SYS_sysctlbyname, (i64)"hw.ncpu", 7, (i64)&ncpu, (i64)&len, 0, 0);
    kv("ncpu_ok", (u64)(!r.carry && ncpu >= 1 && len == 4));
    u64 page = 0;
    len = sizeof page;
    r = sys6(SYS_sysctlbyname, (i64)"hw.pagesize", 11, (i64)&page, (i64)&len, 0, 0);
    kv("pagesize", r.carry ? 0 : page);
    r = sys6(SYS_sysctlbyname, (i64)"no.such.name", 12, (i64)&page, (i64)&len, 0, 0);
    kv("sysctl_unknown_errno", r.carry ? (u64)r.x0 : 0);
    // What sysctl(8) does to print a value: the name's MIB ({0, 3}), that
    // MIB's name back ({0, 1}), the MIB after it ({0, 2}).
    {
        int oid[8], q[10] = {0, 3};
        char nm[64];
        len = sizeof oid;
        r = sys6(SYS_sysctl, (i64)q, 2, (i64)oid, (i64)&len, (i64)"kern.argmax", 11);
        kv("sysctl_name2oid", err(r) * 1000 + len * 100 + (u64)oid[0] * 10 + (u64)oid[1]);
        q[1] = 1, q[2] = oid[0], q[3] = oid[1];
        len = sizeof nm;
        r = sys6(SYS_sysctl, (i64)q, 4, (i64)nm, (i64)&len, 0, 0);
        ks("sysctl_oid_name", r.carry ? "?" : nm);
        q[1] = 2;
        len = sizeof oid;
        r = sys6(SYS_sysctl, (i64)q, 4, (i64)oid, (i64)&len, 0, 0);
        kv("sysctl_next", err(r) * 1000 + (u64)oid[0] * 10 + (u64)oid[1]);
        // vm.loadavg ({CTL_VM, VM_LOADAVG}): three averages and their scale.
        struct {
            u32 ldavg[3];
            i64 fscale;
        } la;
        int vm[2] = {2, 2};
        len = sizeof la;
        r = sys6(SYS_sysctl, (i64)vm, 2, (i64)&la, (i64)&len, 0, 0);
        kv("sysctl_loadavg", err(r) * 1000 + len * 10 + (u64)(la.fscale == 2048));
    }

    kv("pid", (u64)sys(SYS_getpid, 0, 0, 0));

    // A file: open, read, fstat64, F_GETPATH, close; stat64 by path.
    r = sys6(SYS_open, (i64)"/etc/darwin-probe", 0, 0, 0, 0, 0);
    if (r.carry) {
        fails++;
    } else {
        int fd = (int)r.x0;
        i64 n = sys(SYS_read, fd, (i64)buf, 64);
        if (n > 0 && buf[n - 1] == '\n')
            n--;
        buf[n > 0 ? n : 0] = 0;
        ks("read", buf);
        u8 st[144];
        r = sys6(SYS_fstat64, fd, (i64)st, 0, 0, 0, 0);
        kv("fstat_size", r.carry ? 0 : *(u64 *)(st + 96));
        kv("fstat_mode", r.carry ? 0 : *(u16 *)(st + 4));
        r = sys6(SYS_fcntl, fd, 50 /* F_GETPATH */, (i64)buf, 0, 0, 0);
        ks("getpath", r.carry ? "?" : buf);
        sys(SYS_close, fd, 0, 0);
    }
    u8 st[144];
    r = sys6(SYS_stat64, (i64)"/etc/darwin-probe", (i64)st, 0, 0, 0, 0);
    kv("stat_size", r.carry ? 0 : *(u64 *)(st + 96));
    r = sys6(SYS_open, (i64)"/no/such/file", 0, 0, 0, 0, 0);
    kv("enoent", r.carry ? (u64)r.x0 : 0);

    // A directory, read the way libc's readdir does.
    r = sys6(SYS_open, (i64)"/probe-dir", 0x100000 /* O_DIRECTORY */, 0, 0, 0, 0);
    if (!r.carry) {
        int fd = (int)r.x0;
        int seen = 0;
        u64 base = 0;
        for (;;) {
            i64 n = sys6(SYS_getdirentries64, fd, (i64)buf, sizeof buf, (i64)&base, 0, 0).x0;
            if (n <= 0)
                break;
            for (i64 at = 0; at < n;) {
                u16 reclen = *(u16 *)(buf + at + 16);
                const char *name = buf + at + 21;
                if (same(name, "alpha"))
                    seen |= 1;
                if (same(name, "beta"))
                    seen |= 2;
                if (same(name, "."))
                    seen |= 4;
                at += reclen;
            }
        }
        kv("dirents", (u64)seen);
        sys(SYS_close, fd, 0, 0);
    }

    // EVFILT_VNODE on a new file, independent of a Mac SDK or real dyld.
    i64 q = sys(SYS_kqueue, 0, 0, 0);
    i64 watched = sys(SYS_open, (i64)"/watched", 0x202 /* O_CREAT | O_RDWR */, 0600);
    struct {
        u64 ident;
        short filter;
        u16 flags;
        u32 fflags;
        i64 data;
        u64 udata;
    } change = {watched, -4, 0x21 /* ADD | CLEAR */, 6 /* WRITE | EXTEND */, 0, 0}, event;
    i64 zero[2] = {0, 0};
    r = sys6(SYS_kevent, q, (i64)&change, 1, 0, 0, 0);
    if (!r.carry && sys(SYS_write, watched, (i64)"x", 1) == 1) {
        r = sys6(SYS_kevent, q, 0, 0, (i64)&event, 1, (i64)zero);
        kv("vnode", !r.carry && r.x0 == 1 && event.ident == watched ? event.fflags : 0);
    }
    sys(SYS_close, watched, 0, 0);
    sys(SYS_close, q, 0, 0);

    // Mach: the task's own port, a fresh one, the clock.
    i64 task = trap(28, 0, 0, 0, 0);
    kv("task_self", (u64)task);
    u32 found = 0;
    i64 pid = sys(SYS_getpid, 0, 0, 0);
    kv("task_for_pid", trap(45, task, pid, (i64)&found, 0) == 0 && found == task);
    kv("reply_port_ok", (u64)(trap(26, 0, 0, 0, 0) != 0));
    u64 t0 = (u64)trap(3, 0, 0, 0, 0);
    u64 t1 = (u64)trap(3, 0, 0, 0, 0);
    kv("abstime_monotonic", (u64)(t1 >= t0 && t0 > 0));
    u32 tb[2] = {0, 0};
    kv("timebase_kr", (u64)trap(89, (i64)tb, 0, 0, 0));
    kv("timebase", (u64)tb[0] * 1000 + tb[1]);

    // The TSD base: the platform call sets TPIDRRO_EL0.
    u64 tsd = (u64)(buf + 64) & ~(u64)7;
    {
        register u64 x0 __asm__("x0") = tsd;
        register u64 x3 __asm__("x3") = 2;
        register u64 x16 __asm__("x16") = 0x80000000;
        __asm__ volatile("svc #0x80" : "+r"(x0) : "r"(x3), "r"(x16) : "memory", "cc");
    }
    u64 ro;
    __asm__ volatile("mrs %0, tpidrro_el0" : "=r"(ro));
    kv("tsd", (u64)(ro == tsd));

    // Memory: mmap lands on a 16 KiB page; mach_vm_allocate too.
    r = sys6(SYS_mmap, 0, 0x8000, 3, 0x1002 /* MAP_ANON|MAP_PRIVATE */, -1, 0);
    if (r.carry) {
        kv("mmap", 0);
    } else {
        char *p = (char *)r.x0;
        p[0] = 'x';
        p[0x7fff] = 'y';
        kv("mmap_aligned", (u64)((r.x0 & 0x3fff) == 0 && p[0] == 'x'));
        kv("munmap", (u64)!sys6(SYS_munmap, r.x0, 0x8000, 0, 0, 0, 0).carry);
    }
    u64 va = 0;
    i64 kr = trap(10, trap(28, 0, 0, 0, 0), (i64)&va, 0x10000, 1 /* ANYWHERE */);
    kv("vm_allocate_kr", (u64)kr);
    if (kr == 0) {
        *(volatile char *)va = 1;
        kv("vm_aligned", (u64)((va & 0x3fff) == 0));
        kv("vm_deallocate_kr", (u64)trap(12, trap(28, 0, 0, 0, 0), (i64)va, 0x10000, 0));
    }

    // Two descriptors back in x0 and x1.
    r = sys6(SYS_pipe, 0, 0, 0, 0, 0, 0);
    if (!r.carry) {
        int rd = (int)r.x0, wr = (int)r.x1;
        sys(SYS_write, wr, (i64)"abc", 3);
        i64 n = sys(SYS_read, rd, (i64)buf, sizeof buf);
        kv("pipe", (u64)(n == 3 && buf[0] == 'a' && buf[2] == 'c' && rd != wr));
        sys(SYS_close, rd, 0, 0);
        sys(SYS_close, wr, 0, 0);
    }

    kv("getentropy", (u64)!sys6(SYS_getentropy, (i64)buf, 16, 0, 0, 0, 0).carry);

    // SIGUSR1 is 30 on Darwin: bit 29 of the 32-bit set.
    u32 set = 1u << 29, cur = 0;
    sys6(SYS_sigprocmask, 1 /* SIG_BLOCK */, (i64)&set, 0, 0, 0, 0);
    sys6(SYS_sigprocmask, 1, 0, (i64)&cur, 0, 0, 0);
    kv("sigmask", (u64)cur);

    u64 rl[2] = {0, 0};
    r = sys6(SYS_getrlimit, 8 /* RLIMIT_NOFILE */, (i64)rl, 0, 0, 0, 0);
    kv("rlimit_nofile_ok", (u64)(!r.carry && rl[0] > 0));

    // Nobody waits there: ENOENT.
    u32 word = 0;
    r = sys6(SYS_ulock_wake, 1, (i64)&word, 0, 0, 0, 0);
    kv("ulock_wake", r.carry ? (u64)r.x0 : 0);
    psynch();

    files();
    locks_and_ttys();
    waits();
    procs();

    out("hello from darwin\n");
    (void)hex;
    return fails;
}
