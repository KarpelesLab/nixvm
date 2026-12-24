// What the host port tells of the machine, its clocks, and the Mach calls
// around them, asked the way libsystem's MIG stubs ask (no libSystem): one
// `key=value` line per check for tests/darwin.rs (arm64, on rsemu) and
// tests/darwin/x86.rs (x86-64, on KVM and rsemu) to compare.

#include "mig.h"

enum { TRAP_clock_sleep = -62 };
// Routines of the mach_host, host_priv, processor_set, clock and iokit
// subsystems.
enum {
    host_info = 200, host_page_size = 202, host_processor_info = 204, host_get_io_main = 205,
    host_get_clock_service = 206, host_statistics = 216, host_statistics64 = 219,
    host_processor_sets = 419, host_processor_set_priv = 420, processor_set_tasks = 4005,
    processor_set_tasks_with_flavor = 4010, clock_get_time = 1000, clock_get_attributes = 1001,
    io_iterator_next = 2802, io_service_get_matching_services = 2804, io_server_version = 2877,
    io_service_get_matching_services_bin = 2881, io_service_add_notification_bin_64 = 2884,
};
enum { HOST_BASIC_INFO = 1, HOST_LOAD_INFO = 1, HOST_VM_INFO = 2, HOST_CPU_LOAD_INFO = 3,
       HOST_VM_INFO64 = 4, PROCESSOR_CPU_LOAD_INFO = 2 };

// A request of `flavor` with room for `count` words: the routine's return
// code, its words from m.w[10], their count in m.w[9].
static i64 stats(u32 host, i32 id, u32 flavor, u32 count) {
    m.w[8] = flavor;
    m.w[9] = count;
    return rpc(host, id, 4, 0);
}

// The port a complex reply carries first.
static u32 reply_right(void) { return m.w[7]; }

// A dictionary of one entry in the binary serialization: its signature, a
// dictionary of one (the last of its collection), the key "IOProviderClass"
// as a symbol, the value "IOMedia" as a string.
static const u32 matching[] = {
    0xd3,       0x81000001, 0x08000010, 0x72504f49, 0x6469766f,
    0x6c437265, 0x00737361, 0x89000007, 0x654d4f49, 0x00616964,
};

static void registry(u32 host) {
    i64 r = rpc(host, host_get_io_main, 2, 0);
    u32 io = r ? 0 : reply_right();
    kv("io_main", io != 0);
    r = rpc(io, io_server_version, 2, 0);
    kv("io_version", r ? (u64)r : get64(9));
    // Matching: its bytes after their count.
    m.w[8] = sizeof matching;
    for (u32 i = 0; i < sizeof matching / 4; i++)
        m.w[9 + i] = matching[i];
    r = rpc(io, io_service_get_matching_services_bin, 3 + sizeof matching / 4, 0);
    kv("io_match", r ? (u64)(u32)r : reply_right());
    m.w[8] = 8;
    m.w[9] = 0x12345678;
    m.w[10] = 0;
    kv("io_match_garbage", (u32)rpc(io, io_service_get_matching_services_bin, 5, 0));
    m.w[8] = 0;
    m.w[9] = 4;
    m.w[10] = 0;
    kv("io_match_string", (u32)rpc(io, io_service_get_matching_services, 5, 0));
    // A notification of services to come: the port to tell, the kind as a
    // string, the dictionary, no reference words.
    m.w[6] = 1;
    m.w[7] = reply_port;
    m.w[8] = 0;
    m.w[9] = 20 << 16; // MACH_MSG_PORT_DESCRIPTOR, MAKE_SEND
    m.w[10] = 0;       // NDR
    m.w[11] = 1;
    m.w[12] = 0;
    m.w[13] = 20; // "IOServiceFirstMatch" and its NUL
    m.w[14] = 0x65534f49;
    m.w[15] = 0x63697672;
    m.w[16] = 0x72694665;
    m.w[17] = 0x614d7473;
    m.w[18] = 0x00686374;
    m.w[19] = sizeof matching;
    for (u32 i = 0; i < sizeof matching / 4; i++)
        m.w[20 + i] = matching[i];
    m.w[20 + sizeof matching / 4] = 0;
    r = rpc(io, io_service_add_notification_bin_64, 15 + sizeof matching / 4, 1);
    u32 iter = r ? 0 : reply_right();
    kv("io_notify", iter != 0);
    kv("io_next", (u32)rpc(iter, io_iterator_next, 2, 0));
}

// The tasks the processor set lists for `flavor`: how many, or 10000 and
// the refusal.
static u64 listed(u32 host, u32 flavor) {
    i64 r = rpc(host, host_processor_sets, 2, 0);
    if (r)
        return 10000 + (u64)r;
    u32 name = *(u32 *)get64(7);
    m.w[6] = 1;
    m.w[7] = name;
    m.w[8] = 0;
    m.w[9] = 19 << 16; // COPY_SEND
    r = rpc(host, host_processor_set_priv, 4, 1);
    if (r)
        return 20000 + (u64)r;
    u32 set = reply_right();
    m.w[8] = flavor;
    r = rpc(set, processor_set_tasks_with_flavor, 3, 0);
    return r ? 30000 + (u64)r : m.w[13];
}

static void clocks(u32 host, u32 self) {
    m.w[8] = 0; // SYSTEM_CLOCK
    i64 r = rpc(host, host_get_clock_service, 3, 0);
    u32 sys = r ? 0 : reply_right();
    m.w[8] = 1; // CALENDAR_CLOCK
    r = rpc(host, host_get_clock_service, 3, 0);
    u32 cal = r ? 0 : reply_right();
    kv("clock_ports", sys != 0 && cal != 0);
    m.w[8] = 2;
    kv("clock_unknown", (u64)rpc(host, host_get_clock_service, 3, 0));
    r = rpc(sys, clock_get_time, 2, 0);
    u64 up = (u64)m.w[9] * 1000000000 + m.w[10];
    kv("clock_time", r == 0 && m.w[10] < 1000000000);
    r = rpc(cal, clock_get_time, 2, 0);
    // The date: after 2020.
    kv("calendar_time", r == 0 && m.w[9] > 1577836800);
    m.w[8] = 1; // CLOCK_GET_TIME_RES
    m.w[9] = 1;
    r = rpc(sys, clock_get_attributes, 4, 0);
    kv("clock_res", r ? (u64)r : m.w[10]);
    m.w[8] = 9;
    m.w[9] = 1;
    kv("clock_bad_attr", (u64)rpc(sys, clock_get_attributes, 4, 0));

    // A sleep on the system clock: for a while (TIME_RELATIVE, 1), until
    // a time (TIME_ABSOLUTE, 0), and the time told when it ends.
    u32 woke[2] = {0, 0};
    r = call(TRAP_clock_sleep, 0, 1, 0, 2000000, (i64)woke, 0, 0);
    u64 after = (u64)woke[0] * 1000000000 + woke[1];
    kv("sleep_for", r == 0 && after >= up + 2000000);
    u64 until = after + 3000000;
    r = call(TRAP_clock_sleep, sys, 0, (i64)(until / 1000000000), (i64)(until % 1000000000),
             (i64)woke, 0, 0);
    kv("sleep_until", r == 0 && (u64)woke[0] * 1000000000 + woke[1] >= until);
    // A time already past is no sleep.
    r = call(TRAP_clock_sleep, sys, 0, 0, 1, (i64)woke, 0, 0);
    kv("sleep_past", r == 0 && (u64)woke[0] * 1000000000 + woke[1] >= until);
    kv("sleep_calendar", (u64)call(TRAP_clock_sleep, cal, 1, 0, 1000, (i64)woke, 0, 0));
    kv("sleep_no_clock", (u64)call(TRAP_clock_sleep, self, 1, 0, 1000, (i64)woke, 0, 0));
    kv("sleep_bad_kind", (u64)call(TRAP_clock_sleep, sys, 2, 0, 1000, (i64)woke, 0, 0));
    kv("sleep_bad_time", (u64)call(TRAP_clock_sleep, sys, 1, 0, 1000000000, (i64)woke, 0, 0));
}

int main(void) {
    reply_port = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);
    u32 self = (u32)call(TRAP_task_self, 0, 0, 0, 0, 0, 0, 0);
    u32 host = (u32)call(TRAP_host_self, 0, 0, 0, 0, 0, 0, 0);

    i64 r = rpc(host, host_page_size, 2, 0);
    u64 page = r ? 0 : get64(9);
    kv("page_size", page == PAGE);
    // HOST_BASIC_INFO: max_cpus, avail_cpus, a 32-bit memory size, ..., and
    // (the last two words of 12) the 64-bit one.
    r = stats(host, host_info, HOST_BASIC_INFO, 12);
    u32 cpus = m.w[10];
    u64 memory = get64(20);
    kv("basic_info", r == 0 && m.w[9] == 12 && cpus > 0 && memory >= 1 << 20);

    // The machine's memory: free, active, inactive and wired pages are
    // within it and most of it.
    r = stats(host, host_statistics64, HOST_VM_INFO64, 40);
    u64 pages = (u64)m.w[10] + m.w[11] + m.w[12] + m.w[13];
    kv("vm_info64", r == 0 && m.w[9] == 40 && m.w[10] > 0 && pages * page <= memory
                        && pages * page > memory / 2);
    // File-backed and anonymous pages: the inactive and the active ones.
    kv("vm_info64_kinds", m.w[10 + 34] == m.w[12] && m.w[10 + 35] == m.w[11]);
    // An older caller's structure; one too small for any; the 32-bit one;
    // and what host_statistics itself doesn't have.
    r = stats(host, host_statistics64, HOST_VM_INFO64, 38);
    kv("vm_info64_rev1", r ? (u64)r : m.w[9]);
    kv("vm_info64_short", (u64)stats(host, host_statistics64, HOST_VM_INFO64, 23));
    r = stats(host, host_statistics, HOST_VM_INFO, 15);
    kv("vm_info", r == 0 && m.w[9] == 15 && m.w[10] > 0);
    kv("vm_info64_old", (u64)stats(host, host_statistics, HOST_VM_INFO64, 40));
    kv("stats_unknown", (u64)stats(host, host_statistics64, 99, 40));

    // CPU time: user, system, idle and nice ticks, the user ones going up
    // as this program runs.
    r = stats(host, host_statistics, HOST_CPU_LOAD_INFO, 4);
    u32 before = m.w[10];
    kv("cpu_load", r == 0 && m.w[9] == 4);
    u32 now = before;
    for (u32 i = 0; i < 4000000 && now == before; i++) {
        for (volatile u32 spin = 0; spin < 20000; spin++)
            ;
        stats(host, host_statistics, HOST_CPU_LOAD_INFO, 4);
        now = m.w[10];
    }
    kv("cpu_rises", now > before);
    r = stats(host, host_statistics, HOST_LOAD_INFO, 6);
    kv("load_info", r == 0 && m.w[9] == 6 && m.w[13] == cpus * 1000);

    // Every CPU's ticks, out of line: four words each.
    m.w[8] = PROCESSOR_CPU_LOAD_INFO;
    r = rpc(host, host_processor_info, 3, 0);
    kv("processor_info", r == 0 && m.w[13] == cpus && m.w[14] == 4 * cpus && m.w[10] == 16 * cpus
                             && ((u32 *)get64(7))[0] > 0);
    m.w[8] = 99;
    kv("processor_unknown", (u64)rpc(host, host_processor_info, 3, 0));

    registry(host);

    // The processor set: root's way to every task, this one among them
    // (TASK_FLAVOR_READ, 1); nobody else's.
    kv("pset_tasks", listed(host, 1) - 1 < 64);
    kv("pset_bad_flavor", listed(host, 9));
    i64 pid = do_fork();
    if (pid == 0) {
        // (A forked child has none of its parent's receive rights.)
        reply_port = (u32)call(TRAP_reply_port, 0, 0, 0, 0, 0, 0, 0);
        host = (u32)call(TRAP_host_self, 0, 0, 0, 0, 0, 0, 0);
        call(SYS_setuid, 501, 0, 0, 0, 0, 0, 0);
        leave(listed(host, 1) == 10004);
    }
    kv("pset_user_refused", exit_code(pid));

    clocks(host, self);
    return 0;
}
