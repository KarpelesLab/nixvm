// Tasks and threads through their Mach ports on nixvm's Darwin personality
// (docs/darwin.md): what `ps`, a profiler and a debugger ask.
//
// Of itself: `task_info`, `task_threads`, `thread_info`. Of a thread of its
// own: `thread_suspend` (it stops), `thread_get_state` (where it is),
// `thread_set_state` (it goes somewhere else, with an argument),
// `thread_resume`. Of a child, through the port `task_for_pid` gives its
// parent: its PID and name port, its threads, its sizes, its suspension;
// its memory read (both ways, and copied into the parent by mach_vm_remap),
// found by region, its pages told resident, protected and written (the
// child exits with what the parent wrote); its main thread's registers
// read, and set while it sleeps in a call (it exits from where the parent
// sent it). And who may not: nobody has launchd's port, and a process of
// another user doesn't get its parent's.
//
// One line per part, compared by tests/darwin.rs. Built with the Mac's own
// clang and run against the host's macOS root.
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <ptrauth.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern int pid_for_task(mach_port_name_t task, int *pid);
extern kern_return_t task_name_for_pid(mach_port_name_t target, int pid, mach_port_name_t *name);

static volatile unsigned long spins;
static volatile unsigned long landed_with;
static volatile int go;
static volatile int answer = 7;
static char secret[32] = "the child's own words";

static void *spin(void *arg) {
    for (;;) spins++;
    return arg;
}

// Where a thread is sent by thread_set_state: it says what it was handed
// and ends.
static void landing(unsigned long arg) {
    landed_with = arg;
    pthread_exit(NULL);
}

static void leave(unsigned long code) { _exit((int)code); }

static int thread_state(thread_act_t t, arm_thread_state64_t *s) {
    mach_msg_type_number_t n = ARM_THREAD_STATE64_COUNT;
    return thread_get_state(t, ARM_THREAD_STATE64, (thread_state_t)s, &n) == KERN_SUCCESS &&
           n == ARM_THREAD_STATE64_COUNT;
}

static void own_task(void) {
    mach_port_t task = mach_task_self();
    struct mach_task_basic_info bi;
    mach_msg_type_number_t n = MACH_TASK_BASIC_INFO_COUNT;
    kern_return_t r = task_info(task, MACH_TASK_BASIC_INFO, (task_info_t)&bi, &n);
    int sizes = r == KERN_SUCCESS && bi.virtual_size >= bi.resident_size &&
                bi.resident_size >= 64 * 1024 && bi.suspend_count == 0;
    task_vm_info_data_t vi;
    n = TASK_VM_INFO_COUNT;
    r = task_info(task, TASK_VM_INFO, (task_info_t)&vi, &n);
    int vm = r == KERN_SUCCESS && n >= TASK_VM_INFO_REV0_COUNT && vi.page_size == (int)getpagesize() &&
             vi.region_count > 3 && vi.phys_footprint > 0;
    thread_act_array_t list = NULL;
    mach_msg_type_number_t count = 0;
    r = task_threads(task, &list, &count);
    int threads = r == KERN_SUCCESS && count == 1;
    thread_act_t me = mach_thread_self();
    int same = threads && list[0] == me;
    thread_identifier_info_data_t ii;
    n = THREAD_IDENTIFIER_INFO_COUNT;
    r = thread_info(me, THREAD_IDENTIFIER_INFO, (thread_info_t)&ii, &n);
    uint64_t tid = 0;
    pthread_threadid_np(NULL, &tid);
    int ident = r == KERN_SUCCESS && ii.thread_id == tid && ii.thread_handle != 0 &&
                ii.dispatch_qaddr > ii.thread_handle && ii.dispatch_qaddr - ii.thread_handle < 4096;
    thread_basic_info_data_t tb;
    n = THREAD_BASIC_INFO_COUNT;
    r = thread_info(me, THREAD_BASIC_INFO, (thread_info_t)&tb, &n);
    int basic = r == KERN_SUCCESS && tb.run_state == TH_STATE_RUNNING && tb.suspend_count == 0;
    thread_extended_info_data_t te;
    n = THREAD_EXTENDED_INFO_COUNT;
    r = thread_info(me, THREAD_EXTENDED_INFO, (thread_info_t)&te, &n);
    int ext = r == KERN_SUCCESS && te.pth_run_state == TH_STATE_RUNNING && te.pth_name[0] == 0;
    n = THREAD_BASIC_INFO_COUNT;
    int bad = thread_info(me, 99, (thread_info_t)&tb, &n) == KERN_INVALID_ARGUMENT;
    printf("own sizes=%d vm=%d threads=%d same=%d ident=%d basic=%d ext=%d bad_flavor=%d\n", sizes,
           vm, threads, same, ident, basic, ext, bad);
}

static void own_thread(void) {
    pthread_t th;
    pthread_create(&th, NULL, spin, NULL);
    thread_act_t t = pthread_mach_thread_np(th);
    while (spins == 0) usleep(1000);
    thread_act_array_t list = NULL;
    mach_msg_type_number_t count = 0;
    task_threads(mach_task_self(), &list, &count);
    int listed = count == 2 && (list[0] == t || list[1] == t);

    int suspended = thread_suspend(t) == KERN_SUCCESS;
    usleep(20000);
    unsigned long a = spins;
    usleep(50000);
    int stopped = spins == a;
    thread_basic_info_data_t tb;
    mach_msg_type_number_t n = THREAD_BASIC_INFO_COUNT;
    thread_info(t, THREAD_BASIC_INFO, (thread_info_t)&tb, &n);
    int told = tb.suspend_count == 1 && tb.run_state == TH_STATE_STOPPED;

    arm_thread_state64_t s;
    int got = thread_state(t, &s);
    char *base = pthread_get_stackaddr_np(th);
    size_t size = pthread_get_stacksize_np(th);
    uint64_t sp = arm_thread_state64_get_sp(s), pc = arm_thread_state64_get_pc(s);
    int where = got && sp < (uint64_t)base && sp >= (uint64_t)base - size && pc != 0;
    arm_neon_state64_t ns;
    n = ARM_NEON_STATE64_COUNT;
    int neon = thread_get_state(t, ARM_NEON_STATE64, (thread_state_t)&ns, &n) == KERN_SUCCESS &&
               n == ARM_NEON_STATE64_COUNT;
    n = 4;
    int small = thread_get_state(t, ARM_THREAD_STATE64, (thread_state_t)&s, &n) != KERN_SUCCESS;
    thread_state(t, &s);

    // Resumed as it was, it spins on.
    int resumed = thread_resume(t) == KERN_SUCCESS;
    usleep(20000);
    int runs = spins != a;
    int over = thread_resume(t) == KERN_FAILURE;

    // Sent elsewhere with an argument.
    thread_suspend(t);
    thread_state(t, &s);
    s.__x[0] = 0x5eed;
    arm_thread_state64_set_pc_fptr(s, &landing);
    int set = thread_set_state(t, ARM_THREAD_STATE64, (thread_state_t)&s,
                               ARM_THREAD_STATE64_COUNT) == KERN_SUCCESS;
    thread_resume(t);
    pthread_join(th, NULL);
    printf("thread listed=%d suspended=%d stopped=%d told=%d where=%d neon=%d small=%d resumed=%d "
           "runs=%d over=%d set=%d landed=%d\n",
           listed, suspended, stopped, told, where, neon, small, resumed, runs, over, set,
           landed_with == 0x5eed);
}

// A child that waits to be told to go, then exits with `answer`.
static pid_t waiting_child(void) {
    pid_t pid = fork();
    if (pid == 0) {
        while (!go) usleep(2000);
        _exit(answer);
    }
    return pid;
}

static int exit_code(pid_t pid) {
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st);
}

static void child_memory(void) {
    pid_t pid = waiting_child();
    mach_port_t task = MACH_PORT_NULL, name = MACH_PORT_NULL;
    int port = task_for_pid(mach_task_self(), pid, &task) == KERN_SUCCESS && task != mach_task_self();
    int found = -1;
    int is = pid_for_task(task, &found) == KERN_SUCCESS && found == pid;
    int named = task_name_for_pid(mach_task_self(), pid, &name) == KERN_SUCCESS;
    found = -1;
    named = named && pid_for_task(name, &found) == KERN_SUCCESS && found == pid;
    // A name port tells the basics and nothing else.
    struct mach_task_basic_info bi;
    mach_msg_type_number_t n = MACH_TASK_BASIC_INFO_COUNT;
    int name_info = task_info(name, MACH_TASK_BASIC_INFO, (task_info_t)&bi, &n) == KERN_SUCCESS;
    char buf[sizeof secret];
    mach_vm_size_t got = 0;
    int name_only =
        mach_vm_read_overwrite(name, (mach_vm_address_t)secret, sizeof secret, (mach_vm_address_t)buf,
                               &got) != KERN_SUCCESS;
    thread_act_array_t list = NULL;
    mach_msg_type_number_t count = 0;
    int threads = task_threads(task, &list, &count) == KERN_SUCCESS && count == 1;

    n = MACH_TASK_BASIC_INFO_COUNT;
    int info = task_info(task, MACH_TASK_BASIC_INFO, (task_info_t)&bi, &n) == KERN_SUCCESS &&
               bi.resident_size > 0 && bi.suspend_count == 0;
    int held = task_suspend(task) == KERN_SUCCESS;
    n = MACH_TASK_BASIC_INFO_COUNT;
    task_info(task, MACH_TASK_BASIC_INFO, (task_info_t)&bi, &n);
    held = held && bi.suspend_count == 1 && task_resume(task) == KERN_SUCCESS &&
           task_resume(task) == KERN_FAILURE;
    // The same with a token, and where its dyld keeps the image list.
    task_suspension_token_t token = MACH_PORT_NULL;
    int token_ok = task_suspend2(task, &token) == KERN_SUCCESS && token != MACH_PORT_NULL;
    n = MACH_TASK_BASIC_INFO_COUNT;
    task_info(task, MACH_TASK_BASIC_INFO, (task_info_t)&bi, &n);
    token_ok = token_ok && bi.suspend_count == 1 && task_resume2(token) == KERN_SUCCESS;
    n = MACH_TASK_BASIC_INFO_COUNT;
    task_info(task, MACH_TASK_BASIC_INFO, (task_info_t)&bi, &n);
    token_ok = token_ok && bi.suspend_count == 0;
    struct task_dyld_info di;
    n = TASK_DYLD_INFO_COUNT;
    int dyld = task_info(task, TASK_DYLD_INFO, (task_info_t)&di, &n) == KERN_SUCCESS &&
               di.all_image_info_format == TASK_DYLD_ALL_IMAGE_INFO_64 && di.all_image_info_size >= 64;
    unsigned version = 0;
    dyld = dyld && mach_vm_read_overwrite(task, di.all_image_info_addr, sizeof version,
                                          (mach_vm_address_t)&version, &got) == KERN_SUCCESS &&
           version >= 15;
    printf("child port=%d pid=%d name=%d name_info=%d name_only=%d threads=%d info=%d held=%d "
           "token=%d dyld=%d\n",
           port, is, named, name_info, name_only, threads, info, held, token_ok, dyld);

    // Its memory: the parent's own copy of `secret` changes, the child's
    // doesn't, and the child's is what is read.
    memcpy(secret, "the parent's", 13);
    memset(buf, 0, sizeof buf);
    int over = mach_vm_read_overwrite(task, (mach_vm_address_t)secret, sizeof secret,
                                      (mach_vm_address_t)buf, &got) == KERN_SUCCESS &&
               got == sizeof secret && !strcmp(buf, "the child's own words");
    vm_offset_t data = 0;
    mach_msg_type_number_t len = 0;
    int ool = mach_vm_read(task, (mach_vm_address_t)secret, sizeof secret, &data, &len) ==
                  KERN_SUCCESS &&
              len == sizeof secret && !strcmp((char *)data, "the child's own words");
    int nowhere = mach_vm_read(task, 8, 8, &data, &len) == KERN_INVALID_ADDRESS;
    // A copy of the child's page in the parent: the child's words, at the
    // same place in the page.
    mach_vm_address_t copy = 0;
    vm_prot_t cur = 0, max = 0;
    int remap = mach_vm_remap(mach_task_self(), &copy, sizeof secret, 0,
                              VM_FLAGS_ANYWHERE | VM_FLAGS_RETURN_DATA_ADDR, task,
                              (mach_vm_address_t)secret, TRUE, &cur, &max,
                              VM_INHERIT_NONE) == KERN_SUCCESS &&
                copy % getpagesize() == (mach_vm_address_t)secret % getpagesize() &&
                !strcmp((char *)copy, "the child's own words") && (cur & VM_PROT_READ);
    // The newer call is told the protection to give the copy, and gives a
    // read-only one whatever it is told under VM_FLAGS_RESILIENT_CODESIGN
    // (how the tools that look into a process ask); it answers with the
    // data's address unasked. A current protection beyond the maximum is
    // a bad argument.
    copy = 0, cur = VM_PROT_NONE, max = VM_PROT_READ;
    remap = remap &&
            mach_vm_remap_new(mach_task_self(), &copy, sizeof secret, 0,
                              VM_FLAGS_ANYWHERE | VM_FLAGS_RESILIENT_CODESIGN, task,
                              (mach_vm_address_t)secret, TRUE, &cur, &max,
                              VM_INHERIT_COPY) == KERN_SUCCESS &&
            copy % getpagesize() == (mach_vm_address_t)secret % getpagesize() &&
            cur == VM_PROT_READ && max == VM_PROT_READ &&
            !strcmp((char *)copy, "the child's own words");
    copy = 0, cur = VM_PROT_READ | VM_PROT_WRITE, max = VM_PROT_READ;
    remap = remap && mach_vm_remap_new(mach_task_self(), &copy, sizeof secret, 0, VM_FLAGS_ANYWHERE,
                                       task, (mach_vm_address_t)secret, TRUE, &cur, &max,
                                       VM_INHERIT_COPY) == KERN_INVALID_ARGUMENT;
    copy = 0, cur = VM_PROT_READ | VM_PROT_WRITE, max = VM_PROT_READ | VM_PROT_WRITE;
    remap = remap &&
            mach_vm_remap_new(mach_task_self(), &copy, sizeof secret, 0, VM_FLAGS_ANYWHERE, task,
                              (mach_vm_address_t)secret, TRUE, &cur, &max,
                              VM_INHERIT_COPY) == KERN_SUCCESS &&
            cur == (VM_PROT_READ | VM_PROT_WRITE) && !strcmp((char *)copy, "the child's own words");
    if (remap)
        ((char *)copy)[0] = 'T'; // (its own copy: the child's is as it was)
    int disposition[2] = {-1, -1};
    mach_vm_size_t pages = 2;
    int resident = mach_vm_page_range_query(task, (mach_vm_address_t)secret, 1,
                                            (mach_vm_address_t)disposition, &pages) == KERN_SUCCESS &&
                   pages == 1 && (disposition[0] & VM_PAGE_QUERY_PAGE_PRESENT) && disposition[1] == -1;

    mach_vm_address_t at = (mach_vm_address_t)secret;
    mach_vm_size_t size = 0;
    vm_region_basic_info_data_64_t ri;
    n = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object = MACH_PORT_NULL;
    kern_return_t r =
        mach_vm_region(task, &at, &size, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&ri, &n, &object);
    int region = r == KERN_SUCCESS && at <= (mach_vm_address_t)secret &&
                 at + size > (mach_vm_address_t)secret &&
                 ri.protection == (VM_PROT_READ | VM_PROT_WRITE);
    mach_vm_address_t code =
        (mach_vm_address_t)ptrauth_strip((void *)&child_memory, ptrauth_key_function_pointer);
    at = code;
    natural_t depth = 8;
    vm_region_submap_info_data_64_t si;
    n = VM_REGION_SUBMAP_INFO_COUNT_64;
    r = mach_vm_region_recurse(task, &at, &size, &depth, (vm_region_recurse_info_t)&si, &n);
    int recurse = r == KERN_SUCCESS && at <= code && at + size > code &&
                  (si.protection & VM_PROT_EXECUTE) && !si.is_submap;
    at = ~0ull << 20;
    n = VM_REGION_BASIC_INFO_COUNT_64;
    int end = mach_vm_region(task, &at, &size, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&ri, &n,
                             &object) == KERN_INVALID_ADDRESS;

    // Protected, a write is refused; allowed again, it lands, and the
    // child exits with what was written.
    mach_vm_address_t page = (mach_vm_address_t)&answer & ~(mach_vm_address_t)(getpagesize() - 1);
    int forty_two = 42, one = 1;
    int guarded = mach_vm_protect(task, page, getpagesize(), FALSE, VM_PROT_READ) == KERN_SUCCESS &&
                  mach_vm_write(task, (mach_vm_address_t)&answer, (vm_offset_t)&forty_two,
                                sizeof forty_two) == KERN_PROTECTION_FAILURE &&
                  mach_vm_protect(task, page, getpagesize(), FALSE, VM_PROT_READ | VM_PROT_WRITE) ==
                      KERN_SUCCESS;
    int wrote = mach_vm_write(task, (mach_vm_address_t)&answer, (vm_offset_t)&forty_two,
                              sizeof forty_two) == KERN_SUCCESS &&
                mach_vm_write(task, (mach_vm_address_t)&go, (vm_offset_t)&one, sizeof one) ==
                    KERN_SUCCESS;
    printf("memory overwrite=%d ool=%d nowhere=%d remap=%d resident=%d region=%d recurse=%d end=%d "
           "guarded=%d wrote=%d own_untouched=%d code=%d\n",
           over, ool, nowhere, remap, resident, region, recurse, end, guarded, wrote,
           answer == 7 && go == 0, exit_code(pid));
}

static void child_registers(void) {
    pid_t pid = waiting_child();
    mach_port_t task = MACH_PORT_NULL;
    task_for_pid(mach_task_self(), pid, &task);
    thread_act_array_t list = NULL;
    mach_msg_type_number_t count = 0;
    task_threads(task, &list, &count);
    usleep(20000); // (it is in its usleep by now)
    arm_thread_state64_t s;
    int got = count == 1 && thread_suspend(list[0]) == KERN_SUCCESS && thread_state(list[0], &s);
    // The child's stack is where the parent's is: it was forked.
    uint64_t sp = arm_thread_state64_get_sp(s);
    char *base = pthread_get_stackaddr_np(pthread_self());
    int where = got && sp < (uint64_t)base && sp > (uint64_t)base - (8u << 20);
    s.__x[0] = 77;
    arm_thread_state64_set_pc_fptr(s, &leave);
    int set = thread_set_state(list[0], ARM_THREAD_STATE64, (thread_state_t)&s,
                               ARM_THREAD_STATE64_COUNT) == KERN_SUCCESS &&
              thread_resume(list[0]) == KERN_SUCCESS;
    printf("registers got=%d where=%d set=%d code=%d\n", got, where, set, exit_code(pid));
}

static void who_may(void) {
    mach_port_t task = MACH_PORT_NULL;
    int launchd = task_for_pid(mach_task_self(), 1, &task) != KERN_SUCCESS;
    int nobody = task_for_pid(mach_task_self(), 99999, &task) == KERN_FAILURE;
    // Another user's process doesn't get its parent's port (told by its
    // exit code: 0 refused, 1 given, 2 if it couldn't change user).
    pid_t pid = fork();
    if (pid == 0) {
        if (setgid(12345) || setuid(12345)) _exit(2);
        mach_port_t parent = MACH_PORT_NULL;
        _exit(task_for_pid(mach_task_self(), getppid(), &parent) == KERN_SUCCESS);
    }
    int code = exit_code(pid);
    printf("who launchd=%d nobody=%d other_user=%s\n", launchd, nobody,
           code == 0 ? "refused" : code == 1 ? "given" : "untried");
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    own_task();
    own_thread();
    child_memory();
    child_registers();
    who_may();
    printf("done\n");
    return 0;
}
