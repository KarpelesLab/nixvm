/*
 * Blocking synchronization for `tests/nvidia.rs`: a context made with
 * CU_CTX_SCHED_BLOCKING_SYNC, a kernel that spins on the GPU's clock for
 * 100 ms, and cuCtxSynchronize / cuStreamSynchronize waiting for it. With
 * blocking sync the driver waits for the GPU's interrupt on an OS event
 * (poll(2) on an NVIDIA descriptor), not by spinning: each wait must last
 * the kernel's time — no less, and no more than a few milliseconds more:
 * ended by the GPU's interrupt, not by a timeout — and use little CPU.
 * Prints the waits' wall and CPU time, `SYNC-BEGIN` / `SYNC-END` around
 * them (for the host to measure its own CPU over the same span) and `PASS`.
 *
 *     gcc -O2 -o /tmp/cuda_sync tests/guest/cuda_sync.c -ldl && /tmp/cuda_sync
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;

#define CU_CTX_SCHED_BLOCKING_SYNC 0x4

static void *lib;

static void *sym(const char *name)
{
	void *p = dlsym(lib, name);
	if (!p) {
		printf("FAIL: no %s in libcuda\n", name);
		exit(1);
	}
	return p;
}

static void check(CUresult r, const char *what)
{
	if (r != 0) {
		printf("FAIL: %s = %d\n", what, r);
		exit(1);
	}
}

/* One thread spinning until the GPU's global timer has moved `ns`. */
static const char ptx[] =
    ".version 7.0\n"
    ".target sm_52\n"
    ".address_size 64\n"
    ".visible .entry spin(.param .u64 ns)\n"
    "{\n"
    "  .reg .u64 %t<4>;\n"
    "  .reg .pred %p;\n"
    "  ld.param.u64 %t3, [ns];\n"
    "  mov.u64 %t0, %globaltimer;\n"
    "  add.u64 %t1, %t0, %t3;\n"
    "loop:\n"
    "  mov.u64 %t2, %globaltimer;\n"
    "  setp.lt.u64 %p, %t2, %t1;\n"
    "  @%p bra loop;\n"
    "  ret;\n"
    "}\n";

static double ms(clockid_t c)
{
	struct timespec t;
	clock_gettime(c, &t);
	return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(void)
{
	lib = dlopen("libcuda.so.1", RTLD_NOW);
	if (!lib) {
		printf("FAIL: dlopen: %s\n", dlerror());
		return 1;
	}
	CUresult (*cuInit)(unsigned) = sym("cuInit");
	CUresult (*cuDeviceGet)(CUdevice *, int) = sym("cuDeviceGet");
	CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice) = sym("cuCtxCreate_v2");
	CUresult (*cuCtxGetFlags)(unsigned *) = sym("cuCtxGetFlags");
	CUresult (*cuCtxDestroy)(CUcontext) = sym("cuCtxDestroy_v2");
	CUresult (*cuCtxSynchronize)(void) = sym("cuCtxSynchronize");
	CUresult (*cuStreamSynchronize)(CUstream) = sym("cuStreamSynchronize");
	CUresult (*cuModuleLoadData)(CUmodule *, const void *) = sym("cuModuleLoadData");
	CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) =
	    sym("cuModuleGetFunction");
	CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned,
				   unsigned, unsigned, unsigned, CUstream, void **,
				   void **) = sym("cuLaunchKernel");

	CUdevice dev;
	CUcontext ctx;
	CUmodule mod;
	CUfunction f;
	unsigned flags = 0;
	check(cuInit(0), "cuInit");
	check(cuDeviceGet(&dev, 0), "cuDeviceGet");
	check(cuCtxCreate(&ctx, CU_CTX_SCHED_BLOCKING_SYNC, dev), "cuCtxCreate");
	check(cuCtxGetFlags(&flags), "cuCtxGetFlags");
	if ((flags & 7) != CU_CTX_SCHED_BLOCKING_SYNC) {
		printf("FAIL: context flags %#x\n", flags);
		return 1;
	}
	check(cuModuleLoadData(&mod, ptx), "cuModuleLoadData");
	check(cuModuleGetFunction(&f, mod, "spin"), "cuModuleGetFunction");

	/* A first wait: warms up whatever the driver sets up lazily. */
	uint64_t ns = 100000000;
	void *args[] = {&ns};
	check(cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, args, NULL), "cuLaunchKernel");
	check(cuCtxSynchronize(), "cuCtxSynchronize");

	enum { WAITS = 6 };
	printf("SYNC-BEGIN\n");
	fflush(stdout);
	double wall0 = ms(CLOCK_MONOTONIC), cpu0 = ms(CLOCK_PROCESS_CPUTIME_ID);
	double shortest = 1e9, longest = 0;
	for (int i = 0; i < WAITS; i++) {
		/* Out of step with the driver's own timed waits (its threads
		 * poll with timeouts too): the wait has to end on the GPU's
		 * interrupt to end on time. */
		usleep(7000 + 11000 * i);
		double t0 = ms(CLOCK_MONOTONIC);
		check(cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, args, NULL),
		      "cuLaunchKernel");
		if (i & 1)
			check(cuStreamSynchronize(NULL), "cuStreamSynchronize");
		else
			check(cuCtxSynchronize(), "cuCtxSynchronize");
		double t = ms(CLOCK_MONOTONIC) - t0;
		printf(" %.1f", t);
		if (t < shortest)
			shortest = t;
		if (t > longest)
			longest = t;
	}
	double wall = ms(CLOCK_MONOTONIC) - wall0, cpu = ms(CLOCK_PROCESS_CPUTIME_ID) - cpu0;
	printf("\nSYNC-END\n");
	printf("sync: %d waits of a 100 ms kernel: wall %.0f ms (each %.0f to %.0f), cpu %.0f ms\n",
	       WAITS, wall, shortest, longest, cpu);
	if (shortest < 90) {
		printf("FAIL: a wait returned before the kernel was done\n");
		return 1;
	}
	if (longest > 115) {
		printf("FAIL: a wait ended late: not woken by the GPU's interrupt\n");
		return 1;
	}
	if (cpu > wall / 4) {
		printf("FAIL: the waits spun (cpu %.0f of %.0f ms)\n", cpu, wall);
		return 1;
	}
	check(cuCtxDestroy(ctx), "cuCtxDestroy");
	printf("PASS\n");
	return 0;
}
