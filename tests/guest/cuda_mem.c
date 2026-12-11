/*
 * Host memory and the GPU, for `tests/nvidia.rs`: cuMemHostRegister of
 * every kind of mapping (anonymous, shared anonymous, a memfd, a file's
 * private and shared mappings, memory CUDA itself allocated, a range
 * registered twice or again after cuMemHostUnregister), managed memory
 * (cuMemAllocManaged, touched by the host and a kernel), and the
 * peer-to-peer and memory attributes of device 0. Prints one `name = value`
 * line per case — the same on the host as in a guest, but for what the
 * guest can't have: PAGEABLE_MEMORY_ACCESS (nixvm runs UVM in
 * multi-process sharing mode, so the GPU never reaches pageable memory) and
 * registering a memfd's shared mapping (its pages are the file's, which
 * nixvm can't hand the driver) — then `PASS` if what must work did.
 *
 * Registered memory is checked through the GPU: a kernel adds 1 to each
 * word through the registered range's device pointer, and the host reads
 * the result where it wrote the input.
 *
 *     gcc -O2 -o /tmp/cuda_mem tests/guest/cuda_mem.c -ldl && /tmp/cuda_mem /var/tmp
 *
 * The argument is a directory for the file-backed cases (not a tmpfs, whose
 * files are shared memory to the kernel).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;

#define CU_MEMHOSTREGISTER_DEVICEMAP 0x02
#define CU_MEMHOSTREGISTER_READ_ONLY 0x08
#define CU_MEM_ATTACH_GLOBAL 0x1

static void *lib;
static int failed;

static void *sym(const char *name)
{
	void *p = dlsym(lib, name);
	if (!p) {
		printf("FAIL: no %s in libcuda\n", name);
		exit(1);
	}
	return p;
}

/* What must be so (on the host as in a guest). */
static void expect(int ok, const char *what)
{
	if (!ok) {
		printf("FAIL: %s\n", what);
		failed = 1;
	}
}

static void check(CUresult r, const char *what)
{
	if (r != 0) {
		printf("FAIL: %s = %d\n", what, r);
		exit(1);
	}
}

static const char ptx[] =
    ".version 7.0\n"
    ".target sm_52\n"
    ".address_size 64\n"
    ".visible .entry inc(.param .u64 p, .param .u32 n)\n"
    "{\n"
    "  .reg .u32 %r<6>;\n"
    "  .reg .u64 %rd<4>;\n"
    "  .reg .pred %q;\n"
    "  ld.param.u64 %rd1, [p];\n"
    "  ld.param.u32 %r1, [n];\n"
    "  mov.u32 %r2, %ctaid.x;\n"
    "  mov.u32 %r3, %ntid.x;\n"
    "  mov.u32 %r4, %tid.x;\n"
    "  mad.lo.u32 %r2, %r2, %r3, %r4;\n"
    "  setp.ge.u32 %q, %r2, %r1;\n"
    "  @%q bra done;\n"
    "  cvta.to.global.u64 %rd1, %rd1;\n"
    "  mul.wide.u32 %rd2, %r2, 4;\n"
    "  add.u64 %rd3, %rd1, %rd2;\n"
    "  ld.global.u32 %r5, [%rd3];\n"
    "  add.u32 %r5, %r5, 1;\n"
    "  st.global.u32 [%rd3], %r5;\n"
    "done:\n"
    "  ret;\n"
    "}\n";

static CUresult (*cuMemHostRegister)(void *, size_t, unsigned);
static CUresult (*cuMemHostUnregister)(void *);
static CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr *, void *, unsigned);
static CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned,
				  unsigned, unsigned, unsigned, void *, void **, void **);
static CUresult (*cuCtxSynchronize)(void);
static CUfunction inc;

enum { LEN = 1 << 20, WORDS = LEN / 4 };

/* Add 1 to the words at p (host memory the GPU reaches at d) on the GPU,
 * and check the host sees it: 0 if it does. */
static int through_gpu(uint32_t *p, CUdeviceptr d)
{
	for (uint32_t i = 0; i < WORDS; i++)
		p[i] = i * 2654435761u;
	unsigned n = WORDS;
	void *args[] = {&d, &n};
	if (cuLaunchKernel(inc, WORDS / 256, 1, 1, 256, 1, 1, 0, NULL, args, NULL) ||
	    cuCtxSynchronize())
		return -1;
	for (uint32_t i = 0; i < WORDS; i++)
		if (p[i] != i * 2654435761u + 1)
			return -2;
	return 0;
}

/* Register p, use it from the GPU, unregister: what each step said. */
static void reg(const char *name, void *p, unsigned flags, int must)
{
	CUresult r = cuMemHostRegister(p, LEN, flags | CU_MEMHOSTREGISTER_DEVICEMAP);
	int used = 99;
	if (r == 0) {
		CUdeviceptr d = 0;
		used = cuMemHostGetDevicePointer(&d, p, 0);
		if (used == 0 && !(flags & CU_MEMHOSTREGISTER_READ_ONLY))
			used = through_gpu(p, d);
		check(cuMemHostUnregister(p), "cuMemHostUnregister");
	}
	printf("register %s = %d (gpu %d)\n", name, r, used);
	if (must && (r != 0 || used != 0)) {
		printf("FAIL: %s\n", name);
		failed = 1;
	}
}

static void *map(int prot, int flags, int fd)
{
	void *p = mmap(NULL, LEN, prot, flags, fd, 0);
	if (p == MAP_FAILED) {
		perror("mmap");
		exit(1);
	}
	return p;
}

int main(int argc, char **argv)
{
	const char *dir = argc > 1 ? argv[1] : ".";
	lib = dlopen("libcuda.so.1", RTLD_NOW);
	if (!lib) {
		printf("FAIL: dlopen: %s\n", dlerror());
		return 1;
	}
	CUresult (*cuInit)(unsigned) = sym("cuInit");
	CUresult (*cuDeviceGet)(CUdevice *, int) = sym("cuDeviceGet");
	CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice) = sym("cuDeviceGetAttribute");
	CUresult (*cuDeviceCanAccessPeer)(int *, CUdevice, CUdevice) =
	    sym("cuDeviceCanAccessPeer");
	CUresult (*cuDeviceGetP2PAttribute)(int *, int, CUdevice, CUdevice) =
	    sym("cuDeviceGetP2PAttribute");
	CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice) = sym("cuCtxCreate_v2");
	CUresult (*cuCtxEnablePeerAccess)(CUcontext, unsigned) = sym("cuCtxEnablePeerAccess");
	CUresult (*cuCtxDestroy)(CUcontext) = sym("cuCtxDestroy_v2");
	CUresult (*cuModuleLoadData)(CUmodule *, const void *) = sym("cuModuleLoadData");
	CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) =
	    sym("cuModuleGetFunction");
	CUresult (*cuMemHostAlloc)(void **, size_t, unsigned) = sym("cuMemHostAlloc");
	CUresult (*cuMemFreeHost)(void *) = sym("cuMemFreeHost");
	CUresult (*cuMemAllocManaged)(CUdeviceptr *, size_t, unsigned) =
	    sym("cuMemAllocManaged");
	CUresult (*cuMemFree)(CUdeviceptr) = sym("cuMemFree_v2");
	cuMemHostRegister = sym("cuMemHostRegister_v2");
	cuMemHostUnregister = sym("cuMemHostUnregister");
	cuMemHostGetDevicePointer = sym("cuMemHostGetDevicePointer_v2");
	cuLaunchKernel = sym("cuLaunchKernel");
	cuCtxSynchronize = sym("cuCtxSynchronize");

	CUdevice dev;
	CUcontext ctx;
	CUmodule mod;
	check(cuInit(0), "cuInit");
	check(cuDeviceGet(&dev, 0), "cuDeviceGet");

	/* What device 0 says of memory and peers. */
	static const struct {
		int attr;
		const char *name;
	} attrs[] = {
	    {83, "MANAGED_MEMORY"},
	    {89, "CONCURRENT_MANAGED_ACCESS"},
	    {88, "PAGEABLE_MEMORY_ACCESS"},
	    {91, "CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM"},
	    {99, "HOST_REGISTER_SUPPORTED"},
	    {84, "MULTI_GPU_BOARD"},
	};
	for (unsigned i = 0; i < sizeof attrs / sizeof *attrs; i++) {
		int v = -1;
		CUresult r = cuDeviceGetAttribute(&v, attrs[i].attr, dev);
		printf("attr %s = %d (%d)\n", attrs[i].name, v, r);
	}
	int can = -1, p2p = -1;
	/* A device is no peer of its own: 0, CUDA_ERROR_INVALID_DEVICE and
	 * CUDA_ERROR_PEER_ACCESS_UNSUPPORTED, with one GPU or many. */
	CUresult r = cuDeviceCanAccessPeer(&can, dev, dev);
	printf("cuDeviceCanAccessPeer(0, 0) = %d (%d)\n", r, can);
	expect(r == 0 && can == 0, "cuDeviceCanAccessPeer");
	/* CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED */
	r = cuDeviceGetP2PAttribute(&p2p, 2, dev, dev);
	printf("cuDeviceGetP2PAttribute(ACCESS_SUPPORTED, 0, 0) = %d (%d)\n", r, p2p);
	expect(r == 101, "cuDeviceGetP2PAttribute");

	check(cuCtxCreate(&ctx, 0, dev), "cuCtxCreate");
	r = cuCtxEnablePeerAccess(ctx, 0);
	printf("cuCtxEnablePeerAccess(self) = %d\n", r);
	expect(r == 217, "cuCtxEnablePeerAccess");
	check(cuModuleLoadData(&mod, ptx), "cuModuleLoadData");
	check(cuModuleGetFunction(&inc, mod, "inc"), "cuModuleGetFunction");

	/* Anonymous memory, private and shared; again after unregistering. */
	void *anon = map(PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1);
	reg("anonymous", anon, 0, 1);
	reg("anonymous again", anon, 0, 1);
	void *malloced = NULL;
	if (posix_memalign(&malloced, 4096, LEN))
		return 1;
	reg("malloc", malloced, 0, 1);
	void *shared = map(PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1);
	reg("shared anonymous", shared, 0, 1);

	/* Twice: CUDA's own bookkeeping refuses the second. */
	CUresult r1 = cuMemHostRegister(anon, LEN, 0);
	CUresult r2 = cuMemHostRegister(anon, LEN, 0);
	printf("register twice = %d, %d\n", r1, r2);
	expect(r1 == 0 && r2 == 712, "register twice"); /* ALREADY_REGISTERED */
	if (r1 == 0)
		cuMemHostUnregister(anon);

	/* Part of a range moved already, part not. */
	void *two = map(PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1);
	munmap((char *)two + LEN / 2, LEN / 2);
	void *big = mmap((char *)two + LEN / 2, LEN / 2, PROT_READ | PROT_WRITE,
			 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
	(void)big;
	r1 = cuMemHostRegister(two, LEN / 2, 0);
	if (r1 == 0)
		cuMemHostUnregister(two);
	reg("half registered before", two, 0, 1);

	/* Memory CUDA allocated: pinned already. */
	void *pinned = NULL;
	check(cuMemHostAlloc(&pinned, LEN, 0), "cuMemHostAlloc");
	r = cuMemHostRegister(pinned, LEN, 0);
	printf("register cuMemHostAlloc memory = %d\n", r);
	expect(r != 0, "register cuMemHostAlloc memory");
	cuMemFreeHost(pinned);

	/* A memfd, and a file's mappings. */
	int mfd = memfd_create("cuda_mem", 0);
	if (mfd < 0 || ftruncate(mfd, LEN))
		return 1;
	reg("memfd shared", map(PROT_READ | PROT_WRITE, MAP_SHARED, mfd), 0, 0);
	reg("memfd private", map(PROT_READ | PROT_WRITE, MAP_PRIVATE, mfd), 0, 0);
	char path[4096];
	snprintf(path, sizeof path, "%s/cuda_mem.%d", dir, getpid());
	int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
	if (fd < 0 || ftruncate(fd, LEN)) {
		perror(path);
		return 1;
	}
	unlink(path);
	reg("file private", map(PROT_READ | PROT_WRITE, MAP_PRIVATE, fd), 0, 0);
	void *fshared = map(PROT_READ | PROT_WRITE, MAP_SHARED, fd);
	r = cuMemHostRegister(fshared, LEN, 0);
	printf("register file shared = %d\n", r);
	/* Linux pins no regular file's shared pages: CUDA_ERROR_INVALID_VALUE. */
	expect(r == 1, "register file shared");
	reg("file shared read-only", map(PROT_READ, MAP_SHARED, fd),
	    CU_MEMHOSTREGISTER_READ_ONLY, 0);

	/* Managed memory: written by the host, incremented by a kernel, read
	 * back by the host. */
	CUdeviceptr m = 0;
	r = cuMemAllocManaged(&m, LEN, CU_MEM_ATTACH_GLOBAL);
	int used = 99;
	if (r == 0) {
		used = through_gpu((uint32_t *)(uintptr_t)m, m);
		cuMemFree(m);
	}
	printf("managed = %d (gpu %d)\n", r, used);
	expect(r == 0 && used == 0, "managed memory");

	check(cuCtxDestroy(ctx), "cuCtxDestroy");
	if (failed)
		return 1;
	printf("PASS\n");
	return 0;
}
