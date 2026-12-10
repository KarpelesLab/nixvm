/*
 * CUDA driver API probe for `tests/nvidia.rs`: dlopen libcuda.so.1, bring up
 * the driver, name the device, make a context, and round-trip a buffer
 * through device memory (and, with a PTX JIT, through a kernel that adds 1
 * to each word). Prints `PASS` at the end.
 *
 * No CUDA headers: the few entry points are declared here (their ABI is the
 * driver API's, stable since CUDA 4: the `_v2` names take 64-bit sizes and
 * device pointers). Runs on the host too:
 *
 *     gcc -O2 -o /tmp/cuda_probe tests/guest/cuda_probe.c -ldl && /tmp/cuda_probe
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;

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
		const char *s = "?";
		CUresult (*errstr)(CUresult, const char **) =
		    (CUresult(*)(CUresult, const char **))dlsym(lib, "cuGetErrorString");
		if (errstr)
			errstr(r, &s);
		printf("FAIL: %s = %d (%s)\n", what, r, s);
		exit(1);
	}
}

/* A kernel adding 1 to n 32-bit words at p. */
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

int main(void)
{
	lib = dlopen("libcuda.so.1", RTLD_NOW);
	if (!lib) {
		printf("FAIL: dlopen: %s\n", dlerror());
		return 1;
	}
	CUresult (*cuInit)(unsigned) = sym("cuInit");
	CUresult (*cuDriverGetVersion)(int *) = sym("cuDriverGetVersion");
	CUresult (*cuDeviceGetCount)(int *) = sym("cuDeviceGetCount");
	CUresult (*cuDeviceGet)(CUdevice *, int) = sym("cuDeviceGet");
	CUresult (*cuDeviceGetName)(char *, int, CUdevice) = sym("cuDeviceGetName");
	CUresult (*cuDeviceTotalMem)(size_t *, CUdevice) = sym("cuDeviceTotalMem_v2");
	CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice) = sym("cuCtxCreate_v2");
	CUresult (*cuCtxDestroy)(CUcontext) = sym("cuCtxDestroy_v2");
	CUresult (*cuCtxSynchronize)(void) = sym("cuCtxSynchronize");
	CUresult (*cuMemAlloc)(CUdeviceptr *, size_t) = sym("cuMemAlloc_v2");
	CUresult (*cuMemFree)(CUdeviceptr) = sym("cuMemFree_v2");
	CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t) = sym("cuMemcpyHtoD_v2");
	CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t) = sym("cuMemcpyDtoH_v2");
	CUresult (*cuModuleLoadData)(CUmodule *, const void *) = sym("cuModuleLoadData");
	CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) =
	    sym("cuModuleGetFunction");
	CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned,
				   unsigned, unsigned, unsigned, void *, void **,
				   void **) = sym("cuLaunchKernel");

	check(cuInit(0), "cuInit");
	int ver = 0, count = 0;
	check(cuDriverGetVersion(&ver), "cuDriverGetVersion");
	check(cuDeviceGetCount(&count), "cuDeviceGetCount");
	printf("driver %d.%d, %d device(s)\n", ver / 1000, ver % 1000 / 10, count);
	if (count < 1) {
		printf("FAIL: no device\n");
		return 1;
	}
	CUdevice dev;
	char name[256];
	size_t total = 0;
	check(cuDeviceGet(&dev, 0), "cuDeviceGet");
	check(cuDeviceGetName(name, sizeof name, dev), "cuDeviceGetName");
	check(cuDeviceTotalMem(&total, dev), "cuDeviceTotalMem");
	printf("device 0: %s, %zu MiB\n", name, total >> 20);

	CUcontext ctx;
	check(cuCtxCreate(&ctx, 0, dev), "cuCtxCreate");

	enum { N = 1 << 20 };
	uint32_t *in = malloc(N * 4), *out = malloc(N * 4);
	for (uint32_t i = 0; i < N; i++)
		in[i] = i * 2654435761u;
	CUdeviceptr d;
	check(cuMemAlloc(&d, N * 4), "cuMemAlloc");
	check(cuMemcpyHtoD(d, in, N * 4), "cuMemcpyHtoD");
	memset(out, 0, N * 4);
	check(cuMemcpyDtoH(out, d, N * 4), "cuMemcpyDtoH");
	if (memcmp(in, out, N * 4) != 0) {
		printf("FAIL: round trip differs\n");
		return 1;
	}
	printf("memcpy round trip: %d bytes ok\n", N * 4);

	CUmodule mod;
	CUresult r = cuModuleLoadData(&mod, ptx);
	if (r == 0) {
		CUfunction f;
		check(cuModuleGetFunction(&f, mod, "inc"), "cuModuleGetFunction");
		unsigned n = N;
		void *args[] = {&d, &n};
		check(cuLaunchKernel(f, N / 256, 1, 1, 256, 1, 1, 0, NULL, args, NULL),
		      "cuLaunchKernel");
		check(cuCtxSynchronize(), "cuCtxSynchronize");
		check(cuMemcpyDtoH(out, d, N * 4), "cuMemcpyDtoH");
		for (uint32_t i = 0; i < N; i++)
			if (out[i] != in[i] + 1) {
				printf("FAIL: kernel result differs at %u\n", i);
				return 1;
			}
		printf("kernel: ok\n");
	} else {
		printf("kernel: skipped (cuModuleLoadData = %d)\n", r);
	}
	check(cuMemFree(d), "cuMemFree");
	check(cuCtxDestroy(ctx), "cuCtxDestroy");
	printf("PASS\n");
	return 0;
}
