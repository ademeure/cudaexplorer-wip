#ifndef KERNELBOX_CUDA_CHECK_H
#define KERNELBOX_CUDA_CHECK_H
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>

// Abort on error, naming file and line.
#define CU_CHECK(expr) do { \
    CUresult _r = (expr); \
    if (_r != CUDA_SUCCESS) { \
        const char *_name = NULL; \
        cuGetErrorName(_r, &_name); \
        fprintf(stderr, "CUDA error %s (%d) at %s:%d: %s\n", \
                _name ? _name : "?", (int)_r, __FILE__, __LINE__, #expr); \
        abort(); \
    } \
} while(0)

// Return `retval` on error instead of aborting.
#define CU_CHECK_ERR(expr, retval) do { \
    CUresult _r = (expr); \
    if (_r != CUDA_SUCCESS) { \
        const char *_name = NULL; \
        cuGetErrorName(_r, &_name); \
        fprintf(stderr, "CUDA error %s (%d) at %s:%d: %s\n", \
                _name ? _name : "?", (int)_r, __FILE__, __LINE__, #expr); \
        return (retval); \
    } \
} while(0)

// Warn on stderr and carry on: the caller keeps control flow and cleanup.
// The printf-style message is followed by ": <error-name>". Use it where
// CU_CHECK / CU_CHECK_ERR are too blunt, such as a fallback path.
#define CU_WARN(r, ...) do { \
    const char *_name = NULL; \
    cuGetErrorName((r), &_name); \
    fprintf(stderr, __VA_ARGS__); \
    fprintf(stderr, ": %s\n", _name ? _name : "?"); \
} while(0)

// cu_init_device's answer for a device whose driver says a kernel reaches host memory
// (cu_device_memory_only), and the status the worker daemon exits with then, which its spawner reads
// (_worker_spawn.py PAGEABLE_ACCESS_EXIT).
#define CU_INIT_PAGEABLE_ACCESS (-2)
#define KBOX_EXIT_PAGEABLE_ACCESS 78

// Whether a kernel on `dev` reaches device memory alone, so a context may be made there: 1, or 0
// after one line on stderr that says why not and names the way out. With the driver's pageable
// memory access on (HMM; CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS reads 1) a kernel reads and
// writes the pageable host memory of the process that owns its context, which here is the worker.
// The worker turns that off for its own process where the driver lets it (src/worker/worker_uvm.c),
// and the attribute then reads 0. Where it still reads 1, the device is 0, and its line starts
// "[worker] refused, pageable_host_memory:" and says why the worker's switch did not hold
// (cu_hmm_switch_said). A device whose driver does not answer the read is 0 too, under a code of its
// own: its line starts "[worker] pageable_access_unknown:", so the first code is only ever said of a
// driver that answered. `*read_rc` is the driver's status for the read, which tells the two apart.
// Both are 1 under cu_pageable_allowed.
int cu_device_memory_only(CUdevice dev, CUresult *read_rc);

// Whether KBOX_WORKER_PAGEABLE_ACCESS is "allow", the operator's word that the box runs only its
// owner's kernels, so a worker runs them even where a kernel reaches its host memory.
int cu_pageable_allowed(void);

// Why the worker could not turn the driver's HMM off for itself, as a clause that follows "and" in
// a refusal: worker_uvm.c writes it when libcuda's UVM_INITIALIZE passes the worker's ioctl(), and
// the first words stand where no such call did.
extern char cu_hmm_switch_said[256];

// Initialize CUDA and create a context on `ordinal`. 0 on success, -1 on failure, and
// CU_INIT_PAGEABLE_ACCESS for a device whose driver says a kernel reaches host memory. No context is
// made there, nor on a device whose driver does not answer that read, which is a failure (-1).
// With KBOX_WORKER_EXEC_SIDE set ("<domain>|any[+supplemental][,sm_count=N][,coschedule=N]") the
// context is a green context on that locality domain's SMs, and a failed split or creation is -1.
int cu_init_device(int ordinal, CUdevice *dev_out, CUcontext *ctx_out);

// Destroy a context cu_init_device made: a green context with cuGreenCtxDestroy, else
// cuCtxDestroy. Returns CUDA_SUCCESS when ctx/green context is already NULL.
CUresult cu_destroy_context(CUcontext ctx);

// Whether the context cu_init_device made is a green context (exec_side).
int cu_exec_side_active(void);

// The SM count of that green context's group, or 0 without one.
unsigned cu_exec_side_sm_count(void);

// Free and total device memory, in bytes.
int cu_mem_info(size_t *free_out, size_t *total_out);

// Cached runtime lookup for optional CUDA 12+/13+ symbols (cuGetProcAddress + dlsym fallback)
// so -Wl,-z,now keeps older drivers working. Pass explicit versioned dlsym_name when the symbol
// is versioned in libcuda.so.1 (e.g. "cuCtxCreate_v4"), or NULL when it matches proc_name.
void *kbox_cu_resolve_cached(const char *proc_name, const char *dlsym_name, int cuda_api_ver,
                             void **slot, int *checked);
CUresult kbox_cu_ctx_create(CUcontext *ctx_out, CUdevice dev);
CUresult kbox_cu_func_load(CUfunction f);
CUresult kbox_cu_func_is_loaded(CUfunctionLoadingState *state, CUfunction f);
CUresult kbox_cu_occupancy_max_active_clusters(int *num_clusters, CUfunction f,
                                               const CUlaunchConfig *cfg);
CUresult kbox_cu_launch_kernel_ex(const CUlaunchConfig *cfg, CUfunction f,
                                  void **kernel_params, void **extra);
CUresult kbox_cu_event_elapsed_time(float *ms, CUevent start, CUevent end);

#endif // KERNELBOX_CUDA_CHECK_H
