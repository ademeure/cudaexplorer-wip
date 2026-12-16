#ifndef KBOX_MULTIGPU_H
#define KBOX_MULTIGPU_H
#include <cuda.h>
#include <stddef.h>

/* A launch's dynamic shared memory past what a function takes by default (48 KB less its static
 * shared memory) needs the function's MAX_DYNAMIC_SHARED_SIZE_BYTES raised first, or
 * cuLaunchKernel refuses the launch with CUDA_ERROR_INVALID_VALUE. So a kernel whose static plus
 * dynamic shared memory passes 48 KB opts in too, not only one whose dynamic part alone does
 * (reported 2026-11-24: a plan had to pad its smem past 48 KB to launch). Idempotent; the worker
 * and the multi-GPU helpers call it before each launch of a function. */
static inline void kbox_smem_opt_in(CUfunction f, unsigned dynamic_bytes) {
    int static_bytes = 0;
    if (dynamic_bytes == 0)
        return;
    if (dynamic_bytes <= 48u * 1024u
            && (cuFuncGetAttribute(&static_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f) != CUDA_SUCCESS
                || (unsigned)static_bytes + dynamic_bytes <= 48u * 1024u))
        return;
    cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)dynamic_bytes);
}
#define MGPU_MAX_DEVICES 8
#define MGPU_STRIDE (1ULL << 40)
#define MGPU_SCRATCH_SLOT 6
#define MGPU_ARENA_SLOTS 7

/* All CUDA work remains in the worker process. Device zero owns the observations. */
int mgpu_count(void);
int mgpu_poisoned(void);
int mgpu_take_detach_failures(void);
/* mgpu_configure's answer for a further device whose driver says a kernel reaches host memory
 * (cuda_check.h cu_device_memory_only, which says so on stderr). No status of the driver's has this
 * value, so the worker can name the refusal in its reply (WORKER_STATUS_PAGEABLE_ACCESS). A further
 * device whose driver does not answer that read is refused too, with the driver's own status for
 * the read, which the worker replies to as it does to any failure. */
#define MGPU_DEVICE_REFUSED ((CUresult)-2)
CUresult mgpu_configure(int count);
CUdeviceptr mgpu_map(int slot, CUmemGenericAllocationHandle primary, size_t size, CUdeviceptr hint);
int mgpu_unmap(int slot);
CUresult mgpu_zero(int slot, int owned_only);
CUdeviceptr mgpu_scratch(size_t size);
CUresult mgpu_sync(void);
CUresult mgpu_wait(int background);
CUresult mgpu_barrier(CUstream primary_stream);
CUresult mgpu_background_ready(void);
CUresult mgpu_streams_idle(uint32_t timeout_ms);
CUdeviceptr mgpu_place(const CUmemGenericAllocationHandle *handles, unsigned chunks, size_t chunk_bytes,
                       size_t alignment);
int mgpu_placed(void);
CUresult mgpu_unplace(void);
CUresult mgpu_copy(void);
CUresult mgpu_module(CUmodule primary, const void *image);
void mgpu_forget(CUmodule primary);
CUresult mgpu_function(CUmodule primary, CUfunction function, const char *name);
CUresult mgpu_helpers(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz, unsigned smem,
                      const char *params, size_t bytes, int kernel_params,
                      int cooperative, int background);
CUresult mgpu_clear(CUdeviceptr ptr, size_t bytes, unsigned char value, int background);
CUresult mgpu_fill32(CUdeviceptr ptr, size_t words, unsigned value);
CUresult mgpu_global(CUmodule module, const char *name, const void *data, size_t bytes, int zero, int background);
#endif
