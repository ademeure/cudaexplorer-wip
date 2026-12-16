#ifndef KERNELBOX_VMM_H
#define KERNELBOX_VMM_H
/* CUDA VMM helpers for the iterate worker daemon. */

#include <cuda.h>
#include <stddef.h>

// Import a VMM handle from a POSIX fd. The caller must cuMemRelease it.
int vmm_import_from_fd(int fd, CUmemGenericAllocationHandle *handle_out);

// Map an imported handle into the current context with an explicit alignment
// (0 uses the device's minimum VMM allocation granularity).
CUdeviceptr vmm_map_aligned(CUmemGenericAllocationHandle handle, size_t size,
                            size_t alignment, CUdeviceptr va_hint,
                            CUdevice device, int read_only);

// Map an imported handle into the current context.
CUdeviceptr vmm_map(CUmemGenericAllocationHandle handle, size_t size,
                    CUdeviceptr va_hint, CUdevice device, int read_only);

// Unmap a mapped region. Does NOT release the handle. Returns 0 on success or -1 if unmap/free failed.
int vmm_unmap(CUdeviceptr ptr, size_t size);
// Return and reset any rollback unmap/free failures encountered in vmm_map_aligned.
int vmm_take_detach_failures(void);

int vmm_get_granularity(CUdevice device, size_t *granularity_out);
size_t vmm_round_up(size_t size, size_t granularity);

#endif
