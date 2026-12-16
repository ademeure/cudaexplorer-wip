#ifndef KERNELBOX_KPARAMS_H
#define KERNELBOX_KPARAMS_H

#include "cuda_check.h"
#include <stddef.h>
#include <stdint.h>

/* Parse and bounds-check a length-prefixed WORKER_FLAG_KERNEL_PARAMS buffer:
 *   [uint32 num_params][uint32 offset_0..n-1][param payload bytes]
 * Validates framing, offset < data_size, and (when cuFuncGetParamInfo is supported)
 * exact per-parameter size + count against ``func``. Populates ``args_out`` when
 * non-NULL. Sets ``*why_out`` to a static diagnostic on failure. */
CUresult kbox_kparams_parse(CUfunction func, const char *buf, size_t buf_len,
                            uint32_t max_params, void **args_out,
                            uint32_t *num_params_out, const char **why_out);

#endif /* KERNELBOX_KPARAMS_H */
