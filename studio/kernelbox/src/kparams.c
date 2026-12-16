#include "kparams.h"
#include <string.h>

typedef CUresult (*kbox_cu_func_get_param_info_fn)(CUfunction, size_t, size_t *, size_t *);

CUresult kbox_kparams_parse(CUfunction func, const char *buf, size_t buf_len,
                            uint32_t max_params, void **args_out,
                            uint32_t *num_params_out, const char **why_out) {
    if (!buf || buf_len < 4) {
        if (why_out) *why_out = "param_buffer_len < 4 (missing num_params header)";
        return CUDA_ERROR_INVALID_VALUE;
    }
    uint32_t n = 0;
    memcpy(&n, buf, sizeof(n));
    if (n > max_params) {
        if (why_out) *why_out = "num_params exceeds cap";
        return CUDA_ERROR_INVALID_VALUE;
    }
    size_t header_size = 4 + (size_t)n * 4;
    if (buf_len < header_size) {
        if (why_out) *why_out = "param_buffer_len < header_size";
        return CUDA_ERROR_INVALID_VALUE;
    }
    const char *data_start = buf + header_size;
    size_t data_size = buf_len - header_size;
    for (uint32_t j = 0; j < n; j++) {
        uint32_t off = 0;
        memcpy(&off, buf + 4 + (size_t)j * 4, sizeof(off));
        if (off >= data_size) {
            if (why_out) *why_out = "param offset out of bounds";
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (args_out)
            args_out[j] = (void *)(data_start + off);
    }
    if (num_params_out)
        *num_params_out = n;

    static void *param_info_slot = NULL;
    static int param_info_checked = 0;
    kbox_cu_func_get_param_info_fn get_param_info =
        (kbox_cu_func_get_param_info_fn)(uintptr_t)kbox_cu_resolve_cached(
            "cuFuncGetParamInfo", NULL, 12040, &param_info_slot, &param_info_checked);
    if (!get_param_info) {
        if (why_out) *why_out = "cuFuncGetParamInfo unavailable (requires CUDA 12.4+)";
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (!func) {
        if (why_out) *why_out = "cuFuncGetParamInfo requires a function handle";
        return CUDA_ERROR_INVALID_VALUE;
    }
    size_t off0 = 0, sz0 = 0;
    CUresult probe = get_param_info(func, 0, &off0, &sz0);
    if (probe != CUDA_SUCCESS && probe != CUDA_ERROR_INVALID_VALUE) {
        if (why_out) {
            *why_out = (probe == CUDA_ERROR_NOT_SUPPORTED)
                ? "cuFuncGetParamInfo unsupported by driver"
                : "cuFuncGetParamInfo failed";
        }
        return probe;
    }
    uint32_t offs[64];
    size_t szs[64];
    for (uint32_t j = 0; j < n; j++) {
        size_t p_off = 0, p_sz = 0;
        if (get_param_info(func, j, &p_off, &p_sz) != CUDA_SUCCESS) {
            if (why_out) *why_out = "excess kernel parameter passed";
            return CUDA_ERROR_INVALID_VALUE;
        }
        uint32_t off = 0;
        memcpy(&off, buf + 4 + (size_t)j * 4, sizeof(off));
        if (p_sz > data_size || off > data_size - p_sz) {
            if (why_out) *why_out = "kernel parameter extends past param_buffer";
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (j < 64) {
            for (uint32_t k = 0; k < j; k++) {
                if (off < offs[k] + szs[k] && offs[k] < off + p_sz) {
                    if (why_out) *why_out = "kernel parameters overlap in param_buffer";
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
            offs[j] = off;
            szs[j] = p_sz;
        }
    }
    size_t extra_off = 0, extra_sz = 0;
    CUresult extra_rc = get_param_info(func, n, &extra_off, &extra_sz);
    if (extra_rc == CUDA_SUCCESS) {
        if (why_out) *why_out = "missing kernel parameter for function signature";
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (extra_rc != CUDA_ERROR_INVALID_VALUE) {
        if (why_out) *why_out = "cuFuncGetParamInfo failed";
        return extra_rc;
    }
    return CUDA_SUCCESS;
}
