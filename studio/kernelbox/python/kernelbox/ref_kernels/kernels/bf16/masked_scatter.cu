#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *x,
                             __nv_bfloat16 *out,
                             unsigned int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float xv = __bfloat162float(x[idx]);
    if (!(xv > 0.0f)) {
        out[idx] = x[idx];
        return;
    }
    unsigned int src = 0;
    for (unsigned int i = 0; i < idx; ++i) {
        if (__bfloat162float(x[i]) > 0.0f) ++src;
    }
    out[idx] = x[src];
}
