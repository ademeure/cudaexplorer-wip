#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *x,
                             __nv_bfloat16 *out,
                             unsigned int cols,
                             unsigned int i0, unsigned int i1, unsigned int i2) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = 3u * cols;
    if (idx >= total) return;
    unsigned int r = idx / cols, c = idx - r * cols;
    unsigned int src = (r == 0u) ? i0 : ((r == 1u) ? i1 : i2);
    out[idx] = x[src * cols + c];
}
