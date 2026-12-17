#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                             __nv_bfloat16 *out,
                             unsigned int d0, unsigned int d1, unsigned int d2) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = (d0 + d1) * d2;
    if (idx >= total) return;
    unsigned int r = idx / d2, c = idx - r * d2;
    out[idx] = (r < d0) ? a[r * d2 + c] : b[(r - d0) * d2 + c];
}
