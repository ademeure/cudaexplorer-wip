#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int d0, unsigned int d1, unsigned int d2) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = d0 * d1 * d2;
    if (idx >= total) return;
    unsigned int i0 = idx / (d1 * d2);
    unsigned int i1 = (idx / d2) % d1;
    unsigned int i2 = idx % d2;
    output[i2 * d0 * d1 + i0 * d1 + i1] = input[idx];
}
