#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int d0, unsigned int d1) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = d0 * d1;
    if (idx >= total) return;
    unsigned int r = idx / d1, c = idx - r * d1;
    output[r * d1 + (d1 - 1u - c)] = input[idx];
}
