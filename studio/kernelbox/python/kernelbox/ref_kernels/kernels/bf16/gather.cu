#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, const long *index,
                             __nv_bfloat16 *output,
                             unsigned int d0, unsigned int d1, unsigned int d2) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = d0 * d2;
    if (idx >= total) return;
    unsigned int r = idx / d2, c = idx - r * d2;
    output[idx] = input[r * d1 + (unsigned int)index[idx]];
}
