#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, const long *index,
                             __nv_bfloat16 *output,
                             unsigned int d2, unsigned int d1) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = d2 * d1;
    if (idx >= total) return;
    unsigned int r = idx / d1, c = idx - r * d1;
    output[idx] = input[(unsigned long long)index[r] * d1 + c];
}
