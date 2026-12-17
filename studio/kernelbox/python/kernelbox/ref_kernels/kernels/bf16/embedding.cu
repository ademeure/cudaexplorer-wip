#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *weight, const long *indices,
                             __nv_bfloat16 *output,
                             unsigned int d2, unsigned int d1) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = d2 * d1;
    if (idx >= total) return;
    unsigned int r = idx / d1, c = idx - r * d1;
    output[idx] = weight[(unsigned long long)indices[r] * d1 + c];
}
