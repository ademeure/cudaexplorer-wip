#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *out0, __nv_bfloat16 *out1,
                             __nv_bfloat16 *out2, __nv_bfloat16 *out3,
                             unsigned int U, unsigned int N) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = U * N;
    if (idx >= total) return;
    unsigned int r = idx / N, c = idx - r * N;
    __nv_bfloat16 x = input[idx];
    if (r == 0u) out0[c] = x;
    else if (r == 1u) out1[c] = x;
    else if (r == 2u) out2[c] = x;
    else out3[c] = x;
}
