#include <cuda_bf16.h>
extern "C" __global__ void k(const long *target,
                             __nv_bfloat16 *grad_input,
                             unsigned int N, unsigned int C,
                             float inv_N) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C;
    if (idx >= total) return;
    unsigned int n = idx / C, c = idx - n * C;
    grad_input[idx] = (c == (unsigned int)target[n]) ? __float2bfloat16_rn(-inv_N) : __float2bfloat16(0.0f);
}
