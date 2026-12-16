#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *x1,
                             const __nv_bfloat16 *x2,
                             __nv_bfloat16 *out,
                             unsigned int B, unsigned int M,
                             unsigned int N, unsigned int D) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = B * M * N;
    if (idx >= total) return;
    unsigned int n = idx % N, m = (idx / N) % M, b = idx / (N * M);
    float sum = 0.0f;
    for (unsigned int d = 0; d < D; d++) {
        float diff = __bfloat162float(x1[b*M*D + m*D + d]) - __bfloat162float(x2[b*N*D + n*D + d]);
        sum = fmaf(diff, diff, sum);
    }
    out[idx] = __float2bfloat16_rn(sqrtf(sum));
}
