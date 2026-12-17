#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *x,
                             __nv_bfloat16 *out,
                             unsigned int N, unsigned int D) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int num_pairs = N * (N - 1) / 2;
    if (idx >= num_pairs) return;
    unsigned int i = 0, remaining = idx;
    for (i = 0; i < N; i++) {
        unsigned int row_size = N - 1 - i;
        if (remaining < row_size) break;
        remaining -= row_size;
    }
    unsigned int j = i + 1 + remaining;
    float sum = 0.0f;
    for (unsigned int d = 0; d < D; d++) {
        float diff = __bfloat162float(x[i*D + d]) - __bfloat162float(x[j*D + d]);
        sum = fmaf(diff, diff, sum);
    }
    out[idx] = __float2bfloat16_rn(sqrtf(sum));
}
