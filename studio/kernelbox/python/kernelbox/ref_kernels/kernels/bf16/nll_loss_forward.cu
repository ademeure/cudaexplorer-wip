#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *log_probs,
                             const long *target,
                             __nv_bfloat16 *output,
                             unsigned int N, unsigned int C) {
    __shared__ float sm[256];
    unsigned int tid = threadIdx.x;
    float sum = 0.0f;
    for (unsigned int i = tid; i < N; i += blockDim.x) {
        long t = target[i];
        if (t >= 0 && t < (long)C) {
            sum -= __bfloat162float(log_probs[i * C + (unsigned int)t]);
        }
    }
    sm[tid] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0) output[0] = __float2bfloat16_rn(sm[0] / (float)N);
}
