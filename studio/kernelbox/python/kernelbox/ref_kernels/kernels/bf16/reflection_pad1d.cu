#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int N, unsigned int C, unsigned int L,
                             unsigned int outL, unsigned int padL) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * outL;
    if (idx >= total) return;
    unsigned int ol = idx % outL;
    unsigned int c = (idx / outL) % C;
    unsigned int n = idx / (outL * C);
    int il = (int)ol - (int)padL;
    if (il < 0) il = -il;
    if (il >= (int)L) il = 2 * (int)L - il - 2;
    output[idx] = input[n * C * L + c * L + (unsigned int)il];
}
