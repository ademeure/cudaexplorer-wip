#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *out,
                             unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = input[i];
}
