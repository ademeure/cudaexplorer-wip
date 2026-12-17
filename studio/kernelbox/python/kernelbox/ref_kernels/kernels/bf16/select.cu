#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int d1) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < d1) output[c] = input[5u * d1 + c];
}
