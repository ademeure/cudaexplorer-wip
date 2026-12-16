#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int d0) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d0) return;
    output[i] = input[i * d0 + i];
}
