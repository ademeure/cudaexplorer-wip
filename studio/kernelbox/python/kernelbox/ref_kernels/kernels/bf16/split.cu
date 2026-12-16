#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *out,
                             unsigned int chunk, unsigned int d1) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = chunk * d1;
    if (i < total) out[i] = input[i];
}
