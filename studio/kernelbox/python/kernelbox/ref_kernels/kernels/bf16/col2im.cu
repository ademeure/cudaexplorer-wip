#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *col, __nv_bfloat16 *im, unsigned int total) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) im[i] = col[i];
}
