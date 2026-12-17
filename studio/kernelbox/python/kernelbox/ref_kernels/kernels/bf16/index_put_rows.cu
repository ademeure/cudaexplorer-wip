#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *x,
                             __nv_bfloat16 *out,
                             unsigned int rows, unsigned int cols,
                             unsigned int i0, unsigned int i1, unsigned int i2) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * cols;
    if (idx >= total) return;
    unsigned int r = idx / cols, c = idx - r * cols;
    if (r == i0) out[idx] = x[c];
    else if (r == i1) out[idx] = x[cols + c];
    else if (r == i2) out[idx] = x[2u * cols + c];
    else out[idx] = x[idx];
}
