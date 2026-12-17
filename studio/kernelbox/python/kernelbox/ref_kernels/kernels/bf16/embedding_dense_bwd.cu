#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad,
                             __nv_bfloat16 *out,
                             unsigned int grad_rows,
                             unsigned int num_weights,
                             unsigned int cols) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = num_weights * cols;
    if (idx >= total) return;
    unsigned int r = idx / cols, c = idx - r * cols;
    out[idx] = (r < grad_rows) ? grad[r * cols + c] : __float2bfloat16(0.0f);
}
