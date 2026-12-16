#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int d0, unsigned int d1,
                             unsigned int rr, unsigned int rc) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int out_rows = d0 * rr, out_cols = d1 * rc;
    unsigned int total = out_rows * out_cols;
    if (idx >= total) return;
    unsigned int r = idx / out_cols, c = idx - r * out_cols;
    output[idx] = input[(r % d0) * d1 + (c % d1)];
}
