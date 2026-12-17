#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad_output,
                             const long *indices,
                             __nv_bfloat16 *grad_input,
                             unsigned int total_out,
                             unsigned int C,
                             unsigned int H,
                             unsigned int W,
                             unsigned int outH,
                             unsigned int outW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_out) return;
    unsigned int c = (idx / (outH * outW)) % C;
    unsigned int n = idx / (C * outH * outW);
    unsigned int spatial = (unsigned int)indices[idx];
    grad_input[(n * C + c) * H * W + spatial] = grad_output[idx];
}
