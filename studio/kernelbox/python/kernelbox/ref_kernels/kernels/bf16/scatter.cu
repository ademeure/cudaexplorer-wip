#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *self,
                             const long *index,
                             const __nv_bfloat16 *src,
                             __nv_bfloat16 *out,
                             unsigned int rows,
                             unsigned int self_cols,
                             unsigned int src_cols,
                             unsigned int total) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int r = idx / self_cols, col = idx - r * self_cols;
    __nv_bfloat16 v = self[idx];
    for (unsigned int c = 0; c < src_cols; ++c) {
        unsigned int src_idx = r * src_cols + c;
        if ((unsigned int)index[src_idx] == col) v = src[src_idx];
    }
    out[idx] = v;
}
