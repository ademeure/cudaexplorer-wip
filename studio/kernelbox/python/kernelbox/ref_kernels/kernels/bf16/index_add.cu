#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *self,
                             const long *index,
                             const __nv_bfloat16 *source,
                             __nv_bfloat16 *out,
                             unsigned int self_rows,
                             unsigned int cols,
                             unsigned int n_idx) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = self_rows * cols;
    if (idx >= total) return;
    unsigned int row = idx / cols, c = idx - row * cols;
    float acc = __bfloat162float(self[idx]);
    for (unsigned int r = 0; r < n_idx; ++r) {
        if ((unsigned int)index[r] == row) acc += __bfloat162float(source[r * cols + c]);
    }
    out[idx] = __float2bfloat16_rn(acc);
}
