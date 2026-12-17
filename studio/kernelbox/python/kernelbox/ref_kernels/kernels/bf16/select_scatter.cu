#include <cuda_bf16.h>
#include <vector_types.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *out,
                             unsigned int rows,
                             unsigned int cols,
                             unsigned int row_index) {
    unsigned int total = rows * cols;
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    unsigned int row_start = row_index * cols;
    unsigned int row_end = row_start + cols;
    if ((cols & 7u) == 0u && (total & 7u) == 0u && i + 7u < total) {
        unsigned int src = (i >= row_start && i < row_end) ? (i - row_start) : i;
        uint4 v = *reinterpret_cast<const uint4*>(input + src);
        *reinterpret_cast<uint4*>(out + i) = v;
        return;
    }
    #pragma unroll
    for (int kk = 0; kk < 8; kk++) {
        unsigned int j = i + (unsigned int)kk;
        if (j < total) {
            unsigned int row = j / cols;
            unsigned int col = j - row * cols;
            out[j] = (row == row_index) ? input[col] : input[j];
        }
    }
}
