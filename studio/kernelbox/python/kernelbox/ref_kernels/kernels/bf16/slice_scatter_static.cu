#include <cuda_bf16.h>
#include <vector_types.h>
#ifndef COLS_STATIC
#define COLS_STATIC 1024
#endif
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *out,
                             unsigned int rows,
                             unsigned int cols,
                             unsigned int start,
                             unsigned int end) {
    unsigned int total = rows * cols;
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (cols != (unsigned int)COLS_STATIC || i + 7u >= total) return;
    unsigned int row = i / (unsigned int)COLS_STATIC;
    unsigned int col = i - row * (unsigned int)COLS_STATIC;
    unsigned int src = (row >= start && row < end) ? ((row - start) * (unsigned int)COLS_STATIC + col) : i;
    uint4 v = *reinterpret_cast<const uint4*>(input + src);
    *reinterpret_cast<uint4*>(out + i) = v;
}
