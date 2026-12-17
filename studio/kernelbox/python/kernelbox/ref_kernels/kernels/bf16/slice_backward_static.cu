#include <cuda_bf16.h>
#include <vector_types.h>
#ifndef D1_STATIC
#define D1_STATIC 1024
#endif
extern "C" __global__ void k(const __nv_bfloat16 *grad,
                             __nv_bfloat16 *out,
                             unsigned int total,
                             unsigned int d1,
                             unsigned int start,
                             unsigned int length) {
    if (d1 != D1_STATIC) return;
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (i + 7u >= total) return;
    unsigned int row = i / (unsigned int)D1_STATIC;
    unsigned int col = i - row * (unsigned int)D1_STATIC;
    unsigned int stop = start + length;
    uint4 v;
    if (row >= start && row < stop) {
        unsigned int src = (row - start) * (unsigned int)D1_STATIC + col;
        v = *reinterpret_cast<const uint4*>(grad + src);
    } else {
        v.x = 0u; v.y = 0u; v.z = 0u; v.w = 0u;
    }
    *reinterpret_cast<uint4*>(out + i) = v;
}
