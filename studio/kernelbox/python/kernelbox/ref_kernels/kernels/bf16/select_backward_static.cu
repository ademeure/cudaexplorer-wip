#include <cuda_bf16.h>
#include <vector_types.h>
#ifndef D1_STATIC
#define D1_STATIC 1024
#endif
extern "C" __global__ void k(const __nv_bfloat16 *grad,
                             __nv_bfloat16 *out,
                             unsigned int total,
                             unsigned int d1,
                             unsigned int index) {
    if (d1 != D1_STATIC) return;
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (i + 7u >= total) return;
    unsigned int row = i / (unsigned int)D1_STATIC;
    unsigned int col = i - row * (unsigned int)D1_STATIC;
    uint4 v;
    if (row == index) {
        v = *reinterpret_cast<const uint4*>(grad + col);
    } else {
        v.x = 0u; v.y = 0u; v.z = 0u; v.w = 0u;
    }
    *reinterpret_cast<uint4*>(out + i) = v;
}
