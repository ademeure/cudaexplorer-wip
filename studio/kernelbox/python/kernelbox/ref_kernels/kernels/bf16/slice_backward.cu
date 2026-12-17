#include <cuda_bf16.h>
#include <vector_types.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad,
                             __nv_bfloat16 *out,
                             unsigned int total,
                             unsigned int d1,
                             unsigned int start,
                             unsigned int length) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    unsigned int stop = start + length;
    if ((d1 & 7u) == 0u && (total & 7u) == 0u && i + 7u < total) {
        unsigned int row = i / d1;
        unsigned int col = i - row * d1;
        uint4 v;
        if (row >= start && row < stop) {
            unsigned int src = (row - start) * d1 + col;
            v = *reinterpret_cast<const uint4*>(grad + src);
        } else {
            v.x = 0u; v.y = 0u; v.z = 0u; v.w = 0u;
        }
        *reinterpret_cast<uint4*>(out + i) = v;
        return;
    }
    #pragma unroll
    for (int kk = 0; kk < 8; kk++) {
        unsigned int j = i + (unsigned int)kk;
        if (j < total) {
            unsigned int row = j / d1;
            unsigned int col = j - row * d1;
            out[j] = (row >= start && row < stop) ? grad[(row - start) * d1 + col] : __float2bfloat16(0.0f);
        }
    }
}
