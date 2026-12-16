#include <cuda_bf16.h>
#include <vector_types.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad,
                             __nv_bfloat16 *out,
                             unsigned int total,
                             unsigned int d1,
                             unsigned int index) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if ((d1 & 7u) == 0u && (total & 7u) == 0u && i + 7u < total) {
        unsigned int row = i / d1;
        unsigned int col = i - row * d1;
        uint4 v;
        if (row == index) {
            v = *reinterpret_cast<const uint4*>(grad + col);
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
            out[j] = (row == index) ? grad[col] : __float2bfloat16(0.0f);
        }
    }
}
