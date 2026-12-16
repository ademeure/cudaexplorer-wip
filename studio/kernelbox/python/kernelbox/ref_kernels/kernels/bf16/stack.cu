#include <cuda_bf16.h>
#include <vector_types.h>
extern "C" __global__ void k(const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                             __nv_bfloat16 *out, unsigned int n) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if ((n & 7u) == 0u && i + 7u < n) {
        uint4 av = *reinterpret_cast<const uint4*>(a + i);
        uint4 bv = *reinterpret_cast<const uint4*>(b + i);
        *reinterpret_cast<uint4*>(out + i) = av;
        *reinterpret_cast<uint4*>(out + n + i) = bv;
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int j = i + (unsigned int)k;
            if (j < n) {
                out[j] = a[j];
                out[n + j] = b[j];
            }
        }
    }
}
