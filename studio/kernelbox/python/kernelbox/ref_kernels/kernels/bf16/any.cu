#include <cuda_bf16.h>
#include <vector_types.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int d0, unsigned int d1) {
    unsigned int row = blockIdx.x;
    if (row >= d0) return;
    unsigned int tid = threadIdx.x;
    const __nv_bfloat16 *ri = input + row * d1;
    unsigned int found = 0u;
    if ((d1 & 7u) == 0u) {
        const uint4 *rv = reinterpret_cast<const uint4 *>(ri);
        unsigned int chunks = d1 >> 3;
        unsigned int chunk_iters = (chunks + blockDim.x - 1u) / blockDim.x;
        for (unsigned int it = 0; it < chunk_iters; ++it) {
            unsigned int c = tid + it * blockDim.x;
            if (c < chunks) {
                uint4 v = rv[c];
                found |= (((v.x | v.y | v.z | v.w) & 0x7fff7fffu) != 0u);
            }
            if (__syncthreads_or(found != 0u)) {
                if (tid == 0) output[row] = __float2bfloat16_rn(1.0f);
                return;
            }
        }
    } else {
        unsigned int elem_iters = (d1 + blockDim.x - 1u) / blockDim.x;
        for (unsigned int it = 0; it < elem_iters; ++it) {
            unsigned int j = tid + it * blockDim.x;
            if (j < d1) {
                found |= (__bfloat162float(ri[j]) != 0.0f);
            }
            if (__syncthreads_or(found != 0u)) {
                if (tid == 0) output[row] = __float2bfloat16_rn(1.0f);
                return;
            }
        }
    }
    if (tid == 0) output[row] = __float2bfloat16_rn(0.0f);
}
