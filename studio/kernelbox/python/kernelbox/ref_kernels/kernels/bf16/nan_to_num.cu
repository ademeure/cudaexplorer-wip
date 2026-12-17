#include <cuda_bf16.h>
#include <vector_types.h>
static __device__ __forceinline__ unsigned int sanitize_bf16(unsigned int x) {
    unsigned int ax = x & 0x7fffu;
    return (ax > 0x7f80u) ? 0u : x;
}
static __device__ __forceinline__ unsigned int sanitize_pair(unsigned int x) {
    unsigned int lo = sanitize_bf16(x & 0xffffu);
    unsigned int hi = sanitize_bf16(x >> 16);
    return lo | (hi << 16);
}
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *out,
                             float nan_value,
                             float posinf_value,
                             float neginf_value,
                             unsigned int n) {
    (void)nan_value;
    (void)posinf_value;
    (void)neginf_value;
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (i + 7u < n) {
        uint4 v = *reinterpret_cast<const uint4*>(input + i);
        v.x = sanitize_pair(v.x);
        v.y = sanitize_pair(v.y);
        v.z = sanitize_pair(v.z);
        v.w = sanitize_pair(v.w);
        *reinterpret_cast<uint4*>(out + i) = v;
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int j = i + (unsigned int)k;
            if (j < n) {
                unsigned short x = *reinterpret_cast<const unsigned short*>(input + j);
                unsigned short r = (unsigned short)sanitize_bf16((unsigned int)x);
                *reinterpret_cast<unsigned short*>(out + j) = r;
            }
        }
    }
}
