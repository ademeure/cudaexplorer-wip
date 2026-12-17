#include <cuda_bf16.h>
#include <vector_types.h>
static __device__ __forceinline__ unsigned int select_pair(unsigned int fill,
                                                            unsigned int input,
                                                            unsigned int c) {
    unsigned int lo = (c & 0xffu) ? 0x0000ffffu : 0u;
    unsigned int hi = (c & 0xff00u) ? 0xffff0000u : 0u;
    unsigned int mask = lo | hi;
    return (fill & mask) | (input & ~mask);
}
extern "C" __global__ void k(const __nv_bfloat16 *input, const bool *mask,
                             __nv_bfloat16 *out, unsigned int n) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (i >= n) return;
    unsigned long long mv = *reinterpret_cast<const unsigned long long*>(mask + i);
    uint4 xv = *reinterpret_cast<const uint4*>(input + i);
    const unsigned int fill = 0xce6ece6eu;
    uint4 rv;
    rv.x = select_pair(fill, xv.x, (unsigned int)mv);
    rv.y = select_pair(fill, xv.y, (unsigned int)(mv >> 16));
    rv.z = select_pair(fill, xv.z, (unsigned int)(mv >> 32));
    rv.w = select_pair(fill, xv.w, (unsigned int)(mv >> 48));
    *reinterpret_cast<uint4*>(out + i) = rv;
}
