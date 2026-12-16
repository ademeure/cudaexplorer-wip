#include <cuda_bf16.h>
#include <vector_types.h>
static __device__ __forceinline__ unsigned int select_pair(unsigned int x,
                                                            unsigned int y,
                                                            unsigned int c) {
    unsigned int lo = (c & 0xffu) ? 0x0000ffffu : 0u;
    unsigned int hi = (c & 0xff00u) ? 0xffff0000u : 0u;
    unsigned int mask = lo | hi;
    return (x & mask) | (y & ~mask);
}
extern "C" __global__ void k(const bool *cond, const __nv_bfloat16 *x,
                             const __nv_bfloat16 *y, __nv_bfloat16 *out,
                             unsigned int n) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (i >= n) return;
    unsigned long long cv = *reinterpret_cast<const unsigned long long*>(cond + i);
    uint4 xv = *reinterpret_cast<const uint4*>(x + i);
    uint4 yv = *reinterpret_cast<const uint4*>(y + i);
    uint4 rv;
    rv.x = select_pair(xv.x, yv.x, (unsigned int)cv);
    rv.y = select_pair(xv.y, yv.y, (unsigned int)(cv >> 16));
    rv.z = select_pair(xv.z, yv.z, (unsigned int)(cv >> 32));
    rv.w = select_pair(xv.w, yv.w, (unsigned int)(cv >> 48));
    *reinterpret_cast<uint4*>(out + i) = rv;
}
