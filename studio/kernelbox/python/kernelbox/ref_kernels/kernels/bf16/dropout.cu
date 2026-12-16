#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, const bool *mask,
                             __nv_bfloat16 *out, unsigned int n) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= n) return;
    __nv_bfloat162 two = __float2bfloat162_rn(2.0f);
    unsigned int two_bits = *(unsigned int*)&two;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        unsigned int p;
        asm volatile("ld.global.b32 %0, [%1];" : "=r"(p) : "l"(input + i + (unsigned int)(2 * k)));
        unsigned int j0 = i + (unsigned int)(2 * k);
        unsigned int lo = mask[j0] ? (p & 0xffffu) : 0u;
        unsigned int hi = mask[j0 + 1] ? (p & 0xffff0000u) : 0u;
        p = lo | hi;
        asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(p) : "r"(two_bits));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(out + j0), "r"(p));
    }
}
