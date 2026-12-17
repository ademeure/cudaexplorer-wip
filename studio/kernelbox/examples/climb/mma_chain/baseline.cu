// mma_chain baseline: ptxas's build of one warp's dependent m16n8k16 F32
// accumulate chain (analysis/sm120_sass_wins/mma_chain/chain16.cu, SASS 0).
// ptxas spaces every dependent HMMA 29 cycles (NVIDIA's contract).
#include <cstdint>
__device__ __forceinline__ void mma(float4& d, const uint4& a, const uint2& b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
extern "C" __global__ void __launch_bounds__(256) chain(const uint4* __restrict__ A, const uint2* __restrict__ B,
                                                        float4* __restrict__ out, int iters) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 a = A[t & 1023];
    const uint2 b = B[t & 1023];
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int it = 0; it < iters; ++it) {
        a.x += 1;
        #pragma unroll
        for (int j = 0; j < 16; ++j) mma(acc, a, b);
    }
    out[t] = acc;
}
