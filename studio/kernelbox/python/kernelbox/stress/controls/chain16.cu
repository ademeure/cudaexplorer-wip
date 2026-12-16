// Negative control (adapted from analysis/sm120_sass_wins/mma_chain/chain16.cu): the
// F32 accumulate chain at S1 is interlocked on sm_120a (D147), so it must PASS every
// shape. SASS is defined here so the controls runner builds the __sass__ path.
#define SASS 1
// chain16.cu: chain8.cu with the lap loop inside the SASS block: 16 HMMAs per trip, the
// loop counter and branch hidden in the MMA interval. iters >= 1 (a do-while).
// - IADD3 V0 and ISETP sit between two HMMAs: the second waits for the tensor pipe, which
//   covers IADD3 -> ISETP (5 cycles) and ISETP -> the @VP0 guards (13).
// - The last lap's IADD3 of a.x is predicated off; the two NOPs keep any read of acc after
//   the block 30 cycles from the last HMMA (D0/D1 land at 20, D2/D3 at 28, no scoreboard).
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
#if SASS
        __sass__(sched(exact), inout(acc), inout(a), in(b), in(iters)) {
            {S1 W- R- B-} MOV V0, $iters
            {S6 W- R- B-} IADD3 $a.0, $a.0, 0x1, RZ
        lap:
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} IADD3 V0, V0, -0x1, RZ
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} ISETP.NE.AND VP0, PT, V0, RZ, PT
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} HMMA.16816.F32 $acc, $a, $b, $acc
            {S1 W- R- B-} @VP0 IADD3 $a.0, $a.0, 0x1, RZ
            {S5 W- R- B-} @VP0 BRA lap
            {S12 Y W- R- B-} NOP
            {S12 Y W- R- B-} NOP
        } else {
            for (int it = 0; it < iters; ++it) { a.x += 1; for (int j = 0; j < 16; ++j) mma(acc, a, b); }
        }
#else
    for (int it = 0; it < iters; ++it) {
        a.x += 1;
        #pragma unroll
        for (int j = 0; j < 16; ++j) mma(acc, a, b);
    }
#endif
    out[t] = acc;
}
