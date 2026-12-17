// fp4_gemv.cu — FP4 weights x bf16 activations, one GEMV per launch.
//
// Contract:  y[n] = sum over k of  dequant(W[n][k]) * x[k]
//   x  bf16      [K]           the activation vector
//   W  e2m1 u8   [N][K/2]      PACKED weight codes: even k in the LOW
//                              nibble of a byte, odd k in the HIGH nibble
//   S  ue8m0 u8  [N][K/32]     one power-of-two scale per 32 k of a row
//   y  bf16      [N]           the output
// A weight value is E2M1_LUT[nibble] * 2^(S[n][k/32] - 127).
// One warp owns one row; the 32 lanes stride over the row's BYTES, so each
// lane does two k. The sum is float32 and the store rounds to bf16.
// NOT optimized: byte-at-a-time loads, the scale is re-read per byte, no
// shared tiling, no vector loads. The LAYOUT is the real one.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 8;                  // 8 output rows per block
constexpr int THREADS = WARP * WARPS_PER_BLOCK;     // 256
constexpr int SCALE_BLOCK = 32;                     // k values per ue8m0 scale

// grid.x for a given N. The plan file must use the same number.
constexpr int blocks_for(int n) {
    return (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
}
static_assert(blocks_for(4096) == 512, "grid.x for fp4_gemv_4096x4096");
static_assert(blocks_for(7168) == 896, "grid.x for fp4_gemv_7168x2048");
static_assert(blocks_for(2048) == 256, "grid.x for fp4_gemv_2048x7168");

// A ue8m0 scale code s means 2^(s-127). A float32 with exponent field s and
// no mantissa IS that value, so one shift builds it.
//
// The shift is WRONG for two of the 256 codes, on purpose:
//   code 0   gives 0.0 here. The format says 2^-127.
//   code 255 gives +Inf here. The format says NaN.
// Neither code can arrive. quantize_e2m1_blocks emits code 255 only for a
// NaN scale. It emits code 0 only when a block's largest magnitude is under
// 6 * 2^-127 (about 3.5e-38). These plans feed finite weights near
// 1/sqrt(K), and an all-zero block takes the fixed code 127. The one-shift
// decode is the point of a reference kernel, so it stays.
__device__ __forceinline__ float ue8m0(uint8_t s) {
    return __uint_as_float((unsigned int)s << 23);
}

// One e2m1 nibble -> float32. 1 sign (bit 3), 2 exponent (bias 1), 1
// mantissa. Magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4, 6. No NaN, no infinity.
__device__ __forceinline__ float decode_e2m1(unsigned int c) {
    const unsigned int e = (c >> 1) & 3u;
    const unsigned int m = c & 1u;
    // exponent 0 is the subnormal run (0 and 0.5); above it the value is
    // (1 + m/2) * 2^(e-1), built straight in float32 bits.
    const float v = (e == 0u) ? (m ? 0.5f : 0.0f)
                              : __uint_as_float(((e + 126u) << 23) | (m << 22));
    return __uint_as_float(__float_as_uint(v) | ((c & 8u) << 28));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int N, int K>
__device__ __forceinline__ void fp4_gemv_body(const __nv_bfloat16* __restrict__ x,
                                              const uint8_t* __restrict__ w,
                                              const uint8_t* __restrict__ s,
                                              __nv_bfloat16* __restrict__ y) {
    static_assert(K % SCALE_BLOCK == 0, "K must be a multiple of 32");
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= N) return;
    const uint8_t* wrow = w + (size_t)row * (K / 2);
    const uint8_t* srow = s + (size_t)row * (K / SCALE_BLOCK);
    float acc = 0.0f;
    for (int t = lane; t < K / 2; t += WARP) {
        const uint8_t byte = wrow[t];
        const int k = 2 * t;
        // SCALE_BLOCK is even, so both nibbles of a byte share one scale.
        const float sc = ue8m0(srow[k / SCALE_BLOCK]);
        acc += sc * (decode_e2m1(byte & 0xFu) * __bfloat162float(x[k])
                     + decode_e2m1(byte >> 4) * __bfloat162float(x[k + 1]));
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = __float2bfloat16_rn(acc);
}

// ---- one entry per shape. N x K is in the name. ------------------------

extern "C" __global__ void __launch_bounds__(THREADS)
fp4_gemv_4096x4096(const __nv_bfloat16* __restrict__ x,
                   const uint8_t* __restrict__ w,
                   const uint8_t* __restrict__ s,
                   __nv_bfloat16* __restrict__ y) {
    fp4_gemv_body<4096, 4096>(x, w, s, y);
}

extern "C" __global__ void __launch_bounds__(THREADS)
fp4_gemv_7168x2048(const __nv_bfloat16* __restrict__ x,
                   const uint8_t* __restrict__ w,
                   const uint8_t* __restrict__ s,
                   __nv_bfloat16* __restrict__ y) {
    fp4_gemv_body<7168, 2048>(x, w, s, y);
}

extern "C" __global__ void __launch_bounds__(THREADS)
fp4_gemv_2048x7168(const __nv_bfloat16* __restrict__ x,
                   const uint8_t* __restrict__ w,
                   const uint8_t* __restrict__ s,
                   __nv_bfloat16* __restrict__ y) {
    fp4_gemv_body<2048, 7168>(x, w, s, y);
}
