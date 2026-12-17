// fp8_gemv.cu — FP8 weights x bf16 activations, one GEMV per launch.
//
// Contract:  y[n] = sum over k of  dequant(W[n][k]) * x[k]
//   x  bf16      [K]           the activation vector
//   W  e4m3 u8   [N][K]        weight codes, row major
//   S  ue8m0 u8  [N][K/128]    one power-of-two scale per 128 k of a row
//   y  bf16      [N]           the output
// A weight value is E4M3_LUT[W[n][k]] * 2^(S[n][k/128] - 127).
// One warp owns one row; the 32 lanes stride over k; the sum is float32 and
// the store rounds to bf16 (nearest, ties to even).
// NOT optimized: byte-at-a-time loads, the scale is re-read per element, no
// shared-memory tiling and no vector loads. The LAYOUT is the real one, so a
// tuned kernel keeps this exact signature and only changes how it reads.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 8;                  // 8 output rows per block
constexpr int THREADS = WARP * WARPS_PER_BLOCK;     // 256
constexpr int SCALE_BLOCK = 128;                    // k values per ue8m0 scale

// grid.x for a given N. The plan file must use the same number.
constexpr int blocks_for(int n) {
    return (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
}
static_assert(blocks_for(4096) == 512, "grid.x for fp8_gemv_4096x4096");
static_assert(blocks_for(7168) == 896, "grid.x for fp8_gemv_7168x2048");
static_assert(blocks_for(2048) == 256, "grid.x for fp8_gemv_2048x7168");

// A ue8m0 scale code s means 2^(s-127). A float32 with exponent field s and
// no mantissa IS that value, so one shift builds it.
//
// The shift is WRONG for two of the 256 codes, on purpose:
//   code 0   gives 0.0 here. The format says 2^-127.
//   code 255 gives +Inf here. The format says NaN.
// Neither code can arrive. quantize_e4m3_blocks emits code 255 only for a
// NaN scale. It emits code 0 only when a block's largest magnitude is under
// 448 * 2^-127 (about 2.6e-36). These plans feed finite weights near
// 1/sqrt(K), and an all-zero block takes the fixed code 127. The one-shift
// decode is the point of a reference kernel, so it stays.
__device__ __forceinline__ float ue8m0(uint8_t s) {
    return __uint_as_float((unsigned int)s << 23);
}

// One e4m3 code -> float32. 1 sign, 4 exponent (bias 7), 3 mantissa, no
// infinity. Codes 0x7F and 0xFF are the only NaNs. The sign rides through
// the NaN branch, so 0xFF gives -NaN, the same as quantref's host table.
// The block quantizer saturates at 448 (code 0x7E) and emits neither NaN
// code, so this branch never runs for these plans.
__device__ __forceinline__ float decode_e4m3(uint8_t b) {
    const unsigned int sign = (unsigned int)(b & 0x80u) << 24;
    const unsigned int e = (b >> 3) & 0xFu;
    const unsigned int m = b & 7u;
    float v;
    if (e == 0u) {
        v = (float)m * (1.0f / 512.0f);         // subnormal: m * 2^-9
    } else if (e == 15u && m == 7u) {
        v = __uint_as_float(0x7FC00000u);       // NaN; the sign joins below
    } else {
        // normal: (1 + m/8) * 2^(e-7), built straight in float32 bits
        v = __uint_as_float(((e + 120u) << 23) | (m << 20));
    }
    return __uint_as_float(__float_as_uint(v) | sign);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int N, int K>
__device__ __forceinline__ void fp8_gemv_body(const __nv_bfloat16* __restrict__ x,
                                              const uint8_t* __restrict__ w,
                                              const uint8_t* __restrict__ s,
                                              __nv_bfloat16* __restrict__ y) {
    static_assert(K % SCALE_BLOCK == 0, "K must be a multiple of 128");
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= N) return;
    const uint8_t* wrow = w + (size_t)row * K;
    const uint8_t* srow = s + (size_t)row * (K / SCALE_BLOCK);
    float acc = 0.0f;
    for (int k = lane; k < K; k += WARP) {
        // The scale is a power of two, so scale * code is exact and the
        // order of the two multiplies cannot change the result.
        acc += ue8m0(srow[k / SCALE_BLOCK]) * decode_e4m3(wrow[k])
               * __bfloat162float(x[k]);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = __float2bfloat16_rn(acc);
}

// ---- one entry per shape. N x K is in the name. ------------------------

extern "C" __global__ void __launch_bounds__(THREADS)
fp8_gemv_4096x4096(const __nv_bfloat16* __restrict__ x,
                   const uint8_t* __restrict__ w,
                   const uint8_t* __restrict__ s,
                   __nv_bfloat16* __restrict__ y) {
    fp8_gemv_body<4096, 4096>(x, w, s, y);
}

extern "C" __global__ void __launch_bounds__(THREADS)
fp8_gemv_7168x2048(const __nv_bfloat16* __restrict__ x,
                   const uint8_t* __restrict__ w,
                   const uint8_t* __restrict__ s,
                   __nv_bfloat16* __restrict__ y) {
    fp8_gemv_body<7168, 2048>(x, w, s, y);
}

extern "C" __global__ void __launch_bounds__(THREADS)
fp8_gemv_2048x7168(const __nv_bfloat16* __restrict__ x,
                   const uint8_t* __restrict__ w,
                   const uint8_t* __restrict__ s,
                   __nv_bfloat16* __restrict__ y) {
    fp8_gemv_body<2048, 7168>(x, w, s, y);
}
