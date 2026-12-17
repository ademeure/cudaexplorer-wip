// LESSON 02-01: When fewer instructions pay: only when the bytes are close.
// GPU: L4 (sm_89). Plans: fir_taps.toml, fir_params.toml, permute_div.toml,
// permute_fastdiv.toml, gemv_i8_scalar.toml and gemv_i8_dp4a.toml, plus a
// check plan (<function>@check.toml) for each of the first four.
//
// Three tricks cut instructions: weights as kernel parameters, a multiply in
// place of an integer divide, and four int8 products per instruction. Each
// pair is checked to give the same bytes and timed from DRAM and from a warm
// L2. A streaming kernel is bound by its bytes, so the saving shows only when
// the bytes are close. The first trick saves load instructions, the second
// latency before a thread's one load, and the third issue slots.
//
// Sections:
//   1. Eight weights, as loads or as operands (an 8-tap FIR filter).
//   2. A divide is twenty instructions (a permute's index math).
//   3. Four products per instruction (an int8 GEMV, scalar and dp4a).
//   4. Try it.

#include "common/case_studies.cuh"

// ============================================================================
// 1. Eight weights, as loads or as operands
// ============================================================================
//
// A FIR filter is y[i] = sum over k of w[k] x[i + k], with 8 fixed weights.
// fir_taps reads them from a global array, and fir_params takes them as 8
// float parameters. Both kernels take both forms, so one plan serves both and
// bench_pair's work key sees the same work.

// One output: 8 taps, oldest sample first, one rounding per tap.
__device__ __forceinline__ float fir8(const float* __restrict__ p,
                                      float w0, float w1, float w2, float w3,
                                      float w4, float w5, float w6, float w7) {
    float acc = w0 * p[0];
    acc = fmaf(w1, p[1], acc);
    acc = fmaf(w2, p[2], acc);
    acc = fmaf(w3, p[3], acc);
    acc = fmaf(w4, p[4], acc);
    acc = fmaf(w5, p[5], acc);
    acc = fmaf(w6, p[6], acc);
    acc = fmaf(w7, p[7], acc);
    return acc;
}

extern "C" __global__ void __launch_bounds__(256)
fir_taps(const float* __restrict__ x, float* __restrict__ y, int n,
         float w0, float w1, float w2, float w3,              // not read here
         float w4, float w5, float w6, float w7,
         const float* __restrict__ taps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = fir8(x + i, taps[0], taps[1], taps[2], taps[3],
                taps[4], taps[5], taps[6], taps[7]);     // 8 loads, 8 registers
}

// The driver copies kernel arguments into constant bank 0, and an FFMA can
// name a word of it as an operand, broadcast to the whole warp.
extern "C" __global__ void __launch_bounds__(256)
fir_params(const float* __restrict__ x, float* __restrict__ y, int n,
           float w0, float w1, float w2, float w3,
           float w4, float w5, float w6, float w7,
           const float* __restrict__ taps) {                // not read here
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = fir8(x + i, w0, w1, w2, w3, w4, w5, w6, w7); // weights in c[0x0]
}

// - fir_taps is 38 rows with 16 LDG.E.CONSTANT (captures/01_fir_taps_sass.json).
//   fir_params is 28 rows with 8, and its FFMAs read c[0x0][0x174] to
//   c[0x0][0x190], w0 to w7 (captures/02_fir_params_sass.json,
//   03_fir_params_listing.txt). blockDim.x is c[0x0][0x0] in the same bank.
// - The build reply gives fir_taps 26 registers (live peak 22) and
//   fir_params 22 (live peak 13), because the weights sit in registers
//   (captures/04_build.json). That costs nothing at 6 CTAs per SM.
// - Both checks pass a ramp through exactly, y[i] = i + 3.5
//   (captures/05_fir_taps_check.json, 06_fir_params_check.json).
// - bench_pair, both kernels in one dispatch on one board:
//     l2 (8 MB), warm, 20 launches   22 us -> 14 us   FASTER -35.9 % (noise 2.3 %)
//     dram (128 MB), swept          977 us -> 977 us  PARITY 0.0 % (noise 0.2 %)
//   (captures/07_fir_warm_pair.json, 10_fir_dram_pair.json). sol puts both
//   DRAM runs at 92 % of the roof (captures/08_fir_taps_dram.json,
//   09_fir_params_dram.json).
// - Why: the weight loads add no DRAM bytes and hide under the sample loads.
//   Warm, the 8 extra warp-wide loads cost about 2 SM cycles each, while a
//   constant-bank operand takes no load slot at all.

// ============================================================================
// 2. A divide is twenty instructions
// ============================================================================
//
// q.transpose(1, 2).contiguous() turns each output index into 4 coordinates
// with / and % by run-time sizes, and the GPU has no integer divide.
// permute_div is that plain spelling. It also takes the next kernel's magic
// numbers and ignores them, so both share one plan.

extern "C" __global__ void __launch_bounds__(256)
permute_div(const float* __restrict__ x, float* __restrict__ y, unsigned total,
            unsigned D, unsigned S, unsigned H,           // head dim, sequence, heads
            unsigned D_mul, unsigned D_shr, unsigned S_mul, unsigned S_shr,
            unsigned H_mul, unsigned H_shr) {             // not read here
    const unsigned o = blockIdx.x * blockDim.x + threadIdx.x;   // output index: [b, h, s, d]
    if (o >= total) return;
    const unsigned d = o % D, t = o / D;
    const unsigned s = t % S, u = t / S;
    const unsigned h = u % H, b = u / H;
    y[o] = x[((b * S + s) * H + h) * D + d];            // input index: [b, s, h, d]
}

// PyTorch's IntDivider and CUTLASS's FastDivmod precompute a magic multiplier
// and shift per divisor: n / d = (umulhi(n, mul) + n) >> shr for n, d < 2^31.
// Here the plan's [dims] table is the host that computes them.
__device__ __forceinline__ unsigned fast_div(unsigned n, unsigned mul, unsigned shr) {
    return (__umulhi(n, mul) + n) >> shr;               // IMAD.HI.U32, then SHF.R
}

extern "C" __global__ void __launch_bounds__(256)
permute_fastdiv(const float* __restrict__ x, float* __restrict__ y, unsigned total,
                unsigned D, unsigned S, unsigned H,
                unsigned D_mul, unsigned D_shr, unsigned S_mul, unsigned S_shr,
                unsigned H_mul, unsigned H_shr) {
    const unsigned o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= total) return;
    const unsigned t = fast_div(o, D_mul, D_shr), d = o - t * D;
    const unsigned u = fast_div(t, S_mul, S_shr), s = t - u * S;
    const unsigned b = fast_div(u, H_mul, H_shr), h = u - b * H;
    y[o] = x[((b * S + s) * H + h) * D + d];
}

// - permute_div is 76 rows with 3 I2F.U32.RP, 3 MUFU.RCP, 3 F2I and 6
//   IMAD.HI.U32 (captures/11_permute_div_sass.json), and sass_provenance puts
//   about 20 rows on each line of / and % (captures/12_permute_div_lines.txt):
//   a float reciprocal, a Newton step, then a quotient fix-up.
// - permute_fastdiv is 28 rows with 3 IMAD.HI.U32 and 3 SHF.R.U32.HI and no
//   I2F, MUFU or F2I (captures/13_permute_fastdiv_sass.json).
// - Both checks pass exactly (captures/14_permute_div_check.json,
//   15_permute_fastdiv_check.json), and the warm pair holds all 2,560,000
//   outputs equal: 21.3 us -> 14.3 us, FASTER -32.7 % (noise 1.9 %)
//   (captures/16_permute_warm_pair.json).
// - Why: the division chains are dependent and run before the one load. ktime
//   gives a warp about 1,700 cycles against 1,000 (captures/17_permute_div_ktime.json,
//   18_permute_fastdiv_ktime.json), and 29 rounds of warps per SM at 2 GHz
//   turn that into about the measured times. The XU pipe (16 results a clock
//   per SM) is busy more than half the time too, which lengthens the chains.

// ============================================================================
// 3. Four products per instruction
// ============================================================================
//
// A W8A8 GEMV computes y[n] = (sum over k of W[n][k] x[k]) * w_scale[n] *
// x_scale as an exact int32 dot product, one warp per row. Each lane loads 16
// weights and 16 activations per step, and 8 steps cover K = 4096.

#define K 4096                          // input features: one weight row is 4 KB
#define CHUNKS (K / 16 / 32)            // 16-byte chunks per lane per row: 8

// One IMAD in asm, so the compiler cannot turn the loop back into a dp4a.
__device__ __forceinline__ int mad_s32(int a, int b, int c) {
    int d;
    asm("mad.lo.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Four products of packed int8, one byte at a time, each sign-extended.
__device__ __forceinline__ int dot4_scalar(int a, int b, int c) {
#pragma unroll
    for (int j = 0; j < 32; j += 8)
        c = mad_s32((int)(signed char)(a >> j), (int)(signed char)(b >> j), c);
    return c;
}

extern "C" __global__ void __launch_bounds__(256)
gemv_i8_scalar(const int4* __restrict__ W,        // [N][K] int8, row-major
               const int4* __restrict__ x,        // [K] int8 activations
               const float* __restrict__ w_scale, // [N] one scale per row
               float x_scale,                     // one scale for x
               float* __restrict__ y, int N) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);   // one warp per row
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const int4* w = W + (size_t)row * (K / 16);
    int acc = 0;
#pragma unroll
    for (int i = 0; i < CHUNKS; ++i) {
        const int4 a = w[i * 32 + lane];                  // 16 weights
        const int4 b = x[i * 32 + lane];                  // 16 activations
        int d = dot4_scalar(a.x, b.x, 0);                 // 16 multiply-adds
        d = dot4_scalar(a.y, b.y, d);
        d = dot4_scalar(a.z, b.z, d);
        d = dot4_scalar(a.w, b.w, d);
        acc += d;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(CS_FULL_MASK, acc, o);
    if (lane == 0) y[row] = (float)acc * w_scale[row] * x_scale;   // dequantize
}

// __dp4a(a, b, c) is one IDP.4A.S8.S8: 4 multiply-adds of packed bytes.
extern "C" __global__ void __launch_bounds__(256)
gemv_i8_dp4a(const int4* __restrict__ W, const int4* __restrict__ x,
             const float* __restrict__ w_scale, float x_scale,
             float* __restrict__ y, int N) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const int4* w = W + (size_t)row * (K / 16);
    int acc = 0;
#pragma unroll
    for (int i = 0; i < CHUNKS; ++i) {
        const int4 a = w[i * 32 + lane];
        const int4 b = x[i * 32 + lane];
        int d = __dp4a(a.x, b.x, 0);                      // 4 multiply-adds each
        d = __dp4a(a.y, b.y, d);
        d = __dp4a(a.z, b.z, d);
        d = __dp4a(a.w, b.w, d);
        acc += d;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(CS_FULL_MASK, acc, o);
    if (lane == 0) y[row] = (float)acc * w_scale[row] * x_scale;
}

// - gemv_i8_dp4a is 95 rows with 32 IDP.4A.S8.S8 (captures/20_gemv_dp4a_sass.json).
//   gemv_i8_scalar is 698, 7.3 times as many, mostly PRMT and shifts that
//   sign-extend each byte, about 7 per word (captures/19_gemv_scalar_sass.json).
// - Integer sums are exact, so same_as holds the outputs bit for bit
//   (captures/21_gemv_scalar_dram.json, 22_gemv_dp4a_dram.json).
// - bench_pair (captures/23_gemv_dram_pair.json, 26_gemv_warm_pair.json):
//     swept, from DRAM    70 us -> 69 us   PARITY -2.7 % (noise 6.1 %)
//     warm, 20 launches   13 us -> 11 us   FASTER -17.8 % (noise 1.2 %)
//   sol is 241 GB/s from DRAM and 1,278 and 1,556 GB/s warm
//   (captures/24_gemv_scalar_warm.json, 25_gemv_dp4a_warm.json).
// - Why: an sm_89 SM finishes 2 integer warp instructions a cycle, so the
//   scalar kernel needs about 12 us of issue and dp4a 1.6 us. The 16.8 MB
//   take 56 us from DRAM and under 11 us from L2, so only warm does the
//   scalar issue become the longer pole. With several tokens a step the
//   issue grows and the bytes do not: scalar becomes issue-bound at about 5
//   tokens and dp4a at about 35.

// ============================================================================
// 4. Try it
// ============================================================================
//
// - Declare `__constant__ float taps_c[8];` and read it: the FFMAs name bank
//   3 (c[0x3][0x0] onward), the same broadcast operand.
// - Make D a #define in permute_div: nvcc does the magic-number trick itself,
//   and sass_range counts two MUFU.RCP instead of three.
// - Set S_shr = 9 in permute_fastdiv.toml: the pair's outputs "same" fails,
//   while the check plan (its own constants) still passes.
// - Replace mad_s32 by a plain multiply-add: IDP.4A.S8.S8 comes back in
//   gemv_i8_scalar, wrapped in byte shuffles.
