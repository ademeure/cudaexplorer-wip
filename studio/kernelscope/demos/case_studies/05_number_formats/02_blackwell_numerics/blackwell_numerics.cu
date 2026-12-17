// LESSON 05-02: One instruction instead of a sequence: warp amax and stochastic rounding.
// GPU: B300 (sm_103a). Plans: mxfp8_shfl.toml, mxfp8_redux.toml, mxfp8_shfl4.toml,
// mxfp8_redux4.toml, sr_integer.toml, sr_hw.toml (and sr_hw@large.toml, mxfp8_*@pair.toml).
//
// Blackwell turned two pieces of number-format plumbing into single instructions:
// redux.sync.max.abs.f32 finds a warp's largest |x|, and cvt.rs rounds to bf16 stochastically.
// Each instruction sits beside the old sequence, held to it bit for bit, and bench_pair times the
// two in one dispatch on one B300. What one instruction is worth depends on what else limits the kernel.
//
// Sections:
//   1. The amax of a warp by shuffles
//   2. The same amax in one instruction
//   3. Four values a thread
//   4. Stochastic rounding, spelled in integer code
//   5. Stochastic rounding in one instruction
//   6. Try it

#include "common/case_studies.cuh"

// Sections 1 to 3 share the end of an MXFP8 quantizer. Every 32 values get
// one power-of-two scale X = 2^(floor(log2 amax) - 8), stored as an E8M0
// byte (an exponent, no mantissa), so the byte is amax's exponent field
// minus 8, and 1 / X is built straight into a float's exponent field.

// cvt.rn.satfinite.e4m3x2.f32 packs two floats into two E4M3 bytes; keep one
__device__ __forceinline__ unsigned char to_e4m3(float v) {
    unsigned short h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(0.0f), "f"(v));
    return (unsigned char)h;
}

// Value i of a block whose amax is m: its E4M3 code, and from lane 0 the
// block's E8M0 scale byte and its amax.
__device__ __forceinline__ void mx_store(float v, float m, int i, int n, unsigned char* __restrict__ q,
                                         unsigned char* __restrict__ scale, float* __restrict__ amax) {
    const int s = max((int)(__float_as_uint(m) >> 23) - 8, 0);       // E8M0 byte: X = 2^(s - 127)
    const float inv_x = __uint_as_float((unsigned)(254 - s) << 23);  // 1 / X = 2^(127 - s), exact
    if (i < n) q[i] = to_e4m3(v * inv_x);                            // |v / X| < 512
    if (lane_id() == 0 && i < n) {
        scale[i >> 5] = (unsigned char)s;
        amax[i >> 5] = m;
    }
}

// Sections 4 and 5: each thread applies the same small update STEPS times
// to two bf16 weights that start at 1.0, with round-to-nearest and with
// stochastic rounding, and writes each final weight's error.
#define STEPS 1000

// cvt.rn.bf16x2.f32: round to nearest even; the first operand lands in the high half
__device__ __forceinline__ unsigned cvt_rn_bf16x2(float hi, float lo) {
    unsigned d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ float bf_hi(unsigned w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ float bf_lo(unsigned w) { return __uint_as_float(w << 16); }

// lowbias32, a bijective integer hash. Fed a counter unique to each (step,
// pair), it is a counter-based generator: no state to carry.
__device__ __forceinline__ unsigned hash32(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

// Each final weight minus the exact sum 1 + STEPS * u, rounded once.
__device__ __forceinline__ void store_errors(int i, unsigned w_rn, unsigned w_sr, float uh, float ul,
                                             float2* __restrict__ err_rn, float2* __restrict__ err_sr) {
    const float th = fmaf((float)STEPS, uh, 1.0f), tl = fmaf((float)STEPS, ul, 1.0f);
    err_rn[i] = make_float2(bf_lo(w_rn) - tl, bf_hi(w_rn) - th);
    err_sr[i] = make_float2(bf_lo(w_sr) - tl, bf_hi(w_sr) - th);
}

// ============================================================================
// 1. The amax of a warp by shuffles
// ============================================================================
//
// Every activation that feeds an MX GEMM is quantized first, and the scale
// comes from the amax, max |x| over the block. With one value a thread, a
// 32-value MX block is one warp. The classic reduction is a butterfly: each
// round, lane i reads lane i ^ o (SHFL.BFLY) and keeps the larger (FMNMX),
// for o = 16 down to 1. Each FMNMX waits for its shuffle, so the five round
// trips run one after another.

__device__ __forceinline__ float amax_shfl(float v) {
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    return m;
}

extern "C" __global__ void __launch_bounds__(256)
mxfp8_shfl(const float* __restrict__ x, unsigned char* __restrict__ q,
           unsigned char* __restrict__ scale, float* __restrict__ amax, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // one value a thread, so
    const float v = i < n ? x[i] : 0.0f;                    // one warp is one MX block
    mx_store(v, amax_shfl(v), i, n, q, scale, amax);
}

// sass_range with opcodes (captures/01_shfl_rows.txt) counts 46 rows, and
// the tree is 11 of them: an FADD with an |x| operand for fabsf, then 5
// SHFL.BFLY, each followed by the FMNMX that waits for it. The rest is
// mx_store: a shift and a VIMNMX.U32 for the scale byte, one FMUL, and one
// F2FP.SATFINITE.E4M3 for the code.
// The run at check (1M values) records the digests of q, scale and amax
// (captures/02_shfl_run.json). Its outcome is "ran", because it is the
// reference every other quantizer here is held to.

// ============================================================================
// 2. The same amax in one instruction
// ============================================================================
//
// On sm_100a and sm_103a redux.sync also takes f32 max with .abs. It is one
// instruction, CREDUX.MAXABS.F32, whose destination is a uniform register,
// one value for the whole warp. Max is exact, so on finite inputs the two
// kernels must agree bit for bit.

__device__ __forceinline__ float amax_redux(float v) {
    float m;
    asm volatile("redux.sync.max.abs.f32 %0, %1, 0xffffffff;" : "=f"(m) : "f"(v));
    return m;
}

extern "C" __global__ void __launch_bounds__(256)
mxfp8_redux(const float* __restrict__ x, unsigned char* __restrict__ q,
            unsigned char* __restrict__ scale, float* __restrict__ amax, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n ? x[i] : 0.0f;
    mx_store(v, amax_redux(v), i, n, q, scale, amax);
}

// 37 rows against 46 (captures/03_redux_rows.txt): the tree became one
// CREDUX.MAXABS.F32 and an IMAD.U32 that copies its uniform result to a
// per-thread register. same_as says "identical" for q, scale and amax
// (captures/04_redux_same_as.json).
// At shape big (256M values) the tree takes about 802 us, 1,726 GB/s
// (captures/05_shfl_big.json). The pair runs the named plan "pair", half that
// size so both sides fit the serve's 2 GiB cap: redux is FASTER by 7.7%
// (noise 0.03%), 372 against 402 us (captures/06_amax_pair.json).
// ktime on 4,096 CTAs inside the grid (warps: {ctas: [400000, 404095]}) and a
// ktime_query of every wait show the tree's warps living 2,935 cycles, each
// shuffle waiting 103 to 124, while redux's live 1,896 with no shuffle wait
// (captures/07_shfl_ktime.json, 08_shfl_waits.txt, 09_redux_ktime.json,
// 10_redux_waits.txt). One warp alone (grid 1, block 32) waits only 21
// cycles a shuffle (captures/11_shfl_alone.json, 12_shfl_alone_waits.txt), so
// the rest is the SM's 64 warps queueing for its shuffle unit.
// The kernel is latency-bound (Little's law: throughput = bytes in flight /
// latency), so a shorter warp life frees its slot for the next load sooner.

// ============================================================================
// 3. Four values a thread
// ============================================================================
//
// Each thread now loads four values, x[base + 256 j] for j = 0 to 3, before
// it reduces any. Each j is still one MX block per warp, so the outputs are
// the same bytes, but a warp has four loads in flight instead of one.

extern "C" __global__ void __launch_bounds__(256)
mxfp8_shfl4(const float* __restrict__ x, unsigned char* __restrict__ q,
            unsigned char* __restrict__ scale, float* __restrict__ amax, int n) {
    const int base = blockIdx.x * 1024 + threadIdx.x;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = base + 256 * j < n ? x[base + 256 * j] : 0.0f;  // 4 loads in flight
#pragma unroll
    for (int j = 0; j < 4; ++j) mx_store(v[j], amax_shfl(v[j]), base + 256 * j, n, q, scale, amax);
}

extern "C" __global__ void __launch_bounds__(256)
mxfp8_redux4(const float* __restrict__ x, unsigned char* __restrict__ q,
             unsigned char* __restrict__ scale, float* __restrict__ amax, int n) {
    const int base = blockIdx.x * 1024 + threadIdx.x;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = base + 256 * j < n ? x[base + 256 * j] : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) mx_store(v[j], amax_redux(v[j]), base + 256 * j, n, q, scale, amax);
}

// Four loads in flight halve the time: the tree with four values a thread is
// FASTER than with one by 48.8%, 206 against 402 us
// (captures/13_four_pair.json). The grids differ, so the call carries
// launch_differs, which is fine, because the question is the whole kernel.
// Now the reductions are a bigger share of what is left, and redux against
// the tree is FASTER by 19.9%, 165 against 206 us
// (captures/14_amax4_pair.json), where with one value a thread it was 7.7%.
// The better the rest of a kernel hides latency, the more a serial chain of
// shuffles matters.

// ============================================================================
// 4. Stochastic rounding, spelled in integer code
// ============================================================================
//
// bf16 values between 1 and 2 are 2^-7 apart, so a weight of 1.0 plus an
// update of 0.001 rounds back to 1.0, every step: the weight stagnates.
// Stochastic rounding (SR) returns the upper neighbour with probability
// equal to the distance from the lower one, so E[SR(x)] = x. For bf16 it is
// short in integer code: add 16 random bits to the 16 bits bf16 drops, then
// cut them off. hash32 of a counter unique to the step and the pair gives
// fresh bits each step.

extern "C" __global__ void __launch_bounds__(256)
sr_integer(const float2* __restrict__ grad, float2* __restrict__ err_rn,
           float2* __restrict__ err_sr, int pairs, float lr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // one thread: two bf16 weights
    if (i >= pairs) return;
    const float uh = lr * grad[i].y, ul = lr * grad[i].x;   // each weight's per-step update
    unsigned w_rn = 0x3F803F80u, w_sr = 0x3F803F80u;        // bf16x2 (1.0, 1.0)
#pragma unroll 4
    for (int k = 0; k < STEPS; ++k) {
        w_rn = cvt_rn_bf16x2(bf_hi(w_rn) + uh, bf_lo(w_rn) + ul);
        const float h = bf_hi(w_sr) + uh, l = bf_lo(w_sr) + ul;
        const unsigned r = hash32((unsigned)(k * pairs + i));      // one counter per (step, pair)
        w_sr = ((__float_as_uint(h) + (r >> 16)) & 0xFFFF0000u)    // r[31:16] rounds hi
             | ((__float_as_uint(l) + (r & 0xFFFFu)) >> 16);       // r[15:0] rounds lo
    }
    store_errors(i, w_rn, w_sr, uh, ul, err_rn, err_sr);
}

// 126 rows, with the loop unrolled 4 times (captures/15_sri_rows.txt). Each
// step has one F2FP.BF16.F32.PACK_AB for round-to-nearest, the hash's IMADs,
// shifts and LOP3s, and integer adds and masks for the rounding, so the
// random bits cost more rows than the rounding does.
// The run at lr = 1e-3 takes about 104 us and records the digests of err_rn
// and err_sr (captures/16_sri_run.json), which section 5 is held to.
// This version skips satfinite, so it is exact only away from overflow.
// Which half of r rounds which value matters in section 5.

// ============================================================================
// 5. Stochastic rounding in one instruction
// ============================================================================
//
// cvt.rs.satfinite.bf16x2.f32 d, hi, lo, rbits converts two floats into one
// bf16x2 word with 32 random bits you supply, because the hardware has no
// random generator. In SASS it is F2FP.SATFINITE.BF16.F32.PACK_AB.RS.
// same_as holds it to section 4's integer code, which says r[31:16] rounds
// hi and r[15:0] rounds lo.

__device__ __forceinline__ unsigned cvt_rs_bf16x2(float hi, float lo, unsigned r) {
    unsigned d;
    asm("cvt.rs.satfinite.bf16x2.f32 %0, %1, %2, %3;" : "=r"(d) : "f"(hi), "f"(lo), "r"(r));
    return d;
}

extern "C" __global__ void __launch_bounds__(256)
sr_hw(const float2* __restrict__ grad, float2* __restrict__ err_rn,
      float2* __restrict__ err_sr, int pairs, float lr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const float uh = lr * grad[i].y, ul = lr * grad[i].x;
    unsigned w_rn = 0x3F803F80u, w_sr = 0x3F803F80u;
#pragma unroll 4
    for (int k = 0; k < STEPS; ++k) {
        w_rn = cvt_rn_bf16x2(bf_hi(w_rn) + uh, bf_lo(w_rn) + ul);
        const unsigned r = hash32((unsigned)(k * pairs + i));
        w_sr = cvt_rs_bf16x2(bf_hi(w_sr) + uh, bf_lo(w_sr) + ul, r);   // one F2FP ... .RS
    }
    store_errors(i, w_rn, w_sr, uh, ul, err_rn, err_sr);
}

// 121 rows against 126, with 4 F2FP.SATFINITE.BF16.F32.PACK_AB.RS in place of
// the adds and masks (captures/17_srhw_rows.txt). same_as says "identical"
// for err_rn and err_sr (captures/18_srhw_run.json), so after 1000 roundings
// of 262,144 weights the hardware rounds exactly as the integer code does.
// The pair calls it FASTER by 4.6% over a noise band of 0.4%, 100 against
// 104 us (captures/19_sr_pair.json). The gain is small because bf16's cut
// is always at bit 16. The instruction earns more in FP8 and FP4.
// h5_stats reads each error's mean (a bias) and std (the noise), at lr 1e-3
// (captures/20_rn_stats.json, 21_sr_stats.json) and at lr 1e-2 with the
// named plan "large" (captures/22_srhw_large.json, 23_rn_large_stats.json):
//
//   lr      true change   round to nearest        stochastic rounding
//   1e-3    +1.0 a mean   mean -0.999, std 0.986   mean -0.000005, std 0.0997
//   1e-2    +10          mean -7.21,  std 6.51    mean -0.00019,  std 0.658
//
// Round-to-nearest loses every update below half an ulp, all of it at 1e-3
// and 72% at 1e-2. Stochastic rounding is unbiased and pays in noise, a
// random walk of at most sqrt(K) x ulp / 2 after K steps, which training
// tolerates far better than a bias.

// ============================================================================
// 6. Try it
// ============================================================================
//
// - Use redux.sync.max.abs.NaN.f32 in amax_redux. same_as against mxfp8_shfl
//   still says identical, because randn has no NaN to propagate.
// - ktime mxfp8_shfl with grid [148, 1, 1], then [1184, 1, 1]. Expect the SHFL
//   waits to grow from the one-warp 21 cycles toward the full grid's 103 to 124.
// - In sr_hw, replace k * pairs + i by i, the same bits every step. Expect
//   err_sr's std to explode, because a weight's threshold never moves.
// - Double STEPS. Expect round-to-nearest's error to double and stochastic
//   rounding's std to grow by about sqrt(2), the sign of a random walk.
