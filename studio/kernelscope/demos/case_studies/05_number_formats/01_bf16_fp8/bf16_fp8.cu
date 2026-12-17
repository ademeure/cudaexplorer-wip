// LESSON 05-01: bf16 and FP8 storage: where to round, and what a scale buys.
// GPU: L4 (sm_89). Plans: rmsnorm_bf16_f32w.toml, rmsnorm_bf16x2.toml, kv_quant_e4m3.toml,
// kv_quant_e5m2.toml, and the named plan rmsnorm_bf16x2@vouch.toml.
//
// A narrow format moves fewer bytes, and on a memory-bound kernel bytes are the time. The cost is
// precision, set by where you round and how you scale. Two kernels from LLM inference show both: a
// bf16 RMSNorm and an FP8 KV-cache writer. h5_diff and h5_accuracy count what each choice changed.
//
// Sections:
//   1. RMSNorm on bf16, rounded once
//   2. The same norm rounded twice, the way PyTorch does it
//   3. An FP8 E4M3 KV cache, one scale per vector
//   4. E5M2 instead: the error doubles
//   5. Try it

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "common/case_studies.cuh"

// Sections 1 and 2: one CTA of 256 threads normalizes one token of 4096 bf16.
// Each thread keeps its two 16-byte chunks in registers, so x is read once.
#define D 4096
#define THREADS 256
#define PER (D / 8 / THREADS)           // 16-byte chunks per thread: 2

// The first pass, which both norms share: load the row into v, sum the
// squares in f32, reduce across the CTA, and return r = 1 / rms(x).
__device__ __forceinline__ float load_row_rrms(const uint4* __restrict__ x, size_t row,
                                               uint4 (&v)[PER], float eps) {
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        v[i] = x[row + threadIdx.x + i * THREADS];             // LDG.E.128: 8 bf16
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v[i]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);         // bf16 -> f32: one PRMT each
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
    }
    __shared__ float warp_ss[THREADS / 32];
    ss = warp_sum(ss);
    if (lane_id() == 0) warp_ss[warp_id()] = ss;
    __syncthreads();
    ss = 0.0f;
#pragma unroll
    for (int k = 0; k < THREADS / 32; ++k) ss += warp_ss[k];
    return rsqrtf(ss * (1.0f / D) + eps);
}

// Sections 3 and 4: one warp quantizes one K or V vector of 128 bf16, four
// values a lane, and 8 warps make a CTA.
#define HEAD_DIM 128
#define WARPS 8

// rcp.approx.ftz.f32 is one MUFU.RCP. An approximate 1 / scale is fine,
// because it only chooses the codes, and the decode uses the stored scale.
__device__ __forceinline__ float rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Four bf16 to four f32. A bf16 is the top half of the f32 of the same
// value, so this is a shift or a mask.
__device__ __forceinline__ float4 bf16x4_to_f32(uint2 b) {
    return make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                       __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
}

// The largest |x| of the vector: each lane's own, then five shuffle rounds.
__device__ __forceinline__ float vector_amax(float4 x) {
    float amax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    return amax;
}

// Two decoded f16 pairs, widened to f32 and multiplied by the vector's
// scale: what attention does when it reads the cache.
__device__ __forceinline__ float4 f16x4_scaled(unsigned h01, unsigned h23, float scale) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    return make_float4(a.x * scale, a.y * scale, c.x * scale, c.y * scale);
}

// ============================================================================
// 1. RMSNorm on bf16, rounded once
// ============================================================================
//
// y_i = x_i * w_i * r with r = 1 / sqrt(mean(x^2) + eps). bf16 keeps f32's
// exponent but only 8 significant bits, a step of 2^-7 between 1 and 2. This
// version unpacks the weights to f32, multiplies in f32 and rounds once, when
// F2FP.BF16.F32.PACK_AB packs two results into a bf16x2 word. The sum of
// squares must be f32 too: at 4096 a bf16 step is 32.

extern "C" __global__ void __launch_bounds__(THREADS)
rmsnorm_bf16_f32w(const uint4* __restrict__ x, const uint4* __restrict__ w,
                  uint4* __restrict__ y, float eps) {
    const size_t row = (size_t)blockIdx.x * (D / 8);       // one CTA per token
    uint4 v[PER];
    const float r = load_row_rrms(x, row, v, eps);
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const uint4 wv = w[threadIdx.x + i * THREADS];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v[i]);
        const __nv_bfloat162* q = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 o;
        __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            const float2 g = __bfloat1622float2(q[j]);     // the weights, unpacked too
            h[j] = __floats2bfloat162_rn(f.x * r * g.x, f.y * r * g.y);   // one rounding
        }
        y[row + threadIdx.x + i * THREADS] = o;            // STG.E.128
    }
}

// sass_range with opcodes (captures/01_f32w_rows.txt) counts 140 rows: 32
// PRMT unpack x and w (a byte permute, no arithmetic), 34 FMUL, and 8
// F2FP.BF16.F32.PACK_AB, the only rounding. The build keeps IEEE math, so
// rsqrtf is MUFU.RSQ with a denormal guard (FSETP.GEU and two FMULs).
// Click the __bfloat1622float2 line in load_row_rrms and the PRMT rows light
// up. The second loop's unpack lights nothing new for x, because ptxas kept
// all 16 values in registers across the BAR.SYNC.
// The run at check (256 tokens, 1,048,576 outputs) stores y in its .h5
// (captures/02_f32w_run.json). Its outcome is "ran", because nothing judges
// the reference.

// ============================================================================
// 2. The same norm rounded twice, the way PyTorch does it
// ============================================================================
//
// Hugging Face's LlamaRMSNorm and vLLM round x * r to bf16 first, then
// multiply by the bf16 weight. On the L4 that multiply is packed bf16 math,
// HFMA2.BF16_V2 with a -0 addend (sm_89 has no bf16 multiply). Two roundings
// instead of one, and fewer instructions, because the weights stay packed.

extern "C" __global__ void __launch_bounds__(THREADS)
rmsnorm_bf16x2(const uint4* __restrict__ x, const uint4* __restrict__ w,
               uint4* __restrict__ y, float eps) {
    const size_t row = (size_t)blockIdx.x * (D / 8);
    uint4 v[PER];
    const float r = load_row_rrms(x, row, v, eps);
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const uint4 wv = w[threadIdx.x + i * THREADS];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v[i]);
        const __nv_bfloat162* q = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 o;
        __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            const __nv_bfloat162 a = __floats2bfloat162_rn(f.x * r, f.y * r);  // round x * r
            h[j] = __hmul2(a, q[j]);                       // then w * it, rounded again
        }
        y[row + threadIdx.x + i * THREADS] = o;
    }
}

// 116 rows against 140 (captures/03_bf16x2_rows.txt): PRMT drops from 32 to
// 16 and FMUL from 34 to 18, and 8 HFMA2.BF16_V2 do the weight multiplies.
// The run with same_as against section 1 says "differ"
// (captures/04_bf16x2_run.json), and h5_diff says how
// (captures/05_bf16x2_diff.json): 263,094 of 1,048,576 outputs (25.09%)
// differ, every one by exactly one bf16 step (65536 f32 ulps), max_rel 2^-7.
// A quarter, because the first rounding moves x * r by a quarter of a step
// on average, and the second flips to the other neighbour that often.
// sass_trace with as: "bf16x2" prints each register as two bf16
// (captures/06_bf16x2_trace.json): element 1's x * r is already the bf16
// 0.58203125, and times the weight 0.84765625 it lands just past a midpoint,
// so y rounds up to 0.494.
// The time is the same. Shape big moves 268 MB, and both take about 990 us,
// 270 GB/s, 90% of the L4's 300 GB/s (captures/07_f32w_big.json,
// 08_bf16x2_big.json). Big reads no y back, so the pair adds a vouch: each
// side's cubin runs again untimed at check, and b's y is held to a's within
// rtol 0.0079 from the named plan rmsnorm_bf16x2@vouch.toml. The pair calls
// PARITY, +0.03% inside a noise band of 0.26% (captures/09_rms_pair.json).
// A norm is memory-bound: issue is about 30 times what it needs, so 24 fewer
// rows buy nothing. Match the reference you are tested against, and if you
// own it, keep f32 until the store.

// ============================================================================
// 3. An FP8 E4M3 KV cache, one scale per vector
// ============================================================================
//
// E4M3 is a byte: sign, 4 exponent bits and 3 mantissa bits, so a step is
// 12.5% of its binade's start, and the largest value is 448. Each vector gets
// the scale amax / 448, so the relative error no longer depends on its size.
// cvt.rn.satfinite.e4m3x2.f32 rounds two f32 to two bytes, and .satfinite
// clamps above 448. cvt.rn.f16x2.e4m3x2 decodes exactly. recon, the decoded
// vector, exists only so that the error can be measured.

__device__ __forceinline__ unsigned short to_e4m3x2(float hi, float lo) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ unsigned from_e4m3x2(unsigned short c) {
    unsigned r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(c));
    return r;
}

extern "C" __global__ void __launch_bounds__(WARPS * 32)
kv_quant_e4m3(const uint2* __restrict__ kv,       // [vectors][128] bf16, 4 a lane
              unsigned* __restrict__ codes,       // [vectors][128] E4M3, 4 a lane
              float* __restrict__ scales,         // [vectors]
              float4* __restrict__ recon,         // [vectors][128] f32, the round trip
              int vectors) {
    const int vec = blockIdx.x * WARPS + warp_id();       // a warp per vector
    if (vec >= vectors) return;
    const size_t at = (size_t)vec * (HEAD_DIM / 4) + lane_id();
    const float4 x = bf16x4_to_f32(kv[at]);
    const float scale = fmaxf(vector_amax(x), 1e-20f) * (1.0f / 448.0f);  // 448: E4M3's largest
    const float inv = rcp_approx(scale);
    const unsigned q = to_e4m3x2(x.y * inv, x.x * inv)    // 4 codes in one word
                     | (unsigned)to_e4m3x2(x.w * inv, x.z * inv) << 16;
    codes[at] = q;
    if (lane_id() == 0) scales[vec] = scale;
    recon[at] = f16x4_scaled(from_e4m3x2(q & 0xffffu), from_e4m3x2(q >> 16), scale);
}

// 64 rows (captures/10_e4m3_rows.txt): 2 F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C
// make a lane's 4 codes, 2 F2FP.F16.E4M3.UNPACK_B and 4 HADD2.F32 decode them, and the amax
// is 9 FMNMX and 5 SHFL.BFLY (fabsf is a free operand modifier).
// With capture: "both" the run's .h5 holds the input kv beside recon
// (captures/11_e4m3_run.json), so h5_diff compares them in one file
// (captures/12_e4m3_err.json): at rtol 2^-4, half a step, 0 of 524,288 fail,
// mean_abs 0.0175, max_abs 0.145. A few tiny inputs below the subnormal
// floor come back as zero (max_rel 1.0).
// h5_accuracy draws the error against the input
// (captures/13_e4m3_accuracy.json). The 16 worst points sit at |x| 2.3 to
// 3.2, because the steps grow with the binade. A constant relative error is
// why one scale per vector is enough.
// The CUDA trace records warp 0's every sub-expression
// (captures/14_e4m3_trace.json), and trace_get {lanes: "0-1"}
// (captures/15_e4m3_amax.txt) shows lane 1 reach the amax 2.5625 only in the
// fifth shuffle round, scale = 2.5625 / 448, and 150.93 rounding down to 144.
// sass_trace as "hex" (captures/16_e4m3_codes.json) shows MERGE_C: the second
// F2FP writes its own pair in the low half and moves the first pair up.

// ============================================================================
// 4. E5M2 instead: the error doubles
// ============================================================================
//
// E5M2 trades a mantissa bit for an exponent bit: a step of 25% of the
// binade's start, and a range up to 57344. The kernel is section 3's with the
// other format's converts and largest value, so any change in error is the
// format's.

__device__ __forceinline__ unsigned short to_e5m2x2(float hi, float lo) {
    unsigned short r;
    asm("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ unsigned from_e5m2x2(unsigned short c) {
    unsigned r;
    asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(r) : "h"(c));
    return r;
}

extern "C" __global__ void __launch_bounds__(WARPS * 32)
kv_quant_e5m2(const uint2* __restrict__ kv, unsigned* __restrict__ codes,
              float* __restrict__ scales, float4* __restrict__ recon, int vectors) {
    const int vec = blockIdx.x * WARPS + warp_id();
    if (vec >= vectors) return;
    const size_t at = (size_t)vec * (HEAD_DIM / 4) + lane_id();
    const float4 x = bf16x4_to_f32(kv[at]);
    const float scale = fmaxf(vector_amax(x), 1e-20f) * (1.0f / 57344.0f);  // E5M2's largest
    const float inv = rcp_approx(scale);
    const unsigned q = to_e5m2x2(x.y * inv, x.x * inv)
                     | (unsigned)to_e5m2x2(x.w * inv, x.z * inv) << 16;
    codes[at] = q;
    if (lane_id() == 0) scales[vec] = scale;
    recon[at] = f16x4_scaled(from_e5m2x2(q & 0xffffu), from_e5m2x2(q >> 16), scale);
}

// The same 64 rows with E5M2 in the convert names (captures/17_e5m2_rows.txt),
// on the same inputs, as kv's digest shows (captures/18_e5m2_run.json).
// The same h5_diff, still asking for half an E4M3 step, now fails 143,244 of
// 524,288 values (captures/19_e5m2_err.json). mean_abs is 0.0349, 1.99 times
// E4M3's, and the worst relative error is 11.1%, half of E5M2's step.
// Range matters when one scale covers a whole tensor, as with gradients.
// With a scale per vector E4M3's range is enough, and its extra mantissa bit
// halves the error, which is why KV caches and weights use E4M3.
// 128 codes and one f32 scale are 132 bytes where bf16 took 256.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Set every weight to 1 (w = { fill = "ones", n = 4096, dtype = "bfloat16" })
//   in both RMSNorm plans. h5_diff should then find every output exact.
// - Build the target for the RTX PRO 6000 and count rmsnorm_bf16x2's opcodes.
//   sm_120a has a real bf16 multiply, so expect HMUL2.BF16_V2 instead of HFMA2.
// - Multiply one value per vector by 50 in kv_quant_e4m3 before the amax. More
//   values fall into the subnormal steps, so expect max_rel 1 more often.
// - Use one constant scale (4.0f / 448) for every vector. The median error
//   should barely move, but small values underflow and large ones clamp.
