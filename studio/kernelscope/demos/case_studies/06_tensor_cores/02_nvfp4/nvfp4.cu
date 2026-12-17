// LESSON 06-02: NVFP4: quantize on the fly, then block-scaled FP4 MMA.
// GPU: RTX PRO 6000 (sm_120a). Plans: nvfp4_quant_sw.toml, nvfp4_quant_hw.toml,
// nvfp4_roundtrip.toml, nvfp4_gemv_ffma.toml, nvfp4_gemv_mma.toml, and the
// named plans nvfp4_quant_sw@edge.toml and nvfp4_quant_hw@edge.toml.
//
// NVFP4 stores 4-bit floats with one 8-bit scale per 16 values. Activations are quantized on the
// fly, in software and then by the hardware convert, and a round trip measures what 4 bits cost.
// Then a decode GEMV multiplies NVFP4 weights by NVFP4 activations, on CUDA cores and then with one
// tensor-core instruction that applies the scales itself.
//
// Sections:
//   1. A software E2M1 encoder
//   2. The hardware convert, held to the software encoder
//   3. What 4 bits cost
//   4. A GEMV on CUDA cores
//   5. One block-scaled MMA
//   6. Try it

#include "common/case_studies.cuh"

#define BLK 16                                  // NVFP4: 16 values share a scale

// The decodes: cvt.rn.f16x2.e2m1x2 makes two f16 from a byte of two E2M1
// codes, cvt.rn.f16x2.e4m3x2 an f16 from a scale byte, both exactly.
__device__ __forceinline__ float2 e2m1x2_value(unsigned byte) {
    float2 f;
    asm("{ .reg .b8 b; .reg .b32 h; .reg .b16 lo, hi; cvt.u8.u32 b, %2;"
        " cvt.rn.f16x2.e2m1x2 h, b; mov.b32 {lo, hi}, h;"
        " cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
        : "=f"(f.x), "=f"(f.y) : "r"(byte));
    return f;
}

__device__ __forceinline__ float e4m3_value(unsigned byte) {
    float f;
    asm("{ .reg .b32 h; .reg .b16 lo, hi; cvt.rn.f16x2.e4m3x2 h, %1;"
        " mov.b32 {lo, hi}, h; cvt.f32.f16 %0, lo; }" : "=f"(f) : "h"((unsigned short)byte));
    return f;
}

// The encodes. cvt.rn.satfinite.e2m1x2.f32 makes one byte from two floats,
// the first operand in the high nibble. cvt.rn.satfinite.e4m3x2.f32 makes the
// block scale (the high byte, from 0.0f, is dropped).
__device__ __forceinline__ unsigned e2m1x2_hw(float lo, float hi) {
    unsigned r;
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; cvt.u32.u8 %0, b; }"
        : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ unsigned e4m3_hw(float s) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(s));
    return r & 0xFFu;
}

// rcp.approx.ftz.f32 is one MUFU.RCP, with no IEEE division subroutine.
__device__ __forceinline__ float rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// One block of the quantizer: load 16 values, find the largest magnitude,
// and choose the E4M3 scale that puts it on 6, the largest E2M1 value.
// Returns the scale's code, and in inv the factor that maps a value to the
// E2M1 grid. An all-zero block gets scale code 0 and codes 0.
__device__ __forceinline__ unsigned load_block(const float4* x, int b, float gs,
                                               float v[BLK], float& inv) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < BLK / 4; ++i) {
        const float4 t = x[(size_t)b * (BLK / 4) + i];
        v[4 * i] = t.x; v[4 * i + 1] = t.y; v[4 * i + 2] = t.z; v[4 * i + 3] = t.w;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
    }
    const unsigned s = e4m3_hw(amax * rcp(6.0f * gs));
    inv = s ? rcp(e4m3_value(s) * gs) : 0.0f;
    return s;
}

// ============================================================================
// 1. A software E2M1 encoder
// ============================================================================
//
// E2M1 is a 4-bit float whose eight magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4
// and 6, with no infinity and no NaN. A code is sign << 3 | index, two to a
// byte. Each 16 values get an E4M3 scale that puts their amax on 6, and a
// per-tensor f32 scale gs moves the tensor into E4M3's range: 4.5 bits a
// value. The rule is round to nearest, ties to the even code, saturating at
// 6. e2m1_sw counts how many midpoints lie below a value, testing > where
// the lower neighbour's index is even and >= where it is odd.

__device__ __forceinline__ unsigned e2m1_sw(float x) {
    const float a = fminf(fabsf(x), 6.0f);              // saturate at 6
    const unsigned c = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f)
                     + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return c | (signbit(x) ? 8u : 0u);                  // bit 3 is the sign
}

// One thread per block of 16: x is f32, q gets 8 bytes of codes (a uint2) and
// sf one scale byte per block.
extern "C" __global__ void __launch_bounds__(256)
nvfp4_quant_sw(const float4* __restrict__ x, uint2* __restrict__ q,
               unsigned char* __restrict__ sf, float gs, int nblk) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    float v[BLK], inv;
    sf[b] = (unsigned char)load_block(x, b, gs, v, inv);
    unsigned w[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < BLK / 2; ++j) {
        const float lo = v[2 * j] * inv, hi = v[2 * j + 1] * inv;
        w[j / 4] |= (e2m1_sw(lo) | (e2m1_sw(hi) << 4)) << (8 * (j % 4));
    }
    q[b] = make_uint2(w[0], w[1]);
}

// sass_range with opcodes (captures/01_sw_rows.txt) counts 470 rows: 64
// FSETP.GT and 48 FSETP.GE, seven compares for each of 16 values, and 192
// IADDs to sum them. The block's loads, amax and scale are a small part.
// Its runs are section 2's reference.
// Both quantizers choose the scale the same way, in load_block, so they
// differ only in how they make the 16 codes.

// ============================================================================
// 2. The hardware convert, held to the software encoder
// ============================================================================
//
// cvt.rn.satfinite.e2m1x2.f32 rounds two floats to nearest E2M1, ties to
// even, and .satfinite clamps to +-6 (ptxas refuses the cvt without it). In
// SASS it is one F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C per pair, against
// fourteen compares and their sums. The kernel is section 1's but for the
// line that makes a byte of codes.

extern "C" __global__ void __launch_bounds__(256)
nvfp4_quant_hw(const float4* __restrict__ x, uint2* __restrict__ q,
               unsigned char* __restrict__ sf, float gs, int nblk) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    float v[BLK], inv;
    sf[b] = (unsigned char)load_block(x, b, gs, v, inv);
    unsigned w[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < BLK / 2; ++j) {
        const float lo = v[2 * j] * inv, hi = v[2 * j + 1] * inv;
        w[j / 4] |= e2m1x2_hw(lo, hi) << (8 * (j % 4));          // one F2FP per pair
    }
    q[b] = make_uint2(w[0], w[1]);
}

// 84 rows against 470, with 8 F2FP.SATFINITE.E2M1 (captures/02_hw_rows.txt).
// same_as says "identical" on q and sf three ways: at check, 65,536 blocks
// of N(0, 1) (captures/03_sw_run.json, 04_hw_same_as.json); on the edge
// plan's 80 chosen values (captures/05_sw_edge.json, 06_hw_edge.json); and
// at big, 4M blocks (captures/08_sw_big.json, 09_hw_big.json). The edge plan
// exists because random floats almost never land on a midpoint. In it every
// tie goes to the even code, and block 3's NaN and infinity get the scale
// byte 126 (448, the largest E4M3).
// sass_trace as hex on lane 3 (captures/07_hw_nan_trace.json) shows why the
// encoders agree on NaN: the FMUL by inv turns both 0x7fc00000 and -NaN
// into the canonical 0x7fffffff, sign dropped, and the convert makes it +6.
// The pair times both at 195.1 us and calls PARITY, -0.1% inside a noise band
// of 1.1% (captures/10_quant_pair.json). sol puts both at DRAM speed, so a
// 5.6 times longer instruction stream is free here.

// ============================================================================
// 3. What 4 bits cost
// ============================================================================
//
// nvfp4_roundtrip quantizes each block as nvfp4_quant_hw does, decodes the
// codes again and writes f32. A run with `capture: "both"` holds x and y in
// one .h5, so h5_diff, h5_stats and h5_accuracy compare them with no second
// kernel.

extern "C" __global__ void __launch_bounds__(256)
nvfp4_roundtrip(const float4* __restrict__ x, float4* __restrict__ y, float gs, int nblk) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    float v[BLK], inv;
    const float back = e4m3_value(load_block(x, b, gs, v, inv)) * gs;   // scale * gs
#pragma unroll
    for (int i = 0; i < BLK; ++i)
        v[i] = e2m1x2_value(e2m1x2_hw(v[i] * inv, 0.0f)).x * back;
#pragma unroll
    for (int i = 0; i < BLK / 4; ++i)
        y[(size_t)b * (BLK / 4) + i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}

// The run reads the quantizers' x (captures/11_rt_run.json). h5_diff of x
// against y (captures/12_rt_diff.json) gives a mean |error| of 0.071 and a
// largest of 0.619, and not one value comes back exactly. h5_stats of y
// (captures/13_rt_zeros.json) counts 71,298 zeros, 6.8% of the inputs.
// h5_accuracy plots the error against x (captures/14_rt_accuracy.json): the
// worst points have |x| between 2.49 and 3.23, because between 4 and 6 E2M1
// has its widest gap, so values just below a block's largest move most.
// The worst, x = 3.13, comes back as 3.75.

// ============================================================================
// 4. A GEMV on CUDA cores
// ============================================================================
//
// Decode with 8 requests in flight is Y[8][N] = X[8][K] W[N][K]^T, and the
// job is to stream W at DRAM speed. The plans fill W and X with nvfp4_randn
// codes and sW and sX with their scales, and gs is gs(W) * gs(X). Each lane
// makes rows g and g + 8 for tokens 2t and 2t + 1, the map section 5's MMA
// uses, but computes them from memory in plain row-major order, one 16-value
// block at a time. It never touches a fragment, so it cannot share a layout
// mistake with section 5.

__device__ __forceinline__ float dot16(uint2 a, uint2 b) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 x = e2m1x2_value(((i < 4 ? a.x : a.y) >> (8 * (i % 4))) & 0xFF);
        const float2 y = e2m1x2_value(((i < 4 ? b.x : b.y) >> (8 * (i % 4))) & 0xFF);
        s = fmaf(x.x, y.x, fmaf(x.y, y.y, s));
    }
    return s;
}

extern "C" __global__ void __launch_bounds__(128)
nvfp4_gemv_ffma(const unsigned* __restrict__ W, const unsigned* __restrict__ sW,
                const unsigned* __restrict__ X, const unsigned* __restrict__ sX,
                float* __restrict__ Y, float gs, int N, int K) {
    const int g = lane_id() / 4, t = lane_id() % 4;
    const int r0 = (blockIdx.x * 4 + warp_id()) * 16;              // this warp's 16 rows
    const int K8 = K / 8, K64 = K / 64;                             // words per row
    const uint2* row[2] = {(const uint2*)(W + (size_t)(r0 + g) * K8),
                           (const uint2*)(W + (size_t)(r0 + g + 8) * K8)};
    const uint2* tok[2] = {(const uint2*)(X + 2 * t * K8), (const uint2*)(X + (2 * t + 1) * K8)};
    const unsigned char* sr[2] = {(const unsigned char*)(sW + (size_t)(r0 + g) * K64),
                                  (const unsigned char*)(sW + (size_t)(r0 + g + 8) * K64)};
    const unsigned char* sn[2] = {(const unsigned char*)(sX + 2 * t * K64),
                                  (const unsigned char*)(sX + (2 * t + 1) * K64)};
    float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    for (int kb = 0; kb < K / 16; ++kb)                             // one 16-value block
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j)
                acc[i][j] = fmaf(dot16(row[i][kb], tok[j][kb]),
                                 e4m3_value(sr[i][kb]) * e4m3_value(sn[j][kb]), acc[i][j]);
    Y[(2 * t) * N + r0 + g] = acc[0][0] * gs;      Y[(2 * t + 1) * N + r0 + g] = acc[0][1] * gs;
    Y[(2 * t) * N + r0 + g + 8] = acc[1][0] * gs;  Y[(2 * t + 1) * N + r0 + g + 8] = acc[1][1] * gs;
}

// One 16-value block of the loop (captures/15_gemv_ffma_rows.txt) takes 32
// F2FP.F16.E2M1.UNPACK_B and 64 HADD2.F32 to decode, 68 FFMA, and 54 shifts
// and masks to pick the bytes apart. The loads are the small part.
// The run at check (captures/16_gemv_ffma_run.json) leaves the digest of Y
// for section 5 to match.
// At big (N = 32768, K = 16384, 288 MB of W and scales, past the 128 MB L2)
// it takes about 646 us, 469 GB/s, 30.5% of the measured DRAM roof of 1541
// GB/s (captures/19_gemv_ffma_big.json). Two thirds of its time goes to
// something other than streaming W.

// ============================================================================
// 5. One block-scaled MMA
// ============================================================================
//
// mma.sync kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 computes
// D = (A * SFA)(B * SFB) + C for one warp, with 4 E4M3 scales per 64 k, which
// is NVFP4's blocks. One OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X does 8192
// multiply-adds and applies 128 scales. Lane l = 4g + t holds:
//
//   a0  row g,     k 8t .. 8t+7        a1  row g+8, the same k
//   a2  row g,     k 32+8t .. 32+8t+7  a3  row g+8, the same k
//   b0  column g,  k 8t .. 8t+7        b1  column g, k 32+8t .. 32+8t+7
//   d0, d1  row g, columns 2t, 2t+1    d2, d3  row g+8, the same columns
//
// Each register is one 32-bit load. For the scales, lane 4g supplies row g's
// four bytes and lane 4g + 1 row g + 8's, and lane 4n supplies column n's.

__device__ __forceinline__ void mma_nvfp4(float& d0, float& d1, float& d2, float& d3,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1,
        unsigned sfa, unsigned sfb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64"
                 ".row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9},"
                 " {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

extern "C" __global__ void __launch_bounds__(128)
nvfp4_gemv_mma(const unsigned* __restrict__ W, const unsigned* __restrict__ sW,
               const unsigned* __restrict__ X, const unsigned* __restrict__ sX,
               float* __restrict__ Y, float gs, int N, int K) {
    const int g = lane_id() / 4, t = lane_id() % 4;
    const int r0 = (blockIdx.x * 4 + warp_id()) * 16;
    const int K8 = K / 8, K64 = K / 64;
    const unsigned* wa = W + (size_t)(r0 + g) * K8;                 // row g
    const unsigned* wb = wa + (size_t)8 * K8;                       // row g + 8
    const unsigned* sa = sW + (size_t)(r0 + g + 8 * (t & 1)) * K64; // lane 4g: row g, 4g + 1: row g + 8
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll 4
    for (int kk = 0; kk < K64; ++kk) {                              // 64 k per MMA
        const int w = kk * 8 + t;                                   // k = 64 kk + 8t .. + 7
        mma_nvfp4(d0, d1, d2, d3, wa[w], wb[w], wa[w + 4], wb[w + 4],
                  X[g * K8 + w], X[g * K8 + w + 4], sa[kk], sX[g * K64 + kk]);
    }
    Y[(2 * t) * N + r0 + g] = d0 * gs;         Y[(2 * t + 1) * N + r0 + g] = d1 * gs;
    Y[(2 * t) * N + r0 + g + 8] = d2 * gs;     Y[(2 * t + 1) * N + r0 + g + 8] = d3 * gs;
}

// The SASS (captures/17_gemv_mma_rows.txt) has 5 OMMA.SF.16864 (unrolled 4
// times plus a remainder) and 40 LDG.E.CONSTANT, eight per OMMA, and no
// decode or FFMA at all.
// same_as against section 4 says "identical" over all of Y at check
// (captures/18_gemv_mma_same_as.json) and at big (captures/20_gemv_mma_big.json).
// That proves the layout tables, and it is no luck: every block's
// contribution is exact in f32, and one wrong lane would move values by whole
// scale steps.
// The pair calls the MMA kernel FASTER by 29.9%, 447 against 638 us, noise
// 0.3% (captures/21_gemv_pair.json), but it still reads W at 681 GB/s, 44% of
// the roof (captures/20_gemv_mma_big.json). Its Timeline (captures/22_gemv_mma_ktime.json) shows OMMAs waiting
// about 3,000 cycles for their eight loads, while the CUDA-core kernel's
// (captures/23_gemv_ffma_ktime.json) is busy issuing while its loads arrive.
// Each warp's 32-bit load gathers 16 bytes from each of 8 rows, 8 KB apart. Real FP4 GEMMs
// take W pre-shuffled into fragment order, made once, offline.

// ============================================================================
// 6. Try it
// ============================================================================
//
// - Remove `* inv` from nvfp4_quant_hw's lo and hi and rerun the edge plan with
//   same_as. It says "differ": block 3's -NaN now becomes 0x7 instead of 0xF.
// - Change `8 * (t & 1)` to `8 * (t >> 1)` in nvfp4_gemv_mma. same_as says "differ",
//   and h5_diff shows rows 8 to 15 of every 16-row tile wrong.
// - Change `#pragma unroll 4` in nvfp4_gemv_mma to 16. Expect no speed-up, because
//   the limit is the shape of the requests, not their number.
// - Use IEEE division in load_block instead of rcp(). sass_range shows the kernel
//   grow, and the big time should not move, because the bytes set it.
