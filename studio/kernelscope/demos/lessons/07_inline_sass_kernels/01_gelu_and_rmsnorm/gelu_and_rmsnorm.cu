// LESSON 07-01: Whole kernels in inline SASS, from an elementwise GELU to an RMSNorm row.
// GPU: RTX PRO 6000 (sm_120a). Plans: gelu_cuda.toml, gelu_sass.toml,
// rmsnorm_cuda.toml, rmsnorm_sass.toml.
//
// Each kernel is written twice: in CUDA (A), and as one hand-written block
// after its first few lines (B). You read how CUDA Explorer binds and
// schedules a block of 30 and then 62 rows, then ask of each B: is it right
// (same_as, bit for bit), is it as fast (bench_pair), and where does the
// time go (ktime)?
//
// Sections:
//   1. A GELU in one block: 128-bit load and store, math in scratch.
//   2. An RMSNorm row in one block: loops, a butterfly, a barrier.
//   3. Try it.
//
// Captures are in captures/; run the steps with the target 07-01_gelu_and_rmsnorm.

#include "common/lessons.cuh"

// ============================================================================
// 1. A GELU in one block
// ============================================================================
// y = GELU(x) in its tanh form, four floats a thread. gelu() is A's math and
// B's else clause, written with __fmul_rn, __fmaf_rn and tanh_approx (one
// MUFU.TANH) so that A rounds exactly where B's rows do, and a run can
// compare the two bit for bit.

// GELU of one float in B's order: s = k1 t^2 + k0, u = s t, h = t / 2,
// and g = h tanh(u) + h.
__device__ __forceinline__ float gelu(float t) {
    const float k0 = __int_as_float(0x3f4c422a);   // sqrt(2/pi)
    const float k1 = __int_as_float(0x3d122279);   // sqrt(2/pi) * 0.044715
    const float s = __fmaf_rn(__fmul_rn(t, t), k1, k0);
    const float th = tanh_approx(__fmul_rn(s, t));  // one MUFU.TANH
    const float h = __fmul_rn(t, 0.5f);
    return __fmaf_rn(h, th, h);
}

__device__ __forceinline__ float4 gelu4(float4 t) {
    return make_float4(gelu(t.x), gelu(t.y), gelu(t.z), gelu(t.w));
}

// A, the CUDA kernel.
extern "C" __global__ void __launch_bounds__(256)
gelu_cuda(const float4* __restrict__ x, float4* __restrict__ y, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's float4
    if (i >= n4) return;
    y[i] = gelu4(x[i]);
}

// B starts after the bounds check, because the block trace refuses a block
// with an EXIT. in_64(x) and in_64(y) name the register pairs where nvcc
// already loaded the parameters. out_128(g) is what the block trace probes,
// and the __trace__ line adds g.z and g.w, which a probe cannot hold. The
// math goes column by column so the four chains interleave, because the
// scheduler never reorders rows.
extern "C" __global__ void __launch_bounds__(256)
gelu_sass(const float4* __restrict__ x, float4* __restrict__ y, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's float4
    if (i >= n4) return;
    float4 g;
    __sass__(in_64(x),
             in_64(y),
             in(i),
             out_128(g)) {
        IMAD.WIDE D_px, $i, 0x10, $x                 // &x[i]
        LDG.E.128.CONSTANT Q_t, desc[AUTO][D_px.64]  // t = x[i]
        MOV V_k0, 0x3f4c422a                         // k0
        MOV V_k1, 0x3d122279                         // k1
        FMUL Q_u.x, Q_t.x, Q_t.x                     // t^2
        FMUL Q_u.y, Q_t.y, Q_t.y
        FMUL Q_u.z, Q_t.z, Q_t.z
        FMUL Q_u.w, Q_t.w, Q_t.w
        FFMA Q_u.x, Q_u.x, V_k1, V_k0                // s = k1 t^2 + k0
        FFMA Q_u.y, Q_u.y, V_k1, V_k0
        FFMA Q_u.z, Q_u.z, V_k1, V_k0
        FFMA Q_u.w, Q_u.w, V_k1, V_k0
        FMUL Q_u.x, Q_u.x, Q_t.x                     // u = s t
        FMUL Q_u.y, Q_u.y, Q_t.y
        FMUL Q_u.z, Q_u.z, Q_t.z
        FMUL Q_u.w, Q_u.w, Q_t.w
        MUFU.TANH Q_u.x, Q_u.x                       // tanh(u)
        MUFU.TANH Q_u.y, Q_u.y
        MUFU.TANH Q_u.z, Q_u.z
        MUFU.TANH Q_u.w, Q_u.w
        FMUL Q_t.x, Q_t.x, 0.5                       // h = t / 2
        FMUL Q_t.y, Q_t.y, 0.5
        FMUL Q_t.z, Q_t.z, 0.5
        FMUL Q_t.w, Q_t.w, 0.5
        FFMA $g.x, Q_t.x, Q_u.x, Q_t.x               // g = h tanh(u) + h
        FFMA $g.y, Q_t.y, Q_u.y, Q_t.y
        FFMA $g.z, Q_t.z, Q_u.z, Q_t.z
        FFMA $g.w, Q_t.w, Q_u.w, Q_t.w
        IMAD.WIDE D_py, $i, 0x10, $y                 // &y[i]
        STG.E.128 desc[AUTO][D_py.64], $g            // y[i] = g
    } else {
        g = gelu4(x[i]);                             // A's line: what the block means
        y[i] = g;
    }
    __trace__(g.x, g.y, g.z, g.w);   // a block trace records these; a build drops it
}

// The dry run (inline_sass {dry_run: true}, captures/01_gelu_bind.json)
// binds x to R2-R3, y to R4-R5, i to R0 and g to R8-R11. D_px is an aligned
// pair and Q_t an aligned quad (lesson 05-02). Its `pool_source` reads:
//
//     D_px -> R6 (R6 to R7)                                 entry
//     Q_t -> R12 (R12 to R15), Q_u -> R16 (R16 to R19)      grown
//     V_k0 -> R2, V_k1 -> R3, D_py -> R2                    released@2
//
// Nothing below ptxas's 14 registers is free at row 1, so the count grows to
// 22. x is dead after row 1, so V_k0, V_k1 and D_py reuse R2 and R3, and Q_u
// reuses D_px's registers once the load has read its address. With
// `on_pressure: "strict"` the count may not grow, so the bind refuses with
// scratch_pool_dry: no quad for Q_t at row 2 (captures/02_gelu_strict.json).
// The patch (`spans: true`, 03_gelu_patch.json and 04_gelu_patched_sass.txt)
// is nvidia_mimicry, bytes and schedule "verified", with 31 rows, because
// desc[AUTO] adds an LDCU.64 of the memory descriptor. The load waits on
// that LDCU (B0) and sets scoreboard 1, and each MUFU.TANH sets one that its
// FFMA waits on. sass_deps on row 15, the first FMUL, says "waits sb1 <- [12]
// LDG.E.128.CONSTANT ... (write barrier)" (captures/05_gelu_deps.txt).
// At the "big" shape (128 MB each way), B's run with same_as set to A's run
// says "identical" for x and y (06_gelu_cuda.json, 07_gelu_same_as.json).
// bench_pair times A and B in one dispatch on one board, four alternating
// rounds, outputs held "same": both about 128.7 us, PARITY, -0.1 % in a
// 1.6 % noise band (08_gelu_pair.json). `sol: {bytes: 268435456}` scores
// each run in timing.sol: achieved_gbps, and sol_pct of the catalog's 1.6
// TB/s. sol_pct can pass 100 with an `over` note, because the 128 MB L2
// holds much of y when the kernel ends.
// The block trace (trace {scope: "block"}) finds 256 of 256 values equal,
// g.x from -0.1698 to 5.5149 (09_gelu_block_trace.json). ktime of B and of
// A (10_gelu_ktime.json, 12_gelu_ktime_cuda.json) both spend about 88-90 %
// of a warp's life waiting for the one 16-byte load, and the math fits in
// the last 110 cycles (11_gelu_ktime_report.txt). GELU is memory-bound, so
// SASS can only tie. k0 and k1 are MOVs of their bits because the `spans`
// echo matches rows by text, and a float immediate prints with more digits.

// ============================================================================
// 2. An RMSNorm row in one block
// ============================================================================
// y = x / sqrt(mean(x^2) + eps) * w over rows of 4096 floats, one CTA a row,
// with 1/rms saved in rstd. B needs loops with labels (lesson 05-02), a warp
// butterfly, a shared array, a barrier and an out binder it reads again.
// To match A bit for bit B adds in A's order: one FFMA chain per thread in
// column order, butterflies over offsets 16 to 1 adding the partner on the
// right, then FFMA and MUFU.RSQ as rsqrt_approx compiles.

#define COLS 4096      // floats per row: 1024 float4, four per thread
#define THREADS 256    // one CTA per row, 8 warps

// This thread's sum of squares: one FFMA chain over its float4s, in column order.
__device__ __forceinline__ float row_sumsq(const float4* xr, int tid) {
    float ss = 0.0f;
    for (int c = tid; c < COLS / 4; c += THREADS) {
        const float4 v = xr[c];
        ss = __fmaf_rn(v.x, v.x, ss);
        ss = __fmaf_rn(v.y, v.y, ss);
        ss = __fmaf_rn(v.z, v.z, ss);
        ss = __fmaf_rn(v.w, v.w, ss);
    }
    return ss;
}

// 1 / sqrt(ss / 4096 + eps): one FFMA and one MUFU.RSQ.
__device__ __forceinline__ float inv_rms(float ss) {
    return rsqrt_approx(__fmaf_rn(ss, 1.0f / COLS, 1e-5f));
}

// yr = (xr * inv) * w, with two roundings per element.
__device__ __forceinline__ void scale_row(const float4* xr, const float4* w, float4* yr, float inv,
                                          int tid) {
    for (int c = tid; c < COLS / 4; c += THREADS) {
        const float4 v = xr[c], g = w[c];
        yr[c] = make_float4(__fmul_rn(__fmul_rn(v.x, inv), g.x), __fmul_rn(__fmul_rn(v.y, inv), g.y),
                            __fmul_rn(__fmul_rn(v.z, inv), g.z), __fmul_rn(__fmul_rn(v.w, inv), g.w));
    }
}

// A, the CUDA kernel, written the way you would write it.
extern "C" __global__ void __launch_bounds__(THREADS)
rmsnorm_cuda(const float4* __restrict__ x, const float4* __restrict__ w, float4* __restrict__ y,
             float* __restrict__ rstd) {
    const int tid = threadIdx.x;
    const float4* xr = x + (size_t)blockIdx.x * (COLS / 4);  // this CTA's row
    float4* yr = y + (size_t)blockIdx.x * (COLS / 4);
    const float inv = inv_rms(block_sum(row_sumsq(xr, tid)));
    scale_row(xr, w, yr, inv, tid);
    if (tid == 0) rstd[blockIdx.x] = inv;                   // saved for the backward pass
}

// B binds xr, yr, tid and the shared address sred, and the rstd store after
// the block reads out(inv). A block may branch to its own labels, and may
// hold a BAR.SYNC with one constant id, no predicate and an explicit control
// span. The else clause is A's math with block_sum spelled out on red[].
extern "C" __global__ void __launch_bounds__(THREADS)
rmsnorm_sass(const float4* __restrict__ x, const float4* __restrict__ w, float4* __restrict__ y,
             float* __restrict__ rstd) {
    __shared__ float red[THREADS / 32];                    // one partial sum per warp
    const int tid = threadIdx.x;
    const float4* xr = x + (size_t)blockIdx.x * (COLS / 4);  // this CTA's row
    float4* yr = y + (size_t)blockIdx.x * (COLS / 4);
    const unsigned sred = (unsigned)__cvta_generic_to_shared(red);
    float inv;
    __sass__(in_64(xr),
             in_64(w),
             in_64(yr),
             in(tid),
             in(sred),
             out(inv)) {
        MOV V_c, $tid                                  // c = tid: this thread's float4
        MOV V_ss, RZ                                   // ss = 0
      sumsq:
        IMAD.WIDE D_px, V_c, 0x10, $xr                 // &xr[c]
        LDG.E.128.CONSTANT Q_v, desc[AUTO][D_px.64]    // v = xr[c]
        FFMA V_ss, Q_v.x, Q_v.x, V_ss                  // ss += v.x * v.x
        FFMA V_ss, Q_v.y, Q_v.y, V_ss
        FFMA V_ss, Q_v.z, Q_v.z, V_ss
        FFMA V_ss, Q_v.w, Q_v.w, V_ss
        IADD V_c, V_c, 0x100                           // c += 256
        ISETP.LT.AND VP_more, PT, V_c, 0x400, PT       // c < 1024 ?
        @VP_more BRA sumsq
        SHFL.BFLY PT, V_bfly, V_ss, 0x10, 0x1f         // the warp's sum, 5 steps
        FADD V_ss, V_ss, V_bfly
        SHFL.BFLY PT, V_bfly, V_ss, 0x8, 0x1f
        FADD V_ss, V_ss, V_bfly
        SHFL.BFLY PT, V_bfly, V_ss, 0x4, 0x1f
        FADD V_ss, V_ss, V_bfly
        SHFL.BFLY PT, V_bfly, V_ss, 0x2, 0x1f
        FADD V_ss, V_ss, V_bfly
        SHFL.BFLY PT, V_bfly, V_ss, 0x1, 0x1f
        FADD V_ss, V_ss, V_bfly
        LOP3.LUT V_lane, $tid, 0x1f, RZ, 0xc0, !PT     // lane = tid & 31
        ISETP.NE.AND VP_skip, PT, V_lane, RZ, PT       // lane != 0 ?
        SHF.R.U32.HI V_slot, RZ, 0x5, $tid             // warp = tid >> 5
        LEA V_slot, V_slot, $sred, 0x2                 // &red[warp]
        @!VP_skip STS [V_slot], V_ss                   // lane 0: red[warp] = ss
        {S1 W- R- B-} BAR.SYNC.DEFER_BLOCKING 0x0      // __syncthreads()
        ISETP.GE.U32.AND VP_skip, PT, V_lane, 0x8, PT  // lane >= 8 ?
        LEA V_slot, V_lane, $sred, 0x2                 // &red[lane]
        MOV V_ss, RZ                                   // ss = 0 ...
        @!VP_skip LDS V_ss, [V_slot]                   // ... or red[lane] on lanes 0-7
        SHFL.BFLY PT, V_bfly, V_ss, 0x10, 0x1f         // the row's sum, in every lane
        FADD V_ss, V_ss, V_bfly
        SHFL.BFLY PT, V_bfly, V_ss, 0x8, 0x1f
        FADD V_ss, V_ss, V_bfly
        SHFL.BFLY PT, V_bfly, V_ss, 0x4, 0x1f
        FADD V_ss, V_ss, V_bfly
        SHFL.BFLY PT, V_bfly, V_ss, 0x2, 0x1f
        FADD V_ss, V_ss, V_bfly
        SHFL.BFLY PT, V_bfly, V_ss, 0x1, 0x1f
        FADD V_ss, V_ss, V_bfly
        MOV V_epsilon, 0x3727c5ac                      // eps = 1e-5
        FFMA V_ss, V_ss, 0.000244140625, V_epsilon     // ss / 4096 + eps
        MUFU.RSQ $inv, V_ss                            // inv = 1 / sqrt(...)
        MOV V_c, $tid                                  // c = tid
      norm:
        IMAD.WIDE D_px, V_c, 0x10, $xr                 // v = xr[c]
        LDG.E.128.CONSTANT Q_v, desc[AUTO][D_px.64]
        IMAD.WIDE D_pwy, V_c, 0x10, $w                 // g = w[c]
        LDG.E.128.CONSTANT Q_w, desc[AUTO][D_pwy.64]
        FMUL Q_v.x, Q_v.x, $inv                        // v * inv
        FMUL Q_v.y, Q_v.y, $inv
        FMUL Q_v.z, Q_v.z, $inv
        FMUL Q_v.w, Q_v.w, $inv
        FMUL Q_v.x, Q_v.x, Q_w.x                       // (v * inv) * g
        FMUL Q_v.y, Q_v.y, Q_w.y
        FMUL Q_v.z, Q_v.z, Q_w.z
        FMUL Q_v.w, Q_v.w, Q_w.w
        IMAD.WIDE D_pwy, V_c, 0x10, $yr                // yr[c] = ...
        STG.E.128 desc[AUTO][D_pwy.64], Q_v
        IADD V_c, V_c, 0x100                           // c += 256
        ISETP.LT.AND VP_more, PT, V_c, 0x400, PT
        @VP_more BRA norm
    } else {
        // A's math, with block_sum spelled out on red[] as the block does it
        float ss = warp_sum(row_sumsq(xr, tid));
        if (lane_id() == 0) red[warp_id()] = ss;
        __syncthreads();
        ss = warp_sum(lane_id() < THREADS / 32 ? red[lane_id()] : 0.0f);
        inv = inv_rms(ss);
        scale_row(xr, w, yr, inv, tid);
    }
    if (tid == 0) rstd[blockIdx.x] = inv;                   // saved for the backward pass
}

// The dry run binds xr to R2-R3, w to R10-R11, yr to R4-R5, tid to R6, sred
// to R0 and inv to R7, and the count grows from 14 to 26
// (captures/13_rmsnorm_bind.json). A name used in a loop keeps its register
// for the whole loop, so Q_v and D_px hold R14-R19 across both loops. sred
// dies at row 29, so the eps constant V_epsilon reuses R0 (released@30). inv
// is an out binder the block reads again, which is allowed because the
// MUFU.RSQ writes it first, unpredicated.
// The patch fills 64 of the 64 rows (14_rmsnorm_patch.json,
// 15_rmsnorm_patched_sass.txt). The BAR.SYNC keeps its written span (pinned:
// true), and the loop branches read `@P0 BRA -0x80`, because a label is a
// distance in the cubin. The ISETP before each branch gets S13, as nvcc
// gives its own, and each SHFL.BFLY sets a scoreboard its FADD waits on.
// sass_deps on row 41, the LEA after the barrier, says "waits sb0 <- [38]
// @!P1 STS [R21], R12 (read barrier)": a write-after-read hazard, covered
// by a scoreboard (16_rmsnorm_deps.txt).
// At "big" (8192 rows), same_as says "identical" for x, w, y and rstd, and
// bench_pair gives 133.9 us each, PARITY, +0.1 % in a 1.5 % band (17 to
// 19_rmsnorm_pair.json). Its sol bytes, 268484608, count x once (the second
// loop rereads the row from cache), y, rstd, and w once.
// The block trace finds 192 of 192 equal, inv 1.0121252536773682 on all
// lanes (20_rmsnorm_block_trace.json). The value trace of every
// sub-expression refuses with marker_twin_not_runnable, because the blocks
// build as marker loops that would fault the GPU (21_rmsnorm_parts_trace.json),
// so for a kernel with a block the block trace is the value trace.
// The RMSNorm pair has no recorded Warp Timeline in this lesson, and Try it
// says how to capture one. A patch scoped to one function starts from the
// original build, so the last step patches every block again.

// ============================================================================
// 3. Try it
// ============================================================================
// - Load straight into $g in gelu_sass and do the math in $g and one quad:
//   the dry run reports 18 registers instead of 22.
// - Use tanhf instead of tanh_approx in gelu(): same_as says "differ", and
//   h5_diff of the two out_y (lesson 09-01) shows MUFU.TANH's cost.
// - Add v.z and v.w into a second register in rmsnorm_sass's sum: same_as
//   says "differ" for y and rstd, about 1 ULP, a reordered reduction.
// - Delete `MOV V_ss, RZ`: the bind refuses with scratch_read_before_write,
//   because the loop's first trip would read whatever the register held.
// - Capture rmsnorm_sass and then rmsnorm_cuda with ktime (quick, default
//   loops "last"). Each loop wait keeps its last trip, and for each loop
//   that holds a captured wait the Warp Timeline draws a box per warp that
//   says how long the trips before the last one took. A waits on the same x
//   load as B, so expect SASS to tie here as well.
