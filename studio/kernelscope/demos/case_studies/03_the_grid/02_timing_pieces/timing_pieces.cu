// LESSON 03-02: Timing one stage and one barrier inside a kernel.
// GPU: L4 (sm_89). Plans: swiglu_gemv.toml, swiglu_gemv_early.toml,
// bn_per_channel.toml, bn_grid_sync.toml.
//
// A profiler gives one number for a kernel. This lesson cuts two kernels
// open and times a piece of each from the inside. `__mark__("name");` names
// the start of a stage, the Warp Timeline (ktime) stamps every warp when it
// reaches each mark, and SQL over the capture (ktime_query) adds the stamps
// up into each stage's cycles. The first kernel is a fused int8 GEMV, one
// decode step of an LLM's MLP, and the lesson there is how to read a stage's
// share: a stage made shorter can leave the kernel's time unchanged. The
// second is BatchNorm in one launch with a grid-wide barrier, and the mark
// pair around grid.sync() says what the barrier costs each warp.
//
// Sections:
//   1. Stages of a fused GEMV. Where each mark landed in the SASS, and the
//      stages timed two ways: the default capture and the probe capture.
//   2. A stage made shorter that buys nothing. The scale loads moved to the
//      top: the epilogue shrinks, and the kernel takes the same time.
//   3. BatchNorm without a grid barrier. One CTA per channel, the baseline
//      the barrier version must match and beat.
//   4. BatchNorm with grid.sync(). A cooperative launch, the barrier in
//      SASS, its cost per warp, and the two launches the driver refuses.
//   5. Try it.
//
// The helpers stay in this file rather than in common/case_studies.cuh,
// because the probe capture rebuilds this file alone and does not see the
// project's include path. Every number below is in captures/ beside this
// file, recorded on an L4, and captures/index.json lists each call. To run
// the steps yourself, open the project "CUDA performance case studies" and
// pick the target 03-02_timing_pieces, or run `python3 ../lessons/install.py
// --root . --mcp URL --only 03-02 --check` from the case studies directory.

#include <cooperative_groups.h>
namespace cg = cooperative_groups;

#define KDIM 4096       // the GEMV's hidden size: one token's activations
#define WARPS 8         // one output row per warp, 8 rows per block
#define C 64            // BatchNorm channels: NHWC, so a pixel's 64 channels are 256 contiguous bytes
#define NT 256          // BatchNorm threads per CTA
#define GROUPS (NT / C) // 4 pixel groups per CTA in bn_grid_sync

// 4 int8 weights packed in a 32-bit word, times 4 activations
__device__ __forceinline__ float dot4(unsigned w, float4 a) {
    float s = (float)(signed char)(w) * a.x;
    s = fmaf((float)(signed char)(w >> 8), a.y, s);
    s = fmaf((float)(signed char)(w >> 16), a.z, s);
    return fmaf((float)(signed char)(w >> 24), a.w, s);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

// ============================================================================
// 1. Stages of a fused GEMV
// ============================================================================
//
// An LLM serving one user makes one token at a time. Each token reads every
// weight once and uses it for one multiply-add, a matrix-vector product
// (GEMV) bound by how fast the weights stream in. Storing them as int8 with a
// scale per row halves the bytes against f16, and fusing the dequantize, the
// gate and up projections of a SwiGLU MLP, the SiLU and the product into one
// kernel keeps the 11008-wide intermediates out of memory. The price of
// fusion is that a profiler sees one kernel and gives one number.
//
// swiglu_gemv gives each warp one output row. The block first stages the
// token x in shared memory (stage_x), then each warp streams its two weight
// rows, 512 bytes a warp per load, and adds up 4096 products for each (dot),
// adds the 32 lanes' partial sums with shuffles (reduce), and lane 0 applies
// the two row scales, the SiLU and the product (epilogue).
//
// `__mark__("name");` is a statement on its own line, at the top of a braced
// block, before the statement it times. It compiles to nothing (every
// __mark__ becomes ((void)0) before nvcc sees the file). ktime resolves each
// mark to the first SASS row of the statement after it and stamps every warp
// with the SM's cycle counter when it reaches that row. Consecutive marks
// bound a stage, and the warp's entry and exit stamps close the first and
// the last.

extern "C" __global__ void __launch_bounds__(WARPS * 32)
swiglu_gemv(const float4* __restrict__ x, const uint4* __restrict__ wg,
            const uint4* __restrict__ wu, const float* __restrict__ sg,
            const float* __restrict__ su, float* __restrict__ h) {
    __shared__ float4 xs[KDIM / 4];
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WARPS + (threadIdx.x >> 5);   // this warp's row
    {
        __mark__("stage_x");
        for (int i = 0; i < KDIM / 4 / (WARPS * 32); ++i) {
            xs[i * WARPS * 32 + threadIdx.x] = x[i * WARPS * 32 + threadIdx.x];
        }
        __syncthreads();
    }
    float g = 0.0f;
    float u = 0.0f;
    {
        __mark__("dot");
        for (int it = 0; it < KDIM / 16 / 32; ++it) {
            const int k = it * 32 + lane;       // coalesced: 512 B per warp
            const uint4 a = wg[(size_t)n * (KDIM / 16) + k];   // 16 int8 weights
            const uint4 b = wu[(size_t)n * (KDIM / 16) + k];
            g += dot4(a.x, xs[4 * k]) + dot4(a.y, xs[4 * k + 1])
               + dot4(a.z, xs[4 * k + 2]) + dot4(a.w, xs[4 * k + 3]);
            u += dot4(b.x, xs[4 * k]) + dot4(b.y, xs[4 * k + 1])
               + dot4(b.z, xs[4 * k + 2]) + dot4(b.w, xs[4 * k + 3]);
        }
    }
    {
        __mark__("reduce");
        g = warp_sum(g);
        u = warp_sum(u);
    }
    {
        __mark__("epilogue");
        if (lane == 0) {
            const float gs = g * sg[n];         // dequantize: one scale per row
            const float us = u * su[n];
            h[n] = gs / (1.0f + expf(-gs)) * us;   // SiLU(gate) * up
        }
    }
}

// Is it right?
//
// At the check shape (16 rows), the plan's [expected] holds the outputs
// computed in float64 on the host from the same inputs, and the run passes
// (captures/01_gemv_check.json).
//
// Where the marks landed
//
// A mark is a point on one SASS row, and ptxas schedules the rows of
// neighbouring statements together, so read ktime_marks before you trust an
// interval (captures/02_gemv_marks.json). stage_x is not placed: the statement
// after it is the `for`, which ptxas unrolled into the copy's loads and stores,
// so no row belongs to the `for` line itself. dot sits on row 10,
// `IMAD.MOV.U32 R38, RZ, RZ, 0x20`, which only puts a constant (32) in a
// register for the dot loop, and ptxas hoisted it above the token's loads,
// its stores to shared memory and the barrier. So "dot" starts before the
// staging, and its interval holds the staging too. reduce lands exactly
// where the stage starts, on the first SHFL.BFLY at 0x9c0, because a mark
// before an inlined call goes on the callee's first row. epilogue is on the
// very next row, 0x9d0, the `lane == 0` test that ptxas slipped in between
// the shuffles, so the reduce interval measures one row, not the reduce.
//
// Two captures, two kernels
//
// The default capture (capture_mode "detailed") edits the SASS of the real
// kernel: a clock read at each mark's row into a register that is free
// there, and one store at the exit. It needs free registers, and this
// kernel has none to spare, so the step passes register_mode
// "lower-occupancy", which lets the capture add registers at the cost of
// fewer warps per SM. The probe capture (capture_mode "probe") rebuilds the
// source with each __mark__ as a real stamp store, so every mark is timed
// wherever ptxas puts it, but it times a different kernel. By default it
// records warp 0 of each CTA, and probe {ctas: 1376, warps_per_cta: 8,
// events: 8} asks for all 11008 warps with room for 8 events each.
//
// The stages come out of SQL over each capture. mark_ticks holds every
// warp's arrival at every mark, in cycles from its entry, so adding the
// entry (0) and the exit (the warp's life) and taking the step from each
// arrival to the next gives each stage's cycles, per warp:
//
//     WITH t AS (SELECT warp, name, at FROM mark_ticks ...
//                UNION ALL SELECT warp, '(entry)', 0 FROM warps
//                UNION ALL SELECT warp, '(exit)', cy FROM warps),
//          s AS (SELECT ..., lead(at) OVER (PARTITION BY warp ORDER BY at)
//                AS nxt FROM t)
//     SELECT name, median(nxt - at), 100.0 * sum(nxt - at) / sum of lives
//
// The default capture recorded all 11008 warps at decode, with an overhead
// of x1.00 and a median warp life of about 117,400 cycles
// (captures/03_gemv_detailed.json). Its stages, in median cycles rounded
// to three digits (captures/04_gemv_detailed_stages.txt):
//
//     from      median cycles   share of all warps' lives
//     (entry)              63        0.4%
//     dot             111,000       94.8%   (the staging is in here too)
//     reduce                2        0.0%   (one row, see above)
//     epilogue          5,210        4.7%
//
// The probe capture times all four marks, at an overhead of x1.01 on the
// whole kernel (captures/05_gemv_probe.json), and its stages
// (captures/06_gemv_probe_stages.txt) are:
//
//     from      median cycles   share of all warps' lives
//     (entry)             843        0.8%
//     stage_x           9,860        6.8%
//     dot             125,000       85.9%
//     reduce            1,430        1.6%
//     epilogue          6,960        4.9%
//
// The two agree where both measure the same thing: the epilogue is 4.7%
// against 4.9%, and dot plus the staging is 94.8% against 92.7%. The probe
// build is a different kernel, so use its numbers for shares and order, and
// the default capture where its marks land where you need them.
//
// What the kernel costs as a whole
//
// At decode the kernel takes about 360 us, and `sol: {bytes: 90177536}`, the
// two 11008 x 4096 int8 weight matrices, makes that 250 GB/s, 83% of the L4's
// 300 GB/s DRAM roof (captures/07_gemv_decode.json). The token, the scales and
// the outputs add less than 0.2% to the bytes. That is a good streaming kernel,
// and the dot stage is where the weights stream.

// ============================================================================
// 2. A stage made shorter that buys nothing
// ============================================================================
//
// In swiglu_gemv, lane 0 loads its row's two scales, sg[n] and su[n], only
// inside `if (lane == 0)`, after the reduce. The compiler may not move a
// load above the branch that guards it, so those loads issue last, behind
// the shuffles, and in a kernel that keeps DRAM busy a load waits in a long
// queue. swiglu_gemv_early is the obvious fix: every lane loads the scales
// first, before the staging, and the epilogue only multiplies. The outputs
// do not change, because the same two products are computed in the same
// order. The question is what the fix is worth.

extern "C" __global__ void __launch_bounds__(WARPS * 32)
swiglu_gemv_early(const float4* __restrict__ x, const uint4* __restrict__ wg,
                  const uint4* __restrict__ wu, const float* __restrict__ sg,
                  const float* __restrict__ su, float* __restrict__ h) {
    __shared__ float4 xs[KDIM / 4];
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WARPS + (threadIdx.x >> 5);   // this warp's row
    const float gscale = sg[n];                 // the row's scales, loaded first
    const float uscale = su[n];
    {
        __mark__("stage_x");
        for (int i = 0; i < KDIM / 4 / (WARPS * 32); ++i) {
            xs[i * WARPS * 32 + threadIdx.x] = x[i * WARPS * 32 + threadIdx.x];
        }
        __syncthreads();
    }
    float g = 0.0f;
    float u = 0.0f;
    {
        __mark__("dot");
        for (int it = 0; it < KDIM / 16 / 32; ++it) {
            const int k = it * 32 + lane;
            const uint4 a = wg[(size_t)n * (KDIM / 16) + k];
            const uint4 b = wu[(size_t)n * (KDIM / 16) + k];
            g += dot4(a.x, xs[4 * k]) + dot4(a.y, xs[4 * k + 1])
               + dot4(a.z, xs[4 * k + 2]) + dot4(a.w, xs[4 * k + 3]);
            u += dot4(b.x, xs[4 * k]) + dot4(b.y, xs[4 * k + 1])
               + dot4(b.z, xs[4 * k + 2]) + dot4(b.w, xs[4 * k + 3]);
        }
    }
    {
        __mark__("reduce");
        g = warp_sum(g);
        u = warp_sum(u);
    }
    {
        __mark__("epilogue");
        if (lane == 0) {
            const float gs = g * gscale;
            const float us = u * uscale;
            h[n] = gs / (1.0f + expf(-gs)) * us;
        }
    }
}

// The same answer, and the same time
//
// At decode, run {function: "swiglu_gemv_early", same_as: <the run of section
// 1>} says the outputs are "identical", and the kernel takes about 361 us
// against about 360 (captures/08_early_decode.json). Two runs can land on two
// L4 boards whose speeds differ by more than the effect, so `bench_pair {a:
// {function: "swiglu_gemv", shape: "decode"}, b: {function:
// "swiglu_gemv_early", shape: "decode"}, outputs: "same"}` times both in one
// dispatch on one board and holds the early kernel's h to the original's. It
// times them at about 361.5 and 361.2 us and calls it PARITY, a delta of +0.05%
// inside a noise band of 0.08% (captures/09_early_pair.json), so the pair could
// not tell them apart, and the outputs pass, every one of the 11,008 values of
// h read back. Moving the scale loads changed the time less than a pair sees.
//
// The stages tell a different story. The probe capture of the new kernel
// (captures/10_early_probe.json, 11_early_probe_stages.txt) gives:
//
//     from      median cycles   share of all warps' lives
//     (entry)           1,360        1.2%   (the scale loads issue here now)
//     stage_x          10,500        7.5%
//     dot             127,000       88.4%
//     reduce            1,960        2.0%
//     epilogue            791        0.9%
//
// The epilogue fell from about 6,960 cycles to about 790, from 4.9% of a warp's
// life to 0.9%, as the fix intended. And the kernel did not get faster, because
// the dot stage grew from 85.9% to 88.4% and took the time back, which is the
// same story the pair's PARITY tells from outside the kernel.
//
// Why a shorter stage buys nothing here
//
// The kernel streams 90 MB at 250 GB/s, and DRAM serves the requests of all
// resident warps at its own rate. While one warp waits for its scales,
// DRAM is busy with the other warps' weights, so that wait costs the kernel
// nothing. Finish that warp sooner, and the next CTA starts sooner, and its
// loads join the same queue: the warps wait longer in dot instead. Per-warp
// shares show where each warp waits. They are not a bill for the kernel. In
// a bandwidth-bound kernel a stage costs time only if it changes the bytes,
// or leaves DRAM idle. What is worth changing here is the bytes: fewer bytes
// per token (int4 weights), or more tokens per byte (a batch of users).

// ============================================================================
// 3. BatchNorm without a grid barrier
// ============================================================================
//
// BatchNorm2d in training normalizes each channel by the mean and variance of
// that channel over every pixel of every image in the batch, then computes
// y = (x - mean) / sqrt(var + eps) * gamma + beta. LayerNorm over a huge row,
// softmax over a long vector and "normalize by the global max" have the
// same shape: a reduction over the whole tensor, then an elementwise pass
// that needs its result. No CTA can start the second pass until the
// statistics are complete.
//
// Without a barrier between CTAs, the statistics of a channel have to come
// from one CTA, so bn_per_channel gives each CTA a whole channel (grid 64).
// It sums the channel, reduces the sum across the CTA with block_sum, sums
// the squares around the mean in a second pass, and normalizes in a third.
// It is correct and simple, and section 4 holds the grid-barrier kernel to
// its outputs.

// the CTA's total of v, returned to every thread
__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();                                    // red is free again
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
    __syncthreads();
    float t = 0.f;
    for (int w = 0; w < NT / 32; ++w) t += red[w];
    return t;
}

extern "C" __global__ void __launch_bounds__(NT)
bn_per_channel(const float* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
               float* __restrict__ y, int P, float eps) {
    __shared__ float redf[NT / 32];
    for (int ch = blockIdx.x; ch < C; ch += gridDim.x) {     // one CTA per channel
        float s = 0.f;
        for (int p = threadIdx.x; p < P; p += NT) s += x[(size_t)p * C + ch];
        const float mean = __fdividef(block_sum(s, redf), P);
        float q = 0.f;                                  // two passes: the variance around the mean
        for (int p = threadIdx.x; p < P; p += NT) {
            const float d = x[(size_t)p * C + ch] - mean;
            q = fmaf(d, d, q);
        }
        const float k = rsqrtf(__fdividef(block_sum(q, redf), P) + eps) * gamma[ch];
        const float b0 = beta[ch] - mean * k;
        for (int p = threadIdx.x; p < P; p += NT) y[(size_t)p * C + ch] = fmaf(x[(size_t)p * C + ch], k, b0);
    }
}

// sass_range by opcode (captures/12_bnc_opcodes.txt) shows only CTA-level
// synchronization: 10 SHFL.BFLY (the two block_sum calls' warp shuffles) and 4
// BAR.SYNC.DEFER_BLOCKING, with 71 LDG.E.CONSTANT read-only loads from the
// unrolled passes over x. The plans read back the first 131,072 outputs at
// every shape, so the h5_diff steps in section 4 have something to compare even
// at the big shape. The kernel takes about 22.5 us at the check shape (0.5 MB)
// and about 919 us at the big shape (25.7 MB, a ResNet stage-1 activation)
// (captures/13_bnc_check.json, 14_bnc_big.json).
//
// It is slow for three reasons. A warp reads one channel, 4 bytes out of
// every 256-byte pixel, so its 32 loads touch 32 different 32-byte sectors
// for 128 useful bytes, and only the L2, shared by 64 CTAs that read
// neighbouring channels at about the same time, saves it from fetching
// every sector 8 times from DRAM. It reads x three times (the mean, the
// variance, the normalize). And it can never use more than 64 CTAs, one per
// channel, however big the batch.

// ============================================================================
// 4. BatchNorm with grid.sync(), and what the barrier costs
// ============================================================================
//
// The other way is a barrier across the whole grid. An ordinary launch makes
// no promise that all its CTAs run at the same time: a CTA may start only
// after others have finished, and a barrier that waits for CTAs that cannot
// start yet never completes. A cooperative launch (cudaLaunchCooperativeKernel,
// the plan's `cooperative = true`) promises that every CTA is resident at
// once. The driver refuses a grid that does not fit the GPU at once, and it
// gives the kernel a small grid workspace in global memory that holds the
// barrier's counter. cg::this_grid().sync() is then a barrier for the grid.
//
// bn_grid_sync launches one CTA per SM (grid "num_sms", 58 on the L4). In
// phase 1 each thread owns a channel (threadIdx.x % 64) and a pixel group
// (threadIdx.x / 64), and sums its pixels. The CTA adds its 4 groups and
// writes one partial (sum, sum of squares) per channel to part[]. After
// grid.sync(), the first 64 threads of every CTA add the 58 partials of
// their channel, so every CTA computes the same mean and variance, and every
// CTA normalizes the pixels it summed, which are likely still in L2.
//
// The variance is E[d^2] - E[d]^2 with d = x - K, where K is pixel 0's value
// of the channel. Without the shift, this one-pass formula subtracts two
// large, nearly equal numbers when the mean is large next to the spread, and
// a float keeps only 24 bits of each. The marks grid_sync and phase2 bracket
// the barrier, so ktime can time it per warp.

extern "C" __global__ void __launch_bounds__(NT)
bn_grid_sync(const float* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
             float* __restrict__ y, float2* __restrict__ part, int P, float eps) {
    __shared__ float2 red[NT];
    __shared__ float2 stat[C];                          // (mean, 1 / std) per channel
    const int c = threadIdx.x % C, g0 = blockIdx.x * GROUPS + threadIdx.x / C, G = gridDim.x * GROUPS;
    const float K = x[c];                               // a shift: pixel 0's value of this channel
    float s = 0.f, ss = 0.f;                            // phase 1: this CTA's pixels, per channel
    for (int p = g0; p < P; p += G) {
        const float d = x[(size_t)p * C + c] - K;
        s += d;
        ss = fmaf(d, d, ss);
    }
    red[threadIdx.x] = make_float2(s, ss);
    __syncthreads();
    if (threadIdx.x < C) {                              // the CTA's partial: 4 groups added
        float2 t = red[c];
        for (int k = 1; k < GROUPS; ++k) { t.x += red[c + k * C].x; t.y += red[c + k * C].y; }
        part[blockIdx.x * C + c] = t;
    }
    {
        __mark__("grid_sync");
        cg::this_grid().sync();                         // every CTA's partial is in part[]
    }
    {
        __mark__("phase2");
        if (threadIdx.x < C) {                          // phase 2: every CTA adds all partials up
            float S = 0.f, SS = 0.f;
            for (int b = 0; b < gridDim.x; ++b) {
                const float2 q = part[b * C + c];
                S += q.x;
                SS += q.y;
            }
            const float md = __fdividef(S, P), var = fmaxf(__fdividef(SS, P) - md * md, 0.f);
            stat[c] = make_float2(K + md, rsqrtf(var + eps));
        }
    }
    __syncthreads();
    const float k = stat[c].y * gamma[c], b0 = beta[c] - stat[c].x * k;
    for (int p = g0; p < P; p += G) y[(size_t)p * C + c] = fmaf(x[(size_t)p * C + c], k, b0);
    __syncthreads();                                    // whole warps reach the EXIT, which ktime needs
}

// The barrier in SASS
//
// sass_range by opcode (captures/15_bns_opcodes.txt) finds the barrier's
// parts: 1 ATOM.E.ADD.STRONG.GPU, 1 LD.E.STRONG.GPU, 1 MEMBAR.ALL.GPU, 1
// ERRBAR, 1 CCTL.IVALL, 1 YIELD and 1 BPT.TRAP. Click
// `cg::this_grid().sync()` in the Source pane to light them, or read them
// with sass_provenance. In order, they are:
//
//   - A check that the grid workspace pointer is not null, and a BPT.TRAP
//     for a launch that has none, that is, one that is not cooperative.
//   - BAR.SYNC: the CTA's own warps arrive.
//   - MEMBAR.ALL.GPU and ERRBAR: this CTA's writes, its part[] partials,
//     become visible to the whole GPU before it says it has arrived.
//   - ATOM.E.ADD.STRONG.GPU: one thread adds the CTA's arrival to the grid
//     counter in L2, and a SHFL.IDX passes the old value it returns.
//   - A loop of LD.E.STRONG.GPU, YIELD and CCTL.IVALL: that thread polls
//     the counter until the last CTA's add flips its top bit. CCTL.IVALL
//     drops this SM's L1 lines, so that the reads after the barrier see the
//     other CTAs' partials and not stale copies.
//   - BAR.SYNC again: the CTA's other warps, asleep in a CTA barrier all this
//     time, are released.
//
// One atomic and one spinning thread per CTA, so the barrier's own cost does
// not grow with the CTA's size. The marks landed where they should
// (captures/16_bns_marks.json): grid_sync on row 94, the workspace check
// that starts the barrier, and phase2 on row 162, the `threadIdx.x < C`
// branch right after the second BAR.SYNC.
//
// Is it right, and is it faster?
//
// The two kernels add in different orders, and bn_grid_sync computes the
// variance in one pass, so their outputs agree to rounding, not bit for bit.
// h5_diff with atol 1e-4 holds them together (captures/18_bns_diff.json,
// 21_bns_big_diff.json): every one of the 131,072 compared outputs is within
// it at both shapes, the largest difference is 2.9e-6 at the check shape
// and 4.3e-6 at the big one, and about a quarter of the outputs are exactly
// equal.
//
//     shape                 bn_per_channel   bn_grid_sync (58 CTAs)
//     check (P 2048)          about 22.5 us    about 11.3 us
//     big (P 100,352)         about 919 us     about 141 us
//
// (captures/13_bnc_check.json, 17_bns_check.json, 14_bnc_big.json,
// 20_bns_big.json.) That is 2.0 times as fast at 0.5 MB and 6.5 times at
// 25.7 MB. Every CTA reads whole 256-byte pixels, x is read twice, and all
// 58 SMs share every channel. At the big shape the two reads of x and the
// write of y are 77 MB in about 141 us, which would be 545 GB/s, more than the
// DRAM roof, so the second read finds x in the 48 MB L2: CTA by CTA, the
// pixels it normalizes are the ones it summed a moment before.
//
// Neither pair makes a call: both say INCONCLUSIVE, the no-call
// (captures/19_bn_check_pair.json, 22_bn_big_pair.json), although each times
// both kernels on one board, and their `why_codes` give two reasons. The first
// is pair_outputs_unchecked: neither plan has an [expected] output, so nothing
// checked the result behind either time. The second is pair_work_differs:
// bn_grid_sync takes one more buffer, the scratch part[], and the work key,
// which compares the kernels parameter by parameter, cannot tell that the work
// is the same. The h5_diff above says it is, for all of y at the check shape
// but only about 2% of it at the big one. The check pair chains 32 cooperative
// launches a sample, because an 11 us kernel is only a few ticks of the L4's
// 1.024 us timer (the single runs' medians are 22 and 11 ticks). Chained, a
// launch takes about 7.7 us for the barrier kernel and 20.1 us for the other,
// under the single runs' 11.3 and 22.5 us, for two reasons: each launch starts
// while the one before drains, and the pair starts from a warm L2 where the
// single runs start from a clean one. At big the pair times them at about 143
// and 923 us. The deltas, -60.7% and -84.5%, against noise bands of 1.5% and
// 1.0%, are measurements from one board and not verdicts.
//
// What the barrier costs
//
// The default capture with `points: {marks: true}` stamps every warp at
// both marks and measures every wait, at an overhead of x1.05 at the check
// shape (captures/23_bns_ktime.json). The kernel needs the
// `__syncthreads()` at its end for this: without it the EXIT is not
// warp-uniform, and ktime refuses with ktime_exit_block, because it times
// whole warps. mark_intervals then gives the time from grid_sync to phase2,
// warp by warp (captures/24_bns_barrier.txt):
//
//     shape    warps   min cycles   median   max     median warp life
//     check      406        1,813    2,303   3,562        14,577
//     big        406        1,922    7,366  11,020       276,028
//
// (captures/26_bns_ktime_big.json, 27_bns_barrier_big.txt.) Only 406 of the
// 464 warps, 7 of each CTA's 8, pass the phase2 row. The warp whose thread
// ran the atomic most likely leaves grid.sync() by the other path ptxas
// built for a warp that is not converged, the CALL to a barrier subroutine
// before the second BAR.SYNC, so it never reaches the marked row.
//
// The fastest warp, about 1,810 cycles, is close to the barrier's own cost,
// under a microsecond at the L4's clock of about 2 GHz (03-01's capture reports
// 1.976 GHz). Everything above it is waiting for the slowest CTA to arrive. At
// the check shape a warp lives only about 14,600 cycles, so the median barrier
// is 16% of its life. At the big shape the CTAs finish phase 1 further apart,
// so the median wait grows to about 7,400 cycles while the minimum barely
// moves, but a warp lives 19 times longer, and the barrier is 2.7% of it. The
// waits inside the interval (captures/25_bns_barrier_points.txt) show the
// parts. The SHFL.IDX that passes the atomic's result waits a median of about
// 240 cycles (worst about 570), which is the atomic's round trip to L2, and the
// row after the last poll of the counter waits a median of about 160. The waits
// on rows 98 to 109, an LDS.64 and three FADDs, are the CTA's own partial sum,
// which ptxas scheduled after the workspace check, so the first mark counts a
// little of phase 1 too.
//
// Two launches the driver refuses
//
// The same kernel launched plainly, run {cooperative: false}, gets no grid
// workspace and reaches its BPT.TRAP: REFUSED_RUN with
// CUDA_ERROR_LAUNCH_FAILED (719), and the reply says a grid.sync() in a
// launch that is not cooperative traps this way
// (captures/28_bns_plain.json). Asking for too many CTAs, run {grid:
// "7*num_sms"}, is refused before anything runs, with
// CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE (720)
// (captures/29_bns_too_many.json). With 256 threads a CTA, an SM holds at
// most 6 of these CTAs (1536 / 256 threads), 348 on 58 SMs, so 406 CTAs
// cannot all be resident at once, and a barrier among them could never
// complete.
//
// Why the shift matters
//
// The shifted shape has a mean of 100.5 and a spread of 1.5. E[x^2] and
// E[x]^2 are then both about 10,100 and differ by about 2.25, and a float
// of 10,100 is good to about 0.001, so the unshifted one-pass formula would
// lose most of the variance's digits. With the shift by pixel 0's value,
// bn_grid_sync still agrees with the two-pass kernel within atol 1e-4, the
// largest difference 7.6e-6 (captures/30_bns_shift_ref.json,
// 31_bns_shift.json, 32_bns_shift_diff.json).

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Re-place the marks for the default capture. Put `__mark__("dot");` just
//   before the `__syncthreads();` in swiglu_gemv's staging block (a barrier
//   row cannot move, so expect the mark on the BAR.SYNC), and make the
//   staging loop an inlined helper call, like warp_sum, so that stage_x
//   lands on the callee's first row. Check with ktime_marks, then capture.
// - Store the weights as int4, two per byte. Expect the kernel's time to
//   fall toward half, because the bytes halve, until the dequantize work
//   starts to show in the dot stage.
// - Serve 4 users at once: x becomes 4 tokens and each weight feeds 4 dot
//   products. Expect almost the same time for 4 times the work, which is
//   why batching decode is the cheapest speedup there is.
// - Break the variance: in bn_grid_sync set K = 0.f and run the shifted
//   shape, then h5_diff it against bn_per_channel's shifted run. E[x^2] and
//   E[x]^2 are both about 10,100 there and differ by about 2.25, and a float
//   of 10,100 is good to about 0.001, so expect allclose false. Welford's
//   algorithm, which PyTorch's CUDA BatchNorm uses, avoids the subtraction.
// - Try grid: "2*num_sms" at the big shape. Phase 1 and the normalize get
//   more warps per SM to hide DRAM latency, and phase 2 reads twice as many
//   partials per CTA (G x 64, so G x G x 64 reads in all). A bench_pair of
//   the two grids makes no call (pair_outputs_unchecked), because the plan
//   has no [expected] and reads back only a window of y, but its two times
//   from one board still show which effect wins.
// - Time the alternative, two launches: a statistics kernel, then a
//   normalize kernel, chained in a program plan (lesson 10-01 of the
//   CUDA Explorer lessons shows program plans). The kernel boundary is its
//   barrier.
