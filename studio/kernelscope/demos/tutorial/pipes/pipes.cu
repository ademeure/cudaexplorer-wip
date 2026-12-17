// TUTORIAL: pipes. Pipes inside the SM: a kernel density estimate.
//
// A Gaussian density estimate whose exponentials run on the XU (MUFU.EX2), the FMA pipes
// (a polynomial), or both. Start at chapter 1; the version menu (▾) resets to "original".
// 1 which pipe, 2 count them, 3 the XU's hold, 4 two FMA pipes, 5-8 [GPU]: time them,
// right answers, NCU view, lab: the split. 9 where next.

#define QPT 4       // points per thread
#define TILE 128    // threads per CTA, and samples per shared-memory tile

// Chapter 6's exact twin is built from the __ref__ block's first branch.
__ref__ {
__device__ __forceinline__ float exp2_xu(float s) {
    return (float)exp2((double)s);
}
__device__ __forceinline__ float exp2_fma(float s) {
    return (float)exp2((double)s);
}
} else {
__device__ __forceinline__ float exp2_xu(float s) { return exp2f(s); }
__device__ __forceinline__ float exp2_fma(float s) {
    s = fmaxf(s, -127.0f);
    const float t = s + 12582912.0f;        // 1.5 * 2^23: t's low bits hold n
    const float f = s - (t - 12582912.0f);
    float p = 1.32764725e-3f;               // 2^f on the FMA pipes
    p = fmaf(p, f, 9.67554096e-3f);
    p = fmaf(p, f, 5.55071309e-2f);
    p = fmaf(p, f, 2.40221202e-1f);
    p = fmaf(p, f, 6.93146944e-1f);
    p = fmaf(p, f, 1.00000012f);
    return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));  // p * 2^n
}
}

// Of each thread's QPT points, the last POLY use exp2_fma and the rest the XU.
template <int POLY>
__device__ __forceinline__ void kde(const float* __restrict__ q,
                                    const float* __restrict__ x,
                                    float* __restrict__ dens,
                                    float h, int M) {
    __shared__ float xs[TILE];
    const float k = 0.8493218f / h;            // sqrt(log2(e) / 2) / h
    const int i0 = blockIdx.x * QPT * TILE + threadIdx.x;
    float qk[QPT], acc[QPT];
#pragma unroll
    for (int r = 0; r < QPT; ++r) {
        qk[r] = q[i0 + r * TILE] * k;
        acc[r] = 0.0f;
    }
    for (int j0 = 0; j0 < M; j0 += TILE) {
        __syncthreads();
        xs[threadIdx.x] = x[j0 + threadIdx.x] * k;
        __syncthreads();
#pragma unroll 4
        for (int j = 0; j < TILE; ++j) {
            const float xj = xs[j];
#pragma unroll
            for (int r = 0; r < QPT; ++r) {
                const float d = qk[r] - xj;
                acc[r] += r < QPT - POLY ? exp2_xu(-d * d) : exp2_fma(-d * d);
            }
        }
    }
    const float norm = 0.3989423f / (M * h);   // 1 / (M h sqrt(2 pi))
#pragma unroll
    for (int r = 0; r < QPT; ++r) dens[i0 + r * TILE] = acc[r] * norm;
}

// N must be a multiple of QPT * TILE = 512, and M of TILE.
extern "C" __global__ void __launch_bounds__(TILE)
exp2_mufu(const float* __restrict__ q, const float* __restrict__ x,
          float* __restrict__ dens, float h, int M) {
    kde<0>(q, x, dens, h, M);       // every exponential on the XU
}

extern "C" __global__ void __launch_bounds__(TILE)
exp2_poly(const float* __restrict__ q, const float* __restrict__ x,
          float* __restrict__ dens, float h, int M) {
    kde<QPT>(q, x, dens, h, M);     // every one on the FMA pipes
}

extern "C" __global__ void __launch_bounds__(TILE)
exp2_mixed(const float* __restrict__ q, const float* __restrict__ x,
           float* __restrict__ dens, float h, int M) {
    kde<1>(q, x, dens, h, M);       // 3 of every 4 on the XU
}

/* Chapter 1. Which pipe runs a row

   1a. The SASS pane shows exp2_mufu, marked "active kernel" in the source; "make active" above
       another kernel switches. The pipe column names each row's pipe: fma, alu, xu, lsu, uniform.
   1b. Hover "return exp2f(s);" in exp2_xu: 16 MUFU.EX2 rows on xu, 4 unrolled samples times 4
       points. Hover the marked "- xj" in "const float d = qk[r] - xj;" for its 16 FADDs on fma.
   1c. Make exp2_poly active and hover the marked "fmaf(p, f, 9.67554096e-3f)": 16 FFMAs on fma,
       plus an HFMA2 that loads the first coefficient. No loop row is on xu.
*/

/* Chapter 2. Count them

   2a. With exp2_mufu active, open "pipe stats ⌄" at the right of the SASS pane's column header.
       XU counts 18: 16 MUFU.EX2 and two MUFU.RCP from fast-math divisions.
   2b. The inner loop runs 512 times per warp at M = 2048, so make each kernel active in turn and
       rest the pointer on the header of the biggest "↺ loop" block for its own mix: 16 on XU
       among about 70 rows in exp2_mufu, none among about 215 in exp2_poly, 12 among about 107
       in exp2_mixed.
   2c. Each row takes an issue cycle, the FMA pair a row a cycle, the XU one MUFU per R cycles
       (R depends on the GPU; chapter 3 reads it).
       With several warps a loop runs at its busiest resource: max(70, 16 R), 215 and
       max(107, 12 R). So exp2_mixed wins where R >= 7, and exp2_poly only where R >= 14.
*/

/* Chapter 3. The XU holds each MUFU

   3a. The SM Latency Model at the foot of the SASS pane (the SASS header's "SM Latency Model"
       button opens it) walks one warp, cycle by cycle. With exp2_mufu active, hover the MUFU.EX2
       rows near the end of the loop block: their "cycle N" values come evenly spaced, and the XU
       lane in EXECUTE shows each MUFU holding the XU.
   3b. Where the XU sets the pace, the issue card reads "XU (MUFU) held by" the MUFU before.
       Hover that for "XU (MUFU) was busy: ... held it N cycles": that N is R. The FADDs and
       FMULs in between issue while the XU is busy, so they cost nothing.
   3c. Open "columns" at the right end of the column header and tick "lat" ("SM Latency Model:
       one-warp issue gaps"). A row's lat is the model's cycles from its issue to the next row's.
       In exp2_mufu's loop the row before each MUFU.EX2 is coloured as a wait: hover it for
       "held by: XU (MUFU) was busy". Click the "lat" label for "Σ lat", the cycles so far, and
       click it again to go back.
   3d. The loads sit outside the loop. The SM Latency Model's "global load" box holds one latency
       for every global load, and its ▾ lists "L1 hit" 40, "L2 hit" 300, "Default Estimate" 500,
       "DRAM optimistic" 700 and "DRAM pessimistic" 1200. Pick "L1 hit", then "DRAM pessimistic":
       the rows that wait on x[j0 + threadIdx.x] wait longer, and the loop's rows keep their lat.
*/

/* Chapter 4. Two FMA pipes and one issue slot

   4a. Make exp2_poly active and hover its loop's FFMAs. The card names fma-heavy or fma-lite,
       whichever was free, and its reason is "stall 1": the issue slot is the limit. A polynomial
       exponential costs 13 rows where exp2_mufu's costs 4. T4 and A100 (sm_75, sm_80) have one
       FMA pipe instead of the pair, listed as FMA.
   4b. Make exp2_mixed active. Its MUFU.EX2 rows still come about R cycles apart, but ptxas put
       the fourth point's polynomial between them, so the XU and the FMA pipes work at once.
   4c. The SM Latency Model walks one warp alone, so rank the loops by chapter 2's counts, not by
       its cycles, or walk several warps as in 4d.
   4d. Open "Advanced" at the end of the pane tabs and pick "SM Latency Timeline": the same model
       as one bar per row, for the block its menu picks ("All blocks" or a block, with its
       cycles). "load cy" offers 3d's presets. On an sm_120a build (the SASS header's build chip
       names the arch) it adds "1w", "4w" and "8w": warps per SMSP sharing the issue slot and the
       pipes, and a badge "N warps per SMSP · SM span N cy". Make each kernel active at "8w" and
       compare the spans: do they rank the kernels as 2c did?
   4e. Register lifetimes. The SASS footer lists the hovered row's registers. Click a loop row to
       pin it and press "live": every register live after it, and "N live". Click a chip to mark
       that register's live range on the listing (while a row is pinned, a hover marks nothing):
       an acc register spans the loop, a MUFU.EX2 result ends at the FADD that adds it ("×" marks
       a last read). Is "N live" higher in exp2_poly's loop than in exp2_mufu's? "regs" in the
       footer brings a hidden view back.
*/

/* Chapter 5. Time them [GPU]

   5a. Make exp2_mixed active, open Execution > Timing and press "Time against…". Under "B time
       against" pick exp2_mufu, tick "A's outputs must equal B's", and press "Time both in one
       dispatch". The card reads "A is N % faster than B" or slower, and "✓ outputs on your
       inputs".
   5b. Make exp2_poly active and time it against exp2_mufu the same way. Did chapter 2 call both
       verdicts?
*/

/* Chapter 6. Right answers: an exact twin [GPU]

   6a. The __ref__ block's first branch, exact in double, is the twin pipes__ref, this source's
       reference. The "ref" chip near the header's right end opens a panel that reads "no pin:
       Compare vs ref uses the source's reference".
   6b. In that panel press "Compare vs ref": "outputs ✓ within tolerance" means every density is
       within rtol = 1e-5 of the twin's.
   6c. In exp2_fma change 1.00000012f to 1.0001f and build (Ctrl+Enter). Make each kernel active
       and press "Compare vs ref": exp2_poly and exp2_mixed now read "outputs ✗ different", and
       exp2_mufu still reads "outputs ✓ within tolerance". Undo and build again.
*/

/* Chapter 7. The NCU view [GPU with Nsight Compute]

   Open Execution > NCU profile and press "Run NCU profile". "Per-Pipeline Statistics" gives xu,
   fmaheavy and fmalite as a percent of peak: expect xu high in exp2_mufu, FMA in exp2_poly,
   and both in exp2_mixed.
*/

/* Chapter 8. Lab: move the split [GPU]

   In exp2_mixed change kde<1> to kde<2>, build, and make it active. The loop block's card reads
   8 on XU among about 143 rows, so it should beat exp2_mufu where R >= 9 and kde<1> where
   R >= 12. Time it as in 5a.
   Reset with the "reset" button on the "original" row of the version menu.
*/

/* Chapter 9. Where next

   Under Tutorials in New kernel (Alt+N): inline_sass_tour (register banks), ref_twins_diffs
   (comparing versions), warp_timeline (per-warp time), cuda_sass_trace (values).
*/
