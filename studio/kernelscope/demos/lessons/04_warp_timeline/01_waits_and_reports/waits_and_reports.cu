// LESSON 04-01: Where each warp waits, and how to ask a capture questions.
// GPU: L4 (sm_89). Plans: embed_gather.toml, masked_mean.toml.
//
// ktime, the Warp Timeline, rebuilds a kernel with a clock read on each side
// of every wait and stores the stamps of every warp. This lesson takes the
// default ("detailed") capture from its first call to the questions you ask
// of it afterwards, which need no GPU. Cycles are quoted as "about".
//
// Sections:
//   1. Every wait of every warp: an embedding gather
//   2. Choosing what to time: quick, latency and points
//   3. Reading a stored capture with ktime_report: mean pooling
//   4. Any other question, in SQL, with ktime_query
//   5. Try it

#include "common/lessons.cuh"

// ============================================================================
// 1. Every wait of every warp
// ============================================================================
// An instruction that needs a load's result waits on the load's scoreboard.
// ktime stamps the clock just before and after each such wait (a "point"),
// keeps the stamps in free registers and stores them at the warp's exit.
// embed_gather stages 4 token ids in shared memory, meets at __syncthreads,
// then gathers 4 table rows, so a warp can wait on a global load, a shared
// load or a barrier.

#define TOK 4   // tokens per block; blockDim.x == dim (one thread per channel)

extern "C" __global__ void embed_gather(const int* __restrict__ ids, const float* __restrict__ table,
                                        float* __restrict__ out, float scale) {
    __shared__ int row[TOK];
    const int t0 = blockIdx.x * TOK, dim = blockDim.x, c = threadIdx.x;
    if (c < TOK) row[c] = ids[t0 + c];                               // stage the 4 ids
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TOK; ++k)                                    // the gather
        out[(size_t)(t0 + k) * dim + c] = table[(size_t)row[k] * dim + c] * scale;
}

// `ktime {function: "embed_gather", summary_only: true}` reads "11 of 11
// points fired; 9 of 9 wait points measured" over 8192 warps
// (captures/01_gather_detailed.json). Points have kinds: entry, exit, bar
// (the __syncthreads) and sb_wait (a scoreboard wait). The largest wait is
// the FMUL at 0x250, which waits about 3500 cy for the first table row's
// LDG, 41% of a median warp's life. Its producer_pc names that load.
// sass_provenance maps the rows to this file: the predicated id load (ptxas
// made `if (c < TOK)` a predicate, so there is no region point), the STS, the
// BAR.SYNC, one LDS.128 for all four ids and the four table loads
// (captures/03_gather_provenance.txt).
// ktime_report's median warp timeline (captures/02_gather_report.txt) shows
// one warp in eight waiting at the STS for the id, and the other seven at the
// barrier for it, so a barrier's wait is its slowest warp's work. Its "warps
// over time" table uses the L4's coarse global timer, so read its shape.

// ============================================================================
// 2. Choosing what to time
// ============================================================================
// Three keys make a capture cheaper or narrower, all on section 1's kernel.
// - `quick: true` builds one shard and no overhead control, and
//   previous_ktime says the run is not comparable with section 1's
//   (captures/04_gather_quick.json).
// - `latency` picks the stamps. The default, "total-global", adds a stamp at
//   each global load a wait depends on, so a wait has `med` (exposed) and
//   `total` (from the load's issue). The second table load shows why both
//   matter: exposed about 400 cy but total about 4400, because its latency
//   passed while the warp stood at the first. "exposed" keeps only med
//   (captures/05_gather_exposed.json). "total" stamps every scoreboard
//   producer and adds `hidden` (captures/06_gather_total.json).
// - `points` keeps some waits: classes ["global-load"] plans 5 (captures/07_gather_classes.json),
//   kinds ["bar"] with force ["0x260"] plans 2 (captures/08_gather_kinds_force.json), and opcodes
//   ["LDS*"] (captures/09_gather_opcodes.json) keeps the one wait whose own producer is the
//   LDS.128. An mbarrier wait's own producers are its arrives, or all of its producers when it
//   has none. A scoreboard or BAR wait's are, on each scoreboard, those proven to arm it, or all
//   of that scoreboard's when none is proven. Other waits read all, and opcode_rule "any" reads
//   all. Point ids are per capture, so compare points by pc or row. `skip` drops rows and
//   `anchors` lines up shards. Forcing a row that waits on nothing refuses on the CPU with
//   plan_only and lists the nearest wait rows (captures/10_gather_force_refused.json).

// ============================================================================
// 3. Reading a stored capture with ktime_report
// ============================================================================
// A capture stores every warp's stamps, and later questions read the stored
// run with no GPU. masked_mean is mean pooling over padded sequences: a warp
// sums the first len[seq] of 2048 values, so it makes 1 to 64 trips of a loop
// with one load each.

extern "C" __global__ void masked_mean(const float* __restrict__ x, const int* __restrict__ len,
                                       float* __restrict__ y, int max_len) {
    const int seq = (blockIdx.x * blockDim.x + threadIdx.x) / 32;    // one warp per sequence
    const int n = len[seq];                                   // this sequence's length
    const float* xs = x + (size_t)seq * max_len;
    float s = 0.f;
#pragma unroll 1                                              // one load a trip: one wait point
    for (int i = lane_id(); i < n; i += 32) s += xs[i];       // only the first n values
    s = warp_sum(s);                                          // every lane holds the sum
    y[seq] = __fdividef(s, (float)max(n, 1));
}

// The capture stores 4096 warps of 15 points, with a median life of about
// 61000 cy (captures/11_mean_capture.json). Later steps read its run_id with
// `{"$from": "mean_capture", "at": "/run_id"}`. A loop point keeps only its
// last firing, so the reply warns that 93.8% of warp life is in unrecorded
// trips, and "warps over time" reads `n/c` (not captured).
// - `ktime_report {run_id}` prints the lens, per-point waits, the median
//   timeline, warps over time, load returns, speed (with `bytes`), occupancy
//   ("CTAs per SM: min 6 median 9 max 11") and warnings
//   (captures/12_mean_report.txt). `by: "point"`, `buckets` and `top` reshape
//   the warps-over-time table (captures/13_mean_report_by_point.txt).
// - `by_sm: true` has a row per SM (captures/14_mean_by_sm.txt). The eight
//   SMs that got 6 CTAs were busy 70 to 76% of the span and ended early.
// - `warp_table: "slowest:8,median:4"` is TSV, a row per warp and a gap per
//   point (captures/15_mean_warp_table.txt). The slowest warp lives about
//   143000 cy, and the extra sits in the loop. With `warp_cols: "wait"`, most
//   slow warps' last loop wait is about 650 to 800 cy against a median of
//   1400 (captures/16_mean_warp_table_wait.txt), so they load more times,
//   not more slowly. warp_sum is five SHFL.BFLY rows after the loop.

// ============================================================================
// 4. Any other question, in SQL, with ktime_query
// ============================================================================
// ktime_query runs one SELECT over the stored capture. `.schema` lists the
// tables (meta, points, warps, sms, waves, stamps) and the functions
// median, pctl and us (captures/17_mean_schema.txt). Four questions follow.
// - Lifetimes in 20000-cy bins: 476 warps live under 20000 cy and 2 above
//   140000 (captures/18_mean_q_lifetimes.txt).
// - The slowest warps joined with sms: they ran on busy SMs with 9 to 11
//   CTAs (captures/19_mean_q_slowest_sms.txt).
// - The len load's wait by CTA wave: about 1400 cy in wave 0 and 960 in
//   wave 1, because the first wave's loads queue together
//   (captures/20_mean_q_wait_spread.txt). Select points by pc, not id.
// - Loop share from the region stamps at 0xe0 and 0x200: 0.966, a little
//   above the 93.8% warning because it includes the last, recorded trip
//   (captures/21_mean_q_loop_share.txt).
// On the L4 only loops "last" works, and lesson 04-03 shows the modes that
// keep every firing on another GPU. "last" also records each loop's start
// clock and iteration count, so the Warp Timeline draws a box per warp that
// says how long the trips before the last one took. This capture is older
// than that box, so the region stamps above are how it measures the loop.
// The lane_varying warning means lanes leave the loop at different trips;
// its fix, homes = uniform, keeps each stamp in a uniform register.

// ============================================================================
// 5. Try it
// ============================================================================
// - In embed_gather, read `ids[t0 + k]` in the loop and drop the staging. The
//   bar, STS and LDS points go away.
// - Make TOK 8. The first FMUL's exposed wait stays near one load's latency
//   and the later ones fall to a few cycles.
// - In masked_mean.toml, draw lengths from 1024 (`lo = 1024`). The lifetime
//   histogram narrows and by_sm's ends move together.
// - Make masked_mean's loop `#pragma unroll 4`, so four loads are in flight
//   per trip. The loop's share falls.
