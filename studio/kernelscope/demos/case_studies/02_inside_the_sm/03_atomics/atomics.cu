// LESSON 02-03: One counter, few bins: atomics and contention.
// GPU: L4 (sm_89). Plans: compact_per_element.toml, compact_naive.toml,
// compact_per_warp.toml, compact_per_cta.toml (the first and third with a
// "timeline" plan for ktime), route_count_atomic.toml, route_count_match.toml
// and route_count_smem.toml.
//
// One address lives in one L2 slice, which applies the adds to it one after
// another, so atomics on a few counters are a queue whose length sets the
// time. Two kernels with few counters, stream compaction (one) and an MoE
// router histogram (8 bins), cut the adds that reach the L2 per warp, per
// CTA and with shared memory, and ptxas turns out to aggregate some itself.
//
// Sections:
//   1. One atomic per element, and the one-liner ptxas rewrites.
//   2. One atomic per warp, then per CTA, at three thresholds.
//   3. Few bins: one atomic per id, then one per group of equal ids.
//   4. Count in shared memory, then merge.
//   5. Try it.

#include "common/case_studies.cuh"

// ============================================================================
// 1. One atomic per element
// ============================================================================
//
// Filter-then-pack (detector boxes above a score, top-p logits) hands each
// kept element a slot with slot = atomicAdd(count, 1). Using the old value
// makes the SASS an ATOMG, which the warp waits for; dropping it gives a RED.
// The `(i >> 31)` is 0 for every valid i, but ptxas cannot prove it, so it
// cannot merge the lanes' atomics.

extern "C" __global__ void __launch_bounds__(256)
compact_per_element(const float* __restrict__ score, float thr, int n,
                    int* __restrict__ out_idx, int* __restrict__ count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int keep = i < n && score[i] > thr;
    const int slot = keep ? atomicAdd(count + (i >> 31), 1) : 0;   // one ATOMG per keeper
    if (keep) out_idx[slot] = i;
}

// What you would write first. Read its SASS before you optimise it.
extern "C" __global__ void __launch_bounds__(256)
compact_naive(const float* __restrict__ score, float thr, int n,
              int* __restrict__ out_idx, int* __restrict__ count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && score[i] > thr) out_idx[atomicAdd(count, 1)] = i;
}

// - compact_per_element is 19 rows with one ATOMG.E.ADD.STRONG.GPU and no vote
//   (captures/01_per_element_sass.json): up to 32 lanes, one address.
// - compact_naive is 28 rows with VOTEU.ANY, FLO.U32, two POPC, one ATOMG and
//   SHFL.IDX (captures/02_naive_sass.json, 03_naive_listing.txt). ptxas
//   aggregates an atomic add whose address is the same in every lane, so the
//   one-liner already is section 2's hand-written kernel.
// - Both keep the host's 524,744 indices (captures/04_per_element_check.json,
//   05_naive_check.json). out_idx is not judged, because its order depends on
//   which atomic reached the L2 first, so never hold it to another run.
// - At the big shape (16.8M scores, half kept) per element takes about 5,600
//   us and the naive kernel 403 us (captures/10_warp_element_pair.json,
//   11_naive_warp_pair.json).

// ============================================================================
// 2. One atomic per warp, then per CTA
// ============================================================================
//
// __ballot_sync gives every lane all 32 keep flags, __popc counts them, and
// popc(kept & lanemask_lt) is this lane's rank. The lowest keeping lane makes
// one atomicAdd for the warp and __shfl_sync hands the base to every lane.
// No lane may return early, because all 32 must vote.

// %lanemask_lt: one bit for each lane below this one.
__device__ __forceinline__ unsigned lanemask_lt() {
    unsigned m;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
    return m;
}

extern "C" __global__ void __launch_bounds__(256)
compact_per_warp(const float* __restrict__ score, float thr, int n,
                 int* __restrict__ out_idx, int* __restrict__ count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = lane_id();
    const int keep = i < n && score[i] > thr;          // no early return: all 32 lanes vote
    const unsigned kept = __ballot_sync(CS_FULL_MASK, keep);   // bit l = lane l keeps
    const int leader = __ffs(kept) - 1;                 // lowest keeping lane, -1 if none
    int base = 0;
    if (lane == leader) base = atomicAdd(count, __popc(kept));  // one ATOMG per warp
    base = __shfl_sync(CS_FULL_MASK, base, leader & 31);       // everyone gets base
    if (keep) out_idx[base + __popc(kept & lanemask_lt())] = i;
}

// Per CTA: the warps' counts go to shared memory, one thread scans the 8 of
// them and makes the CTA's single atomic, and a second barrier hands it back.

#define WARPS 8                                         // 256 threads per CTA

extern "C" __global__ void __launch_bounds__(WARPS * 32)
compact_per_cta(const float* __restrict__ score, float thr, int n,
                int* __restrict__ out_idx, int* __restrict__ count) {
    __shared__ int warp_off[WARPS];
    __shared__ int cta_base;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int keep = i < n && score[i] > thr;
    const unsigned kept = __ballot_sync(CS_FULL_MASK, keep);
    if (lane_id() == 0) warp_off[warp_id()] = __popc(kept);
    __syncthreads();
    if (threadIdx.x == 0) {                             // a serial scan of 8 counts
        int total = 0;
        for (int w = 0; w < WARPS; ++w) { const int c = warp_off[w]; warp_off[w] = total; total += c; }
        cta_base = total ? atomicAdd(count, total) : 0;  // one ATOMG per CTA
    }
    __syncthreads();
    if (keep) out_idx[cta_base + warp_off[warp_id()] + __popc(kept & lanemask_lt())] = i;
}

// - compact_per_warp is 61 rows: ptxas aggregated the leader's atomic once
//   more, dead weight here (captures/06_per_warp_sass.json). compact_per_cta
//   is 67 rows with two BAR.SYNC and one ATOMG (captures/07_per_cta_sass.json).
//   Both keep the host's count (captures/08_per_warp_check.json, 09_per_cta_check.json).
// - Each pair runs `outputs: "each", vouch: {shape: "check"}`: the timed
//   cubins rerun untimed at the check shape, whose [expected] holds the
//   count, because the big shape has none and out_idx's order varies.
//   `args: {thr: {value: 0.9}}` sets the threshold on both sides.
//     thr    kept   per element   per warp   per CTA   warp vs element
//     0.5    50 %       5598 us     403 us    306 us   FASTER -92.8 %
//     0.9    10 %       1160 us     384 us    258 us   FASTER -66.9 %
//     0.99    1 %        249 us     249 us             PARITY +0.03 %
//   (captures/10_warp_element_pair.json to 15_warp_element_99_pair.json).
//   compact_naive ties compact_per_warp (PARITY), and per CTA beats per warp
//   by 24.4 % and 32.9 % (captures/12_cta_warp_pair.json, 14_cta_warp_90_pair.json).
// - Why: one address takes about 1.5 G adds a second. The time is the larger
//   of the reads (64 MB in about 249 us) and the adds over that rate: 5.6 ms
//   per element at 50 %, about 350 us for half a million warp adds, 44 us
//   for 65,536 CTA adds.
// - ktime (plan "timeline", which narrows ktime_compare to out_idx[n - 1]):
//   a per-element warp spends 41.8 % of its 53,200 cycles waiting for the
//   atomic's old value, and a per-warp one about 2,100 of 4,160 at the
//   SHFL.IDX (captures/16_per_element_ktime.json, 17_per_warp_ktime.json).

// ============================================================================
// 3. Few bins
// ============================================================================
//
// An MoE router picks top-k experts per token, and grouping tokens by expert
// starts with a histogram of a few bins and millions of increments. The fill
// "perm" gives each token `group` distinct ids from [0, pool): pool = 8 is a
// balanced top-2 router of 8 experts, and pool = 2 a collapsed one, the worst
// case. Nobody reads the old value, so every global add is a RED.

#define MAX_EXPERTS 256

extern "C" __global__ void __launch_bounds__(256)
route_count_atomic(const int* __restrict__ expert, int n, int num_experts,
                   int* __restrict__ counts) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&counts[expert[i]], 1);
}

// __match_any_sync gives each lane the mask of lanes with the same id, and the
// group's lowest lane adds popc(group) for all of them.
extern "C" __global__ void __launch_bounds__(256)
route_count_match(const int* __restrict__ expert, int n, int num_experts,
                  int* __restrict__ counts) {
    const int lane = lane_id();
    // the loop test uses the warp's first index, so all 32 lanes run each trip
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i - lane < n; i += gridDim.x * blockDim.x) {
        const int e = i < n ? expert[i] : -1;
        const unsigned peers = __match_any_sync(CS_FULL_MASK, e);   // lanes with my e
        if (e >= 0 && lane == __ffs(peers) - 1)                     // the group's lowest lane
            atomicAdd(&counts[e], __popc(peers));                   // adds for the whole group
    }
}

// - route_count_atomic is 19 rows with one RED.E.ADD.STRONG.GPU
//   (captures/18_atomic_sass.json), and route_count_match 45 rows with two
//   MATCH.ANY, one POPC and one RED (captures/19_match_sass.json).
// - Integer counts must agree bit for bit: the small shapes match the
//   host's counts (captures/21_atomic_e8.json, 22_match_collapsed.json), and
//   the big ones are held equal by the pair's outputs "same" and by same_as
//   (captures/24_match_atomic_pair.json, 27_match_bigcol.json).
// - At 16.8M ids:
//                          8 experts   collapsed (0 and 1)
//     route_count_atomic       3652 us        9416 us
//     route_count_match         605 us         603 us
//   (captures/24_match_atomic_pair.json, 26_atomic_bigcol.json). The pair
//   calls MATCH.ANY FASTER by 83.4 % at 8 experts.
// - Why: adds to different addresses do not wait for each other, so 8 bins
//   run at 4.6 G adds a second, but a collapsed router puts 16 lanes on one
//   counter and falls to 1.8 G. MATCH.ANY sends at most one lane per expert,
//   so skew stops mattering.

// ============================================================================
// 4. Count in shared memory
// ============================================================================
//
// route_count_smem gives each CTA its own histogram in shared memory, whose
// atomics never leave the SM, then flushes one RED per bin per CTA. Two
// barriers fence the zeroing and the counting.

extern "C" __global__ void __launch_bounds__(256)
route_count_smem(const int* __restrict__ expert, int n, int num_experts,
                 int* __restrict__ counts) {
    __shared__ int hist[MAX_EXPERTS];
    for (int j = threadIdx.x; j < num_experts; j += blockDim.x) hist[j] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&hist[expert[i]], 1);                       // a shared-memory atomic
    __syncthreads();
    for (int j = threadIdx.x; j < num_experts; j += blockDim.x)
        if (hist[j] != 0) atomicAdd(&counts[j], hist[j]);    // one global add per bin
}

// - 44 rows with one ATOMS.POPC.INC.32, two BAR.SYNC and one RED
//   (captures/20_smem_sass.json): at most 348 x 8 = 2,784 global adds a launch.
// - It counts 64 experts exactly (captures/23_smem_e64.json) and matches the
//   other kernels at the big shapes (captures/25_smem_match_pair.json,
//   28_smem_bigcol.json).
// - About 264 us for either router, the time the 64 MB of ids take to read,
//   FASTER than route_count_match by 56.1 % (captures/25_smem_match_pair.json).
// - ktime: a route_count_atomic warp lives about 6.54M cycles and its next id
//   load waits about 12,100 behind the queued adds, while a route_count_smem
//   warp lives about 526,000 and waits about 1,330 (captures/29_atomic_ktime.json,
//   30_smem_ktime.json). Both are one trip's waits (loops "last").
// - The rule for few bins: privatize per CTA or warp, then merge.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - In compact_naive, write `atomicAdd(count + (i >> 31), 1)`: the VOTEU.ANY
//   goes and the big shape takes compact_per_element's 5.6 ms.
// - Run the per-warp ktime with args {thr: {value: 0.99}}: most warps skip the
//   atomic, so the score load becomes the top wait.
// - Skew without collapse (pool = 4, experts = 8): route_count_atomic lands
//   between its two times and the other two stay put.
// - Shape "big64" (64 experts): predict whether route_count_atomic gains from
//   fewer collisions or loses to ids spread over 8 sectors, then time it.
