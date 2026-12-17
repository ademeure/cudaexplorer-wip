// LESSON 01-02: Latency, loads in flight, and two ways to hide it.
// GPU: L4 (sm_89). Plans: chase_serial.toml, chase_interleaved.toml,
// conv1d_plain.toml, conv1d_cp_async.toml.
//
// Lesson 01-01 measured how many bytes a second the memory system delivers.
// This one measures how long a single load takes to come back, and what a
// kernel can do while it waits. A load's latency is fixed by where the data
// lives, so the only way to go faster is to have more loads in flight at
// once (Little's law: loads in flight = throughput x latency). The Warp
// Timeline (ktime) shows each wait directly, in cycles, and a bench_pair
// against the kernel beside it, both timed in one dispatch on one board,
// shows what the extra loads in flight buy.
//
// Sections:
//   1. One load at a time: the latency of L1, L2 and DRAM. A pointer chase
//      whose every load waits for the one before, read off the Timeline.
//   2. Four chains in flight. The same chase with four independent loads,
//      and a trap in how a warm L2 replays a chase.
//   3. A conv1d tile loop: load, wait, compute. Mamba's causal conv1d,
//      staged through shared memory the classic way.
//   4. cp.async: the next tile flies while this one computes. Two-stage
//      double buffering, and why it pays only when occupancy cannot.
//   5. Try it.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA performance case studies" in
// CUDA Explorer and pick the target 01-02_latency, or run
// `python3 ../lessons/install.py --root . --mcp URL --only 01-02 --check`
// from the case studies directory.

#include "common/case_studies.cuh"

// One hop of a chase: the next index is the loaded word plus the hop
// number, wrapped into the table. The address of the next load is the value
// of this one, so nothing can start early. Adding h keeps a chain out of a
// short cycle, which a walk of i = buf[i] alone through a table of random
// words soon falls into.
__device__ __forceinline__ unsigned hop(const unsigned* __restrict__ buf, unsigned i, unsigned h, unsigned mask) {
    return (buf[i] + h) & mask;
}

// The conv1d of sections 3 and 4: y[t, d] = SiLU(b[d] + sum_k w[d, k]
// x[t - 3 + k, d]) over a channels-last [B, L, D] tensor. Each CTA walks a
// strip of 64 channels through time, one 32-step tile at a time.
#define KW 4                    // conv width (Mamba's d_conv)
#define TT 32                   // time steps per tile
#define DC 64                   // channels per CTA: 16 chunks of 16 bytes per row
#define ROWS (TT + KW - 1)      // a tile plus its 3-step causal halo
#define NT 256                  // thread t: channel t % 64, the 8 steps from 8 (t / 64)
#define CHUNKS (ROWS * DC / 4)  // 16-byte chunks in a tile, up to 3 per thread

// 8 outputs of one channel from a tile in shared memory, a sliding window
// of 4 inputs. Both kernels call it, so their outputs are bit-identical.
__device__ __forceinline__ void conv_tile(const float (*s)[DC], float* yd, int t0, int D, float4 w, float b) {
    const int d = threadIdx.x % DC, r0 = threadIdx.x / DC * 8;
    float x0 = s[r0][d], x1 = s[r0 + 1][d], x2 = s[r0 + 2][d];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x3 = s[r0 + j + 3][d];
        const float a = fmaf(w.w, x3, fmaf(w.z, x2, fmaf(w.y, x1, fmaf(w.x, x0, b))));
        yd[(size_t)(t0 + r0 + j) * D] = __fdividef(a, 1.0f + __expf(-a));     // SiLU
        x0 = x1; x1 = x2; x2 = x3;
    }
}

// ============================================================================
// 1. One load at a time: the latency of L1, L2 and DRAM
// ============================================================================
//
// Hash-table probes, linked lists, B-tree descents and the block table of a
// paged KV cache all do dependent loads: load, use the value as the next
// address, load again. Such a chain cannot be prefetched or vectorized, so
// its speed is the latency of one load times the length of the chain, and
// that latency depends on where the data lives.
//
// Each thread walks 4 chains through a table of random words, one chain
// after another, so it always has exactly one load in flight. Chain k of
// thread t starts at (4 t + k) * 2654435761 (Knuth's multiplicative hash),
// a scattered place. `#pragma unroll 1` keeps one load per loop body, so
// each load has its own SASS row. The plan runs one thread per SM (grid =
// "num_sms", block = 1), so no other warp can run while one waits, and the
// times are latencies, not throughputs. Its shapes put the table in L1
// (16 KB), in L2 (4 MB) or in DRAM (256 MB).

extern "C" __global__ void
chase_serial(const unsigned* __restrict__ buf, unsigned* __restrict__ out, unsigned mask, int hops) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a = (4 * t + 0) * 2654435761u & mask, b = (4 * t + 1) * 2654435761u & mask;
    unsigned c = (4 * t + 2) * 2654435761u & mask, d = (4 * t + 3) * 2654435761u & mask;
#pragma unroll 1
    for (int h = 0; h < hops; ++h) a = hop(buf, a, h, mask);
#pragma unroll 1
    for (int h = 0; h < hops; ++h) b = hop(buf, b, h, mask);
#pragma unroll 1
    for (int h = 0; h < hops; ++h) c = hop(buf, c, h, mask);
#pragma unroll 1
    for (int h = 0; h < hops; ++h) d = hop(buf, d, h, mask);
    out[4 * t + 0] = a; out[4 * t + 1] = b; out[4 * t + 2] = c; out[4 * t + 3] = d;
}

// The SASS (captures/01_serial_sass.json): 63 rows, with one
// LDG.E.CONSTANT in each of the four loops. The loop body is the address
// (IMAD.WIDE.U32), the load, the add of h, the loop test and the mask, and
// the add cannot start until the load returns, so the next address cannot
// either.
//
// What ktime measures. A wait point is a row that stalls on a scoreboard
// (the counter that tells a warp a load's result has arrived), and ktime
// stamps the clock where the producer issues and where the consumer may
// run. Run `ktime {function: "chase_serial", shape: "l1", quick: true,
// summary_only: true}`, and the same at shape "l2" with l2_start "warm"
// and at shape "dram" (captures/02_serial_ktime_l1.json,
// 03_serial_ktime_l2.json, 04_serial_ktime_dram.json). Each headline names
// an add waiting for its load. At L1 and L2 it is the first loop's add at
// 0x170 and its load at 0x160, and at DRAM the fourth loop's pair at 0x350
// and 0x340:
//
//     L1     median 30 cy exposed     32 cy from the load's issue
//     L2     median 249 cy exposed   251 cy from the load's issue
//     DRAM   median 663 cy exposed   665 cy from the load's issue
//
// The other loops' waits agree within a few percent (the /points list, med
// and total). At L2 the tail is long, though: in the first loop the p95 is
// 669 cycles, so a few warps' last hop took about as long as a DRAM access,
// and the median is the number to read.
//
// On sm_89 ktime keeps the last firing of each loop point by default
// (loops "last", which the headline says), so each figure is the last hop
// of a chain, a steady-state sample, and the median is over the 58 warps,
// one per SM. That is the load-to-use latency of each level: about 32
// cycles for a hit in the SM's own L1, about 250 for the L2 on the far side
// of the on-chip network, and about 665 for DRAM, some 20 L1 hits.
//
// A time per hop is more than the latency. The same captures give each
// warp's lifetime (warp_lifetime_median_cy): about 749,000 cycles for
// 4 x 2048 hops at L1, 91 a hop; about 2,642,000 at L2, 322 a hop; and
// about 1,431,000 for 4 x 512 hops at DRAM, 699 a hop. The chain runs
// through the loop's own instructions too (the add, the mask, the
// address), and at L1 those take longer than the load itself, so a
// 32-cycle load becomes a 91-cycle hop. At DRAM the loop is small change,
// 699 cycles a hop against a 665-cycle load. The uninstrumented benches
// agree on the shape. Section 2's pairs time this kernel as their side a
// (captures/06_l1_pair.json, 07_l2_pair.json, 08_dram_pair.json): about
// 366 us at L1 and 1268 us at L2 for 8192 hops, both from a warm L2, and
// about 729 us at DRAM for 2048 hops from a full-clean one.
//
// In the web UI, the Warp Timeline pane shows the same capture: each warp
// as a bar, and a point table that lists each wait with its producer. The
// load and its waiting add both map to `return (buf[i] + h) & mask;` in
// hop(), through the inline chain.

// ============================================================================
// 2. Four chains in flight
// ============================================================================
//
// The same four chains, interleaved: each round of the loop issues one hop
// of every chain. The four loads do not depend on each other, so they issue
// within a few cycles, the first answer takes the full latency, and the
// other three arrive while the warp waits for it. A dependent chain keeps
// one load in flight and four chains keep four, so by Little's law a
// thread should do nearly four hops per latency instead of one.

extern "C" __global__ void
chase_interleaved(const unsigned* __restrict__ buf, unsigned* __restrict__ out, unsigned mask, int hops) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a = (4 * t + 0) * 2654435761u & mask, b = (4 * t + 1) * 2654435761u & mask;
    unsigned c = (4 * t + 2) * 2654435761u & mask, d = (4 * t + 3) * 2654435761u & mask;
#pragma unroll 1
    for (int h = 0; h < hops; ++h) {
        a = hop(buf, a, h, mask);
        b = hop(buf, b, h, mask);
        c = hop(buf, c, h, mask);
        d = hop(buf, d, h, mask);
    }
    out[4 * t + 0] = a; out[4 * t + 1] = b; out[4 * t + 2] = c; out[4 * t + 3] = d;
}

// The SASS (captures/05_inter_sass.json): 45 rows, the same 4
// LDG.E.CONSTANT, now in one loop body, where the four address computations
// and the four loads issue before the first add.
//
// The time. `bench_pair {a: {function: "chase_serial", shape: "l1"}, b:
// {function: "chase_interleaved", shape: "l1"}, outputs: "same", bench:
// {benchtime: 0.3, l2_start: "warm"}}` times both chases in one dispatch on
// one board, in ABBA rounds (A B B A ...), so the board's own speed and
// clocks cancel out of the delta. With outputs "same" it also holds the
// interleaved chase's output to the serial one's: the same chains, the
// same final indices. The same pair runs at shape "l2", and at shape
// "dram" with the plans' own full-clean bench (captures/06_l1_pair.json,
// 07_l2_pair.json, 08_dram_pair.json). The times, rounded to the us:
//
//     L1      366 us -> 131 us   2.79 times   FASTER (-64.2%)
//     L2     1268 us -> 341 us   3.72 times   FASTER (-73.1%)
//     DRAM    729 us -> 206 us   3.54 times   FASTER (-71.8%)
//
// The noise band is the spread of each pair's own rounds: 0.06% at L1,
// 0.03% at L2 and 0.07% at DRAM. Because both kernels ran on one board,
// interleaved, the board's speed and the launch-to-launch drift cancel, and
// a gap of a fraction of a percent would get a call here.
//
// Why it works, in the Timeline. `ktime {function: "chase_interleaved",
// shape: "dram", quick: true, summary_only: true}`
// (captures/09_inter_ktime_dram.json) puts four wait points one row apart,
// each the add of one chain waiting for its load (medians, rounded to the
// cycle):
//
//     first add (0x1d0)    633 cy exposed   652 from its load's issue
//     second add (0x1e0)    10 cy exposed   686, of which 648 hidden
//     third add (0x1f0)      0 cy exposed   687, of which 684 hidden
//     fourth add (0x200)     1 cy exposed   697, of which 686 hidden
//
// Only the first load is waited for in full. The other three were in
// flight at the same time, so they arrive while the warp waits for the
// first, and ktime counts their latency as hidden under other work. A warp
// lives about 405,000 cycles for 512 rounds, 791 cycles a round of four
// hops, where the serial chase took 699 cycles for one. At L1 the loop's
// own instructions are the bigger share of a hop, and four chains bring
// four times as many of them a round, so the gain there is 2.79 times and
// not 4.
//
// The general rule: when the work is a chain, the only parallelism is
// across chains. Real code gets it from more threads (a warp of 32 lanes is
// 32 chains), more warps per SM, or several independent lookups per thread
// (batched probes, several trees walked at once, the next block-table entry
// prefetched).
//
// A trap in timing a chase. `bench {l2_start: "warm"}` runs the kernel
// once, untimed, before each timed launch, and a chase replays exactly the
// same addresses. 58 threads x 4 chains x 512 hops touch at most 118,784
// sectors of the 256 MB table, under 4 MB, so the untimed launch leaves
// every one of them in the L2. The serial DRAM chase timed warm takes about
// 332 us instead of the 729 us it took from a full-clean L2 in the DRAM
// pair (captures/10_serial_dram_warm.json): it measured the L2, not DRAM.
// For a DRAM number, keep the full-clean default, which fills the L2 with
// other data before every timed launch.

// ============================================================================
// 3. A conv1d tile loop: load, wait, compute
// ============================================================================
//
// Every Mamba block runs a causal depthwise conv1d of width 4 along the
// sequence before its selective scan: each output sees its own time step
// and the 3 before it, never the future, and SiLU follows. That is 4 FMAs
// per output over a large tensor, so the kernel streams. Staging a tile in
// shared memory lets one 16-byte load feed 4 outputs, because each input
// is used by 4 time steps, and the 3-step halo before each tile is the
// causal part (zeros before t = 0).
//
// The classic loop loads a tile with LDG.E.128 into registers, stores it
// with STS.128 into shared memory, waits at a barrier (BAR.SYNC), computes
// from shared memory, and waits at a second barrier before the next tile
// overwrites it. load_plain issues all three of a thread's loads before its
// first store, so three loads are in flight at once. But a store cannot
// issue until its load returns, so every tile starts with a full memory
// latency during which this CTA computes nothing.

// Tile row r holds x[t0 - 3 + r]. All of a thread's loads go first, then
// the stores.
__device__ __forceinline__ void load_plain(float (*s)[DC], const float* xb, int t0, int D) {
    float4 v[(CHUNKS + NT - 1) / NT];
#pragma unroll
    for (int k = 0; k < (CHUNKS + NT - 1) / NT; ++k) {
        const int i = threadIdx.x + k * NT, c = i % (DC / 4) * 4, t = t0 - (KW - 1) + i / (DC / 4);
        v[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < CHUNKS && t >= 0) v[k] = *(const float4*)(xb + (size_t)t * D + c);
    }
#pragma unroll
    for (int k = 0; k < (CHUNKS + NT - 1) / NT; ++k) {
        const int i = threadIdx.x + k * NT;
        if (i < CHUNKS) *(float4*)&s[i / (DC / 4)][i % (DC / 4) * 4] = v[k];
    }
}

extern "C" __global__ void __launch_bounds__(NT)
conv1d_plain(const float* __restrict__ x, const float4* __restrict__ w4, const float* __restrict__ bias,
             float* __restrict__ y, int L, int D, int steps) {
    __shared__ __align__(16) float s[ROWS][DC];             // one stage, 8960 bytes
    const int d0 = blockIdx.x * DC, c = threadIdx.x % DC;
    const float4 w = w4[d0 + c];                            // w[d][0..3]
    const float b = bias[d0 + c];
    const float* xb = x + (size_t)blockIdx.z * L * D + d0;
    float* yd = y + (size_t)blockIdx.z * L * D + d0 + c;
    const int tbeg = blockIdx.y * steps, ntiles = steps / TT;
    for (int i = 0; i < ntiles; ++i) {
        load_plain(s, xb, tbeg + i * TT, D);
        __syncthreads();                                    // every thread's part of the tile is in
        conv_tile(s, yd, tbeg + i * TT, D, w, b);
        __syncthreads();                                    // done reading before the next tile lands
    }
}

// The SASS (captures/11_plain_sass.json): 259 rows. Four LDG.E.128.CONSTANT
// (the tile's three chunks and the weights w4) and one LDG.E.CONSTANT (the
// bias), the three STS.128 that put the chunks into shared memory, and the
// two BAR.SYNC.DEFER_BLOCKING barriers. In the source pane, click
// load_plain's load line: its three predicated loads light up, and then its
// store line and the three stores.
//
// Two shapes, two different situations. At shape check the grid is 192
// CTAs, 3 or 4 on each of the 58 SMs. At shape serial each CTA walks the
// whole sequence, 64 tiles, so there are 24 CTAs and at most one on an SM.
// Section 4 times the plain loop against cp.async at both shapes, one pair
// each: the plain loop takes about 53 us at check from a full-clean L2 and
// about 43 us at serial from a warm one (captures/13_check_pair.json, 14_serial_pair.json).

// ============================================================================
// 4. cp.async: the next tile flies while this one computes
// ============================================================================
//
// cp.async (sm_80 and newer) copies from global to shared memory without
// passing through registers, and the thread does not wait for it. In SASS:
//
//   cp.async.cg.shared.global [s], [g], 16, n    LDGSTS.E.BYPASS.128
//   cp.async.commit_group                        LDGDEPBAR
//   cp.async.wait_group 1                        DEPBAR.LE SB0, 0x1
//
// .cg (BYPASS in SASS) caches the data in the L2 but not in the L1.
// commit_group closes a group of copies, and wait_group 1 waits until at
// most one group, the newest, is still in flight. The last operand n is how
// many bytes to really copy, and n = 0 writes 16 zero bytes, so the causal
// padding needs no branch.
//
// With two stages of shared memory the loop becomes: start the copies of
// tile i + 1 into the other stage, wait for tile i (started one iteration
// ago), compute tile i. The load of the next tile overlaps the compute of
// this one. The price is twice the shared memory and more instructions.

// 16 bytes from global to shared memory with no register in between.
// bytes = 0 writes 16 zero bytes instead: the causal padding before t = 0.
__device__ __forceinline__ void cp_async16(float* smem, const float* gmem, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_u32(smem)), "l"(gmem), "r"(bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_async_wait_1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }

__device__ __forceinline__ void load_async(float (*s)[DC], const float* xb, int t0, int D) {
#pragma unroll
    for (int k = 0; k < (CHUNKS + NT - 1) / NT; ++k) {
        const int i = threadIdx.x + k * NT, r = i / (DC / 4), c = i % (DC / 4) * 4, t = t0 - (KW - 1) + r;
        if (i < CHUNKS) cp_async16(&s[r][c], xb + (size_t)max(t, 0) * D + c, t >= 0 ? 16 : 0);
    }
}

extern "C" __global__ void __launch_bounds__(NT)
conv1d_cp_async(const float* __restrict__ x, const float4* __restrict__ w4, const float* __restrict__ bias,
                float* __restrict__ y, int L, int D, int steps) {
    __shared__ __align__(16) float s[2][ROWS][DC];          // two stages, 2 x 8960 bytes
    const int d0 = blockIdx.x * DC, c = threadIdx.x % DC;
    const float4 w = w4[d0 + c];
    const float b = bias[d0 + c];
    const float* xb = x + (size_t)blockIdx.z * L * D + d0;
    float* yd = y + (size_t)blockIdx.z * L * D + d0 + c;
    const int tbeg = blockIdx.y * steps, ntiles = steps / TT;
    load_async(s[0], xb, tbeg, D);                          // prologue: tile 0 in flight
    cp_async_commit();
    for (int i = 0; i < ntiles; ++i) {
        if (i + 1 < ntiles) load_async(s[(i + 1) & 1], xb, tbeg + (i + 1) * TT, D);
        cp_async_commit();                                  // one group per tile (the last one empty)
        cp_async_wait_1();                                  // all but the newest group: tile i landed
        __syncthreads();                                    // ... every thread's part of it
        conv_tile(s[i & 1], yd, tbeg + i * TT, D, w, b);
        __syncthreads();                                    // stage i & 1 is free for tile i + 2
    }
}

// The SASS (captures/12_async_sass.json): 360 rows against the plain
// loop's 259, with 6 LDGSTS.E.BYPASS.128 (three in the prologue, three in
// the loop), 2 LDGDEPBAR (the two commits), 1 DEPBAR.LE (the wait) and the
// same 2 barriers. The tile's LDG.E.128 and STS.128 are gone. Most of the
// extra rows are address math for the six copies. In SASS the zero fill is
// the LDGSTS's last operand, a predicate (`@!P0 LDGSTS.E.BYPASS.128
// [R27], [R30.64], P3`, as ktime's capture below names it), so it needs no
// branch.
//
// Both shapes, each one `bench_pair {a: {function: "conv1d_plain", shape:
// "check"}, b: {function: "conv1d_cp_async", shape: "check"}, outputs:
// "same"}` with the plans' full-clean bench, and the same at shape
// "serial" with bench {benchtime: 0.3, l2_start: "warm"}. outputs "same"
// holds the pipeline's whole output to the plain loop's, which must match
// bit for bit because both kernels call conv_tile:
//
//     check, full-clean   53.2 us -> 54.3 us   PARITY (+5.6%, noise 16.7%)
//     serial, warm        43.0 us -> 32.3 us   FASTER (-25.4%, noise 0.3%),
//                                              1.33 times
//
// (captures/13_check_pair.json, 14_serial_pair.json). On the normal grid the
// pipeline buys nothing: its median is 1.9% higher, and the pair's delta, the
// mean of the paired rounds' differences, is +5.6%, but those rounds spread by
// 16.7%, so the pair calls PARITY and no difference can be read from it. With
// one CTA per SM it buys 1.33 times, against a noise band of 0.3%.
//
// Where the warps wait. `ktime {function: "conv1d_plain", shape: "serial",
// l2_start: "warm", quick: true, summary_only: true, register_mode:
// "lower-occupancy"}`, and the same for conv1d_cp_async
// (captures/15_plain_ktime.json, 16_async_ktime.json). ktime needs free
// registers for its time stamps, and lower-occupancy lets it add some even
// if fewer CTAs then fit an SM. At shape serial an SM holds one CTA either
// way, so the times are unchanged, but do not trust a ktime of the normal
// grid taken in that mode.
//
//   - A plain warp lives about 84,900 cycles, 1,327 a tile. In the last
//     tile, the first STS.128 (0x720) waits a median 363 cycles for its
//     LDG.E.128, the second 57 and the third 0, because their loads were in
//     flight together. Every tile pays that first wait, and while it lasts
//     no warp on the SM has anything else to do.
//   - A cp.async warp lives about 61,300 cycles, 958 a tile. No row waits
//     on a load for long. The first barrier, the one after the wait for the
//     tile (0xdb0), waits a median 29 cycles, so the tile was already there
//     when the warp asked for it, and the biggest wait is the barrier at the
//     end of the loop (0x1650), 48 cycles.
//
// 1,327 / 958 = 1.39, close to the pair's 1.33. The wait did not get
// shorter. It got covered, because the load of tile i + 1 runs under the
// compute of tile i.
//
// Why the normal grid gains nothing. A memory latency is hidden when
// something else runs while it is outstanding, and that something can come
// from two places: later work of the same warp (what the pipeline creates)
// or other warps on the SM (occupancy). At shape check each SM holds 3 or 4
// CTAs, and they do not load at the same moment. While one waits for its
// tile, another computes, so the SM always has work, and occupancy already
// hides what the pipeline was built to hide. There both kernels also move
// x at the DRAM's pace: 12.6 MB read in about 53 us is 236 GB/s, 79% of
// the roof (lesson 01-01), and once memory is the
// bottleneck nothing a warp does differently helps.
//
// So cp.async is for kernels that cannot rely on occupancy: a GEMM or
// attention tile that fills most of shared memory (one CTA per SM), a
// register-heavy kernel, or a launch with too few CTAs (small batches,
// decode). That is why Ampere GEMM kernels stage their tiles through
// multi-stage cp.async pipelines (CUTLASS calls them "multistage"). From
// sm_90 on, TMA copies a whole tile from one thread and an mbarrier counts
// its bytes (lesson 04-01), but the stage-and-wait structure is the same.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Walk the DRAM table with a full warp: shape "dram_warp" (block = 32).
//   One LDG now carries 32 random addresses and the warp waits for the
//   slowest, so expect the wait to grow, and four chains a thread to buy
//   far less than in section 2. With 58 x 32 x 4 = 7,424 lookups in flight
//   the memory system queues, and more loads in flight only lengthen the
//   queue. Latency hiding works until a throughput roof is reached.
// - Find the L2's edge: set words to 4194304, 8388608 and 16777216 (16, 32
//   and 64 MB; mask needs a power of two). Expect about the L2 latency while
//   the table fits the 48 MB L2, then a climb toward the DRAM figure as a
//   random hop misses with probability about 1 - 48 MB / size.
// - Skip L1: give hop() an `ld.global.cg` load (inline PTX) and run shape
//   "l1". .cg caches in L2 only, so the L1 latency should become the L2's.
// - Eight chains: add four more to chase_interleaved. Expect DRAM to gain
//   again, because more loads are in flight, and L1 to gain much less,
//   because the loop's own instructions are the limit there.
// - Serialize the plain loads: put load_plain's load and store under one
//   `if (i < CHUNKS && t >= 0) { ... }`, as most first drafts do. ptxas then
//   emits LDG, STS, LDG, STS, LDG, STS, each store waiting for its own load,
//   and the plain loop pays three latencies a tile. cp.async cannot fall
//   into this, because an LDGSTS never waits.
// - Squeeze occupancy: run the check shape with shmem: 30000 (dynamic shared
//   memory the kernels do not use) and remember: false, so the override is
//   not stored as the kernel's launch. Fewer CTAs fit an SM, so expect
//   cp.async to pull ahead.
// - Three stages: s[3], wait_group 2, and tile i + 2 in flight. Where the
//   wait already finds its data, expect little gain. A third stage pays when
//   a tile's compute is shorter than the load latency.
// - Add [shapes.half] with steps = 512 (96 CTAs, fewer than 2 an SM). Expect
//   a gain between the normal grid's and the serial shape's.
