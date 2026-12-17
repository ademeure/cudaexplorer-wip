// LESSON 02-02: Where values live: registers, local memory and shared-memory banks.
// GPU: L4 (sm_89). Plans: topk_local.toml, topk_regs.toml (each with a check
// plan, @check), transpose_plain.toml, transpose_padded.toml and
// transpose_swizzled.toml.
//
// A value lives in a register, in local memory or in shared memory, and the
// choice is worth a factor of several in time. Registers have no addresses,
// so an array that the code indexes at run time cannot live in them. It
// goes to local memory, which is private to the thread but sits in device
// memory behind the caches. The first two sections find such an array with
// the build reply and the SASS, move it into registers, and measure what
// that buys from DRAM and from L2. Shared memory does have addresses, but it
// is split into 32 banks, and a warp whose lanes hit one bank is served one
// lane at a time. The next three sections read the addresses a transpose
// uses straight from the SASS trace, fix the conflict twice, and show when
// the conflict costs time and when DRAM hides it.
//
// Sections:
//   1. An array indexed at run time. A per-thread top 8 kept in a small
//      array whose index moves at run time, so the array lives in local
//      memory, and the build reply says so.
//   2. The same array in registers. Compile-time indices only, and what the
//      registers buy from DRAM and from L2.
//   3. A 32-way bank conflict. An NCHW to NHWC transpose through a plain
//      [32][32] shared tile, and the addresses its column reads use.
//   4. Padding. One extra column per row spreads the column over 32 banks.
//   5. An XOR swizzle. The same 32 banks with no wasted byte, and what the
//      conflict costs warm and cold.
//   6. Try it. Edits, and what the tools should say about each one.
//
// Every measured number below is in captures/ beside this file, recorded
// on an L4, and captures/index.json lists each call. To run the steps
// yourself, open the project "CUDA performance case studies" in CUDA Explorer
// and pick the target 02-02_registers_banks, or run
// `python3 ../lessons/install.py --root . --mcp URL --only 02-02 --check`
// from the case studies directory.

#include "common/case_studies.cuh"

// ============================================================================
// 1. An array indexed at run time
// ============================================================================
//
// Top-k sampling, beam search and k-nearest-neighbour search all ask for the
// k largest of many values. A common GPU shape: each thread scans a strided
// slice of the logits and keeps its own top 8 in a tiny sorted array, and a
// second pass merges the per-thread lists. The inner step, "insert v into a
// sorted array of 8", is where this section and the next one live.
// topk_local writes the insertion the way you would on a CPU: walk down
// from the end while the slot above holds a smaller value.

#define K 8                                    // keep the 8 largest

extern "C" __global__ void __launch_bounds__(256)
topk_local(const float* __restrict__ x, float* __restrict__ top, int chunk) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x, T = gridDim.x * blockDim.x;
    float best[K];                             // sorted, largest first
#pragma unroll
    for (int j = 0; j < K; ++j) best[j] = -INFINITY;
#pragma unroll 1                               // one copy of the loop body
    for (int i = 0; i < chunk; ++i) {
        const float v = x[(size_t)i * T + t];
        if (v > best[K - 1]) {                 // it makes the top 8: insert it
            int j = K - 1;
            while (j > 0 && best[j - 1] < v) { best[j] = best[j - 1]; --j; }  // j moves at run time
            best[j] = v;
        }
    }
#pragma unroll
    for (int j = 0; j < K; ++j) top[t * K + j] = best[j];
}

// What the tools show
//
// The build reply flags the array before anything runs (the project_build
// step, captures/01_build.json). topk_local has stack_bytes 32, a 32-byte
// frame per thread, and its local_mem row says kind "arrays" (an array the
// compiler put in memory, as opposed to spilled registers), 11 LDL and 12
// STL rows, dyn 1, and a note that names the dynamic index, the line
// `best[j] = v;`. Its top list puts the while line first, with 6 LDL and 7
// STL rows. topk_regs, from the same file, has stack_bytes 0 and local_mem
// "none". A nonzero stack with kind "arrays" and a dyn count is the early
// warning: an array is on the stack because of an index.
//
// Why memory? A register is named inside the instruction's encoding (R17),
// so no instruction can pick "register number j" at run time. An array stays
// in registers only if every index into it is a constant after unrolling.
// The while loop moves j at run time, so ptxas puts best[] in local memory,
// a per-thread frame that LDL reads and STL writes. "Local" means private to
// the thread, not close to it. It is ordinary device memory, cached in L1
// and L2, laid out so that the 32 lanes of a warp that touch the same
// element hit neighbouring words.
//
// sass_range counts topk_local's 101 rows (captures/02_topk_local_sass.json):
// 6 LDL, 5 LDL.64, 8 STL and 4 STL.64. sass_provenance by line says which
// source line owns them (captures/03_topk_local_lines.txt). The while line
// owns 36 rows, 6 LDL and 7 STL among them, because ptxas unrolled it into
// up to 7 steps of load, compare, branch and store, each waiting for the
// load before it. The line that sets -INFINITY owns the 4 STL.64, the output
// loop owns 4 LDL.64, and the test `v > best[K - 1]` owns one LDL.64, which
// loads best[6] and best[7] for every logit before the test can run.
// Clicking the while line in the source pane lights its rows in the SASS
// pane.
//
// The check plan (topk_local@check.toml) judges all 512 outputs of 64
// threads exactly against NumPy's sort of the same input, and it passes
// (captures/04_topk_local_check.json).

// ============================================================================
// 2. The same array in registers
// ============================================================================
//
// topk_regs inserts with compile-time indices only. For each slot j, one
// compare and two selects pass v down the list: the larger value stays and
// the smaller one moves on. After unrolling every index is a constant, so
// best[] is 8 registers. The price is that every insertion runs all 8 steps,
// since the code cannot stop early without a branch per slot.

extern "C" __global__ void __launch_bounds__(256)
topk_regs(const float* __restrict__ x, float* __restrict__ top, int chunk) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x, T = gridDim.x * blockDim.x;
    float best[K];
#pragma unroll
    for (int j = 0; j < K; ++j) best[j] = -INFINITY;
#pragma unroll 1
    for (int i = 0; i < chunk; ++i) {
        float v = x[(size_t)i * T + t];
        if (v > best[K - 1]) {
#pragma unroll
            for (int j = 0; j < K; ++j) {      // v sinks to its slot; j is a constant
                const bool up = v > best[j];
                const float keep = up ? v : best[j];
                v = up ? best[j] : v;          // the displaced value moves on down
                best[j] = keep;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < K; ++j) top[t * K + j] = best[j];
}

// What the tools show
//
// topk_regs is 69 rows with no LDL or STL (captures/05_topk_regs_sass.json):
// 9 FSETP.GT.AND and 15 FSEL do the compare-and-select steps, with no
// branch inside an insertion. It uses 24 registers against topk_local's 20
// (captures/01_build.json), and that costs nothing here: at 256 threads per
// CTA both fit 6 CTAs on an SM, the most that the L4's 1536 threads per SM
// allow. Its check plan passes too (captures/06_topk_regs_check.json), and
// at the vocab shape its outputs are identical to topk_local's (same_as,
// captures/08_topk_regs_vocab.json).
//
// The times come from `bench_pair {a: {function: "topk_local"}, b:
// {function: "topk_regs"}, outputs: "same"}`, which times both kernels in
// one dispatch on one board, in ABBA rounds (A B B A ...), so the board's
// own speed cancels out of the delta, and holds topk_regs' outputs to
// topk_local's. It runs at the vocab shape with the plans' bench and at
// shape "l2" with bench {benchtime: 0.3, l2_start: "warm", launches: 20}
// (captures/09_topk_vocab_pair.json, 10_topk_l2_pair.json). The times are
// the pairs' medians, rounded to the microsecond:
//
//     shape and L2 start        topk_local   topk_regs   pair call (noise)
//     vocab (128 MB), swept         665 us       547 us   FASTER, -18.0 % (1.1 %)
//     l2 (16 MB), warm              154 us        28 us   FASTER, -82.1 % (2.6 %)
//
// sol, which only a single run reports, puts the vocab runs at 203 and 250
// GB/s, 68 % and 83 % of the L4's 300 GB/s DRAM roof
// (captures/07_topk_local_vocab.json, 08_topk_regs_vocab.json). "Swept" is the
// bench's default start, l2_start "full-clean", which sweeps the L2 before
// every timed launch. "Warm" is bench {l2_start: "warm", launches: 20}: the
// logits are already in the L2, and each sample times 20 launches back to back,
// so the L4's 1.024 us timer step cannot round the short kernel.
//
// Why the gap depends on where the logits come from: count the local
// traffic. Every logit costs one LDL.64, and a logit that makes the top 8
// costs a chain of dependent load, compare, branch and store steps. For
// random values the i-th logit of a slice makes the top 8 with probability
// 8 / i, so a slice of n logits inserts about 8 (1 + ln(n / 8)) times. That
// is about 25 of 64 at the l2 shape, and about 41 of 512 at the vocab shape.
// At the l2 shape the logits come from L2 and a third of them insert, so the
// kernel is all local-memory latency and runs 5.6 times slower. At the
// vocab shape inserts are rare and DRAM is the limit, yet 18 % is still
// lost. The
// loop is not unrolled, so a warp has one logit load in flight at a time,
// and what keeps DRAM busy is the number of loads in flight per SM. The
// LDL.64 in front of every test adds its latency to every trip of every
// warp, so fewer loads are in flight per microsecond.
//
// The Warp Timeline shows it from one warp (ktime at the l2 shape, warm,
// captures/11_topk_local_ktime.json and 12_topk_regs_ktime.json). A warp of
// topk_local lives a median of about 252,000 cycles and one of topk_regs
// about 40,300, 6.3 times shorter, close to the 5.6 of the times.
// topk_local's top wait is the test at 0x280, a median of about 460 cycles
// on two producers, the logit's LDG and the LDL.64 of best[6] and best[7].
// The next two are compares waiting about 100 cycles each on the
// insertion's LDLs. topk_regs' top wait is its compare waiting about 250
// cycles for the logit, and nothing else comes close.
// Both captures warn that loops "last" kept only each loop point's last
// firing, so the per-point waits are one trip's, while the lifetimes are
// whole. Spending 4 registers to keep 32 bytes per thread out of memory is
// nearly always the right trade, and so is doing more arithmetic (all 8
// steps, every time) to stay in registers. Sorting networks make the same
// trade.

// ============================================================================
// 3. A 32-way bank conflict
// ============================================================================
//
// Convolutions on tensor cores want activations channels-last (NHWC, the C
// values of one pixel next to each other), while many models and loaders
// produce NCHW (one whole H x W image per channel). PyTorch's
// x.to(memory_format=torch.channels_last) is this kernel. For one image it
// is a transpose of a C x (H W) matrix, and global memory wants both the read
// and the write to be contiguous. So each CTA stages a 32 x 32 tile in
// shared memory: it reads rows of NCHW, writes rows of NHWC, and turns the
// corner inside the tile.
//
// Shared memory is 32 banks, each 4 bytes wide, and the word at byte address
// a lives in bank (a / 4) % 32. A warp's access is served in one pass when
// its 32 lanes hit 32 different banks (or the same word). Lanes that hit
// different words of one bank are served one after another, so an n-way
// bank conflict costs n passes. In a plain float tile[32][32] a row is 128
// bytes, exactly 32 banks. Writing row c (lane tx to tile[c][tx]) is
// conflict-free. Reading column p (lane tx from tile[tx][p]) puts lane tx at
// byte 128 tx + 4 p, which is bank p for every lane: 32 passes.

#define TILE 32      // a tile is 32 channels x 32 pixels (C and HW: multiples of 32)
#define ROWS 8       // 32 x 8 threads, so each thread moves 4 elements

extern "C" __global__ void __launch_bounds__(TILE * ROWS)
transpose_plain(const float* __restrict__ x, float* __restrict__ y, int C, int HW) {
    __shared__ float tile[TILE][TILE];                  // 4 KB
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int p0 = blockIdx.x * TILE, c0 = blockIdx.y * TILE, n = blockIdx.z;
    const float* src = x + ((size_t)n * C + c0) * HW + p0;   // NCHW: pixels contiguous
    float* dst = y + ((size_t)n * HW + p0) * C + c0;         // NHWC: channels contiguous
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS) {
        const int c = ty + j;                           // row c = a channel, lane tx = a pixel
        tile[c][tx] = src[(size_t)c * HW + tx];         // STS: a row of the tile
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS) {
        const int p = ty + j;                           // row p = a pixel, lane tx = a channel
        dst[(size_t)p * C + tx] = tile[tx][p];          // LDS: a column of the tile
    }
}

// What the tools show
//
// The listing shows the corner (captures/13_plain_sass.txt). The four row
// writes are STS [R19.X4] and the same address plus 0x400, 0x800 and 0xc00,
// which are 8, 16 and 24 rows further. The four column reads are LDS R11,
// [R12.X4] and the same address plus 0x20, 0x40 and 0x60, which are 8, 16
// and 24 columns further. R19 and R12 hold word indices, and .X4 scales them
// to bytes. Between them sits the BAR.SYNC of __syncthreads.
//
// The SASS trace records every register a warp writes, so it can read the
// address registers themselves. `sass_trace {function: "transpose_plain",
// rows: [34, 37], as: "u32", format: "table"}` keeps rows 34 to 36 of warp
// 0 and prints the values as unsigned numbers (captures/14_plain_trace.json).
// A table shows 8 lanes at a time, which is enough to see the pattern:
//
//     row 34  IMAD R19, R11, 0x20, R10   0   1   2   3 ...   lane L: L
//     row 36  LEA R12, R10, R11, 0x5     0  32  64  96 ...   lane L: 32 L
//
// The store address of lane L is word L, in bank L, so the row write takes
// one pass. The load address is word 32 L, and (32 L) % 32 is 0, so all 32
// lanes read bank 0, one after another: a 32-way conflict on every LDS.
//
// The Warp Timeline agrees (ktime, warm, captures/22_plain_ktime.json). The
// first STG waits a median of about 450 cycles for the first LDS, and a warp
// lives a median of about 7,000 cycles. One warp's 32 passes take only 32
// cycles, so most of that wait is a queue, because the reads of every other
// warp on the SM line up for the same shared memory. The top wait, a median
// of about 710 cycles, is the first STS waiting for the global load of x.
// In the swizzled kernel no measured wait reaches 15 cycles (section 5), which
// suggests that the conflicting reads also hold up the global loads queued
// behind them in the SM's memory pipeline.

// ============================================================================
// 4. Padding
// ============================================================================
//
// The textbook fix adds one unused column: tile[32][33]. A row is now 132
// bytes, so element [tx][p] sits at byte 132 tx + 4 p, in bank (33 tx + p)
// % 32 = (tx + p) % 32. As tx runs over 0..31 that is 32 different banks, so
// the column read takes one pass, and the row writes stay conflict-free. The
// cost is 128 bytes of shared memory per tile, and an odd row pitch.

extern "C" __global__ void __launch_bounds__(TILE * ROWS)
transpose_padded(const float* __restrict__ x, float* __restrict__ y, int C, int HW) {
    __shared__ float tile[TILE][TILE + 1];              // 4.125 KB: one pad word per row
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int p0 = blockIdx.x * TILE, c0 = blockIdx.y * TILE, n = blockIdx.z;
    const float* src = x + ((size_t)n * C + c0) * HW + p0;
    float* dst = y + ((size_t)n * HW + p0) * C + c0;
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS) {
        const int c = ty + j;
        tile[c][tx] = src[(size_t)c * HW + tx];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS) {
        const int p = ty + j;
        dst[(size_t)p * C + tx] = tile[tx][p];
    }
}

// What the tools show
//
// The same rows of the padded kernel (captures/15_padded_trace.json) hold
// the store index L and the load index 33 L, because row 36 is now IMAD
// R12, R10, 0x21, R11, a multiply by 33 instead of a shift by 5. Bank
// (33 L) % 32 is L, so the 32 lanes read 32 banks in one pass.
//
// Timed from a warm L2 with 20 launches per sample (the plans' bench) in
// `bench_pair {a: {function: "transpose_plain"}, b: {function:
// "transpose_padded"}, outputs: "same"}`, both in one dispatch on one
// board, the plain tile takes 18.7 us and the padded one 7.5 us, the padded
// tile's output is the plain one's, and the pair calls the padded tile
// FASTER by 60.0 %, against a noise band of 0.2 %
// (captures/18_padded_warm_pair.json). One pad word per row makes the
// transpose 2.5 times as fast. The build reply's shared_bytes
// goes from 4096 to 4224 (captures/01_build.json).

// ============================================================================
// 5. An XOR swizzle
// ============================================================================
//
// The swizzle keeps [32][32] and moves the data instead: logical column c of
// row r is stored at physical column c ^ r. A row still holds a permutation
// of 0..31, so the row writes stay conflict-free. Reading logical column p,
// lane tx touches physical column p ^ tx, and as tx runs over 0..31 so does
// p ^ tx, so the read hits 32 banks in one pass. XOR is its own inverse, so
// the reader uses the same formula as the writer. No byte is wasted, and the
// tile stays 4 KB.

extern "C" __global__ void __launch_bounds__(TILE * ROWS)
transpose_swizzled(const float* __restrict__ x, float* __restrict__ y, int C, int HW) {
    __shared__ float tile[TILE][TILE];                  // 4 KB, no padding
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int p0 = blockIdx.x * TILE, c0 = blockIdx.y * TILE, n = blockIdx.z;
    const float* src = x + ((size_t)n * C + c0) * HW + p0;
    float* dst = y + ((size_t)n * HW + p0) * C + c0;
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS) {
        const int c = ty + j;
        tile[c][tx ^ c] = src[(size_t)c * HW + tx];     // column tx of row c, swizzled
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS) {
        const int p = ty + j;
        dst[(size_t)p * C + tx] = tile[tx][p ^ tx];     // column p of row tx, swizzled
    }
}

// What the tools show
//
// The swizzle costs instructions, not bytes. sass_range counts 81 rows with
// 4 LOP3.LUT, the XORs, where the plain listing has 66
// (captures/16_swizzled_sass.json, captures/13_plain_sass.txt). Each LDS now
// has its own address register, because an XOR cannot be folded into an
// immediate offset (the swizzled kernel's ktime capture quotes LDS R23, [R22]
// and LDS R21, [R18]). In the trace (captures/17_swizzled_trace.json) row 44 is
// the first store's address and row 45 the first load's, both in bytes:
//
//     row 44  LEA R7, R13, R14, 0x2      0    4    8   12 ...   lane L: 4 L
//     row 45  IMAD R16, R13, 0x4, R22    0  132  264  396 ...   lane L: 132 L
//
// Byte 132 L is word 33 L, so bank L again: the banks of the padded tile, with
// no pad word. The time is the padded tile's too. Warm, the swizzled tile takes
// about 7.6 us against the plain tile's 18.7 us, FASTER by 59.6 %
// (captures/19_swizzled_warm_pair.json). Against the padded tile it is not
// quite a tie: the pair calls the swizzle SLOWER by 1.1 %, about 0.08 us a
// launch, against a noise band of 0.6 %
// (captures/20_swizzled_padded_pair.json). That is about what its four XORs and
// the extra address register per LDS should cost. Two separate runs could not
// see it, because a ledger's noise floor across runs is 2 % or more, while a
// pair interleaves both kernels on one board. In the Warp Timeline no STG waits
// more than a median of about 13 cycles for its LDS (the plain tile's first one
// waited about 450), those waits are the top ones, and a warp lives about 2,700
// cycles instead of about 7,000 (captures/23_swizzled_ktime.json).
//
// Now start cold. With bench {benchtime: 0.3, l2_start: "full-clean"} on
// the same plain-against-swizzled pair, the L2 is swept before every timed
// launch, so x comes from DRAM: about 31.7 us for the plain tile and 29.7
// us for the swizzled one, FASTER by 5.8 % with a noise of 3.2 %
// (captures/21_swizzled_cold_pair.json). The conflict is the same, but the
// gain fell from 2.5 times to 1.07 times.
//
// Why: a bank conflict is a throughput limit of the SM's shared memory, not
// a latency. Count the passes. A CTA reads its tile with 32 LDS (8 warps
// times 4), which is 32 passes without a conflict and 32 x 32 = 1,024 with
// it. The grid is 98 x 2 x 8 = 1,568 CTAs over the L4's 58 SMs, about 27 per
// SM, so the plain kernel asks each SM's shared memory for about 27 x 1,056
// = 28,500 passes, its 32 store passes per CTA included. At about 2 GHz (the
// L4's boost clock) that is 14 us, most of the plain kernel's 18.7 us, while
// the swizzled kernel needs 27 x 64 = 1,728 passes, under 1 us. From a swept
// L2 the 6.4 MB input arrives at DRAM speed, 21 us at 300 GB/s for the reads
// alone, and the bank passes run while other warps wait for DRAM, so only 2
// us of them show. The conflict is there in every run; whether it costs
// time depends on which resource is the bottleneck. If the layer before had
// just written x, it would still be in L2, and the warm numbers would apply.
//
// Padding or swizzle? Here padding is about 1 % faster, which is the swizzle's
// few extra instructions, and both remove the conflict. Padding needs a layout
// you control byte by byte, and its odd row pitch breaks 16-byte vector
// accesses. The hardware's tensor-core paths use the swizzle at 16-byte
// granularity. With CU_TENSOR_MAP_SWIZZLE_128B the TMA XORs the 16-byte chunk
// index within a 128-byte row with the row index modulo 8 on the way in, and
// the reader applies the same XOR to its address, so an ldmatrix of 8 rows is
// conflict-free. demos/tutorial/tma_ring uses it.

// ============================================================================
// 6. Try it
// ============================================================================
//
// - Keep the top 32 instead of 8 (#define K 32). Rebuild and read the build
//   reply: topk_regs' registers and live_peak should rise with 32 slots in
//   registers, and topk_local's stack_bytes should become 128.
// - Remove the two `#pragma unroll 1` lines. ptxas then unrolls the outer
//   loop, both kernels get more loads in flight, and topk_local grows to
//   about three times its rows. Expect the vocab gap to shrink.
// - Raise chunk at the l2 shape (the plan's [shapes.l2]). Inserts get rarer,
//   8 (1 + ln(n / 8)) of n, so the warm gap should shrink too.
// - Half a swizzle: `tile[c][tx ^ (c & 7)]` and `tile[tx][p ^ (tx & 7)]`.
//   Lanes L, L + 8, L + 16 and L + 24 now share a bank, a 4-way conflict.
//   The load addresses in the trace should fall in only 8 banks, and the warm
//   time should fall between the plain and the swizzled tile.
// - Move 16 bytes per lane through the padded tile (float4). A row starts at
//   byte 132 r, which is not a multiple of 16, so the vector access faults
//   with a misaligned address. Swizzle in 16-byte units instead (XOR the
//   float4 index, not the float index) and every access stays aligned.
// - Time the plain and the swizzled tile at shape "big" (51 MB each way)
//   from a swept L2. Predict the pair's call first: DRAM, not shared
//   memory, is the roof there.
