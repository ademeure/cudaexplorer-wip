// LESSON 05-03: Instances and the block trace, from an unrolled block to the firing that went wrong.
// GPU: RTX PRO 6000 (sm_120a). Plans: masked_avg4_cuda.toml,
// masked_avg4_sass.toml, masked_avg4_guarded.toml, row_lse_cuda.toml,
// row_lse_sass.toml, row_lse_bug.toml.
//
// You write a __sass__ block once, but the compiler may copy it, as
// `#pragma unroll` does, and a block inside a loop fires once per trip.
// This lesson shows how CUDA Explorer binds and patches every compiled copy of
// a block (an instance) with that copy's own registers, why a block can be
// right and still slow, and how the block trace checks a block against its
// else clause firing by firing, until it names the first value that went
// wrong. Lesson 05-01 introduced the block trace on one FFMA. Here it earns
// its keep.
//
// Sections:
//   1. One block, four copies. A masked moving average whose tap is a block
//      in an unrolled loop, so it compiles four times, and a second block
//      that takes the first one's result.
//   2. Right, but slower. Why the SASS version takes half again the CUDA
//      kernel's time, and a third kernel that loads first and guards rows
//      instead of branching, which wins the time back.
//   3. Checking every copy with the block trace. One firing per point by
//      default, which is a partial check, and every firing with `iters`.
//   4. Finding the firing that went wrong. An online softmax whose block
//      has one sign flipped: the run says that it is wrong, and the block
//      trace says where and why.
//   5. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer and
// pick the target 05-03_instances_and_block_trace, or run
// `python3 install.py --mcp URL --only 05-03 --check` from the lessons
// directory.

#include "common/lessons.cuh"

// Sections 1 and 2 share these two helpers, and their else clauses call
// them, so all three moving-average kernels compute exactly the same thing.

// One tap of the average. A padded sample (mask 0) does not count.
__device__ __forceinline__ void tap(float& acc, float& wsum, float xv, int mk, float wk) {
    if (mk != 0) {
        acc = fmaf(xv, wk, acc);
        wsum = __fadd_rn(wsum, wk);
    }
}

// acc / wsum, or 0 when every tap was padding.
__device__ __forceinline__ float ratio(float acc, float wsum) {
    return wsum == 0.0f ? 0.0f : __fmul_rn(acc, rcp_approx(wsum));
}

// ============================================================================
// 1. One block, four copies
// ============================================================================
//
// A 4-tap weighted moving average that skips padding:
// y[i] = sum_k m w[k] x[i+k] / sum_k m w[k], where the mask m[i+k] is 0 for
// a padded sample, and y is 0 when all four taps are padding. The plans use
// the weights 0.4, 0.3, 0.2 and 0.1 over a million outputs, and about a
// quarter of the samples are padding. masked_avg4_cuda is the CUDA kernel
// that the SASS versions must match.

extern "C" __global__ void masked_avg4_cuda(const float* __restrict__ x, const int* __restrict__ m,
                                            const float* __restrict__ w, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f, wsum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) tap(acc, wsum, x[i + k], m[i + k], w[k]);
    y[i] = ratio(acc, wsum);
}

// masked_avg4_sass holds two blocks. Block 0 is one tap: if the sample is
// padding, it branches to the block's end, and otherwise it adds w x to acc
// and w to wsum. It sits in a loop of four that `#pragma unroll` flattens,
// so the compiler copies it four times. Block 1 divides, r = acc * rcp(wsum).
// acc and wsum travel from block 0 (where they are inout) to block 1 (where
// they are in) through plain CUDA variables. Blocks are numbered over the
// whole file in source order, from 0.
extern "C" __global__ void masked_avg4_sass(const float* __restrict__ x, const int* __restrict__ m,
                                            const float* __restrict__ w, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f, wsum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float xv = x[i + k];
        const int mk = m[i + k];
        const float wk = w[k];
        __sass__(inout(acc), inout(wsum), in(xv), in(mk), in(wk)) {
            ISETP.EQ.AND VP_pad, PT, $mk, RZ, PT  // padding?
            @VP_pad BRA next                      // ... then this tap does not count
            FFMA $acc, $xv, $wk, $acc             // acc += w x
            FADD $wsum, $wsum, $wk                // wsum += w
          next:
        } else {
            tap(acc, wsum, xv, mk, wk);
        }
    }
    float r;
    __sass__(in(acc), in(wsum), out(r)) {
        MUFU.RCP V_rcp, $wsum
        FMUL $r, $acc, V_rcp                      // r = acc / wsum
        FSETP.EQ.AND VP_empty, PT, $wsum, RZ, PT  // every tap was padding:
        @VP_empty MOV $r, RZ                      //   r = 0
    } else {
        r = ratio(acc, wsum);
    }
    y[i] = r;
}

// The instances list
//
// `inline_sass {function: "masked_avg4_sass", dry_run: true}`
// (captures/01_avg_bind.json) reports 5 blocks in the file and five
// instances in this function. An instance is one compiled copy of a block.
// Its `block` is the block's number in the file and its `index` is the
// copy's number. Each copy is matched, bound and patched on its own, with
// the registers ptxas gave that copy:
//
//     block  index   xv    mk    wk    acc   wsum
//       0      0     R0    R8    R6    R11   R10
//       0      1     R8    R0    R6    R11   R10
//       0      2     R8    R0    R6    R11   R10
//       0      3     R4    R2    R6    R11   R10
//       1      0     acc R11, wsum R10, r R5, V_rcp R0
//
// acc and wsum stay in R11 and R10 in every copy, because ptxas kept the
// running sums in place. Each copy of block 0 becomes
//
//     ISETP.EQ.AND P0, PT, <mk>, RZ, PT
//     @P0 BRA 0x30
//     FFMA R11, <xv>, <wk>, R11
//     FADD R10, R10, <wk>
//
// so `next:` becomes a distance (0x30, three rows on) in each copy, as
// lesson 05-02 showed for one block. No copy of block 0 needs scratch
// beyond VP_pad, and block 1's V_rcp takes R0 from the entry pool, so nothing
// grows and the count stays at 14.
//
// The patch, `inline_sass {function: "masked_avg4_sass", verify: "inline"}`
// (captures/02_avg_patch.json), patches all five instances and is verified
// before the reply. In the kernel as it ships (captures/03_avg_sass.txt),
// the same `@P0 BRA 0x30` lands on four different rows:
//
//     [0x110] CS2R R10, SRZ                acc = wsum = 0, in one row
//     [0x140] @P0 BRA L_0170               copy 0
//     [0x190] LDG.E.CONSTANT R8, desc[UR6][R4.64+0x4]   x[i+1], and so on
//     [0x1e0] @P0 BRA L_0210               copy 1
//     [0x280] @P0 BRA L_02b0               copy 2
//     [0x320] @P0 BRA L_0350               copy 3
//     [0x360] UMOV UR4, URZ
//     [0x370] MUFU.RCP R0, R10             block 1
//
// The UMOV at 0x360 is a leftover of block 1's marker code. Copy 3's branch
// targets the first row after its block, and a row that a branch lands on
// is never swept away. It is harmless.
//
// In the web UI, open the target 05-03_instances_and_block_trace and click
// the FFMA line in the source pane. Four SASS rows light up, one per copy.
// The binder decorations show one instance's registers, and the block's
// hover lists every instance.

// ============================================================================
// 2. Right, but slower: a block is a fixed point in the schedule
// ============================================================================
//
// The steps run masked_avg4_cuda and then masked_avg4_sass, both with
// `bench: true`, the second with `same_as` set to the first run's id
// (captures/04_avg_cuda.json, 05_avg_same_as.json). y is "identical", but
// the CUDA kernel takes about 8.7 us and the SASS one about 13 us, half
// again as long.
//
// The listing in section 1 shows why. In masked_avg4_sass, each tap's three
// loads come after the block before it (0x190 to 0x1b0 for tap 1, after
// copy 0's branch), and the next ISETP waits for them (B2,3,4,5). That is
// four trips to memory, one after another. The order is ptxas's, because it
// compiled the code around the marker loops, and a patch only replaces the
// block's own rows. It never moves the code around them.
//
// The CUDA kernel as ptxas compiled it (captures/06_avg_cuda_sass.txt)
// loads the four masks first (0xb0 to 0xe0), then x and w under predicates
// (`@P0 LDG.E.CONSTANT ...`), and turns every `if` into predicated rows
// (`@P1 FFMA R6, R9, R14, R6`). It waits for memory twice, once for the
// masks and once for the x and w loads they guard, against four times in
// masked_avg4_sass, and it never branches.
//
// masked_avg4_guarded puts that shape into the source. Every load is issued
// before the first block, and the tap is two guarded rows instead of a
// branch around them. Its block is block 2 of the file.
extern "C" __global__ void masked_avg4_guarded(const float* __restrict__ x, const int* __restrict__ m,
                                               const float* __restrict__ w, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xs[4], ws[4];
    int ms[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) { xs[k] = x[i + k]; ms[k] = m[i + k]; ws[k] = w[k]; }
    float acc = 0.0f, wsum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float xv = xs[k];
        const int mk = ms[k];
        const float wk = ws[k];
        __sass__(inout(acc), inout(wsum), in(xv), in(mk), in(wk)) {
            ISETP.NE.AND VP_real, PT, $mk, RZ, PT  // a real sample?
            @VP_real FFMA $acc, $xv, $wk, $acc     // ... then it counts
            @VP_real FADD $wsum, $wsum, $wk
        } else {
            tap(acc, wsum, xv, mk, wk);
        }
    }
    y[i] = ratio(acc, wsum);
}

// After its patch (captures/07_guarded_patch.json), the guarded kernel's
// run (captures/08_guarded_same_as.json) is "identical" to the CUDA
// kernel's again, in about 9 us, close to the CUDA kernel's time. Its listing
// (captures/09_guarded_sass.txt) has twelve LDG.E.CONSTANT at 0xc0 to
// 0x190, then four copies of
//
//     ISETP.NE.AND P0, PT, <mk>, RZ, PT
//     @P0 FFMA R7, <xv>, <wk>, R7
//     @P0 FADD R6, R6, <wk>
//
// The price is registers. Twelve loads in flight need twelve destinations,
// so this kernel's count is 23, against 14 for masked_avg4_sass. The lesson
// for any block is the same: the block is a fixed point in the compiler's
// schedule, so put the loads you need before it, where you want them, and
// prefer guarded rows to branches on per-lane data.

// ============================================================================
// 3. Checking every copy with the block trace
// ============================================================================
//
// The block trace builds two programs from the file: the SASS build, and
// the else build, where every block is replaced by its else body. It runs
// both on one GPU with the same inputs, records every binder of the traced
// blocks on the way in and on the way out (warp 0 only), and compares the
// two records value by value. Two keys matter when a block fires more than
// once per thread:
//
//   blocks: [i]   which blocks to trace, by their number in the file. Left
//                 out, every block of the file is traced.
//   iters: N      how many firings to keep per point and thread. The
//                 default is 1, which keeps the last firing only.
//
// Both traces here also pass `marks: false`, which leaves out the
// __trace__ points. This file has some in section 4's kernels, and
// they have nothing to say about the moving average.
//
// Both of masked_avg4_sass's blocks, one firing kept
//
// `trace {function: "masked_avg4_sass", scope: "block", blocks: [0, 1],
// marks: false}` (captures/10_avg_trace.json) reads identical: true, with
// 320 of 320 compared values equal, but also complete: false, because each
// side "captured 320 of 992 firings". Block 0 fires four times per thread,
// once per copy, and the default keeps the last firing, so its values are
// copy 3's: in(wk) is 0.10000000149011612 on all 32 lanes, the fourth
// weight. 992 is 4 firings times 7 points times 32 lanes for block 0, plus
// 3 points times 32 lanes for block 1. The value that crosses from one
// block to the other shows too: `block 0 inout(acc) out` and `block 1
// in(acc) in` hold the same range, -1.1278 to 0.9340. A trace that is not
// complete is a partial check, and `identical` holds only over what it
// captured.
//
// Block 0 alone, every firing kept
//
// `trace {function: "masked_avg4_sass", scope: "block", blocks: [0],
// iters: 4, marks: false}` (captures/11_avg_trace_tap.json) keeps four
// firings per thread ("first 4 firings per thread"). Now it reads
// identical: true and complete: true, with 896 of 896 values equal. Each
// point holds 32 lanes times 4 copies, so 128 values, and in(wk) shows its
// four weights, 0.1 to 0.4. in(xv) has only 35 distinct values among its
// 128, because lane j's tap k reads x[j + k], the same sample as lane
// j + k's tap 0, so the warp touches only 32 + 3 samples.
//
// iters above 1 adds a load per probe, which the scheduler must place, so
// it is opt-in. When the probes do not schedule, trace one block at a time.
// The traced build is scheduled around its probes, so it says which value
// is wrong, never how fast the block is.
//
// In the web UI, the Execution pane's CUDA trace, set to "__sass__ blocks
// vs else", runs this trace, and choosing one block there is `blocks: [i]`.
// The verdict lands on the status strip and the values on the compare page,
// under "__sass__ vs its else reference".

// ============================================================================
// 4. Finding the firing that went wrong
// ============================================================================
//
// An online softmax makes one pass over a row and keeps a running max m and
// a running sum s of exp(x - m). When a new element raises the max, the old
// sum is rescaled by exp(m_old - m_new). The row's log-sum-exp, m + log(s),
// is the softmax's normalizer. The plans use 4096 rows of 64 logits, one
// thread per row. row_lse_cuda is the CUDA kernel.

#define LOG2E 1.4426950408889634f

// One online-softmax step: the new max, and the sum rescaled to it.
__device__ __forceinline__ void lse_update(float& m, float& s, float v) {
    const float mn = fmaxf(m, v);
    s = s * exp2f((m - mn) * LOG2E) + exp2f((v - mn) * LOG2E);
    m = mn;
}

extern "C" __global__ void row_lse_cuda(const float* __restrict__ x, float* __restrict__ lse, int cols, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* p = x + (size_t)row * cols;
    float m = -INFINITY, s = 0.0f;              // running max, running sum of exp(x - m)
#pragma unroll 1
    for (int k = 0; k < cols; ++k) lse_update(m, s, p[k]);
    lse[row] = m + logf(s);
}

// row_lse_sass runs the update as a block inside the loop, so the block
// fires 64 times per thread. inout(m) and inout(s) are read and written in
// every firing, and in(v) is the new element. FMNMX with !PT picks the
// larger of its two sources, and MUFU.EX2 is 2^x, so each exponent is first
// scaled by log2(e). `__trace__(m, s)` after the loop adds a trace point
// outside any block. A normal build turns it into nothing, so it can stay.
// The block is block 3 of the file.
extern "C" __global__ void row_lse_sass(const float* __restrict__ x, float* __restrict__ lse, int cols, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* p = x + (size_t)row * cols;
    float m = -INFINITY, s = 0.0f;
#pragma unroll 1
    for (int k = 0; k < cols; ++k) {
        const float v = p[k];
        __sass__(inout(m), inout(s), in(v)) {
            FMNMX V_mn, $m, $v, !PT                  // mn = max(m, v)
            FADD V_ex_m, $m, -V_mn                   // m - mn
            FADD V_ex_v, $v, -V_mn                   // v - mn
            FMUL V_ex_m, V_ex_m, 1.4426950408889634  // to base 2
            FMUL V_ex_v, V_ex_v, 1.4426950408889634
            MUFU.EX2 V_ex_m, V_ex_m                  // exp(m - mn)
            MUFU.EX2 V_ex_v, V_ex_v                  // exp(v - mn)
            FFMA $s, $s, V_ex_m, V_ex_v              // s = s exp(m - mn) + exp(v - mn)
            MOV $m, V_mn
        } else {
            lse_update(m, s, v);
        }
    }
    __trace__(m, s);                            // a trace point after the loop
    lse[row] = m + logf(s);
}

// row_lse_bug is row_lse_sass with one sign flipped in the third row. It
// computes mn - v where the else computes v - mn. Its block is block 4.
extern "C" __global__ void row_lse_bug(const float* __restrict__ x, float* __restrict__ lse, int cols, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* p = x + (size_t)row * cols;
    float m = -INFINITY, s = 0.0f;
#pragma unroll 1
    for (int k = 0; k < cols; ++k) {
        const float v = p[k];
        __sass__(inout(m), inout(s), in(v)) {
            FMNMX V_mn, $m, $v, !PT
            FADD V_ex_m, $m, -V_mn
            FADD V_ex_v, -$v, V_mn                   // BUG: mn - v, not v - mn
            FMUL V_ex_m, V_ex_m, 1.4426950408889634
            FMUL V_ex_v, V_ex_v, 1.4426950408889634
            MUFU.EX2 V_ex_m, V_ex_m
            MUFU.EX2 V_ex_v, V_ex_v
            FFMA $s, $s, V_ex_m, V_ex_v
            MOV $m, V_mn
        } else {
            lse_update(m, s, v);
        }
    }
    __trace__(m, s);
    lse[row] = m + logf(s);
}

// The run says that row_lse_bug is wrong
//
// The steps patch the whole file (`inline_sass {verify: "inline"}`, all 5
// blocks, captures/12_lse_patch.json), then run row_lse_cuda, then the two
// SASS kernels with `same_as` (captures/13_lse_cuda.json,
// 14_lse_same_as.json, 16_bug_same_as.json). row_lse_sass is "identical",
// because on these inputs the bare MUFU.EX2 gives the same bits as exp2f.
// row_lse_bug says "differ", with differ: ["lse"]. Which of the 64 firings
// went wrong, and why, the run cannot say.
//
// The good block, traced
//
// `trace {function: "row_lse_sass", scope: "block", blocks: [3], iters: 4}`
// (captures/15_lse_trace.json) reads identical: true, with 704 of 704
// values equal, first_diff null, and the same deterministic input
// fingerprint on both sides. The trace records warp 0, so 32 threads and 32
// of the 4096 rows. iters: 4 keeps the first 4 firings of each point per
// lane, so 5 binder points times 4 firings times 32 lanes make 640 values,
// and the two __trace__ points after the loop add 64, for 704 in all.
// complete: false is honest, because `truncated` says each point fired 64
// times and kept 4. point_values summarizes each point on both sides
// (cut to three decimals here, and in full in the capture):
//
//     block 3 inout(m) in    -4.796..6.581 (128 vals, 32 NaN/Inf)   same
//     block 3 inout(s) out   1.0..2.389 (128 vals, 97 distinct)     same
//     __trace__ m            4.748..10.097 (32 vals)                same
//     __trace__ s            1.011..4.579 (32 vals)                 same
//
// The 32 NaN/Inf values are m's first value, -INFINITY, once per lane. The
// trace plans only what row_lse_sass writes, so row_lse_bug's __trace__
// points are not in it, because a trace of this kernel never runs them.
//
// The bad block, traced
//
// `trace {function: "row_lse_bug", scope: "block", blocks: [4], iters: 4}`
// (captures/17_bug_trace.json) reads identical: false, with 561 of 704
// values equal, and names the first difference:
//
//     first_diff  "block 4 inout(s) out", tid 0, iter 1
//                 SASS 2.4327430725097656, else 1.6979618072509766
//
// Firings count from 0, so iter 1 is the second firing. In the first one m
// is -INFINITY, and both sides add exp(0) = 1. Now read the point_values
// rows. inout(m) in and in(v) in are the same on both sides. inout(s) in
// differs too, but only because it is the previous firing's s. The first
// difference is an OUT binder whose inputs were all equal, so the fault is
// inside block 4, not upstream of it.
//
// The values behind it
//
// trace_get reads either side's record, one row per point and firing.
// `trace_get {id: <kernels[0].sides.sass.id>, lanes: "0-3"}` and the same
// with `sides.ref.id` (captures/18_bug_sass_values.txt,
// 19_bug_ref_values.txt) give, for firing it1 on lanes 0 to 3:
//
//                      lane 0      lane 1      lane 2   lane 3
//     in(v)            -0.5603     -2.5398     3.2391   1.2657
//     inout(m) in      -0.2007      4.2766     0.0693  -2.8466
//     inout(s) out
//       SASS            2.4327    913.6408     1.0420   1.0164
//       else            1.6980      1.0011     1.0420   1.0164
//
// Lanes 2 and 3 agree, because there v was the new max, so v - mn and
// mn - v are both 0. On lanes 0 and 1 v was below the max, and the SASS
// added exp(m - v) instead of exp(v - m). Lane 1's 913.64 is
// 1 + e^(4.2766 + 2.5398), and lane 0's 2.4327 is 1 + e^0.3596, where the
// else has 1 + e^-0.3596 = 1.6980. The numbers alone show the sign error.
//
// One side only
//
// `trace {function: "row_lse_bug", scope: "block", blocks: [4],
// reference: false, marks: false}` (captures/20_bug_sass_only.json) builds
// and runs no else side, so reference.built is false and diff is null. It
// is a cheaper look. marks: false drops the __trace__ points, so five
// binder points remain. With iters left at 1, each point keeps the last
// firing per lane (fired 64, kept 1), so inout(s) in reads 26658.97 to
// 27620348.0, which is what 63 wrong rescalings did to s.
//
// The rules of the block trace, in one place:
//
// - The else side needs an else on every block of the file. Without one,
//   the SASS side still traces, and reference.why says why there is no
//   diff.
// - An else body may not return, goto, or break out of itself. A SASS body
//   may not hold an EXIT (lesson 05-02), and __trace__ may not sit inside a
//   block.
// - The trace checks agreement with your else on the traced inputs, not
//   correctness in general.
// - scope "parts", the whole-kernel CUDA trace, refuses a build that holds
//   blocks.
// - inline_sass patches every instance of a block. No key patches one copy
//   and not the others. When the compiler merges or re-rolls copies, the
//   patch refuses with partial_instance or instance_count_mismatch, and the
//   fix is to simplify the code around the block. Two blocks in one loop
//   that is not unrolled refuse with two_blocks_one_loop.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Write `#pragma unroll 1` above masked_avg4_sass's tap loop. Block 0
//   compiles once, inside a real loop of four trips, and the dry run lists
//   one instance of block 0.
// - Give masked_avg4_guarded its branch back (`@!VP_real BRA next` around the
//   two rows, and no guards). With the loads already in flight, how much
//   does the branch alone cost?
// - Trace the guarded kernel's block alone, with `trace {function:
//   "masked_avg4_guarded", scope: "block", blocks: [2], iters: 4}`.
// - Fix row_lse_bug's third row (`FADD V_ex_v, $v, -V_mn`). Its trace reads
//   identical: true, and same_as says "identical".
// - Trace row_lse_bug with iters left at 1 and the reference on. The diff
//   sees only the last firing, and first_diff should name inout(s) IN,
//   because by then the error has fed back through the loop. iters is what
//   finds the firing where it started.
// - Add `__trace__(v);` before row_lse_bug's block. The new point shows v
//   equal on both sides in every firing, as in(v) does.
