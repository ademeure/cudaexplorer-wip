// LESSON 01-03: Is it the same answer? Digests, same_as, compares and h5_diff.
// GPU: L4 (sm_89). Plans: class_stats_global.toml, class_stats_smem.toml,
// gelu_erf.toml, gelu_tanh.toml.
//
// Most kernels have no closed-form answer to write into [expected]: random
// inputs, a real model's weights. What you can always ask is whether a
// change kept the answer, and that question comes in three strengths. Is it
// the same bytes? Is it the same within a tolerance? And when two formulas
// differ on purpose, how far apart are they? Every run carries a digest of
// each whole buffer, and `same_as` holds a run to an earlier one's digests.
// A compare judges each output within the plan's tolerance, and h5_diff
// measures two runs' stored outputs element by element, with no GPU.
//
// Sections:
//   1. The same bytes as before? One kernel, run twice on the same inputs:
//      its integer counts repeat to the bit and its float sums do not.
//   2. Two kernels, one answer. A rewrite held to the original with
//      same_as, then a compare that accepts what is only close.
//   3. Close, not equal. Two GELU formulas whose outputs can never match bit
//      for bit, measured against each other with h5_diff.
//   4. Is the cheaper formula faster? Both GELUs timed at a real size.
//   5. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer
// and pick the target 01-03_same_answer, or run
// `python3 install.py --mcp URL --only 01-03 --check` from the lessons
// directory. The float sums of sections 1 and 2 change from run to run
// (that is the point), so their digests and last digits are not quoted.

#include "common/lessons.cuh"

// ============================================================================
// 1. The same bytes as before?
// ============================================================================
//
// class_stats_global computes the count and the sum of labelled values per
// class, which is a scatter mean, or the routing statistics of a mixture of
// experts. Each element adds 1 to count[k] and its value to sum[k], with one
// global atomic for each. Integer adds give the same total in any order, so
// the counts never change. Float adds round after every add, so a sum
// depends on the order in which the atomics land, and the hardware does not
// fix that order.

#define CLASSES 16   // the plans' `classes`

// A adds with one global atomic per element and per output.
extern "C" __global__ void __launch_bounds__(256)
class_stats_global(const int* __restrict__ label, const float* __restrict__ val,
                   unsigned* __restrict__ count, float* __restrict__ sum, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int k = label[i];
    atomicAdd(&count[k], 1u);       // integers: any order gives the same total
    atomicAdd(&sum[k], val[i]);     // floats: the order of the adds changes the rounding
}

// The first run
//
// The plan has no [expected], so `run {name, function:
// "class_stats_global"}` claims nothing (captures/01_digest_first.json).
// outcome.state is "ran", and its note says "no expected; a later run's
// same_as: rn_... judges it". `digests` holds a hash of every whole buffer,
// taken on the GPU worker before any readback limit. The inputs label and
// val get one too, and the output count's digest is 5946edda815471ef. The
// steps pass that run id on to later steps with $from.
//
// The same run again
//
// `run {..., same_as: <the first run's id>}` compares this run's digests with
// the first one's (captures/02_digest_again.json). same_as says {state:
// "differ", differ: ["sum"], n: 4}, and with no [expected] the outcome takes
// same_as as the verdict, so it is "fail". count's digest is the same as
// before, and sum's is another. The build and the inputs are the
// same, and sum[0] is about -367.07 both times, but it differs in the last
// digits.
//
// Only the outputs that should match
//
// `same_as_outputs: ["count"]` names the outputs to judge
// (captures/03_digest_counts_only.json). same_as says {state: "identical",
// compared: ["count"], n: 1}, and the run passes. The outputs not named are
// not judged.
//
// Other inputs are no comparison
//
// The same run with `input: {per_buffer: {val: {pattern: "randn", seed:
// 5}}}` draws other values (captures/04_digest_other_inputs.json). val's
// digest becomes 7462d70ddf7b1f83, and same_as says "not_comparable", because
// "the inputs differ (buffer sizes, fills or scalar values): outputs of other
// inputs say nothing". same_as never matches across different inputs, and
// never fails them either. It declines. count's digest did not move, because
// the labels, the only input count reads, are the same.

// ============================================================================
// 2. Two kernels, one answer
// ============================================================================
//
// class_stats_smem is the usual first optimisation of a histogram. Each
// block counts and sums into shared memory first, then adds its 16 totals to
// the global ones, so there is one global atomic per class per block instead
// of one per element. Its counts must be A's, and its sums add in yet
// another order.

// B gets the same totals, but each block adds into shared memory first and
// then makes one global atomic per class (a privatized histogram).
extern "C" __global__ void __launch_bounds__(256)
class_stats_smem(const int* __restrict__ label, const float* __restrict__ val,
                 unsigned* __restrict__ count, float* __restrict__ sum, int n) {
    __shared__ unsigned c_blk[CLASSES];
    __shared__ float s_blk[CLASSES];
    if (threadIdx.x < CLASSES) { c_blk[threadIdx.x] = 0u; s_blk[threadIdx.x] = 0.0f; }
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int k = label[i];
        atomicAdd(&c_blk[k], 1u);
        atomicAdd(&s_blk[k], val[i]);
    }
    __syncthreads();
    if (threadIdx.x < CLASSES) {
        atomicAdd(&count[threadIdx.x], c_blk[threadIdx.x]);
        atomicAdd(&sum[threadIdx.x], s_blk[threadIdx.x]);
    }
}

// The rewrite, held to the original
//
// `run {name, function: "class_stats_smem", same_as: <A's first run>,
// same_as_outputs: ["count"]}` holds B to A
// (captures/05_across_smem.json). same_as says "identical" for count, whose
// digest is A's 5946edda815471ef, and sum has yet another digest. same_as
// works across two kernels of one file, because both plans fill the same
// parameter names with the same recipes, so the inputs match. A random fill
// with seed 0 or 1 mixes in the parameter's position, so these plans give
// label and val seeds 3 and 4, and both kernels draw the same bytes. This is
// how later lessons check a rewrite against the kernel beside it (lesson
// 05-01 holds a SASS kernel to its CUDA one this way).
//
// A compare, the same within a tolerance
//
// Digests are bit equality, so a reordered float sum always differs. For
// what should only be close, pin a reference and compare against it:
//
// - `ref_set {name, version: "current"}` pins this build as the kernel's
//   reference (captures/06_across_pin.json).
// - `run {name, function: "class_stats_global", compare: true, ref: "ref"}`
//   runs the reference and the current build in one dispatch on the same
//   inputs, reads both back, and judges each output within the plan's atol
//   + rtol * |ref| (captures/07_across_compare.json).
//
// Both sides are the same build here, so it is a determinism test.
// verdict.evaluated.count says identical true, so count matched to the bit,
// and verdict.evaluated.sum says identical false but within_tol true. The
// outcome passes, and its worst difference is sum, off by about 0.0026 on
// sums of about 65000 values each, inside the plan's atol of 1e-3 plus rtol
// 1e-4 times the sum. Lesson 01-02 compares two versions of a function this
// way, with ref_compare. A compare reads both sides back, so an output over
// 1048576 f32 elements fails closed unless the two digests are identical.
//
// In the web UI, the Overview tab of the Execution pane shows a run's
// outputs (their first values), and "compare vs ref" appears in its options
// row once a reference is pinned. same_as and same_as_outputs are MCP and
// HTTP keys.

// ============================================================================
// 3. Close, not equal
// ============================================================================
//
// GELU is the activation of most transformer MLPs, GELU(t) = t Phi(t), where
// Phi(t) = 0.5 (1 + erf(t / sqrt 2)) is the normal CDF. gelu_erf computes it
// exactly with erff (PyTorch's approximate='none'). gelu_tanh uses GPT-2's
// tanh form instead (approximate='tanh'), and tanh_approx (from
// common/lessons.cuh) is one hardware instruction, MUFU.TANH. Both kernels
// add a bias first and handle one float4 per thread, and they differ only
// in the function they call. Their outputs cannot match bit for bit, so
// same_as is the wrong question, and the useful one is how far apart they
// are.

// The exact GELU, t Phi(t), which is PyTorch's approximate='none'.
__device__ __forceinline__ float gelu_exact(float t) {
    return 0.5f * t * (1.0f + erff(t * 0.70710678f));
}

// The tanh form, approximate='tanh', is
// 0.5 t (1 + tanh(sqrt(2/pi) (t + 0.044715 t^3))).
__device__ __forceinline__ float gelu_tanh_form(float t) {
    const float u = 0.7978845608f * fmaf(0.044715f * t, t * t, t);
    return 0.5f * t * (1.0f + tanh_approx(u));                   // one MUFU.TANH
}

// A computes y = GELU(x + bias) with the exact form, one float4 per thread.
extern "C" __global__ void __launch_bounds__(256)
gelu_erf(const float4* __restrict__ x, const float4* __restrict__ bias,
         float4* __restrict__ y, int cols4) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;         // this thread's float4 of the row
    if (c >= cols4) return;
    const size_t at = (size_t)blockIdx.y * cols4 + c;            // one grid row per token
    const float4 v = x[at], b = bias[c];                          // 16 bytes each: LDG.E.128
    y[at] = make_float4(gelu_exact(v.x + b.x), gelu_exact(v.y + b.y),
                        gelu_exact(v.z + b.z), gelu_exact(v.w + b.w));
}

// B is the same with the tanh form.
extern "C" __global__ void __launch_bounds__(256)
gelu_tanh(const float4* __restrict__ x, const float4* __restrict__ bias,
          float4* __restrict__ y, int cols4) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols4) return;
    const size_t at = (size_t)blockIdx.y * cols4 + c;
    const float4 v = x[at], b = bias[c];
    y[at] = make_float4(gelu_tanh_form(v.x + b.x), gelu_tanh_form(v.y + b.y),
                        gelu_tanh_form(v.z + b.z), gelu_tanh_form(v.w + b.w));
}

// What each kernel is
//
// `sass_range {name, function: "gelu_erf", opcodes: true}` counts A's
// instructions by opcode (captures/08_gelu_erf_rows.txt): 133 instructions,
// FSEL 32, FFMA 28, FMUL 16, FADD 12 and MUFU.EX2 4 among them. erff has no
// hardware unit, so it is a branch-free polynomial, with FSELs picking its
// pieces, around one MUFU.EX2 per output. B has 62 instructions
// (captures/09_gelu_tanh_rows.txt), with FMUL 20, FADD 8, FFMA 4 and
// MUFU.TANH 4, one per tanh_approx call. Both load x and bias 16 bytes at a
// time on the read-only path (LDG.E.128.CONSTANT). The "stall cy" in each
// header line sums the stalls of the control words (the scheduling bits in
// every instruction, which lesson 02-02 explains). That sum is a floor on
// one warp's issue time, not a measurement.
//
// Two runs on the same inputs
//
// Both plans have two shapes (lesson 01-02). check, the default, is 256
// tokens of 4096 features, 4 MB in and 4 MB out, with every output read back
// into the run's .h5 file (readback = { y = "judged" }). big is 16384 tokens,
// 256 MB each way.
//
// `run {name, function: "gelu_erf"}` runs A at check
// (captures/10_gelu_erf_run.json), and `run {name, function: "gelu_tanh",
// same_as: <A's run>}` runs B (captures/11_gelu_tanh_run.json). The input
// digests match and the output digests do not, so same_as says {state:
// "differ", differ: ["y"]} and the outcome fails. For two formulas that is
// the expected answer.
//
// How far apart
//
// Every run keeps its buffers in an .h5 file on the serve, and a run stores
// output y as the dataset out_y. `h5_diff {path_a: <B's h5_path>, dataset_a:
// "out_y", path_b: <A's h5_path>, atol: 1e-3, rtol: 0}` compares the two
// files element by element, with no GPU (captures/12_gelu_diff.json). It
// judges every element within atol + rtol * |b|, and measures rel and ULPs
// against b, so put the reference on side b.
//
//   n 1048576, allclose true, failed_elements 0, exact 27691
//   max_abs 0.000474, at index 168415 (a 2.68553066, b 2.68505645)
//   max_rel 0.708, ulp p99 193008.25, ulp max 14969936
//
// The tanh form never moves an output by 1e-3, and 27691 outputs come out
// exactly equal. ULPs put the error in float's own units. A p99 of 193008 is
// about 2^17.6, so the worst 1 % of outputs keep about 6 of float's 24 bits.
// The maximum is far larger, and so is max_rel, because of outputs near zero
// (GELU of a very negative t), where the two forms differ by a large part of
// a tiny value. Read abs, rel and ULP together, and `ulp.histogram` holds the
// whole spread.
//
// In the web UI, the H5 pane lists the runs of each kernel. Open the
// gelu_erf run, then the gelu_tanh one, for the Slice, Stats and Diff views
// (lesson 09-01 walks through the h5 tools). numscope_diff {diff_h5} adds
// bits, bf16 rounding and a diagnosis, but it reads a compare run's file
// (two versions of one function, also lesson 09-01), not two separate runs.

// ============================================================================
// 4. Is the cheaper formula faster?
// ============================================================================
//
// B has half of A's instructions. Whether that matters depends on what
// limits the kernel, and timing at a real size answers it. This section
// adds no kernel. It times section 3's two kernels at the shape big, 16384
// tokens, far past the L4's 48 MB L2 cache. Only the first 65536 outputs are
// read back there, because the values were already judged at check.
//
// `run {name, function: "gelu_erf", shape: "big", bench: true, sol: {bytes:
// 536870912}}` times A (captures/13_speed_erf_big.json), and the same call
// times B (captures/14_speed_tanh_big.json). sol's bytes are 256 MB in and
// 256 MB out (lesson 01-02 explains bench and sol).
//
//   gelu_erf    about 2150 us   about 250 GB/s   sol_pct about 83, memory
//   gelu_tanh   about 2150 us   about 250 GB/s   sol_pct about 83, memory
//
// Both kernels move their bytes at the same rate, and in this recording
// their medians were within about 3 us of each other. Twice the instructions
// cost nothing, because a warp's loads take far longer to arrive than its
// math takes to issue, either way. In a memory-bound kernel an instruction
// is free until the issue slots it needs outgrow the time the bytes take.
//
// `bench_ledger {name, vs: [<A's timed run>, <B's timed run>]}` makes the
// call "PARITY" (captures/15_speed_vs.json), inside the noise, and marks it
// `unchecked`, because "a side had no expected output to check: its time is
// of an unchecked result". That is honest. The big runs had nothing to be
// judged against, because the values were judged at check, in section 3.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Make the values integers, val = { fill = "randint", n = "n", lo = -8,
//   hi = 8, seed = 4 }, in both class_stats plans. Every partial sum is then
//   exact in f32, the order stops mattering, and same_as on the whole run
//   says identical, for A again and for B against A. So the nondeterminism
//   was rounding, not lost updates.
// - Give label seed = 9. count's digest moves too, and same_as against the
//   first run says not_comparable, not differ.
// - Swap the sides of the h5_diff (A as a, B as b). max_abs stays, and the
//   ULP numbers move a little, because they are counted on b's values.
// - Make the arithmetic matter: apply the GELU 8 times in both kernels and
//   time them at shape big again. Predict which one leaves the memory roof
//   first, then read sol_pct.
// - `ktime {name, function: "gelu_tanh", quick: true}` (part 04). The first
//   FADD waits on the two 16-byte loads for most of a warp's life.
