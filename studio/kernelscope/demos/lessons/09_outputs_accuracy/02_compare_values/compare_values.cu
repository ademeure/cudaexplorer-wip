// LESSON 09-02: A/B values of two versions, side by side: compare and comparison_get.
// GPU: L4 (sm_89). Plan: quantize_i8.toml.
//
// compare {a, b} lines up two versions' SASS row by row and puts beside
// each row the values each version's stored CUDA trace recorded, so it says
// which instructions changed and where the values part. It runs nothing
// itself. The kernel is symmetric int8 quantization, and version B's edit
// is an off-by-one: it clamps at -128 instead of -127.
//
// Sections:
//   1. Two versions and their traces: the first divergence.
//   2. Reading a comparison: structure only, pages, one row, the series.
//   3. Three ways to see two versions: run verdict, trace_diff, compare.
//   4. Try it.
//
// Captures are in captures/; run the steps with the target 09-02_compare_values.

#include "common/lessons.cuh"

// ============================================================================
// 1. Two versions and their traces
// ============================================================================
// quantize_i8 computes q = clamp(rint(x * 80), -127, 127), so -q is always in
// range. B clamps at -128, which differs only where x is under about -1.59,
// one lane of warp 0, the warp the plan traces (`trace = { warp = 0 }`).
// compare's sides are versions, and it pairs their functions by name, so two
// kernels of one build would each be compared with themselves. That is why
// the steps make B by posting this file with one edit to project_build.

extern "C" __global__ void quantize_i8(const float* __restrict__ x, signed char* __restrict__ q,
                                       float inv_scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = rintf(x[i] * inv_scale);           // round half to even
    const float c = fminf(fmaxf(v, -127.f), 127.f);    // symmetric: -127 .. 127
    q[i] = (signed char)c;
}

// `trace` records warp 0 of A: 416 records (captures/01_trace_a.json).
// `project_build {files: {<this file, -127.f made -128.f>}}` writes the edit
// into the project and builds B, and the second trace records B (02_edit_b
// and 03_trace_b.json). Each trace names its version (kernels[0].version_id),
// which the steps pass on with `$from`. `compare {a, b}` (04_compare.json)
// aligns 32 rows, 3 of 320 common cells differ, and the first divergence is
// lane 3, a -127.0 against b -128.0, on the clamp's line, which is q[3].
// It is "comparable-projected" and trusted: same launch, same inputs. Its
// changed rows read `row, A's index, B's index, tier | SASS | SASS | values`:
//
//     12 12 12 anchored | FMNMX R4, R6, -127, !PT | FMNMX R4, R6, -128, !PT
//                       | affine 1/32 differ max|d| 1 lanes 3
//     13 13 13 exact    | FMNMX R7, R4, 127, PT   | (the same) | (the same)
//     15 15 15 exact    | F2I.TRUNC.NTZ R7, R7    | (the same) | (the same)
//
// `exact` is the same text and sub-expression, and `anchored` the same
// sub-expression and opcode with an operand changed. Row 12 is the edit
// (FMNMX with !PT is the f32 max). Rows 13 and 15 did not change, but lane
// 3's difference flows through them.

// ============================================================================
// 2. Reading a comparison
// ============================================================================
// compare stores its result under a comparison id, so comparison_get reads
// it again in other shapes without recomputing. `compare {trace_a: "none",
// trace_b: "none"}` is the alignment alone: "structural-only", trusted false,
// row 12 only (captures/05_structural.json). The traces bring rows 13 and
// 15 in. `comparison_get {changed_only: false, limit: 20}` pages every row
// (06_rows.txt): rows 1 to 11 (the index, the load, FMUL, FRND) are equal,
// rows 12, 13 and 15 differ in 1 of 32, and `-` marks rows no value series
// is attributed to (the EXITs, the store). `comparison_get {offset: 12,
// limit: 1, format: "json"}` gives row 12's metric: equal 31, different 1,
// changed_lanes "3", relation "affine" (07_row_json.json). The fit is only a
// diagnostic, and equal and different decide. head.caveats says the values
// are source sub-expressions projected by line info, not values captured at
// each SASS row. `comparison_get {series: true}` lists every traced
// sub-expression with its line and label (08_series.txt), and correlate
// searches other series for one that moves with it. trace_a and trace_b
// also take "auto" or a trace id, and sass_trace_a and sass_trace_b raw
// register values, which compare prefers. Only traced warps have values.

// ============================================================================
// 3. Three ways to see two versions
// ============================================================================
// `run {compare: true, ref: <A's version id>}` judges the whole output:
// "fail", with "q: 3581 element(s) beyond the tolerance (atol 0, rtol 0;
// max_abs_diff 1 ...)", which says how many and how far, not which
// instruction (captures/09_verdict.json). `trace_diff {a, b}` follows one
// thread through both CUDA traces: its FIRST DIVERGENCE is thread 3 at
// `(signed char)c`, with x[i] -1.906, x[i] * inv_scale -152.516 and rintf
// -153.0 (10_trace_diff.txt). It skips sub-expressions the edit changed, so
// it names the cast one line after the clamp, while compare aligns rows and
// compares the edited row too. So use the verdict for whether and how much,
// trace_diff to walk one thread, and compare for which instructions carry
// the difference. The last step posts this file back, so the target holds A.

// ============================================================================
// 4. Try it
// ============================================================================
// - Trace warp 4 of both versions and compare again: changed_lanes names
//   every lane whose x * 80 rounds to -128 or below (run with capture:
//   "both" first, and h5_slice of x says which, lesson 09-01).
// - Make B use roundf instead of rintf: the rounding rows change, but the
//   values differ only on exact ties. Put one in x: the float nearest
//   0.00625 times 80 is exactly 0.5, where rintf gives 0 and roundf 1.
// - compare {a: <A's version id>, b: "current:<artifact>"} after the last
//   step: every row is exact, and no cell differs.
