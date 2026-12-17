// LESSON 09-01: A run's buffers as HDF5, and how far an output is from the right answer.
// GPU: L4 (sm_89). Plans: softmax_stable.toml, softmax_nomax.toml,
// row_cumsum_f64.toml, row_cumsum.toml, row_cumsum_kahan.toml.
//
// A run reply shows ten values of each buffer and a digest. The rest is in
// the HDF5 file (.h5) every run writes and names in `h5_path`, which the h5
// tools read without a GPU. The lesson finds a softmax that loses three
// rows without a NaN, then measures a running total in ULPs, the units a
// float actually has, and maps where its error grows.
//
// Sections:
//   1. A run's file: h5_meta and h5_stats.
//   2. Where two runs part: h5_diff and h5_slice find three lost rows.
//   3. How far, in ULPs, and where: h5_diff's ULPs and h5_accuracy.
//   4. A better kernel, and what numscope_diff needs.
//   5. Try it.
//
// Captures are in captures/; run the steps with the target 09-01_buffers_and_accuracy.

#include "common/lessons.cuh"

// ============================================================================
// 1. A run's file
// ============================================================================
// softmax_stable turns each row of 256 logits into probabilities in the
// log-sum-exp form, y = exp(x - lse) with lse = m + log(sum(exp(x - m))), so
// every term is at most 1 and nothing overflows. One thread does one row,
// because the subject is the buffers, not speed. The logits have a standard
// deviation of 20 and seed 7, so section 2's kernel gets the same input.

extern "C" __global__ void softmax_stable(const float* __restrict__ x, float* __restrict__ y,
                                          int rows, int cols) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * cols;
    float* yr = y + (size_t)r * cols;
    float m = xr[0];
    for (int c = 1; c < cols; ++c) m = fmaxf(m, xr[c]);   // the row's max
    float s = 0.f;
    for (int c = 0; c < cols; ++c) s += expf(xr[c] - m);  // every term <= 1
    const float lse = m + logf(s);
    for (int c = 0; c < cols; ++c) yr[c] = expf(xr[c] - lse);
}

// `run {capture: "both"}` returns an h5_path and a 10-value glimpse of x and
// y; the worker keeps each whole buffer aside, and the first h5 call pages
// it home. By default only outputs are kept whole, and "both" keeps inputs
// too (captures/01_softmax_run_stable.json). `h5_meta {path}` lists out_y
// (role out) and x (input, read_back 1048576): an input keeps its parameter
// name and an output becomes out_<param>. full_pending 0 says every buffer
// is whole (02_softmax_meta_stable.json).
// `h5_stats {dataset: "y", bins: 4}` answers "'y' read as 'out_y'", with
// nan_count 0, zero_count 15542 and mean 0.00390625025, which is the free
// check that each row sums to 1 (1/256). h5_stats of x gives a max of
// 100.148422, past the 88.72 where expf overflows f32 (03 and
// 04_softmax_stats_x.json). In the web UI the Execution pane's toolbar has
// the run's H5 actions, and the H5 pane opens a file in H5Web, Slice, Stats
// and Diff views.

// ============================================================================
// 2. Where two runs part
// ============================================================================
// softmax_nomax drops the max pass, which is "only" there to keep exp in
// range, and computes lse = log(sum(exp(x))) directly. In f32 that sum is
// inf as soon as one logit passes 88.72, and a few of these million do.
// Here A is softmax_stable and B is softmax_nomax.

extern "C" __global__ void softmax_nomax(const float* __restrict__ x, float* __restrict__ y,
                                         int rows, int cols) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * cols;
    float* yr = y + (size_t)r * cols;
    float s = 0.f;
    for (int c = 0; c < cols; ++c) s += expf(xr[c]);      // inf if an x > 88.72
    const float lse = logf(s);
    for (int c = 0; c < cols; ++c) yr[c] = expf(xr[c] - lse);
}

// B runs with the default capture, on the same x (digest 5bf45712d8d70a8f).
// `h5_meta {fetch: false}` reads the file as written: shapes [10],
// full_pending 1, 7752 bytes. The next fetching call pages out_y home, but
// x stays a glimpse, and a buffer is kept only 300 s (05_softmax_run_nomax
// and 06_softmax_meta_glimpse.json). B's stats look fine, nan_count 0 and
// every value in [0, 1], but its mean 0.0039033887 is 1/256 x 4093/4096:
// three rows sum to 0 (07_softmax_stats_nomax.json). `h5_diff {path_a,
// dataset_a: "out_y", path_b, worst_k: 5}` (08_softmax_diff.json):
//
//     allclose false, failed_elements 3 (atol 1e-05, rtol 1e-05)
//     worst [564, 192], [1717, 0], [2683, 112]: a 1.0, b 0.0
//     ulp: max 255, p99 60
//
// `worst` names [row, column] by the plan's shape. The rest is rounding,
// about one f32 step of lse (2^-17). `h5_slice {offset: 144572, count: 8}`
// of A's x and y shows the logit 100.148422 at [564, 192] with probability
// 1.0, and with `shape: [4096, 256]` B's slice snaps to row 564, all 0.0
// (09 to 11_softmax_row_nomax.json). `h5_list {root: <the artifact>}` lists
// the runs and the plans' input files (13). A missing dataset is
// refused with not_found and the list of names (14_softmax_no_such.json).

// ============================================================================
// 3. How far, in ULPs, and where
// ============================================================================
// A ULP is one f32 step at a value: 2^-13 between 1024 and 2048. h5_diff's
// `ulp` block (numscope's ULP layer) says how far, and h5_accuracy says
// where. The kernels are running totals along rows of 4096 values in [0, 1),
// climbing to about 2048. A, row_cumsum_f64, adds in double, so its output
// is the f32 nearest the true total. B, row_cumsum, rounds every add. The
// plans draw the same x (seed 3) and read all of y back (`readback = { y =
// "rows * cols" }`).

// A, the reference: the total in f64, rounded to f32 once per output.
extern "C" __global__ void row_cumsum_f64(const float* __restrict__ x, float* __restrict__ y,
                                          int rows, int cols) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * cols;
    float* yr = y + (size_t)r * cols;
    double run = 0.0;
    for (int c = 0; c < cols; ++c) {
        run += xr[c];
        yr[c] = (float)run;              // the one rounding
    }
}

// B, the same in f32: every add rounds, and the roundings stay in the total.
extern "C" __global__ void row_cumsum(const float* __restrict__ x, float* __restrict__ y,
                                      int rows, int cols) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * cols;
    float* yr = y + (size_t)r * cols;
    float run = 0.f;
    for (int c = 0; c < cols; ++c) {
        run += xr[c];                    // a rounding per add
        yr[c] = run;
    }
}

// `h5_diff {atol: 0, rtol: 1e-6, worst_k: 3}` of A and B
// (captures/15_cumsum_run_f64.json to 17_cumsum_diff_plain.json):
//
//     allclose false, failed_elements 132321 of 1048576
//     max_abs 0.0048828125, max_rel 2.73e-06, exact 71228
//     worst [241, 3802]: a 1913.07922, b 1913.07434
//     ulp: max 40, p99 26, a histogram from 1 to 40 ULP
//
// allclose is a yes or no; the ULPs say how far. 40 steps of 2^-13 at 1913
// is 0.0048828125, and 1 % of outputs are 26 or more steps off, about 5 of
// f32's 24 bits lost. `h5_accuracy {heat_rows: 8, heat_cols: 8, max_points:
// 16}` takes err = B - A, and each heat-map cell is the largest |err| in its
// block (18_cumsum_accuracy_plain.json). Row 0 grows from 0.000183 to
// 0.00403 left to right and stays flat top to bottom, so the error lives
// along the running total. The 16 worst points sit in rows 92 and 241,
// sharing one error each: once a total is off, it stays off.

// ============================================================================
// 4. A better kernel, and what numscope_diff needs
// ============================================================================
// row_cumsum_kahan (C) is B with Kahan's compensated summation: it keeps
// `lost`, the rounding error of the last add, and takes it off the next
// value before adding. How close does that get to A, and can the heat map
// tell?

// C, B with Kahan summation: lost is the error the last add made.
extern "C" __global__ void row_cumsum_kahan(const float* __restrict__ x, float* __restrict__ y,
                                            int rows, int cols) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * cols;
    float* yr = y + (size_t)r * cols;
    float run = 0.f, lost = 0.f;
    for (int c = 0; c < cols; ++c) {
        const float add = xr[c] - lost;  // the value, less that error
        const float sum = run + add;     // rounds
        lost = (sum - run) - add;        // that rounding's error, exactly
        run = sum;
        yr[c] = run;
    }
}

// h5_diff of A and C says allclose true, exact 1047085, ulp max 1 and p99
// 0: 99.86 % are A's f32 exactly and the rest one ULP off (19 to
// 21_cumsum_accuracy_kahan.json). Yet the heat map still grows to the right,
// because an absolute error map grows with the values, and ULPs do not.
// numscope_diff refuses B's run file alone and B's against A's, with the
// code "compare" (22 and 23_cumsum_numscope_two.json): one file must hold
// out_y beside ref_y, and two files are read as output bundles (.npz, .npy
// or an .h5 with a tensors/ group), which a run never writes. A compare
// run writes the one file, with its
// side 0's output as ref_y. The function is the same on both sides, so the
// steps post this file with row_cumsum's `float run = 0.f;` made `double run
// = 0.0;` (A line for line), then post it back as written, and run
// `run {function: "row_cumsum", compare: true, ref: <the double version>}`
// (24_cumsum_compare.json). Both sides of y are whole, and their 4 MB each
// fill the default 8 MiB result budget. `numscope_diff {diff_h5}` on that
// file reports y's ulp percentiles, bits_correct (24 at half a ULP, one bit
// less each doubling), within_ulp fractions, bias_ulp (the signed mean),
// bf16_rne, abs, a one-line diagnosis and an HTML report
// (25_cumsum_numscope.json). The distance is to the reference, not the
// truth, and near zero read the absolute error instead of ULPs.

// ============================================================================
// 5. Try it
// ============================================================================
// - Give x a standard deviation of 10 in both softmax plans: no logit passes
//   88.72, and h5_diff says allclose true.
// - Make x `{ fill = "randn", ... }` in the three cumsum plans: the totals
//   cross zero, so ulp.max jumps while max_abs stays small.
// - Run softmax_stable twice and h5_diff the two out_y: every element is
//   exact, because the kernel has no atomics, and the digests agree.
// - Call section 3's h5_diff with rtol 1e-5: allclose turns true, because
//   the verdict moves with the tolerance and the ULPs do not.
