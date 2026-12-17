// LESSON 10-01: Kernels in several files, and launch chains: projects and program plans.
// GPU: L4 (sm_89). Plans: l2norm_rows.toml, partial_sums.toml, final_sum.toml,
// partial_sums_vec.toml; the programs are in lesson.json's save steps.
//
// A CUDA Explorer project is one document of files (by relative path) and
// targets, each a main .cu compiled as one translation unit into an
// ordinary artifact. A program plan is a launch list across a project's
// kernels, run and judged as one chain. This course is itself a project,
// and this file is one of its targets.
//
// Sections:
//   1. The course is a project: a kernel whose helpers live in a header.
//   2. A project of your own: a write-back, a conflict, a delete.
//   3. Two kernels, one answer: a grid-wide sum as a program plan.
//   4. One stage at a time: a step alone, a stage's cost, a swap.
//   5. Try it.
//
// Captures are in captures/; run the steps with the target 10-01_projects_and_programs.

#include "common/lessons.cuh"

// ============================================================================
// 1. The course is a project
// ============================================================================
// The course project (id `lessons`) has one target per lesson, and every
// lesson includes common/lessons.cuh, which it holds once. Can CUDA Explorer
// build a target that spans two files, run it, and still say which line,
// the header's included, made each SASS row? l2norm_rows divides each row
// of x by its length, one warp a row. warp_sum, load4 and store4 come from
// common/lessons.cuh, and dot4 is this file's own.

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// y[r, :] = x[r, :] / |x[r, :]|: one warp per row of d floats (d % 128 == 0).
extern "C" __global__ void l2norm_rows(const float* __restrict__ x, float* __restrict__ y,
                                       int rows, int d) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * d;
    float ss = 0.f;
    for (int c = lane * 4; c < d; c += 128) {
        const float4 v = load4(xr + c);
        ss += dot4(v, v);
    }
    const float inv = rsqrtf(warp_sum(ss) + 1e-12f);
    float* yr = y + (size_t)row * d;
    for (int c = lane * 4; c < d; c += 128) {
        float4 v = load4(xr + c);
        v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
        store4(yr + c, v);
    }
}

// `project_build {id, target, gpu_type: "L4"}` lists each kernel with its
// registers: l2norm_rows takes 40, live peak 36, and live_top names lines
// in both files. Its notes say load4 is "tracked verbatim" (nothing of its
// own to split) and dot4 "SPLIT through the call site", and that the proof
// covered both files: verified and identical are true
// (captures/01_proj_build.json). `project_entries {id}` lists every target's
// kernels as target::name, with file, line and parameters
// (02_proj_entries.json). `plan {project, target, function}` reads the plan
// the project keeps, l2norm_rows.toml, and `project_run` runs it, with
// launch_from naming where each field came from (03_proj_plan.json,
// 04_proj_run.json). `sass_provenance {by: "line"}` groups rows by line:
// `ss += dot4(v, v);` owns its rows and dot4's "via inlining", and the
// lines of load4, store4 and warp_sum in lessons.cuh own the LDG.E.128,
// STG.E.128 and SHFL.BFLY rows; (raw) marks a CUDA header the project does
// not hold
// (05_proj_by_line.txt). `project_trace` traces warp 0, and `trace_get
// {lanes: "0-3", lines: ...}` of the first loop shows each helper as one
// value at its call site: warp_sum(ss) is 500.1502380371094 on every lane
// (06_proj_trace.json, 07_proj_trace_rows.txt). In the web UI the source
// pane has a tab per file, and a SASS row of warp_sum opens the header.

// ============================================================================
// 2. A project of your own
// ============================================================================
// This section saves a small project, lessons_10-01_l2norm: the same kernel
// in l2norm.cu and its helpers in helpers.cuh, with the files in the step
// arguments. `project_save {project: {schema: "lineinfo-split/project@2",
// files, targets: [{id: "l2norm", main: "l2norm.cu"}]}}` saves the document,
// the one thing you write (captures/08_own_save.json). project_build takes
// `files` and `base_sha256`; if the document still equals your base, the
// edit is written before the build: write_back {wrote: ["helpers.cuh"]}
// (09_own_write_back.json). The edit touched a comment only, so sass_diff
// against this target finds 515 rows the same, 41 renamed_only and none
// changed. The 41 differ in a branch label, because nvcc numbers labels
// across a whole file, so read the stats, not the state (10_own_same_code).
// A second edit from the same old base is refused with stage "conflict",
// "write-back refused: helpers.cuh changed in the project document ...
// (never clobbered)" (11_own_conflict.json). `project_delete {dry_run:
// true}` lists what would go, and `expect_doc_sha256` makes the delete
// refuse if the document changed since; built kernels stay (12, 13).
// propose_version and checkout refuse a project target, and project_meta
// files a project under a picker heading ("Lessons" here).

// ============================================================================
// 3. Two kernels, one answer
// ============================================================================
// Blocks of an ordinary launch cannot wait for each other (lesson 04-04), so
// the simplest deterministic grid-wide sum takes two launches: stage 1
// writes one partial per block and stage 2 adds them. A program plan is the
// host's launch list as data: buffers declared once, steps in order as
// target::function, and the END state judged, with no main.cu.

// Stage 1: each block adds its share of x and writes one partial sum.
extern "C" __global__ void partial_sums(const float* __restrict__ x,
                                        float* __restrict__ partial, int n) {
    float s = 0.f;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        s += x[i];
    s = block_sum(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

// Stage 2: one block adds the partials into the total.
extern "C" __global__ void final_sum(const float* __restrict__ partial,
                                     float* __restrict__ total, int parts) {
    float s = 0.f;
    for (int i = threadIdx.x; i < parts; i += blockDim.x)
        s += partial[i];
    s = block_sum(s);
    if (threadIdx.x == 0) total[0] = s;
}

// x is 16 Mi floats of `seq` with wrap 16 (0 to 15, over and over), so every
// block sum is an integer below 2^24 and exact in any order. Each partial is
// 491520 = 15 x 2^15 and the total 125829120, both exact, so [expected]
// holds their sha256s before any run. The program sum_chain declares x,
// partial and total in [buffers] and two [[steps]]. `plan {project,
// program, source}` saves it, checking each step as an ordinary plan
// (captures/14_prog_save.json). `project_run {program, dry_run: "submit"}`
// shows ONE KernelBox item with two kernels sharing buffer 1 (partial), and
// clear_outputs false, so stage 1's sums reach stage 2 (15_prog_submit.json).
// `project_run {program, bench: true}` says "pass", partial and total
// matching byte for byte, and timing.chain.median_us about 271, both
// launches (16_prog_chain.json). x is an input, since no step writes it.
// `readback: "all"` refuses with program_no_readback, because a program
// returns each buffer's sha256, not its values (17_prog_no_readback.json).

// ============================================================================
// 4. One stage at a time
// ============================================================================
// A chain judged whole leaves three questions: what a stage does alone,
// what each costs, and whether one can be swapped without changing the
// answer. partial_sums_vec is stage 1 with 16-byte loads, the candidate.

// Stage 1, B: what changed is the load, four floats at a time (n % 4 == 0).
extern "C" __global__ void partial_sums_vec(const float* __restrict__ x,
                                            float* __restrict__ partial, int n) {
    float s = 0.f;
    const int stride = gridDim.x * blockDim.x * 4;
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += stride) {
        const float4 v = load4(x + i);
        s += (v.x + v.y) + (v.z + v.w);
    }
    s = block_sum(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

// `project_run {plan: {project, program: "sum_chain", step: 1}}` runs
// final_sum alone and gets 0.0, and its inputs_note says a step starts from
// the declared fills, not from earlier steps (captures/18_prog_alone.json).
// final_sum's own plan stands in a constant partial of 491520.0 and passes
// (19_prog_own_plan.json). KernelBox times only whole chains, so stage1_only,
// sum_chain without its last launch, takes about 268 us: stage 2 costs
// about 3 us, and stage 1 reads 64 MiB at about 250 GB/s (20 and
// 21_prog_s1_chain.json). sum_chain_vec swaps in partial_sums_vec, passes
// with the same sha256s, and takes about 265 us, because stage 1 was already
// near the memory's rate (22 and 23_prog_chain_vec.json). A program holds at
// most 64 steps and 16 buffers, its grid and block are integers, and
// compare: true checks it against a baseline (docs/LAUNCH_PLAN.md 1.9).

// ============================================================================
// 5. Try it
// ============================================================================
// - Add a target rowsum.cu to your document that includes helpers.cuh:
//   project_entries lists both targets, each kernel as target::name.
// - Swap the two [[steps]] of sum_chain: final_sum reads zeros, and the
//   verdict is "fail" on total.
// - Drop the `* 4` from partial_sums_vec's stride: threads read overlapping
//   runs, and `failed` names partial and total.
// - Fill x with randn: no sha256 is known in advance, so run the chain with
//   compare: true to check that it is at least deterministic.
