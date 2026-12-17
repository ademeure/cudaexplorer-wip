// LESSON 01-01: Launch plans: the inputs, the launch and the answer a run is judged by.
// GPU: L4 (sm_89). Plans: row_cumsum.toml, row_softmax.toml, row_softmax@attn.toml,
// fp8_dequant.toml, fp8_dequant@known.toml.
//
// A kernel's signature does not say how many blocks to launch, what goes in its buffers or what
// should come out. Its launch plan does: a TOML file named after the function, read by every GPU
// verb, and checked when you save it, so a plan that does not add up is refused before any GPU.
//
// Sections:
//   1. Your first plan: a running sum, a pass, a fail and a refused save
//   2. A small plan and a real one, checked before any GPU runs
//   3. Quantized data, and a plan made from another
//   4. Plans written in python, and why an agent cannot save one
//   5. Try it
//
// The captures are in captures/. Run the steps with `python3 install.py --mcp URL --only 01-01`.
// The course builds with --no-fast-math, so pass that flag to reproduce a capture from a copy.

#include "common/lessons.cuh"

// ============================================================================
// 1. Your first plan
// ============================================================================
// row_cumsum is a running sum along each row plus a carry-in (a Hillis-Steele scan in shared
// memory, one block per row). The plan feeds x = 0..7 on two rows and a carry of 1000, so the
// answer is y[c] = 1000 + c (c + 1) / 2, sixteen numbers written into the plan itself.

extern "C" __global__ void row_cumsum(const float* __restrict__ x, const float* __restrict__ carry,
                                      float* __restrict__ y, int cols) {
    extern __shared__ float s[];                        // cols floats: the plan's smem
    const int c = threadIdx.x;                          // one thread per element of the row
    const size_t at = (size_t)blockIdx.x * cols + c;    // one block per row
    s[c] = c < cols ? x[at] : 0.0f;
    __syncthreads();
    for (int d = 1; d < blockDim.x; d <<= 1) {          // Hillis-Steele inclusive scan
        const float v = c >= d ? s[c - d] : 0.0f;
        __syncthreads();
        s[c] += v;
        __syncthreads();
    }
    if (c < cols) y[at] = carry[blockIdx.x] + s[c];
}

// The guess: `plan_generate {function: "row_cumsum", comments: true}` reads the roles from the
// signature (a const pointer is an input) but no size, so its note lists block, grid and cols as
// placeholders. Every key carries a comment, so it is also a reference card
// (captures/01_cumsum_default.txt).
// The saved plan, row_cumsum.toml, names each size once in [dims] (rows 2, cols 8), and grid =
// "rows", block = "cols" and smem = "cols * 4" are expressions of them. Each pointer gets a fill
// (seq with wrap, const, zero), and [expected] holds the sixteen answers with atol = rtol = 0.
// `plan` reads it back evaluated: counts are numbers (x 16, carry 2), fills stay recipes, and
// [expected] became the dataset ref_y (captures/02_cumsum_saved.json).
// `run {dry_run: true}` stops at the launch, grid [2,1,1], block [8,1,1] and shmem 32, and
// launch_from says "plan" for each value (captures/03_cumsum_dry_run.json).
// `run {detail: "full"}` passes, exact with n_bad 0 of 16 (captures/04_cumsum_pass.json). The
// worker judges the whole buffer, and readback only brings x and y back for you to read.
// With `input: {per_buffer: {carry: {pattern: "constant", value: 999}}}` the run fails, every
// element off by 1.0, and first_diffs starts at index 0 (captures/05_cumsum_fail.json). The
// request's input covers this run only, so launch_from.input says "request+plan".
// A save that does not add up is refused by name, and the last good plan stays active. 15
// numbers for 16 outputs is plan_broken at stage contract (captures/06_cumsum_short_expected.json),
// and `std = 2.0` on a seq fill is refused too (captures/07_cumsum_wrong_key.json).
// In the web UI, the Plan tab edits row_cumsum.toml and checks it as you type.

// ============================================================================
// 2. A small plan and a real one, checked before any GPU runs
// ============================================================================
// row_softmax stages each row in shared memory, takes its max, then exp and sum, then divides.
// row_softmax.toml is the plan "main", two rows of 0..7 with an answer. row_softmax@attn.toml is
// the plan "attn", 64 rows of 16384 scores with no [expected]. `plan: "attn"` picks it on any verb.

extern "C" __global__ void row_softmax(const float* __restrict__ x,
                                       float* __restrict__ y, int cols) {
    extern __shared__ float row[];                    // the plan's smem
    const float* xr = x + (size_t)blockIdx.x * cols;  // one block per row
    float* yr = y + (size_t)blockIdx.x * cols;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        row[c] = xr[c];                               // the only read of x
        m = fmaxf(m, row[c]);
    }
    m = block_max(m);
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float e = __expf(row[c] - m);           // at most 1: no overflow
        row[c] = e;
        s += e;
    }
    s = block_sum(s);
    const float inv = 1.0f / s;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = row[c] * inv;
}

// `plan_eval` evaluates without saving: dims {cols 8, rows 2, threads 32}, and y is held to ref_y
// within atol 1e-06 (captures/08_softmax_eval.json). For attn, x holds 1048576 elements and there
// is no expected answer (captures/09_softmax_eval_attn.json).
// `launch_preview` runs run's own resolver with no GPU. Main is grid [2,1,1], block [32,1,1] and
// shmem 32 (captures/10_softmax_preview.json). Attn is 64 blocks of 1024 threads with 65536 bytes
// of shared memory, from {name: "attn", hash8: "3095612a"} (captures/11_softmax_preview_attn.json).
// A project keeps its own copy of each plan. `project_run {dry_run: true}` reads it and shows the
// same hash8 (captures/12_softmax_project_plan.json), and two hashes that differ are two plans.
// Four launches that cannot work, each refused with no GPU:
// - dims in a request, dims_needs_plan: edit the plan instead
//   (captures/13_softmax_dims_request.json)
// - threads = 2048, "block has 2048 threads (max 1024)"
//   (captures/14_softmax_too_many_threads.json)
// - cols = 65536, 262144 bytes of shared memory, over 233472
//   (captures/15_softmax_too_much_smem.json)
// - `col` for `cols`, "no such parameter", with the real list
//   (captures/16_softmax_misnamed_arg.json)
// These are the run's limits only. The L4's lower per-block limit and the kernel's own rules
// (block_sum needs a multiple of 32 threads) are not checked, so read `params` before you run.
// The run launches what the preview said and passes, n_bad 0 of 16, the largest difference about
// 3.7e-09 from __expf (captures/17_softmax_run.json).

// ============================================================================
// 3. Quantized data, and a plan made from another
// ============================================================================
// fp8_dequant decodes DeepSeek-V3's FP8 weights: E4M3 codes with one ue8m0 scale byte e, meaning
// 2^(e - 127), per 128 x 128 block. It loads four codes at once through a `const unsigned*`. It has
// three plans: known (sixteen codes a person can check), main (a random weight drawn by the
// quantized fills) and uniform (made from main in this section).

// Decodes one OCP E4M3 code (exponent bias 7). The format has no infinities.
__device__ __forceinline__ float e4m3(unsigned b) {
    const unsigned em = b & 0x7fu;
    const float mag = em < 8u ? (float)em * 0.001953125f          // subnormal: m * 2^-9
                              : __uint_as_float((em + 960u) << 20); // 2^(E - 7) * 1.mmm
    return (b & 0x80u) ? -mag : mag;
}

extern "C" __global__ void __launch_bounds__(256)
fp8_dequant(const unsigned* __restrict__ q, const unsigned char* __restrict__ sexp,
            float4* __restrict__ y, int rows, int cols, int blk) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;       // this thread's 4 codes
    const int r = blockIdx.y;
    if (4 * c4 >= cols) return;
    const size_t at = (size_t)r * (cols / 4) + c4;
    const unsigned w = q[at];                                    // 4 codes in one 32-bit load
    const unsigned e = sexp[(r / blk) * ceil_div(cols, blk) + 4 * c4 / blk];
    const float s = __uint_as_float(e << 23);                    // ue8m0 byte e: 2^(e - 127)
    y[at] = make_float4(e4m3(w & 0xffu) * s, e4m3(w >> 8 & 0xffu) * s,
                        e4m3(w >> 16 & 0xffu) * s, e4m3(w >> 24) * s);
}

// `plan` lists the function's plans with their hash8s. Main sets dtype = "uint8", so q is counted
// in codes ("n = 2097152 is 524288 unsigned int"), and q's e4m3_randn and sexp's
// e4m3_randn_scales share std 0.02, lo 114, hi 116, pair 1 and seed 7 (captures/18_fp8_plans.json).
// The known plan gives q as four u32 words, low byte first (0x7EB84038 holds 38 40 B8 7E). 0x38
// is 1.0, 0x7E is 448, and 0x01 is 2^-9, which the second block's scale of 4 makes 0.0078125. y
// comes back exact, 1 2 -1 448 0.0078125 0 2 -8 | 1.5 3 0.015625 -448 3 5 16 -2
// (captures/19_fp8_known.json).
// Main has no reference, so its run only "ran" (captures/20_fp8_main.json). `h5_stats` on the
// stored out_y, with no GPU, finds 2097152 elements, no NaN and a std of about 0.01995 against the
// fill's 0.02 (captures/21_fp8_stats.json): codes and scales drawn as one pair decode together.
// `plan {plan_name: "uniform", copy_from: "fp8_dequant", source: "[args] ..."}` lays new fills
// over main's file, merged: ["args"] (captures/22_fp8_copy.json), and `run {plan: "uniform"}`
// runs it by name (captures/23_fp8_uniform.json).
// Refused: main without its dtype, "fill 'e4m3_randn' is u8 only" (captures/24_fp8_no_dtype.json),
// a sexp sized for one block-row, "['nrb'] differ" from q (captures/25_fp8_bad_pair.json), and
// `plan: "nope"`, plan_not_found with nothing built or run (captures/26_fp8_no_plan.json).

// ============================================================================
// 4. Plans written in python, and why an agent cannot save one
// ============================================================================
// A plan may also be python, which can compute what TOML cannot. Python runs on the serve's
// machine, so only the human at that machine may save it. Nothing here runs on a GPU.
// `plan_convert {to: "python"}` shows the main plan as an init_once() dict, unsaved
// (captures/27_python_convert.txt). A header module, here row_shapes, holds python that many
// plans share, and the steps ask about it four ways:
// - plan_header on a TOML plan is refused, toml imports nothing
//   (captures/28_python_header_toml.json)
// - plan_header {header: "row_shapes"} reads it: exists false (captures/29_python_header_read.json)
// - saving the header stops at stage trust with code plan_trust and writes nothing
//   (captures/30_python_header_save.json)
// - saving a python plan that imports it stops the same way (captures/31_python_plan.json)
// Both saves name this request's principal 'unknown', not the local human on a loopback
// connection. Under trust.local_python "ask", the local human grants a plan with plan_trust, which
// pins the sha256 of the plan and its header, and plan_trust refuses every principal that is not
// human. An agent's way to a computed reference is a reference kernel and same_as (lesson 01-02).

// ============================================================================
// 5. Try it
// ============================================================================
// - In row_cumsum.toml set rows = 3 and keep [expected].
//   The save is refused (16 numbers for 24 outputs) and the old plan keeps running.
// - Set cols = 2048 and drop [expected].
//   plan_eval says "block has 2048 threads (max 1024)": a longer row needs a loop, not a block.
// - Preview the attn plan with block: 512 in the request.
//   launch_from says block "request", and every other value still says "plan".
// - In the known plan make the code 0x7E a 0x7F, a NaN in E4M3.
//   e4m3() has no NaN case, so y[3] decodes to 480 and the run fails at index 3.
