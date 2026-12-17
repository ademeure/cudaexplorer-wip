// LESSON 02-01: What the build costs in registers, and which source made each SASS row.
// GPU: L4 (sm_89). Plans: router_v1_arrays.toml, router_v2_registers.toml,
// router_v3_capped.toml, softmax_rows.toml.
//
// Every build answers two questions before anything runs: what each kernel costs (registers,
// local memory, the peak of live registers), and where each SASS row came from (which line,
// which part of it, which inlined helper). This lesson reads both from one build of this file,
// and ends by joining them: which value of the source each register holds.
//
// Sections:
//   1. Registers, local memory and spills
//   2. Which sub-expression made each row
//   3. Rows from somewhere else
//   4. Which value lives in which register
//   5. Try it
//
// The captures are in captures/. Run the steps with `python3 install.py --mcp URL --only 02-01`.
// Only the three runs of section 1 use the GPU. This ASCII file writes the tools' middle dot as "."
// and their angle quote between stack frames as ">".

#include "common/lessons.cuh"

// ============================================================================
// 1. Registers, local memory and spills
// ============================================================================
// A mixture-of-experts router: each token reads its 64 expert logits, keeps a running softmax and
// the 8 largest logits with their experts, and writes the 8 weights and ids. Three versions:
//   router_v1_arrays     insert_shift moves entries to a position known only at run time
//   router_v2_registers  insert_carry carries the value down an unrolled loop, constant indices
//   router_v3_capped     router_v2's code under __launch_bounds__(256, 6)

#define E 64  // experts
#define K 8   // experts kept per token

// The online softmax: a running maximum m and sum s, the same in all three.
__device__ __forceinline__ void softmax_step(float& m, float& s, float v) {
    const float m2 = fmaxf(m, v);
    s = fmaf(s, __expf(m - m2), __expf(v - m2));
    m = m2;
}

// Version 1's insertion. pos is known only at run time, so best[] and who[]
// need addresses, and a register has no address.
__device__ __forceinline__ void insert_shift(float* best, int* who, float v, int e) {
    int pos = K;
    while (pos > 0 && best[pos - 1] < v) {
        if (pos < K) { best[pos] = best[pos - 1]; who[pos] = who[pos - 1]; }
        --pos;
    }
    if (pos < K) { best[pos] = v; who[pos] = e; }
}

// Versions 2 and 3's insertion. The loop is unrolled, so every best[k] names
// a fixed slot and the arrays can live in registers.
__device__ __forceinline__ void insert_carry(float* best, int* who, float v, int e) {
    float c = v;
    int id = e;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        if (c > best[k]) {
            const float bv = best[k]; const int bi = who[k];
            best[k] = c; who[k] = id; c = bv; id = bi;
        }
    }
}

// One thread per token: its 64 logits in, its 8 best experts and their
// weights out. `carry` picks the insertion.
__device__ __forceinline__ void route(const float* __restrict__ logits, float* __restrict__ top_w,
                                      int* __restrict__ top_e, int tokens, bool carry) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;
    float best[K];  // the K largest logits so far, largest first
    int who[K];     // and their experts
#pragma unroll
    for (int k = 0; k < K; ++k) { best[k] = -INFINITY; who[k] = -1; }
    float m = -INFINITY, s = 0.0f;
#pragma unroll 1
    for (int e = 0; e < E; ++e) {
        const float v = logits[t * E + e];
        softmax_step(m, s, v);
        if (carry) insert_carry(best, who, v, e); else insert_shift(best, who, v, e);
    }
    const float inv = __fdividef(1.0f, s);
#pragma unroll
    for (int k = 0; k < K; ++k) {
        top_w[t * K + k] = __expf(best[k] - m) * inv;  // the k-th best expert's weight
        top_e[t * K + k] = who[k];
    }
}

extern "C" __global__ void router_v1_arrays(const float* __restrict__ logits, float* __restrict__ top_w,
                                            int* __restrict__ top_e, int tokens) {
    route(logits, top_w, top_e, tokens, false);
}

extern "C" __global__ void router_v2_registers(const float* __restrict__ logits,
                                               float* __restrict__ top_w, int* __restrict__ top_e,
                                               int tokens) {
    route(logits, top_w, top_e, tokens, true);
}

// Six blocks of 256 threads on one SM leave each thread at most 42 of the
// SM's 65536 registers, and ptxas rounds that down to a cap of 40.
extern "C" __global__ void __launch_bounds__(256, 6)
router_v3_capped(const float* __restrict__ logits, float* __restrict__ top_w, int* __restrict__ top_e,
                 int tokens) {
    route(logits, top_w, top_e, tokens, true);
}

// `project_build {nvcc_flags: ["--no-fast-math"]}` holds one row per kernel in `kernels[]`
// (captures/01_build.json):
//   router_v1_arrays     registers 27, stack_bytes 64, local_mem "arrays": ldl 7, stl 8, dyn 7
//   router_v2_registers  registers 41, stack_bytes 0, local_mem "none", live_peak 39
//   router_v3_capped     registers 40, reg_cap 40, stack_bytes 8, local_mem "spills": ldl 1, stl 1
// Local memory is per-thread memory in DRAM, cached like global memory. ldl and stl count LDL and
// STL rows, and dyn those with a run-time address. "arrays" means the PTX declared them (best and
// who, 64 bytes), "spills" that ptxas had to, because version 3's cap of 40 is under the 41 that
// version 2 needs. live_peak is the most general registers live at once, and live_top names its
// lines: version 1 peaks in the epilogue, version 2 inside the loop, where all 16 values are now
// registers. local_mem.top names the lines with the most LDL and STL.
// `sass_textedit {function: "router_v3_capped", dump_only: true}` shows the one spill: t is
// stored (STL [R1], R2) before the loop and reloaded (LDL.LU R25, [R1]) after it, because only the
// epilogue needs it (captures/02_router_spill_sass.txt). That is about the cheapest spill there is.
// The rows read FADD and FMUL, not .FTZ: CUDA Explorer's default is fast math, but the course
// builds with --no-fast-math, which keeps denormals.
// The three plans fill the same inputs, so versions 2 and 3 run with same_as against version 1 and
// are identical. Version 1 takes about 136 us and versions 2 and 3 about 33 us each, so the local
// arrays cost four times the run, and the spill nothing (captures/03_router_run_arrays.json,
// captures/04_router_run_registers.json, captures/05_router_run_capped.json).

// ============================================================================
// 2. Which sub-expression made each row
// ============================================================================
// -lineinfo gives each row one line, too coarse for a line with a subtraction, an exponential and
// a sum. CUDA Explorer compiles a split copy of the file with one operation per line, proves it
// compiles to the same machine code, and attributes each row to its sub-expression, a "part".
// softmax_rows gives one warp to each row of 128 logits and takes the reciprocal with __frcp_rn,
// which stays correctly rounded under any math flags.

extern "C" __global__ void softmax_rows(const float* __restrict__ x, float* __restrict__ y, int rows) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * 128;
    float v[4], m = -INFINITY;
    for (int k = 0; k < 4; ++k) { v[k] = xr[lane + 32 * k]; m = fmaxf(m, v[k]); }
    m = warp_max(m);
    float s = 0.f;
    for (int k = 0; k < 4; ++k) { v[k] = __expf(v[k] - m); s += v[k]; }
    s = warp_sum(s);
    const float inv = __frcp_rn(s);
    for (int k = 0; k < 4; ++k) y[(size_t)row * 128 + lane + 32 * k] = v[k] * inv;
}

// The build of section 1 says `verified: true` and `identical: true`, and its notes say "all 31
// statement(s) split across 2 file(s); machine code verified identical (instruction text +
// 128-bit encodings + ...)" (captures/01_build.json). Only because the bytes match may the split
// copy's lines stand for yours. Helpers are "tracked verbatim", kept whole.
// `artifact_slice {fields: ["files"]}` returns the split copy, each temporary commented with the
// expression it stands for (captures/06_softmax_split_source.txt).
// `sass_provenance {rows: false}` lists the groups of the kernel's 150 rows, the 10 dead rows at
// its end left out (captures/07_softmax_groups.txt):
//     54  l:<this file>:<the closing brace>  direct 54
//     20  p:126  __expf(v[k] - m)            direct 20
//     10  p:118  warp_max(m)                 direct 0, via inlining 10
// A key is p:<n> for a part (numbered through the whole file), l:<file>:<line> for a line with no
// part, or r:<file>:<line> for a line no loaded file holds, such as CUDA's own headers.
// With `opcodes: true`, p:126 owns FMUL 12, FSETP.GEU.AND 4 and MUFU.EX2 4: under IEEE math __expf
// costs five rows a value, the extra three keeping a tiny result as a denormal
// (captures/08_softmax_opcodes.txt).
// Rows 35 to 50 in the plain -lineinfo view all belong to the exponentials' line, [1/28] to
// [16/28] (captures/09_softmax_plain_window.txt). The split view names two parts of it, `v[k] - m`
// at [35] and `__expf(v[k] - m)` from [39] (captures/10_softmax_split_window.txt). The rows and
// addresses are the same in both views, because the two builds are one machine code.

// ============================================================================
// 3. Rows from somewhere else
// ============================================================================
// Some of softmax_rows' rows were written in another file, and some in no file you can open. This
// section reads them with no new kernel.
//
// `sass_provenance {key: "p:118"}` lists warp_max(m)'s 10 rows, each with its stack, outermost
// first: this file's call, then lessons.cuh:30 (the `*` frame, the deepest in the project), then
// sm_30_intrinsics.hpp:448(raw), a header the build does not hold (captures/11_softmax_inline_chain.txt).
// The closing brace owns 54 rows, idx 96 to 149: EXIT and everything after it, which is
// __frcp_rn's slow path, a subroutine. `rows: [61, 90]` shows the call side, CALL.REL.NOINC
// `($__internal_0_$__cuda_sm20_rcp_rn_f32_slowpath)` [7/14] beside MUFU.RCP [10/14], both owned
// by __frcp_rn(s) (captures/12_softmax_slow_path.txt). The CALL runs only for extreme s.
// The line that declares v and m makes no instruction, so `by: "line"` with its key refuses with
// unknown_group, and detail.keys lists the 14 keys the kernel has (captures/13_softmax_no_group.json).
// `sass_range {rows: [25, 35], opcodes: true}` is the SASS footer's sums over warp_max's rows: "10
// insns . 35 stall cy . SB waits 0 global load . 5 other . bank +0 cy on 0 rows"
// (captures/14_softmax_range.txt). The stall sum is a floor, not a time, each FMNMX waits on the
// SHFL.BFLY before it ("other"), and the bank model charges these rows nothing (lesson 02-02).

// ============================================================================
// 4. Which value lives in which register
// ============================================================================
// Two per-row columns and the register map, for router_v3_capped, the version with the spill.
//
// `sass_textedit {columns: ["live", "bif"]}` adds a table keyed by idx (captures/15_router_live.txt):
//   idx 5 (the STL) live 2, idx 32 (the LDG) live 27 and bif 128, idx 60 live 44 (the maximum),
//   idx 121 (after the loop) live 22
// `live` is nvdisasm's count at the row, predicates and uniform registers included, so it can
// pass the kernel's 40. `bif` is the bytes of global loads in flight per warp, 32 lanes x 4
// bytes from the LDG until row 44 reads the result.
// nvcc emits no variable-to-register table for optimized code, so CUDA Explorer builds one from the
// split build: a value's home is the destination of the last row attributed to its line, and every
// claim carries its rows as evidence. `artifact_slice {fields: ["register_map"]}` returns it
// (captures/16_router_regmap.json): t lives in R2, which the spill stores; logits[t * E + e] in R36,
// the LDG's destination; fmaxf(m, v) in R22, because a later move on the same line wins; and
// `c > best[k]`, unrolled 8 times, is flagged unrolled_suspect rather than guessed. In the web UI
// the register pane holds the map, and hovering a register in the SASS pane says what it holds.

// ============================================================================
// 5. Try it
// ============================================================================
// - Make K 16.
//   Version 2 needs far more than 40 registers, and version 3's local_mem.top names loop lines.
// - Write `#pragma unroll 1` over insert_carry's loop.
//   k is a run-time index again, so version 2's kind goes back to "arrays".
// - Give version 3 __launch_bounds__(256, 4).
//   The cap rises above 41, so the spill and reg_cap both go.
// - Write `1.f / s` for softmax_rows' reciprocal and build with --use_fast_math.
//   It becomes one MUFU.RCP, so the CALL goes and the closing-brace group shrinks to EXIT.
