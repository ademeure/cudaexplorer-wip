// LESSON 02-02: Why does this row wait? Control words, the latency pane, pipelines and banks.
// GPU: RTX PRO 6000 (sm_120a). Plans: exp2_poly.toml, poly_eval.toml.
//
// A SASS row issues late because it waits for a load (its control word says so), for an
// arithmetic result a few rows back (the stalls between cover it), or for the register file.
// sass_deps, the latency pane, sass_pipe and sass_banks name each reason with no GPU, and ktime
// then measures what the wait really was.
//
// Sections:
//   1. One load, then a chain of FFMAs
//   2. Replaying the warp
//   3. Nine loads and four chains
//   4. Register banks and the reuse cache
//   5. Try it
//
// The captures are in captures/. Run the steps with `python3 install.py --mcp URL --only 02-02`.
// Only the two ktime steps use the GPU. This ASCII file writes the tools' middle dot as ".".

#include "common/lessons.cuh"

// ============================================================================
// 1. One load, then a chain of FFMAs
// ============================================================================
// exp2_poly computes 2^x with a degree-6 polynomial in Horner form: one load, six FFMAs that
// each need the one before, and one store. The plan runs 4M values, most in [-1, 1].

extern "C" __global__ void exp2_poly(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];           // the one load
    float p = 1.5403530e-4f;        // ln2^6 / 6!
    p = fmaf(p, v, 1.3333558e-3f);  // ln2^5 / 5!
    p = fmaf(p, v, 9.6181291e-3f);  // ln2^4 / 4!
    p = fmaf(p, v, 5.5504109e-2f);  // ln2^3 / 3!
    p = fmaf(p, v, 2.4022651e-1f);  // ln2^2 / 2!
    p = fmaf(p, v, 6.9314718e-1f);  // ln2
    p = fmaf(p, v, 1.0f);
    y[i] = p;
}

// `sass_textedit {dump_only: true, ctrl: {spans: true}}` prints each row's control word
// (captures/01_exp_ctrl.txt):
//     [0xd0] {S1 W3 R- B1}   LDG.E.CONSTANT R2, desc[UR4][R2.64];
//     [0xf0] {S4 Y W- R- B3} FFMA R9, R2, R9, 0.0013333557872101664543;
// S<n> is the stall before the next row may issue, and Y lets the warp yield. A row with an
// unknown latency sets one of six scoreboards: W<k> is released when its result lands, R<k> once
// its sources are read, and B<k> lists the scoreboards a row waits on. So the LDG sets scoreboard
// 3, the first FFMA waits on it, and the other FFMAs wait on nothing: an FFMA's fixed latency is
// covered by the stall of 4. idx, the 0-based row the tools print, is the address / 16 (the
// web UI counts from 1). The rows are FFMA, not FFMA.FTZ, because the course keeps denormals.
// `sass_deps {idx: 15}` names the rows behind the first FFMA: R2 from the LDG at [13], R9 from
// the HFMA2 at [10], and scoreboard 3 set by the LDG alone (captures/02_exp_deps.txt).

// ============================================================================
// 2. Replaying the warp
// ============================================================================
// The SM Latency Model replays one warp through the listing. Stalls come from the control words
// and are exact, while a scoreboard wait costs what the timing law says, with a global-load
// latency you pick. It is a model, so the section ends with ktime.
//
// The build stores a class table (`artifact_slice {fields: ["latency.model", ...]}`,
// captures/03_exp_stored.json). Every class names its source: memory_global is 347 cycles,
// measured on sm_120a, assuming an L2 hit, and fma 4. cache_levels offers L2 (347) and DRAM (507)
// but no single L1 number, and `cannot_say` lists what the model is blind to: other warps unless
// you ask for them, cache behaviour, and scoreboard state across blocks.
// `sass_pipe` walks the warp at the arch's default global load, sm_120a's measured L1 hit of 36
// cycles (captures/04_exp_l1.txt). The LDG at [13] issues at cycle 101, so the first FFMA at [15]
// waits on scoreboard 3 until 101 + 36 = 137, and the EXIT issues at 163. Earlier, the IMAD at [5]
// waits on scoreboard 0 for the S2UR at [2], and the IMAD.WIDE at [12] for the constant load at [8].
// With `format: "tsv", rows: [8, 23]`, the why, sb and setter_idx columns say the same row by row
// (captures/05_exp_l1_rows.json). mem_cycles sets the global load's latency:
//   mem_cycles  first FFMA  EXIT
//   1           108         134      captures/08_exp_ideal.txt
//   36          137         163      captures/04_exp_l1.txt
//   300         401         427      captures/06_exp_l2.txt
//   700         801         827      captures/07_exp_dram.txt
// Only the load's wait moves. At 1 cycle the FFMA issues as soon as the stalls let it, which no
// cache can beat. The presets are fixed what-ifs, so 300 and 700 are not the stored 347 and 507.
// The SM Latency Timeline draws this walk too, and a block selection keeps earlier blocks' loads.
// `ktime {quick: true}` measures it (lesson 04-01). It blames the same FFMA at 0xf0, with a median
// wait of about 1,400 cycles from DRAM (captures/09_exp_ktime_cold.json) and about 850 with
// `l2_start: "warm"` (captures/10_exp_ktime_warm.json), against the model's 700 and 300 for one
// warp alone. The gap is on cannot_say's list: 131,072 warps share the memory system. Read the
// model for the structure, and ktime for the cycles.

// ============================================================================
// 3. Nine loads and four chains
// ============================================================================
// poly_eval runs four independent Horner chains of 7 FFMAs, one per value of a float4, with its 8
// coefficients loaded from memory. Each FFMA reads three registers.

extern "C" __global__ void poly_eval(const float4* __restrict__ x, const float* __restrict__ coef,
                                     float4* __restrict__ y, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float c[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) c[k] = coef[k];
    const float4 v = x[i];
    float4 r = make_float4(c[7], c[7], c[7], c[7]);
#pragma unroll
    for (int k = 6; k >= 0; --k) {
        r.x = fmaf(r.x, v.x, c[k]);
        r.y = fmaf(r.y, v.y, c[k]);
        r.z = fmaf(r.z, v.z, c[k]);
        r.w = fmaf(r.w, v.w, c[k]);
    }
    y[i] = r;
}

// The dump holds 28 FFMAs, 8 LDG.E.CONSTANT and one 128-bit load of x, sharing four scoreboards:
// x, c7 and c6 set scoreboard 2, and c3 to c0 all set 5 (captures/11_poly_dump.txt).
// sass_deps shows three kinds of wait. [21], the first FFMA, waits on scoreboard 2, and its
// "also covers" names a fourth load queued in the same in-order queue
// (captures/12_poly_deps_first.txt). [34], the first row that needs c3, waits on scoreboard 5 and
// so on all four loads that set it (captures/13_poly_deps_sb5.txt). [38] reads [34]'s result and
// waits on nothing, the stalls between cover it (captures/14_poly_deps_chain.txt).
// `sass_pipe` walks one warp through the pipelines, assuming an L1 hit of 36 cycles
// (captures/15_poly_pipe.txt). t is the issue cycle and `why` what set it:
//     [21]  163 fma           sb2(15)    FFMA R16 ...   the x load: 115 + 36, and 12 for its 128 bits
//     [34]  177 fma           gap(33)    FFMA R19 ...   scoreboard 5 is clear: [20] landed at 139 + 36
//     [38]  182 fma           bank(37)   FFMA R19 ...   the collector still reads [37]
// Every other FFMA runs on the heavy FMA pipe. `sass_pipes {arch: "sm_120a"}` says FFMA is
// "fma(heavy|lite)" and IMAD.WIDE "fma(heavy)", measured by NCU (captures/18_poly_pipes.json).
// `mem_cycles: 500` moves every FFMA by 464 cycles, [21] to 627 (captures/16_poly_pipe_mem.txt),
// and `warps: 4` adds the multi-warp span for four warps per SMSP, "block span 518 cycles"
// (captures/17_poly_pipe_warps.txt). In the web UI, the SASS pane's `pipe` toggle opens this walk.

// ============================================================================
// 4. Register banks and the reuse cache
// ============================================================================
// Two operands in one register bank cannot be read in the same cycle, and sm_120a has two banks,
// by parity. `.reuse` keeps an operand in the collector's cache for that slot, so the next row
// reading the same register in the same slot skips the register file.
//
// `sass_banks {rows: [21, 50]}` counts the 28 FFMAs' reads (captures/19_poly_banks.txt):
//     [21] 2/1 - 1 0  FFMA R16, R3.reuse, R4, R2.reuse
//     [22] 0/1 R3.A,R2.C 0 0  FFMA R18, R3.reuse, R5, R2.reuse
// 2/1 is reads per bank, even then odd, and [22] hits R3 and R2 in the cache. The last two columns
// are the conflict cycles and the stall they cost: [21]'s one conflict cycle costs nothing.
// `sass_range {rows: [21, 50]}` is the pane's footer: 29 insns, 30 stall cycles, 4 waits on a
// global load, and "bank +3 cy on 3 rows" from sass_pipe's walk (captures/20_poly_range.txt).
// `bank_stall_hides: true` lets a stall hide a bank read, and here the sums stay the same
// (captures/21_poly_range_hides.txt). Three cycles in the FFMAs' 32, from [21] at 163 to [49] at
// 195: the loads are the problem.

// ============================================================================
// 5. Try it
// ============================================================================
// - Make exp2_poly compute two values a thread, two loads and two chains.
//   At "l2" the two waits should overlap, so the chain grows by far less than 300 cycles.
// - Run `sass_pipe {function: "exp2_poly", format: "tsv", perspectives: true}` with the kernel name.
//   Compare the scoreboard waits at each memory latency.
// - Pass poly_eval's coefficients as eight float parameters.
//   They come from the constant bank, and sass_banks shows fewer reads from the file.
// - `sass_pipe {mem_cycles: 300}` is the L2-hit what-if.
//   [21] and [34] move by 264 cycles, and the gaps between the FFMAs stay.
