// LESSON 02-03: What an edit changed, which build this is, and whether to trust the decoding.
// GPU: L4 (sm_89). Plans: dequant.toml, row_inv_rms.toml, fir.toml, fir_norm.toml.
//
// Reading SASS raises three questions that are not about any one row. When
// you change a line, what did the change do to the machine code? When a
// file has -D knobs, which code does a given build compile, and where does
// its compile time go? And why should you believe the tools at all, when
// every view in CUDA Explorer rests on a decoder and an assembler that could
// be wrong? This lesson answers them in that order, with sass_diff, then
// defines_list and compile_advisor, then the two cross-checks crossval_asm
// and crossval_rw.
//
// Sections:
//   1. What one edit changed. Weight dequantization in three versions, each
//      built from an edit of this file, and sass_diff between them.
//   2. Which code a define set compiles. RMSNorm's per-row scale with -D
//      knobs: each knob's reach, the lines the preprocessor drops, a second
//      build, and where the compile time goes.
//   3. Whether to trust the decoding. A FIR filter, and the two proofs that
//      check CUDA Explorer's register model and assembler on every row,
//      built for the L4, where one proof fails, and for the RTX PRO 6000.
//   4. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. Only one step
// runs a kernel, on the L4 in section 2, and the others build, read the
// source or disassemble the cubin. To run the steps yourself, open the
// project "CUDA Explorer lessons" and pick the target 02-03_builds_and_proofs,
// or run `python3 install.py --mcp URL --only 02-03 --check` from the
// lessons directory.

#include "common/lessons.cuh"

// ============================================================================
// 1. What one edit changed
// ============================================================================
//
// A one-line edit can move code out of a loop, change every load, or do
// nothing at all, and the SASS is where you find out which. A plain text
// diff of two listings does not help much, because two builds of almost
// the same source number their registers and labels differently nearly
// everywhere. sass_diff first rewrites both listings the same way, then
// lines them up and answers in hunks (rows inserted, replaced or removed)
// and in resources (registers, live registers, local memory).
//
// dequant turns int8 weights back into floats, out = (q - zero) * scale,
// with one scale and one zero point for the whole tensor, in a grid-stride
// loop. Without __restrict__, the compiler must assume that a store to
// out[i] may change scale[0] or zero[0], so it reads both again on every
// pass. The section builds three versions of this one kernel:
//
//   version 1   the kernel as written below
//   version 2   `__restrict__` on every pointer
//   version 3   version 2 with `#pragma unroll 4` on the loop
//
// sass_diff compares two builds function by function, by name, so it
// cannot diff two kernels of one file. That is why the versions are edits
// of one kernel. Each step posts the edited file to project_build, which is
// what the source pane does when you edit and build, and the last step of
// the section posts this file's text back.

extern "C" __global__ void dequant(const signed char* q, const float* scale, const float* zero,
                                   float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = (q[i] - zero[0]) * scale[0];  // one scale and zero point per tensor
}

// Versions 1 and 2
//
// `project_build {id, target: "02-03_builds_and_proofs", gpu_type: "L4",
// nvcc_flags: ["--no-fast-math"]}` builds version 1 with IEEE math
// (captures/01_diff_v1.json). Its row for dequant says registers 16,
// live_peak 11 and local_mem "none", and the reply carries the version id
// that the diffs use. The id changes with every edit of this file, so the
// steps pass it on with $from and the lesson does not quote it.
//
// Version 2 is the same call with `files` holding this file with the
// pointers restricted (captures/02_diff_v2.json). dequant now needs 14
// registers and a live peak of 9. Every rebuild of a target answers with
// vs_previous: each number that moved, as now minus then, and nothing for
// the kernels that did not move. Here it lists dequant alone, registers -2
// and live_peak -2, with `lines` empty (no source line's LDL or STL count
// moved) and `live_lines` naming the lines whose live count did. Lines are
// matched by their text, so an edit above a line is not a change on it.
//
// What version 2 changed
//
// `sass_diff {a: <version 1's id>, b: <version 2's id>, function:
// "dequant"}` answers (captures/03_diff_restrict.json):
//
//     normalized: registers (R/UR/P/UP by first use), branch labels;
//       addresses/encodings stripped; RZ/PT/URZ/UPT, immediates,
//       c[bank][offset] kept semantic
//     summary: changed 13, added 2, removed 0, renamed_only 0, "differs"
//     a_insns 43, b_insns 43
//     equal    11 rows (MOV R1, c[0x0][0x28]; S2R R0, SR_CTAID.X; ...)
//     insert   b: LDG.E.CONSTANT R6, [R2.64]
//                 LDG.E.CONSTANT R7, [R4.64]
//     equal    the loop's label
//     replace  a: 13 rows, among them LDG.E R7, [R2.64]; LDG.E R11, [R4.64];
//                 LDG.E.S8 R8, [R8.64]
//              b: 11 rows, among them LDG.E.U8.CONSTANT R4, [R4.64];
//                 I2F.S8 R3, R4
//     equal    18 rows (ISETP.GE.AND P0, ...; @!P0 BRA ...)
//     resources: registers -2, live_peak -2
//
// Read the hunks in order. Two loads were inserted before the loop's
// label, outside the loop, so scale[0] and zero[0] are now read once per
// thread. They are LDG.E.CONSTANT, the read-only load that a const
// __restrict__ pointer allows. Inside the loop, version 1 loaded three
// values per element and version 2 loads one. So the loads were hoisted,
// nothing was vectorized, and the change cost nothing, 2 registers fewer
// (`resources` is b minus a). An equal run keeps 2 rows of context at each
// end and its length n.
//
// Version 3, and what unrolling did
//
// Version 3 adds `#pragma unroll 4` (captures/04_diff_v3.json). dequant
// keeps 14 registers, and vs_previous says live_peak +1 and leaves the
// registers out because they did not move. The diff from version 2 is
// larger (captures/05_diff_unroll.json):
//
//     summary: changed 53, added 0, removed 3, renamed_only 4
//     a_insns 43, b_insns 75
//     equal    6 rows, renamed 4: {a: "S2R R0, SR_CTAID.X",
//                                  b: "S2R R3, SR_CTAID.X"}, ...
//     replace  a: MOV R2, c[0x0][0x170] ...
//              b: IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x170] ...
//     replace  the two hoisted LDG.E.CONSTANT, and 3 more rows
//     equal    the loop's label
//     replace  a: 12 rows, one element
//              b: 44 rows, four copies of LDG.E.U8.CONSTANT, I2F.S8,
//                 FADD, FMUL, STG.E, the first three each ending
//                 in @P0 EXIT
//     delete   a: NOP, NOP, NOP
//
// `renamed` rows are the same instruction in other registers, which are
// equal once normalized and shown with both texts. The first replace is
// the same parameter reads with MOV and IMAD.MOV.U32 trading places, and
// because opcodes stay as they are, that counts as changed. Then comes the
// loop body four times. The first three copies end with their own exit
// test, because the trip count is unknown, and each copy's load comes after
// the previous copy's store, so the four loads still go one at a time.
// Unrolling traded three back branches in four for exit tests, and it cost
// 32 rows and a live register.
//
// A name is its current build
//
// A side of sass_diff is an artifact name (its current build), a version
// id, or a patch (patch:<name>:p<n>, lesson 08-01). Version 3 against the
// artifact's name is one version twice, so sass_diff refuses with
// same_version, "both sides resolve to the same immutable version ...
// nothing to diff" (captures/06_diff_same.json). Then the last step posts
// this file's text back (captures/07_diff_restore.json). The same source
// builds to the same version id as version 1, and dequant has its 16
// registers again.
//
// In the web UI, the History pane's diff of two entries has a sass lens
// (`diff {name, kind: "sass", a, b, function}` wraps sass_diff, lesson
// 08-01). The SASS pane also diffs in place, against the pinned reference
// or a state picked as B, with a strip "regs . LDL/STL . inst" over the
// listing. It aligns the listings itself, so its counts are not
// sass_diff's. A changed hunk lists at most 400 rows a side, and the full
// listings are `sass_textedit {dump_only: true}`.

// ============================================================================
// 2. Which code a define set compiles
// ============================================================================
//
// A file with -D knobs is several kernels in one. To know which lines a
// build with -DTILE=128 -DUSE_VEC4=1 compiles, you would run the
// preprocessor in your head, and an #if you misread costs a debugging
// session. defines_list runs it for you, for any define set, without a
// build: for each define, where it is used, which #if regions it turns on,
// and which it turns off. compile_advisor answers the other half of "which
// build is this": it compiles the target once more with nvcc's time trace
// and says which phase took the time.
//
// row_inv_rms is RMSNorm's per-row scale, 1 / sqrt(mean(x * x) + eps), with
// one block of TILE threads per row. Each thread sums squares down the row,
// then the block adds its TILE partial sums in shared memory, halving each
// step. TILE is a compile-time constant, so that loop unrolls into
// log2(TILE) steps and `part` has a fixed size. USE_VEC4 picks the load
// loop, and a bare CHECK_FINITE adds a debug check. The #ifndef blocks are
// the defaults that a build without -D gets.

#ifndef TILE
#define TILE 256      // threads a block: the plan's block must match
#endif
#ifndef USE_VEC4
#define USE_VEC4 0    // 1: x is read as float4 (n a multiple of 4)
#endif

extern "C" __global__ void __launch_bounds__(TILE)
row_inv_rms(const float* __restrict__ x, float* __restrict__ inv_rms, int n) {
    __shared__ float part[TILE];
    const float* row = x + (size_t)blockIdx.x * n;
    float s = 0.0f;
#if USE_VEC4
    const float4* row4 = reinterpret_cast<const float4*>(row);
#pragma unroll 1                  // one load a pass, so the diff shows it
    for (int i = threadIdx.x; i < n / 4; i += TILE) {
        float4 v = row4[i];
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
#else
#pragma unroll 1
    for (int i = threadIdx.x; i < n; i += TILE)
        s += row[i] * row[i];
#endif
    part[threadIdx.x] = s;
    __syncthreads();
#pragma unroll
    for (int k = TILE / 2; k > 0; k >>= 1) {  // TILE is constant: unrolled
        if (threadIdx.x < k)
            part[threadIdx.x] += part[threadIdx.x + k];
        __syncthreads();
    }
#ifdef CHECK_FINITE
    if (threadIdx.x == 0 && !isfinite(part[0]))
        __trap();                   // a debug build stops on inf or nan
#endif
    if (threadIdx.x == 0)
        inv_rms[blockIdx.x] = rsqrtf(part[0] / n + 1e-6f);
}

// The target's own define set
//
// Section 1's first build already holds row_inv_rms as written, with TILE
// 256 and USE_VEC4 0: registers 16, shared_bytes 1024 and live_peak 16
// (captures/01_diff_v1.json). The 1024 bytes are `part`, TILE floats of 4
// bytes. live_top puts the peak on the last line, where `part[0] / n` is a
// correctly rounded division under IEEE math, with a slow path of its own.
// `defines_list {}` says the build's own set is empty, with defines_from
// "default" (captures/08_defines_own.json). defines_from is
// "request" for this call's `defines`, "launch_spec" for the artifact's
// stored build, or "default" for none.
//
// Why none? A scratch kernel takes `defines` (kernel_new, propose_version),
// but a project target builds through project_build, which takes no -D
// yet. `propose_version {defines: {USE_VEC4: 1}}` refuses with
// project_artifact, because it "would rebuild it detached from the
// project, as one file named after the artifact"
// (captures/09_defines_no_d.json). Describing a set needs no build, though.
//
// One set, described
//
// `defines_list {defines: {TILE: 128, USE_VEC4: 1, CHECK_FINITE: null}}`
// describes a set this target was never built with
// (captures/10_defines_described.json). TILE "128" has seven uses: its own
// #ifndef and #define, the launch bounds, the shared array, both strides
// and the reduction. USE_VEC4 "1" makes `#if USE_VEC4` active and its
// `#else` excluded. CHECK_FINITE, a bare define (null), makes `#ifdef
// CHECK_FINITE` active. Read `uses` as the reach of a knob. There is one
// place it cannot list: the plan's `block = 256`, a second copy of TILE
// that no preprocessor sees. A TILE 128 build must change the plan too,
// because 256 threads cannot launch under __launch_bounds__(128).
//
// `source_preprocessed {defines: {USE_VEC4: 1}}` runs the real
// preprocessor and returns the line ranges it drops, two of them here: the
// scalar loop under #else and the CHECK_FINITE body
// (captures/11_defines_preprocessed.json). These are the ranges the web UI
// dims. It lists only branches that would emit code, so the dropped
// `#define USE_VEC4 0` is not among them.
//
// Version 2, and its diff
//
// The second build posts this file with the default of USE_VEC4 edited to
// 1, which compiles the same code as -DUSE_VEC4=1
// (captures/12_defines_v2.json). row_inv_rms now needs 14 registers and a
// live peak of 13, and vs_previous lists it alone with registers -2 and
// live_peak -3. sass_diff from version 1 shows why
// (captures/13_defines_diff_vec4.json):
//
//     summary: changed 146, added 4, removed 0, renamed_only 21
//     a_insns 230, b_insns 246
//     the loop body, after its label:
//       a: LDG.E.CONSTANT R4, [R4.64] ... IADD3 R7, P2, R7, 0x400, RZ
//          ... FFMA R3, R4, R4, R3
//       b: LDG.E.128.CONSTANT R4, [R2.64] ... IADD3 R10, P2, R10, 0x1000,
//          RZ ... FMUL, FFMA, FFMA, FFMA, FADD
//     the store's address:
//       a: LEA R4, P1, R2, c[0x0][0x168], 0x2 ...
//       b: ULDC.64 UR4, c[0x0][0x168]; ULEA UR4, UP0, UR10, UR4, 0x2 ...
//
// One 16-byte load replaces a 4-byte one, and the pointer steps 0x1000
// bytes a pass (256 threads times 16 bytes) instead of 0x400. So the loop
// runs a quarter as often, with four squares a pass, and holding four
// loaded values raises the loop's live count from 9 to 12 (live_lines in
// vs_previous). Yet the kernel needs fewer registers, and the diff shows
// the likely reason: version 2 reads blockIdx.x into a uniform register
// (S2UR UR10, SR_CTAID.X) and computes the row's addresses there, and the
// peak, on the last line, falls from 16 to 13. Most of the 146 changed
// rows are the same instructions in other registers, in the reduction (LDS,
// FADD and STS) and in the division's slow path, which the normalizer could
// not match.
//
// Each define set is its own kernel, so the build you ship gets its own
// check. The step `run {function: "row_inv_rms"}` runs version 2 on the
// L4, and its outcome is "pass" against the plan's [expected], 0.5 on every
// row because every x is 2 (captures/14_defines_run_v2.json). Then this
// file's text is posted back, which builds to version 1's id again
// (captures/15_defines_restore.json).
//
// Where the compile goes
//
// `compile_advisor {trace: false}` compiles the target once more with
// nvcc's --time table and its device time trace
// (captures/16_defines_advisor.json). `phases` is nvcc's own table, by
// tool: the host preprocessor (gcc), cicc (the front end that turns CUDA
// into PTX), ptxas (which makes the SASS) and the nvcc driver. `advisor`
// is ctadvisor's reading of the trace. Its top header is cuda_runtime.h,
// which nvcc includes in every .cu, and its device compile time is mostly
// the front end, with ptxas a small part. A kernel this small spends its
// compile parsing CUDA's headers. Heavy templates would show under
// "expensive template advisor". The exact milliseconds depend on how busy
// the build host is. `nvcc_argv` is the compile it ran, -arch=sm_89 -O3
// -lineinfo -cubin plus the two trace flags, and trace: true would put the
// Chrome trace (about 250 KB here) in the reply.
//
// In the web UI, the Compiler card of the source pane holds a Defines
// field (NAME or NAME=value, space separated, a scratch kernel's stored
// set) and "Dim inactive #if", which greys the excluded lines.
// "Analyze compile time" is compile_advisor: the phase table, the advisor
// text folded, and "open trace in Perfetto".

// ============================================================================
// 3. Whether to trust the decoding
// ============================================================================
//
// Section 1 said what an edit changed and section 2 which code a build
// compiles, and both answers came from reading the SASS. This section asks
// whether that reading can be trusted.
//
// Every other tool in this course rests on two models. One says which
// registers each SASS row reads and writes, and the SASS map, the register
// map, sass_deps and the SASS trace are built on it. The other turns SASS
// text into the 128-bit words the GPU runs, and inline SASS and
// sass_textedit are built on it. If either were wrong, every pane on top
// would be wrong too, and quietly. A patch's "verified" only means nvdisasm
// reads your bytes back as your text, and it cannot see a field that the
// text never prints. So CUDA Explorer checks each model, on every row,
// against a source it did not write:
//
//   crossval_rw   sassflow's read and write sets, from nvdisasm's own
//                 life-range marks, against sass_rw, which reads the text
//                 with its own rules per opcode.
//   crossval_asm  every row assembled again from its text alone, and
//                 compared with ptxas's word. The control bits are masked,
//                 because the scheduler sets those (lesson 02-02).
//
// Both read the whole cubin, all four kernels of this file. fir sums ntaps
// neighbours of x[i], weighted, and skips those outside the signal. ptxas
// unrolls its loop by four, and each load is predicated (`@!P0 LDG`), so
// an edge sample is simply not read. fir_norm divides by the weight that
// fell inside, with __fdiv_rn, the correctly rounded quotient, whose rare
// cases go to a subroutine (CALL.REL.NOINC ... RET). Under IEEE math
// row_inv_rms's `part[0] / n` calls such a subroutine too. The plans hold
// exact answers for eight samples and a box filter of ones.

extern "C" __global__ void fir(const float* __restrict__ x,
                               const float* __restrict__ taps,
                               float* __restrict__ y, int ntaps, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (int k = 0; k < ntaps; ++k) {
        const int j = i + k - ntaps / 2;
        if (j >= 0 && j < n) acc = fmaf(taps[k], x[j], acc);
    }
    y[i] = acc;
}

extern "C" __global__ void fir_norm(const float* __restrict__ x,
                                    const float* __restrict__ taps,
                                    float* __restrict__ y, int ntaps, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f, w = 0.0f;
    for (int k = 0; k < ntaps; ++k) {
        const int j = i + k - ntaps / 2;
        if (j >= 0 && j < n) {
            acc = fmaf(taps[k], x[j], acc);
            w += taps[k];
        }
    }
    y[i] = __fdiv_rn(acc, w);
}

// The register model on the L4
//
// The target is built for the L4 (section 2's last build), and `crossval_rw
// {}` checks it (captures/17_proof_rw_l4.json):
//
//     n_insns_total 584   n_compared 580   n_agree 580
//     n_mismatch_insns 0  kind "ok"
//     n_skipped 4         CALL.REL.NOINC and RET.REL.NODEC in fir_norm
//                         and in row_inv_rms, "oracle-barrier"
//     n_advisory_descriptor 56
//
// Across a call, registers follow the calling convention rather than the
// operands, so neither side makes a claim about the CALL and the RET, and
// they are skipped with their reason. The 56 advisory reads are pairs:
// sassflow says each of 28 global loads and stores also reads UR4 and UR5,
// for example `@!P0 LDG.E.CONSTANT R14, [R2.64]` in fir_norm. The text does
// not name them, so sass_rw cannot see them. That is the oracle's one known
// blind spot, so it is reported as advisory rather than failed.
//
// The assembler on the L4
//
// `crossval_asm {}` (captures/18_proof_asm_l4.json):
//
//     n_insns_total 584   n_checked 525   n_matched 497
//     n_mismatch 28       ok false        kind "issues"
//     n_skipped 59, all "assembler-declined-encode"
//
// The skipped rows name a label rather than an offset, such as the BRA and
// the CALL that the capture keeps, so the assembler declines to encode
// them. A skip is not a pass, so read n_checked and not n_insns_total. Now
// read one mismatch, fir's row 0x2a0, `@!P0 LDG.E.CONSTANT R12, [R6.64]`:
//
//     original_bits  0x000000000c1e990000000004060c8981   (ptxas)
//     assembled_bits 0x000000000c1e99000000003f060c8981   (from the text)
//     diff_bits      0x00000000000000000000003b00000000
//
// One field differs, bits 32 to 37. ptxas wrote 0x04 and the assembler
// 0x3f. The field is a uniform register, UR4 against URZ (63), and 0x3b is
// 4 XOR 63. The store at 0x590 differs the same way, in bits 64 to 69. All
// 28 mismatches are LDG and STG rows in the four kernels, and nothing else
// differs. row_inv_rms's two differ by 0x39 instead, because its
// descriptor sits in UR6 (6 XOR 63).
//
// Where UR4 comes from
//
// `sass_textedit {function: "fir", dump_only: true, read_only: true}`
// shows it at row 0x70, `ULDC.64 UR4, c[0x0][0x118]`, which loads the
// global-memory descriptor into UR4 and UR5 (captures/19_proof_sass_l4.txt).
// Every LDG and STG reads it, but on sm_8x the text leaves it out. Both
// proofs met the same hidden pair. crossval_rw marked it advisory, and
// crossval_asm counted it as a mismatch, because an assembler that sees
// only the text cannot know it and writes URZ.
//
// The same file for the RTX PRO 6000
//
// `project_build {gpu_type: "RTX-PRO-6000"}` builds the same target for
// sm_120a (captures/20_proof_build_pro6000.json). There the text names the
// descriptor: `LDCU.64 UR10, c[0x0][0x358]` at 0xa0, and loads such as
// `@!P6 LDG.E.CONSTANT R9, desc[UR10][R2.64+-0x10]`
// (captures/21_proof_sass_pro6000.txt). crossval_asm matches 731 of 731
// checked rows with 69 skipped, kind "ok" (captures/22_proof_asm_pro6000.json),
// and crossval_rw agrees on 796 of 796 with 0 advisory and 4 skipped, as
// on the L4 (captures/23_proof_rw_pro6000.json). The last step builds the
// target for the L4 again, as the header says.
//
// So the failure is narrow and fully explained. On the L4, those 28 words
// cannot be rebuilt from their text alone, because the text leaves out the
// descriptor they read. A tool that encodes a global load on sm_8x must
// therefore find the descriptor somewhere other than the text. CUDA Explorer's
// inline SASS proves which pair the kernel loads and encodes it into each
// word itself (`desc[AUTO]`, lessons 05-07 and 06-04), and it refuses by
// name when it cannot prove it. On the RTX PRO 6000 the text names the
// descriptor, so this proof is clean there.
//
// In the web UI, the register pane (headed "bindings") starts with three
// buttons: "verify registers vs oracle" (crossval_rw), "verify assembler vs
// ptxas" (crossval_asm) and "verify values vs oracle" (crossval, which runs
// the GPU). On the L4 build the first is green and the second is red, with
// the first row that differs. A verdict belongs to one cubin, so a source
// edit shows it as stale, and a patch or a rebuild clears it. kind is "ok",
// "issues" (a real disagreement), "unavailable" (no schema or toolchain for
// this arch, never shown as a mismatch) or "error". mismatches[] and
// advisory[] stop at 40 rows, but the counts are always the full tally.

// ============================================================================
// 4. Try it
// ============================================================================
//
// - Read four codes at once in dequant (a char4) and write a float4. The
//   loop should load one 32-bit LDG.E.CONSTANT per four elements and store
//   with STG.E.128 (n a multiple of 4).
// - Drop __restrict__ from `out` only. out may overlap scale and zero
//   again, and the two inserted loads should move back into the loop.
// - Ask `defines_list {defines: {TILE: 128}}`. USE_VEC4 is not listed, and
//   #if USE_VEC4 gets no row, though the build still takes its #else.
// - Make CHECK_FINITE's default a bare `#define CHECK_FINITE` and build. A
//   BPT.TRAP joins the SASS, and sass_diff shows what it cost.
// - Write `acc / w` in fir_norm. Under IEEE math it is the same correctly
//   rounded division, so nothing should change. Build with --use_fast_math
//   instead, and both kernels' CALL and RET go away, and with them all four
//   of crossval_rw's skipped rows.
// - Stage x in shared memory in fir (STS, BAR.SYNC, then LDS in the loop).
//   LDS and STS take no descriptor, so the L4 mismatch count drops to the
//   LDG and STG rows that remain.
// - Build for the H100 (gpu_type "H100") and predict both verdicts before
//   you ask for them.
