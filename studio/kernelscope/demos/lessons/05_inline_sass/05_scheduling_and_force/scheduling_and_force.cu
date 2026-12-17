// LESSON 05-05: Who writes the control words: scheduling modes, pinned spans, raw words and force.
// GPU: RTX PRO 6000 (sm_120a). Plans: integrate_attitude_cuda.toml,
// integrate_attitude_sass.toml, fadd_chain4.toml, fadd_chain2.toml,
// fadd_chain2_text.toml.
//
// Every SASS row carries a control word: how long the warp stalls after it,
// whether it may yield, and which scoreboards it sets and waits for. The
// hardware obeys the word and checks nothing. In a __sass__ block you write
// the rows, and the scheduler of record writes their control words, unless
// you pin a row with a span of your own. This lesson starts with the
// default, then compares the other modes and scopes on one kernel, and ends
// by going below the scheduler's floor on purpose, which takes raw
// registers, raw instruction words and, past a refusal, force.
//
// Sections:
//   1. The default mode and one pinned span. A rigid-body integrator whose
//      renormalization is a five-row block (MUFU.RSQ and one Newton step),
//      with one row pinned by hand. You read the control words the
//      scheduler wrote, and the one change it made to your pin.
//   2. Two other modes, exact and conservative. The same block patched two
//      more ways, what mode_diff says about them, and whether the nine
//      extra stall cycles cost any time.
//   3. How far the scheduler may reach, sb_scope. Only the block's rows, or
//      the whole kernel's scoreboards and stalls.
//   4. A pin below the floor, and a block that names its own mode. The
//      refusal explains itself, and a block's sched(...) beats the request.
//   5. Below the floor on purpose. A microbenchmark of dependent FADDs on
//      raw registers, written as raw 128-bit words and as text, answers
//      "what does a too-short stall do?".
//   6. Force. The same chain in the default mode is refused, and force
//      builds it anyway, from the request or from the block, and marks it.
//   7. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer and
// pick the target 05-05_scheduling_and_force, or run
// `python3 install.py --mcp URL --only 05-05 --check` from the lessons
// directory.

#include "common/lessons.cuh"

// ============================================================================
// 1. The default mode and one pinned span
// ============================================================================
//
// What a control word holds. Lesson 05-01 met one ({S3 Y W- R- B0,1,5}),
// and lesson 02-02 owns its fields. As a reminder:
//
//   S   the cycles the warp stalls before it issues its next row
//   Y   the warp may yield to another warp
//   W   a scoreboard the row sets, released when its result lands (- none)
//   R   a scoreboard the row sets, released once its sources have been read
//   B   the scoreboards it waits for before it issues
//
// A result whose latency is not fixed (a load, a MUFU) gets a scoreboard,
// and its readers wait on it. A result with a fixed latency (FMUL, FFMA)
// gets none, so only the stall keeps its reader far enough away. A stall
// that is too short makes the reader see the register's old value, with no
// error at all, which section 5 measures.
//
// Each thread integrates one rigid body's orientation, a unit quaternion,
// for 256 Euler steps and renormalizes it after every step, which costs one
// reciprocal square root per step. integrate_attitude_cuda calls
// rsqrt_newton, and integrate_attitude_sass computes the same value in a
// block: MUFU.RSQ, then one Newton step, r1 = r0 (1.5 - n2 r0^2 / 2), as a
// chain of FMUL and FFMA rows that each read the row before. Both plans fill
// the same inputs, so the two runs compare output for output.

// One Euler step of dq/dt = w q / 2 (w a pure quaternion): a + h (w a).
__device__ __forceinline__ float4 euler_step(float4 a, float4 w, float h) {
    return make_float4(a.x + h * (w.x * a.w + w.y * a.z - w.z * a.y),
                       a.y + h * (w.y * a.w + w.z * a.x - w.x * a.z),
                       a.z + h * (w.z * a.w + w.x * a.y - w.y * a.x),
                       a.w - h * (w.x * a.x + w.y * a.y + w.z * a.z));
}

// 1 / sqrt(n2): the hardware's approximation, then one Newton step.
__device__ __forceinline__ float rsqrt_newton(float n2) {
    const float r0 = rsqrtf(n2);
    return r0 * fmaf(r0 * r0, n2 * -0.5f, 1.5f);
}

extern "C" __global__ void integrate_attitude_cuda(const float4* __restrict__ q0, const float4* __restrict__ omega,
                                                   float4* __restrict__ q, float dt, int steps, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 a = q0[i];                       // orientation (x, y, z, w)
    const float4 w = omega[i];              // angular velocity (x, y, z), w unused
    const float h = 0.5f * dt;
#pragma unroll 1
    for (int k = 0; k < steps; ++k) {
        const float4 b = euler_step(a, w, h);
        const float n2 = b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        const float r = rsqrt_newton(n2);
        a = make_float4(b.x * r, b.y * r, b.z * r, b.w * r);
    }
    q[i] = a;
}

// The third row carries a span, {S4 Y W- R- B-}, so its control word is
// yours. The scheduler fills the other four.
extern "C" __global__ void integrate_attitude_sass(const float4* __restrict__ q0, const float4* __restrict__ omega,
                                                   float4* __restrict__ q, float dt, int steps, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 a = q0[i];
    const float4 w = omega[i];
    const float h = 0.5f * dt;
#pragma unroll 1
    for (int k = 0; k < steps; ++k) {
        const float4 b = euler_step(a, w, h);
        const float n2 = b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        float r;
        __sass__(in(n2), out(r)) {
            MUFU.RSQ V_r0, $n2                     // r0 = about 1/sqrt(n2)
            FMUL V_neg_half_n2, $n2, -0.5          // -n2/2, in the MUFU's shadow
            {S4 Y W- R- B-} FMUL V_sq, V_r0, V_r0  // r0^2: pinned by hand
            FFMA V_sq, V_sq, V_neg_half_n2, 1.5    // 1.5 - n2 r0^2 / 2
            FMUL $r, V_r0, V_sq                    // r1 = r0 (1.5 - n2 r0^2 / 2)
        } else {
            r = rsqrt_newton(n2);
        }
        a = make_float4(b.x * r, b.y * r, b.z * r, b.w * r);
    }
    q[i] = a;
}

// The default preset is nvidia_mimicry. It writes what ptxas would emit
// for these rows, then raises a stall (never lowers one) wherever a
// measured floor asks for more, and checks the result. `inline_sass {function:
// "integrate_attitude_sass", spans: true, verify: "inline"}` echoes every
// control word it wrote (captures/01_attitude_exact_safe.json):
//
//     MUFU.RSQ R5, R3          {S1 W0 R- B-}     sets scoreboard 0
//     FMUL R11, R3, -0.5       {S1 W- R- B-}     does not read the MUFU
//     FMUL R12, R5, R5         {S4 Y W- R- B0}   pinned: true
//     FFMA R12, R12, R11, 1.5  {S4 Y W- R- B-}
//     FMUL R7, R5, R12         {S4 Y W- R- B-}
//
// The independent FMUL issues one cycle after the MUFU, in its shadow, and
// each link of the fixed-latency chain gets a stall of 4. Your pinned row
// reads R5, the MUFU's result, so it must wait on scoreboard 0, and that is
// the one change made to your span. A warning says so:
//
//     pin overridden, block 0 row 2 (FMUL R12, R5, R5): wait mask pinned -:
//     B0 added: added wait B0 for `MUFU.RSQ R5, R3` that line 118 reads ...
//
// The scheduler adds a wait the hardware needs and tells you, but it never
// changes a stall you wrote. The MUFU's own wait on B1 comes from the code
// before the block (section 3 shows where). `tier` is "minimal-pin" (only
// the block's rows were filled), `sched.raised` is empty (no compiler row
// needed more room), and the bytes are verified and the schedule
// floor-checked. On a serve whose exact scheduler is still loading,
// `mode_diff` says "warming" and a warning asks you to run the patch again.
//
// Is the block right? The steps run integrate_attitude_cuda, then the SASS
// kernel with `same_as` (captures/02_attitude_cuda.json,
// 03_attitude_same_as.json). The digest of q is "identical" after 256 steps
// of MUFU.RSQ and Newton, on every one of the 65536 bodies.
//
// In the web UI, hover a row in the SASS pane. A pinned row shows your
// span, and a filled row shows the scheduler's.

// ============================================================================
// 2. Two other modes, exact and conservative
// ============================================================================
//
// The request's `mode` picks how the free rows are filled, for every block
// that does not name a mode itself. The key is still called `mode`, and its
// values are the scheduling presets, so "mode" and "preset" in this lesson
// name the same thing:
//
//   nvidia_mimicry  the default (its old names are exact_safe and
//                   nvidia_safe): what ptxas would emit, raised to the
//                   measured floors, and checked
//   exact           what ptxas would emit, with no floor layer and no check
//   conservative    never tighter than the tightest spacing NVIDIA's
//                   compiler has ever emitted for that pair of instructions
//
// Each patch can also report `mode_diff`, which fills the same free rows in
// a second mode and compares the two row by row. It needs that mode's
// scheduler loaded, and says "warming" until it is.
//
// mode exact (captures/04_attitude_exact.json) writes the same five spans
// and the same cubin_sha256 as section 1, because on this block the floors
// raised nothing. What changes is the claim: `verification.schedule` is
// "unchecked". Its mode_diff, against nvidia_mimicry, has a stall_delta of 0 on
// every row and 10 stall cycles in both modes.
//
// mode conservative (captures/05_attitude_conservative.json) moves one row,
// the MUFU, to {S10 W0 R- B-}. Its mode_diff against exact gives row 46
// (MUFU.RSQ R5, R3) a stall_delta of -9, the other free rows 0, and totals
// of 19 stall cycles against exact's 10. Row 48 is your pinned row, which
// is not a free row and is never diffed.
//
// Do the nine cycles cost time? `run {function: "integrate_attitude_sass",
// compare: true, bench: true, ref: <the exact patch's version_id>,
// patch_id: <the conservative patch's id>}` times the two builds against
// each other in ABBA order on one GPU (captures/06_attitude_ab.json). The
// outputs pass, and the call is PARITY. The medians are 23.33 us for exact
// and 23.30 us for conservative. The call rests on delta_pct, 0.14%, the
// mean difference inside each AB or BA pair of launches, which sits far
// inside a noise of 8.79%, so the conservative build is not slower. The
// extra cycles hide because the row that reads the MUFU's result waits on
// scoreboard 0 anyway, and while one warp stalls, other warps on its SM issue.

// ============================================================================
// 3. How far the scheduler may reach: sb_scope
// ============================================================================
//
// A patch replaces the marker loop (lesson 05-01) with your rows, and the
// compiler's rows around them keep the control words ptxas gave them.
// `sb_scope` says how much of the kernel the scheduler may rewrite:
//
//   block           the default: only the block's rows are filled, so its
//                   first row keeps the waits it inherits from the marker
//                   code it replaced (the MUFU's B1)
//   program         the scoreboards of the whole function are solved again
//   program+stalls  the scoreboards and every row's stall too
//
// `inline_sass {..., sb_scope: "program+stalls", spans: true}` reports tier
// "full-refill", and the MUFU loses its inherited wait: {S1 W0 R- B-}
// (captures/07_attitude_sb_scope.json). sass_range over the loop, rows 21
// to 53, sums the stall fields of each patch
// (captures/08_attitude_loop_block.txt, 09_attitude_loop_program.txt):
//
//     sb_scope block            33 insns, 66 stall cy
//     sb_scope program+stalls   33 insns, 56 stall cy
//
// A sum of stall fields is a floor, not a time: section 2 showed that
// cycles hidden behind a scoreboard wait cost nothing. Lesson 05-07 needs
// program+stalls for a different reason, when ptxas's own rows near a
// block have to be judged.

// ============================================================================
// 4. A pin below the floor, and a block that names its own mode
// ============================================================================
//
// The steps edit the pinned row from S4 to S2 and post the file, so edited,
// to the project (`project_build {id, target, files: {<this file>: <edited
// text>}}`). The build succeeds, because nvcc never sees the block's rows,
// but the patch is refused (captures/10_attitude_tight.json):
//
//     ok false, stage "sched", code REFUSED_SCHED
//     headline: `{S2 Y} FMUL V_sq` lets `FFMA V_sq, V_sq, V_neg_half_n2,
//       1.5 ...` read V_sq 2 cycles after it is written; FMUL's result needs 4.
//     cause: Your span ... pins that stall at 2, and the scheduler never
//       changes a span you wrote.
//     fix: Change {S2 Y} to {S4 Y} ...
//     deps[0]: reg R12 (names V_sq), need 4, pinned 2, short 2
//     forceable: true
//
// The refusal names the two rows, the register under your own name for it,
// what it needs and what the span gives. Each line of the headline and the
// fix also names its source line, which the capture holds. "forceable"
// means force could ship the build anyway, marked unverified (section 6).
//
// A block can name its mode itself. The next edit restores S4 and adds a
// block option, `sched(conservative)`, first in the binder list. Then
// `inline_sass {..., mode: "exact", spans: true}` says mode "exact" (what
// you asked), sched.mode "conservative" and mode_why "block override", and
// the MUFU has conservative's {S10 W0 R- B-}
// (captures/11_attitude_override.json). A request's mode applies only to
// the blocks that name none. The last step of this section posts the file
// as written again.
//
// One patch fills one mode. When the blocks it covers ask for two modes,
// it refuses with sched_mode, unless `function` selects only the kernels
// whose blocks agree. Section 5 meets that rule head on.
//
// In the web UI, a forceable refusal's card offers "Build anyway (unsafe)".

// ============================================================================
// 5. Below the floor on purpose: raw registers and raw words
// ============================================================================
//
// How long must a dependent FADD wait before it can read the FADD before
// it, and what does it read if it issues sooner? CUDA cannot even ask,
// because ptxas decides the gap, and nvidia_mimicry refuses a stall below its
// floor, so the question never gets built. Two features build it.
//
//   raw registers  R40 and R41 by name, instead of a binder or a scratch
//                  name like V_tmp
//   .word rows     the exact 128 bits of one instruction, control bits
//                  included, which nothing in the tool may change
//
// Each kernel runs one warp. Each lane copies x[i] into R40, puts 1.0f in
// R41, reads the clock (CS2R D_t0, SR_CLOCKLO, 64 bits, so a scratch pair),
// runs eight `FADD R40, R40, R41`, reads the clock again, and stores y[i] =
// R40 and cycles[i] = t1 - t0. If every FADD sees the one before it, y =
// x + 8, and the plans' [expected] table says so, so every run is judged.
//
// The word reads high 64 bits first: 0x000fe800_00000000_00000029_28287221.
// The low half is the instruction (0x7221 is FADD, then 0x28 is R40 twice
// and 0x29 is R41), and the top of the high half is the control field.
// 0x000fe8 is a stall of 4 and 0x000fe4 a stall of 2. A block with .word
// rows needs arch(sm_120a), the arch its bits are for, sched(exact),
// because a word ships pinned as written, and a span on every text row.

// fadd_chain4 pins a stall of 4 in every FADD word, the scheduler's floor.
extern "C" __global__ void fadd_chain4(const float* __restrict__ x, float* __restrict__ y, unsigned* __restrict__ cycles) {
    const int i = threadIdx.x;
    const float v = x[i];
    float r;
    unsigned dt;
    __sass__(arch(sm_120a), sched(exact), in(v), out(r), out(dt)) {
        {S2 W- R- B-} MOV R40, $v                         // the chain runs in raw R40
        {S3 W- R- B-} MOV R41, 0x3f800000                 // R41 = 1.0f
        {S2 W- R- B-} CS2R D_t0, SR_CLOCKLO               // t0
        .word 0x000fe800000000000000002928287221          // FADD R40, R40, R41 {S4}
        .word 0x000fe800000000000000002928287221
        .word 0x000fe800000000000000002928287221
        .word 0x000fe800000000000000002928287221
        .word 0x000fe800000000000000002928287221
        .word 0x000fe800000000000000002928287221
        .word 0x000fe800000000000000002928287221
        .word 0x000fe800000000000000002928287221
        {S7 W- R- B-} CS2R D_t1, SR_CLOCKLO               // t1
        {S4 W- R- B-} IADD3 $dt, PT, PT, D_t1.x, -D_t0.x, RZ  // t1 - t0
        {S4 W- R- B-} MOV $r, R40                         // v + 8 if every FADD saw the last
    } else {
        r = v + 8.0f;                                     // what the chain should compute
        dt = 0u;                                          // a clock difference has no CUDA twin
    }
    y[i] = r;
    cycles[i] = dt;
}

// fadd_chain2 is the same, but with a stall of 2 in every FADD word, below
// the floor.
extern "C" __global__ void fadd_chain2(const float* __restrict__ x, float* __restrict__ y, unsigned* __restrict__ cycles) {
    const int i = threadIdx.x;
    const float v = x[i];
    float r;
    unsigned dt;
    __sass__(arch(sm_120a), sched(exact), in(v), out(r), out(dt)) {
        {S2 W- R- B-} MOV R40, $v
        {S3 W- R- B-} MOV R41, 0x3f800000
        {S2 W- R- B-} CS2R D_t0, SR_CLOCKLO
        .word 0x000fe400000000000000002928287221          // FADD R40, R40, R41 {S2}
        .word 0x000fe400000000000000002928287221
        .word 0x000fe400000000000000002928287221
        .word 0x000fe400000000000000002928287221
        .word 0x000fe400000000000000002928287221
        .word 0x000fe400000000000000002928287221
        .word 0x000fe400000000000000002928287221
        .word 0x000fe400000000000000002928287221
        {S7 W- R- B-} CS2R D_t1, SR_CLOCKLO
        {S4 W- R- B-} IADD3 $dt, PT, PT, D_t1.x, -D_t0.x, RZ
        {S4 W- R- B-} MOV $r, R40
    } else {
        r = v + 8.0f;
        dt = 0u;
    }
    y[i] = r;
    cycles[i] = dt;
}

// fadd_chain2_text writes fadd_chain2's chain as text rows with pinned
// spans. It needs no raw words, but it says sched(exact) too, so that the
// three chains share one mode.
extern "C" __global__ void fadd_chain2_text(const float* __restrict__ x, float* __restrict__ y, unsigned* __restrict__ cycles) {
    const int i = threadIdx.x;
    const float v = x[i];
    float r;
    unsigned dt;
    __sass__(sched(exact), in(v), out(r), out(dt)) {
        {S2 W- R- B-} MOV R40, $v
        {S3 W- R- B-} MOV R41, 0x3f800000
        {S2 W- R- B-} CS2R D_t0, SR_CLOCKLO
        {S2 W- R- B-} FADD R40, R40, R41
        {S2 W- R- B-} FADD R40, R40, R41
        {S2 W- R- B-} FADD R40, R40, R41
        {S2 W- R- B-} FADD R40, R40, R41
        {S2 W- R- B-} FADD R40, R40, R41
        {S2 W- R- B-} FADD R40, R40, R41
        {S2 W- R- B-} FADD R40, R40, R41
        {S2 W- R- B-} FADD R40, R40, R41
        {S7 W- R- B-} CS2R D_t1, SR_CLOCKLO
        {S4 W- R- B-} IADD3 $dt, PT, PT, D_t1.x, -D_t0.x, RZ
        {S4 W- R- B-} MOV $r, R40
    } else {
        r = v + 8.0f;
        dt = 0u;
    }
    y[i] = r;
    cycles[i] = dt;
}

// The dry run of fadd_chain4 (captures/12_chain_bind.json) maps v to R2, r
// to R7, dt to R9, D_t0 to R2 and R3, and D_t1 to R4 and R5. v and D_t0 share
// R2, because the binder frees v's register (`auto_released`) once
// `MOV R40, $v` has read it. R40 and R41 are not in the mapping, because
// you named them. A raw register must be free where the block runs or lie
// above the count ptxas declared. R40 is above 14, so the count grows from
// 14 to 44, which costs nothing with one warp but would cost occupancy in a
// real kernel. nvdisasm decodes each word (rows[3] is "FADD R40, R40,
// R41", control stall 4), and the word's footprint, R40 and R41, is kept
// away from scratch for the whole block.
//
// This file now holds blocks that ask for two modes. The three chains name
// exact, and integrate_attitude_sass names none, so it takes the request's
// mode, nvidia_mimicry by default. A patch of the whole file therefore refuses,
// and so does a Build in the web UI, until you ask for exact yourself. The
// dry run `inline_sass {dry_run: true}` shows it, REFUSED_SYNTAX with
// detail.code sched_mode: "blocks ask for different scheduling presets in one
// build (nvidia_mimicry for block(s) 0; exact for block(s) 1, 2, 3)"
// (captures/13_chain_one_mode.json). The steps patch every block with
// `inline_sass {mode: "exact", spans: true, verify: "inline"}`
// (captures/14_chain_patch.json), and the lesson's target is installed the
// same way. In the web UI, set Settings > Edit loop > "Stall & Scoreboard Scheduling"
// to "exact (unverified)" before you build this file.
//
// That patch ships the raw words as written, so it carries a marker,
// `unverified_schedule` of kind "raw_words", and `sched.raw_words.checked`
// is 16 (each word's bytes read back). exact has no floors, but every exact
// build audits what it ships against them. The audit's deps list seven
// short pairs in fadd_chain2 (deps 0 to 6) and seven in fadd_chain2_text
// (deps 7 to 13), each "need 4, pinned 2", and none in fadd_chain4. In each
// chain one span you wrote did change: `MOV R40, $v` gained waits (B0,5,
// or B5 in fadd_chain2_text), because x[i] is still loading, and the
// warnings say so. A build marked "unverified schedule" still runs. The
// marker records how it was built, and only `kbox climb` (KernelBox's loop
// that keeps only faster and correct candidates) refuses it.
//
// The answer comes from three runs (captures/15_chain_run4.json,
// 16_chain_run2.json, 17_chain_run_text.json):
//
//     fadd_chain4       y = 8.0, 9.0, ... 39.0, outcome pass, 34 cycles
//     fadd_chain2       y = 4.0, 5.0, ... 35.0, outcome fail (n_bad 32),
//                       18 cycles
//     fadd_chain2_text  same_as fadd_chain2's run: identical
//
// 34 is 2 (the first CS2R's stall) plus 8 times 4, and 18 is 2 plus 8 times
// 2, so the clock counts exactly the stalls. Nothing makes the warp wait for
// a fixed-latency result, so at a stall of 2 each FADD read R40 as it stood
// two FADDs earlier. The chain became two interleaved chains of four, and y
// = x + 4. A dependent FADD needs more than 2 cycles on this GPU, and 4,
// the floor, is enough. The text rows assemble to the same words as
// fadd_chain2's .word rows, which is why same_as says identical.

// ============================================================================
// 6. Force: building past a refusal
// ============================================================================
//
// Force turns a refusal into a named warning when the build that follows
// can still run. You can set it on the request (`force: true`), on one
// block (`__sass__(force, ...)`), or with the web UI's "Build anyway
// (unsafe)". Every check still runs, and a forced build carries the marker
// kind "forced", which lists each check it bypassed.
//
// The steps edit fadd_chain2_text by dropping `sched(exact), ` from its
// binder list, so its rows meet nvidia_mimicry's floors, and post the file so
// edited. A whole-file patch would now refuse for mixed modes, so the steps
// patch the one kernel with `function: "fadd_chain2_text"`
// (captures/18_force_text_refused.json):
//
//     REFUSED_SCHED, stage sched: `{S2} FADD R40` lets `FADD R40, R40,
//     R41` read R40 2 cycles after it is written; FADD's result needs 4.
//     (6 more dependencies below.)   need 4, pinned 2, short 2;
//     forceable: true
//
// The same patch with `force: true` (captures/19_force_text_forced.json)
// ships it. The marker says kind "forced", reason "forced: 7 checks
// bypassed", guaranteed false, refused_mode "nvidia_mimicry", shipped_mode
// "exact" and forced[0].code "sched_floor". A floor refusal, when forced,
// builds once more in exact, and the last seven warnings say so, one per
// short pair: "FADD's result needs 4. Shipped as written, in exact
// (nvidia_mimicry refused it)". That is how section 5 built the same rows,
// now with a marker that says how they got there.
//
// A raw register that is not free. A second edit also writes the chain's
// 1.0f into R11 instead of R41, but R11 holds a value the kernel still
// needs when the block starts. The dry run refuses with REFUSED_BIND and
// detail.code "raw_register_not_free" (captures/20_force_notfree.json):
// "raw register R11 is not free at the region: it is live into the region.
// The fix: write a scratch V0 instead, or pick a register from the free
// set", and detail.detail lists that free set, free_r [0, 3, 4, 5, 6, 8,
// 10]. This one is forceable too, though forcing it would overwrite that
// value. Force with `dry_run: true` builds nothing and previews what it
// would bypass (captures/21_force_notfree_preview.json): kind "forced",
// preview true, forced[0].code "raw_register_not_free", and a note that a
// dry run stops after bind, so the floors are not judged there.
//
// Force as a block option. The last edit writes `__sass__(force, in(v),
// ...)` on fadd_chain2_text, and a patch with no force key gives kind
// "forced" and forced[0].code "sched_floor", as the request key did
// (captures/22_force_block.json). A block's force covers its own checks and
// the build-wide ones, such as the floors.
//
// What can be forced is a short list (docs/INLINE_SASS.md section 20),
// including raw_register_not_free, write_to_in, raw_needs_exact and
// sched_floor. A parse error, an unknown opcode, an undecodable word or the
// byte check stay refusals, because nothing runnable follows them. The last
// two steps post this file back as written and patch it in exact, as it was
// installed. In the web UI, a forced or raw-word build shows a banner with
// the marker's reason and its dependencies.

// ============================================================================
// 7. Try it
// ============================================================================
//
// - In integrate_attitude_sass, swap the two FMUL rows after the MUFU, so
//   the dependent one comes first. The independent FMUL now issues behind
//   the scoreboard wait, and a compare like section 2's, against the
//   current patch, says whether it shows.
// - Pin the FFMA at {S3 Y W- R- B-}. The next row reads its result, so the
//   patch should refuse as in section 4, because FFMA's result needs 4.
// - Add a fadd_chain3 with a stall of 3 in every word (0x000fe6...). The
//   cycles should read 2 + 8 x 3, and y says whether 3 cycles are enough.
// - Pin fadd_chain2_text's FADD rows at {S4 W- R- B-} and drop its
//   sched(exact). Its patch passes in nvidia_mimicry, with no force and no
//   marker.
// - Drop sched(exact) from fadd_chain4. The patch refuses with
//   raw_needs_exact, one of the forceable codes.
