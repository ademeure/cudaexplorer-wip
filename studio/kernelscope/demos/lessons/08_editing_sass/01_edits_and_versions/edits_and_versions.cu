// LESSON 08-01: Edit a kernel two ways: its machine code as a patch, its source as versions.
// GPU: RTX PRO 6000 (sm_120a). Plans: pos_add.toml, axpy.toml.
//
// sass_textedit dumps a function as text, checks your edit against the
// scheduler of record, and applies it as a patch you can run against the
// original and undo. A build of an edited source is a version with an id,
// and the history tools say what you tried, what it measured, and how to
// get back.
//
// Sections:
//   1. The editable text and the gate: what it accepts and refuses.
//   2. Apply, run and undo: a patch 23 % faster, then the patch stack.
//   3. Every build is a version: axpy edited twice in the source.
//   4. The history and the way back.
//   5. Try it.
//
// Captures are in captures/; run the steps with the target 08-01_edits_and_versions.

#include "common/lessons.cuh"

// ============================================================================
// 1. The editable text and the gate
// ============================================================================
// pos_add adds a position table wpe[t][d] to each of B = 4 sequences. The
// hypothesis: streaming x and y pushes the table out of L2 before the next
// sequence rereads it. The test is two words of SASS: mark the x load and
// the y store .EF ("evict first"). A cache hint changes no value, so the
// original and the patch should match bit for bit, and the patch should be
// faster on a table too big for L2 alone.

extern "C" __global__ void __launch_bounds__(256)
pos_add(const float4* __restrict__ x, const float4* __restrict__ wpe,
        float4* __restrict__ y, int td4) {                // td4 = T * D / 4 float4 per sequence
    const int j = blockIdx.x * blockDim.x + threadIdx.x;  // wpe[t][d] / 4: the same for every b
    const size_t i = (size_t)blockIdx.y * td4 + j;        // x[b][t][d] / 4, b = blockIdx.y
    const float4 a = x[i];                                 // streamed: read once
    const float4 p = wpe[j];                               // re-read once per sequence
    y[i] = make_float4(a.x + p.x, a.y + p.y, a.z + p.z, a.w + p.w);   // streamed: written once
}

// `sass_textedit {dump_only: true, ctrl: {spans: true}}` prints one row per
// instruction, with its address, control span and SASS
// (captures/01_edit_dump.txt):
//
//     [0x140] {S4 W2 R- B0} LDG.E.128.CONSTANT R12, desc[UR4][R6.64];
//     [0x150] {S1 W2 R- B-} LDG.E.128.CONSTANT R8, desc[UR4][R4.64];
//     [0x170] {S1 W- R- B2} FADD R8, R8, R12;
//     [0x1b0] {S1 W- R- B-} STG.E.128 desc[UR4][R2.64], R8;
//
// Keep a changed row's address and write [NEW] on an added one. Both loads
// set scoreboard 2 and the FADD waits on it. The reply's base_sha256 goes
// back with every later call, so an edit never lands on another cubin.
// With the two .EF words, `check_only: true` writes nothing and answers
// verdict "ok", ctrl_mode "auto", changed 2, 83 cycles as written against
// 86 for a fresh schedule (captures/02_edit_check.json).
// The dumped text with only the FADD's wait dropped ({S1 W- R- B-}), in
// ctrl mode "manual" (every word as written), is refused with "hazard": "no
// scoreboard wait covers the variable-latency result; ... fix: make [23]
// wait on SB2" (03_edit_refused.json). The same text in "auto" passes with
// as_written "refuse", because auto refills the words of changed rows
// (04_edit_auto_mode.json); "pins" keeps your changed spans and schedules
// the rest. A misspelt modifier (LDG.E.FOO.128.CONSTANT) is refused earlier,
// with "check", because every row must assemble (05_edit_misspelt.json).

// ============================================================================
// 2. Apply, run and undo
// ============================================================================
// Without check_only the call writes a new cubin as the active patch, with
// an id that run, diff and the patch history take (06_edit_apply.json):
// changed 2, scheduled_rows 2, ctrl_words_rewritten 0 and "verified". Ids
// count up over a target's life, so this recording's patch 1 depends on a
// fresh target. `run {patch_id, compare: true}` at the default shape finds
// every element of y identical, but 6.90 against 6.85 us is PARITY, too
// short for the cache to matter (07_edit_compare.json). The "mid" shape's
// 48 MB table overflows the 128 MB L2 between rereads, and ABBA rounds give
// FASTER: 369.4 to 287.4 us, -23.0 % against a 3.25 % noise, with equal
// whole-buffer digests of y (08_edit_compare_mid.json). The hypothesis held.
// `sol: {bytes: 452984832}` (x, y and the table once) scores the patched
// side's median in timing.sol, against the catalog's 1.6 TB/s.
// `diff {kind: "sass", a: <the patch's version_id>}`, the History pane's
// sass lens, shows 40 rows the same and the 2 changed (09_edit_diff.json).
// `patches {}` lists the stack (10_edit_patches.json), `patch_history {op:
// "undo"}` makes the original active and deletes nothing (11), and redo
// takes `child`, because two applies from one base are siblings (12).
// A stale base_sha256 is refused (409), so dump again. The gate proves the
// schedule safe, not the edit right, and only a compare checks the output.
// A rebuild drops the patch stack, which is what section 3 does next.

// ============================================================================
// 3. Every build is a version
// ============================================================================
// axpy computes y = a * x + y over 16M floats, one 256-thread block per SM.
// Version 1 is the scalar loop below, version 2 loads float4s, and version
// 3 two float4s a trip. Each step posts the edited file to project_build,
// as the source pane does. A version id (`v_` and 24 hex digits) names an
// immutable source, artifact and cubin, and the same source always builds
// to the same id.

extern "C" __global__ void axpy(const float* __restrict__ x, float* __restrict__ y, float a, int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = a * x[i] + y[i];
}

// Version 1 (`project_build {nvcc_flags: ["--no-fast-math"]}`): 24 registers
// and about 155 us (captures/13_v1.json, 14_v1_run.json). Version 2 posts
// the loop as `const float4 u = x4[i]; float4 w = y4[i]; ... y4[i] = w;`
// over n / 4. Its write_back says the text went into the project document,
// and vs_previous names the version it replaced: 10 more registers and the
// lines whose live count grew. It runs in about 102 us, because at 8 warps
// an SM the bytes each load moves set the bandwidth (lesson 06-04). The run
// holds itself to the last comparable run, so timing.prev says FASTER,
// -34.3 %, with the note "unchecked" since axpy's plan has no expected
// values; y's digest matches version 1's (15_v2.json, 16_v2_run.json).
// `sol: {bytes: 201326592}` gives 2.0 TB/s, over this board's DRAM, because
// y's 64 MB stays in the 128 MB L2, so sol_pct passes 100 with an `over`
// note. Version 3 takes neighbouring float4 pairs, half as well coalesced
// per load, in 28 registers, 6 fewer (17_v3.json). `run {compare: true,
// ref: <version 2's id>}` races two versions in one dispatch: 99.94 against
// 101.98 us, -1.75 % in a 2.01 % noise, PARITY (18_v3_vs_v2.json).

// ============================================================================
// 4. The history and the way back
// ============================================================================
// `exp_tree {compact: true}` lists one node per kept event with its newest
// median: 155, 102 and 100 us, plus section 2's patch at 287 us. The first
// and third builds share version 1's id (captures/19_history_tree.json).
// `undo_list {}` is a person's own path, and this recording's token names
// no person, so no build reply carried `undo` and the list is empty, while
// `working` says version 3
// (20_history_undo_list.json). `bookmark` is per person too, so it refuses
// with no_person (21_history_bookmark.json). `diff {kind: "sass", a: <v3>,
// b: <v1>}` counts 13 rows the same and 97 changed, 4 registers more
// (22_history_diff.json). `run {version_id: <v1>}` times version 1's frozen
// build at 155.26 us while the working copy stays version 3, and makes no
// speed call (23_history_saved_run.json). `state {limit: 5}` lists the four
// states newest first, with the working copy and who moved it last
// (24_history_state.json). `checkout {version_id: <v1>}`, "Work from here",
// refuses with person_only, because no person stands behind this request
// (25_history_checkout.json). A project target goes back by its text: the
// last step posts this file again and gets version 1's id, memo "hit"
// (26_history_restore.json). In the web UI the History pane opens a state
// read-only with [Work from here], [Measure] and [Back to working].

// ============================================================================
// 5. Try it
// ============================================================================
// - Mark only the x load .EF, then only the y store, and compare each at
//   "mid": which word carries the 23 %?
// - Put the hint in the source (`__ldcs(&x[i])`, `__stcs(&y[i], ...)`):
//   sass_diff of the two builds shows the same two words.
// - run {compare: true, ref: <version 1's id>}: most of the gain is there.
// - diff {kind: "time", a: <version 3>, b: <version 1>}: the time lens.
// - With a token that names a person, bookmark versions 1 and 2, then call
//   state {} for two stars and undo_list {} for your path.
