// LESSON 05-04: Timing a block with .mark, .begin/.end and __mark__.
// GPU: RTX PRO 6000 (sm_120a). Plans: spline_eval.toml.
//
// "How long does this part of my kernel take?" The Warp Timeline (ktime)
// answers by reading the SM's clock at chosen rows of every warp. A mark
// names an instant, so ktime says when warps got there. A bracket names a
// span of rows, so ktime says how many cycles they took. Inside a __sass__
// block you place both exactly, because CUDA Explorer writes those rows
// itself. This lesson places marks three ways, plus one on a SASS row, then
// times them and reads what the cycles say about a load.
//
// Sections:
//   1. Placing marks. A spline evaluation whose block loads four
//      coefficients and runs a cubic, with a bracket on each phase, a mark
//      between them, and two CUDA marks around the block. ktime_marks says
//      where each one landed, and why some cannot land on every build.
//   2. Timing them. ktime with the marks, the report's marks section, and
//      why the math bracket holds the load's wait: a load's latency lands on
//      its first reader.
//   3. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer
// and pick the target 05-04_timing_a_block, or run
// `python3 install.py --mcp URL --only 05-04 --check` from the lessons
// directory. Cycle counts move a little from run to run, but their shape
// does not.

#include "common/lessons.cuh"

// ============================================================================
// 1. Placing marks
// ============================================================================
//
// There are three ways to place a mark in the source:
//
//   __mark__("name");        In CUDA. The mark sits before the first row of
//                            the next source line that has rows.
//   .mark name               In a __sass__ body. The mark sits before the
//                            next row.
//   .begin name, .end name   In a __sass__ body. A bracket over the rows
//                            between the two.
//
// Put a name that has spaces in double quotes, as the kernel below does
// with `.mark "coefficients requested"`.
//
// A normal build turns __mark__ into nothing, and the directives assemble
// to nothing, so a mark costs nothing until a capture times it.
//
// The kernel evaluates a piecewise cubic spline. Point i has a segment
// seg[i] and a position pos[i] in it. The block loads the segment's four
// coefficients with one 16-byte LDG.E.128 into the quad Q_coef (lesson 05-02
// explains quads and desc[AUTO]), then evaluates k0 + t (k1 + t (k2 +
// t k3)) with three FFMAs. The two phases, load and math, get one bracket
// each. The plan runs 262144 points on 1024 segments, so the 16 KB of
// coefficients stay in L2. There is no CUDA twin here, because this lesson
// times the block, and lesson 05-01 shows how to check one.

extern "C" __global__ void spline_eval(const int* __restrict__ seg, const float* __restrict__ pos,
                                       const float4* __restrict__ coef, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __mark__("read inputs");
    const int s = seg[i];                                // the segment of point i
    const float t = pos[i];                              // where in the segment, [0, 1)
    const float4* c = coef + s;
    float r;
    __sass__(in_64(c), in(t), out(r)) {
        .begin load
        LDG.E.128.CONSTANT Q_coef, desc[AUTO][$c.64]     // k0..k3 of this segment
        .end load
        .mark "coefficients requested"
        .begin horner
        FFMA V_acc, Q_coef.w, $t, Q_coef.z               // waits for the load
        FFMA V_acc, V_acc, $t, Q_coef.y
        FFMA $r, V_acc, $t, Q_coef.x                     // k0 + t (k1 + t (k2 + t k3))
        .end horner
    } else {
        const float4 k = *c;
        r = fmaf(fmaf(fmaf(k.w, t, k.z), t, k.y), t, k.x);
    }
    __mark__("store");
    y[i] = r;
}

// Where each mark landed
//
// `ktime_marks {function: "spline_eval"}` (captures/01_marks.json) lists
// every mark on the patched kernel, with the row it landed on:
//
//     read inputs              cuda    row 8    LDC.64 R2, c[0x0][0x380]
//     store                    cuda    row 21   LDC.64 R2, c[0x0][0x398]
//     coefficients requested   block   row 18   FFMA R3, R15, R4, R14
//     load      (bracket)      block   0x110 to 0x110, the LDG.E.128
//     horner    (bracket)      block   0x120 to 0x140, the three FFMAs
//
// and the counts say total 5, placed 5, timed 5. A CUDA mark sits on the
// first row of the next line, so "read inputs" lands where the seg pointer
// is loaded and "store" where the y pointer is. The block's marks are
// exact, because the tool wrote those rows itself.
//
// Where they cannot land
//
// `ktime_marks {function: "spline_eval", patch_id: 0}`
// (captures/02_marks_twin.json) lists the same marks on patch 0, the marker
// build (lesson 05-01), where the marker loop stands in for the block. The
// CUDA marks still place, and "store" moves to row 26 because the marker
// loop is longer than the block. The three block marks are "not_placed",
// and each one says why: "the original cubin is the marker twin ... time
// the patched build", where the marker twin is that marker build. The
// counts say placed 2, not_placed 3. A mark is never dropped in silence.
//
// A mark on a SASS row
//
// The SASS pane can mark any row, and the MCP op does the same:
//
//     ktime_marks {function: "spline_eval", op: "add",
//                  mark: {kind: "mark", name: "stg issued", at: "0x170"},
//                  sass_sha256: <the listing the first call read>}
//
// The mark lands on row 23, `STG.E desc[UR6][R2.64], R5`, with source
// "sass", and the total becomes 6 (captures/03_pane_add.json).
// sass_sha256 names the rows you read, so if the kernel was rebuilt since,
// the op refuses with stale_listing and writes nothing. The lesson's last
// step removes the mark again.
//
// In the web UI, the SASS pane's flag column (left of #) holds the marks.
// Click a row's cell for Mark here, Begin bracket here (then click the end
// row's cell), Rename, Remove, or Show in the timeline, and Alt+click adds
// a quick mark. In the source editor, "Timeline mark before this line"
// writes `__mark__("mark N");`, or `.mark "mark N"` inside a block.
//
// The rules for marks:
//
// - ktime_marks takes op list (the default), add {kind, name, at} or
//   {kind, name, first, last}, rename, remove, move and confirm. A write
//   needs the sass_sha256 or cubin_sha256 of the rows you read.
// - A name is 1 to 80 printable characters, with no `"` or `\`, unique in
//   its kernel. A line compiled several times gives one mark per copy, with
//   a k/N suffix.
// - __mark__ is a statement of its own, never inside a __sass__ body.
// - A pane mark follows its row across rebuilds, by its text and its
//   neighbours. When unsure, it says check, ambiguous or orphan.

// ============================================================================
// 2. Timing them
// ============================================================================
//
// `ktime {function: "spline_eval", points: {marks: true}, quick: true,
// summary_only: true}` (captures/04_ktime.json) times every mark and
// bracket over all 8192 warps. A mark's number is its arrival, in cycles
// from the warp's entry. A bracket's number is its own cycles, from its
// first row to the slot after its last. The medians are
//
//     read inputs              about 550     (mark)
//     coefficients requested   about 4900    (mark)
//     store                    about 10250   (mark)
//     stg issued               about 10280   (mark)
//     load                     about 280     (bracket)
//     horner                   about 5400    (bracket)
//
// Three FFMAs take about 5400 cycles because the first one is where the
// warp waits for the LDG.E.128's data. The headline says so: "wait at FFMA
// (0x120) for LDG.E.128.CONSTANT (0x110)", about 52% of the median warp's
// time. A load's latency lands on its first reader, so it shows in the
// bracket that holds the reader, not in the load's own bracket.
//
// The report
//
// `ktime_report {run_id: <the ktime's run_id>}` (captures/05_report.txt)
// has a marks section that lists each mark with its line in this file and
// its spread. The load bracket is 4 cycles at p5 and about 2800 at p95.
// The report's timeline also shows the other big wait, before the block.
// The IMAD.WIDE at 0x100, which turns seg[i] into the coefficients'
// address, waits about 3400 cycles for seg[i]. That is most of the
// interval from "read inputs" to "coefficients requested" (about 4400
// cycles), because two loads in a row, where the second needs the first's
// answer, cost two full memory round trips. Both waits are far longer than
// one memory access, and the report's speed section says why: they are "at
// or above one lone DRAM access: the loads queued", and its warps-over-time
// table shows about 44 warps per SM waiting on loads at the same moment.
// The "(line N)" on each wait point names the load's source line. These
// captures were recorded before CUDA Explorer mapped it back to your file, so
// their numbers count the lines of CUDA Explorer's split copy of it. A current
// CUDA Explorer names this file's line, the one sass_provenance shows.
//
// Why the load bracket is not empty
//
// `sass_deps {function: "spline_eval", idx: 17}` (captures/06_deps.txt)
// shows what the LDG.E.128 waits on and what waits on it:
//
//     waits sb5 <- [15] LDG.E.CONSTANT R4, desc[UR6][R4.64] (write barrier)
//     sets sb5 (write barrier) -> [18] FFMA R3, R15, R4, R14
//
// The LDG.E.128 waits for the pos load before it issues, and then sets
// scoreboard 5 itself for the FFMAs. It is the block's first row, and under
// the default sb_scope "block" a block's first row keeps the waits of the
// marker code it replaced (lesson 05-05, section 3). The FFMAs need pos too,
// so that wait has to happen somewhere, and here it lands in the load
// bracket. A bracket's cycles include every wait inside it, its first row's
// too, so to leave a wait out, start the bracket after the row that waits.
//
// Only some marks
//
// `ktime {..., points: {marks: ["horner", "store"]}}`
// (captures/07_only_some.json) reports marks_named 2 and marks_timed 2.
// Each timed mark is a clock read in the instrumented build, so name only
// the ones you need. `{marks: {except: [names]}}` times all but those.
//
// In the web UI, after a capture each mark's line in the source editor
// shows its median cycles.

// ============================================================================
// 3. Try it
// ============================================================================
//
// - Move the first FFMA up, between `.begin load` and `.end load`. The load
//   bracket now holds the wait for the data, and horner holds only two
//   FFMAs.
// - Add `__mark__("loaded");` after `const float t = pos[i];` and read
//   where ktime_marks places it.
// - Rename "coefficients requested" to "coef" in the source and call
//   ktime_marks again. The block's mark keeps its row and takes the new
//   name, because a block mark is wherever its directive is.
