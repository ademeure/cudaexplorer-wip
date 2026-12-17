// LESSON 03-03: Every register write of a warp, and the last ones before a fault.
// GPU: L4 (sm_89). Plans: embed_scale.toml, blur5.toml, blur5_fixed.toml.
//
// The SASS trace (sass_trace) is the machine-level partner of the CUDA
// trace (lesson 03-01). For the warps you pick, every SASS instruction that
// writes a register, a predicate or a uniform register leaves a record, in
// execution order: the 32-bit word each lane got, the lanes that ran it,
// and the instruction's row and pc. A word is bare. Whether 0x3fbdbf86 is
// an int, a float or two bf16 values is a question about the program, so
// the reader lets you choose how to read it. The lesson starts with a
// kernel whose registers hold every kind of word, and then turns to a
// kernel that faults, where the trace keeps every write up to the fault.
//
// Sections:
//   1. One warp, every register write. An embedding lookup in bf16, traced
//      once, and what the trace cost the kernel.
//   2. Reading a word the right way. The same capture read as integers,
//      bf16 pairs and floats, filtered by row, opcode and register, and
//      another warp traced with the filters on the call itself.
//   3. A kernel that faults. A blur whose unsigned index wraps at the left
//      edge, what the plain run says, what crash mode keeps, and what the
//      sanitizer adds.
//   4. What no sanitizer sees, and the fix. The right edge reads past the
//      input into the output buffer, which only the trace shows, and the
//      fixed kernel's trace shows the clamp.
//   5. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer and
// pick the target 03-03_sass_trace, or run
// `python3 install.py --mcp URL --only 03-03 --check` from the lessons
// directory.

#include <cuda_bf16.h>

// ============================================================================
// 1. One warp, every register write
// ============================================================================
//
// A transformer's input layer looks up each token's row of the embedding
// table and scales it by sqrt(d_model), here sqrt(128), in bf16. One thread
// makes one 32-bit output word, which is two bf16 values, so its registers
// hold every kind of word at once: the token's index (an int), 64-bit
// addresses (two words each), the gathered bf16 pair, its halves widened
// to f32, the scaled floats, and the packed result.

#define D2 64       // one embedding row: 128 bf16 = 64 bf16x2 words

extern "C" __global__ void embed_scale(const int* __restrict__ ids,
                                       const __nv_bfloat162* __restrict__ table,
                                       __nv_bfloat162* __restrict__ out, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // one word of out
    if (i >= n) return;
    const int t = i / D2;               // the token
    const int d = i % D2;               // the word in its row
    const int row = ids[t];             // the gather
    const float2 v = __bfloat1622float2(table[row * D2 + d]);
    out[i] = __floats2bfloat162_rn(v.x * scale, v.y * scale);
}

// Tracing warp 0
//
//     sass_trace {function: "embed_scale", warps: {first: 0, count: 1},
//                 limit: 1, gpu_type: "L4"}
//
// captures 27 records and loses none. Its headline reads "27 record(s)
// from 1 of 1 warp(s), 27 slot(s) over 23 rows"
// (captures/01_embed_trace.json). `limit: 1` keeps the first page of
// records in this reply to one, because the reads below page through the
// stored capture by its run_id. The reply also says what the trace took:
//
// - The function's 40 rows stay where they are (identity.kept 40). A copy
//   of them, with a record after each row that writes, goes after the end
//   (identity.inserted 338), and only the traced warp runs the copy.
// - The copy needs 7 more registers, so the count goes from 12 to 19 (the
//   `vector` profile), and the kernel still fits 48 warps per SM
//   (plan.warp_limits before and after).
// - There is one slot per register written, 24 R, 1 P (a predicate) and
//   2 UR (uniform registers).
// - The numeric gate compares the traced launch's outputs with a plain
//   launch's, and they are equal (numeric.compared 3, nothing partial). A
//   trace that changed the answer would refuse.
//
// The raw words
//
//     sass_trace_get {run_id, format: "table", as: "hex", lanes: [0, 1, 2, 3]}
//
// prints one line per record (captures/02_embed_hex.txt): seq (the order),
// row, pc, dest, exec (the lanes that ran it), one column per lane, and
// the instruction. Four of its 27 lines:
//
//     seq row    pc dest  exec        l0         l1          sass
//      12  11  0xb0 R3    0xffffffff  0x00005004 0x00005004  IMAD.WIDE ...
//      13  12  0xc0 R2    0xffffffff  0x00000e60 0x00000e60  LDG.E.CONSTANT
//      19  17 0x110 R4    0xffffffff  0x3fbdbf86 0xbe91bfb6  LDG.E.CONSTANT
//      26  23 0x170 R9    0xffffffff  0x4186c13e 0xc04dc181  F2FP.BF16...
//
// Every word is correct, and none is readable. Section 2 reads them.
//
// In the web UI, `SASS trace` is a capture verb in the Execution pane,
// beside the CUDA trace and ktime. Its settings take the warps (or Block
// and "Warp in block"), the lanes and a row range, and its tab shows
// records by lanes, with a format select (auto, hex, u32, i32, f32, f16x2,
// bf16x2) that repaints in place. Hovering a record lights its SASS row.

// ============================================================================
// 2. Reading a word the right way
// ============================================================================
//
// sass_trace_get reads the stored capture again with a different `as` and
// different filters, without running the GPU. The rule is to pick `as` by
// the question: i32 for the index math, bf16x2 for the loads, f32 for the
// products. A wrong `as` still prints a number, and it is confidently
// wrong.
//
// Each word read by its instruction
//
// `as: "auto"` reads an F instruction as f32 and a bf16 or f16 instruction
// as its pair type, leaves the rest in hex, and tags each line with its
// choice (captures/03_embed_auto.txt, rows 17 to 23):
//
//     FMUL R0                      -11.844038  -16.08668 ...   [f32]
//     F2FP.BF16.F32.PACK_AB R9     -11.9 16.8  -16.1 -3.2 ...  [bf16x2]
//     LDG R4, PRMT R0, PRMT R2     in hex                      [hex]
//
// A load or a PRMT (a byte permute) says nothing about its data, so auto
// leaves it alone.
//
// The index math as integers
//
//     sass_trace_get {run_id, as: "i32", collapse_uniform: true,
//                     rows: [9, 17], lanes: [0, 1, 2, 3]}
//
// keeps rows 9 to 16, 10 records (captures/04_embed_index_math.txt):
//
//     LEA.HI R0, ...           0 1 2 3            i plus a sign fix-up
//     SHF.R.S32.HI R2          = 0 (4 lanes)      t = i / 64
//     LDG.E.CONSTANT R2        = 3680 (4 lanes)   row = ids[0]
//     IADD3 R5                 0 1 2 3            d = i % 64
//     IMAD R5, R2, 0x40, R5    235520 235521 ...  row * 64 + d
//
// `rows` is a half-open range [lo, hi) of the function's own row indices,
// and a string like "0x90:0x110" would name pcs instead.
// `collapse_uniform` prints a word that all lanes share once. The whole
// warp is token 0, so its index and its row are uniform and only d varies.
//
// The bf16 pairs
//
// `opcode: ["LDG", "F2FP"]` keeps the records whose opcode starts with one
// of those dotted prefixes, both LDG.E.CONSTANT and the F2FP, 3 of the 27.
// Read as bf16x2 (captures/05_embed_loads_bf16.txt):
//
//     LDG R2 (the ids load)     2.76e-30 0    an int read as bf16, nonsense
//     LDG R4 (the table load)   -1.05 1.48    lane 0's two bf16, low first
//     F2FP R9                   -11.9 16.8    the two results, packed
//
// The first line is the wrong `as` at work.
//
// The floats in between
//
//     sass_trace_get {run_id, as: "f32", dest: "R0,R2,R9", rows: [19, 24],
//                     lanes: [0, 1, 2, 3]}
//
// keeps the records that write those registers in those rows
// (captures/06_embed_floats.txt):
//
//     PRMT R0, RZ, 0x5410, R4    -1.046875    the low bf16, as f32
//     PRMT R2, RZ, 0x7610, R4    1.4765625    the high bf16, as f32
//     FMUL R0                    -11.844038   times sqrt(128)
//     FMUL R9                    16.705397
//     F2FP...PACK_AB R9          16.844357    not a float but a bf16 pair
//
// Widening bf16 to f32 moves its 16 bits to the top of a word, so 0xbf86
// becomes 0xbf860000. It is a PRMT and no arithmetic. The pack puts R0's
// bf16 in the low half and R9's in the high half, so read as f32 it shows
// the high value (16.75) with junk in the low mantissa bits.
//
// Objects and pages
//
// `format: "rows"`, the MCP default, returns objects
// (captures/07_embed_json_rows.json): {seq 19, row 17, pc 272, dest "R4",
// mask, stored, sass, as, lanes: {"0": [-1.05, 1.48], "1": [-1.42,
// -0.283]}}, where `mask` holds the lanes that ran the row and `stored`
// those that were recorded. Its `page.limit` is the default, 64.
// `offset: 24, limit: 2` returns records 24 and 25 of the `total` 27
// (captures/08_embed_page.json).
//
// Another warp, filtered on the GPU call itself
//
//     sass_trace {function: "embed_scale", warps: {cta: 5, warp: 3},
//                 format: "table", as: "i32", opcode: "LDG",
//                 collapse_uniform: true, lanes: [0, 1, 2, 3]}
//
// names a warp by its block and its index in the block, and the reply maps
// it to global warp 43, which is 5 x 8 warps + 3, and token 21
// (captures/09_embed_other_warp.json). sass_trace takes the same filters
// and `as` as sass_trace_get for its first page. The ids load reads
// "= 1021 (4 lanes)", and the table word read as i32, 1051704723, is one
// more wrong reading.
//
// Limits. The traced warp runs a slower copy, so its values are exact but
// its timing is not (ktime, part 04, is for time). A kernel near its
// register limit, or a launch that the 7 extra registers no longer fit, is
// refused before the build (sasstrace_regcount). A record is a register
// write, so stores, branches and barriers record nothing. The trace runs
// on sm_80 to sm_120a, and a cluster launch, some call forms and an
// unproven indirect branch each refuse with their own code. `range: [lo,
// hi)` on sass_trace records only those rows, which is the lever for a
// trace that is too big, and `ring_bytes` sizes the buffer (a ring that
// wraps keeps the newest records and counts them in `lost`).

// ============================================================================
// 3. A kernel that faults
// ============================================================================
//
// A kernel that faults comes back as one line, CUDA error 700, an illegal
// address. Which instruction, which thread, which address, and how did the
// kernel compute it? Two tools answer from two sides. The SASS trace in
// crash mode records every register write of the warps you pick and keeps
// what it has when the fault stops the kernel. run {sanitize} runs the
// launch again under compute-sanitizer and maps each error it reports to
// the SASS row and your source line.
//
// The kernel is a 5-tap blur, y[i] = (x[i-2] + 4 x[i-1] + 6 x[i] + 4 x[i+1]
// + x[i+2]) / 16, one thread per output. It has no edge handling and keeps
// its index `unsigned`, as blockIdx.x * blockDim.x + threadIdx.x is. At
// i = 0 and k = -2, i + k is 4294967294, so x[4294967294] is 16 GB past
// the signal. At the other end, i + 2 runs 1 or 2 elements past n - 1.
// Each plan has a `small` shape (1024 outputs, 4 blocks) for the
// sanitizer, which runs 10 to 100 times slower.

#define R 2     // the blur reaches 2 elements each way

// A: the index is unsigned, as blockIdx.x * blockDim.x + threadIdx.x is.
extern "C" __global__ void blur5(const float* __restrict__ x, float* __restrict__ y, int n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float w[2 * R + 1] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float acc = 0.0f;
#pragma unroll
    for (int k = -R; k <= R; ++k) {
        acc += w[k + R] * x[i + k];     // BUG: for i < 2, i + k wraps to ~2^32
    }
    y[i] = acc;
}

// The plain run
//
// run {function: "blur5"} refuses with code REFUSED_RUN and the error
// "CUDA_ERROR_ILLEGAL_ADDRESS (700) -- the kernel faulted, hung (worker
// watchdog), or the cubin does not load ...", followed by a pointer to run
// {sanitize: true} (captures/10_crash_fault.json). It knows only that the
// kernel failed.
//
// Crash mode
//
//     sass_trace {function: "blur5", capture_mode: "crash",
//                 warps: {cta: 0, warp: "all"}, format: "table",
//                 as: "hex", lanes: [0, 1, 2, 3], gpu_type: "L4"}
//
// makes one traced launch, with no plain launch beside it and so no
// numeric gate (its last warning says so), and reads the trace buffer when
// the launch fails (captures/11_crash_trace.json). The reply is ok, and its
// headline is
//
//     CRASH (CUDA_ERROR_ILLEGAL_ADDRESS); warp 0 last wrote at 0xc0
//     IMAD.WIDE.U32 R4, R4, R13.reuse, c[0x0][0x160], then the fault if
//     this warp faulted: 0xd0 LDG.E.CONSTANT R0, [R2.64] (+7 more warp(s))
//
// `stopped` has `trigger` "error" and one entry per warp. Warp 0's `state`
// is "stopped", its `last` is the last row that wrote (seq 14, row 12, pc
// 0xc0), and `next` and `suspects` name the memory rows between that
// record and the next recording row, here only the LDG at 0xd0. A fault
// stops every warp at once, wherever each one is, so the capture holds 131
// records from 8 of 8 warps. {cta: 0, warp: "all"} names block 0's 8 warps.
//
// The address on every lane
//
//     sass_trace_get {run_id, warp: 0, rows: [5, 13], dest: "R2,R3,R4,R5",
//                     as: "hex", lanes: [0, 1, 2, 3]}
//
// keeps the address rows (captures/12_crash_addresses.txt):
//
//     IADD3 R2, R12, -0x2      0xfffffffe 0xffffffff 0x00000000 ...
//     IMAD.WIDE.U32 R2, low    0xfffffff8 0xfffffffc 0x00000000 ...
//     IMAD.WIDE.U32 R3, high   0x00005007 0x00005007 0x00005004 ...
//
// Lane 2's address is x itself, because its i - 2 is 0, and x is at
// 0x00005004_00000000. Lanes 0 and 1 computed i - 2 as 0xfffffffe and
// 0xffffffff, and the unsigned multiply-add made that x + 4 x 0xfffffffe,
// which is 0x00005007_fffffff8, about 16 GB past x. The suspect row,
// LDG.E.CONSTANT R0, [R2.64], loads from exactly R2:R3.
//
// The sanitizer
//
// run {function: "blur5", shape: "small", sanitize: true} runs memcheck,
// which `true` means. The run still fails, now with code sanitizer_found
// and the finding first: "memcheck found the cause: Invalid __global__
// read of size 4 bytes at LDG.E.CONSTANT R0, [R2.64] ... (+1 more)"
// (captures/13_crash_memcheck.json). sanitizer.faults[0] is thread
// [0, 0, 0] of block [0, 0, 0] at address 0x5007fffffff8 and pc_offset 208
// (0xd0), which "is out of bounds and is 16760438777 bytes after the
// nearest allocation". Its `sass` is that row with its neighbours, the
// faulting one marked `fault: true`, and `source.line` is the line of
// `acc += w[k + R] * x[i + k]`. faults[1] is thread [1, 0, 0] at
// 0x5007fffffffc. These are the trace's lanes 0 and 1 and the trace's
// addresses. The tool's own text names a line of CUDA Explorer's split copy,
// as `line_note` says, so read `source.line`.
//
// The wrong tool says "clean"
//
// run {..., sanitize: {tool: "initcheck"}} looks for reads of memory that
// nobody wrote (captures/14_crash_initcheck.json). The code is REFUSED_RUN,
// because the kernel still faulted, but sanitizer.status is "clean" and the
// headline says "initcheck found no errors -- the fault is not a bad
// access this tool sees". `clean` means the tool found nothing of its own
// kind. It never means the run was fine.
//
// The sanitizer tools are memcheck, racecheck (lesson 01-04), synccheck
// and initcheck. sanitizer.status is one of errors, clean, truncated (no
// evidence either way), no_output, unavailable, unsupported and not_run. A
// sanitized run is 10 to 100 times slower within a fixed time budget, so
// keep the grid small, and a sanitized compare is refused. Crash mode
// takes `timeout` (the watchdog), `fence: "gpu"` and every key of a
// checked trace. It has no numeric gate, and since a store, a branch or an
// EXIT records nothing, `last` can be rows before the place where a warp
// stopped, and `ahead` and `suspects` say which rows those can be.
//
// In the web UI, a run that faults offers "debug the fault" on its details
// tab, which runs the same launch under memcheck and replaces the bare
// error with its report. The SASS trace's "Capture mode" setting has
// "crash", and its Block and "Warp in block" settings pick the warps.

// ============================================================================
// 4. What no sanitizer sees, and the fix
// ============================================================================
//
// memcheck found 2 errors, both at the left edge, and none at the right
// one, although i + 2 runs past n - 1 there too. A trace of the last warp
// of the small shape, block 3 warp 7, lanes 28 to 31, keeps only the
// address rows (`opcode: "IMAD.WIDE"`, captures/15_edge_trace.json):
//
//     IMAD.WIDE.U32 R10 (x[i+2])   0x00000ff8 0x00000ffc 0x00001000 0x00001004
//     IMAD.WIDE.U32 R2 (y[i])      0x00001ff0 0x00001ff4 ...
//
// x holds 1024 floats, at offsets 0x000 to 0xfff. Lane 30's x[i+2] is at
// 0x1000 and lane 31's at 0x1004, past the end. y[1020] is at 0x1ff0, so y
// starts at 0x1000, and the overrun reads y[0] and y[1]. Nothing faults,
// because that memory exists. memcheck flags only accesses outside every
// allocation, and a run's buffers share arenas, so an overrun into a
// neighbouring buffer passes unseen. Only the trace of the address
// registers shows it. (This warp's `last` is its final FFMA, and only the
// store and EXIT were left, so whether it ran them before block 0's fault
// stopped the kernel, the trace cannot say. Read a crash from the warp the
// headline names first.)
//
// B computes the index as a signed int and clamps it to [0, n - 1], which
// fixes both edges. The rest is the same.

// B: the same, but the index is a signed int, clamped to [0, n - 1].
extern "C" __global__ void blur5_fixed(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float w[2 * R + 1] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float acc = 0.0f;
#pragma unroll
    for (int k = -R; k <= R; ++k) {
        const int j = min(max(i + k, 0), n - 1);    // clamp to the edge
        acc += w[k + R] * x[j];
    }
    y[i] = acc;
}

// run {function: "blur5_fixed", shape: "small", sanitize: {tool:
// "memcheck"}} runs to the end, and memcheck's status is "clean"
// (captures/16_fix_memcheck.json). Its headline states the limit you just
// met: "it flags only accesses outside every allocation ..., so an overrun
// into a neighbouring buffer of the run's arena ... passes unseen". So the
// clean result alone does not prove the right edge is fixed, and the trace
// does:
//
//     sass_trace {function: "blur5_fixed", shape: "small",
//                 warps: {first: 0, count: 1}, rows: [6, 18], as: "i32",
//                 lanes: [0, 1, 2, 3]}
//
// is a checked trace again, with numeric.compared 2 and nothing partial
// (captures/17_fix_trace.json), and it shows the clamp on lanes 0 to 3:
//
//     IADD3 R0, R12, -0x2      -2 -1 0 1    i - 2, signed now
//     IMNMX R0, RZ, R0, !PT     0  0 0 1    max(i - 2, 0)
//     IMNMX R0, R0, UR4, PT     0  0 0 1    min(..., n - 1), UR4 = 1023

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Record only the load-to-pack rows of embed_scale, with sass_trace
//   {..., range: [17, 24]}. Expect 8 records instead of 27, with the same
//   values.
// - Read row 17 as f16x2 instead of bf16x2. The same word gives other,
//   wrong numbers.
// - Set `scale = 1.0` in embed_scale.toml. The FMUL rows then equal the
//   PRMT rows, and the pack gives back the loaded word.
// - Trace warps {cta: 0, warp: 1} of blur5 in crash mode. The fault still
//   stops them, but their lanes' addresses all lie inside x.
// - Clamp only the left edge in blur5_fixed (`max(i + k, 0)`, no min) and
//   run it under memcheck. Expect "clean" again, and a SASS trace of block
//   3 warp 7 (shape small) that shows lanes 30 and 31 reading past x, as in
//   section 4. Only the trace sees that bug.
// - Run blur5_fixed under initcheck. Expect clean as well.
