// LESSON 01-04: Bugs a passing run hides: memcheck, initcheck and racecheck.
// GPU: L4 (sm_89). Plans: avg3_heap.toml, avg3_heap_fixed.toml, avg3_shared.toml,
// block_sum_racy.toml, block_sum_synced.toml, block_sum_shfl.toml.
//
// Some bugs never show in the output. A write past the end of a buffer lands
// somewhere harmless, a slot nobody wrote happens to hold the 0 the code
// wanted, and a race between threads loses its updates only on some runs.
// Every check of lessons 01-01 to 01-03 judges the answer, so each of these
// can pass them. NVIDIA's compute-sanitizer judges the memory accesses
// instead, and `run {sanitize}` runs it for you and maps every finding to
// its thread, its SASS row and your source line.
//
// Sections:
//   1. An overrun the output hides. A moving average with a tile one slot
//      short gives the right answer, and memcheck names the write.
//   2. A slot nobody wrote. The same kernel reads a slot it never wrote,
//      and initcheck names the read.
//   3. The same bugs in shared memory, where both tools say "clean", and
//      what "clean" means.
//   4. A sum that differs run to run. A block sum with a missing barrier,
//      found with same_as and a shape whose answer is known.
//   5. Who races with whom. racecheck names each race, and the SASS shows
//      why the racing read wins.
//   6. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer and
// pick the target 01-04_sanitizers, or run
// `python3 install.py --mcp URL --only 01-04 --check` from the lessons
// directory. Heap addresses, and the racy kernel's sums and digests, change
// from run to run, so they are not quoted.

// The moving averages of sections 1 to 3 all use T.
#define T 128   // threads per block, and outputs per block

// ============================================================================
// 1. An overrun the output hides
// ============================================================================
//
// A 3-point moving average, y[i] = (x[i-1] + x[i] + x[i+1]) / 3, with the
// signal taken as zero outside [0, n). Each block computes 128 outputs, and
// output i needs its two neighbours, so the block copies 130 inputs into a
// tile, its own 128 in slots 1 to 128 plus one halo slot at each end (slot
// 0 and slot 129). Outside the signal the halo is 0.
//
// A and B keep the tile in a workspace from the device heap, with malloc and
// free inside the kernel, as a kernel does when the size is known only at
// run time. Both tools track each heap allocation to the byte, which is why
// this lesson uses one. A has two bugs, and B is the fix:
//
// - Bug 1: the tile has T + 1 = 129 slots, not 130. Thread 127 stores the
//   right halo in slot 129 anyway, one float past the end, and reads it back
//   after the barrier. This section is about bug 1.
// - Bug 2: block 0 skips its left halo, meaning "it is zero there", so slot
//   0 is read but never written. Section 2 is about bug 2.
//
// The plans launch n = 1000 random inputs, which is 8 blocks, the last one
// partly full, small enough for compute-sanitizer, which runs 10 to 100
// times slower than a plain run.

// A keeps its tile in a heap workspace one slot short, and block 0 leaves
// its left halo unwritten.
extern "C" __global__ void __launch_bounds__(T)
avg3_heap(const float* __restrict__ x, float* __restrict__ y, int n) {
    __shared__ float* ws;                           // the block's tile
    const int t = threadIdx.x, base = blockIdx.x * T, i = base + t;
    if (t == 0) ws = (float*)malloc((T + 1) * sizeof(float));   // BUG 1: T + 2
    __syncthreads();
    ws[t + 1] = i < n ? x[i] : 0.0f;
    if (t == 0 && base > 0) ws[0] = x[base - 1];    // BUG 2: block 0's ws[0]
    if (t == T - 1) ws[T + 1] = base + T < n ? x[base + T] : 0.0f;
    __syncthreads();
    if (i < n) y[i] = (ws[t] + ws[t + 1] + ws[t + 2]) / 3.0f;
    __syncthreads();
    if (t == 0) free(ws);
}

// B is the fix, with T + 2 slots and block 0's left halo written as 0.
extern "C" __global__ void __launch_bounds__(T)
avg3_heap_fixed(const float* __restrict__ x, float* __restrict__ y, int n) {
    __shared__ float* ws;
    const int t = threadIdx.x, base = blockIdx.x * T, i = base + t;
    if (t == 0) ws = (float*)malloc((T + 2) * sizeof(float));
    __syncthreads();
    ws[t + 1] = i < n ? x[i] : 0.0f;
    if (t == 0) ws[0] = base > 0 ? x[base - 1] : 0.0f;
    if (t == T - 1) ws[T + 1] = base + T < n ? x[base + T] : 0.0f;
    __syncthreads();
    if (i < n) y[i] = (ws[t] + ws[t + 1] + ws[t + 2]) / 3.0f;
    __syncthreads();
    if (t == 0) free(ws);
}

// The output looks right
//
// `run {name, function: "avg3_heap_fixed"}` runs B, and its run id is what
// the other runs are held to (captures/01_heap_fixed_run.json). Then
// `run {name, function: "avg3_heap", same_as: <B's run>}` runs A
// (captures/02_heap_plain_a.json). Both digests of y are 4e337b3ad83ea918,
// so same_as says "identical" and A passes. The float past A's tile kept
// what thread 127 stored there, and block 0's slot 0 happened to hold the 0
// that B writes on purpose.
//
// memcheck, for an access outside the memory it was given
//
// `run {name, function: "avg3_heap", sanitize: {tool: "memcheck"}}` reruns A
// under compute-sanitizer (captures/03_heap_memcheck_a.json). The plain run
// passed, and this one fails, with the finding at the head of the reply:
// code "sanitizer_found", and an error that starts "memcheck found the
// cause: Invalid __global__ write of size 4 bytes at ST.E [R2.64+0x204],
// R5", then names your file and line, and ends "(+7 more)".
// sanitizer.faults[0] holds the rest:
//
//   access "write", space "global", size_bytes 4
//   thread [127, 0, 0] in block [0, 0, 0], and a heap address
//   detail "is out of bounds and is located in the device heap"
//   sass: row 49 at 0x310, marked fault true, with the rows around it
//   source.line: the line of `ws[T + 1] = ...`, the right halo's store
//
// 0x204 is 516 = 129 x 4 bytes, the first byte past the tile. There are 8
// errors, one per block, and faults[7] is thread 127 of block 7. memcheck
// also ends the launch at a bad access, so outcome.state is "error", and
// the read of slot 129 after the barrier never runs. The tool's own text
// cites the split copy (your file with one operation per line, lesson
// 02-01), as `line_note` says, so read `source.line` for your own line.
//
// `run {..., function: "avg3_heap_fixed", sanitize: {tool: "memcheck"}}` is
// clean, status "clean" and error_count 0 (captures/04_heap_memcheck_b.json).
//
// Row 49 is the 0-based index the tools print, 0x310 / 16, and the web UI,
// which numbers rows from 1, calls it #50. "debug the fault" (the memcheck
// rerun) appears in the web UI only after a run that faults, so ask for a
// tool with run {sanitize} over MCP or HTTP. In the Source pane, click the
// line of A's right-halo store, and among its rows is the ST.E at 0x310.

// ============================================================================
// 2. A slot nobody wrote
// ============================================================================
//
// memcheck answers one question, whether an access stays inside memory it
// was given. Bug 2 is inside the tile, so memcheck cannot see it. initcheck
// answers another question, whether a read finds memory that something
// wrote. This section adds no kernel and runs section 1's A and B under it.
//
// `run {..., function: "avg3_heap", sanitize: {tool: "initcheck"}, same_as:
// <B's run>}` (captures/05_init_a.json) says status "errors" and
// error_count 1:
//
//   Uninitialized __global__ memory read of size 4 bytes at LD.E R5, [R2.64]
//   thread [0, 0, 0] of block [0, 0, 0], row 57 at 0x390
//
// and source.line is the line of the average, `y[i] = (ws[t] + ...`. The
// context rows show the three loads of that line: LD.E [R2.64] is ws[t],
// +0x4 is ws[t + 1] and +0x8 is ws[t + 2]. Only block 0 is named, because
// every other block writes its slot 0. initcheck reports and lets the kernel
// finish, so same_as says "identical" and the outcome passes. It says
// nothing about slot 129, because that slot was written before it was read.
// Each tool has its one question.
//
// `run {..., function: "avg3_heap_fixed", sanitize: {tool: "initcheck"}}` is
// clean (captures/06_init_b.json). So B is clean under both tools.
//
// The two tools also differ in what they do to the run. memcheck fails the
// run with code "sanitizer_found" even when the plain run passes, while
// initcheck reports and keeps the run's own verdict. `sanitize: true` means
// memcheck, and "racecheck" and "synccheck" are named the same way. A tool
// name outside these four is refused, never run as memcheck.

// ============================================================================
// 3. The same bugs in shared memory
// ============================================================================
//
// Most stencils keep their tile in shared memory, not on the heap. C has A's
// two bugs in a shared tile: 129 slots instead of 130, and block 0's slot 0
// left unwritten. Its output is again B's, bit for bit.

// C is A with its tile in a __shared__ array, and its BUG comments mark the
// same two mistakes.
extern "C" __global__ void __launch_bounds__(T)
avg3_shared(const float* __restrict__ x, float* __restrict__ y, int n) {
    __shared__ float tile[T + 1];                   // BUG 1: T + 2
    const int t = threadIdx.x, base = blockIdx.x * T, i = base + t;
    tile[t + 1] = i < n ? x[i] : 0.0f;
    if (t == 0 && base > 0) tile[0] = x[base - 1];  // BUG 2: block 0's tile[0]
    if (t == T - 1) tile[t + 2] = base + T < n ? x[base + T] : 0.0f;
    __syncthreads();
    if (i < n) y[i] = (tile[t] + tile[t + 1] + tile[t + 2]) / 3.0f;
}

// `sass_provenance {name, function: "avg3_shared", rows: [17, 31], format:
// "text"}` shows the accesses (captures/07_shared_rows.txt):
//
//   [26] 0x01a0  STS [0x204], R0       = tile[t + 2]
//   [30] 0x01e0  LDS R0, [R9.X4]       = tile[t]
//
// It is the same byte 0x204 past a 516-byte tile, and the same unwritten
// slot 0, but now STS and LDS, the shared-memory store and load, where A and
// B had the global ST.E and LD.E. Then both tools run on C:
// `sanitize: {tool: "memcheck"}` (captures/08_shared_memcheck_c.json) and
// `sanitize: {tool: "initcheck"}, same_as: <B's run>`
// (captures/09_shared_initcheck_c.json). Both say "clean", and C's output
// is identical to B's.
//
// initcheck checks global memory only. memcheck checks a shared access
// against the block's whole shared window, not against one array, and byte
// 0x204 is inside that window. So "clean" means "nothing this tool can see".
// What each tool sees in this runner:
//
//   the device heap (malloc in a kernel)   both tools, to the byte (A)
//   shared memory                          memcheck only outside the
//                                          block's window, initcheck not
//                                          at all (C)
//   plan buffers                           they share one arena, so memcheck
//                                          sees only accesses past the
//                                          arena (lesson 03-03), and every
//                                          buffer is filled or zeroed before
//                                          the launch, so initcheck has
//                                          nothing to find
//
// memcheck's own headline on a clean run says so too: "an overrun into a
// neighbouring buffer of the run's arena, or past a shared array, passes
// unseen". Shared memory does have a tool of its own, for one kind of bug,
// and the next two sections use it.

// ============================================================================
// 4. A sum that differs run to run
// ============================================================================
//
// Each block adds up 4096 per-token losses into one partial sum, a loss over
// tokens or a gradient norm, written three times, and from here on A, B and
// C name these three new kernels. A wrong reduction rarely crashes. It
// returns a number that looks like a loss, and training gets a bit noisier.
//
// The plans fill `loss` with integers 0 to 9 stored as floats. Below 2^24
// every integer is exact in f32, so every correct order of adds gives the
// same bits, and a digest that changes is a bug, never rounding. All three
// kernels share thread_sum, each thread's 16 loads.
//
// - A, block_sum_racy, is the textbook shared-memory tree with two bugs. Bug
//   1 is a missing barrier after each thread stores its sum. Bug 2 is the
//   old "warp-synchronous" last stage in tree_then_tail, which relies on the
//   32 lanes of a warp moving in lockstep, with no __syncwarp().
// - B, block_sum_synced, adds the barrier, which fixes bug 1 and keeps bug 2.
// - C, block_sum_shfl, adds each warp's values with shuffles, in registers,
//   and needs one barrier, before warp 0 adds the 8 warp sums.

#define THREADS 256   // threads per block: 8 warps
#define ROW 4096      // losses per block: 16 per thread

// Each thread adds its 16 losses, and a warp reads 128 bytes at a time.
__device__ __forceinline__ float thread_sum(const float* __restrict__ loss) {
    const float* row = loss + (size_t)blockIdx.x * ROW;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < ROW / THREADS; ++k) acc += row[k * THREADS + threadIdx.x];
    return acc;
}

// The tree in shared memory down to 64 values, then the pre-Volta
// "warp-synchronous" last stage. BUG 2 is latent. volatile makes every
// access a real LDS or STS, but nothing orders lane 20's write against lane
// 4's read of it, because there is no __syncwarp().
__device__ __forceinline__ void tree_then_tail(float* s) {
    const int t = threadIdx.x;
    for (int st = THREADS / 2; st > 32; st >>= 1) {
        if (t < st) s[t] += s[t + st];
        __syncthreads();
    }
    if (t < 32) {
        volatile float* v = s;
        v[t] += v[t + 32];
        v[t] += v[t + 16];
        v[t] += v[t + 8];
        v[t] += v[t + 4];
        v[t] += v[t + 2];
        v[t] += v[t + 1];
    }
}

// A is the textbook tree, with two bugs.
extern "C" __global__ void __launch_bounds__(THREADS)
block_sum_racy(const float* __restrict__ loss, float* __restrict__ partial) {
    __shared__ float s[THREADS];
    s[threadIdx.x] = thread_sum(loss);
    // BUG 1: no __syncthreads() here. Warp 0 reads s[t + 128] next, and
    // warp 4, which writes it, may still be waiting for its loads.
    tree_then_tail(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

// B adds the barrier after the store, which fixes bug 1 and keeps bug 2.
extern "C" __global__ void __launch_bounds__(THREADS)
block_sum_synced(const float* __restrict__ loss, float* __restrict__ partial) {
    __shared__ float s[THREADS];
    s[threadIdx.x] = thread_sum(loss);
    __syncthreads();                        // every STS lands before any LDS
    tree_then_tail(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

// C adds each warp's 32 values with shuffles, in registers, and needs one
// barrier, before warp 0 adds the 8 warp sums. Nothing is left to race on.
extern "C" __global__ void __launch_bounds__(THREADS)
block_sum_shfl(const float* __restrict__ loss, float* __restrict__ partial) {
    __shared__ float warp_sums[THREADS / 32];
    const int t = threadIdx.x;
    float acc = thread_sum(loss);
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((t & 31) == 0) warp_sums[t >> 5] = acc;   // lane 0 of each warp: one STS
    __syncthreads();
    if (t < 32) {
        acc = t < THREADS / 32 ? warp_sums[t] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (t == 0) partial[blockIdx.x] = acc;
    }
}

// Is it deterministic?
//
// `run {name, function: "block_sum_shfl"}` runs C, and its digest of
// `partial` is eb729c76fac4b8b6 (captures/10_race_shfl_run.json). Then A runs
// twice with same_as against C (captures/11_race_racy_1.json,
// 12_race_racy_2.json). Each time same_as says {state: "differ", differ:
// ["partial"]}, and each time the digest is another one, though the input is
// the same. B against C says "identical" (captures/13_race_synced.json).
//
// Is it right?
//
// The plans' `small` shape (4 blocks) holds the four true sums, computed on
// the host, as [shapes.small.expected]. A shape can carry its own answer
// when the answer depends on the size (lesson 01-02).
// `run {..., function: "block_sum_racy", shape: "small"}` fails
// (captures/14_race_small_racy.json). It wants 18533, 18730, 18317 and
// 18402, and gets about half of each, the worst off by about 9460.

// ============================================================================
// 5. Who races with whom
// ============================================================================
//
// racecheck is the compute-sanitizer tool for shared memory. It watches
// every shared access, and reports two accesses to one address from
// different threads with nothing to order them. This section adds no
// kernel. It runs section 4's three kernels under racecheck, at the small
// shape, because a sanitizer runs 10 to 100 times slower.
//
// `run {..., function: "block_sum_racy", shape: "small", sanitize: {tool:
// "racecheck"}}` (captures/15_racecheck_racy.json) ends its tool output
// with "RACECHECK SUMMARY: 6 hazards displayed (1 error, 5 warnings)", and
// sanitizer.faults has one entry per hazard. Each holds `source.line` (your
// line), `sass` (the row, with a few rows around it) and `lines` (the other
// side of the race, as the tool printed it, in the split copy's lines).
//
// - The error is the read at 0x1e0, `s[t + st]` in tree_then_tail's loop,
//   against the store `s[threadIdx.x] = thread_sum(loss)` at 0x2e0, with
//   2048 hazards. That is bug 1, across warps.
// - The warnings are the tail's lines for the offsets 16, 8, 4, 2 and 1,
//   with 256, 384, 448, 480 and 496 hazards. That is bug 2, inside one warp.
//   The line for +32 is not flagged, because lanes 0 to 31 write s[0..31]
//   and read s[32..63].
//
// Why the read wins
//
// `sass_provenance {name, function: "block_sum_racy", rows: [26, 48],
// format: "text"}` shows where ptxas put that read
// (captures/16_racecheck_hoist.txt):
//
//   [29] 0x01d0  FADD R3, R3, R6              = acc, the 2nd of 16 adds
//   [30] 0x01e0  @!P1 LDS R6, [R2.X4+0x200]   = s[t + st]
//   [31] 0x01f0  FADD R3, R3, R8              = acc, the 3rd of 16 adds
//   ...
//   [46] 0x02e0  STS [R2.X4], R3              = s[threadIdx.x]
//
// Without a barrier, ptxas keeps each thread's own order and nothing more,
// and in that order the load of s[t + 128] depends on nothing. So it went up
// between the 2nd and the 3rd of the sixteen adds of thread_sum, far above
// this thread's own store. Warp 0 reads s[t + 128] once two of its loads have
// landed, and warp 4 writes it after all sixteen. Each row also carries its
// inline chain, the call's line and then the helper's line, because
// thread_sum and tree_then_tail are inlined into A.
//
// The two fixes
//
// Under racecheck, B says "RACECHECK SUMMARY: 5 hazards displayed (0 errors,
// 5 warnings)", with sanitizer status "errors" and error_count 5, and its
// outcome passes (captures/17_racecheck_synced.json). C says "0 hazards
// displayed" and status "clean", and passes too
// (captures/18_racecheck_shfl.json). status "errors" and error_count count
// every hazard displayed, warnings included, so read the RACECHECK SUMMARY
// line for the split.
//
// B is right on every run today and still warned. The tail's six groups of
// LDS, LDS, FADD and STS are straight-line code, and today's GPU issues each
// for the 32 lanes at once. But nothing in the language promises that since
// Volta (sm_70) gave each thread its own program counter, and racecheck says
// exactly that, with warnings and no error. C has nothing to race on, because a
// shuffle hands lane i the register of lane i + o in one SHFL.DOWN.
//
// Any instrument changes the timing, so a racy kernel can look right under
// one. racecheck looks at the accesses, not at one lucky schedule. A
// sanitized run works with same_as, but a sanitized compare is refused, so
// run the version you suspect alone. In the Source pane, click the line of
// `s[t + st]`: one of its SASS rows is the LDS at 0x1e0, among the FADDs of
// thread_sum.

// ============================================================================
// 6. Try it
// ============================================================================
//
// Each item names its kernel, because the letters A, B and C mean the moving
// averages in sections 1 to 3 and the block sums in sections 4 and 5.
//
// The moving averages (sections 1 to 3):
//
// - Fix only bug 1 in avg3_heap (malloc T + 2 slots). memcheck comes back
//   clean, and initcheck still finds its one error. Then fix only bug 2
//   instead.
// - Run avg3_heap under synccheck and expect clean. Every thread reaches all
//   three barriers, and synccheck looks only at barriers.
// - Give avg3_shared's tile T + 2 slots and write block 0's tile[0] as
//   avg3_heap_fixed does. The tools say "clean", as before. Only reading the
//   code proves this fix, so to check it with a tool, move the tile to the
//   heap, as avg3_heap_fixed does.
//
// The block sums (sections 4 and 5):
//
// - Make block_sum_synced's tail legal without shuffles: read into a
//   register (v += s[t + o]), __syncwarp(), store, __syncwarp(). racecheck
//   comes back clean, with more SASS rows than block_sum_shfl (sass_range
//   counts them).
// - Fill `loss` with randn instead. block_sum_shfl stays identical run to
//   run, because its order is fixed, and any other correct order differs
//   from it in the last bits, so only a tolerance can judge (h5_diff, lesson
//   01-03).
// - `sass_trace` on warps 0 to 4 of block_sum_racy (lesson 03-03) shows what
//   the racing LDS read on each lane. Compare it with what warp 4 stored
//   later.
// - Time block_sum_racy and block_sum_shfl with bench and sol (lesson
//   01-02). Both wait for the same 16 KB per block, so the fix should cost
//   nothing.
