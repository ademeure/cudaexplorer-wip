// LESSON 05-02: Memory and branches in a block, from 128-bit loads to a loop that exits.
// GPU: RTX PRO 6000 (sm_120a). Plans: bias_residual_cuda.toml,
// bias_residual_sass_ptr.toml, bias_residual_sass_alias.toml,
// leaky_relu_cuda.toml, leaky_relu_sass.toml, masked_powi_cuda.toml,
// masked_powi_sass.toml.
//
// Lesson 05-01 wrote blocks that only compute. A block can also read and
// write global memory, set predicates, guard rows, branch to its own labels,
// loop, and end a thread. This lesson shows how CUDA Explorer binds pointers
// and wide values, where the memory descriptor that every load names comes
// from, what a scratch predicate and a label turn into, and what changes
// when a thread may EXIT in the middle of a block. As in 05-01, every SASS
// kernel sits next to the CUDA kernel it must match, and a run holds the two
// to the same output, bit for bit.
//
// Sections:
//   1. Loads and stores through pointers. A bias-and-residual add over
//      float4s, where the block moves every byte with 128-bit loads into
//      quad scratch, and builds the memory descriptor it needs.
//   2. Let the CUDA move the data. The same add with alias binders, so the
//      code around the block does the loads and stores, and the block
//      borrows the function's own descriptor.
//   3. A predicate and a guarded row. A leaky ReLU, where one compare sets
//      a scratch predicate and one multiply runs only where it is true.
//   4. Labels, a uniform loop and EXIT. An integer power by squaring, with a
//      forward branch, a back edge, and an early exit for masked elements.
//   5. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer and
// pick the target 05-02_memory_and_branches, or run
// `python3 install.py --mcp URL --only 05-02 --check` from the lessons
// directory.

#include "common/lessons.cuh"

// Sections 1 and 2 add two float4s, lane by lane, with this helper.
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// ============================================================================
// 1. Loads and stores through pointers
// ============================================================================
//
// The end of a transformer sublayer adds a per-channel bias to a
// projection's output x, stores y = x + bias, and adds y into the residual
// stream h in place. The tensor is 1024 tokens by 1024 channels of f32, and
// each thread handles four channels at once as one float4 (16 bytes).
// bias_residual_cuda is the CUDA kernel that both SASS versions must match.

extern "C" __global__ void bias_residual_cuda(const float4* __restrict__ x, const float4* __restrict__ bias,
                                              float4* __restrict__ y, float4* __restrict__ h, int c4, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 o = add4(x[i], bias[i % c4]);
    y[i] = o;
    h[i] = add4(h[i], o);
}

// bias_residual_sass_ptr gets four pointers and does every load and store
// inside the block. `in_64(px)` binds a 64-bit value, so px lives in an
// even and odd register pair, and `$px.64` names that pair as an address.
// Q_xy, Q_bias and Q_resid are quad scratch names: four registers that
// start on a multiple of four, which is what a 128-bit LDG.E.128 fills.
// `.x` to `.w` are the quad's four floats.
//
// From sm_90 on, every global load and store also names a memory
// descriptor, a uniform register pair that tells the memory system how to
// treat the address (`LDG.E R4, desc[UR4][R2.64]`). nvcc loads it from a
// fixed slot of constant bank 0. `desc[AUTO]` asks CUDA Explorer for a pair,
// either the function's own or a new one, so you never pick it yourself.
extern "C" __global__ void bias_residual_sass_ptr(const float4* __restrict__ x, const float4* __restrict__ bias,
                                                  float4* __restrict__ y, float4* __restrict__ h, int c4, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4* px = x + i;
    const float4* pb = bias + i % c4;
    float4* py = y + i;
    float4* ph = h + i;
    __sass__(in_64(px), in_64(pb), in_64(py), in_64(ph)) {
        LDG.E.128 Q_xy, desc[AUTO][$px.64]     // x[i]: four floats
        LDG.E.128 Q_bias, desc[AUTO][$pb.64]   // bias[c]
        LDG.E.128 Q_resid, desc[AUTO][$ph.64]  // h[i]
        FADD Q_xy.x, Q_xy.x, Q_bias.x          // y = x + bias
        FADD Q_xy.y, Q_xy.y, Q_bias.y
        FADD Q_xy.z, Q_xy.z, Q_bias.z
        FADD Q_xy.w, Q_xy.w, Q_bias.w
        FADD Q_resid.x, Q_resid.x, Q_xy.x      // h += y
        FADD Q_resid.y, Q_resid.y, Q_xy.y
        FADD Q_resid.z, Q_resid.z, Q_xy.z
        FADD Q_resid.w, Q_resid.w, Q_xy.w
        STG.E.128 desc[AUTO][$py.64], Q_xy     // y[i]
        STG.E.128 desc[AUTO][$ph.64], Q_resid  // h[i]
    } else {
        const float4 o = add4(*px, *pb);
        *py = o;
        *ph = add4(*ph, o);
    }
}

// What the dry run binds
//
// `inline_sass {function: "bias_residual_sass_ptr", dry_run: true}`
// (captures/01_ptr_bind.json) puts the four pointers in pairs, each with
// width 64: px in R2 and R3, py in R4 and R5, ph in R6 and R7, and pb in
// R10 and R11. The quads use all three pool sources of lesson 05-01. Q_bias
// (R16 to R19) is grown, above the old count. Q_xy (R12 to R15) starts free
// at the block's entry (R12 and R13) and grows (R14 and R15). Q_resid is R8
// to R11: R8 and R9 are free at the block's entry, and R10 and R11 are pb's
// pair, released at row 3 because the bias load in row 2 is pb's last read.
// The count goes from 16 to 22, which is R19 plus 3.
//
// The function does no global access outside the block, so it has no
// descriptor of its own to lend. The dry run says `desc_materialized: true`
// and `desc_ur: 0`, and its first row is one you did not write:
//
//     rows[0]  LDCU.64 UR0, c[0x0][0x358]       note "desc materialize"
//     rows[1]  LDG.E.128 R12, desc[UR0][R2.64]
//
// CUDA Explorer loads the pair from the arch's default slot (c[0x0][0x358] on
// sm_120a, measured for each arch) into a free even uniform pair, UR0. The
// row belongs to the tool, so it has no source line.
//
// The patch, `inline_sass {function: "bias_residual_sass_ptr", verify:
// "inline"}` (captures/02_ptr_patch.json), is verified before the reply and
// writes the count of 22 into the cubin. The kernel as it ships
// (captures/03_ptr_sass.txt) is CUDA up to 0x260: the index, the remainder
// `i % c4` (the IABS, I2F.RP, MUFU.RCP sequence is a 32-bit remainder by a
// divisor known only at run time), and four addresses (`IMAD.WIDE ...,
// 0x10`, 16 bytes per float4). Then comes the block:
//
//     [0x270] {S2 W0 R- B-} LDCU.64 UR0, c[0x0][0x358]        the descriptor
//     [0x280] {S4 W1 R- B0} LDG.E.128 R12, desc[UR0][R2.64]   x[i]
//     [0x290] {S4 W1 R0 B-} LDG.E.128 R16, desc[UR0][R10.64]  bias[c]
//     [0x2a0] {S1 W2 R- B0} LDG.E.128 R8, desc[UR0][R6.64]    h[i]
//     [0x2b0] .. [0x320]    eight FADDs
//     [0x330] {S4 W- R0 B-} STG.E.128 desc[UR0][R4.64], R12   y[i]
//     [0x340] {S1 W- R0 B-} STG.E.128 desc[UR0][R6.64], R8    h[i]
//
// Read the h load's control word. It waits on scoreboard 0 (B0), because it
// overwrites R10 and R11, the address the bias load may still be reading,
// and the bias load set read scoreboard 0 (R0) for exactly that reason. The
// scheduler of record added the wait, and the block never had to say it.
//
// Then the block is held to the CUDA kernel. The steps run
// bias_residual_cuda, then bias_residual_sass_ptr with `same_as` set to the
// first run's id (captures/04_bias_cuda.json, 05_ptr_same_as.json). Both
// plans fill the same x, bias and h, and the digests of y and h are
// "identical".
//
// In the web UI, open the target 05-02_memory_and_branches. The source pane
// shows each pointer's pair beside its binder, and in the SASS pane the
// inserted LDCU.64 is the first row of the block.

// ============================================================================
// 2. Let the CUDA move the data: alias binders
// ============================================================================
//
// bias_residual_sass_alias computes the same thing, but it names x[i], y[i]
// and h[i] in its binder list, so the CUDA around the block moves them. The
// block loads only the bias. Three binder spellings do this:
//
//   in_128(v = x[i])     declares v and loads x[i] into it before the block.
//   out_128(o = y[i])    declares o, which the block writes and the code
//                        after the block stores to y[i].
//   inout_128(w = h[i])  loads h[i] into w before the block and stores w
//                        back after it.
//
// A float4 binder is a quad, and `$v.x` to `$v.w` name its four parts. The
// `_128` is a compile-time check that the type is 16 bytes, never a
// conversion.
extern "C" __global__ void bias_residual_sass_alias(const float4* __restrict__ x, const float4* __restrict__ bias,
                                                    float4* __restrict__ y, float4* __restrict__ h, int c4, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4* pb = bias + i % c4;
    __sass__(in_128(v = x[i]), in_64(pb), out_128(o = y[i]), inout_128(w = h[i])) {
        LDG.E.128 Q_bias, desc[AUTO][$pb.64]  // the bias, loaded by the block
        FADD $o.x, $v.x, Q_bias.x             // y = x + bias
        FADD $o.y, $v.y, Q_bias.y
        FADD $o.z, $v.z, Q_bias.z
        FADD $o.w, $v.w, Q_bias.w
        FADD $w.x, $w.x, $o.x                 // h += y
        FADD $w.y, $w.y, $o.y
        FADD $w.z, $w.z, $o.z
        FADD $w.w, $w.w, $o.w
    } else {
        const float4 o = add4(x[i], *pb);
        y[i] = o;
        h[i] = add4(h[i], o);
    }
}

// The dry run (captures/06_alias_bind.json) gives each 128-bit binder four
// registers: v is R4 to R7 (in), o is R20 to R23 (out) and w is R8 to R11
// (inout). pb is R16 and R17, and the one quad of scratch, Q_bias, grows into
// R24 to R27, so the count goes from 26 to 30. This time the reply says
// `desc_materialized: false` and `desc_ur: 8`, and there is no inserted
// row:
//
//     rows[0]  LDG.E.128 R24, desc[UR8][R16.64]
//     rows[1]  FADD R20, R4, R24                  o.x = v.x + bias.x
//
// UR8 is the function's own descriptor, reused. desc[AUTO] takes the
// function's pair only when the load of that pair runs before the block on
// every path, nothing changes it in between, and it reads the default slot.
//
// After the patch (captures/07_alias_patch.json), the listing shows where
// each load landed (captures/08_alias_sass.txt):
//
//     [0x90]  LDCU.64 UR8, c[0x0][0x358]                 nvcc's descriptor
//     [0xd0]  LDG.E.128.CONSTANT R4, desc[UR8][R4.64]    v = x[i]
//     [0xf0]  LDG.E.128 R8, desc[UR8][R2.64]             w = h[i]
//     [0x2a0] LDG.E.128 R24, desc[UR8][R16.64]           the block's own
//     [0x2b0] .. [0x320]                                 eight FADDs
//     [0x330] STG.E.128 desc[UR8][R12.64], R20           y[i] = o
//     [0x340] STG.E.128 desc[UR8][R2.64], R8             h[i] = w
//
// The binder loads are nvcc's, and it issued them early, long before the
// block. x is `const __restrict__`, so its load takes the read-only path
// (.CONSTANT), while h is also written, so its load is plain. The stores
// after the block use UR8 too, which means the pair is live across the
// block, and that is why the block may borrow it. The run with `same_as`
// (captures/09_alias_same_as.json) is "identical" to bias_residual_cuda's.
//
// In the web UI, click `x[i]` in the alias kernel's binder list, and its
// load lights up in the SASS pane, well before the block.
//
// The binder spellings and their limits, in one place:
//
//   in(x = expr)        declares x from any expression, and writes nothing
//                       back.
//   out(x = lvalue)     writes x back after the block, so the block must
//                       write every part on every path (missing_out_write).
//   inout(x = lvalue)   reads once before the block and writes back after.
//   in_64(p)            a 64-bit pointer, used as `$p.64` or `[$p.64+0x10]`.
//   widths              _32, _64 or _2x32, _128 or _4x32, and _2x128 (two
//                       quads, `$w.lo` and `$w.hi`). Each is a static check
//                       of the type's size, and anything under 32 bits
//                       refuses.
//
// A wide scratch operand starts on an aligned member, as in
// `LDG.E.64 Q_xy.d1`, and never on `Q_xy.y` (group_misaligned). An arch with
// no measured default descriptor slot refuses with no_descriptor, because the
// tool never guesses one, and a desc[URn] with no single consistent load
// refuses with computed_descriptor. sm_89 and sm_80 read the descriptor
// without naming it, so a block there may hold LDG and STG only when the
// tool can prove which pair the kernel loaded (lesson 05-07). A block trace
// reads an alias binder's expression on both sides, so an expression with a
// side effect, such as `x[i++]`, refuses there.

// ============================================================================
// 3. A predicate and a guarded row
// ============================================================================
//
// A leaky ReLU keeps v where v >= 0 and gives alpha v below zero, with a
// slope alpha of 0.01 in the plans. leaky_relu_cuda writes it as one
// conditional expression.

extern "C" __global__ void leaky_relu_cuda(const float* __restrict__ x, float* __restrict__ y,
                                           float alpha, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    y[i] = v < 0.0f ? __fmul_rn(v, alpha) : v;
}

// leaky_relu_sass makes the choice with a scratch predicate and one guarded
// row. A predicate is never bound with `$`. You name a scratch predicate,
// VP_keep, and CUDA Explorer takes a predicate register (P0 to P6) that is
// free at the block. FSETP.GEU means "greater or equal, or unordered", so
// VP_keep is !(v < 0), and a NaN takes the v path, as the CUDA one does.
// The unguarded `MOV $r, $v` is required, because a guarded row does not
// count as the write that an out binder is owed on every path.
extern "C" __global__ void leaky_relu_sass(const float* __restrict__ x, float* __restrict__ y,
                                           float alpha, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    float r;
    __sass__(in(v), in(alpha), out(r)) {
        FSETP.GEU.AND VP_keep, PT, $v, RZ, PT  // VP_keep = !(v < 0)
        MOV $r, $v                             // r = v, on every path
        @!VP_keep FMUL $r, $v, $alpha          // v < 0: r = alpha v
    } else {
        r = v < 0.0f ? __fmul_rn(v, alpha) : v;
    }
    y[i] = r;
}

// The dry run (captures/10_leaky_bind.json) maps VP_keep to P0, from the entry
// pool, and binds v to R2, alpha to R4 and r to R7. The three rows become
//
//     FSETP.GEU.AND P0, PT, R2, RZ, PT
//     MOV R7, R2
//     @!P0 FMUL R7, R2, R4
//
// so the guard follows the predicate it was given. Nothing needs a new
// register, so the patch (captures/11_leaky_patch.json) leaves the count at
// 10 (its `regcount` reads before 10, after null). The steps then run
// leaky_relu_cuda and leaky_relu_sass with `same_as`
// (captures/12_leaky_cuda.json, 13_leaky_same_as.json), and y is
// "identical" over a million activations.
//
// In the web UI, hover the block to see VP_keep listed with P0 beside the
// register binders.

// ============================================================================
// 4. Labels, a uniform loop and EXIT
// ============================================================================
//
// masked_powi raises x to an integer power p where a mask is 1. Where the
// mask is 0 the thread ends and stores nothing, so y keeps its fill of -1.0
// and the skipped elements show in the output. The power is computed by
// squaring: for each bit of p, from low to high, multiply the result by b
// if the bit is set, then square b. p must be 0 or more.

__device__ __forceinline__ float pow_by_squaring(float b, unsigned q) {
    float r = 1.0f;
    do {
        if (q & 1u) r = __fmul_rn(r, b);
        b = __fmul_rn(b, b);
        q >>= 1;
    } while (q != 0u);
    return r;
}

extern "C" __global__ void masked_powi_cuda(const float* __restrict__ x, const int* __restrict__ mask,
                                            float* __restrict__ y, int p, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (mask[i] == 0) return;
    y[i] = pow_by_squaring(x[i], p);
}

// In masked_powi_sass the mask test, the loop and the early exit are all
// SASS. A masked thread EXITs inside the block. Its else body uses
// `asm("exit;")` for the same thing, because an else body may not return.
//
// p is a kernel argument, so it is the same in every thread. The block
// copies it into a uniform register with R2UR. A uniform register (UR) and
// a uniform predicate (UP) hold one value for the whole warp instead of one
// per thread, which is right only for a value every active thread agrees
// on. The loop then branches with BRA.U, which tests a uniform predicate,
// so the whole warp goes the same way.
//
// `loop:` and `skip:` are block-local labels: a name that starts with a
// lowercase letter, followed by a colon, alone on its row. A branch may
// target only a label of its own block.
extern "C" __global__ void masked_powi_sass(const float* __restrict__ x, const int* __restrict__ mask,
                                            float* __restrict__ y, int p, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    const int m = mask[i];
    float r;
    __sass__(in(v), in(m), in(p), out(r)) {
        ISETP.EQ.AND VP_off, PT, $m, RZ, PT   // VP_off: this element is masked off
        @VP_off EXIT                          // ... its thread is done: no store
        R2UR UV_p, $p                         // p is the same in every thread
        MOV V_b, $v                           // b = v
        MOV $r, 0x3f800000                    // r = 1.0
      loop:
        ULOP3.LUT UVP_bit, URZ, UV_p, 0x1, URZ, 0xc0, !UPT  // UVP_bit = p & 1
        BRA.U !UVP_bit, skip                  // the same way in every thread
        FMUL $r, $r, V_b                      // r *= b
      skip:
        FMUL V_b, V_b, V_b                    // b *= b
        USHF.R.U32.HI UV_p, URZ, 0x1, UV_p    // p >>= 1
        UISETP.NE.U32.AND UVP_bit, UPT, UV_p, URZ, UPT
        BRA.U UVP_bit, loop                   // bits left: go round again
    } else {
        if (m == 0) asm volatile("exit;");    // an else may not return
        r = pow_by_squaring(v, p);
    }
    y[i] = r;
}

// What the labels become
//
// The dry run (captures/14_powi_bind.json) maps VP_off to P0, UVP_bit to UP0
// and UV_p to UR0, all from the entry pool. V_b takes R0 from row 3, as R0
// holds p and the R2UR in row 2 is p's last read. auto_released lists that
// and the other two dead inputs, {"R4": 1, "R6": 3, "R2": 4}. The two
// branches come out as
//
//     rows[6]   BRA.U !UP0, 0x20         from `BRA.U !UVP_bit, skip`
//     rows[11]  BRA.U UP0, -0x60         from `BRA.U UVP_bit, loop`
//
// A label becomes a distance in bytes from the branch row to the label's
// row, at 16 bytes a row, so 0x20 is two rows forward and -0x60 is six rows
// back. No label name reaches the cubin, so two copies of one block never
// collide (lesson 05-03 compiles a block four times). The block is checked
// as a loop: V_b is written before `loop:` on every path, so its first read
// inside the loop is defined.
//
// The fence around a block that may exit
//
// The compiler sees only the marker loop (lesson 05-01), which always falls
// through, so it does not know that a thread may end inside the block. Left
// alone, ptxas could move a later global load above the block, where an
// exiting thread would run it, or an earlier store below it, where an
// exiting thread would skip it. So CUDA Explorer fences a block that holds an
// EXIT with `membar.cta` at both ends of its marker code.
// captures/15_powi_marker_loop.txt is that code as nvcc compiled it
// (sass_provenance, rows 15 to 33):
//
//     [19] STS [UR4+0x45], RZ        the block's id marker
//     [24] MEMBAR.SC.CTA
//     [25] STS [UR5+0x49], R2        in(v)
//     [26] STS [UR6+0x4d], R4        in(m)
//     [27] STS [UR7+0x51], R6        in(p)
//     [28] @P0 LDS R5, [UR5+0x55]    out(r)
//     [31] MEMBAR.SC.CTA
//
// The fences belong to the marker code, so the patch removes them with it,
// and they cost nothing at run time. Each marker's offset is unique across
// the whole file, so this block's offsets start at 0x45, after those of the
// three blocks above it.
//
// The kernel as it ships
//
// The patch (captures/16_powi_patch.json) is verified, and the count stays
// at 10. In the listing (captures/17_powi_sass.txt), nvdisasm prints the
// branch targets as labels again, because 0x160 + 0x20 = 0x180 and
// 0x1b0 - 0x60 = 0x150:
//
//     [0x100] {S13 Y W- R- B5}     ISETP.EQ.AND P0, PT, R4, RZ, PT
//     [0x110] {S5 W- R- B-}        @P0 EXIT
//     [0x120]                      R2UR UR0, R6
//     L_0150: [0x150]              ULOP3.LUT UP0, URZ, UR0, 0x1, URZ, 0xc0, !UPT
//             [0x160]              BRA.U !UP0, L_0180
//             [0x170]              FMUL R5, R5, R0
//     L_0180: [0x180]              FMUL R0, R0, R0
//             [0x1b0]              BRA.U UP0, L_0150
//     [0x1e0]                      STG.E desc[UR8][R2.64], R5
//
// The ISETP before your EXIT got a stall of 13 cycles, the same as nvcc's
// own bounds check at 0x60 before its `@P0 EXIT` at 0x70, so the scheduler
// spaces the pair the way ptxas does. The runs (captures/18_powi_cuda.json,
// 19_powi_same_as.json) say "identical", and that includes every -1.0 left
// where a thread EXITed in the block, just as masked_powi_cuda's threads
// returned.
//
// The block trace (lesson 05-01) cannot check this block, and it says so
// before any build or GPU work. `trace {function: "masked_powi_sass", scope:
// "block", blocks: [3]}` refuses with trace_ref at stage plan
// (captures/20_powi_trace_exit.json): the SASS body of block 3 holds an
// EXIT, and a thread that exits never runs the block's out-probes, so the
// trace would show missing values rather than a difference. Blocks are
// numbered over the whole file in source order, so this lesson's blocks are
// 0 and 1 (section 1 and 2), 2 (the leaky ReLU) and 3 (this one).
//
// In the web UI, `loop:` and `skip:` show in the source pane as plain lines
// that own no SASS row, and in the SASS pane the two BRA.U rows point at
// nvdisasm's labels.
//
// What a block may do, and what is checked on every path:
//
// - Predicates VP0 and up (P0 to P6) and UVP0 and up (UP0 to UP6) are
//   scratch, free at the block and dead at its end. Any row may be guarded,
//   EXIT and BRA included.
// - A branch is BRA, BRA.U, BRA.U.ANY or BRA.DIV, to a label of the same
//   block. A label on the last row names the block's end.
// - EXIT ends the thread, so every later store is skipped, including the
//   write-back of an out(x = lvalue) binder. An EXIT before a BAR.SYNC of
//   the block warns, like an early return before __syncthreads().
// - An out binder needs an unguarded write on every path that reaches the
//   block's end (missing_out_write), and a path that EXITs owes nothing.
//   Scratch read before it is written on some path refuses
//   (scratch_read_before_write), and in a loop the first pass counts.
// - The build refuses (stage inline-sass, before any SASS exists) a row no
//   path reaches, a path that never ends, or a jump into the middle of a
//   loop (control_flow), and a label outside the block or defined twice
//   (label).
// - RET, CALL, indirect jumps, BSSY and BSYNC, and MEMBAR refuse by name.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - In bias_residual_sass_alias, write `LDG.E.128.CONSTANT` for the bias,
//   which is read-only like x. The dry run renders `LDG.E.128.CONSTANT R24,
//   desc[UR8][R16.64]`, with the same pair, reused.
// - Write `in_64(v = x[i])` in the alias kernel. The build stops at compile
//   time with a static assertion, because a width suffix is a check, never
//   a conversion.
// - In bias_residual_sass_ptr, delete the h load but keep the four FADDs
//   into Q_resid. The dry run refuses with scratch_read_before_write and names
//   Q_resid.
// - Delete `MOV $r, $v` in leaky_relu_sass. The dry run refuses with
//   missing_out_write and names r's register.
// - Replace the guarded FMUL with a branch: `BRA done`, then `FMUL $r, $v,
//   $alpha`, then `done:`. The build refuses with control_flow, saying that
//   row 3 is unreachable because no path from the block entry reaches it.
//   Guard the branch (`@VP_keep BRA done`) and it builds, with four rows
//   instead of three.
// - Write `@VP_keep BRA store` with no `store:` in the block. The build
//   refuses with label, because a block's branch targets only its own labels.
// - Trace the leaky ReLU's block alone, with `trace {function:
//   "leaky_relu_sass", scope: "block", blocks: [2]}`. It runs, because that
//   block has no EXIT.
//
// In a project, a refused build still saves your edit. Over MCP, the next
// project_build names the text it was edited from in base_sha256, a map
// from each file to the sha256 of that text (here the refused text), so
// the serve can merge your edit with anything saved since.
