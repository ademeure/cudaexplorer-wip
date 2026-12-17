// LESSON 05-01: Your first __sass__ blocks, from one FFMA to a block that needs registers.
// GPU: RTX PRO 6000 (sm_120a). Plans: scale_shift_cuda.toml, scale_shift_sass.toml,
// sigmoid_cuda.toml, sigmoid_sass.toml.
//
// A __sass__ block writes SASS, the GPU's machine code, inside a CUDA kernel.
// You name the CUDA variables the block reads and writes. CUDA Explorer finds
// the registers ptxas gave them, puts your instructions into the compiled
// kernel, and proves the result byte for byte. Each block in this lesson
// sits in a kernel next to the plain CUDA kernel it must match, and a run
// holds the two to the same output, bit for bit.
//
// Sections:
//   1. One FFMA. A per-channel scale and shift (a folded BatchNorm) whose
//      multiply-add is a single SASS instruction. You follow the block from
//      the source to the patched cubin, then check it against CUDA.
//   2. A sigmoid in 19 instructions. Six values are alive at once, which is
//      more than the compiler left free, so you see where a block's extra
//      registers come from and what it costs when there are not enough.
//   3. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer and
// pick the target 05-01_first_blocks, or run
// `python3 install.py --mcp URL --only 05-01 --check` from the lessons
// directory.

#include "common/lessons.cuh"

// ============================================================================
// 1. One FFMA, bound, patched and proved
// ============================================================================
//
// Both kernels compute y = x * scale[c] + shift[c] over 4096 tokens of 1024
// channels. They differ only in how they compute r: scale_shift_cuda calls
// fmaf, and scale_shift_sass writes the FFMA itself. Both plans fill the same
// inputs, so the two runs can be compared output for output.

extern "C" __global__ void scale_shift_cuda(const float* __restrict__ x, const float* __restrict__ scale,
                                            const float* __restrict__ shift, float* __restrict__ y,
                                            int channels, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = i % channels;
    y[i] = fmaf(x[i], scale[c], shift[c]);
}

// The binders in(v), in(s), in(b) and out(r) name CUDA variables and say how
// the block uses each one. An `in` is read and never written. An `out` is
// written on every path before anything reads it. Inside a row, `$v` means
// "the register that holds v", so you never choose a register yourself. The
// `else` body says the same thing in CUDA. The normal build drops it, and the
// block trace at the end of this section runs it beside your SASS.
extern "C" __global__ void scale_shift_sass(const float* __restrict__ x, const float* __restrict__ scale,
                                            const float* __restrict__ shift, float* __restrict__ y,
                                            int channels, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = i % channels;
    const float v = x[i];
    const float s = scale[c];
    const float b = shift[c];
    float r;
    __sass__(in(v), in(s), in(b), out(r)) {
        FFMA $r, $v, $s, $b
    } else {
        r = fmaf(v, s, b);
    }
    y[i] = r;
}

// How the block finds its registers
//
// Before nvcc sees the file, CUDA Explorer turns the block into a small loop,
// `do { markers } while (clock() & 3);`, with one marker per binder. A marker
// is a shared-memory access at its own odd offset, so no real (aligned)
// access can collide with it. An `in` marker stores its value and an `out`
// marker loads one. The compiler cannot tell how often the loop runs, so
// every bound value has to sit in a register at the loop's edge, and each
// marker names that register. captures/01_ffma_marker_loop.txt is the loop
// as nvcc compiled it (sass_provenance, rows 36 to 51):
//
//     [45] STS [UR4+0x5], R2        in(v): v is in R2
//     [46] @P0 LDS R5, [UR4+0x11]   out(r): r will live in R5
//     [47] STS [UR4+0x9], R4        in(s): s is in R4
//     [48] STS [UR4+0xd], R6        in(b): b is in R6
//
// That is the whole register allocation. ptxas chose the registers, and the
// markers report its choice. Row 44 is the block's own id marker, row 49
// stores r's register back (so R5 stays r's), and rows 50 to 52 are the
// loop's `while (clock() & 3)` test. The patch replaces all of it.
//
// The dry run, `inline_sass {function: "scale_shift_sass", dry_run: true}`,
// reads the markers and writes nothing (captures/02_ffma_bind.json). Its
// `mapping` is $v -> R2, $s -> R4, $b -> R6 and $r -> R5, so your row becomes
// `FFMA R5, R2, R4, R6`, and its `region` is rows 43 to 52, the loop the
// patch will replace. `auto_released` lists R2, R4 and R6 from row 1,
// because v, s and b are not read after the block. Their registers are free
// for scratch values after your last read of them, which section 2 uses.
//
// The patch, `inline_sass {function: "scale_shift_sass", spans: true,
// verify: "inline"}`, writes the row into the cubin where the marker loop
// began (captures/03_ffma_patch.json, 04_ffma_patched_sass.txt) and gives it
// a control word:
//
//     FFMA R5, R2, R4, R6   {S3 Y W- R- B0,1,5}
//
// You wrote none of the control word. The scheduler of record (the same one
// CUDA Explorer uses for every SASS edit) chose a stall of 3 cycles, allowed
// the warp to yield, set no scoreboard of its own, and made the row wait on
// scoreboards 0, 1 and 5. sass_deps on the row says why
// (captures/05_ffma_deps.txt). Scoreboard 5 is the write barrier of the three
// loads, so the FFMA waits until v, s and b have arrived. Scoreboard 1 is the
// read barrier of the x and scale loads. The FFMA needs it because the scale
// load reads its address from the pair R4 and R5, and the FFMA overwrites R5.
// Scoreboard 0 is the read barrier of the last load, the shift load, and
// sass_deps notes that it also covers the two loads before it, because loads
// read their operands in order. Lesson 05-05 shows the other scheduling
// modes. Before the reply, `verify: "inline"` disassembles the patched cubin
// again and compares it word for word (`bytes: "verified"`), and checks
// every stall against measured floors (`schedule: "floor-checked"`). What it
// cannot prove, it refuses.
//
// Is the block right?
//
// First against the CUDA kernel, for the whole output. The steps run
// scale_shift_cuda, then scale_shift_sass with `same_as` set to the first
// run's id (captures/06_ffma_cuda.json, 07_ffma_same_as.json). same_as
// compares the digests of the two runs' whole output buffers, and says
// "identical". Both take about 15 us, because one FFMA is exactly what nvcc
// emits for fmaf.
//
// Then inside the block, one binder at a time. `trace {function:
// "scale_shift_sass", scope: "block"}` runs two programs on one GPU with the
// same inputs: your SASS, and the file with every block replaced by its
// `else` (captures/08_ffma_block_trace.json). Probes record each binder on
// the way in and on the way out for warp 0, so four binders times 32 lanes
// give n_compared 128, and all 128 are equal. When a block is wrong, this is
// the call that names the first binder that differs (lesson 05-03).
//
// In the web UI, open the target 05-01_first_blocks. The source pane shows
// each binder with its register, and after a build the SASS pane shows the
// FFMA where the marker loop was. Click the FFMA line to light its row. In
// the Execution pane, the CUDA trace's "__sass__ blocks vs else" view is the
// block trace.

// ============================================================================
// 2. A sigmoid in 19 instructions, and where its registers come from
// ============================================================================
//
// sigmoid(v) = 1 / (1 + 2^t) with t = -v log2(e). The exponential runs on the
// FMA pipe instead of the MUFU unit: split t into an integer k and a
// fraction f, so that 2^t = 2^k 2^f. 2^k costs almost nothing, because k goes
// straight into the float's exponent bits (k << 23, added as an integer).
// 2^f comes from a degree-5 polynomial in Estrin's form, a + f2 (b + f2 c),
// which computes three independent FFMAs instead of Horner's chain of five
// and pays for the speed in registers. sigmoid_cuda calls sigmoid_fma, and
// sigmoid_sass writes the same math as one block whose else is sigmoid_fma.

__device__ __forceinline__ float sigmoid_fma(float v) {
    const float t = fminf(fmaxf(__fmul_rn(v, -1.4426950f), -126.0f), 126.0f);
    const float k = rintf(t);
    const float f = __fsub_rn(t, k);
    const float f2 = __fmul_rn(f, f);
    const float a = fmaf(f, 0.69314694f, 1.0000001f);
    const float b = fmaf(f, 0.055507425f, 0.24022122f);
    const float c = fmaf(f, 0.0013266971f, 0.009675460f);
    const float p = fmaf(fmaf(c, f2, b), f2, a);                          // about 2^f
    const float e = __int_as_float(__float_as_int(p) + ((int)k << 23));   // 2^k p
    return rcp_approx(__fadd_rn(e, 1.0f));
}

extern "C" __global__ void sigmoid_cuda(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = sigmoid_fma(x[i]);
}

// The binders are only v and r, but the block needs places for f, k, f2, a, b
// and c too. Those are the scratch registers V_f, V_k, V_f2, V_c01, V_c23 and
// V_c45, and CUDA Explorer places them. While the rows build c, all six are
// alive at once. `!v` on the first row says this is the last read of v, so v's
// register may be reused after it. A row's comment is the CUDA it stands for.
extern "C" __global__ void sigmoid_sass(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    float r;
    __sass__(in(v), out(r)) {
        FMUL V_f, !v, -1.4426950             // t = -v log2(e), the last read of v
        FMNMX V_f, V_f, -126, !PT            // clamp t to [-126, 126] so that
        FMNMX V_f, V_f, 126, PT              //   2^t stays a normal float
        FRND V_k, V_f                        // k = rint(t)
        FADD V_f, V_f, -V_k                  // f = t - k, in [-0.5, 0.5]
        FMUL V_f2, V_f, V_f                  // f2 = f * f
        MOV V_c01, 0x3f317214
        FFMA V_c01, V_f, V_c01, 1.0000001    // a = c1 f + c0
        MOV V_c23, 0x3d635bc1
        FFMA V_c23, V_f, V_c23, 0.24022122   // b = c3 f + c2
        MOV V_c45, 0x3aade491
        FFMA V_c45, V_f, V_c45, 0.009675460  // c = c5 f + c4, and now six values are live
        FFMA V_c45, V_c45, V_f2, V_c23       // q = c f2 + b
        FFMA V_c01, V_c45, V_f2, V_c01       // p = q f2 + a, about 2^f
        F2I.TRUNC.NTZ V_k, V_k               // k as an integer
        SHF.L.U32 V_k, V_k, 0x17, RZ         // k << 23
        IADD3 V_c01, V_c01, V_k, RZ          // e = 2^k p, by adding k to p's exponent
        FADD V_c01, V_c01, 1                 // 1 + e^-v
        MUFU.RCP $r, V_c01                   // sigmoid(v)
    } else {
        r = sigmoid_fma(v);
    }
    y[i] = r;
}

// Where each scratch register comes from
//
// A scratch name is one physical register for the whole block, and the dry
// run's `pool_source` says which of three places it came from:
//
//   entry        A register that is free when the block starts, because it
//                holds nothing anyone reads later. It is never a binder's
//                register, never R1 (the stack pointer), and never one of
//                the top two registers of the count. At a register count of
//                N, R0 to R(N-3) are usable.
//   released@N   An input binder's register, free from row N on because its
//                value dies in the block. `!v` claims it, and CUDA Explorer
//                checks the claim. Without `!`, it releases dead inputs by
//                itself, and the dry run lists them under `auto_released`.
//   grown        A register above the count. The patch raises the kernel's
//                register count, and every launch of the kernel pays for it
//                in occupancy.
//
// The dry run (captures/09_sigmoid_bind.json) binds v to R2 and r to R7, and
// places the scratch names like this:
//
//     V_f -> R0 entry      V_k -> R3 entry      V_f2 -> R2 released@1
//     V_c01 -> R4 entry    V_c23 -> R6 entry    V_c45 -> R8 grown
//
// ptxas built this kernel with 10 registers, so R0 to R7 are usable. R1 is
// the stack pointer, R2 is v, R7 is r, and R5 holds i, which the store after
// the block still reads. That leaves four entry registers, R0, R3, R4 and R6,
// for f, k, a and b. Because `!v` frees R2 from row 1, f2 takes v's
// register. c is the sixth value and has nowhere left to go, so it grows
// into R8, one of the old count's top two, so the new count is 11,
// which is R8 plus 3.
//
// on_pressure decides whether growing is allowed. With "strict", the same dry
// run refuses (captures/10_sigmoid_strict.json):
//
//     REFUSED_BIND (scratch_pool_dry): ... ran out of registers (R) at
//     V_c45: 5 registers are free to the block there, its other V, E, O,
//     D, Q and X names hold 5 of them while V_c45 is live ...
//
// The refusal spells out the pool and names the row that broke it. With
// "grow" (captures/11_sigmoid_grow.json) the mapping and the count are the
// same as the default's. The default, "auto", grows only when placing
// without growth fails, while "grow" may grow from the start, but a place
// above the count always ranks last, so here the two agree.
//
// The patch (captures/12_sigmoid_patch.json, 13_sigmoid_patched_sass.txt)
// reports regcount_after 11, so the cubin now declares 11 registers per
// thread, and its bytes are verified and its schedule floor-checked. In the
// listing, the block runs from FMUL R0, R2 at 0xc0 to MUFU.RCP R7, R4 at
// 0x1e0, and R8 is first written at 0x160.
//
// How full the register file is, row by row
//
// `sass_textedit {function: "sigmoid_sass", dump_only: true, columns:
// ["live"]}` adds nvdisasm's live count to every row: the number of
// registers that hold a value something still reads
// (captures/14_sigmoid_live.json). It peaks at 10 on 0x160 and 0x170, where c
// is born, and it is back to 6 at 0x1a0, once a, b, c and f2 are folded
// into p.
//
// It is worth comparing with what ptxas did for sigmoid_cuda
// (captures/15_sigmoid_cuda_sass.txt, 16_sigmoid_cuda_live.json). The peak
// is the same 10 live registers, at 0x130 to 0x190, but the count is 14,
// three more than the patched block. ptxas loads the three constants early,
// rounds t straight to an integer (`F2I.NTZ R11, R0`), and folds k << 23 and
// the add into one row, `LEA R4, R11, R4, 0x17`. Your block is not better
// than the compiler here. The point is that every row and register in it is
// yours to change.
//
// Finally, the block is held to the CUDA kernel. The steps run sigmoid_cuda,
// then sigmoid_sass with `same_as` (captures/17_sigmoid_cuda.json,
// 18_sigmoid_same_as.json), and the digests of y are "identical" over a
// million inputs, spread wide enough (a standard deviation of 40) to hit the
// clamp.
//
// In the web UI, the source pane shows each binder's register beside its
// name (v -> R2), and hovering the block lists every scratch name with its
// pool source and "regcount 10 -> 11". After a build, the status line adds a
// "registers grown -> 11" chip, and the SASS pane's live column is the
// sass_textedit column above.
//
// The lesson's last step patches the whole file again, with no function
// named. A patch scoped to one function holds only that function's block, so
// after the sigmoid patch scale_shift_sass would run its marker loop instead
// of its FFMA. The unscoped patch puts both blocks back, as the install left
// them, so both kernels run what this file says.
//
// Two more things to know. CUDA Explorer never moves a register ptxas
// allocated and never spills: it places scratch around what is there, or it
// refuses. And there are wider scratch forms than V0: EV0 and OV0 (an even or
// an odd register), DV0 (an aligned pair), QV0 (an aligned quad, used for
// 128-bit loads in lesson 05-02), XV0 (eight), the uniform forms UV0, UDV0
// and so on (UR0 to UR62, which never grow, so running out refuses with
// uniform_pressure), and the predicates VP0 and UVP0 (lesson 05-02).
// docs/INLINE_SASS_GROUPS.md has the rules.

// ============================================================================
// 3. Try it
// ============================================================================
//
// - In scale_shift_sass, round twice instead of once: `FMUL V_xs, $v, $s`,
//   then `FADD $r, V_xs, $b` (V_xs is a scratch register). same_as now says
//   "differ", and the block trace names out(r) as the first binder to differ.
// - Misspell the opcode (FFMAA). The dry run refuses with REFUSED_SYNTAX and
//   names the row. Leave a source out (`FFMA $r, $v, $s`) and it refuses too,
//   rather than let the assembler fill in RZ.
// - Use v after the block (`y[i] = r + v;`). R2 leaves `auto_released`,
//   because v is still alive after the block.
// - In sigmoid_sass, compute c and b first, fold them into q, and only then
//   compute a. Five values are alive at once instead of six, the strict dry
//   run passes, and regcount_after is null because nothing grows.
// - Drop the `!` (`FMUL V_f, $v, ...`). `released` is empty and
//   `auto_released` says {"R2": 1}, and the placement does not change.
// - Write `y[i] = r * v;` after the sigmoid block. Now `!v` refuses with
//   use_after_release, because v is still alive after the block.
