// LESSON 05-06: Spell SASS the way the assembler reads it, then ask the hardware: the ISA atlas and the playground.
// GPU: RTX PRO 6000 (sm_120a). Plans: fake_bf16_cuda.toml, fake_bf16_sass.toml,
// sass_playground.toml, sass_playground_cuda.toml.
//
// You write SASS as text. The assembler turns each row into a 128-bit word,
// and nvdisasm reads the word back as text. This lesson is about that round
// trip. First the ISA atlas, which reads every row of a block during the
// dry run and says how the assembler will take it, and the refusal codes
// that tell you which stage stopped a mistake. Then the inline SASS
// playground, a kernel template built for asking what one instruction does
// to one input, and what CUDA says when you ask it the same question.
//
// Sections:
//   1. How the atlas reads a block. A bf16 fake-quantization written in CUDA
//      and as seven rows that spell their numbers several ways. The atlas
//      reads six of them exactly and explains the seventh.
//   2. One refusal shape for every mistake. Eight one-row edits, each
//      caught at the build or at bind, and how to read the reply.
//   3. The playground. Make one with kernel_new, check its twenty lines
//      with the dry run, run it, and read the answers from its slots.
//   4. Asking CUDA the same question. The same twenty questions in plain
//      CUDA disagree twice, and CUDA's SASS and the block trace say why.
//   5. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer and
// pick the target 05-06_atlas_and_playground, or run
// `python3 install.py --mcp URL --only 05-06 --check` from the lessons
// directory.

#include "common/lessons.cuh"

// The twenty playground questions in plain CUDA. Section 3's kernel asks
// them in its block's else, and section 4's kernel asks them outright, so
// read this helper when you reach section 3.
__device__ __forceinline__ void ask_in_cuda(const float* fv, const unsigned* iv, const unsigned* g,
                                            const unsigned* sm, float* F, unsigned* U) {
    const float a = fv[0], b = fv[1], zero = fv[2], nzero = fv[3], inf = fv[4], qnan = fv[5], den = fv[6];
    const unsigned big = iv[0], imax = iv[1], three = iv[5];
    F[0] = a + b;           F[1] = fmaf(a, a, b);   F[2] = (float)(int)big;
    U[0] = imax + three;    U[1] = g[2];            U[2] = sm[1];
    F[3] = 1.0f / zero;     F[4] = 1.0f / nzero;    F[5] = 1.0f / inf;
    F[6] = rsqrtf(den);     F[7] = rsqrtf(nzero);
    F[8] = fminf(a, qnan);  F[9] = fmaxf(qnan, b);
    U[3] = __float_as_uint(rsqrtf(b));   U[4] = __float_as_uint(qnan + a);
    U[5] = __float_as_uint(fminf(qnan, qnan));
    U[6] = __float2int_rn(a);   U[7] = __float2int_rd(b);
    U[8] = __float2int_rn(inf); U[9] = __float2int_rn(qnan);
}

// ============================================================================
// 1. How the atlas reads a block
// ============================================================================
//
// Both kernels compute y = bf16(clamp(x * scale)), kept in f32, which is what
// a bf16 training step does to its activations. They clamp to bf16's
// largest finite value, round to nearest even at bit 16 with integer math,
// u + 0x7fff + ((u >> 16) & 1), and then mask the low half off.
// fake_bf16_sass writes it as seven rows and spells its numbers several
// ways (decimal 16, hex 0x7fff, negative hex -0x10000, and floats in e
// notation). It also leaves out IADD3's two carry-out predicates, which
// nothing reads.

#define BF16_MAX 3.3895313892515355e38f    // bf16's largest finite value, 0x7f7f0000

// bf16(clamp(v * scale)), kept in f32: what both kernels compute.
__device__ __forceinline__ float fake_bf16(float v, float scale) {
    const float t = fmaxf(fminf(v * scale, BF16_MAX), -BF16_MAX);      // clamp
    const unsigned u = __float_as_uint(t);
    return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);  // nearest even
}

extern "C" __global__ void fake_bf16_cuda(const float* __restrict__ x, float* __restrict__ y, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = fake_bf16(x[i], scale);
}

extern "C" __global__ void fake_bf16_sass(const float* __restrict__ x, float* __restrict__ y, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    float r;
    __sass__(in(v), in(scale), out(r)) {
        FMUL V_u, $v, $scale
        FMNMX V_u, V_u, 3.3895313892515355e38, PT     // min(t, BF16_MAX)
        FMNMX V_u, V_u, -3.3895313892515355e+38, !PT  // max(t, -BF16_MAX)
        SHF.R.U32.HI V_lsb, RZ, 16, V_u               // u >> 16
        LOP3.LUT V_lsb, V_lsb, 1, RZ, 0xc0, !PT       // & 1: the lowest bf16 bit
        IADD3 V_lsb, V_u, 0x7fff, V_lsb               // u + 0x7fff + lsb
        LOP3.LUT $r, V_lsb, -0x10000, RZ, 0xc0, !PT   // & 0xffff0000
    } else {
        r = fake_bf16(v, scale);
    }
    y[i] = r;
}

// The dry run, `inline_sass {function: "fake_bf16_sass", dry_run: true}`,
// reads every block row of the file against the ISA schema and reports
// `atlas` (captures/01_bf16_atlas.json). Here it read 27 rows, the seven
// below and the playground's twenty in section 3, and 26 of them exactly.
// It lists only the one it did not:
//
//     IADD3 V_lsb, V_u, 0x7fff, V_lsb   verdict "guess"
//     differs: "missing Pd (predicate)", "missing Pd2 (predicate)"
//
// Pd and Pd2 are IADD3's two carry-outs, the ones the row leaves out, and
// nvdisasm prints them as PT, PT when nothing reads them. The atlas has
// four verdicts. "exact" rows are not listed. "reordered"
// means the modifiers are out of nvdisasm's order, and `use` gives the head
// to write instead. "close" means the row fits a form only loosely, and
// "guess" means the atlas had to assume something. The atlas advises and
// the build judges, and the build takes this row, because a destination
// that nothing reads, such as an unused carry-out, may be left out. The
// bound rows show what the assembler will read:
//
//     sass "IADD3 R3, PT, PT, R0, 0x7fff, R3"
//       source_sass "IADD3 R3, R0, 0x7fff, R3"   (as you wrote it)
//     sass "LOP3.LUT R7, R3, 0xffff0000, RZ, 0xc0, !PT"
//       source_sass "LOP3.LUT R7, R3, -0x10000, RZ, 0xc0, !PT"
//
// The mapping is v -> R2, scale -> R4, r -> R7, V_u -> R0 and V_lsb -> R3.
// Only the first row reads scale, so its register is free again for V_lsb.
//
// nvdisasm prints the patched rows in its own spelling
// (captures/02_bf16_patched.txt):
//
//     [0xe0]  FMNMX R0, R0, 3.38953138925153547590e+38, PT;
//     [0x100] SHF.R.U32.HI R3, RZ, 0x10, R0;
//     [0x120] IADD3 R3, PT, PT, R0, 0x7fff, R3;
//     [0x130] LOP3.LUT R7, R3, 0xffff0000, RZ, 0xc0, !PT;
//
// Every spelling of a value assembles to the same bits. A float is rounded
// to the operand's width, so the decimal 3.3895313892515355e38 lands
// exactly on 0x7f7f0000. The steps then run fake_bf16_cuda and hold the
// SASS kernel to it with `same_as`, which says "identical"
// (captures/03_bf16_same_as.json). The plan's scale of 1e38 makes the clamp
// bite on every |x| above 3.39, so both sides of the clamp are checked.
//
// In the web UI, the source editor asks the atlas about each block row as
// you type. Hover an opcode for its reading, form and operand widths. A row
// not read exactly gets a dotted mark, never an error. Ctrl+. offers
// `Use <head>` when only the head differs, and Alt+I opens the row in the
// ISA atlas pane, whose Replace line writes your pick back.

// ============================================================================
// 2. One refusal shape for every mistake
// ============================================================================
//
// Every refusal has the same shape, {ok: false, stage, code, error,
// detail}. `code` names the stage that refused (REFUSED_BIND, REFUSED_PATCH
// and so on), and `detail.code` names the check that fired. Each step below
// changes one row of fake_bf16_sass, posts the file so edited to the
// project (`project_build {id, target, files: {<this file>: <edited
// text>}}`), and dry-runs the block. The build replies `memo: "hit"`,
// because a block's rows are not part of the marker build, only its
// binders are, so nvcc has nothing new to compile. The dry run is the
// first step that reads the rows.
//
//   the edit                         caught at  code and detail.code
//   FMULL V_u, $v, $scale      (04)  bind       REFUSED_BIND, vsass
//   fmul V_u, $v, $scale       (05)  build      syntax
//   FMUL V_u, $v               (06)  bind       REFUSED_BIND, assemble
//   FMNMX $v, V_u, ...         (07)  bind       REFUSED_BIND, write_to_in
//   FMUL V_u, V2, $scale       (08)  bind       REFUSED_BIND,
//                                               scratch_read_before_write
//   IMAD.WIDE.U32 DV0.y,..     (09)  bind       REFUSED_BIND, width_mismatch
//   LOP3.LUT V_lsb, V_lsb, 1.0 (10)  bind       REFUSED_BIND, assemble
//   SHF.R.HI.U32 V_lsb, ...    (11)  bind       REFUSED_BIND, assemble
//
// The number is the capture, captures/04_mistake_typo.json to
// 11_mistake_reordered.json, and each holds the error whole. What the
// errors say:
//
// - FMULL: "FMULL is not an instruction on sm_120a". The
//   atlas only guessed ("FMULL is not an sm_120a mnemonic;
//   read as FMUL"), but placing scratch registers needs every
//   row's reads and writes, so it is the first check to trip
//   on an unknown opcode.
// - fmul: "'fmul' is not an opcode (want an upper-case mnemonic ...)",
//   before nvcc runs. A refused project build would leave the project's
//   copy of the file holding the bad row, so this step builds a throwaway
//   copy under a fresh name with propose_version. It is refused, so nothing
//   is saved.
// - FMUL V_u, $v: "the assembler read it as `FMUL R0, R2, RZ`, filling
//   operand 3 (RZ, a source) with a null register". A missing source
//   changes the math, so only a discarded destination may be left out.
// - FMNMX $v: detail {binder: "v", unit: "R2", row: 1}, because "an in
//   binder is read-only. The fix: bind it inout, or write a scratch
//   register".
// - FMUL V_u, V2: detail {scratch: "V2", unit: "R3", row: 0}. Nothing in the
//   block writes V2 first, so R3 would still hold the kernel's own value.
// - DV0.y: "line 89: DV0.y is 32 bits but IMAD.WIDE.U32 writes 64: write
//   DV0.".
// - 1.0: "1.0 is a float but this operand is an integer: write its F32 bit
//   pattern 0x3f800000 if you mean the bits".
// - SHF.R.HI.U32: the atlas says "reordered", use "SHF.R.U32.HI", and the
//   dry run refuses, because the assembler's canonical spelling is
//   'SHF.R.U32.HI R3, RZ, 0x10, R0', so "nvdisasm reads the emitted word
//   back as a DIFFERENT instruction". Every row makes that round trip at
//   bind, so write the `use` head.
//
// The rule of thumb is spelling at the build, then meaning and the round
// trip through the assembler at bind, which a dry run shows. The last two
// steps of this section post the file back as written and patch it.

// ============================================================================
// 3. The playground
// ============================================================================
//
// What does MUFU.RSQ return for a denormal, which NaN does an FADD hand
// back, and how does F2I round a tie? CUDA cannot ask, because it picks the
// instructions for you and may add a fix-up around them or fold them away
// (section 4 shows both). The playground asks the hardware directly. You
// write the instruction on one line of a block, point its result at a slot,
// build, run and read the slot, with no harness and no host code.
//
// Making one. Open + New (Alt+N) and choose "Inline SASS Playground".
// Its array slots use $f[0] where this lesson uses $f0. Over MCP,
// `kernel_new {name, template: "sass_playground", gpu_type}` builds a
// kernel of your own, saves its plan and patches its block. This lesson's
// playground is already part of its project target. It keeps individual
// binders for block tracing, twenty example rows and an else that asks
// CUDA, so the steps only dry-run kernel_new,
// which checks the request and builds nothing
// (captures/12_play_new_dry.json: ok, free: true, start {template:
// "sass_playground", plan: "sass_playground"}). The same request for the L4
// refuses (captures/13_play_new_l4.json) with code template_unavailable and
// detail {min_sm: 100, arch: "sm_89"}. That floor belongs to the template's
// example lines, which are Blackwell spellings, and not to inline SASS
// (lesson 05-07 runs blocks on the L4).
//
// The kernel runs one warp. Its inputs are $a 1.5, $b -2.25, $zero, $nzero,
// $inf, $qnan (0x7fc00000), $den (2^-149), the integer patterns $big
// (2^24 + 1), $imax, $imin, $beef, $m1 and $three, $lane, a global address
// $g.64 (mem[i] = i) and a shared address $s (sm[i] = 0x5000 + i). Each lane
// has ten float slots, $f0 to $f9, and ten 32-bit slots, $u0 to $u9, which
// are inout binders on f[10*lane + k] and u[10*lane + k], stored after the
// block. The inputs come from the plan and never from literals, because
// ptxas would rebuild a constant inside the marker loop, and the match
// refuses that.

extern "C" __global__ void sass_playground(const float* fv, const unsigned* iv,
                                           float* f, unsigned* u, unsigned* mem) {
    __shared__ unsigned sm[32];
    const unsigned lane = threadIdx.x;         // $lane   0..31
    sm[lane] = 0x5000u + lane;
    __syncthreads();
    const float a = fv[0];                     // $a      1.5          0x3fc00000
    const float b = fv[1];                     // $b      -2.25        0xc0100000
    const float zero = fv[2];                  // $zero   +0
    const float nzero = fv[3];                 // $nzero  -0           0x80000000
    const float inf = fv[4];                   // $inf    +inf         0x7f800000
    const float qnan = fv[5];                  // $qnan   a quiet NaN  0x7fc00000
    const float den = fv[6];                   // $den    2^-149       0x00000001, the smallest denormal
    const unsigned big = iv[0];                // $big    16777217 = 2^24 + 1: no float holds it
    const unsigned imax = iv[1];               // $imax   0x7fffffff
    const unsigned imin = iv[2];               // $imin   0x80000000
    const unsigned beef = iv[3];               // $beef   0xdeadbeef
    const unsigned m1 = iv[4];                 // $m1     0xffffffff = -1
    const unsigned three = iv[5];              // $three  3
    unsigned* g = mem;                         // $g.64   global address: mem[i] = i
    const unsigned s = (unsigned)__cvta_generic_to_shared(sm);  // $s  shared address: sm[i] = 0x5000 + i
    float* F = f + 10 * lane;                  // $f0..$f9: this lane's float slots
    unsigned* U = u + 10 * lane;               // $u0..$u9: this lane's 32-bit slots
    __sass__(in(a), in(b), in(zero), in(nzero), in(inf), in(qnan), in(den),
             in(big), in(imax), in(imin), in(beef), in(m1), in(three), in(lane),
             in_64(g), in(s),
             inout(f0 = F[0]), inout(f1 = F[1]), inout(f2 = F[2]), inout(f3 = F[3]),
             inout(f4 = F[4]), inout(f5 = F[5]), inout(f6 = F[6]), inout(f7 = F[7]),
             inout(f8 = F[8]), inout(f9 = F[9]),
             inout(u0 = U[0]), inout(u1 = U[1]), inout(u2 = U[2]), inout(u3 = U[3]),
             inout(u4 = U[4]), inout(u5 = U[5]), inout(u6 = U[6]), inout(u7 = U[7]),
             inout(u8 = U[8]), inout(u9 = U[9])) {
        FADD $f0, $a, $b                        // f[0] = -0.75
        FFMA $f1, $a, $a, $b                    // f[1] = 0: 1.5 * 1.5 - 2.25
        I2FP.F32.S32 $f2, $big                  // f[2] = 16777216: 2^24 + 1 rounds to even
        IADD3 $u0, PT, PT, $imax, $three, RZ    // u[0] = 2147483650 = 0x80000002: it wraps
        LDG.E $u1, desc[AUTO][$g.64+0x8]        // u[1] = mem[2] = 2
        LDS $u2, [$s+0x4]                       // u[2] = sm[1] = 20481 = 0x5001
        MUFU.RCP $f3, $zero                     // f[3] = +inf
        MUFU.RCP $f4, $nzero                    // f[4] = -inf
        MUFU.RCP $f5, $inf                      // f[5] = 0
        MUFU.RSQ $f6, $den                      // f[6] = +inf: the denormal reads as 0
        MUFU.RSQ $f7, $nzero                    // f[7] = -inf
        FMNMX $f8, $a, $qnan, PT                // f[8] = 1.5: min drops the NaN
        FMNMX $f9, $qnan, $b, !PT               // f[9] = -2.25: so does max
        MUFU.RSQ $u3, $b                        // u[3] = 0x7fffffff: a NaN
        FADD $u4, $qnan, $a                     // u[4] = 0x7fffffff, not 0x7fc00000
        FMNMX $u5, $qnan, $qnan, PT             // u[5] = 0x7fffffff
        F2I.NTZ $u6, $a                         // u[6] = 2: 1.5 rounds to even
        F2I.FLOOR.NTZ $u7, $b                   // u[7] = 0xfffffffd = -3
        F2I.NTZ $u8, $inf                       // u[8] = 0x7fffffff: it saturates
        F2I.NTZ $u9, $qnan                      // u[9] = 0
    } else {                                    // the same questions, asked in CUDA
        ask_in_cuda(fv, iv, g, sm, F, U);
    }
}

// The dry run is a spelling check, and it names its kernel:
// `inline_sass {function: "sass_playground", dry_run: true}`
// (captures/14_play_bind.json). So its instances are the playground's block
// alone, and unpatched_functions lists fake_bf16_sass's block 0, which a
// build scoped this way would leave as its marker loop. The atlas reads every
// block of the file, so it again reads 27 rows with 26 exact, and the one it
// lists is section 1's IADD3, so all 20 playground lines are forms it knows.
// The playground's rows show the registers, for example `MUFU.RSQ R35, R13`
// ($f6 is R35 and $den is R13) and `F2I.FLOOR.NTZ R32, R11` ($u7 and $b).
// Row 0 is a row you did not write, `LDC.64 R22, c[0x0][0x3a0]` with the
// note "input constant load (g)". It loads the mem pointer, which ptxas sank
// into the marker loop, and the tool keeps it because it alone defines $g.
// The patch takes the whole file, so fake_bf16_sass stays runnable
// (captures/15_play_patch.json). It gives the six MUFU rows write scoreboards
// (W2, W3, W4, W5, W2, W2) and the four F2I rows W0, because their results
// arrive after a variable time. FMNMX and FADD get none.
//
// `run {function: "sass_playground", detail: "full"}` returns each buffer,
// and Execution > Overview shows its first ten values, which are lane 0's
// slots (captures/16_play_run.json; outputs/2 is f, and outputs/3 is u, as
// unsigned decimals):
//
//     MUFU.RCP $f3, $zero        f[3] Infinity
//     MUFU.RCP $f4, $nzero       f[4] -Infinity     the sign of zero kept
//     MUFU.RSQ $f6, $den         f[6] Infinity      as if $den were +0
//     FMNMX $f8, $a, $qnan, PT   f[8] 1.5           min returns the number
//     FMNMX $f9, $qnan, $b, !PT  f[9] -2.25         and so does max
//     MUFU.RSQ $u3, $b           u[3] 2147483647    0x7fffffff, a NaN
//     FADD $u4, $qnan, $a        u[4] 2147483647    0x7fffffff again
//     FMNMX $u5, $qnan, $qnan    u[5] 2147483647    and again
//     F2I.NTZ $u6, $a            u[6] 2             1.5 goes to 2
//     F2I.NTZ $u8, $inf          u[8] 2147483647    saturates at INT_MAX
//
// The first six rows give f[0] -0.75, f[1] 0.0, f[2] 16777216.0 (2^24 +
// 1 rounds to even), u[0] 2147483650 (it wraps), u[1] 2 and u[2] 20481. So
// MUFU.RSQ reads the smallest denormal as zero, every NaN these units make
// is 0x7fffffff whatever NaN went in, and FMNMX with one NaN returns the
// other operand.
//
// New inputs need no rebuild. `run {..., plan: "more", remember: false}`
// uses sass_playground@more.toml, a named plan for the same function
// (captures/17_play_run_more.json). There f[6] = MUFU.RSQ(2^-126) =
// 9.223372036854776e+18 = 2^63, so the smallest normal float is read as
// itself, f[5] = MUFU.RCP(-inf) = -0.0, u[6] = F2I.NTZ(2.5) = 2 (a tie goes
// to the even neighbour), and u[8] = F2I.NTZ(-inf) = 2147483648, INT_MIN.
// `remember: false` keeps the stored launch on the main plan.

// ============================================================================
// 4. Asking CUDA the same question
// ============================================================================
//
// sass_playground_cuda asks the same twenty questions in plain CUDA, with
// ask_in_cuda (also the playground's else), under the same inputs and into
// the same slots. Where it disagrees with the playground, its SASS shows
// which question CUDA really asked.

extern "C" __global__ void sass_playground_cuda(const float* fv, const unsigned* iv,
                                                float* f, unsigned* u, unsigned* mem) {
    __shared__ unsigned sm[32];
    const unsigned lane = threadIdx.x;
    sm[lane] = 0x5000u + lane;
    __syncthreads();
    ask_in_cuda(fv, iv, mem, sm, f + 10 * lane, u + 10 * lane);
}

// `run {function: "sass_playground_cuda", detail: "full", same_as: <the
// playground's run_id>}` says state "differ", in f and in u
// (captures/18_ask_cuda.json). Two of lane 0's twenty slots disagree:
//
//     f[6] 2.6713736197295556e+22   (the playground: Infinity)
//     u[5] 2143289344 = 0x7fc00000  (the playground: 2147483647)
//
// CUDA's own SASS says why (captures/19_ask_cuda_sass.txt, where R12 is
// den):
//
//     FSETP.GEU.AND P0, PT, |R12|, 1.175494350822287508e-38, PT;
//     @!P0 FMUL R12, R12, 16777216;      below 2^-126, times 2^24
//     MUFU.RSQ R15, R12;
//     @!P0 FMUL R15, R15, 4096;          and the answer times 2^12
//
// rsqrtf knows that MUFU.RSQ flushes denormals, so it scales them into
// range first. And fminf(qnan, qnan) has no FMNMX at all, because min(x, x)
// was folded to x, so `STG.E desc[UR6][R6.64+0x14], R13` stores the loaded
// NaN itself (fv[5], in R13) into u[5]. CUDA is not a second opinion on the
// instruction. It asks a different question, and its SASS shows which.
//
// The block trace (lesson 05-03) checks the same thing binder by binder.
// `trace {function: "sass_playground", scope: "block", sb_scope:
// "program+stalls"}` runs the playground's SASS and its else on the same
// inputs. The traced build adds probe rows around the block, and with only
// the scoreboards free to move (sb_scope block or program) the scheduler
// finds no room for them beside ptxas's own loads, so the step lets it
// re-stall the whole function (lesson 05-05). Its full reply for this
// kernel is large, so the step asks for an outline (max_bytes 8000), and
// `trace_list {kind: "diff", limit: 1}` gives its verdict
// (captures/20_ask_vs_cuda_verdict.json): "differs", first at the binder
// line that holds f4 to f7.

// ============================================================================
// 5. Try it
// ============================================================================
//
// The items that end in a question are open experiments. No capture here
// answers them, so your own run is the answer.
//
// - Write the IADD3 with its PT, PT. The atlas reads all 27 rows exactly,
//   and the bytes in captures/02_bf16_patched.txt do not change.
// - Spell the mask 4294901760 or -65536. The bound row still reads
//   0xffff0000.
// - Write the clamp's float as 0x7f7f0000. What does bind make of an
//   integer spelling where the operand is a float?
// - Put `MUFU.SQRT $f3, $den` in place of the first RCP line, and sqrtf in
//   ask_in_cuda. Does MUFU.SQRT read the denormal as zero too?
// - In sass_playground@more.toml, set $den (fv[6]) to the largest denormal,
//   1.1754942106924411e-38, and run plan "more" again. Does MUFU.RSQ read
//   every denormal as zero?
// - Add `FMNMX $f9, $nzero, $zero, PT` (the min of -0 and +0). Which zero
//   comes back?
