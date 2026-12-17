// LESSON 05-07: Inline SASS beside a CALL and a jump table, on the L4, and across four arches.
// GPU: RTX PRO 6000 (sm_120a), with steps on the L4 (sm_89), H100 (sm_90a)
// and B300 (sm_103a). Plans: bias_act_cuda.toml, bias_act_sass.toml,
// dequant_i8_cuda.toml, dequant_i8_sass.toml, dequant_i8_all.toml,
// softmax_div_cuda.toml, softmax_div_sass.toml.
//
// The earlier inline SASS lessons put a block in a simple kernel on one GPU.
// This one takes blocks to harder places. First a function whose code after
// the block holds addresses (a jump table and a CALL), so the tool must
// follow them when the block changes the function's length. Then the L4,
// whose loads and stores read a memory descriptor their text never prints.
// Last, one block built for four arches, to see what changes when only the
// GPU does. One project target serves all three, built for each GPU in turn.
//
// Sections:
//   1. A block beside a CALL and a jump table. A grouped epilogue whose
//      activation is picked by a switch and whose silu divides. You see
//      what the patch rewrites (a return address) and what it leaves alone
//      (the jump table).
//   2. When ptxas's own rows are judged. A switch on a kernel argument
//      dispatches on uniform registers, and the patch refuses on two of
//      ptxas's rows until the scheduler may re-stall them.
//   3. On the L4, the hidden descriptor. An int8 dequant whose block loads
//      and stores, and how the tool proves which descriptor pair they read.
//   4. What refuses on the L4, and why. Exact mode, a descriptor loaded
//      after the block, and a row that writes the pair.
//   5. One block, four arches. A softmax division built for sm_89, sm_90a,
//      sm_103a and sm_120a: the text stays, the registers and control words
//      change, and the answer does not.
//   6. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on (the builds
// and patches need no GPU). To run the steps yourself, open the project
// "CUDA Explorer lessons" in CUDA Explorer and pick the target
// 05-07_calls_and_arches, or run `python3 install.py --mcp URL --only 05-07
// --check` from the lessons directory.

#include "common/lessons.cuh"

// ============================================================================
// 1. A block beside a CALL and a jump table
// ============================================================================
//
// The kernels compute y = activation_g((x + bias[c]) * scale[g]) for six
// groups g (blockIdx.y), each with its own scale and its own activation code
// acts[g], which is the epilogue of a grouped matmul. bias_act_cuda does it
// all in CUDA, and bias_act_sass does the bias add and the scale in a
// two-row block. Both call the same activation().
//
// Two things in activation() hold addresses. A switch with six cases
// becomes a jump table: the case number picks a word of a constant bank
// (LDC c[0x2][...]) and BRX jumps by it. And silu's IEEE f32 divide (these
// lessons build without fast math) checks its operands with FCHK and CALLs a
// slow-path subroutine placed after the kernel's EXIT. The plan gives group
// g the code g, so one launch runs every case, and it draws x wide (a
// standard deviation of 60), so that where h < -88.7, expf(-h) overflows to
// inf, which is the operand the slow path exists for. A wrong return
// address would hang or fault instead of passing.

// Group g's activation: relu, gelu (tanh), silu, hardswish, leaky relu,
// identity. Six cases, so ptxas dispatches through a jump table.
__device__ __forceinline__ float activation(float h, int code) {
    switch (code) {
    case 0: return fmaxf(h, 0.f);
    case 1: return 0.5f * h * (1.f + tanhf(0.7978845608f * (h + 0.044715f * h * h * h)));
    case 2: return h / (1.f + expf(-h));                // the IEEE divide: FCHK, then a CALL
    case 3: return h * fminf(fmaxf(h + 3.f, 0.f), 6.f) * (1.f / 6.f);
    case 4: return h > 0.f ? h : 0.01f * h;
    default: return h;
    }
}

extern "C" __global__ void bias_act_cuda(const float* __restrict__ x, const float* __restrict__ bias,
                                         const float* __restrict__ scale, const int* __restrict__ acts,
                                         float* __restrict__ y, int cols, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int g = blockIdx.y;
    const float h = (x[g * n + i] + bias[i % cols]) * scale[g];
    y[g * n + i] = activation(h, acts[g]);
}

extern "C" __global__ void bias_act_sass(const float* __restrict__ x, const float* __restrict__ bias,
                                         const float* __restrict__ scale, const int* __restrict__ acts,
                                         float* __restrict__ y, int cols, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int g = blockIdx.y;
    const float v = x[g * n + i];
    const float b = bias[i % cols];
    const float s = scale[g];
    float h;
    __sass__(in(v), in(b), in(s), out(h)) {
        FADD V_sum, $v, $b
        FMUL $h, V_sum, $s
    } else {
        h = (v + b) * s;
    }
    y[g * n + i] = activation(h, acts[g]);
}

// Before the patch. sass_provenance reads bias_act_sass as built with its
// marker loop (lesson 05-01). captures/01_call_marker_loop.txt shows the
// loop at rows 43 to 55 (S2R, UMOV, ISETP, MOV, five STS, an LDS, CS2UR,
// ULOP3, BRA.U), and then the switch:
//
//     [58] LDG.E.CONSTANT R2, ...            acts[g]
//     [59] ISETP.GT.AND P0, PT, R2, 0x1, PT  and [60] @P0 BRA: codes above
//                                            1 go to a second table
//     [61] VIMNMX.U32 R2, R2, 0x2, PT        a negative code becomes 2
//     [63] LDC R2, c[0x2][R5]                this code's table word
//     [65] 0x0410  BRX R2 -0x420             to pc + 16 + imm + word
//
// ptxas also records each BRX's targets in the cubin, and the tool proves
// the table from that record. captures/02_call_call_site.txt shows the
// divide:
//
//     [114] FCHK P0, R0, R9          can the fast sequence do h / d?
//     [120] @!P0 BRA                 it can, so skip the call
//     [121] 0x0790  MOV R2, 0x7b0    the return address, baked in
//     [122] 0x07a0  CALL.REL.NOINC `($__internal_0_$__cuda_sm3x_div_rn_
//                   noftz_f32_slowpath)`
//     [136] 0x0880  EXIT, then [137] the subroutine's first row
//
// The subroutine ends in RET.REL.NODEC R2, which jumps to the address held
// in R2. An edit that moves the CALL must change that MOV.
//
// The dry run, `inline_sass {function: "bias_act_sass", dry_run: true}`,
// maps v to R2, b to R6, s to R8, h to R0 and V_sum to R3 (pool_source
// "entry"), and auto_released frees R2 and R6 after row 1 and R8 after row
// 2 (captures/03_call_bind.json). An accepted shape is silent, so nothing
// mentions the CALL or the BRX. R2 holds v here and, much later, the return
// address, yet it is free after row 1, because the MOV writes R2 before the
// CALL, so R2 is live only from there to the CALL. Liveness learns that from
// a summary of the callee instead of walking into it
// (docs/INLINE_SASS_CALLS.md).
//
// The patch gives the two rows {S4 Y W- R- B0,1,5} and {S3 Y W- R- B-},
// with the bytes verified and the schedule floor-checked
// (captures/04_call_patch.json). Its schedule_verdict is still
// "unverified", because "cubin0:bias_act_sass changed outside nvidia_mimicry's
// fill". The edit rewrote one of ptxas's rows outside the block, the MOV
// below, so these bytes are not ptxas's words plus a scheduler fill, and
// the verdict store has no record of them. Nothing refuses to run them, and
// same_as below is the check.
//
// What moved (captures/05_call_patched_sass.txt). Thirteen marker rows
// became three, so everything after them sits 0xa0 bytes earlier:
//
//     [0x370] BRX R2 -0x420      was at 0x410: the same word
//     [0x6f0] MOV R2, 0x710      was MOV R2, 0x7b0 at 0x790: re-baked
//     [0x700] CALL.REL.NOINC L_07f0
//
// A BRX's offset is relative, and it moved together with all its case
// heads, so neither the BRX nor the table changes. (A block between a BRX
// and some of its heads would get the table rewritten, never the BRX.) The
// return address is absolute, so the edit rewrote the MOV.
//
// Then the runs (captures/06_call_cuda.json, 07_call_same_as.json). same_as
// says "identical" over all 6 x 65536 outputs, every case, silu's slow-path
// lanes included, and both kernels run in about 5 us.
//
// One limit: the SASS trace cannot instrument this function. It refuses
// with sasstrace_sched_verify and lists four dependencies it cannot cover,
// among them the FCHK row and both BRX, because it cannot place its probes
// without changing a control word of the kernel as compiled
// (captures/08_call_trace_refused.json).
//
// In the web UI, click the divide's line (case 2). Its rows light up in the
// SASS pane, FCHK and the CALL among them.

// ============================================================================
// 2. When ptxas's own rows are judged
// ============================================================================
//
// Most code switches on a kernel argument, `switch (act)`, rather than on a
// value per group. The steps edit bias_act_sass that way, giving it an
// argument `int act` and switching on it, and post the file so edited
// (`project_build {id, target, files: {<this file>: <edited text>}}`). The
// case number is now the same for the whole warp, so ptxas dispatches on
// uniform registers (captures/09_switch_dispatch.txt):
//
//     [57] UISETP.GT.AND UP0, UPT, UR4, 0x1, UPT   [58] BRA.U
//     [59] UVIMNMX.U32 UR4, UR4, 0x2, UPT   ...   [63] BRXU UR4 -0x400
//
// Its patch refuses with REFUSED_SCHED at stage sched
// (captures/10_switch_refused.json). The headline says that the UISETP
// "reads UR4, and `UVIMNMX.U32 UR4, UR4, 0x2, UPT` ... overwrites it 14
// cycles later; the read needs 15". That is a write-after-read hazard. A
// row reads its sources some cycles after it issues, so a later row that
// writes the same register too soon could change it before the read, and
// the scheduler's model gives this read 15 cycles. Both are ptxas's rows,
// after your block, and the headline counts rows from 1, where
// sass_provenance counts from 0. `cause` says why ptxas's own spacing was
// judged at all: a control row (the BRA.U) sits in the window, and "the
// scheduler's CFG does not follow CALL/RET edges", so under sb_scope block
// it cannot vouch for the compiler's spacing and judges it by its model.
// `fix` names the way out, and forceable is true.
//
// The fix is the sb_scope of lesson 05-05.
// `inline_sass {..., sb_scope: "program+stalls", spans: true}` re-solves
// the whole function's scoreboards and may re-stall ptxas's rows, so the
// pair gets its cycle. The reply says tier "full-refill", with the FADD at
// {S4 Y W- R- B0,1,3} and the FMUL at {S1 W- R- B2}
// (captures/11_switch_fixed.json). In the web UI, sb_scope is the setting
// "Reschedule scope", under Edit loop.
//
// What the tool refuses outright in such a function is a short list, each
// one refused_function_shape (docs/INLINE_SASS_CALLS.md and
// INLINE_SASS_JUMPTABLES.md): a CALL it cannot follow (guarded, not
// CALL.REL.NOINC, a register target, a nested CALL, or no MOV within 64
// rows), a RET that no followed CALL reaches, a BRX with no complete
// record, a JMX, a CALL, callee or return point inside the marker loop, and
// a block right after a CALL.

// ============================================================================
// 3. On the L4, the hidden descriptor
// ============================================================================
//
// From sm_90 on, a global load or store names its memory descriptor, a pair
// of uniform registers that tells the memory system how to treat the
// address (`LDG.E R4, desc[UR4][R2.64]`, lesson 05-02). On sm_89 and sm_80
// every global load and store reads such a pair too, but its text never
// prints it (`LDG.E R4, [R2.64]`). A block there may still hold LDG, STG,
// ATOMG and LDGSTS. The tool proves which pair the kernel uses and encodes
// it into each row's word, or the block loads its own. When it cannot prove
// the pair, or a row touches it, it refuses by name (docs/INLINE_SASS.md
// section 22, and section 4 below).
//
// Weight-only int8 quantization stores 4 weights per 32-bit word and one
// f32 scale per 128 weights. All three kernels turn them back into floats,
// four per thread, with one 16-byte store. dequant_i8_cuda's (signed char)
// casts compile to I2F conversions. The two SASS kernels use bit tricks
// instead:
//
//   w ^ 0x80808080         each signed byte b becomes b + 128 (0 to 255)
//   PRMT ..., 0x4b000000   makes the word 0x4b0000xx, which as a float is
//                          exactly 2^23 + b + 128
//   FADD -(2^23 + 128)     leaves b, exactly
//   FMUL s                 scales it
//
// The trick replaces each conversion with a PRMT and an FADD, which pays
// off where a kernel converts more than it moves, because a conversion
// (I2F) issues at a lower rate than an FADD. This kernel loads 4 bytes and
// stores 16 for each word, so the memory sets its time, and all three tie
// (lesson 07-01 shows why a memory-bound kernel's SASS can only tie).
//
// dequant_i8_sass's block loads the word and stores the float4, and the
// scale is loaded in CUDA, before the block. dequant_i8_all's block does
// all three.

#define GROUP 128                                   // int8 weights per scale

// Four int8 weights times their group's scale: what all three kernels compute.
__device__ __forceinline__ float4 dequant4(unsigned w, float s) {
    return make_float4((signed char)(w) * s, (signed char)(w >> 8) * s,
                       (signed char)(w >> 16) * s, (signed char)(w >> 24) * s);
}

extern "C" __global__ void dequant_i8_cuda(const unsigned* __restrict__ q,   // [words] 4 x int8
                                           const float* __restrict__ scale,  // [words / 32]
                                           float4* __restrict__ y,           // [words] 4 x f32
                                           int words) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    y[i] = dequant4(q[i], scale[i / (GROUP / 4)]);
}

// The LDG is written as nvdisasm prints it on sm_89, and the STG with
// desc[AUTO]. Both spellings mean "the function's own descriptor".
extern "C" __global__ void dequant_i8_sass(const unsigned* __restrict__ q,
                                           const float* __restrict__ scale,
                                           float4* __restrict__ y,
                                           int words) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const float s = scale[i / (GROUP / 4)];         // a CUDA load, before the block
    __sass__(in_64(pq = q + i), in(s), in_64(py = y + i)) {
        LDG.E.CONSTANT V_w, [$pq.64]                  // as nvdisasm prints it
        LOP3.LUT V_w, V_w, 0x80808080, RZ, 0x3c, !PT  // w ^ 0x80808080: byte b is b + 128
        MOV V_magic, 0x4b000000                       // 2^23 as f32 bits
        PRMT Q_y.x, V_w, 0x7650, V_magic              // 0x4b0000xx = 2^23 + (b0 + 128)
        PRMT Q_y.y, V_w, 0x7651, V_magic              // ... byte 1
        PRMT Q_y.z, V_w, 0x7652, V_magic              // ... byte 2
        PRMT Q_y.w, V_w, 0x7653, V_magic              // ... byte 3
        FADD Q_y.x, Q_y.x, -8388736                   // - (2^23 + 128) leaves b0, exactly
        FADD Q_y.y, Q_y.y, -8388736
        FADD Q_y.z, Q_y.z, -8388736
        FADD Q_y.w, Q_y.w, -8388736
        FMUL Q_y.x, Q_y.x, $s                         // b * scale
        FMUL Q_y.y, Q_y.y, $s
        FMUL Q_y.z, Q_y.z, $s
        FMUL Q_y.w, Q_y.w, $s
        STG.E.128 desc[AUTO][$py.64], Q_y             // with desc[AUTO]: the same pair
    } else {
        y[i] = dequant4(q[i], s);
    }
}

// dequant_i8_all loads the scale in the block too, so no global-memory op
// is left outside it.
extern "C" __global__ void dequant_i8_all(const unsigned* __restrict__ q,
                                          const float* __restrict__ scale,
                                          float4* __restrict__ y,
                                          int words) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    __sass__(in_64(pq = q + i), in_64(ps = scale + i / (GROUP / 4)),
             in_64(py = y + i)) {
        LDG.E.CONSTANT V_w, [$pq.64]
        LDG.E.CONSTANT V_scale, [$ps.64]              // the scale, now in the block
        LOP3.LUT V_w, V_w, 0x80808080, RZ, 0x3c, !PT
        MOV V_magic, 0x4b000000
        PRMT Q_y.x, V_w, 0x7650, V_magic
        PRMT Q_y.y, V_w, 0x7651, V_magic
        PRMT Q_y.z, V_w, 0x7652, V_magic
        PRMT Q_y.w, V_w, 0x7653, V_magic
        FADD Q_y.x, Q_y.x, -8388736
        FADD Q_y.y, Q_y.y, -8388736
        FADD Q_y.z, Q_y.z, -8388736
        FADD Q_y.w, Q_y.w, -8388736
        FMUL Q_y.x, Q_y.x, V_scale
        FMUL Q_y.y, Q_y.y, V_scale
        FMUL Q_y.z, Q_y.z, V_scale
        FMUL Q_y.w, Q_y.w, V_scale
        STG.E.128 [$py.64], Q_y
    } else {
        y[i] = dequant4(q[i], scale[i / (GROUP / 4)]);
    }
}

// The first step builds the target for the L4 from the file as written
// (`project_build {id, target, gpu_type: "L4", nvcc_flags: [], files:
// ...}`): a new version of the same artifact, for sm_89. The plans belong
// to the artifact, so every build keeps them.
//
// dequant_i8_sass's dry run (captures/12_l4_bind.json) says desc_ur 4 and
// desc_materialized false, and its rows read the pair:
//
//     row 0   LDG.E.CONSTANT R0, desc[UR4][R4.64]
//     row 15  STG.E.128 desc[UR4][R6.64], R8
//
// The tool decoded the pair from the word of the scale's load, UR4 and UR5,
// which ptxas loads with `ULDC.64 UR4, c[0x0][0x118]` before the block.
// Both rows read it, the LDG written plain and the STG with desc[AUTO]
// (which also builds on sm_90a and newer). Q_y is a new quad, R8 to R11
// (pool_source "grown"), so the count goes from 10 registers to 14.
//
// dequant_i8_all's dry run (captures/13_l4_bind_all.json) says desc_ur 56
// and desc_materialized true, and it has a row 0 the source does not have,
// `ULDC.64 UR56, c[0x0][0x118]` with the note "desc materialize". No
// global-memory op is left outside the block, so there is no pair to find,
// and the block loads the default slot into a free even pair.
//
// The steps patch one kernel at a time here, with `function`. That keeps
// bias_act_sass's block out of each patch, and with it the questions its
// BRX and CALL raise about ptxas's own rows (section 2).
//
// dequant_i8_sass's patch (captures/14_l4_patch.json) encodes the pair into
// the words of its LDG and STG, and its bytes are verified and its schedule
// floor-checked. Its sched.hidden_desc_words is 2, the LDG and the STG.
// mode_diff says "unsupported", because exact mode has no measured laws on
// sm_89. The text never shows the pair
// (captures/15_l4_patched_sass.txt):
//
//     [0x70]  ULDC.64 UR4, c[0x0][0x118];
//     [0xc0]  LDG.E.CONSTANT R2, [R2.64];        the scale, in CUDA
//     [0x100] LDG.E.CONSTANT R0, [R4.64];        the block's row 0
//     [0x1f0] STG.E.128 [R6.64], R8;             its row 15
//
// dequant_i8_cuda is 31 instructions, among them I2F.S8 three times, I2F.S16
// once and FMUL four times (captures/16_l4_cuda_opcodes.txt, from
// sass_range {opcodes: true}). The runs, all with gpu_type "L4", hold
// dequant_i8_sass to it (captures/17_l4_cuda.json, 18_l4_same_as.json).
//
// dequant_i8_all's patch (captures/19_l4_patch_all.json) carries the
// descriptor load it added. The scheduler reads text, which never names the
// pair, so the tool pins that ULDC.64 at {S3 W- R- B-} and checks every gap
// from a write of the pair to a read of it. hidden_desc_min_gap is 3, the
// least of those gaps in cycles, which is the ULDC.64's own stall, and
// hidden_desc_words is 3, the block's two loads and its store. For
// dequant_i8_sass the least gap is 29 (captures/14_l4_patch.json), because
// ptxas loads its pair well before the block. Its run matches too
// (captures/20_l4_same_as_all.json). All 1M floats of each SASS kernel
// match the CUDA kernel's bit for bit, and all three run in about 8 us. The
// runs prove the rows execute, and the patches proved the descriptor field.
//
// The block trace (lesson 05-03) can trace this kernel. `trace {function:
// "dequant_i8_sass", scope: "block", gpu_type: "L4"}` builds a traced copy
// of the file and patches only the kernel it traces, so bias_act_sass's
// block plays no part. The early `if (i >= words) return;` makes ptxas open
// a divergent region whose lanes rejoin at the marker loop's first row.
// The replacement keeps that join on an entry NOP before the whole block,
// so the lanes run every row of the block after they rejoin. A join inside
// the loop, after its entry, still refuses because it could skip block rows.
// The lesson's trace step checks that captured block values match the CUDA
// reference. same_as separately checks the kernel's output.

// ============================================================================
// 4. What refuses on the L4, and why
// ============================================================================
//
// No descriptor refusal can be forced, because a wrong pair means a wrong
// address or cache policy, not a slow kernel.
//
// Exact mode, asked on the request. `inline_sass {function:
// "dequant_i8_sass", mode: "exact", dry_run: true}` refuses with
// REFUSED_SYNTAX and detail.code sched_mode: "exact mode has no measured
// laws on sm_89; use nvidia_mimicry or conservative"
// (captures/21_l4_refuse_exact.json). No edit is needed for this one.
//
// A descriptor loaded after the block. The next edit moves
// dequant_i8_all's store back to CUDA, after the block, and skips all-zero
// words, since y starts zeroed: the block gets out(v), and the store becomes
// `if (v.x != 0.0f || ...) y[i] = v;`. Its dry run refuses with
// REFUSED_BIND and detail.code descriptor_not_dominating, {ur: 4}
// (captures/22_l4_refuse_store_out.json): "... no single unguarded load of
// it dominates the block ... The fix: load something from global memory in
// CUDA before the block (ptxas then loads the descriptor before it), or
// move every global-memory op of the kernel into the block".
//
// The listing shows why (captures/23_l4_store_out_sass.txt, from
// `sass_textedit {..., dump_only: true, read_only: true}`, which reads a
// build that could not be patched). The marker loop is at 0xf0 to 0x180,
// and ptxas loads UR4 at 0x1a0, for the store. Where ptxas puts that load
// is its choice, and the dry run tells you. The first fix the error names,
// the scale loaded in CUDA (`in(s = scale[i / (GROUP / 4)])` and `MOV V_scale,
// $s`), gives desc_ur 4 (captures/24_l4_fixed.json), which is
// dequant_i8_sass's shape. dequant_i8_all as written is the second fix.
//
// A row that writes the pair. The last edit sends dequant_i8_sass's 2^23
// through UR4, as `UMOV UR4, 0x4b000000` then `MOV V_magic, UR4`. The dry run
// refuses with REFUSED_BIND and detail.code hidden_desc_ur, naming
// hidden_desc_units UR4 and UR5 and units UR4
// (captures/25_l4_refuse_ur.json): "UMOV names UR4, which the function's
// global-memory ops read as their hidden descriptor on sm_89 ... The fix:
// use a scratch class (UV*) or another free uniform register". The last
// step of this section posts the file back as written, still for sm_89.
//
// Section 22 of docs/INLINE_SASS.md lists the rest: descriptor_ambiguous
// (two pairs), descriptor_policy (another slot), hidden_desc_spacing, and
// more. LD, ST, ATOM and RED have no desc[UR] form here
// (hidden_desc_encoding), so write ATOMG. In the web UI, pick the L4 in the
// header and build, and the SASS pane shows the rows of
// captures/15_l4_patched_sass.txt. Edit a block as above and the status
// line shows the refusal.

// ============================================================================
// 5. One block, four arches
// ============================================================================
//
// Suppose a block works on one GPU. What changes when the same file is
// built for another? The block's text does not, but everything the tool
// derives from it does: the registers it binds (ptxas allocates them, per
// arch), the compiler's rows around the block, the control words the
// scheduler fills from that arch's tables, and the proof.
//
// The last step of a softmax divides each exp(x - max) by its row's sum.
// softmax_div_sass's block is the classic fast divide: MUFU.RCP (about
// 1/d), one Newton step in two FFMA, and one FMUL. It has both kinds of
// row. MUFU.RCP's result comes back after a variable time, so the
// scheduler gives it a scoreboard, while the FFMA and FMUL results come
// back after a fixed time, so their readers get a stall. softmax_div_cuda
// computes the same with the shared header's rcp_approx
// (rcp.approx.ftz.f32 is MUFU.RCP) and fmaf, so the two can match bit for
// bit.

// x / d as the block computes it: MUFU.RCP, one Newton step, one multiply.
__device__ __forceinline__ float fast_div(float x, float d) {
    float r = rcp_approx(d);                       // about 1/d (MUFU.RCP)
    r = fmaf(r, fmaf(-d, r, 1.0f), r);             // r + r * (1 - d * r)
    return x * r;
}

extern "C" __global__ void softmax_div_cuda(const float* __restrict__ e,    // [rows][cols] exp(x - max)
                                            const float* __restrict__ sum,  // [rows] the row sums of e
                                            float* __restrict__ p,          // [rows][cols] probabilities
                                            int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const int i = blockIdx.y * cols + c;               // one grid row per softmax row
    p[i] = fast_div(e[i], sum[blockIdx.y]);
}

extern "C" __global__ void softmax_div_sass(const float* __restrict__ e, const float* __restrict__ sum,
                                            float* __restrict__ p, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const int i = blockIdx.y * cols + c;
    const float d = sum[blockIdx.y];
    const float x = e[i];
    float y;
    __sass__(in(x), in(d), out(y)) {
        MUFU.RCP V_r, $d                                // r = about 1/d
        FFMA V_t, -$d, V_r, 1                           // t = 1 - d * r
        FFMA V_r, V_r, V_t, V_r                         // r = r + r * t: one Newton step
        FMUL $y, $x, V_r                                // y = x * r
    } else {
        y = fast_div(x, d);
    }
    p[i] = y;
}

// A target holds one arch at a time, so each arch's steps run while it is
// built for that arch. The target is still built for sm_89 from section 4,
// so this section starts there, builds for the H100 (sm_90a) and the B300
// (sm_103a), and then builds for the RTX PRO 6000 again, which the build
// memo answers with a "hit", the installed version. For each arch the
// steps patch softmax_div_sass (`inline_sass {function:
// "softmax_div_sass", spans: true, verify: "inline"}`), list it, and run
// both kernels on that arch's GPU with same_as (`run {..., gpu_type:
// "H100"}`). In the web UI, the header's GPU decides the arch a build
// targets.
//
// The four patches (captures/26_patch_sm89.json, 29_patch_sm90a.json,
// 33_patch_sm103a.json and 36_patch_sm120a.json, with the listings in 27,
// 30, 34 and 37) say this:
//
//     arch     regs V_t  MUFU.RCP R3, R2    FFMA     FFMA     FMUL   raised
//     sm_89    10   R6   {S2 W0 R- B0,5}    {S4 Y}   {S5 Y}   {S1}   -
//     sm_90a   12   R6   {S2 W0 R- B5}      {S4 Y}   {S4 Y}   {S1}   -
//     sm_103a  12   R0   {S2 W0 R- B0,5}    {S4 Y}   {S4 Y}   {S2 Y} -
//     sm_120a  12   R0   {S2 W0 R- B0,5}    {S4 Y}   {S4 Y}   {S3 Y} -
//
// regs is the register count before the patch, and the FFMA and FMUL spans
// are all W- R-, with no wait except the first FFMA's B0. On all four, d is
// R2, x is R4, y is R5 and V_r is R3, auto_released is {R2: 2, R4: 4},
// MUFU.RCP sets scoreboard 0 and the first FFMA waits for it, and the bytes
// are verified and the schedule floor-checked.
//
// Registers. Scratch V_t goes to a register that liveness proves free at
// the block. On sm_120a and sm_103a that is R0, because the row index lives
// in R7 there. On sm_89, R0 still holds the index, which the LEA after the
// block reads, and on sm_90a an SHF writes R0 just before the block for the
// LEA.HI.X after it, so V_t is R6 on both.
//
// The MUFU.RCP's waits follow the compiler's rows. On every arch it waits
// for B5, the loads' write barrier (d has arrived), and for B0, because it
// overwrites R3, half of the first load's address R2:R3, so that load must
// have read its operands. On sm_90a it also waits for B1
// (captures/31_deps_sm90a.txt, from `sass_deps {function:
// "softmax_div_sass", idx: 18}`):
//
//     waits sb0 <- [15] LDG.E.CONSTANT R2, ... (read barrier)
//     waits sb1 <- [16] LDG.E.CONSTANT R4, ... (read barrier)
//       also covers (in-order queue): [15] ...
//     waits sb5 <- [15] ..., [16] ... (write barrier)
//
// ptxas gave sm_90a's second load a read scoreboard of its own
// (`{S2 W5 R1 B-} LDG.E.CONSTANT R4`), while on sm_120a both loads use R0
// (captures/38_deps_sm120a.txt says "waits sb0 <- [15] ... (read barrier),
// [16] ... (read barrier)"), so one wait covers both. You wrote no wait,
// and the scheduler read them all off the program.
//
// Stalls are per-arch floors. The gap from the second FFMA to the FMUL is
// S5 on sm_89 and S4 on the newer three. After the FMUL, sm_120a and
// sm_103a have the same next row, `LDC.64 R2, c[0x0][0x390]`, and the same
// compiler rows all around (their listings differ in that one stall), and
// still the FMUL gets S3 on sm_120a and S2 on sm_103a, because the
// scheduler fills each arch from that arch's own tables.
//
// A compiler row raised. On sm_89, sched.raised is [{kernel:
// "softmax_div_sass", rows: [[14, 3, 7]]}]: row 14, `SHF.R.S32.HI R7, RZ,
// 0x1f, R0` just before the block, went from S3 to S7 (the listing shows
// {S7 Y ...} at 0xe0). nvidia_mimicry raises the row before a block when the
// block's first row needs more room after it, never lowers one, and lists
// each raise.
//
// The compiler's own text differs too. sm_89's loads print no descriptor
// (`LDG.E.CONSTANT R2, [R2.64]`, with `ULDC.64 UR4, c[0x0][0x118]` at 0x80),
// which is section 3's hidden descriptor. The parameters sit at
// c[0x0][0x160] on sm_89, c[0x0][0x210] on sm_90a and c[0x0][0x380] on
// sm_120a and sm_103a, and the Blackwell builds load uniforms with LDCU.
//
// The same answer on four GPUs (captures/28_same_sm89.json,
// 32_same_sm90a.json, 35_same_sm103a.json and 39_same_sm120a.json).
// same_as says identical on all four, so the block computes the same
// floats as CUDA's MUFU.RCP and fmaf on every arch, all 1M of them. The
// registers and control words changed, and the instructions did not. The
// last step patches every block of the file again on sm_120a, as the
// lesson was installed.
//
// A block's text must assemble on each arch, and these four rows do. The
// playground template's lines are Blackwell spellings, which is why that
// template asks for sm_100 or newer (lesson 05-06). An arch outside the
// fleet refuses by name (sm_86 has no schema).

// ============================================================================
// 6. Try it
// ============================================================================
//
// - Change bias_act_sass's switch to `switch (code & 3)` with four cases.
//   ptxas writes a branch tree with no BRX, and nothing about tables
//   applies.
// - Write the leaky relu as a block, the first statement of its case. The
//   case heads after it move while the BRX does not, which is the
//   table-rewrite path of section 1.
// - Build with fast math. The divide becomes a reciprocal and a multiply,
//   and the CALL, the subroutine and the re-bake are gone.
// - Write dequant_i8_sass's LDG with desc[AUTO]. On the L4 the dry run's
//   rows do not change.
// - In dequant_i8_sass, use `UMOV UV_magic, 0x4b000000` and `MOV V_magic,
//   UV_magic` in place of the MOV. The mapping names the uniform register
//   UV_magic got, and it is never UR4 or UR5.
// - Pin softmax_div_sass's second FFMA at S4, `{S4 Y W- R- B-} FFMA V_r, V_r,
//   V_t, V_r`. If S5 is sm_89's floor for that pair, nvidia_mimicry refuses
//   the sm_89 build and names the pair and the shortfall, and the other three
//   arches should take it unchanged.
// - Drop the Newton step (MUFU.RCP straight into the FMUL). The CUDA kernel
//   no longer says the same thing, and same_as says "differ" on every GPU.
// - Build a fifth time for the B200 (gpu_type "B200", sm_100a) and add its
//   row to the table.
