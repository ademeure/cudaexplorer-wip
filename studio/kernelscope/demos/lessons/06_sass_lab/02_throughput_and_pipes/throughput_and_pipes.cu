// LESSON 06-02: Throughput and pipes: how many of each instruction the L4 starts a cycle.
// GPU: L4 (sm_89). Plans: throughput.toml, alu_only.toml, alu_moves.toml, fma_moves.toml.
//
// Latency (lesson 06-01) says how much work must be in flight, and
// throughput, how often a unit starts a new row, says how fast it drains.
// This lesson measures five units' rates, then the pipes the scheduler
// feeds, and why ptxas writes a copy as IMAD.MOV.U32 instead of MOV.
//
// Sections:
//   1. A throughput table: FFMA, MUFU.EX2, LDS, LDS.128 and DFMA rates.
//   2. Copies on the ALU pipe: a MOV costs what a LOP3 costs.
//   3. The same copies on the FMA pipe: IMAD.MOV.U32 runs beside the LOP3s.
//   4. Try it.
//
// Captures are in captures/; run the steps with the target 06-02_throughput_and_pipes.

#include "common/lessons.cuh"

// ============================================================================
// 1. A throughput table
// ============================================================================
// One block of 16 warps (four a scheduler) runs five __sass__ sections with
// a __syncthreads() between them. Each loops 64 times over sixteen rows that
// read only O_src and write rotating results (E_res0 to E_res7, four QV groups or
// four DV pairs), so no row waits for another and only the rate is left.
// Unlike CUDA, SASS keeps rows whose results nobody reads. atomicMax keeps
// the slowest warp's count, and count / 4096 (rows per scheduler) is one
// scheduler's interval between two rows of that unit. The LDS sections take
// s through in(s) and read s + 4 x thread, so no two lanes share a bank.

extern "C" __global__ void throughput(unsigned* __restrict__ cycles) {
    __shared__ uint4 word[512];                 // 16 bytes for each of the 512 threads
    const unsigned s = (unsigned)__cvta_generic_to_shared(word);   // its shared address
    word[threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    unsigned dt;
    // FFMA: fp32 multiply-add (the FMA pipe)
    __sass__(out(dt)) {
        MOV O_src, 0x3f800000                   // 1.0f
        MOV V_trips, 0x40                       // 64 passes
        CS2R D_t0, SR_CLOCKLO                   // t0
    ffma:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        FFMA E_res0, O_src, O_src, O_src        // sixteen rows a pass; each reads only
        FFMA E_res1, O_src, O_src, O_src        // O_src, so none waits for another
        FFMA E_res2, O_src, O_src, O_src
        FFMA E_res3, O_src, O_src, O_src
        FFMA E_res4, O_src, O_src, O_src
        FFMA E_res5, O_src, O_src, O_src
        FFMA E_res6, O_src, O_src, O_src
        FFMA E_res7, O_src, O_src, O_src
        FFMA E_res0, O_src, O_src, O_src
        FFMA E_res1, O_src, O_src, O_src
        FFMA E_res2, O_src, O_src, O_src
        FFMA E_res3, O_src, O_src, O_src
        FFMA E_res4, O_src, O_src, O_src
        FFMA E_res5, O_src, O_src, O_src
        FFMA E_res6, O_src, O_src, O_src
        FFMA E_res7, O_src, O_src, O_src
        @VP_more BRA ffma
        CS2R D_t1, SR_CLOCKLO                   // t1
        IADD3 $dt, D_t1.x, -D_t0.x, RZ
    } else { dt = 0u; }                         // a clock difference has no CUDA twin
    atomicMax(&cycles[0], dt);                 // the slowest warp's count
    __syncthreads();
    // MUFU.EX2: 2^x (the special-function unit)
    __sass__(out(dt)) {
        MOV O_src, 0x3f800000
        MOV V_trips, 0x40
        CS2R D_t0, SR_CLOCKLO
    ex2:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        MUFU.EX2 E_res0, O_src                  // eight results: two more than a warp has scoreboards
        MUFU.EX2 E_res1, O_src
        MUFU.EX2 E_res2, O_src
        MUFU.EX2 E_res3, O_src
        MUFU.EX2 E_res4, O_src
        MUFU.EX2 E_res5, O_src
        MUFU.EX2 E_res6, O_src
        MUFU.EX2 E_res7, O_src
        MUFU.EX2 E_res0, O_src
        MUFU.EX2 E_res1, O_src
        MUFU.EX2 E_res2, O_src
        MUFU.EX2 E_res3, O_src
        MUFU.EX2 E_res4, O_src
        MUFU.EX2 E_res5, O_src
        MUFU.EX2 E_res6, O_src
        MUFU.EX2 E_res7, O_src
        @VP_more BRA ex2
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dt, D_t1.x, -D_t0.x, RZ
    } else { dt = 0u; }
    atomicMax(&cycles[1], dt);
    __syncthreads();
    // LDS: one 4-byte word of shared memory a thread
    __sass__(in(s), out(dt)) {
        S2R O_src, SR_TID.X
        LEA O_src, O_src, $s, 0x2               // s + 4 * thread: no two lanes share a bank
        MOV V_trips, 0x40
        CS2R D_t0, SR_CLOCKLO
    lds:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        LDS E_res0, [O_src]
        LDS E_res1, [O_src]
        LDS E_res2, [O_src]
        LDS E_res3, [O_src]
        LDS E_res4, [O_src]
        LDS E_res5, [O_src]
        LDS E_res6, [O_src]
        LDS E_res7, [O_src]
        LDS E_res0, [O_src]
        LDS E_res1, [O_src]
        LDS E_res2, [O_src]
        LDS E_res3, [O_src]
        LDS E_res4, [O_src]
        LDS E_res5, [O_src]
        LDS E_res6, [O_src]
        LDS E_res7, [O_src]
        @VP_more BRA lds
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dt, D_t1.x, -D_t0.x, RZ
    } else { dt = 0u; }
    atomicMax(&cycles[2], dt);
    __syncthreads();
    // LDS.128: sixteen bytes a thread
    __sass__(in(s), out(dt)) {
        S2R O_src, SR_TID.X
        LEA O_src, O_src, $s, 0x4               // s + 16 * thread
        MOV V_trips, 0x40
        CS2R D_t0, SR_CLOCKLO
    lds128:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        LDS.128 Q_res0, [O_src]                 // QV: four registers, one 16-byte result
        LDS.128 Q_res1, [O_src]
        LDS.128 Q_res2, [O_src]
        LDS.128 Q_res3, [O_src]
        LDS.128 Q_res0, [O_src]
        LDS.128 Q_res1, [O_src]
        LDS.128 Q_res2, [O_src]
        LDS.128 Q_res3, [O_src]
        LDS.128 Q_res0, [O_src]
        LDS.128 Q_res1, [O_src]
        LDS.128 Q_res2, [O_src]
        LDS.128 Q_res3, [O_src]
        LDS.128 Q_res0, [O_src]
        LDS.128 Q_res1, [O_src]
        LDS.128 Q_res2, [O_src]
        LDS.128 Q_res3, [O_src]
        @VP_more BRA lds128
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dt, D_t1.x, -D_t0.x, RZ
    } else { dt = 0u; }
    atomicMax(&cycles[3], dt);
    __syncthreads();
    // DFMA: fp64 multiply-add
    __sass__(out(dt)) {
        MOV D_zero.x, RZ                        // 0.0, a pair (D_t0 and D_t1 hold the clock)
        MOV D_zero.y, RZ
        MOV V_trips, 0x40
        CS2R D_t0, SR_CLOCKLO
    dfma:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        DFMA D_res0, D_zero, D_zero, D_zero
        DFMA D_res1, D_zero, D_zero, D_zero
        DFMA D_res2, D_zero, D_zero, D_zero
        DFMA D_res3, D_zero, D_zero, D_zero
        DFMA D_res0, D_zero, D_zero, D_zero
        DFMA D_res1, D_zero, D_zero, D_zero
        DFMA D_res2, D_zero, D_zero, D_zero
        DFMA D_res3, D_zero, D_zero, D_zero
        DFMA D_res0, D_zero, D_zero, D_zero
        DFMA D_res1, D_zero, D_zero, D_zero
        DFMA D_res2, D_zero, D_zero, D_zero
        DFMA D_res3, D_zero, D_zero, D_zero
        DFMA D_res0, D_zero, D_zero, D_zero
        DFMA D_res1, D_zero, D_zero, D_zero
        DFMA D_res2, D_zero, D_zero, D_zero
        DFMA D_res3, D_zero, D_zero, D_zero
        @VP_more BRA dfma
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dt, D_t1.x, -D_t0.x, RZ
    } else { dt = 0u; }
    atomicMax(&cycles[4], dt);
    __syncthreads();
}

// The patch takes throughput from 9 registers to 30 (captures/01_patch.json).
// The dump (captures/02_rates_sass.txt) shows each unit's issue spacing:
//
//     {S1 W- R- B-}      FFMA R6, R3, R3, R3;   the next row the next cycle
//     {S8 W0 R- B0}      MUFU.EX2 R12, R5;      8 cycles, and a scoreboard
//     {S4 W1 R- B0,1}    LDS R12, [R5];
//     {S4 Y W0 R- B0,3}  DFMA R12, R4, R4, R4;
//
// Eight results in flight need eight scoreboards and a warp has six, so the
// seventh and eighth MUFUs reuse 0 and 1, and the other warps fill the gap.
// `run {detail: "full", readback: "all"}` reads the five counts
// (captures/03_rates_run.json). A lane is one thread's share of a row:
//
//                cycles   cycles a row      rows a cycle   lanes a cycle
//                         (one scheduler)   (the SM)       (the SM)
//     FFMA        5138      1.25              3.2            102
//     MUFU.EX2   32851      8.02              0.50            16
//     LDS        32931      8.04              0.50            16   64 B
//     LDS.128    65516     16.0               0.25             8  128 B
//     DFMA      262140     64.0               0.06             2
//
// FFMA is limited by the scheduler's one row a cycle (19 rows a pass with
// the loop's); without the loop rows it is 128 lanes a cycle, the L4's fp32
// peak of about 30 TFLOPS at 2.04 GHz on 58 SMs. MUFU gives one exp2 per
// eight FFMAs. The four schedulers share shared memory, so plain LDS is
// limited by how often a row starts (64 B a cycle) and LDS.128 by the 32
// banks of 4 bytes (128 B a cycle), which is why tiles move 64- and 128-bit
// rows. DFMA is 1/64 of FFMA: on the L4, fp64 is for correctness.
// Little's law (latency / interval) gives the rows each scheduler must keep
// in flight: FFMA 4 / 1 = 4, MUFU 17 / 8 = about 2, LDS 24 / 8 = 3, and DFMA
// 54 / 64, less than 1. So the fastest unit is the hardest to keep busy.

// ============================================================================
// 2. Copies on the ALU pipe
// ============================================================================
// The scheduler hands each row to a pipe. On the L4 the ALU pipe (LOP3,
// IADD3, ISETP, MOV) and the FMA pipe's heavy half (IMAD) each take 2 cycles
// a warp row and run side by side. A copy spelled MOV goes to the ALU, and
// spelled IMAD.MOV.U32 (0 x 0 + k) to the FMA pipe. The three kernels loop
// 1024 passes of x ^= k (LOP3 0x3c) and copies of k, so the XOR of the eight
// registers is 0 and the plans expect `wrong = [0]`. alu_only runs 16 LOP3s
// a pass, alu_moves 8 LOP3s and 8 MOVs, and fma_moves 8 LOP3s and 8
// IMAD.MOV.U32s. `sass_pipes {arch: "sm_89", ops: [...]}` names each form's
// pipe (captures/04_pipes.json): LOP3.LUT and MOV `alu`, FFMA `fma`, and
// IMAD.MOV.U32 `fmaheavy`. The ALU and FMA rows were measured with NCU, but
// IMAD.MOV.U32 is `inherited` from sm_103a and `assumed`; section 3 tests it.

extern "C" __global__ void alu_only(unsigned* __restrict__ cycles, unsigned* __restrict__ wrong) {
    unsigned r, dt;
    __sass__(out(r), out(dt)) {
        MOV V_k, 0x9e3779b9                     // a constant to mix in
        MOV V_x0, RZ
        MOV V_x1, RZ
        MOV V_x2, RZ
        MOV V_x3, RZ
        MOV V_x4, RZ
        MOV V_x5, RZ
        MOV V_x6, RZ
        MOV V_x7, RZ
        MOV V_trips, 0x400                      // 1024 passes
        CS2R D_t0, SR_CLOCKLO
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        LOP3.LUT V_x0, V_x0, V_k, RZ, 0x3c, !PT           // x ^= k: the ALU pipe
        LOP3.LUT V_x1, V_x1, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x2, V_x2, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x3, V_x3, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x4, V_x4, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x5, V_x5, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x6, V_x6, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x7, V_x7, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x0, V_x0, V_k, RZ, 0x3c, !PT           // x ^= k: the ALU pipe
        LOP3.LUT V_x1, V_x1, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x2, V_x2, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x3, V_x3, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x4, V_x4, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x5, V_x5, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x6, V_x6, V_k, RZ, 0x3c, !PT
        LOP3.LUT V_x7, V_x7, V_k, RZ, 0x3c, !PT
        @VP_more BRA pass
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dt, D_t1.x, -D_t0.x, RZ
        LOP3.LUT V_x0, V_x0, V_x1, V_x2, 0x96, !PT  // r = the XOR of all eight: 0
        LOP3.LUT V_x3, V_x3, V_x4, V_x5, 0x96, !PT
        LOP3.LUT $r, V_x0, V_x3, V_x6, 0x96, !PT
        LOP3.LUT $r, $r, V_x7, RZ, 0x3c, !PT
    } else {
        r = 0u;                                 // each x ^= k twice a pass; copies cancel in pairs
        dt = 0u;
    }
    cycles[blockIdx.x * blockDim.x + threadIdx.x] = dt;
    if (r != 0u) atomicAdd(wrong, 1u);
}

extern "C" __global__ void alu_moves(unsigned* __restrict__ cycles, unsigned* __restrict__ wrong) {
    unsigned r, dt;
    __sass__(out(r), out(dt)) {
        MOV V_k, 0x9e3779b9                     // a constant to mix in
        MOV V_x0, RZ
        MOV V_x1, RZ
        MOV V_x2, RZ
        MOV V_x3, RZ
        MOV V_x4, RZ
        MOV V_x5, RZ
        MOV V_x6, RZ
        MOV V_x7, RZ
        MOV V_trips, 0x400                      // 1024 passes
        CS2R D_t0, SR_CLOCKLO
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        LOP3.LUT V_x0, V_x0, V_k, RZ, 0x3c, !PT
        MOV V_x4, V_k                      // a copy: also the ALU pipe
        LOP3.LUT V_x1, V_x1, V_k, RZ, 0x3c, !PT
        MOV V_x5, V_k
        LOP3.LUT V_x2, V_x2, V_k, RZ, 0x3c, !PT
        MOV V_x6, V_k
        LOP3.LUT V_x3, V_x3, V_k, RZ, 0x3c, !PT
        MOV V_x7, V_k
        LOP3.LUT V_x0, V_x0, V_k, RZ, 0x3c, !PT
        MOV V_x4, V_k
        LOP3.LUT V_x1, V_x1, V_k, RZ, 0x3c, !PT
        MOV V_x5, V_k
        LOP3.LUT V_x2, V_x2, V_k, RZ, 0x3c, !PT
        MOV V_x6, V_k
        LOP3.LUT V_x3, V_x3, V_k, RZ, 0x3c, !PT
        MOV V_x7, V_k
        @VP_more BRA pass
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dt, D_t1.x, -D_t0.x, RZ
        LOP3.LUT V_x0, V_x0, V_x1, V_x2, 0x96, !PT  // r = the XOR of all eight: 0
        LOP3.LUT V_x3, V_x3, V_x4, V_x5, 0x96, !PT
        LOP3.LUT $r, V_x0, V_x3, V_x6, 0x96, !PT
        LOP3.LUT $r, $r, V_x7, RZ, 0x3c, !PT
    } else {
        r = 0u;                                 // each x ^= k twice a pass; copies cancel in pairs
        dt = 0u;
    }
    cycles[blockIdx.x * blockDim.x + threadIdx.x] = dt;
    if (r != 0u) atomicAdd(wrong, 1u);
}

// With one warp per scheduler (run, then h5_stats of out_cycles) alu_only
// reads 48127 cycles and alu_moves 48126, 47 a pass for both (captures/05
// to 09). The dump (captures/07_moves_sass.txt) gives every LOP3 and MOV
// S2, because two ALU rows must be 2 cycles apart. So a copy written as MOV
// costs exactly what the LOP3 it replaced cost. The sweep (sweep {bench:
// true}, 10_sweep_alu.json and 11_sweep_moves.json) agrees at every point:
//
//     warps per SM     1     2     4     8    16    32
//     alu_only        28    28    28    42    76   148
//     alu_moves       28    27    28    42    76   148
//
// The 27 is one tick of the L4's 1.024 us timer (lesson 04-02), no real
// difference.

// ============================================================================
// 3. The same copies on the FMA pipe
// ============================================================================
// fma_moves is alu_moves with each MOV spelled IMAD.MOV.U32: the same copy,
// sent to the FMA pipe, which nothing else in the loop uses. The dump
// (captures/12_fma_sass.txt) gives the loop's rows S1 where alu_moves had
// S2, because each row goes to the other, free pipe. The scheduler of
// record wrote these words from its pipe tables (lesson 05-05).
// The question is whether the pipe table's assumed row holds on this GPU,
// and the clock can answer it: if the copy really ran on the ALU, the pass
// would cost the same 47 cycles.

extern "C" __global__ void fma_moves(unsigned* __restrict__ cycles, unsigned* __restrict__ wrong) {
    unsigned r, dt;
    __sass__(out(r), out(dt)) {
        MOV V_k, 0x9e3779b9                     // a constant to mix in
        MOV V_x0, RZ
        MOV V_x1, RZ
        MOV V_x2, RZ
        MOV V_x3, RZ
        MOV V_x4, RZ
        MOV V_x5, RZ
        MOV V_x6, RZ
        MOV V_x7, RZ
        MOV V_trips, 0x400                      // 1024 passes
        CS2R D_t0, SR_CLOCKLO
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        LOP3.LUT V_x0, V_x0, V_k, RZ, 0x3c, !PT
        IMAD.MOV.U32 V_x4, RZ, RZ, V_k      // the same copy, as 0 * 0 + k: the FMA pipe
        LOP3.LUT V_x1, V_x1, V_k, RZ, 0x3c, !PT
        IMAD.MOV.U32 V_x5, RZ, RZ, V_k
        LOP3.LUT V_x2, V_x2, V_k, RZ, 0x3c, !PT
        IMAD.MOV.U32 V_x6, RZ, RZ, V_k
        LOP3.LUT V_x3, V_x3, V_k, RZ, 0x3c, !PT
        IMAD.MOV.U32 V_x7, RZ, RZ, V_k
        LOP3.LUT V_x0, V_x0, V_k, RZ, 0x3c, !PT
        IMAD.MOV.U32 V_x4, RZ, RZ, V_k
        LOP3.LUT V_x1, V_x1, V_k, RZ, 0x3c, !PT
        IMAD.MOV.U32 V_x5, RZ, RZ, V_k
        LOP3.LUT V_x2, V_x2, V_k, RZ, 0x3c, !PT
        IMAD.MOV.U32 V_x6, RZ, RZ, V_k
        LOP3.LUT V_x3, V_x3, V_k, RZ, 0x3c, !PT
        IMAD.MOV.U32 V_x7, RZ, RZ, V_k
        @VP_more BRA pass
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dt, D_t1.x, -D_t0.x, RZ
        LOP3.LUT V_x0, V_x0, V_x1, V_x2, 0x96, !PT  // r = the XOR of all eight: 0
        LOP3.LUT V_x3, V_x3, V_x4, V_x5, 0x96, !PT
        LOP3.LUT $r, V_x0, V_x3, V_x6, 0x96, !PT
        LOP3.LUT $r, $r, V_x7, RZ, 0x3c, !PT
    } else {
        r = 0u;                                 // each x ^= k twice a pass; copies cancel in pairs
        dt = 0u;
    }
    cycles[blockIdx.x * blockDim.x + threadIdx.x] = dt;
    if (r != 0u) atomicAdd(wrong, 1u);
}

// One warp per scheduler reads 35838 cycles, 35 a pass against 47
// (captures/13_fma_run.json, 14_fma_cycles.json): the sixteen rows take
// about 19 cycles instead of 31. So the copy really runs on the FMA pipe, as
// the assumed row said. The sweep (captures/15_sweep_fma.json):
//
//     warps per SM     1     2     4     8    16    32
//     alu_moves       28    27    28    42    76   148
//     fma_moves       22    22    22    31    53   101
//
// At 32 warps fma_moves takes two thirds of the time, because the ALU does
// half the work. That is ptxas's trade in integer code, but in a kernel
// whose FMA pipe is busy (all FFMA) a MOV is the better copy. On sm_120a the
// pipe table lists MOV as `alu-lite`, which may already run beside a LOP3.
// In the web UI the SASS pane's unit column names each row's pipe.

// ============================================================================
// 4. Try it
// ============================================================================
// - Add an IMAD section to throughput (`IMAD E_res0, O_src, O_src, O_src`): its
//   interval shows how it shares the FMA pipe with FFMA.
// - Add an LDS.64 section (`LEA O_src, O_src, $s, 0x3`, DV results): does it hit
//   the row rate or the banks?
// - Build for the RTX PRO 6000 (sms = 188 in the plans): alu_moves and
//   fma_moves should cost about the same.
// - Group fma_moves' rows four and four: the dump shows S2 inside each group
//   and the one-warp clock rises, while the 32-warp sweep barely moves.
