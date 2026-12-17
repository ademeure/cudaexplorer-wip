// LESSON 06-05: The L4's tensor cores: one HMMA's latency, and four formats' rates.
// GPU: L4 (sm_89). Plans: hmma_chain.toml, tensor_rates.toml.
//
// CUDA reaches the tensor core only through WMMA, CUTLASS or a library, but
// a __sass__ block writes the HMMA rows itself. So you can ask it lessons
// 06-01 and 06-02's two questions: how long until a result can be used, and
// how many rows it starts a cycle.
//
// Sections:
//   1. One HMMA chain: 24 cycles a dependent HMMA, and a scheduler NOP.
//   2. Four formats' rates: fp16, fp8 and int8 against the datasheet.
//   3. Try it.
//
// Captures are in captures/; run the steps with the target 06-05_tensor_cores.

#include "common/lessons.cuh"

// ============================================================================
// 1. One HMMA chain
// ============================================================================
// `HMMA.16816.F32 D, A, B, C` is one warp's D = A x B + C, with A a 16x16
// fp16 tile, B 16x8 fp16, and C and D 16x8 fp32. Each lane holds a piece of
// each tile in a register group: Q_a (four registers) for A, the pair D_b
// for B and Q_c for C. A CS2R from SRZ zeroes a whole pair in one row.
// With A and B all 1.0, each HMMA adds 16 to every element of C, so 8 HMMAs
// a pass for 1024 passes give 131072, exact in fp32. Each HMMA reads the
// last one's C, timed by lesson 06-01's harness with `wrong = [0]` checked.

extern "C" __global__ void hmma_chain(unsigned* __restrict__ cycles, unsigned* __restrict__ wrong) {
    float r;
    unsigned dt;
    __sass__(out(r), out(dt)) {
        MOV Q_a.x, 0x3c003c00                   // A: a 16x16 tile of fp16 1.0,
        MOV Q_a.y, 0x3c003c00                   // four registers a lane
        MOV Q_a.z, 0x3c003c00
        MOV Q_a.w, 0x3c003c00
        MOV D_b.x, 0x3c003c00                   // B: a 16x8 tile of 1.0, two a lane
        MOV D_b.y, 0x3c003c00
        CS2R Q_c.d0, SRZ                        // C: a 16x8 tile of fp32 0.0, four a
        CS2R Q_c.d1, SRZ                        // lane (a CS2R zeroes a pair)
        MOV V_trips, 0x400                      // 1024 passes
        CS2R D_t0, SR_CLOCKLO                   // t0
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        HMMA.16816.F32 Q_c, Q_a, D_b, Q_c       // C += A x B: each adds 16 to every
        HMMA.16816.F32 Q_c, Q_a, D_b, Q_c       // element, and reads the last one's C
        HMMA.16816.F32 Q_c, Q_a, D_b, Q_c
        HMMA.16816.F32 Q_c, Q_a, D_b, Q_c
        HMMA.16816.F32 Q_c, Q_a, D_b, Q_c
        HMMA.16816.F32 Q_c, Q_a, D_b, Q_c
        HMMA.16816.F32 Q_c, Q_a, D_b, Q_c
        HMMA.16816.F32 Q_c, Q_a, D_b, Q_c
        @VP_more BRA pass
        CS2R D_t1, SR_CLOCKLO                   // t1
        IADD3 $dt, D_t1.x, -D_t0.x, RZ
        MOV $r, Q_c.x
    } else {
        r = 131072.0f;                          // 16 x 8 x 1024, exact in f32
        dt = 0u;
    }
    cycles[blockIdx.x * blockDim.x + threadIdx.x] = dt;
    if (r != 131072.0f) atomicAdd(wrong, 1u);   // the plan expects wrong = 0
}

// The patch proves both blocks (captures/01_patch.json). The dump
// (captures/02_chain_sass.txt) has a row you did not write after each HMMA:
//
//     {S9 W- R- B-}    HMMA.16816.F32 R16, R12, R2, R16;
//     {S15 Y W- R- B-} NOP;
//
// HMMA on sm_89 is fixed latency, so the stall is the whole wait. The
// scheduler wants 24 cycles between HMMAs that share C, but a stall field
// holds at most 15, so it splits the wait over S9 and a NOP's S15. The
// stalls add up to 192 a pass. Nothing checks a fixed wait at run time, so
// the plan's check is the proof that 24 is enough: the run passes on all
// 7424 threads (captures/03_chain_run.json). h5_stats gives every warp
// 196611 cycles, 192 a pass, exactly the stalls (04_chain_cycles.json).
// The sweep (sweep {bench: true}, captures/05_chain_sweep.json):
//
//     warps per SM        1     2     4     8    16
//     hmma_chain, us    100   100   100   132   261
//
// A scheduler's tensor core starts an HMMA every 16 cycles (section 2), so
// two warps a scheduler need 2 x 8 x 16 = 256 cycles a pass, 1.33 times the
// chain's 192, and the sweep reads 1.32. A GEMM keeps the tensor core busy
// with several independent C tiles a warp, not more warps on one chain.

// ============================================================================
// 2. Four formats' rates
// ============================================================================
// tensor_rates runs four warps (one a scheduler) through four loops of 64
// passes, eight rows a pass over four accumulators, so no row waits:
//
//     loop  row                          tile      operations a row
//     h32   HMMA.16816.F32 (fp16 in)     16x8x16   2 x 16 x 8 x 16 = 4096
//     h16   HMMA.16816.F16 (fp16 C)      16x8x16   4096
//     e4m3  QMMA.16832.F32.E4M3.E4M3     16x8x32   8192
//     s8    IMMA.16832.S8.S8             16x8x32   8192
//
// A multiply-add counts two operations, as datasheets count. h16's fp16
// accumulator is a pair, so its four are Q_acc0, Q_acc0.z, Q_acc1 and Q_acc1.z.
// The fp8 and int8 rows mark the A and B layouts with .ROW and .COL. The inputs
// are zeros, because a tensor core's rate does not depend on the values.

extern "C" __global__ void tensor_rates(unsigned* __restrict__ cycles) {
    unsigned f16_f32, f16_f16, e4m3_f32, s8_s32;
    __sass__(out(f16_f32), out(f16_f16), out(e4m3_f32), out(s8_s32)) {
        CS2R Q_a.d0, SRZ                        // A
        CS2R Q_a.d1, SRZ
        CS2R D_b, SRZ                           // B
        CS2R Q_acc0.d0, SRZ                     // four accumulators
        CS2R Q_acc0.d1, SRZ
        CS2R Q_acc1.d0, SRZ
        CS2R Q_acc1.d1, SRZ
        CS2R Q_acc2.d0, SRZ
        CS2R Q_acc2.d1, SRZ
        CS2R Q_acc3.d0, SRZ
        CS2R Q_acc3.d1, SRZ
        // fp16 x fp16 + fp32, 16x8x16: HMMA.16816.F32
        MOV V_trips, 0x40                       // 64 passes each
        CS2R D_t0, SR_CLOCKLO
    h32:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        HMMA.16816.F32 Q_acc0, Q_a, D_b, Q_acc0
        HMMA.16816.F32 Q_acc1, Q_a, D_b, Q_acc1
        HMMA.16816.F32 Q_acc2, Q_a, D_b, Q_acc2
        HMMA.16816.F32 Q_acc3, Q_a, D_b, Q_acc3
        HMMA.16816.F32 Q_acc0, Q_a, D_b, Q_acc0
        HMMA.16816.F32 Q_acc1, Q_a, D_b, Q_acc1
        HMMA.16816.F32 Q_acc2, Q_a, D_b, Q_acc2
        HMMA.16816.F32 Q_acc3, Q_a, D_b, Q_acc3
        @VP_more BRA h32
        CS2R D_t1, SR_CLOCKLO
        IADD3 $f16_f32, D_t1.x, -D_t0.x, RZ
        // fp16 x fp16 + fp16, 16x8x16: HMMA.16816.F16 (C is a pair)
        MOV V_trips, 0x40
        CS2R D_t0, SR_CLOCKLO
    h16:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        HMMA.16816.F16 Q_acc0.d0, Q_a, D_b, Q_acc0.d0
        HMMA.16816.F16 Q_acc0.d1, Q_a, D_b, Q_acc0.d1
        HMMA.16816.F16 Q_acc1.d0, Q_a, D_b, Q_acc1.d0
        HMMA.16816.F16 Q_acc1.d1, Q_a, D_b, Q_acc1.d1
        HMMA.16816.F16 Q_acc0.d0, Q_a, D_b, Q_acc0.d0
        HMMA.16816.F16 Q_acc0.d1, Q_a, D_b, Q_acc0.d1
        HMMA.16816.F16 Q_acc1.d0, Q_a, D_b, Q_acc1.d0
        HMMA.16816.F16 Q_acc1.d1, Q_a, D_b, Q_acc1.d1
        @VP_more BRA h16
        CS2R D_t1, SR_CLOCKLO
        IADD3 $f16_f16, D_t1.x, -D_t0.x, RZ
        // fp8 x fp8 + fp32, 16x8x32: twice the K
        MOV V_trips, 0x40
        CS2R D_t0, SR_CLOCKLO
    e4m3:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        QMMA.16832.F32.E4M3.E4M3 Q_acc0, Q_a.ROW, D_b.COL, Q_acc0
        QMMA.16832.F32.E4M3.E4M3 Q_acc1, Q_a.ROW, D_b.COL, Q_acc1
        QMMA.16832.F32.E4M3.E4M3 Q_acc2, Q_a.ROW, D_b.COL, Q_acc2
        QMMA.16832.F32.E4M3.E4M3 Q_acc3, Q_a.ROW, D_b.COL, Q_acc3
        QMMA.16832.F32.E4M3.E4M3 Q_acc0, Q_a.ROW, D_b.COL, Q_acc0
        QMMA.16832.F32.E4M3.E4M3 Q_acc1, Q_a.ROW, D_b.COL, Q_acc1
        QMMA.16832.F32.E4M3.E4M3 Q_acc2, Q_a.ROW, D_b.COL, Q_acc2
        QMMA.16832.F32.E4M3.E4M3 Q_acc3, Q_a.ROW, D_b.COL, Q_acc3
        @VP_more BRA e4m3
        CS2R D_t1, SR_CLOCKLO
        IADD3 $e4m3_f32, D_t1.x, -D_t0.x, RZ
        // int8 x int8 + int32, 16x8x32
        MOV V_trips, 0x40
        CS2R D_t0, SR_CLOCKLO
    s8:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        IMMA.16832.S8.S8 Q_acc0, Q_a.ROW, D_b.COL, Q_acc0
        IMMA.16832.S8.S8 Q_acc1, Q_a.ROW, D_b.COL, Q_acc1
        IMMA.16832.S8.S8 Q_acc2, Q_a.ROW, D_b.COL, Q_acc2
        IMMA.16832.S8.S8 Q_acc3, Q_a.ROW, D_b.COL, Q_acc3
        IMMA.16832.S8.S8 Q_acc0, Q_a.ROW, D_b.COL, Q_acc0
        IMMA.16832.S8.S8 Q_acc1, Q_a.ROW, D_b.COL, Q_acc1
        IMMA.16832.S8.S8 Q_acc2, Q_a.ROW, D_b.COL, Q_acc2
        IMMA.16832.S8.S8 Q_acc3, Q_a.ROW, D_b.COL, Q_acc3
        @VP_more BRA s8
        CS2R D_t1, SR_CLOCKLO
        IADD3 $s8_s32, D_t1.x, -D_t0.x, RZ
    } else {
        f16_f32 = 0u; f16_f16 = 0u; e4m3_f32 = 0u; s8_s32 = 0u;    // no CUDA twin
    }
    atomicMax(&cycles[0], f16_f32);             // the slowest warp's counts
    atomicMax(&cycles[1], f16_f16);
    atomicMax(&cycles[2], e4m3_f32);
    atomicMax(&cycles[3], s8_s32);
}

// The dump (captures/06_rates_sass.txt) spaces the HMMAs S8 and the QMMAs
// S11 with no scoreboards, but each IMMA sets a scoreboard (`{S8 W0 R-
// B0,4}`): on sm_89 IMMA is variable latency. A stall is only a floor,
// though, and the clock says how long a busy tensor core holds the warp.
// The datasheet's 121 TFLOPS fp16 and 242.5 fp8 and int8, over 58 SMs at
// 2.04 GHz, are 1024 and 2048 operations a cycle an SM, or one row every
// 16 cycles a scheduler: 512 rows x 16 = 8192 cycles a loop, against 4352
// if the stalls alone set the pace. `run {detail: "full", readback: "all"}`
// (captures/07_rates_run.json):
//
//     loop    cycles   cycles a row   operations a cycle an SM
//     h32       8191      16.0          1024
//     h16       8191      16.0          1024
//     e4m3      8515      16.6          about 1970
//     s8        8318      16.2          about 2020
//
// The tensor core sets the pace at the datasheet's fp16 peak, and unlike
// GeForce cards the L4 runs an fp32 accumulator at full rate. fp8 and int8
// come within 4% and 2% of 2048. With a 24-cycle latency and one HMMA every
// 16 cycles, Little's law asks for two independent HMMAs a scheduler.

// ============================================================================
// 3. Try it
// ============================================================================
// - Alternate hmma_chain's C between Q_c and a new Q_c2: the NOPs vanish, and
//   the pass drops from 192 cycles to about 130, not half, because the
//   tensor core still starts one HMMA every 16 cycles.
// - Shorten the chain's wait with raw words in sched(exact) (lesson 05-05):
//   below 24 cycles the sum goes wrong and the `wrong` counter says so.
// - Run tensor_rates with block = 256: if the counts double, one warp per
//   scheduler already saturated the tensor core.
// - Add an HMMA.16816.F32.BF16 loop (n = 5 in the plan): the datasheet gives
//   bf16 the fp16 rate. Does the clock agree?
