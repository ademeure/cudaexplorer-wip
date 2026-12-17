// LESSON 06-01: Latency: what one instruction costs on the L4, and how many warps hide it.
// GPU: L4 (sm_89). Plans: latency_table.toml, ffma_chain.toml, ffma_spread.toml.
//
// Two CS2R clock reads in a __sass__ block time exactly the rows between
// them, which CUDA cannot do because the compiler folds and reorders work.
// The lesson measures each unit's latency, then asks how many warps or how
// many independent chains it takes to hide it.
//
// Sections:
//   1. A latency table: eight dependent copies of nine instructions, timed.
//   2. One dependent chain in a loop: 4 cycles an FFMA, and a warps sweep.
//   3. Eight independent chains: 1 cycle an FFMA, and Little's law.
//   4. Try it.
//
// Captures are in captures/; run the steps with the target 06-01_latency.

#include "common/lessons.cuh"

// ============================================================================
// 1. A latency table
// ============================================================================
// One warp runs ten sections. Each zeroes V_x, reads the clock into D_t0, runs
// eight dependent copies of one row on V_x, copies V_x once more so the last
// result is waited for, reads the clock into D_t1 and writes the difference
// to its out binder. The first section has no chain, so it times the harness.
// Every section reuses the scratch names V_x, V_one, V_sink, D_x, D_t0 and D_t1.
// For LDS, every shared word holds the array's own address s, passed in with
// in(s), so `LDS V_x, [V_x]` chases itself. The binder also keeps the array
// alive, because no CUDA code reads it.

extern "C" __global__ void latency_table(unsigned* __restrict__ cycles) {
    __shared__ unsigned word[32];
    const unsigned s = (unsigned)__cvta_generic_to_shared(word);   // the array's shared address
    word[threadIdx.x] = s;                      // every word holds that address, so
    __syncthreads();                            // LDS V_x, [V_x] chases itself in place
    unsigned harness, ffma, imad, iadd3, hfma2, ex2, rsq, shfl, lds, dfma;
    __sass__(in(s), out(harness), out(ffma), out(imad), out(iadd3), out(hfma2), out(ex2), out(rsq), out(shfl), out(lds), out(dfma)) {
        // nothing: the two clock reads and the read of the result
        MOV V_x, RZ
        CS2R D_t0, SR_CLOCKLO
        MOV V_sink, V_x
        CS2R D_t1, SR_CLOCKLO
        IADD3 $harness, D_t1.x, -D_t0.x, RZ
        // FFMA: fp32 multiply-add (the FMA pipe)
        MOV V_x, RZ
        MOV V_one, 0x3f800000
        CS2R D_t0, SR_CLOCKLO
        FFMA V_x, V_x, V_one, V_one
        FFMA V_x, V_x, V_one, V_one
        FFMA V_x, V_x, V_one, V_one
        FFMA V_x, V_x, V_one, V_one
        FFMA V_x, V_x, V_one, V_one
        FFMA V_x, V_x, V_one, V_one
        FFMA V_x, V_x, V_one, V_one
        FFMA V_x, V_x, V_one, V_one
        MOV V_sink, V_x
        CS2R D_t1, SR_CLOCKLO
        IADD3 $ffma, D_t1.x, -D_t0.x, RZ
        // IMAD: 32-bit integer multiply-add (the FMA pipe)
        MOV V_x, RZ
        MOV V_one, 0x1
        CS2R D_t0, SR_CLOCKLO
        IMAD V_x, V_x, V_one, V_one
        IMAD V_x, V_x, V_one, V_one
        IMAD V_x, V_x, V_one, V_one
        IMAD V_x, V_x, V_one, V_one
        IMAD V_x, V_x, V_one, V_one
        IMAD V_x, V_x, V_one, V_one
        IMAD V_x, V_x, V_one, V_one
        IMAD V_x, V_x, V_one, V_one
        MOV V_sink, V_x
        CS2R D_t1, SR_CLOCKLO
        IADD3 $imad, D_t1.x, -D_t0.x, RZ
        // IADD3: 32-bit integer add (the ALU)
        MOV V_x, RZ
        MOV V_one, 0x1
        CS2R D_t0, SR_CLOCKLO
        IADD3 V_x, V_x, V_one, RZ
        IADD3 V_x, V_x, V_one, RZ
        IADD3 V_x, V_x, V_one, RZ
        IADD3 V_x, V_x, V_one, RZ
        IADD3 V_x, V_x, V_one, RZ
        IADD3 V_x, V_x, V_one, RZ
        IADD3 V_x, V_x, V_one, RZ
        IADD3 V_x, V_x, V_one, RZ
        MOV V_sink, V_x
        CS2R D_t1, SR_CLOCKLO
        IADD3 $iadd3, D_t1.x, -D_t0.x, RZ
        // HFMA2: two fp16 multiply-adds in one register
        MOV V_x, RZ
        MOV V_one, 0x3c003c00
        CS2R D_t0, SR_CLOCKLO
        HFMA2 V_x, V_x, V_one, V_one
        HFMA2 V_x, V_x, V_one, V_one
        HFMA2 V_x, V_x, V_one, V_one
        HFMA2 V_x, V_x, V_one, V_one
        HFMA2 V_x, V_x, V_one, V_one
        HFMA2 V_x, V_x, V_one, V_one
        HFMA2 V_x, V_x, V_one, V_one
        HFMA2 V_x, V_x, V_one, V_one
        MOV V_sink, V_x
        CS2R D_t1, SR_CLOCKLO
        IADD3 $hfma2, D_t1.x, -D_t0.x, RZ
        // MUFU.EX2: 2^x (the special-function unit, XU)
        MOV V_x, RZ
        CS2R D_t0, SR_CLOCKLO
        MUFU.EX2 V_x, V_x
        MUFU.EX2 V_x, V_x
        MUFU.EX2 V_x, V_x
        MUFU.EX2 V_x, V_x
        MUFU.EX2 V_x, V_x
        MUFU.EX2 V_x, V_x
        MUFU.EX2 V_x, V_x
        MUFU.EX2 V_x, V_x
        MOV V_sink, V_x
        CS2R D_t1, SR_CLOCKLO
        IADD3 $ex2, D_t1.x, -D_t0.x, RZ
        // MUFU.RSQ: 1/sqrt(x) (XU)
        MOV V_x, RZ
        CS2R D_t0, SR_CLOCKLO
        MUFU.RSQ V_x, V_x
        MUFU.RSQ V_x, V_x
        MUFU.RSQ V_x, V_x
        MUFU.RSQ V_x, V_x
        MUFU.RSQ V_x, V_x
        MUFU.RSQ V_x, V_x
        MUFU.RSQ V_x, V_x
        MUFU.RSQ V_x, V_x
        MOV V_sink, V_x
        CS2R D_t1, SR_CLOCKLO
        IADD3 $rsq, D_t1.x, -D_t0.x, RZ
        // SHFL.BFLY: read a register of another lane
        MOV V_x, RZ
        CS2R D_t0, SR_CLOCKLO
        SHFL.BFLY PT, V_x, V_x, 0x1, 0x1f
        SHFL.BFLY PT, V_x, V_x, 0x1, 0x1f
        SHFL.BFLY PT, V_x, V_x, 0x1, 0x1f
        SHFL.BFLY PT, V_x, V_x, 0x1, 0x1f
        SHFL.BFLY PT, V_x, V_x, 0x1, 0x1f
        SHFL.BFLY PT, V_x, V_x, 0x1, 0x1f
        SHFL.BFLY PT, V_x, V_x, 0x1, 0x1f
        SHFL.BFLY PT, V_x, V_x, 0x1, 0x1f
        MOV V_sink, V_x
        CS2R D_t1, SR_CLOCKLO
        IADD3 $shfl, D_t1.x, -D_t0.x, RZ
        // LDS: a shared-memory load whose address is the last value
        MOV V_x, $s
        CS2R D_t0, SR_CLOCKLO
        LDS V_x, [V_x]
        LDS V_x, [V_x]
        LDS V_x, [V_x]
        LDS V_x, [V_x]
        LDS V_x, [V_x]
        LDS V_x, [V_x]
        LDS V_x, [V_x]
        LDS V_x, [V_x]
        MOV V_sink, V_x
        CS2R D_t1, SR_CLOCKLO
        IADD3 $lds, D_t1.x, -D_t0.x, RZ
        // DFMA: fp64 multiply-add
        MOV D_x.x, RZ
        MOV D_x.y, RZ
        CS2R D_t0, SR_CLOCKLO
        DFMA D_x, D_x, D_x, D_x
        DFMA D_x, D_x, D_x, D_x
        DFMA D_x, D_x, D_x, D_x
        DFMA D_x, D_x, D_x, D_x
        DFMA D_x, D_x, D_x, D_x
        DFMA D_x, D_x, D_x, D_x
        DFMA D_x, D_x, D_x, D_x
        DFMA D_x, D_x, D_x, D_x
        MOV V_sink, D_x.x
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dfma, D_t1.x, -D_t0.x, RZ
    } else {
        harness = 0u; ffma = 0u; imad = 0u; iadd3 = 0u; hfma2 = 0u; ex2 = 0u; rsq = 0u; shfl = 0u; lds = 0u; dfma = 0u;      // clock differences have no CUDA twin
    }
    if (threadIdx.x == 0) {
        cycles[0] = harness; cycles[1] = ffma; cycles[2] = imad; cycles[3] = iadd3; cycles[4] = hfma2;
        cycles[5] = ex2; cycles[6] = rsq; cycles[7] = shfl; cycles[8] = lds; cycles[9] = dfma;
    }
}

// The patch (captures/01_patch.json) grows latency_table from 26 registers
// to 34 for the scratch names.
// The dump (captures/02_table_sass.txt, sass_textedit {dump_only, ctrl:
// {spans: true}}) shows two kinds of rows:
// - FFMA, IMAD, IADD3 and HFMA2 read `{S4 Y W- R- B-}`: a fixed stall of 4
//   and no scoreboard. The hardware never checks that the result is ready,
//   so a shorter stall would read the old value (lesson 05-05).
// - MUFU, SHFL, LDS and DFMA take a variable time, so they set a scoreboard
//   (W2: "count me on scoreboard 2") and the next row waits on it (B1). A
//   warp has six, so the LDS chain cycles W1, W2, ... W5, W1. Its first row
//   is `MOV R2, RZ`, because ptxas put the array at shared address 0.
// `run {detail: "full", readback: "all"}` reads back the ten counts
// (captures/03_table_run.json). Each is the opening clock read's stall (in
// the dump), the chain, and 2 cycles for the MOV and the closing read, so
// per row = (count - opening - 2) / 8:
//
//              harness FFMA IMAD IADD3 HFMA2 EX2  RSQ  SHFL LDS  DFMA
//     count    5       39   39   37    44    150  149  213  199  439
//     opening  3       4    4    3     9     11   11   11   5    5
//     per row  -       4.1  4.1  4.0   4.1   17.1 17.0 25.0 24.0 54.0
//
// The fixed rows only confirm the scheduler's own stall, and since this
// table checks no result it cannot show that 4 is enough (section 2's plan
// does) or needed (lesson 05-05). The variable rows are the hardware's own:
// MUFU about 17 cycles, LDS 24, SHFL 25 and DFMA 54. So a SHFL.BFLY warp
// reduction costs about 5 x (25 + 4) = 145 cycles, an LDS round trip about
// six FFMAs, and a DFMA chain runs at a thirteenth of an FFMA chain's speed,
// so keep doubles out of inner loops on an L-series or GeForce-class GPU.

// ============================================================================
// 2. One dependent chain, timed in a loop
// ============================================================================
// Each of an SM's four schedulers issues one row a cycle, and an FFMA's
// result is ready 4 cycles later, so a dependent chain idles 3 cycles in 4.
// ffma_chain loops 1024 times over sixteen FFMAs (x = x * 1 + 1). A block
// loop is a label, a predicate and BRA, with the counter V_trips first so the
// FFMAs hide the branch's wait. The accumulator is an even register (EV),
// the 1.0 an odd one (OV) (lesson 06-03 says why). Every thread stores its
// clock difference, and the plan's `[expected] wrong = [0]` checks that
// every thread's answer is 16384.0.

extern "C" __global__ void ffma_chain(unsigned* __restrict__ cycles, unsigned* __restrict__ wrong) {
    float r;
    unsigned dt;
    __sass__(out(r), out(dt)) {
        MOV O_one, 0x3f800000                     // 1.0f
        MOV E_acc, RZ                             // the chain starts at 0.0f
        MOV V_trips, 0x400                        // 1024 loop passes
        CS2R D_t0, SR_CLOCKLO                     // t0: the SM's cycle counter
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ          // the counter goes first, so the
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT // body hides the branch's wait
        FFMA E_acc, E_acc, O_one, O_one           // x = x * 1 + 1, sixteen times
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        FFMA E_acc, E_acc, O_one, O_one
        @VP_more BRA pass
        CS2R D_t1, SR_CLOCKLO                     // t1
        IADD3 $dt, D_t1.x, -D_t0.x, RZ            // t1 - t0, low halves
        MOV $r, E_acc
    } else {
        r = 16384.0f;                           // 16 x 1024 additions of 1.0, exact in f32
        dt = 0u;                                // a clock difference has no CUDA twin
    }
    cycles[blockIdx.x * blockDim.x + threadIdx.x] = dt;
    if (r != 16384.0f) atomicAdd(wrong, 1u);    // the plan expects wrong = 0
}

// The dump (captures/04_chain_sass.txt) gives each FFMA S4, except S1 on
// the last. The one-warp-per-scheduler run passes (05_chain_run.json) and
// every one of the 7424 threads reads 77823 cycles (06_chain_cycles.json,
// h5_stats), 76 a pass. The control words add up to 72:
//
//     IADD3 4 + ISETP 1 + fifteen FFMAs x 4 + the last FFMA 1 + BRA 6 = 72
//
// and the taken branch costs the other 4. The plan's [sweep] runs 1 to 32
// warps an SM, one dispatch (sweep {bench: true}, 07_chain_sweep.json):
//
//     warps per SM       1     2     4     8    16    32
//     ffma_chain, us    42    42    42    42    46    82
//
// Flat to 8 warps, because other warps issue in the 3 idle cycles. At 16
// (four a scheduler) the 76 issue cycles are just full, and 32 doubles.

// ============================================================================
// 3. Eight independent chains
// ============================================================================
// ffma_spread does the same sixteen FFMAs a pass over eight interleaved
// accumulators, so no FFMA waits for the one before. A tree of FADDs adds
// them after the loop, and the answer, harness, plan and check are the same.
// The eight accumulators cost registers: the patch takes ffma_spread from
// 10 registers to 26, against 14 for ffma_chain (captures/01_patch.json).
// The dump (captures/08_spread_sass.txt) gives every loop FFMA S1, so the
// next one issues the very next cycle.

extern "C" __global__ void ffma_spread(unsigned* __restrict__ cycles, unsigned* __restrict__ wrong) {
    float r;
    unsigned dt;
    __sass__(out(r), out(dt)) {
        MOV O_one, 0x3f800000
        MOV E_acc0, RZ
        MOV E_acc1, RZ
        MOV E_acc2, RZ
        MOV E_acc3, RZ
        MOV E_acc4, RZ
        MOV E_acc5, RZ
        MOV E_acc6, RZ
        MOV E_acc7, RZ
        MOV V_trips, 0x400
        CS2R D_t0, SR_CLOCKLO
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        FFMA E_acc0, E_acc0, O_one, O_one       // eight chains, interleaved
        FFMA E_acc1, E_acc1, O_one, O_one
        FFMA E_acc2, E_acc2, O_one, O_one
        FFMA E_acc3, E_acc3, O_one, O_one
        FFMA E_acc4, E_acc4, O_one, O_one
        FFMA E_acc5, E_acc5, O_one, O_one
        FFMA E_acc6, E_acc6, O_one, O_one
        FFMA E_acc7, E_acc7, O_one, O_one
        FFMA E_acc0, E_acc0, O_one, O_one       // ... twice each a pass
        FFMA E_acc1, E_acc1, O_one, O_one
        FFMA E_acc2, E_acc2, O_one, O_one
        FFMA E_acc3, E_acc3, O_one, O_one
        FFMA E_acc4, E_acc4, O_one, O_one
        FFMA E_acc5, E_acc5, O_one, O_one
        FFMA E_acc6, E_acc6, O_one, O_one
        FFMA E_acc7, E_acc7, O_one, O_one
        @VP_more BRA pass
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dt, D_t1.x, -D_t0.x, RZ
        FADD E_acc0, E_acc0, E_acc1             // 8 x 2048 = 16384
        FADD E_acc2, E_acc2, E_acc3
        FADD E_acc4, E_acc4, E_acc5
        FADD E_acc6, E_acc6, E_acc7
        FADD E_acc0, E_acc0, E_acc2
        FADD E_acc4, E_acc4, E_acc6
        FADD $r, E_acc0, E_acc4
    } else {
        r = 16384.0f;
        dt = 0u;
    }
    cycles[blockIdx.x * blockDim.x + threadIdx.x] = dt;
    if (r != 16384.0f) atomicAdd(wrong, 1u);
}

// With one warp per scheduler every thread reads 31743 cycles, 31 a pass
// (09_spread_run.json, 10_spread_cycles.json): 27 from the stalls and 4
// for the taken branch, so 1 cycle an FFMA instead of 4. The sweep
// (11_spread_sweep.json):
//
//     warps per SM       1     2     4     8    16    32
//     ffma_chain, us    42    42    42    42    46    82
//     ffma_spread, us   19    19    19    27    45    85
//
// One warp fills its scheduler, so it is flat only to 4, and at 32 both hit
// one row a cycle per scheduler. Little's law explains both: work in flight
// must equal latency times issue rate, so 4 independent FFMAs per scheduler.
// ffma_chain gets them from 4 warps (occupancy) and ffma_spread from one
// warp's eight chains (ILP). SR_CLOCKLO counts this SM's cycles, so counts
// ignore clock changes and only one warp's own difference means anything.

// ============================================================================
// 4. Try it
// ============================================================================
// - Make latency_table's IADD3 chain independent (`IADD3 V_x, V_one, V_one, RZ`):
//   the stall and the clock drop to the ALU's issue interval.
// - Move ffma_chain's counter just before the BRA: the dump shows a long
//   stall for the predicate, and every pass pays it.
// - Change ffma_spread's EV accumulators to plain V: some land on odd
//   registers, two operands share a bank, and the pass grows (lesson 06-03).
// - Pin `{S3} FFMA ...` in ffma_chain in exact mode: the answer falls short
//   of 16384.0 and the plan's wrong counter counts every thread.
