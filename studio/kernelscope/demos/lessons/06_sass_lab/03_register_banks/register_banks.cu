// LESSON 06-03: Register banks and .reuse: the same sixteen FFMAs at 3, 2 and 1 cycles each.
// GPU: RTX PRO 6000 (sm_120a). Plans: banks_one.toml, banks_two.toml, banks_reuse.toml.
//
// The register file has two banks, even registers and odd, each handing
// over one register a cycle, so an FFMA whose three sources share a bank
// takes three cycles. A `.reuse` flag keeps a source in the operand reuse
// cache for the next row. ptxas picks both in CUDA, but a block can choose
// with EV and OV scratch (even or odd) and .reuse, and CUDA Explorer's models
// predict each row's cost before the clock measures it.
//
// Sections:
//   1. Three reads from one bank: the models and the clock say 3 cycles.
//   2. Both banks: one odd source gives 2 cycles, the best numbering can do.
//   3. The reuse cache: 1 cycle, and more warps do not hide a conflict.
//   4. Try it.
//
// Captures are in captures/; run the steps with the target 06-03_register_banks.

#include "common/lessons.cuh"

// ============================================================================
// 1. Three reads from one bank
// ============================================================================
// Each kernel runs 1024 passes of sixteen FFMAs, acc = 1 x 1 + acc, between
// two clock reads, with lesson 06-01's harness and `wrong = [0]` check.
// Four accumulators keep each FFMA 4 rows (its latency) from the last write
// of its accumulator, so an FFMA waits only for its operands. In banks_one,
// b, c and the accumulators are all EV, so every FFMA reads three registers
// from bank 0.

extern "C" __global__ void banks_one(unsigned* __restrict__ cycles, unsigned* __restrict__ wrong) {
    float r;
    unsigned dt;
    __sass__(out(r), out(dt)) {
        MOV E_b, 0x3f800000                     // b = 1.0f: even
        MOV E_c, 0x3f800000                     // c = 1.0f: even
        MOV E_acc0, RZ                          // four accumulators: even
        MOV E_acc1, RZ
        MOV E_acc2, RZ
        MOV E_acc3, RZ
        MOV V_trips, 0x400                      // 1024 passes
        CS2R D_t0, SR_CLOCKLO
    pass:
        IADD3 V_trips, PT, PT, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        FFMA E_acc0, E_b, E_c, E_acc0           // acc = 1 * 1 + acc
        FFMA E_acc1, E_b, E_c, E_acc1
        FFMA E_acc2, E_b, E_c, E_acc2
        FFMA E_acc3, E_b, E_c, E_acc3
        FFMA E_acc0, E_b, E_c, E_acc0
        FFMA E_acc1, E_b, E_c, E_acc1
        FFMA E_acc2, E_b, E_c, E_acc2
        FFMA E_acc3, E_b, E_c, E_acc3
        FFMA E_acc0, E_b, E_c, E_acc0
        FFMA E_acc1, E_b, E_c, E_acc1
        FFMA E_acc2, E_b, E_c, E_acc2
        FFMA E_acc3, E_b, E_c, E_acc3
        FFMA E_acc0, E_b, E_c, E_acc0
        FFMA E_acc1, E_b, E_c, E_acc1
        FFMA E_acc2, E_b, E_c, E_acc2
        FFMA E_acc3, E_b, E_c, E_acc3
        @VP_more BRA pass
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dt, PT, PT, D_t1.x, -D_t0.x, RZ
        FADD E_acc0, E_acc0, E_acc1             // 4 x 4096 = 16384
        FADD E_acc2, E_acc2, E_acc3
        FADD $r, E_acc0, E_acc2
    } else {
        r = 16384.0f;
        dt = 0u;
    }
    cycles[blockIdx.x * blockDim.x + threadIdx.x] = dt;
    if (r != 16384.0f) atomicAdd(wrong, 1u);
}

// The patch (captures/01_patch.json) gives every FFMA a stall of 1, because
// stall counts know nothing about banks: the hardware adds those cycles.
// `sass_banks {format: "text", rows: [10, 28]}` counts each row's register
// reads per bank, even/odd, and the reuse hits (captures/02_one_banks.txt):
//
//     [12] 3/0 - - -  FFMA R6, R0, R2, R6
//     [13] 3/0 - - -  FFMA R10, R0, R2, R10
//
// Its conf and stall columns read "-" on this arch, because it leaves the
// cycles to the pipeline model. `sass_pipe` walks one warp through the same
// rows (captures/03_one_pipe.txt): the FFMAs settle 3 cycles apart, each
// blamed on `bank(N)` of the row two before, though each word says S1.
// The run with one warp per scheduler and h5_stats of out_cycles
// (04_one_run.json, 05_one_cycles.json) give all 24064 threads 63508 to
// 63551 cycles, about 62 a pass. Less about 14 for the counter and branch
// (the one overhead that fits all three kernels), the FFMAs take 48, 3 each.

// ============================================================================
// 2. Both banks
// ============================================================================
// banks_two is banks_one with c in an odd register (O_c), so each FFMA reads
// two registers from the even bank and one from the odd one. Three distinct
// sources in two banks always put two in one bank, so without reuse this is
// the best that register numbers can do.
// The kernel, plan and check are otherwise the same as banks_one's, so the
// clock difference between the two is the bank alone. The run is the same
// one-warp-per-scheduler launch, and h5_stats again reads every thread's
// count.

extern "C" __global__ void banks_two(unsigned* __restrict__ cycles, unsigned* __restrict__ wrong) {
    float r;
    unsigned dt;
    __sass__(out(r), out(dt)) {
        MOV E_b, 0x3f800000
        MOV O_c, 0x3f800000                     // c = 1.0f: odd
        MOV E_acc0, RZ
        MOV E_acc1, RZ
        MOV E_acc2, RZ
        MOV E_acc3, RZ
        MOV V_trips, 0x400
        CS2R D_t0, SR_CLOCKLO
    pass:
        IADD3 V_trips, PT, PT, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        FFMA E_acc0, E_b, O_c, E_acc0
        FFMA E_acc1, E_b, O_c, E_acc1
        FFMA E_acc2, E_b, O_c, E_acc2
        FFMA E_acc3, E_b, O_c, E_acc3
        FFMA E_acc0, E_b, O_c, E_acc0
        FFMA E_acc1, E_b, O_c, E_acc1
        FFMA E_acc2, E_b, O_c, E_acc2
        FFMA E_acc3, E_b, O_c, E_acc3
        FFMA E_acc0, E_b, O_c, E_acc0
        FFMA E_acc1, E_b, O_c, E_acc1
        FFMA E_acc2, E_b, O_c, E_acc2
        FFMA E_acc3, E_b, O_c, E_acc3
        FFMA E_acc0, E_b, O_c, E_acc0
        FFMA E_acc1, E_b, O_c, E_acc1
        FFMA E_acc2, E_b, O_c, E_acc2
        FFMA E_acc3, E_b, O_c, E_acc3
        @VP_more BRA pass
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dt, PT, PT, D_t1.x, -D_t0.x, RZ
        FADD E_acc0, E_acc0, E_acc1
        FADD E_acc2, E_acc2, E_acc3
        FADD $r, E_acc0, E_acc2
    } else {
        r = 16384.0f;
        dt = 0u;
    }
    cycles[blockIdx.x * blockDim.x + threadIdx.x] = dt;
    if (r != 16384.0f) atomicAdd(wrong, 1u);
}

// Every thread reads 48160 to 48200 cycles, about 47 a pass (captures/
// 06_two_run.json, 07_two_cycles.json). Less the same 14, the FFMAs take 33,
// 2 each, because the busier bank serves two reads instead of three.
// That is a third off the loop from one register number. A compiler that
// cannot see this cost, or CUDA that cannot ask for it, leaves it on the
// table, which is why the bank column of the SASS pane is worth a look in a
// hot loop.
// Section 3 removes the last conflict without changing a register.

// ============================================================================
// 3. The reuse cache
// ============================================================================
// The reuse cache has one entry per source slot (A, B and C of `FFMA d, a,
// b, c`). A `.reuse` flag says the next row reads the same register in the
// same slot, so the SM keeps it. banks_reuse is banks_one with b and c
// flagged, so only the accumulator comes from the bank. The last FFMA of a
// pass sets no flag, because the next row is an IADD3.

extern "C" __global__ void banks_reuse(unsigned* __restrict__ cycles, unsigned* __restrict__ wrong) {
    float r;
    unsigned dt;
    __sass__(out(r), out(dt)) {
        MOV E_b, 0x3f800000
        MOV E_c, 0x3f800000
        MOV E_acc0, RZ
        MOV E_acc1, RZ
        MOV E_acc2, RZ
        MOV E_acc3, RZ
        MOV V_trips, 0x400
        CS2R D_t0, SR_CLOCKLO
    pass:
        IADD3 V_trips, PT, PT, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        FFMA E_acc0, E_b.reuse, E_c.reuse, E_acc0
        FFMA E_acc1, E_b.reuse, E_c.reuse, E_acc1
        FFMA E_acc2, E_b.reuse, E_c.reuse, E_acc2
        FFMA E_acc3, E_b.reuse, E_c.reuse, E_acc3
        FFMA E_acc0, E_b.reuse, E_c.reuse, E_acc0
        FFMA E_acc1, E_b.reuse, E_c.reuse, E_acc1
        FFMA E_acc2, E_b.reuse, E_c.reuse, E_acc2
        FFMA E_acc3, E_b.reuse, E_c.reuse, E_acc3
        FFMA E_acc0, E_b.reuse, E_c.reuse, E_acc0
        FFMA E_acc1, E_b.reuse, E_c.reuse, E_acc1
        FFMA E_acc2, E_b.reuse, E_c.reuse, E_acc2
        FFMA E_acc3, E_b.reuse, E_c.reuse, E_acc3
        FFMA E_acc0, E_b.reuse, E_c.reuse, E_acc0
        FFMA E_acc1, E_b.reuse, E_c.reuse, E_acc1
        FFMA E_acc2, E_b.reuse, E_c.reuse, E_acc2
        FFMA E_acc3, E_b, E_c, E_acc3
        @VP_more BRA pass
        CS2R D_t1, SR_CLOCKLO
        IADD3 $dt, PT, PT, D_t1.x, -D_t0.x, RZ
        FADD E_acc0, E_acc0, E_acc1
        FADD E_acc2, E_acc2, E_acc3
        FADD $r, E_acc0, E_acc2
    } else {
        r = 16384.0f;
        dt = 0u;
    }
    cycles[blockIdx.x * blockDim.x + threadIdx.x] = dt;
    if (r != 16384.0f) atomicAdd(wrong, 1u);
}

// sass_banks (captures/08_reuse_banks.txt) shows the first FFMA at 3/0 and
// every later one at 1/0, with b and c from the cache:
//
//     [12] 3/0 - - -  FFMA R6, R0.reuse, R2.reuse, R6
//     [13] 1/0 R0.A,R2.B - -  FFMA R10, R0.reuse, R2.reuse, R10
//
// The clock agrees: 32812 to 32859 cycles, about 32 a pass, so the FFMAs
// take about 18, 1 each plus 2 for the first (09_reuse_run.json,
// 10_reuse_cycles.json). The sweep, in microseconds (sweep {bench: true},
// captures/11_sweep_one.json to 13_sweep_reuse.json):
//
//     warps per SM     1     2     4     8    16    32
//     banks_one       31    31    31    50    90   179
//     banks_two       23    23    23    37    66   127
//     banks_reuse     17    17    17    23    39    74
//
// More warps do not hide a bank conflict: unlike a latency wait, gathering
// operands occupies the read ports every warp of the scheduler shares, so at
// 32 warps banks_one still takes 2.4 times as long. That is why SASS GEMMs
// set .reuse on their inner loops of FFMAs that share operands.

// ============================================================================
// 4. Try it
// ============================================================================
// - Put .reuse on banks_reuse's first FFMA only: the second row hits and
//   the third reads the bank again, because a flag lasts one row.
// - Move .reuse to the accumulator slot (`E_acc0.reuse` as c): the next row
//   reads another accumulator there, so nothing hits.
// - In banks_two, make c even and the accumulators odd: b and c still share
//   a bank, so it still costs 2 cycles.
// - Build for the L4 (sms = 58 in the plans), where sass_banks times the
//   reads itself: do the model and the clock give the same 3, 2 and 1?
