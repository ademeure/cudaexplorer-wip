// LESSON 06-04: Six ways to load a float, and the bandwidth each one gets on the L4.
// GPU: L4 (sm_89). Plans: ld32_one.toml, ld64_one.toml, ld128_one.toml,
// ld32_four.toml, ld128_two.toml, ld128_one_nc.toml.
//
// Six kernels read the same 365 MB and differ only in their load rows. DRAM
// answers hundreds of nanoseconds late, so by Little's law a stream gets
// bandwidth = bytes in flight / latency, and in SASS you choose the bytes in
// flight exactly. A sweep over warps per SM measures each choice against
// the L4's 300 GB/s.
//
// Sections:
//   1. One 4-byte load in flight: the sweep gives DRAM's latency.
//   2. Wider loads: 8 and 16 bytes a lane, and the read-only path.
//   3. More loads in flight: four small ones match one wide one.
//   4. Try it.
//
// Captures are in captures/; run the steps with the target 06-04_loads.

// Each warp reads its own contiguous chunk of x, so every load row is fully
// coalesced, and check() counts wrong sums for the plans' `wrong = [0]`.
struct Stream { const float* p; int passes; float want; };
__device__ __forceinline__ Stream stream_of(const float* x, int n, int width, int loads) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    const int chunk = n / (gridDim.x * blockDim.x / 32);       // this warp's floats
    // x is one value repeated (the plans fill 1.0), so a lane's sum is its count times x[0]. This
    // load also makes ptxas load the memory descriptor before the block, as its LDGs need (05-07).
    return {x + (long long)warp * chunk + lane * width, chunk / (32 * width * loads), (float)(chunk / 32) * __ldg(x)};
}
__device__ __forceinline__ void check(float sum, float want, unsigned* wrong) { if (sum != want) atomicAdd(wrong, 1u); }

// ============================================================================
// 1. One 4-byte load in flight
// ============================================================================
// ld32_one sends one LDG.E a pass (128 bytes a warp), and the FADD waits for
// it, so one warp keeps 128 bytes in flight. `in_64(p = s.p)` binds the
// 64-bit address to a register pair. Every global load on the L4 reads a
// hidden memory descriptor, which `desc[AUTO]` encodes into the word and
// nvdisasm never prints. ptxas loads it before the block because of the
// __ldg(x) in stream_of (lesson 05-07 shows the refusal without it).

extern "C" __global__ void ld32_one(const float* __restrict__ x, int n, unsigned* __restrict__ wrong) {
    const Stream s = stream_of(x, n, 1, 1);
    float sum;
    __sass__(in_64(p = s.p), in(passes = s.passes), out(sum)) {
        MOV V_acc, RZ                           // the sum
        MOV V_off, RZ                           // the byte offset in the warp's chunk
        MOV V_trips, $passes
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        IMAD.WIDE.U32 D_addr, V_off, 0x1, $p    // address = p + offset
        LDG.E V_load, desc[AUTO][D_addr.64]     // 4 bytes a lane, 128 a warp
        IADD3 V_off, V_off, 0x80, RZ
        FADD V_acc, V_acc, V_load               // waits for the load
        @VP_more BRA pass
        MOV $sum, V_acc
    } else {
        sum = 0.0f;
        for (int k = 0; k < s.passes; ++k) sum += s.p[32 * k];
    }
    check(sum, s.want, wrong);
}

// The patch proves all six blocks in the nvidia_mimicry preset
// (captures/01_patch.json). The dump (captures/02_ld32_one_sass.txt) loads
// the descriptor with `ULDC.64 UR4, c[0x0][0x118]`, and the loop reads:
//
//     {S1 W0 R- B-}    LDG.E R0, [R12.64];        sets scoreboard 0
//     {S1 W- R- B-}    IADD3 R5, R5, 0x80, RZ;
//     {S5 Y W- R- B0}  FADD R4, R4, R0;           waits for scoreboard 0
//
// `sweep {bench: true}` over the plans' 4 to 48 warps an SM
// (captures/03_sweep_ld32_one.json), with 365 MB / time_us as bandwidth:
//
//     warps per SM     4     8    16    24    48
//     ld32_one, GB/s  84   161   205   228   230
//
// At 4 warps, 58 SMs x 4 warps x 128 B = 30 KB in flight at 84 GB/s is
// about 350 ns, or 700 cycles, against 24 for shared memory (lesson 06-01).

// ============================================================================
// 2. Wider loads
// ============================================================================
// ld64_one and ld128_one load a float2 (LDG.E.64 into the pair D_load) or a
// float4 (LDG.E.128 into the quad Q_load) a pass, 256 or 512 bytes a warp.
// ld128_one_nc uses the read-only path, LDG.E.128.CONSTANT, which is what
// __ldg and ld.global.nc compile to.
// A few FADDs fold each wide result into the sum, so the loop is the same
// shape as ld32_one's and only the bytes per row change. If the wait is the
// same, Little's law says the bandwidth should follow the bytes in flight,
// whether they come from more warps or from wider rows.

extern "C" __global__ void ld64_one(const float* __restrict__ x, int n, unsigned* __restrict__ wrong) {
    const Stream s = stream_of(x, n, 2, 1);
    float sum;
    __sass__(in_64(p = s.p), in(passes = s.passes), out(sum)) {
        MOV V_acc, RZ
        MOV V_off, RZ
        MOV V_trips, $passes
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        IMAD.WIDE.U32 D_addr, V_off, 0x1, $p
        LDG.E.64 D_load, desc[AUTO][D_addr.64]  // 8 bytes a lane, 256 a warp
        IADD3 V_off, V_off, 0x100, RZ
        FADD D_load.x, D_load.x, D_load.y
        FADD V_acc, V_acc, D_load.x
        @VP_more BRA pass
        MOV $sum, V_acc
    } else {
        sum = 0.0f;
        for (int k = 0; k < s.passes; ++k) sum += s.p[64 * k] + s.p[64 * k + 1];
    }
    check(sum, s.want, wrong);
}

extern "C" __global__ void ld128_one(const float* __restrict__ x, int n, unsigned* __restrict__ wrong) {
    const Stream s = stream_of(x, n, 4, 1);
    float sum;
    __sass__(in_64(p = s.p), in(passes = s.passes), out(sum)) {
        MOV V_acc, RZ
        MOV V_off, RZ
        MOV V_trips, $passes
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        IMAD.WIDE.U32 D_addr, V_off, 0x1, $p
        LDG.E.128 Q_load, desc[AUTO][D_addr.64] // 16 bytes a lane, 512 a warp
        IADD3 V_off, V_off, 0x200, RZ
        FADD Q_load.x, Q_load.x, Q_load.y
        FADD Q_load.z, Q_load.z, Q_load.w
        FADD Q_load.x, Q_load.x, Q_load.z
        FADD V_acc, V_acc, Q_load.x
        @VP_more BRA pass
        MOV $sum, V_acc
    } else {
        sum = 0.0f;
        for (int k = 0; k < s.passes; ++k) for (int c = 0; c < 4; ++c) sum += s.p[128 * k + c];
    }
    check(sum, s.want, wrong);
}

extern "C" __global__ void ld128_one_nc(const float* __restrict__ x, int n, unsigned* __restrict__ wrong) {
    const Stream s = stream_of(x, n, 4, 1);
    float sum;
    __sass__(in_64(p = s.p), in(passes = s.passes), out(sum)) {
        MOV V_acc, RZ
        MOV V_off, RZ
        MOV V_trips, $passes
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        IMAD.WIDE.U32 D_addr, V_off, 0x1, $p
        LDG.E.128.CONSTANT Q_load, desc[AUTO][D_addr.64]
        IADD3 V_off, V_off, 0x200, RZ
        FADD Q_load.x, Q_load.x, Q_load.y
        FADD Q_load.z, Q_load.z, Q_load.w
        FADD Q_load.x, Q_load.x, Q_load.z
        FADD V_acc, V_acc, Q_load.x
        @VP_more BRA pass
        MOV $sum, V_acc
    } else {
        sum = 0.0f;
        for (int k = 0; k < s.passes; ++k) for (int c = 0; c < 4; ++c) sum += __ldg(s.p + 128 * k + c);
    }
    check(sum, s.want, wrong);
}

// The sweeps (captures/04_sweep_ld64_one.json to 06_sweep_ld128_one_nc.json):
//
//     warps per SM        4     8    16    24    48
//     ld32_one, GB/s     84   161   205   228   230
//     ld64_one          163   225   227   252   252
//     ld128_one         230   232   232   252   252
//     ld128_one_nc      230   232   232   252   252
//
// ld32_one at 8 warps and ld64_one at 4 both keep 59 KB in flight and get
// 161 and 163 GB/s, so the same bytes give the same bandwidth. Streaming
// 250 GB/s needs about 90 KB in flight, 1.6 KB an SM. That holds only under
// light load: ld32_one at 16 warps also holds 2 KB an SM but gets 205
// against ld128_one's 230, because queues on the way to DRAM stretch the
// latency to 515-580 ns. That is also why every curve flattens below the
// roof. The read-only path matches within 0.2%, because a stream never
// reads a byte twice.

// ============================================================================
// 3. More loads in flight
// ============================================================================
// Several loads can leave before the first wait. ld32_four sends 512 bytes
// a warp as four 4-byte loads, and ld128_two sends two 16-byte loads, 1 KB
// a warp. Offsets in the address (`+0x80`) let one pair serve a whole pass.
// In ld128_two's dump (captures/07_ld128_two_sass.txt) both loads leave
// before the first FADD, each on its own scoreboard:
//
//     {S4 W0 R- B-}  LDG.E.128 R12, [R20.64];
//     {S1 W1 R- B-}  LDG.E.128 R16, [R20.64+0x200];
//     {S1 W- R- B0}  FADD R12, R12, R13;      waits for the first load

extern "C" __global__ void ld32_four(const float* __restrict__ x, int n, unsigned* __restrict__ wrong) {
    const Stream s = stream_of(x, n, 1, 4);
    float sum;
    __sass__(in_64(p = s.p), in(passes = s.passes), out(sum)) {
        MOV V_acc, RZ
        MOV V_off, RZ
        MOV V_trips, $passes
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        IMAD.WIDE.U32 D_addr, V_off, 0x1, $p
        LDG.E V_load0, desc[AUTO][D_addr.64]    // four loads in flight
        LDG.E V_load1, desc[AUTO][D_addr.64+0x80]
        LDG.E V_load2, desc[AUTO][D_addr.64+0x100]
        LDG.E V_load3, desc[AUTO][D_addr.64+0x180]
        IADD3 V_off, V_off, 0x200, RZ
        FADD V_load0, V_load0, V_load1
        FADD V_load2, V_load2, V_load3
        FADD V_load0, V_load0, V_load2
        FADD V_acc, V_acc, V_load0
        @VP_more BRA pass
        MOV $sum, V_acc
    } else {
        sum = 0.0f;
        for (int k = 0; k < 4 * s.passes; ++k) sum += s.p[32 * k];
    }
    check(sum, s.want, wrong);
}

extern "C" __global__ void ld128_two(const float* __restrict__ x, int n, unsigned* __restrict__ wrong) {
    const Stream s = stream_of(x, n, 4, 2);
    float sum;
    __sass__(in_64(p = s.p), in(passes = s.passes), out(sum)) {
        MOV V_acc, RZ
        MOV V_off, RZ
        MOV V_trips, $passes
    pass:
        IADD3 V_trips, V_trips, -0x1, RZ
        ISETP.NE.AND VP_more, PT, V_trips, RZ, PT
        IMAD.WIDE.U32 D_addr, V_off, 0x1, $p
        LDG.E.128 Q_load0, desc[AUTO][D_addr.64]
        LDG.E.128 Q_load1, desc[AUTO][D_addr.64+0x200]
        IADD3 V_off, V_off, 0x400, RZ
        FADD Q_load0.x, Q_load0.x, Q_load0.y
        FADD Q_load0.z, Q_load0.z, Q_load0.w
        FADD Q_load1.x, Q_load1.x, Q_load1.y
        FADD Q_load1.z, Q_load1.z, Q_load1.w
        FADD Q_load0.x, Q_load0.x, Q_load0.z
        FADD Q_load1.x, Q_load1.x, Q_load1.z
        FADD Q_load0.x, Q_load0.x, Q_load1.x
        FADD V_acc, V_acc, Q_load0.x
        @VP_more BRA pass
        MOV $sum, V_acc
    } else {
        sum = 0.0f;
        for (int k = 0; k < 2 * s.passes; ++k) for (int c = 0; c < 4; ++c) sum += s.p[128 * k + c];
    }
    check(sum, s.want, wrong);
}

// The sweeps (captures/08_sweep_ld32_four.json, 09_sweep_ld128_two.json):
//
//     warps per SM        4     8    16    24    48
//     ld32_four, GB/s   230   232   232   252   252
//     ld128_two         248   246   245   263   263
//
// ld32_four matches ld128_one, so bytes in flight count, not instructions.
// ld128_two is best everywhere, 263 GB/s or 88% of the roof. The 8-11% step
// past 16 warps is not bytes in flight and is left open (Try it).
// `run {bench: true, sol: {bytes: 364904448}}` at the plan's 16 warps gives
// achieved_gbps about 244 and sol_pct (share of the 300 GB/s roof) about 81
// (captures/10_roof.json). Bytes in flight cost registers: ld128_two takes
// 24 a thread against ld32_one's 16 (captures/01_patch.json).

// ============================================================================
// 4. Try it
// ============================================================================
// - Send four 16-byte loads a pass: does the 4-warp point pass 248 GB/s?
// - Find the step at 24 warps: keep 16 warps and shrink n until a chunk is
//   256 KB, as at 24. Is it the chunk size, or the warps?
// - On the RTX PRO 6000 (sms = 188), with five times the bandwidth, how many
//   bytes in flight does ld32_one need?
// - Add a cache hint (.EF, .NA, .LU) to ld128_one's load: does a stream
//   change? (.LTC128B and .LTC256B do not build in an sm_89 block today,
//   because the assembler has no desc[UR] form.)
