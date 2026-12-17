// LESSON 04-02: What a capture costs, which mode to pick, and did the change help.
// GPU: L4 (sm_89). Plans: gemv_rows.toml, mc_pi.toml, row_sumsq.toml.
//
// The choices around a capture: what the CPU can forecast before any GPU
// run, a cheap capture of when warps start and end, which warps record and
// on which clock, a capture of every loop trip, and two captures of an
// edited kernel compared point by point. Cycles are quoted as "about".
//
// Sections:
//   1. Before any build: ktime {check: true} and plan_only
//   2. Entry and exit only: capture_mode "lifetime"
//   3. Which warps record, and on which clock
//   4. Every firing: capture_mode "probe"
//   5. Before and after: an edit, two captures and ktime_diff
//   6. Try it

#include "common/lessons.cuh"

// ============================================================================
// 1. Before any build: ktime {check: true} and plan_only
// ============================================================================
// A capture is several builds and launches. The CPU answers first whether it
// will build, how many instrumented builds ("shards") it needs and whether
// its record fits the read-back budget.
// gemv_rows is an MoE router's matrix-vector product: 64 rows of 4096
// weights, one warp per row, one 16-byte load (LDG.E.128) of the row and one
// of x per lane per trip.
// The plan launches 8 blocks of 8 warps, so 8 of the L4's 58 SMs work, and
// `#pragma unroll 1` keeps one pair of loads in flight per warp. That is too
// few bytes in flight to keep DRAM busy (Little's law, lesson 06-04).

#define HIDDEN 4096   // the model's hidden size: x has HIDDEN floats, and so does each row of W

extern "C" __global__ void gemv_rows(const float* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    const float4* w = reinterpret_cast<const float4*>(W + (size_t)row * HIDDEN);
    const float4* v = reinterpret_cast<const float4*>(x);
    float s = 0.f;
#pragma unroll 1
    for (int j = lane; j < HIDDEN / 4; j += 32) {             // 32 trips, 16 bytes a lane each
        const float4 p = w[j], q = v[j];
        s += p.x * q.x + p.y * q.y + p.z * q.z + p.w * q.w;
    }
    s = warp_sum(s);                                           // every lane holds the sum
    y[row] = s;                                                // every lane stores the same value
}

// `ktime {check: true, function: "gemv_rows"}`, a check on the CPU alone,
// finds no blocker (captures/01_gemv_check.json). Its facts: 18 registers, 13 points, a
// median of 5 free R registers at the wait rows, 144448 of 8 MiB read back,
// 1 measurement shard and 1 duration shard. With `readback_bytes: 4096` it
// names two blockers at once, each with its fix, before any build; a real
// capture would meet the second only after every build
// (captures/02_gemv_check_budget.json).
// `ktime {plan_only: true}` (alias dry_run) returns the exact plan and builds
// nothing (captures/03_gemv_plan_only.json): status "planned", registers 18
// to 40 under register_mode "same-occupancy", one loop kept "last" and a
// disposition for every point. A check takes every ktime key. "No
// blocker" counts free registers; the capture decides what gets measured.

// ============================================================================
// 2. Entry and exit only: capture_mode "lifetime"
// ============================================================================
// "When does each warp start and end?" needs no wait points. A lifetime
// capture reads the clock and the global timer at the first row and before
// the exit, and writes one 16-byte record per warp, with no overhead control.
// mc_pi estimates pi by Monte Carlo, the same work in every warp. One
// 1024-thread block fills an L4 SM (48 warps at most), the L4 has 58 SMs and
// the plan launches 59 blocks, so the 59th runs alone: a tail of one block.

extern "C" __global__ void __launch_bounds__(1024)
mc_pi(unsigned* __restrict__ hits, int samples, unsigned seed) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned s = seed ^ (tid * 0x9E3779B9u) ^ 0x2545F491u;   // xorshift32 state per thread
    unsigned n = 0;
    for (int k = 0; k < samples; ++k) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        const float x = (s & 0xffffu) * (1.0f / 65536.0f), y = (s >> 16) * (1.0f / 65536.0f);
        n += x * x + y * y < 1.0f;
    }
    hits[tid] = n;                     // the host sums them: pi ~ 4 * sum / (threads * samples)
}

// The capture has 2 points, 20 inserted rows and 1888 warps of about 300000
// cy (captures/04_pi_lifetime.json).
// - by_sm shows one SM ending at about 612000 cy after two blocks and 57
//   ending near 311000 (captures/05_pi_by_sm.txt). Its frame fits one offset
//   per SM against the global timer, to about 0.6 us.
// - The report's occupancy accounting gives a tail of about half the GPU's
//   warp-slot time and "CTAs per SM: min 1 median 1 max 2"
//   (captures/06_pi_report.txt). The fix is in the launch.
// - The waves view: wave 0 is 58 CTAs ending at about 158 us, wave 1 is one
//   CTA ending at about 311 us (captures/07_pi_waves.txt).
// The default capture of the same kernel inserts 79 rows, leaves 5 points out
// in quick mode and makes warps live about 37% longer
// (captures/08_pi_detailed.json). Ask lifetime "when" and detailed "on what".

// ============================================================================
// 3. Which warps record, and on which clock
// ============================================================================
// Two keys shape any capture; this section reuses mc_pi.
// - `warps: {early: 2, late: 2, unit: "cta"}` tags the first and last CTAs
//   to start; the late group holds the tail CTA 58 and ends twice as late
//   (captures/09_pi_groups.txt).
// - `warps: {ctas: [56, 58]}` records 96 of 1888 warps
//   (captures/10_pi_ctas.json), and by_sm warns it is a partial capture
//   (captures/11_pi_ctas_by_sm.txt). `warp_in_cta: 0` records 59 warps, one
//   per block (captures/12_pi_warp_in_cta.json).
// - Lifetime refuses early and late groups, because it uses one store and no
//   slot atomics (captures/13_pi_early_late_refused.json).
// - `timebase: "off"` drops the global timer: a detailed capture loses t0,
//   end and waves (captures/14_pi_timebase_off.json,
//   15_pi_timebase_off_by_sm.txt), while lifetime keeps its frame because the
//   timer words are in its record (captures/16_pi_lifetime_timebase_off.json,
//   17_pi_lifetime_timebase_frame.txt). The L4's timer ticks every 1024 ns.

// ============================================================================
// 4. Every firing: capture_mode "probe"
// ============================================================================
// The default capture keeps a loop point's last firing, and the modes that
// keep more do not plan on the L4. The probe recompiles the source with each
// `__mark__` turned into an event store, so it times a different build.
// row_sumsq sums the squares of a 16384-float row, one float4 per thread per
// trip, 16 trips; `__mark__("tile")` fires once per trip. block_sum comes from
// common/lessons.cuh, which the probe build compiles too.

extern "C" __global__ void __launch_bounds__(256)
row_sumsq(const float4* __restrict__ x, float* __restrict__ out, int cols4) {
    const float4* row = x + (size_t)blockIdx.x * cols4;
    float acc = 0.0f;
#pragma unroll 1
    for (int i = threadIdx.x; i < cols4; i += 256) {   // one tile of 256 float4 per trip
        __mark__("tile");
        const float4 v = row[i];
        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    acc = block_sum(acc);                               // from the shared header
    if (threadIdx.x == 0) out[blockIdx.x] = acc;
}

// loops "immediate" refuses with ktime_arch, and its fix names the probe
// (captures/18_sumsq_check_immediate.json). The default capture keeps one
// firing and warns 92.4% is unrecorded (captures/19_sumsq_detailed.json).
// `capture_mode: "probe"` records 4096 mark events over 256 warps, warp 0 of
// each CTA, and times the probe build at about 1.01x the original
// (captures/20_sumsq_probe.json). The report warns it times a recompiled
// kernel and has no time base (captures/21_sumsq_report.txt).
// In SQL, stamps holds warp 0's 16 firings (captures/22_sumsq_fires.txt),
// mark_ticks the arrivals per tile (captures/23_sumsq_arrivals.txt), and
// mark_steps each trip's cost, about 7800 to 8400 cy for every tile
// (captures/24_sumsq_per_tile.txt): each trip waits in the same DRAM queue.
// `probe: {events: 32, warps_per_cta: 8, ctas: 8}` records whole CTAs
// (captures/25_sumsq_probe_8w.json); CTA 0's warps move nearly in step
// (captures/26_sumsq_cta0.txt). 16 events per warp is too few and refuses
// after the run (captures/27_sumsq_events_16.json), and `points` refuses by
// name (captures/28_sumsq_probe_points.json). Marks go in the __global__ body.

// ============================================================================
// 5. Before and after: an edit, two captures and ktime_diff
// ============================================================================
// The steps change gemv_rows to `#pragma unroll 4` by posting an edited copy
// of this file as version 2, because the function is one of the facts that
// make two captures comparable, and then capture version 1 again by its id.
// - Version 1 runs in about 16 us (captures/29_gemv_bench_v1.json). The edit
//   goes in with `project_build {files}`, and version 2 uses 42 registers
//   (captures/30_gemv_edit.json).
// - ktime {check: true} on version 2 finds fewer free registers and needs 2 shards
//   (captures/31_gemv_check_v2.json); with `register_mode:
//   "lower-occupancy"` it needs 1 (captures/32_gemv_check_v2_lo.json).
// - Both versions are captured that way: version 2 waits once per trip for
//   four pairs of loads (captures/33_gemv_ktime_v2.json), and version 1 by
//   `version_id` (captures/34_gemv_ktime_v1.json).
// - `ktime_diff` says comparable true and "kernel cycles 26,558 -> 11,034
//   (-58.5%)" (captures/35_gemv_diff.json). Points pair by kind, opcode and
//   order, so for a reshaped loop read only_a, only_b and kernel_cycles.
// - `run {bench: true}` gives about 9 us, FASTER by about 44% against
//   timing.prev (captures/36_gemv_bench_v2.json). The last step posts this
//   file back and the build memo returns version 1
//   (captures/37_gemv_restore.json).

// ============================================================================
// 6. Try it
// ============================================================================
// - Unroll gemv_rows by 8. The check should report fewer free registers at
//   the wait rows.
// - Set mc_pi.toml's grid to 58. by_sm's ends all land near 310000 cy and the
//   tail falls to a few percent.
// - Add `__mark__("reduce");` before block_sum. Each probed warp records 19
//   events, and mark_steps gains a step from tile 15 to reduce.
// - Call ktime_diff with no ref_run_id. It picks the previous comparable
//   capture and says so in selected_by.
