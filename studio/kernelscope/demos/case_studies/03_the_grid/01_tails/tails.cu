// LESSON 03-01: Waves, tails and stragglers: when imbalance costs time.
// GPU: L4 (sm_89). Plans: wave_tail.toml, wave_tail@check.toml,
// pool_per_sequence.toml, pool_chunked.toml.
//
// A GPU runs a grid in waves: the block scheduler puts CTAs on SMs while
// they fit, and the rest wait for a slot. When the work is cut into pieces of
// unequal size, or into a number of pieces that does not divide evenly into
// waves, some SMs finish early and sit idle while the rest of the grid ends.
// This lesson measures that tail twice. First with equal pieces (a Monte
// Carlo pricer whose 59th option costs a whole second wave), then with
// unequal ones (mean pooling over a ragged batch of sequences), where the
// surprise is that idle SMs cost time in one shape and nothing in another.
// The Warp Timeline (ktime) records when every warp entered and left, and
// SQL over that capture (ktime_query) turns it into per-SM and per-sequence
// numbers.
//
// Sections:
//   1. One CTA too many. Equal CTAs that run in waves of 58, and the
//      staircase in time that a sweep over the option count draws.
//   2. Cutting the work finer. Quarter-size CTAs shrink the tail, and
//      persistent CTAs, which loop over the work, do not.
//   3. A ragged batch, one CTA per sequence. The longest sequences set the
//      time, and SQL over every warp shows why: one sequence has a speed
//      limit.
//   4. The same batch in chunks. Equal chunks fix the narrow shape and cost
//      a little at the wide one, and float atomics change the last bits.
//   5. Try it.
//
// Every number below is in captures/ beside this file, recorded on an L4,
// and captures/index.json lists each call. To run the steps yourself, open
// the project "CUDA performance case studies" in CUDA Explorer and pick the
// target 03-01_tails, or run `python3 ../lessons/install.py --root . --mcp
// URL --only 03-01 --check` from the case studies directory.

#define PATHS 4096                     // Monte Carlo paths per option
#define STEPS 1024                     // time steps per path
#define CHUNK 64                       // tokens per CTA in pool_chunked

// The pooling kernels' running sum of four floats (sections 3 and 4).
__device__ __forceinline__ void add4(float4& s, const float4 v) {
    s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
}

// ============================================================================
// 1. One CTA too many
// ============================================================================
//
// Many batched kernels give each item its own CTA: one per sequence in a
// decode-attention step, one per row of a heavy per-row op, one per option
// in a Monte Carlo pricer, which is this kernel. The batch size comes from
// the users, not from the GPU. When the items cost the same and each CTA
// fills its SM, the GPU runs them in waves, and the number that sets the
// time is items / (SMs x CTAs per SM), rounded up.
//
// The math is a toy with the right shape. Each of an option's 4096 paths is
// a 1024-step random walk of a fixed-point log price (xorshift32 makes the
// random words), and the option counts the paths that end above its strike.
// It is integer math, so the answer is exact: wave_tail@check.toml holds the
// 59 counts, computed by a NumPy model of the same walks, not by the GPU.
//
// `split` cuts each option into `split` units of PATHS / split paths, and the
// grid-stride loop `for (u = blockIdx.x; u < units; u += gridDim.x)` lets the
// same code run one unit per CTA (grid = units) or persistently (grid =
// num_sms, each CTA looping). Every unit computes the same paths the same
// way, so the counts do not depend on how the work is cut. Section 2 uses
// both.

extern "C" __global__ void __launch_bounds__(1024, 1)
wave_tail(const int* __restrict__ strike, int* __restrict__ count,
          int items, int split) {
    const int units = items * split;                 // work units: (option, 1/split of its paths)
    const int per = PATHS / (split * blockDim.x);    // paths per thread in one unit
    for (int u = blockIdx.x; u < units; u += gridDim.x) {   // one pass when grid = units
        const int item = u / split, part = u % split;
        int above = 0;
        for (int k = 0; k < per; ++k) {
            const unsigned path = (part * per + k) * blockDim.x + threadIdx.x;
            unsigned h = (item * PATHS + path + 1u) * 0x9E3779B9u;  // the path's seed, never 0
            int x = 0;                                // log price, fixed point
            for (int t = 0; t < STEPS; ++t) {
                h ^= h << 13; h ^= h >> 17; h ^= h << 5;   // xorshift32: next random word
                x += (int)h >> 20;                         // a step in [-2048, 2047]
            }
            above += x > strike[item];                // a digital option pays 1 above the strike
        }
        above = __reduce_add_sync(0xffffffffu, above);    // the warp's count
        if ((threadIdx.x & 31) == 0) atomicAdd(&count[item], above);
    }
}

// What sets the size of a wave
//
// How many CTAs fit on one SM at once is occupancy. It is limited by threads
// (1536 per SM on compute capability 8.9), registers (65,536 per SM), shared
// memory and block slots, and the build reply says which limit binds
// (captures/01_wave_build.json). wave_tail has 27 registers and a reg_cap of
// 64, the most that __launch_bounds__(1024, 1) allows, with no shared or
// local memory. 1024 threads times 27 registers is 27,648 registers, so the
// register file would hold two CTAs, but the threads would not, because
// 2 x 1024 is more than 1536. So one CTA runs per SM, and a wave is 58 CTAs,
// the L4's SM count.
//
// What one CTA costs
//
// sass_range {function: "wave_tail", opcodes: true} counts the rows by opcode
// (captures/02_wave_opcodes.txt). The walk's step is unrolled 16 times, and the
// 16 copies are 48 of the 55 LOP3.LUT (the XORs), all 32 IMAD.SHL.U32 (the left
// shifts, done as multiplies), 16 SHF.R.U32.HI (the right shift) and 16
// LEA.HI.SX32 (`x += (int)h >> 20`, the shift and the add in one row). That is
// 7 rows a step, and 5 of them are logic or shift work for the ALU pipe. One
// warp-wide ALU instruction needs 32 lanes, and an sm_89 SM has 64 lanes a
// cycle for 32-bit logic and shifts (the CUDA guide's throughput table), so an
// SM finishes 2 of them a cycle, although its 4 schedulers could issue 4
// (lesson 02-01, section 3, separates the two). One CTA is 32 warps x 4 paths x
// 1024 steps x 5 = 655,360 of them, which is at least 327,680 cycles. The Warp
// Timeline below measures a median warp life of about 333,800 cycles, so the
// ALU pipe is about 98% busy, and a CTA takes the same time whatever the rest
// of the GPU does.
//
// The staircase
//
// The plan's [sweep] crosses items = 29, 57, 58, 59, 87, 116 and 117 with
// split = 1 and 4, and `sweep {function: "wave_tail", bench: true}` times
// all 14 points in one dispatch (captures/03_wave_sweep.json). The sweep
// has no [expected], so every point is "unverified": the counts are judged
// in section 2. At split 1 the times in microseconds are:
//
//     options     29     57     58     59     87    116    117
//     time       171    177    178    344    346    360    525
//
// 29, 57 and 58 options are one wave: half the GPU idle at 29 saves almost
// no time. 59 to 116 are two waves, and 117 is three. One option more than
// 58 is 1.7% more work and 93% more time.
//
// The idle SMs
//
// `ktime {shape: "tail", capture_mode: "lifetime"}` stamps every warp's entry
// and exit and nothing else, the cheapest capture there is (lesson 04-02 of the
// CUDA Explorer lessons compares the capture modes). All 1888 warps were
// captured, and the median warp lived about 333,800 cycles
// (captures/04_wave_ktime.json). `ktime_report {run_id, by_sm: true}` gives one
// row per SM (captures/05_wave_by_sm.txt). SM 4 ran two CTAs and was busy 100%
// of the launch, ending near cycle 680,000. Every other SM ran one CTA, ended
// near cycle 344,000 and was busy 50%. The same in SQL, `SELECT ctas, count(*),
// avg(busy), us(max(t_exit)) FROM sms GROUP BY ctas`
// (captures/06_wave_sms.txt), says that 57 SMs were done at about 174 us and
// the one with two CTAs at about 344 us, at the capture's 1.976 GHz clock. In
// the web UI, the Warp Timeline tab of the Execution pane draws the same thing:
// one long bar on one SM, alone for half the launch.

// ============================================================================
// 2. Cutting the work finer, and why persistent CTAs do not help
// ============================================================================
//
// There are two common answers to a tail, and this section times both with
// the same kernel. One cuts each option into quarters (split = 4): 236 CTAs
// of a quarter of the work, so the last wave is a quarter wave. The other is
// a persistent kernel: launch exactly one CTA per SM (grid = "num_sms", a
// symbolic grid that the plan resolves on the GPU it runs on) and let each
// CTA loop over the options. The check plan, wave_tail@check.toml, judges
// all 59 counts exactly in every shape, so a faster shape is also a right one.
// A named plan is `<function>@<plan>.toml`, and a run picks it with
// `run {plan: "check", shape: "split4"}`.
//
// Two runs made one after the other can land on two L4 boards whose speeds
// differ by more than the effect, so each comparison is a `bench_pair`: both
// shapes in one dispatch on one board, in four rounds in the order a b, b a,
// a b, b a. Under `outputs: "each"` each side is judged by its own plan, here
// the check plan's 59 exact counts. Both pairs pass, every count exact
// (captures/07_split4_pair.json, 08_persistent_pair.json):
//
//     one CTA per option (59 CTAs)         about 339 us
//     quarters (236 CTAs)                  about 217 us
//     persistent (58 CTAs loop over 59)    about 340 us
//
// The model for split 4 is ceil(236 / 58) = 5 quarter waves, 1.25 x 175 us =
// 219 us, and 217 us is what the pair measured. The sweep agrees at the other
// counts to within 3%: 87 options are 348 quarter units, 6 quarter waves, 263
// us predicted and 271 measured, and 117 options are 9 quarter waves, 394
// predicted and 403 measured. A finer unit shrinks the worst case, from a whole
// extra wave to a quarter of one.
//
// Persistence does not fix it. 58 CTAs that loop over 59 options still give
// one CTA two options, so the busiest SM does the same work as before.
// Persistence moves the scheduling from the hardware into your loop, but it
// does not change how much work the busiest SM gets.
//
// What the pair says, and why one of them must opt in
//
// A pair calls b's time against a's from the rounds, with a noise band from the
// rounds' own spread (lesson 01-02 of the CUDA Explorer lessons explains the
// rule). Persistent against one CTA per option is SLOWER by 0.24%, with a
// caveat that the grids differ (captures/08_persistent_pair.json): on one board
// the rounds agree to 0.09%, so even a quarter of a percent gets a call, but
// the busiest SM still runs two options either way. A grid or block difference
// alone keeps the call, because that is the same work launched another way.
//
// Quarters against whole options are another matter: the scalar argument
// `split` differs, and a different scalar could be a different problem size, so
// by default a pair makes no call on it (pair_work_differs). Here it is the
// same work cut differently, and the check plan's exact counts are what show
// that, so the pair asks for its call with `work: "differs"`. That opt-in still
// needs each side to pass its own checks, and both sides pass all 59 exact
// counts. The quarters are FASTER by 36% against a noise band of 0.26%
// (captures/07_split4_pair.json), and the reply's `work_caveat` names `split`
// as the parameter that differs.
//
// Where the quarters went
//
// The lifetime capture of shape tail_split4 records all 7552 warps
// (captures/09_cut_ktime.json), and the same SQL over its SMs
// (captures/10_cut_sms.txt) says that 54 SMs ran 4 quarter CTAs, were busy
// 80% of the launch and were done at about 175 us, while 4 SMs ran a fifth
// and were done at about 217 us. Count the slots to see the same thing:
// the whole options filled 59 of 2 x 58 = 116 CTA slots (51%), and the
// quarters 236 of 5 x 58 = 290 (81%).

// ============================================================================
// 3. A ragged batch, one CTA per sequence
// ============================================================================
//
// Batches of text are ragged: one sequence has 32 tokens, the next 2010.
// Frameworks pad them to a rectangle x[B, L, D] and pass the true lengths,
// and mean pooling (sentence embeddings, classifier and reward heads)
// averages each sequence's first lengths[b] token vectors into y[b, D]. The
// kernel everyone writes first gives each sequence one CTA and loops over
// its tokens, so a CTA's work is proportional to its sequence's length and
// the CTAs are as unequal as the batch. Whether that costs time is the
// question of sections 3 and 4.
//
// pool_per_sequence has a thread per float4 column and walks the tokens one
// 16-byte load at a time. Its plan runs 64 sequences whose lengths are a
// seeded randint fill (68,055 tokens in all, mean 1063, the longest 2010) at
// two widths: wide, D = 1024 (8 warps a CTA, 4 KB a token), and narrow, D =
// 128 (one warp a CTA, 512 B a token).

extern "C" __global__ void __launch_bounds__(256)
pool_per_sequence(const float4* __restrict__ x, const int* __restrict__ lengths,
                  float* __restrict__ y, int L, int D4) {
    const int b = blockIdx.x, c = threadIdx.x;         // sequence b, float4 column c
    const int len = lengths[b];
    const float inv = 1.0f / len;
    const float4* col = x + (size_t)b * L * D4 + c;    // token t is col[t * D4]
    float* out = y + ((size_t)b * D4 + c) * 4;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int t = 0; t < len; ++t) add4(s, col[(size_t)t * D4]);
    out[0] = s.x * inv; out[1] = s.y * inv; out[2] = s.z * inv; out[3] = s.w * inv;
}

// The time, and who finishes last
//
// At the narrow shape the kernel takes about 210 us, and `sol: {bytes:
// 34844160}` (68,055 tokens of 512 bytes) turns that into 166 GB/s, 55% of
// the L4's 300 GB/s DRAM roof (captures/11_seq_narrow.json). The sol bytes
// are only the valid tokens, the bytes the kernel cannot avoid reading, so
// 55% says how far it is from the fastest time it could have.
//
// The lifetime capture needs register_mode "lower-occupancy" here. The
// kernel uses 40 registers (captures/01_wave_build.json lists every kernel)
// and leaves none free for the capture's stamps, so the capture must be
// allowed to raise the count, at the price of fewer warps per SM. A narrow
// CTA is a single warp, so the SMs are far from that limit here.
// SQL over the 64 warps (captures/12_seq_ktime.json, 13_seq_summary.txt)
// shows how the launch ran down:
//
//     median warp life 121 us, longest 213 us
//     half the warps done at 121 us, 90% at 192 us, the last at 214 us
//     first SM done at 7 us, median SM at 120 us, median SM busy 56%
//
// The last 22 us belong to the six or seven longest sequences alone, while
// the other SMs sit idle. The block scheduler spread the 64 one-warp CTAs
// over all 58 SMs, 52 SMs with one and 6 with two (captures/16_seq_sms.txt),
// so this is not an SM that got too much work. It is one sequence that
// takes long.
//
// One sequence's speed, in SQL
//
// The capture knows each warp's life, and the plan knows each sequence's
// length, so a join gives each sequence its own speed. The lengths are the
// plan's randint fill at seed 7, a recipe that kernelbox.seed_patterns can
// draw again on any host (a run with capture: "both", then h5_slice
// {dataset: "lengths"}, reads them back from the GPU). They go into the
// query as a VALUES table, and since the grid is one-dimensional, a warp's
// CTA is its sequence:
//
//     WITH len(seq, n) AS (VALUES (0, 1705), (1, 1749), ...)
//     SELECT len.seq, len.n AS tokens, us(w.cy) AS life_us,
//            len.n * 512.0 / us(w.cy) / 1000 AS gb_per_s
//     FROM warps w JOIN len ON len.seq = CAST(w.cta AS INTEGER)
//     ORDER BY w.cy DESC LIMIT 6
//
// The slowest six are nearly the six longest sequences, from 2010 tokens in
// about 213 us down to 1810 in about 193 us, and each streams at 4.80 to 4.96
// GB/s (captures/14_seq_speed.txt). The two swaps are that the sequences of
// 1817 and 1810 tokens, the seventh and eighth longest, streamed a little
// slower and took longer than the ones of 1843 and 1838. Over the 60 sequences
// of 256 tokens or more, the speed is 3.89 to 4.96 GB/s, with a median of 4.6
// (captures/15_seq_speed_all.txt). That is one sequence's speed limit. A warp
// keeps a few 512-byte loads in flight, and each one takes a DRAM latency to
// come back, so its bandwidth is its bytes in flight divided by the latency
// (Little's law). 64 sequences at 4.6 GB/s ask for 295 GB/s, just the roof, at
// the very start, but every sequence that ends takes its 4.6 GB/s away with it.
// The longest needs 2010 x 512 bytes / 4.82 GB/s = 213 us by itself, and that
// is the kernel's time.
//
// Why the wide shape does not care
//
// At D = 1024 the same lengths take about 1085 us, 257 GB/s and 86% of the
// roof (captures/17_seq_wide.json). A wide CTA is 8 warps with 8 times the
// loads in flight, so by the same count one sequence's top speed is about
// 8 times higher, and a handful of long sequences can fill DRAM by
// themselves. The stragglers are still there, but DRAM stays busy until
// the end, and an idle SM costs nothing when DRAM is the bottleneck.

// ============================================================================
// 4. The same batch in chunks
// ============================================================================
//
// pool_chunked cuts every sequence into chunks of CHUNK = 64 tokens and gives
// each chunk a CTA. The grid is (32, 64), 2048 CTAs, of which 1092 hold
// tokens, and the others start past their sequence's end and return at once.
// The chunks are all the same size except each sequence's last, so the
// block scheduler, which hands out CTAs as SMs free up, can keep every SM
// equally busy. The price is that a sequence's mean is now the sum of up to
// 32 partial means, added into y with atomicAdd on floats.

extern "C" __global__ void __launch_bounds__(256)
pool_chunked(const float4* __restrict__ x, const int* __restrict__ lengths,
             float* __restrict__ y, int L, int D4) {
    const int b = blockIdx.y, c = threadIdx.x;         // sequence b, float4 column c
    const int len = lengths[b];
    const float inv = 1.0f / len;
    const float4* col = x + (size_t)b * L * D4 + c;
    float* out = y + ((size_t)b * D4 + c) * 4;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    const int t0 = blockIdx.x * CHUNK, t1 = min(t0 + CHUNK, len);   // this CTA's chunk
    for (int t = t0; t < t1; ++t) add4(s, col[(size_t)t * D4]);
    if (t0 < len) {                                    // a partial mean: RED.E.ADD.F32
        atomicAdd(out + 0, s.x * inv); atomicAdd(out + 1, s.y * inv);
        atomicAdd(out + 2, s.z * inv); atomicAdd(out + 3, s.w * inv);
    }
}

// The SASS shows the price: 4 RED.E.ADD.F32.FTZ.RN.STRONG.GPU rows, one per
// float of the thread's float4, which add into L2 and return nothing
// (captures/18_chunk_opcodes.txt). They carry .FTZ even in this IEEE build,
// because a float atomic add in global memory always flushes denormals.
// The chunk's loop is unrolled, with 29 LDG.E.128.CONSTANT loads in the
// function, and the IEEE `1.0f / len` adds a MUFU.RCP and a call to a
// slow path (the one CALL.REL.NOINC) that runs only for awkward lengths.
//
// Same answer, different bits
//
// pool_per_sequence adds a sequence's tokens left to right and multiplies by
// 1/len once. pool_chunked multiplies each chunk's sum by 1/len, and the
// atomics add up to 32 partial means in whatever order they reach L2, which can
// change from run to run. Float addition is not associative, so the outputs
// agree to rounding but not bit for bit, and same_as would say "differ".
// h5_diff compares the two narrow runs' y element by element
// (captures/20_chunk_diff.json). All 8192 outputs are within atol and rtol
// 1e-5, and 650 are exactly equal. The largest difference is 1.8e-7, on an
// output of about 0.116. In ULPs the p99 is 301 and the maximum 35,702. A ULP
// count that large can only come from an output near zero, where one ULP is
// tiny, which is why a tolerance in absolute terms is the right test for a
// mean.
//
// The time
//
// At the narrow shape the chunks take about 139 us, 250 GB/s and 83% of the
// roof (captures/19_chunk_narrow.json), against about 210 us for one CTA per
// sequence: 34% less time, 1.5 times as fast. The lifetime capture of all
// 2048 warps (captures/22_chunk_ktime.json, 23_chunk_summary.txt) shows the
// tail is gone. The SMs finished between about 118 and 137 us, and the
// median SM was busy 99% of the launch. The working chunks lived up to
// about 136 us each, much longer than a 32 KB chunk needs on its own,
// because nearly all of them are resident at once and share the DRAM
// bandwidth. There is always enough work in flight, until the end.
//
// The single runs above each ran in their own dispatch, so the comparison is a
// pair: `bench_pair {a: {function: "pool_per_sequence", shape: "narrow"}, b:
// {function: "pool_chunked", shape: "narrow"}, outputs: "same"}` times both in
// one dispatch on one board and holds the chunks' y to the per-sequence y,
// every one of the 8192 outputs read back, within pool_chunked's tolerance (the
// plan default, atol and rtol 1e-5, the bound h5_diff used above). The chunks
// take about 139 us against about 210, FASTER by 34% against a noise band of
// 0.26% (captures/21_narrow_pair.json), with a caveat that the grids differ.
// The outputs pass: 7582 of the 8192 differ in their last bits, by 1.7e-7 at
// most, and none is outside the tolerance.
//
// At the wide shape the chunks took about 1099 us against about 1085 in the
// single runs, 1.2% slower (captures/24_chunk_wide.json). The pair at D = 1024
// times them at the same 1099 and 1085 us and calls it SLOWER at +1.3% against
// a noise band of 0.12% (captures/25_wide_pair.json), a gap that a 2% noise
// floor, such as the bench ledger's across two runs, would have called PARITY.
// Its outputs pass at the same default tolerance: 60,541 of the 65,536 values
// of y differ in their last bits, by 1.8e-7 at most, all within atol 1e-5. The
// chunks only add work there: 2048 CTAs that each load a length and start up,
// and 4 atomics per thread per chunk instead of 4 plain stores per sequence.
//
// The rule
//
// Imbalance costs time only when the work that is left at the end cannot
// fill the machine by itself. Ask two questions. How fast can one work item
// go (its loads in flight over the latency, or its ALU work in section 1)?
// And how many are left at the end? In section 1 one CTA fills its SM, so a
// lone CTA in the last wave wastes 57 SMs. Here a narrow sequence uses
// about 1.5% of DRAM's bandwidth, so the last few leave most of it idle,
// while a wide one would use about 12%, and the last few are enough.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Time the persistent kernel over quarter units: run {function:
//   "wave_tail", shape: "tail_persistent_split4", bench: true}. The model
//   predicts the split-4 time, because the units are what got smaller, and
//   bench_pair against shape tail_split4 should call it PARITY.
// - Walk the edge: set the [sweep] to items = [56, 57, 58, 59, 60] at split
//   1. Expect a flat line to 58 and a doubling at 59.
// - Smaller CTAs: block = 256 and split = 16 (each thread then runs one
//   path). Six CTAs fit an SM (1536 / 256), a wave is 348 CTAs, and 59
//   options make 944 of them, so the by_sm table should even out.
// - On another GPU the edge moves with the SM count. The persistent shapes'
//   grid is "num_sms", so they follow it, but the [sweep]'s 58 and 59 do not.
// - Sort the ragged batch, longest first (lengths as a literal list in the
//   plan). Expect almost nothing at narrow: all 64 sequences start in the
//   first microseconds anyway, and the longest still runs at one
//   sequence's top speed. Sorting helps when there are more work items than
//   the GPU holds at once.
// - Give one sequence more loads in flight: unroll pool_per_sequence's loop
//   by hand into 4 independent accumulators. A sequence's top speed rises,
//   so the narrow shape gets faster with no rebalancing at all.
// - Change CHUNK to 256 (and the grid's 64 to 256): fewer, longer pieces.
//   Expect the narrow shape to keep less of its gain. CHUNK 16 adds CTAs and
//   atomics instead.
// - Run pool_chunked twice and pass the first run's id as same_as to the
//   second. The atomics add in a different order each time, so expect
//   "differ" from time to time even on the same GPU.
