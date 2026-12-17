// LESSON 01-01: What a bandwidth number means: the L2, start states and sectors.
// GPU: L4 (sm_89). Plans: residual_add_scalar.toml, residual_add_vec4.toml,
// step_aos_fields.toml, step_aos_vec4.toml, step_soa.toml, and the named
// plans step_aos_fields@check.toml, step_aos_vec4@check.toml and
// step_soa@check.toml.
//
// A streaming kernel reads its inputs once, writes its output once and does
// almost no math, so its time is the bytes it moves divided by a bandwidth.
// This lesson asks which bandwidth. The L4's spec sheet says 300 GB/s of
// DRAM, yet a residual add can be timed at 2 TB/s on it, because its bytes
// came from the 48 MB L2 cache and not from DRAM. Then it asks which bytes,
// because the memory system moves 32-byte sectors, not floats, and a data
// layout decides how many of the bytes in a sector a kernel uses.
//
// Sections:
//   1. A residual add, four bytes a load. The baseline, timed from DRAM,
//      and sol's share of the DRAM roof.
//   2. The same add in 16-byte loads, and the L2 cliff. One sweep in three
//      L2 start states, a sol past 100%, and where wide loads pay.
//   3. Particles as structs: count the sectors, not the loads. Two load
//      widths over the same sectors.
//   4. One array per field. The same step in fewer bytes, checked against
//      a host model because no digest compares two layouts.
//   5. Try it.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA performance case studies" in
// CUDA Explorer and pick the target 01-01_bandwidth, or run
// `python3 ../lessons/install.py --root . --mcp URL --only 01-01 --check`
// from the case studies directory.

#include "common/case_studies.cuh"

// The particle step of sections 3 and 4. One particle is 32 bytes, exactly
// one sector: position and inverse mass, then velocity and padding.
#define DT    0.001f
#define DRAG  0.5f                     // linear drag coefficient c
#define GZ   -9.81f                    // gravity, along z

struct Particle { float x, y, z, inv_m, vx, vy, vz, pad; };

// v += (g - c inv_m v) dt, then x += v dt. Every layout calls this one
// function, so every layout does the same arithmetic in the same order.
__device__ __forceinline__ void integrate(float& x, float& y, float& z, float inv_m,
                                          float& vx, float& vy, float& vz) {
    const float k = DRAG * inv_m;
    vx += (-k * vx) * DT;  vy += (-k * vy) * DT;  vz += (GZ - k * vz) * DT;
    x += vx * DT;          y += vy * DT;          z += vz * DT;
}

// ============================================================================
// 1. A residual add, four bytes a load
// ============================================================================
//
// Every transformer block ends each of its two halves with h = h + f(h), a
// residual add. Bias adds, scales, casts and most activations have the same
// shape, and people time them to learn "the bandwidth" of a GPU. This
// section times one the honest way, from DRAM.
//
// The kernel reads x and r and writes y = x + r. It is a grid-stride loop:
// the plan launches one full wave, 6 CTAs of 256 threads on each of the
// L4's 58 SMs, and each thread steps through the arrays by the size of the
// whole grid. This first spelling loads each float on its own, so every
// load instruction moves 4 bytes. The four sums still leave as one float4,
// a single 16-byte store, so only the loads differ from section 2.

extern "C" __global__ void __launch_bounds__(256)
residual_add_scalar(const float4* __restrict__ x, const float4* __restrict__ r,
                    float4* __restrict__ y, int n4) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float* xs = reinterpret_cast<const float*>(x) + 4 * i;
        const float* rs = reinterpret_cast<const float*>(r) + 4 * i;
        float4 o;
        o.x = xs[0] + rs[0];
        o.y = xs[1] + rs[1];
        o.z = xs[2] + rs[2];
        o.w = xs[3] + rs[3];
        y[i] = o;
    }
}

// The SASS. `sass_range {function: "residual_add_scalar", opcodes: true}`
// counts the rows by mnemonic (captures/01_scalar_sass.json): 145 rows,
// 40 of them LDG.E.CONSTANT and 5 STG.E.128. ptxas unrolled the loop four
// times, and each iteration loads 8 floats (4 of x and 4 of r), so that is
// 32 loads in the unrolled body and 8 more in the remainder loop. The
// .CONSTANT suffix is the read-only data path, which ptxas may use because
// x and r are `const __restrict__`. In the web UI, click the line
// `o.x = xs[0] + rs[0];` in the source pane and its loads light up.
//
// The time. `run {function: "residual_add_scalar", shape: "big", bench:
// true, sol: {bytes: 534773760}}` moves 510 MiB, 11 times the size of the
// L2, and every timed launch starts with nothing useful in the L2 (the
// start state "full-clean", explained in section 2). sol ("speed of light",
// from lesson 01-02 of the CUDA Explorer lessons) divides the
// bytes by the time and by the DRAM roof of the GPU catalog, and the run
// took about (captures/02_scalar_big.json):
//
//     2180 us, 245 GB/s, 82% of the L4's 300 GB/s, bound "memory"
//
// DRAM rarely gives 100% of its spec: refreshes, turnarounds between reads and
// writes, and row switches take their share. About 80% is what a streaming
// kernel gets, so this is the number to quote for this kernel from DRAM.

// ============================================================================
// 2. The same add in 16-byte loads, and the L2 cliff
// ============================================================================
//
// The same kernel, now reading a whole float4 per load: LDG.E.128, 16
// bytes a lane, 512 bytes a warp. It moves the same bytes in a quarter of
// the load instructions. Whether that matters depends on where the bytes
// come from, and that is the subject of this section.
//
// The feature is the L4's L2 cache: 48 MB between the SMs and DRAM,
// through which every global load and store passes. It is write-back, so a
// store only marks a line dirty, and DRAM sees the data later, when the
// line is evicted to make room. So the time of one launch depends on what
// the L2 holds when it starts. bench names three start states (l2_start):
//
//   warm        The kernel ran just before, untimed, so whatever of its
//               arrays fits is still in the L2. This is the state inside a
//               model, where an op reads what the previous kernel wrote.
//   full-clean  The L2 is full of clean lines of a buffer no kernel uses,
//               so every input byte comes from DRAM. This is bench's
//               default. The outputs can still sit in the L2, dirty, when
//               the timer stops, and reach DRAM after it.
//   full-dirty  The L2 is full of dirty lines, so every line this kernel
//               brings in first pushes one of them out to DRAM.

extern "C" __global__ void __launch_bounds__(256)
residual_add_vec4(const float4* __restrict__ x, const float4* __restrict__ r,
                  float4* __restrict__ y, int n4) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 a = x[i], b = r[i];
        y[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

// The SASS (captures/03_vec4_sass.json): 102 rows against the scalar kernel's
// 145, with 10 LDG.E.128.CONSTANT where it had 40 LDG.E.CONSTANT. The unrolled
// body now holds 8 loads instead of 32, the remainder loop 2 instead of 8, and
// the 5 STG.E.128 are the same as before.
//
// First the two kernels from DRAM. Two runs made one after the other can land
// on two L4 boards whose speeds differ by more than the effect, so `bench_pair
// {a: {function: "residual_add_scalar", shape: "big"}, b: {function:
// "residual_add_vec4", shape: "big"}, outputs: "same"}` times both in one
// dispatch on one board, in four rounds in the order a b, b a, a b, b a, and
// holds the float4 kernel's y to the scalar one's. They took about 2173 and
// 2188 us, SLOWER at +0.7%; a call needs a delta past the noise band, the
// rounds' own spread, here 0.2% (captures/04_big_pair.json). So from DRAM the
// load width barely matters, because the SM waits on bytes either way, though
// the pair resolves a small 0.7% against float4. Its delta is the paired
// verdict over the rounds, from their means, so it is not exactly the medians'
// ratio.
//
// Now the cliff. The plan's [sweep] has `product = { kib = [...] }`, twelve
// sizes of one array from 256 KiB to 170 MiB, and `sweep {function:
// "residual_add_vec4", bench: ...}` times all twelve in one dispatch. The
// steps sweep three times, once per start state (captures/05_sweep_clean.json,
// 06_sweep_warm.json, 07_sweep_dirty.json). Each row has the point and its
// time_us, and GB/s is 3 * kib * 1024 / time_us / 1000. Here are ten of the
// twelve points. The first two columns are the same bytes, the three arrays
// together, once in MiB and once in MB, because the L4's 48 MB L2 is quoted in
// MB. Then come the time and the GB/s in each start state (times from 100 us
// up rounded to the us).
//
//     size moved             warm            full-clean      full-dirty
//     0.75 MiB  0.8 MB       4.1 us  192     6.1 us 128     8.2 us  96
//     12 MiB    12.6 MB      9.2 us 1365    36.9 us 341    60.4 us 208
//     36 MiB    37.7 MB     18.4 us 2048     102 us 369     189 us 199
//     42 MiB    44.0 MB     20.5 us 2150     119 us 371     223 us 197
//     48 MiB    50.3 MB     33.8 us 1489     135 us 372     252 us 200
//     54 MiB    56.6 MB      206 us  275     155 us 366     282 us 201
//     60 MiB    62.9 MB      243 us  259     181 us 347     298 us 211
//     96 MiB    100.7 MB     394 us  255     316 us 318     481 us 209
//     192 MiB   201.3 MB     876 us  230     719 us 280     925 us 218
//     510 MiB   534.8 MB    2281 us  234    2188 us 244    2384 us 224
//
// The times come in steps of 1.024 us, the resolution of the L4's timer, so
// read the small ones as plus or minus 1 us.
//
// Warm, up to 44 MB, all three arrays stay in the L2, and from about 38 MB the
// kernel runs at L2 bandwidth, about 2.1 TB/s, seven times the DRAM roof (the
// smaller sizes are too short to reach it). Then it falls off a cliff: 2150
// GB/s at 44.0 MB, 1489 at 50.3 MB, 275 at 56.6 MB. It is a cliff and not a
// slope because the kernel sweeps its arrays in order and the next launch
// sweeps them again. In a cache that evicts the least recently used line, a
// cyclic sweep a little bigger than the cache evicts every line just before it
// is needed again, so the hit rate falls from nearly all to nearly none within
// a few MB. (The L2's real policy is not documented, and the 1489 GB/s at 50.3
// MB, just past the 48 MB of L2, says it keeps much of the set there, but the
// shape is the same.)
//
// Full-clean, the inputs come from DRAM, but y lands in the L2 and is still
// there, dirty, when the timer stops, so only 2 of the 3 arrays cross DRAM
// inside the timed window. At 48 MiB moved, the 32 MiB of reads took about 135
// us, 248 GB/s, an honest DRAM rate. Counting the 16 MiB of writes too gives
// the 372 GB/s in the table, a mild form of the inflated bandwidth: a
// write-back cache hides the writes of any kernel whose outputs fit in it.
//
// Full-dirty, the previous kernel's outputs are still dirty in the L2, and each
// line this kernel brings in first evicts one of them to DRAM. At 510 MiB that
// costs about 2384 - 2188 = 196 us, a little more than the 160 to 190 us that
// writing back one full L2, 48 MB, takes at 300 to 250 GB/s. A kernel pays for
// the stores of the kernel before it. Warm past the cliff sits between the two
// (about 2281 us) for the same reason, since the untimed launch before it
// leaves dirty lines behind.
//
// At 510 MiB every start state lands between 224 and 244 GB/s, 75 to 81% of
// the roof, so the start state stops mattering once the working set is many
// times the L2. At 0.75 MiB, even warm, the kernel takes 4.1 us, 192 GB/s:
// starting 348 CTAs and draining them is most of the time. Below a few MB a
// benchmark measures launch latency, not bandwidth.
//
// sol says the same thing in one number. At shape fits (36 MiB moved) from a
// warm L2, the float4 kernel takes about 18.4 us, 2048 GB/s, and sol_pct is
// 683%, with the note "above 100 %: ... or the data came from L2"
// (captures/09_vec4_fits.json), where same_as calls the outputs "identical".
// The scalar kernel took about 20.5 us, 1843 GB/s
// (captures/08_scalar_fits.json).
//
// Is float4 faster here? One launch of either kernel takes 18 to 20 steps of
// the 1.024 us timer, so a gap of a few percent is one step. The pair therefore
// chains 20 launches between two timer reads (bench `launches: 20`, from a warm
// L2), and every time is per launch. With the bytes this close, four times the
// load instructions can start to cost, and the pair says whether they do
// (captures/10_fits_pair.json): about 17.9 us a launch for the scalar kernel
// and 16.7 us for float4, FASTER at -6.5% against a noise band of 0.3%. So
// where the data is close, issuing a quarter of the load instructions pays, by
// far more than the noise. Both sit under the single runs' 20.5 and 18.4 us, by
// 2.6 and 1.7 us, because a chained launch starts while the one before drains,
// which hides the start-up cost a lone launch pays.
//
// How to size a benchmark honestly:
//
// - For a DRAM claim, use a working set of 10 times the L2 or more (shape big
//   is 11 times) and a full-clean start, and report bytes over time and the
//   share of the roof.
// - For an op inside a pipeline whose tensors fit in the L2, time it warm, and
//   say so. That number is true for that use and only for it.
// - Never compare two times taken from different start states, and read a
//   sol_pct over 100% as a statement about the cache, not the kernel.

// ============================================================================
// 3. Particles as structs: count the sectors, not the loads
// ============================================================================
//
// One time step of a particle system (a physics engine, a particle-in-cell
// code, an N-body integrator) updates millions of particles with a few
// multiply-adds each, so it is a streaming kernel too. The natural C++ layout
// is an array of structs (AoS), one Particle per particle. This section reads
// it two ways.
//
// The memory system moves 32-byte sectors, never single floats, and a 128-byte
// cache line is four of them. When a warp loads, its 32 addresses become a
// list of sectors, and that list is what the L1, the L2 and DRAM see.
// step_aos_fields reads one field at a time. The 32 lanes of one LDG.E are 32
// bytes apart, so one instruction touches 32 sectors (1024 bytes) to use 128
// bytes of them. step_aos_vec4 reads each particle as two float4s instead. Its
// lanes are 32 bytes apart too, so the LDG.E.128 of q[0] touches the same 32
// sectors and uses 16 bytes of each, 512 of the 1024, and the load of q[1]
// uses the other halves. Per instruction that looks 4 times better than a
// field load, but a Particle is exactly one aligned sector, so both kernels
// read the same 32 sectors per warp whatever the instruction. The seven field
// loads ask for them seven times and the two wide loads twice, and the caches
// (the L1, else the L2) serve the repeats.

extern "C" __global__ void __launch_bounds__(256)
step_aos_fields(float* __restrict__ pf, int n) {
    Particle* p = reinterpret_cast<Particle*>(pf);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = p[i].x, y = p[i].y, z = p[i].z, inv_m = p[i].inv_m;
    float vx = p[i].vx, vy = p[i].vy, vz = p[i].vz;
    integrate(x, y, z, inv_m, vx, vy, vz);
    p[i].x = x; p[i].y = y; p[i].z = z; p[i].vx = vx; p[i].vy = vy; p[i].vz = vz;
}

extern "C" __global__ void __launch_bounds__(256)
step_aos_vec4(float* __restrict__ pf, int n) {
    Particle* p = reinterpret_cast<Particle*>(pf);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4* q = reinterpret_cast<float4*>(p + i);
    float4 a = q[0], b = q[1];                      // {x, y, z, inv_m}, {vx, vy, vz, pad}
    integrate(a.x, a.y, a.z, a.w, b.x, b.y, b.z);
    q[0] = a; q[1] = b;
}

// The SASS (captures/11_aos_fields_sass.json, 12_aos_vec4_sass.json):
// step_aos_fields is 33 rows with 7 LDG.E and 6 STG.E, and step_aos_vec4 is
// 24 rows with 2 LDG.E.128 and 2 STG.E.128. Both hold the same 3 FMUL and 7
// FFMA, because integrate() is shared and ptxas contracted it the same way
// twice. In the source pane, click `float4 a = q[0], b = q[1];` to light the
// two wide loads, and the field line of step_aos_fields to light its seven
// narrow ones.
//
// The pair is 8M particles, 256 MB, from a full-clean L2, both kernels in one
// dispatch with `outputs: "same"`, which holds the vector step's pf to the
// field step's (captures/13_aos_pair.json). Counting only the useful bytes, 52
// a particle or 436,207,616 B a step:
//
//     step_aos_fields   2067 us   211 GB/s useful   70% of the roof
//     step_aos_vec4     2107 us   207 GB/s useful   69% of the roof
//
// and the pair calls the vector step SLOWER, at +1.8% against a noise band of
// 0.3%.
//
// So the instruction width bought nothing here, because the sectors were the
// same and the caches caught the repeats, and the wide loads even lost 1.8%. A
// wide load pays when it cuts sectors (a warp reading float4s of a dense
// array) or when the load instructions themselves are the limit, as section
// 2's fits pair shows from the L2. Neither holds here, and the two STG.E.128
// even rewrite inv_m and pad, which the field stores leave alone, which may be
// where the 1.8% goes.

// ============================================================================
// 4. One array per field
// ============================================================================
//
// GPU guides say to use a struct of arrays (SoA), one array per field. A
// warp's load of x[i] is then 32 consecutive floats, 128 bytes in 4 sectors,
// every byte used. The step reads 7 floats and writes 6, 52 useful bytes a
// particle, and SoA moves exactly those. AoS moves the whole 32-byte sector in
// and, because the step dirties it, the whole sector back out, 64 bytes for
// the same 52. That is a ratio of 64 / 52 = 1.23 in bytes, and this section
// measures what it is in time.

extern "C" __global__ void __launch_bounds__(256)
step_soa(float* __restrict__ x, float* __restrict__ y, float* __restrict__ z,
         const float* __restrict__ inv_m,
         float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float px = x[i], py = y[i], pz = z[i], qx = vx[i], qy = vy[i], qz = vz[i];
    integrate(px, py, pz, inv_m[i], qx, qy, qz);
    x[i] = px; y[i] = py; z[i] = pz; vx[i] = qx; vy[i] = qy; vz[i] = qz;
}

// The SASS (captures/14_soa_sass.json): 39 rows, 6 LDG.E, 1
// LDG.E.CONSTANT (inv_m, the one array the kernel only reads) and 6 STG.E,
// one load or store per array, each from its own base address (7
// IMAD.WIDE). The arithmetic is the same 3 FMUL and 7 FFMA.
//
// Is it the same answer? No digest can say, because a digest compares two
// buffers of the same layout. Instead each layout gets a named plan,
// step_aos_vec4@check.toml and step_soa@check.toml, that holds the same
// eight particles chosen by hand and an [expected] array for every output,
// worked out by an exact host model that rounds each FMUL and FFMA once to
// f32, as the SASS does. `run {function: "step_soa", plan: "check"}` judges
// the outputs on the worker with atol 0 (captures/15_aos_check.json,
// 16_soa_check.json). Both pass, every value exact, 64 floats of pf and 8
// of each of the six SoA outputs. Two layouts that each match the same
// exact model compute the same bits.
//
// The time. The 8M-particle plans have no [expected], because an exact model
// of all 8M would be a 256 MB array, too big to ship with every run, and a
// pair counts a time only when the result behind it was checked in the same
// dispatch. `outputs: "same"` cannot stand in, because it compares buffers of
// the same name and layout. So the pair vouches for each side:
//
//     bench_pair {a: {function: "step_aos_fields"}, b: {function: "step_soa"},
//                 outputs: "each", work: "differs", vouch: {plan: "check"}}
//
// `vouch: {plan: "check"}` runs each side's own cubin once more in the same
// dispatch, untimed, after every timed launch, at that side's check plan
// (step_aos_fields@check.toml holds the same eight particles and answers as
// step_aos_vec4@check.toml), and judges its outputs against the exact model.
// `work: "differs"` asks for a call although the work key differs: it compares
// the two kernels parameter by parameter, by name, and one 256 MB pf against
// seven 32 MB arrays is different work by that rule, the same rule by which
// the bench ledger makes no call on runs whose buffer sizes differ. A pair that
// opts in still needs each side to pass its own checks, and a vouch under
// `outputs: "each"` counts as that check.
//
// Both vouches pass, so the pair calls (captures/17_soa_pair.json): AoS about
// 2066 us and SoA about 1776 us, which is 246 GB/s of useful bytes for SoA, 82%
// of the roof, the same share as the residual add of section 1, and FASTER at
// -14.1% against a noise band of 0.35%. The reply's `work_caveat` names the
// parameters that differ, and its `vouch_caveat` says where the outputs were
// checked: at the check plan's eight particles (64 floats of pf on a, 8 of each
// of the six arrays on b), by the same cubins, in this dispatch, not at the
// timed 8M. The timed outputs themselves only "ran", since nothing checks 8M
// particles there. So the call rests on two things, the eight-particle checks
// of the very cubins that were timed, and the step being the same work in two
// layouts, which the exact model shows.
//
// Count the bytes and the delta is explained. AoS moves 64 bytes a particle, 32
// in and 32 out, so 536,870,912 B a step, which is 260 GB/s of real traffic.
// SoA moves 52 B a particle at the rate above. Both layouts run the DRAM at
// about the same rate, and the difference is the bytes, 64 / 52 = 1.23, of
// which the time shows 1.16. The rule: an AoS pass costs (sector bytes) /
// (bytes this pass uses), and SoA costs nothing extra as long as consecutive
// lanes read consecutive elements. A real simulation runs many passes (a
// neighbour search reads positions only, a thermostat velocities only), and
// every pass that reads a subset pays AoS's ratio.
//
// A caveat on these GB/s: bench starts every launch with the inputs in
// DRAM, but up to 48 MB of the last writes can still sit in the L2 when the
// timer stops (section 2), so a write-heavy number can read a few percent
// high. It applies to both layouts alike.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Time section 2's fits pair with `launches: 1` instead of 20. Each
//   sample is then one launch of 18 to 20 timer steps, so the noise band
//   grows to about one step, 5% to 6% of a launch, about as large as the 6.5%
//   the 20-launch pair resolved. Expect PARITY or a call that barely clears.
// - Find the edge of the cliff. Add kib = 15360 and 15872 to the sweep's
//   product and sweep warm again. The cliff should start between 44 and
//   50 MB of working set, a little under the 48 MB of L2, because other
//   data shares it.
// - Add a fourth array (y = x + r + s). Each kib now moves 4 arrays, so the
//   warm cliff moves down to about 3/4 of the kib it was at.
// - Chain launches: bench {launches: 32} from a full-clean start. Launches 2
//   to 32 start from what the one before left, so the small sizes speed up
//   toward the warm times and the big ones do not.
// - Store y as bf16 (half the bytes of y). The full-clean time at shape big
//   should fall by about a sixth, the share of bytes saved.
// - Give Particle `__align__(16)` and read it as `Particle q = p[i]`. Expect
//   LDG.E.128 without the reinterpret_cast, and the same time as
//   step_aos_vec4.
// - Remove pad (28-byte particles). Every byte read is then used, but
//   particles straddle sectors, and step_aos_vec4 faults, because q[0] is no
//   longer 16-byte aligned.
// - Write a drift step that touches only positions and velocities (x += v
//   dt: 6 floats read, 3 written). AoS still moves the whole 64 bytes a
//   particle and SoA moves 36, so expect SoA to win by close to 1.8 times.
//   Every pass that reads a subset of the fields pays AoS's ratio.
// - Shrink n to 1M particles (32 MB, inside the L2) and bench both layouts
//   warm. With DRAM out of the picture, measure whether SoA's lead survives.
