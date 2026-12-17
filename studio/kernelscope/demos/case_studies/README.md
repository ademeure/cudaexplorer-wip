# CUDA performance case studies

Advanced CUDA performance, measured. Each case study takes a real kernel
pattern (a residual add, a pointer chase, an FIR filter, a split-K reduction,
an FP8 or NVFP4 quantizer, a tensor-core tile), writes the obvious version
and the faster one side by side, and uses CUDA Explorer's tools to show what
limits each one and why the change helps, or why it does not. Where the
[lessons](../lessons/README.md) teach CUDA Explorer itself one feature at a
time, these use it on the hardware: the L2 and DRAM, latency and loads in
flight, issue rates and banks, atomics, waves and tails, the copy engines,
clusters, number formats and the tensor cores.

They are one CUDA Explorer project ("CUDA performance case studies", project
id `case_studies`, under the picker heading "Lessons"), laid out exactly
like the lessons: numbered parts, one target per lesson, a shared header
([`common/case_studies.cuh`](common/case_studies.cuh)), and one file per
lesson that reads top to bottom. The header lists the sections, shared code
comes next, each section explains its kernel next to the code and then what
the measurements show, and Try it comes last. Every comparison is two
kernels in the same file, the baseline first, held to the same answer with
`run {same_as}`, or with `h5_diff` where the two sum in a different order,
or with named check plans whose exact `[expected]` values come from a host
model where the two lay out their data differently. Each pair is timed with
`bench_ledger {vs}`. Every number is in the lesson's `captures/`,
recorded on the GPU its header names: the L4 (sm_89) where it is enough, the
RTX PRO 6000 (sm_120a) for the copy engines, clusters and FP4, and the B300
(sm_103a) for what only Blackwell's datacenter parts have.

```bash
python3 ../lessons/install.py --root . --list
python3 ../lessons/install.py --root . --mcp "$KERNELSCOPE_MCP_URL"                      # install the project
python3 ../lessons/install.py --root . --mcp "$KERNELSCOPE_MCP_URL" --only 01-01 --check
python3 ../lessons/install.py --root . --mcp "$KERNELSCOPE_MCP_URL" --only 01-01 --record
```

The installer, the capture format and the rules for writing a lesson are
the lessons' (see that README's "Install, check, record", "Layout" and
"Writing a lesson").

## Where to start

These lessons use CUDA Explorer without teaching it, so take a few of the
[CUDA Explorer lessons](../lessons/README.md) first. Lesson 01-01 there covers
launch plans, 01-02 shapes, bench, sol (the share of the hardware's roof)
and the bench ledger, and 01-03 the ways to check an answer. Lesson 02-01
shows which source line made each SASS row, 04-01 the Warp Timeline (ktime),
and 09-01 the h5 tools that several case studies use to compare outputs.

A bare lesson id here, such as 04-01, means a case study. The other course
is always named in full, as in "lesson 04-01 of the CUDA Explorer lessons".

Then go in order. Parts 01 to 03 build the model the later parts lean on:
bytes and the L2, latency and loads in flight, issue slots, banks, atomics
and waves. They run on the L4, the cheapest GPU in KernelBox's catalog, as
do 05-01 and 06-01. Part 04 and 06-02 need the RTX PRO 6000, and 05-02 and
06-03 the B300, the most expensive one an hour (the catalog lists the
prices), so check or record those last.

Each run is its own dispatch, so two runs made one after the other can land
on two different boards of the same model. The bench ledger then makes no
call, because it cannot tell a board's speed from the kernel's. A few
comparisons in these captures ended that way, and each lesson says so where
it happens. Lesson 01-02 of the CUDA Explorer lessons shows the one-dispatch
way to time a pair (`ref_set`, a new version, then `ref_compare`), and case
studies 01-01, 04-02, 05-02 and 06-03 time every comparison with
`bench_pair`, both kernels in one dispatch on one board.

## The case studies

Generated from `lessons.json` and each `lesson.json` (`python3
../lessons/install.py --root . --readme`; `extra-tests/kernelscope/test_lessons.py` checks it is
current).

<!-- lessons:begin -->
### 01. Memory, bytes and latency

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`01-01`](01_memory/01_bandwidth/bandwidth.cu) What a bandwidth number means: the L2, start states and sectors | L4 (sm_89) | sass_range opcode counts, bench l2_start: warm, full-clean, full-dirty, sol (share of the DRAM roof), plan shapes, plan [sweep] product + sweep, two kernels in one file + run {same_as} and bench_pair outputs "same", bench_pair: one dispatch, ABBA rounds, bench launches per sample, named plan with exact [expected] (a host model), bench_pair work: "differs" and a vouch at a named check plan | 48 MB write-back L2, DRAM roof (300 GB/s), 128-bit vector loads (LDG.E.128), 32-byte sectors and coalescing, whole-sector write-back, array of structs vs struct of arrays |
| [`01-02`](01_memory/02_latency/latency.cu) Latency, loads in flight, and two ways to hide it | L4 (sm_89) | ktime: a wait is a latency, ktime register_mode lower-occupancy, plan shapes, bench l2_start, two kernels in one file + bench_pair outputs "same", bench_pair: one dispatch, ABBA rounds, one board, sass_range opcode counts, symbolic grid (num_sms) | load-to-use latency of L1, L2 and DRAM, dependent loads, memory-level parallelism (Little's law), cp.async (LDGSTS.E.BYPASS.128), commit and wait groups (LDGDEPBAR, DEPBAR.LE), zero-fill copies, two-stage shared-memory pipeline, occupancy vs latency hiding |

### 02. Inside the SM

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`02-01`](02_inside_the_sm/01_instruction_cost/instruction_cost.cu) When fewer instructions pay: only when the bytes are close | L4 (sm_89) | sass_range opcode counts, sass_textedit listing, sass_provenance by line, build reply: registers, live_peak, named check plans with exact [expected], run {same_as} across kernels, bench l2_start warm vs swept, sol, bench_pair outputs "same": one dispatch, one board, ktime warp lifetimes | kernel parameters in constant bank 0 (c[0x0]), constant-bank operands, broadcast to the warp, load instructions vs bytes moved, no integer divide: I2F, MUFU.RCP, F2I and a Newton step, IMAD.HI.U32 magic-number division, dp4a (IDP.4A.S8.S8), byte sign-extension (PRMT), issue rate vs DRAM and L2 bandwidth |
| [`02-02`](02_inside_the_sm/02_registers_banks/registers_banks.cu) Where values live: registers, local memory and shared-memory banks | L4 (sm_89) | build reply: registers, stack_bytes, local_mem (dyn, note), sass_range opcode counts, sass_provenance by line, named check plans with exact [expected], run {same_as}, bench l2_start warm vs swept, sol, bench_pair outputs "same": one dispatch, one board, ktime top waits, sass_trace as u32 on address registers | registers have no addresses, local memory: a per-thread frame in device memory (LDL, STL), compare-and-select insertion (FSETP, FSEL), shared-memory banks (32 x 4 bytes), 32-way bank conflict, padding vs XOR swizzle (LOP3.LUT), L2 vs DRAM roof |
| [`02-03`](02_inside_the_sm/03_atomics/atomics.cu) One counter, few bins: atomics and contention | L4 (sm_89) | sass_range opcode counts, sass_textedit listing, plan shapes with host-counted [expected], run and bench_pair side args override (thr), run {same_as} across kernels, bench_pair outputs "same": one dispatch, one board, bench_pair vouch: outputs "each" checked at shape check in the dispatch, named plan for ktime (ktime_compare), ktime top waits | ATOMG (returns) vs RED (fire and forget), ptxas's own warp aggregation (VOTEU.ANY), warp vote, POPC and %lanemask_lt, SHFL.IDX, same-address atomic contention in one L2 slice, \_\_match_any_sync (MATCH.ANY), shared-memory atomics and privatized histograms |

### 03. The whole grid

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`03-01`](03_the_grid/01_tails/tails.cu) Waves, tails and stragglers: when imbalance costs time | L4 (sm_89) | build reply: registers and reg_cap, sass_range opcode counts, plan [sweep] product and sweep {bench}, symbolic grid num_sms in a shape, named plan with exact [expected], ktime capture_mode lifetime, ktime_report by_sm, ktime_query SQL (sms, warps, a VALUES table joined to the warps), run {bench, sol}, bench_pair: one dispatch, ABBA rounds, outputs "each" and "same", bench_pair work: "differs" (a scalar that cuts the same work differently), h5_diff within atol/rtol | waves of CTAs (58 SMs on the L4), occupancy: one 1024-thread CTA per SM (1536-thread limit), ALU-bound integer loop (LOP3, SHF, LEA.HI.SX32), persistent CTAs vs finer work units, one work item's speed limit: loads in flight over latency, float atomics (RED.E.ADD.F32) and non-associative sums |
| [`03-02`](03_the_grid/02_timing_pieces/timing_pieces.cu) Timing one stage and one barrier inside a kernel | L4 (sm_89) | \_\_mark\_\_ stage marks, ktime_marks (where each mark landed), ktime default capture with register_mode, ktime capture_mode probe, ktime_query SQL (mark_ticks, mark_intervals, points), run {bench, sol} and same_as across kernels, bench_pair: one dispatch, outputs "same", and the no-call when the work differs, plan cooperative = true and grid = "num_sms", sass_range opcode counts, h5_diff within atol, launch refusals: a plain launch, too many CTAs | int8 weight streaming (LDG.E.128) and I2F dequantization, bandwidth-bound GEMV: per-warp shares are not a bill, cooperative launch (co-resident CTAs) and grid.sync(), global atomics and fences (ATOM.E.ADD.STRONG.GPU, MEMBAR.ALL.GPU, CCTL.IVALL), COOPERATIVE_LAUNCH_TOO_LARGE, one-pass variance and the shift that keeps it accurate |

### 04. Async copies and clusters

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`04-01`](04_async_and_clusters/01_bulk_copies/bulk_copies.cu) The copy engine: cp.async.bulk and TMA, counted by an mbarrier | RTX-PRO-6000 (sm_120a) | sass_range opcode counts, build reply: registers, shared memory, sass_textedit columns: bytes in flight, plan shapes, run {same_as, same_as_outputs} at big, bench with sol, bench_pair: one dispatch, ABBA rounds, 32 chained launches a sample, outputs "same", bench_pair's no-call gate: a tensor map is other work (pair_work_differs), ktime (mbar_wait), tensor_map plan args and [buffers], plan refusal: a box row not a multiple of 16 bytes | cp.async.bulk (UBLKCP.S.G), mbarrier transaction counts (SYNCS.ARRIVE.TRANS64, SYNCS.PHASECHK), uniform-register issue loop (ELECT, R2UR), TMA tensor loads (UTMALDG.2D), out-of-bounds zero fill, 16-byte aligned box start, bytes in flight vs registers |
| [`04-02`](04_async_and_clusters/02_cross_cta_sums/cross_cta_sums.cu) Adding across CTAs: atomics, the bulk reducer, a cluster | RTX-PRO-6000 (sm_120a) | sass_range opcode counts, build reply: registers, shared memory, run {same_as} on nondeterministic outputs, h5_diff with tolerance and ULPs, plan shapes, each kernel its own grid, bench_pair: two kernels timed in one dispatch, in ABBA rounds, bench_pair outputs "same" within the plan's tolerance, bench_pair vouch "same": b's outputs compared with a's at the check shape, by each side's own cubin, untimed, in the same dispatch, ktime points: barriers only | float atomics (REDG.E.ADD.F32.FTZ.RN), cp.reduce.async.bulk .add.f32 (UBLKRED), fence.proxy.async, bulk groups, non-associative float sums, thread block clusters (\_\_cluster_dims\_\_), distributed shared memory (mapa, ld.shared::cluster), barrier.cluster (UCGABAR_ARV, UCGABAR_WAIT), latency-bound vs bandwidth-bound reductions |

### 05. Number formats

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`05-01`](05_number_formats/01_bf16_fp8/bf16_fp8.cu) bf16 and FP8 storage: where to round, and what a scale buys | L4 (sm_89) | sass_range opcode counts, two kernels in one file on the same inputs, run {same_as}: differ, h5_diff of two runs' outputs (exact, worst, ULP), run {capture: "both"}: input and output in one .h5, h5_diff and h5_accuracy of an output against its own input, sass_trace as bf16x2 and as hex, CUDA trace of a warp reduction, plan shapes and dtype retyping, bench + sol, bench_pair outputs "same" with a vouch at a named plan | bf16 -> f32 as one PRMT, F2FP.BF16.F32.PACK_AB (cvt.rn.bf16x2.f32), packed bf16 math (HFMA2.BF16_V2), double rounding, FP8 E4M3 and E5M2 converts (F2FP.SATFINITE ... PACK_AB_MERGE_C, F2FP ... UNPACK_B), per-vector scales, satfinite, subnormals, memory-bound kernels: bytes, not instructions |
| [`05-02`](05_number_formats/02_blackwell_numerics/blackwell_numerics.cu) One instruction instead of a sequence: warp amax and stochastic rounding | B300 (sm_103a) | sass_range opcode counts, two kernels in one file + run {same_as}: bit-identical, bench_pair: two kernels in one dispatch on one GPU, ABBA rounds, outputs "same", plan shapes, bench + sol, ktime on a CTA range (warps filter), ktime with a one-warp launch (grid, block), ktime_query: every wait point, h5_stats on a run's outputs, named plans (plan: "large", plan: "pair") | redux.sync.max.abs.f32 (CREDUX.MAXABS.F32, a uniform-register result), warp shuffle butterfly (SHFL.BFLY + FMNMX) and the shuffle unit's queue, MX block scaling: E4M3 values, E8M0 scales, Little's law: bytes in flight and latency, cvt.rs.satfinite.bf16x2.f32 (F2FP.SATFINITE.BF16.F32.PACK_AB.RS), bf16 stagnation under round-to-nearest, counter-based random bits |

### 06. Tensor cores

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`06-01`](06_tensor_cores/01_fp8_mma/fp8_mma.cu) FP8 mma.sync on Ada: fragments, rate, and how the sum rounds | L4 (sm_89) | sass_range opcode counts, A/B kernels in one file, plan shapes, quantized fills (e4m3_randn), run outputs in .h5, h5_diff with ULPs, bench with sol in flops, bench_pair outputs "same" with a vouch at a named plan, ktime (Warp Timeline) | mma.sync m16n8k32 e4m3 (QMMA.16832.F32.E4M3.E4M3), mma fragment layouts, FP8 e4m3 format, cvt e4m3x2 to f16x2 (F2FP.F16.E4M3.UNPACK_B), tensor-core accumulation precision, promotion to f32 every 128 of K |
| [`06-02`](06_tensor_cores/02_nvfp4/nvfp4.cu) NVFP4: quantize on the fly, then block-scaled FP4 MMA | RTX-PRO-6000 (sm_120a) | sass_range opcode counts, A/B kernels in one file + run {same_as}, named plan with literal edge cases (nan, inf), SASS trace as hex, run capture both, h5_diff, h5_stats and h5_accuracy within one run, quantized fills (nvfp4_randn pairs), plan shapes, bench with sol in bytes, bench_pair: one dispatch, ABBA rounds, outputs "same", ktime (Warp Timeline) | NVFP4: E2M1 codes, an E4M3 scale per 16, a per-tensor f32 scale, cvt.rn.satfinite.e2m1x2.f32 (F2FP.SATFINITE.E2M1), round to nearest even, saturation, NaN canonicalisation, rcp.approx.ftz.f32 (MUFU.RCP), mma.sync kind::mxf4nvf4 block_scale m16n8k64 (OMMA.SF.16864), fragment and scale-register layouts, memory request pattern against the DRAM roof |
| [`06-03`](06_tensor_cores/03_f32x2_tmem/f32x2_tmem.cu) More math per instruction: f32x2, then tcgen05 into Tensor Memory | B300 (sm_103a) | sass_range opcode counts, two kernels in one file, timed in one dispatch with bench_pair, bench_pair outputs "same": bit-identical, and within tolerance, ktime + ktime_query: span cycles, warp lives, clock, h5_diff of a pair's two outputs (atol, ULP), ktime_query of every wait point, plan shapes + sol (bytes and flops) | fma/mul/add.rn.f32x2 (FFMA2, FMUL2, FADD2), FP32 lanes (128 per SM) vs issue slots (4 schedulers), Cody-Waite range reduction + Horner polynomial, tcgen05.mma kind::f16, cta_group::1 (UTCHMMA), Tensor Memory: tcgen05.alloc / dealloc, tcgen05.ld 32x32b (LDTM), tcgen05.commit to an mbarrier (UTCBAR, SYNCS.PHASECHK), shared-memory matrix descriptors, 128-byte swizzle, fence.proxy.async |
<!-- lessons:end -->
