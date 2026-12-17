# sm_120a agent benchmark suite

Nine kernels that matter for LLM inference on the RTX PRO 6000 Blackwell
(`sm_120a`, 188 SMs, GDDR7, no tcgen05 or TMEM:
tensor cores through `mma.sync`, block-scaled FP4/FP6/FP8 included, plus
TMA). Each exercises a different limit, so a trick that helps one shows up
as a new idea rather than a repeat. Format and tools: [../README.md](../README.md).

| Task | The op (model) | What limits it |
|---|---|---|
| [rmsnorm_fp8_quant](rmsnorm_fp8_quant/README.md) | RMSNorm + per-token FP8 quant (DeepSeek-V3, D = 7168) | DRAM at large T; one CTA's latency at T = 1 |
| [softmax_vocab](softmax_vocab/README.md) | softmax over a 151936-entry vocabulary (Qwen3) | one row per CTA: a long serial row at T = 1, bandwidth at T = 512 |
| [silu_mul_fp8_quant](silu_mul_fp8_quant/README.md) | SiLU(gate) * up + FP8 group quant (DeepSeek-V3 MoE, I = 2048) | pure streaming; launch latency at T = 8 |
| [fp8_gemv_blockscale](fp8_gemv_blockscale/README.md) | FP8 block-scaled weight GEMV, M = 1..8, K = 7168 (DeepSeek-V3.1) | weight bandwidth at M = 1; dequant and FMA issue at M = 8 |
| [moe_router_topk](moe_router_topk/README.md) | grouped top-8 of 256 experts (DeepSeek-V3 router) | shuffles and serial selection per token |
| [rope_neox](rope_neox/README.md) | RoPE of q and k into new buffers (Llama-3-8B) | streaming, a gathered cos/sin row |
| [decode_attention_gqa](decode_attention_gqa/README.md) | decode attention, GQA 64/8, head dim 128 (Llama-3-70B) | KV bandwidth, and parallelism at batch 1 |
| [fp8_gemm_blockscale](fp8_gemm_blockscale/README.md) | block-scaled FP8 GEMM, prefill (DeepSeek-V3 recipe) | the tensor cores (`mma.sync` e4m3), feeding them |
| [transpose_bf16](transpose_bf16/README.md) | bf16 transpose (calibration) | none beyond the copy: checks the frame |

## KernelBench ports

Problems ported from KernelBench-Hard (`kbh*`) and KernelBench-Mega
(`kbm*`), github.com/Infatoshi/kernelbench.com at `a575863d` (MIT,
[../NOTICE](../NOTICE)): upstream's shapes and tolerances, its inputs or
the nearest seeded fill (each README says where they differ), a numpy
reference, our own baseline and SOL. `../convert.py kbh` sets each port's
baseline beside the published KernelBench cells on our roofs. Holdout
ports (`holdout = true`) are left out of this index.

| Task | The op | What limits it |
|---|---|---|
| [kbh01_fp8_gemm](kbh01_fp8_gemm/README.md) | FP8 e4m3 GEMM, per-channel weight scale, K = 4127 | the tensor cores; the weight read at M = 32; unaligned rows at K = 4127 |
| [kbh05_topk_bitonic](kbh05_topk_bitonic/README.md) | top-k over the last dim of an f32 matrix (k up to 64, any tie order) | launch-bound everywhere: one row at B = 1, the selection's own latency |
| [kbm_kimi_w4a16_gemv](kbm_kimi_w4a16_gemv/README.md) | KernelBench-Mega's Kimi-Linear block: its 7 batch-1 W4A16 GEMV shapes (a megakernel component) | launch and ramp: 0.7 to 7.5 MB each |
| [kbm_kda_decode_step](kbm_kda_decode_step/README.md) | the block's KDA layer for one token: W4A16 q/k/v/g/o projections, short conv, a delta-rule update of S in place (a megakernel component) | the 25 MB weight stream; the projections before S can move |
| [kbm_mla_decode](kbm_mla_decode/README.md) | the block's MLA layer for one token over a latent cache of ctx rows (absorbing kv_b allowed; a megakernel component) | the cache and the 15.5 MB of weights; parallelism over ctx at batch 1 |
| [kbm_moe_decode](kbm_moe_decode/README.md) | the block's MoE for one token: a bf16 router, top 8 of 64, 8 routed + 1 shared W4A16 SwiGLU experts (a tie guard admits every routing a near-tie allows; a megakernel component) | the 34 MB of the nine experts' weights, read only once the router has chosen |
| [kbh07_w4a16_gemm](kbh07_w4a16_gemm/README.md) | W4A16 GEMM: bf16 x times AWQ int4 weights (per-128 scales and zero-points) | the int4 weight stream at M <= 32; the bf16 tensor cores at M = 256 |
| [kbh06_sonic_moe_swiglu](kbh06_sonic_moe_swiglu/README.md) | MoE up-projection: grouped bf16 GEMM over experts' row ranges with a fused SwiGLU | the weight stream at the shape timed now; the bf16 tensor cores at the big shapes (pending) |

## Baselines

Measured with `bench.py run` (one `run_cubin_batch` per task, checks and
timings together) on GPU `board-22cae059`, "NVIDIA
RTX PRO 6000 Blackwell Server Edition". % of SOL is the matched speed-of-
light time over the baseline's median (100% = as fast as the matched copy,
read or in-place kernel moving the same bytes); each task README has the
per-shape table with GB/s and the share of `peak_bw`.

These results time the IEEE builds `bench.py` made before the fast-math
default (2026-10-14: `run` builds with `--use_fast_math`, as `kbox climb`
does). Under it 18 of the 20 baselines build to other code, so `table`
writes no table ("measure it again") until they are measured again;
`kbh05_topk_bitonic` and `transpose_bf16` build to the same code and stay
current. Measure `sol.json` first: the GPU it measured is gone, and `table`
takes results only from the GPU `sol.json` measured.

<!-- suite:begin -->
| Task | Target shapes | Baseline median us | % of SOL |
|---|---|---|---|
| [decode_attention_gqa](decode_attention_gqa/README.md) | b1_s32768, b8_s4096, b4_s16384 | 941.9, 165.7, 478.3 | 10%, 55%, 37% |
| [fp8_gemm_blockscale](fp8_gemm_blockscale/README.md) | m512_n4096_k7168, m4096_n4096_k7168, m4096_n7168_k2048 | 126.8, 685.0, 335.5 | 26%, 38%, 39% |
| [fp8_gemv_blockscale](fp8_gemv_blockscale/README.md) | m1_n4096, m8_n4096, m1_n36864, m8_n36864 | 23.4, 72.5, 180.4, 295.7 | 99%, 32%, 97%, 59% |
| [kbh01_fp8_gemm](kbh01_fp8_gemm/README.md) | m4096_n4096_k4096, m4096_n4096_k4127, m32_n8192_k8192, m4096_n14336_k4096 | 284.6, 1363.6, 279.6, 861.8 | 52%, 11%, 17%, 60% |
| [kbh05_topk_bitonic](kbh05_topk_bitonic/README.md) | b1_n131072_k64, b64_n8192_k8, b32_n16384_k32, b16_n12000_k16, b128_n4096_k1 | 68.5, 15.2, 23.4, 19.3, 11.1 | 5%, 37%, 24%, 22%, 50% |
| [kbh06_sonic_moe_swiglu](kbh06_sonic_moe_swiglu/README.md) | t32768_h4096_i1536_e128_k8, t4096_h2048_i1024_e64_k4, t16384_h2048_i4096_e64_k8 | 52241.5, 862.4, 35169.6 | 27%, 48%, 27% |
| [kbh07_w4a16_gemm](kbh07_w4a16_gemm/README.md) | m1_n12288, m32_n12288, m256_n12288, m1_n4096, m16_n14336 | 99.2, 213.7, 1332.1, 52.0, 135.1 | 22%, 10%, 4%, 19%, 18% |
| [kbm_kda_decode_step](kbm_kda_decode_step/README.md) | step | 45.9 | 51% |
| [kbm_kimi_w4a16_gemv](kbm_kimi_w4a16_gemv/README.md) | kda_qkvg, kda_o, mla_q, mla_kv_a, mla_kv_b, expert_up, expert_down | 51.9, 52.8, 50.0, 52.1, 25.4, 52.0, 27.5 | 14%, 14%, 18%, 8%, 22%, 10%, 18% |
| [kbm_mla_decode](kbm_mla_decode/README.md) | ctx2048, ctx8192, ctx16384 | 119.6, 129.9, 200.5 | 13%, 16%, 13% |
| [kbm_moe_decode](kbm_moe_decode/README.md) | e64 | 88.9 | 30% |
| [moe_router_topk](moe_router_topk/README.md) | t1, t128, t4096, t65536 | 4.9, 5.0, 9.0, 53.0 | 58%, 58%, 79%, 94% |
| [rmsnorm_fp8_quant](rmsnorm_fp8_quant/README.md) | t1, t64, t4096, t32768 | 7.0, 7.0, 47.9, 441.2 | 42%, 57%, 76%, 96% |
| [rope_neox](rope_neox/README.md) | t16, t1024, t16384 | 5.3, 11.1, 183.1 | 54%, 103%, 98% |
| [silu_mul_fp8_quant](silu_mul_fp8_quant/README.md) | t8, t512, t16384 | 4.9, 7.0, 95.1 | 59%, 85%, 77% |
| [softmax_vocab](softmax_vocab/README.md) | t1, t32, t512 | 21.2, 25.4, 189.4 | 14%, 42%, 83% |
| [transpose_bf16](transpose_bf16/README.md) | r1024_c1024, r8192_c8192, r16384_c7168 | 4.9, 134.1, 266.5 | 113%, 95%, 100% |
<!-- suite:end -->

## Speed of light on this GPU

[sol.json](sol.json), measured by `bench.py sol` with [sol/sol.cu](sol/sol.cu):

- Read: `t = 2.90 us + bytes / 1542 GB/s` over 256 MiB to 1 GiB, 96.5% of
  the 1597.6 GB/s GDDR7 peak (12481 MHz memory clock, 25 Gbps a pin, 512
  bits, from NVML on every result; the Server Edition's rate, where the
  Workstation Edition runs 28 Gbps, 1792 GB/s). A read-only kernel reaches
  1108 GB/s at 16 MiB and 1419 GB/s at 64 MiB. About 90 other read patterns
  (256-bit loads, TMA bulk copies, cp.async, 1-16 loads in flight, grids,
  cache hints; up to 8 GiB) reached 1542 GB/s marginal at best, the same.
- Copy: 1469 GB/s marginal over 256 MiB to 1 GiB (read + write bytes),
  with an intercept of -54 us: up to ~80 MB of a kernel's last writes are
  still in L2 when it ends. Between 16 and 128 MiB a copy "moves"
  2100-2470 GB/s. So a write-heavy task below ~400 MB is judged against
  the copy curve, not a bandwidth.
- In place: the same as the copy within 1-3%.
- Launch floor: a 64 KiB copy or read takes 2.8-2.9 us.
- Warm read (`read_warm`): bytes the launch before left in L2, read with an
  evict_last policy, timed `l2_start` warm and none: 3.4 TB/s at 16 MiB,
  5.5 TB/s at 64 MiB, 6.1-6.2 TB/s at 112-120 MiB, 5.7 TB/s at 128 MiB;
  at 144 and 160 MiB it falls to the cold rate. So `resident_max_bytes` is
  128 MiB, the whole L2. Fit over 16-128 MiB: `2.1 us + bytes / 6687 GB/s`.
- Dirty read (`read_dirty`): the read from a full-dirty L2 (the worker's
  272 MiB memset, measured before protocol 10 put a read sweep ahead of it;
  plain reads lose nothing to that, as the memset already displaced them; `bench.py run --timing kbh` times from that state):
  746 GB/s at 16 MiB, 998 at 64 MiB, 1333 at 256 MiB, 1484 at 1 GiB, since
  the kernel's misses first write back dirty lines. KernelBench-Hard's own
  128 MB flush leaves another state: its paged-attention best cell would
  beat this roof by 25%.
- Peaks, every warp issuing 8 independent chains: `mma.sync` e4m3
  `m16n8k32` 928 TFLOP/s, bf16 `m16n8k16` 464, NVFP4 block-scaled
  `m16n8k64` (`kind::mxf4nvf4`, ue4m3 scale per 16) 1856, int8 `m16n8k32`
  929 TOPS; FFMA 115 TFLOP/s. That is 2048, 1024, 4096, 2048 and 256 flop
  per clock per SM at ~2.41 GHz, the datasheet's dense rates. A task with
  `peak_flops` (`fp8_tc`, `bf16_tc`, `fp4_tc`, `int8_tc`, `fp32`) is judged
  against the larger of its flop time and its bytes time.
- Each size keeps the faster of two kernels: one tile per CTA won at most
  sizes, a grid-stride loop over 1504 CTAs at a few between 1 and 64 MiB.

Timers: `benchmark` medians of short kernels sit on a ~2 us grid (the
climb lanes saw 2.9 / 4.9 / 6.9 us and nothing between). Below ~20 us,
compare means and read the spread, or use NCU's `gpu__time_duration`.

## Gaps

- `kbox climb` scores `bytes / time` against one peak; `bench.py` uses the
  measured curve. The two agree above ~400 MB and part below it.
- The worker has no NVFP4 (ue4m3 scale per 16) or DeepSeek f32-per-128
  scale fill, so the GEMV uses UE8M0 scales (DeepSeek-V3.1's format).
- `fill_params` are not expressions in `kbox climb`, so a fill whose
  layout depends on a param (a GEMV's `cols`) fixes that param.
- One tensor-core task only (the FP8 GEMM). A block-scaled FP4 (NVFP4 or
  MXFP4) MoE GEMM and a prefill attention would add the rest of the
  tensor-core paths. `bench.py` already checks big outputs on a sample.
- Shares above 100% at small shapes (rope `t1024`, transpose 1024 x 1024)
  are the ~2 us timer grid, not wins. The time gate allows 10% plus 2 us.
- Big target shapes are checked on 512 random 256-byte chunks of each
  output, not in full (`bench.py run` says `sampled`). Their references
  run on the host, once per shape: a run takes 5-60 s of host time, and
  the GEMV's 264 MB weight fill ~8 s more.
- A kernel that does the work on its first launches and skips it later
  is caught by the worker's check after the timed launches
  (`benchmark.verify`), which `bench.py` requires on every time
  ([../README.md](../README.md), "Running a task").
- A sampled check applies `max_bad_frac` to the sample. The first and
  last chunks are always in it, so errors bunched there can fail a kernel
  a full check would pass.
