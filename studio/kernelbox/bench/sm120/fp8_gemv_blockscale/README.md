# fp8_gemv_blockscale

## Problem

`y = x W^T` for a few tokens against FP8 weights with block scales:

```
y[m, n] = sum_k x[m, k] * e4m3(W[n, k]) * 2^(Ws[n / 128, k / 128] - 127)
```

`x[M, K]` bf16, `W[N, K]` e4m3 codes (`u8`, row-major), `Ws[N/128, K/128]`
UE8M0 exponents (`u8`), `y[M, N]` bf16, fp32 accumulation. `K = 7168`,
`M = 1..8`, `N = 4096` or `36864`.

## Why it matters

DeepSeek-V3 ships FP8 weights with one scale per 128x128 block;
DeepSeek-V3.1 stores those scales as UE8M0 (power-of-two) exponents. At
decode each layer's projections are GEMVs over K = 7168: N = 4096 is a
shared expert's gate+up (2 x 2048), N = 36864 a dense layer's gate+up
(2 x 18432). M is the decode batch. The weights stream from DRAM once per
step, so this is the op that sets decode speed.

## Speed of light

`bytes = N*K (W) + N*K/16384 (Ws) + 2*M*K (x) + 2*M*N (y)`, judged against
the read curve (the output is tiny). `flops = 2*M*N*K`: at M = 8 and 1.5
TB/s that is 24 TFLOP/s, far under the FP8 tensor-core peak, so the op
stays memory bound if the math keeps up.

## Baseline

`baseline.cu`: one warp per output row, 8 rows per CTA; each lane loads 16
weight bytes per step (a warp covers 512 k), converts them with
`cvt.rn.f16x2.e4m3x2`, multiplies by the block scale, and does `M` fp32
dot products against x re-read from L1/L2; a shuffle reduction at the end.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| m1_n4096 | M=1, N=4096, K=7168 | 23.36 | 23.75 | 23.19 (read) | 99% | 1258 | 79% |
| m8_n4096 | M=8, N=4096, K=7168 | 72.50 | 73.43 | 23.29 (read) | 32% | 408 | 26% |
| m1_n36864 | M=1, N=36864, K=7168 | 180.40 | 180.93 | 174.37 (read) | 97% | 1465 | 92% |
| m8_n36864 | M=8, N=36864, K=7168 | 295.73 | 297.80 | 174.76 (read) | 59% | 896 | 56% |

Checks: 14 of 14 passed, every target shape included (1 on a sampled output; most bad elements in one check: output 3: 0), inputs reseeded with salt 1501351848. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

W is drawn in full at every shape, never as `fast` tiles: a tiled fill
repeats every few rows, and a kernel could read one tile and rebuild the
rest from L2. The 264 MB fill costs ~8 s on the host; the run sends its
sha256, so the worker's seed cache expands it once. The check shape is
M = 3, N = 384. Checks: `rtol = 0.01`, atol
0.003 (y is O(1)), scaled for `randn*1000` and `randn*0.001`; variants
also `neg`, `zeros`, `rand` (a mean shift).

## Ideas

- M = 8 runs at 32-59% of SOL: 8 fp32 dot products per decoded weight on
  the FMA pipe is the likely limit (check with NCU's pipe utilization).
  Use tensor cores: `mma.sync` m16n8k32 with e4m3 A and B (the x tile
  quantized on the fly, or kept bf16 through `m16n8k16` after an e4m3 ->
  f16 convert), weights as the A operand, the 8 tokens as N = 8. Block-scaled `mma.sync` (`kind::mxf8f6f4` with UE8M0
  scales) applies the scale in the instruction.
- M = 1: bytes in flight. Several 16-byte loads per lane issued before any
  math, `ld.global.nc.L1::no_allocate`, an L2 evict-first policy
  (`createpolicy` + `.L2::cache_hint`: sm_120a refuses `.L2::evict_first`
  on 128-bit loads). A TMA bulk copy of whole weight tiles into shared
  memory frees the registers.
- x is re-read by every CTA (N/8 CTAs x 14 KB x M): stage it in shared
  memory once per CTA, or give a CTA more rows.
- Split K when N / rows-per-CTA leaves SMs idle (N = 4096 at 8 rows per
  CTA is 512 CTAs: fine; 64 rows per CTA would not be).
