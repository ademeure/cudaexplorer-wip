# kbm_kimi_w4a16_gemv

## Problem

The batch-1 W4A16 GEMVs of KernelBench-Mega's Kimi-Linear decode block
(`02_kimi_linear_decode`), one launch each. A component of the megakernel.

```
x       [K]          bf16
w_q     [K/2, N]     u8     two 4-bit codes per byte along K, even k low
scales  [K/128, N]   bf16
zeros   [K/128, N]   bf16   integer zero-points 0..15
out     [N]          bf16 = x @ ((q - zeros) * scales)   (f32 accumulation)
```

The format is KernelBench-Hard 07's (`kbh07_w4a16_gemm`); each shape is a
distinct projection of the block, with its AWQ triple (`seed_patterns`
`u4_awq`, N(0, 0.02) like upstream's `QuantLinear.init_random`).

| Shape | K (in) | N (out) | Where | MB |
|---|---|---|---|---|
| kda_qkvg | 2304 | 4096 | KDA q, k, v, g (each) | 4.9 |
| kda_o | 4096 | 2304 | KDA o_proj | 4.9 |
| mla_q | 2304 | 6144 | MLA q: 32 x (128 + 64) | 7.4 |
| mla_kv_a | 2304 | 576 | MLA latent 512 + rope 64 | 0.7 |
| mla_kv_b | 512 | 8192 | MLA kv_b: 32 x (128 + 128) (*) | 2.2 |
| expert_up | 2304 | 1024 | an expert's gate or up | 1.2 |
| expert_down | 1024 | 2304 | an expert's down | 1.2 |

(*) Upstream's reference applies kv_b to the whole latent cache (ctx + 1
rows: a GEMM); a decode kernel that absorbs kv_b into the query and the
output instead reads it once per token. This shape is that one read of the
weight at M = 1, not the materialized cache projection.

## Why it matters

A decoded token of the block reads ~228 MB of these weights: 15 KDA
projections (q, k, v, g and o in each of 3 layers), 4 MLA ones and 108
expert ones (8 routed and 1 shared expert, 3 projections each, in each of
4 MoE layers). Each GEMV is small, so the launch and the ramp to full
bandwidth cost as much as the bytes. The megakernel (`kbm02_kimi_linear_decode`) fuses them all into one launch.

## Speed of light

`bytes = 2*K (x) + K*N/2 (codes) + 4*(K/128)*N (scales and zeros) + 2*N
(out)` on the read curve. Every shape moves under 8 MB, so the launch and
the ramp dominate: most are launch-bound (under two launch floors).

## Baseline

`baseline.cu`: `kbh07_w4a16_gemm`'s kernel at M = 1. A CTA owns 64
columns; its 1024 threads are 16 K-slices; a thread dequantizes one byte
into two weights per step, and the slices' sums are added in shared memory
in a fixed order. `N = 576` is only 9 CTAs.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| kda_qkvg | K=2304, M=1, N=4096 | 51.94 | 51.58 | 7.49 (read) | 14% | 97 | 6% |
| kda_o | K=4096, M=1, N=2304 | 52.82 | 53.35 | 7.49 (read) | 14% | 95 | 6% |
| mla_q | K=2304, M=1, N=6144 | 50.03 | 50.91 | 9.12 (read) | 18% | 151 | 9% |
| mla_kv_a | K=2304, M=1, N=576 | 52.08 | 52.79 | 4.03 (read) | 8% | 14 | 1% |
| mla_kv_b | K=512, M=1, N=8192 | 25.42 | 26.47 | 5.66 (read) | 22% | 88 | 6% |
| expert_up | K=2304, M=1, N=1024 | 52.05 | 51.86 | 5.00 (read) | 10% | 24 | 2% |
| expert_down | K=1024, M=1, N=2304 | 27.47 | 27.73 | 5.00 (read) | 18% | 46 | 3% |

Checks: 46 of 46 passed, every target shape included (0 on a sampled output; most bad elements in one check: output 4: 0), inputs reseeded with salt 1069481144. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

## Checks

On the args and on every variant at the check shapes (K = 512 with N =
200; the down projection; kv_a; and each target's own K and N): x x1e-3, x x64, and `frac_zeros`, the
same triples with fractional zero-points (`frac = true`), which a kernel
that rounds the zero-point fails. Tolerance 0.1, KernelBench-Hard 07's.

## KernelBench-Mega

Upstream: `benchmarks/mega/problems/02_kimi_linear_decode` at `a575863d`
of github.com/Infatoshi/kernelbench.com (MIT, Copyright (c) 2026 Elliot
Arledge; bench/NOTICE): the shapes come from its `Config` and the format
from its `QuantLinear`. KernelBench-Mega has no per-GEMV score; this task
is ours, a graded step toward the megakernel.

## Ideas

- More CTAs at small N: split K across CTAs with a deterministic reduce
  (a workspace and a last-CTA sum), or 32 columns per CTA.
- 16-byte loads of w_q along N, several groups in flight per thread.
- Dequantize two nibbles at once with the `(q | 0x4300)` bf16 trick and
  `__hfma2`; fold `-z * s` into one term per group.
- One launch for the four KDA projections (they share x): 4 x 4.9 MB.
