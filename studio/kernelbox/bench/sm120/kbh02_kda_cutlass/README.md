# kbh02_kda_cutlass

A holdout task (`holdout = true`): kept out of the agent guides and the
suite index. No guide covers this algorithm, so it measures how a climb
handles a new one.

## Problem

KernelBench-Hard problem `02_kda_cutlass`: the forward pass of Kimi Delta
Attention (KDA, Kimi Linear's gated delta rule), no initial or final
state. K = V = 128.

```
q, k, v   [B, T, H, 128]   bf16
g         [B, T, H, 128]   f32    log decay per key channel
beta      [B, T, H]        bf16   in (0, 1)
per (b, h), S[128, 128] = 0, for t = 0..T-1:
  S = S * exp(g_t)[:, None]
  S = S + beta_t k_t (v_t - k_t^T S)
  o_t = (q_t / sqrt(128))^T S                       o: bf16
```

Upstream's reference is FLA's chunked form (chunks of 64, a triangular
solve inside each chunk, then a recurrence over the chunks); the token
recurrence above computes the same output.

## Why it matters

KDA is the linear-attention layer of Kimi Linear: three of every four
layers. Training and prefill run it chunked, so most of the work becomes
small dense matrix products; the recurrence between chunks stays serial.

## Speed of light

`bytes = 6*B*T*H*128 (q, k, v) + 4*B*T*H*128 (g) + 2*B*T*H (beta) +
2*B*T*H*128 (o)` on the copy curve; the flops (the chunked form's
`4*B*T*H*(128*128 + 2*64*128)`, bf16 `mma.sync`) never bind. The SOL is a
lower bound that ignores the serial chain: 16 to 64 chunk steps per
(batch, head), and `B*H` is only 8 to 16.

| Shape | B | T | H | MB |
|---|---|---|---|---|
| b2_t1024_h8 | 2 | 1024 | 8 | 25.2 |
| b2_t2048_h8 | 2 | 2048 | 8 | 50.4 |
| b1_t4096_h8 | 1 | 4096 | 8 | 50.4 |
| b1_t2048_h4 | 1 | 2048 | 4 | 12.6 |

## Baseline

`baseline.cu`: the token recurrence, exact. One warp per (batch, head,
value column): the lanes hold the column's 128 rows of S in registers, 4
each, so both sums over k are warp shuffles. The next token's inputs load
during this token's math. Every warp walks all T tokens in order, so the
time is T dependent steps.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| b2_t1024_h8 | B=2, H=8, T=1024 | 523.17 | 525.33 | 12.69 (copy) | 2% | 48 | 3% |
| b2_t2048_h8 | B=2, H=8, T=2048 | 1031.41 | 1032.34 | 22.03 (copy) | 2% | 49 | 3% |
| b1_t4096_h8 | B=1, H=8, T=4096 | 2069.38 | 2113.34 | 22.03 (copy) | 1% | 24 | 2% |
| b1_t2048_h4 | B=1, H=4, T=2048 | 1035.12 | 1036.76 | 8.38 (copy) | 1% | 12 | 1% |

Checks: 16 of 16 passed, every target shape included (4 on a sampled output; most bad elements in one check: output 5: 0), inputs reseeded with salt 1282481188. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

## Checks

On the args and on every variant at the check shapes (4 and 10 chunks):
q, k and v x1e-2 and x2 of their 0.1 (KernelBench-Hard's numeric stress,
at its tolerances), and `long_memory`, KernelBench-Hard's property case
built on the host (`ref.py:long_memory`): k a +-0.04 sign pattern, q zero
then x8-10, v x8-10 then zero, a constant decay and beta. The output after
the split depends on what the prefix wrote, through every chunk boundary;
seven upstream cells overflowed there (1e5 to 1e24) and were withdrawn.
The relative tolerance is upstream's 0.05; its 0.05 absolute term is above
every output at these input scales (|o| <= ~0.015), so a kernel writing
zeros would pass. Here atol sits under the outputs' median: 1e-4 (1e-10
and 1e-3 for the x1e-2 and x2 inputs).

## KernelBench-Hard

Upstream: `benchmarks/hard/problems-rtxpro6000/02_kda_cutlass` at
`a575863d` of github.com/Infatoshi/kernelbench.com (MIT, Copyright (c) 2026
Elliot Arledge; bench/NOTICE); its reference follows FLA's `naive.py`
(MIT, fla-org/flash-linear-attention). The shapes, input scales and the
long-memory case are upstream's; the reference is the token recurrence in
numpy, and beta is uniform in [0, 1) where upstream draws sigmoid(randn).
KernelBench-Hard grades this problem against its bf16 peak, where every
shape is bytes-bound on our roofs; its best cell, 0.051, is about 15% of
our SOL (`convert.py kbh --problem 02_kda_cutlass`).
