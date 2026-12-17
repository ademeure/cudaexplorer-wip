# kbm_mla_decode

## Problem

One MLA (multi-head latent attention) layer of KernelBench-Mega's
Kimi-Linear block (`02_kimi_linear_decode`) decoding one token over its
latent cache: upstream's `MLA.step`, without the block's RMSNorm and
residual. A component of the megakernel (`kbm02_kimi_linear_decode`).

```
x        [2304]               bf16    the RMS-normed hidden (N(0, 1))
w_q, scales, zeros            W4A16   q_proj (2304 -> 32 x 192) | kv_a (2304 -> 576): N = 6720
kvb_w_q, kvb_scales, kvb_zeros  W4A16 kv_b (512 -> 32 x (128 + 128))
o_w_q, o_scales, o_zeros      W4A16   o_proj (4096 -> 2304)
cache    [ctx + 1, 576]       bf16    in-out: per row c_kv[512] | k_rope[64]; N(0, 0.1)
o        [2304]               bf16    out
ws                            f32     the kernel's workspace (never checked)
ctx                           i32     history rows; the new token is at position ctx
```

Per step, every projection rounded to bf16 as upstream's `QuantLinear`
does:

```
q = x @ Wq [32, 192];  kv = x @ Wkv_a [576]
cache[ctx] = [kv[:512], bf16(rope(kv[512:], ctx))]
q_rope = bf16(rope(q[:, 128:], ctx))
k_nope | v = bf16(cache[:, :512] @ Wkv_b)              [ctx + 1, 32, 128 + 128]
s[l, h] = (q[h, :128] . k_nope[l, h] + q_rope[h] . cache[l, 512:]) / sqrt(192)
o = bf16(bf16(sum_l softmax_l(s)[l, h] v[l, h]) @ Wo)
```

RoPE (theta 1e4, 64 dims) rotates interleaved pairs (2i, 2i + 1) by `ctx *
theta^(-2i/64)`, angles and cos/sin in f32 as upstream's. The reference
applies kv_b to the whole cache, as upstream's does; a kernel may absorb
it (`q_nope . W_kb^T` against the latent rows, then `W_vb` on the
softmax-weighted latent sum), which reads kv_b once instead of
materializing ctx x 8192 values: the check is on the outputs.

The cache is one buffer of `[c_kv | k_rope]` rows rather than upstream's
two (`c_kv [ctx, 512]`, `k_rope [ctx, 64]`): the worker takes 16 buffers
an item, and a cache too big to bring back is checked on a sample, which
adds two (`launch_plan.WORKER_MAX_BUFFERS`). Its capacity is ctx + 1 rows:
the step appends row ctx.

## Why it matters

The block's one full-attention layer: its cache grows with the context,
so at 16k tokens the cache (19 MB) outweighs the layer's weights (15.5
MB). Absorbing kv_b is what makes the latent cache cheap to read; without
it, a step multiplies the whole cache by a 512 x 8192 matrix.

## Speed of light

`bytes` = the weights (7.7 + 0.5 MB of q | kv_a, 2.1 + 0.1 MB of kv_b, 4.7
+ 0.3 MB of o_proj: codes, then scales and zeros), x, and the ctx history
rows read (1152 B a row), all `streamed`; the new row and o `written`:
17.8, 24.9 and 34.3 MB at ctx 2048, 8192 and 16384, on the read curve.
FLOPs (the absorbed form: 4 x (ctx + 1) x 32 x 576 for the scores and the
latent sum, plus the projections) stay far below the f32 peak.

## Baseline

`baseline.cu`: one cooperative launch, `2 * num_sms` CTAs of 256 threads,
six phases split by `grid.sync()`: q | kv_a as partial sums over three
K-chunks; the new cache row, RoPE, and `q_lat[h] = W_kb[h] q_nope[h]` (512
per head, a warp-reduced GEMV over kv_b's k_nope columns); per (256 cache
rows, 8 heads) the scores, the chunk's max and exp-sum and its latent
sum; per head the chunks merged and `W_vb[h]` applied; o_proj as partial
sums; then o. Every sum has one owner and a fixed order (deterministic).

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| ctx2048 | ctx=2048 | 119.62 | 120.44 | 15.81 (read) | 13% | 149 | 9% |
| ctx8192 | ctx=8192 | 129.87 | 131.62 | 20.34 (read) | 16% | 192 | 12% |
| ctx16384 | ctx=16384 | 200.54 | 202.44 | 26.37 (read) | 13% | 171 | 11% |

Checks: 18 of 18 passed, every target shape included (5 on a sampled output; most bad elements in one check: output 11: 0, output 10: 0), inputs reseeded with salt 189148926. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

## Checks

On the args and on every variant at ctx 0 (the first token: the softmax
has one row), 300 and 1029 (no multiple of a 256-row chunk): x x8,
`big_cache` (the cache at std 1, 10x upstream's), and `frac_zeros` (all
three triples with fractional zero-points, which a kernel that rounds
them fails).

- **o: cosine >= 0.9995 and |o| / |want| in [0.98, 1.02].** o's honest
  error scales with its size, which falls with ctx (median 0.36 at ctx 0,
  3e-4 at ctx 16384), so no one element-wise atol fits every shape. The
  emulations reached 1 - cos 1.4e-5 (x8: 7e-5) and a norm ratio within
  0.9997..1.0002. An all-zero, wrong-scale or one-wrong-head o fails
  (upstream's bound is cosine 0.98).
- **cache: element by element, 0.012 + 2% (x8: 0.06).** The emulations'
  worst was 5.7e-3 (x8: 0.03), its median 0.067: the new row (a bf16
  projection, moved by the weight rounding) close, the history unchanged.

The emulated kernels absorb kv_b (no bf16 rounding of k_nope and v).
The reference dequantizes like upstream, `bf16(bf16(code - zero) *
scale)`; a kernel that dequantizes exactly (in f32) is just as right, and
the tolerances admit both: they come from float32 emulations of both
kinds of kernel (other summation order, bf16 at upstream's other points)
against the float64 reference, three salts on every check shape and
variant. Each atol is about twice the emulations' worst and under the
output's median |value| at the target, so an all-zero or wrong-scale
output fails; that is stricter than upstream's cosine >= 0.98, which a
wrong state element or cache row barely moves.

## KernelBench-Mega

Upstream: `benchmarks/mega/problems/02_kimi_linear_decode` at `a575863d`
of github.com/Infatoshi/kernelbench.com (MIT, Copyright (c) 2026 Elliot
Arledge; bench/NOTICE): the math, shapes, weights and cache distribution
come from its `MLA`, `_apply_rope`, `QuantLinear` and `init_state`, and
the context sweep from its `shapes.py`; x is N(0, 1), what upstream's
RMSNorm (weight ones) hands the layer. Upstream checks the cache by
cosine >= 0.98 inside the whole block's step (one appended row barely
moves it); it has no per-layer score. This task is ours, a graded step
toward the megakernel.

## Ideas

- Split the cache over every SM: a chunk per CTA with all 32 heads at
  once (the latent row is shared by every head), so each row is read
  once, and merge the chunks with one more pass.
- Keep q_lat (32 x 512 f32) in shared memory or registers across the
  chunk loop; bf16x2 math for the scores.
- Start the weight streams early: o_proj and kv_b do not depend on the
  cache; prefetch them into L2 while the scores run.
- One CTA per output tile over the whole K for q | kv_a (52 tiles of 128):
  no partial sums to write and re-read.
