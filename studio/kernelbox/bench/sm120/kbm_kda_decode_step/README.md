# kbm_kda_decode_step

## Problem

One KDA (Kimi Delta Attention) layer of KernelBench-Mega's Kimi-Linear
block (`02_kimi_linear_decode`) decoding one token: upstream's `KDA.step`,
without the block's RMSNorm and residual. A component of the megakernel
(`kbm02_kimi_linear_decode`).

```
x        [2304]                bf16   the RMS-normed hidden (N(0, 1))
w_q, scales, zeros             W4A16  q | k | v | g projections, 2304 -> 4 x 4096
beta_w   [2304, 32]            bf16   N(0, 0.02)
conv_w   [3, 4096, 4]          bf16   short-conv taps of q, k, v; N(0, 0.1)
o_w_q, o_scales, o_zeros       W4A16  o_proj, 4096 -> 2304
S        [32, 128, 128]  f32   in-out  the recurrent state; N(0, 0.05)
conv     [3, 3, 4096]    bf16  in-out  the conv windows (q, k, v; oldest row first); N(0, 0.1)
o        [2304]                bf16   out
ws                             f32    the kernel's workspace (never checked)
```

Per step, with every projection rounded to bf16 as upstream's
`QuantLinear` does:

```
q, k, v, g = x @ Wq, x @ Wk, x @ Wv, x @ Wg               (bf16)
conv[i] <- [conv[i][1], conv[i][2], q|k|v]                (the window shifts)
q, k, v = bf16(silu(sum_t window[t] * conv_w[i][:, t]))   (4 taps; q also * 128^-0.5)
g = -softplus(g);  beta = sigmoid(bf16(x @ beta_w))       (per head)
S = S * exp(g)[:, :, None]
S += beta[h] k[h, i] (v[h, j] - sum_i' S[h, i', j] k[h, i'])
o = bf16(bf16(sum_i S[h, i, j] q[h, i]) @ Wo)
```

The four input projections are one AWQ triple of N = 16384 (columns
[0, 4096) q, then k, v and g): AWQ quantizes each column on its own, so a
stack along N is exactly four triples (`seed_patterns` `u4_awq`, N(0,
0.02) like upstream's `QuantLinear.init_random`). The reference
dequantizes like upstream, `bf16(bf16(code - zero) * scale)`; exact f32
dequantization is just as right (Checks).

## Why it matters

Three of the block's four layers are KDA. A decode step reads 25 MB of
their weights and 4 MB of state per layer; the state update is a rank-1
delta rule per head, cheap next to the weight stream but a serial
dependency (q, k, v and g must all be projected before S moves). Linear
attention keeps the state fixed-size however long the context.

## Speed of light

`bytes` = the weights (18.9 MB of qkvg codes, 1.2 MB of their scales and
zeros, 4.7 + 0.3 MB of o_proj, 0.15 MB of beta_w, 0.1 MB of conv_w), x,
and S and the windows read (2.1 MB) and written (2.1 MB): 29.7 MB, split
into `streamed` (every read) and `written` (S, the windows, o), so it is
priced on the read curve (writes are 7% of the traffic). FLOPs (2.4 x
0.1 GFLOP) are far below any peak.

## Baseline

`baseline.cu`: one cooperative launch, `2 * num_sms` CTAs of 256 threads,
four phases split by `grid.sync()`: the q|k|v|g projections and beta as
partial sums over three K-chunks (a W4A16 tile is 128 columns; 8 warps
split the chunk's k-pairs, a lane owns 4 columns); per (head, 32 v-columns)
the conv, decay and delta-rule update of its slice of S; o_proj as partial
sums over eight K-chunks, with the windows shifting beside it; then o.
Every sum has one owner and a fixed order, so the bytes are deterministic.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| step |  | 45.89 | 46.38 | 23.37 (read) | 51% | 646 | 40% |

Checks: 6 of 6 passed, every target shape included (1 on a sampled output; most bad elements in one check: output 11: 0, output 9: 0, output 10: 0), inputs reseeded with salt 1869072576. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

## Checks

On the args and on every variant at `check_step`: x x8, `big_state` (S
drawn at std 1, 20x upstream's), and `frac_zeros` (both triples with
fractional zero-points, which a kernel that rounds them fails). Each
output element by element:

| Output | Tolerance | Emulations' worst | Median at the target |
|---|---|---|---|
| o | 5e-5 + 2% (x8: 4e-3; `big_state`: 1e-3) | 2.5e-5 (x8: 1.6e-3; `big_state` 4.3e-4) | 1.1e-3 |
| S | 2e-3 + 2% (x8: 0.035) | 9.4e-4 (x8: 0.017) | 0.015 |
| conv | 0.012 + 2% (x8: 0.07) | 5.6e-3 (x8: 0.035) | 0.1 |

The windows' new row is a bf16 projection, which the two weight roundings
move by a few bf16 steps.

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
Arledge; bench/NOTICE): the math, shapes, weights and state
distributions come from its `KDA`, `QuantLinear` and `init_state`; x is
N(0, 1), what upstream's RMSNorm (weight ones) hands the layer. Upstream
checks S of layer 0 by cosine >= 0.98 inside the whole block's step; it
has no per-layer score. This task is ours, a graded step toward the
megakernel.

## Ideas

- Fuse the reduction: one CTA per output tile over the whole K (no
  partials) where the tile count fills the GPU; split K only for o_proj.
- 16-byte loads of codes, several groups in flight per warp; dequantize
  two nibbles at once with the `(q | 0x4300)` bf16 trick.
- Overlap: start o_proj's weight stream (prefetch into L2 or shared
  memory) while S is updated.
- S is 2 MB f32: keep each head's slice in registers across the decay,
  the prediction and the update (one read, one write).
