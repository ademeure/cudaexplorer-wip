# softmax_vocab

## Problem

`y[t, :] = softmax(x[t, :])` over rows of `V = 151936` bf16 logits,
computed in fp32, written as bf16. `T` rows.

## Why it matters

Sampling turns the logits over the vocabulary into probabilities for every
decoded token: Qwen3 has 151936 entries. At decode `T` is the batch
(1-512), so a whole op is a few long rows, the case a one-CTA-per-row
softmax handles worst.

## Speed of light

`bytes = 4*T*V` (read x, write y); judged against the matched copy. One row
is 304 KB in and 304 KB out.

## Baseline

`baseline.cu`: one 1024-thread CTA per row, three passes over the row in
global memory (max, sum of `exp`, write), 16-byte accesses, warp shuffles
and a shared-memory step per reduction. The shape of PyTorch's softmax for
a large last dimension.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| t1 | T=1, V=151936 | 21.25 | 20.56 | 3.00 (copy) | 14% | 29 | 2% |
| t32 | T=32, V=151936 | 25.42 | 26.04 | 10.73 (copy) | 42% | 765 | 48% |
| t512 | T=512, V=151936 | 189.35 | 190.16 | 157.08 (copy) | 83% | 1643 | 103% |

Checks: 12 of 12 passed, every target shape included (5 on a sampled output; most bad elements in one check: output 1: 0), inputs reseeded with salt 556778423. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

Checks: `rtol = 0.01` (bf16 output rounding, 2^-9, plus fp32 `exp`), atol
1e-9. Variants: `randn*1000` (one-hot rows: the max subtraction matters),
`randn*0.001`, `neg`, `zeros` (uniform 1/V), `abs*30`.

## Ideas

- T = 1 is one SM's job: split the row across CTAs (a cluster with DSMEM
  to exchange the partial max and sum, or a two-kernel split with an
  online max/sum) so all 188 SMs read.
- Online softmax: one pass for max and sum together (rescale the running
  sum when the max grows), then the write pass: 2 reads become 1 when the
  row stays in registers or shared memory (304 KB per row does not fit one
  SM; a cluster of 4-8 does).
- `ex2.approx` with the log2(e) scale folded in; bf16x2 packing on the
  store.
- Large T: the row is re-read from L2 in passes 2 and 3; keep it on chip
  or stream with evict-first hints.
