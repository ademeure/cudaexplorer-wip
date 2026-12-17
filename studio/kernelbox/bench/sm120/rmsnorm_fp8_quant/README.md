# rmsnorm_fp8_quant

## Problem

For each token row `x[t, :]` of `x[T, D]` (bf16) and a weight `w[D]`
(bf16), all in fp32:

```
rstd     = 1 / sqrt(mean(x^2) + eps)
y        = x * rstd * w
scale[t] = max(max|y| / 448, 1 / (448 * 512))
q[t, :]  = e4m3(y / scale[t])        round to nearest even, saturate at 448
```

Outputs: `q[T, D]` as e4m3 codes (`u8`) and `scale[T]` (f32). `D = 7168`.

## Why it matters

The input layernorm of every DeepSeek-V3 layer (hidden size 7168) feeds FP8
GEMMs, so serving engines fuse the norm with the per-token activation
quantization (vLLM's `rms_norm_dynamic_per_token_quant`). T = 1..64 is
decode, 4096-32768 is prefill.

## Speed of light

`bytes = 2*T*D (x) + T*D (q) + 4*T (scale) + 2*D (w)`; judged against the
matched copy. At T = 32768 that is 705 MB and DRAM bound; at T = 1 the
whole op is one row, 22 KB, and the launch and one CTA's latency set the
floor (the copy curve's 2.9 us).

## Baseline

`baseline.cu` is vLLM's three-pass shape: one 256-thread CTA per token,
16-byte loads; pass 1 sums squares, pass 2 finds the amax (re-reading x and
w), pass 3 quantizes (a third read), with a shared-memory block reduction
after passes 1 and 2.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| t1 | T=1, D=7168 | 6.99 | 6.97 | 2.91 (copy) | 42% | 5 | 0% |
| t64 | T=64, D=7168 | 6.99 | 6.92 | 3.99 (copy) | 57% | 199 | 12% |
| t4096 | T=4096, D=7168 | 47.94 | 48.09 | 36.54 (copy) | 76% | 1838 | 115% |
| t32768 | T=32768, D=7168 | 441.17 | 441.94 | 425.70 (copy) | 96% | 1598 | 100% |

Checks: 15 of 15 passed, every target shape included (5 on a sampled output; most bad elements in one check: output 2: 83, output 3: 0), inputs reseeded with salt 389320224. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

Checks: e4m3 codes match exactly except at most 0.1% one code off (a tie
the kernel's fp32 rounds the other way: 32 of 458752 at T = 64); the scale
to 1e-4. Variants: `randn*1000`, `randn*0.001`, `neg`, `zeros` (scale
floor, all codes 0 or 0x80), `zeros+eps`, `abs`.

## Ideas

- One pass: keep the row in registers (D/8 threads, two 16-byte loads
  each) and reduce the sum of squares and max|x*w| in ONE block reduction;
  `max|y| = rstd * max|x*w|` exactly for a positive rstd.
- Mid T (4096): the gap to the copy is re-reads and barriers. `__ldcs` /
  `__stcs` (evict-first) on x and q, fewer rows in flight per SM hurt.
- T = 1-64: the latency chain (load, two block reductions, a divide with
  its slow path, store) is the time. Use `rsqrtf` and `__frcp_rn`, a
  cluster or several CTAs per row for T = 1, and PDL (programmatic
  dependent launch) to overlap the prologue with the previous kernel.
- An earlier search over kernel shapes got a one-pass kernel to
  within 1% of the matched copy at T = 32768 and 1.2-1.7x faster than the
  three-pass shape at T <= 64.
