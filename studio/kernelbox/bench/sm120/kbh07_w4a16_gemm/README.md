# kbh07_w4a16_gemm

## Problem

KernelBench-Hard problem `07_w4a16_gemm`: a weight-only quantized GEMM,
AWQ/GPTQ style.

```
x       [M, K]       bf16
w_q     [K/2, N]     u8     two 4-bit codes per byte along K, even k low
scales  [K/128, N]   bf16
zeros   [K/128, N]   bf16   zero-points (integers 0..15 on the args)
W[k, n] = (q[k, n] - zeros[k/128, n]) * scales[k/128, n]
out     [M, N]       bf16 = x @ W   (f32 accumulation)
```

The three weight buffers are one AWQ triple (`seed_patterns` `u4_awq`,
`u4_awq_scales`, `u4_awq_zeros`): a hidden N(0, 0.02) weight, quantized
per group of 128 k by min and max, KernelBench-Hard's scheme.

## Why it matters

Batch-1 decode of a 4-bit model reads every weight once per token: the
weight stream is the time, and the unpack and dequantize must keep up with
it. `N = 12288, K = 4096` is a Llama-style fused qkv or up projection;
`M = 16` is speculative decoding; `M = 256` a prefill chunk, where the
bf16 tensor cores, not the bytes, are the limit.

## Speed of light

`bytes = 2*M*K (x) + K*N/2 (codes) + 4*(K/128)*N (scales and zeros) +
2*M*N (out)` on the read curve, and `flops = 2*M*N*K` on the measured bf16
`mma.sync` peak: the longer one is the SOL. M = 256 is flop-bound (55 us
against 16 us of bytes); the others are bytes-bound.

| Shape | M | N | K | MB |
|---|---|---|---|---|
| m1_n12288 | 1 | 12288 | 4096 | 26.8 |
| m32_n12288 | 32 | 12288 | 4096 | 27.8 |
| m256_n12288 | 256 | 12288 | 4096 | 35.1 |
| m1_n4096 | 1 | 4096 | 4096 | 8.9 |
| m16_n14336 | 16 | 14336 | 4096 | 31.8 |

## Baseline

`baseline.cu`: CUDA cores only. A CTA owns 64 columns and 8 rows of x; its
1024 threads are 16 K-slices by 64 columns. A thread walks every 16th
group of 128 k for its column: one byte load gives two weights, dequantized in
f32 and multiplied into its 8 rows (x read from global memory, one address
per warp). The 16 slices' sums are added in shared memory in a fixed order.
M = 256 re-reads the weights 32 times (from L2) and does all its FLOPs on
FFMA.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| m1_n12288 | K=4096, M=1, N=12288 | 99.18 | 101.56 | 21.52 (read) | 22% | 270 | 17% |
| m32_n12288 | K=4096, M=32, N=12288 | 213.70 | 217.11 | 22.17 (read) | 10% | 130 | 8% |
| m256_n12288 | K=4096, M=256, N=12288 | 1332.06 | 1335.66 | 55.53 (bf16_tc) | 4% | 26 | 2% |
| m1_n4096 | K=4096, M=1, N=4096 | 52.05 | 53.11 | 10.03 (read) | 19% | 172 | 11% |
| m16_n14336 | K=4096, M=16, N=14336 | 135.06 | 137.36 | 24.73 (read) | 18% | 235 | 15% |

Checks: 35 of 35 passed, every target shape included (3 on a sampled output; most bad elements in one check: output 4: 0), inputs reseeded with salt 301724735. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

## Checks

On the args and on every variant at the check shapes (M = 3 with N = 200,
not a multiple of 64; M = 17 across row tiles; the 4096 x 4096 decode;
the decode targets' N = 12288 at M = 1 and 14336 at M = 16):
the activations x1e-3 and x64 (KernelBench-Hard's numeric stress, at its
tolerances), negated, and `frac_zeros`: the same triple with fractional
zero-points (`frac = true`). With integer zero-points a kernel that rounds
the zero-point (or stores it as an integer) still passes; with fractional
ones it does not: the baseline with `rintf` on its zero-point passed every
other check and failed `frac_zeros` at K = 1024 and 4096 (RTX PRO 6000,
2026-10-01). Tolerances are upstream's: 0.1 absolute and relative.

## KernelBench-Hard

Upstream: `benchmarks/hard/problems-rtxpro6000/07_w4a16_gemm` at
`a575863d` of github.com/Infatoshi/kernelbench.com (MIT, Copyright (c) 2026
Elliot Arledge; bench/NOTICE). The shapes, the quantization scheme and the
tolerances are upstream's; the reference is rewritten in numpy, and the
weights come from our seeded generator, not upstream's fixed torch seed.
One difference: our codes are computed from the bf16-rounded scale and
zero-point, so `(q - z) * s` is exactly the weight the quantizer meant;
upstream computes them from the f32 values and rounds after. KernelBench-
Hard grades this problem in its memory regime (1800 GB/s), which cannot
credit M = 256's flop bound; its best cell, 0.373, is about 66% of our SOL
(`convert.py kbh --problem 07_w4a16_gemm`).

## Ideas

- Decode (M <= 16): more bytes in flight per thread (16-byte loads of
  w_q along N, several groups ahead), and enough CTAs: N/64 is 192 CTAs at
  N = 12288 and only 64 at N = 4096; split K across CTAs with a
  deterministic reduce.
- Dequantize with integer tricks: `(q | 0x4300) as bf16 - (128 + z)` per
  nibble pair (the lop3 trick), then `__hfma2` on bf16x2.
- M = 32 and 256: `mma.sync` bf16 `m16n8k16` with the weights dequantized
  into registers (Marlin's layout), x tiles in shared memory.
- Fold `-z * s` into a per-group bias: `sum(x*q)*s - z*s*sum(x)`.
