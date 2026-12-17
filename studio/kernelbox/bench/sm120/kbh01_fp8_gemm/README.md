# kbh01_fp8_gemm

## Problem

KernelBench-Hard problem `01_fp8_gemm`: an FP8 e4m3 GEMM with a
per-output-channel weight scale.

```
x        [M, K]   e4m3 codes, raw values (no scale)
w        [N, K]   e4m3 codes, K contiguous: an N(0, 0.02) weight divided
                  by its row's scale
w_scale  [N]      f32, rowmax / 448
y[m, n] = (sum_k x[m, k] w[n, k]) * w_scale[n]          bf16
```

`w` and `w_scale` are one `e4m3_f32_randn` pair with `group = K` (one
scale per row, KernelBench-Hard's rule). `x` is `e4m3_randn` at scale 1,
N(0, 2.3): the spread of KernelBench-Hard's uniform [-4, 4), but with
tails (about 8% of the codes lie past 4).

## Why it matters

FP8 weights with a per-channel scale is how most FP8 checkpoints ship
(vLLM's `Fp8LinearMethod`). `K = 4127` is prime: a row of codes is not
16-byte aligned, which breaks the vector loads and the tile shapes a
kernel tuned for multiples of 128 assumes. `M = 32` is a decode batch,
where the weight read is the time.

## Speed of light

`flops = 2*M*N*K` on the measured e4m3 `mma.sync` peak, and `bytes =
M*K + N*K + 2*M*N + 4*N` on the read curve; the longer one is the SOL.
Three shapes are flop-bound; `M = 32` is bytes-bound (68 MB).

| Shape | M | N | K | SOL limit |
|---|---|---|---|---|
| m4096_n4096_k4096 | 4096 | 4096 | 4096 | fp8_tc |
| m4096_n4096_k4127 | 4096 | 4096 | 4127 | fp8_tc |
| m32_n8192_k8192 | 32 | 8192 | 8192 | read |
| m4096_n14336_k4096 | 4096 | 14336 | 4096 | fp8_tc |

## Baseline

`baseline.cu`: `fp8_gemm_blockscale`'s kernel without its block scales. A
128x128 CTA tile, 8 warps of 64x32, k blocks of 128: the CTA copies A and
B into padded shared memory, then each warp runs 4 x (4 x 4)
`mma.sync.m16n8k32.e4m3` into f32. When K is a multiple of 16 and the tile
is whole the copy is 16-byte words; otherwise (K = 4127, and the edges of
M = 32) it copies byte by byte with zeros past the matrix, which is why
K = 4127 runs five times slower. No pipelining. The epilogue multiplies
each column by its scale.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| m4096_n4096_k4096 | K=4096, M=4096, N=4096 | 284.56 | 287.40 | 148.09 (fp8_tc) | 52% | 236 | 15% |
| m4096_n4096_k4127 | K=4127, M=4096, N=4096 | 1363.58 | 1368.20 | 149.21 (fp8_tc) | 11% | 49 | 3% |
| m32_n8192_k8192 | K=8192, M=32, N=8192 | 279.55 | 282.73 | 47.83 (read) | 17% | 243 | 15% |
| m4096_n14336_k4096 | K=4096, M=4096, N=14336 | 861.82 | 868.49 | 518.31 (fp8_tc) | 60% | 224 | 14% |

Checks: 28 of 28 passed, every target shape included (7 on a sampled output; most bad elements in one check: output 3: 0), inputs reseeded with salt 1955086396. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

## Checks

On the args and on every variant at the check shapes (M = 40, N = 136,
K = 300: a tail in every dimension; the prime K = 4127; a whole aligned
tile; the decode M = 32 with K = 1040 (a multiple of 16, not of 128) and
N = 250; 1024 x 1024 at K = 4096, 64 tiles whose 2 MB output is compared
in full, where a target's output is sampled): KernelBench-Hard's numeric
stress at its tolerances, as code fills of their own: `small_x` (x x1e-3:
mostly e4m3 subnormals and zeros), `large_x` (x x64: N(0, 147), so about
0.3% of the codes saturate at 448, which upstream's x64 of [-4, 4) never
reaches) and `small_w` (the weight codes x1e-2: N(0, 1) codes, about 1%
of them subnormal, under the same scales). Tolerance 0.2, upstream's.

## KernelBench-Hard

Upstream: `benchmarks/hard/problems-rtxpro6000/01_fp8_gemm` at `a575863d`
of github.com/Infatoshi/kernelbench.com (MIT, Copyright (c) 2026 Elliot
Arledge; bench/NOTICE). The shapes, the weight scheme and the tolerances
are upstream's; the reference is rewritten in numpy, and x is drawn N(0,
2.3) where upstream draws uniform [-4, 4) (the same spread, with tails). KernelBench-Hard grades every
shape against its 1000 TFLOP/s FP8 peak, so the bytes-bound `M = 32`
shape caps near 0.09 there. `convert.py kbh --problem 01_fp8_gemm` sets
this baseline beside its best cell (0.409, about 79% of our SOL).

## Ideas

- Pipeline: `cp.async` (or TMA) double buffering, so loads overlap the
  `mma.sync` stream.
- K = 4127: copy the aligned body with 4-byte or 16-byte words from an
  aligned start and only the edges by bytes; or pad K in shared memory.
- `ldmatrix` for the fragments; a 128x256 tile or more warps per CTA.
- M = 32: a split-K GEMV-like kernel that streams the 67 MB of weights
  once, with a deterministic reduce.
