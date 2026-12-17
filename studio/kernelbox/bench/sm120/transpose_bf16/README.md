# transpose_bf16

## Problem

`y[c, r] = x[r, c]` for a bf16 matrix `x[R, C]`.

## Why it matters

The calibration task: a pure data-movement kernel with the same bytes as
the copy. A baseline that sits at the copy curve says the timer, the L2
preparation and the SOL curve agree; an agent's result above the curve is
a harness question before it is a win. Transposes also appear in real
pipelines (a K-major weight re-layout, a [tokens, hidden] to [hidden,
tokens] activation for a GEMM that wants the other major).

## Speed of light

`bytes = 4*R*C`; judged against the matched copy.

## Baseline

`baseline.cu`: the classic tiled transpose. 32x32 tiles in shared memory
(padded against bank conflicts), a 32x8 thread block moving 4 rows per
thread, 2-byte loads and stores (64 contiguous bytes per warp access).

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of copy |
|---|---|---|---|---|---|---|---|
| r1024_c1024 | R=1024, C=1024 | 4.91 | 4.93 | 5.57 (copy) | 113% | 854 | 57% |
| r8192_c8192 | R=8192, C=8192 | 134.10 | 135.14 | 127.90 (copy) | 95% | 2002 | 133% |
| r16384_c7168 | R=16384, C=7168 | 266.46 | 269.07 | 265.39 (copy) | 100% | 1763 | 118% |

Checks: 9 of 9 passed, every target shape included (5 on a sampled output; most bad elements in one check: output 1: 0), inputs reseeded with salt 903839294. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

The baseline sits at 95-100% of the copy curve for the large shapes: L2
merges the 64-byte warp accesses into full lines. So this task measures
the frame, not an agent. At 1024 x 1024 (4 MB moved) the medians sit on
the timer's ~2 us grid, and 112% of SOL is that grid, not a win. Checks
are exact.

## Ideas

- 16-byte accesses: 64x64 tiles, bf16x2 packing through `prmt` or a
  shared-memory swizzle, `ld.global.v4`.
- TMA: a tiled tensor-map load of a 64x64 tile and a store of its
  transpose (swizzled shared memory), one thread issuing both.
