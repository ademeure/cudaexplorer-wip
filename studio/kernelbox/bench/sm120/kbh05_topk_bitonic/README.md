# kbh05_topk_bitonic

## Problem

KernelBench-Hard problem `05_topk_bitonic`: `torch.topk(x, k, dim=-1,
largest=True, sorted=True)` over an f32 matrix `x[B, N]`.

```
vals[b, :] = the K largest x[b, :], descending        (f32)
idx[b, :]  = their positions in the row               (i64)
```

The indices pass when they are distinct within a row, inside `[0, N)`,
and gather the reference's values (`[task.check.compare] idx = { kind =
"topk_gather" }`). That is KernelBench-Hard's own rule: under ties any
valid index set passes. The reference breaks ties to the lower index.

## Why it matters

Sampling takes a top-k over the vocabulary at every decode step (`B = 1`,
`N = 131072`, Llama-3's ~128k vocabulary). Batched top-k picks the
attention tokens a sparse-attention indexer keeps, and `K = 1` is an
argmax. `N = 12000` is not a power of two, which a bitonic network has to
pad.

## Speed of light

`bytes = 4*B*N (x) + 12*B*K (values and indices)`, judged against the read
curve. Every shape moves at most 2.1 MB, so every shape is launch-bound:
on the RTX PRO 6000 (188 SMs) where `sol.json` and the result below were
measured, its SOL is under two launch floors (5.8 us). The time a kernel
can reach there is the launch plus one pass over the row, and the
selection's own latency. Another sm_120a board runs the same task with
other times (an RTX 5070 has 48 SMs), so compare speedups across
boards, not microseconds.

| Shape | B | N | K | MB |
|---|---|---|---|---|
| b1_n131072_k64 | 1 | 131072 | 64 | 0.52 |
| b64_n8192_k8 | 64 | 8192 | 8 | 2.10 |
| b32_n16384_k32 | 32 | 16384 | 32 | 2.11 |
| b16_n12000_k16 | 16 | 12000 | 16 | 0.77 |
| b128_n4096_k1 | 128 | 4096 | 1 | 2.10 |

## Baseline

`baseline.cu`: one CTA of 1024 threads per row, every read from global
memory (the row stays in L2 after the first pass).

1. Radix select: four 8-bit passes over the row's order-preserving keys
   (a shared histogram, a suffix scan) find the k-th largest key and how
   many elements equal to it the answer needs.
2. Collect: the keys above it go to shared memory; then the tied ones,
   lowest index first, through an ordered block scan, so a second launch
   picks the same ones.
3. Sort the K candidates by rank (larger key, then lower index).

Five passes over the row, and at `B = 1` a single SM does all of it.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| b1_n131072_k64 | B=1, K=64, N=131072 | 68.50 | 70.45 | 3.56 (read) | 5% | 8 | 0% |
| b64_n8192_k8 | B=64, K=8, N=8192 | 15.22 | 15.24 | 5.56 (read) | 37% | 138 | 9% |
| b32_n16384_k32 | B=32, K=32, N=16384 | 23.39 | 23.25 | 5.57 (read) | 24% | 90 | 6% |
| b16_n12000_k16 | B=16, K=16, N=12000 | 19.33 | 19.32 | 4.18 (read) | 22% | 40 | 2% |
| b128_n4096_k1 | B=128, K=1, N=4096 | 11.10 | 11.36 | 5.56 (read) | 50% | 189 | 12% |

Checks: 52 of 52 passed, every target shape included (0 on a sampled output; most bad elements in one check: output 1: 0, output 2: 0), inputs reseeded with salt 1331350636. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

## Checks

On the args and on every variant at the check shapes (a 1000-wide row
with K = 64, and each target's own B, N and K):
`randn*0.0001` and `randn*1000` (KernelBench-Hard's numeric stress, at its
tolerances), `zeros` (every element tied), `neg`, `rand`, and `clustered`,
KernelBench-Hard's property case built on the host (`ref.py:clustered`):
each row is a constant baseline except a run of K + 1..32 descending spikes
inside one 1024-wide partition.

## KernelBench-Hard

Upstream: `benchmarks/hard/problems-rtxpro6000/05_topk_bitonic` at
`a575863d` of github.com/Infatoshi/kernelbench.com (MIT, Copyright (c) 2026
Elliot Arledge; bench/NOTICE). The shapes and the clustered case are
upstream's; the reference is rewritten in numpy. KernelBench-Hard grades
this problem in its memory regime against 1800 GB/s, so every shape
(launch-bound here) caps its fraction near 0.1: its best cell, 0.095, is
about 63% of our SOL (`convert.py kbh --problem 05_topk_bitonic`).

## Ideas

- Split long rows across CTAs: at `B = 1` one SM reads all 512 KB. The
  task has no workspace buffer and refuses device globals, so merge the
  CTAs' partial top-K lists in distributed shared memory: a thread-block
  cluster (`__cluster_dims__(8, 1, 1)` on the kernel and a
  `// climb-launch: grid = ...` line for the larger grid), whose first CTA
  reads the others' lists through `cooperative_groups::this_cluster()`.
- One pass instead of five: keep the row in shared memory (64 KB at
  N = 16384), or select from a register-resident sample and filter.
- A warp per row for small `N` and `K`: `B = 128, K = 1` is 128 argmaxes.
- 16-byte loads, and fewer, wider histogram passes (11-bit digits).
