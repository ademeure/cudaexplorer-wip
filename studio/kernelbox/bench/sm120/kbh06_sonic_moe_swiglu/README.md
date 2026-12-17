# kbh06_sonic_moe_swiglu

## Problem

KernelBench-Hard problem `06_sonic_moe_swiglu`: the up-projection of a
top-K mixture-of-experts FFN with a fused SwiGLU, as a grouped GEMM over
the experts' row ranges.

```
hidden          [T*K, H]   bf16   rows already permuted to expert order
expert_offsets  [E+1]      i32    expert e owns rows offsets[e]..offsets[e+1]
W_gate, W_up    [E, H, I]  bf16
out[r] = silu(hidden[r] @ W_gate[e]) * (hidden[r] @ W_up[e])     bf16
```

H and I are multiples of 8 (16-byte rows). On the args the routing is
balanced (`seed_patterns` `offsets`: T*K rows split evenly); the variants
make it ragged.

## Why it matters

Every MoE layer of a model like DeepSeek or Qwen3-MoE runs this after the
router permutes the tokens: one GEMM per expert, each over however many
rows the router sent it. Uneven routing is the norm, so a kernel cannot
size its tiles or its grid by the average.

## Speed of light

`flops = 2 * T*K * H * 2I` (every routed row, both projections) on the
measured bf16 `mma.sync` peak, and `bytes = 2*T*K*H + 4*E*H*I + 2*T*K*I +
4*(E+1)` on the read curve; the longer one is the SOL. The two big shapes
are bf16 flop-bound; the 0.64 GB one is bytes-bound.

| Shape | T | H | I | E | K | GB | SOL |
|---|---|---|---|---|---|---|---|
| t32768_h4096_i1536_e128_k8 | 32768 | 4096 | 1536 | 128 | 8 | 6.17 | 14.2 ms (bf16_tc) |
| t4096_h2048_i1024_e64_k4 | 4096 | 2048 | 1024 | 64 | 4 | 0.64 | 416 us (read) |
| t16384_h2048_i4096_e64_k8 | 16384 | 2048 | 4096 | 64 | 8 | 3.76 | 9.5 ms (bf16_tc) |

A run fills ~10 GB of inputs, more than one call can take (the server's
submission timeout):
`bench.py run sm120/kbh06_sonic_moe_swiglu --split` sends one call per item
(every item keeps all its checks).

## Baseline

`baseline.cu`: one CTA per 64-row by 64-column tile of one expert, gate
and up computed together. The tiles are numbered expert by expert, so a
CTA finds its expert by scanning the offsets (in shared memory) and the
grid is an upper bound (`T*K/64 + E` tiles); spare CTAs exit. Each k step
stages 64 x 32 of the rows and 32 x 64 of each weight in shared memory,
and 4 warps of 32 x 32 run `mma.sync.m16n8k16` bf16; the weights'
fragments are gathered element by element from the row-major tile. No
pipelining. The epilogue applies silu(gate) * up.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| t32768_h4096_i1536_e128_k8 | E=128, H=4096, I=1536, K=8, T=32768 | 52241.50 | 52243.72 | 14215.78 (bf16_tc) | 27% | 118 | 7% |
| t4096_h2048_i1024_e64_k4 | E=64, H=2048, I=1024, K=4, T=4096 | 862.45 | 864.53 | 416.36 (read) | 48% | 739 | 46% |
| t16384_h2048_i4096_e64_k8 | E=64, H=2048, I=4096, K=8, T=16384 | 35169.64 | 35168.06 | 9477.19 (bf16_tc) | 27% | 107 | 7% |

Checks: 21 of 21 passed, every target shape included (6 on a sampled output; most bad elements in one check: output 4: 0), inputs reseeded with salt 1686632916. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

## Checks

On the args and on every variant at the check shapes (8 experts of 32
rows; 6 experts with I = 200, a 64-wide tail tile; the target's 16384
rows over 64 experts, with H = 264, a tail of the k step, and I = 128): the hidden states
x1e-2 and x8 of their N(0, 0.1) (KernelBench-Hard's numeric stress), and
two routings built on the host (`ref.py`): `ragged`, KernelBench-Hard's
property case (1 to 257 rows move from donor experts onto one receiver,
and every row after a prefix of at least 64 rows and 64 Ki elements is
scaled x4 to 12; 9 of 16
upstream cells failed it), and `skewed` (about a quarter of the experts
get no rows, one gets half of them). The tolerances are tighter than
upstream's 0.02: that absolute term is above all but ~0.2% of the outputs
(|o| <= ~0.04, median ~1e-3), so a zero output fails on only those few;
here zero fails almost everywhere. atol is 1e-5
(1e-10, 1e-3 and 1e-4 for the x1e-2, x8 and ragged inputs) and rtol is
upstream's.

## KernelBench-Hard

Upstream: `benchmarks/hard/problems-rtxpro6000/06_sonic_moe_swiglu` at
`a575863d` of github.com/Infatoshi/kernelbench.com (MIT, Copyright (c) 2026
Elliot Arledge; bench/NOTICE). The shapes, inputs (hidden N(0, 0.1),
weights N(0, 0.02)), balanced routing and the ragged case are upstream's;
the reference is rewritten in numpy. Upstream counts FLOPs as `2 * T * H *
2I`, leaving out the K routed rows of every token, so its fractions cap
near 0.145; ours counts every routed row. Its best cell, 0.108, is about
83% of our SOL (`convert.py kbh --problem 06_sonic_moe_swiglu`).

## Ideas

- Pipeline the stages (`cp.async` or TMA double buffering) and use
  `ldmatrix.trans` for the weights instead of the element gather.
- Bigger tiles (128 x 128) for the big shapes: they are
  flop-bound, and each weight tile is reused by up to 2048 rows.
- A persistent grid over the tile list, so a ragged expert's extra tiles
  are not a tail.
- Compute gate and up as one GEMM against interleaved [Wg | Wu] columns.
