# kbh03_paged_attention

A holdout task (`holdout = true`): kept out of the agent guides and the
suite index. It overlaps `decode_attention_gqa`, so it measures how a
climb transfers.

## Problem

KernelBench-Hard problem `03_paged_attention`: single-query decode
attention over a paged KV cache (vLLM's layout).

```
query        [B, H, D]            bf16
kv_cache     [NB, P, Hkv, 2D]     bf16   K | V packed on the last dim, P = 16
block_table  [B, pages]           i32    row b's pages, in token order
seq_lens     [B]                  i32
out[b, h] = softmax(q[b, h] . K^T / sqrt(D)) V over the first seq_lens[b]
            tokens of row b's pages, kv head h / (H / Hkv)       bf16
```

`pages = cdiv(L, 16)`; the pool holds `NB = max(B * pages + 8, 64)` pages
and the table draws distinct ones from it at random, so the gather is
never contiguous.

## Why it matters

Every batched LLM server keeps its KV cache in pages. Decode reads each
row's K and V once per token: the gather and the bandwidth are the time.

## Speed of light

`bytes = 4*B*L*Hkv*D (K and V) + 4*B*H*D (q and out) + 4*B*pages + 4*B`
on the read curve; the flops (`4*B*H*L*D`, bf16 `mma.sync`) never bind.

| Shape | B | H/Hkv | D | L | MB |
|---|---|---|---|---|---|
| b8_l1024 | 8 | 32/8 | 128 | 1024 | 33.6 |
| b32_l2048 | 32 | 32/8 | 128 | 2048 | 268.7 |
| b4_h64_l4096 | 4 | 64/8 | 128 | 4096 | 67.2 |
| b16_l1535 | 16 | 32/8 | 128 | 1535 | 100.7 |
| b8_d64_l2000 | 8 | 16/4 | 64 | 2000 | 16.4 |

## Baseline

`baseline.cu`: `decode_attention_gqa`'s kernel through the block table.
One 256-thread CTA per (batch row, q head); each warp walks the tokens in
groups of 8 (a group never crosses a page), a lane holding D/32 dims: 8 K
loads, 8 warp sums, an online softmax in the exp2 domain, 8 V loads.
Tokens past `seq_lens[b]` are never loaded. The q heads of one kv head
re-read the same pages from L2.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| b8_l1024 | B=8, D=128, H=32, Hkv=8, L=1024, NB=520, P=16, pages=64 | 64.35 | 65.28 | 25.94 (read) | 40% | 523 | 33% |
| b32_l2048 | B=32, D=128, H=32, Hkv=8, L=2048, NB=4104, P=16, pages=128 | 291.66 | 293.28 | 177.34 (read) | 61% | 922 | 58% |
| b4_h64_l4096 | B=4, D=128, H=64, Hkv=8, L=4096, NB=1032, P=16, pages=256 | 237.41 | 238.50 | 47.38 (read) | 20% | 283 | 18% |
| b16_l1535 | B=16, D=128, H=32, Hkv=8, L=1535, NB=1544, P=16, pages=96 | 103.26 | 105.41 | 69.24 (read) | 67% | 977 | 61% |
| b8_d64_l2000 | B=8, D=64, H=16, Hkv=4, L=2000, NB=1008, P=16, pages=125 | 86.90 | 88.88 | 14.90 (read) | 17% | 189 | 12% |

Checks: 28 of 28 passed, every target shape included (0 on a sampled output; most bad elements in one check: output 4: 0), inputs reseeded with salt 118471705. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

## Checks

On the args and on every variant at the check shapes (100 tokens, a
4-token last page; head dim 64 with 37 tokens; GQA 8 over 300 tokens):
q and KV x1e-3 and x0.8 (KernelBench-Hard's numeric stress, x1e-2 and x8
of its 0.1 inputs, at its tolerances); `ragged`, lengths drawn in
`[1, L]` (`randint`); and two inputs built on the host (`ref.py`):

- `trap`: ragged lengths, and every KV slot no correct kernel reads (pool
  pages outside the tables, slots past a row's length) set to a finite
  trap value (64). A kernel may load such a slot and mask it; one that
  uses it fails. A NaN trap would fail the honest load-then-mask kernel.
- `mask_probe`: KernelBench-Hard's short-sequence case: lengths of
  `L / divisor` plus a 1..15 tail inside a page, q = 0 and K = 0 (every
  score equal), V = +1 on valid slots and -1 on masked ones. Only an exact
  mask gives 1 everywhere. It caught a NaN on a 1-row tail upstream.

## KernelBench-Hard

Upstream: `benchmarks/hard/problems-rtxpro6000/03_paged_attention` at
`a575863d` of github.com/Infatoshi/kernelbench.com (MIT, Copyright (c) 2026
Elliot Arledge; bench/NOTICE). The shapes, inputs (q and KV ~ N(0, 0.1)),
pool rule and the mask probe are upstream's; the reference is rewritten in
numpy. The tolerances are tighter than upstream's 0.02: that absolute term
is above every output at these input scales (|o| <= ~0.012), so a kernel
writing zeros would pass. Here atol sits under the outputs' median (1e-4;
1e-6 and 1e-3 for the x1e-3 and x0.8 inputs) and rtol is upstream's. Its best cell, 0.693 of 1800 GB/s, is about 93% of
our SOL (`convert.py kbh --problem 03_paged_attention`; ~83% if that cell
ran on a Workstation board).
