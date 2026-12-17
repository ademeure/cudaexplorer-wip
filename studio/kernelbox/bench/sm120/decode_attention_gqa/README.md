# decode_attention_gqa

## Problem

One query token per sequence against its whole KV cache:

```
o[b, h, :] = softmax(q[b, h, :] . K[b, :, g, :]^T * scale) V[b, :, g, :]
g = h / (HQ / HKV),  scale = 1 / sqrt(128)
```

`q[B, HQ, 128]`, `K` and `V` `[B, S, HKV, 128]`, `o[B, HQ, 128]`, all
bf16, fp32 math. No mask: every sequence has `S` cached tokens.

## Why it matters

Decode attention of Llama-3-70B (64 q heads, 8 kv heads, head dim 128).
Each step reads every sequence's whole KV cache once, so at long contexts
this op, not the GEMVs, is the decode time. vLLM's `paged_attention`, and
FlashInfer and FlashDecoding (split-KV) kernels.

## Speed of light

`bytes = 4*B*S*HKV*128 (K and V) + 4*B*HQ*128 (q and o)`, judged against
the read curve. `flops = 4*B*HQ*S*128`: 8 q heads share each kv head, so
one byte of K or V feeds 16 flops, far under the bf16 tensor-core rate.

## Baseline

`baseline.cu` has the shape of vLLM's `paged_attention_v1`: one 256-thread
CTA per (batch, q head). Each warp walks the keys in blocks of 8 (lane =
4 of the 128 dims): 8 independent 8-byte K loads, 8 warp-sum reductions,
an online softmax update, 8 V loads. The 8 warps combine through shared
memory. The 8 q heads of a kv head each read that head's K and V (L2 hits).

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| b1_s32768 | B=1, S=32768, HQ=64, HKV=8 | 941.94 | 945.18 | 90.93 (read) | 10% | 143 | 9% |
| b8_s4096 | B=8, S=4096, HQ=64, HKV=8 | 165.70 | 167.18 | 91.08 (read) | 55% | 812 | 51% |
| b4_s16384 | B=4, S=16384, HQ=64, HKV=8 | 478.29 | 480.70 | 177.08 (read) | 37% | 562 | 35% |

Checks: 12 of 12 passed, every target shape included (0 on a sampled output; most bad elements in one check: output 3: 0), inputs reseeded with salt 1162668206. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

B = 1 runs 64 CTAs on 188 SMs, each walking 32768 keys: the baseline
reaches ~10% of the read ceiling there. K and V are drawn in full at
every shape: a `fast` (tiled) fill would repeat every 64 KiB, and a kernel
could read one tile and rebuild the rest. The check shape is B = 2, S =
264. Checks: `rtol = 0.01`, atol 1e-4, scaled per
variant (`randn*8`: nearly one-hot rows; `randn*0.001`: uniform rows;
`neg`, `zeros`, `rand`).

## Ideas

- Split-KV (FlashDecoding): cut S into chunks so B = 1 fills every SM,
  then merge the chunks' (max, sum, acc) in a second kernel or through a
  cluster's DSMEM.
- GQA sharing: one CTA per kv head computes all 8 q heads, so K and V are
  read from DRAM once and held in registers or shared memory once.
- Tensor cores: the 8 q heads of a group are an m16n8k16 A tile (padded),
  K^T the B operand; `ldmatrix` from a shared-memory K tile, TMA or
  `cp.async` to stage K and V.
- 16-byte loads (a lane owns 8 dims) and more keys in flight per warp.
