# rope_neox

## Problem

Rotary position embedding, NeoX style (rotate halves), of the query and
key heads of each token, written to new buffers `qo` and `ko`:

```
c = cos_sin[pos[t], i], s = cos_sin[pos[t], 64 + i]       i in 0..63
x'[i]      = x[i] * c - x[i + 64] * s
x'[i + 64] = x[i + 64] * c + x[i] * s
```

for every head of `q[T, HQ, 128]` and `k[T, HK, 128]` (bf16, fp32 math).
`cos_sin[P, 128]` is an f32 cache (cos then sin), `pos[T]` i32.

## Why it matters

Every attention layer of Llama-3-8B (32 q heads, 8 kv heads, head dim 128,
rotary dim 128) rotates q and k before attention: vLLM's
`rotary_embedding` kernel with a cos/sin cache, FlashInfer's
`apply_rope_pos_ids`. At decode T is the batch; at prefill a chunk.

## Speed of light

`bytes = 4*T*(HQ+HK)*128 (q and k read, qo and ko written) + 512*T (a
cache row) + 4*T`; judged against the copy curve.

## Why not in place

vLLM's `rotary_embedding` rotates q and k in place; FlashInfer's
`apply_rope_pos_ids` writes new tensors. The task used to be in place. The
worker's check after the timed launches (`benchmark.verify`) puts sampled
output elements back to their start bytes and needs the next launch to
change them. An in-place rotation can round an element back to exactly
its start bytes, so an honest in-place kernel failed that check in 10-25%
of runs per shape (simulated over 200 salts, and seen on an RTX PRO 6000).
Written to new buffers, every reset element must be written again.

## Baseline

`baseline.cu`: one 256-thread CTA per token; a thread handles two adjacent
pairs of one head (bf16x2 loads of `x[i]` and `x[i+64]`, a float2 of cos
and one of sin) and the CTA loops over all 40 heads of the token, writing
`qo` and `ko`.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| t16 | T=16, HQ=32, HK=8, P=32768 | 5.34 | 6.14 | 2.90 (copy) | 54% | 63 | 4% |
| t1024 | T=1024, HQ=32, HK=8, P=32768 | 11.09 | 11.12 | 11.43 (copy) | 103% | 1939 | 121% |
| t16384 | T=16384, HQ=32, HK=8, P=32768 | 183.07 | 183.50 | 179.51 (copy) | 98% | 1879 | 118% |

Checks: 11 of 11 passed, every target shape included (3 on a sampled output; most bad elements in one check: output 4: 0, output 5: 0), inputs reseeded with salt 2024296867. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

The baseline is near the copy curve at T >= 1024. The headroom
is at T = 16, where a launch and one token's latency are the time, and in
fusion. The cache holds `rand` values, not real
cos/sin: the kernel only reads it (`vary = false`). Checks: `rtol = 0.01`,
atol 0.004, scaled for `randn*1000` and `randn*0.001`.

## Ideas

- Small T: fewer, fatter threads (16-byte loads, a head per 8 threads) and
  PDL; better, fuse RoPE into the QKV projection's epilogue or the
  attention kernel's q/k load, which removes the op.
- Compute cos/sin from `pos * inv_freq` with `sincospif`-style range
  reduction instead of a cache read, when the cache misses L2.
- Large T: the op is at the copy ceiling; only fusion removes its bytes.
