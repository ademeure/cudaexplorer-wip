# silu_mul_fp8_quant

## Problem

For each row of `gu[T, 2I]` (bf16; gate in columns `0..I-1`, up in
`I..2I-1`), all in fp32:

```
y        = silu(gate) * up = gate / (1 + exp(-gate)) * up
s[t, g]  = max(max|y[t, 128g : 128g+128]|, 1e-10) / 448
q[t, j]  = e4m3(y[t, j] / s[t, j / 128])
```

Outputs: `q[T, I]` e4m3 codes (`u8`) and `s[T, I/128]` f32. `I = 2048`.

## Why it matters

The activation between the gate/up and down projections of every
DeepSeek-V3 routed expert (`moe_intermediate_size = 2048`). The down
projection is an FP8 GEMM with 1x128 activation scales, so serving engines
fuse the activation with the per-token-group quantization. `T` counts
routed rows (tokens times top-8): 8 is one decoded token, 16384 a 2048-token
prefill chunk.

## Speed of light

`bytes = 4*T*I (gu) + T*I (q) + 4*T*I/128 (s)`; judged against the
matched copy.

## Baseline

`baseline.cu`: one thread per 8 outputs, 16-byte loads of gate and up, the
16 threads of a group reduce their amax with shuffles, 8-byte stores of the
codes. Already a streaming kernel; the gap is in how many bytes each SM
keeps in flight and in the launch at small T.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| t8 | T=8, I=2048 | 4.94 | 4.90 | 2.91 (copy) | 59% | 17 | 1% |
| t512 | T=512, I=2048 | 6.96 | 7.00 | 5.92 (copy) | 85% | 758 | 47% |
| t16384 | T=16384, I=2048 | 95.06 | 95.91 | 73.26 (copy) | 77% | 1776 | 111% |

Checks: 13 of 13 passed, every target shape included (3 on a sampled output; most bad elements in one check: output 1: 3, output 2: 0), inputs reseeded with salt 1048655356. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

Checks: codes exact except at most 0.1% one code off; the scales to 1e-4.
Variants: `randn*1000`, `randn*0.001`, `neg`, `zeros` (the 1e-10 floor),
`zeros+eps`, `abs`.

## Ideas

- More bytes in flight per thread: two or four groups per thread, all
  loads issued before the math; `__ldcs` / `__stcs` for a stream read once.
- `ex2.approx` with the scale folded in, `rcp.approx` for 1/(1+e).
- T = 8 (16 KB of work): one CTA per row, or PDL to hide the launch
  behind the previous kernel.
- Fuse the scale into the output layout the down-projection GEMM reads
  (column-major scales, or UE8M0 exponents for a block-scaled `mma.sync`).
