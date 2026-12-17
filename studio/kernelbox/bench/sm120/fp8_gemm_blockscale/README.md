# fp8_gemm_blockscale

## Problem

A block-scaled FP8 GEMM, `C = A B^T`:

```
C[m, n] = sum_k a(m, k) * b(n, k)
a(m, k) = e4m3(A[m, k]) * 2^(As[m, k / 128] - 127)
b(n, k) = e4m3(B[n, k]) * 2^(Bs[n / 128, k / 128] - 127)
```

`A[M, K]` and `B[N, K]` are e4m3 codes (`u8`, K contiguous), `As[M, K/128]`
and `Bs[N/128, K/128]` UE8M0 exponents, `C[M, N]` bf16. M, N and K are
multiples of 128.

## Why it matters

The FP8 recipe of DeepSeek-V3 (and V3.1 with UE8M0 scales): activations
quantized per token and 128-wide k group, weights per 128x128 block. At
prefill every projection is this GEMM, and it is the one task in the suite
bound by the tensor cores. This GPU has no tcgen05 or TMEM: the path is
`mma.sync` (e4m3 `m16n8k32`, and the block-scaled `kind::mxf8f6f4` forms
that take UE8M0 scales per 32 k), fed by `ldmatrix`, `cp.async` or TMA.

## Speed of light

`flops = 2*M*N*K` over the FP8 `mma.sync` peak that `bench.py sol`
measures (`sol_mma_fp8`: every warp issuing independent chains), or
`bytes = M*K + N*K + scales + 2*M*N` over the read curve, whichever is
longer; at M = 4096 the flops dominate by far.

## Baseline

`baseline.cu`: a 128x128 CTA tile, 8 warps of 64x32, k blocks of 128.
Each k block copies A and B through registers into padded shared memory
(no `cp.async`, no double buffering), then each warp runs 64
`mma.sync.m16n8k32.e4m3` into a scratch accumulator and promotes it into
the fp32 result with the two scales, as DeepGEMM does. 174 registers, no
spills, 36 KB of shared memory.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| m512_n4096_k7168 | M=512, N=4096, K=7168 | 126.78 | 128.86 | 32.39 (fp8_tc) | 26% | 294 | 18% |
| m4096_n4096_k7168 | M=4096, N=4096, K=7168 | 685.04 | 688.31 | 259.15 (fp8_tc) | 38% | 135 | 8% |
| m4096_n7168_k2048 | M=4096, N=7168, K=2048 | 335.47 | 338.11 | 129.58 (fp8_tc) | 39% | 244 | 15% |

Checks: 10 of 10 passed, every target shape included (5 on a sampled output; most bad elements in one check: output 4: 0), inputs reseeded with salt 57514260. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

Checks: `rtol = 0.01`, atol 1.0 against a float64 reference (C's rms is
1000-3000). The check shapes are 256 x 384 x 1024 and 128 x 128 x 7168;
the timed shape M = 512 is also checked.

## Ideas

- Pipeline the loads: `cp.async` (or TMA with an mbarrier) into 3-4
  shared-memory stages so the tensor cores never wait for a k block.
- `ldmatrix` for the fragments, and a swizzled layout instead of padding.
- Block-scaled `mma.sync` (`kind::mxf8f6f4.block_scale`, UE8M0 scale per
  32 k): the scales go into the instruction and the promotion pass and its
  second accumulator disappear, which also frees 64 registers for a larger
  tile.
- Larger warp tiles (64x64) and CTA tiles (128x256), a persistent grid
  with tile swizzling for L2 reuse, and a bf16 epilogue through shared
  memory with 16-byte stores.
