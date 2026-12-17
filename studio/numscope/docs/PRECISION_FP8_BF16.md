# FP8 & BF16 Precision Characteristics

Detailed analysis of error behavior for BF16 and FP8 (e4m3, e5m2) inputs,
with focus on where errors concentrate and what shortcuts are safe.

---

## Format Properties

| Format | Mantissa | Exponent | Range | Epsilon (rel) | ULP at 1.0 |
|--------|----------|----------|-------|---------------|------------|
| FP32   | 23 bits  | 8 bits   | ±3.4e38 | 1.19e-7 | 1.19e-7 |
| BF16   | 7 bits   | 8 bits   | ±3.4e38 | 7.81e-3 | 7.81e-3 |
| FP16   | 10 bits  | 5 bits   | ±65504  | 9.77e-4 | 9.77e-4 |
| FP8 e4m3 | 3 bits | 4 bits  | ±448    | 6.25e-2 | 6.25e-2 |
| FP8 e5m2 | 2 bits | 5 bits  | ±57344  | 2.50e-1 | 2.50e-1 |

**Key implications:**
- **BF16**: Same range as FP32 (8-bit exponent), but 16x coarser quantization (7 vs 23 mantissa bits). No range clipping needed, only quantization noise.
- **FP8 e4m3**: Very limited range (±448). Values beyond ±448 clip. Only 3 mantissa bits = 8 representable values per binade. Used for weights/activations.
- **FP8 e5m2**: Wider range (±57344) but only 2 mantissa bits = 4 values per binade. Used for gradients (needs wider range). Has inf and nan (e4m3 does not have inf).

---

## Where Does Error Concentrate?

### BF16 (7 mantissa bits)

**Near zero**: BF16 has subnormals down to ~1e-38 (same exponent range as FP32). Near zero, absolute error is tiny (smallest representable difference ~1e-38), but relative error can be large because the ULP is a larger fraction of the value. However, near-zero values in training are typically noise — the error doesn't matter.

**Mid-range (0.1 — 100.0)**: This is where most training values live. Relative error is consistently ~0.4-0.8% (half the epsilon = 0.78%). This is the "noise floor" of bf16. Every operation adds ~1 ULP of quantization noise.

**Large values (>1000)**: Same relative error (~0.78%), but absolute error grows. For values ~1e4, absolute error is ~78. For values ~1e38 (near max), absolute error is ~2.6e35. Still the same relative precision.

**Accumulation**: The critical difference. Summing N bf16 values in bf16 has error O(N * eps) ≈ 0.78% * N. For hidden_dim=4096, this is 32x = 25% relative error. **This is why f32 accumulation is essential for reductions.**

With f32 accumulation, the per-element bf16 quantization adds ~0.78% noise to each input, but the sum/mean itself is computed exactly (up to f32 precision). Total error for mean: ~0.78% (dominated by input quantization, not accumulation).

### FP8 e4m3 (3 mantissa bits)

**Representable values**: Only 8 values per binade (power-of-2 interval). Between 1.0 and 2.0, the representable values are: 1.0, 1.25, 1.5, 1.75. Any value between these snaps to the nearest. Maximum rounding error = 0.125 (half the spacing).

**Near zero**: Subnormals exist but are very coarse. Smallest nonzero: 2^{-9} ≈ 0.00195. Between 0 and 0.00195, there is nothing — all values flush to zero. This matters for gradient clipping and small learning rates.

**Saturation (>448)**: All values above 448 clip to 448 (e4m3 has no inf). This is a hard ceiling. For activations after GELU/SiLU, values rarely exceed ~20, so saturation is not a concern. But for gradients or logits, values can exceed 448.

**Best use case**: Weight storage and activation values in [-10, 10] range. The 6.25% epsilon means each multiply accumulates ~6.25% noise — acceptable only with f32 accumulation.

### FP8 e5m2 (2 mantissa bits)

**Representable values**: Only 4 values per binade. Between 1.0 and 2.0: 1.0, 1.5. Between 2.0 and 4.0: 2.0, 3.0. Maximum rounding error = 25% (half the spacing).

**Range advantage**: ±57344, much wider than e4m3's ±448. Has inf and nan. Better for gradients which can spike during training.

**Error profile**: At 25% epsilon, every operation adds up to 25% noise. Only viable for gradient communication (allreduce), not for computation. Even with f32 accumulation, the input quantization noise is 25% — the sum is exact but the inputs are trash.

**Best use case**: Gradient storage/communication only. The wide range prevents clipping, and the coarse precision is acceptable because optimizer moments (AdamW's m and v) are always in f32.

---

## Error Analysis By Op Category

### Elementwise Activations (GELU, SiLU, Sigmoid, Tanh)

**BF16 input → f32 compute → BF16 output:**
- Max error: ~0.78% relative (from input + output quantization)
- Error is uniform across the input range — no concentration
- No special concern near zero (activations are smooth there)

**FP8 e4m3 input → f32 compute → FP8 output:**
- Max error: ~6.25% relative
- Near the activation's "knee" (GELU at ~0, SiLU at ~0): the function changes rapidly, so the coarse FP8 grid causes large output error. But in absolute terms, the output is small so it doesn't matter.
- Near saturation (|x| > 5): GELU/SiLU ≈ x or ≈ 0, smooth — FP8 error doesn't compound.

**FP8 e5m2 input → f32 compute → FP8 output:**
- Max error: ~25% relative
- Only 4 representable values per binade → output is heavily quantized
- **Not recommended** for activation computation, only for gradient storage

**Shortcut: skip isinf guard for BF16/FP8?**
Yes — BF16 shares FP32's range (no inf from bf16 values in [-3.4e38, 3.4e38]). FP8 e4m3 has no inf at all (no inf encoding). FP8 e5m2 has inf but values that large are degenerate. Safe to skip `isinf()` guard in Tier 2/3.

### Reductions (Sum, Mean, Softmax, LayerNorm, RMSNorm)

**BF16 inputs:**

| Operation | With f32 accum | Without f32 accum | Notes |
|-----------|---------------|-------------------|-------|
| Sum(N=4096) | rms ~0.78% | rms ~25% | f32 accum is critical |
| Mean(N=4096) | rms ~0.78% | rms ~25% | Same — mean = sum/N |
| Softmax(N=4096) | rms ~0.4% | rms ~15% | Online softmax helps even without f32 accum |
| LayerNorm(N=4096) | rms ~0.4% | rms ~20% | Variance computation is the sensitive part |
| RMSNorm(N=4096) | rms ~0.3% | rms ~18% | Simpler than LayerNorm (no mean subtraction) |

**FP8 e4m3 inputs (always f32 accum):**

| Operation | RMS error vs f64 | Notes |
|-----------|-----------------|-------|
| Sum(N=4096) | ~6.25% | Dominated by input quantization |
| Mean(N=4096) | ~6.25% | Same |
| Softmax(N=4096) | ~3% | Softmax smooths quantization somewhat |
| RMSNorm(N=4096) | ~5% | |

**FP8 e5m2 inputs (always f32 accum):**

| Operation | RMS error vs f64 | Notes |
|-----------|-----------------|-------|
| Sum(N=4096) | ~25% | Very poor — only for gradient aggregation |
| Softmax(N=4096) | ~15% | Not viable for attention scores |
| RMSNorm(N=4096) | ~20% | Not viable for normalization |

### Matrix Multiplication

BF16 matmul on tensor cores uses f32 accumulation by default (hardware behavior on A100/H100). The error comes from:
1. BF16 quantization of inputs A and B: ~0.78% each
2. Each element of output C = sum(A[i,k] * B[k,j]): the products are computed in bf16 (one multiply) then accumulated in f32. So each product has ~1.6% relative error (0.78% from each input), but the sum is exact.
3. For K=4096 (contraction dimension), each output element is a sum of 4096 products. RMS error: ~1.6% (not 1.6% * sqrt(4096) — the errors are random and cancel).

**FP8 matmul** uses f32 accumulation similarly. Error per product: ~12.5% (e4m3) or ~50% (e5m2). For K=4096: RMS ~12.5% (e4m3) or ~50% (e5m2). FP8 e5m2 matmul is only useful with scaling.

---

## Safe Shortcuts for BF16 Tier

These patterns are safe when inputs are known to be well-behaved bf16:

### 1. Skip inf/nan guards
BF16 values are always in [-3.4e38, 3.4e38]. No inf, no nan (assuming inputs are sanitized). Safe to omit:
- `isinf()` guard in gelu/silu/mish/hardswish
- NaN-propagating min/max (can use `fmaxf`/`fminf` which are faster)
- Subnormal handling (bf16 subnormals exist but are rarely encountered in training)

### 2. Use approximate transcendentals
BF16 has 0.78% epsilon. Approximate PTX instructions with ~0.1% error are invisible:
- `ex2.approx.f32` instead of `expf` (~2 ULP = 2.4e-7 error, invisible in bf16)
- `lg2.approx.f32` instead of `logf` (~2 ULP)
- `rcp.approx.f32` instead of `1.0f / x` (~1 ULP)
- `rsqrt.approx.f32` instead of `rsqrtf` (~2 ULP)
- `tanh.approx.f32` (SM 7.5+) instead of `tanhf`
- `sin.approx.f32`, `cos.approx.f32` (accurate for |x| < 48039)

### 3. Reduce-then-quantize
For reduction outputs (mean, variance, rms), keep the scalar result in f32 and broadcast to all elements before the final bf16 store. Don't quantize the reduction result to bf16 then broadcast — that loses precision in the most critical value.

### 4. Elementwise in bf16 where possible
For simple ops (add, mul, relu, clamp), bf16 arithmetic is 2x throughput on tensor cores. The error is 1 ULP bf16 per operation, which is the noise floor anyway. No need to upcast to f32 for these.

---

## Safe Shortcuts for FP8 e4m3 Tier

### 1. Always upcast to f32 for computation
FP8 is a storage format only. Load as fp8, convert to f32, compute in f32, convert back to fp8 for output. Never do arithmetic in fp8.

### 2. Skip nan guard (e4m3 has no nan encoding)
FP8 e4m3fn ("fn" = finite, no nan) has no NaN bit pattern. All 256 bit patterns are finite values. No need for any nan check.

### 3. Clamp before output conversion
FP8 e4m3 saturates at ±448. Before converting f32 → fp8, clamp to [-448, 448] to avoid undefined behavior from out-of-range conversion.

### 4. Consider per-tensor or per-block scaling
Raw fp8 has very limited dynamic range. In practice, FP8 training uses scaling factors:
- Per-tensor: `x_fp8 = clamp(x / scale, -448, 448).to(fp8)`, then `x_recovered = x_fp8.float() * scale`
- Per-block (microscaling): scale per 16/32/128 elements, better precision but more overhead

Scaling doesn't change the precision analysis above (same relative error), but shifts where in the absolute value range the precision is spent.

---

## Safe Shortcuts for FP8 e5m2 Tier

### 1. Gradient-only format
FP8 e5m2 should only be used for gradient storage/communication, not for computation. The 25% epsilon makes it unsuitable for any arithmetic beyond addition (gradient accumulation).

### 2. Has inf and nan
Unlike e4m3, e5m2 has inf and nan encodings. Guard code is needed if computing with e5m2 inputs (but you shouldn't be — convert to f32 first).

### 3. Clamp to ±57344
Max representable value is 57344. Clamp gradients before conversion to avoid inf (which would propagate through the optimizer).

---

## Worst-Case Error Regions

### BF16: Near Powers of 2
BF16 quantization error is largest at the boundaries between binades (power-of-2 intervals). For example, between 1.0 and 2.0, the spacing is 2^{-7} = 0.0078125 (8 representable values). Just above 2.0, the spacing doubles to 2^{-6} = 0.015625. A value like 2.001 rounds to 2.0 (error = 0.001), but 1.999 rounds to 2.0 (error = 0.001). The worst case is at the midpoint between two representable values: error = 0.5 * spacing = 0.5 * 0.0078125 = 0.0039 (0.39% relative for values near 1.0).

### BF16: Near Zero (Subnormals)
BF16 subnormal range: [0, 2^{-126}] ≈ [0, 1.18e-38]. In this range, spacing is 2^{-133} ≈ 9.2e-41. Relative error can be up to 100% (value is 1 ULP, error is 1 ULP). But these values are effectively zero in training — never a practical concern.

### FP8 e4m3: Between 0 and Smallest Subnormal
Smallest nonzero e4m3 value: 2^{-9} = 0.00195. Any value in (0, 0.000977) rounds to zero (error = the value itself = 100% relative error). This matters for:
- Small gradients that should be nonzero but get flushed
- Small learning rates applied to fp8 quantities
- Attention scores that should be near-zero but not exactly zero

### FP8 e5m2: Near Saturation
Values near ±57344 have spacing of 8192. So values between 53248 and 57344 are represented as {49152, 57344}. A value of 53248 rounds to 49152 (error = 4096, relative error = 7.7%). Above 57344: clips to inf. Gradient spikes can trigger this.

---

## Recommended Precision Strategy Per Component

| Component | Storage | Compute | Accumulation | Error budget |
|-----------|---------|---------|-------------|-------------|
| Attention QKV projection | BF16 | BF16 matmul (f32 accum) | Hardware f32 | ~1.6% |
| Attention scores (QK^T) | f32 | f32 | f32 | <0.01% |
| Softmax | f32 | f32 | f32 | <0.01% |
| Attention output (AV) | BF16 | BF16 matmul (f32 accum) | Hardware f32 | ~1.6% |
| MLP linear layers | BF16 or FP8 e4m3 | BF16/FP8 matmul (f32 accum) | Hardware f32 | ~1.6% / ~12% |
| Activation (GELU/SiLU) | BF16 | BF16 elementwise or f32 | N/A | ~0.8% / ~0.01% |
| RMSNorm/LayerNorm | BF16 | BF16 element + f32 reduce | f32 | ~0.4% |
| Residual add | BF16 | BF16 elementwise | N/A | ~0.8% |
| Gradients (allreduce) | FP8 e5m2 | f32 | f32 | ~25% (acceptable for grad noise) |
| Optimizer (AdamW) | f32 | f32 | f32 | <0.01% |
