# ATEN_CORRECTNESS_NOTES.md — non-obvious PyTorch behaviors for faithful reference kernels

Every CUDA reference kernel in `kernelbox.ref_kernels.registry` (also exposed through the permanent
`torch_graph.cuda_ref_kernels` alias) must match PyTorch's
**actual ATen implementation**, not just be "mathematically correct." This is the consolidated
catalog of cases where ATen does something a naive-but-correct kernel gets wrong, drawn from the
kernel comments and the PTX cookbooks and checked against the live source. When this doc and the code disagree, **the code wins** — treat `registry.py`
+ `batch_cli.py` (`studio/kernelbox/python/kernelbox/batch_cli.py`) as the SSOT and fix this doc. Line numbers drift; grep the symbol/constant.

> **The meta-rule that governs everything: the reference is CUDA ATen, never CPU ATen.** At least three
> ops have CPU≠CUDA divergence (hardsigmoid `one_sixth`, `upsample_bilinear2d` inf-neighbor, `div` floor
> of non-finite). Never validate a bit-faithful or FP64 kernel against `torch` on CPU.

Related: [`ATEN_VARIANT_COVERAGE.md`](ATEN_VARIANT_COVERAGE.md), the audit of which aten variants the
reference registry (`studio/kernelbox/python/kernelbox/ref_kernels/`) covers.

---

## 1. Exact-arithmetic constants — "the mathematically pure value is wrong"

- **`hardsigmoid`/`hardswish` use an f32-rounded `one_sixth`, not true 1/6.** ATen CUDA computes
  `clamp(x+3,0,6) * one_sixth` where `one_sixth = (1.0f/6.0f)` is an **f32 constant widened to double** =
  `0.16666667163372039794921875` — ~2⁻²⁵ *above* x/6, and there is **no final clamp to 1.0** (so output
  can exceed 1). Pure `x/6.0f + 0.5f` passes f32 budgets but the tightened f64 gate flags it. Fix: use
  the verbatim literal; no final clamp; clamp the inner range with a **NaN-propagating ternary**, not
  `fminf/fmaxf`. *(`registry.py` `_UNARY_SPECS` `"hardswish"`/`"hardsigmoid"` entries; the f64 gate caught both.)*
- **`gelu` exact-erf ≠ tanh-approx — different functions.** Default = `x·0.5·(1+erf(x·0.7071067811865476))`;
  `approximate='tanh'` = `0.7978845608028654·(x+0.044715·x³)`, diverging ~1e-3. A template hardcoding one
  form silently mis-computes the other → **refuse fusion** when `approximate` is non-default. Use
  full-precision constants. *(`registry.py` `_GELU_KERNEL`.)*
- **`copysign` PTX operand order is REVERSED vs ATen.** ATen `copysign(a,b)` = magnitude of `a`, sign of
  `b`; PTX `copysign.f32` takes `(sign_source, magnitude_source)`. `copysignf(a,b)` (libdevice) matches
  ATen; only hand-PTX must flip. *(`registry.py` `_COPYSIGN_SAME_SHAPE_KERNEL`.)*
- **Base-conversion constants** for bf16 log/exp paths must be full-width (`log2(e)=1.4426950408889634`,
  `ln2=0.6931471805599453`, `1/√(2π)=0.3989422804014327`, …). Wrong constant = wrong base/scale.

## 2. Special values — ±inf / NaN identities, sentinels, signed zero

- **Reduction identity must be true ±inf via `__int_as_float`, never `-1e38f`.** f32 ranges to ±3.4e38,
  so a legal input can be below `-1e38f`; seeding amax with `-1e38f` gives a wrong max (and corrupts every
  downstream `exp(x-max)` in softmax). Use `__int_as_float(0xff800000)` (-inf, max-identity) /
  `(0x7f800000)` (+inf, min-identity); f64 → `__longlong_as_double(0xfff0…/0x7ff0…)`. *(Ops: amax, amin,
  topk, argmax, max_pool2d, scatter_reduce amax/amin, softmax/SDPA. `registry.py` `_REDUCTION_SPECS`
  `"amax"`/`"amin"` entries, `registry_f64.py` `_INT_AS_FLOAT_F64`.)*
- **The max/min NaN dichotomy — opposite *correct* choices, both deliberate.** CUDA `fmaxf(NaN,x)=x`
  (drops NaN); ATen `maximum`/`amax`/`argmax`/pool/sort **propagate** NaN. BUT softmax/SDPA row-max
  correctly uses the **non-propagating** `fmaxf` (NaN propagates downstream anyway via `exp(NaN)`, ~3
  fewer instructions). So: amax/argmax/pool/sort → NaN-propagating ternary `(r!=r)?r:(r>v?r:v)` or PTX
  `max.NaN.f32` (SM 8.0+); softmax/SDPA → plain `fmaxf`. Do not "fix" one to match the other.
  *(`registry.py` "NOTE on NaN" block above `OPS = {}`, `_REDUCTION_SPECS` `"amax"`/`"amin"` entries.)*
- **`inf·0 = NaN` knee in saturating activations → should be 0 at −inf.** `gelu(-inf)`, `silu(-inf)`,
  `mish(-inf)`, `hardswish(-inf)` all return 0 in ATen; naive formulas produce NaN/±inf. Guard
  `isinf(x) ? (x>0?x:0) : formula`.
- **NaN fall-through that is correct *because comparisons are false***: `relu(NaN)=NaN` via `(x<0?0:x)`
  (PTX `max.f32 x,0` returns 0 — WRONG); `clamp(NaN,lo,hi)=NaN` via ternary, not `fminf(fmaxf())`;
  `sign(NaN)=0`; **`silu_backward(±inf)=NaN` is CORRECT** (ATen returns NaN — do not "fix").
- **`threshold_backward` (relu-backward) must pass grad when `self` is NaN**: `(b>0 || b!=b) ? a : 0` —
  the `b!=b` OR-clause forces NaN passthrough; naive `b>0?a:0` silently kills the NaN gradient.
- **`argmax`/`argmin` return the FIRST NaN's index** (NaN sorts greatest): overwrite a numeric best with
  the first NaN but never overwrite an existing-NaN best (`best==best` guard).
- **Signed zero through reciprocals**: `reciprocal(±0)=±inf`, `rsqrt(-0)=-inf`, `atan2(±0,-1)=±π`. Use
  `atan2f`/`copysignf(inf,x)`, not `x==0` branches (which lose the sign).
- **`floorf(inf)` is UB** → garbage index in `grid_sampler_2d` (needs `isfinite` guard); large-input
  `b·b` overflow in `gelu_backward` (needs `isfinite(b) && |b|>10` guard). Prefer `cvt.r{mi,pi,ni,zi}`
  over `floorf` libcalls.
- **FP8 format sentinels**: `e4m3fn` has NO inf/NaN (clamp f32→fp8 to ±448 before cast — out-of-range is
  UB); `e5m2` has inf+nan (clamp ±57344). PyTorch can't run ops on fp8 → reference = quantize→upcast→compute.

## 3. Accumulation, rounding, FMA — bit-identity of arithmetic

- **Reductions MUST accumulate in f32 even for bf16/fp16 inputs** (ATen does). bf16-in-bf16 sum error is
  O(√N) — ~25% relative at N=4096 vs ~0.78% with f32 accum. `cvt.f32.bf16` → accumulate f32 →
  `cvt.rn.bf16.f32` last. *(sum, mean, var, softmax denom, norms, mm/bmm/addmm.)*
- **Variance accumulation dtype differs PER OP** (deliberately): `native_layer_norm` → **float** (matches
  ATen); `var`/`native_group_norm`/`native_batch_norm` → **double**. Two-pass around the exact mean (not
  `E[x²]-E[x]²`, which catastrophically cancels). `eps` saves from negative variance, not wrong variance.
  Norm backward needs the FULL 3-term formula, not `grad·w·rstd`.
- **FMA fusion: `fma.rn` ≠ `mul`+`add`; default `--fmad=true` MATCHES ATen.** Hand-PTX doing separate
  `mul` then `add` = two roundings = ~1-ULP divergence → leave FMA at default. `lerp` is the **only**
  kernel needing explicit `__fmaf_rn` with a `|w|<0.5` two-formula split (a single formula had 600+
  mismatches; the split is bit-identical over 11,532 special³ combos). *(`registry.py` `_LERP_SAME_SHAPE_KERNEL` / `_LERP_BROADCAST_KERNEL`.)*
- **Approx instructions (`rsqrt/rcp/ex2/lg2/sin/cos/tanh.approx`) are ~1-8 ULP — banned in exact/FP64
  tiers.** `pow` via `ex2(b·lg2(a))` compounds to ~4-8 ULP and needs a>0. Standard `expf`/`logf`/`erff`
  already sit at f32 eps with no headroom. Approx = **Tier-2 (bf16) only**.
- **Subnormals/FTZ: compile `--ftz=false` (NVCC default), NEVER `--use_fast_math`** (which flushes
  subnormals AND swaps in 1-8 ULP `__expf`/`__fdividef` — breaks bit-identity for all transcendentals).
  Classic trap: `reciprocal(1.4e-45)` → `inf` under FTZ.
- **`round` is banker's rounding (ties-to-even)** via `nearbyintf` (FE_TONEAREST), NOT `roundf`
  (ties-away): ATen `round(2.5)=2`, `roundf(2.5)=3`. **`remainder ≠ fmod`**: `remainder` adds a
  sign-correction so the result matches the sign of `b`. *(`registry.py` `_UNARY_SPECS` `"round"` entry, `_ROUND_KERNEL`, `_REMAINDER_SAME_SHAPE_KERNEL` / `_REMAINDER_BROADCAST_KERNEL`.)*
- **Backward output-vs-input contract differs per op**: `sigmoid_backward`/`tanh_backward` receive the
  **post-activation output** (`grad·out·(1−out)`); `silu_backward`/`gelu_backward`/`threshold_backward`
  receive the **input/self**. Recomputing from the wrong one double-applies.

## 4. Overload / variant / order-of-operations semantics

- **`floor_divide` uses an fmod-correction, not `floorf(lhs/rhs)`** (off-by-one at rounding boundaries;
  `floorf(inf)=inf` but ATen `div(inf,2,'floor')=NaN`). Full helper at `registry.py` `_DIV_FLOOR_HELPER` (`_aten_floor_div`).
- **`upsample_bilinear2d` precomputes the ratio THEN multiplies**: `oh · ((iH-1)/(oH-1))` with `1.0/scale`
  in double, NOT `(oh·(iH-1))/(oH-1)`. At f64 these `floor()` to different cells → ATen reads a 0-weight
  ±inf neighbor → `0·inf=NaN` the naive kernel never touches. **CPU yields 2.0 where CUDA yields NaN.**
  *(`registry.py` `_UPSAMPLE_BILINEAR2D_KERNEL`.)*
- **`cumprod`/`cumsum` need ATen's exact Sklansky parallel-scan pairing order** — a serial loop pairs
  differently → different NaN/inf placement, which the gate never tolerates. *(`studio/kernelbox/python/kernelbox/ref_kernels/FUZZ_EDGE_CASES.md`, "cumprod — Sklansky parallel prefix scan".)*
- **`avg_pool` `count_include_pad` default differs by rank**: `avg_pool2d` → False, `avg_pool1d` → True.
- **Modal kwargs that change the math → fusion must REFUSE, not mis-generate**: `add/sub(alpha≠1)`,
  `div(rounding_mode)`, `threshold_backward(threshold≠0)`, `clamp(tensor bounds)`, `leaky_relu/elu(slope)`
  — templates hardcode the default and emit wrong math otherwise (`leaky_relu` literally ignored the
  slope arg). `transform()` raises listing unrepresentable statements.
- **`topk` must track used positions by INDEX, not value** (`NaN==NaN` is false → value-dedup re-selects
  the same NaN forever).

## 5. FP64-specific — the tightened ×1e-5 policy and what it caught

- **Cloned f32 budgets let an "f64" kernel computing internally in f32 pass silently** (it passes the same
  budgets it passed at f32; comparing in f32 hides f64 error entirely). Fix: `_verify` compares in
  **float64** when expected is f64; `_gate_tolerances` scales atol AND rtol by `_F64_TIGHTEN = 1e-5` at
  `--precision f64` (genuine-f64 error ≈ eps64/eps32 ≈ 1.9e-9, leaving ~4 orders headroom; f32-internal
  overshoots by ~5 orders). Per-op `f64_atol`/`f64_rtol` escape hatches are verbatim, with a comment;
  never loosen `_F64_TIGHTEN` globally. **This caught hardsigmoid+hardswish** (§1). *(`batch_cli.py` `_verify`, `_F64_TIGHTEN`, `_f64_tolerance_override`, `_gate_tolerances`.)*
- **f64 scalar params AND output buffers must be 8-byte, dispatch rebound per-variant.** When the kernel
  signature becomes `double`, every f32 scalar plan param and output buffer must become f64 — else the
  launcher passes 4 bytes where the kernel reads 8 (scalar corruption) and the gate writes a 2× OOB f64
  result into an f32 buffer. The base dispatch closure was bound to the f32 entry → rebind per-variant.
  *(`registry_f64.py` `_f64_reg` (float64 scalar rewrite + dispatch rebind), `batch_cli.py` `_apply_precision_to_state`.)*
- **`view.dtype(float→int32)` yields 2× int32 words at f64** (8 bytes = two 4-byte words) → drive
  threads/output via `VIEW_DTYPE_WORDS = 2n`. **`nan_to_num` posinf/neginf defaults are dtype-dependent**
  (FLT_MAX at f32, DBL_MAX at f64) → `context_by_precision` overlay. **`*_out_dtype_float32` matmul
  variants have no f64 analogue** (ATen itself rejects f64-in/f32-out) → loud-skip 40 variants, never a
  silent pass. *(`registry_f64.py` `_split_f64_incompatible_variants`, `_view_dtype_f64`; `registry.py` `_nan_to_num_f64_defaults`.)*

## 6. Gate/comparator correctness — what counts as "correct"

- **NaN/inf POSITION mismatches fail at ANY tolerance.** The old `fuzz_atol ≥ 1e20` carve-out (which let
  a kernel emit inf where ATen emits finite and still pass) is **deleted**; a guard test pins its absence.
  Never set `fuzz_atol ≥ 1e20`. *(`batch_cli.py` `_verify` docstring.)*
- **Any ±inf in `expected` once made the whole magnitude check vacuous** (`inf−inf=NaN`, `max()`
  propagates NaN → `excess.max()>0` never True → false PASS). Fixed by masking non-finite positions
  (NaN match exact, ±inf match by sign, magnitude over both-finite only).
- **`fuzz_atol`/`fuzz_rtol` are seed-0-ONLY** — not rand_N, not probes (applying them to all seeds left
  the matmul family value-ungated on normal inputs). *(`batch_cli.py` `_gate_tolerances`, `_fuzz_case_tolerances`.)*
- **Matmul-family large `fuzz_atol` (8192-16384) is f32 reorder error on seed-0**, not a wrong algorithm —
  applies only to seed-0; rand_N gates tight. Don't widen for rand_N.
- **Gate-pass ≠ pathology-free**: FP32 241/241 green while numscope flags `convolution` (15 `sign_error`
  elements) and `scatter_reduce` (spurious NaN). Both true simultaneously — run numscope for FP64.

## 7. Reference-faithfulness traps (the kernel is a stand-in, not general)

- **`bitwise_not`** kernel is actually `logical_not` (the ATen ref is too) — don't reuse as a true
  bitwise reference. **`nll_loss_backward`** hardcodes `grad_output=1.0`. **Creation ops**
  (arange/eye/zeros/ones/full) hardcode size — don't fuzz their size (harness artifact). **`group_norm`
  reference uses double** (the deleted standalone used float and drifted). **`_fft_r2c` onesided=False**
  uses conjugate symmetry `bin[N-k]=conj(bin[k])` (naive O(N) DFT catastrophically cancels in f32).

## 8. Large-tensor / multi-block correctness ("wrong output", not numerics)

- **32-bit index overflow**: flat-index math uses `unsigned int` (~4.29B-element ceiling). Bounds guards
  must cast the product to `size_t` (`static_cast<size_t>(N)*M`) — widening only `idx` is insufficient;
  `N*M` overflows in `int` and sign-extends so the check passes spuriously (OOB).
- **Cross-block write races**: `__syncthreads()` is intra-block only — scatter/gather backward races (WAW)
  across block boundaries. Fix: per-output-cell scan (each thread owns one output cell). *(scatter/index
  backward, pooling backward, slice/select backward.)*
- **Codegen literals**: emit `float('inf')`/`float('nan')` (bare `inf`/`nan` → NameError); SymInt
  serializes as **strings** (`int()` on a SymInt in a JSON default does a global irreversible
  concretization — the repo's #1 footgun).

## 9. numscope's own metric correctness (for the ULP-analysis tooling)

The f64 ULP-lattice distance was circular (sign-flipped for extreme opposite-sign operands);
`signed_ulp(+0,−0)` reported ±1 (must clamp exact-equality to 0); overflow-edge ULP collapsed to 0 (use
`ulp_size(boundary)` as the virtual step). Matched NaN → 0 error, NaN-vs-non-NaN → inf; prefer ULP over
rel-err near zero. *(`numscope/metrics.py`.)*

---

## Quick reference — load-bearing hex constants

| Hex | Value | Use |
|---|---|---|
| `0xff800000` | −inf | max-reduction identity (`__int_as_float`) — NOT `-1e38f` |
| `0x7f800000` | +inf | min-reduction identity |
| `0x7FC00000` | qNaN | NaN sentinel (`0.0f/0.0f`) |
| `0xfff0000000000000` (f64) | −inf | `__longlong_as_double` max-identity |
| `0.16666667163372039794921875f` | `double(1.0f/6.0f)` | hardsigmoid/hardswish — NOT `1.0/6.0` |
| `0.7071067811865476` | 1/√2 | gelu erf arg |
| `0.3989422804014327` | 1/√(2π) | gelu / gelu_backward pdf coeff |

**How to use this doc:** writing or reviewing a registry kernel → scan §1-4 for the op's family and §5
if it's FP64; debugging a gate failure → §6 (comparator semantics); adding a new op → §7-8 for the stand-in/large-tensor traps. The authoritative source is
always the kernel comment in `registry.py` and the comparator in `batch_cli.py`.
