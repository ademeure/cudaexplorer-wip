# PTX Correctness Cookbook: Elementwise Ops

Inline PTX patterns for every elementwise aten op in
`studio/kernelbox/python/kernelbox/ref_kernels/registry.py`. The Tier 1 PTX registry
(`ref_kernels/_registry_ptx.py`) implements its kernels from these patterns.
Three tiers per op: exact IEEE 754, relaxed BF16, and Blackwell-vectorized.

---

## Conventions

**Tier 1 (Exact):** IEEE 754 compliant. NaN and inf propagate correctly. All
patterns use f32 compute via CUDA inline asm.

**Tier 2 (BF16 Relaxed):** Inputs are well-behaved bf16 -- no inf, no NaN, values
in typical training range (-256..256). Can skip isinf/isnan guards. Can use
approximate PTX instructions where the error is within bf16 quantization noise
(bf16 has ~0.8% relative error at unit scale, so ~1-2 ULP f32 error is invisible
after bf16 conversion).

**Tier 3 (Blackwell Vectorized):** SM 100, 256-bit aligned bf16 pointers.
16 bf16 values per 256-bit load. Packed bf16x2 arithmetic where possible.

### Register naming

```
%0, %1, ...   — output/input operands (inline asm constraint binding)
r              — f32 result
x, a, b        — f32 inputs (unary: x; binary: a, b)
```

### Correctness warnings (read before using any pattern)

1. `max.f32` / `min.f32` do NOT propagate NaN. Use `max.NaN.f32` for aten
   `maximum` / `minimum`. Available SM 8.0+.

2. `ex2.approx.f32` has ~2 ULP error. For exact `expf`, the full libdevice
   polynomial + range reduction is needed. The approx version is acceptable for
   Tier 2 only.

3. `rcp.approx.f32` has 1 ULP guaranteed error. For exact division, use
   `div.rn.f32`.

4. `fma.rn.f32` gives different results than `mul.f32` + `add.f32` -- FMA has
   one rounding instead of two. NVCC fuses by default (`--fmad=true`), so
   hand-written PTX must match the fusion pattern of the reference to be
   bit-identical.

5. For gelu, silu, mish: Tier 1 includes `isinf` guards. Large positive x
   produces `x * sigmoid(x)` where `sigmoid(x) -> 1`, but the intermediate
   `expf(-x)` underflows and `1/(1+0) = 1` works fine. Large negative x
   produces `expf(-x) -> inf`, so `1/(1+inf) = 0` and `x * 0 = 0`. But
   `x = +inf` gives `inf * 1/(1+0) = inf * 1 = inf` (correct) and
   `x = -inf` gives `-inf * 0 = NaN` (wrong -- should be 0). The guard
   catches this.

6. `sin.approx.f32` / `cos.approx.f32` are only accurate for |x| < 48039.
   Beyond that, use libdevice range reduction.

---

## BF16 Vectorized Load/Store Pattern (Tier 3 common preamble)

This pattern appears once. Individual Tier 3 entries show only the compute core.

```cuda
// Load 16 bf16 values (256 bits = 32 bytes) from aligned pointer
// Unpack to 8 bf16x2 pairs, convert to f32, compute, convert back, store

__device__ void elementwise_bf16x16(
    const __nv_bfloat16 *in, __nv_bfloat16 *out, int n)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (idx + 15 >= n) return;  // full vector only

    // 256-bit load: 4 x 64-bit registers
    uint64_t v0, v1, v2, v3;
    asm volatile(
        "ld.global.v4.b64 {%0,%1,%2,%3}, [%4];"
        : "=l"(v0), "=l"(v1), "=l"(v2), "=l"(v3)
        : "l"((const uint64_t *)(in + idx))
    );

    // Each uint64_t holds 4 bf16 values = 2 bf16x2 pairs.
    // Unpack to bf16x2, convert to f32x2, compute, repack.
    // Example for one bf16x2 pair (low 32 bits of v0):
    //   uint32_t pair = (uint32_t)(v0 & 0xFFFFFFFF);
    //   float fa, fb;
    //   asm("cvt.f32.bf16 %0, %1;" : "=f"(fa) : "h"((uint16_t)(pair & 0xFFFF)));
    //   asm("cvt.f32.bf16 %0, %1;" : "=f"(fb) : "h"((uint16_t)(pair >> 16)));
    //
    //   ... compute on fa, fb ...
    //
    //   uint16_t ra, rb;
    //   asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(ra) : "f"(fa));
    //   asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(rb) : "f"(fb));
    //   uint32_t out_pair = (uint32_t)ra | ((uint32_t)rb << 16);

    // Repeat for all 8 pairs (16 elements), repack into v0..v3.

    // 256-bit store
    asm volatile(
        "st.global.v4.b64 [%0], {%1,%2,%3,%4};"
        :: "l"((uint64_t *)(out + idx)),
           "l"(v0), "l"(v1), "l"(v2), "l"(v3)
    );
}
```

For **binary ops** the pattern loads from two input pointers and stores to one
output pointer. The load section doubles (two `ld.global.v4.b64`), compute uses
both sets of unpacked values.

For **comparison ops** the output is bool/uint8 or f32. When outputting bf16
flags (0.0 / 1.0), the conversion back uses the same `cvt.rn.bf16.f32`.

In all Tier 3 entries below, "compute core" means the operation applied per
element after bf16-to-f32 conversion and before f32-to-bf16 conversion.

---

## Unary Activations

### relu

**Exact f32:**
```cuda
asm("max.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(x));
```
Note: `max.f32` (non-NaN-propagating) is correct here. relu(NaN) = NaN in aten,
and `max.f32(NaN, 0)` returns 0, not NaN. However, the registry uses
`(x < 0.0f ? 0.0f : x)` which returns NaN when x is NaN (since `NaN < 0` is
false, it falls through to `x`). To be aten-identical:
```cuda
// Aten-identical: NaN passes through
asm("setp.lt.f32 p, %1, 0f00000000;\n\t"
    "selp.f32 %0, 0f00000000, %1, p;"
    : "=f"(r) : "f"(x));
```

**BF16 relaxed:** Same as exact -- relu is trivially cheap. No inf/nan concern.

**Blackwell compute core:**
```cuda
// Each element: max(x, 0)
asm("max.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(x));
```

---

### gelu

GELU = x * 0.5 * (1 + erf(x / sqrt(2)))

**Exact f32:**
```cuda
// erff is a libdevice call, not a single PTX instruction.
// Full expansion requires ~20 instructions (polynomial approximation).
// In inline asm, call the C function and guard inf:
float cdf;
cdf = 0.5f * (1.0f + erff(x * 0.7071067811865476f));
r = isinf(x) ? (x > 0.0f ? x : 0.0f) : x * cdf;
```
No single-instruction PTX form. The `erff` call compiles to libdevice.

**BF16 relaxed (no inf guard needed):**
```cuda
// tanh-based GELU approximation (matches PyTorch "tanh" variant):
// gelu(x) ~ 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// Using approx tanh:
float x3;
asm("mul.f32 %0, %1, %1;" : "=f"(x3) : "f"(x));    // x^2
asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(x3) : "f"(x3), "f"(x), "f"(0f00000000));
                                                       // x^3 (mul x^2 * x)
// Actually simpler: use ex2.approx for the exp inside erff
float t;
asm("mul.f32 %0, %1, 0f3F3504F3;" : "=f"(t) : "f"(x));  // x * 1/sqrt(2)
// erff approximation via tanh: erf(t) ~ tanh(1.1284 * t) for small t
asm("mul.f32 %0, %0, 0f3F906EBB;" : "+f"(t));             // t * 1.1284
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(t));        // SM 7.5+
asm("fma.rn.f32 %0, %1, 0f3F000000, 0f3F000000;"
    : "=f"(t) : "f"(t));                                   // 0.5*(1+erf) = 0.5*t+0.5
asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(t));
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### silu

SiLU = x * sigmoid(x) = x / (1 + exp(-x))

**Exact f32:**
```cuda
float neg_x, exp_neg, sig;
asm("neg.f32 %0, %1;" : "=f"(neg_x) : "f"(x));
// expf is a libdevice call:
exp_neg = expf(neg_x);
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(sig) : "f"(exp_neg));  // 1+exp(-x)
asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(sig));
// inf guard:
if (isinf(x)) r = (x > 0.0f) ? x : 0.0f;
```

**BF16 relaxed (no inf guard, approx exp):**
```cuda
float neg_x, t;
asm("neg.f32 %0, %1;" : "=f"(neg_x) : "f"(x));
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(neg_x));  // -x * log2(e)
asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));            // 2^(-x*log2e) = exp(-x)
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(t));       // 1 + exp(-x)
asm("rcp.approx.f32 %0, %1;" : "=f"(t) : "f"(t));            // 1/(1+exp(-x))
asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(t));       // x * sigmoid(x)
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### sigmoid

sigmoid(x) = 1 / (1 + exp(-x))

**Exact f32:**
```cuda
float exp_neg = expf(-x);  // libdevice
float denom;
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(denom) : "f"(exp_neg));
asm("div.rn.f32 %0, 0f3F800000, %1;" : "=f"(r) : "f"(denom));
```

**BF16 relaxed:**
```cuda
float t;
asm("neg.f32 %0, %1;" : "=f"(t) : "f"(x));
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(t));   // -x * log2(e)
asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));         // exp(-x)
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(t));    // 1 + exp(-x)
asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(t));         // 1 / (1+exp(-x))
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### tanh

**Exact f32:**
```cuda
// SM 7.5+: hardware tanh approximation
asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```
Note: `tanh.approx.f32` has ~1 ULP error. For exact match to libdevice `tanhf`,
the full polynomial is needed. In practice, the registry uses `tanhf(x)` with
`atol=1e-6`, and `tanh.approx.f32` is within that tolerance.

**BF16 relaxed:** Same -- `tanh.approx.f32` error is well within bf16 noise.

**Blackwell compute core:**
```cuda
asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### hardswish

hardswish(x) = x * relu6(x + 3) / 6

**Exact f32:**
```cuda
// x <= -3: 0; x >= 3: x; else: x*(x+3)/6
float t;
asm("add.f32 %0, %1, 0f40400000;" : "=f"(t) : "f"(x));        // x + 3
asm("max.f32 %0, %1, 0f00000000;" : "=f"(t) : "f"(t));        // max(x+3, 0)
asm("min.f32 %0, %1, 0f40C00000;" : "=f"(t) : "f"(t));        // min(max(x+3,0), 6)
asm("mul.f32 %0, %1, %2;" : "=f"(t) : "f"(x), "f"(t));        // x * clamp(x+3, 0, 6)
asm("mul.f32 %0, %1, 0f3E2AAAAB;" : "=f"(r) : "f"(t));        // * (1/6)
```
Note: using `max.f32`/`min.f32` (non-NaN-propagating) is fine here because
hardswish is piecewise linear and NaN handling matches aten.

**BF16 relaxed:** Same.

**Blackwell compute core:** Same 5-instruction sequence.

---

### hardsigmoid

hardsigmoid(x) = clamp(x/6 + 0.5, 0, 1)

**Exact f32:**
```cuda
float t;
asm("fma.rn.f32 %0, %1, 0f3E2AAAAB, 0f3F000000;"
    : "=f"(t) : "f"(x));                            // x/6 + 0.5
asm("max.f32 %0, %1, 0f00000000;" : "=f"(t) : "f"(t));
asm("min.f32 %0, %1, 0f3F800000;" : "=f"(r) : "f"(t));
```

**BF16 relaxed:** Same.

**Blackwell compute core:** Same 3-instruction sequence.

---

### hardtanh

hardtanh(x) = clamp(x, -1, 1)

**Exact f32:**
```cuda
asm("max.f32 %0, %1, 0fBF800000;" : "=f"(r) : "f"(x));   // max(x, -1)
asm("min.f32 %0, %0, 0f3F800000;" : "+f"(r));              // min(r, 1)
```

**BF16 relaxed:** Same.

**Blackwell compute core:** Same 2-instruction sequence.

---

### leaky_relu

leaky_relu(x, alpha=0.01) = x > 0 ? x : alpha * x

**Exact f32:**
```cuda
float t;
asm("mul.f32 %0, %1, 0f3C23D70A;" : "=f"(t) : "f"(x));      // 0.01 * x
asm("setp.gt.f32 p, %1, 0f00000000;\n\t"
    "selp.f32 %0, %1, %2, p;"
    : "=f"(r) : "f"(x), "f"(t));                               // x>0 ? x : 0.01*x
```
Note: NaN passes through because `NaN > 0` is false, selecting `0.01*NaN = NaN`.

**BF16 relaxed:** Same.

**Blackwell compute core:** Same.

---

### elu

elu(x) = x > 0 ? x : exp(x) - 1

**Exact f32:**
```cuda
float e = expf(x);  // libdevice
float em1;
asm("add.f32 %0, %1, 0fBF800000;" : "=f"(em1) : "f"(e));     // exp(x) - 1
// select
r = (x > 0.0f) ? x : em1;
```

**BF16 relaxed:**
```cuda
float t;
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(x));       // x * log2(e)
asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));             // exp(x)
asm("add.f32 %0, %1, 0fBF800000;" : "=f"(t) : "f"(t));        // exp(x) - 1
// select: x > 0 ? x : t
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### softplus

softplus(x) = x > 20 ? x : log(1 + exp(x))

**Exact f32:**
```cuda
float e = expf(x);              // libdevice
float ep1;
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(ep1) : "f"(e));
float lg = logf(ep1);           // libdevice
r = (x > 20.0f) ? x : lg;
```

**BF16 relaxed:**
```cuda
float t;
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(x));   // x * log2(e)
asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));         // exp(x)
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(t));    // 1 + exp(x)
asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));         // log2(1+exp(x))
asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(r) : "f"(t));    // * ln(2) = log(1+exp(x))
// select: x > 20 ? x : r
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### mish

mish(x) = x * tanh(softplus(x))

**Exact f32:**
```cuda
// Guard: mish(+inf)=+inf, mish(-inf)=0
float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
float th = tanhf(sp);
r = isinf(x) ? (x > 0.0f ? x : 0.0f) : x * th;
```

**BF16 relaxed (no inf guard):**
```cuda
// softplus via approx, then tanh.approx
float t;
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(x));
asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(t));
asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(t) : "f"(t));    // softplus(x)
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(t));         // tanh(softplus(x))
asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(t));    // x * tanh(sp(x))
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### relu6

relu6(x) = clamp(x, 0, 6) -- same as hardtanh(x, 0, 6)

**Exact f32:**
```cuda
asm("max.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(x));
asm("min.f32 %0, %0, 0f40C00000;" : "+f"(r));             // min(max(x,0), 6)
```

**BF16 relaxed:** Same.

**Blackwell compute core:** Same 2-instruction sequence.

---

### log_sigmoid

log_sigmoid(x) = x < 0 ? x - log(1+exp(x)) : -log(1+exp(-x))

**Exact f32:**
```cuda
// Two-branch for numerical stability:
if (x < 0.0f) {
    r = x - logf(1.0f + expf(x));
} else {
    r = -logf(1.0f + expf(-x));
}
```

**BF16 relaxed:**
```cuda
// Unified: log_sigmoid(x) = -softplus(-x)
float t;
asm("neg.f32 %0, %1;" : "=f"(t) : "f"(x));
// softplus(-x):
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(t));
asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(t));
asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(t) : "f"(t));
asm("neg.f32 %0, %1;" : "=f"(r) : "f"(t));                // -softplus(-x)
```

**Blackwell compute core:** Same as BF16 relaxed.

---

## Unary Math

### abs

**Exact f32:**
```cuda
asm("abs.f32 %0, %1;" : "=f"(r) : "f"(x));
```

**BF16 relaxed:** Same.

**Blackwell compute core:**
```cuda
asm("abs.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### neg

**Exact f32:**
```cuda
asm("neg.f32 %0, %1;" : "=f"(r) : "f"(x));
```

**BF16 relaxed:** Same.

**Blackwell compute core:**
```cuda
asm("neg.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### exp

**Exact f32:**
```cuda
// expf is a libdevice call (~20 instructions: range reduction + polynomial).
// No single PTX instruction for exact exp.
r = expf(x);  // use C math; NVCC compiles to libdevice __nv_expf
```

**BF16 relaxed:**
```cuda
float t;
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(x));  // x * log2(e) = 1.4426950408889634
asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(t));        // 2^(x*log2e) = e^x
```
Error: ~2 ULP in f32. Invisible after bf16 conversion.

**Blackwell compute core:** Same as BF16 relaxed.

---

### log

**Exact f32:**
```cuda
r = logf(x);  // libdevice __nv_logf
```

**BF16 relaxed:**
```cuda
float t;
asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(x));        // log2(x)
asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(r) : "f"(t));   // * ln(2) = 0.6931471805599453
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### sqrt

**Exact f32:**
```cuda
asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
```

**BF16 relaxed:** Same -- `sqrt.rn.f32` is a hardware instruction, already optimal.

**Blackwell compute core:**
```cuda
asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### rsqrt

**Exact f32:**
```cuda
// rsqrtf has ~2 ULP error (hardware instruction).
// For exact: sqrt.rn then div.rn.
asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
asm("div.rn.f32 %0, 0f3F800000, %1;" : "=f"(r) : "f"(r));  // 1/sqrt(x)
```
Note: registry uses `rsqrtf(x)` with `atol=1e-4`, accepting the hardware error.

**BF16 relaxed:**
```cuda
asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```
Error: ~1 ULP. Well within bf16 noise.

**Blackwell compute core:**
```cuda
asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### sin

**Exact f32:**
```cuda
r = sinf(x);  // libdevice (range reduction + polynomial)
```

**BF16 relaxed (|x| < 48039 assumed):**
```cuda
asm("sin.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```

**Blackwell compute core:**
```cuda
asm("sin.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### cos

**Exact f32:**
```cuda
r = cosf(x);  // libdevice
```

**BF16 relaxed:**
```cuda
asm("cos.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```

**Blackwell compute core:**
```cuda
asm("cos.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### tan

**Exact f32:**
```cuda
r = tanf(x);  // libdevice
```

**BF16 relaxed:**
```cuda
float s, c;
asm("sin.approx.f32 %0, %1;" : "=f"(s) : "f"(x));
asm("cos.approx.f32 %0, %1;" : "=f"(c) : "f"(x));
asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(s), "f"(c));
```
Or with approx reciprocal:
```cuda
asm("rcp.approx.f32 %0, %1;" : "=f"(c) : "f"(c));
asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(s), "f"(c));
```

**Blackwell compute core:** Same as BF16 relaxed (rcp variant).

---

### asin

**Exact f32:**
```cuda
r = asinf(x);  // libdevice, input in (-1,1)
```

**BF16 relaxed:** Same -- no approx PTX instruction exists. Use libdevice.

**Blackwell compute core:** libdevice call per element.

---

### acos

**Exact f32:**
```cuda
r = acosf(x);  // libdevice, input in (-1,1)
```

**BF16 relaxed:** Same.

**Blackwell compute core:** libdevice call per element.

---

### atan

**Exact f32:**
```cuda
r = atanf(x);  // libdevice
```

**BF16 relaxed:** Same -- no approx PTX instruction.

**Blackwell compute core:** libdevice call per element.

---

### sinh

**Exact f32:**
```cuda
r = sinhf(x);  // libdevice (atol=1e-4 in registry)
```

**BF16 relaxed:**
```cuda
// sinh(x) = (exp(x) - exp(-x)) / 2
float ep, en;
float t;
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(x));
asm("ex2.approx.f32 %0, %1;" : "=f"(ep) : "f"(t));        // exp(x)
asm("neg.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("ex2.approx.f32 %0, %1;" : "=f"(en) : "f"(t));        // exp(-x)
asm("sub.f32 %0, %1, %2;" : "=f"(r) : "f"(ep), "f"(en));
asm("mul.f32 %0, %1, 0f3F000000;" : "=f"(r) : "f"(r));    // / 2
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### cosh

**Exact f32:**
```cuda
r = coshf(x);  // libdevice (atol=1e-4 in registry)
```

**BF16 relaxed:**
```cuda
// cosh(x) = (exp(x) + exp(-x)) / 2
float ep, en, t;
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(x));
asm("ex2.approx.f32 %0, %1;" : "=f"(ep) : "f"(t));
asm("neg.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("ex2.approx.f32 %0, %1;" : "=f"(en) : "f"(t));
asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(ep), "f"(en));
asm("mul.f32 %0, %1, 0f3F000000;" : "=f"(r) : "f"(r));
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### asinh

**Exact f32:**
```cuda
r = asinhf(x);  // libdevice
```

**BF16 relaxed:**
```cuda
// asinh(x) = log(x + sqrt(x^2 + 1))
float x2, t;
asm("mul.f32 %0, %1, %1;" : "=f"(x2) : "f"(x));
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(x2));   // x^2 + 1
asm("sqrt.rn.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("add.f32 %0, %1, %2;" : "=f"(t) : "f"(x), "f"(t));    // x + sqrt(x^2+1)
asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(r) : "f"(t));    // * ln(2)
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### acosh

**Exact f32:**
```cuda
r = acoshf(x);  // libdevice, input >= 1
```

**BF16 relaxed:**
```cuda
// acosh(x) = log(x + sqrt(x^2 - 1))
float x2, t;
asm("mul.f32 %0, %1, %1;" : "=f"(x2) : "f"(x));
asm("add.f32 %0, %1, 0fBF800000;" : "=f"(t) : "f"(x2));   // x^2 - 1
asm("sqrt.rn.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("add.f32 %0, %1, %2;" : "=f"(t) : "f"(x), "f"(t));
asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(r) : "f"(t));
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### atanh

**Exact f32:**
```cuda
r = atanhf(x);  // libdevice, input in (-1,1)
```

**BF16 relaxed:**
```cuda
// atanh(x) = 0.5 * log((1+x)/(1-x))
float num, den, t;
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(num) : "f"(x));  // 1+x
asm("sub.f32 %0, 0f3F800000, %1;" : "=f"(den) : "f"(x));  // 1-x
asm("div.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(num), "f"(den));
asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(t) : "f"(t));    // ln(2) * log2(...)
asm("mul.f32 %0, %1, 0f3F000000;" : "=f"(r) : "f"(t));    // * 0.5
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### exp2

**Exact f32:**
```cuda
r = exp2f(x);  // libdevice
```

**BF16 relaxed:**
```cuda
asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```
This is the native PTX instruction. ~2 ULP error, invisible in bf16.

**Blackwell compute core:**
```cuda
asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### expm1

expm1(x) = exp(x) - 1

**Exact f32:**
```cuda
r = expm1f(x);  // libdevice (better precision near x=0 than expf(x)-1)
```

**BF16 relaxed:**
```cuda
float t;
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(x));
asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("add.f32 %0, %1, 0fBF800000;" : "=f"(r) : "f"(t));   // exp(x) - 1
```
Note: loses precision near x=0 where exp(x)-1 ~ x. For bf16 this is acceptable
since bf16 cannot represent values near 1+epsilon with more precision anyway.

**Blackwell compute core:** Same as BF16 relaxed.

---

### log2

**Exact f32:**
```cuda
r = log2f(x);  // libdevice
```

**BF16 relaxed:**
```cuda
asm("lg2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```

**Blackwell compute core:**
```cuda
asm("lg2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### log10

**Exact f32:**
```cuda
r = log10f(x);  // libdevice
```

**BF16 relaxed:**
```cuda
float t;
asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
asm("mul.f32 %0, %1, 0f3E9A209B;" : "=f"(r) : "f"(t));   // * log10(2) = 0.30103
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### log1p

**Exact f32:**
```cuda
r = log1pf(x);  // libdevice (better precision near x=0)
```

**BF16 relaxed:**
```cuda
float t;
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(x));   // 1 + x
asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(r) : "f"(t));   // * ln(2)
```
Note: same precision caveat as expm1 near x=0. Acceptable for bf16.

**Blackwell compute core:** Same as BF16 relaxed.

---

### erf

**Exact f32:**
```cuda
r = erff(x);  // libdevice (~20 instruction polynomial)
```

**BF16 relaxed:**
```cuda
// Approximation: erf(x) ~ tanh(1.1284 * x) for moderate x
// More accurate: erf(x) ~ tanh(sqrt(2/pi) * (x + 0.044715*x^3))
// Simplest for bf16: use tanh.approx
float t;
asm("mul.f32 %0, %1, 0f3F906EBB;" : "=f"(t) : "f"(x));   // x * 1.12838 ~ sqrt(4/pi)
asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(t));
```
Max error ~0.007 at |x|~1.5. This is ~2 bf16 ULPs. For tighter accuracy,
use the full libdevice `erff`.

**Blackwell compute core:** Same as BF16 relaxed.

---

### erfc

**Exact f32:**
```cuda
r = erfcf(x);  // libdevice
```

**BF16 relaxed:**
```cuda
// erfc(x) = 1 - erf(x)
float t;
asm("mul.f32 %0, %1, 0f3F906EBB;" : "=f"(t) : "f"(x));
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("sub.f32 %0, 0f3F800000, %1;" : "=f"(r) : "f"(t));   // 1 - erf(x)
```
Note: catastrophic cancellation for large x where erfc(x) ~ 0. For bf16,
large x maps to erfc=0 anyway, so this is fine.

**Blackwell compute core:** Same as BF16 relaxed.

---

### ceil

**Exact f32:**
```cuda
asm("cvt.rpi.f32.f32 %0, %1;" : "=f"(r) : "f"(x));   // round-to-positive-infinity
```

**BF16 relaxed:** Same.

**Blackwell compute core:**
```cuda
asm("cvt.rpi.f32.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### floor

**Exact f32:**
```cuda
asm("cvt.rmi.f32.f32 %0, %1;" : "=f"(r) : "f"(x));   // round-to-minus-infinity
```

**BF16 relaxed:** Same.

**Blackwell compute core:**
```cuda
asm("cvt.rmi.f32.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### round

Banker's rounding (round half to even), matching `nearbyintf`.

**Exact f32:**
```cuda
asm("cvt.rni.f32.f32 %0, %1;" : "=f"(r) : "f"(x));   // round-to-nearest-even
```

**BF16 relaxed:** Same.

**Blackwell compute core:**
```cuda
asm("cvt.rni.f32.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### trunc

**Exact f32:**
```cuda
asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(r) : "f"(x));   // round-to-zero (truncate)
```

**BF16 relaxed:** Same.

**Blackwell compute core:**
```cuda
asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### sign

sign(x) = x > 0 ? 1 : (x < 0 ? -1 : 0)

**Exact f32:**
```cuda
// No single PTX instruction. Use two set-predicates:
float pos, neg;
asm("setp.gt.f32 p, %1, 0f00000000;\n\t"
    "selp.f32 %0, 0f3F800000, 0f00000000, p;"
    : "=f"(pos) : "f"(x));
asm("setp.lt.f32 p, %1, 0f00000000;\n\t"
    "selp.f32 %0, 0fBF800000, %1, p;"
    : "=f"(r) : "f"(x), "f"(pos));
```
Note: NaN input returns 0 (both comparisons are false), matching aten.

**BF16 relaxed:** Same.

**Blackwell compute core:** Same.

---

### reciprocal

reciprocal(x) = 1/x

**Exact f32:**
```cuda
asm("div.rn.f32 %0, 0f3F800000, %1;" : "=f"(r) : "f"(x));  // exact 1.0/x
```

**BF16 relaxed:**
```cuda
asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));   // ~1 ULP error
```

**Blackwell compute core:**
```cuda
asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
```

---

### frac

frac(x) = x - trunc(x)

**Exact f32:**
```cuda
float t;
asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(t) : "f"(x));
asm("sub.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(t));
```

**BF16 relaxed:** Same.

**Blackwell compute core:** Same 2-instruction sequence.

---

## Binary Ops

### add

**Exact f32:**
```cuda
asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```

**BF16 relaxed:** Same. Or skip f32 conversion entirely with bf16 packed add:
```cuda
// bf16x2 packed add (2 elements in one instruction)
asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r_pair) : "r"(a_pair), "r"(b_pair));
```

**Blackwell compute core:** Packed bf16x2 add. Process 2 elements per instruction,
8 instructions for 16 elements:
```cuda
asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r0) : "r"(a0), "r"(b0));
// ... repeat for r1..r7
```

---

### sub

**Exact f32:**
```cuda
asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```

**BF16 relaxed:**
```cuda
asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r_pair) : "r"(a_pair), "r"(b_pair));
```

**Blackwell compute core:** Packed bf16x2 sub, 8 instructions for 16 elements.

---

### mul

**Exact f32:**
```cuda
asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```

**BF16 relaxed:**
```cuda
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r_pair) : "r"(a_pair), "r"(b_pair));
```

**Blackwell compute core:** Packed bf16x2 mul, 8 instructions for 16 elements.

---

### div

**Exact f32:**
```cuda
asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```

**BF16 relaxed:**
```cuda
// No bf16x2 div instruction. Convert to f32, divide, convert back.
asm("rcp.approx.f32 %0, %1;" : "=f"(inv_b) : "f"(b));
asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(inv_b));
```

**Blackwell compute core:** Per-element f32 rcp+mul (no packed div exists).

---

### maximum

NaN-propagating: if either input is NaN, result is NaN.

**Exact f32:**
```cuda
// SM 8.0+ (Ampere and above):
asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```
CRITICAL: `max.f32` (without `.NaN`) returns the non-NaN operand when one is NaN.
This does NOT match aten `torch.maximum` which propagates NaN.

Fallback for SM < 8.0:
```cuda
// Ternary: NaN comparisons return false, so NaN falls through
r = (a != a || b != b) ? __int_as_float(0x7FC00000) : (a > b ? a : b);
```

**BF16 relaxed (no NaN possible):**
```cuda
asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```
Safe to use non-NaN-propagating `max.f32` when NaN is excluded.

**Blackwell compute core:**
```cuda
asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));  // BF16 relaxed, no NaN
```

---

### minimum

NaN-propagating: if either input is NaN, result is NaN.

**Exact f32:**
```cuda
// SM 8.0+:
asm("min.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```

Fallback for SM < 8.0:
```cuda
r = (a != a || b != b) ? __int_as_float(0x7FC00000) : (a < b ? a : b);
```

**BF16 relaxed:**
```cuda
asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```

**Blackwell compute core:**
```cuda
asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```

---

### pow

**Exact f32:**
```cuda
r = powf(a, b);  // libdevice (internally: exp2(b * log2(a)))
```

**BF16 relaxed:**
```cuda
float t;
asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(a));        // log2(a)
asm("mul.f32 %0, %1, %2;" : "=f"(t) : "f"(b), "f"(t));   // b * log2(a)
asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(t));         // 2^(b*log2(a))
```
Error: ~4-8 ULP in f32 (compounds lg2 and ex2 errors). Acceptable for bf16.
Note: requires a > 0. For negative bases with integer exponents, use libdevice.

**Blackwell compute core:** Same as BF16 relaxed.

---

### atan2

**Exact f32:**
```cuda
r = atan2f(a, b);  // libdevice
```

**BF16 relaxed:** Same -- no approx PTX instruction for atan2.

**Blackwell compute core:** libdevice call per element.

---

### hypot

**Exact f32:**
```cuda
r = hypotf(a, b);  // libdevice (overflow-safe sqrt(a^2 + b^2))
```

**BF16 relaxed:**
```cuda
// Simple version (bf16 range is small enough that overflow is unlikely):
float a2, b2, s;
asm("mul.f32 %0, %1, %1;" : "=f"(a2) : "f"(a));
asm("fma.rn.f32 %0, %1, %1, %2;" : "=f"(s) : "f"(b), "f"(a2));  // a^2 + b^2
asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(s));
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### fmod

**Exact f32:**
```cuda
// PTX has no fmod instruction. Use C:
r = fmodf(a, b);  // libdevice (or: a - truncf(a/b) * b)
```
Alternatively with PTX:
```cuda
float q;
asm("div.rn.f32 %0, %1, %2;" : "=f"(q) : "f"(a), "f"(b));
asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(q) : "f"(q));          // trunc(a/b)
asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(q), "f"(-b), "f"(a));
// r = a + (-b)*trunc(a/b) = a - b*trunc(a/b)
// Note: using neg of b in FMA to compute a - b*q in one rounding
```

**BF16 relaxed:** Same structure with `rcp.approx`:
```cuda
float q;
asm("rcp.approx.f32 %0, %1;" : "=f"(q) : "f"(b));
asm("mul.f32 %0, %1, %2;" : "=f"(q) : "f"(a), "f"(q));      // a/b
asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(q) : "f"(q));
float neg_b;
asm("neg.f32 %0, %1;" : "=f"(neg_b) : "f"(b));
asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(q), "f"(neg_b), "f"(a));
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### remainder

remainder(a, b) = fmod(a, b) with sign correction (result has same sign as b)

**Exact f32:**
```cuda
float rem = fmodf(a, b);
// Sign correction: if rem != 0 and sign(rem) != sign(b), add b
if (rem != 0.0f && ((rem < 0.0f) != (b < 0.0f))) rem += b;
r = rem;
```

**BF16 relaxed:** Same logic, using the fmod BF16 pattern from above.

**Blackwell compute core:** Same.

---

### copysign

**Exact f32:**
```cuda
asm("copysign.f32 %0, %1, %2;" : "=f"(r) : "f"(b), "f"(a));
```
Note: PTX `copysign.f32` takes (sign_source, magnitude_source). The aten
`copysign(a, b)` returns magnitude of `a` with sign of `b`, so:
```cuda
// copysign(a, b) = |a| with sign of b
asm("copysign.f32 %0, %1, %2;" : "=f"(r) : "f"(b), "f"(a));
// Alternatively, bit manipulation:
unsigned int ia, ib;
asm("mov.b32 %0, %1;" : "=r"(ia) : "f"(a));
asm("mov.b32 %0, %1;" : "=r"(ib) : "f"(b));
ia = (ia & 0x7FFFFFFF) | (ib & 0x80000000);
asm("mov.b32 %0, %1;" : "=f"(r) : "r"(ia));
```

**BF16 relaxed:** Bit manipulation on bf16 directly (no f32 conversion needed):
```cuda
// For bf16x2: mask sign bits
uint32_t mag = a_pair & 0x7FFF7FFF;
uint32_t sgn = b_pair & 0x80008000;
uint32_t r_pair = mag | sgn;
```

**Blackwell compute core:** bf16 bit manipulation, 3 instructions per pair.

---

## Comparison Ops

All comparison ops output 1.0f (true) or 0.0f (false).

### eq

**Exact f32:**
```cuda
asm("set.eq.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
// set.eq produces 0x3F800000 (1.0f) or 0x00000000 (0.0f)
```

**BF16 relaxed:** Same.

**Blackwell compute core:** Same.

---

### ne

**Exact f32:**
```cuda
asm("set.ne.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```
Note: `NaN != NaN` is true in IEEE 754. `set.ne` returns 1.0f for NaN inputs.

**BF16 relaxed:** Same.

**Blackwell compute core:** Same.

---

### gt

**Exact f32:**
```cuda
asm("set.gt.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```

**BF16 relaxed:** Same.

**Blackwell compute core:** Same.

---

### ge

**Exact f32:**
```cuda
asm("set.ge.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```

**BF16 relaxed:** Same.

**Blackwell compute core:** Same.

---

### lt

**Exact f32:**
```cuda
asm("set.lt.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```

**BF16 relaxed:** Same.

**Blackwell compute core:** Same.

---

### le

**Exact f32:**
```cuda
asm("set.le.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
```

**BF16 relaxed:** Same.

**Blackwell compute core:** Same.

---

## Backward Gradient Ops

### threshold_backward

threshold_backward(grad_output, self, threshold=0) = grad_output if self > 0, else 0
(This is relu backward. NaN in self passes grad through since NaN > 0 is false
but NaN != NaN, and the registry uses `b > 0.0f || b != b` to propagate.)

**Exact f32:**
```cuda
// Match registry: pass grad if self > 0 OR self is NaN
asm("setp.gt.f32 p, %2, 0f00000000;\n\t"
    "setp.nan.f32 q, %2, %2;\n\t"
    "or.pred r, p, q;\n\t"
    "selp.f32 %0, %1, 0f00000000, r;"
    : "=f"(r) : "f"(a), "f"(b));
// a = grad_output, b = self
```

**BF16 relaxed (no NaN):**
```cuda
// Simple: pass grad if self > 0
asm("setp.gt.f32 p, %2, 0f00000000;\n\t"
    "selp.f32 %0, %1, 0f00000000, p;"
    : "=f"(r) : "f"(a), "f"(b));
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### gelu_backward

gelu_backward(grad, x) = grad * (cdf + x * pdf)
where cdf = 0.5*(1+erf(x/sqrt(2))), pdf = exp(-x^2/2) / sqrt(2*pi)

**Exact f32:**
```cuda
float cdf = 0.5f * (1.0f + erff(b * 0.7071067811865476f));
float exp_term = (isfinite(b) && fabsf(b) > 10.0f)
    ? 0.0f
    : b * 0.3989422804014327f * expf(-0.5f * b * b);
r = a * (cdf + exp_term);
// a = grad_output, b = self
```
The `|b| > 10` guard prevents overflow in `expf(-0.5*b*b)` when b is large
(50^2/2 = 1250, exp(-1250) = 0, but the intermediate b*b may overflow for
very large b). The `isfinite` check handles inf input.

**BF16 relaxed (no inf, |b| < ~256):**
```cuda
// erf via tanh.approx
float t;
asm("mul.f32 %0, %1, 0f3F3504F3;" : "=f"(t) : "f"(b));   // b / sqrt(2)
asm("mul.f32 %0, %1, 0f3F906EBB;" : "=f"(t) : "f"(t));   // * 1.1284
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
float cdf;
asm("fma.rn.f32 %0, %1, 0f3F000000, 0f3F000000;"
    : "=f"(cdf) : "f"(t));                                 // 0.5*(1+erf)

// pdf term: b * (1/sqrt(2*pi)) * exp(-0.5*b*b)
float bb;
asm("mul.f32 %0, %1, %1;" : "=f"(bb) : "f"(b));
asm("mul.f32 %0, %1, 0fBF000000;" : "=f"(bb) : "f"(bb));  // -0.5*b*b
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(bb) : "f"(bb));  // * log2(e)
asm("ex2.approx.f32 %0, %1;" : "=f"(bb) : "f"(bb));        // exp(-0.5*b*b)
float pdf;
asm("mul.f32 %0, %1, 0f3ECC4220;" : "=f"(pdf) : "f"(b));  // b * 0.39894
asm("mul.f32 %0, %1, %2;" : "=f"(pdf) : "f"(pdf), "f"(bb));

asm("add.f32 %0, %1, %2;" : "=f"(t) : "f"(cdf), "f"(pdf));
asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(t));
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### silu_backward

silu_backward(grad, x) = grad * sigmoid(x) * (1 + x * (1 - sigmoid(x)))
                        = grad * sigmoid(x) * (1 + x - x * sigmoid(x))

**Exact f32:**
```cuda
float sig = 1.0f / (1.0f + expf(-b));
r = a * sig * (1.0f + b * (1.0f - sig));
// a = grad_output, b = self
```

**BF16 relaxed:**
```cuda
// sigmoid via approx exp
float t;
asm("neg.f32 %0, %1;" : "=f"(t) : "f"(b));
asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(t));
asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(t));
asm("rcp.approx.f32 %0, %1;" : "=f"(t) : "f"(t));     // sig = sigmoid(b)

float one_minus_sig;
asm("sub.f32 %0, 0f3F800000, %1;" : "=f"(one_minus_sig) : "f"(t));
float inner;
asm("fma.rn.f32 %0, %1, %2, 0f3F800000;"
    : "=f"(inner) : "f"(b), "f"(one_minus_sig));       // 1 + b*(1-sig)
asm("mul.f32 %0, %1, %2;" : "=f"(inner) : "f"(t), "f"(inner)); // sig*(1+b*(1-sig))
asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(inner));
```

**Blackwell compute core:** Same as BF16 relaxed.

---

### sigmoid_backward

sigmoid_backward(grad, output) = grad * output * (1 - output)

Note: `output` is already the sigmoid output, not the input.

**Exact f32:**
```cuda
float one_minus_b;
asm("sub.f32 %0, 0f3F800000, %1;" : "=f"(one_minus_b) : "f"(b));
asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(b), "f"(one_minus_b));  // b*(1-b)
asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(r));            // grad * b*(1-b)
```

**BF16 relaxed:** Same -- pure arithmetic, no transcendentals.

**Blackwell compute core:** Same 3-instruction sequence.

---

### tanh_backward

tanh_backward(grad, output) = grad * (1 - output^2)

Note: `output` is already the tanh output, not the input.

**Exact f32:**
```cuda
float b2;
asm("mul.f32 %0, %1, %1;" : "=f"(b2) : "f"(b));                   // b^2
asm("sub.f32 %0, 0f3F800000, %1;" : "=f"(b2) : "f"(b2));          // 1 - b^2
asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b2));           // grad*(1-b^2)
```
Or with FMA (single rounding):
```cuda
float neg_b2;
asm("mul.f32 %0, %1, %1;" : "=f"(neg_b2) : "f"(b));
asm("neg.f32 %0, %1;" : "=f"(neg_b2) : "f"(neg_b2));
float factor;
asm("add.f32 %0, %1, 0f3F800000;" : "=f"(factor) : "f"(neg_b2));  // 1-b^2
asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(factor));
```

**BF16 relaxed:** Same.

**Blackwell compute core:** Same 3-instruction sequence.

---

## Hex Float Constant Reference

All hex float literals used in this document:

| Hex literal      | Value                  | Usage                           |
|------------------|------------------------|---------------------------------|
| `0f00000000`     | 0.0f                   | Zero                            |
| `0f3F800000`     | 1.0f                   | One                             |
| `0fBF800000`     | -1.0f                  | Negative one                    |
| `0f3F000000`     | 0.5f                   | Half                            |
| `0fBF000000`     | -0.5f                  | Negative half                   |
| `0f40400000`     | 3.0f                   | Hardswish threshold             |
| `0f40C00000`     | 6.0f                   | Relu6 / hardswish upper bound   |
| `0f3E2AAAAB`     | 1/6 = 0.16667          | Hardswish / hardsigmoid divisor |
| `0f3FB8AA3B`     | log2(e) = 1.44269      | exp(x) = 2^(x*log2e)           |
| `0f3F317218`     | ln(2) = 0.69315        | log(x) = log2(x)*ln2           |
| `0f3E9A209B`     | log10(2) = 0.30103     | log10 conversion                |
| `0f3F3504F3`     | 1/sqrt(2) = 0.70711    | GELU erf argument               |
| `0f3F906EBB`     | sqrt(4/pi) = 1.12838   | erf tanh approx                 |
| `0f3ECC4220`     | 1/sqrt(2pi) = 0.39894  | GELU pdf coefficient            |
| `0f3C23D70A`     | 0.01                   | Leaky ReLU alpha                |
| `0x7FC00000`     | Quiet NaN              | NaN propagation literal         |
| `0xff800000`     | -Inf                   | Reduction identity (max)        |
| `0x7f800000`     | +Inf                   | Reduction identity (min)        |

---

## PTX Instruction Quick Reference

| Instruction             | Latency | Throughput/SM | Notes                          |
|-------------------------|---------|---------------|--------------------------------|
| `add.f32`               | 4 cyc   | 2/clk         | IEEE round-to-nearest          |
| `mul.f32`               | 4 cyc   | 2/clk         |                                |
| `fma.rn.f32`            | 4 cyc   | 2/clk         | Single rounding (not mul+add)  |
| `max.f32` / `min.f32`   | 4 cyc   | 2/clk         | NOT NaN-propagating            |
| `max.NaN.f32`           | 4 cyc   | 2/clk         | NaN-propagating, SM 8.0+       |
| `div.rn.f32`            | ~20 cyc | ~0.2/clk      | Full-precision IEEE division   |
| `rcp.approx.f32`        | 4 cyc   | 2/clk         | ~1 ULP, hardware reciprocal    |
| `sqrt.rn.f32`           | ~20 cyc | ~0.2/clk      | Full-precision IEEE sqrt       |
| `rsqrt.approx.f32`      | 4 cyc   | 2/clk         | ~1 ULP, hardware rsqrt         |
| `ex2.approx.f32`        | 4 cyc   | 2/clk         | 2^x, ~2 ULP                   |
| `lg2.approx.f32`        | 4 cyc   | 2/clk         | log2(x), ~1 ULP               |
| `sin.approx.f32`        | 4 cyc   | 2/clk         | Accurate for |x|<48039        |
| `cos.approx.f32`        | 4 cyc   | 2/clk         | Accurate for |x|<48039        |
| `tanh.approx.f32`       | 4 cyc   | 2/clk         | SM 7.5+, ~1 ULP               |
| `abs.f32` / `neg.f32`   | 4 cyc   | 2/clk         | Bit manipulation (sign bit)    |
| `cvt.rn.bf16.f32`       | 4 cyc   | 2/clk         | f32 to bf16                    |
| `cvt.f32.bf16`          | 4 cyc   | 2/clk         | bf16 to f32                    |
| `cvt.rpi/rmi/rni/rzi`   | 4 cyc   | 2/clk         | Rounding conversions           |
| `set.*.f32.f32`         | 4 cyc   | 2/clk         | Compare, result as f32 (0/1)  |
| `setp.*.f32` + `selp`   | 4+4 cyc | 1/clk         | Compare + conditional select   |
| `add.rn.bf16x2`         | 4 cyc   | 2/clk         | Packed bf16 (2 elems), SM 8.0+ |
| `mul.rn.bf16x2`         | 4 cyc   | 2/clk         | Packed bf16 (2 elems), SM 8.0+ |
| `fma.rn.bf16x2`         | 4 cyc   | 2/clk         | Packed bf16 (2 elems), SM 8.0+ |
| `ld.global.v4.b64`      | ~400 cyc| mem-bound     | 256-bit (32-byte) vector load  |
| `st.global.v4.b64`      | ~400 cyc| mem-bound     | 256-bit (32-byte) vector store |
| `copysign.f32`          | 4 cyc   | 2/clk         | Copy sign bit                  |
